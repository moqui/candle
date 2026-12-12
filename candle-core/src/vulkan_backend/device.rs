//! The Vulkan device: the instance and the device list, the logical device and its queue, command
//! recording and submission, the pipelines and their on-disk cache, and the copies to and from the
//! host.
//!
//! Ops are recorded into one command buffer, with a barrier before each, and submitted at a sync
//! point: a read to the host, [`DeviceInner::wait_idle`] (`synchronize`), or every [`SUBMIT_EVERY`]
//! commands. Each submission is a batch with a serial; a buffer dropped while a batch that may use
//! it is pending goes back to the allocator only once that batch's fence has signaled.

use super::memory::{Allocator, MemKind, Range};
use crate::vulkan_shared::{VulkanDeviceInfo, VulkanDeviceType};
use crate::{Error, Result};
use ash::vk;
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};

/// Commands recorded before a batch is submitted without waiting for a sync point.
const SUBMIT_EVERY: u32 = 128;
/// Descriptor sets in each descriptor pool.
const SETS_PER_POOL: u32 = 256;
/// The most storage buffers a kernel binds.
const MAX_BINDINGS: usize = 4;
/// The push constant block every pipeline layout declares, in bytes (the least any device offers).
pub(crate) const PUSH_BYTES: usize = 128;
/// The most specialization constants a pipeline sets (ids 0 up).
pub(crate) const MAX_SPEC: usize = 16;
/// The size of the staging pieces large copies to and from the host go through.
const STAGING_CHUNK: u64 = 16 << 20;
/// The environment variable naming the pipeline cache file.
const PIPELINE_CACHE_ENV: &str = "CANDLE_VULKAN_PIPELINE_CACHE";
/// The least time between two writes of the pipeline cache at sync points.
const DEFAULT_SAVE_INTERVAL: std::time::Duration = std::time::Duration::from_secs(2);

pub(crate) fn vk_error(what: &str, e: vk::Result) -> Error {
    Error::Vulkan(format!("{what}: {e}"))
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

// -------------------------------------------------------------------------------------------------
// The instance and the device list.

struct Instance {
    _entry: ash::Entry,
    instance: ash::Instance,
    /// The usable physical devices in ordinal order.
    devices: Vec<(vk::PhysicalDevice, VulkanDeviceInfo)>,
}

static INSTANCE: OnceLock<std::result::Result<Instance, String>> = OnceLock::new();

fn type_rank(t: VulkanDeviceType) -> u32 {
    match t {
        VulkanDeviceType::DiscreteGpu => 0,
        VulkanDeviceType::IntegratedGpu => 1,
        VulkanDeviceType::VirtualGpu => 2,
        VulkanDeviceType::Other => 3,
        VulkanDeviceType::Cpu => 4,
    }
}

fn create_instance() -> std::result::Result<Instance, String> {
    // SAFETY: opens the Vulkan loader library; its initialization has no other preconditions.
    let entry = unsafe { ash::Entry::load() }.map_err(|e| format!("loading Vulkan: {e}"))?;
    let app = vk::ApplicationInfo::default()
        .application_name(c"candle")
        .engine_name(c"candle")
        .api_version(vk::API_VERSION_1_3);
    let mut layers = Vec::new();
    if std::env::var_os("CANDLE_VULKAN_VALIDATION").is_some_and(|v| v != "0") {
        let validation = c"VK_LAYER_KHRONOS_validation";
        // SAFETY: a plain query of the loader.
        let available = unsafe { entry.enumerate_instance_layer_properties() }.unwrap_or_default();
        if available
            .iter()
            .any(|l| l.layer_name_as_c_str().is_ok_and(|n| n == validation))
        {
            layers.push(validation.as_ptr());
        } else {
            tracing::warn!(
                "vulkan: CANDLE_VULKAN_VALIDATION is set but VK_LAYER_KHRONOS_validation is not \
                 installed (see VK_LAYER_PATH)"
            );
        }
    }
    let info = vk::InstanceCreateInfo::default()
        .application_info(&app)
        .enabled_layer_names(&layers);
    // SAFETY: the create info and the strings it points to outlive the call.
    let instance = unsafe { entry.create_instance(&info, None) }
        .map_err(|e| format!("creating a Vulkan instance: {e}"))?;
    // SAFETY: the instance is valid.
    let physical = unsafe { instance.enumerate_physical_devices() }
        .map_err(|e| format!("listing the Vulkan devices: {e}"))?;
    let mut devices = Vec::new();
    for pd in physical {
        // SAFETY: pd was returned by this instance.
        let props = unsafe { instance.get_physical_device_properties(pd) };
        let version = props.api_version;
        if vk::api_version_major(version) == 1 && vk::api_version_minor(version) < 2 {
            // The shaders are SPIR-V 1.5, for Vulkan 1.2.
            continue;
        }
        // SAFETY: pd was returned by this instance.
        let has_pci = unsafe { instance.enumerate_device_extension_properties(pd) }
            .unwrap_or_default()
            .iter()
            .any(|e| {
                e.extension_name_as_c_str()
                    .is_ok_and(|n| n == ash::ext::pci_bus_info::NAME)
            });
        let mut props12 = vk::PhysicalDeviceVulkan12Properties::default();
        let mut pci = vk::PhysicalDevicePCIBusInfoPropertiesEXT::default();
        {
            let mut props2 = vk::PhysicalDeviceProperties2::default().push_next(&mut props12);
            if has_pci {
                props2 = props2.push_next(&mut pci);
            }
            // SAFETY: pd is a Vulkan 1.2 device of this instance, and the PCI structure is chained
            // only where the device has its extension; the chain outlives the call.
            unsafe { instance.get_physical_device_properties2(pd, &mut props2) };
        }
        let pci_address = has_pci.then(|| {
            format!(
                "{:04x}:{:02x}:{:02x}.{:x}",
                pci.pci_domain, pci.pci_bus, pci.pci_device, pci.pci_function
            )
        });
        // SAFETY: pd was returned by this instance.
        let mem = unsafe { instance.get_physical_device_memory_properties(pd) };
        let memory = mem
            .memory_heaps_as_slice()
            .iter()
            .filter(|h| h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
            .map(|h| h.size)
            .max()
            .unwrap_or(0);
        let device_type = match props.device_type {
            vk::PhysicalDeviceType::DISCRETE_GPU => VulkanDeviceType::DiscreteGpu,
            vk::PhysicalDeviceType::INTEGRATED_GPU => VulkanDeviceType::IntegratedGpu,
            vk::PhysicalDeviceType::VIRTUAL_GPU => VulkanDeviceType::VirtualGpu,
            vk::PhysicalDeviceType::CPU => VulkanDeviceType::Cpu,
            _ => VulkanDeviceType::Other,
        };
        let name = props
            .device_name_as_c_str()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        let driver = props12
            .driver_name_as_c_str()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        devices.push((
            pd,
            VulkanDeviceInfo {
                ordinal: 0,
                name,
                vendor_id: props.vendor_id,
                device_id: props.device_id,
                device_type,
                driver,
                api_version: (
                    vk::api_version_major(version),
                    vk::api_version_minor(version),
                    vk::api_version_patch(version),
                ),
                memory,
                pci_address,
            },
        ));
    }
    devices.sort_by_key(|(_, info)| type_rank(info.device_type));
    for (i, (_, info)) in devices.iter_mut().enumerate() {
        info.ordinal = i;
    }
    Ok(Instance {
        _entry: entry,
        instance,
        devices,
    })
}

fn instance() -> Result<&'static Instance> {
    INSTANCE
        .get_or_init(create_instance)
        .as_ref()
        .map_err(|e| Error::Vulkan(e.clone()))
}

/// The Vulkan devices of this machine (of Vulkan 1.2 or later), in ordinal order: discrete GPUs,
/// then integrated, virtual and other GPUs, then software devices such as lavapipe, each group in
/// the driver's order.
pub fn list_devices() -> Result<Vec<VulkanDeviceInfo>> {
    Ok(instance()?.devices.iter().map(|(_, i)| i.clone()).collect())
}

// -------------------------------------------------------------------------------------------------
// The device.

/// What the device offers the kernels.
#[derive(Debug, Clone)]
pub(crate) struct Caps {
    pub(crate) int8: bool,
    pub(crate) int16: bool,
    pub(crate) int64: bool,
    pub(crate) float16: bool,
    pub(crate) float64: bool,
    pub(crate) storage8: bool,
    pub(crate) storage16: bool,
    pub(crate) subgroup_basic: bool,
    pub(crate) subgroup_arithmetic: bool,
    /// Subgroup arithmetic on 8-, 16- and 64-bit integers and f16 (`shaderSubgroupExtendedTypes`).
    pub(crate) subgroup_extended_types: bool,
    /// The subgroup size to require of the subgroup kernels, where the device lets it be set.
    pub(crate) required_subgroup_size: Option<u32>,
    pub(crate) full_subgroups: bool,
    pub(crate) max_groups_x: u32,
    /// The largest buffer a tensor can have: the least of maxBufferSize, maxStorageBufferRange and
    /// maxMemoryAllocationSize, and the name of the limit that sets it.
    pub(crate) max_buffer: u64,
    pub(crate) max_buffer_limit: &'static str,
    /// The subgroup size the subgroup and cooperative matrix kernels run at: the required size
    /// where the device lets it be set, else the device's subgroup size.
    pub(crate) subgroup_size: u32,
    /// The Vulkan memory model (`vulkanMemoryModel`), which cooperative matrix kernels declare.
    pub(crate) memory_model: bool,
    /// bf16 as a shader type (`VK_KHR_shader_bfloat16`'s `shaderBFloat16Type`).
    pub(crate) bf16_type: bool,
    /// The cooperative matrix shape (M, N, K) for f16 and for bf16 products accumulated in f32, at
    /// subgroup scope, where the device has `VK_KHR_cooperative_matrix` (and, for bf16,
    /// `shaderBFloat16CooperativeMatrix`).
    pub(crate) coopmat_f16: Option<[u32; 3]>,
    pub(crate) coopmat_bf16: Option<[u32; 3]>,
    /// The largest shared memory a workgroup may use, in bytes.
    pub(crate) max_shared: u32,
    /// The most invocations in a workgroup, and in its x dimension.
    pub(crate) max_workgroup_invocations: u32,
    pub(crate) max_workgroup_size_x: u32,
}

impl Caps {
    /// Whether the device can run a kernel that needs `needs` (`candle_vulkan_kernels::NEEDS_*`,
    /// read from the capabilities of its SPIR-V). A bit not known here is refused.
    fn supports(&self, needs: u32) -> bool {
        use candle_vulkan_kernels as k;
        let have = [
            (k::NEEDS_8BIT, self.storage8),
            (k::NEEDS_16BIT, self.storage16),
            (k::NEEDS_INT8, self.int8),
            (k::NEEDS_INT16, self.int16),
            (k::NEEDS_INT64, self.int64),
            (k::NEEDS_FLOAT16, self.float16),
            (k::NEEDS_FLOAT64, self.float64),
            (k::NEEDS_SUBGROUP_BASIC, self.subgroup_basic),
            (k::NEEDS_SUBGROUP_ARITHMETIC, self.subgroup_arithmetic),
            (
                k::NEEDS_SUBGROUP_EXTENDED_TYPES,
                self.subgroup_extended_types,
            ),
            (
                k::NEEDS_COOPMAT,
                self.coopmat_f16.is_some() || self.coopmat_bf16.is_some(),
            ),
            (k::NEEDS_MEMORY_MODEL, self.memory_model),
            (k::NEEDS_BF16, self.bf16_type),
            (k::NEEDS_BF16_COOPMAT, self.coopmat_bf16.is_some()),
        ];
        let mut rest = needs;
        for (bit, ok) in have {
            if needs & bit != 0 && !ok {
                return false;
            }
            rest &= !bit;
        }
        rest == 0
    }
}

struct Batch {
    serial: u64,
    cmd: vk::CommandBuffer,
    fence: vk::Fence,
    pools: Vec<vk::DescriptorPool>,
    sets_left: u32,
    commands: u32,
    /// Buffers the batch's commands use that nothing else holds (staging), freed when it completes.
    keep: Vec<Buffer>,
}

struct Exec {
    cmd_pool: vk::CommandPool,
    spare_cmds: Vec<vk::CommandBuffer>,
    spare_fences: Vec<vk::Fence>,
    spare_pools: Vec<vk::DescriptorPool>,
    current: Option<Batch>,
    in_flight: VecDeque<Batch>,
}

/// A pipeline's specialization constants, as the key it is cached under.
type SpecKey = ([u32; MAX_SPEC], usize);

/// `VkPhysicalDeviceShaderBfloat16FeaturesKHR` (`VK_KHR_shader_bfloat16`), newer than ash's
/// headers.
#[repr(C)]
#[derive(Clone, Copy)]
struct Bf16Features {
    s_type: vk::StructureType,
    p_next: *mut std::ffi::c_void,
    shader_bfloat16_type: vk::Bool32,
    shader_bfloat16_dot_product: vk::Bool32,
    shader_bfloat16_cooperative_matrix: vk::Bool32,
}

/// `VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_BFLOAT16_FEATURES_KHR`.
const BF16_FEATURES_STYPE: vk::StructureType = vk::StructureType::from_raw(1000141000);
/// `VK_COMPONENT_TYPE_BFLOAT16_KHR`.
const COMPONENT_BF16: vk::ComponentTypeKHR = vk::ComponentTypeKHR::from_raw(1000141000);
const BF16_EXTENSION: &std::ffi::CStr = c"VK_KHR_shader_bfloat16";

impl Bf16Features {
    fn new() -> Self {
        Self {
            s_type: BF16_FEATURES_STYPE,
            p_next: std::ptr::null_mut(),
            shader_bfloat16_type: vk::FALSE,
            shader_bfloat16_dot_product: vk::FALSE,
            shader_bfloat16_cooperative_matrix: vk::FALSE,
        }
    }
}

// SAFETY: the struct is laid out as Vulkan's VkPhysicalDeviceShaderBfloat16FeaturesKHR, which
// extends VkPhysicalDeviceFeatures2 (and so VkDeviceCreateInfo, through it), starting with its
// sType and pNext as every chained structure does.
unsafe impl vk::ExtendsPhysicalDeviceFeatures2 for Bf16Features {}

struct Pipelines {
    cache: vk::PipelineCache,
    modules: HashMap<&'static str, vk::ShaderModule>,
    pipelines: HashMap<(&'static str, SpecKey), vk::Pipeline>,
    /// Pipelines were created since the cache was last saved.
    dirty: bool,
    /// The pipelines created so far, so that a save can tell whether one came after its data.
    built: u64,
    last_save: Option<std::time::Instant>,
    /// The least time between two saves at sync points.
    save_interval: std::time::Duration,
}

pub(crate) struct DeviceInner {
    pub(crate) info: VulkanDeviceInfo,
    pub(crate) caps: Caps,
    /// Device memory is host-visible: tensors are written and read in place, without staging.
    pub(crate) uma: bool,
    device: ash::Device,
    queue: vk::Queue,
    set_layouts: Vec<vk::DescriptorSetLayout>,
    pipeline_layouts: Vec<vk::PipelineLayout>,
    alloc: Mutex<Allocator>,
    exec: Mutex<Exec>,
    pipes: Mutex<Pipelines>,
    /// The serial of the batch being recorded (or the next one).
    recording: AtomicU64,
    /// The current batch has commands.
    nonempty: AtomicBool,
    /// The serial of the last batch submitted.
    submitted: AtomicU64,
    /// The serial of the last batch known complete.
    completed: AtomicU64,
    /// The file the pipeline cache is kept in, if any.
    cache_path: Mutex<Option<PathBuf>>,
    /// Held across a save, so that two threads never write the same temporary file.
    save_lock: Mutex<()>,
    cache_header: [u8; 32],
    pub(crate) rng: Mutex<(u64, rand::rngs::StdRng)>,
    /// Why the device takes no more work: a batch failed to submit, or the device was lost while
    /// work was pending, so the results of ops already returned are not there. Like CUDA's sticky
    /// errors, every later op fails with it.
    lost: OnceLock<String>,
    /// Test-only: the next submission fails as if the driver had refused it.
    #[cfg(test)]
    fail_next_submit: AtomicBool,
}

// SAFETY: the Vulkan handles are identifiers whose use the mutexes order (the queue and the command
// pool under `exec`, the pipeline cache under `pipes`); ash::Device is Send and Sync.
unsafe impl Send for DeviceInner {}
// SAFETY: as for Send.
unsafe impl Sync for DeviceInner {}

static DEVICES: Mutex<BTreeMap<usize, Arc<DeviceInner>>> = Mutex::new(BTreeMap::new());

/// The device of this ordinal, created on first use and shared after.
pub(crate) fn device(ordinal: usize) -> Result<Arc<DeviceInner>> {
    let mut devices = lock(&DEVICES);
    if let Some(d) = devices.get(&ordinal) {
        return Ok(d.clone());
    }
    let inst = instance()?;
    let Some((pd, info)) = inst.devices.get(ordinal) else {
        return Err(Error::Vulkan(format!(
            "no Vulkan device {ordinal}: there are {}",
            inst.devices.len()
        )));
    };
    let d = Arc::new(DeviceInner::new(inst, *pd, info.clone())?);
    devices.insert(ordinal, d.clone());
    Ok(d)
}

/// The pipeline cache file named by [`set_pipeline_cache_path`]: `None` until it is called.
static CACHE_PATH: Mutex<Option<Option<PathBuf>>> = Mutex::new(None);

/// The pipeline cache file of device `ordinal`: the one [`set_pipeline_cache_path`] named, else the
/// one `CANDLE_VULKAN_PIPELINE_CACHE` names, with `.N` added for device N past the first.
fn cache_file(ordinal: usize) -> Option<PathBuf> {
    let set = lock(&CACHE_PATH).clone();
    let base = match set {
        Some(path) => path,
        None => std::env::var_os(PIPELINE_CACHE_ENV)
            .filter(|p| !p.is_empty())
            .map(PathBuf::from),
    };
    base.map(|mut p| {
        if ordinal > 0 {
            let mut name = p.file_name().unwrap_or_default().to_os_string();
            name.push(format!(".{ordinal}"));
            p.set_file_name(name);
        }
        p
    })
}

/// A pipeline cache file's data, where it was written by the device and driver of `header`.
fn read_cache(path: &std::path::Path, header: &[u8; 32]) -> Option<Vec<u8>> {
    std::fs::read(path)
        .ok()
        .filter(|d| d.len() >= 32 && d[..32] == header[..])
}

/// Names the file every Vulkan device keeps its pipeline cache in (device N past the first with `.N`
/// added to the name), in place of `CANDLE_VULKAN_PIPELINE_CACHE`; `None` keeps none. A device
/// opened before the call loads the file now, merged into the pipelines it has built.
pub fn set_pipeline_cache_path(path: Option<PathBuf>) {
    *lock(&CACHE_PATH) = Some(path);
    let devices: Vec<Arc<DeviceInner>> = lock(&DEVICES).values().cloned().collect();
    for d in devices {
        d.use_cache_file(cache_file(d.info.ordinal));
    }
}

/// Writes the pipeline cache of every Vulkan device opened, each to its file if it has one (see
/// [`set_pipeline_cache_path`]): for a program to call when it shuts down.
pub fn save_pipeline_caches() -> Result<()> {
    let devices: Vec<Arc<DeviceInner>> = lock(&DEVICES).values().cloned().collect();
    let mut first_error = None;
    for d in devices {
        if let Err(e) = d.save_pipeline_cache() {
            tracing::warn!("vulkan: {}: saving the pipeline cache: {e}", d.info.name);
            first_error.get_or_insert(e);
        }
    }
    first_error.map_or(Ok(()), Err)
}

/// A device of this ordinal of its own, not the one [`device`] shares, for tests that break it.
#[cfg(test)]
pub(crate) fn private_device(ordinal: usize) -> Result<Arc<DeviceInner>> {
    let inst = instance()?;
    let (pd, info) = inst
        .devices
        .get(ordinal)
        .ok_or_else(|| Error::Vulkan(format!("no Vulkan device {ordinal}")))?;
    Ok(Arc::new(DeviceInner::new(inst, *pd, info.clone())?))
}

/// The first memory type the buffer accepts that has the first set of `wanted` flags any type has
/// (and none of `unwanted`).
fn pick_memory_type(
    mem: &vk::PhysicalDeviceMemoryProperties,
    type_bits: u32,
    wanted: &[vk::MemoryPropertyFlags],
    unwanted: vk::MemoryPropertyFlags,
) -> Option<u32> {
    for flags in wanted {
        for (i, t) in mem.memory_types_as_slice().iter().enumerate() {
            if type_bits & (1 << i) != 0
                && t.property_flags.contains(*flags)
                && !t.property_flags.intersects(unwanted)
            {
                return Some(i as u32);
            }
        }
    }
    None
}

impl DeviceInner {
    fn new(inst: &Instance, pd: vk::PhysicalDevice, info: VulkanDeviceInfo) -> Result<Self> {
        let instance = &inst.instance;
        let api13 = info.api_version >= (1, 3, 0);
        // SAFETY: pd belongs to this instance.
        let extensions = unsafe { instance.enumerate_device_extension_properties(pd) }
            .map_err(|e| vk_error("listing the device's extensions", e))?;
        let has_extension = |name: &std::ffi::CStr| {
            extensions
                .iter()
                .any(|e| e.extension_name_as_c_str().is_ok_and(|n| n == name))
        };
        let has_coopmat = has_extension(ash::khr::cooperative_matrix::NAME);
        let has_bf16 = has_extension(BF16_EXTENSION);
        let mut fcm = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default();
        let mut fbf = Bf16Features::new();
        // What the device has.
        let mut f11 = vk::PhysicalDeviceVulkan11Features::default();
        let mut f12 = vk::PhysicalDeviceVulkan12Features::default();
        let mut f13 = vk::PhysicalDeviceVulkan13Features::default();
        let base = {
            let mut f2 = vk::PhysicalDeviceFeatures2::default()
                .push_next(&mut f11)
                .push_next(&mut f12);
            if api13 {
                f2 = f2.push_next(&mut f13);
            }
            if has_coopmat {
                f2 = f2.push_next(&mut fcm);
            }
            if has_bf16 {
                f2 = f2.push_next(&mut fbf);
            }
            // SAFETY: pd is a Vulkan 1.2 device of this instance; the chain outlives the call.
            unsafe { instance.get_physical_device_features2(pd, &mut f2) };
            f2.features
        };
        let mut p11 = vk::PhysicalDeviceVulkan11Properties::default();
        let mut p13 = vk::PhysicalDeviceVulkan13Properties::default();
        let props = {
            let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut p11);
            if api13 {
                p2 = p2.push_next(&mut p13);
            }
            // SAFETY: as above.
            unsafe { instance.get_physical_device_properties2(pd, &mut p2) };
            p2.properties
        };
        let limits = props.limits;
        let compute_subgroups = p11
            .subgroup_supported_stages
            .contains(vk::ShaderStageFlags::COMPUTE);
        let size_control = api13
            && f13.subgroup_size_control == vk::TRUE
            && p13
                .required_subgroup_size_stages
                .contains(vk::ShaderStageFlags::COMPUTE);
        let full_subgroups = api13 && f13.compute_full_subgroups == vk::TRUE;
        let required_subgroup_size =
            (size_control && p13.max_subgroup_size <= 128).then_some(p13.max_subgroup_size);
        let memory_model = f12.vulkan_memory_model == vk::TRUE;
        let bf16_type = has_bf16 && fbf.shader_bfloat16_type == vk::TRUE;
        // The cooperative matrix shapes, for kernels that run whole subgroups of a known size; not
        // on a software device (lavapipe's are emulated, slower than the scalar kernels and slow to
        // compile).
        let (coopmat_f16, coopmat_bf16) = if has_coopmat
            && info.device_type != VulkanDeviceType::Cpu
            && fcm.cooperative_matrix == vk::TRUE
            && memory_model
            && f12.shader_float16 == vk::TRUE
            && compute_subgroups
            && (full_subgroups || required_subgroup_size.is_none())
        {
            let loader = ash::khr::cooperative_matrix::Instance::new(&inst._entry, instance);
            // SAFETY: the extension is present on pd, a device of this instance.
            let shapes = unsafe { loader.get_physical_device_cooperative_matrix_properties(pd) }
                .unwrap_or_default();
            let pick = |ty: vk::ComponentTypeKHR| -> Option<[u32; 3]> {
                let mut best: Option<[u32; 3]> = None;
                for s in &shapes {
                    if s.a_type != ty
                        || s.b_type != ty
                        || s.c_type != vk::ComponentTypeKHR::FLOAT32
                        || s.result_type != vk::ComponentTypeKHR::FLOAT32
                        || s.scope != vk::ScopeKHR::SUBGROUP
                        || s.saturating_accumulation == vk::TRUE
                    {
                        continue;
                    }
                    let shape = [s.m_size, s.n_size, s.k_size];
                    // Square tiles of 8 or 16 with a k of 8 or 16, 16x16x16 first.
                    let fits = shape[0] == shape[1]
                        && matches!(shape[0], 8 | 16)
                        && matches!(shape[2], 8 | 16);
                    let rank = |s: [u32; 3]| s[0] * s[2];
                    if fits && best.is_none_or(|b| rank(shape) > rank(b)) {
                        best = Some(shape);
                    }
                }
                best
            };
            let bf16 = if bf16_type && fbf.shader_bfloat16_cooperative_matrix == vk::TRUE {
                pick(COMPONENT_BF16)
            } else {
                None
            };
            (pick(vk::ComponentTypeKHR::FLOAT16), bf16)
        } else {
            (None, None)
        };
        // The largest buffer: maxBufferSize is a Vulkan 1.3 limit; every tensor is bound whole as a
        // storage buffer and is one allocation (or a piece of one).
        let max_buffer_size = if api13 { p13.max_buffer_size } else { u64::MAX };
        let (max_buffer, max_buffer_limit) = [
            (max_buffer_size, "maxBufferSize"),
            (
                limits.max_storage_buffer_range as u64,
                "maxStorageBufferRange",
            ),
            (p11.max_memory_allocation_size, "maxMemoryAllocationSize"),
        ]
        .into_iter()
        .min_by_key(|(v, _)| *v)
        .expect("three limits");
        let caps = Caps {
            int8: f12.shader_int8 == vk::TRUE,
            int16: base.shader_int16 == vk::TRUE,
            int64: base.shader_int64 == vk::TRUE,
            float16: f12.shader_float16 == vk::TRUE,
            float64: base.shader_float64 == vk::TRUE,
            storage8: f12.storage_buffer8_bit_access == vk::TRUE,
            storage16: f11.storage_buffer16_bit_access == vk::TRUE,
            subgroup_basic: compute_subgroups
                && p11
                    .subgroup_supported_operations
                    .contains(vk::SubgroupFeatureFlags::BASIC),
            subgroup_arithmetic: compute_subgroups
                && p11.subgroup_supported_operations.contains(
                    vk::SubgroupFeatureFlags::BASIC | vk::SubgroupFeatureFlags::ARITHMETIC,
                ),
            subgroup_extended_types: f12.shader_subgroup_extended_types == vk::TRUE,
            // The largest size fills the most of a workgroup of 256 with whole subgroups (wave64 on
            // AMD).
            required_subgroup_size,
            full_subgroups,
            max_groups_x: limits.max_compute_work_group_count[0].min(65535),
            max_buffer,
            max_buffer_limit,
            subgroup_size: required_subgroup_size.unwrap_or(p11.subgroup_size),
            memory_model,
            bf16_type,
            coopmat_f16,
            coopmat_bf16,
            max_shared: limits.max_compute_shared_memory_size,
            max_workgroup_invocations: limits.max_compute_work_group_invocations,
            max_workgroup_size_x: limits.max_compute_work_group_size[0],
        };
        tracing::debug!("vulkan: {}: {caps:?}", info.name);

        // SAFETY: pd belongs to this instance.
        let families = unsafe { instance.get_physical_device_queue_family_properties(pd) };
        let family = families
            .iter()
            .position(|f| f.queue_flags.contains(vk::QueueFlags::COMPUTE))
            .ok_or_else(|| Error::Vulkan(format!("{}: no compute queue", info.name)))?
            as u32;

        // What we turn on: every feature a kernel's capabilities can need, where the device has it.
        let mut e11 = vk::PhysicalDeviceVulkan11Features::default()
            .storage_buffer16_bit_access(caps.storage16);
        let mut e12 = vk::PhysicalDeviceVulkan12Features::default()
            .storage_buffer8_bit_access(caps.storage8)
            .shader_int8(caps.int8)
            .shader_float16(caps.float16)
            .shader_subgroup_extended_types(caps.subgroup_extended_types)
            .vulkan_memory_model(caps.memory_model);
        let mut e13 = vk::PhysicalDeviceVulkan13Features::default()
            .subgroup_size_control(size_control)
            .compute_full_subgroups(full_subgroups);
        let enabled = vk::PhysicalDeviceFeatures::default()
            .shader_int16(caps.int16)
            .shader_int64(caps.int64)
            .shader_float64(caps.float64);
        let mut e2 = vk::PhysicalDeviceFeatures2::default()
            .features(enabled)
            .push_next(&mut e11)
            .push_next(&mut e12);
        if api13 {
            e2 = e2.push_next(&mut e13);
        }
        let mut ecm = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default()
            .cooperative_matrix(caps.coopmat_f16.is_some() || caps.coopmat_bf16.is_some());
        let mut ebf = Bf16Features::new();
        ebf.shader_bfloat16_type = caps.bf16_type.into();
        ebf.shader_bfloat16_cooperative_matrix = caps.coopmat_bf16.is_some().into();
        let mut enabled_extensions = Vec::new();
        if ecm.cooperative_matrix == vk::TRUE {
            enabled_extensions.push(ash::khr::cooperative_matrix::NAME.as_ptr());
            e2 = e2.push_next(&mut ecm);
        }
        if caps.bf16_type {
            enabled_extensions.push(BF16_EXTENSION.as_ptr());
            e2 = e2.push_next(&mut ebf);
        }
        let priorities = [1.0f32];
        let queues = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(family)
            .queue_priorities(&priorities)];
        let create = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queues)
            .enabled_extension_names(&enabled_extensions)
            .push_next(&mut e2);
        // SAFETY: every feature turned on was reported by the device, and every extension named is
        // one it lists; the create info and the structures it points to outlive the call.
        let device = unsafe { instance.create_device(pd, &create, None) }
            .map_err(|e| vk_error("creating the Vulkan device", e))?;
        // SAFETY: the family and index were requested above.
        let queue = unsafe { device.get_device_queue(family, 0) };

        // Memory: device-local for tensors, host-visible for staging; a device that shares memory
        // with the CPU (an integrated GPU, lavapipe) keeps tensors in host-visible device memory
        // and needs no staging. SAFETY: pd belongs to this instance.
        let mem = unsafe { instance.get_physical_device_memory_properties(pd) };
        let probe_info = vk::BufferCreateInfo::default()
            .size(4096)
            .usage(
                vk::BufferUsageFlags::STORAGE_BUFFER
                    | vk::BufferUsageFlags::TRANSFER_SRC
                    | vk::BufferUsageFlags::TRANSFER_DST,
            )
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        // SAFETY: a valid device and create info; the probe is destroyed right after its query.
        let type_bits = unsafe {
            let probe = device
                .create_buffer(&probe_info, None)
                .map_err(|e| vk_error("creating a buffer", e))?;
            let req = device.get_buffer_memory_requirements(probe);
            device.destroy_buffer(probe, None);
            req.memory_type_bits
        };
        use vk::MemoryPropertyFlags as M;
        let shared = matches!(
            info.device_type,
            VulkanDeviceType::IntegratedGpu | VulkanDeviceType::Cpu
        );
        let uma_type = if shared {
            pick_memory_type(
                &mem,
                type_bits,
                &[
                    M::DEVICE_LOCAL | M::HOST_VISIBLE | M::HOST_COHERENT | M::HOST_CACHED,
                    M::DEVICE_LOCAL | M::HOST_VISIBLE | M::HOST_COHERENT,
                ],
                M::empty(),
            )
        } else {
            None
        };
        let staging_type = pick_memory_type(
            &mem,
            type_bits,
            &[
                M::HOST_VISIBLE | M::HOST_COHERENT | M::HOST_CACHED,
                M::HOST_VISIBLE | M::HOST_COHERENT,
            ],
            M::empty(),
        )
        .ok_or_else(|| Error::Vulkan(format!("{}: no host-visible memory", info.name)))?;
        let (device_type, uma) = match uma_type {
            Some(t) => (t, true),
            None => (
                // Plain device memory, not the host-visible window some drivers offer onto it.
                pick_memory_type(&mem, type_bits, &[M::DEVICE_LOCAL], M::HOST_VISIBLE)
                    .or_else(|| {
                        pick_memory_type(
                            &mem,
                            type_bits,
                            &[M::DEVICE_LOCAL, M::empty()],
                            M::empty(),
                        )
                    })
                    .ok_or_else(|| Error::Vulkan(format!("{}: no device memory", info.name)))?,
                false,
            ),
        };
        let alloc = Allocator::new([device_type, staging_type], [uma, true], caps.max_buffer);

        // Descriptor set and pipeline layouts, by the number of storage buffers.
        let mut set_layouts = Vec::new();
        let mut pipeline_layouts = Vec::new();
        for n in 0..=MAX_BINDINGS {
            let bindings: Vec<_> = (0..n as u32)
                .map(|i| {
                    vk::DescriptorSetLayoutBinding::default()
                        .binding(i)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .descriptor_count(1)
                        .stage_flags(vk::ShaderStageFlags::COMPUTE)
                })
                .collect();
            let info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
            // SAFETY: a valid device and create info.
            let set_layout = unsafe { device.create_descriptor_set_layout(&info, None) }
                .map_err(|e| vk_error("creating a descriptor set layout", e))?;
            let ranges = [vk::PushConstantRange::default()
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
                .offset(0)
                .size(PUSH_BYTES as u32)];
            let set_layouts_one = [set_layout];
            let info = vk::PipelineLayoutCreateInfo::default()
                .set_layouts(&set_layouts_one)
                .push_constant_ranges(&ranges);
            // SAFETY: a valid device and create info.
            let layout = unsafe { device.create_pipeline_layout(&info, None) }
                .map_err(|e| vk_error("creating a pipeline layout", e))?;
            set_layouts.push(set_layout);
            pipeline_layouts.push(layout);
        }

        // The pipeline cache, from its file where one is named and was written by this device and
        // driver.
        let mut cache_header = [0u8; 32];
        cache_header[0..4].copy_from_slice(&32u32.to_le_bytes());
        cache_header[4..8].copy_from_slice(&1u32.to_le_bytes());
        cache_header[8..12].copy_from_slice(&props.vendor_id.to_le_bytes());
        cache_header[12..16].copy_from_slice(&props.device_id.to_le_bytes());
        cache_header[16..32].copy_from_slice(&props.pipeline_cache_uuid);
        let cache_path = cache_file(info.ordinal);
        let initial = cache_path
            .as_ref()
            .and_then(|p| read_cache(p, &cache_header))
            .unwrap_or_default();
        let cache_info = vk::PipelineCacheCreateInfo::default().initial_data(&initial);
        // SAFETY: the initial data is this device's own cache data (its header checked above), or
        // empty.
        let cache = unsafe { device.create_pipeline_cache(&cache_info, None) }
            .map_err(|e| vk_error("creating a pipeline cache", e))?;

        let pool_info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(family)
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        // SAFETY: a valid device and create info.
        let cmd_pool = unsafe { device.create_command_pool(&pool_info, None) }
            .map_err(|e| vk_error("creating a command pool", e))?;

        let seed: u64 = rand::random();
        use rand::SeedableRng;
        Ok(Self {
            info,
            caps,
            uma,
            device,
            queue,
            set_layouts,
            pipeline_layouts,
            alloc: Mutex::new(alloc),
            exec: Mutex::new(Exec {
                cmd_pool,
                spare_cmds: Vec::new(),
                spare_fences: Vec::new(),
                spare_pools: Vec::new(),
                current: None,
                in_flight: VecDeque::new(),
            }),
            pipes: Mutex::new(Pipelines {
                cache,
                modules: HashMap::new(),
                pipelines: HashMap::new(),
                dirty: false,
                built: 0,
                last_save: None,
                save_interval: DEFAULT_SAVE_INTERVAL,
            }),
            recording: AtomicU64::new(1),
            nonempty: AtomicBool::new(false),
            submitted: AtomicU64::new(0),
            completed: AtomicU64::new(0),
            cache_path: Mutex::new(cache_path),
            save_lock: Mutex::new(()),
            cache_header,
            rng: Mutex::new((seed, rand::rngs::StdRng::seed_from_u64(seed))),
            lost: OnceLock::new(),
            #[cfg(test)]
            fail_next_submit: AtomicBool::new(false),
        })
    }

    /// The kernel of this name, where the device can run it.
    pub(crate) fn kernel(&self, name: &str) -> Option<&'static candle_vulkan_kernels::Kernel> {
        candle_vulkan_kernels::get(name).filter(|k| self.caps.supports(k.needs))
    }

    /// The error every op gets once the device has lost work ([`DeviceInner::mark_lost`]).
    fn check_lost(&self) -> Result<()> {
        match self.lost.get() {
            None => Ok(()),
            Some(why) => Err(Error::Vulkan(format!(
                "{}: the device takes no more work since {why}; the results of the ops recorded \
                 before then were lost",
                self.info.name
            ))),
        }
    }

    /// Records that recorded work was lost, so that every later op fails (the first reason is
    /// kept).
    fn mark_lost(&self, why: String) {
        if self.lost.set(why).is_ok() {
            tracing::error!(
                "vulkan: {}: {}; every later op on it fails",
                self.info.name,
                self.lost.get().expect("just set")
            );
        }
    }

    /// Test-only: the next submission fails as if the driver had refused it.
    #[cfg(test)]
    pub(crate) fn fail_next_submit(&self) {
        self.fail_next_submit.store(true, Ordering::SeqCst);
    }

    // -- Memory -----------------------------------------------------------------------------------

    /// A buffer of at least `size` bytes.
    pub(crate) fn alloc(self: &Arc<Self>, kind: MemKind, size: u64) -> Result<Buffer> {
        // A buffer is bound whole, at its rounded size, so that is what must fit the device's
        // limit.
        let bound = super::memory::rounded_size(size);
        if bound > self.caps.max_buffer {
            return Err(Error::Vulkan(format!(
                "{}: a tensor of {size} bytes ({bound} rounded up to a multiple of 256) is larger \
                 than this device's largest buffer ({}, {} bytes); the Vulkan backend keeps each \
                 tensor in one buffer and binds it whole",
                self.info.name, self.caps.max_buffer_limit, self.caps.max_buffer
            )));
        }
        for attempt in 0..3 {
            let result = {
                let mut a = lock(&self.alloc);
                a.collect(&self.device, self.completed.load(Ordering::SeqCst));
                a.alloc(&self.device, kind, size)
            };
            match result {
                Ok(range) => {
                    return Ok(Buffer {
                        range: Some(range),
                        device: self.clone(),
                    })
                }
                Err(
                    vk::Result::ERROR_OUT_OF_DEVICE_MEMORY | vk::Result::ERROR_OUT_OF_HOST_MEMORY,
                ) if attempt < 2 => {
                    // Free what pending work holds, then the kept blocks, and try again.
                    self.wait_idle()?;
                    lock(&self.alloc).trim(&self.device);
                }
                Err(e) => return Err(vk_error("allocating device memory", e)),
            }
        }
        unreachable!("the last attempt returns")
    }

    /// Returns a range to the allocator once no pending batch can use it.
    fn release(&self, range: Range) {
        let tag = if self.nonempty.load(Ordering::SeqCst) {
            self.recording.load(Ordering::SeqCst)
        } else {
            self.submitted.load(Ordering::SeqCst)
        };
        let completed = self.completed.load(Ordering::SeqCst);
        let mut a = lock(&self.alloc);
        if tag <= completed {
            a.free(&self.device, range);
        } else {
            a.release(tag, range);
        }
    }

    /// Bytes held in device memory blocks (in use or kept for reuse).
    pub(crate) fn reserved_bytes(&self) -> u64 {
        lock(&self.alloc).reserved[MemKind::Device as usize]
    }

    // -- Recording --------------------------------------------------------------------------------

    fn begin(&self, exec: &mut Exec) -> Result<()> {
        if exec.current.is_some() {
            return Ok(());
        }
        let cmd = match exec.spare_cmds.pop() {
            Some(c) => c,
            None => {
                let info = vk::CommandBufferAllocateInfo::default()
                    .command_pool(exec.cmd_pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1);
                // SAFETY: the pool belongs to this device and is used under the exec lock.
                unsafe { self.device.allocate_command_buffers(&info) }
                    .map_err(|e| vk_error("allocating a command buffer", e))?[0]
            }
        };
        let begin = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        // SAFETY: the command buffer is in the initial state (new, or reset when its batch was
        // retired).
        unsafe { self.device.begin_command_buffer(cmd, &begin) }
            .map_err(|e| vk_error("beginning a command buffer", e))?;
        exec.current = Some(Batch {
            serial: self.recording.load(Ordering::SeqCst),
            cmd,
            fence: vk::Fence::null(),
            pools: Vec::new(),
            sets_left: 0,
            commands: 0,
            keep: Vec::new(),
        });
        Ok(())
    }

    /// Orders the next command after every earlier one (in this batch and in earlier submissions).
    fn barrier(&self, cmd: vk::CommandBuffer) {
        let barrier = vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(
                vk::AccessFlags::SHADER_READ
                    | vk::AccessFlags::SHADER_WRITE
                    | vk::AccessFlags::TRANSFER_READ
                    | vk::AccessFlags::TRANSFER_WRITE,
            );
        let stages = vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER;
        // SAFETY: cmd is recording, under the exec lock.
        unsafe {
            self.device.cmd_pipeline_barrier(
                cmd,
                stages,
                stages,
                vk::DependencyFlags::empty(),
                &[barrier],
                &[],
                &[],
            )
        };
    }

    /// Counts a recorded command, submitting the batch when it is long.
    fn recorded(&self, exec: &mut Exec) -> Result<()> {
        self.nonempty.store(true, Ordering::SeqCst);
        let batch = exec.current.as_mut().expect("a batch is recording");
        batch.commands += 1;
        if batch.commands >= SUBMIT_EVERY {
            self.submit(exec)?;
        }
        Ok(())
    }

    fn descriptor_set(&self, exec: &mut Exec, n: usize) -> Result<vk::DescriptorSet> {
        let batch = exec.current.as_mut().expect("a batch is recording");
        if batch.sets_left == 0 {
            let pool = match exec.spare_pools.pop() {
                Some(p) => p,
                None => {
                    let sizes = [vk::DescriptorPoolSize {
                        ty: vk::DescriptorType::STORAGE_BUFFER,
                        descriptor_count: SETS_PER_POOL * MAX_BINDINGS as u32,
                    }];
                    let info = vk::DescriptorPoolCreateInfo::default()
                        .max_sets(SETS_PER_POOL)
                        .pool_sizes(&sizes);
                    // SAFETY: a valid device and create info.
                    unsafe { self.device.create_descriptor_pool(&info, None) }
                        .map_err(|e| vk_error("creating a descriptor pool", e))?
                }
            };
            batch.pools.push(pool);
            batch.sets_left = SETS_PER_POOL;
        }
        batch.sets_left -= 1;
        let pool = *batch.pools.last().expect("a pool was just added");
        let layouts = [self.set_layouts[n]];
        let info = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(pool)
            .set_layouts(&layouts);
        // SAFETY: the pool has a set left (counted above) and is used under the exec lock.
        let sets = unsafe { self.device.allocate_descriptor_sets(&info) }
            .map_err(|e| vk_error("allocating a descriptor set", e))?;
        Ok(sets[0])
    }

    /// Records a dispatch of `kernel` (with its specialization constant `spec`) over `groups`
    /// workgroups, binding `buffers` in order and pushing `push`.
    pub(crate) fn dispatch(
        &self,
        kernel: &'static candle_vulkan_kernels::Kernel,
        spec: u32,
        buffers: &[&Buffer],
        push: &[u32],
        groups: [u32; 2],
    ) -> Result<()> {
        self.dispatch_with(kernel, &[spec], buffers, push, [groups[0], groups[1], 1])
    }

    /// Records a dispatch of `kernel` with the specialization constants `specs` (ids 0 up) over
    /// `groups` workgroups in three dimensions, binding `buffers` in order and pushing `push`.
    pub(crate) fn dispatch_with(
        &self,
        kernel: &'static candle_vulkan_kernels::Kernel,
        specs: &[u32],
        buffers: &[&Buffer],
        push: &[u32],
        groups: [u32; 3],
    ) -> Result<()> {
        debug_assert!(push.len() * 4 <= PUSH_BYTES);
        self.check_lost()?;
        let n = buffers.len();
        let pipeline = self.pipeline(kernel, specs, n)?;
        let mut exec = lock(&self.exec);
        self.begin(&mut exec)?;
        let set = self.descriptor_set(&mut exec, n)?;
        let infos: Vec<[vk::DescriptorBufferInfo; 1]> = buffers
            .iter()
            .map(|b| {
                [vk::DescriptorBufferInfo {
                    buffer: b.vk_buffer(),
                    offset: b.offset(),
                    range: b.size(),
                }]
            })
            .collect();
        let writes: Vec<_> = infos
            .iter()
            .enumerate()
            .map(|(i, info)| {
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(i as u32)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(info)
            })
            .collect();
        let mut bytes = [0u8; PUSH_BYTES];
        for (i, v) in push.iter().enumerate() {
            bytes[i * 4..i * 4 + 4].copy_from_slice(&v.to_ne_bytes());
        }
        let cmd = exec.current.as_ref().expect("a batch is recording").cmd;
        let layout = self.pipeline_layouts[n];
        // SAFETY: the set is fresh and not yet bound; the buffers are live and stay so until the
        // batch completes (their release waits for it); cmd is recording under the exec lock; the
        // push block fits the layout's range.
        unsafe {
            self.device.update_descriptor_sets(&writes, &[]);
            self.barrier(cmd);
            self.device
                .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipeline);
            self.device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                layout,
                0,
                &[set],
                &[],
            );
            self.device.cmd_push_constants(
                cmd,
                layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                &bytes[..push.len().max(1) * 4],
            );
            self.device
                .cmd_dispatch(cmd, groups[0], groups[1], groups[2]);
        }
        self.recorded(&mut exec)
    }

    /// Records a copy of `size` bytes between buffers.
    pub(crate) fn copy(
        &self,
        src: &Buffer,
        src_offset: u64,
        dst: &Buffer,
        dst_offset: u64,
        size: u64,
    ) -> Result<()> {
        if size == 0 {
            return Ok(());
        }
        self.check_lost()?;
        let mut exec = lock(&self.exec);
        self.begin(&mut exec)?;
        let cmd = exec.current.as_ref().expect("a batch is recording").cmd;
        let region = vk::BufferCopy {
            src_offset: src.offset() + src_offset,
            dst_offset: dst.offset() + dst_offset,
            size,
        };
        // SAFETY: both ranges lie in their buffers, which outlive the batch; cmd is recording under
        // the exec lock.
        unsafe {
            self.barrier(cmd);
            self.device
                .cmd_copy_buffer(cmd, src.vk_buffer(), dst.vk_buffer(), &[region]);
        }
        self.recorded(&mut exec)
    }

    /// Records the zeroing of a whole buffer.
    pub(crate) fn zero(&self, dst: &Buffer) -> Result<()> {
        self.check_lost()?;
        let mut exec = lock(&self.exec);
        self.begin(&mut exec)?;
        let cmd = exec.current.as_ref().expect("a batch is recording").cmd;
        // SAFETY: ranges are 256-byte aligned and sized, as vkCmdFillBuffer needs; cmd is recording
        // under the lock.
        unsafe {
            self.barrier(cmd);
            self.device
                .cmd_fill_buffer(cmd, dst.vk_buffer(), dst.offset(), dst.size(), 0);
        }
        self.recorded(&mut exec)
    }

    /// Keeps a buffer alive until the current batch completes.
    fn keep(&self, exec: &mut Exec, buffer: Buffer) {
        exec.current
            .as_mut()
            .expect("a batch is recording")
            .keep
            .push(buffer);
    }

    // -- Submission and completion ----------------------------------------------------------------

    fn submit(&self, exec: &mut Exec) -> Result<()> {
        let Some(mut batch) = exec.current.take() else {
            return Ok(());
        };
        if batch.commands == 0 {
            exec.current = Some(batch);
            return Ok(());
        }
        match self.end_and_submit(exec, batch.cmd) {
            Ok(fence) => {
                batch.fence = fence;
                let serial = batch.serial;
                exec.in_flight.push_back(batch);
                // In this order, so that a buffer dropped meanwhile is tagged with this serial or a
                // later one.
                self.submitted.store(serial, Ordering::SeqCst);
                self.nonempty.store(false, Ordering::SeqCst);
                self.recording.store(serial + 1, Ordering::SeqCst);
                self.retire_done(exec, false)
            }
            Err(e) => {
                self.mark_lost(format!(
                    "a batch of {} commands failed ({e})",
                    batch.commands
                ));
                self.abandon(exec, batch);
                Err(e)
            }
        }
    }

    /// Ends a batch's command buffer and submits it, returning the fence it signals.
    fn end_and_submit(&self, exec: &mut Exec, cmd: vk::CommandBuffer) -> Result<vk::Fence> {
        // Make the batch's writes visible to the host, for the reads that follow its fence.
        let to_host = vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(vk::AccessFlags::HOST_READ);
        // SAFETY: the command buffer is recording, under the exec lock.
        unsafe {
            self.device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::HOST,
                vk::DependencyFlags::empty(),
                &[to_host],
                &[],
                &[],
            );
            self.device
                .end_command_buffer(cmd)
                .map_err(|e| vk_error("ending a command buffer", e))?;
        }
        let fence = match exec.spare_fences.pop() {
            Some(f) => f,
            None => {
                // SAFETY: a valid device.
                unsafe {
                    self.device
                        .create_fence(&vk::FenceCreateInfo::default(), None)
                }
                .map_err(|e| vk_error("creating a fence", e))?
            }
        };
        #[cfg(test)]
        if self.fail_next_submit.swap(false, Ordering::SeqCst) {
            exec.spare_fences.push(fence);
            return Err(vk_error(
                "submitting to the queue",
                vk::Result::ERROR_OUT_OF_DEVICE_MEMORY,
            ));
        }
        let cmds = [cmd];
        let submit = vk::SubmitInfo::default().command_buffers(&cmds);
        // SAFETY: the queue is used under the exec lock; the command buffer is executable and the
        // fence unsignaled.
        if let Err(e) = unsafe { self.device.queue_submit(self.queue, &[submit], fence) } {
            // The fence was not submitted, so it is still unsignaled and can be used again.
            exec.spare_fences.push(fence);
            return Err(vk_error("submitting to the queue", e));
        }
        Ok(fence)
    }

    /// Puts away a batch that could not be submitted. None of its commands ran: the op that
    /// recorded the last of them gets the error, the tensors those commands were to write keep
    /// whatever they held, and the device is marked lost ([`DeviceInner::mark_lost`]), so that
    /// every later op fails rather than read them. Its command buffer and descriptor pools are reset for reuse, and its
    /// serial is retired once every earlier batch has completed, so that `completed` still means
    /// that every batch up to it is done, and the buffers released against it (its staging ones
    /// among them, which no other batch uses) go back to the pool. If the earlier batches cannot be
    /// waited for (a lost device), the serial is not retired and those buffers stay pending.
    fn abandon(&self, exec: &mut Exec, batch: Batch) {
        let serial = batch.serial;
        let earlier_done = self.retire_done(exec, true).is_ok();
        // SAFETY: the command buffer is not pending (it was never submitted) and its pool allows
        // resetting one buffer; the descriptor pools' sets are used by no pending command.
        let reset = unsafe {
            self.device
                .reset_command_buffer(batch.cmd, vk::CommandBufferResetFlags::empty())
                .and_then(|_| {
                    batch.pools.iter().try_for_each(|p| {
                        self.device
                            .reset_descriptor_pool(*p, vk::DescriptorPoolResetFlags::empty())
                    })
                })
        };
        match reset {
            Ok(()) => {
                exec.spare_cmds.push(batch.cmd);
                exec.spare_pools.extend(batch.pools);
            }
            Err(e) => tracing::warn!("vulkan: resetting a batch that failed to submit: {e}"),
        }
        self.submitted.store(serial, Ordering::SeqCst);
        self.nonempty.store(false, Ordering::SeqCst);
        self.recording.store(serial + 1, Ordering::SeqCst);
        if earlier_done {
            self.completed.store(serial, Ordering::SeqCst);
        }
        drop(batch.keep);
        lock(&self.alloc).collect(&self.device, self.completed.load(Ordering::SeqCst));
    }

    /// Retires the submitted batches that have completed: all of them, waiting, with `wait`.
    fn retire_done(&self, exec: &mut Exec, wait: bool) -> Result<()> {
        let mut retired = false;
        while let Some(batch) = exec.in_flight.front() {
            let fence = batch.fence;
            if wait {
                // SAFETY: the fence was submitted with the batch and is waited on under the exec
                // lock.
                if let Err(e) = unsafe { self.device.wait_for_fences(&[fence], true, u64::MAX) } {
                    self.mark_lost(format!("waiting for the GPU failed ({e})"));
                    return Err(vk_error("waiting for the GPU", e));
                }
            } else {
                // SAFETY: as above.
                let done = match unsafe { self.device.get_fence_status(fence) } {
                    Ok(done) => done,
                    Err(e) => {
                        self.mark_lost(format!("checking a fence failed ({e})"));
                        return Err(vk_error("checking a fence", e));
                    }
                };
                if !done {
                    break;
                }
            }
            let batch = exec.in_flight.pop_front().expect("checked above");
            // SAFETY: the batch has completed: its command buffer, fence and descriptor pools are
            // idle.
            unsafe {
                self.device
                    .reset_command_buffer(batch.cmd, vk::CommandBufferResetFlags::empty())
                    .map_err(|e| vk_error("resetting a command buffer", e))?;
                self.device
                    .reset_fences(&[batch.fence])
                    .map_err(|e| vk_error("resetting a fence", e))?;
                for pool in &batch.pools {
                    self.device
                        .reset_descriptor_pool(*pool, vk::DescriptorPoolResetFlags::empty())
                        .map_err(|e| vk_error("resetting a descriptor pool", e))?;
                }
            }
            exec.spare_cmds.push(batch.cmd);
            exec.spare_fences.push(batch.fence);
            exec.spare_pools.extend(batch.pools);
            self.completed.store(batch.serial, Ordering::SeqCst);
            drop(batch.keep);
            retired = true;
        }
        if retired {
            lock(&self.alloc).collect(&self.device, self.completed.load(Ordering::SeqCst));
        }
        Ok(())
    }

    /// Submits what is recorded and waits until the device has run everything.
    pub(crate) fn wait_idle(&self) -> Result<()> {
        self.check_lost()?;
        {
            let mut exec = lock(&self.exec);
            self.submit(&mut exec)?;
            self.retire_done(&mut exec, true)?;
        }
        self.save_pipeline_cache_if_due();
        Ok(())
    }

    // -- Host transfers ---------------------------------------------------------------------------

    /// Writes `data` into `dst` at `offset`. With `fresh`, `dst` is a new buffer no command has
    /// used yet; otherwise the write is ordered after the commands recorded before it.
    pub(crate) fn upload(
        self: &Arc<Self>,
        dst: &Buffer,
        offset: u64,
        data: &[u8],
        fresh: bool,
    ) -> Result<()> {
        if data.is_empty() {
            return Ok(());
        }
        self.check_lost()?;
        if dst.is_mapped() {
            if !fresh {
                self.wait_idle()?;
            }
            // SAFETY: the buffer is mapped and no pending command uses it (it is fresh, or the
            // device is idle).
            unsafe { dst.range().mapped_slice_mut(offset, data.len()) }.copy_from_slice(data);
            return Ok(());
        }
        let mut done = 0u64;
        let mut chunks = 0u32;
        while done < data.len() as u64 {
            let len = (data.len() as u64 - done).min(STAGING_CHUNK);
            let staging = self.alloc(MemKind::Staging, len)?;
            // SAFETY: the staging buffer is fresh, mapped and owned here.
            unsafe { staging.range().mapped_slice_mut(0, len as usize) }
                .copy_from_slice(&data[done as usize..(done + len) as usize]);
            self.copy(&staging, 0, dst, offset + done, len)?;
            {
                let mut exec = lock(&self.exec);
                if exec.current.is_some() {
                    self.keep(&mut exec, staging);
                }
                // Else the copy's batch was just submitted, and dropping the staging buffer tags it
                // with that batch's serial.
            }
            done += len;
            chunks += 1;
            if chunks.is_multiple_of(8) {
                // Bound the staging memory a large upload holds.
                self.wait_idle()?;
            }
        }
        Ok(())
    }

    /// Reads `len` bytes of `src` at `offset`, after every command recorded before.
    pub(crate) fn download(
        self: &Arc<Self>,
        src: &Buffer,
        offset: u64,
        len: usize,
    ) -> Result<Vec<u8>> {
        self.check_lost()?;
        let mut out = vec![0u8; len];
        if len == 0 {
            return Ok(out);
        }
        if src.is_mapped() {
            self.wait_idle()?;
            // SAFETY: the buffer is mapped and the device idle, its writes made visible to the host
            // by the batch's final barrier.
            out.copy_from_slice(unsafe { src.range().mapped_slice(offset, len) });
            return Ok(out);
        }
        let mut done = 0usize;
        while done < len {
            let n = (len - done).min(STAGING_CHUNK as usize);
            let staging = self.alloc(MemKind::Staging, n as u64)?;
            self.copy(src, offset + done as u64, &staging, 0, n as u64)?;
            self.wait_idle()?;
            // SAFETY: the copy has completed and its writes are visible to the host.
            out[done..done + n].copy_from_slice(unsafe { staging.range().mapped_slice(0, n) });
            done += n;
        }
        Ok(out)
    }

    // -- Pipelines --------------------------------------------------------------------------------

    fn pipeline(
        &self,
        kernel: &'static candle_vulkan_kernels::Kernel,
        specs: &[u32],
        bindings: usize,
    ) -> Result<vk::Pipeline> {
        assert!(
            specs.len() <= MAX_SPEC,
            "{} specialization constants",
            specs.len()
        );
        let mut key: SpecKey = ([0; MAX_SPEC], specs.len());
        key.0[..specs.len()].copy_from_slice(specs);
        let mut pipes = lock(&self.pipes);
        if let Some(p) = pipes.pipelines.get(&(kernel.name, key)) {
            return Ok(*p);
        }
        let module = match pipes.modules.get(kernel.name) {
            Some(m) => *m,
            None => {
                if !self.caps.supports(kernel.needs) {
                    return Err(Error::Vulkan(format!(
                        "{}: the device lacks a feature the {} kernel needs",
                        self.info.name, kernel.name
                    )));
                }
                let words: Vec<u32> = kernel
                    .spirv
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| u32::from_le_bytes(*c))
                    .collect();
                let info = vk::ShaderModuleCreateInfo::default().code(&words);
                // SAFETY: the words are a valid SPIR-V module, compiled by glslc for Vulkan 1.2,
                // and every capability it declares is one whose device feature the device has and
                // was created with: `needs` is read from those capabilities at build time, checked
                // just above, and every feature it covers is enabled in `DeviceInner::new` when
                // present.
                let m = unsafe { self.device.create_shader_module(&info, None) }
                    .map_err(|e| vk_error(&format!("creating the {} shader", kernel.name), e))?;
                pipes.modules.insert(kernel.name, m);
                m
            }
        };
        let entries: Vec<vk::SpecializationMapEntry> = (0..specs.len() as u32)
            .map(|i| vk::SpecializationMapEntry {
                constant_id: i,
                offset: i * 4,
                size: 4,
            })
            .collect();
        let spec_data: Vec<u8> = specs.iter().flat_map(|v| v.to_ne_bytes()).collect();
        let spec_info = vk::SpecializationInfo::default()
            .map_entries(&entries)
            .data(&spec_data);
        // Kernels that reduce over subgroups or share cooperative matrices across one run whole
        // subgroups of the size the host planned for (Caps::subgroup_size).
        let subgroups = kernel.needs
            & (candle_vulkan_kernels::NEEDS_SUBGROUP_ARITHMETIC
                | candle_vulkan_kernels::NEEDS_COOPMAT)
            != 0;
        let mut flags = vk::PipelineShaderStageCreateFlags::empty();
        if subgroups && self.caps.full_subgroups {
            flags |= vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS;
        }
        let mut required = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default()
            .required_subgroup_size(self.caps.required_subgroup_size.unwrap_or(0));
        let mut stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(module)
            .name(c"main")
            .specialization_info(&spec_info)
            .flags(flags);
        if subgroups && self.caps.required_subgroup_size.is_some() {
            stage = stage.push_next(&mut required);
        }
        let info = vk::ComputePipelineCreateInfo::default()
            .stage(stage)
            .layout(self.pipeline_layouts[bindings]);
        // SAFETY: the module, layout and cache belong to this device; the cache is used under the
        // pipes lock.
        let pipeline = unsafe {
            self.device
                .create_compute_pipelines(pipes.cache, &[info], None)
        }
        .map_err(|(_, e)| vk_error(&format!("creating the {} pipeline", kernel.name), e))?[0];
        pipes.pipelines.insert((kernel.name, key), pipeline);
        pipes.dirty = true;
        pipes.built += 1;
        Ok(pipeline)
    }

    fn save_pipeline_cache_if_due(&self) {
        let due = {
            let pipes = lock(&self.pipes);
            pipes.dirty
                && lock(&self.cache_path).is_some()
                && pipes
                    .last_save
                    .is_none_or(|t| t.elapsed() > pipes.save_interval)
        };
        if due {
            if let Err(e) = self.save_pipeline_cache() {
                tracing::warn!("vulkan: saving the pipeline cache: {e}");
            }
        }
    }

    /// Sets the least time between two writes of the pipeline cache at sync points (2 s unless
    /// set), for tests.
    pub(crate) fn set_cache_save_interval(&self, interval: std::time::Duration) {
        lock(&self.pipes).save_interval = interval;
    }

    /// Keeps the pipeline cache in `path` from now on: what the file holds (if this device and
    /// driver wrote it) is merged into what the device has built, and the cache is written there at
    /// sync points and by [`DeviceInner::save_pipeline_cache`].
    fn use_cache_file(&self, path: Option<PathBuf>) {
        if let Some(data) = path
            .as_ref()
            .and_then(|p| read_cache(p, &self.cache_header))
        {
            let info = vk::PipelineCacheCreateInfo::default().initial_data(&data);
            let pipes = lock(&self.pipes);
            // SAFETY: the data is this device's own cache data (its header checked); the new cache
            // is merged into the device's, used under the pipes lock, then destroyed.
            let merged = unsafe {
                self.device
                    .create_pipeline_cache(&info, None)
                    .and_then(|from| {
                        let r = self.device.merge_pipeline_caches(pipes.cache, &[from]);
                        self.device.destroy_pipeline_cache(from, None);
                        r
                    })
            };
            if let Err(e) = merged {
                tracing::warn!("vulkan: loading the pipeline cache: {e}");
            }
        }
        *lock(&self.cache_path) = path;
    }

    /// Writes the pipeline cache to its file ([`set_pipeline_cache_path`], else the one
    /// `CANDLE_VULKAN_PIPELINE_CACHE` names, with `.N` added for device N past the first), if it
    /// has one.
    ///
    /// One save at a time (they share a temporary file); the cache counts as saved only once the
    /// file is written, and only if no pipeline was built after its data was read.
    pub(crate) fn save_pipeline_cache(&self) -> Result<()> {
        let _saving = lock(&self.save_lock);
        let Some(path) = lock(&self.cache_path).clone() else {
            return Ok(());
        };
        let (data, built) = {
            let mut pipes = lock(&self.pipes);
            // SAFETY: the cache is used under the pipes lock.
            let data = unsafe { self.device.get_pipeline_cache_data(pipes.cache) }
                .map_err(|e| vk_error("reading the pipeline cache", e))?;
            // A failed write is not tried again before the interval either.
            pipes.last_save = Some(std::time::Instant::now());
            (data, pipes.built)
        };
        // A driver that keeps no cache (lavapipe's bare header) has nothing to write.
        if data.len() >= 32 && data[..32] == self.cache_header {
            let mut tmp = path.clone().into_os_string();
            tmp.push(format!(".tmp{}", std::process::id()));
            if let Err(e) = std::fs::write(&tmp, &data).and_then(|_| std::fs::rename(&tmp, &path)) {
                let _ = std::fs::remove_file(&tmp);
                return Err(Error::Vulkan(format!("writing {}: {e}", path.display())));
            }
        }
        let mut pipes = lock(&self.pipes);
        if pipes.built == built {
            pipes.dirty = false;
        }
        Ok(())
    }
}

// -------------------------------------------------------------------------------------------------
// Buffers.

/// A range of device (or staging) memory, returned to the allocator when dropped, once no pending
/// batch can use it.
pub(crate) struct Buffer {
    range: Option<Range>,
    device: Arc<DeviceInner>,
}

impl Buffer {
    fn range(&self) -> &Range {
        self.range.as_ref().expect("a live buffer has its range")
    }

    pub(crate) fn vk_buffer(&self) -> vk::Buffer {
        self.range().block.buffer
    }

    pub(crate) fn offset(&self) -> u64 {
        self.range().offset
    }

    /// The size in bytes (rounded up from what was asked).
    pub(crate) fn size(&self) -> u64 {
        self.range().size
    }

    fn is_mapped(&self) -> bool {
        self.range().block.is_mapped()
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        if let Some(range) = self.range.take() {
            self.device.release(range);
        }
    }
}

impl std::fmt::Debug for Buffer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Buffer({} bytes at {})", self.size(), self.offset())
    }
}

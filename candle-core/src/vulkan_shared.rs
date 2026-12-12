//! Vulkan types and counters that exist whether or not the `vulkan` feature is built, so that code
//! can name them either way: the description of a device, and the counters of ops that ran on the
//! CPU for a Vulkan device.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Mutex;

/// The kind of a Vulkan physical device (`VkPhysicalDeviceType`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum VulkanDeviceType {
    DiscreteGpu,
    IntegratedGpu,
    VirtualGpu,
    Cpu,
    Other,
}

/// A Vulkan device as [`list_devices`](crate::vulkan::list_devices) reports it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VulkanDeviceInfo {
    /// The ordinal `Device::new_vulkan` takes: discrete GPUs first, then integrated, virtual and
    /// other GPUs, then software (CPU) devices, each group in the driver's order.
    pub ordinal: usize,
    pub name: String,
    pub vendor_id: u32,
    pub device_id: u32,
    pub device_type: VulkanDeviceType,
    /// The driver's name (`radv`, `NVIDIA`, `llvmpipe`), where it reports one.
    pub driver: String,
    /// The Vulkan version the device supports, as (major, minor, patch).
    pub api_version: (u32, u32, u32),
    /// The size of its largest device-local memory heap, in bytes.
    pub memory: u64,
    /// Its PCI address as `domain:bus:device.function` in hexadecimal (`0000:01:00.0`), where the
    /// driver reports it (`VK_EXT_pci_bus_info`).
    pub pci_address: Option<String>,
}

impl VulkanDeviceInfo {
    /// Whether the device is a GPU sharing memory with the CPU
    /// (`VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU`).
    pub fn is_integrated(&self) -> bool {
        self.device_type == VulkanDeviceType::IntegratedGpu
    }
}

struct Fallbacks {
    counts: BTreeMap<&'static str, u64>,
    logged: BTreeSet<&'static str>,
}

static FALLBACKS: Mutex<Fallbacks> = Mutex::new(Fallbacks {
    counts: BTreeMap::new(),
    logged: BTreeSet::new(),
});

fn fallbacks() -> std::sync::MutexGuard<'static, Fallbacks> {
    FALLBACKS.lock().unwrap_or_else(|e| e.into_inner())
}

/// Counts one run of `op` on the CPU for a Vulkan device (its operands down to the host, the CPU
/// op, the result back up), and logs the first for each op. Ops outside candle-core with a
/// Vulkan kernel (candle-nn's) call it when they run on the CPU instead.
pub fn note_fallback(op: &'static str) {
    let first = {
        let mut f = fallbacks();
        *f.counts.entry(op).or_insert(0) += 1;
        f.logged.insert(op)
    };
    if first {
        log_first_fallback(op);
    }
}

#[cfg(feature = "vulkan")]
fn log_first_fallback(op: &'static str) {
    tracing::warn!(
        "vulkan: {op} has no Vulkan kernel for this case and runs on the CPU \
         (counted in candle_core::vulkan::fallback_counts)"
    );
}

#[cfg(not(feature = "vulkan"))]
fn log_first_fallback(_op: &'static str) {}

/// How many times each op ran on the CPU for a Vulkan device since the process started (or the last
/// [`reset_fallback_counts`]), by op name, sorted by name.
pub fn fallback_counts() -> Vec<(&'static str, u64)> {
    fallbacks()
        .counts
        .iter()
        .filter(|(_, v)| **v > 0)
        .map(|(k, v)| (*k, *v))
        .collect()
}

/// The number of CPU runs of `op` for a Vulkan device, as [`fallback_counts`] has it.
pub fn fallback_count(op: &str) -> u64 {
    fallbacks().counts.get(op).copied().unwrap_or(0)
}

/// Clears the fallback counters (an op's first-time log is not repeated).
pub fn reset_fallback_counts() {
    fallbacks().counts.clear();
}

//! CUDA fast path for GGUF tiled matmul (prompt/prefill phase).
//! Handles batch > 8 (complement to fast_mmvq which handles batch 1-8).

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

use super::cuda::{QCudaStorage, MATRIX_ROW_PADDING};
use super::GgmlDType;
use crate::cuda_backend::DeviceId;
use crate::{backend::BackendStorage, CudaDevice, CudaStorage, DType, Result, Shape};

use cudarc::driver::{CudaSlice, DevicePtr};

const QK8_1: usize = 32;
const BLOCK_Q8_1_MMQ_SIZE: usize = 4 * QK8_1 + 4 * 4; // 128 qs + 16 scale bytes = 144

#[inline]
fn pad(p: usize, q: usize) -> usize {
    p.div_ceil(q) * q
}

/// Quant types supported by MMQ kernels (same as MMVQ).
fn supports(dtype: GgmlDType) -> bool {
    matches!(
        dtype,
        GgmlDType::Q4_0
            | GgmlDType::Q4_1
            | GgmlDType::Q5_0
            | GgmlDType::Q5_1
            | GgmlDType::Q8_0
            | GgmlDType::Q2K
            | GgmlDType::Q3K
            | GgmlDType::Q4K
            | GgmlDType::Q5K
            | GgmlDType::Q6K
    )
}

/// qk (block quantization size) per dtype.
fn qk_for(dtype: GgmlDType) -> usize {
    match dtype {
        GgmlDType::Q4_0 | GgmlDType::Q4_1 | GgmlDType::Q5_0 | GgmlDType::Q5_1 | GgmlDType::Q8_0 => {
            32
        }
        GgmlDType::Q2K | GgmlDType::Q3K | GgmlDType::Q4K | GgmlDType::Q5K | GgmlDType::Q6K => 256,
        _ => unreachable!(),
    }
}

// ds_layout mapping: which Q8_1_mmq scale layout to use per weight type.
enum DsLayout {
    D4,
    DS4,
    D2S6,
}

fn ds_layout_for(dtype: GgmlDType) -> DsLayout {
    match dtype {
        GgmlDType::Q4_0 | GgmlDType::Q4_1 => DsLayout::DS4,
        GgmlDType::Q5_0 => DsLayout::D4,
        GgmlDType::Q5_1 => DsLayout::DS4,
        GgmlDType::Q8_0 => DsLayout::D4,
        GgmlDType::Q2K => DsLayout::D2S6,
        GgmlDType::Q3K => DsLayout::D4,
        GgmlDType::Q4K | GgmlDType::Q5K => DsLayout::DS4,
        GgmlDType::Q6K => DsLayout::D4,
        _ => unreachable!(),
    }
}

type QuantizeLauncher = unsafe extern "C" fn(
    x: *const std::ffi::c_void,
    ids: *const i32,
    vy: *mut std::ffi::c_void,
    type_x: i32,
    ne00: i64,
    s01: i64,
    s02: i64,
    s03: i64,
    ne0: i64,
    ne1: i64,
    ne2: i64,
    ne3: i64,
    stream: *mut std::ffi::c_void,
);

fn quantize_launcher(layout: DsLayout) -> QuantizeLauncher {
    use candle_kernels::ffi;
    match layout {
        DsLayout::D4 => ffi::launch_mmq_quantize_q8_1_D4,
        DsLayout::DS4 => ffi::launch_mmq_quantize_q8_1_DS4,
        DsLayout::D2S6 => ffi::launch_mmq_quantize_q8_1_D2S6,
    }
}

type MmqLauncher = unsafe extern "C" fn(
    tmp_fixup: *mut std::ffi::c_void,
    x: *const std::ffi::c_void,
    y: *const std::ffi::c_void,
    dst: *mut std::ffi::c_void,
    ncols_x: i64,
    nrows_x: i64,
    ncols_y: i64,
    stride_row_x: i64,
    stride_col_dst: i64,
    cc: i32,
    nsm: i32,
    smpbo: i64,
    warp_size: i32,
    stream: *mut std::ffi::c_void,
);

fn mmq_launcher(dtype: GgmlDType) -> Option<MmqLauncher> {
    use candle_kernels::ffi;
    let f: MmqLauncher = match dtype {
        GgmlDType::Q4_0 => ffi::launch_mmq_gguf_q4_0,
        GgmlDType::Q4_1 => ffi::launch_mmq_gguf_q4_1,
        GgmlDType::Q5_0 => ffi::launch_mmq_gguf_q5_0,
        GgmlDType::Q5_1 => ffi::launch_mmq_gguf_q5_1,
        GgmlDType::Q8_0 => ffi::launch_mmq_gguf_q8_0,
        GgmlDType::Q2K => ffi::launch_mmq_gguf_q2_k,
        GgmlDType::Q3K => ffi::launch_mmq_gguf_q3_k,
        GgmlDType::Q4K => ffi::launch_mmq_gguf_q4_k,
        GgmlDType::Q5K => ffi::launch_mmq_gguf_q5_k,
        GgmlDType::Q6K => ffi::launch_mmq_gguf_q6_k,
        _ => return None,
    };
    Some(f)
}

// ---------------------------------------------------------------------------
// Per-device workspaces (grows-only, reused across calls).
// ---------------------------------------------------------------------------

struct WorkspaceSlot {
    slice: CudaSlice<u8>,
    cap: usize,
}

type WsMap = Mutex<HashMap<DeviceId, &'static Mutex<WorkspaceSlot>>>;

static MMQ_WORKSPACE: OnceLock<WsMap> = OnceLock::new();
static FIXUP_WORKSPACE: OnceLock<WsMap> = OnceLock::new();

fn workspace_ensure(
    ws: &'static OnceLock<WsMap>,
    dev: &CudaDevice,
    bytes: usize,
) -> Result<(u64, std::sync::MutexGuard<'static, WorkspaceSlot>)> {
    let map = ws.get_or_init(|| Mutex::new(HashMap::new()));
    let device_key = dev.id();
    let device_mtx: &'static Mutex<WorkspaceSlot> = {
        let mut guard = map.lock().unwrap();
        match guard.get(&device_key).copied() {
            Some(mtx) => mtx,
            None => {
                let slice = unsafe { dev.alloc::<u8>(bytes.max(1))? };
                let leaked = Box::leak(Box::new(Mutex::new(WorkspaceSlot {
                    slice,
                    cap: bytes.max(1),
                })));
                guard.insert(device_key, leaked);
                leaked
            }
        }
    };
    let mut slot = device_mtx.lock().unwrap();
    if slot.cap < bytes {
        slot.slice = unsafe { dev.alloc::<u8>(bytes)? };
        slot.cap = bytes;
    }
    let ptr = slot.slice.device_ptr(slot.slice.stream()).0;
    Ok((ptr, slot))
}

// ---------------------------------------------------------------------------
// Per-device info cache (compute capability, SM count, etc.)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct DeviceInfo {
    cc: i32,
    nsm: i32,
    smpbo: i64,
    warp_size: i32,
}

static DEVICE_INFO: OnceLock<Mutex<HashMap<DeviceId, DeviceInfo>>> = OnceLock::new();

fn get_device_info(dev: &CudaDevice) -> DeviceInfo {
    use cudarc::driver::{result, sys};
    let map = DEVICE_INFO.get_or_init(|| Mutex::new(HashMap::new()));
    let key = dev.id();
    let mut guard = map.lock().unwrap();
    if let Some(info) = guard.get(&key) {
        return *info;
    }
    let cu_device = dev.cuda_stream().context().cu_device();
    let major = unsafe {
        result::device::get_attribute(
            cu_device,
            sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
        )
    }
    .unwrap_or(8);
    let minor = unsafe {
        result::device::get_attribute(
            cu_device,
            sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
        )
    }
    .unwrap_or(0);
    let nsm = unsafe {
        result::device::get_attribute(
            cu_device,
            sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
        )
    }
    .unwrap_or(1);
    let smpbo = unsafe {
        result::device::get_attribute(
            cu_device,
            sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN,
        )
    }
    .unwrap_or(49152);
    let warp_size = unsafe {
        result::device::get_attribute(
            cu_device,
            sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_WARP_SIZE,
        )
    }
    .unwrap_or(32);
    let info = DeviceInfo {
        cc: major * 100 + minor * 10,
        nsm,
        smpbo: smpbo as i64,
        warp_size,
    };
    guard.insert(key, info);
    info
}

// ---------------------------------------------------------------------------
// Public entry point
// ---------------------------------------------------------------------------

/// Try the fast MMQ path. Returns `Ok(None)` when the fast path is not applicable:
/// - unsupported quant dtype
/// - batch size 0
/// - non-BF16/F16/F32 input
/// - non-contiguous input
pub fn try_fwd(
    qstorage: &QCudaStorage,
    self_shape: &Shape,
    rhs: &CudaStorage,
    rhs_l: &crate::Layout,
) -> Result<Option<(CudaStorage, Shape)>> {
    let w_dtype = qstorage.dtype();
    if !supports(w_dtype) {
        return Ok(None);
    }
    let input_dtype = rhs.dtype();
    if !matches!(input_dtype, DType::BF16 | DType::F16 | DType::F32) {
        return Ok(None);
    }

    let (nrows, ncols) = self_shape.dims2()?;

    let (b_size, k) = match rhs_l.shape().dims() {
        [b, m, k] => (b * m, *k),
        [b, k] => (*b, *k),
        _ => return Ok(None),
    };
    if ncols != k {
        return Ok(None);
    }
    if b_size == 0 {
        return Ok(None);
    }

    let qk = qk_for(w_dtype);
    if k % qk != 0 {
        return Ok(None);
    }

    let (o1, o2) = match rhs_l.contiguous_offsets() {
        Some(offsets) => offsets,
        None => return Ok(None),
    };

    let dev = qstorage.device();
    let stream = dev.cuda_stream();
    let stream_ptr = stream.cu_stream() as *mut std::ffi::c_void;

    // MMQ quantize expects f32 input. Convert if needed.
    let rhs_f32_storage: Option<CudaStorage> = if input_dtype != DType::F32 {
        let layout_for_cast =
            crate::Layout::contiguous_with_offset(rhs_l.shape(), rhs_l.start_offset());
        Some(rhs.to_dtype(&layout_for_cast, DType::F32)?)
    } else {
        None
    };

    // Get the f32 slice (either original or converted)
    let rhs_f32_ref = rhs_f32_storage.as_ref().unwrap_or(rhs);
    let rhs_f32_slice = rhs_f32_ref.as_cuda_slice::<f32>()?;
    // For the converted case, offset is 0 (to_dtype returns contiguous from 0).
    // For the original f32 case, apply the original offsets.
    let rhs_f32_slice = if rhs_f32_storage.is_some() {
        rhs_f32_slice.slice(..b_size * k)
    } else {
        rhs_f32_slice.slice(o1..o2)
    };
    let rhs_ptr = rhs_f32_slice.device_ptr(&stream).0 as *const std::ffi::c_void;

    // Compute padded dimensions
    let k_padded = pad(k, MATRIX_ROW_PADDING);
    // Must also be multiple of 4*QK8_1 = 128 for block_q8_1_mmq
    let k_padded = pad(k_padded, 4 * QK8_1);

    // Workspace for block_q8_1_mmq quantized activations
    let blocks_per_row = k_padded / (4 * QK8_1);
    let workspace_main = b_size * blocks_per_row * BLOCK_Q8_1_MMQ_SIZE;
    // Extra padding for mmq_x_max (128 for MMA path)
    let workspace_extra = 128 * BLOCK_Q8_1_MMQ_SIZE;
    let workspace_bytes = workspace_main + workspace_extra;

    let (scratch_ptr, _workspace_guard) = workspace_ensure(&MMQ_WORKSPACE, dev, workspace_bytes)?;
    let scratch_ptr = scratch_ptr as *mut std::ffi::c_void;

    // Stream-k fixup workspace
    const MMQ_X_MAX: usize = 128;
    const MMQ_Y_MAX: usize = 128;
    const MAX_SMS: usize = 256;
    let fixup_bytes = MAX_SMS * MMQ_X_MAX * MMQ_Y_MAX * std::mem::size_of::<f32>();
    let (fixup_ptr, _fixup_guard) = workspace_ensure(&FIXUP_WORKSPACE, dev, fixup_bytes)?;
    let fixup_ptr = fixup_ptr as *mut std::ffi::c_void;

    let weight_ptr = qstorage.device_ptr()? as *const std::ffi::c_void;
    let stride_row_x = (k / qk) as i64;
    let di = get_device_info(dev);

    let out = unsafe { dev.alloc::<f32>(nrows * b_size)? };
    let stride_col_dst = nrows as i64;

    let out_ptr = out.device_ptr(&stream).0 as *mut std::ffi::c_void;

    unsafe {
        let quantize = quantize_launcher(ds_layout_for(w_dtype));
        quantize(
            rhs_ptr,
            std::ptr::null(),
            scratch_ptr,
            0,
            k as i64,
            k as i64,
            0,
            0,
            k_padded as i64,
            b_size as i64,
            1,
            1,
            stream_ptr,
        );

        let launcher = mmq_launcher(w_dtype).expect("supports() checked");
        launcher(
            fixup_ptr,
            weight_ptr,
            scratch_ptr as *const std::ffi::c_void,
            out_ptr,
            k as i64,
            nrows as i64,
            b_size as i64,
            stride_row_x,
            stride_col_dst,
            di.cc,
            di.nsm,
            di.smpbo,
            di.warp_size,
            stream_ptr,
        );
    }

    let mut out_shape = rhs_l.shape().dims().to_vec();
    out_shape.pop();
    out_shape.push(nrows);

    let out_storage = CudaStorage::wrap_cuda_slice(out, dev.clone());

    if input_dtype == DType::F32 {
        Ok(Some((out_storage, out_shape.into())))
    } else {
        // Cast f32 output back to input dtype
        let out_layout = crate::Layout::contiguous(Shape::from(out_shape.clone()));
        let cast_storage = out_storage.to_dtype(&out_layout, input_dtype)?;
        Ok(Some((cast_storage, out_shape.into())))
    }
}

fn mmq_moe_launcher(dtype: GgmlDType) -> Option<MmqMoeLauncher> {
    use candle_kernels::ffi;
    let f: MmqMoeLauncher = match dtype {
        GgmlDType::Q4_0 => ffi::launch_mmq_gguf_moe_q4_0,
        GgmlDType::Q4_1 => ffi::launch_mmq_gguf_moe_q4_1,
        GgmlDType::Q5_0 => ffi::launch_mmq_gguf_moe_q5_0,
        GgmlDType::Q5_1 => ffi::launch_mmq_gguf_moe_q5_1,
        GgmlDType::Q8_0 => ffi::launch_mmq_gguf_moe_q8_0,
        GgmlDType::Q2K => ffi::launch_mmq_gguf_moe_q2_k,
        GgmlDType::Q3K => ffi::launch_mmq_gguf_moe_q3_k,
        GgmlDType::Q4K => ffi::launch_mmq_gguf_moe_q4_k,
        GgmlDType::Q5K => ffi::launch_mmq_gguf_moe_q5_k,
        GgmlDType::Q6K => ffi::launch_mmq_gguf_moe_q6_k,
        _ => return None,
    };
    Some(f)
}

type MmqMoeLauncher = unsafe extern "C" fn(
    x: *const std::ffi::c_void,
    y: *const std::ffi::c_void,
    ids_dst: *const i32,
    tiles: *const std::ffi::c_void,
    ntiles: i64,
    dst: *mut std::ffi::c_void,
    ncols_x: i64,
    nrows_x: i64,
    stride_row_x: i64,
    ncols_y: i64,
    stride_col_dst: i64,
    stride_channel_x: i64,
    mmq_x: i64,
    cc: i32,
    warp_size: i32,
    stream: *mut std::ffi::c_void,
);

/// Whether [`moe_fwd`] has a kernel for experts of `dtype`.
pub fn moe_supports(dtype: GgmlDType) -> bool {
    supports(dtype)
}

/// A mixture of experts' product by MMQ, llama.cpp's int8 tensor-core GEMM for a prompt's experts (its
/// `mul_mat_id`): `qstorage` is `(n_experts, n, k)`, `x` f32 rows `(rows, k)` (contiguous). The `ids_src1.len()`
/// (token, choice) pairs are given in expert order: pair `j` reads input row `ids_src1[j]` and writes output row
/// `ids_dst[j]`, and expert `e`'s pairs are `expert_bounds[e]..expert_bounds[e + 1]`, at most `ncols_max` of them.
/// Returns the output `(out_rows, n)` f32, every row written by one pair. It runs over the list of column tiles that
/// hold pairs (as llama.cpp's later MMQ schedules `mul_mat_id`), a block per (tile, row tile), with no stream-k.
#[allow(clippy::too_many_arguments)]
pub fn moe_fwd(
    qstorage: &QCudaStorage,
    (n_experts, n, k): (usize, usize, usize),
    x: &CudaStorage,
    x_l: &crate::Layout,
    ids_src1: &[i32],
    ids_dst: &[i32],
    expert_bounds: &[i32],
    ncols_max: usize,
    out_rows: usize,
) -> Result<CudaStorage> {
    let w_dtype = qstorage.dtype();
    let Some(launcher) = mmq_moe_launcher(w_dtype) else {
        crate::bail!("moe mmq: no kernel for {w_dtype:?}")
    };
    let qk = qk_for(w_dtype);
    if k % qk != 0 || expert_bounds.len() != n_experts + 1 || ids_src1.len() != ids_dst.len() {
        crate::bail!("moe mmq: k {k} or the index arrays do not fit")
    }
    let (Some((o1, o2)), DType::F32) = (x_l.contiguous_offsets(), x.dtype()) else {
        crate::bail!("moe mmq: the input must be contiguous f32")
    };
    if (o2 - o1) % k != 0 {
        crate::bail!("moe mmq: the input is not rows of {k}")
    }
    let pairs = ids_src1.len();
    let dev = qstorage.device();
    let stream = dev.cuda_stream();
    let stream_ptr = stream.cu_stream() as *mut std::ffi::c_void;
    let x_slice = x.as_cuda_slice::<f32>()?.slice(o1..o2);
    let x_ptr = x_slice.device_ptr(&stream).0 as *const std::ffi::c_void;

    // The index arrays (the kernel reads ids_dst only within a tile's pairs).
    let ids_src1 = dev.clone_htod(ids_src1)?;
    let ids_dst = dev.clone_htod(ids_dst)?;
    // The column tiles that hold rows, each expert's in order: (expert, first pair, end, 0).
    // Their width: twice the mean rows an expert, a multiple of 16 from 16 to 64 (32 for Qwen4's 512-token chunks, 8
    // of 256 experts: a 512-token prompt over two GPUs 3,500 at 16, 3,660 at 32, 3,600-3,620 at 48 and 64).
    let mmq_x = (2 * pairs / n_experts.max(1)).div_ceil(16).clamp(1, 4) * 16;
    let mut tiles: Vec<i32> = Vec::with_capacity(4 * (pairs / mmq_x + n_experts));
    for (e, w) in expert_bounds.windows(2).enumerate() {
        let (lo, hi) = (w[0], w[1]);
        let mut c = lo;
        while c < hi {
            tiles.extend_from_slice(&[e as i32, c, hi.min(c + mmq_x as i32), 0]);
            c += mmq_x as i32;
        }
    }
    let ntiles = tiles.len() / 4;
    if ntiles == 0 || ncols_max == 0 {
        let out = dev.alloc_zeros::<f32>(out_rows * n)?;
        return Ok(CudaStorage::wrap_cuda_slice(out, dev.clone()));
    }
    let tiles = dev.clone_htod(&tiles)?;

    let k_padded = pad(pad(k, MATRIX_ROW_PADDING), 4 * QK8_1);
    let blocks_per_row = k_padded / (4 * QK8_1);
    // The gathered rows in a buffer of the call's own (freed after the kernels on the stream): the shared workspace's
    // lock ends with the call, before the kernels read it, which another stream on the device could race.
    // SAFETY: the quantizer writes every gathered row before the kernel reads them; the padding is never summed.
    let scratch = unsafe { dev.alloc::<u8>((pairs + 128) * blocks_per_row * BLOCK_Q8_1_MMQ_SIZE)? };
    let scratch_ptr = scratch.device_ptr(&stream).0 as *mut std::ffi::c_void;
    let di = get_device_info(dev);

    let weight_ptr = qstorage.device_ptr()? as *const std::ffi::c_void;
    // SAFETY: every row of the output is written by the one pair that maps to it.
    let out = unsafe { dev.alloc::<f32>(out_rows * n)? };
    let out_ptr = out.device_ptr(&stream).0 as *mut std::ffi::c_void;
    // SAFETY: ffi; the sizes are checked above, the workspaces hold the gathered rows and a tile's padding, and the
    // index arrays outlive the launches (freed after them on the stream).
    unsafe {
        let quantize = quantize_launcher(ds_layout_for(w_dtype));
        quantize(
            x_ptr,
            ids_src1.device_ptr(&stream).0 as *const i32,
            scratch_ptr,
            0,
            k as i64,
            k as i64,
            0,
            0,
            k_padded as i64,
            pairs as i64,
            1,
            1,
            stream_ptr,
        );
        launcher(
            weight_ptr,
            scratch_ptr as *const std::ffi::c_void,
            ids_dst.device_ptr(&stream).0 as *const i32,
            tiles.device_ptr(&stream).0 as *const std::ffi::c_void,
            ntiles as i64,
            out_ptr,
            k as i64,
            n as i64,
            (k / qk) as i64,
            pairs as i64,
            n as i64,
            (n * k / qk) as i64,
            mmq_x as i64,
            di.cc,
            di.warp_size,
            stream_ptr,
        );
    }
    Ok(CudaStorage::wrap_cuda_slice(out, dev.clone()))
}

//! Candle's Vulkan backend.
//!
//! Tensors live in device memory ([`memory`]), ops are recorded into command buffers and submitted
//! at sync points ([`device`]), and the kernels are the SPIR-V of `candle-vulkan-kernels`. An op
//! with no kernel for its case (its dtype, its layout, or an op not ported yet) runs on the CPU:
//! its operands are read to the host, the CPU backend runs it, and the result is written back, each
//! such run counted by op name in [`fallback_counts`] and the first one of each op logged.
//!
//! The device is opened through the Vulkan loader at run time (`ash`'s `loaded`), so a build with
//! Vulkan runs on a machine without it, on the CPU.

mod device;
mod memory;

use crate::backend::{BackendDevice, BackendStorage};
use crate::op::{BinaryOpT, CmpOp, ReduceOp, UnaryOpT};
use crate::vulkan_shared::note_fallback;
use crate::{CpuStorage, DType, DeviceLocation, Error, Layout, Result, Shape};
use device::{Buffer, DeviceInner};
use memory::MemKind;
use std::sync::Arc;

pub use crate::vulkan_shared::{
    fallback_count, fallback_counts, reset_fallback_counts, VulkanDeviceInfo, VulkanDeviceType,
};
pub use device::list_devices;

/// The most dimensions a kernel takes after merging (the shaders' MAX_DIMS).
const MAX_DIMS: usize = 6;
/// The workgroup size of every kernel (the shaders' WG_SIZE).
const WG_SIZE: usize = 256;

/// A Vulkan device. Every `VulkanDevice` of one ordinal shares one logical device, queue and memory
/// pool.
#[derive(Clone)]
pub struct VulkanDevice {
    inner: Arc<DeviceInner>,
}

impl std::fmt::Debug for VulkanDevice {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "VulkanDevice({}: {})",
            self.inner.info.ordinal, self.inner.info.name
        )
    }
}

impl VulkanDevice {
    /// This device's description.
    pub fn info(&self) -> &VulkanDeviceInfo {
        &self.inner.info
    }

    /// Whether tensors live in memory the CPU can read in place (an integrated GPU or a software
    /// device).
    pub fn shares_host_memory(&self) -> bool {
        self.inner.uma
    }

    /// Bytes of device memory the backend holds (in use or kept for reuse).
    pub fn reserved_bytes(&self) -> u64 {
        self.inner.reserved_bytes()
    }

    /// Writes the pipeline cache to the file `CANDLE_VULKAN_PIPELINE_CACHE` names, if it names one
    /// (with `.N` added for device N past the first). The backend also writes it at sync points
    /// after new pipelines were built.
    pub fn save_pipeline_cache(&self) -> Result<()> {
        self.inner.save_pipeline_cache()
    }

    fn alloc_storage(&self, count: usize, dtype: DType) -> Result<VulkanStorage> {
        let bytes = (count * unit_size(dtype)) as u64;
        let buffer = self.inner.alloc(MemKind::Device, bytes)?;
        Ok(VulkanStorage {
            buffer,
            device: self.clone(),
            count,
            dtype,
        })
    }

    fn upload_new(&self, bytes: &[u8], count: usize, dtype: DType) -> Result<VulkanStorage> {
        let storage = self.alloc_storage(count, dtype)?;
        self.inner.upload(&storage.buffer, 0, bytes, true)?;
        Ok(storage)
    }

    /// The workgroup grid for `groups` workgroups: x capped at the device's limit, the rest over y.
    fn grid(&self, groups: usize) -> Option<[u32; 2]> {
        let max_x = self.inner.caps.max_groups_x as usize;
        let x = groups.clamp(1, max_x);
        let y = groups.div_ceil(x);
        (y <= 65535).then_some([x as u32, y.max(1) as u32])
    }
}

/// A tensor's storage on a Vulkan device: `count` elements of `dtype` (bytes, for the sub-byte
/// dummy types).
pub struct VulkanStorage {
    buffer: Buffer,
    device: VulkanDevice,
    count: usize,
    dtype: DType,
}

impl std::fmt::Debug for VulkanStorage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "VulkanStorage({:?} x {} on {:?})",
            self.dtype, self.count, self.device
        )
    }
}

/// The size of one stored unit: the element size, or a byte for the dummy types stored as raw
/// bytes.
fn unit_size(dtype: DType) -> usize {
    dtype.size_in_bytes().max(1)
}

/// The bit width the element-size kernels move a dtype's elements as.
fn elem_bits(dtype: DType) -> Option<u32> {
    match dtype.size_in_bytes() {
        1 => Some(8),
        2 => Some(16),
        4 => Some(32),
        8 => Some(64),
        _ => None,
    }
}

fn cpu_bytes(cpu: &CpuStorage) -> (&[u8], usize) {
    fn bytes<T>(v: &[T]) -> (&[u8], usize) {
        // SAFETY: plain-old-data elements viewed as their bytes, borrowed from `v`.
        let b = unsafe {
            std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v))
        };
        (b, v.len())
    }
    match cpu {
        CpuStorage::U8(v) => bytes(v),
        CpuStorage::U32(v) => bytes(v),
        CpuStorage::I16(v) => bytes(v),
        CpuStorage::I32(v) => bytes(v),
        CpuStorage::I64(v) => bytes(v),
        CpuStorage::BF16(v) => bytes(v),
        CpuStorage::F16(v) => bytes(v),
        CpuStorage::F32(v) => bytes(v),
        CpuStorage::F64(v) => bytes(v),
        CpuStorage::F8E4M3(v) => bytes(v),
        CpuStorage::F6E2M3(v) => bytes(v),
        CpuStorage::F6E3M2(v) => bytes(v),
        CpuStorage::F4(v) => bytes(v),
        CpuStorage::F8E8M0(v) => bytes(v),
    }
}

fn cpu_from_bytes(dtype: DType, bytes: &[u8], count: usize) -> CpuStorage {
    fn vec<T: Copy>(bytes: &[u8], count: usize) -> Vec<T> {
        let mut v: Vec<T> = Vec::with_capacity(count);
        debug_assert!(bytes.len() >= count * std::mem::size_of::<T>());
        // SAFETY: `count` plain-old-data elements are copied from `bytes`, which holds at least
        // that many, into the vector's capacity, then exposed.
        unsafe {
            std::ptr::copy_nonoverlapping(
                bytes.as_ptr(),
                v.as_mut_ptr() as *mut u8,
                count * std::mem::size_of::<T>(),
            );
            v.set_len(count);
        }
        v
    }
    match dtype {
        DType::U8 => CpuStorage::U8(vec(bytes, count)),
        DType::U32 => CpuStorage::U32(vec(bytes, count)),
        DType::I16 => CpuStorage::I16(vec(bytes, count)),
        DType::I32 => CpuStorage::I32(vec(bytes, count)),
        DType::I64 => CpuStorage::I64(vec(bytes, count)),
        DType::BF16 => CpuStorage::BF16(vec(bytes, count)),
        DType::F16 => CpuStorage::F16(vec(bytes, count)),
        DType::F32 => CpuStorage::F32(vec(bytes, count)),
        DType::F64 => CpuStorage::F64(vec(bytes, count)),
        DType::F8E4M3 => CpuStorage::F8E4M3(vec(bytes, count)),
        DType::F6E2M3 => CpuStorage::F6E2M3(vec(bytes, count)),
        DType::F6E3M2 => CpuStorage::F6E3M2(vec(bytes, count)),
        DType::F4 => CpuStorage::F4(vec(bytes, count)),
        DType::F8E8M0 => CpuStorage::F8E8M0(vec(bytes, count)),
    }
}

// -------------------------------------------------------------------------------------------------
// Layout plans.

/// An elementwise op's walk over a shape: dimensions merged where every operand allows it, as u32
/// for the kernels.
struct Plan {
    n: u32,
    dims: [u32; MAX_DIMS],
    rank: u32,
    /// Per operand: its strides, start offset and whether it is contiguous.
    strides: Vec<[u32; MAX_DIMS]>,
    offsets: Vec<u32>,
    flags: u32,
}

impl Plan {
    /// None where the merged shape has more than MAX_DIMS dimensions or an offset does not fit in
    /// u32.
    fn new(shape: &Shape, layouts: &[&Layout]) -> Option<Plan> {
        let dims = shape.dims();
        let n = shape.elem_count();
        // From the innermost dimension out: (size, strides per operand).
        let mut groups: Vec<(usize, Vec<usize>)> = Vec::new();
        for d in (0..dims.len()).rev() {
            let size = dims[d];
            if size == 1 {
                continue;
            }
            let st: Vec<usize> = layouts.iter().map(|l| l.stride()[d]).collect();
            if let Some((gsize, gst)) = groups.last_mut() {
                if st.iter().zip(gst.iter()).all(|(s, g)| *s == *g * *gsize) {
                    *gsize *= size;
                    continue;
                }
            }
            groups.push((size, st));
        }
        groups.reverse();
        if groups.len() > MAX_DIMS || n > u32::MAX as usize {
            return None;
        }
        let mut plan = Plan {
            n: n as u32,
            dims: [1; MAX_DIMS],
            rank: groups.len() as u32,
            strides: vec![[0; MAX_DIMS]; layouts.len()],
            offsets: Vec::with_capacity(layouts.len()),
            flags: 0,
        };
        for (i, (size, _)) in groups.iter().enumerate() {
            plan.dims[i] = *size as u32;
        }
        for (k, l) in layouts.iter().enumerate() {
            let mut extent = l.start_offset();
            for (i, (size, st)) in groups.iter().enumerate() {
                extent += (size - 1) * st[k];
                plan.strides[k][i] = u32::try_from(st[k]).ok()?;
            }
            if extent > u32::MAX as usize {
                return None;
            }
            plan.offsets.push(l.start_offset() as u32);
            if l.is_contiguous() {
                plan.flags |= 1 << k;
            }
        }
        Some(plan)
    }
}

/// Builds a kernel's push constants as u32 words.
#[derive(Default)]
struct Push(Vec<u32>);

impl Push {
    fn u(mut self, v: u32) -> Self {
        self.0.push(v);
        self
    }

    fn arr(mut self, v: &[u32; MAX_DIMS]) -> Self {
        self.0.extend_from_slice(v);
        self
    }
}

impl VulkanStorage {
    fn inner(&self) -> &Arc<DeviceInner> {
        &self.device.inner
    }

    fn byte_len(&self) -> usize {
        self.count * unit_size(self.dtype)
    }

    /// Writes a CPU storage of the same dtype and element count over this storage, in place, after
    /// the commands recorded before.
    pub fn overwrite_from_cpu(&mut self, cpu: &CpuStorage) -> Result<()> {
        let (bytes, count) = cpu_bytes(cpu);
        if cpu.dtype() != self.dtype || count != self.count {
            crate::bail!(
                "vulkan: writing {:?} x {count} over {:?} x {}",
                cpu.dtype(),
                self.dtype,
                self.count
            )
        }
        self.inner().upload(&self.buffer, 0, bytes, false)
    }

    // -- Fallbacks to the CPU ---------------------------------------------------------------------

    fn fallback(
        &self,
        op: &'static str,
        f: impl FnOnce(&CpuStorage) -> Result<CpuStorage>,
    ) -> Result<Self> {
        note_fallback(op);
        let cpu = self.to_cpu_storage()?;
        let out = f(&cpu)?;
        self.device.storage_from_cpu_storage_owned(out)
    }

    fn fallback2(
        &self,
        other: &Self,
        op: &'static str,
        f: impl FnOnce(&CpuStorage, &CpuStorage) -> Result<CpuStorage>,
    ) -> Result<Self> {
        note_fallback(op);
        let a = self.to_cpu_storage()?;
        let b = other.to_cpu_storage()?;
        let out = f(&a, &b)?;
        self.device.storage_from_cpu_storage_owned(out)
    }

    fn fallback3(
        &self,
        b: &Self,
        c: &Self,
        op: &'static str,
        f: impl FnOnce(&CpuStorage, &CpuStorage, &CpuStorage) -> Result<CpuStorage>,
    ) -> Result<Self> {
        note_fallback(op);
        let x = self.to_cpu_storage()?;
        let y = b.to_cpu_storage()?;
        let z = c.to_cpu_storage()?;
        let out = f(&x, &y, &z)?;
        self.device.storage_from_cpu_storage_owned(out)
    }

    // -- Native kernels ---------------------------------------------------------------------------

    /// Copies the elements of this storage under `layout`, in order, into `dst` at `dst_offset`.
    fn copy_strided_native(
        &self,
        dst: &mut Self,
        dst_offset: usize,
        layout: &Layout,
    ) -> Result<bool> {
        let Some(bits) = elem_bits(self.dtype) else {
            return Ok(false);
        };
        let Some(kernel) = self.inner().kernel(&format!("copy_b{bits}")) else {
            return Ok(false);
        };
        let Some(plan) = Plan::new(layout.shape(), &[layout]) else {
            return Ok(false);
        };
        let Ok(d_off) = u32::try_from(dst_offset) else {
            return Ok(false);
        };
        if plan.n == 0 {
            return Ok(true);
        }
        let Some(grid) = self.device.grid((plan.n as usize).div_ceil(WG_SIZE)) else {
            return Ok(false);
        };
        let push = Push::default()
            .u(plan.n)
            .u(plan.rank)
            .u(plan.flags)
            .u(plan.offsets[0])
            .u(d_off)
            .arr(&plan.dims)
            .arr(&plan.strides[0]);
        self.inner()
            .dispatch(kernel, 0, &[&self.buffer, &dst.buffer], &push.0, grid)?;
        Ok(true)
    }
}

impl BackendStorage for VulkanStorage {
    type Device = VulkanDevice;

    fn try_clone(&self, _: &Layout) -> Result<Self> {
        let out = self.device.alloc_storage(self.count, self.dtype)?;
        self.inner()
            .copy(&self.buffer, 0, &out.buffer, 0, self.byte_len() as u64)?;
        Ok(out)
    }

    fn dtype(&self) -> DType {
        self.dtype
    }

    fn device(&self) -> &Self::Device {
        &self.device
    }

    fn to_cpu_storage(&self) -> Result<CpuStorage> {
        let bytes = self.inner().download(&self.buffer, 0, self.byte_len())?;
        Ok(cpu_from_bytes(self.dtype, &bytes, self.count))
    }

    fn affine(&self, layout: &Layout, mul: f64, add: f64) -> Result<Self> {
        self.fallback("affine", |c| c.affine(layout, mul, add))
    }

    fn powf(&self, layout: &Layout, e: f64) -> Result<Self> {
        self.fallback("powf", |c| c.powf(layout, e))
    }

    fn elu(&self, layout: &Layout, alpha: f64) -> Result<Self> {
        self.fallback("elu", |c| c.elu(layout, alpha))
    }

    fn reduce_op(&self, op: ReduceOp, layout: &Layout, reduce_dims: &[usize]) -> Result<Self> {
        self.fallback(op.name(), |c| c.reduce_op(op, layout, reduce_dims))
    }

    fn cmp(&self, op: CmpOp, rhs: &Self, lhs_l: &Layout, rhs_l: &Layout) -> Result<Self> {
        self.fallback2(rhs, "cmp", |a, b| a.cmp(op, b, lhs_l, rhs_l))
    }

    fn to_dtype(&self, layout: &Layout, dtype: DType) -> Result<Self> {
        if dtype == self.dtype {
            let mut out = self
                .device
                .alloc_storage(layout.shape().elem_count(), dtype)?;
            if self.copy_strided_native(&mut out, 0, layout)? {
                return Ok(out);
            }
        }
        self.fallback("to_dtype", |c| c.to_dtype(layout, dtype))
    }

    fn unary_impl<B: UnaryOpT>(&self, layout: &Layout) -> Result<Self> {
        self.fallback(B::NAME, |c| c.unary_impl::<B>(layout))
    }

    fn binary_impl<B: BinaryOpT>(
        &self,
        rhs: &Self,
        lhs_l: &Layout,
        rhs_l: &Layout,
    ) -> Result<Self> {
        self.fallback2(rhs, B::NAME, |a, b| a.binary_impl::<B>(b, lhs_l, rhs_l))
    }

    fn where_cond(
        &self,
        layout: &Layout,
        t: &Self,
        t_l: &Layout,
        f: &Self,
        f_l: &Layout,
    ) -> Result<Self> {
        self.fallback3(t, f, "where_cond", |c, t, f| {
            c.where_cond(layout, t, t_l, f, f_l)
        })
    }

    fn conv1d(
        &self,
        l: &Layout,
        kernel: &Self,
        kernel_l: &Layout,
        params: &crate::conv::ParamsConv1D,
    ) -> Result<Self> {
        self.fallback2(kernel, "conv1d", |a, k| a.conv1d(l, k, kernel_l, params))
    }

    fn conv_transpose1d(
        &self,
        l: &Layout,
        kernel: &Self,
        kernel_l: &Layout,
        params: &crate::conv::ParamsConvTranspose1D,
    ) -> Result<Self> {
        self.fallback2(kernel, "conv_transpose1d", |a, k| {
            a.conv_transpose1d(l, k, kernel_l, params)
        })
    }

    fn conv2d(
        &self,
        l: &Layout,
        kernel: &Self,
        kernel_l: &Layout,
        params: &crate::conv::ParamsConv2D,
    ) -> Result<Self> {
        self.fallback2(kernel, "conv2d", |a, k| a.conv2d(l, k, kernel_l, params))
    }

    fn conv_transpose2d(
        &self,
        l: &Layout,
        kernel: &Self,
        kernel_l: &Layout,
        params: &crate::conv::ParamsConvTranspose2D,
    ) -> Result<Self> {
        self.fallback2(kernel, "conv_transpose2d", |a, k| {
            a.conv_transpose2d(l, k, kernel_l, params)
        })
    }

    fn avg_pool2d(&self, l: &Layout, k: (usize, usize), s: (usize, usize)) -> Result<Self> {
        self.fallback("avg_pool2d", |c| c.avg_pool2d(l, k, s))
    }

    fn max_pool2d(&self, l: &Layout, k: (usize, usize), s: (usize, usize)) -> Result<Self> {
        self.fallback("max_pool2d", |c| c.max_pool2d(l, k, s))
    }

    fn upsample_nearest1d(&self, l: &Layout, sz: usize) -> Result<Self> {
        self.fallback("upsample_nearest1d", |c| c.upsample_nearest1d(l, sz))
    }

    fn upsample_nearest2d(&self, l: &Layout, h: usize, w: usize) -> Result<Self> {
        self.fallback("upsample_nearest2d", |c| c.upsample_nearest2d(l, h, w))
    }

    fn upsample_bilinear2d(
        &self,
        l: &Layout,
        h: usize,
        w: usize,
        align_corners: bool,
        scale_h: Option<f64>,
        scale_w: Option<f64>,
    ) -> Result<Self> {
        self.fallback("upsample_bilinear2d", |c| {
            c.upsample_bilinear2d(l, h, w, align_corners, scale_h, scale_w)
        })
    }

    fn gather(&self, l: &Layout, ids: &Self, ids_l: &Layout, dim: usize) -> Result<Self> {
        self.fallback2(ids, "gather", |s, i| s.gather(l, i, ids_l, dim))
    }

    fn scatter_set(
        &mut self,
        l: &Layout,
        ids: &Self,
        ids_l: &Layout,
        src: &Self,
        src_l: &Layout,
        dim: usize,
    ) -> Result<()> {
        note_fallback("scatter_set");
        let mut cpu = self.to_cpu_storage()?;
        cpu.scatter_set(
            l,
            &ids.to_cpu_storage()?,
            ids_l,
            &src.to_cpu_storage()?,
            src_l,
            dim,
        )?;
        self.overwrite_from_cpu(&cpu)
    }

    fn scatter_add_set(
        &mut self,
        l: &Layout,
        ids: &Self,
        ids_l: &Layout,
        src: &Self,
        src_l: &Layout,
        dim: usize,
    ) -> Result<()> {
        note_fallback("scatter_add_set");
        let mut cpu = self.to_cpu_storage()?;
        cpu.scatter_add_set(
            l,
            &ids.to_cpu_storage()?,
            ids_l,
            &src.to_cpu_storage()?,
            src_l,
            dim,
        )?;
        self.overwrite_from_cpu(&cpu)
    }

    fn index_select(&self, ids: &Self, l: &Layout, ids_l: &Layout, dim: usize) -> Result<Self> {
        self.fallback2(ids, "index_select", |s, i| s.index_select(i, l, ids_l, dim))
    }

    fn index_add(
        &self,
        l: &Layout,
        ids: &Self,
        ids_l: &Layout,
        src: &Self,
        src_l: &Layout,
        dim: usize,
    ) -> Result<Self> {
        self.fallback3(ids, src, "index_add", |s, i, x| {
            s.index_add(l, i, ids_l, x, src_l, dim)
        })
    }

    fn matmul(
        &self,
        rhs: &Self,
        bmnk: (usize, usize, usize, usize),
        lhs_l: &Layout,
        rhs_l: &Layout,
    ) -> Result<Self> {
        self.fallback2(rhs, "matmul", |a, b| a.matmul(b, bmnk, lhs_l, rhs_l))
    }

    fn copy_strided_src(&self, dst: &mut Self, dst_offset: usize, src_l: &Layout) -> Result<()> {
        if dst.dtype == self.dtype && self.copy_strided_native(dst, dst_offset, src_l)? {
            return Ok(());
        }
        note_fallback("copy_strided_src");
        let src = self.to_cpu_storage()?;
        let mut cpu = dst.to_cpu_storage()?;
        src.copy_strided_src(&mut cpu, dst_offset, src_l)?;
        dst.overwrite_from_cpu(&cpu)
    }

    fn copy2d(
        &self,
        dst: &mut Self,
        d1: usize,
        d2: usize,
        src_s: usize,
        dst_s: usize,
        src_o: usize,
        dst_o: usize,
    ) -> Result<()> {
        let n = d1 * d2;
        let fits = [n, d2, src_s, dst_s, src_o, dst_o]
            .iter()
            .all(|v| u32::try_from(*v).is_ok());
        let kernel =
            elem_bits(self.dtype).and_then(|b| self.inner().kernel(&format!("copy2d_b{b}")));
        let grid = self.device.grid(n.div_ceil(WG_SIZE));
        if let (true, true, Some(kernel), Some(grid)) =
            (fits, dst.dtype == self.dtype, kernel, grid)
        {
            if n > 0 {
                let push = Push::default()
                    .u(n as u32)
                    .u(d2 as u32)
                    .u(src_s as u32)
                    .u(dst_s as u32)
                    .u(src_o as u32)
                    .u(dst_o as u32);
                self.inner()
                    .dispatch(kernel, 0, &[&self.buffer, &dst.buffer], &push.0, grid)?;
            }
            return Ok(());
        }
        note_fallback("copy2d");
        let src = self.to_cpu_storage()?;
        let mut cpu = dst.to_cpu_storage()?;
        src.copy2d(&mut cpu, d1, d2, src_s, dst_s, src_o, dst_o)?;
        dst.overwrite_from_cpu(&cpu)
    }

    fn const_set(&mut self, v: crate::scalar::Scalar, l: &Layout) -> Result<()> {
        use crate::scalar::Scalar;
        let bits: u64 = match v {
            Scalar::U8(v) => v as u64,
            Scalar::U32(v) => v as u64,
            Scalar::I16(v) => v as u16 as u64,
            Scalar::I32(v) => v as u32 as u64,
            Scalar::I64(v) => v as u64,
            Scalar::BF16(v) => v.to_bits() as u64,
            Scalar::F16(v) => v.to_bits() as u64,
            Scalar::F32(v) => v.to_bits() as u64,
            Scalar::F64(v) => v.to_bits(),
            Scalar::F8E4M3(v) => v.to_bits() as u64,
        };
        let kernel = elem_bits(self.dtype).and_then(|b| self.inner().kernel(&format!("fill_b{b}")));
        let plan = Plan::new(l.shape(), &[l]);
        if let (Some(kernel), Some(plan), true) = (kernel, plan, v.dtype() == self.dtype) {
            if let Some(grid) = self.device.grid((plan.n as usize).div_ceil(WG_SIZE)) {
                if plan.n > 0 {
                    let push = Push::default()
                        .u(plan.n)
                        .u(plan.rank)
                        .u(plan.flags)
                        .u(plan.offsets[0])
                        .u(bits as u32)
                        .u((bits >> 32) as u32)
                        .arr(&plan.dims)
                        .arr(&plan.strides[0]);
                    self.inner()
                        .dispatch(kernel, 0, &[&self.buffer], &push.0, grid)?;
                }
                return Ok(());
            }
        }
        note_fallback("const_set");
        let mut cpu = self.to_cpu_storage()?;
        cpu.const_set(v, l)?;
        self.overwrite_from_cpu(&cpu)
    }
}

impl BackendDevice for VulkanDevice {
    type Storage = VulkanStorage;

    fn new(ordinal: usize) -> Result<Self> {
        Ok(Self {
            inner: device::device(ordinal)?,
        })
    }

    fn location(&self) -> DeviceLocation {
        DeviceLocation::Vulkan {
            gpu_id: self.inner.info.ordinal,
        }
    }

    fn same_device(&self, rhs: &Self) -> bool {
        Arc::ptr_eq(&self.inner, &rhs.inner)
    }

    fn zeros_impl(&self, shape: &Shape, dtype: DType) -> Result<VulkanStorage> {
        let storage = self.alloc_storage(shape.elem_count(), dtype)?;
        self.inner.zero(&storage.buffer)?;
        Ok(storage)
    }

    unsafe fn alloc_uninit(&self, shape: &Shape, dtype: DType) -> Result<VulkanStorage> {
        self.alloc_storage(shape.elem_count(), dtype)
    }

    fn storage_from_slice<T: crate::WithDType>(&self, data: &[T]) -> Result<VulkanStorage> {
        // SAFETY: plain-old-data elements viewed as their bytes, borrowed from `data`.
        let bytes = unsafe {
            std::slice::from_raw_parts(data.as_ptr() as *const u8, std::mem::size_of_val(data))
        };
        self.upload_new(bytes, data.len(), T::DTYPE)
    }

    fn storage_from_cpu_storage(&self, cpu: &CpuStorage) -> Result<VulkanStorage> {
        let (bytes, count) = cpu_bytes(cpu);
        self.upload_new(bytes, count, cpu.dtype())
    }

    fn storage_from_cpu_storage_owned(&self, cpu: CpuStorage) -> Result<VulkanStorage> {
        self.storage_from_cpu_storage(&cpu)
    }

    fn rand_uniform(&self, shape: &Shape, dtype: DType, lo: f64, up: f64) -> Result<VulkanStorage> {
        use rand::Rng;
        note_fallback("rand_uniform");
        let n = shape.elem_count();
        let values: Vec<f64> = {
            let mut rng = self.inner.rng.lock().unwrap_or_else(|e| e.into_inner());
            (0..n)
                .map(|_| lo + (up - lo) * rng.1.random::<f64>())
                .collect()
        };
        self.storage_from_cpu_storage_owned(random_storage(values, dtype, "rand_uniform")?)
    }

    fn rand_normal(
        &self,
        shape: &Shape,
        dtype: DType,
        mean: f64,
        std: f64,
    ) -> Result<VulkanStorage> {
        use rand_distr::Distribution;
        note_fallback("rand_normal");
        let n = shape.elem_count();
        let normal = rand_distr::Normal::new(mean, std).map_err(Error::wrap)?;
        let values: Vec<f64> = {
            let mut rng = self.inner.rng.lock().unwrap_or_else(|e| e.into_inner());
            (0..n).map(|_| normal.sample(&mut rng.1)).collect()
        };
        self.storage_from_cpu_storage_owned(random_storage(values, dtype, "rand_normal")?)
    }

    fn set_seed(&self, seed: u64) -> Result<()> {
        use rand::SeedableRng;
        let mut rng = self.inner.rng.lock().unwrap_or_else(|e| e.into_inner());
        *rng = (seed, rand::rngs::StdRng::seed_from_u64(seed));
        Ok(())
    }

    fn get_current_seed(&self) -> Result<u64> {
        Ok(self.inner.rng.lock().unwrap_or_else(|e| e.into_inner()).0)
    }

    fn synchronize(&self) -> Result<()> {
        self.inner.wait_idle()
    }
}

/// Random values, generated on the host, in a float dtype.
fn random_storage(values: Vec<f64>, dtype: DType, op: &str) -> Result<CpuStorage> {
    Ok(match dtype {
        DType::F32 => CpuStorage::F32(values.into_iter().map(|v| v as f32).collect()),
        DType::F64 => CpuStorage::F64(values),
        DType::F16 => CpuStorage::F16(values.into_iter().map(half::f16::from_f64).collect()),
        DType::BF16 => CpuStorage::BF16(values.into_iter().map(half::bf16::from_f64).collect()),
        _ => crate::bail!("{op}: unsupported dtype {dtype:?}"),
    })
}

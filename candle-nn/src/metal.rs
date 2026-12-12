//! What the fused operations share on Metal: their inputs as buffers, and one dispatch of `fused.metal`.

use candle::backend::BackendStorage;
use candle::{DType, Layout, MetalDevice, MetalStorage, Result, Storage};
use candle_metal_kernels::metal::Buffer;
pub use candle_metal_kernels::{FusedArg, FusedGrid};
use std::sync::Arc;

/// A contiguous input of `dtype` as an argument.
pub fn input<'a>(
    s: &'a MetalStorage,
    l: &Layout,
    dtype: DType,
    what: &str,
) -> Result<FusedArg<'a>> {
    if s.dtype() != dtype || !l.is_contiguous() {
        candle::bail!(
            "{what}: an input must be contiguous {dtype:?}, not {:?}",
            s.dtype()
        )
    }
    Ok(FusedArg::In(
        s.buffer(),
        l.start_offset() * dtype.size_in_bytes(),
    ))
}

/// A contiguous f32 input as an argument.
pub fn f32_input<'a>(s: &'a MetalStorage, l: &Layout, what: &str) -> Result<FusedArg<'a>> {
    input(s, l, DType::F32, what)
}

/// The storage of a tensor the operation holds, which must be on the device.
pub fn held<'a>(s: &'a Storage, what: &str) -> Result<&'a MetalStorage> {
    match s {
        Storage::Metal(s) => Ok(s),
        _ => candle::bail!("{what}: every input must be on the device"),
    }
}

/// A new buffer of `n` values the kernels write whole.
pub fn output(dev: &MetalDevice, n: usize, dtype: DType, label: &str) -> Result<Arc<Buffer>> {
    dev.new_buffer_builder()
        .with_size_for(n, dtype)
        .with_label(label)
        .build()
}

/// `buffer` as an operation's result.
pub fn storage(buffer: Arc<Buffer>, dev: &MetalDevice, n: usize, dtype: DType) -> MetalStorage {
    MetalStorage::new(buffer, dev.clone(), n, dtype)
}

/// One dispatch.
pub fn run(
    dev: &MetalDevice,
    name: &'static str,
    args: &[FusedArg],
    threadgroup: &[usize],
    grid: FusedGrid,
) -> Result<()> {
    let encoder = dev.command_encoder()?;
    encoder.set_label(name);
    candle_metal_kernels::call_fused(
        dev.metal_device(),
        &encoder,
        dev.kernels(),
        name,
        args,
        threadgroup,
        grid,
    )
    .map_err(candle::MetalError::from)?;
    Ok(())
}

/// Threadgroups for `rows` rows reduced each in one: a simdgroup a row for a prompt's many, 8 for a decode step's few,
/// which would leave the GPU waiting on one simdgroup's length; with the threadgroup memory their sums take.
pub fn rows_grid(rows: usize) -> (FusedGrid, [usize; 1]) {
    let simds = if rows <= 64 { 8 } else { 1 };
    (FusedGrid::Groups([rows, 1, 1], 32 * simds), [8 * 4])
}

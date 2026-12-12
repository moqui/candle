use crate::utils::EncoderProvider;
use crate::{
    debug_group, Buffer, ComputeCommandEncoder, Device, Kernels, MetalKernelError, Source,
};
use objc2_metal::MTLSize;

/// An argument of a fused kernel (`fused.metal`), bound in order from buffer 0.
#[derive(Clone, Copy)]
pub enum FusedArg<'a> {
    /// A buffer the kernel reads, from a byte offset.
    In(&'a Buffer, usize),
    /// A buffer it writes (or reads and writes), from a byte offset.
    Out(&'a Buffer, usize),
    I32(i32),
    F32(f32),
}

/// How a fused kernel is dispatched.
#[derive(Clone, Copy, Debug)]
pub enum FusedGrid {
    /// A thread a point of the grid.
    Threads([usize; 3]),
    /// Threadgroups of one simdgroup (32 threads).
    Simds([usize; 3]),
    /// Threadgroups of at most this many threads (as many as the pipeline allows, a multiple of 32).
    Groups([usize; 3], usize),
}

/// Runs `name` of `fused.metal` over `grid` with `args`, and `threadgroup` the byte lengths of its threadgroup buffers.
#[allow(clippy::too_many_arguments)]
pub fn call_fused(
    device: &Device,
    ep: impl EncoderProvider,
    kernels: &Kernels,
    name: &'static str,
    args: &[FusedArg],
    threadgroup: &[usize],
    grid: FusedGrid,
) -> Result<(), MetalKernelError> {
    call_of(
        device,
        ep,
        kernels,
        Source::Fused,
        name,
        args,
        threadgroup,
        grid,
    )
}

/// [`call_fused`] for a kernel of `source`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn call_of(
    device: &Device,
    ep: impl EncoderProvider,
    kernels: &Kernels,
    source: Source,
    name: &'static str,
    args: &[FusedArg],
    threadgroup: &[usize],
    grid: FusedGrid,
) -> Result<(), MetalKernelError> {
    let pipeline = kernels.load_pipeline(device, source, name)?;
    let encoder = ep.encoder();
    let encoder: &ComputeCommandEncoder = encoder.as_ref();
    encoder.set_compute_pipeline_state(&pipeline);
    debug_group!(encoder, "fused {name} {grid:?}");
    for (i, arg) in args.iter().enumerate() {
        match arg {
            FusedArg::In(buffer, offset) => encoder.set_input_buffer(i, Some(buffer), *offset),
            FusedArg::Out(buffer, offset) => encoder.set_output_buffer(i, Some(buffer), *offset),
            FusedArg::I32(v) => encoder.set_bytes(i, v),
            FusedArg::F32(v) => encoder.set_bytes(i, v),
        }
    }
    for (i, &len) in threadgroup.iter().enumerate() {
        encoder.set_threadgroup_memory_length(i, len.next_multiple_of(16));
    }
    let size = |[width, height, depth]: [usize; 3]| MTLSize {
        width,
        height,
        depth,
    };
    let max = pipeline.max_total_threads_per_threadgroup();
    match grid {
        FusedGrid::Threads(threads) => {
            // A whole row where it fits, and rows of it up to the pipeline's threads.
            let width = threads[0].clamp(1, max);
            let height = threads[1].clamp(1, (max / width).max(1));
            encoder.dispatch_threads(size(threads), size([width, height, 1]));
        }
        FusedGrid::Simds(groups) => {
            encoder.dispatch_thread_groups(size(groups), size([32, 1, 1]));
        }
        FusedGrid::Groups(groups, threads) => {
            let threads = (threads.min(max) / 32).max(1) * 32;
            encoder.dispatch_thread_groups(size(groups), size([threads, 1, 1]));
        }
    }
    Ok(())
}

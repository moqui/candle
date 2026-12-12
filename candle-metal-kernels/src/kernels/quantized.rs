use crate::utils::EncoderProvider;
use crate::{
    debug_group, set_params, Buffer, ComputeCommandEncoder, Device, Kernels, MetalKernelError,
    Output, Source,
};
use objc2_metal::MTLSize;

#[derive(Debug, Clone, Copy)]
pub enum GgmlDType {
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q8_0,
    Q8_1,
    Q2K,
    Q3K,
    Q4K,
    Q5K,
    Q6K,
    Q8K,
    F16,
    F32,
    BF16,
    IQ4NL,
    IQ4XS,
}

/// A matrix-vector kernel's threadgroup (its threads, two ways), the rows one takes, and the bytes of threadgroup
/// memory it needs.
fn mv_threadgroup(dtype: GgmlDType) -> (usize, usize, usize, usize) {
    match dtype {
        GgmlDType::Q4_0
        | GgmlDType::Q4_1
        | GgmlDType::Q5_0
        | GgmlDType::Q5_1
        | GgmlDType::Q8_0
        | GgmlDType::Q8_1 => (8, 8, 8, 0),
        // Fixing a bug in Metal for GGML
        // https://github.com/ggerganov/llama.cpp/blob/b8109bc0139f15a5b321909f47510b89dca47ffc/ggml-metal.m#L1576
        GgmlDType::Q2K | GgmlDType::Q3K | GgmlDType::Q5K => (2, 32, 4, 0),
        GgmlDType::Q4K => (4, 8, 4, 0),
        GgmlDType::Q6K => (2, 32, 2, 0),
        // Two simdgroups of two rows each, with the 16 values of the codebook (a float a thread of a simdgroup).
        GgmlDType::IQ4NL | GgmlDType::IQ4XS => (4, 16, 4, 32 * 4),
        // Original implem uses rows
        GgmlDType::F16 | GgmlDType::BF16 | GgmlDType::Q8K | GgmlDType::F32 => (32, 1, 8, 0),
    }
}

#[allow(clippy::too_many_arguments)]
pub fn call_quantized_matmul_mv_t(
    device: &Device,
    ep: impl EncoderProvider,
    kernels: &Kernels,
    dtype: GgmlDType,
    (b, m, n, k): (usize, usize, usize, usize),
    lhs: &Buffer,
    lhs_offset: usize,
    rhs: &Buffer,
    dst_offset: usize,
    dst: &Buffer,
) -> Result<(), MetalKernelError> {
    // Everything is in reverse
    let ne00 = k as i64;
    let ne01 = n as i64;
    let ne02 = b as i64;
    let ne03 = 1i64;

    let nb00 = 0i64;
    let nb01 = 0i64;
    let nb02 = 0i64;

    let ne10 = k as i64;
    let ne11 = m as i64;
    let ne12 = b as i64;
    let ne13 = 1i64;

    let nb10 = 0i64;
    let nb11 = 0i64;
    let nb12 = 0i64;

    let ne0 = n as i64;
    let ne1 = m as i64;
    let r2: u32 = (ne12 / ne02) as u32;
    let r3: u32 = (ne13 / ne03) as u32;

    let (nth0, nth1, align, shared) = mv_threadgroup(dtype);
    let thread_groups_count = MTLSize {
        width: divide(ne01 as usize, align),
        height: ne11 as usize,
        depth: (ne12 * ne13) as usize,
    };
    let threads_per_threadgroup = MTLSize {
        width: nth0,
        height: nth1,
        depth: 1,
    };
    let name = match dtype {
        GgmlDType::Q4_0 => "kernel_mul_mv_q4_0_f32",
        GgmlDType::Q4_1 => "kernel_mul_mv_q4_1_f32",
        GgmlDType::Q5_0 => "kernel_mul_mv_q5_0_f32",
        GgmlDType::Q5_1 => "kernel_mul_mv_q5_1_f32",
        GgmlDType::Q8_0 => "kernel_mul_mv_q8_0_f32",
        GgmlDType::Q8_1 => "kernel_mul_mv_q8_1_f32",
        GgmlDType::Q2K => "kernel_mul_mv_q2_K_f32",
        GgmlDType::Q3K => "kernel_mul_mv_q3_K_f32",
        GgmlDType::Q4K => "kernel_mul_mv_q4_K_f32",
        GgmlDType::Q5K => "kernel_mul_mv_q5_K_f32",
        GgmlDType::Q6K => "kernel_mul_mv_q6_K_f32",
        GgmlDType::Q8K => "kernel_mul_mv_q8_K_f32",
        GgmlDType::F16 => "kernel_mul_mv_f16_f32",
        GgmlDType::BF16 => "kernel_mul_mv_bf16_f32",
        GgmlDType::F32 => "kernel_mul_mv_f32_f32",
        GgmlDType::IQ4NL => "kernel_mul_mv_iq4_nl_f32",
        GgmlDType::IQ4XS => "kernel_mul_mv_iq4_xs_f32",
    };

    let pipeline = kernels.load_pipeline(device, Source::Quantized, name)?;
    let encoder = ep.encoder();
    let encoder: &ComputeCommandEncoder = encoder.as_ref();
    encoder.set_compute_pipeline_state(&pipeline);
    debug_group!(encoder, "qmm_mv {name} B={b} M={m} K={k} N={n}");

    set_params!(
        encoder,
        (
            rhs,
            (lhs, lhs_offset),
            Output::with_offset(dst, dst_offset),
            ne00,
            ne01,
            ne02,
            nb00,
            nb01,
            nb02,
            ne10,
            ne11,
            ne12,
            nb10,
            nb11,
            nb12,
            ne0,
            ne1,
            r2,
            r3
        )
    );
    if shared > 0 {
        encoder.set_threadgroup_memory_length(0, shared);
    }

    encoder.dispatch_thread_groups(thread_groups_count, threads_per_threadgroup);
    Ok(())
}

/// Each (token, choice)'s product with the expert it chose: the weights `rhs` `(experts, n, k)`, the inputs `lhs`
/// `(tokens, rows, k)` f32 (`rows` 1, a token's input for all its choices, or `topk`, one each), and `ids` `(tokens,
/// topk)` u32, into `dst` `(tokens, topk, n)`. `expert_bytes` is an expert's weights' size.
#[allow(clippy::too_many_arguments)]
pub fn call_quantized_matmul_mv_id(
    device: &Device,
    ep: impl EncoderProvider,
    kernels: &Kernels,
    dtype: GgmlDType,
    (experts, n, k): (usize, usize, usize),
    (tokens, rows, topk): (usize, usize, usize),
    expert_bytes: usize,
    rhs: &Buffer,
    lhs: (&Buffer, usize),
    ids: (&Buffer, usize),
    dst: &Buffer,
) -> Result<(), MetalKernelError> {
    let name = match dtype {
        GgmlDType::Q4_0 => "kernel_mul_mv_id_q4_0_f32",
        GgmlDType::Q4_1 => "kernel_mul_mv_id_q4_1_f32",
        GgmlDType::Q5_0 => "kernel_mul_mv_id_q5_0_f32",
        GgmlDType::Q5_1 => "kernel_mul_mv_id_q5_1_f32",
        GgmlDType::Q8_0 => "kernel_mul_mv_id_q8_0_f32",
        GgmlDType::Q2K => "kernel_mul_mv_id_q2_K_f32",
        GgmlDType::Q3K => "kernel_mul_mv_id_q3_K_f32",
        GgmlDType::Q4K => "kernel_mul_mv_id_q4_K_f32",
        GgmlDType::Q5K => "kernel_mul_mv_id_q5_K_f32",
        GgmlDType::Q6K => "kernel_mul_mv_id_q6_K_f32",
        GgmlDType::IQ4NL => "kernel_mul_mv_id_iq4_nl_f32",
        GgmlDType::IQ4XS => "kernel_mul_mv_id_iq4_xs_f32",
        GgmlDType::F16 => "kernel_mul_mv_id_f16_f32",
        GgmlDType::F32 => "kernel_mul_mv_id_f32_f32",
        GgmlDType::BF16 | GgmlDType::Q8_1 | GgmlDType::Q8K => Err(
            MetalKernelError::UnsupportedDTypeForOp("BF16, Q8_1 or Q8K", "qmatmul of experts"),
        )?,
    };
    let (nth0, nth1, align, shared) = mv_threadgroup(dtype);
    let pipeline = kernels.load_pipeline(device, Source::Quantized, name)?;
    let encoder = ep.encoder();
    let encoder: &ComputeCommandEncoder = encoder.as_ref();
    encoder.set_compute_pipeline_state(&pipeline);
    debug_group!(encoder, "qmm_mv_id {name} T={tokens} K={k} N={n}");
    // The unquantized kernels step by bytes; the others by the shapes.
    let (nb00, nb01) = match dtype {
        GgmlDType::F16 => (2, 2 * k),
        GgmlDType::F32 => (4, 4 * k),
        _ => (0, 0),
    };
    let f = core::mem::size_of::<f32>();
    set_params!(
        encoder,
        (
            rhs,
            lhs,
            Output::new(dst),
            ids,
            topk as i64,
            tokens as i64,
            (topk * core::mem::size_of::<u32>()) as u64,
            k as i64,
            n as i64,
            experts as i64,
            nb00 as u64,
            nb01 as u64,
            expert_bytes as u64,
            k as i64,
            rows as i64,
            tokens as i64,
            1i64,
            f as u64,
            (k * f) as u64,
            (rows * k * f) as u64,
            n as i64,
            topk as i64,
            (n * f) as u64
        )
    );
    encoder.set_threadgroup_memory_length(0, shared.max(16));
    encoder.dispatch_thread_groups(
        MTLSize {
            width: divide(n, align),
            height: 1,
            depth: tokens * topk,
        },
        MTLSize {
            width: nth0,
            height: nth1,
            depth: 1,
        },
    );
    Ok(())
}

/// Whether [`call_quantized_matmul_mv_seg`] has a kernel for `dtype`.
pub fn quantized_matmul_mv_seg_kernel(dtype: GgmlDType) -> Option<&'static str> {
    match dtype {
        GgmlDType::Q8_0 => Some("kernel_mul_mv_seg_q8_0_f32"),
        GgmlDType::Q4K => Some("kernel_mul_mv_seg_q4_K_f32"),
        GgmlDType::Q5K => Some("kernel_mul_mv_seg_q5_K_f32"),
        GgmlDType::Q6K => Some("kernel_mul_mv_seg_q6_K_f32"),
        GgmlDType::IQ4NL => Some("kernel_mul_mv_seg_iq4_nl_f32"),
        GgmlDType::IQ4XS => Some("kernel_mul_mv_seg_iq4_xs_f32"),
        _ => None,
    }
}

/// `pairs` input rows' products with `(n, k)` weights of rows of `row_bytes`, by segments of 16 values over `simds`
/// simdgroups a threadgroup of 8 rows: row `i / div` of `lhs` with the matrix `ids[i]` picks in `rhs`, or with `rhs`
/// itself without ids (`div` 1).
#[allow(clippy::too_many_arguments)]
pub fn call_quantized_matmul_mv_seg(
    device: &Device,
    ep: impl EncoderProvider,
    kernels: &Kernels,
    name: &'static str,
    (pairs, n, k): (usize, usize, usize),
    row_bytes: usize,
    div: usize,
    simds: usize,
    rhs: &Buffer,
    lhs: (&Buffer, usize),
    ids: Option<(&Buffer, usize)>,
    dst: &Buffer,
) -> Result<(), MetalKernelError> {
    use super::fused::{call_of, FusedArg, FusedGrid};
    // Without ids the kernel reads none: the input in their place.
    let (by_id, ids) = (ids.is_some(), ids.unwrap_or(lhs));
    call_of(
        device,
        ep,
        kernels,
        Source::Quantized,
        name,
        &[
            FusedArg::In(rhs, 0),
            FusedArg::In(lhs.0, lhs.1),
            FusedArg::In(ids.0, ids.1),
            FusedArg::Out(dst, 0),
            FusedArg::I32(k as i32),
            FusedArg::I32(n as i32),
            FusedArg::I32(row_bytes as i32),
            FusedArg::I32((n * row_bytes) as i32),
            FusedArg::I32(div as i32),
            FusedArg::I32(if by_id { pairs as i32 } else { 0 }),
        ],
        &[simds * 2 * 16],
        FusedGrid::Groups([divide(n, 8), pairs, 1], 32 * simds),
    )
}

/// The kernel of a few rows' products as a matrix tile, for `dtype` ([`call_quantized_matmul_few`]).
fn few_kernel(dtype: GgmlDType) -> Option<&'static str> {
    match dtype {
        GgmlDType::Q8_0 => Some("kernel_mul_mm_few_q8_0_f32"),
        GgmlDType::Q4K => Some("kernel_mul_mm_few_q4_K_f32"),
        GgmlDType::Q5K => Some("kernel_mul_mm_few_q5_K_f32"),
        GgmlDType::Q6K => Some("kernel_mul_mm_few_q6_K_f32"),
        GgmlDType::IQ4NL => Some("kernel_mul_mm_few_iq4_nl_f32"),
        GgmlDType::IQ4XS => Some("kernel_mul_mm_few_iq4_xs_f32"),
        _ => None,
    }
}

/// The products of `m` input rows (a few) with the `(n, k)` weights `rhs` of rows of `row_bytes`, into `dst` `(m, n)`:
/// for a few wide rows of weights by segments over several simdgroups, for small weights as one input's product, each
/// input its own in one dispatch, else as matrix tiles of 64 rows of weights by 8 inputs: the fastest at each shape for
/// 3 rows on an M1 Pro. False where the dtype has no kernel, and nothing is done.
#[allow(clippy::too_many_arguments)]
pub fn call_quantized_matmul_few(
    device: &Device,
    ep: impl EncoderProvider,
    kernels: &Kernels,
    dtype: GgmlDType,
    (m, n, k): (usize, usize, usize),
    row_bytes: usize,
    rhs: &Buffer,
    lhs: (&Buffer, usize),
    dst: &Buffer,
) -> Result<bool, MetalKernelError> {
    use super::fused::{call_of, FusedArg, FusedGrid};
    let (Some(name), Some(seg)) = (few_kernel(dtype), quantized_matmul_mv_seg_kernel(dtype)) else {
        return Ok(false);
    };
    if k >= 4096 && n <= 1024 {
        call_quantized_matmul_mv_seg(
            device,
            ep,
            kernels,
            seg,
            (m, n, k),
            row_bytes,
            1,
            8,
            rhs,
            lhs,
            None,
            dst,
        )?;
        return Ok(true);
    }
    // (The k-quants' kernels write four rows at a time, into the next input's where n is no multiple of it.)
    if n < 4096 && n * k <= 1 << 20 && n.is_multiple_of(8) {
        call_quantized_matmul_mv_t(
            device,
            ep,
            kernels,
            dtype,
            (1, m, n, k),
            lhs.0,
            lhs.1,
            rhs,
            0,
            dst,
        )?;
        return Ok(true);
    }
    call_of(
        device,
        ep,
        kernels,
        Source::Quantized,
        name,
        &[
            FusedArg::In(rhs, 0),
            FusedArg::In(lhs.0, lhs.1),
            FusedArg::Out(dst, 0),
            FusedArg::I32(k as i32),
            FusedArg::I32(n as i32),
            FusedArg::I32(row_bytes as i32),
            FusedArg::I32(m as i32),
        ],
        &[64 * 32 * 2, 8 * 64 * 4],
        FusedGrid::Groups([divide(n, 64), divide(m, 8), 1], 128),
    )
    .map(|()| true)
}

/// Whether [`call_quantized_matmul_moe`] has a kernel for `dtype`.
pub fn quantized_matmul_moe_kernel(dtype: GgmlDType) -> Option<&'static str> {
    match dtype {
        GgmlDType::Q8_0 => Some("kernel_mul_mm_moe_q8_0_f32"),
        GgmlDType::Q4K => Some("kernel_mul_mm_moe_q4_K_f32"),
        GgmlDType::Q5K => Some("kernel_mul_mm_moe_q5_K_f32"),
        GgmlDType::Q6K => Some("kernel_mul_mm_moe_q6_K_f32"),
        GgmlDType::IQ4NL => Some("kernel_mul_mm_moe_iq4_nl_f32"),
        GgmlDType::IQ4XS => Some("kernel_mul_mm_moe_iq4_xs_f32"),
        _ => None,
    }
}

/// The pairs a tile of [`call_quantized_matmul_moe`] takes at most.
pub const MOE_TILE_PAIRS: usize = 32;

/// Each (token, choice) pair's product with its expert, the pairs taken by expert a tile at a time: the weights `rhs`
/// `(experts, n, k)` of rows of `row_bytes`, the inputs `lhs` (a row for `div` pairs: a token's for its choices, or one
/// a pair), `order` and the `tiles` fused.metal's `moe_group` made; into `dst` `(pairs, n)`.
#[allow(clippy::too_many_arguments)]
pub fn call_quantized_matmul_moe(
    device: &Device,
    ep: impl EncoderProvider,
    kernels: &Kernels,
    name: &'static str,
    (n, k): (usize, usize),
    row_bytes: usize,
    div: usize,
    tiles: (&Buffer, usize),
    rhs: &Buffer,
    lhs: (&Buffer, usize),
    order: &Buffer,
    dst: &Buffer,
) -> Result<(), MetalKernelError> {
    use super::fused::{call_of, FusedArg, FusedGrid};
    call_of(
        device,
        ep,
        kernels,
        Source::Quantized,
        name,
        &[
            FusedArg::In(rhs, 0),
            FusedArg::In(lhs.0, lhs.1),
            FusedArg::In(order, 0),
            FusedArg::In(tiles.0, 0),
            FusedArg::Out(dst, 0),
            FusedArg::I32(k as i32),
            FusedArg::I32(n as i32),
            FusedArg::I32(row_bytes as i32),
            FusedArg::I32((n * row_bytes) as i32),
            FusedArg::I32(div as i32),
        ],
        &[8192],
        FusedGrid::Groups([tiles.1, divide(n, 64), 1], 128),
    )
}

/// - src0 is usually weight
/// - src1 is usually xs
#[allow(clippy::too_many_arguments)]
pub fn call_quantized_matmul_mm_t(
    device: &Device,
    ep: impl EncoderProvider,
    kernels: &Kernels,
    dtype: GgmlDType,
    src0_shape: &[usize],
    src0_stride: &[usize],
    src0: &Buffer,
    src1_shape: &[usize],
    src1_stride: &[usize],
    src1: &Buffer,
    src1_offset: usize,
    dst_shape: &[usize],
    dst_offset: usize,
    dst: &Buffer,
) -> Result<(), MetalKernelError> {
    // Everything is in reverse
    let ne00 = src0_shape[src0_shape.len() - 1] as i64;
    let ne01 = src0_shape[src0_shape.len() - 2] as i64;
    let ne02 = src0_shape[src0_shape.len() - 3] as i64;
    let ne03 = src0_shape[src0_shape.len() - 4] as i64;

    let nb01 = src0_stride[src0_stride.len() - 2] as i64;
    let nb02 = src0_stride[src0_stride.len() - 3] as i64;
    let nb03 = src0_stride[src0_stride.len() - 4] as i64;

    let ne11 = src1_shape[src1_shape.len() - 2] as i64;
    let ne12 = src1_shape[src1_shape.len() - 3] as i64;
    let ne13 = src1_shape[src1_shape.len() - 4] as i64;

    let nb10 = src1_stride[src1_stride.len() - 1] as i64;
    let nb11 = src1_stride[src1_stride.len() - 2] as i64;
    let nb12 = src1_stride[src1_stride.len() - 3] as i64;
    let nb13 = src1_stride[src1_stride.len() - 4] as i64;

    let ne0 = dst_shape[dst_shape.len() - 1] as i64;
    let ne1 = dst_shape[dst_shape.len() - 2] as i64;
    let r2 = (ne12 / ne02) as u32;
    let r3 = (ne13 / ne03) as u32;

    let thread_groups_count = MTLSize {
        width: divide(ne11 as usize, 32),
        height: divide(ne01 as usize, 64),
        depth: (ne12 * ne13) as usize,
    };
    let threads_per_threadgroup = MTLSize {
        width: 128,
        height: 1,
        depth: 1,
    };
    let name = match dtype {
        GgmlDType::Q4_0 => "kernel_mul_mm_q4_0_f32",
        GgmlDType::Q4_1 => "kernel_mul_mm_q4_1_f32",
        GgmlDType::Q5_0 => "kernel_mul_mm_q5_0_f32",
        GgmlDType::Q5_1 => "kernel_mul_mm_q5_1_f32",
        GgmlDType::Q8_0 => "kernel_mul_mm_q8_0_f32",
        GgmlDType::Q2K => "kernel_mul_mm_q2_K_f32",
        GgmlDType::Q3K => "kernel_mul_mm_q3_K_f32",
        GgmlDType::Q4K => "kernel_mul_mm_q4_K_f32",
        GgmlDType::Q5K => "kernel_mul_mm_q5_K_f32",
        GgmlDType::Q6K => "kernel_mul_mm_q6_K_f32",
        GgmlDType::F16 => "kernel_mul_mm_f16_f32",
        GgmlDType::BF16 => "kernel_mul_mm_bf16_f32",
        GgmlDType::F32 => "kernel_mul_mm_f32_f32",
        GgmlDType::IQ4NL => "kernel_mul_mm_iq4_nl_f32",
        GgmlDType::IQ4XS => "kernel_mul_mm_iq4_xs_f32",
        GgmlDType::Q8_1 => Err(MetalKernelError::UnsupportedDTypeForOp("Q8_1", "qmatmul"))?,
        GgmlDType::Q8K => Err(MetalKernelError::UnsupportedDTypeForOp("Q8K", "qmatmul"))?,
    };

    let pipeline = kernels.load_pipeline(device, Source::Quantized, name)?;
    let encoder = ep.encoder();
    let encoder: &ComputeCommandEncoder = encoder.as_ref();
    encoder.set_compute_pipeline_state(&pipeline);
    debug_group!(encoder, "qmm_mm {name} M={ne11} K={ne00} N={ne01}");

    set_params!(
        encoder,
        (
            src0,
            (src1, src1_offset),
            Output::with_offset(dst, dst_offset),
            ne00,
            ne02,
            nb01,
            nb02,
            nb03,
            ne12,
            nb10,
            nb11,
            nb12,
            nb13,
            ne0,
            ne1,
            r2,
            r3
        )
    );

    encoder.set_threadgroup_memory_length(0, 8192);

    encoder.dispatch_thread_groups(thread_groups_count, threads_per_threadgroup);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn call_quantized_get_rows(
    device: &Device,
    ep: impl EncoderProvider,
    kernels: &Kernels,
    dtype: GgmlDType,
    hidden_size: usize,
    row_stride: usize,
    ids_len: usize,
    src: &Buffer,
    ids: &Buffer,
    ids_offset: usize,
    dst: &Buffer,
) -> Result<(), MetalKernelError> {
    let dst_row_stride = hidden_size * core::mem::size_of::<f32>();
    let name = match dtype {
        GgmlDType::F32 => "kernel_get_rows_f32",
        GgmlDType::F16 => "kernel_get_rows_f16",
        GgmlDType::BF16 => "kernel_get_rows_bf16",
        GgmlDType::Q4_0 => "kernel_get_rows_q4_0",
        GgmlDType::Q4_1 => "kernel_get_rows_q4_1",
        GgmlDType::Q5_0 => "kernel_get_rows_q5_0",
        GgmlDType::Q5_1 => "kernel_get_rows_q5_1",
        GgmlDType::Q8_0 => "kernel_get_rows_q8_0",
        GgmlDType::Q2K => "kernel_get_rows_q2_K",
        GgmlDType::Q3K => "kernel_get_rows_q3_K",
        GgmlDType::Q4K => "kernel_get_rows_q4_K",
        GgmlDType::Q5K => "kernel_get_rows_q5_K",
        GgmlDType::Q6K => "kernel_get_rows_q6_K",
        GgmlDType::IQ4NL => "kernel_get_rows_iq4_nl",
        GgmlDType::IQ4XS => "kernel_get_rows_iq4_xs",
        GgmlDType::Q8_1 => Err(MetalKernelError::UnsupportedDTypeForOp("Q8_1", "get_rows"))?,
        GgmlDType::Q8K => Err(MetalKernelError::UnsupportedDTypeForOp("Q8K", "get_rows"))?,
    };

    let pipeline = kernels.load_pipeline(device, Source::Quantized, name)?;
    let encoder = ep.encoder();
    let encoder: &ComputeCommandEncoder = encoder.as_ref();
    encoder.set_compute_pipeline_state(&pipeline);
    debug_group!(
        encoder,
        "qget_rows {name} ids={ids_len} hidden={hidden_size}"
    );

    let thread_groups_count = MTLSize {
        width: ids_len,
        height: 1,
        depth: 1,
    };
    let threads_per_threadgroup = MTLSize {
        width: 128,
        height: 1,
        depth: 1,
    };

    set_params!(
        encoder,
        (
            src,
            (ids, ids_offset),
            Output::new(dst),
            hidden_size as i64,
            row_stride as u64,
            0u64,
            ids_len as i64,
            core::mem::size_of::<u32>() as u64,
            0u64,
            dst_row_stride as u64,
            0u64
        )
    );

    encoder.dispatch_thread_groups(thread_groups_count, threads_per_threadgroup);
    Ok(())
}

fn divide(m: usize, b: usize) -> usize {
    m.div_ceil(b)
}

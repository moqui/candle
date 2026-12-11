//! A K-quant weight row against many tokens' Q8_K activations, for a mixture of experts' prompt on x86 with AVX-512
//! VNNI: the expert-major pass of `indexed_matmul_t` reads an expert's row once for all the tokens that chose it, so the
//! row is unpacked once and each token's dot product is a handful of wide instructions a superblock, where the vec-dot
//! kernels unpack the row again for each token.
//!
//! For a superblock of 256 values, with `q` the unsigned stored values and `a` the activations (scale `da`):
//!
//! ```text
//! Q4_K, Q5_K: sum = da * (d * sum_sub(sc_sub * sum(q a)) - dmin * sum_sub(m_sub * sum(a)))
//! Q6_K:       sum = da * (d * sum_sub(sc_sub * sum(q a)) - 32 d * sum_sub(sc_sub * sum(a)))   (values q - 32)
//! ```
//!
//! Weights and activations alike are laid out so that each 32-bit lane of the four 64-byte groups of a superblock
//! holds values of one sub-block (two lanes a sub-block of 32 for Q4_K and Q5_K, one a sub-block of 16 for Q6_K):
//! `vpdpbusd` (u8 times i8, four products summed into each i32 lane) then sums a superblock into one vector whose lanes
//! each belong to one sub-block, the scales apply as a vector of floats, and the second term is one more multiply-add
//! of the sub-blocks' scales with the activations' sums, prepared with the activations.

use super::k_quants::{BlockQ4K, BlockQ5K, BlockQ6K, BlockQ8K, QK_K};
use super::GgmlDType;
use core::arch::x86_64::*;

/// A row's superblock unpacked: its values in the lane layout, and per lane the factor of the first term and of the
/// second.
#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub(crate) struct Unpacked {
    q: [u8; QK_K],
    sc: [f32; 16],
    mn: [f32; 16],
}

impl Unpacked {
    const ZERO: Self = Self {
        q: [0; QK_K],
        sc: [0.0; 16],
        mn: [0.0; 16],
    };
}

/// An activation's superblock prepared: its values in the lane layout, its scale, and per lane its share of the
/// sums the second term takes (times the scale).
#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub(crate) struct Act {
    qs: [i8; QK_K],
    bs: [f32; 16],
    d: f32,
}

impl Act {
    const ZERO: Self = Self {
        qs: [0; QK_K],
        bs: [0.0; 16],
        d: 0.0,
    };
}

/// Two lanes a sub-block of 32 (Q4_K, Q5_K), or one a sub-block of 16 (Q6_K).
#[derive(Clone, Copy, PartialEq)]
enum Layout {
    K4,
    K6,
}

fn layout(dtype: GgmlDType) -> Layout {
    match dtype {
        GgmlDType::Q6K => Layout::K6,
        _ => Layout::K4,
    }
}

/// For group `z` and lane `l`, the index of the 4 values (a dword of the natural order) the lane holds.
const fn source(layout: Layout, z: usize, l: usize) -> usize {
    match layout {
        // Sub-block l / 2's dwords 2z + l % 2 (of its 8).
        Layout::K4 => (l / 2) * 8 + 2 * z + l % 2,
        // Sub-block l's dword z (of its 4).
        Layout::K6 => l * 4 + z,
    }
}

const fn sources(layout: Layout) -> [[u32; 16]; 4] {
    let mut t = [[0u32; 16]; 4];
    let mut z = 0;
    while z < 4 {
        let mut l = 0;
        while l < 16 {
            t[z][l] = source(layout, z, l) as u32;
            l += 1;
        }
        z += 1;
    }
    t
}

const SOURCES_K4: [[u32; 16]; 4] = sources(Layout::K4);
const SOURCES_K6: [[u32; 16]; 4] = sources(Layout::K6);

fn sources_of(layout: Layout) -> &'static [[u32; 16]; 4] {
    match layout {
        Layout::K4 => &SOURCES_K4,
        Layout::K6 => &SOURCES_K6,
    }
}

/// Whether `dtype` has this kernel on this CPU.
pub(crate) fn supported(dtype: GgmlDType) -> bool {
    use std::sync::OnceLock;
    static VNNI: OnceLock<bool> = OnceLock::new();
    matches!(dtype, GgmlDType::Q4K | GgmlDType::Q5K | GgmlDType::Q6K)
        && *VNNI.get_or_init(|| {
            is_x86_feature_detected!("avx512f")
                && is_x86_feature_detected!("avx512bw")
                && is_x86_feature_detected!("avx512vnni")
                && is_x86_feature_detected!("f16c")
        })
}

/// An activation's Q8_K block laid out for `dtype`'s rows.
fn prepare_one(lay: Layout, x: &BlockQ8K, a: &mut Act) {
    // SAFETY: i8 and u8 have one layout; AVX-512F is there wherever this module's kernels are used.
    unsafe {
        to_lanes(
            &*(x.qs.as_ptr() as *const [u8; QK_K]),
            sources_of(lay),
            &mut *(a.qs.as_mut_ptr() as *mut [u8; QK_K]),
        )
    };
    for l in 0..16 {
        a.bs[l] = x.d
            * match lay {
                // Each of the sub-block's two lanes takes half its sum.
                Layout::K4 => (x.bsums[l / 2 * 2] as f32 + x.bsums[l / 2 * 2 + 1] as f32) * 0.5,
                Layout::K6 => x.bsums[l] as f32,
            };
    }
    a.d = x.d;
}

/// The activations `xq` (rows of `kb` Q8_K blocks) prepared for `dtype`'s rows.
#[cfg(test)]
fn prepare(dtype: GgmlDType, xq: &[BlockQ8K]) -> Vec<Act> {
    let mut out = vec![Act::ZERO; xq.len()];
    for (a, x) in out.iter_mut().zip(xq) {
        prepare_one(layout(dtype), x, a);
    }
    out
}

/// An expert's rows a task of the pool takes, for all the (token, choice) pairs that chose the expert.
const ROWS_PER_TASK: usize = 32;

/// The mixture-of-experts products of each of `mats` for one input, expert by expert: each matrix is `(experts, n, k)`
/// blocks of `dtype` at a pointer, with its output `(batch, topk, n)`; `lhs` is `(batch, x_rows, k)` with `x_rows` 1
/// or `topk`, `ids` `(batch, topk)` (each below `experts`). The input is quantized and laid out once for all the
/// matrices, whose tasks share one pass of the pool.
///
/// # Safety
/// `supported(dtype)`; `k` is whole superblocks; each pointer is `experts * n * k / 256` readable blocks of `dtype`;
/// each output is `batch * topk * n` long and `lhs` `batch * x_rows * k`.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn indexed(
    dtype: GgmlDType,
    mats: &mut [(*const u8, &mut [f32])],
    (n_experts, n, k): (usize, usize, usize),
    lhs: &[f32],
    x_rows: usize,
    ids: &[u32],
    topk: usize,
) {
    use rayon::prelude::*;
    let kb = k / QK_K;
    let prepared = prepare_rows(dtype, lhs, k);
    let pairs = pairs_by_expert(ids, n_experts);
    let x_of = |pair: usize| if x_rows == 1 { pair / topk } else { pair };
    let row_bytes = kb * dtype.type_size();
    let slices = n.div_ceil(ROWS_PER_TASK);
    let tasks: Vec<(usize, usize, usize)> = (0..mats.len())
        .flat_map(|m| {
            let pairs = &pairs;
            (0..n_experts)
                .filter(move |&e| !pairs[e].is_empty())
                .flat_map(move |e| (0..slices).map(move |s| (m, e, s)))
        })
        .collect();
    let mats: Vec<(usize, usize)> = mats
        .iter_mut()
        .map(|(w, out)| (*w as usize, out.as_mut_ptr() as usize))
        .collect();
    tasks.par_iter().for_each_init(
        || (Vec::new(), Vec::new(), Vec::new(), Vec::new()),
        |(acts, ptrs, unpacked, dots), &(m, expert, slice)| {
            let (w, out) = mats[m];
            let rows = slice * ROWS_PER_TASK..((slice + 1) * ROWS_PER_TASK).min(n);
            acts.clear();
            acts.extend(pairs[expert].iter().map(|&pair| {
                let x = x_of(pair as usize);
                &prepared[x * kb..(x + 1) * kb]
            }));
            ptrs.clear();
            ptrs.extend(
                rows.clone()
                    .map(|row| (w + (expert * n + row) * row_bytes) as *const u8),
            );
            dots.clear();
            dots.resize(ptrs.len() * acts.len(), 0f32);
            rows_dots(dtype, ptrs, kb, acts, unpacked, dots);
            for (row, dots) in rows.zip(dots.chunks_exact(acts.len())) {
                for (&pair, &v) in pairs[expert].iter().zip(dots) {
                    // SAFETY: each (pair, row) of an output belongs to one task alone: the pair's expert and the
                    // row's slice; the index is within the output, `batch * topk * n` long.
                    *(out as *mut f32).add(pair as usize * n + row) = v;
                }
            }
        },
    );
}

/// Rows of activations quantized to Q8_K and laid out for `dtype`'s rows, a row per task of the pool.
fn prepare_rows(dtype: GgmlDType, lhs: &[f32], k: usize) -> Vec<Act> {
    use super::k_quants::GgmlType;
    use rayon::prelude::*;
    let kb = k / QK_K;
    let lay = layout(dtype);
    let mut prepared = vec![Act::ZERO; lhs.len() / k * kb];
    prepared
        .par_chunks_mut(kb)
        .zip(lhs.par_chunks(k))
        .for_each_init(Vec::new, |q, (a, x)| {
            q.resize(kb, BlockQ8K::zeros());
            BlockQ8K::from_float(x, q);
            for (a, q) in a.iter_mut().zip(q.iter()) {
                prepare_one(lay, q, a);
            }
        });
    prepared
}

/// The (token, choice) pairs that chose each expert.
fn pairs_by_expert(ids: &[u32], n_experts: usize) -> Vec<Vec<u32>> {
    let mut pairs: Vec<Vec<u32>> = vec![Vec::new(); n_experts];
    for (pair, &e) in ids.iter().enumerate() {
        pairs[e as usize].push(pair as u32);
    }
    pairs
}

/// The rows of a matrix of `dtype` the kernels read: `kb` blocks each, from `w`.
#[derive(Clone, Copy)]
pub(crate) struct Weights {
    pub(crate) w: *const u8,
    pub(crate) dtype: GgmlDType,
}

// SAFETY: the weights are read only, by the pool's tasks while the caller holds them.
unsafe impl Send for Weights {}
unsafe impl Sync for Weights {}

impl Weights {
    fn rows(
        &self,
        first: usize,
        rows: std::ops::Range<usize>,
        kb: usize,
        out: &mut Vec<*const u8>,
    ) {
        let row_bytes = kb * self.dtype.type_size();
        out.clear();
        out.extend(rows.map(|r| (self.w as usize + (first + r) * row_bytes) as *const u8));
    }
}

/// Rows of the output a task of the down projection takes, for every expert.
const DOWN_ROWS_PER_TASK: usize = 16;

/// A whole SwiGLU mixture of experts for a prompt (see `QTensor::moe_swiglu_cpu`): for `x` `(batch, k)` and its
/// choices `ids` and `weights` `(batch, topk)`, `out` `(batch, n)` gets `sum_j weights * down(silu(gate x) * up x)`.
/// Gate and up run in the same tasks, an expert's slice of rows each, writing the SwiGLU of their products; the down
/// projection's tasks each take a slice of the output's rows for every expert and add the weighted products into
/// `out` directly, so no buffer of every (token, choice)'s output is written and summed.
///
/// # Safety
/// The dtypes `supported`, gate's and up's alike; `k` and `width` whole superblocks; `gate` and `up` point to
/// `(experts, width, k)` blocks, `down` to `(experts, n, width)`; `ids` below `experts`; the slices sized as above.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn moe_swiglu(
    [gate, up, down]: [Weights; 3],
    (n_experts, width, n, k): (usize, usize, usize, usize),
    x: &[f32],
    ids: &[u32],
    weights: &[f32],
    topk: usize,
    out: &mut [f32],
) {
    use rayon::prelude::*;
    let (kb, kbw) = (k / QK_K, width / QK_K);
    let pairs = pairs_by_expert(ids, n_experts);
    let prepared = prepare_rows(gate.dtype, x, k);
    // Gate and up, an expert's slice of rows a task, into h `(pairs, width)`.
    let mut h = vec![0f32; ids.len() * width];
    let h_at = h.as_mut_ptr() as usize;
    let slices = width.div_ceil(ROWS_PER_TASK);
    let tasks: Vec<(usize, usize)> = (0..n_experts)
        .filter(|&e| !pairs[e].is_empty())
        .flat_map(|e| (0..slices).map(move |s| (e, s)))
        .collect();
    tasks.par_iter().for_each_init(
        || (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new()),
        |(acts, ptrs, unpacked, g, u), &(expert, slice)| {
            let rows = slice * ROWS_PER_TASK..((slice + 1) * ROWS_PER_TASK).min(width);
            acts.clear();
            acts.extend(pairs[expert].iter().map(|&pair| {
                let t = pair as usize / topk;
                &prepared[t * kb..(t + 1) * kb]
            }));
            let len = rows.len() * acts.len();
            g.clear();
            g.resize(len, 0f32);
            u.clear();
            u.resize(len, 0f32);
            gate.rows(expert * width, rows.clone(), kb, ptrs);
            rows_dots(gate.dtype, ptrs, kb, acts, unpacked, g);
            up.rows(expert * width, rows.clone(), kb, ptrs);
            rows_dots(up.dtype, ptrs, kb, acts, unpacked, u);
            for (i, row) in rows.enumerate() {
                for (j, &pair) in pairs[expert].iter().enumerate() {
                    let (g, u) = (g[i * acts.len() + j], u[i * acts.len() + j]);
                    // SAFETY: each (pair, row) of h belongs to this task alone (the pair's expert, the row's
                    // slice), and is within h.
                    *(h_at as *mut f32).add(pair as usize * width + row) =
                        g / (1.0 + (-g).exp()) * u;
                }
            }
        },
    );
    let prepared = prepare_rows(down.dtype, &h, width);
    drop(h);
    // Each expert's (token, weight) for its pairs, once rather than in the products' loop.
    let tokens: Vec<Vec<(usize, f32)>> = pairs
        .iter()
        .map(|p| {
            p.iter()
                .map(|&pair| (pair as usize / topk, weights[pair as usize]))
                .collect()
        })
        .collect();
    // Down, a slice of the output's rows a task for every expert, weighted into `out`.
    let out_at = out.as_mut_ptr() as usize;
    (0..n.div_ceil(DOWN_ROWS_PER_TASK))
        .into_par_iter()
        .for_each_init(
            || (Vec::new(), Vec::new(), Vec::new(), Vec::new()),
            |(acts, ptrs, unpacked, dots), slice| {
                let rows = slice * DOWN_ROWS_PER_TASK..((slice + 1) * DOWN_ROWS_PER_TASK).min(n);
                for (expert, pairs) in pairs.iter().enumerate().filter(|(_, p)| !p.is_empty()) {
                    acts.clear();
                    acts.extend(pairs.iter().map(|&pair| {
                        let p = pair as usize;
                        &prepared[p * kbw..(p + 1) * kbw]
                    }));
                    dots.clear();
                    dots.resize(rows.len() * acts.len(), 0f32);
                    down.rows(expert * n, rows.clone(), kbw, ptrs);
                    rows_dots(down.dtype, ptrs, kbw, acts, unpacked, dots);
                    let np = acts.len();
                    for (j, &(token, w)) in tokens[expert].iter().enumerate() {
                        // SAFETY: the output's rows of this slice belong to this task alone, for every token;
                        // they are within `out`, `batch * n` long.
                        let o = std::slice::from_raw_parts_mut(
                            (out_at as *mut f32).add(token * n + rows.start),
                            rows.len(),
                        );
                        for (i, o) in o.iter_mut().enumerate() {
                            *o += w * dots[i * np + j];
                        }
                    }
                }
            },
        );
}

/// The tokens a sweep over the rows takes: their activations stay in L1 while the rows pass (8 rows of 2048 values,
/// prepared, are 24 KB).
const TOKENS_PER_SWEEP: usize = 8;

/// `out[r * acts.len() + i]` = row `r` (`kb` blocks of `dtype` at `rows[r]`) dotted with the activations `acts[i]`
/// (`kb` each, prepared for `dtype`). The rows are unpacked first, then swept a few tokens at a time.
///
/// # Safety
/// `supported(dtype)`, and each of `rows` points to `kb` readable blocks of `dtype`.
pub(crate) unsafe fn rows_dots(
    dtype: GgmlDType,
    rows: &[*const u8],
    kb: usize,
    acts: &[&[Act]],
    unpacked: &mut Vec<Unpacked>,
    out: &mut [f32],
) {
    unpacked.clear();
    unpacked.resize(rows.len() * kb, Unpacked::ZERO);
    for (row, u) in rows.iter().zip(unpacked.chunks_exact_mut(kb)) {
        for (b, u) in u.iter_mut().enumerate() {
            unpack(dtype, *row, b, u);
        }
    }
    let tokens = acts.len();
    for (g, sweep) in acts.chunks(TOKENS_PER_SWEEP).enumerate() {
        let t0 = g * TOKENS_PER_SWEEP;
        for (r, u) in unpacked.chunks_exact(kb).enumerate() {
            let out = &mut out[r * tokens + t0..r * tokens + t0 + sweep.len()];
            let (fours, rest) = sweep.as_chunks::<4>();
            let (out4, out_rest) = out.as_chunks_mut::<4>();
            for (a, o) in fours.iter().zip(out4) {
                *o = dots::<4>(u, *a);
            }
            for (a, o) in rest.iter().zip(out_rest) {
                *o = dots::<1>(u, [a])[0];
            }
        }
    }
}

/// The row against `N` tokens at once, so the row's values and factors are loaded once for them.
#[allow(clippy::needless_range_loop)]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
unsafe fn dots<const N: usize>(row: &[Unpacked], acts: [&[Act]; N]) -> [f32; N] {
    let mut acc = [_mm512_setzero_ps(); N];
    for (b, u) in row.iter().enumerate() {
        let w = [
            _mm512_load_si512(u.q.as_ptr() as *const _),
            _mm512_load_si512(u.q.as_ptr().add(64) as *const _),
            _mm512_load_si512(u.q.as_ptr().add(128) as *const _),
            _mm512_load_si512(u.q.as_ptr().add(192) as *const _),
        ];
        let sc = _mm512_load_ps(u.sc.as_ptr());
        let mn = _mm512_load_ps(u.mn.as_ptr());
        for i in 0..N {
            let a = &acts[i][b];
            let x = |z: usize| _mm512_load_si512(a.qs.as_ptr().add(z * 64) as *const _);
            // Two chains of two, so the products' latency overlaps.
            let even = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w[0], x(0));
            let odd = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w[1], x(1));
            let even = _mm512_dpbusd_epi32(even, w[2], x(2));
            let odd = _mm512_dpbusd_epi32(odd, w[3], x(3));
            let f = _mm512_mul_ps(
                _mm512_cvtepi32_ps(_mm512_add_epi32(even, odd)),
                _mm512_set1_ps(a.d),
            );
            acc[i] = _mm512_fmadd_ps(f, sc, acc[i]);
            acc[i] = _mm512_fnmadd_ps(mn, _mm512_load_ps(a.bs.as_ptr()), acc[i]);
        }
    }
    let mut out = [0f32; N];
    for i in 0..N {
        out[i] = _mm512_reduce_add_ps(acc[i]);
    }
    out
}

/// Superblock `b` of the row at `row` unpacked straight to the lane layout: each lane's dword of packed bytes picked
/// by a two-register permute, its nibble (and Q5_K's fifth bit, Q6_K's two high bits) shifted out per lane.
#[target_feature(enable = "avx512f,avx512bw,f16c")]
unsafe fn unpack(dtype: GgmlDType, row: *const u8, b: usize, u: &mut Unpacked) {
    match dtype {
        GgmlDType::Q4K => {
            let blk = &*(row as *const BlockQ4K).add(b);
            lanes_k4(&blk.qs, None, &mut u.q);
            factors_k4(
                &blk.scales,
                f16_bits(blk.d.to_bits()),
                f16_bits(blk.dmin.to_bits()),
                u,
            );
        }
        GgmlDType::Q5K => {
            let blk = &*(row as *const BlockQ5K).add(b);
            lanes_k4(&blk.qs, Some(&blk.qh), &mut u.q);
            factors_k4(
                &blk.scales,
                f16_bits(blk.d.to_bits()),
                f16_bits(blk.dmin.to_bits()),
                u,
            );
        }
        GgmlDType::Q6K => {
            let blk = &*(row as *const BlockQ6K).add(b);
            lanes_q6k(blk, &mut u.q);
            let d = f16_bits(blk.d.to_bits());
            let sc = _mm512_mul_ps(
                _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(
                    blk.scales.as_ptr() as *const _
                ))),
                _mm512_set1_ps(d),
            );
            _mm512_store_ps(u.sc.as_mut_ptr(), sc);
            _mm512_store_ps(u.mn.as_mut_ptr(), _mm512_mul_ps(sc, _mm512_set1_ps(32.0)));
        }
        _ => unreachable!("supported() gates dtypes"),
    }
}

#[inline]
#[target_feature(enable = "f16c")]
unsafe fn f16_bits(bits: u16) -> f32 {
    _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(bits as i32)))
}

/// For group `z`, the index of each lane's dword among the packed bytes it is cut from (`qs` for Q4_K and Q5_K, `ql`
/// for Q6_K), and among the high bits (`qh`).
const fn packed_sources(layout: Layout) -> ([[u32; 16]; 4], [[u32; 16]; 4]) {
    let (mut lo, mut hi) = ([[0u32; 16]; 4], [[0u32; 16]; 4]);
    let mut z = 0;
    while z < 4 {
        let mut l = 0;
        while l < 16 {
            let (a, b) = match layout {
                // Sub-block l / 2 is chunk l / 4's low or high nibbles; its dword 2z + l % 2.
                Layout::K4 => ((l / 4) * 8 + 2 * z + l % 2, 2 * z + l % 2),
                // Sub-block l (16 values) is in half l / 8, at ql byte (l % 4) * 16 and qh byte (l % 2) * 16.
                Layout::K6 => (
                    (l / 8) * 16 + (l % 4) * 4 + z,
                    (l / 8) * 8 + (l % 2) * 4 + z,
                ),
            };
            lo[z][l] = a as u32;
            hi[z][l] = b as u32;
            l += 1;
        }
        z += 1;
    }
    (lo, hi)
}

const PACKED_K4: ([[u32; 16]; 4], [[u32; 16]; 4]) = packed_sources(Layout::K4);
const PACKED_K6: ([[u32; 16]; 4], [[u32; 16]; 4]) = packed_sources(Layout::K6);

// Q4_K, Q5_K: sub-block s is chunk s / 2's low (even s) or high (odd s) nibbles, its fifth bit Q5_K's bit s of qh.
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn lanes_k4(qs: &[u8; QK_K / 2], qh: Option<&[u8; QK_K / 8]>, out: &mut [u8; QK_K]) {
    let (q0, q1) = (
        _mm512_loadu_si512(qs.as_ptr() as *const _),
        _mm512_loadu_si512(qs.as_ptr().add(64) as *const _),
    );
    let low = _mm512_set1_epi8(0x0F);
    let high_nibble: __mmask16 = 0xCCCC; // lanes l with (l / 2) odd
    let qh = qh.map(|qh| _mm512_castsi256_si512(_mm256_loadu_si256(qh.as_ptr() as *const _)));
    let bit = _mm512_set_epi32(7, 7, 6, 6, 5, 5, 4, 4, 3, 3, 2, 2, 1, 1, 0, 0);
    for z in 0..4 {
        let v = _mm512_permutex2var_epi32(
            q0,
            _mm512_loadu_si512(PACKED_K4.0[z].as_ptr() as *const _),
            q1,
        );
        let lo = _mm512_and_si512(v, low);
        let hi = _mm512_and_si512(_mm512_srli_epi32(v, 4), low);
        let mut q = _mm512_mask_blend_epi32(high_nibble, lo, hi);
        if let Some(qh) = qh {
            let h = _mm512_permutexvar_epi32(
                _mm512_loadu_si512(PACKED_K4.1[z].as_ptr() as *const _),
                qh,
            );
            let h = _mm512_and_si512(_mm512_srlv_epi32(h, bit), _mm512_set1_epi8(1));
            q = _mm512_or_si512(q, _mm512_slli_epi32(h, 4));
        }
        _mm512_store_si512(out.as_mut_ptr().add(z * 64) as *mut _, q);
    }
}

// Q6_K: in each half of 128, ql's low nibbles hold values 0..64 and its high ones 64..128; qh two bits a value, from
// bit 2 * ((v % 128) / 32).
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn lanes_q6k(blk: &BlockQ6K, out: &mut [u8; QK_K]) {
    let (l0, l1) = (
        _mm512_loadu_si512(blk.ql.as_ptr() as *const _),
        _mm512_loadu_si512(blk.ql.as_ptr().add(64) as *const _),
    );
    let qh = _mm512_loadu_si512(blk.qh.as_ptr() as *const _);
    let low = _mm512_set1_epi8(0x0F);
    let high_nibble: __mmask16 = 0xF0F0; // lanes l with l % 8 >= 4
                                         // Lane l's shift: 2 * ((l % 8) / 2).
    let shift = _mm512_set_epi32(6, 6, 4, 4, 2, 2, 0, 0, 6, 6, 4, 4, 2, 2, 0, 0);
    for z in 0..4 {
        let v = _mm512_permutex2var_epi32(
            l0,
            _mm512_loadu_si512(PACKED_K6.0[z].as_ptr() as *const _),
            l1,
        );
        let lo = _mm512_and_si512(v, low);
        let hi = _mm512_and_si512(_mm512_srli_epi32(v, 4), low);
        let nib = _mm512_mask_blend_epi32(high_nibble, lo, hi);
        let h =
            _mm512_permutexvar_epi32(_mm512_loadu_si512(PACKED_K6.1[z].as_ptr() as *const _), qh);
        let h = _mm512_and_si512(_mm512_srlv_epi32(h, shift), _mm512_set1_epi8(3));
        _mm512_store_si512(
            out.as_mut_ptr().add(z * 64) as *mut _,
            _mm512_or_si512(nib, _mm512_slli_epi32(h, 4)),
        );
    }
}

// Each output group's dwords from the four natural groups: two two-source permutes and a blend.
#[target_feature(enable = "avx512f")]
unsafe fn to_lanes(natural: &[u8; QK_K], src: &[[u32; 16]; 4], out: &mut [u8; QK_K]) {
    let n = |z: usize| _mm512_loadu_si512(natural.as_ptr().add(z * 64) as *const _);
    let (n0, n1, n2, n3) = (n(0), n(1), n(2), n(3));
    for (z, idx) in src.iter().enumerate() {
        let idx = _mm512_loadu_si512(idx.as_ptr() as *const _);
        let low = _mm512_permutex2var_epi32(n0, idx, n1);
        let high = _mm512_permutex2var_epi32(n2, idx, n3);
        // Lanes whose source is in the second half (index bit 5) take the second permute.
        let upper = _mm512_test_epi32_mask(idx, _mm512_set1_epi32(32));
        _mm512_store_si512(
            out.as_mut_ptr().add(z * 64) as *mut _,
            _mm512_mask_blend_epi32(upper, low, high),
        );
    }
}

// ggml's 6-bit scales and mins of the eight sub-blocks of a Q4_K or Q5_K superblock.
fn scales_mins_k4(scales: &[u8; 12]) -> ([u8; 16], [u8; 16]) {
    let (mut sc, mut mn) = ([0u8; 16], [0u8; 16]);
    for j in 0..4 {
        sc[j] = scales[j] & 63;
        mn[j] = scales[j + 4] & 63;
        sc[j + 4] = (scales[j + 8] & 0x0F) | ((scales[j] >> 6) << 4);
        mn[j + 4] = (scales[j + 8] >> 4) | ((scales[j + 4] >> 6) << 4);
    }
    (sc, mn)
}

// Lane l takes sub-block l / 2's scale and min.
#[target_feature(enable = "avx512f")]
unsafe fn factors_k4(scales: &[u8; 12], d: f32, dmin: f32, u: &mut Unpacked) {
    let (sc, mn) = scales_mins_k4(scales);
    let pair = _mm512_set_epi32(7, 7, 6, 6, 5, 5, 4, 4, 3, 3, 2, 2, 1, 1, 0, 0);
    let lanes = |v: &[u8; 16], f: f32| {
        let v = _mm512_cvtepu8_epi32(_mm_loadu_si128(v.as_ptr() as *const _));
        _mm512_mul_ps(
            _mm512_cvtepi32_ps(_mm512_permutexvar_epi32(pair, v)),
            _mm512_set1_ps(f),
        )
    };
    _mm512_store_ps(u.sc.as_mut_ptr(), lanes(&sc, d));
    _mm512_store_ps(u.mn.as_mut_ptr(), lanes(&mn, dmin));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quantized::k_quants::GgmlType;

    /// `cargo test --release -p candle-core --lib moe_x86 -- --ignored --nocapture`
    #[test]
    #[ignore = "a timing"]
    fn row_dots_time() {
        if !supported(GgmlDType::Q4K) {
            return;
        }
        let (k, tokens, rows) = (2048, 16, 512);
        let kb = k / QK_K;
        let w: Vec<f32> = (0..rows * k)
            .map(|i| ((i * 7919) % 1000) as f32 / 500.0 - 1.0)
            .collect();
        let mut wq = vec![BlockQ4K::zeros(); rows * kb];
        BlockQ4K::from_float(&w, &mut wq);
        let x: Vec<f32> = (0..tokens * k)
            .map(|i| ((i * 104729) % 1000) as f32 / 500.0 - 1.0)
            .collect();
        let mut xq = vec![BlockQ8K::zeros(); tokens * kb];
        BlockQ8K::from_float(&x, &mut xq);
        let prepared = prepare(GgmlDType::Q4K, &xq);
        let acts: Vec<&[Act]> = prepared.chunks(kb).collect();
        let (mut u, mut out) = (Vec::new(), vec![0f32; 32 * tokens]);
        let reps = 200;
        let started = std::time::Instant::now();
        for _ in 0..reps {
            for r0 in (0..rows).step_by(32) {
                let ptrs: Vec<*const u8> = (r0..r0 + 32)
                    .map(|r| wq[r * kb..].as_ptr() as *const u8)
                    .collect();
                // SAFETY: Q4K is supported here, and the rows are within `wq`.
                unsafe { rows_dots(GgmlDType::Q4K, &ptrs, kb, &acts, &mut u, &mut out) };
            }
        }
        let per = started.elapsed().as_secs_f64() / (reps * rows * tokens * kb) as f64;
        let mut want = vec![0f32; tokens];
        let started = std::time::Instant::now();
        for _ in 0..reps {
            for r in 0..rows {
                for (o, x) in want.iter_mut().zip(xq.chunks(kb)) {
                    *o = BlockQ4K::vec_dot(k, &wq[r * kb..(r + 1) * kb], x);
                }
            }
        }
        let per_vd = started.elapsed().as_secs_f64() / (reps * rows * tokens * kb) as f64;
        for (g, w) in out[31 * tokens..].iter().zip(&want) {
            assert!((g - w).abs() < 1e-3 * w.abs().max(1.0), "{g} vs {w}");
        }
        println!(
            "row_dots {:.2} ns, vec_dot {:.2} ns a superblock-dot",
            per * 1e9,
            per_vd * 1e9
        );
    }
}

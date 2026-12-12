//! The non-linear 4-bit quantizations of ggml: `IQ4NL` (blocks of 32 with one f16 scale) and `IQ4XS` (super-blocks
//! of 256 with an f16 scale and a 6-bit scale per block of 32). Both map each 4-bit code through the same table of 16
//! signed levels rather than an affine grid.
//!
//! The dequantization and dot products follow ggml's reference C (`ggml-quants.c`: `dequantize_row_iq4_nl`,
//! `dequantize_row_iq4_xs`, `ggml_vec_dot_iq4_nl_q8_0`, `ggml_vec_dot_iq4_xs_q8_K`), and the quantizer is its
//! `quantize_row_iq4_nl_impl` as `quantize_iq4_nl` and `quantize_iq4_xs` call it (7 scale candidates each side), without
//! importance weights.
use super::k_quants::{BlockQ8K, BlockQ8_0, GgmlType, QK8_0, QK_K};
use super::utils::nearest_int;
use super::GgmlDType;
use half::f16;

/// Values per `IQ4NL` block.
pub const QK4_NL: usize = 32;

/// The 16 levels a 4-bit code stands for (ggml's `kvalues_iq4nl`).
pub const KVALUES_IQ4NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

#[derive(Debug, Clone, PartialEq)]
#[repr(C)]
pub struct BlockIQ4nl {
    pub(crate) d: f16,
    pub(crate) qs: [u8; QK4_NL / 2],
}
const _: () = assert!(std::mem::size_of::<BlockIQ4nl>() == 18);

#[derive(Debug, Clone, PartialEq)]
#[repr(C)]
pub struct BlockIQ4xs {
    pub(crate) d: f16,
    pub(crate) scales_h: u16,
    pub(crate) scales_l: [u8; QK_K / 64],
    pub(crate) qs: [u8; QK_K / 2],
}
const _: () = assert!(std::mem::size_of::<BlockIQ4xs>() == 136);

/// The code whose level is nearest `x` (in units of the scale), by the midpoints between levels (ggml's
/// `best_index_iq4nl`).
fn best_index(mid: &[f32; 15], x: f32) -> u8 {
    let mut l = 15u8;
    for &m in mid {
        l -= (x < m) as u8;
    }
    l
}

/// The values below which a block counts as all zeros (ggml's `GROUP_MAX_EPS`).
const GROUP_MAX_EPS: f32 = 1e-15;

/// The scale candidates tried on each side of the first guess (ggml quantizes these types with 7).
const NTRY: i32 = 7;

/// ggml's `quantize_row_iq4_nl_impl` without importance weights (each value weighted by its square): each block of 32
/// gets the scale, among a first guess and `2 * NTRY + 1` others, that best fits its values by weighted least squares.
/// For one block (`IQ4NL`) the scale is stored as is; for a super-block (`IQ4XS`) the scales are stored as 6-bit
/// multiples of one f16 scale, written into `scales`, and the codes are chosen again for the rounded scales. Returns
/// the f16 scale; `qs` gets the codes packed as ggml packs them (value `j` of each 32 in the low nibble of byte `j`,
/// value `j + 16` in its high nibble).
fn quantize_super_block(x: &[f32], qs: &mut [u8], scales: Option<(&mut u16, &mut [u8])>) -> f16 {
    const BLOCK: usize = 32;
    let values = KVALUES_IQ4NL.map(|v| v as f32);
    let mut mid = [0f32; 15];
    for k in 0..15 {
        mid[k] = 0.5 * (values[k] + values[k + 1]);
    }

    let n_blocks = x.len() / BLOCK;
    let mut codes = vec![0u8; x.len()];
    let mut block_scales = vec![0f32; n_blocks];
    let (mut max_scale, mut amax_scale) = (0f32, 0f32);
    for (ib, xb) in x.as_chunks::<BLOCK>().0.iter().enumerate() {
        let lb = &mut codes[ib * BLOCK..(ib + 1) * BLOCK];
        let (mut amax, mut max) = (0f32, 0f32);
        for &v in xb {
            if v.abs() > amax {
                amax = v.abs();
                max = v;
            }
        }
        if amax < GROUP_MAX_EPS {
            block_scales[ib] = 0.0;
            continue;
        }
        // Candidate 0 is the first guess (the largest value on the outermost negative level); the others shift that
        // level by -NTRY..=NTRY.
        let n_candidates = (2 * NTRY + 2) as usize;
        let mut inv = vec![0f32; n_candidates];
        inv[0] = values[0] / -max;
        for (t, inv) in inv.iter_mut().enumerate().skip(1) {
            *inv = (t as i32 - 1 - NTRY) as f32 / max + values[0] / max;
        }
        for (l, &v) in lb.iter_mut().zip(xb) {
            *l = best_index(&mid, inv[0] * v);
        }
        let mut sumqx = vec![0f32; n_candidates];
        let mut sumq2 = vec![0f32; n_candidates];
        for &v in xb {
            let w = v * v;
            for t in 0..n_candidates {
                let q = values[best_index(&mid, inv[t] * v) as usize];
                sumqx[t] += w * q * v;
                sumq2[t] += w * q * q;
            }
        }
        let mut d = if sumq2[0] > 0.0 {
            sumqx[0] / sumq2[0]
        } else {
            0.0
        };
        let mut best = d * sumqx[0];
        for t in 1..n_candidates {
            if sumq2[t] > 0.0 && sumqx[t] * sumqx[t] > best * sumq2[t] {
                d = sumqx[t] / sumq2[t];
                best = d * sumqx[t];
            }
        }
        block_scales[ib] = d;
        if d.abs() > amax_scale {
            amax_scale = d.abs();
            max_scale = d;
        }
    }

    let dh = match scales {
        Some((scales_h, scales_l)) => {
            *scales_h = 0;
            scales_l.fill(0);
            let d = -max_scale / 32.0;
            let dh = f16::from_f32(d);
            let id = if d != 0.0 { 1.0 / d } else { 0.0 };
            for (ib, xb) in x.as_chunks::<BLOCK>().0.iter().enumerate() {
                let l = nearest_int(id * block_scales[ib]).clamp(-32, 31);
                let dl = d * l as f32;
                let idl = if dl != 0.0 { 1.0 / dl } else { 0.0 };
                for (c, &v) in codes[ib * BLOCK..(ib + 1) * BLOCK].iter_mut().zip(xb) {
                    *c = best_index(&mid, idl * v);
                }
                let l = (l + 32) as u8;
                scales_l[ib / 2] |= (l & 0xf) << (4 * (ib % 2));
                *scales_h |= ((l >> 4) as u16) << (2 * ib);
            }
            dh
        }
        None => {
            let d = block_scales[0];
            let id = if d != 0.0 { 1.0 / d } else { 0.0 };
            for (c, &v) in codes.iter_mut().zip(x) {
                *c = best_index(&mid, id * v);
            }
            f16::from_f32(d)
        }
    };

    for (q, l) in qs
        .as_chunks_mut::<16>()
        .0
        .iter_mut()
        .zip(codes.as_chunks::<BLOCK>().0.iter())
    {
        for j in 0..16 {
            q[j] = l[j] | (l[j + 16] << 4);
        }
    }
    dh
}

impl GgmlType for BlockIQ4nl {
    const DTYPE: GgmlDType = GgmlDType::IQ4NL;
    const BLCK_SIZE: usize = QK4_NL;
    type VecDotType = BlockQ8_0;

    fn to_float(xs: &[Self], ys: &mut [f32]) {
        debug_assert_eq!(
            ys.len(),
            xs.len() * QK4_NL,
            "dequantize_row_iq4_nl: size mismatch"
        );
        for (x, ys) in xs.iter().zip(ys.as_chunks_mut::<QK4_NL>().0.iter_mut()) {
            let d = x.d.to_f32();
            for j in 0..QK4_NL / 2 {
                ys[j] = d * KVALUES_IQ4NL[(x.qs[j] & 0xf) as usize] as f32;
                ys[j + QK4_NL / 2] = d * KVALUES_IQ4NL[(x.qs[j] >> 4) as usize] as f32;
            }
        }
    }

    fn from_float(xs: &[f32], ys: &mut [Self]) {
        debug_assert_eq!(
            xs.len(),
            ys.len() * QK4_NL,
            "quantize_row_iq4_nl: size mismatch"
        );
        for (xs, y) in xs.as_chunks::<QK4_NL>().0.iter().zip(ys.iter_mut()) {
            y.d = quantize_super_block(xs, &mut y.qs, None);
        }
    }

    fn vec_dot(n: usize, xs: &[Self], ys: &[Self::VecDotType]) -> f32 {
        Self::vec_dot_unopt(n, xs, ys)
    }

    fn vec_dot_unopt(n: usize, xs: &[Self], ys: &[Self::VecDotType]) -> f32 {
        debug_assert!(
            n.is_multiple_of(QK4_NL),
            "vec_dot_iq4_nl_q8_0: {n} is not divisible by {QK4_NL}"
        );
        debug_assert_eq!(QK4_NL, QK8_0);
        let mut sumf = 0f32;
        for (x, y) in xs.iter().zip(ys.iter()).take(n / QK4_NL) {
            let mut sum = 0i32;
            for j in 0..QK4_NL / 2 {
                sum += KVALUES_IQ4NL[(x.qs[j] & 0xf) as usize] as i32 * y.qs[j] as i32;
                sum += KVALUES_IQ4NL[(x.qs[j] >> 4) as usize] as i32 * y.qs[j + QK4_NL / 2] as i32;
            }
            sumf += x.d.to_f32() * y.d.to_f32() * sum as f32;
        }
        sumf
    }
}

impl BlockIQ4xs {
    /// The 6-bit scale of block `ib` (0..8), as stored: the level multiplier is `scale - 32`.
    fn scale(&self, ib: usize) -> i32 {
        let lo = (self.scales_l[ib / 2] >> (4 * (ib % 2))) & 0xf;
        let hi = ((self.scales_h >> (2 * ib)) & 3) as u8;
        (lo | (hi << 4)) as i32
    }
}

impl GgmlType for BlockIQ4xs {
    const DTYPE: GgmlDType = GgmlDType::IQ4XS;
    const BLCK_SIZE: usize = QK_K;
    type VecDotType = BlockQ8K;

    fn to_float(xs: &[Self], ys: &mut [f32]) {
        debug_assert_eq!(
            ys.len(),
            xs.len() * QK_K,
            "dequantize_row_iq4_xs: size mismatch"
        );
        for (x, ys) in xs.iter().zip(ys.as_chunks_mut::<QK_K>().0.iter_mut()) {
            let d = x.d.to_f32();
            for (ib, (ys, qs)) in ys
                .as_chunks_mut::<32>()
                .0
                .iter_mut()
                .zip(x.qs.as_chunks::<16>().0.iter())
                .enumerate()
            {
                let dl = d * (x.scale(ib) - 32) as f32;
                for j in 0..16 {
                    ys[j] = dl * KVALUES_IQ4NL[(qs[j] & 0xf) as usize] as f32;
                    ys[j + 16] = dl * KVALUES_IQ4NL[(qs[j] >> 4) as usize] as f32;
                }
            }
        }
    }

    fn from_float(xs: &[f32], ys: &mut [Self]) {
        debug_assert_eq!(
            xs.len(),
            ys.len() * QK_K,
            "quantize_row_iq4_xs: size mismatch"
        );
        for (xs, y) in xs.as_chunks::<QK_K>().0.iter().zip(ys.iter_mut()) {
            y.d = quantize_super_block(xs, &mut y.qs, Some((&mut y.scales_h, &mut y.scales_l)));
        }
    }

    fn vec_dot(n: usize, xs: &[Self], ys: &[Self::VecDotType]) -> f32 {
        Self::vec_dot_unopt(n, xs, ys)
    }

    fn vec_dot_unopt(n: usize, xs: &[Self], ys: &[Self::VecDotType]) -> f32 {
        debug_assert!(
            n.is_multiple_of(QK_K),
            "vec_dot_iq4_xs_q8_K: {n} is not divisible by {QK_K}"
        );
        let mut sumf = 0f32;
        for (x, y) in xs.iter().zip(ys.iter()).take(n / QK_K) {
            let d4d8 = x.d.to_f32() * y.d;
            for (ib, (qs, q8)) in
                x.qs.as_chunks::<16>()
                    .0
                    .iter()
                    .zip(y.qs.as_chunks::<32>().0.iter())
                    .enumerate()
            {
                let mut sum = 0i32;
                for j in 0..16 {
                    sum += KVALUES_IQ4NL[(qs[j] & 0xf) as usize] as i32 * q8[j] as i32;
                    sum += KVALUES_IQ4NL[(qs[j] >> 4) as usize] as i32 * q8[j + 16] as i32;
                }
                sumf += d4d8 * (x.scale(ib) - 32) as f32 * sum as f32;
            }
        }
        sumf
    }
}

//! Activations quantized to Q8_0 and Q8_K with AVX2, where the CPU has it: the portable loops round each value through
//! `roundf`, a library call in a build for generic x86-64, which made quantizing a long row cost as much as some of
//! the products that read it. The results are those of the portable loops, byte for byte: values are rounded half
//! away from zero (truncated, then stepped away from zero when the remainder is at least a half, which is exact for
//! the magnitudes quantization sees), and Q8_K's scale comes from the first value of the largest magnitude.

use super::k_quants::{BlockQ8K, BlockQ8_0, QK8_0, QK_K};
use core::arch::x86_64::*;
use half::f16;

fn avx2() -> bool {
    use std::sync::OnceLock;
    static AVX2: OnceLock<bool> = OnceLock::new();
    *AVX2.get_or_init(|| is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma"))
}

/// `xs` quantized into `ys` as Q8_0; false (nothing written) where the CPU has no AVX2.
pub(crate) fn q8_0(xs: &[f32], ys: &mut [BlockQ8_0]) -> bool {
    if !avx2() || xs.len() != ys.len() * QK8_0 {
        return false;
    }
    // SAFETY: the CPU has AVX2 and FMA; the sizes were checked.
    unsafe { q8_0_avx2(xs, ys) };
    true
}

/// `xs` quantized into `ys` as Q8_K; false (nothing written) where the CPU has no AVX2.
pub(crate) fn q8k(xs: &[f32], ys: &mut [BlockQ8K]) -> bool {
    if !avx2() || xs.len() != ys.len() * QK_K {
        return false;
    }
    // SAFETY: the CPU has AVX2 and FMA; the sizes were checked.
    unsafe { q8k_avx2(xs, ys) };
    true
}

/// `roundf` of each lane: half away from zero.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn round_away(m: __m256) -> __m256 {
    let sign = _mm256_set1_ps(-0.0);
    let t = _mm256_round_ps(m, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);
    let f = _mm256_andnot_ps(sign, _mm256_sub_ps(m, t));
    let up = _mm256_cmp_ps(f, _mm256_set1_ps(0.5), _CMP_GE_OQ);
    let one = _mm256_or_ps(_mm256_and_ps(m, sign), _mm256_set1_ps(1.0));
    _mm256_add_ps(t, _mm256_and_ps(up, one))
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn hmax(v: __m256) -> f32 {
    let m = _mm_max_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    let m = _mm_max_ps(m, _mm_movehl_ps(m, m));
    _mm_cvtss_f32(_mm_max_ss(m, _mm_movehdup_ps(m)))
}

/// Four vectors of eight integral floats (within i8) to 32 bytes, in order.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn store_i8(v: [__m256; 4], dst: *mut i8) {
    let i = v.map(|v| _mm256_cvttps_epi32(v));
    let a = _mm256_packs_epi32(i[0], i[1]);
    let b = _mm256_packs_epi32(i[2], i[3]);
    let p = _mm256_packs_epi16(a, b);
    // The packs interleave the 128-bit lanes: put the dwords back in order.
    let p = _mm256_permutevar8x32_epi32(p, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
    _mm256_storeu_si256(dst as *mut __m256i, p);
}

#[target_feature(enable = "avx2,fma")]
unsafe fn q8_0_avx2(xs: &[f32], ys: &mut [BlockQ8_0]) {
    let sign = _mm256_set1_ps(-0.0);
    for (y, x) in ys.iter_mut().zip(xs.as_chunks::<QK8_0>().0) {
        let v: [__m256; 4] = std::array::from_fn(|i| _mm256_loadu_ps(x.as_ptr().add(i * 8)));
        let a = v.map(|v| _mm256_andnot_ps(sign, v));
        let amax = hmax(_mm256_max_ps(
            _mm256_max_ps(a[0], a[1]),
            _mm256_max_ps(a[2], a[3]),
        ));
        let d = amax / ((1 << 7) - 1) as f32;
        let id = if d != 0f32 { 1. / d } else { 0. };
        y.d = f16::from_f32(d);
        let idv = _mm256_set1_ps(id);
        store_i8(
            v.map(|v| round_away(_mm256_mul_ps(v, idv))),
            y.qs.as_mut_ptr(),
        );
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn q8k_avx2(xs: &[f32], ys: &mut [BlockQ8K]) {
    let sign = _mm256_set1_ps(-0.0);
    for (y, x) in ys.iter_mut().zip(xs.as_chunks::<QK_K>().0) {
        let mut m = _mm256_setzero_ps();
        for c in x.as_chunks::<8>().0 {
            m = _mm256_max_ps(m, _mm256_andnot_ps(sign, _mm256_loadu_ps(c.as_ptr())));
        }
        let amax = hmax(m);
        if amax == 0f32 {
            y.d = 0f32;
            y.qs.fill(0);
            y.bsums.fill(0);
            continue;
        }
        // The first value of that magnitude, with its sign.
        let max = x.iter().copied().find(|v| v.abs() == amax).unwrap_or(amax);
        let iscale = -127f32 / max;
        let s = _mm256_set1_ps(iscale);
        let (lo, hi) = (_mm256_set1_ps(-128.), _mm256_set1_ps(127.));
        for (g, c) in x.as_chunks::<32>().0.iter().enumerate() {
            let v: [__m256; 4] = std::array::from_fn(|i| {
                let r = round_away(_mm256_mul_ps(s, _mm256_loadu_ps(c.as_ptr().add(i * 8))));
                _mm256_min_ps(_mm256_max_ps(r, lo), hi)
            });
            store_i8(v, y.qs.as_mut_ptr().add(g * 32));
        }
        for (b, q) in y.bsums.iter_mut().zip(y.qs.as_chunks::<16>().0) {
            *b = q.iter().map(|&q| q as i32).sum::<i32>() as i16;
        }
        y.d = 1.0 / iscale;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quantized::k_quants::GgmlType;

    // The portable loops' results, as k_quants has them without AVX2.
    fn q8_0_scalar(xs: &[f32]) -> Vec<BlockQ8_0> {
        let mut ys = vec![BlockQ8_0::zeros(); xs.len() / QK8_0];
        for (y, x) in ys.iter_mut().zip(xs.as_chunks::<QK8_0>().0) {
            let amax = x.iter().fold(0f32, |a, v| a.max(v.abs()));
            let d = amax / 127.0;
            let id = if d != 0.0 { 1. / d } else { 0. };
            y.d = f16::from_f32(d);
            for (q, &v) in y.qs.iter_mut().zip(x) {
                *q = f32::round(v * id) as i8;
            }
        }
        ys
    }

    fn q8k_scalar(xs: &[f32]) -> Vec<BlockQ8K> {
        let mut ys = vec![BlockQ8K::zeros(); xs.len() / QK_K];
        for (y, x) in ys.iter_mut().zip(xs.as_chunks::<QK_K>().0) {
            let (mut max, mut amax) = (0f32, 0f32);
            for &v in x {
                if amax < v.abs() {
                    amax = v.abs();
                    max = v;
                }
            }
            if amax == 0.0 {
                continue;
            }
            let iscale = -127f32 / max;
            for (q, &v) in y.qs.iter_mut().zip(x) {
                *q = (iscale * v).round().clamp(-128., 127.) as i8;
            }
            for (b, q) in y.bsums.iter_mut().zip(y.qs.as_chunks::<16>().0) {
                *b = q.iter().map(|&q| q as i32).sum::<i32>() as i16;
            }
            y.d = 1.0 / iscale;
        }
        ys
    }

    /// Random rows, rows of exact halves after scaling, ties for the largest magnitude, and zeros give the portable
    /// loops' bytes.
    #[test]
    fn the_portable_loops_results() {
        if !avx2() {
            return;
        }
        let mut seed = 7u64;
        let mut next = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        };
        let mut rows: Vec<Vec<f32>> = (0..20)
            .map(|_| (0..QK_K).map(|_| next() * 3.0).collect())
            .collect();
        // Halves: multiples of 0.5 with a largest magnitude of 127, so x * id lands on .5 exactly.
        rows.push(
            (0..QK_K)
                .map(|i| ((i as f32) - 128.0) * 0.5)
                .chain([])
                .collect(),
        );
        rows.last_mut().unwrap()[3] = 127.0;
        // The largest magnitude twice, negative first.
        let mut tie: Vec<f32> = (0..QK_K).map(|_| next()).collect();
        tie[10] = -2.0;
        tie[200] = 2.0;
        rows.push(tie);
        rows.push(vec![0.0; QK_K]);
        for (r, xs) in rows.iter().enumerate() {
            let mut q = vec![BlockQ8_0::zeros(); QK_K / QK8_0];
            assert!(q8_0(xs, &mut q));
            for (a, b) in q.iter().zip(q8_0_scalar(xs)) {
                assert_eq!((a.d, a.qs), (b.d, b.qs), "Q8_0 of row {r}");
            }
            let mut q = vec![BlockQ8K::zeros(); 1];
            assert!(q8k(xs, &mut q));
            let want = q8k_scalar(xs);
            assert_eq!(
                (q[0].d, q[0].qs, q[0].bsums),
                (want[0].d, want[0].qs, want[0].bsums),
                "Q8_K of row {r}"
            );
        }
    }
}

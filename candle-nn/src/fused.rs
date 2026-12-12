//! Small fused operations of decoder steps (candle-kernels' `fused.cu`), each one CUDA launch where plain tensor
//! operations took several; the CPU runs the same loops. All f32.
//!
//! - [`causal_conv1d`]: a depthwise causal convolution over rows after a carried state, with dilation and an optional
//!   SiLU (Gated DeltaNet's and Mamba's short convolutions, Qwen4's PLE convolution).
//! - [`topk_softmax`]: a router's top k per row and their softmax among themselves.
//! - [`silu_mul`]: `silu(g) * u`.
//! - [`silu_scaled_prefix`]: `silu(x * scale)` over the first columns of each row.
//! - [`weighted_sum`]: `sum_i w[t][i] * y[t][i]`, the experts' outputs by their weights.
//! - [`add_gated`]: `base + y * sigmoid(x . v)` per row, a gated branch (a shared expert) added.
//! - [`top_k`]: each row's `k` largest and their indices, for a sampler.

use candle::{CpuStorage, DType, Layout, Result, Shape, Tensor};

fn cpu<'a>(s: &'a CpuStorage, l: &Layout, what: &str) -> Result<&'a [f32]> {
    let (Some((o1, o2)), CpuStorage::F32(v)) = (l.contiguous_offsets(), s) else {
        candle::bail!("{what}: inputs must be contiguous f32")
    };
    Ok(&v[o1..o2])
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[cfg(feature = "cuda")]
mod gpu {
    use candle::cuda_backend::cudarc::driver::{CudaView, LaunchConfig};
    use candle::{Layout, Result};

    pub fn view<'a>(
        s: &'a candle::CudaStorage,
        l: &Layout,
        what: &str,
    ) -> Result<CudaView<'a, f32>> {
        let Some((o1, o2)) = l.contiguous_offsets() else {
            candle::bail!("{what}: inputs must be contiguous")
        };
        Ok(s.as_cuda_slice::<f32>()?.slice(o1..o2))
    }

    pub fn held<'a>(s: &'a candle::Storage, l: &Layout, what: &str) -> Result<CudaView<'a, f32>> {
        let candle::Storage::Cuda(c) = s else {
            candle::bail!("{what}: every input must be on the device")
        };
        view(c, l, what)
    }

    pub fn grid(n: usize) -> LaunchConfig {
        LaunchConfig {
            grid_dim: (n.div_ceil(256).max(1) as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        }
    }
}

/// The depthwise causal convolution of `x` `(T, C)` after `state` `(hist, C)` with taps `w` `(C, K)` spaced by
/// `dilation` (`hist` is `(K - 1) * dilation`): `out[t][c] = sum_k w[c][k] * row(t + hist - (K - 1 - k) * dilation)[c]`
/// over the state's rows and then x's, then SiLU when `silu`. Returns the output `(T, C)` and the state after it (the
/// last `hist` rows).
pub fn causal_conv1d(
    x: &Tensor,
    state: &Tensor,
    w: &Tensor,
    dilation: usize,
    silu: bool,
) -> Result<(Tensor, Tensor)> {
    let (t, c) = x.dims2()?;
    let (hist, sc) = state.dims2()?;
    let (wc, k) = w.dims2()?;
    if sc != c || wc != c || k == 0 || hist != (k - 1) * dilation {
        candle::bail!(
            "causal_conv1d: x {:?}, state {:?} and taps {:?} do not fit dilation {dilation}",
            x.shape(),
            state.shape(),
            w.shape()
        )
    }
    let op = CausalConv1d {
        t,
        c,
        k,
        dilation,
        hist,
        silu,
    };
    let both = x
        .contiguous()?
        .apply_op3_no_bwd(&state.contiguous()?, &w.contiguous()?, &op)?;
    let out = both.narrow(0, 0, t * c)?.reshape((t, c))?;
    let state = both.narrow(0, t * c, hist * c)?.reshape((hist, c))?;
    // The state outlives the output, and a view would keep the output's memory too (a prompt's is the larger part):
    // then it gets a buffer of its own.
    let state = if t > hist {
        state.force_contiguous()?
    } else {
        state
    };
    Ok((out, state))
}

struct CausalConv1d {
    t: usize,
    c: usize,
    k: usize,
    dilation: usize,
    hist: usize,
    silu: bool,
}

impl candle::CustomOp3 for CausalConv1d {
    fn name(&self) -> &'static str {
        "causal-conv1d"
    }

    fn cpu_fwd(
        &self,
        s1: &CpuStorage,
        l1: &Layout,
        s2: &CpuStorage,
        l2: &Layout,
        s3: &CpuStorage,
        l3: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        let (x, state, w) = (
            cpu(s1, l1, "causal_conv1d")?,
            cpu(s2, l2, "causal_conv1d")?,
            cpu(s3, l3, "causal_conv1d")?,
        );
        let CausalConv1d {
            t,
            c,
            k,
            dilation,
            hist,
            silu: act,
        } = *self;
        let mut out = vec![0f32; t * c + hist * c];
        // A decode step's one token: the taps as stored, tap by tap over the channels, with no transposition for one use.
        if t == 1 {
            // Each tap reads a whole row, of the state or the input: picked once, then a run over the channels.
            let src = |i: usize| {
                if i < hist {
                    &state[i * c..(i + 1) * c]
                } else {
                    &x[(i - hist) * c..(i - hist + 1) * c]
                }
            };
            let rows: Vec<&[f32]> = (0..k)
                .map(|kk| src(hist - (k - 1 - kk) * dilation))
                .collect();
            let (o, next) = out.split_at_mut(c);
            for (kk, r) in rows.iter().enumerate() {
                for ((o, w), v) in o.iter_mut().zip(w[kk..].iter().step_by(k)).zip(r.iter()) {
                    *o += w * v;
                }
            }
            if act {
                for o in o.iter_mut() {
                    *o = silu(*o);
                }
            }
            // The state moves on a row: its last hist - 1 rows, then the input's.
            for (i, dst) in next.chunks_exact_mut(c).enumerate() {
                dst.copy_from_slice(src(1 + i));
            }
            let n = out.len();
            return Ok((CpuStorage::F32(out), Shape::from(n)));
        }
        // The taps by tap, so each is a run over the channels.
        let mut wt = vec![0f32; k * c];
        for (ch, taps) in w.chunks_exact(k).enumerate() {
            for (kk, &v) in taps.iter().enumerate() {
                wt[kk * c + ch] = v;
            }
        }
        let input = |i: usize| {
            if i < hist {
                &state[i * c..(i + 1) * c]
            } else {
                &x[(i - hist) * c..(i - hist + 1) * c]
            }
        };
        let token = |ti: usize, o: &mut [f32]| {
            o.fill(0.0);
            for kk in 0..k {
                let src = input(ti + hist - (k - 1 - kk) * dilation);
                for ((o, w), v) in o.iter_mut().zip(&wt[kk * c..(kk + 1) * c]).zip(src) {
                    *o += w * v;
                }
            }
            if act {
                for o in o.iter_mut() {
                    *o = silu(*o);
                }
            }
        };
        // A prompt's tokens on the pool; a decode step's one on the calling thread.
        use rayon::prelude::*;
        if t > 1 {
            out[..t * c]
                .par_chunks_mut(c)
                .enumerate()
                .for_each(|(ti, o)| token(ti, o));
        } else {
            out[..t * c]
                .chunks_mut(c)
                .enumerate()
                .for_each(|(ti, o)| token(ti, o));
        }
        for (i, dst) in out[t * c..].chunks_exact_mut(c).enumerate() {
            dst.copy_from_slice(input(t + i));
        }
        let n = out.len();
        Ok((CpuStorage::F32(out), Shape::from(n)))
    }

    #[cfg(feature = "metal")]
    fn metal_fwd(
        &self,
        s1: &candle::MetalStorage,
        l1: &Layout,
        s2: &candle::MetalStorage,
        l2: &Layout,
        s3: &candle::MetalStorage,
        l3: &Layout,
    ) -> Result<(candle::MetalStorage, Shape)> {
        use crate::metal::{self, FusedArg, FusedGrid};
        use candle::backend::BackendStorage;
        let what = "causal_conv1d";
        let CausalConv1d {
            t,
            c,
            k,
            dilation,
            hist,
            silu,
        } = *self;
        let dev = s1.device();
        let n = t * c + hist * c;
        let dst = metal::output(dev, n, DType::F32, what)?;
        metal::run(
            dev,
            "causal_conv1d_f32",
            &[
                metal::f32_input(s1, l1, what)?,
                metal::f32_input(s2, l2, what)?,
                metal::f32_input(s3, l3, what)?,
                FusedArg::Out(&dst, 0),
                FusedArg::Out(&dst, t * c * DType::F32.size_in_bytes()),
                FusedArg::I32(t as i32),
                FusedArg::I32(c as i32),
                FusedArg::I32(k as i32),
                FusedArg::I32(dilation as i32),
                FusedArg::I32(hist as i32),
                FusedArg::I32(silu as i32),
            ],
            &[],
            FusedGrid::Threads([c, t + hist, 1]),
        )?;
        Ok((metal::storage(dst, dev, n, DType::F32), Shape::from(n)))
    }

    #[cfg(feature = "cuda")]
    fn cuda_fwd(
        &self,
        s1: &candle::CudaStorage,
        l1: &Layout,
        s2: &candle::CudaStorage,
        l2: &Layout,
        s3: &candle::CudaStorage,
        l3: &Layout,
    ) -> Result<(candle::CudaStorage, Shape)> {
        use candle::cuda_backend::cudarc::driver::PushKernelArg;
        use candle::cuda_backend::{kernels, WrapErr};
        let CausalConv1d {
            t,
            c,
            k,
            dilation,
            hist,
            silu,
        } = *self;
        let dev = s1.device.clone();
        let (x, state, w) = (
            gpu::view(s1, l1, "causal_conv1d")?,
            gpu::view(s2, l2, "causal_conv1d")?,
            gpu::view(s3, l3, "causal_conv1d")?,
        );
        let n = t * c + hist * c;
        // SAFETY: the kernel writes every output and state element.
        let dst = unsafe { dev.alloc::<f32>(n)? };
        let (out, new_state) = (dst.slice(0..t * c), dst.slice(t * c..n));
        let func = dev.get_or_load_func("causal_conv1d_f32", &kernels::FUSED)?;
        let (t_i, c_i, k_i, d_i, h_i, s_i) = (
            t as i32,
            c as i32,
            k as i32,
            dilation as i32,
            hist as i32,
            silu as i32,
        );
        let mut b = func.builder();
        b.arg(&x);
        b.arg(&state);
        b.arg(&w);
        b.arg(&out);
        b.arg(&new_state);
        b.arg(&t_i);
        b.arg(&c_i);
        b.arg(&k_i);
        b.arg(&d_i);
        b.arg(&h_i);
        b.arg(&s_i);
        // SAFETY: ffi; sizes from the checked shapes.
        unsafe { b.launch(gpu::grid(c)) }.w()?;
        drop(b);
        Ok((
            candle::CudaStorage::wrap_cuda_slice(dst, dev),
            Shape::from(n),
        ))
    }
}

/// A router's `k` largest logits per row of `logits` `(rows, E)` (the lower index first on a tie) and their softmax
/// among themselves, which is the full softmax renormalized over them: `(ids (rows, k) u32, weights (rows, k))`.
pub fn topk_softmax(logits: &Tensor, k: usize) -> Result<(Tensor, Tensor)> {
    let (rows, e) = logits.dims2()?;
    if k == 0 || k > 32 || k > e {
        candle::bail!("topk_softmax: top {k} of {e}")
    }
    let both = logits
        .contiguous()?
        .apply_op1_no_bwd(&TopkSoftmax { rows, e, k })?;
    // The ids come back as f32 (exact below 2^24) beside the weights, one buffer of one dtype.
    let ids = both
        .narrow(0, 0, rows * k)?
        .reshape((rows, k))?
        .to_dtype(DType::U32)?;
    let weights = both.narrow(0, rows * k, rows * k)?.reshape((rows, k))?;
    Ok((ids, weights))
}

struct TopkSoftmax {
    rows: usize,
    e: usize,
    k: usize,
}

impl candle::CustomOp1 for TopkSoftmax {
    fn name(&self) -> &'static str {
        "topk-softmax"
    }

    fn cpu_fwd(&self, s: &CpuStorage, l: &Layout) -> Result<(CpuStorage, Shape)> {
        let logits = cpu(s, l, "topk_softmax")?;
        let TopkSoftmax { rows, e, k } = *self;
        let mut out = vec![0f32; 2 * rows * k];
        let (ids, weights) = out.split_at_mut(rows * k);
        // Each row's top k by a total order (larger first, then the lower index), selected and then sorted.
        let row = |r: usize, ids: &mut [f32], weights: &mut [f32], order: &mut Vec<usize>| {
            let l = &logits[r * e..(r + 1) * e];
            let cmp = |a: &usize, b: &usize| l[*b].total_cmp(&l[*a]).then(a.cmp(b));
            order.clear();
            order.extend(0..e);
            if k < e {
                order.select_nth_unstable_by(k - 1, cmp);
            }
            order[..k].sort_by(cmp);
            let m = l[order[0]];
            let sum: f32 = order[..k].iter().map(|&i| (l[i] - m).exp()).sum();
            for (s, &i) in order[..k].iter().enumerate() {
                ids[s] = i as f32;
                weights[s] = (l[i] - m).exp() / sum;
            }
        };
        use rayon::prelude::*;
        if rows > 1 {
            ids.par_chunks_mut(k)
                .zip(weights.par_chunks_mut(k))
                .enumerate()
                .for_each_init(Vec::new, |order, (r, (i, w))| row(r, i, w, order));
        } else {
            row(0, ids, weights, &mut Vec::new());
        }
        Ok((CpuStorage::F32(out), Shape::from(2 * rows * k)))
    }

    #[cfg(feature = "metal")]
    fn metal_fwd(
        &self,
        s: &candle::MetalStorage,
        l: &Layout,
    ) -> Result<(candle::MetalStorage, Shape)> {
        use crate::metal::{self, FusedArg, FusedGrid};
        use candle::backend::BackendStorage;
        let TopkSoftmax { rows, e, k } = *self;
        let dev = s.device();
        let n = 2 * rows * k;
        let both = metal::output(dev, n, DType::F32, "topk_softmax")?;
        metal::run(
            dev,
            "topk_softmax_f32",
            &[
                metal::f32_input(s, l, "topk_softmax")?,
                FusedArg::Out(&both, 0),
                FusedArg::I32(rows as i32),
                FusedArg::I32(e as i32),
                FusedArg::I32(k as i32),
            ],
            &[],
            FusedGrid::Simds([rows, 1, 1]),
        )?;
        Ok((metal::storage(both, dev, n, DType::F32), Shape::from(n)))
    }

    #[cfg(feature = "cuda")]
    fn cuda_fwd(
        &self,
        s: &candle::CudaStorage,
        l: &Layout,
    ) -> Result<(candle::CudaStorage, Shape)> {
        use candle::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
        use candle::cuda_backend::{kernels, WrapErr};
        let TopkSoftmax { rows, e, k } = *self;
        let dev = s.device.clone();
        let logits = gpu::view(s, l, "topk_softmax")?;
        if e <= 512 && k <= 32 {
            // The logits in registers, the ids and weights written straight into one buffer: one launch.
            // SAFETY: the kernel writes every id and weight.
            let both = unsafe { dev.alloc::<f32>(2 * rows * k)? };
            let func = dev.get_or_load_func("topk_softmax_reg_f32", &kernels::FUSED)?;
            let (r_i, e_i, k_i) = (rows as i32, e as i32, k as i32);
            let mut b = func.builder();
            b.arg(&logits);
            b.arg(&both);
            b.arg(&r_i);
            b.arg(&e_i);
            b.arg(&k_i);
            let cfg = LaunchConfig {
                grid_dim: (rows as u32, 1, 1),
                block_dim: (32, 1, 1),
                shared_mem_bytes: 0,
            };
            // SAFETY: ffi; sizes from the checked shapes.
            unsafe { b.launch(cfg) }.w()?;
            drop(b);
            return Ok((
                candle::CudaStorage::wrap_cuda_slice(both, dev),
                Shape::from(2 * rows * k),
            ));
        }
        // SAFETY: the kernel writes every id and weight.
        let ids = unsafe { dev.alloc::<u32>(rows * k)? };
        let weights = unsafe { dev.alloc::<f32>(rows * k)? };
        let func = dev.get_or_load_func("topk_softmax_f32", &kernels::FUSED)?;
        let (r_i, e_i, k_i) = (rows as i32, e as i32, k as i32);
        let mut b = func.builder();
        b.arg(&logits);
        b.arg(&ids);
        b.arg(&weights);
        b.arg(&r_i);
        b.arg(&e_i);
        b.arg(&k_i);
        let cfg = LaunchConfig {
            grid_dim: (rows as u32, 1, 1),
            block_dim: (32, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: ffi; sizes from the checked shapes.
        unsafe { b.launch(cfg) }.w()?;
        drop(b);
        // The ids as f32 beside the weights, to give one buffer as the CPU path does.
        let ids = candle::CudaStorage::wrap_cuda_slice(ids, dev.clone());
        let ids_f = {
            use candle::backend::BackendStorage;
            ids.to_dtype(&Layout::contiguous(rows * k), DType::F32)?
        };
        let ids_f = ids_f.as_cuda_slice::<f32>()?;
        // SAFETY: both halves are copied in below.
        let mut both = unsafe { dev.alloc::<f32>(2 * rows * k)? };
        dev.memcpy_dtod(ids_f, &mut both.slice_mut(0..rows * k))?;
        dev.memcpy_dtod(&weights, &mut both.slice_mut(rows * k..2 * rows * k))?;
        Ok((
            candle::CudaStorage::wrap_cuda_slice(both, dev),
            Shape::from(2 * rows * k),
        ))
    }
}

/// `silu(g) * u`, element by element.
pub fn silu_mul(g: &Tensor, u: &Tensor) -> Result<Tensor> {
    if g.shape() != u.shape() {
        candle::bail!("silu_mul: {:?} and {:?}", g.shape(), u.shape())
    }
    g.contiguous()?.apply_op2_no_bwd(&u.contiguous()?, &SiluMul)
}

struct SiluMul;

impl candle::CustomOp2 for SiluMul {
    fn name(&self) -> &'static str {
        "silu-mul"
    }

    fn cpu_fwd(
        &self,
        s1: &CpuStorage,
        l1: &Layout,
        s2: &CpuStorage,
        l2: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        let (g, u) = (cpu(s1, l1, "silu_mul")?, cpu(s2, l2, "silu_mul")?);
        let out = g.iter().zip(u).map(|(g, u)| silu(*g) * u).collect();
        Ok((CpuStorage::F32(out), l1.shape().clone()))
    }

    #[cfg(feature = "metal")]
    fn metal_fwd(
        &self,
        s1: &candle::MetalStorage,
        l1: &Layout,
        s2: &candle::MetalStorage,
        l2: &Layout,
    ) -> Result<(candle::MetalStorage, Shape)> {
        use crate::metal::{self, FusedArg, FusedGrid};
        use candle::backend::BackendStorage;
        let n = l1.shape().elem_count();
        let dev = s1.device();
        let out = metal::output(dev, n, DType::F32, "silu_mul")?;
        metal::run(
            dev,
            "silu_mul_f32",
            &[
                metal::f32_input(s1, l1, "silu_mul")?,
                metal::f32_input(s2, l2, "silu_mul")?,
                FusedArg::Out(&out, 0),
            ],
            &[],
            FusedGrid::Threads([n, 1, 1]),
        )?;
        Ok((metal::storage(out, dev, n, DType::F32), l1.shape().clone()))
    }

    #[cfg(feature = "cuda")]
    fn cuda_fwd(
        &self,
        s1: &candle::CudaStorage,
        l1: &Layout,
        s2: &candle::CudaStorage,
        l2: &Layout,
    ) -> Result<(candle::CudaStorage, Shape)> {
        use candle::cuda_backend::cudarc::driver::PushKernelArg;
        use candle::cuda_backend::{kernels, WrapErr};
        let n = l1.shape().elem_count();
        let dev = s1.device.clone();
        let (g, u) = (
            gpu::view(s1, l1, "silu_mul")?,
            gpu::view(s2, l2, "silu_mul")?,
        );
        // SAFETY: the kernel writes every element.
        let out = unsafe { dev.alloc::<f32>(n)? };
        let func = dev.get_or_load_func("silu_mul_f32", &kernels::FUSED)?;
        let mut b = func.builder();
        b.arg(&g);
        b.arg(&u);
        b.arg(&out);
        b.arg(&n);
        // SAFETY: ffi; sizes from the checked shapes.
        unsafe { b.launch(gpu::grid(n)) }.w()?;
        drop(b);
        Ok((
            candle::CudaStorage::wrap_cuda_slice(out, dev),
            l1.shape().clone(),
        ))
    }
}

/// `silu(x * scale)` over the first `width` columns of each row of `x` `(rows, cols)`: `(rows, width)`.
pub fn silu_scaled_prefix(x: &Tensor, width: usize, scale: f32) -> Result<Tensor> {
    let (rows, cols) = x.dims2()?;
    if width > cols {
        candle::bail!("silu_scaled_prefix: {width} of {cols} columns")
    }
    x.contiguous()?.apply_op1_no_bwd(&SiluScaledPrefix {
        rows,
        cols,
        width,
        scale,
    })
}

struct SiluScaledPrefix {
    rows: usize,
    cols: usize,
    width: usize,
    scale: f32,
}

impl candle::CustomOp1 for SiluScaledPrefix {
    fn name(&self) -> &'static str {
        "silu-scaled-prefix"
    }

    fn cpu_fwd(&self, s: &CpuStorage, l: &Layout) -> Result<(CpuStorage, Shape)> {
        let x = cpu(s, l, "silu_scaled_prefix")?;
        let SiluScaledPrefix {
            rows,
            cols,
            width,
            scale,
        } = *self;
        let mut out = Vec::with_capacity(rows * width);
        for r in 0..rows {
            out.extend(
                x[r * cols..r * cols + width]
                    .iter()
                    .map(|v| silu(v * scale)),
            );
        }
        Ok((CpuStorage::F32(out), Shape::from((rows, width))))
    }

    #[cfg(feature = "metal")]
    fn metal_fwd(
        &self,
        s: &candle::MetalStorage,
        l: &Layout,
    ) -> Result<(candle::MetalStorage, Shape)> {
        use crate::metal::{self, FusedArg, FusedGrid};
        use candle::backend::BackendStorage;
        let SiluScaledPrefix {
            rows,
            cols,
            width,
            scale,
        } = *self;
        let dev = s.device();
        let out = metal::output(dev, rows * width, DType::F32, "silu_scaled_prefix")?;
        metal::run(
            dev,
            "silu_scaled_prefix_f32",
            &[
                metal::f32_input(s, l, "silu_scaled_prefix")?,
                FusedArg::Out(&out, 0),
                FusedArg::I32(cols as i32),
                FusedArg::I32(width as i32),
                FusedArg::F32(scale),
            ],
            &[],
            FusedGrid::Threads([width, rows, 1]),
        )?;
        Ok((
            metal::storage(out, dev, rows * width, DType::F32),
            Shape::from((rows, width)),
        ))
    }

    #[cfg(feature = "cuda")]
    fn cuda_fwd(
        &self,
        s: &candle::CudaStorage,
        l: &Layout,
    ) -> Result<(candle::CudaStorage, Shape)> {
        use candle::cuda_backend::cudarc::driver::PushKernelArg;
        use candle::cuda_backend::{kernels, WrapErr};
        let SiluScaledPrefix {
            rows,
            cols,
            width,
            scale,
        } = *self;
        let dev = s.device.clone();
        let x = gpu::view(s, l, "silu_scaled_prefix")?;
        // SAFETY: the kernel writes every element.
        let out = unsafe { dev.alloc::<f32>(rows * width)? };
        let func = dev.get_or_load_func("silu_scaled_prefix_f32", &kernels::FUSED)?;
        let (r_i, c_i, w_i) = (rows as i32, cols as i32, width as i32);
        let mut b = func.builder();
        b.arg(&x);
        b.arg(&out);
        b.arg(&r_i);
        b.arg(&c_i);
        b.arg(&w_i);
        b.arg(&scale);
        // SAFETY: ffi; sizes from the checked shapes.
        unsafe { b.launch(gpu::grid(rows * width)) }.w()?;
        drop(b);
        Ok((
            candle::CudaStorage::wrap_cuda_slice(out, dev),
            Shape::from((rows, width)),
        ))
    }
}

/// `out[t] = sum_i w[t][i] * y[t][i]`: the rows of `y` `(T, k, n)` summed by their weights `w` `(T, k)`, `(T, n)`.
pub fn weighted_sum(y: &Tensor, w: &Tensor) -> Result<Tensor> {
    let (t, k, _) = y.dims3()?;
    if w.dims2()? != (t, k) {
        candle::bail!("weighted_sum: weights {:?} for {:?}", w.shape(), y.shape())
    }
    y.contiguous()?
        .apply_op2_no_bwd(&w.contiguous()?, &WeightedSum)
}

struct WeightedSum;

impl candle::CustomOp2 for WeightedSum {
    fn name(&self) -> &'static str {
        "weighted-sum"
    }

    fn cpu_fwd(
        &self,
        s1: &CpuStorage,
        l1: &Layout,
        s2: &CpuStorage,
        l2: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        let (y, w) = (cpu(s1, l1, "weighted_sum")?, cpu(s2, l2, "weighted_sum")?);
        let (t, k, n) = l1.shape().dims3()?;
        let mut out = vec![0f32; t * n];
        for ti in 0..t {
            for s in 0..k {
                let ws = w[ti * k + s];
                for (o, v) in out[ti * n..(ti + 1) * n]
                    .iter_mut()
                    .zip(&y[(ti * k + s) * n..(ti * k + s + 1) * n])
                {
                    *o += ws * v;
                }
            }
        }
        Ok((CpuStorage::F32(out), Shape::from((t, n))))
    }

    #[cfg(feature = "metal")]
    fn metal_fwd(
        &self,
        s1: &candle::MetalStorage,
        l1: &Layout,
        s2: &candle::MetalStorage,
        l2: &Layout,
    ) -> Result<(candle::MetalStorage, Shape)> {
        use crate::metal::{self, FusedArg, FusedGrid};
        use candle::backend::BackendStorage;
        let (t, k, n) = l1.shape().dims3()?;
        let dev = s1.device();
        let out = metal::output(dev, t * n, DType::F32, "weighted_sum")?;
        metal::run(
            dev,
            "weighted_sum_f32",
            &[
                metal::f32_input(s1, l1, "weighted_sum")?,
                metal::f32_input(s2, l2, "weighted_sum")?,
                FusedArg::Out(&out, 0),
                FusedArg::I32(k as i32),
                FusedArg::I32(n as i32),
            ],
            &[],
            FusedGrid::Threads([n, t, 1]),
        )?;
        Ok((
            metal::storage(out, dev, t * n, DType::F32),
            Shape::from((t, n)),
        ))
    }

    #[cfg(feature = "cuda")]
    fn cuda_fwd(
        &self,
        s1: &candle::CudaStorage,
        l1: &Layout,
        s2: &candle::CudaStorage,
        l2: &Layout,
    ) -> Result<(candle::CudaStorage, Shape)> {
        use candle::cuda_backend::cudarc::driver::PushKernelArg;
        use candle::cuda_backend::{kernels, WrapErr};
        let (t, k, n) = l1.shape().dims3()?;
        let dev = s1.device.clone();
        let (y, w) = (
            gpu::view(s1, l1, "weighted_sum")?,
            gpu::view(s2, l2, "weighted_sum")?,
        );
        // SAFETY: the kernel writes every element.
        let out = unsafe { dev.alloc::<f32>(t * n)? };
        let func = dev.get_or_load_func("weighted_sum_f32", &kernels::FUSED)?;
        let (t_i, k_i, n_i) = (t as i32, k as i32, n as i32);
        let mut b = func.builder();
        b.arg(&y);
        b.arg(&w);
        b.arg(&out);
        b.arg(&t_i);
        b.arg(&k_i);
        b.arg(&n_i);
        // SAFETY: ffi; sizes from the checked shapes.
        unsafe { b.launch(gpu::grid(t * n)) }.w()?;
        drop(b);
        Ok((
            candle::CudaStorage::wrap_cuda_slice(out, dev),
            Shape::from((t, n)),
        ))
    }
}

/// `base + y * sigmoid(x . v)` per row: `base`, `y` and `x` `(T, n)`, `v` `(n,)`.
pub fn add_gated(base: &Tensor, y: &Tensor, x: &Tensor, v: &Tensor) -> Result<Tensor> {
    let (t, n) = base.dims2()?;
    if y.dims2()? != (t, n) || x.dims2()? != (t, n) || v.dims1()? != n {
        candle::bail!(
            "add_gated: base {:?}, y {:?}, x {:?}, v {:?}",
            base.shape(),
            y.shape(),
            x.shape(),
            v.shape()
        )
    }
    base.contiguous()?.apply_op3_no_bwd(
        &y.contiguous()?,
        &x.contiguous()?,
        &AddGated { v: v.contiguous()? },
    )
}

struct AddGated {
    v: Tensor,
}

impl candle::CustomOp3 for AddGated {
    fn name(&self) -> &'static str {
        "add-gated"
    }

    fn cpu_fwd(
        &self,
        s1: &CpuStorage,
        l1: &Layout,
        s2: &CpuStorage,
        l2: &Layout,
        s3: &CpuStorage,
        l3: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        let (base, y, x) = (
            cpu(s1, l1, "add_gated")?,
            cpu(s2, l2, "add_gated")?,
            cpu(s3, l3, "add_gated")?,
        );
        let v = self.v.to_dtype(DType::F32)?.to_vec1::<f32>()?;
        let n = v.len();
        let mut out = base.to_vec();
        let row = |ti: usize, o: &mut [f32]| {
            let g = sigmoid(dot(&x[ti * n..(ti + 1) * n], &v));
            for (o, y) in o.iter_mut().zip(&y[ti * n..(ti + 1) * n]) {
                *o += y * g;
            }
        };
        use rayon::prelude::*;
        if out.len() > n {
            out.par_chunks_exact_mut(n)
                .enumerate()
                .for_each(|(ti, o)| row(ti, o));
        } else {
            out.chunks_exact_mut(n)
                .enumerate()
                .for_each(|(ti, o)| row(ti, o));
        }
        Ok((CpuStorage::F32(out), l1.shape().clone()))
    }

    #[cfg(feature = "metal")]
    fn metal_fwd(
        &self,
        s1: &candle::MetalStorage,
        l1: &Layout,
        s2: &candle::MetalStorage,
        l2: &Layout,
        s3: &candle::MetalStorage,
        l3: &Layout,
    ) -> Result<(candle::MetalStorage, Shape)> {
        use crate::metal::{self, FusedArg};
        use candle::backend::BackendStorage;
        let (t, n) = l1.shape().dims2()?;
        let dev = s1.device();
        let (v_s, v_l) = self.v.storage_and_layout();
        let out = metal::output(dev, t * n, DType::F32, "add_gated")?;
        let (grid, sums) = metal::rows_grid(t);
        metal::run(
            dev,
            "add_gated_f32",
            &[
                metal::f32_input(s1, l1, "add_gated")?,
                metal::f32_input(s2, l2, "add_gated")?,
                metal::f32_input(s3, l3, "add_gated")?,
                metal::f32_input(metal::held(&v_s, "add_gated")?, v_l, "add_gated")?,
                FusedArg::Out(&out, 0),
                FusedArg::I32(n as i32),
            ],
            &sums,
            grid,
        )?;
        Ok((
            metal::storage(out, dev, t * n, DType::F32),
            l1.shape().clone(),
        ))
    }

    #[cfg(feature = "cuda")]
    fn cuda_fwd(
        &self,
        s1: &candle::CudaStorage,
        l1: &Layout,
        s2: &candle::CudaStorage,
        l2: &Layout,
        s3: &candle::CudaStorage,
        l3: &Layout,
    ) -> Result<(candle::CudaStorage, Shape)> {
        use candle::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
        use candle::cuda_backend::{kernels, WrapErr};
        let (t, n) = l1.shape().dims2()?;
        let dev = s1.device.clone();
        let (base, y, x) = (
            gpu::view(s1, l1, "add_gated")?,
            gpu::view(s2, l2, "add_gated")?,
            gpu::view(s3, l3, "add_gated")?,
        );
        let (v_s, v_l) = self.v.storage_and_layout();
        let v = gpu::held(&v_s, v_l, "add_gated")?;
        // SAFETY: the kernel writes every element.
        let out = unsafe { dev.alloc::<f32>(t * n)? };
        let func = dev.get_or_load_func("add_gated_f32", &kernels::FUSED)?;
        let n_i = n as i32;
        let mut b = func.builder();
        b.arg(&base);
        b.arg(&y);
        b.arg(&x);
        b.arg(&v);
        b.arg(&out);
        b.arg(&n_i);
        let cfg = LaunchConfig {
            grid_dim: (t as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: ffi; sizes from the checked shapes.
        unsafe { b.launch(cfg) }.w()?;
        drop(b);
        Ok((
            candle::CudaStorage::wrap_cuda_slice(out, dev),
            l1.shape().clone(),
        ))
    }
}

/// The shapes and constants of a gated attention layer's fused ops: `heads` query heads and `kv_heads` key/value heads
/// of `head_dim`, rotary over the first `rot` dims of each.
#[derive(Debug, Clone, Copy)]
pub struct AttentionShape {
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub rot: usize,
}

/// Per-head RMS norms (weights `q_norm`, `k_norm` `(head_dim,)`, `eps`) of the queries in `qg` `(T, heads * 2 *
/// head_dim)` (each head's query, then its gate) and of `k` `(T, kv_heads * head_dim)`, then GPT-NeoX rotary embedding
/// over each head's first `rot` dims at positions `pos0..` with the inverse frequencies `inv_freq` `(rot / 2,)`.
/// Returns `q` `(T, heads, head_dim)` and `k` `(T, kv_heads, head_dim)`.
#[allow(clippy::too_many_arguments)]
pub fn qk_norm_rope(
    qg: &Tensor,
    k: &Tensor,
    q_norm: &Tensor,
    k_norm: &Tensor,
    inv_freq: &Tensor,
    shape: AttentionShape,
    pos0: usize,
    eps: f32,
) -> Result<(Tensor, Tensor)> {
    let AttentionShape {
        heads,
        kv_heads,
        head_dim: d,
        rot,
    } = shape;
    let (t, w) = qg.dims2()?;
    if w != heads * 2 * d
        || k.dims2()? != (t, kv_heads * d)
        || rot > d
        || rot % 2 != 0
        || d > 1024
        || d % 32 != 0
    {
        candle::bail!(
            "qk_norm_rope: qg {:?} and k {:?} do not fit {shape:?}",
            qg.shape(),
            k.shape()
        )
    }
    if q_norm.dims1()? != d || k_norm.dims1()? != d || inv_freq.dims1()? != rot / 2 {
        candle::bail!("qk_norm_rope: norm weights or frequencies have the wrong shape")
    }
    let op = QkNormRope {
        shape,
        t,
        pos0,
        eps,
        q_norm: q_norm.contiguous()?,
        k_norm: k_norm.contiguous()?,
        inv_freq: inv_freq.contiguous()?,
    };
    let both = qg.contiguous()?.apply_op2_no_bwd(&k.contiguous()?, &op)?;
    let q = both.narrow(0, 0, t * heads * d)?.reshape((t, heads, d))?;
    let k = both
        .narrow(0, t * heads * d, t * kv_heads * d)?
        .reshape((t, kv_heads, d))?;
    Ok((q, k))
}

struct QkNormRope {
    shape: AttentionShape,
    t: usize,
    pos0: usize,
    eps: f32,
    q_norm: Tensor,
    k_norm: Tensor,
    inv_freq: Tensor,
}

impl candle::CustomOp2 for QkNormRope {
    fn name(&self) -> &'static str {
        "qk-norm-rope"
    }

    fn cpu_fwd(
        &self,
        s1: &CpuStorage,
        l1: &Layout,
        s2: &CpuStorage,
        l2: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        let (qg, k) = (cpu(s1, l1, "qk_norm_rope")?, cpu(s2, l2, "qk_norm_rope")?);
        let AttentionShape {
            heads,
            kv_heads,
            head_dim: d,
            rot,
        } = self.shape;
        let (qn, kn, inv) = (
            self.q_norm.to_vec1::<f32>()?,
            self.k_norm.to_vec1::<f32>()?,
            self.inv_freq.to_vec1::<f32>()?,
        );
        let t = self.t;
        let mut out = vec![0f32; t * (heads + kv_heads) * d];
        let half = rot / 2;
        let eps = self.eps;
        // A head normalized and its first `rot` dims rotated by the token's angles.
        let one = |x: &[f32], w: &[f32], cs: &[(f32, f32)], dst: &mut [f32]| {
            let inv_rms = 1.0 / (x.iter().map(|v| v * v).sum::<f32>() / d as f32 + eps).sqrt();
            for ((o, x), w) in dst.iter_mut().zip(x).zip(w) {
                *o = x * inv_rms * w;
            }
            for (i, &(c, s)) in cs.iter().enumerate() {
                let (a, b) = (dst[i], dst[i + half]);
                dst[i] = a * c - b * s;
                dst[i + half] = a * s + b * c;
            }
        };
        let token = |ti: usize, qo: &mut [f32], ko: &mut [f32], cs: &mut Vec<(f32, f32)>| {
            let pos = (self.pos0 + ti) as f32;
            cs.clear();
            cs.extend(inv.iter().take(half).map(|f| {
                let (s, c) = (pos * f).sin_cos();
                (c, s)
            }));
            for (h, dst) in qo.chunks_exact_mut(d).enumerate() {
                let at = (ti * heads + h) * 2 * d;
                one(&qg[at..at + d], &qn, cs, dst);
            }
            for (h, dst) in ko.chunks_exact_mut(d).enumerate() {
                let at = (ti * kv_heads + h) * d;
                one(&k[at..at + d], &kn, cs, dst);
            }
        };
        let (qo, ko) = out.split_at_mut(t * heads * d);
        // A prompt's tokens on the pool; a decode step's one on the calling thread.
        use rayon::prelude::*;
        if t > 1 {
            qo.par_chunks_mut(heads * d)
                .zip(ko.par_chunks_mut(kv_heads * d))
                .enumerate()
                .for_each_init(Vec::new, |cs, (ti, (q, k))| token(ti, q, k, cs));
        } else {
            token(0, qo, ko, &mut Vec::new());
        }
        let n = out.len();
        Ok((CpuStorage::F32(out), Shape::from(n)))
    }

    #[cfg(feature = "metal")]
    fn metal_fwd(
        &self,
        s1: &candle::MetalStorage,
        l1: &Layout,
        s2: &candle::MetalStorage,
        l2: &Layout,
    ) -> Result<(candle::MetalStorage, Shape)> {
        use crate::metal::{self, FusedArg, FusedGrid};
        use candle::backend::BackendStorage;
        let what = "qk_norm_rope";
        let AttentionShape {
            heads,
            kv_heads,
            head_dim: d,
            rot,
        } = self.shape;
        let t = self.t;
        let dev = s1.device();
        let (qn_s, qn_l) = self.q_norm.storage_and_layout();
        let (kn_s, kn_l) = self.k_norm.storage_and_layout();
        let (if_s, if_l) = self.inv_freq.storage_and_layout();
        let n = t * (heads + kv_heads) * d;
        let dst = metal::output(dev, n, DType::F32, what)?;
        metal::run(
            dev,
            "qk_norm_rope_f32",
            &[
                metal::f32_input(s1, l1, what)?,
                metal::f32_input(s2, l2, what)?,
                metal::f32_input(metal::held(&qn_s, what)?, qn_l, what)?,
                metal::f32_input(metal::held(&kn_s, what)?, kn_l, what)?,
                metal::f32_input(metal::held(&if_s, what)?, if_l, what)?,
                FusedArg::Out(&dst, 0),
                FusedArg::Out(&dst, t * heads * d * DType::F32.size_in_bytes()),
                FusedArg::I32(t as i32),
                FusedArg::I32(heads as i32),
                FusedArg::I32(kv_heads as i32),
                FusedArg::I32(d as i32),
                FusedArg::I32(rot as i32),
                FusedArg::I32(self.pos0 as i32),
                FusedArg::F32(self.eps),
            ],
            &[d * DType::F32.size_in_bytes()],
            FusedGrid::Simds([t * (heads + kv_heads), 1, 1]),
        )?;
        Ok((metal::storage(dst, dev, n, DType::F32), Shape::from(n)))
    }

    #[cfg(feature = "cuda")]
    fn cuda_fwd(
        &self,
        s1: &candle::CudaStorage,
        l1: &Layout,
        s2: &candle::CudaStorage,
        l2: &Layout,
    ) -> Result<(candle::CudaStorage, Shape)> {
        use candle::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
        use candle::cuda_backend::{kernels, WrapErr};
        let AttentionShape {
            heads,
            kv_heads,
            head_dim: d,
            rot,
        } = self.shape;
        let t = self.t;
        let dev = s1.device.clone();
        let (qg, k) = (
            gpu::view(s1, l1, "qk_norm_rope")?,
            gpu::view(s2, l2, "qk_norm_rope")?,
        );
        let (qn_s, qn_l) = self.q_norm.storage_and_layout();
        let (kn_s, kn_l) = self.k_norm.storage_and_layout();
        let (if_s, if_l) = self.inv_freq.storage_and_layout();
        let (qn, kn, inv) = (
            gpu::held(&qn_s, qn_l, "qk_norm_rope")?,
            gpu::held(&kn_s, kn_l, "qk_norm_rope")?,
            gpu::held(&if_s, if_l, "qk_norm_rope")?,
        );
        let n = t * (heads + kv_heads) * d;
        // SAFETY: the kernel writes every query and key element.
        let dst = unsafe { dev.alloc::<f32>(n)? };
        let (qo, ko) = (dst.slice(0..t * heads * d), dst.slice(t * heads * d..n));
        let func = dev.get_or_load_func("qk_norm_rope_f32", &kernels::FUSED)?;
        let (t_i, h_i, hk_i, d_i, r_i, p_i) = (
            t as i32,
            heads as i32,
            kv_heads as i32,
            d as i32,
            rot as i32,
            self.pos0 as i32,
        );
        let mut b = func.builder();
        b.arg(&qg);
        b.arg(&k);
        b.arg(&qn);
        b.arg(&kn);
        b.arg(&inv);
        b.arg(&qo);
        b.arg(&ko);
        b.arg(&t_i);
        b.arg(&h_i);
        b.arg(&hk_i);
        b.arg(&d_i);
        b.arg(&r_i);
        b.arg(&p_i);
        b.arg(&self.eps);
        let cfg = LaunchConfig {
            grid_dim: ((t * (heads + kv_heads)) as u32, 1, 1),
            block_dim: (d as u32, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: ffi; sizes from the checked shapes.
        unsafe { b.launch(cfg) }.w()?;
        drop(b);
        Ok((
            candle::CudaStorage::wrap_cuda_slice(dst, dev),
            Shape::from(n),
        ))
    }
}

/// Writes keys `k` and values `v` `(T, kv_heads, head_dim)` at positions `pos0..` of `cache` `(2, kv_heads, cap,
/// head_dim)` (keys, then values), in place.
pub fn kv_write(cache: &Tensor, k: &Tensor, v: &Tensor, pos0: usize) -> Result<()> {
    let (two, hk, cap, d) = cache.dims4()?;
    let (t, khk, kd) = k.dims3()?;
    if two != 2
        || (khk, kd) != (hk, d)
        || v.dims3()? != (t, hk, d)
        || pos0 + t > cap
        || !cache.is_contiguous()
    {
        candle::bail!(
            "kv_write: {t} rows at {pos0} of a cache {:?} (contiguous: {})",
            cache.shape(),
            cache.is_contiguous()
        )
    }
    cache.inplace_op3(
        &k.contiguous()?,
        &v.contiguous()?,
        &KvWrite {
            t,
            hk,
            d,
            cap,
            pos0,
        },
    )
}

struct KvWrite {
    t: usize,
    hk: usize,
    d: usize,
    cap: usize,
    pos0: usize,
}

impl candle::InplaceOp3 for KvWrite {
    fn name(&self) -> &'static str {
        "kv-write"
    }

    fn cpu_fwd(
        &self,
        s1: &mut CpuStorage,
        l1: &Layout,
        s2: &CpuStorage,
        l2: &Layout,
        s3: &CpuStorage,
        l3: &Layout,
    ) -> Result<()> {
        let (k, v) = (
            cpu(s2, l2, "kv_write")?.to_vec(),
            cpu(s3, l3, "kv_write")?.to_vec(),
        );
        let KvWrite {
            t,
            hk,
            d,
            cap,
            pos0,
        } = *self;
        let (CpuStorage::F32(cache), Some((o, _))) = (s1, l1.contiguous_offsets()) else {
            candle::bail!("kv_write: the cache must be contiguous f32")
        };
        for (which, rows) in [k, v].iter().enumerate() {
            for ti in 0..t {
                for h in 0..hk {
                    let at = o + ((which * hk + h) * cap + pos0 + ti) * d;
                    cache[at..at + d]
                        .copy_from_slice(&rows[(ti * hk + h) * d..(ti * hk + h + 1) * d]);
                }
            }
        }
        Ok(())
    }

    #[cfg(feature = "metal")]
    fn metal_fwd(
        &self,
        s1: &mut candle::MetalStorage,
        l1: &Layout,
        s2: &candle::MetalStorage,
        l2: &Layout,
        s3: &candle::MetalStorage,
        l3: &Layout,
    ) -> Result<()> {
        use crate::metal::{self, FusedArg, FusedGrid};
        use candle::backend::BackendStorage;
        let KvWrite {
            t,
            hk,
            d,
            cap,
            pos0,
        } = *self;
        let dev = s1.device().clone();
        let dtype = s1.dtype();
        let name = match dtype {
            DType::F32 => "kv_write_f32",
            DType::F16 => "kv_write_f16",
            DType::F8E4M3 => "kv_write_f8e4m3",
            dt => candle::bail!("kv_write: no Metal kernel for a cache of {dt:?}"),
        };
        let Some((o1, _)) = l1.contiguous_offsets() else {
            candle::bail!("kv_write: the cache must be contiguous")
        };
        metal::run(
            &dev,
            name,
            &[
                FusedArg::Out(s1.buffer(), o1 * dtype.size_in_bytes()),
                metal::f32_input(s2, l2, "kv_write")?,
                metal::f32_input(s3, l3, "kv_write")?,
                FusedArg::I32(hk as i32),
                FusedArg::I32(d as i32),
                FusedArg::I32(cap as i32),
                FusedArg::I32(pos0 as i32),
            ],
            &[],
            FusedGrid::Threads([d, t * hk, 2]),
        )
    }

    #[cfg(feature = "cuda")]
    fn cuda_fwd(
        &self,
        s1: &mut candle::CudaStorage,
        l1: &Layout,
        s2: &candle::CudaStorage,
        l2: &Layout,
        s3: &candle::CudaStorage,
        l3: &Layout,
    ) -> Result<()> {
        use candle::cuda_backend::cudarc::driver::PushKernelArg;
        use candle::cuda_backend::{kernels, WrapErr};
        let KvWrite {
            t,
            hk,
            d,
            cap,
            pos0,
        } = *self;
        let dev = s1.device.clone();
        let (k, v) = (
            gpu::view(s2, l2, "kv_write")?,
            gpu::view(s3, l3, "kv_write")?,
        );
        let Some((o1, o2)) = l1.contiguous_offsets() else {
            candle::bail!("kv_write: the cache must be contiguous")
        };
        let (t_i, hk_i, d_i, c_i, p_i) = (t as i32, hk as i32, d as i32, cap as i32, pos0 as i32);
        let (mut cache32, mut cache16, mut cache8);
        let (func, mut b);
        match candle::backend::BackendStorage::dtype(&*s1) {
            DType::F32 => {
                cache32 = s1.as_cuda_slice_mut::<f32>()?.slice_mut(o1..o2);
                func = dev.get_or_load_func("kv_write_f32", &kernels::FUSED)?;
                b = func.builder();
                b.arg(&mut cache32);
            }
            DType::F16 => {
                cache16 = s1.as_cuda_slice_mut::<half::f16>()?.slice_mut(o1..o2);
                func = dev.get_or_load_func("kv_write_f16", &kernels::FUSED)?;
                b = func.builder();
                b.arg(&mut cache16);
            }
            DType::F8E4M3 => {
                cache8 = s1.as_cuda_slice_mut::<float8::F8E4M3>()?.slice_mut(o1..o2);
                func = dev.get_or_load_func("kv_write_f8e4m3", &kernels::FUSED)?;
                b = func.builder();
                b.arg(&mut cache8);
            }
            dt => candle::bail!("kv_write: no CUDA kernel for a cache of {dt:?}"),
        }
        b.arg(&k);
        b.arg(&v);
        b.arg(&t_i);
        b.arg(&hk_i);
        b.arg(&d_i);
        b.arg(&c_i);
        b.arg(&p_i);
        // SAFETY: ffi; the rows written are within the checked cache.
        unsafe { b.launch(gpu::grid(2 * t * hk * d)) }.w()?;
        Ok(())
    }
}

/// What a CPU attention task reads (see [`attention_gated`]).
struct Attend<'a> {
    q: &'a [f32],
    cache: &'a [f32],
    qg: &'a [f32],
    heads: usize,
    hk: usize,
    d: usize,
    cap: usize,
    pos0: usize,
    scale: f32,
    /// Each token's positions, `n` a row, or none for all up to its own.
    sel: Option<(&'a [u32], usize)>,
}

impl Attend<'_> {
    /// Token `ti`'s query heads that read key-value head `kvh`, into `o` (those heads' outputs, in order); with AVX2
    /// where the CPU has it (builds for generic x86-64 have SSE only).
    fn dispatch(&self, ti: usize, kvh: usize, o: &mut [f32], scores: &mut Vec<f32>) {
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            // SAFETY: the CPU has the features the function is compiled for.
            unsafe { self.run_avx2(ti, kvh, o, scores) };
            return;
        }
        self.run(ti, kvh, o, scores)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn run_avx2(&self, ti: usize, kvh: usize, o: &mut [f32], scores: &mut Vec<f32>) {
        self.run(ti, kvh, o, scores)
    }

    #[inline(always)]
    fn run(&self, ti: usize, kvh: usize, o: &mut [f32], scores: &mut Vec<f32>) {
        let (d, cap, hk) = (self.d, self.cap, self.hk);
        let group = self.heads / hk;
        let positions: Vec<usize> = match self.sel {
            Some((sel, n)) => sel[ti * n..(ti + 1) * n]
                .iter()
                .filter(|&&j| j != u32::MAX)
                .map(|&j| j as usize)
                .collect(),
            None => (0..self.pos0 + ti + 1).collect(),
        };
        let len = positions.len();
        let h0 = ti * self.heads + kvh * group;
        // The scores a row per head, then each head's softmax denominator.
        scores.clear();
        scores.resize(group * len + group, 0.0);
        let (scores, sums) = scores.split_at_mut(group * len);
        for (i, &j) in positions.iter().enumerate() {
            let kr = &self.cache[(kvh * cap + j) * d..(kvh * cap + j + 1) * d];
            for g in 0..group {
                let qr = &self.q[(h0 + g) * d..(h0 + g + 1) * d];
                scores[g * len + i] = dot(qr, kr) * self.scale;
            }
        }
        for (sc, sum) in scores.chunks_exact_mut(len).zip(sums.iter_mut()) {
            let m = sc.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let mut l = 0f32;
            for s in sc.iter_mut() {
                *s = (*s - m).exp();
                l += *s;
            }
            *sum = l;
        }
        o.fill(0.0);
        for (i, &j) in positions.iter().enumerate() {
            let vr = &self.cache[((hk + kvh) * cap + j) * d..((hk + kvh) * cap + j + 1) * d];
            for (g, og) in o.chunks_exact_mut(d).enumerate() {
                let p = scores[g * len + i];
                for (o, v) in og.iter_mut().zip(vr) {
                    *o += p * v;
                }
            }
        }
        for (g, og) in o.chunks_exact_mut(d).enumerate() {
            let at = h0 + g;
            let gate = &self.qg[at * 2 * d + d..(at + 1) * 2 * d];
            for (o, gt) in og.iter_mut().zip(gate) {
                *o = *o / sums[g] * sigmoid(*gt);
            }
        }
    }
}

/// A dot product in eight running sums, which the compiler keeps in a vector register.
#[inline(always)]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0f32; 8];
    let ((ac, ar), (bc, br)) = (a.as_chunks::<8>(), b.as_chunks::<8>());
    let tail: f32 = ar.iter().zip(br).map(|(x, y)| x * y).sum();
    for (x, y) in ac.iter().zip(bc) {
        for i in 0..8 {
            acc[i] += x[i] * y[i];
        }
    }
    acc.iter().sum::<f32>() + tail
}

/// Prompts of this many tokens or more run attention on the tensor cores (CUDA, sm_80 and up); fewer, and decode steps,
/// on the f32 kernel.
#[cfg(feature = "cuda")]
const ATTENTION_MMA_FROM: usize = 16;
/// Query rows a tensor-core attention block holds (`ATTN_ROWS` in fused.cu).
#[cfg(feature = "cuda")]
const ATTENTION_MMA_ROWS: usize = 64;

/// Causal attention of `q` `(T, heads, head_dim)` over `cache` `(2, kv_heads, cap, head_dim)`, whose first `pos0 + T`
/// positions are filled: token `t` sees positions up to `pos0 + t`, and query head `h` reads key and value head
/// `h / (heads / kv_heads)`. Scores are scaled by `scale`; each head's output is multiplied by sigmoid of its gate, the
/// second half of the head's `2 * head_dim` in `qg`. Returns `(T, heads * head_dim)`.
pub fn attention_gated(
    q: &Tensor,
    cache: &Tensor,
    qg: &Tensor,
    pos0: usize,
    scale: f32,
) -> Result<Tensor> {
    attention_gated_selected(q, cache, qg, pos0, scale, None, 1)
}

/// [`attention_gated`] where each token sees only the positions of its row of `sel` `(T, n)` u32 (`u32::MAX` for none;
/// each at most the token's own position), as a sparse attention's indexer picks them (QSA, [`qsa_select`]): whole
/// blocks of `block` positions and the token's own incomplete one. On CUDA a prompt's tokens attend in groups over the
/// union of their blocks on the tensor cores.
pub fn attention_gated_selected(
    q: &Tensor,
    cache: &Tensor,
    qg: &Tensor,
    pos0: usize,
    scale: f32,
    sel: Option<&Tensor>,
    block: usize,
) -> Result<Tensor> {
    let (t, heads, d) = q.dims3()?;
    let (two, hk, cap, cd) = cache.dims4()?;
    if two != 2
        || cd != d
        || hk == 0
        || heads % hk != 0
        || pos0 + t > cap
        || qg.dims2()? != (t, heads * 2 * d)
    {
        candle::bail!(
            "attention_gated: q {:?}, cache {:?} and qg {:?} do not fit at {pos0}",
            q.shape(),
            cache.shape(),
            qg.shape()
        )
    }
    let sel = match sel {
        Some(sel) => {
            let (st, _) = sel.dims2()?;
            if st != t || sel.dtype() != DType::U32 {
                candle::bail!(
                    "attention_gated: the selection {:?} {:?} is not (T, n) u32",
                    sel.shape(),
                    sel.dtype()
                )
            }
            Some(sel.contiguous()?)
        }
        None => None,
    };
    let op = AttentionGated {
        t,
        heads,
        hk,
        d,
        cap,
        pos0,
        scale,
        sel,
        block: block.max(1),
    };
    q.contiguous()?
        .apply_op3_no_bwd(&cache.contiguous()?, &qg.contiguous()?, &op)
}

struct AttentionGated {
    t: usize,
    heads: usize,
    hk: usize,
    d: usize,
    cap: usize,
    pos0: usize,
    scale: f32,
    /// Each token's positions `(T, n)` u32 (`u32::MAX` for none), or every position up to its own.
    sel: Option<Tensor>,
    /// The positions' blocks (QSA's 4): a prompt's tokens attend in groups over the union of their blocks (CUDA's).
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    block: usize,
}

#[cfg(feature = "cuda")]
impl AttentionGated {
    /// A prompt over QSA's picks on the tensor cores: qsa_group gathers each group of 8 tokens' blocks (their union,
    /// with a mask a block of the group's tokens that picked it), then attention_gated_mma_sel runs each group's 64
    /// query rows over them.
    #[allow(clippy::too_many_arguments)]
    fn grouped(
        &self,
        dev: &candle::CudaDevice,
        q: &candle::cuda_backend::cudarc::driver::CudaView<'_, f32>,
        s2: &candle::CudaStorage,
        l2: &Layout,
        qg: &candle::cuda_backend::cudarc::driver::CudaView<'_, f32>,
        out: candle::cuda_backend::cudarc::driver::CudaSlice<f32>,
        sel: &Tensor,
        suffix: &str,
    ) -> Result<(candle::CudaStorage, Shape)> {
        use candle::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
        use candle::cuda_backend::{kernels, WrapErr};
        let AttentionGated {
            t,
            heads,
            hk,
            d,
            cap,
            pos0,
            scale,
            block,
            ..
        } = *self;
        let group = ATTENTION_MMA_ROWS / (heads / hk);
        let n_groups = t.div_ceil(group);
        let (sel_storage, sel_layout) = sel.storage_and_layout();
        let candle::Storage::Cuda(sel_cuda) = &*sel_storage else {
            candle::bail!("attention_gated: the selection must be on the device")
        };
        let Some((o1, o2)) = sel_layout.contiguous_offsets() else {
            candle::bail!("attention_gated: the selection must be contiguous")
        };
        let n_sel = (o2 - o1) / t.max(1);
        let sel_view = sel_cuda.as_cuda_slice::<u32>()?.slice(o1..o2);
        // A group's blocks: at most each token's picks and its own incomplete block, and no more than there are.
        let blocks_total = (pos0 + t) / block + 1;
        let max_b = (group * (n_sel.div_ceil(block) + 1)).min(blocks_total);
        let n_words = blocks_total.div_ceil(4);
        // SAFETY: qsa_group zeroes each group's bitmap before reading it, and writes gblocks, gmasks and gcount for
        // every group before the attention reads them (up to gcount).
        let bitmap = unsafe { dev.alloc::<u32>(n_groups * n_words)? };
        let gblocks = unsafe { dev.alloc::<u32>(n_groups * max_b)? };
        let gmasks = unsafe { dev.alloc::<u8>(n_groups * max_b)? };
        let gcount = unsafe { dev.alloc::<u32>(n_groups)? };
        let func = dev.get_or_load_func("qsa_group", &kernels::FUSED)?;
        let (n_sel_i, t_i, p_i, b_i, g_i, w_i, mb_i) = (
            n_sel as i32,
            t as i32,
            pos0 as i32,
            block as i32,
            group as i32,
            n_words as i32,
            max_b as i32,
        );
        let mut b = func.builder();
        b.arg(&sel_view);
        b.arg(&n_sel_i);
        b.arg(&t_i);
        b.arg(&p_i);
        b.arg(&b_i);
        b.arg(&g_i);
        b.arg(&bitmap);
        b.arg(&w_i);
        b.arg(&gblocks);
        b.arg(&gmasks);
        b.arg(&gcount);
        b.arg(&mb_i);
        let cfg = LaunchConfig {
            grid_dim: (n_groups as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: ffi; the rows read are the checked selection's, the buffers sized above.
        unsafe { b.launch(cfg) }.w()?;
        drop(b);

        let smem = (ATTENTION_MMA_ROWS * (d + 8) + 4 * 16 * (d + 8)) * 2;
        let func = dev.get_or_load_func(
            &format!("attention_gated_mma_sel_{suffix}_d{d}"),
            &kernels::FUSED,
        )?;
        use candle::cuda_backend::cudarc::driver::sys::CUfunction_attribute;
        func.set_attribute(
            CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
            smem as i32,
        )
        .w()?;
        let Some((c1, c2)) = l2.contiguous_offsets() else {
            candle::bail!("attention_gated: the cache must be contiguous")
        };
        let (h_i, hk_i, c_i) = (heads as i32, hk as i32, cap as i32);
        let mut b = func.builder();
        b.arg(q);
        let (c32, c16, c8);
        match candle::backend::BackendStorage::dtype(s2) {
            DType::F16 => {
                c16 = s2.as_cuda_slice::<half::f16>()?.slice(c1..c2);
                b.arg(&c16);
            }
            DType::F8E4M3 => {
                c8 = s2.as_cuda_slice::<float8::F8E4M3>()?.slice(c1..c2);
                b.arg(&c8);
            }
            _ => {
                c32 = s2.as_cuda_slice::<f32>()?.slice(c1..c2);
                b.arg(&c32);
            }
        }
        b.arg(qg);
        b.arg(&out);
        b.arg(&t_i);
        b.arg(&h_i);
        b.arg(&hk_i);
        b.arg(&c_i);
        b.arg(&p_i);
        b.arg(&scale);
        b.arg(&gblocks);
        b.arg(&gmasks);
        b.arg(&gcount);
        b.arg(&mb_i);
        b.arg(&b_i);
        let cfg = LaunchConfig {
            grid_dim: (n_groups as u32, hk as u32, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: smem as u32,
        };
        // SAFETY: ffi; positions from the group's blocks, each within the cache (a selection's positions are at most
        // pos0 + t - 1 < cap).
        unsafe { b.launch(cfg) }.w()?;
        drop(b);
        Ok((
            candle::CudaStorage::wrap_cuda_slice(out, dev.clone()),
            Shape::from((t, heads * d)),
        ))
    }
}

impl candle::CustomOp3 for AttentionGated {
    fn name(&self) -> &'static str {
        "attention-gated"
    }

    fn cpu_fwd(
        &self,
        s1: &CpuStorage,
        l1: &Layout,
        s2: &CpuStorage,
        l2: &Layout,
        s3: &CpuStorage,
        l3: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        let (q, cache, qg) = (
            cpu(s1, l1, "attention_gated")?,
            cpu(s2, l2, "attention_gated")?,
            cpu(s3, l3, "attention_gated")?,
        );
        let AttentionGated {
            t,
            heads,
            hk,
            d,
            cap,
            pos0,
            scale,
            ..
        } = *self;
        let mut out = vec![0f32; t * heads * d];
        let sel_host = match &self.sel {
            Some(sel) => Some(sel.flatten_all()?.to_vec1::<u32>()?),
            None => None,
        };
        let run = Attend {
            q,
            cache,
            qg,
            heads,
            hk,
            d,
            cap,
            pos0,
            scale,
            sel: sel_host
                .as_deref()
                .map(|v| (v, v.len().checked_div(t).unwrap_or(0))),
        };
        // Each (token, key-value head) a task of the pool: the group of query heads that read that head, so each key
        // and value row is loaded once for all of them.
        let group = heads / hk;
        use rayon::prelude::*;
        if t > 1 {
            out.par_chunks_mut(group * d)
                .enumerate()
                .for_each_init(Vec::new, |scores, (at, o)| {
                    run.dispatch(at / hk, at % hk, o, scores)
                });
        } else {
            let mut scores = Vec::new();
            for (kvh, o) in out.chunks_mut(group * d).enumerate() {
                run.dispatch(0, kvh, o, &mut scores);
            }
        }
        Ok((CpuStorage::F32(out), Shape::from((t, heads * d))))
    }

    #[cfg(feature = "metal")]
    fn metal_fwd(
        &self,
        s1: &candle::MetalStorage,
        l1: &Layout,
        s2: &candle::MetalStorage,
        l2: &Layout,
        s3: &candle::MetalStorage,
        l3: &Layout,
    ) -> Result<(candle::MetalStorage, Shape)> {
        use crate::metal::{self, FusedArg, FusedGrid};
        use candle::backend::BackendStorage;
        let what = "attention_gated";
        let AttentionGated {
            t,
            heads,
            hk,
            d,
            cap,
            pos0,
            scale,
            ..
        } = *self;
        let dtype = s2.dtype();
        let name = match (dtype, d) {
            (DType::F32, 64) => "attention_gated_f32_d64",
            (DType::F32, 128) => "attention_gated_f32_d128",
            (DType::F32, 256) => "attention_gated_f32_d256",
            (DType::F16, 64) => "attention_gated_f16_d64",
            (DType::F16, 128) => "attention_gated_f16_d128",
            (DType::F16, 256) => "attention_gated_f16_d256",
            (DType::F8E4M3, 64) => "attention_gated_f8e4m3_d64",
            (DType::F8E4M3, 128) => "attention_gated_f8e4m3_d128",
            (DType::F8E4M3, 256) => "attention_gated_f8e4m3_d256",
            _ => candle::bail!("{what}: no Metal kernel for heads of {d}, a cache of {dtype:?}"),
        };
        let dev = s1.device();
        let q = metal::f32_input(s1, l1, what)?;
        let out = metal::output(dev, t * heads * d, DType::F32, what)?;
        // The selection, or (read by none) the queries in its place and 0 for every position.
        let held = self.sel.as_ref().map(|s| s.storage_and_layout());
        let (sel, n_sel) = match &held {
            Some((s, l)) => (
                metal::input(metal::held(s, what)?, l, DType::U32, what)?,
                l.shape().elem_count() / t.max(1),
            ),
            None => (q, 0),
        };
        metal::run(
            dev,
            name,
            &[
                q,
                metal::input(s2, l2, dtype, what)?,
                metal::f32_input(s3, l3, what)?,
                sel,
                FusedArg::Out(&out, 0),
                FusedArg::I32(heads as i32),
                FusedArg::I32(hk as i32),
                FusedArg::I32(cap as i32),
                FusedArg::I32(pos0 as i32),
                FusedArg::I32(n_sel as i32),
                FusedArg::F32(scale),
            ],
            // A row of d and a maximum and sum for each of the 8 simdgroups.
            &[8 * d * DType::F32.size_in_bytes(), 8 * 8],
            FusedGrid::Groups([heads, t, 1], 256),
        )?;
        Ok((
            metal::storage(out, dev, t * heads * d, DType::F32),
            Shape::from((t, heads * d)),
        ))
    }

    #[cfg(feature = "cuda")]
    fn cuda_fwd(
        &self,
        s1: &candle::CudaStorage,
        l1: &Layout,
        s2: &candle::CudaStorage,
        l2: &Layout,
        s3: &candle::CudaStorage,
        l3: &Layout,
    ) -> Result<(candle::CudaStorage, Shape)> {
        use candle::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
        use candle::cuda_backend::{kernels, WrapErr};
        let AttentionGated {
            t,
            heads,
            hk,
            d,
            cap,
            pos0,
            scale,
            ..
        } = *self;
        let dpl = match d {
            64 => 2,
            128 => 4,
            256 => 8,
            _ => candle::bail!("attention_gated: no CUDA kernel for heads of {d}"),
        };
        let cache_dtype = candle::backend::BackendStorage::dtype(s2);
        let (half_cache, suffix) = match cache_dtype {
            DType::F32 => (false, "f32"),
            DType::F16 => (true, "f16"),
            DType::F8E4M3 => (false, "f8e4m3"),
            dt => candle::bail!("attention_gated: no CUDA kernel for a cache of {dt:?}"),
        };
        let dev = s1.device.clone();
        // A prompt on the tensor cores (sm_80 and up), where a key/value head's query heads fill its 64 rows evenly.
        let group = heads / hk;
        let tensor_cores = (self.sel.is_none() || ATTENTION_MMA_ROWS / group <= 8)
            && t >= ATTENTION_MMA_FROM
            && ATTENTION_MMA_ROWS.is_multiple_of(group)
            && {
                use candle::cuda_backend::cudarc::driver::sys::CUdevice_attribute;
                let ctx = dev.cuda_stream().context().clone();
                ctx.attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)
                    .map(|major| major >= 8)
                    .unwrap_or(false)
            };
        let (q, qg) = (
            gpu::view(s1, l1, "attention_gated")?,
            gpu::view(s3, l3, "attention_gated")?,
        );
        let Some((c1, c2)) = l2.contiguous_offsets() else {
            candle::bail!("attention_gated: the cache must be contiguous")
        };
        // SAFETY: the kernel writes every element.
        let out = unsafe { dev.alloc::<f32>(t * heads * d)? };
        let (t_i, h_i, hk_i, p_i) = (t as i32, heads as i32, hk as i32, pos0 as i32);
        if tensor_cores {
            // A group's mask of its tokens is a byte: groups of 8 tokens or fewer (8 query heads a key/value head or
            // more, as Qwen4's); others take the per-token kernel.
            match &self.sel {
                Some(sel) if ATTENTION_MMA_ROWS / group <= 8 => {
                    return self.grouped(&dev, &q, s2, l2, &qg, out, sel, suffix);
                }
                _ => {}
            }
            // The keys and values in f16 (2, hk, positions, d): the cache itself, or an f32 or fp8 cache's first
            // pos0 + t positions copied (zeros up to a whole number of 16-position tiles).
            let n = pos0 + t;
            let n_pad = n.div_ceil(16) * 16;
            let copy;
            let (kv, kv_cap) = if half_cache {
                (s2.as_cuda_slice::<half::f16>()?.slice(c1..c2), cap)
            } else {
                // SAFETY: attn_kv_half writes every element.
                copy = unsafe { dev.alloc::<half::f16>(2 * hk * n_pad * d)? };
                let (c32, c8);
                let name = if cache_dtype == DType::F8E4M3 {
                    format!("attn_kv_half_f8e4m3_d{d}")
                } else {
                    format!("attn_kv_half_d{d}")
                };
                let func = dev.get_or_load_func(&name, &kernels::FUSED)?;
                let (c_i, n_i, n_pad_i) = (cap as i32, n as i32, n_pad as i32);
                let mut b = func.builder();
                if cache_dtype == DType::F8E4M3 {
                    c8 = s2.as_cuda_slice::<float8::F8E4M3>()?.slice(c1..c2);
                    b.arg(&c8);
                } else {
                    c32 = s2.as_cuda_slice::<f32>()?.slice(c1..c2);
                    b.arg(&c32);
                }
                b.arg(&copy);
                b.arg(&hk_i);
                b.arg(&c_i);
                b.arg(&n_i);
                b.arg(&n_pad_i);
                // SAFETY: ffi; the cache holds hk key and value heads of cap positions, n <= cap.
                unsafe { b.launch(gpu::grid(2 * hk * n_pad * d)) }.w()?;
                drop(b);
                (copy.slice(..), n_pad)
            };
            // Shared memory: the 64 rows' queries and two tiles of 16 positions' keys and values, each row padded by 8
            // halves, all f16: attn_mma_smem in fused.cu.
            let smem = (ATTENTION_MMA_ROWS * (d + 8) + 4 * 16 * (d + 8)) * 2;
            let tokens = ATTENTION_MMA_ROWS / group;
            let func =
                dev.get_or_load_func(&format!("attention_gated_mma_f16_d{d}"), &kernels::FUSED)?;
            use candle::cuda_backend::cudarc::driver::sys::CUfunction_attribute;
            func.set_attribute(
                CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                smem as i32,
            )
            .w()?;
            let kv_cap_i = kv_cap as i32;
            let mut b = func.builder();
            b.arg(&q);
            b.arg(&kv);
            b.arg(&qg);
            b.arg(&out);
            b.arg(&t_i);
            b.arg(&h_i);
            b.arg(&hk_i);
            b.arg(&kv_cap_i);
            b.arg(&p_i);
            b.arg(&scale);
            let cfg = LaunchConfig {
                grid_dim: (t.div_ceil(tokens) as u32, hk as u32, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: smem as u32,
            };
            // SAFETY: ffi; sizes from the checked shapes and the buffers above.
            unsafe { b.launch(cfg) }.w()?;
            drop(b);
            return Ok((
                candle::CudaStorage::wrap_cuda_slice(out, dev),
                Shape::from((t, heads * d)),
            ));
        }
        let kernel = format!("attention_gated_{suffix}_d{dpl}");
        let func = dev.get_or_load_func(&kernel, &kernels::FUSED)?;
        let c_i = cap as i32;
        let mut b = func.builder();
        b.arg(&q);
        let (cache32, cache16, cache8);
        match cache_dtype {
            DType::F16 => {
                cache16 = s2.as_cuda_slice::<half::f16>()?.slice(c1..c2);
                b.arg(&cache16);
            }
            DType::F8E4M3 => {
                cache8 = s2.as_cuda_slice::<float8::F8E4M3>()?.slice(c1..c2);
                b.arg(&cache8);
            }
            _ => {
                cache32 = s2.as_cuda_slice::<f32>()?.slice(c1..c2);
                b.arg(&cache32);
            }
        }
        b.arg(&qg);
        b.arg(&out);
        b.arg(&t_i);
        b.arg(&h_i);
        b.arg(&hk_i);
        b.arg(&c_i);
        b.arg(&p_i);
        b.arg(&scale);
        // The selection, or a null pointer and 0 for every position.
        let (sel_storage, sel_layout);
        let sel_view;
        let null = 0u64;
        let n_sel_i: i32;
        match &self.sel {
            Some(sel) => {
                (sel_storage, sel_layout) = sel.storage_and_layout();
                let candle::Storage::Cuda(sel_cuda) = &*sel_storage else {
                    candle::bail!("attention_gated: the selection must be on the device")
                };
                let Some((o1, o2)) = sel_layout.contiguous_offsets() else {
                    candle::bail!("attention_gated: the selection must be contiguous")
                };
                n_sel_i = ((o2 - o1) / t.max(1)) as i32;
                sel_view = sel_cuda.as_cuda_slice::<u32>()?.slice(o1..o2);
                b.arg(&sel_view);
            }
            None => {
                n_sel_i = 0;
                b.arg(&null);
            }
        }
        b.arg(&n_sel_i);
        // A few tokens' blocks (a decode step: 16 for Qwen4) leave the GPU idle over many positions: each takes a run
        // of them, about 280 blocks in all with runs of at least 64 positions, and attention_combine merges the runs.
        let positions = if self.sel.is_some() {
            n_sel_i as usize
        } else {
            pos0 + t
        };
        let nsplit = (280usize.div_ceil(t * heads)).min(positions / 64).max(1);
        // SAFETY: with nsplit > 1 the kernel writes every split's row before attention_combine reads it.
        let part = if nsplit > 1 {
            Some(unsafe { dev.alloc::<f32>(t * heads * nsplit * (d + 2))? })
        } else {
            None
        };
        let nsplit_i = nsplit as i32;
        b.arg(&nsplit_i);
        match &part {
            Some(part) => b.arg(part),
            None => b.arg(&null),
        };
        let cfg = LaunchConfig {
            grid_dim: ((t * heads) as u32, nsplit as u32, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: ffi; sizes from the checked shapes.
        unsafe { b.launch(cfg) }.w()?;
        drop(b);
        if let Some(part) = part {
            let func = dev.get_or_load_func("attention_combine", &kernels::FUSED)?;
            let (d_i, h_i2) = (d as i32, heads as i32);
            let mut b = func.builder();
            b.arg(&part);
            b.arg(&qg);
            b.arg(&out);
            b.arg(&t_i);
            b.arg(&h_i2);
            b.arg(&d_i);
            b.arg(&nsplit_i);
            let cfg = LaunchConfig {
                grid_dim: ((t * heads) as u32, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            // SAFETY: ffi; part holds every split's row, out (t, heads * d).
            unsafe { b.launch(cfg) }.w()?;
        }
        Ok((
            candle::CudaStorage::wrap_cuda_slice(out, dev),
            Shape::from((t, heads * d)),
        ))
    }
}

/// QSA's choice (Qwen4's sparse attention): token `t` of `scores` `(T, n)` f32 (at position `pos0 + t`) sees the
/// `(p + 1) / block` blocks of positions that end at or before it, the first of its row's scores; it attends to the
/// positions of its `picks` best blocks and of its own incomplete block. Gives each token's positions
/// `(T, picks * block + block - 1)` u32 (`u32::MAX` after them; up to `picks` blocks, every position up to its own), for
/// [`attention_gated_selected`]. The blocks go in order, of those scored equal to the last picked the first, so a run
/// picks and sums as another does.
pub fn qsa_select(scores: &Tensor, pos0: usize, block: usize, picks: usize) -> Result<Tensor> {
    let (t, n) = scores.dims2()?;
    if scores.dtype() != DType::F32 || block == 0 || picks == 0 {
        candle::bail!(
            "qsa_select: scores {:?} of {:?}, block {block}, picks {picks}",
            scores.shape(),
            scores.dtype()
        )
    }
    if t > 0 && (pos0 + t) / block > n {
        candle::bail!(
            "qsa_select: {n} scores a row for {} blocks",
            (pos0 + t) / block
        )
    }
    scores.contiguous()?.apply_op1_no_bwd(&QsaSelect {
        t,
        n,
        pos0,
        block,
        picks,
    })
}

struct QsaSelect {
    t: usize,
    n: usize,
    pos0: usize,
    block: usize,
    picks: usize,
}

impl candle::CustomOp1 for QsaSelect {
    fn name(&self) -> &'static str {
        "qsa-select"
    }

    fn cpu_fwd(&self, s: &CpuStorage, l: &Layout) -> Result<(CpuStorage, Shape)> {
        let scores = cpu(s, l, "qsa_select")?;
        let QsaSelect {
            t,
            n,
            pos0,
            block,
            picks,
        } = *self;
        let n_sel = picks * block + block - 1;
        let mut out = vec![u32::MAX; t * n_sel];
        for ti in 0..t {
            let p = pos0 + ti;
            let visible = (p + 1) / block;
            let o = &mut out[ti * n_sel..(ti + 1) * n_sel];
            if visible <= picks {
                for (i, slot) in o.iter_mut().take(p + 1).enumerate() {
                    *slot = i as u32;
                }
                continue;
            }
            let row = &scores[ti * n..ti * n + visible];
            let mut order: Vec<u32> = (0..visible as u32).collect();
            order.select_nth_unstable_by(picks - 1, |&a, &b| {
                row[b as usize].total_cmp(&row[a as usize]).then(a.cmp(&b))
            });
            order[..picks].sort_unstable();
            for (s, &b) in order[..picks].iter().enumerate() {
                for m in 0..block {
                    o[s * block + m] = b * block as u32 + m as u32;
                }
            }
            for (j, slot) in o[picks * block..]
                .iter_mut()
                .take(p + 1 - visible * block)
                .enumerate()
            {
                *slot = (visible * block + j) as u32;
            }
        }
        Ok((CpuStorage::U32(out), Shape::from((t, n_sel))))
    }

    #[cfg(feature = "metal")]
    fn metal_fwd(
        &self,
        s: &candle::MetalStorage,
        l: &Layout,
    ) -> Result<(candle::MetalStorage, Shape)> {
        use crate::metal::{self, FusedArg, FusedGrid};
        use candle::backend::BackendStorage;
        let QsaSelect {
            t,
            n,
            pos0,
            block,
            picks,
        } = *self;
        let n_sel = picks * block + block - 1;
        let dev = s.device();
        let out = metal::output(dev, t * n_sel, DType::U32, "qsa_select")?;
        // A bit a block, twice.
        let words = n.div_ceil(32).max(1) * 4;
        metal::run(
            dev,
            "qsa_select_f32",
            &[
                metal::f32_input(s, l, "qsa_select")?,
                FusedArg::Out(&out, 0),
                FusedArg::I32(n as i32),
                FusedArg::I32(pos0 as i32),
                FusedArg::I32(block as i32),
                FusedArg::I32(picks as i32),
                FusedArg::I32(n_sel as i32),
            ],
            &[256 * 4, 2 * 4, words, words],
            FusedGrid::Groups([t, 1, 1], 512),
        )?;
        Ok((
            metal::storage(out, dev, t * n_sel, DType::U32),
            Shape::from((t, n_sel)),
        ))
    }

    #[cfg(feature = "cuda")]
    fn cuda_fwd(
        &self,
        s: &candle::CudaStorage,
        l: &Layout,
    ) -> Result<(candle::CudaStorage, Shape)> {
        use candle::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
        use candle::cuda_backend::{kernels, WrapErr};
        let QsaSelect {
            t,
            n,
            pos0,
            block,
            picks,
        } = *self;
        let n_sel = picks * block + block - 1;
        let dev = s.device.clone();
        let scores = gpu::view(s, l, "qsa_select")?;
        // SAFETY: the kernel writes every element of each row.
        let out = unsafe { dev.alloc::<u32>(t * n_sel)? };
        let func = dev.get_or_load_func("qsa_select_f32", &kernels::FUSED)?;
        let (ld, t_i, p_i, b_i, k_i, s_i) = (
            n as i32,
            t as i32,
            pos0 as i32,
            block as i32,
            picks as i32,
            n_sel as i32,
        );
        let mut b = func.builder();
        b.arg(&scores);
        b.arg(&ld);
        b.arg(&t_i);
        b.arg(&p_i);
        b.arg(&b_i);
        b.arg(&k_i);
        b.arg(&s_i);
        b.arg(&out);
        // two bitmaps of the row's blocks
        let smem = 2 * n.div_ceil(32) * 4;
        use candle::cuda_backend::cudarc::driver::sys::CUfunction_attribute;
        func.set_attribute(
            CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
            smem as i32,
        )
        .w()?;
        let cfg = LaunchConfig {
            grid_dim: (t.max(1) as u32, 1, 1),
            block_dim: (1024, 1, 1),
            shared_mem_bytes: smem as u32,
        };
        // SAFETY: ffi; each block reads its row's first (p + 1) / block scores, within the checked n.
        unsafe { b.launch(cfg) }.w()?;
        drop(b);
        Ok((
            candle::CudaStorage::wrap_cuda_slice(out, dev),
            Shape::from((t, n_sel)),
        ))
    }
}

/// QSA's norm and rotation of a row on the CPU: RMS-normalized with `w`, its first `rot` values rotated in NeoX's halves
/// to `pos` with `inv_freq`.
fn qsa_norm_rope_cpu(
    x: &[f32],
    w: &[f32],
    inv_freq: &[f32],
    rot: usize,
    pos: usize,
    eps: f32,
) -> Vec<f32> {
    let dim = x.len();
    let r = 1.0 / ((x.iter().map(|v| v * v).sum::<f32>() / dim as f32) + eps).sqrt();
    let mut y: Vec<f32> = x.iter().zip(w).map(|(v, w)| v * r * w).collect();
    let half = rot / 2;
    for (i, f) in inv_freq.iter().enumerate().take(half) {
        let (s, c) = (pos as f32 * f).sin_cos();
        let (a, b) = (y[i], y[i + half]);
        y[i] = a * c - b * s;
        y[i + half] = a * s + b * c;
    }
    y
}

/// The QSA blocks `rows` `(R, dim)` completes, into `blocks` `(n, dim)` in place: block `b0 + i` is the mean of rows
/// `i * block .. (i + 1) * block`, RMS-normalized with `k_norm` `(dim,)` and its first `2 * inv_freq.len()` values
/// rotated to position `(b0 + i) * block`, for the `complete` blocks the rows hold.
#[allow(clippy::too_many_arguments)]
pub fn qsa_pool(
    rows: &Tensor,
    blocks: &Tensor,
    b0: usize,
    complete: usize,
    block: usize,
    k_norm: &Tensor,
    inv_freq: &Tensor,
    eps: f32,
) -> Result<()> {
    let (r, dim) = rows.dims2()?;
    let (n, bd) = blocks.dims2()?;
    if bd != dim || complete * block > r || b0 + complete > n || !blocks.is_contiguous() {
        candle::bail!(
            "qsa_pool: rows {:?} for {complete} blocks at {b0} of {:?}",
            rows.shape(),
            blocks.shape()
        )
    }
    if complete == 0 {
        return Ok(());
    }
    blocks.inplace_op2(
        &rows.contiguous()?,
        &QsaPool {
            b0,
            complete,
            block,
            dim,
            k_norm: k_norm.contiguous()?,
            inv_freq: inv_freq.contiguous()?,
            eps,
        },
    )
}

struct QsaPool {
    b0: usize,
    complete: usize,
    block: usize,
    dim: usize,
    k_norm: Tensor,
    inv_freq: Tensor,
    eps: f32,
}

impl candle::InplaceOp2 for QsaPool {
    fn name(&self) -> &'static str {
        "qsa-pool"
    }

    fn cpu_fwd(
        &self,
        s1: &mut CpuStorage,
        l1: &Layout,
        s2: &CpuStorage,
        l2: &Layout,
    ) -> Result<()> {
        let rows = cpu(s2, l2, "qsa_pool")?;
        let (w, inv) = (
            self.k_norm.to_vec1::<f32>()?,
            self.inv_freq.to_vec1::<f32>()?,
        );
        let (CpuStorage::F32(blocks), Some((o, _))) = (s1, l1.contiguous_offsets()) else {
            candle::bail!("qsa_pool: the blocks must be contiguous f32")
        };
        let (dim, block) = (self.dim, self.block);
        for i in 0..self.complete {
            let mean: Vec<f32> = (0..dim)
                .map(|d| {
                    (0..block)
                        .map(|m| rows[(i * block + m) * dim + d])
                        .sum::<f32>()
                        / block as f32
                })
                .collect();
            let y = qsa_norm_rope_cpu(
                &mean,
                &w,
                &inv,
                2 * inv.len(),
                (self.b0 + i) * block,
                self.eps,
            );
            let at = o + (self.b0 + i) * dim;
            blocks[at..at + dim].copy_from_slice(&y);
        }
        Ok(())
    }

    #[cfg(feature = "metal")]
    fn metal_fwd(
        &self,
        s1: &mut candle::MetalStorage,
        l1: &Layout,
        s2: &candle::MetalStorage,
        l2: &Layout,
    ) -> Result<()> {
        use crate::metal::{self, FusedArg, FusedGrid};
        use candle::backend::BackendStorage;
        let what = "qsa_pool";
        let dev = s1.device().clone();
        let Some((o1, _)) = l1.contiguous_offsets() else {
            candle::bail!("{what}: the blocks must be contiguous")
        };
        if s1.dtype() != DType::F32 {
            candle::bail!("{what}: the blocks must be f32")
        }
        let (ws, wl) = self.k_norm.storage_and_layout();
        let (fs, fl) = self.inv_freq.storage_and_layout();
        let rot = 2 * self.inv_freq.dim(0)?;
        metal::run(
            &dev,
            "qsa_pool",
            &[
                metal::f32_input(s2, l2, what)?,
                metal::f32_input(metal::held(&ws, what)?, wl, what)?,
                metal::f32_input(metal::held(&fs, what)?, fl, what)?,
                FusedArg::Out(s1.buffer(), o1 * DType::F32.size_in_bytes()),
                FusedArg::I32(self.b0 as i32),
                FusedArg::I32(self.block as i32),
                FusedArg::I32(self.dim as i32),
                FusedArg::I32(rot as i32),
                FusedArg::F32(self.eps),
            ],
            &[self.dim * DType::F32.size_in_bytes()],
            FusedGrid::Simds([self.complete, 1, 1]),
        )
    }

    #[cfg(feature = "cuda")]
    fn cuda_fwd(
        &self,
        s1: &mut candle::CudaStorage,
        l1: &Layout,
        s2: &candle::CudaStorage,
        l2: &Layout,
    ) -> Result<()> {
        use candle::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
        use candle::cuda_backend::{kernels, WrapErr};
        let dev = s1.device.clone();
        let rows = gpu::view(s2, l2, "qsa_pool")?;
        let Some((o1, o2)) = l1.contiguous_offsets() else {
            candle::bail!("qsa_pool: the blocks must be contiguous")
        };
        let mut blocks = s1.as_cuda_slice_mut::<f32>()?.slice_mut(o1..o2);
        let (ws, wl) = self.k_norm.storage_and_layout();
        let (fs, fl) = self.inv_freq.storage_and_layout();
        let (candle::Storage::Cuda(wc), candle::Storage::Cuda(fc)) = (&*ws, &*fs) else {
            candle::bail!("qsa_pool: k_norm and inv_freq must be on the device")
        };
        let (w, inv) = (
            gpu::view(wc, wl, "qsa_pool")?,
            gpu::view(fc, fl, "qsa_pool")?,
        );
        let func = dev.get_or_load_func("qsa_pool", &kernels::FUSED)?;
        let rot = 2 * self.inv_freq.dim(0)?;
        let (b0, bl, dm, rt) = (
            self.b0 as i32,
            self.block as i32,
            self.dim as i32,
            rot as i32,
        );
        let mut b = func.builder();
        b.arg(&rows);
        b.arg(&mut blocks);
        b.arg(&b0);
        b.arg(&bl);
        b.arg(&w);
        b.arg(&inv);
        b.arg(&dm);
        b.arg(&rt);
        b.arg(&self.eps);
        let cfg = LaunchConfig {
            grid_dim: (self.complete as u32, 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: (self.dim * 4) as u32,
        };
        // SAFETY: ffi; the rows and blocks read and written are within the checked shapes.
        unsafe { b.launch(cfg) }.w()?;
        Ok(())
    }
}

/// QSA's queries: `q` `(T, heads * dim)` each head RMS-normalized with `q_norm` `(dim,)` and its first
/// `2 * inv_freq.len()` values rotated to its token's position `pos0 + t`; gives `(T, heads, dim)`.
pub fn qsa_query(
    q: &Tensor,
    heads: usize,
    q_norm: &Tensor,
    inv_freq: &Tensor,
    pos0: usize,
    eps: f32,
) -> Result<Tensor> {
    let (t, width) = q.dims2()?;
    let dim = q_norm.dims1()?;
    if width != heads * dim {
        candle::bail!("qsa_query: q {:?} is not {heads} heads of {dim}", q.shape())
    }
    let out = q.contiguous()?.apply_op1_no_bwd(&QsaQuery {
        heads,
        dim,
        pos0,
        eps,
        q_norm: q_norm.contiguous()?,
        inv_freq: inv_freq.contiguous()?,
    })?;
    out.reshape((t, heads, dim))
}

struct QsaQuery {
    heads: usize,
    dim: usize,
    pos0: usize,
    eps: f32,
    q_norm: Tensor,
    inv_freq: Tensor,
}

impl candle::CustomOp1 for QsaQuery {
    fn name(&self) -> &'static str {
        "qsa-query"
    }

    fn cpu_fwd(&self, s: &CpuStorage, l: &Layout) -> Result<(CpuStorage, Shape)> {
        let q = cpu(s, l, "qsa_query")?;
        let (w, inv) = (
            self.q_norm.to_vec1::<f32>()?,
            self.inv_freq.to_vec1::<f32>()?,
        );
        let mut out = Vec::with_capacity(q.len());
        for (i, row) in q.chunks_exact(self.dim).enumerate() {
            out.extend(qsa_norm_rope_cpu(
                row,
                &w,
                &inv,
                2 * inv.len(),
                self.pos0 + i / self.heads,
                self.eps,
            ));
        }
        let n = out.len();
        Ok((CpuStorage::F32(out), Shape::from(n)))
    }

    #[cfg(feature = "metal")]
    fn metal_fwd(
        &self,
        s: &candle::MetalStorage,
        l: &Layout,
    ) -> Result<(candle::MetalStorage, Shape)> {
        use crate::metal::{self, FusedArg, FusedGrid};
        use candle::backend::BackendStorage;
        let what = "qsa_query";
        let dev = s.device();
        let n = l.shape().elem_count();
        let out = metal::output(dev, n, DType::F32, what)?;
        let (ws, wl) = self.q_norm.storage_and_layout();
        let (fs, fl) = self.inv_freq.storage_and_layout();
        let rot = 2 * self.inv_freq.dim(0)?;
        metal::run(
            dev,
            "qsa_query",
            &[
                metal::f32_input(s, l, what)?,
                metal::f32_input(metal::held(&ws, what)?, wl, what)?,
                metal::f32_input(metal::held(&fs, what)?, fl, what)?,
                FusedArg::Out(&out, 0),
                FusedArg::I32(self.heads as i32),
                FusedArg::I32(self.dim as i32),
                FusedArg::I32(rot as i32),
                FusedArg::I32(self.pos0 as i32),
                FusedArg::F32(self.eps),
            ],
            &[self.dim * DType::F32.size_in_bytes()],
            FusedGrid::Simds([n / self.dim, 1, 1]),
        )?;
        Ok((metal::storage(out, dev, n, DType::F32), Shape::from(n)))
    }

    #[cfg(feature = "cuda")]
    fn cuda_fwd(
        &self,
        s: &candle::CudaStorage,
        l: &Layout,
    ) -> Result<(candle::CudaStorage, Shape)> {
        use candle::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
        use candle::cuda_backend::{kernels, WrapErr};
        let dev = s.device.clone();
        let q = gpu::view(s, l, "qsa_query")?;
        let n = q.len();
        // SAFETY: the kernel writes every element.
        let out = unsafe { dev.alloc::<f32>(n)? };
        let (ws, wl) = self.q_norm.storage_and_layout();
        let (fs, fl) = self.inv_freq.storage_and_layout();
        let (candle::Storage::Cuda(wc), candle::Storage::Cuda(fc)) = (&*ws, &*fs) else {
            candle::bail!("qsa_query: q_norm and inv_freq must be on the device")
        };
        let (w, inv) = (
            gpu::view(wc, wl, "qsa_query")?,
            gpu::view(fc, fl, "qsa_query")?,
        );
        let func = dev.get_or_load_func("qsa_query", &kernels::FUSED)?;
        let rot = 2 * self.inv_freq.dim(0)?;
        let (h, dm, rt, p) = (
            self.heads as i32,
            self.dim as i32,
            rot as i32,
            self.pos0 as i32,
        );
        let mut b = func.builder();
        b.arg(&q);
        b.arg(&out);
        b.arg(&h);
        b.arg(&w);
        b.arg(&inv);
        b.arg(&dm);
        b.arg(&rt);
        b.arg(&p);
        b.arg(&self.eps);
        let cfg = LaunchConfig {
            grid_dim: ((n / self.dim) as u32, 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: ffi; a block a row of dim.
        unsafe { b.launch(cfg) }.w()?;
        drop(b);
        Ok((
            candle::CudaStorage::wrap_cuda_slice(out, dev),
            Shape::from(n),
        ))
    }
}

/// QSA's block scores for a few tokens: `q` `(T, heads, dim)` against the first `seen` rows of `blocks` `(n, dim)`,
/// `scale * sum over heads of relu(q . block)`; gives `(T, seen)`.
pub fn qsa_scores(q: &Tensor, blocks: &Tensor, seen: usize, scale: f32) -> Result<Tensor> {
    let (_, heads, dim) = q.dims3()?;
    let (n, bd) = blocks.dims2()?;
    if bd != dim || seen > n {
        candle::bail!(
            "qsa_scores: q {:?} against {seen} of {:?}",
            q.shape(),
            blocks.shape()
        )
    }
    q.contiguous()?.apply_op2_no_bwd(
        &blocks.contiguous()?,
        &QsaScores {
            heads,
            dim,
            seen,
            scale,
        },
    )
}

struct QsaScores {
    heads: usize,
    dim: usize,
    seen: usize,
    scale: f32,
}

impl candle::CustomOp2 for QsaScores {
    fn name(&self) -> &'static str {
        "qsa-scores"
    }

    fn cpu_fwd(
        &self,
        s1: &CpuStorage,
        l1: &Layout,
        s2: &CpuStorage,
        l2: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        let (q, blocks) = (cpu(s1, l1, "qsa_scores")?, cpu(s2, l2, "qsa_scores")?);
        let (heads, dim, seen) = (self.heads, self.dim, self.seen);
        let t = q.len() / (heads * dim);
        let mut out = vec![0f32; t * seen];
        for ti in 0..t {
            for j in 0..seen {
                let k = &blocks[j * dim..(j + 1) * dim];
                let total: f32 = (0..heads)
                    .map(|h| {
                        dot(&q[(ti * heads + h) * dim..(ti * heads + h + 1) * dim], k).max(0.0)
                    })
                    .sum();
                out[ti * seen + j] = total * self.scale;
            }
        }
        Ok((CpuStorage::F32(out), Shape::from((t, seen))))
    }

    #[cfg(feature = "metal")]
    fn metal_fwd(
        &self,
        s1: &candle::MetalStorage,
        l1: &Layout,
        s2: &candle::MetalStorage,
        l2: &Layout,
    ) -> Result<(candle::MetalStorage, Shape)> {
        use crate::metal::{self, FusedArg, FusedGrid};
        use candle::backend::BackendStorage;
        let (heads, dim, seen) = (self.heads, self.dim, self.seen);
        if !dim.is_multiple_of(4) {
            candle::bail!("qsa_scores: keys of {dim}, not a multiple of 4")
        }
        let dev = s1.device();
        let t = l1.shape().elem_count() / (heads * dim);
        let out = metal::output(dev, t * seen, DType::F32, "qsa_scores")?;
        metal::run(
            dev,
            "qsa_scores",
            &[
                metal::f32_input(s1, l1, "qsa_scores")?,
                metal::f32_input(s2, l2, "qsa_scores")?,
                FusedArg::Out(&out, 0),
                FusedArg::I32(heads as i32),
                FusedArg::I32(dim as i32),
                FusedArg::I32(seen as i32),
                FusedArg::F32(self.scale),
            ],
            &[],
            FusedGrid::Threads([seen, t, 1]),
        )?;
        Ok((
            metal::storage(out, dev, t * seen, DType::F32),
            Shape::from((t, seen)),
        ))
    }

    #[cfg(feature = "cuda")]
    fn cuda_fwd(
        &self,
        s1: &candle::CudaStorage,
        l1: &Layout,
        s2: &candle::CudaStorage,
        l2: &Layout,
    ) -> Result<(candle::CudaStorage, Shape)> {
        use candle::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
        use candle::cuda_backend::{kernels, WrapErr};
        let dev = s1.device.clone();
        let (q, blocks) = (
            gpu::view(s1, l1, "qsa_scores")?,
            gpu::view(s2, l2, "qsa_scores")?,
        );
        let (heads, dim, seen) = (self.heads, self.dim, self.seen);
        let t = q.len() / (heads * dim);
        // SAFETY: the kernel writes every element.
        let out = unsafe { dev.alloc::<f32>(t * seen)? };
        let func = dev.get_or_load_func("qsa_scores", &kernels::FUSED)?;
        let (h, dm, sn) = (heads as i32, dim as i32, seen as i32);
        let mut b = func.builder();
        b.arg(&q);
        b.arg(&blocks);
        b.arg(&out);
        b.arg(&h);
        b.arg(&dm);
        b.arg(&sn);
        b.arg(&self.scale);
        // 64 blocks a CUDA block, a warp a block key at a time.
        if !dim.is_multiple_of(128) {
            candle::bail!("qsa_scores: keys of {dim}, not a multiple of 128")
        }
        let cfg = LaunchConfig {
            grid_dim: (seen.div_ceil(64).max(1) as u32, t as u32, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: (heads * dim * 4) as u32,
        };
        // SAFETY: ffi; a thread a block, within seen.
        unsafe { b.launch(cfg) }.w()?;
        drop(b);
        Ok((
            candle::CudaStorage::wrap_cuda_slice(out, dev),
            Shape::from((t, seen)),
        ))
    }
}

/// The `k` largest of each row of `x` `(R, n)` (f32, `k <= n`), in no order (of values equal to the `k`th, any), and
/// the values at `extra`'s indices (`-inf` past the row): `(R, 2 * (k + m))` u32 with `m = extra.len()`, a row the `k +
/// m` indices, then their values' bits. A sampler's candidates read in one small copy where the row is a vocabulary.
pub fn top_k(x: &Tensor, k: usize, extra: &[u32]) -> Result<Tensor> {
    let (r, n) = x.dims2()?;
    if x.dtype() != DType::F32 || k == 0 || k > n {
        candle::bail!("top_k: x {:?} of {:?}, k {k}", x.shape(), x.dtype())
    }
    x.contiguous()?.apply_op1_no_bwd(&TopK {
        r,
        n,
        k,
        extra: extra.to_vec(),
    })
}

struct TopK {
    r: usize,
    n: usize,
    k: usize,
    extra: Vec<u32>,
}

impl candle::CustomOp1 for TopK {
    fn name(&self) -> &'static str {
        "top-k"
    }

    fn cpu_fwd(&self, s: &CpuStorage, l: &Layout) -> Result<(CpuStorage, Shape)> {
        let x = cpu(s, l, "top_k")?;
        let (n, k, m) = (self.n, self.k, self.extra.len());
        let width = 2 * (k + m);
        let mut out = vec![0u32; self.r * width];
        for (ri, o) in out.chunks_mut(width).enumerate() {
            let row = &x[ri * n..(ri + 1) * n];
            let mut order: Vec<u32> = (0..n as u32).collect();
            order.select_nth_unstable_by(k - 1, |&a, &b| {
                row[b as usize].total_cmp(&row[a as usize])
            });
            let picked = order[..k].iter().chain(&self.extra);
            for (j, &i) in picked.enumerate() {
                o[j] = i;
                o[k + m + j] = row
                    .get(i as usize)
                    .copied()
                    .unwrap_or(f32::NEG_INFINITY)
                    .to_bits();
            }
        }
        Ok((CpuStorage::U32(out), Shape::from((self.r, width))))
    }

    #[cfg(feature = "metal")]
    fn metal_fwd(
        &self,
        s: &candle::MetalStorage,
        l: &Layout,
    ) -> Result<(candle::MetalStorage, Shape)> {
        use crate::metal::{self, FusedArg, FusedGrid};
        use candle::backend::BackendStorage;
        let (r, n, k, m) = (self.r, self.n, self.k, self.extra.len());
        let width = 2 * (k + m);
        let dev = s.device();
        let x = metal::f32_input(s, l, "top_k")?;
        // First each chunk's k largest, then the k of those.
        let chunk = (4 * k).max(4096);
        let chunks = n.div_ceil(chunk);
        let mc = chunks * k;
        let ci = metal::output(dev, r * mc, DType::U32, "top_k")?;
        let cv = metal::output(dev, r * mc, DType::U32, "top_k")?;
        let out = metal::output(dev, r * width, DType::U32, "top_k")?;
        // a word for an empty list, never read
        let extra = if m == 0 { &[0u32][..] } else { &self.extra };
        let extra = dev.new_buffer_with_data(extra)?;
        // The counts of a byte's values, and the one picked with how many are above it.
        let select = [256 * 4, 2 * 4];
        metal::run(
            dev,
            "top_k_chunks_f32",
            &[
                x,
                FusedArg::Out(&ci, 0),
                FusedArg::Out(&cv, 0),
                FusedArg::I32(n as i32),
                FusedArg::I32(k as i32),
                FusedArg::I32(chunk as i32),
                FusedArg::I32(chunks as i32),
            ],
            &select,
            FusedGrid::Groups([chunks, r, 1], 512),
        )?;
        metal::run(
            dev,
            "top_k_f32",
            &[
                x,
                FusedArg::In(&ci, 0),
                FusedArg::In(&cv, 0),
                FusedArg::In(&extra, 0),
                FusedArg::Out(&out, 0),
                FusedArg::I32(n as i32),
                FusedArg::I32(k as i32),
                FusedArg::I32(mc as i32),
                FusedArg::I32(m as i32),
            ],
            &select,
            FusedGrid::Groups([r, 1, 1], 512),
        )?;
        Ok((
            metal::storage(out, dev, r * width, DType::U32),
            Shape::from((r, width)),
        ))
    }

    #[cfg(feature = "cuda")]
    fn cuda_fwd(
        &self,
        s: &candle::CudaStorage,
        l: &Layout,
    ) -> Result<(candle::CudaStorage, Shape)> {
        use candle::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
        use candle::cuda_backend::{kernels, WrapErr};
        let (r, n, k, m) = (self.r, self.n, self.k, self.extra.len());
        let width = 2 * (k + m);
        let dev = s.device.clone();
        let x = gpu::view(s, l, "top_k")?;
        // First each chunk's k largest (a chunk stays in its SM's L1 over the passes), then the k of those.
        let chunk = (4 * k).max(4096);
        let chunks = n.div_ceil(chunk);
        let m_c = chunks * k;
        // SAFETY: the first kernel writes every candidate slot, the second every element of each row.
        let (ci, cv) = unsafe { (dev.alloc::<u32>(r * m_c)?, dev.alloc::<u32>(r * m_c)?) };
        let out = unsafe { dev.alloc::<u32>(r * width)? };
        // a word for an empty list, never read
        let extra = if m == 0 {
            dev.clone_htod(&[0u32][..])?
        } else {
            dev.clone_htod(&self.extra[..])?
        };
        let (n_i, k_i, chunk_i, m_c_i, m_i) =
            (n as i32, k as i32, chunk as i32, m_c as i32, m as i32);
        let func = dev.get_or_load_func("top_k_chunks_f32", &kernels::FUSED)?;
        let mut b = func.builder();
        b.arg(&x);
        b.arg(&n_i);
        b.arg(&k_i);
        b.arg(&chunk_i);
        b.arg(&ci);
        b.arg(&cv);
        let cfg = LaunchConfig {
            grid_dim: (chunks as u32, r.max(1) as u32, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: ffi; each block reads its chunk of its row and writes its k candidate slots.
        unsafe { b.launch(cfg) }.w()?;
        drop(b);
        let func = dev.get_or_load_func("top_k_f32", &kernels::FUSED)?;
        let mut b = func.builder();
        b.arg(&x);
        b.arg(&n_i);
        b.arg(&ci);
        b.arg(&cv);
        b.arg(&m_c_i);
        b.arg(&k_i);
        b.arg(&extra);
        b.arg(&m_i);
        b.arg(&out);
        let cfg = LaunchConfig {
            grid_dim: (r.max(1) as u32, 1, 1),
            block_dim: (1024, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: ffi; each block reads its row's candidates and the m extra indices' values, and writes its row of
        // `width`.
        unsafe { b.launch(cfg) }.w()?;
        drop(b);
        Ok((
            candle::CudaStorage::wrap_cuda_slice(out, dev),
            Shape::from((r, width)),
        ))
    }
}

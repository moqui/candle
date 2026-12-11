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
        let row = |i: usize, ch: usize| {
            if i < hist {
                state[i * c + ch]
            } else {
                x[(i - hist) * c + ch]
            }
        };
        let mut out = vec![0f32; t * c + hist * c];
        for ti in 0..t {
            for ch in 0..c {
                let mut acc = 0f32;
                for kk in 0..k {
                    acc += w[ch * k + kk] * row(ti + hist - (k - 1 - kk) * dilation, ch);
                }
                out[ti * c + ch] = if act { silu(acc) } else { acc };
            }
        }
        for i in 0..hist {
            for ch in 0..c {
                out[t * c + i * c + ch] = row(t + i, ch);
            }
        }
        let n = out.len();
        Ok((CpuStorage::F32(out), Shape::from(n)))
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
        let mut order: Vec<usize> = Vec::with_capacity(e);
        for r in 0..rows {
            let l = &logits[r * e..(r + 1) * e];
            order.clear();
            order.extend(0..e);
            order.sort_by(|&a, &b| l[b].total_cmp(&l[a]).then(a.cmp(&b)));
            let m = l[order[0]];
            let sum: f32 = order[..k].iter().map(|&i| (l[i] - m).exp()).sum();
            for (s, &i) in order[..k].iter().enumerate() {
                out[r * k + s] = i as f32;
                out[rows * k + r * k + s] = (l[i] - m).exp() / sum;
            }
        }
        Ok((CpuStorage::F32(out), Shape::from(2 * rows * k)))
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
        for (ti, o) in out.chunks_exact_mut(n).enumerate() {
            let g = sigmoid(
                x[ti * n..(ti + 1) * n]
                    .iter()
                    .zip(&v)
                    .map(|(a, b)| a * b)
                    .sum(),
            );
            for (o, y) in o.iter_mut().zip(&y[ti * n..(ti + 1) * n]) {
                *o += y * g;
            }
        }
        Ok((CpuStorage::F32(out), l1.shape().clone()))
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

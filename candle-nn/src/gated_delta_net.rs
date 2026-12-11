//! The gated delta rule of Gated DeltaNet linear attention (Qwen3-Next, Qwen3.5, Qwen4) over a run of tokens in one
//! operation, after the projections and the causal convolution: per value head, the state `S` (key dim by value dim)
//! decays, takes in each token's key and value by the delta rule, and is read by its query; the head's output is then
//! RMS-normalized and gated.
//!
//! For each token, in order, with `h` a value head reading key head `h % k_heads`:
//!
//! ```text
//! q, k   = the token's query and key, L2-normalized (x / sqrt(sum(x^2) + eps))
//! beta   = sigmoid(b),  decay = exp(softplus(alpha + dt_bias) * a)
//! S      = S * decay;  delta = beta * (v - S^T k);  S = S + k delta^T
//! o      = S^T q * scale
//! out    = rms_norm(o, eps) * norm * gate(z)      (gate: sigmoid, or SiLU)
//! ```
//!
//! On CUDA one launch covers every head and token (one block per head, each thread a column of the state in its
//! registers); the CPU runs the same loops.

use candle::{CpuStorage, DType, Layout, Result, Shape, Tensor};

/// The sizes and constants of a layer.
#[derive(Debug, Clone, Copy)]
pub struct GatedDeltaNetConfig {
    pub k_heads: usize,
    pub v_heads: usize,
    /// The width of a head, for keys and values alike (64 or 128 on CUDA).
    pub head_dim: usize,
    /// The L2 norms' and the output RMS norm's epsilon.
    pub eps: f32,
    /// The output's scale, `1 / sqrt(head_dim)` in the models above.
    pub scale: f32,
    /// SiLU for the output gate (Qwen3-Next, Qwen3.5), else sigmoid (Qwen4).
    pub gate_silu: bool,
}

/// The rule over `qkv` `(T, 2 * k_heads * head_dim + v_heads * head_dim)` (queries, keys, values), `ba` `(T, 2 *
/// v_heads)` (the beta logits, then alpha), the output gate `z` `(T, v_heads * head_dim)`, `dt_bias` and `a`
/// `(v_heads,)`, the output norm's weight `(head_dim,)` and the state `(v_heads, head_dim, head_dim)`; all f32.
/// Returns the output `(T, v_heads * head_dim)` and the state after the last token.
#[allow(clippy::too_many_arguments)]
pub fn gated_delta_net(
    qkv: &Tensor,
    ba: &Tensor,
    z: &Tensor,
    dt_bias: &Tensor,
    a: &Tensor,
    norm: &Tensor,
    state: &Tensor,
    cfg: GatedDeltaNetConfig,
) -> Result<(Tensor, Tensor)> {
    let (t, width) = qkv.dims2()?;
    let (hk, hv, d) = (cfg.k_heads, cfg.v_heads, cfg.head_dim);
    if width != (2 * hk + hv) * d || ba.dims2()? != (t, 2 * hv) || z.dims2()? != (t, hv * d) {
        candle::bail!(
            "gated_delta_net: qkv {:?}, ba {:?} and z {:?} do not fit {hk} key and {hv} value heads of {d}",
            qkv.shape(),
            ba.shape(),
            z.shape()
        )
    }
    if hk == 0 || hv % hk != 0 {
        candle::bail!("gated_delta_net: {hv} value heads do not share {hk} key heads")
    }
    if dt_bias.dims1()? != hv
        || a.dims1()? != hv
        || norm.dims1()? != d
        || state.dims3()? != (hv, d, d)
    {
        candle::bail!("gated_delta_net: dt_bias, a, norm or state has the wrong shape")
    }
    let op = GatedDeltaNet {
        cfg,
        t,
        z: z.contiguous()?,
        dt_bias: dt_bias.contiguous()?,
        a: a.contiguous()?,
        norm: norm.contiguous()?,
    };
    let both = qkv
        .contiguous()?
        .apply_op3_no_bwd(&ba.contiguous()?, &state.contiguous()?, &op)?;
    let out = both.narrow(0, 0, t * hv * d)?.reshape((t, hv * d))?;
    let state = both
        .narrow(0, t * hv * d, hv * d * d)?
        .reshape((hv, d, d))?;
    Ok((out, state))
}

struct GatedDeltaNet {
    cfg: GatedDeltaNetConfig,
    t: usize,
    z: Tensor,
    dt_bias: Tensor,
    a: Tensor,
    norm: Tensor,
}

fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        x.exp().ln_1p()
    }
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn cpu_f32(t: &Tensor) -> Result<Vec<f32>> {
    t.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()
}

impl candle::CustomOp3 for GatedDeltaNet {
    fn name(&self) -> &'static str {
        "gated-delta-net"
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
        let slice = |s: &CpuStorage, l: &Layout| -> Result<Vec<f32>> {
            let (Some((o1, o2)), CpuStorage::F32(v)) = (l.contiguous_offsets(), s) else {
                candle::bail!("gated_delta_net: inputs must be contiguous f32")
            };
            Ok(v[o1..o2].to_vec())
        };
        let (qkv, ba, state) = (slice(s1, l1)?, slice(s2, l2)?, slice(s3, l3)?);
        let (z, dt_bias, a, norm) = (
            cpu_f32(&self.z)?,
            cpu_f32(&self.dt_bias)?,
            cpu_f32(&self.a)?,
            cpu_f32(&self.norm)?,
        );
        let GatedDeltaNetConfig {
            k_heads: hk,
            v_heads: hv,
            head_dim: d,
            eps,
            scale,
            gate_silu,
        } = self.cfg;
        let t = self.t;
        let width = (2 * hk + hv) * d;
        let mut out = vec![0f32; t * hv * d + hv * d * d];
        let (o_all, s_all) = out.split_at_mut(t * hv * d);
        s_all.copy_from_slice(&state);
        let l2 = |x: &[f32]| -> Vec<f32> {
            let n = (x.iter().map(|v| v * v).sum::<f32>() + eps).sqrt();
            x.iter().map(|v| v / n).collect()
        };
        let mut o = vec![0f32; d];
        for h in 0..hv {
            let kh = h % hk;
            let s = &mut s_all[h * d * d..(h + 1) * d * d];
            for ti in 0..t {
                let row = &qkv[ti * width..(ti + 1) * width];
                let q = l2(&row[kh * d..(kh + 1) * d]);
                let k = l2(&row[hk * d + kh * d..hk * d + (kh + 1) * d]);
                let v = &row[2 * hk * d + h * d..2 * hk * d + (h + 1) * d];
                let beta = sigmoid(ba[ti * 2 * hv + h]);
                let decay = (softplus(ba[ti * 2 * hv + hv + h] + dt_bias[h]) * a[h]).exp();
                for e in s.iter_mut() {
                    *e *= decay;
                }
                for j in 0..d {
                    let ks: f32 = (0..d).map(|i| s[i * d + j] * k[i]).sum();
                    let delta = (v[j] - ks) * beta;
                    for i in 0..d {
                        s[i * d + j] += k[i] * delta;
                    }
                    o[j] = (0..d).map(|i| s[i * d + j] * q[i]).sum::<f32>() * scale;
                }
                let rms = (o.iter().map(|v| v * v).sum::<f32>() / d as f32 + eps).sqrt();
                for j in 0..d {
                    let zz = z[ti * hv * d + h * d + j];
                    let gate = if gate_silu {
                        zz * sigmoid(zz)
                    } else {
                        sigmoid(zz)
                    };
                    o_all[(ti * hv + h) * d + j] = o[j] / rms * norm[j] * gate;
                }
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
        use candle::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
        use candle::cuda_backend::{kernels, WrapErr};
        use candle::Storage;

        let GatedDeltaNetConfig {
            k_heads: hk,
            v_heads: hv,
            head_dim: d,
            eps,
            scale,
            gate_silu,
        } = self.cfg;
        let kernel = match d {
            64 => "gated_delta_net_f32_d64",
            128 => "gated_delta_net_f32_d128",
            _ => candle::bail!("gated_delta_net: no CUDA kernel for heads of {d}"),
        };
        let dev = s1.device.clone();
        fn view<'a>(
            s: &'a candle::CudaStorage,
            l: &Layout,
        ) -> Result<candle::cuda_backend::cudarc::driver::CudaView<'a, f32>> {
            let Some((o1, o2)) = l.contiguous_offsets() else {
                candle::bail!("gated_delta_net: inputs must be contiguous")
            };
            Ok(s.as_cuda_slice::<f32>()?.slice(o1..o2))
        }
        let (qkv, ba, state) = (view(s1, l1)?, view(s2, l2)?, view(s3, l3)?);
        // The held tensors' storages are read under their locks for the launch.
        let (z_s, z_l) = self.z.storage_and_layout();
        let (b_s, b_l) = self.dt_bias.storage_and_layout();
        let (a_s, a_l) = self.a.storage_and_layout();
        let (n_s, n_l) = self.norm.storage_and_layout();
        let (Storage::Cuda(z_c), Storage::Cuda(b_c), Storage::Cuda(a_c), Storage::Cuda(n_c)) =
            (&*z_s, &*b_s, &*a_s, &*n_s)
        else {
            candle::bail!("gated_delta_net: z, dt_bias, a and norm must be on the device")
        };
        let (z, dt_bias, a, norm) = (
            view(z_c, z_l)?,
            view(b_c, b_l)?,
            view(a_c, a_l)?,
            view(n_c, n_l)?,
        );

        let t = self.t;
        let n = t * hv * d + hv * d * d;
        // SAFETY: every element is written by the kernel: each (token, head, dim) output and each head's state.
        let dst = unsafe { dev.alloc::<f32>(n)? };
        let out = dst.slice(0..t * hv * d);
        let state_out = dst.slice(t * hv * d..n);
        let func = dev.get_or_load_func(kernel, &kernels::GATED_DELTA)?;
        let cfg = LaunchConfig {
            grid_dim: (hv as u32, 1, 1),
            block_dim: (d as u32, 1, 1),
            shared_mem_bytes: 0,
        };
        let (qkv_stride, ba_stride, z_stride) =
            (((2 * hk + hv) * d) as i32, (2 * hv) as i32, (hv * d) as i32);
        let mut builder = func.builder();
        builder.arg(&qkv);
        builder.arg(&qkv_stride);
        builder.arg(&ba);
        builder.arg(&ba_stride);
        builder.arg(&z);
        builder.arg(&z_stride);
        builder.arg(&dt_bias);
        builder.arg(&a);
        builder.arg(&norm);
        builder.arg(&state);
        builder.arg(&out);
        builder.arg(&state_out);
        let (t_i, hk_i, hv_i, silu_i) = (t as i32, hk as i32, hv as i32, gate_silu as i32);
        builder.arg(&t_i);
        builder.arg(&hk_i);
        builder.arg(&hv_i);
        builder.arg(&eps);
        builder.arg(&scale);
        builder.arg(&silu_i);
        // SAFETY: ffi; the pointers and sizes above are checked against the shapes in `gated_delta_net`.
        unsafe { builder.launch(cfg) }.w()?;
        drop(builder);
        Ok((
            candle::CudaStorage::wrap_cuda_slice(dst, dev),
            Shape::from(n),
        ))
    }
}

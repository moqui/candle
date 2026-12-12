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
//! registers); the CPU runs blocks of a head's value columns in parallel, a row of the state at a time.

use candle::{CpuStorage, DType, Layout, Result, Shape, Tensor};

/// Threads a value column in the CUDA rule: `G` in `gated_delta.cu`'s `GDN_KERNELS`, which must match.
#[cfg(feature = "cuda")]
const GDN_THREADS_A_COLUMN: u32 = 8;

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
    let op = checked(qkv, ba, z, dt_bias, a, norm, state, cfg)?;
    let (t, hv, d) = (op.t, cfg.v_heads, cfg.head_dim);
    let both = qkv
        .contiguous()?
        .apply_op3_no_bwd(&ba.contiguous()?, &state.contiguous()?, &op)?;
    let out = both.narrow(0, 0, t * hv * d)?.reshape((t, hv * d))?;
    let state = both
        .narrow(0, t * hv * d, hv * d * d)?
        .reshape((hv, d, d))?;
    // The state outlives the output, and a view would keep the output's memory too (a prompt's is the larger part):
    // then it gets a buffer of its own.
    let state = if t * hv * d > hv * d * d {
        state.force_contiguous()?
    } else {
        state
    };
    Ok((out, state))
}

/// [`gated_delta_net`] on the CPU with `state` (contiguous) updated in place: returns the output. For a decode step,
/// whose state (2 MB at Qwen4's size) would otherwise be a new buffer, faulted in and written whole, each call. A clone
/// of `state` shares its storage and sees the update.
#[allow(clippy::too_many_arguments)]
pub fn gated_delta_net_in_place(
    qkv: &Tensor,
    ba: &Tensor,
    z: &Tensor,
    dt_bias: &Tensor,
    a: &Tensor,
    norm: &Tensor,
    state: &Tensor,
    cfg: GatedDeltaNetConfig,
) -> Result<Tensor> {
    let op = GatedDeltaStep {
        rule: checked(qkv, ba, z, dt_bias, a, norm, state, cfg)?,
        out: std::sync::Mutex::new(Vec::new()),
    };
    if !state.device().is_cpu() || !state.is_contiguous() {
        candle::bail!("gated_delta_net_in_place: the state must be contiguous on the CPU")
    }
    state.inplace_op3(&qkv.contiguous()?, &ba.contiguous()?, &op)?;
    let out = std::mem::take(
        &mut *op
            .out
            .lock()
            .map_err(|_| candle::Error::Msg("poisoned".into()))?,
    );
    Tensor::from_vec(out, (op.rule.t, cfg.v_heads * cfg.head_dim), state.device())
}

/// The shapes checked and the op made.
#[allow(clippy::too_many_arguments)]
fn checked(
    qkv: &Tensor,
    ba: &Tensor,
    z: &Tensor,
    dt_bias: &Tensor,
    a: &Tensor,
    norm: &Tensor,
    state: &Tensor,
    cfg: GatedDeltaNetConfig,
) -> Result<GatedDeltaNet> {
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
    Ok(GatedDeltaNet {
        cfg,
        t,
        z: z.contiguous()?,
        dt_bias: dt_bias.contiguous()?,
        a: a.contiguous()?,
        norm: norm.contiguous()?,
    })
}

/// The in-place op: the rule, and the output it leaves for the caller.
struct GatedDeltaStep {
    rule: GatedDeltaNet,
    out: std::sync::Mutex<Vec<f32>>,
}

impl candle::InplaceOp3 for GatedDeltaStep {
    fn name(&self) -> &'static str {
        "gated-delta-net-in-place"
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
        let (Some((o1, o2)), CpuStorage::F32(state)) = (l1.contiguous_offsets(), s1) else {
            candle::bail!("gated_delta_net_in_place: the state must be contiguous f32")
        };
        let cfg = self.rule.cfg;
        let mut out = vec![0f32; self.rule.t * cfg.v_heads * cfg.head_dim];
        self.rule.cpu_rule(
            slice(s2, l2)?,
            slice(s3, l3)?,
            None,
            &mut state[o1..o2],
            &mut out,
        )?;
        *self
            .out
            .lock()
            .map_err(|_| candle::Error::Msg("poisoned".into()))? = out;
        Ok(())
    }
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

/// The value columns of a head that a CPU task takes, where the head's width allows (else the widest that divides it).
const COLS: usize = 32;

/// A contiguous f32 input, borrowed.
fn slice<'a>(s: &'a CpuStorage, l: &Layout) -> Result<&'a [f32]> {
    let (Some((o1, o2)), CpuStorage::F32(v)) = (l.contiguous_offsets(), s) else {
        candle::bail!("gated_delta_net: inputs must be contiguous f32")
    };
    Ok(&v[o1..o2])
}

/// What a CPU task reads: the normalized queries and keys `(T, 2 * k_heads * head_dim)`, the values in `qkv`, and beta
/// and the decay `(T, v_heads)`.
struct Run<'a> {
    qk: &'a [f32],
    qkv: &'a [f32],
    beta: &'a [f32],
    decay: &'a [f32],
    hk: usize,
    hv: usize,
    d: usize,
    width: usize,
    scale: f32,
}

impl Run<'_> {
    /// Value head `h`'s columns `j0..j0 + C` over the tokens: `s` is that block of the state, a row per key dim;
    /// `o` gets each token's output columns (before the norm). With AVX2 where the CPU has it.
    fn block_dispatch<const C: usize>(
        &self,
        h: usize,
        j0: usize,
        s: &mut [[f32; C]],
        o: &mut [[f32; C]],
    ) {
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            // SAFETY: the CPU has the features the function is compiled for.
            unsafe { self.block_avx2(h, j0, s, o) };
            return;
        }
        self.block(h, j0, s, o)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn block_avx2<const C: usize>(
        &self,
        h: usize,
        j0: usize,
        s: &mut [[f32; C]],
        o: &mut [[f32; C]],
    ) {
        self.block(h, j0, s, o)
    }

    // S^T k and S^T q accumulate the rows of S scaled by k and q, so each step is a run over the block's columns.
    #[inline(always)]
    fn block<const C: usize>(&self, h: usize, j0: usize, s: &mut [[f32; C]], o: &mut [[f32; C]]) {
        let (hk, hv, d) = (self.hk, self.hv, self.d);
        let kh = h % hk;
        for (ti, o) in o.iter_mut().enumerate() {
            let base = ti * 2 * hk * d;
            let q = &self.qk[base + kh * d..base + (kh + 1) * d];
            let k = &self.qk[base + hk * d + kh * d..base + hk * d + (kh + 1) * d];
            let v0 = ti * self.width + 2 * hk * d + h * d + j0;
            let v = &self.qkv[v0..v0 + C];
            let (beta, decay) = (self.beta[ti * hv + h], self.decay[ti * hv + h]);
            let mut ks = [0f32; C];
            for (si, &ki) in s.iter_mut().zip(k) {
                for j in 0..C {
                    si[j] *= decay;
                    ks[j] += si[j] * ki;
                }
            }
            let mut delta = [0f32; C];
            for j in 0..C {
                delta[j] = (v[j] - ks[j]) * beta;
            }
            let mut acc = [0f32; C];
            for (si, (&ki, &qi)) in s.iter_mut().zip(k.iter().zip(q)) {
                for j in 0..C {
                    si[j] += ki * delta[j];
                    acc[j] += si[j] * qi;
                }
            }
            for j in 0..C {
                o[j] = acc[j] * self.scale;
            }
        }
    }
}

/// The rule over the tokens in tasks of `C` value columns of a head, into the state `s_all` `(v_heads, d, d)` and
/// the outputs `o_all` `(T, v_heads, d)` before the norm; `state` is the state before.
fn rule<const C: usize>(
    (run, state, t, s_all, o_all): (&Run, &[f32], usize, &mut [f32], &mut [f32]),
) {
    use rayon::prelude::*;
    let (hv, d) = (run.hv, run.d);
    let blocks = d / C;
    // Each task's block of the state after the tokens, and its outputs.
    type Block<const C: usize> = Vec<[f32; C]>;
    let task = |task: usize| {
        let (h, j0) = (task / blocks, (task % blocks) * C);
        let mut s: Block<C> = (0..d)
            .map(|i| {
                let at = h * d * d + i * d + j0;
                state[at..at + C].try_into().expect("C values")
            })
            .collect();
        let mut o = vec![[0f32; C]; t];
        run.block_dispatch(h, j0, &mut s, &mut o);
        (s, o)
    };
    // A decode step's one token is too little work to share out: the pool's wake-up would cost more.
    let parts: Vec<(Block<C>, Block<C>)> = if t > 1 {
        (0..hv * blocks).into_par_iter().map(task).collect()
    } else {
        (0..hv * blocks).map(task).collect()
    };
    for (task, (s, o)) in parts.iter().enumerate() {
        let (h, j0) = (task / blocks, (task % blocks) * C);
        for (i, src) in s.iter().enumerate() {
            let at = h * d * d + i * d + j0;
            s_all[at..at + C].copy_from_slice(src);
        }
        for (ti, src) in o.iter().enumerate() {
            let at = (ti * hv + h) * d + j0;
            o_all[at..at + C].copy_from_slice(src);
        }
    }
}

/// One token's rule, a head a task, each head's state (`C` = head_dim) updated in place in `s_all`.
fn heads_in_place<const C: usize>(run: &Run, s_all: &mut [f32], o_all: &mut [f32]) {
    // The heads on the pool: a head's state (64 KB at 128) is little arithmetic, but reading and writing it from memory
    // is the cost, which one thread alone does at a fraction of the memory's speed.
    use rayon::prelude::*;
    let (s_heads, _) = s_all.as_chunks_mut::<C>();
    let (o_heads, _) = o_all.as_chunks_mut::<C>();
    s_heads
        .as_chunks_mut::<C>()
        .0
        .par_iter_mut()
        .zip(o_heads.par_iter_mut())
        .enumerate()
        .for_each(|(h, (s, o))| run.block_dispatch(h, 0, s, std::slice::from_mut(o)));
}

fn cpu_f32(t: &Tensor) -> Result<Vec<f32>> {
    t.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()
}

impl GatedDeltaNet {
    /// The rule on the CPU into `s_all` (the state after) and `o_all` (the output): `state` is the state before, or
    /// `None` when `s_all` holds it already.
    fn cpu_rule(
        &self,
        qkv: &[f32],
        ba: &[f32],
        state: Option<&[f32]>,
        s_all: &mut [f32],
        o_all: &mut [f32],
    ) -> Result<()> {
        let (z_storage, z_layout) = self.z.storage_and_layout();
        let candle::Storage::Cpu(z_cpu) = &*z_storage else {
            candle::bail!("gated_delta_net: z must be on the CPU")
        };
        let z = slice(z_cpu, z_layout)?;
        let (dt_bias, a, norm) = (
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
        use rayon::prelude::*;
        // Per (token, key head) the normalized query and key; per (token, value head) beta and the decay.
        let mut qk = vec![0f32; t * 2 * hk * d];
        let mut beta = vec![0f32; t * hv];
        let mut decay = vec![0f32; t * hv];
        let prepare = |ti: usize, dst: &mut [f32], beta: &mut [f32], decay: &mut [f32]| {
            let row = &qkv[ti * width..ti * width + 2 * hk * d];
            for (src, dst) in row.chunks_exact(d).zip(dst.chunks_exact_mut(d)) {
                let n = (src.iter().map(|v| v * v).sum::<f32>() + eps).sqrt();
                for (o, v) in dst.iter_mut().zip(src) {
                    *o = v / n;
                }
            }
            for h in 0..hv {
                beta[h] = sigmoid(ba[ti * 2 * hv + h]);
                decay[h] = (softplus(ba[ti * 2 * hv + hv + h] + dt_bias[h]) * a[h]).exp();
            }
        };
        if t > 1 {
            qk.par_chunks_mut(2 * hk * d)
                .zip(beta.par_chunks_mut(hv).zip(decay.par_chunks_mut(hv)))
                .enumerate()
                .for_each(|(ti, (dst, (beta, decay)))| prepare(ti, dst, beta, decay));
        } else {
            prepare(0, &mut qk, &mut beta, &mut decay);
        }
        let run = Run {
            qk: &qk,
            qkv,
            beta: &beta,
            decay: &decay,
            hk,
            hv,
            d,
            width,
            scale,
        };
        // The value columns of a head are independent until the output's norm, so each task is a head's block of
        // COLS columns over the tokens in order, its state (16 KB at head_dim 128) in L1.
        // A decode step: each head whole, updated in place in `s_all` (the state copied in first when it is given
        // apart), with no blocks gathered and put back.
        if t == 1 && matches!(d, 64 | 128) {
            if let Some(state) = state {
                s_all.copy_from_slice(state);
            }
            match d {
                128 => heads_in_place::<128>(&run, s_all, o_all),
                _ => heads_in_place::<64>(&run, s_all, o_all),
            }
        } else {
            let copy;
            let state = match state {
                Some(state) => state,
                None => {
                    copy = s_all.to_vec();
                    &copy
                }
            };
            let blocks = (&run, state, t, &mut *s_all, &mut *o_all);
            match d {
                d if d % COLS == 0 => rule::<COLS>(blocks),
                d if d % 16 == 0 => rule::<16>(blocks),
                d if d % 8 == 0 => rule::<8>(blocks),
                d if d % 4 == 0 => rule::<4>(blocks),
                _ => rule::<1>(blocks),
            }
        }
        let finish = |(th, o): (usize, &mut [f32])| {
            let (ti, h) = (th / hv, th % hv);
            let rms = (o.iter().map(|v| v * v).sum::<f32>() / d as f32 + eps).sqrt();
            let zs = &z[ti * hv * d + h * d..ti * hv * d + (h + 1) * d];
            for ((dst, &zz), &nj) in o.iter_mut().zip(zs).zip(&norm) {
                let gate = if gate_silu {
                    zz * sigmoid(zz)
                } else {
                    sigmoid(zz)
                };
                *dst = *dst / rms * nj * gate;
            }
        };
        if t > 1 {
            o_all.par_chunks_mut(d).enumerate().for_each(finish);
        } else {
            o_all.chunks_mut(d).enumerate().for_each(finish);
        }
        Ok(())
    }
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
        let (qkv, ba, state) = (slice(s1, l1)?, slice(s2, l2)?, slice(s3, l3)?);
        let (t, hv, d) = (self.t, self.cfg.v_heads, self.cfg.head_dim);
        let mut out = vec![0f32; t * hv * d + hv * d * d];
        let (o_all, s_all) = out.split_at_mut(t * hv * d);
        self.cpu_rule(qkv, ba, Some(state), s_all, o_all)?;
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
        let what = "gated_delta_net";
        let GatedDeltaNetConfig {
            k_heads: hk,
            v_heads: hv,
            head_dim: d,
            eps,
            scale,
            gate_silu,
        } = self.cfg;
        let rule = match d {
            64 => "gdn_rule_d64",
            128 => "gdn_rule_d128",
            _ => candle::bail!("{what}: no Metal kernel for heads of {d}"),
        };
        let dev = s1.device();
        // The held tensors' storages are read under their locks for the dispatch.
        let (z_s, z_l) = self.z.storage_and_layout();
        let (b_s, b_l) = self.dt_bias.storage_and_layout();
        let (a_s, a_l) = self.a.storage_and_layout();
        let (n_s, n_l) = self.norm.storage_and_layout();
        let t = self.t;
        let n = t * hv * d + hv * d * d;
        let dst = metal::output(dev, n, DType::F32, what)?;
        metal::run(
            dev,
            rule,
            &[
                metal::f32_input(s1, l1, what)?,
                metal::f32_input(s2, l2, what)?,
                metal::f32_input(metal::held(&b_s, what)?, b_l, what)?,
                metal::f32_input(metal::held(&a_s, what)?, a_l, what)?,
                metal::f32_input(s3, l3, what)?,
                FusedArg::Out(&dst, 0),
                FusedArg::Out(&dst, t * hv * d * DType::F32.size_in_bytes()),
                FusedArg::I32(t as i32),
                FusedArg::I32(hk as i32),
                FusedArg::I32(hv as i32),
                FusedArg::F32(eps),
                FusedArg::F32(scale),
            ],
            &[],
            // A simdgroup 8 columns of a head.
            FusedGrid::Simds([hv * d / 8, 1, 1]),
        )?;
        if t > 0 {
            metal::run(
                dev,
                "gdn_finish",
                &[
                    FusedArg::Out(&dst, 0),
                    metal::f32_input(metal::held(&z_s, what)?, z_l, what)?,
                    metal::f32_input(metal::held(&n_s, what)?, n_l, what)?,
                    FusedArg::I32(d as i32),
                    FusedArg::F32(eps),
                    FusedArg::I32(gate_silu as i32),
                ],
                &[],
                FusedGrid::Simds([t * hv, 1, 1]),
            )?;
        }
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
        let (rule, finish, single) = match d {
            64 => (
                "gdn_rule_f32_d64",
                "gdn_finish_f32_d64",
                "gated_delta_net_f32_d64",
            ),
            128 => (
                "gdn_rule_f32_d128",
                "gdn_finish_f32_d128",
                "gated_delta_net_f32_d128",
            ),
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
        let (qkv_stride, ba_stride, z_stride) =
            (((2 * hk + hv) * d) as i32, (2 * hv) as i32, (hv * d) as i32);
        let (t_i, hk_i, hv_i, silu_i) = (t as i32, hk as i32, hv as i32, gate_silu as i32);
        if t == 1 {
            // A decode step: the one-launch kernel, a block per value head, a thread per value dim.
            let func = dev.get_or_load_func(single, &kernels::GATED_DELTA)?;
            let cfg = LaunchConfig {
                grid_dim: (hv as u32, 1, 1),
                block_dim: (d as u32, 1, 1),
                shared_mem_bytes: 0,
            };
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
            builder.arg(&t_i);
            builder.arg(&hk_i);
            builder.arg(&hv_i);
            builder.arg(&eps);
            builder.arg(&scale);
            builder.arg(&silu_i);
            // SAFETY: ffi; the pointers and sizes above are checked against the shapes in `gated_delta_net`.
            unsafe { builder.launch(cfg) }.w()?;
            drop(builder);
            return Ok((
                candle::CudaStorage::wrap_cuda_slice(dst, dev),
                Shape::from(n),
            ));
        }
        // The rule: a block per 32 value columns of a head, GDN_THREADS_A_COLUMN threads a column (the kernels' G); the
        // output before its norm and gate.
        let func = dev.get_or_load_func(rule, &kernels::GATED_DELTA)?;
        let cfg = LaunchConfig {
            grid_dim: ((hv * d / 32) as u32, 1, 1),
            block_dim: (32 * GDN_THREADS_A_COLUMN, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut builder = func.builder();
        builder.arg(&qkv);
        builder.arg(&qkv_stride);
        builder.arg(&ba);
        builder.arg(&ba_stride);
        builder.arg(&dt_bias);
        builder.arg(&a);
        builder.arg(&state);
        builder.arg(&out);
        builder.arg(&state_out);
        builder.arg(&t_i);
        builder.arg(&hk_i);
        builder.arg(&hv_i);
        builder.arg(&eps);
        builder.arg(&scale);
        // SAFETY: ffi; the pointers and sizes above are checked against the shapes in `gated_delta_net`.
        unsafe { builder.launch(cfg) }.w()?;
        drop(builder);
        // Then each token's head normalized and gated in place: a warp a (token, head), 8 a block.
        if t > 0 {
            let func = dev.get_or_load_func(finish, &kernels::GATED_DELTA)?;
            let cfg = LaunchConfig {
                grid_dim: ((t * hv).div_ceil(8) as u32, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut builder = func.builder();
            builder.arg(&out);
            builder.arg(&z);
            builder.arg(&z_stride);
            builder.arg(&norm);
            builder.arg(&t_i);
            builder.arg(&hv_i);
            builder.arg(&eps);
            builder.arg(&silu_i);
            // SAFETY: ffi; as above, `out` holds the rule's (T, Hv, D) output.
            unsafe { builder.launch(cfg) }.w()?;
        }
        Ok((
            candle::CudaStorage::wrap_cuda_slice(dst, dev),
            Shape::from(n),
        ))
    }
}

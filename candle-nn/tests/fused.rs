use candle::{DType, Device, Result, Tensor, D};
use candle_nn::fused::{
    add_gated, causal_conv1d, silu_mul, silu_scaled_prefix, topk_softmax, weighted_sum,
};

fn close(a: &Tensor, b: &Tensor, what: &str) -> Result<()> {
    let d = (a.to_dtype(DType::F32)? - b.to_dtype(DType::F32)?)?
        .abs()?
        .flatten_all()?
        .max(0)?
        .to_scalar::<f32>()?;
    assert!(d < 1e-4, "{what}: {d}");
    Ok(())
}

/// Each op against the same arithmetic in plain tensor operations, on `device`.
fn run(device: &Device) -> Result<()> {
    let r = |shape: &[usize]| Tensor::randn(0f32, 1.0, shape, device);

    // The convolution: taps 4, dilation 1 and 3, against a direct sum over the padded rows.
    for (dil, act, t) in [(1, true, 5), (3, false, 5), (1, true, 1), (3, false, 1)] {
        let (c, k) = (70, 4);
        let hist = (k - 1) * dil;
        let (x, state, w) = (r(&[t, c])?, r(&[hist, c])?, r(&[c, k])?);
        let (out, new_state) = causal_conv1d(&x, &state, &w, dil, act)?;
        let padded = Tensor::cat(&[&state, &x], 0)?;
        let mut want = Tensor::zeros((t, c), DType::F32, device)?;
        for kk in 0..k {
            let rows = padded.narrow(0, hist - (k - 1 - kk) * dil, t)?;
            want = (want + rows.broadcast_mul(&w.narrow(1, kk, 1)?.squeeze(1)?)?)?;
        }
        if act {
            want = candle_nn::ops::silu(&want)?;
        }
        close(&out, &want, "causal_conv1d")?;
        close(
            &new_state,
            &padded.narrow(0, t, hist)?,
            "causal_conv1d state",
        )?;
    }

    // Routing: top 8 of 256, weights the softmax renormalized over them.
    let logits = r(&[3, 256])?;
    let (ids, weights) = topk_softmax(&logits, 8)?;
    let want_ids = logits.arg_sort_last_dim(false)?.narrow(1, 0, 8)?;
    assert_eq!(ids.to_vec2::<u32>()?, want_ids.to_vec2::<u32>()?);
    let probs = candle_nn::ops::softmax_last_dim(&logits)?.gather(&want_ids.contiguous()?, 1)?;
    close(
        &weights,
        &probs.broadcast_div(&probs.sum_keepdim(D::Minus1)?)?,
        "topk_softmax",
    )?;

    // Ties (logits rounded to halves) chosen as the CPU chooses them (the lower index first), for expert counts not a
    // multiple of 32, past the register kernel's 512 (the general one), and k from 1 to 32.
    for (rows, e, k) in [
        (5, 256, 8),
        (4, 40, 3),
        (2, 600, 4),
        (3, 64, 32),
        (2, 100, 1),
    ] {
        let logits = ((r(&[rows, e])? * 2.0)?.round()? / 2.0)?;
        let (ids, weights) = topk_softmax(&logits, k)?;
        let (want_ids, want_w) = topk_softmax(&logits.to_device(&Device::Cpu)?, k)?;
        assert_eq!(
            ids.to_vec2::<u32>()?,
            want_ids.to_vec2::<u32>()?,
            "{rows} x {e}, top {k}"
        );
        close(
            &weights.to_device(&Device::Cpu)?,
            &want_w,
            "topk_softmax ties",
        )?;
    }

    let (g, u) = (r(&[3, 40])?, r(&[3, 40])?);
    close(
        &silu_mul(&g, &u)?,
        &(candle_nn::ops::silu(&g)? * &u)?,
        "silu_mul",
    )?;

    let x = r(&[3, 260])?;
    let want = candle_nn::ops::silu(&(x.narrow(1, 0, 256)? * 0.25)?)?;
    close(
        &silu_scaled_prefix(&x, 256, 0.25)?,
        &want,
        "silu_scaled_prefix",
    )?;

    let (y, w) = (r(&[3, 8, 50])?, r(&[3, 8])?);
    close(
        &weighted_sum(&y, &w)?,
        &y.broadcast_mul(&w.unsqueeze(2)?)?.sum(1)?,
        "weighted_sum",
    )?;

    let (base, y, x, v) = (r(&[3, 300])?, r(&[3, 300])?, r(&[3, 300])?, r(&[300])?);
    let gate = candle_nn::ops::sigmoid(&x.broadcast_mul(&v)?.sum_keepdim(D::Minus1)?)?;
    close(
        &add_gated(&base, &y, &x, &v)?,
        &(&base + y.broadcast_mul(&gate)?)?,
        "add_gated",
    )?;
    Ok(())
}

#[test]
fn fused_cpu() -> Result<()> {
    run(&Device::Cpu)
}

#[cfg(feature = "cuda")]
#[test]
fn fused_cuda() -> Result<()> {
    run(&Device::new_cuda(0)?)
}

/// The gated attention ops against plain tensor arithmetic: per-head RMS norms, NeoX rotary on the first `rot` dims,
/// causal grouped-query attention over a cache that holds earlier positions, and the sigmoid gate.
fn attention(device: &Device) -> Result<()> {
    // A prompt's few tokens, and a decode step's one.
    // An f32 cache, and on CUDA an f16 one (its keys and values rounded: to 5e-3) and an e4m3 one (3 bits of mantissa,
    // a relative step of 1/16: outputs within 0.04 to 0.11 of these random rows' over a few positions, to 0.2).
    let dtypes: &[(DType, f32)] = if device.is_cuda() {
        &[(DType::F32, 1e-4), (DType::F16, 5e-3), (DType::F8E4M3, 0.2)]
    } else {
        &[(DType::F32, 1e-4)]
    };
    for &(dtype, tolerance) in dtypes {
        for t in [3, 1] {
            attention_of(device, t, 4, 2, 64, 16, 5, 16, dtype, tolerance)?;
            // Qwen4's: 16 query heads of 256 over 2 key/value heads, rotary over 64.
            attention_of(device, t, 16, 2, 256, 64, 5, 16, dtype, tolerance)?;
        }
        // Prompts long enough for CUDA's tensor-core kernel (f16 products): several of its tiles of keys and of tokens,
        // ending part way through each, after a cache with earlier positions and with room past the prompt.
        attention_of(
            device,
            70,
            16,
            2,
            256,
            64,
            37,
            160,
            dtype,
            tolerance.max(5e-3),
        )?;
        attention_of(device, 41, 4, 2, 128, 32, 0, 64, dtype, tolerance.max(5e-3))?;
        attention_of(device, 33, 8, 1, 64, 16, 9, 48, dtype, tolerance.max(5e-3))?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn attention_of(
    device: &Device,
    t: usize,
    h: usize,
    hk: usize,
    d: usize,
    rot: usize,
    pos0: usize,
    cap: usize,
    dtype: DType,
    tolerance: f32,
) -> Result<()> {
    use candle_nn::fused::{attention_gated, kv_write, qk_norm_rope, AttentionShape};
    let shape = AttentionShape {
        heads: h,
        kv_heads: hk,
        head_dim: d,
        rot,
    };
    let (eps, theta) = (1e-6f32, 10_000f64);
    let r = |s: &[usize]| Tensor::randn(0f32, 1.0, s, device);
    let (qg, k, v) = (r(&[t, h * 2 * d])?, r(&[t, hk * d])?, r(&[t, hk, d])?);
    let (qn, kn) = (r(&[d])?, r(&[d])?);
    let inv: Vec<f32> = (0..rot / 2)
        .map(|i| (1.0 / theta.powf((2 * i) as f64 / rot as f64)) as f32)
        .collect();
    let inv = Tensor::from_vec(inv.clone(), rot / 2, device)?;
    let (q, kr) = qk_norm_rope(&qg, &k, &qn, &kn, &inv, shape, pos0, eps)?;

    // The reference norms and rotation.
    let norm = |x: &Tensor, w: &Tensor| -> Result<Tensor> {
        x.broadcast_div(&(x.sqr()?.mean_keepdim(D::Minus1)? + eps as f64)?.sqrt()?)?
            .broadcast_mul(w)
    };
    let rope = |x: &Tensor| -> Result<Tensor> {
        // x (t, heads, d): pairs (i, i + rot/2) of the first rot dims at positions pos0 + t.
        let pos = Tensor::arange(pos0 as u32, (pos0 + t) as u32, device)?.to_dtype(DType::F32)?;
        let angle = pos
            .unsqueeze(1)?
            .broadcast_mul(&inv.unsqueeze(0)?)?
            .unsqueeze(1)?; // (t, 1, rot/2)
        let (c, s) = (angle.cos()?, angle.sin()?);
        let a = x.narrow(2, 0, rot / 2)?;
        let b = x.narrow(2, rot / 2, rot / 2)?;
        let ra = (a.broadcast_mul(&c)? - b.broadcast_mul(&s)?)?;
        let rb = (a.broadcast_mul(&s)? + b.broadcast_mul(&c)?)?;
        Tensor::cat(&[&ra, &rb, &x.narrow(2, rot, d - rot)?], 2)
    };
    let q_want = rope(&norm(&qg.reshape((t, h, 2 * d))?.narrow(2, 0, d)?, &qn)?)?;
    let k_want = rope(&norm(&k.reshape((t, hk, d))?, &kn)?)?;
    close(&q, &q_want, "qk_norm_rope q")?;
    close(&kr, &k_want, "qk_norm_rope k")?;

    // A cache with pos0 earlier positions, then this step's rows written in.
    // Positions past the prompt hold garbage the attention must not read: NaN.
    let cache =
        (Tensor::zeros((2, hk, cap, d), DType::F32, device)? + f64::NAN)?.to_dtype(dtype)?;
    let (old_k, old_v) = (r(&[pos0, hk, d])?, r(&[pos0, hk, d])?);
    kv_write(&cache, &old_k, &old_v, 0)?;
    kv_write(&cache, &kr, &v, pos0)?;
    let all_k = Tensor::cat(&[&old_k, &kr], 0)?; // (pos0 + t, hk, d)
    let all_v = Tensor::cat(&[&old_v, &v], 0)?;
    // Relative to the key (at least 1): e4m3 rounds to within half its step, a sixteenth of the value.
    let want_k = all_k.transpose(0, 1)?;
    let written = (cache.get(0)?.narrow(1, 0, pos0 + t)?.to_dtype(DType::F32)? - &want_k)?
        .abs()?
        .div(&want_k.abs()?.maximum(1f64)?)?
        .flatten_all()?
        .max(0)?
        .to_scalar::<f32>()?;
    let key_tolerance = if dtype == DType::F8E4M3 {
        0.07
    } else {
        tolerance
    };
    assert!(
        written < key_tolerance,
        "kv_write keys into a cache of {dtype:?}: {written}"
    );

    let scale = 1.0 / (d as f32).sqrt();
    let got = attention_gated(&q, &cache, &qg, pos0, scale)?;
    let mut want = Vec::new();
    for ti in 0..t {
        let len = pos0 + ti + 1;
        for head in 0..h {
            let kvh = head / (h / hk);
            let qr = q.get(ti)?.get(head)?; // (d)
            let keys = all_k
                .narrow(0, 0, len)?
                .narrow(1, kvh, 1)?
                .squeeze(1)?
                .contiguous()?; // (len, d)
            let vals = all_v
                .narrow(0, 0, len)?
                .narrow(1, kvh, 1)?
                .squeeze(1)?
                .contiguous()?;
            let s = (keys.matmul(&qr.unsqueeze(1)?)?.squeeze(1)? * scale as f64)?;
            let p = candle_nn::ops::softmax_last_dim(&s.unsqueeze(0)?)?; // (1, len)
            let o = p.matmul(&vals)?.squeeze(0)?;
            let g = qg.get(ti)?.narrow(0, head * 2 * d + d, d)?;
            want.push((o * candle_nn::ops::sigmoid(&g)?)?);
        }
    }
    let want = Tensor::stack(&want, 0)?.reshape((t, h * d))?;
    let diff = (&got - &want)?
        .abs()?
        .flatten_all()?
        .max(0)?
        .to_scalar::<f32>()?;
    // A selection: token ti sees the positions j up to its own with j % 3 != 1 (its own always), its row padded with
    // u32::MAX, against the softmax over those alone.
    let n = pos0 + t;
    let keep = |ti: usize, j: usize| j == pos0 + ti || j % 3 != 1;
    let mut rows = vec![u32::MAX; t * n];
    for ti in 0..t {
        let mut k = 0;
        for j in 0..=pos0 + ti {
            if keep(ti, j) {
                rows[ti * n + k] = j as u32;
                k += 1;
            }
        }
    }
    let sel = Tensor::from_vec(rows, (t, n), device)?;
    let got_sel =
        candle_nn::fused::attention_gated_selected(&q, &cache, &qg, pos0, scale, Some(&sel))?;
    let mut want_sel = Vec::new();
    for ti in 0..t {
        let picks: Vec<u32> = (0..=pos0 + ti)
            .filter(|&j| keep(ti, j))
            .map(|j| j as u32)
            .collect();
        let picks = Tensor::new(picks.as_slice(), device)?;
        for head in 0..h {
            let kvh = head / (h / hk);
            let qr = q.get(ti)?.get(head)?;
            let keys = all_k
                .narrow(1, kvh, 1)?
                .squeeze(1)?
                .contiguous()?
                .index_select(&picks, 0)?;
            let vals = all_v
                .narrow(1, kvh, 1)?
                .squeeze(1)?
                .contiguous()?
                .index_select(&picks, 0)?;
            let s = (keys.matmul(&qr.unsqueeze(1)?)?.squeeze(1)? * scale as f64)?;
            let p = candle_nn::ops::softmax_last_dim(&s.unsqueeze(0)?)?;
            let o = p.matmul(&vals)?.squeeze(0)?;
            let g = qg.get(ti)?.narrow(0, head * 2 * d + d, d)?;
            want_sel.push((o * candle_nn::ops::sigmoid(&g)?)?);
        }
    }
    let want_sel = Tensor::stack(&want_sel, 0)?.reshape((t, h * d))?;
    let diff_sel = (&got_sel - &want_sel)?
        .abs()?
        .flatten_all()?
        .max(0)?
        .to_scalar::<f32>()?;
    assert!(
        diff_sel < tolerance,
        "attention_gated_selected, {t} tokens of {h} heads of {d}, a cache of {dtype:?}: {diff_sel}"
    );
    assert!(
        diff < tolerance,
        "attention_gated, {t} tokens of {h} heads of {d}, a cache of {dtype:?}: {diff}"
    );
    Ok(())
}

#[test]
fn attention_cpu() -> Result<()> {
    attention(&Device::Cpu)
}

#[cfg(feature = "cuda")]
#[test]
fn attention_cuda() -> Result<()> {
    attention(&Device::new_cuda(0)?)
}

/// CUDA attention's time at Qwen4's shape for a prompt of `ATTN_T` tokens (512) after `ATTN_POS0` (0):
/// `cargo test --release -p candle-nn --features cuda --test fused attention_cuda_time -- --ignored --nocapture`.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "a timing"]
fn attention_cuda_time() -> Result<()> {
    let dev = &Device::new_cuda(0)?;
    let env = |k: &str, d: usize| {
        std::env::var(k)
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(d)
    };
    let (t, pos0) = (env("ATTN_T", 512), env("ATTN_POS0", 0));
    let (h, hk, d) = (16, 2, 256);
    let q = Tensor::randn(0f32, 1.0, (t, h, d), dev)?;
    let qg = Tensor::randn(0f32, 1.0, (t, h * 2 * d), dev)?;
    // ATTN_CACHE=f16 for an f16 cache.
    let dtype = match std::env::var("ATTN_CACHE").as_deref() {
        Ok("f16") => DType::F16,
        _ => DType::F32,
    };
    let cache = Tensor::randn(0f32, 1.0, (2, hk, 4096, d), dev)?.to_dtype(dtype)?;
    let scale = 1.0 / (d as f32).sqrt();
    candle_nn::fused::attention_gated(&q, &cache, &qg, pos0, scale)?;
    dev.synchronize()?;
    let started = std::time::Instant::now();
    for _ in 0..50 {
        candle_nn::fused::attention_gated(&q, &cache, &qg, pos0, scale)?;
    }
    dev.synchronize()?;
    println!(
        "attention_gated, {t} tokens after {pos0}, a cache of {dtype:?}: {:.3} ms",
        started.elapsed().as_secs_f64() * 1e3 / 50.0
    );
    Ok(())
}

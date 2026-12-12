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

#[cfg(feature = "metal")]
#[test]
fn fused_metal() -> Result<()> {
    run(&Device::new_metal(0)?)
}

/// The gated attention ops against plain tensor arithmetic: per-head RMS norms, NeoX rotary on the first `rot` dims,
/// causal grouped-query attention over a cache that holds earlier positions, and the sigmoid gate.
fn attention(device: &Device) -> Result<()> {
    // A prompt's few tokens, and a decode step's one.
    // An f32 cache, and on a GPU an f16 one (its keys and values rounded: to 5e-3) and an e4m3 one (3 bits of mantissa,
    // a relative step of 1/16: outputs within 0.04 to 0.11 of these random rows' over a few positions, to 0.2).
    let dtypes: &[(DType, f32)] = if !device.is_cpu() {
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
        // A decode step over many positions: CUDA splits them over blocks and merges the runs (15 here).
        attention_of(
            device,
            1,
            16,
            2,
            256,
            64,
            1000,
            1024,
            dtype,
            tolerance.max(1e-3),
        )?;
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
        // The angles' cos and sin from the CPU: Metal's fast ones are off by 1e-4 at a thousand positions.
        let cpu = &Device::Cpu;
        let pos = Tensor::arange(pos0 as u32, (pos0 + t) as u32, cpu)?.to_dtype(DType::F32)?;
        let angle = pos
            .unsqueeze(1)?
            .broadcast_mul(&inv.to_device(cpu)?.unsqueeze(0)?)?
            .unsqueeze(1)?; // (t, 1, rot/2)
        let (c, s) = (
            angle.cos()?.to_device(device)?,
            angle.sin()?.to_device(device)?,
        );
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
    // Each token's positions as listed, against the softmax over those alone.
    let check = |sel: &Tensor, block: usize, what: &str| -> Result<()> {
        let got = candle_nn::fused::attention_gated_selected(
            &q,
            &cache,
            &qg,
            pos0,
            scale,
            Some(sel),
            block,
        )?;
        let lists = sel.to_vec2::<u32>()?;
        let mut want = Vec::new();
        for (ti, list) in lists.iter().enumerate() {
            let picks: Vec<u32> = list.iter().cloned().filter(|&j| j != u32::MAX).collect();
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
                want.push((o * candle_nn::ops::sigmoid(&g)?)?);
            }
        }
        let want = Tensor::stack(&want, 0)?.reshape((t, h * d))?;
        let diff = (&got - &want)?
            .abs()?
            .flatten_all()?
            .max(0)?
            .to_scalar::<f32>()?;
        assert!(
            diff < tolerance,
            "attention_gated_selected ({what}), {t} tokens of {h} heads of {d}, a cache of {dtype:?}: {diff}"
        );
        Ok(())
    };
    check(&sel, 1, "every third position left out")?;
    // QSA's own lists: 4 best blocks of 4 by random scores, and each token's incomplete block.
    let blocks = (pos0 + t) / 4 + 1;
    if (pos0 + t) / 4 > 4 {
        let scores = Tensor::rand(0f32, 1.0, (t, blocks), device)?;
        let sel = candle_nn::fused::qsa_select(&scores, pos0, 4, 4)?;
        check(&sel, 4, "QSA's picks")?;
    }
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

#[cfg(feature = "metal")]
#[test]
fn attention_metal() -> Result<()> {
    attention(&Device::new_metal(0)?)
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

/// QSA's choice against a sort: each token's best blocks' positions and its tail, every position while it sees few
/// blocks; ties broken any way.
fn qsa_select_on(device: &Device) -> Result<()> {
    let (block, picks) = (4usize, 64usize);
    for (pos0, t, n) in [(0usize, 300usize, 80usize), (700, 37, 200), (5000, 3, 1300)] {
        let scores = Tensor::rand(0f32, 1.0, (t, n), device)?;
        // A few ties at the threshold's neighbourhood.
        let scores = (scores * 64.0)?.round()?;
        let got = candle_nn::fused::qsa_select(&scores, pos0, block, picks)?.to_vec2::<u32>()?;
        let s = scores.to_vec2::<f32>()?;
        for ti in 0..t {
            let p = pos0 + ti;
            let visible = (p + 1) / block;
            let mut row: Vec<u32> = got[ti].iter().cloned().filter(|&j| j != u32::MAX).collect();
            // in order: the picked blocks' positions, then the tail's
            assert!(
                row.windows(2).all(|w| w[0] < w[1]),
                "token {ti}: out of order"
            );
            row.sort();
            if visible <= picks {
                assert_eq!(row, (0..=p as u32).collect::<Vec<_>>(), "token {ti} at {p}");
                continue;
            }
            // The picked blocks: every member, none past the visible, their scores none below any left out.
            let picked: std::collections::BTreeSet<usize> = row
                .iter()
                .filter(|&&j| (j as usize) < visible * block)
                .map(|&j| j as usize / block)
                .collect();
            assert_eq!(picked.len(), picks, "token {ti}");
            assert_eq!(
                row.len(),
                picks * block + (p + 1 - visible * block),
                "token {ti}"
            );
            let worst_in = picked.iter().map(|&b| s[ti][b]).fold(f32::MAX, f32::min);
            let best_out = (0..visible)
                .filter(|b| !picked.contains(b))
                .map(|b| s[ti][b])
                .fold(f32::MIN, f32::max);
            assert!(
                worst_in >= best_out,
                "token {ti}: picked {worst_in} under {best_out}"
            );
            // Of the blocks tied with the last picked, the first.
            let tied: Vec<usize> = (0..visible).filter(|&b| s[ti][b] == worst_in).collect();
            let taken = tied.iter().filter(|b| picked.contains(b)).count();
            assert!(
                tied[..taken].iter().all(|b| picked.contains(b)),
                "token {ti}: the ties taken are not the first"
            );
            let tail: Vec<u32> = row
                .iter()
                .cloned()
                .filter(|&j| j as usize >= visible * block)
                .collect();
            assert_eq!(
                tail,
                (visible * block..=p).map(|j| j as u32).collect::<Vec<_>>()
            );
        }
    }
    Ok(())
}

#[test]
fn qsa_select_cpu() -> Result<()> {
    qsa_select_on(&Device::Cpu)
}

#[cfg(feature = "cuda")]
#[test]
fn qsa_select_cuda() -> Result<()> {
    qsa_select_on(&Device::new_cuda(0)?)
}

#[cfg(feature = "metal")]
#[test]
fn qsa_select_metal() -> Result<()> {
    qsa_select_on(&Device::new_metal(0)?)
}

#[cfg(feature = "cuda")]
#[test]
fn qsa_indexer_ops_cuda() -> Result<()> {
    qsa_indexer_ops(&Device::new_cuda(0)?)
}

#[cfg(feature = "metal")]
#[test]
fn qsa_indexer_ops_metal() -> Result<()> {
    qsa_indexer_ops(&Device::new_metal(0)?)
}

/// QSA's fused indexer operations on a GPU against the CPU's (whose formulas Qwen4's indexer tests check): blocks
/// pooled into the keys in place, queries normed and rotated, a few tokens' scores.
#[cfg(any(feature = "cuda", feature = "metal"))]
fn qsa_indexer_ops(gpu: &Device) -> Result<()> {
    let cpu = &Device::Cpu;
    let (dim, heads, rot, block) = (128usize, 4usize, 64usize, 4usize);
    let inv: Vec<f32> = (0..rot / 2)
        .map(|i| (1.0 / 10_000_000f64.powf((2 * i) as f64 / rot as f64)) as f32)
        .collect();
    let inv = Tensor::from_vec(inv, rot / 2, cpu)?;
    let w = Tensor::randn(1f32, 0.2, dim, cpu)?;
    let rows = Tensor::randn(0f32, 1.0, (3 + 4 * 5, dim), cpu)?;
    let diff = |a: &Tensor, b: &Tensor| -> Result<f32> {
        (a.to_device(cpu)? - b)?
            .abs()?
            .flatten_all()?
            .max(0)?
            .to_scalar::<f32>()
    };
    // Five blocks completed at block 1000 (positions 4000..), the rows' first 20.
    let (bg, bc) = (
        Tensor::zeros((1100, dim), DType::F32, gpu)?,
        Tensor::zeros((1100, dim), DType::F32, cpu)?,
    );
    candle_nn::fused::qsa_pool(
        &rows.to_device(gpu)?,
        &bg,
        1000,
        5,
        block,
        &w.to_device(gpu)?,
        &inv.to_device(gpu)?,
        1e-6,
    )?;
    candle_nn::fused::qsa_pool(&rows, &bc, 1000, 5, block, &w, &inv, 1e-6)?;
    assert!(diff(&bg, &bc)? < 1e-4, "qsa_pool: {}", diff(&bg, &bc)?);
    let q = Tensor::randn(0f32, 1.0, (3, heads * dim), cpu)?;
    let qg = candle_nn::fused::qsa_query(
        &q.to_device(gpu)?,
        heads,
        &w.to_device(gpu)?,
        &inv.to_device(gpu)?,
        4321,
        1e-6,
    )?;
    let qc = candle_nn::fused::qsa_query(&q, heads, &w, &inv, 4321, 1e-6)?;
    assert!(diff(&qg, &qc)? < 1e-4, "qsa_query: {}", diff(&qg, &qc)?);
    let blocks = Tensor::randn(0f32, 1.0, (1100, dim), cpu)?;
    let sg =
        candle_nn::fused::qsa_scores(&qc.to_device(gpu)?, &blocks.to_device(gpu)?, 1081, 0.088)?;
    let sc = candle_nn::fused::qsa_scores(&qc, &blocks, 1081, 0.088)?;
    assert!(diff(&sg, &sc)? < 1e-3, "qsa_scores: {}", diff(&sg, &sc)?);
    Ok(())
}

/// The top k against a sort: the k largest of each row (ties at the k-th any way), and the extra indices' values.
fn top_k_on(device: &Device) -> Result<()> {
    for (r, n, k) in [
        (1usize, 248_320usize, 20usize),
        (5, 5000, 300),
        (3, 64, 64),
        (2, 3000, 1),
    ] {
        let x = Tensor::rand(-15f32, 15.0, (r, n), device)?;
        // ties
        let x = (x * 64.0)?.round()?;
        let extra = [3u32, 0, (n - 1) as u32, n as u32 + 5];
        let got = candle_nn::fused::top_k(&x, k, &extra)?.to_vec2::<u32>()?;
        let rows = x.to_vec2::<f32>()?;
        for (ri, row) in rows.iter().enumerate() {
            let o = &got[ri];
            let m = extra.len();
            assert_eq!(o.len(), 2 * (k + m));
            let mut sorted = row.clone();
            sorted.sort_by(|a, b| b.total_cmp(a));
            let mut vals: Vec<f32> = Vec::new();
            let mut seen = std::collections::BTreeSet::new();
            for j in 0..k {
                let i = o[j] as usize;
                assert!(seen.insert(i), "row {ri}: {i} twice");
                let v = f32::from_bits(o[k + m + j]);
                assert_eq!(v, row[i], "row {ri}: the value of {i}");
                vals.push(v);
            }
            vals.sort_by(|a, b| b.total_cmp(a));
            assert_eq!(vals, sorted[..k].to_vec(), "row {ri}");
            for (j, &e) in extra.iter().enumerate() {
                assert_eq!(o[k + j], e);
                let want = row.get(e as usize).copied().unwrap_or(f32::NEG_INFINITY);
                assert_eq!(f32::from_bits(o[2 * k + m + j]), want);
            }
        }
    }
    Ok(())
}

#[test]
fn top_k_cpu() -> Result<()> {
    top_k_on(&Device::Cpu)
}

/// The top k on a GPU, and the time a vocabulary's rows take.
#[cfg(any(feature = "cuda", feature = "metal"))]
fn top_k_gpu(device: &Device) -> Result<()> {
    top_k_on(device)?;
    for (r, k) in [(1usize, 20usize), (3, 20), (3, 300), (3, 1500)] {
        let x = Tensor::rand(-15f32, 15.0, (r, 248_320), device)?;
        candle_nn::fused::top_k(&x, k, &[])?;
        device.synchronize()?;
        let started = std::time::Instant::now();
        for _ in 0..100 {
            candle_nn::fused::top_k(&x, k, &[1, 2, 3])?;
        }
        device.synchronize()?;
        println!(
            "top_k {k} of {r} rows of 248,320: {:.1} us",
            started.elapsed().as_secs_f64() * 1e4
        );
    }
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
fn top_k_cuda() -> Result<()> {
    top_k_gpu(&Device::new_cuda(0)?)
}

#[cfg(feature = "metal")]
#[test]
fn top_k_metal() -> Result<()> {
    top_k_gpu(&Device::new_metal(0)?)
}

/// Every e4m3 code read on Metal, and values written to it (ties, subnormals, past its range), as float8 has them.
#[cfg(feature = "metal")]
#[test]
fn e4m3_casts_metal() -> Result<()> {
    use float8::F8E4M3;
    let (gpu, cpu) = (&Device::new_metal(0)?, &Device::Cpu);
    // Not its two NaN codes: the cache's writes saturate and never make one.
    let codes: Vec<F8E4M3> = (0..=255u8)
        .filter(|b| b & 0x7f != 0x7f)
        .map(F8E4M3::from_bits)
        .collect();
    let want: Vec<f32> = codes.iter().map(|c| c.to_f32()).collect();
    let on_gpu = Tensor::new(codes.as_slice(), gpu)?;
    for dtype in [DType::F32, DType::F16] {
        let got = on_gpu
            .to_dtype(dtype)?
            .to_device(cpu)?
            .to_dtype(DType::F32)?
            .to_vec1::<f32>()?;
        assert_eq!(got, want, "{dtype:?}");
    }
    let mut values = want.clone();
    // Between each two neighbours, the middle and to both sides of it.
    let mut sorted = want.clone();
    sorted.sort_by(f32::total_cmp);
    for w in sorted.windows(2) {
        let mid = (w[0] + w[1]) / 2.0;
        values.extend([mid, mid * 0.999, mid * 1.001]);
    }
    let x = Tensor::new(values.as_slice(), gpu)?.to_dtype(DType::F8E4M3)?;
    let got = x.to_vec1::<F8E4M3>()?;
    for (v, g) in values.iter().zip(&got) {
        let want = F8E4M3::from_f32(*v);
        assert_eq!(g.to_f32(), want.to_f32(), "{v}");
    }
    let x = Tensor::new(&[500f32, -1e6, 449.0], gpu)?.to_dtype(DType::F8E4M3)?;
    let got: Vec<f32> = x.to_vec1::<F8E4M3>()?.iter().map(|v| v.to_f32()).collect();
    assert_eq!(got, [448.0, -448.0, 448.0]);
    Ok(())
}

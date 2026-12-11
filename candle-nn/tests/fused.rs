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
    for (dil, act) in [(1, true), (3, false)] {
        let (t, c, k) = (5, 70, 4);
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

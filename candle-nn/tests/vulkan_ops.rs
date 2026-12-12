//! candle-nn's custom ops on Vulkan, in f32, f16 and bf16, against the CPU's, on the device
//! `CANDLE_VULKAN_DEVICE` names: each runs its kernel (no fallback is counted) and agrees within
//! a rounding of its dtype.
#![cfg(feature = "vulkan")]

use candle::{test_utils::vulkan_test_device, vulkan, DType, Device, Result, Tensor};

/// Values in [-scale, scale) from a seed, the same on every run.
fn pseudo_random(shape: &[usize], seed: u64, scale: f32) -> Result<Tensor> {
    let n: usize = shape.iter().product();
    let mut x = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    let v: Vec<f32> = (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (((x >> 40) as f32 / (1u64 << 24) as f32) * 2. - 1.) * scale
        })
        .collect();
    Tensor::from_vec(v, shape, &Device::Cpu)
}

/// The device's result against the CPU's in f32 on the same (rounded) inputs, rounded once to the
/// dtype; the device computes in f32 and rounds once.
fn agree(want_f32: &Tensor, got: &Tensor, what: &str) -> Result<()> {
    let dtype = got.dtype();
    let want = want_f32
        .to_dtype(dtype)?
        .to_dtype(DType::F64)?
        .flatten_all()?
        .to_vec1::<f64>()?;
    let got = got
        .to_device(&Device::Cpu)?
        .to_dtype(DType::F64)?
        .flatten_all()?
        .to_vec1::<f64>()?;
    assert_eq!(want.len(), got.len(), "{what}");
    // f32: the CPU sums a row in order, the device in a tree, which over 150k values differ in the
    // fifth digit (the device's nearer the exact sum).
    let tol = match dtype {
        DType::F32 => 1e-4,
        DType::F16 => 2e-3,
        _ => 1.6e-2,
    };
    for (i, (w, g)) in want.iter().zip(&got).enumerate() {
        assert!(
            (w - g).abs() <= tol * w.abs().max(1.0),
            "{what} {dtype:?}: element {i}: want {w}, vulkan {g}"
        );
    }
    Ok(())
}

/// The tests of this binary, one at a time: the fallback counters are the process's, and one test
/// makes a fallback the others assert they do not.
static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn serial() -> std::sync::MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(|e| e.into_inner())
}

/// The fallback counters of the ops these tests run.
fn counts() -> Vec<u64> {
    [
        "softmax-last-dim",
        "rms-norm",
        "layer-norm",
        "rotary-emb",
        "rotary-emb-int",
        "rotary-emb-thd",
        "sigmoid",
    ]
    .iter()
    .map(|op| vulkan::fallback_count(op))
    .collect()
}

#[test]
fn softmax_and_norms_agree() -> Result<()> {
    let _serial = serial();
    let device = vulkan_test_device()?;
    let before = counts();
    // Short rows (attention scores), a model's hidden size, and a vocabulary's long rows.
    for (rows, cols) in [(37, 9), (5, 1024), (3, 151_936), (300, 128)] {
        let x = pseudo_random(&[rows, cols], cols as u64, 4.)?;
        let alpha = pseudo_random(&[cols], 1, 1.)?;
        let beta = pseudo_random(&[cols], 2, 1.)?;
        for dtype in [DType::F32, DType::F16, DType::BF16] {
            let (x, alpha, beta) = (
                x.to_dtype(dtype)?,
                alpha.to_dtype(dtype)?,
                beta.to_dtype(dtype)?,
            );
            let (x32, a32, b32) = (
                x.to_dtype(DType::F32)?,
                alpha.to_dtype(DType::F32)?,
                beta.to_dtype(DType::F32)?,
            );
            let (xg, ag, bg) = (
                x.to_device(&device)?,
                alpha.to_device(&device)?,
                beta.to_device(&device)?,
            );
            let what = format!("({rows}, {cols})");
            agree(
                &candle_nn::ops::softmax_last_dim(&x32)?,
                &candle_nn::ops::softmax_last_dim(&xg)?,
                &format!("softmax {what}"),
            )?;
            agree(
                &candle_nn::ops::rms_norm(&x32, &a32, 1e-6)?,
                &candle_nn::ops::rms_norm(&xg, &ag, 1e-6)?,
                &format!("rms_norm {what}"),
            )?;
            agree(
                &candle_nn::ops::layer_norm(&x32, &a32, &b32, 1e-5)?,
                &candle_nn::ops::layer_norm(&xg, &ag, &bg, 1e-5)?,
                &format!("layer_norm {what}"),
            )?;
            // alpha and beta at an offset in their storage.
            let wide = Tensor::cat(&[&alpha, &beta, &alpha], 0)?;
            let (ao, bo) = (wide.narrow(0, 1, cols)?, wide.narrow(0, cols + 2, cols)?);
            let (ao32, bo32) = (ao.to_dtype(DType::F32)?, bo.to_dtype(DType::F32)?);
            let wide_g = wide.to_device(&device)?;
            let (aog, bog) = (
                wide_g.narrow(0, 1, cols)?,
                wide_g.narrow(0, cols + 2, cols)?,
            );
            agree(
                &candle_nn::ops::rms_norm(&x32, &ao32, 1e-6)?,
                &candle_nn::ops::rms_norm(&xg, &aog, 1e-6)?,
                &format!("rms_norm, alpha at an offset {what}"),
            )?;
            agree(
                &candle_nn::ops::layer_norm(&x32, &ao32, &bo32, 1e-5)?,
                &candle_nn::ops::layer_norm(&xg, &aog, &bog, 1e-5)?,
                &format!("layer_norm, alpha and beta at offsets {what}"),
            )?;
            // A row of a larger tensor, at an offset.
            agree(
                &candle_nn::ops::softmax_last_dim(&x32.narrow(0, 1, 2)?)?,
                &candle_nn::ops::softmax_last_dim(&xg.narrow(0, 1, 2)?)?,
                &format!("softmax of rows at an offset {what}"),
            )?;
        }
    }
    assert_eq!(counts(), before);
    Ok(())
}

#[test]
fn rotary_embeddings_agree() -> Result<()> {
    let _serial = serial();
    let device = vulkan_test_device()?;
    let before = counts();
    let (b, h, t, d) = (2, 3, 7, 16);
    let x = pseudo_random(&[b, h, t, d], 1, 2.)?;
    let cos = pseudo_random(&[t, d / 2], 2, 1.)?;
    let sin = pseudo_random(&[t, d / 2], 3, 1.)?;
    let cos3 = pseudo_random(&[b, t, d / 2], 4, 1.)?;
    let sin3 = pseudo_random(&[b, t, d / 2], 5, 1.)?;
    for dtype in [DType::F32, DType::F16, DType::BF16] {
        let c = |t: &Tensor| t.to_dtype(dtype);
        let (x, cos, sin, cos3, sin3) = (c(&x)?, c(&cos)?, c(&sin)?, c(&cos3)?, c(&sin3)?);
        let f = |t: &Tensor| t.to_dtype(DType::F32);
        let g = |t: &Tensor| t.to_device(&device);
        let xt = x.transpose(1, 2)?.contiguous()?;
        for (cs, sn, what) in [(&cos, &sin, "2d"), (&cos3, &sin3, "3d")] {
            use candle_nn::rotary_emb::{rope, rope_i, rope_thd};
            agree(
                &rope(&f(&x)?, &f(cs)?, &f(sn)?)?,
                &rope(&g(&x)?, &g(cs)?, &g(sn)?)?,
                &format!("rope, {what} cos"),
            )?;
            agree(
                &rope_i(&f(&x)?, &f(cs)?, &f(sn)?)?,
                &rope_i(&g(&x)?, &g(cs)?, &g(sn)?)?,
                &format!("rope_i, {what} cos"),
            )?;
            agree(
                &rope_thd(&f(&xt)?, &f(cs)?, &f(sn)?)?,
                &rope_thd(&g(&xt)?, &g(cs)?, &g(sn)?)?,
                &format!("rope_thd, {what} cos"),
            )?;
        }
        // cos and sin at an offset (a table of more positions, from position 2), and x at an
        // offset (the second sequence of a batch).
        use candle_nn::rotary_emb::{rope, rope_i, rope_thd};
        let at_offset = |t: &Tensor| -> Result<Tensor> {
            let junk = Tensor::ones((2, t.dim(1)?), dtype, &Device::Cpu)?;
            Tensor::cat(&[&junk, t], 0)?.narrow(0, 2, t.dim(0)?)
        };
        let (cs, sn) = (at_offset(&cos)?, at_offset(&sin)?);
        let (cs_g, sn_g) = (g(&cs)?, g(&sn)?);
        assert!(cs_g.layout().start_offset() > 0 && cs_g.is_contiguous());
        let x1 = x.narrow(0, 1, 1)?;
        let x1g = g(&x)?.narrow(0, 1, 1)?;
        assert!(x1g.layout().start_offset() > 0);
        agree(
            &rope(&f(&x1)?, &f(&cs)?, &f(&sn)?)?,
            &rope(&x1g, &cs_g, &sn_g)?,
            "rope, x, cos and sin at offsets",
        )?;
        agree(
            &rope_i(&f(&x1)?, &f(&cs)?, &f(&sn)?)?,
            &rope_i(&x1g, &cs_g, &sn_g)?,
            "rope_i, x, cos and sin at offsets",
        )?;
        let xt1 = xt.narrow(0, 1, 1)?;
        agree(
            &rope_thd(&f(&xt1)?, &f(&cs)?, &f(&sn)?)?,
            &rope_thd(&g(&xt)?.narrow(0, 1, 1)?, &cs_g, &sn_g)?,
            "rope_thd, x, cos and sin at offsets",
        )?;
    }
    assert_eq!(counts(), before);
    Ok(())
}

#[test]
fn sigmoid_agrees() -> Result<()> {
    let _serial = serial();
    let device = vulkan_test_device()?;
    let before = counts();
    let x = pseudo_random(&[6, 40], 7, 30.)?;
    for dtype in [DType::F32, DType::F16, DType::BF16] {
        let x = x.to_dtype(dtype)?;
        let xg = x.to_device(&device)?;
        let x32 = x.to_dtype(DType::F32)?;
        agree(
            &candle_nn::ops::sigmoid(&x32)?,
            &candle_nn::ops::sigmoid(&xg)?,
            "sigmoid",
        )?;
        // Strided: a transposed view.
        agree(
            &candle_nn::ops::sigmoid(&x32.t()?)?,
            &candle_nn::ops::sigmoid(&xg.t()?)?,
            "sigmoid of a transposed view",
        )?;
    }
    assert_eq!(counts(), before);
    Ok(())
}

/// A case the kernels do not cover runs on the CPU, counted: softmax over f64.
#[test]
fn uncovered_cases_fall_back() -> Result<()> {
    let _serial = serial();
    let device = vulkan_test_device()?;
    let x = pseudo_random(&[3, 5], 9, 1.)?.to_dtype(DType::F64)?;
    let before = vulkan::fallback_count("softmax-last-dim");
    agree(
        &candle_nn::ops::softmax_last_dim(&x)?,
        &candle_nn::ops::softmax_last_dim(&x.to_device(&device)?)?,
        "softmax of f64",
    )?;
    assert!(vulkan::fallback_count("softmax-last-dim") > before);
    Ok(())
}

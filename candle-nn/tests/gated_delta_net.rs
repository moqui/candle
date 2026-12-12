use candle::{DType, Device, Result, Tensor};
use candle_nn::gated_delta_net::{gated_delta_net, GatedDeltaNetConfig};

const HK: usize = 2;
const HV: usize = 4;

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// The rule a scalar at a time, written from the formulas in the module doc.
#[allow(clippy::too_many_arguments)]
fn reference<const D: usize, const T: usize>(
    qkv: &[f32],
    ba: &[f32],
    z: &[f32],
    dt_bias: &[f32],
    a: &[f32],
    norm: &[f32],
    state: &[f32],
    eps: f32,
    scale: f32,
) -> (Vec<f32>, Vec<f32>) {
    let width = (2 * HK + HV) * D;
    let mut s = state.to_vec();
    let mut out = vec![0f32; T * HV * D];
    let l2 = |x: &[f32]| -> Vec<f32> {
        let n = (x.iter().map(|v| v * v).sum::<f32>() + eps).sqrt();
        x.iter().map(|v| v / n).collect()
    };
    for t in 0..T {
        let row = &qkv[t * width..(t + 1) * width];
        for h in 0..HV {
            let kh = h % HK;
            let q = l2(&row[kh * D..(kh + 1) * D]);
            let k = l2(&row[HK * D + kh * D..HK * D + (kh + 1) * D]);
            let v = &row[2 * HK * D + h * D..2 * HK * D + (h + 1) * D];
            let beta = sigmoid(ba[t * 2 * HV + h]);
            let x = ba[t * 2 * HV + HV + h] + dt_bias[h];
            let decay = ((1.0 + x.exp()).ln() * a[h]).exp();
            let st = &mut s[h * D * D..(h + 1) * D * D];
            for e in st.iter_mut() {
                *e *= decay;
            }
            let delta: Vec<f32> = (0..D)
                .map(|j| (v[j] - (0..D).map(|i| st[i * D + j] * k[i]).sum::<f32>()) * beta)
                .collect();
            for i in 0..D {
                for j in 0..D {
                    st[i * D + j] += k[i] * delta[j];
                }
            }
            let o: Vec<f32> = (0..D)
                .map(|j| (0..D).map(|i| st[i * D + j] * q[i]).sum::<f32>() * scale)
                .collect();
            let rms = (o.iter().map(|v| v * v).sum::<f32>() / D as f32 + eps).sqrt();
            for j in 0..D {
                out[(t * HV + h) * D + j] =
                    o[j] / rms * norm[j] * sigmoid(z[t * HV * D + h * D + j]);
            }
        }
    }
    (out, s)
}

fn run<const D: usize, const T: usize>(device: &Device) -> Result<()> {
    let cpu = &Device::Cpu;
    let r = |shape: &[usize], scale: f64| -> Result<Tensor> {
        (Tensor::randn(0f32, 1.0, shape, cpu)? * scale)?.to_dtype(candle::DType::F32)
    };
    let qkv = r(&[T, (2 * HK + HV) * D], 1.0)?;
    let ba = r(&[T, 2 * HV], 1.0)?;
    let z = r(&[T, HV * D], 1.0)?;
    let dt_bias = r(&[HV], 1.0)?;
    let a = (r(&[HV], 1.0)?.abs()? * -1.0)?;
    let norm = r(&[D], 1.0)?;
    let state = r(&[HV, D, D], 0.1)?;
    let cfg = GatedDeltaNetConfig {
        k_heads: HK,
        v_heads: HV,
        head_dim: D,
        eps: 1e-6,
        scale: 1.0 / (D as f32).sqrt(),
        gate_silu: false,
    };
    let v = |t: &Tensor| t.flatten_all().unwrap().to_vec1::<f32>().unwrap();
    let (want_out, want_state) = reference::<D, T>(
        &v(&qkv),
        &v(&ba),
        &v(&z),
        &v(&dt_bias),
        &v(&a),
        &v(&norm),
        &v(&state),
        cfg.eps,
        cfg.scale,
    );
    let on = |t: &Tensor| t.to_device(device).unwrap();
    // Whole, then in two runs that carry the state.
    let (out, new_state) = gated_delta_net(
        &on(&qkv),
        &on(&ba),
        &on(&z),
        &on(&dt_bias),
        &on(&a),
        &on(&norm),
        &on(&state),
        cfg,
    )?;
    let close = |got: &[f32], want: &[f32], what: &str| {
        for (i, (g, w)) in got.iter().zip(want).enumerate() {
            assert!(
                (g - w).abs() <= 1e-4 * w.abs().max(1.0),
                "{what} {i}: {g} vs {w}"
            );
        }
    };
    close(&v(&out), &want_out, "out");
    close(&v(&new_state), &want_state, "state");
    let (o1, s1) = gated_delta_net(
        &on(&qkv.narrow(0, 0, T - 1)?),
        &on(&ba.narrow(0, 0, T - 1)?),
        &on(&z.narrow(0, 0, T - 1)?),
        &on(&dt_bias),
        &on(&a),
        &on(&norm),
        &on(&state),
        cfg,
    )?;
    let (o2, s2) = gated_delta_net(
        &on(&qkv.narrow(0, T - 1, 1)?),
        &on(&ba.narrow(0, T - 1, 1)?),
        &on(&z.narrow(0, T - 1, 1)?),
        &on(&dt_bias),
        &on(&a),
        &on(&norm),
        &s1,
        cfg,
    )?;
    close(
        &v(&Tensor::cat(&[o1, o2.clone()], 0)?),
        &want_out,
        "out in two runs",
    );
    close(&v(&s2), &want_state, "state in two runs");
    // On the CPU, the last token again with the state updated in place.
    if device.is_cpu() {
        let st = s1.force_contiguous()?;
        let o = candle_nn::gated_delta_net::gated_delta_net_in_place(
            &on(&qkv.narrow(0, T - 1, 1)?),
            &on(&ba.narrow(0, T - 1, 1)?),
            &on(&z.narrow(0, T - 1, 1)?),
            &on(&dt_bias),
            &on(&a),
            &on(&norm),
            &st,
            cfg,
        )?;
        close(&v(&o), &v(&o2), "out in place");
        close(&v(&st), &want_state, "state in place");
    }
    Ok(())
}

#[test]
fn gated_delta_net_cpu() -> Result<()> {
    // Heads of a whole number of the CPU's 32-column blocks, and of 4 and 16. Each run also checks the tokens as a
    // prompt and then a decode step's one.
    run::<64, 5>(&Device::Cpu)?;
    run::<12, 5>(&Device::Cpu)?;
    run::<48, 5>(&Device::Cpu)
}

#[cfg(feature = "cuda")]
#[test]
fn gated_delta_net_cuda() -> Result<()> {
    // Qwen4's heads of 128 and heads of 64; a run of several staged chunks of tokens and part of one.
    let dev = Device::new_cuda(0)?;
    run::<64, 5>(&dev)?;
    run::<128, 5>(&dev)?;
    run::<128, 70>(&dev)
}

#[cfg(feature = "metal")]
#[test]
fn gated_delta_net_metal() -> Result<()> {
    let dev = Device::new_metal(0)?;
    run::<64, 5>(&dev)?;
    run::<128, 5>(&dev)?;
    run::<128, 70>(&dev)
}

/// The Metal rule's time, as [`gated_delta_net_cpu_time`].
#[cfg(feature = "metal")]
#[test]
#[ignore = "a timing"]
fn gated_delta_net_metal_time() -> Result<()> {
    time(&Device::new_metal(0)?)
}

/// The CPU rule's time at Qwen4's shape for `GDN_T` tokens (512): `cargo test --release -p candle-nn --test gated_delta_net -- --ignored --nocapture`.
#[test]
#[ignore = "a timing"]
fn gated_delta_net_cpu_time() -> Result<()> {
    time(&Device::Cpu)
}

/// The CUDA rule's time, as [`gated_delta_net_cpu_time`].
#[cfg(feature = "cuda")]
#[test]
#[ignore = "a timing"]
fn gated_delta_net_cuda_time() -> Result<()> {
    time(&Device::new_cuda(0)?)
}

fn time(dev: &Device) -> Result<()> {
    let t = std::env::var("GDN_T")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(512);
    let (hk, hv, d) = (16, 32, 128);
    let qkv = Tensor::randn(0f32, 1.0, (t, (2 * hk + hv) * d), dev)?;
    let ba = Tensor::randn(0f32, 1.0, (t, 2 * hv), dev)?;
    let z = Tensor::randn(0f32, 1.0, (t, hv * d), dev)?;
    let (dt, a, norm) = (
        Tensor::randn(0f32, 1.0, hv, dev)?,
        (Tensor::randn(0f32, 1.0, hv, dev)?.abs()? * -1.0)?,
        Tensor::randn(0f32, 1.0, d, dev)?,
    );
    let state = Tensor::zeros((hv, d, d), DType::F32, dev)?;
    let cfg = GatedDeltaNetConfig {
        k_heads: hk,
        v_heads: hv,
        head_dim: d,
        eps: 1e-6,
        scale: 1.0 / (d as f32).sqrt(),
        gate_silu: false,
    };
    gated_delta_net(&qkv, &ba, &z, &dt, &a, &norm, &state, cfg)?;
    dev.synchronize()?;
    let runs = if dev.is_cpu() { 5 } else { 50 };
    let started = std::time::Instant::now();
    for _ in 0..runs {
        gated_delta_net(&qkv, &ba, &z, &dt, &a, &norm, &state, cfg)?;
    }
    dev.synchronize()?;
    println!(
        "gated_delta_net on {dev:?}, {t} tokens: {:.3} ms",
        started.elapsed().as_secs_f64() * 1e3 / runs as f64
    );
    Ok(())
}

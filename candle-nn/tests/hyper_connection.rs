use candle::{Device, Result, Tensor, D};
use candle_nn::hyper_connection::{hc_combine, hc_mix, hc_norm};

fn close(a: &Tensor, b: &Tensor, what: &str) -> Result<()> {
    let d = (a - b)?.abs()?.flatten_all()?.max(0)?.to_scalar::<f32>()?;
    assert!(d < 1e-4, "{what}: {d}");
    Ok(())
}

/// Each op against the same arithmetic in plain tensor operations, on `device`, for a decode step's few rows and a
/// prompt's many (which the CPU shares out on its pool).
fn run(device: &Device) -> Result<()> {
    for rows in [3, 37] {
        run_rows(device, rows)?;
    }
    Ok(())
}

fn run_rows(device: &Device, rows: usize) -> Result<()> {
    let (hc, d) = (4, 2048);
    let x = Tensor::randn(0f32, 1.0, (rows, hc, d), device)?;
    let w = Tensor::randn(0f32, 1.0, (hc, d), device)?;
    let eps = 1e-6;
    let want = x
        .broadcast_div(&(x.sqr()?.mean_keepdim(D::Minus1)? + eps as f64)?.sqrt()?)?
        .broadcast_mul(&w)?;
    close(&hc_norm(&x, &w, eps)?, &want, "hc_norm")?;

    let gate = Tensor::randn(0f32, 2.0, (rows, hc * d), device)?;
    let want = (x.clone() * candle_nn::ops::sigmoid(&gate.reshape((rows, hc, d))?)?)?.mean(1)?;
    close(&hc_mix(&x, &gate)?, &want, "hc_mix")?;

    let out = Tensor::randn(0f32, 1.0, (rows, d), device)?;
    let inject = Tensor::randn(0f32, 1.0, (rows, hc), device)?;
    let scale = 0.25;
    let wts = (candle_nn::ops::sigmoid(&(&inject * scale as f64)?)? * 2.0)?.unsqueeze(2)?;
    let want = (&x + out.unsqueeze(1)?.broadcast_mul(&wts)?)?;
    close(&hc_combine(&x, &out, &inject, scale)?, &want, "hc_combine")?;
    Ok(())
}

#[test]
fn hyper_connection_cpu() -> Result<()> {
    run(&Device::Cpu)
}

#[cfg(feature = "cuda")]
#[test]
fn hyper_connection_cuda() -> Result<()> {
    run(&Device::new_cuda(0)?)
}

#[cfg(feature = "metal")]
#[test]
fn hyper_connection_metal() -> Result<()> {
    run(&Device::new_metal(0)?)
}

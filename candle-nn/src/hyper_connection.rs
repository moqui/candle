//! Fused operations of hyper-connections, where the residual is `hc` parallel streams `(rows, hc, d)` in place of one
//! (Qwen4's gated residual; DeepSeek-style residual streams):
//!
//! - [`hc_norm`]: each stream RMS-normalized on its own and scaled by its own weight row, `w` `(hc, d)`;
//! - [`hc_mix`]: the streams mixed into one, `mean_s(xn * sigmoid(gate))`;
//! - [`hc_combine`]: a block's output added back to each stream by its weight, `res + out * 2 * sigmoid(inject * scale)`.
//!
//! On CUDA each is one launch (candle-kernels' `hyper.cu`); the CPU runs the same loops. All f32.

use rayon::prelude::*;

/// The fewest values an operation shares out on the CPU's pool: a decode step's few stay on the calling thread.
const PAR_FROM: usize = 1 << 16;
use candle::{CpuStorage, Layout, Result, Shape, Tensor};

fn cpu_slice<'a>(s: &'a CpuStorage, l: &Layout, what: &str) -> Result<&'a [f32]> {
    let (Some((o1, o2)), CpuStorage::F32(v)) = (l.contiguous_offsets(), s) else {
        candle::bail!("{what}: inputs must be contiguous f32")
    };
    Ok(&v[o1..o2])
}

#[cfg(feature = "cuda")]
fn cuda_view<'a>(
    s: &'a candle::CudaStorage,
    l: &Layout,
    what: &str,
) -> Result<candle::cuda_backend::cudarc::driver::CudaView<'a, f32>> {
    let Some((o1, o2)) = l.contiguous_offsets() else {
        candle::bail!("{what}: inputs must be contiguous")
    };
    Ok(s.as_cuda_slice::<f32>()?.slice(o1..o2))
}

#[cfg(feature = "cuda")]
fn grid_1d(n: usize) -> candle::cuda_backend::cudarc::driver::LaunchConfig {
    candle::cuda_backend::cudarc::driver::LaunchConfig {
        grid_dim: (n.div_ceil(256) as u32, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    }
}

/// Each stream of `x` `(rows, hc, d)` RMS-normalized over `d` and scaled by its row of `w` `(hc, d)`.
pub fn hc_norm(x: &Tensor, w: &Tensor, eps: f32) -> Result<Tensor> {
    let (_, hc, d) = x.dims3()?;
    if w.dims2()? != (hc, d) {
        candle::bail!(
            "hc_norm: weight {:?} for streams {:?}",
            w.shape(),
            x.shape()
        )
    }
    x.contiguous()?
        .apply_op2_no_bwd(&w.contiguous()?, &HcNorm { eps })
}

struct HcNorm {
    eps: f32,
}

impl candle::CustomOp2 for HcNorm {
    fn name(&self) -> &'static str {
        "hc-norm"
    }

    fn cpu_fwd(
        &self,
        s1: &CpuStorage,
        l1: &Layout,
        s2: &CpuStorage,
        l2: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        let (x, w) = (cpu_slice(s1, l1, "hc_norm")?, cpu_slice(s2, l2, "hc_norm")?);
        let (_, hc, d) = l1.shape().dims3()?;
        let mut y = vec![0f32; x.len()];
        let eps = self.eps;
        let row = |rs: usize, (xr, yr): (&[f32], &mut [f32])| {
            let ws = &w[(rs % hc) * d..(rs % hc + 1) * d];
            let inv = 1.0 / (xr.iter().map(|v| v * v).sum::<f32>() / d as f32 + eps).sqrt();
            for ((y, x), w) in yr.iter_mut().zip(xr).zip(ws) {
                *y = x * inv * w;
            }
        };
        if x.len() < PAR_FROM {
            x.chunks_exact(d)
                .zip(y.chunks_exact_mut(d))
                .enumerate()
                .for_each(|(rs, p)| row(rs, p));
        } else {
            x.par_chunks_exact(d)
                .zip(y.par_chunks_exact_mut(d))
                .enumerate()
                .for_each(|(rs, p)| row(rs, p));
        }
        Ok((CpuStorage::F32(y), l1.shape().clone()))
    }

    #[cfg(feature = "metal")]
    fn metal_fwd(
        &self,
        s1: &candle::MetalStorage,
        l1: &Layout,
        s2: &candle::MetalStorage,
        l2: &Layout,
    ) -> Result<(candle::MetalStorage, Shape)> {
        use crate::metal::{self, FusedArg};
        use candle::backend::BackendStorage;
        use candle::DType;
        let (rows, hc, d) = l1.shape().dims3()?;
        let dev = s1.device();
        let n = rows * hc * d;
        let y = metal::output(dev, n, DType::F32, "hc_norm")?;
        let (grid, sums) = metal::rows_grid(rows * hc);
        metal::run(
            dev,
            "hc_norm_f32",
            &[
                metal::f32_input(s1, l1, "hc_norm")?,
                metal::f32_input(s2, l2, "hc_norm")?,
                FusedArg::Out(&y, 0),
                FusedArg::I32(hc as i32),
                FusedArg::I32(d as i32),
                FusedArg::F32(self.eps),
            ],
            &sums,
            grid,
        )?;
        Ok((metal::storage(y, dev, n, DType::F32), l1.shape().clone()))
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
        let (rows, hc, d) = l1.shape().dims3()?;
        let dev = s1.device.clone();
        let (x, w) = (cuda_view(s1, l1, "hc_norm")?, cuda_view(s2, l2, "hc_norm")?);
        // SAFETY: the kernel writes every element.
        let y = unsafe { dev.alloc::<f32>(rows * hc * d)? };
        let func = dev.get_or_load_func("hc_norm_f32", &kernels::HYPER)?;
        let block = d.next_multiple_of(32).min(1024) as u32;
        let cfg = LaunchConfig {
            grid_dim: ((rows * hc) as u32, 1, 1),
            block_dim: (block, 1, 1),
            shared_mem_bytes: 0,
        };
        let (hc_i, d_i) = (hc as i32, d as i32);
        let mut b = func.builder();
        b.arg(&x);
        b.arg(&w);
        b.arg(&y);
        b.arg(&hc_i);
        b.arg(&d_i);
        b.arg(&self.eps);
        // SAFETY: ffi; sizes from the checked shapes.
        unsafe { b.launch(cfg) }.w()?;
        drop(b);
        Ok((
            candle::CudaStorage::wrap_cuda_slice(y, dev),
            l1.shape().clone(),
        ))
    }
}

/// `mean_s(xn * sigmoid(gate))`: the streams `xn` `(rows, hc, d)` gated by `gate` (the same shape, or `(rows, hc *
/// d)`) and averaged, `(rows, d)`.
pub fn hc_mix(xn: &Tensor, gate: &Tensor) -> Result<Tensor> {
    let (rows, hc, d) = xn.dims3()?;
    if gate.elem_count() != rows * hc * d {
        candle::bail!(
            "hc_mix: gate {:?} for streams {:?}",
            gate.shape(),
            xn.shape()
        )
    }
    let gate = gate.reshape((rows, hc, d))?;
    xn.contiguous()?
        .apply_op2_no_bwd(&gate.contiguous()?, &HcMix)
}

struct HcMix;

impl candle::CustomOp2 for HcMix {
    fn name(&self) -> &'static str {
        "hc-mix"
    }

    fn cpu_fwd(
        &self,
        s1: &CpuStorage,
        l1: &Layout,
        s2: &CpuStorage,
        l2: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        let (xn, gate) = (cpu_slice(s1, l1, "hc_mix")?, cpu_slice(s2, l2, "hc_mix")?);
        let (rows, hc, d) = l1.shape().dims3()?;
        let mut y = vec![0f32; rows * d];
        let row = |r: usize, yr: &mut [f32]| {
            for s in 0..hc {
                let at = (r * hc + s) * d;
                for ((y, x), g) in yr.iter_mut().zip(&xn[at..at + d]).zip(&gate[at..at + d]) {
                    *y += x / (1.0 + (-g).exp());
                }
            }
            for v in yr.iter_mut() {
                *v /= hc as f32;
            }
        };
        if xn.len() < PAR_FROM {
            y.chunks_exact_mut(d)
                .enumerate()
                .for_each(|(r, yr)| row(r, yr));
        } else {
            y.par_chunks_exact_mut(d)
                .enumerate()
                .for_each(|(r, yr)| row(r, yr));
        }
        Ok((CpuStorage::F32(y), Shape::from((rows, d))))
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
        use candle::DType;
        let (rows, hc, d) = l1.shape().dims3()?;
        let dev = s1.device();
        let y = metal::output(dev, rows * d, DType::F32, "hc_mix")?;
        metal::run(
            dev,
            "hc_mix_f32",
            &[
                metal::f32_input(s1, l1, "hc_mix")?,
                metal::f32_input(s2, l2, "hc_mix")?,
                FusedArg::Out(&y, 0),
                FusedArg::I32(hc as i32),
                FusedArg::I32(d as i32),
            ],
            &[],
            FusedGrid::Threads([d, rows, 1]),
        )?;
        Ok((
            metal::storage(y, dev, rows * d, DType::F32),
            Shape::from((rows, d)),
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
        let (rows, hc, d) = l1.shape().dims3()?;
        let dev = s1.device.clone();
        let (xn, gate) = (cuda_view(s1, l1, "hc_mix")?, cuda_view(s2, l2, "hc_mix")?);
        // SAFETY: the kernel writes every element.
        let y = unsafe { dev.alloc::<f32>(rows * d)? };
        let func = dev.get_or_load_func("hc_mix_f32", &kernels::HYPER)?;
        let (rows_i, hc_i, d_i) = (rows as i32, hc as i32, d as i32);
        let mut b = func.builder();
        b.arg(&xn);
        b.arg(&gate);
        b.arg(&y);
        b.arg(&rows_i);
        b.arg(&hc_i);
        b.arg(&d_i);
        // SAFETY: ffi; sizes from the checked shapes.
        unsafe { b.launch(grid_1d(rows * d)) }.w()?;
        drop(b);
        Ok((
            candle::CudaStorage::wrap_cuda_slice(y, dev),
            Shape::from((rows, d)),
        ))
    }
}

/// `res + out * 2 * sigmoid(inject * scale)`: a block's output `out` `(rows, d)` added to each stream of `res` `(rows,
/// hc, d)` with that stream's weight from `inject` `(rows, hc)`.
pub fn hc_combine(res: &Tensor, out: &Tensor, inject: &Tensor, scale: f32) -> Result<Tensor> {
    let (rows, hc, d) = res.dims3()?;
    if out.dims2()? != (rows, d) || inject.dims2()? != (rows, hc) {
        candle::bail!(
            "hc_combine: out {:?} and inject {:?} for streams {:?}",
            out.shape(),
            inject.shape(),
            res.shape()
        )
    }
    res.contiguous()?.apply_op3_no_bwd(
        &out.contiguous()?,
        &inject.contiguous()?,
        &HcCombine { scale },
    )
}

struct HcCombine {
    scale: f32,
}

impl candle::CustomOp3 for HcCombine {
    fn name(&self) -> &'static str {
        "hc-combine"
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
        let res = cpu_slice(s1, l1, "hc_combine")?;
        let out = cpu_slice(s2, l2, "hc_combine")?;
        let inject = cpu_slice(s3, l3, "hc_combine")?;
        let (_, hc, d) = l1.shape().dims3()?;
        let mut y = res.to_vec();
        let scale = self.scale;
        let row = |rs: usize, yr: &mut [f32]| {
            let w = 2.0 / (1.0 + (-inject[rs] * scale).exp());
            let o = &out[(rs / hc) * d..(rs / hc + 1) * d];
            for (y, o) in yr.iter_mut().zip(o) {
                *y += o * w;
            }
        };
        if y.len() < PAR_FROM {
            y.chunks_exact_mut(d)
                .enumerate()
                .for_each(|(rs, yr)| row(rs, yr));
        } else {
            y.par_chunks_exact_mut(d)
                .enumerate()
                .for_each(|(rs, yr)| row(rs, yr));
        }
        Ok((CpuStorage::F32(y), l1.shape().clone()))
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
        use candle::DType;
        let (rows, hc, d) = l1.shape().dims3()?;
        let dev = s1.device();
        let n = rows * hc * d;
        let y = metal::output(dev, n, DType::F32, "hc_combine")?;
        metal::run(
            dev,
            "hc_combine_f32",
            &[
                metal::f32_input(s1, l1, "hc_combine")?,
                metal::f32_input(s2, l2, "hc_combine")?,
                metal::f32_input(s3, l3, "hc_combine")?,
                FusedArg::Out(&y, 0),
                FusedArg::I32(hc as i32),
                FusedArg::I32(d as i32),
                FusedArg::F32(self.scale),
            ],
            &[],
            FusedGrid::Threads([d, rows * hc, 1]),
        )?;
        Ok((metal::storage(y, dev, n, DType::F32), l1.shape().clone()))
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
        let (rows, hc, d) = l1.shape().dims3()?;
        let dev = s1.device.clone();
        let res = cuda_view(s1, l1, "hc_combine")?;
        let out = cuda_view(s2, l2, "hc_combine")?;
        let inject = cuda_view(s3, l3, "hc_combine")?;
        // SAFETY: the kernel writes every element.
        let y = unsafe { dev.alloc::<f32>(rows * hc * d)? };
        let func = dev.get_or_load_func("hc_combine_f32", &kernels::HYPER)?;
        let (rows_i, hc_i, d_i) = (rows as i32, hc as i32, d as i32);
        let mut b = func.builder();
        b.arg(&res);
        b.arg(&out);
        b.arg(&inject);
        b.arg(&y);
        b.arg(&rows_i);
        b.arg(&hc_i);
        b.arg(&d_i);
        b.arg(&self.scale);
        // SAFETY: ffi; sizes from the checked shapes.
        unsafe { b.launch(grid_1d(rows * hc * d)) }.w()?;
        drop(b);
        Ok((
            candle::CudaStorage::wrap_cuda_slice(y, dev),
            l1.shape().clone(),
        ))
    }
}

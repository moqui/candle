//! Tests of the Vulkan backend itself: which ops run natively and which fall back to the CPU, casts
//! and strided copies against the CPU's results, command batching and buffer lifetimes, and large
//! dispatches. They run on the device `CANDLE_VULKAN_DEVICE` names (an ordinal of
//! `candle_core::vulkan::list_devices`), else the first.
#![cfg(feature = "vulkan")]

use candle_core::{test_utils::vulkan_test_device, vulkan, DType, Device, IndexOp, Result, Tensor};

fn dev() -> Result<Device> {
    vulkan_test_device()
}

/// The same op on the CPU and on the device, compared after a cast to f64 (exactly, or within
/// `tol`).
fn agree(cpu: &Tensor, gpu: &Tensor, tol: f64) -> Result<()> {
    assert_eq!(cpu.dims(), gpu.dims());
    assert_eq!(cpu.dtype(), gpu.dtype());
    let c = cpu.to_dtype(DType::F64)?.flatten_all()?.to_vec1::<f64>()?;
    let g = gpu
        .to_device(&Device::Cpu)?
        .to_dtype(DType::F64)?
        .flatten_all()?
        .to_vec1::<f64>()?;
    for (i, (a, b)) in c.iter().zip(&g).enumerate() {
        let same = (a.is_nan() && b.is_nan()) || a == b || (a - b).abs() <= tol * a.abs().max(1.0);
        assert!(
            same,
            "element {i}: cpu {a}, vulkan {b} (dims {:?})",
            cpu.dims()
        );
    }
    Ok(())
}

#[test]
fn lists_devices() -> Result<()> {
    let devices = vulkan::list_devices()?;
    assert!(!devices.is_empty());
    for d in &devices {
        println!("vulkan device {d:?}");
    }
    for (i, d) in devices.iter().enumerate() {
        assert_eq!(d.ordinal, i);
        assert!(!d.name.is_empty());
    }
    // Discrete GPUs first, software devices last.
    let ranks: Vec<u32> = devices
        .iter()
        .map(|d| match d.device_type {
            vulkan::VulkanDeviceType::DiscreteGpu => 0,
            vulkan::VulkanDeviceType::IntegratedGpu => 1,
            vulkan::VulkanDeviceType::VirtualGpu => 2,
            vulkan::VulkanDeviceType::Other => 3,
            vulkan::VulkanDeviceType::Cpu => 4,
        })
        .collect();
    assert!(ranks.windows(2).all(|w| w[0] <= w[1]), "{devices:?}");
    let device = dev()?;
    let info = device.as_vulkan_device()?.info();
    assert_eq!(
        device.location(),
        candle_core::DeviceLocation::Vulkan {
            gpu_id: info.ordinal
        }
    );
    assert!(Device::new_vulkan(info.ordinal)?.same_device(&device));
    Ok(())
}

/// Ops with kernels run on the device: their fallback counters do not move (other tests in this
/// binary use other op names, so the counters are this test's).
#[test]
fn dense_ops_run_natively() -> Result<()> {
    let device = dev()?;
    let watched = [
        "exp",
        "log",
        "sin",
        "cos",
        "abs",
        "neg",
        "recip",
        "sqr",
        "sqrt",
        "gelu",
        "gelu_erf",
        "erf",
        "relu",
        "silu",
        "tanh",
        "floor",
        "ceil",
        "round",
        "sign",
        "affine",
        "elu",
        "powf",
        "add",
        "sub",
        "mul",
        "div",
        "minimum",
        "maximum",
        "cmp",
        "where_cond",
        "sum",
        "min",
        "max",
        "argmin",
        "argmax",
        "index_select",
        "gather",
        "to_dtype",
        "copy_strided_src",
        "copy2d",
        "const_set",
    ];
    let before: Vec<u64> = watched
        .iter()
        .map(|op| vulkan::fallback_count(op))
        .collect();

    let cpu = Tensor::arange(-12f32, 12., &Device::Cpu)?
        .affine(0.25, 0.)?
        .reshape((4, 6))?;
    for dtype in [DType::F32, DType::F16, DType::BF16] {
        let c = cpu.to_dtype(dtype)?;
        let g = c.to_device(&device)?;
        let tol = if dtype == DType::F32 { 1e-5 } else { 1e-2 };
        let pos_c = (c.abs()? + 0.5)?;
        let pos_g = (g.abs()? + 0.5)?;
        agree(&c.exp()?, &g.exp()?, tol)?;
        agree(&pos_c.log()?, &pos_g.log()?, tol)?;
        agree(&c.sin()?, &g.sin()?, tol)?;
        agree(&c.cos()?, &g.cos()?, tol)?;
        agree(&c.neg()?, &g.neg()?, 0.)?;
        agree(&pos_c.recip()?, &pos_g.recip()?, tol)?;
        agree(&c.sqr()?, &g.sqr()?, tol)?;
        agree(&pos_c.sqrt()?, &pos_g.sqrt()?, tol)?;
        agree(&c.gelu()?, &g.gelu()?, 1e-2)?;
        agree(&c.gelu_erf()?, &g.gelu_erf()?, 1e-2)?;
        agree(&c.erf()?, &g.erf()?, 1e-2)?;
        agree(&c.relu()?, &g.relu()?, 0.)?;
        agree(&c.silu()?, &g.silu()?, tol)?;
        agree(&c.tanh()?, &g.tanh()?, tol)?;
        agree(&c.floor()?, &g.floor()?, 0.)?;
        agree(&c.ceil()?, &g.ceil()?, 0.)?;
        agree(&c.round()?, &g.round()?, 0.)?;
        agree(&c.sign()?, &g.sign()?, 0.)?;
        agree(&c.affine(1.5, -2.)?, &g.affine(1.5, -2.)?, tol)?;
        agree(&c.elu(0.7)?, &g.elu(0.7)?, tol)?;
        agree(&pos_c.powf(1.7)?, &pos_g.powf(1.7)?, tol)?;
        // Binary ops, broadcast along either side, and through a transposed (strided) operand.
        let row_c = c.i(1)?;
        let row_g = g.i(1)?;
        agree(&c.broadcast_add(&row_c)?, &g.broadcast_add(&row_g)?, tol)?;
        agree(&c.broadcast_sub(&row_c)?, &g.broadcast_sub(&row_g)?, tol)?;
        agree(&c.broadcast_mul(&row_c)?, &g.broadcast_mul(&row_g)?, tol)?;
        agree(
            &pos_c.broadcast_div(&pos_c.i(2)?)?,
            &pos_g.broadcast_div(&pos_g.i(2)?)?,
            tol,
        )?;
        let ct = c.reshape((6, 4))?.t()?;
        let gt = g.reshape((6, 4))?.t()?;
        agree(&c.minimum(&ct)?, &g.minimum(&gt)?, 0.)?;
        agree(&c.maximum(&ct)?, &g.maximum(&gt)?, 0.)?;
        agree(&c.ge(&ct)?, &g.ge(&gt)?, 0.)?;
        agree(
            &c.lt(&row_c.broadcast_as((4, 6))?)?,
            &g.lt(&row_g.broadcast_as((4, 6))?)?,
            0.,
        )?;
        let mask_c = c.gt(0.)?;
        let mask_g = g.gt(0.)?;
        agree(
            &mask_c.where_cond(&c, &ct)?,
            &mask_g.where_cond(&g, &gt)?,
            0.,
        )?;
        for d in [0, 1] {
            agree(&c.sum_keepdim(d)?, &g.sum_keepdim(d)?, tol)?;
            agree(&c.min_keepdim(d)?, &g.min_keepdim(d)?, 0.)?;
            agree(&c.max_keepdim(d)?, &g.max_keepdim(d)?, 0.)?;
            agree(&c.argmin_keepdim(d)?, &g.argmin_keepdim(d)?, 0.)?;
            agree(&c.argmax_keepdim(d)?, &g.argmax_keepdim(d)?, 0.)?;
        }
        agree(&ct.sum_keepdim(1)?, &gt.sum_keepdim(1)?, tol)?;
        let ids_c = Tensor::new(&[3u32, 0, 2, 2], &Device::Cpu)?;
        let ids_g = ids_c.to_device(&device)?;
        agree(&c.index_select(&ids_c, 0)?, &g.index_select(&ids_g, 0)?, 0.)?;
        agree(&c.index_select(&ids_c, 1)?, &g.index_select(&ids_g, 1)?, 0.)?;
        let gids_c = Tensor::new(&[[0u32, 5], [1, 1], [4, 2], [3, 0]], &Device::Cpu)?;
        let gids_g = gids_c.to_device(&device)?;
        agree(&c.gather(&gids_c, 1)?, &g.gather(&gids_g, 1)?, 0.)?;
        agree(
            &Tensor::cat(&[&c, &ct], 1)?,
            &Tensor::cat(&[&g, &gt], 1)?,
            0.,
        )?;
        agree(&Tensor::cat(&[&c, &c], 0)?, &Tensor::cat(&[&g, &g], 0)?, 0.)?;
    }
    // The integer kinds.
    for dtype in [DType::U8, DType::U32, DType::I64] {
        // Small values, so that no product or sum overflows u8 (the CPU checks in debug builds).
        let values: Vec<u32> = (0..24).map(|v| (v * 7) % 15).collect();
        let c = Tensor::from_vec(values, (4, 6), &Device::Cpu)?.to_dtype(dtype)?;
        let g = c.to_device(&device)?;
        let ct = c.reshape((6, 4))?.t()?;
        let gt = g.reshape((6, 4))?.t()?;
        agree(&(&c + &ct)?, &(&g + &gt)?, 0.)?;
        agree(&(&c * &ct)?, &(&g * &gt)?, 0.)?;
        agree(&c.maximum(&ct)?, &g.maximum(&gt)?, 0.)?;
        agree(&c.eq(&ct)?, &g.eq(&gt)?, 0.)?;
        agree(&c.sum_keepdim(1)?, &g.sum_keepdim(1)?, 0.)?;
        agree(&ct.max_keepdim(0)?, &gt.max_keepdim(0)?, 0.)?;
        agree(&c.argmax_keepdim(1)?, &g.argmax_keepdim(1)?, 0.)?;
        agree(
            &c.gt(&ct)?.where_cond(&c, &ct)?,
            &g.gt(&gt)?.where_cond(&g, &gt)?,
            0.,
        )?;
    }
    // Fills.
    let z = Tensor::zeros((3, 5), DType::F16, &device)?;
    agree(&Tensor::zeros((3, 5), DType::F16, &Device::Cpu)?, &z, 0.)?;
    let o = Tensor::ones((3, 5), DType::I64, &device)?;
    agree(&Tensor::ones((3, 5), DType::I64, &Device::Cpu)?, &o, 0.)?;
    let f = Tensor::full(2.5f32, (2, 3), &device)?;
    agree(&Tensor::full(2.5f32, (2, 3), &Device::Cpu)?, &f, 0.)?;
    // An empty sum.
    let e = Tensor::zeros((4, 0), DType::F32, &Device::Cpu)?;
    agree(
        &e.sum_keepdim(1)?,
        &e.to_device(&device)?.sum_keepdim(1)?,
        0.,
    )?;

    let after: Vec<u64> = watched
        .iter()
        .map(|op| vulkan::fallback_count(op))
        .collect();
    for ((op, b), a) in watched.iter().zip(&before).zip(&after) {
        assert_eq!(a, b, "{op} fell back to the CPU");
    }
    Ok(())
}

/// Ops without kernels run on the CPU, counted, with the CPU's results.
#[test]
fn ops_without_kernels_fall_back() -> Result<()> {
    let device = dev()?;
    let before = vulkan::fallback_count("matmul");
    let a_c = Tensor::arange(0f32, 12., &Device::Cpu)?.reshape((3, 4))?;
    let b_c = Tensor::arange(0f32, 8., &Device::Cpu)?.reshape((4, 2))?;
    let a = a_c.to_device(&device)?;
    let b = b_c.to_device(&device)?;
    let m = a.matmul(&b)?;
    assert!(m.device().same_device(&device));
    agree(&a_c.matmul(&b_c)?, &m, 0.)?;
    assert!(vulkan::fallback_count("matmul") > before);
    assert!(vulkan::fallback_counts()
        .iter()
        .any(|(op, n)| *op == "matmul" && *n > 0));

    // A custom op with no Vulkan forward runs its CPU forward.
    let before = vulkan::fallback_count("conv1d");
    let x_c = Tensor::arange(0f32, 10., &Device::Cpu)?.reshape((1, 1, 10))?;
    let k_c = Tensor::new(&[[[1f32, -1., 0.5]]], &Device::Cpu)?;
    let y = x_c
        .to_device(&device)?
        .conv1d(&k_c.to_device(&device)?, 0, 1, 1, 1)?;
    agree(&x_c.conv1d(&k_c, 0, 1, 1, 1)?, &y, 1e-6)?;
    assert!(vulkan::fallback_count("conv1d") > before);

    // An f64 product falls back; an f64 copy does not need to (it only moves 64-bit elements).
    let d = a_c.to_dtype(DType::F64)?.to_device(&device)?;
    agree(
        &a_c.to_dtype(DType::F64)?.t()?.contiguous()?,
        &d.t()?.contiguous()?,
        0.,
    )?;
    let d_c = a_c.to_dtype(DType::F64)?;
    agree(&d_c.matmul(&d_c.t()?)?, &d.matmul(&d.t()?)?, 0.)?;
    Ok(())
}

#[test]
fn casts_agree_with_the_cpu() -> Result<()> {
    let device = dev()?;
    let values = [
        0f32,
        -0.,
        1.,
        -1.5,
        0.1,
        65504.,
        70000.,
        -70000.,
        1e-5,
        6e-8,
        3e-8,
        // Halfway between two f16 values, rounding to the even one: down, then up.
        1. + 1. / 2048.,
        1. + 3. / 2048.,
        // Halfway between two bf16 values.
        1. + 1. / 256.,
        1. + 3. / 256.,
        255.4,
        256.,
        -3.7,
        3.9e9,
        5e9,
        -5e9,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        1e38,
        f32::MIN_POSITIVE,
    ];
    let c = Tensor::new(&values, &Device::Cpu)?;
    let g = c.to_device(&device)?;
    for to in [
        DType::F16,
        DType::BF16,
        DType::U8,
        DType::U32,
        DType::I64,
        DType::F32,
    ] {
        agree(&c.to_dtype(to)?, &g.to_dtype(to)?, 0.)?;
        // And back from each to every kind.
        let c2 = c.to_dtype(to)?;
        let g2 = g.to_dtype(to)?;
        for back in [
            DType::F32,
            DType::F16,
            DType::BF16,
            DType::U8,
            DType::U32,
            DType::I64,
        ] {
            agree(&c2.to_dtype(back)?, &g2.to_dtype(back)?, 0.)?;
        }
    }
    // Integer narrowing wraps, as Rust's `as`.
    let big = Tensor::new(&[300u32, 65535, 4_000_000_000, 7], &Device::Cpu)?;
    agree(
        &big.to_dtype(DType::U8)?,
        &big.to_device(&device)?.to_dtype(DType::U8)?,
        0.,
    )?;
    let neg = Tensor::new(&[-1i64, -300, 1 << 40, 5], &Device::Cpu)?;
    let neg_g = neg.to_device(&device)?;
    agree(&neg.to_dtype(DType::U32)?, &neg_g.to_dtype(DType::U32)?, 0.)?;
    agree(&neg.to_dtype(DType::U8)?, &neg_g.to_dtype(DType::U8)?, 0.)?;
    agree(&neg.to_dtype(DType::F32)?, &neg_g.to_dtype(DType::F32)?, 0.)?;
    // Strided casts.
    let m = Tensor::arange(0f32, 30., &Device::Cpu)?.reshape((5, 6))?;
    let mg = m.to_device(&device)?;
    agree(
        &m.t()?.narrow(1, 1, 3)?.to_dtype(DType::BF16)?,
        &mg.t()?.narrow(1, 1, 3)?.to_dtype(DType::BF16)?,
        0.,
    )?;
    Ok(())
}

#[test]
fn strided_copies() -> Result<()> {
    let device = dev()?;
    // Copies move elements by size, so every dtype copies on the device, f64 and i32 included.
    let watched = ["copy_strided_src", "copy2d", "const_set"];
    let before: Vec<u64> = watched
        .iter()
        .map(|op| vulkan::fallback_count(op))
        .collect();
    for dtype in [
        DType::F32,
        DType::F16,
        DType::U8,
        DType::I64,
        DType::F64,
        DType::I32,
    ] {
        let c = Tensor::arange(0u32, 2 * 3 * 4 * 5, &Device::Cpu)?
            .reshape((2, 3, 4, 5))?
            .to_dtype(dtype)?;
        let g = c.to_device(&device)?;
        agree(
            &c.permute((3, 1, 0, 2))?.contiguous()?,
            &g.permute((3, 1, 0, 2))?.contiguous()?,
            0.,
        )?;
        agree(
            &c.narrow(2, 1, 2)?.contiguous()?,
            &g.narrow(2, 1, 2)?.contiguous()?,
            0.,
        )?;
        agree(
            &c.i((.., 1, .., 2..4))?.contiguous()?,
            &g.i((.., 1, .., 2..4))?.contiguous()?,
            0.,
        )?;
        // cat goes through copy2d along inner dimensions and copy_strided_src for strided parts.
        for dim in 0..4 {
            agree(
                &Tensor::cat(&[&c, &c.narrow(dim, 0, 1)?], dim)?,
                &Tensor::cat(&[&g, &g.narrow(dim, 0, 1)?], dim)?,
                0.,
            )?;
        }
        let ct = c.transpose(1, 3)?;
        let gt = g.transpose(1, 3)?;
        agree(
            &Tensor::cat(&[&ct, &ct], 2)?,
            &Tensor::cat(&[&gt, &gt], 2)?,
            0.,
        )?;
        // Broadcast (zero strides) to contiguous.
        let row = c.i((0, 0, 0))?;
        let row_g = g.i((0, 0, 0))?;
        agree(
            &row.broadcast_as((3, 5))?.contiguous()?,
            &row_g.broadcast_as((3, 5))?.contiguous()?,
            0.,
        )?;
    }
    // An in-place write into a view (slice_set).
    let c = Tensor::zeros((4, 5), DType::F32, &Device::Cpu)?;
    let g = Tensor::zeros((4, 5), DType::F32, &device)?;
    let src = Tensor::arange(0f32, 12., &Device::Cpu)?.reshape((4, 3))?;
    c.slice_set(&src, 1, 2)?;
    g.slice_set(&src.to_device(&device)?, 1, 2)?;
    agree(&c, &g, 0.)?;
    // Empty tensors copy to empty tensors.
    let e = Tensor::zeros((0, 3), DType::F32, &device)?;
    assert_eq!(e.t()?.contiguous()?.dims(), &[3, 0]);
    assert_eq!(Tensor::cat(&[&e, &e], 0)?.dims(), &[0, 3]);
    let after: Vec<u64> = watched
        .iter()
        .map(|op| vulkan::fallback_count(op))
        .collect();
    for ((op, b), a) in watched.iter().zip(&before).zip(&after) {
        assert_eq!(a, b, "{op} fell back to the CPU");
    }
    Ok(())
}

/// Many ops recorded without a sync point, with temporaries dropped while the work that reads them
/// is still pending: the batches submit as they fill, the buffers outlive their use, and the
/// results are right.
#[test]
fn batching_and_lifetimes() -> Result<()> {
    let device = dev()?;
    let mut c = Tensor::arange(0f32, 1000., &Device::Cpu)?.affine(1e-3, 0.)?;
    let mut g = c.to_device(&device)?;
    for i in 0..600 {
        // Each step makes and drops temporaries; 600 steps span several submissions.
        let k = (i % 7) as f64 * 0.01;
        c = ((c.affine(0.999, k)? * 0.5)? + 0.25)?.tanh()?;
        g = ((g.affine(0.999, k)? * 0.5)? + 0.25)?.tanh()?;
    }
    agree(&c, &g, 1e-4)?;
    // Allocations after the frees reuse memory without corrupting live tensors.
    let keep = Tensor::full(7f32, 4096, &device)?;
    for _ in 0..50 {
        let t = Tensor::ones(4096, DType::F32, &device)?;
        let u = (t * 3.)?;
        drop(u);
    }
    device.synchronize()?;
    assert_eq!(keep.sum_all()?.to_scalar::<f32>()?, 7. * 4096.);
    // A tensor read back while another thread records work on the same device.
    let handles: Vec<_> = (0..4)
        .map(|t| {
            let device = device.clone();
            std::thread::spawn(move || -> Result<f32> {
                let x = Tensor::full(t as f32, 1000, &device)?;
                let mut y = x.clone();
                for _ in 0..50 {
                    y = (y + 1.)?;
                }
                y.sum_all()?.to_scalar::<f32>()
            })
        })
        .collect();
    for (t, h) in handles.into_iter().enumerate() {
        assert_eq!(h.join().unwrap()?, (t as f32 + 50.) * 1000.);
    }
    Ok(())
}

/// More elements than one row of workgroups covers (past 65535 x 256), a dedicated memory block,
/// and an upload and download in several staging pieces.
#[test]
fn large_tensors() -> Result<()> {
    let device = dev()?;
    let n = 65535 * 256 + 1000;
    let c = Tensor::arange(0u32, n as u32, &Device::Cpu)?;
    let g = c.to_device(&device)?;
    agree(&c.max(0)?, &g.max(0)?, 0.)?;
    agree(&c.argmin(0)?, &g.argmin(0)?, 0.)?;
    let gf = g.to_dtype(DType::F32)?.affine(1e-6, 0.)?;
    let cf = c.to_dtype(DType::F32)?.affine(1e-6, 0.)?;
    agree(&cf.max(0)?, &gf.max(0)?, 0.)?;
    agree(&cf.argmax(0)?, &gf.argmax(0)?, 0.)?;
    let back = gf.to_device(&Device::Cpu)?;
    agree(&cf, &back, 0.)?;
    // A long reduction (a workgroup per output element).
    let r = Tensor::arange(0f32, 20000., &Device::Cpu)?.reshape((2, 10000))?;
    let rg = r.to_device(&device)?;
    agree(&r.sum_keepdim(1)?, &rg.sum_keepdim(1)?, 1e-4)?;
    agree(&r.max_keepdim(1)?, &rg.max_keepdim(1)?, 0.)?;
    agree(&r.argmin_keepdim(1)?, &rg.argmin_keepdim(1)?, 0.)?;
    agree(&r.t()?.sum_keepdim(0)?, &rg.t()?.sum_keepdim(0)?, 1e-4)?;
    Ok(())
}

#[test]
fn seeded_random_numbers_repeat() -> Result<()> {
    let device = dev()?;
    device.set_seed(42)?;
    let a = Tensor::randn(0f32, 1., 100, &device)?.to_vec1::<f32>()?;
    device.set_seed(42)?;
    let b = Tensor::randn(0f32, 1., 100, &device)?.to_vec1::<f32>()?;
    assert_eq!(a, b);
    let u = Tensor::rand(2f32, 3., 1000, &device)?.to_vec1::<f32>()?;
    assert!(u.iter().all(|v| (2. ..3.).contains(v)));
    Ok(())
}

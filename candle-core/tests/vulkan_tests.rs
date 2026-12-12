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
        if let Some(pci) = &d.pci_address {
            // domain:bus:device.function, as sysfs and lspci write it.
            let parts: Vec<&str> = pci.split([':', '.']).collect();
            assert_eq!(
                parts.iter().map(|p| p.len()).collect::<Vec<_>>(),
                [4, 2, 2, 1],
                "{pci}"
            );
        }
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
    // max_pool2d, an op of the backend without a kernel yet. (Products have kernels, and the
    // product tests check that none falls back, so this test leaves them alone.)
    let before = vulkan::fallback_count("max_pool2d");
    let a_c = Tensor::arange(0f64, 32., &Device::Cpu)?.reshape((1, 2, 4, 4))?;
    let a = a_c.to_device(&device)?;
    let p = a.max_pool2d(2)?;
    assert!(p.device().same_device(&device));
    agree(&a_c.max_pool2d(2)?, &p, 0.)?;
    assert!(vulkan::fallback_count("max_pool2d") > before);
    assert!(vulkan::fallback_counts()
        .iter()
        .any(|(op, n)| *op == "max_pool2d" && *n > 0));

    // So does conv1d, another op of the backend without a kernel yet.
    let before = vulkan::fallback_count("conv1d");
    let x_c = Tensor::arange(0f32, 10., &Device::Cpu)?.reshape((1, 1, 10))?;
    let k_c = Tensor::new(&[[[1f32, -1., 0.5]]], &Device::Cpu)?;
    let y = x_c
        .to_device(&device)?
        .conv1d(&k_c.to_device(&device)?, 0, 1, 1, 1)?;
    agree(&x_c.conv1d(&k_c, 0, 1, 1, 1)?, &y, 1e-6)?;
    assert!(vulkan::fallback_count("conv1d") > before);

    // An f64 copy does not need to fall back (it only moves 64-bit elements).
    let before = vulkan::fallback_count("copy_strided_src");
    let a_c = a_c.reshape((8, 4))?;
    let a = a.reshape((8, 4))?;
    agree(&a_c.t()?.contiguous()?, &a.t()?.contiguous()?, 0.)?;
    assert_eq!(vulkan::fallback_count("copy_strided_src"), before);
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

/// index_select and gather with each kind of id (u8, u32, i64), on 8-, 16-, 32- and 64-bit values.
#[test]
fn ids_of_every_kind() -> Result<()> {
    let device = dev()?;
    let before = [
        vulkan::fallback_count("index_select"),
        vulkan::fallback_count("gather"),
    ];
    let src = Tensor::arange(0u32, 24, &Device::Cpu)?.reshape((4, 6))?;
    let sel = Tensor::new(&[3u32, 0, 2, 2, 1], &Device::Cpu)?;
    let gat = Tensor::new(
        &[[0u32, 5, 1], [1, 1, 4], [4, 2, 0], [3, 0, 5]],
        &Device::Cpu,
    )?;
    for vdtype in [DType::U8, DType::F16, DType::F32, DType::I64] {
        let c = src.to_dtype(vdtype)?;
        let g = c.to_device(&device)?;
        for idtype in [DType::U8, DType::U32, DType::I64] {
            let sc = sel.to_dtype(idtype)?;
            let sg = sc.to_device(&device)?;
            agree(&c.index_select(&sc, 0)?, &g.index_select(&sg, 0)?, 0.)?;
            let s1 = sc.narrow(0, 0, 4)?.to_dtype(idtype)?;
            // The CPU needs a contiguous source; the device copies a strided one first.
            agree(
                &c.t()?.contiguous()?.index_select(&s1, 1)?,
                &g.t()?.index_select(&s1.to_device(&device)?, 1)?,
                0.,
            )?;
            let gc = gat.to_dtype(idtype)?;
            // The same values through a transposed (strided) source on the device.
            let g_strided = g.t()?.contiguous()?.t()?;
            agree(
                &c.gather(&gc, 1)?,
                &g_strided.gather(&gc.to_device(&device)?, 1)?,
                0.,
            )?;
            agree(
                &c.gather(&gc, 1)?,
                &g.gather(&gc.to_device(&device)?, 1)?,
                0.,
            )?;
        }
    }
    // Every case ran its kernel, none on the CPU.
    let after = [
        vulkan::fallback_count("index_select"),
        vulkan::fallback_count("gather"),
    ];
    assert_eq!(before, after);
    Ok(())
}

/// Ids out of range give zero on the device, where the CPU reports an error; an id at its type's
/// maximum gives zero on both.
#[test]
fn out_of_range_ids_give_zero() -> Result<()> {
    let device = dev()?;
    let c = Tensor::arange(1f32, 13., &Device::Cpu)?.reshape((4, 3))?;
    let g = c.to_device(&device)?;
    let ids = Tensor::new(&[1u32, 7, 0], &Device::Cpu)?;
    assert!(c.index_select(&ids, 0).is_err());
    let out = g
        .index_select(&ids.to_device(&device)?, 0)?
        .to_vec2::<f32>()?;
    assert_eq!(out, [[4., 5., 6.], [0., 0., 0.], [1., 2., 3.]]);
    let ids = Tensor::new(&[[0i64, 9, 2]], &Device::Cpu)?;
    assert!(c.narrow(0, 0, 1)?.gather(&ids, 1).is_err());
    let out = g
        .narrow(0, 0, 1)?
        .gather(&ids.to_device(&device)?, 1)?
        .to_vec2::<f32>()?;
    assert_eq!(out, [[1., 0., 3.]]);
    let ids = Tensor::new(&[255u8, 1], &Device::Cpu)?;
    agree(
        &c.index_select(&ids, 0)?,
        &g.index_select(&ids.to_device(&device)?, 0)?,
        0.,
    )?;
    Ok(())
}

/// min, max, argmin and argmax skip NaN on the device, in short reductions (an invocation per
/// output) and long ones (a workgroup, with subgroup operations where the device has them).
#[test]
fn nan_is_skipped_by_min_and_max() -> Result<()> {
    let device = dev()?;
    for len in [8usize, 1000] {
        let mut rows = vec![f32::NAN; 3 * len];
        for i in 0..len {
            // Row 0: NaN first, then values; row 1: values with NaN between; row 2: NaN alone.
            if i > 0 {
                rows[i] = i as f32;
            }
            rows[len + i] = if i % 3 == 1 {
                f32::NAN
            } else {
                (i as f32) - 2.5
            };
        }
        let g = Tensor::from_vec(rows, (3, len), &device)?;
        let max = g.max_keepdim(1)?.flatten_all()?.to_vec1::<f32>()?;
        let min = g.min_keepdim(1)?.flatten_all()?.to_vec1::<f32>()?;
        let argmax = g.argmax_keepdim(1)?.flatten_all()?.to_vec1::<u32>()?;
        let argmin = g.argmin_keepdim(1)?.flatten_all()?.to_vec1::<u32>()?;
        let last = if (len - 1) % 3 == 1 { len - 2 } else { len - 1 };
        assert_eq!(
            max,
            [(len - 1) as f32, last as f32 - 2.5, f32::NEG_INFINITY],
            "{len}"
        );
        assert_eq!(min, [1., -2.5, f32::INFINITY], "{len}");
        assert_eq!(argmax, [(len - 1) as u32, last as u32, 0], "{len}");
        assert_eq!(argmin, [1, 0, 0], "{len}");
        // Sums propagate NaN.
        let sum = g.sum_keepdim(1)?.flatten_all()?.to_vec1::<f32>()?;
        assert!(sum.iter().all(|v| v.is_nan()));
    }
    Ok(())
}

/// Long reductions (past 128 elements: a workgroup per output, with subgroup operations where the
/// device has them) of f16, bf16 and u8.
#[test]
fn long_reductions_of_narrow_types() -> Result<()> {
    let device = dev()?;
    let n = 1500;
    let vals: Vec<f32> = (0..2 * n).map(|i| ((i * 37) % 101) as f32 / 16.).collect();
    let base = Tensor::from_vec(vals, (2, n), &Device::Cpu)?;
    for dtype in [DType::F16, DType::BF16] {
        let c = base.to_dtype(dtype)?;
        let g = c.to_device(&device)?;
        // The device sums in f32: compare with an f32 sum of the same values, rounded once.
        let want = c.to_dtype(DType::F32)?.sum_keepdim(1)?.to_dtype(dtype)?;
        agree(&want, &g.sum_keepdim(1)?, 0.)?;
        agree(&c.max_keepdim(1)?, &g.max_keepdim(1)?, 0.)?;
        agree(&c.min_keepdim(1)?, &g.min_keepdim(1)?, 0.)?;
        agree(&c.argmax_keepdim(1)?, &g.argmax_keepdim(1)?, 0.)?;
        agree(&c.argmin_keepdim(1)?, &g.argmin_keepdim(1)?, 0.)?;
        agree(&c.t()?.max_keepdim(0)?, &g.t()?.max_keepdim(0)?, 0.)?;
    }
    // u8: small values, so that the sums fit (the CPU checks for overflow in debug builds).
    let small: Vec<u8> = (0..2 * 200).map(|i| ((i * 7) % 3) as u8).collect();
    let c = Tensor::from_vec(small, (2, 200), &Device::Cpu)?;
    let g = c.to_device(&device)?;
    agree(&c.sum_keepdim(1)?, &g.sum_keepdim(1)?, 0.)?;
    let c = base.affine(1., 0.)?.to_dtype(DType::U8)?;
    let g = c.to_device(&device)?;
    agree(&c.max_keepdim(1)?, &g.max_keepdim(1)?, 0.)?;
    agree(&c.min_keepdim(1)?, &g.min_keepdim(1)?, 0.)?;
    agree(&c.argmax_keepdim(1)?, &g.argmax_keepdim(1)?, 0.)?;
    Ok(())
}

/// An in-place op without a kernel (scatter_set) reads the device's latest writes, and the ops
/// after it read its result: the CPU round trip writes back into the same buffer, in order.
#[test]
fn in_place_fallback_is_ordered() -> Result<()> {
    let device = dev()?;
    let c = Tensor::zeros((3, 4), DType::F32, &Device::Cpu)?;
    let g = Tensor::zeros((3, 4), DType::F32, &device)?;
    // A device write recorded and not yet run...
    let row = Tensor::new(&[[9f32, 9., 9., 9.]], &Device::Cpu)?;
    c.slice_set(&row, 0, 1)?;
    g.slice_set(&row.to_device(&device)?, 0, 1)?;
    // ...then the fallback, in place...
    let ids = Tensor::new(&[[2u32, 0, 1, 2]], &Device::Cpu)?;
    let src = Tensor::new(&[[1f32, 2., 3., 4.]], &Device::Cpu)?;
    c.scatter_set(&ids, &src, 0)?;
    let before = vulkan::fallback_count("scatter_set");
    g.scatter_set(&ids.to_device(&device)?, &src.to_device(&device)?, 0)?;
    // It did run on the CPU (else this test shows nothing of the round trip's order).
    assert!(vulkan::fallback_count("scatter_set") > before);
    // ...then device ops on its result.
    agree(&(&c * 2.)?.sum_keepdim(0)?, &(&g * 2.)?.sum_keepdim(0)?, 0.)?;
    agree(&c, &g, 0.)?;
    Ok(())
}

#[test]
fn powf_keeps_the_sign_of_negative_zero() -> Result<()> {
    let device = dev()?;
    let g = Tensor::new(&[-0f32, 0., -2., -0., -0.], &device)?;
    let cubed = g.powf(3.)?.to_vec1::<f32>()?;
    assert_eq!(cubed[0].to_bits(), (-0f32).to_bits());
    assert_eq!(cubed[1].to_bits(), 0f32.to_bits());
    assert_eq!(cubed[2], -8.);
    let squared = g.powf(2.)?.to_vec1::<f32>()?;
    assert_eq!(squared[0].to_bits(), 0f32.to_bits());
    assert_eq!(g.powf(-1.)?.to_vec1::<f32>()?[0], f32::NEG_INFINITY);
    let c = g.to_device(&Device::Cpu)?;
    for e in [3., 2., -1., -2., 0.5, 0.] {
        agree(&c.powf(e)?, &g.powf(e)?, 1e-6)?;
    }
    Ok(())
}

/// powf's cases where GPUs' pow (exp2(y * log2(x)) on most) gives NaN and Rust gives 1: 1 and -1 to
/// an infinite power, 1 to NaN, and anything to the power 0.
#[test]
fn powf_of_one_and_infinity() -> Result<()> {
    let device = dev()?;
    let xs = [
        1f32,
        -1.,
        2.,
        0.5,
        -2.,
        -0.5,
        f32::INFINITY,
        f32::NAN,
        0.,
        -0.,
    ];
    let c = Tensor::new(&xs, &Device::Cpu)?;
    let g = c.to_device(&device)?;
    for e in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN, 0., 1., -0.] {
        let want = c.powf(e)?.to_vec1::<f32>()?;
        let got = g.powf(e)?.to_vec1::<f32>()?;
        for (i, (w, v)) in want.iter().zip(&got).enumerate() {
            let same = (w.is_nan() && v.is_nan()) || w == v;
            assert!(same, "{}^{e}: cpu {w}, vulkan {v}", xs[i]);
        }
    }
    Ok(())
}

/// A tensor larger than the device's largest buffer fails, naming the limit that applies.
#[test]
fn over_limit_allocation_names_the_limit() -> Result<()> {
    let device = dev()?;
    let err = Tensor::zeros(1usize << 32, DType::U8, &device)
        .unwrap_err()
        .to_string();
    assert!(
        [
            "maxBufferSize",
            "maxStorageBufferRange",
            "maxMemoryAllocationSize"
        ]
        .iter()
        .any(|l| err.contains(l)),
        "{err}"
    );
    assert!(err.contains("256"), "{err}");
    Ok(())
}

/// Values in [-1, 1) from a seed, the same on every run.
fn pseudo_random(shape: &[usize], seed: u64) -> Result<Tensor> {
    let n: usize = shape.iter().product();
    let mut x = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    let v: Vec<f32> = (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            ((x >> 40) as f32 / (1u64 << 24) as f32) * 2. - 1.
        })
        .collect();
    Tensor::from_vec(v, shape, &Device::Cpu)
}

/// A product on the device against the CPU's in f32 of the same (rounded) values, rounded once to
/// the dtype: the device accumulates in f32 and rounds once.
fn product_agrees(lhs: &Tensor, rhs: &Tensor, device: &Device, what: &str) -> Result<()> {
    let dtype = lhs.dtype();
    // The CPU takes fewer layouts (and at most two batch dimensions): its operands are made
    // contiguous, with their batch dimensions in one.
    let rank = lhs.rank();
    let (m, k, n) = (lhs.dim(rank - 2)?, lhs.dim(rank - 1)?, rhs.dim(rank - 1)?);
    let b: usize = lhs.dims()[..rank - 2].iter().product();
    let want = lhs
        .to_dtype(DType::F32)?
        .contiguous()?
        .reshape((b, m, k))?
        .matmul(&rhs.to_dtype(DType::F32)?.contiguous()?.reshape((b, k, n))?)?
        .to_dtype(dtype)?
        .to_dtype(DType::F64)?
        .flatten_all()?
        .to_vec1::<f64>()?;
    let got = lhs.to_device(device)?.matmul(&rhs.to_device(device)?)?;
    assert_eq!(got.dtype(), dtype, "{what}");
    let got = got
        .to_device(&Device::Cpu)?
        .to_dtype(DType::F64)?
        .flatten_all()?
        .to_vec1::<f64>()?;
    assert_eq!(want.len(), got.len(), "{what}");
    // f32: the order of the sums; f16 and bf16: one rounding either side of the exact sum.
    let tol = match dtype {
        DType::F32 => 1e-5,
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

/// Products of every shape class (one row and one column on the matrix-vector kernel, small,
/// medium and large tiles on the tiled one, sides that are no multiple of a tile, k of 1 and 0) in
/// f32, f16 and bf16, with each operand contiguous or transposed, run natively.
#[test]
fn products_agree_with_the_cpu() -> Result<()> {
    let device = dev()?;
    let before = vulkan::fallback_count("matmul");
    let shapes = [
        (1, 64, 100),
        (100, 64, 1),
        (1, 1, 1),
        (3, 4, 2),
        (33, 17, 65),
        (64, 64, 64),
        (130, 96, 128),
        (200, 300, 150),
        (5, 1, 7),
        (4, 0, 3),
    ];
    for (si, &(m, k, n)) in shapes.iter().enumerate() {
        let a = pseudo_random(&[m, k], si as u64)?;
        let b = pseudo_random(&[k, n], 100 + si as u64)?;
        for dtype in [DType::F32, DType::F16, DType::BF16] {
            let (a, b) = (a.to_dtype(dtype)?, b.to_dtype(dtype)?);
            let what = format!("({m}, {k}) x ({k}, {n})");
            product_agrees(&a, &b, &device, &what)?;
            // Transposed operands, as a linear layer's weight is.
            let at = a.t()?.contiguous()?.t()?;
            let bt = b.t()?.contiguous()?.t()?;
            product_agrees(&at, &b, &device, &format!("{what}, lhs transposed"))?;
            product_agrees(&a, &bt, &device, &format!("{what}, rhs transposed"))?;
            product_agrees(&at, &bt, &device, &format!("{what}, both transposed"))?;
        }
    }
    // A product large enough for the large cooperative tile (64 workgroups of 128 x 128), with
    // the rhs contiguous and transposed as a weight is.
    let a = pseudo_random(&[1024, 64], 50)?;
    let b = pseudo_random(&[64, 1024], 51)?;
    for dtype in [DType::F32, DType::F16, DType::BF16] {
        let (a, b) = (a.to_dtype(dtype)?, b.to_dtype(dtype)?);
        product_agrees(&a, &b, &device, "(1024, 64) x (64, 1024)")?;
        let bt = b.t()?.contiguous()?.t()?;
        product_agrees(&a, &bt, &device, "(1024, 64) x (64, 1024), rhs transposed")?;
    }
    assert_eq!(vulkan::fallback_count("matmul"), before);
    Ok(())
}

/// Batched products: contiguous batches, broadcast ones (a stride of 0), batches as attention has
/// them (a transposed key), batch dimensions that merge into two groups, and ones that do not
/// (copied contiguous first).
#[test]
fn batched_products_agree_with_the_cpu() -> Result<()> {
    let device = dev()?;
    let before = vulkan::fallback_count("matmul");
    for dtype in [DType::F32, DType::F16, DType::BF16] {
        let a = pseudo_random(&[2, 3, 37, 24], 1)?.to_dtype(dtype)?;
        let b = pseudo_random(&[2, 3, 24, 70], 2)?.to_dtype(dtype)?;
        product_agrees(&a, &b, &device, "contiguous batches")?;
        // A weight shared by every batch: broadcast_matmul's stride 0.
        let w = pseudo_random(&[24, 70], 3)?.to_dtype(dtype)?;
        let wb = w.broadcast_as((2, 3, 24, 70))?;
        product_agrees(&a, &wb, &device, "a broadcast rhs")?;
        // One row per batch with a shared weight (a decode step of several sequences), and
        // sequences of a strided batch (a narrowed one, whose rows do not follow on).
        let rows = pseudo_random(&[6, 1, 24], 11)?.to_dtype(dtype)?;
        let w6 = w.broadcast_as((6, 24, 70))?;
        product_agrees(&rows, &w6, &device, "one row per batch, a broadcast rhs")?;
        let wide = pseudo_random(&[2, 3, 40, 24], 12)?.to_dtype(dtype)?;
        product_agrees(
            &wide.narrow(2, 1, 37)?,
            &wb,
            &device,
            "a strided batch, a broadcast rhs",
        )?;
        // Attention: q (b, h, t, d) x k^T, then the weights x v.
        let q = pseudo_random(&[2, 4, 9, 16], 4)?.to_dtype(dtype)?;
        let kk = pseudo_random(&[2, 4, 9, 16], 5)?.to_dtype(dtype)?;
        let v = pseudo_random(&[2, 4, 9, 16], 6)?.to_dtype(dtype)?;
        product_agrees(&q, &kk.t()?, &device, "q x k^T")?;
        product_agrees(&q.narrow(2, 8, 1)?, &kk.t()?, &device, "one query row")?;
        let att = pseudo_random(&[2, 4, 9, 9], 7)?.to_dtype(dtype)?;
        product_agrees(&att, &v, &device, "weights x v")?;
        // Heads in the middle (b, t, h, d) transposed to (b, h, t, d): batch strides that do not
        // merge, two groups.
        let x = pseudo_random(&[2, 9, 4, 16], 8)?.to_dtype(dtype)?;
        let xt = x.transpose(1, 2)?;
        product_agrees(&xt, &kk.t()?, &device, "transposed heads")?;
        // Three batch dimensions that do not merge: copied first.
        let y = pseudo_random(&[2, 2, 3, 5, 6], 9)?.to_dtype(dtype)?;
        let yp = y.permute((0, 2, 1, 3, 4))?;
        let z = pseudo_random(&[2, 3, 2, 6, 4], 10)?.to_dtype(dtype)?;
        product_agrees(&yp, &z, &device, "batch dimensions that do not merge")?;
    }
    // More batches than one dispatch takes (65535 along z), on the tiled and the matrix-vector
    // kernels.
    let many = 65535 + 3;
    let a = pseudo_random(&[many, 2, 3], 13)?;
    let b = pseudo_random(&[many, 3, 2], 14)?;
    product_agrees(&a, &b, &device, "65538 batches")?;
    product_agrees(
        &a.narrow(1, 0, 1)?.contiguous()?,
        &b,
        &device,
        "65538 batches of a row",
    )?;
    assert_eq!(vulkan::fallback_count("matmul"), before);
    Ok(())
}

/// f64 to f32 and back on the device, as Rust's `as` casts: rounding to nearest even (ties both
/// ways), f32's subnormals and its overflow to infinity, f64's subnormals to zero, NaN and the
/// infinities. To f16 and bf16 an f64 still goes through the CPU, which rounds once.
#[test]
fn f64_casts_agree_with_the_cpu() -> Result<()> {
    let device = dev()?;
    let one_ulp = f64::from(f32::EPSILON);
    let values = [
        0.,
        -0.,
        1.,
        -2.5,
        std::f64::consts::PI,
        1. + one_ulp / 2.,         // a tie, to the even 1
        1. + 3. * one_ulp / 2.,    // a tie, to the even 1 + 2 ulp
        1. + one_ulp / 2. + 1e-12, // past the tie
        f64::from(f32::MAX) * 1.5, // to infinity
        -f64::from(f32::MAX),
        f64::from(f32::MIN_POSITIVE),
        f64::from(f32::MIN_POSITIVE) / 3., // an f32 subnormal
        1.4e-45,                           // f32's least subnormal
        7e-46,                             // under half of it: zero
        -1e-310,                           // an f64 subnormal: -0
        1e300,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
    ];
    let c = Tensor::new(&values, &Device::Cpu)?;
    let g = c.to_device(&device)?;
    let before = vulkan::fallback_count("to_dtype");
    let to32 = g.to_dtype(DType::F32)?;
    let want32 = c.to_dtype(DType::F32)?.to_vec1::<f32>()?;
    let got32 = to32.to_vec1::<f32>()?;
    for (i, (w, v)) in want32.iter().zip(&got32).enumerate() {
        assert!(
            w.to_bits() == v.to_bits() || (w.is_nan() && v.is_nan()),
            "{} as f32: cpu {w:e}, vulkan {v:e}",
            values[i]
        );
    }
    // And back, exactly, f32's subnormals included.
    let back = to32.to_dtype(DType::F64)?.to_vec1::<f64>()?;
    for (i, (w, v)) in want32.iter().zip(&back).enumerate() {
        assert!(
            f64::from(*w).to_bits() == v.to_bits() || (w.is_nan() && v.is_nan()),
            "{} as f32 as f64: {v:e}",
            values[i]
        );
    }
    assert_eq!(vulkan::fallback_count("to_dtype"), before);
    Ok(())
}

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
    // In-place writes into a view: slice_set and const_set on a strided view.
    let c = Tensor::zeros((4, 5), DType::F32, &Device::Cpu)?;
    let g = Tensor::zeros((4, 5), DType::F32, &device)?;
    let src = Tensor::arange(0f32, 12., &Device::Cpu)?.reshape((4, 3))?;
    c.slice_set(&src, 1, 2)?;
    g.slice_set(&src.to_device(&device)?, 1, 2)?;
    agree(&c, &g, 0.)?;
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

//! The Vulkan pipeline cache file. A binary of its own, as the variable that names the file is read
//! when the process first opens the device.
#![cfg(feature = "vulkan")]

use candle_core::{test_utils::vulkan_test_device, vulkan::VulkanDeviceType, Result, Tensor};

#[test]
fn pipeline_cache_file() -> Result<()> {
    let dir = std::env::temp_dir().join(format!("candle-vulkan-cache-{}", std::process::id()));
    std::fs::create_dir_all(&dir)?;
    let path = dir.join("pipelines.bin");
    // A file that is not this device's cache (another driver's, or damaged) is ignored on load.
    let garbage = vec![0xabu8; 4096];
    let ordinal: usize = std::env::var("CANDLE_VULKAN_DEVICE")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    let file = match ordinal {
        0 => path.clone(),
        n => dir.join(format!("pipelines.bin.{n}")),
    };
    std::fs::write(&file, &garbage)?;
    std::env::set_var("CANDLE_VULKAN_PIPELINE_CACHE", &path);
    let result = check(&file, &garbage);
    std::fs::remove_dir_all(&dir)?;
    result
}

fn check(file: &std::path::Path, garbage: &[u8]) -> Result<()> {
    let device = vulkan_test_device()?;
    let vk = device.as_vulkan_device()?;
    let x = Tensor::arange(0f32, 10., &device)?;
    let s = (x.exp()? + 1.)?.sum_all()?.to_scalar::<f32>()?;
    assert!(s > 0.);
    if vk.info().device_type == VulkanDeviceType::Cpu {
        // lavapipe keeps no pipeline cache (its data is a bare 20-byte header), so there is nothing
        // to write: the file is left as it was, and saving still succeeds.
        vk.save_pipeline_cache()?;
        assert_eq!(std::fs::read(file)?, garbage);
        return Ok(());
    }
    // The first sync point after new pipelines wrote the cache, over the file it did not load.
    let data = std::fs::read(file)?;
    assert_ne!(data, garbage);
    // The header Vulkan writes: its own length (32) and version (1), then the vendor id.
    assert!(data.len() > 32, "{} bytes", data.len());
    assert_eq!(u32::from_le_bytes(data[0..4].try_into().unwrap()), 32);
    assert_eq!(u32::from_le_bytes(data[4..8].try_into().unwrap()), 1);
    assert_eq!(
        u32::from_le_bytes(data[8..12].try_into().unwrap()),
        vk.info().vendor_id
    );
    // A new pipeline within the save interval of that write is not written at once (the interval
    // made long here, so that a slow run cannot pass it)...
    let before = data.len();
    vk.set_pipeline_cache_save_interval(std::time::Duration::from_secs(3600));
    let y = x.sin()?.to_vec1::<f32>()?;
    assert_eq!(y.len(), 10);
    assert_eq!(std::fs::read(file)?.len(), before);
    // ...but at the first sync point once the interval has passed, with no new pipeline then.
    vk.set_pipeline_cache_save_interval(std::time::Duration::ZERO);
    device.synchronize()?;
    let after = std::fs::read(file)?.len();
    assert!(after > before, "{before} bytes, then {after}");
    // And an explicit save always writes.
    vk.save_pipeline_cache()?;
    assert!(std::fs::read(file)?.len() >= after);
    Ok(())
}

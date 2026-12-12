//! The Vulkan pipeline cache file. A binary of its own, as the variable that names the file is read
//! when the process first opens the device.
#![cfg(feature = "vulkan")]

use candle_core::{test_utils::vulkan_test_device, Result, Tensor};

#[test]
fn pipeline_cache_is_written() -> Result<()> {
    let dir = std::env::temp_dir().join(format!("candle-vulkan-cache-{}", std::process::id()));
    std::fs::create_dir_all(&dir)?;
    let path = dir.join("pipelines.bin");
    std::env::set_var("CANDLE_VULKAN_PIPELINE_CACHE", &path);
    let device = vulkan_test_device()?;
    let x = Tensor::arange(0f32, 10., &device)?;
    let s = (x.exp()? + 1.)?.sum_all()?.to_scalar::<f32>()?;
    assert!(s > 0.);
    let vk = device.as_vulkan_device()?;
    vk.save_pipeline_cache()?;
    let written = match vk.info().ordinal {
        0 => path.clone(),
        n => dir.join(format!("pipelines.bin.{n}")),
    };
    let data = std::fs::read(&written);
    std::fs::remove_dir_all(&dir)?;
    if vk.info().device_type == candle_core::vulkan::VulkanDeviceType::Cpu {
        // lavapipe's cache holds no pipelines (a bare header of 20 bytes), so there is nothing to
        // write.
        return Ok(());
    }
    let data = data?;
    // The header Vulkan writes: its own length (32) and version (1), then the vendor and device
    // ids.
    assert!(data.len() > 32, "{} bytes", data.len());
    assert_eq!(u32::from_le_bytes(data[0..4].try_into().unwrap()), 32);
    assert_eq!(u32::from_le_bytes(data[4..8].try_into().unwrap()), 1);
    assert_eq!(
        u32::from_le_bytes(data[8..12].try_into().unwrap()),
        vk.info().vendor_id
    );
    Ok(())
}

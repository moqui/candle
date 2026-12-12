//! The Vulkan pipeline cache file named by `set_pipeline_cache_path` after the device opened. A
//! binary of its own, as the path is the process's.
#![cfg(feature = "vulkan")]

use candle_core::{test_utils::vulkan_test_device, vulkan, Result, Tensor};

/// The tests one at a time: the path is the process's.
static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[test]
fn pipeline_cache_path_set_after_the_device_opened() -> Result<()> {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let dir = std::env::temp_dir().join(format!("candle-vulkan-path-{}", std::process::id()));
    std::fs::create_dir_all(&dir)?;
    let result = check(&dir);
    std::fs::remove_dir_all(&dir)?;
    result
}

fn check(dir: &std::path::Path) -> Result<()> {
    let device = vulkan_test_device()?;
    let vk = device.as_vulkan_device()?;
    let ordinal = vk.info().ordinal;
    let path = dir.join("pipelines.bin");
    let file = match ordinal {
        0 => path.clone(),
        n => dir.join(format!("pipelines.bin.{n}")),
    };
    // Pipelines built with no file named: nothing is written.
    let x = Tensor::arange(0f32, 10., &device)?;
    assert!(x.exp()?.sum_all()?.to_scalar::<f32>()? > 0.);
    vulkan::save_pipeline_caches()?;
    assert!(!file.exists());
    // Named now, with no file there yet: the pipelines built so far are written by the save.
    vulkan::set_pipeline_cache_path(Some(path.clone()));
    vulkan::save_pipeline_caches()?;
    let lavapipe = vk.info().device_type == vulkan::VulkanDeviceType::Cpu;
    if lavapipe {
        // lavapipe keeps no pipeline cache: nothing to write.
        assert!(!file.exists());
    } else {
        let data = std::fs::read(&file)?;
        assert!(data.len() > 32, "{} bytes", data.len());
        assert_eq!(
            u32::from_le_bytes(data[8..12].try_into().unwrap()),
            vk.info().vendor_id
        );
    }
    // Named again, over a file this device wrote: it is merged, and the device works on.
    vulkan::set_pipeline_cache_path(Some(path.clone()));
    assert_eq!(x.sin()?.to_vec1::<f32>()?.len(), 10);
    // A file that is not a cache is ignored.
    std::fs::write(&file, [0xabu8; 64])?;
    vulkan::set_pipeline_cache_path(Some(path.clone()));
    assert_eq!(x.cos()?.to_vec1::<f32>()?.len(), 10);
    // None: no file is written from now on.
    std::fs::remove_file(&file)?;
    vulkan::set_pipeline_cache_path(None);
    assert_eq!(x.tanh()?.to_vec1::<f32>()?.len(), 10);
    vulkan::save_pipeline_caches()?;
    assert!(!file.exists());
    Ok(())
}

/// Saves from several threads at once each write the whole file (they share its temporary file, so
/// they take turns).
#[test]
fn saves_from_several_threads_take_turns() -> Result<()> {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let dir = std::env::temp_dir().join(format!("candle-vulkan-saves-{}", std::process::id()));
    std::fs::create_dir_all(&dir)?;
    let device = vulkan_test_device()?;
    let x = Tensor::arange(0f32, 10., &device)?;
    assert_eq!(x.sqrt()?.to_vec1::<f32>()?.len(), 10);
    let path = dir.join("pipelines.bin");
    vulkan::set_pipeline_cache_path(Some(path));
    let results: Vec<Result<()>> = std::thread::scope(|s| {
        let handles: Vec<_> = (0..8)
            .map(|_| s.spawn(vulkan::save_pipeline_caches))
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    vulkan::set_pipeline_cache_path(None);
    let leftovers = std::fs::read_dir(&dir)?
        .flatten()
        .filter(|e| e.file_name().to_string_lossy().contains(".tmp"))
        .count();
    std::fs::remove_dir_all(&dir)?;
    for r in results {
        r?;
    }
    assert_eq!(leftovers, 0);
    Ok(())
}

//! Quantized tensors on a Vulkan device.
//!
//! The Vulkan backend has no quantized kernels yet, so a quantized tensor on a Vulkan device keeps
//! its blocks on the host: its products, dequantization and embedding lookups run on the CPU, each
//! counted as a fallback (`candle_core::vulkan::fallback_counts`), with their float operands and
//! results on the device. The tensor still reports its Vulkan device, so models place it as they
//! will once the kernels exist.

use super::{GgmlDType, QuantizedType};
use crate::backend::{BackendDevice, BackendStorage};
use crate::vulkan_shared::note_fallback;
use crate::{CpuStorage, Result, VulkanDevice, VulkanStorage};

pub struct QVulkanStorage {
    host: Box<dyn QuantizedType>,
    device: VulkanDevice,
}

impl QVulkanStorage {
    pub fn new(device: &VulkanDevice, host: Box<dyn QuantizedType>) -> Self {
        Self {
            host,
            device: device.clone(),
        }
    }

    pub fn zeros(device: &VulkanDevice, elem_count: usize, dtype: GgmlDType) -> Self {
        Self::new(device, dtype.cpu_zeros(elem_count))
    }

    pub fn dtype(&self) -> GgmlDType {
        self.host.dtype()
    }

    pub fn device(&self) -> &VulkanDevice {
        &self.device
    }

    /// The blocks, on the host.
    pub fn host(&self) -> &dyn QuantizedType {
        self.host.as_ref()
    }

    pub fn storage_size_in_bytes(&self) -> usize {
        self.host.storage_size_in_bytes()
    }

    pub fn data(&self) -> &[u8] {
        // SAFETY: the blocks are `storage_size_in_bytes` initialized bytes at `as_ptr`, borrowed
        // from `self.host`.
        unsafe { std::slice::from_raw_parts(self.host.as_ptr(), self.host.storage_size_in_bytes()) }
    }

    pub fn quantize(&mut self, src: &VulkanStorage) -> Result<()> {
        note_fallback("quantize");
        let src = src.to_cpu_storage()?;
        self.host.from_float(src.as_slice::<f32>()?);
        Ok(())
    }

    pub fn quantize_imatrix(
        &mut self,
        src: &VulkanStorage,
        imatrix_weights: &[f32],
        n_per_row: usize,
    ) -> Result<()> {
        note_fallback("quantize");
        let src = src.to_cpu_storage()?;
        self.host
            .from_float_imatrix(src.as_slice::<f32>()?, imatrix_weights, n_per_row);
        Ok(())
    }

    pub fn quantize_onto(&mut self, src: &CpuStorage) -> Result<()> {
        self.host.from_float(src.as_slice::<f32>()?);
        Ok(())
    }

    pub fn quantize_imatrix_onto(
        &mut self,
        src: &CpuStorage,
        imatrix_weights: &[f32],
        n_per_row: usize,
    ) -> Result<()> {
        self.host
            .from_float_imatrix(src.as_slice::<f32>()?, imatrix_weights, n_per_row);
        Ok(())
    }

    pub fn dequantize(&self, elem_count: usize) -> Result<VulkanStorage> {
        note_fallback("dequantize");
        let cpu = self.host.dequantize(elem_count)?;
        self.device.storage_from_cpu_storage_owned(cpu)
    }

    pub fn embedding(&self, ids: &[u32], rows: usize, hidden: usize) -> Result<VulkanStorage> {
        note_fallback("qembedding");
        let cpu = self.host.embedding(ids, rows, hidden)?;
        self.device.storage_from_cpu_storage_owned(cpu)
    }
}

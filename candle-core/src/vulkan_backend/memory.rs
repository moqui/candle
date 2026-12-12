//! The Vulkan backend's memory: a pooled suballocator over `VkDeviceMemory`, with no allocator
//! crate.
//!
//! Small requests (up to [`SMALL_MAX`]) are carved out of blocks of [`BLOCK_SIZE`], each block one
//! `VkBuffer` bound to one allocation, with a first-fit free list that merges neighbors. Larger
//! requests get a block of their own, sized to a class (a quarter step of their power of two) so
//! that a freed one can serve the next request of the class: the freed device blocks are kept, as
//! the CUDA backend's pool keeps its memory, and given back when an allocation fails.
//!
//! A range freed while a submitted command buffer may still use it is not reused until that
//! submission's fence has signaled: the device tags it with the batch serial it waits for
//! ([`Allocator::release`]).

use ash::vk;
use std::collections::BTreeMap;
use std::sync::Arc;

/// The alignment of every range: at least any device's `minStorageBufferOffsetAlignment`.
pub(crate) const ALIGN: u64 = 256;
/// The size of the blocks small ranges are carved from.
pub(crate) const BLOCK_SIZE: u64 = 64 << 20;
/// The largest request served from the shared blocks.
pub(crate) const SMALL_MAX: u64 = 16 << 20;

/// Where a range lives.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum MemKind {
    /// Tensor storage: device-local memory (host-visible as well on a device that shares memory
    /// with the CPU).
    Device = 0,
    /// Host-visible memory for copies to and from the host.
    Staging = 1,
}

pub(crate) struct Block {
    pub(crate) buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    pub(crate) size: u64,
    /// The block's memory mapped into the process, or null where it is not host-visible.
    mapped: *mut u8,
    id: u64,
    kind: MemKind,
    dedicated: bool,
}

// SAFETY: the mapped pointer is only written through ranges that one owner holds, and the Vulkan
// handles are plain identifiers; the device's locks order their use.
unsafe impl Send for Block {}
// SAFETY: as for Send.
unsafe impl Sync for Block {}

impl Block {
    pub(crate) fn is_mapped(&self) -> bool {
        !self.mapped.is_null()
    }
}

/// A piece of a block.
pub(crate) struct Range {
    pub(crate) block: Arc<Block>,
    pub(crate) offset: u64,
    pub(crate) size: u64,
}

impl Range {
    /// The range's bytes in the mapped block.
    ///
    /// # Safety
    /// The block must be mapped, and no command that writes the range may be pending.
    pub(crate) unsafe fn mapped_slice(&self, offset: u64, len: usize) -> &[u8] {
        debug_assert!(self.block.is_mapped());
        debug_assert!(offset + len as u64 <= self.size);
        std::slice::from_raw_parts(self.block.mapped.add((self.offset + offset) as usize), len)
    }

    /// The range's bytes in the mapped block, to write.
    ///
    /// # Safety The block must be mapped, the caller must own the range, and no command that uses
    /// it may be pending.
    #[allow(clippy::mut_from_ref)]
    pub(crate) unsafe fn mapped_slice_mut(&self, offset: u64, len: usize) -> &mut [u8] {
        debug_assert!(self.block.is_mapped());
        debug_assert!(offset + len as u64 <= self.size);
        std::slice::from_raw_parts_mut(self.block.mapped.add((self.offset + offset) as usize), len)
    }
}

struct SubBlock {
    block: Arc<Block>,
    /// Free ranges, offset to size, merged with their neighbors.
    free: BTreeMap<u64, u64>,
    used: u64,
}

impl SubBlock {
    fn take(&mut self, size: u64) -> Option<u64> {
        let (&offset, &len) = self.free.iter().find(|(_, &len)| len >= size)?;
        self.free.remove(&offset);
        if len > size {
            self.free.insert(offset + size, len - size);
        }
        self.used += size;
        Some(offset)
    }

    fn give(&mut self, offset: u64, size: u64) {
        self.used -= size;
        let mut start = offset;
        let mut len = size;
        if let Some((&prev, &prev_len)) = self.free.range(..offset).next_back() {
            if prev + prev_len == offset {
                self.free.remove(&prev);
                start = prev;
                len += prev_len;
            }
        }
        if let Some(&next_len) = self.free.get(&(offset + size)) {
            self.free.remove(&(offset + size));
            len += next_len;
        }
        self.free.insert(start, len);
    }
}

pub(crate) struct Allocator {
    /// The memory type of each kind.
    types: [u32; 2],
    /// Whether each kind's memory type is host-visible (and so mapped).
    host_visible: [bool; 2],
    pools: [Vec<SubBlock>; 2],
    /// Freed dedicated device blocks, kept for reuse.
    cache: Vec<Arc<Block>>,
    /// Ranges freed while a submission may still use them, with the batch serial whose completion
    /// frees them.
    pending: Vec<(u64, Range)>,
    next_id: u64,
    /// Bytes in blocks, for each kind.
    pub(crate) reserved: [u64; 2],
    /// The largest block the device takes (its maxBufferSize and maxStorageBufferRange).
    max_block: u64,
}

fn round_up(v: u64, to: u64) -> u64 {
    v.div_ceil(to) * to
}

/// The size a range for `size` bytes gets (and is bound at).
pub(crate) fn rounded_size(size: u64) -> u64 {
    round_up(size.max(1), ALIGN)
}

/// The size a dedicated block for `size` bytes gets: rounded up to a quarter of its power of two.
fn size_class(size: u64) -> u64 {
    let p = 63 - size.leading_zeros() as u64;
    round_up(size, 1u64 << p.saturating_sub(2))
}

impl Allocator {
    pub(crate) fn new(types: [u32; 2], host_visible: [bool; 2], max_block: u64) -> Self {
        Self {
            max_block,
            types,
            host_visible,
            pools: [Vec::new(), Vec::new()],
            cache: Vec::new(),
            pending: Vec::new(),
            next_id: 0,
            reserved: [0, 0],
        }
    }

    fn create_block(
        &mut self,
        dev: &ash::Device,
        kind: MemKind,
        size: u64,
        dedicated: bool,
    ) -> Result<Arc<Block>, vk::Result> {
        let info = vk::BufferCreateInfo::default()
            .size(size)
            .usage(
                vk::BufferUsageFlags::STORAGE_BUFFER
                    | vk::BufferUsageFlags::TRANSFER_SRC
                    | vk::BufferUsageFlags::TRANSFER_DST,
            )
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        // SAFETY: a valid device and create info; the buffer is destroyed on every error path
        // below.
        let buffer = unsafe { dev.create_buffer(&info, None)? };
        // SAFETY: the buffer was just created on this device.
        let req = unsafe { dev.get_buffer_memory_requirements(buffer) };
        let type_index = self.types[kind as usize];
        let alloc = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(type_index);
        // SAFETY: the type index was chosen from this device's memory types for a buffer of this
        // usage.
        let memory = match unsafe { dev.allocate_memory(&alloc, None) } {
            Ok(m) => m,
            Err(e) => {
                // SAFETY: the buffer is unused and owned here.
                unsafe { dev.destroy_buffer(buffer, None) };
                return Err(e);
            }
        };
        // SAFETY: the memory is fresh, of a type the buffer accepts, and large enough.
        if let Err(e) = unsafe { dev.bind_buffer_memory(buffer, memory, 0) } {
            // SAFETY: both are unused and owned here.
            unsafe {
                dev.destroy_buffer(buffer, None);
                dev.free_memory(memory, None);
            }
            return Err(e);
        }
        let mapped = if self.host_visible[kind as usize] {
            // SAFETY: the memory is host-visible and not mapped yet; it stays mapped until it is
            // freed.
            match unsafe { dev.map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()) }
            {
                Ok(p) => p as *mut u8,
                Err(e) => {
                    // SAFETY: both are unused and owned here.
                    unsafe {
                        dev.destroy_buffer(buffer, None);
                        dev.free_memory(memory, None);
                    }
                    return Err(e);
                }
            }
        } else {
            std::ptr::null_mut()
        };
        self.next_id += 1;
        self.reserved[kind as usize] += size;
        Ok(Arc::new(Block {
            buffer,
            memory,
            size,
            mapped,
            id: self.next_id,
            kind,
            dedicated,
        }))
    }

    fn destroy_block(&mut self, dev: &ash::Device, block: &Block) {
        self.reserved[block.kind as usize] -= block.size;
        // SAFETY: no range of the block is in use or pending (the callers free only unused blocks),
        // and freeing the memory unmaps it.
        unsafe {
            dev.destroy_buffer(block.buffer, None);
            dev.free_memory(block.memory, None);
        }
    }

    /// A range of at least `size` bytes.
    pub(crate) fn alloc(
        &mut self,
        dev: &ash::Device,
        kind: MemKind,
        size: u64,
    ) -> Result<Range, vk::Result> {
        let size = rounded_size(size);
        if size <= SMALL_MAX {
            let pool = &mut self.pools[kind as usize];
            for sb in pool.iter_mut() {
                if let Some(offset) = sb.take(size) {
                    return Ok(Range {
                        block: sb.block.clone(),
                        offset,
                        size,
                    });
                }
            }
            let block = self.create_block(dev, kind, BLOCK_SIZE, false)?;
            let mut sb = SubBlock {
                block: block.clone(),
                free: BTreeMap::from([(0, BLOCK_SIZE)]),
                used: 0,
            };
            let offset = sb.take(size).expect("a fresh block holds a small range");
            self.pools[kind as usize].push(sb);
            return Ok(Range {
                block,
                offset,
                size,
            });
        }
        // A class past the device's largest buffer (RADV's is 4 GiB less 4 bytes) is the size
        // itself.
        let class = Some(size_class(size))
            .filter(|c| *c <= self.max_block)
            .unwrap_or(size);
        if kind == MemKind::Device {
            if let Some(i) = self.cache.iter().position(|b| b.size == class) {
                let block = self.cache.swap_remove(i);
                return Ok(Range {
                    block,
                    offset: 0,
                    size,
                });
            }
        }
        let block = self.create_block(dev, kind, class, true)?;
        Ok(Range {
            block,
            offset: 0,
            size,
        })
    }

    /// Frees a range now: no submission can still use it.
    pub(crate) fn free(&mut self, dev: &ash::Device, range: Range) {
        if range.block.dedicated {
            if range.block.kind == MemKind::Device {
                self.cache.push(range.block);
            } else {
                self.destroy_block(dev, &range.block);
            }
            return;
        }
        let pool = &mut self.pools[range.block.kind as usize];
        if let Some(sb) = pool.iter_mut().find(|sb| sb.block.id == range.block.id) {
            sb.give(range.offset, range.size);
        }
    }

    /// Frees a range once the batch of serial `serial` has completed.
    pub(crate) fn release(&mut self, serial: u64, range: Range) {
        self.pending.push((serial, range));
    }

    /// Frees the pending ranges whose batch has completed.
    pub(crate) fn collect(&mut self, dev: &ash::Device, completed: u64) {
        if self.pending.is_empty() {
            return;
        }
        let pending = std::mem::take(&mut self.pending);
        for (serial, range) in pending {
            if serial <= completed {
                self.free(dev, range);
            } else {
                self.pending.push((serial, range));
            }
        }
    }

    /// Gives the kept device blocks and the empty shared blocks back to the driver.
    pub(crate) fn trim(&mut self, dev: &ash::Device) {
        for block in std::mem::take(&mut self.cache) {
            self.destroy_block(dev, &block);
        }
        for kind in 0..2 {
            let pool = std::mem::take(&mut self.pools[kind]);
            for sb in pool {
                if sb.used == 0 && Arc::strong_count(&sb.block) == 1 {
                    self.destroy_block(dev, &sb.block);
                } else {
                    self.pools[kind].push(sb);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn size_classes() {
        assert_eq!(size_class(17 << 20), 20 << 20);
        assert_eq!(size_class(16 << 20), 16 << 20);
        assert_eq!(size_class((1 << 30) + 1), (1 << 30) + (1 << 28));
    }

    #[test]
    fn free_list_merges() {
        let block = Arc::new(Block {
            buffer: vk::Buffer::null(),
            memory: vk::DeviceMemory::null(),
            size: 4096,
            mapped: std::ptr::null_mut(),
            id: 1,
            kind: MemKind::Device,
            dedicated: false,
        });
        let mut sb = SubBlock {
            block,
            free: BTreeMap::from([(0, 4096)]),
            used: 0,
        };
        let a = sb.take(1024).unwrap();
        let b = sb.take(1024).unwrap();
        let c = sb.take(1024).unwrap();
        assert_eq!((a, b, c), (0, 1024, 2048));
        sb.give(b, 1024);
        // Two free kilobytes, but not together.
        assert_eq!(sb.take(2048), None);
        sb.give(a, 1024);
        assert_eq!(sb.free.get(&0), Some(&2048));
        sb.give(c, 1024);
        assert_eq!(sb.free.len(), 1);
        assert_eq!(sb.free.get(&0), Some(&4096));
        assert_eq!(sb.used, 0);
    }
}

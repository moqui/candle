//! Matrix products: candle's batched `matmul` on the tiled kernel (`matmul.comp`, with
//! cooperative matrices where the device has them) or, for one row or one column, the
//! matrix-vector kernel (`gemv.comp`).
//!
//! Each operand is read by its own strides, so transposed and broadcast operands need no copy:
//! the two matrix strides of each, and up to two groups of batch dimensions, which the batch
//! dimensions of both operands are merged into. Operands whose batch dimensions do not merge into
//! two groups are copied contiguous first. A product whose rhs is the same for every batch (a
//! weight broadcast over a batch of sequences), with the lhs's batches one after another, is one
//! product of all their rows. An operand contiguous in K whose offsets and strides allow it is read
//! 16 bytes at a time.
//!
//! The tile shapes are ggml-vulkan's (llama.cpp's `ggml_vk_load_shaders`): with cooperative
//! matrices a large, medium and small tile; without them a medium and a small one, with warps of
//! 64 on AMD and 32 elsewhere. As ggml picks them, a product with a side of 32 or less takes the
//! small tile, one with a side of 64 or less the medium one, and the rest the large one, but only
//! where it makes 64 workgroups or more (fewer leave a large GPU's cores idle).

use super::{kind, Push, VulkanStorage};
use crate::{DType, Layout, Result};

/// The most workgroups one dispatch has along y and z.
const MAX_GROUPS_YZ: usize = 65535;
/// The fewest large tiles a product takes the large tile for.
const LARGE_TILES_MIN: usize = 64;

/// A tile shape: matmul.comp's specialization constants 0 to 10.
#[derive(Debug, Clone, Copy)]
struct Tile {
    block: u32,
    bm: u32,
    bn: u32,
    bk: u32,
    wm: u32,
    wn: u32,
    wmiter: u32,
    tm: u32,
    tn: u32,
    tk: u32,
    warp: u32,
}

impl Tile {
    fn specs(&self, a_rows_fast: bool, b_rows_fast: bool, a_vec: bool, b_vec: bool) -> [u32; 15] {
        [
            self.block,
            self.bm,
            self.bn,
            self.bk,
            self.wm,
            self.wn,
            self.wmiter,
            self.tm,
            self.tn,
            self.tk,
            self.warp,
            a_rows_fast as u32,
            b_rows_fast as u32,
            a_vec as u32,
            b_vec as u32,
        ]
    }

    /// Whether the shape is one the kernel's index arithmetic covers exactly.
    fn is_valid(&self, coopmat: bool) -> bool {
        let warps = self.block / self.warp;
        let tiles = self.block.is_multiple_of(self.warp)
            && self.bm.is_multiple_of(self.wm)
            && self.bn.is_multiple_of(self.wn)
            && warps == (self.bm / self.wm) * (self.bn / self.wn)
            && (self.bm * self.bk).is_multiple_of(self.block)
            && (self.bn * self.bk).is_multiple_of(self.block);
        if coopmat {
            return tiles
                && self.wm.is_multiple_of(self.tm)
                && self.wn.is_multiple_of(self.tn)
                && self.bk.is_multiple_of(self.tk);
        }
        let per_warp = self.warp * self.tm * self.tn * self.wmiter;
        if !(self.wm * self.wn).is_multiple_of(per_warp) {
            return false;
        }
        let wniter = self.wm * self.wn / per_warp;
        let (wsubm, wsubn) = (self.wm / self.wmiter, self.wn / wniter);
        tiles
            && wniter > 0
            && wsubm.is_multiple_of(self.tm)
            && (wsubm / self.tm) * (wsubn / self.tn) == self.warp
    }

    /// The shared memory the kernel takes, in bytes.
    fn shared_bytes(&self, coopmat: bool) -> u32 {
        if coopmat {
            (self.bm + self.bn) * (self.bk + 8) * 2
                + self.tm * self.tn * (self.block / self.warp) * 4
        } else {
            (self.bm + self.bn) * (self.bk + 1) * 4
        }
    }
}

/// The tile for a product of `rows_a` by `rows_b` (ggml's M and N), on the scalar kernel.
fn scalar_tile(vendor_id: u32, rows_a: usize, rows_b: usize) -> Tile {
    // ggml's mm_warp_8 for the scalar shaders: the subgroup size, which is 64 on AMD's GCN and the
    // wave64 default of RADV, 32 elsewhere. The scalar kernel uses no subgroup operations, so it is
    // only the grouping of invocations, and any value of the two is correct.
    let warp = if vendor_id == 0x1002 { 64 } else { 32 };
    if rows_a <= 32 || rows_b <= 32 {
        // ggml's s_warptile.
        Tile {
            block: warp.max(32),
            bm: 32,
            bn: 32,
            bk: 16,
            wm: 32 * warp / warp.max(32),
            wn: 32,
            wmiter: 2,
            tm: 2,
            tn: 2,
            tk: 1,
            warp,
        }
    } else {
        // ggml's m_warptile (its l_warptile is for cooperative matrices).
        Tile {
            block: 128,
            bm: 64,
            bn: 64,
            bk: 16,
            wm: warp,
            wn: 32,
            wmiter: 2,
            tm: 4,
            tn: 2,
            tk: 1,
            warp,
        }
    }
}

/// The tile for a product of `rows_a` by `rows_b` (in `batches`) with cooperative matrices of
/// `shape`, in subgroups of `warp`.
fn coopmat_tile(shape: [u32; 3], warp: u32, rows_a: usize, rows_b: usize, batches: usize) -> Tile {
    let [tm, tn, tk] = shape;
    let bk = if 16 % tk == 0 { 16 } else { tk };
    // A warp holds at most 4 x 4 accumulators (ggml's large tile with 16 x 16 matrices): with
    // smaller matrices the large tile is the medium one.
    let w_max = 4 * tm.min(tn);
    // The large tile only where it still makes enough workgroups to fill a large GPU (ggml's
    // coopmat2 selector weighs the tiles against the device's cores in the same way): a product of
    // 155 rows by 3072 makes 48 large tiles, which leave a 70-SM card's SMs idle, and 144 medium
    // ones.
    let large_tiles = rows_a.div_ceil(128) * rows_b.div_ceil(128) * batches;
    let (block, b, w) = if rows_a <= 32 || rows_b <= 32 {
        (warp, 32, 32)
    } else if rows_a <= 64 || rows_b <= 64 || w_max < 64 || large_tiles < LARGE_TILES_MIN {
        (4 * warp, 64, 32)
    } else {
        (4 * warp, 128, 64)
    };
    Tile {
        block,
        bm: b,
        bn: b,
        bk,
        wm: w,
        wn: w,
        wmiter: 1,
        tm,
        tn,
        tk,
        warp,
    }
}

/// An operand's batch dimensions merged with the other's: (count, stride of the lhs, stride of the
/// rhs) per group, outermost first.
fn batch_groups(lhs_l: &Layout, rhs_l: &Layout) -> Vec<(usize, usize, usize)> {
    let rank = lhs_l.dims().len();
    let dims = &lhs_l.dims()[..rank - 2];
    let (ls, rs) = (lhs_l.stride(), rhs_l.stride());
    let mut groups: Vec<(usize, usize, usize)> = Vec::new();
    for d in (0..dims.len()).rev() {
        if dims[d] == 1 {
            continue;
        }
        if let Some((n, gl, gr)) = groups.last_mut() {
            if ls[d] == *gl * *n && rs[d] == *gr * *n {
                *n *= dims[d];
                continue;
            }
        }
        groups.push((dims[d], ls[d], rs[d]));
    }
    groups.reverse();
    groups
}

/// The largest element index a layout reaches.
fn extent(l: &Layout) -> usize {
    l.start_offset()
        + l.dims()
            .iter()
            .zip(l.stride())
            .map(|(d, s)| d.saturating_sub(1) * s)
            .sum::<usize>()
}

impl VulkanStorage {
    /// `lhs x rhs` for candle's `matmul` (`bmnk` is its batch, m, n and k), where a kernel covers
    /// the case.
    pub(super) fn matmul_native(
        &self,
        rhs: &Self,
        (b, m, n, k): (usize, usize, usize, usize),
        lhs_l: &Layout,
        rhs_l: &Layout,
    ) -> Result<Option<Self>> {
        if rhs.dtype != self.dtype || !matches!(self.dtype, DType::F32 | DType::F16 | DType::BF16) {
            return Ok(None);
        }
        let rank = lhs_l.dims().len();
        if rank < 2 || rhs_l.dims().len() != rank {
            return Ok(None);
        }
        let fits = |v: usize| u32::try_from(v).is_ok();
        if ![b * m * n, extent(lhs_l), extent(rhs_l), m, n, k]
            .iter()
            .all(|v| fits(*v))
        {
            return Ok(None);
        }
        let groups = batch_groups(lhs_l, rhs_l);
        if groups.len() > 2 {
            // Batch dimensions that do not merge: both operands copied contiguous, whose batch
            // dimensions merge into one.
            let (Some((l, lo)), Some((r, ro))) = (self.contiguous(lhs_l)?, rhs.contiguous(rhs_l)?)
            else {
                return Ok(None);
            };
            let lhs_c = Layout::contiguous_with_offset(lhs_l.shape(), lo as usize);
            let rhs_c = Layout::contiguous_with_offset(rhs_l.shape(), ro as usize);
            return l.matmul_native(&r, (b, m, n, k), &lhs_c, &rhs_c);
        }
        let out = self.device.alloc_storage(b * m * n, self.dtype)?;
        if b * m * n == 0 {
            return Ok(Some(out));
        }
        let (mut outer, mut inner) = match groups.as_slice() {
            [] => ((1, 0, 0), (1, 0, 0)),
            [g] => ((1, 0, 0), *g),
            [o, i] => (*o, *i),
            _ => unreachable!("at most two groups"),
        };
        let mut ls = [lhs_l.stride()[rank - 2], lhs_l.stride()[rank - 1]];
        let rs = &rhs_l.stride()[rank - 2..];
        let (mut b, mut m) = (b, m);
        // One rhs for every batch (a weight broadcast over a batch of sequences) with the lhs's
        // batches one after another: a single product of all their rows, so that the tiles are
        // filled across the batches (one of 5 x 20 rows rather than 5 of 20).
        if let [(count, l_stride, 0)] = groups.as_slice() {
            let rows_fit = m * count <= MAX_GROUPS_YZ * 32;
            if rows_fit && (m == 1 || *l_stride == m * ls[0]) {
                if m == 1 {
                    ls[0] = *l_stride;
                }
                m *= count;
                b = 1;
                (outer, inner) = ((1, 0, 0), (1, 0, 0));
            }
        }
        let ls = &ls[..];
        let done = if m == 1 || n == 1 {
            self.gemv(rhs, &out, (m, n, k), lhs_l, rhs_l, ls, rs, outer, inner, b)?
        } else {
            self.gemm(rhs, &out, (m, n, k), lhs_l, rhs_l, ls, rs, outer, inner, b)?
        };
        Ok(done.then_some(out))
    }

    /// The tiled product: A is the rhs transposed (n rows of k), B the lhs (m rows of k).
    #[allow(clippy::too_many_arguments)]
    fn gemm(
        &self,
        rhs: &Self,
        out: &Self,
        (m, n, k): (usize, usize, usize),
        lhs_l: &Layout,
        rhs_l: &Layout,
        ls: &[usize],
        rs: &[usize],
        outer: (usize, usize, usize),
        inner: (usize, usize, usize),
        b: usize,
    ) -> Result<bool> {
        let inner_dev = self.inner();
        let caps = &inner_dev.caps;
        let a = kind(self.dtype).expect("a float kind");
        let coopmat_shape = match self.dtype {
            DType::F16 => caps.coopmat_f16,
            DType::BF16 => caps.coopmat_bf16,
            _ => None,
        };
        // The cooperative tile where the device has it and can run it, else the scalar one; a
        // product neither can run goes to the CPU.
        let usable = |tile: &Tile, coopmat: bool| {
            tile.is_valid(coopmat)
                && tile.shared_bytes(coopmat) <= caps.max_shared
                && tile.block <= caps.max_workgroup_invocations
                && tile.block <= caps.max_workgroup_size_x
        };
        let cooperative = coopmat_shape
            .and_then(|shape| {
                let kernel = inner_dev.kernel(&format!("matmul_cm_{}", kind(self.dtype)?))?;
                Some((kernel, coopmat_tile(shape, caps.subgroup_size, n, m, b)))
            })
            .filter(|(_, tile)| usable(tile, true));
        let (kernel, tile) = match cooperative {
            Some((kernel, tile)) => (kernel, tile),
            None => {
                let Some(kernel) = inner_dev.kernel(&format!("matmul_{a}")) else {
                    return Ok(false);
                };
                let tile = scalar_tile(inner_dev.info.vendor_id, n, m);
                if !usable(&tile, false) {
                    return Ok(false);
                }
                (kernel, tile)
            }
        };
        // A: element (row j of n, k) of the rhs; B: element (row i of m, k) of the lhs.
        let (a_rs, a_ks) = (rs[1], rs[0]);
        let (b_rs, b_ks) = (ls[0], ls[1]);
        // 16-byte loads along K where an operand is contiguous in it and every place it starts is
        // a multiple of 16 bytes (its buffer's offset is).
        let vec = if self.dtype == DType::F32 { 4 } else { 8 };
        let aligned = |ks: usize, starts: &[usize]| {
            ks == 1 && k.is_multiple_of(vec) && starts.iter().all(|s| s.is_multiple_of(vec))
        };
        let a_vec = aligned(a_ks, &[a_rs, rhs_l.start_offset(), outer.2, inner.2]);
        let b_vec = aligned(b_ks, &[b_rs, lhs_l.start_offset(), outer.1, inner.1]);
        let specs = tile.specs(a_ks != 1 && a_rs == 1, b_ks != 1 && b_rs == 1, a_vec, b_vec);
        let gx = n.div_ceil(tile.bm as usize);
        let gy = m.div_ceil(tile.bn as usize);
        if gx > caps.max_groups_x as usize || gy > MAX_GROUPS_YZ {
            return Ok(false);
        }
        let mut z = 0;
        while z < b {
            let chunk = (b - z).min(MAX_GROUPS_YZ);
            let push = Push::default()
                .u(n as u32)
                .u(m as u32)
                .u(k as u32)
                .u(rhs_l.start_offset() as u32)
                .u(a_rs as u32)
                .u(a_ks as u32)
                .u(lhs_l.start_offset() as u32)
                .u(b_rs as u32)
                .u(b_ks as u32)
                .u(inner.0 as u32)
                .u(outer.2 as u32)
                .u(inner.2 as u32)
                .u(outer.1 as u32)
                .u(inner.1 as u32)
                .u(z as u32);
            inner_dev.dispatch_with(
                kernel,
                &specs,
                &[&rhs.buffer, &self.buffer, &out.buffer],
                &push.0,
                [gx as u32, gy as u32, chunk as u32],
            )?;
            z += chunk;
        }
        Ok(true)
    }

    /// The matrix-vector product, for one row (m = 1: the matrix is the rhs transposed, the vector
    /// the lhs's row) or one column (n = 1: the matrix is the lhs, the vector the rhs's column).
    #[allow(clippy::too_many_arguments)]
    fn gemv(
        &self,
        rhs: &Self,
        out: &Self,
        (m, n, k): (usize, usize, usize),
        lhs_l: &Layout,
        rhs_l: &Layout,
        ls: &[usize],
        rs: &[usize],
        outer: (usize, usize, usize),
        inner: (usize, usize, usize),
        b: usize,
    ) -> Result<bool> {
        let inner_dev = self.inner();
        let a = kind(self.dtype).expect("a float kind");
        let Some(kernel) = inner_dev.kernel(&format!("gemv_{a}")) else {
            return Ok(false);
        };
        // (matrix, its rows, its strides, its offset and batch strides; the vector's k stride,
        // offset and batch strides)
        let (mat, rows, (m_rs, m_ks), m_off, m_bs, vec, v_ks, v_off, v_bs) = if m == 1 {
            (
                rhs,
                n,
                (rs[1], rs[0]),
                rhs_l.start_offset(),
                (outer.2, inner.2),
                self,
                ls[1],
                lhs_l.start_offset(),
                (outer.1, inner.1),
            )
        } else {
            (
                self,
                m,
                (ls[0], ls[1]),
                lhs_l.start_offset(),
                (outer.1, inner.1),
                rhs,
                rs[0],
                rhs_l.start_offset(),
                (outer.2, inner.2),
            )
        };
        // Rows contiguous in k (or one k) are summed across invocations; others one to an
        // invocation, so that the invocations read along the rows.
        let mode = if m_ks == 1 || k == 1 { 0 } else { 1 };
        let rows_per_group = if mode == 0 { 8 } else { 256 };
        let gx = rows.div_ceil(rows_per_group);
        if gx > self.inner().caps.max_groups_x as usize {
            return Ok(false);
        }
        let mut z = 0;
        while z < b {
            let chunk = (b - z).min(MAX_GROUPS_YZ);
            let push = Push::default()
                .u(rows as u32)
                .u(k as u32)
                .u(m_off as u32)
                .u(m_rs as u32)
                .u(m_ks as u32)
                .u(v_off as u32)
                .u(v_ks as u32)
                .u(inner.0 as u32)
                .u(m_bs.0 as u32)
                .u(m_bs.1 as u32)
                .u(v_bs.0 as u32)
                .u(v_bs.1 as u32)
                .u(z as u32);
            inner_dev.dispatch_with(
                kernel,
                &[mode],
                &[&mat.buffer, &vec.buffer, &out.buffer],
                &push.0,
                [gx as u32, 1, chunk as u32],
            )?;
            z += chunk;
        }
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ggml_tiles_are_valid() {
        for vendor in [0x10de, 0x1002, 0x8086] {
            for (a, b) in [(16, 16), (64, 2000), (2000, 2000)] {
                let t = scalar_tile(vendor, a, b);
                assert!(t.is_valid(false), "{vendor:x} {a} {b}: {t:?}");
            }
        }
        for warp in [8, 32, 64] {
            for shape in [[16, 16, 16], [16, 16, 8], [8, 8, 8], [8, 8, 16]] {
                for (a, b) in [(16, 16), (64, 2000), (2000, 2000)] {
                    let t = coopmat_tile(shape, warp, a, b, 1);
                    assert!(t.is_valid(true), "{warp} {shape:?} {a} {b}: {t:?}");
                }
            }
        }
    }
}

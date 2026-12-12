//! The kernels of candle-nn's custom ops (softmax over the last dimension, rms_norm, layer_norm,
//! the rotary embeddings and sigmoid), for their `vulkan_fwd`s. Each returns `None` where its
//! kernel does not cover the case (a dtype other than f32, f16 and bf16, an operand that is not
//! contiguous, a size past 32 bits), so that the op runs on the CPU instead, counted as a fallback
//! ([`note_fallback`](super::note_fallback)).

use super::{kind, Push, VulkanStorage, WG_SIZE};
use crate::{DType, Layout, Result};

/// The rotary embeddings of candle-nn's `rotary_emb`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RopeKind {
    /// `rope_i`: rotates neighboring pairs, on x of (b, h, t, d).
    Interleaved,
    /// `rope`: rotates the two halves of the last dimension, on x of (b, h, t, d).
    Halves,
    /// `rope_thd`: rotates the two halves of the last dimension, on x of (b, t, h, d).
    HalvesThd,
}

/// The float kinds the kernels compute in.
fn float_kind(dtype: DType) -> Option<&'static str> {
    matches!(dtype, DType::F32 | DType::F16 | DType::BF16).then(|| kind(dtype).expect("a kind"))
}

/// A contiguous operand's start offset, as the kernels take it.
fn contiguous_offset(l: &Layout) -> Option<u32> {
    if !l.is_contiguous() {
        return None;
    }
    u32::try_from(l.start_offset()).ok()
}

/// The workgroup size for a row of `cols`: a power of two from 32 to 256, about half the row.
fn row_block(cols: usize) -> u32 {
    (cols.next_power_of_two() / 2).clamp(32, 256) as u32
}

impl VulkanStorage {
    /// One of rows.comp's ops (`name`: softmax, rms_norm or layer_norm) over the last dimension.
    fn rows_op(
        &self,
        name: &str,
        l: &Layout,
        params: &[(&Self, &Layout)],
        eps: f32,
    ) -> Result<Option<Self>> {
        let Some(a) = float_kind(self.dtype) else {
            return Ok(None);
        };
        let Some(x_off) = contiguous_offset(l) else {
            return Ok(None);
        };
        let dims = l.dims();
        let Some(&cols) = dims.last() else {
            return Ok(None);
        };
        let n = l.shape().elem_count();
        let mut offs = [0u32; 2];
        for (i, (s, pl)) in params.iter().enumerate() {
            let Some(off) = contiguous_offset(pl) else {
                return Ok(None);
            };
            // The kernel reads alpha (and beta) at off + i for i below cols.
            let fits = u32::try_from(off as usize + cols).is_ok();
            if s.dtype != self.dtype || pl.shape().elem_count() < cols || !fits {
                return Ok(None);
            }
            offs[i] = off;
        }
        if u32::try_from(n + x_off as usize).is_err() {
            return Ok(None);
        }
        let Some(kernel) = self.inner().kernel(&format!("{name}_{a}")) else {
            return Ok(None);
        };
        let rows = n.checked_div(cols).unwrap_or(0);
        let Some(grid) = self.device.grid(rows) else {
            return Ok(None);
        };
        let out = self.device.alloc_storage(n, self.dtype)?;
        if n > 0 {
            let push = Push::default()
                .u(rows as u32)
                .u(cols as u32)
                .u(x_off)
                .u(offs[0])
                .u(offs[1])
                .f(eps);
            let mut buffers = vec![&self.buffer];
            buffers.extend(params.iter().map(|(s, _)| &s.buffer));
            buffers.push(&out.buffer);
            self.inner().dispatch_with(
                kernel,
                &[row_block(cols)],
                &buffers,
                &push.0,
                [grid[0], grid[1], 1],
            )?;
        }
        Ok(Some(out))
    }

    /// candle-nn's `softmax_last_dim`: the softmax over the last dimension of a contiguous tensor.
    pub fn softmax_last_dim(&self, l: &Layout) -> Result<Option<Self>> {
        self.rows_op("softmax", l, &[], 0.)
    }

    /// candle-nn's `rms_norm`: `x / sqrt(mean(x^2) + eps) * alpha` over the last dimension.
    pub fn rms_norm(
        &self,
        l: &Layout,
        alpha: &Self,
        alpha_l: &Layout,
        eps: f32,
    ) -> Result<Option<Self>> {
        self.rows_op("rms_norm", l, &[(alpha, alpha_l)], eps)
    }

    /// candle-nn's `layer_norm`: `(x - mean) / sqrt(var + eps) * alpha + beta` over the last
    /// dimension.
    pub fn layer_norm(
        &self,
        l: &Layout,
        alpha: &Self,
        alpha_l: &Layout,
        beta: &Self,
        beta_l: &Layout,
        eps: f32,
    ) -> Result<Option<Self>> {
        self.rows_op("layer_norm", l, &[(alpha, alpha_l), (beta, beta_l)], eps)
    }

    /// candle-nn's rotary embeddings of x (`self`, four dimensions) by `cos` and `sin`, each of
    /// (t, d / 2) or (b, t, d / 2).
    pub fn rope(
        &self,
        l: &Layout,
        cos: &Self,
        cos_l: &Layout,
        sin: &Self,
        sin_l: &Layout,
        rope: RopeKind,
    ) -> Result<Option<Self>> {
        let Some(a) = float_kind(self.dtype) else {
            return Ok(None);
        };
        if cos.dtype != self.dtype || sin.dtype != self.dtype {
            return Ok(None);
        }
        let (Some(x_off), Some(cos_off), Some(sin_off)) = (
            contiguous_offset(l),
            contiguous_offset(cos_l),
            contiguous_offset(sin_l),
        ) else {
            return Ok(None);
        };
        let &[d0, d1, d2, d] = l.dims() else {
            return Ok(None);
        };
        let (b, h, t) = match rope {
            RopeKind::HalvesThd => (d0, d2, d1),
            _ => (d0, d1, d2),
        };
        let n = b * h * t * d;
        if d % 2 != 0 || u32::try_from(n + x_off as usize).is_err() {
            return Ok(None);
        }
        let batched = cos_l.dims().len() == 3 && sin_l.dims().len() == 3;
        let stride_b = if batched { h * t * d } else { 0 };
        let Some(kernel) = self.inner().kernel(&format!("rope_{a}")) else {
            return Ok(None);
        };
        let Some(grid) = self.device.grid((n / 2).div_ceil(WG_SIZE)) else {
            return Ok(None);
        };
        let mode = match rope {
            RopeKind::Interleaved => 0,
            RopeKind::Halves => 1,
            RopeKind::HalvesThd => 2,
        };
        let out = self.device.alloc_storage(n, self.dtype)?;
        if n > 0 {
            let push = Push::default()
                .u((n / 2) as u32)
                .u((t * d) as u32)
                .u(d as u32)
                .u(h as u32)
                .u(t as u32)
                .u(stride_b as u32)
                .u(x_off)
                .u(cos_off)
                .u(sin_off);
            self.inner().dispatch_with(
                kernel,
                &[mode],
                &[&self.buffer, &cos.buffer, &sin.buffer, &out.buffer],
                &push.0,
                [grid[0], grid[1], 1],
            )?;
        }
        Ok(Some(out))
    }

    /// candle-nn's `sigmoid`, `1 / (1 + exp(-x))`, of a tensor of any layout.
    pub fn sigmoid(&self, l: &Layout) -> Result<Option<Self>> {
        if float_kind(self.dtype).is_none() {
            return Ok(None);
        }
        self.unary_native(l, super::OP_SIGMOID, 0., 0., self.dtype)
    }
}

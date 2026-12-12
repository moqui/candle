// Small fused operations of decoder steps, each one launch where plain tensor operations took several. All f32,
// row-major and contiguous.
#include <stdint.h>
#include <float.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

__device__ __forceinline__ float silu_f(float x) { return x / (1.f + expf(-x)); }
__device__ __forceinline__ float sigmoid_f(float x) { return 1.f / (1.f + expf(-x)); }

// A depthwise causal convolution over the rows of x (T, C), after `hist` rows of state (hist, C), with taps w (C, K)
// spaced by `dil`: out[t][c] = act(sum_k w[c][k] * row(t + hist - (K - 1 - k) * dil)[c]), where row(i) is state[i]
// for i < hist and x[i - hist] after. new_state gets the last `hist` rows. act is SiLU when `silu`, else none. One
// thread per channel.
extern "C" __global__ void causal_conv1d_f32(const float *x, const float *state, const float *w, float *out,
                                             float *new_state, int T, int C, int K, int dil, int hist, int silu) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) {
        return;
    }
    for (int t = 0; t < T; ++t) {
        float acc = 0.f;
        for (int k = 0; k < K; ++k) {
            const int i = t + hist - (K - 1 - k) * dil;
            const float v = i < hist ? state[(size_t)i * C + c] : x[(size_t)(i - hist) * C + c];
            acc += w[(size_t)c * K + k] * v;
        }
        out[(size_t)t * C + c] = silu ? silu_f(acc) : acc;
    }
    for (int i = 0; i < hist; ++i) {
        const int j = T + i;
        new_state[(size_t)i * C + c] = j < hist ? state[(size_t)j * C + c] : x[(size_t)(j - hist) * C + c];
    }
}

// Routing: for each row of logits (rows, E), the k largest (the lower index first on a tie), and their softmax among
// themselves (which is the full softmax renormalized over them). One warp per row; k at most 32.
extern "C" __global__ void topk_softmax_f32(const float *logits, uint32_t *ids, float *weights, int rows, int E,
                                            int k) {
    const int row = blockIdx.x;
    const int lane = threadIdx.x;
    if (row >= rows) {
        return;
    }
    const float *l = logits + (size_t)row * E;
    float chosen_v[32];
    int chosen_i[32];
    for (int s = 0; s < k; ++s) {
        float best = -FLT_MAX;
        int best_i = 0x7fffffff;
        for (int e = lane; e < E; e += 32) {
            bool taken = false;
            for (int p = 0; p < s; ++p) {
                taken |= chosen_i[p] == e;
            }
            const float v = l[e];
            if (!taken && (v > best || (v == best && e < best_i))) {
                best = v;
                best_i = e;
            }
        }
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffff, best, o);
            const int oi = __shfl_xor_sync(0xffffffff, best_i, o);
            if (ov > best || (ov == best && oi < best_i)) {
                best = ov;
                best_i = oi;
            }
        }
        chosen_v[s] = best;
        chosen_i[s] = best_i;
    }
    if (lane == 0) {
        const float m = chosen_v[0];
        float sum = 0.f;
        for (int s = 0; s < k; ++s) {
            sum += expf(chosen_v[s] - m);
        }
        for (int s = 0; s < k; ++s) {
            ids[(size_t)row * k + s] = chosen_i[s];
            weights[(size_t)row * k + s] = expf(chosen_v[s] - m) / sum;
        }
    }
}

// The same routing for up to 512 experts and k up to 32, into one buffer (the ids as f32, then the weights, rows * k
// each): a lane's logits in registers, read once; k rounds of the warp's argmax (the lower index on a tie), the
// winning lane masking its value; lane s keeps the s-th choice, and the softmax over the choices is a warp sum.
#define TOPK_PER_LANE 16
extern "C" __global__ void topk_softmax_reg_f32(const float *logits, float *out, int rows, int E, int k) {
    const int row = blockIdx.x;
    const int lane = threadIdx.x;
    if (row >= rows) {
        return;
    }
    const float *l = logits + (size_t)row * E;
    float v[TOPK_PER_LANE];
#pragma unroll
    for (int i = 0; i < TOPK_PER_LANE; ++i) {
        const int e = lane + 32 * i;
        v[i] = e < E ? l[e] : -INFINITY;
    }
    float mine_v = -INFINITY;
    int mine_i = 0;
    for (int s = 0; s < k; ++s) {
        // The lane's best: its slots are in increasing index, so the first of equal values is the lower index.
        float best = -INFINITY;
        int best_i = 0x7fffffff;
#pragma unroll
        for (int i = 0; i < TOPK_PER_LANE; ++i) {
            if (v[i] > best) {
                best = v[i];
                best_i = lane + 32 * i;
            }
        }
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffff, best, o);
            const int oi = __shfl_xor_sync(0xffffffff, best_i, o);
            if (ov > best || (ov == best && oi < best_i)) {
                best = ov;
                best_i = oi;
            }
        }
        if ((best_i & 31) == lane) {
#pragma unroll
            for (int i = 0; i < TOPK_PER_LANE; ++i) {
                if (i == (best_i >> 5)) {
                    v[i] = -INFINITY;
                }
            }
        }
        if (lane == s) {
            mine_v = best;
            mine_i = best_i;
        }
    }
    const float m = __shfl_sync(0xffffffff, mine_v, 0);
    const float ex = lane < k ? expf(mine_v - m) : 0.f;
    float sum = ex;
    for (int o = 16; o > 0; o >>= 1) {
        sum += __shfl_xor_sync(0xffffffff, sum, o);
    }
    if (lane < k) {
        out[(size_t)row * k + lane] = (float)mine_i;
        out[(size_t)rows * k + (size_t)row * k + lane] = ex / sum;
    }
}

// out = silu(g) * u, element by element.
extern "C" __global__ void silu_mul_f32(const float *g, const float *u, float *out, size_t n) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = silu_f(g[i]) * u[i];
    }
}

// out[r][i] = silu(x[r][i] * scale) for the first `width` of each row of x (rows, stride).
extern "C" __global__ void silu_scaled_prefix_f32(const float *x, float *out, int rows, int stride, int width,
                                                  float scale) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)rows * width) {
        return;
    }
    const size_t r = i / width;
    const int j = i % width;
    out[i] = silu_f(x[r * stride + j] * scale);
}

// out[t][j] = sum_i w[t][i] * y[t][i][j]: y (T, k, n), w (T, k).
extern "C" __global__ void weighted_sum_f32(const float *y, const float *w, float *out, int T, int k, int n) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)T * n) {
        return;
    }
    const size_t t = i / n;
    const int j = i % n;
    float acc = 0.f;
    for (int s = 0; s < k; ++s) {
        acc += w[t * k + s] * y[(t * k + s) * n + j];
    }
    out[i] = acc;
}

// out[t] = base[t] + y[t] * sigmoid(x[t] . v): a gated branch added to a row (the shared expert's gate). One block per
// row, blockDim.x a multiple of 32.
extern "C" __global__ void add_gated_f32(const float *base, const float *y, const float *x, const float *v, float *out,
                                         int n) {
    const int t = blockIdx.x;
    const float *xr = x + (size_t)t * n;
    float dot = 0.f;
    for (int j = threadIdx.x; j < n; j += blockDim.x) {
        dot += xr[j] * v[j];
    }
    __shared__ float red[32];
    for (int o = 16; o > 0; o >>= 1) {
        dot += __shfl_xor_sync(0xffffffff, dot, o);
    }
    if (threadIdx.x % 32 == 0) {
        red[threadIdx.x / 32] = dot;
    }
    __syncthreads();
    if (threadIdx.x < 32) {
        float s = threadIdx.x < blockDim.x / 32 ? red[threadIdx.x] : 0.f;
        for (int o = 16; o > 0; o >>= 1) {
            s += __shfl_xor_sync(0xffffffff, s, o);
        }
        if (threadIdx.x == 0) {
            red[0] = s;
        }
    }
    __syncthreads();
    const float g = sigmoid_f(red[0]);
    for (int j = threadIdx.x; j < n; j += blockDim.x) {
        const size_t at = (size_t)t * n + j;
        out[at] = base[at] + y[at] * g;
    }
}

// Per-head RMS norms of queries and keys, then GPT-NeoX rotary embedding over each head's first `rot` dims (pairs i
// and i + rot/2) at positions pos0 + t. qg is (T, H, 2D), each head's query then its gate; k is (T, Hk, D). Writes q
// (T, H, D) and k_out (T, Hk, D). One block of D threads per (token, head), queries' heads first.
extern "C" __global__ void qk_norm_rope_f32(const float *qg, const float *k, const float *q_norm, const float *k_norm,
                                            const float *inv_freq, float *q, float *k_out, int T, int H, int Hk, int D,
                                            int rot, int pos0, float eps) {
    const int b = blockIdx.x;
    const int j = threadIdx.x;
    const bool is_q = b < T * H;
    const int t = is_q ? b / H : (b - T * H) / Hk;
    const int head = is_q ? b % H : (b - T * H) % Hk;
    const float x = is_q ? qg[((size_t)t * H + head) * 2 * D + j] : k[((size_t)t * Hk + head) * D + j];
    __shared__ float red[32];
    __shared__ float y[1024];
    float sq = x * x;
    for (int o = 16; o > 0; o >>= 1) {
        sq += __shfl_xor_sync(0xffffffff, sq, o);
    }
    if (j % 32 == 0) {
        red[j / 32] = sq;
    }
    __syncthreads();
    if (j < 32) {
        float s = j < D / 32 ? red[j] : 0.f;
        for (int o = 16; o > 0; o >>= 1) {
            s += __shfl_xor_sync(0xffffffff, s, o);
        }
        if (j == 0) {
            red[0] = s;
        }
    }
    __syncthreads();
    const float w = is_q ? q_norm[j] : k_norm[j];
    y[j] = x * rsqrtf(red[0] / D + eps) * w;
    __syncthreads();
    float out = y[j];
    const int half = rot / 2;
    if (j < rot) {
        const int i = j < half ? j : j - half;
        const float angle = (float)(pos0 + t) * inv_freq[i];
        const float c = cosf(angle), s = sinf(angle);
        out = j < half ? y[j] * c - y[j + half] * s : y[j - half] * s + y[j] * c;
    }
    if (is_q) {
        q[((size_t)t * H + head) * D + j] = out;
    } else {
        k_out[((size_t)t * Hk + head) * D + j] = out;
    }
}

// A cache element as f32, and back.
__device__ __forceinline__ float cache_load(float v) { return v; }
__device__ __forceinline__ float cache_load(__half v) { return __half2float(v); }
__device__ __forceinline__ float cache_load(__nv_fp8_e4m3 v) { return float(v); }
__device__ __forceinline__ void cache_store(float *p, float v) { *p = v; }
__device__ __forceinline__ void cache_store(__half *p, float v) { *p = __float2half_rn(v); }
// e4m3, saturated at its largest finite value (448): Qwen4's keys and values reach about 90.
__device__ __forceinline__ void cache_store(__nv_fp8_e4m3 *p, float v) { *p = __nv_fp8_e4m3(v); }

// Writes the rows k_new and v_new (T, Hk, D) at positions pos0.. of the cache (2, Hk, cap, D): keys, then values, in
// the cache's type C.
template <typename C>
__device__ void kv_write(C *cache, const float *k_new, const float *v_new, int T, int Hk, int D, int cap, int pos0) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t n = (size_t)T * Hk * D;
    if (i >= 2 * n) {
        return;
    }
    const int which = i >= n;
    const size_t r = i - which * n;
    const int t = r / ((size_t)Hk * D);
    const int h = (r / D) % Hk;
    const int d = r % D;
    const float v = which ? v_new[r] : k_new[r];
    cache_store(&cache[(((size_t)which * Hk + h) * cap + pos0 + t) * D + d], v);
}

extern "C" __global__ void kv_write_f32(float *cache, const float *k_new, const float *v_new, int T, int Hk, int D,
                                        int cap, int pos0) {
    kv_write(cache, k_new, v_new, T, Hk, D, cap, pos0);
}

extern "C" __global__ void kv_write_f16(__half *cache, const float *k_new, const float *v_new, int T, int Hk, int D,
                                        int cap, int pos0) {
    kv_write(cache, k_new, v_new, T, Hk, D, cap, pos0);
}

extern "C" __global__ void kv_write_f8e4m3(__nv_fp8_e4m3 *cache, const float *k_new, const float *v_new, int T, int Hk,
                                           int D, int cap, int pos0) {
    kv_write(cache, k_new, v_new, T, Hk, D, cap, pos0);
}

// Causal attention of queries q (T, H, D) over the cache (2, Hk, cap, D): token t sees positions 0 ..= pos0 + t; query
// head h reads key and value head h / (H / Hk). The output is multiplied by sigmoid of the head's gate (qg's second D
// of each head) and written (T, H * D). One block of 8 warps per (token, head); each warp takes every eighth key with an
// online softmax, and the warps are merged at the end. D is 32 * DPL; the cache's elements are C (f32, f16 or e4m3).
// With `sel` (T, n_sel), token t sees only the positions of its row (0xffffffff for none), as QSA picks them.
// With `nsplit` > 1 (a decode step: few blocks for many positions) block (t * H + h, s) takes the s-th of nsplit runs of
// the positions and writes its maximum, sum and unnormalized output to `part` (a row of D + 2 a (t, h, s)), which
// attention_combine merges.
template <int DPL, typename C>
__device__ void attention_gated(const float *q, const C *cache, const float *qg, float *out, int T, int H, int Hk,
                                int cap, int pos0, float scale, const uint32_t *sel, int n_sel, int nsplit,
                                float *part) {
    constexpr int D = 32 * DPL;
    constexpr int WARPS = 8;
    const int t = blockIdx.x / H;
    const int h = blockIdx.x % H;
    const int hk = h / (H / Hk);
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const float *qr = q + ((size_t)t * H + h) * D;
    float qv[DPL];
#pragma unroll
    for (int i = 0; i < DPL; ++i) {
        qv[i] = qr[i * 32 + lane];
    }
    const C *keys = cache + (size_t)hk * cap * D;
    const C *values = cache + ((size_t)Hk + hk) * cap * D;
    const int len = pos0 + t + 1;
    float m = -INFINITY, l = 0.f;
    float acc[DPL];
#pragma unroll
    for (int i = 0; i < DPL; ++i) {
        acc[i] = 0.f;
    }
    const uint32_t *row = sel ? sel + (size_t)t * n_sel : nullptr;
    const int n = sel ? n_sel : len;
    const int run = (n + nsplit - 1) / nsplit;
    const int lo = blockIdx.y * run;
    const int hi = min(n, lo + run);
    for (int jj = lo + warp; jj < hi; jj += WARPS) {
        const uint32_t j = row ? row[jj] : (uint32_t)jj;
        if (j == 0xffffffffu) {
            continue;
        }
        const C *kr = keys + (size_t)j * D;
        float dot = 0.f;
#pragma unroll
        for (int i = 0; i < DPL; ++i) {
            dot += qv[i] * cache_load(kr[i * 32 + lane]);
        }
        for (int o = 16; o > 0; o >>= 1) {
            dot += __shfl_xor_sync(0xffffffff, dot, o);
        }
        const float s = dot * scale;
        const float nm = fmaxf(m, s);
        const float old = expf(m - nm);
        const float p = expf(s - nm);
        const C *vr = values + (size_t)j * D;
#pragma unroll
        for (int i = 0; i < DPL; ++i) {
            acc[i] = acc[i] * old + p * cache_load(vr[i * 32 + lane]);
        }
        l = l * old + p;
        m = nm;
    }
    __shared__ float wm[WARPS], wl[WARPS];
    __shared__ float wacc[WARPS][D];
    if (lane == 0) {
        wm[warp] = m;
        wl[warp] = l;
    }
#pragma unroll
    for (int i = 0; i < DPL; ++i) {
        wacc[warp][i * 32 + lane] = acc[i];
    }
    __syncthreads();
    float M = -INFINITY;
    for (int w = 0; w < WARPS; ++w) {
        M = fmaxf(M, wm[w]);
    }
    float L = 0.f;
    for (int w = 0; w < WARPS; ++w) {
        L += wm[w] == -INFINITY ? 0.f : wl[w] * expf(wm[w] - M);
    }
    if (nsplit > 1) {
        float *pr = part + (((size_t)t * H + h) * nsplit + blockIdx.y) * (D + 2);
        if (threadIdx.x == 0) {
            pr[0] = M;
            pr[1] = L;
        }
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            float o = 0.f;
            for (int w = 0; w < WARPS; ++w) {
                o += wm[w] == -INFINITY ? 0.f : wacc[w][d] * expf(wm[w] - M);
            }
            pr[2 + d] = o;
        }
        return;
    }
    const float *gate = qg + ((size_t)t * H + h) * 2 * D + D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float o = 0.f;
        for (int w = 0; w < WARPS; ++w) {
            o += wm[w] == -INFINITY ? 0.f : wacc[w][d] * expf(wm[w] - M);
        }
        const float g = gate[d];
        out[((size_t)t * H + h) * D + d] = o / L / (1.f + expf(-g));
    }
}

// The splits of attention_gated merged: a block per (token, head), its D outputs gated.
extern "C" __global__ void attention_combine(const float *part, const float *qg, float *out, int T, int H, int D,
                                             int nsplit) {
    const int th = blockIdx.x;
    const float *pr = part + (size_t)th * nsplit * (D + 2);
    float M = -INFINITY;
    for (int s = 0; s < nsplit; ++s) {
        M = fmaxf(M, pr[s * (D + 2)]);
    }
    float L = 0.f;
    for (int s = 0; s < nsplit; ++s) {
        const float m = pr[s * (D + 2)];
        L += m == -INFINITY ? 0.f : pr[s * (D + 2) + 1] * expf(m - M);
    }
    const float *gate = qg + (size_t)th * 2 * D + D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float o = 0.f;
        for (int s = 0; s < nsplit; ++s) {
            const float m = pr[s * (D + 2)];
            o += m == -INFINITY ? 0.f : pr[s * (D + 2) + 2 + d] * expf(m - M);
        }
        out[(size_t)th * D + d] = o / L / (1.f + expf(-gate[d]));
    }
}

#define ATTN_KERNEL(DPL)                                                                                               \
    extern "C" __global__ void attention_gated_f32_d##DPL(const float *q, const float *cache, const float *qg,         \
                                                           float *out, int T, int H, int Hk, int cap, int pos0,        \
                                                           float scale, const uint32_t *sel, int n_sel, int nsplit,    \
                                                           float *part) {                                              \
        attention_gated<DPL, float>(q, cache, qg, out, T, H, Hk, cap, pos0, scale, sel, n_sel, nsplit, part);          \
    }                                                                                                                  \
    extern "C" __global__ void attention_gated_f16_d##DPL(const float *q, const __half *cache, const float *qg,        \
                                                           float *out, int T, int H, int Hk, int cap, int pos0,        \
                                                           float scale, const uint32_t *sel, int n_sel, int nsplit,    \
                                                           float *part) {                                              \
        attention_gated<DPL, __half>(q, cache, qg, out, T, H, Hk, cap, pos0, scale, sel, n_sel, nsplit, part);         \
    }                                                                                                                  \
    extern "C" __global__ void attention_gated_f8e4m3_d##DPL(const float *q, const __nv_fp8_e4m3 *cache,              \
                                                              const float *qg, float *out, int T, int H, int Hk,       \
                                                              int cap, int pos0, float scale, const uint32_t *sel,     \
                                                              int n_sel, int nsplit, float *part) {                    \
        attention_gated<DPL, __nv_fp8_e4m3>(q, cache, qg, out, T, H, Hk, cap, pos0, scale, sel, n_sel, nsplit, part);  \
    }

ATTN_KERNEL(2)
ATTN_KERNEL(4)
ATTN_KERNEL(8)

// The same attention for a prompt, on the tensor cores (f16 products, f32 sums), as flash attention, over an f16
// cache (2, Hk, cap, D): the cache itself, or for an f32 cache a copy attn_kv_half makes of its first positions.
//
// A block per key/value head and run of tokens holds 64 query rows (each token's query heads that read that key/value
// head) in 4 warps of 16. Tiles of ATTN_BK positions' keys and values are copied into shared memory as they lie
// (cp.async, two buffers in turn: the next tile's copy runs while this one is read; positions past the block's last
// filled with zeros, never read from the cache) and read by every row: the keys as the score product's B, the values
// by ldmatrix.trans as the output product's. Each warp keeps its rows' scores, running maxima and sums and outputs in
// registers, in the layouts of mma.m16n8k16. Dynamic shared memory: attn_mma_smem(D) bytes. Rows past the last token
// are computed (on that token's keys) and not written.
constexpr int ATTN_ROWS = 64;
constexpr int ATTN_BK = 16;

__host__ __device__ constexpr int attn_mma_smem(int D) {
    return (ATTN_ROWS * (D + 8) + 4 * ATTN_BK * (D + 8)) * 2;
}

// An f32 or fp8 cache's positions 0 .. n in f16, as (2, Hk, n_pad, D): its keys and values as they lie, zeros from n
// to n_pad.
template <int D, typename C>
__device__ void attn_kv_half(const C *cache, __half *kv, int Hk, int cap, int n, int n_pad) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t plane = (size_t)n_pad * D;
    if (i >= 2 * Hk * plane) {
        return;
    }
    const size_t which = i / plane;  // the (keys or values, head) plane
    const int p = (i % plane) / D;
    const int d = i % D;
    kv[i] = __float2half_rn(p < n ? cache_load(cache[(which * cap + p) * D + d]) : 0.f);
}

__device__ __forceinline__ uint32_t attn_pack(float lo, float hi) {
    __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<uint32_t *>(&h);
}

__device__ __forceinline__ void attn_mma(float c[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
#if __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
        "{%0, %1, %2, %3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    __trap();
#endif
}

// 16 bytes from global to shared memory, or zeros (`fill` false: nothing is read).
__device__ __forceinline__ void attn_copy16(void *dst, const void *src, bool fill) {
#if __CUDA_ARCH__ >= 800
    const unsigned d = (unsigned)__cvta_generic_to_shared(dst);
    const int bytes = fill ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(d), "l"(src), "r"(bytes));
#else
    *reinterpret_cast<uint4 *>(dst) = fill ? *reinterpret_cast<const uint4 *>(src) : make_uint4(0, 0, 0, 0);
#endif
}

__device__ __forceinline__ void attn_copy_commit() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;");
#endif
}

// Wait for all but the last `N` committed copies.
template <int N>
__device__ __forceinline__ void attn_copy_wait() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;" ::"n"(N));
#endif
}

// Two output tiles' B fragments (dims n0 .. n0 + 16) from 16 positions' rows of values: ldmatrix's transpose of the
// four 8 by 8 blocks, positions 0-7 and 8-15 of each 8 dims.
__device__ __forceinline__ void attn_ldmatrix_t(uint32_t r[4], const __half *row) {
#if __CUDA_ARCH__ >= 800
    const unsigned a = (unsigned)__cvta_generic_to_shared(row);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(a));
#else
    __trap();
#endif
}

template <int D>
__device__ void attention_gated_mma(const float *q, const __half *kv, const float *qg, float *out, int T, int H, int Hk,
                                    int cap, int pos0, float scale) {
    constexpr int QS = D + 8;        // row stride of the queries, keys and values in shared memory (halves)
    constexpr int NT = ATTN_BK / 8;  // score tiles of 8 positions a warp
    constexpr int DT = D / 8;        // output tiles of 8 dims
    extern __shared__ __align__(16) unsigned char attn_smem[];
    __half *sq = reinterpret_cast<__half *>(attn_smem);
    __half *sk0 = sq + ATTN_ROWS * QS;      // two buffers of keys
    __half *sv0 = sk0 + 2 * ATTN_BK * QS;   // and of values

    const int G = H / Hk;            // query heads a key/value head serves
    const int TQ = ATTN_ROWS / G;    // tokens a block
    // The last tokens' blocks, which see the most keys, first.
    const int t0 = (gridDim.x - 1 - blockIdx.x) * TQ;
    const int hk = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid / 32;
    const int lane = tid % 32;
    const int g = lane / 4;          // the fragment's row (and row + 8)
    const int tig = lane % 4;        // its column pair
    const int last = min(t0 + TQ, T) - 1;
    const int keys_end = pos0 + last + 1;  // the block's rows see no position past this
    const __half *keys = kv + (size_t)hk * cap * D;
    const __half *values = kv + ((size_t)Hk + hk) * cap * D;

    // A tile's copy: ATTN_BK positions' keys and values, D halves each (D / 8 pieces of 16 bytes).
    auto stage = [&](int kb, int buf) {
        __half *sk = sk0 + buf * ATTN_BK * QS;
        __half *sv = sv0 + buf * ATTN_BK * QS;
        for (int i = tid; i < 2 * ATTN_BK * D / 8; i += blockDim.x) {
            const int which = i / (ATTN_BK * D / 8);
            const int j = i % (ATTN_BK * D / 8);
            const int n = j / (D / 8);
            const int d = (j % (D / 8)) * 8;
            const bool fill = kb + n < keys_end;
            const size_t at = (size_t)(fill ? kb + n : 0) * D + d;
            attn_copy16((which ? sv : sk) + n * QS + d, (which ? values : keys) + at, fill);
        }
        attn_copy_commit();
    };
    stage(0, 0);

    // The queries, scaled for exp2: row r is token t0 + r / G, head hk * G + r % G.
    const float qscale = scale * 1.4426950408889634f;
    for (int i = tid; i < ATTN_ROWS * D / 2; i += blockDim.x) {
        const int r = i / (D / 2);
        const int d = (i % (D / 2)) * 2;
        const int t = min(t0 + r / G, T - 1);
        const float2 v = *reinterpret_cast<const float2 *>(q + ((size_t)t * H + hk * G + r % G) * D + d);
        *reinterpret_cast<__half2 *>(sq + r * QS + d) = __floats2half2_rn(v.x * qscale, v.y * qscale);
    }

    const int row0 = warp * 16 + g;  // the thread's two rows: row0 and row0 + 8
    const int lim0 = pos0 + min(t0 + row0 / G, T - 1);
    const int lim1 = pos0 + min(t0 + (row0 + 8) / G, T - 1);
    float o[DT][4];
#pragma unroll
    for (int i = 0; i < DT; ++i) {
        o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
    }
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;
    // ldmatrix's rows: lanes 0-7 positions 0-7 of the first 8 dims, 8-15 positions 8-15, 16-31 the same of the next 8.
    const int lrow = lane % 16;
    const int lcol = (lane / 16) * 8;

    for (int kb = 0, buf = 0; kb < keys_end; kb += ATTN_BK, buf ^= 1) {
        // The next tile's copy into the other buffer, which every warp finished reading at the last tile's end.
        if (kb + ATTN_BK < keys_end) {
            stage(kb + ATTN_BK, buf ^ 1);
            attn_copy_wait<1>();
        } else {
            attn_copy_wait<0>();
        }
        __syncthreads();  // this tile's copy (and at the first, the queries) seen by every thread
        const __half *sk = sk0 + buf * ATTN_BK * QS;
        const __half *sv = sv0 + buf * ATTN_BK * QS;

        // Scores: the warp's 16 rows by the tile's positions.
        float sc[NT][4];
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            sc[nt][0] = sc[nt][1] = sc[nt][2] = sc[nt][3] = 0.f;
        }
        const __half *qa = sq + (warp * 16 + g) * QS + 2 * tig;
#pragma unroll 4
        for (int kd = 0; kd < D; kd += 16) {
            uint32_t a[4];
            a[0] = *reinterpret_cast<const uint32_t *>(qa + kd);
            a[1] = *reinterpret_cast<const uint32_t *>(qa + 8 * QS + kd);
            a[2] = *reinterpret_cast<const uint32_t *>(qa + kd + 8);
            a[3] = *reinterpret_cast<const uint32_t *>(qa + 8 * QS + kd + 8);
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                const __half *kp = sk + (nt * 8 + g) * QS + kd + 2 * tig;
                attn_mma(sc[nt], a, *reinterpret_cast<const uint32_t *>(kp),
                         *reinterpret_cast<const uint32_t *>(kp + 8));
            }
        }

        // The causal mask, then the online softmax per row (a row's values are spread over the 4 threads of a g).
        float x0 = -INFINITY, x1 = -INFINITY;
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const int p = kb + nt * 8 + 2 * tig;
            if (p > lim0) sc[nt][0] = -INFINITY;
            if (p + 1 > lim0) sc[nt][1] = -INFINITY;
            if (p > lim1) sc[nt][2] = -INFINITY;
            if (p + 1 > lim1) sc[nt][3] = -INFINITY;
            x0 = fmaxf(x0, fmaxf(sc[nt][0], sc[nt][1]));
            x1 = fmaxf(x1, fmaxf(sc[nt][2], sc[nt][3]));
        }
        x0 = fmaxf(x0, __shfl_xor_sync(0xffffffff, x0, 1));
        x0 = fmaxf(x0, __shfl_xor_sync(0xffffffff, x0, 2));
        x1 = fmaxf(x1, __shfl_xor_sync(0xffffffff, x1, 1));
        x1 = fmaxf(x1, __shfl_xor_sync(0xffffffff, x1, 2));
        // A row whose positions all lie past this tile's start has none here: keep its maximum.
        const float n0 = fmaxf(m0, x0), n1 = fmaxf(m1, x1);
        const float a0 = n0 == -INFINITY ? 1.f : exp2f(m0 - n0);
        const float a1 = n1 == -INFINITY ? 1.f : exp2f(m1 - n1);
        m0 = n0;
        m1 = n1;
        uint32_t pa[ATTN_BK / 16][4];
        float r0 = 0.f, r1 = 0.f;
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const float p0 = n0 == -INFINITY ? 0.f : exp2f(sc[nt][0] - n0);
            const float p1 = n0 == -INFINITY ? 0.f : exp2f(sc[nt][1] - n0);
            const float p2 = n1 == -INFINITY ? 0.f : exp2f(sc[nt][2] - n1);
            const float p3 = n1 == -INFINITY ? 0.f : exp2f(sc[nt][3] - n1);
            r0 += p0 + p1;
            r1 += p2 + p3;
            // Two score tiles of 8 positions are one A fragment of 16.
            pa[nt / 2][(nt % 2) * 2] = attn_pack(p0, p1);
            pa[nt / 2][(nt % 2) * 2 + 1] = attn_pack(p2, p3);
        }
        l0 = l0 * a0 + r0;
        l1 = l1 * a1 + r1;
#pragma unroll
        for (int i = 0; i < DT; ++i) {
            o[i][0] *= a0;
            o[i][1] *= a0;
            o[i][2] *= a1;
            o[i][3] *= a1;
        }
        // Outputs: the probabilities by the values, two output tiles a load.
#pragma unroll
        for (int ks = 0; ks < ATTN_BK / 16; ++ks) {
#pragma unroll
            for (int i = 0; i < DT; i += 2) {
                uint32_t b[4];
                attn_ldmatrix_t(b, sv + (ks * 16 + lrow) * QS + i * 8 + lcol);
                attn_mma(o[i], pa[ks], b[0], b[1]);
                attn_mma(o[i + 1], pa[ks], b[2], b[3]);
            }
        }
        __syncthreads();  // this tile is read by every warp before its buffer takes the tile after next
    }

    l0 += __shfl_xor_sync(0xffffffff, l0, 1);
    l0 += __shfl_xor_sync(0xffffffff, l0, 2);
    l1 += __shfl_xor_sync(0xffffffff, l1, 1);
    l1 += __shfl_xor_sync(0xffffffff, l1, 2);
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int r = row0 + half * 8;
        const int t = t0 + r / G;
        if (t >= T) {
            continue;
        }
        const int h = hk * G + r % G;
        const float inv = 1.f / (half ? l1 : l0);
        const float *gate = qg + ((size_t)t * H + h) * 2 * D + D;
        float *dst = out + ((size_t)t * H + h) * D;
#pragma unroll
        for (int i = 0; i < DT; ++i) {
            const int d = i * 8 + 2 * tig;
            const float2 gv = *reinterpret_cast<const float2 *>(gate + d);
            float2 v;
            v.x = o[i][half * 2] * inv / (1.f + expf(-gv.x));
            v.y = o[i][half * 2 + 1] * inv / (1.f + expf(-gv.y));
            *reinterpret_cast<float2 *>(dst + d) = v;
        }
    }
}

#define ATTN_MMA_KERNEL(D)                                                                                             \
    extern "C" __global__ void attn_kv_half_d##D(const float *cache, __half *kv, int Hk, int cap, int n, int n_pad) {  \
        attn_kv_half<D, float>(cache, kv, Hk, cap, n, n_pad);                                                          \
    }                                                                                                                  \
    extern "C" __global__ void attn_kv_half_f8e4m3_d##D(const __nv_fp8_e4m3 *cache, __half *kv, int Hk, int cap, int n, \
                                                        int n_pad) {                                                   \
        attn_kv_half<D, __nv_fp8_e4m3>(cache, kv, Hk, cap, n, n_pad);                                                  \
    }                                                                                                                  \
    extern "C" __global__ void __launch_bounds__(128) attention_gated_mma_f16_d##D(                                    \
        const float *q, const __half *kv, const float *qg, float *out, int T, int H, int Hk, int cap, int pos0,        \
        float scale) {                                                                                                 \
        attention_gated_mma<D>(q, kv, qg, out, T, H, Hk, cap, pos0, scale);                                            \
    }

ATTN_MMA_KERNEL(64)
ATTN_MMA_KERNEL(128)
ATTN_MMA_KERNEL(256)

// QSA's choice (Qwen4's sparse attention): token t (at position pos0 + t) sees the (p + 1) / block blocks that end at
// or before it, scored in its row of `scores` (T, ld); it attends to the positions of its `picks` best blocks and of its
// own incomplete block, written to its row of `out` (T, n_sel = picks * block + block - 1), u32::MAX after them. Up to
// `picks` blocks it attends to every position up to its own. A block per token: a radix select of the picks-th best
// score (four passes of 8 bits over the scores' order-keeping bits), then the blocks above it and as many as are wanted
// of those equal to it.
__device__ __forceinline__ uint32_t qsa_key(float f) {
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// An exclusive prefix sum of each thread's `v` over the block (at most 1024 threads), `sums` 32 words of shared
// memory; every thread of the block calls it.
__device__ uint32_t block_exclusive_scan(uint32_t v, uint32_t *sums) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int warps = (blockDim.x + 31) >> 5;
    uint32_t incl = v;
    for (int d = 1; d < 32; d <<= 1) {
        const uint32_t up = __shfl_up_sync(0xffffffffu, incl, d);
        if (lane >= d) {
            incl += up;
        }
    }
    __syncthreads();
    if (lane == 31) {
        sums[warp] = incl;
    }
    __syncthreads();
    if (warp == 0) {
        const uint32_t x = lane < warps ? sums[lane] : 0u;
        uint32_t w = x;
        for (int d = 1; d < 32; d <<= 1) {
            const uint32_t up = __shfl_up_sync(0xffffffffu, w, d);
            if (lane >= d) {
                w += up;
            }
        }
        sums[lane] = w - x;
    }
    __syncthreads();
    return sums[warp] + incl - v;
}

extern "C" __global__ void qsa_select_f32(const float *scores, int ld, int T, int pos0, int block, int picks,
                                          int n_sel, uint32_t *out) {
    const int t = blockIdx.x;
    if (t >= T) {
        return;
    }
    const int tid = threadIdx.x;
    const int nt = blockDim.x;
    const int p = pos0 + t;
    const int visible = (p + 1) / block;
    uint32_t *o = out + (size_t)t * n_sel;
    for (int i = tid; i < n_sel; i += nt) {
        o[i] = 0xffffffffu;
    }
    __syncthreads();
    if (visible <= picks) {
        for (int i = tid; i <= p; i += nt) {
            o[i] = (uint32_t)i;
        }
        return;
    }
    const float *row = scores + (size_t)t * ld;
    __shared__ uint32_t hist[2048];
    __shared__ uint32_t prefix, mask;
    __shared__ int need;  // of the scores matching the prefix, how many of the best are still to take
    if (tid == 0) {
        prefix = 0;
        mask = 0;
        need = picks;
    }
    // Three passes: bits 21-31, 10-20, 0-9.
    for (int pass = 0; pass < 3; ++pass) {
        const int shift = pass == 0 ? 21 : (pass == 1 ? 10 : 0);
        const uint32_t bins = pass == 2 ? 1024u : 2048u;
        for (int i = tid; i < (int)bins; i += nt) {
            hist[i] = 0;
        }
        __syncthreads();
        const uint32_t pf = prefix, mk = mask;
        for (int i = tid; i < visible; i += nt) {
            const uint32_t k = qsa_key(row[i]);
            if ((k & mk) == pf) {
                atomicAdd(&hist[(k >> shift) & (bins - 1)], 1u);
            }
        }
        __syncthreads();
        // The bin holding the need-th best, from the top: a warp's lanes sum 64 bins each (32 in the last pass), then
        // lane 0 finds the lane's range and the bin in it.
        if (tid < 32) {
            const int per_lane = bins / 32;
            uint32_t mine = 0;
            for (int i = 0; i < per_lane; ++i) {
                mine += hist[bins - 1 - (tid * per_lane + i)];
            }
            __shared__ uint32_t lane_sum[32];
            lane_sum[tid] = mine;
            __syncwarp();
            if (tid == 0) {
                int left = need;
                for (int l = 0; l < 32; ++l) {
                    if ((int)lane_sum[l] < left) {
                        left -= lane_sum[l];
                        continue;
                    }
                    for (int i = 0; i < per_lane; ++i) {
                        const int b = bins - 1 - (l * per_lane + i);
                        if ((int)hist[b] >= left) {
                            prefix |= (uint32_t)b << shift;
                            mask |= (bins - 1) << shift;
                            need = left;
                            break;
                        }
                        left -= hist[b];
                    }
                    break;
                }
            }
        }
        __syncthreads();
    }
    // `prefix` is the picks-th best score's key: every block above it, and the first `need` (by index) of those equal
    // to it, so the picks are the same from run to run (scores of 0 tie often). They go out in block order, so the
    // attention over them sums in the same order too: bitmaps of the blocks above and equal, the equal ones' ranks and
    // then the picks' places from scans over the bitmaps' words.
    extern __shared__ uint32_t qsa_bits[];
    const int words = (visible + 31) / 32;
    uint32_t *above = qsa_bits;
    uint32_t *equal = qsa_bits + words;
    for (int w = tid; w < words; w += nt) {
        above[w] = 0;
        equal[w] = 0;
    }
    __syncthreads();
    const uint32_t threshold = prefix;
    const int equal_wanted = need;
    for (int i = tid; i < visible; i += nt) {
        const uint32_t k = qsa_key(row[i]);
        if (k > threshold) {
            atomicOr(&above[i >> 5], 1u << (i & 31));
        } else if (k == threshold) {
            atomicOr(&equal[i >> 5], 1u << (i & 31));
        }
    }
    __syncthreads();
    // Each thread a run of words: the first `equal_wanted` equal blocks join those above.
    const int per = (words + nt - 1) / nt;
    const int w0 = min(tid * per, words), w1 = min(w0 + per, words);
    __shared__ uint32_t scan_sums[32];
    uint32_t mine = 0;
    for (int w = w0; w < w1; ++w) {
        mine += __popc(equal[w]);
    }
    int rank = (int)block_exclusive_scan(mine, scan_sums);
    for (int w = w0; w < w1 && rank < equal_wanted; ++w) {
        uint32_t e = equal[w];
        while (e && rank < equal_wanted) {
            const uint32_t low = e & (~e + 1u);
            above[w] |= low;
            e ^= low;
            ++rank;
        }
    }
    __syncthreads();
    mine = 0;
    for (int w = w0; w < w1; ++w) {
        mine += __popc(above[w]);
    }
    int s = (int)block_exclusive_scan(mine, scan_sums);
    for (int w = w0; w < w1; ++w) {
        uint32_t a = above[w];
        while (a) {
            const int i = w * 32 + __ffs(a) - 1;
            a &= a - 1;
            for (int m = 0; m < block; ++m) {
                o[s * block + m] = (uint32_t)(i * block + m);
            }
            ++s;
        }
    }
    // The incomplete block's positions after the picks.
    const int tail0 = visible * block;
    for (int j = tid; tail0 + j <= p; j += nt) {
        o[picks * block + j] = (uint32_t)(tail0 + j);
    }
}

// A block's choice of the `k` largest of `n` entries (k <= n), `load(i, key, value, index)` giving entry i's order key
// (qsa_key of its value; 0 for an entry not to take), value and index; written to oi/ov (indices, value bits) in no
// order, of keys equal to the k-th any. Three radix passes over the keys (bits 21-31, 10-20, 0-9) find the k-th
// largest, a warp's lanes adding to a bin once for all of them that fall in it (logits crowd into a few bins).
template <typename Load>
__device__ void top_k_block(int n, int k, Load load, uint32_t *oi, uint32_t *ov) {
    const int tid = threadIdx.x;
    const int nt = blockDim.x;
    const int lane = tid & 31;
    __shared__ uint32_t hist[2048];
    __shared__ uint32_t lane_sum[32];
    __shared__ uint32_t prefix, mask;
    __shared__ int need, n_out, n_eq;
    if (tid == 0) {
        prefix = 0;
        mask = 0;
        need = k;
        n_out = 0;
        n_eq = 0;
    }
    for (int pass = 0; pass < 3; ++pass) {
        const int shift = pass == 0 ? 21 : (pass == 1 ? 10 : 0);
        const uint32_t bins = pass == 2 ? 1024u : 2048u;
        for (int i = tid; i < (int)bins; i += nt) {
            hist[i] = 0;
        }
        __syncthreads();
        const uint32_t pf = prefix, mk = mask;
        // a warp-uniform loop, so the whole warp matches its lanes' bins
        for (int i0 = tid - lane; i0 < n; i0 += nt) {
            const int i = i0 + lane;
            uint32_t bin = 0xffffffffu;
            if (i < n) {
                uint32_t key, idx;
                float v;
                load(i, key, v, idx);
                if ((key & mk) == pf) {
                    bin = (key >> shift) & (bins - 1);
                }
            }
            const uint32_t peers = __match_any_sync(0xffffffffu, bin);
            if (bin != 0xffffffffu && (__ffs(peers) - 1) == lane) {
                atomicAdd(&hist[bin], (uint32_t)__popc(peers));
            }
        }
        __syncthreads();
        if (tid < 32) {
            const int per_lane = bins / 32;
            uint32_t mine = 0;
            for (int i = 0; i < per_lane; ++i) {
                mine += hist[bins - 1 - (tid * per_lane + i)];
            }
            lane_sum[tid] = mine;
            __syncwarp();
            if (tid == 0) {
                int left = need;
                for (int l = 0; l < 32; ++l) {
                    if ((int)lane_sum[l] < left) {
                        left -= lane_sum[l];
                        continue;
                    }
                    for (int i = 0; i < per_lane; ++i) {
                        const int b = bins - 1 - (l * per_lane + i);
                        if ((int)hist[b] >= left) {
                            prefix |= (uint32_t)b << shift;
                            mask |= (bins - 1) << shift;
                            need = left;
                            break;
                        }
                        left -= hist[b];
                    }
                    break;
                }
            }
        }
        __syncthreads();
    }
    const uint32_t threshold = prefix;
    const int equal_wanted = need;
    for (int i = tid; i < n; i += nt) {
        uint32_t key, idx;
        float v;
        load(i, key, v, idx);
        bool take = key > threshold;
        if (!take && key == threshold) {
            take = atomicAdd(&n_eq, 1) < equal_wanted;
        }
        if (take) {
            const int s = atomicAdd(&n_out, 1);
            oi[s] = idx;
            ov[s] = __float_as_uint(v);
        }
    }
}

// The top k, first stage: chunk blockIdx.x of `chunk` entries of row blockIdx.y of `x` (R, n) gives its k largest (all
// of them where it has fewer) to a row of candidates (R, chunks, k): their indices in `ci`, their values' bits in `cv`;
// the slots past a short chunk's entries hold index 0xffffffff.
extern "C" __global__ void top_k_chunks_f32(const float *x, int n, int k, int chunk, uint32_t *ci, uint32_t *cv) {
    const int c = blockIdx.x;
    const int r = blockIdx.y;
    const int chunks = gridDim.x;
    const int start = c * chunk;
    const int len = min(chunk, n - start);
    const float *row = x + (size_t)r * n + start;
    uint32_t *oi = ci + ((size_t)r * chunks + c) * k;
    uint32_t *ov = cv + ((size_t)r * chunks + c) * k;
    if (len <= k) {
        for (int i = threadIdx.x; i < k; i += blockDim.x) {
            oi[i] = i < len ? (uint32_t)(start + i) : 0xffffffffu;
            ov[i] = __float_as_uint(i < len ? row[i] : -INFINITY);
        }
        return;
    }
    top_k_block(
        len, k,
        [&](int i, uint32_t &key, float &v, uint32_t &idx) {
            v = row[i];
            key = qsa_key(v);
            idx = (uint32_t)(start + i);
        },
        oi, ov);
}

// The top k, second stage: of row blockIdx.x's `m_c` candidates (`ci`, `cv`, a stage's rows), its k largest, and the
// values of `x` (R, n) at the `m` indices `extra`: a row of `out` is the k + m indices, then their values' bits.
extern "C" __global__ void top_k_f32(const float *x, int n, const uint32_t *ci, const uint32_t *cv, int m_c, int k,
                                     const uint32_t *extra, int m, uint32_t *out) {
    const int r = blockIdx.x;
    const float *row = x + (size_t)r * n;
    uint32_t *oi = out + (size_t)r * 2 * (k + m);
    uint32_t *ov = oi + k + m;
    for (int j = threadIdx.x; j < m; j += blockDim.x) {
        const uint32_t e = extra[j];
        oi[k + j] = e;
        ov[k + j] = __float_as_uint(e < (uint32_t)n ? row[e] : -INFINITY);
    }
    const uint32_t *ri = ci + (size_t)r * m_c;
    const uint32_t *rv = cv + (size_t)r * m_c;
    top_k_block(
        m_c, k,
        [&](int i, uint32_t &key, float &v, uint32_t &idx) {
            idx = ri[i];
            v = __uint_as_float(rv[i]);
            key = idx == 0xffffffffu ? 0u : qsa_key(v);
        },
        oi, ov);
}

// QSA's picks grouped for the tensor-core attention: the `group` tokens from t0 = blockIdx.x * group attend together
// over the union of their picks, as llama.cpp groups 8. From each token's positions (`sel`, (T, n_sel), u32::MAX for
// none) it gives the group's blocks of positions in order (`gblocks`, a row of `max_b` per group), with each block's
// mask of the group's tokens that attend to it (`gmasks`, bit i for token t0 + i) and their count (`gcount`). `bitmap`
// is a scratch row of `n_words` words per group, a byte per block.
extern "C" __global__ void qsa_group(const uint32_t *sel, int n_sel, int T, int pos0, int block, int group,
                                     uint32_t *bitmap, int n_words, uint32_t *gblocks, uint8_t *gmasks,
                                     uint32_t *gcount, int max_b) {
    const int g = blockIdx.x;
    const int t0 = g * group;
    const int tn = min(group, T - t0);
    const int tid = threadIdx.x;
    const int nt = blockDim.x;
    if (tn <= 0) {
        return;
    }
    uint32_t *bm = bitmap + (size_t)g * n_words;
    const int nb = (pos0 + t0 + tn - 1) / block + 1;  // the blocks any of the group's positions lie in
    const int nw = (nb + 3) / 4;
    for (int i = tid; i < nw; i += nt) {
        bm[i] = 0;
    }
    __syncthreads();
    for (int e = tid; e < tn * n_sel; e += nt) {
        const int i = e / n_sel;
        const uint32_t j = sel[(size_t)(t0 + i) * n_sel + e % n_sel];
        if (j != 0xffffffffu) {
            const uint32_t b = j / block;
            atomicOr(&bm[b / 4], (1u << i) << ((b % 4) * 8));
        }
    }
    __syncthreads();
    // Compaction in order: a block-wide prefix count of the marked blocks, a chunk of nt blocks at a time.
    __shared__ uint32_t warp_counts[32];
    __shared__ uint32_t base;
    if (tid == 0) {
        base = 0;
    }
    __syncthreads();
    const int lane = tid % 32, warp = tid / 32, nwarps = nt / 32;
    uint32_t *gb = gblocks + (size_t)g * max_b;
    uint8_t *gm = gmasks + (size_t)g * max_b;
    for (int c = 0; c < nb; c += nt) {
        const int b = c + tid;
        const uint32_t m = b < nb ? (bm[b / 4] >> ((b % 4) * 8)) & 0xffu : 0u;
        const uint32_t ballot = __ballot_sync(0xffffffffu, m != 0);
        if (lane == 0) {
            warp_counts[warp] = __popc(ballot);
        }
        __syncthreads();
        uint32_t before = base;
        for (int w = 0; w < warp; ++w) {
            before += warp_counts[w];
        }
        before += __popc(ballot & ((1u << lane) - 1u));
        if (m != 0 && before < (uint32_t)max_b) {
            gb[before] = (uint32_t)b;
            gm[before] = (uint8_t)m;
        }
        __syncthreads();
        if (tid == 0) {
            for (int w = 0; w < nwarps; ++w) {
                base += warp_counts[w];
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        gcount[g] = min(base, (uint32_t)max_b);
    }
}

// 8 cache values from global memory as 8 halves in shared memory: the f16 cache's by cp.async (positions past the
// group's last zero-filled), an f32 or e4m3 one's loaded and converted.
__device__ __forceinline__ void attn_stage8(__half *dst, const __half *src, bool fill) { attn_copy16(dst, src, fill); }
__device__ __forceinline__ void attn_stage8(__half *dst, const float *src, bool fill) {
    uint4 out = make_uint4(0, 0, 0, 0);
    if (fill) {
        const float4 a = *reinterpret_cast<const float4 *>(src);
        const float4 b = *reinterpret_cast<const float4 *>(src + 4);
        __half2 h[4] = {__floats2half2_rn(a.x, a.y), __floats2half2_rn(a.z, a.w), __floats2half2_rn(b.x, b.y),
                        __floats2half2_rn(b.z, b.w)};
        out = *reinterpret_cast<uint4 *>(h);
    }
    *reinterpret_cast<uint4 *>(dst) = out;
}
__device__ __forceinline__ void attn_stage8(__half *dst, const __nv_fp8_e4m3 *src, bool fill) {
    uint4 out = make_uint4(0, 0, 0, 0);
    if (fill) {
        const uint2 raw = *reinterpret_cast<const uint2 *>(src);
        const __nv_fp8_e4m3 *v = reinterpret_cast<const __nv_fp8_e4m3 *>(&raw);
        __half2 h[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            h[i] = __floats2half2_rn(float(v[2 * i]), float(v[2 * i + 1]));
        }
        out = *reinterpret_cast<uint4 *>(h);
    }
    *reinterpret_cast<uint4 *>(dst) = out;
}

// The tensor-core attention over a group's union of QSA picks (qsa_group): as attention_gated_mma, the 64 rows of a
// group of 8 tokens and a key/value head, but the key tiles are 4 of the group's blocks at a time (16 positions,
// gathered from the cache of type C), and row r sees a position when its token's bit is in the block's mask and the
// position is at or before its own.
template <int D, typename C>
__device__ void attention_gated_mma_sel(const float *q, const C *kv, const float *qg, float *out, int T, int H, int Hk,
                                        int cap, int pos0, float scale, const uint32_t *gblocks, const uint8_t *gmasks,
                                        const uint32_t *gcount, int max_b, int block) {
    constexpr int QS = D + 8;
    constexpr int NT = ATTN_BK / 8;
    constexpr int DT = D / 8;
    extern __shared__ __align__(16) unsigned char attn_smem[];
    __half *sq = reinterpret_cast<__half *>(attn_smem);
    __half *sk0 = sq + ATTN_ROWS * QS;
    __half *sv0 = sk0 + 2 * ATTN_BK * QS;
    __shared__ int spos[2][ATTN_BK];      // each tile row's position (-1 past the group's blocks)
    __shared__ uint8_t smask[2][ATTN_BK]; // and its mask of the group's tokens

    const int G = H / Hk;
    const int TQ = ATTN_ROWS / G;
    const int g = gridDim.x - 1 - blockIdx.x;  // the last tokens' groups, which have the most blocks, first
    const int t0 = g * TQ;
    const int hk = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid / 32;
    const int lane = tid % 32;
    const int gq = lane / 4;
    const int tig = lane % 4;
    const C *keys = kv + (size_t)hk * cap * D;
    const C *values = kv + ((size_t)Hk + hk) * cap * D;
    const uint32_t *gb = gblocks + (size_t)g * max_b;
    const uint8_t *gm = gmasks + (size_t)g * max_b;
    const int n_pos = (int)gcount[g] * block;  // the union's positions, a tile of ATTN_BK at a time

    auto stage = [&](int kb, int buf) {
        __half *sk = sk0 + buf * ATTN_BK * QS;
        __half *sv = sv0 + buf * ATTN_BK * QS;
        if (tid < ATTN_BK) {
            const int e = kb + tid;
            spos[buf][tid] = e < n_pos ? (int)(gb[e / block] * block + e % block) : -1;
            smask[buf][tid] = e < n_pos ? gm[e / block] : 0;
        }
        for (int i = tid; i < 2 * ATTN_BK * D / 8; i += blockDim.x) {
            const int which = i / (ATTN_BK * D / 8);
            const int j = i % (ATTN_BK * D / 8);
            const int n = j / (D / 8);
            const int d = (j % (D / 8)) * 8;
            const int e = kb + n;
            const bool fill = e < n_pos;
            const size_t pos = fill ? (size_t)(gb[e / block] * block + e % block) : 0;
            attn_stage8((which ? sv : sk) + n * QS + d, (which ? values : keys) + pos * D + d, fill);
        }
        attn_copy_commit();
    };
    stage(0, 0);

    const float qscale = scale * 1.4426950408889634f;
    for (int i = tid; i < ATTN_ROWS * D / 2; i += blockDim.x) {
        const int r = i / (D / 2);
        const int d = (i % (D / 2)) * 2;
        const int t = min(t0 + r / G, T - 1);
        const float2 v = *reinterpret_cast<const float2 *>(q + ((size_t)t * H + hk * G + r % G) * D + d);
        *reinterpret_cast<__half2 *>(sq + r * QS + d) = __floats2half2_rn(v.x * qscale, v.y * qscale);
    }

    const int row0 = warp * 16 + gq;
    const int tok0 = row0 / G, tok1 = (row0 + 8) / G;  // the rows' tokens in the group
    const int lim0 = pos0 + min(t0 + tok0, T - 1);
    const int lim1 = pos0 + min(t0 + tok1, T - 1);
    float o[DT][4];
#pragma unroll
    for (int i = 0; i < DT; ++i) {
        o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
    }
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;
    const int lrow = lane % 16;
    const int lcol = (lane / 16) * 8;

    for (int kb = 0, buf = 0; kb < n_pos; kb += ATTN_BK, buf ^= 1) {
        if (kb + ATTN_BK < n_pos) {
            stage(kb + ATTN_BK, buf ^ 1);
            attn_copy_wait<1>();
        } else {
            attn_copy_wait<0>();
        }
        __syncthreads();
        const __half *sk = sk0 + buf * ATTN_BK * QS;
        const __half *sv = sv0 + buf * ATTN_BK * QS;

        float sc[NT][4];
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            sc[nt][0] = sc[nt][1] = sc[nt][2] = sc[nt][3] = 0.f;
        }
        const __half *qa = sq + (warp * 16 + gq) * QS + 2 * tig;
#pragma unroll 4
        for (int kd = 0; kd < D; kd += 16) {
            uint32_t a[4];
            a[0] = *reinterpret_cast<const uint32_t *>(qa + kd);
            a[1] = *reinterpret_cast<const uint32_t *>(qa + 8 * QS + kd);
            a[2] = *reinterpret_cast<const uint32_t *>(qa + kd + 8);
            a[3] = *reinterpret_cast<const uint32_t *>(qa + 8 * QS + kd + 8);
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                const __half *kp = sk + (nt * 8 + gq) * QS + kd + 2 * tig;
                attn_mma(sc[nt], a, *reinterpret_cast<const uint32_t *>(kp),
                         *reinterpret_cast<const uint32_t *>(kp + 8));
            }
        }

        // Each row's picks and causal limit.
        float x0 = -INFINITY, x1 = -INFINITY;
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                const int n = nt * 8 + 2 * tig + c;
                const int p = spos[buf][n];
                const uint32_t mk = smask[buf][n];
                if (p < 0 || p > lim0 || !((mk >> tok0) & 1u)) sc[nt][c] = -INFINITY;
                if (p < 0 || p > lim1 || !((mk >> tok1) & 1u)) sc[nt][2 + c] = -INFINITY;
            }
            x0 = fmaxf(x0, fmaxf(sc[nt][0], sc[nt][1]));
            x1 = fmaxf(x1, fmaxf(sc[nt][2], sc[nt][3]));
        }
        x0 = fmaxf(x0, __shfl_xor_sync(0xffffffff, x0, 1));
        x0 = fmaxf(x0, __shfl_xor_sync(0xffffffff, x0, 2));
        x1 = fmaxf(x1, __shfl_xor_sync(0xffffffff, x1, 1));
        x1 = fmaxf(x1, __shfl_xor_sync(0xffffffff, x1, 2));
        const float n0 = fmaxf(m0, x0), n1 = fmaxf(m1, x1);
        const float a0 = n0 == -INFINITY ? 1.f : exp2f(m0 - n0);
        const float a1 = n1 == -INFINITY ? 1.f : exp2f(m1 - n1);
        m0 = n0;
        m1 = n1;
        uint32_t pa[ATTN_BK / 16][4];
        float r0 = 0.f, r1 = 0.f;
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const float p0 = n0 == -INFINITY ? 0.f : exp2f(sc[nt][0] - n0);
            const float p1 = n0 == -INFINITY ? 0.f : exp2f(sc[nt][1] - n0);
            const float p2 = n1 == -INFINITY ? 0.f : exp2f(sc[nt][2] - n1);
            const float p3 = n1 == -INFINITY ? 0.f : exp2f(sc[nt][3] - n1);
            r0 += p0 + p1;
            r1 += p2 + p3;
            pa[nt / 2][(nt % 2) * 2] = attn_pack(p0, p1);
            pa[nt / 2][(nt % 2) * 2 + 1] = attn_pack(p2, p3);
        }
        l0 = l0 * a0 + r0;
        l1 = l1 * a1 + r1;
#pragma unroll
        for (int i = 0; i < DT; ++i) {
            o[i][0] *= a0;
            o[i][1] *= a0;
            o[i][2] *= a1;
            o[i][3] *= a1;
        }
#pragma unroll
        for (int ks = 0; ks < ATTN_BK / 16; ++ks) {
#pragma unroll
            for (int i = 0; i < DT; i += 2) {
                uint32_t b[4];
                attn_ldmatrix_t(b, sv + (ks * 16 + lrow) * QS + i * 8 + lcol);
                attn_mma(o[i], pa[ks], b[0], b[1]);
                attn_mma(o[i + 1], pa[ks], b[2], b[3]);
            }
        }
        __syncthreads();
    }

    l0 += __shfl_xor_sync(0xffffffff, l0, 1);
    l0 += __shfl_xor_sync(0xffffffff, l0, 2);
    l1 += __shfl_xor_sync(0xffffffff, l1, 1);
    l1 += __shfl_xor_sync(0xffffffff, l1, 2);
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int r = row0 + half * 8;
        const int t = t0 + r / G;
        if (t >= T) {
            continue;
        }
        const int h = hk * G + r % G;
        const float inv = 1.f / (half ? l1 : l0);
        const float *gate = qg + ((size_t)t * H + h) * 2 * D + D;
        float *dst = out + ((size_t)t * H + h) * D;
#pragma unroll
        for (int i = 0; i < DT; ++i) {
            const int d = i * 8 + 2 * tig;
            const float2 gv = *reinterpret_cast<const float2 *>(gate + d);
            float2 v;
            v.x = o[i][half * 2] * inv / (1.f + expf(-gv.x));
            v.y = o[i][half * 2 + 1] * inv / (1.f + expf(-gv.y));
            *reinterpret_cast<float2 *>(dst + d) = v;
        }
    }
}

#define ATTN_MMA_SEL_KERNEL(D, NAME, C)                                                                                \
    extern "C" __global__ void __launch_bounds__(128) attention_gated_mma_sel_##NAME##_d##D(                           \
        const float *q, const C *kv, const float *qg, float *out, int T, int H, int Hk, int cap, int pos0,             \
        float scale, const uint32_t *gblocks, const uint8_t *gmasks, const uint32_t *gcount, int max_b, int block) {   \
        attention_gated_mma_sel<D, C>(q, kv, qg, out, T, H, Hk, cap, pos0, scale, gblocks, gmasks, gcount, max_b,      \
                                      block);                                                                          \
    }

ATTN_MMA_SEL_KERNEL(64, f16, __half)
ATTN_MMA_SEL_KERNEL(128, f16, __half)
ATTN_MMA_SEL_KERNEL(256, f16, __half)
ATTN_MMA_SEL_KERNEL(256, f32, float)
ATTN_MMA_SEL_KERNEL(256, f8e4m3, __nv_fp8_e4m3)
ATTN_MMA_SEL_KERNEL(128, f32, float)
ATTN_MMA_SEL_KERNEL(64, f32, float)
ATTN_MMA_SEL_KERNEL(128, f8e4m3, __nv_fp8_e4m3)
ATTN_MMA_SEL_KERNEL(64, f8e4m3, __nv_fp8_e4m3)

// QSA's indexer, fused (Qwen4). A row's first `rot` values are rotated in NeoX's halves at position `pos` with
// inv_freq (rot / 2), after an RMS norm with weight `w` over `dim`; a block's thread per value.
__device__ void qsa_norm_rope(const float *x, float *y, const float *w, const float *inv_freq, int dim, int rot,
                              int pos, float eps, float *red) {
    const int tid = threadIdx.x;
    float ss = 0.f;
    for (int i = tid; i < dim; i += blockDim.x) {
        ss += x[i] * x[i];
    }
    for (int o = 16; o > 0; o >>= 1) {
        ss += __shfl_xor_sync(0xffffffff, ss, o);
    }
    if (tid % 32 == 0) {
        red[tid / 32] = ss;
    }
    __syncthreads();
    float total = 0.f;
    for (int i = 0; i < (int)(blockDim.x + 31) / 32; ++i) {
        total += red[i];
    }
    const float r = rsqrtf(total / dim + eps);
    const int half = rot / 2;
    for (int i = tid; i < dim; i += blockDim.x) {
        const float v = x[i] * r * w[i];
        if (i < rot) {
            const int j = i < half ? i : i - half;
            const float a = pos * inv_freq[j];
            const float c = cosf(a), s = sinf(a);
            const int pair = i < half ? i + half : i - half;
            const float u = x[pair] * r * w[pair];
            y[i] = i < half ? v * c - u * s : u * s + v * c;
        } else {
            y[i] = v;
        }
    }
    __syncthreads();  // red is read by every thread before the next call writes it
}

// The blocks `rows` completes: block b0 + i is the mean of rows i * block .. (i + 1) * block of `rows` (R, dim), normed
// and rotated to position (b0 + i) * block, written to row b0 + i of `blocks`. A CUDA block a completed block.
extern "C" __global__ void qsa_pool(const float *rows, float *blocks, int b0, int block, const float *k_norm,
                                    const float *inv_freq, int dim, int rot, float eps) {
    extern __shared__ float qsa_buf[];  // dim
    __shared__ float red[32];
    const int i = blockIdx.x;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        float s = 0.f;
        for (int m = 0; m < block; ++m) {
            s += rows[(size_t)(i * block + m) * dim + d];
        }
        qsa_buf[d] = s / block;
    }
    __syncthreads();
    qsa_norm_rope(qsa_buf, blocks + (size_t)(b0 + i) * dim, k_norm, inv_freq, dim, rot, (b0 + i) * block, eps, red);
}

// Each token's query heads (T, heads * dim) normed and rotated to its position pos0 + t: a CUDA block a (token, head).
extern "C" __global__ void qsa_query(const float *q, float *out, int heads, const float *q_norm,
                                     const float *inv_freq, int dim, int rot, int pos0, float eps) {
    __shared__ float red[32];
    const int th = blockIdx.x;
    qsa_norm_rope(q + (size_t)th * dim, out + (size_t)th * dim, q_norm, inv_freq, dim, rot, pos0 + th / heads, eps,
                  red);
}

// A few tokens' block scores: score[t][j] = scale * sum over heads of relu(q[t][h] . blocks[j]), for the first `seen`
// blocks; a CUDA block a token and 64 blocks, a warp a block key at a time (its lanes reading the row together, dim / 4
// values each as float4: dim up to 128... any multiple of 128 by more loads).
extern "C" __global__ void qsa_scores(const float *q, const float *blocks, float *scores, int heads, int dim,
                                      int seen, float scale) {
    extern __shared__ float qsa_q[];  // heads * dim
    const int t = blockIdx.y;
    for (int i = threadIdx.x; i < heads * dim; i += blockDim.x) {
        qsa_q[i] = q[(size_t)t * heads * dim + i];
    }
    __syncthreads();
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, warps = blockDim.x / 32;
    const int per = 64;  // blocks a CUDA block
    const int j0 = blockIdx.x * per;
    for (int j = j0 + warp; j < min(j0 + per, seen); j += warps) {
        const float *k = blocks + (size_t)j * dim;
        float total = 0.f;
        for (int h = 0; h < heads; ++h) {
            const float *qh = qsa_q + h * dim;
            float dot = 0.f;
            for (int i = lane * 4; i < dim; i += 128) {
                const float4 b4 = *reinterpret_cast<const float4 *>(k + i);
                dot += qh[i] * b4.x + qh[i + 1] * b4.y + qh[i + 2] * b4.z + qh[i + 3] * b4.w;
            }
            for (int o = 16; o > 0; o >>= 1) {
                dot += __shfl_xor_sync(0xffffffff, dot, o);
            }
            total += fmaxf(dot, 0.f);
        }
        if (lane == 0) {
            scores[(size_t)t * seen + j] = total * scale;
        }
    }
}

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
template <int DPL, typename C>
__device__ void attention_gated(const float *q, const C *cache, const float *qg, float *out, int T, int H, int Hk,
                                int cap, int pos0, float scale, const uint32_t *sel, int n_sel) {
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
    for (int jj = warp; jj < n; jj += WARPS) {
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

#define ATTN_KERNEL(DPL)                                                                                               \
    extern "C" __global__ void attention_gated_f32_d##DPL(const float *q, const float *cache, const float *qg,         \
                                                           float *out, int T, int H, int Hk, int cap, int pos0,        \
                                                           float scale, const uint32_t *sel, int n_sel) {              \
        attention_gated<DPL, float>(q, cache, qg, out, T, H, Hk, cap, pos0, scale, sel, n_sel);                        \
    }                                                                                                                  \
    extern "C" __global__ void attention_gated_f16_d##DPL(const float *q, const __half *cache, const float *qg,        \
                                                           float *out, int T, int H, int Hk, int cap, int pos0,        \
                                                           float scale, const uint32_t *sel, int n_sel) {              \
        attention_gated<DPL, __half>(q, cache, qg, out, T, H, Hk, cap, pos0, scale, sel, n_sel);                       \
    }                                                                                                                  \
    extern "C" __global__ void attention_gated_f8e4m3_d##DPL(const float *q, const __nv_fp8_e4m3 *cache,              \
                                                              const float *qg, float *out, int T, int H, int Hk,       \
                                                              int cap, int pos0, float scale, const uint32_t *sel,     \
                                                              int n_sel) {                                             \
        attention_gated<DPL, __nv_fp8_e4m3>(q, cache, qg, out, T, H, Hk, cap, pos0, scale, sel, n_sel);                \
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

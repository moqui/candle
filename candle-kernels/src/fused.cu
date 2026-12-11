// Small fused operations of decoder steps, each one launch where plain tensor operations took several. All f32,
// row-major and contiguous.
#include <stdint.h>
#include <float.h>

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

// Writes the rows k_new and v_new (T, Hk, D) at positions pos0.. of the cache (2, Hk, cap, D): keys, then values.
extern "C" __global__ void kv_write_f32(float *cache, const float *k_new, const float *v_new, int T, int Hk, int D,
                                        int cap, int pos0) {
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
    cache[(((size_t)which * Hk + h) * cap + pos0 + t) * D + d] = v;
}

// Causal attention of queries q (T, H, D) over the cache (2, Hk, cap, D): token t sees positions 0 ..= pos0 + t; query
// head h reads key and value head h / (H / Hk). The output is multiplied by sigmoid of the head's gate (qg's second D
// of each head) and written (T, H * D). One block of 8 warps per (token, head); each warp takes every eighth key with an
// online softmax, and the warps are merged at the end. D is 32 * DPL.
template <int DPL>
__device__ void attention_gated(const float *q, const float *cache, const float *qg, float *out, int T, int H, int Hk,
                                int cap, int pos0, float scale) {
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
    const float *keys = cache + (size_t)hk * cap * D;
    const float *values = cache + ((size_t)Hk + hk) * cap * D;
    const int len = pos0 + t + 1;
    float m = -INFINITY, l = 0.f;
    float acc[DPL];
#pragma unroll
    for (int i = 0; i < DPL; ++i) {
        acc[i] = 0.f;
    }
    for (int j = warp; j < len; j += WARPS) {
        const float *kr = keys + (size_t)j * D;
        float dot = 0.f;
#pragma unroll
        for (int i = 0; i < DPL; ++i) {
            dot += qv[i] * kr[i * 32 + lane];
        }
        for (int o = 16; o > 0; o >>= 1) {
            dot += __shfl_xor_sync(0xffffffff, dot, o);
        }
        const float s = dot * scale;
        const float nm = fmaxf(m, s);
        const float old = expf(m - nm);
        const float p = expf(s - nm);
        const float *vr = values + (size_t)j * D;
#pragma unroll
        for (int i = 0; i < DPL; ++i) {
            acc[i] = acc[i] * old + p * vr[i * 32 + lane];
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
                                                           float scale) {                                              \
        attention_gated<DPL>(q, cache, qg, out, T, H, Hk, cap, pos0, scale);                                           \
    }

ATTN_KERNEL(2)
ATTN_KERNEL(4)
ATTN_KERNEL(8)

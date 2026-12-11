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

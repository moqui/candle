// The gated delta rule (Gated DeltaNet's linear attention: Qwen3-Next, Qwen3.5, Qwen4) over a run of tokens in one
// launch, after the projections and the causal convolution.
//
// One block per value head, one thread per value dim j; thread j keeps column j of its head's state S (S[i][j], i the
// key dim) in registers. For each token, in order:
//   q, k   = the token's query and key of key head h % Hk, L2-normalized (x / sqrt(sum(x^2) + eps))
//   beta   = sigmoid(b),  decay = exp(softplus(alpha + dt_bias) * a)
//   S      = S * decay;  delta = beta * (v - S^T k);  S = S + k delta^T
//   o      = S^T q * scale
//   out    = rms_norm(o) * norm * sigmoid(z)       (over the head's D dims)
// as ggml's gated_delta_net with llama.cpp's qwen4exp graph around it (the sigmoid output gate is Qwen4's; Qwen3.5
// uses SiLU there: gate_silu selects it).
#include <stdint.h>

template <int D>
__device__ __forceinline__ float block_sum(float v, float *red) {
    for (int o = 16; o > 0; o >>= 1) {
        v += __shfl_xor_sync(0xffffffff, v, o);
    }
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    if (lane == 0) {
        red[warp] = v;
    }
    __syncthreads();
    float t = lane < D / 32 ? red[lane] : 0.f;
    for (int o = 16; o > 0; o >>= 1) {
        t += __shfl_xor_sync(0xffffffff, t, o);
    }
    __syncthreads();  // red is read by every warp before the next sum writes it
    return t;
}

template <int D>
__device__ void gated_delta_net(
    const float *qkv, int qkv_stride,  // (T, rows): q of Hk heads, k of Hk heads, v of Hv heads, each D wide
    const float *ba, int ba_stride,    // (T, rows): beta logits of Hv heads, then alpha
    const float *z, int z_stride,      // (T, rows): the output gate, Hv heads of D
    const float *dt_bias, const float *a, const float *norm,
    const float *state_in, float *out, float *state_out,
    int T, int Hk, int Hv, float eps, float scale, int gate_silu) {
    const int h = blockIdx.x;
    const int j = threadIdx.x;
    const int kh = h % Hk;
    __shared__ float sq[D];
    __shared__ float sk[D];
    __shared__ float red[32];

    float s[D];
#pragma unroll
    for (int i = 0; i < D; ++i) {
        s[i] = state_in[((size_t)h * D + i) * D + j];
    }
    const float bias = dt_bias[h];
    const float ah = a[h];
    const float w = norm[j];

    for (int t = 0; t < T; ++t) {
        const float *row = qkv + (size_t)t * qkv_stride;
        const float qj = row[kh * D + j];
        const float kj = row[Hk * D + kh * D + j];
        const float vj = row[2 * Hk * D + h * D + j];
        const float qn = block_sum<D>(qj * qj, red);
        const float kn = block_sum<D>(kj * kj, red);
        sq[j] = qj * rsqrtf(qn + eps);
        sk[j] = kj * rsqrtf(kn + eps);
        __syncthreads();

        const float *bar = ba + (size_t)t * ba_stride;
        const float beta = 1.f / (1.f + expf(-bar[h]));
        const float x = bar[Hv + h] + bias;
        const float softplus = x > 20.f ? x : log1pf(expf(x));
        const float decay = expf(softplus * ah);

        float ks = 0.f;
#pragma unroll
        for (int i = 0; i < D; ++i) {
            s[i] *= decay;
            ks += s[i] * sk[i];
        }
        const float delta = (vj - ks) * beta;
        float o = 0.f;
#pragma unroll
        for (int i = 0; i < D; ++i) {
            s[i] += sk[i] * delta;
            o += s[i] * sq[i];
        }
        o *= scale;

        const float ms = block_sum<D>(o * o, red) / D;
        const float zz = z[(size_t)t * z_stride + h * D + j];
        const float gate = gate_silu ? zz / (1.f + expf(-zz)) : 1.f / (1.f + expf(-zz));
        out[((size_t)t * Hv + h) * D + j] = o * rsqrtf(ms + eps) * w * gate;
        __syncthreads();  // sq and sk are read by every thread before the next token writes them
    }

#pragma unroll
    for (int i = 0; i < D; ++i) {
        state_out[((size_t)h * D + i) * D + j] = s[i];
    }
}

#define GDN_KERNEL(D)                                                                                                  \
    extern "C" __global__ void gated_delta_net_f32_d##D(                                                               \
        const float *qkv, int qkv_stride, const float *ba, int ba_stride, const float *z, int z_stride,                \
        const float *dt_bias, const float *a, const float *norm, const float *state_in, float *out, float *state_out,   \
        int T, int Hk, int Hv, float eps, float scale, int gate_silu) {                                                \
        gated_delta_net<D>(qkv, qkv_stride, ba, ba_stride, z, z_stride, dt_bias, a, norm, state_in, out, state_out, T, \
                           Hk, Hv, eps, scale, gate_silu);                                                             \
    }

GDN_KERNEL(64)
GDN_KERNEL(128)

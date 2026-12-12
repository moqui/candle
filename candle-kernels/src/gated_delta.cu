// The gated delta rule (Gated DeltaNet's linear attention: Qwen3-Next, Qwen3.5, Qwen4) over a run of tokens in one
// launch, after the projections and the causal convolution.
//
// Each column j of a head's state S (S[i][j], i the key dim, j the value dim) evolves on its own, given the token's
// normalized q and k: the rule runs a block per 32 columns of a head, G threads a column, each thread keeping D / G
// consecutive rows of the column in registers. A block stages chunks of tokens' q, k, v, beta and decay in shared
// memory, two buffers in turn: a chunk's loads from global memory are issued before the block steps through the
// chunk before it, and stored after, with one sync a chunk. The output's norm over the head's columns runs after, in
// gdn_finish. For each token, in order:
//   q, k   = the token's query and key of key head h % Hk, L2-normalized (x / sqrt(sum(x^2) + eps))
//   beta   = sigmoid(b),  decay = exp(softplus(alpha + dt_bias) * a)
//   S      = S * decay;  delta = beta * (v - S^T k);  S = S + k delta^T
//   o      = S^T q * scale
//   out    = rms_norm(o) * norm * sigmoid(z)       (over the head's D dims)
// as ggml's gated_delta_net with llama.cpp's qwen4exp graph around it (the sigmoid output gate is Qwen4's; Qwen3.5
// uses SiLU there: gate_silu selects it).
#include <stdint.h>

constexpr int GDN_COLS = 32;   // value columns a block owns
constexpr int GDN_CHUNK = 16;  // tokens staged at a time (two chunks' worth of shared memory)

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        v += __shfl_xor_sync(0xffffffff, v, o);
    }
    return v;
}

// A warp's share of a chunk, loaded from global memory: TPW tokens' q, k (D / 32 values a lane), v (a lane a column)
// and the beta and alpha logits (lane 0).
template <int D, int TPW>
struct GdnLoad {
    float q[TPW][D / 32];
    float k[TPW][D / 32];
    float v[TPW];
    float b[TPW];
    float al[TPW];
};

// out[t][h][j] = the column's o (before the norm and gate), state_out = S after the last token.
template <int D, int G>
__device__ void gdn_rule(
    const float *qkv, int qkv_stride,  // (T, rows): q of Hk heads, k of Hk heads, v of Hv heads, each D wide
    const float *ba, int ba_stride,    // (T, rows): beta logits of Hv heads, then alpha
    const float *dt_bias, const float *a, const float *state_in, float *out, float *state_out, int T, int Hk, int Hv,
    float eps, float scale) {
    constexpr int I = D / G;  // rows a thread keeps
    static_assert(I % 4 == 0, "a thread's rows are read four at a time");
    // q and k are staged with each thread's rows padded apart (I + 4 floats), so the G threads of a column read
    // different banks.
    constexpr int PADDED = G * (I + 4);
    constexpr int THREADS = GDN_COLS * G;
    constexpr int WARPS = THREADS / 32;
    static_assert(GDN_CHUNK % WARPS == 0, "each warp stages the same number of a chunk's tokens");
    constexpr int TPW = GDN_CHUNK / WARPS;
    const int blocks_per_head = D / GDN_COLS;
    const int h = blockIdx.x / blocks_per_head;
    const int col0 = (blockIdx.x % blocks_per_head) * GDN_COLS;
    const int kh = h % Hk;
    const int tid = threadIdx.x;
    const int c = tid / G;  // the thread's column in the block
    const int g = tid % G;  // its rows: g * I .. (g + 1) * I
    const int lane = tid % 32;
    const int warp = tid / 32;
    const int j = col0 + c;

    __shared__ __align__(16) float sq[2][GDN_CHUNK][PADDED];
    __shared__ __align__(16) float sk[2][GDN_CHUNK][PADDED];
    __shared__ float sv[2][GDN_CHUNK][GDN_COLS];
    __shared__ float sbeta[2][GDN_CHUNK];
    __shared__ float sdecay[2][GDN_CHUNK];

    const float bias = dt_bias[h];
    const float ah = a[h];

    // The warp's tokens of the chunk from t0: warp, warp + WARPS, ...
    auto load = [&](int t0, GdnLoad<D, TPW> &r) {
#pragma unroll
        for (int x = 0; x < TPW; ++x) {
            const int t = t0 + warp + x * WARPS;
            if (t < T) {
                const float *row = qkv + (size_t)t * qkv_stride;
#pragma unroll
                for (int m = 0; m < D / 32; ++m) {
                    r.q[x][m] = row[kh * D + m * 32 + lane];
                    r.k[x][m] = row[Hk * D + kh * D + m * 32 + lane];
                }
                r.v[x] = row[2 * Hk * D + h * D + col0 + lane];
                const float *bar = ba + (size_t)t * ba_stride;
                r.b[x] = bar[h];
                r.al[x] = bar[Hv + h];
            }
        }
    };
    // q and k L2-normalized (q with the output's scale), beta and decay, into buffer `buf`.
    auto store = [&](int t0, const GdnLoad<D, TPW> &r, int buf) {
#pragma unroll
        for (int x = 0; x < TPW; ++x) {
            const int tt = warp + x * WARPS;
            if (t0 + tt < T) {
                float qs = 0.f, ks = 0.f;
#pragma unroll
                for (int m = 0; m < D / 32; ++m) {
                    qs += r.q[x][m] * r.q[x][m];
                    ks += r.k[x][m] * r.k[x][m];
                }
                const float qr = rsqrtf(warp_sum(qs) + eps) * scale;
                const float kr = rsqrtf(warp_sum(ks) + eps);
#pragma unroll
                for (int m = 0; m < D / 32; ++m) {
                    const int i = m * 32 + lane;
                    const int at = (i / I) * (I + 4) + i % I;
                    sq[buf][tt][at] = r.q[x][m] * qr;
                    sk[buf][tt][at] = r.k[x][m] * kr;
                }
                sv[buf][tt][lane] = r.v[x];
                if (lane == 0) {
                    sbeta[buf][tt] = 1.f / (1.f + expf(-r.b[x]));
                    const float y = r.al[x] + bias;
                    const float softplus = y > 20.f ? y : log1pf(expf(y));
                    sdecay[buf][tt] = expf(softplus * ah);
                }
            }
        }
    };

    float s[I];
#pragma unroll
    for (int ii = 0; ii < I; ++ii) {
        s[ii] = state_in[((size_t)h * D + g * I + ii) * D + j];
    }

    GdnLoad<D, TPW> next;
    load(0, next);
    store(0, next, 0);
    __syncthreads();

    for (int t0 = 0, buf = 0; t0 < T; t0 += GDN_CHUNK, buf ^= 1) {
        const int n = min(GDN_CHUNK, T - t0);
        const bool more = t0 + GDN_CHUNK < T;
        if (more) {
            load(t0 + GDN_CHUNK, next);  // in flight while this chunk runs
        }
        for (int tt = 0; tt < n; ++tt) {
            const float decay = sdecay[buf][tt];
            const float beta = sbeta[buf][tt];
            const float4 *k4 = reinterpret_cast<const float4 *>(&sk[buf][tt][g * (I + 4)]);
            const float4 *q4 = reinterpret_cast<const float4 *>(&sq[buf][tt][g * (I + 4)]);
            float kr[I];
            float p0 = 0.f, p1 = 0.f, p2 = 0.f, p3 = 0.f;
#pragma unroll
            for (int ii = 0; ii < I; ii += 4) {
                const float4 k = k4[ii / 4];
                kr[ii] = k.x;
                kr[ii + 1] = k.y;
                kr[ii + 2] = k.z;
                kr[ii + 3] = k.w;
                p0 = fmaf(s[ii], k.x, p0);
                p1 = fmaf(s[ii + 1], k.y, p1);
                p2 = fmaf(s[ii + 2], k.z, p2);
                p3 = fmaf(s[ii + 3], k.w, p3);
            }
            float sk_dot = (p0 + p1) + (p2 + p3);
#pragma unroll
            for (int o = 1; o < G; o <<= 1) {
                sk_dot += __shfl_xor_sync(0xffffffff, sk_dot, o);
            }
            // S = S * decay; delta = beta * (v - S^T k); S = S + k delta^T; o = S^T q.
            const float delta = beta * (sv[buf][tt][c] - decay * sk_dot);
            p0 = p1 = p2 = p3 = 0.f;
#pragma unroll
            for (int ii = 0; ii < I; ii += 4) {
                const float4 q = q4[ii / 4];
                s[ii] = fmaf(s[ii], decay, kr[ii] * delta);
                s[ii + 1] = fmaf(s[ii + 1], decay, kr[ii + 1] * delta);
                s[ii + 2] = fmaf(s[ii + 2], decay, kr[ii + 2] * delta);
                s[ii + 3] = fmaf(s[ii + 3], decay, kr[ii + 3] * delta);
                p0 = fmaf(s[ii], q.x, p0);
                p1 = fmaf(s[ii + 1], q.y, p1);
                p2 = fmaf(s[ii + 2], q.z, p2);
                p3 = fmaf(s[ii + 3], q.w, p3);
            }
            float o = (p0 + p1) + (p2 + p3);
#pragma unroll
            for (int sh = 1; sh < G; sh <<= 1) {
                o += __shfl_xor_sync(0xffffffff, o, sh);
            }
            if (g == 0) {
                out[((size_t)(t0 + tt) * Hv + h) * D + j] = o;
            }
        }
        if (more) {
            // The other buffer was last read in the chunk before this one, which every thread finished at the sync
            // that ended it.
            store(t0 + GDN_CHUNK, next, buf ^ 1);
        }
        __syncthreads();
    }

#pragma unroll
    for (int ii = 0; ii < I; ++ii) {
        state_out[((size_t)h * D + g * I + ii) * D + j] = s[ii];
    }
}

// out = rms_norm(o) * norm * gate(z) over each token's head, in place: a warp a (token, head).
template <int D>
__device__ void gdn_finish(float *out, const float *z, int z_stride, const float *norm, int T, int Hv, float eps,
                           int gate_silu) {
    const int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (row >= T * Hv) {
        return;
    }
    const int lane = threadIdx.x % 32;
    const int t = row / Hv;
    const int h = row % Hv;
    float *o = out + (size_t)row * D;
    float v[D / 32];
    float ss = 0.f;
#pragma unroll
    for (int m = 0; m < D / 32; ++m) {
        v[m] = o[m * 32 + lane];
        ss += v[m] * v[m];
    }
    const float r = rsqrtf(warp_sum(ss) / D + eps);
#pragma unroll
    for (int m = 0; m < D / 32; ++m) {
        const int j = m * 32 + lane;
        const float zz = z[(size_t)t * z_stride + h * D + j];
        const float gate = gate_silu ? zz / (1.f + expf(-zz)) : 1.f / (1.f + expf(-zz));
        o[j] = v[m] * r * norm[j] * gate;
    }
}

// A single token (a decode step): a block per value head, a thread per value dim j keeping column j of the head's
// state, the norm over the head done in the block: one launch rather than the rule's two, and the fewer, larger blocks
// cost no more at one token.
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

#define GDN_KERNELS(D, G)                                                                                              \
    extern "C" __global__ void __launch_bounds__(GDN_COLS * G) gdn_rule_f32_d##D(                                      \
        const float *qkv, int qkv_stride, const float *ba, int ba_stride, const float *dt_bias, const float *a,        \
        const float *state_in, float *out, float *state_out, int T, int Hk, int Hv, float eps, float scale) {          \
        gdn_rule<D, G>(qkv, qkv_stride, ba, ba_stride, dt_bias, a, state_in, out, state_out, T, Hk, Hv, eps, scale);   \
    }                                                                                                                  \
    extern "C" __global__ void gdn_finish_f32_d##D(float *out, const float *z, int z_stride, const float *norm, int T,  \
                                                   int Hv, float eps, int gate_silu) {                                 \
        gdn_finish<D>(out, z, z_stride, norm, T, Hv, eps, gate_silu);                                                  \
    }

GDN_KERNELS(64, 8)
GDN_KERNELS(128, 8)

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

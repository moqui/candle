// Small fused operations of decoder steps (candle-nn's `fused`, `hyper_connection` and `gated_delta_net`), each one
// dispatch where plain tensor operations took several: the Metal side of candle-kernels' `fused.cu`, `hyper.cu` and
// `gated_delta.cu`. f32, row-major and contiguous, unless a cache's type is said. A simdgroup is 32 threads.
//
// The library compiles with fast math, so nothing here relies on infinities or NaN: LOWEST stands for "none yet".
#include <metal_stdlib>
using namespace metal;

constant constexpr float LOWEST = -1e30f;

static inline float silu_f(float x) { return x / (1.f + exp(-x)); }
static inline float sigmoid_f(float x) { return 1.f / (1.f + exp(-x)); }

// The sum of v over a threadgroup of nsg simdgroups; one alone needs no barrier.
static inline float group_sum(float v, threadgroup float *by, uint sg, uint nsg) {
    v = simd_sum(v);
    if (nsg == 1) {
        return v;
    }
    by[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    v = 0.f;
    for (uint i = 0; i < nsg; ++i) {
        v += by[i];
    }
    return v;
}

// ---- Hyper-connections ----

// y[r][s][j] = x[r][s][j] * rsqrt(mean_j(x[r][s][:]^2) + eps) * w[s][j]: a threadgroup a (row, stream), several
// simdgroups where the rows are few (a decode step's), so they do not wait on one.
kernel void hc_norm_f32(
        device const float *x [[buffer(0)]],
        device const float *w [[buffer(1)]],
        device float *y [[buffer(2)]],
        constant int &hc [[buffer(3)]],
        constant int &d [[buffer(4)]],
        constant float &eps [[buffer(5)]],
        threadgroup float *by [[threadgroup(0)]],
        uint rs [[threadgroup_position_in_grid]],
        uint sg [[simdgroup_index_in_threadgroup]],
        uint nsg [[simdgroups_per_threadgroup]],
        uint tid [[thread_index_in_threadgroup]]) {
    const int nt = nsg * 32;
    device const float *xr = x + (size_t)rs * d;
    device float *yr = y + (size_t)rs * d;
    device const float *ws = w + (size_t)(rs % hc) * d;
    float sum = 0.f;
    for (int j = tid; j < d; j += nt) {
        sum += xr[j] * xr[j];
    }
    const float inv = rsqrt(group_sum(sum, by, sg, nsg) / d + eps);
    for (int j = tid; j < d; j += nt) {
        yr[j] = xr[j] * inv * ws[j];
    }
}

// y[r][j] = (1 / hc) * sum_s xn[r][s][j] * sigmoid(gate[r][s][j]): a thread a (j, row).
kernel void hc_mix_f32(
        device const float *xn [[buffer(0)]],
        device const float *gate [[buffer(1)]],
        device float *y [[buffer(2)]],
        constant int &hc [[buffer(3)]],
        constant int &d [[buffer(4)]],
        uint2 at [[thread_position_in_grid]]) {
    float acc = 0.f;
    for (int s = 0; s < hc; ++s) {
        const size_t i = ((size_t)at.y * hc + s) * d + at.x;
        acc += xn[i] * sigmoid_f(gate[i]);
    }
    y[(size_t)at.y * d + at.x] = acc / hc;
}

// y[r][s][j] = res[r][s][j] + out[r][j] * 2 * sigmoid(inject[r][s] * scale): a thread a (j, row and stream).
kernel void hc_combine_f32(
        device const float *res [[buffer(0)]],
        device const float *out [[buffer(1)]],
        device const float *inject [[buffer(2)]],
        device float *y [[buffer(3)]],
        constant int &hc [[buffer(4)]],
        constant int &d [[buffer(5)]],
        constant float &scale [[buffer(6)]],
        uint2 at [[thread_position_in_grid]]) {
    const size_t i = (size_t)at.y * d + at.x;
    y[i] = res[i] + out[(size_t)(at.y / hc) * d + at.x] * 2.f * sigmoid_f(inject[at.y] * scale);
}

// ---- Small operations ----

// A depthwise causal convolution over the rows of x (T, C) after `hist` rows of state, taps w (C, K) spaced by `dil`,
// then SiLU when `silu`; and the state after it. A thread a (channel, row): rows past T are the new state's.
kernel void causal_conv1d_f32(
        device const float *x [[buffer(0)]],
        device const float *state [[buffer(1)]],
        device const float *w [[buffer(2)]],
        device float *out [[buffer(3)]],
        device float *new_state [[buffer(4)]],
        constant int &T [[buffer(5)]],
        constant int &C [[buffer(6)]],
        constant int &K [[buffer(7)]],
        constant int &dil [[buffer(8)]],
        constant int &hist [[buffer(9)]],
        constant int &silu [[buffer(10)]],
        uint2 at [[thread_position_in_grid]]) {
    const int c = at.x;
    const int t = at.y;
    if (t >= T) {
        new_state[(size_t)(t - T) * C + c] =
            t < hist ? state[(size_t)t * C + c] : x[(size_t)(t - hist) * C + c];
        return;
    }
    float acc = 0.f;
    for (int k = 0; k < K; ++k) {
        const int i = t + hist - (K - 1 - k) * dil;
        const float v = i < hist ? state[(size_t)i * C + c] : x[(size_t)(i - hist) * C + c];
        acc += w[(size_t)c * K + k] * v;
    }
    out[(size_t)t * C + c] = silu ? silu_f(acc) : acc;
}

// Routing: each row's k largest logits of E (the lower index first on a tie) and their softmax among themselves, as
// (rows, k) ids in f32, then (rows, k) weights. A simdgroup a row; k at most 32. The next choice is the largest of
// what comes after the last one in that order, so no list of those taken is kept.
kernel void topk_softmax_f32(
        device const float *logits [[buffer(0)]],
        device float *out [[buffer(1)]],
        constant int &rows [[buffer(2)]],
        constant int &E [[buffer(3)]],
        constant int &k [[buffer(4)]],
        uint row [[threadgroup_position_in_grid]],
        uint lane [[thread_index_in_simdgroup]]) {
    device const float *l = logits + (size_t)row * E;
    float last = -LOWEST;
    int last_i = -1;
    float first = 0.f, mine = 0.f;
    int mine_i = 0;
    for (int s = 0; s < k; ++s) {
        float best = LOWEST;
        int best_i = 0x7fffffff;
        for (int e = lane; e < E; e += 32) {
            const float v = l[e];
            if ((v < last || (v == last && e > last_i)) && (v > best || best_i == 0x7fffffff)) {
                best = v;
                best_i = e;
            }
        }
        const float top = simd_max(best);
        last_i = simd_min(best == top ? best_i : 0x7fffffff);
        last = top;
        if (s == 0) {
            first = top;
        }
        if ((int)lane == s) {
            mine = top;
            mine_i = last_i;
        }
    }
    const float ex = (int)lane < k ? exp(mine - first) : 0.f;
    const float sum = simd_sum(ex);
    if ((int)lane < k) {
        out[(size_t)row * k + lane] = (float)mine_i;
        out[((size_t)rows + row) * k + lane] = ex / sum;
    }
}

kernel void silu_mul_f32(
        device const float *g [[buffer(0)]],
        device const float *u [[buffer(1)]],
        device float *out [[buffer(2)]],
        uint i [[thread_position_in_grid]]) {
    out[i] = silu_f(g[i]) * u[i];
}

// out[r][j] = silu(x[r][j] * scale) over the first `width` of each row of x (rows, stride).
kernel void silu_scaled_prefix_f32(
        device const float *x [[buffer(0)]],
        device float *out [[buffer(1)]],
        constant int &stride [[buffer(2)]],
        constant int &width [[buffer(3)]],
        constant float &scale [[buffer(4)]],
        uint2 at [[thread_position_in_grid]]) {
    out[(size_t)at.y * width + at.x] = silu_f(x[(size_t)at.y * stride + at.x] * scale);
}

// out[t][j] = sum_i w[t][i] * y[t][i][j]: y (T, k, n), w (T, k).
kernel void weighted_sum_f32(
        device const float *y [[buffer(0)]],
        device const float *w [[buffer(1)]],
        device float *out [[buffer(2)]],
        constant int &k [[buffer(3)]],
        constant int &n [[buffer(4)]],
        uint2 at [[thread_position_in_grid]]) {
    float acc = 0.f;
    for (int s = 0; s < k; ++s) {
        const size_t r = (size_t)at.y * k + s;
        acc += w[r] * y[r * n + at.x];
    }
    out[(size_t)at.y * n + at.x] = acc;
}

// out[t] = base[t] + y[t] * sigmoid(x[t] . v): a threadgroup a row, as hc_norm.
kernel void add_gated_f32(
        device const float *base [[buffer(0)]],
        device const float *y [[buffer(1)]],
        device const float *x [[buffer(2)]],
        device const float *v [[buffer(3)]],
        device float *out [[buffer(4)]],
        constant int &n [[buffer(5)]],
        threadgroup float *by [[threadgroup(0)]],
        uint t [[threadgroup_position_in_grid]],
        uint sg [[simdgroup_index_in_threadgroup]],
        uint nsg [[simdgroups_per_threadgroup]],
        uint tid [[thread_index_in_threadgroup]]) {
    const int nt = nsg * 32;
    const size_t r = (size_t)t * n;
    float dot = 0.f;
    for (int j = tid; j < n; j += nt) {
        dot += x[r + j] * v[j];
    }
    const float g = sigmoid_f(group_sum(dot, by, sg, nsg));
    for (int j = tid; j < n; j += nt) {
        out[r + j] = base[r + j] + y[r + j] * g;
    }
}

// The products of a few rows of x (m, k) with the rows of w (n, k), (m, n): what gemm takes as a tile of 32 and gemv one
// row at a time. A simdgroup 8 rows of w for one of x; k a multiple of 16.
kernel void rows_product_f32(
        device const float4x4 *x [[buffer(0)]],
        device const float4x4 *w [[buffer(1)]],
        device float *out [[buffer(2)]],
        constant int &k [[buffer(3)]],
        constant int &n [[buffer(4)]],
        uint2 tg [[threadgroup_position_in_grid]],
        uint lane [[thread_index_in_simdgroup]]) {
    const int segs = k / 16;
    const int row0 = tg.x * 8;
    const int rows = min(n - row0, 8);
    device const float4x4 *xr = x + (size_t)tg.y * segs;
    float4 a = 0.f, b = 0.f;
    for (int s = lane; s < segs; s += 32) {
        const float4x4 xs = xr[s];
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const float4x4 ws = w[(size_t)(row0 + min(r, rows - 1)) * segs + s];
            const float d = dot(ws[0], xs[0]) + dot(ws[1], xs[1]) + dot(ws[2], xs[2]) + dot(ws[3], xs[3]);
            if (r < 4) {
                a[r] += d;
            } else {
                b[r - 4] += d;
            }
        }
    }
    a = simd_sum(a);
    b = simd_sum(b);
    if ((int)lane < rows) {
        out[(size_t)tg.y * n + row0 + lane] = lane < 4 ? a[lane] : b[lane - 4];
    }
}

// ---- Selection by a key ----

// A float's bits as an unsigned key in the floats' total order.
static inline uint sort_key(uint u) { return (u & 0x80000000u) ? ~u : (u | 0x80000000u); }

// The k-th largest (1 <= k <= n) of the keys of x's n floats, and how many are above it: a radix select by the bytes,
// over the threadgroup's `nt` threads. `hist` 256 counts, `pick` two words.
static uint2 kth_key(device const uint *x, uint n, uint k, threadgroup atomic_uint *hist, threadgroup uint *pick,
                     uint tid, uint nt) {
    uint prefix = 0, above = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (uint b = tid; b < 256; b += nt) {
            atomic_store_explicit(&hist[b], 0, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < n; i += nt) {
            const uint key = sort_key(x[i]);
            if (shift == 24 || (key >> (shift + 8)) == prefix) {
                atomic_fetch_add_explicit(&hist[(key >> shift) & 255], 1, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            uint a = above;
            uint b = 255;
            for (; b > 0; --b) {
                const uint c = atomic_load_explicit(&hist[b], memory_order_relaxed);
                if (a + c >= k) {
                    break;
                }
                a += c;
            }
            pick[0] = b;
            pick[1] = a;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prefix = (prefix << 8) | pick[0];
        above = pick[1];
    }
    return uint2(prefix, above);
}

// What a slot past a short chunk's values holds: the lowest key there is.
constant constexpr uint NO_VALUE = 0xffffffffu;

// Each chunk's k largest of a row of x (R, n), as (index, value's bits) in the chunk's k slots of the row's
// candidates. A threadgroup a (chunk, row).
kernel void top_k_chunks_f32(
        device const uint *x [[buffer(0)]],
        device uint *ci [[buffer(1)]],
        device uint *cv [[buffer(2)]],
        constant int &n [[buffer(3)]],
        constant int &k [[buffer(4)]],
        constant int &chunk [[buffer(5)]],
        constant int &chunks [[buffer(6)]],
        threadgroup atomic_uint *hist [[threadgroup(0)]],
        threadgroup uint *pick [[threadgroup(1)]],
        uint2 tg [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint2 nts [[threads_per_threadgroup]]) {
    const uint nt = nts.x;
    const uint from = tg.x * chunk;
    const uint len = min((uint)chunk, (uint)n - from);
    const uint kk = min((uint)k, len);
    device const uint *row = x + (size_t)tg.y * n + from;
    const size_t slots = ((size_t)tg.y * chunks + tg.x) * k;
    const uint2 kth = kth_key(row, len, kk, hist, pick, tid, nt);
    if (tid == 0) {
        atomic_store_explicit(&hist[0], 0, memory_order_relaxed);
        atomic_store_explicit(&hist[1], 0, memory_order_relaxed);
        for (uint s = kk; s < (uint)k; ++s) {
            ci[slots + s] = NO_VALUE;
            cv[slots + s] = NO_VALUE;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < len; i += nt) {
        const uint key = sort_key(row[i]);
        if (key < kth.x) {
            continue;
        }
        const uint s = key > kth.x ? atomic_fetch_add_explicit(&hist[0], 1, memory_order_relaxed)
                                   : kth.y + atomic_fetch_add_explicit(&hist[1], 1, memory_order_relaxed);
        if (s < kk) {
            ci[slots + s] = from + i;
            cv[slots + s] = row[i];
        }
    }
}

// The k largest of a row's `mc` candidates, then the m extra indices' values: out (R, 2 * (k + m)), the indices, then
// the values' bits. A threadgroup a row.
kernel void top_k_f32(
        device const uint *x [[buffer(0)]],
        device const uint *ci [[buffer(1)]],
        device const uint *cv [[buffer(2)]],
        device const uint *extra [[buffer(3)]],
        device uint *out [[buffer(4)]],
        constant int &n [[buffer(5)]],
        constant int &k [[buffer(6)]],
        constant int &mc [[buffer(7)]],
        constant int &m [[buffer(8)]],
        threadgroup atomic_uint *hist [[threadgroup(0)]],
        threadgroup uint *pick [[threadgroup(1)]],
        uint r [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint nt [[threads_per_threadgroup]]) {
    device const uint *ids = ci + (size_t)r * mc;
    device const uint *vals = cv + (size_t)r * mc;
    device uint *o = out + (size_t)r * 2 * (k + m);
    const uint2 kth = kth_key(vals, mc, k, hist, pick, tid, nt);
    if (tid == 0) {
        atomic_store_explicit(&hist[0], 0, memory_order_relaxed);
        atomic_store_explicit(&hist[1], 0, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < (uint)mc; i += nt) {
        const uint key = sort_key(vals[i]);
        if (key < kth.x) {
            continue;
        }
        const uint s = key > kth.x ? atomic_fetch_add_explicit(&hist[0], 1, memory_order_relaxed)
                                   : kth.y + atomic_fetch_add_explicit(&hist[1], 1, memory_order_relaxed);
        if (s < (uint)k) {
            o[s] = ids[i];
            o[k + m + s] = vals[i];
        }
    }
    for (uint j = tid; j < (uint)m; j += nt) {
        const uint e = extra[j];
        o[k + j] = e;
        o[2 * k + m + j] = e < (uint)n ? x[(size_t)r * n + e] : 0xff800000u;
    }
}

// ---- Grouping by expert ----

// The n pairs (token * topk + choice) whose experts are `ids`, grouped for kernel_mul_mm_moe: `order` the pairs by
// expert, and `tiles` (expert, its first pair's place in order, how many, 0) of up to `cols` pairs, then empty ones up
// to max_tiles. One threadgroup.
kernel void moe_group(
        device const uint *ids [[buffer(0)]],
        device uint *order [[buffer(1)]],
        device uint4 *tiles [[buffer(2)]],
        constant int &n [[buffer(3)]],
        constant int &experts [[buffer(4)]],
        constant int &cols [[buffer(5)]],
        constant int &max_tiles [[buffer(6)]],
        threadgroup atomic_uint *at [[threadgroup(0)]],
        uint tid [[thread_index_in_threadgroup]],
        uint nt [[threads_per_threadgroup]]) {
    for (uint e = tid; e < (uint)experts; e += nt) {
        atomic_store_explicit(&at[e], 0, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < (uint)n; i += nt) {
        atomic_fetch_add_explicit(&at[min(ids[i], (uint)experts - 1)], 1, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        uint from = 0;
        int tile = 0;
        for (uint e = 0; e < (uint)experts; ++e) {
            const uint count = atomic_load_explicit(&at[e], memory_order_relaxed);
            atomic_store_explicit(&at[e], from, memory_order_relaxed);
            for (uint c = 0; c < count; c += cols) {
                tiles[tile++] = uint4(e, from + c, min((uint)cols, count - c), 0);
            }
            from += count;
        }
        for (; tile < max_tiles; ++tile) {
            tiles[tile] = uint4(0);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < (uint)n; i += nt) {
        const uint e = min(ids[i], (uint)experts - 1);
        order[atomic_fetch_add_explicit(&at[e], 1, memory_order_relaxed)] = i;
    }
}

// ---- Gated attention ----

// Per-head RMS norms of queries and keys, then GPT-NeoX rotary embedding over each head's first `rot` dims (pairs i
// and i + rot / 2) at `pos`: x's `d` values into y, `t` the threadgroup's copy between. A simdgroup a head.
static void norm_rope(device const float *x, device const float *w, device const float *inv_freq, device float *y,
                      threadgroup float *t, int d, int rot, int pos, float eps, int lane) {
    float sum = 0.f;
    for (int j = lane; j < d; j += 32) {
        sum += x[j] * x[j];
    }
    const float inv = rsqrt(simd_sum(sum) / d + eps);
    for (int j = lane; j < d; j += 32) {
        t[j] = x[j] * inv * w[j];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int half_rot = rot / 2;
    for (int j = lane; j < d; j += 32) {
        float v = t[j];
        if (j < rot) {
            const int i = j < half_rot ? j : j - half_rot;
            // precise: a long context's angles reach its positions, past where the fast functions hold
            const float angle = (float)pos * inv_freq[i];
            const float c = precise::cos(angle), s = precise::sin(angle);
            v = j < half_rot ? t[j] * c - t[j + half_rot] * s : t[j - half_rot] * s + t[j] * c;
        }
        y[j] = v;
    }
}

// qg (T, H, 2D), each head's query then its gate; k (T, Hk, D). Writes q (T, H, D) and k_out (T, Hk, D): a threadgroup
// of one simdgroup a (token, head), the queries' heads first.
kernel void qk_norm_rope_f32(
        device const float *qg [[buffer(0)]],
        device const float *k [[buffer(1)]],
        device const float *q_norm [[buffer(2)]],
        device const float *k_norm [[buffer(3)]],
        device const float *inv_freq [[buffer(4)]],
        device float *q [[buffer(5)]],
        device float *k_out [[buffer(6)]],
        constant int &T [[buffer(7)]],
        constant int &H [[buffer(8)]],
        constant int &Hk [[buffer(9)]],
        constant int &D [[buffer(10)]],
        constant int &rot [[buffer(11)]],
        constant int &pos0 [[buffer(12)]],
        constant float &eps [[buffer(13)]],
        threadgroup float *t [[threadgroup(0)]],
        uint b [[threadgroup_position_in_grid]],
        uint lane [[thread_index_in_simdgroup]]) {
    const int nq = T * H;
    if ((int)b < nq) {
        norm_rope(qg + (size_t)b * 2 * D, q_norm, inv_freq, q + (size_t)b * D, t, D, rot, pos0 + b / H, eps, lane);
    } else {
        const int r = b - nq;
        norm_rope(k + (size_t)r * D, k_norm, inv_freq, k_out + (size_t)r * D, t, D, rot, pos0 + r / Hk, eps, lane);
    }
}

// e4m3 (fp8), which Metal has no type for, a byte each. As a half's bits its value is 2^8 too small (its exponent's
// bias is 7 where the half's is 15), subnormals too.
static inline half from_e4m3(uchar b) {
    return as_type<half>((ushort)(((ushort)(b & 0x80) << 8) | ((ushort)(b & 0x7f) << 7))) * 256.h;
}

// Saturated at its largest finite value (448), rounded half to even.
static inline uchar to_e4m3(float v) {
    const uint sign = (as_type<uint>(v) >> 24) & 0x80u;
    const float a = min(fabs(v), 448.f);
    if (a < 0x1p-6f) {
        return (uchar)(sign | (uint)rint(a * 512.f));
    }
    const uint u = as_type<uint>(a);
    const uint r = (u + 0x7ffffu + ((u >> 20) & 1u)) >> 20;
    return (uchar)(sign | (r - ((127u - 7u) << 3)));
}

static inline float cache_load(float v) { return v; }
static inline float cache_load(half v) { return v; }
static inline float cache_load(uchar v) { return from_e4m3(v); }
static inline void cache_store(device float *p, float v) { *p = v; }
static inline void cache_store(device half *p, float v) { *p = (half)v; }
static inline void cache_store(device uchar *p, float v) { *p = to_e4m3(v); }

// Casts to and from e4m3, element by element.
template <typename A, typename B>
kernel void cast_by_cache(device const A *x [[buffer(0)]], device B *y [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    cache_store(&y[i], cache_load(x[i]));
}

#define CAST_KERNEL(A_NAME, A, B_NAME, B)                                                                              \
    typedef decltype(cast_by_cache<A, B>) cast_##A_NAME##_##B_NAME##_t;                                                \
    template [[host_name("cast_" #A_NAME "_" #B_NAME)]] kernel cast_##A_NAME##_##B_NAME##_t cast_by_cache<A, B>;

CAST_KERNEL(f32, float, f8e4m3, uchar)
CAST_KERNEL(f16, half, f8e4m3, uchar)
CAST_KERNEL(f8e4m3, uchar, f32, float)
CAST_KERNEL(f8e4m3, uchar, f16, half)

// The rows k_new and v_new (T, Hk, D) written at positions pos0.. of the cache (2, Hk, cap, D) of C: a thread a (dim,
// row and head, keys or values).
template <typename C>
kernel void kv_write(
        device C *cache [[buffer(0)]],
        device const float *k_new [[buffer(1)]],
        device const float *v_new [[buffer(2)]],
        constant int &Hk [[buffer(3)]],
        constant int &D [[buffer(4)]],
        constant int &cap [[buffer(5)]],
        constant int &pos0 [[buffer(6)]],
        uint3 at [[thread_position_in_grid]]) {
    const int t = at.y / Hk;
    const int h = at.y % Hk;
    const size_t r = (size_t)at.y * D + at.x;
    const float v = at.z ? v_new[r] : k_new[r];
    cache_store(&cache[(((size_t)at.z * Hk + h) * cap + pos0 + t) * D + at.x], v);
}

typedef decltype(kv_write<float>) kv_write_t;
template [[host_name("kv_write_f32")]] kernel kv_write_t kv_write<float>;
typedef decltype(kv_write<half>) kv_write_half_t;
template [[host_name("kv_write_f16")]] kernel kv_write_half_t kv_write<half>;
typedef decltype(kv_write<uchar>) kv_write_fp8_t;
template [[host_name("kv_write_f8e4m3")]] kernel kv_write_fp8_t kv_write<uchar>;

// Causal attention of queries q (T, H, D) over the cache (2, Hk, cap, D) of C: token t sees positions 0 ..= pos0 + t,
// or with n_sel > 0 those of its row of sel (0xffffffff for none); query head h reads key and value head h / (H / Hk).
// Scaled, and the output multiplied by sigmoid of the head's gate (qg's second D of each head), (T, H * D). A
// threadgroup of 8 simdgroups a (head, token); each takes every eighth position with an online softmax, and they are
// merged at the end. A lane holds DPL = D / 32 consecutive dims.
constant constexpr int ATTN_SIMDS = 8;

template <typename C, int DPL>
kernel void attention_gated(
        device const float *q [[buffer(0)]],
        device const C *cache [[buffer(1)]],
        device const float *qg [[buffer(2)]],
        device const uint *sel [[buffer(3)]],
        device float *out [[buffer(4)]],
        constant int &H [[buffer(5)]],
        constant int &Hk [[buffer(6)]],
        constant int &cap [[buffer(7)]],
        constant int &pos0 [[buffer(8)]],
        constant int &n_sel [[buffer(9)]],
        constant float &scale [[buffer(10)]],
        threadgroup float *acc_of [[threadgroup(0)]],  // ATTN_SIMDS rows of D
        threadgroup float2 *ml [[threadgroup(1)]],     // each one's maximum and sum
        uint2 tg [[threadgroup_position_in_grid]],
        uint lane [[thread_index_in_simdgroup]],
        uint sg [[simdgroup_index_in_threadgroup]],
        uint tid [[thread_index_in_threadgroup]]) {
    constexpr int D = 32 * DPL;
    const int h = tg.x;
    const int t = tg.y;
    const int kvh = h / (H / Hk);
    device const float *qr = q + ((size_t)t * H + h) * D + lane * DPL;
    float qv[DPL];
    float acc[DPL];
    #pragma unroll
    for (int i = 0; i < DPL; ++i) {
        qv[i] = qr[i];
        acc[i] = 0.f;
    }
    device const C *keys = cache + (size_t)kvh * cap * D + lane * DPL;
    device const C *values = cache + ((size_t)Hk + kvh) * cap * D + lane * DPL;
    device const uint *row = sel + (size_t)t * n_sel;
    const int n = n_sel > 0 ? n_sel : pos0 + t + 1;
    float m = LOWEST, l = 0.f;
    for (int jj = sg; jj < n; jj += ATTN_SIMDS) {
        const uint j = n_sel > 0 ? row[jj] : (uint)jj;
        if (j == 0xffffffffu) {
            continue;
        }
        device const C *kr = keys + (size_t)j * D;
        float dot = 0.f;
        #pragma unroll
        for (int i = 0; i < DPL; ++i) {
            dot += qv[i] * cache_load(kr[i]);
        }
        const float s = simd_sum(dot) * scale;
        const float nm = max(m, s);
        const float old = exp(m - nm);
        const float p = exp(s - nm);
        device const C *vr = values + (size_t)j * D;
        #pragma unroll
        for (int i = 0; i < DPL; ++i) {
            acc[i] = acc[i] * old + p * cache_load(vr[i]);
        }
        l = l * old + p;
        m = nm;
    }
    if (lane == 0) {
        ml[sg] = float2(m, l);
    }
    #pragma unroll
    for (int i = 0; i < DPL; ++i) {
        acc_of[sg * D + lane * DPL + i] = acc[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float M = LOWEST;
    #pragma unroll
    for (int w = 0; w < ATTN_SIMDS; ++w) {
        M = max(M, ml[w].x);
    }
    float by[ATTN_SIMDS];
    float L = 0.f;
    #pragma unroll
    for (int w = 0; w < ATTN_SIMDS; ++w) {
        by[w] = exp(ml[w].x - M);
        L += ml[w].y * by[w];
    }
    device const float *gate = qg + ((size_t)t * H + h) * 2 * D + D;
    for (int d = tid; d < D; d += ATTN_SIMDS * 32) {
        float o = 0.f;
        #pragma unroll
        for (int w = 0; w < ATTN_SIMDS; ++w) {
            o += acc_of[w * D + d] * by[w];
        }
        out[((size_t)t * H + h) * D + d] = o / L * sigmoid_f(gate[d]);
    }
}

#define ATTN_KERNEL(NAME, C, D, DPL)                                                                                   \
    typedef decltype(attention_gated<C, DPL>) attention_gated_##NAME##_##D##_t;                                        \
    template [[host_name("attention_gated_" #NAME "_d" #D)]] kernel attention_gated_##NAME##_##D##_t                   \
        attention_gated<C, DPL>;

ATTN_KERNEL(f32, float, 64, 2)
ATTN_KERNEL(f32, float, 128, 4)
ATTN_KERNEL(f32, float, 256, 8)
ATTN_KERNEL(f16, half, 64, 2)
ATTN_KERNEL(f16, half, 128, 4)
ATTN_KERNEL(f16, half, 256, 8)
ATTN_KERNEL(f8e4m3, uchar, 64, 2)
ATTN_KERNEL(f8e4m3, uchar, 128, 4)
ATTN_KERNEL(f8e4m3, uchar, 256, 8)

// ---- QSA (Qwen4's sparse attention) ----

// Each block of `block` rows of `rows` (its positions' raw keys) averaged, normed with k_norm and rotated to its first
// position, into row b0 + i of `blocks`: a simdgroup a block.
kernel void qsa_pool(
        device const float *rows [[buffer(0)]],
        device const float *k_norm [[buffer(1)]],
        device const float *inv_freq [[buffer(2)]],
        device float *blocks [[buffer(3)]],
        constant int &b0 [[buffer(4)]],
        constant int &block [[buffer(5)]],
        constant int &dim [[buffer(6)]],
        constant int &rot [[buffer(7)]],
        constant float &eps [[buffer(8)]],
        threadgroup float *t [[threadgroup(0)]],
        uint b [[threadgroup_position_in_grid]],
        uint lane [[thread_index_in_simdgroup]]) {
    device const float *r = rows + (size_t)b * block * dim;
    device float *y = blocks + ((size_t)b0 + b) * dim;
    float sum = 0.f;
    for (int j = lane; j < dim; j += 32) {
        float v = 0.f;
        for (int m = 0; m < block; ++m) {
            v += r[m * dim + j];
        }
        v /= block;
        t[j] = v;
        sum += v * v;
    }
    const float inv = rsqrt(simd_sum(sum) / dim + eps);
    for (int j = lane; j < dim; j += 32) {
        t[j] = t[j] * inv * k_norm[j];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int half_rot = rot / 2;
    for (int j = lane; j < dim; j += 32) {
        float v = t[j];
        if (j < rot) {
            const int i = j < half_rot ? j : j - half_rot;
            const float angle = (float)((b0 + (int)b) * block) * inv_freq[i];
            const float c = precise::cos(angle), s = precise::sin(angle);
            v = j < half_rot ? t[j] * c - t[j + half_rot] * s : t[j - half_rot] * s + t[j] * c;
        }
        y[j] = v;
    }
}

// Each row of q (T * heads, dim) normed and rotated to its token's position: a simdgroup a row.
kernel void qsa_query(
        device const float *q [[buffer(0)]],
        device const float *q_norm [[buffer(1)]],
        device const float *inv_freq [[buffer(2)]],
        device float *out [[buffer(3)]],
        constant int &heads [[buffer(4)]],
        constant int &dim [[buffer(5)]],
        constant int &rot [[buffer(6)]],
        constant int &pos0 [[buffer(7)]],
        constant float &eps [[buffer(8)]],
        threadgroup float *t [[threadgroup(0)]],
        uint b [[threadgroup_position_in_grid]],
        uint lane [[thread_index_in_simdgroup]]) {
    norm_rope(q + (size_t)b * dim, q_norm, inv_freq, out + (size_t)b * dim, t, dim, rot, pos0 + b / heads, eps, lane);
}

// scores[t][j] = scale * sum over the heads of relu(q[t][h] . blocks[j]): a thread a (block, token); dim a multiple
// of 4.
kernel void qsa_scores(
        device const float4 *q [[buffer(0)]],
        device const float4 *blocks [[buffer(1)]],
        device float *scores [[buffer(2)]],
        constant int &heads [[buffer(3)]],
        constant int &dim [[buffer(4)]],
        constant int &seen [[buffer(5)]],
        constant float &scale [[buffer(6)]],
        uint2 at [[thread_position_in_grid]]) {
    const int d4 = dim / 4;
    device const float4 *key = blocks + (size_t)at.x * d4;
    float total = 0.f;
    for (int h = 0; h < heads; ++h) {
        device const float4 *qh = q + ((size_t)at.y * heads + h) * d4;
        float4 acc = 0.f;
        for (int i = 0; i < d4; ++i) {
            acc += qh[i] * key[i];
        }
        total += max(acc.x + acc.y + acc.z + acc.w, 0.f);
    }
    scores[(size_t)at.y * seen + at.x] = total * scale;
}

// Token t (at position p = pos0 + t) of scores (T, ld) sees its first (p + 1) / block blocks, and attends to the
// positions of its `picks` best and of its own incomplete block: its row of out, the blocks in order, of those tied
// with the last picked the first, 0xffffffff after them. A threadgroup a token.
kernel void qsa_select_f32(
        device const uint *scores [[buffer(0)]],
        device uint *out [[buffer(1)]],
        constant int &ld [[buffer(2)]],
        constant int &pos0 [[buffer(3)]],
        constant int &block [[buffer(4)]],
        constant int &picks [[buffer(5)]],
        constant int &n_sel [[buffer(6)]],
        threadgroup atomic_uint *hist [[threadgroup(0)]],
        threadgroup uint *pick [[threadgroup(1)]],
        threadgroup atomic_uint *above [[threadgroup(2)]],  // a bit a block above the last picked's score
        threadgroup atomic_uint *tied [[threadgroup(3)]],   // a bit a block tied with it
        uint t [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint nt [[threads_per_threadgroup]]) {
    const uint p = pos0 + t;
    const uint visible = (p + 1) / block;
    device uint *o = out + (size_t)t * n_sel;
    if (visible <= (uint)picks) {
        for (uint i = tid; i < (uint)n_sel; i += nt) {
            o[i] = i <= p ? i : 0xffffffffu;
        }
        return;
    }
    device const uint *row = scores + (size_t)t * ld;
    const uint words = (visible + 31) / 32;
    for (uint w = tid; w < words; w += nt) {
        atomic_store_explicit(&above[w], 0, memory_order_relaxed);
        atomic_store_explicit(&tied[w], 0, memory_order_relaxed);
    }
    const uint2 kth = kth_key(row, visible, picks, hist, pick, tid, nt);
    for (uint i = tid; i < visible; i += nt) {
        const uint key = sort_key(row[i]);
        if (key > kth.x) {
            atomic_fetch_or_explicit(&above[i / 32], 1u << (i % 32), memory_order_relaxed);
        } else if (key == kth.x) {
            atomic_fetch_or_explicit(&tied[i / 32], 1u << (i % 32), memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        // The ties to take, the first of them; then each word's picks in `above` and where they start in `tied`.
        uint left = picks - kth.y;
        uint at = 0;
        for (uint w = 0; w < words; ++w) {
            uint ties = atomic_load_explicit(&tied[w], memory_order_relaxed);
            const uint n = popcount(ties);
            if (n > left) {
                uint kept = 0;
                for (uint i = 0; i < left; ++i) {
                    const uint low = ties & (~ties + 1);
                    kept |= low;
                    ties ^= low;
                }
                ties = kept;
                left = 0;
            } else {
                left -= n;
            }
            const uint all = atomic_load_explicit(&above[w], memory_order_relaxed) | ties;
            atomic_store_explicit(&above[w], all, memory_order_relaxed);
            atomic_store_explicit(&tied[w], at, memory_order_relaxed);
            at += popcount(all);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint w = tid; w < words; w += nt) {
        uint bits = atomic_load_explicit(&above[w], memory_order_relaxed);
        uint at = atomic_load_explicit(&tied[w], memory_order_relaxed);
        while (bits) {
            const uint b = w * 32 + ctz(bits);
            bits &= bits - 1;
            for (int m = 0; m < block; ++m) {
                o[at * block + m] = b * block + m;
            }
            ++at;
        }
    }
    if (tid == 0) {
        for (uint i = 0; i < (uint)block - 1; ++i) {
            const uint j = visible * block + i;
            o[picks * block + i] = j <= p ? j : 0xffffffffu;
        }
    }
}

// ---- The gated delta rule ----

// For each token, in order, with value head h reading key head h % Hk:
//   q, k   = the token's query and key, L2-normalized (x / sqrt(sum(x^2) + eps))
//   beta   = sigmoid(b),  decay = exp(softplus(alpha + dt_bias) * a)
//   S      = S * decay;  delta = beta * (v - S^T k);  S = S + k delta^T
//   o      = S^T q * scale
// Each column j of S (S[i][j], i the key dim) evolves on its own: a threadgroup of one simdgroup runs 8 of a head's
// columns over every token, a lane holding R = D / 32 consecutive rows of each, so it needs no barrier. Writes o
// (T, Hv, D), which gdn_finish norms and gates, and S after the last token.
constant constexpr int GDN_COLS = 8;

template <int R>
kernel void gdn_rule(
        device const float *qkv [[buffer(0)]],  // (T, 2 Hk D + Hv D): q, k, v
        device const float *ba [[buffer(1)]],   // (T, 2 Hv): the beta logits, then alpha
        device const float *dt_bias [[buffer(2)]],
        device const float *a [[buffer(3)]],
        device const float *state_in [[buffer(4)]],
        device float *out [[buffer(5)]],
        device float *state_out [[buffer(6)]],
        constant int &T [[buffer(7)]],
        constant int &Hk [[buffer(8)]],
        constant int &Hv [[buffer(9)]],
        constant float &eps [[buffer(10)]],
        constant float &scale [[buffer(11)]],
        uint g [[threadgroup_position_in_grid]],
        uint lane [[thread_index_in_simdgroup]]) {
    constexpr int D = 32 * R;
    const int h = g / (D / GDN_COLS);
    const int col0 = (g % (D / GDN_COLS)) * GDN_COLS;
    const int kh = h % Hk;
    const int stride = (2 * Hk + Hv) * D;
    const float bias = dt_bias[h];
    const float ah = a[h];
    const size_t rows = ((size_t)h * D + lane * R) * D + col0;
    vec<float, R> s[GDN_COLS];
    #pragma unroll
    for (int c = 0; c < GDN_COLS; ++c) {
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            s[c][r] = state_in[rows + r * D + c];
        }
    }
    for (int t = 0; t < T; ++t) {
        device const float *row = qkv + (size_t)t * stride;
        device const float *qr = row + kh * D + lane * R;
        device const float *kr = qr + Hk * D;
        device const float *vr = row + 2 * Hk * D + h * D + col0;
        vec<float, R> q, k;
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            q[r] = qr[r];
            k[r] = kr[r];
        }
        const float2 norms = rsqrt(simd_sum(float2(dot(q, q), dot(k, k))) + eps);
        q *= norms.x * scale;
        k *= norms.y;
        device const float *bar = ba + (size_t)t * 2 * Hv;
        const float beta = sigmoid_f(bar[h]);
        // softplus; where exp(y) is small its series, as 1 + exp(y) would drop its bits
        const float y = bar[Hv + h] + bias;
        const float e = exp(min(y, 30.f));
        const float softplus = y > 20.f ? y : y < -5.f ? e * (1.f - e * (0.5f - e * (1.f / 3.f))) : log(1.f + e);
        const float decay = exp(softplus * ah);
        const float4 p0 = simd_sum(float4(dot(s[0], k), dot(s[1], k), dot(s[2], k), dot(s[3], k)));
        const float4 p1 = simd_sum(float4(dot(s[4], k), dot(s[5], k), dot(s[6], k), dot(s[7], k)));
        const float4 d0 = beta * (float4(vr[0], vr[1], vr[2], vr[3]) - decay * p0);
        const float4 d1 = beta * (float4(vr[4], vr[5], vr[6], vr[7]) - decay * p1);
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            s[c] = s[c] * decay + k * d0[c];
            s[c + 4] = s[c + 4] * decay + k * d1[c];
        }
        const float4 o0 = simd_sum(float4(dot(s[0], q), dot(s[1], q), dot(s[2], q), dot(s[3], q)));
        const float4 o1 = simd_sum(float4(dot(s[4], q), dot(s[5], q), dot(s[6], q), dot(s[7], q)));
        if (lane < GDN_COLS) {
            out[((size_t)t * Hv + h) * D + col0 + lane] = lane < 4 ? o0[lane] : o1[lane - 4];
        }
    }
    #pragma unroll
    for (int c = 0; c < GDN_COLS; ++c) {
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            state_out[rows + r * D + c] = s[c][r];
        }
    }
}

typedef decltype(gdn_rule<2>) gdn_rule_64_t;
template [[host_name("gdn_rule_d64")]] kernel gdn_rule_64_t gdn_rule<2>;
typedef decltype(gdn_rule<4>) gdn_rule_128_t;
template [[host_name("gdn_rule_d128")]] kernel gdn_rule_128_t gdn_rule<4>;

// out = rms_norm(o) * norm * gate(z) over each token's head, in place: a simdgroup a (token, head).
kernel void gdn_finish(
        device float *out [[buffer(0)]],
        device const float *z [[buffer(1)]],
        device const float *norm [[buffer(2)]],
        constant int &D [[buffer(3)]],
        constant float &eps [[buffer(4)]],
        constant int &gate_silu [[buffer(5)]],
        uint row [[threadgroup_position_in_grid]],
        uint lane [[thread_index_in_simdgroup]]) {
    device float *o = out + (size_t)row * D;
    device const float *zr = z + (size_t)row * D;
    float sum = 0.f;
    for (int j = lane; j < D; j += 32) {
        sum += o[j] * o[j];
    }
    const float inv = rsqrt(simd_sum(sum) / D + eps);
    for (int j = lane; j < D; j += 32) {
        const float gate = gate_silu ? silu_f(zr[j]) : sigmoid_f(zr[j]);
        o[j] = o[j] * inv * norm[j] * gate;
    }
}

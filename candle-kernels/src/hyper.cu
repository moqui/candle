// Hyper-connections (Qwen4's gated residual; DeepSeek-style residual streams): the residual is `hc` streams of `d`,
// `(rows, hc, d)` row-major.
//
//   hc_norm:    y[r][s][j]  = x[r][s][j] * rsqrt(mean_j(x[r][s][:]^2) + eps) * w[s][j]
//   hc_mix:     y[r][j]     = (1/hc) * sum_s xn[r][s][j] * sigmoid(gate[r][s][j])
//   hc_combine: y[r][s][j]  = res[r][s][j] + out[r][j] * 2 * sigmoid(inject[r][s] * scale)
#include <stdint.h>

// One block per (row, stream); blockDim.x a multiple of 32, at most 1024.
extern "C" __global__ void hc_norm_f32(const float *x, const float *w, float *y, int hc, int d, float eps) {
    const int rs = blockIdx.x;
    const int s = rs % hc;
    const float *xr = x + (size_t)rs * d;
    float *yr = y + (size_t)rs * d;
    float sum = 0.f;
    for (int j = threadIdx.x; j < d; j += blockDim.x) {
        sum += xr[j] * xr[j];
    }
    __shared__ float red[32];
    for (int o = 16; o > 0; o >>= 1) {
        sum += __shfl_xor_sync(0xffffffff, sum, o);
    }
    if (threadIdx.x % 32 == 0) {
        red[threadIdx.x / 32] = sum;
    }
    __syncthreads();
    if (threadIdx.x < 32) {
        float t = threadIdx.x < blockDim.x / 32 ? red[threadIdx.x] : 0.f;
        for (int o = 16; o > 0; o >>= 1) {
            t += __shfl_xor_sync(0xffffffff, t, o);
        }
        if (threadIdx.x == 0) {
            red[0] = t;
        }
    }
    __syncthreads();
    const float inv = rsqrtf(red[0] / d + eps);
    const float *ws = w + (size_t)s * d;
    for (int j = threadIdx.x; j < d; j += blockDim.x) {
        yr[j] = xr[j] * inv * ws[j];
    }
}

// One thread per (row, j).
extern "C" __global__ void hc_mix_f32(const float *xn, const float *gate, float *y, int rows, int hc, int d) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)rows * d) {
        return;
    }
    const size_t r = i / d;
    const int j = i % d;
    float acc = 0.f;
    for (int s = 0; s < hc; ++s) {
        const size_t at = (r * hc + s) * d + j;
        acc += xn[at] / (1.f + expf(-gate[at]));
    }
    y[i] = acc / hc;
}

// One thread per (row, stream, j).
extern "C" __global__ void hc_combine_f32(const float *res, const float *out, const float *inject, float *y, int rows,
                                          int hc, int d, float scale) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)rows * hc * d) {
        return;
    }
    const size_t rs = i / d;
    const size_t r = rs / hc;
    const int j = i % d;
    const float w = 2.f / (1.f + expf(-inject[rs] * scale));
    y[i] = res[i] + out[r * d + j] * w;
}

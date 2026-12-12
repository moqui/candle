// One token's product with Q8_0 weights of short rows, y = W x, for a decode step: the input read as f32 (no quantizing
// pass before it, as the MMVQ path has), each Q8_0 block (an f16 scale and 32 signed bytes, 34 bytes, so only 2-byte
// aligned) dequantized against its 32 values. `TPR` threads share a row and a block of 256 threads holds 256 / TPR
// rows, where MMVQ gives each row a block of threads that a row of a few Q8_0 blocks leaves mostly idle. (On longer
// rows MMVQ is the faster: this kernel's per-thread 2-byte loads do not keep up with its.)

#include <cuda_fp16.h>
#include <stdint.h>

#define GEMV_THREADS 256
#define Q8_0_BYTES 34

template <int TPR>
__device__ __forceinline__ void gemv_q8_0(const uint8_t *__restrict__ w, const float *__restrict__ x,
                                          float *__restrict__ y, const int nrows, const int nb) {
    constexpr int R = GEMV_THREADS / TPR;
    const int tid = threadIdx.x;
    const int r_in = tid / TPR;
    const int lane = tid % TPR;
    const int row = blockIdx.x * R + r_in;
    float acc = 0.0f;
    if (row < nrows) {
        const uint8_t *wr = w + (size_t)row * nb * Q8_0_BYTES;
        for (int b = lane; b < nb; b += TPR) {
            const uint8_t *blk = wr + (size_t)b * Q8_0_BYTES;
            const float d = __half2float(*reinterpret_cast<const __half *>(blk));
            const uint16_t *q = reinterpret_cast<const uint16_t *>(blk + 2);
            const float4 *xv = reinterpret_cast<const float4 *>(x + (size_t)b * 32);
            float s = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; i++) {
                const float4 xx = __ldg(xv + i);
                const uint16_t lo = q[2 * i];
                const uint16_t hi = q[2 * i + 1];
                s += (float)(int8_t)(lo & 0xff) * xx.x + (float)(int8_t)(lo >> 8) * xx.y +
                     (float)(int8_t)(hi & 0xff) * xx.z + (float)(int8_t)(hi >> 8) * xx.w;
            }
            acc += d * s;
        }
    }
    if (TPR <= 32) {
#pragma unroll
        for (int o = TPR / 2; o > 0; o >>= 1) {
            acc += __shfl_xor_sync(0xffffffff, acc, o, TPR);
        }
        if (lane == 0 && row < nrows) {
            y[row] = acc;
        }
    } else {
        // A row over several warps: each warp's sum, then the row's warps' sums.
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            acc += __shfl_xor_sync(0xffffffff, acc, o);
        }
        __shared__ float part[GEMV_THREADS / 32];
        if ((tid & 31) == 0) {
            part[tid / 32] = acc;
        }
        __syncthreads();
        if (lane == 0 && row < nrows) {
            float s = 0.0f;
#pragma unroll
            for (int w2 = 0; w2 < TPR / 32; w2++) {
                s += part[r_in * (TPR / 32) + w2];
            }
            y[row] = s;
        }
    }
}

#define GEMV_Q8_0(TPR)                                                                                        \
    extern "C" __global__ void __launch_bounds__(GEMV_THREADS)                                               \
        gemv_q8_0_f32_t##TPR(const uint8_t *__restrict__ w, const float *__restrict__ x,                     \
                             float *__restrict__ y, const int nrows, const int nb) {                          \
        gemv_q8_0<TPR>(w, x, y, nrows, nb);                                                                   \
    }

GEMV_Q8_0(8)
GEMV_Q8_0(16)
GEMV_Q8_0(32)
GEMV_Q8_0(64)
GEMV_Q8_0(128)

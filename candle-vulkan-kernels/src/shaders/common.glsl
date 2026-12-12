// Shared definitions for candle's Vulkan compute shaders.
//
// The f32 to bf16 rounding is ported from ggml-vulkan's types.glsl (llama.cpp, MIT; see LICENSE-ggml), with a NaN
// case added. The f16 conversions are written out in integer arithmetic so that no shader needs the Float16
// capability and every device rounds the same way (to nearest, ties to even, as the `half` crate does).
//
// The build script passes, per variant:
// - NEED_8BIT, NEED_16BIT, NEED_INT64: the storage and arithmetic extensions the variant's types need;
// - A_KIND, B_KIND, D_KIND: an operand's element type (K_* below), where the shader has typed operands;
// - ELEM_BITS: the element size of shaders that only move bits (copies, fills, gathers);
// - NATIVE_F16: f16 operands (A_KIND only) are read as float16_t and converted by the device, which is exact and
//   needs only 16-bit storage, not shaderFloat16. Stores still convert in integer arithmetic, whose rounding is the
//   same on every device.

#extension GL_EXT_control_flow_attributes : enable
#if defined(NEED_8BIT)
#extension GL_EXT_shader_8bit_storage : require
#endif
#if defined(NEED_16BIT)
#extension GL_EXT_shader_16bit_storage : require
#endif
#if defined(NEED_INT64)
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#endif

#define WG_SIZE 256
#define MAX_DIMS 6

// Element types. The float kinds come first so that `KIND <= K_BF16` tests for a float.
#define K_F32 0
#define K_F16 1
#define K_BF16 2
#define K_U8 3
#define K_U32 4
#define K_I64 5
// f64, for casts to and from f32 only: its values are moved as bits (uvec2) and converted in integer arithmetic.
#define K_F64 6

// Compute classes: the type an operand is worked on in.
#define C_FLOAT 0
#define C_UINT 1
#define C_I64 2

// The flat index of this invocation in a dispatch of (x, y) workgroups of WG_SIZE: the host splits a large count
// over y as x is capped at 65535.
uint global_index() {
    return (gl_WorkGroupID.y * gl_NumWorkGroups.x + gl_WorkGroupID.x) * WG_SIZE + gl_LocalInvocationID.x;
}

uint workgroup_index() {
    return gl_WorkGroupID.y * gl_NumWorkGroups.x + gl_WorkGroupID.x;
}

float bf16_to_f32(uint u) {
    return uintBitsToFloat(u << 16);
}

uint f32_to_bf16(float f) {
    uint u = floatBitsToUint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) {
        // NaN: keep the sign and set the quiet bit, as half::bf16::from_f32 does.
        return (u >> 16) | 0x40u;
    }
    return (u + (0x7fffu + ((u >> 16) & 1u))) >> 16;
}

float f16_to_f32(uint h) {
    uint s = (h & 0x8000u) << 16;
    uint e = (h >> 10) & 0x1fu;
    uint m = h & 0x3ffu;
    if (e == 0u) {
        // Zero or subnormal: m * 2^-24, which is a normal f32.
        float v = float(m) * 5.9604644775390625e-8;
        return s != 0u ? -v : v;
    }
    if (e == 31u) {
        return uintBitsToFloat(s | 0x7f800000u | (m << 13));
    }
    return uintBitsToFloat(s | ((e + 112u) << 23) | (m << 13));
}

uint f32_to_f16(float f) {
    uint x = floatBitsToUint(f);
    uint s = (x >> 16) & 0x8000u;
    uint e = (x >> 23) & 0xffu;
    uint m = x & 0x7fffffu;
    if (e == 255u) {
        return s | 0x7c00u | (m != 0u ? (0x200u | (m >> 13)) : 0u);
    }
    int ee = int(e) - 112;
    if (ee >= 31) {
        return s | 0x7c00u;
    }
    if (ee <= 0) {
        if (ee < -10) {
            return s;
        }
        m |= 0x800000u;
        uint shift = uint(14 - ee);
        uint hm = m >> shift;
        uint rem = m & ((1u << shift) - 1u);
        uint halfway = 1u << (shift - 1u);
        if (rem > halfway || (rem == halfway && (hm & 1u) != 0u)) {
            hm += 1u;
        }
        return s | hm;
    }
    uint hm = m >> 13;
    uint rem = m & 0x1fffu;
    uint r = s | (uint(ee) << 10) | hm;
    // A carry out of the mantissa moves into the exponent, which is the right result (up to infinity).
    if (rem > 0x1000u || (rem == 0x1000u && (hm & 1u) != 0u)) {
        r += 1u;
    }
    return r;
}

// Float to integer conversions saturate and send NaN to zero, as Rust's `as` does.
uint f32_to_u8_sat(float f) {
    if (!(f > 0.0)) {
        return 0u;
    }
    return f >= 255.0 ? 255u : uint(f);
}

uint f32_to_u32_sat(float f) {
    if (!(f > 0.0)) {
        return 0u;
    }
    return f >= 4294967296.0 ? 0xffffffffu : uint(f);
}

#if defined(NEED_INT64)
int64_t f32_to_i64_sat(float f) {
    if (isnan(f)) {
        return int64_t(0);
    }
    if (f >= 9223372036854775808.0) {
        return int64_t(0x7fffffffffffffffl);
    }
    if (f <= -9223372036854775808.0) {
        return int64_t(0x8000000000000000l);
    }
    return int64_t(f);
}
#endif

// f64 bits (the low word first) to the nearest f32, ties to even, as Rust's `as f32`; NaN stays NaN (quiet). In 64-bit
// integers, so that the kernel needs shaderInt64 rather than shaderFloat64.
#if defined(NEED_INT64)
float f64_bits_to_f32(uvec2 v) {
    const uint sign = v.y & 0x80000000u;
    const uint e = (v.y >> 20) & 0x7ffu;
    const uint64_t m = ((uint64_t(v.y) & 0xfffffUL) << 32) | uint64_t(v.x);
    if (e == 0x7ffu) {
        return uintBitsToFloat(m != 0UL ? (sign | 0x7fc00000u | uint(m >> 29)) : (sign | 0x7f800000u));
    }
    const int ee = int(e) - 896; // 1023 - 127
    if (ee >= 255) {
        return uintBitsToFloat(sign | 0x7f800000u);
    }
    if (ee <= 0) {
        // An f32 subnormal (or zero): the significand, its leading 1 made explicit, shifted to 2^-149's place.
        const uint s = uint(30 - ee);
        if (e == 0u || s > 53u) {
            return uintBitsToFloat(sign);
        }
        const uint64_t sig = m | (1UL << 52);
        uint r = uint(sig >> s);
        const uint64_t rem = sig & ((1UL << s) - 1UL);
        const uint64_t half_ulp = 1UL << (s - 1u);
        if (rem > half_ulp || (rem == half_ulp && (r & 1u) != 0u)) {
            r += 1u;
        }
        return uintBitsToFloat(sign | r);
    }
    const uint mm = uint(m >> 29);
    const uint64_t rem = m & 0x1fffffffUL;
    uint r = sign | (uint(ee) << 23) | mm;
    // A carry out of the mantissa moves into the exponent, which is the right result (up to infinity).
    if (rem > 0x10000000UL || (rem == 0x10000000UL && (mm & 1u) != 0u)) {
        r += 1u;
    }
    return uintBitsToFloat(r);
}
#endif

// An f32 as f64 bits (the low word first), exactly.
uvec2 f32_to_f64_bits(float f) {
    const uint x = floatBitsToUint(f);
    const uint sign = x & 0x80000000u;
    const uint e = (x >> 23) & 0xffu;
    uint m = x & 0x7fffffu;
    if (e == 255u) {
        return uvec2(m << 29, sign | 0x7ff00000u | (m >> 3));
    }
    uint ef = e + 896u;
    if (e == 0u) {
        if (m == 0u) {
            return uvec2(0u, sign);
        }
        // A subnormal: m * 2^-149 is 1.f * 2^(p - 149), p the place of m's leading 1.
        const uint p = uint(findMSB(m));
        ef = p + 874u;
        m = (m << (23u - p)) & 0x7fffffu;
    }
    return uvec2(m << 29, sign | (ef << 20) | (m >> 3));
}

// Per-operand type definitions: X_T is the stored type, X_CT the compute type, X_CLASS its class, X_LOAD(v) a stored
// value in the compute type, and X_STORE(v) a compute value as stored.

#if defined(A_KIND)
#if A_KIND == K_F32
#define A_T float
#define A_CT float
#define A_CLASS C_FLOAT
#define A_LOAD(v) (v)
#elif A_KIND == K_F16 && defined(NATIVE_F16)
#define A_T float16_t
#define A_CT float
#define A_CLASS C_FLOAT
#define A_LOAD(v) float(v)
#elif A_KIND == K_F16
#define A_T uint16_t
#define A_CT float
#define A_CLASS C_FLOAT
#define A_LOAD(v) f16_to_f32(uint(v))
#elif A_KIND == K_BF16
#define A_T uint16_t
#define A_CT float
#define A_CLASS C_FLOAT
#define A_LOAD(v) bf16_to_f32(uint(v))
#elif A_KIND == K_U8
#define A_T uint8_t
#define A_CT uint
#define A_CLASS C_UINT
#define A_LOAD(v) uint(v)
#elif A_KIND == K_U32
#define A_T uint
#define A_CT uint
#define A_CLASS C_UINT
#define A_LOAD(v) (v)
#elif A_KIND == K_I64
#define A_T int64_t
#define A_CT int64_t
#define A_CLASS C_I64
#define A_LOAD(v) (v)
#elif A_KIND == K_F64
#define A_T uvec2
#define A_CT float
#define A_CLASS C_FLOAT
#define A_LOAD(v) f64_bits_to_f32(v)
#endif
#endif

#if defined(D_KIND)
#if D_KIND == K_F32
#define D_T float
#define D_CT float
#define D_CLASS C_FLOAT
#define D_STORE(v) (v)
#elif D_KIND == K_F16
#define D_T uint16_t
#define D_CT float
#define D_CLASS C_FLOAT
#define D_STORE(v) uint16_t(f32_to_f16(v))
#elif D_KIND == K_BF16
#define D_T uint16_t
#define D_CT float
#define D_CLASS C_FLOAT
#define D_STORE(v) uint16_t(f32_to_bf16(v))
#elif D_KIND == K_U8
#define D_T uint8_t
#define D_CT uint
#define D_CLASS C_UINT
#define D_STORE(v) uint8_t((v) & 0xffu)
#elif D_KIND == K_U32
#define D_T uint
#define D_CT uint
#define D_CLASS C_UINT
#define D_STORE(v) (v)
#elif D_KIND == K_I64
#define D_T int64_t
#define D_CT int64_t
#define D_CLASS C_I64
#define D_STORE(v) (v)
#elif D_KIND == K_F64
#define D_T uvec2
#define D_CT float
#define D_CLASS C_FLOAT
#define D_STORE(v) f32_to_f64_bits(v)
#endif
#endif

// Raw element types for the shaders that only move bits.
#if defined(ELEM_BITS)
#if ELEM_BITS == 8
#define E_T uint8_t
#elif ELEM_BITS == 16
#define E_T uint16_t
#elif ELEM_BITS == 32
#define E_T uint
#elif ELEM_BITS == 64
#define E_T uvec2
#endif
#endif

// The element offset, in an operand of strides STRIDES, of the IDX-th element (in row-major order) of a shape of
// RANK dimensions DIMS. The host merges dimensions first, so RANK is small.
#define STRIDED_OFFSET(OUT, IDX, RANK, DIMS, STRIDES)                                                                  \
    {                                                                                                                  \
        uint _rem = (IDX);                                                                                             \
        OUT = 0u;                                                                                                      \
        [[unroll]] for (int _d = MAX_DIMS - 1; _d >= 0; _d--) {                                                        \
            if (_d < int(RANK)) {                                                                                      \
                uint _n = DIMS[_d];                                                                                    \
                OUT += (_rem % _n) * STRIDES[_d];                                                                      \
                _rem /= _n;                                                                                            \
            }                                                                                                          \
        }                                                                                                              \
    }

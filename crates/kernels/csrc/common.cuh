// Shared device helpers for NemoChonk-Nano sm_120a kernels.
// Matches docs/SPEC.md §2.2/§2.3/§2.4 conversion and codebook math exactly.
#pragma once
#include <cuda_runtime.h>
#include <stdint.h>

// ---------------------------------------------------------------------------
// BF16 / F16 / FP8_E4M3FN / E2M1 conversions (bit-exact with CPU reference)
// ---------------------------------------------------------------------------

__device__ __forceinline__ float bf16_to_f32_dev(uint16_t bits) {
    return __uint_as_float((uint32_t)bits << 16);
}

__device__ __forceinline__ uint16_t f32_to_bf16_bits_dev(float x) {
    uint32_t bits = __float_as_uint(x);
    if (isnan(x)) {
        return (uint16_t)((bits >> 16) | 0x0040u);
    }
    uint32_t lsb = (bits >> 16) & 1u;
    uint32_t rounded = bits + 0x7fffu + lsb;
    return (uint16_t)(rounded >> 16);
}

__device__ __forceinline__ float round_bf16_dev(float x) {
    return bf16_to_f32_dev(f32_to_bf16_bits_dev(x));
}

__device__ __forceinline__ float f16_to_f32_dev(uint16_t bits) {
    uint32_t sign = (uint32_t)(bits >> 15);
    int exp = (int)((bits >> 10) & 0x1fu);
    uint32_t mant = (uint32_t)(bits & 0x3ffu);
    float out;
    if (exp == 0) {
        if (mant == 0) {
            out = 0.0f;
        } else {
            out = (float)mant * exp2f(-24.0f);
        }
    } else if (exp == 31) {
        if (mant == 0) {
            out = INFINITY;
        } else {
            return NAN;
        }
    } else {
        out = (1.0f + (float)mant / 1024.0f) * exp2f((float)(exp - 15));
    }
    return sign ? -out : out;
}

__device__ __forceinline__ uint16_t f32_to_f16_bits_dev(float x) {
    uint32_t bits = __float_as_uint(x);
    uint16_t sign = (uint16_t)((bits >> 16) & 0x8000u);
    int exp = (int)((bits >> 23) & 0xffu);
    uint32_t mant = bits & 0x007fffffu;

    if (exp == 255) {
        if (mant == 0) {
            return (uint16_t)(sign | 0x7c00u);
        }
        uint16_t nan_mant = (uint16_t)(mant >> 13);
        if (nan_mant < 1) nan_mant = 1;
        return (uint16_t)(sign | 0x7c00u | nan_mant | 0x0200u);
    }
    int e = exp - 127 + 15;
    if (e >= 31) {
        return (uint16_t)(sign | 0x7c00u);
    }
    if (e <= 0) {
        if (e < -10) {
            return sign;
        }
        uint32_t m = mant | 0x00800000u;
        uint32_t shift = (uint32_t)(14 - e);
        uint32_t q = m >> shift;
        uint32_t rem = m & ((1u << shift) - 1u);
        uint32_t half = 1u << (shift - 1u);
        uint16_t h_mant = (uint16_t)q;
        if (rem > half || (rem == half && (q & 1u) == 1u)) {
            h_mant++;
        }
        if (h_mant >= 0x400u) {
            return (uint16_t)(sign | 0x0400u);
        }
        return (uint16_t)(sign | h_mant);
    }

    uint32_t lsb = (mant >> 13) & 1u;
    uint32_t rounded = mant + 0x0fffu + lsb;
    uint16_t h_mant = (uint16_t)(rounded >> 13);
    int h_exp = e;
    if (h_mant >= 0x400u) {
        h_mant = 0;
        h_exp++;
        if (h_exp >= 31) {
            return (uint16_t)(sign | 0x7c00u);
        }
    }
    return (uint16_t)(sign | ((uint16_t)h_exp << 10) | h_mant);
}

__device__ __forceinline__ float f16_from_bytes_dev(const uint8_t* p) {
    uint16_t bits = (uint16_t)p[0] | ((uint16_t)p[1] << 8);
    return f16_to_f32_dev(bits);
}

__device__ __forceinline__ float fp8_e4m3_to_f32_dev(uint8_t byte) {
    uint32_t sign = byte & 0x80u;
    uint32_t exp = (byte >> 3) & 0x0fu;
    uint32_t mant = byte & 0x07u;
    if (exp == 0x0fu && mant == 0x07u) {
        return NAN;
    }
    float v;
    if (exp == 0) {
        v = (float)mant * exp2f(-9.0f);
    } else {
        v = (1.0f + (float)mant / 8.0f) * exp2f((float)((int)exp - 7));
    }
    return sign ? -v : v;
}

__device__ __forceinline__ uint8_t f32_to_fp8_e4m3_dev(float x) {
    if (isnan(x)) {
        return 0x7fu;
    }
    uint8_t sign = signbit(x) ? 0x80u : 0x00u;
    float ax = fabsf(x);
    if (ax >= 448.0f) {
        return (uint8_t)(sign | 0x7eu);
    }
    if (ax < exp2f(-6.0f)) {
        int q = (int)rintf(ax * 512.0f);
        if (q >= 8) {
            return (uint8_t)(sign | 0x08u);
        }
        if (q < 0) q = 0;
        return (uint8_t)(sign | (uint8_t)q);
    }
    uint32_t bits = __float_as_uint(ax);
    int exp_unbiased = (int)((bits >> 23) & 0xffu) - 127;
    float sig = ax / exp2f((float)exp_unbiased); // [1,2)
    int m = (int)rintf((sig - 1.0f) * 8.0f);
    int ef = exp_unbiased + 7;
    if (m >= 8) {
        m = 0;
        ef++;
    }
    if (ef > 15 || (ef == 15 && m > 6)) {
        return (uint8_t)(sign | 0x7eu);
    }
    return (uint8_t)(sign | ((uint8_t)ef << 3) | (uint8_t)m);
}

__device__ __forceinline__ float e2m1_decode_dev(uint32_t nib) {
    switch (nib & 0xfu) {
        case 0: return 0.0f;
        case 1: return 0.5f;
        case 2: return 1.0f;
        case 3: return 1.5f;
        case 4: return 2.0f;
        case 5: return 3.0f;
        case 6: return 4.0f;
        case 7: return 6.0f;
        case 8: return -0.0f;
        case 9: return -0.5f;
        case 10: return -1.0f;
        case 11: return -1.5f;
        case 12: return -2.0f;
        case 13: return -3.0f;
        case 14: return -4.0f;
        default: return -6.0f;
    }
}

__device__ __forceinline__ uint8_t e2m1_encode_dev(float u) {
    uint8_t sgn = (u < 0.0f) ? 8u : 0u;
    float a = fabsf(u);
    uint8_t mag;
    if (a < 0.25f) mag = 0;
    else if (a < 0.75f) mag = 1;
    else if (a < 1.25f) mag = 2;
    else if (a < 1.75f) mag = 3;
    else if (a < 2.50f) mag = 4;
    else if (a < 3.50f) mag = 5;
    else if (a < 5.00f) mag = 6;
    else mag = 7;
    return (uint8_t)(sgn | mag);
}

__device__ __forceinline__ float e8m0_to_f32_dev(uint8_t s) {
    return __uint_as_float((uint32_t)s << 23);
}

__device__ __forceinline__ float clamped_relu2_dev(float x) {
    float t = fminf(fmaxf(x / 16.0f, -10.0f), 10.0f);
    float c = round_bf16_dev(16.0f * tanhf(t));
    float r = fmaxf(c, 0.0f);
    return round_bf16_dev(r * r);
}

__device__ __forceinline__ float sigmoid_dev(float x) {
    return 1.0f / (1.0f + expf(-x));
}

// ---------------------------------------------------------------------------
// Warp utilities + H_256
// ---------------------------------------------------------------------------

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float warp_sum_xor(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, off));
    }
    return v;
}

// Warp-level H_256: lane l holds elements [8l .. 8l+7] of the 256-element chunk.
// Applies all 8 butterfly stages then multiplies by 1/16 (0.0625).
__device__ __forceinline__ void warp_fwht_256(float r[8], int lane) {
    // local strides 1, 2, 4
    #pragma unroll
    for (int i = 0; i < 8; i += 2) {
        float lo = r[i], hi = r[i + 1];
        r[i] = lo + hi;
        r[i + 1] = lo - hi;
    }
    #pragma unroll
    for (int i = 0; i < 8; i += 4) {
        float a0 = r[i], a1 = r[i + 1], b0 = r[i + 2], b1 = r[i + 3];
        r[i] = a0 + b0;
        r[i + 2] = a0 - b0;
        r[i + 1] = a1 + b1;
        r[i + 3] = a1 - b1;
    }
    {
        float a0 = r[0], a1 = r[1], a2 = r[2], a3 = r[3];
        float b0 = r[4], b1 = r[5], b2 = r[6], b3 = r[7];
        r[0] = a0 + b0;
        r[4] = a0 - b0;
        r[1] = a1 + b1;
        r[5] = a1 - b1;
        r[2] = a2 + b2;
        r[6] = a2 - b2;
        r[3] = a3 + b3;
        r[7] = a3 - b3;
    }
    // cross-lane strides 8,16,32,64,128 -> lane xor masks 1,2,4,8,16
    #pragma unroll
    for (int mask = 1; mask < 32; mask <<= 1) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float other = __shfl_xor_sync(0xffffffffu, r[j], mask);
            r[j] = (lane & mask) ? (other - r[j]) : (r[j] + other);
        }
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        r[j] *= 0.0625f;
    }
}

// AbsVQ codebook entry (u8 / 64.0)
__device__ __forceinline__ float cb4d_dev(const uint8_t* cb, uint32_t idx, int j) {
    return (float)__ldg(cb + idx * 4u + (uint32_t)j) * (1.0f / 64.0f);
}
__device__ __forceinline__ float cb8_dev(const uint8_t* cb, uint32_t idx, int j) {
    return (float)__ldg(cb + idx * 8u + (uint32_t)j) * (1.0f / 64.0f);
}

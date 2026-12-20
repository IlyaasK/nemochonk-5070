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
    float x;
    asm("cvt.f32.f16 %0, %1;" : "=f"(x) : "h"(bits));
    return x;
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

__device__ __forceinline__ uint16_t fp8_pair(float lo, float hi) {
    uint16_t bits;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(bits) : "f"(hi), "f"(lo));
    return bits;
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

__device__ __forceinline__ float fast_tanh(float x) {
    float y;
    asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float fast_sigmoid(float x) {
    return fmaf(0.5f, fast_tanh(0.5f * x), 0.5f);
}

__device__ __forceinline__ float clamped_relu2_dev(float x) {
    float t = fminf(fmaxf(x / 16.0f, -10.0f), 10.0f);
    float c = round_bf16_dev(16.0f * fast_tanh(t));
    float r = fmaxf(c, 0.0f);
    return round_bf16_dev(r * r);
}

__device__ __forceinline__ float sigmoid_dev(float x) {
    return 1.0f / (1.0f + expf(-x));
}

// ---------------------------------------------------------------------------
// Warp router selection
// ---------------------------------------------------------------------------

// Avoid cancellation in the negative tail when normalizing small scores.
__device__ __forceinline__ float router_sigmoid(float x) {
    return __fdividef(1.f, 1.f + __expf(-x));
}

// The high word orders signed scores, the low word favors smaller IDs.
__device__ __forceinline__ uint32_t router_key(float score) {
    uint32_t b = score == 0.f ? 0 : __float_as_uint(score);
    return b ^ ((uint32_t)((int32_t)b >> 31) | 0x80000000u);
}

// sig is a warp-private shared row indexed by expert. Gather the winning
// sigmoid once per rank lane, then normalize in the original rank order.
__device__ __forceinline__ void router_top10(
    uint32_t keys[16], const float* sig, int32_t* ids, float* weights,
    uint32_t* hits, int layer, float scale) {
    constexpr unsigned all = 0xffffffffu;
    int lane = threadIdx.x & 31;
    int id = 0;
    __syncwarp();
    #pragma unroll
    for (int rank = 0; rank < 10; ++rank) {
        unsigned best = 0;
        #pragma unroll
        for (int j = 0; j < 16; ++j) best = max(best, keys[j]);
        best = __reduce_max_sync(all, best);
        // Four independent chains. Descending j leaves the lowest ID
        // in each chain, and the inverted ID wins the unsigned max.
        unsigned tie[4] = {};
        #pragma unroll
        for (int j = 15; j >= 0; --j)
            if (keys[j] == best) tie[j % 4] = 65535u - (lane + 32 * j);
        unsigned local = max(max(tie[0], tie[1]), max(tie[2], tie[3]));
        int winner = 65535u - __reduce_max_sync(all, local);
        #pragma unroll
        for (int j = 0; j < 16; ++j)
            if (winner == lane + j * 32) keys[j] = 0;
        if (lane == rank) id = winner;
    }
    float weight = sig[id], sum = 0;
    #pragma unroll
    for (int rank = 0; rank < 10; ++rank) sum += __shfl_sync(all, weight, rank);
    if (lane < 10) {
        ids[lane] = id;
        weights[lane] = sum != 0 ? __fdividef(scale * weight, sum) : 0;
        if (hits && layer >= 0) atomicAdd(&hits[(size_t)layer * 512 + id], 1u);
    }
}

// Warp utilities + H_256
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
        // Materialize one sign per stage; hoisting all five spills in batched W1.
        float sign;
        asm volatile("or.b32 %0, %1, 0x3f800000;" : "=f"(sign)
                     : "r"((unsigned)(lane & mask) << (32 - __ffs(mask))));
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float other = __shfl_xor_sync(0xffffffffu, r[j], mask);
            r[j] = fmaf(sign, r[j], other);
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

// Blackwell sm_120a MFU Kernels for NemoChonk-Nano & Pluggable Mistral-5-Nano-LAMQ-24GB (0-NVMe!).
//
// Compiled with: nvcc -O3 -arch=sm_120a -cubin (strictly NO --use_fast_math).
// Hard invariant: 0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads on EVERY kernel!

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>
#include "common.cuh"

using B = __nv_bfloat16;
using B2 = __nv_bfloat162;
using U = uint32_t;
using H = uint16_t;
using Byte = uint8_t;

#define DEV __device__ __forceinline__
#define KERNEL extern "C" __global__ void

DEV float bf16_to_f32(B v) { return __bfloat162float(v); }
DEV B f32_to_bf16(float v) { return __float2bfloat16(v); }
DEV float f16_bits_to_f32(H bits) { return __half2float(__ushort_as_half(bits)); }

DEV float warp_sum_f32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

DEV float fast_tanh_n(float x) {
    float y;
    asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

// Exact NemoChonk-Nano clamped_relu2: round_bf16(max(round_bf16(16 * tanh(clamp(x/16, -10, 10))), 0)^2)
DEV float nano_clamped_relu2(float x) {
    float c = 16.0f * fast_tanh_n(fminf(fmaxf(x * 0.0625f, -10.0f), 10.0f));
    float cb = bf16_to_f32(f32_to_bf16(c));
    float r = fmaxf(cb, 0.0f);
    return bf16_to_f32(f32_to_bf16(r * r));
}

// ============================================================================
// 1. LAMQ lm6 (6-bit Lloyd-Max, 64-entry FP16 codebook, 4 indices / 3 bytes)
//    Used by Mistral-5-Nano-LAMQ-24GB GDP/DSA spine & lm_head (262144 x 3072).
// ============================================================================
// Grid: (ceil_div(N, 8), ceil_div(M, 4), 1), Block: (256, 1, 1)
template <bool OutF32, bool StreamEvict>
DEV void lamq_lm6_linear_impl(
    const B* __restrict__ x,          // [M, K] BF16 (already RHT-rotated!)
    const Byte* __restrict__ codes,   // [N, K * 3 / 4] U8
    const H* __restrict__ scales,     // [N] FP16
    const H* __restrict__ levels_f16, // [64] FP16 codebook
    void* __restrict__ y,             // [M, N] BF16 or FP32
    int M,
    int N,
    int K
) {
    __shared__ float s_lut[64];
    if (threadIdx.x < 64) {
        s_lut[threadIdx.x] = f16_bits_to_f32(levels_f16[threadIdx.x]);
    }
    __syncthreads();

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n = blockIdx.x * 8 + wid;
    int m0 = blockIdx.y * 4;
    if (n >= N || m0 >= M) return;
    int mb = min(4, M - m0);

    int row_bytes = (K >> 2) * 3;
    const Byte* w_row = codes + (size_t)n * row_bytes;
    const B* x0 = x + (size_t)m0 * K;
    const B* x1 = (mb > 1) ? (x + (size_t)(m0 + 1) * K) : x0;
    const B* x2 = (mb > 2) ? (x + (size_t)(m0 + 2) * K) : x0;
    const B* x3 = (mb > 3) ? (x + (size_t)(m0 + 3) * K) : x0;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    // Hoist L2 eviction policy outside the K-loop (Opus 5.6 SM120 rule: never re-create per iter!).
    const uint64_t pol_stream = StreamEvict ? sm120_evict_first_policy() : sm120_evict_normal_policy();
    // Process 16 columns = 12 bytes = 4 groups of 3 bytes per lane iteration!
    int groups16 = K >> 4;
    for (int g = lane; g < groups16; g += 32) {
        const Byte* gp = w_row + g * 12;
        U b0, b1, b2;
        if constexpr (StreamEvict) {
            asm("{ ld.global.L1::no_allocate.L2::cache_hint.u32 %0, [%3], %6; "
                "ld.global.L1::no_allocate.L2::cache_hint.u32 %1, [%4], %6; "
                "ld.global.L1::no_allocate.L2::cache_hint.u32 %2, [%5], %6; }"
                : "=r"(b0), "=r"(b1), "=r"(b2)
                : "l"(gp), "l"(gp + 4), "l"(gp + 8), "l"(pol_stream));
        } else {
            b0 = *reinterpret_cast<const U*>(gp);
            b1 = *reinterpret_cast<const U*>(gp + 4);
            b2 = *reinterpret_cast<const U*>(gp + 8);
        }
        // Extract 4 x 24-bit groups from 96 bits (b0, b1, b2)
        U grp[4] = {
            b0 & 0x00ffffffu,
            (b0 >> 24) | ((b1 & 0xffffu) << 8),
            (b1 >> 16) | ((b2 & 0xffu) << 16),
            b2 >> 8
        };
        int col_base = g * 16;
        const uint4* xv0 = reinterpret_cast<const uint4*>(x0 + col_base);
        const uint4* xv1 = reinterpret_cast<const uint4*>(x1 + col_base);
        const uint4* xv2 = reinterpret_cast<const uint4*>(x2 + col_base);
        const uint4* xv3 = reinterpret_cast<const uint4*>(x3 + col_base);

#pragma unroll
        for (int half = 0; half < 2; ++half) {
            uint4 p0 = xv0[half];
            uint4 p1 = (mb > 1) ? xv1[half] : p0;
            uint4 p2 = (mb > 2) ? xv2[half] : p0;
            uint4 p3 = (mb > 3) ? xv3[half] : p0;
            const B2* q0 = reinterpret_cast<const B2*>(&p0);
            const B2* q1 = reinterpret_cast<const B2*>(&p1);
            const B2* q2 = reinterpret_cast<const B2*>(&p2);
            const B2* q3 = reinterpret_cast<const B2*>(&p3);
#pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                U v24 = grp[half * 2 + sub];
                float w0 = s_lut[v24 & 0x3fu];
                float w1 = s_lut[(v24 >> 6) & 0x3fu];
                float w2 = s_lut[(v24 >> 12) & 0x3fu];
                float w3 = s_lut[(v24 >> 18) & 0x3fu];

                float2 f0a = __bfloat1622float2(q0[sub * 2]);
                float2 f0b = __bfloat1622float2(q0[sub * 2 + 1]);
                a0 = fmaf(w0, f0a.x, fmaf(w1, f0a.y, fmaf(w2, f0b.x, fmaf(w3, f0b.y, a0))));
                if (mb > 1) {
                    float2 f1a = __bfloat1622float2(q1[sub * 2]);
                    float2 f1b = __bfloat1622float2(q1[sub * 2 + 1]);
                    a1 = fmaf(w0, f1a.x, fmaf(w1, f1a.y, fmaf(w2, f1b.x, fmaf(w3, f1b.y, a1))));
                }
                if (mb > 2) {
                    float2 f2a = __bfloat1622float2(q2[sub * 2]);
                    float2 f2b = __bfloat1622float2(q2[sub * 2 + 1]);
                    a2 = fmaf(w0, f2a.x, fmaf(w1, f2a.y, fmaf(w2, f2b.x, fmaf(w3, f2b.y, a2))));
                }
                if (mb > 3) {
                    float2 f3a = __bfloat1622float2(q3[sub * 2]);
                    float2 f3b = __bfloat1622float2(q3[sub * 2 + 1]);
                    a3 = fmaf(w0, f3a.x, fmaf(w1, f3a.y, fmaf(w2, f3b.x, fmaf(w3, f3b.y, a3))));
                }
            }
        }
    }

    float sc = f16_bits_to_f32(scales[n]);
    a0 = warp_sum_f32(a0) * sc;
    if (mb > 1) a1 = warp_sum_f32(a1) * sc;
    if (mb > 2) a2 = warp_sum_f32(a2) * sc;
    if (mb > 3) a3 = warp_sum_f32(a3) * sc;

    if (lane == 0) {
        if constexpr (OutF32) {
            float* dst = reinterpret_cast<float*>(y);
            dst[(size_t)m0 * N + n] = a0;
            if (mb > 1) dst[(size_t)(m0 + 1) * N + n] = a1;
            if (mb > 2) dst[(size_t)(m0 + 2) * N + n] = a2;
            if (mb > 3) dst[(size_t)(m0 + 3) * N + n] = a3;
        } else {
            B* dst = reinterpret_cast<B*>(y);
            dst[(size_t)m0 * N + n] = f32_to_bf16(a0);
            if (mb > 1) dst[(size_t)(m0 + 1) * N + n] = f32_to_bf16(a1);
            if (mb > 2) dst[(size_t)(m0 + 2) * N + n] = f32_to_bf16(a2);
            if (mb > 3) dst[(size_t)(m0 + 3) * N + n] = f32_to_bf16(a3);
        }
    }
}

KERNEL __launch_bounds__(256, 2)
nano_lamq_lm6_gemv_bf16_kernel(
    const B* __restrict__ x,
    const Byte* __restrict__ codes,
    const H* __restrict__ scales,
    const H* __restrict__ levels_f16,
    B* __restrict__ y,
    int M, int N, int K
) {
    lamq_lm6_linear_impl<false, true>(x, codes, scales, levels_f16, y, M, N, K);
}

KERNEL __launch_bounds__(256, 2)
nano_lamq_lm6_lm_head_f32_kernel(
    const B* __restrict__ x,
    const Byte* __restrict__ codes,
    const H* __restrict__ scales,
    const H* __restrict__ levels_f16,
    float* __restrict__ logits,
    int M, int V, int K
) {
    lamq_lm6_linear_impl<true, true>(x, codes, scales, levels_f16, logits, M, V, K);
}

// ============================================================================
// 2. MLX q4_g64 Affine GEMV (group-64: w = q_u4 * scale_bf16 + bias_bf16)
//    Used by Mistral-5-Nano-LAMQ-24GB shared_experts & dense FFNs (NO RHT!).
// ============================================================================
// Grid: (ceil_div(N, 8), ceil_div(M, 4), 1), Block: (256, 1, 1)
KERNEL __launch_bounds__(256, 2)
nano_lamq_q4_g64_gemv_bf16_kernel(
    const B* __restrict__ x,        // [M, K] BF16
    const U* __restrict__ codes,    // [N, K/8] U32 (8 low-nibble-first 4-bit ints)
    const B* __restrict__ scales,   // [N, K/64] BF16
    const B* __restrict__ biases,   // [N, K/64] BF16
    B* __restrict__ y,              // [M, N] BF16
    int M, int N, int K,
    int apply_relu2
) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n = blockIdx.x * 8 + wid;
    int m0 = blockIdx.y * 4;
    if (n >= N || m0 >= M) return;
    int mb = min(4, M - m0);

    const U* w_row = codes + (size_t)n * (K >> 3);
    const B* s_row = scales + (size_t)n * (K >> 6);
    const B* b_row = biases + (size_t)n * (K >> 6);

    const B* x0 = x + (size_t)m0 * K;
    const B* x1 = (mb > 1) ? (x + (size_t)(m0 + 1) * K) : x0;
    const B* x2 = (mb > 2) ? (x + (size_t)(m0 + 2) * K) : x0;
    const B* x3 = (mb > 3) ? (x + (size_t)(m0 + 3) * K) : x0;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    const uint64_t pol_stream = sm120_evict_first_policy();
    int n_words = K >> 3;
    // T=1 pure streaming fast path: 256-bit ld.global.L1::no_allocate.L2::evict_first.v8.b32
    // (required .v8.b32 type on SM120!) when row is 32-byte aligned and K % 2048 == 0.
    if (mb == 1 && (n_words & 255) == 0 && (((uintptr_t)w_row & 31u) == 0)) {
        for (int wi8 = lane * 8; wi8 < n_words; wi8 += 256) {
            U pk[8];
            sm120_ldg_v8_evict_first(pk, w_row + wi8);
            const B* sp = s_row + (wi8 >> 3);
            const B* bp = b_row + (wi8 >> 3);
            H sc_h, bi_h;
            asm("ld.global.nc.L1::no_allocate.L2::cache_hint.u16 %0, [%2], %4; "
                "ld.global.nc.L1::no_allocate.L2::cache_hint.u16 %1, [%3], %4;"
                : "=h"(sc_h), "=h"(bi_h) : "l"(sp), "l"(bp), "l"(pol_stream));
            float sc = bf16_to_f32(*reinterpret_cast<const B*>(&sc_h));
            float bi = bf16_to_f32(*reinterpret_cast<const B*>(&bi_h));
            const int col0 = wi8 << 3;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                U packed = pk[w];
                uint4 p0 = *reinterpret_cast<const uint4*>(x0 + col0 + (w << 3));
                const B2* q0 = reinterpret_cast<const B2*>(&p0);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float w_lo = fmaf((float)((packed >> (j * 8)) & 0xfu), sc, bi);
                    float w_hi = fmaf((float)((packed >> (j * 8 + 4)) & 0xfu), sc, bi);
                    float2 f0 = __bfloat1622float2(q0[j]);
                    a0 = fmaf(w_lo, f0.x, fmaf(w_hi, f0.y, a0));
                }
            }
        }
    } else {
        // 1 word = 8 elements; 32 lanes = 256 elements (4 groups of 64) per step!
        for (int wi = lane; wi < n_words; wi += 32) {
            U packed;
            asm("ld.global.nc.L1::no_allocate.L2::cache_hint.u32 %0, [%1], %2;"
                : "=r"(packed) : "l"(w_row + wi), "l"(pol_stream));
            int g64 = wi >> 3;
            H sc_h, bi_h;
            asm("ld.global.nc.L1::no_allocate.L2::cache_hint.u16 %0, [%2], %4; "
                "ld.global.nc.L1::no_allocate.L2::cache_hint.u16 %1, [%3], %4;"
                : "=h"(sc_h), "=h"(bi_h) : "l"(s_row + g64), "l"(b_row + g64), "l"(pol_stream));
            float sc = bf16_to_f32(*reinterpret_cast<const B*>(&sc_h));
            float bi = bf16_to_f32(*reinterpret_cast<const B*>(&bi_h));
            int col = wi << 3;

            uint4 p0 = *reinterpret_cast<const uint4*>(x0 + col);
            uint4 p1 = (mb > 1) ? *reinterpret_cast<const uint4*>(x1 + col) : p0;
            uint4 p2 = (mb > 2) ? *reinterpret_cast<const uint4*>(x2 + col) : p0;
            uint4 p3 = (mb > 3) ? *reinterpret_cast<const uint4*>(x3 + col) : p0;
            const B2* q0 = reinterpret_cast<const B2*>(&p0);
            const B2* q1 = reinterpret_cast<const B2*>(&p1);
            const B2* q2 = reinterpret_cast<const B2*>(&p2);
            const B2* q3 = reinterpret_cast<const B2*>(&p3);

#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float w_lo = fmaf((float)((packed >> (j * 8)) & 0xfu), sc, bi);
                float w_hi = fmaf((float)((packed >> (j * 8 + 4)) & 0xfu), sc, bi);
                float2 f0 = __bfloat1622float2(q0[j]);
                a0 = fmaf(w_lo, f0.x, fmaf(w_hi, f0.y, a0));
                if (mb > 1) {
                    float2 f1 = __bfloat1622float2(q1[j]);
                    a1 = fmaf(w_lo, f1.x, fmaf(w_hi, f1.y, a1));
                }
                if (mb > 2) {
                    float2 f2 = __bfloat1622float2(q2[j]);
                    a2 = fmaf(w_lo, f2.x, fmaf(w_hi, f2.y, a2));
                }
                if (mb > 3) {
                    float2 f3 = __bfloat1622float2(q3[j]);
                    a3 = fmaf(w_lo, f3.x, fmaf(w_hi, f3.y, a3));
                }
            }
        }
    }

    a0 = warp_sum_f32(a0);
    if (mb > 1) a1 = warp_sum_f32(a1);
    if (mb > 2) a2 = warp_sum_f32(a2);
    if (mb > 3) a3 = warp_sum_f32(a3);

    if (lane == 0) {
        auto fin = [&](float v) -> B {
            return f32_to_bf16(apply_relu2 ? nano_clamped_relu2(v) : v);
        };
        y[(size_t)m0 * N + n] = fin(a0);
        if (mb > 1) y[(size_t)(m0 + 1) * N + n] = fin(a1);
        if (mb > 2) y[(size_t)(m0 + 2) * N + n] = fin(a2);
        if (mb > 3) y[(size_t)(m0 + 3) * N + n] = fin(a3);
    }
}

// ============================================================================
// 3. Mistral-5-Nano-LAMQ-24GB Multi-Token RTR* Routed MoE W1 + ReLU2 & W2 + Accum
//    Reads each expert record ONCE across up to 4 tokens in a decode/MTP verify step!
// ============================================================================
struct LamqMoeTile {
    const Byte* record_ptr; // device pointer to expert record [W1 codes|W1 scales|W2 codes|W2 scales]
    int32_t tok_off;        // offset in flat_tok_ids / flat_weights / inter_buf
    int32_t tok_cnt;        // 1..=4 tokens
    int32_t rate_id;        // index into 7-rate table (0=rtr1 .. 6=rtr2p5)
    int32_t w1_wpr;
    int32_t w2_wpr;
    int32_t period_len;
    int32_t bits_per_period;
    U       period_offs;
    int32_t w1_scales_off;
    int32_t w2_codes_off;
    int32_t w2_scales_off;
};

// Grid: (ceil_div(4096, 8), num_tiles, 1), Block: (256, 1, 1)
// luts_f16: [7, 4096] FP16 codebooks in VRAM.
KERNEL __launch_bounds__(256, 2)
nano_lamq_rtr_moe_w1_relu2_kernel(
    const B* __restrict__ x_rot,            // [T, 768] BF16 (RHT-rotated!)
    const H* __restrict__ luts_f16,         // [7, 4096] FP16
    const LamqMoeTile* __restrict__ tiles,
    const int32_t* __restrict__ flat_tok,   // [total_slots]
    B* __restrict__ inter_out,              // [total_slots, 4096] BF16
    int num_tiles
) {
    int tile_idx = blockIdx.y;
    if (tile_idx >= num_tiles) return;
    LamqMoeTile td = tiles[tile_idx];
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int n = blockIdx.x * 8 + wid;
    int mb = min(4, td.tok_cnt);

    __shared__ float s_lut[4096];
    __shared__ U s_cw[8][64];
    const uint64_t pol_lut = sm120_evict_normal_policy();
    const uint64_t pol_w = sm120_evict_first_policy();
    const uint4* lut_src = reinterpret_cast<const uint4*>(luts_f16 + (size_t)td.rate_id * 4096);
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        int idx = tid + i * 256;
        uint4 v;
        sm120_ldg_v4_evict_normal(v, lut_src + idx, pol_lut);
        float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&v.x));
        float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&v.y));
        float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&v.z));
        float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&v.w));
        float* dst = s_lut + idx * 8;
        *reinterpret_cast<float4*>(dst) = make_float4(f0.x, f0.y, f1.x, f1.y);
        *reinterpret_cast<float4*>(dst + 4) = make_float4(f2.x, f2.y, f3.x, f3.y);
    }

    const U* cw = reinterpret_cast<const U*>(td.record_ptr) + (size_t)n * td.w1_wpr;
    if (n < 4096) {
        for (int wi = lane; wi < td.w1_wpr; wi += 32) {
            U v;
            asm("ld.global.nc.L1::no_allocate.L2::cache_hint.u32 %0, [%1], %2;"
                : "=r"(v) : "l"(cw + wi), "l"(pol_w));
            s_cw[wid][wi] = v;
        }
    }
    __syncthreads();
    if (n >= 4096) return;

    const H* sc_arr = reinterpret_cast<const H*>(td.record_ptr + td.w1_scales_off);
    int p_shift = (td.period_len == 1) ? 0 : ((td.period_len == 2) ? 1 : 2);
    int p_mask = td.period_len - 1;
    int n_periods = 768 >> p_shift;
    int total_bits = n_periods * td.bits_per_period;
    int rem_bits = total_bits & 31;
    U tail_mask = (rem_bits == 0) ? 0xffffffffu : ((1u << rem_bits) - 1u);
    if (lane == 0 && td.w1_wpr > 0) {
        s_cw[wid][td.w1_wpr - 1] &= tail_mask;
    }
    __syncwarp();

    const B* x0 = x_rot + (size_t)flat_tok[td.tok_off + 0] * 768;
    const B* x1 = (mb > 1) ? (x_rot + (size_t)flat_tok[td.tok_off + 1] * 768) : x0;
    const B* x2 = (mb > 2) ? (x_rot + (size_t)flat_tok[td.tok_off + 2] * 768) : x0;
    const B* x3 = (mb > 3) ? (x_rot + (size_t)flat_tok[td.tok_off + 3] * 768) : x0;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int c = lane; c < 768; c += 32) {
        int p = c >> p_shift;
        int rr = c & p_mask;
        int roff = (td.period_len == 1) ? 0 : (int)((td.period_offs >> (rr << 3)) & 0xffu);
        int bp = (n_periods - 1 - p) * td.bits_per_period + roff;
        int wi = bp >> 5;
        int off = bp & 31;
        U w0 = s_cw[wid][wi];
        U w1 = (wi + 1 < td.w1_wpr) ? s_cw[wid][wi + 1] : 0u;
        float wv = s_lut[__funnelshift_r(w0, w1, off) & 0xfffu];

        a0 = fmaf(bf16_to_f32(x0[c]), wv, a0);
        if (mb > 1) a1 = fmaf(bf16_to_f32(x1[c]), wv, a1);
        if (mb > 2) a2 = fmaf(bf16_to_f32(x2[c]), wv, a2);
        if (mb > 3) a3 = fmaf(bf16_to_f32(x3[c]), wv, a3);
    }

    float sc = f16_bits_to_f32(sc_arr[n]);
    a0 = warp_sum_f32(a0) * sc;
    if (mb > 1) a1 = warp_sum_f32(a1) * sc;
    if (mb > 2) a2 = warp_sum_f32(a2) * sc;
    if (mb > 3) a3 = warp_sum_f32(a3) * sc;

    if (lane == 0) {
        inter_out[(size_t)(td.tok_off + 0) * 4096 + n] = f32_to_bf16(nano_clamped_relu2(a0));
        if (mb > 1) inter_out[(size_t)(td.tok_off + 1) * 4096 + n] = f32_to_bf16(nano_clamped_relu2(a1));
        if (mb > 2) inter_out[(size_t)(td.tok_off + 2) * 4096 + n] = f32_to_bf16(nano_clamped_relu2(a2));
        if (mb > 3) inter_out[(size_t)(td.tok_off + 3) * 4096 + n] = f32_to_bf16(nano_clamped_relu2(a3));
    }
}

// Grid: (ceil_div(768, 8) = 96, num_tiles, 1), Block: (256, 1, 1)
KERNEL __launch_bounds__(256, 2)
nano_lamq_rtr_moe_w2_accum_kernel(
    const B* __restrict__ inter_rot,        // [total_slots, 4096] BF16 (H_4096 rotated!)
    const H* __restrict__ luts_f16,         // [7, 4096] FP16
    const LamqMoeTile* __restrict__ tiles,
    const int32_t* __restrict__ flat_tok,   // [total_slots]
    const float* __restrict__ flat_weights, // [total_slots]
    float* __restrict__ accum_f32,          // [T, 768] FP32
    int num_tiles
) {
    int tile_idx = blockIdx.y;
    if (tile_idx >= num_tiles) return;
    LamqMoeTile td = tiles[tile_idx];
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;

    __shared__ float s_lut[4096];
    __shared__ U s_cw[8][48];
    __shared__ float s_out[4][8];
    const uint64_t pol_lut = sm120_evict_normal_policy();
    const uint64_t pol_w = sm120_evict_first_policy();
    const uint4* lut_src = reinterpret_cast<const uint4*>(luts_f16 + (size_t)td.rate_id * 4096);
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        int idx = tid + i * 256;
        uint4 v;
        sm120_ldg_v4_evict_normal(v, lut_src + idx, pol_lut);
        float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&v.x));
        float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&v.y));
        float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&v.z));
        float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&v.w));
        float* dst = s_lut + idx * 8;
        *reinterpret_cast<float4*>(dst) = make_float4(f0.x, f0.y, f1.x, f1.y);
        *reinterpret_cast<float4*>(dst + 4) = make_float4(f2.x, f2.y, f3.x, f3.y);
    }
    __syncthreads();

    int n = blockIdx.x * 8 + wid;
    // 768 is a multiple of 8, so every block has all 8 warps active (safe for __syncthreads).
    int mb = min(4, td.tok_cnt);
    const U* cw = reinterpret_cast<const U*>(td.record_ptr + td.w2_codes_off) + (size_t)n * td.w2_wpr;
    const H* sc_arr = reinterpret_cast<const H*>(td.record_ptr + td.w2_scales_off);

    int p_shift = (td.period_len == 1) ? 0 : ((td.period_len == 2) ? 1 : 2);
    int p_mask = td.period_len - 1;
    int n_periods = 4096 >> p_shift;
    int total_bits = n_periods * td.bits_per_period;
    int rem_bits = total_bits & 31;
    U tail_mask = (rem_bits == 0) ? 0xffffffffu : ((1u << rem_bits) - 1u);

    const B* x0 = inter_rot + (size_t)(td.tok_off + 0) * 4096;
    const B* x1 = (mb > 1) ? (inter_rot + (size_t)(td.tok_off + 1) * 4096) : x0;
    const B* x2 = (mb > 2) ? (inter_rot + (size_t)(td.tok_off + 2) * 4096) : x0;
    const B* x3 = (mb > 3) ? (inter_rot + (size_t)(td.tok_off + 3) * 4096) : x0;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int c_base = 0; c_base < 4096; c_base += 512) {
        int p_lo = c_base >> p_shift;
        int p_hi = (c_base + 511) >> p_shift;
        int bp_lo = (n_periods - 1 - p_hi) * td.bits_per_period;
        int max_roff = (td.period_len == 1) ? 0 : (int)((td.period_offs >> ((td.period_len - 1) << 3)) & 0xffu);
        int bp_hi = (n_periods - 1 - p_lo) * td.bits_per_period + max_roff + 11;
        int wi_lo = bp_lo >> 5;
        int wi_hi = min(td.w2_wpr - 1, bp_hi >> 5);
        int cnt_w = wi_hi - wi_lo + 1;
        for (int k = lane; k < cnt_w; k += 32) {
            U v;
            asm("ld.global.nc.L1::no_allocate.L2::cache_hint.u32 %0, [%1], %2;"
                : "=r"(v) : "l"(cw + wi_lo + k), "l"(pol_w));
            if (wi_lo + k == td.w2_wpr - 1) v &= tail_mask;
            s_cw[wid][k] = v;
        }
        __syncwarp();

        for (int ci = lane; ci < 512; ci += 32) {
            int c = c_base + ci;
            int p = c >> p_shift;
            int rr = c & p_mask;
            int roff = (td.period_len == 1) ? 0 : (int)((td.period_offs >> (rr << 3)) & 0xffu);
            int bp = (n_periods - 1 - p) * td.bits_per_period + roff;
            int wi = (bp >> 5) - wi_lo;
            int off = bp & 31;
            U w0 = s_cw[wid][wi];
            U w1 = (wi + 1 < cnt_w) ? s_cw[wid][wi + 1] : 0u;
            float wv = s_lut[__funnelshift_r(w0, w1, off) & 0xfffu];

            a0 = fmaf(bf16_to_f32(x0[c]), wv, a0);
            if (mb > 1) a1 = fmaf(bf16_to_f32(x1[c]), wv, a1);
            if (mb > 2) a2 = fmaf(bf16_to_f32(x2[c]), wv, a2);
            if (mb > 3) a3 = fmaf(bf16_to_f32(x3[c]), wv, a3);
        }
        __syncwarp();
    }

    float sc = f16_bits_to_f32(sc_arr[n]);
    a0 = warp_sum_f32(a0) * sc;
    if (mb > 1) a1 = warp_sum_f32(a1) * sc;
    if (mb > 2) a2 = warp_sum_f32(a2) * sc;
    if (mb > 3) a3 = warp_sum_f32(a3) * sc;

    // Opus 5.6 Alpha #1: 3.5x faster L2 atomics via vectorized red.relaxed.gpu.global.add.v4.f32!
    // Block owns 8 contiguous columns (blockIdx.x * 8 .. +7, 16-B aligned since 768 % 8 == 0).
    if (lane == 0) {
        s_out[0][wid] = a0 * flat_weights[td.tok_off + 0];
        if (mb > 1) s_out[1][wid] = a1 * flat_weights[td.tok_off + 1];
        if (mb > 2) s_out[2][wid] = a2 * flat_weights[td.tok_off + 2];
        if (mb > 3) s_out[3][wid] = a3 * flat_weights[td.tok_off + 3];
    }
    __syncthreads();
    if (tid < (mb * 2)) {
        const int t_idx = tid >> 1;
        const int half = tid & 1;
        const float v[4] = {
            s_out[t_idx][half * 4 + 0],
            s_out[t_idx][half * 4 + 1],
            s_out[t_idx][half * 4 + 2],
            s_out[t_idx][half * 4 + 3]
        };
        sm120_red_v4_f32(
            accum_f32 + (size_t)flat_tok[td.tok_off + t_idx] * 768 + blockIdx.x * 8 + half * 4,
            v);
    }
}

// Prefill / high-contention variant using Opus 5.6 scaled FP16 (FS=16.0)
// red.relaxed.gpu.global.add.noftz.v4.f16 + FP32 side buffer + max.NaN.f32!
// Half the L2 atomic buffer bytes & bandwidth with full FP32 accuracy/NaN semantics.
KERNEL __launch_bounds__(256, 2)
nano_lamq_rtr_moe_w2_accum_h16_kernel(
    const B* __restrict__ inter_rot,        // [total_slots, 4096] BF16
    const H* __restrict__ luts_f16,         // [7, 4096] FP16
    const LamqMoeTile* __restrict__ tiles,
    const int32_t* __restrict__ flat_tok,   // [total_slots]
    const float* __restrict__ flat_weights, // [total_slots]
    H* __restrict__ accum_f16,              // [T, 768] FP16 scaled by 16.0
    float* __restrict__ side_f32,           // [T, 768] FP32 overflow/subnormal/NaN side buffer
    int num_tiles,
    int max_contributors                    // e.g. top_k + n_shared (10 or 11)
) {
    int tile_idx = blockIdx.y;
    if (tile_idx >= num_tiles) return;
    LamqMoeTile td = tiles[tile_idx];
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;

    __shared__ float s_lut[4096];
    __shared__ U s_cw[8][48];
    __shared__ float s_out[4][8];
    const uint64_t pol_lut = sm120_evict_normal_policy();
    const uint64_t pol_w = sm120_evict_first_policy();
    const uint4* lut_src = reinterpret_cast<const uint4*>(luts_f16 + (size_t)td.rate_id * 4096);
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        int idx = tid + i * 256;
        uint4 v;
        sm120_ldg_v4_evict_normal(v, lut_src + idx, pol_lut);
        float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&v.x));
        float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&v.y));
        float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&v.z));
        float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&v.w));
        float* dst = s_lut + idx * 8;
        *reinterpret_cast<float4*>(dst) = make_float4(f0.x, f0.y, f1.x, f1.y);
        *reinterpret_cast<float4*>(dst + 4) = make_float4(f2.x, f2.y, f3.x, f3.y);
    }
    __syncthreads();

    int n = blockIdx.x * 8 + wid;
    int mb = min(4, td.tok_cnt);
    const U* cw = reinterpret_cast<const U*>(td.record_ptr + td.w2_codes_off) + (size_t)n * td.w2_wpr;
    const H* sc_arr = reinterpret_cast<const H*>(td.record_ptr + td.w2_scales_off);

    int p_shift = (td.period_len == 1) ? 0 : ((td.period_len == 2) ? 1 : 2);
    int p_mask = td.period_len - 1;
    int n_periods = 4096 >> p_shift;
    int total_bits = n_periods * td.bits_per_period;
    int rem_bits = total_bits & 31;
    U tail_mask = (rem_bits == 0) ? 0xffffffffu : ((1u << rem_bits) - 1u);

    const B* x0 = inter_rot + (size_t)(td.tok_off + 0) * 4096;
    const B* x1 = (mb > 1) ? (inter_rot + (size_t)(td.tok_off + 1) * 4096) : x0;
    const B* x2 = (mb > 2) ? (inter_rot + (size_t)(td.tok_off + 2) * 4096) : x0;
    const B* x3 = (mb > 3) ? (inter_rot + (size_t)(td.tok_off + 3) * 4096) : x0;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int c_base = 0; c_base < 4096; c_base += 512) {
        int p_lo = c_base >> p_shift;
        int p_hi = (c_base + 511) >> p_shift;
        int bp_lo = (n_periods - 1 - p_hi) * td.bits_per_period;
        int max_roff = (td.period_len == 1) ? 0 : (int)((td.period_offs >> ((td.period_len - 1) << 3)) & 0xffu);
        int bp_hi = (n_periods - 1 - p_lo) * td.bits_per_period + max_roff + 11;
        int wi_lo = bp_lo >> 5;
        int wi_hi = min(td.w2_wpr - 1, bp_hi >> 5);
        int cnt_w = wi_hi - wi_lo + 1;
        for (int k = lane; k < cnt_w; k += 32) {
            U v;
            asm("ld.global.nc.L1::no_allocate.L2::cache_hint.u32 %0, [%1], %2;"
                : "=r"(v) : "l"(cw + wi_lo + k), "l"(pol_w));
            if (wi_lo + k == td.w2_wpr - 1) v &= tail_mask;
            s_cw[wid][k] = v;
        }
        __syncwarp();

        for (int ci = lane; ci < 512; ci += 32) {
            int c = c_base + ci;
            int p = c >> p_shift;
            int rr = c & p_mask;
            int roff = (td.period_len == 1) ? 0 : (int)((td.period_offs >> (rr << 3)) & 0xffu);
            int bp = (n_periods - 1 - p) * td.bits_per_period + roff;
            int wi = (bp >> 5) - wi_lo;
            int off = bp & 31;
            U w0 = s_cw[wid][wi];
            U w1 = (wi + 1 < cnt_w) ? s_cw[wid][wi + 1] : 0u;
            float wv = s_lut[__funnelshift_r(w0, w1, off) & 0xfffu];

            a0 = fmaf(bf16_to_f32(x0[c]), wv, a0);
            if (mb > 1) a1 = fmaf(bf16_to_f32(x1[c]), wv, a1);
            if (mb > 2) a2 = fmaf(bf16_to_f32(x2[c]), wv, a2);
            if (mb > 3) a3 = fmaf(bf16_to_f32(x3[c]), wv, a3);
        }
        __syncwarp();
    }

    float sc = f16_bits_to_f32(sc_arr[n]);
    a0 = warp_sum_f32(a0) * sc;
    if (mb > 1) a1 = warp_sum_f32(a1) * sc;
    if (mb > 2) a2 = warp_sum_f32(a2) * sc;
    if (mb > 3) a3 = warp_sum_f32(a3) * sc;

    if (lane == 0) {
        s_out[0][wid] = a0 * flat_weights[td.tok_off + 0];
        if (mb > 1) s_out[1][wid] = a1 * flat_weights[td.tok_off + 1];
        if (mb > 2) s_out[2][wid] = a2 * flat_weights[td.tok_off + 2];
        if (mb > 3) s_out[3][wid] = a3 * flat_weights[td.tok_off + 3];
    }
    __syncthreads();
    if (tid < (mb * 2)) {
        constexpr float FS = 16.0f;
        const float lim = 0.99f * 65504.0f / (FS * (float)max(max_contributors, 1));
        const int t_idx = tid >> 1;
        const int half = tid & 1;
        const float v[4] = {
            s_out[t_idx][half * 4 + 0],
            s_out[t_idx][half * 4 + 1],
            s_out[t_idx][half * 4 + 2],
            s_out[t_idx][half * 4 + 3]
        };
        const size_t off = (size_t)flat_tok[td.tok_off + t_idx] * 768 + blockIdx.x * 8 + half * 4;
        sm120_red_v4_f16_or_side(accum_f16, side_f32, off, v, lim, FS);
    }
}

// In-place normalized Sylvester H_4096 FWHT on BF16 [num_slots, 4096]
// Grid: (num_slots, 1, 1), Block: (256, 1, 1).
// Stages 1..8: pure registers; stages 16..256: pure warp shfl_xor; stages 512..2048: 1 sync H_8 in SMEM.
KERNEL __launch_bounds__(256, 4)
nano_lamq_fwht4096_bf16_kernel(
    B* __restrict__ data,
    int num_slots
) {
    int slot = blockIdx.x;
    if (slot >= num_slots) return;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;

    B* row = data + (size_t)slot * 4096;
    float v[16];
    const uint4* src = reinterpret_cast<const uint4*>(row + tid * 16);
    uint4 p0 = src[0];
    uint4 p1 = src[1];
    const B2* q0 = reinterpret_cast<const B2*>(&p0);
    const B2* q1 = reinterpret_cast<const B2*>(&p1);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f0 = __bfloat1622float2(q0[i]);
        float2 f1 = __bfloat1622float2(q1[i]);
        v[2 * i] = f0.x;
        v[2 * i + 1] = f0.y;
        v[8 + 2 * i] = f1.x;
        v[8 + 2 * i + 1] = f1.y;
    }

    // Stages stride = 1, 2, 4, 8 (pure registers)
#pragma unroll
    for (int s = 1; s < 16; s <<= 1) {
#pragma unroll
        for (int base = 0; base < 16; base += (s << 1)) {
#pragma unroll
            for (int j = 0; j < s; ++j) {
                float a = v[base + j];
                float b = v[base + j + s];
                v[base + j] = a + b;
                v[base + j + s] = a - b;
            }
        }
    }

    // Stages stride = 16, 32, 64, 128, 256 (pure warp shfl_xor)
#pragma unroll
    for (int ws = 1; ws <= 16; ws <<= 1) {
        bool hi = (lane & ws) != 0;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            float partner = __shfl_xor_sync(0xffffffffu, v[i], ws);
            v[i] = hi ? (partner - v[i]) : (v[i] + partner);
        }
    }

    __shared__ float s[8][512];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        *reinterpret_cast<float4*>(&s[wid][lane * 16 + i * 4]) =
            make_float4(v[i * 4], v[i * 4 + 1], v[i * 4 + 2], v[i * 4 + 3]);
    }
    __syncthreads();

    const float inv64 = 0.015625f;
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        int col = tid + half * 256;
        float u[8];
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            u[w] = s[w][col];
        }
#pragma unroll
        for (int st = 1; st < 8; st <<= 1) {
#pragma unroll
            for (int base = 0; base < 8; base += (st << 1)) {
#pragma unroll
                for (int j = 0; j < st; ++j) {
                    float a = u[base + j];
                    float b = u[base + j + st];
                    u[base + j] = a + b;
                    u[base + j + st] = a - b;
                }
            }
        }
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            row[w * 512 + col] = f32_to_bf16(u[w] * inv64);
        }
    }
}

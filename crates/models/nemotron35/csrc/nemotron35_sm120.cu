// Blackwell sm_120a kernels for NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4
// + Recursive MTP + LiLiCorr DFlash.
//
// Compiled with: nvcc -O3 -arch=sm_120a -cubin (strictly NO --use_fast_math).
// Hard invariant: 0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
// on EVERY kernel!

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

using B = __nv_bfloat16;
using B2 = __nv_bfloat162;
using U = uint32_t;
using H = uint16_t;
using Byte = uint8_t;

#define DEV __device__ __forceinline__
#define KERNEL extern "C" __global__ void

DEV float bf16_to_f32(B v) { return __bfloat162float(v); }
DEV B f32_to_bf16(float v) { return __float2bfloat16(v); }

DEV float warp_sum_f32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

// Blackwell native FP8 E4M3FN pair -> BF16x2 -> float2.
DEV float2 fp8x2_to_f32x2(H packed_fp8) {
    U bf2_bits;
    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(bf2_bits) : "h"(packed_fp8));
    B2 b2 = *reinterpret_cast<const B2*>(&bf2_bits);
    return __bfloat1622float2(b2);
}

// Blackwell native float2 -> FP8 E4M3FN pair (saturating finite).
DEV H f32x2_to_fp8x2(float lo, float hi) {
    H bits;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(bits) : "f"(hi), "f"(lo));
    return bits;
}

// Blackwell native NVFP4: widen single E4M3 scale byte -> duplicated BF16x2.
DEV U widen_e4m3_scale(Byte s) {
    U b;
    H h = (H)s * (H)257u;
    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(b) : "h"(h));
    return b;
}

// Blackwell native NVFP4: widen low byte (2 E2M1 nibbles) * BF16x2 scale -> BF16x2.
DEV float2 widen_e2m1x2_scaled(U packed_byte, U sc_bf16x2) {
    U b;
    asm("{ .reg .b8 x; .reg .b32 v; mov.b32 {x,_,_,_}, %1; "
        "cvt.rn.bf16x2.e2m1x2 v, x; mul.rn.bf16x2 %0, v, %2; }"
        : "=r"(b)
        : "r"(packed_byte), "r"(sc_bf16x2));
    B2 b2 = *reinterpret_cast<const B2*>(&b);
    return __bfloat1622float2(b2);
}

// Exact SplitMix64 counter-based Gumbel(0, 1) matching crates/runtime/src/gumbel.rs.
DEV uint64_t splitmix64_dev(uint64_t z) {
    z += 0x9e3779b97f4a7c15ULL;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

DEV float gumbel_noise_dev(uint64_t seed, uint64_t pos, uint32_t tok) {
    uint64_t h = splitmix64_dev(seed ^ splitmix64_dev(pos * 0x9e3779b97f4a7c15ULL ^ (uint64_t)tok));
    double u = ((double)(h >> 11) + 0.5) * (1.0 / (double)(1ULL << 53));
    return (float)(-log(-log(u)));
}

// ============================================================================
// 1. FP8 E4M3FN W8A16 GEMV / GEMM & Fused QKV & Streaming LM Head
// ============================================================================

// Dot 16 FP8 weights (uint4) with 16 BF16 activations (2 x uint4).
DEV float dot16_fp8_bf16(uint4 w16, const B* x_ptr) {
    const uint4* xv = reinterpret_cast<const uint4*>(x_ptr);
    uint4 xa = xv[0];
    uint4 xb = xv[1];
    const B2* x2a = reinterpret_cast<const B2*>(&xa);
    const B2* x2b = reinterpret_cast<const B2*>(&xb);

    float acc = 0.0f;
    U words[4] = {w16.x, w16.y, w16.z, w16.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        U w = words[i];
        float2 wf0 = fp8x2_to_f32x2((H)(w & 0xffffu));
        float2 wf1 = fp8x2_to_f32x2((H)(w >> 16));
        float2 xf0 = __bfloat1622float2((i < 2) ? x2a[2 * i] : x2b[2 * (i - 2)]);
        float2 xf1 = __bfloat1622float2((i < 2) ? x2a[2 * i + 1] : x2b[2 * (i - 2) + 1]);
        acc = fmaf(wf0.x, xf0.x, acc);
        acc = fmaf(wf0.y, xf0.y, acc);
        acc = fmaf(wf1.x, xf1.x, acc);
        acc = fmaf(wf1.y, xf1.y, acc);
    }
    return acc;
}

template <bool StreamEvict>
DEV uint4 load_fp8_u4(const Byte* p) {
    if (StreamEvict) {
        uint4 v;
        asm("{ .reg .b64 pol; createpolicy.fractional.L2::evict_first.b64 pol, 1.0; "
            "ld.global.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], pol; }"
            : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
            : "l"(p));
        return v;
    } else {
        return *reinterpret_cast<const uint4*>(p);
    }
}

// Generic FP8 E4M3FN W8A16 linear: Y[M, N] = X[M, K] @ W[N, K]^T * scale.
// Processes up to 4 rows of M per CTA (scalar registers a0..a3 -> 0 spills!),
// 8 warps = 8 output rows per CTA, 512 weights per warp step.
// Grid: (ceil_div(N, 8), ceil_div(M, 4), 1), Block: (256, 1, 1)
KERNEL __launch_bounds__(256, 2)
nemotron35_fp8_linear_bf16_kernel(
    const B* __restrict__ x,      // [M, K] BF16
    const Byte* __restrict__ w,   // [N, K] FP8_E4M3FN
    B* __restrict__ y,            // [M, N] BF16
    int M,
    int N,
    int K,
    float w_scale
) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n = blockIdx.x * 8 + wid;
    int m0 = blockIdx.y * 4;
    if (n >= N || m0 >= M) return;
    int mb = min(4, M - m0);

    const Byte* w_row = w + (size_t)n * K;
    const B* x0 = x + (size_t)m0 * K;
    const B* x1 = (mb > 1) ? (x + (size_t)(m0 + 1) * K) : x0;
    const B* x2 = (mb > 2) ? (x + (size_t)(m0 + 2) * K) : x0;
    const B* x3 = (mb > 3) ? (x + (size_t)(m0 + 3) * K) : x0;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int k = lane * 16; k < K; k += 512) {
        uint4 w16 = load_fp8_u4<false>(w_row + k);
        a0 += dot16_fp8_bf16(w16, x0 + k);
        if (mb > 1) a1 += dot16_fp8_bf16(w16, x1 + k);
        if (mb > 2) a2 += dot16_fp8_bf16(w16, x2 + k);
        if (mb > 3) a3 += dot16_fp8_bf16(w16, x3 + k);
    }

    a0 = warp_sum_f32(a0);
    if (mb > 1) a1 = warp_sum_f32(a1);
    if (mb > 2) a2 = warp_sum_f32(a2);
    if (mb > 3) a3 = warp_sum_f32(a3);

    if (lane == 0) {
        y[(size_t)m0 * N + n] = f32_to_bf16(a0 * w_scale);
        if (mb > 1) y[(size_t)(m0 + 1) * N + n] = f32_to_bf16(a1 * w_scale);
        if (mb > 2) y[(size_t)(m0 + 2) * N + n] = f32_to_bf16(a2 * w_scale);
        if (mb > 3) y[(size_t)(m0 + 3) * N + n] = f32_to_bf16(a3 * w_scale);
    }
}

// Lossless Fused FP8 QKV projection [4608, 4096] with independent q/k/v weight_scale.
// Rows 0..q_dim use q_scale; q_dim..q_dim+kv_dim use k_scale; remainder uses v_scale.
// Grid: (ceil_div(N, 8), ceil_div(M, 4), 1), Block: (256, 1, 1)
KERNEL __launch_bounds__(256, 2)
nemotron35_fp8_qkv_bf16_kernel(
    const B* __restrict__ x,      // [M, K] BF16
    const Byte* __restrict__ w,   // [N, K] FP8_E4M3FN
    B* __restrict__ y,            // [M, N] BF16
    int M,
    int N,
    int K,
    int q_dim,
    int kv_dim,
    float q_scale,
    float k_scale,
    float v_scale
) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n = blockIdx.x * 8 + wid;
    int m0 = blockIdx.y * 4;
    if (n >= N || m0 >= M) return;
    int mb = min(4, M - m0);

    float w_scale = (n < q_dim) ? q_scale : ((n < q_dim + kv_dim) ? k_scale : v_scale);

    const Byte* w_row = w + (size_t)n * K;
    const B* x0 = x + (size_t)m0 * K;
    const B* x1 = (mb > 1) ? (x + (size_t)(m0 + 1) * K) : x0;
    const B* x2 = (mb > 2) ? (x + (size_t)(m0 + 2) * K) : x0;
    const B* x3 = (mb > 3) ? (x + (size_t)(m0 + 3) * K) : x0;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int k = lane * 16; k < K; k += 512) {
        uint4 w16 = load_fp8_u4<false>(w_row + k);
        a0 += dot16_fp8_bf16(w16, x0 + k);
        if (mb > 1) a1 += dot16_fp8_bf16(w16, x1 + k);
        if (mb > 2) a2 += dot16_fp8_bf16(w16, x2 + k);
        if (mb > 3) a3 += dot16_fp8_bf16(w16, x3 + k);
    }

    a0 = warp_sum_f32(a0);
    if (mb > 1) a1 = warp_sum_f32(a1);
    if (mb > 2) a2 = warp_sum_f32(a2);
    if (mb > 3) a3 = warp_sum_f32(a3);

    if (lane == 0) {
        y[(size_t)m0 * N + n] = f32_to_bf16(a0 * w_scale);
        if (mb > 1) y[(size_t)(m0 + 1) * N + n] = f32_to_bf16(a1 * w_scale);
        if (mb > 2) y[(size_t)(m0 + 2) * N + n] = f32_to_bf16(a2 * w_scale);
        if (mb > 3) y[(size_t)(m0 + 3) * N + n] = f32_to_bf16(a3 * w_scale);
    }
}

// Streaming L2::evict_first FP8 E4M3FN LM Head -> FP32 logits [M, V].
// Grid: (ceil_div(V, 8), ceil_div(M, 4), 1), Block: (256, 1, 1)
KERNEL __launch_bounds__(256, 2)
nemotron35_fp8_lm_head_f32_kernel(
    const B* __restrict__ x,      // [M, K] BF16
    const Byte* __restrict__ w,   // [V, K] FP8_E4M3FN
    float* __restrict__ logits,   // [M, V] FP32
    int M,
    int V,
    int K,
    float w_scale
) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n = blockIdx.x * 8 + wid;
    int m0 = blockIdx.y * 4;
    if (n >= V || m0 >= M) return;
    int mb = min(4, M - m0);

    const Byte* w_row = w + (size_t)n * K;
    const B* x0 = x + (size_t)m0 * K;
    const B* x1 = (mb > 1) ? (x + (size_t)(m0 + 1) * K) : x0;
    const B* x2 = (mb > 2) ? (x + (size_t)(m0 + 2) * K) : x0;
    const B* x3 = (mb > 3) ? (x + (size_t)(m0 + 3) * K) : x0;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int k = lane * 16; k < K; k += 512) {
        uint4 w16 = load_fp8_u4<true>(w_row + k);
        a0 += dot16_fp8_bf16(w16, x0 + k);
        if (mb > 1) a1 += dot16_fp8_bf16(w16, x1 + k);
        if (mb > 2) a2 += dot16_fp8_bf16(w16, x2 + k);
        if (mb > 3) a3 += dot16_fp8_bf16(w16, x3 + k);
    }

    a0 = warp_sum_f32(a0);
    if (mb > 1) a1 = warp_sum_f32(a1);
    if (mb > 2) a2 = warp_sum_f32(a2);
    if (mb > 3) a3 = warp_sum_f32(a3);

    if (lane == 0) {
        logits[(size_t)m0 * V + n] = a0 * w_scale;
        if (mb > 1) logits[(size_t)(m0 + 1) * V + n] = a1 * w_scale;
        if (mb > 2) logits[(size_t)(m0 + 2) * V + n] = a2 * w_scale;
        if (mb > 3) logits[(size_t)(m0 + 3) * V + n] = a3 * w_scale;
    }
}

// ============================================================================
// 2. NoPE FP8-KV Cache Store & Split-KV Decode/Verify & Prefill GQA (32/2, D=128)
// ============================================================================

// Store NoPE K & V from fused qkv [T, 4608] into FP8_E4M3FN KV caches [max_ctx, n_kv, 128].
// No QK-norm, no RoPE. Uses inv_k_scale = 1/k_scale, inv_v_scale = 1/v_scale.
// Grid: (n_kv, T, 1), Block: (32, 1, 1) (1 warp per KV head, 4 dims per lane)
KERNEL nemotron35_nope_fp8_kv_store_kernel(
    const B* __restrict__ qkv,      // [T, qkv_stride] = [Q(n_q*128) | K(n_kv*128) | V(n_kv*128)]
    Byte* __restrict__ k_cache,     // [max_ctx, n_kv, 128] FP8_E4M3FN
    Byte* __restrict__ v_cache,     // [max_ctx, n_kv, 128] FP8_E4M3FN
    int T,
    int start_pos,
    int n_q,
    int n_kv,
    int qkv_stride,
    float inv_k_scale,
    float inv_v_scale
) {
    int kh = blockIdx.x;
    int row = blockIdx.y;
    if (kh >= n_kv || row >= T) return;
    int lane = threadIdx.x;
    int d = lane * 4;

    const B* base = qkv + (size_t)row * qkv_stride;
    const B* kp = base + (n_q + kh) * 128 + d;
    const B* vp = base + (n_q + n_kv + kh) * 128 + d;

    float2 ka = __bfloat1622float2(*reinterpret_cast<const B2*>(kp));
    float2 kb = __bfloat1622float2(*reinterpret_cast<const B2*>(kp + 2));
    float2 va = __bfloat1622float2(*reinterpret_cast<const B2*>(vp));
    float2 vb = __bfloat1622float2(*reinterpret_cast<const B2*>(vp + 2));

    H k01 = f32x2_to_fp8x2(ka.x * inv_k_scale, ka.y * inv_k_scale);
    H k23 = f32x2_to_fp8x2(kb.x * inv_k_scale, kb.y * inv_k_scale);
    H v01 = f32x2_to_fp8x2(va.x * inv_v_scale, va.y * inv_v_scale);
    H v23 = f32x2_to_fp8x2(vb.x * inv_v_scale, vb.y * inv_v_scale);

    int pos = start_pos + row;
    size_t kv_off = ((size_t)pos * n_kv + kh) * 128 + d;
    *reinterpret_cast<H*>(k_cache + kv_off) = k01;
    *reinterpret_cast<H*>(k_cache + kv_off + 2) = k23;
    *reinterpret_cast<H*>(v_cache + kv_off) = v01;
    *reinterpret_cast<H*>(v_cache + kv_off + 2) = v23;
}

// Split-KV FP8-KV GQA Decode/Verify (T = 1..16, D = 128, full causal NoPE).
// Reads Q directly from fused qkv [T, qkv_stride] (offset 0..n_q*128).
// Absorbs k_scale into Q once up front; v_scale is absorbed in merge!
// Grid: (num_splits, n_kv, ceil_div(T, 4)), Block: (128, 1, 1)
KERNEL __launch_bounds__(128, 4)
nemotron35_fp8_gqa_split_kernel(
    const B* __restrict__ qkv,      // [T, qkv_stride]
    const Byte* __restrict__ k_cache, // [max_ctx, n_kv, 128] FP8
    const Byte* __restrict__ v_cache, // [max_ctx, n_kv, 128] FP8
    float* __restrict__ part_out,   // [T, n_q, num_splits, 128]
    float* __restrict__ part_m,     // [T, n_q, num_splits]
    float* __restrict__ part_l,     // [T, n_q, num_splits]
    int T,
    int start_pos,
    int n_q,
    int n_kv,
    int qkv_stride,
    int num_splits,
    float k_scale
) {
    int split_id = blockIdx.x;
    int kv_h = blockIdx.y;
    int col0 = blockIdx.z * 4;
    if (col0 >= T || kv_h >= n_kv || split_id >= num_splits) return;
    int n_cols = min(4, T - col0);
    int gqa = n_q / n_kv;

    int max_qpos = start_pos + col0 + n_cols - 1;
    int global_k_end = max_qpos + 1;
    // Column-stable power-of-2 split stride (>= 256) so T=1 and T=8 share identical split boundaries!
    int split_len = 256;
    while (split_len * num_splits < global_k_end) {
        split_len <<= 1;
    }
    int k_begin = split_id * split_len;
    int k_end = min(global_k_end, k_begin + split_len);

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    const float q_scale = 0.08838834764831845f * k_scale; // (1/sqrt(128)) * k_scale

    __shared__ Byte smem_k[16][128];
    __shared__ Byte smem_v[16][128];

    for (int h_rel = wid; h_rel < gqa; h_rel += 4) {
        int qh = kv_h * gqa + h_rel;

        float q0_0 = 0, q0_1 = 0, q0_2 = 0, q0_3 = 0;
        float q1_0 = 0, q1_1 = 0, q1_2 = 0, q1_3 = 0;
        float q2_0 = 0, q2_1 = 0, q2_2 = 0, q2_3 = 0;
        float q3_0 = 0, q3_1 = 0, q3_2 = 0, q3_3 = 0;

        {
            const B* qp = qkv + (size_t)(col0 + 0) * qkv_stride + qh * 128 + lane * 4;
            float2 a = __bfloat1622float2(*reinterpret_cast<const B2*>(qp));
            float2 b = __bfloat1622float2(*reinterpret_cast<const B2*>(qp + 2));
            q0_0 = a.x * q_scale; q0_1 = a.y * q_scale; q0_2 = b.x * q_scale; q0_3 = b.y * q_scale;
        }
        if (n_cols > 1) {
            const B* qp = qkv + (size_t)(col0 + 1) * qkv_stride + qh * 128 + lane * 4;
            float2 a = __bfloat1622float2(*reinterpret_cast<const B2*>(qp));
            float2 b = __bfloat1622float2(*reinterpret_cast<const B2*>(qp + 2));
            q1_0 = a.x * q_scale; q1_1 = a.y * q_scale; q1_2 = b.x * q_scale; q1_3 = b.y * q_scale;
        }
        if (n_cols > 2) {
            const B* qp = qkv + (size_t)(col0 + 2) * qkv_stride + qh * 128 + lane * 4;
            float2 a = __bfloat1622float2(*reinterpret_cast<const B2*>(qp));
            float2 b = __bfloat1622float2(*reinterpret_cast<const B2*>(qp + 2));
            q2_0 = a.x * q_scale; q2_1 = a.y * q_scale; q2_2 = b.x * q_scale; q2_3 = b.y * q_scale;
        }
        if (n_cols > 3) {
            const B* qp = qkv + (size_t)(col0 + 3) * qkv_stride + qh * 128 + lane * 4;
            float2 a = __bfloat1622float2(*reinterpret_cast<const B2*>(qp));
            float2 b = __bfloat1622float2(*reinterpret_cast<const B2*>(qp + 2));
            q3_0 = a.x * q_scale; q3_1 = a.y * q_scale; q3_2 = b.x * q_scale; q3_3 = b.y * q_scale;
        }

        float o0_0 = 0, o0_1 = 0, o0_2 = 0, o0_3 = 0;
        float o1_0 = 0, o1_1 = 0, o1_2 = 0, o1_3 = 0;
        float o2_0 = 0, o2_1 = 0, o2_2 = 0, o2_3 = 0;
        float o3_0 = 0, o3_1 = 0, o3_2 = 0, o3_3 = 0;
        float m0 = -INFINITY, m1 = -INFINITY, m2 = -INFINITY, m3 = -INFINITY;
        float l0 = 0.0f, l1 = 0.0f, l2 = 0.0f, l3 = 0.0f;

        for (int kb = k_begin; kb < k_end; kb += 16) {
            int tile_n = min(16, k_end - kb);
            // 16 keys * 128 bytes = 2048 bytes = 128 uint4 -> 1 uint4 per thread!
            int r_ld = threadIdx.x >> 3;         // 0..15
            int c16 = (threadIdx.x & 7) * 16;    // 0..112 step 16
            if (r_ld < tile_n) {
                int kpos = kb + r_ld;
                size_t off = ((size_t)kpos * n_kv + kv_h) * 128 + c16;
                *reinterpret_cast<uint4*>(&smem_k[r_ld][c16]) = *reinterpret_cast<const uint4*>(k_cache + off);
                *reinterpret_cast<uint4*>(&smem_v[r_ld][c16]) = *reinterpret_cast<const uint4*>(v_cache + off);
            }
            __syncthreads();

            for (int r = 0; r < tile_n; ++r) {
                int kpos = kb + r;
                U k4 = *reinterpret_cast<const U*>(&smem_k[r][lane * 4]);
                U v4 = *reinterpret_cast<const U*>(&smem_v[r][lane * 4]);
                float2 ka = fp8x2_to_f32x2((H)(k4 & 0xffffu));
                float2 kb2 = fp8x2_to_f32x2((H)(k4 >> 16));
                float2 va = fp8x2_to_f32x2((H)(v4 & 0xffffu));
                float2 vb = fp8x2_to_f32x2((H)(v4 >> 16));

                if (kpos <= start_pos + col0) {
                    float dot = warp_sum_f32(q0_0 * ka.x + q0_1 * ka.y + q0_2 * kb2.x + q0_3 * kb2.y);
                    float mn = fmaxf(m0, dot);
                    float eo = (m0 == -INFINITY) ? 0.0f : expf(m0 - mn);
                    float p = expf(dot - mn);
                    l0 = l0 * eo + p;
                    o0_0 = o0_0 * eo + p * va.x; o0_1 = o0_1 * eo + p * va.y;
                    o0_2 = o0_2 * eo + p * vb.x; o0_3 = o0_3 * eo + p * vb.y;
                    m0 = mn;
                }
                if (n_cols > 1 && kpos <= start_pos + col0 + 1) {
                    float dot = warp_sum_f32(q1_0 * ka.x + q1_1 * ka.y + q1_2 * kb2.x + q1_3 * kb2.y);
                    float mn = fmaxf(m1, dot);
                    float eo = (m1 == -INFINITY) ? 0.0f : expf(m1 - mn);
                    float p = expf(dot - mn);
                    l1 = l1 * eo + p;
                    o1_0 = o1_0 * eo + p * va.x; o1_1 = o1_1 * eo + p * va.y;
                    o1_2 = o1_2 * eo + p * vb.x; o1_3 = o1_3 * eo + p * vb.y;
                    m1 = mn;
                }
                if (n_cols > 2 && kpos <= start_pos + col0 + 2) {
                    float dot = warp_sum_f32(q2_0 * ka.x + q2_1 * ka.y + q2_2 * kb2.x + q2_3 * kb2.y);
                    float mn = fmaxf(m2, dot);
                    float eo = (m2 == -INFINITY) ? 0.0f : expf(m2 - mn);
                    float p = expf(dot - mn);
                    l2 = l2 * eo + p;
                    o2_0 = o2_0 * eo + p * va.x; o2_1 = o2_1 * eo + p * va.y;
                    o2_2 = o2_2 * eo + p * vb.x; o2_3 = o2_3 * eo + p * vb.y;
                    m2 = mn;
                }
                if (n_cols > 3 && kpos <= start_pos + col0 + 3) {
                    float dot = warp_sum_f32(q3_0 * ka.x + q3_1 * ka.y + q3_2 * kb2.x + q3_3 * kb2.y);
                    float mn = fmaxf(m3, dot);
                    float eo = (m3 == -INFINITY) ? 0.0f : expf(m3 - mn);
                    float p = expf(dot - mn);
                    l3 = l3 * eo + p;
                    o3_0 = o3_0 * eo + p * va.x; o3_1 = o3_1 * eo + p * va.y;
                    o3_2 = o3_2 * eo + p * vb.x; o3_3 = o3_3 * eo + p * vb.y;
                    m3 = mn;
                }
            }
            __syncthreads();
        }

        auto store_c = [&](int c, float x0, float x1, float x2, float x3, float mv, float lv) {
            size_t midx = ((size_t)(col0 + c) * n_q + qh) * num_splits + split_id;
            if (lane == 0) {
                part_m[midx] = mv;
                part_l[midx] = lv;
            }
            float* dst = part_out + midx * 128 + lane * 4;
            dst[0] = x0; dst[1] = x1; dst[2] = x2; dst[3] = x3;
        };
        store_c(0, o0_0, o0_1, o0_2, o0_3, m0, l0);
        if (n_cols > 1) store_c(1, o1_0, o1_1, o1_2, o1_3, m1, l1);
        if (n_cols > 2) store_c(2, o2_0, o2_1, o2_2, o2_3, m2, l2);
        if (n_cols > 3) store_c(3, o3_0, o3_1, o3_2, o3_3, m3, l3);
    }
}

// Merge splits + apply v_scale -> BF16 [T, n_q * 128].
// Grid: (n_q, T, 1), Block: (32, 1, 1)
KERNEL nemotron35_fp8_gqa_merge_kernel(
    const float* __restrict__ part_out, // [T, n_q, num_splits, 128]
    const float* __restrict__ part_m,   // [T, n_q, num_splits]
    const float* __restrict__ part_l,   // [T, n_q, num_splits]
    B* __restrict__ out,                // [T, n_q, 128]
    int T,
    int n_q,
    int num_splits,
    float v_scale
) {
    int qh = blockIdx.x;
    int col = blockIdx.y;
    if (col >= T || qh >= n_q) return;
    int lane = threadIdx.x;

    size_t base_meta = ((size_t)col * n_q + qh) * num_splits;
    float m_all = -INFINITY;
    for (int s = 0; s < num_splits; ++s) {
        m_all = fmaxf(m_all, part_m[base_meta + s]);
    }
    float l_all = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    if (m_all > -INFINITY) {
        for (int s = 0; s < num_splits; ++s) {
            float ms = part_m[base_meta + s];
            if (ms == -INFINITY) continue;
            float w = expf(ms - m_all);
            l_all += part_l[base_meta + s] * w;
            const float* po = part_out + (base_meta + s) * 128 + lane * 4;
            o0 = fmaf(po[0], w, o0);
            o1 = fmaf(po[1], w, o1);
            o2 = fmaf(po[2], w, o2);
            o3 = fmaf(po[3], w, o3);
        }
    }
    float factor = (l_all > 0.0f) ? (v_scale / l_all) : 0.0f;
    B* dst = out + ((size_t)col * n_q + qh) * 128 + lane * 4;
    *reinterpret_cast<B2*>(dst) = __floats2bfloat162_rn(o0 * factor, o1 * factor);
    *reinterpret_cast<B2*>(dst + 2) = __floats2bfloat162_rn(o2 * factor, o3 * factor);
}

// Tiled FP8-KV GQA Prefill (D = 128, full causal NoPE).
// Grid: (ceil_div(T, 4), n_kv, 1), Block: (128, 1, 1)
KERNEL __launch_bounds__(128, 4)
nemotron35_fp8_gqa_prefill_kernel(
    const B* __restrict__ qkv,        // [T, qkv_stride]
    const Byte* __restrict__ k_cache, // [max_ctx, n_kv, 128] FP8
    const Byte* __restrict__ v_cache, // [max_ctx, n_kv, 128] FP8
    B* __restrict__ out,              // [T, n_q, 128]
    int T,
    int start_pos,
    int n_q,
    int n_kv,
    int qkv_stride,
    float k_scale,
    float v_scale
) {
    int col0 = blockIdx.x * 4;
    int kv_h = blockIdx.y;
    if (col0 >= T || kv_h >= n_kv) return;
    int n_cols = min(4, T - col0);
    int gqa = n_q / n_kv;
    int k_end = start_pos + col0 + n_cols;

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    const float q_scale = 0.08838834764831845f * k_scale;

    __shared__ Byte smem_k[16][128];
    __shared__ Byte smem_v[16][128];

    for (int h_rel = wid; h_rel < gqa; h_rel += 4) {
        int qh = kv_h * gqa + h_rel;

        float q0_0 = 0, q0_1 = 0, q0_2 = 0, q0_3 = 0;
        float q1_0 = 0, q1_1 = 0, q1_2 = 0, q1_3 = 0;
        float q2_0 = 0, q2_1 = 0, q2_2 = 0, q2_3 = 0;
        float q3_0 = 0, q3_1 = 0, q3_2 = 0, q3_3 = 0;
        {
            const B* qp = qkv + (size_t)(col0 + 0) * qkv_stride + qh * 128 + lane * 4;
            float2 a = __bfloat1622float2(*reinterpret_cast<const B2*>(qp));
            float2 b = __bfloat1622float2(*reinterpret_cast<const B2*>(qp + 2));
            q0_0 = a.x * q_scale; q0_1 = a.y * q_scale; q0_2 = b.x * q_scale; q0_3 = b.y * q_scale;
        }
        if (n_cols > 1) {
            const B* qp = qkv + (size_t)(col0 + 1) * qkv_stride + qh * 128 + lane * 4;
            float2 a = __bfloat1622float2(*reinterpret_cast<const B2*>(qp));
            float2 b = __bfloat1622float2(*reinterpret_cast<const B2*>(qp + 2));
            q1_0 = a.x * q_scale; q1_1 = a.y * q_scale; q1_2 = b.x * q_scale; q1_3 = b.y * q_scale;
        }
        if (n_cols > 2) {
            const B* qp = qkv + (size_t)(col0 + 2) * qkv_stride + qh * 128 + lane * 4;
            float2 a = __bfloat1622float2(*reinterpret_cast<const B2*>(qp));
            float2 b = __bfloat1622float2(*reinterpret_cast<const B2*>(qp + 2));
            q2_0 = a.x * q_scale; q2_1 = a.y * q_scale; q2_2 = b.x * q_scale; q2_3 = b.y * q_scale;
        }
        if (n_cols > 3) {
            const B* qp = qkv + (size_t)(col0 + 3) * qkv_stride + qh * 128 + lane * 4;
            float2 a = __bfloat1622float2(*reinterpret_cast<const B2*>(qp));
            float2 b = __bfloat1622float2(*reinterpret_cast<const B2*>(qp + 2));
            q3_0 = a.x * q_scale; q3_1 = a.y * q_scale; q3_2 = b.x * q_scale; q3_3 = b.y * q_scale;
        }

        float o0_0 = 0, o0_1 = 0, o0_2 = 0, o0_3 = 0;
        float o1_0 = 0, o1_1 = 0, o1_2 = 0, o1_3 = 0;
        float o2_0 = 0, o2_1 = 0, o2_2 = 0, o2_3 = 0;
        float o3_0 = 0, o3_1 = 0, o3_2 = 0, o3_3 = 0;
        float m0 = -INFINITY, m1 = -INFINITY, m2 = -INFINITY, m3 = -INFINITY;
        float l0 = 0.0f, l1 = 0.0f, l2 = 0.0f, l3 = 0.0f;

        for (int kb = 0; kb < k_end; kb += 16) {
            int tile_n = min(16, k_end - kb);
            int r_ld = threadIdx.x >> 3;
            int c16 = (threadIdx.x & 7) * 16;
            if (r_ld < tile_n) {
                int kpos = kb + r_ld;
                size_t off = ((size_t)kpos * n_kv + kv_h) * 128 + c16;
                *reinterpret_cast<uint4*>(&smem_k[r_ld][c16]) = *reinterpret_cast<const uint4*>(k_cache + off);
                *reinterpret_cast<uint4*>(&smem_v[r_ld][c16]) = *reinterpret_cast<const uint4*>(v_cache + off);
            }
            __syncthreads();

            for (int r = 0; r < tile_n; ++r) {
                int kpos = kb + r;
                U k4 = *reinterpret_cast<const U*>(&smem_k[r][lane * 4]);
                U v4 = *reinterpret_cast<const U*>(&smem_v[r][lane * 4]);
                float2 ka = fp8x2_to_f32x2((H)(k4 & 0xffffu));
                float2 kb2 = fp8x2_to_f32x2((H)(k4 >> 16));
                float2 va = fp8x2_to_f32x2((H)(v4 & 0xffffu));
                float2 vb = fp8x2_to_f32x2((H)(v4 >> 16));

                if (kpos <= start_pos + col0) {
                    float dot = warp_sum_f32(q0_0 * ka.x + q0_1 * ka.y + q0_2 * kb2.x + q0_3 * kb2.y);
                    float mn = fmaxf(m0, dot);
                    float eo = (m0 == -INFINITY) ? 0.0f : expf(m0 - mn);
                    float p = expf(dot - mn);
                    l0 = l0 * eo + p;
                    o0_0 = o0_0 * eo + p * va.x; o0_1 = o0_1 * eo + p * va.y;
                    o0_2 = o0_2 * eo + p * vb.x; o0_3 = o0_3 * eo + p * vb.y;
                    m0 = mn;
                }
                if (n_cols > 1 && kpos <= start_pos + col0 + 1) {
                    float dot = warp_sum_f32(q1_0 * ka.x + q1_1 * ka.y + q1_2 * kb2.x + q1_3 * kb2.y);
                    float mn = fmaxf(m1, dot);
                    float eo = (m1 == -INFINITY) ? 0.0f : expf(m1 - mn);
                    float p = expf(dot - mn);
                    l1 = l1 * eo + p;
                    o1_0 = o1_0 * eo + p * va.x; o1_1 = o1_1 * eo + p * va.y;
                    o1_2 = o1_2 * eo + p * vb.x; o1_3 = o1_3 * eo + p * vb.y;
                    m1 = mn;
                }
                if (n_cols > 2 && kpos <= start_pos + col0 + 2) {
                    float dot = warp_sum_f32(q2_0 * ka.x + q2_1 * ka.y + q2_2 * kb2.x + q2_3 * kb2.y);
                    float mn = fmaxf(m2, dot);
                    float eo = (m2 == -INFINITY) ? 0.0f : expf(m2 - mn);
                    float p = expf(dot - mn);
                    l2 = l2 * eo + p;
                    o2_0 = o2_0 * eo + p * va.x; o2_1 = o2_1 * eo + p * va.y;
                    o2_2 = o2_2 * eo + p * vb.x; o2_3 = o2_3 * eo + p * vb.y;
                    m2 = mn;
                }
                if (n_cols > 3 && kpos <= start_pos + col0 + 3) {
                    float dot = warp_sum_f32(q3_0 * ka.x + q3_1 * ka.y + q3_2 * kb2.x + q3_3 * kb2.y);
                    float mn = fmaxf(m3, dot);
                    float eo = (m3 == -INFINITY) ? 0.0f : expf(m3 - mn);
                    float p = expf(dot - mn);
                    l3 = l3 * eo + p;
                    o3_0 = o3_0 * eo + p * va.x; o3_1 = o3_1 * eo + p * va.y;
                    o3_2 = o3_2 * eo + p * vb.x; o3_3 = o3_3 * eo + p * vb.y;
                    m3 = mn;
                }
            }
            __syncthreads();
        }

        auto write_c = [&](int c, float x0, float x1, float x2, float x3, float lv) {
            float factor = (lv > 0.0f) ? (v_scale / lv) : 0.0f;
            B* dst = out + ((size_t)(col0 + c) * n_q + qh) * 128 + lane * 4;
            *reinterpret_cast<B2*>(dst) = __floats2bfloat162_rn(x0 * factor, x1 * factor);
            *reinterpret_cast<B2*>(dst + 2) = __floats2bfloat162_rn(x2 * factor, x3 * factor);
        };
        write_c(0, o0_0, o0_1, o0_2, o0_3, l0);
        if (n_cols > 1) write_c(1, o1_0, o1_1, o1_2, o1_3, l1);
        if (n_cols > 2) write_c(2, o2_0, o2_1, o2_2, o2_3, l2);
        if (n_cols > 3) write_c(3, o3_0, o3_1, o3_2, o3_3, l3);
    }
}

// ============================================================================
// 3. LatentMoE FP32 Sigmoid + Bias Top-22 / --dynamic-topk Router
// ============================================================================
// 1 warp (32 threads) per token; shared memory holds 512 scores + 512 biased -> 0 spills!
// Grid: (T, 1, 1), Block: (32, 1, 1)
KERNEL nemotron35_router_topk_kernel(
    const float* __restrict__ logits,  // [T, 512] FP32
    const float* __restrict__ bias,    // [512] FP32 (e_score_correction_bias)
    int32_t* __restrict__ out_ids,     // [T, top_k] (-1 for dynamically pruned tail)
    float* __restrict__ out_weights,   // [T, top_k] (unbiased renorm * scale)
    int32_t* __restrict__ out_active_k,// [T] active expert count in [min_k, top_k]
    int T,
    int n_experts,                     // 512
    int top_k,                         // 22
    int min_k,                         // == top_k when dynamic-topk disabled
    float mass_threshold,              // 1.0 when disabled; e.g. 0.95 for dynamic-topk
    float routed_scaling_factor        // 5.0
) {
    int tok = blockIdx.x;
    if (tok >= T) return;
    int lane = threadIdx.x;

    __shared__ float s_sig[512];
    __shared__ float s_biased[512];
    __shared__ int32_t s_ids[32];
    __shared__ float s_w[32];

    const float* row = logits + (size_t)tok * n_experts;
    for (int e = lane; e < n_experts; e += 32) {
        float sig = 1.0f / (1.0f + expf(-row[e]));
        s_sig[e] = sig;
        s_biased[e] = sig + bias[e];
    }
    __syncwarp();

    for (int rank = 0; rank < top_k; ++rank) {
        float best_v = -INFINITY;
        int best_id = n_experts;
        for (int e = lane; e < n_experts; e += 32) {
            float v = s_biased[e];
            if (v > best_v || (v == best_v && e < best_id)) {
                best_v = v;
                best_id = e;
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
            int oi = __shfl_xor_sync(0xffffffffu, best_id, off);
            if (ov > best_v || (ov == best_v && oi < best_id)) {
                best_v = ov;
                best_id = oi;
            }
        }
        if (lane == 0) {
            s_ids[rank] = best_id;
            s_w[rank] = s_sig[best_id];
            s_biased[best_id] = -INFINITY;
        }
        __syncwarp();
    }

    if (lane == 0) {
        float total_mass = 0.0f;
        for (int r = 0; r < top_k; ++r) total_mass += s_w[r];

        int active = top_k;
        float kept_mass = total_mass;
        if (min_k < top_k && mass_threshold < 1.0f && total_mass > 0.0f) {
            float target = total_mass * mass_threshold;
            float cum = 0.0f;
            active = top_k;
            for (int r = 0; r < top_k; ++r) {
                cum += s_w[r];
                if (r + 1 >= min_k && cum >= target) {
                    active = r + 1;
                    break;
                }
            }
            kept_mass = cum;
        }
        float inv_mass = (kept_mass > 0.0f) ? (routed_scaling_factor / kept_mass) : 0.0f;
        out_active_k[tok] = active;
        int32_t* id_dst = out_ids + (size_t)tok * top_k;
        float* w_dst = out_weights + (size_t)tok * top_k;
        for (int r = 0; r < top_k; ++r) {
            if (r < active) {
                id_dst[r] = s_ids[r];
                w_dst[r] = s_w[r] * inv_mass;
            } else {
                id_dst[r] = -1;
                w_dst[r] = 0.0f;
            }
        }
    }
}

// ============================================================================
// 4. Batched NVFP4 LatentMoE (up_proj + relu2, down_proj + weighted accum)
// ============================================================================
// Exact 0-pad 3,096,576 B expert slab layout:
//   up_codes:    offset 0         [2688, 512]  (K=1024, 1,376,256 B)
//   up_scales:   offset 1,376,256 [2688, 64]   (row-major FP8, 172,032 B)
//   down_codes:  offset 1,548,288 [1024, 1344] (K=2688, 1,376,256 B)
//   down_scales: offset 2,924,544 [1024, 168]  (row-major FP8, 172,032 B)
//
// Each task executes one (token_idx, vram_slot_idx) invocation.
// up_relu2: K=1024 => 32 lanes x 16 bytes (uint4) = 512 bytes in ONE shot!
// Grid: (ceil_div(I_moe, 8), num_tasks, 1), Block: (256, 1, 1)
KERNEL __launch_bounds__(256, 2)
nemotron35_latent_moe_up_relu2_kernel(
    const B* __restrict__ x_latent,        // [T, 1024] BF16
    const Byte* __restrict__ vram_pool,    // [num_slots, 3096576]
    const int32_t* __restrict__ task_tok,  // [num_tasks]
    const int32_t* __restrict__ task_slot, // [num_tasks]
    const float* __restrict__ task_up_s2,  // [num_tasks]
    B* __restrict__ inter_out,             // [num_tasks, 2688] BF16
    int num_tasks,
    int I_moe,                             // 2688
    int latent_dim                         // 1024
) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n = blockIdx.x * 8 + wid;
    int task = blockIdx.y;
    if (n >= I_moe || task >= num_tasks) return;

    int tok = task_tok[task];
    int slot = task_slot[task];
    const size_t RECORD_BYTES = 3096576ULL;
    const size_t UP_SCALES_OFF = 1376256ULL;

    const Byte* slab = vram_pool + (size_t)slot * RECORD_BYTES;
    const Byte* w_row = slab + (size_t)n * (latent_dim / 2);
    const Byte* s_row = slab + UP_SCALES_OFF + (size_t)n * (latent_dim / 16);
    const B* xr = x_latent + (size_t)tok * latent_dim;

    float acc = 0.0f;
    for (int g = lane * 2; g < latent_dim / 16; g += 64) {
        // 2 groups of 16 weights = 16 bytes codes (uint4) + 2 bytes scales.
        uint4 c16 = *reinterpret_cast<const uint4*>(w_row + (size_t)g * 8);
        U sc0 = widen_e4m3_scale(s_row[g]);
        U sc1 = widen_e4m3_scale(s_row[g + 1]);

        const uint4* xv = reinterpret_cast<const uint4*>(xr + g * 16);
        uint4 x0a = xv[0], x0b = xv[1], x1a = xv[2], x1b = xv[3];
        const B2* b0a = reinterpret_cast<const B2*>(&x0a);
        const B2* b0b = reinterpret_cast<const B2*>(&x0b);
        const B2* b1a = reinterpret_cast<const B2*>(&x1a);
        const B2* b1b = reinterpret_cast<const B2*>(&x1b);

        // Group 0 (c16.x, c16.y) -> 8 bytes -> 16 weights
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 w0 = widen_e2m1x2_scaled(c16.x >> (8 * i), sc0);
            float2 x0 = __bfloat1622float2(b0a[i]);
            acc = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, acc));
            float2 w1 = widen_e2m1x2_scaled(c16.y >> (8 * i), sc0);
            float2 x1 = __bfloat1622float2(b0b[i]);
            acc = fmaf(w1.x, x1.x, fmaf(w1.y, x1.y, acc));
        }
        // Group 1 (c16.z, c16.w) -> 8 bytes -> 16 weights
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 w0 = widen_e2m1x2_scaled(c16.z >> (8 * i), sc1);
            float2 x0 = __bfloat1622float2(b1a[i]);
            acc = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, acc));
            float2 w1 = widen_e2m1x2_scaled(c16.w >> (8 * i), sc1);
            float2 x1 = __bfloat1622float2(b1b[i]);
            acc = fmaf(w1.x, x1.x, fmaf(w1.y, x1.y, acc));
        }
    }

    acc = warp_sum_f32(acc);
    if (lane == 0) {
        float v = acc * task_up_s2[task];
        float r = (v > 0.0f) ? (v * v) : 0.0f;
        inter_out[(size_t)task * I_moe + n] = f32_to_bf16(r);
    }
}

// Batched NVFP4 LatentMoE down_proj [1024, 2688] + weighted atomicAdd into accum_f32 [T, 1024].
// Grid: (ceil_div(latent_dim, 8), num_tasks, 1), Block: (256, 1, 1)
KERNEL __launch_bounds__(256, 2)
nemotron35_latent_moe_down_accum_kernel(
    const B* __restrict__ inter_in,        // [num_tasks, 2688] BF16
    const Byte* __restrict__ vram_pool,    // [num_slots, 3096576]
    const int32_t* __restrict__ task_tok,  // [num_tasks]
    const int32_t* __restrict__ task_slot, // [num_tasks]
    const float* __restrict__ task_scale,  // [num_tasks] = down_s2 * route_weight
    float* __restrict__ accum_f32,         // [T, 1024] FP32
    int num_tasks,
    int I_moe,                             // 2688
    int latent_dim                         // 1024
) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n = blockIdx.x * 8 + wid;
    int task = blockIdx.y;
    if (n >= latent_dim || task >= num_tasks) return;

    int tok = task_tok[task];
    int slot = task_slot[task];
    const size_t RECORD_BYTES = 3096576ULL;
    const size_t DOWN_CODES_OFF = 1548288ULL;
    const size_t DOWN_SCALES_OFF = 2924544ULL;

    const Byte* slab = vram_pool + (size_t)slot * RECORD_BYTES;
    const Byte* w_row = slab + DOWN_CODES_OFF + (size_t)n * (I_moe / 2);
    const Byte* s_row = slab + DOWN_SCALES_OFF + (size_t)n * (I_moe / 16);
    const B* xr = inter_in + (size_t)task * I_moe;

    int num_groups = I_moe / 16; // 168 (divisible by 2 -> 84 pairs!)
    float acc = 0.0f;
    for (int g = lane * 2; g < num_groups; g += 64) {
        uint4 c16 = *reinterpret_cast<const uint4*>(w_row + (size_t)g * 8);
        U sc0 = widen_e4m3_scale(s_row[g]);
        U sc1 = widen_e4m3_scale(s_row[g + 1]);

        const uint4* xv = reinterpret_cast<const uint4*>(xr + g * 16);
        uint4 x0a = xv[0], x0b = xv[1], x1a = xv[2], x1b = xv[3];
        const B2* b0a = reinterpret_cast<const B2*>(&x0a);
        const B2* b0b = reinterpret_cast<const B2*>(&x0b);
        const B2* b1a = reinterpret_cast<const B2*>(&x1a);
        const B2* b1b = reinterpret_cast<const B2*>(&x1b);

#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 w0 = widen_e2m1x2_scaled(c16.x >> (8 * i), sc0);
            float2 x0 = __bfloat1622float2(b0a[i]);
            acc = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, acc));
            float2 w1 = widen_e2m1x2_scaled(c16.y >> (8 * i), sc0);
            float2 x1 = __bfloat1622float2(b0b[i]);
            acc = fmaf(w1.x, x1.x, fmaf(w1.y, x1.y, acc));
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 w0 = widen_e2m1x2_scaled(c16.z >> (8 * i), sc1);
            float2 x0 = __bfloat1622float2(b1a[i]);
            acc = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, acc));
            float2 w1 = widen_e2m1x2_scaled(c16.w >> (8 * i), sc1);
            float2 x1 = __bfloat1622float2(b1b[i]);
            acc = fmaf(w1.x, x1.x, fmaf(w1.y, x1.y, acc));
        }
    }

    acc = warp_sum_f32(acc);
    if (lane == 0) {
        atomicAdd(accum_f32 + (size_t)tok * latent_dim + n, acc * task_scale[task]);
    }
}

// Vectorized shared-expert non-gated ReLU^2 in-place (BF16x2).
// Grid: (ceil_div(n/2, 256), 1, 1), Block: (256, 1, 1)
KERNEL nemotron35_shared_relu2_bf16_kernel(B* __restrict__ x, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int pairs = n >> 1;
    if (idx < pairs) {
        B2 v2 = reinterpret_cast<const B2*>(x)[idx];
        float2 f = __bfloat1622float2(v2);
        float rx = (f.x > 0.0f) ? (f.x * f.x) : 0.0f;
        float ry = (f.y > 0.0f) ? (f.y * f.y) : 0.0f;
        reinterpret_cast<B2*>(x)[idx] = __floats2bfloat162_rn(rx, ry);
    }
}

// Convert FP32 latent accumulator (+ optional CPU FP32 contribution) -> BF16 [T, latent_dim].
KERNEL nemotron35_f32_merge_to_bf16_kernel(
    const float* __restrict__ gpu_acc,
    const float* __restrict__ cpu_acc, // optional (nullptr if none)
    B* __restrict__ out_bf16,
    int n
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float v = gpu_acc[idx] + (cpu_acc ? cpu_acc[idx] : 0.0f);
        out_bf16[idx] = f32_to_bf16(v);
    }
}

// Fused residual add + optional DFlash tap capture + next pre-norm (plain w, NOT 1+w).
// x_resid += sub_out (+ optional sub_out2 for shared_expert); tap_out[row] = x_resid; out_norm = rms_norm(x_resid, w_next).
// Grid: (rows, 1, 1), Block: (256, 1, 1)
KERNEL nemotron35_resid_add_norm_bf16_kernel(
    B* __restrict__ x_resid,
    const B* __restrict__ sub_out,
    const B* __restrict__ sub_out2, // optional (nullptr if single residual add)
    const B* __restrict__ w_next,   // optional (nullptr if no next norm)
    B* __restrict__ out_norm,       // optional
    B* __restrict__ tap_out,        // optional [rows, tap_stride] at tap_col_off
    int rows,
    int dim,
    int tap_stride,
    int tap_col_off,
    float eps
) {
    int row = blockIdx.x;
    if (row >= rows) return;
    B* xr = x_resid + (size_t)row * dim;
    const B* sr = sub_out + (size_t)row * dim;
    const B* sr2 = sub_out2 ? (sub_out2 + (size_t)row * dim) : nullptr;
    B* trow = tap_out ? (tap_out + (size_t)row * tap_stride + tap_col_off) : nullptr;

    int vec_n = dim / 8;
    uint4* xv = reinterpret_cast<uint4*>(xr);
    const uint4* sv = reinterpret_cast<const uint4*>(sr);
    const uint4* sv2 = sr2 ? reinterpret_cast<const uint4*>(sr2) : nullptr;
    uint4* tv = trow ? reinterpret_cast<uint4*>(trow) : nullptr;

    float sq = 0.0f;
    for (int i = threadIdx.x; i < vec_n; i += blockDim.x) {
        uint4 xp = xv[i];
        uint4 sp = sv[i];
        uint4 sp2 = sv2 ? sv2[i] : make_uint4(0, 0, 0, 0);
        uint4 np;
        const B2* x2 = reinterpret_cast<const B2*>(&xp);
        const B2* s2 = reinterpret_cast<const B2*>(&sp);
        const B2* s2b = reinterpret_cast<const B2*>(&sp2);
        B2* n2 = reinterpret_cast<B2*>(&np);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 xf = __bfloat1622float2(x2[j]);
            float2 sf = __bfloat1622float2(s2[j]);
            float sx = xf.x + sf.x;
            float sy = xf.y + sf.y;
            if (sv2) {
                float2 sf2 = __bfloat1622float2(s2b[j]);
                sx += sf2.x;
                sy += sf2.y;
            }
            B2 sum_b = __floats2bfloat162_rn(sx, sy);
            n2[j] = sum_b;
            float2 nf = __bfloat1622float2(sum_b);
            sq = fmaf(nf.x, nf.x, sq);
            sq = fmaf(nf.y, nf.y, sq);
        }
        xv[i] = np;
        if (tv) tv[i] = np;
    }

    if (w_next == nullptr || out_norm == nullptr) return;

    sq = warp_sum_f32(sq);
    __shared__ float smem[8];
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    if (lane == 0) smem[wid] = sq;
    __syncthreads();
    if (wid == 0) {
        float acc = (lane < 8) ? smem[lane] : 0.0f;
        acc = warp_sum_f32(acc);
        if (lane == 0) smem[0] = rsqrtf(acc / (float)dim + eps);
    }
    __syncthreads();
    float inv = smem[0];

    const uint4* wv = reinterpret_cast<const uint4*>(w_next);
    uint4* ov = reinterpret_cast<uint4*>(out_norm + (size_t)row * dim);
    for (int i = threadIdx.x; i < vec_n; i += blockDim.x) {
        uint4 xp = xv[i];
        uint4 wp = wv[i];
        uint4 op;
        const B2* x2 = reinterpret_cast<const B2*>(&xp);
        const B2* w2 = reinterpret_cast<const B2*>(&wp);
        B2* o2 = reinterpret_cast<B2*>(&op);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 xf = __bfloat1622float2(x2[j]);
            float2 wf = __bfloat1622float2(w2[j]);
            o2[j] = __floats2bfloat162_rn(xf.x * inv * wf.x, xf.y * inv * wf.y);
        }
        ov[i] = op;
    }
}

// ============================================================================
// 5. Built-in Recursive MTP Embed-Concat-Norm: [enorm(embed); hnorm(h_prev)]
// ============================================================================
// Grid: (rows, 1, 1), Block: (256, 1, 1)
KERNEL nemotron35_mtp_embed_concat_norm_kernel(
    const B* __restrict__ embed,  // [rows, H]
    const B* __restrict__ h_prev, // [rows, H]
    const B* __restrict__ w_e,    // [H] enorm.weight
    const B* __restrict__ w_h,    // [H] hnorm.weight
    B* __restrict__ out_concat,   // [rows, 2*H]
    int rows,
    int H_dim,
    float eps
) {
    int row = blockIdx.x;
    if (row >= rows) return;

    const B* er = embed + (size_t)row * H_dim;
    const B* hr = h_prev + (size_t)row * H_dim;
    B* dst_e = out_concat + (size_t)row * (2 * H_dim);
    B* dst_h = dst_e + H_dim;

    int vec_n = H_dim / 8;
    const uint4* ev = reinterpret_cast<const uint4*>(er);
    const uint4* hv = reinterpret_cast<const uint4*>(hr);

    float sq_e = 0.0f, sq_h = 0.0f;
    for (int i = threadIdx.x; i < vec_n; i += blockDim.x) {
        uint4 ep = ev[i], hp = hv[i];
        const B2* e2 = reinterpret_cast<const B2*>(&ep);
        const B2* h2 = reinterpret_cast<const B2*>(&hp);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 ef = __bfloat1622float2(e2[j]);
            float2 hf = __bfloat1622float2(h2[j]);
            sq_e = fmaf(ef.x, ef.x, fmaf(ef.y, ef.y, sq_e));
            sq_h = fmaf(hf.x, hf.x, fmaf(hf.y, hf.y, sq_h));
        }
    }

    sq_e = warp_sum_f32(sq_e);
    sq_h = warp_sum_f32(sq_h);
    __shared__ float sm_e[8], sm_h[8];
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    if (lane == 0) {
        sm_e[wid] = sq_e;
        sm_h[wid] = sq_h;
    }
    __syncthreads();
    if (wid == 0) {
        float ae = warp_sum_f32((lane < 8) ? sm_e[lane] : 0.0f);
        float ah = warp_sum_f32((lane < 8) ? sm_h[lane] : 0.0f);
        if (lane == 0) {
            sm_e[0] = rsqrtf(ae / (float)H_dim + eps);
            sm_h[0] = rsqrtf(ah / (float)H_dim + eps);
        }
    }
    __syncthreads();
    float inv_e = sm_e[0];
    float inv_h = sm_h[0];

    const uint4* wev = reinterpret_cast<const uint4*>(w_e);
    const uint4* whv = reinterpret_cast<const uint4*>(w_h);
    uint4* oev = reinterpret_cast<uint4*>(dst_e);
    uint4* ohv = reinterpret_cast<uint4*>(dst_h);

    for (int i = threadIdx.x; i < vec_n; i += blockDim.x) {
        uint4 ep = ev[i], wep = wev[i], oep;
        uint4 hp = hv[i], whp = whv[i], ohp;
        const B2* e2 = reinterpret_cast<const B2*>(&ep);
        const B2* we2 = reinterpret_cast<const B2*>(&wep);
        B2* oe2 = reinterpret_cast<B2*>(&oep);
        const B2* h2 = reinterpret_cast<const B2*>(&hp);
        const B2* wh2 = reinterpret_cast<const B2*>(&whp);
        B2* oh2 = reinterpret_cast<B2*>(&ohp);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 ef = __bfloat1622float2(e2[j]);
            float2 wef = __bfloat1622float2(we2[j]);
            oe2[j] = __floats2bfloat162_rn(ef.x * inv_e * wef.x, ef.y * inv_e * wef.y);
            float2 hf = __bfloat1622float2(h2[j]);
            float2 whf = __bfloat1622float2(wh2[j]);
            oh2[j] = __floats2bfloat162_rn(hf.x * inv_h * whf.x, hf.y * inv_h * whf.y);
        }
        oev[i] = oep;
        ohv[i] = ohp;
    }
}

// ============================================================================
// 6. LiLiCorr DFlash Helpers: Top-8 Extraction, Lattice Attention & Walk
// ============================================================================

// Extract top-8 (token_id, logit) per draft column from BF16 logits [K, V].
// Grid: (K, 1, 1), Block: (256, 1, 1)
KERNEL nemotron35_lilicorr_topk8_bf16_kernel(
    const B* __restrict__ logits,     // [K, V_stride] BF16
    uint32_t* __restrict__ out_ids,   // [K, 8]
    float* __restrict__ out_vals,     // [K, 8]
    int K,
    int V,
    int V_stride
) {
    int col = blockIdx.x;
    if (col >= K) return;
    const B* row = logits + (size_t)col * V_stride;

    __shared__ float s_val[8];
    __shared__ uint32_t s_id[8];
    __shared__ uint32_t chosen_ids[8];
    __shared__ float chosen_vals[8];

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;

    for (int rank = 0; rank < 8; ++rank) {
        float best_v = -INFINITY;
        uint32_t best_i = 0xffffffffu;
        for (int v = threadIdx.x; v < V; v += blockDim.x) {
            bool skip = false;
            for (int prev = 0; prev < rank; ++prev) {
                if ((uint32_t)v == chosen_ids[prev]) {
                    skip = true;
                    break;
                }
            }
            if (skip) continue;
            float val = bf16_to_f32(row[v]);
            if (val > best_v || (val == best_v && (uint32_t)v < best_i)) {
                best_v = val;
                best_i = (uint32_t)v;
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
            uint32_t oi = __shfl_xor_sync(0xffffffffu, best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0) {
            s_val[wid] = best_v;
            s_id[wid] = best_i;
        }
        __syncthreads();
        if (wid == 0) {
            float v = (lane < 8) ? s_val[lane] : -INFINITY;
            uint32_t i = (lane < 8) ? s_id[lane] : 0xffffffffu;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xffffffffu, v, off);
                uint32_t oi = __shfl_xor_sync(0xffffffffu, i, off);
                if (ov > v || (ov == v && oi < i)) {
                    v = ov;
                    i = oi;
                }
            }
            if (lane == 0) {
                chosen_ids[rank] = i;
                chosen_vals[rank] = v;
            }
        }
        __syncthreads();
    }

    if (threadIdx.x < 8) {
        out_ids[(size_t)col * 8 + threadIdx.x] = chosen_ids[threadIdx.x];
        out_vals[(size_t)col * 8 + threadIdx.x] = chosen_vals[threadIdx.x];
    }
}

// LiLiCorr 2-layer candidate-lattice multi-head attention (8 heads x 128 head_dim = 1024).
// Reads packed row-major qkv [L, 3 * num_heads * 128] = [Q(D), K(D), V(D)] directly from bf16.linear!
// Non-causal full attention across L lattice nodes (L = K * topk <= 64).
// Grid: (num_heads, L, 1), Block: (32, 1, 1) (1 warp per (head, node), 4 dims/lane -> 0 spills!)
KERNEL nemotron35_lilicorr_lattice_attn_kernel(
    const B* __restrict__ qkv, // [L, 3 * num_heads * 128] row-major [Q | K | V]
    B* __restrict__ out,       // [L, num_heads, 128]
    int L,
    int num_heads
) {
    int h = blockIdx.x;
    int qi = blockIdx.y;
    if (h >= num_heads || qi >= L) return;
    int lane = threadIdx.x;
    const float scale = 0.08838834764831845f; // 1 / sqrt(128)
    size_t d_total = (size_t)num_heads * 128;
    size_t row_stride = 3 * d_total;

    const B* qp = qkv + (size_t)qi * row_stride + (size_t)h * 128 + lane * 4;
    float2 qa = __bfloat1622float2(*reinterpret_cast<const B2*>(qp));
    float2 qb = __bfloat1622float2(*reinterpret_cast<const B2*>(qp + 2));
    float q0 = qa.x * scale, q1 = qa.y * scale, q2 = qb.x * scale, q3 = qb.y * scale;

    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float m = -INFINITY, l = 0.0f;

    for (int ki = 0; ki < L; ++ki) {
        size_t k_off = (size_t)ki * row_stride + d_total + (size_t)h * 128 + lane * 4;
        size_t v_off = k_off + d_total;
        float2 ka = __bfloat1622float2(*reinterpret_cast<const B2*>(qkv + k_off));
        float2 kb = __bfloat1622float2(*reinterpret_cast<const B2*>(qkv + k_off + 2));
        float2 va = __bfloat1622float2(*reinterpret_cast<const B2*>(qkv + v_off));
        float2 vb = __bfloat1622float2(*reinterpret_cast<const B2*>(qkv + v_off + 2));
        float dot = warp_sum_f32(q0 * ka.x + q1 * ka.y + q2 * kb.x + q3 * kb.y);
        float mn = fmaxf(m, dot);
        float eo = (m == -INFINITY) ? 0.0f : expf(m - mn);
        float p = expf(dot - mn);
        l = l * eo + p;
        o0 = o0 * eo + p * va.x;
        o1 = o1 * eo + p * va.y;
        o2 = o2 * eo + p * vb.x;
        o3 = o3 * eo + p * vb.y;
        m = mn;
    }

    float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    B* dst = out + ((size_t)qi * num_heads + h) * 128 + lane * 4;
    *reinterpret_cast<B2*>(dst) = __floats2bfloat162_rn(o0 * inv_l, o1 * inv_l);
    *reinterpret_cast<B2*>(dst + 2) = __floats2bfloat162_rn(o2 * inv_l, o3 * inv_l);
}

// Vectorized zero-fill for 4-byte-aligned device buffers (accum_f32, Mamba-2 states).
// Grid: (ceil_div(n_u32, 256), 1, 1), Block: (256, 1, 1)
KERNEL nemotron35_zero_u32_kernel(uint32_t* __restrict__ dst, int n_u32) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_u32) {
        dst[idx] = 0u;
    }
}

// Build LiLiCorr candidate-lattice node embeddings:
// lattice[step * topk + c, d] = bf16(hidden_proj[step, d] + tok_proj[cand_ids[step, c], d])
// Grid: (K * topk, 1, 1), Block: (256, 1, 1)
KERNEL nemotron35_lilicorr_build_lattice_kernel(
    const B* __restrict__ hidden_proj,      // [K, D] BF16
    const B* __restrict__ tok_proj_table,   // [V, D] BF16 (optional, nullptr => 0)
    const uint32_t* __restrict__ cand_ids,  // [K, topk]
    B* __restrict__ out_lattice,            // [K * topk, D] BF16
    int K,
    int topk,
    int D
) {
    int node = blockIdx.x;
    if (node >= K * topk) return;
    int step = node / topk;
    uint32_t cid = cand_ids[node];
    const B* hp = hidden_proj + (size_t)step * D;
    const B* tp = tok_proj_table ? (tok_proj_table + (size_t)cid * D) : nullptr;
    B* dst = out_lattice + (size_t)node * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = bf16_to_f32(hp[d]) + (tp ? bf16_to_f32(tp[d]) : 0.0f);
        dst[d] = f32_to_bf16(v);
    }
}

// LiLiCorr candidate-lattice walk producing K drafts (K <= 7) with optional
// correlation delta logits and lossless SplitMix64 Shared-Gumbel coupling.
// Grid: (1, 1, 1), Block: (32, 1, 1)
KERNEL nemotron35_lilicorr_walk_kernel(
    const uint32_t* __restrict__ cand_ids,   // [K, topk]
    const float* __restrict__ cand_vals,     // [K, topk] base DFlash logits
    const float* __restrict__ corr_logits,   // optional [K, topk] correlation delta (nullptr => 0)
    uint32_t* __restrict__ out_drafts,       // [K]
    int K,
    int topk,                                // 8
    float logit_scale,                       // 8.0
    uint64_t frontier,
    float temperature,
    uint64_t seed
) {
    if (threadIdx.x != 0) return;
    for (int step = 0; step < K; ++step) {
        float max_e = -INFINITY;
        for (int c = 0; c < topk; ++c) {
            int idx = step * topk + c;
            float e = cand_vals[idx] + (corr_logits ? (logit_scale * corr_logits[idx]) : 0.0f);
            max_e = fmaxf(max_e, e);
        }
        int best_c = 0;
        float best_score = -INFINITY;
        for (int c = 0; c < topk; ++c) {
            int idx = step * topk + c;
            uint32_t cid = cand_ids[idx];
            float e = cand_vals[idx] + (corr_logits ? (logit_scale * corr_logits[idx]) : 0.0f);
            float score = (temperature <= 0.0f)
                ? e
                : ((e - max_e) / temperature + gumbel_noise_dev(seed, frontier + (uint64_t)step, cid));
            if (score > best_score) {
                best_score = score;
                best_c = c;
            }
        }
        out_drafts[step] = cand_ids[step * topk + best_c];
    }
}

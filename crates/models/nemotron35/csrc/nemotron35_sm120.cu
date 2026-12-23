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

DEV float subwarp8_sum_f32(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

DEV U order_of_f32(float v) {
    U u = __float_as_uint(v);
    return ((int32_t)u < 0) ? ~u : (u | 0x80000000u);
}

DEV U redux_max_u32(U v) {
    U r;
    asm("redux.sync.max.u32 %0, %1, 0xffffffff;" : "=r"(r) : "r"(v));
    return r;
}

DEV U redux_min_u32(U v) {
    U r;
    asm("redux.sync.min.u32 %0, %1, 0xffffffff;" : "=r"(r) : "r"(v));
    return r;
}

DEV uint4 load_u4_efl2(const void* p) {
    uint4 v;
    asm("{ .reg .b64 pol; createpolicy.fractional.L2::evict_first.b64 pol, 1.0; "
        "ld.global.nc.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], pol; }"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(p));
    return v;
}

DEV H load_u16_efl2(const void* p) {
    H v;
    asm("{ .reg .b64 pol; createpolicy.fractional.L2::evict_first.b64 pol, 1.0; "
        "ld.global.nc.L2::cache_hint.u16 %0, [%1], pol; }"
        : "=h"(v)
        : "l"(p));
    return v;
}

// Inline SM120 256-bit streaming load (L1::no_allocate, L2::evict_first, zero R2UR!).
DEV void load_v8_f32_efl2(const float* p, float out[8]) {
    U r0, r1, r2, r3, r4, r5, r6, r7;
    asm volatile(
        "ld.global.L1::no_allocate.L2::evict_first.v8.b32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3),
          "=r"(r4), "=r"(r5), "=r"(r6), "=r"(r7)
        : "l"(p)
        : "memory");
    out[0] = __uint_as_float(r0); out[1] = __uint_as_float(r1);
    out[2] = __uint_as_float(r2); out[3] = __uint_as_float(r3);
    out[4] = __uint_as_float(r4); out[5] = __uint_as_float(r5);
    out[6] = __uint_as_float(r6); out[7] = __uint_as_float(r7);
}

DEV void store_v4_f32_efl2(float* p, float a, float b, float c, float d) {
    asm volatile(
        "{ .reg .b64 pol; createpolicy.fractional.L2::evict_first.b64 pol, 1.0; "
        "st.global.L2::cache_hint.v4.f32 [%0], {%1,%2,%3,%4}, pol; }"
        :
        : "l"(p), "f"(a), "f"(b), "f"(c), "f"(d)
        : "memory");
}

DEV float softplus_exact_f32(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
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
    __shared__ int32_t s_ids[32];
    __shared__ float s_w[32];

    // Keep 16 exact IEEE-754 order keys per lane in registers (zero SMEM traffic in top-k loop!)
    U u_key[16];
    const float* row = logits + (size_t)tok * n_experts;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        int e = lane + i * 32;
        if (e < n_experts) {
            float sig = 1.0f / (1.0f + expf(-row[e]));
            s_sig[e] = sig;
            u_key[i] = order_of_f32(sig + bias[e]);
        } else {
            u_key[i] = 0u;
        }
    }
    __syncwarp();

    for (int rank = 0; rank < top_k; ++rank) {
        U best_u = 0u;
        int best_id = n_experts;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            U u = u_key[i];
            if (u > best_u) {
                best_u = u;
                best_id = lane + i * 32;
            }
        }
        // 2 hardware instructions (redux.sync.max + redux.sync.min): 100% bit-exact float + lowest-ID tie-break!
        U win_u = redux_max_u32(best_u);
        U cand_id = (best_u == win_u) ? (U)best_id : 0xffffffffu;
        int win_id = (int)redux_min_u32(cand_id);
        if (lane == (win_id & 31)) {
            u_key[win_id >> 5] = 0u;
        }
        if (lane == 0) {
            s_ids[rank] = win_id;
            s_w[rank] = s_sig[win_id];
        }
    }
    __syncwarp();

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
        // 2 groups of 16 weights = 16 bytes codes (uint4) + 2 bytes scales (both L2::evict_first!).
        uint4 c16 = load_u4_efl2(w_row + (size_t)g * 8);
        H sc_pair = load_u16_efl2(s_row + g);
        U sc0 = widen_e4m3_scale((Byte)(sc_pair & 0xffu));
        U sc1 = widen_e4m3_scale((Byte)(sc_pair >> 8));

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
        uint4 c16 = load_u4_efl2(w_row + (size_t)g * 8);
        H sc_pair = load_u16_efl2(s_row + g);
        U sc0 = widen_e4m3_scale((Byte)(sc_pair & 0xffu));
        U sc1 = widen_e4m3_scale((Byte)(sc_pair >> 8));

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

// ============================================================================
// 7. SM120 FP8 QMMA (m16n8k32, 144-247 TF) Dense GEMM & Fused QKV
// ============================================================================

DEV U smem_u32(const void* p) { return (U)__cvta_generic_to_shared(p); }

DEV void cp_async_16_n35(void* smem_ptr, const void* glob_ptr) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                 :: "r"(smem_u32(smem_ptr)), "l"(glob_ptr) : "memory");
}

// GeForce SM120 2x FP8 QMMA.SF trick (FlashInfer #5963): unit UE8M0 scale 0x7f7f7f7f
// unlocks FULL 286 TF FP8 tensor core rate (2x plain QMMA 144 TF) bit-identically!
DEV void mma_fp8_e4m3_16832(float d[4], uint4 a, uint2 b) {
    U unit_sf = 0x7f7f7f7fu;
    H zero = 0;
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%12,%12},{%11},{%12,%12};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y),
          "r"(unit_sf), "r"(unit_sf), "h"(zero));
}

DEV void mma_nvfp4_4x_16864(float d[4], uint4 a, uint2 b, U sa, U sb) {
    H zero = 0;
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%12,%12},{%11},{%12,%12};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y), "r"(sa), "r"(sb), "h"(zero));
}

DEV void mma_bf16_16816(float d[4], uint4 a, uint2 b) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y));
}

DEV U pack_8xf32_e2m1_n35(const float v[8]) {
    U p;
    asm("{ .reg .b8 a,b,c,d;\n"
        "  cvt.rn.satfinite.e2m1x2.f32 a,%2,%1;\n"
        "  cvt.rn.satfinite.e2m1x2.f32 b,%4,%3;\n"
        "  cvt.rn.satfinite.e2m1x2.f32 c,%6,%5;\n"
        "  cvt.rn.satfinite.e2m1x2.f32 d,%8,%7;\n"
        "  mov.b32 %0,{a,b,c,d}; }"
        : "=r"(p)
        : "f"(v[0]), "f"(v[1]), "f"(v[2]), "f"(v[3]),
          "f"(v[4]), "f"(v[5]), "f"(v[6]), "f"(v[7]));
    return p;
}

DEV float warp_max_f32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    return v;
}

// Dynamic per-row BF16 -> FP8 E4M3FN quantizer for FP8 QMMA dense projections.
// Grid: (M, 1, 1), Block: (256, 1, 1). K must be a multiple of 8.
KERNEL nemotron35_quant_bf16_to_fp8_row_kernel(
    const B* __restrict__ x,       // [M, K] BF16
    Byte* __restrict__ out_fp8,    // [M, K] FP8_E4M3FN
    float* __restrict__ out_scale, // [M] FP32
    int M,
    int K
) {
    int row = blockIdx.x;
    if (row >= M) return;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int vec_n = K >> 3;
    const uint4* xv = reinterpret_cast<const uint4*>(x + (size_t)row * K);

    float amax = 0.0f;
    for (int i = tid; i < vec_n; i += 256) {
        uint4 v = xv[i];
        const B2* b2 = reinterpret_cast<const B2*>(&v);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(b2[j]);
            amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
    }
    amax = warp_max_f32(amax);
    __shared__ float sm[8];
    if (lane == 0) sm[wid] = amax;
    __syncthreads();
    if (wid == 0) {
        float m = warp_max_f32((lane < 8) ? sm[lane] : 0.0f);
        if (lane == 0) {
            float sc = (m > 1e-12f) ? (m * (1.0f / 448.0f)) : 1.0f;
            out_scale[row] = sc;
            sm[0] = (m > 1e-12f) ? (448.0f / m) : 0.0f;
        }
    }
    __syncthreads();
    float inv = sm[0];

    uint2* dst = reinterpret_cast<uint2*>(out_fp8 + (size_t)row * K);
    for (int i = tid; i < vec_n; i += 256) {
        uint4 v = xv[i];
        const B2* b2 = reinterpret_cast<const B2*>(&v);
        float2 f0 = __bfloat1622float2(b2[0]);
        float2 f1 = __bfloat1622float2(b2[1]);
        float2 f2 = __bfloat1622float2(b2[2]);
        float2 f3 = __bfloat1622float2(b2[3]);
        H h0 = f32x2_to_fp8x2(f0.x * inv, f0.y * inv);
        H h1 = f32x2_to_fp8x2(f1.x * inv, f1.y * inv);
        H h2 = f32x2_to_fp8x2(f2.x * inv, f2.y * inv);
        H h3 = f32x2_to_fp8x2(f3.x * inv, f3.y * inv);
        dst[i] = make_uint2((U)h0 | ((U)h1 << 16), (U)h2 | ((U)h3 << 16));
    }
}

// SM120 FP8 QMMA.SF (m16n8k32, 2x full-rate 254-286 TF!) GEMM:
// Y[M, N] = X_fp8[M, K] @ W_fp8[N, K]^T * (x_scale[m] * w_scale).
// Tile: BM=128, BN=128, BK=64, 3-stage cp.async.cg SMEM (48 KiB -> 2 CTAs/SM, 2x less weight DRAM BW!).
// N must be a multiple of 128; K must be a multiple of 64.
// Grid: (N / 128, ceil_div(M, 128), 1), Block: (256, 1, 1)
template <bool FusedQkv>
DEV void fp8_qmma_gemm_impl(
    const Byte* __restrict__ x_fp8,
    const float* __restrict__ x_scale,
    const Byte* __restrict__ w_fp8,
    B* __restrict__ y,
    int M,
    int N,
    int K,
    int q_dim,
    int kv_dim,
    float s0,
    float s1,
    float s2
) {
    // M-major grid (blockIdx.x = m0, blockIdx.y = n0): all M-tiles share the same W tile in 48 MiB L2!
    int m0 = blockIdx.x * 128;
    int n0 = blockIdx.y * 128;
    if (m0 >= M || n0 >= N) return;

    float w_scale = s0;
    if constexpr (FusedQkv) {
        w_scale = (n0 < q_dim) ? s0 : ((n0 < q_dim + kv_dim) ? s1 : s2);
    }

    // 3 stages x (128x64B X + 128x64B W) = 49,152 B (exact 2 CTAs/SM inside 99 KiB!).
    __shared__ uint4 sx[3][128][4];
    __shared__ uint4 sw[3][128][4];

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int wm = (wid >> 2) * 64; // 0 or 64 (4 m16 tiles per warp!)
    int wn = (wid & 3) * 32;  // 0, 32, 64, 96 (4 n8 tiles per warp!)

    float d[4][4][4] = {};
    int k_steps = K >> 6; // K / 64

    auto issue_stage = [&](int step, int st) {
        int k_off = step << 6;
        // 128 * 4 = 512 uint4 -> 2 uint4/thread for X and W!
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            int idx = tid + i * 256;
            int r = idx >> 2;
            int c = idx & 3;
            int swiz = c ^ ((r >> 1) & 3);
            int gm = m0 + r;
            if (gm < M) {
                cp_async_16_n35(&sx[st][r][swiz], x_fp8 + (size_t)gm * K + k_off + (c << 4));
            } else {
                sx[st][r][swiz] = make_uint4(0, 0, 0, 0);
            }
            cp_async_16_n35(&sw[st][r][swiz], w_fp8 + (size_t)(n0 + r) * K + k_off + (c << 4));
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };

    if (k_steps > 0) issue_stage(0, 0);
    if (k_steps > 1) issue_stage(1, 1);

    for (int step = 0; step < k_steps; ++step) {
        int cur = step % 3;
        int nxt = (step + 2) % 3;
        if (step + 2 < k_steps) {
            issue_stage(step + 2, nxt);
            asm volatile("cp.async.wait_group 2;\n" ::: "memory");
        } else if (step + 1 < k_steps) {
            asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        }
        __syncthreads();

#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            uint4 a[4];
#pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                int r = wm + mi * 16 + (lane & 15);
                int c = (ks * 2 + (lane >> 4)) ^ ((r >> 1) & 3);
                U addr = smem_u32(&sx[cur][r][c]);
                asm("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                    : "=r"(a[mi].x), "=r"(a[mi].y), "=r"(a[mi].z), "=r"(a[mi].w)
                    : "r"(addr) : "memory");
            }
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                int r = wn + ni * 8 + (lane & 7);
                int c = (ks * 2 + ((lane >> 3) & 1)) ^ ((r >> 1) & 3);
                U addr = smem_u32(&sw[cur][r][c]);
                uint2 b;
                asm("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                    : "=r"(b.x), "=r"(b.y) : "r"(addr) : "memory");
#pragma unroll
                for (int mi = 0; mi < 4; ++mi) {
                    mma_fp8_e4m3_16832(d[mi][ni], a[mi], b);
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        int r0 = m0 + wm + mi * 16 + g;
        int r1 = r0 + 8;
        float sc0 = (r0 < M) ? (x_scale[r0] * w_scale) : 0.0f;
        float sc1 = (r1 < M) ? (x_scale[r1] * w_scale) : 0.0f;
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int col = n0 + wn + ni * 8 + 2 * t;
            if (r0 < M) {
                reinterpret_cast<B2*>(y)[((size_t)r0 * N + col) >> 1] =
                    __floats2bfloat162_rn(d[mi][ni][0] * sc0, d[mi][ni][1] * sc0);
            }
            if (r1 < M) {
                reinterpret_cast<B2*>(y)[((size_t)r1 * N + col) >> 1] =
                    __floats2bfloat162_rn(d[mi][ni][2] * sc1, d[mi][ni][3] * sc1);
            }
        }
    }
}

KERNEL __launch_bounds__(256, 2)
nemotron35_fp8_qmma_gemm_bf16_kernel(
    const Byte* __restrict__ x_fp8,
    const float* __restrict__ x_scale,
    const Byte* __restrict__ w_fp8,
    B* __restrict__ y,
    int M,
    int N,
    int K,
    float w_scale
) {
    fp8_qmma_gemm_impl<false>(x_fp8, x_scale, w_fp8, y, M, N, K, 0, 0, w_scale, w_scale, w_scale);
}

KERNEL __launch_bounds__(256, 2)
nemotron35_fp8_qmma_qkv_bf16_kernel(
    const Byte* __restrict__ x_fp8,
    const float* __restrict__ x_scale,
    const Byte* __restrict__ w_fp8,
    B* __restrict__ y,
    int M,
    int N,
    int K,
    int q_dim,
    int kv_dim,
    float q_scale,
    float k_scale,
    float v_scale
) {
    fp8_qmma_gemm_impl<true>(x_fp8, x_scale, w_fp8, y, M, N, K, q_dim, kv_dim, q_scale, k_scale, v_scale);
}

// SM120 BF16 HMMA (m16n8k16) GEMM for Nemotron-3.5 router/latent projections.
// Tile: BM=64, BN=64, BK=32, 4-stage cp.async.cg (32 KiB SMEM -> 3 CTAs/SM).
// M-major grid: (ceil_div(M, 64), N / 64, 1), Block: (128, 1, 1).
// Requires N % 64 == 0, K % 32 == 0, and 16B-aligned x, w, y.
template <bool OutF32, typename OutT>
DEV void bf16_gemm_hmma_impl(
    const B* __restrict__ x,
    const B* __restrict__ w,
    OutT* __restrict__ y,
    int M,
    int N,
    int K
) {
    int m0 = blockIdx.x * 64;
    int n0 = blockIdx.y * 64;
    if (m0 >= M || n0 >= N) return;

    __shared__ uint4 sx[4][64][4];
    __shared__ uint4 sw[4][64][4];

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int wm = (wid >> 1) * 32; // 0 or 32 (2 m16 tiles/warp)
    int wn = (wid & 1) * 32;  // 0 or 32 (4 n8 tiles/warp)

    float d[2][4][4] = {};
    int k_steps = K >> 5; // K / 32

    auto issue_stage = [&](int step, int st) {
        int k_off = step << 5;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            int idx = tid + i * 128;
            int r = idx >> 2;
            int c = idx & 3;
            int swiz = c ^ ((r >> 1) & 3);
            int gm = m0 + r;
            if (gm < M) {
                cp_async_16_n35(&sx[st][r][swiz], x + (size_t)gm * K + k_off + (c << 3));
            } else {
                sx[st][r][swiz] = make_uint4(0, 0, 0, 0);
            }
            cp_async_16_n35(&sw[st][r][swiz], w + (size_t)(n0 + r) * K + k_off + (c << 3));
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };

    if (k_steps > 0) issue_stage(0, 0);
    if (k_steps > 1) issue_stage(1, 1);
    if (k_steps > 2) issue_stage(2, 2);

    for (int step = 0; step < k_steps; ++step) {
        int cur = step & 3;
        int nxt = (step + 3) & 3;
        if (step + 3 < k_steps) {
            issue_stage(step + 3, nxt);
            asm volatile("cp.async.wait_group 3;\n" ::: "memory");
        } else if (step + 2 < k_steps) {
            asm volatile("cp.async.wait_group 2;\n" ::: "memory");
        } else if (step + 1 < k_steps) {
            asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        }
        __syncthreads();

#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            uint4 a[2];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                int r = wm + mi * 16 + (lane & 15);
                int c = (ks * 2 + (lane >> 4)) ^ ((r >> 1) & 3);
                U addr = smem_u32(&sx[cur][r][c]);
                asm("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                    : "=r"(a[mi].x), "=r"(a[mi].y), "=r"(a[mi].z), "=r"(a[mi].w)
                    : "r"(addr) : "memory");
            }
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                int r = wn + ni * 8 + (lane & 7);
                int c = (ks * 2 + ((lane >> 3) & 1)) ^ ((r >> 1) & 3);
                U addr = smem_u32(&sw[cur][r][c]);
                uint2 b;
                asm("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                    : "=r"(b.x), "=r"(b.y) : "r"(addr) : "memory");
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    mma_bf16_16816(d[mi][ni], a[mi], b);
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int r0 = m0 + wm + mi * 16 + g;
        int r1 = r0 + 8;
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int col = n0 + wn + ni * 8 + 2 * t;
            if constexpr (OutF32) {
                if (r0 < M) {
                    reinterpret_cast<float2*>(y)[((size_t)r0 * N + col) >> 1] =
                        make_float2(d[mi][ni][0], d[mi][ni][1]);
                }
                if (r1 < M) {
                    reinterpret_cast<float2*>(y)[((size_t)r1 * N + col) >> 1] =
                        make_float2(d[mi][ni][2], d[mi][ni][3]);
                }
            } else {
                if (r0 < M) {
                    reinterpret_cast<B2*>(y)[((size_t)r0 * N + col) >> 1] =
                        __floats2bfloat162_rn(d[mi][ni][0], d[mi][ni][1]);
                }
                if (r1 < M) {
                    reinterpret_cast<B2*>(y)[((size_t)r1 * N + col) >> 1] =
                        __floats2bfloat162_rn(d[mi][ni][2], d[mi][ni][3]);
                }
            }
        }
    }
}

KERNEL __launch_bounds__(128, 3)
nemotron35_bf16_gemm_hmma_bf16_kernel(
    const B* __restrict__ w,
    const B* __restrict__ x,
    B* __restrict__ y,
    int M,
    int N,
    int K
) {
    bf16_gemm_hmma_impl<false>(x, w, y, M, N, K);
}

KERNEL __launch_bounds__(128, 3)
nemotron35_bf16_gemm_hmma_f32_kernel(
    const B* __restrict__ w,
    const B* __restrict__ x,
    float* __restrict__ y,
    int M,
    int N,
    int K
) {
    bf16_gemm_hmma_impl<true>(x, w, y, M, N, K);
}

// ============================================================================
// 8. SM120 Grouped NVFP4 LatentMoE (OMMA.SF m16n8k64 + W4A16 m16n8k16 + Multi-Tok Decode)
// ============================================================================

// Per-row dynamic BF16 -> Row-Major NVFP4 (block-16 E2M1 + UE4M3 scales + row inv_dx).
// Computes dx = 2688.0 / row_amax so every block-16 peak * dx / 6.0 <= 448.0 (exact UE4M3 range!).
// Grid: (M, 1, 1), Block: (256, 1, 1). K must be a multiple of 64.
KERNEL nemotron35_quant_bf16_to_nvfp4_rowmajor_kernel(
    const B* __restrict__ x,          // [M, K] BF16
    Byte* __restrict__ out_codes,     // [M, K/2] U8 (E2M1)
    Byte* __restrict__ out_scales,    // [M, K/16] U8 (UE4M3FN row-major)
    float* __restrict__ out_inv_dx,   // [M] FP32 (= 1/dx to restore original scale)
    int M,
    int K
) {
    int row = blockIdx.x;
    if (row >= M) return;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int vec_n = K >> 3;
    const uint4* xv = reinterpret_cast<const uint4*>(x + (size_t)row * K);

    float amax = 0.0f;
    for (int i = tid; i < vec_n; i += 256) {
        uint4 v = xv[i];
        const B2* b2 = reinterpret_cast<const B2*>(&v);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(b2[j]);
            amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
    }
    amax = warp_max_f32(amax);
    __shared__ float sm[8];
    if (lane == 0) sm[wid] = amax;
    __syncthreads();
    if (wid == 0) {
        float m = warp_max_f32((lane < 8) ? sm[lane] : 0.0f);
        if (lane == 0) {
            float dx = (m > 1e-12f) ? (2688.0f / m) : 1.0f;
            sm[0] = dx;
            out_inv_dx[row] = (m > 1e-12f) ? (m * (1.0f / 2688.0f)) : 0.0f;
        }
    }
    __syncthreads();
    float dx = sm[0];

    int num_groups = K >> 4; // K / 16
    uint2* dst_c = reinterpret_cast<uint2*>(out_codes + (size_t)row * (K >> 1));
    Byte* dst_s = out_scales + (size_t)row * num_groups;

    for (int g = tid; g < num_groups; g += 256) {
        uint4 v0 = xv[g * 2];
        uint4 v1 = xv[g * 2 + 1];
        const B2* b0 = reinterpret_cast<const B2*>(&v0);
        const B2* b1 = reinterpret_cast<const B2*>(&v1);
        float vals[16];
        float peak = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 fa = __bfloat1622float2(b0[j]);
            float2 fb = __bfloat1622float2(b1[j]);
            vals[2 * j]     = fa.x * dx;
            vals[2 * j + 1] = fa.y * dx;
            vals[8 + 2 * j]     = fb.x * dx;
            vals[8 + 2 * j + 1] = fb.y * dx;
            peak = fmaxf(peak, fmaxf(fmaxf(fabsf(fa.x), fabsf(fa.y)), fmaxf(fabsf(fb.x), fabsf(fb.y))));
        }
        Byte sc = __nv_cvt_float_to_fp8((dx * peak) * (1.0f / 6.0f), __NV_SATFINITE, __NV_E4M3);
        uint2 codes = make_uint2(0u, 0u);
        if (sc) {
            __nv_fp8_e4m3 fs;
            fs.__x = sc;
            float inv_d = 1.0f / float(fs);
#pragma unroll
            for (int j = 0; j < 16; ++j) vals[j] *= inv_d;
            codes = make_uint2(pack_8xf32_e2m1_n35(vals), pack_8xf32_e2m1_n35(vals + 8));
        }
        dst_c[g] = codes;
        dst_s[g] = sc;
    }
}

// Grouped LatentMoE Tile Descriptor (32-byte aligned, POD):
// Each tile covers up to BM=32 tokens of ONE expert in a staged/VRAM pool.
struct GroupedTileDesc {
    int32_t slot;     // expert slab slot in pool
    int32_t tok_off;  // start offset in flat wave token/inter arrays
    int32_t tok_cnt;  // 1..=32 tokens in this tile
    float   s2;       // up_weight_scale_2 (for up) or down_weight_scale_2 (for down)
};

// Grouped NVFP4 OMMA.SF (m16n8k64, 472-572 TF) LatentMoE Up-Proj + ReLU^2!
// Tile: BM=32, BN=64, BK=64, 4 warps (128 threads, 2 M x 2 N -> 1 m16 x 4 n8 per warp = 16 acc!).
// Grid: (I_moe / 64 = 42, num_tiles, 1), Block: (128, 1, 1)
KERNEL __launch_bounds__(128, 4)
nemotron35_latent_moe_grouped_up_omma_kernel(
    const Byte* __restrict__ x_fp4,          // [T, 512] row-major E2M1
    const Byte* __restrict__ x_scales,       // [T, 64]  row-major UE4M3
    const float* __restrict__ x_inv_dx,      // [T]      FP32
    const Byte* __restrict__ pool,           // [num_slots, 3096576]
    const GroupedTileDesc* __restrict__ tiles,
    const int32_t* __restrict__ flat_tok_ids,// [total_wave_slots]
    B* __restrict__ inter_out,               // [total_wave_slots, 2688] BF16
    int num_tiles,
    int I_moe,                               // 2688
    int latent_dim                           // 1024
) {
    int tile_idx = blockIdx.y;
    int n0 = blockIdx.x * 64;
    if (tile_idx >= num_tiles || n0 >= I_moe) return;

    GroupedTileDesc desc = tiles[tile_idx];
    const size_t RECORD_BYTES = 3096576ULL;
    const size_t UP_SCALES_OFF = 1376256ULL;
    const Byte* slab = pool + (size_t)desc.slot * RECORD_BYTES;
    const Byte* w_base = slab + (size_t)n0 * (latent_dim >> 1);
    const U* ws_base = reinterpret_cast<const U*>(slab + UP_SCALES_OFF + (size_t)n0 * (latent_dim >> 4));

    __shared__ uint4 sa_c[2][32][2];   // 2 * 1024 = 2048 B
    __shared__ U     sa_s[2][32];      // 2 * 128  =  256 B
    __shared__ uint4 sw_c[2][64][2];   // 2 * 2048 = 4096 B
    __shared__ U     sw_s[2][64];      // 2 * 256  =  512 B
    __shared__ int32_t s_tok[32];

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int wm = (wid >> 1) * 16; // 0 or 16
    int wn = (wid & 1) * 32;  // 0 or 32

    if (tid < 32) {
        s_tok[tid] = (tid < desc.tok_cnt) ? flat_tok_ids[desc.tok_off + tid] : -1;
    }
    __syncthreads();

    int k_steps = latent_dim >> 6; // 16
    int k_half = latent_dim >> 1;  // 512
    int k_swords = latent_dim >> 6;// 16 u32 scale words/row

    auto issue_stage = [&](int step, int st) {
        // Load A: 32 rows x 2 uint4 = 64 uint4 (threads 0..63)
        if (tid < 64) {
            int r = tid >> 1;
            int c = tid & 1;
            int swiz = c ^ ((r >> 2) & 1);
            int tok = s_tok[r];
            if (tok >= 0) {
                cp_async_16_n35(&sa_c[st][r][swiz], x_fp4 + (size_t)tok * k_half + step * 32 + c * 16);
                if (c == 0) {
                    sa_s[st][r] = reinterpret_cast<const U*>(x_scales)[(size_t)tok * k_swords + step];
                }
            } else {
                sa_c[st][r][swiz] = make_uint4(0, 0, 0, 0);
                if (c == 0) sa_s[st][r] = 0u;
            }
        }
        // Load W: 64 rows x 2 uint4 = 128 uint4 (all 128 threads, 1 uint4/thread!)
        {
            int r = tid >> 1;
            int c = tid & 1;
            int swiz = c ^ ((r >> 2) & 1);
            cp_async_16_n35(&sw_c[st][r][swiz], w_base + (size_t)r * k_half + step * 32 + c * 16);
            if (c == 0) {
                sw_s[st][r] = ws_base[(size_t)r * k_swords + step];
            }
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };

    float d[4][4] = {};
    issue_stage(0, 0);

    for (int step = 0; step < k_steps; ++step) {
        int cur = step & 1;
        int nxt = cur ^ 1;
        if (step + 1 < k_steps) {
            issue_stage(step + 1, nxt);
            asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        }
        __syncthreads();

        int ar = wm + (lane & 15);
        int ac = (lane >> 4) ^ ((ar >> 2) & 1);
        uint4 a_frag;
        asm("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
            : "=r"(a_frag.x), "=r"(a_frag.y), "=r"(a_frag.z), "=r"(a_frag.w)
            : "r"(smem_u32(&sa_c[cur][ar][ac])) : "memory");
        U sa = sa_s[cur][wm + g + 8 * (t & 1)];

#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int br = wn + ni * 8 + (lane & 7);
            int bc = ((lane >> 3) & 1) ^ ((br >> 2) & 1);
            uint2 b_frag;
            asm("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                : "=r"(b_frag.x), "=r"(b_frag.y)
                : "r"(smem_u32(&sw_c[cur][br][bc])) : "memory");
            U sb = sw_s[cur][wn + ni * 8 + g];
            mma_nvfp4_4x_16864(d[ni], a_frag, b_frag, sa, sb);
        }
        __syncthreads();
    }

    int r0 = wm + g;
    int r1 = r0 + 8;
    int tok0 = s_tok[r0];
    int tok1 = s_tok[r1];
    float sc0 = (tok0 >= 0) ? (desc.s2 * x_inv_dx[tok0]) : 0.0f;
    float sc1 = (tok1 >= 0) ? (desc.s2 * x_inv_dx[tok1]) : 0.0f;
    int slot0 = desc.tok_off + r0;
    int slot1 = desc.tok_off + r1;

#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        int col = n0 + wn + ni * 8 + 2 * t;
        if (tok0 >= 0) {
            float v0 = d[ni][0] * sc0; v0 = (v0 > 0.0f) ? (v0 * v0) : 0.0f;
            float v1 = d[ni][1] * sc0; v1 = (v1 > 0.0f) ? (v1 * v1) : 0.0f;
            reinterpret_cast<B2*>(inter_out)[((size_t)slot0 * I_moe + col) >> 1] =
                __floats2bfloat162_rn(v0, v1);
        }
        if (tok1 >= 0) {
            float v2 = d[ni][2] * sc1; v2 = (v2 > 0.0f) ? (v2 * v2) : 0.0f;
            float v3 = d[ni][3] * sc1; v3 = (v3 > 0.0f) ? (v3 * v3) : 0.0f;
            reinterpret_cast<B2*>(inter_out)[((size_t)slot1 * I_moe + col) >> 1] =
                __floats2bfloat162_rn(v2, v3);
        }
    }
}

// Grouped NVFP4 OMMA.SF (m16n8k64, 472-572 TF) LatentMoE Down-Proj + Weighted FP32 atomicAdd!
// Grid: (latent_dim / 64 = 16, num_tiles, 1), Block: (128, 1, 1)
KERNEL __launch_bounds__(128, 4)
nemotron35_latent_moe_grouped_down_omma_kernel(
    const Byte* __restrict__ inter_fp4,      // [total_wave_slots, 1344] row-major E2M1
    const Byte* __restrict__ inter_scales,   // [total_wave_slots, 168]  row-major UE4M3
    const float* __restrict__ inter_inv_dx,  // [total_wave_slots]       FP32
    const Byte* __restrict__ pool,           // [num_slots, 3096576]
    const GroupedTileDesc* __restrict__ tiles,
    const int32_t* __restrict__ flat_tok_ids,// [total_wave_slots]
    const float* __restrict__ flat_weights,  // [total_wave_slots]
    float* __restrict__ accum_f32,           // [T, 1024] FP32
    int num_tiles,
    int I_moe,                               // 2688
    int latent_dim                           // 1024
) {
    int tile_idx = blockIdx.y;
    int n0 = blockIdx.x * 64;
    if (tile_idx >= num_tiles || n0 >= latent_dim) return;

    GroupedTileDesc desc = tiles[tile_idx];
    const size_t RECORD_BYTES = 3096576ULL;
    const size_t DOWN_CODES_OFF = 1548288ULL;
    const size_t DOWN_SCALES_OFF = 2924544ULL;
    const Byte* slab = pool + (size_t)desc.slot * RECORD_BYTES;
    const Byte* w_base = slab + DOWN_CODES_OFF + (size_t)n0 * (I_moe >> 1);
    const U* ws_base = reinterpret_cast<const U*>(slab + DOWN_SCALES_OFF + (size_t)n0 * (I_moe >> 4));

    __shared__ uint4 sa_c[2][32][2];
    __shared__ U     sa_s[2][32];
    __shared__ uint4 sw_c[2][64][2];
    __shared__ U     sw_s[2][64];

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int wm = (wid >> 1) * 16;
    int wn = (wid & 1) * 32;

    int k_steps = I_moe >> 6; // 42
    int k_half = I_moe >> 1;  // 1344
    int k_swords = I_moe >> 6;// 42

    auto issue_stage = [&](int step, int st) {
        if (tid < 64) {
            int r = tid >> 1;
            int c = tid & 1;
            int swiz = c ^ ((r >> 2) & 1);
            if (r < desc.tok_cnt) {
                int slot = desc.tok_off + r;
                cp_async_16_n35(&sa_c[st][r][swiz], inter_fp4 + (size_t)slot * k_half + step * 32 + c * 16);
                if (c == 0) {
                    sa_s[st][r] = reinterpret_cast<const U*>(inter_scales)[(size_t)slot * k_swords + step];
                }
            } else {
                sa_c[st][r][swiz] = make_uint4(0, 0, 0, 0);
                if (c == 0) sa_s[st][r] = 0u;
            }
        }
        {
            int r = tid >> 1;
            int c = tid & 1;
            int swiz = c ^ ((r >> 2) & 1);
            cp_async_16_n35(&sw_c[st][r][swiz], w_base + (size_t)r * k_half + step * 32 + c * 16);
            if (c == 0) {
                sw_s[st][r] = ws_base[(size_t)r * k_swords + step];
            }
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };

    float d[4][4] = {};
    issue_stage(0, 0);

    for (int step = 0; step < k_steps; ++step) {
        int cur = step & 1;
        int nxt = cur ^ 1;
        if (step + 1 < k_steps) {
            issue_stage(step + 1, nxt);
            asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        }
        __syncthreads();

        int ar = wm + (lane & 15);
        int ac = (lane >> 4) ^ ((ar >> 2) & 1);
        uint4 a_frag;
        asm("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
            : "=r"(a_frag.x), "=r"(a_frag.y), "=r"(a_frag.z), "=r"(a_frag.w)
            : "r"(smem_u32(&sa_c[cur][ar][ac])) : "memory");
        U sa = sa_s[cur][wm + g + 8 * (t & 1)];

#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int br = wn + ni * 8 + (lane & 7);
            int bc = ((lane >> 3) & 1) ^ ((br >> 2) & 1);
            uint2 b_frag;
            asm("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                : "=r"(b_frag.x), "=r"(b_frag.y)
                : "r"(smem_u32(&sw_c[cur][br][bc])) : "memory");
            U sb = sw_s[cur][wn + ni * 8 + g];
            mma_nvfp4_4x_16864(d[ni], a_frag, b_frag, sa, sb);
        }
        __syncthreads();
    }

    int r0 = wm + g;
    int r1 = r0 + 8;
    int slot0 = desc.tok_off + r0;
    int slot1 = desc.tok_off + r1;
    bool v0 = (r0 < desc.tok_cnt);
    bool v1 = (r1 < desc.tok_cnt);
    int tok0 = v0 ? flat_tok_ids[slot0] : -1;
    int tok1 = v1 ? flat_tok_ids[slot1] : -1;
    float sc0 = v0 ? (desc.s2 * flat_weights[slot0] * inter_inv_dx[slot0]) : 0.0f;
    float sc1 = v1 ? (desc.s2 * flat_weights[slot1] * inter_inv_dx[slot1]) : 0.0f;

#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        int col = n0 + wn + ni * 8 + 2 * t;
        if (v0) {
            atomicAdd(accum_f32 + (size_t)tok0 * latent_dim + col,     d[ni][0] * sc0);
            atomicAdd(accum_f32 + (size_t)tok0 * latent_dim + col + 1, d[ni][1] * sc0);
        }
        if (v1) {
            atomicAdd(accum_f32 + (size_t)tok1 * latent_dim + col,     d[ni][2] * sc1);
            atomicAdd(accum_f32 + (size_t)tok1 * latent_dim + col + 1, d[ni][3] * sc1);
        }
    }
}

// Grouped Exact W4A16 (BF16 HMMA m16n8k16) LatentMoE Up-Proj + ReLU^2!
// Zero activation quantization loss; reads each expert weight ONCE per 32 tokens!
// Tile: BM=32, BN=64, BK=64, 4 warps (128 threads, 13.5 KiB SMEM -> 4 CTAs/SM, 0 spills!).
// Grid: (I_moe / 64 = 42, num_tiles, 1), Block: (128, 1, 1)
KERNEL __launch_bounds__(128, 3)
nemotron35_latent_moe_grouped_up_w4a16_kernel(
    const B* __restrict__ x_latent,          // [T, 1024] BF16
    const Byte* __restrict__ pool,           // [num_slots, 3096576]
    const GroupedTileDesc* __restrict__ tiles,
    const int32_t* __restrict__ flat_tok_ids,// [total_wave_slots]
    B* __restrict__ inter_out,               // [total_wave_slots, 2688] BF16
    int num_tiles,
    int I_moe,
    int latent_dim
) {
    int tile_idx = blockIdx.y;
    int n0 = blockIdx.x * 64;
    if (tile_idx >= num_tiles || n0 >= I_moe) return;

    GroupedTileDesc desc = tiles[tile_idx];
    const size_t RECORD_BYTES = 3096576ULL;
    const size_t UP_SCALES_OFF = 1376256ULL;
    const Byte* slab = pool + (size_t)desc.slot * RECORD_BYTES;
    const Byte* w_base = slab + (size_t)n0 * (latent_dim >> 1);
    const U* ws_base = reinterpret_cast<const U*>(slab + UP_SCALES_OFF + (size_t)n0 * (latent_dim >> 4));

    __shared__ uint4 sx[2][32][8]; // 2 * 4096 = 8192 B (32 rows x 64 bf16)
    __shared__ U     sw[2][64][8]; // 2 * 2048 = 4096 B (64 rows x 32 B)
    __shared__ U     ss[2][64];    // 2 *  256 =  512 B
    __shared__ int32_t s_tok[32];

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int wm = (wid >> 1) * 16;
    int wn = (wid & 1) * 32;

    if (tid < 32) {
        s_tok[tid] = (tid < desc.tok_cnt) ? flat_tok_ids[desc.tok_off + tid] : -1;
    }
    __syncthreads();

    int k_steps = latent_dim >> 6; // 16
    int k_half = latent_dim >> 1;
    int k_swords = latent_dim >> 6;

    auto issue_stage = [&](int step, int st) {
        // Load X: 32 rows x 8 uint4 = 256 uint4 (2 uint4/thread)
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            int idx = tid + i * 128;
            int r = idx >> 3;
            int c8 = idx & 7;
            int swiz = c8 ^ (r & 7);
            int tok = s_tok[r];
            if (tok >= 0) {
                cp_async_16_n35(&sx[st][r][swiz], x_latent + (size_t)tok * latent_dim + step * 64 + c8 * 8);
            } else {
                sx[st][r][swiz] = make_uint4(0, 0, 0, 0);
            }
        }
        // Load W: 64 rows x 2 uint4 = 128 uint4 (1 uint4/thread)
        {
            int r = tid >> 1;
            int c = tid & 1;
            cp_async_16_n35(&sw[st][r][c * 4], w_base + (size_t)r * k_half + step * 32 + c * 16);
            if (c == 0) ss[st][r] = ws_base[(size_t)r * k_swords + step];
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };

    float d[4][4] = {};
    issue_stage(0, 0);

    for (int step = 0; step < k_steps; ++step) {
        int cur = step & 1;
        int nxt = cur ^ 1;
        if (step + 1 < k_steps) {
            issue_stage(step + 1, nxt);
            asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        }
        __syncthreads();

#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int r = wm + (lane & 15);
            int c8 = (ks * 2 + (lane >> 4)) ^ (r & 7);
            uint4 a_frag;
            asm("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                : "=r"(a_frag.x), "=r"(a_frag.y), "=r"(a_frag.z), "=r"(a_frag.w)
                : "r"(smem_u32(&sx[cur][r][c8])) : "memory");
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                int nr = wn + ni * 8 + g;
                U sc = widen_e4m3_scale((Byte)(ss[cur][nr] >> (8 * ks)));
                U wlo = sw[cur][nr][ks * 2];
                U whi = sw[cur][nr][ks * 2 + 1];
                U b0, b1;
                asm("{ .reg .b8 x; .reg .b32 v; mov.b32 {x,_,_,_}, %1; cvt.rn.bf16x2.e2m1x2 v, x; mul.rn.bf16x2 %0, v, %2; }"
                    : "=r"(b0) : "r"(wlo >> (8 * t)), "r"(sc));
                asm("{ .reg .b8 x; .reg .b32 v; mov.b32 {x,_,_,_}, %1; cvt.rn.bf16x2.e2m1x2 v, x; mul.rn.bf16x2 %0, v, %2; }"
                    : "=r"(b1) : "r"(whi >> (8 * t)), "r"(sc));
                mma_bf16_16816(d[ni], a_frag, make_uint2(b0, b1));
            }
        }
        __syncthreads();
    }

    int r0 = wm + g;
    int r1 = r0 + 8;
    int tok0 = s_tok[r0];
    int tok1 = s_tok[r1];
    int slot0 = desc.tok_off + r0;
    int slot1 = desc.tok_off + r1;

#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        int col = n0 + wn + ni * 8 + 2 * t;
        if (tok0 >= 0) {
            float v0 = d[ni][0] * desc.s2; v0 = (v0 > 0.0f) ? (v0 * v0) : 0.0f;
            float v1 = d[ni][1] * desc.s2; v1 = (v1 > 0.0f) ? (v1 * v1) : 0.0f;
            reinterpret_cast<B2*>(inter_out)[((size_t)slot0 * I_moe + col) >> 1] =
                __floats2bfloat162_rn(v0, v1);
        }
        if (tok1 >= 0) {
            float v2 = d[ni][2] * desc.s2; v2 = (v2 > 0.0f) ? (v2 * v2) : 0.0f;
            float v3 = d[ni][3] * desc.s2; v3 = (v3 > 0.0f) ? (v3 * v3) : 0.0f;
            reinterpret_cast<B2*>(inter_out)[((size_t)slot1 * I_moe + col) >> 1] =
                __floats2bfloat162_rn(v2, v3);
        }
    }
}

// Grouped Exact W4A16 (BF16 HMMA m16n8k16) LatentMoE Down-Proj + Weighted FP32 atomicAdd!
// Grid: (latent_dim / 64 = 16, num_tiles, 1), Block: (128, 1, 1)
KERNEL __launch_bounds__(128, 3)
nemotron35_latent_moe_grouped_down_w4a16_kernel(
    const B* __restrict__ inter_in,          // [total_wave_slots, 2688] BF16
    const Byte* __restrict__ pool,           // [num_slots, 3096576]
    const GroupedTileDesc* __restrict__ tiles,
    const int32_t* __restrict__ flat_tok_ids,// [total_wave_slots]
    const float* __restrict__ flat_weights,  // [total_wave_slots]
    float* __restrict__ accum_f32,           // [T, 1024] FP32
    int num_tiles,
    int I_moe,
    int latent_dim
) {
    int tile_idx = blockIdx.y;
    int n0 = blockIdx.x * 64;
    if (tile_idx >= num_tiles || n0 >= latent_dim) return;

    GroupedTileDesc desc = tiles[tile_idx];
    const size_t RECORD_BYTES = 3096576ULL;
    const size_t DOWN_CODES_OFF = 1548288ULL;
    const size_t DOWN_SCALES_OFF = 2924544ULL;
    const Byte* slab = pool + (size_t)desc.slot * RECORD_BYTES;
    const Byte* w_base = slab + DOWN_CODES_OFF + (size_t)n0 * (I_moe >> 1);
    const U* ws_base = reinterpret_cast<const U*>(slab + DOWN_SCALES_OFF + (size_t)n0 * (I_moe >> 4));

    __shared__ uint4 sx[2][32][8];
    __shared__ U     sw[2][64][8];
    __shared__ U     ss[2][64];

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int wm = (wid >> 1) * 16;
    int wn = (wid & 1) * 32;

    int k_steps = I_moe >> 6; // 42
    int k_half = I_moe >> 1;
    int k_swords = I_moe >> 6;

    auto issue_stage = [&](int step, int st) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            int idx = tid + i * 128;
            int r = idx >> 3;
            int c8 = idx & 7;
            int swiz = c8 ^ (r & 7);
            if (r < desc.tok_cnt) {
                int slot = desc.tok_off + r;
                cp_async_16_n35(&sx[st][r][swiz], inter_in + (size_t)slot * I_moe + step * 64 + c8 * 8);
            } else {
                sx[st][r][swiz] = make_uint4(0, 0, 0, 0);
            }
        }
        {
            int r = tid >> 1;
            int c = tid & 1;
            cp_async_16_n35(&sw[st][r][c * 4], w_base + (size_t)r * k_half + step * 32 + c * 16);
            if (c == 0) ss[st][r] = ws_base[(size_t)r * k_swords + step];
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };

    float d[4][4] = {};
    issue_stage(0, 0);

    for (int step = 0; step < k_steps; ++step) {
        int cur = step & 1;
        int nxt = cur ^ 1;
        if (step + 1 < k_steps) {
            issue_stage(step + 1, nxt);
            asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        }
        __syncthreads();

#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int r = wm + (lane & 15);
            int c8 = (ks * 2 + (lane >> 4)) ^ (r & 7);
            uint4 a_frag;
            asm("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                : "=r"(a_frag.x), "=r"(a_frag.y), "=r"(a_frag.z), "=r"(a_frag.w)
                : "r"(smem_u32(&sx[cur][r][c8])) : "memory");
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                int nr = wn + ni * 8 + g;
                U sc = widen_e4m3_scale((Byte)(ss[cur][nr] >> (8 * ks)));
                U wlo = sw[cur][nr][ks * 2];
                U whi = sw[cur][nr][ks * 2 + 1];
                U b0, b1;
                asm("{ .reg .b8 x; .reg .b32 v; mov.b32 {x,_,_,_}, %1; cvt.rn.bf16x2.e2m1x2 v, x; mul.rn.bf16x2 %0, v, %2; }"
                    : "=r"(b0) : "r"(wlo >> (8 * t)), "r"(sc));
                asm("{ .reg .b8 x; .reg .b32 v; mov.b32 {x,_,_,_}, %1; cvt.rn.bf16x2.e2m1x2 v, x; mul.rn.bf16x2 %0, v, %2; }"
                    : "=r"(b1) : "r"(whi >> (8 * t)), "r"(sc));
                mma_bf16_16816(d[ni], a_frag, make_uint2(b0, b1));
            }
        }
        __syncthreads();
    }

    int r0 = wm + g;
    int r1 = r0 + 8;
    int slot0 = desc.tok_off + r0;
    int slot1 = desc.tok_off + r1;
    bool v0 = (r0 < desc.tok_cnt);
    bool v1 = (r1 < desc.tok_cnt);
    int tok0 = v0 ? flat_tok_ids[slot0] : -1;
    int tok1 = v1 ? flat_tok_ids[slot1] : -1;
    float sc0 = v0 ? (desc.s2 * flat_weights[slot0]) : 0.0f;
    float sc1 = v1 ? (desc.s2 * flat_weights[slot1]) : 0.0f;

#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        int col = n0 + wn + ni * 8 + 2 * t;
        if (v0) {
            atomicAdd(accum_f32 + (size_t)tok0 * latent_dim + col,     d[ni][0] * sc0);
            atomicAdd(accum_f32 + (size_t)tok0 * latent_dim + col + 1, d[ni][1] * sc0);
        }
        if (v1) {
            atomicAdd(accum_f32 + (size_t)tok1 * latent_dim + col,     d[ni][2] * sc1);
            atomicAdd(accum_f32 + (size_t)tok1 * latent_dim + col + 1, d[ni][3] * sc1);
        }
    }
}

// Multi-token Decode/Verify (1..=4 tokens per tile) Grouped NVFP4 Up-Proj + ReLU^2!
// Reads each expert's weights ONCE across up to 4 verify tokens hitting the same expert!
// Grid: (ceil_div(I_moe, 8), num_tiles, 1), Block: (256, 1, 1)
KERNEL __launch_bounds__(256, 2)
nemotron35_latent_moe_decode_up_kernel(
    const B* __restrict__ x_latent,
    const Byte* __restrict__ pool,
    const GroupedTileDesc* __restrict__ tiles,
    const int32_t* __restrict__ flat_tok_ids,
    B* __restrict__ inter_out,
    int num_tiles,
    int I_moe,
    int latent_dim
) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n = blockIdx.x * 8 + wid;
    int tile_idx = blockIdx.y;
    if (n >= I_moe || tile_idx >= num_tiles) return;

    GroupedTileDesc desc = tiles[tile_idx];
    int mb = min(4, desc.tok_cnt);
    const size_t RECORD_BYTES = 3096576ULL;
    const size_t UP_SCALES_OFF = 1376256ULL;
    const Byte* slab = pool + (size_t)desc.slot * RECORD_BYTES;
    const Byte* w_row = slab + (size_t)n * (latent_dim >> 1);
    const Byte* s_row = slab + UP_SCALES_OFF + (size_t)n * (latent_dim >> 4);

    const B* x0 = x_latent + (size_t)flat_tok_ids[desc.tok_off + 0] * latent_dim;
    const B* x1 = (mb > 1) ? (x_latent + (size_t)flat_tok_ids[desc.tok_off + 1] * latent_dim) : x0;
    const B* x2 = (mb > 2) ? (x_latent + (size_t)flat_tok_ids[desc.tok_off + 2] * latent_dim) : x0;
    const B* x3 = (mb > 3) ? (x_latent + (size_t)flat_tok_ids[desc.tok_off + 3] * latent_dim) : x0;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int g = lane * 2; g < (latent_dim >> 4); g += 64) {
        uint4 c16 = load_u4_efl2(w_row + (size_t)g * 8);
        H sc_pair = load_u16_efl2(s_row + g);
        U sc0 = widen_e4m3_scale((Byte)(sc_pair & 0xffu));
        U sc1 = widen_e4m3_scale((Byte)(sc_pair >> 8));

        const uint4* v0 = reinterpret_cast<const uint4*>(x0 + g * 16);
        const uint4* v1 = reinterpret_cast<const uint4*>(x1 + g * 16);
        const uint4* v2 = reinterpret_cast<const uint4*>(x2 + g * 16);
        const uint4* v3 = reinterpret_cast<const uint4*>(x3 + g * 16);

        U words[4] = {c16.x, c16.y, c16.z, c16.w};
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            U sc = (q < 2) ? sc0 : sc1;
            uint4 p0 = v0[q];
            uint4 p1 = (mb > 1) ? v1[q] : p0;
            uint4 p2 = (mb > 2) ? v2[q] : p0;
            uint4 p3 = (mb > 3) ? v3[q] : p0;
            const B2* b0 = reinterpret_cast<const B2*>(&p0);
            const B2* b1 = reinterpret_cast<const B2*>(&p1);
            const B2* b2 = reinterpret_cast<const B2*>(&p2);
            const B2* b3 = reinterpret_cast<const B2*>(&p3);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 wv = widen_e2m1x2_scaled(words[q] >> (8 * i), sc);
                float2 f0 = __bfloat1622float2(b0[i]);
                a0 = fmaf(wv.x, f0.x, fmaf(wv.y, f0.y, a0));
                if (mb > 1) {
                    float2 f1 = __bfloat1622float2(b1[i]);
                    a1 = fmaf(wv.x, f1.x, fmaf(wv.y, f1.y, a1));
                }
                if (mb > 2) {
                    float2 f2 = __bfloat1622float2(b2[i]);
                    a2 = fmaf(wv.x, f2.x, fmaf(wv.y, f2.y, a2));
                }
                if (mb > 3) {
                    float2 f3 = __bfloat1622float2(b3[i]);
                    a3 = fmaf(wv.x, f3.x, fmaf(wv.y, f3.y, a3));
                }
            }
        }
    }

    a0 = warp_sum_f32(a0);
    if (mb > 1) a1 = warp_sum_f32(a1);
    if (mb > 2) a2 = warp_sum_f32(a2);
    if (mb > 3) a3 = warp_sum_f32(a3);
    if (lane == 0) {
        auto act = [&](float a) -> B {
            float v = a * desc.s2;
            return f32_to_bf16((v > 0.0f) ? (v * v) : 0.0f);
        };
        inter_out[(size_t)(desc.tok_off + 0) * I_moe + n] = act(a0);
        if (mb > 1) inter_out[(size_t)(desc.tok_off + 1) * I_moe + n] = act(a1);
        if (mb > 2) inter_out[(size_t)(desc.tok_off + 2) * I_moe + n] = act(a2);
        if (mb > 3) inter_out[(size_t)(desc.tok_off + 3) * I_moe + n] = act(a3);
    }
}

// Multi-token Decode/Verify (1..=4 tokens per tile) Grouped NVFP4 Down-Proj + Weighted atomicAdd!
// Grid: (ceil_div(latent_dim, 8), num_tiles, 1), Block: (256, 1, 1)
KERNEL __launch_bounds__(256, 2)
nemotron35_latent_moe_decode_down_kernel(
    const B* __restrict__ inter_in,
    const Byte* __restrict__ pool,
    const GroupedTileDesc* __restrict__ tiles,
    const int32_t* __restrict__ flat_tok_ids,
    const float* __restrict__ flat_weights,
    float* __restrict__ accum_f32,
    int num_tiles,
    int I_moe,
    int latent_dim
) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n = blockIdx.x * 8 + wid;
    int tile_idx = blockIdx.y;
    if (n >= latent_dim || tile_idx >= num_tiles) return;

    GroupedTileDesc desc = tiles[tile_idx];
    int mb = min(4, desc.tok_cnt);
    const size_t RECORD_BYTES = 3096576ULL;
    const size_t DOWN_CODES_OFF = 1548288ULL;
    const size_t DOWN_SCALES_OFF = 2924544ULL;
    const Byte* slab = pool + (size_t)desc.slot * RECORD_BYTES;
    const Byte* w_row = slab + DOWN_CODES_OFF + (size_t)n * (I_moe >> 1);
    const Byte* s_row = slab + DOWN_SCALES_OFF + (size_t)n * (I_moe >> 4);

    const B* x0 = inter_in + (size_t)(desc.tok_off + 0) * I_moe;
    const B* x1 = (mb > 1) ? (inter_in + (size_t)(desc.tok_off + 1) * I_moe) : x0;
    const B* x2 = (mb > 2) ? (inter_in + (size_t)(desc.tok_off + 2) * I_moe) : x0;
    const B* x3 = (mb > 3) ? (inter_in + (size_t)(desc.tok_off + 3) * I_moe) : x0;

    int num_groups = I_moe >> 4;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int g = lane * 2; g < num_groups; g += 64) {
        uint4 c16 = load_u4_efl2(w_row + (size_t)g * 8);
        H sc_pair = load_u16_efl2(s_row + g);
        U sc0 = widen_e4m3_scale((Byte)(sc_pair & 0xffu));
        U sc1 = widen_e4m3_scale((Byte)(sc_pair >> 8));

        const uint4* v0 = reinterpret_cast<const uint4*>(x0 + g * 16);
        const uint4* v1 = reinterpret_cast<const uint4*>(x1 + g * 16);
        const uint4* v2 = reinterpret_cast<const uint4*>(x2 + g * 16);
        const uint4* v3 = reinterpret_cast<const uint4*>(x3 + g * 16);

        U words[4] = {c16.x, c16.y, c16.z, c16.w};
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            U sc = (q < 2) ? sc0 : sc1;
            uint4 p0 = v0[q];
            uint4 p1 = (mb > 1) ? v1[q] : p0;
            uint4 p2 = (mb > 2) ? v2[q] : p0;
            uint4 p3 = (mb > 3) ? v3[q] : p0;
            const B2* b0 = reinterpret_cast<const B2*>(&p0);
            const B2* b1 = reinterpret_cast<const B2*>(&p1);
            const B2* b2 = reinterpret_cast<const B2*>(&p2);
            const B2* b3 = reinterpret_cast<const B2*>(&p3);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 wv = widen_e2m1x2_scaled(words[q] >> (8 * i), sc);
                float2 f0 = __bfloat1622float2(b0[i]);
                a0 = fmaf(wv.x, f0.x, fmaf(wv.y, f0.y, a0));
                if (mb > 1) {
                    float2 f1 = __bfloat1622float2(b1[i]);
                    a1 = fmaf(wv.x, f1.x, fmaf(wv.y, f1.y, a1));
                }
                if (mb > 2) {
                    float2 f2 = __bfloat1622float2(b2[i]);
                    a2 = fmaf(wv.x, f2.x, fmaf(wv.y, f2.y, a2));
                }
                if (mb > 3) {
                    float2 f3 = __bfloat1622float2(b3[i]);
                    a3 = fmaf(wv.x, f3.x, fmaf(wv.y, f3.y, a3));
                }
            }
        }
    }

    a0 = warp_sum_f32(a0);
    if (mb > 1) a1 = warp_sum_f32(a1);
    if (mb > 2) a2 = warp_sum_f32(a2);
    if (mb > 3) a3 = warp_sum_f32(a3);
    if (lane == 0) {
        atomicAdd(accum_f32 + (size_t)flat_tok_ids[desc.tok_off + 0] * latent_dim + n,
                  a0 * desc.s2 * flat_weights[desc.tok_off + 0]);
        if (mb > 1) {
            atomicAdd(accum_f32 + (size_t)flat_tok_ids[desc.tok_off + 1] * latent_dim + n,
                      a1 * desc.s2 * flat_weights[desc.tok_off + 1]);
        }
        if (mb > 2) {
            atomicAdd(accum_f32 + (size_t)flat_tok_ids[desc.tok_off + 2] * latent_dim + n,
                      a2 * desc.s2 * flat_weights[desc.tok_off + 2]);
        }
        if (mb > 3) {
            atomicAdd(accum_f32 + (size_t)flat_tok_ids[desc.tok_off + 3] * latent_dim + n,
                      a3 * desc.s2 * flat_weights[desc.tok_off + 3]);
        }
    }
}

// ============================================================================
// 9. SM120 FP8 QMMA (m16n8k32, 144+ TF) FlashAttention-2 NoPE GQA Prefill (D=128)
// ============================================================================
// Tile: Br=64, Bc=64, D=128, 4 warps (128 threads, 16 Q-rows/warp).
// Register-resident P*448 FP8 pack via 4-lane shuffles (zero SMEM for P!).
// Grid: (ceil_div(T, 64), n_q, 1), Block: (128, 1, 1)
DEV U pack_p_row_pair_fp8(H p_even_nb0, H p_even_nb1, int g, int t) {
    int src0 = (g << 2) | ((t & 1) << 1);
    int src1 = src0 | 1;
    U v0 = (t < 2) ? (U)p_even_nb0 : (U)p_even_nb1;
    // Both t<2 and t>=2 shuffle from lanes in their own 4-lane group:
    U a0 = __shfl_sync(0xffffffffu, (U)p_even_nb0, src0);
    U a1 = __shfl_sync(0xffffffffu, (U)p_even_nb0, src1);
    U b0 = __shfl_sync(0xffffffffu, (U)p_even_nb1, src0);
    U b1 = __shfl_sync(0xffffffffu, (U)p_even_nb1, src1);
    (void)v0;
    return (t < 2) ? (a0 | (a1 << 16)) : (b0 | (b1 << 16));
}

KERNEL __launch_bounds__(128, 3)
nemotron35_fp8_gqa_prefill_qmma_kernel(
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
    int q0 = blockIdx.x * 64;
    int qh = blockIdx.y;
    if (q0 >= T || qh >= n_q) return;
    int gqa = n_q / n_kv;
    int kv_h = qh / gqa;
    int n_rows = min(64, T - q0);
    int k_end = start_pos + q0 + n_rows;

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int wm = wid * 16;

    __shared__ uint4 sq[64][8];   // 8192 B: [64, 128] FP8 swizzled c8 ^ (r & 7)
    __shared__ float sq_sc[64];   //  256 B: per-row Q scale * (1/sqrt(128)) * k_scale
    __shared__ uint4 sk[64][8];   // 8192 B: [64, 128] FP8 swizzled c8 ^ (r & 7)
    __shared__ Byte  sv_t[128][64]; // 8192 B: [128, 64] FP8 transposed, 64B-swizzled on uint4 c4 ^ ((d>>1)&3)

    const float base_q_scale = 0.08838834764831845f * 1.4426950408889634f * k_scale;

    // 1. Quantize Q[q0..q0+64, qh, 0..128] BF16 -> FP8 into sq (each warp handles 16 rows)
    for (int r_off = 0; r_off < 16; ++r_off) {
        int r = wm + r_off;
        int gr = q0 + r;
        float qv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (gr < T) {
            const B* qp = qkv + (size_t)gr * qkv_stride + (size_t)qh * 128 + lane * 4;
            float2 fa = __bfloat1622float2(*reinterpret_cast<const B2*>(qp));
            float2 fb = __bfloat1622float2(*reinterpret_cast<const B2*>(qp + 2));
            qv[0] = fa.x; qv[1] = fa.y; qv[2] = fb.x; qv[3] = fb.y;
        }
        float amax = fmaxf(fmaxf(fabsf(qv[0]), fabsf(qv[1])), fmaxf(fabsf(qv[2]), fabsf(qv[3])));
        amax = warp_max_f32(amax);
        float inv = (amax > 1e-12f) ? (448.0f / amax) : 0.0f;
        if (lane == 0) {
            sq_sc[r] = (amax > 1e-12f) ? (amax * (1.0f / 448.0f) * base_q_scale) : 0.0f;
        }
        H h0 = f32x2_to_fp8x2(qv[0] * inv, qv[1] * inv);
        H h1 = f32x2_to_fp8x2(qv[2] * inv, qv[3] * inv);
        U packed4 = (U)h0 | ((U)h1 << 16);
        int c8 = (lane >> 2) ^ (r & 7);
        reinterpret_cast<U*>(&sq[r][c8])[t] = packed4;
    }
    __syncthreads();

    float o[16][4] = {};
    float m0 = -INFINITY, m1 = -INFINITY;
    float l0 = 0.0f, l1 = 0.0f;
    float qsc0 = sq_sc[wm + g];
    float qsc1 = sq_sc[wm + g + 8];
    int qpos0 = start_pos + q0 + wm + g;
    int qpos1 = start_pos + q0 + wm + g + 8;

    for (int kb = 0; kb < k_end; kb += 64) {
        int tile_n = min(64, k_end - kb);
        // Load K[kb..kb+tile_n] -> sk[64][8] (4 uint4/thread)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            int idx = tid + i * 128;
            int r = idx >> 3;
            int c8 = idx & 7;
            int swiz = c8 ^ (r & 7);
            if (r < tile_n) {
                size_t off = ((size_t)(kb + r) * n_kv + kv_h) * 128 + c8 * 16;
                cp_async_16_n35(&sk[r][swiz], k_cache + off);
            } else {
                sk[r][swiz] = make_uint4(0, 0, 0, 0);
            }
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");

        // Load & transpose V[kb..kb+tile_n, 0..128] -> sv_t[128][64] (with 64B uint4 swizzle!)
        // 4 passes of 16 rows x 128 bytes: each thread loads 16 bytes (1 uint4) of one row!
#pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            int r = pass * 16 + (tid >> 3);
            int d0 = (tid & 7) * 16;
            uint4 vv = make_uint4(0, 0, 0, 0);
            if (r < tile_n) {
                size_t off = ((size_t)(kb + r) * n_kv + kv_h) * 128 + d0;
                vv = *reinterpret_cast<const uint4*>(v_cache + off);
            }
            const Byte* vb = reinterpret_cast<const Byte*>(&vv);
            int c4_raw = r >> 4;
            int r_in16 = r & 15;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                int d = d0 + j;
                int c4_swiz = c4_raw ^ ((d >> 1) & 3);
                sv_t[d][c4_swiz * 16 + r_in16] = vb[j];
            }
        }

        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        __syncthreads();

        // 2. S[16, 64] = Q_fp8[16, 128] @ K_fp8[64, 128]^T via FP8 QMMA
        float s[8][4] = {};
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int qr = wm + (lane & 15);
            int qc = (ks * 2 + (lane >> 4)) ^ (qr & 7);
            uint4 a_frag;
            asm("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                : "=r"(a_frag.x), "=r"(a_frag.y), "=r"(a_frag.z), "=r"(a_frag.w)
                : "r"(smem_u32(&sq[qr][qc])) : "memory");
#pragma unroll
            for (int nb = 0; nb < 8; ++nb) {
                int kr = nb * 8 + (lane & 7);
                int kc = (ks * 2 + ((lane >> 3) & 1)) ^ (kr & 7);
                uint2 b_frag;
                asm("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                    : "=r"(b_frag.x), "=r"(b_frag.y)
                    : "r"(smem_u32(&sk[kr][kc])) : "memory");
                mma_fp8_e4m3_16832(s[nb], a_frag, b_frag);
            }
        }

        // 3. Online softmax in FP32 (log2-domain ex2.approx.ftz.f32) + register-resident P*448 -> FP8 pack
        bool full_unmasked = (kb + 63 <= start_pos + q0 + wm + g) && (kb + 64 <= k_end);
        float rmax0 = -INFINITY, rmax1 = -INFINITY;
        if (full_unmasked) {
#pragma unroll
            for (int nb = 0; nb < 8; ++nb) {
                s[nb][0] *= qsc0;
                s[nb][1] *= qsc0;
                s[nb][2] *= qsc1;
                s[nb][3] *= qsc1;
                rmax0 = fmaxf(rmax0, fmaxf(s[nb][0], s[nb][1]));
                rmax1 = fmaxf(rmax1, fmaxf(s[nb][2], s[nb][3]));
            }
        } else {
#pragma unroll
            for (int nb = 0; nb < 8; ++nb) {
                int kc0 = kb + nb * 8 + 2 * t;
                int kc1 = kc0 + 1;
                s[nb][0] = (kc0 <= qpos0 && kc0 < k_end) ? (s[nb][0] * qsc0) : -INFINITY;
                s[nb][1] = (kc1 <= qpos0 && kc1 < k_end) ? (s[nb][1] * qsc0) : -INFINITY;
                s[nb][2] = (kc0 <= qpos1 && kc0 < k_end) ? (s[nb][2] * qsc1) : -INFINITY;
                s[nb][3] = (kc1 <= qpos1 && kc1 < k_end) ? (s[nb][3] * qsc1) : -INFINITY;
                rmax0 = fmaxf(rmax0, fmaxf(s[nb][0], s[nb][1]));
                rmax1 = fmaxf(rmax1, fmaxf(s[nb][2], s[nb][3]));
            }
        }
        rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xffffffffu, rmax0, 1));
        rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xffffffffu, rmax0, 2));
        rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xffffffffu, rmax1, 1));
        rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xffffffffu, rmax1, 2));

        auto fast_exp2 = [](float x) -> float {
            float y;
            asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
            return y;
        };
        float mn0 = fmaxf(m0, rmax0);
        float mn1 = fmaxf(m1, rmax1);
        float eo0 = (m0 == -INFINITY) ? 0.0f : fast_exp2(m0 - mn0);
        float eo1 = (m1 == -INFINITY) ? 0.0f : fast_exp2(m1 - mn1);
        if (m0 != -INFINITY && mn0 > m0) {
#pragma unroll
            for (int db = 0; db < 16; ++db) {
                o[db][0] *= eo0;
                o[db][1] *= eo0;
            }
        }
        if (m1 != -INFINITY && mn1 > m1) {
#pragma unroll
            for (int db = 0; db < 16; ++db) {
                o[db][2] *= eo1;
                o[db][3] *= eo1;
            }
        }
        float psum0 = 0.0f, psum1 = 0.0f;
        H p0_h[8], p1_h[8];
#pragma unroll
        for (int nb = 0; nb < 8; ++nb) {
            float p00 = (s[nb][0] == -INFINITY) ? 0.0f : fast_exp2(s[nb][0] - mn0);
            float p01 = (s[nb][1] == -INFINITY) ? 0.0f : fast_exp2(s[nb][1] - mn0);
            float p10 = (s[nb][2] == -INFINITY) ? 0.0f : fast_exp2(s[nb][2] - mn1);
            float p11 = (s[nb][3] == -INFINITY) ? 0.0f : fast_exp2(s[nb][3] - mn1);
            psum0 += p00 + p01;
            psum1 += p10 + p11;
            p0_h[nb] = f32x2_to_fp8x2(p00 * 448.0f, p01 * 448.0f);
            p1_h[nb] = f32x2_to_fp8x2(p10 * 448.0f, p11 * 448.0f);
        }
        psum0 += __shfl_xor_sync(0xffffffffu, psum0, 1);
        psum0 += __shfl_xor_sync(0xffffffffu, psum0, 2);
        psum1 += __shfl_xor_sync(0xffffffffu, psum1, 1);
        psum1 += __shfl_xor_sync(0xffffffffu, psum1, 2);
        l0 = l0 * eo0 + psum0;
        l1 = l1 * eo1 + psum1;
        m0 = mn0;
        m1 = mn1;

        // 4. O[16, 128] += P_fp8[16, 64] @ V_t[128, 64]^T via FP8 QMMA!
        uint4 p_frag[2];
        p_frag[0].x = pack_p_row_pair_fp8(p0_h[0], p0_h[1], g, t);
        p_frag[0].y = pack_p_row_pair_fp8(p1_h[0], p1_h[1], g, t);
        p_frag[0].z = pack_p_row_pair_fp8(p0_h[2], p0_h[3], g, t);
        p_frag[0].w = pack_p_row_pair_fp8(p1_h[2], p1_h[3], g, t);
        p_frag[1].x = pack_p_row_pair_fp8(p0_h[4], p0_h[5], g, t);
        p_frag[1].y = pack_p_row_pair_fp8(p1_h[4], p1_h[5], g, t);
        p_frag[1].z = pack_p_row_pair_fp8(p0_h[6], p0_h[7], g, t);
        p_frag[1].w = pack_p_row_pair_fp8(p1_h[6], p1_h[7], g, t);

#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
#pragma unroll
            for (int db = 0; db < 16; ++db) {
                int vr = db * 8 + (lane & 7);
                int vc = (ks * 2 + ((lane >> 3) & 1)) ^ ((vr >> 1) & 3);
                uint2 v_frag;
                asm("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                    : "=r"(v_frag.x), "=r"(v_frag.y)
                    : "r"(smem_u32(&sv_t[vr][vc * 16])) : "memory");
                mma_fp8_e4m3_16832(o[db], p_frag[ks], v_frag);
            }
        }
        __syncthreads();
    }

    // 5. Epilogue: undo P*448 scale + normalize by l + apply v_scale -> BF16
    int gr0 = q0 + wm + g;
    int gr1 = gr0 + 8;
    float fac0 = (l0 > 0.0f) ? (v_scale / (448.0f * l0)) : 0.0f;
    float fac1 = (l1 > 0.0f) ? (v_scale / (448.0f * l1)) : 0.0f;

#pragma unroll
    for (int db = 0; db < 16; ++db) {
        int col = db * 8 + 2 * t;
        if (gr0 < T) {
            reinterpret_cast<B2*>(out)[(((size_t)gr0 * n_q + qh) * 128 + col) >> 1] =
                __floats2bfloat162_rn(o[db][0] * fac0, o[db][1] * fac0);
        }
        if (gr1 < T) {
            reinterpret_cast<B2*>(out)[(((size_t)gr1 * n_q + qh) * 128 + col) >> 1] =
                __floats2bfloat162_rn(o[db][2] * fac1, o[db][3] * fac1);
        }
    }
}

// ============================================================================
// 11. SM120 Streaming Mamba-2 SSM Recurrence (Kimi-Trace Tricks!)
//     - Grid=(128, 2) = 256 CTAs (2x fewer B/C global reloads than (128,4)!)
//     - 32 sub-warps of 8 lanes = 32 p-rows/CTA, 16 n-elems/lane
//     - 2x inline 256-bit ld.global.L1::no_allocate.L2::evict_first.v8.b32 (zero R2UR!)
//       + L2::evict_first v4 stores -> 320 MiB/tok state NEVER trashes 48 MiB L2!
//     - 8-token SMEM staging of B, C, B.C, dt, dA (32x fewer expf/B/C loads, 0 bank conflicts!)
//     - 4-chain ILP dot readout: y = dA * (s.C) + dtx * (B.C) + D * x + coalesced s_out store!
// ============================================================================
KERNEL __launch_bounds__(256, 3)
nemotron35_mamba2_ssm_recurrence_fast_kernel(
    const B* __restrict__ xbc,        // [T, 10240] = [x_ssm(8192), B(1024), C(1024)]
    const B* __restrict__ in_proj,    // [T, 18560]; dt_raw starts at 18432
    const B* __restrict__ A_log,      // [128]
    const B* __restrict__ D_skip,     // [128]
    const B* __restrict__ dt_bias,    // [128]
    float* __restrict__ state,        // [128, 64, 128] FP32
    B* __restrict__ out,              // [T, 8192]
    int T
) {
    int h = blockIdx.x;
    int p_base = blockIdx.y * 32;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int sw = tid >> 3;      // 0..31 -> p-row within CTA
    int sl = tid & 7;       // 0..7  -> 16 contiguous n-elems (sl*16 .. sl*16+15)
    int p = p_base + sw;
    int g = h >> 4;         // 16 heads/group (G=8)

    float A_val = -expf(bf16_to_f32(A_log[h]));
    float D_val = bf16_to_f32(D_skip[h]);
    float dt_b = bf16_to_f32(dt_bias[h]);

    float* s_row = state + ((size_t)h * 64 + p) * 128 + sl * 16;
    float s0[8], s1[8];
    load_v8_f32_efl2(s_row + 0, s0);
    load_v8_f32_efl2(s_row + 8, s1);

    // Zero-bank-conflict permuted SMEM: perm(c4) = (c4 & 3)*8 + (c4 >> 2)
    __shared__ float4 s_B[8][32];
    __shared__ float4 s_C[8][32];
    __shared__ float s_x[8][32];
    __shared__ float s_dt[8];
    __shared__ float s_dA[8];
    __shared__ float s_bc[8];
    __shared__ B s_out[8][32];

    for (int t0 = 0; t0 < T; t0 += 8) {
        int tb = min(8, T - t0);
        if (wid < tb) {
            int t = t0 + wid;
            const B* xbc_t = xbc + (size_t)t * 10240;
            const B* Bp = xbc_t + 8192 + g * 128 + lane * 4;
            const B* Cp = xbc_t + 9216 + g * 128 + lane * 4;
            float2 Ba = __bfloat1622float2(*reinterpret_cast<const B2*>(Bp));
            float2 Bb = __bfloat1622float2(*reinterpret_cast<const B2*>(Bp + 2));
            float2 Ca = __bfloat1622float2(*reinterpret_cast<const B2*>(Cp));
            float2 Cb = __bfloat1622float2(*reinterpret_cast<const B2*>(Cp + 2));
            int dst = ((lane & 3) << 3) | (lane >> 2);
            s_B[wid][dst] = make_float4(Ba.x, Ba.y, Bb.x, Bb.y);
            s_C[wid][dst] = make_float4(Ca.x, Ca.y, Cb.x, Cb.y);
            s_x[wid][lane] = bf16_to_f32(xbc_t[h * 64 + p_base + lane]);
            float bc = warp_sum_f32(
                fmaf(Ba.x, Ca.x, fmaf(Ba.y, Ca.y, fmaf(Bb.x, Cb.x, Bb.y * Cb.y)))
            );
            if (lane == 0) {
                float dt = softplus_exact_f32(bf16_to_f32(in_proj[(size_t)t * 18560 + 18432 + h]) + dt_b);
                s_dt[wid] = dt;
                s_dA[wid] = expf(dt * A_val);
                s_bc[wid] = bc;
            }
        }
        __syncthreads();

        for (int j = 0; j < tb; ++j) {
            float dt = s_dt[j];
            float dA = s_dA[j];
            float bc = s_bc[j];
            float x_val = s_x[j][sw];
            float dtx = dt * x_val;

            float4 c0 = s_C[j][0 * 8 + sl];
            float4 c1 = s_C[j][1 * 8 + sl];
            float4 c2 = s_C[j][2 * 8 + sl];
            float4 c3 = s_C[j][3 * 8 + sl];

            // 4-chain ILP dot readout: s.C computed BEFORE s_new update!
            float sc0 = fmaf(s0[0], c0.x, fmaf(s0[1], c0.y, fmaf(s0[2], c0.z, s0[3] * c0.w)));
            float sc1 = fmaf(s0[4], c1.x, fmaf(s0[5], c1.y, fmaf(s0[6], c1.z, s0[7] * c1.w)));
            float sc2 = fmaf(s1[0], c2.x, fmaf(s1[1], c2.y, fmaf(s1[2], c2.z, s1[3] * c2.w)));
            float sc3 = fmaf(s1[4], c3.x, fmaf(s1[5], c3.y, fmaf(s1[6], c3.z, s1[7] * c3.w)));
            float sc = subwarp8_sum_f32((sc0 + sc1) + (sc2 + sc3));
            if (sl == 0) {
                float y = fmaf(dA, sc, fmaf(dtx, bc, D_val * x_val));
                s_out[j][sw] = f32_to_bf16(y);
            }

            float4 b0 = s_B[j][0 * 8 + sl];
            float4 b1 = s_B[j][1 * 8 + sl];
            float4 b2 = s_B[j][2 * 8 + sl];
            float4 b3 = s_B[j][3 * 8 + sl];
            s0[0] = fmaf(dtx, b0.x, s0[0] * dA); s0[1] = fmaf(dtx, b0.y, s0[1] * dA);
            s0[2] = fmaf(dtx, b0.z, s0[2] * dA); s0[3] = fmaf(dtx, b0.w, s0[3] * dA);
            s0[4] = fmaf(dtx, b1.x, s0[4] * dA); s0[5] = fmaf(dtx, b1.y, s0[5] * dA);
            s0[6] = fmaf(dtx, b1.z, s0[6] * dA); s0[7] = fmaf(dtx, b1.w, s0[7] * dA);
            s1[0] = fmaf(dtx, b2.x, s1[0] * dA); s1[1] = fmaf(dtx, b2.y, s1[1] * dA);
            s1[2] = fmaf(dtx, b2.z, s1[2] * dA); s1[3] = fmaf(dtx, b2.w, s1[3] * dA);
            s1[4] = fmaf(dtx, b3.x, s1[4] * dA); s1[5] = fmaf(dtx, b3.y, s1[5] * dA);
            s1[6] = fmaf(dtx, b3.z, s1[6] * dA); s1[7] = fmaf(dtx, b3.w, s1[7] * dA);
        }
        __syncthreads();
        if (wid < tb) {
            out[(size_t)(t0 + wid) * 8192 + h * 64 + p_base + lane] = s_out[wid][lane];
        }
        __syncthreads();
    }

    store_v4_f32_efl2(s_row + 0,  s0[0], s0[1], s0[2], s0[3]);
    store_v4_f32_efl2(s_row + 4,  s0[4], s0[5], s0[6], s0[7]);
    store_v4_f32_efl2(s_row + 8,  s1[0], s1[1], s1[2], s1[3]);
    store_v4_f32_efl2(s_row + 12, s1[4], s1[5], s1[6], s1[7]);
}

// ============================================================================
// 11b. SM120 Mamba-2 SSD Chunk-32 Tensor-Core Kernel (BF16 HMMA m16n8k16)
//      Mathematically identical to scalar recurrence (FP32 state S resident in registers!):
//        Y = exp(logA) * (C @ S^T) + (L * (C @ B^T)) @ (X * dt) + D * X
//        S <- exp(logA[tb-1]) * S + (X * dt)^T @ (B * exp(logA[tb-1] - logA))
//      Grid: (128 heads, 2 p-halves of 32, 1), Block: (256, 1, 1) -> 256 CTAs (5.33/SM).
// ============================================================================
KERNEL __launch_bounds__(256, 2)
nemotron35_mamba2_ssm_ssd32_kernel(
    const B* __restrict__ xbc,        // [T, 10240] = [x_ssm(8192), B(1024), C(1024)]
    const B* __restrict__ in_proj,    // [T, 18560]; dt_raw starts at 18432
    const B* __restrict__ A_log,      // [128]
    const B* __restrict__ D_skip,     // [128]
    const B* __restrict__ dt_bias,    // [128]
    float* __restrict__ state,        // [128, 64, 128] FP32
    B* __restrict__ out,              // [T, 8192]
    int T
) {
    int h = blockIdx.x;
    int p_base = blockIdx.y * 32;
    int g_id = h >> 4;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int gg = lane >> 2;
    int tt = lane & 3;

    // State S[32, 128] FP32 ownership: 8 warps = 2x4 grid -> [16, 32] = 4 m16n8 tiles/warp!
    int wm_s = (wid >> 2) * 16; // 0 or 16
    int wn_s = (wid & 3) * 32;  // 0, 32, 64, 96
    // Y/M [32, 32] ownership: 8 warps = 2x4 grid -> [16, 8] = 1 m16n8 tile/warp!
    int wm_y = (wid >> 2) * 16; // 0 or 16
    int wn_y = (wid & 3) * 8;   // 0, 8, 16, 24

    float A_val = -expf(bf16_to_f32(A_log[h])) * 1.4426950408889634f;
    float D_val = bf16_to_f32(D_skip[h]);
    float dt_b = bf16_to_f32(dt_bias[h]);
    auto ex2_ssd = [](float x) -> float {
        float y;
        asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
        return y;
    };

    float s_acc[4][4];
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        int col = wn_s + ni * 8 + 2 * tt;
        int r0 = p_base + wm_s + gg;
        int r1 = r0 + 8;
        float2 v0 = *reinterpret_cast<const float2*>(state + ((size_t)h * 64 + r0) * 128 + col);
        float2 v1 = *reinterpret_cast<const float2*>(state + ((size_t)h * 64 + r1) * 128 + col);
        s_acc[ni][0] = v0.x; s_acc[ni][1] = v0.y;
        s_acc[ni][2] = v1.x; s_acc[ni][3] = v1.y;
    }

    // Total SMEM: 8 + 8 + 8 + 2 + 2 + 2 + 0.5 = ~30.5 KiB -> 3 CTAs/SM!
    __shared__ uint4 s_C[32][16];    // [32, 128] BF16, swiz c ^ (r & 7)
    __shared__ uint4 s_B[32][16];    // [32, 128] BF16, swiz c ^ (r & 7)
    __shared__ uint4 s_S[32][16];    // [32, 128] BF16, swiz c ^ (r & 7)
    __shared__ uint4 s_Xdt[32][4];   // [32, 32]  BF16, swiz c ^ ((r >> 1) & 3)
    __shared__ uint4 s_M[32][4];     // [32, 32]  BF16, swiz c ^ ((r >> 1) & 3)
    __shared__ B     s_X[32][32];    // [32, 32]  BF16
    __shared__ float s_dt[32];
    __shared__ float s_logA[32];
    __shared__ float s_exp_t[32];
    __shared__ float s_exp_tail[32];
    __shared__ float s_chunk_decay;

    auto ld_x4 = [](const void* ptr) -> uint4 {
        uint4 v;
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
            : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
            : "r"(smem_u32(ptr)) : "memory");
        return v;
    };
    auto ld_x2 = [](const void* ptr) -> uint2 {
        uint2 v;
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
            : "=r"(v.x), "=r"(v.y)
            : "r"(smem_u32(ptr)) : "memory");
        return v;
    };
    auto ld_x4t = [](const void* ptr) -> uint4 {
        uint4 v;
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
            : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
            : "r"(smem_u32(ptr)) : "memory");
        return v;
    };
    auto ld_x2t = [](const void* ptr) -> uint2 {
        uint2 v;
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
            : "=r"(v.x), "=r"(v.y)
            : "r"(smem_u32(ptr)) : "memory");
        return v;
    };

    for (int t0 = 0; t0 < T; t0 += 32) {
        int tb = min(32, T - t0);

        // 1. Warp 0 computes dt[0..tb] and inclusive prefix sum logA[0..tb]
        if (wid == 0) {
            float dt_j = (lane < tb)
                ? softplus_exact_f32(bf16_to_f32(in_proj[(size_t)(t0 + lane) * 18560 + 18432 + h]) + dt_b)
                : 0.0f;
            float lg = dt_j * A_val;
#pragma unroll
            for (int d = 1; d < 32; d <<= 1) {
                float prev = __shfl_up_sync(0xffffffffu, lg, d);
                if (lane >= d) lg += prev;
            }
            float g_end = __shfl_sync(0xffffffffu, lg, tb - 1);
            s_dt[lane] = dt_j;
            s_logA[lane] = lg;
            s_exp_t[lane] = (lane < tb) ? ex2_ssd(lg) : 0.0f;
            s_exp_tail[lane] = (lane < tb) ? ex2_ssd(g_end - lg) : 0.0f;
            if (lane == 0) s_chunk_decay = ex2_ssd(g_end);
        }
        // Stage S_bf16 from FP32 registers while warp 0 computes dt/logA
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int col_b = wn_s + ni * 8 + 2 * tt;
            int c_raw = col_b >> 3;
            int r0 = wm_s + gg;
            int r1 = r0 + 8;
            reinterpret_cast<B2*>(&s_S[r0][c_raw ^ (r0 & 7)])[tt] =
                __floats2bfloat162_rn(s_acc[ni][0], s_acc[ni][1]);
            reinterpret_cast<B2*>(&s_S[r1][c_raw ^ (r1 & 7)])[tt] =
                __floats2bfloat162_rn(s_acc[ni][2], s_acc[ni][3]);
        }
        // Async stage B and C [32, 128] BF16 (2 uint4/thread each)
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            int idx = tid + i * 256;
            int r = idx >> 4;
            int c = idx & 15;
            int swiz = c ^ (r & 7);
            if (r < tb) {
                const B* row_xbc = xbc + (size_t)(t0 + r) * 10240;
                cp_async_16_n35(&s_B[r][swiz], row_xbc + 8192 + g_id * 128 + c * 8);
                cp_async_16_n35(&s_C[r][swiz], row_xbc + 9216 + g_id * 128 + c * 8);
            } else {
                s_B[r][swiz] = make_uint4(0, 0, 0, 0);
                s_C[r][swiz] = make_uint4(0, 0, 0, 0);
            }
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        __syncthreads();

        // 2. Stage s_X[32][32] and s_Xdt[32][4] (4 BF16/thread)
        {
            int r = tid >> 3;
            int c4 = tid & 7;
            int col = c4 << 2;
            float xv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (r < tb) {
                const B* xp = xbc + (size_t)(t0 + r) * 10240 + h * 64 + p_base + col;
                uint2 u = *reinterpret_cast<const uint2*>(xp);
                const B2* bp = reinterpret_cast<const B2*>(&u);
                float2 fa = __bfloat1622float2(bp[0]);
                float2 fb = __bfloat1622float2(bp[1]);
                xv[0] = fa.x; xv[1] = fa.y; xv[2] = fb.x; xv[3] = fb.y;
            }
            float dt_r = s_dt[r];
            B2 x0 = __floats2bfloat162_rn(xv[0], xv[1]);
            B2 x1 = __floats2bfloat162_rn(xv[2], xv[3]);
            *reinterpret_cast<B2*>(&s_X[r][col]) = x0;
            *reinterpret_cast<B2*>(&s_X[r][col + 2]) = x1;
            int cu = c4 >> 1;
            int sub = (c4 & 1) << 1;
            int swiz = cu ^ ((r >> 1) & 3);
            reinterpret_cast<B2*>(&s_Xdt[r][swiz])[sub]     = __floats2bfloat162_rn(xv[0] * dt_r, xv[1] * dt_r);
            reinterpret_cast<B2*>(&s_Xdt[r][swiz])[sub + 1] = __floats2bfloat162_rn(xv[2] * dt_r, xv[3] * dt_r);
        }
        __syncthreads();

        // 3. y_off[16,8] = C[16,128] @ S[8,128]^T and cb[16,8] = C[16,128] @ B[8,128]^T
        float y_off[4] = {};
        float cb[4] = {};
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            int cr = wm_y + (lane & 15);
            int cc = (ks * 2 + (lane >> 4)) ^ (cr & 7);
            uint4 a_c = ld_x4(&s_C[cr][cc]);
            int br = wn_y + (lane & 7);
            int bc = (ks * 2 + ((lane >> 3) & 1)) ^ (br & 7);
            uint2 b_s = ld_x2(&s_S[br][bc]);
            uint2 b_b = ld_x2(&s_B[br][bc]);
            mma_bf16_16816(y_off, a_c, b_s);
            mma_bf16_16816(cb, a_c, b_b);
        }

        // Write causal-masked M[32, 32] = L * (C @ B^T) to s_M
        {
            int r0 = wm_y + gg;
            int r1 = r0 + 8;
            int j0 = wn_y + 2 * tt;
            int j1 = j0 + 1;
            float la_r0 = s_logA[r0], la_r1 = s_logA[r1];
            float la_j0 = s_logA[j0], la_j1 = s_logA[j1];
            float m00 = (j0 <= r0 && r0 < tb) ? (cb[0] * ex2_ssd(la_r0 - la_j0)) : 0.0f;
            float m01 = (j1 <= r0 && r0 < tb) ? (cb[1] * ex2_ssd(la_r0 - la_j1)) : 0.0f;
            float m10 = (j0 <= r1 && r1 < tb) ? (cb[2] * ex2_ssd(la_r1 - la_j0)) : 0.0f;
            float m11 = (j1 <= r1 && r1 < tb) ? (cb[3] * ex2_ssd(la_r1 - la_j1)) : 0.0f;
            int cu = wn_y >> 3;
            reinterpret_cast<B2*>(&s_M[r0][cu ^ ((r0 >> 1) & 3)])[tt] = __floats2bfloat162_rn(m00, m01);
            reinterpret_cast<B2*>(&s_M[r1][cu ^ ((r1 >> 1) & 3)])[tt] = __floats2bfloat162_rn(m10, m11);
        }
        __syncthreads();

        // Scale s_B in place by s_exp_tail[r] for state update (2 uint4/thread)
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            int idx = tid + i * 256;
            int r = idx >> 4;
            int c = idx & 15;
            int swiz = c ^ (r & 7);
            float sc = s_exp_tail[r];
            auto sc_u = [&](U w) -> U {
                B2 b = *reinterpret_cast<const B2*>(&w);
                float2 f = __bfloat1622float2(b);
                B2 o = __floats2bfloat162_rn(f.x * sc, f.y * sc);
                return *reinterpret_cast<const U*>(&o);
            };
            uint4 u = s_B[r][swiz];
            s_B[r][swiz] = make_uint4(sc_u(u.x), sc_u(u.y), sc_u(u.z), sc_u(u.w));
        }

        // 4. y_diag[16,8] = M[16,32] @ X_dt[32,8]
        float y_diag[4] = {};
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            int mr = wm_y + (lane & 15);
            int mc = (ks * 2 + (lane >> 4)) ^ ((mr >> 1) & 3);
            uint4 a_m = ld_x4(&s_M[mr][mc]);
            int xr = ks * 16 + (lane & 7) + ((lane & 8) ? 8 : 0);
            int xc = (wn_y >> 3) ^ ((xr >> 1) & 3);
            uint2 b_x = ld_x2t(&s_Xdt[xr][xc]);
            mma_bf16_16816(y_diag, a_m, b_x);
        }

        // Write output Y[t, p] = exp(logA[t]) * y_off + y_diag + D * X[t, p]
        {
            int r0 = wm_y + gg;
            int r1 = r0 + 8;
            int col = wn_y + 2 * tt;
            if (r0 < tb) {
                float e0 = s_exp_t[r0];
                float x0 = bf16_to_f32(s_X[r0][col]);
                float x1 = bf16_to_f32(s_X[r0][col + 1]);
                *reinterpret_cast<B2*>(out + (size_t)(t0 + r0) * 8192 + h * 64 + p_base + col) =
                    __floats2bfloat162_rn(fmaf(e0, y_off[0], fmaf(D_val, x0, y_diag[0])),
                                          fmaf(e0, y_off[1], fmaf(D_val, x1, y_diag[1])));
            }
            if (r1 < tb) {
                float e1 = s_exp_t[r1];
                float x0 = bf16_to_f32(s_X[r1][col]);
                float x1 = bf16_to_f32(s_X[r1][col + 1]);
                *reinterpret_cast<B2*>(out + (size_t)(t0 + r1) * 8192 + h * 64 + p_base + col) =
                    __floats2bfloat162_rn(fmaf(e1, y_off[2], fmaf(D_val, x0, y_diag[2])),
                                          fmaf(e1, y_off[3], fmaf(D_val, x1, y_diag[3])));
            }
        }
        __syncthreads();

        // 5. State update: S[32, 128] = exp(logA[tb-1]) * S + X_dt[32, 32]^T @ B_tail[32, 128]
        float dec = s_chunk_decay;
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            s_acc[ni][0] *= dec; s_acc[ni][1] *= dec;
            s_acc[ni][2] *= dec; s_acc[ni][3] *= dec;
        }
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            int xr = ks * 16 + (lane & 7) + ((lane >= 16) ? 8 : 0);
            int xc = ((wm_s + ((lane & 8) ? 8 : 0)) >> 3) ^ ((xr >> 1) & 3);
            uint4 a_xt = ld_x4t(&s_Xdt[xr][xc]);
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                int br = ks * 16 + (lane & 7) + ((lane & 8) ? 8 : 0);
                int bc = ((wn_s + ni * 8) >> 3) ^ (br & 7);
                uint2 b_bt = ld_x2t(&s_B[br][bc]);
                mma_bf16_16816(s_acc[ni], a_xt, b_bt);
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        int col = wn_s + ni * 8 + 2 * tt;
        int r0 = p_base + wm_s + gg;
        int r1 = r0 + 8;
        *reinterpret_cast<float2*>(state + ((size_t)h * 64 + r0) * 128 + col) = make_float2(s_acc[ni][0], s_acc[ni][1]);
        *reinterpret_cast<float2*>(state + ((size_t)h * 64 + r1) * 128 + col) = make_float2(s_acc[ni][2], s_acc[ni][3]);
    }
}

// Vectorized 4x-BF16 causal depthwise Conv1d (K=4, WITH bias) + SiLU for Mamba-2 prefill/decode.
// Grid: (ceil_div(conv_dim / 4, 256), 1, 1), Block: (256, 1, 1)
KERNEL nemotron35_mamba2_conv1d_silu_fast_kernel(
    const B* __restrict__ in_proj,
    const B* __restrict__ weight,    // [conv_dim, 4]
    const B* __restrict__ bias,      // [conv_dim]
    B* __restrict__ conv_state,      // [3, conv_dim]
    B* __restrict__ xbc_out,         // [T, conv_dim]
    int T,
    int conv_dim,
    int in_proj_stride,
    int xbc_offset
) {
    int c4 = blockIdx.x * blockDim.x + threadIdx.x;
    int c = c4 << 2;
    if (c >= conv_dim) return;

    auto silu_fast = [](float x) -> float {
        float ex;
        asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(ex) : "f"(-x * 1.4426950408889634f));
        return x / (1.0f + ex);
    };

    float w0[4], w1[4], w2[4], w3[4], b[4], s0[4], s1[4], s2[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const B* wp = weight + (size_t)(c + i) * 4;
        float2 wa = __bfloat1622float2(*reinterpret_cast<const B2*>(wp));
        float2 wb = __bfloat1622float2(*reinterpret_cast<const B2*>(wp + 2));
        w0[i] = wa.x; w1[i] = wa.y; w2[i] = wb.x; w3[i] = wb.y;
    }
    int first = blockIdx.y * 64;
    int end = (gridDim.y == 1) ? T : min(T, first + 64);
    if (first >= end) return;

    auto ld4 = [&](const B* p, float dst[4]) {
        uint2 u = *reinterpret_cast<const uint2*>(p);
        const B2* bp = reinterpret_cast<const B2*>(&u);
        float2 fa = __bfloat1622float2(bp[0]), fb = __bfloat1622float2(bp[1]);
        dst[0] = fa.x; dst[1] = fa.y; dst[2] = fb.x; dst[3] = fb.y;
    };
    {
        ld4(bias + c, b);
        if (first > 0) {
            ld4(in_proj + (size_t)(first - 3) * in_proj_stride + xbc_offset + c, s0);
            ld4(in_proj + (size_t)(first - 2) * in_proj_stride + xbc_offset + c, s1);
            ld4(in_proj + (size_t)(first - 1) * in_proj_stride + xbc_offset + c, s2);
        } else {
            ld4(conv_state + (size_t)0 * conv_dim + c, s0);
            ld4(conv_state + (size_t)1 * conv_dim + c, s1);
            ld4(conv_state + (size_t)2 * conv_dim + c, s2);
        }
    }

    for (int t = first; t < end; ++t) {
        uint2 raw = *reinterpret_cast<const uint2*>(in_proj + (size_t)t * in_proj_stride + xbc_offset + c);
        const B2* rp = reinterpret_cast<const B2*>(&raw);
        float2 ra = __bfloat1622float2(rp[0]);
        float2 rb = __bfloat1622float2(rp[1]);
        float cur[4] = {ra.x, ra.y, rb.x, rb.y};
        float outv[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float acc = fmaf(w0[i], s0[i], fmaf(w1[i], s1[i], fmaf(w2[i], s2[i], fmaf(w3[i], cur[i], b[i]))));
            outv[i] = silu_fast(acc);
            s0[i] = s1[i];
            s1[i] = s2[i];
            s2[i] = cur[i];
        }
        B* dst = xbc_out + (size_t)t * conv_dim + c;
        *reinterpret_cast<B2*>(dst)     = __floats2bfloat162_rn(outv[0], outv[1]);
        *reinterpret_cast<B2*>(dst + 2) = __floats2bfloat162_rn(outv[2], outv[3]);
    }
    if (first == 0) {
        auto st_row = [&](int r, const float v[4]) {
            B* dst = conv_state + (size_t)r * conv_dim + c;
            *reinterpret_cast<B2*>(dst)     = __floats2bfloat162_rn(v[0], v[1]);
            *reinterpret_cast<B2*>(dst + 2) = __floats2bfloat162_rn(v[2], v[3]);
        };
        if (end == T) {
            st_row(0, s0);
            st_row(1, s1);
            st_row(2, s2);
        } else {
            float t0v[4], t1v[4], t2v[4];
            ld4(in_proj + (size_t)(T - 3) * in_proj_stride + xbc_offset + c, t0v);
            ld4(in_proj + (size_t)(T - 2) * in_proj_stride + xbc_offset + c, t1v);
            ld4(in_proj + (size_t)(T - 1) * in_proj_stride + xbc_offset + c, t2v);
            st_row(0, t0v);
            st_row(1, t1v);
            st_row(2, t2v);
        }
    }
}

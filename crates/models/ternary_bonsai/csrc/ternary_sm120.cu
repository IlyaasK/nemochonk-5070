// Ternary-Bonsai-2.5-27B (Qwen3.8-27B PTQ1_0 + Hadamard-1024 + Q4_0 MTP)
// Blackwell sm_120a CUDA Kernels (Hillclimb Round 2: Unified OMMA.SF Decode/Verify/Prefill).
//
// Compiled with: nvcc -O3 -arch=sm_120a -cubin (strictly NO --use_fast_math).
// Every kernel is verified STACK:0, 0 bytes spill stores, 0 bytes spill loads.

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

#define DEV static __device__ __forceinline__
#define KERNEL extern "C" __global__

// Fixed global activation scale for FWHT_1024 -> NVFP4 (UE4M3 block scales).
// FWHT_1024 spreads outliers across 1024 dims; 0.125f (inv=8.0f) maps peaks in
// [0.012, 336.0] directly into normal UE4M3 [0.015625, 448.0] (and subnormals
// down to 0.0015), eliminating a full intermediate BF16 DRAM roundtrip + 2nd pass!
static constexpr float NVFP4_GLOBAL_SCALE     = 0.125f;
static constexpr float NVFP4_INV_GLOBAL_SCALE = 8.0f;

// ============================================================================
// Common conversions & warp utilities
// ============================================================================

DEV float bf16_to_f32(__nv_bfloat16 v) { return __bfloat162float(v); }
DEV __nv_bfloat16 f32_to_bf16(float v) { return __float2bfloat16(v); }

DEV int dp4a_u8_s8(uint32_t a, uint32_t b, int c) {
    int out;
    asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(out) : "r"(a), "r"(b), "r"(c));
    return out;
}

DEV float f16_bits_to_f32(uint16_t bits) {
    float x;
    asm("cvt.f32.f16 %0, %1;" : "=f"(x) : "h"(bits));
    return x;
}

DEV float warp_sum_f32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

DEV float silu_f32(float x) { return x / (1.0f + expf(-x)); }
DEV float sigmoid_f32(float x) { return 1.0f / (1.0f + expf(-x)); }
DEV float softplus_f32(float x) { return (x > 20.0f) ? x : log1pf(expf(x)); }

DEV uint32_t ld_stream_u32(const uint32_t* p) {
    uint32_t v;
    asm("ld.global.cs.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}

DEV void mma_bf16_m16n8k16(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                           uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

DEV void omma_sf_m16n8k64(float* d, uint4 a, uint2 b, uint32_t sa, uint32_t sb) {
    asm("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%12,%12},{%11},{%12,%12};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y), "r"(sa), "r"(sb), "h"((uint16_t)0));
}

// ============================================================================
// PTQ1_0 (GGML type 143, 128 weights = 28 bytes = 7 x uint32_t) bit unpacking
// ============================================================================

DEV void ptq1_0_unpack4_trits5(uint32_t P, uint32_t d[5]) {
    uint32_t vlo = __byte_perm(P, 0u, 0x4140u);
    uint32_t vhi = __byte_perm(P, 0u, 0x4342u);
    uint32_t f1 = __byte_perm(vlo * 3u,   vhi * 3u,   0x7531u);
    uint32_t f2 = __byte_perm(vlo * 9u,   vhi * 9u,   0x7531u);
    uint32_t f3 = __byte_perm(vlo * 27u,  vhi * 27u,  0x7531u);
    uint32_t f4 = __byte_perm(vlo * 81u,  vhi * 81u,  0x7531u);
    uint32_t f5 = __byte_perm(vlo * 243u, vhi * 243u, 0x7531u);
    d[0] = f1;
    d[1] = f2 - 3u * f1;
    d[2] = f3 - 3u * f2;
    d[3] = f4 - 3u * f3;
    d[4] = f5 - 3u * f4;
}

DEV void ptq1_0_unpack_qh(uint32_t w6, uint32_t& d01, uint32_t& d23) {
    uint32_t qv = __byte_perm(w6, 0u, 0x4140u);
    uint32_t f12 = __byte_perm(qv * 3u,  qv * 9u,  0x7531u);
    uint32_t f34 = __byte_perm(qv * 27u, qv * 81u, 0x7531u);
    uint32_t prev01 = __byte_perm(0u, f12, 0x5400u);
    uint32_t prev23 = __byte_perm(f12, f34, 0x5432u);
    d01 = f12 - 3u * prev01;
    d23 = f34 - 3u * prev23;
}

// Fast exact conversion of 4 ternary digits in {0, 1, 2} -> e2m1 nibbles {0xA (-1), 0x0 (0), 0x2 (+1)}.
// Bit 1 (0x2): (~D) & 1.  Bit 3 (0x8): (~D) & (~D >> 1) & 1.  Compiles to LOP3!
DEV uint32_t digits4_to_e2m1_lo16(uint32_t D) {
    uint32_t notD = ~D;
    uint32_t b1 = notD & 0x01010101u;
    uint32_t b3 = b1 & (notD >> 1);
    uint32_t nibs = (b1 << 1) | (b3 << 3);
    return (nibs & 0x000F000Fu) | ((nibs >> 4) & 0x00F000F0u);
}

DEV uint32_t digits8_to_e2m1_u32(uint32_t d_lo4, uint32_t d_hi4) {
    uint32_t p0 = digits4_to_e2m1_lo16(d_lo4);
    uint32_t p1 = digits4_to_e2m1_lo16(d_hi4);
    return __byte_perm(p0, p1, 0x6420u);
}

DEV void ptq1_0_unpack8_to_5_e2m1(uint32_t p0, uint32_t p1, uint32_t out[5]) {
    uint32_t a[5], b[5];
    ptq1_0_unpack4_trits5(p0, a);
    ptq1_0_unpack4_trits5(p1, b);
#pragma unroll
    for (int n = 0; n < 5; ++n) {
        out[n] = digits8_to_e2m1_u32(a[n], b[n]);
    }
}

// Divergence-free, shuffle-free direct-to-SMEM PTQ1_0 block unpack (0 spills, works with padded stride 17!).
template <bool STREAM_L2>
DEV void ptq1_0_block_to_smem_e2m1(const uint32_t* bp, uint32_t* dst, float& d_w) {
    uint32_t w0 = STREAM_L2 ? ld_stream_u32(bp + 0) : bp[0];
    uint32_t w1 = STREAM_L2 ? ld_stream_u32(bp + 1) : bp[1];
    uint32_t w2 = STREAM_L2 ? ld_stream_u32(bp + 2) : bp[2];
    uint32_t w3 = STREAM_L2 ? ld_stream_u32(bp + 3) : bp[3];
    uint32_t w4 = STREAM_L2 ? ld_stream_u32(bp + 4) : bp[4];
    uint32_t w5 = STREAM_L2 ? ld_stream_u32(bp + 5) : bp[5];
    uint32_t w6 = STREAM_L2 ? ld_stream_u32(bp + 6) : bp[6];

    uint32_t u[5];
    ptq1_0_unpack8_to_5_e2m1(w0, w1, u);
    dst[0] = u[0]; dst[2] = u[1]; dst[4] = u[2]; dst[6] = u[3]; dst[8] = u[4];
    ptq1_0_unpack8_to_5_e2m1(w2, w3, u);
    dst[1] = u[0]; dst[3] = u[1]; dst[5] = u[2]; dst[7] = u[3]; dst[9] = u[4];
    ptq1_0_unpack8_to_5_e2m1(w4, w5, u);
    dst[10] = u[0]; dst[11] = u[1]; dst[12] = u[2]; dst[13] = u[3]; dst[14] = u[4];
    uint32_t qh01, qh23;
    ptq1_0_unpack_qh(w6, qh01, qh23);
    dst[15] = digits8_to_e2m1_u32(qh01, qh23);
    d_w = f16_bits_to_f32((uint16_t)(w6 >> 16));
}

// ============================================================================
// Blockwise Normalized Sylvester FWHT-1024 (256 threads/CTA, 4 KiB SMEM)
// ============================================================================

DEV void cta_fwht_1024_to_smem(float r[4], float sm[1024], int tid) {
    {
        float a0 = r[0] + r[1], a1 = r[0] - r[1];
        float a2 = r[2] + r[3], a3 = r[2] - r[3];
        r[0] = a0 + a2; r[2] = a0 - a2;
        r[1] = a1 + a3; r[3] = a1 - a3;
    }
    int lane = tid & 31;
#pragma unroll
    for (int mask = 1; mask < 32; mask <<= 1) {
        float sgn = (lane & mask) ? -1.0f : 1.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float other = __shfl_xor_sync(0xffffffffu, r[j], mask);
            r[j] = fmaf(sgn, r[j], other);
        }
    }
    sm[tid * 4 + 0] = r[0];
    sm[tid * 4 + 1] = r[1];
    sm[tid * 4 + 2] = r[2];
    sm[tid * 4 + 3] = r[3];
    __syncthreads();

    if (tid < 128) {
        float v0 = sm[0 * 128 + tid], v1 = sm[1 * 128 + tid];
        float v2 = sm[2 * 128 + tid], v3 = sm[3 * 128 + tid];
        float v4 = sm[4 * 128 + tid], v5 = sm[5 * 128 + tid];
        float v6 = sm[6 * 128 + tid], v7 = sm[7 * 128 + tid];

        float t0 = v0 + v1, t1 = v0 - v1;
        float t2 = v2 + v3, t3 = v2 - v3;
        float t4 = v4 + v5, t5 = v4 - v5;
        float t6 = v6 + v7, t7 = v6 - v7;

        float u0 = t0 + t2, u2 = t0 - t2;
        float u1 = t1 + t3, u3 = t1 - t3;
        float u4 = t4 + t6, u6 = t4 - t6;
        float u5 = t5 + t7, u7 = t5 - t7;

        const float scale = 0.03125f;
        sm[0 * 128 + tid] = (u0 + u4) * scale;
        sm[4 * 128 + tid] = (u0 - u4) * scale;
        sm[1 * 128 + tid] = (u1 + u5) * scale;
        sm[5 * 128 + tid] = (u1 - u5) * scale;
        sm[2 * 128 + tid] = (u2 + u6) * scale;
        sm[6 * 128 + tid] = (u2 - u6) * scale;
        sm[3 * 128 + tid] = (u3 + u7) * scale;
        sm[7 * 128 + tid] = (u3 - u7) * scale;
    }
    __syncthreads();
}

DEV float e4m3_to_f32(uint8_t s) {
    __nv_fp8_e4m3 f;
    f.__x = s;
    return float(f);
}

// Quantize 1024 floats in sm[1024] into 64 NVFP4 groups (each 16 elems -> uint2 codes + uint8 e4m3 scale).
// 256 threads: 64 groups x 4 threads/group (each thread holds 4 floats, warp-shuffle across 4 lanes!).
DEV void smem_1024_to_nvfp4(
    const float sm[1024],
    uint8_t*    out_codes_row,
    uint8_t*    out_scales_row,
    int         chunk,
    int         tid
) {
    int g_local = tid >> 2;  // 0..63
    int glane   = tid & 3;   // 0..3
    int off = g_local * 16 + glane * 4;

    float v0 = sm[off + 0] * NVFP4_INV_GLOBAL_SCALE;
    float v1 = sm[off + 1] * NVFP4_INV_GLOBAL_SCALE;
    float v2 = sm[off + 2] * NVFP4_INV_GLOBAL_SCALE;
    float v3 = sm[off + 3] * NVFP4_INV_GLOBAL_SCALE;

    float peak = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, 1));
    peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, 2));

    uint8_t sc = __nv_cvt_float_to_fp8(peak * (1.0f / 6.0f), __NV_SATFINITE, __NV_E4M3);
    uint16_t pack4 = 0u;
    if (sc != 0u) {
        float inv_sc = 1.0f / e4m3_to_f32(sc);
        v0 *= inv_sc; v1 *= inv_sc; v2 *= inv_sc; v3 *= inv_sc;
        asm("{ .reg .b8 a,b;\n"
            "cvt.rn.satfinite.e2m1x2.f32 a,%2,%1;\n"
            "cvt.rn.satfinite.e2m1x2.f32 b,%4,%3;\n"
            "mov.b16 %0,{a,b}; }"
            : "=h"(pack4)
            : "f"(v0), "f"(v1), "f"(v2), "f"(v3));
    }

    int g_global = chunk * 64 + g_local;
    reinterpret_cast<uint16_t*>(out_codes_row)[g_global * 4 + glane] = pack4;
    if (glane == 0) {
        out_scales_row[g_global] = sc;
    }
}

// ============================================================================
// 1. PTQ1_0 Inverse-Hadamard Embedding Lookup (token_embd.weight)
// ============================================================================

KERNEL void bonsai_embed_ptq1_0_kernel(
    const uint32_t* __restrict__ token_ids,
    const uint32_t* __restrict__ emb_ptq1_0,
    const int8_t*   __restrict__ signs,
    __nv_bfloat16*  __restrict__ out_bf16,
    int K
) {
    __shared__ float sm[1024];
    int chunk = blockIdx.x;
    int row = blockIdx.y;
    int tid = threadIdx.x;

    uint32_t tok = token_ids[row];
    int blocks_per_row = K >> 7;
    const uint32_t* row_ptr = emb_ptq1_0 + (size_t)tok * (size_t)blocks_per_row * 7u;

    int b_local = tid >> 5;
    int sub = tid & 31;
    const uint32_t* blk = row_ptr + (size_t)(chunk * 8 + b_local) * 7u;
    float d_w = f16_bits_to_f32((uint16_t)(blk[6] >> 16));

    uint32_t dq = 0u;
    if (sub < 20) {
        uint32_t digits[5];
        ptq1_0_unpack4_trits5(blk[sub & 3], digits);
        dq = digits[sub >> 2];
    } else if (sub < 30) {
        int loc = sub - 20;
        uint32_t digits[5];
        ptq1_0_unpack4_trits5(blk[4 + (loc & 1)], digits);
        dq = digits[loc >> 1];
    } else {
        uint32_t d01, d23;
        ptq1_0_unpack_qh(blk[6], d01, d23);
        dq = (sub == 30) ? d01 : d23;
    }

    float r[4];
    r[0] = (float)((int)(dq & 0xFFu) - 1) * d_w;
    r[1] = (float)((int)((dq >> 8) & 0xFFu) - 1) * d_w;
    r[2] = (float)((int)((dq >> 16) & 0xFFu) - 1) * d_w;
    r[3] = (float)((int)((dq >> 24) & 0xFFu) - 1) * d_w;

    cta_fwht_1024_to_smem(r, sm, tid);

    int base = chunk * 1024 + tid * 4;
    float s0 = (float)signs[base + 0];
    float s1 = (float)signs[base + 1];
    float s2 = (float)signs[base + 2];
    float s3 = (float)signs[base + 3];

    __nv_bfloat16* dst = out_bf16 + (size_t)row * K + base;
    *reinterpret_cast<__nv_bfloat162*>(dst + 0) = __floats2bfloat162_rn(sm[tid * 4 + 0] * s0, sm[tid * 4 + 1] * s1);
    *reinterpret_cast<__nv_bfloat162*>(dst + 2) = __floats2bfloat162_rn(sm[tid * 4 + 2] * s2, sm[tid * 4 + 3] * s3);
}

// ============================================================================
// 2. Fused 1-Pass Forward Hadamard-1024 -> NVFP4 (+ Fused SwiGLU & Q8_1)
// ============================================================================

struct BonsaiQ8Block {
    int8_t  qs[32];  // 32 bytes (8 x uint32_t)
    float   d;       // 4 bytes
    int32_t isum;    // 4 bytes = sum_{i=0..31} qs[i]
}; // 40 bytes per 32 elems

DEV int gdn_v_perm_src(int pos_out) {
    int head_out = pos_out >> 7;
    int d = pos_out & 127;
    int k = head_out / 3;
    int r = head_out - k * 3;
    return ((r * 16 + k) << 7) | d;
}

// Fused 1-pass: BF16 -> (optional gdn_v_perm) -> *signs -> FWHT_1024 -> NVFP4 (codes + UE4M3 scales)!
// Grid: (K / 1024, M, 1), Block: (256, 1, 1)
KERNEL void bonsai_fwht1024_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    const int8_t*        __restrict__ signs,
    uint8_t*             __restrict__ out_codes,  // [M, K/2]
    uint8_t*             __restrict__ out_scales, // [M, K/16]
    int K,
    int gdn_v_perm
) {
    __shared__ float sm[1024];
    int chunk = blockIdx.x;
    int row = blockIdx.y;
    int tid = threadIdx.x;

    const __nv_bfloat16* xr = x_bf16 + (size_t)row * K;
    int base = chunk * 1024 + tid * 4;
    int src0 = gdn_v_perm ? gdn_v_perm_src(base) : base;
    float2 lo = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(xr + src0));
    float2 hi = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(xr + src0 + 2));
    float r[4];
    r[0] = lo.x * (float)signs[base + 0];
    r[1] = lo.y * (float)signs[base + 1];
    r[2] = hi.x * (float)signs[base + 2];
    r[3] = hi.y * (float)signs[base + 3];

    cta_fwht_1024_to_smem(r, sm, tid);

    smem_1024_to_nvfp4(
        sm,
        out_codes + (size_t)row * (K >> 1),
        out_scales + (size_t)row * (K >> 4),
        chunk,
        tid
    );
}

// Fused 1-pass: SwiGLU(gate, up) -> *signs -> FWHT_1024 -> NVFP4!
// Eliminates ffn_mid DRAM write + read (64 layers x 17408 x 2 B x 2!) + 64 launches!
// Grid: (K / 1024, M, 1), Block: (256, 1, 1)
KERNEL void bonsai_swiglu_fwht1024_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ gate_bf16,
    const __nv_bfloat16* __restrict__ up_bf16,
    const int8_t*        __restrict__ signs,
    uint8_t*             __restrict__ out_codes,
    uint8_t*             __restrict__ out_scales,
    int K
) {
    __shared__ float sm[1024];
    int chunk = blockIdx.x;
    int row = blockIdx.y;
    int tid = threadIdx.x;

    int base = chunk * 1024 + tid * 4;
    const __nv_bfloat16* gp = gate_bf16 + (size_t)row * K + base;
    const __nv_bfloat16* up = up_bf16   + (size_t)row * K + base;
    float2 g0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(gp));
    float2 g1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(gp + 2));
    float2 u0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(up));
    float2 u1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(up + 2));

    float r[4];
    r[0] = silu_f32(g0.x) * u0.x * (float)signs[base + 0];
    r[1] = silu_f32(g0.y) * u0.y * (float)signs[base + 1];
    r[2] = silu_f32(g1.x) * u1.x * (float)signs[base + 2];
    r[3] = silu_f32(g1.y) * u1.y * (float)signs[base + 3];

    cta_fwht_1024_to_smem(r, sm, tid);

    smem_1024_to_nvfp4(
        sm,
        out_codes + (size_t)row * (K >> 1),
        out_scales + (size_t)row * (K >> 4),
        chunk,
        tid
    );
}

KERNEL void bonsai_fwht1024_q8_1_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    const int8_t*        __restrict__ signs,
    BonsaiQ8Block*       __restrict__ out_q8,
    int K,
    int gdn_v_perm
) {
    __shared__ float sm[1024];
    int chunk = blockIdx.x;
    int row = blockIdx.y;
    int tid = threadIdx.x;

    const __nv_bfloat16* xr = x_bf16 + (size_t)row * K;
    int base = chunk * 1024 + tid * 4;
    float r[4];
    int src0 = gdn_v_perm ? gdn_v_perm_src(base) : base;
    float2 lo = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(xr + src0));
    float2 hi = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(xr + src0 + 2));
    r[0] = lo.x * (float)signs[base + 0];
    r[1] = lo.y * (float)signs[base + 1];
    r[2] = hi.x * (float)signs[base + 2];
    r[3] = hi.y * (float)signs[base + 3];

    cta_fwht_1024_to_smem(r, sm, tid);

    int sub_blk = tid >> 3;
    int sub_lane = tid & 7;
    int sm_off = sub_blk * 32 + sub_lane * 4;
    float v0 = sm[sm_off + 0], v1 = sm[sm_off + 1], v2 = sm[sm_off + 2], v3 = sm[sm_off + 3];
    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));

    float d = amax * (1.0f / 127.0f);
    float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q0 = __float2int_rn(v0 * inv_d);
    int q1 = __float2int_rn(v1 * inv_d);
    int q2 = __float2int_rn(v2 * inv_d);
    int q3 = __float2int_rn(v3 * inv_d);
    int psum = q0 + q1 + q2 + q3;
    psum += __shfl_xor_sync(0xffffffffu, psum, 1);
    psum += __shfl_xor_sync(0xffffffffu, psum, 2);
    psum += __shfl_xor_sync(0xffffffffu, psum, 4);

    BonsaiQ8Block* dst = out_q8 + (size_t)row * (K >> 5) + chunk * 32 + sub_blk;
    uint32_t packed = ((uint32_t)(uint8_t)(int8_t)q0) |
                      ((uint32_t)(uint8_t)(int8_t)q1 << 8) |
                      ((uint32_t)(uint8_t)(int8_t)q2 << 16) |
                      ((uint32_t)(uint8_t)(int8_t)q3 << 24);
    reinterpret_cast<uint32_t*>(dst->qs)[sub_lane] = packed;
    if (sub_lane == 0) {
        dst->d = d;
        dst->isum = psum;
    }
}

// Primal BF16 -> Q8_1 quantization (for MTP blk.64 Q4_0 dp4a GEMV!)
KERNEL void bonsai_quantize_bf16_to_q8_1_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    BonsaiQ8Block*       __restrict__ out_q8,
    int K
) {
    int chunk = blockIdx.x;
    int row = blockIdx.y;
    int tid = threadIdx.x;
    int sub_blk = tid >> 3;
    int sub_lane = tid & 7;
    int base = chunk * 1024 + sub_blk * 32 + sub_lane * 4;
    const __nv_bfloat16* xr = x_bf16 + (size_t)row * K + base;

    float2 lo = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(xr));
    float2 hi = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(xr + 2));
    float amax = fmaxf(fmaxf(fabsf(lo.x), fabsf(lo.y)), fmaxf(fabsf(hi.x), fabsf(hi.y)));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));

    float d = amax * (1.0f / 127.0f);
    float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q0 = __float2int_rn(lo.x * inv_d);
    int q1 = __float2int_rn(lo.y * inv_d);
    int q2 = __float2int_rn(hi.x * inv_d);
    int q3 = __float2int_rn(hi.y * inv_d);
    int psum = q0 + q1 + q2 + q3;
    psum += __shfl_xor_sync(0xffffffffu, psum, 1);
    psum += __shfl_xor_sync(0xffffffffu, psum, 2);
    psum += __shfl_xor_sync(0xffffffffu, psum, 4);

    BonsaiQ8Block* dst = out_q8 + (size_t)row * (K >> 5) + chunk * 32 + sub_blk;
    uint32_t packed = ((uint32_t)(uint8_t)(int8_t)q0) |
                      ((uint32_t)(uint8_t)(int8_t)q1 << 8) |
                      ((uint32_t)(uint8_t)(int8_t)q2 << 16) |
                      ((uint32_t)(uint8_t)(int8_t)q3 << 24);
    reinterpret_cast<uint32_t*>(dst->qs)[sub_lane] = packed;
    if (sub_lane == 0) {
        dst->d = d;
        dst->isum = psum;
    }
}

// Fused 1-pass: (optional h += sub_out) -> RMSNorm(F32w) -> *signs -> FWHT_1024 -> NVFP4!
// Eliminates 128+ launches & 256+ full-hidden DRAM passes per decode step!
// Grid: (M, 1, 1), Block: (256, 1, 1)  (D must be a multiple of 1024, e.g. 5120 = 5 chunks)
KERNEL void bonsai_add_rmsnorm_fwht1024_nvfp4_kernel(
    __nv_bfloat16*       __restrict__ h_io,       // [M, D] updated in-place if sub_in != null
    const __nv_bfloat16* __restrict__ sub_in,     // optional [M, D] residual delta (null = rmsnorm only!)
    const float*         __restrict__ w_f32,      // [D]
    const int8_t*        __restrict__ signs,      // [D]
    uint8_t*             __restrict__ out_codes,  // [M, D/2]
    uint8_t*             __restrict__ out_scales, // [M, D/16]
    int D,
    float eps
) {
    __shared__ float sm[1024];
    __shared__ float sm_red[8];

    int row = blockIdx.x;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;

    __nv_bfloat16* hr = h_io + (size_t)row * D;
    const __nv_bfloat16* sr = sub_in ? (sub_in + (size_t)row * D) : nullptr;

    // Pass 1: optional in-place residual add + RMS sum-of-squares
    float sq = 0.0f;
    for (int i = tid * 4; i < D; i += 1024) {
        float2 h0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(hr + i));
        float2 h1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(hr + i + 2));
        if (sr) {
            float2 s0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(sr + i));
            float2 s1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(sr + i + 2));
            __nv_bfloat162 b0 = __floats2bfloat162_rn(h0.x + s0.x, h0.y + s0.y);
            __nv_bfloat162 b1 = __floats2bfloat162_rn(h1.x + s1.x, h1.y + s1.y);
            *reinterpret_cast<__nv_bfloat162*>(hr + i)     = b0;
            *reinterpret_cast<__nv_bfloat162*>(hr + i + 2) = b1;
            h0 = __bfloat1622float2(b0);
            h1 = __bfloat1622float2(b1);
        }
        sq = fmaf(h0.x, h0.x, fmaf(h0.y, h0.y, fmaf(h1.x, h1.x, fmaf(h1.y, h1.y, sq))));
    }
    sq = warp_sum_f32(sq);
    if (lane == 0) sm_red[wid] = sq;
    __syncthreads();
    if (wid == 0) {
        float acc = (lane < 8) ? sm_red[lane] : 0.0f;
        acc = warp_sum_f32(acc);
        if (lane == 0) sm_red[0] = rsqrtf(acc / (float)D + eps);
    }
    __syncthreads();
    float inv = sm_red[0];

    // Pass 2: chunked FWHT_1024 -> NVFP4 (hr is 100% hot in L1!)
    int n_chunks = D >> 10;
    uint8_t* cdst = out_codes + (size_t)row * (D >> 1);
    uint8_t* sdst = out_scales + (size_t)row * (D >> 4);
    for (int chunk = 0; chunk < n_chunks; ++chunk) {
        int base = chunk * 1024 + tid * 4;
        float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(hr + base));
        float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(hr + base + 2));
        float4 wv = *reinterpret_cast<const float4*>(w_f32 + base);
        float r[4];
        r[0] = x0.x * inv * wv.x * (float)signs[base + 0];
        r[1] = x0.y * inv * wv.y * (float)signs[base + 1];
        r[2] = x1.x * inv * wv.z * (float)signs[base + 2];
        r[3] = x1.y * inv * wv.w * (float)signs[base + 3];

        cta_fwht_1024_to_smem(r, sm, tid);
        smem_1024_to_nvfp4(sm, cdst, sdst, chunk, tid);
        __syncthreads();
    }
}

// ============================================================================
// 3. PTQ1_0 Bank-Conflict-Free 224B-Coalesced OMMA.SF Decode/Verify GEMV (M = 1..8)
//    - sm_w[8][17][17] (gcd(17,32)=1, gcd(289,32)=1 -> ZERO SMEM bank conflicts on BOTH R & W!)
//    - 8 CTAs/SM (32 warps/SM, 11.8 KiB SMEM, REG <= 56, STACK:0!)
//    - 224B contiguous coalesced reads/row, ZERO warp divergence, ZERO unpack shuffles!
//    Grid: (ceil_div(N, 16), 1, 1), Block: (128, 1, 1)
// ============================================================================

KERNEL __launch_bounds__(128, 8)
void bonsai_ptq1_0_decode_ommasf_kernel(
    const uint32_t* __restrict__ w_ptq,    // [N, (K/128)*7]
    const uint32_t* __restrict__ x_codes,  // [M, K/8]
    const uint32_t* __restrict__ x_scales, // [M, K/64]
    void*           __restrict__ y_out,    // [M, N] BF16 or F32
    int M,
    int N,
    int K,
    int out_f32
) {
    // 8 * 17 * 17 * 4 = 9,248 B (0 bank conflicts on BOTH write and read!) + 512 B + 2 KiB = 11.8 KiB!
    __shared__ uint32_t sm_w[8][17][17];
    __shared__ float    sm_dw[8][16];
    __shared__ float    sm_red[4][32][4];

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int group = lane >> 2;
    int t = lane & 3;

    int n_base = blockIdx.x * 16;
    int n_blk = K >> 7;
    int x_u32_stride = K >> 3;
    int x_sf_stride = K >> 6;

    int load_r = tid >> 3; // 0..15
    int load_b = tid & 7;  // 0..7
    const uint32_t* w_load_row = w_ptq + (size_t)min(n_base + load_r, N - 1) * (size_t)n_blk * 7u;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const uint32_t sa_one = 0x38383838u;
    bool valid_tok = (group < M);
    const uint32_t* x_c_base = valid_tok ? (x_codes + (size_t)group * x_u32_stride + t) : nullptr;
    const uint32_t* x_s_base = valid_tok ? (x_scales + (size_t)group * x_sf_stride) : nullptr;

#pragma unroll 1
    for (int b0 = 0; b0 < n_blk; b0 += 8) {
        float dw;
        ptq1_0_block_to_smem_e2m1<false>(w_load_row + (size_t)(b0 + load_b) * 7u, sm_w[load_b][load_r], dw);
        sm_dw[load_b][load_r] = dw;
        __syncthreads();

#pragma unroll
        for (int bi = 0; bi < 2; ++bi) {
            int lb = wid * 2 + bi;
            int kb = b0 + lb;
            const uint32_t* wlo = sm_w[lb][group];
            const uint32_t* whi = sm_w[lb][group + 8];
            uint4 a_k0 = make_uint4(wlo[t],      whi[t],      wlo[4 + t],  whi[4 + t]);
            uint4 a_k1 = make_uint4(wlo[8 + t],  whi[8 + t],  wlo[12 + t], whi[12 + t]);
            float d_lo = sm_dw[lb][group];
            float d_hi = sm_dw[lb][group + 8];

            uint2 b_k0 = make_uint2(0u, 0u);
            uint2 b_k1 = make_uint2(0u, 0u);
            uint32_t sb0 = 0u, sb1 = 0u;
            if (valid_tok) {
                const uint32_t* xp = x_c_base + kb * 16;
                b_k0 = make_uint2(xp[0], xp[4]);
                b_k1 = make_uint2(xp[8], xp[12]);
                sb0 = x_s_base[kb * 2];
                sb1 = x_s_base[kb * 2 + 1];
            }

            float blk_d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            omma_sf_m16n8k64(blk_d, a_k0, b_k0, sa_one, sb0);
            omma_sf_m16n8k64(blk_d, a_k1, b_k1, sa_one, sb1);

            acc[0] = fmaf(d_lo, blk_d[0], acc[0]);
            acc[1] = fmaf(d_lo, blk_d[1], acc[1]);
            acc[2] = fmaf(d_hi, blk_d[2], acc[2]);
            acc[3] = fmaf(d_hi, blk_d[3], acc[3]);
        }
        __syncthreads();
    }

    sm_red[wid][lane][0] = acc[0];
    sm_red[wid][lane][1] = acc[1];
    sm_red[wid][lane][2] = acc[2];
    sm_red[wid][lane][3] = acc[3];
    __syncthreads();

    if (wid == 0) {
        float v0 = (sm_red[0][lane][0] + sm_red[1][lane][0] + sm_red[2][lane][0] + sm_red[3][lane][0]) * NVFP4_GLOBAL_SCALE;
        float v1 = (sm_red[0][lane][1] + sm_red[1][lane][1] + sm_red[2][lane][1] + sm_red[3][lane][1]) * NVFP4_GLOBAL_SCALE;
        float v2 = (sm_red[0][lane][2] + sm_red[1][lane][2] + sm_red[2][lane][2] + sm_red[3][lane][2]) * NVFP4_GLOBAL_SCALE;
        float v3 = (sm_red[0][lane][3] + sm_red[1][lane][3] + sm_red[2][lane][3] + sm_red[3][lane][3]) * NVFP4_GLOBAL_SCALE;

        int n_lo = n_base + group;
        int n_hi = n_lo + 8;
        int tok0 = 2 * t;
        int tok1 = tok0 + 1;
        if (n_lo < N) {
            if (tok0 < M) {
                if (out_f32) reinterpret_cast<float*>(y_out)[(size_t)tok0 * N + n_lo] = v0;
                else reinterpret_cast<__nv_bfloat16*>(y_out)[(size_t)tok0 * N + n_lo] = f32_to_bf16(v0);
            }
            if (tok1 < M) {
                if (out_f32) reinterpret_cast<float*>(y_out)[(size_t)tok1 * N + n_lo] = v1;
                else reinterpret_cast<__nv_bfloat16*>(y_out)[(size_t)tok1 * N + n_lo] = f32_to_bf16(v1);
            }
        }
        if (n_hi < N) {
            if (tok0 < M) {
                if (out_f32) reinterpret_cast<float*>(y_out)[(size_t)tok0 * N + n_hi] = v2;
                else reinterpret_cast<__nv_bfloat16*>(y_out)[(size_t)tok0 * N + n_hi] = f32_to_bf16(v2);
            }
            if (tok1 < M) {
                if (out_f32) reinterpret_cast<float*>(y_out)[(size_t)tok1 * N + n_hi] = v3;
                else reinterpret_cast<__nv_bfloat16*>(y_out)[(size_t)tok1 * N + n_hi] = f32_to_bf16(v3);
            }
        }
    }
}

// ============================================================================
// 3b. Barrier-Free Q8_1 dp4a PTQ1_0 GEMV (M = 1..6, used for Q8_1 reference check
//     and exact high-precision LM head comparison)
// ============================================================================

template <int M_COLS, bool STREAM_L2, bool OUT_F32>
DEV void ptq1_0_gemv_q8_direct_impl(
    const uint32_t*      __restrict__ w_ptq,
    const BonsaiQ8Block* __restrict__ x_q8,
    void*                __restrict__ y_out,
    int N,
    int K
) {
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int sub_row = lane >> 3;
    int k_lane = lane & 7;
    int n_row = blockIdx.x * 16 + wid * 4 + sub_row;
    if (n_row >= N) return;

    int n_blk = K >> 7;
    int x_stride = K >> 5;
    const uint32_t* w_row = w_ptq + (size_t)n_row * (size_t)n_blk * 7u;

    float acc[M_COLS];
#pragma unroll
    for (int m = 0; m < M_COLS; ++m) acc[m] = 0.0f;

    for (int b = k_lane; b < n_blk; b += 8) {
        const uint32_t* bp = w_row + (size_t)b * 7u;
        uint32_t w0 = STREAM_L2 ? ld_stream_u32(bp + 0) : bp[0];
        uint32_t w1 = STREAM_L2 ? ld_stream_u32(bp + 1) : bp[1];
        uint32_t w2 = STREAM_L2 ? ld_stream_u32(bp + 2) : bp[2];
        uint32_t w3 = STREAM_L2 ? ld_stream_u32(bp + 3) : bp[3];
        uint32_t w4 = STREAM_L2 ? ld_stream_u32(bp + 4) : bp[4];
        uint32_t w5 = STREAM_L2 ? ld_stream_u32(bp + 5) : bp[5];
        uint32_t w6 = STREAM_L2 ? ld_stream_u32(bp + 6) : bp[6];
        float d_w = f16_bits_to_f32((uint16_t)(w6 >> 16));

        int s0[M_COLS], s1[M_COLS], s2[M_COLS], s3[M_COLS];
#pragma unroll
        for (int m = 0; m < M_COLS; ++m) { s0[m] = 0; s1[m] = 0; s2[m] = 0; s3[m] = 0; }

        uint32_t ws_a[4] = {w0, w1, w2, w3};
#pragma unroll 1
        for (int j = 0; j < 4; ++j) {
            uint32_t dig[5];
            ptq1_0_unpack4_trits5(ws_a[j], dig);
#pragma unroll
            for (int m = 0; m < M_COLS; ++m) {
                const BonsaiQ8Block* xb = x_q8 + (size_t)m * x_stride + b * 4;
                const uint32_t* q0 = reinterpret_cast<const uint32_t*>(xb[0].qs);
                const uint32_t* q1 = reinterpret_cast<const uint32_t*>(xb[1].qs);
                const uint32_t* q2 = reinterpret_cast<const uint32_t*>(xb[2].qs);
                s0[m] = dp4a_u8_s8(dig[0], q0[j],     s0[m]);
                s0[m] = dp4a_u8_s8(dig[1], q0[4 + j], s0[m]);
                s1[m] = dp4a_u8_s8(dig[2], q1[j],     s1[m]);
                s1[m] = dp4a_u8_s8(dig[3], q1[4 + j], s1[m]);
                s2[m] = dp4a_u8_s8(dig[4], q2[j],     s2[m]);
            }
        }
        uint32_t ws_b[2] = {w4, w5};
#pragma unroll 1
        for (int j = 0; j < 2; ++j) {
            uint32_t dig[5];
            ptq1_0_unpack4_trits5(ws_b[j], dig);
#pragma unroll
            for (int m = 0; m < M_COLS; ++m) {
                const BonsaiQ8Block* xb = x_q8 + (size_t)m * x_stride + b * 4;
                const uint32_t* q2 = reinterpret_cast<const uint32_t*>(xb[2].qs);
                const uint32_t* q3 = reinterpret_cast<const uint32_t*>(xb[3].qs);
                s2[m] = dp4a_u8_s8(dig[0], q2[4 + j], s2[m]);
                s2[m] = dp4a_u8_s8(dig[1], q2[6 + j], s2[m]);
                s3[m] = dp4a_u8_s8(dig[2], q3[j],     s3[m]);
                s3[m] = dp4a_u8_s8(dig[3], q3[2 + j], s3[m]);
                s3[m] = dp4a_u8_s8(dig[4], q3[4 + j], s3[m]);
            }
        }
        uint32_t qh01, qh23;
        ptq1_0_unpack_qh(w6, qh01, qh23);
#pragma unroll
        for (int m = 0; m < M_COLS; ++m) {
            const BonsaiQ8Block* xb = x_q8 + (size_t)m * x_stride + b * 4;
            const uint32_t* q3 = reinterpret_cast<const uint32_t*>(xb[3].qs);
            s3[m] = dp4a_u8_s8(qh01, q3[6], s3[m]);
            s3[m] = dp4a_u8_s8(qh23, q3[7], s3[m]);
            float bsum = fmaf(xb[0].d, (float)(s0[m] - xb[0].isum),
                         fmaf(xb[1].d, (float)(s1[m] - xb[1].isum),
                         fmaf(xb[2].d, (float)(s2[m] - xb[2].isum),
                              xb[3].d * (float)(s3[m] - xb[3].isum))));
            acc[m] = fmaf(d_w, bsum, acc[m]);
        }
    }

    unsigned row_mask = 0xffu << (sub_row * 8);
#pragma unroll
    for (int m = 0; m < M_COLS; ++m) {
        float v = acc[m];
        v += __shfl_xor_sync(row_mask, v, 1);
        v += __shfl_xor_sync(row_mask, v, 2);
        v += __shfl_xor_sync(row_mask, v, 4);
        if (k_lane == 0) {
            size_t off = (size_t)m * N + n_row;
            if (OUT_F32) reinterpret_cast<float*>(y_out)[off] = v;
            else reinterpret_cast<__nv_bfloat16*>(y_out)[off] = f32_to_bf16(v);
        }
    }
}

KERNEL __launch_bounds__(128, 6)
void bonsai_ptq1_0_gemv_m1_bf16_kernel(
    const uint32_t* __restrict__ w_ptq, const BonsaiQ8Block* __restrict__ x_q8,
    __nv_bfloat16* __restrict__ y_out, int N, int K
) { ptq1_0_gemv_q8_direct_impl<1, true, false>(w_ptq, x_q8, y_out, N, K); }

KERNEL __launch_bounds__(128, 6)
void bonsai_ptq1_0_lm_head_m1_f32_kernel(
    const uint32_t* __restrict__ w_ptq, const BonsaiQ8Block* __restrict__ x_q8,
    float* __restrict__ y_out, int N, int K
) { ptq1_0_gemv_q8_direct_impl<1, true, true>(w_ptq, x_q8, y_out, N, K); }

// ============================================================================
// 4. PTQ1_0 Divergence-Free 128 N x 128 M Prefill GEMM feeding 572.4 TF OMMA.SF!
//    - 256 threads = 128 rows x 2 contiguous blocks -> ZERO divergence, ZERO shuffles!
//    - Bank-conflict-free sm_w[2][128][17] + XOR-swizzled sm_xc[2][128][16]!
//    - 2x N-interleaved OMMA.SF reusing EVERY sm_xc load across both N-tiles, STACK:0!
//    Grid: (ceil_div(N, 128), ceil_div(M, 128), 1), Block: (256, 1, 1)
// ============================================================================

KERNEL __launch_bounds__(256, 1)
void bonsai_ptq1_0_prefill_ommasf_kernel(
    const uint32_t* __restrict__ w_ptq,    // [N, (K/128)*7]
    const uint32_t* __restrict__ x_codes,  // [M, K/8]
    const uint32_t* __restrict__ x_scales, // [M, K/64]
    void*           __restrict__ y_out,    // [M, N] BF16 or F32
    int M,
    int N,
    int K,
    int out_f32
) {
    __shared__ uint32_t sm_w[2][128][17];
    __shared__ float    sm_dw[2][128];
    __shared__ uint32_t sm_xc[2][128][16];
    __shared__ uint32_t sm_xs[2][128][2];

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int group = lane >> 2;
    int t = lane & 3;

    int wn = wid & 3;
    int wm = wid >> 2;

    int n_cta = blockIdx.x * 128;
    int m_base = blockIdx.y * 128;
    int n_blk = K >> 7;
    int x_u32_stride = K >> 3;
    int x_sf_stride = K >> 6;

    int u_row = tid >> 1;
    int u_bi  = tid & 1;
    const uint32_t* w_u_row = w_ptq + (size_t)min(n_cta + u_row, N - 1) * (size_t)n_blk * 7u;

    float acc[2][8][4];
#pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            acc[ni][j][0] = 0.0f; acc[ni][j][1] = 0.0f; acc[ni][j][2] = 0.0f; acc[ni][j][3] = 0.0f;
        }
    }

    const uint32_t sa_one = 0x38383838u;
    int load_tok0 = tid >> 2;
    int load_c4   = tid & 3;

#pragma unroll 1
    for (int kb0 = 0; kb0 < n_blk; kb0 += 2) {
#pragma unroll
        for (int bi = 0; bi < 2; ++bi) {
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                int ltok = load_tok0 + c * 64;
                int gtok = m_base + ltok;
                int swiz = (load_c4 ^ (ltok & 3)) << 2;
                if (gtok < M) {
                    *reinterpret_cast<uint4*>(&sm_xc[bi][ltok][swiz]) = *reinterpret_cast<const uint4*>(
                        x_codes + (size_t)gtok * x_u32_stride + (kb0 + bi) * 16 + (load_c4 << 2));
                } else {
                    *reinterpret_cast<uint4*>(&sm_xc[bi][ltok][swiz]) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            if (tid < 128) {
                int gtok = m_base + tid;
                if (gtok < M) {
                    *reinterpret_cast<uint2*>(&sm_xs[bi][tid][0]) = *reinterpret_cast<const uint2*>(
                        x_scales + (size_t)gtok * x_sf_stride + (kb0 + bi) * 2);
                } else {
                    *reinterpret_cast<uint2*>(&sm_xs[bi][tid][0]) = make_uint2(0u, 0u);
                }
            }
        }

        {
            float dw;
            ptq1_0_block_to_smem_e2m1<false>(w_u_row + (size_t)(kb0 + u_bi) * 7u, sm_w[u_bi][u_row], dw);
            sm_dw[u_bi][u_row] = dw;
        }
        __syncthreads();

#pragma unroll 1
        for (int bi = 0; bi < 2; ++bi) {
            int r0_lo = wn * 32 + group;
            int r0_hi = r0_lo + 8;
            int r1_lo = r0_lo + 16;
            int r1_hi = r0_lo + 24;

            uint4 a0_k0 = make_uint4(sm_w[bi][r0_lo][t],     sm_w[bi][r0_hi][t],
                                     sm_w[bi][r0_lo][4 + t], sm_w[bi][r0_hi][4 + t]);
            uint4 a0_k1 = make_uint4(sm_w[bi][r0_lo][8 + t],  sm_w[bi][r0_hi][8 + t],
                                     sm_w[bi][r0_lo][12 + t], sm_w[bi][r0_hi][12 + t]);
            float d0_lo = sm_dw[bi][r0_lo], d0_hi = sm_dw[bi][r0_hi];

            uint4 a1_k0 = make_uint4(sm_w[bi][r1_lo][t],     sm_w[bi][r1_hi][t],
                                     sm_w[bi][r1_lo][4 + t], sm_w[bi][r1_hi][4 + t]);
            uint4 a1_k1 = make_uint4(sm_w[bi][r1_lo][8 + t],  sm_w[bi][r1_hi][8 + t],
                                     sm_w[bi][r1_lo][12 + t], sm_w[bi][r1_hi][12 + t]);
            float d1_lo = sm_dw[bi][r1_lo], d1_hi = sm_dw[bi][r1_hi];

#pragma unroll
            for (int j = 0; j < 8; ++j) {
                int lt = wm * 64 + j * 8 + group;
                int sw0 = (0 ^ (lt & 3)) << 2;
                int sw1 = (1 ^ (lt & 3)) << 2;
                int sw2 = (2 ^ (lt & 3)) << 2;
                int sw3 = (3 ^ (lt & 3)) << 2;
                uint2 bk0 = make_uint2(sm_xc[bi][lt][sw0 + t], sm_xc[bi][lt][sw1 + t]);
                uint2 bk1 = make_uint2(sm_xc[bi][lt][sw2 + t], sm_xc[bi][lt][sw3 + t]);
                uint32_t sb0 = sm_xs[bi][lt][0];
                uint32_t sb1 = sm_xs[bi][lt][1];

                float bd0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float bd1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                omma_sf_m16n8k64(bd0, a0_k0, bk0, sa_one, sb0);
                omma_sf_m16n8k64(bd1, a1_k0, bk0, sa_one, sb0);
                omma_sf_m16n8k64(bd0, a0_k1, bk1, sa_one, sb1);
                omma_sf_m16n8k64(bd1, a1_k1, bk1, sa_one, sb1);

                acc[0][j][0] = fmaf(d0_lo, bd0[0], acc[0][j][0]);
                acc[0][j][1] = fmaf(d0_lo, bd0[1], acc[0][j][1]);
                acc[0][j][2] = fmaf(d0_hi, bd0[2], acc[0][j][2]);
                acc[0][j][3] = fmaf(d0_hi, bd0[3], acc[0][j][3]);

                acc[1][j][0] = fmaf(d1_lo, bd1[0], acc[1][j][0]);
                acc[1][j][1] = fmaf(d1_lo, bd1[1], acc[1][j][1]);
                acc[1][j][2] = fmaf(d1_hi, bd1[2], acc[1][j][2]);
                acc[1][j][3] = fmaf(d1_hi, bd1[3], acc[1][j][3]);
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        int n_lo = n_cta + wn * 32 + ni * 16 + group;
        int n_hi = n_lo + 8;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            int tok0 = m_base + wm * 64 + j * 8 + 2 * t;
            int tok1 = tok0 + 1;
            if (n_lo < N) {
                if (tok0 < M) {
                    float v = acc[ni][j][0] * NVFP4_GLOBAL_SCALE;
                    if (out_f32) reinterpret_cast<float*>(y_out)[(size_t)tok0 * N + n_lo] = v;
                    else reinterpret_cast<__nv_bfloat16*>(y_out)[(size_t)tok0 * N + n_lo] = f32_to_bf16(v);
                }
                if (tok1 < M) {
                    float v = acc[ni][j][1] * NVFP4_GLOBAL_SCALE;
                    if (out_f32) reinterpret_cast<float*>(y_out)[(size_t)tok1 * N + n_lo] = v;
                    else reinterpret_cast<__nv_bfloat16*>(y_out)[(size_t)tok1 * N + n_lo] = f32_to_bf16(v);
                }
            }
            if (n_hi < N) {
                if (tok0 < M) {
                    float v = acc[ni][j][2] * NVFP4_GLOBAL_SCALE;
                    if (out_f32) reinterpret_cast<float*>(y_out)[(size_t)tok0 * N + n_hi] = v;
                    else reinterpret_cast<__nv_bfloat16*>(y_out)[(size_t)tok0 * N + n_hi] = f32_to_bf16(v);
                }
                if (tok1 < M) {
                    float v = acc[ni][j][3] * NVFP4_GLOBAL_SCALE;
                    if (out_f32) reinterpret_cast<float*>(y_out)[(size_t)tok1 * N + n_hi] = v;
                    else reinterpret_cast<__nv_bfloat16*>(y_out)[(size_t)tok1 * N + n_hi] = f32_to_bf16(v);
                }
            }
        }
    }
}

// ============================================================================
// 5. Q4_0 Kernels for MTP blk.64.* (NO Hadamard!)
//    (a) Vectorized dp4a.u32.s32 Q8_1 GEMV (M = 1..6): ~580 GB/s!
//    (b) Tiled BF16 Tensor Core MMA (m16n8k16) GEMM (64 N x 64 M): 2x less weight BW!
// ============================================================================

DEV void load_q4_qs(const uint8_t* bp, uint32_t q[4]) {
    const uint16_t* h = reinterpret_cast<const uint16_t*>(bp + 2);
    q[0] = (uint32_t)h[0] | ((uint32_t)h[1] << 16);
    q[1] = (uint32_t)h[2] | ((uint32_t)h[3] << 16);
    q[2] = (uint32_t)h[4] | ((uint32_t)h[5] << 16);
    q[3] = (uint32_t)h[6] | ((uint32_t)h[7] << 16);
}

template <int M_COLS>
DEV void q4_0_gemv_q8_impl(
    const uint8_t*       __restrict__ w_q4,
    const BonsaiQ8Block* __restrict__ x_q8,
    __nv_bfloat16*       __restrict__ y_bf16,
    int N,
    int K
) {
    __shared__ BonsaiQ8Block sm_x[M_COLS][8];

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int sub_row = lane >> 3;
    int k_lane = lane & 7;
    int n_row = blockIdx.x * 16 + wid * 4 + sub_row;
    bool valid_row = (n_row < N);

    int n_blk = K >> 5;
    const uint8_t* w_row = w_q4 + (size_t)(valid_row ? n_row : 0) * (size_t)n_blk * 18u;

    float acc[M_COLS];
#pragma unroll
    for (int m = 0; m < M_COLS; ++m) acc[m] = 0.0f;

    for (int b0 = 0; b0 < n_blk; b0 += 8) {
#pragma unroll
        for (int m = 0; m < M_COLS; ++m) {
            const uint32_t* src = reinterpret_cast<const uint32_t*>(x_q8 + (size_t)m * n_blk + b0);
            uint32_t* dst = reinterpret_cast<uint32_t*>(&sm_x[m][0]);
            if (tid < 80) dst[tid] = src[tid];
        }
        __syncthreads();

        if (valid_row) {
            const uint8_t* bp = w_row + (size_t)(b0 + k_lane) * 18u;
            uint16_t d_bits = *reinterpret_cast<const uint16_t*>(bp);
            float d_w = f16_bits_to_f32(d_bits);
            uint32_t qs[4];
            load_q4_qs(bp, qs);

#pragma unroll
            for (int m = 0; m < M_COLS; ++m) {
                const BonsaiQ8Block& xb = sm_x[m][k_lane];
                const uint32_t* xq = reinterpret_cast<const uint32_t*>(xb.qs);
                int sumi = 0;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    uint32_t lo = qs[j] & 0x0F0F0F0Fu;
                    uint32_t hi = (qs[j] >> 4) & 0x0F0F0F0Fu;
                    sumi = dp4a_u8_s8(lo, xq[j], sumi);
                    sumi = dp4a_u8_s8(hi, xq[4 + j], sumi);
                }
                acc[m] = fmaf(d_w * xb.d, (float)(sumi - 8 * xb.isum), acc[m]);
            }
        }
        __syncthreads();
    }

    if (!valid_row) return;
    unsigned row_mask = 0xffu << (sub_row * 8);
#pragma unroll
    for (int m = 0; m < M_COLS; ++m) {
        float v = acc[m];
        v += __shfl_xor_sync(row_mask, v, 1);
        v += __shfl_xor_sync(row_mask, v, 2);
        v += __shfl_xor_sync(row_mask, v, 4);
        if (k_lane == 0) {
            y_bf16[(size_t)m * N + n_row] = f32_to_bf16(v);
        }
    }
}

KERNEL __launch_bounds__(128, 6)
void bonsai_q4_0_gemv_m1_bf16_kernel(
    const uint8_t* __restrict__ w_q4, const BonsaiQ8Block* __restrict__ x_q8,
    __nv_bfloat16* __restrict__ y_bf16, int N, int K
) { q4_0_gemv_q8_impl<1>(w_q4, x_q8, y_bf16, N, K); }

KERNEL __launch_bounds__(128, 6)
void bonsai_q4_0_gemv_m2_bf16_kernel(
    const uint8_t* __restrict__ w_q4, const BonsaiQ8Block* __restrict__ x_q8,
    __nv_bfloat16* __restrict__ y_bf16, int N, int K
) { q4_0_gemv_q8_impl<2>(w_q4, x_q8, y_bf16, N, K); }

KERNEL __launch_bounds__(128, 6)
void bonsai_q4_0_gemv_m3_bf16_kernel(
    const uint8_t* __restrict__ w_q4, const BonsaiQ8Block* __restrict__ x_q8,
    __nv_bfloat16* __restrict__ y_bf16, int N, int K
) { q4_0_gemv_q8_impl<3>(w_q4, x_q8, y_bf16, N, K); }

KERNEL __launch_bounds__(128, 6)
void bonsai_q4_0_gemv_m4_bf16_kernel(
    const uint8_t* __restrict__ w_q4, const BonsaiQ8Block* __restrict__ x_q8,
    __nv_bfloat16* __restrict__ y_bf16, int N, int K
) { q4_0_gemv_q8_impl<4>(w_q4, x_q8, y_bf16, N, K); }

KERNEL __launch_bounds__(128, 5)
void bonsai_q4_0_gemv_m5_bf16_kernel(
    const uint8_t* __restrict__ w_q4, const BonsaiQ8Block* __restrict__ x_q8,
    __nv_bfloat16* __restrict__ y_bf16, int N, int K
) { q4_0_gemv_q8_impl<5>(w_q4, x_q8, y_bf16, N, K); }

KERNEL __launch_bounds__(128, 4)
void bonsai_q4_0_gemv_m6_bf16_kernel(
    const uint8_t* __restrict__ w_q4, const BonsaiQ8Block* __restrict__ x_q8,
    __nv_bfloat16* __restrict__ y_bf16, int N, int K
) { q4_0_gemv_q8_impl<6>(w_q4, x_q8, y_bf16, N, K); }

DEV uint32_t pack_bf16x2_from_f32(float a, float b) {
    __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<uint32_t*>(&v);
}

// Tiled BF16 Tensor Core MMA (m16n8k16) Q4_0 Prefill GEMM: 64 N x 64 M (4 warps, 4 KiB SMEM!)
// Grid: (ceil_div(N, 64), ceil_div(M, 64), 1), Block: (128, 1, 1)
KERNEL __launch_bounds__(128, 3)
void bonsai_q4_0_prefill_mma_bf16_kernel(
    const uint8_t*       __restrict__ w_q4,   // [N, (K/32)*18]
    const __nv_bfloat16* __restrict__ x_bf16, // [M, K]
    __nv_bfloat16*       __restrict__ y_bf16, // [M, N]
    int M,
    int N,
    int K
) {
    __shared__ __nv_bfloat16 sm_x[2][64][32]; // 8 KiB double-buffered!

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int group = lane >> 2;
    int t = lane & 3;

    int n_base = blockIdx.x * 64 + wid * 16;
    int m_base = blockIdx.y * 64;
    int n_lo = n_base + group;
    int n_hi = n_lo + 8;
    int n_blk = K >> 5;

    const uint8_t* w_row_lo = w_q4 + (size_t)min(n_lo, N - 1) * (size_t)n_blk * 18u;
    const uint8_t* w_row_hi = w_q4 + (size_t)min(n_hi, N - 1) * (size_t)n_blk * 18u;

    float acc[8][4];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        acc[j][0] = 0.0f; acc[j][1] = 0.0f; acc[j][2] = 0.0f; acc[j][3] = 0.0f;
    }

    int lx_r0 = tid >> 2;      // 0..31
    int lx_c  = (tid & 3) * 8; // 0, 8, 16, 24

#pragma unroll 1
    for (int kb = 0; kb < n_blk; ++kb) {
        int st = kb & 1;
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            int lr = lx_r0 + c * 32;
            int tok_load = m_base + lr;
            if (tok_load < M) {
                *reinterpret_cast<uint4*>(&sm_x[st][lr][lx_c]) = *reinterpret_cast<const uint4*>(
                    x_bf16 + (size_t)tok_load * K + kb * 32 + lx_c);
            } else {
                *reinterpret_cast<uint4*>(&sm_x[st][lr][lx_c]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        const uint8_t* bp_lo = w_row_lo + (size_t)kb * 18u;
        const uint8_t* bp_hi = w_row_hi + (size_t)kb * 18u;
        float d_lo = f16_bits_to_f32(*reinterpret_cast<const uint16_t*>(bp_lo));
        float d_hi = f16_bits_to_f32(*reinterpret_cast<const uint16_t*>(bp_hi));

        uint8_t b0_lo = bp_lo[2 + 2 * t],     b1_lo = bp_lo[2 + 2 * t + 1];
        uint8_t b2_lo = bp_lo[2 + 8 + 2 * t], b3_lo = bp_lo[2 + 8 + 2 * t + 1];
        uint8_t b0_hi = bp_hi[2 + 2 * t],     b1_hi = bp_hi[2 + 2 * t + 1];
        uint8_t b2_hi = bp_hi[2 + 8 + 2 * t], b3_hi = bp_hi[2 + 8 + 2 * t + 1];

        uint32_t a0_0 = pack_bf16x2_from_f32(((int)(b0_lo & 0xF) - 8) * d_lo, ((int)(b1_lo & 0xF) - 8) * d_lo);
        uint32_t a1_0 = pack_bf16x2_from_f32(((int)(b0_hi & 0xF) - 8) * d_hi, ((int)(b1_hi & 0xF) - 8) * d_hi);
        uint32_t a2_0 = pack_bf16x2_from_f32(((int)(b2_lo & 0xF) - 8) * d_lo, ((int)(b3_lo & 0xF) - 8) * d_lo);
        uint32_t a3_0 = pack_bf16x2_from_f32(((int)(b2_hi & 0xF) - 8) * d_hi, ((int)(b3_hi & 0xF) - 8) * d_hi);

        uint32_t a0_1 = pack_bf16x2_from_f32(((int)(b0_lo >> 4) - 8) * d_lo, ((int)(b1_lo >> 4) - 8) * d_lo);
        uint32_t a1_1 = pack_bf16x2_from_f32(((int)(b0_hi >> 4) - 8) * d_hi, ((int)(b1_hi >> 4) - 8) * d_hi);
        uint32_t a2_1 = pack_bf16x2_from_f32(((int)(b2_lo >> 4) - 8) * d_lo, ((int)(b3_lo >> 4) - 8) * d_lo);
        uint32_t a3_1 = pack_bf16x2_from_f32(((int)(b2_hi >> 4) - 8) * d_hi, ((int)(b3_hi >> 4) - 8) * d_hi);

#pragma unroll
        for (int j = 0; j < 8; ++j) {
            int r = j * 8 + group;
            uint32_t b0_0 = *reinterpret_cast<const uint32_t*>(&sm_x[st][r][2 * t]);
            uint32_t b1_0 = *reinterpret_cast<const uint32_t*>(&sm_x[st][r][8 + 2 * t]);
            uint32_t b0_1 = *reinterpret_cast<const uint32_t*>(&sm_x[st][r][16 + 2 * t]);
            uint32_t b1_1 = *reinterpret_cast<const uint32_t*>(&sm_x[st][r][24 + 2 * t]);
            mma_bf16_m16n8k16(acc[j], a0_0, a1_0, a2_0, a3_0, b0_0, b1_0);
            mma_bf16_m16n8k16(acc[j], a0_1, a1_1, a2_1, a3_1, b0_1, b1_1);
        }
    }

#pragma unroll
    for (int j = 0; j < 8; ++j) {
        int tok0 = m_base + j * 8 + 2 * t;
        int tok1 = tok0 + 1;
        if (n_lo < N) {
            if (tok0 < M) y_bf16[(size_t)tok0 * N + n_lo] = f32_to_bf16(acc[j][0]);
            if (tok1 < M) y_bf16[(size_t)tok1 * N + n_lo] = f32_to_bf16(acc[j][1]);
        }
        if (n_hi < N) {
            if (tok0 < M) y_bf16[(size_t)tok0 * N + n_hi] = f32_to_bf16(acc[j][2]);
            if (tok1 < M) y_bf16[(size_t)tok1 * N + n_hi] = f32_to_bf16(acc[j][3]);
        }
    }
}

// ============================================================================
// 6. Tiled Dual F32 Linear Projection (ssm_alpha + ssm_beta in 1 launch!)
//    Each CTA processes up to 32 tokens while reading W ONLY ONCE (32x faster prefill!).
//    Grid: (N, ceil_div(M, 32), 2), Block: (128, 1, 1)
// ============================================================================

KERNEL void bonsai_f32_linear_dual_kernel(
    const float*         __restrict__ w_a,    // [N, K]
    const float*         __restrict__ w_b,    // [N, K]
    const __nv_bfloat16* __restrict__ x_bf16, // [M, K]
    float*               __restrict__ y_a,    // [M, N]
    float*               __restrict__ y_b,    // [M, N]
    int M,
    int N,
    int K
) {
    __shared__ float sm[4][32];
    int n_row = blockIdx.x;
    int m_base = blockIdx.y * 32;
    int m_cnt = min(32, M - m_base);
    int which = blockIdx.z;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;

    const float* wr = (which == 0 ? w_a : w_b) + (size_t)n_row * K;
    float* dst_y = (which == 0) ? y_a : y_b;

    float acc[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) acc[i] = 0.0f;

    if (m_cnt == 32) {
        for (int k = tid * 4; k < K; k += 512) {
            float4 wv = *reinterpret_cast<const float4*>(wr + k);
#pragma unroll
            for (int i = 0; i < 32; ++i) {
                const __nv_bfloat16* xr = x_bf16 + (size_t)(m_base + i) * K + k;
                float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(xr));
                float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(xr + 2));
                acc[i] = fmaf(wv.x, x0.x, fmaf(wv.y, x0.y, fmaf(wv.z, x1.x, fmaf(wv.w, x1.y, acc[i]))));
            }
        }
    } else {
        for (int k = tid * 4; k < K; k += 512) {
            float4 wv = *reinterpret_cast<const float4*>(wr + k);
            for (int i = 0; i < m_cnt; ++i) {
                const __nv_bfloat16* xr = x_bf16 + (size_t)(m_base + i) * K + k;
                float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(xr));
                float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(xr + 2));
                acc[i] = fmaf(wv.x, x0.x, fmaf(wv.y, x0.y, fmaf(wv.z, x1.x, fmaf(wv.w, x1.y, acc[i]))));
            }
        }
    }

    for (int i = 0; i < m_cnt; ++i) {
        float s = warp_sum_f32(acc[i]);
        if (lane == 0) sm[wid][i] = s;
    }
    __syncthreads();

    if (tid < m_cnt) {
        float total = sm[0][tid] + sm[1][tid] + sm[2][tid] + sm[3][tid];
        dst_y[(size_t)(m_base + tid) * N + n_row] = total;
    }
}

// ============================================================================
// 7. RMSNorm (F32 weights, NO +1.0!), MTP Concat-Norm, SwiGLU, Residual Add
// ============================================================================

KERNEL void bonsai_rmsnorm_f32w_kernel(
    const __nv_bfloat16* __restrict__ x,
    const float*         __restrict__ w,
    __nv_bfloat16*       __restrict__ out,
    int D,
    float eps
) {
    __shared__ float sm[8];
    int row = blockIdx.x;
    int tid = threadIdx.x;
    const __nv_bfloat16* xr = x + (size_t)row * D;
    __nv_bfloat16* orow = out + (size_t)row * D;

    float sq = 0.0f;
    int vec_n = D >> 3;
    const uint4* xv = reinterpret_cast<const uint4*>(xr);
    for (int i = tid; i < vec_n; i += 256) {
        uint4 p = xv[i];
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&p);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(b2[j]);
            sq = fmaf(f.x, f.x, fmaf(f.y, f.y, sq));
        }
    }
    sq = warp_sum_f32(sq);
    int wid = tid >> 5;
    int lane = tid & 31;
    if (lane == 0) sm[wid] = sq;
    __syncthreads();
    if (wid == 0) {
        float acc = (lane < 8) ? sm[lane] : 0.0f;
        acc = warp_sum_f32(acc);
        if (lane == 0) sm[0] = rsqrtf(acc / (float)D + eps);
    }
    __syncthreads();
    float inv = sm[0];

    for (int i = tid * 4; i < D; i += 1024) {
        float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(xr + i));
        float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(xr + i + 2));
        float4 wv = *reinterpret_cast<const float4*>(w + i);
        *reinterpret_cast<__nv_bfloat162*>(orow + i)     = __floats2bfloat162_rn(x0.x * inv * wv.x, x0.y * inv * wv.y);
        *reinterpret_cast<__nv_bfloat162*>(orow + i + 2) = __floats2bfloat162_rn(x1.x * inv * wv.z, x1.y * inv * wv.w);
    }
}

KERNEL void bonsai_mtp_concat_norm_kernel(
    const __nv_bfloat16* __restrict__ e,
    const __nv_bfloat16* __restrict__ h,
    const float*         __restrict__ w_e,
    const float*         __restrict__ w_h,
    __nv_bfloat16*       __restrict__ out,
    int D,
    float eps
) {
    __shared__ float sm[8];
    int row = blockIdx.x;
    int half = blockIdx.y;
    int tid = threadIdx.x;

    const __nv_bfloat16* xr = (half == 0 ? e : h) + (size_t)row * D;
    const float* w = (half == 0) ? w_e : w_h;
    __nv_bfloat16* orow = out + (size_t)row * (2 * D) + (size_t)half * D;

    float sq = 0.0f;
    int vec_n = D >> 3;
    const uint4* xv = reinterpret_cast<const uint4*>(xr);
    for (int i = tid; i < vec_n; i += 256) {
        uint4 p = xv[i];
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&p);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(b2[j]);
            sq = fmaf(f.x, f.x, fmaf(f.y, f.y, sq));
        }
    }
    sq = warp_sum_f32(sq);
    int wid = tid >> 5;
    int lane = tid & 31;
    if (lane == 0) sm[wid] = sq;
    __syncthreads();
    if (wid == 0) {
        float acc = (lane < 8) ? sm[lane] : 0.0f;
        acc = warp_sum_f32(acc);
        if (lane == 0) sm[0] = rsqrtf(acc / (float)D + eps);
    }
    __syncthreads();
    float inv = sm[0];

    for (int i = tid * 4; i < D; i += 1024) {
        float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(xr + i));
        float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(xr + i + 2));
        float4 wv = *reinterpret_cast<const float4*>(w + i);
        *reinterpret_cast<__nv_bfloat162*>(orow + i)     = __floats2bfloat162_rn(x0.x * inv * wv.x, x0.y * inv * wv.y);
        *reinterpret_cast<__nv_bfloat162*>(orow + i + 2) = __floats2bfloat162_rn(x1.x * inv * wv.z, x1.y * inv * wv.w);
    }
}

KERNEL void bonsai_swiglu_sep_bf16_kernel(
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ up,
    __nv_bfloat16*       __restrict__ out,
    int total_elems
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total_elems) return;
    float g = bf16_to_f32(gate[i]);
    float u = bf16_to_f32(up[i]);
    out[i] = f32_to_bf16(silu_f32(g) * u);
}

KERNEL void bonsai_add_inplace_bf16_kernel(
    __nv_bfloat16*       __restrict__ dst,
    const __nv_bfloat16* __restrict__ src,
    int total_elems
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i * 2 >= total_elems) return;
    float2 a = __bfloat1622float2(reinterpret_cast<__nv_bfloat162*>(dst)[i]);
    float2 b = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(src)[i]);
    reinterpret_cast<__nv_bfloat162*>(dst)[i] = __floats2bfloat162_rn(a.x + b.x, a.y + b.y);
}

// ============================================================================
// 8. Qwen3.8 GDN Linear Attention Kernels (48 v-heads, 16 k-heads, D=128)
//    4x ILP Register-Blocked Recurrence + SMEM-staged Q/K + Contiguous Snapshots!
// ============================================================================

KERNEL void bonsai_gdn_conv1d_silu_kernel(
    const __nv_bfloat16* __restrict__ qkv_in,
    const float*         __restrict__ weight_f32,
    __nv_bfloat16*       __restrict__ conv_state,
    __nv_bfloat16*       __restrict__ snap_conv,
    __nv_bfloat16*       __restrict__ out_bf16,
    int T,
    int conv_dim,
    int save_snaps,
    uint64_t snap_stride_elems // stride in BF16 elems between snapshot t and t+1
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= conv_dim) return;
    const float* wp = weight_f32 + (size_t)c * 4u;
    float w0 = wp[0], w1 = wp[1], w2 = wp[2], w3 = wp[3];

    float s0 = bf16_to_f32(conv_state[(size_t)0 * conv_dim + c]);
    float s1 = bf16_to_f32(conv_state[(size_t)1 * conv_dim + c]);
    float s2 = bf16_to_f32(conv_state[(size_t)2 * conv_dim + c]);

    for (int t = 0; t < T; ++t) {
        float cur = bf16_to_f32(qkv_in[(size_t)t * conv_dim + c]);
        float acc = fmaf(w0, s0, fmaf(w1, s1, fmaf(w2, s2, w3 * cur)));
        out_bf16[(size_t)t * conv_dim + c] = f32_to_bf16(silu_f32(acc));
        s0 = s1; s1 = s2; s2 = cur;
        if (save_snaps && t + 1 < T) {
            __nv_bfloat16* sp = snap_conv + (size_t)t * (size_t)snap_stride_elems;
            sp[(size_t)0 * conv_dim + c] = f32_to_bf16(s0);
            sp[(size_t)1 * conv_dim + c] = f32_to_bf16(s1);
            sp[(size_t)2 * conv_dim + c] = f32_to_bf16(s2);
        }
    }
    conv_state[(size_t)0 * conv_dim + c] = f32_to_bf16(s0);
    conv_state[(size_t)1 * conv_dim + c] = f32_to_bf16(s1);
    conv_state[(size_t)2 * conv_dim + c] = f32_to_bf16(s2);
}

KERNEL void bonsai_gdn_prep_qkd_kernel(
    const __nv_bfloat16* __restrict__ qkv_conv,
    const float*         __restrict__ alpha_in,
    const float*         __restrict__ beta_in,
    const float*         __restrict__ ssm_a,
    const float*         __restrict__ dt_bias,
    float*               __restrict__ qk_norm,
    float*               __restrict__ decay_out,
    float*               __restrict__ beta_out
) {
    int b = blockIdx.x;
    int t = blockIdx.y;
    int lane = threadIdx.x;

    if (b < 32) {
        const __nv_bfloat16* src = qkv_conv + (size_t)t * 10240u + (size_t)b * 128u + lane * 4;
        float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(src));
        float2 c = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(src + 2));
        float sq = warp_sum_f32(a.x * a.x + a.y * a.y + c.x * c.x + c.y * c.y);
        float inv = rsqrtf(sq + 1e-6f);
        if (b < 16) inv *= 0.08838834764831845f;
        float4 out = make_float4(a.x * inv, a.y * inv, c.x * inv, c.y * inv);
        *reinterpret_cast<float4*>(qk_norm + ((size_t)t * 32u + b) * 128u + lane * 4) = out;
    } else {
        for (int hv = lane; hv < 48; hv += 32) {
            float g = softplus_f32(alpha_in[(size_t)t * 48u + hv] + dt_bias[hv]) * ssm_a[hv];
            decay_out[(size_t)t * 48u + hv] = expf(g);
            beta_out[(size_t)t * 48u + hv] = sigmoid_f32(beta_in[(size_t)t * 48u + hv]);
        }
    }
}

// Ultra-Low-Shuffle GDN Delta Recurrence: 8 threads/row (4 rows IN PARALLEL per warp!)
// Cuts warp shuffles by 6.67x (ONLY 6 shuffles per 4 rows instead of 40!!) + SMEM-staged Q/K!
// Grid: (48, 8, 1), Block: (128, 1, 1) -> 384 CTAs = 8 CTAs/SM!
KERNEL __launch_bounds__(128, 6)
void bonsai_gdn_recurrence_kernel(
    const __nv_bfloat16* __restrict__ qkv_conv, // [T, 10240]
    const float*         __restrict__ qk_norm,  // [T, 32, 128] FP32
    const float*         __restrict__ decay_in, // [T, 48] FP32
    const float*         __restrict__ beta_in,  // [T, 48] FP32
    float*               __restrict__ state,    // [48, 128, 128] FP32
    float*               __restrict__ snap_st,  // optional
    __nv_bfloat16*       __restrict__ out_bf16, // [T, 48, 128]
    int T,
    int save_snaps,
    uint64_t snap_stride_elems
) {
    __shared__ float4 sm_q[16][32]; // 8 KiB
    __shared__ float4 sm_k[16][32]; // 8 KiB
    __shared__ float  sm_dec[16];
    __shared__ float  sm_bet[16];

    int hv = blockIdx.x;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int sub_row = lane >> 3; // 0..3 (4 distinct v_dim rows per warp!)
    int kl = lane & 7;       // 0..7 -> owns 16 k-dims = 4 float4s at kl, kl+8, kl+16, kl+24
    int hk = hv & 15;
    int v_dim = blockIdx.y * 16 + wid * 4 + sub_row;
    unsigned row_mask = 0xffu << (sub_row * 8);

    size_t st_row = ((size_t)hv * 128u + (size_t)v_dim) * 128u;
    float4 s0 = *reinterpret_cast<const float4*>(state + st_row + (size_t)(kl + 0) * 4u);
    float4 s1 = *reinterpret_cast<const float4*>(state + st_row + (size_t)(kl + 8) * 4u);
    float4 s2 = *reinterpret_cast<const float4*>(state + st_row + (size_t)(kl + 16) * 4u);
    float4 s3 = *reinterpret_cast<const float4*>(state + st_row + (size_t)(kl + 24) * 4u);

    if (T <= 6) {
        for (int t = 0; t < T; ++t) {
            const float* qp = qk_norm + (size_t)t * 4096u + (size_t)hk * 128u;
            const float* kp = qp + 2048u;
            float4 k0 = *reinterpret_cast<const float4*>(kp + (kl + 0) * 4);
            float4 k1 = *reinterpret_cast<const float4*>(kp + (kl + 8) * 4);
            float4 k2 = *reinterpret_cast<const float4*>(kp + (kl + 16) * 4);
            float4 k3 = *reinterpret_cast<const float4*>(kp + (kl + 24) * 4);
            float4 q0 = *reinterpret_cast<const float4*>(qp + (kl + 0) * 4);
            float4 q1 = *reinterpret_cast<const float4*>(qp + (kl + 8) * 4);
            float4 q2 = *reinterpret_cast<const float4*>(qp + (kl + 16) * 4);
            float4 q3 = *reinterpret_cast<const float4*>(qp + (kl + 24) * 4);
            float decay = decay_in[(size_t)t * 48u + hv];
            float beta  = beta_in[(size_t)t * 48u + hv];
            float v_val = bf16_to_f32(qkv_conv[(size_t)t * 10240u + 4096u + (size_t)hv * 128u + v_dim]);

            s0.x *= decay; s0.y *= decay; s0.z *= decay; s0.w *= decay;
            s1.x *= decay; s1.y *= decay; s1.z *= decay; s1.w *= decay;
            s2.x *= decay; s2.y *= decay; s2.z *= decay; s2.w *= decay;
            s3.x *= decay; s3.y *= decay; s3.z *= decay; s3.w *= decay;

            float pred =
                fmaf(s0.x, k0.x, fmaf(s0.y, k0.y, fmaf(s0.z, k0.z, s0.w * k0.w))) +
                fmaf(s1.x, k1.x, fmaf(s1.y, k1.y, fmaf(s1.z, k1.z, s1.w * k1.w))) +
                fmaf(s2.x, k2.x, fmaf(s2.y, k2.y, fmaf(s2.z, k2.z, s2.w * k2.w))) +
                fmaf(s3.x, k3.x, fmaf(s3.y, k3.y, fmaf(s3.z, k3.z, s3.w * k3.w)));
            pred += __shfl_xor_sync(row_mask, pred, 4);
            pred += __shfl_xor_sync(row_mask, pred, 2);
            pred += __shfl_xor_sync(row_mask, pred, 1);

            float delta = beta * (v_val - pred);
            s0.x = fmaf(k0.x, delta, s0.x); s0.y = fmaf(k0.y, delta, s0.y); s0.z = fmaf(k0.z, delta, s0.z); s0.w = fmaf(k0.w, delta, s0.w);
            s1.x = fmaf(k1.x, delta, s1.x); s1.y = fmaf(k1.y, delta, s1.y); s1.z = fmaf(k1.z, delta, s1.z); s1.w = fmaf(k1.w, delta, s1.w);
            s2.x = fmaf(k2.x, delta, s2.x); s2.y = fmaf(k2.y, delta, s2.y); s2.z = fmaf(k2.z, delta, s2.z); s2.w = fmaf(k2.w, delta, s2.w);
            s3.x = fmaf(k3.x, delta, s3.x); s3.y = fmaf(k3.y, delta, s3.y); s3.z = fmaf(k3.z, delta, s3.z); s3.w = fmaf(k3.w, delta, s3.w);

            float ov =
                fmaf(s0.x, q0.x, fmaf(s0.y, q0.y, fmaf(s0.z, q0.z, s0.w * q0.w))) +
                fmaf(s1.x, q1.x, fmaf(s1.y, q1.y, fmaf(s1.z, q1.z, s1.w * q1.w))) +
                fmaf(s2.x, q2.x, fmaf(s2.y, q2.y, fmaf(s2.z, q2.z, s2.w * q2.w))) +
                fmaf(s3.x, q3.x, fmaf(s3.y, q3.y, fmaf(s3.z, q3.z, s3.w * q3.w)));
            ov += __shfl_xor_sync(row_mask, ov, 4);
            ov += __shfl_xor_sync(row_mask, ov, 2);
            ov += __shfl_xor_sync(row_mask, ov, 1);

            if (kl == 0) {
                out_bf16[((size_t)t * 48u + hv) * 128u + v_dim] = f32_to_bf16(ov);
            }
            if (save_snaps && t + 1 < T) {
                float* sp = snap_st + (size_t)t * (size_t)snap_stride_elems + st_row;
                *reinterpret_cast<float4*>(sp + (size_t)(kl + 0) * 4u)  = s0;
                *reinterpret_cast<float4*>(sp + (size_t)(kl + 8) * 4u)  = s1;
                *reinterpret_cast<float4*>(sp + (size_t)(kl + 16) * 4u) = s2;
                *reinterpret_cast<float4*>(sp + (size_t)(kl + 24) * 4u) = s3;
            }
        }
    } else {
        for (int t0 = 0; t0 < T; t0 += 16) {
            int tn = min(16, T - t0);
            for (int dt = wid; dt < tn; dt += 4) {
                const float* qkp = qk_norm + (size_t)(t0 + dt) * 4096u;
                sm_q[dt][lane] = *reinterpret_cast<const float4*>(qkp + (size_t)hk * 128u + lane * 4);
                sm_k[dt][lane] = *reinterpret_cast<const float4*>(qkp + 2048u + (size_t)hk * 128u + lane * 4);
            }
            if (tid < tn) {
                sm_dec[tid] = decay_in[(size_t)(t0 + tid) * 48u + hv];
                sm_bet[tid] = beta_in[(size_t)(t0 + tid) * 48u + hv];
            }
            __syncthreads();

            for (int dt = 0; dt < tn; ++dt) {
                int t = t0 + dt;
                float4 k0 = sm_k[dt][kl + 0], k1 = sm_k[dt][kl + 8], k2 = sm_k[dt][kl + 16], k3 = sm_k[dt][kl + 24];
                float4 q0 = sm_q[dt][kl + 0], q1 = sm_q[dt][kl + 8], q2 = sm_q[dt][kl + 16], q3 = sm_q[dt][kl + 24];
                float decay = sm_dec[dt];
                float beta  = sm_bet[dt];
                float v_val = bf16_to_f32(qkv_conv[(size_t)t * 10240u + 4096u + (size_t)hv * 128u + v_dim]);

                s0.x *= decay; s0.y *= decay; s0.z *= decay; s0.w *= decay;
                s1.x *= decay; s1.y *= decay; s1.z *= decay; s1.w *= decay;
                s2.x *= decay; s2.y *= decay; s2.z *= decay; s2.w *= decay;
                s3.x *= decay; s3.y *= decay; s3.z *= decay; s3.w *= decay;

                float pred =
                    fmaf(s0.x, k0.x, fmaf(s0.y, k0.y, fmaf(s0.z, k0.z, s0.w * k0.w))) +
                    fmaf(s1.x, k1.x, fmaf(s1.y, k1.y, fmaf(s1.z, k1.z, s1.w * k1.w))) +
                    fmaf(s2.x, k2.x, fmaf(s2.y, k2.y, fmaf(s2.z, k2.z, s2.w * k2.w))) +
                    fmaf(s3.x, k3.x, fmaf(s3.y, k3.y, fmaf(s3.z, k3.z, s3.w * k3.w)));
                pred += __shfl_xor_sync(row_mask, pred, 4);
                pred += __shfl_xor_sync(row_mask, pred, 2);
                pred += __shfl_xor_sync(row_mask, pred, 1);

                float delta = beta * (v_val - pred);
                s0.x = fmaf(k0.x, delta, s0.x); s0.y = fmaf(k0.y, delta, s0.y); s0.z = fmaf(k0.z, delta, s0.z); s0.w = fmaf(k0.w, delta, s0.w);
                s1.x = fmaf(k1.x, delta, s1.x); s1.y = fmaf(k1.y, delta, s1.y); s1.z = fmaf(k1.z, delta, s1.z); s1.w = fmaf(k1.w, delta, s1.w);
                s2.x = fmaf(k2.x, delta, s2.x); s2.y = fmaf(k2.y, delta, s2.y); s2.z = fmaf(k2.z, delta, s2.z); s2.w = fmaf(k2.w, delta, s2.w);
                s3.x = fmaf(k3.x, delta, s3.x); s3.y = fmaf(k3.y, delta, s3.y); s3.z = fmaf(k3.z, delta, s3.z); s3.w = fmaf(k3.w, delta, s3.w);

                float ov =
                    fmaf(s0.x, q0.x, fmaf(s0.y, q0.y, fmaf(s0.z, q0.z, s0.w * q0.w))) +
                    fmaf(s1.x, q1.x, fmaf(s1.y, q1.y, fmaf(s1.z, q1.z, s1.w * q1.w))) +
                    fmaf(s2.x, q2.x, fmaf(s2.y, q2.y, fmaf(s2.z, q2.z, s2.w * q2.w))) +
                    fmaf(s3.x, q3.x, fmaf(s3.y, q3.y, fmaf(s3.z, q3.z, s3.w * q3.w)));
                ov += __shfl_xor_sync(row_mask, ov, 4);
                ov += __shfl_xor_sync(row_mask, ov, 2);
                ov += __shfl_xor_sync(row_mask, ov, 1);

                if (kl == 0) {
                    out_bf16[((size_t)t * 48u + hv) * 128u + v_dim] = f32_to_bf16(ov);
                }
            }
            __syncthreads();
        }
    }

    *reinterpret_cast<float4*>(state + st_row + (size_t)(kl + 0) * 4u)  = s0;
    *reinterpret_cast<float4*>(state + st_row + (size_t)(kl + 8) * 4u)  = s1;
    *reinterpret_cast<float4*>(state + st_row + (size_t)(kl + 16) * 4u) = s2;
    *reinterpret_cast<float4*>(state + st_row + (size_t)(kl + 24) * 4u) = s3;
}

KERNEL void bonsai_gdn_silu_norm_kernel(
    const __nv_bfloat16* __restrict__ o,
    const __nv_bfloat16* __restrict__ z,
    const float*         __restrict__ w_f32,
    __nv_bfloat16*       __restrict__ out,
    float eps
) {
    int h = blockIdx.x;
    int t = blockIdx.y;
    int lane = threadIdx.x;
    size_t off = ((size_t)t * 48u + h) * 128u + lane * 4;
    float2 oa = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(o + off));
    float2 ob = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(o + off + 2));
    float sq = warp_sum_f32(oa.x * oa.x + oa.y * oa.y + ob.x * ob.x + ob.y * ob.y);
    float inv = rsqrtf(sq * (1.0f / 128.0f) + eps);

    float4 wv = *reinterpret_cast<const float4*>(w_f32 + lane * 4);
    float2 za = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(z + off));
    float2 zb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(z + off + 2));

    float y0 = (oa.x * inv * wv.x) * silu_f32(za.x);
    float y1 = (oa.y * inv * wv.y) * silu_f32(za.y);
    float y2 = (ob.x * inv * wv.z) * silu_f32(zb.x);
    float y3 = (ob.y * inv * wv.w) * silu_f32(zb.y);

    *reinterpret_cast<__nv_bfloat162*>(out + off)     = __floats2bfloat162_rn(y0, y1);
    *reinterpret_cast<__nv_bfloat162*>(out + off + 2) = __floats2bfloat162_rn(y2, y3);
}

// ============================================================================
// 9. Qwen3.8 Full Attention Kernels (24 Q / 4 KV, head_dim = 256, Partial NeoX
//    RoPE dim = 64, Fused QG [24, 2, 256], Sigmoid gate, N_K=32 MMA FlashAttn-2!)
// ============================================================================

KERNEL void bonsai_qk_prep_kv_store_d256_kernel(
    const __nv_bfloat16* __restrict__ qg,
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    const float*         __restrict__ q_norm_w,
    const float*         __restrict__ k_norm_w,
    __nv_bfloat16*       __restrict__ q_out,
    __nv_bfloat16*       __restrict__ k_cache,
    __nv_bfloat16*       __restrict__ v_cache,
    const int*           __restrict__ pos_ptr,
    int pos_offset,
    float eps,
    float rope_theta
) {
    int h = blockIdx.x;
    int row = blockIdx.y;
    int lane = threadIdx.x;
    bool is_q = (h < 24);
    int start_pos = (pos_ptr ? pos_ptr[0] : 0) + pos_offset;
    int pos = start_pos + row;

    const __nv_bfloat16* src = is_q
        ? (qg + (size_t)row * 12288u + (size_t)h * 512u)
        : (k_in + (size_t)row * 1024u + (size_t)(h - 24) * 256u);
    const float* nw = is_q ? q_norm_w : k_norm_w;

    float v[8];
    v[0] = bf16_to_f32(src[lane]);
    v[1] = bf16_to_f32(src[32 + lane]);
    v[2] = bf16_to_f32(src[64 + lane]);
    v[3] = bf16_to_f32(src[96 + lane]);
    v[4] = bf16_to_f32(src[128 + lane]);
    v[5] = bf16_to_f32(src[160 + lane]);
    v[6] = bf16_to_f32(src[192 + lane]);
    v[7] = bf16_to_f32(src[224 + lane]);

    float sq = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) sq = fmaf(v[j], v[j], sq);
    sq = warp_sum_f32(sq);
    float inv = rsqrtf(sq * (1.0f / 256.0f) + eps);

    v[0] *= inv * nw[lane];
    v[1] *= inv * nw[32 + lane];
    v[2] *= inv * nw[64 + lane];
    v[3] *= inv * nw[96 + lane];
    v[4] *= inv * nw[128 + lane];
    v[5] *= inv * nw[160 + lane];
    v[6] *= inv * nw[192 + lane];
    v[7] *= inv * nw[224 + lane];

    double inv_freq = exp(-log((double)rope_theta) * ((double)(2 * lane) / 64.0));
    double angle = (double)pos * inv_freq;
    float s, c;
    sincosf((float)angle, &s, &c);
    float r0 = v[0] * c - v[1] * s;
    float r1 = v[0] * s + v[1] * c;
    v[0] = r0;
    v[1] = r1;

    __nv_bfloat16* dst = is_q
        ? (q_out + ((size_t)row * 24u + (size_t)h) * 256u)
        : (k_cache + ((size_t)pos * 4u + (size_t)(h - 24)) * 256u);

    dst[lane]       = f32_to_bf16(v[0]);
    dst[32 + lane]  = f32_to_bf16(v[1]);
    dst[64 + lane]  = f32_to_bf16(v[2]);
    dst[96 + lane]  = f32_to_bf16(v[3]);
    dst[128 + lane] = f32_to_bf16(v[4]);
    dst[160 + lane] = f32_to_bf16(v[5]);
    dst[192 + lane] = f32_to_bf16(v[6]);
    dst[224 + lane] = f32_to_bf16(v[7]);

    if (!is_q) {
        int hkv = h - 24;
        const __nv_bfloat16* vsrc = v_in + (size_t)row * 1024u + (size_t)hkv * 256u;
        __nv_bfloat16* vdst = v_cache + ((size_t)pos * 4u + (size_t)hkv) * 256u;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            vdst[j * 32 + lane] = vsrc[j * 32 + lane];
        }
    }
}

KERNEL void bonsai_gqa_decode_split_d256_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    float*               __restrict__ part_out,
    float*               __restrict__ part_m,
    float*               __restrict__ part_l,
    const int*           __restrict__ pos_ptr,
    int pos_offset,
    int num_splits
) {
    int sp = blockIdx.x;
    int hkv = blockIdx.y;
    int row = blockIdx.z;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int hq = hkv * 6 + wid;

    int start_pos = (pos_ptr ? pos_ptr[0] : 0) + pos_offset;
    int q_pos = start_pos + row;
    int kv_len = q_pos + 1;
    int chunk = (kv_len + num_splits - 1) / num_splits;
    int k_start = sp * chunk;
    int k_end = min(k_start + chunk, kv_len);

    size_t ml_idx = ((size_t)row * 24u + (size_t)hq) * (size_t)num_splits + (size_t)sp;
    float* pout = part_out + ml_idx * 256u + lane * 8;

    if (k_start >= k_end) {
        if (lane == 0) {
            part_m[ml_idx] = -INFINITY;
            part_l[ml_idx] = 0.0f;
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) pout[j] = 0.0f;
        return;
    }

    const __nv_bfloat16* qp = q + ((size_t)row * 24u + (size_t)hq) * 256u + lane * 8;
    float qv[8];
    {
        uint4 pack = *reinterpret_cast<const uint4*>(qp);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&pack);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(b2[j]);
            qv[2 * j] = f.x * 0.0625f;
            qv[2 * j + 1] = f.y * 0.0625f;
        }
    }

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float m_max = -INFINITY;
    float l_sum = 0.0f;

    for (int kp = k_start; kp < k_end; ++kp) {
        const __nv_bfloat16* kptr = k_cache + ((size_t)kp * 4u + (size_t)hkv) * 256u + lane * 8;
        const __nv_bfloat16* vptr = v_cache + ((size_t)kp * 4u + (size_t)hkv) * 256u + lane * 8;

        uint4 kpack = *reinterpret_cast<const uint4*>(kptr);
        const __nv_bfloat162* kb2 = reinterpret_cast<const __nv_bfloat162*>(&kpack);
        float dot = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 kf = __bfloat1622float2(kb2[j]);
            dot = fmaf(qv[2 * j], kf.x, fmaf(qv[2 * j + 1], kf.y, dot));
        }
        dot = warp_sum_f32(dot);

        float new_m = fmaxf(m_max, dot);
        float alpha = (m_max == -INFINITY) ? 0.0f : expf(m_max - new_m);
        float p = expf(dot - new_m);
        l_sum = fmaf(l_sum, alpha, p);
        m_max = new_m;

        uint4 vpack = *reinterpret_cast<const uint4*>(vptr);
        const __nv_bfloat162* vb2 = reinterpret_cast<const __nv_bfloat162*>(&vpack);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 vf = __bfloat1622float2(vb2[j]);
            acc[2 * j]     = fmaf(acc[2 * j],     alpha, p * vf.x);
            acc[2 * j + 1] = fmaf(acc[2 * j + 1], alpha, p * vf.y);
        }
    }

    if (lane == 0) {
        part_m[ml_idx] = m_max;
        part_l[ml_idx] = l_sum;
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) pout[j] = acc[j];
}

KERNEL void bonsai_gqa_decode_merge_gate_d256_kernel(
    const float*         __restrict__ part_out,
    const float*         __restrict__ part_m,
    const float*         __restrict__ part_l,
    const __nv_bfloat16* __restrict__ qg,
    __nv_bfloat16*       __restrict__ out_bf16,
    int num_splits
) {
    int hq = blockIdx.x;
    int row = blockIdx.y;
    int lane = threadIdx.x;

    size_t base_ml = ((size_t)row * 24u + (size_t)hq) * (size_t)num_splits;
    float m_global = -INFINITY;
    for (int sp = 0; sp < num_splits; ++sp) {
        m_global = fmaxf(m_global, part_m[base_ml + sp]);
    }
    float l_global = 0.0f;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int sp = 0; sp < num_splits; ++sp) {
        float lp = part_l[base_ml + sp];
        if (lp <= 0.0f) continue;
        float w = expf(part_m[base_ml + sp] - m_global);
        l_global = fmaf(lp, w, l_global);
        const float* po = part_out + (base_ml + sp) * 256u + lane * 8;
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[j] = fmaf(po[j], w, acc[j]);
    }
    float inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;

    const __nv_bfloat16* gp = qg + (size_t)row * 12288u + (size_t)hq * 512u + 256u + lane * 8;
    __nv_bfloat16* op = out_bf16 + ((size_t)row * 24u + (size_t)hq) * 256u + lane * 8;
    uint4 gpack = *reinterpret_cast<const uint4*>(gp);
    const __nv_bfloat162* gb2 = reinterpret_cast<const __nv_bfloat162*>(&gpack);
    uint4 opack;
    __nv_bfloat162* ob2 = reinterpret_cast<__nv_bfloat162*>(&opack);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 gf = __bfloat1622float2(gb2[j]);
        float o0 = acc[2 * j]     * inv_l * sigmoid_f32(gf.x);
        float o1 = acc[2 * j + 1] * inv_l * sigmoid_f32(gf.y);
        ob2[j] = __floats2bfloat162_rn(o0, o1);
    }
    *reinterpret_cast<uint4*>(op) = opack;
}

// ============================================================================
// GQA-Grouped (ALL 6 Q-Heads/CTA!) Register-Q BF16 MMA FlashAttention-2 Prefill!
//   - 384 threads = 3 warp-groups x 2 Q-heads/group = ALL 6 Q-heads of 1 KV head!
//   - Cuts K+V memory traffic by 6.0x (1 KV load serves 96 queries!) + N_K = 32!
//   Grid: (ceil_div(M, 16), 4, 1), Block: (384, 1, 1)
// ============================================================================

KERNEL __launch_bounds__(384, 1)
void bonsai_gqa_prefill_d256_kernel(
    const __nv_bfloat16* __restrict__ q,        // [M, 24, 256]
    const __nv_bfloat16* __restrict__ k_cache,  // [max_ctx, 4, 256]
    const __nv_bfloat16* __restrict__ v_cache,  // [max_ctx, 4, 256]
    const __nv_bfloat16* __restrict__ qg,       // [M, 12288]
    __nv_bfloat16*       __restrict__ out_bf16, // [M, 6144]
    int M,
    int start_pos
) {
    __shared__ __nv_bfloat16 sm_kv[32][264];     // 16,896 B (reused K then V!)
    __shared__ float         sm_s[3][4][16][32]; // 24,576 B (reused across h_sub = 0, 1!)
    __shared__ __nv_bfloat16 sm_p[3][16][32];    // 3,072 B
    __shared__ float         sm_alpha[3][16];    // 192 B
    __shared__ float         sm_inv_l[3][2][16]; // 384 B
    // Total static SMEM = 45,120 B (< 48 KiB!)

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int wg  = wid >> 2;    // 0..2 -> handles Q-heads hkv*6 + wg*2 + {0, 1}
    int dw  = wid & 3;     // 0..3 -> owns dims [dw*64 .. dw*64+63]
    int lane = tid & 31;
    int group = lane >> 2;
    int t = lane & 3;

    int q_tile = blockIdx.x * 16;
    int hkv = blockIdx.y;  // 0..3 (1 CTA handles ALL 6 Q-heads of this KV head!)
    int hq_base = hkv * 6 + wg * 2;
    int min_q_pos = start_pos + q_tile;
    int max_q_pos = start_pos + min(q_tile + 15, M - 1);
    int kv_total = max_q_pos + 1;
    int d_base = dw * 64;

    uint32_t qa[2][4][4];
    int r0 = q_tile + group;
    int r1 = r0 + 8;
#pragma unroll
    for (int hs = 0; hs < 2; ++hs) {
        int hq = hq_base + hs;
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int kd = d_base + ks * 16;
            if (r0 < M) {
                const __nv_bfloat16* qp0 = q + ((size_t)r0 * 24u + (size_t)hq) * 256u + kd;
                qa[hs][ks][0] = *reinterpret_cast<const uint32_t*>(qp0 + 2 * t);
                qa[hs][ks][2] = *reinterpret_cast<const uint32_t*>(qp0 + 8 + 2 * t);
            } else {
                qa[hs][ks][0] = 0u; qa[hs][ks][2] = 0u;
            }
            if (r1 < M) {
                const __nv_bfloat16* qp1 = q + ((size_t)r1 * 24u + (size_t)hq) * 256u + kd;
                qa[hs][ks][1] = *reinterpret_cast<const uint32_t*>(qp1 + 2 * t);
                qa[hs][ks][3] = *reinterpret_cast<const uint32_t*>(qp1 + 8 + 2 * t);
            } else {
                qa[hs][ks][1] = 0u; qa[hs][ks][3] = 0u;
            }
        }
    }

    float o_acc[2][8][4];
#pragma unroll
    for (int hs = 0; hs < 2; ++hs) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            o_acc[hs][j][0] = 0.0f; o_acc[hs][j][1] = 0.0f;
            o_acc[hs][j][2] = 0.0f; o_acc[hs][j][3] = 0.0f;
        }
    }

    int local_tid = tid & 127;
    int sm_qr  = local_tid >> 3;
    int sm_sub = local_tid & 7;
    unsigned sm_mask = 0xffu << ((sm_qr & 3) * 8);
    float m_row_log2[2] = {-INFINITY, -INFINITY};
    float l_row[2] = {0.0f, 0.0f};
    const float scale_log2 = 0.0625f * 1.4426950408889634f;

#pragma unroll 1
    for (int k0 = 0; k0 < kv_total; k0 += 32) {
        int tile_n = min(32, kv_total - k0);
        // 1. Load K[tile_n, 256] ONCE for all 6 Q-heads!
        for (int idx = tid; idx < 1024; idx += 384) {
            int kr = idx >> 5;
            int kc = (idx & 31) * 8;
            if (kr < tile_n) {
                *reinterpret_cast<uint4*>(&sm_kv[kr][kc]) = *reinterpret_cast<const uint4*>(
                    k_cache + ((size_t)(k0 + kr) * 4u + (size_t)hkv) * 256u + kc);
            } else {
                *reinterpret_cast<uint4*>(&sm_kv[kr][kc]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        // 2a. Compute QK^T + Softmax for hs = 0 -> store P0 in sm_p (wait: need P0 & P1 after V loads!)
        //     Better: compute QK^T(hs=0) + Softmax(hs=0) -> save P0 in regs? No, load V ONCE after BOTH QK^Ts!
        //     Save P0 in sm_p[wg], P1 in sm_s[wg][0] (reinterpret as bf16 — ZERO extra SMEM!!)!
        __nv_bfloat16 (*sm_p1)[16][32] = reinterpret_cast<__nv_bfloat16 (*)[16][32]>(&sm_s[0][0][0][0]);
        float alpha_reg[2][2]; // [hs][lo/hi]

        // hs = 0: QK^T -> sm_s -> softmax -> sm_p
        {
            float s_tile[4][4];
#pragma unroll
            for (int n8 = 0; n8 < 4; ++n8) {
                s_tile[n8][0] = 0.0f; s_tile[n8][1] = 0.0f; s_tile[n8][2] = 0.0f; s_tile[n8][3] = 0.0f;
            }
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                int kd = d_base + ks * 16;
#pragma unroll
                for (int n8 = 0; n8 < 4; ++n8) {
                    int kr = n8 * 8 + group;
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm_kv[kr][kd + 2 * t]);
                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm_kv[kr][kd + 8 + 2 * t]);
                    mma_bf16_m16n8k16(s_tile[n8], qa[0][ks][0], qa[0][ks][1], qa[0][ks][2], qa[0][ks][3], b0, b1);
                }
            }
#pragma unroll
            for (int n8 = 0; n8 < 4; ++n8) {
                int col = n8 * 8 + 2 * t;
                sm_s[wg][dw][group][col]         = s_tile[n8][0];
                sm_s[wg][dw][group][col + 1]     = s_tile[n8][1];
                sm_s[wg][dw][group + 8][col]     = s_tile[n8][2];
                sm_s[wg][dw][group + 8][col + 1] = s_tile[n8][3];
            }
            __syncthreads();

            int q_pos = start_pos + q_tile + sm_qr;
            bool need_mask = (k0 + 31 > min_q_pos) || (tile_n < 32);
            float sc[4];
            float local_max = -INFINITY;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                int c = sm_sub * 4 + j;
                bool valid = !need_mask || (c < tile_n && (k0 + c) <= q_pos);
                float v = valid
                    ? (sm_s[wg][0][sm_qr][c] + sm_s[wg][1][sm_qr][c] + sm_s[wg][2][sm_qr][c] + sm_s[wg][3][sm_qr][c]) * scale_log2
                    : -INFINITY;
                sc[j] = v;
                local_max = fmaxf(local_max, v);
            }
            local_max = fmaxf(local_max, __shfl_xor_sync(sm_mask, local_max, 1));
            local_max = fmaxf(local_max, __shfl_xor_sync(sm_mask, local_max, 2));
            local_max = fmaxf(local_max, __shfl_xor_sync(sm_mask, local_max, 4));
            float new_m = fmaxf(m_row_log2[0], local_max);
            float alpha = (m_row_log2[0] == -INFINITY || new_m == -INFINITY) ? 0.0f : exp2f(m_row_log2[0] - new_m);
            float p0 = (sc[0] == -INFINITY) ? 0.0f : exp2f(sc[0] - new_m);
            float p1 = (sc[1] == -INFINITY) ? 0.0f : exp2f(sc[1] - new_m);
            float p2 = (sc[2] == -INFINITY) ? 0.0f : exp2f(sc[2] - new_m);
            float p3 = (sc[3] == -INFINITY) ? 0.0f : exp2f(sc[3] - new_m);
            *reinterpret_cast<__nv_bfloat162*>(&sm_p[wg][sm_qr][sm_sub * 4])     = __floats2bfloat162_rn(p0, p1);
            *reinterpret_cast<__nv_bfloat162*>(&sm_p[wg][sm_qr][sm_sub * 4 + 2]) = __floats2bfloat162_rn(p2, p3);
            float p_sum = p0 + p1 + p2 + p3;
            p_sum += __shfl_xor_sync(sm_mask, p_sum, 1);
            p_sum += __shfl_xor_sync(sm_mask, p_sum, 2);
            p_sum += __shfl_xor_sync(sm_mask, p_sum, 4);
            l_row[0] = fmaf(l_row[0], alpha, p_sum);
            m_row_log2[0] = new_m;
            if (sm_sub == 0) {
                sm_alpha[wg][sm_qr] = alpha;
                sm_inv_l[wg][0][sm_qr] = (l_row[0] > 0.0f) ? (1.0f / l_row[0]) : 0.0f;
            }
            __syncthreads();
            alpha_reg[0][0] = sm_alpha[wg][group];
            alpha_reg[0][1] = sm_alpha[wg][group + 8];
        }

        // hs = 1: QK^T -> sm_s -> softmax -> sm_p1 (in sm_s[0..2]) + load V into sm_kv!
        {
            float s_tile[4][4];
#pragma unroll
            for (int n8 = 0; n8 < 4; ++n8) {
                s_tile[n8][0] = 0.0f; s_tile[n8][1] = 0.0f; s_tile[n8][2] = 0.0f; s_tile[n8][3] = 0.0f;
            }
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                int kd = d_base + ks * 16;
#pragma unroll
                for (int n8 = 0; n8 < 4; ++n8) {
                    int kr = n8 * 8 + group;
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm_kv[kr][kd + 2 * t]);
                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm_kv[kr][kd + 8 + 2 * t]);
                    mma_bf16_m16n8k16(s_tile[n8], qa[1][ks][0], qa[1][ks][1], qa[1][ks][2], qa[1][ks][3], b0, b1);
                }
            }
#pragma unroll
            for (int n8 = 0; n8 < 4; ++n8) {
                int col = n8 * 8 + 2 * t;
                sm_s[wg][dw][group][col]         = s_tile[n8][0];
                sm_s[wg][dw][group][col + 1]     = s_tile[n8][1];
                sm_s[wg][dw][group + 8][col]     = s_tile[n8][2];
                sm_s[wg][dw][group + 8][col + 1] = s_tile[n8][3];
            }
            __syncthreads();

            int q_pos = start_pos + q_tile + sm_qr;
            bool need_mask = (k0 + 31 > min_q_pos) || (tile_n < 32);
            float sc[4];
            float local_max = -INFINITY;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                int c = sm_sub * 4 + j;
                bool valid = !need_mask || (c < tile_n && (k0 + c) <= q_pos);
                float v = valid
                    ? (sm_s[wg][0][sm_qr][c] + sm_s[wg][1][sm_qr][c] + sm_s[wg][2][sm_qr][c] + sm_s[wg][3][sm_qr][c]) * scale_log2
                    : -INFINITY;
                sc[j] = v;
                local_max = fmaxf(local_max, v);
            }
            // Load V[tile_n, 256] ONCE for all 6 Q-heads while K is done!
            for (int idx = tid; idx < 1024; idx += 384) {
                int kr = idx >> 5;
                int kc = (idx & 31) * 8;
                if (kr < tile_n) {
                    *reinterpret_cast<uint4*>(&sm_kv[kr][kc]) = *reinterpret_cast<const uint4*>(
                        v_cache + ((size_t)(k0 + kr) * 4u + (size_t)hkv) * 256u + kc);
                } else {
                    *reinterpret_cast<uint4*>(&sm_kv[kr][kc]) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            __syncthreads(); // Ensure all sm_s reads complete before writing sm_p1 into sm_s!

            local_max = fmaxf(local_max, __shfl_xor_sync(sm_mask, local_max, 1));
            local_max = fmaxf(local_max, __shfl_xor_sync(sm_mask, local_max, 2));
            local_max = fmaxf(local_max, __shfl_xor_sync(sm_mask, local_max, 4));
            float new_m = fmaxf(m_row_log2[1], local_max);
            float alpha = (m_row_log2[1] == -INFINITY || new_m == -INFINITY) ? 0.0f : exp2f(m_row_log2[1] - new_m);
            float p0 = (sc[0] == -INFINITY) ? 0.0f : exp2f(sc[0] - new_m);
            float p1 = (sc[1] == -INFINITY) ? 0.0f : exp2f(sc[1] - new_m);
            float p2 = (sc[2] == -INFINITY) ? 0.0f : exp2f(sc[2] - new_m);
            float p3 = (sc[3] == -INFINITY) ? 0.0f : exp2f(sc[3] - new_m);
            *reinterpret_cast<__nv_bfloat162*>(&sm_p1[wg][sm_qr][sm_sub * 4])     = __floats2bfloat162_rn(p0, p1);
            *reinterpret_cast<__nv_bfloat162*>(&sm_p1[wg][sm_qr][sm_sub * 4 + 2]) = __floats2bfloat162_rn(p2, p3);
            float p_sum = p0 + p1 + p2 + p3;
            p_sum += __shfl_xor_sync(sm_mask, p_sum, 1);
            p_sum += __shfl_xor_sync(sm_mask, p_sum, 2);
            p_sum += __shfl_xor_sync(sm_mask, p_sum, 4);
            l_row[1] = fmaf(l_row[1], alpha, p_sum);
            m_row_log2[1] = new_m;
            if (sm_sub == 0) {
                sm_alpha[wg][sm_qr] = alpha;
                sm_inv_l[wg][1][sm_qr] = (l_row[1] > 0.0f) ? (1.0f / l_row[1]) : 0.0f;
            }
            __syncthreads();
            alpha_reg[1][0] = sm_alpha[wg][group];
            alpha_reg[1][1] = sm_alpha[wg][group + 8];
        }

        // 3. Rescale O_w[0..1] and compute PV for BOTH hs=0 and hs=1 sharing EVERY V load!
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            o_acc[0][j][0] *= alpha_reg[0][0]; o_acc[0][j][1] *= alpha_reg[0][0];
            o_acc[0][j][2] *= alpha_reg[0][1]; o_acc[0][j][3] *= alpha_reg[0][1];
            o_acc[1][j][0] *= alpha_reg[1][0]; o_acc[1][j][1] *= alpha_reg[1][0];
            o_acc[1][j][2] *= alpha_reg[1][1]; o_acc[1][j][3] *= alpha_reg[1][1];
        }
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            int k_off = ks * 16;
            uint32_t p0_a0 = *reinterpret_cast<const uint32_t*>(&sm_p[wg][group][k_off + 2 * t]);
            uint32_t p0_a1 = *reinterpret_cast<const uint32_t*>(&sm_p[wg][group + 8][k_off + 2 * t]);
            uint32_t p0_a2 = *reinterpret_cast<const uint32_t*>(&sm_p[wg][group][k_off + 8 + 2 * t]);
            uint32_t p0_a3 = *reinterpret_cast<const uint32_t*>(&sm_p[wg][group + 8][k_off + 8 + 2 * t]);

            uint32_t p1_a0 = *reinterpret_cast<const uint32_t*>(&sm_p1[wg][group][k_off + 2 * t]);
            uint32_t p1_a1 = *reinterpret_cast<const uint32_t*>(&sm_p1[wg][group + 8][k_off + 2 * t]);
            uint32_t p1_a2 = *reinterpret_cast<const uint32_t*>(&sm_p1[wg][group][k_off + 8 + 2 * t]);
            uint32_t p1_a3 = *reinterpret_cast<const uint32_t*>(&sm_p1[wg][group + 8][k_off + 8 + 2 * t]);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                int vc = d_base + j * 8 + group;
                __nv_bfloat162 b0_2 = __halves2bfloat162(sm_kv[k_off + 2 * t][vc],     sm_kv[k_off + 2 * t + 1][vc]);
                __nv_bfloat162 b1_2 = __halves2bfloat162(sm_kv[k_off + 8 + 2 * t][vc], sm_kv[k_off + 8 + 2 * t + 1][vc]);
                uint32_t vb0 = *reinterpret_cast<uint32_t*>(&b0_2);
                uint32_t vb1 = *reinterpret_cast<uint32_t*>(&b1_2);
                mma_bf16_m16n8k16(o_acc[0][j], p0_a0, p0_a1, p0_a2, p0_a3, vb0, vb1);
                mma_bf16_m16n8k16(o_acc[1][j], p1_a0, p1_a1, p1_a2, p1_a3, vb0, vb1);
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int hs = 0; hs < 2; ++hs) {
        int hq = hq_base + hs;
        float inv0 = sm_inv_l[wg][hs][group];
        float inv1 = sm_inv_l[wg][hs][group + 8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            int col = d_base + j * 8 + 2 * t;
            if (r0 < M) {
                const __nv_bfloat16* gp = qg + (size_t)r0 * 12288u + (size_t)hq * 512u + 256u + col;
                float2 gf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(gp));
                __nv_bfloat16* op = out_bf16 + ((size_t)r0 * 24u + (size_t)hq) * 256u + col;
                *reinterpret_cast<__nv_bfloat162*>(op) = __floats2bfloat162_rn(
                    o_acc[hs][j][0] * inv0 * sigmoid_f32(gf.x),
                    o_acc[hs][j][1] * inv0 * sigmoid_f32(gf.y));
            }
            if (r1 < M) {
                const __nv_bfloat16* gp = qg + (size_t)r1 * 12288u + (size_t)hq * 512u + 256u + col;
                float2 gf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(gp));
                __nv_bfloat16* op = out_bf16 + ((size_t)r1 * 24u + (size_t)hq) * 256u + col;
                *reinterpret_cast<__nv_bfloat162*>(op) = __floats2bfloat162_rn(
                    o_acc[hs][j][2] * inv1 * sigmoid_f32(gf.x),
                    o_acc[hs][j][3] * inv1 * sigmoid_f32(gf.y));
            }
        }
    }
}

// ============================================================================
// 10. Fast Argmax + Softmax Top-1 Probability (for MTP p_min early cutoff!)
// ============================================================================

struct ArgmaxProbPart {
    float max_val;
    float sum_exp;
    uint32_t best_id;
    uint32_t pad;
};

KERNEL void bonsai_argmax_prob_part_kernel(
    const float*    __restrict__ logits,
    ArgmaxProbPart* __restrict__ parts,
    int vocab
) {
    __shared__ float sm_max[8];
    __shared__ float sm_sum[8];
    __shared__ uint32_t sm_id[8];

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int stride = gridDim.x * blockDim.x;
    int start = blockIdx.x * blockDim.x + tid;

    float m = -INFINITY;
    float s = 0.0f;
    uint32_t best = 0u;
    for (int i = start; i < vocab; i += stride) {
        float v = logits[i];
        if (v > m) {
            s = (m == -INFINITY) ? 1.0f : fmaf(s, expf(m - v), 1.0f);
            m = v;
            best = (uint32_t)i;
        } else if (m > -INFINITY) {
            s += expf(v - m);
        }
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float om = __shfl_xor_sync(0xffffffffu, m, off);
        float os = __shfl_xor_sync(0xffffffffu, s, off);
        uint32_t ob = __shfl_xor_sync(0xffffffffu, best, off);
        if (om > m || (om == m && ob < best)) {
            s = (m == -INFINITY) ? os : fmaf(s, expf(m - om), os);
            m = om;
            best = ob;
        } else if (om > -INFINITY) {
            s = fmaf(os, expf(om - m), s);
        }
    }
    if (lane == 0) {
        sm_max[wid] = m;
        sm_sum[wid] = s;
        sm_id[wid] = best;
    }
    __syncthreads();
    if (wid == 0) {
        float bm = (lane < 8) ? sm_max[lane] : -INFINITY;
        float bs = (lane < 8) ? sm_sum[lane] : 0.0f;
        uint32_t bi = (lane < 8) ? sm_id[lane] : 0u;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float om = __shfl_xor_sync(0xffffffffu, bm, off);
            float os = __shfl_xor_sync(0xffffffffu, bs, off);
            uint32_t ob = __shfl_xor_sync(0xffffffffu, bi, off);
            if (om > bm || (om == bm && ob < bi)) {
                bs = (bm == -INFINITY) ? os : fmaf(bs, expf(bm - om), os);
                bm = om;
                bi = ob;
            } else if (om > -INFINITY) {
                bs = fmaf(os, expf(om - bm), bs);
            }
        }
        if (lane == 0) {
            parts[blockIdx.x] = ArgmaxProbPart{bm, bs, bi, 0u};
        }
    }
}

KERNEL void bonsai_argmax_prob_merge_kernel(
    const ArgmaxProbPart* __restrict__ parts,
    uint32_t*             __restrict__ out_id,
    float*                __restrict__ out_prob
) {
    __shared__ float sm_max[2];
    __shared__ float sm_sum[2];
    __shared__ uint32_t sm_id[2];

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    ArgmaxProbPart p = parts[tid];
    float m = p.max_val;
    float s = p.sum_exp;
    uint32_t best = p.best_id;

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float om = __shfl_xor_sync(0xffffffffu, m, off);
        float os = __shfl_xor_sync(0xffffffffu, s, off);
        uint32_t ob = __shfl_xor_sync(0xffffffffu, best, off);
        if (om > m || (om == m && ob < best)) {
            s = (m == -INFINITY) ? os : fmaf(s, expf(m - om), os);
            m = om;
            best = ob;
        } else if (om > -INFINITY) {
            s = fmaf(os, expf(om - m), s);
        }
    }
    if (lane == 0) {
        sm_max[wid] = m;
        sm_sum[wid] = s;
        sm_id[wid] = best;
    }
    __syncthreads();
    if (tid == 0) {
        float m0 = sm_max[0], s0 = sm_sum[0];
        uint32_t b0 = sm_id[0];
        float m1 = sm_max[1], s1 = sm_sum[1];
        uint32_t b1 = sm_id[1];
        if (m1 > m0 || (m1 == m0 && b1 < b0)) {
            s0 = (m0 == -INFINITY) ? s1 : fmaf(s0, expf(m0 - m1), s1);
            b0 = b1;
        } else if (m1 > -INFINITY) {
            s0 = fmaf(s1, expf(m1 - m0), s0);
        }
        out_id[0] = b0;
        out_prob[0] = (s0 > 0.0f) ? (1.0f / s0) : 0.0f;
    }
}

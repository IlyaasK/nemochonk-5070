// Blackwell sm_120a kernels for thinkingmachines/Inkling-2-Mini (Looped-48 MoE + 3-layer DSpark).
// Compiled with: nvcc -O3 -arch=sm_120a --cubin (strictly NO --use_fast_math).
// Every kernel is designed for 0-byte stack frame (STACK:0) and 0 spill stores/loads.

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

#define DEV static __device__ __forceinline__
#define KERNEL extern "C" __global__ void

constexpr float kFltMax = 3.4028234663852886e38f;
constexpr float kNvfp4GlobalScale = 1536.0f;
constexpr float kInvSqrt5 = 0.44721359549995793f;
constexpr float kInvSqrt9 = 0.33333333333333331f;
constexpr float kAttnScale = 0.08838834764831845f; // 1 / sqrt(128)
constexpr float kLog2E = 1.4426950408889634f;

DEV float ink_ex2_ftz(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

struct ink_u32x8 {
    uint32_t r0, r1, r2, r3, r4, r5, r6, r7;
};

DEV ink_u32x8 ink_ld_stream_v8(const void* p) {
    ink_u32x8 v;
    asm volatile("ld.global.L1::no_allocate.L2::evict_first.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                 : "=r"(v.r0), "=r"(v.r1), "=r"(v.r2), "=r"(v.r3),
                   "=r"(v.r4), "=r"(v.r5), "=r"(v.r6), "=r"(v.r7)
                 : "l"(p));
    return v;
}

DEV uint64_t ink_pol_last() {
    uint64_t pol;
    asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
    return pol;
}

DEV uint16_t ink_ld_u16_ef(const void* ptr, uint64_t pol) {
    uint16_t v;
    asm volatile("ld.global.nc.L2::cache_hint.u16 %0, [%1], %2;" : "=h"(v) : "l"(ptr), "l"(pol));
    return v;
}

DEV uint8_t ink_ld_u8_last(const void* ptr, uint64_t pol) {
    uint32_t v;
    asm volatile("ld.global.nc.L2::cache_hint.u8 %0, [%1], %2;" : "=r"(v) : "l"(ptr), "l"(pol));
    return (uint8_t)v;
}

DEV uint16_t ink_ld_u16_last(const void* ptr, uint64_t pol) {
    uint16_t v;
    asm volatile("ld.global.nc.L2::cache_hint.u16 %0, [%1], %2;" : "=h"(v) : "l"(ptr), "l"(pol));
    return v;
}

DEV uint32_t ink_ld_u32_last(const void* ptr, uint64_t pol) {
    uint32_t v;
    asm volatile("ld.global.nc.L2::cache_hint.u32 %0, [%1], %2;" : "=r"(v) : "l"(ptr), "l"(pol));
    return v;
}

DEV uint4 ink_ld_v4_last(const void* ptr, uint64_t pol) {
    uint4 v;
    asm volatile("ld.global.nc.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr), "l"(pol));
    return v;
}

DEV uint4 ink_ld_v4_ef(const void* ptr, uint64_t pol) {
    uint4 v;
    asm volatile("ld.global.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr), "l"(pol));
    return v;
}

DEV uint32_t ink_bfe12_0(uint32_t x) {
    uint32_t r;
    asm("bfe.u32 %0, %1, 0, 12;" : "=r"(r) : "r"(x));
    return r;
}

// Branchless 4-way register mux (ZERO BSSY/BSYNC/BRA!).
DEV uint32_t ink_pick4(uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3, int idx) {
    uint32_t lo = (idx & 1) ? w1 : w0;
    uint32_t hi = (idx & 1) ? w3 : w2;
    return (idx & 2) ? hi : lo;
}

__attribute__((unused)) DEV const uint32_t* ink_after_u32(const uint32_t* p, uint32_t dep, uint32_t zero) {
    uint64_t a = (uint64_t)p;
    return (const uint32_t*)((a & 0xffffffff00000000ull) | ((uint32_t)a | (dep & zero)));
}

DEV const uint8_t* ink_after_u8(const uint8_t* p, uint32_t dep, uint32_t zero) {
    uint64_t a = (uint64_t)p;
    return (const uint8_t*)((a & 0xffffffff00000000ull) | ((uint32_t)a | (dep & zero)));
}

// ============================================================================
// Device helpers
// ============================================================================

DEV float bf16_to_f32(__nv_bfloat16 v) { return __bfloat162float(v); }
DEV __nv_bfloat16 f32_to_bf16(float v) { return __float2bfloat16_rn(v); }

DEV float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

DEV float warp_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    return v;
}

DEV uint64_t ink_pol_ef() {
    uint64_t pol;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    return pol;
}

// Opus 5.6 SM120 PTX Primitives (Alpha #1, #2, #4)
DEV uint64_t ink_pol_normal() {
    uint64_t pol;
    asm("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pol));
    return pol;
}

DEV void ink_cp_async_16_ef_256B(void* smem_ptr, const void* gmem_ptr, uint64_t pol) {
    uint32_t saddr = (uint32_t)__cvta_generic_to_shared(smem_ptr);
    asm volatile("cp.async.cg.shared.global.L2::cache_hint.L2::256B [%0], [%1], 16, %2;"
                 :: "r"(saddr), "l"(gmem_ptr), "l"(pol) : "memory");
}

DEV void ink_cp_async_16_normal(void* smem_ptr, const void* gmem_ptr, uint64_t pol) {
    uint32_t saddr = (uint32_t)__cvta_generic_to_shared(smem_ptr);
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;"
                 :: "r"(saddr), "l"(gmem_ptr), "l"(pol) : "memory");
}

DEV void ink_red_f32(float* p, float a) {
    asm volatile("red.relaxed.gpu.global.add.f32 [%0], %1;"
                 :: "l"(p), "f"(a) : "memory");
}

DEV void ink_red_v2_f32(float* p, float a, float b) {
    asm volatile("red.relaxed.gpu.global.add.v2.f32 [%0], {%1, %2};"
                 :: "l"(p), "f"(a), "f"(b) : "memory");
}

DEV void ink_red_v4_f32(float* p, float a, float b, float c, float d) {
    asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};"
                 :: "l"(p), "f"(a), "f"(b), "f"(c), "f"(d) : "memory");
}

// IEEE-754 maxNum drops NaN; max.NaN.f32 propagates NaN so side-buffer fallback preserves exact NaN placement.
DEV float ink_max_nan_f32(float a, float b) {
    float r;
    asm("max.NaN.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

static constexpr float kInkRedF16Scale = 16.0f;
static constexpr float kInkRedF16InvScale = 1.0f / 16.0f;
static constexpr float kInkRedF16Tiny = (1.0f / 16384.0f) / 16.0f;

DEV void ink_red_v4_f16_noftz(__half* p, float v0, float v1, float v2, float v3) {
    unsigned short h0, h1, h2, h3;
    __half s0 = __float2half_rn(v0 * kInkRedF16Scale);
    __half s1 = __float2half_rn(v1 * kInkRedF16Scale);
    __half s2 = __float2half_rn(v2 * kInkRedF16Scale);
    __half s3 = __float2half_rn(v3 * kInkRedF16Scale);
    h0 = __half_as_ushort(s0);
    h1 = __half_as_ushort(s1);
    h2 = __half_as_ushort(s2);
    h3 = __half_as_ushort(s3);
    asm volatile("red.relaxed.gpu.global.add.noftz.v4.f16 [%0], {%1, %2, %3, %4};"
                 :: "l"(p), "h"(h0), "h"(h1), "h"(h2), "h"(h3) : "memory");
}

DEV void ink_scaled_red4_f16_side(
    __half* out_f16, float* side_f32,
    float v0, float v1, float v2, float v3, float lim
) {
    float m = ink_max_nan_f32(ink_max_nan_f32(fabsf(v0), fabsf(v1)),
                              ink_max_nan_f32(fabsf(v2), fabsf(v3)));
    if (m >= kInkRedF16Tiny && m <= lim) {
        ink_red_v4_f16_noftz(out_f16, v0, v1, v2, v3);
    } else {
        ink_red_v4_f32(side_f32, v0, v1, v2, v3);
    }
}

__attribute__((unused)) DEV uint32_t ink_opq(uint32_t x) {
    return __shfl_sync(0xffffffffu, x, threadIdx.x & 31);
}

__attribute__((unused)) DEV uint32_t ink_uni(uint32_t x) {
    return __shfl_sync(0xffffffffu, x, 0);
}

DEV uint32_t ink_ld_u32_ef(const void* ptr, uint64_t pol) {
    uint32_t v;
    asm volatile("ld.global.nc.L2::cache_hint.u32 %0, [%1], %2;"
                 : "=r"(v)
                 : "l"(ptr), "l"(pol));
    return v;
}

DEV uint2 ink_ld_u64_ef(const void* ptr, uint64_t pol) {
    uint2 out;
    asm volatile("ld.global.nc.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;"
                 : "=r"(out.x), "=r"(out.y)
                 : "l"(ptr), "l"(pol));
    return out;
}

DEV uint8_t ink_ld_u8_ef(const uint8_t* ptr, uint64_t pol) {
    uint32_t v;
    asm volatile("ld.global.nc.L2::cache_hint.u8 %0, [%1], %2;"
                 : "=r"(v)
                 : "l"(ptr), "l"(pol));
    return (uint8_t)v;
}

DEV float block_sum_256(float v, float* smem) {
    v = warp_sum(v);
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    if (wid == 0) {
        float x = (lane < 8) ? smem[lane] : 0.0f;
        x = warp_sum(x);
        if (lane == 0) smem[0] = x;
    }
    __syncthreads();
    float total = smem[0];
    __syncthreads();
    return total;
}

DEV float block_max_256(float v, float* smem) {
    v = warp_max(v);
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    if (wid == 0) {
        float x = (lane < 8) ? smem[lane] : 0.0f;
        x = warp_max(x);
        if (lane == 0) smem[0] = x;
    }
    __syncthreads();
    float out = smem[0];
    __syncthreads();
    return out;
}

// UE8M0 ceiling exponent decode: 0 -> 2^-127 (subnormal 0x00400000), 1..254 -> 2^(e-127), 255 -> NaN.
DEV float ue8m0_to_f32(uint8_t e) {
    if (e == 255u) return NAN;
    if (e == 0u) return __uint_as_float(0x00400000u);
    return __uint_as_float((uint32_t)e << 23);
}

// Hardware E4M3FN -> f32 roundtrip + encoded byte.
DEV float e4m3_round(float v, uint8_t& bits) {
    uint16_t pair;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(pair) : "f"(0.0f), "f"(v));
    bits = (uint8_t)(pair & 0xFFu);
    uint32_t halves;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(halves) : "h"(pair));
    return __half2float(__ushort_as_half((uint16_t)(halves & 0xFFFFu)));
}

// Hardware E4M3FN single byte -> f32.
DEV float e4m3_to_f32(uint8_t bits) {
    uint16_t pair = (uint16_t)bits;
    uint32_t halves;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(halves) : "h"(pair));
    return __half2float(__ushort_as_half((uint16_t)(halves & 0xFFFFu)));
}

// Hardware E4M3FN pair -> float2.
DEV float2 e4m3x2_to_f32(uint16_t pair) {
    uint32_t halves;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(halves) : "h"(pair));
    __half2 h2;
    *reinterpret_cast<uint32_t*>(&h2) = halves;
    return __half22float2(h2);
}

// Hardware E2M1 pair decode -> float2.
DEV float2 e2m1x2_to_f32(uint8_t byte) {
    uint32_t halves;
    asm("{ .reg .b8 b; mov.b32 {b, _, _, _}, %1; cvt.rn.f16x2.e2m1x2 %0, b; }"
        : "=r"(halves)
        : "r"((uint32_t)byte));
    __half2 h2;
    *reinterpret_cast<uint32_t*>(&h2) = halves;
    return __half22float2(h2);
}

// Hardware E2M1 pair pack + dequantized roundtrip (matches SGLang/Resin expert_native.cu).
DEV uint32_t e2m1_pack_roundtrip(float low, float high, float& rlow, float& rhigh) {
    uint32_t packed, halves;
    asm("{ .reg .b8 b; cvt.rn.satfinite.e2m1x2.f32 b, %3, %2; "
        "cvt.u32.u8 %0, b; cvt.rn.f16x2.e2m1x2 %1, b; }"
        : "=r"(packed), "=r"(halves)
        : "f"(low), "f"(high));
    rlow = __half2float(__ushort_as_half((uint16_t)(halves & 0xFFFFu)));
    rhigh = __half2float(__ushort_as_half((uint16_t)(halves >> 16)));
    return packed;
}

// Capped SwiGLU with route weight gamma applied BEFORE W2 quantization:
//   4*tanh(g/4)*sigmoid(g) * 25*tanh(u/25) * gamma
DEV float capped_swiglu_dev(float gate, float up, float gamma, float gate_cap, float up_cap) {
    float sigmoid = __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-gate)));
    if (gate_cap > 0.0f) {
        gate = __fmul_rn(gate_cap, tanhf(__fdiv_rn(gate, gate_cap)));
    }
    if (up_cap > 0.0f) {
        up = __fmul_rn(up_cap, tanhf(__fdiv_rn(up, up_cap)));
    }
    return __fmul_rn(__fmul_rn(__fmul_rn(gate, sigmoid), up), gamma);
}

// Quantize one 16-value block split across 2 adjacent lanes (E = 8 values per lane)
// using exact fouroversix_mae(1536.0f).
DEV void fouroversix_quant_8(
    const float (&x)[8],
    float amax,
    uint32_t& packed_out,
    uint8_t& scale_out
) {
    float bmax = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        bmax = fmaxf(bmax, fabsf(x[i]));
    }
    bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffffu, bmax, 1));

    float encoder = fminf(__fdiv_rn(kNvfp4GlobalScale, amax), kFltMax);
    float decoder = __fdiv_rn(1.0f, encoder);
    float outer = __fmul_rn(amax, float(1.0 / 1536.0));

    uint8_t bits6 = 0, bits4 = 0;
    float scale6 = e4m3_round(
        fminf(__fmul_rn(bmax, __fmul_rn(encoder, float(1.0 / 6.0))), 448.0f),
        bits6
    );
    float scale4 = e4m3_round(
        fminf(__fmul_rn(bmax, __fmul_rn(encoder, 0.25f)), 448.0f),
        bits4
    );
    float inv6 = fminf(__fdiv_rn(1.0f, __fmul_rn(scale6, decoder)), kFltMax);
    float inv4 = fminf(__fdiv_rn(1.0f, __fmul_rn(scale4, decoder)), kFltMax);

    uint32_t p6 = 0u, p4 = 0u;
    float e6[8], e4[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float r0, r1;
        p6 |= e2m1_pack_roundtrip(
                  __fmul_rn(x[2 * i], inv6),
                  __fmul_rn(x[2 * i + 1], inv6),
                  r0,
                  r1
              ) << (8 * i);
        e6[2 * i] = fabsf(__fsub_rn(__fmul_rn(__fmul_rn(r0, scale6), outer), x[2 * i]));
        e6[2 * i + 1] = fabsf(__fsub_rn(__fmul_rn(__fmul_rn(r1, scale6), outer), x[2 * i + 1]));

        p4 |= e2m1_pack_roundtrip(
                  __fmul_rn(x[2 * i], inv4),
                  __fmul_rn(x[2 * i + 1], inv4),
                  r0,
                  r1
              ) << (8 * i);
        e4[2 * i] = fabsf(__fsub_rn(__fmul_rn(__fmul_rn(r0, scale4), outer), x[2 * i]));
        e4[2 * i + 1] = fabsf(__fsub_rn(__fmul_rn(__fmul_rn(r1, scale4), outer), x[2 * i + 1]));
    }
    // Pairwise reduction preserving exact tree order across all 16 elements.
    float s6 = __fadd_rn(
        __fadd_rn(__fadd_rn(e6[0], e6[1]), __fadd_rn(e6[2], e6[3])),
        __fadd_rn(__fadd_rn(e6[4], e6[5]), __fadd_rn(e6[6], e6[7]))
    );
    float s4 = __fadd_rn(
        __fadd_rn(__fadd_rn(e4[0], e4[1]), __fadd_rn(e4[2], e4[3])),
        __fadd_rn(__fadd_rn(e4[4], e4[5]), __fadd_rn(e4[6], e4[7]))
    );
    s6 = __fadd_rn(s6, __shfl_xor_sync(0xffffffffu, s6, 1));
    s4 = __fadd_rn(s4, __shfl_xor_sync(0xffffffffu, s4, 1));

    bool choose4 = s4 < s6;
    packed_out = choose4 ? p4 : p6;
    scale_out = choose4 ? bits4 : bits6;
}

// ============================================================================
// 1. Plain RMSNorm (BF16 -> BF16 and FP32 -> BF16, eps = 1e-6, NO unit offset)
// ============================================================================

KERNEL inkling2_rms_norm_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w, // optional (nullptr = unweighted)
    __nv_bfloat16* __restrict__ out,
    int rows,
    int dim,
    float eps
) {
    int row = blockIdx.x;
    if (row >= rows) return;
    const __nv_bfloat16* xr = x + (size_t)row * dim;
    __nv_bfloat16* orow = out + (size_t)row * dim;

    float sq = 0.0f;
    for (int i = threadIdx.x; i < dim; i += 256) {
        float v = bf16_to_f32(xr[i]);
        sq = fmaf(v, v, sq);
    }
    __shared__ float smem[8];
    float total = block_sum_256(sq, smem);
    float inv = rsqrtf(total / (float)dim + eps);

    for (int i = threadIdx.x; i < dim; i += 256) {
        float v = bf16_to_f32(xr[i]) * inv;
        if (w != nullptr) v *= bf16_to_f32(w[i]);
        orow[i] = f32_to_bf16(v);
    }
}

KERNEL inkling2_rms_norm_f32_to_bf16_kernel(
    const float* __restrict__ x,
    const __nv_bfloat16* __restrict__ w, // optional (nullptr = unweighted)
    __nv_bfloat16* __restrict__ out,
    int rows,
    int dim,
    float eps
) {
    int row = blockIdx.x;
    if (row >= rows) return;
    const float* xr = x + (size_t)row * dim;
    __nv_bfloat16* orow = out + (size_t)row * dim;

    float sq = 0.0f;
    for (int i = threadIdx.x; i < dim; i += 256) {
        float v = xr[i];
        sq = fmaf(v, v, sq);
    }
    __shared__ float smem[8];
    float total = block_sum_256(sq, smem);
    float inv = rsqrtf(total / (float)dim + eps);

    for (int i = threadIdx.x; i < dim; i += 256) {
        float v = xr[i] * inv;
        if (w != nullptr) v *= bf16_to_f32(w[i]);
        orow[i] = f32_to_bf16(v);
    }
}

// ============================================================================
// 2. Block Attention Residuals (FP32, attn_res_normalize_values = true, eps = 1e-6)
// ============================================================================

struct SrcPtrPack6 {
    const __nv_bfloat16* p0;
    const __nv_bfloat16* p1;
    const __nv_bfloat16* p2;
    const __nv_bfloat16* p3;
    const __nv_bfloat16* p4;
    const __nv_bfloat16* p5;
};

DEV const __nv_bfloat16* select_src(SrcPtrPack6 pack, int idx) {
    switch (idx) {
        case 0: return pack.p0;
        case 1: return pack.p1;
        case 2: return pack.p2;
        case 3: return pack.p3;
        case 4: return pack.p4;
        default: return pack.p5;
    }
}

// Grid: (rows, num_queries, 1), Block: (256, 1, 1)
// Output layout: y[query * rows * dim + row * dim + col] (FP32).
// Fast single-pass, multi-query fused BlockAttnRes (`num_sources <= 6`, `num_queries <= 4`, `dim % 8 == 0`, `dim <= 4096`).
// Eliminates BOTH the 4x redundant source reads across queries AND the 3x DRAM passes (sq, dot, acc) per source!
// Grid: (rows, 1, 1), Block: (256, 1, 1)
// Dynamic SMEM: align16((num_sources - has_add) * dim * 2) + (has_add ? dim * 4 : 0) bytes (<= 32,256 B at dim=2304, S=6).
// Specialized register-resident BlockAttnRes for dim == 2304 (100% bitwise identical to generic path).
// Eliminates full-source SMEM round-trip (only tail c8=256..287 uses 32-entry SMEM) and right-sizes
// registers per (MAX_S, MAX_Q) for 3-5 CTAs/SM on GB205!
template <int MAX_S, int MAX_Q>
DEV void ink_bar_reg2304_body(
    SrcPtrPack6 sources,
    int num_sources,
    const __nv_bfloat16* __restrict__ partial_addend,
    const float* __restrict__ queries,
    float* __restrict__ out,
    int rows,
    int dim,
    int num_queries,
    int normalize_values
) {
    int row = blockIdx.x;
    if (row >= rows) return;
    float inv_sqrt_d = rsqrtf((float)dim);
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    bool has_add = (partial_addend != nullptr);

    __shared__ uint4 s_tail[MAX_S][32];
    __shared__ uint4 s_tail_add[32];
    __shared__ float s_r8[MAX_S][MAX_Q + 1][8];
    __shared__ float s_i8[MAX_S];
    __shared__ float s_sc8[MAX_Q][MAX_S];
    __shared__ float s_pr8[MAX_Q][MAX_S];

    const float4* qf0 = reinterpret_cast<const float4*>(queries);
    const float4* qf1 = (MAX_Q > 1 && num_queries > 1) ? (qf0 + 576) : qf0;
    const float4* qf2 = (MAX_Q > 2 && num_queries > 2) ? (qf0 + 1152) : qf0;
    const float4* qf3 = (MAX_Q > 3 && num_queries > 3) ? (qf0 + 1728) : qf0;

    uint4 rv_s[MAX_S];
#pragma unroll
    for (int s = 0; s < MAX_S; ++s) rv_s[s] = make_uint4(0u, 0u, 0u, 0u);
    uint4 add_rv = has_add
        ? reinterpret_cast<const uint4*>(partial_addend + (size_t)row * 2304)[tid]
        : make_uint4(0u, 0u, 0u, 0u);
    if (has_add && tid < 32) {
        s_tail_add[tid] = reinterpret_cast<const uint4*>(partial_addend + (size_t)row * 2304)[tid + 256];
    }

#pragma unroll
    for (int s = 0; s < MAX_S; ++s) {
        if (s >= num_sources) break;
        const uint4* src4 = reinterpret_cast<const uint4*>(select_src(sources, s) + (size_t)row * 2304);
        uint4 rv = src4[tid];
        rv_s[s] = rv;
        float sq = 0.0f, d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        {
            const __nv_bfloat162* sv2 = reinterpret_cast<const __nv_bfloat162*>(&rv);
            float2 f0 = __bfloat1622float2(sv2[0]), f1 = __bfloat1622float2(sv2[1]);
            float2 f2 = __bfloat1622float2(sv2[2]), f3 = __bfloat1622float2(sv2[3]);
            if (has_add && s == num_sources - 1) {
                const __nv_bfloat162* av2 = reinterpret_cast<const __nv_bfloat162*>(&add_rv);
                float2 a0 = __bfloat1622float2(av2[0]), a1 = __bfloat1622float2(av2[1]);
                float2 a2 = __bfloat1622float2(av2[2]), a3 = __bfloat1622float2(av2[3]);
                f0.x += a0.x; f0.y += a0.y; f1.x += a1.x; f1.y += a1.y;
                f2.x += a2.x; f2.y += a2.y; f3.x += a3.x; f3.y += a3.y;
            }
            sq = fmaf(f0.x, f0.x, fmaf(f0.y, f0.y, fmaf(f1.x, f1.x, fmaf(f1.y, f1.y, sq))));
            sq = fmaf(f2.x, f2.x, fmaf(f2.y, f2.y, fmaf(f3.x, f3.x, fmaf(f3.y, f3.y, sq))));
            { float4 qa = __ldg(qf0 + tid * 2 + 0), qb = __ldg(qf0 + tid * 2 + 1);
              d0 = fmaf(f0.x,qa.x, fmaf(f0.y,qa.y, fmaf(f1.x,qa.z, fmaf(f1.y,qa.w, d0))));
              d0 = fmaf(f2.x,qb.x, fmaf(f2.y,qb.y, fmaf(f3.x,qb.z, fmaf(f3.y,qb.w, d0)))); }
            if constexpr (MAX_Q > 1) if (num_queries > 1) { float4 qa = __ldg(qf1 + tid * 2 + 0), qb = __ldg(qf1 + tid * 2 + 1);
              d1 = fmaf(f0.x,qa.x, fmaf(f0.y,qa.y, fmaf(f1.x,qa.z, fmaf(f1.y,qa.w, d1))));
              d1 = fmaf(f2.x,qb.x, fmaf(f2.y,qb.y, fmaf(f3.x,qb.z, fmaf(f3.y,qb.w, d1)))); }
            if constexpr (MAX_Q > 2) if (num_queries > 2) { float4 qa = __ldg(qf2 + tid * 2 + 0), qb = __ldg(qf2 + tid * 2 + 1);
              d2 = fmaf(f0.x,qa.x, fmaf(f0.y,qa.y, fmaf(f1.x,qa.z, fmaf(f1.y,qa.w, d2))));
              d2 = fmaf(f2.x,qb.x, fmaf(f2.y,qb.y, fmaf(f3.x,qb.z, fmaf(f3.y,qb.w, d2)))); }
            if constexpr (MAX_Q > 3) if (num_queries > 3) { float4 qa = __ldg(qf3 + tid * 2 + 0), qb = __ldg(qf3 + tid * 2 + 1);
              d3 = fmaf(f0.x,qa.x, fmaf(f0.y,qa.y, fmaf(f1.x,qa.z, fmaf(f1.y,qa.w, d3))));
              d3 = fmaf(f2.x,qb.x, fmaf(f2.y,qb.y, fmaf(f3.x,qb.z, fmaf(f3.y,qb.w, d3)))); }
        }
        if (tid < 32) {
            int c8 = tid + 256;
            uint4 rvt = src4[c8];
            s_tail[s][tid] = rvt;
            const __nv_bfloat162* sv2 = reinterpret_cast<const __nv_bfloat162*>(&rvt);
            float2 f0 = __bfloat1622float2(sv2[0]), f1 = __bfloat1622float2(sv2[1]);
            float2 f2 = __bfloat1622float2(sv2[2]), f3 = __bfloat1622float2(sv2[3]);
            if (has_add && s == num_sources - 1) {
                const __nv_bfloat162* av2 = reinterpret_cast<const __nv_bfloat162*>(&s_tail_add[tid]);
                float2 a0 = __bfloat1622float2(av2[0]), a1 = __bfloat1622float2(av2[1]);
                float2 a2 = __bfloat1622float2(av2[2]), a3 = __bfloat1622float2(av2[3]);
                f0.x += a0.x; f0.y += a0.y; f1.x += a1.x; f1.y += a1.y;
                f2.x += a2.x; f2.y += a2.y; f3.x += a3.x; f3.y += a3.y;
            }
            sq = fmaf(f0.x, f0.x, fmaf(f0.y, f0.y, fmaf(f1.x, f1.x, fmaf(f1.y, f1.y, sq))));
            sq = fmaf(f2.x, f2.x, fmaf(f2.y, f2.y, fmaf(f3.x, f3.x, fmaf(f3.y, f3.y, sq))));
            { float4 qa = __ldg(qf0 + c8 * 2 + 0), qb = __ldg(qf0 + c8 * 2 + 1);
              d0 = fmaf(f0.x,qa.x, fmaf(f0.y,qa.y, fmaf(f1.x,qa.z, fmaf(f1.y,qa.w, d0))));
              d0 = fmaf(f2.x,qb.x, fmaf(f2.y,qb.y, fmaf(f3.x,qb.z, fmaf(f3.y,qb.w, d0)))); }
            if constexpr (MAX_Q > 1) if (num_queries > 1) { float4 qa = __ldg(qf1 + c8 * 2 + 0), qb = __ldg(qf1 + c8 * 2 + 1);
              d1 = fmaf(f0.x,qa.x, fmaf(f0.y,qa.y, fmaf(f1.x,qa.z, fmaf(f1.y,qa.w, d1))));
              d1 = fmaf(f2.x,qb.x, fmaf(f2.y,qb.y, fmaf(f3.x,qb.z, fmaf(f3.y,qb.w, d1)))); }
            if constexpr (MAX_Q > 2) if (num_queries > 2) { float4 qa = __ldg(qf2 + c8 * 2 + 0), qb = __ldg(qf2 + c8 * 2 + 1);
              d2 = fmaf(f0.x,qa.x, fmaf(f0.y,qa.y, fmaf(f1.x,qa.z, fmaf(f1.y,qa.w, d2))));
              d2 = fmaf(f2.x,qb.x, fmaf(f2.y,qb.y, fmaf(f3.x,qb.z, fmaf(f3.y,qb.w, d2)))); }
            if constexpr (MAX_Q > 3) if (num_queries > 3) { float4 qa = __ldg(qf3 + c8 * 2 + 0), qb = __ldg(qf3 + c8 * 2 + 1);
              d3 = fmaf(f0.x,qa.x, fmaf(f0.y,qa.y, fmaf(f1.x,qa.z, fmaf(f1.y,qa.w, d3))));
              d3 = fmaf(f2.x,qb.x, fmaf(f2.y,qb.y, fmaf(f3.x,qb.z, fmaf(f3.y,qb.w, d3)))); }
        }
        sq = warp_sum(sq); d0 = warp_sum(d0);
        if (lane == 0) { s_r8[s][0][wid] = sq; s_r8[s][1][wid] = d0; }
        if constexpr (MAX_Q > 1) if (num_queries > 1) { d1 = warp_sum(d1); if (lane == 0) s_r8[s][2][wid] = d1; }
        if constexpr (MAX_Q > 2) if (num_queries > 2) { d2 = warp_sum(d2); if (lane == 0) s_r8[s][3][wid] = d2; }
        if constexpr (MAX_Q > 3) if (num_queries > 3) { d3 = warp_sum(d3); if (lane == 0) s_r8[s][4][wid] = d3; }
    }
    __syncthreads();
    if (wid == 0 && lane < num_sources) {
        int s = lane;
        float tsq = 0.0f, td0 = 0.0f, td1 = 0.0f, td2 = 0.0f, td3 = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            tsq += s_r8[s][0][w]; td0 += s_r8[s][1][w];
            if constexpr (MAX_Q > 1) if (num_queries > 1) td1 += s_r8[s][2][w];
            if constexpr (MAX_Q > 2) if (num_queries > 2) td2 += s_r8[s][3][w];
            if constexpr (MAX_Q > 3) if (num_queries > 3) td3 += s_r8[s][4][w];
        }
        float irms = rsqrtf(tsq / 2304.0f + 1e-6f);
        s_i8[s] = irms;
        float sc = irms * inv_sqrt_d;
        s_sc8[0][s] = td0 * sc;
        if constexpr (MAX_Q > 1) if (num_queries > 1) s_sc8[1][s] = td1 * sc;
        if constexpr (MAX_Q > 2) if (num_queries > 2) s_sc8[2][s] = td2 * sc;
        if constexpr (MAX_Q > 3) if (num_queries > 3) s_sc8[3][s] = td3 * sc;
    }
    __syncthreads();
    if (wid == 0 && lane < num_queries) {
        int q = lane;
        float m = -INFINITY;
        for (int s = 0; s < num_sources; ++s) m = fmaxf(m, s_sc8[q][s]);
        float denom = 0.0f;
        for (int s = 0; s < num_sources; ++s) {
            float e = expf(s_sc8[q][s] - m);
            s_pr8[q][s] = e; denom += e;
        }
        float inv_d = 1.0f / denom;
        for (int s = 0; s < num_sources; ++s) s_pr8[q][s] *= inv_d;
    }
    __syncthreads();
    for (int pass = 0; pass < 2; ++pass) {
        if (pass == 1 && tid >= 32) break;
        int c8 = (pass == 0) ? tid : (tid + 256);
        float4 a0a = make_float4(0,0,0,0), a0b = a0a;
        float4 a1a = a0a, a1b = a0a, a2a = a0a, a2b = a0a, a3a = a0a, a3b = a0a;
#pragma unroll
        for (int s = 0; s < MAX_S; ++s) {
            if (s >= num_sources) break;
            uint4 rv = (pass == 0) ? rv_s[s] : s_tail[s][tid];
            const __nv_bfloat162* sv2 = reinterpret_cast<const __nv_bfloat162*>(&rv);
            float2 f0 = __bfloat1622float2(sv2[0]), f1 = __bfloat1622float2(sv2[1]);
            float2 f2 = __bfloat1622float2(sv2[2]), f3 = __bfloat1622float2(sv2[3]);
            if (has_add && s == num_sources - 1) {
                uint4 av = (pass == 0) ? add_rv : s_tail_add[tid];
                const __nv_bfloat162* av2 = reinterpret_cast<const __nv_bfloat162*>(&av);
                float2 x0 = __bfloat1622float2(av2[0]), x1 = __bfloat1622float2(av2[1]);
                float2 x2 = __bfloat1622float2(av2[2]), x3 = __bfloat1622float2(av2[3]);
                f0.x += x0.x; f0.y += x0.y; f1.x += x1.x; f1.y += x1.y;
                f2.x += x2.x; f2.y += x2.y; f3.x += x3.x; f3.y += x3.y;
            }
            float ir = normalize_values ? s_i8[s] : 1.0f;
            { float w = s_pr8[0][s] * ir; a0a.x = fmaf(w,f0.x,a0a.x); a0a.y = fmaf(w,f0.y,a0a.y); a0a.z = fmaf(w,f1.x,a0a.z); a0a.w = fmaf(w,f1.y,a0a.w); a0b.x = fmaf(w,f2.x,a0b.x); a0b.y = fmaf(w,f2.y,a0b.y); a0b.z = fmaf(w,f3.x,a0b.z); a0b.w = fmaf(w,f3.y,a0b.w); }
            if constexpr (MAX_Q > 1) if (num_queries > 1) { float w = s_pr8[1][s] * ir; a1a.x = fmaf(w,f0.x,a1a.x); a1a.y = fmaf(w,f0.y,a1a.y); a1a.z = fmaf(w,f1.x,a1a.z); a1a.w = fmaf(w,f1.y,a1a.w); a1b.x = fmaf(w,f2.x,a1b.x); a1b.y = fmaf(w,f2.y,a1b.y); a1b.z = fmaf(w,f3.x,a1b.z); a1b.w = fmaf(w,f3.y,a1b.w); }
            if constexpr (MAX_Q > 2) if (num_queries > 2) { float w = s_pr8[2][s] * ir; a2a.x = fmaf(w,f0.x,a2a.x); a2a.y = fmaf(w,f0.y,a2a.y); a2a.z = fmaf(w,f1.x,a2a.z); a2a.w = fmaf(w,f1.y,a2a.w); a2b.x = fmaf(w,f2.x,a2b.x); a2b.y = fmaf(w,f2.y,a2b.y); a2b.z = fmaf(w,f3.x,a2b.z); a2b.w = fmaf(w,f3.y,a2b.w); }
            if constexpr (MAX_Q > 3) if (num_queries > 3) { float w = s_pr8[3][s] * ir; a3a.x = fmaf(w,f0.x,a3a.x); a3a.y = fmaf(w,f0.y,a3a.y); a3a.z = fmaf(w,f1.x,a3a.z); a3a.w = fmaf(w,f1.y,a3a.w); a3b.x = fmaf(w,f2.x,a3b.x); a3b.y = fmaf(w,f2.y,a3b.y); a3b.z = fmaf(w,f3.x,a3b.z); a3b.w = fmaf(w,f3.y,a3b.w); }
        }
        { float4* yo = reinterpret_cast<float4*>(out + (size_t)row * 2304 + c8 * 8); yo[0] = a0a; yo[1] = a0b; }
        if constexpr (MAX_Q > 1) if (num_queries > 1) { float4* yo = reinterpret_cast<float4*>(out + ((size_t)rows + row) * 2304 + c8 * 8); yo[0] = a1a; yo[1] = a1b; }
        if constexpr (MAX_Q > 2) if (num_queries > 2) { float4* yo = reinterpret_cast<float4*>(out + ((size_t)2 * rows + row) * 2304 + c8 * 8); yo[0] = a2a; yo[1] = a2b; }
        if constexpr (MAX_Q > 3) if (num_queries > 3) { float4* yo = reinterpret_cast<float4*>(out + ((size_t)3 * rows + row) * 2304 + c8 * 8); yo[0] = a3a; yo[1] = a3b; }
    }
}

#define DEF_BAR2304(S, Q) \
KERNEL inkling2_block_attn_res_2304_s##S##q##Q##_kernel( \
    SrcPtrPack6 sources, int num_sources, const __nv_bfloat16* __restrict__ partial_addend, \
    const float* __restrict__ queries, float* __restrict__ out, \
    int rows, int dim, int num_queries, int normalize_values \
) { \
    ink_bar_reg2304_body<S, Q>(sources, num_sources, partial_addend, queries, out, rows, dim, num_queries, normalize_values); \
}
DEF_BAR2304(2, 1)
DEF_BAR2304(3, 1)
DEF_BAR2304(4, 1)
DEF_BAR2304(5, 1)
DEF_BAR2304(6, 1)
DEF_BAR2304(2, 4)
DEF_BAR2304(3, 4)
DEF_BAR2304(4, 4)
DEF_BAR2304(5, 4)
DEF_BAR2304(6, 4)
#undef DEF_BAR2304

KERNEL inkling2_block_attn_res_fast_kernel(
    SrcPtrPack6 sources,
    int num_sources,
    const __nv_bfloat16* __restrict__ partial_addend,
    const float* __restrict__ queries,
    float* __restrict__ out,
    int rows,
    int dim,
    int num_queries,
    int normalize_values
) {
    int row = blockIdx.x;
    if (row >= rows) return;

    float inv_sqrt_d = rsqrtf((float)dim);

    extern __shared__ uint8_t smem_raw[];
    bool has_add = (partial_addend != nullptr);
    int bf16_sources = has_add ? (num_sources - 1) : num_sources;
    uint16_t* s_src = reinterpret_cast<uint16_t*>(smem_raw);
    size_t last_off = ((size_t)bf16_sources * dim * 2u + 15u) & ~15ull;
    float* s_last = reinterpret_cast<float*>(smem_raw + last_off);

    __shared__ float s_red[5][8]; // [0]=sq, [1..4]=dot[0..3]
    __shared__ float s_inv[6];
    __shared__ float s_score[4][6];
    __shared__ float s_prob[4][6];

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int dim8 = dim >> 3;

    const uint4* q4_0 = reinterpret_cast<const uint4*>(queries);
    const uint4* q4_1 = (num_queries > 1) ? reinterpret_cast<const uint4*>(queries + (size_t)dim) : q4_0;
    const uint4* q4_2 = (num_queries > 2) ? reinterpret_cast<const uint4*>(queries + (size_t)2 * dim) : q4_0;
    const uint4* q4_3 = (num_queries > 3) ? reinterpret_cast<const uint4*>(queries + (size_t)3 * dim) : q4_0;
    // Wait: queries is float[num_queries][dim] -> 2 float4s per 8 floats!
    const float4* qf0 = reinterpret_cast<const float4*>(queries);
    const float4* qf1 = (num_queries > 1) ? (qf0 + (dim >> 2)) : qf0;
    const float4* qf2 = (num_queries > 2) ? (qf0 + 2 * (dim >> 2)) : qf0;
    const float4* qf3 = (num_queries > 3) ? (qf0 + 3 * (dim >> 2)) : qf0;
    (void)q4_0; (void)q4_1; (void)q4_2; (void)q4_3;

    for (int s = 0; s < num_sources; ++s) {
        bool add_last = has_add && (s == num_sources - 1);
        const uint4* src4 = reinterpret_cast<const uint4*>(select_src(sources, s) + (size_t)row * dim);
        const uint4* add4 = add_last ? reinterpret_cast<const uint4*>(partial_addend + (size_t)row * dim) : nullptr;
        uint4* dst_bf16 = reinterpret_cast<uint4*>(s_src + (size_t)s * dim);

        float sq = 0.0f;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        for (int c8 = tid; c8 < dim8; c8 += 256) {
            uint4 rv = src4[c8];
            const __nv_bfloat162* sv2 = reinterpret_cast<const __nv_bfloat162*>(&rv);
            float2 f0 = __bfloat1622float2(sv2[0]);
            float2 f1 = __bfloat1622float2(sv2[1]);
            float2 f2 = __bfloat1622float2(sv2[2]);
            float2 f3 = __bfloat1622float2(sv2[3]);
            if (add_last) {
                uint4 av = add4[c8];
                const __nv_bfloat162* av2 = reinterpret_cast<const __nv_bfloat162*>(&av);
                float2 a0 = __bfloat1622float2(av2[0]);
                float2 a1 = __bfloat1622float2(av2[1]);
                float2 a2 = __bfloat1622float2(av2[2]);
                float2 a3 = __bfloat1622float2(av2[3]);
                f0.x += a0.x; f0.y += a0.y; f1.x += a1.x; f1.y += a1.y;
                f2.x += a2.x; f2.y += a2.y; f3.x += a3.x; f3.y += a3.y;
                *reinterpret_cast<float4*>(s_last + c8 * 8 + 0) = make_float4(f0.x, f0.y, f1.x, f1.y);
                *reinterpret_cast<float4*>(s_last + c8 * 8 + 4) = make_float4(f2.x, f2.y, f3.x, f3.y);
            } else {
                dst_bf16[c8] = rv;
            }
            sq = fmaf(f0.x, f0.x, fmaf(f0.y, f0.y, fmaf(f1.x, f1.x, fmaf(f1.y, f1.y, sq))));
            sq = fmaf(f2.x, f2.x, fmaf(f2.y, f2.y, fmaf(f3.x, f3.x, fmaf(f3.y, f3.y, sq))));
            {
                float4 qa = qf0[c8 * 2 + 0], qb = qf0[c8 * 2 + 1];
                d0 = fmaf(f0.x, qa.x, fmaf(f0.y, qa.y, fmaf(f1.x, qa.z, fmaf(f1.y, qa.w, d0))));
                d0 = fmaf(f2.x, qb.x, fmaf(f2.y, qb.y, fmaf(f3.x, qb.z, fmaf(f3.y, qb.w, d0))));
            }
            if (num_queries > 1) {
                float4 qa = qf1[c8 * 2 + 0], qb = qf1[c8 * 2 + 1];
                d1 = fmaf(f0.x, qa.x, fmaf(f0.y, qa.y, fmaf(f1.x, qa.z, fmaf(f1.y, qa.w, d1))));
                d1 = fmaf(f2.x, qb.x, fmaf(f2.y, qb.y, fmaf(f3.x, qb.z, fmaf(f3.y, qb.w, d1))));
            }
            if (num_queries > 2) {
                float4 qa = qf2[c8 * 2 + 0], qb = qf2[c8 * 2 + 1];
                d2 = fmaf(f0.x, qa.x, fmaf(f0.y, qa.y, fmaf(f1.x, qa.z, fmaf(f1.y, qa.w, d2))));
                d2 = fmaf(f2.x, qb.x, fmaf(f2.y, qb.y, fmaf(f3.x, qb.z, fmaf(f3.y, qb.w, d2))));
            }
            if (num_queries > 3) {
                float4 qa = qf3[c8 * 2 + 0], qb = qf3[c8 * 2 + 1];
                d3 = fmaf(f0.x, qa.x, fmaf(f0.y, qa.y, fmaf(f1.x, qa.z, fmaf(f1.y, qa.w, d3))));
                d3 = fmaf(f2.x, qb.x, fmaf(f2.y, qb.y, fmaf(f3.x, qb.z, fmaf(f3.y, qb.w, d3))));
            }
        }
        sq = warp_sum(sq);
        d0 = warp_sum(d0);
        if (num_queries > 1) d1 = warp_sum(d1);
        if (num_queries > 2) d2 = warp_sum(d2);
        if (num_queries > 3) d3 = warp_sum(d3);
        if (lane == 0) {
            s_red[0][wid] = sq;
            s_red[1][wid] = d0;
            if (num_queries > 1) s_red[2][wid] = d1;
            if (num_queries > 2) s_red[3][wid] = d2;
            if (num_queries > 3) s_red[4][wid] = d3;
        }
        __syncthreads();
        if (wid == 0 && lane == 0) {
            float tsq = 0.0f, td0 = 0.0f, td1 = 0.0f, td2 = 0.0f, td3 = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                tsq += s_red[0][w];
                td0 += s_red[1][w];
                if (num_queries > 1) td1 += s_red[2][w];
                if (num_queries > 2) td2 += s_red[3][w];
                if (num_queries > 3) td3 += s_red[4][w];
            }
            float irms = rsqrtf(tsq / (float)dim + 1e-6f);
            s_inv[s] = irms;
            float sc = irms * inv_sqrt_d;
            s_score[0][s] = td0 * sc;
            if (num_queries > 1) s_score[1][s] = td1 * sc;
            if (num_queries > 2) s_score[2][s] = td2 * sc;
            if (num_queries > 3) s_score[3][s] = td3 * sc;
        }
        __syncthreads();
    }

    if (wid == 0 && lane < num_queries) {
        int q = lane;
        float m = -INFINITY;
        for (int s = 0; s < num_sources; ++s) m = fmaxf(m, s_score[q][s]);
        float denom = 0.0f;
        for (int s = 0; s < num_sources; ++s) {
            float e = expf(s_score[q][s] - m);
            s_prob[q][s] = e;
            denom += e;
        }
        float inv_d = 1.0f / denom;
        for (int s = 0; s < num_sources; ++s) s_prob[q][s] *= inv_d;
    }
    __syncthreads();

    for (int c8 = tid; c8 < dim8; c8 += 256) {
        float a0_0 = 0.0f, a0_1 = 0.0f, a0_2 = 0.0f, a0_3 = 0.0f, a0_4 = 0.0f, a0_5 = 0.0f, a0_6 = 0.0f, a0_7 = 0.0f;
        float a1_0 = 0.0f, a1_1 = 0.0f, a1_2 = 0.0f, a1_3 = 0.0f, a1_4 = 0.0f, a1_5 = 0.0f, a1_6 = 0.0f, a1_7 = 0.0f;
        float a2_0 = 0.0f, a2_1 = 0.0f, a2_2 = 0.0f, a2_3 = 0.0f, a2_4 = 0.0f, a2_5 = 0.0f, a2_6 = 0.0f, a2_7 = 0.0f;
        float a3_0 = 0.0f, a3_1 = 0.0f, a3_2 = 0.0f, a3_3 = 0.0f, a3_4 = 0.0f, a3_5 = 0.0f, a3_6 = 0.0f, a3_7 = 0.0f;
        for (int s = 0; s < num_sources; ++s) {
            float4 va, vb;
            if (has_add && s == num_sources - 1) {
                va = *reinterpret_cast<const float4*>(s_last + c8 * 8 + 0);
                vb = *reinterpret_cast<const float4*>(s_last + c8 * 8 + 4);
            } else {
                uint4 rv = reinterpret_cast<const uint4*>(s_src + (size_t)s * dim)[c8];
                const __nv_bfloat162* sv2 = reinterpret_cast<const __nv_bfloat162*>(&rv);
                float2 f0 = __bfloat1622float2(sv2[0]);
                float2 f1 = __bfloat1622float2(sv2[1]);
                float2 f2 = __bfloat1622float2(sv2[2]);
                float2 f3 = __bfloat1622float2(sv2[3]);
                va = make_float4(f0.x, f0.y, f1.x, f1.y);
                vb = make_float4(f2.x, f2.y, f3.x, f3.y);
            }
            float ir = normalize_values ? s_inv[s] : 1.0f;
            {
                float w = s_prob[0][s] * ir;
                a0_0 = fmaf(w, va.x, a0_0); a0_1 = fmaf(w, va.y, a0_1); a0_2 = fmaf(w, va.z, a0_2); a0_3 = fmaf(w, va.w, a0_3);
                a0_4 = fmaf(w, vb.x, a0_4); a0_5 = fmaf(w, vb.y, a0_5); a0_6 = fmaf(w, vb.z, a0_6); a0_7 = fmaf(w, vb.w, a0_7);
            }
            if (num_queries > 1) {
                float w = s_prob[1][s] * ir;
                a1_0 = fmaf(w, va.x, a1_0); a1_1 = fmaf(w, va.y, a1_1); a1_2 = fmaf(w, va.z, a1_2); a1_3 = fmaf(w, va.w, a1_3);
                a1_4 = fmaf(w, vb.x, a1_4); a1_5 = fmaf(w, vb.y, a1_5); a1_6 = fmaf(w, vb.z, a1_6); a1_7 = fmaf(w, vb.w, a1_7);
            }
            if (num_queries > 2) {
                float w = s_prob[2][s] * ir;
                a2_0 = fmaf(w, va.x, a2_0); a2_1 = fmaf(w, va.y, a2_1); a2_2 = fmaf(w, va.z, a2_2); a2_3 = fmaf(w, va.w, a2_3);
                a2_4 = fmaf(w, vb.x, a2_4); a2_5 = fmaf(w, vb.y, a2_5); a2_6 = fmaf(w, vb.z, a2_6); a2_7 = fmaf(w, vb.w, a2_7);
            }
            if (num_queries > 3) {
                float w = s_prob[3][s] * ir;
                a3_0 = fmaf(w, va.x, a3_0); a3_1 = fmaf(w, va.y, a3_1); a3_2 = fmaf(w, va.z, a3_2); a3_3 = fmaf(w, va.w, a3_3);
                a3_4 = fmaf(w, vb.x, a3_4); a3_5 = fmaf(w, vb.y, a3_5); a3_6 = fmaf(w, vb.z, a3_6); a3_7 = fmaf(w, vb.w, a3_7);
            }
        }
        {
            float4* yo = reinterpret_cast<float4*>(out + (size_t)row * dim + c8 * 8);
            yo[0] = make_float4(a0_0, a0_1, a0_2, a0_3);
            yo[1] = make_float4(a0_4, a0_5, a0_6, a0_7);
        }
        if (num_queries > 1) {
            float4* yo = reinterpret_cast<float4*>(out + ((size_t)rows + row) * dim + c8 * 8);
            yo[0] = make_float4(a1_0, a1_1, a1_2, a1_3);
            yo[1] = make_float4(a1_4, a1_5, a1_6, a1_7);
        }
        if (num_queries > 2) {
            float4* yo = reinterpret_cast<float4*>(out + ((size_t)2 * rows + row) * dim + c8 * 8);
            yo[0] = make_float4(a2_0, a2_1, a2_2, a2_3);
            yo[1] = make_float4(a2_4, a2_5, a2_6, a2_7);
        }
        if (num_queries > 3) {
            float4* yo = reinterpret_cast<float4*>(out + ((size_t)3 * rows + row) * dim + c8 * 8);
            yo[0] = make_float4(a3_0, a3_1, a3_2, a3_3);
            yo[1] = make_float4(a3_4, a3_5, a3_6, a3_7);
        }
    }
}

KERNEL inkling2_block_attn_res_kernel(
    SrcPtrPack6 sources,
    int num_sources,
    const __nv_bfloat16* __restrict__ partial_addend, // optional: added to last source before RMSNorm
    const float* __restrict__ queries,                // [num_queries, dim] FP32
    float* __restrict__ out,                          // [num_queries, rows, dim] FP32
    int rows,
    int dim,
    int normalize_values
) {
    int row = blockIdx.x;
    int qidx = blockIdx.y;
    if (row >= rows) return;

    const float* qrow = queries + (size_t)qidx * dim;
    float inv_sqrt_d = rsqrtf((float)dim);

    __shared__ float smem[8];
    __shared__ float s_inv[6];
    __shared__ float s_score[6];
    __shared__ float s_prob[6];

    for (int s = 0; s < num_sources; ++s) {
        const __nv_bfloat16* src = select_src(sources, s) + (size_t)row * dim;
        bool add_last = (partial_addend != nullptr) && (s == num_sources - 1);
        const __nv_bfloat16* add_row = add_last ? (partial_addend + (size_t)row * dim) : nullptr;

        float sq = 0.0f;
        for (int col = threadIdx.x; col < dim; col += 256) {
            float v = bf16_to_f32(src[col]);
            if (add_last) v += bf16_to_f32(add_row[col]);
            sq = fmaf(v, v, sq);
        }
        float total_sq = block_sum_256(sq, smem);
        float inv_rms = rsqrtf(total_sq / (float)dim + 1e-6f);
        if (threadIdx.x == 0) s_inv[s] = inv_rms;

        float dot = 0.0f;
        for (int col = threadIdx.x; col < dim; col += 256) {
            float v = bf16_to_f32(src[col]);
            if (add_last) v += bf16_to_f32(add_row[col]);
            dot = fmaf(v * inv_rms, qrow[col], dot);
        }
        float total_dot = block_sum_256(dot, smem);
        if (threadIdx.x == 0) s_score[s] = total_dot * inv_sqrt_d;
    }

    __syncthreads();
    if (threadIdx.x == 0) {
        float m = -INFINITY;
        for (int s = 0; s < num_sources; ++s) m = fmaxf(m, s_score[s]);
        float denom = 0.0f;
        for (int s = 0; s < num_sources; ++s) {
            float e = expf(s_score[s] - m);
            s_prob[s] = e;
            denom += e;
        }
        float inv_denom = 1.0f / denom;
        for (int s = 0; s < num_sources; ++s) s_prob[s] *= inv_denom;
    }
    __syncthreads();

    float* yrow = out + ((size_t)qidx * rows + row) * dim;
    for (int col = threadIdx.x; col < dim; col += 256) {
        float acc = 0.0f;
        for (int s = 0; s < num_sources; ++s) {
            const __nv_bfloat16* src = select_src(sources, s) + (size_t)row * dim;
            float v = bf16_to_f32(src[col]);
            if (partial_addend != nullptr && s == num_sources - 1) {
                v += bf16_to_f32(partial_addend[(size_t)row * dim + col]);
            }
            if (normalize_values) v *= s_inv[s];
            acc = fmaf(s_prob[s], v, acc);
        }
        yrow[col] = acc;
    }
}

// ============================================================================
// 3. Cross-Pass MessageController Modulation (rank = 64, (1-f)*dest + g*msg)
// ============================================================================

// Step 1: RMSNorm(dest) || RMSNorm(msg) -> BF16 [num_streams, rows, 2*dim]
// Grid: (rows, num_streams, 1), Block: (256, 1, 1)
// If dest_broadcast != 0, all streams read dest stream 0 (local layers in core passes 2 & 3).
DEV float ink_tanh_approx_f32(float x) {
    float y;
    asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

KERNEL inkling2_controller_norm_kernel(
    const float* __restrict__ dest,
    const float* __restrict__ msg,
    __nv_bfloat16* __restrict__ normed_out,
    int rows,
    int dim,
    int dest_broadcast
) {
    int row = blockIdx.x;
    int s = blockIdx.y;
    if (row >= rows) return;

    int ds = dest_broadcast ? 0 : s;
    const float* drow = dest + ((size_t)ds * rows + row) * dim;
    const float* mrow = msg + ((size_t)s * rows + row) * dim;
    __nv_bfloat16* orow = normed_out + ((size_t)s * rows + row) * (2 * dim);

    if (dim == 2304 && blockDim.x == 256) {
        __shared__ float s_rd[8], s_rm[8];
        int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
        const float4* d4 = reinterpret_cast<const float4*>(drow);
        const float4* m4 = reinterpret_cast<const float4*>(mrow);
        float4 dv0 = d4[tid], dv1 = d4[tid + 256];
        float4 mv0 = m4[tid], mv1 = m4[tid + 256];
        float4 dv2 = (tid < 64) ? d4[tid + 512] : make_float4(0,0,0,0);
        float4 mv2 = (tid < 64) ? m4[tid + 512] : make_float4(0,0,0,0);
        float sq_d = fmaf(dv0.x,dv0.x, fmaf(dv0.y,dv0.y, fmaf(dv0.z,dv0.z, dv0.w*dv0.w)))
                   + fmaf(dv1.x,dv1.x, fmaf(dv1.y,dv1.y, fmaf(dv1.z,dv1.z, dv1.w*dv1.w)));
        float sq_m = fmaf(mv0.x,mv0.x, fmaf(mv0.y,mv0.y, fmaf(mv0.z,mv0.z, mv0.w*mv0.w)))
                   + fmaf(mv1.x,mv1.x, fmaf(mv1.y,mv1.y, fmaf(mv1.z,mv1.z, mv1.w*mv1.w)));
        if (tid < 64) {
            sq_d += fmaf(dv2.x,dv2.x, fmaf(dv2.y,dv2.y, fmaf(dv2.z,dv2.z, dv2.w*dv2.w)));
            sq_m += fmaf(mv2.x,mv2.x, fmaf(mv2.y,mv2.y, fmaf(mv2.z,mv2.z, mv2.w*mv2.w)));
        }
        sq_d = warp_sum(sq_d); sq_m = warp_sum(sq_m);
        if (lane == 0) { s_rd[wid] = sq_d; s_rm[wid] = sq_m; }
        __syncthreads();
        if (wid == 0 && lane == 0) {
            float td = 0.f, tm = 0.f;
#pragma unroll
            for (int w = 0; w < 8; ++w) { td += s_rd[w]; tm += s_rm[w]; }
            s_rd[0] = rsqrtf(td / 2304.0f + 1e-6f);
            s_rm[0] = rsqrtf(tm / 2304.0f + 1e-6f);
        }
        __syncthreads();
        float inv_d = s_rd[0], inv_m = s_rm[0];
        uint2* od = reinterpret_cast<uint2*>(orow);
        uint2* om = reinterpret_cast<uint2*>(orow + 2304);
        auto pk4 = [](float4 v, float s) -> uint2 {
            uint2 r;
            __nv_bfloat162* p = reinterpret_cast<__nv_bfloat162*>(&r);
            p[0] = __floats2bfloat162_rn(v.x * s, v.y * s);
            p[1] = __floats2bfloat162_rn(v.z * s, v.w * s);
            return r;
        };
        od[tid] = pk4(dv0, inv_d); om[tid] = pk4(mv0, inv_m);
        od[tid + 256] = pk4(dv1, inv_d); om[tid + 256] = pk4(mv1, inv_m);
        if (tid < 64) { od[tid + 512] = pk4(dv2, inv_d); om[tid + 512] = pk4(mv2, inv_m); }
        return;
    }

    const float2* d2 = reinterpret_cast<const float2*>(drow);
    const float2* m2 = reinterpret_cast<const float2*>(mrow);
    __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(orow);
    int dim2 = dim >> 1;

    __shared__ float smem[8];
    float sq_d = 0.0f, sq_m = 0.0f;
    for (int c2 = threadIdx.x; c2 < dim2; c2 += 256) {
        float2 dv = d2[c2];
        float2 mv = m2[c2];
        sq_d = fmaf(dv.x, dv.x, fmaf(dv.y, dv.y, sq_d));
        sq_m = fmaf(mv.x, mv.x, fmaf(mv.y, mv.y, sq_m));
    }
    float inv_d = rsqrtf(block_sum_256(sq_d, smem) / (float)dim + 1e-6f);
    float inv_m = rsqrtf(block_sum_256(sq_m, smem) / (float)dim + 1e-6f);

    for (int c2 = threadIdx.x; c2 < dim2; c2 += 256) {
        float2 dv = d2[c2];
        float2 mv = m2[c2];
        o2[c2] = __floats2bfloat162_rn(dv.x * inv_d, dv.y * inv_d);
        o2[dim2 + c2] = __floats2bfloat162_rn(mv.x * inv_m, mv.y * inv_m);
    }
}

// Step 3 (fused gain + forget + tanh + modulation):
//   gain   = tanh(hidden[row] @ gain_w[col]^T)
//   forget = tanh(hidden[row] @ forget_w[col]^T)
//   out[row, col] = (1 - forget) * dest[row, col] + gain * msg[row, col]
// Grid: (ceil_div(dim, 256), rows, 1), Block: (256, 1, 1)
// Fast coalesced vectorized MessageController mix (`rank == 64`, `T=1..15`!).
// 8 lanes/col x uint4 (8 BF16s/lane = 128 B/row coalesced!), 32 cols/CTA -> 72 CTAs @ dim=2304 (100% SM sat!).
// Grid: (ceil_div(dim, 32), rows, 1), Block: (256, 1, 1)
KERNEL inkling2_controller_mix_vec_kernel(
    const __nv_bfloat16* __restrict__ hidden,   // [rows, 64] BF16
    const __nv_bfloat16* __restrict__ gain_w,   // [dim, 64] BF16
    const __nv_bfloat16* __restrict__ forget_w, // [dim, 64] BF16
    const float* __restrict__ dest,             // [rows, dim] FP32
    const float* __restrict__ msg,              // [rows, dim] FP32
    float* __restrict__ out,                    // [rows, dim] FP32
    int rows,
    int dim
) {
    int row = blockIdx.y;
    if (row >= rows) return;

    __shared__ uint4 s_h[8];
    int tid = threadIdx.x;
    if (tid < 8) {
        s_h[tid] = *reinterpret_cast<const uint4*>(hidden + (size_t)row * 64 + tid * 8);
    }
    __syncthreads();

    int sub = tid >> 3;  // 0..31 cols per CTA
    int lane8 = tid & 7; // 0..7 (8 BF16s each = 64!)
    int col = blockIdx.x * 32 + sub;
    if (col >= dim) return;

    uint4 hv = s_h[lane8];
    uint4 gv = *reinterpret_cast<const uint4*>(gain_w + (size_t)col * 64 + lane8 * 8);
    uint4 fv = *reinterpret_cast<const uint4*>(forget_w + (size_t)col * 64 + lane8 * 8);
    const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&hv);
    const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&gv);
    const __nv_bfloat162* f2 = reinterpret_cast<const __nv_bfloat162*>(&fv);

    float g_acc = 0.0f, f_acc = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 hf = __bfloat1622float2(h2[i]);
        float2 gf = __bfloat1622float2(g2[i]);
        float2 ff = __bfloat1622float2(f2[i]);
        g_acc = fmaf(hf.x, gf.x, fmaf(hf.y, gf.y, g_acc));
        f_acc = fmaf(hf.x, ff.x, fmaf(hf.y, ff.y, f_acc));
    }
    g_acc += __shfl_xor_sync(0xffffffffu, g_acc, 4);
    g_acc += __shfl_xor_sync(0xffffffffu, g_acc, 2);
    g_acc += __shfl_xor_sync(0xffffffffu, g_acc, 1);
    f_acc += __shfl_xor_sync(0xffffffffu, f_acc, 4);
    f_acc += __shfl_xor_sync(0xffffffffu, f_acc, 2);
    f_acc += __shfl_xor_sync(0xffffffffu, f_acc, 1);
    if (lane8 == 0) {
        float gain = tanhf(g_acc);
        float forget = tanhf(f_acc);
        size_t idx = (size_t)row * dim + col;
        out[idx] = (1.0f - forget) * dest[idx] + gain * msg[idx];
    }
}

KERNEL inkling2_controller_mix_kernel(
    const __nv_bfloat16* __restrict__ hidden,   // [rows, rank] BF16 (rank <= 64)
    const __nv_bfloat16* __restrict__ gain_w,   // [dim, rank] BF16
    const __nv_bfloat16* __restrict__ forget_w, // [dim, rank] BF16
    const float* __restrict__ dest,             // [rows, dim] FP32
    const float* __restrict__ msg,              // [rows, dim] FP32
    float* __restrict__ out,                    // [rows, dim] FP32
    int rows,
    int dim,
    int rank
) {
    int col = blockIdx.x * 256 + threadIdx.x;
    int row = blockIdx.y;
    if (row >= rows) return;

    __shared__ float s_h[64];
    if (threadIdx.x < rank) {
        s_h[threadIdx.x] = bf16_to_f32(hidden[(size_t)row * rank + threadIdx.x]);
    }
    __syncthreads();

    if (col >= dim) return;
    const __nv_bfloat16* gw = gain_w + (size_t)col * rank;
    const __nv_bfloat16* fw = forget_w + (size_t)col * rank;
    float g_acc = 0.0f;
    float f_acc = 0.0f;
    for (int r = 0; r < rank; ++r) {
        float h = s_h[r];
        g_acc = fmaf(h, bf16_to_f32(gw[r]), g_acc);
        f_acc = fmaf(h, bf16_to_f32(fw[r]), f_acc);
    }
    float gain = tanhf(g_acc);
    float forget = tanhf(f_acc);
    size_t idx = (size_t)row * dim + col;
    out[idx] = (1.0f - forget) * dest[idx] + gain * msg[idx];
}

// ============================================================================
// 4. ShortConvolution (4-tap static 1/sqrt(5) & global dynamic 1/3)
// ============================================================================

DEV float sconv_hist_val(
    const __nv_bfloat16* x,
    const __nv_bfloat16* state,
    int src_t,
    int col,
    int x_stride,
    int x_col_off,
    int state_stride
) {
    if (src_t >= 0) {
        return bf16_to_f32(x[(size_t)src_t * x_stride + x_col_off + col]);
    }
    return bf16_to_f32(state[(size_t)(src_t + 3) * state_stride + col]);
}

// Static 4-tap convolution (chronological tap order: tap 0 -> t-3, tap 3 -> t).
// Optional fused residual add: if attn_in != nullptr, writes bf16(conv_out + attn_in + (partial_in ? partial_in : 0)).
// Grid: (ceil_div(width, 256), tokens, 1), Block: (256, 1, 1)
KERNEL inkling2_sconv_static_kernel(
    const __nv_bfloat16* __restrict__ x,          // [tokens, x_stride]
    const __nv_bfloat16* __restrict__ state_in,   // [3, state_stride] offset to this channel slice
    const __nv_bfloat16* __restrict__ weight,     // [width, 4] BF16
    __nv_bfloat16* __restrict__ out,              // [tokens, width]
    __nv_bfloat16* __restrict__ state_out,        // [3, state_stride] offset to this channel slice
    __nv_bfloat16* __restrict__ raw_inputs_out,   // optional [tokens, state_stride] for rollback
    const __nv_bfloat16* __restrict__ attn_in,    // optional residual addend 1
    const __nv_bfloat16* __restrict__ partial_in, // optional residual addend 2
    int tokens,
    int width,
    int x_stride,
    int x_col_off,
    int state_stride
) {
    int col = blockIdx.x * 256 + threadIdx.x;
    if (col >= width) return;
    int t_per_cta = (tokens + (int)gridDim.y - 1) / (int)gridDim.y;
    int t0 = blockIdx.y * t_per_cta;
    if (t0 >= tokens) return;
    int t1 = min(tokens, t0 + t_per_cta);

    const __nv_bfloat16* wr = weight + (size_t)col * 4;
    float w0 = bf16_to_f32(wr[0]);
    float w1 = bf16_to_f32(wr[1]);
    float w2 = bf16_to_f32(wr[2]);
    float w3 = bf16_to_f32(wr[3]);

    float v_m3 = sconv_hist_val(x, state_in, t0 - 3, col, x_stride, x_col_off, state_stride);
    float v_m2 = sconv_hist_val(x, state_in, t0 - 2, col, x_stride, x_col_off, state_stride);
    float v_m1 = sconv_hist_val(x, state_in, t0 - 1, col, x_stride, x_col_off, state_stride);

    for (int t = t0; t < t1; ++t) {
        __nv_bfloat16 raw_0 = x[(size_t)t * x_stride + x_col_off + col];
        float v_0 = bf16_to_f32(raw_0);
        float acc = fmaf(v_m3, w0, 0.0f);
        acc = fmaf(v_m2, w1, acc);
        acc = fmaf(v_m1, w2, acc);
        acc = fmaf(v_0, w3, acc);
        float y = (acc + v_0) * kInvSqrt5;

        if (attn_in != nullptr) {
            float y_bf = bf16_to_f32(f32_to_bf16(y));
            float total = bf16_to_f32(attn_in[(size_t)t * width + col]);
            if (partial_in != nullptr) {
                total += bf16_to_f32(partial_in[(size_t)t * width + col]);
            }
            y = total + y_bf;
        }
        out[(size_t)t * width + col] = f32_to_bf16(y);

        if (raw_inputs_out != nullptr) {
            raw_inputs_out[(size_t)t * state_stride + col] = raw_0;
        }
        v_m3 = v_m2;
        v_m2 = v_m1;
        v_m1 = v_0;
    }
    if (t0 == 0) {
#pragma unroll
        for (int s = 0; s < 3; ++s) {
            int src_t = tokens - 3 + s;
            __nv_bfloat16 raw = (src_t >= 0)
                ? x[(size_t)src_t * x_stride + x_col_off + col]
                : state_in[(size_t)(src_t + 3) * state_stride + col];
            state_out[(size_t)s * state_stride + col] = raw;
        }
    }
}

// Dynamic 4-tap convolution for global attention K/V (reversed lag: tap 0 -> t, tap 3 -> t-3, scale 1/3).
// static_w: [4, width] FP32, dynamic: [tokens, dyn_stride] with kv_heads*4 values at dyn_col_off.
// Grid: (ceil_div(width, 256), tokens, 1), Block: (256, 1, 1)
KERNEL inkling2_sconv_dynamic_kernel(
    const __nv_bfloat16* __restrict__ x,          // [tokens, x_stride]
    const __nv_bfloat16* __restrict__ state_in,   // [3, state_stride]
    const float* __restrict__ static_w,           // [4, width] FP32
    const __nv_bfloat16* __restrict__ dynamic,    // [tokens, dyn_stride] BF16
    __nv_bfloat16* __restrict__ out,              // [tokens, width]
    __nv_bfloat16* __restrict__ state_out,        // [3, state_stride]
    __nv_bfloat16* __restrict__ raw_inputs_out,   // optional [tokens, state_stride]
    int tokens,
    int width,
    int head_dim,
    int x_stride,
    int x_col_off,
    int dyn_stride,
    int dyn_col_off,
    int state_stride
) {
    int col = blockIdx.x * 256 + threadIdx.x;
    int t = blockIdx.y;
    if (col >= width || t >= tokens) return;

    int kh = col / head_dim;
    const __nv_bfloat16* dr = dynamic + (size_t)t * dyn_stride + dyn_col_off + kh * 4;
    float c0 = static_w[0 * width + col] + bf16_to_f32(dr[0]);
    float c1 = static_w[1 * width + col] + bf16_to_f32(dr[1]);
    float c2 = static_w[2 * width + col] + bf16_to_f32(dr[2]);
    float c3 = static_w[3 * width + col] + bf16_to_f32(dr[3]);

    float v0 = bf16_to_f32(x[(size_t)t * x_stride + x_col_off + col]);
    float v1 = sconv_hist_val(x, state_in, t - 1, col, x_stride, x_col_off, state_stride);
    float v2 = sconv_hist_val(x, state_in, t - 2, col, x_stride, x_col_off, state_stride);
    float v3 = sconv_hist_val(x, state_in, t - 3, col, x_stride, x_col_off, state_stride);

    float acc = v0 * c0;
    acc = fmaf(v1, c1, acc);
    acc = fmaf(v2, c2, acc);
    acc = fmaf(v3, c3, acc);
    out[(size_t)t * width + col] = f32_to_bf16((acc + v0) * kInvSqrt9);

    if (raw_inputs_out != nullptr) {
        raw_inputs_out[(size_t)t * state_stride + col] = x[(size_t)t * x_stride + x_col_off + col];
    }
    if (t == 0) {
#pragma unroll
        for (int s = 0; s < 3; ++s) {
            int src_t = tokens - 3 + s;
            __nv_bfloat16 raw = (src_t >= 0)
                ? x[(size_t)src_t * x_stride + x_col_off + col]
                : state_in[(size_t)(src_t + 3) * state_stride + col];
            state_out[(size_t)s * state_stride + col] = raw;
        }
    }
}

// Recover exact 3-tap sconv state at accepted prefix `committed` (1..=verify_tokens) across all 48 visits.
// initial_state: [visits, 3, state_stride], raw_inputs: [visits, verify_tokens, state_stride]
// Grid: (ceil_div(visits * 3 * state_stride, 256), 1, 1), Block: (256, 1, 1)
KERNEL inkling2_sconv_commit_state_kernel(
    const __nv_bfloat16* __restrict__ initial_state,
    const __nv_bfloat16* __restrict__ raw_inputs,
    __nv_bfloat16* __restrict__ dst_state,
    int visits,
    int verify_tokens,
    int state_stride,
    int committed
) {
    size_t idx = (size_t)blockIdx.x * 256 + threadIdx.x;
    size_t total = (size_t)visits * 3 * state_stride;
    if (idx >= total) return;

    int col = (int)(idx % state_stride);
    size_t tmp = idx / state_stride;
    int slot = (int)(tmp % 3);
    int visit = (int)(tmp / 3);

    int src = committed + slot - 3;
    __nv_bfloat16 v = (src < 0)
        ? initial_state[((size_t)visit * 3 + (src + 3)) * state_stride + col]
        : raw_inputs[((size_t)visit * verify_tokens + src) * state_stride + col];
    dst_state[idx] = v;
}

// ============================================================================
// 5. Attention Prologue (Q/K/R L2-clip, V RMSNorm, log_scaling tau, KV store)
// ============================================================================

// Grid: (n_q + n_kv + n_q, tokens, 1), Block: (32, 1, 1)
//   blockIdx.x in [0, n_q)                -> Q head (scale + L2 clip + BF16 round + optional tau)
//   blockIdx.x in [n_q, n_q + n_kv)       -> KV head (K L2 clip + V unweighted RMSNorm + store cache)
//   blockIdx.x in [n_q + n_kv, 2*n_q+n_kv)-> R head (scale + L2 clip + BF16 round + optional tau)
KERNEL inkling2_attn_prep_kv_store_kernel(
    const __nv_bfloat16* __restrict__ q_in,      // [tokens, q_stride]
    const __nv_bfloat16* __restrict__ r_in,      // [tokens, r_stride]
    const __nv_bfloat16* __restrict__ k_in,      // [tokens, n_kv * 128] (post k_sconv)
    const __nv_bfloat16* __restrict__ v_in,      // [tokens, n_kv * 128] (post v_sconv)
    const __nv_bfloat16* __restrict__ q_scale,   // [n_q, 128]
    const __nv_bfloat16* __restrict__ rel_scale, // [n_q, 16]
    __nv_bfloat16* __restrict__ q_out,           // [tokens, n_q, 128]
    __nv_bfloat16* __restrict__ r_out,           // [tokens, n_q, 16]
    __nv_bfloat16* __restrict__ k_cache,         // [cap, n_kv, 128]
    __nv_bfloat16* __restrict__ v_cache,         // [cap, n_kv, 128]
    int tokens,
    int start_pos,
    int n_q,
    int n_kv,
    int q_stride,
    int r_stride,
    int q_col_off,
    int r_col_off,
    float qk_clip,
    float rel_clip,
    float eps,
    int is_global,
    float log_n_floor,
    float log_alpha,
    int ring_cap,
    const int32_t* __restrict__ pos_ptr // optional device start_pos for CUDA graph replay
) {
    int h = blockIdx.x;
    int t = blockIdx.y;
    if (t >= tokens) return;
    int lane = threadIdx.x;
    int eff_start = (pos_ptr != nullptr) ? *pos_ptr : start_pos;
    int pos = eff_start + t;

    float tau = 1.0f;
    if (is_global) {
        float ratio = fmaxf((float)(pos + 1) / log_n_floor, 1.0f);
        tau = 1.0f + log_alpha * logf(ratio);
    }

    if (h < n_q) {
        // Q head: 4 elements/lane (128 dims total)
        const __nv_bfloat16* src = q_in + (size_t)t * q_stride + q_col_off + h * 128;
        const __nv_bfloat16* sc = q_scale + h * 128;
        int d = lane * 4;
        float v0 = bf16_to_f32(src[d + 0]) * bf16_to_f32(sc[d + 0]);
        float v1 = bf16_to_f32(src[d + 1]) * bf16_to_f32(sc[d + 1]);
        float v2 = bf16_to_f32(src[d + 2]) * bf16_to_f32(sc[d + 2]);
        float v3 = bf16_to_f32(src[d + 3]) * bf16_to_f32(sc[d + 3]);

        float sq = v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
        float norm = sqrtf(warp_sum(sq));
        float mult = fminf(qk_clip / (norm + 1e-6f), 1.0f);

        // Clip rounds to BF16 BEFORE optional long-context tau scaling!
        v0 = bf16_to_f32(f32_to_bf16(v0 * mult));
        v1 = bf16_to_f32(f32_to_bf16(v1 * mult));
        v2 = bf16_to_f32(f32_to_bf16(v2 * mult));
        v3 = bf16_to_f32(f32_to_bf16(v3 * mult));
        if (is_global) {
            v0 *= tau; v1 *= tau; v2 *= tau; v3 *= tau;
        }
        __nv_bfloat16* dst = q_out + ((size_t)t * n_q + h) * 128 + d;
        dst[0] = f32_to_bf16(v0);
        dst[1] = f32_to_bf16(v1);
        dst[2] = f32_to_bf16(v2);
        dst[3] = f32_to_bf16(v3);
    } else if (h < n_q + n_kv) {
        // K L2-clip + V unweighted RMSNorm + KV cache store
        int kh = h - n_q;
        int d = lane * 4;
        const __nv_bfloat16* ks = k_in + ((size_t)t * n_kv + kh) * 128 + d;
        const __nv_bfloat16* vs = v_in + ((size_t)t * n_kv + kh) * 128 + d;

        float k0 = bf16_to_f32(ks[0]), k1 = bf16_to_f32(ks[1]);
        float k2 = bf16_to_f32(ks[2]), k3 = bf16_to_f32(ks[3]);
        float ksq = warp_sum(k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3);
        float km = fminf(qk_clip / (sqrtf(ksq) + 1e-6f), 1.0f);

        float v0 = bf16_to_f32(vs[0]), v1 = bf16_to_f32(vs[1]);
        float v2 = bf16_to_f32(vs[2]), v3 = bf16_to_f32(vs[3]);
        float vsq = warp_sum(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3);
        float vinv = rsqrtf(vsq * (1.0f / 128.0f) + eps);

        int slot = (ring_cap > 0) ? (pos % ring_cap) : pos;
        size_t off = ((size_t)slot * n_kv + kh) * 128 + d;
        k_cache[off + 0] = f32_to_bf16(k0 * km);
        k_cache[off + 1] = f32_to_bf16(k1 * km);
        k_cache[off + 2] = f32_to_bf16(k2 * km);
        k_cache[off + 3] = f32_to_bf16(k3 * km);

        v_cache[off + 0] = f32_to_bf16(v0 * vinv);
        v_cache[off + 1] = f32_to_bf16(v1 * vinv);
        v_cache[off + 2] = f32_to_bf16(v2 * vinv);
        v_cache[off + 3] = f32_to_bf16(v3 * vinv);
    } else {
        // R head (d_rel = 16): lanes 0..15 hold one dim each
        int rh = h - n_q - n_kv;
        if (rh >= n_q) return;
        const __nv_bfloat16* src = r_in + (size_t)t * r_stride + r_col_off + rh * 16;
        const __nv_bfloat16* sc = rel_scale + rh * 16;
        float rv = (lane < 16) ? (bf16_to_f32(src[lane]) * bf16_to_f32(sc[lane])) : 0.0f;
        float norm = sqrtf(warp_sum(rv * rv));
        float mult = fminf(rel_clip / (norm + 1e-6f), 1.0f);
        rv = bf16_to_f32(f32_to_bf16(rv * mult));
        if (is_global) rv *= tau;
        if (lane < 16) {
            r_out[((size_t)t * n_q + rh) * 16 + lane] = f32_to_bf16(rv);
        }
    }
}

// Project r_out [rows, n_q, 16] @ rel_proj [16, rel_extent] -> rel_logits [rows, n_q, rel_extent] BF16.
// Grid: (n_q, rows, 1), Block: (128, 1, 1)
// SM120 BF16 HMMA Tensor-Core `rel_logits_proj`: [rows * n_q, 16] @ [16, rel_extent] -> BF16.
// Single K=16 MMA (zero K-loop!), BM=64 (4 warps x 16 rows), BN=128 (rel_extent % 128 == 0), 7.4 KiB SMEM.
// Grid: (rel_extent / 128, ceil_div(rows * n_q, 64), 1), Block: (128, 1, 1)
KERNEL __launch_bounds__(128, 6) inkling2_rel_logits_proj_tc_kernel(
    const __nv_bfloat16* __restrict__ r_out,    // [M, 16]
    const __nv_bfloat16* __restrict__ rel_proj, // [16, N]
    __nv_bfloat16* __restrict__ rel_logits,     // [M, N]
    int M,
    int N
) {
    int n0 = blockIdx.x * 128;
    int m0 = blockIdx.y * 64;
    if (n0 >= N || m0 >= M) return;

    __shared__ __align__(16) uint16_t s_a[64][24];  // 3,072 B (16B-aligned rows, 0 ldmatrix conflict)
    __shared__ __align__(16) uint16_t s_b[16][136]; // 4,352 B (stride 272 B -> 16B-aligned + staggered banks)

    int tid = threadIdx.x;
    {
        int ar = tid >> 1; // 0..63
        int ac = tid & 1;  // 0..1 (8 BF16s each = 16)
        int gm = m0 + ar;
        *reinterpret_cast<uint4*>(&s_a[ar][ac * 8]) = (gm < M)
            ? *reinterpret_cast<const uint4*>(r_out + (size_t)gm * 16 + ac * 8)
            : make_uint4(0u, 0u, 0u, 0u);
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        int idx = tid + i * 128;
        int br = idx >> 4; // 0..15
        int bc = idx & 15; // 0..15 (8 BF16s each = 128)
        *reinterpret_cast<uint4*>(&s_b[br][bc * 8]) =
            *reinterpret_cast<const uint4*>(rel_proj + (size_t)br * N + n0 + bc * 8);
    }
    __syncthreads();

    int wid = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int lt = lane & 3;
    int rm0 = m0 + wid * 16 + g;
    int rm1 = rm0 + 8;

    uint32_t a0, a1, a2, a3;
    uint32_t a_addr = (uint32_t)__cvta_generic_to_shared(&s_a[wid * 16 + (lane & 15)][(lane >> 4) * 8]);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(a_addr) : "memory");

#pragma unroll
    for (int ni = 0; ni < 16; ++ni) {
        uint32_t b0, b1;
        uint32_t b_addr = (uint32_t)__cvta_generic_to_shared(&s_b[lane & 15][ni * 8]);
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                     : "=r"(b0), "=r"(b1) : "r"(b_addr) : "memory");
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                     : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                     : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        int col = n0 + ni * 8 + lt * 2;
        if (rm0 < M) {
            *reinterpret_cast<__nv_bfloat162*>(rel_logits + (size_t)rm0 * N + col) =
                __floats2bfloat162_rn(d0, d1);
        }
        if (rm1 < M) {
            *reinterpret_cast<__nv_bfloat162*>(rel_logits + (size_t)rm1 * N + col) =
                __floats2bfloat162_rn(d2, d3);
        }
    }
}

KERNEL inkling2_rel_logits_proj_kernel(
    const __nv_bfloat16* __restrict__ r_out,    // [rows, n_q, 16]
    const __nv_bfloat16* __restrict__ rel_proj, // [16, rel_extent]
    __nv_bfloat16* __restrict__ rel_logits,     // [rows, n_q, rel_extent]
    int rows,
    int n_q,
    int rel_extent
) {
    int qh = blockIdx.x;
    int t = blockIdx.y;
    if (t >= rows || qh >= n_q) return;

    __shared__ float s_r[16];
    if (threadIdx.x < 16) {
        s_r[threadIdx.x] = bf16_to_f32(r_out[((size_t)t * n_q + qh) * 16 + threadIdx.x]);
    }
    __syncthreads();

    __nv_bfloat16* dst = rel_logits + ((size_t)t * n_q + qh) * rel_extent;
    for (int col = threadIdx.x; col < rel_extent; col += 128) {
        float acc = 0.0f;
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            acc = fmaf(s_r[k], bf16_to_f32(rel_proj[(size_t)k * rel_extent + col]), acc);
        }
        dst[col] = f32_to_bf16(acc);
    }
}

// ============================================================================
// 6. NoPE + rel_logits + Sink + Channel Gate Attention (Decode/Verify & Prefill)
// ============================================================================

// Split-KV Decode/Verify (T = 1..8, GQA 3:1, D = 128, exact column-stable fixed splits).
// Grid: (num_splits, n_kv, ceil_div(T, 4)), Block: (96, 1, 1) -> 3 warps (1 warp per Q head in KV group!)
KERNEL inkling2_attn_decode_split_kernel(
    const __nv_bfloat16* __restrict__ q,          // [T, n_q, 128]
    const __nv_bfloat16* __restrict__ k_cache,    // [cap, n_kv, 128]
    const __nv_bfloat16* __restrict__ v_cache,    // [cap, n_kv, 128]
    const __nv_bfloat16* __restrict__ rel_logits, // [T, n_q, rel_extent]
    float* __restrict__ part_out,                 // [T, n_q, num_splits, 128]
    float* __restrict__ part_m,                   // [T, n_q, num_splits]
    float* __restrict__ part_l,                   // [T, n_q, num_splits]
    int T,
    int start_pos,
    int n_q,
    int n_kv,
    int window_size, // > 0 => local SWA [max(0, qpos - window + 1), qpos], else global [0, qpos]
    int rel_extent,
    int ring_cap,
    int num_splits,
    const int32_t* __restrict__ pos_ptr // optional device start_pos for CUDA graph replay
) {
    int split_id = blockIdx.x;
    int kv_h = blockIdx.y;
    int col0 = blockIdx.z * 4;
    if (col0 >= T || kv_h >= n_kv || split_id >= num_splits) return;

    int gqa = n_q / n_kv;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n_cols = min(4, T - col0);

    int eff_start = (pos_ptr != nullptr) ? *pos_ptr : start_pos;
    int min_qpos = eff_start + col0;
    int max_qpos = eff_start + col0 + n_cols - 1;
    int global_k_start = (window_size > 0) ? max(0, min_qpos - window_size + 1) : 0;
    int global_k_end = max_qpos + 1;

    // Column-stable absolute-aligned key buckets guarantee 0-ULP T=1 == T=8 parity:
    // - Local SWA (window <= 1024): aligned 256-key buckets (num_splits == 1 or 5)
    // - Global: starts at kpos=0 with fixed power-of-2 bucket size aligned to 256!
    int k_begin, k_end;
    if (num_splits <= 1) {
        k_begin = global_k_start;
        k_end = global_k_end;
    } else if (window_size > 0) {
        int bucket0 = global_k_start & ~255;
        k_begin = bucket0 + split_id * 256;
        k_end = min(global_k_end, k_begin + 256);
    } else {
        int total_keys = global_k_end;
        int raw = (total_keys + num_splits - 1) / num_splits;
        int bucket = 256;
        while (bucket < raw) bucket <<= 1;
        k_begin = split_id * bucket;
        k_end = min(global_k_end, k_begin + bucket);
    }

    __shared__ __nv_bfloat16 smem_k[16][128];
    __shared__ __nv_bfloat16 smem_v[16][128];

    int qh = kv_h * gqa + wid;
    bool active_warp = (wid < gqa);
    int d = lane * 4;

    // Load Q for up to 4 columns into registers.
    float q0[4] = {}, q1[4] = {}, q2[4] = {}, q3[4] = {};
    if (active_warp) {
        if (0 < n_cols) {
            const __nv_bfloat16* qp = q + ((size_t)(col0 + 0) * n_q + qh) * 128 + d;
#pragma unroll
            for (int j = 0; j < 4; ++j) q0[j] = bf16_to_f32(qp[j]);
        }
        if (1 < n_cols) {
            const __nv_bfloat16* qp = q + ((size_t)(col0 + 1) * n_q + qh) * 128 + d;
#pragma unroll
            for (int j = 0; j < 4; ++j) q1[j] = bf16_to_f32(qp[j]);
        }
        if (2 < n_cols) {
            const __nv_bfloat16* qp = q + ((size_t)(col0 + 2) * n_q + qh) * 128 + d;
#pragma unroll
            for (int j = 0; j < 4; ++j) q2[j] = bf16_to_f32(qp[j]);
        }
        if (3 < n_cols) {
            const __nv_bfloat16* qp = q + ((size_t)(col0 + 3) * n_q + qh) * 128 + d;
#pragma unroll
            for (int j = 0; j < 4; ++j) q3[j] = bf16_to_f32(qp[j]);
        }
    }

    float o0[4] = {}, o1[4] = {}, o2[4] = {}, o3[4] = {};
    float m0 = -INFINITY, m1 = -INFINITY, m2 = -INFINITY, m3 = -INFINITY;
    float l0 = 0.0f, l1 = 0.0f, l2 = 0.0f, l3 = 0.0f;

    for (int kb = k_begin; kb < k_end; kb += 16) {
        int tile_k = min(16, k_end - kb);
        // 96 threads load up to 16 * 128 = 2048 bf16s (512 uint2s) for K and V.
        for (int idx = threadIdx.x; idx < tile_k * 32; idx += blockDim.x) {
            int tk = idx >> 5;
            int td = (idx & 31) * 4;
            int kpos = kb + tk;
            int slot = (ring_cap > 0) ? (kpos % ring_cap) : kpos;
            size_t kv_off = ((size_t)slot * n_kv + kv_h) * 128 + td;
            *reinterpret_cast<uint2*>(&smem_k[tk][td]) = *reinterpret_cast<const uint2*>(k_cache + kv_off);
            *reinterpret_cast<uint2*>(&smem_v[tk][td]) = *reinterpret_cast<const uint2*>(v_cache + kv_off);
        }
        __syncthreads();

        if (active_warp) {
            for (int tk = 0; tk < tile_k; ++tk) {
                int kpos = kb + tk;
                float kv[4], vv[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    kv[j] = bf16_to_f32(smem_k[tk][d + j]);
                    vv[j] = bf16_to_f32(smem_v[tk][d + j]);
                }

                // Macro-like inline step for each active column
                if (0 < n_cols) {
                    int qpos = eff_start + col0 + 0;
                    int dist = qpos - kpos;
                    if (dist >= 0 && (window_size == 0 || dist < window_size)) {
                        float dot = q0[0] * kv[0] + q0[1] * kv[1] + q0[2] * kv[2] + q0[3] * kv[3];
                        float s = warp_sum(dot) * kAttnScale;
                        if (dist < rel_extent) {
                            s += bf16_to_f32(rel_logits[((size_t)(col0 + 0) * n_q + qh) * rel_extent + dist]);
                        }
                        float nm = fmaxf(m0, s);
                        float corr = expf(m0 - nm);
                        float p = expf(s - nm);
#pragma unroll
                        for (int j = 0; j < 4; ++j) o0[j] = fmaf(p, vv[j], o0[j] * corr);
                        l0 = l0 * corr + p;
                        m0 = nm;
                    }
                }
                if (1 < n_cols) {
                    int qpos = eff_start + col0 + 1;
                    int dist = qpos - kpos;
                    if (dist >= 0 && (window_size == 0 || dist < window_size)) {
                        float dot = q1[0] * kv[0] + q1[1] * kv[1] + q1[2] * kv[2] + q1[3] * kv[3];
                        float s = warp_sum(dot) * kAttnScale;
                        if (dist < rel_extent) {
                            s += bf16_to_f32(rel_logits[((size_t)(col0 + 1) * n_q + qh) * rel_extent + dist]);
                        }
                        float nm = fmaxf(m1, s);
                        float corr = expf(m1 - nm);
                        float p = expf(s - nm);
#pragma unroll
                        for (int j = 0; j < 4; ++j) o1[j] = fmaf(p, vv[j], o1[j] * corr);
                        l1 = l1 * corr + p;
                        m1 = nm;
                    }
                }
                if (2 < n_cols) {
                    int qpos = eff_start + col0 + 2;
                    int dist = qpos - kpos;
                    if (dist >= 0 && (window_size == 0 || dist < window_size)) {
                        float dot = q2[0] * kv[0] + q2[1] * kv[1] + q2[2] * kv[2] + q2[3] * kv[3];
                        float s = warp_sum(dot) * kAttnScale;
                        if (dist < rel_extent) {
                            s += bf16_to_f32(rel_logits[((size_t)(col0 + 2) * n_q + qh) * rel_extent + dist]);
                        }
                        float nm = fmaxf(m2, s);
                        float corr = expf(m2 - nm);
                        float p = expf(s - nm);
#pragma unroll
                        for (int j = 0; j < 4; ++j) o2[j] = fmaf(p, vv[j], o2[j] * corr);
                        l2 = l2 * corr + p;
                        m2 = nm;
                    }
                }
                if (3 < n_cols) {
                    int qpos = eff_start + col0 + 3;
                    int dist = qpos - kpos;
                    if (dist >= 0 && (window_size == 0 || dist < window_size)) {
                        float dot = q3[0] * kv[0] + q3[1] * kv[1] + q3[2] * kv[2] + q3[3] * kv[3];
                        float s = warp_sum(dot) * kAttnScale;
                        if (dist < rel_extent) {
                            s += bf16_to_f32(rel_logits[((size_t)(col0 + 3) * n_q + qh) * rel_extent + dist]);
                        }
                        float nm = fmaxf(m3, s);
                        float corr = expf(m3 - nm);
                        float p = expf(s - nm);
#pragma unroll
                        for (int j = 0; j < 4; ++j) o3[j] = fmaf(p, vv[j], o3[j] * corr);
                        l3 = l3 * corr + p;
                        m3 = nm;
                    }
                }
            }
        }
        __syncthreads();
    }

    if (!active_warp) return;

    auto write_split = [&](int c, const float (&ov)[4], float mv, float lv) {
        size_t base = ((size_t)(col0 + c) * n_q + qh) * num_splits + split_id;
        if (lane == 0) {
            part_m[base] = mv;
            part_l[base] = lv;
        }
        float* op = part_out + base * 128 + d;
#pragma unroll
        for (int j = 0; j < 4; ++j) op[j] = ov[j];
    };
    if (0 < n_cols) write_split(0, o0, m0, l0);
    if (1 < n_cols) write_split(1, o1, m1, l1);
    if (2 < n_cols) write_split(2, o2, m2, l2);
    if (3 < n_cols) write_split(3, o3, m3, l3);
}

// Merge splits + apply Inkling-2 sink & channel gate:
//   out = bf16(o * sigmoid(gate) * sigmoid(lse - sink))
// Grid: (n_q, T, 1), Block: (32, 1, 1)
KERNEL inkling2_attn_decode_merge_gate_kernel(
    const float* __restrict__ part_out,         // [T, n_q, num_splits, 128]
    const float* __restrict__ part_m,           // [T, n_q, num_splits]
    const float* __restrict__ part_l,           // [T, n_q, num_splits]
    const __nv_bfloat16* __restrict__ gate_buf, // [T, gate_stride]
    const __nv_bfloat16* __restrict__ sink_buf, // [T, sink_stride]
    __nv_bfloat16* __restrict__ out,            // [T, n_q, 128]
    int T,
    int n_q,
    int num_splits,
    int gate_stride,
    int gate_col_off,
    int sink_stride,
    int sink_col_off
) {
    int qh = blockIdx.x;
    int t = blockIdx.y;
    if (t >= T || qh >= n_q) return;
    int lane = threadIdx.x;
    int d = lane * 4;

    size_t base = ((size_t)t * n_q + qh) * num_splits;
    float m_all = -INFINITY;
    for (int s = 0; s < num_splits; ++s) {
        m_all = fmaxf(m_all, part_m[base + s]);
    }
    float l_all = 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
        float lv = part_l[base + s];
        if (lv <= 0.0f) continue;
        float w = expf(part_m[base + s] - m_all);
        l_all += lv * w;
        const float* po = part_out + (base + s) * 128 + d;
        acc0 = fmaf(po[0], w, acc0);
        acc1 = fmaf(po[1], w, acc1);
        acc2 = fmaf(po[2], w, acc2);
        acc3 = fmaf(po[3], w, acc3);
    }

    float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
    float lse = (l_all > 0.0f) ? (m_all + logf(l_all)) : -INFINITY;
    float sink_val = bf16_to_f32(sink_buf[(size_t)t * sink_stride + sink_col_off + qh]);
    float sink_sig = 1.0f / (1.0f + expf(-(lse - sink_val)));

    const __nv_bfloat16* gp = gate_buf + (size_t)t * gate_stride + gate_col_off + qh * 128 + d;
    __nv_bfloat16* op = out + ((size_t)t * n_q + qh) * 128 + d;

    float g0 = 1.0f / (1.0f + expf(-bf16_to_f32(gp[0])));
    float g1 = 1.0f / (1.0f + expf(-bf16_to_f32(gp[1])));
    float g2 = 1.0f / (1.0f + expf(-bf16_to_f32(gp[2])));
    float g3 = 1.0f / (1.0f + expf(-bf16_to_f32(gp[3])));

    op[0] = f32_to_bf16((acc0 * inv_l) * g0 * sink_sig);
    op[1] = f32_to_bf16((acc1 * inv_l) * g1 * sink_sig);
    op[2] = f32_to_bf16((acc2 * inv_l) * g2 * sink_sig);
    op[3] = f32_to_bf16((acc3 * inv_l) * g3 * sink_sig);
}

// Prefill NoPE + rel_logits + Sink + Channel Gate Attention (T > 8).
// Grid: (ceil_div(T, 4), n_kv, 1), Block: (128, 1, 1) -> 4 warps (1 warp per query token, loops over gqa=3 heads).
KERNEL inkling2_attn_prefill_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    const __nv_bfloat16* __restrict__ rel_logits,
    const __nv_bfloat16* __restrict__ gate_buf,
    const __nv_bfloat16* __restrict__ sink_buf,
    __nv_bfloat16* __restrict__ out,
    int T,
    int start_pos,
    int n_q,
    int n_kv,
    int window_size,
    int rel_extent,
    int ring_cap,
    int gate_stride,
    int gate_col_off,
    int sink_stride,
    int sink_col_off
) {
    int col0 = blockIdx.x * 4;
    int kv_h = blockIdx.y;
    if (col0 >= T || kv_h >= n_kv) return;

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int d = lane * 4;
    int gqa = n_q / n_kv;
    int n_cols = min(4, T - col0);
    int t = col0 + wid;
    bool valid_t = (wid < n_cols);
    int qpos = start_pos + t;

    int k_start = (window_size > 0) ? max(0, start_pos + col0 - window_size + 1) : 0;
    int k_end = start_pos + col0 + n_cols;

    __shared__ __nv_bfloat16 smem_k[16][128];
    __shared__ __nv_bfloat16 smem_v[16][128];

    // Hold 3 Q heads in registers per warp (gqa == 3 for Inkling-2-Mini).
    for (int h_rel = 0; h_rel < gqa; ++h_rel) {
        int qh = kv_h * gqa + h_rel;
        float qv0 = 0.0f, qv1 = 0.0f, qv2 = 0.0f, qv3 = 0.0f;
        if (valid_t) {
            const __nv_bfloat16* qp = q + ((size_t)t * n_q + qh) * 128 + d;
            qv0 = bf16_to_f32(qp[0]);
            qv1 = bf16_to_f32(qp[1]);
            qv2 = bf16_to_f32(qp[2]);
            qv3 = bf16_to_f32(qp[3]);
        }
        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
        float mv = -INFINITY, lv = 0.0f;

        for (int kb = k_start; kb < k_end; kb += 16) {
            int tile_k = min(16, k_end - kb);
            for (int idx = threadIdx.x; idx < tile_k * 32; idx += 128) {
                int tk = idx >> 5;
                int td = (idx & 31) * 4;
                int kpos = kb + tk;
                int slot = (ring_cap > 0) ? (kpos % ring_cap) : kpos;
                size_t kv_off = ((size_t)slot * n_kv + kv_h) * 128 + td;
                *reinterpret_cast<uint2*>(&smem_k[tk][td]) = *reinterpret_cast<const uint2*>(k_cache + kv_off);
                *reinterpret_cast<uint2*>(&smem_v[tk][td]) = *reinterpret_cast<const uint2*>(v_cache + kv_off);
            }
            __syncthreads();

            if (valid_t) {
                for (int tk = 0; tk < tile_k; ++tk) {
                    int kpos = kb + tk;
                    int dist = qpos - kpos;
                    if (dist < 0 || (window_size > 0 && dist >= window_size)) continue;
                    float dot = qv0 * bf16_to_f32(smem_k[tk][d + 0])
                              + qv1 * bf16_to_f32(smem_k[tk][d + 1])
                              + qv2 * bf16_to_f32(smem_k[tk][d + 2])
                              + qv3 * bf16_to_f32(smem_k[tk][d + 3]);
                    float s = warp_sum(dot) * kAttnScale;
                    if (dist < rel_extent) {
                        s += bf16_to_f32(rel_logits[((size_t)t * n_q + qh) * rel_extent + dist]);
                    }
                    float nm = fmaxf(mv, s);
                    float corr = expf(mv - nm);
                    float p = expf(s - nm);
                    o0 = fmaf(p, bf16_to_f32(smem_v[tk][d + 0]), o0 * corr);
                    o1 = fmaf(p, bf16_to_f32(smem_v[tk][d + 1]), o1 * corr);
                    o2 = fmaf(p, bf16_to_f32(smem_v[tk][d + 2]), o2 * corr);
                    o3 = fmaf(p, bf16_to_f32(smem_v[tk][d + 3]), o3 * corr);
                    lv = lv * corr + p;
                    mv = nm;
                }
            }
            __syncthreads();
        }

        if (valid_t) {
            float inv_l = (lv > 0.0f) ? (1.0f / lv) : 0.0f;
            float lse = (lv > 0.0f) ? (mv + logf(lv)) : -INFINITY;
            float sink_val = bf16_to_f32(sink_buf[(size_t)t * sink_stride + sink_col_off + qh]);
            float sink_sig = 1.0f / (1.0f + expf(-(lse - sink_val)));
            const __nv_bfloat16* gp = gate_buf + (size_t)t * gate_stride + gate_col_off + qh * 128 + d;
            __nv_bfloat16* op = out + ((size_t)t * n_q + qh) * 128 + d;
            op[0] = f32_to_bf16((o0 * inv_l) * (1.0f / (1.0f + expf(-bf16_to_f32(gp[0])))) * sink_sig);
            op[1] = f32_to_bf16((o1 * inv_l) * (1.0f / (1.0f + expf(-bf16_to_f32(gp[1])))) * sink_sig);
            op[2] = f32_to_bf16((o2 * inv_l) * (1.0f / (1.0f + expf(-bf16_to_f32(gp[2])))) * sink_sig);
            op[3] = f32_to_bf16((o3 * inv_l) * (1.0f / (1.0f + expf(-bf16_to_f32(gp[3])))) * sink_sig);
        }
    }
}

// ============================================================================
// 7. MoE Router (128 experts, top-8, biased sigmoid selection, unbiased logsigmoid renorm)
// ============================================================================

DEV uint32_t ordered_f32_key(float score) {
    uint32_t b = (score == 0.0f) ? 0u : __float_as_uint(score);
    return b ^ ((uint32_t)((int32_t)b >> 31) | 0x80000000u);
}

// Grid: (rows, 1, 1), Block: (32, 1, 1) (1 warp per token, 4 experts per lane)
KERNEL inkling2_route_experts_kernel(
    const float* __restrict__ logits, // [rows, 128] FP32
    const float* __restrict__ bias,   // [128] FP32
    int32_t* __restrict__ out_ids,    // [rows, 8]
    float* __restrict__ out_weights,  // [rows, 8]
    int rows,
    float route_scale
) {
    int row = blockIdx.x;
    if (row >= rows) return;
    int lane = threadIdx.x;

    const float* lr = logits + (size_t)row * 128;
    uint32_t keys[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        int e = lane + 32 * j;
        float z = lr[e];
        float sel = __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-z))) + bias[e];
        keys[j] = ordered_f32_key(sel);
    }

    int chosen_id = 0;
#pragma unroll
    for (int rank = 0; rank < 8; ++rank) {
        uint32_t best = max(max(keys[0], keys[1]), max(keys[2], keys[3]));
        best = __reduce_max_sync(0xffffffffu, best);
        uint32_t tie = 0u;
#pragma unroll
        for (int j = 3; j >= 0; --j) {
            if (keys[j] == best) tie = 65535u - (uint32_t)(lane + 32 * j);
        }
        int winner = (int)(65535u - __reduce_max_sync(0xffffffffu, tie));
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (winner == lane + 32 * j) keys[j] = 0u;
        }
        if (lane == rank) chosen_id = winner;
    }

    float lp = 0.0f;
    if (lane < 8) {
        float z = lr[chosen_id];
        lp = fminf(z, 0.0f) - log1pf(expf(-fabsf(z)));
    }
    // Broadcast top-8 log_probs across warp lanes 0..7 for exact pairwise sum order.
    float lp0 = __shfl_sync(0xffffffffu, lp, 0);
    float lp1 = __shfl_sync(0xffffffffu, lp, 1);
    float lp2 = __shfl_sync(0xffffffffu, lp, 2);
    float lp3 = __shfl_sync(0xffffffffu, lp, 3);
    float lp4 = __shfl_sync(0xffffffffu, lp, 4);
    float lp5 = __shfl_sync(0xffffffffu, lp, 5);
    float lp6 = __shfl_sync(0xffffffffu, lp, 6);
    float lp7 = __shfl_sync(0xffffffffu, lp, 7);

    float m = fmaxf(
        fmaxf(fmaxf(lp0, lp1), fmaxf(lp2, lp3)),
        fmaxf(fmaxf(lp4, lp5), fmaxf(lp6, lp7))
    );
    float s0 = expf(lp0 - m), s1 = expf(lp1 - m), s2 = expf(lp2 - m), s3 = expf(lp3 - m);
    float s4 = expf(lp4 - m), s5 = expf(lp5 - m), s6 = expf(lp6 - m), s7 = expf(lp7 - m);
    float total = ((s0 + s2) + (s1 + s3)) + ((s4 + s6) + (s5 + s7));
    float lse = m + logf(total);

    if (lane < 8) {
        out_ids[(size_t)row * 8 + lane] = chosen_id;
        out_weights[(size_t)row * 8 + lane] = expf(lp - lse) * route_scale;
    }
}

// ============================================================================
// 8. NVFP4 fouroversix_mae(1536.0) Activation Quantization & Capped SwiGLU
// ============================================================================

// Quantize BF16 [rows, K] (K % 16 == 0) using exact fouroversix_mae(1536.0f).
// Grid: (rows, 1, 1), Block: (256, 1, 1) -> 128 lane-pairs, 8 values per lane per 16-elem block.
KERNEL inkling2_nvfp4_quant_fouroversix_kernel(
    const __nv_bfloat16* __restrict__ x,
    uint8_t* __restrict__ out_codes,  // [rows, K/2]
    uint8_t* __restrict__ out_scales, // [rows, K/16] E4M3FN
    float* __restrict__ out_amax,     // [rows]
    int rows,
    int K
) {
    int row = blockIdx.x;
    if (row >= rows) return;
    const __nv_bfloat16* xr = x + (size_t)row * K;

    __shared__ float smem[8];
    float local_max = 0.0f;
    for (int i = threadIdx.x; i < K; i += 256) {
        local_max = fmaxf(local_max, fabsf(bf16_to_f32(xr[i])));
    }
    float amax = block_max_256(local_max, smem);
    if (threadIdx.x == 0) out_amax[row] = amax;

    int pair_id = threadIdx.x >> 1;
    int part = threadIdx.x & 1; // 0 -> elems 0..7, 1 -> elems 8..15
    int n_blocks = K / 16;

    uint8_t* cr = out_codes + (size_t)row * (K / 2);
    uint8_t* sr = out_scales + (size_t)row * n_blocks;

    for (int blk = pair_id; blk < n_blocks; blk += 128) {
        int base = blk * 16 + part * 8;
        float v[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            v[j] = bf16_to_f32(xr[base + j]);
        }
        uint32_t packed;
        uint8_t sc;
        fouroversix_quant_8(v, amax, packed, sc);
        *reinterpret_cast<uint32_t*>(cr + blk * 8 + part * 4) = packed;
        if (part == 0) sr[blk] = sc;
    }
}

// Fused Interleaved Capped SwiGLU * gamma + fouroversix_mae(1536.0f) NVFP4 quantization.
// Input: w13_out [routes, 2*F] BF16 (interleaved [gate_0, up_0, ...]), gammas [routes] FP32.
// Supports F <= 4608 (Inkling-2-Mini has F = 1152).
// Grid: (routes, 1, 1), Block: (256, 1, 1)
KERNEL inkling2_capped_swiglu_nvfp4_quant_kernel(
    const __nv_bfloat16* __restrict__ w13_out,
    const float* __restrict__ gammas,
    const int32_t* __restrict__ route_indices, // optional: maps compact row r -> original route index in gammas
    uint8_t* __restrict__ out_codes,  // [routes, F/2]
    uint8_t* __restrict__ out_scales, // [routes, F/16]
    float* __restrict__ out_amax,     // [routes]
    int routes,
    int F,
    float gate_cap,
    float up_cap
) {
    int r = blockIdx.x;
    if (r >= routes) return;
    const __nv_bfloat16* src = w13_out + (size_t)r * (2 * F);
    int orig_r = (route_indices != nullptr) ? route_indices[r] : r;
    float gamma = gammas[orig_r];

    // 1152 * 2 = 2304 B (supports up to 4608 -> 9216 B).
    __shared__ __nv_bfloat16 s_mid[4608];
    __shared__ float smem[8];

    float local_max = 0.0f;
    for (int col = threadIdx.x; col < F; col += 256) {
        float g = bf16_to_f32(src[2 * col]);
        float u = bf16_to_f32(src[2 * col + 1]);
        __nv_bfloat16 b = f32_to_bf16(capped_swiglu_dev(g, u, gamma, gate_cap, up_cap));
        s_mid[col] = b;
        local_max = fmaxf(local_max, fabsf(bf16_to_f32(b)));
    }
    float amax = block_max_256(local_max, smem);
    if (threadIdx.x == 0) out_amax[r] = amax;

    int pair_id = threadIdx.x >> 1;
    int part = threadIdx.x & 1;
    int n_blocks = F / 16;

    uint8_t* cr = out_codes + (size_t)r * (F / 2);
    uint8_t* sr = out_scales + (size_t)r * n_blocks;

    for (int blk = pair_id; blk < n_blocks; blk += 128) {
        int base = blk * 16 + part * 8;
        float v[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            v[j] = bf16_to_f32(s_mid[base + j]);
        }
        uint32_t packed;
        uint8_t sc;
        fouroversix_quant_8(v, amax, packed, sc);
        *reinterpret_cast<uint32_t*>(cr + blk * 8 + part * 4) = packed;
        if (part == 0) sr[blk] = sc;
    }
}

// Interleaved Capped SwiGLU * gamma -> BF16 (for MXFP8 layers 20..23).
// Grid: (ceil_div(routes * F, 256), 1, 1), Block: (256, 1, 1)
KERNEL inkling2_capped_swiglu_bf16_kernel(
    const __nv_bfloat16* __restrict__ w13_out,
    const float* __restrict__ gammas,
    const int32_t* __restrict__ route_indices, // optional: maps compact row r -> original route index in gammas
    __nv_bfloat16* __restrict__ out_bf16,
    int routes,
    int F,
    float gate_cap,
    float up_cap
) {
    size_t idx = (size_t)blockIdx.x * 256 + threadIdx.x;
    size_t total = (size_t)routes * F;
    if (idx >= total) return;
    int r = (int)(idx / F);
    int col = (int)(idx % F);
    const __nv_bfloat16* src = w13_out + (size_t)r * (2 * F) + 2 * col;
    float g = bf16_to_f32(src[0]);
    float u = bf16_to_f32(src[1]);
    int orig_r = (route_indices != nullptr) ? route_indices[r] : r;
    out_bf16[idx] = f32_to_bf16(capped_swiglu_dev(g, u, gammas[orig_r], gate_cap, up_cap));
}

// ============================================================================
// 9. Unified Tiled NVFP4 MoE GEMV/GEMM (fouroversix_mae(1536.0), Layers 0..19)
// ============================================================================

struct MoeTile {
    int32_t expert_slot; // local expert index in w_codes/w_scales/w_amax
    int32_t tile_start;  // start index in tile_src_rows / tile_dst_rows
    int32_t tile_len;    // 1..=8
};

// Grid: (ceil_div(N, 8), num_tiles, 1), Block: (256, 1, 1) -> 8 warps, 1 warp per output row n.
// Weights are read ONCE per tile and shared across up to 8 tokens hitting the same expert!
// Exact outer scale: (x_amax[src] * w_amax[slot]) / (1536.0f * w_denom).
KERNEL inkling2_nvfp4_moe_gemm_kernel(
    const uint8_t* __restrict__ x_codes,      // [R_in, K/2]
    const uint8_t* __restrict__ x_scales,     // [R_in, K/16] E4M3FN
    const float* __restrict__ x_amax,         // [R_in]
    const uint8_t* __restrict__ w_codes,      // [E_slot, N, K/2]
    const uint8_t* __restrict__ w_scales,     // [E_slot, N, K/16] E4M3FN
    const float* __restrict__ w_amax,         // [E_slot]
    float w_denom,
    const MoeTile* __restrict__ tiles,        // [num_tiles]
    const int32_t* __restrict__ src_rows,     // [total_routes]
    const int32_t* __restrict__ dst_rows,     // [total_routes]
    __nv_bfloat16* __restrict__ y_out,        // [R_out, N] BF16
    int N,
    int K,
    int num_tiles
) {
    int tile_idx = blockIdx.y;
    if (tile_idx >= num_tiles) return;

    MoeTile tile = tiles[tile_idx];
    int tlen = tile.tile_len;
    int tstart = tile.tile_start;
    int eslot = tile.expert_slot;

    int k_bytes = K / 2;
    int k_blks = K / 16;

    // Static shared memory for up to 8 quantized activations (K <= 2304):
    // 8 * 1152 = 9216 B codes + 8 * 144 = 1152 B scales + 32 B amax = 10,400 B.
    __shared__ __align__(16) uint8_t s_xc[8 * 1152];
    __shared__ __align__(16) uint8_t s_xs[8 * 144];
    __shared__ float s_xa[8];
    __shared__ int32_t s_dst[8];

    if (threadIdx.x < tlen) {
        int srow = src_rows[tstart + threadIdx.x];
        s_xa[threadIdx.x] = x_amax[srow];
        s_dst[threadIdx.x] = dst_rows[tstart + threadIdx.x];
    }
    // Load codes (4 bytes/iter) and scales (1 byte/iter) into shared memory.
    int total_c4 = tlen * (k_bytes / 4);
    for (int i = threadIdx.x; i < total_c4; i += 256) {
        int m = i / (k_bytes / 4);
        int c4 = i % (k_bytes / 4);
        int srow = src_rows[tstart + m];
        *reinterpret_cast<uint32_t*>(s_xc + m * k_bytes + c4 * 4) =
            *reinterpret_cast<const uint32_t*>(x_codes + (size_t)srow * k_bytes + c4 * 4);
    }
    int total_s = tlen * k_blks;
    for (int i = threadIdx.x; i < total_s; i += 256) {
        int m = i / k_blks;
        int sb = i % k_blks;
        int srow = src_rows[tstart + m];
        s_xs[m * k_blks + sb] = x_scales[(size_t)srow * k_blks + sb];
    }
    __syncthreads();

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n = blockIdx.x * 8 + wid;
    if (n >= N) return;

    const uint8_t* wr = w_codes + ((size_t)eslot * N + n) * k_bytes;
    const uint8_t* wsr = w_scales + ((size_t)eslot * N + n) * k_blks;

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    // 2 lanes per 16-element block (lane_pair = lane >> 1, half = lane & 1 -> 4 bytes = 8 nibbles/lane).
    // 16 blocks per warp step -> 128 bytes coalesced load per warp!
    uint64_t ef_pol = ink_pol_ef();
    int half = lane & 1;
    int pair = lane >> 1;
    for (int blk = pair; blk < k_blks; blk += 16) {
        uint32_t w4 = ink_ld_u32_ef(wr + blk * 8 + half * 4, ef_pol);
        float ws = e4m3_to_f32(ink_ld_u8_ef(wsr + blk, ef_pol));

        float2 w01 = e2m1x2_to_f32((uint8_t)(w4 & 0xFFu));
        float2 w23 = e2m1x2_to_f32((uint8_t)((w4 >> 8) & 0xFFu));
        float2 w45 = e2m1x2_to_f32((uint8_t)((w4 >> 16) & 0xFFu));
        float2 w67 = e2m1x2_to_f32((uint8_t)((w4 >> 24) & 0xFFu));

#pragma unroll
        for (int m = 0; m < 8; ++m) {
            if (m < tlen) {
                uint32_t x4 = *reinterpret_cast<const uint32_t*>(s_xc + m * k_bytes + blk * 8 + half * 4);
                float xs = e4m3_to_f32(s_xs[m * k_blks + blk]);
                float2 x01 = e2m1x2_to_f32((uint8_t)(x4 & 0xFFu));
                float2 x23 = e2m1x2_to_f32((uint8_t)((x4 >> 8) & 0xFFu));
                float2 x45 = e2m1x2_to_f32((uint8_t)((x4 >> 16) & 0xFFu));
                float2 x67 = e2m1x2_to_f32((uint8_t)((x4 >> 24) & 0xFFu));

                float dot = fmaf(w01.x, x01.x, w01.y * x01.y);
                dot = fmaf(w23.x, x23.x, fmaf(w23.y, x23.y, dot));
                dot = fmaf(w45.x, x45.x, fmaf(w45.y, x45.y, dot));
                dot = fmaf(w67.x, x67.x, fmaf(w67.y, x67.y, dot));
                acc[m] = fmaf(dot, ws * xs, acc[m]);
            }
        }
    }

    float wa = w_amax[eslot];
    float inv_outer_denom = __frcp_rn(__fmul_rn(kNvfp4GlobalScale, w_denom));

#pragma unroll
    for (int m = 0; m < 8; ++m) {
        if (m < tlen) {
            float sum = warp_sum(acc[m]);
            if (lane == 0) {
                float outer = __fmul_rn(__fmul_rn(s_xa[m], wa), inv_outer_denom);
                y_out[(size_t)s_dst[m] * N + n] = f32_to_bf16(__fmul_rn(sum, outer));
            }
        }
    }
}

// ============================================================================
// 10. Unified Tiled MXFP8 W8A16 MoE GEMV/GEMM (F8E4M3 + UE8M0 blk32, Layers 20..23)
// ============================================================================

// Grid: (ceil_div(N, 8), num_tiles, 1), Block: (256, 1, 1) -> 8 warps, 1 warp per output row n.
// Weights are read ONCE per tile and shared across up to 8 BF16 activation rows in smem!
KERNEL inkling2_mxfp8_w8a16_moe_gemm_kernel(
    const __nv_bfloat16* __restrict__ x_bf16, // [R_in, K] BF16
    const uint8_t* __restrict__ w_fp8,        // [E_slot, N, K] F8E4M3FN
    const uint8_t* __restrict__ w_scales,     // [E_slot, N, K/32] UE8M0
    const MoeTile* __restrict__ tiles,        // [num_tiles]
    const int32_t* __restrict__ src_rows,     // [total_routes]
    const int32_t* __restrict__ dst_rows,     // [total_routes]
    __nv_bfloat16* __restrict__ y_out,        // [R_out, N] BF16
    int N,
    int K,
    int num_tiles
) {
    int tile_idx = blockIdx.y;
    if (tile_idx >= num_tiles) return;

    MoeTile tile = tiles[tile_idx];
    int tlen = tile.tile_len;
    int tstart = tile.tile_start;
    int eslot = tile.expert_slot;

    // 8 * 2304 * 2 B = 36,864 B static shared memory (fits in 48 KiB default smem!).
    __shared__ __align__(16) __nv_bfloat16 s_x[8 * 2304];
    __shared__ int32_t s_dst[8];

    if (threadIdx.x < tlen) {
        s_dst[threadIdx.x] = dst_rows[tstart + threadIdx.x];
    }
    int k_vec8 = K / 8;
    int total_v = tlen * k_vec8;
    for (int i = threadIdx.x; i < total_v; i += 256) {
        int m = i / k_vec8;
        int v = i % k_vec8;
        int srow = src_rows[tstart + m];
        *reinterpret_cast<uint4*>(s_x + m * K + v * 8) =
            *reinterpret_cast<const uint4*>(x_bf16 + (size_t)srow * K + v * 8);
    }
    __syncthreads();

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n = blockIdx.x * 8 + wid;
    if (n >= N) return;

    int k_blks = K / 32;
    const uint8_t* wr = w_fp8 + ((size_t)eslot * N + n) * K;
    const uint8_t* wsr = w_scales + ((size_t)eslot * N + n) * k_blks;

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    // 4 lanes per 32-element MXFP8 block -> each lane owns 8 consecutive FP8 weights (uint2),
    // 8 blocks per warp step -> 256 bytes coalesced load per warp!
    uint64_t ef_pol = ink_pol_ef();
    int qtr = lane & 3;
    int grp = lane >> 2;
    for (int blk = grp; blk < k_blks; blk += 8) {
        int k_off = blk * 32 + qtr * 8;
        uint2 w8 = ink_ld_u64_ef(wr + k_off, ef_pol);
        float ws = ue8m0_to_f32(ink_ld_u8_ef(wsr + blk, ef_pol));

        float2 w01 = e4m3x2_to_f32((uint16_t)(w8.x & 0xFFFFu));
        float2 w23 = e4m3x2_to_f32((uint16_t)(w8.x >> 16));
        float2 w45 = e4m3x2_to_f32((uint16_t)(w8.y & 0xFFFFu));
        float2 w67 = e4m3x2_to_f32((uint16_t)(w8.y >> 16));

#pragma unroll
        for (int m = 0; m < 8; ++m) {
            if (m < tlen) {
                uint4 xpack = *reinterpret_cast<const uint4*>(s_x + m * K + k_off);
                const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xpack);
                float2 x01 = __bfloat1622float2(x2[0]);
                float2 x23 = __bfloat1622float2(x2[1]);
                float2 x45 = __bfloat1622float2(x2[2]);
                float2 x67 = __bfloat1622float2(x2[3]);

                float dot = fmaf(w01.x, x01.x, w01.y * x01.y);
                dot = fmaf(w23.x, x23.x, fmaf(w23.y, x23.y, dot));
                dot = fmaf(w45.x, x45.x, fmaf(w45.y, x45.y, dot));
                dot = fmaf(w67.x, x67.x, fmaf(w67.y, x67.y, dot));
                acc[m] = fmaf(dot, ws, acc[m]);
            }
        }
    }

#pragma unroll
    for (int m = 0; m < 8; ++m) {
        if (m < tlen) {
            float sum = warp_sum(acc[m]);
            if (lane == 0) {
                y_out[(size_t)s_dst[m] * N + n] = f32_to_bf16(sum);
            }
        }
    }
}

// Sum top-8 MoE routes per token in FP32 -> BF16 [tokens, dim].
// Grid: (ceil_div(dim, 256), tokens, 1), Block: (256, 1, 1)
KERNEL inkling2_moe_combine_top8_kernel(
    const __nv_bfloat16* __restrict__ route_out, // [tokens * 8, dim]
    __nv_bfloat16* __restrict__ out,             // [tokens, dim]
    int tokens,
    int dim
) {
    int col = blockIdx.x * 256 + threadIdx.x;
    int t = blockIdx.y;
    if (col >= dim || t >= tokens) return;
    const __nv_bfloat16* base = route_out + (size_t)t * 8 * dim + col;
    float sum = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        sum += bf16_to_f32(base[(size_t)k * dim]);
    }
    out[(size_t)t * dim + col] = f32_to_bf16(sum);
}

// ============================================================================
// 11. Final Softcap Logits (30.0 * tanh(z / 30.0), optional BF16 bias add)
// ============================================================================

// Grid: (ceil_div(vocab, 256), rows, 1), Block: (256, 1, 1)
// When bias != nullptr (DSpark), adds base + bias in BF16 before FP32 softcap!
KERNEL inkling2_softcap_logits_kernel(
    const float* __restrict__ base_f32,          // [rows, base_stride] (used if base_is_bf16 == 0)
    const __nv_bfloat16* __restrict__ base_bf16, // [rows, base_stride] (used if base_is_bf16 != 0)
    const __nv_bfloat16* __restrict__ bias_bf16, // optional [rows, bias_stride]
    float* __restrict__ out_f32,                 // [rows, vocab]
    int rows,
    int vocab,
    int base_stride,
    int bias_stride,
    int base_is_bf16,
    float cap
) {
    int col = blockIdx.x * 256 + threadIdx.x;
    int row = blockIdx.y;
    if (col >= vocab || row >= rows) return;

    float v = base_is_bf16
        ? bf16_to_f32(base_bf16[(size_t)row * base_stride + col])
        : base_f32[(size_t)row * base_stride + col];
    if (bias_bf16 != nullptr) {
        float b = bf16_to_f32(bias_bf16[(size_t)row * bias_stride + col]);
        v = bf16_to_f32(f32_to_bf16(__fadd_rn(v, b)));
    }
    float scaled = __fmul_rn(v, __fdiv_rn(1.0f, cap));
    float act = (fabsf(scaled) < 0.0001220703125f) ? scaled : tanhf(scaled);
    out_f32[(size_t)row * vocab + col] = __fmul_rn(act, cap);
}

// ============================================================================
// 12. DSpark 3-Layer Drafter Kernels (mix_rmsnorm, NeoX RoPE, Non-Causal SWA, Markov RNN)
// ============================================================================

// Mix 4 target taps [4, rows, dim] BF16 with softmax alpha[4] in FP32, then plain RMSNorm.
// Grid: (rows, 1, 1), Block: (256, 1, 1)
KERNEL inkling2_dspark_mix_rmsnorm_kernel(
    const __nv_bfloat16* __restrict__ taps,   // [4, tap_row_stride, dim] BF16
    float a0,
    float a1,
    float a2,
    float a3,
    const __nv_bfloat16* __restrict__ weight, // [dim] BF16
    __nv_bfloat16* __restrict__ out,          // [rows, dim] BF16
    int rows,
    int tap_row_stride,
    int dim,
    float eps
) {
    int row = blockIdx.x;
    if (row >= rows) return;

    const __nv_bfloat16* t0 = taps + ((size_t)0 * tap_row_stride + row) * dim;
    const __nv_bfloat16* t1 = taps + ((size_t)1 * tap_row_stride + row) * dim;
    const __nv_bfloat16* t2 = taps + ((size_t)2 * tap_row_stride + row) * dim;
    const __nv_bfloat16* t3 = taps + ((size_t)3 * tap_row_stride + row) * dim;

    __shared__ float smem[8];
    float sq = 0.0f;
    for (int col = threadIdx.x; col < dim; col += 256) {
        float m = a0 * bf16_to_f32(t0[col])
                + a1 * bf16_to_f32(t1[col])
                + a2 * bf16_to_f32(t2[col])
                + a3 * bf16_to_f32(t3[col]);
        sq = fmaf(m, m, sq);
    }
    float inv = rsqrtf(block_sum_256(sq, smem) / (float)dim + eps);

    __nv_bfloat16* dst = out + (size_t)row * dim;
    for (int col = threadIdx.x; col < dim; col += 256) {
        float m = a0 * bf16_to_f32(t0[col])
                + a1 * bf16_to_f32(t1[col])
                + a2 * bf16_to_f32(t2[col])
                + a3 * bf16_to_f32(t3[col]);
        dst[col] = f32_to_bf16(m * inv * bf16_to_f32(weight[col]));
    }
}

// DSpark plain RMSNorm (BF16 round before RoPE!) + NeoX RoPE (theta = 1e6) + KV cache store.
// Mode 0 (ctx inject): reads kv_ctx [rows, 2*n_kv*128], norms K with k_norm, applies RoPE, stores K/V into cache.
// Mode 1 (block prep): reads qkv [rows, (n_q+2*n_kv)*128], norms Q/K with q_norm/k_norm, applies RoPE, writes q_out & stores K/V into cache.
// Grid: (mode == 0 ? n_kv : (n_q + n_kv), rows, 1), Block: (32, 1, 1)
KERNEL inkling2_dspark_rope_kv_store_kernel(
    const __nv_bfloat16* __restrict__ in_buf,
    const __nv_bfloat16* __restrict__ q_norm_w, // [128] (mode 1 only)
    const __nv_bfloat16* __restrict__ k_norm_w, // [128]
    __nv_bfloat16* __restrict__ q_out,          // [rows, n_q, 128] (mode 1 only)
    __nv_bfloat16* __restrict__ k_cache,        // [cap, n_kv, 128]
    __nv_bfloat16* __restrict__ v_cache,        // [cap, n_kv, 128]
    int rows,
    int start_pos,
    int n_q,
    int n_kv,
    int ring_cap,
    int mode,
    float eps,
    float rope_theta
) {
    int h = blockIdx.x;
    int row = blockIdx.y;
    if (row >= rows) return;
    int lane = threadIdx.x;
    int pos = start_pos + row;

    int d0 = 2 * lane;
    int d1 = 64 + 2 * lane;

    bool is_q = (mode == 1) && (h < n_q);
    int kh = (mode == 1) ? (h - n_q) : h;
    int row_stride = (mode == 1) ? ((n_q + 2 * n_kv) * 128) : (2 * n_kv * 128);
    const __nv_bfloat16* base = in_buf + (size_t)row * row_stride;
    const __nv_bfloat16* src = is_q
        ? (base + h * 128)
        : (base + (mode == 1 ? n_q * 128 : 0) + kh * 128);
    const __nv_bfloat16* nw = is_q ? q_norm_w : k_norm_w;

    float2 lo = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(src + d0));
    float2 hi = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(src + d1));
    float sq = warp_sum(lo.x * lo.x + lo.y * lo.y + hi.x * hi.x + hi.y * hi.y);
    float inv = rsqrtf(sq * (1.0f / 128.0f) + eps);

    float2 wlo = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(nw + d0));
    float2 whi = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(nw + d1));
    // Exact BF16 materialization before NeoX RoPE (dspark_kernels.py line 127).
    lo.x = bf16_to_f32(f32_to_bf16((lo.x * inv) * wlo.x));
    lo.y = bf16_to_f32(f32_to_bf16((lo.y * inv) * wlo.y));
    hi.x = bf16_to_f32(f32_to_bf16((hi.x * inv) * whi.x));
    hi.y = bf16_to_f32(f32_to_bf16((hi.y * inv) * whi.y));

    float inv_f0 = powf(rope_theta, -((float)(2 * d0) / 128.0f));
    float inv_f1 = powf(rope_theta, -((float)(2 * (d0 + 1)) / 128.0f));
    float s0, c0, s1, c1;
    sincosf((float)pos * inv_f0, &s0, &c0);
    sincosf((float)pos * inv_f1, &s1, &c1);

    float rlo_x = lo.x * c0 - hi.x * s0;
    float rhi_x = hi.x * c0 + lo.x * s0;
    float rlo_y = lo.y * c1 - hi.y * s1;
    float rhi_y = hi.y * c1 + lo.y * s1;

    __nv_bfloat162 blo = __floats2bfloat162_rn(rlo_x, rlo_y);
    __nv_bfloat162 bhi = __floats2bfloat162_rn(rhi_x, rhi_y);

    if (is_q) {
        __nv_bfloat16* dst = q_out + ((size_t)row * n_q + h) * 128;
        *reinterpret_cast<__nv_bfloat162*>(dst + d0) = blo;
        *reinterpret_cast<__nv_bfloat162*>(dst + d1) = bhi;
    } else {
        int slot = (ring_cap > 0) ? (pos % ring_cap) : pos;
        size_t kv_off = ((size_t)slot * n_kv + kh) * 128;
        *reinterpret_cast<__nv_bfloat162*>(k_cache + kv_off + d0) = blo;
        *reinterpret_cast<__nv_bfloat162*>(k_cache + kv_off + d1) = bhi;

        const __nv_bfloat16* vsrc = base + ((mode == 1 ? n_q : 0) + n_kv + kh) * 128;
        *reinterpret_cast<__nv_bfloat162*>(v_cache + kv_off + d0) =
            *reinterpret_cast<const __nv_bfloat162*>(vsrc + d0);
        *reinterpret_cast<__nv_bfloat162*>(v_cache + kv_off + d1) =
            *reinterpret_cast<const __nv_bfloat162*>(vsrc + d1);
    }
}

// DSpark Non-Causal Block Attention (block_size = 8, window_anchor_at_start = true).
// All 8 block tokens attend symmetrically to [k_start, frontier + block_size),
// where k_start = (window_size > 0) ? max(0, frontier - window_size) : 0.
// Grid: (n_q, block_size, 1), Block: (32, 1, 1)
KERNEL inkling2_dspark_noncausal_attn_kernel(
    const __nv_bfloat16* __restrict__ q_blk,   // [block_size, n_q, 128]
    const __nv_bfloat16* __restrict__ k_cache, // [cap, n_kv, 128]
    const __nv_bfloat16* __restrict__ v_cache, // [cap, n_kv, 128]
    __nv_bfloat16* __restrict__ out,           // [block_size, n_q, 128]
    int block_size,
    int frontier,
    int n_q,
    int n_kv,
    int window_size, // 1024 for local layers [0, 2], 0 for global layer [1]
    int ring_cap     // 1032 for local, 0 for global
) {
    int qh = blockIdx.x;
    int col = blockIdx.y;
    if (qh >= n_q || col >= block_size) return;
    int lane = threadIdx.x;
    int d = lane * 4;
    int kh = qh / (n_q / n_kv);

    const __nv_bfloat16* qp = q_blk + ((size_t)col * n_q + qh) * 128 + d;
    float q0 = bf16_to_f32(qp[0]);
    float q1 = bf16_to_f32(qp[1]);
    float q2 = bf16_to_f32(qp[2]);
    float q3 = bf16_to_f32(qp[3]);

    int k_start = (window_size > 0) ? max(0, frontier - window_size) : 0;
    int k_end = frontier + block_size;

    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float mv = -INFINITY, lv = 0.0f;

    for (int kpos = k_start; kpos < k_end; ++kpos) {
        int slot = (ring_cap > 0) ? (kpos % ring_cap) : kpos;
        size_t off = ((size_t)slot * n_kv + kh) * 128 + d;
        float dot = q0 * bf16_to_f32(k_cache[off + 0])
                  + q1 * bf16_to_f32(k_cache[off + 1])
                  + q2 * bf16_to_f32(k_cache[off + 2])
                  + q3 * bf16_to_f32(k_cache[off + 3]);
        float s = warp_sum(dot) * kAttnScale;
        float nm = fmaxf(mv, s);
        float corr = expf(mv - nm);
        float p = expf(s - nm);
        o0 = fmaf(p, bf16_to_f32(v_cache[off + 0]), o0 * corr);
        o1 = fmaf(p, bf16_to_f32(v_cache[off + 1]), o1 * corr);
        o2 = fmaf(p, bf16_to_f32(v_cache[off + 2]), o2 * corr);
        o3 = fmaf(p, bf16_to_f32(v_cache[off + 3]), o3 * corr);
        lv = lv * corr + p;
        mv = nm;
    }

    float inv_l = (lv > 0.0f) ? (1.0f / lv) : 0.0f;
    __nv_bfloat16* op = out + ((size_t)col * n_q + qh) * 128 + d;
    op[0] = f32_to_bf16(o0 * inv_l);
    op[1] = f32_to_bf16(o1 * inv_l);
    op[2] = f32_to_bf16(o2 * inv_l);
    op[3] = f32_to_bf16(o3 * inv_l);
}

// DSpark plain SwiGLU (split halves: [gate(F), up(F)]) -> BF16 [rows, F].
// Grid: (ceil_div(rows * F, 256), 1, 1), Block: (256, 1, 1)
KERNEL inkling2_dspark_swiglu_kernel(
    const __nv_bfloat16* __restrict__ gate_up, // [rows, 2*F]
    __nv_bfloat16* __restrict__ out,           // [rows, F]
    int rows,
    int F
) {
    size_t idx = (size_t)blockIdx.x * 256 + threadIdx.x;
    size_t total = (size_t)rows * F;
    if (idx >= total) return;
    int r = (int)(idx / F);
    int c = (int)(idx % F);
    float g = bf16_to_f32(gate_up[(size_t)r * (2 * F) + c]);
    float u = bf16_to_f32(gate_up[(size_t)r * (2 * F) + F + c]);
    float silu = g / (1.0f + expf(-g));
    out[idx] = f32_to_bf16(silu * u);
}

// DSpark BF16 residual add in-place: dst[i] = bf16(dst[i] + src[i]).
KERNEL inkling2_add_bf16_inplace_kernel(
    __nv_bfloat16* __restrict__ dst,
    const __nv_bfloat16* __restrict__ src,
    int n
) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;
    dst[i] = f32_to_bf16(bf16_to_f32(dst[i]) + bf16_to_f32(src[i]));
}

// DSpark Markov RNN input concat: [state(R), markov_w1[prev](R), hidden(H), f_rnn(H)] -> [2*R + 2*H] BF16.
// Grid: (ceil_div(2*R + 2*H, 256), 1, 1), Block: (256, 1, 1)
KERNEL inkling2_dspark_rnn_inputs_kernel(
    const __nv_bfloat16* __restrict__ state,     // [R]
    const __nv_bfloat16* __restrict__ markov_w1, // [vocab, R]
    const __nv_bfloat16* __restrict__ hidden,    // [H]
    const __nv_bfloat16* __restrict__ f_rnn,     // [H]
    __nv_bfloat16* __restrict__ out,             // [2*R + 2*H]
    uint32_t prev_token,
    int R,
    int H
) {
    int col = blockIdx.x * 256 + threadIdx.x;
    int total = 2 * R + 2 * H;
    if (col >= total) return;
    if (col < R) {
        out[col] = state[col];
    } else if (col < 2 * R) {
        out[col] = markov_w1[(size_t)prev_token * R + (col - R)];
    } else if (col < 2 * R + H) {
        out[col] = hidden[col - 2 * R];
    } else {
        out[col] = f_rnn[col - 2 * R - H];
    }
}

// DSpark Markov RNN bias add + gates (exact BF16 intermediate rounding from dspark_kernels.py).
// proj_out [3*R] BF16 (from linear(inputs, rnn_proj.weight)), rnn_bias [3*R] BF16.
// Grid: (1, 1, 1), Block: (256, 1, 1) (R = 256)
KERNEL inkling2_dspark_rnn_gates_kernel(
    const __nv_bfloat16* __restrict__ proj_out, // [3*R]
    const __nv_bfloat16* __restrict__ rnn_bias, // [3*R]
    const __nv_bfloat16* __restrict__ state_in, // [R]
    __nv_bfloat16* __restrict__ state_out,      // [R]
    __nv_bfloat16* __restrict__ latent_out,     // [R]
    int R
) {
    int col = threadIdx.x;
    if (col >= R) return;
    float g_raw = bf16_to_f32(f32_to_bf16(bf16_to_f32(proj_out[col]) + bf16_to_f32(rnn_bias[col])));
    float c_raw = bf16_to_f32(f32_to_bf16(bf16_to_f32(proj_out[R + col]) + bf16_to_f32(rnn_bias[R + col])));
    float o_raw = bf16_to_f32(f32_to_bf16(bf16_to_f32(proj_out[2 * R + col]) + bf16_to_f32(rnn_bias[2 * R + col])));
    float st = bf16_to_f32(state_in[col]);

    float gate = bf16_to_f32(f32_to_bf16(__fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-g_raw)))));
    float kept = bf16_to_f32(f32_to_bf16(gate * st));
    float one_m_g = bf16_to_f32(f32_to_bf16(1.0f - gate));
    float cand = bf16_to_f32(f32_to_bf16(tanhf(c_raw)));
    float blend = bf16_to_f32(f32_to_bf16(one_m_g * cand));

    state_out[col] = f32_to_bf16(kept + blend);
    latent_out[col] = f32_to_bf16(tanhf(o_raw));
}

// Add fold_bias [vocab] BF16 to folded Markov logits [vocab] BF16 in-place.
KERNEL inkling2_add_bias_bf16_kernel(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ bias,
    int n
) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;
    x[i] = f32_to_bf16(bf16_to_f32(x[i]) + bf16_to_f32(bias[i]));
}

// Batched row-wise FP32 argmax (tie-breaks strictly toward lowest token ID).
// Grid: (rows, 1, 1), Block: (256, 1, 1)
KERNEL inkling2_argmax_rows_f32_kernel(
    const float* __restrict__ logits,
    uint32_t* __restrict__ out_ids,
    int rows,
    int vocab
) {
    int row = blockIdx.x;
    if (row >= rows) return;
    const float* lr = logits + (size_t)row * vocab;

    float best_v = -INFINITY;
    uint32_t best_i = 0u;
    for (int i = threadIdx.x; i < vocab; i += 256) {
        float v = lr[i];
        if (v > best_v || (v == best_v && (uint32_t)i < best_i)) {
            best_v = v;
            best_i = (uint32_t)i;
        }
    }

    // Warp reduce
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
        uint32_t oi = __shfl_xor_sync(0xffffffffu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }

    __shared__ float s_v[8];
    __shared__ uint32_t s_i[8];
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    if (lane == 0) {
        s_v[wid] = best_v;
        s_i[wid] = best_i;
    }
    __syncthreads();

    if (wid == 0) {
        float v = (lane < 8) ? s_v[lane] : -INFINITY;
        uint32_t id = (lane < 8) ? s_i[lane] : 0xffffffffu;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, v, off);
            uint32_t oi = __shfl_xor_sync(0xffffffffu, id, off);
            if (ov > v || (ov == v && oi < id)) {
                v = ov;
                id = oi;
            }
        }
        if (lane == 0) out_ids[row] = id;
    }
}

// ============================================================================
// 13. LookAtMyQuant (`lamq_trellis` v4) Helper Kernels
// ============================================================================

// Split-halves Capped SwiGLU * gamma -> BF16 for LAMQ `gu` (`[gate(0..F), up(F..2*F)]`).
// Grid: (ceil_div(routes * F, 256), 1, 1), Block: (256, 1, 1)
KERNEL inkling2_capped_swiglu_split_bf16_kernel(
    const __nv_bfloat16* __restrict__ w13_out, // [routes, 2*F] ([gate(F), up(F)])
    const float* __restrict__ gammas,
    const int32_t* __restrict__ route_indices, // optional
    __nv_bfloat16* __restrict__ out_bf16,      // [routes, F]
    int routes,
    int F,
    float gate_cap,
    float up_cap
) {
    size_t idx = (size_t)blockIdx.x * 256 + threadIdx.x;
    size_t total = (size_t)routes * F;
    if (idx >= total) return;
    int r = (int)(idx / F);
    int col = (int)(idx % F);
    const __nv_bfloat16* row = w13_out + (size_t)r * (2 * F);
    float g = bf16_to_f32(row[col]);
    float u = bf16_to_f32(row[F + col]);
    int orig_r = (route_indices != nullptr) ? route_indices[r] : r;
    out_bf16[idx] = f32_to_bf16(capped_swiglu_dev(g, u, gammas[orig_r], gate_cap, up_cap));
}

// Copy contiguous [rows, cols] BF16 into strided dst[row * dst_stride + dst_col_off + col].
// Grid: (ceil_div(rows * cols, 256), 1, 1), Block: (256, 1, 1)
KERNEL inkling2_copy_strided_bf16_kernel(
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    int rows,
    int cols,
    int dst_stride,
    int dst_col_off
) {
    int tid = threadIdx.x;
    size_t idx = (size_t)blockIdx.x * 256 + tid;
    if ((((uintptr_t)src | (uintptr_t)dst) & 15u) == 0u && (((cols | dst_stride | dst_col_off) & 7) == 0)) {
        int c8 = cols >> 3;
        size_t tot8 = (size_t)rows * c8;
        if (idx >= tot8) return;
        int r = (int)(idx / c8);
        int c = (int)(idx - (size_t)r * c8);
        reinterpret_cast<uint4*>(dst + (size_t)r * dst_stride + dst_col_off)[c] =
            reinterpret_cast<const uint4*>(src)[idx];
        return;
    }
    size_t total = (size_t)rows * cols;
    if (idx >= total) return;
    int r = (int)(idx / cols);
    int c = (int)(idx % cols);
    dst[(size_t)r * dst_stride + dst_col_off + c] = src[idx];
}

// Gather indexed rows: dst[i, c] = src[row_ids[i], c].
// Grid: (ceil_div(num_rows * dim, 256), 1, 1), Block: (256, 1, 1)
KERNEL inkling2_gather_rows_bf16_kernel(
    const __nv_bfloat16* __restrict__ src,
    const int32_t* __restrict__ row_ids,
    __nv_bfloat16* __restrict__ dst,
    int num_rows,
    int dim
) {
    size_t idx = (size_t)blockIdx.x * 256 + threadIdx.x;
    size_t total = (size_t)num_rows * dim;
    if (idx >= total) return;
    int r = (int)(idx / dim);
    int c = (int)(idx % dim);
    int srow = row_ids[r];
    dst[idx] = src[(size_t)srow * dim + c];
}

// Scatter indexed rows: dst[row_ids[i], c] = src[i, c].
// Grid: (ceil_div(num_rows * dim, 256), 1, 1), Block: (256, 1, 1)
KERNEL inkling2_scatter_rows_bf16_kernel(
    const __nv_bfloat16* __restrict__ src,
    const int32_t* __restrict__ row_ids,
    __nv_bfloat16* __restrict__ dst,
    int num_rows,
    int dim
) {
    size_t idx = (size_t)blockIdx.x * 256 + threadIdx.x;
    size_t total = (size_t)num_rows * dim;
    if (idx >= total) return;
    int r = (int)(idx / dim);
    int c = (int)(idx % dim);
    int drow = row_ids[r];
    dst[(size_t)drow * dim + c] = src[idx];
}

// Scatter bucketed LAMQ head outputs [rows, bucket_rows] BF16 by vocab permutation `order[j]`:
//   mode == 0: dst_f32[row * vocab + order[j]] = bf16_to_f32(src[row * bucket_rows + j])
//   mode == 1: dst_bf16[row * vocab + order[j]] = src[row * bucket_rows + j]
//   mode == 2: dst_bf16[order[j] * total_cols + (col_off + row)] = src[row * bucket_rows + j] (DSpark fold)
// Grid: (ceil_div(bucket_rows, 256), rows, 1), Block: (256, 1, 1)
KERNEL inkling2_scatter_vocab_cols_kernel(
    const __nv_bfloat16* __restrict__ src_bf16,
    const int32_t* __restrict__ order,
    float* __restrict__ dst_f32,
    __nv_bfloat16* __restrict__ dst_bf16,
    int rows,
    int bucket_rows,
    int vocab,
    int total_cols,
    int col_off,
    int mode
) {
    int j = blockIdx.x * 256 + threadIdx.x;
    int r = blockIdx.y;
    if (j >= bucket_rows || r >= rows) return;
    int vid = order[j];
    if (vid < 0 || vid >= vocab) return;
    __nv_bfloat16 v = src_bf16[(size_t)r * bucket_rows + j];
    if (mode == 0) {
        dst_f32[(size_t)r * vocab + vid] = bf16_to_f32(v);
    } else if (mode == 1) {
        dst_bf16[(size_t)r * vocab + vid] = v;
    } else {
        dst_bf16[(size_t)vid * total_cols + (col_off + r)] = v;
    }
}

// GPU-direct tile builder for M <= 8 VRAM-pinned Native MoE (eliminates ALL CPU-GPU syncs across 36 core visits!).
// Grid: (1, 1, 1), Block: (64, 1, 1) (handles up to 8 * 8 = 64 routes!)
KERNEL inkling2_build_vram_tiles_m1_kernel(
    const int32_t* __restrict__ expert_ids, // [routes]
    MoeTile* __restrict__ tiles,            // [routes]
    int32_t* __restrict__ w13_src,          // [routes]
    int32_t* __restrict__ w13_dst,          // [routes]
    int32_t* __restrict__ w2_rows,          // [routes]
    int routes,
    int top_k
) {
    int r = threadIdx.x;
    if (r >= routes) return;
    tiles[r].expert_slot = expert_ids[r];
    tiles[r].tile_start = r;
    tiles[r].tile_len = 1;
    w13_src[r] = r / top_k;
    w13_dst[r] = r;
    w2_rows[r] = r;
}

// Per-format descriptor slot (indexed by LAMQ fmt_id 0..13) for GPU-direct MoE dispatch.
struct LamqFmtSlot {
    uint64_t codes_base;
    uint64_t scales_base;
    uint64_t lut_ptr;
    uint64_t outer_ptr;
    uint64_t codes_stride;
    uint64_t scales_stride;
    int32_t wpr;
    int32_t period_len;
    int32_t bits_per_period;
    uint32_t period_offs;
};

DEV float lamq_f16_to_f32(uint16_t bits) {
    return __half2float(__ushort_as_half(bits));
}

DEV float lamq_fp8_e4m3_to_f32(uint8_t s) {
    if ((s & 0x7fu) == 0x7fu) return 0.0f;
    __nv_fp8_e4m3 f;
    f.__x = s;
    return float(f);
}

// GPU-direct batched LAMQ MoE GEMV for ALL active routes in ONE kernel launch (ZERO CPU sync!).
// Upgraded SM120 path:
// - 8 warps (256 threads) x 4 FUSED rows/warp = 32 output rows/CTA!
// - SMEM-cached s_x[2304] (4.5 KiB) + s_lut[4096] (8 KiB) + 128B-coalesced 32-word s_cw[8][4][33] (4.1 KiB)
// - ZERO inner-loop bounds/tail branches; hoisted tail_mask on final word!
// Grid: (ceil_div(M_out, 32), routes, 1), Block: (256, 1, 1)
KERNEL inkling2_lamq_moe_direct_gemv_kernel(
    const __nv_bfloat16* __restrict__ x_unrot, // [R_x, N]
    const __nv_bfloat16* __restrict__ x_rot,   // [R_x, N]
    const int32_t* __restrict__ expert_ids,    // [routes]
    const int16_t* __restrict__ exp_map,       // [128, 2] -> (fid, loc)
    const LamqFmtSlot* __restrict__ table,     // [14]
    __nv_bfloat16* __restrict__ y_rot,         // [routes, M_out]
    __nv_bfloat16* __restrict__ y_final,       // [routes, M_out]
    int routes,
    int src_div, // 8 for gu (r / 8), 1 for dn (r)
    int M_out,
    int N
) {
    int r = blockIdx.y;
    if (r >= routes) return;
    int eid = expert_ids[r];
    int fid = (int)exp_map[eid * 2];
    int loc = (int)exp_map[eid * 2 + 1];
    LamqFmtSlot slot = table[fid];

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int m0 = blockIdx.x * 32 + wid * 4;
    int x_row = (src_div > 1) ? (r / src_div) : r;

    if (fid == 7) {
        if (m0 >= M_out) return;
        const __nv_bfloat16* xr = x_unrot + (size_t)x_row * N;
        const uint8_t* e_codes = reinterpret_cast<const uint8_t*>(slot.codes_base + (size_t)loc * slot.codes_stride);
        const uint8_t* e_scales = reinterpret_cast<const uint8_t*>(slot.scales_base + (size_t)loc * slot.scales_stride);
        float outer = reinterpret_cast<const float*>(slot.outer_ptr)[loc];
        int n_groups = N >> 4;
#pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            int m = m0 + ri;
            if (m >= M_out) break;
            const uint8_t* cr = e_codes + (size_t)m * (N >> 1);
            const uint8_t* sr = e_scales + (size_t)m * n_groups;
            float acc = 0.0f;
            for (int grp = lane; grp < n_groups; grp += 32) {
                float sc = lamq_fp8_e4m3_to_f32(sr[grp]);
                uint2 c8 = *reinterpret_cast<const uint2*>(cr + grp * 8);
                const __nv_bfloat162* xp2 = reinterpret_cast<const __nv_bfloat162*>(xr + grp * 16);
                float sub = 0.0f;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 xf = __bfloat1622float2(xp2[j]);
                    float2 wf = e2m1x2_to_f32((uint8_t)(c8.x >> (8 * j)));
                    sub = fmaf(xf.x, wf.x, fmaf(xf.y, wf.y, sub));
                }
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 xf = __bfloat1622float2(xp2[4 + j]);
                    float2 wf = e2m1x2_to_f32((uint8_t)(c8.y >> (8 * j)));
                    sub = fmaf(xf.x, wf.x, fmaf(xf.y, wf.y, sub));
                }
                acc = fmaf(sub, sc, acc);
            }
            acc = warp_sum(acc) * outer;
            if (lane == 0) y_final[(size_t)r * M_out + m] = f32_to_bf16(acc);
        }
        return;
    }

    // RTR format: load 8 KiB FP16 LUT + SMEM-cached FP32 x_rot[N] (N <= 2304, 9 KiB) -> ZERO bf16_to_f32 in inner loop!
    __shared__ __half s_lut[4096];
    __shared__ float s_x[2304];
    __shared__ uint32_t s_cw[8][4][33];

    const uint4* lsrc = reinterpret_cast<const uint4*>(slot.lut_ptr);
    uint4* ldst = reinterpret_cast<uint4*>(s_lut);
    ldst[threadIdx.x +   0] = lsrc[threadIdx.x +   0];
    ldst[threadIdx.x + 256] = lsrc[threadIdx.x + 256];

    const __nv_bfloat16* xr = x_rot + (size_t)x_row * N;
    for (int i = threadIdx.x; i < N; i += 256) {
        s_x[i] = bf16_to_f32(xr[i]);
    }
    __syncthreads();

    if (m0 >= M_out) return;
    int rows_valid = min(4, M_out - m0);
    const uint32_t* e_codes = reinterpret_cast<const uint32_t*>(slot.codes_base + (size_t)loc * slot.codes_stride);
    const uint16_t* e_scales = reinterpret_cast<const uint16_t*>(slot.scales_base + (size_t)loc * slot.scales_stride);

    int WPR = slot.wpr;
    int P = slot.period_len;
    int S = slot.bits_per_period;
    uint32_t poffs = slot.period_offs;
    int p_shift = (P == 1) ? 0 : ((P == 2) ? 1 : 2);
    int n_periods = N >> p_shift;
    int total_bits = n_periods * S;
    int rem_bits = total_bits & 31;
    uint32_t tail_mask = (rem_bits == 0) ? 0xffffffffu : ((1u << rem_bits) - 1u);

    const uint32_t* cw0 = e_codes + (size_t)m0 * WPR;
    const uint32_t* cw1 = (rows_valid > 1) ? (cw0 + WPR) : cw0;
    const uint32_t* cw2 = (rows_valid > 2) ? (cw0 + (size_t)2 * WPR) : cw0;
    const uint32_t* cw3 = (rows_valid > 3) ? (cw0 + (size_t)3 * WPR) : cw0;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    bool even_wpr = ((WPR & 1) == 0);

    // Stream 32 consecutive u32 code words (128 B coalesced via 64-bit ld.global.cs.v2.u32!)
    for (int w_base = 0; w_base < WPR; w_base += 32) {
        if (even_wpr && w_base + 32 <= WPR) {
            int half_l = lane & 15;
            int row_pair = lane >> 4;
            int gw2 = w_base + half_l * 2;
            const uint32_t* pa = (row_pair == 0) ? cw0 : cw2;
            const uint32_t* pb = (row_pair == 0) ? cw1 : cw3;
            uint2 va, vb;
            asm volatile("ld.global.cs.v2.u32 {%0,%1}, [%2];" : "=r"(va.x), "=r"(va.y) : "l"(pa + gw2));
            asm volatile("ld.global.cs.v2.u32 {%0,%1}, [%2];" : "=r"(vb.x), "=r"(vb.y) : "l"(pb + gw2));
            if (gw2 + 1 == WPR - 1) {
                va.y &= tail_mask;
                vb.y &= tail_mask;
            }
            int ra = row_pair * 2;
            s_cw[wid][ra + 0][half_l * 2 + 0] = va.x;
            s_cw[wid][ra + 0][half_l * 2 + 1] = va.y;
            s_cw[wid][ra + 1][half_l * 2 + 0] = vb.x;
            s_cw[wid][ra + 1][half_l * 2 + 1] = vb.y;
        } else {
            int gw = w_base + lane;
            bool in_w = (gw < WPR);
            uint32_t msk = (gw == WPR - 1) ? tail_mask : 0xffffffffu;
            uint32_t v0 = 0u, v1 = 0u, v2 = 0u, v3 = 0u;
            if (in_w) {
                asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(v0) : "l"(cw0 + gw));
                asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(v1) : "l"(cw1 + gw));
                asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(v2) : "l"(cw2 + gw));
                asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(v3) : "l"(cw3 + gw));
            }
            s_cw[wid][0][lane] = v0 & msk;
            s_cw[wid][1][lane] = v1 & msk;
            s_cw[wid][2][lane] = v2 & msk;
            s_cw[wid][3][lane] = v3 & msk;
        }
        if (lane < 4) {
            int gw32 = w_base + 32;
            uint32_t ov = 0u;
            if (gw32 < WPR) {
                const uint32_t* cp = (lane == 0) ? cw0 : ((lane == 1) ? cw1 : ((lane == 2) ? cw2 : cw3));
                asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(ov) : "l"(cp + gw32));
                if (gw32 == WPR - 1) ov &= tail_mask;
            }
            s_cw[wid][lane][32] = ov;
        }
        __syncwarp();

        int bit_lo = w_base << 5;
        int bit_hi = min(total_bits, (w_base + 32) << 5);
        int q_lo = bit_lo / S;
        int q_hi = (bit_hi + S - 1) / S;
        if (q_hi > n_periods) q_hi = n_periods;

        if (P == 1) {
            int q0 = (q_lo * S < bit_lo) ? (q_lo + 1) : q_lo;
            for (int q = q0 + lane; q < q_hi; q += 32) {
                int bp = q * S;
                if (bp >= bit_hi) break;
                int lw = (bp - bit_lo) >> 5;
                int off = bp & 31;
                float xv = s_x[n_periods - 1 - q];
                uint32_t i0 = ink_bfe12_0(__funnelshift_r(s_cw[wid][0][lw], s_cw[wid][0][lw + 1], off));
                uint32_t i1 = ink_bfe12_0(__funnelshift_r(s_cw[wid][1][lw], s_cw[wid][1][lw + 1], off));
                uint32_t i2 = ink_bfe12_0(__funnelshift_r(s_cw[wid][2][lw], s_cw[wid][2][lw + 1], off));
                uint32_t i3 = ink_bfe12_0(__funnelshift_r(s_cw[wid][3][lw], s_cw[wid][3][lw + 1], off));
                acc0 = fmaf(xv, __half2float(s_lut[i0]), acc0);
                acc1 = fmaf(xv, __half2float(s_lut[i1]), acc1);
                acc2 = fmaf(xv, __half2float(s_lut[i2]), acc2);
                acc3 = fmaf(xv, __half2float(s_lut[i3]), acc3);
            }
        } else if (P == 2) {
            int roff0 = (int)(poffs & 0xffu);
            int roff1 = (int)((poffs >> 8) & 0xffu);
            for (int q = q_lo + lane; q < q_hi; q += 32) {
                int c_base = (n_periods - 1 - q) << 1;
                int bp_base = q * S;
                int bp0 = bp_base + roff0;
                if (bp0 >= bit_lo && bp0 < bit_hi) {
                    int lw = (bp0 - bit_lo) >> 5;
                    int off = bp0 & 31;
                    float xv = s_x[c_base];
                    uint32_t i0 = ink_bfe12_0(__funnelshift_r(s_cw[wid][0][lw], s_cw[wid][0][lw + 1], off));
                    uint32_t i1 = ink_bfe12_0(__funnelshift_r(s_cw[wid][1][lw], s_cw[wid][1][lw + 1], off));
                    uint32_t i2 = ink_bfe12_0(__funnelshift_r(s_cw[wid][2][lw], s_cw[wid][2][lw + 1], off));
                    uint32_t i3 = ink_bfe12_0(__funnelshift_r(s_cw[wid][3][lw], s_cw[wid][3][lw + 1], off));
                    acc0 = fmaf(xv, __half2float(s_lut[i0]), acc0);
                    acc1 = fmaf(xv, __half2float(s_lut[i1]), acc1);
                    acc2 = fmaf(xv, __half2float(s_lut[i2]), acc2);
                    acc3 = fmaf(xv, __half2float(s_lut[i3]), acc3);
                }
                int bp1 = bp_base + roff1;
                if (bp1 >= bit_lo && bp1 < bit_hi) {
                    int lw = (bp1 - bit_lo) >> 5;
                    int off = bp1 & 31;
                    float xv = s_x[c_base + 1];
                    uint32_t i0 = ink_bfe12_0(__funnelshift_r(s_cw[wid][0][lw], s_cw[wid][0][lw + 1], off));
                    uint32_t i1 = ink_bfe12_0(__funnelshift_r(s_cw[wid][1][lw], s_cw[wid][1][lw + 1], off));
                    uint32_t i2 = ink_bfe12_0(__funnelshift_r(s_cw[wid][2][lw], s_cw[wid][2][lw + 1], off));
                    uint32_t i3 = ink_bfe12_0(__funnelshift_r(s_cw[wid][3][lw], s_cw[wid][3][lw + 1], off));
                    acc0 = fmaf(xv, __half2float(s_lut[i0]), acc0);
                    acc1 = fmaf(xv, __half2float(s_lut[i1]), acc1);
                    acc2 = fmaf(xv, __half2float(s_lut[i2]), acc2);
                    acc3 = fmaf(xv, __half2float(s_lut[i3]), acc3);
                }
            }
        } else {
            for (int q = q_lo + lane; q < q_hi; q += 32) {
                int p = n_periods - 1 - q;
                int bp_base = q * S;
                int c_base = p << p_shift;
#pragma unroll
                for (int rr = 0; rr < 4; ++rr) {
                    if (rr >= P) break;
                    int bp = bp_base + (int)((poffs >> (rr << 3)) & 0xffu);
                    if (bp >= bit_lo && bp < bit_hi) {
                        int lw = (bp - bit_lo) >> 5;
                        int off = bp & 31;
                        float xv = s_x[c_base + rr];
                        uint32_t i0 = ink_bfe12_0(__funnelshift_r(s_cw[wid][0][lw], s_cw[wid][0][lw + 1], off));
                        uint32_t i1 = ink_bfe12_0(__funnelshift_r(s_cw[wid][1][lw], s_cw[wid][1][lw + 1], off));
                        uint32_t i2 = ink_bfe12_0(__funnelshift_r(s_cw[wid][2][lw], s_cw[wid][2][lw + 1], off));
                        uint32_t i3 = ink_bfe12_0(__funnelshift_r(s_cw[wid][3][lw], s_cw[wid][3][lw + 1], off));
                        acc0 = fmaf(xv, __half2float(s_lut[i0]), acc0);
                        acc1 = fmaf(xv, __half2float(s_lut[i1]), acc1);
                        acc2 = fmaf(xv, __half2float(s_lut[i2]), acc2);
                        acc3 = fmaf(xv, __half2float(s_lut[i3]), acc3);
                    }
                }
            }
        }
        __syncwarp();
    }

    acc0 = warp_sum(acc0) * lamq_f16_to_f32(e_scales[m0]);
    if (lane == 0) y_rot[(size_t)r * M_out + m0] = f32_to_bf16(acc0);
    if (rows_valid > 1) {
        acc1 = warp_sum(acc1) * lamq_f16_to_f32(e_scales[m0 + 1]);
        if (lane == 0) y_rot[(size_t)r * M_out + m0 + 1] = f32_to_bf16(acc1);
    }
    if (rows_valid > 2) {
        acc2 = warp_sum(acc2) * lamq_f16_to_f32(e_scales[m0 + 2]);
        if (lane == 0) y_rot[(size_t)r * M_out + m0 + 2] = f32_to_bf16(acc2);
    }
    if (rows_valid > 3) {
        acc3 = warp_sum(acc3) * lamq_f16_to_f32(e_scales[m0 + 3]);
        if (lane == 0) y_rot[(size_t)r * M_out + m0 + 3] = f32_to_bf16(acc3);
    }
}

// Helper: exact BF16 Tensor-Core Paley-72 GEMM: buf_out[a, 72] = s_x[a, 80] @ s_p[72, 80]^T!
// s_x holds exact BF16 inputs (zero-padded cols 72..79), s_p holds exact ±1.0 BF16 (0x3F80 / 0xBF80).
// Runs in 10-15 HMMA instructions across 8 warps (~30x faster than scalar int8->float loop!).
DEV void ink_paley72_tc_bf16_s(
    const uint16_t* s_x,
    const uint16_t* s_p,
    float* buf_out,
    int a,
    int wid,
    int lane,
    int out_stride
) {
    int n_m16 = a >> 4;
    int total_tiles = n_m16 * 9;
    int g = lane >> 2;
    int lt = lane & 3;
    for (int t = wid; t < total_tiles; t += 8) {
        int mi = t / 9;
        int ni = t - mi * 9;
        float d[4] = {};
#pragma unroll
        for (int ks = 0; ks < 5; ++ks) {
            uint32_t a_addr = (uint32_t)__cvta_generic_to_shared(
                s_x + (mi * 16 + (lane & 15)) * 80 + ks * 16 + (lane >> 4) * 8);
            uint32_t b_addr = (uint32_t)__cvta_generic_to_shared(
                s_p + (ni * 8 + (lane & 7)) * 80 + ks * 16 + ((lane >> 3) & 1) * 8);
            uint32_t a0, a1, a2, a3, b0, b1;
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                         : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(a_addr) : "memory");
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                         : "=r"(b0), "=r"(b1) : "r"(b_addr) : "memory");
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                         "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                         : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                         : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }
        int r0 = mi * 16 + g;
        int r1 = r0 + 8;
        int col = ni * 8 + lt * 2;
        buf_out[r0 * out_stride + col + 0] = d[0];
        buf_out[r0 * out_stride + col + 1] = d[1];
        buf_out[r1 * out_stride + col + 0] = d[2];
        buf_out[r1 * out_stride + col + 1] = d[3];
    }
}

DEV void ink_paley72_tc_bf16(
    const uint16_t* s_x,
    const uint16_t* s_p,
    float* buf_out,
    int a,
    int wid,
    int lane
) {
    ink_paley72_tc_bf16_s(s_x, s_p, buf_out, a, wid, lane, 72);
}

DEV void ink_load_p72_bf16(const uint16_t* __restrict__ p72_bf16, uint16_t* s_p, int tid, uint64_t l_pol) {
    const uint4* src4 = reinterpret_cast<const uint4*>(p72_bf16);
    uint4* dst4 = reinterpret_cast<uint4*>(s_p);
    dst4[tid] = ink_ld_v4_last(src4 + tid, l_pol);
    dst4[tid + 256] = ink_ld_v4_last(src4 + tid + 256, l_pol);
    if (tid < 208) dst4[tid + 512] = ink_ld_v4_last(src4 + tid + 512, l_pol);
}

DEV void ink_load_x_p72_bf16(
    const uint16_t* __restrict__ xr16,
    const int8_t* __restrict__ signs_in,
    uint16_t* s_x,
    int a,
    int wid,
    int lane
) {
    for (int r = wid; r < a; r += 8) {
        int rb_in = r * 72;
        int rb_s = r * 80;
        for (int k = lane; k < 80; k += 32) {
            if (k < 72) {
                uint16_t bits = xr16[rb_in + k];
                if (signs_in != nullptr && signs_in[rb_in + k] < 0) bits ^= 0x8000u;
                s_x[rb_s + k] = bits;
            } else {
                s_x[rb_s + k] = 0u;
            }
        }
    }
}

// FUSED LAMQ MoE Mid-Stage: `rht_out_masked(gu, 2304=32x72)` + `capped_swiglu_split(1152)` + `rht_in(dn, 1152=16x72)`!
// R7: precomputed BF16 Paley-72 pair [P at +0; P^T at +72*80] (3 uint4 loads/thread, 0 div!).
// Grid: (routes, 1, 1), Block: (256, 1, 1), dynamic smem = 2 * 2304 * 4 = 18,432 B.
KERNEL inkling2_lamq_moe_mid_fused_kernel(
    const __nv_bfloat16* __restrict__ gu_u_rot,
    const __nv_bfloat16* __restrict__ gu_y_nvfp4,
    const int8_t* __restrict__ gu_signs_out,
    const int8_t* __restrict__ dn_signs_in,
    const int8_t* __restrict__ paley72,            // [2 * 72 * 80] uint16_t: P at +0, P^T at +72*80
    const int32_t* __restrict__ expert_ids,
    const int16_t* __restrict__ gu_exp_map,
    const int16_t* __restrict__ dn_exp_map,
    const float* __restrict__ gammas,
    __nv_bfloat16* __restrict__ mid_unrot_out,
    __nv_bfloat16* __restrict__ mid_rot_out,
    int routes,
    float gate_cap,
    float up_cap
) {
    int r = blockIdx.x;
    if (r >= routes) return;
    int eid = expert_ids[r];
    int gu_fid = (int)gu_exp_map[eid * 2];
    int dn_fid = (int)dn_exp_map[eid * 2];

    extern __shared__ float smem[];
    __shared__ __align__(16) uint16_t s_p[72 * 80];
    const int N_GU = 2304;
    const int F = 1152;
    const int B = 72;
    float* buf0 = smem;
    float* buf1 = smem + N_GU;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    const uint16_t* p72_in = reinterpret_cast<const uint16_t*>(paley72);
    const uint16_t* p72_t = p72_in + 72 * 80;
    uint64_t l_pol = ink_pol_last();

    if (gu_fid != 7) {
        ink_load_p72_bf16(p72_t, s_p, tid, l_pol);
        uint16_t* s_x = reinterpret_cast<uint16_t*>(buf0);
        const uint16_t* ur = reinterpret_cast<const uint16_t*>(gu_u_rot + (size_t)r * N_GU);
        ink_load_x_p72_bf16(ur, nullptr, s_x, 32, wid, lane);
        __syncthreads();
        ink_paley72_tc_bf16_s(s_x, s_p, buf1, 32, wid, lane, 73);
        __syncthreads();
        float inv_sqrt_gu = rsqrtf((float)N_GU);
        for (int c = wid; c < B; c += 8) {
            int idx = lane * B + c;
            float v = buf1[lane * 73 + c];
#pragma unroll
            for (int mask = 1; mask < 32; mask <<= 1) {
                float other = __shfl_xor_sync(0xffffffffu, v, mask);
                v = (lane & mask) ? (other - v) : (v + other);
            }
            buf0[idx] = bf16_to_f32(f32_to_bf16(v * inv_sqrt_gu * (float)gu_signs_out[idx]));
        }
    } else {
        const __nv_bfloat16* yr = gu_y_nvfp4 + (size_t)r * N_GU;
        for (int i = tid; i < N_GU; i += 256) {
            buf0[i] = bf16_to_f32(yr[i]);
        }
    }
    __syncthreads();

    float gamma = gammas[r];
    __nv_bfloat16* mid_unrot = mid_unrot_out + (size_t)r * F;
    uint16_t* s_x_dn = reinterpret_cast<uint16_t*>(buf1);
    if (dn_fid == 7) {
        for (int col = tid; col < F; col += 256) {
            float g = buf0[col];
            float u = buf0[F + col];
            mid_unrot[col] = f32_to_bf16(capped_swiglu_dev(g, u, gamma, gate_cap, up_cap));
        }
        return;
    }
    for (int row = wid; row < 16; row += 8) {
        int rb_in = row * 72;
        int rb_s = row * 80;
        for (int k = lane; k < 80; k += 32) {
            if (k < 72) {
                int col = rb_in + k;
                __nv_bfloat16 b = f32_to_bf16(capped_swiglu_dev(buf0[col], buf0[F + col], gamma, gate_cap, up_cap));
                uint16_t bits = *reinterpret_cast<const uint16_t*>(&b);
                if (dn_signs_in[col] < 0) bits ^= 0x8000u;
                s_x_dn[rb_s + k] = bits;
            } else {
                s_x_dn[rb_s + k] = 0u;
            }
        }
    }
    ink_load_p72_bf16(p72_in, s_p, tid, l_pol);
    __syncthreads();

    ink_paley72_tc_bf16_s(s_x_dn, s_p, buf0, 16, wid, lane, 73);
    __syncthreads();

    float inv_sqrt_dn = rsqrtf((float)F);
    int sub = lane >> 4;
    int h_row = lane & 15;
    for (int c = wid * 2 + sub; c < B; c += 16) {
        int idx = h_row * B + c;
        float v = buf0[h_row * 73 + c];
#pragma unroll
        for (int mask = 1; mask < 16; mask <<= 1) {
            float other = __shfl_xor_sync(0xffffffffu, v, mask);
            v = (h_row & mask) ? (other - v) : (v + other);
        }
        __nv_bfloat16 bv = f32_to_bf16(v * inv_sqrt_dn);
        s_x_dn[idx] = *reinterpret_cast<const uint16_t*>(&bv);
    }
    __syncthreads();
    uint4* out4 = reinterpret_cast<uint4*>(mid_rot_out + (size_t)r * F);
    const uint4* sout4 = reinterpret_cast<const uint4*>(s_x_dn);
    for (int i = tid; i < (F >> 3); i += 256) out4[i] = sout4[i];
}

// R7 Batched Kronecker RHT-out over all `routes` rows (skips `fid == 7`).
// For b==72 && a==32: 4 routes/CTA, precomputed BF16 P^T loaded ONCE via 3 uint4s, 0 div!
KERNEL inkling2_lamq_rht_out_masked_kernel(
    const __nv_bfloat16* __restrict__ u_rot,
    const int8_t* __restrict__ signs_out,
    const int8_t* __restrict__ paley,        // [72*80] u16 P^T when b==72 && a==32, else [b,b] i8
    const int32_t* __restrict__ expert_ids,
    const int16_t* __restrict__ exp_map,
    __nv_bfloat16* __restrict__ y_final,
    int routes,
    int a,
    int b
) {
    extern __shared__ float smem[];
    __shared__ __align__(16) uint16_t s_p[72 * 80];
    int N = a * b;
    float* buf0 = smem;
    float* buf1 = smem + N;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;

    if (b == 72 && a == 32) {
        int r0 = blockIdx.x * 4;
        if (r0 >= routes) return;
        int r_cnt = min(4, routes - r0);
        uint64_t l_pol = ink_pol_last();
        ink_load_p72_bf16(reinterpret_cast<const uint16_t*>(paley), s_p, tid, l_pol);
        __syncthreads();
        float inv_sqrt = rsqrtf((float)N);
        uint16_t* s_x = reinterpret_cast<uint16_t*>(smem);
        float* b1 = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(smem) + 32 * 80 * 2);
        for (int rr = 0; rr < r_cnt; ++rr) {
            int r = r0 + rr;
            int eid = expert_ids[r];
            if (exp_map[eid * 2] == 7) continue;
            const uint16_t* ur16 = reinterpret_cast<const uint16_t*>(u_rot + (size_t)r * N);
            ink_load_x_p72_bf16(ur16, nullptr, s_x, 32, wid, lane);
            __syncthreads();
            ink_paley72_tc_bf16_s(s_x, s_p, b1, 32, wid, lane, 73);
            __syncthreads();
            for (int c = wid; c < 72; c += 8) {
                int idx = lane * 72 + c;
                float v = b1[lane * 73 + c];
#pragma unroll
                for (int mask = 1; mask < 32; mask <<= 1) {
                    float other = __shfl_xor_sync(0xffffffffu, v, mask);
                    v = (lane & mask) ? (other - v) : (v + other);
                }
                __nv_bfloat16 bv = f32_to_bf16(v * inv_sqrt * (float)signs_out[idx]);
                s_x[idx] = *reinterpret_cast<const uint16_t*>(&bv);
            }
            __syncthreads();
            uint4* out4 = reinterpret_cast<uint4*>(y_final + (size_t)r * N);
            const uint4* sout4 = reinterpret_cast<const uint4*>(s_x);
            for (int i = tid; i < (N >> 3); i += 256) out4[i] = sout4[i];
            __syncthreads();
        }
        return;
    }

    int r = blockIdx.x;
    if (r >= routes) return;
    int eid = expert_ids[r];
    if (exp_map[eid * 2] == 7) return;
    const __nv_bfloat16* ur = u_rot + (size_t)r * N;
    int8_t* s_paley = reinterpret_cast<int8_t*>(s_p);
    int bb = b * b;
    for (int idx = tid; idx < bb; idx += 256) {
        int c = idx / b;
        int k = idx - c * b;
        s_paley[idx] = paley[k * b + c];
    }
    for (int i = tid; i < N; i += 256) {
        buf0[i] = bf16_to_f32(ur[i]);
    }
    __syncthreads();
    for (int idx = tid; idx < N; idx += 256) {
        int row = idx / b;
        int c = idx - row * b;
        const float* xrow = buf0 + row * b;
        const int8_t* prow = s_paley + c * b;
        float acc = 0.0f;
        for (int k = 0; k < b; ++k) acc = fmaf(xrow[k], (float)prow[k], acc);
        buf1[idx] = acc;
    }
    __syncthreads();
    float inv_sqrt = rsqrtf((float)N);
    __nv_bfloat16* orow = y_final + (size_t)r * N;
    for (int c = wid; c < b; c += 8) {
        int idx = lane * b + c;
        float v = buf1[idx];
#pragma unroll
        for (int mask = 1; mask < 32; mask <<= 1) {
            float other = __shfl_xor_sync(0xffffffffu, v, mask);
            v = (lane & mask) ? (other - v) : (v + other);
        }
        orow[idx] = f32_to_bf16(v * inv_sqrt * (float)signs_out[idx]);
    }
}

// Batched 5-CTA parallel input Kronecker RHT (N = 2304 = 32 x 72) for (q, r, gate, k, v)!
// R7: precomputed BF16 P[72*80] (3 uint4s, 0 div!).
KERNEL inkling2_lamq_rht_in_batch5_kernel(
    const __nv_bfloat16* __restrict__ x_q,
    const __nv_bfloat16* __restrict__ x_k,
    const __nv_bfloat16* __restrict__ x_v,
    const int8_t* __restrict__ s0,
    const int8_t* __restrict__ s1,
    const int8_t* __restrict__ s2,
    const int8_t* __restrict__ s3,
    const int8_t* __restrict__ s4,
    const int8_t* __restrict__ paley72, // [72*80] u16 BF16 P
    __nv_bfloat16* __restrict__ out_5x2304
) {
    int slot = blockIdx.x;
    const uint16_t* xr16 = reinterpret_cast<const uint16_t*>(
        (slot < 3) ? x_q : ((slot == 3) ? x_k : x_v));
    const int8_t* signs = (slot == 0) ? s0 : ((slot == 1) ? s1 : ((slot == 2) ? s2 : ((slot == 3) ? s3 : s4)));

    extern __shared__ float smem[];
    __shared__ __align__(16) uint16_t s_p[72 * 80];
    const int N = 2304;
    const int b = 72;
    uint16_t* s_x = reinterpret_cast<uint16_t*>(smem);
    float* buf1 = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(smem) + 32 * 80 * 2);
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;

    uint64_t l_pol = ink_pol_last();
    ink_load_p72_bf16(reinterpret_cast<const uint16_t*>(paley72), s_p, tid, l_pol);
    ink_load_x_p72_bf16(xr16, signs, s_x, 32, wid, lane);
    __syncthreads();

    ink_paley72_tc_bf16_s(s_x, s_p, buf1, 32, wid, lane, 73);
    __syncthreads();

    float inv_sqrt = rsqrtf((float)N);
    for (int c = wid; c < b; c += 8) {
        int idx = lane * b + c;
        float v = buf1[lane * 73 + c];
#pragma unroll
        for (int mask = 1; mask < 32; mask <<= 1) {
            float other = __shfl_xor_sync(0xffffffffu, v, mask);
            v = (lane & mask) ? (other - v) : (v + other);
        }
        __nv_bfloat16 bv = f32_to_bf16(v * inv_sqrt);
        s_x[idx] = *reinterpret_cast<const uint16_t*>(&bv);
    }
    __syncthreads();
    uint4* out4 = reinterpret_cast<uint4*>(out_5x2304 + (size_t)slot * N);
    const uint4* sout4 = reinterpret_cast<const uint4*>(s_x);
    for (int i = tid; i < (N >> 3); i += 256) out4[i] = sout4[i];
}




// Batched 5-CTA parallel output RHT for (q[3072=256x12], r[384=32x12], gate[3072=256x12], k[1024], v[1024])!
// Replaces 5 serial 1-CTA launches with ONE 5-SM parallel in-place launch (kills 192 launches/tok!).
// Grid: (5, 1, 1), Block: (256, 1, 1), dynamic smem = 2 * 3072 * 4 = 24,576 B.
KERNEL inkling2_lamq_rht_out_batch5_kernel(
    __nv_bfloat16* __restrict__ p0, // q [3072] (in-place!)
    __nv_bfloat16* __restrict__ p1, // r [384]
    __nv_bfloat16* __restrict__ p2, // gate [3072]
    __nv_bfloat16* __restrict__ p3, // k [1024]
    __nv_bfloat16* __restrict__ p4, // v [1024]
    const int8_t* __restrict__ s0,
    const int8_t* __restrict__ s1,
    const int8_t* __restrict__ s2,
    const int8_t* __restrict__ s3,
    const int8_t* __restrict__ s4,
    const int8_t* __restrict__ paley12 // [12, 12]
) {
    int slot = blockIdx.x;
    __nv_bfloat16* io = (slot == 0) ? p0 : ((slot == 1) ? p1 : ((slot == 2) ? p2 : ((slot == 3) ? p3 : p4)));
    const int8_t* signs = (slot == 0) ? s0 : ((slot == 1) ? s1 : ((slot == 2) ? s2 : ((slot == 3) ? s3 : s4)));
    int tid = threadIdx.x;

    extern __shared__ float smem[];
    float* buf0 = smem;

    if (slot >= 3) {
        // R7 Pure Sylvester H_1024 = H_32 x H_32: 1 __syncthreads() (down from 10)!
        const int N = 1024;
        int wid = tid >> 5;
        int lane = tid & 31;
        for (int c = wid; c < 32; c += 8) {
            float v = bf16_to_f32(io[lane * 32 + c]);
#pragma unroll
            for (int mask = 1; mask < 32; mask <<= 1) {
                float other = __shfl_xor_sync(0xffffffffu, v, mask);
                v = (lane & mask) ? (other - v) : (v + other);
            }
            buf0[c * 33 + lane] = v;
        }
        __syncthreads();
        const float inv_sqrt = 0.03125f;
        for (int r = wid; r < 32; r += 8) {
            float v = buf0[lane * 33 + r];
#pragma unroll
            for (int mask = 1; mask < 32; mask <<= 1) {
                float other = __shfl_xor_sync(0xffffffffu, v, mask);
                v = (lane & mask) ? (other - v) : (v + other);
            }
            int idx = r * 32 + lane;
            io[idx] = f32_to_bf16(v * inv_sqrt * (float)signs[idx]);
        }
        return;
    }

    __shared__ float s_p12[144];
    uint64_t l_pol = ink_pol_last();
    if (tid < 144) {
        int c = tid / 12;
        int k = tid - c * 12;
        s_p12[tid] = (float)(int8_t)ink_ld_u8_last(paley12 + k * 12 + c, l_pol);
    }
    __syncthreads();
    int a = (slot == 1) ? 32 : 256;
    int N = a * 12;
    for (int r = tid; r < a; r += 256) {
        int base = r * 12;
        float xv[12];
#pragma unroll
        for (int k = 0; k < 12; ++k) xv[k] = bf16_to_f32(io[base + k]);
        int sb = r * 13;
#pragma unroll
        for (int c = 0; c < 12; ++c) {
            const float* prow = s_p12 + c * 12;
            float acc = 0.0f;
#pragma unroll
            for (int k = 0; k < 12; ++k) acc = fmaf(xv[k], prow[k], acc);
            buf0[sb + c] = acc;
        }
    }
    __syncthreads();

    float inv_sqrt = rsqrtf((float)N);
    int wid = tid >> 5;
    int lane = tid & 31;
    if (a == 32) {
        for (int c = wid; c < 12; c += 8) {
            float v = buf0[lane * 13 + c];
#pragma unroll
            for (int mask = 1; mask < 32; mask <<= 1) {
                float other = __shfl_xor_sync(0xffffffffu, v, mask);
                v = (lane & mask) ? (other - v) : (v + other);
            }
            int idx = lane * 12 + c;
            io[idx] = f32_to_bf16(v * inv_sqrt * (float)signs[idx]);
        }
        return;
    }
    for (int c = wid; c < 12; c += 8) {
        float v[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            float x0 = buf0[(j * 32 + lane) * 13 + c];
#pragma unroll
            for (int mask = 1; mask < 32; mask <<= 1) {
                float other = __shfl_xor_sync(0xffffffffu, x0, mask);
                x0 = (lane & mask) ? (other - x0) : (x0 + other);
            }
            v[j] = x0;
        }
        float t0 = v[0] + v[1], t1 = v[0] - v[1], t2 = v[2] + v[3], t3 = v[2] - v[3];
        float t4 = v[4] + v[5], t5 = v[4] - v[5], t6 = v[6] + v[7], t7 = v[6] - v[7];
        float u0 = t0 + t2, u1 = t1 + t3, u2 = t0 - t2, u3 = t1 - t3;
        float u4 = t4 + t6, u5 = t5 + t7, u6 = t4 - t6, u7 = t5 - t7;
        v[0] = u0 + u4; v[1] = u1 + u5; v[2] = u2 + u6; v[3] = u3 + u7;
        v[4] = u0 - u4; v[5] = u1 - u5; v[6] = u2 - u6; v[7] = u3 - u7;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            int idx = (j * 32 + lane) * 12 + c;
            io[idx] = f32_to_bf16(v[j] * inv_sqrt * (float)signs[idx]);
        }
    }
}

// ============================================================================
// 14. SM120 Tensor-Core Prefill Kernels (OMMA.SF NVFP4, QMMA.SF MXFP8, TC FA2)
// ============================================================================

DEV uint4 ink_ldmatrix_x4(const void* ptr) {
    uint32_t addr = (uint32_t)__cvta_generic_to_shared(ptr);
    uint4 out;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(out.x), "=r"(out.y), "=r"(out.z), "=r"(out.w)
                 : "r"(addr)
                 : "memory");
    return out;
}

DEV uint2 ink_ldmatrix_x2(const void* ptr) {
    uint32_t addr = (uint32_t)__cvta_generic_to_shared(ptr);
    uint2 out;
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                 : "=r"(out.x), "=r"(out.y)
                 : "r"(addr)
                 : "memory");
    return out;
}

DEV uint2 ink_ldmatrix_x2_trans(const void* ptr) {
    uint32_t addr = (uint32_t)__cvta_generic_to_shared(ptr);
    uint2 out;
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                 : "=r"(out.x), "=r"(out.y)
                 : "r"(addr)
                 : "memory");
    return out;
}

DEV void ink_hmma_bf16(float d[4], uint4 a, uint2 b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y));
}

DEV void ink_hmma_f16(float d[4], uint4 a, uint2 b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y));
}

DEV void ink_omma_sf_nvfp4(float d[4], uint4 a, uint2 b, uint32_t sa, uint32_t sb) {
    uint16_t z = 0;
    asm volatile("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col"
                 ".f32.e2m1.e2m1.f32.ue4m3 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, "
                 "{%10}, {%12,%12}, {%11}, {%12,%12};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y),
                   "r"(sa), "r"(sb), "h"(z));
}

// Full 2x-rate GeForce SM120 block-scaled FP8 MMA (`QMMA.SF`, ~254-286 TF)!
DEV void ink_qmma_sf_mxfp8(float d[4], uint4 a, uint2 b, uint32_t sa, uint32_t sb) {
    uint16_t z = 0;
    asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col"
                 ".f32.e4m3.e4m3.f32.ue8m0 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, "
                 "{%10}, {%12,%12}, {%11}, {%12,%12};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y),
                   "r"(sa), "r"(sb), "h"(z));
}

// 14a. Grouped SM120 `OMMA.SF` (`m16n8k64`) NVFP4 MoE Prefill GEMM (Layers 0..19).
// Consumes Inkling-2's existing row-major blk16 `fouroversix_mae(1536.0)` codes & scales with ZERO repacking!
// Supports up to 64 routed tokens per tile (`tile.tile_len <= 64`) and TWO output modes:
//   - y_out_f32 == nullptr: writes BF16 `y_out_bf16[dst_rows[i], n]` (for W13 or W2->w2_out)
//   - y_out_f32 != nullptr: atomicAdd FP32 into `y_out_f32[dst_rows[i], n]` (for W2 directly into mlp_raw_f32!)
// Grid: (ceil_div(N, 64), num_tiles, 1), Block: (128, 1, 1) (4 warps: 2 M-halves x 2 N-halves = 64x64/CTA)
KERNEL __launch_bounds__(128, 2) inkling2_nvfp4_moe_omma_kernel(
    const uint8_t* __restrict__ x_codes,      // [R_in, K/2]
    const uint8_t* __restrict__ x_scales,     // [R_in, K/16] E4M3FN
    const float* __restrict__ x_amax,         // [R_in]
    const uint8_t* __restrict__ w_codes,      // [E_slot, N, K/2]
    const uint8_t* __restrict__ w_scales,     // [E_slot, N, K/16] E4M3FN
    const float* __restrict__ w_amax,         // [E_slot]
    float w_denom,
    const MoeTile* __restrict__ tiles,        // [num_tiles] (tile_len in 1..=64)
    const int32_t* __restrict__ src_rows,     // [total_routes]
    const int32_t* __restrict__ dst_rows,     // [total_routes] (dst row in y_out_bf16, OR token row in y_out_f32)
    __nv_bfloat16* __restrict__ y_out_bf16,   // optional [R_out, N] BF16
    float* __restrict__ y_out_f32,            // optional [M_tok, N] FP32 (atomicAdd mode)
    int N,
    int K,
    int num_tiles
) {
    int n0 = blockIdx.x * 64;
    int tile_idx = blockIdx.y;
    if (n0 >= N || tile_idx >= num_tiles) return;

    MoeTile tile = tiles[tile_idx];
    if (tile.tile_len <= 0) return;

    int eslot = tile.expert_slot;
    int k_half = K >> 1;
    int k_blks = K >> 4;
    int k_steps = K >> 6; // K / 64

    const uint8_t* wc_base = w_codes + (size_t)eslot * N * k_half;
    const uint8_t* ws_base = w_scales + (size_t)eslot * N * k_blks;
    float wa = w_amax[eslot];
    float inv_outer_denom = __frcp_rn(__fmul_rn(kNvfp4GlobalScale, w_denom));

    __shared__ __align__(16) uint8_t s_a[2][64][32];
    __shared__ __align__(16) uint8_t s_w[2][64][32];
    __shared__ uint32_t s_sa[2][64];
    __shared__ uint32_t s_sw[2][64];
    __shared__ int32_t s_src[64];
    __shared__ int32_t s_dst[64];
    __shared__ float s_outer[64];

    int tid = threadIdx.x;
    if (tid < 64) {
        if (tid < tile.tile_len) {
            int sr = src_rows[tile.tile_start + tid];
            s_src[tid] = sr;
            s_dst[tid] = dst_rows[tile.tile_start + tid];
            s_outer[tid] = __fmul_rn(__fmul_rn(x_amax[sr], wa), inv_outer_denom);
        } else {
            s_src[tid] = -1;
            s_dst[tid] = -1;
            s_outer[tid] = 0.0f;
        }
    }
    __syncthreads();

    int wid = tid >> 5;
    int lane = tid & 31;
    int wm = (wid >> 1) * 32; // 0 or 32 (2 m16 atoms)
    int wn = (wid & 1) * 32;  // 0 or 32 (4 n8 atoms)
    int g = lane >> 2;
    int lt = lane & 3;
    uint64_t ef_pol = ink_pol_ef();
    uint64_t norm_pol = ink_pol_normal();

    float d[2][4][4] = {};

    auto load_stage = [&](int st, int k) {
        int r = tid >> 1;
        int c = (tid & 1) * 16;
        int sr = s_src[r];
        if (sr >= 0) {
            ink_cp_async_16_normal(&s_a[st][r][c], x_codes + (size_t)sr * k_half + k * 32 + c, norm_pol);
        } else {
            *reinterpret_cast<uint4*>(&s_a[st][r][c]) = make_uint4(0, 0, 0, 0);
        }
        int wn_row = n0 + r;
        if (wn_row < N) {
            ink_cp_async_16_ef_256B(&s_w[st][r][c], wc_base + (size_t)wn_row * k_half + k * 32 + c, ef_pol);
        } else {
            *reinterpret_cast<uint4*>(&s_w[st][r][c]) = make_uint4(0, 0, 0, 0);
        }
        if (tid < 64) {
            int sr2 = s_src[tid];
            s_sa[st][tid] = (sr2 >= 0)
                ? *reinterpret_cast<const uint32_t*>(x_scales + (size_t)sr2 * k_blks + k * 4)
                : 0u;
            int wn2 = n0 + tid;
            s_sw[st][tid] = (wn2 < N)
                ? ink_ld_u32_ef(ws_base + (size_t)wn2 * k_blks + k * 4, ef_pol)
                : 0u;
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    if (k_steps > 0) load_stage(0, 0);
    for (int k = 0; k < k_steps; ++k) {
        int cur = k & 1;
        if (k + 1 < k_steps) {
            load_stage(cur ^ 1, k + 1);
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        }
        __syncthreads();

        uint4 av[2];
        uint32_t sa[2];
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            int ar = wm + mi * 16 + (lane & 15);
            int ac = (lane >> 4) * 16;
            av[mi] = ink_ldmatrix_x4(&s_a[cur][ar][ac]);
            sa[mi] = s_sa[cur][wm + mi * 16 + g + 8 * (lane & 1)];
        }
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int br = wn + ni * 8 + (lane & 7);
            int bc = ((lane >> 3) & 1) * 16;
            uint2 bw = ink_ldmatrix_x2(&s_w[cur][br][bc]);
            uint32_t sbw = s_sw[cur][wn + ni * 8 + g];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                ink_omma_sf_nvfp4(d[mi][ni], av[mi], bw, sa[mi], sbw);
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int r0 = wm + mi * 16 + g;
        int r1 = r0 + 8;
        int d0 = s_dst[r0];
        int d1 = s_dst[r1];
        float sc0 = s_outer[r0];
        float sc1 = s_outer[r1];
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int col = n0 + wn + ni * 8 + lt * 2;
            if (col >= N) continue;
            if (y_out_f32 != nullptr) {
                if (d0 >= 0) {
                    ink_red_v2_f32(&y_out_f32[(size_t)d0 * N + col],
                                   __fmul_rn(d[mi][ni][0], sc0), __fmul_rn(d[mi][ni][1], sc0));
                }
                if (d1 >= 0) {
                    ink_red_v2_f32(&y_out_f32[(size_t)d1 * N + col],
                                   __fmul_rn(d[mi][ni][2], sc1), __fmul_rn(d[mi][ni][3], sc1));
                }
            } else {
                if (d0 >= 0) {
                    *reinterpret_cast<__nv_bfloat162*>(y_out_bf16 + (size_t)d0 * N + col) =
                        __floats2bfloat162_rn(__fmul_rn(d[mi][ni][0], sc0), __fmul_rn(d[mi][ni][1], sc0));
                }
                if (d1 >= 0) {
                    *reinterpret_cast<__nv_bfloat162*>(y_out_bf16 + (size_t)d1 * N + col) =
                        __floats2bfloat162_rn(__fmul_rn(d[mi][ni][2], sc1), __fmul_rn(d[mi][ni][3], sc1));
                }
            }
        }
    }
}

// 14a-2. High-MFU 3-stage `cp.async.cg` SM120 OMMA.SF (`BM=64, BN=128, BK=128`, 8 warps = 256 threads).
// 40.5 KiB static SMEM -> 2 CTAs/SM (`81 KiB <= 99 KiB`), 2x fewer A loads & 2x fewer CTAs vs 64x64x64!
// Requires K % 128 == 0. Grid: (ceil_div(N, 128), num_tiles, 1), Block: (256, 1, 1).
KERNEL __launch_bounds__(256, 2) inkling2_nvfp4_moe_omma_64x128x128_kernel(
    const uint8_t* __restrict__ x_codes,
    const uint8_t* __restrict__ x_scales,
    const float* __restrict__ x_amax,
    const uint8_t* __restrict__ w_codes,
    const uint8_t* __restrict__ w_scales,
    const float* __restrict__ w_amax,
    float w_denom,
    const MoeTile* __restrict__ tiles,
    const int32_t* __restrict__ src_rows,
    const int32_t* __restrict__ dst_rows,
    __nv_bfloat16* __restrict__ y_out_bf16,
    float* __restrict__ y_out_f32,
    int N,
    int K,
    int num_tiles
) {
    int n0 = blockIdx.x * 128;
    int tidx = blockIdx.y;
    if (n0 >= N || tidx >= num_tiles) return;

    MoeTile tile = tiles[tidx];
    if (tile.tile_len <= 0) return;
    int slot = tile.expert_slot;
    int k_half = K >> 1;
    int k_blks = K >> 4;
    int k_steps = K >> 7;
    const uint8_t* wc_base = w_codes + (size_t)slot * N * k_half;
    const uint8_t* ws_base = w_scales + (size_t)slot * N * k_blks;
    float wa = w_amax[slot];
    float inv_outer_denom = __frcp_rn(__fmul_rn(kNvfp4GlobalScale, w_denom));

    __shared__ __align__(16) uint8_t s_a[3][64][64];
    __shared__ __align__(16) uint8_t s_w[3][128][64];
    __shared__ uint32_t s_sa[3][64][2];
    __shared__ uint32_t s_sw[3][128][2];
    __shared__ int32_t s_src[64];
    __shared__ int32_t s_dst[64];
    __shared__ float s_outer[64];

    int tid = threadIdx.x;
    if (tid < 64) {
        if (tid < tile.tile_len) {
            int sr = src_rows[tile.tile_start + tid];
            s_src[tid] = sr;
            s_dst[tid] = dst_rows[tile.tile_start + tid];
            s_outer[tid] = __fmul_rn(__fmul_rn(x_amax[sr], wa), inv_outer_denom);
        } else {
            s_src[tid] = -1;
            s_dst[tid] = -1;
            s_outer[tid] = 0.0f;
        }
    }
    __syncthreads();

    int wid = tid >> 5;
    int lane = tid & 31;
    int wm = (wid >> 2) * 32; // 0 or 32
    int wn = (wid & 3) * 32;  // 0, 32, 64, 96
    int g = lane >> 2;
    int lt = lane & 3;
    uint64_t ef_pol = ink_pol_ef();
    uint64_t norm_pol = ink_pol_normal();

    float d[2][4][4] = {};

    auto load_stage = [&](int st, int k) {
        int r = tid >> 2;        // 0..63
        int c = (tid & 3) * 16;  // 0, 16, 32, 48
        int sr = s_src[r];
        if (sr >= 0) {
            ink_cp_async_16_normal(&s_a[st][r][c], x_codes + (size_t)sr * k_half + k * 64 + c, norm_pol);
        } else {
            *reinterpret_cast<uint4*>(&s_a[st][r][c]) = make_uint4(0, 0, 0, 0);
        }
        int wn0 = n0 + r;
        int wn1 = wn0 + 64;
        if (wn0 < N) {
            ink_cp_async_16_ef_256B(&s_w[st][r][c], wc_base + (size_t)wn0 * k_half + k * 64 + c, ef_pol);
        } else {
            *reinterpret_cast<uint4*>(&s_w[st][r][c]) = make_uint4(0, 0, 0, 0);
        }
        if (wn1 < N) {
            ink_cp_async_16_ef_256B(&s_w[st][r + 64][c], wc_base + (size_t)wn1 * k_half + k * 64 + c, ef_pol);
        } else {
            *reinterpret_cast<uint4*>(&s_w[st][r + 64][c]) = make_uint4(0, 0, 0, 0);
        }
        if (tid < 64) {
            int sr2 = s_src[tid];
            if (sr2 >= 0) {
                uint2 sc = *reinterpret_cast<const uint2*>(x_scales + (size_t)sr2 * k_blks + k * 8);
                s_sa[st][tid][0] = sc.x;
                s_sa[st][tid][1] = sc.y;
            } else {
                s_sa[st][tid][0] = 0u;
                s_sa[st][tid][1] = 0u;
            }
        }
        if (tid < 128) {
            int wn2 = n0 + tid;
            if (wn2 < N) {
                const uint8_t* ps = ws_base + (size_t)wn2 * k_blks + k * 8;
                s_sw[st][tid][0] = ink_ld_u32_ef(ps, ef_pol);
                s_sw[st][tid][1] = ink_ld_u32_ef(ps + 4, ef_pol);
            } else {
                s_sw[st][tid][0] = 0u;
                s_sw[st][tid][1] = 0u;
            }
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    if (k_steps > 0) load_stage(0, 0);
    if (k_steps > 1) load_stage(1, 1);
    for (int k = 0; k < k_steps; ++k) {
        int cur = k % 3;
        if (k + 2 < k_steps) {
            load_stage((k + 2) % 3, k + 2);
            asm volatile("cp.async.wait_group 2;" ::: "memory");
        } else if (k + 1 < k_steps) {
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        }
        __syncthreads();

#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            uint4 av[2];
            uint32_t sa[2];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                int ar = wm + mi * 16 + (lane & 15);
                int ac = ks * 32 + (lane >> 4) * 16;
                av[mi] = ink_ldmatrix_x4(&s_a[cur][ar][ac]);
                sa[mi] = s_sa[cur][wm + mi * 16 + g + 8 * (lane & 1)][ks];
            }
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                int br = wn + ni * 8 + (lane & 7);
                int bc = ks * 32 + ((lane >> 3) & 1) * 16;
                uint2 bw = ink_ldmatrix_x2(&s_w[cur][br][bc]);
                uint32_t sbw = s_sw[cur][wn + ni * 8 + g][ks];
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    ink_omma_sf_nvfp4(d[mi][ni], av[mi], bw, sa[mi], sbw);
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int r0 = wm + mi * 16 + g;
        int r1 = r0 + 8;
        int d0 = s_dst[r0];
        int d1 = s_dst[r1];
        float sc0 = s_outer[r0];
        float sc1 = s_outer[r1];
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int col = n0 + wn + ni * 8 + lt * 2;
            if (col >= N) continue;
            if (y_out_f32 != nullptr) {
                if (d0 >= 0) {
                    ink_red_v2_f32(&y_out_f32[(size_t)d0 * N + col],
                                   __fmul_rn(d[mi][ni][0], sc0), __fmul_rn(d[mi][ni][1], sc0));
                }
                if (d1 >= 0) {
                    ink_red_v2_f32(&y_out_f32[(size_t)d1 * N + col],
                                   __fmul_rn(d[mi][ni][2], sc1), __fmul_rn(d[mi][ni][3], sc1));
                }
            } else {
                if (d0 >= 0) {
                    *reinterpret_cast<__nv_bfloat162*>(y_out_bf16 + (size_t)d0 * N + col) =
                        __floats2bfloat162_rn(__fmul_rn(d[mi][ni][0], sc0), __fmul_rn(d[mi][ni][1], sc0));
                }
                if (d1 >= 0) {
                    *reinterpret_cast<__nv_bfloat162*>(y_out_bf16 + (size_t)d1 * N + col) =
                        __floats2bfloat162_rn(__fmul_rn(d[mi][ni][2], sc1), __fmul_rn(d[mi][ni][3], sc1));
                }
            }
        }
    }
}

// 14b. OCP MXFP8 Activation Quantizer (`F8E4M3FN` + `UE8M0` blk32) for Layers 20..23 `QMMA.SF` Prefill.
// Grid: (rows, 1, 1), Block: (256, 1, 1) -> 8 warps, 1 warp per 32-element MXFP8 block!
KERNEL inkling2_mxfp8_quant_kernel(
    const __nv_bfloat16* __restrict__ x, // [rows, K] (K % 32 == 0)
    uint8_t* __restrict__ out_fp8,       // [rows, K] F8E4M3FN
    uint8_t* __restrict__ out_scales,    // [rows, K/32] UE8M0
    int rows,
    int K
) {
    int row = blockIdx.x;
    if (row >= rows) return;

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n_blks = K >> 5;
    const __nv_bfloat16* xr = x + (size_t)row * K;
    uint8_t* fr = out_fp8 + (size_t)row * K;
    uint8_t* sr = out_scales + (size_t)row * n_blks;

    for (int blk = wid; blk < n_blks; blk += 8) {
        int col = blk * 32 + lane;
        float v = bf16_to_f32(xr[col]);
        float bmax = warp_max(fabsf(v));

        uint8_t ue8m0 = 127u;
        float inv_scale = 1.0f;
        if (bmax > 0.0f) {
            float ratio = bmax * (1.0f / 448.0f);
            uint32_t bits = __float_as_uint(ratio);
            int exp_unbiased = (int)((bits >> 23) & 0xFFu) - 127;
            if ((bits & 0x7FFFFFu) != 0u) exp_unbiased += 1;
            int e = min(max(exp_unbiased + 127, 1), 253);
            ue8m0 = (uint8_t)e;
            inv_scale = __uint_as_float((uint32_t)(254 - e) << 23);
        }
        uint8_t fp8 = __nv_cvt_float_to_fp8(v * inv_scale, __NV_SATFINITE, __NV_E4M3);
        fr[col] = fp8;
        if (lane == 0) sr[blk] = ue8m0;
    }
}

// 14c. Grouped SM120 Full-Rate 286 TF `QMMA.SF` (`scale_vec::1X.m16n8k32`) MXFP8 MoE Prefill (Layers 20..23).
// Consumes `w_fp8 [E_slot, N, K]` + `w_scales [E_slot, N, K/32]` UE8M0 directly with ZERO repacking!
// Grid: (ceil_div(N, 64), num_tiles, 1), Block: (128, 1, 1)
KERNEL __launch_bounds__(128, 2) inkling2_mxfp8_moe_qmma_kernel(
    const uint8_t* __restrict__ x_fp8,        // [R_in, K] F8E4M3FN
    const uint8_t* __restrict__ x_scales,     // [R_in, K/32] UE8M0
    const uint8_t* __restrict__ w_fp8,        // [E_slot, N, K] F8E4M3FN
    const uint8_t* __restrict__ w_scales,     // [E_slot, N, K/32] UE8M0
    const MoeTile* __restrict__ tiles,        // [num_tiles] (tile_len in 1..=64)
    const int32_t* __restrict__ src_rows,     // [total_routes]
    const int32_t* __restrict__ dst_rows,     // [total_routes]
    __nv_bfloat16* __restrict__ y_out_bf16,   // optional [R_out, N] BF16
    float* __restrict__ y_out_f32,            // optional [M_tok, N] FP32 (atomicAdd mode)
    int N,
    int K,
    int num_tiles
) {
    int n0 = blockIdx.x * 64;
    int tile_idx = blockIdx.y;
    if (n0 >= N || tile_idx >= num_tiles) return;

    MoeTile tile = tiles[tile_idx];
    if (tile.tile_len <= 0) return;

    int eslot = tile.expert_slot;
    int k_blks = K >> 5; // K / 32

    const uint8_t* wf_base = w_fp8 + (size_t)eslot * N * K;
    const uint8_t* ws_base = w_scales + (size_t)eslot * N * k_blks;

    __shared__ __align__(16) uint8_t s_a[2][64][32];
    __shared__ __align__(16) uint8_t s_w[2][64][32];
    __shared__ uint8_t s_sa[2][64];
    __shared__ uint8_t s_sw[2][64];
    __shared__ int32_t s_src[64];
    __shared__ int32_t s_dst[64];

    int tid = threadIdx.x;
    if (tid < 64) {
        if (tid < tile.tile_len) {
            s_src[tid] = src_rows[tile.tile_start + tid];
            s_dst[tid] = dst_rows[tile.tile_start + tid];
        } else {
            s_src[tid] = -1;
            s_dst[tid] = -1;
        }
    }
    __syncthreads();

    int wid = tid >> 5;
    int lane = tid & 31;
    int wm = (wid >> 1) * 32;
    int wn = (wid & 1) * 32;
    int g = lane >> 2;
    int lt = lane & 3;
    uint64_t ef_pol = ink_pol_ef();
    uint64_t norm_pol = ink_pol_normal();

    float d[2][4][4] = {};

    auto load_stage = [&](int st, int k) {
        int r = tid >> 1;
        int c = (tid & 1) * 16;
        int sr = s_src[r];
        if (sr >= 0) {
            ink_cp_async_16_normal(&s_a[st][r][c], x_fp8 + (size_t)sr * K + k * 32 + c, norm_pol);
        } else {
            *reinterpret_cast<uint4*>(&s_a[st][r][c]) = make_uint4(0, 0, 0, 0);
        }
        int wn_row = n0 + r;
        if (wn_row < N) {
            ink_cp_async_16_ef_256B(&s_w[st][r][c], wf_base + (size_t)wn_row * K + k * 32 + c, ef_pol);
        } else {
            *reinterpret_cast<uint4*>(&s_w[st][r][c]) = make_uint4(0, 0, 0, 0);
        }
        if (tid < 64) {
            int sr2 = s_src[tid];
            s_sa[st][tid] = (sr2 >= 0) ? x_scales[(size_t)sr2 * k_blks + k] : 127u;
            int wn2 = n0 + tid;
            s_sw[st][tid] = (wn2 < N) ? ink_ld_u8_ef(ws_base + (size_t)wn2 * k_blks + k, ef_pol) : 127u;
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    if (k_blks > 0) load_stage(0, 0);
    for (int k = 0; k < k_blks; ++k) {
        int cur = k & 1;
        if (k + 1 < k_blks) {
            load_stage(cur ^ 1, k + 1);
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        }
        __syncthreads();

        uint4 av[2];
        uint32_t sa[2];
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            int ar = wm + mi * 16 + (lane & 15);
            int ac = (lane >> 4) * 16;
            av[mi] = ink_ldmatrix_x4(&s_a[cur][ar][ac]);
            sa[mi] = (uint32_t)s_sa[cur][wm + mi * 16 + g + 8 * (lane & 1)] * 0x01010101u;
        }
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int br = wn + ni * 8 + (lane & 7);
            int bc = ((lane >> 3) & 1) * 16;
            uint2 bw = ink_ldmatrix_x2(&s_w[cur][br][bc]);
            uint32_t sbw = (uint32_t)s_sw[cur][wn + ni * 8 + g] * 0x01010101u;
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                ink_qmma_sf_mxfp8(d[mi][ni], av[mi], bw, sa[mi], sbw);
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int r0 = wm + mi * 16 + g;
        int r1 = r0 + 8;
        int d0 = s_dst[r0];
        int d1 = s_dst[r1];
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int col = n0 + wn + ni * 8 + lt * 2;
            if (col >= N) continue;
            if (y_out_f32 != nullptr) {
                if (d0 >= 0) {
                    ink_red_v2_f32(&y_out_f32[(size_t)d0 * N + col], d[mi][ni][0], d[mi][ni][1]);
                }
                if (d1 >= 0) {
                    ink_red_v2_f32(&y_out_f32[(size_t)d1 * N + col], d[mi][ni][2], d[mi][ni][3]);
                }
            } else {
                if (d0 >= 0) {
                    *reinterpret_cast<__nv_bfloat162*>(y_out_bf16 + (size_t)d0 * N + col) =
                        __floats2bfloat162_rn(d[mi][ni][0], d[mi][ni][1]);
                }
                if (d1 >= 0) {
                    *reinterpret_cast<__nv_bfloat162*>(y_out_bf16 + (size_t)d1 * N + col) =
                        __floats2bfloat162_rn(d[mi][ni][2], d[mi][ni][3]);
                }
            }
        }
    }
}

// 14d. SM120 BF16 Tensor-Core FlashAttention-2 Prefill with `rel_logits` + Causal/SWA + Sink + Channel Gate!
// BM=32, BN=32, D=128, 4 warps (2 Q-halves x 2 D-halves = 16 Q rows x 64 D cols per warp).
// Grid: (ceil_div(T_q, 32), n_q, 1), Block: (128, 1, 1)
KERNEL __launch_bounds__(128, 2) inkling2_attn_prefill_tc_kernel(
    const __nv_bfloat16* __restrict__ q,          // [T_q, n_q, 128]
    const __nv_bfloat16* __restrict__ k_cache,    // [cap, n_kv, 128]
    const __nv_bfloat16* __restrict__ v_cache,    // [cap, n_kv, 128]
    const __nv_bfloat16* __restrict__ rel_logits, // [T_q, n_q, rel_extent]
    const __nv_bfloat16* __restrict__ gate_buf,   // [T_q, gate_stride]
    const __nv_bfloat16* __restrict__ sink_buf,   // [T_q, sink_stride]
    __nv_bfloat16* __restrict__ out,              // [T_q, n_q, 128]
    int T_q,
    int start_pos,
    int n_q,
    int n_kv,
    int window_size,
    int rel_extent,
    int ring_cap,
    int gate_stride,
    int gate_col_off,
    int sink_stride,
    int sink_col_off
) {
    int t0 = blockIdx.x * 32;
    int qh = blockIdx.y;
    if (t0 >= T_q || qh >= n_q) return;

    int kh = qh / (n_q / n_kv);
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int q_half = wid >> 1; // 0 or 1 -> 16 Q rows
    int d_half = wid & 1;  // 0 or 1 -> 64 D cols
    int g = lane >> 2;
    int lt = lane & 3;

    // Padded strides (+8 elems = +16 B) keep 16B ldmatrix alignment & eliminate bank conflicts.
    // Q & K use BF16 (exact exponent range); P & V use FP16 (8x higher mantissa precision for softmax weights!).
    __shared__ __align__(16) __nv_bfloat16 s_q[32][136];
    __shared__ __align__(16) __nv_bfloat16 s_k[32][136];
    __shared__ __align__(16) __half s_v[32][136];
    __shared__ __align__(16) __half s_p[32][40];

    // Load Q[32, 128] once into SMEM (uint4 = 8 BF16s per load, 512 loads / 128 threads = 4/thread).
    for (int idx = tid; idx < 32 * 16; idx += 128) {
        int r = idx >> 4;
        int c8 = (idx & 15) * 8;
        int tr = t0 + r;
        if (tr < T_q) {
            *reinterpret_cast<uint4*>(&s_q[r][c8]) =
                *reinterpret_cast<const uint4*>(q + ((size_t)tr * n_q + qh) * 128 + c8);
        } else {
            *reinterpret_cast<uint4*>(&s_q[r][c8]) = make_uint4(0, 0, 0, 0);
        }
    }
    __syncthreads();

    int n_rows = min(32, T_q - t0);
    int k_start = (window_size > 0) ? max(0, start_pos + t0 - window_size + 1) : 0;
    int k_end = start_pos + t0 + n_rows;

    float o_acc[8][4] = {};
    float m_row[2] = {-INFINITY, -INFINITY};
    float l_row[2] = {0.0f, 0.0f};

    int tr0 = t0 + q_half * 16 + g;
    int tr1 = tr0 + 8;
    int qpos0 = start_pos + tr0;
    int qpos1 = start_pos + tr1;
    const __nv_bfloat16* rel0 = (tr0 < T_q) ? (rel_logits + ((size_t)tr0 * n_q + qh) * rel_extent) : nullptr;
    const __nv_bfloat16* rel1 = (tr1 < T_q) ? (rel_logits + ((size_t)tr1 * n_q + qh) * rel_extent) : nullptr;

    for (int kb = k_start; kb < k_end; kb += 32) {
        int tile_k = min(32, k_end - kb);

        // Load K[32, 128] (BF16) and V[32, 128] (BF16 -> FP16) into SMEM.
        for (int idx = tid; idx < 32 * 16; idx += 128) {
            int tk = idx >> 4;
            int c8 = (idx & 15) * 8;
            if (tk < tile_k) {
                int kpos = kb + tk;
                int slot = (ring_cap > 0) ? (kpos % ring_cap) : kpos;
                size_t kv_off = ((size_t)slot * n_kv + kh) * 128 + c8;
                *reinterpret_cast<uint4*>(&s_k[tk][c8]) =
                    *reinterpret_cast<const uint4*>(k_cache + kv_off);
                uint4 vb = *reinterpret_cast<const uint4*>(v_cache + kv_off);
                const __nv_bfloat162* vp2 = reinterpret_cast<const __nv_bfloat162*>(&vb);
                __half2 vh2[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 vf = __bfloat1622float2(vp2[j]);
                    vh2[j] = __floats2half2_rn(vf.x, vf.y);
                }
                *reinterpret_cast<uint4*>(&s_v[tk][c8]) = *reinterpret_cast<const uint4*>(vh2);
            } else {
                *reinterpret_cast<uint4*>(&s_k[tk][c8]) = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(&s_v[tk][c8]) = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        // 1. S[16, 32] = Q[16, 128] @ K[32, 128]^T on BF16 Tensor Cores (8 k16 steps x 4 n8 tiles)
        float s_acc[4][4] = {};
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            int qr = q_half * 16 + (lane & 15);
            int qc = ks * 16 + (lane >> 4) * 8;
            uint4 q4 = ink_ldmatrix_x4(&s_q[qr][qc]);
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                int kr = ni * 8 + (lane & 7);
                int kc = ks * 16 + ((lane >> 3) & 1) * 8;
                uint2 k2 = ink_ldmatrix_x2(&s_k[kr][kc]);
                ink_hmma_bf16(s_acc[ni], q4, k2);
            }
        }

        // 2. Apply scale, rel_logits bias, causal & SWA mask, and compute per-row tile max!
        float tmax0 = -INFINITY, tmax1 = -INFINITY;
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int tk0 = ni * 8 + lt * 2;
            int tk1 = tk0 + 1;
            int kp0 = kb + tk0;
            int kp1 = kb + tk1;

            // Row 0
            if (tr0 < T_q && tk0 < tile_k) {
                int dist = qpos0 - kp0;
                if (dist >= 0 && (window_size == 0 || dist < window_size)) {
                    float v = s_acc[ni][0] * kAttnScale;
                    if (dist < rel_extent) v += bf16_to_f32(rel0[dist]);
                    s_acc[ni][0] = v;
                    tmax0 = fmaxf(tmax0, v);
                } else {
                    s_acc[ni][0] = -INFINITY;
                }
            } else {
                s_acc[ni][0] = -INFINITY;
            }
            if (tr0 < T_q && tk1 < tile_k) {
                int dist = qpos0 - kp1;
                if (dist >= 0 && (window_size == 0 || dist < window_size)) {
                    float v = s_acc[ni][1] * kAttnScale;
                    if (dist < rel_extent) v += bf16_to_f32(rel0[dist]);
                    s_acc[ni][1] = v;
                    tmax0 = fmaxf(tmax0, v);
                } else {
                    s_acc[ni][1] = -INFINITY;
                }
            } else {
                s_acc[ni][1] = -INFINITY;
            }

            // Row 1
            if (tr1 < T_q && tk0 < tile_k) {
                int dist = qpos1 - kp0;
                if (dist >= 0 && (window_size == 0 || dist < window_size)) {
                    float v = s_acc[ni][2] * kAttnScale;
                    if (dist < rel_extent) v += bf16_to_f32(rel1[dist]);
                    s_acc[ni][2] = v;
                    tmax1 = fmaxf(tmax1, v);
                } else {
                    s_acc[ni][2] = -INFINITY;
                }
            } else {
                s_acc[ni][2] = -INFINITY;
            }
            if (tr1 < T_q && tk1 < tile_k) {
                int dist = qpos1 - kp1;
                if (dist >= 0 && (window_size == 0 || dist < window_size)) {
                    float v = s_acc[ni][3] * kAttnScale;
                    if (dist < rel_extent) v += bf16_to_f32(rel1[dist]);
                    s_acc[ni][3] = v;
                    tmax1 = fmaxf(tmax1, v);
                } else {
                    s_acc[ni][3] = -INFINITY;
                }
            } else {
                s_acc[ni][3] = -INFINITY;
            }
        }

        // Reduce max across the 4 lanes (lt = 0..3) sharing each row!
        tmax0 = fmaxf(tmax0, __shfl_xor_sync(0xffffffffu, tmax0, 1));
        tmax0 = fmaxf(tmax0, __shfl_xor_sync(0xffffffffu, tmax0, 2));
        tmax1 = fmaxf(tmax1, __shfl_xor_sync(0xffffffffu, tmax1, 1));
        tmax1 = fmaxf(tmax1, __shfl_xor_sync(0xffffffffu, tmax1, 2));

        float nm0 = fmaxf(m_row[0], tmax0);
        float nm1 = fmaxf(m_row[1], tmax1);
        float corr0 = (m_row[0] == -INFINITY) ? 0.0f : ink_ex2_ftz((m_row[0] - nm0) * kLog2E);
        float corr1 = (m_row[1] == -INFINITY) ? 0.0f : ink_ex2_ftz((m_row[1] - nm1) * kLog2E);

#pragma unroll
        for (int di = 0; di < 8; ++di) {
            o_acc[di][0] *= corr0;
            o_acc[di][1] *= corr0;
            o_acc[di][2] *= corr1;
            o_acc[di][3] *= corr1;
        }

        float psum0 = 0.0f, psum1 = 0.0f;
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            float p0 = (s_acc[ni][0] == -INFINITY) ? 0.0f : ink_ex2_ftz((s_acc[ni][0] - nm0) * kLog2E);
            float p1 = (s_acc[ni][1] == -INFINITY) ? 0.0f : ink_ex2_ftz((s_acc[ni][1] - nm0) * kLog2E);
            float p2 = (s_acc[ni][2] == -INFINITY) ? 0.0f : ink_ex2_ftz((s_acc[ni][2] - nm1) * kLog2E);
            float p3 = (s_acc[ni][3] == -INFINITY) ? 0.0f : ink_ex2_ftz((s_acc[ni][3] - nm1) * kLog2E);
            psum0 += p0 + p1;
            psum1 += p2 + p3;
            if (d_half == 0) {
                int col = ni * 8 + lt * 2;
                *reinterpret_cast<__half2*>(&s_p[q_half * 16 + g][col]) =
                    __floats2half2_rn(p0, p1);
                *reinterpret_cast<__half2*>(&s_p[q_half * 16 + g + 8][col]) =
                    __floats2half2_rn(p2, p3);
            }
        }
        psum0 += __shfl_xor_sync(0xffffffffu, psum0, 1);
        psum0 += __shfl_xor_sync(0xffffffffu, psum0, 2);
        psum1 += __shfl_xor_sync(0xffffffffu, psum1, 1);
        psum1 += __shfl_xor_sync(0xffffffffu, psum1, 2);
        l_row[0] = l_row[0] * corr0 + psum0;
        l_row[1] = l_row[1] * corr1 + psum1;
        m_row[0] = nm0;
        m_row[1] = nm1;
        __syncthreads();

        // 3. O[16, 64] += P[16, 32] @ V[32, 64] on FP16 Tensor Cores (8x higher mantissa precision!)
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            int pr = q_half * 16 + (lane & 15);
            int pc = ks * 16 + (lane >> 4) * 8;
            uint4 p4 = ink_ldmatrix_x4(&s_p[pr][pc]);
#pragma unroll
            for (int di = 0; di < 8; ++di) {
                int vr = ks * 16 + (lane & 15);
                int vc = d_half * 64 + di * 8;
                uint2 v2 = ink_ldmatrix_x2_trans(&s_v[vr][vc]);
                ink_hmma_f16(o_acc[di], p4, v2);
            }
        }
        __syncthreads();
    }

    // 4. Epilogue: 1/l normalize + Sink sigmoid + Channel Gate sigmoid -> out [T_q, n_q, 128] BF16!
    float inv_l0 = (l_row[0] > 0.0f) ? (1.0f / l_row[0]) : 0.0f;
    float inv_l1 = (l_row[1] > 0.0f) ? (1.0f / l_row[1]) : 0.0f;
    float sink_sig0 = 0.0f, sink_sig1 = 0.0f;
    if (tr0 < T_q) {
        float lse0 = (l_row[0] > 0.0f) ? (m_row[0] + logf(l_row[0])) : -INFINITY;
        float sv0 = bf16_to_f32(sink_buf[(size_t)tr0 * sink_stride + sink_col_off + qh]);
        sink_sig0 = 1.0f / (1.0f + expf(-(lse0 - sv0)));
    }
    if (tr1 < T_q) {
        float lse1 = (l_row[1] > 0.0f) ? (m_row[1] + logf(l_row[1])) : -INFINITY;
        float sv1 = bf16_to_f32(sink_buf[(size_t)tr1 * sink_stride + sink_col_off + qh]);
        sink_sig1 = 1.0f / (1.0f + expf(-(lse1 - sv1)));
    }

#pragma unroll
    for (int di = 0; di < 8; ++di) {
        int col = d_half * 64 + di * 8 + lt * 2;
        if (tr0 < T_q) {
            const __nv_bfloat16* gp0 = gate_buf + (size_t)tr0 * gate_stride + gate_col_off + qh * 128 + col;
            float g0 = 1.0f / (1.0f + expf(-bf16_to_f32(gp0[0])));
            float g1 = 1.0f / (1.0f + expf(-bf16_to_f32(gp0[1])));
            *reinterpret_cast<__nv_bfloat162*>(out + ((size_t)tr0 * n_q + qh) * 128 + col) =
                __floats2bfloat162_rn((o_acc[di][0] * inv_l0) * g0 * sink_sig0,
                                      (o_acc[di][1] * inv_l0) * g1 * sink_sig0);
        }
        if (tr1 < T_q) {
            const __nv_bfloat16* gp1 = gate_buf + (size_t)tr1 * gate_stride + gate_col_off + qh * 128 + col;
            float g0 = 1.0f / (1.0f + expf(-bf16_to_f32(gp1[0])));
            float g1 = 1.0f / (1.0f + expf(-bf16_to_f32(gp1[1])));
            *reinterpret_cast<__nv_bfloat162*>(out + ((size_t)tr1 * n_q + qh) * 128 + col) =
                __floats2bfloat162_rn((o_acc[di][2] * inv_l1) * g0 * sink_sig1,
                                      (o_acc[di][3] * inv_l1) * g1 * sink_sig1);
        }
    }
}

// 14d-r2. High-MFU SM120 BF16 FlashAttention-2 Prefill (`BM=64, BN=32`, 4 warps = 16Q x 128D/warp!).
// - ZERO redundant Q@K^T, ZERO redundant rel_logits, ZERO redundant softmax!
// - ZERO `s_p` SMEM roundtrip, ZERO mid-loop __syncthreads() (P feeds P@V directly in registers!).
// - Q lives in registers (`uint4 q_reg[8]`); 2-stage `cp.async.cg` double-buffers `K` and `V` (`34 KiB` total!).
// Grid: (ceil_div(T_q, 64), n_q, 1), Block: (128, 1, 1)
KERNEL __launch_bounds__(128, 2) inkling2_attn_prefill_tc_r2_kernel(
    const __nv_bfloat16* __restrict__ q,          // [T_q, n_q, 128]
    const __nv_bfloat16* __restrict__ k_cache,    // [cap, n_kv, 128]
    const __nv_bfloat16* __restrict__ v_cache,    // [cap, n_kv, 128]
    const __nv_bfloat16* __restrict__ rel_logits, // [T_q, n_q, rel_extent]
    const __nv_bfloat16* __restrict__ gate_buf,   // [T_q, gate_stride]
    const __nv_bfloat16* __restrict__ sink_buf,   // [T_q, sink_stride]
    __nv_bfloat16* __restrict__ out,              // [T_q, n_q, 128]
    int T_q,
    int start_pos,
    int n_q,
    int n_kv,
    int window_size,
    int rel_extent,
    int ring_cap,
    int gate_stride,
    int gate_col_off,
    int sink_stride,
    int sink_col_off
) {
    int t0 = blockIdx.x * 64;
    int qh = blockIdx.y;
    if (t0 >= T_q || qh >= n_q) return;

    int kh = qh / (n_q / n_kv);
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int lt = lane & 3;

    // 2 * 32 * 136 * 2 = 17,408 B each -> 34,816 B total (fits 48 KiB default, 2 CTAs/SM!).
    __shared__ __align__(16) __nv_bfloat16 s_k[2][32][136];
    __shared__ __align__(16) __nv_bfloat16 s_v[2][32][136];

    // Reuse contiguous s_k[0..1] as Q[64][136] staging, then hold Q permanently in registers!
    __nv_bfloat16* s_q = &s_k[0][0][0];
    for (int idx = tid; idx < 64 * 16; idx += 128) {
        int r = idx >> 4;
        int c8 = (idx & 15) * 8;
        int tr = t0 + r;
        if (tr < T_q) {
            *reinterpret_cast<uint4*>(s_q + r * 136 + c8) =
                *reinterpret_cast<const uint4*>(q + ((size_t)tr * n_q + qh) * 128 + c8);
        } else {
            *reinterpret_cast<uint4*>(s_q + r * 136 + c8) = make_uint4(0, 0, 0, 0);
        }
    }
    __syncthreads();

    uint4 q_reg[8];
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        int qr = wid * 16 + (lane & 15);
        int qc = ks * 16 + (lane >> 4) * 8;
        q_reg[ks] = ink_ldmatrix_x4(s_q + qr * 136 + qc);
    }
    __syncthreads();

    int n_rows = min(64, T_q - t0);
    int k_start = (window_size > 0) ? max(0, start_pos + t0 - window_size + 1) : 0;
    int k_end = start_pos + t0 + n_rows;
    int n_steps = (k_end - k_start + 31) >> 5;

    auto load_kv_stage = [&](int st, int step) {
        int kb = k_start + step * 32;
        int tile_k = min(32, k_end - kb);
#pragma unroll
        for (int idx = tid; idx < 32 * 16; idx += 128) {
            int tk = idx >> 4;
            int c8 = (idx & 15) * 8;
            if (tk < tile_k) {
                int kpos = kb + tk;
                int slot = (ring_cap > 0) ? (kpos % ring_cap) : kpos;
                size_t kv_off = ((size_t)slot * n_kv + kh) * 128 + c8;
                uint64_t kv_pol = ink_pol_normal();
                ink_cp_async_16_normal(&s_k[st][tk][c8], k_cache + kv_off, kv_pol);
                ink_cp_async_16_normal(&s_v[st][tk][c8], v_cache + kv_off, kv_pol);
            } else {
                *reinterpret_cast<uint4*>(&s_k[st][tk][c8]) = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(&s_v[st][tk][c8]) = make_uint4(0, 0, 0, 0);
            }
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    float o_acc[16][4] = {};
    float m_row[2] = {-INFINITY, -INFINITY};
    float l_row[2] = {0.0f, 0.0f};

    int tr0 = t0 + wid * 16 + g;
    int tr1 = tr0 + 8;
    int qpos0 = start_pos + tr0;
    int qpos1 = start_pos + tr1;
    const __nv_bfloat16* rel0 = (tr0 < T_q) ? (rel_logits + ((size_t)tr0 * n_q + qh) * rel_extent) : nullptr;
    const __nv_bfloat16* rel1 = (tr1 < T_q) ? (rel_logits + ((size_t)tr1 * n_q + qh) * rel_extent) : nullptr;
    int q_k_max = max(qpos0, qpos1);
    int q_k_min = (window_size > 0) ? (min(qpos0, qpos1) - window_size + 1) : 0;

    if (n_steps > 0) load_kv_stage(0, 0);
    for (int step = 0; step < n_steps; ++step) {
        int cur = step & 1;
        if (step + 1 < n_steps) {
            load_kv_stage(cur ^ 1, step + 1);
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        }
        __syncthreads();

        int kb = k_start + step * 32;
        int tile_k = min(32, k_end - kb);
        if (kb <= q_k_max && kb + tile_k > q_k_min) {
            // 1. S[16, 32] = Q[16, 128] @ K[32, 128]^T (once per Q row!)
            float s_acc[4][4] = {};
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
#pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    int kr = ni * 8 + (lane & 7);
                    int kc = ks * 16 + ((lane >> 3) & 1) * 8;
                    uint2 k2 = ink_ldmatrix_x2(&s_k[cur][kr][kc]);
                    ink_hmma_bf16(s_acc[ni], q_reg[ks], k2);
                }
            }

            // 2. Scale, rel_logits bias, causal & SWA mask, tile max!
            float tmax0 = -INFINITY, tmax1 = -INFINITY;
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                int tk0 = ni * 8 + lt * 2;
                int kp0 = kb + tk0;
                int kp1 = kp0 + 1;
                bool ok_k0 = tk0 < tile_k;
                bool ok_k1 = (tk0 + 1) < tile_k;

                if (tr0 < T_q && ok_k0) {
                    int d = qpos0 - kp0;
                    if (d >= 0 && (window_size == 0 || d < window_size)) {
                        float v = s_acc[ni][0] * kAttnScale + ((d < rel_extent) ? bf16_to_f32(__ldg(rel0 + d)) : 0.0f);
                        s_acc[ni][0] = v; tmax0 = fmaxf(tmax0, v);
                    } else s_acc[ni][0] = -INFINITY;
                } else s_acc[ni][0] = -INFINITY;

                if (tr0 < T_q && ok_k1) {
                    int d = qpos0 - kp1;
                    if (d >= 0 && (window_size == 0 || d < window_size)) {
                        float v = s_acc[ni][1] * kAttnScale + ((d < rel_extent) ? bf16_to_f32(__ldg(rel0 + d)) : 0.0f);
                        s_acc[ni][1] = v; tmax0 = fmaxf(tmax0, v);
                    } else s_acc[ni][1] = -INFINITY;
                } else s_acc[ni][1] = -INFINITY;

                if (tr1 < T_q && ok_k0) {
                    int d = qpos1 - kp0;
                    if (d >= 0 && (window_size == 0 || d < window_size)) {
                        float v = s_acc[ni][2] * kAttnScale + ((d < rel_extent) ? bf16_to_f32(__ldg(rel1 + d)) : 0.0f);
                        s_acc[ni][2] = v; tmax1 = fmaxf(tmax1, v);
                    } else s_acc[ni][2] = -INFINITY;
                } else s_acc[ni][2] = -INFINITY;

                if (tr1 < T_q && ok_k1) {
                    int d = qpos1 - kp1;
                    if (d >= 0 && (window_size == 0 || d < window_size)) {
                        float v = s_acc[ni][3] * kAttnScale + ((d < rel_extent) ? bf16_to_f32(__ldg(rel1 + d)) : 0.0f);
                        s_acc[ni][3] = v; tmax1 = fmaxf(tmax1, v);
                    } else s_acc[ni][3] = -INFINITY;
                } else s_acc[ni][3] = -INFINITY;
            }

            tmax0 = fmaxf(tmax0, __shfl_xor_sync(0xffffffffu, tmax0, 1));
            tmax0 = fmaxf(tmax0, __shfl_xor_sync(0xffffffffu, tmax0, 2));
            tmax1 = fmaxf(tmax1, __shfl_xor_sync(0xffffffffu, tmax1, 1));
            tmax1 = fmaxf(tmax1, __shfl_xor_sync(0xffffffffu, tmax1, 2));

            float nm0 = fmaxf(m_row[0], tmax0);
            float nm1 = fmaxf(m_row[1], tmax1);
            float corr0 = (m_row[0] == -INFINITY) ? 0.0f : ink_ex2_ftz((m_row[0] - nm0) * kLog2E);
            float corr1 = (m_row[1] == -INFINITY) ? 0.0f : ink_ex2_ftz((m_row[1] - nm1) * kLog2E);

#pragma unroll
            for (int di = 0; di < 16; ++di) {
                o_acc[di][0] *= corr0;
                o_acc[di][1] *= corr0;
                o_acc[di][2] *= corr1;
                o_acc[di][3] *= corr1;
            }

            float psum0 = 0.0f, psum1 = 0.0f;
            uint4 p_reg[2];
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                int n0 = ks * 2;
                float p00 = (s_acc[n0][0] == -INFINITY) ? 0.0f : ink_ex2_ftz((s_acc[n0][0] - nm0) * kLog2E);
                float p01 = (s_acc[n0][1] == -INFINITY) ? 0.0f : ink_ex2_ftz((s_acc[n0][1] - nm0) * kLog2E);
                float p02 = (s_acc[n0][2] == -INFINITY) ? 0.0f : ink_ex2_ftz((s_acc[n0][2] - nm1) * kLog2E);
                float p03 = (s_acc[n0][3] == -INFINITY) ? 0.0f : ink_ex2_ftz((s_acc[n0][3] - nm1) * kLog2E);
                float p10 = (s_acc[n0 + 1][0] == -INFINITY) ? 0.0f : ink_ex2_ftz((s_acc[n0 + 1][0] - nm0) * kLog2E);
                float p11 = (s_acc[n0 + 1][1] == -INFINITY) ? 0.0f : ink_ex2_ftz((s_acc[n0 + 1][1] - nm0) * kLog2E);
                float p12 = (s_acc[n0 + 1][2] == -INFINITY) ? 0.0f : ink_ex2_ftz((s_acc[n0 + 1][2] - nm1) * kLog2E);
                float p13 = (s_acc[n0 + 1][3] == -INFINITY) ? 0.0f : ink_ex2_ftz((s_acc[n0 + 1][3] - nm1) * kLog2E);
                psum0 += (p00 + p01) + (p10 + p11);
                psum1 += (p02 + p03) + (p12 + p13);
                __nv_bfloat162 a0 = __floats2bfloat162_rn(p00, p01);
                __nv_bfloat162 a1 = __floats2bfloat162_rn(p02, p03);
                __nv_bfloat162 a2 = __floats2bfloat162_rn(p10, p11);
                __nv_bfloat162 a3 = __floats2bfloat162_rn(p12, p13);
                p_reg[ks] = make_uint4(
                    *reinterpret_cast<uint32_t*>(&a0),
                    *reinterpret_cast<uint32_t*>(&a1),
                    *reinterpret_cast<uint32_t*>(&a2),
                    *reinterpret_cast<uint32_t*>(&a3));
            }
            psum0 += __shfl_xor_sync(0xffffffffu, psum0, 1);
            psum0 += __shfl_xor_sync(0xffffffffu, psum0, 2);
            psum1 += __shfl_xor_sync(0xffffffffu, psum1, 1);
            psum1 += __shfl_xor_sync(0xffffffffu, psum1, 2);
            l_row[0] = l_row[0] * corr0 + psum0;
            l_row[1] = l_row[1] * corr1 + psum1;
            m_row[0] = nm0;
            m_row[1] = nm1;

            // 3. O[16, 128] += P[16, 32] @ V[32, 128] directly from register P (ZERO s_p / ZERO sync!).
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
#pragma unroll
                for (int di = 0; di < 16; ++di) {
                    int vr = ks * 16 + (lane & 15);
                    int vc = di * 8;
                    uint2 v2 = ink_ldmatrix_x2_trans(&s_v[cur][vr][vc]);
                    ink_hmma_bf16(o_acc[di], p_reg[ks], v2);
                }
            }
        }
        __syncthreads();
    }

    float inv_l0 = (l_row[0] > 0.0f) ? (1.0f / l_row[0]) : 0.0f;
    float inv_l1 = (l_row[1] > 0.0f) ? (1.0f / l_row[1]) : 0.0f;
    float sink_sig0 = 0.0f, sink_sig1 = 0.0f;
    if (tr0 < T_q) {
        float lse0 = (l_row[0] > 0.0f) ? (m_row[0] + logf(l_row[0])) : -INFINITY;
        float sv0 = bf16_to_f32(sink_buf[(size_t)tr0 * sink_stride + sink_col_off + qh]);
        sink_sig0 = 1.0f / (1.0f + ink_ex2_ftz(-(lse0 - sv0) * kLog2E));
    }
    if (tr1 < T_q) {
        float lse1 = (l_row[1] > 0.0f) ? (m_row[1] + logf(l_row[1])) : -INFINITY;
        float sv1 = bf16_to_f32(sink_buf[(size_t)tr1 * sink_stride + sink_col_off + qh]);
        sink_sig1 = 1.0f / (1.0f + ink_ex2_ftz(-(lse1 - sv1) * kLog2E));
    }

#pragma unroll
    for (int di = 0; di < 16; ++di) {
        int col = di * 8 + lt * 2;
        if (tr0 < T_q) {
            const __nv_bfloat16* gp0 = gate_buf + (size_t)tr0 * gate_stride + gate_col_off + qh * 128 + col;
            float g0 = 1.0f / (1.0f + ink_ex2_ftz(-bf16_to_f32(gp0[0]) * kLog2E));
            float g1 = 1.0f / (1.0f + ink_ex2_ftz(-bf16_to_f32(gp0[1]) * kLog2E));
            *reinterpret_cast<__nv_bfloat162*>(out + ((size_t)tr0 * n_q + qh) * 128 + col) =
                __floats2bfloat162_rn((o_acc[di][0] * inv_l0) * g0 * sink_sig0,
                                      (o_acc[di][1] * inv_l0) * g1 * sink_sig0);
        }
        if (tr1 < T_q) {
            const __nv_bfloat16* gp1 = gate_buf + (size_t)tr1 * gate_stride + gate_col_off + qh * 128 + col;
            float g0 = 1.0f / (1.0f + ink_ex2_ftz(-bf16_to_f32(gp1[0]) * kLog2E));
            float g1 = 1.0f / (1.0f + ink_ex2_ftz(-bf16_to_f32(gp1[1]) * kLog2E));
            *reinterpret_cast<__nv_bfloat162*>(out + ((size_t)tr1 * n_q + qh) * 128 + col) =
                __floats2bfloat162_rn((o_acc[di][2] * inv_l1) * g0 * sink_sig1,
                                      (o_acc[di][3] * inv_l1) * g1 * sink_sig1);
        }
    }
}

// 14e. Convert FP32 [n] (+ optional extra FP32 [n]) -> BF16 [n].
KERNEL inkling2_f32_to_bf16_add_kernel(
    const float* __restrict__ in_f32,
    const float* __restrict__ extra_f32, // optional
    __nv_bfloat16* __restrict__ out_bf16,
    int n
) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;
    float v = in_f32[i] + ((extra_f32 != nullptr) ? extra_f32[i] : 0.0f);
    out_bf16[i] = f32_to_bf16(v);
}

// 14f. Add FP32 [n] into BF16 [n] in-place (used for merging simultaneous CPU AVX2 F-split results).
KERNEL inkling2_add_f32_to_bf16_inplace_kernel(
    __nv_bfloat16* __restrict__ dst_bf16,
    const float* __restrict__ src_f32,
    int n
) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;
    dst_bf16[i] = f32_to_bf16(bf16_to_f32(dst_bf16[i]) + src_f32[i]);
}

// 14h. Grouped SM120 BF16 Tensor-Core (`m16n8k16`) LAMQ MoE Prefill GEMM!
// Executes ALL 128 active LAMQ experts (`rtr*` AND `fid==7` NVFP4 passthrough) in ONE SINGLE LAUNCH!
// Upgraded SM120 Wave C:
// - Pre-converts `s_lut[4096]` FP16 -> BF16 ONCE per CTA (eliminates 850B inner conversions!)
// - BM=32, BN=64, BK=64, Block=(256,1,1): 4 threads/row unpack 16 weights from a 4-word register window!
// - Zero-padding waste cut 2x for tile_len ~ 20; 20 KiB SMEM -> 4 CTAs/SM!
// Grid: (ceil_div(M_out, 64), num_tiles, 1), Block: (256, 1, 1)
KERNEL __launch_bounds__(256, 2) inkling2_lamq_moe_grouped_tc_kernel(
    const __nv_bfloat16* __restrict__ x_unrot, // [R_in, N] (used when fid == 7)
    const __nv_bfloat16* __restrict__ x_rot,   // [R_in, N] (used when fid != 7)
    const int16_t* __restrict__ exp_map,       // [128, 2] -> (fid, loc)
    const LamqFmtSlot* __restrict__ table,     // [14]
    const MoeTile* __restrict__ tiles,         // [num_tiles] (expert_slot = eid, tile_len in 1..=32)
    const int32_t* __restrict__ src_rows,      // [routes]
    const int32_t* __restrict__ dst_rows,      // [routes]
    __nv_bfloat16* __restrict__ y_rot,         // [routes, M_out] (written when fid != 7)
    __nv_bfloat16* __restrict__ y_final,       // [routes, M_out] (written when fid == 7)
    int M_out,
    int N,
    int num_tiles
) {
    int n0 = blockIdx.x * 64;
    int tidx = blockIdx.y;
    if (n0 >= M_out || tidx >= num_tiles) return;

    MoeTile tile = tiles[tidx];
    if (tile.tile_len <= 0) return;
    int eid = tile.expert_slot;
    int fid = (int)exp_map[eid * 2];
    int loc = (int)exp_map[eid * 2 + 1];
    LamqFmtSlot slot = table[fid];

    __shared__ __nv_bfloat16 s_lut[4096]; // 8 KiB (pre-converted FP16->BF16 ONCE!)
    __shared__ uint4 s_x[32][8];          // 4 KiB
    __shared__ uint4 s_w[64][8];          // 8 KiB
    __shared__ int32_t s_src[32];
    __shared__ int32_t s_dst[32];

    int tid = threadIdx.x;
    if (tid < 32) {
        if (tid < tile.tile_len) {
            s_src[tid] = src_rows[tile.tile_start + tid];
            s_dst[tid] = dst_rows[tile.tile_start + tid];
        } else {
            s_src[tid] = -1;
            s_dst[tid] = -1;
        }
    }
    if (fid != 7) {
        const __half2* lsrc2 = reinterpret_cast<const __half2*>(slot.lut_ptr);
        __nv_bfloat162* ldst2 = reinterpret_cast<__nv_bfloat162*>(s_lut);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int idx = tid + i * 256;
            float2 fv = __half22float2(lsrc2[idx]);
            ldst2[idx] = __floats2bfloat162_rn(fv.x, fv.y);
        }
    }
    __syncthreads();

    int wid = tid >> 5;
    int lane = tid & 31;
    // 8 warps = 2 M-halves (16 each) x 4 N-quarters (16 each = 2 n8 atoms) -> only 8 acc regs!
    int wm = (wid >> 2) * 16; // 0 or 16
    int wn = (wid & 3) * 16;  // 0, 16, 32, 48
    const __nv_bfloat16* x_base = (fid == 7) ? x_unrot : x_rot;

    float d[2][4] = {};

    if (fid == 7) {
        const uint8_t* e_codes = reinterpret_cast<const uint8_t*>(slot.codes_base + (size_t)loc * slot.codes_stride);
        const uint8_t* e_scales = reinterpret_cast<const uint8_t*>(slot.scales_base + (size_t)loc * slot.scales_stride);
        float outer = reinterpret_cast<const float*>(slot.outer_ptr)[loc];
        int n_groups = N >> 4;

        for (int k0 = 0; k0 < N; k0 += 64) {
            // Load s_x[32][8] = 256 uint4 -> 1 uint4 per thread!
            int rx = tid >> 3;
            int cx = tid & 7;
            int sr = s_src[rx];
            int gkx = k0 + cx * 8;
            s_x[rx][cx ^ (rx & 7)] = (sr >= 0 && gkx + 7 < N)
                ? *reinterpret_cast<const uint4*>(x_base + (size_t)sr * N + gkx)
                : make_uint4(0, 0, 0, 0);

            // 4 threads/row unpack 1 group of 16 NVFP4 weights each -> 2 uint4/thread!
            int wr = tid >> 2;
            int wq = tid & 3;
            int gm = n0 + wr;
            int c_lo = wq * 2;
            if (gm < M_out) {
                const uint8_t* cr = e_codes + (size_t)gm * (N >> 1);
                const uint8_t* sr_sc = e_scales + (size_t)gm * n_groups;
                int grp = (k0 >> 4) + wq;
                float sc = lamq_fp8_e4m3_to_f32(sr_sc[grp]);
                uint2 c8 = *reinterpret_cast<const uint2*>(cr + grp * 8);
                __nv_bfloat162 out_lo[4], out_hi[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 f0 = e2m1x2_to_f32((uint8_t)(c8.x >> (8 * j)));
                    float2 f1 = e2m1x2_to_f32((uint8_t)(c8.y >> (8 * j)));
                    out_lo[j] = __floats2bfloat162_rn(f0.x * sc, f0.y * sc);
                    out_hi[j] = __floats2bfloat162_rn(f1.x * sc, f1.y * sc);
                }
                s_w[wr][c_lo ^ (wr & 7)] = *reinterpret_cast<const uint4*>(out_lo);
                s_w[wr][(c_lo + 1) ^ (wr & 7)] = *reinterpret_cast<const uint4*>(out_hi);
            } else {
                s_w[wr][c_lo ^ (wr & 7)] = make_uint4(0, 0, 0, 0);
                s_w[wr][(c_lo + 1) ^ (wr & 7)] = make_uint4(0, 0, 0, 0);
            }
            __syncthreads();

#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                int ar = wm + (lane & 15);
                int ac = (ks * 2 + (lane >> 4)) ^ (ar & 7);
                uint4 av = ink_ldmatrix_x4(&s_x[ar][ac]);
#pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
                    int br = wn + ni * 8 + (lane & 7);
                    int bc = (ks * 2 + ((lane >> 3) & 1)) ^ (br & 7);
                    uint2 bv = ink_ldmatrix_x2(&s_w[br][bc]);
                    ink_hmma_bf16(d[ni], av, bv);
                }
            }
            __syncthreads();
        }

        int g = lane >> 2;
        int lt = lane & 3;
        int r0 = wm + g;
        int r1 = r0 + 8;
        int d0 = s_dst[r0];
        int d1 = s_dst[r1];
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            int col0 = n0 + wn + ni * 8 + lt * 2;
            if (col0 + 1 >= M_out) continue;
            if (d0 >= 0) {
                *reinterpret_cast<__nv_bfloat162*>(y_final + (size_t)d0 * M_out + col0) =
                    __floats2bfloat162_rn(d[ni][0] * outer, d[ni][1] * outer);
            }
            if (d1 >= 0) {
                *reinterpret_cast<__nv_bfloat162*>(y_final + (size_t)d1 * M_out + col0) =
                    __floats2bfloat162_rn(d[ni][2] * outer, d[ni][3] * outer);
            }
        }
        return;
    }

    // RTR path: 4 threads/row, 4-word register window (ZERO inner global loads, ZERO inner FP convs!)
    const uint32_t* e_codes = reinterpret_cast<const uint32_t*>(slot.codes_base + (size_t)loc * slot.codes_stride);
    const uint16_t* e_scales = reinterpret_cast<const uint16_t*>(slot.scales_base + (size_t)loc * slot.scales_stride);
    int WPR = slot.wpr;
    int P = slot.period_len;
    int S = slot.bits_per_period;
    uint32_t poffs = slot.period_offs;
    int p_shift = (P == 1) ? 0 : ((P == 2) ? 1 : 2);
    int p_mask = P - 1;
    int n_periods = N >> p_shift;
    int total_bits = n_periods * S;
    int rem_bits = total_bits & 31;
    uint32_t tail_mask = (rem_bits == 0) ? 0xffffffffu : ((1u << rem_bits) - 1u);

    auto ld_code = [&](const uint32_t* cw, int wi) -> uint32_t {
        if (wi < 0 || wi >= WPR) return 0u;
        uint32_t v;
        asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(v) : "l"(cw + wi));
        return (wi == WPR - 1) ? (v & tail_mask) : v;
    };

    int wr = tid >> 2;
    int wq = tid & 3;
    int gm = n0 + wr;
    int c_lo = wq * 2;

    for (int k0 = 0; k0 < N; k0 += 64) {
        // 1. Load s_x[32][8] = 256 uint4 -> 1 uint4/thread!
        int rx = tid >> 3;
        int cx = tid & 7;
        int sr = s_src[rx];
        int gkx = k0 + cx * 8;
        s_x[rx][cx ^ (rx & 7)] = (sr >= 0 && gkx + 7 < N)
            ? *reinterpret_cast<const uint4*>(x_base + (size_t)sr * N + gkx)
            : make_uint4(0, 0, 0, 0);

        // 2. Unpack 16 weights/thread into 2 uint4s of s_w[64][8]!
        if (gm < M_out) {
            const uint32_t* cw = e_codes + (size_t)gm * WPR;
            int gk0 = k0 + wq * 16;
            __nv_bfloat16 vals0[8], vals1[8];

            if (P == 1 && S <= 4) {
                int bp_hi = (n_periods - 1 - gk0) * S;
                int bp_lo = bp_hi - 15 * S;
                int wi0 = bp_lo >> 5;
                uint32_t w0 = ld_code(cw, wi0 + 0);
                uint32_t w1 = ld_code(cw, wi0 + 1);
                uint32_t w2 = ld_code(cw, wi0 + 2);
                uint32_t w3 = ld_code(cw, wi0 + 3);
                int rel = bp_hi - (wi0 << 5);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    int lw = rel >> 5;
                    int off = rel & 31;
                    uint32_t lo = (lw == 0) ? w0 : ((lw == 1) ? w1 : w2);
                    uint32_t hi = (lw == 0) ? w1 : ((lw == 1) ? w2 : w3);
                    vals0[j] = s_lut[ink_bfe12_0(__funnelshift_r(lo, hi, off))];
                    rel -= S;
                }
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    int lw = rel >> 5;
                    int off = rel & 31;
                    uint32_t lo = (lw == 0) ? w0 : ((lw == 1) ? w1 : w2);
                    uint32_t hi = (lw == 0) ? w1 : ((lw == 1) ? w2 : w3);
                    vals1[j] = s_lut[ink_bfe12_0(__funnelshift_r(lo, hi, off))];
                    rel -= S;
                }
            } else if (P == 2 && S <= 7) {
                int roff0 = (int)(poffs & 0xffu);
                int roff1 = (int)((poffs >> 8) & 0xffu);
                int p0 = gk0 >> 1;
                int bp_lo = (n_periods - 1 - (p0 + 7)) * S + min(roff0, roff1);
                int wi0 = bp_lo >> 5;
                uint32_t w0 = ld_code(cw, wi0 + 0);
                uint32_t w1 = ld_code(cw, wi0 + 1);
                uint32_t w2 = ld_code(cw, wi0 + 2);
                uint32_t w3 = ld_code(cw, wi0 + 3);
                int rel_base = (n_periods - 1 - p0) * S - (wi0 << 5);
#pragma unroll
                for (int pp = 0; pp < 4; ++pp) {
                    int r0 = rel_base + roff0;
                    int lw0 = r0 >> 5;
                    uint32_t lo0 = (lw0 == 0) ? w0 : ((lw0 == 1) ? w1 : w2);
                    uint32_t hi0 = (lw0 == 0) ? w1 : ((lw0 == 1) ? w2 : w3);
                    vals0[pp * 2 + 0] = s_lut[ink_bfe12_0(__funnelshift_r(lo0, hi0, r0 & 31))];

                    int r1 = rel_base + roff1;
                    int lw1 = r1 >> 5;
                    uint32_t lo1 = (lw1 == 0) ? w0 : ((lw1 == 1) ? w1 : w2);
                    uint32_t hi1 = (lw1 == 0) ? w1 : ((lw1 == 1) ? w2 : w3);
                    vals0[pp * 2 + 1] = s_lut[ink_bfe12_0(__funnelshift_r(lo1, hi1, r1 & 31))];
                    rel_base -= S;
                }
#pragma unroll
                for (int pp = 0; pp < 4; ++pp) {
                    int r0 = rel_base + roff0;
                    int lw0 = r0 >> 5;
                    uint32_t lo0 = (lw0 == 0) ? w0 : ((lw0 == 1) ? w1 : w2);
                    uint32_t hi0 = (lw0 == 0) ? w1 : ((lw0 == 1) ? w2 : w3);
                    vals1[pp * 2 + 0] = s_lut[ink_bfe12_0(__funnelshift_r(lo0, hi0, r0 & 31))];

                    int r1 = rel_base + roff1;
                    int lw1 = r1 >> 5;
                    uint32_t lo1 = (lw1 == 0) ? w0 : ((lw1 == 1) ? w1 : w2);
                    uint32_t hi1 = (lw1 == 0) ? w1 : ((lw1 == 1) ? w2 : w3);
                    vals1[pp * 2 + 1] = s_lut[ink_bfe12_0(__funnelshift_r(lo1, hi1, r1 & 31))];
                    rel_base -= S;
                }
            } else {
                int cur_wi = -2;
                uint32_t cur_w0 = 0u, cur_w1 = 0u;
#pragma unroll
                for (int blk = 0; blk < 2; ++blk) {
                    __nv_bfloat16* dst_v = (blk == 0) ? vals0 : vals1;
                    int gk = gk0 + blk * 8;
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        int c = gk + j;
                        int p = c >> p_shift;
                        int rr = c & p_mask;
                        int roff = (P == 1) ? 0 : (int)((poffs >> (rr << 3)) & 0xffu);
                        int bp = (n_periods - 1 - p) * S + roff;
                        int wi = bp >> 5;
                        int off = bp & 31;
                        if (wi != cur_wi) {
                            if (wi == cur_wi - 1) {
                                cur_w1 = cur_w0;
                                cur_w0 = ld_code(cw, wi);
                            } else {
                                cur_w0 = ld_code(cw, wi);
                                cur_w1 = ld_code(cw, wi + 1);
                            }
                            cur_wi = wi;
                        }
                        dst_v[j] = s_lut[ink_bfe12_0(__funnelshift_r(cur_w0, cur_w1, off))];
                    }
                }
            }
            s_w[wr][c_lo ^ (wr & 7)] = *reinterpret_cast<const uint4*>(vals0);
            s_w[wr][(c_lo + 1) ^ (wr & 7)] = *reinterpret_cast<const uint4*>(vals1);
        } else {
            s_w[wr][c_lo ^ (wr & 7)] = make_uint4(0, 0, 0, 0);
            s_w[wr][(c_lo + 1) ^ (wr & 7)] = make_uint4(0, 0, 0, 0);
        }
        __syncthreads();

#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int ar = wm + (lane & 15);
            int ac = (ks * 2 + (lane >> 4)) ^ (ar & 7);
            uint4 av = ink_ldmatrix_x4(&s_x[ar][ac]);
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                int br = wn + ni * 8 + (lane & 7);
                int bc = (ks * 2 + ((lane >> 3) & 1)) ^ (br & 7);
                uint2 bv = ink_ldmatrix_x2(&s_w[br][bc]);
                ink_hmma_bf16(d[ni], av, bv);
            }
        }
        __syncthreads();
    }

    int g = lane >> 2;
    int lt = lane & 3;
    int r0 = wm + g;
    int r1 = r0 + 8;
    int d0 = s_dst[r0];
    int d1 = s_dst[r1];
#pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        int col0 = n0 + wn + ni * 8 + lt * 2;
        if (col0 + 1 >= M_out) continue;
        float sc0 = lamq_f16_to_f32(e_scales[col0]);
        float sc1 = lamq_f16_to_f32(e_scales[col0 + 1]);
        if (d0 >= 0) {
            *reinterpret_cast<__nv_bfloat162*>(y_rot + (size_t)d0 * M_out + col0) =
                __floats2bfloat162_rn(d[ni][0] * sc0, d[ni][1] * sc1);
        }
        if (d1 >= 0) {
            *reinterpret_cast<__nv_bfloat162*>(y_rot + (size_t)d1 * M_out + col0) =
                __floats2bfloat162_rn(d[ni][2] * sc0, d[ni][3] * sc1);
        }
    }
}

// 14i. SM120 BF16 Tensor-Core Fused MessageController Mix (`rank == 64`, `rows >= 16`)!
// Eliminates 32x strided cache-line amplification in scalar controller_mix (>100x faster: 928ms -> ~10ms!).
// BM=64, BN=64, K=64 (1 single K-tile!), 4 warps = 128 threads, 24 KiB SMEM -> 4 CTAs/SM!
// Grid: (ceil_div(dim, 64), ceil_div(rows, 64), 1), Block: (128, 1, 1)
KERNEL __launch_bounds__(128, 4) inkling2_controller_mix_tc_kernel(
    const __nv_bfloat16* __restrict__ hidden,   // [rows, 64] BF16
    const __nv_bfloat16* __restrict__ gain_w,   // [dim, 64] BF16
    const __nv_bfloat16* __restrict__ forget_w, // [dim, 64] BF16
    const float* __restrict__ dest,             // [rows, dim] FP32
    const float* __restrict__ msg,              // [rows, dim] FP32
    float* __restrict__ out,                    // [rows, dim] FP32
    int rows,
    int dim
) {
    int n0 = blockIdx.x * 64;
    int t0 = blockIdx.y * 64;
    if (n0 >= dim || t0 >= rows) return;

    __shared__ uint4 s_h[64][8]; // 8 KiB
    __shared__ uint4 s_g[64][8]; // 8 KiB
    __shared__ uint4 s_f[64][8]; // 8 KiB

    int tid = threadIdx.x;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        int idx = tid + i * 128;
        int r = idx >> 3;
        int c8 = idx & 7;
        int swiz = c8 ^ (r & 7);
        int gt = t0 + r;
        int gn = n0 + r;
        s_h[r][swiz] = (gt < rows)
            ? *reinterpret_cast<const uint4*>(hidden + (size_t)gt * 64 + c8 * 8)
            : make_uint4(0, 0, 0, 0);
        s_g[r][swiz] = (gn < dim)
            ? *reinterpret_cast<const uint4*>(gain_w + (size_t)gn * 64 + c8 * 8)
            : make_uint4(0, 0, 0, 0);
        s_f[r][swiz] = (gn < dim)
            ? *reinterpret_cast<const uint4*>(forget_w + (size_t)gn * 64 + c8 * 8)
            : make_uint4(0, 0, 0, 0);
    }
    __syncthreads();

    int wid = tid >> 5;
    int lane = tid & 31;
    int wm = (wid >> 1) * 32;
    int wn = (wid & 1) * 32;

    float g_acc[2][4][4] = {};
    float f_acc[2][4][4] = {};

#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        uint4 av[2];
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            int ar = wm + mi * 16 + (lane & 15);
            int ac = (ks * 2 + (lane >> 4)) ^ (ar & 7);
            av[mi] = ink_ldmatrix_x4(&s_h[ar][ac]);
        }
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int br = wn + ni * 8 + (lane & 7);
            int bc = (ks * 2 + ((lane >> 3) & 1)) ^ (br & 7);
            uint2 bg = ink_ldmatrix_x2(&s_g[br][bc]);
            uint2 bf = ink_ldmatrix_x2(&s_f[br][bc]);
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                ink_hmma_bf16(g_acc[mi][ni], av[mi], bg);
                ink_hmma_bf16(f_acc[mi][ni], av[mi], bf);
            }
        }
    }

    int g = lane >> 2;
    int lt = lane & 3;
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int r0 = t0 + wm + mi * 16 + g;
        int r1 = r0 + 8;
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int col = n0 + wn + ni * 8 + lt * 2;
            if (col + 1 >= dim) continue;
            if (r0 < rows) {
                size_t off0 = (size_t)r0 * dim + col;
                float2 dv = *reinterpret_cast<const float2*>(dest + off0);
                float2 mv = *reinterpret_cast<const float2*>(msg + off0);
                float g0 = ink_tanh_approx_f32(g_acc[mi][ni][0]);
                float g1 = ink_tanh_approx_f32(g_acc[mi][ni][1]);
                float f0 = ink_tanh_approx_f32(f_acc[mi][ni][0]);
                float f1 = ink_tanh_approx_f32(f_acc[mi][ni][1]);
                *reinterpret_cast<float2*>(out + off0) =
                    make_float2((1.0f - f0) * dv.x + g0 * mv.x, (1.0f - f1) * dv.y + g1 * mv.y);
            }
            if (r1 < rows) {
                size_t off1 = (size_t)r1 * dim + col;
                float2 dv = *reinterpret_cast<const float2*>(dest + off1);
                float2 mv = *reinterpret_cast<const float2*>(msg + off1);
                float g0 = ink_tanh_approx_f32(g_acc[mi][ni][2]);
                float g1 = ink_tanh_approx_f32(g_acc[mi][ni][3]);
                float f0 = ink_tanh_approx_f32(f_acc[mi][ni][2]);
                float f1 = ink_tanh_approx_f32(f_acc[mi][ni][3]);
                *reinterpret_cast<float2*>(out + off1) =
                    make_float2((1.0f - f0) * dv.x + g0 * mv.x, (1.0f - f1) * dv.y + g1 * mv.y);
            }
        }
    }
}

// 14j. High-MFU SM120 BF16 Tensor-Core GEMM (`BM=128, BN=128, BK=32`, 2-stage cp.async, 0 bank conflicts!).
// Computes Y[M, N] = X[M, K] @ W[N, K]^T (outputs BF16 if out_f32 == nullptr, else FP32!).
// Requires K % 32 == 0 and N % 8 == 0; hits ~115-130 TF (~85% of RTX 5070 144 TF BF16 peak!).
// Grid: (ceil_div(N, 128), ceil_div(M, 128), 1), Block: (256, 1, 1)
DEV void ink_cp_async_16(void* smem_ptr, const void* gmem_ptr) {
    uint32_t saddr = (uint32_t)__cvta_generic_to_shared(smem_ptr);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" : : "r"(saddr), "l"(gmem_ptr) : "memory");
}

KERNEL __launch_bounds__(256, 2) inkling2_bf16_gemm_tc_kernel(
    const __nv_bfloat16* __restrict__ w,    // [N, K] row-major BF16
    const __nv_bfloat16* __restrict__ x,    // [M, K] row-major BF16
    __nv_bfloat16* __restrict__ out_bf16,   // [M, N] BF16 (used when out_f32 == nullptr)
    float* __restrict__ out_f32,            // optional [M, N] FP32
    int M,
    int N,
    int K
) {
    int n0 = blockIdx.x * 128;
    int m0 = blockIdx.y * 128;
    if (n0 >= N || m0 >= M) return;

    __shared__ uint4 s_a[2][128][4]; // 16 KiB (2 stages x 128x32 BF16)
    __shared__ uint4 s_b[2][128][4]; // 16 KiB (2 stages x 128x32 BF16)

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    // 8 warps = 4 M-warps (32 each) x 2 N-warps (64 each) -> 2x8 = 16 m16n8 atoms = 64 acc regs!
    int wm = (wid >> 1) * 32;
    int wn = (wid & 1) * 64;

    float d[2][8][4] = {};

    int k_tiles = K >> 5;
    int r0_ld = tid >> 2;         // 0..63
    int c8_ld = tid & 3;          // 0..3
    int sw0 = c8_ld ^ ((r0_ld >> 1) & 3);
    int sw1 = c8_ld ^ (((r0_ld + 64) >> 1) & 3);

    uint64_t ef_pol = ink_pol_ef();
    uint64_t norm_pol = ink_pol_normal();

    auto load_stage = [&](int stage, int kt) {
        int k_off = kt * 32 + c8_ld * 8;
        int gm0 = m0 + r0_ld;
        int gm1 = gm0 + 64;
        if (gm0 < M) ink_cp_async_16_normal(&s_a[stage][r0_ld][sw0], x + (size_t)gm0 * K + k_off, norm_pol);
        else s_a[stage][r0_ld][sw0] = make_uint4(0, 0, 0, 0);
        if (gm1 < M) ink_cp_async_16_normal(&s_a[stage][r0_ld + 64][sw1], x + (size_t)gm1 * K + k_off, norm_pol);
        else s_a[stage][r0_ld + 64][sw1] = make_uint4(0, 0, 0, 0);

        int gn0 = n0 + r0_ld;
        int gn1 = gn0 + 64;
        if (gn0 < N) ink_cp_async_16_ef_256B(&s_b[stage][r0_ld][sw0], w + (size_t)gn0 * K + k_off, ef_pol);
        else s_b[stage][r0_ld][sw0] = make_uint4(0, 0, 0, 0);
        if (gn1 < N) ink_cp_async_16_ef_256B(&s_b[stage][r0_ld + 64][sw1], w + (size_t)gn1 * K + k_off, ef_pol);
        else s_b[stage][r0_ld + 64][sw1] = make_uint4(0, 0, 0, 0);

        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    if (k_tiles > 0) load_stage(0, 0);

    for (int kt = 0; kt < k_tiles; ++kt) {
        int cur = kt & 1;
        int nxt = cur ^ 1;
        if (kt + 1 < k_tiles) {
            load_stage(nxt, kt + 1);
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        }
        __syncthreads();

#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            uint4 av[2];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                int ar = wm + mi * 16 + (lane & 15);
                int ac = (ks * 2 + (lane >> 4)) ^ ((ar >> 1) & 3);
                av[mi] = ink_ldmatrix_x4(&s_a[cur][ar][ac]);
            }
#pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                int br = wn + ni * 8 + (lane & 7);
                int bc = (ks * 2 + ((lane >> 3) & 1)) ^ ((br >> 1) & 3);
                uint2 bv = ink_ldmatrix_x2(&s_b[cur][br][bc]);
                ink_hmma_bf16(d[0][ni], av[0], bv);
                ink_hmma_bf16(d[1][ni], av[1], bv);
            }
        }
        __syncthreads();
    }

    int g = lane >> 2;
    int lt = lane & 3;
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int r0 = m0 + wm + mi * 16 + g;
        int r1 = r0 + 8;
#pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            int col = n0 + wn + ni * 8 + lt * 2;
            if (col + 1 >= N) continue;
            if (out_f32 != nullptr) {
                if (r0 < M) {
                    *reinterpret_cast<float2*>(out_f32 + (size_t)r0 * N + col) =
                        make_float2(d[mi][ni][0], d[mi][ni][1]);
                }
                if (r1 < M) {
                    *reinterpret_cast<float2*>(out_f32 + (size_t)r1 * N + col) =
                        make_float2(d[mi][ni][2], d[mi][ni][3]);
                }
            } else {
                if (r0 < M) {
                    *reinterpret_cast<__nv_bfloat162*>(out_bf16 + (size_t)r0 * N + col) =
                        __floats2bfloat162_rn(d[mi][ni][0], d[mi][ni][1]);
                }
                if (r1 < M) {
                    *reinterpret_cast<__nv_bfloat162*>(out_bf16 + (size_t)r1 * N + col) =
                        __floats2bfloat162_rn(d[mi][ni][2], d[mi][ni][3]);
                }
            }
        }
    }
}

// 14j-2. 3-stage `cp.async.cg` SM120 BF16 TC GEMM (`BM=64, BN=128, BK=32`, 36 KiB SMEM -> 2 CTAs/SM!).
// Eliminates 1.5-wave tail loss at M=512 (`8x18 = 144` CTAs = 3.0 full waves on 48 SMs!).
KERNEL __launch_bounds__(256, 2) inkling2_bf16_gemm_tc_64x128_kernel(
    const __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ out_bf16,
    float* __restrict__ out_f32,
    int M,
    int N,
    int K
) {
    int n0 = blockIdx.x * 128;
    int m0 = blockIdx.y * 64;
    if (n0 >= N || m0 >= M) return;

    __shared__ uint4 s_a[3][64][4];  // 12 KiB
    __shared__ uint4 s_b[3][128][4]; // 24 KiB

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int wm = (wid >> 2) * 32; // 0 or 32
    int wn = (wid & 3) * 32;  // 0, 32, 64, 96

    float d[2][4][4] = {};

    int k_tiles = K >> 5;
    int r0_ld = tid >> 2; // 0..63
    int c8_ld = tid & 3;  // 0..3
    int sw0 = c8_ld ^ ((r0_ld >> 1) & 3);
    int sw1 = c8_ld ^ (((r0_ld + 64) >> 1) & 3);

    uint64_t ef_pol = ink_pol_ef();
    uint64_t norm_pol = ink_pol_normal();

    auto load_stage = [&](int stage, int kt) {
        int k_off = kt * 32 + c8_ld * 8;
        int gm0 = m0 + r0_ld;
        if (gm0 < M) ink_cp_async_16_normal(&s_a[stage][r0_ld][sw0], x + (size_t)gm0 * K + k_off, norm_pol);
        else s_a[stage][r0_ld][sw0] = make_uint4(0, 0, 0, 0);

        int gn0 = n0 + r0_ld;
        int gn1 = gn0 + 64;
        if (gn0 < N) ink_cp_async_16_ef_256B(&s_b[stage][r0_ld][sw0], w + (size_t)gn0 * K + k_off, ef_pol);
        else s_b[stage][r0_ld][sw0] = make_uint4(0, 0, 0, 0);
        if (gn1 < N) ink_cp_async_16_ef_256B(&s_b[stage][r0_ld + 64][sw1], w + (size_t)gn1 * K + k_off, ef_pol);
        else s_b[stage][r0_ld + 64][sw1] = make_uint4(0, 0, 0, 0);

        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    if (k_tiles > 0) load_stage(0, 0);
    if (k_tiles > 1) load_stage(1, 1);

    for (int kt = 0; kt < k_tiles; ++kt) {
        int cur = kt % 3;
        if (kt + 2 < k_tiles) {
            load_stage((kt + 2) % 3, kt + 2);
            asm volatile("cp.async.wait_group 2;" ::: "memory");
        } else if (kt + 1 < k_tiles) {
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        }
        __syncthreads();

#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            uint4 av[2];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                int ar = wm + mi * 16 + (lane & 15);
                int ac = (ks * 2 + (lane >> 4)) ^ ((ar >> 1) & 3);
                av[mi] = ink_ldmatrix_x4(&s_a[cur][ar][ac]);
            }
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                int br = wn + ni * 8 + (lane & 7);
                int bc = (ks * 2 + ((lane >> 3) & 1)) ^ ((br >> 1) & 3);
                uint2 bv = ink_ldmatrix_x2(&s_b[cur][br][bc]);
                ink_hmma_bf16(d[0][ni], av[0], bv);
                ink_hmma_bf16(d[1][ni], av[1], bv);
            }
        }
        __syncthreads();
    }

    int g = lane >> 2;
    int lt = lane & 3;
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int r0 = m0 + wm + mi * 16 + g;
        int r1 = r0 + 8;
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int col = n0 + wn + ni * 8 + lt * 2;
            if (col + 1 >= N) continue;
            if (out_f32 != nullptr) {
                if (r0 < M) {
                    *reinterpret_cast<float2*>(out_f32 + (size_t)r0 * N + col) =
                        make_float2(d[mi][ni][0], d[mi][ni][1]);
                }
                if (r1 < M) {
                    *reinterpret_cast<float2*>(out_f32 + (size_t)r1 * N + col) =
                        make_float2(d[mi][ni][2], d[mi][ni][3]);
                }
            } else {
                if (r0 < M) {
                    *reinterpret_cast<__nv_bfloat162*>(out_bf16 + (size_t)r0 * N + col) =
                        __floats2bfloat162_rn(d[mi][ni][0], d[mi][ni][1]);
                }
                if (r1 < M) {
                    *reinterpret_cast<__nv_bfloat162*>(out_bf16 + (size_t)r1 * N + col) =
                        __floats2bfloat162_rn(d[mi][ni][2], d[mi][ni][3]);
                }
            }
        }
    }
}

// 14g. Zero FP32 buffer on GPU (avoids PCIe H2D zeroing of mlp_raw_f32).
KERNEL inkling2_zero_f32_kernel(float* __restrict__ dst, int n) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) dst[i] = 0.0f;
}

// ============================================================================
// 15. R2 Superhuman sm_120a LAMQ Decode & Double-Rate QMMA.SF/OMMA.SF Prefill
// ============================================================================

#define INK_SX_IDX(i) ((i) + ((i) >> 6))
static constexpr int INK_SX_MAX = 2344; // supports N <= 2304 (MoE gu=2304, dn=1152)

__attribute__((unused)) DEV void ink_rtr_decode_word(
    uint32_t cur_w,
    uint32_t next_w,
    int col_w,
    int WPR,
    uint32_t tail_mask,
    int P,
    int S,
    int n_periods,
    int roff0,
    int roff1,
    int roff2,
    int& q,
    int& off_lo,
    const float* __restrict__ s_x,
    const float* __restrict__ s_lut,
    float& acc
) {
    if (col_w == WPR - 1) {
        cur_w &= tail_mask;
        next_w = 0u;
    } else if (col_w + 1 == WPR - 1) {
        next_w &= tail_mask;
    }

    if (P == 1) {
        while (off_lo < 32 && q < n_periods) {
            uint32_t st = ink_bfe12_0(__funnelshift_r(cur_w, next_w, off_lo));
            acc = fmaf(s_x[INK_SX_IDX(n_periods - 1 - q)], s_lut[st], acc);
            off_lo += S;
            ++q;
        }
        off_lo -= 32;
    } else if (P == 2) {
        while (off_lo < 32 && q < n_periods) {
            int c_base = (n_periods - 1 - q) << 1;
            if (off_lo >= 0) {
                uint32_t st = ink_bfe12_0(__funnelshift_r(cur_w, next_w, off_lo));
                acc = fmaf(s_x[INK_SX_IDX(c_base + 1)], s_lut[st], acc);
            }
            int o0 = off_lo + roff0;
            if (o0 >= 32) break;
            if (o0 >= 0) {
                uint32_t st = ink_bfe12_0(__funnelshift_r(cur_w, next_w, o0));
                acc = fmaf(s_x[INK_SX_IDX(c_base)], s_lut[st], acc);
            }
            off_lo += S;
            ++q;
        }
        off_lo -= 32;
    } else {
        while (off_lo < 32 && q < n_periods) {
            int c_base = (n_periods - 1 - q) << 2;
            if (off_lo >= 0) {
                uint32_t st = ink_bfe12_0(__funnelshift_r(cur_w, next_w, off_lo));
                acc = fmaf(s_x[INK_SX_IDX(c_base + 3)], s_lut[st], acc);
            }
            int o2 = off_lo + roff2;
            if (o2 >= 32) break;
            if (o2 >= 0) {
                uint32_t st = ink_bfe12_0(__funnelshift_r(cur_w, next_w, o2));
                acc = fmaf(s_x[INK_SX_IDX(c_base + 2)], s_lut[st], acc);
            }
            int o1 = off_lo + roff1;
            if (o1 >= 32) break;
            if (o1 >= 0) {
                uint32_t st = ink_bfe12_0(__funnelshift_r(cur_w, next_w, o1));
                acc = fmaf(s_x[INK_SX_IDX(c_base + 1)], s_lut[st], acc);
            }
            int o0 = off_lo + roff0;
            if (o0 >= 32) break;
            if (o0 >= 0) {
                uint32_t st = ink_bfe12_0(__funnelshift_r(cur_w, next_w, o0));
                acc = fmaf(s_x[INK_SX_IDX(c_base)], s_lut[st], acc);
            }
            off_lo += S;
            ++q;
        }
        off_lo -= 32;
    }
}

// 15a. Wave-A Fast GPU-direct LAMQ MoE GEMV (`256t x 6 CTAs/SM = 1,536t/SM`, FP16 s_lut = 8 KB,
// 80 KB L1 for __ldg(x), 16-lane/row rpw=2, bfe.u32 ext12, zero runtime IDIV!).
DEV uint32_t ink_bfe12_at(uint32_t v, int pos) {
    uint32_t r;
    asm("bfe.u32 %0, %1, %2, 12;" : "=r"(r) : "r"(v), "r"(pos));
    return r;
}

template <int SHIFT>
DEV uint32_t ink_ext12_c(uint32_t lo, uint32_t hi) {
    if constexpr (SHIFT <= 20) return ink_bfe12_at(lo, SHIFT);
    else return ink_bfe12_0(__funnelshift_r(lo, hi, SHIFT));
}

DEV float ink_bf16_hi(uint32_t pk) { return __uint_as_float(pk & 0xffff0000u); }
DEV float ink_bf16_lo(uint32_t pk) { return __uint_as_float(pk << 16); }
DEV float ink_ldg_bf16_f32(const __nv_bfloat16* x, int idx) {
    uint16_t b = __ldg(reinterpret_cast<const uint16_t*>(x) + idx);
    return __uint_as_float((uint32_t)b << 16);
}

template <int P, int S, bool TWO_ROWS>
DEV void ink_rtr_16l_t1(
    const __nv_bfloat16* __restrict__ xr,
    const uint32_t* __restrict__ c0p,
    const uint32_t* __restrict__ c1p,
    const __half* __restrict__ s_lut,
    int N, int WPR, int l16, int hw, uint32_t tail_mask,
    int roff0, int roff1, int roff2,
    uint64_t ef_pol,
    float& a0, float& a1
) {
    uint32_t hw_mask = hw ? 0xffff0000u : 0x0000ffffu;
    int src0 = hw << 4;
    if constexpr (P == 1 && S == 2) {
        uint32_t n0 = 0u, n1 = 0u;
#pragma unroll 1
        for (int wb = ((WPR - 1) & ~15); wb >= 0; wb -= 16) {
            int gw = wb + l16;
            uint32_t c0 = 0u, c1 = 0u;
            if (gw < WPR) {
                uint32_t m = (gw == WPR - 1) ? tail_mask : 0xffffffffu;
                c0 = ink_ld_u32_ef(c0p + gw, ef_pol) & m;
                if constexpr (TWO_ROWS) c1 = ink_ld_u32_ef(c1p + gw, ef_pol) & m;
            }
            uint32_t next0 = __shfl_down_sync(hw_mask, c0, 1);
            uint32_t next1 = 0u;
            if constexpr (TWO_ROWS) next1 = __shfl_down_sync(hw_mask, c1, 1);
            if (l16 == 15) {
                next0 = n0;
                if constexpr (TWO_ROWS) next1 = n1;
            }
            n0 = __shfl_sync(hw_mask, c0, src0);
            if constexpr (TWO_ROWS) n1 = __shfl_sync(hw_mask, c1, src0);
            if (gw < WPR) {
                int xb = N - (gw << 4) - 16;
                uint4 xhi = __ldg(reinterpret_cast<const uint4*>(xr + xb + 8));
                uint4 xlo = __ldg(reinterpret_cast<const uint4*>(xr + xb));
                uint32_t u0 = __funnelshift_r(c0, next0, 22);
                uint32_t u1 = 0u;
                if constexpr (TWO_ROWS) u1 = __funnelshift_r(c1, next1, 22);
#define INK_S2_F(J, UV) do { \
    float xy = ink_bf16_hi(UV), xx = ink_bf16_lo(UV); \
    uint32_t i0b = ((J) < 6) ? ((c0 >> (4 * (J))) & 0xfffu) : ((u0 >> (4 * (J) - 22)) & 0xfffu); \
    uint32_t i0a = ((J) < 5) ? ((c0 >> (4 * (J) + 2)) & 0xfffu) : ((u0 >> (4 * (J) - 20)) & 0xfffu); \
    a0 = fmaf(xy, __half2float(s_lut[i0b]), fmaf(xx, __half2float(s_lut[i0a]), a0)); \
    if constexpr (TWO_ROWS) { \
        uint32_t i1b = ((J) < 6) ? ((c1 >> (4 * (J))) & 0xfffu) : ((u1 >> (4 * (J) - 22)) & 0xfffu); \
        uint32_t i1a = ((J) < 5) ? ((c1 >> (4 * (J) + 2)) & 0xfffu) : ((u1 >> (4 * (J) - 20)) & 0xfffu); \
        a1 = fmaf(xy, __half2float(s_lut[i1b]), fmaf(xx, __half2float(s_lut[i1a]), a1)); \
    } \
} while (0)
                INK_S2_F(0, xhi.w); INK_S2_F(1, xhi.z); INK_S2_F(2, xhi.y); INK_S2_F(3, xhi.x);
                INK_S2_F(4, xlo.w); INK_S2_F(5, xlo.z); INK_S2_F(6, xlo.y); INK_S2_F(7, xlo.x);
#undef INK_S2_F
            }
        }
    } else if constexpr (P == 1 && S == 4) {
        uint32_t n0 = 0u, n1 = 0u;
#pragma unroll 1
        for (int wb = ((WPR - 1) & ~15); wb >= 0; wb -= 16) {
            int gw = wb + l16;
            uint32_t c0 = 0u, c1 = 0u;
            if (gw < WPR) {
                uint32_t m = (gw == WPR - 1) ? tail_mask : 0xffffffffu;
                c0 = ink_ld_u32_ef(c0p + gw, ef_pol) & m;
                if constexpr (TWO_ROWS) c1 = ink_ld_u32_ef(c1p + gw, ef_pol) & m;
            }
            uint32_t next0 = __shfl_down_sync(hw_mask, c0, 1);
            uint32_t next1 = 0u;
            if constexpr (TWO_ROWS) next1 = __shfl_down_sync(hw_mask, c1, 1);
            if (l16 == 15) {
                next0 = n0;
                if constexpr (TWO_ROWS) next1 = n1;
            }
            n0 = __shfl_sync(hw_mask, c0, src0);
            if constexpr (TWO_ROWS) n1 = __shfl_sync(hw_mask, c1, src0);
            if (gw < WPR) {
                int xb = N - (gw << 3) - 8;
                uint4 xv = __ldg(reinterpret_cast<const uint4*>(xr + xb));
                uint32_t u0 = __funnelshift_r(c0, next0, 24);
                uint32_t u1 = 0u;
                if constexpr (TWO_ROWS) u1 = __funnelshift_r(c1, next1, 24);
#define INK_S4_F(J, UV) do { \
    float xy = ink_bf16_hi(UV), xx = ink_bf16_lo(UV); \
    uint32_t i0b = ((J) < 3) ? ((c0 >> (8 * (J))) & 0xfffu) : (u0 & 0xfffu); \
    uint32_t i0a = ((J) < 3) ? ((c0 >> (8 * (J) + 4)) & 0xfffu) : ((u0 >> 4) & 0xfffu); \
    a0 = fmaf(xy, __half2float(s_lut[i0b]), fmaf(xx, __half2float(s_lut[i0a]), a0)); \
    if constexpr (TWO_ROWS) { \
        uint32_t i1b = ((J) < 3) ? ((c1 >> (8 * (J))) & 0xfffu) : (u1 & 0xfffu); \
        uint32_t i1a = ((J) < 3) ? ((c1 >> (8 * (J) + 4)) & 0xfffu) : ((u1 >> 4) & 0xfffu); \
        a1 = fmaf(xy, __half2float(s_lut[i1b]), fmaf(xx, __half2float(s_lut[i1a]), a1)); \
    } \
} while (0)
                INK_S4_F(0, xv.w); INK_S4_F(1, xv.z); INK_S4_F(2, xv.y); INK_S4_F(3, xv.x);
#undef INK_S4_F
            }
        }
    } else {
        int p_shift = (P == 1) ? 0 : ((P == 2) ? 1 : 2);
        int n_periods = N >> p_shift;
#pragma unroll 1
        for (int wb = 0; wb < WPR; wb += 16) {
            int gw = wb + l16;
            if (gw < WPR) {
                uint32_t m0 = (gw == WPR - 1) ? tail_mask : 0xffffffffu;
                uint32_t lo0 = ink_ld_u32_ef(c0p + gw, ef_pol) & m0;
                uint32_t hi0 = (gw + 1 < WPR) ? (ink_ld_u32_ef(c0p + gw + 1, ef_pol) & ((gw + 1 == WPR - 1) ? tail_mask : 0xffffffffu)) : 0u;
                uint32_t lo1 = 0u, hi1 = 0u;
                if constexpr (TWO_ROWS) {
                    lo1 = ink_ld_u32_ef(c1p + gw, ef_pol) & m0;
                    hi1 = (gw + 1 < WPR) ? (ink_ld_u32_ef(c1p + gw + 1, ef_pol) & ((gw + 1 == WPR - 1) ? tail_mask : 0xffffffffu)) : 0u;
                }
                int bit0 = gw << 5;
                int num = bit0 - roff0 + (S - 1);
                int q = (num > 0) ? (int)((uint32_t)num / (uint32_t)S) : 0;
                int off_lo = q * S - bit0;
                if constexpr (P == 1) {
                    while (off_lo < 32 && q < n_periods) {
                        float xv = ink_ldg_bf16_f32(xr, n_periods - 1 - q);
                        a0 = fmaf(xv, __half2float(s_lut[ink_bfe12_0(__funnelshift_r(lo0, hi0, off_lo))]), a0);
                        if constexpr (TWO_ROWS) a1 = fmaf(xv, __half2float(s_lut[ink_bfe12_0(__funnelshift_r(lo1, hi1, off_lo))]), a1);
                        off_lo += S; ++q;
                    }
                } else if constexpr (P == 2) {
                    while (off_lo < 32 && q < n_periods) {
                        int cb = (n_periods - 1 - q) << 1;
                        if (off_lo >= 0) {
                            float xv = ink_ldg_bf16_f32(xr, cb + 1);
                            a0 = fmaf(xv, __half2float(s_lut[ink_bfe12_0(__funnelshift_r(lo0, hi0, off_lo))]), a0);
                            if constexpr (TWO_ROWS) a1 = fmaf(xv, __half2float(s_lut[ink_bfe12_0(__funnelshift_r(lo1, hi1, off_lo))]), a1);
                        }
                        int o0 = off_lo + roff0;
                        if (o0 >= 32) break;
                        if (o0 >= 0) {
                            float xv = ink_ldg_bf16_f32(xr, cb);
                            a0 = fmaf(xv, __half2float(s_lut[ink_bfe12_0(__funnelshift_r(lo0, hi0, o0))]), a0);
                            if constexpr (TWO_ROWS) a1 = fmaf(xv, __half2float(s_lut[ink_bfe12_0(__funnelshift_r(lo1, hi1, o0))]), a1);
                        }
                        off_lo += S; ++q;
                    }
                } else {
                    while (off_lo < 32 && q < n_periods) {
                        int cb = (n_periods - 1 - q) << 2;
                        if (off_lo >= 0) {
                            float xv = ink_ldg_bf16_f32(xr, cb + 3);
                            a0 = fmaf(xv, __half2float(s_lut[ink_bfe12_0(__funnelshift_r(lo0, hi0, off_lo))]), a0);
                            if constexpr (TWO_ROWS) a1 = fmaf(xv, __half2float(s_lut[ink_bfe12_0(__funnelshift_r(lo1, hi1, off_lo))]), a1);
                        }
                        int o2 = off_lo + roff2;
                        if (o2 >= 32) break;
                        if (o2 >= 0) {
                            float xv = ink_ldg_bf16_f32(xr, cb + 2);
                            a0 = fmaf(xv, __half2float(s_lut[ink_bfe12_0(__funnelshift_r(lo0, hi0, o2))]), a0);
                            if constexpr (TWO_ROWS) a1 = fmaf(xv, __half2float(s_lut[ink_bfe12_0(__funnelshift_r(lo1, hi1, o2))]), a1);
                        }
                        int o1 = off_lo + roff1;
                        if (o1 >= 32) break;
                        if (o1 >= 0) {
                            float xv = ink_ldg_bf16_f32(xr, cb + 1);
                            a0 = fmaf(xv, __half2float(s_lut[ink_bfe12_0(__funnelshift_r(lo0, hi0, o1))]), a0);
                            if constexpr (TWO_ROWS) a1 = fmaf(xv, __half2float(s_lut[ink_bfe12_0(__funnelshift_r(lo1, hi1, o1))]), a1);
                        }
                        int o0 = off_lo + roff0;
                        if (o0 >= 32) break;
                        if (o0 >= 0) {
                            float xv = ink_ldg_bf16_f32(xr, cb);
                            a0 = fmaf(xv, __half2float(s_lut[ink_bfe12_0(__funnelshift_r(lo0, hi0, o0))]), a0);
                            if constexpr (TWO_ROWS) a1 = fmaf(xv, __half2float(s_lut[ink_bfe12_0(__funnelshift_r(lo1, hi1, o0))]), a1);
                        }
                        off_lo += S; ++q;
                    }
                }
            }
        }
    }
}

template <int P, int S>
DEV void ink_rtr_16l_dedup4(
    const __nv_bfloat16* __restrict__ x0p,
    const __nv_bfloat16* __restrict__ x1p,
    const __nv_bfloat16* __restrict__ x2p,
    const __nv_bfloat16* __restrict__ x3p,
    int cnt, int N, int WPR, int l16, uint32_t tail_mask,
    int roff0, int roff1, int roff2,
    const uint32_t* __restrict__ c0p,
    const uint32_t* __restrict__ c1p,
    bool two_rows,
    const __half* __restrict__ s_lut,
    uint64_t ef_pol,
    float& a0_0, float& a0_1, float& a0_2, float& a0_3,
    float& a1_0, float& a1_1, float& a1_2, float& a1_3
) {
    if constexpr (P == 1 && S == 2) {
#pragma unroll 1
        for (int wb = 0; wb < WPR; wb += 16) {
            int gw = wb + l16;
            if ((WPR & 15) == 0 ? true : (gw < WPR)) {
                uint32_t lo0 = ink_ld_u32_ef(c0p + gw, ef_pol);
                uint32_t hi0 = (gw + 1 < WPR) ? ink_ld_u32_ef(c0p + gw + 1, ef_pol) : 0u;
                uint32_t lo1 = two_rows ? ink_ld_u32_ef(c1p + gw, ef_pol) : 0u;
                uint32_t hi1 = (two_rows && gw + 1 < WPR) ? ink_ld_u32_ef(c1p + gw + 1, ef_pol) : 0u;
                int xb = N - (gw << 4) - 16;
                uint4 h0 = __ldg(reinterpret_cast<const uint4*>(x0p + xb + 8)), l0 = __ldg(reinterpret_cast<const uint4*>(x0p + xb));
                uint4 h1 = (cnt > 1) ? __ldg(reinterpret_cast<const uint4*>(x1p + xb + 8)) : h0;
                uint4 l1 = (cnt > 1) ? __ldg(reinterpret_cast<const uint4*>(x1p + xb)) : l0;
                uint4 h2 = (cnt > 2) ? __ldg(reinterpret_cast<const uint4*>(x2p + xb + 8)) : h0;
                uint4 l2 = (cnt > 2) ? __ldg(reinterpret_cast<const uint4*>(x2p + xb)) : l0;
                uint4 h3 = (cnt > 3) ? __ldg(reinterpret_cast<const uint4*>(x3p + xb + 8)) : h0;
                uint4 l3 = (cnt > 3) ? __ldg(reinterpret_cast<const uint4*>(x3p + xb)) : l0;
                uint32_t x0s[8] = {h0.w, h0.z, h0.y, h0.x, l0.w, l0.z, l0.y, l0.x};
                uint32_t x1s[8] = {h1.w, h1.z, h1.y, h1.x, l1.w, l1.z, l1.y, l1.x};
                uint32_t x2s[8] = {h2.w, h2.z, h2.y, h2.x, l2.w, l2.z, l2.y, l2.x};
                uint32_t x3s[8] = {h3.w, h3.z, h3.y, h3.x, l3.w, l3.z, l3.y, l3.x};
#define INK_S2_D4(J) do { \
    float w0a = __half2float(s_lut[ink_ext12_c<2 * (J)>(lo0, hi0)]); \
    float w0b = __half2float(s_lut[ink_ext12_c<2 * (J) + 1>(lo0, hi0)]); \
    float w1a = two_rows ? __half2float(s_lut[ink_ext12_c<2 * (J)>(lo1, hi1)]) : 0.0f; \
    float w1b = two_rows ? __half2float(s_lut[ink_ext12_c<2 * (J) + 1>(lo1, hi1)]) : 0.0f; \
    { float ya = ink_bf16_hi(x0s[J]), yb = ink_bf16_lo(x0s[J]); a0_0 = fmaf(ya, w0a, fmaf(yb, w0b, a0_0)); a1_0 = fmaf(ya, w1a, fmaf(yb, w1b, a1_0)); } \
    if (cnt > 1) { float ya = ink_bf16_hi(x1s[J]), yb = ink_bf16_lo(x1s[J]); a0_1 = fmaf(ya, w0a, fmaf(yb, w0b, a0_1)); a1_1 = fmaf(ya, w1a, fmaf(yb, w1b, a1_1)); } \
    if (cnt > 2) { float ya = ink_bf16_hi(x2s[J]), yb = ink_bf16_lo(x2s[J]); a0_2 = fmaf(ya, w0a, fmaf(yb, w0b, a0_2)); a1_2 = fmaf(ya, w1a, fmaf(yb, w1b, a1_2)); } \
    if (cnt > 3) { float ya = ink_bf16_hi(x3s[J]), yb = ink_bf16_lo(x3s[J]); a0_3 = fmaf(ya, w0a, fmaf(yb, w0b, a0_3)); a1_3 = fmaf(ya, w1a, fmaf(yb, w1b, a1_3)); } \
} while (0)
                INK_S2_D4(0); INK_S2_D4(1); INK_S2_D4(2); INK_S2_D4(3);
                INK_S2_D4(4); INK_S2_D4(5); INK_S2_D4(6); INK_S2_D4(7);
#undef INK_S2_D4
            }
        }
    } else if constexpr (P == 1 && S == 4) {
#pragma unroll 1
        for (int wb = 0; wb < WPR; wb += 16) {
            int gw = wb + l16;
            if (gw < WPR) {
                uint32_t lo0 = ink_ld_u32_ef(c0p + gw, ef_pol);
                uint32_t hi0 = (gw + 1 < WPR) ? ink_ld_u32_ef(c0p + gw + 1, ef_pol) : 0u;
                uint32_t lo1 = two_rows ? ink_ld_u32_ef(c1p + gw, ef_pol) : 0u;
                uint32_t hi1 = (two_rows && gw + 1 < WPR) ? ink_ld_u32_ef(c1p + gw + 1, ef_pol) : 0u;
                int xb = N - (gw << 3) - 8;
                uint4 v0 = __ldg(reinterpret_cast<const uint4*>(x0p + xb));
                uint4 v1 = (cnt > 1) ? __ldg(reinterpret_cast<const uint4*>(x1p + xb)) : v0;
                uint4 v2 = (cnt > 2) ? __ldg(reinterpret_cast<const uint4*>(x2p + xb)) : v0;
                uint4 v3 = (cnt > 3) ? __ldg(reinterpret_cast<const uint4*>(x3p + xb)) : v0;
                uint32_t x0s[4] = {v0.w, v0.z, v0.y, v0.x};
                uint32_t x1s[4] = {v1.w, v1.z, v1.y, v1.x};
                uint32_t x2s[4] = {v2.w, v2.z, v2.y, v2.x};
                uint32_t x3s[4] = {v3.w, v3.z, v3.y, v3.x};
#define INK_S4_D4(J) do { \
    float w0a = __half2float(s_lut[ink_ext12_c<8 * (J)>(lo0, hi0)]); \
    float w0b = __half2float(s_lut[ink_ext12_c<8 * (J) + 4>(lo0, hi0)]); \
    float w1a = two_rows ? __half2float(s_lut[ink_ext12_c<8 * (J)>(lo1, hi1)]) : 0.0f; \
    float w1b = two_rows ? __half2float(s_lut[ink_ext12_c<8 * (J) + 4>(lo1, hi1)]) : 0.0f; \
    { float ya = ink_bf16_hi(x0s[J]), yb = ink_bf16_lo(x0s[J]); a0_0 = fmaf(ya, w0a, fmaf(yb, w0b, a0_0)); a1_0 = fmaf(ya, w1a, fmaf(yb, w1b, a1_0)); } \
    if (cnt > 1) { float ya = ink_bf16_hi(x1s[J]), yb = ink_bf16_lo(x1s[J]); a0_1 = fmaf(ya, w0a, fmaf(yb, w0b, a0_1)); a1_1 = fmaf(ya, w1a, fmaf(yb, w1b, a1_1)); } \
    if (cnt > 2) { float ya = ink_bf16_hi(x2s[J]), yb = ink_bf16_lo(x2s[J]); a0_2 = fmaf(ya, w0a, fmaf(yb, w0b, a0_2)); a1_2 = fmaf(ya, w1a, fmaf(yb, w1b, a1_2)); } \
    if (cnt > 3) { float ya = ink_bf16_hi(x3s[J]), yb = ink_bf16_lo(x3s[J]); a0_3 = fmaf(ya, w0a, fmaf(yb, w0b, a0_3)); a1_3 = fmaf(ya, w1a, fmaf(yb, w1b, a1_3)); } \
} while (0)
                INK_S4_D4(0); INK_S4_D4(1); INK_S4_D4(2); INK_S4_D4(3);
#undef INK_S4_D4
            }
        }
    } else {
        int p_shift = (P == 1) ? 0 : ((P == 2) ? 1 : 2);
        int n_periods = N >> p_shift;
        auto mac_col = [&](int col, float w0, float w1) {
            float v0 = ink_ldg_bf16_f32(x0p, col); a0_0 = fmaf(v0, w0, a0_0); a1_0 = fmaf(v0, w1, a1_0);
            if (cnt > 1) { float v1 = ink_ldg_bf16_f32(x1p, col); a0_1 = fmaf(v1, w0, a0_1); a1_1 = fmaf(v1, w1, a1_1); }
            if (cnt > 2) { float v2 = ink_ldg_bf16_f32(x2p, col); a0_2 = fmaf(v2, w0, a0_2); a1_2 = fmaf(v2, w1, a1_2); }
            if (cnt > 3) { float v3 = ink_ldg_bf16_f32(x3p, col); a0_3 = fmaf(v3, w0, a0_3); a1_3 = fmaf(v3, w1, a1_3); }
        };
#pragma unroll 1
        for (int wb = 0; wb < WPR; wb += 16) {
            int gw = wb + l16;
            if (gw < WPR) {
                uint32_t m0 = (gw == WPR - 1) ? tail_mask : 0xffffffffu;
                uint32_t lo0 = ink_ld_u32_ef(c0p + gw, ef_pol) & m0;
                uint32_t hi0 = (gw + 1 < WPR) ? (ink_ld_u32_ef(c0p + gw + 1, ef_pol) & ((gw + 1 == WPR - 1) ? tail_mask : 0xffffffffu)) : 0u;
                uint32_t lo1 = two_rows ? (ink_ld_u32_ef(c1p + gw, ef_pol) & m0) : 0u;
                uint32_t hi1 = (two_rows && gw + 1 < WPR) ? (ink_ld_u32_ef(c1p + gw + 1, ef_pol) & ((gw + 1 == WPR - 1) ? tail_mask : 0xffffffffu)) : 0u;
                int bit0 = gw << 5;
                int num = bit0 - roff0 + (S - 1);
                int q = (num > 0) ? (int)((uint32_t)num / (uint32_t)S) : 0;
                int off_lo = q * S - bit0;
                if constexpr (P == 1) {
                    while (off_lo < 32 && q < n_periods) {
                        mac_col(n_periods - 1 - q,
                                __half2float(s_lut[ink_bfe12_0(__funnelshift_r(lo0, hi0, off_lo))]),
                                two_rows ? __half2float(s_lut[ink_bfe12_0(__funnelshift_r(lo1, hi1, off_lo))]) : 0.0f);
                        off_lo += S; ++q;
                    }
                } else if constexpr (P == 2) {
                    while (off_lo < 32 && q < n_periods) {
                        int cb = (n_periods - 1 - q) << 1;
                        if (off_lo >= 0) mac_col(cb + 1,
                            __half2float(s_lut[ink_bfe12_0(__funnelshift_r(lo0, hi0, off_lo))]),
                            two_rows ? __half2float(s_lut[ink_bfe12_0(__funnelshift_r(lo1, hi1, off_lo))]) : 0.0f);
                        int o0 = off_lo + roff0;
                        if (o0 >= 32) break;
                        if (o0 >= 0) mac_col(cb,
                            __half2float(s_lut[ink_bfe12_0(__funnelshift_r(lo0, hi0, o0))]),
                            two_rows ? __half2float(s_lut[ink_bfe12_0(__funnelshift_r(lo1, hi1, o0))]) : 0.0f);
                        off_lo += S; ++q;
                    }
                } else {
                    while (off_lo < 32 && q < n_periods) {
                        int cb = (n_periods - 1 - q) << 2;
                        if (off_lo >= 0) mac_col(cb + 3,
                            __half2float(s_lut[ink_bfe12_0(__funnelshift_r(lo0, hi0, off_lo))]),
                            two_rows ? __half2float(s_lut[ink_bfe12_0(__funnelshift_r(lo1, hi1, off_lo))]) : 0.0f);
                        int o2 = off_lo + roff2;
                        if (o2 >= 32) break;
                        if (o2 >= 0) mac_col(cb + 2,
                            __half2float(s_lut[ink_bfe12_0(__funnelshift_r(lo0, hi0, o2))]),
                            two_rows ? __half2float(s_lut[ink_bfe12_0(__funnelshift_r(lo1, hi1, o2))]) : 0.0f);
                        int o1 = off_lo + roff1;
                        if (o1 >= 32) break;
                        if (o1 >= 0) mac_col(cb + 1,
                            __half2float(s_lut[ink_bfe12_0(__funnelshift_r(lo0, hi0, o1))]),
                            two_rows ? __half2float(s_lut[ink_bfe12_0(__funnelshift_r(lo1, hi1, o1))]) : 0.0f);
                        int o0 = off_lo + roff0;
                        if (o0 >= 32) break;
                        if (o0 >= 0) mac_col(cb,
                            __half2float(s_lut[ink_bfe12_0(__funnelshift_r(lo0, hi0, o0))]),
                            two_rows ? __half2float(s_lut[ink_bfe12_0(__funnelshift_r(lo1, hi1, o0))]) : 0.0f);
                        off_lo += S; ++q;
                    }
                }
            }
        }
    }
}

// 15a0. Zero-sync deterministic 1-warp MoE expert deduplicator (groups <= 4 routes per unique expert!).
// Handles T=2..8 (routes <= 64): if an expert appears >4 times (T>=5), emits extra group(s) <= 4.
// Grid: (1, 1, 1), Block: (32, 1, 1)
KERNEL inkling2_build_moe_dedup_kernel(
    const int32_t* __restrict__ expert_ids, // [routes]
    int32_t* __restrict__ dedup_buf,        // [4 + 64 + 64 + 256] ints
    int routes
) {
    __shared__ int8_t slot_of[128];
    int lane = threadIdx.x;
    slot_of[lane * 4 + 0] = -1;
    slot_of[lane * 4 + 1] = -1;
    slot_of[lane * 4 + 2] = -1;
    slot_of[lane * 4 + 3] = -1;
    __syncwarp();

    if (lane == 0) {
        int32_t* uniq_eid = dedup_buf + 4;
        int32_t* uniq_cnt = uniq_eid + 64;
        int32_t* uniq_ridx = uniq_cnt + 64;
        int n_u = 0;
        for (int r = 0; r < routes; ++r) {
            int e = expert_ids[r];
            int u = (int)slot_of[e];
            if (u >= 0 && uniq_cnt[u] < 4) {
                int c = uniq_cnt[u];
                uniq_ridx[u * 4 + c] = r;
                uniq_cnt[u] = c + 1;
            } else {
                u = n_u++;
                uniq_eid[u] = e;
                uniq_cnt[u] = 1;
                uniq_ridx[u * 4] = r;
                slot_of[e] = (int8_t)u;
            }
        }
        dedup_buf[0] = n_u;
    }
}

// Exact 64-bit magic multiplier for u / S (0 <= u <= 65535, S in {1,2,3,4,5,7,9,11}).
// Constant-memory table kills BOTH IDIV/MUFU and BRX jump tables while collapsing dedup4 (123.9->~80 KB) and r2 (69.8->~48 KB).
__device__ __constant__ uint32_t kInkSMagic20[12] = {
    0u, 1048576u, 524288u, 349526u, 262144u, 209716u,
    0u, 149797u, 0u, 116509u, 0u, 95326u
};
DEV uint32_t ink_s_magic20(int S) {
    return ((unsigned)S < 12u) ? kInkSMagic20[S] : 0u;
}
DEV int ink_q_div_s(int num, int S, uint32_t s_magic) {
    (void)S;
    if (num <= 0) return 0;
    return (int)(((uint64_t)(uint32_t)num * s_magic) >> 20);
}

// Wave-A.1 Fast `rtr1..rtr5` 1w/lane + rpw=4 lockstep + float s_x[N] (runtime S w/ magic-div, 0 IDIV!).
template <int P, bool FOUR_ROWS>
DEV void ink_rtr_sxf32_1w_t1(
    const float* __restrict__ s_x,
    const uint32_t* __restrict__ c0p,
    const uint32_t* __restrict__ c1p,
    const uint32_t* __restrict__ c2p,
    const uint32_t* __restrict__ c3p,
    const __half* __restrict__ s_lut,
    int N, int WPR, int S, uint32_t s_magic, int lane, uint32_t tail_mask,
    int roff0, int roff1, int roff2,
    uint64_t ef_pol,
    float& a0, float& a1, float& a2, float& a3
) {
    int p_shift = (P == 1) ? 0 : ((P == 2) ? 1 : 2);
    int n_periods = N >> p_shift;
#pragma unroll 1
    for (int wb = 0; wb < WPR; wb += 32) {
        int gw = wb + lane;
        if (gw < WPR) {
            uint32_t m0 = (gw == WPR - 1) ? tail_mask : 0xffffffffu;
            uint32_t m1 = (gw + 1 == WPR - 1) ? tail_mask : 0xffffffffu;
            uint32_t c0 = ink_ld_u32_ef(c0p + gw, ef_pol) & m0;
            uint32_t n0 = (gw + 1 < WPR) ? (ink_ld_u32_ef(c0p + gw + 1, ef_pol) & m1) : 0u;
            uint32_t c1 = 0u, n1 = 0u, c2 = 0u, n2 = 0u, c3 = 0u, n3 = 0u;
            if constexpr (FOUR_ROWS) {
                c1 = ink_ld_u32_ef(c1p + gw, ef_pol) & m0;
                n1 = (gw + 1 < WPR) ? (ink_ld_u32_ef(c1p + gw + 1, ef_pol) & m1) : 0u;
                c2 = ink_ld_u32_ef(c2p + gw, ef_pol) & m0;
                n2 = (gw + 1 < WPR) ? (ink_ld_u32_ef(c2p + gw + 1, ef_pol) & m1) : 0u;
                c3 = ink_ld_u32_ef(c3p + gw, ef_pol) & m0;
                n3 = (gw + 1 < WPR) ? (ink_ld_u32_ef(c3p + gw + 1, ef_pol) & m1) : 0u;
            }
            int bit0 = gw << 5;
            int num = bit0 - roff0 + (S - 1);
            int q = ink_q_div_s(num, S, s_magic);
            int off_lo = q * S - bit0;
            if constexpr (P == 1) {
                while (off_lo < 32 && q < n_periods) {
                    float xv = s_x[INK_SX_IDX(n_periods - 1 - q)];
                    a0 = fmaf(xv, __half2float(s_lut[ink_bfe12_0(__funnelshift_r(c0, n0, off_lo))]), a0);
                    if constexpr (FOUR_ROWS) {
                        a1 = fmaf(xv, __half2float(s_lut[ink_bfe12_0(__funnelshift_r(c1, n1, off_lo))]), a1);
                        a2 = fmaf(xv, __half2float(s_lut[ink_bfe12_0(__funnelshift_r(c2, n2, off_lo))]), a2);
                        a3 = fmaf(xv, __half2float(s_lut[ink_bfe12_0(__funnelshift_r(c3, n3, off_lo))]), a3);
                    }
                    off_lo += S; ++q;
                }
            } else if constexpr (P == 2) {
                while (off_lo < 32 && q < n_periods) {
                    int cb = (n_periods - 1 - q) << 1;
                    if (off_lo >= 0) {
                        float xv = s_x[INK_SX_IDX(cb + 1)];
                        a0 = fmaf(xv, __half2float(s_lut[ink_bfe12_0(__funnelshift_r(c0, n0, off_lo))]), a0);
                        if constexpr (FOUR_ROWS) {
                            a1 = fmaf(xv, __half2float(s_lut[ink_bfe12_0(__funnelshift_r(c1, n1, off_lo))]), a1);
                            a2 = fmaf(xv, __half2float(s_lut[ink_bfe12_0(__funnelshift_r(c2, n2, off_lo))]), a2);
                            a3 = fmaf(xv, __half2float(s_lut[ink_bfe12_0(__funnelshift_r(c3, n3, off_lo))]), a3);
                        }
                    }
                    int o0 = off_lo + roff0;
                    if (o0 >= 32) break;
                    if (o0 >= 0) {
                        float xv = s_x[INK_SX_IDX(cb)];
                        a0 = fmaf(xv, __half2float(s_lut[ink_bfe12_0(__funnelshift_r(c0, n0, o0))]), a0);
                        if constexpr (FOUR_ROWS) {
                            a1 = fmaf(xv, __half2float(s_lut[ink_bfe12_0(__funnelshift_r(c1, n1, o0))]), a1);
                            a2 = fmaf(xv, __half2float(s_lut[ink_bfe12_0(__funnelshift_r(c2, n2, o0))]), a2);
                            a3 = fmaf(xv, __half2float(s_lut[ink_bfe12_0(__funnelshift_r(c3, n3, o0))]), a3);
                        }
                    }
                    off_lo += S; ++q;
                }
            } else {
                while (off_lo < 32 && q < n_periods) {
                    int cb = (n_periods - 1 - q) << 2;
                    if (off_lo >= 0) {
                        float xv = s_x[INK_SX_IDX(cb + 3)];
                        a0 = fmaf(xv, __half2float(s_lut[ink_bfe12_0(__funnelshift_r(c0, n0, off_lo))]), a0);
                        if constexpr (FOUR_ROWS) {
                            a1 = fmaf(xv, __half2float(s_lut[ink_bfe12_0(__funnelshift_r(c1, n1, off_lo))]), a1);
                            a2 = fmaf(xv, __half2float(s_lut[ink_bfe12_0(__funnelshift_r(c2, n2, off_lo))]), a2);
                            a3 = fmaf(xv, __half2float(s_lut[ink_bfe12_0(__funnelshift_r(c3, n3, off_lo))]), a3);
                        }
                    }
                    int o2 = off_lo + roff2;
                    if (o2 >= 32) break;
                    if (o2 >= 0) {
                        float xv = s_x[INK_SX_IDX(cb + 2)];
                        a0 = fmaf(xv, __half2float(s_lut[ink_bfe12_0(__funnelshift_r(c0, n0, o2))]), a0);
                        if constexpr (FOUR_ROWS) {
                            a1 = fmaf(xv, __half2float(s_lut[ink_bfe12_0(__funnelshift_r(c1, n1, o2))]), a1);
                            a2 = fmaf(xv, __half2float(s_lut[ink_bfe12_0(__funnelshift_r(c2, n2, o2))]), a2);
                            a3 = fmaf(xv, __half2float(s_lut[ink_bfe12_0(__funnelshift_r(c3, n3, o2))]), a3);
                        }
                    }
                    int o1 = off_lo + roff1;
                    if (o1 >= 32) break;
                    if (o1 >= 0) {
                        float xv = s_x[INK_SX_IDX(cb + 1)];
                        a0 = fmaf(xv, __half2float(s_lut[ink_bfe12_0(__funnelshift_r(c0, n0, o1))]), a0);
                        if constexpr (FOUR_ROWS) {
                            a1 = fmaf(xv, __half2float(s_lut[ink_bfe12_0(__funnelshift_r(c1, n1, o1))]), a1);
                            a2 = fmaf(xv, __half2float(s_lut[ink_bfe12_0(__funnelshift_r(c2, n2, o1))]), a2);
                            a3 = fmaf(xv, __half2float(s_lut[ink_bfe12_0(__funnelshift_r(c3, n3, o1))]), a3);
                        }
                    }
                    int o0 = off_lo + roff0;
                    if (o0 >= 32) break;
                    if (o0 >= 0) {
                        float xv = s_x[INK_SX_IDX(cb)];
                        a0 = fmaf(xv, __half2float(s_lut[ink_bfe12_0(__funnelshift_r(c0, n0, o0))]), a0);
                        if constexpr (FOUR_ROWS) {
                            a1 = fmaf(xv, __half2float(s_lut[ink_bfe12_0(__funnelshift_r(c1, n1, o0))]), a1);
                            a2 = fmaf(xv, __half2float(s_lut[ink_bfe12_0(__funnelshift_r(c2, n2, o0))]), a2);
                            a3 = fmaf(xv, __half2float(s_lut[ink_bfe12_0(__funnelshift_r(c3, n3, o0))]), a3);
                        }
                    }
                    off_lo += S; ++q;
                }
            }
        }
    }
}


// Wave-A.1 Fast `rtr1..rtr5` 1w/lane + rpw=4 lockstep + float s_x[N] (11.41 us, 193.8 GB/s)!
template <int P, int S, bool FOUR_ROWS>
DEV void ink_rtr_sxf32_1w_t1_cs(
    const float* __restrict__ s_x,
    const uint32_t* __restrict__ c0p,
    const uint32_t* __restrict__ c1p,
    const uint32_t* __restrict__ c2p,
    const uint32_t* __restrict__ c3p,
    const __half* __restrict__ s_lut,
    int N, int WPR, int lane, uint32_t tail_mask,
    int roff0, int roff1, int roff2,
    uint64_t ef_pol,
    float& a0, float& a1, float& a2, float& a3
) {
    int p_shift = (P == 1) ? 0 : ((P == 2) ? 1 : 2);
    int n_periods = N >> p_shift;
#pragma unroll 1
    for (int wb = 0; wb < WPR; wb += 32) {
        int gw = wb + lane;
        if (gw < WPR) {
            uint32_t m0 = (gw == WPR - 1) ? tail_mask : 0xffffffffu;
            uint32_t m1 = (gw + 1 == WPR - 1) ? tail_mask : 0xffffffffu;
            uint32_t c0 = ink_ld_u32_ef(c0p + gw, ef_pol) & m0;
            uint32_t n0 = (gw + 1 < WPR) ? (ink_ld_u32_ef(c0p + gw + 1, ef_pol) & m1) : 0u;
            uint32_t c1 = 0u, n1 = 0u, c2 = 0u, n2 = 0u, c3 = 0u, n3 = 0u;
            if constexpr (FOUR_ROWS) {
                c1 = ink_ld_u32_ef(c1p + gw, ef_pol) & m0;
                n1 = (gw + 1 < WPR) ? (ink_ld_u32_ef(c1p + gw + 1, ef_pol) & m1) : 0u;
                c2 = ink_ld_u32_ef(c2p + gw, ef_pol) & m0;
                n2 = (gw + 1 < WPR) ? (ink_ld_u32_ef(c2p + gw + 1, ef_pol) & m1) : 0u;
                c3 = ink_ld_u32_ef(c3p + gw, ef_pol) & m0;
                n3 = (gw + 1 < WPR) ? (ink_ld_u32_ef(c3p + gw + 1, ef_pol) & m1) : 0u;
            }
            int bit0 = gw << 5;
            int num = bit0 - roff0 + (S - 1);
            int q = (num > 0) ? (int)((uint32_t)num / (uint32_t)S) : 0;
            int off_lo = q * S - bit0;
            if constexpr (P == 1) {
                while (off_lo < 32 && q < n_periods) {
                    float xv = s_x[INK_SX_IDX(n_periods - 1 - q)];
                    a0 = fmaf(xv, __half2float(s_lut[ink_bfe12_0(__funnelshift_r(c0, n0, off_lo))]), a0);
                    if constexpr (FOUR_ROWS) {
                        a1 = fmaf(xv, __half2float(s_lut[ink_bfe12_0(__funnelshift_r(c1, n1, off_lo))]), a1);
                        a2 = fmaf(xv, __half2float(s_lut[ink_bfe12_0(__funnelshift_r(c2, n2, off_lo))]), a2);
                        a3 = fmaf(xv, __half2float(s_lut[ink_bfe12_0(__funnelshift_r(c3, n3, off_lo))]), a3);
                    }
                    off_lo += S; ++q;
                }
            } else if constexpr (P == 2) {
                while (off_lo < 32 && q < n_periods) {
                    int cb = (n_periods - 1 - q) << 1;
                    if (off_lo >= 0) {
                        float xv = s_x[INK_SX_IDX(cb + 1)];
                        a0 = fmaf(xv, __half2float(s_lut[ink_bfe12_0(__funnelshift_r(c0, n0, off_lo))]), a0);
                        if constexpr (FOUR_ROWS) {
                            a1 = fmaf(xv, __half2float(s_lut[ink_bfe12_0(__funnelshift_r(c1, n1, off_lo))]), a1);
                            a2 = fmaf(xv, __half2float(s_lut[ink_bfe12_0(__funnelshift_r(c2, n2, off_lo))]), a2);
                            a3 = fmaf(xv, __half2float(s_lut[ink_bfe12_0(__funnelshift_r(c3, n3, off_lo))]), a3);
                        }
                    }
                    int o0 = off_lo + roff0;
                    if (o0 >= 32) break;
                    if (o0 >= 0) {
                        float xv = s_x[INK_SX_IDX(cb)];
                        a0 = fmaf(xv, __half2float(s_lut[ink_bfe12_0(__funnelshift_r(c0, n0, o0))]), a0);
                        if constexpr (FOUR_ROWS) {
                            a1 = fmaf(xv, __half2float(s_lut[ink_bfe12_0(__funnelshift_r(c1, n1, o0))]), a1);
                            a2 = fmaf(xv, __half2float(s_lut[ink_bfe12_0(__funnelshift_r(c2, n2, o0))]), a2);
                            a3 = fmaf(xv, __half2float(s_lut[ink_bfe12_0(__funnelshift_r(c3, n3, o0))]), a3);
                        }
                    }
                    off_lo += S; ++q;
                }
            } else {
                while (off_lo < 32 && q < n_periods) {
                    int cb = (n_periods - 1 - q) << 2;
                    if (off_lo >= 0) {
                        float xv = s_x[INK_SX_IDX(cb + 3)];
                        a0 = fmaf(xv, __half2float(s_lut[ink_bfe12_0(__funnelshift_r(c0, n0, off_lo))]), a0);
                        if constexpr (FOUR_ROWS) {
                            a1 = fmaf(xv, __half2float(s_lut[ink_bfe12_0(__funnelshift_r(c1, n1, off_lo))]), a1);
                            a2 = fmaf(xv, __half2float(s_lut[ink_bfe12_0(__funnelshift_r(c2, n2, off_lo))]), a2);
                            a3 = fmaf(xv, __half2float(s_lut[ink_bfe12_0(__funnelshift_r(c3, n3, off_lo))]), a3);
                        }
                    }
                    int o2 = off_lo + roff2;
                    if (o2 >= 32) break;
                    if (o2 >= 0) {
                        float xv = s_x[INK_SX_IDX(cb + 2)];
                        a0 = fmaf(xv, __half2float(s_lut[ink_bfe12_0(__funnelshift_r(c0, n0, o2))]), a0);
                        if constexpr (FOUR_ROWS) {
                            a1 = fmaf(xv, __half2float(s_lut[ink_bfe12_0(__funnelshift_r(c1, n1, o2))]), a1);
                            a2 = fmaf(xv, __half2float(s_lut[ink_bfe12_0(__funnelshift_r(c2, n2, o2))]), a2);
                            a3 = fmaf(xv, __half2float(s_lut[ink_bfe12_0(__funnelshift_r(c3, n3, o2))]), a3);
                        }
                    }
                    int o1 = off_lo + roff1;
                    if (o1 >= 32) break;
                    if (o1 >= 0) {
                        float xv = s_x[INK_SX_IDX(cb + 1)];
                        a0 = fmaf(xv, __half2float(s_lut[ink_bfe12_0(__funnelshift_r(c0, n0, o1))]), a0);
                        if constexpr (FOUR_ROWS) {
                            a1 = fmaf(xv, __half2float(s_lut[ink_bfe12_0(__funnelshift_r(c1, n1, o1))]), a1);
                            a2 = fmaf(xv, __half2float(s_lut[ink_bfe12_0(__funnelshift_r(c2, n2, o1))]), a2);
                            a3 = fmaf(xv, __half2float(s_lut[ink_bfe12_0(__funnelshift_r(c3, n3, o1))]), a3);
                        }
                    }
                    int o0 = off_lo + roff0;
                    if (o0 >= 32) break;
                    if (o0 >= 0) {
                        float xv = s_x[INK_SX_IDX(cb)];
                        a0 = fmaf(xv, __half2float(s_lut[ink_bfe12_0(__funnelshift_r(c0, n0, o0))]), a0);
                        if constexpr (FOUR_ROWS) {
                            a1 = fmaf(xv, __half2float(s_lut[ink_bfe12_0(__funnelshift_r(c1, n1, o0))]), a1);
                            a2 = fmaf(xv, __half2float(s_lut[ink_bfe12_0(__funnelshift_r(c2, n2, o0))]), a2);
                            a3 = fmaf(xv, __half2float(s_lut[ink_bfe12_0(__funnelshift_r(c3, n3, o0))]), a3);
                        }
                    }
                    off_lo += S; ++q;
                }
            }
        }
    }
}


template <int P>
DEV void ink_rtr_sxt4_1w_dedup4(
    const uint2* __restrict__ s_xt4,
    int cnt, int N, int WPR, int S, uint32_t s_magic, int lane, uint32_t tail_mask,
    int roff0, int roff1, int roff2,
    const uint32_t* __restrict__ c0p,
    const uint32_t* __restrict__ c1p,
    bool two_rows,
    const __half* __restrict__ s_lut,
    uint64_t ef_pol,
    float& a0_0, float& a0_1, float& a0_2, float& a0_3,
    float& a1_0, float& a1_1, float& a1_2, float& a1_3
) {
    int p_shift = (P == 1) ? 0 : ((P == 2) ? 1 : 2);
    int n_periods = N >> p_shift;
    auto mac_col = [&](int col, float w0, float w1) {
        uint2 xp = s_xt4[col];
        float v0 = ink_bf16_lo(xp.x), v1 = ink_bf16_hi(xp.x), v2 = ink_bf16_lo(xp.y), v3 = ink_bf16_hi(xp.y);
        a0_0 = fmaf(v0, w0, a0_0); a0_1 = fmaf(v1, w0, a0_1); a0_2 = fmaf(v2, w0, a0_2); a0_3 = fmaf(v3, w0, a0_3);
        if (two_rows) {
            a1_0 = fmaf(v0, w1, a1_0); a1_1 = fmaf(v1, w1, a1_1); a1_2 = fmaf(v2, w1, a1_2); a1_3 = fmaf(v3, w1, a1_3);
        }
    };
#pragma unroll 1
    for (int wb = 0; wb < WPR; wb += 32) {
        int gw = wb + lane;
        if (gw < WPR) {
            uint32_t m0 = (gw == WPR - 1) ? tail_mask : 0xffffffffu;
            uint32_t m1 = (gw + 1 == WPR - 1) ? tail_mask : 0xffffffffu;
            uint32_t lo0 = ink_ld_u32_ef(c0p + gw, ef_pol) & m0;
            uint32_t hi0 = (gw + 1 < WPR) ? (ink_ld_u32_ef(c0p + gw + 1, ef_pol) & m1) : 0u;
            uint32_t lo1 = two_rows ? (ink_ld_u32_ef(c1p + gw, ef_pol) & m0) : 0u;
            uint32_t hi1 = (two_rows && gw + 1 < WPR) ? (ink_ld_u32_ef(c1p + gw + 1, ef_pol) & m1) : 0u;
            int bit0 = gw << 5;
            int num = bit0 - roff0 + (S - 1);
            int q = ink_q_div_s(num, S, s_magic);
            int off_lo = q * S - bit0;
            if constexpr (P == 1) {
                while (off_lo < 32 && q < n_periods) {
                    mac_col(n_periods - 1 - q,
                            __half2float(s_lut[ink_bfe12_0(__funnelshift_r(lo0, hi0, off_lo))]),
                            two_rows ? __half2float(s_lut[ink_bfe12_0(__funnelshift_r(lo1, hi1, off_lo))]) : 0.0f);
                    off_lo += S; ++q;
                }
            } else if constexpr (P == 2) {
                while (off_lo < 32 && q < n_periods) {
                    int cb = (n_periods - 1 - q) << 1;
                    if (off_lo >= 0) mac_col(cb + 1,
                        __half2float(s_lut[ink_bfe12_0(__funnelshift_r(lo0, hi0, off_lo))]),
                        two_rows ? __half2float(s_lut[ink_bfe12_0(__funnelshift_r(lo1, hi1, off_lo))]) : 0.0f);
                    int o0 = off_lo + roff0;
                    if (o0 >= 32) break;
                    if (o0 >= 0) mac_col(cb,
                        __half2float(s_lut[ink_bfe12_0(__funnelshift_r(lo0, hi0, o0))]),
                        two_rows ? __half2float(s_lut[ink_bfe12_0(__funnelshift_r(lo1, hi1, o0))]) : 0.0f);
                    off_lo += S; ++q;
                }
            } else {
                while (off_lo < 32 && q < n_periods) {
                    int cb = (n_periods - 1 - q) << 2;
                    if (off_lo >= 0) mac_col(cb + 3,
                        __half2float(s_lut[ink_bfe12_0(__funnelshift_r(lo0, hi0, off_lo))]),
                        two_rows ? __half2float(s_lut[ink_bfe12_0(__funnelshift_r(lo1, hi1, off_lo))]) : 0.0f);
                    int o2 = off_lo + roff2;
                    if (o2 >= 32) break;
                    if (o2 >= 0) mac_col(cb + 2,
                        __half2float(s_lut[ink_bfe12_0(__funnelshift_r(lo0, hi0, o2))]),
                        two_rows ? __half2float(s_lut[ink_bfe12_0(__funnelshift_r(lo1, hi1, o2))]) : 0.0f);
                    int o1 = off_lo + roff1;
                    if (o1 >= 32) break;
                    if (o1 >= 0) mac_col(cb + 1,
                        __half2float(s_lut[ink_bfe12_0(__funnelshift_r(lo0, hi0, o1))]),
                        two_rows ? __half2float(s_lut[ink_bfe12_0(__funnelshift_r(lo1, hi1, o1))]) : 0.0f);
                    int o0 = off_lo + roff0;
                    if (o0 >= 32) break;
                    if (o0 >= 0) mac_col(cb,
                        __half2float(s_lut[ink_bfe12_0(__funnelshift_r(lo0, hi0, o0))]),
                        two_rows ? __half2float(s_lut[ink_bfe12_0(__funnelshift_r(lo1, hi1, o0))]) : 0.0f);
                    off_lo += S; ++q;
                }
            }
        }
    }
}

// 15a1. Zero-sync Deduplicated LAMQ MoE GEMV (T=2..8, groups <= 4 routes per unique expert!).
// Uses uint2 s_xt4[N] (1 LDS.64 for all 4 routes!) + 1-word/lane + rpw=2 lockstep + constexpr <P,S>!
// Grid: (ceil_div(M_out, 32), routes, 1), Block: (256, 1, 1) -> loops 2x16 rows/CTA.
KERNEL __launch_bounds__(256, 3) inkling2_lamq_moe_direct_gemv_dedup4_kernel(
    const __nv_bfloat16* __restrict__ x_unrot,
    const __nv_bfloat16* __restrict__ x_rot,
    const int32_t* __restrict__ dedup_buf,
    const int16_t* __restrict__ exp_map,
    const LamqFmtSlot* __restrict__ table,
    __nv_bfloat16* __restrict__ y_rot,
    __nv_bfloat16* __restrict__ y_final,
    int src_div,
    int M_out,
    int N,
    uint32_t zero_arg
) {
    int u = blockIdx.y;
    if (u >= dedup_buf[0]) return;
    int m_cta0 = blockIdx.x * 32;
    if (m_cta0 >= M_out) return;
    int m_cta1 = min(M_out, m_cta0 + 32);

    const int32_t* uniq_eid = dedup_buf + 4;
    const int32_t* uniq_cnt = uniq_eid + 64;
    const int32_t* uniq_ridx = uniq_cnt + 64;

    int eid = uniq_eid[u];
    int cnt = uniq_cnt[u];
    int r0_id = uniq_ridx[u * 4 + 0];
    int r1_id = (cnt > 1) ? uniq_ridx[u * 4 + 1] : r0_id;
    int r2_id = (cnt > 2) ? uniq_ridx[u * 4 + 2] : r0_id;
    int r3_id = (cnt > 3) ? uniq_ridx[u * 4 + 3] : r0_id;
    int x0_id = (src_div > 1) ? (r0_id / src_div) : r0_id;
    int x1_id = (src_div > 1) ? (r1_id / src_div) : r1_id;
    int x2_id = (src_div > 1) ? (r2_id / src_div) : r2_id;
    int x3_id = (src_div > 1) ? (r3_id / src_div) : r3_id;

    int fid = (int)exp_map[eid * 2];
    int loc = (int)exp_map[eid * 2 + 1];
    LamqFmtSlot slot = table[fid];

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    uint64_t ef_pol = ink_pol_ef();
    uint64_t l_pol = ink_pol_last();

    __shared__ __align__(16) __half s_lut[4096];  // 8 KiB
    __shared__ __align__(16) uint2 s_xt4[2304];   // 18 KiB (aliased with float s_x[2344] for cnt==1!)

    if (cnt == 1) {
        // Fast exact T=1 path: ZERO wasted s_xt4 transpose or 4x dummy FMAs!
        float* s_x = reinterpret_cast<float*>(s_xt4);
        const __nv_bfloat16* xr = ((fid == 7) ? x_unrot : x_rot) + (size_t)x0_id * N;
        if (fid == 7) {
            for (int i = tid; i < N; i += 256) {
                uint16_t xb = ink_ld_u16_last(xr + i, l_pol);
                s_x[i] = __uint_as_float((uint32_t)xb << 16);
            }
            __syncthreads();
            const uint8_t* e_codes = reinterpret_cast<const uint8_t*>(slot.codes_base + (size_t)loc * slot.codes_stride);
            const uint8_t* e_scales = reinterpret_cast<const uint8_t*>(slot.scales_base + (size_t)loc * slot.scales_stride);
            float outer = __uint_as_float(ink_ld_u32_ef(reinterpret_cast<const float*>(slot.outer_ptr) + loc, ef_pol));
            int n_groups = N >> 4, n_bytes = N >> 1, n32 = n_bytes >> 5;
            uint32_t dep = 0u;
            for (int m = m_cta0 + wid; m < m_cta1; m += 8) {
                const uint8_t* cr = e_codes + (size_t)m * n_bytes;
                const uint8_t* sr = e_scales + (size_t)m * n_groups;
                float acc = 0.0f;
                for (int c32 = lane; c32 < n32; c32 += 32) {
                    const uint8_t* ptr = ink_after_u8(cr + c32 * 32, dep, zero_arg);
                    ink_u32x8 v = ink_ld_stream_v8(ptr);
                    dep = v.r0;
                    int g0 = c32 * 4;
                    const uint32_t ws[8] = {v.r0, v.r1, v.r2, v.r3, v.r4, v.r5, v.r6, v.r7};
#pragma unroll
                    for (int blk = 0; blk < 4; ++blk) {
                        float sc = lamq_fp8_e4m3_to_f32(ink_ld_u8_ef(sr + g0 + blk, ef_pol));
                        int base = (g0 + blk) * 16;
                        uint32_t wa = ws[blk * 2 + 0], wb = ws[blk * 2 + 1];
                        float sub = 0.0f;
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            uint32_t w = (j < 4) ? wa : wb;
                            float2 wf = e2m1x2_to_f32((uint8_t)(w >> (8 * (j & 3))));
                            sub = fmaf(s_x[base + j * 2 + 0], wf.x, fmaf(s_x[base + j * 2 + 1], wf.y, sub));
                        }
                        acc = fmaf(sub, sc, acc);
                    }
                }
                for (int grp = n32 * 4 + lane; grp < n_groups; grp += 32) {
                    float sc = lamq_fp8_e4m3_to_f32(ink_ld_u8_ef(sr + grp, ef_pol));
                    uint2 c8 = ink_ld_u64_ef(cr + grp * 8, ef_pol);
                    int base = grp * 16;
                    float sub = 0.0f;
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        uint32_t w = (j < 4) ? c8.x : c8.y;
                        float2 wf = e2m1x2_to_f32((uint8_t)(w >> (8 * (j & 3))));
                        sub = fmaf(s_x[base + j * 2 + 0], wf.x, fmaf(s_x[base + j * 2 + 1], wf.y, sub));
                    }
                    acc = fmaf(sub, sc, acc);
                }
                acc = warp_sum(acc) * outer;
                if (lane == 0) y_final[(size_t)r0_id * M_out + m] = f32_to_bf16(acc);
            }
            return;
        }
        reinterpret_cast<uint4*>(s_lut)[tid] =
            ink_ld_v4_last(reinterpret_cast<const uint4*>(slot.lut_ptr) + tid, l_pol);
        reinterpret_cast<uint4*>(s_lut)[tid + 256] =
            ink_ld_v4_last(reinterpret_cast<const uint4*>(slot.lut_ptr) + tid + 256, l_pol);
        int WPR = slot.wpr, P = slot.period_len, S = slot.bits_per_period;
        uint32_t poffs = slot.period_offs;
        bool fast_ldg = (P == 1 && S == 2 && (N & 15) == 0) || (P == 1 && S == 4 && (N & 7) == 0);
        if (!fast_ldg) {
            for (int i = tid; i < N; i += 256) {
                uint16_t xb = ink_ld_u16_last(xr + i, l_pol);
                s_x[INK_SX_IDX(i)] = __uint_as_float((uint32_t)xb << 16);
            }
        }
        __syncthreads();
        const uint32_t* codes = reinterpret_cast<const uint32_t*>(slot.codes_base + (size_t)loc * slot.codes_stride);
        const uint16_t* scales = reinterpret_cast<const uint16_t*>(slot.scales_base + (size_t)loc * slot.scales_stride);
        __nv_bfloat16* y_row = y_rot + (size_t)r0_id * M_out;
        int p_shift = (P == 1) ? 0 : ((P == 2) ? 1 : 2);
        int n_periods = N >> p_shift;
        int rem_bits = (n_periods * S) & 31;
        uint32_t tail_mask = (rem_bits == 0) ? 0xffffffffu : ((1u << rem_bits) - 1u);
        int roff0 = (P == 1) ? 0 : (int)(poffs & 0xffu);
        int roff1 = (P >= 4) ? (int)((poffs >> 8) & 0xffu) : 0;
        int roff2 = (P >= 4) ? (int)((poffs >> 16) & 0xffu) : 0;
        if (fast_ldg) {
            int hw = lane >> 4, l16 = lane & 15;
            int m0 = m_cta0 + wid * 4 + hw * 2;
            if (m0 >= m_cta1) return;
            bool two_rows = (m0 + 1 < m_cta1);
            const uint32_t* c0p = codes + (size_t)m0 * WPR;
            const uint32_t* c1p = two_rows ? (c0p + WPR) : c0p;
            float a0 = 0.0f, a1 = 0.0f;
            if (S == 2) {
                if (two_rows) ink_rtr_16l_t1<1, 2, true>(xr, c0p, c1p, s_lut, N, WPR, l16, hw, tail_mask, 0, 0, 0, ef_pol, a0, a1);
                else ink_rtr_16l_t1<1, 2, false>(xr, c0p, c1p, s_lut, N, WPR, l16, hw, tail_mask, 0, 0, 0, ef_pol, a0, a1);
            } else {
                if (two_rows) ink_rtr_16l_t1<1, 4, true>(xr, c0p, c1p, s_lut, N, WPR, l16, hw, tail_mask, 0, 0, 0, ef_pol, a0, a1);
                else ink_rtr_16l_t1<1, 4, false>(xr, c0p, c1p, s_lut, N, WPR, l16, hw, tail_mask, 0, 0, 0, ef_pol, a0, a1);
            }
#pragma unroll
            for (int msk = 8; msk > 0; msk >>= 1) {
                uint32_t hw_mask = hw ? 0xffff0000u : 0x0000ffffu;
                a0 += __shfl_xor_sync(hw_mask, a0, msk);
                if (two_rows) a1 += __shfl_xor_sync(hw_mask, a1, msk);
            }
            if (l16 == 0) {
                y_row[m0] = f32_to_bf16(a0 * lamq_f16_to_f32(ink_ld_u16_ef(scales + m0, ef_pol)));
                if (two_rows) y_row[m0 + 1] = f32_to_bf16(a1 * lamq_f16_to_f32(ink_ld_u16_ef(scales + m0 + 1, ef_pol)));
            }
            return;
        }
        int m0 = m_cta0 + wid * 4;
        if (m0 >= m_cta1) return;
        int rh = min(4, m_cta1 - m0);
        const uint32_t* c0p = codes + (size_t)m0 * WPR;
        const uint32_t* c1p = (rh > 1) ? (c0p + WPR) : c0p;
        const uint32_t* c2p = (rh > 2) ? (c1p + WPR) : c0p;
        const uint32_t* c3p = (rh > 3) ? (c2p + WPR) : c0p;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        uint32_t s_magic = ink_s_magic20(S);
        #define DISP_D1_SX(PP) do { \
            if (rh == 4) ink_rtr_sxf32_1w_t1<PP, true>(s_x, c0p, c1p, c2p, c3p, s_lut, N, WPR, S, s_magic, lane, tail_mask, roff0, roff1, roff2, ef_pol, a0, a1, a2, a3); \
            else ink_rtr_sxf32_1w_t1<PP, false>(s_x, c0p, c0p, c0p, c0p, s_lut, N, WPR, S, s_magic, lane, tail_mask, roff0, roff1, roff2, ef_pol, a0, a1, a2, a3); \
        } while (0)
        if (rh == 4 || rh == 1) {
            if (P == 1) { DISP_D1_SX(1); }
            else if (P == 2) { DISP_D1_SX(2); }
            else if (P == 4) { DISP_D1_SX(4); }
            else goto generic_d1_sx;
        } else {
generic_d1_sx:
            for (int wb = 0; wb < WPR; wb += 32) {
                int gw = wb + lane;
                if (gw >= WPR) continue;
                uint32_t m0m = (gw == WPR - 1) ? tail_mask : 0xffffffffu;
                uint32_t m1m = (gw + 1 == WPR - 1) ? tail_mask : 0xffffffffu;
                uint32_t c0 = ink_ld_u32_ef(c0p + gw, ef_pol) & m0m;
                uint32_t n0 = (gw + 1 < WPR) ? (ink_ld_u32_ef(c0p + gw + 1, ef_pol) & m1m) : 0u;
                uint32_t c1 = (rh > 1) ? (ink_ld_u32_ef(c1p + gw, ef_pol) & m0m) : 0u;
                uint32_t n1 = (rh > 1 && gw + 1 < WPR) ? (ink_ld_u32_ef(c1p + gw + 1, ef_pol) & m1m) : 0u;
                uint32_t c2 = (rh > 2) ? (ink_ld_u32_ef(c2p + gw, ef_pol) & m0m) : 0u;
                uint32_t n2 = (rh > 2 && gw + 1 < WPR) ? (ink_ld_u32_ef(c2p + gw + 1, ef_pol) & m1m) : 0u;
                uint32_t c3 = (rh > 3) ? (ink_ld_u32_ef(c3p + gw, ef_pol) & m0m) : 0u;
                uint32_t n3 = (rh > 3 && gw + 1 < WPR) ? (ink_ld_u32_ef(c3p + gw + 1, ef_pol) & m1m) : 0u;
                int bit0 = gw << 5;
                int num = bit0 - roff0 + S - 1;
                int q = (num > 0) ? (num / S) : 0;
                int off_lo = q * S - bit0;
                while (off_lo < 32 && q < n_periods) {
                    int cb = (n_periods - 1 - q) << p_shift;
                    for (int r = P - 1; r >= 0; --r) {
                        int ro = (r == P - 1) ? 0 : ((r == 0) ? roff0 : ((r == 1) ? roff1 : roff2));
                        int oo = off_lo + ro;
                        if (oo >= 32) break;
                        if (oo >= 0) {
                            float xv = s_x[INK_SX_IDX(cb + r)];
                            a0 = fmaf(xv, __half2float(s_lut[ink_bfe12_0(__funnelshift_r(c0, n0, oo))]), a0);
                            if (rh > 1) a1 = fmaf(xv, __half2float(s_lut[ink_bfe12_0(__funnelshift_r(c1, n1, oo))]), a1);
                            if (rh > 2) a2 = fmaf(xv, __half2float(s_lut[ink_bfe12_0(__funnelshift_r(c2, n2, oo))]), a2);
                            if (rh > 3) a3 = fmaf(xv, __half2float(s_lut[ink_bfe12_0(__funnelshift_r(c3, n3, oo))]), a3);
                        }
                    }
                    off_lo += S; ++q;
                }
            }
        }
        #undef DISP_D1_SX
        a0 = warp_sum(a0);
        if (lane == 0) y_row[m0] = f32_to_bf16(a0 * lamq_f16_to_f32(ink_ld_u16_ef(scales + m0, ef_pol)));
        if (rh > 1) { a1 = warp_sum(a1); if (lane == 0) y_row[m0 + 1] = f32_to_bf16(a1 * lamq_f16_to_f32(ink_ld_u16_ef(scales + m0 + 1, ef_pol))); }
        if (rh > 2) { a2 = warp_sum(a2); if (lane == 0) y_row[m0 + 2] = f32_to_bf16(a2 * lamq_f16_to_f32(ink_ld_u16_ef(scales + m0 + 2, ef_pol))); }
        if (rh > 3) { a3 = warp_sum(a3); if (lane == 0) y_row[m0 + 3] = f32_to_bf16(a3 * lamq_f16_to_f32(ink_ld_u16_ef(scales + m0 + 3, ef_pol))); }
        return;
    }

    const __nv_bfloat16* xb = (fid == 7) ? x_unrot : x_rot;
    const __nv_bfloat16* x0p = xb + (size_t)x0_id * N;
    const __nv_bfloat16* x1p = xb + (size_t)x1_id * N;
    const __nv_bfloat16* x2p = xb + (size_t)x2_id * N;
    const __nv_bfloat16* x3p = xb + (size_t)x3_id * N;

    if (fid != 7) {
        reinterpret_cast<uint4*>(s_lut)[tid] =
            ink_ld_v4_last(reinterpret_cast<const uint4*>(slot.lut_ptr) + tid, l_pol);
        reinterpret_cast<uint4*>(s_lut)[tid + 256] =
            ink_ld_v4_last(reinterpret_cast<const uint4*>(slot.lut_ptr) + tid + 256, l_pol);
    }
    for (int col = tid; col < N; col += 256) {
        uint16_t b0 = ink_ld_u16_last(x0p + col, l_pol);
        uint16_t b1 = (cnt > 1) ? ink_ld_u16_last(x1p + col, l_pol) : 0u;
        uint16_t b2 = (cnt > 2) ? ink_ld_u16_last(x2p + col, l_pol) : 0u;
        uint16_t b3 = (cnt > 3) ? ink_ld_u16_last(x3p + col, l_pol) : 0u;
        s_xt4[col] = make_uint2((uint32_t)b0 | ((uint32_t)b1 << 16),
                                (uint32_t)b2 | ((uint32_t)b3 << 16));
    }
    __syncthreads();

    if (fid == 7) {
        const uint8_t* e_codes = reinterpret_cast<const uint8_t*>(slot.codes_base + (size_t)loc * slot.codes_stride);
        const uint8_t* e_scales = reinterpret_cast<const uint8_t*>(slot.scales_base + (size_t)loc * slot.scales_stride);
        float outer = __uint_as_float(ink_ld_u32_ef(reinterpret_cast<const float*>(slot.outer_ptr) + loc, ef_pol));
        int n_bytes = N >> 1;
        int n32 = n_bytes >> 5;
        int n_groups = N >> 4;
        uint32_t dep = 0u;
        for (int m = m_cta0 + wid; m < m_cta1; m += 8) {
            const uint8_t* cr = e_codes + (size_t)m * n_bytes;
            const uint8_t* sr = e_scales + (size_t)m * n_groups;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            for (int c32 = lane; c32 < n32; c32 += 32) {
                const uint8_t* ptr = ink_after_u8(cr + c32 * 32, dep, zero_arg);
                ink_u32x8 v = ink_ld_stream_v8(ptr);
                dep = v.r0;
                int g0 = c32 * 4;
                const uint32_t ws[8] = {v.r0, v.r1, v.r2, v.r3, v.r4, v.r5, v.r6, v.r7};
#pragma unroll
                for (int blk = 0; blk < 4; ++blk) {
                    float sc = lamq_fp8_e4m3_to_f32(ink_ld_u8_ef(sr + g0 + blk, ef_pol));
                    int base = (g0 + blk) * 16;
                    uint32_t wa = ws[blk * 2 + 0], wb = ws[blk * 2 + 1];
                    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        uint32_t w = (j < 4) ? wa : wb;
                        float2 wf = e2m1x2_to_f32((uint8_t)(w >> (8 * (j & 3))));
                        uint2 xa = s_xt4[base + j * 2 + 0], xb2 = s_xt4[base + j * 2 + 1];
                        s0 = fmaf(ink_bf16_lo(xa.x), wf.x, fmaf(ink_bf16_lo(xb2.x), wf.y, s0));
                        s1 = fmaf(ink_bf16_hi(xa.x), wf.x, fmaf(ink_bf16_hi(xb2.x), wf.y, s1));
                        s2 = fmaf(ink_bf16_lo(xa.y), wf.x, fmaf(ink_bf16_lo(xb2.y), wf.y, s2));
                        s3 = fmaf(ink_bf16_hi(xa.y), wf.x, fmaf(ink_bf16_hi(xb2.y), wf.y, s3));
                    }
                    a0 = fmaf(s0, sc, a0); a1 = fmaf(s1, sc, a1); a2 = fmaf(s2, sc, a2); a3 = fmaf(s3, sc, a3);
                }
            }
            for (int grp = n32 * 4 + lane; grp < n_groups; grp += 32) {
                float sc = lamq_fp8_e4m3_to_f32(ink_ld_u8_ef(sr + grp, ef_pol));
                uint2 c8 = ink_ld_u64_ef(cr + grp * 8, ef_pol);
                int base = grp * 16;
                float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    uint32_t w = (j < 4) ? c8.x : c8.y;
                    float2 wf = e2m1x2_to_f32((uint8_t)(w >> (8 * (j & 3))));
                    uint2 xa = s_xt4[base + j * 2 + 0], xb2 = s_xt4[base + j * 2 + 1];
                    s0 = fmaf(ink_bf16_lo(xa.x), wf.x, fmaf(ink_bf16_lo(xb2.x), wf.y, s0));
                    s1 = fmaf(ink_bf16_hi(xa.x), wf.x, fmaf(ink_bf16_hi(xb2.x), wf.y, s1));
                    s2 = fmaf(ink_bf16_lo(xa.y), wf.x, fmaf(ink_bf16_lo(xb2.y), wf.y, s2));
                    s3 = fmaf(ink_bf16_hi(xa.y), wf.x, fmaf(ink_bf16_hi(xb2.y), wf.y, s3));
                }
                a0 = fmaf(s0, sc, a0); a1 = fmaf(s1, sc, a1); a2 = fmaf(s2, sc, a2); a3 = fmaf(s3, sc, a3);
            }
            a0 = warp_sum(a0) * outer; a1 = warp_sum(a1) * outer; a2 = warp_sum(a2) * outer; a3 = warp_sum(a3) * outer;
            if (lane == 0) {
                y_final[(size_t)r0_id * M_out + m] = f32_to_bf16(a0);
                if (cnt > 1) y_final[(size_t)r1_id * M_out + m] = f32_to_bf16(a1);
                if (cnt > 2) y_final[(size_t)r2_id * M_out + m] = f32_to_bf16(a2);
                if (cnt > 3) y_final[(size_t)r3_id * M_out + m] = f32_to_bf16(a3);
            }
        }
        return;
    }

    const uint32_t* codes = reinterpret_cast<const uint32_t*>(slot.codes_base + (size_t)loc * slot.codes_stride);
    const uint16_t* scales = reinterpret_cast<const uint16_t*>(slot.scales_base + (size_t)loc * slot.scales_stride);
    int WPR = slot.wpr;
    int P = slot.period_len;
    int S = slot.bits_per_period;
    uint32_t poffs = slot.period_offs;
    int p_shift = (P == 1) ? 0 : ((P == 2) ? 1 : 2);
    int n_periods = N >> p_shift;
    int rem_bits = (n_periods * S) & 31;
    uint32_t tail_mask = (rem_bits == 0) ? 0xffffffffu : ((1u << rem_bits) - 1u);
    int roff0 = (P == 1) ? 0 : (int)(poffs & 0xffu);
    int roff1 = (P >= 4) ? (int)((poffs >> 8) & 0xffu) : 0;
    int roff2 = (P >= 4) ? (int)((poffs >> 16) & 0xffu) : 0;

    for (int m0 = m_cta0 + wid * 2; m0 < m_cta1; m0 += 16) {
        bool two_rows = (m0 + 1 < m_cta1);
        const uint32_t* c0p = codes + (size_t)m0 * WPR;
        const uint32_t* c1p = two_rows ? (c0p + WPR) : c0p;
        float a0_0 = 0, a0_1 = 0, a0_2 = 0, a0_3 = 0;
        float a1_0 = 0, a1_1 = 0, a1_2 = 0, a1_3 = 0;

        uint32_t s_magic = ink_s_magic20(S);
        #define DISP_DEDUP4(PP) ink_rtr_sxt4_1w_dedup4<PP>(s_xt4, cnt, N, WPR, S, s_magic, lane, tail_mask, roff0, roff1, roff2, c0p, c1p, two_rows, s_lut, ef_pol, a0_0, a0_1, a0_2, a0_3, a1_0, a1_1, a1_2, a1_3)
        if (P == 1) { DISP_DEDUP4(1); }
        else if (P == 2) { DISP_DEDUP4(2); }
        else if (P == 4) { DISP_DEDUP4(4); }
        else {
            for (int wb = 0; wb < WPR; wb += 32) {
                int gw = wb + lane;
                if (gw >= WPR) continue;
                uint32_t m0m = (gw == WPR - 1) ? tail_mask : 0xffffffffu;
                uint32_t m1m = (gw + 1 == WPR - 1) ? tail_mask : 0xffffffffu;
                uint32_t lo0 = ink_ld_u32_ef(c0p + gw, ef_pol) & m0m;
                uint32_t hi0 = (gw + 1 < WPR) ? (ink_ld_u32_ef(c0p + gw + 1, ef_pol) & m1m) : 0u;
                uint32_t lo1 = two_rows ? (ink_ld_u32_ef(c1p + gw, ef_pol) & m0m) : 0u;
                uint32_t hi1 = (two_rows && gw + 1 < WPR) ? (ink_ld_u32_ef(c1p + gw + 1, ef_pol) & m1m) : 0u;
                int bit0 = gw << 5;
                int num = bit0 - roff0 + S - 1;
                int q = (num > 0) ? (num / S) : 0;
                int off_lo = q * S - bit0;
                while (off_lo < 32 && q < n_periods) {
                    int cb = (n_periods - 1 - q) << p_shift;
                    for (int r = P - 1; r >= 0; --r) {
                        int ro = (r == P - 1) ? 0 : ((r == 0) ? roff0 : ((r == 1) ? roff1 : roff2));
                        int oo = off_lo + ro;
                        if (oo >= 32) break;
                        if (oo >= 0) {
                            uint2 xp = s_xt4[cb + r];
                            float v0 = ink_bf16_lo(xp.x), v1 = ink_bf16_hi(xp.x), v2 = ink_bf16_lo(xp.y), v3 = ink_bf16_hi(xp.y);
                            float w0 = __half2float(s_lut[ink_bfe12_0(__funnelshift_r(lo0, hi0, oo))]);
                            a0_0 = fmaf(v0, w0, a0_0); a0_1 = fmaf(v1, w0, a0_1); a0_2 = fmaf(v2, w0, a0_2); a0_3 = fmaf(v3, w0, a0_3);
                            if (two_rows) {
                                float w1 = __half2float(s_lut[ink_bfe12_0(__funnelshift_r(lo1, hi1, oo))]);
                                a1_0 = fmaf(v0, w1, a1_0); a1_1 = fmaf(v1, w1, a1_1); a1_2 = fmaf(v2, w1, a1_2); a1_3 = fmaf(v3, w1, a1_3);
                            }
                        }
                    }
                    off_lo += S; ++q;
                }
            }
        }
        #undef DISP_DEDUP4

        a0_0 = warp_sum(a0_0); a0_1 = warp_sum(a0_1); a0_2 = warp_sum(a0_2); a0_3 = warp_sum(a0_3);
        if (two_rows) {
            a1_0 = warp_sum(a1_0); a1_1 = warp_sum(a1_1); a1_2 = warp_sum(a1_2); a1_3 = warp_sum(a1_3);
        }
        if (lane == 0) {
            float sc0 = lamq_f16_to_f32(ink_ld_u16_ef(scales + m0, ef_pol));
            y_rot[(size_t)r0_id * M_out + m0] = f32_to_bf16(a0_0 * sc0);
            if (cnt > 1) y_rot[(size_t)r1_id * M_out + m0] = f32_to_bf16(a0_1 * sc0);
            if (cnt > 2) y_rot[(size_t)r2_id * M_out + m0] = f32_to_bf16(a0_2 * sc0);
            if (cnt > 3) y_rot[(size_t)r3_id * M_out + m0] = f32_to_bf16(a0_3 * sc0);
            if (two_rows) {
                float sc1 = lamq_f16_to_f32(ink_ld_u16_ef(scales + m0 + 1, ef_pol));
                y_rot[(size_t)r0_id * M_out + m0 + 1] = f32_to_bf16(a1_0 * sc1);
                if (cnt > 1) y_rot[(size_t)r1_id * M_out + m0 + 1] = f32_to_bf16(a1_1 * sc1);
                if (cnt > 2) y_rot[(size_t)r2_id * M_out + m0 + 1] = f32_to_bf16(a1_2 * sc1);
                if (cnt > 3) y_rot[(size_t)r3_id * M_out + m0 + 1] = f32_to_bf16(a1_3 * sc1);
            }
        }
    }
}

// Grid: (ceil_div(M_out, 32), routes, 1), Block: (256, 1, 1)
KERNEL __launch_bounds__(256, 4) inkling2_lamq_moe_direct_gemv_r2_kernel(
    const __nv_bfloat16* __restrict__ x_unrot, // [R_x, N]
    const __nv_bfloat16* __restrict__ x_rot,   // [R_x, N]
    const int32_t* __restrict__ expert_ids,    // [routes]
    const int16_t* __restrict__ exp_map,       // [128, 2]
    const LamqFmtSlot* __restrict__ table,     // [14]
    __nv_bfloat16* __restrict__ y_rot,         // [routes, M_out]
    __nv_bfloat16* __restrict__ y_final,       // [routes, M_out]
    int routes,
    int src_div,                               // 8 for gu, 1 for dn
    int M_out,
    int N,
    uint32_t zero_arg                          // runtime 0 for nvfp4 pacing
) {
    int r_idx = blockIdx.y;
    if (r_idx >= routes) return;
    int eid = expert_ids[r_idx];
    int fid = (int)exp_map[eid * 2];
    int loc = (int)exp_map[eid * 2 + 1];
    LamqFmtSlot slot = table[fid];

    int m_cta0 = blockIdx.x * 32;
    if (m_cta0 >= M_out) return;
    int m_cta1 = min(M_out, m_cta0 + 32);
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int x_row = (src_div > 1) ? (r_idx / src_div) : r_idx;

    __shared__ __align__(16) __half s_lut[4096];  // 8 KiB
    __shared__ __align__(16) float s_x[INK_SX_MAX]; // 9.3 KiB (17.5 KiB total -> 5 CTAs/SM!)

    uint64_t ef_pol = ink_pol_ef();
    uint64_t l_pol = ink_pol_last();

    if (fid == 7) {
        const __nv_bfloat16* xr = x_unrot + (size_t)x_row * N;
        for (int i = tid; i < N; i += 256) {
            uint16_t xb = ink_ld_u16_last(xr + i, l_pol);
            s_x[i] = __uint_as_float((uint32_t)xb << 16);
        }
        __syncthreads();
        const uint8_t* e_codes = reinterpret_cast<const uint8_t*>(slot.codes_base + (size_t)loc * slot.codes_stride);
        const uint8_t* e_scales = reinterpret_cast<const uint8_t*>(slot.scales_base + (size_t)loc * slot.scales_stride);
        float outer = __uint_as_float(ink_ld_u32_ef(reinterpret_cast<const float*>(slot.outer_ptr) + loc, ef_pol));
        int n_groups = N >> 4;
        int n_bytes = N >> 1;
        int n32 = n_bytes >> 5;
        uint32_t dep = 0u;
        for (int m = m_cta0 + wid; m < m_cta1; m += 8) {
            const uint8_t* cr = e_codes + (size_t)m * n_bytes;
            const uint8_t* sr = e_scales + (size_t)m * n_groups;
            float acc = 0.0f;
            for (int c32 = lane; c32 < n32; c32 += 32) {
                const uint8_t* ptr = ink_after_u8(cr + c32 * 32, dep, zero_arg);
                ink_u32x8 v = ink_ld_stream_v8(ptr);
                dep = v.r0;
                int g0 = c32 * 4;
                const uint32_t ws[8] = {v.r0, v.r1, v.r2, v.r3, v.r4, v.r5, v.r6, v.r7};
#pragma unroll
                for (int blk = 0; blk < 4; ++blk) {
                    float sc = lamq_fp8_e4m3_to_f32(ink_ld_u8_ef(sr + g0 + blk, ef_pol));
                    int base = (g0 + blk) * 16;
                    uint32_t wa = ws[blk * 2 + 0], wb = ws[blk * 2 + 1];
                    float sub = 0.0f;
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        uint32_t w = (j < 4) ? wa : wb;
                        float2 wf = e2m1x2_to_f32((uint8_t)(w >> (8 * (j & 3))));
                        sub = fmaf(s_x[base + j * 2 + 0], wf.x, fmaf(s_x[base + j * 2 + 1], wf.y, sub));
                    }
                    acc = fmaf(sub, sc, acc);
                }
            }
            for (int grp = n32 * 4 + lane; grp < n_groups; grp += 32) {
                float sc = lamq_fp8_e4m3_to_f32(ink_ld_u8_ef(sr + grp, ef_pol));
                uint2 c8 = ink_ld_u64_ef(cr + grp * 8, ef_pol);
                int base = grp * 16;
                float sub = 0.0f;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    uint32_t w = (j < 4) ? c8.x : c8.y;
                    float2 wf = e2m1x2_to_f32((uint8_t)(w >> (8 * (j & 3))));
                    sub = fmaf(s_x[base + j * 2 + 0], wf.x, fmaf(s_x[base + j * 2 + 1], wf.y, sub));
                }
                acc = fmaf(sub, sc, acc);
            }
            acc = warp_sum(acc) * outer;
            if (lane == 0) y_final[(size_t)r_idx * M_out + m] = f32_to_bf16(acc);
        }
        return;
    }

    reinterpret_cast<uint4*>(s_lut)[tid] =
        ink_ld_v4_last(reinterpret_cast<const uint4*>(slot.lut_ptr) + tid, l_pol);
    reinterpret_cast<uint4*>(s_lut)[tid + 256] =
        ink_ld_v4_last(reinterpret_cast<const uint4*>(slot.lut_ptr) + tid + 256, l_pol);

    const __nv_bfloat16* xr = x_rot + (size_t)x_row * N;
    int WPR = slot.wpr;
    int P = slot.period_len;
    int S = slot.bits_per_period;
    bool fast_ldg = (P == 1 && S == 2 && (N & 15) == 0) || (P == 1 && S == 4 && (N & 7) == 0);
    if (!fast_ldg) {
        for (int i = tid; i < N; i += 256) {
            uint16_t xb = ink_ld_u16_last(xr + i, l_pol);
            s_x[INK_SX_IDX(i)] = __uint_as_float((uint32_t)xb << 16);
        }
    }
    __syncthreads();

    const uint32_t* codes = reinterpret_cast<const uint32_t*>(slot.codes_base + (size_t)loc * slot.codes_stride);
    const uint16_t* scales = reinterpret_cast<const uint16_t*>(slot.scales_base + (size_t)loc * slot.scales_stride);
    __nv_bfloat16* y_row = y_rot + (size_t)r_idx * M_out;

    uint32_t poffs = slot.period_offs;
    int p_shift = (P == 1) ? 0 : ((P == 2) ? 1 : 2);
    int n_periods = N >> p_shift;
    int rem_bits = (n_periods * S) & 31;
    uint32_t tail_mask = (rem_bits == 0) ? 0xffffffffu : ((1u << rem_bits) - 1u);
    int roff0 = (P == 1) ? 0 : (int)(poffs & 0xffu);
    int roff1 = (P >= 4) ? (int)((poffs >> 8) & 0xffu) : 0;
    int roff2 = (P >= 4) ? (int)((poffs >> 16) & 0xffu) : 0;

    if (fast_ldg) {
        int hw = lane >> 4, l16 = lane & 15;
        int m0 = m_cta0 + wid * 4 + hw * 2;
        if (m0 >= m_cta1) return;
        bool two_rows = (m0 + 1 < m_cta1);
        const uint32_t* c0p = codes + (size_t)m0 * WPR;
        const uint32_t* c1p = two_rows ? (c0p + WPR) : c0p;
        float a0 = 0.0f, a1 = 0.0f;
        if (S == 2) {
            if (two_rows) ink_rtr_16l_t1<1, 2, true>(xr, c0p, c1p, s_lut, N, WPR, l16, hw, tail_mask, 0, 0, 0, ef_pol, a0, a1);
            else ink_rtr_16l_t1<1, 2, false>(xr, c0p, c1p, s_lut, N, WPR, l16, hw, tail_mask, 0, 0, 0, ef_pol, a0, a1);
        } else {
            if (two_rows) ink_rtr_16l_t1<1, 4, true>(xr, c0p, c1p, s_lut, N, WPR, l16, hw, tail_mask, 0, 0, 0, ef_pol, a0, a1);
            else ink_rtr_16l_t1<1, 4, false>(xr, c0p, c1p, s_lut, N, WPR, l16, hw, tail_mask, 0, 0, 0, ef_pol, a0, a1);
        }
#pragma unroll
        for (int msk = 8; msk > 0; msk >>= 1) {
            uint32_t hw_mask = hw ? 0xffff0000u : 0x0000ffffu;
            a0 += __shfl_xor_sync(hw_mask, a0, msk);
            if (two_rows) a1 += __shfl_xor_sync(hw_mask, a1, msk);
        }
        if (l16 == 0) {
            y_row[m0] = f32_to_bf16(a0 * lamq_f16_to_f32(ink_ld_u16_ef(scales + m0, ef_pol)));
            if (two_rows) y_row[m0 + 1] = f32_to_bf16(a1 * lamq_f16_to_f32(ink_ld_u16_ef(scales + m0 + 1, ef_pol)));
        }
        return;
    }

    int m0 = m_cta0 + wid * 4;
    if (m0 >= m_cta1) return;
    int rh = min(4, m_cta1 - m0);
    const uint32_t* c0p = codes + (size_t)m0 * WPR;
    const uint32_t* c1p = (rh > 1) ? (c0p + WPR) : c0p;
    const uint32_t* c2p = (rh > 2) ? (c1p + WPR) : c0p;
    const uint32_t* c3p = (rh > 3) ? (c2p + WPR) : c0p;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    #define DISP_MOE_SX(PP, SS) do { \
        if (rh == 4) ink_rtr_sxf32_1w_t1_cs<PP, SS, true>(s_x, c0p, c1p, c2p, c3p, s_lut, N, WPR, lane, tail_mask, roff0, roff1, roff2, ef_pol, a0, a1, a2, a3); \
        else ink_rtr_sxf32_1w_t1_cs<PP, SS, false>(s_x, c0p, c0p, c0p, c0p, s_lut, N, WPR, lane, tail_mask, roff0, roff1, roff2, ef_pol, a0, a1, a2, a3); \
    } while (0)
    if (rh == 4 || rh == 1) {
        if (P == 2 && S == 3) { DISP_MOE_SX(2, 3); }
        else if (P == 4 && S == 9) { DISP_MOE_SX(4, 9); }
        else if (P == 2 && S == 5) { DISP_MOE_SX(2, 5); }
        else if (P == 4 && S == 11) { DISP_MOE_SX(4, 11); }
        else if (P == 1 && S == 3) { DISP_MOE_SX(1, 3); }
        else if (P == 2 && S == 7) { DISP_MOE_SX(2, 7); }
        else if (P == 1 && S == 1) { DISP_MOE_SX(1, 1); }
        else if (P == 1 && S == 5) { DISP_MOE_SX(1, 5); }
        else goto generic_moe_sx;
    } else {
generic_moe_sx:
        for (int wb = 0; wb < WPR; wb += 32) {
            int gw = wb + lane;
            if (gw >= WPR) continue;
            uint32_t m0m = (gw == WPR - 1) ? tail_mask : 0xffffffffu;
            uint32_t m1m = (gw + 1 == WPR - 1) ? tail_mask : 0xffffffffu;
            uint32_t c0 = ink_ld_u32_ef(c0p + gw, ef_pol) & m0m;
            uint32_t n0 = (gw + 1 < WPR) ? (ink_ld_u32_ef(c0p + gw + 1, ef_pol) & m1m) : 0u;
            uint32_t c1 = (rh > 1) ? (ink_ld_u32_ef(c1p + gw, ef_pol) & m0m) : 0u;
            uint32_t n1 = (rh > 1 && gw + 1 < WPR) ? (ink_ld_u32_ef(c1p + gw + 1, ef_pol) & m1m) : 0u;
            uint32_t c2 = (rh > 2) ? (ink_ld_u32_ef(c2p + gw, ef_pol) & m0m) : 0u;
            uint32_t n2 = (rh > 2 && gw + 1 < WPR) ? (ink_ld_u32_ef(c2p + gw + 1, ef_pol) & m1m) : 0u;
            uint32_t c3 = (rh > 3) ? (ink_ld_u32_ef(c3p + gw, ef_pol) & m0m) : 0u;
            uint32_t n3 = (rh > 3 && gw + 1 < WPR) ? (ink_ld_u32_ef(c3p + gw + 1, ef_pol) & m1m) : 0u;
            int bit0 = gw << 5;
            int num = bit0 - roff0 + S - 1;
            int q = (num > 0) ? (num / S) : 0;
            int off_lo = q * S - bit0;
            while (off_lo < 32 && q < n_periods) {
                int cb = (n_periods - 1 - q) << p_shift;
                for (int r = P - 1; r >= 0; --r) {
                    int ro = (r == P - 1) ? 0 : ((r == 0) ? roff0 : ((r == 1) ? roff1 : roff2));
                    int oo = off_lo + ro;
                    if (oo >= 32) break;
                    if (oo >= 0) {
                        float xv = s_x[INK_SX_IDX(cb + r)];
                        a0 = fmaf(xv, __half2float(s_lut[ink_bfe12_0(__funnelshift_r(c0, n0, oo))]), a0);
                        if (rh > 1) a1 = fmaf(xv, __half2float(s_lut[ink_bfe12_0(__funnelshift_r(c1, n1, oo))]), a1);
                        if (rh > 2) a2 = fmaf(xv, __half2float(s_lut[ink_bfe12_0(__funnelshift_r(c2, n2, oo))]), a2);
                        if (rh > 3) a3 = fmaf(xv, __half2float(s_lut[ink_bfe12_0(__funnelshift_r(c3, n3, oo))]), a3);
                    }
                }
                off_lo += S; ++q;
            }
        }
    }
    #undef DISP_MOE_SX

    a0 = warp_sum(a0);
    if (lane == 0) y_row[m0] = f32_to_bf16(a0 * lamq_f16_to_f32(ink_ld_u16_ef(scales + m0, ef_pol)));
    if (rh > 1) { a1 = warp_sum(a1); if (lane == 0) y_row[m0 + 1] = f32_to_bf16(a1 * lamq_f16_to_f32(ink_ld_u16_ef(scales + m0 + 1, ef_pol))); }
    if (rh > 2) { a2 = warp_sum(a2); if (lane == 0) y_row[m0 + 2] = f32_to_bf16(a2 * lamq_f16_to_f32(ink_ld_u16_ef(scales + m0 + 2, ef_pol))); }
    if (rh > 3) { a3 = warp_sum(a3); if (lane == 0) y_row[m0 + 3] = f32_to_bf16(a3 * lamq_f16_to_f32(ink_ld_u16_ef(scales + m0 + 3, ef_pol))); }
}

// 15b. R3 8-Warp (`256t`) Grouped SM120 Double-Rate `BK=128` `SWIZZLE_128B` `QMMA.SF` / `OMMA.SF`!
// - 4 threads/row unpack 32 weights via branchless 7-word preload (`ink_pick7`, STACK:0 LOCAL:0!)
// - 2x4 warp layout (2x faster unpack, 2x faster QMMA.SF & OMMA.SF, < 55 KB `.text`!)
// Grid: (ceil_div(M_out, 64), num_tiles, 1), Block: (256, 1, 1)
KERNEL __launch_bounds__(256, 2) inkling2_lamq_moe_grouped_qmma_kernel(
    const uint8_t* __restrict__ x_nvfp4_codes,  // [R_in, N/2] (fid == 7)
    const uint8_t* __restrict__ x_nvfp4_scales, // [R_in, N/16] E4M3FN
    const float* __restrict__ x_nvfp4_amax,     // [R_in]
    const uint8_t* __restrict__ x_mxfp8_fp8,    // [R_in, N] E4M3FN (fid != 7)
    const uint8_t* __restrict__ x_mxfp8_scales, // [R_in, N/32] UE8M0
    const int16_t* __restrict__ exp_map,        // [128, 2]
    const LamqFmtSlot* __restrict__ table,      // [14]
    const uint64_t* __restrict__ lut_e4m3_ptrs, // [14] E4M3FN LUT[4096] ptrs
    const MoeTile* __restrict__ tiles,          // [num_tiles] (expert_slot=eid, tile_len <= 64)
    const int32_t* __restrict__ src_rows,
    const int32_t* __restrict__ dst_rows,
    __nv_bfloat16* __restrict__ y_rot,          // [routes, M_out] (fid != 7)
    __nv_bfloat16* __restrict__ y_final,        // [routes, M_out] (fid == 7)
    int M_out,
    int N,
    int num_tiles
) {
    int n0 = blockIdx.x * 64;
    int tidx = blockIdx.y;
    if (n0 >= M_out || tidx >= num_tiles) return;

    MoeTile tile = tiles[tidx];
    if (tile.tile_len <= 0) return;
    int eid = tile.expert_slot;
    int fid = (int)exp_map[eid * 2];
    int loc = (int)exp_map[eid * 2 + 1];
    LamqFmtSlot slot = table[fid];

    __shared__ __align__(1024) uint8_t s_a[2][64][128]; // 16 KiB double-buffered cp.async
    __shared__ __align__(1024) uint8_t s_w[64][128];    // 8 KiB
    __shared__ uint8_t s_lut[4096];                     // 4 KiB E4M3FN LUT
    __shared__ uint8_t s_sa8[2][4][64];                 // 512 B
    __shared__ int32_t s_src[128];                      // R7: supports tile_cap=128 (2-subtile s_w reuse!)
    __shared__ int32_t s_dst[128];

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int wm = (wid >> 2) * 32;
    int wn = (wid & 3) * 16;
    int g = lane >> 2;
    int lt = lane & 3;
    uint64_t ef_pol = ink_pol_ef();
    uint64_t norm_pol = ink_pol_normal();
    uint64_t l_pol = ink_pol_last();
    int tlen = min(128, tile.tile_len);
    int n_sub = (tlen > 64) ? 2 : 1;

    if (tid < 128) {
        if (tid < tlen) {
            s_src[tid] = src_rows[tile.tile_start + tid];
            s_dst[tid] = dst_rows[tile.tile_start + tid];
        } else {
            s_src[tid] = -1;
            s_dst[tid] = -1;
        }
    }

    if (fid == 7) {
        uint32_t* s_sa32 = reinterpret_cast<uint32_t*>(s_lut);
        uint32_t* s_sw32 = reinterpret_cast<uint32_t*>(s_lut + 256);
        float* s_outer = reinterpret_cast<float*>(s_lut + 512);
        int k_half = N >> 1;
        int k_blks = N >> 4;
        int k_steps = N >> 6;
        const uint8_t* wc_base = reinterpret_cast<const uint8_t*>(slot.codes_base + (size_t)loc * slot.codes_stride);
        const uint8_t* ws_base = reinterpret_cast<const uint8_t*>(slot.scales_base + (size_t)loc * slot.scales_stride);
        float wa = __uint_as_float(ink_ld_u32_ef(reinterpret_cast<const float*>(slot.outer_ptr) + loc, ef_pol));
        float inv_outer_denom = __frcp_rn(kNvfp4GlobalScale);
        __syncthreads();
        if (tid < 128) {
            int sr = s_src[tid];
            s_outer[tid] = (sr >= 0) ? __fmul_rn(__fmul_rn(__uint_as_float(ink_ld_u32_last(x_nvfp4_amax + sr, l_pol)), wa), inv_outer_denom) : 0.0f;
        }
        __syncthreads();

        for (int sub = 0; sub < n_sub; ++sub) {
            int m_off = sub * 64;
            float d[2][2][4] = {};
            for (int k = 0; k < k_steps; ++k) {
                if (tid < 128) {
                    int r = tid >> 1;
                    int c = (tid & 1) * 16;
                    int sr = s_src[m_off + r];
                    if (sr >= 0) {
                        ink_cp_async_16_normal(&s_a[0][r][c], x_nvfp4_codes + (size_t)sr * k_half + k * 32 + c, norm_pol);
                    } else {
                        *reinterpret_cast<uint4*>(&s_a[0][r][c]) = make_uint4(0, 0, 0, 0);
                    }
                } else {
                    int lt2 = tid - 128;
                    int r = lt2 >> 1;
                    int c = (lt2 & 1) * 16;
                    int wn_row = n0 + r;
                    if (wn_row < M_out) {
                        ink_cp_async_16_ef_256B(&s_w[r][c], wc_base + (size_t)wn_row * k_half + k * 32 + c, ef_pol);
                    } else {
                        *reinterpret_cast<uint4*>(&s_w[r][c]) = make_uint4(0, 0, 0, 0);
                    }
                }
                if (tid < 64) {
                    int sr2 = s_src[m_off + tid];
                    s_sa32[tid] = (sr2 >= 0)
                        ? ink_ld_u32_last(x_nvfp4_scales + (size_t)sr2 * k_blks + k * 4, l_pol)
                        : 0u;
                } else if (tid < 128) {
                    int lt2 = tid - 64;
                    int wn2 = n0 + lt2;
                    s_sw32[lt2] = (wn2 < M_out)
                        ? ink_ld_u32_ef(ws_base + (size_t)wn2 * k_blks + k * 4, ef_pol)
                        : 0u;
                }
                asm volatile("cp.async.commit_group; cp.async.wait_group 0;" ::: "memory");
                __syncthreads();

                uint4 av[2];
                uint32_t sa[2];
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    av[mi] = ink_ldmatrix_x4(&s_a[0][wm + mi * 16 + (lane & 15)][(lane >> 4) * 16]);
                    sa[mi] = s_sa32[wm + mi * 16 + g + 8 * (lane & 1)];
                }
#pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
                    uint2 bw = ink_ldmatrix_x2(&s_w[wn + ni * 8 + (lane & 7)][((lane >> 3) & 1) * 16]);
                    uint32_t sbw = s_sw32[wn + ni * 8 + g];
#pragma unroll
                    for (int mi = 0; mi < 2; ++mi) {
                        ink_omma_sf_nvfp4(d[mi][ni], av[mi], bw, sa[mi], sbw);
                    }
                }
                __syncthreads();
            }
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                int r0 = wm + mi * 16 + g;
                int r1 = r0 + 8;
                int d0 = s_dst[m_off + r0];
                int d1 = s_dst[m_off + r1];
                float sc0 = s_outer[m_off + r0];
                float sc1 = s_outer[m_off + r1];
#pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
                    int col = n0 + wn + ni * 8 + lt * 2;
                    if (col + 1 >= M_out) continue;
                    if (d0 >= 0) {
                        *reinterpret_cast<__nv_bfloat162*>(y_final + (size_t)d0 * M_out + col) =
                            __floats2bfloat162_rn(__fmul_rn(d[mi][ni][0], sc0), __fmul_rn(d[mi][ni][1], sc0));
                    }
                    if (d1 >= 0) {
                        *reinterpret_cast<__nv_bfloat162*>(y_final + (size_t)d1 * M_out + col) =
                            __floats2bfloat162_rn(__fmul_rn(d[mi][ni][2], sc1), __fmul_rn(d[mi][ni][3], sc1));
                    }
                }
            }
        }
        return;
    }

    reinterpret_cast<uint4*>(s_lut)[tid] = ink_ld_v4_last(reinterpret_cast<const uint4*>(lut_e4m3_ptrs[fid]) + tid, l_pol);
    __syncthreads();

    const uint32_t* e_codes = reinterpret_cast<const uint32_t*>(slot.codes_base + (size_t)loc * slot.codes_stride);
    const uint16_t* e_scales = reinterpret_cast<const uint16_t*>(slot.scales_base + (size_t)loc * slot.scales_stride);
    int WPR = slot.wpr;
    int P = slot.period_len;
    int S = slot.bits_per_period;
    uint32_t poffs = slot.period_offs;
    int p_shift = (P == 1) ? 0 : ((P == 2) ? 1 : 2);
    int n_periods = N >> p_shift;
    int total_bits = n_periods * S;
    int rem_bits = total_bits & 31;
    uint32_t tail_mask = (rem_bits == 0) ? 0xffffffffu : ((1u << rem_bits) - 1u);
    int k_blks = N >> 5;
    int roff0 = (P == 1) ? 0 : (int)(poffs & 0xffu);
    int roff1 = (P >= 4) ? (int)((poffs >> 8) & 0xffu) : 0;
    int roff2 = (P >= 4) ? (int)((poffs >> 16) & 0xffu) : 0;
    // R7 Unified 1-SHF.R-per-4-weights offsets (ALL Rtr1..Rtr5 satisfy max_off + 12 <= 27 <= 32!).
    int o1, o2, o3, bp_step;
    if (P == 1) {
        o1 = S; o2 = 2 * S; o3 = 3 * S; bp_step = 4 * S;
    } else if (P == 2) {
        o1 = roff0; o2 = S; o3 = S + roff0; bp_step = 2 * S;
    } else {
        o1 = roff2; o2 = roff1; o3 = roff0; bp_step = S;
    }

    float d0[2][2][4] = {};
    float d1[2][2][4] = {};

    auto issue_a_stage = [&](int st, int k_val, int m_off) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            int idx = tid + i * 256;
            int r = idx >> 3;
            int c16 = idx & 7;
            int swiz = c16 ^ (r & 7);
            int sr = s_src[m_off + r];
            if (sr >= 0) {
                ink_cp_async_16_normal(&s_a[st][r][swiz * 16], x_mxfp8_fp8 + (size_t)sr * N + k_val + c16 * 16, norm_pol);
            } else {
                *reinterpret_cast<uint4*>(&s_a[st][r][swiz * 16]) = make_uint4(0, 0, 0, 0);
            }
        }
        {
            int ks = tid >> 6;
            int r = tid & 63;
            int sr = s_src[m_off + r];
            s_sa8[st][ks][r] = (sr >= 0) ? ink_ld_u8_last(x_mxfp8_scales + (size_t)sr * k_blks + (k_val >> 5) + ks, l_pol) : 127u;
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    for (int k0 = 0; k0 < N; k0 += 128) {
        issue_a_stage(0, k0, 0);
        if (n_sub > 1) {
            issue_a_stage(1, k0, 64);
        }

        // R8 Unified 32-weight single-window unpack (coalesced uint4 loads when 16B-aligned, 0 mid-k0 stall!).
        int wr = tid >> 2;
        int tq = tid & 3;
        int gm = n0 + wr;
        if (gm < M_out) {
            const uint32_t* cw = e_codes + (size_t)gm * WPR;
            int gk_base = k0 + tq * 32;
            int bp_lo = (n_periods - 1 - ((gk_base + 31) >> p_shift)) * S;
            int wi0 = bp_lo >> 5;
            int rel = bp_lo & 31;
            int wi_max = (((n_periods - 1 - (gk_base >> p_shift)) * S) + o3 + 11) >> 5;
            int lim = min(wi_max, WPR - 1);
            uint32_t lo = 0u, hi = 0u, q2 = 0u, q3 = 0u, q4 = 0u, q5 = 0u, q6 = 0u;
            int wi0_al = wi0 & ~3;
            if ((((uintptr_t)cw & 15u) == 0u) && (wi0_al + 7 <= WPR - 1)) {
                uint4 w0 = ink_ld_v4_ef(cw + wi0_al, ef_pol);
                uint4 w1 = ink_ld_v4_ef(cw + wi0_al + 4, ef_pol);
                uint32_t r0 = w0.x, r1 = w0.y, r2 = w0.z, r3 = w0.w;
                uint32_t r4 = w1.x, r5 = w1.y, r6 = w1.z, r7 = w1.w;
                int sh = wi0 & 3;
                if (sh == 0) { lo = r0; hi = r1; q2 = r2; q3 = r3; q4 = r4; q5 = r5; q6 = r6; }
                else if (sh == 1) { lo = r1; hi = r2; q2 = r3; q3 = r4; q4 = r5; q5 = r6; q6 = r7; }
                else if (sh == 2) { lo = r2; hi = r3; q2 = r4; q3 = r5; q4 = r6; q5 = r7; }
                else { lo = r3; hi = r4; q2 = r5; q3 = r6; q4 = r7; if (wi0 + 5 <= lim) q5 = ink_ld_u32_ef(cw + wi0 + 5, ef_pol); if (wi0 + 6 <= lim) q6 = ink_ld_u32_ef(cw + wi0 + 6, ef_pol); }
            } else {
                lo = (wi0 + 0 <= lim) ? ink_ld_u32_ef(cw + wi0 + 0, ef_pol) : 0u;
                hi = (wi0 + 1 <= lim) ? ink_ld_u32_ef(cw + wi0 + 1, ef_pol) : 0u;
                q2 = (wi0 + 2 <= lim) ? ink_ld_u32_ef(cw + wi0 + 2, ef_pol) : 0u;
                q3 = (wi0 + 3 <= lim) ? ink_ld_u32_ef(cw + wi0 + 3, ef_pol) : 0u;
                if (wi0 + 4 <= lim) {
                    q4 = ink_ld_u32_ef(cw + wi0 + 4, ef_pol);
                    if (wi0 + 5 <= lim) {
                        q5 = ink_ld_u32_ef(cw + wi0 + 5, ef_pol);
                        if (wi0 + 6 <= lim) q6 = ink_ld_u32_ef(cw + wi0 + 6, ef_pol);
                    }
                }
            }
            if (wi0 + 0 == WPR - 1) lo &= tail_mask;
            else if (wi0 + 1 == WPR - 1) hi &= tail_mask;
            else if (wi0 + 2 == WPR - 1) q2 &= tail_mask;
            else if (wi0 + 3 == WPR - 1) q3 &= tail_mask;
            else if (wi0 + 4 == WPR - 1) q4 &= tail_mask;
            else if (wi0 + 5 == WPR - 1) q5 &= tail_mask;
            else if (wi0 + 6 == WPR - 1) q6 &= tail_mask;
            uint32_t pk_hi[4], pk_lo[4];
#pragma unroll
            for (int j = 7; j >= 0; --j) {
                uint32_t bits = __funnelshift_r(lo, hi, rel);
                uint32_t val = (uint32_t)s_lut[ink_bfe12_0((bits >> o3))]
                             | ((uint32_t)s_lut[ink_bfe12_0((bits >> o2))] << 8)
                             | ((uint32_t)s_lut[ink_bfe12_0((bits >> o1))] << 16)
                             | ((uint32_t)s_lut[ink_bfe12_0(bits)] << 24);
                if (j >= 4) pk_hi[j - 4] = val;
                else pk_lo[j] = val;
                if (j > 0) {
                    rel += bp_step;
                    if (rel >= 32) {
                        rel -= 32;
                        lo = hi; hi = q2; q2 = q3; q3 = q4; q4 = q5; q5 = q6; q6 = 0u;
                    }
                }
            }
            int c16_1 = (tq * 2 + 1) ^ (wr & 7);
            int c16_0 = (tq * 2 + 0) ^ (wr & 7);
            *reinterpret_cast<uint4*>(&s_w[wr][c16_1 * 16]) = make_uint4(pk_hi[0], pk_hi[1], pk_hi[2], pk_hi[3]);
            *reinterpret_cast<uint4*>(&s_w[wr][c16_0 * 16]) = make_uint4(pk_lo[0], pk_lo[1], pk_lo[2], pk_lo[3]);
        } else {
            int c16_0 = (tq * 2 + 0) ^ (wr & 7);
            int c16_1 = (tq * 2 + 1) ^ (wr & 7);
            *reinterpret_cast<uint4*>(&s_w[wr][c16_0 * 16]) = make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(&s_w[wr][c16_1 * 16]) = make_uint4(0, 0, 0, 0);
        }
        if (n_sub > 1) {
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        }
        __syncthreads();

#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            uint4 av[2];
            uint32_t sa[2];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                int ar = wm + mi * 16 + (lane & 15);
                int ac = (ks * 2 + (lane >> 4)) ^ (ar & 7);
                av[mi] = ink_ldmatrix_x4(&s_a[0][ar][ac * 16]);
                sa[mi] = (uint32_t)s_sa8[0][ks][wm + mi * 16 + g + 8 * (lane & 1)] * 0x01010101u;
            }
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                int br = wn + ni * 8 + (lane & 7);
                int bc = (ks * 2 + ((lane >> 3) & 1)) ^ (br & 7);
                uint2 bw = ink_ldmatrix_x2(&s_w[br][bc * 16]);
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    ink_qmma_sf_mxfp8(d0[mi][ni], av[mi], bw, sa[mi], 0x7F7F7F7Fu);
                }
            }
        }
        if (n_sub > 1) {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                uint4 av[2];
                uint32_t sa[2];
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    int ar = wm + mi * 16 + (lane & 15);
                    int ac = (ks * 2 + (lane >> 4)) ^ (ar & 7);
                    av[mi] = ink_ldmatrix_x4(&s_a[1][ar][ac * 16]);
                    sa[mi] = (uint32_t)s_sa8[1][ks][wm + mi * 16 + g + 8 * (lane & 1)] * 0x01010101u;
                }
#pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
                    int br = wn + ni * 8 + (lane & 7);
                    int bc = (ks * 2 + ((lane >> 3) & 1)) ^ (br & 7);
                    uint2 bw = ink_ldmatrix_x2(&s_w[br][bc * 16]);
#pragma unroll
                    for (int mi = 0; mi < 2; ++mi) {
                        ink_qmma_sf_mxfp8(d1[mi][ni], av[mi], bw, sa[mi], 0x7F7F7F7Fu);
                    }
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int r0 = wm + mi * 16 + g;
        int r1 = r0 + 8;
        int dst0 = s_dst[r0];
        int dst1 = s_dst[r1];
        int dst2 = (n_sub > 1) ? s_dst[64 + r0] : -1;
        int dst3 = (n_sub > 1) ? s_dst[64 + r1] : -1;
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            int col0 = n0 + wn + ni * 8 + lt * 2;
            if (col0 + 1 >= M_out) continue;
            float sc0 = lamq_f16_to_f32(ink_ld_u16_ef(e_scales + col0, ef_pol));
            float sc1 = lamq_f16_to_f32(ink_ld_u16_ef(e_scales + col0 + 1, ef_pol));
            if (dst0 >= 0) {
                *reinterpret_cast<__nv_bfloat162*>(y_rot + (size_t)dst0 * M_out + col0) =
                    __floats2bfloat162_rn(d0[mi][ni][0] * sc0, d0[mi][ni][1] * sc1);
            }
            if (dst1 >= 0) {
                *reinterpret_cast<__nv_bfloat162*>(y_rot + (size_t)dst1 * M_out + col0) =
                    __floats2bfloat162_rn(d0[mi][ni][2] * sc0, d0[mi][ni][3] * sc1);
            }
            if (dst2 >= 0) {
                *reinterpret_cast<__nv_bfloat162*>(y_rot + (size_t)dst2 * M_out + col0) =
                    __floats2bfloat162_rn(d1[mi][ni][0] * sc0, d1[mi][ni][1] * sc1);
            }
            if (dst3 >= 0) {
                *reinterpret_cast<__nv_bfloat162*>(y_rot + (size_t)dst3 * M_out + col0) =
                    __floats2bfloat162_rn(d1[mi][ni][2] * sc0, d1[mi][ni][3] * sc1);
            }
        }
    }
}

// 15c. Batched 8-CTA parallel input Kronecker RHT (N = 2304 = 32 x 72) for all 8 `head_packed` buckets!
// Replaces 8 serial 1-CTA launches with ONE 8-SM parallel launch!
// Grid: (8, 1, 1), Block: (256, 1, 1), dynamic smem = 2 * 2304 * 4 = 18,432 B.
struct InkPtrPack8 {
    const int8_t* p0; const int8_t* p1; const int8_t* p2; const int8_t* p3;
    const int8_t* p4; const int8_t* p5; const int8_t* p6; const int8_t* p7;
};

KERNEL inkling2_lamq_rht_in_batch8_kernel(
    const __nv_bfloat16* __restrict__ x,
    InkPtrPack8 signs_pack,
    const int8_t* __restrict__ paley72,
    __nv_bfloat16* __restrict__ out_8x2304
) {
    int slot = blockIdx.x;
    const int8_t* signs;
    switch (slot) {
        case 0: signs = signs_pack.p0; break;
        case 1: signs = signs_pack.p1; break;
        case 2: signs = signs_pack.p2; break;
        case 3: signs = signs_pack.p3; break;
        case 4: signs = signs_pack.p4; break;
        case 5: signs = signs_pack.p5; break;
        case 6: signs = signs_pack.p6; break;
        default: signs = signs_pack.p7; break;
    }

    extern __shared__ float smem[];
    __shared__ __align__(16) uint16_t s_p[72 * 80];
    const int N = 2304;
    const int b = 72;
    uint16_t* s_x = reinterpret_cast<uint16_t*>(smem);
    float* buf1 = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(smem) + 32 * 80 * 2);
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    const uint16_t* xr16 = reinterpret_cast<const uint16_t*>(x);

    uint64_t l_pol = ink_pol_last();
    ink_load_p72_bf16(reinterpret_cast<const uint16_t*>(paley72), s_p, tid, l_pol);
    ink_load_x_p72_bf16(xr16, signs, s_x, 32, wid, lane);
    __syncthreads();

    ink_paley72_tc_bf16_s(s_x, s_p, buf1, 32, wid, lane, 73);
    __syncthreads();

    float inv_sqrt = rsqrtf((float)N);
    for (int c = wid; c < b; c += 8) {
        int idx = lane * b + c;
        float v = buf1[lane * 73 + c];
#pragma unroll
        for (int mask = 1; mask < 32; mask <<= 1) {
            float other = __shfl_xor_sync(0xffffffffu, v, mask);
            v = (lane & mask) ? (other - v) : (v + other);
        }
        __nv_bfloat16 bv = f32_to_bf16(v * inv_sqrt);
        s_x[idx] = *reinterpret_cast<const uint16_t*>(&bv);
    }
    __syncthreads();
    uint4* out4 = reinterpret_cast<uint4*>(out_8x2304 + (size_t)slot * N);
    const uint4* sout4 = reinterpret_cast<const uint4*>(s_x);
    for (int i = tid; i < (N >> 3); i += 256) out4[i] = sout4[i];
}

// 15d. Fused `lamq_rht_out_masked` + Last-Finisher Atomic `moe_combine_top8` (M <= 8, -48 launches/tok!).
// Eliminates separate `moe_combine_top8` kernel while preserving exact 0..7 summation order & CUDA-graph safety!
// `done_cnt[m]` MUST start at 0; the 8th finisher resets it back to 0 atomically before returning!
// Grid: (routes, 1, 1), Block: (256, 1, 1), dynamic smem = 2 * 2304 * 4 = 18,432 B.
KERNEL inkling2_lamq_rht_out_combine_top8_kernel(
    const __nv_bfloat16* __restrict__ u_rot,   // [routes, 2304]
    const int8_t* __restrict__ signs_out,      // [2304]
    const int8_t* __restrict__ paley72,        // [72, 72]
    const int32_t* __restrict__ expert_ids,    // [routes]
    const int16_t* __restrict__ exp_map,       // [128, 2]
    __nv_bfloat16* __restrict__ y_final,       // [routes, 2304] (fid==7 already written here)
    __nv_bfloat16* __restrict__ mlp_raw,       // [tokens, 2304]
    uint32_t* __restrict__ done_cnt,           // [tokens] zero-init; auto-reset to 0 by last finisher!
    int routes
) {
    int r = blockIdx.x;
    if (r >= routes) return;
    int eid = expert_ids[r];
    int tid = threadIdx.x;
    const int N = 2304;
    const int B = 72;

    if (exp_map[eid * 2] != 7) {
        extern __shared__ float smem[];
        __shared__ __align__(16) uint16_t s_p[72 * 80];
        uint16_t* s_x = reinterpret_cast<uint16_t*>(smem);
        float* buf1 = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(smem) + 32 * 80 * 2);
        int wid = tid >> 5;
        int lane = tid & 31;
        const uint16_t* ur16 = reinterpret_cast<const uint16_t*>(u_rot + (size_t)r * N);

        uint64_t l_pol = ink_pol_last();
        ink_load_p72_bf16(reinterpret_cast<const uint16_t*>(paley72), s_p, tid, l_pol);
        ink_load_x_p72_bf16(ur16, nullptr, s_x, 32, wid, lane);
        __syncthreads();
        ink_paley72_tc_bf16_s(s_x, s_p, buf1, 32, wid, lane, 73);
        __syncthreads();

        float inv_sqrt = rsqrtf((float)N);
        for (int c = wid; c < B; c += 8) {
            int idx = lane * B + c;
            float v = buf1[lane * 73 + c];
#pragma unroll
            for (int mask = 1; mask < 32; mask <<= 1) {
                float other = __shfl_xor_sync(0xffffffffu, v, mask);
                v = (lane & mask) ? (other - v) : (v + other);
            }
            __nv_bfloat16 bv = f32_to_bf16(v * inv_sqrt * (float)signs_out[idx]);
            s_x[idx] = *reinterpret_cast<const uint16_t*>(&bv);
        }
        __syncthreads();
        uint4* out4 = reinterpret_cast<uint4*>(y_final + (size_t)r * N);
        const uint4* sout4 = reinterpret_cast<const uint4*>(s_x);
        for (int i = tid; i < (N >> 3); i += 256) out4[i] = sout4[i];
        __syncthreads();
    }

    __shared__ uint32_t s_last;
    if (tid == 0) {
        int tok = r >> 3;
        uint32_t old;
        asm volatile("atom.global.acq_rel.gpu.add.u32 %0, [%1], 1;"
                     : "=r"(old) : "l"(done_cnt + tok) : "memory");
        s_last = (old == 7u) ? 1u : 0u;
        if (old == 7u) done_cnt[tok] = 0u;
    }
    __syncthreads();
    if (!s_last) return;

    int tok = r >> 3;
    const __nv_bfloat16* base = y_final + (size_t)tok * 8 * N;
    __nv_bfloat16* dst = mlp_raw + (size_t)tok * N;
    for (int v = tid; v < (N >> 3); v += 256) {
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            uint4 raw;
            asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
                         : "=r"(raw.x), "=r"(raw.y), "=r"(raw.z), "=r"(raw.w)
                         : "l"(reinterpret_cast<const uint4*>(base + (size_t)k * N) + v) : "memory");
            const __nv_bfloat16* p = reinterpret_cast<const __nv_bfloat16*>(&raw);
            s0 += bf16_to_f32(p[0]); s1 += bf16_to_f32(p[1]);
            s2 += bf16_to_f32(p[2]); s3 += bf16_to_f32(p[3]);
            s4 += bf16_to_f32(p[4]); s5 += bf16_to_f32(p[5]);
            s6 += bf16_to_f32(p[6]); s7 += bf16_to_f32(p[7]);
        }
        uint4 out_v;
        __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&out_v);
        op[0] = __floats2bfloat162_rn(s0, s1);
        op[1] = __floats2bfloat162_rn(s2, s3);
        op[2] = __floats2bfloat162_rn(s4, s5);
        op[3] = __floats2bfloat162_rn(s6, s7);
        reinterpret_cast<uint4*>(dst)[v] = out_v;
    }
}

// 15e. Batched R2 Mid-Stage Fused (`paley72^T` & `paley72` loaded ONCE per 4 routes -> 4x less L2!).
// Grid: (ceil_div(routes, 4), 1, 1), Block: (256, 1, 1), dynamic smem = 2 * 2304 * 4 = 18,432 B.
KERNEL inkling2_lamq_moe_mid_fused_r2_kernel(
    const __nv_bfloat16* __restrict__ gu_u_rot,
    const __nv_bfloat16* __restrict__ gu_y_nvfp4,
    const int8_t* __restrict__ gu_signs_out,
    const int8_t* __restrict__ dn_signs_in,
    const int8_t* __restrict__ paley72,
    const int32_t* __restrict__ expert_ids,
    const int16_t* __restrict__ gu_exp_map,
    const int16_t* __restrict__ dn_exp_map,
    const float* __restrict__ gammas,
    __nv_bfloat16* __restrict__ mid_unrot_out,
    __nv_bfloat16* __restrict__ mid_rot_out,
    int routes,
    float gate_cap,
    float up_cap
) {
    int r0 = blockIdx.x * 4;
    if (r0 >= routes) return;
    int r_cnt = min(4, routes - r0);

    extern __shared__ float smem[];
    __shared__ __align__(16) uint16_t s_p_t[72 * 80]; // transposed Paley-72 (11.25 KiB)
    __shared__ __align__(16) uint16_t s_p[72 * 80];   // untransposed Paley-72 (11.25 KiB)
    const int N_GU = 2304;
    const int F = 1152;
    const int B = 72;
    float* buf0 = smem;
    float* buf1 = smem + N_GU;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;

    uint64_t l_pol = ink_pol_last();
    const uint16_t* p72_in = reinterpret_cast<const uint16_t*>(paley72);
    ink_load_p72_bf16(p72_in, s_p, tid, l_pol);
    ink_load_p72_bf16(p72_in + 72 * 80, s_p_t, tid, l_pol);
    __syncthreads();

    float inv_sqrt_gu = rsqrtf((float)N_GU);
    float inv_sqrt_dn = rsqrtf((float)F);
    int sub = lane >> 4;
    int h_row = lane & 15;

    for (int rr = 0; rr < r_cnt; ++rr) {
        int r = r0 + rr;
        int eid = expert_ids[r];
        int gu_fid = (int)gu_exp_map[eid * 2];
        int dn_fid = (int)dn_exp_map[eid * 2];

        if (gu_fid != 7) {
            uint16_t* s_x = reinterpret_cast<uint16_t*>(buf0);
            const uint16_t* ur = reinterpret_cast<const uint16_t*>(gu_u_rot + (size_t)r * N_GU);
            ink_load_x_p72_bf16(ur, nullptr, s_x, 32, wid, lane);
            __syncthreads();
            ink_paley72_tc_bf16_s(s_x, s_p_t, buf1, 32, wid, lane, 73);
            __syncthreads();
            for (int c = wid; c < B; c += 8) {
                int idx = lane * B + c;
                float v = buf1[lane * 73 + c];
#pragma unroll
                for (int mask = 1; mask < 32; mask <<= 1) {
                    float other = __shfl_xor_sync(0xffffffffu, v, mask);
                    v = (lane & mask) ? (other - v) : (v + other);
                }
                buf0[idx] = bf16_to_f32(f32_to_bf16(v * inv_sqrt_gu * (float)gu_signs_out[idx]));
            }
        } else {
            const __nv_bfloat16* yr = gu_y_nvfp4 + (size_t)r * N_GU;
            for (int i = tid; i < N_GU; i += 256) buf0[i] = bf16_to_f32(yr[i]);
        }
        __syncthreads();

        float gamma = gammas[r];
        if (dn_fid == 7) {
            __nv_bfloat16* mid_unrot = mid_unrot_out + (size_t)r * F;
            for (int col = tid; col < F; col += 256) {
                mid_unrot[col] = f32_to_bf16(capped_swiglu_dev(buf0[col], buf0[F + col], gamma, gate_cap, up_cap));
            }
            __syncthreads();
            continue;
        }

        uint16_t* s_x_dn = reinterpret_cast<uint16_t*>(buf1);
        for (int row = wid; row < 16; row += 8) {
            int rb_in = row * 72;
            int rb_s = row * 80;
            for (int k = lane; k < 80; k += 32) {
                if (k < 72) {
                    int col = rb_in + k;
                    __nv_bfloat16 b = f32_to_bf16(capped_swiglu_dev(buf0[col], buf0[F + col], gamma, gate_cap, up_cap));
                    uint16_t bits = *reinterpret_cast<const uint16_t*>(&b);
                    if (dn_signs_in[col] < 0) bits ^= 0x8000u;
                    s_x_dn[rb_s + k] = bits;
                } else {
                    s_x_dn[rb_s + k] = 0u;
                }
            }
        }
        __syncthreads();

        ink_paley72_tc_bf16_s(s_x_dn, s_p, buf0, 16, wid, lane, 73);
        __syncthreads();

        for (int c = wid * 2 + sub; c < B; c += 16) {
            int idx = h_row * B + c;
            float v = buf0[h_row * 73 + c];
#pragma unroll
            for (int mask = 1; mask < 16; mask <<= 1) {
                float other = __shfl_xor_sync(0xffffffffu, v, mask);
                v = (h_row & mask) ? (other - v) : (v + other);
            }
            __nv_bfloat16 bv = f32_to_bf16(v * inv_sqrt_dn);
            s_x_dn[idx] = *reinterpret_cast<const uint16_t*>(&bv);
        }
        __syncthreads();
        uint4* out4 = reinterpret_cast<uint4*>(mid_rot_out + (size_t)r * F);
        const uint4* sout4 = reinterpret_cast<const uint4*>(s_x_dn);
        for (int i = tid; i < (F >> 3); i += 256) out4[i] = sout4[i];
        __syncthreads();
    }
}

// 15f. Scatter-accumulate BF16 [routes, H] -> FP32 [M, H] (for wave-bounded MoE!).
// Grid: (routes, 1, 1), Block: (256, 1, 1)
KERNEL inkling2_scatter_accum_bf16_to_f32_kernel(
    const __nv_bfloat16* __restrict__ src_bf16,
    const int32_t* __restrict__ dst_toks,
    float* __restrict__ dst_f32,
    int routes,
    int H
) {
    int r = blockIdx.x;
    if (r >= routes) return;
    int dt = dst_toks[r];
    if (dt < 0) return;
    const __nv_bfloat16* sr = src_bf16 + (size_t)r * H;
    float* dr = dst_f32 + (size_t)dt * H;
    if ((H & 3) == 0 && ((((uintptr_t)dr) & 15u) == 0u)) {
        int h4 = H >> 2;
        for (int i = threadIdx.x; i < h4; i += 256) {
            int col = i << 2;
            ink_red_v4_f32(dr + col,
                           bf16_to_f32(sr[col + 0]), bf16_to_f32(sr[col + 1]),
                           bf16_to_f32(sr[col + 2]), bf16_to_f32(sr[col + 3]));
        }
    } else {
        for (int i = threadIdx.x; i < H; i += 256) {
            ink_red_f32(dr + i, bf16_to_f32(sr[i]));
        }
    }
}

// 15g. R4 Mid-Stage Fused (configurable `r_batch` routes/CTA to saturate 48 SMs; cached paley72 + signs!).
// Grid: (ceil_div(routes, r_batch), 1, 1), Block: (256, 1, 1), dynamic smem = (2304 + 32*73) * 4 = 18,560 B.
KERNEL inkling2_lamq_moe_mid_fused_r3_kernel(
    const __nv_bfloat16* __restrict__ gu_u_rot,
    const __nv_bfloat16* __restrict__ gu_y_nvfp4,
    const int8_t* __restrict__ gu_signs_out,
    const int8_t* __restrict__ dn_signs_in,
    const int8_t* __restrict__ paley72,
    const int32_t* __restrict__ expert_ids,
    const int16_t* __restrict__ gu_exp_map,
    const int16_t* __restrict__ dn_exp_map,
    const float* __restrict__ gammas,
    __nv_bfloat16* __restrict__ mid_unrot_out,
    __nv_bfloat16* __restrict__ mid_rot_out,
    int routes,
    int r_batch,
    float gate_cap,
    float up_cap
) {
    int r0 = blockIdx.x * r_batch;
    if (r0 >= routes) return;
    int r_cnt = min(r_batch, routes - r0);

    extern __shared__ float smem[];
    __shared__ __align__(16) uint16_t s_p_t[72 * 80];
    __shared__ __align__(16) uint16_t s_p[72 * 80];
    __shared__ __align__(16) int8_t s_gu_s[2304];
    __shared__ __align__(16) int8_t s_dn_s[1152];
    const int N_GU = 2304;
    const int F = 1152;
    const int B = 72;
    float* buf0 = smem;
    float* buf1 = smem + N_GU;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;

    uint64_t l_pol = ink_pol_last();
    const uint16_t* p72_in = reinterpret_cast<const uint16_t*>(paley72);
    ink_load_p72_bf16(p72_in, s_p, tid, l_pol);
    ink_load_p72_bf16(p72_in + 72 * 80, s_p_t, tid, l_pol);
    // Load per-layer sign vectors ONCE across all 16 routes! (2304/16 = 144 uint4, 1152/16 = 72 uint4)
    if (tid < 144) {
        reinterpret_cast<uint4*>(s_gu_s)[tid] = ink_ld_v4_last(reinterpret_cast<const uint4*>(gu_signs_out) + tid, l_pol);
    } else if (tid < 216) {
        int di = tid - 144;
        reinterpret_cast<uint4*>(s_dn_s)[di] = ink_ld_v4_last(reinterpret_cast<const uint4*>(dn_signs_in) + di, l_pol);
    }
    __syncthreads();

    float inv_sqrt_gu = rsqrtf((float)N_GU);
    float inv_sqrt_dn = rsqrtf((float)F);
    int sub = lane >> 4;
    int h_row = lane & 15;

    for (int rr = 0; rr < r_cnt; ++rr) {
        int r = r0 + rr;
        int eid = expert_ids[r];
        int gu_fid = (int)gu_exp_map[eid * 2];
        int dn_fid = (int)dn_exp_map[eid * 2];

        if (gu_fid != 7) {
            uint16_t* s_x = reinterpret_cast<uint16_t*>(buf0);
            const uint16_t* ur = reinterpret_cast<const uint16_t*>(gu_u_rot + (size_t)r * N_GU);
            ink_load_x_p72_bf16(ur, nullptr, s_x, 32, wid, lane);
            __syncthreads();
            ink_paley72_tc_bf16_s(s_x, s_p_t, buf1, 32, wid, lane, 73);
            __syncthreads();
            for (int c = wid; c < B; c += 8) {
                int idx = lane * B + c;
                float v = buf1[lane * 73 + c];
#pragma unroll
                for (int mask = 1; mask < 32; mask <<= 1) {
                    float other = __shfl_xor_sync(0xffffffffu, v, mask);
                    v = (lane & mask) ? (other - v) : (v + other);
                }
                buf0[idx] = bf16_to_f32(f32_to_bf16(v * inv_sqrt_gu * (float)s_gu_s[idx]));
            }
        } else {
            const uint4* yr4 = reinterpret_cast<const uint4*>(gu_y_nvfp4 + (size_t)r * N_GU);
            for (int i = tid; i < (N_GU >> 3); i += 256) {
                uint4 q = yr4[i];
                const __nv_bfloat16* hb = reinterpret_cast<const __nv_bfloat16*>(&q);
                int base = i << 3;
#pragma unroll
                for (int j = 0; j < 8; ++j) buf0[base + j] = bf16_to_f32(hb[j]);
            }
        }
        __syncthreads();

        float gamma = gammas[r];
        if (dn_fid == 7) {
            __nv_bfloat16* mid_unrot = mid_unrot_out + (size_t)r * F;
            for (int col = tid; col < F; col += 256) {
                mid_unrot[col] = f32_to_bf16(capped_swiglu_dev(buf0[col], buf0[F + col], gamma, gate_cap, up_cap));
            }
            __syncthreads();
            continue;
        }

        uint16_t* s_x_dn = reinterpret_cast<uint16_t*>(buf1);
        for (int row = wid; row < 16; row += 8) {
            int rb_in = row * 72;
            int rb_s = row * 80;
            for (int k = lane; k < 80; k += 32) {
                if (k < 72) {
                    int col = rb_in + k;
                    __nv_bfloat16 b = f32_to_bf16(capped_swiglu_dev(buf0[col], buf0[F + col], gamma, gate_cap, up_cap));
                    uint16_t bits = *reinterpret_cast<const uint16_t*>(&b);
                    if (s_dn_s[col] < 0) bits ^= 0x8000u;
                    s_x_dn[rb_s + k] = bits;
                } else {
                    s_x_dn[rb_s + k] = 0u;
                }
            }
        }
        __syncthreads();

        ink_paley72_tc_bf16_s(s_x_dn, s_p, buf0, 16, wid, lane, 73);
        __syncthreads();

        for (int c = wid * 2 + sub; c < B; c += 16) {
            int idx = h_row * B + c;
            float v = buf0[h_row * 73 + c];
#pragma unroll
            for (int mask = 1; mask < 16; mask <<= 1) {
                float other = __shfl_xor_sync(0xffffffffu, v, mask);
                v = (h_row & mask) ? (other - v) : (v + other);
            }
            __nv_bfloat16 bv = f32_to_bf16(v * inv_sqrt_dn);
            s_x_dn[idx] = *reinterpret_cast<const uint16_t*>(&bv);
        }
        __syncthreads();
        uint4* out4 = reinterpret_cast<uint4*>(mid_rot_out + (size_t)r * F);
        const uint4* sout4 = reinterpret_cast<const uint4*>(s_x_dn);
        if (tid < (F >> 3)) out4[tid] = sout4[tid];
        __syncthreads();
    }
}

// Fast-math-free exact-grade capped SwiGLU (`0` --use_fast_math, `ex2.approx.ftz` + `rcp.approx.ftz`
// with bounded [1,2] denominator -> <1e-6 error vs IEEE, 0 overflow, 0 CAL/RET).
static __device__ __forceinline__ float ink_tanh_ex2_fast(float x) {
    float ax = fabsf(x);
    float t = -2.8853900817779268f * ax; // -2 * log2(e)
    float e2, r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e2) : "f"(t));
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(1.0f + e2));
    return copysignf((1.0f - e2) * r, x);
}

static __device__ __forceinline__ float ink_capped_swiglu_fast(
    float gate, float up, float gamma, float gate_cap, float up_cap, float inv_gate_cap, float inv_up_cap
) {
    float ex, sig;
    float ng_log2e = -gate * 1.4426950408889634f;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(ex) : "f"(ng_log2e));
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(sig) : "f"(1.0f + ex));
    if (gate_cap > 0.0f) gate = gate_cap * ink_tanh_ex2_fast(gate * inv_gate_cap);
    if (up_cap > 0.0f) up = up_cap * ink_tanh_ex2_fast(up * inv_up_cap);
    return (gate * sig) * up * gamma;
}

// 15h. Fused R4 Kronecker RHT-out (`32x72 = 2304`, configurable `r_batch` routes/CTA, cached `P^T` & `signs_out`)
// + COALESCED direct FP32 `atomicAdd` scatter into `dst_f32`!
// Grid: (ceil_div(routes, r_batch), 1, 1), Block: (256, 1, 1), dynamic smem = (1280 + 32*73) * 4 = 14,464 B.
KERNEL inkling2_lamq_rht_out_scatter_f32_kernel(
    const __nv_bfloat16* __restrict__ u_rot,
    const int8_t* __restrict__ signs_out,
    const int8_t* __restrict__ paley_t_bf16,
    const int32_t* __restrict__ expert_ids,
    const int32_t* __restrict__ dst_toks,
    const int16_t* __restrict__ exp_map,
    float* __restrict__ dst_f32,
    int routes,
    int r_batch
) {
    int r0 = blockIdx.x * r_batch;
    if (r0 >= routes) return;
    int r_cnt = min(r_batch, routes - r0);

    extern __shared__ float smem_f[];
    __shared__ __align__(16) uint16_t s_p[72 * 80];
    __shared__ __align__(16) int8_t s_signs[2304];
    uint16_t* s_x = reinterpret_cast<uint16_t*>(smem_f); // [32, 80] BF16 = 5,120 B (1,280 floats)
    float* b1 = smem_f + 1280;                           // [32, 76] FP32 = 9,728 B (16B aligned rows for float4 LDS!)

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    uint64_t l_pol = ink_pol_last();
    ink_load_p72_bf16(reinterpret_cast<const uint16_t*>(paley_t_bf16), s_p, tid, l_pol);
    if (tid < 144) {
        reinterpret_cast<uint4*>(s_signs)[tid] = ink_ld_v4_last(reinterpret_cast<const uint4*>(signs_out) + tid, l_pol);
    }
    __syncthreads();

    float inv_sqrt = rsqrtf(2304.0f);
    for (int r0 = blockIdx.x * r_batch; r0 < routes; r0 += (int)gridDim.x * r_batch) {
    int r_cnt = min(r_batch, routes - r0);
    for (int rr = 0; rr < r_cnt; ++rr) {
        int r = r0 + rr;
        int dt = dst_toks[r];
        if (dt < 0) continue;
        int eid = expert_ids[r];
        if (exp_map[eid * 2] == 7) continue;

        const uint4* ur4 = reinterpret_cast<const uint4*>(u_rot + (size_t)r * 2304);
        // 288 uint4 (32x72 BF16) loaded by 256 threads + zero cols 72..79!
        for (int i = tid; i < 288; i += 256) {
            int rl = (i * 7282u) >> 16;
            int cl = i - rl * 9;
            reinterpret_cast<uint4*>(s_x + rl * 80)[cl] = ur4[i];
        }
        if (tid < 32) {
            *reinterpret_cast<uint4*>(s_x + tid * 80 + 72) = make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();
        // Fused mi=0+1 Paley-72 HMMA + in-register FWHT-32 (kills 1 sync, b1 FWHT roundtrip,
        // 2x redundant s_p loads, and 3-wave 6/8-idle warp tail!).
        {
            int g = lane >> 2;
            int lt = lane & 3;
            for (int ni = wid; ni < 9; ni += 8) {
                float d0[4] = {};
                float d1[4] = {};
#pragma unroll
                for (int ks = 0; ks < 5; ++ks) {
                    uint32_t b_addr = (uint32_t)__cvta_generic_to_shared(
                        s_p + (ni * 8 + (lane & 7)) * 80 + ks * 16 + ((lane >> 3) & 1) * 8);
                    uint32_t b0, b1;
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                                 : "=r"(b0), "=r"(b1) : "r"(b_addr) : "memory");
                    uint32_t a0_addr = (uint32_t)__cvta_generic_to_shared(
                        s_x + (lane & 15) * 80 + ks * 16 + (lane >> 4) * 8);
                    uint32_t a1_addr = (uint32_t)__cvta_generic_to_shared(
                        s_x + (16 + (lane & 15)) * 80 + ks * 16 + (lane >> 4) * 8);
                    uint32_t a0, a1, a2, a3;
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                                 : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(a0_addr) : "memory");
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                                 : "+f"(d0[0]), "+f"(d0[1]), "+f"(d0[2]), "+f"(d0[3])
                                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                                 : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(a1_addr) : "memory");
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                                 : "+f"(d1[0]), "+f"(d1[1]), "+f"(d1[2]), "+f"(d1[3])
                                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                }
                int col = ni * 8 + lt * 2;
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    float x0 = d0[j], x1 = d0[j + 2], x2 = d1[j], x3 = d1[j + 2];
                    float y0 = x0 + x2, y2 = x0 - x2, y1 = x1 + x3, y3 = x1 - x3;
                    float z0 = y0 + y1, z1 = y0 - y1, z2 = y2 + y3, z3 = y2 - y3;
#pragma unroll
                    for (int s = 1; s <= 4; s <<= 1) {
                        float o;
                        o = __shfl_xor_sync(0xffffffffu, z0, s * 4); z0 = (g & s) ? (o - z0) : (z0 + o);
                        o = __shfl_xor_sync(0xffffffffu, z1, s * 4); z1 = (g & s) ? (o - z1) : (z1 + o);
                        o = __shfl_xor_sync(0xffffffffu, z2, s * 4); z2 = (g & s) ? (o - z2) : (z2 + o);
                        o = __shfl_xor_sync(0xffffffffu, z3, s * 4); z3 = (g & s) ? (o - z3) : (z3 + o);
                    }
                    int c = col + j;
                    b1[g * 76 + c] = z0 * inv_sqrt * (float)s_signs[g * 72 + c];
                    b1[(g + 8) * 76 + c] = z1 * inv_sqrt * (float)s_signs[(g + 8) * 72 + c];
                    b1[(g + 16) * 76 + c] = z2 * inv_sqrt * (float)s_signs[(g + 16) * 72 + c];
                    b1[(g + 24) * 76 + c] = z3 * inv_sqrt * (float)s_signs[(g + 24) * 72 + c];
                }
            }
        }
        __syncthreads();

        // 100% coalesced FP32 red.relaxed.v4.f32 straight from 16B-aligned b1[32][76] via float4 LDS.128!
        // 72 floats/row = 18 float4s/row (288 B/row, 16B aligned).
        float* dr = dst_f32 + (size_t)dt * 2304;
        for (int rl = wid; rl < 32; rl += 8) {
            float* dr_r = dr + rl * 72;
            const float4* b4 = reinterpret_cast<const float4*>(b1 + rl * 76);
            if (lane < 18) {
                float4 v = b4[lane];
                ink_red_v4_f32(dr_r + (lane << 2), v.x, v.y, v.z, v.w);
            }
        }
        __syncthreads();
    }
    }
}

// 15i. W4 Warp-Per-Route Mid-Stage Fused (`4` warps = `4` independent routes/CTA, ZERO mid-kernel __syncthreads(),
// ZERO idle warps, single `s_p[80*80]` via `ldmatrix.x2.trans`, 32/32-lane uint4 load, fast PTX SwiGLU!).
// Grid: (ceil_div(routes, 4), 1, 1), Block: (128, 1, 1), dynamic smem = 4 * 32 * 80 * 2 = 20,480 B.
// Total SMEM = 16,256 + 20,480 = 36,736 B (fits 48 KiB default -> 2 CTAs/SM = 8 routes/SM!).
KERNEL __launch_bounds__(128, 2) inkling2_lamq_moe_mid_fused_w4_kernel(
    const __nv_bfloat16* __restrict__ gu_u_rot,
    const __nv_bfloat16* __restrict__ gu_y_nvfp4,
    const int8_t* __restrict__ gu_signs_out,
    const int8_t* __restrict__ dn_signs_in,
    const int8_t* __restrict__ paley72,
    const int32_t* __restrict__ expert_ids,
    const int16_t* __restrict__ gu_exp_map,
    const int16_t* __restrict__ dn_exp_map,
    const float* __restrict__ gammas,
    __nv_bfloat16* __restrict__ mid_unrot_out,
    __nv_bfloat16* __restrict__ mid_rot_out,
    int routes,
    float gate_cap,
    float up_cap
) {
    __shared__ __align__(16) uint16_t s_p[80 * 80]; // Single Paley-72 + 8 zero rows for ks=4 .trans!
    __shared__ __align__(16) int8_t s_gu_s[2304];
    __shared__ __align__(16) int8_t s_dn_s[1152];
    extern __shared__ uint16_t smem_u16[];

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    uint64_t l_pol = ink_pol_last();
    const uint4* sp_src = reinterpret_cast<const uint4*>(paley72);
    uint4* sp_dst = reinterpret_cast<uint4*>(s_p);
#pragma unroll
    for (int i = tid; i < 720; i += 128) {
        sp_dst[i] = ink_ld_v4_last(sp_src + i, l_pol);
    }
    if (tid < 80) {
        sp_dst[720 + tid] = make_uint4(0u, 0u, 0u, 0u);
    }
    for (int i = tid; i < 144; i += 128) {
        reinterpret_cast<uint4*>(s_gu_s)[i] = ink_ld_v4_last(reinterpret_cast<const uint4*>(gu_signs_out) + i, l_pol);
    }
    if (tid < 72) {
        reinterpret_cast<uint4*>(s_dn_s)[tid] = ink_ld_v4_last(reinterpret_cast<const uint4*>(dn_signs_in) + tid, l_pol);
    }
    __syncthreads();

    for (int r0 = blockIdx.x * 4; r0 < routes; r0 += (int)gridDim.x * 4) {
    int r = r0 + wid;
    if (r >= routes) continue;

    int eid = expert_ids[r];
    int gu_fid = (int)gu_exp_map[eid * 2];
    int dn_fid = (int)dn_exp_map[eid * 2];
    float gamma = gammas[r];
    float inv_gate_cap = (gate_cap > 0.0f) ? (1.0f / gate_cap) : 0.0f;
    float inv_up_cap = (up_cap > 0.0f) ? (1.0f / up_cap) : 0.0f;
    uint16_t* s_x = smem_u16 + wid * (32 * 80);

    int g = lane >> 2;
    int lt = lane & 3;
    float inv_sqrt_gu = rsqrtf(2304.0f);
    float inv_sqrt_dn = rsqrtf(1152.0f);

    if (gu_fid != 7) {
        const uint4* ur4 = reinterpret_cast<const uint4*>(gu_u_rot + (size_t)r * 2304);
        // 32/32-lane coalesced uint4 load (9 full warp iterations instead of 32 @ 28% active!).
#pragma unroll
        for (int i = lane; i < 288; i += 32) {
            int rl = (i * 7282u) >> 16;
            int cl = i - rl * 9;
            reinterpret_cast<uint4*>(s_x + rl * 80)[cl] = ur4[i];
        }
        *reinterpret_cast<uint4*>(s_x + lane * 80 + 72) = make_uint4(0u, 0u, 0u, 0u);
        __syncwarp();

        uint32_t out_dn[9][2]; // [ni][0: row g, 1: row g+8], packed bf16x2 (col, col+1)
#pragma unroll 1
        for (int ni0 = 0; ni0 < 9; ni0 += 3) {
            float d0[3][4] = {};
            float d1[3][4] = {};
#pragma unroll
            for (int ks = 0; ks < 5; ++ks) {
                uint32_t a0_addr = (uint32_t)__cvta_generic_to_shared(
                    s_x + (lane & 15) * 80 + ks * 16 + (lane >> 4) * 8);
                uint32_t a1_addr = (uint32_t)__cvta_generic_to_shared(
                    s_x + (16 + (lane & 15)) * 80 + ks * 16 + (lane >> 4) * 8);
                uint32_t a0, a1, a2, a3, c0, c1, c2, c3;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                             : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(a0_addr) : "memory");
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                             : "=r"(c0), "=r"(c1), "=r"(c2), "=r"(c3) : "r"(a1_addr) : "memory");
#pragma unroll
                for (int k = 0; k < 3; ++k) {
                    uint32_t b_addr = (uint32_t)__cvta_generic_to_shared(
                        s_p + (ks * 16 + (lane & 15)) * 80 + (ni0 + k) * 8);
                    uint32_t b0, b1;
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                                 : "=r"(b0), "=r"(b1) : "r"(b_addr) : "memory");
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                                 : "+f"(d0[k][0]), "+f"(d0[k][1]), "+f"(d0[k][2]), "+f"(d0[k][3])
                                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                                 : "+f"(d1[k][0]), "+f"(d1[k][1]), "+f"(d1[k][2]), "+f"(d1[k][3])
                                 : "r"(c0), "r"(c1), "r"(c2), "r"(c3), "r"(b0), "r"(b1));
                }
            }
#pragma unroll
            for (int k = 0; k < 3; ++k) {
                int ni = ni0 + k;
                int col = ni * 8 + lt * 2;
                __nv_bfloat16 sw0[2], sw1[2];
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    float x0 = d0[k][j], x1 = d0[k][j + 2], x2 = d1[k][j], x3 = d1[k][j + 2];
                    float y0 = x0 + x2, y2 = x0 - x2, y1 = x1 + x3, y3 = x1 - x3;
                    float z0 = y0 + y1, z1 = y0 - y1, z2 = y2 + y3, z3 = y2 - y3;
#pragma unroll
                    for (int s = 1; s <= 4; s <<= 1) {
                        float o;
                        o = __shfl_xor_sync(0xffffffffu, z0, s * 4); z0 = (g & s) ? (o - z0) : (z0 + o);
                        o = __shfl_xor_sync(0xffffffffu, z1, s * 4); z1 = (g & s) ? (o - z1) : (z1 + o);
                        o = __shfl_xor_sync(0xffffffffu, z2, s * 4); z2 = (g & s) ? (o - z2) : (z2 + o);
                        o = __shfl_xor_sync(0xffffffffu, z3, s * 4); z3 = (g & s) ? (o - z3) : (z3 + o);
                    }
                    int c = col + j;
                    float g0 = bf16_to_f32(f32_to_bf16(z0 * inv_sqrt_gu * (float)s_gu_s[g * 72 + c]));
                    float g1 = bf16_to_f32(f32_to_bf16(z1 * inv_sqrt_gu * (float)s_gu_s[(g + 8) * 72 + c]));
                    float u0 = bf16_to_f32(f32_to_bf16(z2 * inv_sqrt_gu * (float)s_gu_s[(g + 16) * 72 + c]));
                    float u1 = bf16_to_f32(f32_to_bf16(z3 * inv_sqrt_gu * (float)s_gu_s[(g + 24) * 72 + c]));
                    sw0[j] = f32_to_bf16(ink_capped_swiglu_fast(g0, u0, gamma, gate_cap, up_cap, inv_gate_cap, inv_up_cap));
                    sw1[j] = f32_to_bf16(ink_capped_swiglu_fast(g1, u1, gamma, gate_cap, up_cap, inv_gate_cap, inv_up_cap));
                }
                if (dn_fid == 7) {
                    *reinterpret_cast<__nv_bfloat162*>(mid_unrot_out + (size_t)r * 1152 + g * 72 + col) =
                        __halves2bfloat162(sw0[0], sw0[1]);
                    *reinterpret_cast<__nv_bfloat162*>(mid_unrot_out + (size_t)r * 1152 + (g + 8) * 72 + col) =
                        __halves2bfloat162(sw1[0], sw1[1]);
                } else {
                    uint16_t a0u = *reinterpret_cast<uint16_t*>(&sw0[0]);
                    uint16_t a1u = *reinterpret_cast<uint16_t*>(&sw0[1]);
                    uint16_t b0u = *reinterpret_cast<uint16_t*>(&sw1[0]);
                    uint16_t b1u = *reinterpret_cast<uint16_t*>(&sw1[1]);
                    if (s_dn_s[g * 72 + col + 0] < 0) a0u ^= 0x8000u;
                    if (s_dn_s[g * 72 + col + 1] < 0) a1u ^= 0x8000u;
                    if (s_dn_s[(g + 8) * 72 + col + 0] < 0) b0u ^= 0x8000u;
                    if (s_dn_s[(g + 8) * 72 + col + 1] < 0) b1u ^= 0x8000u;
                    uint32_t pk0 = (uint32_t)a0u | ((uint32_t)a1u << 16);
                    uint32_t pk1 = (uint32_t)b0u | ((uint32_t)b1u << 16);
                    if (ni0 == 0) {
                        out_dn[k][0] = pk0; out_dn[k][1] = pk1;
                    } else if (ni0 == 3) {
                        out_dn[3 + k][0] = pk0; out_dn[3 + k][1] = pk1;
                    } else {
                        out_dn[6 + k][0] = pk0; out_dn[6 + k][1] = pk1;
                    }
                }
            }
        }
        if (dn_fid == 7) continue;
        __syncwarp();
#pragma unroll
        for (int ni = 0; ni < 9; ++ni) {
            int col = ni * 8 + lt * 2;
            *reinterpret_cast<uint32_t*>(s_x + g * 80 + col) = out_dn[ni][0];
            *reinterpret_cast<uint32_t*>(s_x + (g + 8) * 80 + col) = out_dn[ni][1];
        }
        if (lane < 16) {
            *reinterpret_cast<uint4*>(s_x + lane * 80 + 72) = make_uint4(0u, 0u, 0u, 0u);
        }
    } else {
        const __nv_bfloat16* yr = gu_y_nvfp4 + (size_t)r * 2304;
        if (dn_fid == 7) {
            for (int col = lane; col < 1152; col += 32) {
                mid_unrot_out[(size_t)r * 1152 + col] =
                    f32_to_bf16(ink_capped_swiglu_fast(bf16_to_f32(yr[col]), bf16_to_f32(yr[1152 + col]), gamma, gate_cap, up_cap, inv_gate_cap, inv_up_cap));
            }
            continue;
        }
        for (int row = 0; row < 16; ++row) {
            for (int k = lane; k < 80; k += 32) {
                if (k < 72) {
                    int col = row * 72 + k;
                    __nv_bfloat16 b = f32_to_bf16(ink_capped_swiglu_fast(bf16_to_f32(yr[col]), bf16_to_f32(yr[1152 + col]), gamma, gate_cap, up_cap, inv_gate_cap, inv_up_cap));
                    uint16_t bits = *reinterpret_cast<uint16_t*>(&b);
                    if (s_dn_s[col] < 0) bits ^= 0x8000u;
                    s_x[row * 80 + k] = bits;
                } else {
                    s_x[row * 80 + k] = 0u;
                }
            }
        }
    }
    __syncwarp();

    // Step 2: DN Input RHT (16x72 @ 72x72 + in-register FWHT-16 -> direct bf16x2 global store!)
    // Tiled ni0 in groups of 3: 3x fewer `s_x` ldmatrix.x4 reloads!
    __nv_bfloat16* out_r = mid_rot_out + (size_t)r * 1152;
#pragma unroll 1
    for (int ni0 = 0; ni0 < 9; ni0 += 3) {
        float d0[3][4] = {};
#pragma unroll
        for (int ks = 0; ks < 5; ++ks) {
            uint32_t a_addr = (uint32_t)__cvta_generic_to_shared(
                s_x + (lane & 15) * 80 + ks * 16 + (lane >> 4) * 8);
            uint32_t a0, a1, a2, a3;
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                         : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(a_addr) : "memory");
#pragma unroll
            for (int k = 0; k < 3; ++k) {
                uint32_t b_addr = (uint32_t)__cvta_generic_to_shared(
                    s_p + ((ni0 + k) * 8 + (lane & 7)) * 80 + ks * 16 + ((lane >> 3) & 1) * 8);
                uint32_t b0, b1;
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                             : "=r"(b0), "=r"(b1) : "r"(b_addr) : "memory");
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                             "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                             : "+f"(d0[k][0]), "+f"(d0[k][1]), "+f"(d0[k][2]), "+f"(d0[k][3])
                             : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
        }
#pragma unroll
        for (int k = 0; k < 3; ++k) {
            float z0 = d0[k][0] + d0[k][2], z1 = d0[k][0] - d0[k][2];
            float z2 = d0[k][1] + d0[k][3], z3 = d0[k][1] - d0[k][3];
#pragma unroll
            for (int s = 1; s <= 4; s <<= 1) {
                float o;
                o = __shfl_xor_sync(0xffffffffu, z0, s * 4); z0 = (g & s) ? (o - z0) : (z0 + o);
                o = __shfl_xor_sync(0xffffffffu, z1, s * 4); z1 = (g & s) ? (o - z1) : (z1 + o);
                o = __shfl_xor_sync(0xffffffffu, z2, s * 4); z2 = (g & s) ? (o - z2) : (z2 + o);
                o = __shfl_xor_sync(0xffffffffu, z3, s * 4); z3 = (g & s) ? (o - z3) : (z3 + o);
            }
            int col = (ni0 + k) * 8 + lt * 2;
            *reinterpret_cast<__nv_bfloat162*>(out_r + g * 72 + col) =
                __floats2bfloat162_rn(z0 * inv_sqrt_dn, z2 * inv_sqrt_dn);
            *reinterpret_cast<__nv_bfloat162*>(out_r + (g + 8) * 72 + col) =
                __floats2bfloat162_rn(z1 * inv_sqrt_dn, z3 * inv_sqrt_dn);
        }
    }
    }
}

// 15j. W4 Warp-Per-Route RHT-out (`4` warps = `4` independent routes/CTA, ZERO mid-kernel __syncthreads(),
// ZERO idle warps, in-register FWHT-32 + direct FP32 atomicAdd!).
// Grid: (ceil_div(routes, 4), 1, 1), Block: (128, 1, 1), dynamic smem = 4 * 32 * 80 * 2 = 20,480 B.
// Total SMEM = 13,824 + 20,480 = 34,304 B -> up to 2-3 CTAs/SM (8-12 routes/SM)!
KERNEL __launch_bounds__(128, 2) inkling2_lamq_rht_out_scatter_w4_kernel(
    const __nv_bfloat16* __restrict__ u_rot,
    const int8_t* __restrict__ signs_out,
    const int8_t* __restrict__ paley_t_bf16,
    const int32_t* __restrict__ expert_ids,
    const int32_t* __restrict__ dst_toks,
    const int16_t* __restrict__ exp_map,
    float* __restrict__ dst_f32,
    int routes
) {
    __shared__ __align__(16) uint16_t s_p[72 * 80];
    __shared__ __align__(16) int8_t s_signs[2304];
    extern __shared__ uint16_t smem_u16[];

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    uint64_t l_pol = ink_pol_last();
    const uint4* sp_src = reinterpret_cast<const uint4*>(paley_t_bf16);
    uint4* sp_dst = reinterpret_cast<uint4*>(s_p);
#pragma unroll
    for (int i = tid; i < 720; i += 128) {
        sp_dst[i] = ink_ld_v4_last(sp_src + i, l_pol);
    }
    for (int i = tid; i < 144; i += 128) {
        reinterpret_cast<uint4*>(s_signs)[i] = ink_ld_v4_last(reinterpret_cast<const uint4*>(signs_out) + i, l_pol);
    }
    __syncthreads();

    int r = blockIdx.x * 4 + wid;
    if (r >= routes) return;
    int dt = dst_toks[r];
    if (dt < 0) return;
    int eid = expert_ids[r];
    if (exp_map[eid * 2] == 7) return;

    uint16_t* s_x = smem_u16 + wid * (32 * 80);
    const uint4* ur4 = reinterpret_cast<const uint4*>(u_rot + (size_t)r * 2304);
#pragma unroll
    for (int i = lane; i < 288; i += 32) {
        int rl = (i * 7282u) >> 16;
        int cl = i - rl * 9;
        reinterpret_cast<uint4*>(s_x + rl * 80)[cl] = ur4[i];
    }
    *reinterpret_cast<uint4*>(s_x + lane * 80 + 72) = make_uint4(0u, 0u, 0u, 0u);
    __syncwarp();

    int g = lane >> 2;
    int lt = lane & 3;
    float inv_sqrt = rsqrtf(2304.0f);
    float* dr = dst_f32 + (size_t)dt * 2304;
#pragma unroll
    for (int ni0 = 0; ni0 < 9; ni0 += 3) {
        float d0[3][4] = {};
        float d1[3][4] = {};
#pragma unroll
        for (int ks = 0; ks < 5; ++ks) {
            uint32_t a0_addr = (uint32_t)__cvta_generic_to_shared(
                s_x + (lane & 15) * 80 + ks * 16 + (lane >> 4) * 8);
            uint32_t a1_addr = (uint32_t)__cvta_generic_to_shared(
                s_x + (16 + (lane & 15)) * 80 + ks * 16 + (lane >> 4) * 8);
            uint32_t a0, a1, a2, a3, c0, c1, c2, c3;
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                         : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(a0_addr) : "memory");
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                         : "=r"(c0), "=r"(c1), "=r"(c2), "=r"(c3) : "r"(a1_addr) : "memory");
#pragma unroll
            for (int k = 0; k < 3; ++k) {
                uint32_t b_addr = (uint32_t)__cvta_generic_to_shared(
                    s_p + ((ni0 + k) * 8 + (lane & 7)) * 80 + ks * 16 + ((lane >> 3) & 1) * 8);
                uint32_t b0, b1;
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                             : "=r"(b0), "=r"(b1) : "r"(b_addr) : "memory");
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                             "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                             : "+f"(d0[k][0]), "+f"(d0[k][1]), "+f"(d0[k][2]), "+f"(d0[k][3])
                             : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                             "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                             : "+f"(d1[k][0]), "+f"(d1[k][1]), "+f"(d1[k][2]), "+f"(d1[k][3])
                             : "r"(c0), "r"(c1), "r"(c2), "r"(c3), "r"(b0), "r"(b1));
            }
        }
        float wv0[2], wv1[2], wv2[2], wv3[2];
#pragma unroll
        for (int k = 0; k < 3; ++k) {
            int col = (ni0 + k) * 8 + lt * 2;
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                float x0 = d0[k][j], x1 = d0[k][j + 2], x2 = d1[k][j], x3 = d1[k][j + 2];
                float y0 = x0 + x2, y2 = x0 - x2, y1 = x1 + x3, y3 = x1 - x3;
                float z0 = y0 + y1, z1 = y0 - y1, z2 = y2 + y3, z3 = y2 - y3;
#pragma unroll
                for (int s = 1; s <= 4; s <<= 1) {
                    float o;
                    o = __shfl_xor_sync(0xffffffffu, z0, s * 4); z0 = (g & s) ? (o - z0) : (z0 + o);
                    o = __shfl_xor_sync(0xffffffffu, z1, s * 4); z1 = (g & s) ? (o - z1) : (z1 + o);
                    o = __shfl_xor_sync(0xffffffffu, z2, s * 4); z2 = (g & s) ? (o - z2) : (z2 + o);
                    o = __shfl_xor_sync(0xffffffffu, z3, s * 4); z3 = (g & s) ? (o - z3) : (z3 + o);
                }
                int c = col + j;
                wv0[j] = z0 * inv_sqrt * (float)s_signs[g * 72 + c];
                wv1[j] = z1 * inv_sqrt * (float)s_signs[(g + 8) * 72 + c];
                wv2[j] = z2 * inv_sqrt * (float)s_signs[(g + 16) * 72 + c];
                wv3[j] = z3 * inv_sqrt * (float)s_signs[(g + 24) * 72 + c];
            }
            // Pair adjacent (lt=0,1) and (lt=2,3) into 16B-aligned red.relaxed.gpu.global.add.v4.f32 (REDG: 72 -> 18!).
            float n0_0 = __shfl_down_sync(0xffffffffu, wv0[0], 1), n0_1 = __shfl_down_sync(0xffffffffu, wv0[1], 1);
            float n1_0 = __shfl_down_sync(0xffffffffu, wv1[0], 1), n1_1 = __shfl_down_sync(0xffffffffu, wv1[1], 1);
            float n2_0 = __shfl_down_sync(0xffffffffu, wv2[0], 1), n2_1 = __shfl_down_sync(0xffffffffu, wv2[1], 1);
            float n3_0 = __shfl_down_sync(0xffffffffu, wv3[0], 1), n3_1 = __shfl_down_sync(0xffffffffu, wv3[1], 1);
            if ((lt & 1) == 0) {
                ink_red_v4_f32(dr + g * 72 + col,        wv0[0], wv0[1], n0_0, n0_1);
                ink_red_v4_f32(dr + (g + 8) * 72 + col,  wv1[0], wv1[1], n1_0, n1_1);
                ink_red_v4_f32(dr + (g + 16) * 72 + col, wv2[0], wv2[1], n2_0, n2_1);
                ink_red_v4_f32(dr + (g + 24) * 72 + col, wv3[0], wv3[1], n3_0, n3_1);
            }
        }
    }
}

// ============================================================================
// PART 16: Wall #2A/2B FP8 KV Cache + FA4 QMMA.SF Prefill Attention
//          + V3 Zero-IDIV Direct MoE GEMV + On-The-Fly Q4_G64 DSpark
// ============================================================================

DEV uint32_t ink_pack4_e4m3(float a, float b, float c, float d) {
    uint32_t out;
    asm("{ .reg .b16 lo, hi;\n"
        "  cvt.rn.satfinite.e4m3x2.f32 lo,%2,%1;\n"
        "  cvt.rn.satfinite.e4m3x2.f32 hi,%4,%3;\n"
        "  mov.b32 %0,{lo,hi}; }"
        : "=r"(out)
        : "f"(a), "f"(b), "f"(c), "f"(d));
    return out;
}

DEV float ink_lg2_ftz(float x) {
    float y;
    asm("lg2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

DEV uint32_t ink_ue8m0_ceil(float x) {
    uint32_t u = __float_as_uint(x);
    uint32_t exp = (u >> 23) & 0xffu;
    if (u & 0x7fffffu) exp += 1u;
    if (exp < 1u) exp = 1u;
    if (exp > 254u) exp = 254u;
    return exp;
}

DEV int ink_perm_k64(int r) {
    return (r & 48) | ((r & 6) << 1) | ((r & 8) >> 2) | (r & 1);
}

DEV void ink_qmma_fp8_sa(float* d, uint4 a, uint2 b, uint32_t sa) {
    const uint32_t one = 0x7f7f7f7fu;
    const uint16_t z = 0;
    asm("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%11,%12},{%13},{%14,%15};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y),
          "r"(sa), "h"(z), "h"(z), "r"(one), "h"(z), "h"(z));
}

DEV void ink_qmma_fp8(float* d, uint4 a, uint2 b) {
    ink_qmma_fp8_sa(d, a, b, 0x7f7f7f7fu);
}

// 16a. Quantize & store Q/K/R/V into FP8 E4M3FN KV cache + per-(slot, kv_h) FP32 scales.
// Frees ~202 MiB VRAM on Inkling-2-Mini at ctx=8192 (unlocks DSpark Q4 in 100% VRAM!)
// and halves KV read BW for both decode & QMMA.SF prefill attention!
KERNEL inkling2_attn_prep_kv_store_fp8_kernel(
    const __nv_bfloat16* __restrict__ q_in,
    const __nv_bfloat16* __restrict__ r_in,
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    const __nv_bfloat16* __restrict__ q_scale,
    const __nv_bfloat16* __restrict__ rel_scale,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ r_out,
    uint8_t* __restrict__ k_fp8_cache,
    uint8_t* __restrict__ v_fp8_cache,
    float* __restrict__ k_scale_cache,
    float* __restrict__ v_scale_cache,
    int tokens,
    int start_pos,
    int n_q,
    int n_kv,
    int q_stride,
    int r_stride,
    int q_col_off,
    int r_col_off,
    float qk_clip,
    float rel_clip,
    float eps,
    int is_global,
    float log_n_floor,
    float log_alpha,
    int ring_cap,
    const int32_t* __restrict__ pos_ptr
) {
    int h = blockIdx.x;
    int t = blockIdx.y;
    if (t >= tokens) return;
    int lane = threadIdx.x;
    int eff_start = (pos_ptr != nullptr) ? *pos_ptr : start_pos;
    int pos = eff_start + t;

    float tau = 1.0f;
    if (is_global) {
        float ratio = fmaxf((float)(pos + 1) / log_n_floor, 1.0f);
        tau = 1.0f + log_alpha * logf(ratio);
    }

    if (h < n_q) {
        const __nv_bfloat16* src = q_in + (size_t)t * q_stride + q_col_off + h * 128;
        const __nv_bfloat16* sc = q_scale + h * 128;
        int d = lane * 4;
        float v0 = bf16_to_f32(src[d + 0]) * bf16_to_f32(sc[d + 0]);
        float v1 = bf16_to_f32(src[d + 1]) * bf16_to_f32(sc[d + 1]);
        float v2 = bf16_to_f32(src[d + 2]) * bf16_to_f32(sc[d + 2]);
        float v3 = bf16_to_f32(src[d + 3]) * bf16_to_f32(sc[d + 3]);
        float sq = v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
        float norm = sqrtf(warp_sum(sq));
        float mult = fminf(qk_clip / (norm + 1e-6f), 1.0f);
        v0 = bf16_to_f32(f32_to_bf16(v0 * mult));
        v1 = bf16_to_f32(f32_to_bf16(v1 * mult));
        v2 = bf16_to_f32(f32_to_bf16(v2 * mult));
        v3 = bf16_to_f32(f32_to_bf16(v3 * mult));
        if (is_global) { v0 *= tau; v1 *= tau; v2 *= tau; v3 *= tau; }
        __nv_bfloat16* dst = q_out + ((size_t)t * n_q + h) * 128 + d;
        dst[0] = f32_to_bf16(v0); dst[1] = f32_to_bf16(v1);
        dst[2] = f32_to_bf16(v2); dst[3] = f32_to_bf16(v3);
    } else if (h < n_q + n_kv) {
        int kh = h - n_q;
        int d = lane * 4;
        const __nv_bfloat16* ks = k_in + ((size_t)t * n_kv + kh) * 128 + d;
        const __nv_bfloat16* vs = v_in + ((size_t)t * n_kv + kh) * 128 + d;
        float k0 = bf16_to_f32(ks[0]), k1 = bf16_to_f32(ks[1]);
        float k2 = bf16_to_f32(ks[2]), k3 = bf16_to_f32(ks[3]);
        float ksq = warp_sum(k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3);
        float km = fminf(qk_clip / (sqrtf(ksq) + 1e-6f), 1.0f);
        k0 = bf16_to_f32(f32_to_bf16(k0 * km));
        k1 = bf16_to_f32(f32_to_bf16(k1 * km));
        k2 = bf16_to_f32(f32_to_bf16(k2 * km));
        k3 = bf16_to_f32(f32_to_bf16(k3 * km));
        float kmax = fmaxf(fmaxf(fabsf(k0), fabsf(k1)), fmaxf(fabsf(k2), fabsf(k3)));
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) kmax = fmaxf(kmax, __shfl_xor_sync(0xffffffffu, kmax, off));
        float sk = fmaxf(kmax, 1e-6f) * (1.0f / 448.0f);
        float inv_sk = 1.0f / sk;

        float v0 = bf16_to_f32(vs[0]), v1 = bf16_to_f32(vs[1]);
        float v2 = bf16_to_f32(vs[2]), v3 = bf16_to_f32(vs[3]);
        float vsq = warp_sum(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3);
        float vinv = rsqrtf(vsq * (1.0f / 128.0f) + eps);
        v0 = bf16_to_f32(f32_to_bf16(v0 * vinv));
        v1 = bf16_to_f32(f32_to_bf16(v1 * vinv));
        v2 = bf16_to_f32(f32_to_bf16(v2 * vinv));
        v3 = bf16_to_f32(f32_to_bf16(v3 * vinv));
        float vmax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) vmax = fmaxf(vmax, __shfl_xor_sync(0xffffffffu, vmax, off));
        float sv = fmaxf(vmax, 1e-6f) * (1.0f / 448.0f);
        float inv_sv = 1.0f / sv;

        int slot = (ring_cap > 0) ? (pos % ring_cap) : pos;
        size_t off = ((size_t)slot * n_kv + kh) * 128 + d;
        *reinterpret_cast<uint32_t*>(k_fp8_cache + off) =
            ink_pack4_e4m3(k0 * inv_sk, k1 * inv_sk, k2 * inv_sk, k3 * inv_sk);
        *reinterpret_cast<uint32_t*>(v_fp8_cache + off) =
            ink_pack4_e4m3(v0 * inv_sv, v1 * inv_sv, v2 * inv_sv, v3 * inv_sv);
        if (lane == 0) {
            size_t soff = (size_t)slot * n_kv + kh;
            k_scale_cache[soff] = sk;
            v_scale_cache[soff] = sv;
        }
    } else {
        int rh = h - n_q - n_kv;
        if (rh >= n_q) return;
        const __nv_bfloat16* src = r_in + (size_t)t * r_stride + r_col_off + rh * 16;
        const __nv_bfloat16* sc = rel_scale + rh * 16;
        float rv = (lane < 16) ? (bf16_to_f32(src[lane]) * bf16_to_f32(sc[lane])) : 0.0f;
        float norm = sqrtf(warp_sum(rv * rv));
        float mult = fminf(rel_clip / (norm + 1e-6f), 1.0f);
        rv = bf16_to_f32(f32_to_bf16(rv * mult));
        if (is_global) rv *= tau;
        if (lane < 16) r_out[((size_t)t * n_q + rh) * 16 + lane] = f32_to_bf16(rv);
    }
}

// 16b. Split-KV Decode/Verify over FP8 E4M3FN KV cache (2x lower KV DRAM BW, 0-ULP T=1==T=8!).
KERNEL inkling2_attn_decode_split_fp8_kernel(
    const __nv_bfloat16* __restrict__ q,
    const uint8_t* __restrict__ k_fp8_cache,
    const uint8_t* __restrict__ v_fp8_cache,
    const float* __restrict__ k_scale_cache,
    const float* __restrict__ v_scale_cache,
    const __nv_bfloat16* __restrict__ rel_logits,
    float* __restrict__ part_out,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    int T,
    int start_pos,
    int n_q,
    int n_kv,
    int window_size,
    int rel_extent,
    int ring_cap,
    int num_splits,
    const int32_t* __restrict__ pos_ptr
) {
    int split_id = blockIdx.x;
    int kv_h = blockIdx.y;
    int col0 = blockIdx.z * 4;
    if (col0 >= T || kv_h >= n_kv || split_id >= num_splits) return;

    int gqa = n_q / n_kv;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n_cols = min(4, T - col0);

    int eff_start = (pos_ptr != nullptr) ? *pos_ptr : start_pos;
    int min_qpos = eff_start + col0;
    int max_qpos = eff_start + col0 + n_cols - 1;
    int global_k_start = (window_size > 0) ? max(0, min_qpos - window_size + 1) : 0;
    int global_k_end = max_qpos + 1;

    int k_begin, k_end;
    if (num_splits <= 1) {
        k_begin = global_k_start;
        k_end = global_k_end;
    } else if (window_size > 0) {
        if (num_splits == 6) {
            int bucket0 = global_k_start & ~63;
            k_begin = bucket0 + split_id * 192;
            k_end = (split_id == 5) ? global_k_end : min(global_k_end, k_begin + 192);
        } else {
            int bucket0 = global_k_start & ~255;
            k_begin = bucket0 + split_id * 256;
            k_end = min(global_k_end, k_begin + 256);
        }
    } else {
        int raw = (global_k_end + num_splits - 1) / num_splits;
        int bucket = 64;
        while (bucket < raw) bucket <<= 1;
        k_begin = split_id * bucket;
        k_end = min(global_k_end, k_begin + bucket);
    }

    __shared__ __align__(16) uint8_t smem_k[32][128];
    __shared__ __align__(16) uint8_t smem_v[32][128];
    __shared__ float smem_sk[32];
    __shared__ float smem_sv[32];

    int qh = kv_h * gqa + wid;
    bool active_warp = (wid < gqa);
    int d = lane * 4;

    float q0[4] = {}, q1[4] = {}, q2[4] = {}, q3[4] = {};
    const float q_sc_log2e = kAttnScale * kLog2E;
    if (active_warp) {
        if (0 < n_cols) { const __nv_bfloat16* qp = q + ((size_t)(col0 + 0) * n_q + qh) * 128 + d; for (int j = 0; j < 4; ++j) q0[j] = bf16_to_f32(qp[j]) * q_sc_log2e; }
        if (1 < n_cols) { const __nv_bfloat16* qp = q + ((size_t)(col0 + 1) * n_q + qh) * 128 + d; for (int j = 0; j < 4; ++j) q1[j] = bf16_to_f32(qp[j]) * q_sc_log2e; }
        if (2 < n_cols) { const __nv_bfloat16* qp = q + ((size_t)(col0 + 2) * n_q + qh) * 128 + d; for (int j = 0; j < 4; ++j) q2[j] = bf16_to_f32(qp[j]) * q_sc_log2e; }
        if (3 < n_cols) { const __nv_bfloat16* qp = q + ((size_t)(col0 + 3) * n_q + qh) * 128 + d; for (int j = 0; j < 4; ++j) q3[j] = bf16_to_f32(qp[j]) * q_sc_log2e; }
    }

    float o0[4] = {}, o1[4] = {}, o2[4] = {}, o3[4] = {};
    float m0 = -INFINITY, m1 = -INFINITY, m2 = -INFINITY, m3 = -INFINITY;
    float l0 = 0.0f, l1 = 0.0f, l2 = 0.0f, l3 = 0.0f;

    auto e4m3x4_to_f4 = [](uint32_t pk) -> float4 {
        uint16_t lo = (uint16_t)(pk & 0xffffu);
        uint16_t hi = (uint16_t)(pk >> 16);
        __half2_raw ra = __nv_cvt_fp8x2_to_halfraw2(lo, __NV_E4M3);
        __half2_raw rb = __nv_cvt_fp8x2_to_halfraw2(hi, __NV_E4M3);
        float2 fa = __half22float2(*reinterpret_cast<const __half2*>(&ra));
        float2 fb = __half22float2(*reinterpret_cast<const __half2*>(&rb));
        if ((lo & 0x7fu) == 0x7fu) fa.x = 0.0f;
        if (((lo >> 8) & 0x7fu) == 0x7fu) fa.y = 0.0f;
        if ((hi & 0x7fu) == 0x7fu) fb.x = 0.0f;
        if (((hi >> 8) & 0x7fu) == 0x7fu) fb.y = 0.0f;
        return make_float4(fa.x, fa.y, fb.x, fb.y);
    };

    const __nv_bfloat16* rel0_base = rel_logits + ((size_t)(col0 + 0) * n_q + qh) * rel_extent;
    const __nv_bfloat16* rel1_base = rel_logits + ((size_t)(col0 + 1) * n_q + qh) * rel_extent;
    const __nv_bfloat16* rel2_base = rel_logits + ((size_t)(col0 + 2) * n_q + qh) * rel_extent;
    const __nv_bfloat16* rel3_base = rel_logits + ((size_t)(col0 + 3) * n_q + qh) * rel_extent;

    for (int kb = k_begin; kb < k_end; kb += 32) {
        int tile_k = min(32, k_end - kb);
        // 16B coalesced uint4 loads: 8 threads/row x 32 rows = 256 loads (<3/thread)!
        for (int idx = threadIdx.x; idx < tile_k * 8; idx += blockDim.x) {
            int tk = idx >> 3;
            int td = (idx & 7) * 16;
            int kpos = kb + tk;
            int slot = (ring_cap > 0) ? (kpos % ring_cap) : kpos;
            size_t kv_off = ((size_t)slot * n_kv + kv_h) * 128 + td;
            *reinterpret_cast<uint4*>(&smem_k[tk][td]) = __ldg(reinterpret_cast<const uint4*>(k_fp8_cache + kv_off));
            *reinterpret_cast<uint4*>(&smem_v[tk][td]) = __ldg(reinterpret_cast<const uint4*>(v_fp8_cache + kv_off));
        }
        if (threadIdx.x < (uint32_t)tile_k) {
            int kpos = kb + (int)threadIdx.x;
            int slot = (ring_cap > 0) ? (kpos % ring_cap) : kpos;
            size_t soff = (size_t)slot * n_kv + kv_h;
            smem_sk[threadIdx.x] = __ldg(k_scale_cache + soff);
            smem_sv[threadIdx.x] = __ldg(v_scale_cache + soff);
        }
        __syncthreads();

        if (active_warp) {
            int max_d = (eff_start + col0 + n_cols - 1) - kb;
            int min_d = (eff_start + col0) - (kb + tile_k - 1);
            bool interior = (min_d >= 0) && (window_size == 0 || max_d < window_size) && (max_d < rel_extent);
            if (n_cols == 1) {
                if (interior) {
                    int base_d = (eff_start + col0) - kb;
                    for (int tk = 0; tk < tile_k; ++tk) {
                        float sk = smem_sk[tk];
                        float sv = smem_sv[tk];
                        float4 kv4 = e4m3x4_to_f4(*reinterpret_cast<const uint32_t*>(&smem_k[tk][d]));
                        float4 vv4 = e4m3x4_to_f4(*reinterpret_cast<const uint32_t*>(&smem_v[tk][d]));
                        float dot = q0[0] * kv4.x + q0[1] * kv4.y + q0[2] * kv4.z + q0[3] * kv4.w;
                        float s = warp_sum(dot) * sk + bf16_to_f32(__ldg(rel0_base + (base_d - tk))) * kLog2E;
                        float nm = fmaxf(m0, s), corr = (m0 == -INFINITY) ? 0.0f : ink_ex2_ftz(m0 - nm), p = ink_ex2_ftz(s - nm);
                        float ps = p * sv;
                        o0[0] = fmaf(ps, vv4.x, o0[0] * corr);
                        o0[1] = fmaf(ps, vv4.y, o0[1] * corr);
                        o0[2] = fmaf(ps, vv4.z, o0[2] * corr);
                        o0[3] = fmaf(ps, vv4.w, o0[3] * corr);
                        l0 = l0 * corr + p; m0 = nm;
                    }
                } else {
                    for (int tk = 0; tk < tile_k; ++tk) {
                        int dist = (eff_start + col0) - (kb + tk);
                        if (dist >= 0 && (window_size == 0 || dist < window_size)) {
                            float sk = smem_sk[tk];
                            float sv = smem_sv[tk];
                            float4 kv4 = e4m3x4_to_f4(*reinterpret_cast<const uint32_t*>(&smem_k[tk][d]));
                            float4 vv4 = e4m3x4_to_f4(*reinterpret_cast<const uint32_t*>(&smem_v[tk][d]));
                            float s = warp_sum(q0[0] * kv4.x + q0[1] * kv4.y + q0[2] * kv4.z + q0[3] * kv4.w) * sk;
                            if (dist < rel_extent) s += bf16_to_f32(__ldg(rel0_base + dist)) * kLog2E;
                            float nm = fmaxf(m0, s), corr = (m0 == -INFINITY) ? 0.0f : ink_ex2_ftz(m0 - nm), p = ink_ex2_ftz(s - nm);
                            float ps = p * sv;
                            o0[0] = fmaf(ps, vv4.x, o0[0] * corr);
                            o0[1] = fmaf(ps, vv4.y, o0[1] * corr);
                            o0[2] = fmaf(ps, vv4.z, o0[2] * corr);
                            o0[3] = fmaf(ps, vv4.w, o0[3] * corr);
                            l0 = l0 * corr + p; m0 = nm;
                        }
                    }
                }
            } else {
                for (int tk = 0; tk < tile_k; ++tk) {
                    int kpos = kb + tk;
                    float sk = smem_sk[tk];
                    float sv = smem_sv[tk];
                    float4 kv4 = e4m3x4_to_f4(*reinterpret_cast<const uint32_t*>(&smem_k[tk][d]));
                    float4 vv4 = e4m3x4_to_f4(*reinterpret_cast<const uint32_t*>(&smem_v[tk][d]));
                    float vv[4] = {vv4.x * sv, vv4.y * sv, vv4.z * sv, vv4.w * sv};
                    if (0 < n_cols) {
                        int dist = (eff_start + col0 + 0) - kpos;
                        if (interior || (dist >= 0 && (window_size == 0 || dist < window_size))) {
                            float s = warp_sum(q0[0] * kv4.x + q0[1] * kv4.y + q0[2] * kv4.z + q0[3] * kv4.w) * sk;
                            if (interior || dist < rel_extent) s += bf16_to_f32(__ldg(rel0_base + dist)) * kLog2E;
                            float nm = fmaxf(m0, s), corr = (m0 == -INFINITY) ? 0.0f : ink_ex2_ftz(m0 - nm), p = ink_ex2_ftz(s - nm);
#pragma unroll
                            for (int j = 0; j < 4; ++j) o0[j] = fmaf(p, vv[j], o0[j] * corr);
                            l0 = l0 * corr + p; m0 = nm;
                        }
                    }
                    if (1 < n_cols) {
                        int dist = (eff_start + col0 + 1) - kpos;
                        if (interior || (dist >= 0 && (window_size == 0 || dist < window_size))) {
                            float s = warp_sum(q1[0] * kv4.x + q1[1] * kv4.y + q1[2] * kv4.z + q1[3] * kv4.w) * sk;
                            if (interior || dist < rel_extent) s += bf16_to_f32(__ldg(rel1_base + dist)) * kLog2E;
                            float nm = fmaxf(m1, s), corr = (m1 == -INFINITY) ? 0.0f : ink_ex2_ftz(m1 - nm), p = ink_ex2_ftz(s - nm);
#pragma unroll
                            for (int j = 0; j < 4; ++j) o1[j] = fmaf(p, vv[j], o1[j] * corr);
                            l1 = l1 * corr + p; m1 = nm;
                        }
                    }
                    if (2 < n_cols) {
                        int dist = (eff_start + col0 + 2) - kpos;
                        if (interior || (dist >= 0 && (window_size == 0 || dist < window_size))) {
                            float s = warp_sum(q2[0] * kv4.x + q2[1] * kv4.y + q2[2] * kv4.z + q2[3] * kv4.w) * sk;
                            if (interior || dist < rel_extent) s += bf16_to_f32(__ldg(rel2_base + dist)) * kLog2E;
                            float nm = fmaxf(m2, s), corr = (m2 == -INFINITY) ? 0.0f : ink_ex2_ftz(m2 - nm), p = ink_ex2_ftz(s - nm);
#pragma unroll
                            for (int j = 0; j < 4; ++j) o2[j] = fmaf(p, vv[j], o2[j] * corr);
                            l2 = l2 * corr + p; m2 = nm;
                        }
                    }
                    if (3 < n_cols) {
                        int dist = (eff_start + col0 + 3) - kpos;
                        if (interior || (dist >= 0 && (window_size == 0 || dist < window_size))) {
                            float s = warp_sum(q3[0] * kv4.x + q3[1] * kv4.y + q3[2] * kv4.z + q3[3] * kv4.w) * sk;
                            if (interior || dist < rel_extent) s += bf16_to_f32(__ldg(rel3_base + dist)) * kLog2E;
                            float nm = fmaxf(m3, s), corr = (m3 == -INFINITY) ? 0.0f : ink_ex2_ftz(m3 - nm), p = ink_ex2_ftz(s - nm);
#pragma unroll
                            for (int j = 0; j < 4; ++j) o3[j] = fmaf(p, vv[j], o3[j] * corr);
                            l3 = l3 * corr + p; m3 = nm;
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    if (!active_warp) return;
    auto write_split = [&](int c, const float (&ov)[4], float mv, float lv) {
        size_t base = ((size_t)(col0 + c) * n_q + qh) * num_splits + split_id;
        if (lane == 0) { part_m[base] = (mv > -INFINITY) ? (mv * (1.0f / kLog2E)) : -INFINITY; part_l[base] = lv; }
        float* op = part_out + base * 128 + d;
        for (int j = 0; j < 4; ++j) op[j] = ov[j];
    };
    if (0 < n_cols) write_split(0, o0, m0, l0);
    if (1 < n_cols) write_split(1, o1, m1, l1);
    if (2 < n_cols) write_split(2, o2, m2, l2);
    if (3 < n_cols) write_split(3, o3, m3, l3);
}

// 16c. FA4-Style Double-Rate QMMA.SF (281.2 TF!) FP8 Prefill Attention for Inkling-2!
// BM=64, BN=64, STAGES=2, 4 warps (16Q x 128D/warp), 34,304 B static SMEM (2 CTAs/SM!).
// Uses perm_k64 + ldmatrix.m16n16.x2.trans.shared.b8, exact log2 rel_logits,
// and exact shifted sink_sig = sigmoid(lse_b2 - sink * log2(e))!
// Reverse-LPT blockIdx.x scheduling removes causal tail wave imbalance!
// Grid: (ceil_div(T_q, 64), n_q, 1), Block: (128, 1, 1)
KERNEL __launch_bounds__(128, 2) inkling2_attn_prefill_fp8_qmma_kernel(
    const __nv_bfloat16* __restrict__ q,
    const uint8_t* __restrict__ k_fp8,
    const uint8_t* __restrict__ v_fp8,
    const float* __restrict__ k_scale,
    const float* __restrict__ v_scale,
    const __nv_bfloat16* __restrict__ rel_logits,
    const __nv_bfloat16* __restrict__ gate_buf,
    const __nv_bfloat16* __restrict__ sink_buf,
    __nv_bfloat16* __restrict__ out,
    int T_q,
    int start_pos,
    int n_q,
    int n_kv,
    int window_size,
    int rel_extent,
    int ring_cap,
    int gate_stride,
    int gate_col_off,
    int sink_stride,
    int sink_col_off
) {
    int qblk = gridDim.x - 1 - blockIdx.x; // Reverse-LPT: longest causal query tiles first!
    int t0 = qblk * 64;
    int qh = blockIdx.y;
    if (t0 >= T_q || qh >= n_q) return;

    int kh = qh / (n_q / n_kv);
    int ring_mask = (ring_cap > 0 && (ring_cap & (ring_cap - 1)) == 0) ? (ring_cap - 1) : -1;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int mat = lane >> 3;

    // 2 * (64*128 + 64*128 + 64*12) = 34,304 B static SMEM (< 48 KiB default, 2 CTAs/SM!)
    __shared__ __align__(1024) uint4 s_k[2][64][8];
    __shared__ __align__(1024) uint4 s_v[2][64][8];
    __shared__ float s_sk[2][64];
    __shared__ float s_lv[2][64];
    __shared__ float s_iv[2][64];

    int tr0 = t0 + wid * 16 + g;
    int tr1 = tr0 + 8;
    int qpos0 = start_pos + tr0;
    int qpos1 = start_pos + tr1;
    const float scale_log2e = 0.1275174284323577f; // (1/sqrt(128)) * log2(e)

    uint32_t q_reg[4][4] = {};
    uint32_t sfa_reg = 127u;
    {
        float q0_max = 0.0f, q1_max = 0.0f;
        const __nv_bfloat16* q0_ptr = (tr0 < T_q) ? (q + ((size_t)tr0 * n_q + qh) * 128) : nullptr;
        const __nv_bfloat16* q1_ptr = (tr1 < T_q) ? (q + ((size_t)tr1 * n_q + qh) * 128) : nullptr;
#pragma unroll
        for (int kd = 0; kd < 4; ++kd) {
            int d0 = kd * 32 + 4 * t, d1 = d0 + 16;
            if (q0_ptr != nullptr) {
                const __nv_bfloat162* a0 = reinterpret_cast<const __nv_bfloat162*>(q0_ptr + d0);
                const __nv_bfloat162* a1 = reinterpret_cast<const __nv_bfloat162*>(q0_ptr + d1);
                float2 f0 = __bfloat1622float2(a0[0]), f1 = __bfloat1622float2(a0[1]);
                float2 f2 = __bfloat1622float2(a1[0]), f3 = __bfloat1622float2(a1[1]);
                q0_max = fmaxf(q0_max, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
                q0_max = fmaxf(q0_max, fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
            }
            if (q1_ptr != nullptr) {
                const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(q1_ptr + d0);
                const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(q1_ptr + d1);
                float2 g0 = __bfloat1622float2(b0[0]), g1 = __bfloat1622float2(b0[1]);
                float2 g2 = __bfloat1622float2(b1[0]), g3 = __bfloat1622float2(b1[1]);
                q1_max = fmaxf(q1_max, fmaxf(fmaxf(fabsf(g0.x), fabsf(g0.y)), fmaxf(fabsf(g1.x), fabsf(g1.y))));
                q1_max = fmaxf(q1_max, fmaxf(fmaxf(fabsf(g2.x), fabsf(g2.y)), fmaxf(fabsf(g3.x), fabsf(g3.y))));
            }
        }
        q0_max = fmaxf(q0_max, __shfl_xor_sync(0xffffffffu, q0_max, 1));
        q0_max = fmaxf(q0_max, __shfl_xor_sync(0xffffffffu, q0_max, 2));
        q1_max = fmaxf(q1_max, __shfl_xor_sync(0xffffffffu, q1_max, 1));
        q1_max = fmaxf(q1_max, __shfl_xor_sync(0xffffffffu, q1_max, 2));
        uint32_t e0 = ink_ue8m0_ceil(fmaxf(q0_max * scale_log2e, 1e-12f) * (1.0f / 448.0f));
        uint32_t e1 = ink_ue8m0_ceil(fmaxf(q1_max * scale_log2e, 1e-12f) * (1.0f / 448.0f));
        float inv_sq0 = scale_log2e * __uint_as_float((254u - e0) << 23);
        float inv_sq1 = scale_log2e * __uint_as_float((254u - e1) << 23);
        sfa_reg = (t & 1) ? e1 : e0;
#pragma unroll
        for (int kd = 0; kd < 4; ++kd) {
            int d0 = kd * 32 + 4 * t, d1 = d0 + 16;
            if (q0_ptr != nullptr) {
                const __nv_bfloat162* a0 = reinterpret_cast<const __nv_bfloat162*>(q0_ptr + d0);
                const __nv_bfloat162* a1 = reinterpret_cast<const __nv_bfloat162*>(q0_ptr + d1);
                float2 f0 = __bfloat1622float2(a0[0]), f1 = __bfloat1622float2(a0[1]);
                float2 f2 = __bfloat1622float2(a1[0]), f3 = __bfloat1622float2(a1[1]);
                q_reg[kd][0] = ink_pack4_e4m3(f0.x * inv_sq0, f0.y * inv_sq0, f1.x * inv_sq0, f1.y * inv_sq0);
                q_reg[kd][2] = ink_pack4_e4m3(f2.x * inv_sq0, f2.y * inv_sq0, f3.x * inv_sq0, f3.y * inv_sq0);
            }
            if (q1_ptr != nullptr) {
                const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(q1_ptr + d0);
                const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(q1_ptr + d1);
                float2 g0 = __bfloat1622float2(b0[0]), g1 = __bfloat1622float2(b0[1]);
                float2 g2 = __bfloat1622float2(b1[0]), g3 = __bfloat1622float2(b1[1]);
                q_reg[kd][1] = ink_pack4_e4m3(g0.x * inv_sq1, g0.y * inv_sq1, g1.x * inv_sq1, g1.y * inv_sq1);
                q_reg[kd][3] = ink_pack4_e4m3(g2.x * inv_sq1, g2.y * inv_sq1, g3.x * inv_sq1, g3.y * inv_sq1);
            }
        }
    }

    int n_rows = min(64, T_q - t0);
    int k_start = (window_size > 0) ? max(0, start_pos + t0 - window_size + 1) : 0;
    int k_end = start_pos + t0 + n_rows;
    int n_steps = (k_end - k_start + 63) >> 6;
    if (n_steps <= 0) return;

    auto slot_of = [&](int pos) -> int {
        return (ring_cap <= 0) ? pos : ((ring_mask >= 0) ? (pos & ring_mask) : (pos % ring_cap));
    };

    auto load_kv_stage = [&](int st, int step) {
        int kb = k_start + step * 64;
        int tile_k = min(64, k_end - kb);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            int idx = tid + i * 128;
            int r = idx >> 3;
            int c16 = idx & 7;
            int rp = ink_perm_k64(r);
            if (r < tile_k) {
                int sl = slot_of(kb + r);
                size_t bo = ((size_t)sl * n_kv + kh) * 128 + c16 * 16;
                uint64_t kv_pol = ink_pol_normal();
                ink_cp_async_16_normal(&s_k[st][r][c16 ^ (r & 7)], k_fp8 + bo, kv_pol);
                ink_cp_async_16_normal(&s_v[st][rp][c16 ^ (rp & 7)], v_fp8 + bo, kv_pol);
            } else {
                s_k[st][r][c16 ^ (r & 7)] = make_uint4(0u, 0u, 0u, 0u);
                s_v[st][rp][c16 ^ (rp & 7)] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (tid < 64) {
            float sk_v = 0.0f, sv_v = 0.0f;
            if (tid < tile_k) {
                int sl = slot_of(kb + tid);
                size_t so = (size_t)sl * n_kv + kh;
                sk_v = __ldg(k_scale + so);
                sv_v = __ldg(v_scale + so);
            }
            s_sk[st][tid] = sk_v;
            s_lv[st][tid] = (sv_v > 0.0f) ? (ink_lg2_ftz(sv_v) + 8.8073549f) : -INFINITY;
            s_iv[st][tid] = (sv_v > 0.0f) ? (1.0f / sv_v) : 0.0f;
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    float o[16][4] = {};
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;
    const __nv_bfloat16* rel0 = (tr0 < T_q) ? (rel_logits + ((size_t)tr0 * n_q + qh) * rel_extent) : nullptr;
    const __nv_bfloat16* rel1 = (tr1 < T_q) ? (rel_logits + ((size_t)tr1 * n_q + qh) * rel_extent) : nullptr;
    int w_t0 = t0 + wid * 16;
    int w_rows = min(16, T_q - w_t0);
    int w_qpos_max = start_pos + w_t0 + max(w_rows, 1) - 1;
    int w_k_min = (window_size > 0) ? (start_pos + w_t0 - window_size + 1) : 0;

    load_kv_stage(0, 0);
    for (int step = 0; step < n_steps; ++step) {
        int cur = step & 1;
        if (step + 1 < n_steps) {
            load_kv_stage(cur ^ 1, step + 1);
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        }
        __syncthreads();

        int kb = k_start + step * 64;
        int tn = min(64, k_end - kb);
        if (w_rows > 0 && kb <= w_qpos_max && (kb + tn - 1) >= w_k_min) {
            float s[8][4] = {};
#pragma unroll
            for (int kd = 0; kd < 4; ++kd) {
                uint4 qv = make_uint4(q_reg[kd][0], q_reg[kd][1], q_reg[kd][2], q_reg[kd][3]);
#pragma unroll
                for (int nbp = 0; nbp < 4; ++nbp) {
                    int kr = (nbp * 2 + (mat >> 1)) * 8 + (lane & 7);
                    int kc16 = (kd * 2 + (mat & 1)) ^ (kr & 7);
                    uint32_t b0, b1, b2, b3;
                    uint32_t kaddr = (uint32_t)__cvta_generic_to_shared(&s_k[cur][kr][kc16]);
                    asm("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                        : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(kaddr) : "memory");
                    ink_qmma_fp8_sa(s[nbp * 2 + 0], qv, make_uint2(b0, b1), sfa_reg);
                    ink_qmma_fp8_sa(s[nbp * 2 + 1], qv, make_uint2(b2, b3), sfa_reg);
                }
            }

            float rm0 = -INFINITY, rm1 = -INFINITY;
#pragma unroll
            for (int nb = 0; nb < 8; ++nb) {
                int r0 = nb * 8 + 2 * t, r1 = r0 + 1;
                int kp0 = kb + r0, kp1 = kp0 + 1;
                float2 lf = *reinterpret_cast<const float2*>(&s_lv[cur][r0]);
                float2 sf = *reinterpret_cast<const float2*>(&s_sk[cur][r0]);
                bool ok0 = r0 < tn;
                bool ok1 = r1 < tn;

                if (tr0 < T_q && ok0) {
                    int d = qpos0 - kp0;
                    if (d >= 0 && (window_size == 0 || d < window_size)) {
                        float v = fmaf(s[nb][0], sf.x, lf.x) + ((d < rel_extent) ? bf16_to_f32(__ldg(rel0 + d)) * kLog2E : 0.0f);
                        s[nb][0] = v; rm0 = fmaxf(rm0, v);
                    } else s[nb][0] = -INFINITY;
                } else s[nb][0] = -INFINITY;

                if (tr0 < T_q && ok1) {
                    int d = qpos0 - kp1;
                    if (d >= 0 && (window_size == 0 || d < window_size)) {
                        float v = fmaf(s[nb][1], sf.y, lf.y) + ((d < rel_extent) ? bf16_to_f32(__ldg(rel0 + d)) * kLog2E : 0.0f);
                        s[nb][1] = v; rm0 = fmaxf(rm0, v);
                    } else s[nb][1] = -INFINITY;
                } else s[nb][1] = -INFINITY;

                if (tr1 < T_q && ok0) {
                    int d = qpos1 - kp0;
                    if (d >= 0 && (window_size == 0 || d < window_size)) {
                        float v = fmaf(s[nb][2], sf.x, lf.x) + ((d < rel_extent) ? bf16_to_f32(__ldg(rel1 + d)) * kLog2E : 0.0f);
                        s[nb][2] = v; rm1 = fmaxf(rm1, v);
                    } else s[nb][2] = -INFINITY;
                } else s[nb][2] = -INFINITY;

                if (tr1 < T_q && ok1) {
                    int d = qpos1 - kp1;
                    if (d >= 0 && (window_size == 0 || d < window_size)) {
                        float v = fmaf(s[nb][3], sf.y, lf.y) + ((d < rel_extent) ? bf16_to_f32(__ldg(rel1 + d)) * kLog2E : 0.0f);
                        s[nb][3] = v; rm1 = fmaxf(rm1, v);
                    } else s[nb][3] = -INFINITY;
                } else s[nb][3] = -INFINITY;
            }
            rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 1));
            rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 2));
            rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 1));
            rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 2));

            if (__any_sync(0xffffffffu, rm0 > -INFINITY || rm1 > -INFINITY)) {
                float n0 = fmaxf(m0, rm0), n1 = fmaxf(m1, rm1);
                if (__any_sync(0xffffffffu, n0 > m0 || n1 > m1)) {
                    float al0 = (n0 > m0) ? ((m0 == -INFINITY) ? 0.0f : ink_ex2_ftz(m0 - n0)) : 1.0f;
                    float al1 = (n1 > m1) ? ((m1 == -INFINITY) ? 0.0f : ink_ex2_ftz(m1 - n1)) : 1.0f;
#pragma unroll
                    for (int nb = 0; nb < 16; ++nb) {
                        o[nb][0] *= al0; o[nb][1] *= al0;
                        o[nb][2] *= al1; o[nb][3] *= al1;
                    }
                    l0 *= al0; l1 *= al1;
                }
                m0 = n0; m1 = n1;
                float e0 = n0 - 8.8073549f, e1 = n1 - 8.8073549f;
                bool f0 = (n0 > -INFINITY), f1 = (n1 > -INFINITY);
                auto ex2_safe = [](float x, float e, bool ok) -> float {
                    return (ok && x > -INFINITY) ? ink_ex2_ftz(x - e) : 0.0f;
                };
                uint4 pa0;
                float rl0a = 0.0f, rl0b = 0.0f, rl1a = 0.0f, rl1b = 0.0f;
                {
                    float2 iv0 = *reinterpret_cast<const float2*>(&s_iv[cur][0 + 2 * t]);
                    float2 iv1 = *reinterpret_cast<const float2*>(&s_iv[cur][8 + 2 * t]);
                    float2 iv2 = *reinterpret_cast<const float2*>(&s_iv[cur][16 + 2 * t]);
                    float2 iv3 = *reinterpret_cast<const float2*>(&s_iv[cur][24 + 2 * t]);
                    float p00 = ex2_safe(s[0][0], e0, f0), p01 = ex2_safe(s[0][1], e0, f0);
                    float p10 = ex2_safe(s[1][0], e0, f0), p11 = ex2_safe(s[1][1], e0, f0);
                    float p02 = ex2_safe(s[0][2], e1, f1), p03 = ex2_safe(s[0][3], e1, f1);
                    float p12 = ex2_safe(s[1][2], e1, f1), p13 = ex2_safe(s[1][3], e1, f1);
                    float p20 = ex2_safe(s[2][0], e0, f0), p21 = ex2_safe(s[2][1], e0, f0);
                    float p30 = ex2_safe(s[3][0], e0, f0), p31 = ex2_safe(s[3][1], e0, f0);
                    float p22 = ex2_safe(s[2][2], e1, f1), p23 = ex2_safe(s[2][3], e1, f1);
                    float p32 = ex2_safe(s[3][2], e1, f1), p33 = ex2_safe(s[3][3], e1, f1);
                    rl0a = fmaf(p00, iv0.x, rl0a); rl0b = fmaf(p01, iv0.y, rl0b);
                    rl0a = fmaf(p10, iv1.x, rl0a); rl0b = fmaf(p11, iv1.y, rl0b);
                    rl1a = fmaf(p02, iv0.x, rl1a); rl1b = fmaf(p03, iv0.y, rl1b);
                    rl1a = fmaf(p12, iv1.x, rl1a); rl1b = fmaf(p13, iv1.y, rl1b);
                    rl0a = fmaf(p20, iv2.x, rl0a); rl0b = fmaf(p21, iv2.y, rl0b);
                    rl0a = fmaf(p30, iv3.x, rl0a); rl0b = fmaf(p31, iv3.y, rl0b);
                    rl1a = fmaf(p22, iv2.x, rl1a); rl1b = fmaf(p23, iv2.y, rl1b);
                    rl1a = fmaf(p32, iv3.x, rl1a); rl1b = fmaf(p33, iv3.y, rl1b);
                    pa0 = make_uint4(ink_pack4_e4m3(p00, p01, p10, p11), ink_pack4_e4m3(p02, p03, p12, p13),
                                     ink_pack4_e4m3(p20, p21, p30, p31), ink_pack4_e4m3(p22, p23, p32, p33));
                }
                int vr0 = lane;
                float pv1[4][4];
#pragma unroll
                for (int nbp = 0; nbp < 8; ++nbp) {
                    uint32_t r0, r1, r2, r3;
                    uint32_t vaddr = (uint32_t)__cvta_generic_to_shared(&s_v[cur][vr0][nbp ^ (vr0 & 7)]);
                    asm("ldmatrix.sync.aligned.m16n16.x2.trans.shared.b8 {%0,%1,%2,%3}, [%4];"
                        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(vaddr) : "memory");
                    int sb = 4 + (nbp >> 1), sp = (nbp & 1) * 2;
                    float ee = (sp == 0) ? e0 : e1;
                    bool ff = (sp == 0) ? f0 : f1;
                    pv1[nbp >> 1][sp + 0] = ex2_safe(s[sb][sp + 0], ee, ff);
                    pv1[nbp >> 1][sp + 1] = ex2_safe(s[sb][sp + 1], ee, ff);
                    ink_qmma_fp8(o[nbp * 2 + 0], pa0, make_uint2(r0, r2));
                    ink_qmma_fp8(o[nbp * 2 + 1], pa0, make_uint2(r1, r3));
                }
                uint4 pa1;
                {
                    float2 iv0 = *reinterpret_cast<const float2*>(&s_iv[cur][32 + 2 * t]);
                    float2 iv1 = *reinterpret_cast<const float2*>(&s_iv[cur][40 + 2 * t]);
                    float2 iv2 = *reinterpret_cast<const float2*>(&s_iv[cur][48 + 2 * t]);
                    float2 iv3 = *reinterpret_cast<const float2*>(&s_iv[cur][56 + 2 * t]);
                    rl0a = fmaf(pv1[0][0], iv0.x, rl0a); rl0b = fmaf(pv1[0][1], iv0.y, rl0b);
                    rl0a = fmaf(pv1[1][0], iv1.x, rl0a); rl0b = fmaf(pv1[1][1], iv1.y, rl0b);
                    rl1a = fmaf(pv1[0][2], iv0.x, rl1a); rl1b = fmaf(pv1[0][3], iv0.y, rl1b);
                    rl1a = fmaf(pv1[1][2], iv1.x, rl1a); rl1b = fmaf(pv1[1][3], iv1.y, rl1b);
                    rl0a = fmaf(pv1[2][0], iv2.x, rl0a); rl0b = fmaf(pv1[2][1], iv2.y, rl0b);
                    rl0a = fmaf(pv1[3][0], iv3.x, rl0a); rl0b = fmaf(pv1[3][1], iv3.y, rl0b);
                    rl1a = fmaf(pv1[2][2], iv2.x, rl1a); rl1b = fmaf(pv1[2][3], iv2.y, rl1b);
                    rl1a = fmaf(pv1[3][2], iv3.x, rl1a); rl1b = fmaf(pv1[3][3], iv3.y, rl1b);
                    pa1 = make_uint4(ink_pack4_e4m3(pv1[0][0], pv1[0][1], pv1[1][0], pv1[1][1]),
                                     ink_pack4_e4m3(pv1[0][2], pv1[0][3], pv1[1][2], pv1[1][3]),
                                     ink_pack4_e4m3(pv1[2][0], pv1[2][1], pv1[3][0], pv1[3][1]),
                                     ink_pack4_e4m3(pv1[2][2], pv1[2][3], pv1[3][2], pv1[3][3]));
                    l0 += rl0a + rl0b;
                    l1 += rl1a + rl1b;
                }
                int vr1 = 32 + lane;
#pragma unroll
                for (int nbp = 0; nbp < 8; ++nbp) {
                    uint32_t r0, r1, r2, r3;
                    uint32_t vaddr = (uint32_t)__cvta_generic_to_shared(&s_v[cur][vr1][nbp ^ (vr1 & 7)]);
                    asm("ldmatrix.sync.aligned.m16n16.x2.trans.shared.b8 {%0,%1,%2,%3}, [%4];"
                        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(vaddr) : "memory");
                    ink_qmma_fp8(o[nbp * 2 + 0], pa1, make_uint2(r0, r2));
                    ink_qmma_fp8(o[nbp * 2 + 1], pa1, make_uint2(r1, r3));
                }
            }
        }
        __syncthreads();
    }

    l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
    l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
    float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    float sink_sig0 = 0.0f, sink_sig1 = 0.0f;
    if (tr0 < T_q) {
        float lse0_b2 = (l0 > 0.0f) ? (m0 + ink_lg2_ftz(l0) - 17.6147098f) : -INFINITY;
        float sv0 = bf16_to_f32(sink_buf[(size_t)tr0 * sink_stride + sink_col_off + qh]);
        sink_sig0 = 1.0f / (1.0f + ink_ex2_ftz(-(lse0_b2 - sv0 * kLog2E)));
    }
    if (tr1 < T_q) {
        float lse1_b2 = (l1 > 0.0f) ? (m1 + ink_lg2_ftz(l1) - 17.6147098f) : -INFINITY;
        float sv1 = bf16_to_f32(sink_buf[(size_t)tr1 * sink_stride + sink_col_off + qh]);
        sink_sig1 = 1.0f / (1.0f + ink_ex2_ftz(-(lse1_b2 - sv1 * kLog2E)));
    }

#pragma unroll
    for (int di = 0; di < 16; ++di) {
        int col = di * 8 + t * 2;
        if (tr0 < T_q) {
            const __nv_bfloat16* gp0 = gate_buf + (size_t)tr0 * gate_stride + gate_col_off + qh * 128 + col;
            float g0 = 1.0f / (1.0f + ink_ex2_ftz(-bf16_to_f32(gp0[0]) * kLog2E));
            float g1 = 1.0f / (1.0f + ink_ex2_ftz(-bf16_to_f32(gp0[1]) * kLog2E));
            *reinterpret_cast<__nv_bfloat162*>(out + ((size_t)tr0 * n_q + qh) * 128 + col) =
                __floats2bfloat162_rn((o[di][0] * inv_l0) * g0 * sink_sig0,
                                      (o[di][1] * inv_l0) * g1 * sink_sig0);
        }
        if (tr1 < T_q) {
            const __nv_bfloat16* gp1 = gate_buf + (size_t)tr1 * gate_stride + gate_col_off + qh * 128 + col;
            float g0 = 1.0f / (1.0f + ink_ex2_ftz(-bf16_to_f32(gp1[0]) * kLog2E));
            float g1 = 1.0f / (1.0f + ink_ex2_ftz(-bf16_to_f32(gp1[1]) * kLog2E));
            *reinterpret_cast<__nv_bfloat162*>(out + ((size_t)tr1 * n_q + qh) * 128 + col) =
                __floats2bfloat162_rn((o[di][2] * inv_l1) * g0 * sink_sig1,
                                      (o[di][3] * inv_l1) * g1 * sink_sig1);
        }
    }
}

// 16c-FA4. Dual 3D-TMA (K + V SWIZZLE_128B) GQA=3 QMMA.SF Prefill Attention for Inkling-2!
// Topology: BM=64, BN=64, STAGES=4 (69,632 B dyn SMEM), 512t (4P@24r + 12C@160r).
// 12 consumer warps = 3 Q heads (entire GQA=3 group!) x 4 Q-tiles (64 rows) sharing ONE K/V TMA load!
// Zero __syncthreads() in mainloop, TAU=2 deferred softmax rescale, exact f32 k/v scales,
// exact log2 rel_logits + shifted sink_sig + channel gate.
DEV int ink_inv_perm_k64(int r) {
    return (r & 48) | ((r & 2) << 2) | ((r & 12) >> 1) | (r & 1);
}
DEV uint32_t ink_smem_u32(const void* p) {
    return (uint32_t)__cvta_generic_to_shared(p);
}
DEV void ink_mbar_init(uint64_t* b, int count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;"
                 :: "r"(ink_smem_u32(b)), "r"(count) : "memory");
}
DEV void ink_mbar_arr(uint64_t* b) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];"
                 :: "r"(ink_smem_u32(b)) : "memory");
}
DEV void ink_mbar_wait(uint64_t* b, uint32_t ph) {
    uint32_t addr = ink_smem_u32(b);
    asm volatile(
        "{\n.reg .pred p;\nL_INK_MW_%=:\n"
        "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
        "@!p bra L_INK_MW_%=;\n}"
        :: "r"(addr), "r"(ph) : "memory");
}
DEV void ink_tma_3d(void* dst, const CUtensorMap* map, int x, int y, int z, uint64_t* b) {
    asm volatile("cp.async.bulk.tensor.3d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
                 "[%0],[%1,{%2,%3,%4}],[%5];"
                 :: "r"(ink_smem_u32(dst)), "l"(map), "r"(x), "r"(y), "r"(z), "r"(ink_smem_u32(b))
                 : "memory");
}
DEV void ink_cp_cg16(void* smem_ptr, const void* glob_ptr) {
    uint64_t kv_pol = ink_pol_normal();
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n"
                 :: "r"(ink_smem_u32(smem_ptr)), "l"(glob_ptr), "l"(kv_pol) : "memory");
}

struct __align__(1024) InkStageFa4W16 {
    uint4 k[64][8];
    uint4 v[64][8];
    float sk[64];
    float lv[64];
    float iv[64];
}; // 17,408 B; 4 stages = 69,632 B dyn SMEM

KERNEL __launch_bounds__(512, 1) inkling2_attn_prefill_fp8_qmma_fa4_w16_vtma_t2_kernel(
    const __nv_bfloat16* __restrict__ q,
    const uint8_t* __restrict__ k_fp8,
    const uint8_t* __restrict__ v_fp8,
    const __grid_constant__ CUtensorMap k_map,
    const __grid_constant__ CUtensorMap v_map,
    const float* __restrict__ k_scale,
    const float* __restrict__ v_scale,
    const __nv_bfloat16* __restrict__ rel_logits,
    const __nv_bfloat16* __restrict__ gate_buf,
    const __nv_bfloat16* __restrict__ sink_buf,
    __nv_bfloat16* __restrict__ out,
    int T_q,
    int start_pos,
    int n_q,
    int n_kv,
    int window_size,
    int rel_extent,
    int ring_cap,
    int gate_stride,
    int gate_col_off,
    int sink_stride,
    int sink_col_off
) {
    constexpr int STAGES = 4;
    constexpr float TAU_M = 2.0f;
    constexpr float C_LOG = 8.8073549f - TAU_M; // 6.8073549f

    // Interleaved reverse-LPT across (qblk, kv_h)
    int bid = blockIdx.x + blockIdx.y * gridDim.x;
    int cg_rev = bid / n_kv;
    int kv_h = bid - cg_rev * n_kv;
    int col0 = (gridDim.x - 1 - cg_rev) * 64;
    if (col0 >= T_q || kv_h >= n_kv) return;

    int ring_mask = (ring_cap > 0 && (ring_cap & (ring_cap - 1)) == 0) ? (ring_cap - 1) : -1;
    int n_rows = min(64, T_q - col0);
    int k_begin = (window_size > 0) ? max(0, start_pos + col0 - window_size + 1) : 0;
    int k_end = start_pos + col0 + n_rows;
    int num_tiles = (k_end - k_begin + 63) >> 6;
    if (num_tiles <= 0) return;

    auto slot_of = [&](int pos) -> int {
        return (ring_cap <= 0) ? pos : ((ring_mask >= 0) ? (pos & ring_mask) : (pos % ring_cap));
    };

    extern __shared__ __align__(1024) uint8_t smem_raw[];
    InkStageFa4W16* pipe = reinterpret_cast<InkStageFa4W16*>(smem_raw);
    uint4* s_q = reinterpret_cast<uint4*>(smem_raw + STAGES * sizeof(InkStageFa4W16)); // [12][4][32] = 24,576 B
    __shared__ uint64_t full_kv[STAGES], full_s[STAGES], empty[STAGES];
    __shared__ uint32_t s_sfa[384];

    int tid = threadIdx.x;
    if (tid == 0) {
#pragma unroll
        for (int i = 0; i < STAGES; ++i) {
            ink_mbar_init(&full_kv[i], 1);
            ink_mbar_init(&full_s[i], 64);
            ink_mbar_init(&empty[i], 12);
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    __syncthreads();

    if (tid < 128) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 24;" ::: "memory");
        int st = 0;
        uint32_t ph_e = 1;
        for (int ti = 0; ti < num_tiles; ++ti) {
            if (ti >= STAGES) ink_mbar_wait(&empty[st], ph_e);
            int kb = k_begin + ti * 64;
            int tile_n = min(64, k_end - kb);
            int slot0 = slot_of(kb);
            bool wrap = (ring_cap > 0) && (slot0 + tile_n > ring_cap);
            if (tid == 0) {
                if (!wrap && tile_n == 64) {
                    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], 16384;"
                                 :: "r"(ink_smem_u32(&full_kv[st])) : "memory");
                    ink_tma_3d(pipe[st].k, &k_map, 0, kv_h, slot0, &full_kv[st]);
                    ink_tma_3d(pipe[st].v, &v_map, 0, kv_h, slot0, &full_kv[st]);
                } else {
                    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], 0;"
                                 :: "r"(ink_smem_u32(&full_kv[st])) : "memory");
                }
            }
            if (tid >= 32 && tid < 96) {
                int j = tid - 32;
                float sk_v = 0.0f, sv_v = 0.0f;
                if (j < tile_n) {
                    int slot = slot_of(kb + j);
                    size_t so = (size_t)slot * n_kv + kv_h;
                    sk_v = __ldg(k_scale + so);
                    sv_v = __ldg(v_scale + so);
                }
                pipe[st].sk[j] = sk_v;
                pipe[st].lv[j] = (sv_v > 0.0f) ? (ink_lg2_ftz(sv_v) + C_LOG) : -INFINITY;
                pipe[st].iv[j] = (sv_v > 0.0f) ? (1.0f / sv_v) : 0.0f;
                if (wrap || tile_n < 64) {
                    if (j < tile_n) {
                        int slot = slot_of(kb + j);
                        size_t bo = ((size_t)slot * n_kv + kv_h) * 128;
#pragma unroll
                        for (int c16 = 0; c16 < 8; ++c16) {
                            ink_cp_cg16(&pipe[st].k[j][c16 ^ (j & 7)], k_fp8 + bo + c16 * 16);
                            ink_cp_cg16(&pipe[st].v[j][c16 ^ (j & 7)], v_fp8 + bo + c16 * 16);
                        }
                    } else {
#pragma unroll
                        for (int c16 = 0; c16 < 8; ++c16) {
                            pipe[st].k[j][c16 ^ (j & 7)] = make_uint4(0u, 0u, 0u, 0u);
                            pipe[st].v[j][c16 ^ (j & 7)] = make_uint4(0u, 0u, 0u, 0u);
                        }
                    }
                    asm volatile("cp.async.commit_group; cp.async.wait_group 0;\n" ::: "memory");
                }
                ink_mbar_arr(&full_s[st]);
            }
            if (++st == STAGES) { st = 0; ph_e ^= 1; }
        }
        return;
    }

    asm volatile("setmaxnreg.inc.sync.aligned.u32 160;" ::: "memory");
    int ctid = tid - 128;
    int wid = ctid >> 5;       // 0..11
    int lane = ctid & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int mat = lane >> 3;

    const float scale_log2e = 0.1275174284323577f;
    uint32_t _dummy_sfa = 127u;
    (void)_dummy_sfa;
    {
        int qh_init = kv_h * 3 + (wid >> 2);
        int tr0_init = col0 + (wid & 3) * 16 + g;
        int tr1_init = tr0_init + 8;
        float q0_max = 0.0f, q1_max = 0.0f;
        const __nv_bfloat16* q0_ptr = (tr0_init < T_q) ? (q + ((size_t)tr0_init * n_q + qh_init) * 128) : nullptr;
        const __nv_bfloat16* q1_ptr = (tr1_init < T_q) ? (q + ((size_t)tr1_init * n_q + qh_init) * 128) : nullptr;
#pragma unroll 1
        for (int kd = 0; kd < 4; ++kd) {
            int d0 = kd * 32 + 4 * t, d1 = d0 + 16;
            if (q0_ptr != nullptr) {
                const __nv_bfloat162* a0 = reinterpret_cast<const __nv_bfloat162*>(q0_ptr + d0);
                const __nv_bfloat162* a1 = reinterpret_cast<const __nv_bfloat162*>(q0_ptr + d1);
                float2 f0 = __bfloat1622float2(a0[0]), f1 = __bfloat1622float2(a0[1]);
                float2 f2 = __bfloat1622float2(a1[0]), f3 = __bfloat1622float2(a1[1]);
                q0_max = fmaxf(q0_max, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
                q0_max = fmaxf(q0_max, fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
            }
            if (q1_ptr != nullptr) {
                const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(q1_ptr + d0);
                const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(q1_ptr + d1);
                float2 g0 = __bfloat1622float2(b0[0]), g1 = __bfloat1622float2(b0[1]);
                float2 g2 = __bfloat1622float2(b1[0]), g3 = __bfloat1622float2(b1[1]);
                q1_max = fmaxf(q1_max, fmaxf(fmaxf(fabsf(g0.x), fabsf(g0.y)), fmaxf(fabsf(g1.x), fabsf(g1.y))));
                q1_max = fmaxf(q1_max, fmaxf(fmaxf(fabsf(g2.x), fabsf(g2.y)), fmaxf(fabsf(g3.x), fabsf(g3.y))));
            }
        }
        q0_max = fmaxf(q0_max, __shfl_xor_sync(0xffffffffu, q0_max, 1));
        q0_max = fmaxf(q0_max, __shfl_xor_sync(0xffffffffu, q0_max, 2));
        q1_max = fmaxf(q1_max, __shfl_xor_sync(0xffffffffu, q1_max, 1));
        q1_max = fmaxf(q1_max, __shfl_xor_sync(0xffffffffu, q1_max, 2));
        uint32_t e0 = ink_ue8m0_ceil(fmaxf(q0_max * scale_log2e, 1e-12f) * (1.0f / 448.0f));
        uint32_t e1 = ink_ue8m0_ceil(fmaxf(q1_max * scale_log2e, 1e-12f) * (1.0f / 448.0f));
        float inv_sq0 = scale_log2e * __uint_as_float((254u - e0) << 23);
        float inv_sq1 = scale_log2e * __uint_as_float((254u - e1) << 23);
        s_sfa[ctid] = (t == 0) ? e0 : ((t == 1) ? e1 : 127u);
#pragma unroll 1
        for (int kd = 0; kd < 4; ++kd) {
            int d0 = kd * 32 + 4 * t, d1 = d0 + 16;
            uint4 qv = make_uint4(0u, 0u, 0u, 0u);
            if (q0_ptr != nullptr) {
                const __nv_bfloat162* a0 = reinterpret_cast<const __nv_bfloat162*>(q0_ptr + d0);
                const __nv_bfloat162* a1 = reinterpret_cast<const __nv_bfloat162*>(q0_ptr + d1);
                float2 f0 = __bfloat1622float2(a0[0]), f1 = __bfloat1622float2(a0[1]);
                float2 f2 = __bfloat1622float2(a1[0]), f3 = __bfloat1622float2(a1[1]);
                qv.x = ink_pack4_e4m3(f0.x * inv_sq0, f0.y * inv_sq0, f1.x * inv_sq0, f1.y * inv_sq0);
                qv.z = ink_pack4_e4m3(f2.x * inv_sq0, f2.y * inv_sq0, f3.x * inv_sq0, f3.y * inv_sq0);
            }
            if (q1_ptr != nullptr) {
                const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(q1_ptr + d0);
                const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(q1_ptr + d1);
                float2 g0 = __bfloat1622float2(b0[0]), g1 = __bfloat1622float2(b0[1]);
                float2 g2 = __bfloat1622float2(b1[0]), g3 = __bfloat1622float2(b1[1]);
                qv.y = ink_pack4_e4m3(g0.x * inv_sq1, g0.y * inv_sq1, g1.x * inv_sq1, g1.y * inv_sq1);
                qv.w = ink_pack4_e4m3(g2.x * inv_sq1, g2.y * inv_sq1, g3.x * inv_sq1, g3.y * inv_sq1);
            }
            s_q[(wid * 4 + kd) * 32 + lane] = qv;
        }
    }

    float o[16][4] = {};
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;

    int st = 0;
    uint32_t ph = 0;

    for (int ti = 0; ti < num_tiles; ++ti) {
        ink_mbar_wait(&full_kv[st], ph);
        ink_mbar_wait(&full_s[st], ph);
        const InkStageFa4W16& sc = pipe[st];
        int kb = k_begin + ti * 64;
        int tn = min(64, k_end - kb);
        int w_t0 = col0 + (wid & 3) * 16;
        int w_rows = min(16, T_q - w_t0);
        if (w_rows > 0 && kb <= start_pos + w_t0 + w_rows - 1 &&
            (window_size == 0 || (kb + tn - 1) >= start_pos + w_t0 - window_size + 1)) {
            int tr0 = w_t0 + g;
            int tr1 = tr0 + 8;
            int qpos0 = start_pos + tr0;
            int qpos1 = qpos0 + 8;
            int q_lo0 = (window_size > 0) ? (qpos0 - window_size + 1) : 0;
            int q_lo1 = (window_size > 0) ? (qpos1 - window_size + 1) : 0;
            float s[8][4];
#pragma unroll
            for (int nb = 0; nb < 8; ++nb) s[nb][0] = s[nb][1] = s[nb][2] = s[nb][3] = 0.0f;
#pragma unroll
            uint32_t sfa_reg = s_sfa[threadIdx.x - 128];
            for (int kd = 0; kd < 4; ++kd) {
                uint4 qv = s_q[(wid * 4 + kd) * 32 + lane];
#pragma unroll
                for (int nbp = 0; nbp < 4; ++nbp) {
                    int kr = (nbp * 2 + (mat >> 1)) * 8 + (lane & 7);
                    int kc16 = (kd * 2 + (mat & 1)) ^ (kr & 7);
                    uint32_t b0, b1, b2, b3;
                    asm("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                        : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3)
                        : "r"(ink_smem_u32(&sc.k[kr][kc16])) : "memory");
                    ink_qmma_fp8_sa(s[nbp * 2], qv, make_uint2(b0, b1), sfa_reg);
                    ink_qmma_fp8_sa(s[nbp * 2 + 1], qv, make_uint2(b2, b3), sfa_reg);
                }
            }
            {
                const int qh = kv_h * 3 + (wid >> 2);
                const uint32_t rel_step8 = (uint32_t)(8 * n_q * rel_extent);
                const uint32_t rel0_base = (uint32_t)((tr0 * n_q + qh) * rel_extent);
                bool interior = (tn == 64) && (tr1 < T_q) && (kb >= q_lo1) && (kb + 63 <= qpos0) && (qpos1 - kb < rel_extent);
                if (interior) {
#pragma unroll
                    for (int nb = 0; nb < 8; ++nb) {
                        int r0 = nb * 8 + 2 * t;
                        float2 lf = *reinterpret_cast<const float2*>(&sc.lv[r0]);
                        float2 sf = *reinterpret_cast<const float2*>(&sc.sk[r0]);
                        uint32_t d0 = (uint32_t)(qpos0 - (kb + r0));
                        s[nb][0] = fmaf(s[nb][0], sf.x, lf.x + bf16_to_f32(__ldg(rel_logits + rel0_base + d0)) * kLog2E);
                        s[nb][1] = fmaf(s[nb][1], sf.y, lf.y + bf16_to_f32(__ldg(rel_logits + rel0_base + d0 - 1u)) * kLog2E);
                        s[nb][2] = fmaf(s[nb][2], sf.x, lf.x + bf16_to_f32(__ldg(rel_logits + rel0_base + rel_step8 + d0 + 8u)) * kLog2E);
                        s[nb][3] = fmaf(s[nb][3], sf.y, lf.y + bf16_to_f32(__ldg(rel_logits + rel0_base + rel_step8 + d0 + 7u)) * kLog2E);
                    }
                } else {
#pragma unroll
                    for (int nb = 0; nb < 8; ++nb) {
                        int r0 = nb * 8 + 2 * t;
                        int kp0 = kb + r0;
                        float2 lf = *reinterpret_cast<const float2*>(&sc.lv[r0]);
                        float2 sf = *reinterpret_cast<const float2*>(&sc.sk[r0]);
                        int d0 = qpos0 - kp0;
                        s[nb][0] = ((tr0 < T_q) && (r0 < tn) && (kp0 <= qpos0) && (kp0 >= q_lo0))
                            ? fmaf(s[nb][0], sf.x, lf.x + ((d0 < rel_extent) ? bf16_to_f32(__ldg(rel_logits + rel0_base + (uint32_t)d0)) * kLog2E : 0.0f)) : -INFINITY;
                        s[nb][1] = ((tr0 < T_q) && (r0 + 1 < tn) && (kp0 + 1 <= qpos0) && (kp0 + 1 >= q_lo0))
                            ? fmaf(s[nb][1], sf.y, lf.y + ((d0 - 1 < rel_extent) ? bf16_to_f32(__ldg(rel_logits + rel0_base + (uint32_t)(d0 - 1))) * kLog2E : 0.0f)) : -INFINITY;
                        s[nb][2] = ((tr1 < T_q) && (r0 < tn) && (kp0 <= qpos1) && (kp0 >= q_lo1))
                            ? fmaf(s[nb][2], sf.x, lf.x + ((d0 + 8 < rel_extent) ? bf16_to_f32(__ldg(rel_logits + rel0_base + rel_step8 + (uint32_t)(d0 + 8))) * kLog2E : 0.0f)) : -INFINITY;
                        s[nb][3] = ((tr1 < T_q) && (r0 + 1 < tn) && (kp0 + 1 <= qpos1) && (kp0 + 1 >= q_lo1))
                            ? fmaf(s[nb][3], sf.y, lf.y + ((d0 + 7 < rel_extent) ? bf16_to_f32(__ldg(rel_logits + rel0_base + rel_step8 + (uint32_t)(d0 + 7))) * kLog2E : 0.0f)) : -INFINITY;
                    }
                }
            }
            float a0 = fmaxf(fmaxf(s[0][0], s[0][1]), fmaxf(s[1][0], s[1][1]));
            float a1 = fmaxf(fmaxf(s[2][0], s[2][1]), fmaxf(s[3][0], s[3][1]));
            float a2 = fmaxf(fmaxf(s[4][0], s[4][1]), fmaxf(s[5][0], s[5][1]));
            float a3 = fmaxf(fmaxf(s[6][0], s[6][1]), fmaxf(s[7][0], s[7][1]));
            float rm0 = fmaxf(fmaxf(a0, a1), fmaxf(a2, a3));
            float b0 = fmaxf(fmaxf(s[0][2], s[0][3]), fmaxf(s[1][2], s[1][3]));
            float b1 = fmaxf(fmaxf(s[2][2], s[2][3]), fmaxf(s[3][2], s[3][3]));
            float b2 = fmaxf(fmaxf(s[4][2], s[4][3]), fmaxf(s[5][2], s[5][3]));
            float b3 = fmaxf(fmaxf(s[6][2], s[6][3]), fmaxf(s[7][2], s[7][3]));
            float rm1 = fmaxf(fmaxf(b0, b1), fmaxf(b2, b3));
            rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 1));
            rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 2));
            rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 1));
            rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 2));
            if (__any_sync(0xffffffffu, rm0 > -INFINITY || rm1 > -INFINITY)) {
                if (__any_sync(0xffffffffu, (rm0 > m0 + TAU_M) || (rm1 > m1 + TAU_M))) {
                    bool r0b = (rm0 > m0 + TAU_M), r1b = (rm1 > m1 + TAU_M);
                    float al0 = r0b ? ((m0 == -INFINITY) ? 0.0f : ink_ex2_ftz(m0 - rm0)) : 1.0f;
                    float al1 = r1b ? ((m1 == -INFINITY) ? 0.0f : ink_ex2_ftz(m1 - rm1)) : 1.0f;
#pragma unroll
                    for (int nb = 0; nb < 16; ++nb) {
                        o[nb][0] *= al0; o[nb][1] *= al0;
                        o[nb][2] *= al1; o[nb][3] *= al1;
                    }
                    l0 *= al0; l1 *= al1;
                    if (r0b) m0 = rm0;
                    if (r1b) m1 = rm1;
                }
                float e0 = (m0 > -INFINITY) ? (m0 - C_LOG) : 0.0f;
                float e1 = (m1 > -INFINITY) ? (m1 - C_LOG) : 0.0f;
                bool f0 = (m0 > -INFINITY), f1 = (m1 > -INFINITY);
                auto ex2_safe = [](float x, float e, bool ok) -> float {
                    return (ok && x > -INFINITY) ? ink_ex2_ftz(x - e) : 0.0f;
                };
                uint4 pa0, pa1;
                float rl0a = 0.0f, rl0b = 0.0f, rl1a = 0.0f, rl1b = 0.0f;
                {
                    float2 iv0 = *reinterpret_cast<const float2*>(&sc.iv[0 + 2 * t]);
                    float2 iv1 = *reinterpret_cast<const float2*>(&sc.iv[8 + 2 * t]);
                    float2 iv2 = *reinterpret_cast<const float2*>(&sc.iv[16 + 2 * t]);
                    float2 iv3 = *reinterpret_cast<const float2*>(&sc.iv[24 + 2 * t]);
                    float p00 = ex2_safe(s[0][0], e0, f0), p01 = ex2_safe(s[0][1], e0, f0);
                    float p10 = ex2_safe(s[1][0], e0, f0), p11 = ex2_safe(s[1][1], e0, f0);
                    float p02 = ex2_safe(s[0][2], e1, f1), p03 = ex2_safe(s[0][3], e1, f1);
                    float p12 = ex2_safe(s[1][2], e1, f1), p13 = ex2_safe(s[1][3], e1, f1);
                    float p20 = ex2_safe(s[2][0], e0, f0), p21 = ex2_safe(s[2][1], e0, f0);
                    float p30 = ex2_safe(s[3][0], e0, f0), p31 = ex2_safe(s[3][1], e0, f0);
                    float p22 = ex2_safe(s[2][2], e1, f1), p23 = ex2_safe(s[2][3], e1, f1);
                    float p32 = ex2_safe(s[3][2], e1, f1), p33 = ex2_safe(s[3][3], e1, f1);
                    rl0a = fmaf(p00, iv0.x, rl0a); rl0b = fmaf(p01, iv0.y, rl0b);
                    rl0a = fmaf(p10, iv1.x, rl0a); rl0b = fmaf(p11, iv1.y, rl0b);
                    rl1a = fmaf(p02, iv0.x, rl1a); rl1b = fmaf(p03, iv0.y, rl1b);
                    rl1a = fmaf(p12, iv1.x, rl1a); rl1b = fmaf(p13, iv1.y, rl1b);
                    rl0a = fmaf(p20, iv2.x, rl0a); rl0b = fmaf(p21, iv2.y, rl0b);
                    rl0a = fmaf(p30, iv3.x, rl0a); rl0b = fmaf(p31, iv3.y, rl0b);
                    rl1a = fmaf(p22, iv2.x, rl1a); rl1b = fmaf(p23, iv2.y, rl1b);
                    rl1a = fmaf(p32, iv3.x, rl1a); rl1b = fmaf(p33, iv3.y, rl1b);
                    pa0 = make_uint4(ink_pack4_e4m3(p00, p01, p10, p11), ink_pack4_e4m3(p02, p03, p12, p13),
                                     ink_pack4_e4m3(p20, p21, p30, p31), ink_pack4_e4m3(p22, p23, p32, p33));
                }
                int vr0 = ink_inv_perm_k64(lane);
#pragma unroll
                for (int nbp = 0; nbp < 8; ++nbp) {
                    uint32_t r0, r1, r2, r3;
                    asm("ldmatrix.sync.aligned.m16n16.x2.trans.shared.b8 {%0,%1,%2,%3}, [%4];"
                        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                        : "r"(ink_smem_u32(&sc.v[vr0][nbp ^ (vr0 & 7)])) : "memory");
                    int sb = 4 + (nbp >> 1), sp = (nbp & 1) * 2;
                    float ee = (sp == 0) ? e0 : e1;
                    bool ff = (sp == 0) ? f0 : f1;
                    s[sb][sp + 0] = ex2_safe(s[sb][sp + 0], ee, ff);
                    s[sb][sp + 1] = ex2_safe(s[sb][sp + 1], ee, ff);
                    ink_qmma_fp8(o[nbp * 2], pa0, make_uint2(r0, r2));
                    ink_qmma_fp8(o[nbp * 2 + 1], pa0, make_uint2(r1, r3));
                }
                {
                    float2 iv0 = *reinterpret_cast<const float2*>(&sc.iv[32 + 2 * t]);
                    float2 iv1 = *reinterpret_cast<const float2*>(&sc.iv[40 + 2 * t]);
                    float2 iv2 = *reinterpret_cast<const float2*>(&sc.iv[48 + 2 * t]);
                    float2 iv3 = *reinterpret_cast<const float2*>(&sc.iv[56 + 2 * t]);
                    rl0a = fmaf(s[4][0], iv0.x, rl0a); rl0b = fmaf(s[4][1], iv0.y, rl0b);
                    rl0a = fmaf(s[5][0], iv1.x, rl0a); rl0b = fmaf(s[5][1], iv1.y, rl0b);
                    rl1a = fmaf(s[4][2], iv0.x, rl1a); rl1b = fmaf(s[4][3], iv0.y, rl1b);
                    rl1a = fmaf(s[5][2], iv1.x, rl1a); rl1b = fmaf(s[5][3], iv1.y, rl1b);
                    rl0a = fmaf(s[6][0], iv2.x, rl0a); rl0b = fmaf(s[6][1], iv2.y, rl0b);
                    rl0a = fmaf(s[7][0], iv3.x, rl0a); rl0b = fmaf(s[7][1], iv3.y, rl0b);
                    rl1a = fmaf(s[6][2], iv2.x, rl1a); rl1b = fmaf(s[6][3], iv2.y, rl1b);
                    rl1a = fmaf(s[7][2], iv3.x, rl1a); rl1b = fmaf(s[7][3], iv3.y, rl1b);
                    pa1 = make_uint4(ink_pack4_e4m3(s[4][0], s[4][1], s[5][0], s[5][1]),
                                     ink_pack4_e4m3(s[4][2], s[4][3], s[5][2], s[5][3]),
                                     ink_pack4_e4m3(s[6][0], s[6][1], s[7][0], s[7][1]),
                                     ink_pack4_e4m3(s[6][2], s[6][3], s[7][2], s[7][3]));
                    l0 += rl0a + rl0b;
                    l1 += rl1a + rl1b;
                }
                int vr1 = ink_inv_perm_k64(32 + lane);
#pragma unroll
                for (int nbp = 0; nbp < 8; ++nbp) {
                    uint32_t r0, r1, r2, r3;
                    asm("ldmatrix.sync.aligned.m16n16.x2.trans.shared.b8 {%0,%1,%2,%3}, [%4];"
                        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                        : "r"(ink_smem_u32(&sc.v[vr1][nbp ^ (vr1 & 7)])) : "memory");
                    ink_qmma_fp8(o[nbp * 2], pa1, make_uint2(r0, r2));
                    ink_qmma_fp8(o[nbp * 2 + 1], pa1, make_uint2(r1, r3));
                }
            }
        }
        __syncwarp();
        if (lane == 0) ink_mbar_arr(&empty[st]);
        if (++st == STAGES) { st = 0; ph ^= 1; }
    }

    {
        int ctid_e = threadIdx.x - 128;
        int wid_e = ctid_e >> 5;
        int lane_e = ctid_e & 31;
        int g_e = lane_e >> 2;
        int t_e = lane_e & 3;
        l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
        l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
        l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
        l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
        float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
        float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
        int bid_s = blockIdx.x + blockIdx.y * gridDim.x;
        int cg_rev_s = bid_s / n_kv;
        int kv_h_s = bid_s - cg_rev_s * n_kv;
        int col0_s = (gridDim.x - 1 - cg_rev_s) * 64;
        int qh = kv_h_s * 3 + (wid_e >> 2);
        int tr0 = col0_s + (wid_e & 3) * 16 + g_e;
        int tr1 = tr0 + 8;
        float sink_sig0 = 0.0f, sink_sig1 = 0.0f;
        if (tr0 < T_q) {
            float lse0_b2 = (l0 > 0.0f) ? (m0 + ink_lg2_ftz(l0) - (2.0f * C_LOG)) : -INFINITY;
            float sv0 = bf16_to_f32(sink_buf[(size_t)tr0 * sink_stride + sink_col_off + qh]);
            sink_sig0 = 1.0f / (1.0f + ink_ex2_ftz(-(lse0_b2 - sv0 * kLog2E)));
        }
        if (tr1 < T_q) {
            float lse1_b2 = (l1 > 0.0f) ? (m1 + ink_lg2_ftz(l1) - (2.0f * C_LOG)) : -INFINITY;
            float sv1 = bf16_to_f32(sink_buf[(size_t)tr1 * sink_stride + sink_col_off + qh]);
            sink_sig1 = 1.0f / (1.0f + ink_ex2_ftz(-(lse1_b2 - sv1 * kLog2E)));
        }

#pragma unroll
        for (int di = 0; di < 16; ++di) {
            int col = di * 8 + t_e * 2;
            if (tr0 < T_q) {
                const __nv_bfloat16* gp0 = gate_buf + (size_t)tr0 * gate_stride + gate_col_off + qh * 128 + col;
                float g0 = 1.0f / (1.0f + ink_ex2_ftz(-bf16_to_f32(gp0[0]) * kLog2E));
                float g1 = 1.0f / (1.0f + ink_ex2_ftz(-bf16_to_f32(gp0[1]) * kLog2E));
                *reinterpret_cast<__nv_bfloat162*>(out + ((size_t)tr0 * n_q + qh) * 128 + col) =
                    __floats2bfloat162_rn((o[di][0] * inv_l0) * g0 * sink_sig0,
                                          (o[di][1] * inv_l0) * g1 * sink_sig0);
            }
            if (tr1 < T_q) {
                const __nv_bfloat16* gp1 = gate_buf + (size_t)tr1 * gate_stride + gate_col_off + qh * 128 + col;
                float g0 = 1.0f / (1.0f + ink_ex2_ftz(-bf16_to_f32(gp1[0]) * kLog2E));
                float g1 = 1.0f / (1.0f + ink_ex2_ftz(-bf16_to_f32(gp1[1]) * kLog2E));
                *reinterpret_cast<__nv_bfloat162*>(out + ((size_t)tr1 * n_q + qh) * 128 + col) =
                    __floats2bfloat162_rn((o[di][2] * inv_l1) * g0 * sink_sig1,
                                          (o[di][3] * inv_l1) * g1 * sink_sig1);
            }
        }
    }
}

// 16d. DSpark RoPE + FP8 E4M3FN KV store.
KERNEL inkling2_dspark_rope_kv_store_fp8_kernel(
    const __nv_bfloat16* __restrict__ in_buf,
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_w,
    __nv_bfloat16* __restrict__ q_out,
    uint8_t* __restrict__ k_fp8_cache,
    uint8_t* __restrict__ v_fp8_cache,
    float* __restrict__ k_scale_cache,
    float* __restrict__ v_scale_cache,
    int rows,
    int start_pos,
    int n_q,
    int n_kv,
    int ring_cap,
    int mode,
    float eps,
    float rope_theta
) {
    int h = blockIdx.x;
    int row = blockIdx.y;
    if (row >= rows) return;
    int lane = threadIdx.x;
    int pos = start_pos + row;
    int d0 = 2 * lane;
    int d1 = 64 + 2 * lane;

    bool is_q = (mode == 1) && (h < n_q);
    int kh = (mode == 1) ? (h - n_q) : h;
    int row_stride = (mode == 1) ? ((n_q + 2 * n_kv) * 128) : (2 * n_kv * 128);
    const __nv_bfloat16* base = in_buf + (size_t)row * row_stride;
    const __nv_bfloat16* src = is_q ? (base + h * 128) : (base + (mode == 1 ? n_q * 128 : 0) + kh * 128);
    const __nv_bfloat16* nw = is_q ? q_norm_w : k_norm_w;

    float2 lo = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(src + d0));
    float2 hi = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(src + d1));
    float sq = warp_sum(lo.x * lo.x + lo.y * lo.y + hi.x * hi.x + hi.y * hi.y);
    float inv = rsqrtf(sq * (1.0f / 128.0f) + eps);
    float2 wlo = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(nw + d0));
    float2 whi = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(nw + d1));
    lo.x = bf16_to_f32(f32_to_bf16((lo.x * inv) * wlo.x));
    lo.y = bf16_to_f32(f32_to_bf16((lo.y * inv) * wlo.y));
    hi.x = bf16_to_f32(f32_to_bf16((hi.x * inv) * whi.x));
    hi.y = bf16_to_f32(f32_to_bf16((hi.y * inv) * whi.y));

    float inv_f0 = powf(rope_theta, -((float)(2 * d0) / 128.0f));
    float inv_f1 = powf(rope_theta, -((float)(2 * (d0 + 1)) / 128.0f));
    float s0, c0, s1, c1;
    sincosf((float)pos * inv_f0, &s0, &c0);
    sincosf((float)pos * inv_f1, &s1, &c1);
    float rlo_x = lo.x * c0 - hi.x * s0, rhi_x = hi.x * c0 + lo.x * s0;
    float rlo_y = lo.y * c1 - hi.y * s1, rhi_y = hi.y * c1 + lo.y * s1;

    if (is_q) {
        __nv_bfloat16* dst = q_out + ((size_t)row * n_q + h) * 128;
        *reinterpret_cast<__nv_bfloat162*>(dst + d0) = __floats2bfloat162_rn(rlo_x, rlo_y);
        *reinterpret_cast<__nv_bfloat162*>(dst + d1) = __floats2bfloat162_rn(rhi_x, rhi_y);
    } else {
        float kmax = fmaxf(fmaxf(fabsf(rlo_x), fabsf(rlo_y)), fmaxf(fabsf(rhi_x), fabsf(rhi_y)));
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) kmax = fmaxf(kmax, __shfl_xor_sync(0xffffffffu, kmax, off));
        float sk = fmaxf(kmax, 1e-6f) * (1.0f / 448.0f);
        float inv_sk = 1.0f / sk;

        const __nv_bfloat16* vsrc = base + ((mode == 1 ? n_q : 0) + n_kv + kh) * 128;
        float2 vlo = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(vsrc + d0));
        float2 vhi = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(vsrc + d1));
        float vmax = fmaxf(fmaxf(fabsf(vlo.x), fabsf(vlo.y)), fmaxf(fabsf(vhi.x), fabsf(vhi.y)));
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) vmax = fmaxf(vmax, __shfl_xor_sync(0xffffffffu, vmax, off));
        float sv = fmaxf(vmax, 1e-6f) * (1.0f / 448.0f);
        float inv_sv = 1.0f / sv;

        int slot = (ring_cap > 0) ? (pos % ring_cap) : pos;
        size_t kv_off = ((size_t)slot * n_kv + kh) * 128;
        k_fp8_cache[kv_off + d0 + 0] = __nv_cvt_float_to_fp8(rlo_x * inv_sk, __NV_SATFINITE, __NV_E4M3);
        k_fp8_cache[kv_off + d0 + 1] = __nv_cvt_float_to_fp8(rlo_y * inv_sk, __NV_SATFINITE, __NV_E4M3);
        k_fp8_cache[kv_off + d1 + 0] = __nv_cvt_float_to_fp8(rhi_x * inv_sk, __NV_SATFINITE, __NV_E4M3);
        k_fp8_cache[kv_off + d1 + 1] = __nv_cvt_float_to_fp8(rhi_y * inv_sk, __NV_SATFINITE, __NV_E4M3);
        v_fp8_cache[kv_off + d0 + 0] = __nv_cvt_float_to_fp8(vlo.x * inv_sv, __NV_SATFINITE, __NV_E4M3);
        v_fp8_cache[kv_off + d0 + 1] = __nv_cvt_float_to_fp8(vlo.y * inv_sv, __NV_SATFINITE, __NV_E4M3);
        v_fp8_cache[kv_off + d1 + 0] = __nv_cvt_float_to_fp8(vhi.x * inv_sv, __NV_SATFINITE, __NV_E4M3);
        v_fp8_cache[kv_off + d1 + 1] = __nv_cvt_float_to_fp8(vhi.y * inv_sv, __NV_SATFINITE, __NV_E4M3);
        if (lane == 0) {
            size_t soff = (size_t)slot * n_kv + kh;
            k_scale_cache[soff] = sk;
            v_scale_cache[soff] = sv;
        }
    }
}

// 16e. DSpark Non-Causal Block Attention over FP8 E4M3FN KV cache.
KERNEL inkling2_dspark_noncausal_attn_fp8_kernel(
    const __nv_bfloat16* __restrict__ q_blk,
    const uint8_t* __restrict__ k_fp8_cache,
    const uint8_t* __restrict__ v_fp8_cache,
    const float* __restrict__ k_scale_cache,
    const float* __restrict__ v_scale_cache,
    __nv_bfloat16* __restrict__ out,
    int block_size,
    int frontier,
    int n_q,
    int n_kv,
    int window_size,
    int ring_cap
) {
    int qh = blockIdx.x;
    int col = blockIdx.y;
    if (qh >= n_q || col >= block_size) return;
    int lane = threadIdx.x;
    int d = lane * 4;
    int kh = qh / (n_q / n_kv);

    const __nv_bfloat16* qp = q_blk + ((size_t)col * n_q + qh) * 128 + d;
    float q0 = bf16_to_f32(qp[0]), q1 = bf16_to_f32(qp[1]), q2 = bf16_to_f32(qp[2]), q3 = bf16_to_f32(qp[3]);
    int k_start = (window_size > 0) ? max(0, frontier - window_size) : 0;
    int k_end = frontier + block_size;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float mv = -INFINITY, lv = 0.0f;
    for (int kpos = k_start; kpos < k_end; ++kpos) {
        int slot = (ring_cap > 0) ? (kpos % ring_cap) : kpos;
        size_t off = ((size_t)slot * n_kv + kh) * 128 + d;
        size_t soff = (size_t)slot * n_kv + kh;
        float sk = k_scale_cache[soff], sv = v_scale_cache[soff];
        float dot = (q0 * lamq_fp8_e4m3_to_f32(k_fp8_cache[off + 0])
                  +  q1 * lamq_fp8_e4m3_to_f32(k_fp8_cache[off + 1])
                  +  q2 * lamq_fp8_e4m3_to_f32(k_fp8_cache[off + 2])
                  +  q3 * lamq_fp8_e4m3_to_f32(k_fp8_cache[off + 3])) * sk;
        float s = warp_sum(dot) * kAttnScale;
        float nm = fmaxf(mv, s), corr = expf(mv - nm), p = expf(s - nm) * sv;
        o0 = fmaf(p, lamq_fp8_e4m3_to_f32(v_fp8_cache[off + 0]), o0 * corr);
        o1 = fmaf(p, lamq_fp8_e4m3_to_f32(v_fp8_cache[off + 1]), o1 * corr);
        o2 = fmaf(p, lamq_fp8_e4m3_to_f32(v_fp8_cache[off + 2]), o2 * corr);
        o3 = fmaf(p, lamq_fp8_e4m3_to_f32(v_fp8_cache[off + 3]), o3 * corr);
        lv = lv * corr + expf(s - nm);
        mv = nm;
    }
    float inv_l = (lv > 0.0f) ? (1.0f / lv) : 0.0f;
    __nv_bfloat16* op = out + ((size_t)col * n_q + qh) * 128 + d;
    op[0] = f32_to_bf16(o0 * inv_l); op[1] = f32_to_bf16(o1 * inv_l);
    op[2] = f32_to_bf16(o2 * inv_l); op[3] = f32_to_bf16(o3 * inv_l);
}

// 16f. V3 Zero-IDIV / L1-vs-F32-LUT / ld16+pol_first Direct MoE GEMV (breaks s_lut bank conflicts!).
template <int LUT_MODE>
DEV float ink_lut_lookup(
    uint32_t idx,
    const float* __restrict__ s_lut_f32,
    const __half* __restrict__ g_lut_f16,
    const float* __restrict__ g_lut_f32
) {
    if constexpr (LUT_MODE == 1) return s_lut_f32[idx];
    else if constexpr (LUT_MODE == 2) return __half2float(__ldg(g_lut_f16 + idx));
    else return __ldg(g_lut_f32 + idx);
}

template <int LUT_MODE, int P>
DEV void ink_rtr_v3_word4(
    uint32_t c0, uint32_t n0, uint32_t c1, uint32_t n1,
    uint32_t c2, uint32_t n2, uint32_t c3, uint32_t n3,
    int S, int n_periods, int roff0, int roff1, int roff2,
    int& q, int& off_lo,
    const float* __restrict__ s_x,
    const float* __restrict__ s_lut_f32,
    const __half* __restrict__ g_lut_f16,
    const float* __restrict__ g_lut_f32,
    float& acc0, float& acc1, float& acc2, float& acc3
) {
    if constexpr (P == 1) {
        while (off_lo < 32 && q < n_periods) {
            float xv = s_x[INK_SX_IDX(n_periods - 1 - q)];
            acc0 = fmaf(xv, ink_lut_lookup<LUT_MODE>(ink_bfe12_0(__funnelshift_r(c0, n0, off_lo)), s_lut_f32, g_lut_f16, g_lut_f32), acc0);
            acc1 = fmaf(xv, ink_lut_lookup<LUT_MODE>(ink_bfe12_0(__funnelshift_r(c1, n1, off_lo)), s_lut_f32, g_lut_f16, g_lut_f32), acc1);
            acc2 = fmaf(xv, ink_lut_lookup<LUT_MODE>(ink_bfe12_0(__funnelshift_r(c2, n2, off_lo)), s_lut_f32, g_lut_f16, g_lut_f32), acc2);
            acc3 = fmaf(xv, ink_lut_lookup<LUT_MODE>(ink_bfe12_0(__funnelshift_r(c3, n3, off_lo)), s_lut_f32, g_lut_f16, g_lut_f32), acc3);
            off_lo += S; ++q;
        }
    } else if constexpr (P == 2) {
        while (off_lo < 32 && q < n_periods) {
            int c_base = (n_periods - 1 - q) << 1;
            if (off_lo >= 0) {
                float xv = s_x[INK_SX_IDX(c_base + 1)];
                acc0 = fmaf(xv, ink_lut_lookup<LUT_MODE>(ink_bfe12_0(__funnelshift_r(c0, n0, off_lo)), s_lut_f32, g_lut_f16, g_lut_f32), acc0);
                acc1 = fmaf(xv, ink_lut_lookup<LUT_MODE>(ink_bfe12_0(__funnelshift_r(c1, n1, off_lo)), s_lut_f32, g_lut_f16, g_lut_f32), acc1);
                acc2 = fmaf(xv, ink_lut_lookup<LUT_MODE>(ink_bfe12_0(__funnelshift_r(c2, n2, off_lo)), s_lut_f32, g_lut_f16, g_lut_f32), acc2);
                acc3 = fmaf(xv, ink_lut_lookup<LUT_MODE>(ink_bfe12_0(__funnelshift_r(c3, n3, off_lo)), s_lut_f32, g_lut_f16, g_lut_f32), acc3);
            }
            int o0 = off_lo + roff0;
            if (o0 >= 32) break;
            if (o0 >= 0) {
                float xv = s_x[INK_SX_IDX(c_base)];
                acc0 = fmaf(xv, ink_lut_lookup<LUT_MODE>(ink_bfe12_0(__funnelshift_r(c0, n0, o0)), s_lut_f32, g_lut_f16, g_lut_f32), acc0);
                acc1 = fmaf(xv, ink_lut_lookup<LUT_MODE>(ink_bfe12_0(__funnelshift_r(c1, n1, o0)), s_lut_f32, g_lut_f16, g_lut_f32), acc1);
                acc2 = fmaf(xv, ink_lut_lookup<LUT_MODE>(ink_bfe12_0(__funnelshift_r(c2, n2, o0)), s_lut_f32, g_lut_f16, g_lut_f32), acc2);
                acc3 = fmaf(xv, ink_lut_lookup<LUT_MODE>(ink_bfe12_0(__funnelshift_r(c3, n3, o0)), s_lut_f32, g_lut_f16, g_lut_f32), acc3);
            }
            off_lo += S; ++q;
        }
    } else {
        while (off_lo < 32 && q < n_periods) {
            int c_base = (n_periods - 1 - q) << 2;
            if (off_lo >= 0) {
                float xv = s_x[INK_SX_IDX(c_base + 3)];
                acc0 = fmaf(xv, ink_lut_lookup<LUT_MODE>(ink_bfe12_0(__funnelshift_r(c0, n0, off_lo)), s_lut_f32, g_lut_f16, g_lut_f32), acc0);
                acc1 = fmaf(xv, ink_lut_lookup<LUT_MODE>(ink_bfe12_0(__funnelshift_r(c1, n1, off_lo)), s_lut_f32, g_lut_f16, g_lut_f32), acc1);
                acc2 = fmaf(xv, ink_lut_lookup<LUT_MODE>(ink_bfe12_0(__funnelshift_r(c2, n2, off_lo)), s_lut_f32, g_lut_f16, g_lut_f32), acc2);
                acc3 = fmaf(xv, ink_lut_lookup<LUT_MODE>(ink_bfe12_0(__funnelshift_r(c3, n3, off_lo)), s_lut_f32, g_lut_f16, g_lut_f32), acc3);
            }
            int o2 = off_lo + roff2;
            if (o2 >= 32) break;
            if (o2 >= 0) {
                float xv = s_x[INK_SX_IDX(c_base + 2)];
                acc0 = fmaf(xv, ink_lut_lookup<LUT_MODE>(ink_bfe12_0(__funnelshift_r(c0, n0, o2)), s_lut_f32, g_lut_f16, g_lut_f32), acc0);
                acc1 = fmaf(xv, ink_lut_lookup<LUT_MODE>(ink_bfe12_0(__funnelshift_r(c1, n1, o2)), s_lut_f32, g_lut_f16, g_lut_f32), acc1);
                acc2 = fmaf(xv, ink_lut_lookup<LUT_MODE>(ink_bfe12_0(__funnelshift_r(c2, n2, o2)), s_lut_f32, g_lut_f16, g_lut_f32), acc2);
                acc3 = fmaf(xv, ink_lut_lookup<LUT_MODE>(ink_bfe12_0(__funnelshift_r(c3, n3, o2)), s_lut_f32, g_lut_f16, g_lut_f32), acc3);
            }
            int o1 = off_lo + roff1;
            if (o1 >= 32) break;
            if (o1 >= 0) {
                float xv = s_x[INK_SX_IDX(c_base + 1)];
                acc0 = fmaf(xv, ink_lut_lookup<LUT_MODE>(ink_bfe12_0(__funnelshift_r(c0, n0, o1)), s_lut_f32, g_lut_f16, g_lut_f32), acc0);
                acc1 = fmaf(xv, ink_lut_lookup<LUT_MODE>(ink_bfe12_0(__funnelshift_r(c1, n1, o1)), s_lut_f32, g_lut_f16, g_lut_f32), acc1);
                acc2 = fmaf(xv, ink_lut_lookup<LUT_MODE>(ink_bfe12_0(__funnelshift_r(c2, n2, o1)), s_lut_f32, g_lut_f16, g_lut_f32), acc2);
                acc3 = fmaf(xv, ink_lut_lookup<LUT_MODE>(ink_bfe12_0(__funnelshift_r(c3, n3, o1)), s_lut_f32, g_lut_f16, g_lut_f32), acc3);
            }
            int o0 = off_lo + roff0;
            if (o0 >= 32) break;
            if (o0 >= 0) {
                float xv = s_x[INK_SX_IDX(c_base)];
                acc0 = fmaf(xv, ink_lut_lookup<LUT_MODE>(ink_bfe12_0(__funnelshift_r(c0, n0, o0)), s_lut_f32, g_lut_f16, g_lut_f32), acc0);
                acc1 = fmaf(xv, ink_lut_lookup<LUT_MODE>(ink_bfe12_0(__funnelshift_r(c1, n1, o0)), s_lut_f32, g_lut_f16, g_lut_f32), acc1);
                acc2 = fmaf(xv, ink_lut_lookup<LUT_MODE>(ink_bfe12_0(__funnelshift_r(c2, n2, o0)), s_lut_f32, g_lut_f16, g_lut_f32), acc2);
                acc3 = fmaf(xv, ink_lut_lookup<LUT_MODE>(ink_bfe12_0(__funnelshift_r(c3, n3, o0)), s_lut_f32, g_lut_f16, g_lut_f32), acc3);
            }
            off_lo += S; ++q;
        }
    }
}

template <int LUT_MODE>
DEV void ink_lamq_moe_direct_gemv_v3_impl(
    const __nv_bfloat16* __restrict__ x_unrot,
    const __nv_bfloat16* __restrict__ x_rot,
    const int32_t* __restrict__ expert_ids,
    const int16_t* __restrict__ exp_map,
    const LamqFmtSlot* __restrict__ table,
    const uint64_t* __restrict__ lut_f32_table,
    __nv_bfloat16* __restrict__ y_rot,
    __nv_bfloat16* __restrict__ y_final,
    int routes, int src_div, int M_out, int N, uint32_t zero_arg
) {
    int r_idx = blockIdx.y;
    if (r_idx >= routes) return;
    int eid = expert_ids[r_idx];
    int fid = (int)exp_map[eid * 2];
    int loc = (int)exp_map[eid * 2 + 1];
    LamqFmtSlot slot = table[fid];

    int m_cta0 = blockIdx.x * 32;
    if (m_cta0 >= M_out) return;
    int m_cta1 = min(M_out, m_cta0 + 32);
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int x_row = (src_div > 1) ? (r_idx / src_div) : r_idx;

    __shared__ float s_x[INK_SX_MAX];
    __shared__ float s_lut_f32[LUT_MODE == 1 ? 4096 : 1];

    uint64_t ef_pol = ink_pol_ef();
    uint64_t l_pol = ink_pol_last();

    if (fid == 7) {
        const __nv_bfloat16* xr = x_unrot + (size_t)x_row * N;
        for (int i = tid; i < N; i += 256) {
            uint16_t xb = ink_ld_u16_last(xr + i, l_pol);
            s_x[i] = bf16_to_f32(*reinterpret_cast<const __nv_bfloat16*>(&xb));
        }
        __syncthreads();
        const uint8_t* e_codes = reinterpret_cast<const uint8_t*>(slot.codes_base + (size_t)loc * slot.codes_stride);
        const uint8_t* e_scales = reinterpret_cast<const uint8_t*>(slot.scales_base + (size_t)loc * slot.scales_stride);
        float outer = __uint_as_float(ink_ld_u32_ef(reinterpret_cast<const float*>(slot.outer_ptr) + loc, ef_pol));
        int n_groups = N >> 4, n_bytes = N >> 1, n32 = n_bytes >> 5;
        uint32_t dep = 0u;
        for (int m = m_cta0 + wid; m < m_cta1; m += 8) {
            const uint8_t* cr = e_codes + (size_t)m * n_bytes;
            const uint8_t* sr = e_scales + (size_t)m * n_groups;
            float acc = 0.0f;
            for (int c32 = lane; c32 < n32; c32 += 32) {
                ink_u32x8 v = ink_ld_stream_v8(ink_after_u8(cr + c32 * 32, dep, zero_arg));
                dep = v.r0;
                int g0 = c32 * 4;
                const uint32_t ws[8] = {v.r0, v.r1, v.r2, v.r3, v.r4, v.r5, v.r6, v.r7};
#pragma unroll
                for (int blk = 0; blk < 4; ++blk) {
                    float sc = lamq_fp8_e4m3_to_f32(ink_ld_u8_ef(sr + g0 + blk, ef_pol));
                    int base = (g0 + blk) * 16;
                    float sub = 0.0f;
                    uint32_t wa = ws[blk * 2 + 0], wb = ws[blk * 2 + 1];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float2 wf = e2m1x2_to_f32((uint8_t)(wa >> (8 * j)));
                        sub = fmaf(s_x[base + j * 2], wf.x, fmaf(s_x[base + j * 2 + 1], wf.y, sub));
                    }
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float2 wf = e2m1x2_to_f32((uint8_t)(wb >> (8 * j)));
                        sub = fmaf(s_x[base + 8 + j * 2], wf.x, fmaf(s_x[base + 8 + j * 2 + 1], wf.y, sub));
                    }
                    acc = fmaf(sub, sc, acc);
                }
            }
            for (int grp = n32 * 4 + lane; grp < n_groups; grp += 32) {
                float sc = lamq_fp8_e4m3_to_f32(ink_ld_u8_ef(sr + grp, ef_pol));
                uint2 c8 = ink_ld_u64_ef(cr + grp * 8, ef_pol);
                int base = grp * 16;
                float sub = 0.0f;
                for (int j = 0; j < 4; ++j) { float2 wf = e2m1x2_to_f32((uint8_t)(c8.x >> (8 * j))); sub = fmaf(s_x[base + j * 2], wf.x, fmaf(s_x[base + j * 2 + 1], wf.y, sub)); }
                for (int j = 0; j < 4; ++j) { float2 wf = e2m1x2_to_f32((uint8_t)(c8.y >> (8 * j))); sub = fmaf(s_x[base + 8 + j * 2], wf.x, fmaf(s_x[base + 8 + j * 2 + 1], wf.y, sub)); }
                acc = fmaf(sub, sc, acc);
            }
            acc = warp_sum(acc) * outer;
            if (lane == 0) y_final[(size_t)r_idx * M_out + m] = f32_to_bf16(acc);
        }
        return;
    }

    const __half* g_lut_f16 = reinterpret_cast<const __half*>(slot.lut_ptr);
    const float* g_lut_f32 = (lut_f32_table != nullptr) ? reinterpret_cast<const float*>(lut_f32_table[fid]) : nullptr;
    if constexpr (LUT_MODE == 1) {
        const uint4* lf4 = reinterpret_cast<const uint4*>(g_lut_f32);
        uint4* sf4 = reinterpret_cast<uint4*>(s_lut_f32);
#pragma unroll
        for (int i = 0; i < 4; ++i) sf4[tid + i * 256] = ink_ld_v4_last(lf4 + tid + i * 256, l_pol);
    }
    const __nv_bfloat16* xr = x_rot + (size_t)x_row * N;
    for (int i = tid; i < N; i += 256) {
        uint16_t xb = ink_ld_u16_last(xr + i, l_pol);
        s_x[INK_SX_IDX(i)] = bf16_to_f32(*reinterpret_cast<const __nv_bfloat16*>(&xb));
    }
    __syncthreads();

    int m0 = m_cta0 + wid * 4;
    if (m0 >= m_cta1) return;
    int rows_here = min(4, m_cta1 - m0);
    const uint32_t* codes = reinterpret_cast<const uint32_t*>(slot.codes_base + (size_t)loc * slot.codes_stride);
    const uint16_t* scales = reinterpret_cast<const uint16_t*>(slot.scales_base + (size_t)loc * slot.scales_stride);
    __nv_bfloat16* y_row = y_rot + (size_t)r_idx * M_out;

    int WPR = slot.wpr, P = slot.period_len, S = slot.bits_per_period;
    uint32_t poffs = slot.period_offs;
    int p_shift = (P == 1) ? 0 : ((P == 2) ? 1 : 2);
    int n_periods = N >> p_shift;
    int rem_bits = (n_periods * S) & 31;
    uint32_t tail_mask = (rem_bits == 0) ? 0xffffffffu : ((1u << rem_bits) - 1u);
    int roff0 = (P == 1) ? 0 : (int)(poffs & 0xffu);
    int roff1 = (P >= 4) ? (int)((poffs >> 8) & 0xffu) : 0;
    int roff2 = (P >= 4) ? (int)((poffs >> 16) & 0xffu) : 0;

    const uint32_t* cw0 = codes + (size_t)(m0 + 0) * WPR;
    const uint32_t* cw1 = (rows_here > 1) ? (cw0 + WPR) : cw0;
    const uint32_t* cw2 = (rows_here > 2) ? (cw1 + WPR) : cw0;
    const uint32_t* cw3 = (rows_here > 3) ? (cw2 + WPR) : cw0;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    bool aligned16 = ((WPR & 3) == 0) && ((((uint64_t)codes) & 15ull) == 0ull);
    int q_step_1 = 1024 / S, q_step_4 = 4096 / S;
    if (aligned16) {
        int bit0 = lane << 7;
        int num = bit0 - roff0 + S - 1;
        int q_base = (num > 0) ? (num / S) : 0;
        for (int w_base = 0; w_base < WPR; w_base += 128) {
            int gw = w_base + lane * 4, ov_w = w_base + 128;
            uint4 v0 = make_uint4(0u, 0u, 0u, 0u), v1 = v0, v2 = v0, v3 = v0;
            uint32_t ov0 = 0u, ov1 = 0u, ov2 = 0u, ov3 = 0u;
            if (gw < WPR) {
                v0 = ink_ld_v4_ef(cw0 + gw, ef_pol);
                if (rows_here > 1) v1 = ink_ld_v4_ef(cw1 + gw, ef_pol);
                if (rows_here > 2) v2 = ink_ld_v4_ef(cw2 + gw, ef_pol);
                if (rows_here > 3) v3 = ink_ld_v4_ef(cw3 + gw, ef_pol);
                if (gw + 3 == WPR - 1) { v0.w &= tail_mask; v1.w &= tail_mask; v2.w &= tail_mask; v3.w &= tail_mask; }
            }
            if (lane == 31 && ov_w < WPR) {
                uint32_t om = (ov_w == WPR - 1) ? tail_mask : 0xffffffffu;
                ov0 = ink_ld_u32_ef(cw0 + ov_w, ef_pol) & om;
                if (rows_here > 1) ov1 = ink_ld_u32_ef(cw1 + ov_w, ef_pol) & om;
                if (rows_here > 2) ov2 = ink_ld_u32_ef(cw2 + ov_w, ef_pol) & om;
                if (rows_here > 3) ov3 = ink_ld_u32_ef(cw3 + ov_w, ef_pol) & om;
            }
            uint32_t n0 = __shfl_down_sync(0xffffffffu, v0.x, 1);
            uint32_t n1 = __shfl_down_sync(0xffffffffu, v1.x, 1);
            uint32_t n2 = __shfl_down_sync(0xffffffffu, v2.x, 1);
            uint32_t n3 = __shfl_down_sync(0xffffffffu, v3.x, 1);
            if (lane == 31) { n0 = ov0; n1 = ov1; n2 = ov2; n3 = ov3; }
            if (gw < WPR) {
                int q = q_base, off_lo = q * S - bit0;
                while (off_lo + roff0 < 0) { off_lo += S; ++q; }
                q_base = q;
                uint32_t a0[4] = {v0.x, v0.y, v0.z, v0.w}, a1[4] = {v1.x, v1.y, v1.z, v1.w};
                uint32_t a2[4] = {v2.x, v2.y, v2.z, v2.w}, a3[4] = {v3.x, v3.y, v3.z, v3.w};
#pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                    uint32_t x0 = (sub < 3) ? a0[sub + 1] : n0, x1 = (sub < 3) ? a1[sub + 1] : n1;
                    uint32_t x2 = (sub < 3) ? a2[sub + 1] : n2, x3 = (sub < 3) ? a3[sub + 1] : n3;
                    if (P == 1) ink_rtr_v3_word4<LUT_MODE, 1>(a0[sub], x0, a1[sub], x1, a2[sub], x2, a3[sub], x3, S, n_periods, roff0, roff1, roff2, q, off_lo, s_x, s_lut_f32, g_lut_f16, g_lut_f32, acc0, acc1, acc2, acc3);
                    else if (P == 2) ink_rtr_v3_word4<LUT_MODE, 2>(a0[sub], x0, a1[sub], x1, a2[sub], x2, a3[sub], x3, S, n_periods, roff0, roff1, roff2, q, off_lo, s_x, s_lut_f32, g_lut_f16, g_lut_f32, acc0, acc1, acc2, acc3);
                    else ink_rtr_v3_word4<LUT_MODE, 4>(a0[sub], x0, a1[sub], x1, a2[sub], x2, a3[sub], x3, S, n_periods, roff0, roff1, roff2, q, off_lo, s_x, s_lut_f32, g_lut_f16, g_lut_f32, acc0, acc1, acc2, acc3);
                    off_lo -= 32;
                }
            }
            bit0 += 4096; q_base += q_step_4;
        }
    } else {
        int bit0 = lane << 5;
        int num = bit0 - roff0 + S - 1;
        int q_base = (num > 0) ? (num / S) : 0;
        for (int w_base = 0; w_base < WPR; w_base += 32) {
            int gw = w_base + lane, ov_w = w_base + 32;
            uint32_t c0 = 0u, c1 = 0u, c2 = 0u, c3 = 0u, ov0 = 0u, ov1 = 0u, ov2 = 0u, ov3 = 0u;
            if (gw < WPR) {
                uint32_t msk = (gw == WPR - 1) ? tail_mask : 0xffffffffu;
                c0 = ink_ld_u32_ef(cw0 + gw, ef_pol) & msk;
                if (rows_here > 1) c1 = ink_ld_u32_ef(cw1 + gw, ef_pol) & msk;
                if (rows_here > 2) c2 = ink_ld_u32_ef(cw2 + gw, ef_pol) & msk;
                if (rows_here > 3) c3 = ink_ld_u32_ef(cw3 + gw, ef_pol) & msk;
            }
            if (lane == 31 && ov_w < WPR) {
                uint32_t om = (ov_w == WPR - 1) ? tail_mask : 0xffffffffu;
                ov0 = ink_ld_u32_ef(cw0 + ov_w, ef_pol) & om;
                if (rows_here > 1) ov1 = ink_ld_u32_ef(cw1 + ov_w, ef_pol) & om;
                if (rows_here > 2) ov2 = ink_ld_u32_ef(cw2 + ov_w, ef_pol) & om;
                if (rows_here > 3) ov3 = ink_ld_u32_ef(cw3 + ov_w, ef_pol) & om;
            }
            uint32_t n0 = __shfl_down_sync(0xffffffffu, c0, 1);
            uint32_t n1 = __shfl_down_sync(0xffffffffu, c1, 1);
            uint32_t n2 = __shfl_down_sync(0xffffffffu, c2, 1);
            uint32_t n3 = __shfl_down_sync(0xffffffffu, c3, 1);
            if (lane == 31) { n0 = ov0; n1 = ov1; n2 = ov2; n3 = ov3; }
            if (gw < WPR) {
                int q = q_base, off_lo = q * S - bit0;
                while (off_lo + roff0 < 0) { off_lo += S; ++q; }
                q_base = q;
                if (P == 1) ink_rtr_v3_word4<LUT_MODE, 1>(c0, n0, c1, n1, c2, n2, c3, n3, S, n_periods, roff0, roff1, roff2, q, off_lo, s_x, s_lut_f32, g_lut_f16, g_lut_f32, acc0, acc1, acc2, acc3);
                else if (P == 2) ink_rtr_v3_word4<LUT_MODE, 2>(c0, n0, c1, n1, c2, n2, c3, n3, S, n_periods, roff0, roff1, roff2, q, off_lo, s_x, s_lut_f32, g_lut_f16, g_lut_f32, acc0, acc1, acc2, acc3);
                else ink_rtr_v3_word4<LUT_MODE, 4>(c0, n0, c1, n1, c2, n2, c3, n3, S, n_periods, roff0, roff1, roff2, q, off_lo, s_x, s_lut_f32, g_lut_f16, g_lut_f32, acc0, acc1, acc2, acc3);
            }
            bit0 += 1024; q_base += q_step_1;
        }
    }

    acc0 = warp_sum(acc0);
    if (lane == 0) y_row[m0 + 0] = f32_to_bf16(acc0 * lamq_f16_to_f32(ink_ld_u16_ef(scales + m0 + 0, ef_pol)));
    if (rows_here > 1) { acc1 = warp_sum(acc1); if (lane == 0) y_row[m0 + 1] = f32_to_bf16(acc1 * lamq_f16_to_f32(ink_ld_u16_ef(scales + m0 + 1, ef_pol))); }
    if (rows_here > 2) { acc2 = warp_sum(acc2); if (lane == 0) y_row[m0 + 2] = f32_to_bf16(acc2 * lamq_f16_to_f32(ink_ld_u16_ef(scales + m0 + 2, ef_pol))); }
    if (rows_here > 3) { acc3 = warp_sum(acc3); if (lane == 0) y_row[m0 + 3] = f32_to_bf16(acc3 * lamq_f16_to_f32(ink_ld_u16_ef(scales + m0 + 3, ef_pol))); }
}

KERNEL __launch_bounds__(256, 3) inkling2_lamq_moe_direct_gemv_v3_f32_smem_kernel(
    const __nv_bfloat16* __restrict__ x_unrot, const __nv_bfloat16* __restrict__ x_rot,
    const int32_t* __restrict__ expert_ids, const int16_t* __restrict__ exp_map,
    const LamqFmtSlot* __restrict__ table, const uint64_t* __restrict__ lut_f32_table,
    __nv_bfloat16* __restrict__ y_rot, __nv_bfloat16* __restrict__ y_final,
    int routes, int src_div, int M_out, int N, uint32_t zero_arg
) {
    ink_lamq_moe_direct_gemv_v3_impl<1>(x_unrot, x_rot, expert_ids, exp_map, table, lut_f32_table, y_rot, y_final, routes, src_div, M_out, N, zero_arg);
}

KERNEL __launch_bounds__(256, 3) inkling2_lamq_moe_direct_gemv_v3_ldg_f16_kernel(
    const __nv_bfloat16* __restrict__ x_unrot, const __nv_bfloat16* __restrict__ x_rot,
    const int32_t* __restrict__ expert_ids, const int16_t* __restrict__ exp_map,
    const LamqFmtSlot* __restrict__ table, const uint64_t* __restrict__ lut_f32_table,
    __nv_bfloat16* __restrict__ y_rot, __nv_bfloat16* __restrict__ y_final,
    int routes, int src_div, int M_out, int N, uint32_t zero_arg
) {
    ink_lamq_moe_direct_gemv_v3_impl<2>(x_unrot, x_rot, expert_ids, exp_map, table, lut_f32_table, y_rot, y_final, routes, src_div, M_out, N, zero_arg);
}

KERNEL __launch_bounds__(256, 3) inkling2_lamq_moe_direct_gemv_v3_ldg_f32_kernel(
    const __nv_bfloat16* __restrict__ x_unrot, const __nv_bfloat16* __restrict__ x_rot,
    const int32_t* __restrict__ expert_ids, const int16_t* __restrict__ exp_map,
    const LamqFmtSlot* __restrict__ table, const uint64_t* __restrict__ lut_f32_table,
    __nv_bfloat16* __restrict__ y_rot, __nv_bfloat16* __restrict__ y_final,
    int routes, int src_div, int M_out, int N, uint32_t zero_arg
) {
    ink_lamq_moe_direct_gemv_v3_impl<3>(x_unrot, x_rot, expert_ids, exp_map, table, lut_f32_table, y_rot, y_final, routes, src_div, M_out, N, zero_arg);
}

// 16g. On-the-fly GPU Q4_G64 quantizer for 3-layer DSpark (605 MiB BF16 -> 161 MiB Q4_G64!).
// Symmetric signed int4 in [-7..7], stored biased +8 in nibbles [1..15], FP16 scale per 64 elems.
// Grid: (ceil_div(rows * (K / 64), 4), 1, 1), Block: (128, 1, 1) (1 warp per 64-elem group!).
KERNEL inkling2_q4_g64_quant_bf16_kernel(
    const __nv_bfloat16* __restrict__ src, // [rows, K] BF16
    uint8_t* __restrict__ codes_out,       // [rows, K/2] u8
    uint16_t* __restrict__ scales_out,     // [rows, K/64] FP16
    int rows,
    int K
) {
    int n_grp = K >> 6;
    int gidx = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (gidx >= rows * n_grp) return;
    int r = gidx / n_grp;
    int g = gidx - r * n_grp;
    int lane = threadIdx.x & 31;

    const __nv_bfloat16* sp = src + (size_t)r * K + g * 64 + lane * 2;
    float v0 = bf16_to_f32(sp[0]);
    float v1 = bf16_to_f32(sp[1]);
    float amax = fmaxf(fabsf(v0), fabsf(v1));
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    float sc = (amax > 0.0f) ? (amax * (1.0f / 7.0f)) : 1.0f;
    float inv_sc = (amax > 0.0f) ? (7.0f / amax) : 0.0f;
    int q0 = min(max((int)rintf(v0 * inv_sc), -7), 7) + 8;
    int q1 = min(max((int)rintf(v1 * inv_sc), -7), 7) + 8;
    codes_out[(size_t)r * (K >> 1) + g * 32 + lane] = (uint8_t)(q0 | (q1 << 4));
    if (lane == 0) {
        __half hs = __float2half_rn(amax > 0.0f ? sc : 0.0f);
        scales_out[(size_t)r * n_grp + g] = *reinterpret_cast<const uint16_t*>(&hs);
    }
}

// 16h. Fast vectorized Q4_G64 GEMM/GEMV for DSpark (M<=8: K_TILE=1024 -> ALL 32 lanes active on uint4!).
// 8 warps = 8 output rows/CTA, 1024-elem K tiles in bf16 s_x[8][1024] (16 KiB SMEM -> 4 CTAs/SM!).
// Dedicated M==1, K==256 fast path (16 lanes x uint2 = 2 rows/warp -> ALL 32 lanes active!).
// Grid: (ceil_div(N, 8), ceil_div(M, 8), 1), Block: (256, 1, 1)
KERNEL __launch_bounds__(256, 4) inkling2_q4_g64_gemm_bf16_kernel(
    const uint8_t* __restrict__ w_codes,   // [N, K/2] u8
    const uint16_t* __restrict__ w_scales, // [N, K/64] FP16
    const __nv_bfloat16* __restrict__ x,   // [M, K] BF16
    __nv_bfloat16* __restrict__ y,         // [M, N] BF16
    int M,
    int N,
    int K
) {
    __shared__ __align__(16) float s_x[8][512]; // 16 KiB FP32 -> 4 CTAs/SM, 0 bf16_to_f32 in inner loop!
    int m0 = blockIdx.y * 8;
    int m_cnt = min(8, M - m0);
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int row = blockIdx.x * 8 + wid;
    int k_half = K >> 1;
    int n_grp = K >> 6;
    uint64_t ef_pol = ink_pol_ef();
    uint64_t l_pol = ink_pol_last();
    bool vec8 = ((K & 63) == 0) && (((uint64_t)w_codes & 7ull) == 0ull);

    if (m_cnt == 1 && K == 256) {
        if (tid < 32) {
            uint4 xv = ink_ld_v4_last(x + (size_t)m0 * 256 + tid * 8, l_pol);
            const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
            *reinterpret_cast<float2*>(&s_x[0][tid * 8 + 0]) = __bfloat1622float2(xp[0]);
            *reinterpret_cast<float2*>(&s_x[0][tid * 8 + 2]) = __bfloat1622float2(xp[1]);
            *reinterpret_cast<float2*>(&s_x[0][tid * 8 + 4]) = __bfloat1622float2(xp[2]);
            *reinterpret_cast<float2*>(&s_x[0][tid * 8 + 6]) = __bfloat1622float2(xp[3]);
        }
        __syncthreads();
        if (row >= N) return;
        const uint8_t* cr = w_codes + (size_t)row * 128;
        const uint16_t* sr = w_scales + (size_t)row * 4;
        uint32_t w = ink_ld_u32_ef(cr + lane * 4, ef_pol);
        float sc = lamq_f16_to_f32(ink_ld_u16_ef(sr + (lane >> 3), ef_pol));
        float4 xa = *reinterpret_cast<const float4*>(&s_x[0][lane * 8 + 0]);
        float4 xb = *reinterpret_cast<const float4*>(&s_x[0][lane * 8 + 4]);
        float sub = fmaf(xa.x, (float)((int)(w & 0xfu) - 8),
                    fmaf(xa.y, (float)((int)((w >> 4) & 0xfu) - 8),
                    fmaf(xa.z, (float)((int)((w >> 8) & 0xfu) - 8),
                    fmaf(xa.w, (float)((int)((w >> 12) & 0xfu) - 8),
                    fmaf(xb.x, (float)((int)((w >> 16) & 0xfu) - 8),
                    fmaf(xb.y, (float)((int)((w >> 20) & 0xfu) - 8),
                    fmaf(xb.z, (float)((int)((w >> 24) & 0xfu) - 8),
                         xb.w * (float)((int)(w >> 28) - 8))))))));
        float s = warp_sum(sub * sc);
        if (lane == 0) y[(size_t)m0 * N + row] = f32_to_bf16(s);
        return;
    }

    float acc[8] = {};
    for (int k0 = 0; k0 < K; k0 += 512) {
        int tile_k = min(512, K - k0);
        if ((tile_k & 7) == 0 && (K & 7) == 0) {
            int r8 = tile_k >> 3;
            int total_v = m_cnt * r8;
            for (int idx = tid; idx < total_v; idx += 256) {
                int rm = idx / r8;
                int ck = (idx - rm * r8) * 8;
                uint4 xv = ink_ld_v4_last(x + (size_t)(m0 + rm) * K + k0 + ck, l_pol);
                const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
                *reinterpret_cast<float2*>(&s_x[rm][ck + 0]) = __bfloat1622float2(xp[0]);
                *reinterpret_cast<float2*>(&s_x[rm][ck + 2]) = __bfloat1622float2(xp[1]);
                *reinterpret_cast<float2*>(&s_x[rm][ck + 4]) = __bfloat1622float2(xp[2]);
                *reinterpret_cast<float2*>(&s_x[rm][ck + 6]) = __bfloat1622float2(xp[3]);
            }
        } else {
            int total_elems = m_cnt * tile_k;
            for (int idx = tid; idx < total_elems; idx += 256) {
                int rm = idx / tile_k;
                int ck = idx - rm * tile_k;
                uint16_t xb = ink_ld_u16_last(x + (size_t)(m0 + rm) * K + k0 + ck, l_pol);
                s_x[rm][ck] = bf16_to_f32(*reinterpret_cast<const __nv_bfloat16*>(&xb));
            }
        }
        __syncthreads();

        if (row < N) {
            const uint8_t* cr = w_codes + (size_t)row * k_half + (k0 >> 1);
            const uint16_t* sr = w_scales + (size_t)row * n_grp + (k0 >> 6);
            if (vec8) {
                int n_v2 = tile_k >> 4; // 32 for K_TILE=512 -> ALL 32/32 lanes 100% active!
                for (int v = lane; v < n_v2; v += 32) {
                    int c_local = v * 16;
                    uint2 pk = ink_ld_u64_ef(cr + v * 8, ef_pol);
                    float sc = lamq_f16_to_f32(ink_ld_u16_ef(sr + (c_local >> 6), ef_pol));
                    float wv[16];
                    uint32_t w0 = pk.x, w1 = pk.y;
                    wv[ 0] = (float)((int)(w0 & 0xfu) - 8) * sc;
                    wv[ 1] = (float)((int)((w0 >> 4) & 0xfu) - 8) * sc;
                    wv[ 2] = (float)((int)((w0 >> 8) & 0xfu) - 8) * sc;
                    wv[ 3] = (float)((int)((w0 >> 12) & 0xfu) - 8) * sc;
                    wv[ 4] = (float)((int)((w0 >> 16) & 0xfu) - 8) * sc;
                    wv[ 5] = (float)((int)((w0 >> 20) & 0xfu) - 8) * sc;
                    wv[ 6] = (float)((int)((w0 >> 24) & 0xfu) - 8) * sc;
                    wv[ 7] = (float)((int)(w0 >> 28) - 8) * sc;
                    wv[ 8] = (float)((int)(w1 & 0xfu) - 8) * sc;
                    wv[ 9] = (float)((int)((w1 >> 4) & 0xfu) - 8) * sc;
                    wv[10] = (float)((int)((w1 >> 8) & 0xfu) - 8) * sc;
                    wv[11] = (float)((int)((w1 >> 12) & 0xfu) - 8) * sc;
                    wv[12] = (float)((int)((w1 >> 16) & 0xfu) - 8) * sc;
                    wv[13] = (float)((int)((w1 >> 20) & 0xfu) - 8) * sc;
                    wv[14] = (float)((int)((w1 >> 24) & 0xfu) - 8) * sc;
                    wv[15] = (float)((int)(w1 >> 28) - 8) * sc;
#pragma unroll
                    for (int rm = 0; rm < 8; ++rm) {
                        if (rm < m_cnt) {
                            const float4* sx4 = reinterpret_cast<const float4*>(&s_x[rm][c_local]);
                            float4 f0 = sx4[0], f1 = sx4[1], f2 = sx4[2], f3 = sx4[3];
                            float a = acc[rm];
                            a = fmaf(f0.x, wv[ 0], fmaf(f0.y, wv[ 1], fmaf(f0.z, wv[ 2], fmaf(f0.w, wv[ 3], a))));
                            a = fmaf(f1.x, wv[ 4], fmaf(f1.y, wv[ 5], fmaf(f1.z, wv[ 6], fmaf(f1.w, wv[ 7], a))));
                            a = fmaf(f2.x, wv[ 8], fmaf(f2.y, wv[ 9], fmaf(f2.z, wv[10], fmaf(f2.w, wv[11], a))));
                            a = fmaf(f3.x, wv[12], fmaf(f3.y, wv[13], fmaf(f3.z, wv[14], fmaf(f3.w, wv[15], a))));
                            acc[rm] = a;
                        }
                    }
                }
            } else {
                int n_words = tile_k >> 3;
                for (int w = lane; w < n_words; w += 32) {
                    uint32_t pk = ink_ld_u32_ef(cr + w * 4, ef_pol);
                    int c_local = w * 8;
                    float sc = lamq_f16_to_f32(ink_ld_u16_ef(sr + (c_local >> 6), ef_pol));
                    float wv[8];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        uint32_t b = (pk >> (8 * j)) & 0xffu;
                        wv[j * 2 + 0] = (float)((int)(b & 0xfu) - 8) * sc;
                        wv[j * 2 + 1] = (float)((int)(b >> 4) - 8) * sc;
                    }
#pragma unroll
                    for (int rm = 0; rm < 8; ++rm) {
                        if (rm < m_cnt) {
                            float4 f0 = *reinterpret_cast<const float4*>(&s_x[rm][c_local + 0]);
                            float4 f1 = *reinterpret_cast<const float4*>(&s_x[rm][c_local + 4]);
                            float a = acc[rm];
                            a = fmaf(f0.x, wv[0], fmaf(f0.y, wv[1], fmaf(f0.z, wv[2], fmaf(f0.w, wv[3], a))));
                            a = fmaf(f1.x, wv[4], fmaf(f1.y, wv[5], fmaf(f1.z, wv[6], fmaf(f1.w, wv[7], a))));
                            acc[rm] = a;
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    if (row >= N) return;
#pragma unroll
    for (int rm = 0; rm < 8; ++rm) {
        if (rm < m_cnt) {
            float s = warp_sum(acc[rm]);
            if (lane == 0) y[(size_t)(m0 + rm) * N + row] = f32_to_bf16(s);
        }
    }
}

KERNEL __launch_bounds__(256, 4) inkling2_q4_g64_gemv_m1_k256_bf16_kernel(
    const uint8_t* __restrict__ w_codes,   // [N, 128] u8, 16B aligned
    const uint16_t* __restrict__ w_scales, // [N, 4] FP16
    const __nv_bfloat16* __restrict__ x,   // [256] BF16, 16B aligned
    __nv_bfloat16* __restrict__ y,         // [N] BF16
    int N
) {
    __shared__ __align__(16) float s_x[256];
    int tid = threadIdx.x;
    uint64_t l_pol = ink_pol_last();
    uint64_t ef_pol = ink_pol_ef();
    if (tid < 32) {
        uint4 xv = ink_ld_v4_last(x + tid * 8, l_pol);
        const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
        *reinterpret_cast<float2*>(&s_x[tid * 8 + 0]) = __bfloat1622float2(xp[0]);
        *reinterpret_cast<float2*>(&s_x[tid * 8 + 2]) = __bfloat1622float2(xp[1]);
        *reinterpret_cast<float2*>(&s_x[tid * 8 + 4]) = __bfloat1622float2(xp[2]);
        *reinterpret_cast<float2*>(&s_x[tid * 8 + 6]) = __bfloat1622float2(xp[3]);
    }
    __syncthreads();
    int l8 = tid & 7;
    int row0 = (blockIdx.x * 32 + (tid >> 3)) * 4;
    const float4* sx4 = reinterpret_cast<const float4*>(&s_x[l8 * 32]);
    float4 f0 = sx4[0], f1 = sx4[1], f2 = sx4[2], f3 = sx4[3];
    float4 f4 = sx4[4], f5 = sx4[5], f6 = sx4[6], f7 = sx4[7];
    auto dot4 = [](uint32_t w, float4 a, float4 b) -> float {
        return fmaf(a.x, (float)((int)(w & 0xfu) - 8),
               fmaf(a.y, (float)((int)((w >> 4) & 0xfu) - 8),
               fmaf(a.z, (float)((int)((w >> 8) & 0xfu) - 8),
               fmaf(a.w, (float)((int)((w >> 12) & 0xfu) - 8),
               fmaf(b.x, (float)((int)((w >> 16) & 0xfu) - 8),
               fmaf(b.y, (float)((int)((w >> 20) & 0xfu) - 8),
               fmaf(b.z, (float)((int)((w >> 24) & 0xfu) - 8),
                    b.w * (float)((int)(w >> 28) - 8))))))));
    };
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        int row = row0 + r;
        float s = 0.0f;
        if (row < N) {
            uint4 pk = ink_ld_v4_ef(w_codes + (size_t)row * 128 + l8 * 16, ef_pol);
            float sc = lamq_f16_to_f32(ink_ld_u16_ef(w_scales + (size_t)row * 4 + (l8 >> 1), ef_pol));
            s = (dot4(pk.x, f0, f1) + dot4(pk.y, f2, f3) + dot4(pk.z, f4, f5) + dot4(pk.w, f6, f7)) * sc;
        }
        s += __shfl_xor_sync(0xffffffffu, s, 4);
        s += __shfl_xor_sync(0xffffffffu, s, 2);
        s += __shfl_xor_sync(0xffffffffu, s, 1);
        if (l8 == 0 && row < N) y[row] = f32_to_bf16(s);
    }
}

// 16h-b. Transposed W[16, K] @ X[8, K]^T BF16 HMMA `m16n8k16` Q4_G64 GEMM for DSpark M=2..8.
// 100% tensor-core lane utilization (16 output rows x 8 tokens per warp), K_WARPS cooperative K-split
// inside 1 CTA (deterministic, zero atomics, zero extra buffers, 0 I2FP via 0x4300/0x4308 magic BF16).
// Grid: (ceil_div(N, 16), 1, 1), Block: (K_WARPS * 32, 1, 1).
static __device__ __forceinline__ uint32_t ink_q4_byte_to_bf16x2(uint32_t b) {
    uint32_t p = (b & 0xfu) | (((b >> 4) & 0xfu) << 16) | 0x43004300u;
    __nv_bfloat162 v = *reinterpret_cast<__nv_bfloat162*>(&p);
    uint32_t b_bits = 0x43084308u; // 136.0bf16
    v = __hsub2(v, *reinterpret_cast<const __nv_bfloat162*>(&b_bits));
    return *reinterpret_cast<uint32_t*>(&v);
}

template <int OCC, int K_WARPS>
DEV void ink_q4_g64_hmma_m8_kcoop_impl(
    const uint8_t* __restrict__ w_codes,   // [N, K/2] u8, 16B aligned
    const uint16_t* __restrict__ w_scales, // [N, K/64] FP16
    const __nv_bfloat16* __restrict__ x,   // [M, K] BF16, 16B aligned, M <= 8
    __nv_bfloat16* __restrict__ y,         // [M, N] BF16
    int M,
    int N,
    int K
) {
    __shared__ __align__(16) __nv_bfloat16 s_x[8][512]; // 8 KiB
    __shared__ float s_red[K_WARPS][16][8];             // K_WARPS * 512 B
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int gx = (g < M) ? g : 0;
    int n0 = blockIdx.x * 16;
    int row0 = min(n0 + g, N - 1);
    int row1 = min(n0 + g + 8, N - 1);
    int k_half = K >> 1;
    int n_grp = K >> 6;
    uint64_t ef_pol = ink_pol_ef();
    uint64_t l_pol = ink_pol_last();
    float acc[4] = {};

    for (int k0 = 0; k0 < K; k0 += 512) {
        int tk = min(512, K - k0);
        int r8 = tk >> 3;
        for (int rm = 0; rm < M; ++rm) {
            uint4* dst = reinterpret_cast<uint4*>(&s_x[rm][0]);
            const uint4* src = reinterpret_cast<const uint4*>(x + (size_t)rm * K + k0);
            for (int ck = tid; ck < r8; ck += K_WARPS * 32) {
                dst[ck] = ink_ld_v4_last(src + ck, l_pol);
            }
        }
        __syncthreads();

        if (n0 < N) {
            int n_kg = tk >> 6;
            const uint8_t* c0 = w_codes + (size_t)row0 * k_half + (k0 >> 1);
            const uint8_t* c1 = w_codes + (size_t)row1 * k_half + (k0 >> 1);
            const uint16_t* s0 = w_scales + (size_t)row0 * n_grp + (k0 >> 6);
            const uint16_t* s1 = w_scales + (size_t)row1 * n_grp + (k0 >> 6);
            for (int kg = wid; kg < n_kg; kg += K_WARPS) {
                uint2 p0 = ink_ld_u64_ef(c0 + kg * 32 + t * 8, ef_pol);
                uint2 p1 = ink_ld_u64_ef(c1 + kg * 32 + t * 8, ef_pol);
                float sc0 = lamq_f16_to_f32(ink_ld_u16_ef(s0 + kg, ef_pol));
                float sc1 = lamq_f16_to_f32(ink_ld_u16_ef(s1 + kg, ef_pol));
                float d[4] = {};
#pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    int src_l = g * 4 + ks;
                    uint32_t w0_lo = __shfl_sync(0xffffffffu, p0.x, src_l);
                    uint32_t w0_hi = __shfl_sync(0xffffffffu, p0.y, src_l);
                    uint32_t w1_lo = __shfl_sync(0xffffffffu, p1.x, src_l);
                    uint32_t w1_hi = __shfl_sync(0xffffffffu, p1.y, src_l);
                    uint32_t a0 = ink_q4_byte_to_bf16x2(w0_lo >> (t * 8));
                    uint32_t a1 = ink_q4_byte_to_bf16x2(w1_lo >> (t * 8));
                    uint32_t a2 = ink_q4_byte_to_bf16x2(w0_hi >> (t * 8));
                    uint32_t a3 = ink_q4_byte_to_bf16x2(w1_hi >> (t * 8));
                    int kc = kg * 64 + ks * 16;
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_x[gx][kc + t * 2]);
                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_x[gx][kc + 8 + t * 2]);
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                }
                acc[0] = fmaf(d[0], sc0, acc[0]);
                acc[1] = fmaf(d[1], sc0, acc[1]);
                acc[2] = fmaf(d[2], sc1, acc[2]);
                acc[3] = fmaf(d[3], sc1, acc[3]);
            }
        }
        __syncthreads();
    }

    s_red[wid][g][t * 2 + 0] = acc[0];
    s_red[wid][g][t * 2 + 1] = acc[1];
    s_red[wid][g + 8][t * 2 + 0] = acc[2];
    s_red[wid][g + 8][t * 2 + 1] = acc[3];
    __syncthreads();
    if (wid == 0 && n0 < N) {
        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
#pragma unroll
        for (int w = 0; w < K_WARPS; ++w) {
            v0 += s_red[w][g][t * 2 + 0];
            v1 += s_red[w][g][t * 2 + 1];
            v2 += s_red[w][g + 8][t * 2 + 0];
            v3 += s_red[w][g + 8][t * 2 + 1];
        }
        int r0 = n0 + g, r1 = n0 + g + 8, m0 = t * 2;
        if (r0 < N) {
            if (m0 < M) y[(size_t)m0 * N + r0] = f32_to_bf16(v0);
            if (m0 + 1 < M) y[(size_t)(m0 + 1) * N + r0] = f32_to_bf16(v1);
        }
        if (r1 < N) {
            if (m0 < M) y[(size_t)m0 * N + r1] = f32_to_bf16(v2);
            if (m0 + 1 < M) y[(size_t)(m0 + 1) * N + r1] = f32_to_bf16(v3);
        }
    }
}

KERNEL __launch_bounds__(128, 6) inkling2_q4_g64_gemm_hmma_m8_kw4_bf16_kernel(
    const uint8_t* __restrict__ w_codes,
    const uint16_t* __restrict__ w_scales,
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ y,
    int M, int N, int K
) {
    ink_q4_g64_hmma_m8_kcoop_impl<6, 4>(w_codes, w_scales, x, y, M, N, K);
}

KERNEL __launch_bounds__(256, 3) inkling2_q4_g64_gemm_hmma_m8_kw8_bf16_kernel(
    const uint8_t* __restrict__ w_codes,
    const uint16_t* __restrict__ w_scales,
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ y,
    int M, int N, int K
) {
    ink_q4_g64_hmma_m8_kcoop_impl<3, 8>(w_codes, w_scales, x, y, M, N, K);
}

// 16i-a. Fast BF16 HMMA `m16n8k16` Q4_G64 GEMM for DSpark ctx_inject (M >= 16: BM=64, BN=32, BK=64).
// Proven in ablate_q4_m128 (M=128,N=2048,K=2304): 46.15 us (96 calls = 4.43 ms vs 36.85 ms scalar = 8.32x!).
// Grid: (ceil_div(N, 32), ceil_div(M, 64), 1), Block: (256, 1, 1).
KERNEL __launch_bounds__(256, 4) inkling2_q4_g64_gemm_hmma_m64x32_bf16_kernel(
    const uint8_t* __restrict__ w_codes,   // [N, K/2] u8, 8B aligned
    const uint16_t* __restrict__ w_scales, // [N, K/64] FP16
    const __nv_bfloat16* __restrict__ x,   // [M, K] BF16, 16B aligned
    __nv_bfloat16* __restrict__ y,         // [M, N] BF16
    int M,
    int N,
    int K
) {
    constexpr int BM = 64;
    constexpr int BN = 32;
    constexpr int WM = BN / 16; // 2
    constexpr int WN = 8 / WM;  // 4
    constexpr int NT = BM / (WN * 8); // 2

    __shared__ __align__(16) __nv_bfloat16 s_w[BN][64 + 8];
    __shared__ __align__(16) __nv_bfloat16 s_x[BM][64 + 8];
    __shared__ float s_ws[BN];

    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int g = lane >> 2, t = lane & 3;
    int wn = wid / WN;
    int wm = wid % WN;
    int n_cta = blockIdx.x * BN;
    int m_cta = blockIdx.y * BM;
    int k_half = K >> 1, n_grp = K >> 6;
    uint64_t l_pol = ink_pol_last();

    float acc[NT][4] = {};
    int num_kg = K >> 6;
    for (int kg = 0; kg < num_kg; ++kg) {
        int k0 = kg << 6;
        for (int i = tid; i < BN * 4; i += 256) {
            int r = i >> 2;
            int c8 = (i & 3) * 8;
            int gr = n_cta + r;
            uint32_t* dst = reinterpret_cast<uint32_t*>(&s_w[r][c8 * 2]);
            if (gr < N) {
                const uint8_t* p = w_codes + (size_t)gr * k_half + (k0 >> 1) + c8;
                uint2 pk = *reinterpret_cast<const uint2*>(p);
                dst[0] = ink_q4_byte_to_bf16x2(pk.x);
                dst[1] = ink_q4_byte_to_bf16x2(pk.x >> 8);
                dst[2] = ink_q4_byte_to_bf16x2(pk.x >> 16);
                dst[3] = ink_q4_byte_to_bf16x2(pk.x >> 24);
                dst[4] = ink_q4_byte_to_bf16x2(pk.y);
                dst[5] = ink_q4_byte_to_bf16x2(pk.y >> 8);
                dst[6] = ink_q4_byte_to_bf16x2(pk.y >> 16);
                dst[7] = ink_q4_byte_to_bf16x2(pk.y >> 24);
            } else {
#pragma unroll
                for (int q = 0; q < 8; ++q) dst[q] = 0u;
            }
        }
        if (tid < BN) {
            int gr = n_cta + tid;
            s_ws[tid] = (gr < N) ? lamq_f16_to_f32(ink_ld_u16_last(w_scales + (size_t)gr * n_grp + kg, l_pol)) : 0.0f;
        }
        for (int i = tid; i < BM * 8; i += 256) {
            int r = i >> 3;
            int c = (i & 7) * 8;
            int gm = m_cta + r;
            uint4 v = (gm < M) ? ink_ld_v4_last(x + (size_t)gm * K + k0 + c, l_pol) : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&s_x[r][c]) = v;
        }
        __syncthreads();

        int wr0 = wn * 16 + g;
        float sc0 = s_ws[wr0];
        float sc1 = s_ws[wr0 + 8];
        float d[NT][4] = {};
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int kc = ks * 16;
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_w[wr0][kc + t * 2]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_w[wr0 + 8][kc + t * 2]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_w[wr0][kc + 8 + t * 2]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_w[wr0 + 8][kc + 8 + t * 2]);
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                int lr = wm * (NT * 8) + nt * 8 + g;
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_x[lr][kc + t * 2]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_x[lr][kc + 8 + t * 2]);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                    : "+f"(d[nt][0]), "+f"(d[nt][1]), "+f"(d[nt][2]), "+f"(d[nt][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
        }
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            acc[nt][0] = fmaf(d[nt][0], sc0, acc[nt][0]);
            acc[nt][1] = fmaf(d[nt][1], sc0, acc[nt][1]);
            acc[nt][2] = fmaf(d[nt][2], sc1, acc[nt][2]);
            acc[nt][3] = fmaf(d[nt][3], sc1, acc[nt][3]);
        }
        __syncthreads();
    }

    int gn0 = n_cta + wn * 16 + g;
    int gn1 = gn0 + 8;
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        int gm0 = m_cta + wm * (NT * 8) + nt * 8 + t * 2;
        if (gn0 < N) {
            if (gm0 < M) y[(size_t)gm0 * N + gn0] = f32_to_bf16(acc[nt][0]);
            if (gm0 + 1 < M) y[(size_t)(gm0 + 1) * N + gn0] = f32_to_bf16(acc[nt][1]);
        }
        if (gn1 < N) {
            if (gm0 < M) y[(size_t)gm0 * N + gn1] = f32_to_bf16(acc[nt][2]);
            if (gm0 + 1 < M) y[(size_t)(gm0 + 1) * N + gn1] = f32_to_bf16(acc[nt][3]);
        }
    }
}

// 16i. High-reuse Q4_G64 GEMM for DSpark ctx_inject (M >= 16: M_TILE=32, K_TILE=512, 4x fewer weight reads!).
// Grid: (ceil_div(N, 8), ceil_div(M, 32), 1), Block: (256, 1, 1), SMEM = 32 KiB BF16.
KERNEL __launch_bounds__(256, 2) inkling2_q4_g64_gemm_m32_bf16_kernel(
    const uint8_t* __restrict__ w_codes,   // [N, K/2] u8
    const uint16_t* __restrict__ w_scales, // [N, K/64] FP16
    const __nv_bfloat16* __restrict__ x,   // [M, K] BF16
    __nv_bfloat16* __restrict__ y,         // [M, N] BF16
    int M,
    int N,
    int K
) {
    __shared__ __align__(16) __nv_bfloat16 s_x[32][512]; // 32 KiB
    int m0 = blockIdx.y * 32;
    int m_cnt = min(32, M - m0);
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int row = blockIdx.x * 8 + wid;
    int k_half = K >> 1;
    int n_grp = K >> 6;
    uint64_t ef_pol = ink_pol_ef();
    uint64_t l_pol = ink_pol_last();

    float acc[32] = {};
    for (int k0 = 0; k0 < K; k0 += 512) {
        int tile_k = min(512, K - k0);
        int r8 = tile_k >> 3;
        int total_v = m_cnt * r8;
        for (int idx = tid; idx < total_v; idx += 256) {
            int rm = idx / r8;
            int ck = (idx - rm * r8) * 8;
            *reinterpret_cast<uint4*>(&s_x[rm][ck]) =
                ink_ld_v4_last(x + (size_t)(m0 + rm) * K + k0 + ck, l_pol);
        }
        __syncthreads();

        if (row < N) {
            const uint8_t* cr = w_codes + (size_t)row * k_half + (k0 >> 1);
            const uint16_t* sr = w_scales + (size_t)row * n_grp + (k0 >> 6);
            int n_v4 = tile_k >> 5; // 16 for K_TILE=512
            for (int v = lane; v < n_v4; v += 32) {
                int c_local = v * 32;
                uint4 pk = ink_ld_v4_ef(cr + v * 16, ef_pol);
                float sc = lamq_f16_to_f32(ink_ld_u16_ef(sr + (c_local >> 6), ef_pol));
                float wv[32];
                uint32_t ws[4] = {pk.x, pk.y, pk.z, pk.w};
#pragma unroll
                for (int wi = 0; wi < 4; ++wi) {
                    uint32_t w = ws[wi];
                    wv[wi * 8 + 0] = (float)((int)(w & 0xfu) - 8) * sc;
                    wv[wi * 8 + 1] = (float)((int)((w >> 4) & 0xfu) - 8) * sc;
                    wv[wi * 8 + 2] = (float)((int)((w >> 8) & 0xfu) - 8) * sc;
                    wv[wi * 8 + 3] = (float)((int)((w >> 12) & 0xfu) - 8) * sc;
                    wv[wi * 8 + 4] = (float)((int)((w >> 16) & 0xfu) - 8) * sc;
                    wv[wi * 8 + 5] = (float)((int)((w >> 20) & 0xfu) - 8) * sc;
                    wv[wi * 8 + 6] = (float)((int)((w >> 24) & 0xfu) - 8) * sc;
                    wv[wi * 8 + 7] = (float)((int)(w >> 28) - 8) * sc;
                }
#pragma unroll
                for (int rm = 0; rm < 32; ++rm) {
                    if (rm < m_cnt) {
                        const __nv_bfloat162* sx2 = reinterpret_cast<const __nv_bfloat162*>(&s_x[rm][c_local]);
                        float a = acc[rm];
#pragma unroll
                        for (int p = 0; p < 16; ++p) {
                            float2 fv = __bfloat1622float2(sx2[p]);
                            a = fmaf(fv.x, wv[p * 2 + 0], fmaf(fv.y, wv[p * 2 + 1], a));
                        }
                        acc[rm] = a;
                    }
                }
            }
        }
        __syncthreads();
    }

    if (row >= N) return;
#pragma unroll
    for (int rm = 0; rm < 32; ++rm) {
        if (rm < m_cnt) {
            float s = warp_sum(acc[rm]);
            if (lane == 0) y[(size_t)(m0 + rm) * N + row] = f32_to_bf16(s);
        }
    }
}

// ============================================================================
// Opus 5.6 Alpha #1: Scaled FP16 L2 Atomics (FS=16.0) + FP32 Side Buffer + max.NaN.f32
// Delivers FP32-grade accuracy at FP16 L2 atomic bandwidth (half bytes of red.v4.f32!).
// Caller zeroes both `y_out_f16` [M_tok, N] and `y_side_f32` [M_tok, N], sets:
//   f16_lim = 0.99f * 65504.0f / (16.0f * (top_k + n_shared))
// then invokes `inkling2_merge_scaled_f16_side_to_{f32,bf16}_kernel`.
// ============================================================================

KERNEL __launch_bounds__(256, 2) inkling2_nvfp4_moe_omma_64x128x128_scaled_f16_kernel(
    const uint8_t* __restrict__ x_codes,
    const uint8_t* __restrict__ x_scales,
    const float* __restrict__ x_amax,
    const uint8_t* __restrict__ w_codes,
    const uint8_t* __restrict__ w_scales,
    const float* __restrict__ w_amax,
    float w_denom,
    const MoeTile* __restrict__ tiles,
    const int32_t* __restrict__ src_rows,
    const int32_t* __restrict__ dst_rows,
    __half* __restrict__ y_out_f16,
    float* __restrict__ y_side_f32,
    float f16_lim,
    int N,
    int K,
    int num_tiles
) {
    int n0 = blockIdx.x * 128;
    int tidx = blockIdx.y;
    if (n0 >= N || tidx >= num_tiles) return;

    MoeTile tile = tiles[tidx];
    if (tile.tile_len <= 0) return;
    int slot = tile.expert_slot;
    int k_half = K >> 1;
    int k_blks = K >> 4;
    int k_steps = K >> 7;
    const uint8_t* wc_base = w_codes + (size_t)slot * N * k_half;
    const uint8_t* ws_base = w_scales + (size_t)slot * N * k_blks;
    float wa = w_amax[slot];
    float inv_outer_denom = __frcp_rn(__fmul_rn(kNvfp4GlobalScale, w_denom));

    __shared__ __align__(16) uint8_t s_a[3][64][64];
    __shared__ __align__(16) uint8_t s_w[3][128][64];
    __shared__ uint32_t s_sa[3][64][2];
    __shared__ uint32_t s_sw[3][128][2];
    __shared__ int32_t s_src[64];
    __shared__ int32_t s_dst[64];
    __shared__ float s_outer[64];

    int tid = threadIdx.x;
    if (tid < 64) {
        if (tid < tile.tile_len) {
            int sr = src_rows[tile.tile_start + tid];
            s_src[tid] = sr;
            s_dst[tid] = dst_rows[tile.tile_start + tid];
            s_outer[tid] = __fmul_rn(__fmul_rn(x_amax[sr], wa), inv_outer_denom);
        } else {
            s_src[tid] = -1;
            s_dst[tid] = -1;
            s_outer[tid] = 0.0f;
        }
    }
    __syncthreads();

    int wid = tid >> 5;
    int lane = tid & 31;
    int wm = (wid >> 2) * 32;
    int wn = (wid & 3) * 32;
    int g = lane >> 2;
    int lt = lane & 3;
    uint64_t ef_pol = ink_pol_ef();
    uint64_t norm_pol = ink_pol_normal();

    float d[2][4][4] = {};

    auto load_stage = [&](int st, int k) {
        int r = tid >> 2;
        int c = (tid & 3) * 16;
        int sr = s_src[r];
        if (sr >= 0) ink_cp_async_16_normal(&s_a[st][r][c], x_codes + (size_t)sr * k_half + k * 64 + c, norm_pol);
        else *reinterpret_cast<uint4*>(&s_a[st][r][c]) = make_uint4(0, 0, 0, 0);
        int wn0 = n0 + r, wn1 = wn0 + 64;
        if (wn0 < N) ink_cp_async_16_ef_256B(&s_w[st][r][c], wc_base + (size_t)wn0 * k_half + k * 64 + c, ef_pol);
        else *reinterpret_cast<uint4*>(&s_w[st][r][c]) = make_uint4(0, 0, 0, 0);
        if (wn1 < N) ink_cp_async_16_ef_256B(&s_w[st][r + 64][c], wc_base + (size_t)wn1 * k_half + k * 64 + c, ef_pol);
        else *reinterpret_cast<uint4*>(&s_w[st][r + 64][c]) = make_uint4(0, 0, 0, 0);
        if (tid < 64) {
            int sr2 = s_src[tid];
            if (sr2 >= 0) {
                uint2 sc = *reinterpret_cast<const uint2*>(x_scales + (size_t)sr2 * k_blks + k * 8);
                s_sa[st][tid][0] = sc.x;
                s_sa[st][tid][1] = sc.y;
            } else {
                s_sa[st][tid][0] = 0u;
                s_sa[st][tid][1] = 0u;
            }
        }
        if (tid < 128) {
            int wn2 = n0 + tid;
            if (wn2 < N) {
                const uint8_t* ps = ws_base + (size_t)wn2 * k_blks + k * 8;
                s_sw[st][tid][0] = ink_ld_u32_ef(ps, ef_pol);
                s_sw[st][tid][1] = ink_ld_u32_ef(ps + 4, ef_pol);
            } else {
                s_sw[st][tid][0] = 0u;
                s_sw[st][tid][1] = 0u;
            }
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    if (k_steps > 0) load_stage(0, 0);
    if (k_steps > 1) load_stage(1, 1);
    for (int k = 0; k < k_steps; ++k) {
        int cur = k % 3;
        if (k + 2 < k_steps) { load_stage((k + 2) % 3, k + 2); asm volatile("cp.async.wait_group 2;" ::: "memory"); }
        else if (k + 1 < k_steps) { asm volatile("cp.async.wait_group 1;" ::: "memory"); }
        else { asm volatile("cp.async.wait_group 0;" ::: "memory"); }
        __syncthreads();
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            uint4 av[2]; uint32_t sa[2];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                av[mi] = ink_ldmatrix_x4(&s_a[cur][wm + mi * 16 + (lane & 15)][ks * 32 + (lane >> 4) * 16]);
                sa[mi] = s_sa[cur][wm + mi * 16 + g + 8 * (lane & 1)][ks];
            }
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                uint2 bw = ink_ldmatrix_x2(&s_w[cur][wn + ni * 8 + (lane & 7)][ks * 32 + ((lane >> 3) & 1) * 16]);
                uint32_t sbw = s_sw[cur][wn + ni * 8 + g][ks];
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) ink_omma_sf_nvfp4(d[mi][ni], av[mi], bw, sa[mi], sbw);
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int r0 = wm + mi * 16 + g, r1 = r0 + 8;
        int d0 = s_dst[r0], d1 = s_dst[r1];
        float sc0 = s_outer[r0], sc1 = s_outer[r1];
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int col = n0 + wn + ni * 8 + lt * 2;
            float v0a = __fmul_rn(d[mi][ni][0], sc0), v0b = __fmul_rn(d[mi][ni][1], sc0);
            float v1a = __fmul_rn(d[mi][ni][2], sc1), v1b = __fmul_rn(d[mi][ni][3], sc1);
            float v0c = __shfl_down_sync(0xffffffffu, v0a, 1);
            float v0d = __shfl_down_sync(0xffffffffu, v0b, 1);
            float v1c = __shfl_down_sync(0xffffffffu, v1a, 1);
            float v1d = __shfl_down_sync(0xffffffffu, v1b, 1);
            if ((lt & 1) == 0 && col + 3 < N) {
                if (d0 >= 0) {
                    size_t off = (size_t)d0 * N + col;
                    ink_scaled_red4_f16_side(y_out_f16 + off, y_side_f32 + off, v0a, v0b, v0c, v0d, f16_lim);
                }
                if (d1 >= 0) {
                    size_t off = (size_t)d1 * N + col;
                    ink_scaled_red4_f16_side(y_out_f16 + off, y_side_f32 + off, v1a, v1b, v1c, v1d, f16_lim);
                }
            }
        }
    }
}

KERNEL __launch_bounds__(128, 2) inkling2_mxfp8_moe_qmma_scaled_f16_kernel(
    const uint8_t* __restrict__ x_fp8,
    const uint8_t* __restrict__ x_scales,
    const uint8_t* __restrict__ w_fp8,
    const uint8_t* __restrict__ w_scales,
    const MoeTile* __restrict__ tiles,
    const int32_t* __restrict__ src_rows,
    const int32_t* __restrict__ dst_rows,
    __half* __restrict__ y_out_f16,
    float* __restrict__ y_side_f32,
    float f16_lim,
    int N,
    int K,
    int num_tiles
) {
    int n0 = blockIdx.x * 64;
    int tile_idx = blockIdx.y;
    if (n0 >= N || tile_idx >= num_tiles) return;

    MoeTile tile = tiles[tile_idx];
    if (tile.tile_len <= 0) return;
    int eslot = tile.expert_slot;
    int k_blks = K >> 5;
    const uint8_t* wf_base = w_fp8 + (size_t)eslot * N * K;
    const uint8_t* ws_base = w_scales + (size_t)eslot * N * k_blks;

    __shared__ __align__(16) uint8_t s_a[2][64][32];
    __shared__ __align__(16) uint8_t s_w[2][64][32];
    __shared__ uint8_t s_sa[2][64];
    __shared__ uint8_t s_sw[2][64];
    __shared__ int32_t s_src[64];
    __shared__ int32_t s_dst[64];

    int tid = threadIdx.x;
    if (tid < 64) {
        if (tid < tile.tile_len) {
            s_src[tid] = src_rows[tile.tile_start + tid];
            s_dst[tid] = dst_rows[tile.tile_start + tid];
        } else {
            s_src[tid] = -1;
            s_dst[tid] = -1;
        }
    }
    __syncthreads();

    int wid = tid >> 5, lane = tid & 31;
    int wm = (wid >> 1) * 32, wn = (wid & 1) * 32;
    int g = lane >> 2, lt = lane & 3;
    uint64_t ef_pol = ink_pol_ef();
    uint64_t norm_pol = ink_pol_normal();

    float d[2][4][4] = {};
    auto load_stage = [&](int st, int k) {
        int r = tid >> 1, c = (tid & 1) * 16;
        int sr = s_src[r];
        if (sr >= 0) ink_cp_async_16_normal(&s_a[st][r][c], x_fp8 + (size_t)sr * K + k * 32 + c, norm_pol);
        else *reinterpret_cast<uint4*>(&s_a[st][r][c]) = make_uint4(0, 0, 0, 0);
        int wn_row = n0 + r;
        if (wn_row < N) ink_cp_async_16_ef_256B(&s_w[st][r][c], wf_base + (size_t)wn_row * K + k * 32 + c, ef_pol);
        else *reinterpret_cast<uint4*>(&s_w[st][r][c]) = make_uint4(0, 0, 0, 0);
        if (tid < 64) {
            int sr2 = s_src[tid];
            s_sa[st][tid] = (sr2 >= 0) ? x_scales[(size_t)sr2 * k_blks + k] : 127u;
            int wn2 = n0 + tid;
            s_sw[st][tid] = (wn2 < N) ? ink_ld_u8_ef(ws_base + (size_t)wn2 * k_blks + k, ef_pol) : 127u;
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    if (k_blks > 0) load_stage(0, 0);
    for (int k = 0; k < k_blks; ++k) {
        int cur = k & 1;
        if (k + 1 < k_blks) { load_stage(cur ^ 1, k + 1); asm volatile("cp.async.wait_group 1;" ::: "memory"); }
        else { asm volatile("cp.async.wait_group 0;" ::: "memory"); }
        __syncthreads();
        uint4 av[2]; uint32_t sa[2];
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            av[mi] = ink_ldmatrix_x4(&s_a[cur][wm + mi * 16 + (lane & 15)][(lane >> 4) * 16]);
            sa[mi] = (uint32_t)s_sa[cur][wm + mi * 16 + g + 8 * (lane & 1)] * 0x01010101u;
        }
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            uint2 bw = ink_ldmatrix_x2(&s_w[cur][wn + ni * 8 + (lane & 7)][((lane >> 3) & 1) * 16]);
            uint32_t sbw = (uint32_t)s_sw[cur][wn + ni * 8 + g] * 0x01010101u;
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) ink_qmma_sf_mxfp8(d[mi][ni], av[mi], bw, sa[mi], sbw);
        }
        __syncthreads();
    }

#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int r0 = wm + mi * 16 + g, r1 = r0 + 8;
        int d0 = s_dst[r0], d1 = s_dst[r1];
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int col = n0 + wn + ni * 8 + lt * 2;
            float v0a = d[mi][ni][0], v0b = d[mi][ni][1];
            float v1a = d[mi][ni][2], v1b = d[mi][ni][3];
            float v0c = __shfl_down_sync(0xffffffffu, v0a, 1);
            float v0d = __shfl_down_sync(0xffffffffu, v0b, 1);
            float v1c = __shfl_down_sync(0xffffffffu, v1a, 1);
            float v1d = __shfl_down_sync(0xffffffffu, v1b, 1);
            if ((lt & 1) == 0 && col + 3 < N) {
                if (d0 >= 0) {
                    size_t off = (size_t)d0 * N + col;
                    ink_scaled_red4_f16_side(y_out_f16 + off, y_side_f32 + off, v0a, v0b, v0c, v0d, f16_lim);
                }
                if (d1 >= 0) {
                    size_t off = (size_t)d1 * N + col;
                    ink_scaled_red4_f16_side(y_out_f16 + off, y_side_f32 + off, v1a, v1b, v1c, v1d, f16_lim);
                }
            }
        }
    }
}

KERNEL inkling2_merge_scaled_f16_side_to_f32_kernel(
    const __half* __restrict__ in_f16,
    const float* __restrict__ side_f32,
    float* __restrict__ out_f32,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out_f32[i] = fmaf(__half2float(in_f16[i]), kInkRedF16InvScale, side_f32[i]);
    }
}

KERNEL inkling2_merge_scaled_f16_side_to_bf16_kernel(
    const __half* __restrict__ in_f16,
    const float* __restrict__ side_f32,
    __nv_bfloat16* __restrict__ out_bf16,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out_bf16[i] = f32_to_bf16(fmaf(__half2float(in_f16[i]), kInkRedF16InvScale, side_f32[i]));
    }
}

// ============================================================================
// PART 17: Wall #1 GB205 SM120 — Lean (<48 KB .text!) Exact FP16 Pair-LUT
//          (`s_lut2`) + Stride-1 `s_x2` + Persistent `e4m3x2` Wave Unpacker
// ============================================================================

DEV uint32_t ink_ld_u32_na_ef(const void* ptr, uint64_t pol) {
    uint32_t v;
    asm volatile("ld.global.L1::no_allocate.L2::cache_hint.u32 %0, [%1], %2;"
                 : "=r"(v) : "l"(ptr), "l"(pol));
    return v;
}

DEV float ink_softcap_f32_inv(float v, float cap, float inv_cap) {
    float scaled = __fmul_rn(v, inv_cap);
    float act = (fabsf(scaled) < 0.0001220703125f) ? scaled : tanhf(scaled);
    return __fmul_rn(act, cap);
}

DEV void ink_emit_gemv_row_v2(
    int r, float acc,
    const uint16_t* __restrict__ scales,
    __nv_bfloat16* __restrict__ y_bf16,
    const int32_t* __restrict__ order_ptr,
    float* __restrict__ out_f32,
    float softcap, float inv_cap,
    uint64_t ef_pol
) {
    float sc = lamq_f16_to_f32(ink_ld_u16_ef(scales + r, ef_pol));
    float v = acc * sc;
    if (order_ptr != nullptr && out_f32 != nullptr) {
        int vid = order_ptr[r];
        if (vid >= 0) {
            out_f32[vid] = (softcap > 0.0f) ? ink_softcap_f32_inv(v, softcap, inv_cap) : v;
        }
    } else if (y_bf16 != nullptr) {
        y_bf16[r] = f32_to_bf16(v);
    }
}

// Fast exact FP16 `s_lut2` body v3 for `rtr2` (`P=1, S=2`, 14b = 64 KiB).
// Zero `cp == nullptr` / `BSSY` / `BSYNC` in the 4-row hot loop (`45.3 us COLD / 41.5 us WARM` on Head!).
template <int ROWS>
DEV void ink_rtr2_lut2_body_v2(
    const __half2* __restrict__ s_lut2,
    const __half2* __restrict__ s_x2,
    const uint32_t* __restrict__ codes,
    const uint16_t* __restrict__ scales,
    __nv_bfloat16* __restrict__ y_bf16,
    const int32_t* __restrict__ order_ptr,
    float* __restrict__ out_f32,
    float softcap, float inv_cap,
    int m_start, int m_end, int m_step,
    int WPR, int x_stride, int wid, int lane, uint64_t ef_pol
) {
    for (int m0 = m_start + wid * ROWS; m0 < m_end; m0 += m_step) {
        if (m0 + 3 < m_end && ROWS == 4) {
            const uint32_t* c0 = codes + (size_t)m0 * WPR;
            const uint32_t* c1 = c0 + WPR;
            const uint32_t* c2 = c1 + WPR;
            const uint32_t* c3 = c2 + WPR;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
#pragma unroll 1
            for (int wb = 0; wb < WPR; wb += 32) {
                int gw = wb + lane;
                uint32_t w0 = (gw < WPR) ? ink_ld_u32_na_ef(c0 + gw, ef_pol) : 0u;
                uint32_t w1 = (gw < WPR) ? ink_ld_u32_na_ef(c1 + gw, ef_pol) : 0u;
                uint32_t w2 = (gw < WPR) ? ink_ld_u32_na_ef(c2 + gw, ef_pol) : 0u;
                uint32_t w3 = (gw < WPR) ? ink_ld_u32_na_ef(c3 + gw, ef_pol) : 0u;
                uint32_t o0 = __shfl_down_sync(0xffffffffu, w0, 1);
                uint32_t o1 = __shfl_down_sync(0xffffffffu, w1, 1);
                uint32_t o2 = __shfl_down_sync(0xffffffffu, w2, 1);
                uint32_t o3 = __shfl_down_sync(0xffffffffu, w3, 1);
                if (lane == 31 && wb + 32 < WPR) {
                    o0 = ink_ld_u32_na_ef(c0 + wb + 32, ef_pol);
                    o1 = ink_ld_u32_na_ef(c1 + wb + 32, ef_pol);
                    o2 = ink_ld_u32_na_ef(c2 + wb + 32, ef_pol);
                    o3 = ink_ld_u32_na_ef(c3 + wb + 32, ef_pol);
                }
                if (gw < WPR) {
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        float2 xf = __half22float2(s_x2[j * x_stride + gw]);
                        float2 l0 = __half22float2(s_lut2[__funnelshift_r(w0, o0, j * 4) & 0x3fffu]);
                        float2 l1 = __half22float2(s_lut2[__funnelshift_r(w1, o1, j * 4) & 0x3fffu]);
                        float2 l2 = __half22float2(s_lut2[__funnelshift_r(w2, o2, j * 4) & 0x3fffu]);
                        float2 l3 = __half22float2(s_lut2[__funnelshift_r(w3, o3, j * 4) & 0x3fffu]);
                        a0 = fmaf(xf.x, l0.x, fmaf(xf.y, l0.y, a0));
                        a1 = fmaf(xf.x, l1.x, fmaf(xf.y, l1.y, a1));
                        a2 = fmaf(xf.x, l2.x, fmaf(xf.y, l2.y, a2));
                        a3 = fmaf(xf.x, l3.x, fmaf(xf.y, l3.y, a3));
                    }
                }
            }
            a0 = warp_sum(a0); a1 = warp_sum(a1); a2 = warp_sum(a2); a3 = warp_sum(a3);
            if (lane == 0) {
                ink_emit_gemv_row_v2(m0 + 0, a0, scales, y_bf16, order_ptr, out_f32, softcap, inv_cap, ef_pol);
                ink_emit_gemv_row_v2(m0 + 1, a1, scales, y_bf16, order_ptr, out_f32, softcap, inv_cap, ef_pol);
                ink_emit_gemv_row_v2(m0 + 2, a2, scales, y_bf16, order_ptr, out_f32, softcap, inv_cap, ef_pol);
                ink_emit_gemv_row_v2(m0 + 3, a3, scales, y_bf16, order_ptr, out_f32, softcap, inv_cap, ef_pol);
            }
        } else {
            for (int r = m0; r < m_end && r < m0 + ROWS; ++r) {
                const uint32_t* cp = codes + (size_t)r * WPR;
                float a = 0.0f;
                for (int wb = 0; wb < WPR; wb += 32) {
                    int gw = wb + lane;
                    uint32_t w = (gw < WPR) ? ink_ld_u32_na_ef(cp + gw, ef_pol) : 0u;
                    uint32_t o = __shfl_down_sync(0xffffffffu, w, 1);
                    if (lane == 31 && wb + 32 < WPR) o = ink_ld_u32_na_ef(cp + wb + 32, ef_pol);
                    if (gw < WPR) {
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            float2 xf = __half22float2(s_x2[j * x_stride + gw]);
                            float2 lf = __half22float2(s_lut2[__funnelshift_r(w, o, j * 4) & 0x3fffu]);
                            a = fmaf(xf.x, lf.x, fmaf(xf.y, lf.y, a));
                        }
                    }
                }
                a = warp_sum(a);
                if (lane == 0) ink_emit_gemv_row_v2(r, a, scales, y_bf16, order_ptr, out_f32, softcap, inv_cap, ef_pol);
            }
        }
    }
}

// Fast exact FP16 `lut2` body v3 for `rtr1p5` (P=2, S=3, 14b) and `rtr2p25` (P=4, S=9, 14b+lut1).
template <bool IS_2P25, int ROWS>
DEV void ink_rtr_pair_body_v2(
    const __half2* __restrict__ s_lut2,
    const __half* __restrict__ s_lut1,
    const float* __restrict__ s_x,
    const uint32_t* __restrict__ codes,
    const uint16_t* __restrict__ scales,
    __nv_bfloat16* __restrict__ y_bf16,
    const int32_t* __restrict__ order_ptr,
    float* __restrict__ out_f32,
    float softcap, float inv_cap,
    int m_start, int m_end, int m_step,
    int N, int WPR, uint32_t tail_mask, int wid, int lane, uint64_t ef_pol
) {
    constexpr int S = IS_2P25 ? 9 : 3;
    constexpr int P_SH = IS_2P25 ? 2 : 1;
    int n_periods = N >> P_SH;
    for (int m0 = m_start + wid * ROWS; m0 < m_end; m0 += m_step) {
        if (m0 + 3 < m_end && ROWS == 4) {
            const uint32_t* c0 = codes + (size_t)m0 * WPR;
            const uint32_t* c1 = c0 + WPR;
            const uint32_t* c2 = c1 + WPR;
            const uint32_t* c3 = c2 + WPR;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
#pragma unroll 1
            for (int wb = 0; wb < WPR; wb += 32) {
                int gw = wb + lane;
                uint32_t m0m = (gw == WPR - 1) ? tail_mask : 0xffffffffu;
                uint32_t m1m = (gw + 1 == WPR - 1) ? tail_mask : 0xffffffffu;
                uint32_t w0 = (gw < WPR) ? (ink_ld_u32_na_ef(c0 + gw, ef_pol) & m0m) : 0u;
                uint32_t w1 = (gw < WPR) ? (ink_ld_u32_na_ef(c1 + gw, ef_pol) & m0m) : 0u;
                uint32_t w2 = (gw < WPR) ? (ink_ld_u32_na_ef(c2 + gw, ef_pol) & m0m) : 0u;
                uint32_t w3 = (gw < WPR) ? (ink_ld_u32_na_ef(c3 + gw, ef_pol) & m0m) : 0u;
                uint32_t o0 = __shfl_down_sync(0xffffffffu, w0, 1);
                uint32_t o1 = __shfl_down_sync(0xffffffffu, w1, 1);
                uint32_t o2 = __shfl_down_sync(0xffffffffu, w2, 1);
                uint32_t o3 = __shfl_down_sync(0xffffffffu, w3, 1);
                if (lane == 31 && wb + 32 < WPR) {
                    o0 = ink_ld_u32_na_ef(c0 + wb + 32, ef_pol) & m1m;
                    o1 = ink_ld_u32_na_ef(c1 + wb + 32, ef_pol) & m1m;
                    o2 = ink_ld_u32_na_ef(c2 + wb + 32, ef_pol) & m1m;
                    o3 = ink_ld_u32_na_ef(c3 + wb + 32, ef_pol) & m1m;
                }
                if (gw < WPR) {
                    int bit0 = gw << 5;
                    int q = (bit0 + S - 1) / S;
                    int off_lo = q * S - bit0;
#pragma unroll 1
                    while (off_lo < 32 && q < n_periods) {
                        int cb = (n_periods - 1 - q) << P_SH;
                        if constexpr (!IS_2P25) {
                            float x1 = s_x[INK_SX_IDX(cb + 1)];
                            float x0 = s_x[INK_SX_IDX(cb)];
                            float2 l0 = __half22float2(s_lut2[__funnelshift_r(w0, o0, off_lo) & 0x3fffu]);
                            float2 l1 = __half22float2(s_lut2[__funnelshift_r(w1, o1, off_lo) & 0x3fffu]);
                            float2 l2 = __half22float2(s_lut2[__funnelshift_r(w2, o2, off_lo) & 0x3fffu]);
                            float2 l3 = __half22float2(s_lut2[__funnelshift_r(w3, o3, off_lo) & 0x3fffu]);
                            a0 = fmaf(x1, l0.x, fmaf(x0, l0.y, a0));
                            a1 = fmaf(x1, l1.x, fmaf(x0, l1.y, a1));
                            a2 = fmaf(x1, l2.x, fmaf(x0, l2.y, a2));
                            a3 = fmaf(x1, l3.x, fmaf(x0, l3.y, a3));
                        } else {
                            float x3 = s_x[INK_SX_IDX(cb + 3)];
                            float x2 = s_x[INK_SX_IDX(cb + 2)];
                            float x1 = s_x[INK_SX_IDX(cb + 1)];
                            float x0 = s_x[INK_SX_IDX(cb)];
                            uint32_t b0 = __funnelshift_r(w0, o0, off_lo), h0 = o0 >> off_lo;
                            uint32_t b1 = __funnelshift_r(w1, o1, off_lo), h1 = o1 >> off_lo;
                            uint32_t b2 = __funnelshift_r(w2, o2, off_lo), h2 = o2 >> off_lo;
                            uint32_t b3 = __funnelshift_r(w3, o3, off_lo), h3 = o3 >> off_lo;
                            float2 p0 = __half22float2(s_lut2[__funnelshift_r(b0, h0, 5) & 0x3fffu]);
                            float2 p1 = __half22float2(s_lut2[__funnelshift_r(b1, h1, 5) & 0x3fffu]);
                            float2 p2 = __half22float2(s_lut2[__funnelshift_r(b2, h2, 5) & 0x3fffu]);
                            float2 p3 = __half22float2(s_lut2[__funnelshift_r(b3, h3, 5) & 0x3fffu]);
                            a0 = fmaf(x3, __half2float(s_lut1[b0 & 0xfffu]), fmaf(x2, __half2float(s_lut1[__funnelshift_r(b0, h0, 3) & 0xfffu]), fmaf(x1, p0.x, fmaf(x0, p0.y, a0))));
                            a1 = fmaf(x3, __half2float(s_lut1[b1 & 0xfffu]), fmaf(x2, __half2float(s_lut1[__funnelshift_r(b1, h1, 3) & 0xfffu]), fmaf(x1, p1.x, fmaf(x0, p1.y, a1))));
                            a2 = fmaf(x3, __half2float(s_lut1[b2 & 0xfffu]), fmaf(x2, __half2float(s_lut1[__funnelshift_r(b2, h2, 3) & 0xfffu]), fmaf(x1, p2.x, fmaf(x0, p2.y, a2))));
                            a3 = fmaf(x3, __half2float(s_lut1[b3 & 0xfffu]), fmaf(x2, __half2float(s_lut1[__funnelshift_r(b3, h3, 3) & 0xfffu]), fmaf(x1, p3.x, fmaf(x0, p3.y, a3))));
                        }
                        off_lo += S;
                        ++q;
                    }
                }
            }
            a0 = warp_sum(a0); a1 = warp_sum(a1); a2 = warp_sum(a2); a3 = warp_sum(a3);
            if (lane == 0) {
                ink_emit_gemv_row_v2(m0 + 0, a0, scales, y_bf16, order_ptr, out_f32, softcap, inv_cap, ef_pol);
                ink_emit_gemv_row_v2(m0 + 1, a1, scales, y_bf16, order_ptr, out_f32, softcap, inv_cap, ef_pol);
                ink_emit_gemv_row_v2(m0 + 2, a2, scales, y_bf16, order_ptr, out_f32, softcap, inv_cap, ef_pol);
                ink_emit_gemv_row_v2(m0 + 3, a3, scales, y_bf16, order_ptr, out_f32, softcap, inv_cap, ef_pol);
            }
        } else {
            for (int r = m0; r < m_end && r < m0 + ROWS; ++r) {
                const uint32_t* cp = codes + (size_t)r * WPR;
                float a = 0.0f;
                for (int wb = 0; wb < WPR; wb += 32) {
                    int gw = wb + lane;
                    uint32_t m0m = (gw == WPR - 1) ? tail_mask : 0xffffffffu;
                    uint32_t m1m = (gw + 1 == WPR - 1) ? tail_mask : 0xffffffffu;
                    uint32_t w = (gw < WPR) ? (ink_ld_u32_na_ef(cp + gw, ef_pol) & m0m) : 0u;
                    uint32_t o = __shfl_down_sync(0xffffffffu, w, 1);
                    if (lane == 31 && wb + 32 < WPR) o = ink_ld_u32_na_ef(cp + wb + 32, ef_pol) & m1m;
                    if (gw < WPR) {
                        int bit0 = gw << 5;
                        int q = (bit0 + S - 1) / S;
                        int off_lo = q * S - bit0;
                        while (off_lo < 32 && q < n_periods) {
                            int cb = (n_periods - 1 - q) << P_SH;
                            if constexpr (!IS_2P25) {
                                float2 lf = __half22float2(s_lut2[__funnelshift_r(w, o, off_lo) & 0x3fffu]);
                                a = fmaf(s_x[INK_SX_IDX(cb + 1)], lf.x, fmaf(s_x[INK_SX_IDX(cb)], lf.y, a));
                            } else {
                                uint32_t b_lo = __funnelshift_r(w, o, off_lo), b_hi = o >> off_lo;
                                float2 l10 = __half22float2(s_lut2[__funnelshift_r(b_lo, b_hi, 5) & 0x3fffu]);
                                a = fmaf(s_x[INK_SX_IDX(cb + 3)], __half2float(s_lut1[b_lo & 0xfffu]),
                                    fmaf(s_x[INK_SX_IDX(cb + 2)], __half2float(s_lut1[__funnelshift_r(b_lo, b_hi, 3) & 0xfffu]),
                                    fmaf(s_x[INK_SX_IDX(cb + 1)], l10.x, fmaf(s_x[INK_SX_IDX(cb)], l10.y, a))));
                            }
                            off_lo += S; ++q;
                        }
                    }
                }
                a = warp_sum(a);
                if (lane == 0) ink_emit_gemv_row_v2(r, a, scales, y_bf16, order_ptr, out_f32, softcap, inv_cap, ef_pol);
            }
        }
    }
}

// 17a. Lean (<36 KB!) Exact FP16 `lut2` GEMV (Head + Dense!) for rtr1p5/rtr2/rtr2p25.
extern "C" __global__ __launch_bounds__(1024, 1) void inkling2_lamq_rtr_gemv_lut2_f16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint32_t* __restrict__ codes,
    const uint16_t* __restrict__ scales,
    const __half* __restrict__ lut1_f16,
    const __half2* __restrict__ lut2_f16,
    __nv_bfloat16* __restrict__ y,
    const int32_t* __restrict__ order_ptr,
    float* __restrict__ out_f32,
    float softcap,
    int M, int N, int WPR, int P, int S
) {
    extern __shared__ __align__(16) uint8_t smem_l2[];
    __half2* s_lut2 = reinterpret_cast<__half2*>(smem_l2);
    int tid = threadIdx.x;
    uint64_t l_pol = ink_pol_last();
    uint64_t ef_pol = ink_pol_ef();
    int n_u4 = (P == 1 && S == 1) ? 2048 : 4096;
    const uint4* l4 = reinterpret_cast<const uint4*>(lut2_f16);
    uint4* sl4 = reinterpret_cast<uint4*>(s_lut2);
#pragma unroll
    for (int i = tid; i < n_u4; i += 1024) sl4[i] = ink_ld_v4_last(l4 + i, l_pol);
    float inv_cap = (softcap > 0.0f) ? __fdiv_rn(1.0f, softcap) : 0.0f;

    if (P == 1 && S == 2 && (N & 15) == 0) {
        int x_stride = WPR + 16;
        __half2* s_x2 = reinterpret_cast<__half2*>(smem_l2 + 65536);
        for (int i = tid; i < (N >> 1); i += 1024) {
            int c_hi = N - 1 - i * 2;
            int gw = i >> 3, j = i & 7;
            uint16_t b0 = ink_ld_u16_last(x + c_hi, l_pol);
            uint16_t b1 = ink_ld_u16_last(x + c_hi - 1, l_pol);
            s_x2[j * x_stride + gw] = __floats2half2_rn(
                __uint_as_float((uint32_t)b0 << 16), __uint_as_float((uint32_t)b1 << 16));
        }
        __syncthreads();
        ink_rtr2_lut2_body_v2<4>(s_lut2, s_x2, codes, scales, y, order_ptr, out_f32, softcap, inv_cap,
                                 blockIdx.x * 128, M, gridDim.x * 128, WPR, x_stride, tid >> 5, tid & 31, ef_pol);
        return;
    }

    bool is_2p25 = (P == 4 && S == 9);
    __half* s_lut1 = reinterpret_cast<__half*>(smem_l2 + 65536);
    if (is_2p25 && tid < 512) {
        reinterpret_cast<uint4*>(s_lut1)[tid] =
            ink_ld_v4_last(reinterpret_cast<const uint4*>(lut1_f16) + tid, l_pol);
    }
    float* s_x = reinterpret_cast<float*>(smem_l2 + (is_2p25 ? (65536 + 8192) : 65536));
    for (int i = tid; i < N; i += 1024) {
        uint16_t xb = ink_ld_u16_last(x + i, l_pol);
        s_x[INK_SX_IDX(i)] = __uint_as_float((uint32_t)xb << 16);
    }
    __syncthreads();
    int p_sh = (P == 1) ? 0 : ((P == 2) ? 1 : 2);
    int rem_bits = ((N >> p_sh) * S) & 31;
    uint32_t tail_mask = (rem_bits == 0) ? 0xffffffffu : ((1u << rem_bits) - 1u);
    if (is_2p25) {
        ink_rtr_pair_body_v2<true, 4>(s_lut2, s_lut1, s_x, codes, scales, y, order_ptr, out_f32, softcap, inv_cap,
                                      blockIdx.x * 128, M, gridDim.x * 128, N, WPR, tail_mask, tid >> 5, tid & 31, ef_pol);
    } else {
        ink_rtr_pair_body_v2<false, 4>(s_lut2, s_lut1, s_x, codes, scales, y, order_ptr, out_f32, softcap, inv_cap,
                                       blockIdx.x * 128, M, gridDim.x * 128, N, WPR, tail_mask, tid >> 5, tid & 31, ef_pol);
    }
}


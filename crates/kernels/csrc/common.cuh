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
        if (hits && layer >= 0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
            asm volatile("red.relaxed.gpu.global.add.u32 [%0], 1;"
                         :: "l"(&hits[(size_t)layer * 512 + id]) : "memory");
#else
            atomicAdd(&hits[(size_t)layer * 512 + id], 1u);
#endif
        }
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

// ---------------------------------------------------------------------------
// Opus 5.6 SM120 (Blackwell) shared PTX primitives
// Verified against 01_glm52_fused_moe, 02_deepseek_nsa, 03_megaqwen_decode.
// Zero --use_fast_math assumptions; exact IEEE NaN handling where needed.
// ---------------------------------------------------------------------------

// Optimistic 1-pass softmax fixed-point constants (WFRAC=13, safe up to 11 pairs x 4 lanes).
static constexpr float SM120_WFRAC = 13.0f;
static constexpr float SM120_WCLAMP = 67108864.0f;
static constexpr uint32_t SM120_WMAX = 1u << 26;
static constexpr uint32_t SM120_WMIN = 64u;

// 1-hop 64-bit fixed-point atomic all-reduce constants.
// GB205 (RTX 5070, 48 MiB L2) peaks at ASTR=512 B (1,603 clk; 128..1024 B flat);
// ASTR=4096 B (GB202 optimal) regresses +19% (1,910 clk) on GB205!
static constexpr uint32_t SM120_AR_ASTR = 512u;
static constexpr uint32_t SM120_AR_CSTR = 256u;
static constexpr float SM120_AR_MAG = 12582912.0f; // 1.5 * 2^23 -> 0x4B400000
static constexpr uint64_t SM120_AR_KOFF =
    ((uint64_t)0x4B400000u << 36) + ((uint64_t)0x4B400000u << 8);

// 12-bit e4m7 diff-encoded BF16 mask (sign + 4-bit exp + 7-bit mantissa).
static constexpr uint32_t SM120_E4M7_PM = 0x87ff87ffu;

// All-ones packed BF16x2 operand (1.0f, 1.0f) for tensor-core block reductions.
static constexpr uint32_t SM120_MMA_ONES_BF16 = 0x3f803f80u;

// Mark the beginning of a rare cold basic block (PTX ISA >= 9.0).
// Must appear as the FIRST statement inside a cold basic block; multi-block
// loops still belong at the end of the kernel source for the 64 KB I-cache preload.
#define SM120_COLD_BLOCK asm volatile(".pragma \"frequency 1\";");

// ---- 1. L2 eviction policies & cache-hinted async/vector loads ----
// On SM120, hintless ld.global drops out of L2 past ~6-10 MB!
__device__ __forceinline__ uint64_t sm120_evict_normal_policy() {
    uint64_t p;
    asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0;" : "=l"(p));
    return p;
}

__device__ __forceinline__ uint64_t sm120_evict_first_policy() {
    uint64_t p;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
    return p;
}

// Wide/contiguous streams ONLY (W >= 128 B): on GB205, .L2::256B loses -22.6%/-26.2% on
// narrow random gathers (W = 32/64 B)! Use sm120_cp_async_16_evict_first_no256B for narrow gathers.
__device__ __forceinline__ void sm120_cp_async_16_evict_first_256B(
    uint32_t smem_addr, const void* gptr, uint64_t pol) {
    asm volatile("cp.async.cg.shared.global.L2::cache_hint.L2::256B [%0], [%1], 16, %2;"
                 :: "r"(smem_addr), "l"(gptr), "l"(pol) : "memory");
}

__device__ __forceinline__ void sm120_cp_async_16_evict_first(
    uint32_t smem_addr, const void* gptr, uint64_t pol) {
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;"
                 :: "r"(smem_addr), "l"(gptr), "l"(pol) : "memory");
}

__device__ __forceinline__ void sm120_cp_async_16_evict_normal(
    uint32_t smem_addr, const void* gptr, uint64_t pol) {
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;"
                 :: "r"(smem_addr), "l"(gptr), "l"(pol) : "memory");
}

__device__ __forceinline__ void sm120_cp_async_16_evict_normal_256B(
    uint32_t smem_addr, const void* gptr, uint64_t pol) {
    asm volatile("cp.async.cg.shared.global.L2::cache_hint.L2::256B [%0], [%1], 16, %2;"
                 :: "r"(smem_addr), "l"(gptr), "l"(pol) : "memory");
}

__device__ __forceinline__ void sm120_ldg_v4_evict_normal(
    uint4& r, const void* p, uint64_t pol) {
    asm volatile("ld.global.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                 : "l"(p), "l"(pol));
}

__device__ __forceinline__ void sm120_ldg_v4_evict_first(
    uint4& r, const void* p, uint64_t pol) {
    asm volatile("ld.global.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                 : "l"(p), "l"(pol));
}

__device__ __forceinline__ void sm120_ldg_v4_evict_first_256B(
    uint4& r, const void* p, uint64_t pol) {
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                 : "l"(p), "l"(pol));
}

// SM120 ptxas requires .v8.b32/.v4.b64 with .L2::evict_first (256-bit streaming GEMV load).
// Must be 32-byte aligned. Avoid inside register-heavy loops (>12 KB blocks SMEM/MIO).
__device__ __forceinline__ void sm120_ldg_v8_evict_first(
    uint32_t (&w)[8], const void* p) {
    asm volatile("ld.global.L1::no_allocate.L2::evict_first.v8.b32 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                 : "=r"(w[0]), "=r"(w[1]), "=r"(w[2]), "=r"(w[3]),
                   "=r"(w[4]), "=r"(w[5]), "=r"(w[6]), "=r"(w[7])
                 : "l"(p));
}

// ---- 2. Vector global reductions, scaled FP16 + FP32 side buffer & max.NaN.f32 ----
__device__ __forceinline__ float sm120_max_nan_f32(float a, float b) {
    float r;
    asm("max.NaN.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

__device__ __forceinline__ uint16_t sm120_f32_to_f16_bits(float f) {
    uint16_t r;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(r) : "f"(f));
    return r;
}

__device__ __forceinline__ uint32_t sm120_pack_f16x2(float lo, float hi) {
    uint32_t r;
    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
    return r;
}

__device__ __forceinline__ uint32_t sm120_pack_bf16x2(float lo, float hi) {
    uint32_t r;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
    return r;
}

__device__ __forceinline__ void sm120_red_u32_global(uint32_t* p, uint32_t v) {
    asm volatile("red.relaxed.gpu.global.add.u32 [%0], %1;"
                 :: "l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ void sm120_red_f32_global(float* p, float v) {
    asm volatile("red.relaxed.gpu.global.add.f32 [%0], %1;"
                 :: "l"(p), "f"(v) : "memory");
}

__device__ __forceinline__ void sm120_red_v4_f32(float* p, const float (&v)[4]) {
    asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1,%2,%3,%4};"
                 :: "l"(p), "f"(v[0]), "f"(v[1]), "f"(v[2]), "f"(v[3])
                 : "memory");
}

__device__ __forceinline__ void sm120_red_v4_f16_scaled(
    uint16_t* p, const float (&f)[4], float scale = 16.0f) {
    const uint16_t v[4] = {
        sm120_f32_to_f16_bits(f[0] * scale),
        sm120_f32_to_f16_bits(f[1] * scale),
        sm120_f32_to_f16_bits(f[2] * scale),
        sm120_f32_to_f16_bits(f[3] * scale)
    };
    asm volatile("red.relaxed.gpu.global.add.noftz.v4.f16 [%0], {%1,%2,%3,%4};"
                 :: "l"(p), "h"(v[0]), "h"(v[1]), "h"(v[2]), "h"(v[3])
                 : "memory");
}

// Hybrid scaled-FP16 atomic accumulation with FP32 side buffer fallback.
// lim = 0.99f * 65504.0f / (scale * max_contributors).
// Uses max.NaN.f32 so any NaN/Inf/overflow/subnormal routes to side_f32 identically to FP32.
__device__ __forceinline__ void sm120_red_v4_f16_or_side(
    uint16_t* out_f16, float* side_f32, size_t offset, const float (&v)[4],
    float lim, float scale = 16.0f, float tiny = (1.0f / 16384.0f / 16.0f)) {
    const float m = sm120_max_nan_f32(
        sm120_max_nan_f32(fabsf(v[0]), fabsf(v[1])),
        sm120_max_nan_f32(fabsf(v[2]), fabsf(v[3])));
    if (m >= tiny && m <= lim) {
        sm120_red_v4_f16_scaled(out_f16 + offset, v, scale);
    } else {
        sm120_red_v4_f32(side_f32 + offset, v);
    }
}

// ---- 3. Uniform elect.sync UBLKRED (cp.reduce.async.bulk...add.noftz.f16) + stag() ----
// Stagger odd rows by 32 B behind even rows to avoid SMEM 8-lane column conflicts.
__host__ __device__ __forceinline__ int sm120_stag(int s, int RB) {
    return (s & 1) * (8 * RB + 32) + (s >> 1) * RB;
}

__device__ __forceinline__ void sm120_fence_proxy_async_cta() {
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}

__device__ __forceinline__ void sm120_bulk_commit() {
    asm volatile("cp.async.bulk.commit_group;" ::: "memory");
}

template <int N>
__device__ __forceinline__ void sm120_bulk_wait_read() {
    asm volatile("cp.async.bulk.wait_group.read %0;" :: "n"(N) : "memory");
}

__device__ __forceinline__ uint64_t sm120_uni_ptr(const void* p) {
    unsigned long long v = (unsigned long long)(uintptr_t)p;
    return (uint64_t)__shfl_sync(0xffffffffu, v, 0);
}

__device__ __forceinline__ uint32_t sm120_uni_val(uint32_t x) {
    return __shfl_sync(0xffffffffu, x, 0);
}

// All lanes call together; operands are broadcast via __shfl_sync(lane 0) so ptxas
// emits ONE elect.sync instead of a 50-clk/op ELECT/R2UR loop.
template <int RB>
__device__ __forceinline__ void sm120_ublkred_f16_rows(
    char* const (&dst_in)[16], uint32_t smem_base_in) {
    uint64_t p[16];
    uint32_t a[16];
    const uint32_t s = sm120_uni_val(smem_base_in);
    const uint32_t rb_u = sm120_uni_val((uint32_t)RB);
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        p[k] = sm120_uni_ptr(dst_in[k]);
        a[k] = s + (uint32_t)sm120_stag(k, RB);
    }
    sm120_fence_proxy_async_cta();
    __syncwarp();
    asm volatile(
        "{\n.reg .pred q;\n.reg .b32 t;\nelect.sync t|q, -1;\n"
        "@q cp.reduce.async.bulk.global.shared::cta.bulk_group.add.noftz.f16 [%0], [%16], %32;\n"
        "@q cp.reduce.async.bulk.global.shared::cta.bulk_group.add.noftz.f16 [%1], [%17], %32;\n"
        "@q cp.reduce.async.bulk.global.shared::cta.bulk_group.add.noftz.f16 [%2], [%18], %32;\n"
        "@q cp.reduce.async.bulk.global.shared::cta.bulk_group.add.noftz.f16 [%3], [%19], %32;\n"
        "@q cp.reduce.async.bulk.global.shared::cta.bulk_group.add.noftz.f16 [%4], [%20], %32;\n"
        "@q cp.reduce.async.bulk.global.shared::cta.bulk_group.add.noftz.f16 [%5], [%21], %32;\n"
        "@q cp.reduce.async.bulk.global.shared::cta.bulk_group.add.noftz.f16 [%6], [%22], %32;\n"
        "@q cp.reduce.async.bulk.global.shared::cta.bulk_group.add.noftz.f16 [%7], [%23], %32;\n"
        "@q cp.reduce.async.bulk.global.shared::cta.bulk_group.add.noftz.f16 [%8], [%24], %32;\n"
        "@q cp.reduce.async.bulk.global.shared::cta.bulk_group.add.noftz.f16 [%9], [%25], %32;\n"
        "@q cp.reduce.async.bulk.global.shared::cta.bulk_group.add.noftz.f16 [%10], [%26], %32;\n"
        "@q cp.reduce.async.bulk.global.shared::cta.bulk_group.add.noftz.f16 [%11], [%27], %32;\n"
        "@q cp.reduce.async.bulk.global.shared::cta.bulk_group.add.noftz.f16 [%12], [%28], %32;\n"
        "@q cp.reduce.async.bulk.global.shared::cta.bulk_group.add.noftz.f16 [%13], [%29], %32;\n"
        "@q cp.reduce.async.bulk.global.shared::cta.bulk_group.add.noftz.f16 [%14], [%30], %32;\n"
        "@q cp.reduce.async.bulk.global.shared::cta.bulk_group.add.noftz.f16 [%15], [%31], %32;\n"
        "}"
        :: "l"(p[0]), "l"(p[1]), "l"(p[2]), "l"(p[3]),
           "l"(p[4]), "l"(p[5]), "l"(p[6]), "l"(p[7]),
           "l"(p[8]), "l"(p[9]), "l"(p[10]), "l"(p[11]),
           "l"(p[12]), "l"(p[13]), "l"(p[14]), "l"(p[15]),
           "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
           "r"(a[4]), "r"(a[5]), "r"(a[6]), "r"(a[7]),
           "r"(a[8]), "r"(a[9]), "r"(a[10]), "r"(a[11]),
           "r"(a[12]), "r"(a[13]), "r"(a[14]), "r"(a[15]),
           "r"(rb_u)
        : "memory");
}

__device__ __forceinline__ void sm120_ublkred_f16_single(
    void* dst_in, uint32_t smem_src_in, uint32_t bytes_in) {
    uint64_t p = sm120_uni_ptr(dst_in);
    uint32_t s = sm120_uni_val(smem_src_in);
    uint32_t n = sm120_uni_val(bytes_in);
    sm120_fence_proxy_async_cta();
    __syncwarp();
    asm volatile(
        "{\n.reg .pred q;\n.reg .b32 t;\nelect.sync t|q, -1;\n"
        "@q cp.reduce.async.bulk.global.shared::cta.bulk_group.add.noftz.f16 [%0], [%1], %2;\n"
        "}" :: "l"(p), "r"(s), "r"(n) : "memory");
}

__device__ __forceinline__ void sm120_bulk_sums_u32(
    uint32_t* dst, uint32_t src_smem, uint32_t bytes_16b_aligned) {
    asm volatile("cp.reduce.async.bulk.global.shared::cta.bulk_group.add.u32 [%0], [%1], %2;"
                 :: "l"(dst), "r"(src_smem), "r"(bytes_16b_aligned) : "memory");
}

// ---- 4. Lock-free SMEM atom.relaxed.cta.shared.exch.b128 (separate m & v regs!) ----
__device__ __forceinline__ uint4 sm120_take128_exch(uint32_t smem_addr) {
    uint4 r;
    asm volatile(
        "{\n.reg .b128 v, m;\n.reg .b64 lo, hi;\n"
        "mov.b64 lo, -1;\n"
        "mov.b128 m, {lo, lo};\n"
        "atom.relaxed.cta.shared.exch.b128 v, [%4], m;\n"
        "mov.b128 {lo, hi}, v;\n"
        "mov.b64 {%0, %1}, lo;\n"
        "mov.b64 {%2, %3}, hi;\n}"
        : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
        : "r"(smem_addr)
        : "memory");
    return r;
}

__device__ __forceinline__ void sm120_release128_exch(
    uint32_t smem_addr, uint4 val, bool on) {
    asm volatile(
        "{\n.reg .pred pp;\n.reg .b128 v;\n.reg .b64 lo, hi;\n"
        "setp.ne.b32 pp, %5, 0;\n"
        "mov.b64 lo, {%1, %2};\n"
        "mov.b64 hi, {%3, %4};\n"
        "mov.b128 v, {lo, hi};\n"
        "@pp st.relaxed.cta.shared.b128 [%0], v;\n}"
        :: "r"(smem_addr), "r"(val.x), "r"(val.y), "r"(val.z), "r"(val.w), "r"((uint32_t)on)
        : "memory");
}

__device__ __forceinline__ uint32_t sm120_add_f16x2_u32(uint32_t a, uint32_t b) {
    uint32_t r;
    asm("add.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
    return r;
}

// ---- 5. 1-hop 64-bit fixed-point atomic all-reduce + relaxed/acquire polling ----
__device__ __forceinline__ uint64_t sm120_ar64_pack(float a, float b) {
    const float va = a + SM120_AR_MAG;
    const float vb = b + SM120_AR_MAG;
    const uint32_t lo = (__float_as_uint(vb) << 8) + 1u;
    const uint32_t hi = (__float_as_uint(va) << 4) + 0x4Bu;
    return ((uint64_t)hi << 32) | (uint64_t)lo;
}

__device__ __forceinline__ void sm120_ar64_unpack_delta(
    uint64_t delta, float lsb, float& out_a, float& out_b) {
    // Bit 35 is the sign bit of the 28-bit b field; adding 1<<35 cancels borrow into a.
    const int32_t ai = ((int32_t)((delta + 0x0000000800000000ULL) >> 32)) >> 4;
    const int32_t bi = ((int32_t)((delta << 28) >> 32)) >> 4;
    out_a = (float)ai * lsb;
    out_b = (float)bi * lsb;
}

__device__ __forceinline__ void sm120_red_u64(uint64_t addr, uint64_t packed) {
    asm volatile("red.relaxed.gpu.global.add.u64 [%0], %1;"
                 :: "l"(addr), "l"(packed) : "memory");
}

__device__ __forceinline__ void sm120_st_relaxed_u64(uint64_t addr, uint64_t val) {
    asm volatile("st.relaxed.gpu.global.u64 [%0], %1;"
                 :: "l"(addr), "l"(val) : "memory");
}

__device__ __forceinline__ uint64_t sm120_ld_relaxed_u64(uint64_t addr) {
    uint64_t v;
    asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(addr) : "memory");
    return v;
}

__device__ __forceinline__ uint2 sm120_ld_relaxed_v2_u64(uint64_t addr) {
    unsigned long long a, b;
    asm volatile("ld.relaxed.gpu.global.v2.u64 {%0,%1}, [%2];"
                 : "=l"(a), "=l"(b) : "l"(addr) : "memory");
    return make_uint2((uint32_t)a, (uint32_t)b); // low-32 convenience; use _u64_pair below for full 64-bit
}

__device__ __forceinline__ void sm120_ld_relaxed_v2_u64_pair(
    uint64_t addr, uint64_t& a, uint64_t& b) {
    unsigned long long x, y;
    asm volatile("ld.relaxed.gpu.global.v2.u64 {%0,%1}, [%2];"
                 : "=l"(x), "=l"(y) : "l"(addr) : "memory");
    a = (uint64_t)x;
    b = (uint64_t)y;
}

__device__ __forceinline__ uint32_t sm120_ld_acquire_u32(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ uint32_t sm120_ld_relaxed_u32(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

// ---- 6. Compiler-forcing helpers, ones-MMA reduction & 12-bit e4m7 codec ----
__device__ __forceinline__ uint32_t sm120_uni(uint32_t x, uint32_t lane) {
    uint32_t r;
    asm("{ .reg .pred p; .reg .b32 s; shr.u32 s, %1, %2; and.b32 s, s, 1; "
        "setp.ne.u32 p, s, 0; vote.sync.ballot.b32 %0, p, 0xffffffff; }"
        : "=r"(r) : "r"(x), "r"(lane));
    return r;
}

__device__ __forceinline__ uint32_t sm120_uni(uint32_t x) {
    return sm120_uni(x, threadIdx.x & 31u);
}

__device__ __forceinline__ uint32_t sm120_opq(uint32_t x) {
    return __shfl_sync(0xffffffffu, x, threadIdx.x & 31u);
}

__device__ __forceinline__ uint32_t sm120_relane() {
    uint32_t t;
    asm volatile("mov.u32 %0, %%tid.x;" : "=r"(t));
    return t;
}

__device__ __forceinline__ uint32_t sm120_recta_x() {
    uint32_t c;
    asm volatile("mov.u32 %0, %%ctaid.x;" : "=r"(c));
    return c;
}

__device__ __forceinline__ void sm120_pin4(
    uint32_t& a, uint32_t& b, uint32_t& c, uint32_t& d) {
    asm volatile("" : "+r"(a), "+r"(b), "+r"(c), "+r"(d));
}

__device__ __forceinline__ void sm120_kill_zero(uint32_t& x) {
    asm volatile("mov.b32 %0, 0;" : "=r"(x));
}

__device__ __forceinline__ float sm120_ex2_approx_ftz(float x) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ float sm120_rcp_approx_ftz(float x) {
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ uint32_t sm120_clk32() {
    uint32_t c;
    asm volatile("mov.u32 %0, %%clock;" : "=r"(c));
    return c;
}

__device__ __forceinline__ uint64_t sm120_globaltimer() {
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

__device__ __forceinline__ void sm120_mma_f32_bf16(
    float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void sm120_mma0_f32_bf16(
    float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
        : "=f"(c[0]), "=f"(c[1]), "=f"(c[2]), "=f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "f"(0.0f));
}

// All-ones (0x3f803f80u) left-operand BF16 MMA: sums B columns across a warp in tensor cores.
__device__ __forceinline__ void sm120_mma_ones_f32_bf16(
    float (&c)[4], uint32_t b0, uint32_t b1) {
    sm120_mma_f32_bf16(c, SM120_MMA_ONES_BF16, SM120_MMA_ONES_BF16,
                       SM120_MMA_ONES_BF16, SM120_MMA_ONES_BF16, b0, b1);
}

__device__ __forceinline__ uint32_t sm120_bf16_pair_split(float v) {
    const float h = __uint_as_float(__float_as_uint(v) & 0xffff0000u);
    return sm120_pack_bf16x2(v - h, h);
}

__device__ __forceinline__ void sm120_allsum2_bf16(float& x, float& y) {
    float c[4], e[4];
    sm120_mma0_f32_bf16(c, SM120_MMA_ONES_BF16, 0u, 0u, SM120_MMA_ONES_BF16,
                        sm120_bf16_pair_split(x), sm120_bf16_pair_split(y));
    sm120_mma0_f32_bf16(e, sm120_bf16_pair_split(c[0]), sm120_bf16_pair_split(c[2]),
                        sm120_bf16_pair_split(c[1]), sm120_bf16_pair_split(c[3]),
                        SM120_MMA_ONES_BF16, SM120_MMA_ONES_BF16);
    x = e[0];
    y = e[2];
}

__host__ __device__ __forceinline__ uint32_t sm120_rotr32(uint32_t v, int s) {
    return (v >> s) | (v << (32 - s));
}

// 7-instruction zero-mask diff-encoded 12-bit e4m7 BF16 codec (4 bf16x2 <-> 3 u32).
__host__ __device__ __forceinline__ void sm120_pack12_e4m7(
    const uint32_t* a, uint32_t& p0, uint32_t& p1, uint32_t& p2) {
    uint32_t s = a[0] + (a[1] >> 4) + (a[2] >> 8);
    const uint32_t D = sm120_rotr32(a[3], 28);
    const uint32_t e0 = ((D >> 3) - (s >> 3)) & 0xfffu;
    s += e0 << 3;
    const uint32_t e1 = ((D >> 19) - (s >> 19)) & 0xfffu;
    const uint32_t E = (e0 << 3) | (e1 << 19);
    p0 = (a[0] & SM120_E4M7_PM) | (E & 0x78007800u);
    p1 = (a[1] & SM120_E4M7_PM) | ((E & 0x07800780u) << 4);
    p2 = (a[2] & SM120_E4M7_PM) | ((E & 0x00780078u) << 8);
}

__host__ __device__ __forceinline__ void sm120_unpack12_e4m7(
    uint32_t p0, uint32_t p1, uint32_t p2, uint32_t* a) {
    const uint32_t s = p0 + (p1 >> 4) + (p2 >> 8);
    a[0] = p0 & SM120_E4M7_PM;
    a[1] = p1 & SM120_E4M7_PM;
    a[2] = p2 & SM120_E4M7_PM;
    a[3] = sm120_rotr32(s, 4) & SM120_E4M7_PM;
}

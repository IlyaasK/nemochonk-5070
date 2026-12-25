// DSA: NVFP4 KV cache append, FP8 indexer K append, indexer scores, top-2048, MQA attention.
#include "common.cuh"
#include <float.h>

// Fire-and-forget SMEM histogram increment (no return-value stall vs atomicAdd).
__device__ __forceinline__ void sm120_sadd_u32(unsigned* p, unsigned v) {
    asm volatile("red.relaxed.cta.shared.add.u32 [%0], %1;"
                 :: "r"((uint32_t)__cvta_generic_to_shared(p)), "r"(v) : "memory");
}

__device__ __forceinline__ void sm120_sadd_i32(int* p, int v) {
    asm volatile("red.relaxed.cta.shared.add.u32 [%0], %1;"
                 :: "r"((uint32_t)__cvta_generic_to_shared(p)), "r"((uint32_t)v) : "memory");
}

__device__ __forceinline__ float warp_sum_all(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float warp_max_all(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    return v;
}

// ---------------------------------------------------------------------------
// NVFP4 KV append: block-16 E2M1 + F16 scale (320 B/token/layer total for K+V).
// One block of 64 threads (warp0=K, warp1=V) per token; grid.x = rows.
// k_q/v_q: [capacity, 128] u8; k_s/v_s: [capacity, 16] u16 F16 bits;
// k/v input: [rows, 256] BF16. pos0 = first cache position.
// ---------------------------------------------------------------------------
__device__ __forceinline__ void encode_nvfp4_256(const uint16_t* src, int lane,
                                                 uint8_t* qout, uint16_t* sout) {
    float x[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) x[j] = bf16_to_f32_dev(src[lane * 8 + j]);
    float amax = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) amax = fmaxf(amax, fabsf(x[j]));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    uint16_t sc_h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(sc_h) : "f"(amax * (1.f / 6.f)));
    float sc = f16_to_f32_dev(sc_h);
    float inv = (sc > 1e-12f) ? (1.0f / sc) : 0.0f;
    // E2M1 midpoints round away from zero in the cache format. Setting
    // bit zero nudges exact ties up without crossing a threshold from below.
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float u = x[j] * inv;
        x[j] = __uint_as_float(u == 0.f ? 0u : __float_as_uint(u) | 1u);
    }
    uint32_t packed;
    asm("{ .reg .b8 a,b,c,d;"
        "cvt.rn.satfinite.e2m1x2.f32 a, %2, %1;"
        "cvt.rn.satfinite.e2m1x2.f32 b, %4, %3;"
        "cvt.rn.satfinite.e2m1x2.f32 c, %6, %5;"
        "cvt.rn.satfinite.e2m1x2.f32 d, %8, %7;"
        "mov.b32 %0, {a,b,c,d}; }"
        : "=r"(packed) : "f"(x[0]), "f"(x[1]), "f"(x[2]), "f"(x[3]),
                         "f"(x[4]), "f"(x[5]), "f"(x[6]), "f"(x[7]));
    *reinterpret_cast<uint32_t*>(qout + lane * 4) = packed;
    if ((lane & 1) == 0) {
        sout[lane >> 1] = sc_h;
    }
}

extern "C" __global__ void dsa_kv_append_nvfp4_kernel(
    const uint16_t* __restrict__ k_in,  // [rows, 256] BF16
    const uint16_t* __restrict__ v_in,  // [rows, 256] BF16
    uint8_t* __restrict__ k_q,          // [capacity, 128] u8
    uint16_t* __restrict__ k_s,         // [capacity, 16] u16 F16 bits
    uint8_t* __restrict__ v_q,          // [capacity, 128] u8
    uint16_t* __restrict__ v_s,         // [capacity, 16] u16 F16 bits
    int pos0, int rows) {
    int row = blockIdx.x;
    if (row >= rows) return;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int pos = pos0 + row;
    if (warp == 0) {
        encode_nvfp4_256(k_in + (size_t)row * 256, lane,
                         k_q + (size_t)pos * 128, k_s + (size_t)pos * 16);
    } else {
        encode_nvfp4_256(v_in + (size_t)row * 256, lane,
                         v_q + (size_t)pos * 128, v_s + (size_t)pos * 16);
    }
}

// ---------------------------------------------------------------------------
// Mapped NVFP4 planes. Copy bytes without converting either codes or scales.
// Dense prefill uses 16 contiguous rows per CTA. Sparse lists need only
// one warp per token, even when the same token serves all sixteen heads.
extern "C" __global__ void dsa_stage_visible_kernel(
    const uint4* kq, const uint4* ks, const uint4* vq, const uint4* vs,
    uint4* dq, uint4* ds, uint4* eq, uint4* es, int rows) {
    int i = blockIdx.x * 128 + threadIdx.x;
    if (i < rows * 8) {
        uint4 k = kq[i], v = vq[i];
        dq[i] = k;
        eq[i] = v;
    }
    if (i < rows * 2) {
        uint4 k = ks[i], v = vs[i];
        ds[i] = k;
        es[i] = v;
    }
}

// One cache line is one selected token. DSA, unlike a block indexer, can
// select isolated positions. Avoid fetching three unselected neighbours.
// Each append starts a new claim interval. A tag holds position + 1, or
// zero for invalid. The high bit protects a line until MQA has consumed
// it on the same stream. No epoch counter can wrap or survive a rewrite.
constexpr unsigned Claimed = 0x80000000u;
extern "C" __global__ void dsa_cache_prepare_kernel(
    unsigned* tags, int slots, int pos0, int end) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= slots) return;
    unsigned key = tags[i] & ~Claimed;
    tags[i] = key > pos0 && key <= end ? 0 : key;
}

// Only the CAS winner copies a line. Other warps publish its slot but
// never read the payload in this launch. In each unsuccessful iteration
// at least one more way is permanently claimed for this call.
__device__ __forceinline__ int claim_token(
    unsigned* tags, int slots, int pos, int overflow, bool& copy) {
    unsigned key = pos + 1;
    int set = (pos % (slots / 4)) * 4;
    for (;;) {
        int victim = -1;
        unsigned expected = 0;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            unsigned old = sm120_ld_relaxed_u32(tags + set + w);
            if (old == (Claimed | key)) return set + w;
            if (old == key || (!(old & Claimed) && expected != key &&
                               (victim < 0 || old == 0))) {
                victim = set + w;
                expected = old;
            }
        }
        if (victim < 0) {
            copy = true;
            return overflow;
        }
        if (atomicCAS(tags + victim, expected, Claimed | key) == expected) {
            copy = expected != key;
            return victim;
        }
    }
}

// With slots == 0 the zeroed position table deduplicates a prefill wave.
// The first occurrence to claim a position supplies its own entry number
// as slot. Thus even completely disjoint rows cannot exceed rows * 2048.
// The selector output is private to this call and rewritten in place.
extern "C" __global__ void dsa_stage_selected_kernel(
    const uint4* kq, const uint4* ks, const uint4* vq, const uint4* vs,
    uint4* dq, uint4* ds, uint4* eq, uint4* es, int* selected,
    unsigned* tags, int slots, int overflow) {
    int lane = threadIdx.x & 31;
    int i = blockIdx.x * 4 + (threadIdx.x >> 5);
    int pos = 0, slot = 0, copy = 0;
    if (!lane) {
        pos = selected[i];
        if (slots) {
            bool fill = false;
            slot = claim_token(tags, slots, pos, overflow + i, fill);
            copy = fill;
        } else {
            unsigned prev = atomicCAS(tags + pos, 0u, i + 1u);
            slot = prev ? int(prev - 1) : i;
            copy = !prev;
        }
        selected[i] = slot;
    }
    if (!__shfl_sync(0xffffffffu, copy, 0)) return;
    pos = __shfl_sync(0xffffffffu, pos, 0);
    slot = __shfl_sync(0xffffffffu, slot, 0);
    if (lane < 8) {
        uint4 k = kq[pos * 8 + lane], v = vq[pos * 8 + lane];
        dq[slot * 8 + lane] = k;
        eq[slot * 8 + lane] = v;
    }
    if (lane < 2) {
        uint4 k = ks[pos * 2 + lane], v = vs[pos * 2 + lane];
        ds[slot * 2 + lane] = k;
        es[slot * 2 + lane] = v;
    }
}

// Persistent bounded-grid prefill staging kernel for async 2-stream overlap:
// uses only 16 CTAs (64 warps = 2.7% of GPU threads) while saturating PCIe Gen5,
// leaving >95% of SM compute free for concurrent indexer/MQA on compute stream.
extern "C" __global__ void dsa_stage_selected_persistent_kernel(
    const uint4* kq, const uint4* ks, const uint4* vq, const uint4* vs,
    uint4* dq, uint4* ds, uint4* eq, uint4* es, int* selected,
    unsigned* tags, int total_entries) {
    int lane = threadIdx.x & 31;
    int warp_id = blockIdx.x * 4 + (threadIdx.x >> 5);
    int num_warps = gridDim.x * 4;
    for (int i = warp_id; i < total_entries; i += num_warps) {
        int pos = 0, slot = 0, copy = 0;
        if (!lane) {
            pos = selected[i];
            unsigned prev = atomicCAS(tags + pos, 0u, (unsigned)(i + 1));
            slot = prev ? int(prev - 1) : i;
            copy = !prev;
            selected[i] = slot;
        }
        if (!__shfl_sync(0xffffffffu, copy, 0)) continue;
        pos = __shfl_sync(0xffffffffu, pos, 0);
        slot = __shfl_sync(0xffffffffu, slot, 0);
        if (lane < 8) {
            uint4 k = kq[(size_t)pos * 8 + lane], v = vq[(size_t)pos * 8 + lane];
            dq[(size_t)slot * 8 + lane] = k;
            eq[(size_t)slot * 8 + lane] = v;
        }
        if (lane < 2) {
            uint4 k = ks[(size_t)pos * 2 + lane], v = vs[(size_t)pos * 2 + lane];
            ds[(size_t)slot * 2 + lane] = k;
            es[(size_t)slot * 2 + lane] = v;
        }
    }
}

// ---------------------------------------------------------------------------
// DSA indexer K append FP8:
// LayerNorm(eps=1e-6) over first 128 dims of kw [rows,132] BF16 -> amax/448 -> FP8 E4M3FN.
// k_fp8: [capacity, 128] u8; k_scale: [capacity] F32; k_norm_w/b [128] BF16.
// ---------------------------------------------------------------------------
// Cache row layout: 128 FP8 bytes + 4-byte F32 scale = 132 B/token/layer.
template<int Stride>
__device__ __forceinline__ void append_index_key(
    const uint16_t* __restrict__ kw,        // [rows, Stride] BF16
    const uint16_t* __restrict__ k_norm_w,  // [128] BF16
    const uint16_t* __restrict__ k_norm_b,  // [128] BF16
    uint8_t* __restrict__ k_cache,          // [capacity, 132] bytes
    int pos0, int rows) {
    int row = blockIdx.x;
    if (row >= rows) return;
    int lane = threadIdx.x & 31;
    int pos = pos0 + row;
    const uint16_t* src = kw + (size_t)row * Stride;
    float x[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) x[j] = bf16_to_f32_dev(src[lane * 4 + j]);
    float sum = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) sum += x[j];
    float mean = warp_sum_all(sum) / 128.0f;
    float var = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float d = x[j] - mean;
        var += d * d;
    }
    float inv = 1.0f / sqrtf(warp_sum_all(var) / 128.0f + 1e-6f);
    float y[4];
    float amax = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int idx = lane * 4 + j;
        y[j] = ((x[j] - mean) * inv) * bf16_to_f32_dev(k_norm_w[idx])
             + bf16_to_f32_dev(k_norm_b[idx]);
        amax = fmaxf(amax, fabsf(y[j]));
    }
    amax = warp_max_all(amax);
    float sc = fmaxf(amax * 0.002232143f, 1e-12f);
    uint8_t* rowptr = k_cache + (size_t)pos * 132;
    uint16_t lo = fp8_pair(y[0] / sc, y[1] / sc);
    uint16_t hi = fp8_pair(y[2] / sc, y[3] / sc);
    reinterpret_cast<uint32_t*>(rowptr)[lane] = lo | ((uint32_t)hi << 16);
    if (lane == 0) *reinterpret_cast<float*>(rowptr + 128) = sc;
}

extern "C" __global__ void dsa_indexer_k_append_128_fp8_kernel(
    const uint16_t* wk, const uint16_t* w, const uint16_t* b, uint8_t* cache, int pos, int rows) {
    append_index_key<128>(wk, w, b, cache, pos, rows);
}

// ---------------------------------------------------------------------------
// 2-Level 32:1 Coarse-to-Fine Block Indexer (Step 5, ctx > 131,072, Fast prefill)
// Maintains one 132-byte FP8 mean key per 32 tokens (4.125 B/tok = 33 MiB @ 1M).
// ---------------------------------------------------------------------------
extern "C" __global__ void dsa_indexer_coarse_pool32_kernel(
    const uint8_t* __restrict__ k_cache,
    uint8_t* __restrict__ k_coarse,
    int blk0, int n_blocks, int n_keys) {
    int bi = blockIdx.x;
    if (bi >= n_blocks) return;
    int b = blk0 + bi;
    int t_lo = b * 32;
    int t_hi = min(n_keys, t_lo + 32);
    int cnt = t_hi - t_lo;
    if (cnt <= 0) return;
    int lane = threadIdx.x & 31;
    float acc[4] = {};
    for (int t = t_lo; t < t_hi; ++t) {
        const uint8_t* row = k_cache + (size_t)t * 132;
        uint32_t packed = reinterpret_cast<const uint32_t*>(row)[lane];
        float sc = *reinterpret_cast<const float*>(row + 128);
        uint32_t lo_bf, hi_bf;
        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(lo_bf) : "h"((uint16_t)(packed & 0xffffu)));
        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(hi_bf) : "h"((uint16_t)(packed >> 16)));
        acc[0] = fmaf(__uint_as_float(lo_bf << 16), sc, acc[0]);
        acc[1] = fmaf(__uint_as_float(lo_bf & 0xffff0000u), sc, acc[1]);
        acc[2] = fmaf(__uint_as_float(hi_bf << 16), sc, acc[2]);
        acc[3] = fmaf(__uint_as_float(hi_bf & 0xffff0000u), sc, acc[3]);
    }
    float inv_cnt = 1.0f / float(cnt);
    float amax = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        acc[j] *= inv_cnt;
        amax = fmaxf(amax, fabsf(acc[j]));
    }
    amax = warp_max_all(amax);
    float sc_out = fmaxf(amax * 0.002232143f, 1e-12f);
    float inv_sc = 1.0f / sc_out;
    uint8_t* dst = k_coarse + (size_t)b * 132;
    uint16_t p0 = fp8_pair(acc[0] * inv_sc, acc[1] * inv_sc);
    uint16_t p1 = fp8_pair(acc[2] * inv_sc, acc[3] * inv_sc);
    reinterpret_cast<uint32_t*>(dst)[lane] = p0 | ((uint32_t)p1 << 16);
    if (lane == 0) *reinterpret_cast<float*>(dst + 128) = sc_out;
}

// ---------------------------------------------------------------------------
// Each cache row is 33 aligned words. A warp reads the 32 data words
// coalesced, converting E4M3 pairs exactly before reusing them across heads.
// ---------------------------------------------------------------------------
__device__ __forceinline__ float2 unpack_bf16(uint32_t pair) {
    return make_float2(__uint_as_float(pair << 16), __uint_as_float(pair & 0xffff0000u));
}

__device__ __forceinline__ uint32_t expand_fp8(uint16_t pair) {
    uint32_t bits;
    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(bits) : "h"(pair));
    return bits;
}

__device__ __forceinline__ float2 unpack_fp8(uint16_t pair) {
    return unpack_bf16(expand_fp8(pair));
}

// Sum across the given lane bit and use that bit to select the surviving row.
// This keeps the same 16,8,4,2,1 summation tree for each of four keys.
__device__ __forceinline__ float reduce_pair(float a, float b, int bit) {
    bool upper = threadIdx.x & bit;
    return (upper ? b : a) + __shfl_xor_sync(0xffffffffu, upper ? a : b, bit);
}

__device__ __forceinline__ float indexer_dot(
    const uint16_t* q_idx, const uint16_t* w_h, const float2 (&k0)[4], const float2 (&k1)[4]) {
    int lane = threadIdx.x & 31;
    float acc = 0.0f;
    #pragma unroll
    for (int h = 0; h < 4; ++h) {
        uint2 q = reinterpret_cast<const uint2*>(q_idx)[h * 32 + lane];
        float2 q0 = unpack_bf16(q.x);
        float2 q1 = unpack_bf16(q.y);
        float dot[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            dot[i] = q0.x * k0[i].x;
            dot[i] = fmaf(q0.y, k0[i].y, dot[i]);
            dot[i] = fmaf(q1.x, k1[i].x, dot[i]);
            dot[i] = fmaf(q1.y, k1[i].y, dot[i]);
        }
        float sum = reduce_pair(reduce_pair(dot[0], dot[2], 16),
                                reduce_pair(dot[1], dot[3], 16), 8);
        #pragma unroll
        for (int d = 4; d; d >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, d);
        acc = fmaf(bf16_to_f32_dev(w_h[h]), fmaxf(sum, 0.0f), acc);
    }
    return acc * 0.044194173824159216f;
}

extern "C" __global__ void dsa_indexer_scores_fp8_kernel(
    const uint16_t* __restrict__ q_idx,     // [4, 128] BF16
    const uint16_t* __restrict__ w_h,       // [4] BF16
    const uint8_t* __restrict__ k_cache,    // [n_keys, 132] bytes (128 FP8 + F32 scale)
    int n_keys, int q_pos, float* __restrict__ scores) {
    int lane = threadIdx.x & 31;
    int first = blockIdx.x * 32 + (threadIdx.x >> 5) * 4;
    if (first >= n_keys) return;
    // A batched launch shares the cache and advances the causal position.
    q_idx += blockIdx.y * 512;
    w_h += blockIdx.y * 4;
    scores += (size_t)blockIdx.y * n_keys;
    q_pos += blockIdx.y;
    int j = first + (lane >> 3);
    if (first >= q_pos) {
        if ((lane & 7) == 0 && j < n_keys)
            scores[j] = j == q_pos ? 3.402823466e+38f : -INFINITY;
        return;
    }
    int last = min(n_keys, q_pos) - 1;
    float2 k0[4], k1[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint8_t* row = k_cache + min(first + i, last) * 132;
        uint32_t packed = reinterpret_cast<const uint32_t*>(row)[lane];
        k0[i] = unpack_fp8(packed);
        k1[i] = unpack_fp8(packed >> 16);
    }
    float score = indexer_dot(q_idx, w_h, k0, k1);
    if ((lane & 7) == 0 && j < n_keys) {
        float scale = j < q_pos ? *reinterpret_cast<const float*>(k_cache + j * 132 + 128) : 0;
        scores[j] = j == q_pos ? 3.402823466e+38f : j > q_pos ? -INFINITY
                                : score * scale;
    }
}

__device__ __forceinline__ void mma16(float4& c, uint4 a, uint2 b) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c.x), "+f"(c.y), "+f"(c.z), "+f"(c.w)
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y));
}

// Short batches share the decode reduction tree (bitwise score contract).
extern "C" __global__ void dsa_indexer_scores_fp8_exact_kernel(
    const uint16_t* __restrict__ q_idx, const uint16_t* __restrict__ w_h,
    const uint8_t* __restrict__ k_cache, int n_keys, int pos0, int queries,
    int stride, float* __restrict__ scores) {
    int lane = threadIdx.x & 31;
    int first = blockIdx.x * 32 + (threadIdx.x >> 5) * 4;
    if (first >= stride) return;
    int j = first + (lane >> 3);
    int end = min(n_keys, pos0 + queries - 1);
    float2 k0[4], k1[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint32_t packed = 0;
        if (first + i < end) {
            const uint8_t* row = k_cache + (size_t)(first + i) * 132;
            packed = reinterpret_cast<const uint32_t*>(row)[lane];
        }
        k0[i] = unpack_fp8(packed);
        k1[i] = unpack_fp8(packed >> 16);
    }
    bool writer = (lane & 7) == 0 && j < stride;
    float scale = writer && j < end
        ? *reinterpret_cast<const float*>(k_cache + (size_t)j * 132 + 128) : 0.f;
    #pragma unroll 1
    for (int t = 0; t < queries; ++t) {
        int pos = pos0 + t;
        float score = 0.f;
        if (first < pos)
            score = indexer_dot(q_idx + t * 512, w_h + t * 4, k0, k1) * scale;
        if (writer)
            scores[(size_t)t * stride + j] = j < pos ? score : (j == pos ? FLT_MAX : -FLT_MAX);
    }
}

// Tree-structured exact FP8 indexer scorer for M <= 8 verification trees.
// Byte t of mask_packed gives the 8-bit ancestor bitmask for node t (including self).
extern "C" __global__ void dsa_indexer_scores_fp8_tree_kernel(
    const uint16_t* __restrict__ q_idx, const uint16_t* __restrict__ w_h,
    const uint8_t* __restrict__ k_cache, int n_keys, int pos0, int queries,
    int stride, uint64_t mask_packed, float* __restrict__ scores) {
    int lane = threadIdx.x & 31;
    int first = blockIdx.x * 32 + (threadIdx.x >> 5) * 4;
    if (first >= stride) return;
    int j = first + (lane >> 3);
    int end = min(n_keys, pos0 + queries - 1);
    float2 k0[4], k1[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint32_t packed = 0;
        if (first + i < end) {
            const uint8_t* row = k_cache + (size_t)(first + i) * 132;
            packed = reinterpret_cast<const uint32_t*>(row)[lane];
        }
        k0[i] = unpack_fp8(packed);
        k1[i] = unpack_fp8(packed >> 16);
    }
    bool writer = (lane & 7) == 0 && j < stride;
    float scale = writer && j < end
        ? *reinterpret_cast<const float*>(k_cache + (size_t)j * 132 + 128) : 0.f;
    #pragma unroll 1
    for (int t = 0; t < queries; ++t) {
        unsigned mask_t = (unsigned)((mask_packed >> (8 * t)) & 0xFFu);
        float score = 0.f;
        if (first < pos0 + queries)
            score = indexer_dot(q_idx + t * 512, w_h + t * 4, k0, k1) * scale;
        if (writer) {
            bool is_self = (j == pos0 + t);
            bool visible = (j < pos0)
                || (j < pos0 + queries && ((mask_t >> (j - pos0)) & 1u) && !is_self);
            scores[(size_t)t * stride + j] =
                visible ? score : (is_self ? FLT_MAX : -FLT_MAX);
        }
    }
}

// Compact winning tree path rows [nodes[0], ..., nodes[len-1]] in-place into
// contiguous slots [pos0, ..., pos0+len-1]. Since parent[i] < i, nodes[s] >= s
// always holds, so sequential s = 0..len never clobbers an unread source row.
extern "C" __global__ void dsa_kv_compact_tree_kernel(
    uint8_t* __restrict__ k_q, uint16_t* __restrict__ k_s,
    uint8_t* __restrict__ v_q, uint16_t* __restrict__ v_s,
    uint8_t* __restrict__ idx, int pos0, int len, uint32_t nodes_packed) {
    int tid = threadIdx.x;
    for (int s = 0; s < len; ++s) {
        int src_node = (int)((nodes_packed >> (4 * s)) & 0xFu);
        if (src_node != s) {
            size_t src = (size_t)(pos0 + src_node);
            size_t dst = (size_t)(pos0 + s);
            if (tid < 128) {
                k_q[dst * 128 + tid] = k_q[src * 128 + tid];
                v_q[dst * 128 + tid] = v_q[src * 128 + tid];
            }
            if (tid < 16) {
                k_s[dst * 16 + tid] = k_s[src * 16 + tid];
                v_s[dst * 16 + tid] = v_s[src * 16 + tid];
            }
            if (tid < 33) {
                reinterpret_cast<uint32_t*>(idx + dst * 132)[tid] =
                    reinterpret_cast<const uint32_t*>(idx + src * 132)[tid];
            }
        }
        __syncthreads();
    }
}

// Per-head query scales fold in the signed indexer weights. Keep the causal
// mask and the current-token sentinel identical to the BF16 scorer.
extern "C" __global__ void dsa_pack_queries_fp8_kernel(
    const uint16_t* q, const uint16_t* w, uint32_t* qp, float* wp) {
    int lane = threadIdx.x, h = blockIdx.x, i = h*32+lane;
    uint2 x = reinterpret_cast<const uint2*>(q)[i];
    float2 a = unpack_bf16(x.x), b = unpack_bf16(x.y);
    float m = fmaxf(fmaxf(fabsf(a.x),fabsf(a.y)),fmaxf(fabsf(b.x),fabsf(b.y)));
    float sc = fmaxf(warp_max_all(m)/448.f,1e-12f);
    float inv = 1.f/sc;
    qp[i] = fp8_pair(a.x*inv,a.y*inv) | ((unsigned)fp8_pair(b.x*inv,b.y*inv)<<16);
    if (!lane) wp[h] = sc*bf16_to_f32_dev(w[h]);
}
// GeForce SM120 2x full-rate unit-scale QMMA.SF (254-286 TF vs 102-144 TF plain QMMA,
// 100% bit-identical: UE8M0 = 127 = 2^0 exactly, FlashInfer #5963).
__device__ __forceinline__ void index_qmma32(float4& c, uint4 a, uint2 b) {
    const uint32_t one = 0x7f7f7f7fu;
    const uint16_t z = 0;
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col"
        ".f32.e4m3.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, "
        "{%10}, {%11,%12}, {%13}, {%14,%15};"
        : "+f"(c.x), "+f"(c.y), "+f"(c.z), "+f"(c.w)
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y),
          "r"(one), "h"(z), "h"(z), "r"(one), "h"(z), "h"(z));
}
extern "C" __global__ void dsa_indexer_qmma_kernel(
    const uint32_t* __restrict__ q_idx, const float* __restrict__ w_h,
    const uint8_t* __restrict__ k_cache, int n_keys, int pos0, int queries,
    int stride, float* __restrict__ scores) {
    __shared__ uint32_t keys[32][36];
    __shared__ float scales[32];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int base = blockIdx.x * 32, end = min(n_keys, pos0 + queries - 1);
    if (warp == 0) {
        scales[lane] = base + lane < end ?
            *reinterpret_cast<const float*>(k_cache + (size_t)(base + lane)*132 + 128) : 0.f;
    }
    for (int i = warp; i < 32; i += blockDim.x / 32) {
        uint32_t x = base + i < end ?
            reinterpret_cast<const uint32_t*>(k_cache + (size_t)(base + i) * 132)[lane] : 0;
        keys[i][lane] = x;
    }
    __syncthreads();
    int r = lane / 4, p = lane % 4;
    uint2 b[4][4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            auto src = keys[8*j+r] + 8*k+p;
            b[k][j] = make_uint2(src[0], src[4]);
        }
    }
    for (int t = warp * 16; t < queries; t += blockDim.x / 2) {
        float4 result[4] = {};
        int lo = min(t + r, queries - 1), hi = min(t + r + 8, queries - 1);
        #pragma unroll 1
        for (int h = 0; h < 4; ++h) {
            float4 dot[4] = {};
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                auto q = reinterpret_cast<const uint32_t*>(q_idx) + h*32 + k*8 + p;
                auto a = make_uint4(q[lo*128], q[hi*128], q[lo*128+4], q[hi*128+4]);
                #pragma unroll
                for (int j = 0; j < 4; ++j) index_qmma32(dot[j], a, b[k][j]);
            }
            float u = w_h[lo*4+h], v = w_h[hi*4+h];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                result[j].x += u * fmaxf(dot[j].x, 0.f);
                result[j].y += u * fmaxf(dot[j].y, 0.f);
                result[j].z += v * fmaxf(dot[j].z, 0.f);
                result[j].w += v * fmaxf(dot[j].w, 0.f);
            }
        }
        // The interior is fully causal and aligned. Keep masked tails
        // for arbitrary query counts and odd strides.
        if (base + 32 <= pos0 + t && t + 16 <= queries && !(stride & 1)) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int col = j*8 + p*2;
                float sx = scales[col], sy = scales[col+1];
                float* dst = scores + (size_t)(t + r)*stride + base + col;
                constexpr float scale = 0.044194173824159216f;
                *reinterpret_cast<float2*>(dst) =
                    make_float2(result[j].x * scale * sx, result[j].y * scale * sy);
                *reinterpret_cast<float2*>(dst + 8*stride) =
                    make_float2(result[j].z * scale * sx, result[j].w * scale * sy);
            }
            continue;
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float vals[] = {result[j].x, result[j].y, result[j].z, result[j].w};
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int col = base + j*8 + p*2 + i%2, row = t + r + (i/2)*8;
                if (row >= queries || col >= stride) continue;
                float s = scales[col - base];
                scores[(size_t)row * stride + col] = col < pos0 + row ?
                    vals[i] * 0.044194173824159216f * s : col == pos0 + row ? FLT_MAX : -FLT_MAX;
            }
        }
    }
}

// Eight warps share 32 keys. Each warp owns 16 queries and reuses the
// decoded key fragments across all four heads and successive query tiles.
extern "C" __global__ void dsa_indexer_scores_fp8_batched_kernel(
    const uint16_t* __restrict__ q_idx, const uint16_t* __restrict__ w_h,
    const uint8_t* __restrict__ k_cache, int n_keys, int pos0, int queries,
    int stride, float* __restrict__ scores) {
    __shared__ __align__(16) uint32_t keys[32][68];
    __shared__ float scales[32];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int base = blockIdx.x * 32, end = min(n_keys, pos0 + queries - 1);
    if (warp == 0) {
        scales[lane] = base + lane < end ?
            *reinterpret_cast<const float*>(k_cache + (size_t)(base + lane)*132 + 128) : 0.f;
    }
    for (int i = warp; i < 32; i += blockDim.x / 32) {
        uint32_t x = base + i < end ?
            reinterpret_cast<const uint32_t*>(k_cache + (size_t)(base + i) * 132)[lane] : 0;
        reinterpret_cast<uint2*>(keys[i])[lane] = make_uint2(expand_fp8(x), expand_fp8(x >> 16));
    }
    __syncthreads();
    int r = lane / 4, p = lane % 4;
    uint2 b[8][4];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            // Each eight-lane group supplies the row addresses for one
            // 8x8 half of the HMMA B operand. The 68-word pitch rotates
            // successive rows across all eight 16-byte bank groups.
            unsigned addr = __cvta_generic_to_shared(&keys[8*j + lane%8][8*k + (lane/8%2)*4]);
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                : "=r"(b[k][j].x), "=r"(b[k][j].y) : "r"(addr) : "memory");
        }
    }
    for (int t = warp * 16; t < queries; t += blockDim.x / 2) {
        float4 result[4] = {};
        int lo = min(t + r, queries - 1), hi = min(t + r + 8, queries - 1);
        #pragma unroll 1
        for (int h = 0; h < 4; ++h) {
            float4 dot[4] = {};
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                auto q = reinterpret_cast<const uint32_t*>(q_idx) + h*64 + k*8 + p;
                auto a = make_uint4(q[lo*256], q[hi*256], q[lo*256+4], q[hi*256+4]);
                #pragma unroll
                for (int j = 0; j < 4; ++j) mma16(dot[j], a, b[k][j]);
            }
            float u = bf16_to_f32_dev(w_h[lo*4+h]), v = bf16_to_f32_dev(w_h[hi*4+h]);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                result[j].x += u * fmaxf(dot[j].x, 0.f);
                result[j].y += u * fmaxf(dot[j].y, 0.f);
                result[j].z += v * fmaxf(dot[j].z, 0.f);
                result[j].w += v * fmaxf(dot[j].w, 0.f);
            }
        }
        // The interior is fully causal and aligned. Keep masked tails
        // for arbitrary query counts and odd strides.
        if (base + 32 <= pos0 + t && t + 16 <= queries && !(stride & 1) && !((uintptr_t)scores & 7)) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int col = j*8 + p*2;
                float sx = scales[col], sy = scales[col+1];
                float* dst = scores + (size_t)(t + r)*stride + base + col;
                constexpr float scale = 0.044194173824159216f;
                *reinterpret_cast<float2*>(dst) =
                    make_float2(result[j].x * scale * sx, result[j].y * scale * sy);
                *reinterpret_cast<float2*>(dst + 8*stride) =
                    make_float2(result[j].z * scale * sx, result[j].w * scale * sy);
            }
            continue;
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float vals[] = {result[j].x, result[j].y, result[j].z, result[j].w};
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int col = base + j*8 + p*2 + i%2, row = t + r + (i/2)*8;
                if (row >= queries || col >= stride) continue;
                float s = scales[col - base];
                scores[(size_t)row * stride + col] = col < pos0 + row ?
                    vals[i] * 0.044194173824159216f * s : col == pos0 + row ? FLT_MAX : -FLT_MAX;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// DSA indexer top-k. Rank is one-based within the selected prefix. Each
// radix pass retains exactly the bin containing that rank, including ties.
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint32_t float_to_ordered_u32(float f) {
    uint32_t b = __float_as_uint(f);
    return b ^ ((uint32_t)((int32_t)b >> 31) | 0x80000000u);
}

template<int Width>
__device__ __forceinline__ int inclusive_scan(int x) {
    #pragma unroll
    for (int d = 1; d < Width; d *= 2) {
        int y = __shfl_up_sync(0xffffffffu, x, d);
        if ((threadIdx.x & 31) >= d) x += y;
    }
    return x;
}

// Sixteen CTAs share the first radix pass, using the eventual index buffer
// for 16 x 256 u16 counts. Keep the middle exponent range of each sign;
// if the boundary lands in a clamped bin, rerun the unrestricted radix.
extern "C" __global__ void dsa_topk_hist_kernel(
    const float* scores, int n_keys, int topk, int32_t* out_indices) {
    __shared__ unsigned hist[256];
    int tid = threadIdx.x;
    hist[tid] = 0;
    __syncthreads();
    scores += (size_t)blockIdx.y * n_keys;
    for (int i = blockIdx.x * 256 + tid; i < n_keys; i += 16 * 256) {
        int digit = float_to_ordered_u32(scores[i]) >> 21;
        int sign = digit >> 10;
        int bin = max(0, min(127, (digit & 1023) - 448));
        sm120_sadd_u32(&hist[sign * 128 + bin], 1u);
    }
    __syncthreads();
    auto dst = reinterpret_cast<uint16_t*>(out_indices + blockIdx.y * topk);
    // At 2^20 keys a CTA can see 65536 identical digits. Saturating
    // preserves the cutoff (rank <= 2048) and still forces a full rescan
    // of such a boundary bin (population > candidate capacity).
    dst[blockIdx.x * 256 + tid] = min(hist[tid], 65535u);
}

template<int Threads, bool Split = false, int Items = 16>
__device__ __forceinline__ void select_topk(
    const float* __restrict__ scores,
    int n_keys, int topk, int32_t* __restrict__ out_indices) {
    if (n_keys <= topk || topk <= 0) return;
    constexpr int Warps = Threads / 32, Bins = 2048 / Threads;
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    __shared__ int hist[2048];
    __shared__ int totals[Warps], ties[Warps];
    __shared__ uint32_t chosen;
    __shared__ int residual, population;
    constexpr int Capacity = Threads >= 512 ? 3968 : 1;
    __shared__ int2 candidates[Capacity];
    bool compact = false;
    uint32_t prefix = 0, mask = 0;
    int rank = topk;
    bool use_hist = Split;
    // Bits 31:21, 20:10, 10:0. The overlap in the last digit is
    // constant in the surviving prefix, so the last pass refines 10 bits.
    for (int shift = 21; ; shift = max(0, shift - 11)) {
        #pragma unroll
        for (int i = 0; i < Bins; ++i) hist[tid + i * Threads] = 0;
        __syncthreads();
        int base = 0;
        if (use_hist) {
            if (tid < 256) {
                auto counts = reinterpret_cast<const uint16_t*>(out_indices);
                int n = 0;
                #pragma unroll
                for (int i = 0; i < 16; ++i) n += counts[256*i+tid];
                hist[(tid / 128)*1024 + 448 + tid%128] = n;
            }
            base = n_keys;
        }
        // A batched score row can start between float4 boundaries.
        int vector_end = !compact && ((uintptr_t)scores & 15) == 0 ? n_keys : 0;
        for (; base + Threads * Items <= vector_end; base += Threads * Items) {
            float4 v[Items / 4];
            #pragma unroll
            for (int i = 0; i < Items / 4; ++i)
                v[i] = reinterpret_cast<const float4*>(scores + base)[tid + i * Threads];
            #pragma unroll
            for (int i = 0; i < Items / 4; ++i) {
                float data[4] = {v[i].x, v[i].y, v[i].z, v[i].w};
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    uint32_t key = float_to_ordered_u32(data[j]);
                    if ((key & mask) == prefix)
                        sm120_sadd_i32(&hist[(key >> shift) & 2047], 1);
                }
            }
        }
        for (int j = base + tid; j < n_keys; j += Threads) {
            uint32_t key = compact ? (uint32_t)candidates[j].y : float_to_ordered_u32(scores[j]);
            if ((key & mask) == prefix)
                sm120_sadd_i32(&hist[(key >> shift) & 2047], 1);
        }
        __syncthreads();
        int count = 0;
        int digits[Bins];
        #pragma unroll
        for (int i = 0; i < Bins; ++i) {
            digits[i] = hist[2047 - (tid * Bins + i)];
            count += digits[i];
        }
        int end = inclusive_scan<32>(count);
        if (lane == 31) totals[warp] = end;
        __syncthreads();
        int starts = inclusive_scan<Warps>(totals[lane & (Warps - 1)]);
        int before = __shfl_sync(0xffffffffu, starts, (warp - 1) & 31);
        if (warp) end += before;
        if (end >= rank && end - count < rank) {
            int r = rank - (end - count);
            #pragma unroll
            for (int i = 0; i < Bins; ++i) {
                if (r > 0 && r <= digits[i]) {
                    chosen = prefix | ((2047u - (tid * Bins + i)) << shift);
                    residual = r;
                    population = digits[i];
                }
                r -= digits[i];
            }
        }
        __syncthreads();
        if (use_hist) {
            use_hist = false;
            int digit = (chosen >> 21) & 1023;
            if (digit == 448 || digit == 575) {
                shift = 32; // repeat bit 21 with all bins
                continue;
            }
        }
        prefix = chosen;
        rank = residual;
        if (shift == 0) break;
        mask |= 2047u << shift;
        // Retain all strict winners as well as the boundary bin. Stable
        // compaction keeps ties in index order. Broad bins (e.g. all equal)
        // continue through the full radix path without a capacity assumption.
        int keep = topk - rank + population;
        if (Threads >= 512 && shift == 21 && n_keys >= 8192 && keep <= Capacity) {
            constexpr int Chunk = 16;
            int offset = 0;
            for (int start = 0; start < n_keys; start += Threads * Chunk) {
                int first = start + warp * Chunk * 32 + lane;
                uint32_t votes[Chunk], keys[Chunk];
                int size = 0;
                #pragma unroll
                for (int i = 0; i < Chunk; ++i) {
                    int j = first + i*32;
                    keys[i] = j < n_keys ? float_to_ordered_u32(scores[j]) : 0;
                    bool take = j < n_keys && keys[i] >= prefix;
                    votes[i] = __ballot_sync(0xffffffffu, take);
                    size += __popc(votes[i]);
                }
                if (!lane) totals[warp] = size;
                __syncthreads();
                int scan = inclusive_scan<Warps>(totals[lane & (Warps-1)]);
                __syncthreads();
                int dst = offset + __shfl_sync(0xffffffffu, scan, warp) - size;
                offset += __shfl_sync(0xffffffffu, scan, Warps-1);
                uint32_t bit = 1u << lane;
                #pragma unroll
                for (int i = 0; i < Chunk; ++i) {
                    if (votes[i] & bit) {
                        int j = first + i*32;
                        candidates[dst + __popc(votes[i] & (bit-1))] =
                            make_int2(j, keys[i]);
                    }
                    dst += __popc(votes[i]);
                }
            }
            n_keys = keep;
            compact = true;
        }
    }

    // rank is now the exact number of ties needed. Compact two separate
    // sequences in input order, taking the smallest indices at the cutoff.
    int next = 0, next_tie = topk - rank;
    constexpr int Batch = 4;
    for (int base = 0; base < n_keys; base += Threads * Batch) {
        int start = base + warp * Batch * 32 + lane;
        uint32_t gt[Batch], eq[Batch];
        int ng = 0, ne = 0;
        #pragma unroll
        for (int i = 0; i < Batch; ++i) {
            int j = start + i * 32;
            int idx = min(j, n_keys - 1);
            uint32_t key = compact ? (uint32_t)candidates[idx].y : float_to_ordered_u32(scores[idx]);
            gt[i] = __ballot_sync(0xffffffffu, j < n_keys && key > prefix);
            eq[i] = __ballot_sync(0xffffffffu, j < n_keys && key == prefix);
            ng += __popc(gt[i]);
            ne += __popc(eq[i]);
        }
        if (lane == 0) {
            totals[warp] = ng;
            ties[warp] = ne;
        }
        __syncthreads();
        int g = inclusive_scan<Warps>(totals[lane & (Warps - 1)]);
        int e = inclusive_scan<Warps>(ties[lane & (Warps - 1)]);
        __syncthreads();
        int dst = next + __shfl_sync(0xffffffffu, g, warp) - ng;
        int tie = next_tie + __shfl_sync(0xffffffffu, e, warp) - ne;
        next += __shfl_sync(0xffffffffu, g, Warps - 1);
        next_tie += __shfl_sync(0xffffffffu, e, Warps - 1);
        uint32_t bit = 1u << lane;
        #pragma unroll
        for (int i = 0; i < Batch; ++i) {
            int j = start + i * 32;
            if (gt[i] & bit) out_indices[dst + __popc(gt[i] & (bit - 1))] =
                compact ? candidates[j].x : j;
            int t = tie + __popc(eq[i] & (bit - 1));
            if ((eq[i] & bit) && t < topk) out_indices[t] = compact ? candidates[j].x : j;
            dst += __popc(gt[i]);
            tie += __popc(eq[i]);
        }
    }
}

extern "C" __global__ __launch_bounds__(1024) void dsa_topk_finish_kernel(
    const float* scores, int n_keys, int topk, int32_t* out_indices) {
    select_topk<1024, true>(scores + (size_t)blockIdx.y*n_keys, n_keys, topk,
                            out_indices + (size_t)blockIdx.y*topk);
}

extern "C" __global__ __launch_bounds__(1024) void dsa_indexer_topk2048_kernel(
    const float* __restrict__ scores, int n_keys, int topk, int32_t* __restrict__ out_indices) {
    scores += (size_t)blockIdx.y * n_keys;
    out_indices += (size_t)blockIdx.y * topk;
    if (blockDim.x == 1024)
        select_topk<1024>(scores, n_keys, topk, out_indices);
    else  // The engine launches one 256-thread block.
        select_topk<256>(scores, n_keys, topk, out_indices);
}

// Each CTA selects its own causal prefix, not the padded score stride.
// Dense rows deliberately leave the corresponding output slice untouched.
extern "C" __global__ __launch_bounds__(1024) void dsa_indexer_topk2048_batched_kernel(
    const float* __restrict__ scores_base, int stride, int pos0, int queries,
    int topk, int32_t* __restrict__ out_indices_base) {
    int t = blockIdx.x;
    if (t >= queries || pos0 + t < topk) return;
    select_topk<1024>(scores_base + (size_t)t * stride, pos0 + t + 1, topk,
                      out_indices_base + (size_t)t * topk);
}

// Medium prefixes: two rows can reside on an SM. One float4 per lane
// avoids a long scalar tail; the same stable radix selection resolves ties.
extern "C" __global__ __launch_bounds__(512, 2) void dsa_indexer_topk2048_medium_kernel(
    const float* __restrict__ scores_base, int stride, int pos0, int queries,
    int topk, int32_t* __restrict__ out_indices_base) {
    int t = blockIdx.x;
    if (t >= queries || pos0 + t < topk) return;
    select_topk<512, false, 4>(scores_base + (size_t)t * stride, pos0 + t + 1, topk,
                                out_indices_base + (size_t)t * topk);
}

// ---------------------------------------------------------------------------
// Exact Fused Streaming-Threshold FP8 QMMA Indexer (Round A30)
// Eliminates [batch, ctx] FP32 score writes and O(N) selector re-reads while
// uncapping batch to 256 rows across 6 splits (zero extra VRAM, STACK:0,
// bitwise-identical to dsa_indexer_qmma_kernel + select_topk).
// ---------------------------------------------------------------------------
namespace {
constexpr int STREAM_TOPK = 2048;
constexpr int FAST_KEEP_MAX = 2560;

__device__ __forceinline__ int stream_prune_fast_256(
    int2* __restrict__ buf, int n, int max_keep, uint32_t* __restrict__ smem_u32,
    uint32_t& out_thresh) {
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int* hist = reinterpret_cast<int*>(smem_u32);
    __shared__ int totals[8];
    __shared__ uint32_t s_chosen;
    __shared__ int s_residual, s_pop, s_ge;

    #pragma unroll
    for (int i = 0; i < 8; ++i) hist[tid + i * 256] = 0;
    __syncthreads();
    for (int j = tid; j < n; j += 256) {
        uint32_t key = (uint32_t)buf[j].y;
        sm120_sadd_i32(&hist[(key >> 21) & 2047], 1);
    }
    __syncthreads();
    int count = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) count += hist[2047 - (tid * 8 + i)];
    int end = inclusive_scan<32>(count);
    if (lane == 31) totals[warp] = end;
    __syncthreads();
    int starts = inclusive_scan<8>(totals[lane & 7]);
    int before = __shfl_sync(0xffffffffu, starts, (warp - 1) & 31);
    if (warp) end += before;
    if (end >= STREAM_TOPK && end - count < STREAM_TOPK) {
        int r = STREAM_TOPK - (end - count);
        int running = end - count;
        for (int i = 0; i < 8; ++i) {
            int d = hist[2047 - (tid * 8 + i)];
            running += d;
            if (r > 0 && r <= d) {
                s_chosen = (2047u - (tid * 8 + i)) << 21;
                s_residual = r;
                s_pop = d;
                s_ge = running;
            }
            r -= d;
        }
    }
    __syncthreads();

    uint32_t prefix = s_chosen;
    int ge_cnt = s_ge;

    if (ge_cnt <= max_keep && s_pop <= 256) {
        int2* kept = reinterpret_cast<int2*>(smem_u32);
        __shared__ int out_cnt;
        if (tid == 0) out_cnt = 0;
        __syncthreads();
        for (int base = 0; base < n; base += 256) {
            int j = base + tid;
            int2 v = j < n ? buf[j] : make_int2(0, 0);
            bool take = (j < n) && ((uint32_t)v.y >= prefix);
            unsigned ballot = __ballot_sync(0xffffffffu, take);
            if (ballot) {
                int dst_base = 0;
                if (lane == 0) dst_base = atomicAdd(&out_cnt, __popc(ballot));
                dst_base = __shfl_sync(0xffffffffu, dst_base, 0);
                if (take) kept[dst_base + __popc(ballot & ((1u << lane) - 1u))] = v;
            }
        }
        __syncthreads();
        for (int j = tid; j < ge_cnt; j += 256) buf[j] = kept[j];
        __syncthreads();
        out_thresh = prefix;
        return ge_cnt;
    }

    uint32_t mask = 2047u << 21;
    int rank = s_residual;
    for (int shift = 10; ; shift = 0) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) hist[tid + i * 256] = 0;
        __syncthreads();
        for (int j = tid; j < n; j += 256) {
            uint32_t key = (uint32_t)buf[j].y;
            if ((key & mask) == prefix)
                sm120_sadd_i32(&hist[(key >> shift) & 2047], 1);
        }
        __syncthreads();
        int c2 = 0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) c2 += hist[2047 - (tid * 8 + i)];
        int e2 = inclusive_scan<32>(c2);
        if (lane == 31) totals[warp] = e2;
        __syncthreads();
        int st2 = inclusive_scan<8>(totals[lane & 7]);
        int bef2 = __shfl_sync(0xffffffffu, st2, (warp - 1) & 31);
        if (warp) e2 += bef2;
        if (e2 >= rank && e2 - c2 < rank) {
            int r = rank - (e2 - c2);
            for (int i = 0; i < 8; ++i) {
                int d = hist[2047 - (tid * 8 + i)];
                if (r > 0 && r <= d) {
                    s_chosen = prefix | ((2047u - (tid * 8 + i)) << shift);
                    s_residual = r;
                    s_pop = d;
                }
                r -= d;
            }
        }
        __syncthreads();
        prefix = s_chosen;
        rank = s_residual;
        if (shift == 0) break;
        mask |= 2047u << shift;
    }
    uint32_t cut_ord = prefix;
    int eq_need = rank, eq_pop = s_pop;

    uint32_t cut_idx = 0x7fffffffu;
    if (eq_pop > eq_need) {
        uint32_t iprefix = 0, imask = 0;
        int irank = eq_need;
        for (int shift = 11; ; shift = 0) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) hist[tid + i * 256] = 0;
            __syncthreads();
            for (int j = tid; j < n; j += 256) {
                int2 v = buf[j];
                uint32_t ix = (uint32_t)v.x;
                if ((uint32_t)v.y == cut_ord && (ix & imask) == iprefix)
                    sm120_sadd_i32(&hist[(ix >> shift) & 2047], 1);
            }
            __syncthreads();
            int c2 = 0;
            #pragma unroll
            for (int i = 0; i < 8; ++i) c2 += hist[tid * 8 + i];
            int e2 = inclusive_scan<32>(c2);
            if (lane == 31) totals[warp] = e2;
            __syncthreads();
            int st2 = inclusive_scan<8>(totals[lane & 7]);
            int bef2 = __shfl_sync(0xffffffffu, st2, (warp - 1) & 31);
            if (warp) e2 += bef2;
            if (e2 >= irank && e2 - c2 < irank) {
                int r = irank - (e2 - c2);
                for (int i = 0; i < 8; ++i) {
                    int d = hist[tid * 8 + i];
                    if (r > 0 && r <= d) {
                        s_chosen = iprefix | ((uint32_t)(tid * 8 + i) << shift);
                        s_residual = r;
                    }
                    r -= d;
                }
            }
            __syncthreads();
            iprefix = s_chosen;
            irank = s_residual;
            if (shift == 0) break;
            imask |= 2047u << shift;
        }
        cut_idx = iprefix;
    }

    int2* kept = reinterpret_cast<int2*>(smem_u32);
    __shared__ int out_cnt;
    if (tid == 0) out_cnt = 0;
    __syncthreads();
    for (int base = 0; base < n; base += 256) {
        int j = base + tid;
        int2 v = j < n ? buf[j] : make_int2(0, 0);
        uint32_t o = (uint32_t)v.y;
        bool take = (j < n) && ((o > cut_ord) || (o == cut_ord && (uint32_t)v.x <= cut_idx));
        unsigned ballot = __ballot_sync(0xffffffffu, take);
        if (ballot) {
            int dst_base = 0;
            if (lane == 0) dst_base = atomicAdd(&out_cnt, __popc(ballot));
            dst_base = __shfl_sync(0xffffffffu, dst_base, 0);
            if (take) kept[dst_base + __popc(ballot & ((1u << lane) - 1u))] = v;
        }
    }
    __syncthreads();
    for (int j = tid; j < STREAM_TOPK; j += 256) buf[j] = kept[j];
    __syncthreads();
    out_thresh = cut_ord < 0xffffffffu ? cut_ord + 1u : 0xffffffffu;
    return STREAM_TOPK;
}
} // namespace

// 8 warps (256 threads) own 16 queries x 8 K-tiles (256 keys/step), 2 CTAs/SM.
extern "C" __global__ __launch_bounds__(256, 2) void dsa_indexer_qmma_stream_topk_kernel(
    const uint32_t* __restrict__ q_idx, const float* __restrict__ w_h,
    const uint8_t* __restrict__ k_cache, int n_keys, int pos0, int queries,
    int n_splits, int cap, int2* __restrict__ split_buf, int* __restrict__ split_cnt) {
    constexpr int QPerCta = 16;
    constexpr int KTiles = 8;
    constexpr int KStep = KTiles * 32; // 256 keys/step
    const int prune_at = cap - 512;
    const int max_keep = min(FAST_KEEP_MAX, prune_at - 1);

    __shared__ union {
        uint32_t keys[KTiles][32][36];
        uint32_t scratch[FAST_KEEP_MAX * 2];
    } u;
    __shared__ float scales[KTiles][32];
    __shared__ uint32_t thresh[QPerCta];
    __shared__ int cnt[QPerCta];

    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int q_base = blockIdx.x * QPerCta;
    if (q_base >= queries) return;
    int q_rows = min(QPerCta, queries - q_base);
    int split = blockIdx.y;

    int max_end = min(n_keys, pos0 + q_base + q_rows);
    int slice_keys = ((max_end + n_splits - 1) / n_splits + 511) & ~511;
    int k_lo = split * slice_keys;
    int k_hi = min(max_end, k_lo + slice_keys);

    if (tid < QPerCta) {
        thresh[tid] = 0u;
        cnt[tid] = 0;
    }
    __syncthreads();

    int r = lane >> 2, p = lane & 3;
    int lr = r, hr = r + 8;
    int lo_row = q_base + lr, hi_row = q_base + hr;
    int lo_lim = pos0 + lo_row, hi_lim = pos0 + hi_row;
    bool lo_valid = lr < q_rows, hi_valid = hr < q_rows;
    int lo_clamped = min(lo_row, queries - 1), hi_clamped = min(hi_row, queries - 1);

    int2* buf_lo = lo_valid ? split_buf + ((size_t)lo_row * n_splits + split) * cap : nullptr;
    int2* buf_hi = hi_valid ? split_buf + ((size_t)hi_row * n_splits + split) * cap : nullptr;

    constexpr float inv_sqrt_512 = 0.044194173824159216f;

    for (int blk = k_lo; blk < k_hi; blk += 512) {
        #pragma unroll 1
        for (int step = 0; step < 2; ++step) {
            int step_base = blk + step * KStep;
            if (step_base >= k_hi) break;
            int k_base = step_base + warp * 32;
            int k_rem = max(0, min(32, k_hi - k_base));

            scales[warp][lane] = lane < k_rem ?
                *reinterpret_cast<const float*>(k_cache + (size_t)(k_base + lane) * 132 + 128) : 0.f;
            #pragma unroll 4
            for (int i = 0; i < 32; ++i) {
                u.keys[warp][i][lane] = i < k_rem ?
                    reinterpret_cast<const uint32_t*>(k_cache + (size_t)(k_base + i) * 132)[lane] : 0u;
            }
            __syncthreads();

            if (k_rem > 0) {
                uint2 b[4][4];
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const uint32_t* src = &u.keys[warp][8 * j + r][8 * k + p];
                        b[k][j] = make_uint2(src[0], src[4]);
                    }
                }

                float4 result[4] = {};
                #pragma unroll 1
                for (int h = 0; h < 4; ++h) {
                    float4 dot[4] = {};
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const uint32_t* ql = q_idx + (size_t)lo_clamped * 128 + h * 32 + k * 8 + p;
                        const uint32_t* qh = q_idx + (size_t)hi_clamped * 128 + h * 32 + k * 8 + p;
                        uint4 a = make_uint4(ql[0], qh[0], ql[4], qh[4]);
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) index_qmma32(dot[j], a, b[k][j]);
                    }
                    float uw = w_h[(size_t)lo_clamped * 4 + h];
                    float vw = w_h[(size_t)hi_clamped * 4 + h];
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        result[j].x += uw * fmaxf(dot[j].x, 0.f);
                        result[j].y += uw * fmaxf(dot[j].y, 0.f);
                        result[j].z += vw * fmaxf(dot[j].z, 0.f);
                        result[j].w += vw * fmaxf(dot[j].w, 0.f);
                    }
                }

                uint32_t t_lo = thresh[lr], t_hi = thresh[hr];
                unsigned hit_mask = 0u;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    int c0 = k_base + j * 8 + p * 2;
                    int c1 = c0 + 1;
                    float s0 = scales[warp][j * 8 + p * 2];
                    float s1 = scales[warp][j * 8 + p * 2 + 1];
                    result[j].x = c0 < lo_lim ? (result[j].x * inv_sqrt_512) * s0 : (c0 == lo_lim ? FLT_MAX : -FLT_MAX);
                    result[j].y = c1 < lo_lim ? (result[j].y * inv_sqrt_512) * s1 : (c1 == lo_lim ? FLT_MAX : -FLT_MAX);
                    result[j].z = c0 < hi_lim ? (result[j].z * inv_sqrt_512) * s0 : (c0 == hi_lim ? FLT_MAX : -FLT_MAX);
                    result[j].w = c1 < hi_lim ? (result[j].w * inv_sqrt_512) * s1 : (c1 == hi_lim ? FLT_MAX : -FLT_MAX);
                    if (lo_valid && c0 < k_hi && c0 <= lo_lim && float_to_ordered_u32(result[j].x) >= t_lo) hit_mask |= 1u << (2 * j);
                    if (lo_valid && c1 < k_hi && c1 <= lo_lim && float_to_ordered_u32(result[j].y) >= t_lo) hit_mask |= 1u << (2 * j + 1);
                    if (hi_valid && c0 < k_hi && c0 <= hi_lim && float_to_ordered_u32(result[j].z) >= t_hi) hit_mask |= 1u << (8 + 2 * j);
                    if (hi_valid && c1 < k_hi && c1 <= hi_lim && float_to_ordered_u32(result[j].w) >= t_hi) hit_mask |= 1u << (8 + 2 * j + 1);
                }
                if (__any_sync(0xffffffffu, hit_mask != 0u)) {
                    unsigned lo_hits = hit_mask & 255u;
                    if (lo_hits) {
                        int dst = atomicAdd(&cnt[lr], __popc(lo_hits));
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            int c0 = k_base + j * 8 + p * 2;
                            if (lo_hits & (1u << (2 * j)))     buf_lo[dst++] = make_int2(c0,     (int)float_to_ordered_u32(result[j].x));
                            if (lo_hits & (1u << (2 * j + 1))) buf_lo[dst++] = make_int2(c0 + 1, (int)float_to_ordered_u32(result[j].y));
                        }
                    }
                    unsigned hi_hits = hit_mask >> 8;
                    if (hi_hits) {
                        int dst = atomicAdd(&cnt[hr], __popc(hi_hits));
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            int c0 = k_base + j * 8 + p * 2;
                            if (hi_hits & (1u << (2 * j)))     buf_hi[dst++] = make_int2(c0,     (int)float_to_ordered_u32(result[j].z));
                            if (hi_hits & (1u << (2 * j + 1))) buf_hi[dst++] = make_int2(c0 + 1, (int)float_to_ordered_u32(result[j].w));
                        }
                    }
                }
            }
            __syncthreads();
        }
        bool need = (tid < q_rows) && ((thresh[tid] == 0u && cnt[tid] >= 2560) || cnt[tid] >= prune_at);
        if (__syncthreads_or(need)) {
            for (int qr = 0; qr < q_rows; ++qr) {
                int c = cnt[qr];
                if ((thresh[qr] == 0u && c >= 2560) || c >= prune_at) {
                    int2* bptr = split_buf + ((size_t)(q_base + qr) * n_splits + split) * cap;
                    uint32_t new_t = 0u;
                    int new_c = stream_prune_fast_256(bptr, c, max_keep, u.scratch, new_t);
                    if (tid == 0) {
                        cnt[qr] = new_c;
                        thresh[qr] = new_t;
                    }
                    __syncthreads();
                }
            }
        }
    }

    if (tid < q_rows) {
        split_cnt[(size_t)(q_base + tid) * n_splits + split] = cnt[tid];
    }
}

// Stage 1 (Coarse): 4 warps (64 queries/CTA) share one 32-block FP8 tile in SMEM
// (4x less coarse DRAM traffic, 144 TF FP8 QMMA).
extern "C" __global__ __launch_bounds__(128, 4) void dsa_indexer_coarse_score_q64_kernel(
    const uint32_t* __restrict__ q_idx, const float* __restrict__ w_h,
    const uint8_t* __restrict__ k_coarse, int n_blocks, int queries,
    float* __restrict__ scores) {
    __shared__ uint32_t keys[32][36];
    __shared__ float scales[32];
    int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    int base = blockIdx.x * 32;
    if (base >= n_blocks) return;
    if (warp == 0) {
        scales[lane] = base + lane < n_blocks
            ? *reinterpret_cast<const float*>(k_coarse + (size_t)(base + lane) * 132 + 128)
            : 0.f;
    }
    for (int i = warp; i < 32; i += 4) {
        keys[i][lane] = base + i < n_blocks
            ? reinterpret_cast<const uint32_t*>(k_coarse + (size_t)(base + i) * 132)[lane]
            : 0u;
    }
    __syncthreads();

    int t = blockIdx.y * 64 + warp * 16;
    if (t >= queries) return;
    int r = lane >> 2, p = lane & 3;
    uint2 b[4][4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t* src = &keys[8 * j + r][8 * k + p];
            b[k][j] = make_uint2(src[0], src[4]);
        }
    }
    int lo = min(t + r, queries - 1), hi = min(t + r + 8, queries - 1);
    float4 result[4] = {};
    #pragma unroll 1
    for (int h = 0; h < 4; ++h) {
        float4 dot[4] = {};
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t* ql = q_idx + (size_t)lo * 128 + h * 32 + k * 8 + p;
            const uint32_t* qh = q_idx + (size_t)hi * 128 + h * 32 + k * 8 + p;
            uint4 a = make_uint4(ql[0], qh[0], ql[4], qh[4]);
            #pragma unroll
            for (int j = 0; j < 4; ++j) index_qmma32(dot[j], a, b[k][j]);
        }
        float u = w_h[(size_t)lo * 4 + h], v = w_h[(size_t)hi * 4 + h];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            result[j].x += u * fmaxf(dot[j].x, 0.f);
            result[j].y += u * fmaxf(dot[j].y, 0.f);
            result[j].z += v * fmaxf(dot[j].z, 0.f);
            result[j].w += v * fmaxf(dot[j].w, 0.f);
        }
    }
    constexpr float inv_sqrt_512 = 0.044194173824159216f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float vals[4] = {result[j].x, result[j].y, result[j].z, result[j].w};
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int col = base + j * 8 + p * 2 + (i & 1);
            int row = t + r + (i >> 1) * 8;
            if (row < queries && col < n_blocks) {
                scores[(size_t)row * n_blocks + col] = vals[i] * inv_sqrt_512 * scales[col - base];
            }
        }
    }
}

// Stage 2 (Coarse tile selection): one 512-thread CTA per 16-query tile.
// Peak-normalizes each query so all 16 queries have equal voting power (preventing
// high-scale queries from drowning out a needle query), takes tile-max per block,
// and selects disjoint [32 sink] + [top (max_sel-160) mid] + [128 local] blocks.
extern "C" __global__ __launch_bounds__(512, 2) void dsa_indexer_coarse_select_tile_kernel(
    const float* __restrict__ coarse_scores, int n_blocks, int pos0, int n_keys,
    int queries, int max_sel, float* __restrict__ tile_scores_all,
    int* __restrict__ sel_blocks, int* __restrict__ sel_counts) {
    int tile = blockIdx.x;
    int q_base = tile * 16;
    if (q_base >= queries) return;
    int q_rows = min(16, queries - q_base);
    int max_end = min(n_keys, pos0 + q_base + q_rows);
    int total_blks = max_end > 0 ? ((max_end - 1) / 32 + 1) : 0;
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int* dst_blks = sel_blocks + (size_t)tile * max_sel;

    if (total_blks <= max_sel) {
        for (int b = tid; b < total_blks; b += 512) dst_blks[b] = b;
        if (tid == 0) sel_counts[tile] = total_blks;
        return;
    }

    constexpr int SINK_BLKS = 32;
    constexpr int LOCAL_BLKS = 128;
    int mid_lo = SINK_BLKS;
    int mid_hi = total_blks - LOCAL_BLKS;
    int n_mid = mid_hi - mid_lo;
    int k_mid = max_sel - SINK_BLKS - LOCAL_BLKS;

    __shared__ float q_mean[16], q_inv[16];
    __shared__ int hist[2048];
    __shared__ int totals[16];
    __shared__ uint32_t s_chosen;
    __shared__ int s_residual;
    __shared__ int s_gt_cnt, s_eq_cnt;

    // Pass 1: 16 warps = 1 warp per query in this tile -> mean & max across mid blocks.
    if (warp < q_rows) {
        const float* row = coarse_scores + (size_t)(q_base + warp) * n_blocks;
        float sum = 0.0f, mx = -FLT_MAX;
        for (int b = mid_lo + lane; b < mid_hi; b += 32) {
            float v = row[b];
            sum += v;
            mx = fmaxf(mx, v);
        }
        sum = warp_sum_all(sum);
        mx = warp_max_all(mx);
        if (lane == 0) {
            float mu = sum / float(n_mid);
            q_mean[warp] = mu;
            q_inv[warp] = 1.0f / fmaxf(mx - mu, 1e-4f);
        }
    }
    __syncthreads();

    // Pass 2: peak-normalized tile-max across the 16 queries.
    float* ts = tile_scores_all + (size_t)tile * n_blocks;
    for (int i = tid; i < n_mid; i += 512) {
        int b = mid_lo + i;
        float best = -FLT_MAX;
        #pragma unroll 4
        for (int q = 0; q < q_rows; ++q) {
            float s = (coarse_scores[(size_t)(q_base + q) * n_blocks + b] - q_mean[q]) * q_inv[q];
            best = fmaxf(best, s);
        }
        ts[i] = best;
    }
    __syncthreads();

    // Pass 3: exact 3-pass radix select for top k_mid blocks over ts[0..n_mid].
    uint32_t prefix = 0u, mask = 0u;
    int rank = k_mid;
    for (int shift = 21; ; shift = max(0, shift - 11)) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) hist[tid + i * 512] = 0;
        __syncthreads();
        for (int j = tid; j < n_mid; j += 512) {
            uint32_t key = float_to_ordered_u32(ts[j]);
            if ((key & mask) == prefix) sm120_sadd_i32(&hist[(key >> shift) & 2047], 1);
        }
        __syncthreads();
        int count = 0;
        int digits[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            digits[i] = hist[2047 - (tid * 4 + i)];
            count += digits[i];
        }
        int end = inclusive_scan<32>(count);
        if (lane == 31) totals[warp] = end;
        __syncthreads();
        int starts = inclusive_scan<16>(totals[lane & 15]);
        int before = __shfl_sync(0xffffffffu, starts, (warp - 1) & 31);
        if (warp) end += before;
        if (end >= rank && end - count < rank) {
            int r = rank - (end - count);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                if (r > 0 && r <= digits[i]) {
                    s_chosen = prefix | ((2047u - (tid * 4 + i)) << shift);
                    s_residual = r;
                }
                r -= digits[i];
            }
        }
        __syncthreads();
        prefix = s_chosen;
        rank = s_residual;
        if (shift == 0) break;
        mask |= 2047u << shift;
    }
    uint32_t cut_ord = prefix;
    int eq_need = rank;
    int n_gt = k_mid - eq_need;

    if (tid < SINK_BLKS) dst_blks[tid] = tid;
    if (tid < LOCAL_BLKS) dst_blks[SINK_BLKS + k_mid + tid] = mid_hi + tid;
    if (tid == 0) { s_gt_cnt = 0; s_eq_cnt = 0; }
    __syncthreads();

    for (int base = 0; base < n_mid; base += 512) {
        int j = base + tid;
        uint32_t o = j < n_mid ? float_to_ordered_u32(ts[j]) : 0u;
        bool is_gt = (j < n_mid) && (o > cut_ord);
        bool is_eq = (j < n_mid) && (o == cut_ord);
        unsigned b_gt = __ballot_sync(0xffffffffu, is_gt);
        if (b_gt) {
            int dst_base = 0;
            if (lane == 0) dst_base = atomicAdd(&s_gt_cnt, __popc(b_gt));
            dst_base = __shfl_sync(0xffffffffu, dst_base, 0);
            if (is_gt) dst_blks[SINK_BLKS + dst_base + __popc(b_gt & ((1u << lane) - 1u))] = mid_lo + j;
        }
        unsigned b_eq = __ballot_sync(0xffffffffu, is_eq);
        if (b_eq) {
            int dst_base = 0;
            if (lane == 0) dst_base = atomicAdd(&s_eq_cnt, __popc(b_eq));
            dst_base = __shfl_sync(0xffffffffu, dst_base, 0);
            if (is_eq) {
                int slot = dst_base + __popc(b_eq & ((1u << lane) - 1u));
                if (slot < eq_need) dst_blks[SINK_BLKS + n_gt + slot] = mid_lo + j;
            }
        }
    }
    if (tid == 0) sel_counts[tile] = max_sel;
}

// Stage 3 (Fine exact FP8 QMMA over selected 32-key blocks -> exact top-2048).
extern "C" __global__ __launch_bounds__(256, 2) void dsa_indexer_fine_blocks_topk_kernel(
    const uint32_t* __restrict__ q_idx, const float* __restrict__ w_h,
    const uint8_t* __restrict__ k_cache, const int* __restrict__ sel_blocks,
    const int* __restrict__ sel_counts, int max_sel, int n_keys, int pos0, int queries,
    int n_splits, int cap, int2* __restrict__ split_buf, int* __restrict__ split_cnt) {
    constexpr int QPerCta = 16;
    constexpr int KTiles = 8;
    const int prune_at = cap - 512;
    const int max_keep = min(FAST_KEEP_MAX, prune_at - 1);

    __shared__ union {
        uint32_t keys[KTiles][32][36];
        uint32_t scratch[FAST_KEEP_MAX * 2];
    } u;
    __shared__ float scales[KTiles][32];
    __shared__ uint32_t thresh[QPerCta];
    __shared__ int cnt[QPerCta];

    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int tile = blockIdx.x;
    int q_base = tile * QPerCta;
    if (q_base >= queries) return;
    int q_rows = min(QPerCta, queries - q_base);
    int split = blockIdx.y;

    int max_end = min(n_keys, pos0 + q_base + q_rows);
    int n_sel = sel_counts[tile];
    int slice_blks = ((n_sel + n_splits - 1) / n_splits + 15) & ~15;
    int blk_lo = split * slice_blks;
    int blk_hi = min(n_sel, blk_lo + slice_blks);
    const int* tile_blks = sel_blocks + (size_t)tile * max_sel;

    if (tid < QPerCta) {
        thresh[tid] = 0u;
        cnt[tid] = 0;
    }
    __syncthreads();

    int r = lane >> 2, p = lane & 3;
    int lr = r, hr = r + 8;
    int lo_row = q_base + lr, hi_row = q_base + hr;
    int lo_lim = pos0 + lo_row, hi_lim = pos0 + hi_row;
    bool lo_valid = lr < q_rows, hi_valid = hr < q_rows;
    int lo_clamped = min(lo_row, queries - 1), hi_clamped = min(hi_row, queries - 1);

    int2* buf_lo = lo_valid ? split_buf + ((size_t)lo_row * n_splits + split) * cap : nullptr;
    int2* buf_hi = hi_valid ? split_buf + ((size_t)hi_row * n_splits + split) * cap : nullptr;
    constexpr float inv_sqrt_512 = 0.044194173824159216f;

    for (int blk = blk_lo; blk < blk_hi; blk += 16) {
        #pragma unroll 1
        for (int step = 0; step < 2; ++step) {
            int bi = blk + step * KTiles + warp;
            int k_blk = bi < blk_hi ? tile_blks[bi] : -1;
            int k_base = k_blk >= 0 ? k_blk * 32 : max_end;
            int k_rem = k_blk >= 0 ? max(0, min(32, max_end - k_base)) : 0;

            scales[warp][lane] = lane < k_rem
                ? *reinterpret_cast<const float*>(k_cache + (size_t)(k_base + lane) * 132 + 128)
                : 0.f;
            #pragma unroll 4
            for (int i = 0; i < 32; ++i) {
                u.keys[warp][i][lane] = i < k_rem
                    ? reinterpret_cast<const uint32_t*>(k_cache + (size_t)(k_base + i) * 132)[lane]
                    : 0u;
            }
            __syncthreads();

            if (k_rem > 0) {
                uint2 b[4][4];
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const uint32_t* src = &u.keys[warp][8 * j + r][8 * k + p];
                        b[k][j] = make_uint2(src[0], src[4]);
                    }
                }
                float4 result[4] = {};
                #pragma unroll 1
                for (int h = 0; h < 4; ++h) {
                    float4 dot[4] = {};
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const uint32_t* ql = q_idx + (size_t)lo_clamped * 128 + h * 32 + k * 8 + p;
                        const uint32_t* qh = q_idx + (size_t)hi_clamped * 128 + h * 32 + k * 8 + p;
                        uint4 a = make_uint4(ql[0], qh[0], ql[4], qh[4]);
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) index_qmma32(dot[j], a, b[k][j]);
                    }
                    float uw = w_h[(size_t)lo_clamped * 4 + h];
                    float vw = w_h[(size_t)hi_clamped * 4 + h];
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        result[j].x += uw * fmaxf(dot[j].x, 0.f);
                        result[j].y += uw * fmaxf(dot[j].y, 0.f);
                        result[j].z += vw * fmaxf(dot[j].z, 0.f);
                        result[j].w += vw * fmaxf(dot[j].w, 0.f);
                    }
                }
                uint32_t t_lo = thresh[lr], t_hi = thresh[hr];
                unsigned hit_mask = 0u;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    int c0 = k_base + j * 8 + p * 2;
                    int c1 = c0 + 1;
                    float s0 = scales[warp][j * 8 + p * 2];
                    float s1 = scales[warp][j * 8 + p * 2 + 1];
                    result[j].x = c0 < lo_lim ? (result[j].x * inv_sqrt_512) * s0 : (c0 == lo_lim ? FLT_MAX : -FLT_MAX);
                    result[j].y = c1 < lo_lim ? (result[j].y * inv_sqrt_512) * s1 : (c1 == lo_lim ? FLT_MAX : -FLT_MAX);
                    result[j].z = c0 < hi_lim ? (result[j].z * inv_sqrt_512) * s0 : (c0 == hi_lim ? FLT_MAX : -FLT_MAX);
                    result[j].w = c1 < hi_lim ? (result[j].w * inv_sqrt_512) * s1 : (c1 == hi_lim ? FLT_MAX : -FLT_MAX);
                    if (lo_valid && c0 < max_end && c0 <= lo_lim && float_to_ordered_u32(result[j].x) >= t_lo) hit_mask |= 1u << (2 * j);
                    if (lo_valid && c1 < max_end && c1 <= lo_lim && float_to_ordered_u32(result[j].y) >= t_lo) hit_mask |= 1u << (2 * j + 1);
                    if (hi_valid && c0 < max_end && c0 <= hi_lim && float_to_ordered_u32(result[j].z) >= t_hi) hit_mask |= 1u << (8 + 2 * j);
                    if (hi_valid && c1 < max_end && c1 <= hi_lim && float_to_ordered_u32(result[j].w) >= t_hi) hit_mask |= 1u << (8 + 2 * j + 1);
                }
                if (__any_sync(0xffffffffu, hit_mask != 0u)) {
                    unsigned lo_hits = hit_mask & 255u;
                    if (lo_hits) {
                        int dst = atomicAdd(&cnt[lr], __popc(lo_hits));
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            int c0 = k_base + j * 8 + p * 2;
                            if (lo_hits & (1u << (2 * j)))     buf_lo[dst++] = make_int2(c0,     (int)float_to_ordered_u32(result[j].x));
                            if (lo_hits & (1u << (2 * j + 1))) buf_lo[dst++] = make_int2(c0 + 1, (int)float_to_ordered_u32(result[j].y));
                        }
                    }
                    unsigned hi_hits = hit_mask >> 8;
                    if (hi_hits) {
                        int dst = atomicAdd(&cnt[hr], __popc(hi_hits));
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            int c0 = k_base + j * 8 + p * 2;
                            if (hi_hits & (1u << (2 * j)))     buf_hi[dst++] = make_int2(c0,     (int)float_to_ordered_u32(result[j].z));
                            if (hi_hits & (1u << (2 * j + 1))) buf_hi[dst++] = make_int2(c0 + 1, (int)float_to_ordered_u32(result[j].w));
                        }
                    }
                }
            }
            __syncthreads();
        }
        bool need = (tid < q_rows) && ((thresh[tid] == 0u && cnt[tid] >= 2560) || cnt[tid] >= prune_at);
        if (__syncthreads_or(need)) {
            for (int qr = 0; qr < q_rows; ++qr) {
                int c = cnt[qr];
                if ((thresh[qr] == 0u && c >= 2560) || c >= prune_at) {
                    int2* bptr = split_buf + ((size_t)(q_base + qr) * n_splits + split) * cap;
                    uint32_t new_t = 0u;
                    int new_c = stream_prune_fast_256(bptr, c, max_keep, u.scratch, new_t);
                    if (tid == 0) {
                        cnt[qr] = new_c;
                        thresh[qr] = new_t;
                    }
                    __syncthreads();
                }
            }
        }
    }
    if (tid < q_rows) {
        split_cnt[(size_t)(q_base + tid) * n_splits + split] = cnt[tid];
    }
}

extern "C" __global__ __launch_bounds__(512, 2) void dsa_topk_merge_splits_kernel(
    const int2* __restrict__ split_buf, const int* __restrict__ split_cnt,
    int n_splits, int cap, int pos0, int queries, int32_t* __restrict__ out_indices_base) {
    int q = blockIdx.x;
    if (q >= queries || pos0 + q < STREAM_TOPK) return;
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    __shared__ int hist[2048];
    __shared__ int totals[16];
    __shared__ uint32_t s_chosen;
    __shared__ int s_residual, s_pop;
    __shared__ int s_cnt[32];
    __shared__ int s_gt_cnt, s_eq_cnt;
    __shared__ int s_sort[2048];

    if (tid < n_splits) s_cnt[tid] = split_cnt[(size_t)q * n_splits + tid];
    __syncthreads();
    const int2* q_base = split_buf + (size_t)q * n_splits * cap;

    uint32_t prefix = 0, mask = 0;
    int rank = STREAM_TOPK;
    for (int shift = 21; ; shift = max(0, shift - 11)) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) hist[tid + i * 512] = 0;
        __syncthreads();
        for (int s = 0; s < n_splits; ++s) {
            int len = s_cnt[s];
            const int2* sp = q_base + (size_t)s * cap;
            for (int j = tid; j < len; j += 512) {
                uint32_t key = (uint32_t)sp[j].y;
                if ((key & mask) == prefix)
                    sm120_sadd_i32(&hist[(key >> shift) & 2047], 1);
            }
        }
        __syncthreads();
        int count = 0;
        int digits[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            digits[i] = hist[2047 - (tid * 4 + i)];
            count += digits[i];
        }
        int end = inclusive_scan<32>(count);
        if (lane == 31) totals[warp] = end;
        __syncthreads();
        int starts = inclusive_scan<16>(totals[lane & 15]);
        int before = __shfl_sync(0xffffffffu, starts, (warp - 1) & 31);
        if (warp) end += before;
        if (end >= rank && end - count < rank) {
            int r = rank - (end - count);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                if (r > 0 && r <= digits[i]) {
                    s_chosen = prefix | ((2047u - (tid * 4 + i)) << shift);
                    s_residual = r;
                    s_pop = digits[i];
                }
                r -= digits[i];
            }
        }
        __syncthreads();
        prefix = s_chosen;
        rank = s_residual;
        if (shift == 0) break;
        mask |= 2047u << shift;
    }
    uint32_t cut_ord = prefix;
    int eq_need = rank, eq_pop = s_pop;

    uint32_t cut_idx = 0x7fffffffu;
    if (eq_pop > eq_need) {
        uint32_t iprefix = 0, imask = 0;
        int irank = eq_need;
        for (int shift = 11; ; shift = 0) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) hist[tid + i * 512] = 0;
            __syncthreads();
            for (int s = 0; s < n_splits; ++s) {
                int len = s_cnt[s];
                const int2* sp = q_base + (size_t)s * cap;
                for (int j = tid; j < len; j += 512) {
                    int2 v = sp[j];
                    uint32_t ix = (uint32_t)v.x;
                    if ((uint32_t)v.y == cut_ord && (ix & imask) == iprefix)
                        sm120_sadd_i32(&hist[(ix >> shift) & 2047], 1);
                }
            }
            __syncthreads();
            int count = 0;
            int digits[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                digits[i] = hist[tid * 4 + i];
                count += digits[i];
            }
            int end = inclusive_scan<32>(count);
            if (lane == 31) totals[warp] = end;
            __syncthreads();
            int starts = inclusive_scan<16>(totals[lane & 15]);
            int before = __shfl_sync(0xffffffffu, starts, (warp - 1) & 31);
            if (warp) end += before;
            if (end >= irank && end - count < irank) {
                int r = irank - (end - count);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    if (r > 0 && r <= digits[i]) {
                        s_chosen = iprefix | ((uint32_t)(tid * 4 + i) << shift);
                        s_residual = r;
                    }
                    r -= digits[i];
                }
            }
            __syncthreads();
            iprefix = s_chosen;
            irank = s_residual;
            if (shift == 0) break;
            imask |= 2047u << shift;
        }
        cut_idx = iprefix;
    }

    if (tid == 0) { s_gt_cnt = 0; s_eq_cnt = 0; }
    __syncthreads();
    int n_gt = STREAM_TOPK - eq_need;
    for (int s = 0; s < n_splits; ++s) {
        int len = s_cnt[s];
        const int2* sp = q_base + (size_t)s * cap;
        for (int base = 0; base < len; base += 512) {
            int j = base + tid;
            int2 v = j < len ? sp[j] : make_int2(0, 0);
            uint32_t o = (uint32_t)v.y;
            bool is_gt = (j < len) && (o > cut_ord);
            bool is_eq = (j < len) && (o == cut_ord) && ((uint32_t)v.x <= cut_idx);
            unsigned b_gt = __ballot_sync(0xffffffffu, is_gt);
            if (b_gt) {
                int dst_base = 0;
                if (lane == 0) dst_base = atomicAdd(&s_gt_cnt, __popc(b_gt));
                dst_base = __shfl_sync(0xffffffffu, dst_base, 0);
                if (is_gt) s_sort[dst_base + __popc(b_gt & ((1u << lane) - 1u))] = v.x;
            }
            unsigned b_eq = __ballot_sync(0xffffffffu, is_eq);
            if (b_eq) {
                int dst_base = 0;
                if (lane == 0) dst_base = atomicAdd(&s_eq_cnt, __popc(b_eq));
                dst_base = __shfl_sync(0xffffffffu, dst_base, 0);
                if (is_eq) s_sort[n_gt + dst_base + __popc(b_eq & ((1u << lane) - 1u))] = v.x | (1 << 30);
            }
        }
    }
    __syncthreads();

    for (int k = 2; k <= 2048; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            #pragma unroll
            for (int m = 0; m < 2; ++m) {
                int idx = tid + m * 512;
                int block = idx / j;
                int pos = block * 2 * j + (idx % j);
                int partner = pos + j;
                bool asc = (pos & k) == 0;
                int a = s_sort[pos], b = s_sort[partner];
                if ((a > b) == asc) {
                    s_sort[pos] = b;
                    s_sort[partner] = a;
                }
            }
            __syncthreads();
        }
    }

    int32_t* out = out_indices_base + (size_t)q * STREAM_TOPK;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        out[tid + i * 512] = s_sort[tid + i * 512] & ~(1 << 30);
    }
}

// ---------------------------------------------------------------------------
// DSA MQA NVFP4 attention: 16 Q heads share K and V. Each warp owns one
// head, each lane owns eight consecutive dimensions. Scale after unpacking
// so the product with the FP16 block scale is never rounded to BF16.
// ---------------------------------------------------------------------------
__device__ __forceinline__ void unpack_nvfp4(uint32_t packed, uint16_t scale_bits,
                                             float x[8]) {
    float scale;
    asm("cvt.f32.f16 %0, %1;" : "=f"(scale) : "h"(scale_bits));
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint32_t pair;
        asm("{ .reg .b8 a, b; mov.b16 {a, b}, %1; cvt.rn.bf16x2.e2m1x2 %0, a; }"
            : "=r"(pair) : "h"((uint16_t)(packed >> (8 * i))));
        float2 v = unpack_bf16(pair);
        x[2 * i] = v.x * scale;
        x[2 * i + 1] = v.y * scale;
    }
}

__device__ __forceinline__ float dot8(const float q[8], const float k[8]) {
    float s = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) s = fmaf(q[i], k[i], s);
    return s;
}

// A butterfly reduces all Tile dot products concurrently. After each step
// one more high lane bit selects a key, leaving 32/Tile copies of each sum.
template<int Tile>
__device__ __forceinline__ float tile_score(float dots[Tile]) {
    #pragma unroll
    for (int n = Tile / 2; n; n /= 2) {
        #pragma unroll
        for (int i = 0; i < n; ++i)
            dots[i] = reduce_pair(dots[i], dots[i + n], n * (32 / Tile));
    }
    float dot = dots[0];
    #pragma unroll
    for (int bit = 16 / Tile; bit; bit /= 2)
        dot += __shfl_xor_sync(0xffffffffu, dot, bit);
    return dot * 0.0625f;
}

struct Attention {
    // A finite initial maximum gives an entirely masked tile zero weight
    // without evaluating exp(-inf - -inf).
    float maximum = -3.402823466e+38f;
    float sum = 0.0f;
    float acc[8] = {};

    template<int Tile>
    __device__ __forceinline__ float update(float score) {
        float next = fmaxf(maximum, warp_max_all(score));
        float alpha = expf(maximum - next);
        float weight = expf(score - next);
        sum = sum * alpha + warp_sum_all(weight) * (Tile / 32.0f);
        maximum = next;
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] *= alpha;
        return weight;
    }

    __device__ __forceinline__ void add(float weight, const float v[8]) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] = fmaf(weight, v[i], acc[i]);
    }
};

__device__ __forceinline__ void load_query(const uint16_t* q, float x[8]) {
    uint4 words = *reinterpret_cast<const uint4*>(q);
    uint32_t bits[4] = {words.x, words.y, words.z, words.w};
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 pair = unpack_bf16(bits[i]);
        x[2 * i] = pair.x;
        x[2 * i + 1] = pair.y;
    }
}

// Small queries and the engine's original 16 x 32 launch need no scratch.
// Pipeline independent K/V loads and update the normalizer once per tile.
extern "C" __global__ void dsa_mqa_attn_nvfp4_kernel(
    const uint16_t* __restrict__ q,
    const uint8_t* __restrict__ k_q,
    const uint16_t* __restrict__ k_s,
    const uint8_t* __restrict__ v_q,
    const uint16_t* __restrict__ v_s,
    const int32_t* __restrict__ indices,
    int n_attend, uint16_t* __restrict__ out) {
    constexpr int Tile = 32;
    int lane = threadIdx.x & 31;
    int offset = (blockIdx.y * 16 + blockIdx.x) * 256 + lane * 8;
    if (indices) indices += blockIdx.y * n_attend;
    float query[8];
    load_query(q + offset, query);
    Attention state;
    for (int base = 0; base < n_attend; base += Tile) {
        float dots[Tile];
        uint32_t v[Tile];
        uint16_t vs[Tile];
        int a = base + lane;
        int position = a < n_attend ? (indices ? indices[a] : a) : -1;
        // Pad invalid lanes with a valid row from this tile. Their weights are zero.
        uint32_t active = __ballot_sync(0xffffffffu, position >= 0);
        if (!active) continue;
        int fallback = __shfl_sync(0xffffffffu, position, __ffs(active) - 1);
        int source = position >= 0 ? position : fallback;
        #pragma unroll
        for (int i = 0; i < Tile; ++i) {
            int pos = __shfl_sync(0xffffffffu, source, i);
            int d = pos * 32 + lane;
            float key[8];
            unpack_nvfp4(reinterpret_cast<const uint32_t*>(k_q)[d], k_s[d / 2], key);
            dots[i] = dot8(query, key);
            v[i] = reinterpret_cast<const uint32_t*>(v_q)[d];
            vs[i] = v_s[d / 2];
        }
        float score = tile_score<Tile>(dots);
        float p = state.update<Tile>(position >= 0 ? score : -INFINITY);
        #pragma unroll
        for (int i = 0; i < Tile; ++i) {
            float value[8];
            unpack_nvfp4(v[i], vs[i], value);
            state.add(__shfl_sync(0xffffffffu, p, i), value);
        }
    }
    float inv = state.sum > 0 ? 1.0f / state.sum : 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) out[offset + i] = f32_to_bf16_bits_dev(state.acc[i] * inv);
}

// Per head, pad (max, sum) to keep the next numerator float4-aligned.
constexpr int PartialStride = 256 + 4;

// Split attention uses four warps. Each owns 64 feature columns for both
// QK and PV. Only the 16x16 partial logits cross warp boundaries.
__device__ __forceinline__ uint32_t pack_bf16(float x, float y) {
    uint32_t bits;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(bits) : "f"(x), "f"(y));
    return bits;
}

__device__ __forceinline__ uint4 decode_block(uint32_t packed, uint16_t scale) {
    float f = f16_to_f32_dev(scale);
    uint32_t sc = pack_bf16(f, f), v[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        asm("{ .reg .b8 a,b; .reg .b32 x; mov.b16 {a,b}, %1; "
            "cvt.rn.bf16x2.e2m1x2 x, a; mul.rn.bf16x2 %0, x, %2; }"
            : "=r"(v[i]) : "h"((uint16_t)(packed >> (8*i))), "r"(sc));
    }
    return make_uint4(v[0], v[1], v[2], v[3]);
}

__device__ __forceinline__ int nth_set_bit8(unsigned mask, int k) {
    #pragma unroll
    for (int i = 0; i < 7; ++i) {
        if (i < k) mask &= mask - 1u;
    }
    return __ffs(mask) - 1;
}

// Full is the engine's complete causal top-2048 with twelve splits.
// The generic path also accepts short rows and -1 padding.
template<bool Full = false, bool Tree = false>
__device__ __forceinline__ void split_attention(
    const uint16_t* q, const uint8_t* k_q, const uint16_t* k_s,
    const uint8_t* v_q, const uint16_t* v_s, const int32_t* indices,
    int count, float* partials, int tree_pos0 = 0, unsigned tree_mask = 0) {
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    int r = lane / 4, p = lane % 4;
    q += blockIdx.y * 4096;
    partials += blockIdx.y * 16 * gridDim.x * PartialStride;
    // Very short dense prefixes need full precision: a single value may
    // account for the entire output. Divide keys directly among splits.
    if (!Full && count <= 128) {
        for (int h = warp; h < 16; h += 4) {
            float query[8];
            load_query(q + h*256 + lane*8, query);
            Attention state;
            for (int i = blockIdx.x; i < count; i += gridDim.x) {
                int pos = indices ? indices[i] : i;
                if (pos < 0) continue;
                if constexpr (Tree) {
                    if (pos >= tree_pos0)
                        pos = tree_pos0 + nth_set_bit8(tree_mask, pos - tree_pos0);
                }
                int d = pos*32 + lane;
                float k[8], v[8];
                unpack_nvfp4(reinterpret_cast<const uint32_t*>(k_q)[d], k_s[d/2], k);
                unpack_nvfp4(reinterpret_cast<const uint32_t*>(v_q)[d], v_s[d/2], v);
                state.add(state.update<1>(warp_sum_all(dot8(query,k))*0.0625f), v);
            }
            float* dst = partials + h * gridDim.x * PartialStride;
            if (!lane) reinterpret_cast<float2*>(dst + gridDim.x*256)[blockIdx.x] =
                make_float2(state.maximum, state.sum);
            #pragma unroll
            for (int i = 0; i < 8; ++i)
                dst[blockIdx.x*256 + lane*8 + i] = state.acc[i];
        }
        return;
    }

    // One extra 16-byte vector per row rotates banks for ldmatrix.
    __shared__ uint4 keys[16][33], values[16][33];
    __shared__ float4 logits[4][2][32];
    __shared__ int valid[16];
    uint4 query[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        auto a = reinterpret_cast<const uint32_t*>(q) + r*128 + warp*32 + i*8 + p;
        query[i] = make_uint4(a[0], a[1024], a[4], a[1028]);
    }
    float4 acc[8] = {};
    float maximum[2] = {-FLT_MAX, -FLT_MAX}, sum[2] = {};
    int step = Full ? 12 * 16 : gridDim.x * 16;
    int positions = 0, first = 0, last = 0;
    uint32_t kq[4], vq[4];
    uint16_t ks[4], vs[4];
    // A warp supplies four cache rows per iteration. Distribute up to
    // eleven iterations of indices over lanes and prefetch one tile ahead.
    auto issue = [&](int it) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int pos = __shfl_sync(0xffffffffu, it < 8 ? first : last, (it % 8) * 4 + i);
            int d = pos * 32 + lane;
            kq[i] = reinterpret_cast<const uint32_t*>(k_q)[d];
            vq[i] = reinterpret_cast<const uint32_t*>(v_q)[d];
            ks[i] = k_s[d / 2];
            vs[i] = v_s[d / 2];
        }
    };
    if constexpr (Full) {
        int addr = blockIdx.x * 16 + r * step + warp + p * 4;
        first = indices[addr];
        last = indices[min(addr + 8 * step, 2047)];
        issue(0);
    }
    for (int base = blockIdx.x*16, it = 0; base < count; base += step, ++it) {
        if (!Full && !(it & 7)) {
            int j = base + (lane/4)*step + warp + (lane%4)*4;
            positions = j < count ? (indices ? indices[j] : j) : -1;
        }
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int t = warp + i*4;
            if constexpr (Full) {
                keys[t][lane] = decode_block(kq[i], ks[i]);
                values[t][lane] = decode_block(vq[i], vs[i]);
            } else {
                int pos = __shfl_sync(0xffffffffu, positions, (it%8)*4+i);
                bool ok = pos >= 0;
                if constexpr (Tree) {
                    if (ok && pos >= tree_pos0)
                        pos = tree_pos0 + nth_set_bit8(tree_mask, pos - tree_pos0);
                }
                int d = max(pos, 0)*32 + lane;
                if (!lane) valid[t] = ok;
                keys[t][lane] = decode_block(reinterpret_cast<const uint32_t*>(k_q)[d], k_s[d/2]);
                values[t][lane] = decode_block(reinterpret_cast<const uint32_t*>(v_q)[d], v_s[d/2]);
            }
        }
        if (Full && base + step < count) issue(it + 1);
        __syncthreads();
        float4 dot[2] = {};
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            if constexpr (Full) {
                // The four groups of eight addresses describe two
                // adjacent K fragments for each of the two score tiles.
                int row = (lane & 7) + (lane / 16) * 8;
                unsigned addr = __cvta_generic_to_shared(&keys[row][warp*8 + 2*i + (lane/8)%2]);
                uint4 k;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                    : "=r"(k.x), "=r"(k.y), "=r"(k.z), "=r"(k.w) : "r"(addr) : "memory");
                mma16(dot[0], query[i], make_uint2(k.x, k.y));
                mma16(dot[1], query[i], make_uint2(k.z, k.w));
            } else {
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    auto k = reinterpret_cast<const uint32_t*>(&keys[r+j*8][warp*8+i*2]);
                    mma16(dot[j], query[i], make_uint2(k[p], k[p+4]));
                }
            }
        }
        logits[warp][0][lane] = dot[0];
        logits[warp][1][lane] = dot[1];
        __syncthreads();
        float scores[2][4];
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            float4 s = logits[0][j][lane];
            #pragma unroll
            for (int w = 1; w < 4; ++w) {
                float4 a = logits[w][j][lane];
                s.x += a.x; s.y += a.y; s.z += a.z; s.w += a.w;
            }
            bool lo = Full || valid[j*8+2*p], hi = Full || valid[j*8+2*p+1];
            scores[0][2*j]   = lo ? s.x*0.0625f : -INFINITY;
            scores[0][2*j+1] = hi ? s.y*0.0625f : -INFINITY;
            scores[1][2*j]   = lo ? s.z*0.0625f : -INFINITY;
            scores[1][2*j+1] = hi ? s.w*0.0625f : -INFINITY;
        }
        float alpha[2];
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            auto s = scores[h];
            float m = fmaxf(maximum[h], fmaxf(fmaxf(s[0],s[1]), fmaxf(s[2],s[3])));
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
            alpha[h] = __expf(maximum[h] - m);
            maximum[h] = m;
            float z = 0;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                s[j] = __expf(s[j] - m);
                z += s[j];
            }
            z += __shfl_xor_sync(0xffffffffu, z, 2);
            z += __shfl_xor_sync(0xffffffffu, z, 1);
            sum[h] = sum[h]*alpha[h] + z;
        }
        uint4 prob = make_uint4(pack_bf16(scores[0][0], scores[0][1]),
                                pack_bf16(scores[1][0], scores[1][1]),
                                pack_bf16(scores[0][2], scores[0][3]),
                                pack_bf16(scores[1][2], scores[1][3]));
        constexpr int Group = Full ? 2 : 1;
        #pragma unroll
        for (int j = 0; j < 8; j += Group) {
            uint4 v;
            unsigned addr = __cvta_generic_to_shared(&values[lane%16][warp*8+j+(Full ? lane/16 : 0)]);
            if constexpr (Full) {
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                    : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(addr) : "memory");
            } else {
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                    : "=r"(v.x), "=r"(v.y) : "r"(addr) : "memory");
            }
            #pragma unroll
            for (int u = 0; u < Group; ++u) {
                auto& a = acc[j + u];
                a.x *= alpha[0]; a.y *= alpha[0];
                a.z *= alpha[1]; a.w *= alpha[1];
                mma16(a, prob, u ? make_uint2(v.z, v.w) : make_uint2(v.x, v.y));
            }
        }
    }
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        float* dst = partials + (r + 8*h)*gridDim.x*PartialStride;
        if (!warp && !p) reinterpret_cast<float2*>(dst + gridDim.x*256)[blockIdx.x] =
            make_float2(maximum[h], sum[h]);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float4 v = acc[j];
            reinterpret_cast<float2*>(dst + blockIdx.x*256)[warp*32+j*4+p] =
                h ? make_float2(v.z, v.w) : make_float2(v.x, v.y);
        }
    }
}

extern "C" __global__ void dsa_mqa_split_kernel(
    const uint16_t* q, const uint8_t* k_q, const uint16_t* k_s,
    const uint8_t* v_q, const uint16_t* v_s, const int32_t* indices,
    int n_attend, float* partials) {
    if (indices) indices += blockIdx.y * n_attend;
    split_attention(q, k_q, k_s, v_q, v_s, indices, n_attend, partials);
}

extern "C" __global__ void dsa_mqa_attn_nvfp4_batched_split_kernel(
    const uint16_t* q, const uint8_t* k_q, const uint16_t* k_s,
    const uint8_t* v_q, const uint16_t* v_s, const int32_t* topk_base,
    int pos0, float* partials) {
    int n = pos0 + blockIdx.y + 1;
    const int32_t* indices = n > 2048 ? topk_base + blockIdx.y * 2048 : nullptr;
    split_attention(q, k_q, k_s, v_q, v_s, indices, min(n, 2048), partials);
}

// Dense tree-masked MQA for pos0 < 2048 and queries <= 8.
extern "C" __global__ void dsa_mqa_attn_nvfp4_tree_split_kernel(
    const uint16_t* q, const uint8_t* k_q, const uint16_t* k_s,
    const uint8_t* v_q, const uint16_t* v_s, int pos0, int queries,
    uint64_t mask_packed, float* partials) {
    (void)queries;
    unsigned mask_t = (unsigned)((mask_packed >> (8 * blockIdx.y)) & 0xFFu);
    int n_visible = pos0 + __popc(mask_t);
    split_attention<false, true>(
        q, k_q, k_s, v_q, v_s, nullptr, n_visible, partials, pos0, mask_t);
}

// Only for full rows produced by the causal selector (no padding).
extern "C" __global__ void dsa_mqa_top2048_split_kernel(
    const uint16_t* q, const uint8_t* k_q, const uint16_t* k_s,
    const uint8_t* v_q, const uint16_t* v_s, const int32_t* topk, float* partials) {
    split_attention<true>(q, k_q, k_s, v_q, v_s, topk + blockIdx.y * 2048, 2048, partials);
}

// One warp reduction per 64 channels and one ordered FMA per split.
// Grouping the adjacent channels does not reassociate either sum.
extern "C" __global__ void dsa_mqa_merge12_kernel(const float* partials, uint16_t* out) {
    int head = blockIdx.y * 16 + blockIdx.x, lane = threadIdx.x % 32;
    const float* src = partials + head * 12 * PartialStride;
    auto stats = reinterpret_cast<const float2*>(src + 12 * 256);
    float2 ml = lane < 12 ? stats[lane] : make_float2(-INFINITY, 0.f);
    float weight = expf(ml.x - warp_max_all(ml.x));
    float sum = warp_sum_all(ml.y * weight);
    float2 num = {};
    #pragma unroll
    for (int i = 0; i < 12; ++i) {
        float w = __shfl_sync(0xffffffffu, weight, i);
        float2 v = reinterpret_cast<const float2*>(src + i * 256)[threadIdx.x];
        num.x = fmaf(w, v.x, num.x);
        num.y = fmaf(w, v.y, num.y);
    }
    reinterpret_cast<uint32_t*>(out + head * 256)[threadIdx.x] =
        sum > 0 ? pack_bf16(num.x / sum, num.y / sum) : 0;
}

// Rescale both numerator and denominator to the same global maximum.
// Eight warps reduce up to 64 splits for 32 output dimensions per block.
__device__ __forceinline__ void mqa_merge(
    const float* __restrict__ partials, int splits, uint16_t* __restrict__ out) {
    int head = blockIdx.y * 16 + blockIdx.x / 8;
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int d = (blockIdx.x % 8) * 32 + lane;
    const float* src = partials + head * splits * PartialStride;
    const float2* stats = reinterpret_cast<const float2*>(src + splits * 256);
    float2 a = lane < splits ? stats[lane] : make_float2(-INFINITY, 0.0f);
    float2 b = lane + 32 < splits ? stats[lane + 32] : make_float2(-INFINITY, 0.0f);
    float m = warp_max_all(fmaxf(a.x, b.x));
    float wa = expf(a.x - m), wb = expf(b.x - m);
    float sum = warp_sum_all(wa * a.y + wb * b.y);
    float num = 0.0f;
    #pragma unroll
    for (int i = 0; i < 64; i += 8) {
        int s = warp + i;
        float v = s < splits ? src[s * 256 + d] : 0.0f;
        num = fmaf(__shfl_sync(0xffffffffu, i < 32 ? wa : wb, s & 31), v, num);
    }
    __shared__ float tile[8][32];
    tile[warp][lane] = num;
    __syncthreads();
    if (warp == 0) {
        float total = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) total += tile[i][lane];
        out[head * 256 + d] = f32_to_bf16_bits_dev(sum > 0 ? total / sum : 0.0f);
    }
}

extern "C" __global__ void dsa_mqa_merge_kernel(
    const float* partials, int splits, uint16_t* out) {
    mqa_merge(partials, splits, out);
}

extern "C" __global__ void dsa_mqa_attn_nvfp4_batched_merge_kernel(
    const float* partials, int splits, uint16_t* out) {
    if (splits > 16) {
        mqa_merge(partials, splits, out);
        return;
    }
    int head = blockIdx.y * 16 + blockIdx.x;
    int d = threadIdx.x, lane = d & 31;
    const float* src = partials + head * splits * PartialStride;
    auto stats = reinterpret_cast<const float2*>(src + splits * 256);
    float2 ml = lane < splits ? stats[lane] : make_float2(-INFINITY, 0.0f);
    float weight = expf(ml.x - warp_max_all(ml.x));
    float sum = warp_sum_all(ml.y * weight);
    float num = 0;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        float v = i < splits ? src[i * 256 + d] : 0;
        num = fmaf(__shfl_sync(0xffffffffu, weight, i), v, num);
    }
    out[head * 256 + d] = f32_to_bf16_bits_dev(sum > 0 ? num / sum : 0.0f);
}

namespace {
// 16 positive half scales per vector, one for each pair of lanes. With
// largest stored half exponent E, multiplying by 2^(20-E) puts that scale
// in [32,64) (also <64 for subnormals). E2M1 magnitudes are <= 6, so no
// E4M3 saturation. A zero row maps to zero without a reciprocal of zero.
__device__ __forceinline__ uint2 mqa_decode_fp8(unsigned raw, uint16_t scale, float& unit) {
    unsigned peak = __reduce_max_sync(0xffffffffu, unsigned(scale));
    unsigned exponent = (peak & 0x7c00u) << 13;
    unit = __uint_as_float((107u << 23) + exponent);
    float s = f16_to_f32_dev(scale) * __uint_as_float((147u << 23) - exponent);
    unsigned factor;
    asm("cvt.rn.f16x2.f32 %0,%1,%1;" : "=r"(factor) : "f"(s));
    uint2 out;
    asm("{ .reg .b8 a,b,c,d; .reg .b32 w,x,y,z; .reg .b16 l,h;"
        "mov.b32 {a,b,c,d}, %2;"
        "cvt.rn.f16x2.e2m1x2 w,a; cvt.rn.f16x2.e2m1x2 x,b;"
        "cvt.rn.f16x2.e2m1x2 y,c; cvt.rn.f16x2.e2m1x2 z,d;"
        "mul.rn.f16x2 w,w,%3; mul.rn.f16x2 x,x,%3;"
        "mul.rn.f16x2 y,y,%3; mul.rn.f16x2 z,z,%3;"
        "cvt.rn.satfinite.e4m3x2.f16x2 l,w; cvt.rn.satfinite.e4m3x2.f16x2 h,x;"
        "mov.b32 %0,{l,h};"
        "cvt.rn.satfinite.e4m3x2.f16x2 l,y; cvt.rn.satfinite.e4m3x2.f16x2 h,z;"
        "mov.b32 %1,{l,h}; }"
        : "=r"(out.x), "=r"(out.y) : "r"(raw), "r"(factor));
    return out;
}

__device__ __forceinline__ unsigned mqa_pack4(const float* a) {
    return fp8_pair(a[0], a[1]) | (unsigned(fp8_pair(a[2], a[3])) << 16);
}

__device__ __forceinline__ uint4 load_matrix4(const void* ptr) {
    uint4 v;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "r"(unsigned(__cvta_generic_to_shared(ptr))) : "memory");
    return v;
}
} // namespace

// Fast prefill only (PrefillMath::Fast, 4 splits x up to 240-row waves).
// Each warp scores all 256 features of eight complete keys via FP8 QMMA,
// then computes 64 output features for all 16 heads with power-of-two V
// scale folding into P and online softmax rescaling.
extern "C" __global__ __launch_bounds__(128, 4) void dsa_mqa_top2048_qmma_kernel(
    const uint16_t* q, const unsigned* kq, const uint16_t* ks,
    const unsigned* vq, const uint16_t* vs, const int* indices, float* partials) {
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32, r = lane / 4, p = lane % 4;
    q += blockIdx.y * 4096;
    indices += blockIdx.y * 2048;
    partials += blockIdx.y * 16 * gridDim.x * PartialStride;
    __shared__ uint2 keys[32][34], values[32][34];
    __shared__ float qscale[16], vscale[32];
    __shared__ float4 logits[4][32];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int h = 4*warp + j;
        uint4 b = reinterpret_cast<const uint4*>(q)[h*32 + lane];
        float v[8];
        unsigned mx = 0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            unsigned x = reinterpret_cast<uint16_t*>(&b)[i];
            v[i] = bf16_to_f32_dev(x);
            mx = max(mx, x & 32767u);
        }
        float unit = fmaxf(bf16_to_f32_dev(__reduce_max_sync(0xffffffffu, mx)) / 448.f, 1e-20f);
        if (!lane) qscale[h] = unit * 0.09016844005556021f; // 0.0625 * LOG2E
        float inv;
        asm("rcp.approx.ftz.f32 %0,%1;" : "=f"(inv) : "f"(unit));
        #pragma unroll
        for (int i = 0; i < 8; ++i) v[i] *= inv;
        keys[h][lane] = make_uint2(mqa_pack4(v), mqa_pack4(v+4));
    }
    __syncthreads();
    uint4 query[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i)
        query[i] = load_matrix4(&keys[lane%16][i*4 + (lane/16)*2]);
    float qs0 = qscale[r], qs1 = qscale[r+8];
    float4 acc[8] = {};
    float maximum[2] = {-FLT_MAX, -FLT_MAX}, sum[2] = {}, prev = 1.f;
    int next = indices[blockIdx.x*32 + lane];
    for (int base = blockIdx.x*32; base < 2048; base += gridDim.x*32) {
        int pos = next;
        if (base + gridDim.x*32 < 2048) next = indices[base + gridDim.x*32 + lane];
        unsigned kk[8], vv[8];
        uint16_t sk[8], sv[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            unsigned row = __shfl_sync(0xffffffffu, pos, warp*8+i);
            unsigned d = row*32 + lane, scale = row*16 + lane/2;
            kk[i] = kq[d]; sk[i] = ks[scale];
            vv[i] = vq[d]; sv[i] = vs[scale];
        }
        __syncthreads();
        float unit = 0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int row = warp*8 + i;
            float kstep, vstep;
            keys[row][lane] = mqa_decode_fp8(kk[i], sk[i], kstep);
            if (lane == i) unit = kstep;
            int vrow = warp/2*16 + (i/2)*4 + (warp&1)*2 + (i&1);
            values[vrow][lane] = mqa_decode_fp8(vv[i], sv[i], vstep);
            if (!lane) vscale[row] = vstep;
        }
        __syncwarp();
        float4 dot = {};
        #pragma unroll
        for (int i = 0; i < 8; i += 2) {
            uint4 b = load_matrix4(&keys[warp*8 + lane%8][i*4 + lane/8*2]);
            index_qmma32(dot, query[i], make_uint2(b.x, b.y));
            index_qmma32(dot, query[i+1], make_uint2(b.z, b.w));
        }
        float lk = __shfl_sync(0xffffffffu, unit, p*2), rk = __shfl_sync(0xffffffffu, unit, p*2+1);
        logits[warp][lane] = make_float4(dot.x*(qs0*lk), dot.y*(qs0*rk), dot.z*(qs1*lk), dot.w*(qs1*rk));
        __syncthreads();
        float scores[2][8], alpha[2];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float4 a = logits[i][lane];
            scores[0][i*2] = a.x; scores[0][i*2+1] = a.y;
            scores[1][i*2] = a.z; scores[1][i*2+1] = a.w;
        }
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            float* s = scores[h];
            float m = maximum[h];
            #pragma unroll
            for (int j = 0; j < 8; ++j) m = fmaxf(m, s[j]);
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
            asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(alpha[h]) : "f"(maximum[h] - m));
            maximum[h] = m;
            float z = 0;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(s[j]) : "f"(s[j] - m));
                z += s[j];
            }
            z += __shfl_xor_sync(0xffffffffu, z, 2);
            z += __shfl_xor_sync(0xffffffffu, z, 1);
            sum[h] = sum[h]*alpha[h] + z;
        }
        unsigned top_bits = __reduce_max_sync(0xffffffffu, __float_as_uint(vscale[lane]));
        float inv = __uint_as_float(0x7f000000u - top_bits);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float scale = vscale[j/2*8 + 2*p + (j&1)] * (448.f * inv);
            scores[0][j] *= scale;
            scores[1][j] *= scale;
        }
        alpha[0] *= prev * inv;
        alpha[1] *= prev * inv;
        prev = __uint_as_float(top_bits);
        uint4 prob = make_uint4(mqa_pack4(scores[0]), mqa_pack4(scores[1]),
                                mqa_pack4(scores[0]+4), mqa_pack4(scores[1]+4));
        #pragma unroll
        for (int j = 0; j < 8; j += 2) {
            unsigned addr = __cvta_generic_to_shared(&values[lane][warp*8+j]);
            uint4 v;
            asm volatile("ldmatrix.sync.aligned.m16n16.x2.trans.shared.b8 {%0,%1,%2,%3}, [%4];"
                : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(addr) : "memory");
            #pragma unroll
            for (int u = 0; u < 2; ++u) {
                float4& z = acc[j+u];
                z.x *= alpha[0]; z.y *= alpha[0]; z.z *= alpha[1]; z.w *= alpha[1];
                index_qmma32(z, prob, u ? make_uint2(v.y, v.w) : make_uint2(v.x, v.z));
            }
        }
    }
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        float* dst = partials + (r + 8*h)*gridDim.x*PartialStride;
        if (!warp && !p) reinterpret_cast<float2*>(dst + gridDim.x*256)[blockIdx.x] =
            make_float2(maximum[h], sum[h]);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float4 v = acc[j];
            v.x *= prev/448.f; v.y *= prev/448.f; v.z *= prev/448.f; v.w *= prev/448.f;
            reinterpret_cast<float2*>(dst + blockIdx.x*256)[warp*32 + j*4 + p] =
                h ? make_float2(v.z, v.w) : make_float2(v.x, v.y);
        }
    }
}

extern "C" __global__ void dsa_mqa_merge4_kernel(const float* partials, uint16_t* out) {
    int head = blockIdx.y * 16 + blockIdx.x, lane = threadIdx.x % 32;
    const float* src = partials + head * 4 * PartialStride;
    auto stats = reinterpret_cast<const float2*>(src + 4 * 256);
    float2 ml = lane < 4 ? stats[lane] : make_float2(-INFINITY, 0.f);
    float weight = expf(ml.x - warp_max_all(ml.x));
    float sum = warp_sum_all(ml.y * weight);
    float2 num = {};
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float w = __shfl_sync(0xffffffffu, weight, i);
        float2 v = reinterpret_cast<const float2*>(src + i * 256)[threadIdx.x];
        num.x = fmaf(w, v.x, num.x);
        num.y = fmaf(w, v.y, num.y);
    }
    reinterpret_cast<uint32_t*>(out + head * 256)[threadIdx.x] =
        sum > 0 ? pack_bf16(num.x / sum, num.y / sum) : 0;
}

// ---------------------------------------------------------------------------
// Opus 5.6 SM120 Opt-in DSA Primitives:
// 1. dsa_block_sum_ones_bf16_kernel: all-ones 0x3f803f80u tensor-core block summation
// 2. dsa_mqa_merge_take128_kernel: lock-free atom.relaxed.cta.shared.exch.b128 split merge
// 3. dsa_mqa_top2048_qmma_opt_kernel: optimistic 1-pass softmax (WFRAC=13 + chk += p*0.f)
//    with cold exact fallback at end marked with .pragma "frequency 1"!
// ---------------------------------------------------------------------------

// Sums blocks of 64 BF16 keys [n_blocks, 64, 64] -> [n_blocks, 64] FP32 using
// all-ones 0x3f803f80u m16n8k16 BF16 tensor-core MMA (no shfl+fadd chains!).
extern "C" __global__ __launch_bounds__(256, 2) void dsa_block_sum_ones_bf16_kernel(
    const uint16_t* __restrict__ keys_bf16,
    float* __restrict__ sums_f32,
    int n_blocks) {
    int blk = blockIdx.x;
    if (blk >= n_blocks) return;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int g = lane >> 2;
    int p = lane & 3;
    const uint16_t* base = keys_bf16 + (size_t)blk * 4096;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    const uint64_t pol = sm120_evict_normal_policy();
    #pragma unroll
    for (int step = 0; step < 4; ++step) {
        int k0 = step * 16 + 2 * p;
        int k1 = k0 + 8;
        int d = wid * 8 + g;
        uint16_t x0, x1, y0, y1;
        asm volatile("ld.global.nc.L2::cache_hint.u16 %0, [%1], %2;"
                     : "=h"(x0) : "l"(base + (k0 + 0) * 64 + d), "l"(pol));
        asm volatile("ld.global.nc.L2::cache_hint.u16 %0, [%1], %2;"
                     : "=h"(x1) : "l"(base + (k0 + 1) * 64 + d), "l"(pol));
        asm volatile("ld.global.nc.L2::cache_hint.u16 %0, [%1], %2;"
                     : "=h"(y0) : "l"(base + (k1 + 0) * 64 + d), "l"(pol));
        asm volatile("ld.global.nc.L2::cache_hint.u16 %0, [%1], %2;"
                     : "=h"(y1) : "l"(base + (k1 + 1) * 64 + d), "l"(pol));
        uint32_t b0 = (uint32_t)x0 | ((uint32_t)x1 << 16);
        uint32_t b1 = (uint32_t)y0 | ((uint32_t)y1 << 16);
        sm120_mma_ones_f32_bf16(acc, b0, b1);
    }
    if (g == 0) {
        sums_f32[(size_t)blk * 64 + wid * 8 + 2 * p + 0] = acc[0];
        sums_f32[(size_t)blk * 64 + wid * 8 + 2 * p + 1] = acc[1];
    }
}

// Lock-free SMEM exch.b128 (take128) split-KV FP16 merge (separate m & v regs, -1 NaN sentinel).
// Supports splits in [1, 64] and both base-e (use_log2=0, split_attention) and base-2 (use_log2=1, qmma/qmma_opt).
extern "C" __global__ __launch_bounds__(128, 4) void dsa_mqa_merge_take128_kernel(
    const float* __restrict__ partials, int splits, int use_log2, uint16_t* __restrict__ out) {
    __shared__ __align__(16) uint4 s_acc[32];
    int head = blockIdx.y * 16 + blockIdx.x;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    if (tid < 32) s_acc[tid] = make_uint4(0u, 0u, 0u, 0u);
    __syncthreads();

    const float* src = partials + (size_t)head * splits * PartialStride;
    auto stats = reinterpret_cast<const float2*>(src + splits * 256);
    float2 mla = lane < splits ? stats[lane] : make_float2(-INFINITY, 0.f);
    float2 mlb = (lane + 32) < splits ? stats[lane + 32] : make_float2(-INFINITY, 0.f);
    float m_max = warp_max_all(fmaxf(mla.x, mlb.x));
    float scale_log = use_log2 ? 1.0f : 1.44269504f;
    float wa = (mla.x > -INFINITY) ? sm120_ex2_approx_ftz((mla.x - m_max) * scale_log) : 0.f;
    float wb = (mlb.x > -INFINITY) ? sm120_ex2_approx_ftz((mlb.x - m_max) * scale_log) : 0.f;
    float sum = warp_sum_all(mla.y * wa + mlb.y * wb);

    for (int s = wid; s < splits; s += 4) {
        float w = __shfl_sync(0xffffffffu, s < 32 ? wa : wb, s & 31);
        int chunk = (lane + wid) & 31;
        const float* sp = src + (size_t)s * 256 + chunk * 8;
        uint32_t pk[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            pk[j] = sm120_pack_f16x2(sp[2 * j] * w, sp[2 * j + 1] * w);
        }
        uint32_t addr = (uint32_t)__cvta_generic_to_shared(&s_acc[chunk]);
        bool done = false;
        while (__any_sync(0xffffffffu, !done)) {
            uint4 old = done ? make_uint4(~0u, 0u, 0u, 0u) : sm120_take128_exch(addr);
            bool ok = !done && (old.x != ~0u);
            uint4 next = make_uint4(
                sm120_add_f16x2_u32(old.x, pk[0]),
                sm120_add_f16x2_u32(old.y, pk[1]),
                sm120_add_f16x2_u32(old.z, pk[2]),
                sm120_add_f16x2_u32(old.w, pk[3]));
            sm120_release128_exch(addr, next, ok);
            if (ok) done = true;
        }
    }
    __syncthreads();
    if (tid < 32) {
        uint4 v = s_acc[tid];
        uint32_t words[4] = {v.x, v.y, v.z, v.w};
        float inv = (sum > 0.f) ? sm120_rcp_approx_ftz(sum) : 0.f;
        uint16_t* dst = out + (size_t)head * 256 + tid * 8;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float lo = f16_to_f32_dev((uint16_t)(words[j] & 0xffffu)) * inv;
            float hi = f16_to_f32_dev((uint16_t)(words[j] >> 16)) * inv;
            reinterpret_cast<uint32_t*>(dst)[j] = pack_bf16(lo, hi);
        }
    }
}

// Optimistic 1-pass softmax QMMA top-2048 split attention (WFRAC=13 + chk += p*0.f,
// cold exact online-softmax fallback at end with .pragma "frequency 1").
extern "C" __global__ __launch_bounds__(128, 4) void dsa_mqa_top2048_qmma_opt_kernel(
    const uint16_t* q, const unsigned* kq, const uint16_t* ks,
    const unsigned* vq, const uint16_t* vs, const int* indices, float* partials) {
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32, r = lane / 4, p = lane % 4;
    q += blockIdx.y * 4096;
    indices += blockIdx.y * 2048;
    partials += blockIdx.y * 16 * gridDim.x * PartialStride;
    __shared__ uint2 keys[32][34], values[32][34];
    __shared__ float qscale[16], vscale[32];
    __shared__ float4 logits[4][32];
    __shared__ unsigned s_bad;
    if (threadIdx.x == 0) s_bad = 0u;

    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int h = 4*warp + j;
        uint4 b = reinterpret_cast<const uint4*>(q)[h*32 + lane];
        float v[8];
        unsigned mx = 0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            unsigned x = reinterpret_cast<uint16_t*>(&b)[i];
            v[i] = bf16_to_f32_dev(x);
            mx = max(mx, x & 32767u);
        }
        float unit = fmaxf(bf16_to_f32_dev(__reduce_max_sync(0xffffffffu, mx)) / 448.f, 1e-20f);
        if (!lane) qscale[h] = unit * 0.09016844005556021f;
        float inv = sm120_rcp_approx_ftz(unit);
        #pragma unroll
        for (int i = 0; i < 8; ++i) v[i] *= inv;
        keys[h][lane] = make_uint2(mqa_pack4(v), mqa_pack4(v+4));
    }
    __syncthreads();

    const uint64_t pol_kv = sm120_evict_normal_policy();
    const uint32_t rt_zero = (uint32_t)(gridDim.x == 0);
    uint4 query[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        uint4 qm = load_matrix4(&keys[lane%16][i*4 + (lane/16)*2]);
        query[i] = make_uint4(qm.x ^ rt_zero, qm.y ^ rt_zero, qm.z ^ rt_zero, qm.w ^ rt_zero);
    }
    const float qs0 = qscale[r], qs1 = qscale[r+8];
    const uint32_t base0_u = sm120_opq(blockIdx.x * 32u);
    const uint32_t gstep_u = sm120_opq(gridDim.x * 32u);
    const float opt_bias = 0.0f;
    const float ws_mul = (float)(1u << (int)SM120_WFRAC);
    float4 acc[8] = {};
    uint32_t wsum0 = 0u, wsum1 = 0u;
    float chk = 0.0f;
    float prev_v = 1.0f;
    int next = indices[base0_u + lane];

    for (int base = (int)base0_u; base < 2048; base += (int)gstep_u) {
        int pos = next;
        if (base + (int)gstep_u < 2048) next = indices[base + (int)gstep_u + lane];
        unsigned kk[8], vv[8];
        uint16_t sk[8], sv[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            unsigned row = __shfl_sync(0xffffffffu, pos, warp*8+i);
            unsigned d = row*32 + lane, scale = row*16 + lane/2;
            asm("ld.global.nc.L2::cache_hint.u32 %0, [%1], %2;"
                : "=r"(kk[i]) : "l"(kq + d), "l"(pol_kv));
            asm("ld.global.nc.L2::cache_hint.u16 %0, [%1], %2;"
                : "=h"(sk[i]) : "l"(ks + scale), "l"(pol_kv));
            asm("ld.global.nc.L2::cache_hint.u32 %0, [%1], %2;"
                : "=r"(vv[i]) : "l"(vq + d), "l"(pol_kv));
            asm("ld.global.nc.L2::cache_hint.u16 %0, [%1], %2;"
                : "=h"(sv[i]) : "l"(vs + scale), "l"(pol_kv));
        }
        __syncthreads();
        float unit = 0.f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int row = warp*8 + i;
            float kstep, vstep;
            keys[row][lane] = mqa_decode_fp8(kk[i], sk[i], kstep);
            if (lane == i) unit = kstep;
            int vrow = warp/2*16 + (i/2)*4 + (warp&1)*2 + (i&1);
            values[vrow][lane] = mqa_decode_fp8(vv[i], sv[i], vstep);
            if (!lane) vscale[row] = vstep;
        }
        __syncwarp();
        float4 dot = {};
        #pragma unroll
        for (int i = 0; i < 8; i += 2) {
            uint4 b = load_matrix4(&keys[warp*8 + lane%8][i*4 + lane/8*2]);
            index_qmma32(dot, query[i], make_uint2(b.x, b.y));
            index_qmma32(dot, query[i+1], make_uint2(b.z, b.w));
        }
        float lk = __shfl_sync(0xffffffffu, unit, p*2), rk = __shfl_sync(0xffffffffu, unit, p*2+1);
        logits[warp][lane] = make_float4(dot.x*(qs0*lk), dot.y*(qs0*rk), dot.z*(qs1*lk), dot.w*(qs1*rk));
        __syncthreads();

        float scores[2][8];
        float rl0 = 0.f, rl1 = 0.f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float4 a = logits[i][lane];
            float p0 = sm120_ex2_approx_ftz(a.x - opt_bias);
            float p1 = sm120_ex2_approx_ftz(a.y - opt_bias);
            float p2 = sm120_ex2_approx_ftz(a.z - opt_bias);
            float p3 = sm120_ex2_approx_ftz(a.w - opt_bias);
            // Guard BOTH NaN/Inf (p*0.f) AND FP8 E4M3 saturation (p > 1.0 => p*448 > 448!).
            chk = fmaf(p0, 0.f, fmaf(p1, 0.f, fmaf(p2, 0.f, fmaf(p3, 0.f, chk))));
            chk += fmaxf(p0 - 1.f, 0.f) + fmaxf(p1 - 1.f, 0.f)
                 + fmaxf(p2 - 1.f, 0.f) + fmaxf(p3 - 1.f, 0.f);
            scores[0][i*2] = p0; scores[0][i*2+1] = p1;
            scores[1][i*2] = p2; scores[1][i*2+1] = p3;
            rl0 += p0 + p1;
            rl1 += p2 + p3;
        }
        wsum0 += (uint32_t)__float2uint_rn(fminf(rl0 * ws_mul, SM120_WCLAMP));
        wsum1 += (uint32_t)__float2uint_rn(fminf(rl1 * ws_mul, SM120_WCLAMP));

        unsigned top_bits = __reduce_max_sync(0xffffffffu, __float_as_uint(vscale[lane]));
        float inv = __uint_as_float(0x7f000000u - top_bits);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float scale = vscale[j/2*8 + 2*p + (j&1)] * (448.f * inv);
            scores[0][j] *= scale;
            scores[1][j] *= scale;
        }
        float alpha = prev_v * inv;
        prev_v = __uint_as_float(top_bits);
        uint4 prob = make_uint4(mqa_pack4(scores[0]), mqa_pack4(scores[1]),
                                mqa_pack4(scores[0]+4), mqa_pack4(scores[1]+4));
        #pragma unroll
        for (int j = 0; j < 8; j += 2) {
            unsigned addr = __cvta_generic_to_shared(&values[lane][warp*8+j]);
            uint4 v;
            asm volatile("ldmatrix.sync.aligned.m16n16.x2.trans.shared.b8 {%0,%1,%2,%3}, [%4];"
                : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(addr) : "memory");
            #pragma unroll
            for (int u = 0; u < 2; ++u) {
                float4& z = acc[j+u];
                z.x *= alpha; z.y *= alpha; z.z *= alpha; z.w *= alpha;
                index_qmma32(z, prob, u ? make_uint2(v.y, v.w) : make_uint2(v.x, v.z));
            }
        }
    }

    #pragma unroll
    for (int off = 2; off >= 1; off >>= 1) {
        wsum0 += __shfl_xor_sync(0xffffffffu, wsum0, off);
        wsum1 += __shfl_xor_sync(0xffffffffu, wsum1, off);
    }
    const bool row_bad = (chk != 0.0f) || isnan(chk)
        || (wsum0 < SM120_WMIN) || (wsum0 >= SM120_WMAX)
        || (wsum1 < SM120_WMIN) || (wsum1 >= SM120_WMAX);
    if (__any_sync(0xffffffffu, row_bad)) {
        if (lane == 0) atomicOr(&s_bad, 1u);
    }
    __syncthreads();

    if (s_bad == 0u) {
        const uint32_t post_tid = sm120_relane();
        const uint32_t post_warp = post_tid >> 5;
        const uint32_t post_lane = post_tid & 31u;
        const uint32_t post_r = post_lane >> 2;
        const uint32_t post_p = post_lane & 3u;
        const float sum_inv = 1.0f / ws_mul;
        float wsums[2] = {(float)wsum0 * sum_inv, (float)wsum1 * sum_inv};
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            float* dst = partials + (post_r + 8*h)*gridDim.x*PartialStride;
            if (!post_warp && !post_p) {
                reinterpret_cast<float2*>(dst + gridDim.x*256)[blockIdx.x] =
                    make_float2(opt_bias, wsums[h]);
            }
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float4 v = acc[j];
                v.x *= prev_v/448.f; v.y *= prev_v/448.f; v.z *= prev_v/448.f; v.w *= prev_v/448.f;
                reinterpret_cast<float2*>(dst + blockIdx.x*256)[post_warp*32 + j*4 + post_p] =
                    h ? make_float2(v.z, v.w) : make_float2(v.x, v.y);
            }
        }
        return;
    }

    // ---- Cold exact online-softmax fallback (.pragma "frequency 1") ----
    SM120_COLD_BLOCK
    float4 facc[8] = {};
    float maximum[2] = {-FLT_MAX, -FLT_MAX}, sum[2] = {}, prev = 1.f;
    for (int base = (int)base0_u; base < 2048; base += (int)gstep_u) {
        int pos = indices[base + lane];
        unsigned kk[8], vv[8];
        uint16_t sk[8], sv[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            unsigned row = __shfl_sync(0xffffffffu, pos, warp*8+i);
            unsigned d = row*32 + lane, scale = row*16 + lane/2;
            kk[i] = kq[d]; sk[i] = ks[scale];
            vv[i] = vq[d]; sv[i] = vs[scale];
        }
        __syncthreads();
        float unit = 0.f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int row = warp*8 + i;
            float kstep, vstep;
            keys[row][lane] = mqa_decode_fp8(kk[i], sk[i], kstep);
            if (lane == i) unit = kstep;
            int vrow = warp/2*16 + (i/2)*4 + (warp&1)*2 + (i&1);
            values[vrow][lane] = mqa_decode_fp8(vv[i], sv[i], vstep);
            if (!lane) vscale[row] = vstep;
        }
        __syncwarp();
        float4 dot = {};
        #pragma unroll
        for (int i = 0; i < 8; i += 2) {
            uint4 b = load_matrix4(&keys[warp*8 + lane%8][i*4 + lane/8*2]);
            index_qmma32(dot, query[i], make_uint2(b.x, b.y));
            index_qmma32(dot, query[i+1], make_uint2(b.z, b.w));
        }
        float lk = __shfl_sync(0xffffffffu, unit, p*2), rk = __shfl_sync(0xffffffffu, unit, p*2+1);
        logits[warp][lane] = make_float4(dot.x*(qs0*lk), dot.y*(qs0*rk), dot.z*(qs1*lk), dot.w*(qs1*rk));
        __syncthreads();
        float scores[2][8], alpha[2];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float4 a = logits[i][lane];
            scores[0][i*2] = a.x; scores[0][i*2+1] = a.y;
            scores[1][i*2] = a.z; scores[1][i*2+1] = a.w;
        }
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            float* s = scores[h];
            float m = maximum[h];
            #pragma unroll
            for (int j = 0; j < 8; ++j) m = fmaxf(m, s[j]);
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
            alpha[h] = sm120_ex2_approx_ftz(maximum[h] - m);
            maximum[h] = m;
            float z = 0.f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                s[j] = sm120_ex2_approx_ftz(s[j] - m);
                z += s[j];
            }
            z += __shfl_xor_sync(0xffffffffu, z, 2);
            z += __shfl_xor_sync(0xffffffffu, z, 1);
            sum[h] = sum[h]*alpha[h] + z;
        }
        unsigned top_bits = __reduce_max_sync(0xffffffffu, __float_as_uint(vscale[lane]));
        float inv = __uint_as_float(0x7f000000u - top_bits);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float scale = vscale[j/2*8 + 2*p + (j&1)] * (448.f * inv);
            scores[0][j] *= scale;
            scores[1][j] *= scale;
        }
        alpha[0] *= prev * inv;
        alpha[1] *= prev * inv;
        prev = __uint_as_float(top_bits);
        uint4 prob = make_uint4(mqa_pack4(scores[0]), mqa_pack4(scores[1]),
                                mqa_pack4(scores[0]+4), mqa_pack4(scores[1]+4));
        #pragma unroll
        for (int j = 0; j < 8; j += 2) {
            unsigned addr = __cvta_generic_to_shared(&values[lane][warp*8+j]);
            uint4 v;
            asm volatile("ldmatrix.sync.aligned.m16n16.x2.trans.shared.b8 {%0,%1,%2,%3}, [%4];"
                : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(addr) : "memory");
            #pragma unroll
            for (int u = 0; u < 2; ++u) {
                float4& z = facc[j+u];
                z.x *= alpha[0]; z.y *= alpha[0]; z.z *= alpha[1]; z.w *= alpha[1];
                index_qmma32(z, prob, u ? make_uint2(v.y, v.w) : make_uint2(v.x, v.z));
            }
        }
    }
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        float* dst = partials + (r + 8*h)*gridDim.x*PartialStride;
        if (!warp && !p) reinterpret_cast<float2*>(dst + gridDim.x*256)[blockIdx.x] =
            make_float2(maximum[h], sum[h]);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float4 v = facc[j];
            v.x *= prev/448.f; v.y *= prev/448.f; v.z *= prev/448.f; v.w *= prev/448.f;
            reinterpret_cast<float2*>(dst + blockIdx.x*256)[warp*32 + j*4 + p] =
                h ? make_float2(v.z, v.w) : make_float2(v.x, v.y);
        }
    }
}

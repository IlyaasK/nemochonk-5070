// DSA: NVFP4 KV cache append, FP8 indexer K append, indexer scores, top-2048, MQA attention.
#include "common.cuh"
#include <float.h>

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
// DSA indexer K append FP8:
// LayerNorm(eps=1e-6) over first 128 dims of kw [rows,132] BF16 -> amax/448 -> FP8 E4M3FN.
// k_fp8: [capacity, 128] u8; k_scale: [capacity] F32; k_norm_w/b [128] BF16.
// ---------------------------------------------------------------------------
// Cache row layout: 128 FP8 bytes + 4-byte F32 scale = 132 B/token/layer.
extern "C" __global__ void dsa_indexer_k_append_fp8_kernel(
    const uint16_t* __restrict__ kw,        // [rows, 132] BF16
    const uint16_t* __restrict__ k_norm_w,  // [128] BF16
    const uint16_t* __restrict__ k_norm_b,  // [128] BF16
    uint8_t* __restrict__ k_cache,          // [capacity, 132] bytes
    int pos0, int rows) {
    int row = blockIdx.x;
    if (row >= rows) return;
    int lane = threadIdx.x & 31;
    int pos = pos0 + row;
    const uint16_t* src = kw + (size_t)row * 132;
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

// ---------------------------------------------------------------------------
// Each cache row is 33 aligned words. A warp reads the 32 data words
// coalesced, converting E4M3 pairs exactly before reusing them across heads.
// ---------------------------------------------------------------------------
__device__ __forceinline__ float2 unpack_bf16(uint32_t pair) {
    return make_float2(__uint_as_float(pair << 16), __uint_as_float(pair & 0xffff0000u));
}

__device__ __forceinline__ float2 unpack_fp8(uint16_t pair) {
    uint32_t bits;
    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(bits) : "h"(pair));
    return unpack_bf16(bits);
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

// Eight warps cover 32 keys. Each warp retains four decoded keys and
// their scales across all query rows. The score stride can include padding.
extern "C" __global__ void dsa_indexer_scores_fp8_batched_kernel(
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

template<int Threads>
__device__ __forceinline__ void select_topk(
    const float* __restrict__ scores,
    int n_keys, int topk, int32_t* __restrict__ out_indices) {
    if (n_keys <= topk || topk <= 0) return;
    constexpr int Items = 16, Warps = Threads / 32, Bins = 2048 / Threads;
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    __shared__ int hist[2048];
    __shared__ int totals[Warps], ties[Warps];
    __shared__ uint32_t chosen;
    __shared__ int residual;
    uint32_t prefix = 0, mask = 0;
    int rank = topk;
    // Bits 31:21, 20:10, 10:0. The overlap in the last digit is
    // constant in the surviving prefix, so the last pass refines 10 bits.
    for (int shift = 21; ; shift = max(0, shift - 11)) {
        #pragma unroll
        for (int i = 0; i < Bins; ++i) hist[tid + i * Threads] = 0;
        __syncthreads();
        int base = 0;
        // A batched score row can start between float4 boundaries.
        int vector_end = ((uintptr_t)scores & 15) == 0 ? n_keys : 0;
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
                        atomicAdd(&hist[(key >> shift) & 2047], 1);
                }
            }
        }
        for (int j = base + tid; j < n_keys; j += Threads) {
            uint32_t key = float_to_ordered_u32(scores[j]);
            if ((key & mask) == prefix)
                atomicAdd(&hist[(key >> shift) & 2047], 1);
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
                }
                r -= digits[i];
            }
        }
        __syncthreads();
        prefix = chosen;
        rank = residual;
        if (shift == 0) break;
        mask |= 2047u << shift;
    }

    // rank is now the exact number of ties needed. Compact two separate
    // sequences in input order, taking the smallest indices at the cutoff.
    int next = 0, next_tie = topk - rank;
    constexpr int Batch = 12;
    for (int base = 0; base < n_keys; base += Threads * Batch) {
        int start = base + warp * Batch * 32 + lane;
        uint32_t gt[Batch], eq[Batch];
        int ng = 0, ne = 0;
        #pragma unroll
        for (int i = 0; i < Batch; ++i) {
            int j = start + i * 32;
            uint32_t key = float_to_ordered_u32(scores[min(j, n_keys - 1)]);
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
            if (gt[i] & bit) out_indices[dst + __popc(gt[i] & (bit - 1))] = j;
            int t = tie + __popc(eq[i] & (bit - 1));
            if ((eq[i] & bit) && t < topk) out_indices[t] = j;
            dst += __popc(gt[i]);
            tie += __popc(eq[i]);
        }
    }
}

extern "C" __global__ void dsa_indexer_topk2048_kernel(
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
extern "C" __global__ void dsa_indexer_topk2048_batched_kernel(
    const float* __restrict__ scores_base, int stride, int pos0, int queries,
    int topk, int32_t* __restrict__ out_indices_base) {
    int t = blockIdx.x;
    if (t >= queries || pos0 + t < topk) return;
    select_topk<1024>(scores_base + (size_t)t * stride, pos0 + t + 1, topk,
                      out_indices_base + (size_t)t * topk);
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

// One CTA per split. Warp h loads key h of each tile for all heads, then
// computes head h. Stride tiles by gridDim.x so the splits differ by at
// most one tile. Scratch per head: [splits,256] numerator, [splits,2] m,l.
extern "C" __global__ void dsa_mqa_split_kernel(
    const uint16_t* __restrict__ q,
    const uint8_t* __restrict__ k_q,
    const uint16_t* __restrict__ k_s,
    const uint8_t* __restrict__ v_q,
    const uint16_t* __restrict__ v_s,
    const int32_t* __restrict__ indices,
    int n_attend, float* __restrict__ partials) {
    constexpr int Tile = 16;
    __shared__ float4 keys[Tile][2][32], values[Tile][2][32];
    __shared__ int valid[Tile];
    int head = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row_head = blockIdx.y * 16 + head;
    if (indices) indices += blockIdx.y * n_attend;
    float query[8];
    load_query(q + row_head * 256 + lane * 8, query);
    Attention state;
    for (int base = blockIdx.x * Tile; base < n_attend; base += gridDim.x * Tile) {
        int a = base + head;
        int pos = a < n_attend ? (indices ? indices[a] : a) : -1;
        float k[8] = {}, v[8] = {};
        if (pos >= 0) {
            int d = pos * 32 + lane;
            unpack_nvfp4(reinterpret_cast<const uint32_t*>(k_q)[d], k_s[d / 2], k);
            unpack_nvfp4(reinterpret_cast<const uint32_t*>(v_q)[d], v_s[d / 2], v);
        }
        __syncthreads();
        if (lane == 0) valid[head] = pos >= 0;
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            int j = 4 * i;
            keys[head][i][lane] = make_float4(k[j], k[j + 1], k[j + 2], k[j + 3]);
            values[head][i][lane] = make_float4(v[j], v[j + 1], v[j + 2], v[j + 3]);
        }
        __syncthreads();
        float dots[Tile];
        #pragma unroll
        for (int t = 0; t < Tile; ++t) {
            float4 a = keys[t][0][lane], b = keys[t][1][lane];
            float key[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
            dots[t] = dot8(query, key);
        }
        float score = tile_score<Tile>(dots);
        float p = state.update<Tile>(valid[lane / 2] ? score : -INFINITY);
        #pragma unroll 4
        for (int t = 0; t < Tile; ++t) {
            float4 a = values[t][0][lane], b = values[t][1][lane];
            float value[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
            state.add(__shfl_sync(0xffffffffu, p, 2 * t), value);
        }
    }
    float* dst = partials + row_head * gridDim.x * PartialStride;
    if (lane == 0)
        reinterpret_cast<float2*>(dst + gridDim.x * 256)[blockIdx.x] =
            make_float2(state.maximum, state.sum);
    float4* num = reinterpret_cast<float4*>(dst + blockIdx.x * 256 + lane * 8);
    num[0] = make_float4(state.acc[0], state.acc[1], state.acc[2], state.acc[3]);
    num[1] = make_float4(state.acc[4], state.acc[5], state.acc[6], state.acc[7]);
}

// Four heads per warp amortize the shared K/V reads. Four warps stage
// eight cache rows; each lane holds one (token, head) softmax score.

extern "C" __global__ void dsa_mqa_attn_nvfp4_batched_split_kernel(
    const uint16_t* q, const uint8_t* k_q, const uint16_t* k_s,
    const uint8_t* v_q, const uint16_t* v_s, const int32_t* topk_base,
    int pos0, float* partials) {
    int n = pos0 + blockIdx.y + 1;
    const int32_t* indices = n > 2048 ? topk_base + blockIdx.y * 2048 : nullptr;
    constexpr int H = 4, Tile = 8, Warps = 16 / H;
    __shared__ float4 keys[Tile][2][32], values[Tile][2][32];
    __shared__ int valid[Tile];
    int warp = threadIdx.x / 32, lane = threadIdx.x & 31;
    int first_head = blockIdx.y * 16 + warp * H;
    float query[H][8];
    float acc[H][8] = {};
    float prev = -FLT_MAX, denom = 0;
    #pragma unroll
    for (int h = 0; h < H; ++h)
        load_query(q + (first_head + h) * 256 + lane * 8, query[h]);
    int count = min(n, 2048);
    int start = blockIdx.x * Tile, step = gridDim.x * Tile;
    // Fetch the indices for sixteen tiles ahead of the dependent KV loads.
    int positions = 0;
    for (int base = start, iter = 0; base < count; base += step, ++iter) {
        if ((iter & 15) == 0) {
            int j = base + (lane / 2) * step + warp + (lane % 2) * Warps;
            positions = j < count ? (indices ? indices[j] : j) : -1;
        }
        uint32_t pk[Tile / Warps], pv[Tile / Warps];
        uint16_t sk[Tile / Warps], sv[Tile / Warps];
        bool ok[Tile / Warps];
        #pragma unroll
        for (int i = 0; i < Tile / Warps; ++i) {
            int pos = __shfl_sync(0xffffffffu, positions, (iter & 15) * 2 + i);
            ok[i] = pos >= 0;
            int d = max(0, pos) * 32 + lane;
            pk[i] = reinterpret_cast<const uint32_t*>(k_q)[d];
            sk[i] = k_s[d / 2];
            pv[i] = reinterpret_cast<const uint32_t*>(v_q)[d];
            sv[i] = v_s[d / 2];
        }
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < Tile / Warps; ++i) {
            int t = warp + i * Warps;
            if (!lane) valid[t] = ok[i];
            float key[8], val[8];
            unpack_nvfp4(pk[i], sk[i], key);
            unpack_nvfp4(pv[i], sv[i], val);
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                int d = 4 * j;
                keys[t][j][lane] = make_float4(key[d], key[d+1], key[d+2], key[d+3]);
                values[t][j][lane] = make_float4(val[d], val[d+1], val[d+2], val[d+3]);
            }
        }
        __syncthreads();
        float dots[H][Tile];
        #pragma unroll
        for (int t = 0; t < Tile; ++t) {
            float4 a = keys[t][0][lane], b = keys[t][1][lane];
            float key[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
            #pragma unroll
            for (int h = 0; h < H; ++h) dots[h][t] = dot8(query[h], key);
        }
        // One score per lane. The final two butterfly steps select a head
        // instead of replicating the sum four times.
        #pragma unroll
        for (int n = Tile / 2; n; n /= 2) {
            #pragma unroll
            for (int h = 0; h < H; ++h) {
                #pragma unroll
                for (int i = 0; i < n; ++i)
                    dots[h][i] = reduce_pair(dots[h][i], dots[h][i+n], n * H);
            }
        }
        float score = reduce_pair(reduce_pair(dots[0][0], dots[2][0], 2),
                                  reduce_pair(dots[1][0], dots[3][0], 2), 1);
        score = valid[lane / H] ? score * 0.0625f : -INFINITY;
        float next = fmaxf(score, prev);
        #pragma unroll
        for (int bit = 16; bit >= H; bit /= 2)
            next = fmaxf(next, __shfl_xor_sync(0xffffffffu, next, bit));
        float p = expf(score - next);
        float alpha = expf(prev - next), sum = p;
        #pragma unroll
        for (int bit = 16; bit >= H; bit /= 2)
            sum += __shfl_xor_sync(0xffffffffu, sum, bit);
        prev = next;
        denom = denom * alpha + sum;
        #pragma unroll
        for (int h = 0; h < H; ++h) {
            float a = __shfl_sync(0xffffffffu, alpha, h);
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc[h][i] *= a;
        }
        #pragma unroll
        for (int t = 0; t < Tile; ++t) {
            float4 a = values[t][0][lane], b = values[t][1][lane];
            float value[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
            #pragma unroll
            for (int h = 0; h < H; ++h) {
                float w = __shfl_sync(0xffffffffu, p, t * H + h);
                #pragma unroll
                for (int i = 0; i < 8; ++i) acc[h][i] = fmaf(w, value[i], acc[h][i]);
            }
        }
    }
    #pragma unroll
    for (int h = 0; h < H; ++h) {
        float* dst = partials + (first_head + h) * gridDim.x * PartialStride;
        if (lane == h) reinterpret_cast<float2*>(dst + gridDim.x * 256)[blockIdx.x] =
            make_float2(prev, denom);
        float4* num = reinterpret_cast<float4*>(dst + blockIdx.x * 256 + lane * 8);
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            auto x = acc[h] + 4 * i;
            num[i] = make_float4(x[0], x[1], x[2], x[3]);
        }
    }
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

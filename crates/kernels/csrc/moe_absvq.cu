// MoE router top-10, activation H_256, AbsVQ/MXFP4 W1 + clamped_relu2 + H_256, W2 accumulation.
#include "common.cuh"

// ---------------------------------------------------------------------------
// Router top-10 (gate [512, 3072] BF16 -> F32 logits -> sigmoid + bias -> top10)
// One block (256 threads = 8 warps) per token. Deterministic tie break: lowest idx.
// ---------------------------------------------------------------------------
extern "C" __global__ void moe_router_top10_kernel(
    const uint16_t* __restrict__ gate_w,        // [512, 3072] BF16
    const float* __restrict__ router_biases,    // [512] F32 (nullable)
    const uint16_t* __restrict__ x_sc,          // [M, 3072] BF16
    int32_t* __restrict__ out_ids,              // [M, 10]
    float* __restrict__ out_weights,            // [M, 10]
    uint32_t* __restrict__ hit_counters,        // [28, 512] u32 (nullable)
    int M, int layer, float routed_scale) {
    int m = blockIdx.x;
    if (m >= M) return;
    constexpr int N = 512, K = 3072, TOPK = 10;
    __shared__ uint16_t sx[K];
    __shared__ float s_val[N];
    __shared__ float s_key[N];
    __shared__ uint8_t used[N];

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    for (int i = tid; i < K; i += 256) {
        sx[i] = x_sc[(size_t)m * K + i];
    }
    __syncthreads();

    for (int e = warp; e < N; e += 8) {
        const uint16_t* wrow = gate_w + (size_t)e * K;
        float dot = 0.0f;
        for (int k0 = lane * 8; k0 < K; k0 += 256) {
            uint4 wv = *reinterpret_cast<const uint4*>(wrow + k0);
            const uint16_t* wb = reinterpret_cast<const uint16_t*>(&wv);
            float s = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                s = fmaf(bf16_to_f32_dev(wb[j]), bf16_to_f32_dev(sx[k0 + j]), s);
            }
            dot += s;
        }
        dot = warp_sum(dot);
        if (lane == 0) {
            float logit = dot;
            float sig = sigmoid_dev(logit);
            float bias = router_biases ? router_biases[e] : 0.0f;
            s_val[e] = sig;
            s_key[e] = sig + bias;
        }
    }
    for (int i = tid; i < N; i += 256) used[i] = 0;
    __syncthreads();

    if (tid == 0) {
        int32_t ids[TOPK];
        float top_s[TOPK];
        float sum = 0.0f;
        for (int t = 0; t < TOPK; ++t) {
            int best_idx = -1;
            float best_key = -INFINITY;
            for (int e = 0; e < N; ++e) {
                if (used[e]) continue;
                float k = s_key[e];
                if (best_idx < 0 || k > best_key || (k == best_key && e < best_idx)) {
                    best_key = k;
                    best_idx = e;
                }
            }
            used[best_idx] = 1;
            ids[t] = best_idx;
            top_s[t] = s_val[best_idx];
            sum += top_s[t];
        }
        int32_t* id_out = out_ids + (size_t)m * TOPK;
        float* w_out = out_weights + (size_t)m * TOPK;
        for (int t = 0; t < TOPK; ++t) {
            id_out[t] = ids[t];
            w_out[t] = (sum != 0.0f) ? (routed_scale * top_s[t] / sum) : 0.0f;
            if (hit_counters && layer >= 0) {
                atomicAdd(&hit_counters[(size_t)layer * N + ids[t]], 1u);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// H_256 pre-transform: BF16 [rows, dim] -> F32 [rows, dim] (dim multiple of 256).
// ---------------------------------------------------------------------------
extern "C" __global__ void fwht_256_vec_kernel(const uint16_t* __restrict__ x_bf16,
                                               float* __restrict__ out_f32,
                                               int rows, int dim) {
    int chunks_per_row = dim / 256;
    int idx = blockIdx.x;
    int row = idx / chunks_per_row;
    int chunk = idx - row * chunks_per_row;
    if (row >= rows) return;
    int lane = threadIdx.x & 31;
    const uint16_t* src = x_bf16 + (size_t)row * dim + chunk * 256 + lane * 8;
    float r[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) r[j] = bf16_to_f32_dev(src[j]);
    warp_fwht_256(r, lane);
    float* dst = out_f32 + (size_t)row * dim + chunk * 256 + lane * 8;
    #pragma unroll
    for (int j = 0; j < 8; ++j) dst[j] = r[j];
}

// ---------------------------------------------------------------------------
// W1: each warp owns 32 consecutive rows. Lane l keeps the same eight
// activation columns of all three chunks in registers across those rows.
// ---------------------------------------------------------------------------
__device__ __forceinline__ float half_scale(const uint8_t* p) {
    uint16_t bits = __ldg(reinterpret_cast<const uint16_t*>(p));
    float x;
    asm("cvt.f32.f16 %0, %1;" : "=f"(x) : "h"(bits));
    return x;
}

__device__ __forceinline__ float moe_round_bf16(float x) {
    uint16_t b;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(b) : "f"(x));
    return bf16_to_f32_dev(b);
}

// Same two rounding points as clamped_relu2_dev, using native BF16 conversion.
__device__ __forceinline__ float moe_activate(float x) {
    float t = fminf(fmaxf(x / 16.f, -10.f), 10.f);
    float r = fmaxf(moe_round_bf16(16.f * tanhf(t)), 0.f);
    return moe_round_bf16(r * r);
}

__device__ __forceinline__ float hadamard_step(float x, int mask) {
    float other = __shfl_xor_sync(0xffffffffu, x, mask);
    return (threadIdx.x & mask) ? other - x : x + other;
}

// Run the nonlinearity once per thread. After strides 1..16, transpose
// eight groups of 32 into 32 groups of eight for the remaining strides.
__device__ __forceinline__ void w1_finish(float* dots, float* out) {
    __shared__ float tmp[8][36];
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    __syncwarp();
    float x = moe_activate(dots[threadIdx.x]);
    #pragma unroll
    for (int d = 1; d < 32; d *= 2) x = hadamard_step(x, d);
    tmp[warp][lane] = x;
    __syncthreads();
    int hi = lane % 8, lo = threadIdx.x / 8;
    x = tmp[hi][lo];
    #pragma unroll
    for (int d = 1; d < 8; d *= 2) x = hadamard_step(x, d);
    out[hi * 32 + lo] = x * 0.0625f;
}

__device__ __forceinline__ float dot4(float4 w, float4 x) {
    return fmaf(w.w, x.w, fmaf(w.z, x.z, fmaf(w.y, x.y, w.x * x.x)));
}

__device__ __forceinline__ float with_sign(float x, unsigned signs, int bit) {
    return __uint_as_float(__float_as_uint(x) ^ ((signs << (31 - bit)) & 0x80000000u));
}

__device__ __forceinline__ float4 signed_four(float4 x, unsigned signs) {
    return make_float4(with_sign(x.x, signs, 0), with_sign(x.y, signs, 1),
                       with_sign(x.z, signs, 2), with_sign(x.w, signs, 3));
}

// All u8/64 centroids have at most eight significant bits, so packing
// each adjacent pair into one BF16x2 word loses no precision.
__device__ __forceinline__ uint32_t packed_pair(float a, float b) {
    return (__float_as_uint(a) >> 16) | (__float_as_uint(b) & 0xffff0000u);
}

__device__ __forceinline__ float4 unpack_four(uint32_t lo, uint32_t hi) {
    return make_float4(__uint_as_float(lo << 16), __uint_as_float(lo & 0xffff0000u),
                       __uint_as_float(hi << 16), __uint_as_float(hi & 0xffff0000u));
}

__device__ __forceinline__ void load_eight(const float* p, float4& a, float4& b) {
    asm("ld.global.nc.v8.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
        : "=f"(a.x), "=f"(a.y), "=f"(a.z), "=f"(a.w),
          "=f"(b.x), "=f"(b.y), "=f"(b.z), "=f"(b.w) : "l"(p));
}

// Duplicate the low two sign bits into the sign positions of a BF16 pair.
__device__ __forceinline__ uint32_t apply_pair_signs(uint32_t v, uint32_t s) {
    return v ^ ((s * 0x40008000u) & 0x80008000u);
}

template<int D>
__device__ __forceinline__ void w1_absvq_chunk_block(const float* __restrict__ z_rot,
                                                     const uint8_t* __restrict__ record,
                                                     const uint8_t* __restrict__ cb,
                                                     float* __restrict__ out,
                                                     int chunk) {
    constexpr int STRIDE = (D == 4 ? 96 : 64);
    __shared__ __align__(16) uint2 table[256][D / 4];
    __shared__ float dots[256];
    int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    __shared__ float scale[3][256];
    float4 z[3][2];
    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        load_eight(z_rot + c * 256 + lane * 8, z[c][0], z[c][1]);
        scale[c][tid] = half_scale(record + 4096 * 3 * STRIDE + (chunk * 256 + tid) * 6 + 2 * c);
    }
    #pragma unroll
    for (int j = 0; j < D / 4; ++j) {
        const uint8_t* p = cb + tid * D + j * 4;
        table[tid][j] = make_uint2(packed_pair(p[0] / 64.f, p[1] / 64.f),
                                   packed_pair(p[2] / 64.f, p[3] / 64.f));
    }
    __syncthreads();

    #pragma unroll 8
    for (int i = 0; i < 32; ++i) {
        int local = warp * 32 + i;
        int row = chunk * 256 + local;
        float acc = 0;
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            const uint8_t* p = record + (row * 3 + c) * STRIDE;
            unsigned code = __ldg(reinterpret_cast<const uint16_t*>(p) + lane);
            unsigned signs = D == 4 ? __ldg(p + 64 + lane) : code >> 8;
            unsigned first = code & 255, second = D == 4 ? code >> 8 : first;
            uint2 a = table[first][0], b = table[second][D / 4 - 1];
            float4 lo = unpack_four(apply_pair_signs(a.x, signs),
                                    apply_pair_signs(a.y, signs >> 2));
            float4 hi = unpack_four(apply_pair_signs(b.x, signs >> 4),
                                    apply_pair_signs(b.y, signs >> 6));
            float dot = dot4(lo, z[c][0]) + dot4(hi, z[c][1]);
            acc = fmaf(dot, scale[c][local], acc);
        }
        float y = warp_sum(acc);
        if (lane == 0) dots[local] = y;
    }
    w1_finish(dots, out + chunk * 256);
}

extern "C" __global__ void moe_w1_absvq4d256_single_kernel(const float* z_rot,
                                                           const uint8_t* record,
                                                           const uint8_t* cb4d,
                                                           float* out) {
    w1_absvq_chunk_block<4>(z_rot, record, cb4d, out, blockIdx.x);
}

extern "C" __global__ void __launch_bounds__(256, 4) moe_w1_absvq4d256_multi_kernel(const float* __restrict__ z_rot,
                                                           const uint64_t* __restrict__ record_addrs,
                                                           const uint8_t* __restrict__ cb4d,
                                                           float* __restrict__ out,
                                                           int M, int E) {
    int token = blockIdx.z;
    int slot = blockIdx.y;
    if (token >= M || slot >= E) return;
    const uint8_t* record = (const uint8_t*)(uintptr_t)record_addrs[(size_t)token * E + slot];
    const float* z = z_rot + (size_t)token * 768;
    float* o = out + ((size_t)token * E + slot) * 4096;
    w1_absvq_chunk_block<4>(z, record, cb4d, o, blockIdx.x);
}

// ---------------------------------------------------------------------------
// W1 MXFP4 (blocks 13/14): unrotated z BF16 [768] -> clamped_relu2 -> H_256 -> F32 [4096].
// Record layout: w1_weight at 0 (4096*384 u8), w1_scale at 4096*384 (4096*24 u8 UE8M0).
// ---------------------------------------------------------------------------
// Blackwell converts a pair of E2M1 nibbles exactly, including signed zero.
__device__ __forceinline__ float2 decode_pair(uint32_t byte) {
    uint32_t pair;
    asm("{ .reg .b8 low, high; mov.b16 {low, high}, %1; "
        "cvt.rn.bf16x2.e2m1x2 %0, low; }" : "=r"(pair) : "h"((uint16_t)byte));
    return make_float2(__uint_as_float(pair << 16), __uint_as_float(pair & 0xffff0000u));
}

__device__ __forceinline__ void w1_mxfp4_chunk_block(const uint16_t* __restrict__ z_bf16,
                                                     const uint8_t* __restrict__ record,
                                                     float* __restrict__ out,
                                                     int chunk) {
    __shared__ float dots[256];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    float z[3][8];
    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        const uint16_t* p = z_bf16 + c * 256 + lane * 8;
        #pragma unroll
        for (int j = 0; j < 8; ++j) z[c][j] = bf16_to_f32_dev(p[j]);
    }

    #pragma unroll 8
    for (int i = 0; i < 32; ++i) {
        int local = warp * 32 + i;
        int row = chunk * 256 + local;
        const uint8_t* scales = record + 4096 * 384 + row * 24;
        float acc = 0;
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            uint32_t bits = reinterpret_cast<const uint32_t*>(record + row * 384)[c * 32 + lane];
            float scale = e8m0_to_f32_dev(scales[c * 8 + lane / 4]);
            float even = 0, odd = 0;
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                float2 w = decode_pair(bits >> (8 * b));
                even = fmaf(w.x, z[c][b * 2], even);
                odd = fmaf(w.y, z[c][b * 2 + 1], odd);
            }
            acc = fmaf(even + odd, scale, acc);
        }
        float y = warp_sum(acc);
        if (lane == 0) dots[local] = y;
    }
    w1_finish(dots, out + chunk * 256);
}

extern "C" __global__ void moe_w1_mxfp4_single_kernel(const uint16_t* z_bf16,
                                                      const uint8_t* record,
                                                      float* out) {
    w1_mxfp4_chunk_block(z_bf16, record, out, blockIdx.x);
}

extern "C" __global__ void moe_w1_mxfp4_multi_kernel(const uint16_t* __restrict__ z_bf16,
                                                     const uint64_t* __restrict__ record_addrs,
                                                     float* __restrict__ out,
                                                     int M, int E) {
    int token = blockIdx.z;
    int slot = blockIdx.y;
    if (token >= M || slot >= E) return;
    const uint8_t* record = (const uint8_t*)(uintptr_t)record_addrs[(size_t)token * E + slot];
    const uint16_t* z = z_bf16 + (size_t)token * 768;
    float* o = out + ((size_t)token * E + slot) * 4096;
    w1_mxfp4_chunk_block(z, record, o, blockIdx.x);
}

// ---------------------------------------------------------------------------
// W1 AbsVQ-8D-256 (MTP): rotated z F32 [768] -> clamped_relu2 -> H_256 -> F32 [4096].
// Record layout: w1_weight at 0 (4096*192 u8 = 32 u16 LE codes/row/chunk),
// w1_scale at 4096*192 (4096*3 f16).
// ---------------------------------------------------------------------------
extern "C" __global__ void moe_w1_absvq8d256_single_kernel(const float* z_rot,
                                                           const uint8_t* record,
                                                           const uint8_t* cb8d256,
                                                           float* out) {
    w1_absvq_chunk_block<8>(z_rot, record, cb8d256, out, blockIdx.x);
}

extern "C" __global__ void __launch_bounds__(256, 4) moe_w1_absvq8d256_multi_kernel(const float* __restrict__ z_rot,
                                                           const uint64_t* __restrict__ record_addrs,
                                                           const uint8_t* __restrict__ cb8d256,
                                                           float* __restrict__ out,
                                                           int M, int E) {
    int token = blockIdx.z;
    int slot = blockIdx.y;
    if (token >= M || slot >= E) return;
    const uint8_t* record = (const uint8_t*)(uintptr_t)record_addrs[(size_t)token * E + slot];
    const float* z = z_rot + (size_t)token * 768;
    float* o = out + ((size_t)token * E + slot) * 4096;
    w1_absvq_chunk_block<8>(z, record, cb8d256, o, blockIdx.x);
}

// ---------------------------------------------------------------------------
// W2 AbsVQ-8D-16. Split K across all eight warps. A lane owns two adjacent
// vectors, so a single byte contains both indices and a ushort both signs.
// Each of the 4096 activations is loaded once per block and reused for 8 rows.
// ---------------------------------------------------------------------------
__device__ __forceinline__ float w2_dot8(const uint32_t (&table)[4][64],
                                        unsigned idx, unsigned signs,
                                        float4 x0, float4 x1) {
    unsigned offset = __cvta_generic_to_shared(table) + idx * 16;
    unsigned a, b, c, d;
    asm("ld.shared.u32 %0, [%1];" : "=r"(a) : "r"(offset | ((signs << 2) & 12)));
    asm("ld.shared.u32 %0, [%1+256];" : "=r"(b) : "r"(offset | (signs & 12)));
    asm("ld.shared.u32 %0, [%1+512];" : "=r"(c) : "r"(offset | ((signs >> 2) & 12)));
    asm("ld.shared.u32 %0, [%1+768];" : "=r"(d) : "r"(offset | ((signs >> 4) & 12)));
    float4 lo = unpack_four(a, b);
    float4 hi = unpack_four(c, d);
    float dot = dot4(lo, x0);
    dot = fmaf(hi.x, x1.x, dot);
    dot = fmaf(hi.y, x1.y, dot);
    dot = fmaf(hi.z, x1.z, dot);
    return fmaf(hi.w, x1.w, dot);
}

template<bool MULTI>
__device__ __forceinline__ void w2_block(
    const float* h, const uint8_t* record, float weight,
    const uint64_t* h_addrs, const uint64_t* record_addrs, const float* weights,
    int E, int w2_weight_off, int w2_scale_off, const uint8_t* cb8d16,
    float* z_out, bool add_existing) {
    int tid = threadIdx.x;
    int lane = tid & 31, warp = tid >> 5;
    int c = tid / 16, pair = tid % 16;
    int first_row = blockIdx.x * 8;
    // Each pair has 16 * 4 possible bit patterns, at most two per bank.
    __shared__ __align__(16) uint32_t table[4][64];
    int j = tid / 64, index = (tid / 4) % 16;
    const uint8_t* p = cb8d16 + index * 8 + j * 2;
    table[j][tid % 64] = packed_pair(with_sign(p[0] / 64.f, tid, 0),
                                      with_sign(p[1] / 64.f, tid, 1));
    __syncthreads();

    float sums[8] = {};
    #pragma unroll
    for (int e = 0; e < E; ++e) {
        if constexpr (MULTI) {
            record = (const uint8_t*)(uintptr_t)record_addrs[e];
            h = (const float*)(uintptr_t)h_addrs[e];
            weight = weights[e];
        }
        float4 x0, x1, x2, x3;
        load_eight(h + tid * 16, x0, x1);
        load_eight(h + tid * 16 + 8, x2, x3);
        const uint8_t* w = record + w2_weight_off + first_row * 768 + c * 48;
        const uint8_t* scales = record + w2_scale_off + first_row * 32 + c * 2;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const uint8_t* chunk = w + r * 768;
            unsigned codes = __ldg(chunk + pair);
            unsigned signs = __ldg(reinterpret_cast<const uint16_t*>(chunk + 16) + pair);
            float a = w2_dot8(table, codes & 15, signs & 255, x0, x1);
            float b = w2_dot8(table, codes >> 4, signs >> 8, x2, x3);
            sums[r] = fmaf(a + b, weight * half_scale(scales + r * 32), sums[r]);
        }
    }
    // The eight row sums are independent across experts and K partitions.
    // Only the final merge needs a block barrier.
    __shared__ float partial[8][8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        float v = warp_sum(sums[r]);
        if (lane == 0) partial[r][warp] = v;
    }
    __syncthreads();
    float total = partial[warp][lane & 7];
    #pragma unroll
    for (int d = 4; d > 0; d >>= 1) total += __shfl_down_sync(0xffffffffu, total, d);
    int row = first_row + warp;
    if (lane == 0) z_out[row] = add_existing ? z_out[row] + total : total;
}

extern "C" __global__ void moe_w2_absvq8d16_accum_kernel(
    const float* __restrict__ h_rot,
    const uint8_t* __restrict__ record,
    int w2_weight_off,
    int w2_scale_off,
    float weight,
    const uint8_t* __restrict__ cb8d16,
    float* __restrict__ z_out) {
    w2_block<false>(h_rot, record, weight, nullptr, nullptr, nullptr, 1,
                    w2_weight_off, w2_scale_off, cb8d16, z_out, true);
}

extern "C" __global__ void __launch_bounds__(256, 2) moe_w2_absvq8d16_accum_multi_kernel(
    const uint64_t* __restrict__ h_addrs,
    const uint64_t* __restrict__ record_addrs,
    const float* __restrict__ weights,
    int E,
    int w2_weight_off,
    int w2_scale_off,
    const uint8_t* __restrict__ cb8d16,
    float* __restrict__ z_out,
    int add_existing) {
    if (E == 10) {
        w2_block<true>(nullptr, nullptr, 0, h_addrs, record_addrs, weights, 10,
                       w2_weight_off, w2_scale_off, cb8d16, z_out, add_existing);
    } else {
        w2_block<true>(nullptr, nullptr, 0, h_addrs, record_addrs, weights, E,
                       w2_weight_off, w2_scale_off, cb8d16, z_out, add_existing);
    }
}

__device__ __forceinline__ float warp_max_xor(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    return v;
}

// ---------------------------------------------------------------------------
// MXFP4 activation quantizer (for OMMA.SF path): BF16 [rows, dim] -> payload + UE8M0 scales.
// Per 32-element block: scale = 2^ceil(log2(amax/6)) (0 if amax==0).
// ---------------------------------------------------------------------------
extern "C" __global__ void mxfp4_quantize_vec_kernel(const uint16_t* __restrict__ x_bf16,
                                                     uint8_t* __restrict__ bq,
                                                     uint8_t* __restrict__ bs,
                                                     int rows, int dim) {
    int nblocks_per_row = dim / 32;
    int idx = blockIdx.x;
    int row = idx / nblocks_per_row;
    int blk = idx - row * nblocks_per_row;
    if (row >= rows) return;
    int lane = threadIdx.x & 31;
    float x = bf16_to_f32_dev(x_bf16[(size_t)row * dim + blk * 32 + lane]);
    float amax = warp_max_xor(fabsf(x));

    float scaled = amax * (1.0f / 6.0f);
    uint8_t sbyte = 0;
    if (scaled > 0.0f) {
        uint32_t bits = __float_as_uint(scaled);
        int exp_biased = (int)((bits >> 23) & 0xffu);
        uint32_t mant = bits & 0x007fffffu;
        int e_unb = exp_biased - 127 + (mant != 0 ? 1 : 0);
        int sb = e_unb + 127;
        if (sb < 1) sb = 1;
        if (sb > 254) sb = 254;
        sbyte = (uint8_t)sb;
        if (exp_biased == 0 && mant == 0) sbyte = 0;
    }
    float inv = (sbyte == 0) ? 0.0f : (1.0f / e8m0_to_f32_dev(sbyte));
    uint8_t q = (sbyte == 0) ? 0 : e2m1_encode_dev(x * inv);
    uint8_t partner = __shfl_xor_sync(0xffffffffu, q, 1);
    if ((lane & 1) == 0) {
        bq[(size_t)row * (dim / 2) + blk * 16 + (lane >> 1)] =
            (uint8_t)((q & 0x0f) | ((partner & 0x0f) << 4));
    }
    if (lane == 0) {
        bs[(size_t)row * nblocks_per_row + blk] = sbyte;
    }
}

// ---------------------------------------------------------------------------
// OMMA.SF W1. One CTA per 256 rows and up to eight quantized tokens.
// A warp computes two m16n8 tiles with a common B fragment.
// ---------------------------------------------------------------------------
__device__ __forceinline__ void mma_mxf4_dev(float (&c)[4],
                                            const uint32_t (&a)[4],
                                            uint32_t b0, uint32_t b1,
                                            uint32_t sa, uint32_t sb) {
    asm volatile(
        "mma.sync.aligned.kind::mxf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0, 0}, %11, {0, 0};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sa), "r"(sb));
}

extern "C" __global__ void moe_w1_mxfp4_omma_kernel(
    const uint8_t* __restrict__ record,
    const uint8_t* __restrict__ z_bq,
    const uint8_t* __restrict__ z_bs,
    float* __restrict__ out,
    int M) {
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    int group = lane / 4, kcol = lane % 4;
    int row = blockIdx.x * 256 + warp * 32 + group;
    int m0 = blockIdx.y * 8;
    // A tail lane can use any valid column. Only active columns are stored.
    int m = m0 + group < M ? m0 + group : m0;
    const uint4* a = reinterpret_cast<const uint4*>(record) + (row - group) * 24;
    const uint32_t* b = reinterpret_cast<const uint32_t*>(z_bq + (size_t)m * 384) + kcol;
    // Lanes 0 and 1 of each quad supply packed scales for rows g and g+8.
    const uint32_t* sa = reinterpret_cast<const uint32_t*>(record + 4096 * 384)
                         + (row + 8 * (lane & 1)) * 6;
    const uint32_t* sb = reinterpret_cast<const uint32_t*>(z_bs + (size_t)m * 24);
    __shared__ uint4 stage[8][32][8];
    float acc[2][4] = {};
    #pragma unroll
    for (int base = 0; base < 12; base += 4) {
        // Four K tiles per stage, swizzled so that one 128-byte stripe
        // uses all banks both during the stores and in ldmatrix.
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int r = lane / 8 + 4 * i;
            int col = lane % 8;
            stage[warp][r][col ^ (r & 7)] = a[r * 24 + 2 * base + col];
        }
        __syncwarp();
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int t = base + i, k = t * 8;
            uint32_t b0 = b[k], b1 = b[k + 4];
            int shift = (t % 2) * 16;
            uint32_t bs = sb[t / 2] >> shift;
            #pragma unroll
            for (int tile = 0; tile < 2; ++tile) {
                uint32_t as = sa[tile * 16 * 6 + t / 2] >> shift;
                int r = tile * 16 + lane % 16;
                int col = 2 * i + lane / 16;
                uint32_t addr = __cvta_generic_to_shared(&stage[warp][r][col ^ (r & 7)]);
                uint32_t frag[4];
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                             : "=r"(frag[0]), "=r"(frag[1]), "=r"(frag[2]), "=r"(frag[3])
                             : "r"(addr) : "memory");
                mma_mxf4_dev(acc[tile], frag, b0, b1, as, bs);
            }
        }
        __syncwarp();
    }

    // Each lane has two adjacent tokens and four rows separated by eight.
    __shared__ float dots[8][260];
    #pragma unroll
    for (int tile = 0; tile < 2; ++tile) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int r = warp * 32 + tile * 16 + group + 8 * (i / 2);
            dots[2 * kcol + (i & 1)][r] = acc[tile][i];
        }
    }
    if (M - m0 == 1) {
        w1_finish(dots[0], out + (size_t)m0 * 4096 + blockIdx.x * 256);
        return;
    }
    __syncthreads();
    if (m0 + warp < M) {
        float r[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i)
            r[i] = moe_activate(dots[warp][lane * 8 + i]);
        warp_fwht_256(r, lane);
        float* dst = out + (size_t)(m0 + warp) * 4096 + blockIdx.x * 256 + lane * 8;
        #pragma unroll
        for (int i = 0; i < 8; ++i) dst[i] = r[i];
    }
}

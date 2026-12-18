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
// W1 AbsVQ-4D-256 (26 main blocks): rotated z F32 [768] -> clamped_relu2 -> H_256 -> F32 [4096].
// Record layout: w1_weight at 0 (4096*288 u8), w1_scale at 4096*288 (4096*3 f16).
// Block computes one 256-output chunk (grid.x=16); 8 warps compute 256 rows, then warp 0 applies H_256.
// ---------------------------------------------------------------------------
__device__ __forceinline__ void w1_absvq4d_chunk_block(const float* __restrict__ z_rot,
                                                       const uint8_t* __restrict__ record,
                                                       const uint8_t* __restrict__ cb4d,
                                                       float* __restrict__ out,
                                                       int chunk) {
    constexpr int ROWS = 4096, K = 768;
    constexpr size_t W1_BYTES = (size_t)ROWS * 288;
    __shared__ float sz[K];
    __shared__ float sh[256];
    int tid = threadIdx.x;
    for (int i = tid; i < K; i += 256) sz[i] = z_rot[i];
    __syncthreads();

    int warp = tid >> 5;
    int lane = tid & 31;
    const uint8_t* scale_base = record + W1_BYTES;
    for (int local = warp; local < 256; local += 8) {
        int row = chunk * 256 + local;
        const uint8_t* wrow = record + (size_t)row * 288;
        const uint8_t* srow = scale_base + (size_t)row * 6;
        float acc = 0.0f;
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            const uint8_t* chunk_ptr = wrow + c * 96;
            uint32_t idx0 = chunk_ptr[2 * lane];
            uint32_t idx1 = chunk_ptr[2 * lane + 1];
            uint8_t sgn = chunk_ptr[64 + lane];
            float scale = f16_from_bytes_dev(srow + c * 2);
            const float* zc = sz + c * 256 + lane * 8;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float w0 = cb4d_dev(cb4d, idx0, j) * (((sgn >> j) & 1u) ? -1.0f : 1.0f) * scale;
                float w1 = cb4d_dev(cb4d, idx1, j) * (((sgn >> (j + 4)) & 1u) ? -1.0f : 1.0f) * scale;
                acc = fmaf(w0, zc[j], acc);
                acc = fmaf(w1, zc[4 + j], acc);
            }
        }
        float y = warp_sum(acc);
        if (lane == 0) sh[local] = clamped_relu2_dev(y);
    }
    __syncthreads();
    if (warp == 0) {
        float r[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) r[j] = sh[lane * 8 + j];
        warp_fwht_256(r, lane);
        float* dst = out + chunk * 256 + lane * 8;
        #pragma unroll
        for (int j = 0; j < 8; ++j) dst[j] = r[j];
    }
}

extern "C" __global__ void moe_w1_absvq4d256_single_kernel(const float* z_rot,
                                                           const uint8_t* record,
                                                           const uint8_t* cb4d,
                                                           float* out) {
    w1_absvq4d_chunk_block(z_rot, record, cb4d, out, blockIdx.x);
}

extern "C" __global__ void moe_w1_absvq4d256_multi_kernel(const float* __restrict__ z_rot,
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
    w1_absvq4d_chunk_block(z, record, cb4d, o, blockIdx.x);
}

// ---------------------------------------------------------------------------
// W1 MXFP4 (blocks 13/14): unrotated z BF16 [768] -> clamped_relu2 -> H_256 -> F32 [4096].
// Record layout: w1_weight at 0 (4096*384 u8), w1_scale at 4096*384 (4096*24 u8 UE8M0).
// ---------------------------------------------------------------------------
__device__ __forceinline__ void w1_mxfp4_chunk_block(const uint16_t* __restrict__ z_bf16,
                                                     const uint8_t* __restrict__ record,
                                                     float* __restrict__ out,
                                                     int chunk) {
    constexpr int ROWS = 4096, K = 768;
    constexpr size_t W1_BYTES = (size_t)ROWS * 384;
    __shared__ float sz[K];
    __shared__ float sh[256];
    int tid = threadIdx.x;
    for (int i = tid; i < K; i += 256) sz[i] = bf16_to_f32_dev(z_bf16[i]);
    __syncthreads();

    int warp = tid >> 5;
    int lane = tid & 31;
    const uint8_t* scale_base = record + W1_BYTES;
    for (int local = warp; local < 256; local += 8) {
        int row = chunk * 256 + local;
        const uint8_t* wrow = record + (size_t)row * 384;
        const uint8_t* srow = scale_base + (size_t)row * 24;
        float acc = 0.0f;
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            const uint8_t* payload = wrow + c * 128 + lane * 4;
            float scale = e8m0_to_f32_dev(srow[c * 8 + (lane >> 2)]);
            const float* zc = sz + c * 256 + lane * 8;
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                uint8_t byte = payload[b];
                float v0 = e2m1_decode_dev(byte & 0x0fu) * scale;
                float v1 = e2m1_decode_dev(byte >> 4) * scale;
                acc = fmaf(v0, zc[2 * b], acc);
                acc = fmaf(v1, zc[2 * b + 1], acc);
            }
        }
        float y = warp_sum(acc);
        if (lane == 0) sh[local] = clamped_relu2_dev(y);
    }
    __syncthreads();
    if (warp == 0) {
        float r[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) r[j] = sh[lane * 8 + j];
        warp_fwht_256(r, lane);
        float* dst = out + chunk * 256 + lane * 8;
        #pragma unroll
        for (int j = 0; j < 8; ++j) dst[j] = r[j];
    }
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
__device__ __forceinline__ void w1_absvq8d256_chunk_block(const float* __restrict__ z_rot,
                                                          const uint8_t* __restrict__ record,
                                                          const uint8_t* __restrict__ cb8d256,
                                                          float* __restrict__ out,
                                                          int chunk) {
    constexpr int ROWS = 4096, K = 768;
    constexpr size_t W1_BYTES = (size_t)ROWS * 192;
    __shared__ float sz[K];
    __shared__ float sh[256];
    int tid = threadIdx.x;
    for (int i = tid; i < K; i += 256) sz[i] = z_rot[i];
    __syncthreads();

    int warp = tid >> 5;
    int lane = tid & 31;
    const uint8_t* scale_base = record + W1_BYTES;
    for (int local = warp; local < 256; local += 8) {
        int row = chunk * 256 + local;
        const uint8_t* wrow = record + (size_t)row * 192;
        const uint8_t* srow = scale_base + (size_t)row * 6;
        float acc = 0.0f;
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            const uint8_t* chunk_ptr = wrow + c * 64;
            uint16_t code = (uint16_t)chunk_ptr[2 * lane] | ((uint16_t)chunk_ptr[2 * lane + 1] << 8);
            uint32_t idx = code & 0xffu;
            uint8_t sgn = (uint8_t)(code >> 8);
            float scale = f16_from_bytes_dev(srow + c * 2);
            const float* zc = sz + c * 256 + lane * 8;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float w = cb8_dev(cb8d256, idx, j) * (((sgn >> j) & 1u) ? -1.0f : 1.0f) * scale;
                acc = fmaf(w, zc[j], acc);
            }
        }
        float y = warp_sum(acc);
        if (lane == 0) sh[local] = clamped_relu2_dev(y);
    }
    __syncthreads();
    if (warp == 0) {
        float r[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) r[j] = sh[lane * 8 + j];
        warp_fwht_256(r, lane);
        float* dst = out + chunk * 256 + lane * 8;
        #pragma unroll
        for (int j = 0; j < 8; ++j) dst[j] = r[j];
    }
}

extern "C" __global__ void moe_w1_absvq8d256_single_kernel(const float* z_rot,
                                                           const uint8_t* record,
                                                           const uint8_t* cb8d256,
                                                           float* out) {
    w1_absvq8d256_chunk_block(z_rot, record, cb8d256, out, blockIdx.x);
}

extern "C" __global__ void moe_w1_absvq8d256_multi_kernel(const float* __restrict__ z_rot,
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
    w1_absvq8d256_chunk_block(z, record, cb8d256, o, blockIdx.x);
}

// ---------------------------------------------------------------------------
// W2 AbsVQ-8D-16 accumulation:
// h_rot F32 [4096] + record (w2 at record+w2_weight_off, scales at record+w2_scale_off)
// z_out[768] += weight * (W2 @ h). Grid 96 blocks x 8 warps (one warp per output row).
// ---------------------------------------------------------------------------
extern "C" __global__ void moe_w2_absvq8d16_accum_kernel(
    const float* __restrict__ h_rot,
    const uint8_t* __restrict__ record,
    int w2_weight_off,
    int w2_scale_off,
    float weight,
    const uint8_t* __restrict__ cb8d16,
    float* __restrict__ z_out) {
    __shared__ float sh[4096];
    __shared__ uint8_t scb[128];
    int tid = threadIdx.x;
    for (int i = tid; i < 4096; i += 256) sh[i] = h_rot[i];
    if (tid < 128) scb[tid] = cb8d16[tid];
    __syncthreads();

    int warp = tid >> 5;
    int lane = tid & 31;
    int row = blockIdx.x * 8 + warp;
    if (row >= 768) return;
    const uint8_t* wrow = record + w2_weight_off + (size_t)row * 768;
    const uint8_t* srow = record + w2_scale_off + (size_t)row * 32;
    float acc = 0.0f;
    #pragma unroll
    for (int c = 0; c < 16; ++c) {
        const uint8_t* chunk = wrow + c * 48;
        uint8_t nib = chunk[lane >> 1];
        uint32_t idx = (lane & 1) ? (nib >> 4) : (nib & 0x0f);
        uint8_t sgn = chunk[16 + lane];
        float scale = f16_from_bytes_dev(srow + c * 2);
        const float* hc = sh + c * 256 + lane * 8;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float w = (float)scb[idx * 8 + j] * (1.0f / 64.0f)
                    * (((sgn >> j) & 1u) ? -1.0f : 1.0f) * scale;
            acc = fmaf(w, hc[j], acc);
        }
    }
    float y = warp_sum(acc);
    if (lane == 0) {
        z_out[row] = fmaf(weight, y, z_out[row]);
    }
}

extern "C" __global__ void moe_w2_absvq8d16_accum_multi_kernel(
    const uint64_t* __restrict__ h_addrs,
    const uint64_t* __restrict__ record_addrs,
    const float* __restrict__ weights,
    int E,
    int w2_weight_off,
    int w2_scale_off,
    const uint8_t* __restrict__ cb8d16,
    float* __restrict__ z_out,
    int add_existing) {
    __shared__ float sh[4096];
    __shared__ uint8_t scb[128];
    int tid = threadIdx.x;
    if (tid < 128) scb[tid] = cb8d16[tid];
    __syncthreads();
    int warp = tid >> 5;
    int lane = tid & 31;
    int row = blockIdx.x * 8 + warp;
    float total = 0.0f;

    for (int e = 0; e < E; ++e) {
        const float* h = (const float*)(uintptr_t)h_addrs[e];
        for (int i = tid; i < 4096; i += 256) sh[i] = h[i];
        __syncthreads();
        if (row < 768) {
            const uint8_t* record = (const uint8_t*)(uintptr_t)record_addrs[e];
            const uint8_t* wrow = record + w2_weight_off + (size_t)row * 768;
            const uint8_t* srow = record + w2_scale_off + (size_t)row * 32;
            float acc = 0.0f;
            #pragma unroll
            for (int c = 0; c < 16; ++c) {
                const uint8_t* chunk = wrow + c * 48;
                uint8_t nib = chunk[lane >> 1];
                uint32_t idx = (lane & 1) ? (nib >> 4) : (nib & 0x0f);
                uint8_t sgn = chunk[16 + lane];
                float scale = f16_from_bytes_dev(srow + c * 2);
                const float* hc = sh + c * 256 + lane * 8;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    float w = (float)scb[idx * 8 + j] * (1.0f / 64.0f)
                            * (((sgn >> j) & 1u) ? -1.0f : 1.0f) * scale;
                    acc = fmaf(w, hc[j], acc);
                }
            }
            float y = warp_sum(acc);
            if (lane == 0) total = fmaf(weights[e], y, total);
        }
        __syncthreads();
    }
    if (row < 768 && lane == 0) {
        z_out[row] = add_existing ? (z_out[row] + total) : total;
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
// OMMA.SF MXFP4 W1 path for M >= 4 tokens (single expert).
// record: same contiguous expert record as above. z_bq [M,384], z_bs [M,24] quantized activations.
// Output out [M, 4096] F32 (clamped_relu2 -> H_256 per 256 chunk).
// Grid: (16 chunks, ceil(M/8) token tiles, 1), block 256 threads (8 warps).
// Each warp computes 32 weight rows (2 m16 tiles) x 8 tokens via OMMA.SF m16n8k64.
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
    constexpr int ROWS = 4096;
    constexpr size_t W1_BYTES = (size_t)ROWS * 384;
    constexpr int B_ROW = 400; // 384 payload + 16 padding
    __shared__ __align__(16) uint8_t sBq[8][B_ROW];
    __shared__ uint8_t sBs[8][24];
    __shared__ float sh[8][256];

    int chunk = blockIdx.x;            // 0..15
    int tile = blockIdx.y;             // token tile of 8
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int tq = lane & 3;
    int lm = lane >> 3;
    int lr = lane & 7;

    // Load token tile activations into shared (zero-pad missing tokens and padding).
    for (int i = tid; i < 8 * B_ROW; i += 256) {
        int t = i / B_ROW;
        int off = i - t * B_ROW;
        int m = tile * 8 + t;
        uint8_t v = 0;
        if (off < 384 && m < M) {
            v = z_bq[(size_t)m * 384 + off];
        }
        sBq[t][off] = v;
    }
    for (int i = tid; i < 8 * 24; i += 256) {
        int t = i / 24;
        int off = i - t * 24;
        int m = tile * 8 + t;
        sBs[t][off] = (m < M) ? z_bs[(size_t)m * 24 + off] : 0;
    }
    __syncthreads();

    int chunk_row_base = chunk * 256;
    float acc[2][4];
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        acc[mt][0] = acc[mt][1] = acc[mt][2] = acc[mt][3] = 0.0f;
    }
    const uint8_t* wq_base = record;
    const uint8_t* ws_base = record + W1_BYTES;

    for (int b = 0; b < 24; b += 2) {
        uint32_t A[2][4];
        uint32_t sa[2];
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            int row0 = chunk_row_base + warp * 32 + mt * 16;
            uint32_t raw0, raw1, eb0, eb1;
            uint32_t raw20, raw21, eb20, eb21;
            {
                int r0 = row0 + g;
                int r1 = row0 + g + 8;
                raw0 = *reinterpret_cast<const uint32_t*>(wq_base + (size_t)r0 * 384 + b * 16 + tq * 4);
                raw1 = *reinterpret_cast<const uint32_t*>(wq_base + (size_t)r1 * 384 + b * 16 + tq * 4);
                eb0 = ws_base[(size_t)r0 * 24 + b];
                eb1 = ws_base[(size_t)r1 * 24 + b];
                raw20 = *reinterpret_cast<const uint32_t*>(wq_base + (size_t)r0 * 384 + (b + 1) * 16 + tq * 4);
                raw21 = *reinterpret_cast<const uint32_t*>(wq_base + (size_t)r1 * 384 + (b + 1) * 16 + tq * 4);
                eb20 = ws_base[(size_t)r0 * 24 + b + 1];
                eb21 = ws_base[(size_t)r1 * 24 + b + 1];
            }
            A[mt][0] = raw0;
            A[mt][1] = raw1;
            A[mt][2] = raw20;
            A[mt][3] = raw21;
            sa[mt] = (lane & 1) ? (eb1 | (eb21 << 8)) : (eb0 | (eb20 << 8));
        }

        uint32_t Bf[4];
        const uint8_t* ld_addr = &sBq[lr][(b + (lm & 1)) * 16];
        uint32_t saddr = (uint32_t)__cvta_generic_to_shared(ld_addr);
        asm volatile(
            "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
            : "=r"(Bf[0]), "=r"(Bf[1]), "=r"(Bf[2]), "=r"(Bf[3])
            : "r"(saddr));
        uint32_t sb = *reinterpret_cast<const uint16_t*>(&sBs[g][b]);

        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            mma_mxf4_dev(acc[mt], A[mt], Bf[0], Bf[1], sa[mt], sb);
        }
    }

    // Epilogue: D layout for m16n8: row = g + 8*(i>>1), col(token) = 2*tq + (i&1).
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int row_local = warp * 32 + mt * 16 + g + 8 * (i >> 1);
            int token_local = 2 * tq + (i & 1);
            int m = tile * 8 + token_local;
            if (m < M) {
                sh[token_local][row_local] = clamped_relu2_dev(acc[mt][i]);
            }
        }
    }
    __syncthreads();

    // Each warp handles one token of the tile: H_256 across the 256-row chunk.
    if (warp < 8) {
        int m = tile * 8 + warp;
        if (m < M) {
            float r[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) r[j] = sh[warp][lane * 8 + j];
            warp_fwht_256(r, lane);
            float* dst = out + (size_t)m * 4096 + chunk * 256 + lane * 8;
            #pragma unroll
            for (int j = 0; j < 8; ++j) dst[j] = r[j];
        }
    }
}

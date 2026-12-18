// DSA: NVFP4 KV cache append, FP8 indexer K append, indexer scores, top-2048, MQA attention.
#include "common.cuh"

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
    uint16_t sc_h = f32_to_f16_bits_dev(amax * (1.0f / 6.0f));
    float sc = f16_to_f32_dev(sc_h);
    float inv = (sc > 1e-12f) ? (1.0f / sc) : 0.0f;
    uint8_t nib[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) nib[j] = e2m1_encode_dev(x[j] * inv);
    uint32_t packed = (uint32_t)(nib[0] | (nib[1] << 4))
                    | ((uint32_t)(nib[2] | (nib[3] << 4)) << 8)
                    | ((uint32_t)(nib[4] | (nib[5] << 4)) << 16)
                    | ((uint32_t)(nib[6] | (nib[7] << 4)) << 24);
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
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        rowptr[lane * 4 + j] = f32_to_fp8_e4m3_dev(y[j] / sc);
    }
    if (lane == 0) *reinterpret_cast<float*>(rowptr + 128) = sc;
}

// ---------------------------------------------------------------------------
// DSA indexer scores: 4 x 128 head scores, w_h BF16 [4], k_fp8 [n_keys,128],
// k_scales [n_keys], self=q_pos -> FLT_MAX, keys > q_pos -> -INFINITY.
// One warp per key; 8 warps/block.
// ---------------------------------------------------------------------------
extern "C" __global__ void dsa_indexer_scores_fp8_kernel(
    const uint16_t* __restrict__ q_idx,     // [4, 128] BF16
    const uint16_t* __restrict__ w_h,       // [4] BF16
    const uint8_t* __restrict__ k_cache,    // [n_keys, 132] bytes (128 FP8 + F32 scale)
    int n_keys, int q_pos, float* __restrict__ scores) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int j = blockIdx.x * 8 + warp;
    if (j >= n_keys) return;
    if (j == q_pos) {
        if (lane == 0) scores[j] = 3.402823466e+38f; // FLT_MAX
        return;
    }
    if (j > q_pos) {
        if (lane == 0) scores[j] = -INFINITY;
        return;
    }
    const uint8_t* krow = k_cache + (size_t)j * 132;
    float acc = 0.0f;
    #pragma unroll
    for (int h = 0; h < 4; ++h) {
        float dot = 0.0f;
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            int d = lane * 4 + q;
            float qv = bf16_to_f32_dev(q_idx[h * 128 + d]);
            float kv = fp8_e4m3_to_f32_dev(krow[d]);
            dot = fmaf(qv, kv, dot);
        }
        float dh = warp_sum(dot);
        if (lane == 0) {
            float r = fmaxf(dh, 0.0f);
            acc = fmaf(bf16_to_f32_dev(w_h[h]), r, acc);
        }
    }
    if (lane == 0) {
        constexpr float WEIGHTS_SCALE = 0.044194173824159216f; // 1/sqrt(512)
        float ksc = *reinterpret_cast<const float*>(krow + 128);
        scores[j] = acc * WEIGHTS_SCALE * ksc;
    }
}

// ---------------------------------------------------------------------------
// DSA indexer top-2048: exact binary search on monotonic float->u32 order.
// One block 256 threads handles all keys. Writes topk indices (unordered).
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint32_t float_to_ordered_u32(float f) {
    uint32_t b = __float_as_uint(f);
    return (b & 0x80000000u) ? ~b : (b ^ 0x80000000u);
}

__device__ __forceinline__ uint32_t block_sum_u32(uint32_t v, uint32_t* smem) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, off);
    }
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    if (warp == 0) {
        uint32_t x = (lane < 8) ? smem[lane] : 0u;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            x += __shfl_down_sync(0xffffffffu, x, off);
        }
        if (lane == 0) smem[0] = x;
    }
    __syncthreads();
    return smem[0];
}

extern "C" __global__ void dsa_indexer_topk2048_kernel(
    const float* __restrict__ scores,
    int n_keys, int topk, int32_t* __restrict__ out_indices) {
    if (n_keys <= topk || topk <= 0) return;
    int tid = threadIdx.x;
    __shared__ uint32_t red[8];
    __shared__ uint32_t out_cnt;

    uint32_t lo = 0u, hi = 0xffffffffu;
    while (lo < hi) {
        uint32_t mid = (uint32_t)(((uint64_t)lo + (uint64_t)hi + 1ull) >> 1);
        uint32_t cnt = 0u;
        for (int i = tid; i < n_keys; i += blockDim.x) {
            if (float_to_ordered_u32(scores[i]) >= mid) cnt++;
        }
        uint32_t total = block_sum_u32(cnt, red);
        if (total >= (uint32_t)topk) lo = mid;
        else hi = mid - 1u;
    }
    uint32_t threshold = lo;
    if (tid == 0) out_cnt = 0u;
    __syncthreads();

    for (int i = tid; i < n_keys; i += blockDim.x) {
        if (float_to_ordered_u32(scores[i]) > threshold) {
            uint32_t pos = atomicAdd(&out_cnt, 1u);
            if (pos < (uint32_t)topk) out_indices[pos] = i;
        }
    }
    __syncthreads();
    for (int i = tid; i < n_keys; i += blockDim.x) {
        if (float_to_ordered_u32(scores[i]) == threshold) {
            uint32_t pos = atomicAdd(&out_cnt, 1u);
            if (pos < (uint32_t)topk) out_indices[pos] = i;
        }
    }
}

// ---------------------------------------------------------------------------
// DSA MQA NVFP4 attention: 16 Q heads x 1 KV head x 256 dim, scale 1/16.
// q [16, 256] BF16; KV caches NVFP4 planar [capacity,128] / scales [capacity,16] F16 bits.
// indices == nullptr -> dense 0..n_attend-1; else sparse positions indices[0..n_attend-1].
// out [16, 256] BF16. One warp per head; lane owns 8 dims (lane*8..+7).
// ---------------------------------------------------------------------------
extern "C" __global__ void dsa_mqa_attn_nvfp4_kernel(
    const uint16_t* __restrict__ q,
    const uint8_t* __restrict__ k_q,
    const uint16_t* __restrict__ k_s,
    const uint8_t* __restrict__ v_q,
    const uint16_t* __restrict__ v_s,
    const int32_t* __restrict__ indices,
    int n_attend,
    uint16_t* __restrict__ out) {
    int head = blockIdx.x;
    if (head >= 16) return;
    int lane = threadIdx.x & 31;
    int dim0 = lane * 8;
    float qv[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        qv[j] = bf16_to_f32_dev(q[head * 256 + dim0 + j]);
    }

    float m = -INFINITY;
    float l = 0.0f;
    float acc[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) acc[j] = 0.0f;

    for (int a = 0; a < n_attend; ++a) {
        int pos = indices ? indices[a] : a;
        if (pos < 0) continue;
        // K decode
        const uint8_t* kq = k_q + (size_t)pos * 128 + lane * 4;
        float ks = f16_to_f32_dev(k_s[(size_t)pos * 16 + (lane >> 1)]);
        float dot = 0.0f;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            uint8_t byte = kq[b];
            float k0 = e2m1_decode_dev(byte & 0x0fu) * ks;
            float k1 = e2m1_decode_dev(byte >> 4) * ks;
            dot = fmaf(qv[2 * b], k0, dot);
            dot = fmaf(qv[2 * b + 1], k1, dot);
        }
        float s = warp_sum_all(dot) * 0.0625f;

        // Online softmax
        float m_new = fmaxf(m, s);
        float alpha = expf(m - m_new);
        float p = expf(s - m_new);
        l = l * alpha + p;

        // V decode + accumulate
        const uint8_t* vq = v_q + (size_t)pos * 128 + lane * 4;
        float vs = f16_to_f32_dev(v_s[(size_t)pos * 16 + (lane >> 1)]);
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            uint8_t byte = vq[b];
            float v0 = e2m1_decode_dev(byte & 0x0fu) * vs;
            float v1 = e2m1_decode_dev(byte >> 4) * vs;
            acc[2 * b] = acc[2 * b] * alpha + p * v0;
            acc[2 * b + 1] = acc[2 * b + 1] * alpha + p * v1;
        }
        m = m_new;
    }

    float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        out[head * 256 + dim0 + j] = f32_to_bf16_bits_dev(acc[j] * inv_l);
    }
}

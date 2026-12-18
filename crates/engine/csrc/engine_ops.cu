// Small orchestration kernels owned by the engine.
#include "common.cuh"

// Broadcast BF16 embedding rows [rows, dim] into 3 F32 wide-residual streams [rows, 3, dim].
extern "C" __global__ void embed_to_streams_f32_kernel(const uint16_t* __restrict__ embed,
                                                       float* __restrict__ streams,
                                                       int rows, int dim) {
    size_t total = (size_t)rows * dim;
    for (size_t idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total;
         idx += (size_t)gridDim.x * blockDim.x) {
        int row = (int)(idx / dim);
        int j = (int)(idx - (size_t)row * dim);
        float v = bf16_to_f32_dev(embed[idx]);
        float* base = streams + ((size_t)row * 3) * dim;
        base[j] = v;
        base[dim + j] = v;
        base[2 * dim + j] = v;
    }
}

// out = bf16(f32(a) + f32(b))
extern "C" __global__ void vec_add_bf16_kernel(const uint16_t* __restrict__ a,
                                               const uint16_t* __restrict__ b,
                                               uint16_t* __restrict__ out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    for (; i < n; i += stride) {
        float v = bf16_to_f32_dev(a[i]) + bf16_to_f32_dev(b[i]);
        out[i] = f32_to_bf16_bits_dev(v);
    }
}

// out = bf16(f32(a) + f32(b) + f32(c))
extern "C" __global__ void vec_add3_bf16_kernel(const uint16_t* __restrict__ a,
                                                const uint16_t* __restrict__ b,
                                                const uint16_t* __restrict__ c,
                                                uint16_t* __restrict__ out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    for (; i < n; i += stride) {
        float v = bf16_to_f32_dev(a[i]) + bf16_to_f32_dev(b[i]) + bf16_to_f32_dev(c[i]);
        out[i] = f32_to_bf16_bits_dev(v);
    }
}

// Fast router selection from precomputed gate logits [M,512] F32.
// Identical math/tie-break to moe_router_top10_kernel; gate GEMV is parallel
// (bf16_gemv_f32/bf16_gemm_f32) instead of one warp-starved block per token.
extern "C" __global__ void router_select_from_logits_kernel(
    const float* __restrict__ logits,
    const float* __restrict__ biases,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_weights,
    uint32_t* __restrict__ hit_counters,
    int M, int layer, float routed_scale) {
    int m = blockIdx.x;
    if (m >= M) return;
    constexpr int N = 512, TOPK = 10;
    __shared__ float s_val[N];
    __shared__ float s_key[N];
    __shared__ uint8_t used[N];
    int tid = threadIdx.x;
    for (int i = tid; i < N; i += 256) {
        float sig = sigmoid_dev(logits[(size_t)m * N + i]);
        float bias = biases ? biases[i] : 0.0f;
        s_val[i] = sig;
        s_key[i] = sig + bias;
        used[i] = 0;
    }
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

extern "C" __global__ void zero_f32_kernel(float* __restrict__ x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    for (; i < n; i += stride) x[i] = 0.0f;
}

extern "C" __global__ void add_f32_kernel(const float* __restrict__ a,
                                          const float* __restrict__ b,
                                          float* __restrict__ out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    for (; i < n; i += stride) out[i] = a[i] + b[i];
}

// DSA indexer concat: out [rows,132] = [wk [rows,128] | wp [rows,4]]
extern "C" __global__ void concat_132_bf16_kernel(const uint16_t* __restrict__ wk,
                                                  const uint16_t* __restrict__ wp,
                                                  uint16_t* __restrict__ out, int rows) {
    int r = blockIdx.x;
    if (r >= rows) return;
    int i = threadIdx.x;
    if (i < 128) {
        out[(size_t)r * 132 + i] = wk[(size_t)r * 128 + i];
    } else if (i < 132) {
        out[(size_t)r * 132 + i] = wp[(size_t)r * 4 + (i - 128)];
    }
}

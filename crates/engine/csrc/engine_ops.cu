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
    const uint32_t* __restrict__ expert_masks,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_weights,
    uint32_t* __restrict__ hit_counters,
    int M, int layer, float routed_scale) {
    int m = blockIdx.x;
    if (m >= M) return;
    constexpr int N = 512, TOPK = 10;
    int lane = threadIdx.x;
    constexpr unsigned all = 0xffffffffu;
    uint32_t keys[N / 32];
    float sig[N / 32];
    #pragma unroll
    for (int j = 0; j < N / 32; ++j) {
        int e = lane + j * 32;
        sig[j] = sigmoid_dev(logits[(size_t)m * N + e]);
        bool masked = false;
        if (expert_masks != nullptr && layer >= 0) {
            uint32_t word = expert_masks[(size_t)layer * 16 + (e >> 5)];
            masked = ((word >> (e & 31)) & 1u) == 0u;
        }
        if (masked) {
            // Pruned REAP experts use the unused sentinel key 0.
            keys[j] = 0;
        } else {
            float score = sig[j] + (biases ? biases[e] : 0.0f);
            // Ordered unsigned keys allow native warp REDUX. Both signed zeros
            // compare equal; even -infinity sorts strictly above the used marker.
            uint32_t b = score == 0.0f ? 0 : __float_as_uint(score);
            keys[j] = b ^ ((uint32_t)((int32_t)b >> 31) | 0x80000000u);
        }
    }

    int id = 0;
    float weight = 0, sum = 0;
    #pragma unroll
    for (int rank = 0; rank < TOPK; ++rank) {
        uint32_t best = 0;
        #pragma unroll
        for (int j = 0; j < N / 32; ++j) best = max(best, keys[j]);
        best = __reduce_max_sync(all, best);
        int candidate = N;
        float value = 0;
        #pragma unroll
        for (int j = N / 32 - 1; j >= 0; --j) {
            if (keys[j] == best) {
                candidate = lane + j * 32;
                value = sig[j];
            }
        }
        int winner = __reduce_min_sync(all, candidate);
        value = __shfl_sync(all, value, winner & 31);
        #pragma unroll
        for (int j = 0; j < N / 32; ++j)
            if (winner == lane + j * 32) keys[j] = 0;
        if (lane == rank) {
            id = winner;
            weight = value;
        }
        sum += value;
    }
    if (lane < TOPK) {
        out_ids[m * TOPK + lane] = id;
        out_weights[m * TOPK + lane] = sum != 0 ? routed_scale * weight / sum : 0;
        if (hit_counters && layer >= 0)
            atomicAdd(&hit_counters[(size_t)layer * N + id], 1u);
    }
}

extern "C" __global__ void zero_f32_kernel(float* __restrict__ x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    for (; i < n; i += stride) x[i] = 0.0f;
}

// Deterministic prefill MoE combine: sum per-slot expert contributions in
// fixed top-10 order so cache residency cannot change floating-point order.
extern "C" __global__ void moe_combine_slots_kernel(const float* __restrict__ slots,
                                                    float* __restrict__ out,
                                                    int rows, int dim, int topk) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * dim) return;
    int row = i / dim;
    int j = i - row * dim;
    float acc = 0.0f;
    for (int rank = 0; rank < topk; ++rank) {
        acc += slots[((size_t)row * topk + rank) * dim + j];
    }
    out[i] = acc;
}

// REAP saliency accumulation: for each prefill MoE slot s, accumulate
// ||z_slots[s, :]||_2 into saliency[layer * 512 + expert_id(s)]. z_slots is
// already g_e(t) * f_e(x_t), so sqrt(sum z^2) equals the REAP contribution.
extern "C" __global__ void reap_saliency_accum_kernel(
    const float* __restrict__ z_slots,
    const int32_t* __restrict__ slot_expert_ids,
    int num_slots, int layer, float* __restrict__ saliency_28x512, int dim) {
    int s = blockIdx.x;
    if (s >= num_slots) return;
    const float* z = z_slots + (size_t)s * dim;
    float acc = 0.0f;
    for (int j = threadIdx.x; j < dim; j += blockDim.x) {
        float v = z[j];
        acc += v * v;
    }
    __shared__ float sh[256];
    if (threadIdx.x < 256) sh[threadIdx.x] = acc;
    __syncthreads();
    for (int off = blockDim.x >> 1; off > 0; off >>= 1) {
        if (threadIdx.x < off) sh[threadIdx.x] += sh[threadIdx.x + off];
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        int e = slot_expert_ids[s];
        if (e >= 0 && e < 512 && layer >= 0 && layer < 28) {
            atomicAdd(&saliency_28x512[(size_t)layer * 512 + e],
                      sqrtf(fmaxf(sh[0], 0.0f)));
        }
    }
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

// Layer-major grouped prefill union-pass scatter: add each routed slot's
// weighted expert output into the per-token group accumulator. Slots are
// accumulated sequentially in a single block with one thread per column so
// the floating-point addition order is deterministic (and race-free) while
// z_slots/tok_ids stay compact per-wave arrays of length num_slots.
extern "C" __global__ void moe_scatter_add_slots_kernel(const float* __restrict__ z_slots,
                                                        const int32_t* __restrict__ tok_ids,
                                                        int num_slots,
                                                        float* __restrict__ z_acc,
                                                        int dim) {
    for (int j = threadIdx.x; j < dim; j += blockDim.x) {
        for (int s = 0; s < num_slots; ++s) {
            int tok = tok_ids[s];
            if (tok < 0) continue;
            z_acc[(size_t)tok * dim + j] += z_slots[(size_t)s * dim + j];
        }
    }
}

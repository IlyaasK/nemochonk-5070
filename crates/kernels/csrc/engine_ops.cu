// Small orchestration kernels owned by the engine.
#include "common.cuh"

// Two CTAs per layer. Snapshots are region-major, then row-major;
// live state holds one contiguous row of each region. Copy raw bits.
// Supports up to 3 scratch-shared snapshot regions (0..split1, split1..split2,
// split2..32) so 7-row M=8 verification snapshots require 0 extra VRAM.
extern "C" __global__ void gdp_snapshot_restore_kernel(
    const uint4* __restrict__ src0, const uint4* __restrict__ src1,
    const uint4* __restrict__ src2, int split1, int split2,
    uint4* __restrict__ dst, int row, int rows,
    int src_stride, int dst_stride, int s, int q, int k, int v) {
    int l = blockIdx.y;
    const uint4* src = (l < split1) ? (src0 + (size_t)l * src_stride)
                     : (l < split2) ? (src1 + (size_t)(l - split1) * src_stride)
                                    : (src2 + (size_t)(l - split2) * src_stride);
    dst += (size_t)l * dst_stride;
    const int first = blockIdx.x * blockDim.x + threadIdx.x;
    const int step = gridDim.x * blockDim.x;
    for (int i = first; i < s + q + k + v; i += step) {
        int start = i < s ? 0 : i < s + q ? s : i < s + q + k ? s + q : s + q + k;
        int len = i < s ? s : i < s + q ? q : i < s + q + k ? k : v;
        dst[i] = src[start * (rows - 1) + row * len + i];
    }
}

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

__device__ __forceinline__ void router_row(
    const float* __restrict__ logits, const float* __restrict__ biases,
    const uint32_t* __restrict__ masks, float* sig,
    int32_t* ids, float* weights, uint32_t* hits, int layer, float scale) {
    int lane = threadIdx.x & 31;
    uint32_t keys[16];
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        int e = lane + j * 32;
        float value = router_sigmoid(logits[e]);
        sig[e] = value;
        bool keep = !masks || layer < 0 || ((masks[layer * 16 + j] >> lane) & 1);
        keys[j] = keep ? router_key(value + (biases ? biases[e] : 0.f)) : 0;
    }
    router_top10(keys, sig, ids, weights, hits, layer, scale);
}

extern "C" __global__ void router_select_from_logits_kernel(
    const float* __restrict__ logits, const float* __restrict__ biases,
    const uint32_t* __restrict__ masks,
    int32_t* ids, float* weights, uint32_t* hits, int M, int layer, float scale) {
    int m = blockIdx.x;
    if (m >= M) return;
    __shared__ float sig[512];
    router_row(logits + m * 512, biases, masks, sig, ids + m * 10, weights + m * 10,
               hits, layer, scale);
}

// Eight rows give 80 contiguous IDs and weights, avoiding a pair of
// fragmented 40-byte PCIe writes per token to the mapped router buffers.
extern "C" __global__ void router_select_bulk_kernel(
    const float* __restrict__ logits, const float* __restrict__ biases,
    const uint32_t* __restrict__ masks,
    int32_t* ids, float* weights, uint32_t* hits, int M, int layer, float scale) {
    __shared__ float sig[8][512], values[80];
    __shared__ int32_t indices[80];
    int warp = threadIdx.x / 32;
    int m = blockIdx.x * 8 + warp;
    if (m < M)
        router_row(logits + m * 512, biases, masks, sig[warp], indices + warp * 10,
                   values + warp * 10, hits, layer, scale);
    __syncthreads();
    int off = blockIdx.x * 80 + threadIdx.x;
    if (threadIdx.x < 80 && off < M * 10) {
        ids[off] = indices[threadIdx.x];
        weights[off] = values[threadIdx.x];
    }
}

extern "C" __global__ void zero_f32_kernel(float* __restrict__ x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    for (; i < n; i += stride) x[i] = 0.0f;
}

// Legacy deterministic prefill/decode MoE combine: sum per-slot expert
// contributions in fixed top-10 order so cache residency cannot change
// floating-point order.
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

// Multi-chunk prefill deterministic MoE combine (G=1 reference): quantize each
// per-slot expert contribution to signed Q39.24 (same fixed-point format as
// the grouped prefill i64 scatter), sum exactly in int64, then scale back to
// F32. Since int64 addition is associative/commutative, this matches the
// grouped wave-order-invariant accumulator bit-for-bit.
extern "C" __global__ void moe_combine_slots_q39_kernel(const float* __restrict__ slots,
                                                        float* __restrict__ out,
                                                        int rows, int dim, int topk) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * dim) return;
    int row = i / dim;
    int j = i - row * dim;
    long long acc = 0;
    for (int rank = 0; rank < topk; ++rank) {
        float v = slots[((size_t)row * topk + rank) * dim + j];
        acc += llroundf(v * 16777216.0f);
    }
    out[i] = (float)acc * (1.0f / 16777216.0f);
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
            sm120_red_f32_global(&saliency_28x512[(size_t)layer * 512 + e],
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

// Layer-major grouped prefill deterministic Q39.24 fixed-point scatter:
// convert each routed slot's F32 latent element to signed Q39.24 (2^24 scale,
// precision 6e-8, range +-5.5e11) and atomically accumulate into the per-token
// 64-bit accumulator. Two's-complement 64-bit addition mod 2^64 is exactly
// associative and commutative, so the result is bit-identical regardless of
// wave order, thread scheduling, or VRAM/RAM/NVMe cache tier.
extern "C" __global__ void moe_scatter_add_slots_i64_kernel(
    const float* __restrict__ z_slots,
    const int32_t* __restrict__ tok_ids,
    int num_slots,
    unsigned long long* __restrict__ z_acc_i64,
    int dim) {
    int slot = blockIdx.x;
    if (slot >= num_slots) return;
    int tok = tok_ids[slot];
    if (tok < 0) return;
    const float* src = z_slots + (size_t)slot * dim;
    unsigned long long* dst = z_acc_i64 + (size_t)tok * dim;
    for (int col = threadIdx.x; col < dim; col += blockDim.x) {
        long long q = llroundf(src[col] * 16777216.0f);
        asm volatile("red.relaxed.gpu.global.add.u64 [%0], %1;"
                     :: "l"(dst + col), "l"((unsigned long long)q) : "memory");
    }
}

// Convert the Q39.24 int64 accumulator back to F32 scaled by 2^-24.
extern "C" __global__ void i64_to_f32_scale_kernel(
    const unsigned long long* __restrict__ src_i64,
    float* __restrict__ dst_f32,
    int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    for (; i < n; i += stride) {
        dst_f32[i] = (float)((long long)src_i64[i]) * (1.0f / 16777216.0f);
    }
}

// ---------------------------------------------------------------------------
// Opus 5.6 SM120 Infrastructure Kernels (L2 color scan, %smid topology probe,
// non-zero arena init to avoid SM120 zero-page L2 anomaly).
// ---------------------------------------------------------------------------

// Non-zero pseudo-random initializer (avoids SM120 memset L2 compression anomaly).
extern "C" __global__ void sm120_init_u32_kernel(
    uint32_t* __restrict__ dst, unsigned long long n_words, uint32_t seed) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long step = (unsigned long long)gridDim.x * blockDim.x;
    for (; idx < n_words; idx += step) {
        uint32_t x = seed ^ (uint32_t)idx;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        dst[idx] = x | 1u;
    }
}

// L2 physical 2 MiB page set-color probe (Opus 5.6 k_scan, parameterized num_sms & slow_ns).
// Reads `np` 2 MiB pages with explicit evict_normal policy and counts loads slower than slow_ns.
extern "C" __global__ __launch_bounds__(256, 1) void sm120_l2_color_scan_kernel(
    const uint64_t* __restrict__ pg, int np, int warm, int meas,
    uint32_t* __restrict__ miss, int num_sms, uint32_t slow_ns) {
    constexpr int MAXP = 96;
    __shared__ uint64_t tab[MAXP];
    __shared__ uint32_t cnt[MAXP];
    const uint32_t t = threadIdx.x;
    const uint32_t w = t >> 5;
    const uint32_t l = t & 31u;
    if (t < (uint32_t)MAXP) {
        tab[t] = (t < (uint32_t)np) ? pg[t] : 0ull;
        cnt[t] = 0u;
    }
    __syncthreads();
    const uint32_t me = blockIdx.x * 8u + w;
    const uint32_t all = (uint32_t)num_sms * 8u;
    const uint32_t units = (uint32_t)np * 4096u;
    const uint64_t pol = sm120_evict_normal_policy();
    uint32_t x = 0u, slow = 0u;
    const uint64_t c0 = clock64();
    const uint64_t g0 = sm120_globaltimer();
    for (int r = 0; r < warm + meas; ++r) {
        if (r == warm) {
            const float dc = (float)(clock64() - c0);
            const float dg = fmaxf((float)(sm120_globaltimer() - g0), 1.0f);
            slow = (uint32_t)((float)slow_ns * dc / dg);
        }
        for (uint32_t u = me; u < units; u += all) {
            const uint32_t p = u >> 12;
            const uint64_t a = tab[p] + (uint64_t)((u & 4095u) * 512u + l * 16u);
            uint4 v;
            const uint32_t t0 = (uint32_t)clock64();
            sm120_ldg_v4_evict_normal(v, (const void*)(uintptr_t)a, pol);
            x += v.x ^ v.y ^ v.z ^ v.w;
            if (__any_sync(0xffffffffu, x == 0x9E3779B9u)) x += t;
            if (r >= warm && l == 0u && ((uint32_t)clock64() - t0) > slow) {
                atomicAdd(&cnt[p], 1u);
            }
        }
        __syncthreads();
    }
    if (t < (uint32_t)np && cnt[t]) sm120_red_u32_global(miss + t, cnt[t]);
    if (x == 0x9E3779B9u) sm120_red_u32_global(miss + MAXP, 1u);
}

// %smid GPC boundary & light-load L2 read latency probe (Opus 5.6 k_where + lat.cu).
extern "C" __global__ __launch_bounds__(256, 1) void sm120_gpu_topology_probe_kernel(
    uint32_t* __restrict__ out_smids,
    uint32_t* __restrict__ out_lats,
    const uint32_t* __restrict__ l2_buf,
    uint32_t mask) {
    uint32_t smid;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
    if (threadIdx.x == 0) out_smids[blockIdx.x] = smid;
    // Spin long enough so all persistent CTAs co-reside during %smid capture.
    const uint32_t t_start = sm120_clk32();
    while (sm120_clk32() - t_start < 100000u) {}
    __syncthreads();
    // Light-load pointer-chasing L2 read latency (1 thread per SM, evict_normal).
    if (threadIdx.x == 0) {
        const uint64_t pol = sm120_evict_normal_policy();
        uint32_t idx = (blockIdx.x * 2654435761u) & mask;
        uint32_t sink = 0u;
        // Warm 8 dependent reads
        #pragma unroll 1
        for (int i = 0; i < 8; ++i) {
            uint32_t val;
            asm volatile("ld.global.L1::no_allocate.L2::cache_hint.u32 %0, [%1], %2;"
                         : "=r"(val) : "l"(l2_buf + idx), "l"(pol));
            sink ^= val;
            idx = (idx + 128u + (val & 31u)) & mask;
        }
        const uint32_t c0 = sm120_clk32();
        #pragma unroll 1
        for (int i = 0; i < 64; ++i) {
            uint32_t val;
            asm volatile("ld.global.L1::no_allocate.L2::cache_hint.u32 %0, [%1], %2;"
                         : "=r"(val) : "l"(l2_buf + idx), "l"(pol));
            sink ^= val;
            idx = (idx + 128u + (val & 31u)) & mask;
        }
        const uint32_t dt = sm120_clk32() - c0;
        out_lats[blockIdx.x] = (dt >> 6) + (sink == 0xdeadbeefu ? 1u : 0u);
    }
}

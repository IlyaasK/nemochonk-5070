// Sampling: GPU argmax and temperature/top-p sampling with Philox4x32-10.
#include "common.cuh"

struct ArgMax {
    float val;
    int idx;
};

__device__ __forceinline__ ArgMax argmax_combine(ArgMax a, ArgMax b) {
    if (b.idx < 0) return a;
    if (a.idx < 0) return b;
    if (b.val > a.val || (b.val == a.val && b.idx < a.idx)) return b;
    return a;
}

// One block of 256 threads; result valid on thread 0.
__device__ __forceinline__ ArgMax block_argmax_256(const float* logits, int n, ArgMax* sarr) {
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    ArgMax best{-INFINITY, -1};
    for (int i = tid; i < n; i += 256) {
        ArgMax cand{logits[i], i};
        best = argmax_combine(best, cand);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xffffffffu, best.val, off);
        int oi = __shfl_down_sync(0xffffffffu, best.idx, off);
        if (lane + off < 32) {
            best = argmax_combine(best, ArgMax{ov, oi});
        }
    }
    if (lane == 0) sarr[warp] = best;
    __syncthreads();
    if (warp == 0) {
        ArgMax v = (lane < 8) ? sarr[lane] : ArgMax{-INFINITY, -1};
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xffffffffu, v.val, off);
            int oi = __shfl_down_sync(0xffffffffu, v.idx, off);
            if (lane + off < 32) {
                v = argmax_combine(v, ArgMax{ov, oi});
            }
        }
        if (lane == 0) sarr[0] = v;
    }
    __syncthreads();
    ArgMax out = sarr[0];
    __syncthreads();
    return out;
}

__device__ __forceinline__ float block_sum_256(float v, float* red) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    v = warp_sum(v);
    if (lane == 0) red[warp] = v;
    __syncthreads();
    if (warp == 0) {
        float x = (lane < 8) ? red[lane] : 0.0f;
        x = warp_sum(x);
        if (lane == 0) red[0] = x;
    }
    __syncthreads();
    float out = red[0];
    __syncthreads();
    return out;
}

__device__ __forceinline__ float block_max_256(float v, float* red) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    v = warp_max(v);
    if (lane == 0) red[warp] = v;
    __syncthreads();
    if (warp == 0) {
        float x = (lane < 8) ? red[lane] : -INFINITY;
        x = warp_max(x);
        if (lane == 0) red[0] = x;
    }
    __syncthreads();
    float out = red[0];
    __syncthreads();
    return out;
}

// gpu_argmax_f32: lowest index wins ties.
extern "C" __global__ void gpu_argmax_f32_kernel(const float* __restrict__ logits,
                                                 int n,
                                                 uint32_t* __restrict__ out_id,
                                                 float* __restrict__ out_max) {
    __shared__ ArgMax sarr[8];
    ArgMax best = block_argmax_256(logits, n, sarr);
    if (threadIdx.x == 0) {
        *out_id = (best.idx >= 0) ? (uint32_t)best.idx : 0u;
        *out_max = best.val;
    }
}

// Philox4x32-10 (Random123). Counter = (ctr_lo, ctr_hi, 0, 0), key = (seed_lo, seed_hi).
__device__ __forceinline__ uint4 philox4x32_10(uint32_t c0, uint32_t c1,
                                               uint32_t k0, uint32_t k1) {
    constexpr uint32_t M0 = 0xD2511F53u, M1 = 0xCD9E8D57u;
    constexpr uint32_t W0 = 0x9E3779B9u, W1 = 0xBB67AE85u;
    uint32_t v0 = c0, v1 = c1, v2 = 0u, v3 = 0u;
    #pragma unroll
    for (int i = 0; i < 10; ++i) {
        uint32_t p0_lo = v0 * M0;
        uint32_t p0_hi = __umulhi(v0, M0);
        uint32_t p1_lo = v2 * M1;
        uint32_t p1_hi = __umulhi(v2, M1);
        uint32_t nv0 = p1_hi ^ v1 ^ k0;
        uint32_t nv1 = p1_lo;
        uint32_t nv2 = p0_hi ^ v3 ^ k1;
        uint32_t nv3 = p0_lo;
        v0 = nv0; v1 = nv1; v2 = nv2; v3 = nv3;
        k0 += W0;
        k1 += W1;
    }
    return make_uint4(v0, v1, v2, v3);
}

// Temperature + top-p sampling on GPU. Single block of 256 threads.
// probs_ws [n] F32 workspace; out_token single u32.
// temperature <= 0 or top_p <= 0 -> greedy argmax (lowest idx ties).
extern "C" __global__ void gpu_sample_top_p_kernel(
    const float* __restrict__ logits,
    float* __restrict__ probs_ws,
    int n,
    float temperature,
    float top_p,
    uint64_t seed,
    uint64_t counter,
    uint32_t* __restrict__ out_token) {
    __shared__ ArgMax sarr[8];
    __shared__ float red[8];
    int tid = threadIdx.x;

    if (temperature <= 0.0f || top_p <= 0.0f) {
        ArgMax best = block_argmax_256(logits, n, sarr);
        if (tid == 0) *out_token = (best.idx >= 0) ? (uint32_t)best.idx : 0u;
        return;
    }

    // max logit (raw), then scaled max
    float lmax = -INFINITY;
    for (int i = tid; i < n; i += 256) lmax = fmaxf(lmax, logits[i]);
    lmax = block_max_256(lmax, red);
    float max_scaled = lmax / temperature;

    // exp((logit/temp) - max_scaled)
    float local_sum = 0.0f;
    for (int i = tid; i < n; i += 256) {
        float w = expf(logits[i] / temperature - max_scaled);
        probs_ws[i] = w;
        local_sum += w;
    }
    float S = block_sum_256(local_sum, red);

    bool use_all = (top_p >= 1.0f);
    uint32_t threshold_bits = 0u;
    if (!use_all) {
        float target = top_p * S;
        uint32_t lo = 0u, hi = 0xffffffffu;
        while (lo < hi) {
            uint32_t mid = (uint32_t)(((uint64_t)lo + (uint64_t)hi + 1ull) >> 1);
            float mass = 0.0f;
            for (int i = tid; i < n; i += 256) {
                float w = probs_ws[i];
                uint32_t bits = __float_as_uint(w);
                if (bits >= mid) mass += w;
            }
            mass = block_sum_256(mass, red);
            if (mass >= target) lo = mid;
            else hi = mid - 1u;
        }
        threshold_bits = lo;
    }

    if (tid == 0) {
        float total_mass = 0.0f;
        for (int i = 0; i < n; ++i) {
            float w = probs_ws[i];
            if (use_all || __float_as_uint(w) >= threshold_bits) total_mass += w;
        }
        uint32_t seed_lo = (uint32_t)seed;
        uint32_t seed_hi = (uint32_t)(seed >> 32);
        uint32_t ctr_lo = (uint32_t)counter;
        uint32_t ctr_hi = (uint32_t)(counter >> 32);
        uint4 rnd = philox4x32_10(ctr_lo, ctr_hi, seed_lo, seed_hi);
        float u = (float)(rnd.x >> 8) * (1.0f / 16777216.0f);
        float target = u * total_mass;
        float cum = 0.0f;
        int chosen = -1;
        for (int i = 0; i < n; ++i) {
            float w = probs_ws[i];
            if (!(use_all || __float_as_uint(w) >= threshold_bits)) continue;
            cum += w;
            if (cum > target) {
                chosen = i;
                break;
            }
        }
        if (chosen < 0) {
            for (int i = n - 1; i >= 0; --i) {
                float w = probs_ws[i];
                if (use_all || __float_as_uint(w) >= threshold_bits) {
                    chosen = i;
                    break;
                }
            }
        }
        *out_token = (chosen >= 0) ? (uint32_t)chosen : 0u;
    }
}

// ---------------------------------------------------------------------------
// GPU-resident stochastic speculative MTP helpers (lossless)
// ---------------------------------------------------------------------------

struct SpecResult {
    int32_t accepted;
    uint32_t next_tok;
};

__device__ __forceinline__ void compute_norm_probs_256(
    const float* __restrict__ logits,
    float* __restrict__ probs,
    int n,
    float temperature,
    float top_p,
    ArgMax* sarr,
    float* red,
    uint32_t* threshold_sh,
    float* total_sh) {
    int tid = threadIdx.x;
    if (temperature <= 0.0f || top_p <= 0.0f) {
        ArgMax best = block_argmax_256(logits, n, sarr);
        for (int i = tid; i < n; i += 256) probs[i] = 0.0f;
        __syncthreads();
        if (tid == 0 && best.idx >= 0) probs[best.idx] = 1.0f;
        __syncthreads();
        return;
    }
    float lmax = -INFINITY;
    for (int i = tid; i < n; i += 256) lmax = fmaxf(lmax, logits[i]);
    lmax = block_max_256(lmax, red);
    float max_scaled = lmax / temperature;
    float local_sum = 0.0f;
    for (int i = tid; i < n; i += 256) {
        float w = expf(logits[i] / temperature - max_scaled);
        probs[i] = w;
        local_sum += w;
    }
    float S = block_sum_256(local_sum, red);
    bool use_all = (top_p >= 1.0f);
    uint32_t lo = 0u, hi = 0xffffffffu;
    if (!use_all) {
        float target = top_p * S;
        while (lo < hi) {
            uint32_t mid = (uint32_t)(((uint64_t)lo + (uint64_t)hi + 1ull) >> 1);
            float mass = 0.0f;
            for (int i = tid; i < n; i += 256) {
                float w = probs[i];
                uint32_t bits = __float_as_uint(w);
                if (bits >= mid) mass += w;
            }
            mass = block_sum_256(mass, red);
            if (mass >= target) lo = mid;
            else hi = mid - 1u;
        }
    }
    uint32_t threshold = use_all ? 0u : lo;
    if (tid == 0) {
        float tm = 0.0f;
        for (int i = 0; i < n; ++i) {
            float w = probs[i];
            if (use_all || __float_as_uint(w) >= threshold) tm += w;
        }
        *total_sh = tm;
    }
    __syncthreads();
    float tm = *total_sh;
    for (int i = tid; i < n; i += 256) {
        float w = probs[i];
        probs[i] = (use_all || __float_as_uint(w) >= threshold)
                       ? (tm > 0.0f ? w / tm : 0.0f)
                       : 0.0f;
    }
    __syncthreads();
}

__device__ __forceinline__ int sample_probs_thread0(
    const float* __restrict__ probs,
    int n,
    uint64_t seed,
    uint64_t counter) {
    float total = 0.0f;
    for (int i = 0; i < n; ++i) total += probs[i];
    uint4 rnd = philox4x32_10((uint32_t)counter, (uint32_t)(counter >> 32),
                              (uint32_t)seed, (uint32_t)(seed >> 32));
    float u = (float)(rnd.x >> 8) * (1.0f / 16777216.0f);
    float target = u * total;
    float cum = 0.0f;
    for (int i = 0; i < n; ++i) {
        float w = probs[i];
        if (w == 0.0f) continue;
        cum += w;
        if (cum > target) return i;
    }
    for (int i = n - 1; i >= 0; --i) {
        if (probs[i] > 0.0f) return i;
    }
    return 0;
}

// Normalized distribution matching gpu_sample_top_p_kernel's temperature,
// top-p threshold (exact float-bit tie semantics), and exp scaling.
extern "C" __global__ void gpu_logits_to_probs_kernel(
    const float* __restrict__ logits,
    float* __restrict__ probs,
    int n,
    float temperature,
    float top_p) {
    __shared__ ArgMax sarr[8];
    __shared__ float red[8];
    __shared__ uint32_t threshold_sh;
    __shared__ float total_sh;
    compute_norm_probs_256(logits, probs, n, temperature, top_p, sarr, red,
                           &threshold_sh, &total_sh);
}

// Sample one token from a normalized distribution using Philox.
extern "C" __global__ void gpu_sample_from_probs_kernel(
    const float* __restrict__ probs,
    int n,
    uint64_t seed,
    uint64_t counter,
    uint32_t* __restrict__ out_token) {
    if (threadIdx.x == 0) {
        *out_token = (uint32_t)sample_probs_thread0(probs, n, seed, counter);
    }
}

// Lossless speculative verification over k draft distributions:
// - Each draft token i is accepted with probability min(1, p_i[d_i]/q_i[d_i]).
// - On first rejection, sample from normalized max(0, p_i - q_i), falling
//   back to p_i if the residual has zero mass.
// - If all k are accepted, sample the bonus token from p_k.
// Independent RNG streams: accept_i uses (seed ^ ACCEPT_TAG, round*4+i),
// residual uses (seed ^ RESIDUAL_TAG, round), bonus uses (seed ^ BONUS_TAG,
// round). Draft sampling is caller-keyed with seed ^ DRAFT_TAG and a separate
// draft counter. No (key, counter) tuple is ever reused.
extern "C" __global__ void gpu_spec_verify_kernel(
    const float* __restrict__ logits_rows,
    const float* __restrict__ draft_probs,
    int draft0,
    int draft1,
    int draft2,
    int k,
    int n,
    float temperature,
    float top_p,
    uint64_t seed,
    uint64_t round_counter,
    float* __restrict__ probs_ws,
    SpecResult* __restrict__ out) {
    __shared__ ArgMax sarr[8];
    __shared__ float red[8];
    __shared__ uint32_t threshold_sh;
    __shared__ float total_sh;
    __shared__ int accepted_sh;
    int tid = threadIdx.x;
    int drafts[3] = {draft0, draft1, draft2};
    for (int i = 0; i < k; ++i) {
        compute_norm_probs_256(logits_rows + (size_t)i * n, probs_ws, n,
                               temperature, top_p, sarr, red, &threshold_sh,
                               &total_sh);
        if (tid == 0) {
            int d = drafts[i];
            const float* q = draft_probs + (size_t)i * n;
            float pd = probs_ws[d];
            float qd = q[d];
            uint64_t key = seed ^ 0x4143434550543030ULL; // ACCEPT_TAG
            uint64_t ctr = round_counter * 4ull + (uint64_t)i;
            uint4 rnd = philox4x32_10((uint32_t)ctr, (uint32_t)(ctr >> 32),
                                      (uint32_t)key, (uint32_t)(key >> 32));
            float u = (float)(rnd.x >> 8) * (1.0f / 16777216.0f);
            if (pd <= 0.0f) {
                accepted_sh = 0;
            } else {
                float ratio = (qd > 0.0f) ? fminf(1.0f, pd / qd) : 1.0f;
                accepted_sh = (u < ratio) ? 1 : 0;
            }
        }
        __syncthreads();
        if (!accepted_sh) {
            const float* q = draft_probs + (size_t)i * n;
            float local = 0.0f;
            for (int j = tid; j < n; j += 256) {
                float r = fmaxf(0.0f, probs_ws[j] - q[j]);
                local += r;
            }
            float rsum = block_sum_256(local, red);
            if (rsum > 0.0f) {
                for (int j = tid; j < n; j += 256) {
                    float r = fmaxf(0.0f, probs_ws[j] - q[j]);
                    probs_ws[j] = r / rsum;
                }
                __syncthreads();
            }
            if (tid == 0) {
                uint64_t key = seed ^ 0x524553494455414CULL; // RESIDUAL_TAG
                uint32_t tok = (uint32_t)sample_probs_thread0(
                    probs_ws, n, key, round_counter);
                out->accepted = i;
                out->next_tok = tok;
            }
            return;
        }
    }
    compute_norm_probs_256(logits_rows + (size_t)k * n, probs_ws, n,
                           temperature, top_p, sarr, red, &threshold_sh,
                           &total_sh);
    if (tid == 0) {
        uint64_t key = seed ^ 0x424F4E5553544F4BULL; // BONUS_TAG
        uint32_t tok = (uint32_t)sample_probs_thread0(
            probs_ws, n, key, round_counter);
        out->accepted = k;
        out->next_tok = tok;
    }
}

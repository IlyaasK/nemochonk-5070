// Deterministic sampling. Temporary storage belongs to the launching stream,
// not to the module: independent contexts and graph replays never share it.
#include "common.cuh"

constexpr int Blocks = 96, MaxChunks = 2048;
constexpr unsigned Full = 0xffffffffu;

struct ArgMax {
    float val;
    int idx;
};

__device__ __forceinline__ ArgMax better(ArgMax a, ArgMax b) {
    return b.val > a.val || (b.val == a.val && b.idx < a.idx) ? b : a;
}

__device__ __forceinline__ ArgMax warp_best(ArgMax a) {
    // Normalize signed zero for comparisons but return the original bits.
    unsigned b = a.val == 0 ? 0 : __float_as_uint(a.val);
    unsigned key = b ^ ((unsigned)((int)b >> 31) | 0x80000000u);
    unsigned high = __reduce_max_sync(Full, key);
    int idx = __reduce_min_sync(Full, key == high ? a.idx : INT_MAX);
    int src = __ffs(__ballot_sync(Full, a.idx == idx)) - 1;
    return {__shfl_sync(Full, a.val, src), idx};
}

struct TopTwo {
    ArgMax first;
    ArgMax second;
};

template<bool Margin>
__device__ __forceinline__ void consider(TopTwo& a, float v, int i) {
    if constexpr (Margin) {
        ArgMax cand = {v, i};
        ArgMax best = better(a.first, cand);
        ArgMax loser = (best.idx == a.first.idx) ? cand : a.first;
        a.second = better(a.second, loser);
        a.first = best;
    } else {
        a.first = better(a.first, {v, i});
    }
}

template<bool Margin>
__device__ __forceinline__ TopTwo reduce_warp(TopTwo a) {
    ArgMax best = warp_best(a.first);
    if constexpr (Margin) {
        ArgMax other = a.first.idx == best.idx ? a.second : a.first;
        a.second = warp_best(other);
    }
    return {best, a.second};
}

template<bool Margin>
__device__ __forceinline__ TopTwo scan(const float* logits, int n) {
    __shared__ TopTwo warps[8];
    int tid = threadIdx.x, start = blockIdx.x * 256 + tid, step = gridDim.x * 256;
    TopTwo a = {{-INFINITY, INT_MAX}, {-INFINITY, INT_MAX}};
    // Odd row strides can leave subsequent rows unaligned.
    int vectors = (uintptr_t(logits) & 15) ? 0 : n / 4;
    for (int j = start; j < vectors; j += step) {
        float4 v;
        asm("ld.global.L1::no_allocate.v4.f32 {%0,%1,%2,%3}, [%4];"
            : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(logits + 4*j));
        consider<Margin>(a, v.x, 4*j);
        consider<Margin>(a, v.y, 4*j+1);
        consider<Margin>(a, v.z, 4*j+2);
        consider<Margin>(a, v.w, 4*j+3);
    }
    for (int i = 4*vectors + start; i < n; i += step)
        consider<Margin>(a, logits[i], i);
    a = reduce_warp<Margin>(a);
    if (!(tid & 31)) warps[tid / 32] = a;
    __syncthreads();
    if (tid < 32) a = reduce_warp<Margin>(warps[tid & 7]);
    return a;
}

// One result per CTA; grid.x=1 preserves the original single-result ABI.
extern "C" __global__ void gpu_argmax_f32_kernel(
    const float* __restrict__ logits, int n, uint32_t* out_id, float* out_max) {
    ArgMax best = scan<false>(logits + (size_t)blockIdx.y * n, n).first;
    if (!threadIdx.x) {
        int j = blockIdx.y * gridDim.x + blockIdx.x;
        out_id[j] = best.idx;
        out_max[j] = best.val;
    }
}

extern "C" __global__ void gpu_argmax_margin_f32_kernel(
    const float* logits, int n, TopTwo* partials) {
    TopTwo a = scan<true>(logits, n);
    if (!threadIdx.x) partials[blockIdx.x] = a;
}

struct Draft { unsigned id; float margin; };
struct DraftTop2 { unsigned id; float margin; unsigned second_id; };

__device__ __forceinline__ TopTwo merge_toptwo(const TopTwo* partials) {
    TopTwo a = {{-INFINITY, INT_MAX}, {-INFINITY, INT_MAX}};
    for (int i = threadIdx.x; i < Blocks; i += 32) {
        TopTwo b = partials[i];
        consider<true>(a, b.first.val, b.first.idx);
        consider<true>(a, b.second.val, b.second.idx);
    }
    return reduce_warp<true>(a);
}

extern "C" __global__ void gpu_argmax_margin_merge_kernel(
    const TopTwo* partials, Draft* out) {
    TopTwo a = merge_toptwo(partials);
    if (!threadIdx.x) *out = {unsigned(a.first.idx), a.first.val - a.second.val};
}

extern "C" __global__ void gpu_argmax_top2_merge_kernel(
    const TopTwo* partials, DraftTop2* out) {
    TopTwo a = merge_toptwo(partials);
    if (!threadIdx.x)
        *out = {unsigned(a.first.idx), a.first.val - a.second.val, unsigned(a.second.idx)};
}

// Prefix estimates are used solely to predict the exponent of a chunk's
// incoming FP32 sum. The two deltas below encode its exact rounded effect.
struct Chunk {
    unsigned exponent, even, odd;
    float estimate;
};
struct Row {
    float mass[6][8][32];
    unsigned prefix[6];
    float total;
    Chunk chunks[MaxChunks];
};
struct Scratch {
    unsigned ids[8][Blocks];
    float maxima[8][Blocks];
    Row rows[8];
    float residual[256];
};
static_assert(sizeof(Scratch) <= 320 * 1024);

__device__ __forceinline__ ArgMax row_best(const Scratch* s, int row) {
    int lane = threadIdx.x & 31;
    ArgMax a = {-INFINITY, INT_MAX};
    #pragma unroll
    for (int i = lane; i < Blocks; i += 32)
        a = better(a, {s->maxima[row][i], (int)s->ids[row][i]});
    return warp_best(a);
}

extern "C" __global__ void gpu_argmax_merge_kernel(
    const Scratch* s, uint32_t* out_id, float* out_max) {
    ArgMax best = row_best(s, 0);
    if (!threadIdx.x) {
        *out_id = best.idx;
        if (out_max) *out_max = best.val;
    }
}

// Exactly one warp: reuse the single-row reduction, including its tie rule.
extern "C" __global__ void gpu_greedy_verify_kernel(
    const Scratch* s, int k, uint32_t d0, uint32_t d1, uint32_t d2, uint32_t* result) {
    for (int r = 0; r <= k; ++r) {
        uint32_t id = row_best(s, r).idx;
        uint32_t draft = r == 0 ? d0 : r == 1 ? d1 : d2;
        if (r == k || id != draft) {
            if (threadIdx.x == 0) {
                result[0] = r;
                result[1] = id;
            }
            return;
        }
    }
}

// One warp per row (grid.x = rows <= 8): exact argmax IDs for tree/depth-7 greedy verify.
extern "C" __global__ void gpu_argmax_rows_merge_kernel(
    const Scratch* s, int rows, uint32_t* out_ids) {
    int row = blockIdx.x;
    if (row >= rows) return;
    uint32_t id = row_best(s, row).idx;
    if (!threadIdx.x) out_ids[row] = id;
}

// Random123 Philox4x32-10. Counter = (lo, hi, 0, 0); key = (lo, hi).
__device__ __forceinline__ float uniform(uint64_t seed, uint64_t counter) {
    unsigned k0 = seed, k1 = seed >> 32;
    unsigned x = counter, y = counter >> 32, z = 0, w = 0;
    #pragma unroll
    for (int i = 0; i < 10; ++i) {
        unsigned a = __umulhi(z, 0xCD9E8D57u) ^ y ^ k0;
        unsigned b = __umulhi(x, 0xD2511F53u) ^ w ^ k1;
        y = z * 0xCD9E8D57u;
        w = x * 0xD2511F53u;
        x = a;
        z = b;
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    return (float)(x >> 8) * (1.0f / 16777216.0f);
}

extern "C" __global__ void gpu_logits_to_probs_kernel(
    const float* logits, float* probs, int n, float temperature, float top_p,
    const Scratch* s) {
    ArgMax best = row_best(s, blockIdx.y);
    bool greedy = temperature <= 0 || top_p <= 0;
    float scaled = greedy ? 0 : best.val / temperature;
    size_t offset = (size_t)blockIdx.y * n;
    for (int i = blockIdx.x * 256 + threadIdx.x; i < n; i += gridDim.x * 256)
        probs[offset+i] = greedy ? float(i == best.idx) : expf(logits[offset+i] / temperature - scaled);
}

// Keep the original 256-lane summation tree for *every* cutoff decision.
// Evaluate the 31 internal boundaries of a five-bit digit concurrently.
// Weights are in [0,1], so six such digits cover all their float bits.
__device__ __forceinline__ float digit_mass(const Row& r, int digit, int lane) {
    const auto& x = r.mass[digit];
    return ((x[0][lane] + x[4][lane]) + (x[2][lane] + x[6][lane]))
         + ((x[1][lane] + x[5][lane]) + (x[3][lane] + x[7][lane]));
}

__device__ __forceinline__ unsigned cutoff(const Row& r, int digit, float top_p) {
    int lane = threadIdx.x & 31;
    float target = top_p * digit_mass(r, 0, 0);
    unsigned keep = __ballot_sync(Full, lane && digit_mass(r, digit, lane) >= target);
    return r.prefix[digit] | (__popc(keep) << (25 - digit * 5));
}

// The first barrier publishes warp subtotals; the second broadcasts the
// result through separate storage without racing the first warp's reads.
__device__ __forceinline__ float block_sum(float x) {
    __shared__ float sums[8];
    x = warp_sum(x);
    if (!(threadIdx.x & 31)) sums[threadIdx.x / 32] = x;
    __syncthreads();
    __shared__ float total;
    if (threadIdx.x < 32) {
        x = warp_sum(threadIdx.x < 8 ? sums[threadIdx.x] : 0.0f);
        if (!threadIdx.x) total = x;
    }
    __syncthreads();
    return total;
}

extern "C" __global__ void gpu_top_p_digit_kernel(
    const float* probs, int n, float top_p, Scratch* s, int digit) {
    Row& r = s->rows[blockIdx.y];
    unsigned base = digit ? cutoff(r, digit - 1, top_p) : 0;
    // Two CTAs per boundary. Store all eight warp sums so the next
    // digit can combine them in exactly the same order as block_sum.
    int boundary = blockIdx.x / 2;
    int tid = (blockIdx.x % 2) * 128 + threadIdx.x;
    if (!boundary && digit) {
        if (!tid) r.prefix[digit] = base;
        return;
    }
    unsigned limit = base | (boundary << (25 - digit * 5));
    probs += (size_t)blockIdx.y * n;
    float mass = 0;
    #pragma unroll 16
    for (int i = tid; i < n; i += 256) {
        float v = probs[i];
        if (__float_as_uint(v) >= limit) mass += v;
    }
    mass = warp_sum(mass);
    if (!(tid & 31)) r.mass[digit][tid / 32][boundary] = mass;
    if (!boundary && !tid) r.prefix[0] = 0;
}

__device__ __forceinline__ int chunk_width(int n) {
    return max(64, ((n - 1) / MaxChunks / 32 + 1) * 32);
}

// Apply the inclusive cutoff (all equal weights survive), then estimate the
// mass of each contiguous chunk. The non-truncating path is read-only.
extern "C" __global__ void gpu_sample_top_p_kernel(
    float* probs, int n, float top_p, Scratch* s) {
    Row& r = s->rows[blockIdx.y];
    unsigned threshold = top_p < 1 ? cutoff(r, 5, top_p) : 0;
    int width = chunk_width(n), start = blockIdx.x * width;
    probs += (size_t)blockIdx.y * n;
    float x = 0;
    for (int i = start + threadIdx.x; i < min(n, start + width); i += 256) {
        float w = probs[i];
        if (__float_as_uint(w) < threshold) probs[i] = w = 0;
        x += w;
    }
    x = block_sum(x);
    if (!threadIdx.x) r.chunks[blockIdx.x].estimate = x;
}

// FP32 addition of nonnegative numbers is translation invariant by an even
// number of ulps within a binade (round-to-nearest-even). Simulate each
// chunk twice, starting on its predicted exponent's even and odd ulps.
// The finish pass checks the exponent at BOTH ends before using a delta.
extern "C" __global__ void gpu_sample_from_probs_kernel(
    const float* probs, int n, Scratch* s) {
    int lane = threadIdx.x, c = blockIdx.x * 32 + lane;
    int width = chunk_width(n), count = (n - 1) / width + 1;
    Row& r = s->rows[blockIdx.y];
    float estimate = 0;
    for (int i = lane; i < int(blockIdx.x) * 32; i += 32) estimate += r.chunks[i].estimate;
    estimate = warp_sum(estimate);
    float prefix = c < count ? r.chunks[c].estimate : 0;
    #pragma unroll
    for (int d = 1; d < 32; d *= 2) {
        float prev = __shfl_up_sync(Full, prefix, d);
        if (lane >= d) prefix += prev;
    }
    float before = __shfl_up_sync(Full, prefix, 1);
    estimate = __shfl_sync(Full, estimate, 0) + (lane ? before : 0);
    if (c >= count) return;
    unsigned base = __float_as_uint(estimate) & 0x7f800000u;
    float a = __uint_as_float(base), b = __uint_as_float(base + 1);
    probs += (size_t)blockIdx.y * n;
    #pragma unroll 32
    for (int i = c * width; i < min(n, (c + 1) * width); ++i) {
        float w = probs[i];
        a += w;
        b += w;
    }
    r.chunks[c].exponent = base;
    r.chunks[c].even = __float_as_uint(a) - base;
    r.chunks[c].odd = __float_as_uint(b) - (base + 1);
}

struct SpecResult { int32_t accepted; uint32_t next_tok; };

// Compose 32 chunk maps at a time. For instance, the even input to A+B
// gains A.even ulps, then selects B's delta by the new low bit. Stop at
// the first incorrect prediction or exponent crossing and replay just that
// chunk. For sampling, retain the exact prefixes for a binary search.
extern "C" __global__ void gpu_cdf_finish_kernel(
    const float* probs, int n, Scratch* s, uint64_t seed, uint64_t counter,
    uint32_t* token, int k) {
    Row& r = s->rows[blockIdx.y];
    int width = chunk_width(n), count = (n - 1) / width + 1;
    __shared__ float starts[MaxChunks];
    __shared__ Chunk parts[MaxChunks];
    for (int c = threadIdx.x; c < count; c += 256) parts[c] = r.chunks[c];
    __syncthreads();
    int lane = threadIdx.x;
    if (lane >= 32) return;
    probs += (size_t)blockIdx.y * n;
    float sum = 0;
    for (int first = 0; first < count;) {
        int c = first + lane;
        Chunk a = parts[min(c, count - 1)];
        unsigned even = min(a.even, 0x800000u), odd = min(a.odd, 0x800000u);
        #pragma unroll
        for (int d = 1; d < 32; d *= 2) {
            unsigned e = __shfl_up_sync(Full, even, d), o = __shfl_up_sync(Full, odd, d);
            unsigned ne = e + (e & 1 ? odd : even);
            unsigned no = o + (o & 1 ? even : odd);
            if (lane >= d) { even = ne; odd = no; }
        }
        unsigned bits = __float_as_uint(sum);
        unsigned end = bits + (bits & 1 ? odd : even);
        bool valid = (bits & 0x7f800000u) == a.exponent && end < a.exponent + 0x800000u;
        int take = min(count - first, __clz(__brev(__ballot_sync(Full, !valid))));
        unsigned prev = __shfl_up_sync(Full, end, 1);
        if (token && lane <= take && c < count) starts[c] = lane ? __uint_as_float(prev) : sum;
        unsigned last = __shfl_sync(Full, end, max(0, take - 1));
        if (take) sum = __uint_as_float(last);
        first += take;
        if (take < 32 && first < count) {
            int end_i = min(n, (first + 1) * width);
            int i = first++ * width;
            for (; i + 32 <= end_i; i += 32) {
                #pragma unroll
                for (int j = 0; j < 32; ++j) sum += probs[i + j];
            }
            for (; i < end_i; ++i) sum += probs[i];
        }
    }
    __syncwarp();
    if (lane) return;
    if (!token) {
        r.total = sum;
        return;
    }
    // A draft draw also returns max(q). The winning softmax numerator
    // is one and top-p retains it. r.total survives the second CDF pass.
    if (k < 0) token[1] = __float_as_uint(1.0f / r.total);
    if (k > 0) {
        auto result = reinterpret_cast<SpecResult*>(token);
        seed ^= result->accepted == k ? 0x424F4E5553544F4BULL : 0x524553494455414CULL;
        token = &result->next_tok;
    }
    float target = uniform(seed, counter) * sum;
    int lo = 0, hi = count;
    while (lo + 1 < hi) {
        int mid = (lo + hi) / 2;
        if (starts[mid] <= target) lo = mid;
        else hi = mid;
    }
    float cum = starts[lo];
    for (int i = lo * width; i < min(n, (lo + 1) * width); ++i) {
        cum += probs[i];
        if (cum > target) { *token = i; return; }
    }
    for (int i = n - 1; i >= 0; --i) {
        if (probs[i] > 0) { *token = i; return; }
    }
    *token = 0;
}

extern "C" __global__ void gpu_normalize_kernel(float* probs, int n, const Scratch* s) {
    float tm = s->rows[blockIdx.y].total;
    probs += (size_t)blockIdx.y * n;
    for (int i = blockIdx.x * 256 + threadIdx.x; i < n; i += gridDim.x * 256)
        probs[i] = tm > 0 ? probs[i] / tm : 0;
}

__device__ __forceinline__ float proposal(const float* q, int row, int token,
                                           int stride, const int* reverse) {
    int col = reverse ? reverse[token] : token;
    return col < 0 ? 0.0f : q[row * stride + col];
}

// Each of 64 warps replays four lanes of the original residual tree.
// The first k lanes test drafts concurrently, with independent Philox keys.
extern "C" __global__ void gpu_spec_verify_kernel(
    const float* probs, const float* draft_probs, int draft0, int draft1, int draft2,
    int k, int n, int draft_vocab, const int* reverse, uint64_t seed, uint64_t round,
    Scratch* s, SpecResult* out) {
    int lane = threadIdx.x;
    bool reject = false;
    if (lane < k) {
        int d = lane == 0 ? draft0 : lane == 1 ? draft1 : draft2;
        float pd = probs[lane * n + d];
        float qd = proposal(draft_probs, lane, d, draft_vocab, reverse);
        float u = uniform(seed ^ 0x4143434550543030ULL, round * 4 + lane);
        reject = pd <= 0.0f || (qd > 0.0f && u >= fminf(1.0f, pd / qd));
    }
    int accepted = __ffs(__ballot_sync(Full, reject) | (1u << k)) - 1;
    if (!blockIdx.x && !lane) out->accepted = accepted;
    float residual = 0;
    if (accepted < k) {
        int first = blockIdx.x * 4 + (lane & 3);
        for (int base = 0; base < n; base += 8 * 256) {
            int j = base + (lane / 4) * 256 + first;
            int i = accepted * n + j;
            float v = j < n ? fmaxf(0.0f, probs[i] -
                proposal(draft_probs, accepted, j, draft_vocab, reverse)) : 0;
            #pragma unroll
            for (int t = 0; t < 8; ++t)
                residual += __shfl_sync(Full, v, t * 4 + (lane & 3));
        }
    }
    if (lane < 4) s->residual[blockIdx.x * 4 + lane] = residual;
}

// Multi-draft exact rejection sampler supporting k = 1..=7 (M <= 8).
extern "C" __global__ void gpu_spec_verify_multi_kernel(
    const float* probs, const float* draft_probs,
    int d0, int d1, int d2, int d3, int d4, int d5, int d6,
    int k, int n, int draft_vocab, const int* reverse, uint64_t seed, uint64_t round,
    Scratch* s, SpecResult* out) {
    int lane = threadIdx.x;
    bool reject = false;
    if (lane < k) {
        int d = lane == 0 ? d0 : lane == 1 ? d1 : lane == 2 ? d2
              : lane == 3 ? d3 : lane == 4 ? d4 : lane == 5 ? d5 : d6;
        float pd = probs[(size_t)lane * n + d];
        float qd = proposal(draft_probs, lane, d, draft_vocab, reverse);
        float u = uniform(seed ^ 0x4143434550543031ULL, round * 8 + lane);
        reject = pd <= 0.0f || (qd > 0.0f && u >= fminf(1.0f, pd / qd));
    }
    int accepted = __ffs(__ballot_sync(Full, reject) | (1u << k)) - 1;
    if (!blockIdx.x && !lane) out->accepted = accepted;
    float residual = 0;
    if (accepted < k) {
        int first = blockIdx.x * 4 + (lane & 3);
        for (int base = 0; base < n; base += 8 * 256) {
            int j = base + (lane / 4) * 256 + first;
            size_t i = (size_t)accepted * n + j;
            float v = j < n ? fmaxf(0.0f, probs[i] -
                proposal(draft_probs, accepted, j, draft_vocab, reverse)) : 0;
            #pragma unroll
            for (int t = 0; t < 8; ++t)
                residual += __shfl_sync(Full, v, t * 4 + (lane & 3));
        }
    }
    if (lane < 4) s->residual[blockIdx.x * 4 + lane] = residual;
}

extern "C" __global__ void gpu_spec_distribution_kernel(
    const float* probs, const float* draft_probs, int k, int n, int draft_vocab,
    const int* reverse, const Scratch* s,
    const SpecResult* result, float* out) {
    float sum = block_sum(s->residual[threadIdx.x]);
    int row = result->accepted;
    for (int j = blockIdx.x * 256 + threadIdx.x; j < n; j += gridDim.x * 256) {
        int i = row * n + j;
        float p = probs[i];
        out[j] = row < k && sum > 0 ? fmaxf(0.0f, p -
            proposal(draft_probs, row, j, draft_vocab, reverse)) / sum : p;
    }
}

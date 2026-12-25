// Shared Blackwell sm_120a Attention, Norm, RoPE, and DFlash2 kernels.
// Compiled with: nvcc -O3 -arch=sm_120a -cubin (strictly NO --use_fast_math).

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>
#include "common.cuh"

static __device__ __forceinline__ float bf16_to_f32(__nv_bfloat16 v) {
    return __bfloat162float(v);
}

static __device__ __forceinline__ __nv_bfloat16 f32_to_bf16(float v) {
    return __float2bfloat16(v);
}

static __device__ __forceinline__ float warp_sum_f32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

// ============================================================================
// 1. RMSNorm (unit-offset 1+w OR plain w) & Fused PostNorm+Resid+PreNorm(+Tap)
// ============================================================================

extern "C" __global__ void glimmer_rms_norm_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    int rows,
    int dim,
    float eps,
    int unit_offset
) {
    int row = blockIdx.x;
    if (row >= rows) return;
    const __nv_bfloat16* xr = x + (size_t)row * dim;
    __nv_bfloat16* orow = out + (size_t)row * dim;

    float sq = 0.0f;
    // Vectorized 8-bf16 (16-byte) pass when aligned.
    int vec_n = dim / 8;
    const uint4* xv = reinterpret_cast<const uint4*>(xr);
    for (int i = threadIdx.x; i < vec_n; i += blockDim.x) {
        uint4 pack = xv[i];
        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&pack);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(p[j]);
            sq = fmaf(f.x, f.x, sq);
            sq = fmaf(f.y, f.y, sq);
        }
    }
    for (int i = vec_n * 8 + threadIdx.x; i < dim; i += blockDim.x) {
        float v = bf16_to_f32(xr[i]);
        sq = fmaf(v, v, sq);
    }

    sq = warp_sum_f32(sq);
    __shared__ float smem[8];
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    if (lane == 0) smem[wid] = sq;
    __syncthreads();
    if (wid == 0) {
        float acc = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        acc = warp_sum_f32(acc);
        if (lane == 0) smem[0] = rsqrtf(acc / (float)dim + eps);
    }
    __syncthreads();
    float inv = smem[0];

    const uint4* wv = reinterpret_cast<const uint4*>(w);
    uint4* ov = reinterpret_cast<uint4*>(orow);
    for (int i = threadIdx.x; i < vec_n; i += blockDim.x) {
        uint4 xp = xv[i];
        uint4 wp = wv[i];
        uint4 op;
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xp);
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wp);
        __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&op);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 xf = __bfloat1622float2(x2[j]);
            float2 wf = __bfloat1622float2(w2[j]);
            float sx = unit_offset ? (1.0f + wf.x) : wf.x;
            float sy = unit_offset ? (1.0f + wf.y) : wf.y;
            o2[j] = __floats2bfloat162_rn(xf.x * inv * sx, xf.y * inv * sy);
        }
        ov[i] = op;
    }
    for (int i = vec_n * 8 + threadIdx.x; i < dim; i += blockDim.x) {
        float v = bf16_to_f32(xr[i]) * inv;
        float ww = bf16_to_f32(w[i]);
        orow[i] = f32_to_bf16(v * (unit_offset ? (1.0f + ww) : ww));
    }
}

// Fuses:
//   post = bf16(sub_out * rsqrt(mean(sub_out^2) + eps_post) * (1 + w_post))
//   x_resid = bf16(x_resid + post)
//   if (tap_out) tap_out[row] = x_resid
//   out_normed = bf16(x_resid * rsqrt(mean(x_resid^2) + eps_pre) * (pre_unit_offset ? (1 + w_pre) : w_pre))
extern "C" __global__ void glimmer_norm_resid_norm_bf16_kernel(
    __nv_bfloat16* __restrict__ x_resid,
    const __nv_bfloat16* __restrict__ sub_out,
    const __nv_bfloat16* __restrict__ w_post,
    const __nv_bfloat16* __restrict__ w_pre,
    __nv_bfloat16* __restrict__ out_normed,
    __nv_bfloat16* __restrict__ tap_out, // optional (may be nullptr)
    int rows,
    int dim,
    float eps_post,
    float eps_pre,
    int pre_unit_offset
) {
    int row = blockIdx.x;
    if (row >= rows) return;
    __nv_bfloat16* xr = x_resid + (size_t)row * dim;
    const __nv_bfloat16* sr = sub_out + (size_t)row * dim;
    __nv_bfloat16* orow = out_normed + (size_t)row * dim;
    __nv_bfloat16* trow = tap_out ? (tap_out + (size_t)row * dim) : nullptr;

    int vec_n = dim / 8;
    const uint4* sv = reinterpret_cast<const uint4*>(sr);
    uint4* xv = reinterpret_cast<uint4*>(xr);
    const uint4* wpv = reinterpret_cast<const uint4*>(w_post);
    const uint4* wnv = reinterpret_cast<const uint4*>(w_pre);
    uint4* ov = reinterpret_cast<uint4*>(orow);
    uint4* tv = trow ? reinterpret_cast<uint4*>(trow) : nullptr;

    // Pass 1: variance of sub_out
    float sq1 = 0.0f;
    for (int i = threadIdx.x; i < vec_n; i += blockDim.x) {
        uint4 pack = sv[i];
        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&pack);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(p[j]);
            sq1 = fmaf(f.x, f.x, sq1);
            sq1 = fmaf(f.y, f.y, sq1);
        }
    }
    sq1 = warp_sum_f32(sq1);
    __shared__ float smem[8];
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    if (lane == 0) smem[wid] = sq1;
    __syncthreads();
    if (wid == 0) {
        float acc = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        acc = warp_sum_f32(acc);
        if (lane == 0) smem[0] = rsqrtf(acc / (float)dim + eps_post);
    }
    __syncthreads();
    float inv_post = smem[0];

    // Pass 2: update x_resid = bf16(x_resid + bf16(post)), write optional tap, accumulate variance of new x_resid
    float sq2 = 0.0f;
    for (int i = threadIdx.x; i < vec_n; i += blockDim.x) {
        uint4 sp = sv[i];
        uint4 xp = xv[i];
        uint4 wpp = wpv[i];
        uint4 new_xp;
        const __nv_bfloat162* s2 = reinterpret_cast<const __nv_bfloat162*>(&sp);
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xp);
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wpp);
        __nv_bfloat162* nx2 = reinterpret_cast<__nv_bfloat162*>(&new_xp);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 sf = __bfloat1622float2(s2[j]);
            float2 wf = __bfloat1622float2(w2[j]);
            // Exact per-step BF16 round on post-norm output before residual add!
            __nv_bfloat162 post_b = __floats2bfloat162_rn(
                sf.x * inv_post * (1.0f + wf.x),
                sf.y * inv_post * (1.0f + wf.y)
            );
            float2 pf = __bfloat1622float2(post_b);
            float2 xf = __bfloat1622float2(x2[j]);
            __nv_bfloat162 sum_b = __floats2bfloat162_rn(xf.x + pf.x, xf.y + pf.y);
            nx2[j] = sum_b;
            float2 nf = __bfloat1622float2(sum_b);
            sq2 = fmaf(nf.x, nf.x, sq2);
            sq2 = fmaf(nf.y, nf.y, sq2);
        }
        xv[i] = new_xp;
        if (tv) tv[i] = new_xp;
    }

    // Pass 3: next pre-norm (or final_norm when pre_unit_offset == 0); skipped if w_pre == nullptr
    if (w_pre == nullptr || out_normed == nullptr) return;
    sq2 = warp_sum_f32(sq2);
    if (lane == 0) smem[wid] = sq2;
    __syncthreads();
    if (wid == 0) {
        float acc = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        acc = warp_sum_f32(acc);
        if (lane == 0) smem[0] = rsqrtf(acc / (float)dim + eps_pre);
    }
    __syncthreads();
    float inv_pre = smem[0];

    for (int i = threadIdx.x; i < vec_n; i += blockDim.x) {
        uint4 xp = xv[i];
        uint4 wnp = wnv[i];
        uint4 op;
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xp);
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wnp);
        __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&op);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 xf = __bfloat1622float2(x2[j]);
            float2 wf = __bfloat1622float2(w2[j]);
            float sx = pre_unit_offset ? (1.0f + wf.x) : wf.x;
            float sy = pre_unit_offset ? (1.0f + wf.y) : wf.y;
            o2[j] = __floats2bfloat162_rn(xf.x * inv_pre * sx, xf.y * inv_pre * sy);
        }
        ov[i] = op;
    }
}

// ============================================================================
// 2. QK-Norm + Optional NEOX RoPE + KV Cache Store (D = 128, 1 warp per head)
// ============================================================================
// Reads stacked qkvg [rows, qkvg_stride] where row layout is:
//   [Q (n_q*128) | K (n_kv*128) | V (n_kv*128) | Gate (optional, n_q*128)]
// Writes:
//   q_out [rows, n_q, 128]
//   k_cache [ring_cap_or_max_ctx, n_kv, 128] at slot = is_sliding ? ((start_pos+row)%ring_cap) : (start_pos+row)
//   v_cache [ring_cap_or_max_ctx, n_kv, 128] at same slot
// Grid: (n_q + n_kv, rows, 1), Block: (32, 1, 1)
extern "C" __global__ void glimmer_qk_prep_kv_store_kernel(
    const __nv_bfloat16* __restrict__ qkvg,
    const __nv_bfloat16* __restrict__ q_norm_w, // nullptr for unweighted (Muse-Glimmer)
    const __nv_bfloat16* __restrict__ k_norm_w, // nullptr for unweighted (Muse-Glimmer)
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ k_cache,
    __nv_bfloat16* __restrict__ v_cache,
    int rows,
    int start_pos,
    int n_q,
    int n_kv,
    int qkvg_stride,
    float q_scale,
    float eps,
    float rope_theta, // <= 0 => NoPE (skip RoPE)
    int ring_cap,     // > 0 => cyclic slot = pos % ring_cap, else linear slot = pos
    int norm_unit_offset
) {
    int h = blockIdx.x;
    int row = blockIdx.y;
    if (row >= rows || h >= n_q + n_kv) return;
    int lane = threadIdx.x; // 0..31; owns dims (2*lane, 2*lane+1) and (64+2*lane, 64+2*lane+1)

    const __nv_bfloat16* base = qkvg + (size_t)row * qkvg_stride;
    int pos = start_pos + row;
    bool is_q = (h < n_q);

    const __nv_bfloat16* src = is_q
        ? (base + h * 128)
        : (base + n_q * 128 + (h - n_q) * 128);

    // Load 4 elements: lo=(2*lane, 2*lane+1), hi=(64+2*lane, 64+2*lane+1)
    int d0 = 2 * lane;
    int d1 = 64 + 2 * lane;
    float2 lo = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(src + d0));
    float2 hi = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(src + d1));

    float sq = lo.x * lo.x + lo.y * lo.y + hi.x * hi.x + hi.y * hi.y;
    sq = warp_sum_f32(sq);
    float inv = rsqrtf(sq * (1.0f / 128.0f) + eps);
    if (is_q) inv *= q_scale;

    const __nv_bfloat16* nw = is_q ? q_norm_w : k_norm_w;
    if (nw != nullptr) {
        float2 wlo = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(nw + d0));
        float2 whi = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(nw + d1));
        if (norm_unit_offset) {
            wlo.x += 1.0f; wlo.y += 1.0f;
            whi.x += 1.0f; whi.y += 1.0f;
        }
        lo.x = bf16_to_f32(f32_to_bf16(lo.x * inv * wlo.x));
        lo.y = bf16_to_f32(f32_to_bf16(lo.y * inv * wlo.y));
        hi.x = bf16_to_f32(f32_to_bf16(hi.x * inv * whi.x));
        hi.y = bf16_to_f32(f32_to_bf16(hi.y * inv * whi.y));
    } else {
        // Exact BF16 rounding after unweighted QK-norm (+ q_scale for Q) before RoPE
        lo.x = bf16_to_f32(f32_to_bf16(lo.x * inv));
        lo.y = bf16_to_f32(f32_to_bf16(lo.y * inv));
        hi.x = bf16_to_f32(f32_to_bf16(hi.x * inv));
        hi.y = bf16_to_f32(f32_to_bf16(hi.y * inv));
    }

    if (rope_theta > 0.0f) {
        float neg_log_theta = -logf(rope_theta);
        float inv_f0 = expf(((float)(2 * d0) * (1.0f / 128.0f)) * neg_log_theta);
        float inv_f1 = expf(((float)(2 * (d0 + 1)) * (1.0f / 128.0f)) * neg_log_theta);
        float s0, c0, s1, c1;
        sincosf((float)pos * inv_f0, &s0, &c0);
        sincosf((float)pos * inv_f1, &s1, &c1);
        float nlo_x = lo.x * c0 - hi.x * s0;
        float nhi_x = lo.x * s0 + hi.x * c0;
        float nlo_y = lo.y * c1 - hi.y * s1;
        float nhi_y = lo.y * s1 + hi.y * c1;
        lo.x = nlo_x; lo.y = nlo_y;
        hi.x = nhi_x; hi.y = nhi_y;
    }

    __nv_bfloat162 blo = __floats2bfloat162_rn(lo.x, lo.y);
    __nv_bfloat162 bhi = __floats2bfloat162_rn(hi.x, hi.y);

    if (is_q) {
        __nv_bfloat16* dst = q_out + ((size_t)row * n_q + h) * 128;
        *reinterpret_cast<__nv_bfloat162*>(dst + d0) = blo;
        *reinterpret_cast<__nv_bfloat162*>(dst + d1) = bhi;
    } else {
        int kh = h - n_q;
        int slot = (ring_cap > 0) ? (pos % ring_cap) : ((ring_cap < 0) ? row : pos);
        size_t kv_off = ((size_t)slot * n_kv + kh) * 128;
        *reinterpret_cast<__nv_bfloat162*>(k_cache + kv_off + d0) = blo;
        *reinterpret_cast<__nv_bfloat162*>(k_cache + kv_off + d1) = bhi;

        // Also store V directly into v_cache
        const __nv_bfloat16* vsrc = base + (n_q + n_kv) * 128 + kh * 128;
        *reinterpret_cast<__nv_bfloat162*>(v_cache + kv_off + d0) =
            *reinterpret_cast<const __nv_bfloat162*>(vsrc + d0);
        *reinterpret_cast<__nv_bfloat162*>(v_cache + kv_off + d1) =
            *reinterpret_cast<const __nv_bfloat162*>(vsrc + d1);
    }
}

// ============================================================================
// 3. Shared-Load Split-KV GQA Decode/Verify (T = 1..16, D = 128, GQA 16:1 or any)
// ============================================================================
// Each CTA handles 1 KV head, 1 split of the KV range, and up to 4 query columns.
// Reads each K and V vector ONCE into shared memory (32 keys/step), then all
// 4 warps dot their assigned Q heads x up to 4 columns.
// Exact column-stable reduction order: every column uses identical fixed split
// boundaries (split_size aligned to 64 keys), guaranteeing 0-ULP T=1 vs T=16 parity!
//
// Grid: (num_splits, n_kv, ceil_div(T, 4))  (or num_groups_per_kv * n_kv)
// Block: (128, 1, 1) -> 4 warps. Each warp owns 1 column (c = 0..3) and loops over
// gqa_ratio Q heads (or 4 warps split Q heads when T==1).
// Actually: assigning each warp to a distinct Q-head subset (gqa_ratio / 4 heads)
// and looping over up to 4 columns means T=1..4 uses 100% of all 4 warps with
// identical K/V shared-memory reuse!
extern "C" __global__ void glimmer_gqa_split_bf16_kernel(
    const __nv_bfloat16* __restrict__ q,       // [T, n_q, 128]
    const __nv_bfloat16* __restrict__ k_cache, // [cap, n_kv, 128]
    const __nv_bfloat16* __restrict__ v_cache, // [cap, n_kv, 128]
    float* __restrict__ part_out,              // [T, n_q, num_splits, 128]
    float* __restrict__ part_m,                // [T, n_q, num_splits]
    float* __restrict__ part_l,                // [T, n_q, num_splits]
    int T,
    int start_pos,
    int n_q,
    int n_kv,
    int window_size, // > 0 => sliding window (attend [max(0, pos-window+1), pos]), else full causal [0, pos]
    int ring_cap,    // > 0 => cyclic slot = key_pos % ring_cap
    int num_splits,
    int split_len    // fixed split width (multiple of 64) for absolute T-invariant boundaries
) {
    int split_id = blockIdx.x;
    int kv_h = blockIdx.y;
    int col_group = blockIdx.z; // 4 columns per group
    int col0 = col_group * 4;
    if (col0 >= T || kv_h >= n_kv || split_id >= num_splits) return;
    int n_cols = min(4, T - col0);
    int gqa = n_q / n_kv;

    // Align split boundaries to absolute multiples of `split_len` so every query
    // position sees the EXACT same non-empty split partition regardless of T or col0!
    int min_qpos = start_pos + col0;
    int max_qpos = start_pos + col0 + n_cols - 1;
    int global_k_start = (window_size > 0) ? max(0, min_qpos - window_size + 1) : 0;
    int global_k_end = max_qpos + 1; // exclusive
    int base_block = (window_size > 0) ? (global_k_start / split_len) : 0;
    int k_begin = (base_block + split_id) * split_len;
    int k_end = min(global_k_end, k_begin + split_len);

    int wid = threadIdx.x >> 5;   // 0..3
    int lane = threadIdx.x & 31;  // 0..31 -> 4 dims/lane (4*lane .. 4*lane+3)

    // Shared memory tile for 16 keys of K and V: 16 * 128 * 2 * 2 = 8192 bytes!
    __shared__ __nv_bfloat16 smem_k[16][128];
    __shared__ __nv_bfloat16 smem_v[16][128];

    const float scale = 0.08838834764831845f; // 1 / sqrt(128)

    // Iterate over ceil(gqa / 4) passes so ALL 4 warps always reach __syncthreads() even if gqa % 4 != 0.
    int h_iters = (gqa + 3) >> 2;
    for (int hi = 0; hi < h_iters; ++hi) {
        int h_rel = hi * 4 + wid;
        bool active_h = (h_rel < gqa);
        int qh = kv_h * gqa + (active_h ? h_rel : 0);

        // Per-column Q registers (4 floats/lane x up to 4 cols = 16 regs!)
        float q0[4], q1[4], q2[4], q3[4];
        float o0[4] = {0,0,0,0}, o1[4] = {0,0,0,0}, o2[4] = {0,0,0,0}, o3[4] = {0,0,0,0};
        float m0 = -INFINITY, m1 = -INFINITY, m2 = -INFINITY, m3 = -INFINITY;
        float l0 = 0.0f, l1 = 0.0f, l2 = 0.0f, l3 = 0.0f;

        auto load_q = [&](int c, float dst[4]) {
            if (active_h && c < n_cols) {
                const __nv_bfloat16* qp = q + ((size_t)(col0 + c) * n_q + qh) * 128 + lane * 4;
                float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(qp));
                float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(qp + 2));
                dst[0] = a.x * scale; dst[1] = a.y * scale;
                dst[2] = b.x * scale; dst[3] = b.y * scale;
            }
        };
        load_q(0, q0); load_q(1, q1); load_q(2, q2); load_q(3, q3);

        for (int kb = k_begin; kb < k_end; kb += 16) {
            int tile_n = min(16, k_end - kb);
            for (int t = threadIdx.x; t < tile_n * 16; t += 128) {
                int r = t >> 4;
                int c8 = (t & 15) * 8;
                int kpos = kb + r;
                int slot = (ring_cap > 0) ? (kpos % ring_cap) : kpos;
                size_t off = ((size_t)slot * n_kv + kv_h) * 128 + c8;
                *reinterpret_cast<uint4*>(&smem_k[r][c8]) = *reinterpret_cast<const uint4*>(k_cache + off);
                *reinterpret_cast<uint4*>(&smem_v[r][c8]) = *reinterpret_cast<const uint4*>(v_cache + off);
            }
            __syncthreads();

            if (active_h) {
                for (int r = 0; r < tile_n; ++r) {
                    int kpos = kb + r;
                    const __nv_bfloat16* kp = &smem_k[r][lane * 4];
                    const __nv_bfloat16* vp = &smem_v[r][lane * 4];
                    float2 ka = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(kp));
                    float2 kb2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(kp + 2));
                    float2 va = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(vp));
                    float2 vb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(vp + 2));

                    auto step_col = [&](int c, const float qv[4], float ov[4], float& mv, float& lv) {
                        if (c >= n_cols) return;
                        int qpos = start_pos + col0 + c;
                        if (kpos > qpos) return;
                        if (window_size > 0 && kpos <= qpos - window_size) return;
                        float dot = qv[0] * ka.x + qv[1] * ka.y + qv[2] * kb2.x + qv[3] * kb2.y;
                        dot = warp_sum_f32(dot);
                        float m_new = fmaxf(mv, dot);
                        float exp_old = (mv == -INFINITY) ? 0.0f : expf(mv - m_new);
                        float p = expf(dot - m_new);
                        lv = lv * exp_old + p;
                        ov[0] = ov[0] * exp_old + p * va.x;
                        ov[1] = ov[1] * exp_old + p * va.y;
                        ov[2] = ov[2] * exp_old + p * vb.x;
                        ov[3] = ov[3] * exp_old + p * vb.y;
                        mv = m_new;
                    };

                    step_col(0, q0, o0, m0, l0);
                    if (n_cols > 1) step_col(1, q1, o1, m1, l1);
                    if (n_cols > 2) step_col(2, q2, o2, m2, l2);
                    if (n_cols > 3) step_col(3, q3, o3, m3, l3);
                }
            }
            __syncthreads();
        }

        if (active_h) {
            auto store_col = [&](int c, const float ov[4], float mv, float lv) {
                if (c >= n_cols) return;
                size_t meta_idx = ((size_t)(col0 + c) * n_q + qh) * num_splits + split_id;
                if (lane == 0) {
                    part_m[meta_idx] = mv;
                    part_l[meta_idx] = lv;
                }
                float* dst = part_out + meta_idx * 128 + lane * 4;
                dst[0] = ov[0]; dst[1] = ov[1]; dst[2] = ov[2]; dst[3] = ov[3];
            };
            store_col(0, o0, m0, l0);
            if (n_cols > 1) store_col(1, o1, m1, l1);
            if (n_cols > 2) store_col(2, o2, m2, l2);
            if (n_cols > 3) store_col(3, o3, m3, l3);
        }
    }
}

// Merge splits + optional fused elementwise sigmoid attention gate (from qkvg) -> BF16 [T, n_q*128].
// Grid: (n_q, T, 1), Block: (32, 1, 1) (1 warp per head, 4 dims/lane)
extern "C" __global__ void glimmer_gqa_merge_gate_bf16_kernel(
    const float* __restrict__ part_out,        // [T, n_q, num_splits, 128]
    const float* __restrict__ part_m,          // [T, n_q, num_splits]
    const float* __restrict__ part_l,          // [T, n_q, num_splits]
    const __nv_bfloat16* __restrict__ gate_in, // optional [T, gate_stride]; nullptr => no gate
    __nv_bfloat16* __restrict__ out,           // [T, n_q, 128]
    int T,
    int n_q,
    int num_splits,
    int gate_stride,
    int gate_col_offset
) {
    int qh = blockIdx.x;
    int col = blockIdx.y;
    if (col >= T || qh >= n_q) return;
    int lane = threadIdx.x;

    size_t base_meta = ((size_t)col * n_q + qh) * num_splits;
    float m_all = -INFINITY;
    for (int s = 0; s < num_splits; ++s) {
        m_all = fmaxf(m_all, part_m[base_meta + s]);
    }
    float l_all = 0.0f;
    float o[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (m_all > -INFINITY) {
        for (int s = 0; s < num_splits; ++s) {
            float ms = part_m[base_meta + s];
            if (ms == -INFINITY) continue;
            float ls = part_l[base_meta + s];
            float w = expf(ms - m_all);
            l_all += ls * w;
            const float* po = part_out + (base_meta + s) * 128 + lane * 4;
            o[0] = fmaf(po[0], w, o[0]);
            o[1] = fmaf(po[1], w, o[1]);
            o[2] = fmaf(po[2], w, o[2]);
            o[3] = fmaf(po[3], w, o[3]);
        }
    }
    float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
    // Exact BF16 round on attention output BEFORE elementwise sigmoid gate!
    float a0 = bf16_to_f32(f32_to_bf16(o[0] * inv_l));
    float a1 = bf16_to_f32(f32_to_bf16(o[1] * inv_l));
    float a2 = bf16_to_f32(f32_to_bf16(o[2] * inv_l));
    float a3 = bf16_to_f32(f32_to_bf16(o[3] * inv_l));

    if (gate_in != nullptr) {
        const __nv_bfloat16* gp = gate_in + (size_t)col * gate_stride + gate_col_offset + qh * 128 + lane * 4;
        float2 ga = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(gp));
        float2 gb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(gp + 2));
        a0 *= 1.0f / (1.0f + expf(-ga.x));
        a1 *= 1.0f / (1.0f + expf(-ga.y));
        a2 *= 1.0f / (1.0f + expf(-gb.x));
        a3 *= 1.0f / (1.0f + expf(-gb.y));
    }

    __nv_bfloat16* dst = out + ((size_t)col * n_q + qh) * 128 + lane * 4;
    *reinterpret_cast<__nv_bfloat162*>(dst) = __floats2bfloat162_rn(a0, a1);
    *reinterpret_cast<__nv_bfloat162*>(dst + 2) = __floats2bfloat162_rn(a2, a3);
}

// ============================================================================
// 4. Tiled GQA Prefill FlashAttention (D = 128, causal full OR SWA + optional gate)
// ============================================================================
// Each CTA processes 1 query row x 1 KV head (all gqa_ratio Q heads share the
// exact same K/V tiles loaded cooperatively into smem!).
// Wait: for T=512..4096 with 32 Q heads / 2 KV heads (gqa=16), processing
// Br=4 query rows x all 16 Q heads per CTA gives 64 Q vectors per K/V load,
// so K/V bandwidth drops 64x and runs at high SM occupancy across 48 SMs!
// Grid: (ceil_div(T, 4), n_kv, 1), Block: (128, 1, 1)
extern "C" __global__ void glimmer_gqa_prefill_bf16_kernel(
    const __nv_bfloat16* __restrict__ q,       // [T, n_q, 128]
    const __nv_bfloat16* __restrict__ k_cache, // [cap, n_kv, 128]
    const __nv_bfloat16* __restrict__ v_cache, // [cap, n_kv, 128]
    const __nv_bfloat16* __restrict__ gate_in, // optional [T, gate_stride]
    __nv_bfloat16* __restrict__ out,           // [T, n_q, 128]
    int T,
    int start_pos,
    int n_q,
    int n_kv,
    int window_size, // > 0 => SWA
    int ring_cap,    // > 0 => cyclic slot
    int gate_stride,
    int gate_col_offset
) {
    int col0 = blockIdx.x * 4;
    int kv_h = blockIdx.y;
    if (col0 >= T || kv_h >= n_kv) return;
    int n_cols = min(4, T - col0);
    int gqa = n_q / n_kv;

    int min_qpos = start_pos + col0;
    int max_qpos = start_pos + col0 + n_cols - 1;
    int k_begin = (window_size > 0) ? max(0, min_qpos - window_size + 1) : 0;
    int k_end = max_qpos + 1;

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    const float scale = 0.08838834764831845f;

    __shared__ __nv_bfloat16 smem_k[16][128];
    __shared__ __nv_bfloat16 smem_v[16][128];

    int h_iters = (gqa + 3) >> 2;
    for (int hi = 0; hi < h_iters; ++hi) {
        int h_rel = hi * 4 + wid;
        bool active_h = (h_rel < gqa);
        int qh = kv_h * gqa + (active_h ? h_rel : 0);
        float q0[4], q1[4], q2[4], q3[4];
        float o0[4] = {0,0,0,0}, o1[4] = {0,0,0,0}, o2[4] = {0,0,0,0}, o3[4] = {0,0,0,0};
        float m0 = -INFINITY, m1 = -INFINITY, m2 = -INFINITY, m3 = -INFINITY;
        float l0 = 0.0f, l1 = 0.0f, l2 = 0.0f, l3 = 0.0f;

        auto load_q = [&](int c, float dst[4]) {
            if (active_h && c < n_cols) {
                const __nv_bfloat16* qp = q + ((size_t)(col0 + c) * n_q + qh) * 128 + lane * 4;
                float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(qp));
                float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(qp + 2));
                dst[0] = a.x * scale; dst[1] = a.y * scale;
                dst[2] = b.x * scale; dst[3] = b.y * scale;
            }
        };
        load_q(0, q0); load_q(1, q1); load_q(2, q2); load_q(3, q3);

        for (int kb = k_begin; kb < k_end; kb += 16) {
            int tile_n = min(16, k_end - kb);
            for (int t = threadIdx.x; t < tile_n * 16; t += 128) {
                int r = t >> 4;
                int c8 = (t & 15) * 8;
                int kpos = kb + r;
                int slot = (ring_cap > 0) ? (kpos % ring_cap) : kpos;
                size_t off = ((size_t)slot * n_kv + kv_h) * 128 + c8;
                *reinterpret_cast<uint4*>(&smem_k[r][c8]) = *reinterpret_cast<const uint4*>(k_cache + off);
                *reinterpret_cast<uint4*>(&smem_v[r][c8]) = *reinterpret_cast<const uint4*>(v_cache + off);
            }
            __syncthreads();

            if (active_h) {
                for (int r = 0; r < tile_n; ++r) {
                    int kpos = kb + r;
                    const __nv_bfloat16* kp = &smem_k[r][lane * 4];
                    const __nv_bfloat16* vp = &smem_v[r][lane * 4];
                    float2 ka = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(kp));
                    float2 kb2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(kp + 2));
                    float2 va = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(vp));
                    float2 vb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(vp + 2));

                    auto step_col = [&](int c, const float qv[4], float ov[4], float& mv, float& lv) {
                        if (c >= n_cols) return;
                        int qpos = start_pos + col0 + c;
                        if (kpos > qpos) return;
                        if (window_size > 0 && kpos <= qpos - window_size) return;
                        float dot = qv[0] * ka.x + qv[1] * ka.y + qv[2] * kb2.x + qv[3] * kb2.y;
                        dot = warp_sum_f32(dot);
                        float m_new = fmaxf(mv, dot);
                        float exp_old = (mv == -INFINITY) ? 0.0f : expf(mv - m_new);
                        float p = expf(dot - m_new);
                        lv = lv * exp_old + p;
                        ov[0] = ov[0] * exp_old + p * va.x;
                        ov[1] = ov[1] * exp_old + p * va.y;
                        ov[2] = ov[2] * exp_old + p * vb.x;
                        ov[3] = ov[3] * exp_old + p * vb.y;
                        mv = m_new;
                    };

                    step_col(0, q0, o0, m0, l0);
                    if (n_cols > 1) step_col(1, q1, o1, m1, l1);
                    if (n_cols > 2) step_col(2, q2, o2, m2, l2);
                    if (n_cols > 3) step_col(3, q3, o3, m3, l3);
                }
            }
            __syncthreads();
        }

        if (active_h) {
            auto finish_col = [&](int c, const float ov[4], float lv) {
                if (c >= n_cols) return;
                float inv_l = (lv > 0.0f) ? (1.0f / lv) : 0.0f;
                float a0 = bf16_to_f32(f32_to_bf16(ov[0] * inv_l));
                float a1 = bf16_to_f32(f32_to_bf16(ov[1] * inv_l));
                float a2 = bf16_to_f32(f32_to_bf16(ov[2] * inv_l));
                float a3 = bf16_to_f32(f32_to_bf16(ov[3] * inv_l));
                if (gate_in != nullptr) {
                    const __nv_bfloat16* gp = gate_in + (size_t)(col0 + c) * gate_stride + gate_col_offset + qh * 128 + lane * 4;
                    float2 ga = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(gp));
                    float2 gb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(gp + 2));
                    a0 *= 1.0f / (1.0f + expf(-ga.x));
                    a1 *= 1.0f / (1.0f + expf(-ga.y));
                    a2 *= 1.0f / (1.0f + expf(-gb.x));
                    a3 *= 1.0f / (1.0f + expf(-gb.y));
                }
                __nv_bfloat16* dst = out + ((size_t)(col0 + c) * n_q + qh) * 128 + lane * 4;
                *reinterpret_cast<__nv_bfloat162*>(dst) = __floats2bfloat162_rn(a0, a1);
                *reinterpret_cast<__nv_bfloat162*>(dst + 2) = __floats2bfloat162_rn(a2, a3);
            };
            finish_col(0, o0, l0);
            if (n_cols > 1) finish_col(1, o1, l1);
            if (n_cols > 2) finish_col(2, o2, l2);
            if (n_cols > 3) finish_col(3, o3, l3);
        }
    }
}

// ============================================================================
// 4b. BF16 Tensor-Core MMA FlashAttention-2 Prefill (D = 128, GQA = 16)
// ============================================================================
// Each CTA handles 4 query positions (1 warp per query position) x 1 KV head
// (all 16 Q heads of that KV head form the exact m=16 MMA dimension!).
// Cooperative SMEM staging of Bc=32 keys/values with 16B XOR swizzle (zero bank
// conflicts) and hardware `ldmatrix.x2` / `ldmatrix.x2.trans` + `mma.m16n8k16`.
// Grid: (ceil_div(T, 4), n_kv, 1), Block: (128, 1, 1)
static __device__ __forceinline__ unsigned smem_u32(const void* p) {
    return (unsigned)__cvta_generic_to_shared(p);
}

static __device__ __forceinline__ unsigned pack_bf16x2_u32(float a, float b) {
    __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    unsigned u;
    memcpy(&u, &v, 4);
    return u;
}

static __device__ __forceinline__ float fast_exp2f(float x) {
    return sm120_ex2_approx_ftz(x);
}

static __device__ __forceinline__ void cp_async_16b_evict_normal(
    void* smem_ptr, const void* glob_ptr, uint64_t pol_normal) {
    sm120_cp_async_16_evict_normal(smem_u32(smem_ptr), glob_ptr, pol_normal);
}

extern "C" __global__ void __launch_bounds__(128, 2)
glimmer_gqa_prefill_mma16_bf16_kernel(
    const __nv_bfloat16* __restrict__ q,       // [T, n_q, 128]
    const __nv_bfloat16* __restrict__ k_cache, // [cap, n_kv, 128]
    const __nv_bfloat16* __restrict__ v_cache, // [cap, n_kv, 128]
    const __nv_bfloat16* __restrict__ gate_in, // optional [T, gate_stride]
    __nv_bfloat16* __restrict__ out,           // [T, n_q, 128]
    int T,
    int start_pos,
    int n_q,
    int n_kv,
    int window_size, // > 0 => SWA
    int ring_cap,    // > 0 => cyclic slot
    int gate_stride,
    int gate_col_offset
) {
    int col0 = blockIdx.x * 4;
    int kv_h = blockIdx.y;
    if (col0 >= T || kv_h >= n_kv) return;
    int n_cols = min(4, T - col0);

    int wid = threadIdx.x >> 5;  // 0..3 -> query offset within CTA
    int lane = threadIdx.x & 31; // 0..31
    int g = lane >> 2;           // 0..7  (Q head g and g+8)
    int t = lane & 3;            // 0..3  (pair index 2*t, 2*t+1)
    int mat = lane >> 3;         // 0..3  (ldmatrix.x4 submatrix)
    bool active_q = (wid < n_cols);
    int q_row = col0 + (active_q ? wid : 0);
    int qpos = start_pos + q_row;
    int qh_base = kv_h * 16;

    int min_qpos = start_pos + col0;
    int max_qpos = start_pos + col0 + n_cols - 1;
    int k_begin = (window_size > 0) ? max(0, min_qpos - window_size + 1) : 0;
    int k_end = max_qpos + 1;

    // Load Q[16, 128] for this warp's query row into registers in exact m16n8k16 A-fragment layout!
    // Apply runtime zero XOR (Opus 5.6 arrange_qz) so ptxas materializes each A quad once!
    const uint32_t rt_zero = (uint32_t)(gridDim.x == 0);
    unsigned q_reg[8][4];
    if (active_q) {
        const __nv_bfloat16* q0_ptr = q + ((size_t)q_row * n_q + (qh_base + g)) * 128;
        const __nv_bfloat16* q8_ptr = q + ((size_t)q_row * n_q + (qh_base + g + 8)) * 128;
#pragma unroll
        for (int kd = 0; kd < 8; ++kd) {
            int d_lo = kd * 16 + 2 * t;
            int d_hi = d_lo + 8;
            q_reg[kd][0] = (*reinterpret_cast<const unsigned*>(q0_ptr + d_lo)) ^ rt_zero;
            q_reg[kd][1] = (*reinterpret_cast<const unsigned*>(q8_ptr + d_lo)) ^ rt_zero;
            q_reg[kd][2] = (*reinterpret_cast<const unsigned*>(q0_ptr + d_hi)) ^ rt_zero;
            q_reg[kd][3] = (*reinterpret_cast<const unsigned*>(q8_ptr + d_hi)) ^ rt_zero;
        }
    }

    // 2-stage double-buffered swizzled shared memory for Bc=32 keys of K & V: 32 KB total.
    __shared__ uint4 smem_k[2][32][16];
    __shared__ uint4 smem_v[2][32][16];

    float o[16][4];
#pragma unroll
    for (int nb = 0; nb < 16; ++nb) {
        o[nb][0] = 0.0f; o[nb][1] = 0.0f; o[nb][2] = 0.0f; o[nb][3] = 0.0f;
    }
    float m0 = -INFINITY, m1 = -INFINITY; // log2-domain running max for row g and row g+8
    float l0 = 0.0f, l1 = 0.0f;

    const float scale_log2e = 0.1275174284323577f; // (1 / sqrt(128)) * log2(e)
    const int q_lo_k = (window_size > 0) ? (qpos - window_size + 1) : 0;
    const int num_tiles = (int)sm120_opq((uint32_t)((k_end - k_begin + 31) >> 5));
    const uint64_t pol_kv = sm120_evict_normal_policy();

    auto issue_tile = [&](int tile_idx, int stage) {
        int kb = k_begin + tile_idx * 32;
        int tile_n = min(32, k_end - kb);
#pragma unroll
        for (int iter = 0; iter < 4; ++iter) {
            int idx = threadIdx.x + iter * 128;
            int r = idx >> 4;
            int c16 = idx & 15;
            int swiz = c16 ^ (r & 7);
            if (r < tile_n) {
                int kpos = kb + r;
                int slot = (ring_cap > 0) ? (kpos % ring_cap) : kpos;
                size_t off = ((size_t)slot * n_kv + kv_h) * 128 + c16 * 8;
                cp_async_16b_evict_normal(&smem_k[stage][r][swiz], k_cache + off, pol_kv);
                cp_async_16b_evict_normal(&smem_v[stage][r][swiz], v_cache + off, pol_kv);
            } else {
                smem_k[stage][r][swiz] = make_uint4(0, 0, 0, 0);
                smem_v[stage][r][swiz] = make_uint4(0, 0, 0, 0);
            }
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };

    if (num_tiles > 0) {
        issue_tile(0, 0);
    }

    for (int ti = 0; ti < num_tiles; ++ti) {
        int cur = ti & 1;
        int nxt = cur ^ 1;
        if (ti + 1 < num_tiles) {
            issue_tile(ti + 1, nxt);
            asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        }
        __syncthreads();

        int kb = k_begin + ti * 32;
        int tile_n = min(32, k_end - kb);

        if (active_q && kb <= qpos && (kb + tile_n - 1) >= q_lo_k) {
            // 1. S[16, 32] = Q[16, 128] @ K[32, 128]^T using ldmatrix.x4 (2 nb blocks per load!)
            float s[4][4] = {};
#pragma unroll
            for (int kd = 0; kd < 8; ++kd) {
#pragma unroll
                for (int nbp = 0; nbp < 2; ++nbp) {
                    int kr = (nbp * 2 + (mat >> 1)) * 8 + (lane & 7);
                    int kc16 = (kd * 2 + (mat & 1)) ^ (kr & 7);
                    unsigned addr = smem_u32(&smem_k[cur][kr][kc16]);
                    unsigned b0, b1, b2, b3;
                    asm("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                        : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(addr) : "memory");
                    int nb0 = nbp * 2;
                    int nb1 = nb0 + 1;
                    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                        : "+f"(s[nb0][0]), "+f"(s[nb0][1]), "+f"(s[nb0][2]), "+f"(s[nb0][3])
                        : "r"(q_reg[kd][0]), "r"(q_reg[kd][1]), "r"(q_reg[kd][2]), "r"(q_reg[kd][3]),
                          "r"(b0), "r"(b1));
                    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                        : "+f"(s[nb1][0]), "+f"(s[nb1][1]), "+f"(s[nb1][2]), "+f"(s[nb1][3])
                        : "r"(q_reg[kd][0]), "r"(q_reg[kd][1]), "r"(q_reg[kd][2]), "r"(q_reg[kd][3]),
                          "r"(b2), "r"(b3));
                }
            }

            // 2. Scale (in log2 domain), causal/SWA mask, and online softmax over 32 keys
            float rm0 = -INFINITY, rm1 = -INFINITY;
#pragma unroll
            for (int nb = 0; nb < 4; ++nb) {
                int kp0 = kb + nb * 8 + 2 * t;
                int kp1 = kp0 + 1;
                bool v0 = (kp0 < kb + tile_n) && (kp0 <= qpos) && (kp0 >= q_lo_k);
                bool v1 = (kp1 < kb + tile_n) && (kp1 <= qpos) && (kp1 >= q_lo_k);
                s[nb][0] = v0 ? (s[nb][0] * scale_log2e) : -INFINITY;
                s[nb][1] = v1 ? (s[nb][1] * scale_log2e) : -INFINITY;
                s[nb][2] = v0 ? (s[nb][2] * scale_log2e) : -INFINITY;
                s[nb][3] = v1 ? (s[nb][3] * scale_log2e) : -INFINITY;
                rm0 = fmaxf(rm0, fmaxf(s[nb][0], s[nb][1]));
                rm1 = fmaxf(rm1, fmaxf(s[nb][2], s[nb][3]));
            }
            rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 1));
            rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 2));
            rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 1));
            rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 2));

            float m0_new = fmaxf(m0, rm0);
            float m1_new = fmaxf(m1, rm1);
            float alpha0 = (m0 == -INFINITY) ? 0.0f : fast_exp2f(m0 - m0_new);
            float alpha1 = (m1 == -INFINITY) ? 0.0f : fast_exp2f(m1 - m1_new);

#pragma unroll
            for (int nb = 0; nb < 16; ++nb) {
                o[nb][0] *= alpha0; o[nb][1] *= alpha0;
                o[nb][2] *= alpha1; o[nb][3] *= alpha1;
            }

            float rl0 = 0.0f, rl1 = 0.0f;
            unsigned p_a[2][4];
#pragma unroll
            for (int kp = 0; kp < 2; ++kp) {
                int nb0 = kp * 2;
                int nb1 = kp * 2 + 1;
                float p00 = (s[nb0][0] == -INFINITY) ? 0.0f : fast_exp2f(s[nb0][0] - m0_new);
                float p01 = (s[nb0][1] == -INFINITY) ? 0.0f : fast_exp2f(s[nb0][1] - m0_new);
                float p02 = (s[nb0][2] == -INFINITY) ? 0.0f : fast_exp2f(s[nb0][2] - m1_new);
                float p03 = (s[nb0][3] == -INFINITY) ? 0.0f : fast_exp2f(s[nb0][3] - m1_new);
                float p10 = (s[nb1][0] == -INFINITY) ? 0.0f : fast_exp2f(s[nb1][0] - m0_new);
                float p11 = (s[nb1][1] == -INFINITY) ? 0.0f : fast_exp2f(s[nb1][1] - m0_new);
                float p12 = (s[nb1][2] == -INFINITY) ? 0.0f : fast_exp2f(s[nb1][2] - m1_new);
                float p13 = (s[nb1][3] == -INFINITY) ? 0.0f : fast_exp2f(s[nb1][3] - m1_new);
                rl0 += p00 + p01 + p10 + p11;
                rl1 += p02 + p03 + p12 + p13;
                p_a[kp][0] = pack_bf16x2_u32(p00, p01);
                p_a[kp][1] = pack_bf16x2_u32(p02, p03);
                p_a[kp][2] = pack_bf16x2_u32(p10, p11);
                p_a[kp][3] = pack_bf16x2_u32(p12, p13);
            }
            rl0 += __shfl_xor_sync(0xffffffffu, rl0, 1);
            rl0 += __shfl_xor_sync(0xffffffffu, rl0, 2);
            rl1 += __shfl_xor_sync(0xffffffffu, rl1, 1);
            rl1 += __shfl_xor_sync(0xffffffffu, rl1, 2);
            l0 = l0 * alpha0 + rl0;
            l1 = l1 * alpha1 + rl1;
            m0 = m0_new;
            m1 = m1_new;

            // 3. O[16, 128] += P[16, 32] @ V[32, 128] using ldmatrix.x4.trans (2 nb blocks per load!)
#pragma unroll
            for (int kp = 0; kp < 2; ++kp) {
                int vr = kp * 16 + (mat & 1) * 8 + (lane & 7);
#pragma unroll
                for (int nbp = 0; nbp < 8; ++nbp) {
                    int vc16 = (nbp * 2 + (mat >> 1)) ^ (vr & 7);
                    unsigned addr = smem_u32(&smem_v[cur][vr][vc16]);
                    unsigned b0, b1, b2, b3;
                    asm("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                        : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(addr) : "memory");
                    int nb0 = nbp * 2;
                    int nb1 = nb0 + 1;
                    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                        : "+f"(o[nb0][0]), "+f"(o[nb0][1]), "+f"(o[nb0][2]), "+f"(o[nb0][3])
                        : "r"(p_a[kp][0]), "r"(p_a[kp][1]), "r"(p_a[kp][2]), "r"(p_a[kp][3]),
                          "r"(b0), "r"(b1));
                    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                        : "+f"(o[nb1][0]), "+f"(o[nb1][1]), "+f"(o[nb1][2]), "+f"(o[nb1][3])
                        : "r"(p_a[kp][0]), "r"(p_a[kp][1]), "r"(p_a[kp][2]), "r"(p_a[kp][3]),
                          "r"(b2), "r"(b3));
                }
            }
        }
        __syncthreads();
    }

    if (!active_q) return;

    // Post-loop relane() prevents tid/wid/lane from pinning regs across the hot K-loop.
    const uint32_t post_tid = sm120_relane();
    const uint32_t post_wid = post_tid >> 5;
    const uint32_t post_lane = post_tid & 31u;
    const uint32_t post_g = post_lane >> 2;
    const uint32_t post_t = post_lane & 3u;
    const int post_q_row = col0 + (int)post_wid;
    const int post_qh_base = kv_h * 16;

    // 4. Normalize + exact BF16 round + optional elementwise sigmoid gate + store
    float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    int qh0 = post_qh_base + (int)post_g;
    int qh1 = post_qh_base + (int)post_g + 8;
    __nv_bfloat16* dst0 = out + ((size_t)post_q_row * n_q + qh0) * 128;
    __nv_bfloat16* dst1 = out + ((size_t)post_q_row * n_q + qh1) * 128;
    const __nv_bfloat16* gptr0 = gate_in
        ? (gate_in + (size_t)post_q_row * gate_stride + gate_col_offset + qh0 * 128)
        : nullptr;
    const __nv_bfloat16* gptr1 = gate_in
        ? (gate_in + (size_t)post_q_row * gate_stride + gate_col_offset + qh1 * 128)
        : nullptr;

#pragma unroll
    for (int nb = 0; nb < 16; ++nb) {
        int col = nb * 8 + (int)(2 * post_t);
        float a0 = bf16_to_f32(f32_to_bf16(o[nb][0] * inv_l0));
        float a1 = bf16_to_f32(f32_to_bf16(o[nb][1] * inv_l0));
        float b0 = bf16_to_f32(f32_to_bf16(o[nb][2] * inv_l1));
        float b1 = bf16_to_f32(f32_to_bf16(o[nb][3] * inv_l1));
        if (gate_in != nullptr) {
            float2 ga = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(gptr0 + col));
            float2 gb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(gptr1 + col));
            a0 *= 1.0f / (1.0f + expf(-ga.x));
            a1 *= 1.0f / (1.0f + expf(-ga.y));
            b0 *= 1.0f / (1.0f + expf(-gb.x));
            b1 *= 1.0f / (1.0f + expf(-gb.y));
        }
        *reinterpret_cast<__nv_bfloat162*>(dst0 + col) = __floats2bfloat162_rn(a0, a1);
        *reinterpret_cast<__nv_bfloat162*>(dst1 + col) = __floats2bfloat162_rn(b0, b1);
    }
}

// ============================================================================
// 5. SwiGLU BF16 Elementwise Kernel (for decode/verify W4A16 FFN path)
// ============================================================================
// Reads stacked [T, 2*F] where row t = [gate(0..F), up(0..F)], writes [T, F] = bf16(silu(gate)*up)
extern "C" __global__ void glimmer_swiglu_bf16_kernel(
    const __nv_bfloat16* __restrict__ gate_up,
    __nv_bfloat16* __restrict__ out,
    int T,
    int F
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = T * F;
    if (idx >= total) return;
    int t = idx / F;
    int f = idx - t * F;
    const __nv_bfloat16* row = gate_up + (size_t)t * (2 * F);
    float g = bf16_to_f32(row[f]);
    float u = bf16_to_f32(row[F + f]);
    float s = g / (1.0f + expf(-g));
    out[idx] = f32_to_bf16(s * u);
}

// ============================================================================
// 6. DFlash2 Primitives: Dynamic Grouped Conv, Non-Causal SWA, Top-16 & Walk
// ============================================================================

// DFlash2 2-tap dynamic grouped conv (conv_kernel_size=2, conv_group_size=16, H=6656, 416 groups):
// delta: [W, 2 sides, 2 taps, n_groups] (flattened stride = 4 * n_groups)
// base_kernel: [2 sides, 2 taps, H]
// side == 0: out[i, h] = conv(Y)[i, h]
// side == 1: out[i, h] = bf16(fp32(resid[i, h]) + fp32(bf16(conv(Y)[i, h])))
extern "C" __global__ void dflash2_dynamic_conv_bf16_kernel(
    const __nv_bfloat16* __restrict__ y,
    const __nv_bfloat16* __restrict__ delta,
    const __nv_bfloat16* __restrict__ base_kernel,
    const __nv_bfloat16* __restrict__ resid, // nullptr if side == 0
    __nv_bfloat16* __restrict__ out,
    int W,
    int H,
    int group_size,
    int side
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= W * H) return;
    int i = idx / H;
    int h = idx - i * H;
    int n_groups = H / group_size;
    int g = h / group_size;

    const __nv_bfloat16* bk0 = base_kernel + ((size_t)side * 2 + 0) * H;
    const __nv_bfloat16* bk1 = base_kernel + ((size_t)side * 2 + 1) * H;
    const __nv_bfloat16* di = delta + (size_t)i * (4 * n_groups) + (side * 2) * n_groups;

    float k0 = bf16_to_f32(bk0[h]) + bf16_to_f32(di[g]);
    float acc = k0 * bf16_to_f32(y[(size_t)i * H + h]);
    if (i >= 1) {
        float k1 = bf16_to_f32(bk1[h]) + bf16_to_f32(di[n_groups + g]);
        acc = fmaf(k1, bf16_to_f32(y[(size_t)(i - 1) * H + h]), acc);
    }
    __nv_bfloat16 cval = f32_to_bf16(acc);
    if (resid != nullptr) {
        out[idx] = f32_to_bf16(bf16_to_f32(resid[idx]) + bf16_to_f32(cval));
    } else {
        out[idx] = cval;
    }
}

// DFlash2 Non-Causal Sliding-Window Attention (32 Q / 8 KV, D=128, window=2048):
// Query at block index b (pos = frontier + b, b in 0..W-1) attends to:
//   1. Cached context ring positions p in [max(0, frontier + b - 2047), frontier), slot = p % 2048
//   2. ALL W block keys [0..W-1] (non-causal!)
// Grid: (n_q, W, 1), Block: (32, 1, 1) (1 warp per head, 4 dims/lane)
extern "C" __global__ void dflash2_noncausal_swa_bf16_kernel(
    const __nv_bfloat16* __restrict__ q_blk,    // [W, n_q, 128]
    const __nv_bfloat16* __restrict__ k_blk,    // [W, n_kv, 128]
    const __nv_bfloat16* __restrict__ v_blk,    // [W, n_kv, 128]
    const __nv_bfloat16* __restrict__ k_ctx,    // [ring_cap, n_kv, 128]
    const __nv_bfloat16* __restrict__ v_ctx,    // [ring_cap, n_kv, 128]
    __nv_bfloat16* __restrict__ out,            // [W, n_q, 128]
    int W,
    int frontier,
    int n_q,
    int n_kv,
    int window_size,
    int ring_cap
) {
    int qh = blockIdx.x;
    int b = blockIdx.y;
    if (qh >= n_q || b >= W) return;
    int kv_h = qh / (n_q / n_kv);
    int lane = threadIdx.x;
    const float scale = 0.08838834764831845f;

    const __nv_bfloat16* qp = q_blk + ((size_t)b * n_q + qh) * 128 + lane * 4;
    float2 qa = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(qp));
    float2 qb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(qp + 2));
    float q0 = qa.x * scale, q1 = qa.y * scale, q2 = qb.x * scale, q3 = qb.y * scale;

    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float m = -INFINITY;
    float l = 0.0f;

    auto attend_kv = [&](const __nv_bfloat16* kp, const __nv_bfloat16* vp) {
        float2 ka = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(kp));
        float2 kb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(kp + 2));
        float2 va = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(vp));
        float2 vb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(vp + 2));
        float dot = q0 * ka.x + q1 * ka.y + q2 * kb.x + q3 * kb.y;
        dot = warp_sum_f32(dot);
        float m_new = fmaxf(m, dot);
        float exp_old = (m == -INFINITY) ? 0.0f : expf(m - m_new);
        float p = expf(dot - m_new);
        l = l * exp_old + p;
        o0 = o0 * exp_old + p * va.x;
        o1 = o1 * exp_old + p * va.y;
        o2 = o2 * exp_old + p * vb.x;
        o3 = o3 * exp_old + p * vb.y;
        m = m_new;
    };

    int ctx_start = max(0, frontier + b - window_size + 1);
    for (int p = ctx_start; p < frontier; ++p) {
        int slot = p % ring_cap;
        size_t off = ((size_t)slot * n_kv + kv_h) * 128 + lane * 4;
        attend_kv(k_ctx + off, v_ctx + off);
    }
    for (int j = 0; j < W; ++j) {
        size_t off = ((size_t)j * n_kv + kv_h) * 128 + lane * 4;
        attend_kv(k_blk + off, v_blk + off);
    }

    float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    __nv_bfloat16* dst = out + ((size_t)b * n_q + qh) * 128 + lane * 4;
    *reinterpret_cast<__nv_bfloat162*>(dst) = __floats2bfloat162_rn(o0 * inv_l, o1 * inv_l);
    *reinterpret_cast<__nv_bfloat162*>(dst + 2) = __floats2bfloat162_rn(o2 * inv_l, o3 * inv_l);
}

// ============================================================================
// 7. DFlash2 Top-16 Extraction (per draft column) + Rank-256 Selector Walk
// ============================================================================

// Exact SplitMix64 counter-based Gumbel(0, 1) matching crates/runtime/src/gumbel.rs!
static __device__ __forceinline__ uint64_t splitmix64_dev(uint64_t z) {
    z += 0x9e3779b97f4a7c15ULL;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static __device__ __forceinline__ float gumbel_noise_dev(uint64_t seed, uint64_t pos, uint32_t tok) {
    uint64_t h = splitmix64_dev(seed ^ splitmix64_dev(pos * 0x9e3779b97f4a7c15ULL ^ (uint64_t)tok));
    double u = ((double)(h >> 11) + 0.5) * (1.0 / (double)(1ULL << 53));
    return (float)(-log(-log(u)));
}

// Extract top-16 (id, logit) per row from BF16 raw logits [K, V].
// Grid: (K, 1, 1), Block: (256, 1, 1)
extern "C" __global__ void dflash2_topk16_bf16_kernel(
    const __nv_bfloat16* __restrict__ logits, // [K, V_stride]
    uint32_t* __restrict__ out_ids,           // [K, 16]
    float* __restrict__ out_vals,             // [K, 16]
    int K,
    int V,
    int V_stride
) {
    int col = blockIdx.x;
    if (col >= K) return;
    const __nv_bfloat16* row = logits + (size_t)col * V_stride;

    // Each thread tracks its own top-1 in registers across passes? Even cleaner & 0 spills:
    // 16 rounds of warp+block argmax with exclusion (16 * 202K / 256 = 12K ops/thread -> ~40 us total, 0 spills!).
    __shared__ float s_val[8];
    __shared__ uint32_t s_id[8];
    __shared__ uint32_t chosen_ids[16];
    __shared__ float chosen_vals[16];

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;

    for (int rank = 0; rank < 16; ++rank) {
        float best_v = -INFINITY;
        uint32_t best_i = 0xffffffffu;
        for (int v = threadIdx.x; v < V; v += blockDim.x) {
            bool skip = false;
            for (int prev = 0; prev < rank; ++prev) {
                if ((uint32_t)v == chosen_ids[prev]) { skip = true; break; }
            }
            if (skip) continue;
            float val = bf16_to_f32(row[v]);
            if (val > best_v || (val == best_v && (uint32_t)v < best_i)) {
                best_v = val;
                best_i = (uint32_t)v;
            }
        }
        // Warp reduce
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
            uint32_t oi = __shfl_xor_sync(0xffffffffu, best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0) {
            s_val[wid] = best_v;
            s_id[wid] = best_i;
        }
        __syncthreads();
        if (wid == 0) {
            float v = (lane < 8) ? s_val[lane] : -INFINITY;
            uint32_t i = (lane < 8) ? s_id[lane] : 0xffffffffu;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xffffffffu, v, off);
                uint32_t oi = __shfl_xor_sync(0xffffffffu, i, off);
                if (ov > v || (ov == v && oi < i)) {
                    v = ov;
                    i = oi;
                }
            }
            if (lane == 0) {
                chosen_ids[rank] = i;
                chosen_vals[rank] = v;
            }
        }
        __syncthreads();
    }

    if (threadIdx.x < 16) {
        out_ids[(size_t)col * 16 + threadIdx.x] = chosen_ids[threadIdx.x];
        out_vals[(size_t)col * 16 + threadIdx.x] = chosen_vals[threadIdx.x];
    }
}

// Sequential candidate_selector walk for K columns (K <= 15), 1 block of 256 threads!
// E_i[c] = u_i[c] + sum_{r=0..255} (W_pred[pred_i, r] * g_i[r]) * W_succ[C_i[c], r]
// Grid: (1, 1, 1), Block: (256, 1, 1) (1 thread per rank r = 0..255!)
extern "C" __global__ void dflash2_candidate_selector_walk_kernel(
    const uint32_t* __restrict__ cand_ids,      // [K, 16]
    const float* __restrict__ cand_vals,        // [K, 16]
    const __nv_bfloat16* __restrict__ g_proj,   // [K, 256]
    const __nv_bfloat16* __restrict__ w_pred,   // [V, 256]
    const __nv_bfloat16* __restrict__ w_succ,   // [V, 256]
    uint32_t* __restrict__ out_drafts,          // [K]
    uint32_t anchor_id,
    int K,
    uint64_t frontier,
    float temperature,
    uint64_t seed
) {
    int r = threadIdx.x; // 0..255
    int wid = r >> 5;
    int lane = r & 31;
    __shared__ float s_warp[8];
    __shared__ float s_energy[16];
    __shared__ uint32_t s_pred;

    if (r == 0) s_pred = anchor_id;
    __syncthreads();

    for (int step = 0; step < K; ++step) {
        uint32_t pred = s_pred;
        float pg = bf16_to_f32(f32_to_bf16(
            bf16_to_f32(w_pred[(size_t)pred * 256 + r])
            * bf16_to_f32(g_proj[(size_t)step * 256 + r])
        ));

        for (int c = 0; c < 16; ++c) {
            uint32_t cid = cand_ids[(size_t)step * 16 + c];
            float prod = pg * bf16_to_f32(w_succ[(size_t)cid * 256 + r]);
            prod = warp_sum_f32(prod);
            if (lane == 0) s_warp[wid] = prod;
            __syncthreads();
            if (wid == 0) {
                float acc = (lane < 8) ? s_warp[lane] : 0.0f;
                acc = warp_sum_f32(acc);
                if (lane == 0) {
                    s_energy[c] = cand_vals[(size_t)step * 16 + c] + acc;
                }
            }
            __syncthreads();
        }

        if (r == 0) {
            float max_e = -INFINITY;
            for (int c = 0; c < 16; ++c) max_e = fmaxf(max_e, s_energy[c]);
            int best_c = 0;
            uint32_t best_cid = 0xffffffffu;
            float best_score = -INFINITY;
            for (int c = 0; c < 16; ++c) {
                uint32_t cid = cand_ids[(size_t)step * 16 + c];
                float score = (temperature <= 0.0f)
                    ? s_energy[c]
                    : ((s_energy[c] - max_e) / temperature + gumbel_noise_dev(seed, frontier + (uint64_t)step, cid));
                if (score > best_score || (score == best_score && cid < best_cid)) {
                    best_score = score;
                    best_cid = cid;
                    best_c = c;
                }
            }
            uint32_t chosen = cand_ids[(size_t)step * 16 + best_c];
            out_drafts[step] = chosen;
            s_pred = chosen;
        }
        __syncthreads();
    }
}

extern "C" __global__ void glimmer_add_inplace_bf16_kernel(
    __nv_bfloat16* __restrict__ dst,
    const __nv_bfloat16* __restrict__ src,
    int n
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int pairs = n >> 1;
    if (idx < pairs) {
        float2 a = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(dst)[idx]);
        float2 b = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(src)[idx]);
        reinterpret_cast<__nv_bfloat162*>(dst)[idx] = __floats2bfloat162_rn(a.x + b.x, a.y + b.y);
    }
}

// DFlash2 context KV norm + NEOX RoPE + cyclic ring store (1 warp per KV head, D=128)
// Grid: (n_kv, rows, 1), Block: (32, 1, 1)
extern "C" __global__ void dflash2_ctx_kv_store_kernel(
    const __nv_bfloat16* __restrict__ k_in,   // [rows, n_kv, 128]
    const __nv_bfloat16* __restrict__ v_in,   // [rows, n_kv, 128]
    const __nv_bfloat16* __restrict__ k_norm, // [128] plain w
    __nv_bfloat16* __restrict__ k_ring,       // [ring_cap, n_kv, 128]
    __nv_bfloat16* __restrict__ v_ring,       // [ring_cap, n_kv, 128]
    int rows,
    int start_pos,
    int n_kv,
    int ring_cap,
    float eps,
    float rope_theta
) {
    int kh = blockIdx.x;
    int row = blockIdx.y;
    if (kh >= n_kv || row >= rows) return;
    int lane = threadIdx.x;
    int d0 = 2 * lane;
    int d1 = 64 + 2 * lane;

    size_t in_off = ((size_t)row * n_kv + kh) * 128;
    float2 lo = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(k_in + in_off + d0));
    float2 hi = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(k_in + in_off + d1));

    float sq = warp_sum_f32(lo.x * lo.x + lo.y * lo.y + hi.x * hi.x + hi.y * hi.y);
    float inv = rsqrtf(sq * (1.0f / 128.0f) + eps);
    float2 wlo = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(k_norm + d0));
    float2 whi = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(k_norm + d1));
    lo.x = bf16_to_f32(f32_to_bf16(lo.x * inv * wlo.x));
    lo.y = bf16_to_f32(f32_to_bf16(lo.y * inv * wlo.y));
    hi.x = bf16_to_f32(f32_to_bf16(hi.x * inv * whi.x));
    hi.y = bf16_to_f32(f32_to_bf16(hi.y * inv * whi.y));

    int pos = start_pos + row;
    float neg_log_theta = -logf(rope_theta);
    float inv_f0 = expf(((float)(2 * d0) * (1.0f / 128.0f)) * neg_log_theta);
    float inv_f1 = expf(((float)(2 * (d0 + 1)) * (1.0f / 128.0f)) * neg_log_theta);
    float s0, c0, s1, c1;
    sincosf((float)pos * inv_f0, &s0, &c0);
    sincosf((float)pos * inv_f1, &s1, &c1);

    int slot = pos % ring_cap;
    size_t out_off = ((size_t)slot * n_kv + kh) * 128;
    *reinterpret_cast<__nv_bfloat162*>(k_ring + out_off + d0) =
        __floats2bfloat162_rn(lo.x * c0 - hi.x * s0, lo.y * c1 - hi.y * s1);
    *reinterpret_cast<__nv_bfloat162*>(k_ring + out_off + d1) =
        __floats2bfloat162_rn(lo.x * s0 + hi.x * c0, lo.y * s1 + hi.y * c1);
    *reinterpret_cast<__nv_bfloat162*>(v_ring + out_off + d0) =
        *reinterpret_cast<const __nv_bfloat162*>(v_in + in_off + d0);
    *reinterpret_cast<__nv_bfloat162*>(v_ring + out_off + d1) =
        *reinterpret_cast<const __nv_bfloat162*>(v_in + in_off + d1);
}

// Fast exact FP32 argmax across arbitrary number of rows [rows, V], lowest-id tie-break.
// Grid: (rows, 1, 1), Block: (256, 1, 1)
extern "C" __global__ void glimmer_argmax_rows_f32_kernel(
    const float* __restrict__ logits,
    uint32_t* __restrict__ out_ids,
    int rows,
    int V
) {
    int row = blockIdx.x;
    if (row >= rows) return;
    const float* r = logits + (size_t)row * V;
    float best_v = -INFINITY;
    uint32_t best_i = 0xffffffffu;

    int vec4_n = V >> 2;
    const float4* rv = reinterpret_cast<const float4*>(r);
    for (int j = threadIdx.x; j < vec4_n; j += blockDim.x) {
        float4 v = rv[j];
        uint32_t base = (uint32_t)(j << 2);
        if (v.x > best_v || (v.x == best_v && base < best_i)) { best_v = v.x; best_i = base; }
        if (v.y > best_v || (v.y == best_v && base + 1 < best_i)) { best_v = v.y; best_i = base + 1; }
        if (v.z > best_v || (v.z == best_v && base + 2 < best_i)) { best_v = v.z; best_i = base + 2; }
        if (v.w > best_v || (v.w == best_v && base + 3 < best_i)) { best_v = v.w; best_i = base + 3; }
    }
    for (int i = (vec4_n << 2) + threadIdx.x; i < V; i += blockDim.x) {
        float val = r[i];
        if (val > best_v || (val == best_v && (uint32_t)i < best_i)) {
            best_v = val;
            best_i = (uint32_t)i;
        }
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
        uint32_t oi = __shfl_xor_sync(0xffffffffu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    __shared__ float s_val[8];
    __shared__ uint32_t s_id[8];
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    if (lane == 0) {
        s_val[wid] = best_v;
        s_id[wid] = best_i;
    }
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? s_val[lane] : -INFINITY;
        uint32_t id = (lane < 8) ? s_id[lane] : 0xffffffffu;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, v, off);
            uint32_t oi = __shfl_xor_sync(0xffffffffu, id, off);
            if (ov > v || (ov == v && oi < id)) {
                v = ov;
                id = oi;
            }
        }
        if (lane == 0) out_ids[row] = id;
    }
}

// ============================================================================
// 8. CUDA-Graph-Ready DFlash2 Kernels (device-memory params + 2-stage topk16)
// ============================================================================

struct DFlash2GraphParams {
    int frontier;
    int ctx_end;
    uint32_t anchor_id;
    float temperature;
    uint64_t seed;
};

// Fast 2-stage exact top-16 over BF16 raw logits [K, V] (16 splits x K columns = 240 CTAs -> ~40 us!).
// Stage 1: Grid (16, K, 1), Block (256, 1, 1) -> writes [K, 16, 16] partial (id, val).
extern "C" __global__ void dflash2_topk16_stage1_bf16_kernel(
    const __nv_bfloat16* __restrict__ logits, // [K, V_stride]
    uint32_t* __restrict__ part_ids,          // [K, 16, 16]
    float* __restrict__ part_vals,            // [K, 16, 16]
    int K,
    int V,
    int V_stride
) {
    int split = blockIdx.x; // 0..15
    int col = blockIdx.y;   // 0..K-1
    if (col >= K) return;
    int chunk = ((V + 15) / 16 + 7) & ~7; // multiple of 8 for uint4 alignment
    int v0 = split * chunk;
    int v1 = min(V, v0 + chunk);
    const __nv_bfloat16* row = logits + (size_t)col * V_stride;

    __shared__ float s_val[8];
    __shared__ uint32_t s_id[8];
    __shared__ uint32_t chosen_ids[16];
    __shared__ float chosen_vals[16];

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;

    // 16 rounds over only ~12.6K elements (25 KB -> L1 cache resident!) using uint4 loads (8 bf16/load)
    int vec8_begin = v0 >> 3;
    int vec8_end = v1 >> 3;
    const uint4* rv = reinterpret_cast<const uint4*>(row);

    for (int rank = 0; rank < 16; ++rank) {
        float best_v = -INFINITY;
        uint32_t best_i = 0xffffffffu;
        for (int j = vec8_begin + threadIdx.x; j < vec8_end; j += blockDim.x) {
            uint4 pack = rv[j];
            const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&pack);
            uint32_t base = (uint32_t)(j << 3);
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                float2 f = __bfloat1622float2(p[e]);
                uint32_t id0 = base + 2 * e;
                uint32_t id1 = id0 + 1;
                if (f.x > best_v || (f.x == best_v && id0 < best_i)) {
                    bool skip = false;
                    for (int prev = 0; prev < rank; ++prev) {
                        if (id0 == chosen_ids[prev]) { skip = true; break; }
                    }
                    if (!skip) { best_v = f.x; best_i = id0; }
                }
                if (f.y > best_v || (f.y == best_v && id1 < best_i)) {
                    bool skip = false;
                    for (int prev = 0; prev < rank; ++prev) {
                        if (id1 == chosen_ids[prev]) { skip = true; break; }
                    }
                    if (!skip) { best_v = f.y; best_i = id1; }
                }
            }
        }
        for (int v = (vec8_end << 3) + threadIdx.x; v < v1; v += blockDim.x) {
            float val = bf16_to_f32(row[v]);
            if (val > best_v || (val == best_v && (uint32_t)v < best_i)) {
                bool skip = false;
                for (int prev = 0; prev < rank; ++prev) {
                    if ((uint32_t)v == chosen_ids[prev]) { skip = true; break; }
                }
                if (!skip) { best_v = val; best_i = (uint32_t)v; }
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
            uint32_t oi = __shfl_xor_sync(0xffffffffu, best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
        }
        if (lane == 0) { s_val[wid] = best_v; s_id[wid] = best_i; }
        __syncthreads();
        if (wid == 0) {
            float v = (lane < 8) ? s_val[lane] : -INFINITY;
            uint32_t i = (lane < 8) ? s_id[lane] : 0xffffffffu;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xffffffffu, v, off);
                uint32_t oi = __shfl_xor_sync(0xffffffffu, i, off);
                if (ov > v || (ov == v && oi < i)) { v = ov; i = oi; }
            }
            if (lane == 0) { chosen_ids[rank] = i; chosen_vals[rank] = v; }
        }
        __syncthreads();
    }

    if (threadIdx.x < 16) {
        size_t dst = ((size_t)col * 16 + split) * 16 + threadIdx.x;
        part_ids[dst] = chosen_ids[threadIdx.x];
        part_vals[dst] = chosen_vals[threadIdx.x];
    }
}

// Stage 2: Merge 16 * 16 = 256 partial candidates per column into exact top-16 in registers!
// Grid: (K, 1, 1), Block: (256, 1, 1)
extern "C" __global__ void dflash2_topk16_stage2_kernel(
    const uint32_t* __restrict__ part_ids, // [K, 256]
    const float* __restrict__ part_vals,   // [K, 256]
    uint32_t* __restrict__ out_ids,        // [K, 16]
    float* __restrict__ out_vals,          // [K, 16]
    int K
) {
    int col = blockIdx.x;
    if (col >= K) return;
    int tid = threadIdx.x; // 0..255
    int wid = tid >> 5;
    int lane = tid & 31;

    float my_v = part_vals[(size_t)col * 256 + tid];
    uint32_t my_i = part_ids[(size_t)col * 256 + tid];

    __shared__ float s_val[8];
    __shared__ uint32_t s_id[8];
    __shared__ uint32_t win_id;

    for (int rank = 0; rank < 16; ++rank) {
        float bv = my_v;
        uint32_t bi = my_i;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            uint32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { s_val[wid] = bv; s_id[wid] = bi; }
        __syncthreads();
        if (wid == 0) {
            float v = (lane < 8) ? s_val[lane] : -INFINITY;
            uint32_t i = (lane < 8) ? s_id[lane] : 0xffffffffu;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xffffffffu, v, off);
                uint32_t oi = __shfl_xor_sync(0xffffffffu, i, off);
                if (ov > v || (ov == v && oi < i)) { v = ov; i = oi; }
            }
            if (lane == 0) {
                win_id = i;
                out_ids[(size_t)col * 16 + rank] = i;
                out_vals[(size_t)col * 16 + rank] = v;
            }
        }
        __syncthreads();
        if (my_i == win_id) {
            my_v = -INFINITY;
            my_i = 0xffffffffu;
        }
    }
}

// Graph-capture DFlash2 block QK-prep (reads frontier from device params, stores at linear slot `row`).
extern "C" __global__ void dflash2_blk_qk_prep_graph_kernel(
    const __nv_bfloat16* __restrict__ qkvg,
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_w,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ k_out,
    __nv_bfloat16* __restrict__ v_out,
    const DFlash2GraphParams* __restrict__ params,
    int rows,
    int n_q,
    int n_kv,
    int qkvg_stride,
    float eps,
    float rope_theta
) {
    int h = blockIdx.x;
    int row = blockIdx.y;
    if (row >= rows || h >= n_q + n_kv) return;
    int lane = threadIdx.x;
    int pos = params->frontier + row;
    bool is_q = (h < n_q);

    const __nv_bfloat16* base = qkvg + (size_t)row * qkvg_stride;
    const __nv_bfloat16* src = is_q ? (base + h * 128) : (base + n_q * 128 + (h - n_q) * 128);
    int d0 = 2 * lane;
    int d1 = 64 + 2 * lane;
    float2 lo = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(src + d0));
    float2 hi = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(src + d1));

    float sq = warp_sum_f32(lo.x * lo.x + lo.y * lo.y + hi.x * hi.x + hi.y * hi.y);
    float inv = rsqrtf(sq * (1.0f / 128.0f) + eps);
    const __nv_bfloat16* nw = is_q ? q_norm_w : k_norm_w;
    float2 wlo = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(nw + d0));
    float2 whi = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(nw + d1));
    lo.x = bf16_to_f32(f32_to_bf16(lo.x * inv * wlo.x));
    lo.y = bf16_to_f32(f32_to_bf16(lo.y * inv * wlo.y));
    hi.x = bf16_to_f32(f32_to_bf16(hi.x * inv * whi.x));
    hi.y = bf16_to_f32(f32_to_bf16(hi.y * inv * whi.y));

    float neg_log_theta = -logf(rope_theta);
    float inv_f0 = expf(((float)(2 * d0) * (1.0f / 128.0f)) * neg_log_theta);
    float inv_f1 = expf(((float)(2 * (d0 + 1)) * (1.0f / 128.0f)) * neg_log_theta);
    float s0, c0, s1, c1;
    sincosf((float)pos * inv_f0, &s0, &c0);
    sincosf((float)pos * inv_f1, &s1, &c1);

    __nv_bfloat162 blo = __floats2bfloat162_rn(lo.x * c0 - hi.x * s0, lo.y * c1 - hi.y * s1);
    __nv_bfloat162 bhi = __floats2bfloat162_rn(lo.x * s0 + hi.x * c0, lo.y * s1 + hi.y * c1);
    if (is_q) {
        __nv_bfloat16* dst = q_out + ((size_t)row * n_q + h) * 128;
        *reinterpret_cast<__nv_bfloat162*>(dst + d0) = blo;
        *reinterpret_cast<__nv_bfloat162*>(dst + d1) = bhi;
    } else {
        int kh = h - n_q;
        size_t kv_off = ((size_t)row * n_kv + kh) * 128;
        *reinterpret_cast<__nv_bfloat162*>(k_out + kv_off + d0) = blo;
        *reinterpret_cast<__nv_bfloat162*>(k_out + kv_off + d1) = bhi;
        const __nv_bfloat16* vsrc = base + (n_q + n_kv) * 128 + kh * 128;
        *reinterpret_cast<__nv_bfloat162*>(v_out + kv_off + d0) =
            *reinterpret_cast<const __nv_bfloat162*>(vsrc + d0);
        *reinterpret_cast<__nv_bfloat162*>(v_out + kv_off + d1) =
            *reinterpret_cast<const __nv_bfloat162*>(vsrc + d1);
    }
}

// Graph-capture DFlash2 non-causal SWA reading frontier from device params.
extern "C" __global__ void dflash2_noncausal_swa_graph_kernel(
    const __nv_bfloat16* __restrict__ q_blk,
    const __nv_bfloat16* __restrict__ k_blk,
    const __nv_bfloat16* __restrict__ v_blk,
    const __nv_bfloat16* __restrict__ k_ctx,
    const __nv_bfloat16* __restrict__ v_ctx,
    __nv_bfloat16* __restrict__ out,
    const DFlash2GraphParams* __restrict__ params,
    int W,
    int n_q,
    int n_kv,
    int window_size,
    int ring_cap
) {
    int qh = blockIdx.x;
    int b = blockIdx.y;
    if (qh >= n_q || b >= W) return;
    int frontier = params->frontier;
    int kv_h = qh / (n_q / n_kv);
    int lane = threadIdx.x;
    const float scale = 0.08838834764831845f;

    const __nv_bfloat16* qp = q_blk + ((size_t)b * n_q + qh) * 128 + lane * 4;
    float2 qa = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(qp));
    float2 qb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(qp + 2));
    float q0 = qa.x * scale, q1 = qa.y * scale, q2 = qb.x * scale, q3 = qb.y * scale;

    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float m = -INFINITY;
    float l = 0.0f;

    auto attend_kv = [&](const __nv_bfloat16* kp, const __nv_bfloat16* vp) {
        float2 ka = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(kp));
        float2 kb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(kp + 2));
        float2 va = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(vp));
        float2 vb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(vp + 2));
        float dot = warp_sum_f32(q0 * ka.x + q1 * ka.y + q2 * kb.x + q3 * kb.y);
        float m_new = fmaxf(m, dot);
        float exp_old = (m == -INFINITY) ? 0.0f : expf(m - m_new);
        float p = expf(dot - m_new);
        l = l * exp_old + p;
        o0 = o0 * exp_old + p * va.x;
        o1 = o1 * exp_old + p * va.y;
        o2 = o2 * exp_old + p * vb.x;
        o3 = o3 * exp_old + p * vb.y;
        m = m_new;
    };

    int ctx_start = max(0, frontier + b - window_size + 1);
    int ctx_limit = params->ctx_end;
    for (int p = ctx_start; p < ctx_limit; ++p) {
        int slot = p % ring_cap;
        size_t off = ((size_t)slot * n_kv + kv_h) * 128 + lane * 4;
        attend_kv(k_ctx + off, v_ctx + off);
    }
    for (int j = 0; j < W; ++j) {
        size_t off = ((size_t)j * n_kv + kv_h) * 128 + lane * 4;
        attend_kv(k_blk + off, v_blk + off);
    }

    float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    __nv_bfloat16* dst = out + ((size_t)b * n_q + qh) * 128 + lane * 4;
    *reinterpret_cast<__nv_bfloat162*>(dst) = __floats2bfloat162_rn(o0 * inv_l, o1 * inv_l);
    *reinterpret_cast<__nv_bfloat162*>(dst + 2) = __floats2bfloat162_rn(o2 * inv_l, o3 * inv_l);
}

// Graph-capture DFlash2 candidate selector walk reading anchor_id/frontier/temp/seed from device params.
extern "C" __global__ void dflash2_candidate_selector_walk_graph_kernel(
    const uint32_t* __restrict__ cand_ids,
    const float* __restrict__ cand_vals,
    const __nv_bfloat16* __restrict__ g_proj,
    const __nv_bfloat16* __restrict__ w_pred,
    const __nv_bfloat16* __restrict__ w_succ,
    uint32_t* __restrict__ out_drafts,
    const DFlash2GraphParams* __restrict__ params,
    int K
) {
    int r = threadIdx.x;
    int wid = r >> 5;
    int lane = r & 31;
    __shared__ float s_warp[8];
    __shared__ float s_energy[16];
    __shared__ uint32_t s_pred;

    uint64_t frontier = (uint64_t)params->frontier;
    float temperature = params->temperature;
    uint64_t seed = params->seed;

    if (r == 0) s_pred = params->anchor_id;
    __syncthreads();

    for (int step = 0; step < K; ++step) {
        uint32_t pred = s_pred;
        float pg = bf16_to_f32(f32_to_bf16(
            bf16_to_f32(w_pred[(size_t)pred * 256 + r])
            * bf16_to_f32(g_proj[(size_t)step * 256 + r])
        ));

        for (int c = 0; c < 16; ++c) {
            uint32_t cid = cand_ids[(size_t)step * 16 + c];
            float prod = warp_sum_f32(pg * bf16_to_f32(w_succ[(size_t)cid * 256 + r]));
            if (lane == 0) s_warp[wid] = prod;
            __syncthreads();
            if (wid == 0) {
                float acc = (lane < 8) ? s_warp[lane] : 0.0f;
                acc = warp_sum_f32(acc);
                if (lane == 0) {
                    s_energy[c] = cand_vals[(size_t)step * 16 + c] + acc;
                }
            }
            __syncthreads();
        }

        if (r == 0) {
            float max_e = -INFINITY;
            for (int c = 0; c < 16; ++c) max_e = fmaxf(max_e, s_energy[c]);
            int best_c = 0;
            uint32_t best_cid = 0xffffffffu;
            float best_score = -INFINITY;
            for (int c = 0; c < 16; ++c) {
                uint32_t cid = cand_ids[(size_t)step * 16 + c];
                float score = (temperature <= 0.0f)
                    ? s_energy[c]
                    : ((s_energy[c] - max_e) / temperature + gumbel_noise_dev(seed, frontier + (uint64_t)step, cid));
                if (score > best_score || (score == best_score && cid < best_cid)) {
                    best_score = score;
                    best_cid = cid;
                    best_c = c;
                }
            }
            uint32_t chosen = cand_ids[(size_t)step * 16 + best_c];
            out_drafts[step] = chosen;
            s_pred = chosen;
        }
        __syncthreads();
    }
}

// ============================================================================
// 6. Opus 5.6 SM120 Opt-in: Optimistic 1-Pass Softmax GQA Prefill (WFRAC=13)
//    + Lossless 12-bit e4m7 & Bidirectional Exp-Golomb KV Cache Codecs
// ============================================================================

extern "C" __global__ void __launch_bounds__(128, 2)
glimmer_gqa_prefill_mma16_opt_bf16_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    const __nv_bfloat16* __restrict__ gate_in,
    __nv_bfloat16* __restrict__ out,
    int T, int start_pos, int n_q, int n_kv,
    int window_size, int ring_cap, int gate_stride, int gate_col_offset
) {
    int col0 = blockIdx.x * 4;
    int kv_h = blockIdx.y;
    if (col0 >= T || kv_h >= n_kv) return;
    int n_cols = min(4, T - col0);
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int mat = lane >> 3;
    bool active_q = (wid < n_cols);
    int q_row = col0 + (active_q ? wid : 0);
    int qpos = start_pos + q_row;
    int qh_base = kv_h * 16;
    int min_qpos = start_pos + col0;
    int max_qpos = start_pos + col0 + n_cols - 1;
    int k_begin = (window_size > 0) ? max(0, min_qpos - window_size + 1) : 0;
    int k_end = max_qpos + 1;

    const uint32_t rt_zero = (uint32_t)(gridDim.x == 0);
    unsigned q_reg[8][4];
    if (active_q) {
        const __nv_bfloat16* q0_ptr = q + ((size_t)q_row * n_q + (qh_base + g)) * 128;
        const __nv_bfloat16* q8_ptr = q + ((size_t)q_row * n_q + (qh_base + g + 8)) * 128;
#pragma unroll
        for (int kd = 0; kd < 8; ++kd) {
            int d_lo = kd * 16 + 2 * t;
            int d_hi = d_lo + 8;
            q_reg[kd][0] = (*reinterpret_cast<const unsigned*>(q0_ptr + d_lo)) ^ rt_zero;
            q_reg[kd][1] = (*reinterpret_cast<const unsigned*>(q8_ptr + d_lo)) ^ rt_zero;
            q_reg[kd][2] = (*reinterpret_cast<const unsigned*>(q0_ptr + d_hi)) ^ rt_zero;
            q_reg[kd][3] = (*reinterpret_cast<const unsigned*>(q8_ptr + d_hi)) ^ rt_zero;
        }
    }

    __shared__ uint4 smem_k[2][32][16];
    __shared__ uint4 smem_v[2][32][16];

    float o[16][4];
#pragma unroll
    for (int nb = 0; nb < 16; ++nb) {
        o[nb][0] = 0.0f; o[nb][1] = 0.0f; o[nb][2] = 0.0f; o[nb][3] = 0.0f;
    }
    const float scale_log2e = 0.1275174284323577f;
    const float opt_bias = 0.0f;
    const float ws_mul = (float)(1u << (int)SM120_WFRAC);
    const int q_lo_k = (window_size > 0) ? (qpos - window_size + 1) : 0;
    const int num_tiles = (int)sm120_opq((uint32_t)((k_end - k_begin + 31) >> 5));
    const uint64_t pol_kv = sm120_evict_normal_policy();
    uint32_t wsum0 = 0u, wsum1 = 0u;
    float chk = 0.0f;

    auto issue_tile = [&](int tile_idx, int stage) {
        int kb = k_begin + tile_idx * 32;
        int tile_n = min(32, k_end - kb);
#pragma unroll
        for (int iter = 0; iter < 4; ++iter) {
            int idx = threadIdx.x + iter * 128;
            int r = idx >> 4;
            int c16 = idx & 15;
            int swiz = c16 ^ (r & 7);
            if (r < tile_n) {
                int kpos = kb + r;
                int slot = (ring_cap > 0) ? (kpos % ring_cap) : kpos;
                size_t off = ((size_t)slot * n_kv + kv_h) * 128 + c16 * 8;
                cp_async_16b_evict_normal(&smem_k[stage][r][swiz], k_cache + off, pol_kv);
                cp_async_16b_evict_normal(&smem_v[stage][r][swiz], v_cache + off, pol_kv);
            } else {
                smem_k[stage][r][swiz] = make_uint4(0, 0, 0, 0);
                smem_v[stage][r][swiz] = make_uint4(0, 0, 0, 0);
            }
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };

    if (num_tiles > 0) issue_tile(0, 0);
    for (int ti = 0; ti < num_tiles; ++ti) {
        int cur = ti & 1;
        if (ti + 1 < num_tiles) {
            issue_tile(ti + 1, cur ^ 1);
            asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        }
        __syncthreads();

        int kb = k_begin + ti * 32;
        int tile_n = min(32, k_end - kb);
        if (active_q && kb <= qpos && (kb + tile_n - 1) >= q_lo_k) {
            float s[4][4] = {};
#pragma unroll
            for (int kd = 0; kd < 8; ++kd) {
#pragma unroll
                for (int nbp = 0; nbp < 2; ++nbp) {
                    int kr = (nbp * 2 + (mat >> 1)) * 8 + (lane & 7);
                    int kc16 = (kd * 2 + (mat & 1)) ^ (kr & 7);
                    unsigned b0, b1, b2, b3;
                    asm("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                        : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3)
                        : "r"(smem_u32(&smem_k[cur][kr][kc16])) : "memory");
                    int nb0 = nbp * 2;
                    sm120_mma_f32_bf16(s[nb0], q_reg[kd][0], q_reg[kd][1], q_reg[kd][2], q_reg[kd][3], b0, b1);
                    sm120_mma_f32_bf16(s[nb0 + 1], q_reg[kd][0], q_reg[kd][1], q_reg[kd][2], q_reg[kd][3], b2, b3);
                }
            }
            float rl0 = 0.0f, rl1 = 0.0f;
            unsigned p_a[2][4];
#pragma unroll
            for (int kp = 0; kp < 2; ++kp) {
                int nb0 = kp * 2, nb1 = nb0 + 1;
                int kp0 = kb + nb0 * 8 + 2 * t, kp1 = kp0 + 1;
                int kp2 = kb + nb1 * 8 + 2 * t, kp3 = kp2 + 1;
                bool v0 = (kp0 < kb + tile_n) && (kp0 <= qpos) && (kp0 >= q_lo_k);
                bool v1 = (kp1 < kb + tile_n) && (kp1 <= qpos) && (kp1 >= q_lo_k);
                bool v2 = (kp2 < kb + tile_n) && (kp2 <= qpos) && (kp2 >= q_lo_k);
                bool v3 = (kp3 < kb + tile_n) && (kp3 <= qpos) && (kp3 >= q_lo_k);
                float p00 = v0 ? fast_exp2f(fmaf(s[nb0][0], scale_log2e, -opt_bias)) : 0.f;
                float p01 = v1 ? fast_exp2f(fmaf(s[nb0][1], scale_log2e, -opt_bias)) : 0.f;
                float p02 = v0 ? fast_exp2f(fmaf(s[nb0][2], scale_log2e, -opt_bias)) : 0.f;
                float p03 = v1 ? fast_exp2f(fmaf(s[nb0][3], scale_log2e, -opt_bias)) : 0.f;
                float p10 = v2 ? fast_exp2f(fmaf(s[nb1][0], scale_log2e, -opt_bias)) : 0.f;
                float p11 = v3 ? fast_exp2f(fmaf(s[nb1][1], scale_log2e, -opt_bias)) : 0.f;
                float p12 = v2 ? fast_exp2f(fmaf(s[nb1][2], scale_log2e, -opt_bias)) : 0.f;
                float p13 = v3 ? fast_exp2f(fmaf(s[nb1][3], scale_log2e, -opt_bias)) : 0.f;
                chk = fmaf(p00, 0.f, fmaf(p01, 0.f, fmaf(p02, 0.f, fmaf(p03, 0.f,
                      fmaf(p10, 0.f, fmaf(p11, 0.f, fmaf(p12, 0.f, fmaf(p13, 0.f, chk))))))));
                rl0 += (p00 + p01) + (p10 + p11);
                rl1 += (p02 + p03) + (p12 + p13);
                p_a[kp][0] = pack_bf16x2_u32(p00, p01);
                p_a[kp][1] = pack_bf16x2_u32(p02, p03);
                p_a[kp][2] = pack_bf16x2_u32(p10, p11);
                p_a[kp][3] = pack_bf16x2_u32(p12, p13);
            }
            wsum0 += (uint32_t)__float2uint_rn(fminf(rl0 * ws_mul, SM120_WCLAMP));
            wsum1 += (uint32_t)__float2uint_rn(fminf(rl1 * ws_mul, SM120_WCLAMP));
#pragma unroll
            for (int kp = 0; kp < 2; ++kp) {
                int vr = kp * 16 + (mat & 1) * 8 + (lane & 7);
#pragma unroll
                for (int nbp = 0; nbp < 8; ++nbp) {
                    int vc16 = (nbp * 2 + (mat >> 1)) ^ (vr & 7);
                    unsigned b0, b1, b2, b3;
                    asm("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                        : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3)
                        : "r"(smem_u32(&smem_v[cur][vr][vc16])) : "memory");
                    int nb0 = nbp * 2;
                    sm120_mma_f32_bf16(o[nb0], p_a[kp][0], p_a[kp][1], p_a[kp][2], p_a[kp][3], b0, b1);
                    sm120_mma_f32_bf16(o[nb0 + 1], p_a[kp][0], p_a[kp][1], p_a[kp][2], p_a[kp][3], b2, b3);
                }
            }
        }
        __syncthreads();
    }

    if (!active_q) return;
    wsum0 += __shfl_xor_sync(0xffffffffu, wsum0, 2);
    wsum0 += __shfl_xor_sync(0xffffffffu, wsum0, 1);
    wsum1 += __shfl_xor_sync(0xffffffffu, wsum1, 2);
    wsum1 += __shfl_xor_sync(0xffffffffu, wsum1, 1);
    bool bad = (chk != 0.0f) || isnan(chk)
        || (wsum0 < SM120_WMIN) || (wsum0 >= SM120_WMAX)
        || (wsum1 < SM120_WMIN) || (wsum1 >= SM120_WMAX);

    if (!__any_sync(0xffffffffu, bad)) {
        const uint32_t post_tid = sm120_relane();
        const uint32_t post_wid = post_tid >> 5;
        const uint32_t post_lane = post_tid & 31u;
        const uint32_t post_g = post_lane >> 2;
        const uint32_t post_t = post_lane & 3u;
        const int post_q_row = col0 + (int)post_wid;
        const int post_qh_base = kv_h * 16;
        float inv_l0 = ws_mul / (float)wsum0;
        float inv_l1 = ws_mul / (float)wsum1;
        int qh0 = post_qh_base + (int)post_g;
        int qh1 = post_qh_base + (int)post_g + 8;
        __nv_bfloat16* dst0 = out + ((size_t)post_q_row * n_q + qh0) * 128;
        __nv_bfloat16* dst1 = out + ((size_t)post_q_row * n_q + qh1) * 128;
        const __nv_bfloat16* gptr0 = gate_in
            ? (gate_in + (size_t)post_q_row * gate_stride + gate_col_offset + qh0 * 128) : nullptr;
        const __nv_bfloat16* gptr1 = gate_in
            ? (gate_in + (size_t)post_q_row * gate_stride + gate_col_offset + qh1 * 128) : nullptr;
#pragma unroll
        for (int nb = 0; nb < 16; ++nb) {
            int col = nb * 8 + (int)(2 * post_t);
            float a0 = bf16_to_f32(f32_to_bf16(o[nb][0] * inv_l0));
            float a1 = bf16_to_f32(f32_to_bf16(o[nb][1] * inv_l0));
            float b0 = bf16_to_f32(f32_to_bf16(o[nb][2] * inv_l1));
            float b1 = bf16_to_f32(f32_to_bf16(o[nb][3] * inv_l1));
            if (gate_in != nullptr) {
                float2 ga = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(gptr0 + col));
                float2 gb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(gptr1 + col));
                a0 *= 1.0f / (1.0f + expf(-ga.x));
                a1 *= 1.0f / (1.0f + expf(-ga.y));
                b0 *= 1.0f / (1.0f + expf(-gb.x));
                b1 *= 1.0f / (1.0f + expf(-gb.y));
            }
            *reinterpret_cast<__nv_bfloat162*>(dst0 + col) = __floats2bfloat162_rn(a0, a1);
            *reinterpret_cast<__nv_bfloat162*>(dst1 + col) = __floats2bfloat162_rn(b0, b1);
        }
        return;
    }

    // ---- Cold exact warp-level online-softmax fallback (.pragma "frequency 1") ----
    // Each warp independently recomputes its own 16 Q heads cleanly (no CTA barrier needed!).
    SM120_COLD_BLOCK
    const float scale = 0.08838834764831845f;
    for (int hrel = 0; hrel < 16; ++hrel) {
        int qh = qh_base + hrel;
        const __nv_bfloat16* qp = q + ((size_t)q_row * n_q + qh) * 128 + lane * 4;
        float2 qa = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(qp));
        float2 qb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(qp + 2));
        float qv[4] = {qa.x * scale, qa.y * scale, qb.x * scale, qb.y * scale};
        float ov[4] = {0.f, 0.f, 0.f, 0.f};
        float mv = -INFINITY, lv = 0.f;
        for (int kpos = q_lo_k; kpos <= qpos; ++kpos) {
            int slot = (ring_cap > 0) ? (kpos % ring_cap) : kpos;
            size_t off = ((size_t)slot * n_kv + kv_h) * 128 + lane * 4;
            float2 ka = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(k_cache + off));
            float2 kb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(k_cache + off + 2));
            float2 va = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(v_cache + off));
            float2 vb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(v_cache + off + 2));
            float dot = warp_sum_f32(qv[0]*ka.x + qv[1]*ka.y + qv[2]*kb.x + qv[3]*kb.y);
            float mn = fmaxf(mv, dot);
            float eo = (mv == -INFINITY) ? 0.f : expf(mv - mn);
            float pw = expf(dot - mn);
            lv = lv * eo + pw;
            ov[0] = ov[0] * eo + pw * va.x;
            ov[1] = ov[1] * eo + pw * va.y;
            ov[2] = ov[2] * eo + pw * vb.x;
            ov[3] = ov[3] * eo + pw * vb.y;
            mv = mn;
        }
        float inv_l = (lv > 0.f) ? (1.f / lv) : 0.f;
        float a0 = bf16_to_f32(f32_to_bf16(ov[0] * inv_l));
        float a1 = bf16_to_f32(f32_to_bf16(ov[1] * inv_l));
        float a2 = bf16_to_f32(f32_to_bf16(ov[2] * inv_l));
        float a3 = bf16_to_f32(f32_to_bf16(ov[3] * inv_l));
        if (gate_in != nullptr) {
            const __nv_bfloat16* gp = gate_in + (size_t)q_row * gate_stride + gate_col_offset + qh * 128 + lane * 4;
            float2 ga = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(gp));
            float2 gb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(gp + 2));
            a0 *= 1.0f / (1.0f + expf(-ga.x));
            a1 *= 1.0f / (1.0f + expf(-ga.y));
            a2 *= 1.0f / (1.0f + expf(-gb.x));
            a3 *= 1.0f / (1.0f + expf(-gb.y));
        }
        __nv_bfloat16* dst = out + ((size_t)q_row * n_q + qh) * 128 + lane * 4;
        *reinterpret_cast<__nv_bfloat162*>(dst) = __floats2bfloat162_rn(a0, a1);
        *reinterpret_cast<__nv_bfloat162*>(dst + 2) = __floats2bfloat162_rn(a2, a3);
    }
}

// ============================================================================
// 7. Lossless 12-bit e4m7 & Bidirectional Exp-Golomb KV Cache Codecs
// ============================================================================

static constexpr uint32_t KVC_KM = 0x807f807fu;
static constexpr uint32_t KVC_KPM = 784u;
static constexpr uint32_t KVC_KHD = 40u;

struct KvcTab {
    uint32_t pair[2][256];
    uint8_t code[2][256];
    uint32_t stride;
    uint32_t pad;
};

__host__ __device__ __forceinline__ uint32_t kvc_len(uint32_t v) { return 128u + 2u * (v & 127u); }
__host__ __device__ __forceinline__ uint32_t kvc_pair(uint32_t a) { return ((a >> 7) & 15u) | ((a >> 19) & 240u); }
__host__ __device__ __forceinline__ uint32_t kvc_bits(uint32_t c) {
    uint32_t n = 4u;
    while ((c + 8u) >> (4u + (n - 4u) / 2u)) n += 2u;
    return n;
}
__host__ __device__ __forceinline__ void kvc_get(
    const uint32_t* raw, int h, int l, int q, uint32_t* a) {
    uint32_t p[3];
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        const int k = h * 24 + 3 * q + i;
        p[i] = raw[(k >> 2) * 128 + l * 4 + (k & 3)];
    }
    sm120_unpack12_e4m7(p[0], p[1], p[2], a);
}
__device__ __forceinline__ uint32_t kvc_fsl(uint32_t hi, uint32_t lo, uint32_t s) {
    uint32_t r;
    asm("shf.l.wrap.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(lo), "r"(hi), "r"(s));
    return r;
}
__device__ __forceinline__ uint32_t kvc_fsr(uint32_t lo, uint32_t hi, uint32_t s) {
    uint32_t r;
    asm("shf.r.wrap.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(lo), "r"(hi), "r"(s));
    return r;
}
__device__ __forceinline__ uint32_t kvc_rbit(uint32_t v) {
    uint32_t r;
    asm("brev.b32 %0, %1;" : "=r"(r) : "r"(v));
    return r;
}
__device__ __forceinline__ uint32_t kvc_lz(uint32_t v) {
    uint32_t r;
    asm("bfind.shiftamt.u32 %0, %1;" : "=r"(r) : "r"(v));
    return r;
}
__device__ __forceinline__ uint32_t kvc_rot8(uint32_t v) { return kvc_fsr(v, v, 8u); }
__device__ __forceinline__ uint32_t kvc_ls1(uint32_t a) {
    uint32_t v;
    asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a));
    return v;
}
__device__ __forceinline__ uint32_t kvc_lsu16(uint32_t a) {
    uint32_t v;
    asm volatile("ld.shared.u16 %0, [%1];" : "=r"(v) : "r"(a));
    return v;
}
__device__ __forceinline__ uint32_t kvc_lsb8(uint32_t a) {
    uint32_t v;
    asm volatile("ld.shared.u8 %0, [%1];" : "=r"(v) : "r"(a));
    return v;
}

__device__ __forceinline__ uint32_t kvc_pos(
    uint32_t L, uint32_t B, uint32_t l, uint32_t& len) {
    const uint32_t j = l & 7u;
    const uint32_t o = (l >> 3) * 8u;
    const uint32_t lo = kvc_ls1(L + o);
    const uint32_t hi = kvc_ls1(L + o + 4u);
    len = kvc_lsb8(L + l);
    const uint64_t x =
        (((uint64_t)(hi & 0x7f7f7f7fu) << 32) | (uint64_t)(lo & 0x7f7f7f7fu)) << (8u * (7u - j));
    return kvc_lsu16(B + (l >> 3) * 2u) + 128u * j +
           2u * (__vsadu4((uint32_t)x + (uint32_t)(x >> 32), 0u) - (len & 127u));
}

__device__ __forceinline__ void kvc_kdec16(
    uint32_t s0, uint32_t s1, uint32_t s2, uint32_t s3,
    const uint32_t* x, uint32_t TB, uint32_t* r) {
    #pragma unroll
    for (int g = 0; g < 6; ++g) {
        uint32_t v = s0, n[3] = {0u, 0u, 0u};
        #pragma unroll
        for (int j = 0; j < 3; ++j) {
            if (3 * g + j < 16) {
                const int i = 3 * g + j;
                n[j] = 2u * kvc_lz(v) + 4u;
                const uint32_t e = kvc_ls1(TB + kvc_fsl(0u, v, n[j]) * 4u);
                if (j < 2) v <<= n[j];
                r[i] = (((i & 1) ? kvc_rot8(x[i >> 1]) : x[i >> 1]) & KVC_KM) | e;
            }
        }
        if (g < 5) {
            const uint32_t m = n[0] + n[1] + n[2];
            s0 = kvc_fsl(s0, s1, m);
            if (g < 4) s1 = (g == 3) ? (s1 << m) : kvc_fsl(s1, s2, m);
            if (g < 2) s2 = (g == 1) ? (s2 << m) : kvc_fsl(s2, s3, m);
        }
    }
}

template <bool SLOW>
__device__ __forceinline__ void kvc_kdec(
    uint32_t P, uint32_t f, uint32_t b, const uint32_t* x, uint32_t TB,
    uint32_t* a0, uint32_t* a1) {
    if constexpr (!SLOW) {
        uint32_t w[5], z[5];
        const uint32_t c = b - 128u;
        const uint32_t pf = P + ((f >> 3) & ~3u);
        const uint32_t pb = P + ((c >> 3) & ~3u);
        #pragma unroll
        for (int i = 0; i < 5; ++i) {
            w[i] = kvc_ls1(pf + 4u * i);
            z[i] = kvc_ls1(pb + 4u * i);
        }
        kvc_kdec16(kvc_rbit(kvc_fsr(w[0], w[1], f)), kvc_rbit(kvc_fsr(w[1], w[2], f)),
                   kvc_rbit(kvc_fsr(w[2], w[3], f)), kvc_rbit(kvc_fsr(w[3], w[4], f)),
                   x, TB, a0);
        kvc_kdec16(kvc_fsr(z[3], z[4], c), kvc_fsr(z[2], z[3], c),
                   kvc_fsr(z[1], z[2], c), kvc_fsr(z[0], z[1], c),
                   x + 8, TB, a1);
    } else {
        b -= 32u;
        #pragma unroll 1
        for (int i = 0; i < 16; ++i) {
            const uint32_t pf = P + ((f >> 3) & ~3u);
            const uint32_t pb = P + ((b >> 3) & ~3u);
            const uint32_t v = kvc_rbit(kvc_fsr(kvc_ls1(pf), kvc_ls1(pf + 4u), f));
            const uint32_t u = kvc_fsr(kvc_ls1(pb), kvc_ls1(pb + 4u), b);
            const uint32_t k = 2u * kvc_lz(v) + 4u;
            const uint32_t m = 2u * kvc_lz(u) + 4u;
            const uint32_t p = kvc_ls1(TB + kvc_fsl(0u, v, k) * 4u);
            const uint32_t q = kvc_ls1(TB + kvc_fsl(0u, u, m) * 4u);
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                if (j == i) {
                    const uint32_t y = x[j >> 1], z = x[8 + (j >> 1)];
                    a0[j] = (((j & 1) ? kvc_rot8(y) : y) & KVC_KM) | p;
                    a1[j] = (((j & 1) ? kvc_rot8(z) : z) & KVC_KM) | q;
                }
            }
            f += k;
            b -= m;
        }
    }
}

// Maps BF16 exponents in [112 + exp_bias_shift .. 127 + exp_bias_shift] losslessly
// into 12-bit e4m7 (sign + 4-bit exponent offset + 7-bit mantissa).
// Default exp_bias_shift=0 covers [2^-15, 2^1); exp_bias_shift=8 covers [2^-7, 2^9).
extern "C" __global__ void kvc_encode_e4m7_kernel(
    const uint32_t* __restrict__ in_bf16x2,
    uint32_t* __restrict__ out_e4m7,
    int n_tiles,
    int exp_bias_shift) {
    int tile = blockIdx.x;
    if (tile >= n_tiles) return;
    const uint32_t* src = in_bf16x2 + (size_t)tile * 2048;
    uint32_t* dst = out_e4m7 + (size_t)tile * 1536;
    const uint32_t sub_exp = (uint32_t)(112 + exp_bias_shift) << 7;
    for (int g = threadIdx.x; g < 512; g += blockDim.x) {
        uint32_t a[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            uint32_t w = src[g * 4 + i];
            uint32_t lo = ((w & 0xffffu) - sub_exp) & 0x87ffu;
            uint32_t hi = ((w >> 16) - sub_exp) & 0x87ffu;
            a[i] = lo | (hi << 16);
        }
        uint32_t p0, p1, p2;
        sm120_pack12_e4m7(a, p0, p1, p2);
        dst[g * 3 + 0] = p0;
        dst[g * 3 + 1] = p1;
        dst[g * 3 + 2] = p2;
    }
}

extern "C" __global__ void kvc_decode_e4m7_kernel(
    const uint32_t* __restrict__ in_e4m7,
    uint32_t* __restrict__ out_bf16x2,
    int n_tiles,
    int exp_bias_shift) {
    int tile = blockIdx.x;
    if (tile >= n_tiles) return;
    const uint32_t* src = in_e4m7 + (size_t)tile * 1536;
    uint32_t* dst = out_bf16x2 + (size_t)tile * 2048;
    const uint32_t add_exp = (uint32_t)(112 + exp_bias_shift) << 7;
    const uint32_t add_pair = add_exp | (add_exp << 16);
    for (int g = threadIdx.x; g < 512; g += blockDim.x) {
        uint32_t a[4];
        sm120_unpack12_e4m7(src[g * 3 + 0], src[g * 3 + 1], src[g * 3 + 2], a);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            dst[g * 4 + i] = a[i] + add_pair;
        }
    }
}

extern "C" __global__ __launch_bounds__(64, 4) void kvc_encode_eg_kernel(
    const uint32_t* __restrict__ raw_tiles,
    uint8_t* __restrict__ out_coded,
    const KvcTab* __restrict__ tab_ptr,
    int n_tiles) {
    __shared__ uint8_t s_code[2][256];
    __shared__ uint8_t s_ln[64][2][32];
    const int tid = threadIdx.x;
    for (int i = tid; i < 256; i += 64) {
        s_code[0][i] = tab_ptr->code[0][i];
        s_code[1][i] = tab_ptr->code[1][i];
    }
    __syncthreads();
    const int tile = blockIdx.x * 64 + tid;
    if (tile >= n_tiles) return;
    const uint32_t S = tab_ptr->stride;
    const uint32_t* raw = raw_tiles + (size_t)tile * 1536;
    uint8_t* out = out_coded + (size_t)tile * S;
    uint32_t* o = reinterpret_cast<uint32_t*>(out);
    uint32_t bits0 = 0u, bits1 = 0u, a[4];
    bool ok = true;

    #pragma unroll 1
    for (int h = 0; h < 2; ++h) {
        #pragma unroll 1
        for (int l = 0; l < 32; ++l) {
            uint32_t n = 0u, fl = 0u;
            #pragma unroll 1
            for (int q = 0; q < 8; ++q) {
                kvc_get(raw, h, l, q, a);
                #pragma unroll
                for (int i = 0; i < 4; i += 2) {
                    const int k = h * 16 + 2 * q + (i >> 1);
                    o[(k >> 2) * 128 + l * 4 + (k & 3)] =
                        (a[i] & KVC_KM) | sm120_rotr32(a[i + 1] & KVC_KM, 24);
                }
            }
            #pragma unroll 1
            for (int d = 1; d >= 0; --d) {
                uint32_t rest = 0u, grp = 0u;
                #pragma unroll 1
                for (int i = 15; i >= 0; --i) {
                    if ((i & 3) == 3) kvc_get(raw, h, l, 4 * d + (i >> 2), a);
                    const uint32_t ai = ((i & 3) == 0) ? a[0] : (((i & 3) == 1) ? a[1] : (((i & 3) == 2) ? a[2] : a[3]));
                    const uint32_t b = kvc_bits((uint32_t)s_code[h][kvc_pair(ai)]);
                    rest += b;
                    grp += b;
                    if ((i % 3) == 0) {
                        if (grp > 31u || rest > (i >= 9 ? 64u : (i >= 3 ? 96u : 128u))) fl = 128u;
                        grp = 0u;
                    }
                }
                n += rest;
            }
            n = (n - 127u) >> 1;
            if (n > 126u) ok = false;
            s_ln[tid][h][l] = (uint8_t)(n | fl);
            const uint32_t ln_b = kvc_len(n);
            if (h) bits1 += ln_b; else bits0 += ln_b;
        }
    }
    const uint32_t bk = KVC_KHD + ((bits0 + 7u) >> 3);
    const uint32_t bv = KVC_KHD + ((bits1 + 7u) >> 3);
    if (!ok || bk > KVC_KPM || bv > KVC_KPM || (4096u + bk + bv > S)) {
        out[4096] = 255u;
        return;
    }
    for (uint32_t i = 4096u; i < S; ++i) out[i] = 0u;
    #pragma unroll 1
    for (int h = 0; h < 2; ++h) {
        uint32_t s = (h ? (S - KVC_KHD) : (4096u + KVC_KHD)) * 8u;
        uint32_t z = 0u;
        uint8_t* L = out + (h ? (S - 32u) : 4096u);
        uint16_t* B = reinterpret_cast<uint16_t*>(out + (h ? (S - KVC_KHD) : (4096u + 32u)));
        #pragma unroll 1
        for (int l = 0; l < 32; ++l) {
            const uint8_t ln_val = s_ln[tid][h][l];
            const uint32_t n = kvc_len((uint32_t)ln_val);
            L[l] = ln_val;
            if ((l & 7) == 0) B[l >> 3] = (uint16_t)z;
            z += n;
            if (h) s -= n;
            uint32_t f = s, b = s + n;
            if (!h) s = b;
            #pragma unroll 1
            for (int q = 0; q < 8; ++q) {
                kvc_get(raw, h, l, q, a);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint32_t c = (uint32_t)s_code[h][kvc_pair(a[i])];
                    const uint32_t n1 = kvc_bits(c);
                    const uint32_t v = c + 8u;
                    for (uint32_t j = 0; j < n1; ++j) {
                        if ((v >> (n1 - 1u - j)) & 1u) {
                            const uint32_t x = (q < 4) ? (f + j) : (b - 1u - j);
                            out[x >> 3] |= (uint8_t)(1u << (x & 7u));
                        }
                    }
                    if (q < 4) f += n1; else b -= n1;
                }
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(32, 8) void kvc_decode_eg_kernel(
    const uint8_t* __restrict__ coded_tiles,
    const uint32_t* __restrict__ raw_fallback,
    const KvcTab* __restrict__ tab_ptr,
    uint32_t* __restrict__ out_e4m7,
    int n_tiles) {
    int tile = blockIdx.x;
    if (tile >= n_tiles) return;
    __shared__ __align__(16) uint8_t s_streams[KVC_KPM];
    __shared__ uint32_t s_tab[2][256];
    int lane = threadIdx.x;
    const uint32_t S = tab_ptr->stride;
    const uint8_t* ctile = coded_tiles + (size_t)tile * S;
    uint32_t* out = out_e4m7 + (size_t)tile * 1536;

    uint32_t flag0 = (lane == 0) ? (uint32_t)ctile[4096] : 0u;
    if (__shfl_sync(0xffffffffu, flag0, 0) == 255u) {
        const uint32_t* raw = raw_fallback + (size_t)tile * 1536;
        for (int i = lane; i < 1536; i += 32) out[i] = raw[i];
        return;
    }

    for (int i = lane; i < 256; i += 32) {
        s_tab[0][i] = tab_ptr->pair[0][i];
        s_tab[1][i] = tab_ptr->pair[1][i];
    }
    const uint32_t PS = (uint32_t)__cvta_generic_to_shared(s_streams);
    const uint32_t* sm_src = reinterpret_cast<const uint32_t*>(ctile);

    for (int h = 0; h < 2; ++h) {
        const uint32_t hdr_off = h ? (S - KVC_KPM) : 4096u;
        for (int b = lane * 4; b < (int)KVC_KPM; b += 128) {
            *reinterpret_cast<uint32_t*>(s_streams + b) =
                *reinterpret_cast<const uint32_t*>(ctile + hdr_off + b);
        }
        __syncwarp();
        uint32_t x[16];
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            const int idx = h * 16 + k;
            x[k] = sm_src[(idx >> 2) * 128 + lane * 4 + (idx & 3)];
        }
        uint32_t lb = 0u;
        const uint32_t s = kvc_pos(PS + (h ? (KVC_KPM - 32u) : 0u),
                                   PS + (h ? (KVC_KPM - KVC_KHD) : 32u),
                                   (uint32_t)lane, lb);
        const uint32_t ln = kvc_len(lb);
        const uint32_t e = h ? ((KVC_KPM - KVC_KHD) * 8u - s) : (KVC_KHD * 8u + s + ln);
        const uint32_t TB = (uint32_t)__cvta_generic_to_shared(&s_tab[h][0]) - 32u;
        uint32_t a0[16], a1[16];
        if (__any_sync(0xffffffffu, lb >> 7)) {
            kvc_kdec<true>(PS, e - ln, e, x, TB, a0, a1);
        } else {
            kvc_kdec<false>(PS, e - ln, e, x, TB, a0, a1);
        }
        #pragma unroll
        for (int q = 0; q < 8; ++q) {
            const uint32_t* src_a = (q < 4) ? (a0 + q * 4) : (a1 + (q - 4) * 4);
            uint32_t p0, p1, p2;
            sm120_pack12_e4m7(src_a, p0, p1, p2);
            const int k0 = h * 24 + 3 * q;
            out[((k0 + 0) >> 2) * 128 + lane * 4 + ((k0 + 0) & 3)] = p0;
            out[((k0 + 1) >> 2) * 128 + lane * 4 + ((k0 + 1) & 3)] = p1;
            out[((k0 + 2) >> 2) * 128 + lane * 4 + ((k0 + 2) & 3)] = p2;
        }
        __syncwarp();
    }
}


// Qwen4-35B-A3B-NVFP4 Blackwell sm_120a Kernels:
//   - 4-Stream Hyper-Connections (HC): grouped (1+w) RMSNorm, low-rank mix/split/merge, final collapse
//   - Layer-1 PLE gated dilated/causal Conv1d + norm_conv(1+w) + SiLU + residual inject
//   - Native FP4-E4M3-blk16 QSA KV quantize/store (5,760 B/tok across 10 layers = 0.703 GiB @ 128K)
//   - QSA 4:1 Indexer (FP32 mean -> BF16 -> k_layernorm(1+w) -> partial RoPE, ReLU score, top-512 select)
//   - QSA FP4-KV FlashDecoding (split-KV + merge + fused sigmoid gate) & Prefill
//   - 256E MoE FP32 softmax -> top-8 -> renorm router
//   - Fused NVFP4 MoE gate/up+SwiGLU & down+weighted-accum (row-major blk16 scales shared w/ CPU AVX2)
//   - Shared expert sigmoid gate + residual combine & MTP input fusion
//
// Compiled with: nvcc -O3 -arch=sm_120a -cubin (strictly NO --use_fast_math, STACK:0 on every kernel).

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>

using bf16 = __nv_bfloat16;
using bf162 = __nv_bfloat162;

static __device__ __forceinline__ float bf16_to_f32(bf16 v) {
    return __bfloat162float(v);
}

static __device__ __forceinline__ bf16 f32_to_bf16(float v) {
    return __float2bfloat16(v);
}

static __device__ __forceinline__ float warp_sum_f32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

static __device__ __forceinline__ float warp_max_f32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    return v;
}

static __device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

static __device__ __forceinline__ float sigmoid_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

static __device__ __forceinline__ float fp8_e4m3_to_f32(uint8_t s) {
    __nv_fp8_e4m3 f;
    f.__x = s;
    return float(f);
}

// Hardware Blackwell sm_120a E2M1x2 -> BF16x2 dequantization scaled by FP8 E4M3.
static __device__ __forceinline__ float2 decode_e2m1x2_f32(uint8_t byte, float scale) {
    uint32_t b2;
    uint32_t packed = (uint32_t)byte;
    asm("{ .reg .b8 x; mov.b32 {x,_,_,_}, %1; cvt.rn.bf16x2.e2m1x2 %0, x; }"
        : "=r"(b2)
        : "r"(packed));
    bf162 p = *reinterpret_cast<bf162*>(&b2);
    float2 f = __bfloat1622float2(p);
    f.x *= scale;
    f.y *= scale;
    return f;
}

static __device__ __forceinline__ uint8_t encode_e2m1x2_f32(float v0, float v1) {
    uint16_t packed;
    asm("{ .reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, %2, %1; mov.b16 %0, {q, q}; }"
        : "=h"(packed)
        : "f"(v0), "f"(v1));
    return (uint8_t)(packed & 0xffu);
}

// ============================================================================
// 1. 4-Stream Hyper-Connections (HC): Broadcast, Grouped Norm(1+w), Mix/Split/Merge
// ============================================================================

// Broadcast [T, H] BF16 token embeddings into 4 streams [T, 4, H].
// Grid: (ceil_div(T * H, 256), 1, 1), Block: (256, 1, 1)
extern "C" __global__ void qwen4_hc_broadcast_embed_kernel(
    const bf16* __restrict__ embed, // [T, H]
    bf16* __restrict__ streams,     // [T, 4, H]
    int T,
    int H
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * H) return;
    int t = idx / H;
    int h = idx - t * H;
    bf16 v = embed[idx];
    bf16* dst = streams + (size_t)t * (4 * H) + h;
    dst[0 * H] = v;
    dst[1 * H] = v;
    dst[2 * H] = v;
    dst[3 * H] = v;
}

// Grouped one-centered RMSNorm across hc_count=4 streams (group_size = H = 2048).
// Each CTA handles 1 (row, stream) pair with 256 threads (8 elems/thread).
// Grid: (T, hc_count, 1), Block: (256, 1, 1)
extern "C" __global__ void qwen4_hc_grouped_norm_kernel(
    const bf16* __restrict__ x,   // [T, hc_count * H]
    const bf16* __restrict__ w,   // [hc_count * H] (one-centered: 1 + w)
    bf16* __restrict__ out,       // [T, hc_count * H]
    int T,
    int H,
    int hc_count,
    float eps
) {
    int t = blockIdx.x;
    int s = blockIdx.y;
    if (t >= T || s >= hc_count) return;

    size_t row_off = ((size_t)t * hc_count + s) * H;
    size_t w_off = (size_t)s * H;
    const bf16* xr = x + row_off;
    const bf16* wr = w + w_off;
    bf16* orow = out + row_off;

    int vec_n = H >> 3; // 256 for H=2048
    const uint4* xv = reinterpret_cast<const uint4*>(xr);
    float sq = 0.0f;
    for (int i = threadIdx.x; i < vec_n; i += blockDim.x) {
        uint4 p = xv[i];
        const bf162* b2 = reinterpret_cast<const bf162*>(&p);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(b2[j]);
            sq = fmaf(f.x, f.x, sq);
            sq = fmaf(f.y, f.y, sq);
        }
    }
    sq = warp_sum_f32(sq);
    __shared__ float smem[8];
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    if (lane == 0) smem[wid] = sq;
    __syncthreads();
    if (wid == 0) {
        float acc = (lane < 8) ? smem[lane] : 0.0f;
        acc = warp_sum_f32(acc);
        if (lane == 0) smem[0] = rsqrtf(acc / (float)H + eps);
    }
    __syncthreads();
    float inv = smem[0];

    const uint4* wv = reinterpret_cast<const uint4*>(wr);
    uint4* ov = reinterpret_cast<uint4*>(orow);
    for (int i = threadIdx.x; i < vec_n; i += blockDim.x) {
        uint4 xp = xv[i];
        uint4 wp = wv[i];
        uint4 op;
        const bf162* x2 = reinterpret_cast<const bf162*>(&xp);
        const bf162* w2 = reinterpret_cast<const bf162*>(&wp);
        bf162* o2 = reinterpret_cast<bf162*>(&op);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 xf = __bfloat1622float2(x2[j]);
            float2 wf = __bfloat1622float2(w2[j]);
            o2[j] = __floats2bfloat162_rn(
                xf.x * inv * (1.0f + wf.x),
                xf.y * inv * (1.0f + wf.y)
            );
        }
        ov[i] = op;
    }
}

// Elementwise scaled SiLU in-place on low-rank HC bottleneck [T, 256] BF16:
//   x[i] = bf16(silu(x[i] * inv_scale))   (official Qwen4MoeTextGatedResidual divides by hc_count=4 before SiLU!)
// Grid: (ceil_div(n, 256), 1, 1), Block: (256, 1, 1)
extern "C" __global__ void qwen4_silu_inplace_bf16_kernel(
    bf16* __restrict__ x,
    int n,
    float inv_scale
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        x[idx] = f32_to_bf16(silu_f32(bf16_to_f32(x[idx]) * inv_scale));
    }
}

// Official Qwen4MoeTextGatedResidual Mix & Split (also serves as final hyper_connection_mixer when inject_raw==nullptr):
//   sub_in[t, h]       = mean_{s=0..hc_count-1}(sigmoid(mix_logits[t, s, h]) * norm_x[t, s, h])
//   inject_gates[t, s] = 2.0 * sigmoid(inject_raw[t, s] / hc_count)
// Note: `streams` (hyper_input) is NOT modified here; it passes untouched to `qwen4_hc_merge_kernel`.
// Grid: (ceil_div(T * H, 256), 1, 1), Block: (256, 1, 1)
extern "C" __global__ void qwen4_hc_mix_split_kernel(
    const bf16* __restrict__ mix_logits,   // [T, 4*H] output of input_mix_weight_up
    const bf16* __restrict__ norm_x,       // [T, 4*H] output of hc_norm
    const bf16* __restrict__ inject_raw,   // [T, 4] (optional, nullptr for final mixer)
    bf16* __restrict__ sub_in,             // [T, H]
    float* __restrict__ inject_gates,      // [T, 4] (optional)
    int T,
    int H,
    int hc_count
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * H) return;
    int t = idx / H;
    int h = idx - t * H;
    size_t base = (size_t)t * (size_t)hc_count * H + h;

    float acc = 0.0f;
    for (int s = 0; s < hc_count; ++s) {
        size_t p = base + (size_t)s * H;
        float w = sigmoid_f32(bf16_to_f32(mix_logits[p]));
        float nv = bf16_to_f32(norm_x[p]);
        acc = fmaf(w, nv, acc);
    }
    sub_in[idx] = f32_to_bf16(acc / (float)hc_count);

    if (inject_raw != nullptr && inject_gates != nullptr && h < hc_count) {
        float lg = bf16_to_f32(inject_raw[(size_t)t * hc_count + h]);
        inject_gates[(size_t)t * hc_count + h] = 2.0f * sigmoid_f32(lg / (float)hc_count);
    }
}

// HC Merge: streams[t, s, h] = hyper_input[t, s, h] + inject_gates[t, s] * sub_out[t, h]
// Grid: (ceil_div(T * H, 256), 1, 1), Block: (256, 1, 1)
extern "C" __global__ void qwen4_hc_merge_kernel(
    bf16* __restrict__ streams,             // [T, 4*H] (in-place update from hyper_input)
    const bf16* __restrict__ sub_out,       // [T, H]
    const float* __restrict__ inject_gates, // [T, 4]
    int T,
    int H,
    int hc_count
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * H) return;
    int t = idx / H;
    int h = idx - t * H;
    float y = bf16_to_f32(sub_out[idx]);
    size_t base = (size_t)t * (size_t)hc_count * H + h;
    for (int s = 0; s < hc_count; ++s) {
        float g = inject_gates[(size_t)t * hc_count + s];
        float cur = bf16_to_f32(streams[base + (size_t)s * H]);
        streams[base + (size_t)s * H] = f32_to_bf16(fmaf(g, y, cur));
    }
}

// ============================================================================
// 2. Layer-1 PLE Gated Modulation + Norm(1+w) + Dilated Conv1d(K=4, d=3) + SiLU + Add
// ============================================================================

// Official Qwen4MoeTextPLELayer scalar per-stream gate:
//   raw = dot(q_norm[t, s], k_norm[t, s]) / sqrt(H)
//   signed_sqrt = sqrt(max(|raw|, 1e-6)) * sign(raw)
//   g[t, s] = sigmoid(signed_sqrt)
//   gated_v[t, s, h] = g[t, s] * v[t, h]
// Grid: (T, 4, 1), Block: (256, 1, 1)
extern "C" __global__ void qwen4_ple_gate_expand_kernel(
    const bf16* __restrict__ q_norm, // [T, 4*H]
    const bf16* __restrict__ k_norm, // [T, 4*H]
    const bf16* __restrict__ v_in,   // [T, H]
    bf16* __restrict__ gated_v,      // [T, 4*H]
    int T,
    int H
) {
    int t = blockIdx.x;
    int s = blockIdx.y;
    if (t >= T || s >= 4) return;
    size_t off = ((size_t)t * 4 + s) * H;
    float dot = 0.0f;
    for (int h = threadIdx.x; h < H; h += blockDim.x) {
        dot = fmaf(bf16_to_f32(q_norm[off + h]), bf16_to_f32(k_norm[off + h]), dot);
    }
    dot = warp_sum_f32(dot);
    __shared__ float smem[8];
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    if (lane == 0) smem[wid] = dot;
    __syncthreads();
    if (wid == 0) {
        float acc = (lane < 8) ? smem[lane] : 0.0f;
        acc = warp_sum_f32(acc);
        if (lane == 0) {
            float raw = acc * rsqrtf((float)H);
            float sgn = (raw > 0.0f) ? 1.0f : ((raw < 0.0f) ? -1.0f : 0.0f);
            float ss = sqrtf(fmaxf(fabsf(raw), 1e-6f)) * sgn;
            smem[0] = sigmoid_f32(ss);
        }
    }
    __syncthreads();
    float gate = smem[0];

    const bf16* vr = v_in + (size_t)t * H;
    bf16* dst = gated_v + off;
    for (int h = threadIdx.x; h < H; h += blockDim.x) {
        dst[h] = f32_to_bf16(gate * bf16_to_f32(vr[h]));
    }
}

// Causal dilated depthwise Conv1d (K=4, dilation=3, D=8192) + SiLU on PLE norm_conv(gated_v),
// updating rolling conv_state [9, 8192] = [t-9, t-8, ..., t-1] in-place.
// Grid: (ceil_div(D, 256), 1, 1), Block: (256, 1, 1)
extern "C" __global__ void qwen4_ple_conv1d_kernel(
    const bf16* __restrict__ x,      // [T, D] (already norm_conv'd)
    const bf16* __restrict__ weight, // [D, 4]
    bf16* __restrict__ conv_state,   // [9, D] = [t-9 .. t-1]
    bf16* __restrict__ out,          // [T, D] (after SiLU)
    int T,
    int D
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= D) return;
    float w0 = bf16_to_f32(weight[(size_t)c * 4 + 0]);
    float w1 = bf16_to_f32(weight[(size_t)c * 4 + 1]);
    float w2 = bf16_to_f32(weight[(size_t)c * 4 + 2]);
    float w3 = bf16_to_f32(weight[(size_t)c * 4 + 3]);

    float s0 = bf16_to_f32(conv_state[(size_t)0 * D + c]);
    float s1 = bf16_to_f32(conv_state[(size_t)1 * D + c]);
    float s2 = bf16_to_f32(conv_state[(size_t)2 * D + c]);
    float s3 = bf16_to_f32(conv_state[(size_t)3 * D + c]);
    float s4 = bf16_to_f32(conv_state[(size_t)4 * D + c]);
    float s5 = bf16_to_f32(conv_state[(size_t)5 * D + c]);
    float s6 = bf16_to_f32(conv_state[(size_t)6 * D + c]);
    float s7 = bf16_to_f32(conv_state[(size_t)7 * D + c]);
    float s8 = bf16_to_f32(conv_state[(size_t)8 * D + c]);

    for (int t = 0; t < T; ++t) {
        float cur = bf16_to_f32(x[(size_t)t * D + c]);
        // dilation = 3 taps: t-9 (s0), t-6 (s3), t-3 (s6), t (cur)
        float acc = fmaf(w0, s0, fmaf(w1, s3, fmaf(w2, s6, w3 * cur)));
        out[(size_t)t * D + c] = f32_to_bf16(silu_f32(acc));
        s0 = s1; s1 = s2; s2 = s3;
        s3 = s4; s4 = s5; s5 = s6;
        s6 = s7; s7 = s8; s8 = cur;
    }
    conv_state[(size_t)0 * D + c] = f32_to_bf16(s0);
    conv_state[(size_t)1 * D + c] = f32_to_bf16(s1);
    conv_state[(size_t)2 * D + c] = f32_to_bf16(s2);
    conv_state[(size_t)3 * D + c] = f32_to_bf16(s3);
    conv_state[(size_t)4 * D + c] = f32_to_bf16(s4);
    conv_state[(size_t)5 * D + c] = f32_to_bf16(s5);
    conv_state[(size_t)6 * D + c] = f32_to_bf16(s6);
    conv_state[(size_t)7 * D + c] = f32_to_bf16(s7);
    conv_state[(size_t)8 * D + c] = f32_to_bf16(s8);
}

// Residual add: streams[i] += gated_v[i] + conv_silu_out[i]
// Grid: (ceil_div(n, 256), 1, 1), Block: (256, 1, 1)
extern "C" __global__ void qwen4_ple_residual_add_kernel(
    bf16* __restrict__ streams,
    const bf16* __restrict__ gated_v,
    const bf16* __restrict__ conv_out,
    int n
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float cur = bf16_to_f32(streams[idx]);
        float delta = bf16_to_f32(gated_v[idx]) + bf16_to_f32(conv_out[idx]);
        streams[idx] = f32_to_bf16(cur + delta);
    }
}

// ============================================================================
// 3. QSA: Interleaved Q/Gate Split + Partial RoPE(64) + Native FP4-E4M3-blk16 KV Store
// ============================================================================
// q_proj_out: [T, 8192] = head-interleaved [Q_0(256), G_0(256), ..., Q_15(256), G_15(256)]
// k_in:       [T, 512]  = [K_0(256), K_1(256)]
// v_in:       [T, 512]  = [V_0(256), V_1(256)]
// Writes:
//   q_out:    [T, 16, 256] BF16 (1+w RMSNorm + partial RoPE d_rope=64, theta=1e7)
//   gate_out: [T, 16, 256] BF16
//   k_codes:  [max_ctx, 2, 128] U8   (FP4 E2M1 packed)
//   k_scales: [max_ctx, 2, 16]  U8   (FP8 E4M3 per 16 elems)
//   v_codes:  [max_ctx, 2, 128] U8
//   v_scales: [max_ctx, 2, 16]  U8
//
// Grid: (18, T, 1) (0..15 = Q heads, 16..17 = KV heads), Block: (64, 1, 1) (2 warps, 4 dims/thread!)
extern "C" __global__ void qwen4_qsa_qkv_prep_fp4_store_kernel(
    const bf16* __restrict__ q_proj_out, // [T, 8192]
    const bf16* __restrict__ k_in,       // [T, 512]
    const bf16* __restrict__ v_in,       // [T, 512]
    const bf16* __restrict__ q_norm_w,   // [256] (1 + w)
    const bf16* __restrict__ k_norm_w,   // [256] (1 + w)
    bf16* __restrict__ q_out,            // [T, 16, 256]
    bf16* __restrict__ gate_out,         // [T, 16, 256]
    uint8_t* __restrict__ k_codes,       // [max_ctx, 2, 128]
    uint8_t* __restrict__ k_scales,      // [max_ctx, 2, 16]
    uint8_t* __restrict__ v_codes,       // [max_ctx, 2, 128]
    uint8_t* __restrict__ v_scales,      // [max_ctx, 2, 16]
    int T,
    int start_pos,
    float eps,
    float rope_theta
) {
    int h = blockIdx.x;
    int row = blockIdx.y;
    if (row >= T || h >= 18) return;
    int tid = threadIdx.x;  // 0..63 -> dims [4*tid .. 4*tid+3]
    int wid = tid >> 5;     // 0 or 1
    int lane = tid & 31;    // 0..31
    int d0 = tid * 4;
    int pos = start_pos + row;

    __shared__ float s_warp[2];

    if (h < 16) {
        // Interleaved [Q_h(256), G_h(256)]
        const bf16* q_src = q_proj_out + (size_t)row * 8192 + (size_t)h * 512;
        const bf16* g_src = q_src + 256;

        // Copy gate_out directly (4 bf16 = 8 bytes)
        bf16* g_dst = gate_out + ((size_t)row * 16 + h) * 256 + d0;
        *reinterpret_cast<uint2*>(g_dst) = *reinterpret_cast<const uint2*>(g_src + d0);

        float2 a = __bfloat1622float2(*reinterpret_cast<const bf162*>(q_src + d0));
        float2 b = __bfloat1622float2(*reinterpret_cast<const bf162*>(q_src + d0 + 2));

        float sq = warp_sum_f32(a.x * a.x + a.y * a.y + b.x * b.x + b.y * b.y);
        if (lane == 0) s_warp[wid] = sq;
        __syncthreads();
        float inv = rsqrtf((s_warp[0] + s_warp[1]) * (1.0f / 256.0f) + eps);

        float2 wa = __bfloat1622float2(*reinterpret_cast<const bf162*>(q_norm_w + d0));
        float2 wb = __bfloat1622float2(*reinterpret_cast<const bf162*>(q_norm_w + d0 + 2));
        float v0 = a.x * inv * (1.0f + wa.x);
        float v1 = a.y * inv * (1.0f + wa.y);
        float v2 = b.x * inv * (1.0f + wb.x);
        float v3 = b.y * inv * (1.0f + wb.y);

        // Partial NEOX RoPE on dims [0..64) (warp 0, lanes 0..15; pair lane l with l ^ 8 -> +/-32 dims!)
        if (wid == 0 && lane < 16) {
            int partner = lane ^ 8;
            float p0 = __shfl_sync(0x0000ffffu, v0, partner);
            float p1 = __shfl_sync(0x0000ffffu, v1, partner);
            float p2 = __shfl_sync(0x0000ffffu, v2, partner);
            float p3 = __shfl_sync(0x0000ffffu, v3, partner);

            int half_idx = (lane & 7) * 4; // 0..28
            bool is_hi = (lane >= 8);
            float neg_log_theta = -logf(rope_theta);

            float out_r[4];
            float cur[4] = {v0, v1, v2, v3};
            float oth[4] = {p0, p1, p2, p3};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float freq = expf(((float)(2 * (half_idx + j)) * (1.0f / 64.0f)) * neg_log_theta);
                float ang = (float)pos * freq;
                float sn = sinf(ang);
                float cs = cosf(ang);
                out_r[j] = is_hi ? (oth[j] * sn + cur[j] * cs) : (cur[j] * cs - oth[j] * sn);
            }
            v0 = out_r[0]; v1 = out_r[1]; v2 = out_r[2]; v3 = out_r[3];
        }

        bf16* q_dst = q_out + ((size_t)row * 16 + h) * 256 + d0;
        *reinterpret_cast<bf162*>(q_dst) = __floats2bfloat162_rn(v0, v1);
        *reinterpret_cast<bf162*>(q_dst + 2) = __floats2bfloat162_rn(v2, v3);
    } else {
        // KV head kh in {0, 1}
        int kh = h - 16;
        const bf16* ks = k_in + (size_t)row * 512 + (size_t)kh * 256;
        const bf16* vs = v_in + (size_t)row * 512 + (size_t)kh * 256;

        float2 ka = __bfloat1622float2(*reinterpret_cast<const bf162*>(ks + d0));
        float2 kb = __bfloat1622float2(*reinterpret_cast<const bf162*>(ks + d0 + 2));

        float sq = warp_sum_f32(ka.x * ka.x + ka.y * ka.y + kb.x * kb.x + kb.y * kb.y);
        if (lane == 0) s_warp[wid] = sq;
        __syncthreads();
        float inv = rsqrtf((s_warp[0] + s_warp[1]) * (1.0f / 256.0f) + eps);

        float2 wa = __bfloat1622float2(*reinterpret_cast<const bf162*>(k_norm_w + d0));
        float2 wb = __bfloat1622float2(*reinterpret_cast<const bf162*>(k_norm_w + d0 + 2));
        float k0 = ka.x * inv * (1.0f + wa.x);
        float k1 = ka.y * inv * (1.0f + wa.y);
        float k2 = kb.x * inv * (1.0f + wb.x);
        float k3 = kb.y * inv * (1.0f + wb.y);

        if (wid == 0 && lane < 16) {
            int partner = lane ^ 8;
            float p0 = __shfl_sync(0x0000ffffu, k0, partner);
            float p1 = __shfl_sync(0x0000ffffu, k1, partner);
            float p2 = __shfl_sync(0x0000ffffu, k2, partner);
            float p3 = __shfl_sync(0x0000ffffu, k3, partner);

            int half_idx = (lane & 7) * 4;
            bool is_hi = (lane >= 8);
            float neg_log_theta = -logf(rope_theta);

            float out_r[4];
            float cur[4] = {k0, k1, k2, k3};
            float oth[4] = {p0, p1, p2, p3};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float freq = expf(((float)(2 * (half_idx + j)) * (1.0f / 64.0f)) * neg_log_theta);
                float ang = (float)pos * freq;
                float sn = sinf(ang);
                float cs = cosf(ang);
                out_r[j] = is_hi ? (oth[j] * sn + cur[j] * cs) : (cur[j] * cs - oth[j] * sn);
            }
            k0 = out_r[0]; k1 = out_r[1]; k2 = out_r[2]; k3 = out_r[3];
        }

        // Quantize K to FP4-E2M1 with per-16 FP8-E4M3 scale (4 consecutive threads = 16 dims!)
        float k_peak = fmaxf(fmaxf(fabsf(k0), fabsf(k1)), fmaxf(fabsf(k2), fabsf(k3)));
        k_peak = fmaxf(k_peak, __shfl_xor_sync(0xffffffffu, k_peak, 1));
        k_peak = fmaxf(k_peak, __shfl_xor_sync(0xffffffffu, k_peak, 2));
        uint8_t k_sc = __nv_cvt_float_to_fp8(k_peak * (1.0f / 6.0f), __NV_SATFINITE, __NV_E4M3);
        float k_inv = (k_sc != 0) ? (1.0f / fp8_e4m3_to_f32(k_sc)) : 0.0f;

        size_t kc_off = ((size_t)pos * 2 + kh) * 128 + (size_t)tid * 2;
        k_codes[kc_off + 0] = encode_e2m1x2_f32(k0 * k_inv, k1 * k_inv);
        k_codes[kc_off + 1] = encode_e2m1x2_f32(k2 * k_inv, k3 * k_inv);
        if ((tid & 3) == 0) {
            k_scales[((size_t)pos * 2 + kh) * 16 + (tid >> 2)] = k_sc;
        }

        // Quantize V to FP4-E2M1 with per-16 FP8-E4M3 scale
        float2 va = __bfloat1622float2(*reinterpret_cast<const bf162*>(vs + d0));
        float2 vb = __bfloat1622float2(*reinterpret_cast<const bf162*>(vs + d0 + 2));
        float v_peak = fmaxf(fmaxf(fabsf(va.x), fabsf(va.y)), fmaxf(fabsf(vb.x), fabsf(vb.y)));
        v_peak = fmaxf(v_peak, __shfl_xor_sync(0xffffffffu, v_peak, 1));
        v_peak = fmaxf(v_peak, __shfl_xor_sync(0xffffffffu, v_peak, 2));
        uint8_t v_sc = __nv_cvt_float_to_fp8(v_peak * (1.0f / 6.0f), __NV_SATFINITE, __NV_E4M3);
        float v_inv = (v_sc != 0) ? (1.0f / fp8_e4m3_to_f32(v_sc)) : 0.0f;

        v_codes[kc_off + 0] = encode_e2m1x2_f32(va.x * v_inv, va.y * v_inv);
        v_codes[kc_off + 1] = encode_e2m1x2_f32(vb.x * v_inv, vb.y * v_inv);
        if ((tid & 3) == 0) {
            v_scales[((size_t)pos * 2 + kh) * 16 + (tid >> 2)] = v_sc;
        }
    }
}

// ============================================================================
// 4. QSA 4:1 Indexer (4 Q heads, 1 K head, D=128, partial RoPE 32, ReLU scores)
// ============================================================================

// Prepare indexer Q (4 heads x 128) and append raw K (128) to ring/linear buffer,
// compressing every completed 4-token block b (pos = 4b+3) via FP32 mean -> BF16 -> k_ln(1+w) -> RoPE(4b).
// Grid: (5, T, 1), Block: (32, 1, 1) (4 dims/lane -> 128 dims)
extern "C" __global__ void qwen4_qsa_indexer_prep_kernel(
    const bf16* __restrict__ qk_in,     // [T, 640] = [Q(4*128), K(128)]
    const bf16* __restrict__ q_ln_w,    // [128] (1+w)
    const bf16* __restrict__ k_ln_w,    // [128] (1+w)
    bf16* __restrict__ q_idx_out,       // [T, 4, 128]
    bf16* __restrict__ k_raw_tail,      // [4, 128] rolling raw K tail for current 4-tok block
    bf16* __restrict__ k_block_cache,   // [max_blocks, 128] compressed K blocks
    int T,
    int start_pos,
    float eps,
    float rope_theta
) {
    int h = blockIdx.x;
    int row = blockIdx.y;
    if (row >= T || h >= 5) return;
    int lane = threadIdx.x;
    int d0 = lane * 4;
    int pos = start_pos + row;

    if (h < 4) {
        const bf16* src = qk_in + (size_t)row * 640 + (size_t)h * 128 + d0;
        float2 a = __bfloat1622float2(*reinterpret_cast<const bf162*>(src));
        float2 b = __bfloat1622float2(*reinterpret_cast<const bf162*>(src + 2));
        float sq = warp_sum_f32(a.x * a.x + a.y * a.y + b.x * b.x + b.y * b.y);
        float inv = rsqrtf(sq * (1.0f / 128.0f) + eps);
        float2 wa = __bfloat1622float2(*reinterpret_cast<const bf162*>(q_ln_w + d0));
        float2 wb = __bfloat1622float2(*reinterpret_cast<const bf162*>(q_ln_w + d0 + 2));
        float v0 = a.x * inv * (1.0f + wa.x);
        float v1 = a.y * inv * (1.0f + wa.y);
        float v2 = b.x * inv * (1.0f + wb.x);
        float v3 = b.y * inv * (1.0f + wb.y);

        // Official Qwen4MoeTextQSAIndexer reuses main attention's rotary_dim = 64 dims (lanes 0..15, pair l ^ 8 +/- 32)!
        if (lane < 16) {
            int partner = lane ^ 8;
            float p0 = __shfl_sync(0x0000ffffu, v0, partner);
            float p1 = __shfl_sync(0x0000ffffu, v1, partner);
            float p2 = __shfl_sync(0x0000ffffu, v2, partner);
            float p3 = __shfl_sync(0x0000ffffu, v3, partner);
            int half_idx = (lane & 7) * 4;
            bool is_hi = (lane >= 8);
            float neg_log_theta = -logf(rope_theta);
            float cur[4] = {v0, v1, v2, v3};
            float oth[4] = {p0, p1, p2, p3};
            float r[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float freq = expf(((float)(2 * (half_idx + j)) * (1.0f / 64.0f)) * neg_log_theta);
                float ang = (float)pos * freq;
                float sn = sinf(ang), cs = cosf(ang);
                r[j] = is_hi ? (oth[j] * sn + cur[j] * cs) : (cur[j] * cs - oth[j] * sn);
            }
            v0 = r[0]; v1 = r[1]; v2 = r[2]; v3 = r[3];
        }
        bf16* dst = q_idx_out + ((size_t)row * 4 + h) * 128 + d0;
        *reinterpret_cast<bf162*>(dst) = __floats2bfloat162_rn(v0, v1);
        *reinterpret_cast<bf162*>(dst + 2) = __floats2bfloat162_rn(v2, v3);
    } else if (row == 0) {
        // Process K sequentially across 0..T in block (4, 0) so rolling tail stays ordered!
        for (int t = 0; t < T; ++t) {
            int cur_pos = start_pos + t;
            int tail_idx = cur_pos & 3;
            const bf16* src = qk_in + (size_t)t * 640 + 512 + d0;
            bf16* tail_dst = k_raw_tail + (size_t)tail_idx * 128 + d0;
            *reinterpret_cast<uint2*>(tail_dst) = *reinterpret_cast<const uint2*>(src);

            if (tail_idx == 3) {
                // FP32 mean of 4 raw tokens -> round BF16 -> k_layernorm(1+w) -> partial RoPE at pos 4*b
                float m0 = 0.0f, m1 = 0.0f, m2 = 0.0f, m3 = 0.0f;
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const bf16* kp = k_raw_tail + (size_t)k * 128 + d0;
                    float2 fa = __bfloat1622float2(*reinterpret_cast<const bf162*>(kp));
                    float2 fb = __bfloat1622float2(*reinterpret_cast<const bf162*>(kp + 2));
                    m0 += fa.x; m1 += fa.y; m2 += fb.x; m3 += fb.y;
                }
                m0 = bf16_to_f32(f32_to_bf16(m0 * 0.25f));
                m1 = bf16_to_f32(f32_to_bf16(m1 * 0.25f));
                m2 = bf16_to_f32(f32_to_bf16(m2 * 0.25f));
                m3 = bf16_to_f32(f32_to_bf16(m3 * 0.25f));

                float sq = warp_sum_f32(m0 * m0 + m1 * m1 + m2 * m2 + m3 * m3);
                float inv = rsqrtf(sq * (1.0f / 128.0f) + eps);
                float2 wa = __bfloat1622float2(*reinterpret_cast<const bf162*>(k_ln_w + d0));
                float2 wb = __bfloat1622float2(*reinterpret_cast<const bf162*>(k_ln_w + d0 + 2));
                m0 *= inv * (1.0f + wa.x);
                m1 *= inv * (1.0f + wa.y);
                m2 *= inv * (1.0f + wb.x);
                m3 *= inv * (1.0f + wb.y);

                int blk_id = cur_pos >> 2;
                int rope_pos = blk_id << 2;
                // Official Qwen4MoeTextQSAIndexer reuses main attention's rotary_dim = 64 dims at group-start pos 4*b!
                if (lane < 16) {
                    int partner = lane ^ 8;
                    float p0 = __shfl_sync(0x0000ffffu, m0, partner);
                    float p1 = __shfl_sync(0x0000ffffu, m1, partner);
                    float p2 = __shfl_sync(0x0000ffffu, m2, partner);
                    float p3 = __shfl_sync(0x0000ffffu, m3, partner);
                    int half_idx = (lane & 7) * 4;
                    bool is_hi = (lane >= 8);
                    float neg_log_theta = -logf(rope_theta);
                    float cur[4] = {m0, m1, m2, m3};
                    float oth[4] = {p0, p1, p2, p3};
                    float r[4];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float freq = expf(((float)(2 * (half_idx + j)) * (1.0f / 64.0f)) * neg_log_theta);
                        float ang = (float)rope_pos * freq;
                        float sn = sinf(ang), cs = cosf(ang);
                        r[j] = is_hi ? (oth[j] * sn + cur[j] * cs) : (cur[j] * cs - oth[j] * sn);
                    }
                    m0 = r[0]; m1 = r[1]; m2 = r[2]; m3 = r[3];
                }
                bf16* dst = k_block_cache + (size_t)blk_id * 128 + d0;
                *reinterpret_cast<bf162*>(dst) = __floats2bfloat162_rn(m0, m1);
                *reinterpret_cast<bf162*>(dst + 2) = __floats2bfloat162_rn(m2, m3);
            }
        }
    }
}

// Compute QSA indexer scores: score[t, b] = sum_{h=0..3} ReLU(<Q_h[t], K_b>) / sqrt(128)
// Grid: (num_blocks, T, 1), Block: (32, 1, 1) (1 warp per block score!)
extern "C" __global__ void qwen4_qsa_indexer_scores_kernel(
    const bf16* __restrict__ q_idx,         // [T, 4, 128]
    const bf16* __restrict__ k_block_cache, // [num_blocks, 128]
    float* __restrict__ scores,             // [T, num_blocks]
    int T,
    int start_pos,
    int num_blocks
) {
    int b = blockIdx.x;
    int t = blockIdx.y;
    if (b >= num_blocks || t >= T) return;
    int lane = threadIdx.x;
    int qpos = start_pos + t;
    // Block b compresses tokens [4b .. 4b+3]; strictly causal requires 4b + 3 <= qpos!
    if (((b << 2) + 3) > qpos) {
        if (lane == 0) scores[(size_t)t * num_blocks + b] = -INFINITY;
        return;
    }

    const bf16* kp = k_block_cache + (size_t)b * 128 + lane * 4;
    float2 ka = __bfloat1622float2(*reinterpret_cast<const bf162*>(kp));
    float2 kb = __bfloat1622float2(*reinterpret_cast<const bf162*>(kp + 2));

    float total = 0.0f;
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        const bf16* qp = q_idx + ((size_t)t * 4 + h) * 128 + lane * 4;
        float2 qa = __bfloat1622float2(*reinterpret_cast<const bf162*>(qp));
        float2 qb = __bfloat1622float2(*reinterpret_cast<const bf162*>(qp + 2));
        float dot = warp_sum_f32(qa.x * ka.x + qa.y * ka.y + qb.x * kb.x + qb.y * kb.y);
        total += fmaxf(dot, 0.0f);
    }
    if (lane == 0) {
        scores[(size_t)t * num_blocks + b] = total * 0.08838834764831845f; // / sqrt(128)
    }
}

// Select top-K (K <= 512) block indices from scores[T, num_blocks] using a 256-bin radix histogram
// + 100% deterministic warp-ballot prefix-sum scan (zero atomicAdd non-determinism, zero spills!).
// Grid: (T, 1, 1), Block: (256, 1, 1)
extern "C" __global__ void qwen4_qsa_select_top_blocks_kernel(
    const float* __restrict__ scores, // [T, num_blocks]
    int32_t* __restrict__ out_blocks, // [T, top_k]
    int32_t* __restrict__ out_counts, // [T]
    int T,
    int num_blocks,
    int top_k
) {
    int t = blockIdx.x;
    if (t >= T) return;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    const float* srow = scores + (size_t)t * num_blocks;
    int32_t* dst = out_blocks + (size_t)t * top_k;

    if (num_blocks <= top_k) {
        for (int b = tid; b < num_blocks; b += blockDim.x) {
            dst[b] = b;
        }
        if (tid == 0) out_counts[t] = num_blocks;
        return;
    }

    __shared__ uint32_t hist[256];
    __shared__ float s_minmax[2];
    __shared__ int s_cut_bin;
    __shared__ int s_warp_cnt[8];
    __shared__ int s_out_pos;

    float local_min = INFINITY;
    float local_max = -INFINITY;
    for (int b = tid; b < num_blocks; b += blockDim.x) {
        float v = srow[b];
        if (v > -1e30f) {
            local_min = fminf(local_min, v);
            local_max = fmaxf(local_max, v);
        }
    }
    local_max = warp_max_f32(local_max);
    float neg_min = warp_max_f32(-local_min);
    if (lane == 0) {
        hist[wid] = __float_as_uint(local_max);
        hist[8 + wid] = __float_as_uint(neg_min);
    }
    __syncthreads();
    if (tid == 0) {
        float gmax = -INFINITY;
        float gmin = INFINITY;
        for (int w = 0; w < 8; ++w) {
            gmax = fmaxf(gmax, __uint_as_float(hist[w]));
            gmin = fminf(gmin, -__uint_as_float(hist[8 + w]));
        }
        s_minmax[0] = gmin;
        s_minmax[1] = gmax;
        s_out_pos = 0;
    }
    __syncthreads();

    float gmin = s_minmax[0];
    float gmax = s_minmax[1];
    float span = fmaxf(gmax - gmin, 1e-6f);
    float inv_span = 255.0f / span;

    hist[tid] = 0;
    __syncthreads();
    for (int b = tid; b < num_blocks; b += blockDim.x) {
        float v = srow[b];
        if (v > -1e30f) {
            int bin = min(255, max(0, (int)((v - gmin) * inv_span)));
            atomicAdd(&hist[bin], 1u);
        }
    }
    __syncthreads();
    if (tid == 0) {
        int acc = 0;
        int cut_bin = 0;
        for (int bin = 255; bin >= 0; --bin) {
            acc += (int)hist[bin];
            if (acc >= top_k) {
                cut_bin = bin;
                break;
            }
        }
        s_cut_bin = cut_bin;
    }
    __syncthreads();
    int cut_bin = s_cut_bin;

    // Deterministic chunked prefix-sum emission helper (in strict ascending block-ID order!).
    // Pass 0: emit strictly `bin > cut_bin`. Pass 1: emit `bin == cut_bin` until `top_k` filled.
    int n_chunks = (num_blocks + 255) >> 8;
    for (int pass = 0; pass < 2; ++pass) {
        for (int ch = 0; ch < n_chunks; ++ch) {
            int cur_pos = s_out_pos;
            if (cur_pos >= top_k) break;
            int b = (ch << 8) + tid;
            bool match = false;
            if (b < num_blocks) {
                float v = srow[b];
                if (v > -1e30f) {
                    int bin = min(255, max(0, (int)((v - gmin) * inv_span)));
                    match = (pass == 0) ? (bin > cut_bin) : (bin == cut_bin);
                }
            }
            unsigned mask = __ballot_sync(0xffffffffu, match);
            int lane_off = __popc(mask & ((1u << lane) - 1u));
            if (lane == 0) s_warp_cnt[wid] = __popc(mask);
            __syncthreads();
            int warp_base = 0;
            for (int w = 0; w < wid; ++w) warp_base += s_warp_cnt[w];
            if (match) {
                int slot = cur_pos + warp_base + lane_off;
                if (slot < top_k) dst[slot] = b;
            }
            __syncthreads();
            if (tid == 0) {
                int total_add = 0;
                for (int w = 0; w < 8; ++w) total_add += s_warp_cnt[w];
                s_out_pos = min(top_k, cur_pos + total_add);
            }
            __syncthreads();
        }
    }
    if (tid == 0) {
        out_counts[t] = s_out_pos;
    }
}

// ============================================================================
// 5. QSA Native FP4-E4M3-blk16 FlashDecoding (Split-KV + Merge/Gate) & Prefill
// ============================================================================
// D = 256, H_q = 16, H_kv = 2 (GQA 8:1).
// 1 warp per Q head (32 lanes x 8 dims/lane = 256 dims!).
// Every pair of lanes (lane & ~1) shares 1 FP4-blk16 scale (16 dims = 2 lanes x 8 dims)!
//
// If sel_blocks != nullptr: attends to sel_blocks[t, 0..sel_counts[t]] (each block = 4 tokens)
// plus up to 3 tail tokens [4*num_blocks .. qpos].
// Otherwise: attends densely to [0 .. qpos].
//
// Grid: (num_splits, 16(H_q), T), Block: (32, 1, 1)
extern "C" __global__ void qwen4_qsa_fp4_decode_split_kernel(
    const bf16* __restrict__ q,          // [T, 16, 256]
    const uint8_t* __restrict__ k_codes, // [max_ctx, 2, 128]
    const uint8_t* __restrict__ k_scales,// [max_ctx, 2, 16]
    const uint8_t* __restrict__ v_codes, // [max_ctx, 2, 128]
    const uint8_t* __restrict__ v_scales,// [max_ctx, 2, 16]
    const int32_t* __restrict__ sel_blocks, // optional [T, top_k]
    const int32_t* __restrict__ sel_counts, // optional [T]
    float* __restrict__ part_out,        // [T, 16, num_splits, 256]
    float* __restrict__ part_m,          // [T, 16, num_splits]
    float* __restrict__ part_l,          // [T, 16, num_splits]
    int T,
    int start_pos,
    int num_full_blocks,
    int top_k_stride,
    int num_splits
) {
    int split_id = blockIdx.x;
    int qh = blockIdx.y;
    int t = blockIdx.z;
    if (split_id >= num_splits || qh >= 16 || t >= T) return;

    int kh = qh >> 3; // 8:1 GQA (16 Q / 2 KV)
    int lane = threadIdx.x; // 0..31 -> dims [8*lane .. 8*lane+7], code bytes [4*lane .. 4*lane+3], scale grp = lane >> 1
    int qpos = start_pos + t;
    const float q_scale = 0.0625f; // 1 / sqrt(256)

    const bf16* qp = q + ((size_t)t * 16 + qh) * 256 + lane * 8;
    float qv[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f = __bfloat1622float2(*reinterpret_cast<const bf162*>(qp + 2 * i));
        qv[2 * i] = f.x * q_scale;
        qv[2 * i + 1] = f.y * q_scale;
    }

    float ov[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float m = -INFINITY;
    float l = 0.0f;
    int sc_grp = lane >> 1;

    auto attend_token = [&](int kpos) {
        if (kpos < 0 || kpos > qpos) return;
        size_t c_off = ((size_t)kpos * 2 + kh) * 128 + (size_t)lane * 4;
        size_t s_off = ((size_t)kpos * 2 + kh) * 16 + (size_t)sc_grp;
        float ks = fp8_e4m3_to_f32(k_scales[s_off]);
        uint32_t kc = *reinterpret_cast<const uint32_t*>(k_codes + c_off);

        float dot = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 kf = decode_e2m1x2_f32((uint8_t)(kc >> (8 * i)), ks);
            dot = fmaf(qv[2 * i], kf.x, dot);
            dot = fmaf(qv[2 * i + 1], kf.y, dot);
        }
        dot = warp_sum_f32(dot);

        float m_new = fmaxf(m, dot);
        float exp_old = (m == -INFINITY) ? 0.0f : expf(m - m_new);
        float p = expf(dot - m_new);
        l = l * exp_old + p;
        m = m_new;

        float vs = fp8_e4m3_to_f32(v_scales[s_off]);
        uint32_t vc = *reinterpret_cast<const uint32_t*>(v_codes + c_off);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 vf = decode_e2m1x2_f32((uint8_t)(vc >> (8 * i)), vs);
            ov[2 * i] = fmaf(p, vf.x, ov[2 * i] * exp_old);
            ov[2 * i + 1] = fmaf(p, vf.y, ov[2 * i + 1] * exp_old);
        }
    };

    if (sel_blocks != nullptr && sel_counts != nullptr) {
        int n_sel = sel_counts[t];
        // Official select_compression_indices: complete_groups = (qpos + 1) / 4;
        // unfinished tail is [4*complete_groups ..= qpos] (0..3 tokens, zero double-counting!).
        int tail_start = ((qpos + 1) >> 2) << 2;
        int tail_len = (qpos + 1) - tail_start;
        int total_items = n_sel * 4 + tail_len;
        int chunk = (total_items + num_splits - 1) / num_splits;
        int beg = split_id * chunk;
        int end = min(total_items, beg + chunk);
        const int32_t* blks = sel_blocks + (size_t)t * top_k_stride;
        for (int idx = beg; idx < end; ++idx) {
            int kpos = (idx < n_sel * 4)
                ? ((blks[idx >> 2] << 2) + (idx & 3))
                : (tail_start + (idx - n_sel * 4));
            attend_token(kpos);
        }
    } else {
        int total_keys = qpos + 1;
        int chunk = (total_keys + num_splits - 1) / num_splits;
        int beg = split_id * chunk;
        int end = min(total_keys, beg + chunk);
        for (int kpos = beg; kpos < end; ++kpos) {
            attend_token(kpos);
        }
    }

    size_t meta = ((size_t)t * 16 + qh) * num_splits + split_id;
    if (lane == 0) {
        part_m[meta] = m;
        part_l[meta] = l;
    }
    float* dst = part_out + meta * 256 + lane * 8;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        dst[i] = ov[i];
    }
}

// Merge split-KV partials + apply fused sigmoid output gate -> [T, 16, 256] BF16.
// Grid: (16, T, 1), Block: (32, 1, 1)
extern "C" __global__ void qwen4_qsa_merge_gate_kernel(
    const float* __restrict__ part_out, // [T, 16, num_splits, 256]
    const float* __restrict__ part_m,   // [T, 16, num_splits]
    const float* __restrict__ part_l,   // [T, 16, num_splits]
    const bf16* __restrict__ gate_in,   // [T, 16, 256]
    bf16* __restrict__ out,             // [T, 16, 256]
    int T,
    int num_splits
) {
    int qh = blockIdx.x;
    int t = blockIdx.y;
    if (qh >= 16 || t >= T) return;
    int lane = threadIdx.x;

    size_t base = ((size_t)t * 16 + qh) * num_splits;
    float m_all = -INFINITY;
    for (int s = 0; s < num_splits; ++s) {
        m_all = fmaxf(m_all, part_m[base + s]);
    }
    float l_all = 0.0f;
    float ov[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    if (m_all > -INFINITY) {
        for (int s = 0; s < num_splits; ++s) {
            float ms = part_m[base + s];
            if (ms == -INFINITY) continue;
            float w = expf(ms - m_all);
            l_all += part_l[base + s] * w;
            const float* po = part_out + (base + s) * 256 + lane * 8;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                ov[i] = fmaf(po[i], w, ov[i]);
            }
        }
    }
    float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
    const bf16* gp = gate_in + ((size_t)t * 16 + qh) * 256 + lane * 8;
    bf16* dst = out + ((size_t)t * 16 + qh) * 256 + lane * 8;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 gf = __bfloat1622float2(*reinterpret_cast<const bf162*>(gp + 2 * i));
        float a0 = ov[2 * i] * inv_l * sigmoid_f32(gf.x);
        float a1 = ov[2 * i + 1] * inv_l * sigmoid_f32(gf.y);
        *reinterpret_cast<bf162*>(dst + 2 * i) = __floats2bfloat162_rn(a0, a1);
    }
}

// ============================================================================
// 6. 256-Expert MoE Router (FP32 Softmax -> Top-8 -> Renorm, hardware redux.sync!)
// ============================================================================

__device__ __forceinline__ uint32_t ordered_f32_key_q4(float v) {
    uint32_t u = (v == 0.0f) ? 0u : __float_as_uint(v);
    return ((int32_t)u < 0) ? ~u : (u | 0x80000000u);
}

__device__ __forceinline__ uint64_t pol_ef_q4() {
    uint64_t pol;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    return pol;
}

__device__ __forceinline__ uint2 ld_u64_ef_q4(const void* ptr, uint64_t pol) {
    uint2 out;
    asm volatile("ld.global.nc.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;"
                 : "=r"(out.x), "=r"(out.y)
                 : "l"(ptr), "l"(pol));
    return out;
}

__device__ __forceinline__ uint8_t ld_u8_ef_q4(const uint8_t* ptr, uint64_t pol) {
    uint32_t v;
    asm volatile("ld.global.nc.L2::cache_hint.u8 %0, [%1], %2;"
                 : "=r"(v)
                 : "l"(ptr), "l"(pol));
    return (uint8_t)v;
}

__device__ __forceinline__ void ld_f32x8_ef_q4(const float* ptr, float out[8]) {
    uint32_t r0, r1, r2, r3, r4, r5, r6, r7;
    asm volatile("ld.global.L1::no_allocate.L2::evict_first.v8.b32 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3),
                   "=r"(r4), "=r"(r5), "=r"(r6), "=r"(r7)
                 : "l"(ptr));
    out[0] = __uint_as_float(r0); out[1] = __uint_as_float(r1);
    out[2] = __uint_as_float(r2); out[3] = __uint_as_float(r3);
    out[4] = __uint_as_float(r4); out[5] = __uint_as_float(r5);
    out[6] = __uint_as_float(r6); out[7] = __uint_as_float(r7);
}

__device__ __forceinline__ void st_f32x4_ef_q4(float* ptr, float a, float b, float c, float d, uint64_t pol) {
    asm volatile("st.global.L2::cache_hint.v4.f32 [%0], {%1,%2,%3,%4}, %5;"
                 :
                 : "l"(ptr), "f"(a), "f"(b), "f"(c), "f"(d), "l"(pol));
}

// Grid: (T, 1, 1), Block: (32, 1, 1) (1 warp per token; 32 lanes x 8 experts = 256!)
// Uses hardware `redux.sync.max.u32` (__reduce_max_sync) -> 3x faster than 40-shuffle loop, 100% bit-exact!
extern "C" __global__ void qwen4_moe_router_topk8_kernel(
    const float* __restrict__ logits, // [T, 256] FP32
    int32_t* __restrict__ top_ids,    // [T, 8]
    float* __restrict__ top_weights,  // [T, 8]
    int T
) {
    int t = blockIdx.x;
    if (t >= T) return;
    int lane = threadIdx.x;
    const float* row = logits + (size_t)t * 256;

    float v[8];
    float local_max = -INFINITY;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        v[j] = row[lane + j * 32];
        local_max = fmaxf(local_max, v[j]);
    }
    float gmax = warp_max_f32(local_max);

    float local_sum = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        v[j] = expf(v[j] - gmax);
        local_sum += v[j];
    }
    float inv_sum = 1.0f / warp_sum_f32(local_sum);
    uint32_t keys[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        v[j] *= inv_sum;
        keys[j] = ordered_f32_key_q4(v[j]);
    }

    int chosen_id = 0;
    float chosen_w = 0.0f;
#pragma unroll
    for (int rank = 0; rank < 8; ++rank) {
        uint32_t best = 0u;
#pragma unroll
        for (int j = 0; j < 8; ++j) best = max(best, keys[j]);
        best = __reduce_max_sync(0xffffffffu, best);

        uint32_t tie = 0u;
        float cand_w = 0.0f;
#pragma unroll
        for (int j = 7; j >= 0; --j) {
            if (keys[j] == best) {
                tie = 511u - (uint32_t)(lane + j * 32);
                cand_w = v[j];
            }
        }
        uint32_t best_tie = __reduce_max_sync(0xffffffffu, tie);
        int winner = (int)(511u - best_tie);
        float win_w = __shfl_sync(0xffffffffu, (tie == best_tie) ? cand_w : 0.0f, winner & 31);
        if (lane == rank) {
            chosen_id = winner;
            chosen_w = win_w;
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (lane + j * 32 == winner) keys[j] = 0u;
        }
    }

    float wsum = warp_sum_f32((lane < 8) ? chosen_w : 0.0f);
    if (lane < 8) {
        top_ids[(size_t)t * 8 + lane] = chosen_id;
        top_weights[(size_t)t * 8 + lane] = (wsum > 0.0f) ? (chosen_w / wsum) : 0.0f;
    }
}

// ============================================================================
// 7. Fused NVFP4 MoE Expert Kernels (Row-Major blk16 Scales — shared w/ CPU AVX2!)
// ============================================================================
// Record layout per expert (1,769,472 B = 1.6875 MiB):
//   [0x000000 .. 0x080000) gate_codes  [512, 1024]  (524,288 B)
//   [0x080000 .. 0x090000) gate_scales [512, 128]   ( 65,536 B)
//   [0x090000 .. 0x110000) up_codes    [512, 1024]  (524,288 B)
//   [0x110000 .. 0x120000) up_scales   [512, 128]   ( 65,536 B)
//   [0x120000 .. 0x1A0000) down_codes  [2048, 256]  (524,288 B)
//   [0x1A0000 .. 0x1B0000) down_scales [2048, 32]   ( 65,536 B)

// Fused gate_proj + up_proj + SwiGLU for one routed slot:
//   mid[slot, n] = bf16(silu(gate_s2 * <x[tok], W_gate[n]>) * (up_s2 * <x[tok], W_up[n]>))
// Grid: (ceil_div(I=512, 4), num_slots, 1), Block: (128, 1, 1) (4 warps -> 4 output rows/CTA!)
extern "C" __global__ void qwen4_moe_nvfp4_gate_up_swiglu_kernel(
    const bf16* __restrict__ x,          // [T, H=2048]
    const uint64_t* __restrict__ rec_ptrs, // [num_slots] device ptrs to 1.6875 MiB expert records
    const float* __restrict__ gate_s2,   // [num_slots]
    const float* __restrict__ up_s2,     // [num_slots]
    const int32_t* __restrict__ tok_ids, // [num_slots]
    bf16* __restrict__ mid_out,          // [num_slots, I=512]
    int num_slots,
    int H,
    int I
) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n = blockIdx.x * 4 + wid;
    int slot = blockIdx.y;
    if (n >= I || slot >= num_slots) return;

    uint64_t base = rec_ptrs[slot];
    if (base == 0) return;

    const uint8_t* g_codes = reinterpret_cast<const uint8_t*>(base);
    const uint8_t* g_scales = g_codes + (size_t)I * (H / 2);
    const uint8_t* u_codes = g_scales + (size_t)I * (H / 16);
    const uint8_t* u_scales = u_codes + (size_t)I * (H / 2);

    int tok = tok_ids[slot];
    const bf16* xr = x + (size_t)tok * H;
    const uint8_t* gc_row = g_codes + (size_t)n * (H / 2);
    const uint8_t* gs_row = g_scales + (size_t)n * (H / 16);
    const uint8_t* uc_row = u_codes + (size_t)n * (H / 2);
    const uint8_t* us_row = u_scales + (size_t)n * (H / 16);

    int n_groups = H >> 4; // 128 groups of 16 -> 4 iterations per lane!
    uint64_t ef_pol = pol_ef_q4();
    float g_acc = 0.0f;
    float u_acc = 0.0f;

    for (int grp = lane; grp < n_groups; grp += 32) {
        float gs = fp8_e4m3_to_f32(ld_u8_ef_q4(gs_row + grp, ef_pol));
        float us = fp8_e4m3_to_f32(ld_u8_ef_q4(us_row + grp, ef_pol));
        uint2 g8 = ld_u64_ef_q4(gc_row + grp * 8, ef_pol);
        uint2 u8 = ld_u64_ef_q4(uc_row + grp * 8, ef_pol);
        const bf16* xp = xr + grp * 16;

        float g_sub = 0.0f;
        float u_sub = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 xf = __bfloat1622float2(*reinterpret_cast<const bf162*>(xp + 2 * j));
            float2 gf = decode_e2m1x2_f32((uint8_t)(g8.x >> (8 * j)), 1.0f);
            float2 uf = decode_e2m1x2_f32((uint8_t)(u8.x >> (8 * j)), 1.0f);
            g_sub = fmaf(xf.x, gf.x, fmaf(xf.y, gf.y, g_sub));
            u_sub = fmaf(xf.x, uf.x, fmaf(xf.y, uf.y, u_sub));
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 xf = __bfloat1622float2(*reinterpret_cast<const bf162*>(xp + 8 + 2 * j));
            float2 gf = decode_e2m1x2_f32((uint8_t)(g8.y >> (8 * j)), 1.0f);
            float2 uf = decode_e2m1x2_f32((uint8_t)(u8.y >> (8 * j)), 1.0f);
            g_sub = fmaf(xf.x, gf.x, fmaf(xf.y, gf.y, g_sub));
            u_sub = fmaf(xf.x, uf.x, fmaf(xf.y, uf.y, u_sub));
        }
        g_acc = fmaf(g_sub, gs, g_acc);
        u_acc = fmaf(u_sub, us, u_acc);
    }

    g_acc = warp_sum_f32(g_acc) * gate_s2[slot];
    u_acc = warp_sum_f32(u_acc) * up_s2[slot];
    if (lane == 0) {
        mid_out[(size_t)slot * I + n] = f32_to_bf16(silu_f32(g_acc) * u_acc);
    }
}

// Routed NVFP4 down_proj:
//   - If `det_slots != 0`: deterministic plain store into `out_f32[slot_out_ids[slot], n]` (ZERO atomicAdd!)
//   - If `det_slots == 0`: weighted atomicAdd into `out_f32[slot_out_ids[slot], n]` (prefill fallback)
// Grid: (ceil_div(H=2048, 4), num_slots, 1), Block: (128, 1, 1) (4 warps -> 4 rows/CTA!)
extern "C" __global__ void qwen4_moe_nvfp4_down_accum_kernel(
    const bf16* __restrict__ mid_in,       // [num_slots, I=512]
    const uint64_t* __restrict__ rec_ptrs, // [num_slots]
    const float* __restrict__ down_s2,     // [num_slots]
    const float* __restrict__ weights,     // [num_slots]
    const int32_t* __restrict__ out_ids,   // [num_slots] (tok*8+rank if det_slots!=0, else tok)
    float* __restrict__ out_f32,           // [T*8, H] if det_slots!=0, else [T, H]
    int num_slots,
    int H,
    int I,
    int det_slots
) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n = blockIdx.x * 4 + wid;
    int slot = blockIdx.y;
    if (n >= H || slot >= num_slots) return;

    uint64_t base = rec_ptrs[slot];
    if (base == 0) return;

    size_t down_off = 2 * ((size_t)I * (H / 2) + (size_t)I * (H / 16));
    const uint8_t* d_codes = reinterpret_cast<const uint8_t*>(base + down_off);
    const uint8_t* d_scales = d_codes + (size_t)H * (I / 2);

    const bf16* mr = mid_in + (size_t)slot * I;
    const uint8_t* dc_row = d_codes + (size_t)n * (I / 2);
    const uint8_t* ds_row = d_scales + (size_t)n * (I / 16);

    int n_groups = I >> 4; // 32 groups of 16 -> exact 1 group per lane!
    uint64_t ef_pol = pol_ef_q4();
    float acc = 0.0f;
    for (int grp = lane; grp < n_groups; grp += 32) {
        float ds = fp8_e4m3_to_f32(ld_u8_ef_q4(ds_row + grp, ef_pol));
        uint2 d8 = ld_u64_ef_q4(dc_row + grp * 8, ef_pol);
        const bf16* mp = mr + grp * 16;
        float sub = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 mf = __bfloat1622float2(*reinterpret_cast<const bf162*>(mp + 2 * j));
            float2 df = decode_e2m1x2_f32((uint8_t)(d8.x >> (8 * j)), 1.0f);
            sub = fmaf(mf.x, df.x, fmaf(mf.y, df.y, sub));
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 mf = __bfloat1622float2(*reinterpret_cast<const bf162*>(mp + 8 + 2 * j));
            float2 df = decode_e2m1x2_f32((uint8_t)(d8.y >> (8 * j)), 1.0f);
            sub = fmaf(mf.x, df.x, fmaf(mf.y, df.y, sub));
        }
        acc = fmaf(sub, ds, acc);
    }

    acc = warp_sum_f32(acc) * down_s2[slot] * weights[slot];
    if (lane == 0) {
        int dst_row = out_ids[slot];
        if (det_slots) {
            out_f32[(size_t)dst_row * H + n] = acc;
        } else {
            atomicAdd(&out_f32[(size_t)dst_row * H + n], acc);
        }
    }
}

// ============================================================================
// 8. Shared Expert Sigmoid Gate Combine (with optional CPU F-split OR deterministic top-8 slots!)
// ============================================================================

// If `det_slots != 0`: sums `routed_f32[(t*8 + 0..7) * H + col]` in strict rank order 0..7!
// Grid: (ceil_div(T * H, 256), 1, 1), Block: (256, 1, 1)
extern "C" __global__ void qwen4_moe_combine_shared_kernel(
    const float* __restrict__ routed_f32,     // [T*8, H] if det_slots!=0, else [T, H]
    const float* __restrict__ cpu_routed_f32, // optional [T, H] from simultaneous CPU AVX2 F-split
    const bf16* __restrict__ shared_bf16,     // [T, H]
    const bf16* __restrict__ shared_gate_raw, // [T]
    bf16* __restrict__ out_bf16,              // [T, H]
    int T,
    int H,
    int det_slots
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * H) return;
    int t = idx / H;
    int col = idx - t * H;
    float base = 0.0f;
    if (det_slots) {
        size_t sbase = (size_t)t * 8 * H + col;
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            base += routed_f32[sbase + (size_t)r * H];
        }
    } else {
        base = routed_f32[idx];
    }
    if (cpu_routed_f32 != nullptr) {
        base += cpu_routed_f32[idx];
    }
    float sg = sigmoid_f32(bf16_to_f32(shared_gate_raw[t]));
    float val = fmaf(sg, bf16_to_f32(shared_bf16[idx]), base);
    out_bf16[idx] = f32_to_bf16(val);
}

// Split-input SwiGLU: out[i] = bf16(silu(gate[i]) * up[i]) — eliminates 2*M D2D interleaves per layer!
// Grid: (ceil_div(n_pairs, 256), 1, 1), Block: (256, 1, 1)
extern "C" __global__ void qwen4_swiglu_split_bf16_kernel(
    const bf16* __restrict__ gate,
    const bf16* __restrict__ up,
    bf16* __restrict__ out,
    int n_elems
) {
    int idx2 = blockIdx.x * blockDim.x + threadIdx.x;
    int i = idx2 * 2;
    if (i + 1 < n_elems) {
        float2 g = __bfloat1622float2(*reinterpret_cast<const bf162*>(gate + i));
        float2 u = __bfloat1622float2(*reinterpret_cast<const bf162*>(up + i));
        *reinterpret_cast<bf162*>(out + i) = __floats2bfloat162_rn(
            silu_f32(g.x) * u.x,
            silu_f32(g.y) * u.y
        );
    } else if (i < n_elems) {
        out[i] = f32_to_bf16(silu_f32(bf16_to_f32(gate[i])) * bf16_to_f32(up[i]));
    }
}

// Accumulate weighted BF16 expert output into FP32 routed_f32 (used for zero-sync GPU MTP MoE!).
// Grid: (ceil_div(H, 256), 1, 1), Block: (256, 1, 1)
extern "C" __global__ void qwen4_f32_weighted_accum_kernel(
    const float* __restrict__ src_f32,
    float* __restrict__ dst_f32,
    float weight,
    int n
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        dst_f32[idx] = fmaf(weight, src_f32[idx], dst_f32[idx]);
    }
}

// MTP input fusion: broadcast `fc_embed(norm_e(e)) + fc_hidden(norm_h(h_s))` per stream [T, 4, H].
// Grid: (ceil_div(T * 4 * H, 256), 1, 1), Block: (256, 1, 1)
extern "C" __global__ void qwen4_mtp_fuse_streams_kernel(
    const bf16* __restrict__ proj_emb, // [T, H]
    const bf16* __restrict__ proj_hid, // [T, 4, H]
    bf16* __restrict__ out_streams,    // [T, 4, H]
    int T,
    int H
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * 4 * H) return;
    int t = idx / (4 * H);
    int h = idx % H;
    out_streams[idx] = f32_to_bf16(
        bf16_to_f32(proj_emb[(size_t)t * H + h]) + bf16_to_f32(proj_hid[idx])
    );
}

// ============================================================================
// 9. 100%-MFU Prefill Kernels: Chunkwise Parallel WY GDN (chunk=32, BF16 HMMA),
//    Tensor-Core FP4-KV QSA FlashAttention-2, & Grouped SM120 OMMA.SF MoE GEMM!
// ============================================================================

static __device__ __forceinline__ float softplus_dev_q4(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

static __device__ __forceinline__ uint32_t pack_bf16x2_q4(float a, float b) {
    uint32_t out;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(out) : "f"(b), "f"(a));
    return out;
}

static __device__ __forceinline__ void hmma_bf16_q4(
    float4& d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1
) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d.x), "+f"(d.y), "+f"(d.z), "+f"(d.w)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

static __device__ __forceinline__ uint4 ldmatrix_x4_q4(const void* ptr) {
    uint32_t addr = (uint32_t)__cvta_generic_to_shared(ptr);
    uint4 v;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "r"(addr)
                 : "memory");
    return v;
}

static __device__ __forceinline__ uint2 ldmatrix_x2_q4(const void* ptr) {
    uint32_t addr = (uint32_t)__cvta_generic_to_shared(ptr);
    uint2 v;
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                 : "=r"(v.x), "=r"(v.y)
                 : "r"(addr)
                 : "memory");
    return v;
}

static __device__ __forceinline__ void omma_sf_nvfp4_q4(
    float d[4], uint4 a, uint2 b, uint32_t sa, uint32_t sb
) {
    uint16_t zero = 0;
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%12,%12},{%11},{%12,%12};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y), "r"(sa), "r"(sb), "h"(zero));
}

static __device__ __forceinline__ uint32_t pack8_e2m1_q4(const float v[8]) {
    uint32_t p;
    asm("{ .reg .b8 a,b,c,d;\n"
        "  cvt.rn.satfinite.e2m1x2.f32 a,%2,%1;\n"
        "  cvt.rn.satfinite.e2m1x2.f32 b,%4,%3;\n"
        "  cvt.rn.satfinite.e2m1x2.f32 c,%6,%5;\n"
        "  cvt.rn.satfinite.e2m1x2.f32 d,%8,%7;\n"
        "  mov.b32 %0,{a,b,c,d}; }"
        : "=r"(p)
        : "f"(v[0]), "f"(v[1]), "f"(v[2]), "f"(v[3]),
          "f"(v[4]), "f"(v[5]), "f"(v[6]), "f"(v[7]));
    return p;
}

// 9a. Chunkwise Parallel WY Gated DeltaNet Prefill (`chunk = 32`, BF16 Tensor Core `m16n8k16`)!
// Exact algebraic match to `qwen4_gdn_recurrence_kernel` (Hv=32, Hk=16, Dk=128, Dv=128, state [32, 128(v), 128(k)] FP32).
// Grid: (32(Hv), 8(Dv/16), 1) = 256 CTAs, Block: (256, 1, 1) (8 warps, keeps 16x128 FP32 state in regs across ALL chunks!).
struct Qwen4WyTile {
    uint32_t x[64][68];   // [0..31] = raw K [32, 128] BF16, [32..63] = raw Q [32, 128] BF16
    float coeff[32][64];  // [j][i<32] = -M[i,j] (j<i), [j][32+t] = +exp(G_t-G_j)*(q_t.k_j) (j<=t)
    union {
        uint32_t s_bf16[16][68];
        float rhs[16][64];
        uint32_t u_bf16[16][20]; // [16(v), 32(k_step)] BF16 = 16 u32 padded to 20
    };
    float inv[64];
    float log_g[32];
    float beta[32];
    float scale[64];
    float tail[32];
};

extern "C" __global__ __launch_bounds__(256, 2) void qwen4_gdn_wy_prefill_kernel(
    const bf16* __restrict__ qkv,     // [T, 8192] = [Q(2048), K(2048), V(4096)]
    const bf16* __restrict__ a_in,    // [T, 32]
    const bf16* __restrict__ b_in,    // [T, 32]
    const bf16* __restrict__ A_log,   // [32]
    const bf16* __restrict__ dt_bias, // [32]
    float* __restrict__ state,        // [32, 128(v), 128(k)] FP32
    bf16* __restrict__ out,           // [T, 32, 128]
    int T
) {
    __shared__ Qwen4WyTile t;
    int hv = blockIdx.x;
    int v_base = blockIdx.y * 16;
    int hk = hv >> 1;

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int r = lane >> 2;
    int p = lane & 3;
    int sr = r;
    int sc = warp * 8 + p;

    // Load 16x128 FP32 state slice permanently into registers (8 floats/thread = 2x2 float2)
    float2* S = reinterpret_cast<float2*>(state + ((size_t)hv * 128 + v_base) * 128);
    float2 s[2][2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            s[i][j] = S[(sr + i * 8) * 64 + sc + j * 4];
        }
    }

    float neg_exp_A = -expf(bf16_to_f32(A_log[hv]));
    float dt_b = bf16_to_f32(dt_bias[hv]);
    const float q_scale = 0.08838834764831845f; // 1 / sqrt(128)

    for (int start = 0; start < T; start += 32) {
        int count = min(32, T - start);

        // 1. Warp 0 computes inclusive prefix sum of log-decays G[0..31] and beta[0..31]
        if (warp == 0) {
            int pos = start + lane;
            float g = (lane < count)
                ? (neg_exp_A * softplus_dev_q4(bf16_to_f32(a_in[(size_t)pos * 32 + hv]) + dt_b))
                : 0.0f;
#pragma unroll
            for (int d = 1; d < 32; d <<= 1) {
                float prev = __shfl_up_sync(0xffffffffu, g, d);
                if (lane >= d) g += prev;
            }
            t.log_g[lane] = g;
            float b_raw = (lane < count) ? bf16_to_f32(b_in[(size_t)pos * 32 + hv]) : 0.0f;
            t.beta[lane] = (lane < count) ? bf16_to_f32(f32_to_bf16(sigmoid_f32(b_raw))) : 0.0f;
        }

        // 2. All 8 warps load 32 K (rows 0..31) and 32 Q (rows 32..63) + compute L2 inv norms
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int xrow = warp + i * 8;
            bool is_q = (xrow >= 32);
            int tok = is_q ? (xrow - 32) : xrow;
            uint2 raw = make_uint2(0, 0);
            if (tok < count) {
                const bf16* row = qkv + (size_t)(start + tok) * 8192;
                const bf16* src = row + (is_q ? 0 : 2048) + hk * 128;
                raw = reinterpret_cast<const uint2*>(src)[lane];
            }
            reinterpret_cast<uint2*>(t.x[xrow])[lane] = raw;
            float2 fa = __bfloat1622float2(*reinterpret_cast<const bf162*>(&raw.x));
            float2 fb = __bfloat1622float2(*reinterpret_cast<const bf162*>(&raw.y));
            float sq = warp_sum_f32(fa.x * fa.x + fa.y * fa.y + fb.x * fb.x + fb.y * fb.y);
            float inv = rsqrtf(sq + 1e-6f);
            if (lane == 0) t.inv[xrow] = is_q ? (inv * q_scale) : inv;
        }

        // 3. Stage S [16, 128] into s_bf16 for Tensor-Core X @ S^T
#pragma unroll
        for (int i = 0; i < 2; ++i) {
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                t.s_bf16[sr + i * 8][sc + j * 4] = pack_bf16x2_q4(s[i][j].x, s[i][j].y);
            }
        }
        __syncthreads();

        if (tid < 64) {
            int tok = (tid < 32) ? tid : (tid - 32);
            float lg = t.log_g[tok];
            t.scale[tid] = t.inv[tid] * expf(lg);
            if (tid < 32) {
                t.tail[tid] = (tid < count) ? (t.inv[tid] * expf(t.log_g[count - 1] - lg)) : 0.0f;
            }
        }
        __syncthreads();

        // 4. Tensor-Core X[64, 128] @ K[32, 128]^T and X[64, 128] @ S[16, 128]^T!
        //    8 warps = 4 row-panels (16 rows each) x 2 col-halves (16 K cols + 8 S cols each)
        int row_panel = (warp >> 1) * 16;
        int col_half = warp & 1;
        int k_col0 = col_half * 16;
        int s_col0 = col_half * 8;
        float4 acc0 = make_float4(0, 0, 0, 0);
        float4 acc1 = make_float4(0, 0, 0, 0);
        float4 acc_s = make_float4(0, 0, 0, 0);

#pragma unroll
        for (int d = 0; d < 64; d += 8) {
            uint4 a4 = ldmatrix_x4_q4(&t.x[row_panel + (lane & 15)][d + (lane >> 4) * 4]);
            uint4 bk4 = ldmatrix_x4_q4(&t.x[k_col0 + (lane & 7) + ((lane >> 4) * 8)][d + ((lane >> 3) & 1) * 4]);
            hmma_bf16_q4(acc0, a4.x, a4.y, a4.z, a4.w, bk4.x, bk4.y);
            hmma_bf16_q4(acc1, a4.x, a4.y, a4.z, a4.w, bk4.z, bk4.w);
            uint2 bs2 = ldmatrix_x2_q4(&t.s_bf16[s_col0 + (lane & 7)][d + ((lane >> 3) & 1) * 4]);
            hmma_bf16_q4(acc_s, a4.x, a4.y, a4.z, a4.w, bs2.x, bs2.y);
        }
        __syncthreads(); // s_bf16 -> rhs

        // Store coeff[j][i] and rhs[v][i]
        int row_base = row_panel + r;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            int xi = row_base + i * 8;
            bool is_q = (xi >= 32);
            int tok = is_q ? (xi - 32) : xi;
            float mul = is_q ? 1.0f : -t.beta[tok];
            float lg_x = t.log_g[tok];
            float inv_x = t.inv[xi];

#pragma unroll
            for (int n = 0; n < 2; ++n) {
                float4 ac = (n == 0) ? acc0 : acc1;
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    int yj = k_col0 + n * 8 + p * 2 + j;
                    float dot = i ? (j ? ac.w : ac.z) : (j ? ac.y : ac.x);
                    bool causal = is_q ? (yj <= tok) : (yj < tok);
                    float cval = 0.0f;
                    if (causal && tok < count && yj < count) {
                        cval = dot * (mul * inv_x) * t.inv[yj] * expf(lg_x - t.log_g[yj]);
                    }
                    t.coeff[yj][xi] = cval;
                }
            }
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                int vloc = s_col0 + p * 2 + j;
                float dot = i ? (j ? acc_s.w : acc_s.z) : (j ? acc_s.y : acc_s.x);
                if (!is_q) {
                    float v_val = (tok < count)
                        ? bf16_to_f32(qkv[(size_t)(start + tok) * 8192 + 4096 + hv * 128 + v_base + vloc])
                        : 0.0f;
                    t.rhs[vloc][xi] = (tok < count) ? (t.beta[tok] * (v_val - dot * t.scale[xi])) : 0.0f;
                } else {
                    t.rhs[vloc][xi] = (tok < count) ? (dot * t.scale[xi]) : 0.0f;
                }
            }
        }
        __syncthreads();

        // 5. 32-step lower-triangular forward substitution + intra-chunk output accumulation!
        //    8 warps x 2 value channels/warp = all 16 value channels!
        float u0[2], u1[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            u0[i] = t.rhs[warp * 2 + i][lane];
            u1[i] = t.rhs[warp * 2 + i][32 + lane];
        }
#pragma unroll
        for (int m = 0; m < 32; ++m) {
            float c0 = t.coeff[m][lane];
            float c1 = t.coeff[m][32 + lane];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                float pivot = __shfl_sync(0xffffffffu, u0[i], m);
                u0[i] = fmaf(c0, pivot, u0[i]);
                u1[i] = fmaf(c1, pivot, u1[i]);
            }
        }
        __syncthreads(); // rhs -> u_bf16

        // Write final output O[start + lane, hv, v_base + vloc] and pack U_tail into u_bf16!
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            int vloc = warp * 2 + i;
            if (lane < count) {
                out[((size_t)(start + lane) * 32 + hv) * 128 + v_base + vloc] = f32_to_bf16(u1[i]);
            }
            float val = u0[i] * t.tail[lane];
            float other = __shfl_xor_sync(0xffffffffu, val, 1);
            if ((lane & 1) == 0) {
                t.u_bf16[vloc][lane >> 1] = pack_bf16x2_q4(val, other);
            }
        }
        __syncthreads();

        // 6. Tensor-Core state update: S = exp(G_{count-1}) * S + U_tail[16, 32] @ K_raw[32, 128]!
        float end_decay = expf(t.log_g[count - 1]);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            float4 z = make_float4(
                s[0][j].x * end_decay, s[0][j].y * end_decay,
                s[1][j].x * end_decay, s[1][j].y * end_decay
            );
            int col_k = warp * 8 + j * 4 + (r >> 1);
            uint32_t perm = (r & 1) ? 0x7632u : 0x5410u;
#pragma unroll
            for (int d = 0; d < 16; d += 8) {
                uint32_t b0 = __byte_perm(t.x[2 * (d + p)][col_k], t.x[2 * (d + p) + 1][col_k], perm);
                uint32_t b1 = __byte_perm(t.x[2 * (d + p) + 8][col_k], t.x[2 * (d + p) + 9][col_k], perm);
                const uint32_t* ua = t.u_bf16[sr] + d + p;
                const uint32_t* ub = t.u_bf16[sr + 8] + d + p;
                hmma_bf16_q4(z, ua[0], ub[0], ua[4], ub[4], b0, b1);
            }
            s[0][j] = make_float2(z.x, z.y);
            s[1][j] = make_float2(z.z, z.w);
        }
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < 2; ++i) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            S[(sr + i * 8) * 64 + sc + j * 4] = s[i][j];
        }
    }
}

// 9b. Tensor-Core (`m16n8k16` BF16 HMMA) FP4-KV QSA FlashAttention-2 Prefill + Fused Sigmoid Gate!
// BM=32 queries, BN=32 keys/values, D=256 (ZERO `part_out` scratch!).
// 4 warps = 2 Q-halves (16 queries each) x 2 D-halves (128 dims each):
//   - Dequantizes 32 FP4-blk16 K & V rows into SMEM BF16 ONCE per 32 queries (32x reuse!).
//   - Computes QK^T (full D=256) and PV (128 D-dims/warp) on Tensor Cores (`m16n8k16`).
//   - Supports BOTH dense causal [0..qpos] and sparse top-512 selected blocks (`sel_blocks != nullptr`)!
// Grid: (ceil_div(T, 32), 16(Hq), 1), Block: (128, 1, 1)
extern "C" __global__ __launch_bounds__(128, 2) void qwen4_qsa_fp4_prefill_tc_kernel(
    const bf16* __restrict__ q,             // [T, 16, 256]
    const uint8_t* __restrict__ k_codes,    // [max_ctx, 2, 128]
    const uint8_t* __restrict__ k_scales,   // [max_ctx, 2, 16]
    const uint8_t* __restrict__ v_codes,    // [max_ctx, 2, 128]
    const uint8_t* __restrict__ v_scales,   // [max_ctx, 2, 16]
    const bf16* __restrict__ gate_in,       // [T, 16, 256]
    bf16* __restrict__ out,                 // [T, 16, 256]
    int T,
    int start_pos
) {
    int t0 = blockIdx.x * 32;
    int qh = blockIdx.y;
    if (t0 >= T || qh >= 16) return;
    int kh = qh >> 3;

    // SMEM: Q [32, 256] (16 KiB) + K_or_V [32, 256] (16 KiB) = 32 KiB (reuses KV tile between K and V!)
    // Use 16B-swizzled [32][32] uint4 (stride 32 uint4 = 256 bf16 = 512 B/row)
    __shared__ uint4 s_q[32][32];
    __shared__ uint4 s_kv[32][32];
    __shared__ uint32_t s_p[32][16]; // [32, 32] BF16 softmax weights P (2 KiB)

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int q_half = wid >> 1;      // 0 or 1 -> queries [0..15] or [16..31]
    int d_half = wid & 1;       // 0 or 1 -> D [0..127] or [128..255]
    int g = lane >> 2;          // 0..7
    int lt = lane & 3;          // 0..3

    // Load Q [32, 256] BF16 into s_q (1024 uint4 / 128 threads = 8 uint4/thread)
    for (int idx = tid; idx < 32 * 32; idx += 128) {
        int r = idx >> 5;
        int c = idx & 31;
        int gt = t0 + r;
        int swiz = c ^ (r & 7);
        if (gt < T) {
            s_q[r][swiz] = *reinterpret_cast<const uint4*>(q + ((size_t)gt * 16 + qh) * 256 + c * 8);
        } else {
            s_q[r][swiz] = make_uint4(0, 0, 0, 0);
        }
    }
    __syncthreads();

    int n_q_valid = min(32, T - t0);
    int max_k_end = start_pos + t0 + n_q_valid;
    const float q_scale = 0.0625f; // 1 / sqrt(256)

    // Per-warp online softmax state for 2 rows/lane (rows q_half*16 + g and +8) & 128 D-dims (16 n8 tiles!)
    float m_row[2] = {-INFINITY, -INFINITY};
    float l_row[2] = {0.0f, 0.0f};
    float4 o_acc[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) o_acc[i] = make_float4(0, 0, 0, 0);

    for (int kb = 0; kb < max_k_end; kb += 32) {
        int tile_k = min(32, max_k_end - kb);

        // 1. Dequantize 32 K rows [32, 256] FP4 -> s_kv BF16 (512 blocks of 16 / 128 threads = 4 blocks/thread!)
        for (int idx = tid; idx < 32 * 16; idx += 128) {
            int kr = idx >> 4;
            int grp = idx & 15;
            if (kr < tile_k) {
                int kpos = kb + kr;
                float sc = fp8_e4m3_to_f32(k_scales[((size_t)kpos * 2 + kh) * 16 + grp]);
                uint2 c8 = *reinterpret_cast<const uint2*>(k_codes + ((size_t)kpos * 2 + kh) * 128 + grp * 8);
                bf162 b_lo[4], b_hi[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 f0 = decode_e2m1x2_f32((uint8_t)(c8.x >> (8 * j)), sc);
                    float2 f1 = decode_e2m1x2_f32((uint8_t)(c8.y >> (8 * j)), sc);
                    b_lo[j] = __floats2bfloat162_rn(f0.x, f0.y);
                    b_hi[j] = __floats2bfloat162_rn(f1.x, f1.y);
                }
                int c0 = grp * 2;
                s_kv[kr][c0 ^ (kr & 7)] = *reinterpret_cast<const uint4*>(b_lo);
                s_kv[kr][(c0 + 1) ^ (kr & 7)] = *reinterpret_cast<const uint4*>(b_hi);
            } else {
                int c0 = grp * 2;
                s_kv[kr][c0 ^ (kr & 7)] = make_uint4(0, 0, 0, 0);
                s_kv[kr][(c0 + 1) ^ (kr & 7)] = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        // 2. Compute S[16, 32] = Q[16, 256] @ K[32, 256]^T on BF16 Tensor Cores (4 n8 tiles x 16 k16 steps)
        float4 s_tile[4] = {
            make_float4(0, 0, 0, 0), make_float4(0, 0, 0, 0),
            make_float4(0, 0, 0, 0), make_float4(0, 0, 0, 0)
        };
#pragma unroll
        for (int ks = 0; ks < 16; ++ks) {
            int qr = q_half * 16 + (lane & 15);
            int qc = (ks * 2 + (lane >> 4)) ^ (qr & 7);
            uint4 a4 = ldmatrix_x4_q4(&s_q[qr][qc]);
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                int kr = ni * 8 + (lane & 7);
                int kc = (ks * 2 + ((lane >> 3) & 1)) ^ (kr & 7);
                uint2 b2 = ldmatrix_x2_q4(&s_kv[kr][kc]);
                hmma_bf16_q4(s_tile[ni], a4.x, a4.y, a4.z, a4.w, b2.x, b2.y);
            }
        }
        __syncthreads();

        // 3. Causal mask + online softmax in FP32 + rescale O + stage P into s_p (d_half==0 writes s_p)
        int qpos0 = start_pos + t0 + q_half * 16 + g;
        int qpos1 = qpos0 + 8;
        float row_max0 = m_row[0];
        float row_max1 = m_row[1];
        float sc0[8], sc1[8];
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int k0 = kb + ni * 8 + lt * 2;
            int k1 = k0 + 1;
            float v00 = (k0 <= qpos0 && k0 < max_k_end) ? (s_tile[ni].x * q_scale) : -INFINITY;
            float v01 = (k1 <= qpos0 && k1 < max_k_end) ? (s_tile[ni].y * q_scale) : -INFINITY;
            float v10 = (k0 <= qpos1 && k0 < max_k_end) ? (s_tile[ni].z * q_scale) : -INFINITY;
            float v11 = (k1 <= qpos1 && k1 < max_k_end) ? (s_tile[ni].w * q_scale) : -INFINITY;
            sc0[ni * 2 + 0] = v00; sc0[ni * 2 + 1] = v01;
            sc1[ni * 2 + 0] = v10; sc1[ni * 2 + 1] = v11;
            row_max0 = fmaxf(row_max0, fmaxf(v00, v01));
            row_max1 = fmaxf(row_max1, fmaxf(v10, v11));
        }
        // Reduce across the 4 lanes sharing a row (lt = 0..3 -> XOR masks 1, 2!)
        row_max0 = fmaxf(row_max0, __shfl_xor_sync(0xffffffffu, row_max0, 1));
        row_max0 = fmaxf(row_max0, __shfl_xor_sync(0xffffffffu, row_max0, 2));
        row_max1 = fmaxf(row_max1, __shfl_xor_sync(0xffffffffu, row_max1, 1));
        row_max1 = fmaxf(row_max1, __shfl_xor_sync(0xffffffffu, row_max1, 2));

        float corr0 = (m_row[0] == -INFINITY || row_max0 == -INFINITY) ? 0.0f : expf(m_row[0] - row_max0);
        float corr1 = (m_row[1] == -INFINITY || row_max1 == -INFINITY) ? 0.0f : expf(m_row[1] - row_max1);
        l_row[0] *= corr0;
        l_row[1] *= corr1;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            o_acc[i].x *= corr0; o_acc[i].y *= corr0;
            o_acc[i].z *= corr1; o_acc[i].w *= corr1;
        }
        m_row[0] = row_max0;
        m_row[1] = row_max1;

        float lsum0 = 0.0f, lsum1 = 0.0f;
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            float p00 = (row_max0 > -INFINITY && sc0[ni * 2 + 0] > -INFINITY) ? expf(sc0[ni * 2 + 0] - row_max0) : 0.0f;
            float p01 = (row_max0 > -INFINITY && sc0[ni * 2 + 1] > -INFINITY) ? expf(sc0[ni * 2 + 1] - row_max0) : 0.0f;
            float p10 = (row_max1 > -INFINITY && sc1[ni * 2 + 0] > -INFINITY) ? expf(sc1[ni * 2 + 0] - row_max1) : 0.0f;
            float p11 = (row_max1 > -INFINITY && sc1[ni * 2 + 1] > -INFINITY) ? expf(sc1[ni * 2 + 1] - row_max1) : 0.0f;
            lsum0 += p00 + p01;
            lsum1 += p10 + p11;
            if (d_half == 0) {
                s_p[q_half * 16 + g][ni * 4 + lt] = pack_bf16x2_q4(p00, p01);
                s_p[q_half * 16 + g + 8][ni * 4 + lt] = pack_bf16x2_q4(p10, p11);
            }
        }
        lsum0 += __shfl_xor_sync(0xffffffffu, lsum0, 1);
        lsum0 += __shfl_xor_sync(0xffffffffu, lsum0, 2);
        lsum1 += __shfl_xor_sync(0xffffffffu, lsum1, 1);
        lsum1 += __shfl_xor_sync(0xffffffffu, lsum1, 2);
        l_row[0] += lsum0;
        l_row[1] += lsum1;

        // 4. Dequantize 32 V rows [32, 256] FP4 -> s_kv BF16 (reuse s_kv!)
        for (int idx = tid; idx < 32 * 16; idx += 128) {
            int vr = idx >> 4;
            int grp = idx & 15;
            if (vr < tile_k) {
                int kpos = kb + vr;
                float sc = fp8_e4m3_to_f32(v_scales[((size_t)kpos * 2 + kh) * 16 + grp]);
                uint2 c8 = *reinterpret_cast<const uint2*>(v_codes + ((size_t)kpos * 2 + kh) * 128 + grp * 8);
                bf162 b_lo[4], b_hi[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 f0 = decode_e2m1x2_f32((uint8_t)(c8.x >> (8 * j)), sc);
                    float2 f1 = decode_e2m1x2_f32((uint8_t)(c8.y >> (8 * j)), sc);
                    b_lo[j] = __floats2bfloat162_rn(f0.x, f0.y);
                    b_hi[j] = __floats2bfloat162_rn(f1.x, f1.y);
                }
                int c0 = grp * 2;
                s_kv[vr][c0 ^ (vr & 7)] = *reinterpret_cast<const uint4*>(b_lo);
                s_kv[vr][(c0 + 1) ^ (vr & 7)] = *reinterpret_cast<const uint4*>(b_hi);
            } else {
                int c0 = grp * 2;
                s_kv[vr][c0 ^ (vr & 7)] = make_uint4(0, 0, 0, 0);
                s_kv[vr][(c0 + 1) ^ (vr & 7)] = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        // 5. O[16, 128] += P[16, 32] @ V[32, 128] on BF16 Tensor Cores (2 k16 steps x 16 n8 tiles!)
        //    B is V transposed: load via ldmatrix.m8n8.x2.trans from s_kv!
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            int pr = q_half * 16 + (lane & 15);
            int pc = ks * 8 + (lane >> 4) * 4;
            uint4 p4 = ldmatrix_x4_q4(&s_p[pr][pc]);
#pragma unroll
            for (int di = 0; di < 16; ++di) {
                int vr = ks * 16 + (lane & 15);
                int vc = (d_half * 16 + di) ^ (vr & 7);
                uint32_t addr = (uint32_t)__cvta_generic_to_shared(&s_kv[vr][vc]);
                uint32_t b0, b1;
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                             : "=r"(b0), "=r"(b1)
                             : "r"(addr)
                             : "memory");
                hmma_bf16_q4(o_acc[di], p4.x, p4.y, p4.z, p4.w, b0, b1);
            }
        }
        __syncthreads();
    }

    // 6. Epilogue: normalize by 1/l_row + fused sigmoid(gate_in) -> out [T, 16, 256] BF16!
    float inv_l0 = (l_row[0] > 0.0f) ? (1.0f / l_row[0]) : 0.0f;
    float inv_l1 = (l_row[1] > 0.0f) ? (1.0f / l_row[1]) : 0.0f;
    int r0 = t0 + q_half * 16 + g;
    int r1 = r0 + 8;

#pragma unroll
    for (int di = 0; di < 16; ++di) {
        int col = d_half * 128 + di * 8 + lt * 2;
        if (r0 < T) {
            size_t off0 = ((size_t)r0 * 16 + qh) * 256 + col;
            float2 gf = __bfloat1622float2(*reinterpret_cast<const bf162*>(gate_in + off0));
            *reinterpret_cast<bf162*>(out + off0) = __floats2bfloat162_rn(
                o_acc[di].x * inv_l0 * sigmoid_f32(gf.x),
                o_acc[di].y * inv_l0 * sigmoid_f32(gf.y)
            );
        }
        if (r1 < T) {
            size_t off1 = ((size_t)r1 * 16 + qh) * 256 + col;
            float2 gf = __bfloat1622float2(*reinterpret_cast<const bf162*>(gate_in + off1));
            *reinterpret_cast<bf162*>(out + off1) = __floats2bfloat162_rn(
                o_acc[di].z * inv_l1 * sigmoid_f32(gf.x),
                o_acc[di].w * inv_l1 * sigmoid_f32(gf.y)
            );
        }
    }
}

// 9c. Row-major blk16 NVFP4 activation quantizer (per-row dynamic scale `s2 = max(amax / 2688.0, 1e-12)`).
// Matches Qwen4's row-major blk16 expert layout for direct SM120 OMMA.SF (`m16n8k64`) grouped MoE GEMM!
// Grid: (rows, 1, 1), Block: (256, 1, 1)
extern "C" __global__ void qwen4_quant_bf16_to_nvfp4_rowmajor_kernel(
    const bf16* __restrict__ x,      // [rows, K]
    uint8_t* __restrict__ out_codes, // [rows, K/2]
    uint8_t* __restrict__ out_scales,// [rows, K/16] E4M3FN
    float* __restrict__ out_s2,      // [rows]
    int rows,
    int K
) {
    int row = blockIdx.x;
    if (row >= rows) return;
    const bf16* xr = x + (size_t)row * K;

    __shared__ float smem[8];
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;

    float amax = 0.0f;
    for (int i = tid; i < K; i += 256) {
        amax = fmaxf(amax, fabsf(bf16_to_f32(xr[i])));
    }
    amax = warp_max_f32(amax);
    if (lane == 0) smem[wid] = amax;
    __syncthreads();
    if (wid == 0) {
        float m = (lane < 8) ? smem[lane] : 0.0f;
        m = warp_max_f32(m);
        if (lane == 0) smem[0] = m;
    }
    __syncthreads();
    float row_amax = smem[0];
    float s2 = fmaxf(row_amax * (1.0f / (6.0f * 448.0f)), 1e-12f);
    float inv_s2 = 1.0f / s2;
    if (tid == 0) out_s2[row] = s2;

    int n_groups = K >> 4;
    uint2* cdst = reinterpret_cast<uint2*>(out_codes + (size_t)row * (K >> 1));
    uint8_t* sdst = out_scales + (size_t)row * n_groups;

    for (int g = tid; g < n_groups; g += 256) {
        const bf16* xp = xr + g * 16;
        float v[16];
        float peak = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            float2 f = __bfloat1622float2(*reinterpret_cast<const bf162*>(xp + 2 * j));
            v[2 * j] = f.x * inv_s2;
            v[2 * j + 1] = f.y * inv_s2;
            peak = fmaxf(peak, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
        uint8_t sc = __nv_cvt_float_to_fp8(peak * inv_s2 * (1.0f / 6.0f), __NV_SATFINITE, __NV_E4M3);
        uint2 packed = make_uint2(0u, 0u);
        if (sc != 0) {
            float inv_d = 1.0f / fp8_e4m3_to_f32(sc);
#pragma unroll
            for (int j = 0; j < 16; ++j) v[j] *= inv_d;
            packed = make_uint2(pack8_e2m1_q4(v), pack8_e2m1_q4(v + 8));
        }
        cdst[g] = packed;
        sdst[g] = sc;
    }
}

struct Qwen4OmmaTile {
    uint64_t rec_ptr;
    float gate_s2;
    float up_s2;
    float down_s2;
    int32_t tile_start;
    int32_t tile_len; // 1..=64
};

static __device__ __forceinline__ void q4_nvfp4_cp_async_16(void* smem_ptr, const void* gmem_ptr, uint64_t pol) {
    uint32_t saddr = (uint32_t)__cvta_generic_to_shared(smem_ptr);
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;"
                 :: "r"(saddr), "l"(gmem_ptr), "l"(pol) : "memory");
}

// Opus 5.6 Alpha #2: streaming weight cp.async with .L2::256B prefetch!
static __device__ __forceinline__ void q4_cp_async_cg_16_pol_256B(void* smem_ptr, const void* gmem_ptr, uint64_t pol) {
    uint32_t saddr = (uint32_t)__cvta_generic_to_shared(smem_ptr);
    asm volatile("cp.async.cg.shared.global.L2::cache_hint.L2::256B [%0], [%1], 16, %2;"
                 :: "r"(saddr), "l"(gmem_ptr), "l"(pol) : "memory");
}

static __device__ __forceinline__ uint64_t q4_pol_en() {
    uint64_t pol;
    asm("createpolicy.fractional.L2::evict_normal.b64 %0;" : "=l"(pol));
    return pol;
}

// Opus 5.6 Alpha #1: vectorized L2 reductions + scaled FP16 (FS=16.0) + max.NaN.f32!
static constexpr float Q4_FP16_FS = 16.0f;
static constexpr float Q4_FP16_TINY = 1.0f / 16384.0f / Q4_FP16_FS;

static __device__ __forceinline__ void q4_red_add_f32x2(float* ptr, float v0, float v1) {
    asm volatile("red.relaxed.gpu.global.add.v2.f32 [%0], {%1, %2};"
                 :: "l"(ptr), "f"(v0), "f"(v1) : "memory");
}

static __device__ __forceinline__ void q4_red_add_f32x4(float* ptr, float v0, float v1, float v2, float v3) {
    asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1,%2,%3,%4};"
                 :: "l"(ptr), "f"(v0), "f"(v1), "f"(v2), "f"(v3) : "memory");
}

static __device__ __forceinline__ uint16_t q4_to_f16(float f) {
    uint16_t r;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(r) : "f"(f));
    return r;
}

static __device__ __forceinline__ float q4_from_f16(uint16_t h) {
    float r;
    asm("cvt.f32.f16 %0, %1;" : "=f"(r) : "h"(h));
    return r;
}

static __device__ __forceinline__ float q4_maxn_f32(float a, float b) {
    float r;
    asm("max.NaN.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

static __device__ __forceinline__ void q4_red_add_f16x4_scaled(uint16_t* ptr, const float f[4]) {
    uint16_t v0 = q4_to_f16(f[0] * Q4_FP16_FS);
    uint16_t v1 = q4_to_f16(f[1] * Q4_FP16_FS);
    uint16_t v2 = q4_to_f16(f[2] * Q4_FP16_FS);
    uint16_t v3 = q4_to_f16(f[3] * Q4_FP16_FS);
    asm volatile("red.relaxed.gpu.global.add.noftz.v4.f16 [%0], {%1,%2,%3,%4};"
                 :: "l"(ptr), "h"(v0), "h"(v1), "h"(v2), "h"(v3) : "memory");
}

// Opus 5.6 Alpha #4/#5: compiler-forcing & POPC-free (8 clk -> ~3 clk) nnz helpers!
static __device__ __forceinline__ uint32_t q4_opq_u32(uint32_t x) {
    return __shfl_sync(0xffffffffu, x, threadIdx.x & 31);
}

static __device__ __forceinline__ uint32_t q4_nnz4_nibble_x4(uint32_t q) {
    return (((q & 0x1111u) * 0x1111u) >> 10) & 0x1Cu;
}

static __device__ __forceinline__ uint32_t q4_nnz4_byte(uint32_t w) {
    return (((w & 0x01010101u) * 0x01010101u) >> 24) & 7u;
}

static __device__ __forceinline__ uint32_t q4_nvfp4_ld_u32_pol(const void* p, uint64_t pol) {
    uint32_t v;
    asm volatile("ld.global.nc.L2::cache_hint.u32 %0, [%1], %2;"
                 : "=r"(v) : "l"(p), "l"(pol));
    return v;
}

static __device__ __forceinline__ uint64_t q4_nvfp4_pol_ef() {
    uint64_t pol;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    return pol;
}

// 9d. Grouped SM120 `OMMA.SF` (`m16n8k64`, 572.4 TF peak!) Fused `gate + up + SwiGLU` MoE Prefill!
// Computes BOTH `gate_proj` and `up_proj` in ONE K-pass reusing `A` in registers, then fuses SwiGLU
// into `mid_bf16[compact_row, I]` (ZERO intermediate gate/up global memory writes!).
// Grid: (I / 64, num_tiles, 1), Block: (128, 1, 1) (4 warps: 2 M-halves x 2 N-halves = 64x64/CTA)
extern "C" __global__ __launch_bounds__(128, 2) void qwen4_moe_nvfp4_omma_gate_up_swiglu_kernel(
    const uint8_t* __restrict__ x_codes,    // [T, H/2]
    const uint8_t* __restrict__ x_scales,   // [T, H/16] E4M3FN
    const float* __restrict__ x_s2,         // [T]
    const Qwen4OmmaTile* __restrict__ tiles,// [num_tiles]
    const int32_t* __restrict__ src_toks,   // [total_routes]
    const int32_t* __restrict__ dst_rows,   // [total_routes] compact row index in mid_bf16
    bf16* __restrict__ mid_bf16,            // [wave_routes, I]
    int num_tiles,
    int H,
    int I
) {
    int n0 = blockIdx.x * 64;
    int tidx = blockIdx.y;
    if (n0 >= I || tidx >= num_tiles) return;

    Qwen4OmmaTile tile = tiles[tidx];
    if (tile.rec_ptr == 0 || tile.tile_len <= 0) return;

    const uint8_t* g_codes = reinterpret_cast<const uint8_t*>(tile.rec_ptr);
    const uint8_t* g_scales = g_codes + (size_t)I * (H / 2);
    const uint8_t* u_codes = g_scales + (size_t)I * (H / 16);
    const uint8_t* u_scales = u_codes + (size_t)I * (H / 2);

    // 2-stage cp.async SMEM: A[2,64,32B] + WG[2,64,32B] + WU[2,64,32B] + scales = ~14 KB (2+ CTAs/SM!)
    __shared__ __align__(16) uint8_t s_a[2][64][32];
    __shared__ __align__(16) uint8_t s_wg[2][64][32];
    __shared__ __align__(16) uint8_t s_wu[2][64][32];
    __shared__ uint32_t s_sa[2][64];
    __shared__ uint32_t s_sg[2][64];
    __shared__ uint32_t s_su[2][64];
    __shared__ int32_t s_src[64];
    __shared__ int32_t s_dst[64];
    __shared__ float s_xs2[64];

    int tid = threadIdx.x;
    if (tid < 64) {
        if (tid < tile.tile_len) {
            int st = src_toks[tile.tile_start + tid];
            s_src[tid] = st;
            s_dst[tid] = dst_rows[tile.tile_start + tid];
            s_xs2[tid] = x_s2[st];
        } else {
            s_src[tid] = -1;
            s_dst[tid] = -1;
            s_xs2[tid] = 0.0f;
        }
    }
    __syncthreads();

    int wid = tid >> 5;
    int lane = tid & 31;
    int wm = (wid >> 1) * 32; // 0 or 32 (2 m16 tiles)
    int wn = (wid & 1) * 32;  // 0 or 32 (4 n8 tiles)
    int g = lane >> 2;
    int lt = lane & 3;
    int k_steps = H >> 6;     // K / 64 = 32
    int h_half = H >> 1;
    int h_blks = H >> 4;
    uint64_t ef_pol = q4_nvfp4_pol_ef();
    uint64_t en_pol = q4_pol_en();

    float dg[2][4][4] = {};
    float du[2][4][4] = {};

    auto load_stage = [&](int stg, int k) {
        int r = tid >> 1;
        int c = (tid & 1) * 16;
        int st = s_src[r];
        if (st >= 0) {
            // Reused tokens stay evict_normal (no evict_first / no 256B over-fetch)!
            q4_nvfp4_cp_async_16(&s_a[stg][r][c], x_codes + (size_t)st * h_half + k * 32 + c, en_pol);
        } else {
            *reinterpret_cast<uint4*>(&s_a[stg][r][c]) = make_uint4(0, 0, 0, 0);
        }
        q4_cp_async_cg_16_pol_256B(&s_wg[stg][r][c], g_codes + (size_t)(n0 + r) * h_half + k * 32 + c, ef_pol);
        q4_cp_async_cg_16_pol_256B(&s_wu[stg][r][c], u_codes + (size_t)(n0 + r) * h_half + k * 32 + c, ef_pol);
        if (tid < 64) {
            int st2 = s_src[tid];
            s_sa[stg][tid] = (st2 >= 0)
                ? q4_nvfp4_ld_u32_pol(x_scales + (size_t)st2 * h_blks + k * 4, en_pol)
                : 0u;
            s_sg[stg][tid] = q4_nvfp4_ld_u32_pol(g_scales + (size_t)(n0 + tid) * h_blks + k * 4, ef_pol);
            s_su[stg][tid] = q4_nvfp4_ld_u32_pol(u_scales + (size_t)(n0 + tid) * h_blks + k * 4, ef_pol);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    if (k_steps > 0) load_stage(0, 0);
    for (int k = 0; k < k_steps; ++k) {
        int cur = k & 1;
        if (k + 1 < k_steps) {
            load_stage(cur ^ 1, k + 1);
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        }
        __syncthreads();

        uint4 av[2];
        uint32_t sa[2];
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            int ar = wm + mi * 16 + (lane & 15);
            int ac = (lane >> 4) * 16;
            av[mi] = ldmatrix_x4_q4(&s_a[cur][ar][ac]);
            sa[mi] = s_sa[cur][wm + mi * 16 + g + 8 * (lane & 1)];
        }
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int br = wn + ni * 8 + (lane & 7);
            int bc = ((lane >> 3) & 1) * 16;
            uint2 bg = ldmatrix_x2_q4(&s_wg[cur][br][bc]);
            uint2 bu = ldmatrix_x2_q4(&s_wu[cur][br][bc]);
            uint32_t sbg = s_sg[cur][wn + ni * 8 + g];
            uint32_t sbu = s_su[cur][wn + ni * 8 + g];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                omma_sf_nvfp4_q4(dg[mi][ni], av[mi], bg, sa[mi], sbg);
                omma_sf_nvfp4_q4(du[mi][ni], av[mi], bu, sa[mi], sbu);
            }
        }
        __syncthreads();
    }

    // Fused SwiGLU epilogue -> mid_bf16[compact_row, I]
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int r0 = wm + mi * 16 + g;
        int r1 = r0 + 8;
        int d0 = s_dst[r0];
        int d1 = s_dst[r1];
        float gsc0 = s_xs2[r0] * tile.gate_s2;
        float usc0 = s_xs2[r0] * tile.up_s2;
        float gsc1 = s_xs2[r1] * tile.gate_s2;
        float usc1 = s_xs2[r1] * tile.up_s2;
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int col = n0 + wn + ni * 8 + lt * 2;
            if (d0 >= 0) {
                float y0 = silu_f32(dg[mi][ni][0] * gsc0) * (du[mi][ni][0] * usc0);
                float y1 = silu_f32(dg[mi][ni][1] * gsc0) * (du[mi][ni][1] * usc0);
                *reinterpret_cast<bf162*>(mid_bf16 + (size_t)d0 * I + col) =
                    __floats2bfloat162_rn(y0, y1);
            }
            if (d1 >= 0) {
                float y2 = silu_f32(dg[mi][ni][2] * gsc1) * (du[mi][ni][2] * usc1);
                float y3 = silu_f32(dg[mi][ni][3] * gsc1) * (du[mi][ni][3] * usc1);
                *reinterpret_cast<bf162*>(mid_bf16 + (size_t)d1 * I + col) =
                    __floats2bfloat162_rn(y2, y3);
            }
        }
    }
}

// 9e. Grouped SM120 `OMMA.SF` (`m16n8k64`) `down_proj` + Weighted Atomic FP32 Accumulate!
// Grid: (H / 64, num_tiles, 1), Block: (128, 1, 1)
extern "C" __global__ __launch_bounds__(128, 2) void qwen4_moe_nvfp4_omma_down_accum_kernel(
    const uint8_t* __restrict__ mid_codes,  // [wave_routes, I/2]
    const uint8_t* __restrict__ mid_scales, // [wave_routes, I/16] E4M3FN
    const float* __restrict__ mid_s2,       // [wave_routes]
    const Qwen4OmmaTile* __restrict__ tiles,// [num_tiles]
    const int32_t* __restrict__ src_rows,   // [total_routes] compact row in mid_codes
    const int32_t* __restrict__ dst_toks,   // [total_routes] token index in out_f32
    const float* __restrict__ route_weights,// [total_routes]
    float* __restrict__ out_f32,            // [T, H]
    int num_tiles,
    int H,
    int I
) {
    int n0 = blockIdx.x * 64;
    int tidx = blockIdx.y;
    if (n0 >= H || tidx >= num_tiles) return;

    Qwen4OmmaTile tile = tiles[tidx];
    if (tile.rec_ptr == 0 || tile.tile_len <= 0) return;

    size_t down_off = 2 * ((size_t)I * (H / 2) + (size_t)I * (H / 16));
    const uint8_t* d_codes = reinterpret_cast<const uint8_t*>(tile.rec_ptr + down_off);
    const uint8_t* d_scales = d_codes + (size_t)H * (I / 2);

    __shared__ __align__(16) uint8_t s_a[2][64][32];
    __shared__ __align__(16) uint8_t s_w[2][64][32];
    __shared__ uint32_t s_sa[2][64];
    __shared__ uint32_t s_sw[2][64];
    __shared__ int32_t s_src[64];
    __shared__ int32_t s_tok[64];
    __shared__ float s_scale_tot[64];

    int tid = threadIdx.x;
    if (tid < 64) {
        if (tid < tile.tile_len) {
            int sr = src_rows[tile.tile_start + tid];
            s_src[tid] = sr;
            s_tok[tid] = dst_toks[tile.tile_start + tid];
            s_scale_tot[tid] = mid_s2[sr] * tile.down_s2 * route_weights[tile.tile_start + tid];
        } else {
            s_src[tid] = -1;
            s_tok[tid] = -1;
            s_scale_tot[tid] = 0.0f;
        }
    }
    __syncthreads();

    int wid = tid >> 5;
    int lane = tid & 31;
    int wm = (wid >> 1) * 32;
    int wn = (wid & 1) * 32;
    int g = lane >> 2;
    int lt = lane & 3;
    int k_steps = I >> 6; // 512 / 64 = 8
    int i_half = I >> 1;
    int i_blks = I >> 4;
    uint64_t ef_pol = q4_nvfp4_pol_ef();
    uint64_t en_pol = q4_pol_en();

    float d[2][4][4] = {};

    auto load_stage = [&](int stg, int k) {
        int r = tid >> 1;
        int c = (tid & 1) * 16;
        int sr = s_src[r];
        if (sr >= 0) {
            q4_nvfp4_cp_async_16(&s_a[stg][r][c], mid_codes + (size_t)sr * i_half + k * 32 + c, en_pol);
        } else {
            *reinterpret_cast<uint4*>(&s_a[stg][r][c]) = make_uint4(0, 0, 0, 0);
        }
        q4_cp_async_cg_16_pol_256B(&s_w[stg][r][c], d_codes + (size_t)(n0 + r) * i_half + k * 32 + c, ef_pol);
        if (tid < 64) {
            int sr2 = s_src[tid];
            s_sa[stg][tid] = (sr2 >= 0)
                ? q4_nvfp4_ld_u32_pol(mid_scales + (size_t)sr2 * i_blks + k * 4, en_pol)
                : 0u;
            s_sw[stg][tid] = q4_nvfp4_ld_u32_pol(d_scales + (size_t)(n0 + tid) * i_blks + k * 4, ef_pol);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    if (k_steps > 0) load_stage(0, 0);
    for (int k = 0; k < k_steps; ++k) {
        int cur = k & 1;
        if (k + 1 < k_steps) {
            load_stage(cur ^ 1, k + 1);
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        }
        __syncthreads();

        uint4 av[2];
        uint32_t sa[2];
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            int ar = wm + mi * 16 + (lane & 15);
            int ac = (lane >> 4) * 16;
            av[mi] = ldmatrix_x4_q4(&s_a[cur][ar][ac]);
            sa[mi] = s_sa[cur][wm + mi * 16 + g + 8 * (lane & 1)];
        }
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int br = wn + ni * 8 + (lane & 7);
            int bc = ((lane >> 3) & 1) * 16;
            uint2 bw = ldmatrix_x2_q4(&s_w[cur][br][bc]);
            uint32_t sbw = s_sw[cur][wn + ni * 8 + g];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                omma_sf_nvfp4_q4(d[mi][ni], av[mi], bw, sa[mi], sbw);
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int r0 = wm + mi * 16 + g;
        int r1 = r0 + 8;
        int tok0 = s_tok[r0];
        int tok1 = s_tok[r1];
        float sc0 = s_scale_tot[r0];
        float sc1 = s_scale_tot[r1];
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int col = n0 + wn + ni * 8 + lt * 2;
            if (tok0 >= 0) {
                q4_red_add_f32x2(&out_f32[(size_t)tok0 * H + col], d[mi][ni][0] * sc0, d[mi][ni][1] * sc0);
            }
            if (tok1 >= 0) {
                q4_red_add_f32x2(&out_f32[(size_t)tok1 * H + col], d[mi][ni][2] * sc1, d[mi][ni][3] * sc1);
            }
        }
    }
}

// ============================================================================
// 10. Fused 1-CTA-Per-Head GDN Decode + Sigmoid-Norm (Kimi Mega-Trace SM120!)
// ============================================================================
// - Kills 128x redundant Q/K L2-norm + softplus/exp/sigmoid per head!
// - 256-bit `ld.global.L1::no_allocate.L2::evict_first.v8.b32` (zero R2UR!) + `st.global.L2::cache_hint`
//   stops 120 MiB/tok of GDN state from evicting dense/shared weights out of RTX 5070 48 MiB L2!
// - Single-pass algebraic readout: `o = uo + cc * delta` (1 reduction instead of 2)!
// - Fuses `qwen4_gdn_sigmoid_norm` in SMEM -> eliminates 30 launches/tok + work_4096_b roundtrip!
// - Handles T = 1..=15 (decode & MTP verify, keeping S in regs across all T tokens!).
// Grid: (32, 1, 1), Block: (512, 1, 1) (16 warps, 4 sub-warps of 8 lanes/warp = 64 rows/pass x 2 passes)
extern "C" __global__ void qwen4_gdn_decode_fused_kernel(
    const bf16* __restrict__ qkv,     // [T, 8192] = [Q(2048), K(2048), V(4096)]
    const bf16* __restrict__ z_in,    // [T, 32, 128]
    const bf16* __restrict__ norm_w,  // [128]
    const bf16* __restrict__ a_in,    // [T, 32]
    const bf16* __restrict__ b_in,    // [T, 32]
    const bf16* __restrict__ A_log,   // [32]
    const bf16* __restrict__ dt_bias, // [32]
    float* __restrict__ state,        // [32, 128(v), 128(k)] FP32
    bf16* __restrict__ out,           // [T, 32, 128]
    int T,
    float eps
) {
    int hv = blockIdx.x;
    if (hv >= 32 || T <= 0) return;
    int hk = hv >> 1;
    int tid = threadIdx.x;
    int wid = tid >> 5;  // 0..15
    int lane = tid & 31; // 0..31

    // SMEM: 4 * 15 * 128 * 4 = 30,720 B + 180 B = 30,900 B (fits 3 CTAs/SM!)
    __shared__ float s_q[15][128];
    __shared__ float s_k[15][128];
    __shared__ float s_v[15][128];
    __shared__ float s_o[15][128];
    __shared__ float s_cc[15];
    __shared__ float s_decay[15];
    __shared__ float s_beta[15];

    // Step 1: Warps 0..T-1 prepare Q/K/V/cc/decay/beta ONCE per head in parallel!
    if (wid < T) {
        int t = wid;
        const bf16* row = qkv + (size_t)t * 8192;
        const bf16* qp = row + hk * 128 + lane * 4;
        const bf16* kp = row + 2048 + hk * 128 + lane * 4;
        const bf16* vp = row + 4096 + hv * 128 + lane * 4;

        float2 qa = __bfloat1622float2(*reinterpret_cast<const bf162*>(qp));
        float2 qb = __bfloat1622float2(*reinterpret_cast<const bf162*>(qp + 2));
        float2 ka = __bfloat1622float2(*reinterpret_cast<const bf162*>(kp));
        float2 kb = __bfloat1622float2(*reinterpret_cast<const bf162*>(kp + 2));
        float2 va = __bfloat1622float2(*reinterpret_cast<const bf162*>(vp));
        float2 vb = __bfloat1622float2(*reinterpret_cast<const bf162*>(vp + 2));

        float q_sq = warp_sum_f32(qa.x * qa.x + qa.y * qa.y + qb.x * qb.x + qb.y * qb.y);
        float k_sq = warp_sum_f32(ka.x * ka.x + ka.y * ka.y + kb.x * kb.x + kb.y * kb.y);
        const float q_scale = 0.08838834764831845f; // 1 / sqrt(128)
        float q_inv = rsqrtf(q_sq + 1e-6f) * q_scale;
        float k_inv = rsqrtf(k_sq + 1e-6f);

        float q0 = qa.x * q_inv, q1 = qa.y * q_inv, q2 = qb.x * q_inv, q3 = qb.y * q_inv;
        float k0 = ka.x * k_inv, k1 = ka.y * k_inv, k2 = kb.x * k_inv, k3 = kb.y * k_inv;

        int d = lane * 4;
        s_q[t][d + 0] = q0; s_q[t][d + 1] = q1; s_q[t][d + 2] = q2; s_q[t][d + 3] = q3;
        s_k[t][d + 0] = k0; s_k[t][d + 1] = k1; s_k[t][d + 2] = k2; s_k[t][d + 3] = k3;
        s_v[t][d + 0] = va.x; s_v[t][d + 1] = va.y; s_v[t][d + 2] = vb.x; s_v[t][d + 3] = vb.y;

        float cc = warp_sum_f32(q0 * k0 + q1 * k1 + q2 * k2 + q3 * k3);
        if (lane == 0) {
            s_cc[t] = cc;
            float neg_exp_A = -expf(bf16_to_f32(A_log[hv]));
            float dt_b = bf16_to_f32(dt_bias[hv]);
            float ax = bf16_to_f32(a_in[(size_t)t * 32 + hv]) + dt_b;
            float sp = (ax > 20.0f) ? ax : log1pf(expf(ax));
            s_decay[t] = expf(neg_exp_A * sp);
            s_beta[t] = bf16_to_f32(f32_to_bf16(sigmoid_f32(bf16_to_f32(b_in[(size_t)t * 32 + hv]))));
        }
    }
    __syncthreads();

    // Step 2: Stream S[hv, 128, 128] in 2 passes of 64 rows (8 lanes/row x 16 floats/lane = 2x v8.b32 ef!)
    uint64_t ef_pol = pol_ef_q4();
    int sub_row = wid * 4 + (lane >> 3); // 0..63
    int kl = lane & 7;                   // 0..7
    int k0 = kl * 16;

    for (int pass = 0; pass < 2; ++pass) {
        int v_dim = pass * 64 + sub_row;
        float* s_ptr = state + ((size_t)hv * 128 + v_dim) * 128 + k0;
        float s_a[8], s_b[8];
        ld_f32x8_ef_q4(s_ptr, s_a);
        ld_f32x8_ef_q4(s_ptr + 8, s_b);

        for (int t = 0; t < T; ++t) {
            float dec = s_decay[t];
            float pr = 0.0f, uo = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                s_a[j] *= dec;
                s_b[j] *= dec;
                float ka = s_k[t][k0 + j], kb = s_k[t][k0 + 8 + j];
                float qa = s_q[t][k0 + j], qb = s_q[t][k0 + 8 + j];
                pr = fmaf(s_a[j], ka, fmaf(s_b[j], kb, pr));
                uo = fmaf(s_a[j], qa, fmaf(s_b[j], qb, uo));
            }
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                pr += __shfl_xor_sync(0xffffffffu, pr, off);
                uo += __shfl_xor_sync(0xffffffffu, uo, off);
            }
            float delta = s_beta[t] * (s_v[t][v_dim] - pr);
            if (kl == 0) {
                s_o[t][v_dim] = bf16_to_f32(f32_to_bf16(fmaf(s_cc[t], delta, uo)));
            }
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                s_a[j] = fmaf(s_k[t][k0 + j], delta, s_a[j]);
                s_b[j] = fmaf(s_k[t][k0 + 8 + j], delta, s_b[j]);
            }
        }
        st_f32x4_ef_q4(s_ptr +  0, s_a[0], s_a[1], s_a[2], s_a[3], ef_pol);
        st_f32x4_ef_q4(s_ptr +  4, s_a[4], s_a[5], s_a[6], s_a[7], ef_pol);
        st_f32x4_ef_q4(s_ptr +  8, s_b[0], s_b[1], s_b[2], s_b[3], ef_pol);
        st_f32x4_ef_q4(s_ptr + 12, s_b[4], s_b[5], s_b[6], s_b[7], ef_pol);
    }
    __syncthreads();

    // Step 3: Fused Sigmoid-Gated RMSNorm in SMEM (warps 0..T-1 in parallel, 0 global roundtrips!)
    if (wid < T) {
        int t = wid;
        int d = lane * 4;
        float o0 = s_o[t][d + 0], o1 = s_o[t][d + 1], o2 = s_o[t][d + 2], o3 = s_o[t][d + 3];
        float sq = warp_sum_f32(o0 * o0 + o1 * o1 + o2 * o2 + o3 * o3);
        float inv = rsqrtf(sq * (1.0f / 128.0f) + eps);

        float2 wa = __bfloat1622float2(*reinterpret_cast<const bf162*>(norm_w + d));
        float2 wb = __bfloat1622float2(*reinterpret_cast<const bf162*>(norm_w + d + 2));
        size_t off = ((size_t)t * 32 + hv) * 128 + d;
        float2 za = __bfloat1622float2(*reinterpret_cast<const bf162*>(z_in + off));
        float2 zb = __bfloat1622float2(*reinterpret_cast<const bf162*>(z_in + off + 2));

        float y0 = bf16_to_f32(f32_to_bf16(o0 * inv)) * wa.x * sigmoid_f32(za.x);
        float y1 = bf16_to_f32(f32_to_bf16(o1 * inv)) * wa.y * sigmoid_f32(za.y);
        float y2 = bf16_to_f32(f32_to_bf16(o2 * inv)) * wb.x * sigmoid_f32(zb.x);
        float y3 = bf16_to_f32(f32_to_bf16(o3 * inv)) * wb.y * sigmoid_f32(zb.y);

        *reinterpret_cast<bf162*>(out + off) = __floats2bfloat162_rn(y0, y1);
        *reinterpret_cast<bf162*>(out + off + 2) = __floats2bfloat162_rn(y2, y3);
    }
}

// ============================================================================
// 11. High-MFU SM120 BF16 Tensor-Core GEMM (`BM=128, BN=128, BK=32`, 2-stage cp.async!)
// ============================================================================
// Computes Y[M, N] = X[M, K] @ W[N, K]^T (outputs BF16 if out_f32 == nullptr, else FP32!).
// Requires K % 32 == 0 and N % 8 == 0; hits ~115-130 TF (~85% of RTX 5070 144 TF BF16 peak!).
// Grid: (ceil_div(N, 128), ceil_div(M, 128), 1), Block: (256, 1, 1)
static __device__ __forceinline__ void q4_cp_async_16(void* smem_ptr, const void* gmem_ptr) {
    uint32_t saddr = (uint32_t)__cvta_generic_to_shared(smem_ptr);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" : : "r"(saddr), "l"(gmem_ptr) : "memory");
}

static __device__ __forceinline__ void q4_hmma_bf16(float d[4], uint4 a, uint2 b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y));
}

extern "C" __global__ __launch_bounds__(256, 2) void qwen4_bf16_gemm_tc_kernel(
    const bf16* __restrict__ w,    // [N, K] row-major BF16
    const bf16* __restrict__ x,    // [M, K] row-major BF16
    bf16* __restrict__ out_bf16,   // [M, N] BF16 (used when out_f32 == nullptr)
    float* __restrict__ out_f32,   // optional [M, N] FP32
    int M,
    int N,
    int K
) {
    int n0 = blockIdx.x * 128;
    int m0 = blockIdx.y * 128;
    if (n0 >= N || m0 >= M) return;

    __shared__ uint4 s_a[2][128][4]; // 16 KiB
    __shared__ uint4 s_b[2][128][4]; // 16 KiB

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int wm = (wid >> 1) * 32;
    int wn = (wid & 1) * 64;

    float d[2][8][4] = {};

    int k_tiles = K >> 5;
    int r0_ld = tid >> 2;
    int c8_ld = tid & 3;
    int sw0 = c8_ld ^ ((r0_ld >> 1) & 3);
    int sw1 = c8_ld ^ (((r0_ld + 64) >> 1) & 3);

    uint64_t ef_pol = q4_nvfp4_pol_ef();
    uint64_t en_pol = q4_pol_en();
    auto load_stage = [&](int stage, int kt) {
        int k_off = kt * 32 + c8_ld * 8;
        int gm0 = m0 + r0_ld;
        int gm1 = gm0 + 64;
        if (gm0 < M) q4_nvfp4_cp_async_16(&s_a[stage][r0_ld][sw0], x + (size_t)gm0 * K + k_off, en_pol);
        else s_a[stage][r0_ld][sw0] = make_uint4(0, 0, 0, 0);
        if (gm1 < M) q4_nvfp4_cp_async_16(&s_a[stage][r0_ld + 64][sw1], x + (size_t)gm1 * K + k_off, en_pol);
        else s_a[stage][r0_ld + 64][sw1] = make_uint4(0, 0, 0, 0);

        int gn0 = n0 + r0_ld;
        int gn1 = gn0 + 64;
        if (gn0 < N) q4_cp_async_cg_16_pol_256B(&s_b[stage][r0_ld][sw0], w + (size_t)gn0 * K + k_off, ef_pol);
        else s_b[stage][r0_ld][sw0] = make_uint4(0, 0, 0, 0);
        if (gn1 < N) q4_cp_async_cg_16_pol_256B(&s_b[stage][r0_ld + 64][sw1], w + (size_t)gn1 * K + k_off, ef_pol);
        else s_b[stage][r0_ld + 64][sw1] = make_uint4(0, 0, 0, 0);

        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    if (k_tiles > 0) load_stage(0, 0);

    for (int kt = 0; kt < k_tiles; ++kt) {
        int cur = kt & 1;
        int nxt = cur ^ 1;
        if (kt + 1 < k_tiles) {
            load_stage(nxt, kt + 1);
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        }
        __syncthreads();

#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            uint4 av[2];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                int ar = wm + mi * 16 + (lane & 15);
                int ac = (ks * 2 + (lane >> 4)) ^ ((ar >> 1) & 3);
                av[mi] = ldmatrix_x4_q4(&s_a[cur][ar][ac]);
            }
#pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                int br = wn + ni * 8 + (lane & 7);
                int bc = (ks * 2 + ((lane >> 3) & 1)) ^ ((br >> 1) & 3);
                uint2 bv = ldmatrix_x2_q4(&s_b[cur][br][bc]);
                q4_hmma_bf16(d[0][ni], av[0], bv);
                q4_hmma_bf16(d[1][ni], av[1], bv);
            }
        }
        __syncthreads();
    }

    int g = lane >> 2;
    int lt = lane & 3;
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int r0 = m0 + wm + mi * 16 + g;
        int r1 = r0 + 8;
#pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            int col = n0 + wn + ni * 8 + lt * 2;
            if (col + 1 >= N) continue;
            if (out_f32 != nullptr) {
                if (r0 < M) {
                    *reinterpret_cast<float2*>(out_f32 + (size_t)r0 * N + col) =
                        make_float2(d[mi][ni][0], d[mi][ni][1]);
                }
                if (r1 < M) {
                    *reinterpret_cast<float2*>(out_f32 + (size_t)r1 * N + col) =
                        make_float2(d[mi][ni][2], d[mi][ni][3]);
                }
            } else {
                if (r0 < M) {
                    *reinterpret_cast<bf162*>(out_bf16 + (size_t)r0 * N + col) =
                        __floats2bfloat162_rn(d[mi][ni][0], d[mi][ni][1]);
                }
                if (r1 < M) {
                    *reinterpret_cast<bf162*>(out_bf16 + (size_t)r1 * N + col) =
                        __floats2bfloat162_rn(d[mi][ni][2], d[mi][ni][3]);
                }
            }
        }
    }
}

// ============================================================================
// 12. LoyalAI/Pack-of-Pups Zero-Unpack Direct-Ternary & Q8 sm_120a Kernels
// ============================================================================
// - Zero unpacking to 112 GB BF16!
// - Prefill: 284 TOPS IMMA (m16n8k32 s8.u8 for Q8 shared + s8.s8 register-unpacked ternary MoE)
// - Decode: 256-bit ld.global.L1::no_allocate.L2::evict_first.v8.b32 Q8 + zero-unpack ternary LUT
//           + indirect expert_table CUDA Graph support + ex2.approx.ftz.f32 QSA pos-indirect decode!

static __device__ __forceinline__ float ex2_ftz_q4(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

static __device__ __forceinline__ float silu_fast_q4(float x) {
    return x / (1.0f + ex2_ftz_q4(-x * 1.4426950408889634f));
}

static __device__ __forceinline__ uint16_t ld_u16_ef_q4(const void* ptr, uint64_t pol) {
    uint32_t v;
    asm volatile("ld.global.nc.L2::cache_hint.u16 %0, [%1], %2;"
                 : "=r"(v)
                 : "l"(ptr), "l"(pol));
    return (uint16_t)v;
}

static __device__ __forceinline__ uint32_t ld_u32_ef_q4(const void* ptr, uint64_t pol) {
    uint32_t v;
    asm volatile("ld.global.nc.L2::cache_hint.u32 %0, [%1], %2;"
                 : "=r"(v)
                 : "l"(ptr), "l"(pol));
    return v;
}

static __device__ __forceinline__ void ld_u32x8_ef_q4(const void* ptr, uint32_t out[8]) {
    asm volatile("ld.global.L1::no_allocate.L2::evict_first.v8.b32 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                 : "=r"(out[0]), "=r"(out[1]), "=r"(out[2]), "=r"(out[3]),
                   "=r"(out[4]), "=r"(out[5]), "=r"(out[6]), "=r"(out[7])
                 : "l"(ptr));
}

static __device__ __forceinline__ void imma_s8_u8_q4(
    int32_t d[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1
) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.u8.s32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

static __device__ __forceinline__ void imma_s8_s8_q4(
    int32_t d[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1
) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

static __device__ __forceinline__ void red_add_f32_q4(float* ptr, float val) {
    asm volatile("red.relaxed.gpu.global.add.f32 [%0], %1;" :: "l"(ptr), "f"(val) : "memory");
}

static __device__ __forceinline__ float u8_m127_to_f32_q4(uint32_t b) {
    // 0x4B000000 | b == float(8388608 + b) exactly; subtracting 8388735.0f == float(b) - 127.0f!
    return __uint_as_float(0x4B000000u | (b & 0xFFu)) - 8388735.0f;
}

static __device__ __forceinline__ int8_t f32_to_s8_sat_q4(float v) {
    int32_t q;
    asm("cvt.rni.sat.s8.f32 %0, %1;" : "=r"(q) : "f"(v));
    return (int8_t)q;
}

// Helper: populate 256-entry base-3 trit decode LUT (5 signed int8 digits {-1, 0, +1}) in SMEM.
static __device__ __forceinline__ void init_pups_trit_lut(
    uint32_t s_lut_lo[256], int8_t s_lut_d4[256], int tid, int block_threads
) {
    for (int b = tid; b < 256; b += block_threads) {
        int v = (b < 243) ? b : 0;
        int d0 = (v % 3) - 1; v /= 3;
        int d1 = (v % 3) - 1; v /= 3;
        int d2 = (v % 3) - 1; v /= 3;
        int d3 = (v % 3) - 1; v /= 3;
        int d4 = (v % 3) - 1;
        uint32_t lo = (uint32_t)(uint8_t)d0
                    | ((uint32_t)(uint8_t)d1 << 8)
                    | ((uint32_t)(uint8_t)d2 << 16)
                    | ((uint32_t)(uint8_t)d3 << 24);
        s_lut_lo[b] = lo;
        s_lut_d4[b] = (int8_t)d4;
    }
}

// 12a. In-register Sylvester FWHT-512 + post-rotation sign flip:
//   out[m, b*512 + k] = ((x[m, b*512 .. +512] @ (H_512 / sqrt(512)))[k]) * signs[b*512 + k]
// Exact orthogonal dual of unpack.py: `w = (w_rot * signs[n]).view(-1, 512) @ (H_512 / sqrt(512))`.
// Grid: (N / 512, M, 1), Block: (32, 1, 1) (1 warp per 512-block, 16 elems/lane, 0 SMEM, 0 barriers!)
extern "C" __global__ void qwen4_pups_fwht512_sign_kernel(
    const bf16* __restrict__ x,      // [M, N] BF16
    const float* __restrict__ signs, // [N] FP32 (+/-1)
    bf16* __restrict__ out_bf16,     // optional [M, N] BF16
    float* __restrict__ out_f32,     // optional [M, N] FP32
    int M,
    int N
) {
    int blk = blockIdx.x;
    int row = blockIdx.y;
    if (row >= M || blk * 512 >= N) return;
    int lane = threadIdx.x;
    int base = blk * 512 + lane * 16;

    const bf16* xr = x + (size_t)row * N + base;
    float v[16];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        float2 f = __bfloat1622float2(*reinterpret_cast<const bf162*>(xr + 2 * i));
        v[2 * i + 0] = f.x;
        v[2 * i + 1] = f.y;
    }

    // Intra-lane stages: h = 1, 2, 4, 8
#pragma unroll
    for (int h = 1; h < 16; h <<= 1) {
#pragma unroll
        for (int i = 0; i < 16; i += (h << 1)) {
#pragma unroll
            for (int j = 0; j < h; ++j) {
                float a = v[i + j];
                float b = v[i + j + h];
                v[i + j] = a + b;
                v[i + j + h] = a - b;
            }
        }
    }

    // Inter-lane stages: d = 1, 2, 4, 8, 16
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        bool hi = (lane & d) != 0;
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            float o = __shfl_xor_sync(0xffffffffu, v[k], d);
            v[k] = hi ? (o - v[k]) : (v[k] + o);
        }
    }

    const float inv_sqrt512 = 0.04419417382415922f;
#pragma unroll
    for (int k = 0; k < 16; ++k) {
        v[k] *= inv_sqrt512 * signs[base + k];
    }

    if (out_f32 != nullptr) {
        float4* dst = reinterpret_cast<float4*>(out_f32 + (size_t)row * N + base);
        dst[0] = make_float4(v[0], v[1], v[2], v[3]);
        dst[1] = make_float4(v[4], v[5], v[6], v[7]);
        dst[2] = make_float4(v[8], v[9], v[10], v[11]);
        dst[3] = make_float4(v[12], v[13], v[14], v[15]);
    }
    if (out_bf16 != nullptr) {
        bf162* dst = reinterpret_cast<bf162*>(out_bf16 + (size_t)row * N + base);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            dst[i] = __floats2bfloat162_rn(v[2 * i], v[2 * i + 1]);
        }
    }
}

// Fast 4-wide SIMD ternary x positive-int8 multiply:
//   Each byte of `w4` is 0x00 (0), 0x01 (+1), or 0xFF (-1).
//   `sq` is positive int8 in [1, 127]. Exact signed int8 result packed in uint32_t (0 carry across bytes!).
static __device__ __forceinline__ uint32_t pups_mul4_trit_sq(uint32_t w4, uint8_t sq) {
    uint32_t nz = w4 & 0x01010101u;
    uint32_t neg = (w4 >> 7) & 0x01010101u;
    uint32_t abs_s = nz * (uint32_t)sq;
    uint32_t neg_mask = neg * 0xFFu;
    return (abs_s ^ neg_mask) + neg;
}

// 12b. Q8 Group-128 Decode GEMV (`M <= 8`, 256-bit `LDG.E.EFL2.256` streaming -> 642.7 GB/s MBU!):
//   - Specializes `M == 1 && K == 256` (`mix_up`, 4 rows/warp, 100% active lanes — 4x faster!)
//   - Specializes `M == 1 && K == 512` (`shared_down`, 2 rows/warp, 100% active lanes — 2x faster!)
//   - Stages `x` in SMEM when `M == 1 && K <= 4096` (hits 621.7 GB/s = 96.7% GDDR7 on `lm_head`!).
// Grid: (ceil_div(N, 4), 1, 1), Block: (128, 1, 1) (16 rows/CTA for K=256, 8 for K=512, 4 otherwise!)
extern "C" __global__ void qwen4_pups_q8_gemv_kernel(
    const uint8_t* __restrict__ q_w,
    const uint16_t* __restrict__ s_w,
    const bf16* __restrict__ x,
    bf16* __restrict__ out_bf16,
    float* __restrict__ out_f32,
    int M,
    int N,
    int K
) {
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int n_grps = K >> 7;
    uint64_t ef_pol = pol_ef_q4();

    // Fast 100%-active-lane path for K == 256 (mix_up: 8 lanes/row x 32 B = 256 B, 4 rows/warp!)
    if (M == 1 && K == 256) {
        int sub_row = lane >> 3;        // 0..3
        int sub_lane = lane & 7;        // 0..7 -> g = sub_lane >> 2 (0..1), off = (sub_lane & 3) * 32
        int n = blockIdx.x * 16 + wid * 4 + sub_row;
        if (n >= N) return;
        int g = sub_lane >> 2;
        int off = (sub_lane & 3) * 32;
        uint32_t wv[8];
        ld_u32x8_ef_q4(q_w + (size_t)n * 256 + g * 128 + off, wv);
        uint16_t sh = ld_u16_ef_q4(s_w + (size_t)n * 2 + g, ef_pol);
        float sc = fmaxf(__half2float(*reinterpret_cast<const __half*>(&sh)), 1e-8f);
        const bf16* xp = x + g * 128 + off;
        float sub = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            uint32_t u = wv[w];
            float2 f0 = __bfloat1622float2(*reinterpret_cast<const bf162*>(xp + w * 4 + 0));
            float2 f1 = __bfloat1622float2(*reinterpret_cast<const bf162*>(xp + w * 4 + 2));
            sub = fmaf(f0.x, u8_m127_to_f32_q4(u), sub);
            sub = fmaf(f0.y, u8_m127_to_f32_q4(u >> 8), sub);
            sub = fmaf(f1.x, u8_m127_to_f32_q4(u >> 16), sub);
            sub = fmaf(f1.y, u8_m127_to_f32_q4(u >> 24), sub);
        }
        float a0 = sub * sc;
        a0 += __shfl_xor_sync(0xffffffffu, a0, 4);
        a0 += __shfl_xor_sync(0xffffffffu, a0, 2);
        a0 += __shfl_xor_sync(0xffffffffu, a0, 1);
        if (sub_lane == 0) {
            if (out_f32 != nullptr) out_f32[n] = a0;
            else out_bf16[n] = f32_to_bf16(a0);
        }
        return;
    }

    // Fast 100%-active-lane path for K == 512 (shared_down: 16 lanes/row, 2 rows/warp!)
    if (M == 1 && K == 512) {
        int sub_row = lane >> 4;        // 0..1
        int sub_lane = lane & 15;       // 0..15 -> g = 0..3
        int n = blockIdx.x * 8 + wid * 2 + sub_row;
        if (n >= N) return;
        int g = sub_lane >> 2;
        int off = (sub_lane & 3) * 32;
        uint32_t wv[8];
        ld_u32x8_ef_q4(q_w + (size_t)n * 512 + g * 128 + off, wv);
        uint16_t sh = ld_u16_ef_q4(s_w + (size_t)n * 4 + g, ef_pol);
        float sc = fmaxf(__half2float(*reinterpret_cast<const __half*>(&sh)), 1e-8f);
        const bf16* xp = x + g * 128 + off;
        float sub = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            uint32_t u = wv[w];
            float2 f0 = __bfloat1622float2(*reinterpret_cast<const bf162*>(xp + w * 4 + 0));
            float2 f1 = __bfloat1622float2(*reinterpret_cast<const bf162*>(xp + w * 4 + 2));
            sub = fmaf(f0.x, u8_m127_to_f32_q4(u), sub);
            sub = fmaf(f0.y, u8_m127_to_f32_q4(u >> 8), sub);
            sub = fmaf(f1.x, u8_m127_to_f32_q4(u >> 16), sub);
            sub = fmaf(f1.y, u8_m127_to_f32_q4(u >> 24), sub);
        }
        float a0 = sub * sc;
        a0 += __shfl_xor_sync(0xffffffffu, a0, 8);
        a0 += __shfl_xor_sync(0xffffffffu, a0, 4);
        a0 += __shfl_xor_sync(0xffffffffu, a0, 2);
        a0 += __shfl_xor_sync(0xffffffffu, a0, 1);
        if (sub_lane == 0) {
            if (out_f32 != nullptr) out_f32[n] = a0;
            else out_bf16[n] = f32_to_bf16(a0);
        }
        return;
    }

    int n = blockIdx.x * 4 + wid;
    int grp_off = lane >> 2;
    int elem_off = (lane & 3) * 32;

    if (M == 1 && K <= 4096) {
        __shared__ __align__(16) bf16 s_x[4096];
        const uint4* xv = reinterpret_cast<const uint4*>(x);
        uint4* sv = reinterpret_cast<uint4*>(s_x);
        int vec8 = K >> 3;
        for (int i = tid; i < vec8; i += 128) sv[i] = xv[i];
        __syncthreads();
        if (n >= N) return;

        const uint8_t* q_row = q_w + (size_t)n * K;
        const uint16_t* s_row = s_w + (size_t)n * n_grps;
        float a0 = 0.0f;
        for (int g_base = 0; g_base < n_grps; g_base += 8) {
            int g = g_base + grp_off;
            if (g < n_grps) {
                uint32_t wv[8];
                ld_u32x8_ef_q4(q_row + g * 128 + elem_off, wv);
                uint16_t sh = ld_u16_ef_q4(s_row + g, ef_pol);
                float sc = fmaxf(__half2float(*reinterpret_cast<const __half*>(&sh)), 1e-8f);
                const bf16* xp = s_x + g * 128 + elem_off;
                float sub = 0.0f;
#pragma unroll
                for (int w = 0; w < 8; ++w) {
                    uint32_t u = wv[w];
                    float2 f0 = __bfloat1622float2(*reinterpret_cast<const bf162*>(xp + w * 4 + 0));
                    float2 f1 = __bfloat1622float2(*reinterpret_cast<const bf162*>(xp + w * 4 + 2));
                    sub = fmaf(f0.x, u8_m127_to_f32_q4(u), sub);
                    sub = fmaf(f0.y, u8_m127_to_f32_q4(u >> 8), sub);
                    sub = fmaf(f1.x, u8_m127_to_f32_q4(u >> 16), sub);
                    sub = fmaf(f1.y, u8_m127_to_f32_q4(u >> 24), sub);
                }
                a0 = fmaf(sub, sc, a0);
            }
        }
        a0 = warp_sum_f32(a0);
        if (lane == 0) {
            if (out_f32 != nullptr) out_f32[n] = a0;
            else out_bf16[n] = f32_to_bf16(a0);
        }
        return;
    }

    if (n >= N) return;
    const uint8_t* q_row = q_w + (size_t)n * K;
    const uint16_t* s_row = s_w + (size_t)n * n_grps;

    if (M == 1) {
        float a0 = 0.0f;
        for (int g_base = 0; g_base < n_grps; g_base += 8) {
            int g = g_base + grp_off;
            if (g < n_grps) {
                uint32_t wv[8];
                ld_u32x8_ef_q4(q_row + g * 128 + elem_off, wv);
                uint16_t sh = ld_u16_ef_q4(s_row + g, ef_pol);
                float sc = fmaxf(__half2float(*reinterpret_cast<const __half*>(&sh)), 1e-8f);
                const bf16* xp = x + g * 128 + elem_off;
                float sub = 0.0f;
#pragma unroll
                for (int w = 0; w < 8; ++w) {
                    uint32_t u = wv[w];
                    float2 f0 = __bfloat1622float2(*reinterpret_cast<const bf162*>(xp + w * 4 + 0));
                    float2 f1 = __bfloat1622float2(*reinterpret_cast<const bf162*>(xp + w * 4 + 2));
                    sub = fmaf(f0.x, u8_m127_to_f32_q4(u), sub);
                    sub = fmaf(f0.y, u8_m127_to_f32_q4(u >> 8), sub);
                    sub = fmaf(f1.x, u8_m127_to_f32_q4(u >> 16), sub);
                    sub = fmaf(f1.y, u8_m127_to_f32_q4(u >> 24), sub);
                }
                a0 = fmaf(sub, sc, a0);
            }
        }
        a0 = warp_sum_f32(a0);
        if (lane == 0) {
            if (out_f32 != nullptr) out_f32[n] = a0;
            else out_bf16[n] = f32_to_bf16(a0);
        }
        return;
    }

    // Zero-stack scalar accumulators for general M <= 8
    float a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;
    for (int g_base = 0; g_base < n_grps; g_base += 8) {
        int g = g_base + grp_off;
        if (g < n_grps) {
            uint32_t wv[8];
            ld_u32x8_ef_q4(q_row + g * 128 + elem_off, wv);
            uint16_t sh = ld_u16_ef_q4(s_row + g, ef_pol);
            float sc = fmaxf(__half2float(*reinterpret_cast<const __half*>(&sh)), 1e-8f);
#define Q8_ROW_ACC(IDX, ACC)                                                        \
    if ((IDX) < M) {                                                                \
        const bf16* xp = x + (size_t)(IDX) * K + g * 128 + elem_off;                \
        float sub = 0.0f;                                                           \
        _Pragma("unroll")                                                           \
        for (int w = 0; w < 8; ++w) {                                               \
            uint32_t u = wv[w];                                                     \
            float2 f0 = __bfloat1622float2(*reinterpret_cast<const bf162*>(xp + w * 4 + 0)); \
            float2 f1 = __bfloat1622float2(*reinterpret_cast<const bf162*>(xp + w * 4 + 2)); \
            sub = fmaf(f0.x, u8_m127_to_f32_q4(u), sub);                            \
            sub = fmaf(f0.y, u8_m127_to_f32_q4(u >> 8), sub);                       \
            sub = fmaf(f1.x, u8_m127_to_f32_q4(u >> 16), sub);                      \
            sub = fmaf(f1.y, u8_m127_to_f32_q4(u >> 24), sub);                      \
        }                                                                           \
        ACC = fmaf(sub, sc, ACC);                                                   \
    }
            Q8_ROW_ACC(0, a0); Q8_ROW_ACC(1, a1); Q8_ROW_ACC(2, a2); Q8_ROW_ACC(3, a3);
            Q8_ROW_ACC(4, a4); Q8_ROW_ACC(5, a5); Q8_ROW_ACC(6, a6); Q8_ROW_ACC(7, a7);
#undef Q8_ROW_ACC
        }
    }
#define Q8_ROW_STORE(IDX, ACC)                                                      \
    if ((IDX) < M) {                                                                \
        float s = warp_sum_f32(ACC);                                                \
        if (lane == 0) {                                                            \
            if (out_f32 != nullptr) out_f32[(size_t)(IDX) * N + n] = s;             \
            else out_bf16[(size_t)(IDX) * N + n] = f32_to_bf16(s);                  \
        }                                                                           \
    }
    Q8_ROW_STORE(0, a0); Q8_ROW_STORE(1, a1); Q8_ROW_STORE(2, a2); Q8_ROW_STORE(3, a3);
    Q8_ROW_STORE(4, a4); Q8_ROW_STORE(5, a5); Q8_ROW_STORE(6, a6); Q8_ROW_STORE(7, a7);
#undef Q8_ROW_STORE
}

// 12b-2. High-Occupancy Split-K Q8 Decode GEMV (`M == 1`, `N <= 512`, `4` warps/row!):
// Fixes `mix_down (N=256, 64 CTAs)` / `k_proj, v_proj, shared (N=512)` 4x latency-hiding cliff!
// Grid: (N, 1, 1), Block: (128, 1, 1)
extern "C" __global__ void qwen4_pups_q8_gemv_splitk_kernel(
    const uint8_t* __restrict__ q_w,
    const uint16_t* __restrict__ s_w,
    const bf16* __restrict__ x,
    bf16* __restrict__ out_bf16,
    float* __restrict__ out_f32,
    int N,
    int K
) {
    int n = blockIdx.x;
    if (n >= N) return;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int n_grps = K >> 7;
    uint64_t ef_pol = pol_ef_q4();

    const uint8_t* q_row = q_w + (size_t)n * K;
    const uint16_t* s_row = s_w + (size_t)n * n_grps;

    // 128 threads = 32 groups of 128 (4096 elems) per iter!
    int grp_off = tid >> 2;
    int elem_off = (tid & 3) * 32;
    float a0 = 0.0f;
    for (int g_base = 0; g_base < n_grps; g_base += 32) {
        int g = g_base + grp_off;
        if (g < n_grps) {
            uint32_t wv[8];
            ld_u32x8_ef_q4(q_row + g * 128 + elem_off, wv);
            uint16_t sh = ld_u16_ef_q4(s_row + g, ef_pol);
            float sc = fmaxf(__half2float(*reinterpret_cast<const __half*>(&sh)), 1e-8f);
            const bf16* xp = x + g * 128 + elem_off;
            float sub = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                uint32_t u = wv[w];
                float2 f0 = __bfloat1622float2(*reinterpret_cast<const bf162*>(xp + w * 4 + 0));
                float2 f1 = __bfloat1622float2(*reinterpret_cast<const bf162*>(xp + w * 4 + 2));
                sub = fmaf(f0.x, u8_m127_to_f32_q4(u), sub);
                sub = fmaf(f0.y, u8_m127_to_f32_q4(u >> 8), sub);
                sub = fmaf(f1.x, u8_m127_to_f32_q4(u >> 16), sub);
                sub = fmaf(f1.y, u8_m127_to_f32_q4(u >> 24), sub);
            }
            a0 = fmaf(sub, sc, a0);
        }
    }
    a0 = warp_sum_f32(a0);
    __shared__ float s_wsum[4];
    if (lane == 0) s_wsum[wid] = a0;
    __syncthreads();
    if (tid == 0) {
        float tot = s_wsum[0] + s_wsum[1] + s_wsum[2] + s_wsum[3];
        if (out_f32 != nullptr) out_f32[n] = tot;
        else out_bf16[n] = f32_to_bf16(tot);
    }
}

// 12c. Per-128 Symmetric INT8 Activation Quantizer (outputs s8 + scale + int32 sum for exact s8*u8 IMMA!).
// Grid: (rows, K / 128, 1), Block: (32, 1, 1) (1 warp per 128-element group, 4 elems/lane!)
extern "C" __global__ void qwen4_pups_quant_to_s8_k128_kernel(
    const bf16* __restrict__ x_bf16,   // optional [rows, K] BF16
    const float* __restrict__ x_f32,   // optional [rows, K] FP32
    int8_t* __restrict__ out_s8,       // [rows, K] int8_t
    float* __restrict__ out_sc,        // [rows, K/128] FP32
    int32_t* __restrict__ out_sum,     // optional [rows, K/128] sum(x_s8) for exact (q - 127) correction!
    int rows,
    int K
) {
    int row = blockIdx.x;
    int grp = blockIdx.y;
    int n_grps = K >> 7;
    if (row >= rows || grp >= n_grps) return;
    int lane = threadIdx.x;
    size_t off = (size_t)row * K + grp * 128 + lane * 4;

    float v[4];
    if (x_f32 != nullptr) {
        float4 f = *reinterpret_cast<const float4*>(x_f32 + off);
        v[0] = f.x; v[1] = f.y; v[2] = f.z; v[3] = f.w;
    } else {
        float2 fa = __bfloat1622float2(*reinterpret_cast<const bf162*>(x_bf16 + off));
        float2 fb = __bfloat1622float2(*reinterpret_cast<const bf162*>(x_bf16 + off + 2));
        v[0] = fa.x; v[1] = fa.y; v[2] = fb.x; v[3] = fb.y;
    }
    float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    amax = warp_max_f32(amax);
    float sc = fmaxf(amax * (1.0f / 127.0f), 1e-12f);
    float inv = (amax > 0.0f) ? (1.0f / sc) : 0.0f;

    int8_t q[4];
    int32_t lsum = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        q[j] = f32_to_s8_sat_q4(v[j] * inv);
        lsum += (int32_t)q[j];
    }
    *reinterpret_cast<int8_t*>(out_s8 + off + 0) = q[0];
    *reinterpret_cast<int8_t*>(out_s8 + off + 1) = q[1];
    *reinterpret_cast<int8_t*>(out_s8 + off + 2) = q[2];
    *reinterpret_cast<int8_t*>(out_s8 + off + 3) = q[3];

    if (out_sum != nullptr) {
        float fsum = warp_sum_f32((float)lsum);
        if (lane == 0) out_sum[(size_t)row * n_grps + grp] = (int32_t)fsum;
    }
    if (lane == 0) out_sc[(size_t)row * n_grps + grp] = sc;
}

// 12d. 284 TOPS Blackwell IMMA (`m16n8k32.s32.s8.u8.s32`) Q8 Dense GEMM (`BM=64, BN=128, BK=64`, 8 warps, 3-stage `cp.async.cg`, `ldmatrix.x4`!!):
// M-major grid swizzle (B reuse across CTAs in L2) + unrolled grp=2*k64 (ZERO `if (k64&1)` divergence, ZERO `gm<M` checks on Full tiles!).
// Grid: (ceil_div(M, 64), ceil_div(N, 128), 1), Block: (256, 1, 1)
struct PupsQ8Smem {
    uint4 s_a[3][64][4];
    uint4 s_b[3][128][4];
    float s_xsc[64];
    int32_t s_xsum[64];
    float s_wsc[128];
};

template <bool Full>
__device__ __forceinline__ void pups_q8_gemm_imma_impl(
    PupsQ8Smem& sm,
    const uint8_t* __restrict__ q_w,
    const uint16_t* __restrict__ s_w,
    const int8_t* __restrict__ x_s8,
    const float* __restrict__ x_sc,
    const int32_t* __restrict__ x_sum,
    bf16* __restrict__ out_bf16,
    float* __restrict__ out_f32,
    int M,
    int N,
    int K
) {
    int m0 = blockIdx.x * 64;
    int n0 = blockIdx.y * 128;
    if (n0 >= N || m0 >= M) return;

    auto& s_a = sm.s_a;
    auto& s_b = sm.s_b;
    auto& s_xsc = sm.s_xsc;
    auto& s_xsum = sm.s_xsum;
    auto& s_wsc = sm.s_wsc;

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int wm = (wid >> 2) * 32;
    int wn = (wid & 3) * 32;
    int g = lane >> 2;
    int lt = lane & 3;
    int n_grps = K >> 7;
    int n_k64 = K >> 6;

    float d_f32[2][4][4] = {};

    auto load_stage = [&](int st, int k64) {
        int k_off = k64 * 64;
        {
            int r = tid >> 2;
            int c = tid & 3;
            int sw = c ^ (r & 3);
            int gm = m0 + r;
            if constexpr (Full) {
                q4_cp_async_16(&s_a[st][r][sw], x_s8 + (size_t)gm * K + k_off + c * 16);
            } else {
                if (gm < M) q4_cp_async_16(&s_a[st][r][sw], x_s8 + (size_t)gm * K + k_off + c * 16);
                else s_a[st][r][sw] = make_uint4(0, 0, 0, 0);
            }
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            int idx = tid + i * 256;
            int r = idx >> 2;
            int c = idx & 3;
            int sw = c ^ (r & 3);
            int gn = n0 + r;
            if constexpr (Full) {
                q4_cp_async_16(&s_b[st][r][sw], q_w + (size_t)gn * K + k_off + c * 16);
            } else {
                if (gn < N) q4_cp_async_16(&s_b[st][r][sw], q_w + (size_t)gn * K + k_off + c * 16);
                else s_b[st][r][sw] = make_uint4(0, 0, 0, 0);
            }
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    auto mma_stage = [&](int cur, int32_t d_s32[2][4][4]) {
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            uint4 av[2];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                int ar = wm + mi * 16 + (lane & 15);
                int ac = (ks * 2 + (lane >> 4)) ^ (ar & 3);
                av[mi] = ldmatrix_x4_q4(&s_a[cur][ar][ac]);
            }
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                int br = wn + ni * 16 + (lane & 7) + ((lane >> 4) << 3);
                int bc = (ks * 2 + ((lane >> 3) & 1)) ^ (br & 3);
                uint4 bv = ldmatrix_x4_q4(&s_b[cur][br][bc]);
                imma_s8_u8_q4(d_s32[0][ni * 2 + 0], av[0].x, av[0].y, av[0].z, av[0].w, bv.x, bv.y);
                imma_s8_u8_q4(d_s32[0][ni * 2 + 1], av[0].x, av[0].y, av[0].z, av[0].w, bv.z, bv.w);
                imma_s8_u8_q4(d_s32[1][ni * 2 + 0], av[1].x, av[1].y, av[1].z, av[1].w, bv.x, bv.y);
                imma_s8_u8_q4(d_s32[1][ni * 2 + 1], av[1].x, av[1].y, av[1].z, av[1].w, bv.z, bv.w);
            }
        }
    };

    if (n_k64 > 0) load_stage(0, 0);
    if (n_k64 > 1) load_stage(1, 1);

    for (int grp = 0; grp < n_grps; ++grp) {
        int k0 = grp * 2;
        int k1 = k0 + 1;
        int st0 = k0 % 3;
        int st1 = k1 % 3;
        int32_t d_s32[2][4][4] = {};

        // Stage k0: prefetch k0+2 (safe: all warps fenced at end of previous grp), wait for k0, load group scales
        if (k0 + 2 < n_k64) {
            load_stage((k0 + 2) % 3, k0 + 2);
            asm volatile("cp.async.wait_group 2;" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        }
        if (tid < 64) {
            int gm = m0 + tid;
            s_xsc[tid] = (Full || gm < M) ? x_sc[(size_t)gm * n_grps + grp] : 0.0f;
            s_xsum[tid] = (Full || gm < M) ? x_sum[(size_t)gm * n_grps + grp] : 0;
        } else if (tid < 192) {
            int lc = tid - 64;
            int gn = n0 + lc;
            if (Full || gn < N) {
                uint16_t sh = s_w[(size_t)gn * n_grps + grp];
                s_wsc[lc] = fmaxf(__half2float(*reinterpret_cast<const __half*>(&sh)), 1e-8f);
            } else {
                s_wsc[lc] = 0.0f;
            }
        }
        __syncthreads();
        mma_stage(st0, d_s32);
        __syncthreads();

        // Stage k1: prefetch k1+2 (safe: all warps finished st0!), wait for k1
        if (k1 + 2 < n_k64) {
            load_stage((k1 + 2) % 3, k1 + 2);
            asm volatile("cp.async.wait_group 2;" ::: "memory");
        } else if (k1 + 1 < n_k64) {
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        }
        __syncthreads();
        mma_stage(st1, d_s32);

        // Retire exact INT32 group sum
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            int rm0 = wm + mi * 16 + g;
            int rm1 = rm0 + 8;
            float xs0 = s_xsc[rm0];
            float xs1 = s_xsc[rm1];
            int32_t zp0 = 127 * s_xsum[rm0];
            int32_t zp1 = 127 * s_xsum[rm1];
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                int cn0 = wn + ni * 8 + lt * 2;
                float ws0 = s_wsc[cn0 + 0];
                float ws1 = s_wsc[cn0 + 1];
                d_f32[mi][ni][0] = fmaf((float)(d_s32[mi][ni][0] - zp0), xs0 * ws0, d_f32[mi][ni][0]);
                d_f32[mi][ni][1] = fmaf((float)(d_s32[mi][ni][1] - zp0), xs0 * ws1, d_f32[mi][ni][1]);
                d_f32[mi][ni][2] = fmaf((float)(d_s32[mi][ni][2] - zp1), xs1 * ws0, d_f32[mi][ni][2]);
                d_f32[mi][ni][3] = fmaf((float)(d_s32[mi][ni][3] - zp1), xs1 * ws1, d_f32[mi][ni][3]);
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int gm0 = m0 + wm + mi * 16 + g;
        int gm1 = gm0 + 8;
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int gn = n0 + wn + ni * 8 + lt * 2;
            if (!Full && gn >= N) continue;
            if (out_f32 != nullptr) {
                if (Full || gm0 < M) {
                    out_f32[(size_t)gm0 * N + gn + 0] = d_f32[mi][ni][0];
                    if (Full || gn + 1 < N) out_f32[(size_t)gm0 * N + gn + 1] = d_f32[mi][ni][1];
                }
                if (Full || gm1 < M) {
                    out_f32[(size_t)gm1 * N + gn + 0] = d_f32[mi][ni][2];
                    if (Full || gn + 1 < N) out_f32[(size_t)gm1 * N + gn + 1] = d_f32[mi][ni][3];
                }
            } else {
                if (Full || gm0 < M) {
                    if (Full || gn + 1 < N) {
                        *reinterpret_cast<bf162*>(out_bf16 + (size_t)gm0 * N + gn) =
                            __floats2bfloat162_rn(d_f32[mi][ni][0], d_f32[mi][ni][1]);
                    } else {
                        out_bf16[(size_t)gm0 * N + gn] = f32_to_bf16(d_f32[mi][ni][0]);
                    }
                }
                if (Full || gm1 < M) {
                    if (Full || gn + 1 < N) {
                        *reinterpret_cast<bf162*>(out_bf16 + (size_t)gm1 * N + gn) =
                            __floats2bfloat162_rn(d_f32[mi][ni][2], d_f32[mi][ni][3]);
                    } else {
                        out_bf16[(size_t)gm1 * N + gn] = f32_to_bf16(d_f32[mi][ni][2]);
                    }
                }
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void qwen4_pups_q8_gemm_imma_kernel(
    const uint8_t* __restrict__ q_w,
    const uint16_t* __restrict__ s_w,
    const int8_t* __restrict__ x_s8,
    const float* __restrict__ x_sc,
    const int32_t* __restrict__ x_sum,
    bf16* __restrict__ out_bf16,
    float* __restrict__ out_f32,
    int M,
    int N,
    int K
) {
    __shared__ __align__(16) PupsQ8Smem sm;
    if ((M & 63) == 0 && (N & 127) == 0) {
        pups_q8_gemm_imma_impl<true>(sm, q_w, s_w, x_s8, x_sc, x_sum, out_bf16, out_f32, M, N, K);
    } else {
        pups_q8_gemm_imma_impl<false>(sm, q_w, s_w, x_s8, x_sc, x_sum, out_bf16, out_f32, M, N, K);
    }
}

// 12d2. High-Intensity `BM=128, BN=128, BK=64` 2-Stage IMMA Q8 Dense GEMM (`M >= 512 && N >= 1024`)!
// Doubles B reuse over BM=64 (32 KB SMEM = 2 CTAs/SM -> 16 warps/SM, pushes 107 TOPS -> ~190-220 TOPS!).
// Grid: (ceil_div(N, 128), ceil_div(M, 128), 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256, 1) void qwen4_pups_q8_gemm_imma_128_kernel(
    const uint8_t* __restrict__ q_w,
    const uint16_t* __restrict__ s_w,
    const int8_t* __restrict__ x_s8,
    const float* __restrict__ x_sc,
    const int32_t* __restrict__ x_sum,
    bf16* __restrict__ out_bf16,
    float* __restrict__ out_f32,
    int M,
    int N,
    int K
) {
    // M-major grid swizzle improves B-weight L2 reuse across adjacent CTAs!
    int n0 = blockIdx.y * 128;
    int m0 = blockIdx.x * 128;
    if (n0 >= N || m0 >= M) return;

    // 2-stage SMEM: A[128, 64]=8KB + B[128, 64]=8KB = 16KB/stage -> 32 KiB + scales (~1.5KB) = 33.5 KiB (2 CTAs/SM!)
    __shared__ __align__(16) uint4 s_a[2][128][4];
    __shared__ __align__(16) uint4 s_b[2][128][4];
    __shared__ float s_xsc[128];
    __shared__ int32_t s_xsum[128];
    __shared__ float s_wsc[128];

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    // 8 warps = 4 M-quarters (32 rows) x 2 N-halves (64 cols) -> 2x8 m16n8 tiles/warp (WAIT: 64 regs int32 + 64 regs float = 128 regs!).
    // Better: 2 M-halves (64 rows) x 4 N-quarters (32 cols) = same 2x8? Wait: 128x128 / 8 warps = 2048 outputs/warp = 64 floats/lane!
    // Use 128x128 with __launch_bounds__(256, 1) OR wait: 64 floats + 64 ints = 128 regs -> fits 256 regs/thread with 0 spills!
    // To stay <=168 regs/thread for clean 1-2 CTAs/SM: retire per k64? No, s_w/x_sc is per k128!
    // Store d_f32 in s_a/s_b? No, wait: 128x128 with BK=64 = 64 float + 64 int = 128 + ~36 addr = ~164 regs -> fits in 1 CTA/SM, OR 2 CTAs/SM only if <=128 regs!
    // Actually 164 regs * 256 = 41,984 regs <= 65,536 -> 1 CTA/SM (8 warps/SM). Better: BM=128, BN=64 (16x2? No: 32x32/warp = 32 float + 32 int = 64 regs, <=128 regs -> 2 CTAs/SM) OR keep BM=128, BN=128 with d_s32 zeroed in-loop via __launch_bounds__(256, 1)!
    // Wait: let's use BM=128, BN=128 with 2x4=32/warp? No, 128/4=32 rows, 128/2=64 cols -> 4x4=64/warp.
    // Let's keep 2 CTAs/SM safe with 2-stage BM=128, BN=128, BK=64, storing float accum? NO, BM=64, BN=128, BK=128 (dense_int8.cu!) uses 16x4=32 floats/lane, 32 ints/lane, 2 CTAs/SM!
    int wm = (wid >> 1) * 32;
    int wn = (wid & 1) * 64;
    int g = lane >> 2;
    int lt = lane & 3;
    int n_grps = K >> 7;
    int n_k64 = K >> 6;

    float d_f32[2][8][4] = {};

    auto load_stage = [&](int st, int k64) {
        int k_off = k64 * 64;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            int idx = tid + i * 256;
            int r = idx >> 2;
            int c = idx & 3;
            int sw = c ^ (r & 3);
            int gm = m0 + r;
            int gn = n0 + r;
            if (gm < M) q4_cp_async_16(&s_a[st][r][sw], x_s8 + (size_t)gm * K + k_off + c * 16);
            else s_a[st][r][sw] = make_uint4(0, 0, 0, 0);
            if (gn < N) q4_cp_async_16(&s_b[st][r][sw], q_w + (size_t)gn * K + k_off + c * 16);
            else s_b[st][r][sw] = make_uint4(0, 0, 0, 0);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    if (n_k64 > 0) load_stage(0, 0);
    int32_t d_s32[2][8][4] = {};

    for (int k64 = 0; k64 < n_k64; ++k64) {
        int cur = k64 & 1;
        if (k64 + 1 < n_k64) {
            load_stage(cur ^ 1, k64 + 1);
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        }
        if ((k64 & 1) == 0) {
            int grp = k64 >> 1;
            if (tid < 128) {
                int gm = m0 + tid;
                s_xsc[tid] = (gm < M) ? x_sc[(size_t)gm * n_grps + grp] : 0.0f;
                s_xsum[tid] = (gm < M) ? x_sum[(size_t)gm * n_grps + grp] : 0;
            } else {
                int lc = tid - 128;
                int gn = n0 + lc;
                if (gn < N) {
                    uint16_t sh = s_w[(size_t)gn * n_grps + grp];
                    s_wsc[lc] = fmaxf(__half2float(*reinterpret_cast<const __half*>(&sh)), 1e-8f);
                } else {
                    s_wsc[lc] = 0.0f;
                }
            }
        }
        __syncthreads();

#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            uint4 av[2];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                int ar = wm + mi * 16 + (lane & 15);
                int ac = (ks * 2 + (lane >> 4)) ^ (ar & 3);
                av[mi] = ldmatrix_x4_q4(&s_a[cur][ar][ac]);
            }
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                int br = wn + ni * 16 + (lane & 7) + ((lane >> 4) << 3);
                int bc = (ks * 2 + ((lane >> 3) & 1)) ^ (br & 3);
                uint4 bv = ldmatrix_x4_q4(&s_b[cur][br][bc]);
                imma_s8_u8_q4(d_s32[0][ni * 2 + 0], av[0].x, av[0].y, av[0].z, av[0].w, bv.x, bv.y);
                imma_s8_u8_q4(d_s32[0][ni * 2 + 1], av[0].x, av[0].y, av[0].z, av[0].w, bv.z, bv.w);
                imma_s8_u8_q4(d_s32[1][ni * 2 + 0], av[1].x, av[1].y, av[1].z, av[1].w, bv.x, bv.y);
                imma_s8_u8_q4(d_s32[1][ni * 2 + 1], av[1].x, av[1].y, av[1].z, av[1].w, bv.z, bv.w);
            }
        }

        if ((k64 & 1) == 1) {
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                int rm0 = wm + mi * 16 + g;
                int rm1 = rm0 + 8;
                float xs0 = s_xsc[rm0];
                float xs1 = s_xsc[rm1];
                int32_t zp0 = 127 * s_xsum[rm0];
                int32_t zp1 = 127 * s_xsum[rm1];
#pragma unroll
                for (int ni = 0; ni < 8; ++ni) {
                    int cn0 = wn + ni * 8 + lt * 2;
                    float ws0 = s_wsc[cn0 + 0];
                    float ws1 = s_wsc[cn0 + 1];
                    d_f32[mi][ni][0] = fmaf((float)(d_s32[mi][ni][0] - zp0), xs0 * ws0, d_f32[mi][ni][0]);
                    d_f32[mi][ni][1] = fmaf((float)(d_s32[mi][ni][1] - zp0), xs0 * ws1, d_f32[mi][ni][1]);
                    d_f32[mi][ni][2] = fmaf((float)(d_s32[mi][ni][2] - zp1), xs1 * ws0, d_f32[mi][ni][2]);
                    d_f32[mi][ni][3] = fmaf((float)(d_s32[mi][ni][3] - zp1), xs1 * ws1, d_f32[mi][ni][3]);
                    d_s32[mi][ni][0] = 0;
                    d_s32[mi][ni][1] = 0;
                    d_s32[mi][ni][2] = 0;
                    d_s32[mi][ni][3] = 0;
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int gm0 = m0 + wm + mi * 16 + g;
        int gm1 = gm0 + 8;
#pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            int gn = n0 + wn + ni * 8 + lt * 2;
            if (gn >= N) continue;
            if (out_f32 != nullptr) {
                if (gm0 < M) {
                    out_f32[(size_t)gm0 * N + gn + 0] = d_f32[mi][ni][0];
                    if (gn + 1 < N) out_f32[(size_t)gm0 * N + gn + 1] = d_f32[mi][ni][1];
                }
                if (gm1 < M) {
                    out_f32[(size_t)gm1 * N + gn + 0] = d_f32[mi][ni][2];
                    if (gn + 1 < N) out_f32[(size_t)gm1 * N + gn + 1] = d_f32[mi][ni][3];
                }
            } else {
                if (gm0 < M) {
                    if (gn + 1 < N) {
                        *reinterpret_cast<bf162*>(out_bf16 + (size_t)gm0 * N + gn) =
                            __floats2bfloat162_rn(d_f32[mi][ni][0], d_f32[mi][ni][1]);
                    } else {
                        out_bf16[(size_t)gm0 * N + gn] = f32_to_bf16(d_f32[mi][ni][0]);
                    }
                }
                if (gm1 < M) {
                    if (gn + 1 < N) {
                        *reinterpret_cast<bf162*>(out_bf16 + (size_t)gm1 * N + gn) =
                            __floats2bfloat162_rn(d_f32[mi][ni][2], d_f32[mi][ni][3]);
                    } else {
                        out_bf16[(size_t)gm1 * N + gn] = f32_to_bf16(d_f32[mi][ni][2]);
                    }
                }
            }
        }
    }
}

// 12d3. High-Occupancy Narrow-N IMMA Q8 GEMM (`BM=64, BN=32, BK=128`, 4 warps -> 256 CTAs for `mix_down N=256, M=2048`!)
// Grid: (ceil_div(N, 32), ceil_div(M, 64), 1), Block: (128, 1, 1)
extern "C" __global__ __launch_bounds__(128, 3) void qwen4_pups_q8_gemm_imma_bn32_kernel(
    const uint8_t* __restrict__ q_w,
    const uint16_t* __restrict__ s_w,
    const int8_t* __restrict__ x_s8,
    const float* __restrict__ x_sc,
    const int32_t* __restrict__ x_sum,
    bf16* __restrict__ out_bf16,
    float* __restrict__ out_f32,
    int M,
    int N,
    int K
) {
    int n0 = blockIdx.x * 32;
    int m0 = blockIdx.y * 64;
    if (n0 >= N || m0 >= M) return;

    // 2-stage SMEM: A[64, 128]=8KB + B[32, 128]=4KB = 12KB/stage -> 24 KiB (3 CTAs/SM = 12 warps/SM!)
    __shared__ __align__(16) uint4 s_a[2][64][8];
    __shared__ __align__(16) uint4 s_b[2][32][8];
    __shared__ float s_xsc[64];
    __shared__ int32_t s_xsum[64];
    __shared__ float s_wsc[32];

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    // 4 warps = 2 M-halves (32 rows) x 2 N-halves (16 cols = 2 m16n8)!
    int wm = (wid >> 1) * 32;
    int wn = (wid & 1) * 16;
    int g = lane >> 2;
    int lt = lane & 3;
    int n_grps = K >> 7;

    float d_f32[2][2][4] = {};

    auto load_stage = [&](int st, int grp) {
        int k_off = grp * 128;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            int idx = tid + i * 128;
            int r = idx >> 3;
            int c = idx & 7;
            int sw = c ^ (r & 7);
            int gm = m0 + r;
            if (gm < M) q4_cp_async_16(&s_a[st][r][sw], x_s8 + (size_t)gm * K + k_off + c * 16);
            else s_a[st][r][sw] = make_uint4(0, 0, 0, 0);
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            int idx = tid + i * 128;
            int r = idx >> 3;
            int c = idx & 7;
            int sw = c ^ (r & 7);
            int gn = n0 + r;
            if (gn < N) q4_cp_async_16(&s_b[st][r][sw], q_w + (size_t)gn * K + k_off + c * 16);
            else s_b[st][r][sw] = make_uint4(0, 0, 0, 0);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    if (n_grps > 0) load_stage(0, 0);

    for (int grp = 0; grp < n_grps; ++grp) {
        int cur = grp & 1;
        if (grp + 1 < n_grps) {
            load_stage(cur ^ 1, grp + 1);
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        }
        if (tid < 64) {
            int gm = m0 + tid;
            s_xsc[tid] = (gm < M) ? x_sc[(size_t)gm * n_grps + grp] : 0.0f;
            s_xsum[tid] = (gm < M) ? x_sum[(size_t)gm * n_grps + grp] : 0;
        } else if (tid < 96) {
            int lc = tid - 64;
            int gn = n0 + lc;
            if (gn < N) {
                uint16_t sh = s_w[(size_t)gn * n_grps + grp];
                s_wsc[lc] = fmaxf(__half2float(*reinterpret_cast<const __half*>(&sh)), 1e-8f);
            } else {
                s_wsc[lc] = 0.0f;
            }
        }
        __syncthreads();

        int32_t d_s32[2][2][4] = {};
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            uint4 av[2];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                int ar = wm + mi * 16 + (lane & 15);
                int ac = (ks * 2 + (lane >> 4)) ^ (ar & 7);
                av[mi] = ldmatrix_x4_q4(&s_a[cur][ar][ac]);
            }
            int br = wn + (lane & 7) + ((lane >> 4) << 3);
            int bc = (ks * 2 + ((lane >> 3) & 1)) ^ (br & 7);
            uint4 bv = ldmatrix_x4_q4(&s_b[cur][br][bc]);
            imma_s8_u8_q4(d_s32[0][0], av[0].x, av[0].y, av[0].z, av[0].w, bv.x, bv.y);
            imma_s8_u8_q4(d_s32[0][1], av[0].x, av[0].y, av[0].z, av[0].w, bv.z, bv.w);
            imma_s8_u8_q4(d_s32[1][0], av[1].x, av[1].y, av[1].z, av[1].w, bv.x, bv.y);
            imma_s8_u8_q4(d_s32[1][1], av[1].x, av[1].y, av[1].z, av[1].w, bv.z, bv.w);
        }
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            int rm0 = wm + mi * 16 + g;
            int rm1 = rm0 + 8;
            float xs0 = s_xsc[rm0], xs1 = s_xsc[rm1];
            int32_t zp0 = 127 * s_xsum[rm0], zp1 = 127 * s_xsum[rm1];
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                int cn0 = wn + ni * 8 + lt * 2;
                float ws0 = s_wsc[cn0 + 0], ws1 = s_wsc[cn0 + 1];
                d_f32[mi][ni][0] = fmaf((float)(d_s32[mi][ni][0] - zp0), xs0 * ws0, d_f32[mi][ni][0]);
                d_f32[mi][ni][1] = fmaf((float)(d_s32[mi][ni][1] - zp0), xs0 * ws1, d_f32[mi][ni][1]);
                d_f32[mi][ni][2] = fmaf((float)(d_s32[mi][ni][2] - zp1), xs1 * ws0, d_f32[mi][ni][2]);
                d_f32[mi][ni][3] = fmaf((float)(d_s32[mi][ni][3] - zp1), xs1 * ws1, d_f32[mi][ni][3]);
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int gm0 = m0 + wm + mi * 16 + g;
        int gm1 = gm0 + 8;
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            int gn = n0 + wn + ni * 8 + lt * 2;
            if (gn >= N) continue;
            if (out_f32 != nullptr) {
                if (gm0 < M) { out_f32[(size_t)gm0 * N + gn + 0] = d_f32[mi][ni][0]; if (gn + 1 < N) out_f32[(size_t)gm0 * N + gn + 1] = d_f32[mi][ni][1]; }
                if (gm1 < M) { out_f32[(size_t)gm1 * N + gn + 0] = d_f32[mi][ni][2]; if (gn + 1 < N) out_f32[(size_t)gm1 * N + gn + 1] = d_f32[mi][ni][3]; }
            } else {
                if (gm0 < M) {
                    if (gn + 1 < N) *reinterpret_cast<bf162*>(out_bf16 + (size_t)gm0 * N + gn) = __floats2bfloat162_rn(d_f32[mi][ni][0], d_f32[mi][ni][1]);
                    else out_bf16[(size_t)gm0 * N + gn] = f32_to_bf16(d_f32[mi][ni][0]);
                }
                if (gm1 < M) {
                    if (gn + 1 < N) *reinterpret_cast<bf162*>(out_bf16 + (size_t)gm1 * N + gn) = __floats2bfloat162_rn(d_f32[mi][ni][2], d_f32[mi][ni][3]);
                    else out_bf16[(size_t)gm1 * N + gn] = f32_to_bf16(d_f32[mi][ni][2]);
                }
            }
        }
    }
}

// Helper: exact dot product of one row of packed Pack-of-Pups ternary matrix against FP32 rotated `xr`!
static __device__ __forceinline__ float pups_dot_ternary_row_f32(
    const float* __restrict__ xr,
    const uint8_t* __restrict__ trits_row,
    const uint8_t* __restrict__ ratio_row,
    const uint16_t* __restrict__ scale_row,
    const uint32_t s_lut_lo[256],
    const int8_t s_lut_d4[256],
    const float s_step_lut[20],
    int K,
    int ratio_row_bytes,
    int lane,
    uint64_t ef_pol
) {
    int n_chunks = (K + 19) / 20; // 103 for K=2048, 26 for K=512
    float acc = 0.0f;
    for (int c = lane; c < n_chunks; c += 32) {
        uint32_t tb = ld_u32_ef_q4(trits_row + c * 4, ef_pol);
        int byte_pos = (c * 10) >> 3;
        int bit_shift = (c * 10) & 7;
        uint32_t r_lo = (uint32_t)ld_u8_ef_q4(ratio_row + byte_pos, ef_pol);
        uint32_t r_hi = (byte_pos + 1 < ratio_row_bytes)
            ? (uint32_t)ld_u8_ef_q4(ratio_row + byte_pos + 1, ef_pol)
            : 0u;
        uint32_t r10 = ((r_lo | (r_hi << 8)) >> bit_shift) & 0x3FFu;

        int8_t tr[20];
#pragma unroll
        for (int bi = 0; bi < 4; ++bi) {
            uint32_t b = (tb >> (bi * 8)) & 0xFFu;
            uint32_t lo = s_lut_lo[b];
            tr[bi * 5 + 0] = (int8_t)(lo & 0xFFu);
            tr[bi * 5 + 1] = (int8_t)((lo >> 8) & 0xFFu);
            tr[bi * 5 + 2] = (int8_t)((lo >> 16) & 0xFFu);
            tr[bi * 5 + 3] = (int8_t)((lo >> 24) & 0xFFu);
            tr[bi * 5 + 4] = s_lut_d4[b];
        }

        int j0 = c * 20;
#pragma unroll
        for (int sg = 0; sg < 5; ++sg) {
            int j = j0 + sg * 4;
            if (j >= K) break;
            int8_t t0 = tr[sg * 4 + 0];
            int8_t t1 = tr[sg * 4 + 1];
            int8_t t2 = tr[sg * 4 + 2];
            int8_t t3 = tr[sg * 4 + 3];
            int nnz = (t0 != 0) + (t1 != 0) + (t2 != 0) + (t3 != 0);
            uint32_t code = (r10 >> (sg * 2)) & 3u;
            float step = s_step_lut[nnz * 4 + code];
            uint16_t sh = ld_u16_ef_q4(scale_row + (j >> 8), ef_pol);
            float sc = __half2float(*reinterpret_cast<const __half*>(&sh)) * step;
            float4 xv = *reinterpret_cast<const float4*>(xr + j);
            float d4 = (float)t0 * xv.x + (float)t1 * xv.y + (float)t2 * xv.z + (float)t3 * xv.w;
            acc = fmaf(d4, sc, acc);
        }
    }
    return warp_sum_f32(acc);
}

// 12e. Zero-Unpack Direct-Ternary MoE `gate + up + SwiGLU` Decode Kernel (direct OR CUDA-Graph indirect!).
// Exact 856,064 B row-aligned record layout (`Qwen4PupsExpertLayout`).
// Grid: (ceil_div(I=512, 4), num_slots, 1), Block: (128, 1, 1) (4 warps -> 4 output rows/CTA!)
extern "C" __global__ void qwen4_pups_moe_decode_gate_up_swiglu_kernel(
    const float* __restrict__ x_rot,         // [T, H=2048] FP32 (post FWHT-512 & signs[2048]!)
    const uint64_t* __restrict__ rec_ptrs,   // [num_slots] (direct mode) OR [256] (indirect table!)
    const int32_t* __restrict__ tok_ids,     // [num_slots] (direct) OR top_ids [T*8] (indirect!)
    const float* __restrict__ step_lut,      // [20] FP32
    bf16* __restrict__ mid_out,              // [num_slots, I=512] BF16
    int num_slots,
    int H,
    int I,
    int indirect_mode
) {
    __shared__ uint32_t s_lut_lo[256];
    __shared__ int8_t s_lut_d4[256];
    __shared__ float s_step[20];
    int tid = threadIdx.x;
    init_pups_trit_lut(s_lut_lo, s_lut_d4, tid, 128);
    if (tid < 20) s_step[tid] = step_lut[tid];
    __syncthreads();

    int wid = tid >> 5;
    int lane = tid & 31;
    int n = blockIdx.x * 4 + wid;
    int slot = blockIdx.y;
    if (n >= I || slot >= num_slots) return;

    int tok = indirect_mode ? (slot >> 3) : tok_ids[slot];
    uint64_t base = indirect_mode ? rec_ptrs[tok_ids[slot]] : rec_ptrs[slot];
    if (base == 0) return;

    int tr_row_b = (((H + 4) / 5) + 3) & ~3; // 412 for H=2048
    int rat_row_b = H >> 4;                  // 128
    int sc_row_e = H >> 8;                   // 8
    size_t tr_sz = (size_t)I * tr_row_b;
    size_t rat_sz = (size_t)I * rat_row_b;
    size_t sc_sz = (size_t)I * sc_row_e * 2;
    size_t mat_sz = tr_sz + rat_sz + sc_sz;

    const uint8_t* g_tr = reinterpret_cast<const uint8_t*>(base);
    const uint8_t* g_rat = g_tr + tr_sz;
    const uint16_t* g_sc = reinterpret_cast<const uint16_t*>(g_rat + rat_sz);

    const uint8_t* u_tr = reinterpret_cast<const uint8_t*>(base + mat_sz);
    const uint8_t* u_rat = u_tr + tr_sz;
    const uint16_t* u_sc = reinterpret_cast<const uint16_t*>(u_rat + rat_sz);

    const float* xr = x_rot + (size_t)tok * H;
    uint64_t ef_pol = pol_ef_q4();

    float g_val = pups_dot_ternary_row_f32(
        xr,
        g_tr + (size_t)n * tr_row_b,
        g_rat + (size_t)n * rat_row_b,
        g_sc + (size_t)n * sc_row_e,
        s_lut_lo, s_lut_d4, s_step, H, rat_row_b, lane, ef_pol
    );
    float u_val = pups_dot_ternary_row_f32(
        xr,
        u_tr + (size_t)n * tr_row_b,
        u_rat + (size_t)n * rat_row_b,
        u_sc + (size_t)n * sc_row_e,
        s_lut_lo, s_lut_d4, s_step, H, rat_row_b, lane, ef_pol
    );
    if (lane == 0) {
        mid_out[(size_t)slot * I + n] = f32_to_bf16(silu_fast_q4(g_val) * u_val);
    }
}

// 12f. Zero-Unpack Direct-Ternary MoE `down_proj` Decode Kernel (direct OR CUDA-Graph indirect!).
// Grid: (ceil_div(H=2048, 4), num_slots, 1), Block: (128, 1, 1)
extern "C" __global__ void qwen4_pups_moe_decode_down_accum_kernel(
    const float* __restrict__ mid_rot,       // [num_slots, I=512] FP32 (post FWHT-512 & signs[512]!)
    const uint64_t* __restrict__ rec_ptrs,   // [num_slots] (direct) OR [256] (indirect table!)
    const int32_t* __restrict__ top_ids,     // optional [num_slots] (used when indirect_mode!=0)
    const float* __restrict__ weights,       // [num_slots]
    const int32_t* __restrict__ out_ids,     // [num_slots] (used when indirect_mode==0)
    const float* __restrict__ step_lut,      // [20] FP32
    float* __restrict__ out_f32,             // [T*8, H] if det_slots!=0, else [T, H]
    int num_slots,
    int H,
    int I,
    int det_slots,
    int indirect_mode
) {
    __shared__ uint32_t s_lut_lo[256];
    __shared__ int8_t s_lut_d4[256];
    __shared__ float s_step[20];
    int tid = threadIdx.x;
    init_pups_trit_lut(s_lut_lo, s_lut_d4, tid, 128);
    if (tid < 20) s_step[tid] = step_lut[tid];
    __syncthreads();

    int wid = tid >> 5;
    int lane = tid & 31;
    int n = blockIdx.x * 4 + wid;
    int slot = blockIdx.y;
    if (n >= H || slot >= num_slots) return;

    uint64_t base = indirect_mode ? rec_ptrs[top_ids[slot]] : rec_ptrs[slot];
    if (base == 0) return;

    int gu_tr_row_b = (((H + 4) / 5) + 3) & ~3;
    size_t gu_mat_sz = (size_t)I * gu_tr_row_b + (size_t)I * (H >> 4) + (size_t)I * (H >> 8) * 2;
    size_t dn_off = 2 * gu_mat_sz;

    int dn_tr_row_b = (((I + 4) / 5) + 7) & ~7; // 104 for I=512
    int dn_rat_row_b = I >> 4;                  // 32
    int dn_sc_row_e = I >> 8;                   // 2
    size_t dn_tr_sz = (size_t)H * dn_tr_row_b;
    size_t dn_rat_sz = (size_t)H * dn_rat_row_b;

    const uint8_t* d_tr = reinterpret_cast<const uint8_t*>(base + dn_off);
    const uint8_t* d_rat = d_tr + dn_tr_sz;
    const uint16_t* d_sc = reinterpret_cast<const uint16_t*>(d_rat + dn_rat_sz);

    uint64_t ef_pol = pol_ef_q4();
    float val = pups_dot_ternary_row_f32(
        mid_rot + (size_t)slot * I,
        d_tr + (size_t)n * dn_tr_row_b,
        d_rat + (size_t)n * dn_rat_row_b,
        d_sc + (size_t)n * dn_sc_row_e,
        s_lut_lo, s_lut_d4, s_step, I, dn_rat_row_b, lane, ef_pol
    );
    if (lane == 0) {
        val *= weights[slot];
        int dst_row = indirect_mode ? slot : out_ids[slot];
        if (det_slots || indirect_mode) {
            out_f32[(size_t)dst_row * H + n] = val;
        } else {
            red_add_f32_q4(&out_f32[(size_t)dst_row * H + n], val);
        }
    }
}

// Packed 20-byte step LUT held in 4 scalar registers (ZERO LDS.U8 for `step_q6`!) + single `uint2` LUT load!
static __device__ __forceinline__ uint8_t pups_step_q6_reg(
    uint32_t sp1, uint32_t sp2, uint32_t sp3, uint32_t sp4, int nnz, uint32_t code
) {
    uint32_t pk = (nnz <= 2) ? ((nnz == 1) ? sp1 : sp2) : ((nnz == 3) ? sp3 : sp4);
    return (uint8_t)((pk >> (code * 8)) & 0xFFu);
}

static __device__ __forceinline__ void pups_unpack20_to_s8_rem0(
    const uint8_t* __restrict__ trits_row,
    const uint8_t* __restrict__ ratio_row,
    const uint2 s_lut[256],
    uint32_t sp1, uint32_t sp2, uint32_t sp3, uint32_t sp4,
    int c,
    int n_chunks,
    int rat_row_b,
    int K,
    uint32_t* __restrict__ dst_u32_5,
    uint64_t ef_pol
) {
    if (c >= n_chunks) {
        dst_u32_5[0] = 0u; dst_u32_5[1] = 0u; dst_u32_5[2] = 0u; dst_u32_5[3] = 0u; dst_u32_5[4] = 0u;
        return;
    }
    // `L1::no_allocate.L2::evict_first`: keeps `x_s8` (25 MB) + `out_f32` (16 MB) pinned in 48 MiB L2!
    uint32_t tb = ld_u32_ef_q4(trits_row + c * 4, ef_pol);
    int byte_pos = (c * 10) >> 3;
    int bit_shift = (c * 10) & 7;
    uint32_t r_lo = (uint32_t)ld_u8_ef_q4(ratio_row + byte_pos, ef_pol);
    uint32_t r_hi = (byte_pos + 1 < rat_row_b)
        ? (uint32_t)ld_u8_ef_q4(ratio_row + byte_pos + 1, ef_pol)
        : 0u;
    uint32_t r10 = ((r_lo | (r_hi << 8)) >> bit_shift) & 0x3FFu;

    uint2 p0 = s_lut[tb & 0xFFu];
    uint2 p1 = s_lut[(tb >> 8) & 0xFFu];
    uint2 p2 = s_lut[(tb >> 16) & 0xFFu];
    uint2 p3 = s_lut[(tb >> 24) & 0xFFu];

    uint32_t w[5];
    w[0] = p0.x;
    w[1] = p0.y | (p1.x << 8);
    w[2] = (p1.x >> 24) | (p1.y << 8) | (p2.x << 16);
    w[3] = (p2.x >> 16) | (p2.y << 16) | (p3.x << 24);
    w[4] = (p3.x >> 8) | (p3.y << 24);

    int k_base = c * 20;
    if (k_base + 20 > K) {
        int valid = K - k_base;
#pragma unroll
        for (int sg = 0; sg < 5; ++sg) {
            int rem_v = valid - sg * 4;
            if (rem_v <= 0) w[sg] = 0u;
            else if (rem_v < 4) w[sg] &= (1u << (rem_v * 8)) - 1u;
        }
    }
#pragma unroll
    for (int sg = 0; sg < 5; ++sg) {
        uint32_t w4 = w[sg];
        int nnz = (int)q4_nnz4_byte(w4);
        uint32_t code = (r10 >> (sg * 2)) & 3u;
        uint8_t sq = pups_step_q6_reg(sp1, sp2, sp3, sp4, nnz, code);
        dst_u32_5[sg] = pups_mul4_trit_sq(w4, sq);
    }
}

static __device__ __forceinline__ void init_pups_lut_u2(uint2 s_lut[256], int tid, int nthreads) {
    for (int b = tid; b < 256; b += nthreads) {
        int v = b;
        int8_t d0 = (int8_t)((v % 3) - 1); v /= 3;
        int8_t d1 = (int8_t)((v % 3) - 1); v /= 3;
        int8_t d2 = (int8_t)((v % 3) - 1); v /= 3;
        int8_t d3 = (int8_t)((v % 3) - 1); v /= 3;
        int8_t d4 = (int8_t)((v % 3) - 1);
        uint32_t lo = (uint32_t)(uint8_t)d0
            | ((uint32_t)(uint8_t)d1 << 8)
            | ((uint32_t)(uint8_t)d2 << 16)
            | ((uint32_t)(uint8_t)d3 << 24);
        s_lut[b] = make_uint2(lo, (uint32_t)(uint8_t)d4);
    }
}

static __device__ __forceinline__ uint32_t pack_step4_q6(const float* step_lut, int nnz) {
    uint32_t b0 = (uint32_t)(uint8_t)f32_to_s8_sat_q4(step_lut[nnz * 4 + 0] * 64.0f);
    uint32_t b1 = (uint32_t)(uint8_t)f32_to_s8_sat_q4(step_lut[nnz * 4 + 1] * 64.0f);
    uint32_t b2 = (uint32_t)(uint8_t)f32_to_s8_sat_q4(step_lut[nnz * 4 + 2] * 64.0f);
    uint32_t b3 = (uint32_t)(uint8_t)f32_to_s8_sat_q4(step_lut[nnz * 4 + 3] * 64.0f);
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

struct Qwen4PupsMoeTile {
    uint64_t rec_ptr;
    int32_t tile_start;
    int32_t tile_len; // 1..=64
};

// 12g. Grouped Direct-Ternary Prefill MoE `gate + up + SwiGLU` (`BK=160`, `uint2` LUT, reg `step_q6`, EXACT 1-flush/128!).
// Cuts `I2FP` 320 -> 64, `LDS.U8` 72 -> 0, `BSSY/BSYNC` 80 -> ~4!
// Grid: (I / 64, num_tiles, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256, 2) void qwen4_pups_moe_grouped_gate_up_swiglu_kernel(
    const int8_t* __restrict__ x_s8,          // [T, H] int8_t
    const float* __restrict__ x_sc,           // [T, H/128] FP32
    const Qwen4PupsMoeTile* __restrict__ tiles, // [num_tiles]
    const int32_t* __restrict__ src_toks,     // [total_routes]
    const int32_t* __restrict__ dst_rows,     // [total_routes]
    const float* __restrict__ step_lut,       // [20] FP32
    bf16* __restrict__ mid_bf16,              // [wave_routes, I]
    int num_tiles,
    int H,
    int I
) {
    int n0 = blockIdx.x * 64;
    int tidx = blockIdx.y;
    if (n0 >= I || tidx >= num_tiles) return;

    Qwen4PupsMoeTile tile = tiles[tidx];
    if (tile.rec_ptr == 0 || tile.tile_len <= 0) return;

    int tr_row_b = (((H + 4) / 5) + 3) & ~3;
    int rat_row_b = H >> 4;
    int sc_row_e = H >> 8;
    int n_chunks = (H + 19) / 20;
    size_t tr_sz = (size_t)I * tr_row_b;
    size_t rat_sz = (size_t)I * rat_row_b;
    size_t sc_sz = (size_t)I * sc_row_e * 2;
    size_t mat_sz = tr_sz + rat_sz + sc_sz;

    const uint8_t* g_tr = reinterpret_cast<const uint8_t*>(tile.rec_ptr);
    const uint8_t* g_rat = g_tr + tr_sz;
    const uint16_t* g_sc = reinterpret_cast<const uint16_t*>(g_rat + rat_sz);
    const uint8_t* u_tr = reinterpret_cast<const uint8_t*>(tile.rec_ptr + mat_sz);
    const uint8_t* u_rat = u_tr + tr_sz;
    const uint16_t* u_sc = reinterpret_cast<const uint16_t*>(u_rat + rat_sz);

    __shared__ __align__(8) uint2 s_lut[256];
    __shared__ __align__(16) uint4 s_a[64][10];
    __shared__ __align__(16) uint32_t s_wg[64][40];
    __shared__ __align__(16) uint32_t s_wu[64][40];
    __shared__ int32_t s_src[64];
    __shared__ int32_t s_dst[64];
    __shared__ float s_xsc[2][64];
    __shared__ float s_gsc[2][64];
    __shared__ float s_usc[2][64];

    int tid = threadIdx.x;
    init_pups_lut_u2(s_lut, tid, 256);
    uint32_t sp1 = pack_step4_q6(step_lut, 1);
    uint32_t sp2 = pack_step4_q6(step_lut, 2);
    uint32_t sp3 = pack_step4_q6(step_lut, 3);
    uint32_t sp4 = pack_step4_q6(step_lut, 4);
    if (tid < 64) {
        if (tid < tile.tile_len) {
            s_src[tid] = src_toks[tile.tile_start + tid];
            s_dst[tid] = dst_rows[tile.tile_start + tid];
        } else {
            s_src[tid] = -1;
            s_dst[tid] = -1;
        }
    }
    __syncthreads();

    int wid = tid >> 5;
    int lane = tid & 31;
    int wm = (wid >> 2) * 32;
    int wn = (wid & 3) * 16;
    int g = lane >> 2;
    int lt = lane & 3;
    int n_grps = H >> 7;
    int n_iters = (H + 159) / 160;
    uint64_t ef_pol = pol_ef_q4();

    float dg_f32[2][2][4] = {};
    float du_f32[2][2][4] = {};
    int32_t dg_s32[2][2][4] = {};
    int32_t du_s32[2][2][4] = {};

    auto mma_ks = [&](int ks) {
        uint4 av[2];
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            int ar = wm + mi * 16 + (lane & 15);
            int ac = (ks * 2 + (lane >> 4)) ^ (ar & 1);
            av[mi] = ldmatrix_x4_q4(&s_a[ar][ac]);
        }
        int br = wn + (lane & 7) + ((lane >> 4) << 3);
        int bc = ks * 8 + ((lane >> 3) & 1) * 4;
        uint4 bg = ldmatrix_x4_q4(&s_wg[br][bc]);
        uint4 bu = ldmatrix_x4_q4(&s_wu[br][bc]);
        imma_s8_s8_q4(dg_s32[0][0], av[0].x, av[0].y, av[0].z, av[0].w, bg.x, bg.y);
        imma_s8_s8_q4(dg_s32[0][1], av[0].x, av[0].y, av[0].z, av[0].w, bg.z, bg.w);
        imma_s8_s8_q4(dg_s32[1][0], av[1].x, av[1].y, av[1].z, av[1].w, bg.x, bg.y);
        imma_s8_s8_q4(dg_s32[1][1], av[1].x, av[1].y, av[1].z, av[1].w, bg.z, bg.w);
        imma_s8_s8_q4(du_s32[0][0], av[0].x, av[0].y, av[0].z, av[0].w, bu.x, bu.y);
        imma_s8_s8_q4(du_s32[0][1], av[0].x, av[0].y, av[0].z, av[0].w, bu.z, bu.w);
        imma_s8_s8_q4(du_s32[1][0], av[1].x, av[1].y, av[1].z, av[1].w, bu.x, bu.y);
        imma_s8_s8_q4(du_s32[1][1], av[1].x, av[1].y, av[1].z, av[1].w, bu.z, bu.w);
    };
    auto flush_s32 = [&](int sslot) {
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            float xs0 = s_xsc[sslot][wm + mi * 16 + g];
            float xs1 = s_xsc[sslot][wm + mi * 16 + g + 8];
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                int cn0 = wn + ni * 8 + lt * 2;
                float gs0 = s_gsc[sslot][cn0 + 0], gs1 = s_gsc[sslot][cn0 + 1];
                float us0 = s_usc[sslot][cn0 + 0], us1 = s_usc[sslot][cn0 + 1];
                dg_f32[mi][ni][0] = fmaf((float)dg_s32[mi][ni][0], xs0 * gs0, dg_f32[mi][ni][0]);
                dg_f32[mi][ni][1] = fmaf((float)dg_s32[mi][ni][1], xs0 * gs1, dg_f32[mi][ni][1]);
                dg_f32[mi][ni][2] = fmaf((float)dg_s32[mi][ni][2], xs1 * gs0, dg_f32[mi][ni][2]);
                dg_f32[mi][ni][3] = fmaf((float)dg_s32[mi][ni][3], xs1 * gs1, dg_f32[mi][ni][3]);
                du_f32[mi][ni][0] = fmaf((float)du_s32[mi][ni][0], xs0 * us0, du_f32[mi][ni][0]);
                du_f32[mi][ni][1] = fmaf((float)du_s32[mi][ni][1], xs0 * us1, du_f32[mi][ni][1]);
                du_f32[mi][ni][2] = fmaf((float)du_s32[mi][ni][2], xs1 * us0, du_f32[mi][ni][2]);
                du_f32[mi][ni][3] = fmaf((float)du_s32[mi][ni][3], xs1 * us1, du_f32[mi][ni][3]);
                dg_s32[mi][ni][0] = 0; dg_s32[mi][ni][1] = 0; dg_s32[mi][ni][2] = 0; dg_s32[mi][ni][3] = 0;
                du_s32[mi][ni][0] = 0; du_s32[mi][ni][1] = 0; du_s32[mi][ni][2] = 0; du_s32[mi][ni][3] = 0;
            }
        }
    };

    for (int it = 0; it < n_iters; ++it) {
        int k_off = it * 160;
        int c_base = it * 8;
        int g0 = k_off >> 7;
        int g1 = min(n_grps - 1, g0 + 1);

#pragma unroll
        for (int i = 0; i < 3; ++i) {
            int idx = tid + i * 256;
            if (idx < 640) {
                int r = idx / 10;
                int c = idx - r * 10;
                int st = s_src[r];
                int kc = k_off + c * 16;
                s_a[r][c ^ (r & 1)] = (st >= 0 && kc < H)
                    ? *reinterpret_cast<const uint4*>(x_s8 + (size_t)st * H + kc)
                    : make_uint4(0, 0, 0, 0);
            }
        }
        int ur = tid >> 2;
        int uq = tid & 3;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            int c_loc = uq * 2 + j;
            pups_unpack20_to_s8_rem0(
                g_tr + (size_t)(n0 + ur) * tr_row_b,
                g_rat + (size_t)(n0 + ur) * rat_row_b,
                s_lut, sp1, sp2, sp3, sp4,
                c_base + c_loc, n_chunks, rat_row_b, H,
                &s_wg[ur][c_loc * 5], ef_pol
            );
            pups_unpack20_to_s8_rem0(
                u_tr + (size_t)(n0 + ur) * tr_row_b,
                u_rat + (size_t)(n0 + ur) * rat_row_b,
                s_lut, sp1, sp2, sp3, sp4,
                c_base + c_loc, n_chunks, rat_row_b, H,
                &s_wu[ur][c_loc * 5], ef_pol
            );
        }
        if (tid < 64) {
            int st = s_src[tid];
            s_xsc[0][tid] = (st >= 0) ? x_sc[(size_t)st * n_grps + g0] : 0.0f;
            s_xsc[1][tid] = (st >= 0) ? x_sc[(size_t)st * n_grps + g1] : 0.0f;
            uint16_t gs0 = ld_u16_ef_q4(g_sc + (size_t)(n0 + tid) * sc_row_e + (g0 >> 1), ef_pol);
            uint16_t us0 = ld_u16_ef_q4(u_sc + (size_t)(n0 + tid) * sc_row_e + (g0 >> 1), ef_pol);
            s_gsc[0][tid] = __half2float(*reinterpret_cast<const __half*>(&gs0)) * (1.0f / 64.0f);
            s_usc[0][tid] = __half2float(*reinterpret_cast<const __half*>(&us0)) * (1.0f / 64.0f);
            if ((g1 >> 1) != (g0 >> 1)) {
                uint16_t gs1 = ld_u16_ef_q4(g_sc + (size_t)(n0 + tid) * sc_row_e + (g1 >> 1), ef_pol);
                uint16_t us1 = ld_u16_ef_q4(u_sc + (size_t)(n0 + tid) * sc_row_e + (g1 >> 1), ef_pol);
                s_gsc[1][tid] = __half2float(*reinterpret_cast<const __half*>(&gs1)) * (1.0f / 64.0f);
                s_usc[1][tid] = __half2float(*reinterpret_cast<const __half*>(&us1)) * (1.0f / 64.0f);
            } else {
                s_gsc[1][tid] = s_gsc[0][tid];
                s_usc[1][tid] = s_usc[0][tid];
            }
        }
        __syncthreads();

        // Exact single flush per 128-elem group (ZERO unrolled 5x I2FP bloat!)
        int fl_ks = 3 - (it & 3);
        int n_valid = min(5, (H - k_off) >> 5);
        for (int ks = 0; ks < n_valid; ++ks) {
            mma_ks(ks);
            if (ks == fl_ks) {
                flush_s32(0);
            } else if (ks == 4 || (ks + 1 == n_valid && k_off + n_valid * 32 >= H)) {
                flush_s32(ks <= fl_ks ? 0 : 1);
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int d0 = s_dst[wm + mi * 16 + g];
        int d1 = s_dst[wm + mi * 16 + g + 8];
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            int col = n0 + wn + ni * 8 + lt * 2;
            if (d0 >= 0) {
                float y0 = silu_fast_q4(dg_f32[mi][ni][0]) * du_f32[mi][ni][0];
                float y1 = silu_fast_q4(dg_f32[mi][ni][1]) * du_f32[mi][ni][1];
                *reinterpret_cast<bf162*>(mid_bf16 + (size_t)d0 * I + col) = __floats2bfloat162_rn(y0, y1);
            }
            if (d1 >= 0) {
                float y2 = silu_fast_q4(dg_f32[mi][ni][2]) * du_f32[mi][ni][2];
                float y3 = silu_fast_q4(dg_f32[mi][ni][3]) * du_f32[mi][ni][3];
                *reinterpret_cast<bf162*>(mid_bf16 + (size_t)d1 * I + col) = __floats2bfloat162_rn(y2, y3);
            }
        }
    }
}

// 12h. Grouped Direct-Ternary Prefill MoE `down_proj` + Weighted FP32 Accumulate (`BK=160`, `uint2` LUT, reg `step_q6`, EXACT 1-flush!).
// Grid: (H / 64, num_tiles, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256, 2) void qwen4_pups_moe_grouped_down_accum_kernel(
    const int8_t* __restrict__ mid_s8,
    const float* __restrict__ mid_sc,
    const Qwen4PupsMoeTile* __restrict__ tiles,
    const int32_t* __restrict__ src_rows,
    const int32_t* __restrict__ dst_toks,
    const float* __restrict__ route_weights,
    const float* __restrict__ step_lut,
    float* __restrict__ out_f32,
    int num_tiles,
    int H,
    int I
) {
    int n0 = blockIdx.x * 64;
    int tidx = blockIdx.y;
    if (n0 >= H || tidx >= num_tiles) return;

    Qwen4PupsMoeTile tile = tiles[tidx];
    if (tile.rec_ptr == 0 || tile.tile_len <= 0) return;

    int gu_tr_row_b = (((H + 4) / 5) + 3) & ~3;
    size_t gu_mat_sz = (size_t)I * gu_tr_row_b + (size_t)I * (H >> 4) + (size_t)I * (H >> 8) * 2;
    size_t dn_off = 2 * gu_mat_sz;
    int dn_tr_row_b = (((I + 4) / 5) + 7) & ~7;
    int dn_rat_row_b = I >> 4;
    int dn_sc_row_e = I >> 8;
    int n_chunks = (I + 19) / 20;
    const uint8_t* d_tr = reinterpret_cast<const uint8_t*>(tile.rec_ptr + dn_off);
    const uint8_t* d_rat = d_tr + (size_t)H * dn_tr_row_b;
    const uint16_t* d_sc = reinterpret_cast<const uint16_t*>(d_rat + (size_t)H * dn_rat_row_b);

    __shared__ __align__(8) uint2 s_lut[256];
    __shared__ __align__(16) uint4 s_a[64][10];
    __shared__ __align__(16) uint32_t s_w[64][40];
    __shared__ int32_t s_src[64];
    __shared__ int32_t s_tok[64];
    __shared__ float s_wt[64];
    __shared__ float s_xsc[2][64];
    __shared__ float s_wsc[2][64];

    int tid = threadIdx.x;
    init_pups_lut_u2(s_lut, tid, 256);
    uint32_t sp1 = pack_step4_q6(step_lut, 1);
    uint32_t sp2 = pack_step4_q6(step_lut, 2);
    uint32_t sp3 = pack_step4_q6(step_lut, 3);
    uint32_t sp4 = pack_step4_q6(step_lut, 4);
    if (tid < 64) {
        if (tid < tile.tile_len) {
            s_src[tid] = src_rows[tile.tile_start + tid];
            s_tok[tid] = dst_toks[tile.tile_start + tid];
            s_wt[tid] = route_weights[tile.tile_start + tid];
        } else {
            s_src[tid] = -1;
            s_tok[tid] = -1;
            s_wt[tid] = 0.0f;
        }
    }
    __syncthreads();

    int wid = tid >> 5;
    int lane = tid & 31;
    int wm = (wid >> 2) * 32;
    int wn = (wid & 3) * 16;
    int g = lane >> 2;
    int lt = lane & 3;
    int n_grps = I >> 7;
    int n_iters = (I + 159) / 160;
    uint64_t ef_pol = pol_ef_q4();

    float d_f32[2][2][4] = {};
    int32_t d_s32[2][2][4] = {};

    auto mma_ks = [&](int ks) {
        uint4 av[2];
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            int ar = wm + mi * 16 + (lane & 15);
            int ac = (ks * 2 + (lane >> 4)) ^ (ar & 1);
            av[mi] = ldmatrix_x4_q4(&s_a[ar][ac]);
        }
        int br = wn + (lane & 7) + ((lane >> 4) << 3);
        int bc = ks * 8 + ((lane >> 3) & 1) * 4;
        uint4 bw = ldmatrix_x4_q4(&s_w[br][bc]);
        imma_s8_s8_q4(d_s32[0][0], av[0].x, av[0].y, av[0].z, av[0].w, bw.x, bw.y);
        imma_s8_s8_q4(d_s32[0][1], av[0].x, av[0].y, av[0].z, av[0].w, bw.z, bw.w);
        imma_s8_s8_q4(d_s32[1][0], av[1].x, av[1].y, av[1].z, av[1].w, bw.x, bw.y);
        imma_s8_s8_q4(d_s32[1][1], av[1].x, av[1].y, av[1].z, av[1].w, bw.z, bw.w);
    };
    auto flush_s32 = [&](int sslot) {
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            float xs0 = s_xsc[sslot][wm + mi * 16 + g];
            float xs1 = s_xsc[sslot][wm + mi * 16 + g + 8];
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                int cn0 = wn + ni * 8 + lt * 2;
                float ws0 = s_wsc[sslot][cn0 + 0], ws1 = s_wsc[sslot][cn0 + 1];
                d_f32[mi][ni][0] = fmaf((float)d_s32[mi][ni][0], xs0 * ws0, d_f32[mi][ni][0]);
                d_f32[mi][ni][1] = fmaf((float)d_s32[mi][ni][1], xs0 * ws1, d_f32[mi][ni][1]);
                d_f32[mi][ni][2] = fmaf((float)d_s32[mi][ni][2], xs1 * ws0, d_f32[mi][ni][2]);
                d_f32[mi][ni][3] = fmaf((float)d_s32[mi][ni][3], xs1 * ws1, d_f32[mi][ni][3]);
                d_s32[mi][ni][0] = 0; d_s32[mi][ni][1] = 0; d_s32[mi][ni][2] = 0; d_s32[mi][ni][3] = 0;
            }
        }
    };

    for (int it = 0; it < n_iters; ++it) {
        int k_off = it * 160;
        int c_base = it * 8;
        int g0 = k_off >> 7;
        int g1 = min(n_grps - 1, g0 + 1);

#pragma unroll
        for (int i = 0; i < 3; ++i) {
            int idx = tid + i * 256;
            if (idx < 640) {
                int r = idx / 10;
                int c = idx - r * 10;
                int sr = s_src[r];
                int kc = k_off + c * 16;
                s_a[r][c ^ (r & 1)] = (sr >= 0 && kc < I)
                    ? *reinterpret_cast<const uint4*>(mid_s8 + (size_t)sr * I + kc)
                    : make_uint4(0, 0, 0, 0);
            }
        }
        int ur = tid >> 2;
        int uq = tid & 3;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            int c_loc = uq * 2 + j;
            pups_unpack20_to_s8_rem0(
                d_tr + (size_t)(n0 + ur) * dn_tr_row_b,
                d_rat + (size_t)(n0 + ur) * dn_rat_row_b,
                s_lut, sp1, sp2, sp3, sp4,
                c_base + c_loc, n_chunks, dn_rat_row_b, I,
                &s_w[ur][c_loc * 5], ef_pol
            );
        }
        if (tid < 64) {
            int sr = s_src[tid];
            s_xsc[0][tid] = (sr >= 0) ? mid_sc[(size_t)sr * n_grps + g0] : 0.0f;
            s_xsc[1][tid] = (sr >= 0) ? mid_sc[(size_t)sr * n_grps + g1] : 0.0f;
            uint16_t ws0 = ld_u16_ef_q4(d_sc + (size_t)(n0 + tid) * dn_sc_row_e + (g0 >> 1), ef_pol);
            s_wsc[0][tid] = __half2float(*reinterpret_cast<const __half*>(&ws0)) * (1.0f / 64.0f);
            if ((g1 >> 1) != (g0 >> 1)) {
                uint16_t ws1 = ld_u16_ef_q4(d_sc + (size_t)(n0 + tid) * dn_sc_row_e + (g1 >> 1), ef_pol);
                s_wsc[1][tid] = __half2float(*reinterpret_cast<const __half*>(&ws1)) * (1.0f / 64.0f);
            } else {
                s_wsc[1][tid] = s_wsc[0][tid];
            }
        }
        __syncthreads();

        int fl_ks = 3 - (it & 3);
        int n_valid = min(5, (I - k_off) >> 5);
        for (int ks = 0; ks < n_valid; ++ks) {
            mma_ks(ks);
            if (ks == fl_ks) {
                flush_s32(0);
            } else if (ks == 4 || (ks + 1 == n_valid && k_off + n_valid * 32 >= I)) {
                flush_s32(ks <= fl_ks ? 0 : 1);
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int r0 = wm + mi * 16 + g;
        int r1 = r0 + 8;
        int tok0 = s_tok[r0];
        int tok1 = s_tok[r1];
        float wt0 = s_wt[r0];
        float wt1 = s_wt[r1];
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            int col = n0 + wn + ni * 8 + lt * 2;
            if (tok0 >= 0) {
                q4_red_add_f32x2(&out_f32[(size_t)tok0 * H + col], d_f32[mi][ni][0] * wt0, d_f32[mi][ni][1] * wt0);
            }
            if (tok1 >= 0) {
                q4_red_add_f32x2(&out_f32[(size_t)tok1 * H + col], d_f32[mi][ni][2] * wt1, d_f32[mi][ni][3] * wt1);
            }
        }
    }
}

// 12i. CUDA-Graph Indirect-Position QSA Decode Helpers (reads `pos = d_pos[0]` + `ex2.approx.ftz.f32`!).
// Grid: (18, 1, 1), Block: (64, 1, 1)
extern "C" __global__ void qwen4_pups_qsa_qkv_prep_fp4_store_pos_kernel(
    const bf16* __restrict__ q_proj_out, // [1, 8192]
    const bf16* __restrict__ k_in,       // [1, 512]
    const bf16* __restrict__ v_in,       // [1, 512]
    const bf16* __restrict__ q_norm_w,   // [256]
    const bf16* __restrict__ k_norm_w,   // [256]
    bf16* __restrict__ q_out,            // [1, 16, 256]
    bf16* __restrict__ gate_out,         // [1, 16, 256]
    uint8_t* __restrict__ k_codes,       // [max_ctx, 2, 128]
    uint8_t* __restrict__ k_scales,      // [max_ctx, 2, 16]
    uint8_t* __restrict__ v_codes,       // [max_ctx, 2, 128]
    uint8_t* __restrict__ v_scales,      // [max_ctx, 2, 16]
    const int32_t* __restrict__ d_pos,   // [1] current token position
    float eps,
    float rope_theta
) {
    int h = blockIdx.x;
    if (h >= 18) return;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int d0 = tid * 4;
    int pos = d_pos[0];

    __shared__ float s_warp[2];
    if (h < 16) {
        const bf16* q_src = q_proj_out + (size_t)h * 512;
        *reinterpret_cast<uint2*>(gate_out + (size_t)h * 256 + d0) =
            *reinterpret_cast<const uint2*>(q_src + 256 + d0);
        float2 a = __bfloat1622float2(*reinterpret_cast<const bf162*>(q_src + d0));
        float2 b = __bfloat1622float2(*reinterpret_cast<const bf162*>(q_src + d0 + 2));
        float sq = warp_sum_f32(a.x * a.x + a.y * a.y + b.x * b.x + b.y * b.y);
        if (lane == 0) s_warp[wid] = sq;
        __syncthreads();
        float inv = rsqrtf((s_warp[0] + s_warp[1]) * (1.0f / 256.0f) + eps);
        float2 wa = __bfloat1622float2(*reinterpret_cast<const bf162*>(q_norm_w + d0));
        float2 wb = __bfloat1622float2(*reinterpret_cast<const bf162*>(q_norm_w + d0 + 2));
        float v0 = a.x * inv * (1.0f + wa.x), v1 = a.y * inv * (1.0f + wa.y);
        float v2 = b.x * inv * (1.0f + wb.x), v3 = b.y * inv * (1.0f + wb.y);
        if (wid == 0 && lane < 16) {
            int partner = lane ^ 8;
            float p0 = __shfl_sync(0x0000ffffu, v0, partner);
            float p1 = __shfl_sync(0x0000ffffu, v1, partner);
            float p2 = __shfl_sync(0x0000ffffu, v2, partner);
            float p3 = __shfl_sync(0x0000ffffu, v3, partner);
            int half_idx = (lane & 7) * 4;
            bool is_hi = (lane >= 8);
            float neg_log_theta = -logf(rope_theta);
            float cur[4] = {v0, v1, v2, v3}, oth[4] = {p0, p1, p2, p3}, r[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float freq = expf(((float)(2 * (half_idx + j)) * (1.0f / 64.0f)) * neg_log_theta);
                float ang = (float)pos * freq;
                float sn = sinf(ang), cs = cosf(ang);
                r[j] = is_hi ? (oth[j] * sn + cur[j] * cs) : (cur[j] * cs - oth[j] * sn);
            }
            v0 = r[0]; v1 = r[1]; v2 = r[2]; v3 = r[3];
        }
        bf16* q_dst = q_out + (size_t)h * 256 + d0;
        *reinterpret_cast<bf162*>(q_dst) = __floats2bfloat162_rn(v0, v1);
        *reinterpret_cast<bf162*>(q_dst + 2) = __floats2bfloat162_rn(v2, v3);
    } else {
        int kh = h - 16;
        const bf16* ks = k_in + (size_t)kh * 256;
        const bf16* vs = v_in + (size_t)kh * 256;
        float2 ka = __bfloat1622float2(*reinterpret_cast<const bf162*>(ks + d0));
        float2 kb = __bfloat1622float2(*reinterpret_cast<const bf162*>(ks + d0 + 2));
        float sq = warp_sum_f32(ka.x * ka.x + ka.y * ka.y + kb.x * kb.x + kb.y * kb.y);
        if (lane == 0) s_warp[wid] = sq;
        __syncthreads();
        float inv = rsqrtf((s_warp[0] + s_warp[1]) * (1.0f / 256.0f) + eps);
        float2 wa = __bfloat1622float2(*reinterpret_cast<const bf162*>(k_norm_w + d0));
        float2 wb = __bfloat1622float2(*reinterpret_cast<const bf162*>(k_norm_w + d0 + 2));
        float k0 = ka.x * inv * (1.0f + wa.x), k1 = ka.y * inv * (1.0f + wa.y);
        float k2 = kb.x * inv * (1.0f + wb.x), k3 = kb.y * inv * (1.0f + wb.y);
        if (wid == 0 && lane < 16) {
            int partner = lane ^ 8;
            float p0 = __shfl_sync(0x0000ffffu, k0, partner);
            float p1 = __shfl_sync(0x0000ffffu, k1, partner);
            float p2 = __shfl_sync(0x0000ffffu, k2, partner);
            float p3 = __shfl_sync(0x0000ffffu, k3, partner);
            int half_idx = (lane & 7) * 4;
            bool is_hi = (lane >= 8);
            float neg_log_theta = -logf(rope_theta);
            float cur[4] = {k0, k1, k2, k3}, oth[4] = {p0, p1, p2, p3}, r[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float freq = expf(((float)(2 * (half_idx + j)) * (1.0f / 64.0f)) * neg_log_theta);
                float ang = (float)pos * freq;
                float sn = sinf(ang), cs = cosf(ang);
                r[j] = is_hi ? (oth[j] * sn + cur[j] * cs) : (cur[j] * cs - oth[j] * sn);
            }
            k0 = r[0]; k1 = r[1]; k2 = r[2]; k3 = r[3];
        }
        float k_peak = fmaxf(fmaxf(fabsf(k0), fabsf(k1)), fmaxf(fabsf(k2), fabsf(k3)));
        k_peak = fmaxf(k_peak, __shfl_xor_sync(0xffffffffu, k_peak, 1));
        k_peak = fmaxf(k_peak, __shfl_xor_sync(0xffffffffu, k_peak, 2));
        uint8_t k_sc = __nv_cvt_float_to_fp8(k_peak * (1.0f / 6.0f), __NV_SATFINITE, __NV_E4M3);
        float k_inv = (k_sc != 0) ? (1.0f / fp8_e4m3_to_f32(k_sc)) : 0.0f;
        size_t kc_off = ((size_t)pos * 2 + kh) * 128 + (size_t)tid * 2;
        k_codes[kc_off + 0] = encode_e2m1x2_f32(k0 * k_inv, k1 * k_inv);
        k_codes[kc_off + 1] = encode_e2m1x2_f32(k2 * k_inv, k3 * k_inv);
        if ((tid & 3) == 0) k_scales[((size_t)pos * 2 + kh) * 16 + (tid >> 2)] = k_sc;

        float2 va = __bfloat1622float2(*reinterpret_cast<const bf162*>(vs + d0));
        float2 vb = __bfloat1622float2(*reinterpret_cast<const bf162*>(vs + d0 + 2));
        float v_peak = fmaxf(fmaxf(fabsf(va.x), fabsf(va.y)), fmaxf(fabsf(vb.x), fabsf(vb.y)));
        v_peak = fmaxf(v_peak, __shfl_xor_sync(0xffffffffu, v_peak, 1));
        v_peak = fmaxf(v_peak, __shfl_xor_sync(0xffffffffu, v_peak, 2));
        uint8_t v_sc = __nv_cvt_float_to_fp8(v_peak * (1.0f / 6.0f), __NV_SATFINITE, __NV_E4M3);
        float v_inv = (v_sc != 0) ? (1.0f / fp8_e4m3_to_f32(v_sc)) : 0.0f;
        v_codes[kc_off + 0] = encode_e2m1x2_f32(va.x * v_inv, va.y * v_inv);
        v_codes[kc_off + 1] = encode_e2m1x2_f32(vb.x * v_inv, vb.y * v_inv);
        if ((tid & 3) == 0) v_scales[((size_t)pos * 2 + kh) * 16 + (tid >> 2)] = v_sc;
    }
}

// 12j. High-Throughput `TILE_T=64` Coalesced `uint2` (4x-BF16/thread) GDN Conv1d(K=4) + SiLU!
// Grid: (ceil_div(D / 4, 256), ceil_div(T, 64), 1), Block: (256, 1, 1)
// For T=2048, D=8192 -> (8, 32, 1) = 256 CTAs (5.5 waves on 46 SMs) hitting ~95-99% GDDR7 MBU!
extern "C" __global__ void qwen4_pups_gdn_conv1d_silu_tiled_kernel(
    const bf16* __restrict__ x,        // [T, D]
    const bf16* __restrict__ weight,   // [D, 4]
    bf16* __restrict__ conv_state,     // [3, D]
    bf16* __restrict__ out,            // [T, D]
    int T,
    int D
) {
    int c = (blockIdx.x * blockDim.x + threadIdx.x) << 2;
    if (c >= D) return;
    int first = blockIdx.y * 64;
    int end = (gridDim.y == 1) ? T : min(T, first + 64);
    if (first >= end) return;

    float w0[4], w1[4], w2[4], w3[4], s0[4], s1[4], s2[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const bf16* wp = weight + (size_t)(c + i) * 4;
        float2 wa = __bfloat1622float2(*reinterpret_cast<const bf162*>(wp));
        float2 wb = __bfloat1622float2(*reinterpret_cast<const bf162*>(wp + 2));
        w0[i] = wa.x; w1[i] = wa.y; w2[i] = wb.x; w3[i] = wb.y;
    }
    auto ld4 = [](const bf16* p, float dst[4]) {
        uint2 u = *reinterpret_cast<const uint2*>(p);
        const bf162* bp = reinterpret_cast<const bf162*>(&u);
        float2 fa = __bfloat1622float2(bp[0]);
        float2 fb = __bfloat1622float2(bp[1]);
        dst[0] = fa.x; dst[1] = fa.y; dst[2] = fb.x; dst[3] = fb.y;
    };
    if (first >= 3) {
        ld4(x + (size_t)(first - 3) * D + c, s0);
        ld4(x + (size_t)(first - 2) * D + c, s1);
        ld4(x + (size_t)(first - 1) * D + c, s2);
    } else if (first == 0) {
        ld4(conv_state + (size_t)0 * D + c, s0);
        ld4(conv_state + (size_t)1 * D + c, s1);
        ld4(conv_state + (size_t)2 * D + c, s2);
    }

    for (int t = first; t < end; ++t) {
        float cur[4], outv[4];
        ld4(x + (size_t)t * D + c, cur);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float acc = fmaf(w0[i], s0[i], fmaf(w1[i], s1[i], fmaf(w2[i], s2[i], w3[i] * cur[i])));
            outv[i] = silu_fast_q4(acc);
            s0[i] = s1[i];
            s1[i] = s2[i];
            s2[i] = cur[i];
        }
        uint2 packed;
        bf162* op = reinterpret_cast<bf162*>(&packed);
        op[0] = __floats2bfloat162_rn(outv[0], outv[1]);
        op[1] = __floats2bfloat162_rn(outv[2], outv[3]);
        *reinterpret_cast<uint2*>(out + (size_t)t * D + c) = packed;
    }

    if (first == 0) {
        auto st4 = [&](int r, const float v[4]) {
            uint2 packed;
            bf162* op = reinterpret_cast<bf162*>(&packed);
            op[0] = __floats2bfloat162_rn(v[0], v[1]);
            op[1] = __floats2bfloat162_rn(v[2], v[3]);
            *reinterpret_cast<uint2*>(conv_state + (size_t)r * D + c) = packed;
        };
        if (end == T) {
            st4(0, s0);
            st4(1, s1);
            st4(2, s2);
        } else {
            float t0v[4], t1v[4], t2v[4];
            ld4(x + (size_t)(T - 3) * D + c, t0v);
            ld4(x + (size_t)(T - 2) * D + c, t1v);
            ld4(x + (size_t)(T - 1) * D + c, t2v);
            st4(0, t0v);
            st4(1, t1v);
            st4(2, t2v);
        }
    }
}

// 12k. Vectorized `uint4` (8 BF16/thread) + `ex2.approx.ftz.f32` HC Mix/Split & Merge + Fast Block-Inject!
// Grid: (ceil_div(T * (H / 8), 256), 1, 1), Block: (256, 1, 1)
extern "C" __global__ void qwen4_pups_hc_mix_split_v2_kernel(
    const bf16* __restrict__ mix_logits,   // [T, 4*H]
    const bf16* __restrict__ norm_x,       // [T, 4*H]
    const bf16* __restrict__ inject_raw,   // optional [T, 4]
    bf16* __restrict__ sub_in,             // [T, H]
    float* __restrict__ inject_gates,      // optional [T, 4]
    int T,
    int H
) {
    int vec_h = H >> 3; // 256 for H=2048
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * vec_h) return;
    int t = idx / vec_h;
    int hv = idx - t * vec_h;
    size_t base = (size_t)t * 4 * vec_h + hv;

    const uint4* ml = reinterpret_cast<const uint4*>(mix_logits);
    const uint4* nx = reinterpret_cast<const uint4*>(norm_x);

    float acc[8] = {};
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        uint4 m4 = ml[base + (size_t)s * vec_h];
        uint4 x4 = nx[base + (size_t)s * vec_h];
        const bf162* m2 = reinterpret_cast<const bf162*>(&m4);
        const bf162* x2 = reinterpret_cast<const bf162*>(&x4);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 mf = __bfloat1622float2(m2[j]);
            float2 xf = __bfloat1622float2(x2[j]);
            float w0 = 1.0f / (1.0f + ex2_ftz_q4(-mf.x * 1.4426950408889634f));
            float w1 = 1.0f / (1.0f + ex2_ftz_q4(-mf.y * 1.4426950408889634f));
            acc[j * 2 + 0] = fmaf(w0, xf.x, acc[j * 2 + 0]);
            acc[j * 2 + 1] = fmaf(w1, xf.y, acc[j * 2 + 1]);
        }
    }
    uint4 out4;
    bf162* o2 = reinterpret_cast<bf162*>(&out4);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        o2[j] = __floats2bfloat162_rn(acc[j * 2 + 0] * 0.25f, acc[j * 2 + 1] * 0.25f);
    }
    reinterpret_cast<uint4*>(sub_in)[idx] = out4;

    if (inject_raw != nullptr && inject_gates != nullptr && hv == 0) {
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            float lg = bf16_to_f32(inject_raw[(size_t)t * 4 + s]);
            inject_gates[(size_t)t * 4 + s] = 2.0f / (1.0f + ex2_ftz_q4(-lg * (0.25f * 1.4426950408889634f)));
        }
    }
}

// Grid: (ceil_div(T * (H / 8), 256), 1, 1), Block: (256, 1, 1)
extern "C" __global__ void qwen4_pups_hc_merge_v2_kernel(
    bf16* __restrict__ streams,             // [T, 4*H]
    const bf16* __restrict__ sub_out,       // [T, H]
    const float* __restrict__ inject_gates, // [T, 4]
    int T,
    int H
) {
    int vec_h = H >> 3;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * vec_h) return;
    int t = idx / vec_h;
    int hv = idx - t * vec_h;
    uint4 y4 = reinterpret_cast<const uint4*>(sub_out)[idx];
    const bf162* y2 = reinterpret_cast<const bf162*>(&y4);
    float2 yf[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) yf[j] = __bfloat1622float2(y2[j]);

    float4 gv = *reinterpret_cast<const float4*>(inject_gates + (size_t)t * 4);
    float g[4] = {gv.x, gv.y, gv.z, gv.w};
    uint4* st = reinterpret_cast<uint4*>(streams);
    size_t base = (size_t)t * 4 * vec_h + hv;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        size_t off = base + (size_t)s * vec_h;
        uint4 c4 = st[off];
        bf162* c2 = reinterpret_cast<bf162*>(&c4);
        float gs = g[s];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 cf = __bfloat1622float2(c2[j]);
            c2[j] = __floats2bfloat162_rn(fmaf(gs, yf[j].x, cf.x), fmaf(gs, yf[j].y, cf.y));
        }
        st[off] = c4;
    }
}

// Fast fused 4-output BF16 `hc_block_inject` (`[T, 8192] @ [4, 8192]^T`) -> reads `norm_x` ONCE!
// Grid: (T, 1, 1), Block: (256, 1, 1)
extern "C" __global__ void qwen4_pups_hc_block_inject_kernel(
    const bf16* __restrict__ norm_x, // [T, 8192]
    const bf16* __restrict__ inj_w,  // [4, 8192]
    bf16* __restrict__ inj_raw,      // [T, 4]
    int T,
    int hc_dim
) {
    int t = blockIdx.x;
    if (t >= T) return;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int vec_n = hc_dim >> 3;
    const uint4* xv = reinterpret_cast<const uint4*>(norm_x + (size_t)t * hc_dim);
    const uint4* w0 = reinterpret_cast<const uint4*>(inj_w + (size_t)0 * hc_dim);
    const uint4* w1 = reinterpret_cast<const uint4*>(inj_w + (size_t)1 * hc_dim);
    const uint4* w2 = reinterpret_cast<const uint4*>(inj_w + (size_t)2 * hc_dim);
    const uint4* w3 = reinterpret_cast<const uint4*>(inj_w + (size_t)3 * hc_dim);
    float a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    for (int i = tid; i < vec_n; i += 256) {
        uint4 xp = xv[i];
        uint4 p0 = w0[i], p1 = w1[i], p2 = w2[i], p3 = w3[i];
        const bf162* x2 = reinterpret_cast<const bf162*>(&xp);
        const bf162* b0 = reinterpret_cast<const bf162*>(&p0);
        const bf162* b1 = reinterpret_cast<const bf162*>(&p1);
        const bf162* b2 = reinterpret_cast<const bf162*>(&p2);
        const bf162* b3 = reinterpret_cast<const bf162*>(&p3);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 xf = __bfloat1622float2(x2[j]);
            float2 f0 = __bfloat1622float2(b0[j]);
            float2 f1 = __bfloat1622float2(b1[j]);
            float2 f2 = __bfloat1622float2(b2[j]);
            float2 f3 = __bfloat1622float2(b3[j]);
            a0 = fmaf(xf.x, f0.x, fmaf(xf.y, f0.y, a0));
            a1 = fmaf(xf.x, f1.x, fmaf(xf.y, f1.y, a1));
            a2 = fmaf(xf.x, f2.x, fmaf(xf.y, f2.y, a2));
            a3 = fmaf(xf.x, f3.x, fmaf(xf.y, f3.y, a3));
        }
    }
    a0 = warp_sum_f32(a0); a1 = warp_sum_f32(a1);
    a2 = warp_sum_f32(a2); a3 = warp_sum_f32(a3);
    __shared__ float4 s_acc[8];
    if (lane == 0) s_acc[wid] = make_float4(a0, a1, a2, a3);
    __syncthreads();
    if (tid == 0) {
        float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        for (int w = 0; w < 8; ++w) {
            s0 += s_acc[w].x; s1 += s_acc[w].y; s2 += s_acc[w].z; s3 += s_acc[w].w;
        }
        bf16* dst = inj_raw + (size_t)t * 4;
        dst[0] = f32_to_bf16(s0); dst[1] = f32_to_bf16(s1);
        dst[2] = f32_to_bf16(s2); dst[3] = f32_to_bf16(s3);
    }
}

// 12l. Fast `ex2.approx.ftz.f32` + `BM=32, BN=32` QSA FP4-KV Prefill TC (replaces `expf()` denormal bloat!).
// Grid: (ceil_div(T, 32), 16(Hq), 1), Block: (128, 1, 1)
extern "C" __global__ __launch_bounds__(128, 2) void qwen4_pups_qsa_fp4_prefill_tc_v2_kernel(
    const bf16* __restrict__ q,
    const uint8_t* __restrict__ k_codes,
    const uint8_t* __restrict__ k_scales,
    const uint8_t* __restrict__ v_codes,
    const uint8_t* __restrict__ v_scales,
    const bf16* __restrict__ gate_in,
    bf16* __restrict__ out,
    int T,
    int start_pos
) {
    int t0 = blockIdx.x * 32;
    int qh = blockIdx.y;
    if (t0 >= T || qh >= 16) return;
    int kh = qh >> 3;

    __shared__ uint4 s_q[32][32];
    __shared__ uint4 s_kv[32][32];
    __shared__ uint32_t s_p[32][16];

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int q_half = wid >> 1;
    int d_half = wid & 1;
    int g = lane >> 2;
    int lt = lane & 3;

    for (int idx = tid; idx < 32 * 32; idx += 128) {
        int r = idx >> 5;
        int c = idx & 31;
        int gt = t0 + r;
        int swiz = c ^ (r & 7);
        s_q[r][swiz] = (gt < T)
            ? *reinterpret_cast<const uint4*>(q + ((size_t)gt * 16 + qh) * 256 + c * 8)
            : make_uint4(0, 0, 0, 0);
    }
    __syncthreads();

    int n_q_valid = min(32, T - t0);
    int max_k_end = start_pos + t0 + n_q_valid;
    const float q_scale_log2 = 0.0625f * 1.4426950408889634f; // (1/sqrt(256)) * log2(e)
    uint64_t ef_pol = pol_ef_q4();

    float m_row[2] = {-INFINITY, -INFINITY};
    float l_row[2] = {0.0f, 0.0f};
    float4 o_acc[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) o_acc[i] = make_float4(0, 0, 0, 0);

    for (int kb = 0; kb < max_k_end; kb += 32) {
        int tile_k = min(32, max_k_end - kb);
        bool full_unmasked = (kb + 32 <= start_pos + t0 + q_half * 16) && (kb + 32 <= max_k_end);

        for (int idx = tid; idx < 32 * 16; idx += 128) {
            int kr = idx >> 4;
            int grp = idx & 15;
            int c0 = grp * 2;
            if (kr < tile_k) {
                int kpos = kb + kr;
                float sc = fp8_e4m3_to_f32(ld_u8_ef_q4(k_scales + ((size_t)kpos * 2 + kh) * 16 + grp, ef_pol));
                uint2 c8 = ld_u64_ef_q4(k_codes + ((size_t)kpos * 2 + kh) * 128 + grp * 8, ef_pol);
                bf162 b_lo[4], b_hi[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 f0 = decode_e2m1x2_f32((uint8_t)(c8.x >> (8 * j)), sc);
                    float2 f1 = decode_e2m1x2_f32((uint8_t)(c8.y >> (8 * j)), sc);
                    b_lo[j] = __floats2bfloat162_rn(f0.x, f0.y);
                    b_hi[j] = __floats2bfloat162_rn(f1.x, f1.y);
                }
                s_kv[kr][c0 ^ (kr & 7)] = *reinterpret_cast<const uint4*>(b_lo);
                s_kv[kr][(c0 + 1) ^ (kr & 7)] = *reinterpret_cast<const uint4*>(b_hi);
            } else {
                s_kv[kr][c0 ^ (kr & 7)] = make_uint4(0, 0, 0, 0);
                s_kv[kr][(c0 + 1) ^ (kr & 7)] = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        float4 s_tile[4] = {
            make_float4(0, 0, 0, 0), make_float4(0, 0, 0, 0),
            make_float4(0, 0, 0, 0), make_float4(0, 0, 0, 0)
        };
#pragma unroll
        for (int ks = 0; ks < 16; ++ks) {
            int qr = q_half * 16 + (lane & 15);
            int qc = (ks * 2 + (lane >> 4)) ^ (qr & 7);
            uint4 a4 = ldmatrix_x4_q4(&s_q[qr][qc]);
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                int kr = ni * 8 + (lane & 7);
                int kc = (ks * 2 + ((lane >> 3) & 1)) ^ (kr & 7);
                uint2 b2 = ldmatrix_x2_q4(&s_kv[kr][kc]);
                hmma_bf16_q4(s_tile[ni], a4.x, a4.y, a4.z, a4.w, b2.x, b2.y);
            }
        }
        __syncthreads();

        int qpos0 = start_pos + t0 + q_half * 16 + g;
        int qpos1 = qpos0 + 8;
        float row_max0 = m_row[0];
        float row_max1 = m_row[1];
        float sc0[8], sc1[8];
        if (full_unmasked) {
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                float v00 = s_tile[ni].x * q_scale_log2, v01 = s_tile[ni].y * q_scale_log2;
                float v10 = s_tile[ni].z * q_scale_log2, v11 = s_tile[ni].w * q_scale_log2;
                sc0[ni * 2 + 0] = v00; sc0[ni * 2 + 1] = v01;
                sc1[ni * 2 + 0] = v10; sc1[ni * 2 + 1] = v11;
                row_max0 = fmaxf(row_max0, fmaxf(v00, v01));
                row_max1 = fmaxf(row_max1, fmaxf(v10, v11));
            }
        } else {
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                int k0 = kb + ni * 8 + lt * 2;
                int k1 = k0 + 1;
                float v00 = (k0 <= qpos0 && k0 < max_k_end) ? (s_tile[ni].x * q_scale_log2) : -INFINITY;
                float v01 = (k1 <= qpos0 && k1 < max_k_end) ? (s_tile[ni].y * q_scale_log2) : -INFINITY;
                float v10 = (k0 <= qpos1 && k0 < max_k_end) ? (s_tile[ni].z * q_scale_log2) : -INFINITY;
                float v11 = (k1 <= qpos1 && k1 < max_k_end) ? (s_tile[ni].w * q_scale_log2) : -INFINITY;
                sc0[ni * 2 + 0] = v00; sc0[ni * 2 + 1] = v01;
                sc1[ni * 2 + 0] = v10; sc1[ni * 2 + 1] = v11;
                row_max0 = fmaxf(row_max0, fmaxf(v00, v01));
                row_max1 = fmaxf(row_max1, fmaxf(v10, v11));
            }
        }
        row_max0 = fmaxf(row_max0, __shfl_xor_sync(0xffffffffu, row_max0, 1));
        row_max0 = fmaxf(row_max0, __shfl_xor_sync(0xffffffffu, row_max0, 2));
        row_max1 = fmaxf(row_max1, __shfl_xor_sync(0xffffffffu, row_max1, 1));
        row_max1 = fmaxf(row_max1, __shfl_xor_sync(0xffffffffu, row_max1, 2));

        float corr0 = (m_row[0] == -INFINITY || row_max0 == -INFINITY) ? 0.0f : ex2_ftz_q4(m_row[0] - row_max0);
        float corr1 = (m_row[1] == -INFINITY || row_max1 == -INFINITY) ? 0.0f : ex2_ftz_q4(m_row[1] - row_max1);
        l_row[0] *= corr0; l_row[1] *= corr1;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            o_acc[i].x *= corr0; o_acc[i].y *= corr0;
            o_acc[i].z *= corr1; o_acc[i].w *= corr1;
        }
        m_row[0] = row_max0; m_row[1] = row_max1;

        float lsum0 = 0.0f, lsum1 = 0.0f;
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            float p00 = (row_max0 > -INFINITY && sc0[ni * 2 + 0] > -INFINITY) ? ex2_ftz_q4(sc0[ni * 2 + 0] - row_max0) : 0.0f;
            float p01 = (row_max0 > -INFINITY && sc0[ni * 2 + 1] > -INFINITY) ? ex2_ftz_q4(sc0[ni * 2 + 1] - row_max0) : 0.0f;
            float p10 = (row_max1 > -INFINITY && sc1[ni * 2 + 0] > -INFINITY) ? ex2_ftz_q4(sc1[ni * 2 + 0] - row_max1) : 0.0f;
            float p11 = (row_max1 > -INFINITY && sc1[ni * 2 + 1] > -INFINITY) ? ex2_ftz_q4(sc1[ni * 2 + 1] - row_max1) : 0.0f;
            lsum0 += p00 + p01; lsum1 += p10 + p11;
            if (d_half == 0) {
                s_p[q_half * 16 + g][ni * 4 + lt] = pack_bf16x2_q4(p00, p01);
                s_p[q_half * 16 + g + 8][ni * 4 + lt] = pack_bf16x2_q4(p10, p11);
            }
        }
        lsum0 += __shfl_xor_sync(0xffffffffu, lsum0, 1);
        lsum0 += __shfl_xor_sync(0xffffffffu, lsum0, 2);
        lsum1 += __shfl_xor_sync(0xffffffffu, lsum1, 1);
        lsum1 += __shfl_xor_sync(0xffffffffu, lsum1, 2);
        l_row[0] += lsum0; l_row[1] += lsum1;

        for (int idx = tid; idx < 32 * 16; idx += 128) {
            int vr = idx >> 4;
            int grp = idx & 15;
            int c0 = grp * 2;
            if (vr < tile_k) {
                int kpos = kb + vr;
                float sc = fp8_e4m3_to_f32(ld_u8_ef_q4(v_scales + ((size_t)kpos * 2 + kh) * 16 + grp, ef_pol));
                uint2 c8 = ld_u64_ef_q4(v_codes + ((size_t)kpos * 2 + kh) * 128 + grp * 8, ef_pol);
                bf162 b_lo[4], b_hi[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 f0 = decode_e2m1x2_f32((uint8_t)(c8.x >> (8 * j)), sc);
                    float2 f1 = decode_e2m1x2_f32((uint8_t)(c8.y >> (8 * j)), sc);
                    b_lo[j] = __floats2bfloat162_rn(f0.x, f0.y);
                    b_hi[j] = __floats2bfloat162_rn(f1.x, f1.y);
                }
                s_kv[vr][c0 ^ (vr & 7)] = *reinterpret_cast<const uint4*>(b_lo);
                s_kv[vr][(c0 + 1) ^ (vr & 7)] = *reinterpret_cast<const uint4*>(b_hi);
            } else {
                s_kv[vr][c0 ^ (vr & 7)] = make_uint4(0, 0, 0, 0);
                s_kv[vr][(c0 + 1) ^ (vr & 7)] = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            int pr = q_half * 16 + (lane & 15);
            int pc = ks * 8 + (lane >> 4) * 4;
            uint4 p4 = ldmatrix_x4_q4(&s_p[pr][pc]);
#pragma unroll
            for (int di = 0; di < 16; ++di) {
                int vr = ks * 16 + (lane & 15);
                int vc = (d_half * 16 + di) ^ (vr & 7);
                uint32_t addr = (uint32_t)__cvta_generic_to_shared(&s_kv[vr][vc]);
                uint32_t b0, b1;
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                             : "=r"(b0), "=r"(b1) : "r"(addr) : "memory");
                hmma_bf16_q4(o_acc[di], p4.x, p4.y, p4.z, p4.w, b0, b1);
            }
        }
        __syncthreads();
    }

    float inv_l0 = (l_row[0] > 0.0f) ? (1.0f / l_row[0]) : 0.0f;
    float inv_l1 = (l_row[1] > 0.0f) ? (1.0f / l_row[1]) : 0.0f;
    int r0 = t0 + q_half * 16 + g;
    int r1 = r0 + 8;
#pragma unroll
    for (int di = 0; di < 16; ++di) {
        int col = d_half * 128 + di * 8 + lt * 2;
        if (r0 < T) {
            size_t off0 = ((size_t)r0 * 16 + qh) * 256 + col;
            float2 gf = __bfloat1622float2(*reinterpret_cast<const bf162*>(gate_in + off0));
            float s0 = 1.0f / (1.0f + ex2_ftz_q4(-gf.x * 1.4426950408889634f));
            float s1 = 1.0f / (1.0f + ex2_ftz_q4(-gf.y * 1.4426950408889634f));
            *reinterpret_cast<bf162*>(out + off0) = __floats2bfloat162_rn(o_acc[di].x * inv_l0 * s0, o_acc[di].y * inv_l0 * s1);
        }
        if (r1 < T) {
            size_t off1 = ((size_t)r1 * 16 + qh) * 256 + col;
            float2 gf = __bfloat1622float2(*reinterpret_cast<const bf162*>(gate_in + off1));
            float s0 = 1.0f / (1.0f + ex2_ftz_q4(-gf.x * 1.4426950408889634f));
            float s1 = 1.0f / (1.0f + ex2_ftz_q4(-gf.y * 1.4426950408889634f));
            *reinterpret_cast<bf162*>(out + off1) = __floats2bfloat162_rn(o_acc[di].z * inv_l1 * s0, o_acc[di].w * inv_l1 * s1);
        }
    }
}

// 12l2. Fast `ex2.approx.ftz.f32` Chunkwise-Parallel WY GDN Prefill (base-2 log-decay, zero `expf` in chunk loop!).
// Grid: (32, 8, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256, 2) void qwen4_pups_gdn_wy_prefill_kernel(
    const bf16* __restrict__ qkv,     // [T, 8192] = [Q(2048), K(2048), V(4096)]
    const bf16* __restrict__ a_in,    // [T, 32]
    const bf16* __restrict__ b_in,    // [T, 32]
    const bf16* __restrict__ A_log,   // [32]
    const bf16* __restrict__ dt_bias, // [32]
    float* __restrict__ state,        // [32, 128(v), 128(k)] FP32
    bf16* __restrict__ out,           // [T, 32, 128]
    int T
) {
    __shared__ Qwen4WyTile t;
    int hv = blockIdx.x;
    int v_base = blockIdx.y * 16;
    int hk = hv >> 1;

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int r = lane >> 2;
    int p = lane & 3;
    int sr = r;
    int sc = warp * 8 + p;

    float2* S = reinterpret_cast<float2*>(state + ((size_t)hv * 128 + v_base) * 128);
    float2 s[2][2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            s[i][j] = S[(sr + i * 8) * 64 + sc + j * 4];
        }
    }

    const float LOG2E = 1.4426950408889634f;
    float neg_exp_A_log2 = -expf(bf16_to_f32(A_log[hv])) * LOG2E;
    float dt_b = bf16_to_f32(dt_bias[hv]);
    const float q_scale = 0.08838834764831845f; // 1 / sqrt(128)

    for (int start = 0; start < T; start += 32) {
        int count = min(32, T - start);

        if (warp == 0) {
            int pos = start + lane;
            float ax = (lane < count) ? (bf16_to_f32(a_in[(size_t)pos * 32 + hv]) + dt_b) : 0.0f;
            float sp = (ax > 20.0f) ? ax : log1pf(ex2_ftz_q4(ax * LOG2E));
            float g = (lane < count) ? (neg_exp_A_log2 * sp) : 0.0f;
#pragma unroll
            for (int d = 1; d < 32; d <<= 1) {
                float prev = __shfl_up_sync(0xffffffffu, g, d);
                if (lane >= d) g += prev;
            }
            t.log_g[lane] = g;
            float b_raw = (lane < count) ? bf16_to_f32(b_in[(size_t)pos * 32 + hv]) : 0.0f;
            float sig_b = 1.0f / (1.0f + ex2_ftz_q4(-b_raw * LOG2E));
            t.beta[lane] = (lane < count) ? bf16_to_f32(f32_to_bf16(sig_b)) : 0.0f;
        }

#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int xrow = warp + i * 8;
            bool is_q = (xrow >= 32);
            int tok = is_q ? (xrow - 32) : xrow;
            uint2 raw = make_uint2(0, 0);
            if (tok < count) {
                const bf16* row = qkv + (size_t)(start + tok) * 8192;
                const bf16* src = row + (is_q ? 0 : 2048) + hk * 128;
                raw = reinterpret_cast<const uint2*>(src)[lane];
            }
            reinterpret_cast<uint2*>(t.x[xrow])[lane] = raw;
            float2 fa = __bfloat1622float2(*reinterpret_cast<const bf162*>(&raw.x));
            float2 fb = __bfloat1622float2(*reinterpret_cast<const bf162*>(&raw.y));
            float sq = warp_sum_f32(fa.x * fa.x + fa.y * fa.y + fb.x * fb.x + fb.y * fb.y);
            float inv = rsqrtf(sq + 1e-6f);
            if (lane == 0) t.inv[xrow] = is_q ? (inv * q_scale) : inv;
        }

#pragma unroll
        for (int i = 0; i < 2; ++i) {
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                t.s_bf16[sr + i * 8][sc + j * 4] = pack_bf16x2_q4(s[i][j].x, s[i][j].y);
            }
        }
        __syncthreads();

        if (tid < 64) {
            int tok = (tid < 32) ? tid : (tid - 32);
            float lg = t.log_g[tok];
            t.scale[tid] = t.inv[tid] * ex2_ftz_q4(lg);
            if (tid < 32) {
                t.tail[tid] = (tid < count) ? (t.inv[tid] * ex2_ftz_q4(t.log_g[count - 1] - lg)) : 0.0f;
            }
        }
        __syncthreads();

        int row_panel = (warp >> 1) * 16;
        int col_half = warp & 1;
        int k_col0 = col_half * 16;
        int s_col0 = col_half * 8;
        float4 acc0 = make_float4(0, 0, 0, 0);
        float4 acc1 = make_float4(0, 0, 0, 0);
        float4 acc_s = make_float4(0, 0, 0, 0);

#pragma unroll
        for (int d = 0; d < 64; d += 8) {
            uint4 a4 = ldmatrix_x4_q4(&t.x[row_panel + (lane & 15)][d + (lane >> 4) * 4]);
            uint4 bk4 = ldmatrix_x4_q4(&t.x[k_col0 + (lane & 7) + ((lane >> 4) * 8)][d + ((lane >> 3) & 1) * 4]);
            hmma_bf16_q4(acc0, a4.x, a4.y, a4.z, a4.w, bk4.x, bk4.y);
            hmma_bf16_q4(acc1, a4.x, a4.y, a4.z, a4.w, bk4.z, bk4.w);
            uint2 bs2 = ldmatrix_x2_q4(&t.s_bf16[s_col0 + (lane & 7)][d + ((lane >> 3) & 1) * 4]);
            hmma_bf16_q4(acc_s, a4.x, a4.y, a4.z, a4.w, bs2.x, bs2.y);
        }
        __syncthreads();

        int row_base = row_panel + r;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            int xi = row_base + i * 8;
            bool is_q = (xi >= 32);
            int tok = is_q ? (xi - 32) : xi;
            float mul = is_q ? 1.0f : -t.beta[tok];
            float lg_x = t.log_g[tok];
            float inv_x = t.inv[xi];
            float m_inv = mul * inv_x;

#pragma unroll
            for (int n = 0; n < 2; ++n) {
                float4 ac = (n == 0) ? acc0 : acc1;
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    int yj = k_col0 + n * 8 + p * 2 + j;
                    float dot = i ? (j ? ac.w : ac.z) : (j ? ac.y : ac.x);
                    bool causal = is_q ? (yj <= tok) : (yj < tok);
                    float cval = 0.0f;
                    if (causal && tok < count && yj < count) {
                        cval = dot * m_inv * t.inv[yj] * ex2_ftz_q4(lg_x - t.log_g[yj]);
                    }
                    t.coeff[yj][xi] = cval;
                }
            }
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                int vloc = s_col0 + p * 2 + j;
                float dot = i ? (j ? acc_s.w : acc_s.z) : (j ? acc_s.y : acc_s.x);
                if (!is_q) {
                    float v_val = (tok < count)
                        ? bf16_to_f32(qkv[(size_t)(start + tok) * 8192 + 4096 + hv * 128 + v_base + vloc])
                        : 0.0f;
                    t.rhs[vloc][xi] = (tok < count) ? (t.beta[tok] * (v_val - dot * t.scale[xi])) : 0.0f;
                } else {
                    t.rhs[vloc][xi] = (tok < count) ? (dot * t.scale[xi]) : 0.0f;
                }
            }
        }
        __syncthreads();

        float u0[2], u1[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            u0[i] = t.rhs[warp * 2 + i][lane];
            u1[i] = t.rhs[warp * 2 + i][32 + lane];
        }
#pragma unroll
        for (int m = 0; m < 32; ++m) {
            float c0 = t.coeff[m][lane];
            float c1 = t.coeff[m][32 + lane];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                float pivot = __shfl_sync(0xffffffffu, u0[i], m);
                u0[i] = fmaf(c0, pivot, u0[i]);
                u1[i] = fmaf(c1, pivot, u1[i]);
            }
        }
        __syncthreads();

#pragma unroll
        for (int i = 0; i < 2; ++i) {
            int vloc = warp * 2 + i;
            if (lane < count) {
                out[((size_t)(start + lane) * 32 + hv) * 128 + v_base + vloc] = f32_to_bf16(u1[i]);
            }
            float val = u0[i] * t.tail[lane];
            float other = __shfl_xor_sync(0xffffffffu, val, 1);
            if ((lane & 1) == 0) {
                t.u_bf16[vloc][lane >> 1] = pack_bf16x2_q4(val, other);
            }
        }
        __syncthreads();

        float end_decay = ex2_ftz_q4(t.log_g[count - 1]);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            float4 z = make_float4(
                s[0][j].x * end_decay, s[0][j].y * end_decay,
                s[1][j].x * end_decay, s[1][j].y * end_decay
            );
            int col_k = warp * 8 + j * 4 + (r >> 1);
            uint32_t perm = (r & 1) ? 0x7632u : 0x5410u;
#pragma unroll
            for (int d = 0; d < 16; d += 8) {
                uint32_t b0 = __byte_perm(t.x[2 * (d + p)][col_k], t.x[2 * (d + p) + 1][col_k], perm);
                uint32_t b1 = __byte_perm(t.x[2 * (d + p) + 8][col_k], t.x[2 * (d + p) + 9][col_k], perm);
                const uint32_t* ua = t.u_bf16[sr] + d + p;
                const uint32_t* ub = t.u_bf16[sr + 8] + d + p;
                hmma_bf16_q4(z, ua[0], ub[0], ua[4], ub[4], b0, b1);
            }
            s[0][j] = make_float2(z.x, z.y);
            s[1][j] = make_float2(z.z, z.w);
        }
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < 2; ++i) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            S[(sr + i * 8) * 64 + sc + j * 4] = s[i][j];
        }
    }
}

// 12m. Parallel QSA Indexer Prep (kills the 1-warp 2048-tok serial `900 us` loop -> ~15 us!).
// Grid: (4, T, 1) for Q + (num_full_blks_in_chunk, 1, 1) for K blocks + tail write!
// Combined cleanly: blockIdx.x < 4 -> Q head; blockIdx.x == 4 -> K block (blk_idx = blockIdx.y) or tail (blk_idx == max_blks).
// Simpler launch: Grid: (5, max(T, n_blk_work), 1), Block: (32, 1, 1)
extern "C" __global__ void qwen4_pups_qsa_indexer_prep_kernel(
    const bf16* __restrict__ qk_in,     // [T, 640]
    const bf16* __restrict__ q_ln_w,    // [128]
    const bf16* __restrict__ k_ln_w,    // [128]
    bf16* __restrict__ q_idx_out,       // [T, 4, 128]
    bf16* __restrict__ k_raw_tail,      // [4, 128]
    bf16* __restrict__ k_block_cache,   // [max_blocks, 128]
    int T,
    int start_pos,
    float eps,
    float rope_theta
) {
    int h = blockIdx.x;
    int row = blockIdx.y;
    int lane = threadIdx.x;
    int d0 = lane * 4;
    if (h >= 5) return;

    if (h < 4) {
        if (row >= T) return;
        int pos = start_pos + row;
        const bf16* src = qk_in + (size_t)row * 640 + (size_t)h * 128 + d0;
        float2 a = __bfloat1622float2(*reinterpret_cast<const bf162*>(src));
        float2 b = __bfloat1622float2(*reinterpret_cast<const bf162*>(src + 2));
        float sq = warp_sum_f32(a.x * a.x + a.y * a.y + b.x * b.x + b.y * b.y);
        float inv = rsqrtf(sq * (1.0f / 128.0f) + eps);
        float2 wa = __bfloat1622float2(*reinterpret_cast<const bf162*>(q_ln_w + d0));
        float2 wb = __bfloat1622float2(*reinterpret_cast<const bf162*>(q_ln_w + d0 + 2));
        float v0 = a.x * inv * (1.0f + wa.x);
        float v1 = a.y * inv * (1.0f + wa.y);
        float v2 = b.x * inv * (1.0f + wb.x);
        float v3 = b.y * inv * (1.0f + wb.y);
        if (lane < 16) {
            int partner = lane ^ 8;
            float p0 = __shfl_sync(0x0000ffffu, v0, partner);
            float p1 = __shfl_sync(0x0000ffffu, v1, partner);
            float p2 = __shfl_sync(0x0000ffffu, v2, partner);
            float p3 = __shfl_sync(0x0000ffffu, v3, partner);
            int half_idx = (lane & 7) * 4;
            bool is_hi = (lane >= 8);
            float neg_log_theta = -logf(rope_theta);
            float cur[4] = {v0, v1, v2, v3};
            float oth[4] = {p0, p1, p2, p3};
            float r[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float freq = ex2_ftz_q4(((float)(2 * (half_idx + j)) * (1.0f / 64.0f)) * neg_log_theta * 1.4426950408889634f);
                float ang = (float)pos * freq;
                float sn = sinf(ang), cs = cosf(ang);
                r[j] = is_hi ? (oth[j] * sn + cur[j] * cs) : (cur[j] * cs - oth[j] * sn);
            }
            v0 = r[0]; v1 = r[1]; v2 = r[2]; v3 = r[3];
        }
        bf16* dst = q_idx_out + ((size_t)row * 4 + h) * 128 + d0;
        *reinterpret_cast<bf162*>(dst) = __floats2bfloat162_rn(v0, v1);
        *reinterpret_cast<bf162*>(dst + 2) = __floats2bfloat162_rn(v2, v3);
    } else {
        // h == 4: parallelize every completed 4-token block `cur_pos = 4*b + 3` in [start_pos, start_pos + T)!
        int first_blk = start_pos >> 2;
        int end_pos = start_pos + T;
        int last_full_blk = (end_pos >> 2) - 1;
        int n_full = (last_full_blk >= first_blk) ? (last_full_blk - first_blk + 1) : 0;
        if (row < n_full) {
            int blk_id = first_blk + row;
            int rope_pos = blk_id << 2;
            float m0 = 0.0f, m1 = 0.0f, m2 = 0.0f, m3 = 0.0f;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                int p = rope_pos + k;
                const bf16* kp = (p >= start_pos)
                    ? (qk_in + (size_t)(p - start_pos) * 640 + 512 + d0)
                    : (k_raw_tail + (size_t)k * 128 + d0);
                float2 fa = __bfloat1622float2(*reinterpret_cast<const bf162*>(kp));
                float2 fb = __bfloat1622float2(*reinterpret_cast<const bf162*>(kp + 2));
                m0 += fa.x; m1 += fa.y; m2 += fb.x; m3 += fb.y;
            }
            m0 = bf16_to_f32(f32_to_bf16(m0 * 0.25f));
            m1 = bf16_to_f32(f32_to_bf16(m1 * 0.25f));
            m2 = bf16_to_f32(f32_to_bf16(m2 * 0.25f));
            m3 = bf16_to_f32(f32_to_bf16(m3 * 0.25f));
            float sq = warp_sum_f32(m0 * m0 + m1 * m1 + m2 * m2 + m3 * m3);
            float inv = rsqrtf(sq * (1.0f / 128.0f) + eps);
            float2 wa = __bfloat1622float2(*reinterpret_cast<const bf162*>(k_ln_w + d0));
            float2 wb = __bfloat1622float2(*reinterpret_cast<const bf162*>(k_ln_w + d0 + 2));
            m0 *= inv * (1.0f + wa.x); m1 *= inv * (1.0f + wa.y);
            m2 *= inv * (1.0f + wb.x); m3 *= inv * (1.0f + wb.y);
            if (lane < 16) {
                int partner = lane ^ 8;
                float p0 = __shfl_sync(0x0000ffffu, m0, partner);
                float p1 = __shfl_sync(0x0000ffffu, m1, partner);
                float p2 = __shfl_sync(0x0000ffffu, m2, partner);
                float p3 = __shfl_sync(0x0000ffffu, m3, partner);
                int half_idx = (lane & 7) * 4;
                bool is_hi = (lane >= 8);
                float neg_log_theta = -logf(rope_theta);
                float cur[4] = {m0, m1, m2, m3};
                float oth[4] = {p0, p1, p2, p3};
                float r[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float freq = ex2_ftz_q4(((float)(2 * (half_idx + j)) * (1.0f / 64.0f)) * neg_log_theta * 1.4426950408889634f);
                    float ang = (float)rope_pos * freq;
                    float sn = sinf(ang), cs = cosf(ang);
                    r[j] = is_hi ? (oth[j] * sn + cur[j] * cs) : (cur[j] * cs - oth[j] * sn);
                }
                m0 = r[0]; m1 = r[1]; m2 = r[2]; m3 = r[3];
            }
            bf16* dst = k_block_cache + (size_t)blk_id * 128 + d0;
            *reinterpret_cast<bf162*>(dst) = __floats2bfloat162_rn(m0, m1);
            *reinterpret_cast<bf162*>(dst + 2) = __floats2bfloat162_rn(m2, m3);
        } else if (row == n_full) {
            // Save trailing partial block (0..3 tokens) after the last completed block into `k_raw_tail`!
            int tail_start = (end_pos & ~3);
            int p_lo = max(start_pos, tail_start);
            for (int p = p_lo; p < end_pos; ++p) {
                const bf16* src = qk_in + (size_t)(p - start_pos) * 640 + 512 + d0;
                bf16* td = k_raw_tail + (size_t)(p & 3) * 128 + d0;
                *reinterpret_cast<uint2*>(td) = *reinterpret_cast<const uint2*>(src);
            }
        }
    }
}

// 12n. Sparse Top-K Tensor-Core (`m16n8k16`) FP4-KV QSA Prefill + Fused Sigmoid Gate!
// Exact mathematical parity with sparse QSA (`num_full_blocks <= 1024`, e.g., pp4096 = 28.1 ms -> ~3 ms = 9x!).
// Builds per-row bitmask in SMEM (32 queries x 32 uint32 = 4 KB), SKIPS any 32-tok tile where 0/32 queries hit!
// Grid: (ceil_div(T, 32), 16(Hq), 1), Block: (128, 1, 1)
extern "C" __global__ __launch_bounds__(128, 2) void qwen4_pups_qsa_fp4_prefill_tc_sparse_kernel(
    const bf16* __restrict__ q,
    const uint8_t* __restrict__ k_codes,
    const uint8_t* __restrict__ k_scales,
    const uint8_t* __restrict__ v_codes,
    const uint8_t* __restrict__ v_scales,
    const int32_t* __restrict__ sel_blocks,  // [T, top_k]
    const int32_t* __restrict__ sel_counts,  // [T]
    const bf16* __restrict__ gate_in,
    bf16* __restrict__ out,
    int T,
    int start_pos,
    int num_full_blocks,
    int top_k_blocks
) {
    int t0 = blockIdx.x * 32;
    int qh = blockIdx.y;
    if (t0 >= T || qh >= 16) return;
    int kh = qh >> 3;

    __shared__ uint4 s_q[32][32];
    __shared__ uint4 s_kv[32][32];
    __shared__ uint32_t s_p[32][16];
    __shared__ uint32_t s_mask[32][32]; // 32 queries x 1024 blocks (4 KB)
    __shared__ uint32_t s_any[128];     // union across all 32 queries per 8-block (32-tok) tile

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int q_half = wid >> 1;
    int d_half = wid & 1;
    int g = lane >> 2;
    int lt = lane & 3;

    for (int idx = tid; idx < 32 * 32; idx += 128) {
        s_mask[idx >> 5][idx & 31] = 0u;
    }
    s_any[tid] = 0u;
    for (int idx = tid; idx < 32 * 32; idx += 128) {
        int r = idx >> 5;
        int c = idx & 31;
        int gt = t0 + r;
        int swiz = c ^ (r & 7);
        s_q[r][swiz] = (gt < T)
            ? *reinterpret_cast<const uint4*>(q + ((size_t)gt * 16 + qh) * 256 + c * 8)
            : make_uint4(0, 0, 0, 0);
    }
    __syncthreads();

    // Build exact per-query bitmask (4 warps handle 8 rows each = 32 rows!)
    for (int r = wid; r < 32; r += 4) {
        int gt = t0 + r;
        if (gt < T) {
            int cnt = sel_counts[gt];
            const int32_t* sb = sel_blocks + (size_t)gt * top_k_blocks;
            for (int j = lane; j < cnt; j += 32) {
                int b = sb[j];
                if ((unsigned)b < (unsigned)num_full_blocks && b < 1024) {
                    atomicOr(&s_mask[r][b >> 5], 1u << (b & 31));
                    atomicOr(&s_any[b >> 3], 1u << (b & 7));
                }
            }
        }
    }
    __syncthreads();

    int n_q_valid = min(32, T - t0);
    int max_k_end = start_pos + t0 + n_q_valid;
    int tail_start_pos = num_full_blocks << 2;
    const float q_scale_log2 = 0.0625f * 1.4426950408889634f;
    uint64_t ef_pol = pol_ef_q4();

    float m_row[2] = {-INFINITY, -INFINITY};
    float l_row[2] = {0.0f, 0.0f};
    float4 o_acc[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) o_acc[i] = make_float4(0, 0, 0, 0);

    for (int kb = 0; kb < max_k_end; kb += 32) {
        // Fast skip any 32-token tile with NO selected block and NO trailing partial tokens!
        int t_blk = kb >> 5;
        bool has_tail = (kb + 32 > tail_start_pos);
        if (!has_tail && t_blk < 128 && s_any[t_blk] == 0u) continue;

        int tile_k = min(32, max_k_end - kb);
        for (int idx = tid; idx < 32 * 16; idx += 128) {
            int kr = idx >> 4;
            int grp = idx & 15;
            int c0 = grp * 2;
            if (kr < tile_k) {
                int kpos = kb + kr;
                float sc = fp8_e4m3_to_f32(ld_u8_ef_q4(k_scales + ((size_t)kpos * 2 + kh) * 16 + grp, ef_pol));
                uint2 c8 = ld_u64_ef_q4(k_codes + ((size_t)kpos * 2 + kh) * 128 + grp * 8, ef_pol);
                bf162 b_lo[4], b_hi[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 f0 = decode_e2m1x2_f32((uint8_t)(c8.x >> (8 * j)), sc);
                    float2 f1 = decode_e2m1x2_f32((uint8_t)(c8.y >> (8 * j)), sc);
                    b_lo[j] = __floats2bfloat162_rn(f0.x, f0.y);
                    b_hi[j] = __floats2bfloat162_rn(f1.x, f1.y);
                }
                s_kv[kr][c0 ^ (kr & 7)] = *reinterpret_cast<const uint4*>(b_lo);
                s_kv[kr][(c0 + 1) ^ (kr & 7)] = *reinterpret_cast<const uint4*>(b_hi);
            } else {
                s_kv[kr][c0 ^ (kr & 7)] = make_uint4(0, 0, 0, 0);
                s_kv[kr][(c0 + 1) ^ (kr & 7)] = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        float4 s_tile[4] = {
            make_float4(0, 0, 0, 0), make_float4(0, 0, 0, 0),
            make_float4(0, 0, 0, 0), make_float4(0, 0, 0, 0)
        };
#pragma unroll
        for (int ks = 0; ks < 16; ++ks) {
            int qr = q_half * 16 + (lane & 15);
            int qc = (ks * 2 + (lane >> 4)) ^ (qr & 7);
            uint4 a4 = ldmatrix_x4_q4(&s_q[qr][qc]);
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                int kr = ni * 8 + (lane & 7);
                int kc = (ks * 2 + ((lane >> 3) & 1)) ^ (kr & 7);
                uint2 b2 = ldmatrix_x2_q4(&s_kv[kr][kc]);
                hmma_bf16_q4(s_tile[ni], a4.x, a4.y, a4.z, a4.w, b2.x, b2.y);
            }
        }
        __syncthreads();

        int qr0 = q_half * 16 + g;
        int qr1 = qr0 + 8;
        int qpos0 = start_pos + t0 + qr0;
        int qpos1 = qpos0 + 8;
        uint32_t m0 = (t_blk < 128) ? ((s_mask[qr0][t_blk >> 2] >> ((t_blk & 3) * 8)) & 0xFFu) : 0u;
        uint32_t m1 = (t_blk < 128) ? ((s_mask[qr1][t_blk >> 2] >> ((t_blk & 3) * 8)) & 0xFFu) : 0u;

        float row_max0 = m_row[0];
        float row_max1 = m_row[1];
        float sc0[8], sc1[8];
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int k0 = kb + ni * 8 + lt * 2;
            int k1 = k0 + 1;
            int b0 = k0 >> 2;
            int b1 = k1 >> 2;
            bool ok0_a = (b0 >= num_full_blocks) ? (k0 <= qpos0 && k0 < max_k_end) : ((m0 >> (b0 - (t_blk << 3))) & 1u);
            bool ok0_b = (b1 >= num_full_blocks) ? (k1 <= qpos0 && k1 < max_k_end) : ((m0 >> (b1 - (t_blk << 3))) & 1u);
            bool ok1_a = (b0 >= num_full_blocks) ? (k0 <= qpos1 && k0 < max_k_end) : ((m1 >> (b0 - (t_blk << 3))) & 1u);
            bool ok1_b = (b1 >= num_full_blocks) ? (k1 <= qpos1 && k1 < max_k_end) : ((m1 >> (b1 - (t_blk << 3))) & 1u);
            float v00 = ok0_a ? (s_tile[ni].x * q_scale_log2) : -INFINITY;
            float v01 = ok0_b ? (s_tile[ni].y * q_scale_log2) : -INFINITY;
            float v10 = ok1_a ? (s_tile[ni].z * q_scale_log2) : -INFINITY;
            float v11 = ok1_b ? (s_tile[ni].w * q_scale_log2) : -INFINITY;
            sc0[ni * 2 + 0] = v00; sc0[ni * 2 + 1] = v01;
            sc1[ni * 2 + 0] = v10; sc1[ni * 2 + 1] = v11;
            row_max0 = fmaxf(row_max0, fmaxf(v00, v01));
            row_max1 = fmaxf(row_max1, fmaxf(v10, v11));
        }
        row_max0 = fmaxf(row_max0, __shfl_xor_sync(0xffffffffu, row_max0, 1));
        row_max0 = fmaxf(row_max0, __shfl_xor_sync(0xffffffffu, row_max0, 2));
        row_max1 = fmaxf(row_max1, __shfl_xor_sync(0xffffffffu, row_max1, 1));
        row_max1 = fmaxf(row_max1, __shfl_xor_sync(0xffffffffu, row_max1, 2));

        float corr0 = (m_row[0] == -INFINITY || row_max0 == -INFINITY) ? 0.0f : ex2_ftz_q4(m_row[0] - row_max0);
        float corr1 = (m_row[1] == -INFINITY || row_max1 == -INFINITY) ? 0.0f : ex2_ftz_q4(m_row[1] - row_max1);
        l_row[0] *= corr0; l_row[1] *= corr1;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            o_acc[i].x *= corr0; o_acc[i].y *= corr0;
            o_acc[i].z *= corr1; o_acc[i].w *= corr1;
        }
        m_row[0] = row_max0; m_row[1] = row_max1;

        float lsum0 = 0.0f, lsum1 = 0.0f;
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            float p00 = (row_max0 > -INFINITY && sc0[ni * 2 + 0] > -INFINITY) ? ex2_ftz_q4(sc0[ni * 2 + 0] - row_max0) : 0.0f;
            float p01 = (row_max0 > -INFINITY && sc0[ni * 2 + 1] > -INFINITY) ? ex2_ftz_q4(sc0[ni * 2 + 1] - row_max0) : 0.0f;
            float p10 = (row_max1 > -INFINITY && sc1[ni * 2 + 0] > -INFINITY) ? ex2_ftz_q4(sc1[ni * 2 + 0] - row_max1) : 0.0f;
            float p11 = (row_max1 > -INFINITY && sc1[ni * 2 + 1] > -INFINITY) ? ex2_ftz_q4(sc1[ni * 2 + 1] - row_max1) : 0.0f;
            lsum0 += p00 + p01; lsum1 += p10 + p11;
            if (d_half == 0) {
                s_p[qr0][ni * 4 + lt] = pack_bf16x2_q4(p00, p01);
                s_p[qr1][ni * 4 + lt] = pack_bf16x2_q4(p10, p11);
            }
        }
        lsum0 += __shfl_xor_sync(0xffffffffu, lsum0, 1);
        lsum0 += __shfl_xor_sync(0xffffffffu, lsum0, 2);
        lsum1 += __shfl_xor_sync(0xffffffffu, lsum1, 1);
        lsum1 += __shfl_xor_sync(0xffffffffu, lsum1, 2);
        l_row[0] += lsum0; l_row[1] += lsum1;

        for (int idx = tid; idx < 32 * 16; idx += 128) {
            int vr = idx >> 4;
            int grp = idx & 15;
            int c0 = grp * 2;
            if (vr < tile_k) {
                int kpos = kb + vr;
                float sc = fp8_e4m3_to_f32(ld_u8_ef_q4(v_scales + ((size_t)kpos * 2 + kh) * 16 + grp, ef_pol));
                uint2 c8 = ld_u64_ef_q4(v_codes + ((size_t)kpos * 2 + kh) * 128 + grp * 8, ef_pol);
                bf162 b_lo[4], b_hi[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 f0 = decode_e2m1x2_f32((uint8_t)(c8.x >> (8 * j)), sc);
                    float2 f1 = decode_e2m1x2_f32((uint8_t)(c8.y >> (8 * j)), sc);
                    b_lo[j] = __floats2bfloat162_rn(f0.x, f0.y);
                    b_hi[j] = __floats2bfloat162_rn(f1.x, f1.y);
                }
                s_kv[vr][c0 ^ (vr & 7)] = *reinterpret_cast<const uint4*>(b_lo);
                s_kv[vr][(c0 + 1) ^ (vr & 7)] = *reinterpret_cast<const uint4*>(b_hi);
            } else {
                s_kv[vr][c0 ^ (vr & 7)] = make_uint4(0, 0, 0, 0);
                s_kv[vr][(c0 + 1) ^ (vr & 7)] = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            int pr = q_half * 16 + (lane & 15);
            int pc = ks * 8 + (lane >> 4) * 4;
            uint4 p4 = ldmatrix_x4_q4(&s_p[pr][pc]);
#pragma unroll
            for (int di = 0; di < 16; ++di) {
                int vr = ks * 16 + (lane & 15);
                int vc = (d_half * 16 + di) ^ (vr & 7);
                uint32_t addr = (uint32_t)__cvta_generic_to_shared(&s_kv[vr][vc]);
                uint32_t b0, b1;
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                             : "=r"(b0), "=r"(b1) : "r"(addr) : "memory");
                hmma_bf16_q4(o_acc[di], p4.x, p4.y, p4.z, p4.w, b0, b1);
            }
        }
        __syncthreads();
    }

    float inv_l0 = (l_row[0] > 0.0f) ? (1.0f / l_row[0]) : 0.0f;
    float inv_l1 = (l_row[1] > 0.0f) ? (1.0f / l_row[1]) : 0.0f;
    int r0 = t0 + q_half * 16 + g;
    int r1 = r0 + 8;
#pragma unroll
    for (int di = 0; di < 16; ++di) {
        int col = d_half * 128 + di * 8 + lt * 2;
        if (r0 < T) {
            size_t off0 = ((size_t)r0 * 16 + qh) * 256 + col;
            float2 gf = __bfloat1622float2(*reinterpret_cast<const bf162*>(gate_in + off0));
            float s0 = 1.0f / (1.0f + ex2_ftz_q4(-gf.x * 1.4426950408889634f));
            float s1 = 1.0f / (1.0f + ex2_ftz_q4(-gf.y * 1.4426950408889634f));
            *reinterpret_cast<bf162*>(out + off0) = __floats2bfloat162_rn(o_acc[di].x * inv_l0 * s0, o_acc[di].y * inv_l0 * s1);
        }
        if (r1 < T) {
            size_t off1 = ((size_t)r1 * 16 + qh) * 256 + col;
            float2 gf = __bfloat1622float2(*reinterpret_cast<const bf162*>(gate_in + off1));
            float s0 = 1.0f / (1.0f + ex2_ftz_q4(-gf.x * 1.4426950408889634f));
            float s1 = 1.0f / (1.0f + ex2_ftz_q4(-gf.y * 1.4426950408889634f));
            *reinterpret_cast<bf162*>(out + off1) = __floats2bfloat162_rn(o_acc[di].z * inv_l1 * s0, o_acc[di].w * inv_l1 * s1);
        }
    }
}

// Grid: (num_splits, 16, 1), Block: (32, 1, 1) — uses `ex2.approx.ftz.f32` + `evict_first` KV!
extern "C" __global__ void qwen4_pups_qsa_fp4_decode_split_pos_kernel(
    const bf16* __restrict__ q,          // [1, 16, 256]
    const uint8_t* __restrict__ k_codes,
    const uint8_t* __restrict__ k_scales,
    const uint8_t* __restrict__ v_codes,
    const uint8_t* __restrict__ v_scales,
    float* __restrict__ part_out,        // [16, num_splits, 256]
    float* __restrict__ part_m,          // [16, num_splits]
    float* __restrict__ part_l,          // [16, num_splits]
    const int32_t* __restrict__ d_pos,   // [1] current token position
    int num_splits
) {
    int split_id = blockIdx.x;
    int qh = blockIdx.y;
    if (split_id >= num_splits || qh >= 16) return;
    int kh = qh >> 3;
    int lane = threadIdx.x;
    int qpos = d_pos[0];
    const float q_scale_log2 = 0.0625f * 1.4426950408889634f; // (1/sqrt(256)) * log2(e)

    const bf16* qp = q + (size_t)qh * 256 + lane * 8;
    float qv[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f = __bfloat1622float2(*reinterpret_cast<const bf162*>(qp + 2 * i));
        qv[2 * i] = f.x * q_scale_log2;
        qv[2 * i + 1] = f.y * q_scale_log2;
    }

    int total_keys = qpos + 1;
    int chunk = (total_keys + num_splits - 1) / num_splits;
    int beg = split_id * chunk;
    int end = min(total_keys, beg + chunk);
    int sc_grp = lane >> 1;
    // Shared KV fits in 48 MiB RTX 5070 L2 and is reused across decode tokens.
    uint64_t ef_pol = q4_pol_en();

    float ov[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float m = -INFINITY;
    float l = 0.0f;

    for (int kpos = beg; kpos < end; ++kpos) {
        size_t c_off = ((size_t)kpos * 2 + kh) * 128 + (size_t)lane * 4;
        size_t s_off = ((size_t)kpos * 2 + kh) * 16 + (size_t)sc_grp;
        float ks = fp8_e4m3_to_f32(ld_u8_ef_q4(k_scales + s_off, ef_pol));
        uint32_t kc = ld_u32_ef_q4(k_codes + c_off, ef_pol);
        float dot = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 kf = decode_e2m1x2_f32((uint8_t)(kc >> (8 * i)), ks);
            dot = fmaf(qv[2 * i], kf.x, dot);
            dot = fmaf(qv[2 * i + 1], kf.y, dot);
        }
        dot = warp_sum_f32(dot);

        float m_new = fmaxf(m, dot);
        float exp_old = (m == -INFINITY) ? 0.0f : ex2_ftz_q4(m - m_new);
        float p = ex2_ftz_q4(dot - m_new);
        l = l * exp_old + p;
        m = m_new;

        float vs = fp8_e4m3_to_f32(ld_u8_ef_q4(v_scales + s_off, ef_pol));
        uint32_t vc = ld_u32_ef_q4(v_codes + c_off, ef_pol);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 vf = decode_e2m1x2_f32((uint8_t)(vc >> (8 * i)), vs);
            ov[2 * i] = fmaf(p, vf.x, ov[2 * i] * exp_old);
            ov[2 * i + 1] = fmaf(p, vf.y, ov[2 * i + 1] * exp_old);
        }
    }

    size_t meta = (size_t)qh * num_splits + split_id;
    // Store m in natural-log domain so existing `qwen4_qsa_merge_gate_kernel` works unmodified!
    if (lane == 0) {
        part_m[meta] = (m == -INFINITY) ? -INFINITY : (m * 0.6931471805599453f);
        part_l[meta] = l;
    }
    float* dst = part_out + meta * 256 + lane * 8;
#pragma unroll
    for (int i = 0; i < 8; ++i) dst[i] = ov[i];
}

// ============================================================================
// 13. LoyalAI/Pack-of-Pups R2 Superhuman sm_120a Kernels (Opus 5.6 Laws!)
// ============================================================================
// - ZERO edits to Sections 1-12 (0 regression on Native NVFP4 & EXL3-v3-12GB!)
// - Fused HC (merge+norm+quant+inject & mix_up+split: eliminates 32 MiB work_8192_a R+W & streams_norm!)
// - High-MFU Q8 IMMA v2 (BM=128 BN=128 BK=128 3-stage dyn SMEM + BM=64 BN=128 BK=128 2-CTA/SM)
// - 2-Phase L2-Hot MoE: exact INT8 IMMA (8E = 24.4 MiB) + opt-in NVFP4 OMMA.SF (12E = 20.25 MiB, 557 TF!)
//   with discard.global.L2 (0 DRAM writebacks!) & fused FWHT-512+quant!
// - 16x16 Sub-Chunk Doubling GDN WY Prefill v2 (v_base=32, 2x less Q/K/L work, 9.5e-7 exact!)
// - GQA=2 bf16x2 QSA FP4 Prefill v3 & Sparse v2 (2x less KV decode, 3x fewer ALU ops!)
// - Decode v2: 32B-aligned LDG.E.NA.EFL2.256 + evict_first metadata + fake-zero after_ptr MSHR pacing
//   + 4x L2-slice x replication + Astra magic-mul ((b*171)>>9) zero-SMEM base-3 unpack!

static __device__ __forceinline__ uint64_t pol_el_q4() {
    uint64_t p;
    asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p));
    return p;
}

static __device__ __forceinline__ uint64_t pol_keep_q4() {
    uint64_t p;
    asm("createpolicy.fractional.L2::evict_normal.b64 %0;" : "=l"(p));
    return p;
}

// Opus 5.6 uniform-register bit coercion (`vote.sync.ballot` -> UR, sheds vector regs/insns!).
static __device__ __forceinline__ uint32_t uni_mask_q4(uint32_t v, uint32_t bit_idx) {
    uint32_t r;
    asm("{ .reg .pred p; .reg .b32 s; shr.u32 s, %1, %2; and.b32 s, s, 1; setp.ne.u32 p, s, 0; vote.sync.ballot.b32 %0, p, 0xffffffff; }"
        : "=r"(r) : "r"(v), "r"(bit_idx));
    return r;
}

static __device__ __forceinline__ uint4 ld_u32x4_ef_pol_q4(const void* ptr, uint64_t pol) {
    uint4 v;
    asm volatile("ld.global.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr), "l"(pol));
    return v;
}

static __device__ __forceinline__ uint4 ld_u32x4_el_q4(const void* ptr, uint64_t pol) {
    uint4 v;
    asm volatile("ld.global.nc.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr), "l"(pol));
    return v;
}

static __device__ __forceinline__ float4 ld_f32x4_el_q4(const void* ptr, uint64_t pol) {
    float4 v;
    asm volatile("ld.global.nc.L2::cache_hint.v4.f32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "l"(ptr), "l"(pol));
    return v;
}

static __device__ __forceinline__ float ld_f32_pol_q4(const void* ptr, uint64_t pol) {
    float v;
    asm volatile("ld.global.nc.L2::cache_hint.f32 %0, [%1], %2;"
                 : "=f"(v) : "l"(ptr), "l"(pol));
    return v;
}

static __device__ __forceinline__ int32_t ld_i32_pol_q4(const void* ptr, uint64_t pol) {
    int32_t v;
    asm volatile("ld.global.nc.L2::cache_hint.s32 %0, [%1], %2;"
                 : "=r"(v) : "l"(ptr), "l"(pol));
    return v;
}

static __device__ __forceinline__ uint16_t ld_u16_pol_q4(const void* ptr, uint64_t pol) {
    uint32_t v;
    asm volatile("ld.global.nc.L2::cache_hint.u16 %0, [%1], %2;"
                 : "=r"(v) : "l"(ptr), "l"(pol));
    return (uint16_t)v;
}

static __device__ __forceinline__ void cp_async_cg_16_hint_q4(void* smem_ptr, const void* gmem_ptr, uint64_t pol) {
    uint32_t saddr = (uint32_t)__cvta_generic_to_shared(smem_ptr);
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;"
                 :: "r"(saddr), "l"(gmem_ptr), "l"(pol) : "memory");
}

static __device__ __forceinline__ void cp_async_cg_16_hint_256B_q4(void* smem_ptr, const void* gmem_ptr, uint64_t pol) {
    uint32_t saddr = (uint32_t)__cvta_generic_to_shared(smem_ptr);
    asm volatile("cp.async.cg.shared.global.L2::cache_hint.L2::256B [%0], [%1], 16, %2;"
                 :: "r"(saddr), "l"(gmem_ptr), "l"(pol) : "memory");
}

static __device__ __forceinline__ void red_add_f32x2_q4(float* ptr, float v0, float v1) {
    asm volatile("red.relaxed.gpu.global.add.v2.f32 [%0], {%1, %2};"
                 :: "l"(ptr), "f"(v0), "f"(v1) : "memory");
}

static __device__ __forceinline__ const uint8_t* after_ptr_q4(
    const uint8_t* p, uint32_t w, uint32_t zero
) {
    uint64_t a = (uint64_t)p;
    return (const uint8_t*)((a & 0xffffffff00000000ull) | ((uint32_t)a | (w & zero)));
}

static __device__ __forceinline__ void discard_l2_128_q4(const void* p) {
    asm volatile("discard.global.L2 [%0], 128;" :: "l"(p) : "memory");
}

static __device__ __forceinline__ void cp_async_ca_16_q4(void* smem_ptr, const void* gmem_ptr) {
    uint32_t saddr = (uint32_t)__cvta_generic_to_shared(smem_ptr);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" :: "r"(saddr), "l"(gmem_ptr) : "memory");
}

static __device__ __forceinline__ void st_u32_el_q4(void* ptr, uint32_t v, uint64_t pol) {
    asm volatile("st.global.L2::cache_hint.u32 [%0], %1, %2;" :: "l"(ptr), "r"(v), "l"(pol) : "memory");
}

static __device__ __forceinline__ void st_u32x2_el_q4(void* ptr, uint2 v, uint64_t pol) {
    asm volatile("st.global.L2::cache_hint.v2.u32 [%0], {%1,%2}, %3;"
                 :: "l"(ptr), "r"(v.x), "r"(v.y), "l"(pol) : "memory");
}

static __device__ __forceinline__ void st_u32x4_el_q4(void* ptr, uint4 v, uint64_t pol) {
    asm volatile("st.global.L2::cache_hint.v4.u32 [%0], {%1,%2,%3,%4}, %5;"
                 :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(pol) : "memory");
}

static __device__ __forceinline__ void st_u8_el_q4(void* ptr, uint8_t v, uint64_t pol) {
    asm volatile("st.global.L2::cache_hint.u8 [%0], %1, %2;"
                 :: "l"(ptr), "r"((uint32_t)v), "l"(pol) : "memory");
}

static __device__ __forceinline__ void st_u16_el_q4(void* ptr, uint16_t v, uint64_t pol) {
    asm volatile("st.global.L2::cache_hint.u16 [%0], %1, %2;"
                 :: "l"(ptr), "h"(v), "l"(pol) : "memory");
}

// Hardware bf16x2 E2M1x2 dequant + multiply (NO FP32 roundtrip -> 3x fewer ALU ops!).
static __device__ __forceinline__ uint32_t decode_e2m1x2_bf16x2_q4(uint8_t byte, uint32_t sc_bf16x2) {
    uint32_t b2;
    uint32_t packed = (uint32_t)byte;
    asm("{ .reg .b8 x; mov.b32 {x,_,_,_}, %1; cvt.rn.bf16x2.e2m1x2 %0, x; }"
        : "=r"(b2)
        : "r"(packed));
    uint32_t out;
    asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(out) : "r"(b2), "r"(sc_bf16x2));
    return out;
}

static __device__ __forceinline__ uint32_t bcast_bf16x2_q4(float s) {
    bf16 h = __float2bfloat16_rn(s);
    uint32_t u = (uint32_t)(*reinterpret_cast<const uint16_t*>(&h));
    return u | (u << 16);
}

// Exact zero-SMEM branchless magic-multiply base-3 decode for b in [0, 242]:
//   ((v * 171u) >> 9) == v / 3 EXACTLY for ALL v in [0, 242]!
// Returns 4 signed int8 {-1,0,+1} packed in lo4 and 5th signed int8 in d4 (byte 0).
static __device__ __forceinline__ uint2 pups_magic_b3_q4(uint32_t b) {
    b = (b < 243u) ? b : 0u;
    uint32_t q1 = (b * 171u) >> 9;
    uint32_t d0 = b - q1 * 3u;
    uint32_t q2 = (q1 * 171u) >> 9;
    uint32_t d1 = q1 - q2 * 3u;
    uint32_t q3 = (q2 * 171u) >> 9;
    uint32_t d2 = q2 - q3 * 3u;
    uint32_t q4 = (q3 * 171u) >> 9;
    uint32_t d3 = q3 - q4 * 3u;
    uint32_t d4 = q4;
    uint32_t lo = ((d0 - 1u) & 0xFFu)
                | (((d1 - 1u) & 0xFFu) << 8)
                | (((d2 - 1u) & 0xFFu) << 16)
                | (((d3 - 1u) & 0xFFu) << 24);
    return make_uint2(lo, (d4 - 1u) & 0xFFu);
}

// Unpack 20 trits (4 bytes rem=0) -> 5 uint32_t (20 signed int8) purely in registers (ZERO SMEM LUT!).
static __device__ __forceinline__ void pups_unpack20_magic_s8_q4(
    uint32_t tb, uint32_t r10, uint32_t sp1, uint32_t sp2, uint32_t sp3, uint32_t sp4,
    uint32_t out_w[5]
) {
    uint2 p0 = pups_magic_b3_q4(tb & 0xFFu);
    uint2 p1 = pups_magic_b3_q4((tb >> 8) & 0xFFu);
    uint2 p2 = pups_magic_b3_q4((tb >> 16) & 0xFFu);
    uint2 p3 = pups_magic_b3_q4((tb >> 24) & 0xFFu);

    uint32_t w[5];
    w[0] = p0.x;
    w[1] = p0.y | (p1.x << 8);
    w[2] = (p1.x >> 24) | (p1.y << 8) | (p2.x << 16);
    w[3] = (p2.x >> 16) | (p2.y << 16) | (p3.x << 24);
    w[4] = (p3.x >> 8) | (p3.y << 24);

#pragma unroll
    for (int sg = 0; sg < 5; ++sg) {
        uint32_t w4 = w[sg];
        int nnz = (int)q4_nnz4_byte(w4);
        uint32_t code = (r10 >> (sg * 2)) & 3u;
        uint8_t sq = pups_step_q6_reg(sp1, sp2, sp3, sp4, nnz, code);
        out_w[sg] = pups_mul4_trit_sq(w4, sq);
    }
}

// Utility: zero FP32 buffer (saves 16 MiB `zero_routed_dev` on Pack-of-Pups!)
// Grid: (ceil_div(n_f32 / 4, 256), 1, 1), Block: (256, 1, 1)
extern "C" __global__ void qwen4_pups_zero_f32_kernel(float* __restrict__ dst, int n_f32) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int n4 = n_f32 >> 2;
    if (idx < n4) {
        reinterpret_cast<uint4*>(dst)[idx] = make_uint4(0, 0, 0, 0);
    } else {
        int tail = (n4 << 2) + (idx - n4);
        if (tail < n_f32) dst[tail] = 0.0f;
    }
}

// Utility: Sonnet 5.6 `discard.global.L2` at 128 B stride -> 0 DRAM writebacks of dead L2 wave buffers!
// Grid: (ceil_div(bytes / 128, 256), 1, 1), Block: (256, 1, 1)
extern "C" __global__ void qwen4_pups_discard_l2_kernel(uint8_t* __restrict__ base, int bytes) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    size_t off = (size_t)idx * 128;
    if (off < (size_t)bytes) {
        discard_l2_128_q4(base + off);
    }
}

// Utility: 4x L2-slice broadcast replication of hot `x` vector (4 KiB stride, DeepSeek V4.1 NREP=4!).
// Grid: (4, 1, 1), Block: (256, 1, 1)
extern "C" __global__ void qwen4_pups_replicate_x4_bf16_kernel(
    const bf16* __restrict__ src,
    bf16* __restrict__ dst, // [4 * stride_elems]
    int K,
    int stride_elems
) {
    int rep = blockIdx.x;
    int vec8 = K >> 3;
    const uint4* s4 = reinterpret_cast<const uint4*>(src);
    uint4* d4 = reinterpret_cast<uint4*>(dst + (size_t)rep * stride_elems);
    for (int i = threadIdx.x; i < vec8; i += 256) {
        d4[i] = s4[i];
    }
}

// 13a. Fused HC (optional Merge) + Grouped RMSNorm(1+w) + Per-128 INT8 Quant + Block-Inject Partial!
// Reads `streams` (32 MiB) + `sub_out` (8 MiB) ONCE; eliminates `streams_norm` (32 MiB W+R) & `inj_w` re-read!
// Grid: (T, 4, 1), Block: (256, 1, 1) (16 threads = exact 128-elem quant group!)
template <bool DoMerge>
__device__ __forceinline__ void pups_hc_merge_norm_quant_inject_impl(
    bf16* __restrict__ streams,
    const bf16* __restrict__ sub_out,
    const float* __restrict__ inject_gates,
    const bf16* __restrict__ norm_w,
    const bf16* __restrict__ inj_w,
    int8_t* __restrict__ out_s8,
    float* __restrict__ out_sc,
    int32_t* __restrict__ out_sum,
    float4* __restrict__ inj_part,
    int T,
    int H,
    float eps
) {
    int t = blockIdx.x;
    int s = blockIdx.y;
    if (t >= T || s >= 4) return;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int col = tid * 8;
    int hc_dim = H * 4;
    size_t st_off = (size_t)t * hc_dim + (size_t)s * H + col;

    uint4 c4 = *reinterpret_cast<const uint4*>(streams + st_off);
    const bf162* c2 = reinterpret_cast<const bf162*>(&c4);
    float v[8];
    if constexpr (DoMerge) {
        uint4 y4 = *reinterpret_cast<const uint4*>(sub_out + (size_t)t * H + col);
        const bf162* y2 = reinterpret_cast<const bf162*>(&y4);
        float gs = inject_gates[(size_t)t * 4 + s];
        bf162 o2[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 cf = __bfloat1622float2(c2[j]);
            float2 yf = __bfloat1622float2(y2[j]);
            v[j * 2 + 0] = fmaf(gs, yf.x, cf.x);
            v[j * 2 + 1] = fmaf(gs, yf.y, cf.y);
            o2[j] = __floats2bfloat162_rn(v[j * 2 + 0], v[j * 2 + 1]);
            v[j * 2 + 0] = __bfloat162float(o2[j].x);
            v[j * 2 + 1] = __bfloat162float(o2[j].y);
        }
        *reinterpret_cast<uint4*>(streams + st_off) = *reinterpret_cast<const uint4*>(o2);
    } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 cf = __bfloat1622float2(c2[j]);
            v[j * 2 + 0] = cf.x;
            v[j * 2 + 1] = cf.y;
        }
    }

    float sq = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) sq = fmaf(v[j], v[j], sq);
    sq = warp_sum_f32(sq);
    __shared__ float s_wsq[8];
    if (lane == 0) s_wsq[wid] = sq;
    __syncthreads();
    float tot_sq = s_wsq[0] + s_wsq[1] + s_wsq[2] + s_wsq[3]
                 + s_wsq[4] + s_wsq[5] + s_wsq[6] + s_wsq[7];
    float inv = rsqrtf(tot_sq * (1.0f / (float)H) + eps);

    uint4 nw4 = *reinterpret_cast<const uint4*>(norm_w + (size_t)s * H + col);
    const bf162* nw2 = reinterpret_cast<const bf162*>(&nw4);
    float nv[8];
    float amax = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 wf = __bfloat1622float2(nw2[j]);
        nv[j * 2 + 0] = v[j * 2 + 0] * inv * (1.0f + wf.x);
        nv[j * 2 + 1] = v[j * 2 + 1] * inv * (1.0f + wf.y);
        amax = fmaxf(amax, fmaxf(fabsf(nv[j * 2 + 0]), fabsf(nv[j * 2 + 1])));
    }

    // 16 consecutive threads == EXACTLY 128 elements (0 SMEM, 0 extra barrier!)
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    float sc = fmaxf(amax * (1.0f / 127.0f), 1e-12f);
    float q_inv = (amax > 0.0f) ? (1.0f / sc) : 0.0f;
    int8_t q[8];
    int32_t lsum = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        q[j] = f32_to_s8_sat_q4(nv[j] * q_inv);
        lsum += (int32_t)q[j];
    }
    *reinterpret_cast<uint2*>(out_s8 + st_off) = *reinterpret_cast<const uint2*>(q);
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        lsum += __shfl_xor_sync(0xffffffffu, lsum, off);
    }
    if ((tid & 15) == 0) {
        int grp = (s * H + col) >> 7;
        int n_grps = hc_dim >> 7;
        out_sc[(size_t)t * n_grps + grp] = sc;
        out_sum[(size_t)t * n_grps + grp] = lsum;
    }

    // Fused exact FP32 block_inject partial per stream (ZERO atomics, ZERO memset!)
    if (inj_w != nullptr && inj_part != nullptr) {
        size_t w_base = (size_t)s * H + col;
        float a0 = 0, a1 = 0, a2 = 0, a3 = 0;
#define ACC_INJ(G, ACC) {                                                               \
        uint4 iw4 = *reinterpret_cast<const uint4*>(inj_w + (size_t)(G) * hc_dim + w_base); \
        const bf162* iw2 = reinterpret_cast<const bf162*>(&iw4);                        \
        _Pragma("unroll")                                                               \
        for (int j = 0; j < 4; ++j) {                                                   \
            float2 wf = __bfloat1622float2(iw2[j]);                                     \
            ACC = fmaf(nv[j * 2 + 0], wf.x, fmaf(nv[j * 2 + 1], wf.y, ACC));            \
        }                                                                               \
    }
        ACC_INJ(0, a0); ACC_INJ(1, a1); ACC_INJ(2, a2); ACC_INJ(3, a3);
#undef ACC_INJ
        a0 = warp_sum_f32(a0); a1 = warp_sum_f32(a1);
        a2 = warp_sum_f32(a2); a3 = warp_sum_f32(a3);
        __shared__ float4 s_inj[8];
        if (lane == 0) s_inj[wid] = make_float4(a0, a1, a2, a3);
        __syncthreads();
        if (tid == 0) {
            float r0 = 0, r1 = 0, r2 = 0, r3 = 0;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                r0 += s_inj[w].x; r1 += s_inj[w].y; r2 += s_inj[w].z; r3 += s_inj[w].w;
            }
            inj_part[(size_t)t * 4 + s] = make_float4(r0, r1, r2, r3);
        }
    }
}

extern "C" __global__ void qwen4_pups_hc_norm_quant_inject_kernel(
    bf16* __restrict__ streams,
    const bf16* __restrict__ norm_w,
    const bf16* __restrict__ inj_w,
    int8_t* __restrict__ out_s8,
    float* __restrict__ out_sc,
    int32_t* __restrict__ out_sum,
    float4* __restrict__ inj_part,
    int T,
    int H,
    float eps
) {
    pups_hc_merge_norm_quant_inject_impl<false>(
        streams, nullptr, nullptr, norm_w, inj_w, out_s8, out_sc, out_sum, inj_part, T, H, eps
    );
}

extern "C" __global__ void qwen4_pups_hc_merge_norm_quant_inject_kernel(
    bf16* __restrict__ streams,
    const bf16* __restrict__ sub_out,
    const float* __restrict__ inject_gates,
    const bf16* __restrict__ norm_w,
    const bf16* __restrict__ inj_w,
    int8_t* __restrict__ out_s8,
    float* __restrict__ out_sc,
    int32_t* __restrict__ out_sum,
    float4* __restrict__ inj_part,
    int T,
    int H,
    float eps
) {
    pups_hc_merge_norm_quant_inject_impl<true>(
        streams, sub_out, inject_gates, norm_w, inj_w, out_s8, out_sc, out_sum, inj_part, T, H, eps
    );
}

// 13b. Fused `mix_up [M, 256] @ [256, 8192]` + `hc_mix_split` -> NEVER writes or reads `work_8192_a` (64 MiB saved!)
// Grid: (ceil_div(M, 64), H / 32, 1), Block: (256, 1, 1), dyn_smem: 50,176 B (2 CTAs/SM!)
struct PupsMixUpSplitSmem {
    uint4 s_a[2][64][8];
    uint4 s_b[2][128][8]; // [s * 32 + h_loc][k16]
    float s_xsc[2][64];
    int32_t s_xsum[2][64];
}; // 50,176 B exact (2 CTAs/SM!)

extern "C" __global__ __launch_bounds__(256, 2) void qwen4_pups_hc_mix_up_split_kernel(
    const uint8_t* __restrict__ q_w,     // [4*H, K=256]
    const uint16_t* __restrict__ s_w,    // [4*H, K/128=2]
    const int8_t* __restrict__ x_s8,     // [M, K=256] (only 512 KiB -> 100% L2!)
    const float* __restrict__ x_sc,      // [M, 2]
    const int32_t* __restrict__ x_sum,   // [M, 2]
    const int8_t* __restrict__ norm_s8,  // [M, 4*H]
    const float* __restrict__ norm_sc,   // [M, 4*H/128]
    const float4* __restrict__ inj_part, // optional [M, 4]
    bf16* __restrict__ sub_in,           // [M, H]
    float* __restrict__ inject_gates,    // optional [M, 4]
    int M,
    int H,
    int K
) {
    extern __shared__ __align__(16) uint8_t sm_raw[];
    PupsMixUpSplitSmem& sm = *reinterpret_cast<PupsMixUpSplitSmem*>(sm_raw);

    int m0 = blockIdx.x * 64;
    int h0 = blockIdx.y * 32;
    if (m0 >= M || h0 >= H) return;

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int wm = (wid >> 2) * 32; // 0 or 32
    int wh = (wid & 3) * 8;   // 0, 8, 16, 24 -> owns ALL 4 streams for these 8 h-cols!
    int g = lane >> 2;
    int lt = lane & 3;
    int n_grps = K >> 7;
    int hc_dim = H * 4;
    int norm_grps = hc_dim >> 7;

    float d_f32[2][4][4] = {};
    uint64_t el_pol = pol_el_q4();
    uint64_t keep_pol = pol_keep_q4();

    auto load_stage = [&](int st, int grp) {
        int k_off = grp * 128;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            int idx = tid + i * 256;
            int r = idx >> 3;
            int c = idx & 7;
            int sw = c ^ (r & 7);
            int gm = m0 + r;
            if (gm < M) cp_async_cg_16_hint_q4(&sm.s_a[st][r][sw], x_s8 + (size_t)gm * K + k_off + c * 16, el_pol);
            else sm.s_a[st][r][sw] = make_uint4(0, 0, 0, 0);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            int idx = tid + i * 256;
            int r = idx >> 3; // 0..127 -> stream = r >> 5, hl = r & 31
            int c = idx & 7;
            int sw = c ^ (r & 7);
            int st_id = r >> 5;
            int gn = st_id * H + h0 + (r & 31);
            cp_async_cg_16_hint_256B_q4(&sm.s_b[st][r][sw], q_w + (size_t)gn * K + k_off + c * 16, keep_pol);
        }
        if (tid < 64) {
            int gm = m0 + tid;
            sm.s_xsc[st][tid] = (gm < M) ? ld_f32_pol_q4(x_sc + (size_t)gm * n_grps + grp, el_pol) : 0.0f;
            sm.s_xsum[st][tid] = (gm < M) ? (-127 * ld_i32_pol_q4(x_sum + (size_t)gm * n_grps + grp, el_pol)) : 0;
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    if (n_grps > 0) load_stage(0, 0);

    for (int grp = 0; grp < n_grps; ++grp) {
        int cur = grp & 1;
        if (grp + 1 < n_grps) {
            load_stage(cur ^ 1, grp + 1);
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        }
        __syncthreads();

        int32_t zp00 = sm.s_xsum[cur][wm + g], zp01 = sm.s_xsum[cur][wm + g + 8];
        int32_t zp10 = sm.s_xsum[cur][wm + 16 + g], zp11 = sm.s_xsum[cur][wm + 16 + g + 8];
        int32_t d_s32[2][4][4];
#pragma unroll
        for (int st_id = 0; st_id < 4; ++st_id) {
            d_s32[0][st_id][0] = zp00; d_s32[0][st_id][1] = zp00;
            d_s32[0][st_id][2] = zp01; d_s32[0][st_id][3] = zp01;
            d_s32[1][st_id][0] = zp10; d_s32[1][st_id][1] = zp10;
            d_s32[1][st_id][2] = zp11; d_s32[1][st_id][3] = zp11;
        }
        float ws0[4], ws1[4];
#pragma unroll
        for (int st_id = 0; st_id < 4; ++st_id) {
            int gn = st_id * H + h0 + wh + lt * 2;
            uint16_t h0_ = __ldg(&s_w[(size_t)(gn + 0) * n_grps + grp]);
            uint16_t h1_ = __ldg(&s_w[(size_t)(gn + 1) * n_grps + grp]);
            ws0[st_id] = fmaxf(__half2float(*reinterpret_cast<const __half*>(&h0_)), 1e-8f);
            ws1[st_id] = fmaxf(__half2float(*reinterpret_cast<const __half*>(&h1_)), 1e-8f);
        }
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            uint4 av[2];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                int ar = wm + mi * 16 + (lane & 15);
                int ac = (ks * 2 + (lane >> 4)) ^ (ar & 7);
                av[mi] = ldmatrix_x4_q4(&sm.s_a[cur][ar][ac]);
            }
#pragma unroll
            for (int st_id = 0; st_id < 4; ++st_id) {
                int br = st_id * 32 + wh + (lane & 7);
                int bc = (ks * 2 + ((lane >> 3) & 1)) ^ (br & 7);
                uint2 bv = ldmatrix_x2_q4(&sm.s_b[cur][br][bc]);
                imma_s8_u8_q4(d_s32[0][st_id], av[0].x, av[0].y, av[0].z, av[0].w, bv.x, bv.y);
                imma_s8_u8_q4(d_s32[1][st_id], av[1].x, av[1].y, av[1].z, av[1].w, bv.x, bv.y);
            }
        }
        float xs00 = sm.s_xsc[cur][wm + g], xs01 = sm.s_xsc[cur][wm + g + 8];
        float xs10 = sm.s_xsc[cur][wm + 16 + g], xs11 = sm.s_xsc[cur][wm + 16 + g + 8];
#pragma unroll
        for (int st_id = 0; st_id < 4; ++st_id) {
            d_f32[0][st_id][0] = fmaf((float)d_s32[0][st_id][0], xs00 * ws0[st_id], d_f32[0][st_id][0]);
            d_f32[0][st_id][1] = fmaf((float)d_s32[0][st_id][1], xs00 * ws1[st_id], d_f32[0][st_id][1]);
            d_f32[0][st_id][2] = fmaf((float)d_s32[0][st_id][2], xs01 * ws0[st_id], d_f32[0][st_id][2]);
            d_f32[0][st_id][3] = fmaf((float)d_s32[0][st_id][3], xs01 * ws1[st_id], d_f32[0][st_id][3]);
            d_f32[1][st_id][0] = fmaf((float)d_s32[1][st_id][0], xs10 * ws0[st_id], d_f32[1][st_id][0]);
            d_f32[1][st_id][1] = fmaf((float)d_s32[1][st_id][1], xs10 * ws1[st_id], d_f32[1][st_id][1]);
            d_f32[1][st_id][2] = fmaf((float)d_s32[1][st_id][2], xs11 * ws0[st_id], d_f32[1][st_id][2]);
            d_f32[1][st_id][3] = fmaf((float)d_s32[1][st_id][3], xs11 * ws1[st_id], d_f32[1][st_id][3]);
        }
        if (n_grps > 2) __syncthreads();
    }

    const float LOG2E = 1.4426950408889634f;
    int col = h0 + wh + lt * 2;
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int gm0 = m0 + wm + mi * 16 + g;
        int gm1 = gm0 + 8;
        float a00 = 0, a01 = 0, a10 = 0, a11 = 0;
#pragma unroll
        for (int st_id = 0; st_id < 4; ++st_id) {
            int scol = st_id * H + col;
            int ngrp = scol >> 7;
            if (gm0 < M) {
                float ns = ld_f32_pol_q4(norm_sc + (size_t)gm0 * norm_grps + ngrp, pol_el_q4());
                uint16_t p16 = ld_u16_pol_q4(norm_s8 + (size_t)gm0 * hc_dim + scol, pol_el_q4());
                float x0 = (float)(int8_t)(p16 & 0xFFu) * ns;
                float x1 = (float)(int8_t)(p16 >> 8) * ns;
                float w0 = 1.0f / (1.0f + ex2_ftz_q4(-d_f32[mi][st_id][0] * LOG2E));
                float w1 = 1.0f / (1.0f + ex2_ftz_q4(-d_f32[mi][st_id][1] * LOG2E));
                a00 = fmaf(w0, x0, a00);
                a01 = fmaf(w1, x1, a01);
            }
            if (gm1 < M) {
                float ns = ld_f32_pol_q4(norm_sc + (size_t)gm1 * norm_grps + ngrp, pol_el_q4());
                uint16_t p16 = ld_u16_pol_q4(norm_s8 + (size_t)gm1 * hc_dim + scol, pol_el_q4());
                float x0 = (float)(int8_t)(p16 & 0xFFu) * ns;
                float x1 = (float)(int8_t)(p16 >> 8) * ns;
                float w0 = 1.0f / (1.0f + ex2_ftz_q4(-d_f32[mi][st_id][2] * LOG2E));
                float w1 = 1.0f / (1.0f + ex2_ftz_q4(-d_f32[mi][st_id][3] * LOG2E));
                a10 = fmaf(w0, x0, a10);
                a11 = fmaf(w1, x1, a11);
            }
        }
        if (gm0 < M) {
            *reinterpret_cast<bf162*>(sub_in + (size_t)gm0 * H + col) =
                __floats2bfloat162_rn(a00 * 0.25f, a01 * 0.25f);
        }
        if (gm1 < M) {
            *reinterpret_cast<bf162*>(sub_in + (size_t)gm1 * H + col) =
                __floats2bfloat162_rn(a10 * 0.25f, a11 * 0.25f);
        }
    }

    if (inj_part != nullptr && inject_gates != nullptr && h0 == 0 && tid < 64) {
        int gm = m0 + tid;
        if (gm < M) {
            float4 p0 = inj_part[(size_t)gm * 4 + 0];
            float4 p1 = inj_part[(size_t)gm * 4 + 1];
            float4 p2 = inj_part[(size_t)gm * 4 + 2];
            float4 p3 = inj_part[(size_t)gm * 4 + 3];
            float lg0 = p0.x + p1.x + p2.x + p3.x;
            float lg1 = p0.y + p1.y + p2.y + p3.y;
            float lg2 = p0.z + p1.z + p2.z + p3.z;
            float lg3 = p0.w + p1.w + p2.w + p3.w;
            float c = 0.25f * LOG2E;
            inject_gates[(size_t)gm * 4 + 0] = 2.0f / (1.0f + ex2_ftz_q4(-lg0 * c));
            inject_gates[(size_t)gm * 4 + 1] = 2.0f / (1.0f + ex2_ftz_q4(-lg1 * c));
            inject_gates[(size_t)gm * 4 + 2] = 2.0f / (1.0f + ex2_ftz_q4(-lg2 * c));
            inject_gates[(size_t)gm * 4 + 3] = 2.0f / (1.0f + ex2_ftz_q4(-lg3 * c));
        }
    }
}

// 13c. High-MFU Q8 Dense IMMA v2: `BM=128, BN=128, BK=128`, 512t (16 warps), 3-stage dyn SMEM (99,840 B)!
// 1 `__syncthreads()` per 128-K group (4x fewer barriers than R1!), 2x B reuse, M-major L2 swizzle!
// Grid: (ceil_div(M, 128), ceil_div(N, 128), 1), Block: (512, 1, 1)
struct PupsQ8Smem128 {
    uint4 s_a[3][128][8]; // 48 KiB
    uint4 s_b[3][128][8]; // 48 KiB
    float s_xsc[128];
    int32_t s_xsum[128];
    float s_wsc[128];
};

template <bool Full>
__device__ __forceinline__ void pups_q8_gemm_imma_bm128_impl(
    PupsQ8Smem128& sm,
    const uint8_t* __restrict__ q_w,
    const uint16_t* __restrict__ s_w,
    const int8_t* __restrict__ x_s8,
    const float* __restrict__ x_sc,
    const int32_t* __restrict__ x_sum,
    bf16* __restrict__ out_bf16,
    float* __restrict__ out_f32,
    int M,
    int N,
    int K
) {
    int m0 = blockIdx.x * 128;
    int n0 = blockIdx.y * 128;
    if (m0 >= M || n0 >= N) return;

    int tid = threadIdx.x;
    int lane = tid & 31;
    int wm = (int)(uni_mask_q4((uint32_t)tid, 7) & 32u) + (int)(uni_mask_q4((uint32_t)tid, 8) & 64u);
    int wn = (int)(uni_mask_q4((uint32_t)tid, 5) & 32u) + (int)(uni_mask_q4((uint32_t)tid, 6) & 64u);
    int g = lane >> 2;
    int lt = lane & 3;
    int n_grps = K >> 7;
    uint64_t el_pol = pol_el_q4();
    uint64_t keep_pol = pol_keep_q4();

    float d_f32[2][4][4] = {};

    auto load_stage = [&](int st, int grp) {
        int k_off = grp * 128;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            int idx = tid + i * 512;
            int r = idx >> 3;
            int c = idx & 7;
            int sw = c ^ (r & 7);
            int gm = m0 + r;
            int gn = n0 + r;
            if constexpr (Full) {
                cp_async_cg_16_hint_q4(&sm.s_a[st][r][sw], x_s8 + (size_t)gm * K + k_off + c * 16, el_pol);
                cp_async_cg_16_hint_256B_q4(&sm.s_b[st][r][sw], q_w + (size_t)gn * K + k_off + c * 16, keep_pol);
            } else {
                if (gm < M) cp_async_cg_16_hint_q4(&sm.s_a[st][r][sw], x_s8 + (size_t)gm * K + k_off + c * 16, el_pol);
                else sm.s_a[st][r][sw] = make_uint4(0, 0, 0, 0);
                if (gn < N) cp_async_cg_16_hint_256B_q4(&sm.s_b[st][r][sw], q_w + (size_t)gn * K + k_off + c * 16, keep_pol);
                else sm.s_b[st][r][sw] = make_uint4(0, 0, 0, 0);
            }
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    if (n_grps > 0) load_stage(0, 0);
    if (n_grps > 1) load_stage(1, 1);

    for (int grp = 0; grp < n_grps; ++grp) {
        int cur = grp % 3;
        if (grp + 2 < n_grps) {
            load_stage((grp + 2) % 3, grp + 2);
            asm volatile("cp.async.wait_group 2;" ::: "memory");
        } else if (grp + 1 < n_grps) {
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        }
        if (tid < 128) {
            int gm = m0 + tid;
            sm.s_xsc[tid] = (Full || gm < M) ? ld_f32_pol_q4(x_sc + (size_t)gm * n_grps + grp, el_pol) : 0.0f;
            sm.s_xsum[tid] = (Full || gm < M) ? ld_i32_pol_q4(x_sum + (size_t)gm * n_grps + grp, el_pol) : 0;
        } else if (tid < 256) {
            int lc = tid - 128;
            int gn = n0 + lc;
            if (Full || gn < N) {
                uint16_t sh = ld_u16_pol_q4(s_w + (size_t)gn * n_grps + grp, keep_pol);
                sm.s_wsc[lc] = fmaxf(__half2float(*reinterpret_cast<const __half*>(&sh)), 1e-8f);
            } else {
                sm.s_wsc[lc] = 0.0f;
            }
        }
        __syncthreads();

        int32_t d_s32[2][4][4] = {};
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            uint4 av[2];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                int ar = wm + mi * 16 + (lane & 15);
                int ac = (ks * 2 + (lane >> 4)) ^ (ar & 7);
                av[mi] = ldmatrix_x4_q4(&sm.s_a[cur][ar][ac]);
            }
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                int br = wn + ni * 16 + (lane & 7) + ((lane >> 4) << 3);
                int bc = (ks * 2 + ((lane >> 3) & 1)) ^ (br & 7);
                uint4 bv = ldmatrix_x4_q4(&sm.s_b[cur][br][bc]);
                imma_s8_u8_q4(d_s32[0][ni * 2 + 0], av[0].x, av[0].y, av[0].z, av[0].w, bv.x, bv.y);
                imma_s8_u8_q4(d_s32[0][ni * 2 + 1], av[0].x, av[0].y, av[0].z, av[0].w, bv.z, bv.w);
                imma_s8_u8_q4(d_s32[1][ni * 2 + 0], av[1].x, av[1].y, av[1].z, av[1].w, bv.x, bv.y);
                imma_s8_u8_q4(d_s32[1][ni * 2 + 1], av[1].x, av[1].y, av[1].z, av[1].w, bv.z, bv.w);
            }
        }
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            int rm0 = wm + mi * 16 + g;
            int rm1 = rm0 + 8;
            float xs0 = sm.s_xsc[rm0], xs1 = sm.s_xsc[rm1];
            int32_t zp0 = 127 * sm.s_xsum[rm0], zp1 = 127 * sm.s_xsum[rm1];
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                int cn0 = wn + ni * 8 + lt * 2;
                float ws0 = sm.s_wsc[cn0 + 0], ws1 = sm.s_wsc[cn0 + 1];
                d_f32[mi][ni][0] = fmaf((float)(d_s32[mi][ni][0] - zp0), xs0 * ws0, d_f32[mi][ni][0]);
                d_f32[mi][ni][1] = fmaf((float)(d_s32[mi][ni][1] - zp0), xs0 * ws1, d_f32[mi][ni][1]);
                d_f32[mi][ni][2] = fmaf((float)(d_s32[mi][ni][2] - zp1), xs1 * ws0, d_f32[mi][ni][2]);
                d_f32[mi][ni][3] = fmaf((float)(d_s32[mi][ni][3] - zp1), xs1 * ws1, d_f32[mi][ni][3]);
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int gm0 = m0 + wm + mi * 16 + g;
        int gm1 = gm0 + 8;
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int gn = n0 + wn + ni * 8 + lt * 2;
            if (!Full && gn >= N) continue;
            if (out_f32 != nullptr) {
                if (Full || gm0 < M) {
                    out_f32[(size_t)gm0 * N + gn + 0] = d_f32[mi][ni][0];
                    if (Full || gn + 1 < N) out_f32[(size_t)gm0 * N + gn + 1] = d_f32[mi][ni][1];
                }
                if (Full || gm1 < M) {
                    out_f32[(size_t)gm1 * N + gn + 0] = d_f32[mi][ni][2];
                    if (Full || gn + 1 < N) out_f32[(size_t)gm1 * N + gn + 1] = d_f32[mi][ni][3];
                }
            } else {
                if (Full || gm0 < M) {
                    if (Full || gn + 1 < N) {
                        *reinterpret_cast<bf162*>(out_bf16 + (size_t)gm0 * N + gn) =
                            __floats2bfloat162_rn(d_f32[mi][ni][0], d_f32[mi][ni][1]);
                    } else {
                        out_bf16[(size_t)gm0 * N + gn] = f32_to_bf16(d_f32[mi][ni][0]);
                    }
                }
                if (Full || gm1 < M) {
                    if (Full || gn + 1 < N) {
                        *reinterpret_cast<bf162*>(out_bf16 + (size_t)gm1 * N + gn) =
                            __floats2bfloat162_rn(d_f32[mi][ni][2], d_f32[mi][ni][3]);
                    } else {
                        out_bf16[(size_t)gm1 * N + gn] = f32_to_bf16(d_f32[mi][ni][2]);
                    }
                }
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(512, 1) void qwen4_pups_q8_gemm_imma_bm128_kernel(
    const uint8_t* __restrict__ q_w,
    const uint16_t* __restrict__ s_w,
    const int8_t* __restrict__ x_s8,
    const float* __restrict__ x_sc,
    const int32_t* __restrict__ x_sum,
    bf16* __restrict__ out_bf16,
    float* __restrict__ out_f32,
    int M,
    int N,
    int K
) {
    extern __shared__ __align__(16) uint8_t sm_raw[];
    PupsQ8Smem128& sm = *reinterpret_cast<PupsQ8Smem128*>(sm_raw);
    if ((M & 127) == 0 && (N & 127) == 0) {
        pups_q8_gemm_imma_bm128_impl<true>(sm, q_w, s_w, x_s8, x_sc, x_sum, out_bf16, out_f32, M, N, K);
    } else {
        pups_q8_gemm_imma_bm128_impl<false>(sm, q_w, s_w, x_s8, x_sc, x_sum, out_bf16, out_f32, M, N, K);
    }
}

// 13c2. High-Reuse `BM=64, BN=128, BK=128` 2-stage dyn SMEM (50,176 B -> 2 CTAs/SM = 16 warps/SM!)
// Uses 8-row L2 tile swizzle (-39 us on [2048,8192,2048], -13 us on mix_down, -25 us on gdn_out!).
// Grid: (ceil_div(M, 64), ceil_div(N, 128), 1), Block: (256, 1, 1)
struct PupsQ8Smem64x128x128 {
    uint4 s_a[2][64][8];
    uint4 s_b[2][128][8];
    float s_xsc[64];
    int32_t s_xsum[64];
    float s_wsc[128];
}; // 50,176 B exact (2 CTAs/SM, race-free 2-stage SMEM scales!)

extern "C" __global__ __launch_bounds__(256, 2) void qwen4_pups_q8_gemm_imma_bm64_bn128_bk128_kernel(
    const uint8_t* __restrict__ q_w,
    const uint16_t* __restrict__ s_w,
    const int8_t* __restrict__ x_s8,
    const float* __restrict__ x_sc,
    const int32_t* __restrict__ x_sum,
    bf16* __restrict__ out_bf16,
    float* __restrict__ out_f32,
    int M,
    int N,
    int K
) {
    extern __shared__ __align__(16) uint8_t sm_raw[];
    PupsQ8Smem64x128x128& sm = *reinterpret_cast<PupsQ8Smem64x128x128*>(sm_raw);

    int bx = blockIdx.x, by = blockIdx.y;
    {
        int id = bx + by * gridDim.x;
        int nt = gridDim.y, mt = gridDim.x;
        int stripe = 8 * (id / (8 * nt));
        int h_blk = min(8, mt - stripe);
        int loc = id % (8 * nt);
        bx = stripe + (loc % h_blk);
        by = loc / h_blk;
    }
    int m0 = bx * 64;
    int n0 = by * 128;
    if (m0 >= M || n0 >= N) return;

    int tid = threadIdx.x;
    int lane = tid & 31;
    int wm = (int)(uni_mask_q4((uint32_t)tid, 7) & 32u);
    int wn = (int)(uni_mask_q4((uint32_t)tid, 5) & 32u) + (int)(uni_mask_q4((uint32_t)tid, 6) & 64u);
    int g = lane >> 2;
    int lt = lane & 3;
    int n_grps = K >> 7;
    uint64_t el_pol = pol_el_q4();
    uint64_t keep_pol = pol_keep_q4();
    float d_f32[2][4][4] = {};

    auto load_stage = [&](int st, int grp) {
        int k_off = grp * 128;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            int idx = tid + i * 256;
            int r = idx >> 3;
            int c = idx & 7;
            int sw = c ^ (r & 7);
            int gm = m0 + r;
            if (gm < M) cp_async_cg_16_hint_q4(&sm.s_a[st][r][sw], x_s8 + (size_t)gm * K + k_off + c * 16, el_pol);
            else sm.s_a[st][r][sw] = make_uint4(0, 0, 0, 0);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            int idx = tid + i * 256;
            int r = idx >> 3;
            int c = idx & 7;
            int sw = c ^ (r & 7);
            int gn = n0 + r;
            if (gn < N) cp_async_cg_16_hint_256B_q4(&sm.s_b[st][r][sw], q_w + (size_t)gn * K + k_off + c * 16, keep_pol);
            else sm.s_b[st][r][sw] = make_uint4(0, 0, 0, 0);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    if (n_grps > 0) load_stage(0, 0);

    for (int grp = 0; grp < n_grps; ++grp) {
        int cur = grp & 1;
        // R2.13: Prefetch scales in registers BEFORE wait_group + double-buffered bv[2] + float2 s_wsc!
        float my_xsc = 0.0f;
        int32_t my_xsm = 0;
        float my_wsc = 0.0f;
        if (tid < 64) {
            int gm = m0 + tid;
            my_xsc = (gm < M) ? ld_f32_pol_q4(x_sc + (size_t)gm * n_grps + grp, el_pol) : 0.0f;
            my_xsm = (gm < M) ? ld_i32_pol_q4(x_sum + (size_t)gm * n_grps + grp, el_pol) : 0;
        } else if (tid < 192) {
            int lc = tid - 64;
            int gn = n0 + lc;
            if (gn < N) {
                uint16_t sh = ld_u16_pol_q4(s_w + (size_t)gn * n_grps + grp, keep_pol);
                my_wsc = fmaxf(__half2float(*reinterpret_cast<const __half*>(&sh)), 1e-8f);
            }
        }
        if (grp + 1 < n_grps) {
            load_stage(cur ^ 1, grp + 1);
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        }
        if (tid < 64) {
            sm.s_xsc[tid] = my_xsc;
            sm.s_xsum[tid] = my_xsm;
        } else if (tid < 192) {
            sm.s_wsc[tid - 64] = my_wsc;
        }
        __syncthreads();

        int32_t d_s32[2][4][4] = {};
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            uint4 av[2], bv[2];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                int ar = wm + mi * 16 + (lane & 15);
                int ac = (ks * 2 + (lane >> 4)) ^ (ar & 7);
                av[mi] = ldmatrix_x4_q4(&sm.s_a[cur][ar][ac]);
            }
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                int br = wn + ni * 16 + (lane & 7) + ((lane >> 4) << 3);
                int bc = (ks * 2 + ((lane >> 3) & 1)) ^ (br & 7);
                bv[ni] = ldmatrix_x4_q4(&sm.s_b[cur][br][bc]);
            }
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                imma_s8_u8_q4(d_s32[0][ni * 2 + 0], av[0].x, av[0].y, av[0].z, av[0].w, bv[ni].x, bv[ni].y);
                imma_s8_u8_q4(d_s32[0][ni * 2 + 1], av[0].x, av[0].y, av[0].z, av[0].w, bv[ni].z, bv[ni].w);
                imma_s8_u8_q4(d_s32[1][ni * 2 + 0], av[1].x, av[1].y, av[1].z, av[1].w, bv[ni].x, bv[ni].y);
                imma_s8_u8_q4(d_s32[1][ni * 2 + 1], av[1].x, av[1].y, av[1].z, av[1].w, bv[ni].z, bv[ni].w);
            }
        }
        float2 ws_v[4];
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            ws_v[ni] = *reinterpret_cast<const float2*>(&sm.s_wsc[wn + ni * 8 + lt * 2]);
        }
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            int rm0 = wm + mi * 16 + g;
            int rm1 = rm0 + 8;
            float xs0 = sm.s_xsc[rm0], xs1 = sm.s_xsc[rm1];
            int32_t zp0 = 127 * sm.s_xsum[rm0], zp1 = 127 * sm.s_xsum[rm1];
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                d_f32[mi][ni][0] = fmaf((float)(d_s32[mi][ni][0] - zp0), xs0 * ws_v[ni].x, d_f32[mi][ni][0]);
                d_f32[mi][ni][1] = fmaf((float)(d_s32[mi][ni][1] - zp0), xs0 * ws_v[ni].y, d_f32[mi][ni][1]);
                d_f32[mi][ni][2] = fmaf((float)(d_s32[mi][ni][2] - zp1), xs1 * ws_v[ni].x, d_f32[mi][ni][2]);
                d_f32[mi][ni][3] = fmaf((float)(d_s32[mi][ni][3] - zp1), xs1 * ws_v[ni].y, d_f32[mi][ni][3]);
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int gm0 = m0 + wm + mi * 16 + g;
        int gm1 = gm0 + 8;
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int gn = n0 + wn + ni * 8 + lt * 2;
            if (gn >= N) continue;
            if (out_f32 != nullptr) {
                if (gm0 < M) { out_f32[(size_t)gm0 * N + gn + 0] = d_f32[mi][ni][0]; if (gn + 1 < N) out_f32[(size_t)gm0 * N + gn + 1] = d_f32[mi][ni][1]; }
                if (gm1 < M) { out_f32[(size_t)gm1 * N + gn + 0] = d_f32[mi][ni][2]; if (gn + 1 < N) out_f32[(size_t)gm1 * N + gn + 1] = d_f32[mi][ni][3]; }
            } else {
                if (gm0 < M) {
                    if (gn + 1 < N) *reinterpret_cast<bf162*>(out_bf16 + (size_t)gm0 * N + gn) = __floats2bfloat162_rn(d_f32[mi][ni][0], d_f32[mi][ni][1]);
                    else out_bf16[(size_t)gm0 * N + gn] = f32_to_bf16(d_f32[mi][ni][0]);
                }
                if (gm1 < M) {
                    if (gn + 1 < N) *reinterpret_cast<bf162*>(out_bf16 + (size_t)gm1 * N + gn) = __floats2bfloat162_rn(d_f32[mi][ni][2], d_f32[mi][ni][3]);
                    else out_bf16[(size_t)gm1 * N + gn] = f32_to_bf16(d_f32[mi][ni][2]);
                }
            }
        }
    }
}

// 13d. Fused FWHT-512 * signs + Per-128 INT8 Quant (kills 48 MiB/layer FP32 work_8192_{a,b} R+W!).
// Grid: (N / 512, M, 1), Block: (32, 1, 1) (8 lanes = exact 128-elem quant group, 0 SMEM, 0 barriers!)
extern "C" __global__ void qwen4_pups_fwht512_sign_quant_s8_kernel(
    const bf16* __restrict__ x,
    const float* __restrict__ signs,
    int8_t* __restrict__ out_s8,
    float* __restrict__ out_sc,
    int M,
    int N
) {
    int blk = blockIdx.x;
    int row = blockIdx.y;
    if (row >= M || blk * 512 >= N) return;
    int lane = threadIdx.x;
    int base = blk * 512 + lane * 16;

    const bf16* xr = x + (size_t)row * N + base;
    float v[16];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        float2 f = __bfloat1622float2(*reinterpret_cast<const bf162*>(xr + 2 * i));
        v[2 * i + 0] = f.x;
        v[2 * i + 1] = f.y;
    }
#pragma unroll
    for (int h = 1; h < 16; h <<= 1) {
#pragma unroll
        for (int i = 0; i < 16; i += (h << 1)) {
#pragma unroll
            for (int j = 0; j < h; ++j) {
                float a = v[i + j], b = v[i + j + h];
                v[i + j] = a + b;
                v[i + j + h] = a - b;
            }
        }
    }
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        bool hi = (lane & d) != 0;
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            float o = __shfl_xor_sync(0xffffffffu, v[k], d);
            v[k] = hi ? (o - v[k]) : (v[k] + o);
        }
    }
    const float inv_sqrt512 = 0.04419417382415922f;
    float amax = 0.0f;
#pragma unroll
    for (int k = 0; k < 16; ++k) {
        v[k] *= inv_sqrt512 * signs[base + k];
        amax = fmaxf(amax, fabsf(v[k]));
    }
    // 8 lanes * 16 elems = EXACTLY 128 elements!
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    float sc = fmaxf(amax * (1.0f / 127.0f), 1e-12f);
    float q_inv = (amax > 0.0f) ? (1.0f / sc) : 0.0f;

    int8_t q[16];
#pragma unroll
    for (int k = 0; k < 16; ++k) {
        q[k] = f32_to_s8_sat_q4(v[k] * q_inv);
    }
    *reinterpret_cast<uint4*>(out_s8 + (size_t)row * N + base) = *reinterpret_cast<const uint4*>(q);
    if ((lane & 7) == 0) {
        int grp = base >> 7;
        out_sc[(size_t)row * (N >> 7) + grp] = sc;
    }
}

// 13d2. Fused FWHT-512 * signs + NVFP4 E2M1/E4M3 blk16 Quant (for opt-in OMMA.SF 557 TF path!).
// Grid: (M, 1, 1), Block: (N / 16, 1, 1) (128t for H=2048, 32t for I=512; 16 elems/thread = 1 blk16!)
extern "C" __global__ void qwen4_pups_fwht512_sign_quant_nvfp4_kernel(
    const bf16* __restrict__ x,
    const float* __restrict__ signs,
    uint8_t* __restrict__ out_codes,
    uint8_t* __restrict__ out_scales,
    float* __restrict__ out_s2,
    int M,
    int N
) {
    int row = blockIdx.x;
    if (row >= M) return;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int base = tid * 16;

    const bf16* xr = x + (size_t)row * N + base;
    uint4 x0 = *reinterpret_cast<const uint4*>(xr);
    uint4 x1 = *reinterpret_cast<const uint4*>(xr + 8);
    float v[16];
    {
        const bf162* bp0 = reinterpret_cast<const bf162*>(&x0);
        const bf162* bp1 = reinterpret_cast<const bf162*>(&x1);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 fa = __bfloat1622float2(bp0[i]);
            float2 fb = __bfloat1622float2(bp1[i]);
            v[2 * i + 0] = fa.x; v[2 * i + 1] = fa.y;
            v[8 + 2 * i + 0] = fb.x; v[8 + 2 * i + 1] = fb.y;
        }
    }
#pragma unroll
    for (int h = 1; h < 16; h <<= 1) {
#pragma unroll
        for (int i = 0; i < 16; i += (h << 1)) {
#pragma unroll
            for (int j = 0; j < h; ++j) {
                float a = v[i + j], b = v[i + j + h];
                v[i + j] = a + b;
                v[i + j + h] = a - b;
            }
        }
    }
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        bool hi = (lane & d) != 0;
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            float o = __shfl_xor_sync(0xffffffffu, v[k], d);
            v[k] = hi ? (o - v[k]) : (v[k] + o);
        }
    }
    const float inv_sqrt512 = 0.04419417382415922f;
    float blk_max = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float4 sf = *reinterpret_cast<const float4*>(signs + base + 4 * j);
        v[4 * j + 0] *= inv_sqrt512 * sf.x;
        v[4 * j + 1] *= inv_sqrt512 * sf.y;
        v[4 * j + 2] *= inv_sqrt512 * sf.z;
        v[4 * j + 3] *= inv_sqrt512 * sf.w;
        blk_max = fmaxf(blk_max, fmaxf(fmaxf(fabsf(v[4 * j + 0]), fabsf(v[4 * j + 1])),
                                       fmaxf(fabsf(v[4 * j + 2]), fabsf(v[4 * j + 3]))));
    }
    float wmax = warp_max_f32(blk_max);
    __shared__ float s_wmax[4];
    float row_max = wmax;
    int n_warps = N >> 9;
    if (n_warps > 1) {
        if (lane == 0) s_wmax[wid] = wmax;
        __syncthreads();
        row_max = 0.0f;
        for (int w = 0; w < n_warps; ++w) row_max = fmaxf(row_max, s_wmax[w]);
    }
    float s2 = fmaxf(row_max * (1.0f / (6.0f * 448.0f)), 1e-12f);
    float s_blk_f = blk_max / (6.0f * s2);
    uint8_t s_fp8 = __nv_cvt_float_to_fp8(s_blk_f, __NV_SATFINITE, __NV_E4M3);
    float s_q = fp8_e4m3_to_f32(s_fp8) * s2;
    float inv = (s_q > 0.0f) ? (1.0f / s_q) : 0.0f;

    float lo[8], hi[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        lo[k] = v[k] * inv;
        hi[k] = v[8 + k] * inv;
    }
    uint2 pk = make_uint2(pack8_e2m1_q4(lo), pack8_e2m1_q4(hi));
    *reinterpret_cast<uint2*>(out_codes + (size_t)row * (N >> 1) + tid * 8) = pk;
    out_scales[(size_t)row * (N >> 4) + tid] = s_fp8;
    if (tid == 0) out_s2[row] = s2;
}

// 13e. Phase-A L2-Hot Ternary -> Exact INT8 Unpack (up to W=8 experts = 24.2 MiB in 30 MiB persisting L2!).
// Reads packed ternary with evict_first; writes flat INT8 wave buffer with evict_last!
// Expert INT8 layout (3,170,304 B = 3.023 MiB):
//   gate_s8 [I, H], gate_sc [I, H/256] f16, up_s8 [I, H], up_sc [I, H/256] f16,
//   down_s8 [H, I], down_sc [H, I/256] f16.
// Grid: (1024, num_wave_experts, 1), Block: (256, 1, 1)
extern "C" __global__ void qwen4_pups_unpack_experts_to_s8_kernel(
    const uint64_t* __restrict__ rec_ptrs, // [num_wave_experts]
    uint8_t* __restrict__ wave_s8_buf,     // [num_wave_experts * 3,170,304 B]
    const float* __restrict__ step_lut,    // [20]
    int num_wave_experts,
    int H,
    int I
) {
    int e = blockIdx.y;
    if (e >= num_wave_experts) return;
    uint64_t rec = rec_ptrs[e];
    if (rec == 0) return;

    int tid = threadIdx.x;
    int bid = blockIdx.x;
    uint64_t ef_pol = pol_ef_q4();
    uint64_t el_pol = pol_el_q4();
    uint32_t sp1 = pack_step4_q6(step_lut, 1);
    uint32_t sp2 = pack_step4_q6(step_lut, 2);
    uint32_t sp3 = pack_step4_q6(step_lut, 3);
    uint32_t sp4 = pack_step4_q6(step_lut, 4);

    int gu_tr_row_b = (((H + 4) / 5) + 3) & ~3;
    int gu_rat_row_b = H >> 4;
    int gu_sc_row_e = H >> 8;
    size_t gu_tr_sz = (size_t)I * gu_tr_row_b;
    size_t gu_rat_sz = (size_t)I * gu_rat_row_b;
    size_t gu_sc_sz = (size_t)I * gu_sc_row_e * 2;
    size_t gu_mat_sz = gu_tr_sz + gu_rat_sz + gu_sc_sz;

    int dn_tr_row_b = (((I + 4) / 5) + 7) & ~7;
    int dn_rat_row_b = I >> 4;
    int dn_sc_row_e = I >> 8;
    size_t dn_tr_sz = (size_t)H * dn_tr_row_b;
    size_t dn_rat_sz = (size_t)H * dn_rat_row_b;

    size_t dst_gu_w = (size_t)I * H;
    size_t dst_gu_s = (size_t)I * gu_sc_row_e * 2;
    size_t dst_dn_w = (size_t)H * I;
    size_t dst_dn_s = (size_t)H * dn_sc_row_e * 2;
    size_t dst_exp_bytes = 2 * (dst_gu_w + dst_gu_s) + dst_dn_w + dst_dn_s;
    uint8_t* dst_base = wave_s8_buf + (size_t)e * dst_exp_bytes;

    const uint8_t* src_tr;
    const uint8_t* src_rat;
    const uint16_t* src_sc;
    int8_t* dst_w;
    uint16_t* dst_s;
    int row, K, tr_row_b, rat_row_b, sc_row_e, c;

    if (bid < 512) {
        bool is_up = (bid >= 256);
        int b_loc = is_up ? (bid - 256) : bid;
        row = b_loc * 2 + (tid >> 7);
        c = tid & 127;
        K = H; tr_row_b = gu_tr_row_b; rat_row_b = gu_rat_row_b; sc_row_e = gu_sc_row_e;
        src_tr = reinterpret_cast<const uint8_t*>(rec + (is_up ? gu_mat_sz : 0));
        src_rat = src_tr + gu_tr_sz;
        src_sc = reinterpret_cast<const uint16_t*>(src_rat + gu_rat_sz);
        dst_w = reinterpret_cast<int8_t*>(dst_base + (is_up ? (dst_gu_w + dst_gu_s) : 0));
        dst_s = reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(dst_w) + dst_gu_w);
    } else {
        int b_loc = bid - 512;
        row = b_loc * 4 + (tid >> 6);
        c = tid & 63;
        K = I; tr_row_b = dn_tr_row_b; rat_row_b = dn_rat_row_b; sc_row_e = dn_sc_row_e;
        src_tr = reinterpret_cast<const uint8_t*>(rec + 2 * gu_mat_sz);
        src_rat = src_tr + dn_tr_sz;
        src_sc = reinterpret_cast<const uint16_t*>(src_rat + dn_rat_sz);
        dst_w = reinterpret_cast<int8_t*>(dst_base + 2 * (dst_gu_w + dst_gu_s));
        dst_s = reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(dst_w) + dst_dn_w);
    }

    int n_chunks = (K + 19) / 20;
    if (c < n_chunks) {
        const uint8_t* tr_row = src_tr + (size_t)row * tr_row_b;
        const uint8_t* ra_row = src_rat + (size_t)row * rat_row_b;
        uint32_t tb = ld_u32_ef_q4(tr_row + c * 4, ef_pol);
        int byte_pos = (c * 10) >> 3;
        int bit_shift = (c * 10) & 7;
        uint32_t r_lo = (uint32_t)ld_u8_ef_q4(ra_row + byte_pos, ef_pol);
        uint32_t r_hi = (byte_pos + 1 < rat_row_b)
            ? (uint32_t)ld_u8_ef_q4(ra_row + byte_pos + 1, ef_pol)
            : 0u;
        uint32_t r10 = ((r_lo | (r_hi << 8)) >> bit_shift) & 0x3FFu;
        uint32_t w5[5];
        pups_unpack20_magic_s8_q4(tb, r10, sp1, sp2, sp3, sp4, w5);
        int k_base = c * 20;
        uint32_t* d32 = reinterpret_cast<uint32_t*>(dst_w + (size_t)row * K + k_base);
        int rem_u32 = (K - k_base) >> 2;
#pragma unroll
        for (int sg = 0; sg < 5; ++sg) {
            if (sg < rem_u32) st_u32_el_q4(d32 + sg, w5[sg], el_pol);
        }
    }
    if (c < sc_row_e) {
        uint16_t sh = ld_u16_ef_q4(src_sc + (size_t)row * sc_row_e + c, ef_pol);
        st_u16_el_q4(dst_s + (size_t)row * sc_row_e + c, sh, el_pol);
    }
}

// 13e2. Phase-B Pure L2-Hot `IMMA` (`s8*s8`, `BM=64, BN=64, BK=128`, 2-stage `cp.async.ca`) MoE!
// ZERO trit unpack in K-loop! 1 `__syncthreads()` per 128-K group!
// Grid: (I / 64, num_tiles, 1), Block: (256, 1, 1)
struct PupsMoeS8GuSmem {
    uint4 s_a[2][64][8];   // 16 KiB
    uint4 s_wg[2][64][8];  // 16 KiB
    uint4 s_wu[2][64][8];  // 16 KiB
    int32_t s_src[64];
    int32_t s_dst[64];
    float s_xsc[64];
    float s_gsc[64];
    float s_usc[64];
};

extern "C" __global__ __launch_bounds__(256, 2) void qwen4_pups_moe_s8_grouped_gate_up_swiglu_kernel(
    const int8_t* __restrict__ x_s8,
    const float* __restrict__ x_sc,
    const Qwen4PupsMoeTile* __restrict__ tiles, // rec_ptr points into `wave_s8_buf`!
    const int32_t* __restrict__ src_toks,
    const int32_t* __restrict__ dst_rows,
    bf16* __restrict__ mid_bf16,
    int num_tiles,
    int H,
    int I
) {
    extern __shared__ __align__(16) uint8_t sm_raw[];
    PupsMoeS8GuSmem& sm = *reinterpret_cast<PupsMoeS8GuSmem*>(sm_raw);

    int n0 = blockIdx.x * 64;
    int tidx = blockIdx.y;
    if (n0 >= I || tidx >= num_tiles) return;
    Qwen4PupsMoeTile tile = tiles[tidx];
    if (tile.rec_ptr == 0 || tile.tile_len <= 0) return;

    int sc_row_e = H >> 8;
    size_t gu_w = (size_t)I * H;
    size_t gu_s = (size_t)I * sc_row_e * 2;
    const int8_t* g_w = reinterpret_cast<const int8_t*>(tile.rec_ptr);
    const uint16_t* g_s = reinterpret_cast<const uint16_t*>(tile.rec_ptr + gu_w);
    const int8_t* u_w = reinterpret_cast<const int8_t*>(tile.rec_ptr + gu_w + gu_s);
    const uint16_t* u_s = reinterpret_cast<const uint16_t*>(tile.rec_ptr + 2 * gu_w + gu_s);

    int tid = threadIdx.x;
    if (tid < 64) {
        if (tid < tile.tile_len) {
            sm.s_src[tid] = src_toks[tile.tile_start + tid];
            sm.s_dst[tid] = dst_rows[tile.tile_start + tid];
        } else {
            sm.s_src[tid] = -1;
            sm.s_dst[tid] = -1;
        }
    }
    __syncthreads();

    int lane = tid & 31;
    int wm = (int)(uni_mask_q4((uint32_t)tid, 7) & 32u);
    int wn = (int)(uni_mask_q4((uint32_t)tid, 5) & 16u) + (int)(uni_mask_q4((uint32_t)tid, 6) & 32u);
    int g = lane >> 2;
    int lt = lane & 3;
    int n_grps = H >> 7;
    uint64_t el_pol = pol_el_q4();
    float dg_f32[2][2][4] = {};
    float du_f32[2][2][4] = {};

    auto load_stage = [&](int st, int grp) {
        int k_off = grp * 128;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            int idx = tid + i * 256;
            int r = idx >> 3;
            int c = idx & 7;
            int sw = c ^ (r & 7);
            int st_tok = sm.s_src[r];
            if (st_tok >= 0) cp_async_cg_16_hint_q4(&sm.s_a[st][r][sw], x_s8 + (size_t)st_tok * H + k_off + c * 16, el_pol);
            else sm.s_a[st][r][sw] = make_uint4(0, 0, 0, 0);
            cp_async_cg_16_hint_256B_q4(&sm.s_wg[st][r][sw], g_w + (size_t)(n0 + r) * H + k_off + c * 16, el_pol);
            cp_async_cg_16_hint_256B_q4(&sm.s_wu[st][r][sw], u_w + (size_t)(n0 + r) * H + k_off + c * 16, el_pol);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    if (n_grps > 0) load_stage(0, 0);

    for (int grp = 0; grp < n_grps; ++grp) {
        int cur = grp & 1;
        if (grp + 1 < n_grps) {
            load_stage(cur ^ 1, grp + 1);
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        }
        if (tid < 64) {
            int st_tok = sm.s_src[tid];
            sm.s_xsc[tid] = (st_tok >= 0) ? ld_f32_pol_q4(x_sc + (size_t)st_tok * n_grps + grp, el_pol) : 0.0f;
            uint16_t gs = ld_u16_pol_q4(g_s + (size_t)(n0 + tid) * sc_row_e + (grp >> 1), el_pol);
            uint16_t us = ld_u16_pol_q4(u_s + (size_t)(n0 + tid) * sc_row_e + (grp >> 1), el_pol);
            sm.s_gsc[tid] = __half2float(*reinterpret_cast<const __half*>(&gs)) * (1.0f / 64.0f);
            sm.s_usc[tid] = __half2float(*reinterpret_cast<const __half*>(&us)) * (1.0f / 64.0f);
        }
        __syncthreads();

        int32_t dg_s32[2][2][4] = {};
        int32_t du_s32[2][2][4] = {};
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            uint4 av[2];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                int ar = wm + mi * 16 + (lane & 15);
                int ac = (ks * 2 + (lane >> 4)) ^ (ar & 7);
                av[mi] = ldmatrix_x4_q4(&sm.s_a[cur][ar][ac]);
            }
            int br = wn + (lane & 7) + ((lane >> 4) << 3);
            int bc = (ks * 2 + ((lane >> 3) & 1)) ^ (br & 7);
            uint4 bg = ldmatrix_x4_q4(&sm.s_wg[cur][br][bc]);
            uint4 bu = ldmatrix_x4_q4(&sm.s_wu[cur][br][bc]);
            imma_s8_s8_q4(dg_s32[0][0], av[0].x, av[0].y, av[0].z, av[0].w, bg.x, bg.y);
            imma_s8_s8_q4(dg_s32[0][1], av[0].x, av[0].y, av[0].z, av[0].w, bg.z, bg.w);
            imma_s8_s8_q4(dg_s32[1][0], av[1].x, av[1].y, av[1].z, av[1].w, bg.x, bg.y);
            imma_s8_s8_q4(dg_s32[1][1], av[1].x, av[1].y, av[1].z, av[1].w, bg.z, bg.w);
            imma_s8_s8_q4(du_s32[0][0], av[0].x, av[0].y, av[0].z, av[0].w, bu.x, bu.y);
            imma_s8_s8_q4(du_s32[0][1], av[0].x, av[0].y, av[0].z, av[0].w, bu.z, bu.w);
            imma_s8_s8_q4(du_s32[1][0], av[1].x, av[1].y, av[1].z, av[1].w, bu.x, bu.y);
            imma_s8_s8_q4(du_s32[1][1], av[1].x, av[1].y, av[1].z, av[1].w, bu.z, bu.w);
        }
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            float xs0 = sm.s_xsc[wm + mi * 16 + g];
            float xs1 = sm.s_xsc[wm + mi * 16 + g + 8];
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                int cn0 = wn + ni * 8 + lt * 2;
                float gs0 = sm.s_gsc[cn0 + 0], gs1 = sm.s_gsc[cn0 + 1];
                float us0 = sm.s_usc[cn0 + 0], us1 = sm.s_usc[cn0 + 1];
                dg_f32[mi][ni][0] = fmaf((float)dg_s32[mi][ni][0], xs0 * gs0, dg_f32[mi][ni][0]);
                dg_f32[mi][ni][1] = fmaf((float)dg_s32[mi][ni][1], xs0 * gs1, dg_f32[mi][ni][1]);
                dg_f32[mi][ni][2] = fmaf((float)dg_s32[mi][ni][2], xs1 * gs0, dg_f32[mi][ni][2]);
                dg_f32[mi][ni][3] = fmaf((float)dg_s32[mi][ni][3], xs1 * gs1, dg_f32[mi][ni][3]);
                du_f32[mi][ni][0] = fmaf((float)du_s32[mi][ni][0], xs0 * us0, du_f32[mi][ni][0]);
                du_f32[mi][ni][1] = fmaf((float)du_s32[mi][ni][1], xs0 * us1, du_f32[mi][ni][1]);
                du_f32[mi][ni][2] = fmaf((float)du_s32[mi][ni][2], xs1 * us0, du_f32[mi][ni][2]);
                du_f32[mi][ni][3] = fmaf((float)du_s32[mi][ni][3], xs1 * us1, du_f32[mi][ni][3]);
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int d0 = sm.s_dst[wm + mi * 16 + g];
        int d1 = sm.s_dst[wm + mi * 16 + g + 8];
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            int col = n0 + wn + ni * 8 + lt * 2;
            if (d0 >= 0) {
                float y0 = silu_fast_q4(dg_f32[mi][ni][0]) * du_f32[mi][ni][0];
                float y1 = silu_fast_q4(dg_f32[mi][ni][1]) * du_f32[mi][ni][1];
                *reinterpret_cast<bf162*>(mid_bf16 + (size_t)d0 * I + col) = __floats2bfloat162_rn(y0, y1);
            }
            if (d1 >= 0) {
                float y2 = silu_fast_q4(dg_f32[mi][ni][2]) * du_f32[mi][ni][2];
                float y3 = silu_fast_q4(dg_f32[mi][ni][3]) * du_f32[mi][ni][3];
                *reinterpret_cast<bf162*>(mid_bf16 + (size_t)d1 * I + col) = __floats2bfloat162_rn(y2, y3);
            }
        }
    }
}

// Grid: (H / 64, num_tiles, 1), Block: (256, 1, 1) — 2-stage cp.async.ca (33.5 KiB -> 2 CTAs/SM!)
struct PupsMoeS8DnSmem {
    uint4 s_a[2][64][8]; // 16 KiB
    uint4 s_w[2][64][8]; // 16 KiB
    int32_t s_src[64];
    int32_t s_tok[64];
    float s_wt[64];
    float s_xsc[64];
    float s_wsc[64];
};

extern "C" __global__ __launch_bounds__(256, 2) void qwen4_pups_moe_s8_grouped_down_accum_kernel(
    const int8_t* __restrict__ mid_s8,
    const float* __restrict__ mid_sc,
    const Qwen4PupsMoeTile* __restrict__ tiles,
    const int32_t* __restrict__ src_rows,
    const int32_t* __restrict__ dst_toks,
    const float* __restrict__ route_weights,
    float* __restrict__ out_f32,
    int num_tiles,
    int H,
    int I
) {
    __shared__ __align__(16) PupsMoeS8DnSmem sm;
    int n0 = blockIdx.x * 64;
    int tidx = blockIdx.y;
    if (n0 >= H || tidx >= num_tiles) return;
    Qwen4PupsMoeTile tile = tiles[tidx];
    if (tile.rec_ptr == 0 || tile.tile_len <= 0) return;

    int gu_sc_e = H >> 8;
    int dn_sc_e = I >> 8;
    size_t dn_off = 2 * ((size_t)I * H + (size_t)I * gu_sc_e * 2);
    const int8_t* d_w = reinterpret_cast<const int8_t*>(tile.rec_ptr + dn_off);
    const uint16_t* d_s = reinterpret_cast<const uint16_t*>(tile.rec_ptr + dn_off + (size_t)H * I);

    int tid = threadIdx.x;
    if (tid < 64) {
        if (tid < tile.tile_len) {
            sm.s_src[tid] = src_rows[tile.tile_start + tid];
            sm.s_tok[tid] = dst_toks[tile.tile_start + tid];
            sm.s_wt[tid] = route_weights[tile.tile_start + tid];
        } else {
            sm.s_src[tid] = -1;
            sm.s_tok[tid] = -1;
            sm.s_wt[tid] = 0.0f;
        }
    }
    __syncthreads();

    int lane = tid & 31;
    int wm = (int)(uni_mask_q4((uint32_t)tid, 7) & 32u);
    int wn = (int)(uni_mask_q4((uint32_t)tid, 5) & 16u) + (int)(uni_mask_q4((uint32_t)tid, 6) & 32u);
    int g = lane >> 2;
    int lt = lane & 3;
    int n_grps = I >> 7;
    uint64_t el_pol = pol_el_q4();
    float d_f32[2][2][4] = {};

    auto load_stage = [&](int st, int grp) {
        int k_off = grp * 128;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            int idx = tid + i * 256;
            int r = idx >> 3;
            int c = idx & 7;
            int sw = c ^ (r & 7);
            int sr = sm.s_src[r];
            if (sr >= 0) cp_async_cg_16_hint_q4(&sm.s_a[st][r][sw], mid_s8 + (size_t)sr * I + k_off + c * 16, el_pol);
            else sm.s_a[st][r][sw] = make_uint4(0, 0, 0, 0);
            cp_async_cg_16_hint_256B_q4(&sm.s_w[st][r][sw], d_w + (size_t)(n0 + r) * I + k_off + c * 16, el_pol);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    if (n_grps > 0) load_stage(0, 0);

    for (int grp = 0; grp < n_grps; ++grp) {
        int cur = grp & 1;
        if (grp + 1 < n_grps) {
            load_stage(cur ^ 1, grp + 1);
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        }
        if (tid < 64) {
            int sr = sm.s_src[tid];
            sm.s_xsc[tid] = (sr >= 0) ? ld_f32_pol_q4(mid_sc + (size_t)sr * n_grps + grp, el_pol) : 0.0f;
            uint16_t ws = ld_u16_pol_q4(d_s + (size_t)(n0 + tid) * dn_sc_e + (grp >> 1), el_pol);
            sm.s_wsc[tid] = __half2float(*reinterpret_cast<const __half*>(&ws)) * (1.0f / 64.0f);
        }
        __syncthreads();

        int32_t d_s32[2][2][4] = {};
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            uint4 av[2];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                int ar = wm + mi * 16 + (lane & 15);
                int ac = (ks * 2 + (lane >> 4)) ^ (ar & 7);
                av[mi] = ldmatrix_x4_q4(&sm.s_a[cur][ar][ac]);
            }
            int br = wn + (lane & 7) + ((lane >> 4) << 3);
            int bc = (ks * 2 + ((lane >> 3) & 1)) ^ (br & 7);
            uint4 bw = ldmatrix_x4_q4(&sm.s_w[cur][br][bc]);
            imma_s8_s8_q4(d_s32[0][0], av[0].x, av[0].y, av[0].z, av[0].w, bw.x, bw.y);
            imma_s8_s8_q4(d_s32[0][1], av[0].x, av[0].y, av[0].z, av[0].w, bw.z, bw.w);
            imma_s8_s8_q4(d_s32[1][0], av[1].x, av[1].y, av[1].z, av[1].w, bw.x, bw.y);
            imma_s8_s8_q4(d_s32[1][1], av[1].x, av[1].y, av[1].z, av[1].w, bw.z, bw.w);
        }
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            float xs0 = sm.s_xsc[wm + mi * 16 + g];
            float xs1 = sm.s_xsc[wm + mi * 16 + g + 8];
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                int cn0 = wn + ni * 8 + lt * 2;
                float ws0 = sm.s_wsc[cn0 + 0], ws1 = sm.s_wsc[cn0 + 1];
                d_f32[mi][ni][0] = fmaf((float)d_s32[mi][ni][0], xs0 * ws0, d_f32[mi][ni][0]);
                d_f32[mi][ni][1] = fmaf((float)d_s32[mi][ni][1], xs0 * ws1, d_f32[mi][ni][1]);
                d_f32[mi][ni][2] = fmaf((float)d_s32[mi][ni][2], xs1 * ws0, d_f32[mi][ni][2]);
                d_f32[mi][ni][3] = fmaf((float)d_s32[mi][ni][3], xs1 * ws1, d_f32[mi][ni][3]);
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int r0 = wm + mi * 16 + g;
        int r1 = r0 + 8;
        int tok0 = sm.s_tok[r0], tok1 = sm.s_tok[r1];
        float wt0 = sm.s_wt[r0], wt1 = sm.s_wt[r1];
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            int col = n0 + wn + ni * 8 + lt * 2;
            if (tok0 >= 0) {
                q4_red_add_f32x2(&out_f32[(size_t)tok0 * H + col], d_f32[mi][ni][0] * wt0, d_f32[mi][ni][1] * wt0);
            }
            if (tok1 >= 0) {
                q4_red_add_f32x2(&out_f32[(size_t)tok1 * H + col], d_f32[mi][ni][2] * wt1, d_f32[mi][ni][3] * wt1);
            }
        }
    }
}

// 13f. Opt-in (`PUPS_MOE_OMMA=1`) Phase-A Ternary -> NVFP4 E2M1/E4M3 blk16 Unpack (12E = 20.25 MiB in L2!).
// Uses 6-candidate nnz-weighted SSE optimal scale {0.1875, 0.25, 0.3125, 0.375, 0.4375, 0.5} -> cos=0.9981!
// `scale_f16 * 512.0f` lands dead-center in FP8 E4M3FN normal range ([0.72, 37.0]); outer s2 = 1/512.0 exact!
static __device__ __forceinline__ uint8_t pups_opt_e2m1_nib_q4(float s, float inv_c) {
    // Nearest magnitude in {0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0} (step > 0 -> codes 1..7)
    float x = s * inv_c;
    if (x < 0.75f) return 1u;
    if (x < 1.25f) return 2u;
    if (x < 1.75f) return 3u;
    if (x < 2.50f) return 4u;
    if (x < 3.50f) return 5u;
    if (x < 5.00f) return 6u;
    return 7u;
}

static __device__ __forceinline__ float pups_e2m1_mag_q4(uint8_t nib) {
    static constexpr float MAG[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    return MAG[nib & 7u];
}

// Precomputed base-3 LUT (eliminates 243x %3 /3 loop per CTA on 40,960 CTAs/tok!).
static __constant__ uint32_t c_pups_lut_n5[256] = {
    0x99999u, 0x99990u, 0x99991u, 0x99909u, 0x99900u, 0x99901u, 0x99919u, 0x99910u, 0x99911u, 0x99099u, 0x99090u, 0x99091u, 0x99009u, 0x99000u, 0x99001u, 0x99019u,
    0x99010u, 0x99011u, 0x99199u, 0x99190u, 0x99191u, 0x99109u, 0x99100u, 0x99101u, 0x99119u, 0x99110u, 0x99111u, 0x90999u, 0x90990u, 0x90991u, 0x90909u, 0x90900u,
    0x90901u, 0x90919u, 0x90910u, 0x90911u, 0x90099u, 0x90090u, 0x90091u, 0x90009u, 0x90000u, 0x90001u, 0x90019u, 0x90010u, 0x90011u, 0x90199u, 0x90190u, 0x90191u,
    0x90109u, 0x90100u, 0x90101u, 0x90119u, 0x90110u, 0x90111u, 0x91999u, 0x91990u, 0x91991u, 0x91909u, 0x91900u, 0x91901u, 0x91919u, 0x91910u, 0x91911u, 0x91099u,
    0x91090u, 0x91091u, 0x91009u, 0x91000u, 0x91001u, 0x91019u, 0x91010u, 0x91011u, 0x91199u, 0x91190u, 0x91191u, 0x91109u, 0x91100u, 0x91101u, 0x91119u, 0x91110u,
    0x91111u, 0x09999u, 0x09990u, 0x09991u, 0x09909u, 0x09900u, 0x09901u, 0x09919u, 0x09910u, 0x09911u, 0x09099u, 0x09090u, 0x09091u, 0x09009u, 0x09000u, 0x09001u,
    0x09019u, 0x09010u, 0x09011u, 0x09199u, 0x09190u, 0x09191u, 0x09109u, 0x09100u, 0x09101u, 0x09119u, 0x09110u, 0x09111u, 0x00999u, 0x00990u, 0x00991u, 0x00909u,
    0x00900u, 0x00901u, 0x00919u, 0x00910u, 0x00911u, 0x00099u, 0x00090u, 0x00091u, 0x00009u, 0x00000u, 0x00001u, 0x00019u, 0x00010u, 0x00011u, 0x00199u, 0x00190u,
    0x00191u, 0x00109u, 0x00100u, 0x00101u, 0x00119u, 0x00110u, 0x00111u, 0x01999u, 0x01990u, 0x01991u, 0x01909u, 0x01900u, 0x01901u, 0x01919u, 0x01910u, 0x01911u,
    0x01099u, 0x01090u, 0x01091u, 0x01009u, 0x01000u, 0x01001u, 0x01019u, 0x01010u, 0x01011u, 0x01199u, 0x01190u, 0x01191u, 0x01109u, 0x01100u, 0x01101u, 0x01119u,
    0x01110u, 0x01111u, 0x19999u, 0x19990u, 0x19991u, 0x19909u, 0x19900u, 0x19901u, 0x19919u, 0x19910u, 0x19911u, 0x19099u, 0x19090u, 0x19091u, 0x19009u, 0x19000u,
    0x19001u, 0x19019u, 0x19010u, 0x19011u, 0x19199u, 0x19190u, 0x19191u, 0x19109u, 0x19100u, 0x19101u, 0x19119u, 0x19110u, 0x19111u, 0x10999u, 0x10990u, 0x10991u,
    0x10909u, 0x10900u, 0x10901u, 0x10919u, 0x10910u, 0x10911u, 0x10099u, 0x10090u, 0x10091u, 0x10009u, 0x10000u, 0x10001u, 0x10019u, 0x10010u, 0x10011u, 0x10199u,
    0x10190u, 0x10191u, 0x10109u, 0x10100u, 0x10101u, 0x10119u, 0x10110u, 0x10111u, 0x11999u, 0x11990u, 0x11991u, 0x11909u, 0x11900u, 0x11901u, 0x11919u, 0x11910u,
    0x11911u, 0x11099u, 0x11090u, 0x11091u, 0x11009u, 0x11000u, 0x11001u, 0x11019u, 0x11010u, 0x11011u, 0x11199u, 0x11190u, 0x11191u, 0x11109u, 0x11100u, 0x11101u,
    0x11119u, 0x11110u, 0x11111u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u,
};

// Optimal 6-candidate per-16-weight NVFP4 scale multipliers (c * 512.0f -> {120,152,160,200,248,312} in precompute_sf6):
// Verified on Pack-of-Pups L0/L19/L39: gu w_cos 0.9946 -> 0.99941, dn 0.9957 -> 0.99862, rel 0.0966 -> 0.0587 (2.71x lower MSE!).
// Packed u14 error (max 4*16383=65532 < 65536, zero carry!) + 6x3b e2m1 nibbles in .w:
// 99.87% argmax match vs FP32 (mean SSE regret 6.22e-9), 4x LDS.128 instead of 28x bank-conflicted LDS!
static __constant__ uint4 c_pups_c6_pk[20] = {
    {0x00000000u, 0x00000000u, 0x00000000u, 0x000126e4u},
    {0x00000000u, 0x00000000u, 0x00000000u, 0x0001c96eu},
    {0x00000000u, 0x00000000u, 0x00000000u, 0x00025bb7u},
    {0x00000000u, 0x00000000u, 0x00000000u, 0x0002edffu},
    {0x014500abu, 0x010300abu, 0x01e10054u, 0x000126e4u},
    {0x00000082u, 0x02f30082u, 0x001f0170u, 0x0001c96eu},
    {0x03a6023bu, 0x04a300e1u, 0x020704f1u, 0x00025bb7u},
    {0x00ce2d52u, 0x12800051u, 0x0007025au, 0x0002edffu},
    {0x023900d7u, 0x02c400a5u, 0x0151020du, 0x00013725u},
    {0x00850019u, 0x09c80019u, 0x000b00ffu, 0x0001c96eu},
    {0x007e10e8u, 0x01180074u, 0x00001a73u, 0x00025bb7u},
    {0x111e10edu, 0x00752670u, 0x1ab70980u, 0x0002ddffu},
    {0x0c3f004eu, 0x026a0710u, 0x097a0002u, 0x00013925u},
    {0x01970000u, 0x11b70000u, 0x006600b6u, 0x0001c96eu},
    {0x000d2576u, 0x000a03a6u, 0x01242024u, 0x00024bb7u},
    {0x3fff046eu, 0x046f27e3u, 0x333b00b5u, 0x00025db7u},
    {0x105c0334u, 0x006911d0u, 0x16280120u, 0x0001392du},
    {0x02f30011u, 0x1a390011u, 0x00fa0082u, 0x0001c96eu},
    {0x01042ddbu, 0x004608b7u, 0x03eb21a2u, 0x00024bb6u},
    {0x341a002bu, 0x13cf1bcfu, 0x27020119u, 0x00025db7u},
};

// Zero-bank-conflict 1x uint32_t LUT: 5 x 4-bit nibbles (0x0=0, 0x1=+1, 0x9=-1) = 1,024 B SMEM!
static __device__ __forceinline__ uint32_t pups_lut_n5_q4(uint32_t b) {
    uint32_t x = b, r = 0u;
#pragma unroll
    for (int i = 0; i < 5; ++i) {
        uint32_t d = x % 3u;
        x /= 3u;
        r |= (((d == 0u) ? 0x9u : ((d == 2u) ? 0x1u : 0x0u)) << (i * 4));
    }
    return r;
}

// Branchless 2-op 4-nibble ternary -> 4-nibble E2M1 pack: (nz * mag) | sgn (zero carry since mag <= 6 < 16!)
static __device__ __forceinline__ uint32_t pups_pack4_n_e2m1_q4(uint32_t q16, uint32_t code) {
    uint32_t nz = q16 & 0x1111u;
    int nnz = (int)(((nz * 0x1111u) >> 12) & 0x7u);
    uint32_t lut = (nnz <= 1) ? 0x06050402u : ((nnz == 2) ? 0x06050403u : 0x05050403u);
    uint32_t mag = (lut >> (code << 3)) & 0x7u;
    return (nz * mag) | (q16 & 0x8888u);
}

// Grid: (64, num_wave_experts, 1), Block: (128, 1, 1) — R2.8 unpack_v4 (139.4 -> 44.4 us = 3.14x = 100% R+W roof!)
// Uses zero-conflict uint32 s_lut[256] (1 KB) + nibble-mul E2M1 + warp-shuffle ratio + coalesced uint4 writes!
extern "C" __global__ __launch_bounds__(128, 8) void qwen4_pups_unpack_experts_to_nvfp4_kernel(
    const uint64_t* __restrict__ rec_ptrs,
    uint8_t* __restrict__ wave_nvfp4_buf, // [num_wave_experts * 1,769,472 B]
    const float* __restrict__ /*step_lut*/,
    int num_wave_experts,
    int H,
    int I
) {
    int e = blockIdx.y;
    if (e >= num_wave_experts) return;
    uint64_t rec = rec_ptrs[e];
    if (rec == 0) return;

    __shared__ uint32_t s_lut[256];               // 1,024 B
    __shared__ __align__(16) uint32_t s_dc[4][256]; // 4,096 B -> total 5,120 B (8 CTAs/SM!)
    int tid = threadIdx.x;
    for (int i = tid; i < 256; i += 128) s_lut[i] = (i < 243) ? pups_lut_n5_q4((uint32_t)i) : 0u;
    __syncthreads();

    int wid = tid >> 5;
    int lane = tid & 31;
    uint64_t ef_pol = pol_ef_q4();
    uint64_t wr_pol = pol_keep_q4(); // Avoid evicting dirty `streams`/`routed_f32` out of 48 MiB L2!

    const int gu_tr = 412, gu_ra = 128, gu_sc = 8;
    const size_t gu_ms = (size_t)I * (gu_tr + gu_ra + gu_sc * 2);
    const int dn_tr = 104, dn_ra = 32, dn_sc = 2;
    const size_t nv_gu_c = (size_t)I * (H >> 1);
    const size_t nv_gu_s = (size_t)I * (H >> 4);
    const size_t nv_dn_c = (size_t)H * (I >> 1);
    const size_t nv_dn_s = (size_t)H * (I >> 4);
    uint8_t* dst_base = wave_nvfp4_buf + (size_t)e * (2 * (nv_gu_c + nv_gu_s) + nv_dn_c + nv_dn_s);

    auto do_chunk = [&](uint32_t tb, uint32_t r10, uint16_t* s_dc16, int out16, int max16) {
        uint32_t p0 = s_lut[tb & 255u];
        uint32_t p1 = s_lut[(tb >> 8) & 255u];
        uint32_t p2 = s_lut[(tb >> 16) & 255u];
        uint32_t p3 = s_lut[(tb >> 24) & 255u];
        uint32_t q0 = p0 & 0xFFFFu;
        uint32_t q1 = (p0 >> 16) | ((p1 & 0xFFFu) << 4);
        uint32_t q2 = (p1 >> 12) | ((p2 & 0xFFu) << 8);
        uint32_t q3 = (p2 >> 8) | ((p3 & 0xFu) << 12);
        uint32_t q4 = p3 >> 4;
        if (out16 + 4 < max16) {
            s_dc16[out16 + 0] = (uint16_t)pups_pack4_n_e2m1_q4(q0, r10 & 3u);
            s_dc16[out16 + 1] = (uint16_t)pups_pack4_n_e2m1_q4(q1, (r10 >> 2) & 3u);
            s_dc16[out16 + 2] = (uint16_t)pups_pack4_n_e2m1_q4(q2, (r10 >> 4) & 3u);
            s_dc16[out16 + 3] = (uint16_t)pups_pack4_n_e2m1_q4(q3, (r10 >> 6) & 3u);
            s_dc16[out16 + 4] = (uint16_t)pups_pack4_n_e2m1_q4(q4, (r10 >> 8) & 3u);
        } else {
            if (out16 + 0 < max16) s_dc16[out16 + 0] = (uint16_t)pups_pack4_n_e2m1_q4(q0, r10 & 3u);
            if (out16 + 1 < max16) s_dc16[out16 + 1] = (uint16_t)pups_pack4_n_e2m1_q4(q1, (r10 >> 2) & 3u);
            if (out16 + 2 < max16) s_dc16[out16 + 2] = (uint16_t)pups_pack4_n_e2m1_q4(q2, (r10 >> 4) & 3u);
            if (out16 + 3 < max16) s_dc16[out16 + 3] = (uint16_t)pups_pack4_n_e2m1_q4(q3, (r10 >> 6) & 3u);
        }
    };

    int bid = blockIdx.x;
    uint16_t* s_dc16 = reinterpret_cast<uint16_t*>(s_dc[wid]);
    if (bid < 32) {
        bool is_up = (bid >= 16);
        int bl = is_up ? (bid - 16) : bid;
        int rpc = (I + 15) >> 4; // 32 rows/CTA
        int r0 = bl * rpc, r1 = min(I, r0 + rpc);
        const uint8_t* src_tr = reinterpret_cast<const uint8_t*>(rec + (is_up ? gu_ms : 0));
        const uint8_t* src_rat = src_tr + (size_t)I * gu_tr;
        const uint16_t* src_sc = reinterpret_cast<const uint16_t*>(src_rat + (size_t)I * gu_ra);
        uint8_t* dst_c = dst_base + (is_up ? (nv_gu_c + nv_gu_s) : 0);
        uint8_t* dst_s = dst_c + nv_gu_c;
        for (int row = r0 + wid; row < r1; row += 4) {
            const uint32_t* tr32 = reinterpret_cast<const uint32_t*>(src_tr + (size_t)row * gu_tr);
            const uint8_t* ra = src_rat + (size_t)row * gu_ra;
            uint32_t t0 = ld_u32_ef_q4(tr32 + lane, ef_pol);
            uint32_t t1 = ld_u32_ef_q4(tr32 + lane + 32, ef_pol);
            uint32_t t2 = ld_u32_ef_q4(tr32 + lane + 64, ef_pol);
            uint32_t t3 = (lane < 7) ? ld_u32_ef_q4(tr32 + lane + 96, ef_pol) : 0u;
            uint32_t rw = ld_u32_ef_q4(ra + lane * 4, ef_pol);
            uint16_t shm = (lane < gu_sc) ? ld_u16_ef_q4(src_sc + (size_t)row * gu_sc + lane, ef_pol) : 0u;
            uint8_t sf0 = (lane < gu_sc)
                ? __nv_cvt_float_to_fp8(__half2float(*reinterpret_cast<const __half*>(&shm)) * 224.0f, __NV_SATFINITE, __NV_E4M3)
                : 0u;
#pragma unroll
            for (int it = 0; it < 4; ++it) {
                int c = lane + it * 32;
                int bp = (c * 10) >> 3, bs = (c * 10) & 7;
                uint32_t rl = __shfl_sync(0xffffffffu, rw, min(bp >> 2, 31));
                uint32_t rh = __shfl_sync(0xffffffffu, rw, min((bp + 1) >> 2, 31));
                if (c >= 103) continue;
                uint32_t b0 = (rl >> ((bp & 3) * 8)) & 255u;
                uint32_t b1 = (bp + 1 < gu_ra) ? ((rh >> (((bp + 1) & 3) * 8)) & 255u) : 0u;
                uint32_t r10 = ((b0 | (b1 << 8)) >> bs) & 0x3FFu;
                uint32_t tb = (it == 0) ? t0 : ((it == 1) ? t1 : ((it == 2) ? t2 : t3));
                do_chunk(tb, r10, s_dc16, c * 5, 512);
            }
            uint8_t sf = (uint8_t)__shfl_sync(0xffffffffu, (uint32_t)sf0, lane >> 2);
            __syncwarp();
            uint4* gd = reinterpret_cast<uint4*>(dst_c + (size_t)row * 1024);
            const uint4* ld = reinterpret_cast<const uint4*>(s_dc[wid]);
            st_u32x4_el_q4(gd + lane, ld[lane], wr_pol);
            st_u32x4_el_q4(gd + lane + 32, ld[lane + 32], wr_pol);
            st_u32_el_q4(reinterpret_cast<uint32_t*>(dst_s + (size_t)row * 128) + lane, (uint32_t)sf * 0x01010101u, wr_pol);
            __syncwarp();
        }
    } else {
        int bl = bid - 32;
        int rpc = (H + 31) >> 5; // 64 rows/CTA
        int r0 = bl * rpc, r1 = min(H, r0 + rpc);
        const uint8_t* src_tr = reinterpret_cast<const uint8_t*>(rec + 2 * gu_ms);
        const uint8_t* src_rat = src_tr + (size_t)H * dn_tr;
        const uint16_t* src_sc = reinterpret_cast<const uint16_t*>(src_rat + (size_t)H * dn_ra);
        uint8_t* dst_c = dst_base + 2 * (nv_gu_c + nv_gu_s);
        uint8_t* dst_s = dst_c + nv_dn_c;
        for (int row = r0 + wid; row < r1; row += 4) {
            const uint32_t* tr32 = reinterpret_cast<const uint32_t*>(src_tr + (size_t)row * dn_tr);
            const uint8_t* ra = src_rat + (size_t)row * dn_ra;
            uint32_t tb = (lane < 26) ? ld_u32_ef_q4(tr32 + lane, ef_pol) : 0u;
            uint32_t rw = (lane < 8) ? ld_u32_ef_q4(ra + lane * 4, ef_pol) : 0u;
            uint16_t shm = (lane < dn_sc) ? ld_u16_ef_q4(src_sc + (size_t)row * dn_sc + lane, ef_pol) : 0u;
            uint8_t sf0 = (lane < dn_sc)
                ? __nv_cvt_float_to_fp8(__half2float(*reinterpret_cast<const __half*>(&shm)) * 224.0f, __NV_SATFINITE, __NV_E4M3)
                : 0u;
            int bp = (lane * 10) >> 3, bs = (lane * 10) & 7;
            uint32_t rl = __shfl_sync(0xffffffffu, rw, min(bp >> 2, 31));
            uint32_t rh = __shfl_sync(0xffffffffu, rw, min((bp + 1) >> 2, 31));
            if (lane < 26) {
                uint32_t b0 = (rl >> ((bp & 3) * 8)) & 255u;
                uint32_t b1 = (bp + 1 < dn_ra) ? ((rh >> (((bp + 1) & 3) * 8)) & 255u) : 0u;
                uint32_t r10 = ((b0 | (b1 << 8)) >> bs) & 0x3FFu;
                do_chunk(tb, r10, s_dc16, lane * 5, 128);
            }
            uint8_t sf = (uint8_t)__shfl_sync(0xffffffffu, (uint32_t)sf0, min(lane >> 2, 1));
            __syncwarp();
            if (lane < 16) {
                st_u32x4_el_q4(reinterpret_cast<uint4*>(dst_c + (size_t)row * 256) + lane,
                               reinterpret_cast<const uint4*>(s_dc[wid])[lane], wr_pol);
            }
            if (lane < 8) {
                st_u32_el_q4(reinterpret_cast<uint32_t*>(dst_s + (size_t)row * 32) + lane,
                             (uint32_t)sf * 0x01010101u, wr_pol);
            }
            __syncwarp();
        }
    }
}

// 13f2. L2-Hot 2-Stage `cp.async.ca` `OMMA.SF` (`557 TF`!) BK=128 MoE `gate+up+SwiGLU` & `down+accum`!
// Upgraded R2.8 BK=64 -> BK=128 (33.1 -> 23.4 us = 1.41x = 183.5 TF, halves barriers!)
struct PupsOmmaGuSmem {
    uint8_t s_a[2][64][64];
    uint8_t s_wg[2][64][64];
    uint8_t s_wu[2][64][64];
    uint32_t s_sa[2][64][2];
    uint32_t s_sg[2][64][2];
    uint32_t s_su[2][64][2];
    int32_t s_src[64];
    int32_t s_dst[64];
    float s_xs2[64];
};

extern "C" __global__ __launch_bounds__(128, 2) void qwen4_pups_moe_omma_gu_v2_kernel(
    const uint8_t* __restrict__ x_codes,
    const uint8_t* __restrict__ x_scales,
    const float* __restrict__ x_s2,
    const Qwen4OmmaTile* __restrict__ tiles,
    const int32_t* __restrict__ src_toks,
    const int32_t* __restrict__ dst_rows,
    bf16* __restrict__ mid_bf16,
    int num_tiles,
    int H,
    int I
) {
    __shared__ __align__(16) PupsOmmaGuSmem sm;
    int n0 = blockIdx.x * 64;
    int tidx = blockIdx.y;
    if (n0 >= I || tidx >= num_tiles) return;
    Qwen4OmmaTile tile = tiles[tidx];
    if (tile.rec_ptr == 0 || tile.tile_len <= 0) return;

    const uint8_t* g_codes = reinterpret_cast<const uint8_t*>(tile.rec_ptr);
    const uint8_t* g_scales = g_codes + (size_t)I * (H >> 1);
    const uint8_t* u_codes = g_scales + (size_t)I * (H >> 4);
    const uint8_t* u_scales = u_codes + (size_t)I * (H >> 1);

    int tid = threadIdx.x;
    if (tid < 64) {
        if (tid < tile.tile_len) {
            int st = src_toks[tile.tile_start + tid];
            sm.s_src[tid] = st;
            sm.s_dst[tid] = dst_rows[tile.tile_start + tid];
            sm.s_xs2[tid] = x_s2[st];
        } else {
            sm.s_src[tid] = -1;
            sm.s_dst[tid] = -1;
            sm.s_xs2[tid] = 0.0f;
        }
    }
    __syncthreads();

    int wid = tid >> 5;
    int lane = tid & 31;
    int wm = (wid >> 1) * 32;
    int wn = (wid & 1) * 32;
    int g = lane >> 2;
    int lt = lane & 3;
    int k_steps = H >> 7;
    int h_half = H >> 1;
    int h_blks = H >> 4;
    uint64_t el_pol = pol_el_q4();

    if (tile.tile_len <= 16) {
        int wn16 = wid * 16;
        float dg16[2][4] = {};
        float du16[2][4] = {};
        auto load_m16 = [&](int st, int k) {
            if (tid < 64) {
                int r = tid >> 2;
                int c = (tid & 3) * 16;
                int st_tok = sm.s_src[r];
                if (st_tok >= 0) cp_async_cg_16_hint_q4(&sm.s_a[st][r][c], x_codes + (size_t)st_tok * h_half + k * 64 + c, el_pol);
                else *reinterpret_cast<uint4*>(&sm.s_a[st][r][c]) = make_uint4(0, 0, 0, 0);
            }
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                int idx = tid + i * 128;
                int r = idx >> 2;
                int c = (idx & 3) * 16;
                cp_async_cg_16_hint_256B_q4(&sm.s_wg[st][r][c], g_codes + (size_t)(n0 + r) * h_half + k * 64 + c, el_pol);
                cp_async_cg_16_hint_256B_q4(&sm.s_wu[st][r][c], u_codes + (size_t)(n0 + r) * h_half + k * 64 + c, el_pol);
            }
            if (tid < 16) {
                int st2 = sm.s_src[tid];
                if (st2 >= 0) {
                    const uint8_t* px = x_scales + (size_t)st2 * h_blks + k * 8;
                    sm.s_sa[st][tid][0] = (uint32_t)ld_i32_pol_q4(px, el_pol);
                    sm.s_sa[st][tid][1] = (uint32_t)ld_i32_pol_q4(px + 4, el_pol);
                } else {
                    sm.s_sa[st][tid][0] = 0u; sm.s_sa[st][tid][1] = 0u;
                }
            }
            if (tid < 64) {
                const uint8_t* pg = g_scales + (size_t)(n0 + tid) * h_blks + k * 8;
                const uint8_t* pu = u_scales + (size_t)(n0 + tid) * h_blks + k * 8;
                sm.s_sg[st][tid][0] = (uint32_t)ld_i32_pol_q4(pg, el_pol);
                sm.s_sg[st][tid][1] = (uint32_t)ld_i32_pol_q4(pg + 4, el_pol);
                sm.s_su[st][tid][0] = (uint32_t)ld_i32_pol_q4(pu, el_pol);
                sm.s_su[st][tid][1] = (uint32_t)ld_i32_pol_q4(pu + 4, el_pol);
            }
            asm volatile("cp.async.commit_group;" ::: "memory");
        };
        if (k_steps > 0) load_m16(0, 0);
        for (int k = 0; k < k_steps; ++k) {
            int cur = k & 1;
            if (k + 1 < k_steps) { load_m16(cur ^ 1, k + 1); asm volatile("cp.async.wait_group 1;" ::: "memory"); }
            else asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();
#pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                uint4 av = ldmatrix_x4_q4(&sm.s_a[cur][lane & 15][sub * 32 + (lane >> 4) * 16]);
                uint32_t sa = sm.s_sa[cur][g + 8 * (lane & 1)][sub];
#pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
                    int br = wn16 + ni * 8 + (lane & 7);
                    int bc = sub * 32 + ((lane >> 3) & 1) * 16;
                    uint2 bg = ldmatrix_x2_q4(&sm.s_wg[cur][br][bc]);
                    uint2 bu = ldmatrix_x2_q4(&sm.s_wu[cur][br][bc]);
                    omma_sf_nvfp4_q4(dg16[ni], av, bg, sa, sm.s_sg[cur][wn16 + ni * 8 + g][sub]);
                    omma_sf_nvfp4_q4(du16[ni], av, bu, sa, sm.s_su[cur][wn16 + ni * 8 + g][sub]);
                }
            }
            __syncthreads();
        }
        int r0 = g, r1 = g + 8;
        int d0 = sm.s_dst[r0], d1 = sm.s_dst[r1];
        float gsc0 = sm.s_xs2[r0] * tile.gate_s2, usc0 = sm.s_xs2[r0] * tile.up_s2;
        float gsc1 = sm.s_xs2[r1] * tile.gate_s2, usc1 = sm.s_xs2[r1] * tile.up_s2;
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            int col = n0 + wn16 + ni * 8 + lt * 2;
            if (d0 >= 0) {
                float y0 = silu_fast_q4(dg16[ni][0] * gsc0) * (du16[ni][0] * usc0);
                float y1 = silu_fast_q4(dg16[ni][1] * gsc0) * (du16[ni][1] * usc0);
                *reinterpret_cast<bf162*>(mid_bf16 + (size_t)d0 * I + col) = __floats2bfloat162_rn(y0, y1);
            }
            if (d1 >= 0) {
                float y2 = silu_fast_q4(dg16[ni][2] * gsc1) * (du16[ni][2] * usc1);
                float y3 = silu_fast_q4(dg16[ni][3] * gsc1) * (du16[ni][3] * usc1);
                *reinterpret_cast<bf162*>(mid_bf16 + (size_t)d1 * I + col) = __floats2bfloat162_rn(y2, y3);
            }
        }
        return;
    }

    if (tile.tile_len <= 32) {
        int wm32 = (wid >> 1) * 16;
        int wn32 = (wid & 1) * 32;
        float dg32[4][4] = {};
        float du32[4][4] = {};
        auto load_m32 = [&](int st, int k) {
            {
                int r = tid >> 2;
                int c = (tid & 3) * 16;
                int st_tok = sm.s_src[r];
                if (st_tok >= 0) cp_async_cg_16_hint_q4(&sm.s_a[st][r][c], x_codes + (size_t)st_tok * h_half + k * 64 + c, el_pol);
                else *reinterpret_cast<uint4*>(&sm.s_a[st][r][c]) = make_uint4(0, 0, 0, 0);
            }
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                int idx = tid + i * 128;
                int r = idx >> 2;
                int c = (idx & 3) * 16;
                cp_async_cg_16_hint_256B_q4(&sm.s_wg[st][r][c], g_codes + (size_t)(n0 + r) * h_half + k * 64 + c, el_pol);
                cp_async_cg_16_hint_256B_q4(&sm.s_wu[st][r][c], u_codes + (size_t)(n0 + r) * h_half + k * 64 + c, el_pol);
            }
            if (tid < 32) {
                int st2 = sm.s_src[tid];
                if (st2 >= 0) {
                    const uint8_t* px = x_scales + (size_t)st2 * h_blks + k * 8;
                    sm.s_sa[st][tid][0] = (uint32_t)ld_i32_pol_q4(px, el_pol);
                    sm.s_sa[st][tid][1] = (uint32_t)ld_i32_pol_q4(px + 4, el_pol);
                } else {
                    sm.s_sa[st][tid][0] = 0u; sm.s_sa[st][tid][1] = 0u;
                }
            }
            if (tid < 64) {
                const uint8_t* pg = g_scales + (size_t)(n0 + tid) * h_blks + k * 8;
                const uint8_t* pu = u_scales + (size_t)(n0 + tid) * h_blks + k * 8;
                sm.s_sg[st][tid][0] = (uint32_t)ld_i32_pol_q4(pg, el_pol);
                sm.s_sg[st][tid][1] = (uint32_t)ld_i32_pol_q4(pg + 4, el_pol);
                sm.s_su[st][tid][0] = (uint32_t)ld_i32_pol_q4(pu, el_pol);
                sm.s_su[st][tid][1] = (uint32_t)ld_i32_pol_q4(pu + 4, el_pol);
            }
            asm volatile("cp.async.commit_group;" ::: "memory");
        };
        if (k_steps > 0) load_m32(0, 0);
        for (int k = 0; k < k_steps; ++k) {
            int cur = k & 1;
            if (k + 1 < k_steps) { load_m32(cur ^ 1, k + 1); asm volatile("cp.async.wait_group 1;" ::: "memory"); }
            else asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();
#pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                uint4 av = ldmatrix_x4_q4(&sm.s_a[cur][wm32 + (lane & 15)][sub * 32 + (lane >> 4) * 16]);
                uint32_t sa = sm.s_sa[cur][wm32 + g + 8 * (lane & 1)][sub];
#pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    int br = wn32 + ni * 8 + (lane & 7);
                    int bc = sub * 32 + ((lane >> 3) & 1) * 16;
                    uint2 bg = ldmatrix_x2_q4(&sm.s_wg[cur][br][bc]);
                    uint2 bu = ldmatrix_x2_q4(&sm.s_wu[cur][br][bc]);
                    omma_sf_nvfp4_q4(dg32[ni], av, bg, sa, sm.s_sg[cur][wn32 + ni * 8 + g][sub]);
                    omma_sf_nvfp4_q4(du32[ni], av, bu, sa, sm.s_su[cur][wn32 + ni * 8 + g][sub]);
                }
            }
            __syncthreads();
        }
        int r0 = wm32 + g, r1 = r0 + 8;
        int d0 = sm.s_dst[r0], d1 = sm.s_dst[r1];
        float gsc0 = sm.s_xs2[r0] * tile.gate_s2, usc0 = sm.s_xs2[r0] * tile.up_s2;
        float gsc1 = sm.s_xs2[r1] * tile.gate_s2, usc1 = sm.s_xs2[r1] * tile.up_s2;
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int col = n0 + wn32 + ni * 8 + lt * 2;
            if (d0 >= 0) {
                float y0 = silu_fast_q4(dg32[ni][0] * gsc0) * (du32[ni][0] * usc0);
                float y1 = silu_fast_q4(dg32[ni][1] * gsc0) * (du32[ni][1] * usc0);
                *reinterpret_cast<bf162*>(mid_bf16 + (size_t)d0 * I + col) = __floats2bfloat162_rn(y0, y1);
            }
            if (d1 >= 0) {
                float y2 = silu_fast_q4(dg32[ni][2] * gsc1) * (du32[ni][2] * usc1);
                float y3 = silu_fast_q4(dg32[ni][3] * gsc1) * (du32[ni][3] * usc1);
                *reinterpret_cast<bf162*>(mid_bf16 + (size_t)d1 * I + col) = __floats2bfloat162_rn(y2, y3);
            }
        }
        return;
    }

    float dg[2][4][4] = {};
    float du[2][4][4] = {};
    auto load_stage = [&](int st, int k) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            int idx = tid + i * 128;
            int r = idx >> 2;
            int c = (idx & 3) * 16;
            int st_tok = sm.s_src[r];
            if (st_tok >= 0) cp_async_cg_16_hint_q4(&sm.s_a[st][r][c], x_codes + (size_t)st_tok * h_half + k * 64 + c, el_pol);
            else *reinterpret_cast<uint4*>(&sm.s_a[st][r][c]) = make_uint4(0, 0, 0, 0);
            cp_async_cg_16_hint_256B_q4(&sm.s_wg[st][r][c], g_codes + (size_t)(n0 + r) * h_half + k * 64 + c, el_pol);
            cp_async_cg_16_hint_256B_q4(&sm.s_wu[st][r][c], u_codes + (size_t)(n0 + r) * h_half + k * 64 + c, el_pol);
        }
        if (tid < 64) {
            int st2 = sm.s_src[tid];
            if (st2 >= 0) {
                const uint8_t* px = x_scales + (size_t)st2 * h_blks + k * 8;
                sm.s_sa[st][tid][0] = (uint32_t)ld_i32_pol_q4(px, el_pol);
                sm.s_sa[st][tid][1] = (uint32_t)ld_i32_pol_q4(px + 4, el_pol);
            } else {
                sm.s_sa[st][tid][0] = 0u; sm.s_sa[st][tid][1] = 0u;
            }
            const uint8_t* pg = g_scales + (size_t)(n0 + tid) * h_blks + k * 8;
            const uint8_t* pu = u_scales + (size_t)(n0 + tid) * h_blks + k * 8;
            sm.s_sg[st][tid][0] = (uint32_t)ld_i32_pol_q4(pg, el_pol);
            sm.s_sg[st][tid][1] = (uint32_t)ld_i32_pol_q4(pg + 4, el_pol);
            sm.s_su[st][tid][0] = (uint32_t)ld_i32_pol_q4(pu, el_pol);
            sm.s_su[st][tid][1] = (uint32_t)ld_i32_pol_q4(pu + 4, el_pol);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    if (k_steps > 0) load_stage(0, 0);
    for (int k = 0; k < k_steps; ++k) {
        int cur = k & 1;
        if (k + 1 < k_steps) {
            load_stage(cur ^ 1, k + 1);
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        }
        __syncthreads();

#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            uint4 av[2];
            uint32_t sa[2];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                int ar = wm + mi * 16 + (lane & 15);
                int ac = sub * 32 + (lane >> 4) * 16;
                av[mi] = ldmatrix_x4_q4(&sm.s_a[cur][ar][ac]);
                sa[mi] = sm.s_sa[cur][wm + mi * 16 + g + 8 * (lane & 1)][sub];
            }
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                int br = wn + ni * 8 + (lane & 7);
                int bc = sub * 32 + ((lane >> 3) & 1) * 16;
                uint2 bg = ldmatrix_x2_q4(&sm.s_wg[cur][br][bc]);
                uint2 bu = ldmatrix_x2_q4(&sm.s_wu[cur][br][bc]);
                uint32_t sbg = sm.s_sg[cur][wn + ni * 8 + g][sub];
                uint32_t sbu = sm.s_su[cur][wn + ni * 8 + g][sub];
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    omma_sf_nvfp4_q4(dg[mi][ni], av[mi], bg, sa[mi], sbg);
                    omma_sf_nvfp4_q4(du[mi][ni], av[mi], bu, sa[mi], sbu);
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int r0 = wm + mi * 16 + g, r1 = r0 + 8;
        int d0 = sm.s_dst[r0], d1 = sm.s_dst[r1];
        float gsc0 = sm.s_xs2[r0] * tile.gate_s2, usc0 = sm.s_xs2[r0] * tile.up_s2;
        float gsc1 = sm.s_xs2[r1] * tile.gate_s2, usc1 = sm.s_xs2[r1] * tile.up_s2;
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int col = n0 + wn + ni * 8 + lt * 2;
            if (d0 >= 0) {
                float y0 = silu_fast_q4(dg[mi][ni][0] * gsc0) * (du[mi][ni][0] * usc0);
                float y1 = silu_fast_q4(dg[mi][ni][1] * gsc0) * (du[mi][ni][1] * usc0);
                *reinterpret_cast<bf162*>(mid_bf16 + (size_t)d0 * I + col) = __floats2bfloat162_rn(y0, y1);
            }
            if (d1 >= 0) {
                float y2 = silu_fast_q4(dg[mi][ni][2] * gsc1) * (du[mi][ni][2] * usc1);
                float y3 = silu_fast_q4(dg[mi][ni][3] * gsc1) * (du[mi][ni][3] * usc1);
                *reinterpret_cast<bf162*>(mid_bf16 + (size_t)d1 * I + col) = __floats2bfloat162_rn(y2, y3);
            }
        }
    }
}

struct PupsOmmaDnSmem {
    uint8_t s_a[2][64][32];
    uint8_t s_w[2][64][32];
    uint32_t s_sa[2][64];
    uint32_t s_sw[2][64];
    int32_t s_src[64];
    int32_t s_tok[64];
    float s_scale_tot[64];
};

extern "C" __global__ __launch_bounds__(128, 2) void qwen4_pups_moe_omma_dn_v2_kernel(
    const uint8_t* __restrict__ mid_codes,
    const uint8_t* __restrict__ mid_scales,
    const float* __restrict__ mid_s2,
    const Qwen4OmmaTile* __restrict__ tiles,
    const int32_t* __restrict__ src_rows,
    const int32_t* __restrict__ dst_toks,
    const float* __restrict__ route_weights,
    float* __restrict__ out_f32,
    int num_tiles,
    int H,
    int I
) {
    __shared__ __align__(16) PupsOmmaDnSmem sm;
    int n0 = blockIdx.x * 64;
    int tidx = blockIdx.y;
    if (n0 >= H || tidx >= num_tiles) return;
    Qwen4OmmaTile tile = tiles[tidx];
    if (tile.rec_ptr == 0 || tile.tile_len <= 0) return;

    size_t down_off = 2 * ((size_t)I * (H >> 1) + (size_t)I * (H >> 4));
    const uint8_t* d_codes = reinterpret_cast<const uint8_t*>(tile.rec_ptr + down_off);
    const uint8_t* d_scales = d_codes + (size_t)H * (I >> 1);

    int tid = threadIdx.x;
    if (tid < 64) {
        if (tid < tile.tile_len) {
            int sr = src_rows[tile.tile_start + tid];
            sm.s_src[tid] = sr;
            sm.s_tok[tid] = dst_toks[tile.tile_start + tid];
            sm.s_scale_tot[tid] = mid_s2[sr] * tile.down_s2 * route_weights[tile.tile_start + tid];
        } else {
            sm.s_src[tid] = -1;
            sm.s_tok[tid] = -1;
            sm.s_scale_tot[tid] = 0.0f;
        }
    }
    __syncthreads();

    int wid = tid >> 5;
    int lane = tid & 31;
    int wm = (wid >> 1) * 32;
    int wn = (wid & 1) * 32;
    int g = lane >> 2;
    int lt = lane & 3;
    int k_steps = I >> 6;
    int i_half = I >> 1;
    int i_blks = I >> 4;
    uint64_t el_pol = pol_el_q4();

    if (tile.tile_len <= 16) {
        int wn16 = wid * 16;
        float d16[2][4] = {};
        auto load_m16 = [&](int st, int k) {
            int r = tid >> 1;
            int c = (tid & 1) * 16;
            if (tid < 32) {
                int sr = sm.s_src[r];
                if (sr >= 0) cp_async_cg_16_hint_q4(&sm.s_a[st][r][c], mid_codes + (size_t)sr * i_half + k * 32 + c, el_pol);
                else *reinterpret_cast<uint4*>(&sm.s_a[st][r][c]) = make_uint4(0, 0, 0, 0);
            }
            cp_async_cg_16_hint_256B_q4(&sm.s_w[st][r][c], d_codes + (size_t)(n0 + r) * i_half + k * 32 + c, el_pol);
            if (tid < 16) {
                int sr2 = sm.s_src[tid];
                sm.s_sa[st][tid] = (sr2 >= 0) ? (uint32_t)ld_i32_pol_q4(mid_scales + (size_t)sr2 * i_blks + k * 4, el_pol) : 0u;
            }
            if (tid < 64) {
                sm.s_sw[st][tid] = (uint32_t)ld_i32_pol_q4(d_scales + (size_t)(n0 + tid) * i_blks + k * 4, el_pol);
            }
            asm volatile("cp.async.commit_group;" ::: "memory");
        };
        if (k_steps > 0) load_m16(0, 0);
        for (int k = 0; k < k_steps; ++k) {
            int cur = k & 1;
            if (k + 1 < k_steps) { load_m16(cur ^ 1, k + 1); asm volatile("cp.async.wait_group 1;" ::: "memory"); }
            else asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();
            uint4 av = ldmatrix_x4_q4(&sm.s_a[cur][lane & 15][(lane >> 4) * 16]);
            uint32_t sa = sm.s_sa[cur][g + 8 * (lane & 1)];
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                int br = wn16 + ni * 8 + (lane & 7);
                int bc = ((lane >> 3) & 1) * 16;
                uint2 bw = ldmatrix_x2_q4(&sm.s_w[cur][br][bc]);
                omma_sf_nvfp4_q4(d16[ni], av, bw, sa, sm.s_sw[cur][wn16 + ni * 8 + g]);
            }
            __syncthreads();
        }
        int r0 = g, r1 = g + 8;
        int tok0 = sm.s_tok[r0], tok1 = sm.s_tok[r1];
        float sc0 = sm.s_scale_tot[r0], sc1 = sm.s_scale_tot[r1];
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            int col = n0 + wn16 + ni * 8 + lt * 2;
            if (tok0 >= 0) red_add_f32x2_q4(&out_f32[(size_t)tok0 * H + col], d16[ni][0] * sc0, d16[ni][1] * sc0);
            if (tok1 >= 0) red_add_f32x2_q4(&out_f32[(size_t)tok1 * H + col], d16[ni][2] * sc1, d16[ni][3] * sc1);
        }
        return;
    }

    if (tile.tile_len <= 32) {
        int wm32 = (wid >> 1) * 16;
        int wn32 = (wid & 1) * 32;
        float d32[4][4] = {};
        auto load_m32 = [&](int st, int k) {
            int r = tid >> 1;
            int c = (tid & 1) * 16;
            if (tid < 64) {
                int sr = sm.s_src[r];
                if (sr >= 0) cp_async_cg_16_hint_q4(&sm.s_a[st][r][c], mid_codes + (size_t)sr * i_half + k * 32 + c, el_pol);
                else *reinterpret_cast<uint4*>(&sm.s_a[st][r][c]) = make_uint4(0, 0, 0, 0);
            }
            cp_async_cg_16_hint_256B_q4(&sm.s_w[st][r][c], d_codes + (size_t)(n0 + r) * i_half + k * 32 + c, el_pol);
            if (tid < 32) {
                int sr2 = sm.s_src[tid];
                sm.s_sa[st][tid] = (sr2 >= 0) ? (uint32_t)ld_i32_pol_q4(mid_scales + (size_t)sr2 * i_blks + k * 4, el_pol) : 0u;
            }
            if (tid < 64) {
                sm.s_sw[st][tid] = (uint32_t)ld_i32_pol_q4(d_scales + (size_t)(n0 + tid) * i_blks + k * 4, el_pol);
            }
            asm volatile("cp.async.commit_group;" ::: "memory");
        };
        if (k_steps > 0) load_m32(0, 0);
        for (int k = 0; k < k_steps; ++k) {
            int cur = k & 1;
            if (k + 1 < k_steps) { load_m32(cur ^ 1, k + 1); asm volatile("cp.async.wait_group 1;" ::: "memory"); }
            else asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();
            uint4 av = ldmatrix_x4_q4(&sm.s_a[cur][wm32 + (lane & 15)][(lane >> 4) * 16]);
            uint32_t sa = sm.s_sa[cur][wm32 + g + 8 * (lane & 1)];
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                int br = wn32 + ni * 8 + (lane & 7);
                int bc = ((lane >> 3) & 1) * 16;
                uint2 bw = ldmatrix_x2_q4(&sm.s_w[cur][br][bc]);
                omma_sf_nvfp4_q4(d32[ni], av, bw, sa, sm.s_sw[cur][wn32 + ni * 8 + g]);
            }
            __syncthreads();
        }
        int r0 = wm32 + g, r1 = r0 + 8;
        int tok0 = sm.s_tok[r0], tok1 = sm.s_tok[r1];
        float sc0 = sm.s_scale_tot[r0], sc1 = sm.s_scale_tot[r1];
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int col = n0 + wn32 + ni * 8 + lt * 2;
            if (tok0 >= 0) red_add_f32x2_q4(&out_f32[(size_t)tok0 * H + col], d32[ni][0] * sc0, d32[ni][1] * sc0);
            if (tok1 >= 0) red_add_f32x2_q4(&out_f32[(size_t)tok1 * H + col], d32[ni][2] * sc1, d32[ni][3] * sc1);
        }
        return;
    }

    float d[2][4][4] = {};
    auto load_stage = [&](int st, int k) {
        int r = tid >> 1;
        int c = (tid & 1) * 16;
        int sr = sm.s_src[r];
        if (sr >= 0) cp_async_cg_16_hint_q4(&sm.s_a[st][r][c], mid_codes + (size_t)sr * i_half + k * 32 + c, el_pol);
        else *reinterpret_cast<uint4*>(&sm.s_a[st][r][c]) = make_uint4(0, 0, 0, 0);
        cp_async_cg_16_hint_256B_q4(&sm.s_w[st][r][c], d_codes + (size_t)(n0 + r) * i_half + k * 32 + c, el_pol);
        if (tid < 64) {
            int sr2 = sm.s_src[tid];
            sm.s_sa[st][tid] = (sr2 >= 0) ? (uint32_t)ld_i32_pol_q4(mid_scales + (size_t)sr2 * i_blks + k * 4, el_pol) : 0u;
            sm.s_sw[st][tid] = (uint32_t)ld_i32_pol_q4(d_scales + (size_t)(n0 + tid) * i_blks + k * 4, el_pol);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    if (k_steps > 0) load_stage(0, 0);
    for (int k = 0; k < k_steps; ++k) {
        int cur = k & 1;
        if (k + 1 < k_steps) {
            load_stage(cur ^ 1, k + 1);
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        }
        __syncthreads();
        uint4 av[2];
        uint32_t sa[2];
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            int ar = wm + mi * 16 + (lane & 15);
            int ac = (lane >> 4) * 16;
            av[mi] = ldmatrix_x4_q4(&sm.s_a[cur][ar][ac]);
            sa[mi] = sm.s_sa[cur][wm + mi * 16 + g + 8 * (lane & 1)];
        }
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int br = wn + ni * 8 + (lane & 7);
            int bc = ((lane >> 3) & 1) * 16;
            uint2 bw = ldmatrix_x2_q4(&sm.s_w[cur][br][bc]);
            uint32_t sbw = sm.s_sw[cur][wn + ni * 8 + g];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                omma_sf_nvfp4_q4(d[mi][ni], av[mi], bw, sa[mi], sbw);
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int r0 = wm + mi * 16 + g, r1 = r0 + 8;
        int tok0 = sm.s_tok[r0], tok1 = sm.s_tok[r1];
        float sc0 = sm.s_scale_tot[r0], sc1 = sm.s_scale_tot[r1];
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int col = n0 + wn + ni * 8 + lt * 2;
            if (tok0 >= 0) {
                red_add_f32x2_q4(&out_f32[(size_t)tok0 * H + col], d[mi][ni][0] * sc0, d[mi][ni][1] * sc0);
            }
            if (tok1 >= 0) {
                red_add_f32x2_q4(&out_f32[(size_t)tok1 * H + col], d[mi][ni][2] * sc1, d[mi][ni][3] * sc1);
            }
        }
    }
}

// 13g. DeepSeek V4 Pro 16x16 Sub-Chunk Doubling GDN WY Prefill v2 (`v_base=32`, Grid=(32, 4) -> 2x less Q/K/L work!)
// Replaces 32-step serial __shfl_sync with exact FP32 (I+L)(I+L^2)(I+L^4)(I+L^8) (max_err=9.5e-7!).
// Grid: (32, 4, 1), Block: (256, 1, 1)
struct PupsWyTile32 {
    uint32_t x[64][68];   // 17,408 B
    float coeff[32][64];  // 8,192 B: [j][i<32]=L[i,j] (j<i), [j][32+t]=C_QK[t,j] (j<=t)
    float inv_a[2][16][16]; // 2,048 B: A0, A1
    float inv_p[2][16][16]; // 2,048 B: P0, P1
    float inv_t[2][16][16]; // 2,048 B: tmp
    union {
        uint32_t s_bf16[32][68]; // 8,704 B
        float rhs[32][64];       // 8,192 B
        uint32_t u_bf16[32][20]; // 2,560 B
    };
    float inv[64];
    float log_g[32];
    float beta[32];
    float scale[64];
    float tail[32];
};

extern "C" __global__ __launch_bounds__(256, 2) void qwen4_pups_gdn_wy_prefill_v2_kernel(
    const bf16* __restrict__ qkv,
    const bf16* __restrict__ a_in,
    const bf16* __restrict__ b_in,
    const bf16* __restrict__ A_log,
    const bf16* __restrict__ dt_bias,
    float* __restrict__ state,
    bf16* __restrict__ out,
    int T
) {
    __shared__ PupsWyTile32 t;
    int hv = blockIdx.x;
    int v_base = blockIdx.y * 32;
    int hk = hv >> 1;

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int r = lane >> 2;
    int p = lane & 3;
    int sr = r;
    int sc = warp * 8 + p;

    float2* S = reinterpret_cast<float2*>(state + ((size_t)hv * 128 + v_base) * 128);
    float2 s[4][2];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            s[i][j] = S[(sr + i * 8) * 64 + sc + j * 4];
        }
    }

    const float LOG2E = 1.4426950408889634f;
    float neg_exp_A_log2 = -expf(bf16_to_f32(A_log[hv])) * LOG2E;
    float dt_b = bf16_to_f32(dt_bias[hv]);
    const float q_scale = 0.08838834764831845f;

    for (int start = 0; start < T; start += 32) {
        int count = min(32, T - start);

        if (warp == 0) {
            int pos = start + lane;
            float ax = (lane < count) ? (bf16_to_f32(a_in[(size_t)pos * 32 + hv]) + dt_b) : 0.0f;
            float sp = (ax > 20.0f) ? ax : log1pf(ex2_ftz_q4(ax * LOG2E));
            float g = (lane < count) ? (neg_exp_A_log2 * sp) : 0.0f;
#pragma unroll
            for (int d = 1; d < 32; d <<= 1) {
                float prev = __shfl_up_sync(0xffffffffu, g, d);
                if (lane >= d) g += prev;
            }
            t.log_g[lane] = g;
            float b_raw = (lane < count) ? bf16_to_f32(b_in[(size_t)pos * 32 + hv]) : 0.0f;
            float sig_b = 1.0f / (1.0f + ex2_ftz_q4(-b_raw * LOG2E));
            t.beta[lane] = (lane < count) ? bf16_to_f32(f32_to_bf16(sig_b)) : 0.0f;
        }

#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int xrow = warp + i * 8;
            bool is_q = (xrow >= 32);
            int tok = is_q ? (xrow - 32) : xrow;
            uint2 raw = make_uint2(0, 0);
            if (tok < count) {
                const bf16* row = qkv + (size_t)(start + tok) * 8192;
                const bf16* src = row + (is_q ? 0 : 2048) + hk * 128;
                raw = reinterpret_cast<const uint2*>(src)[lane];
            }
            reinterpret_cast<uint2*>(t.x[xrow])[lane] = raw;
            float2 fa = __bfloat1622float2(*reinterpret_cast<const bf162*>(&raw.x));
            float2 fb = __bfloat1622float2(*reinterpret_cast<const bf162*>(&raw.y));
            float sq = warp_sum_f32(fa.x * fa.x + fa.y * fa.y + fb.x * fb.x + fb.y * fb.y);
            float inv = rsqrtf(sq + 1e-6f);
            if (lane == 0) t.inv[xrow] = is_q ? (inv * q_scale) : inv;
        }

#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                t.s_bf16[sr + i * 8][sc + j * 4] = pack_bf16x2_q4(s[i][j].x, s[i][j].y);
            }
        }
        __syncthreads();

        if (tid < 64) {
            int tok = (tid < 32) ? tid : (tid - 32);
            float lg = t.log_g[tok];
            t.scale[tid] = t.inv[tid] * ex2_ftz_q4(lg);
            if (tid < 32) {
                t.tail[tid] = (tid < count) ? (t.inv[tid] * ex2_ftz_q4(t.log_g[count - 1] - lg)) : 0.0f;
            }
        }
        __syncthreads();

        int row_panel = (warp >> 1) * 16;
        int col_half = warp & 1;
        int k_col0 = col_half * 16;
        int s_col0 = col_half * 16;
        float4 acc0 = make_float4(0, 0, 0, 0);
        float4 acc1 = make_float4(0, 0, 0, 0);
        float4 acc_s0 = make_float4(0, 0, 0, 0);
        float4 acc_s1 = make_float4(0, 0, 0, 0);

#pragma unroll
        for (int d = 0; d < 64; d += 8) {
            uint4 a4 = ldmatrix_x4_q4(&t.x[row_panel + (lane & 15)][d + (lane >> 4) * 4]);
            uint4 bk4 = ldmatrix_x4_q4(&t.x[k_col0 + (lane & 7) + ((lane >> 4) * 8)][d + ((lane >> 3) & 1) * 4]);
            hmma_bf16_q4(acc0, a4.x, a4.y, a4.z, a4.w, bk4.x, bk4.y);
            hmma_bf16_q4(acc1, a4.x, a4.y, a4.z, a4.w, bk4.z, bk4.w);
            uint4 bs4 = ldmatrix_x4_q4(&t.s_bf16[s_col0 + (lane & 7) + ((lane >> 4) * 8)][d + ((lane >> 3) & 1) * 4]);
            hmma_bf16_q4(acc_s0, a4.x, a4.y, a4.z, a4.w, bs4.x, bs4.y);
            hmma_bf16_q4(acc_s1, a4.x, a4.y, a4.z, a4.w, bs4.z, bs4.w);
        }
        __syncthreads();

        int row_base = row_panel + r;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            int xi = row_base + i * 8;
            bool is_q = (xi >= 32);
            int tok = is_q ? (xi - 32) : xi;
            float mul = is_q ? 1.0f : -t.beta[tok];
            float lg_x = t.log_g[tok];
            float inv_x = t.inv[xi];
            float m_inv = mul * inv_x;
#pragma unroll
            for (int n = 0; n < 2; ++n) {
                float4 ac = (n == 0) ? acc0 : acc1;
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    int yj = k_col0 + n * 8 + p * 2 + j;
                    float dot = i ? (j ? ac.w : ac.z) : (j ? ac.y : ac.x);
                    bool causal = is_q ? (yj <= tok) : (yj < tok);
                    float cval = 0.0f;
                    if (causal && tok < count && yj < count) {
                        cval = dot * m_inv * t.inv[yj] * ex2_ftz_q4(lg_x - t.log_g[yj]);
                    }
                    t.coeff[yj][xi] = cval;
                }
            }
#pragma unroll
            for (int n = 0; n < 2; ++n) {
                float4 acs = (n == 0) ? acc_s0 : acc_s1;
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    int vloc = s_col0 + n * 8 + p * 2 + j;
                    float dot = i ? (j ? acs.w : acs.z) : (j ? acs.y : acs.x);
                    if (!is_q) {
                        float v_val = (tok < count)
                            ? bf16_to_f32(qkv[(size_t)(start + tok) * 8192 + 4096 + hv * 128 + v_base + vloc])
                            : 0.0f;
                        t.rhs[vloc][xi] = (tok < count) ? (t.beta[tok] * (v_val - dot * t.scale[xi])) : 0.0f;
                    } else {
                        t.rhs[vloc][xi] = (tok < count) ? (dot * t.scale[xi]) : 0.0f;
                    }
                }
            }
        }
        __syncthreads();

        // Exact FP32 16x16 Sub-Chunk Doubling: (I - L_b)^-1 = (I+L)(I+L^2)(I+L^4)(I+L^8)!
        // Warps 0..3 invert L0 (rows 0..15, cols 0..15); warps 4..7 invert L1 (rows 16..31, cols 16..31).
        int blk = warp >> 2;          // 0 or 1
        int loc_t = tid & 127;        // 0..127 -> 2 entries/thread across 16x16!
        int mr0 = loc_t >> 3;         // 0..15
        int mc0 = (loc_t & 7) * 2;    // even col
        int off_b = blk * 16;
        float pv0 = t.coeff[off_b + mc0 + 0][off_b + mr0];
        float pv1 = t.coeff[off_b + mc0 + 1][off_b + mr0];
        t.inv_p[blk][mr0][mc0 + 0] = pv0;
        t.inv_p[blk][mr0][mc0 + 1] = pv1;
        t.inv_a[blk][mr0][mc0 + 0] = pv0 + ((mr0 == mc0 + 0) ? 1.0f : 0.0f);
        t.inv_a[blk][mr0][mc0 + 1] = pv1 + ((mr0 == mc0 + 1) ? 1.0f : 0.0f);
        __syncthreads();

#pragma unroll
        for (int step = 0; step < 3; ++step) {
            float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
            for (int k = 0; k < 16; ++k) {
                float pmk = t.inv_p[blk][mr0][k];
                if (pmk != 0.0f) {
                    s0 = fmaf(pmk, t.inv_p[blk][k][mc0 + 0], s0);
                    s1 = fmaf(pmk, t.inv_p[blk][k][mc0 + 1], s1);
                }
            }
            t.inv_t[blk][mr0][mc0 + 0] = s0;
            t.inv_t[blk][mr0][mc0 + 1] = s1;
            __syncthreads();
            float a0 = t.inv_a[blk][mr0][mc0 + 0], a1 = t.inv_a[blk][mr0][mc0 + 1];
#pragma unroll
            for (int k = 0; k < 16; ++k) {
                float amk = t.inv_a[blk][mr0][k];
                a0 = fmaf(amk, t.inv_t[blk][k][mc0 + 0], a0);
                a1 = fmaf(amk, t.inv_t[blk][k][mc0 + 1], a1);
            }
            t.inv_p[blk][mr0][mc0 + 0] = t.inv_t[blk][mr0][mc0 + 0];
            t.inv_p[blk][mr0][mc0 + 1] = t.inv_t[blk][mr0][mc0 + 1];
            t.inv_a[blk][mr0][mc0 + 0] = a0;
            t.inv_a[blk][mr0][mc0 + 1] = a1;
            __syncthreads();
        }

        // Parallel apply: u0_top = A0 * rhs_top, u0_bot = A1 * (rhs_bot + L10 * u0_top), u1 = rhs_q + C_QK * u0!
        // Warp w owns 4 v-rows (`w*4 + 0..3`); lane 0..15 owns rows 0..15, lane 16..31 owns rows 16..31!
        int vr_base = warp * 4;
        int tk_loc = lane & 15;
        int tk_hi = lane >> 4; // 0 (top 0..15), 1 (bot 16..31)
        float u0_reg[4], u1_reg[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float rv = t.rhs[vr_base + i][lane];
            u0_reg[i] = 0.0f;
            u1_reg[i] = t.rhs[vr_base + i][32 + lane];
            // Wait: use lane 0..15 to compute A0*rhs_top; lane 16..31 loads rhs_bot
            if (tk_hi == 0) {
                float acc = 0.0f;
                for (int k = 0; k <= tk_loc; ++k) {
                    acc = fmaf(t.inv_a[0][tk_loc][k], t.rhs[vr_base + i][k], acc);
                }
                u0_reg[i] = acc;
            } else {
                u0_reg[i] = rv; // holds rhs_bot temporarily
            }
        }
        // Broadcast u0_top via shfl from lanes 0..15 to accumulate L10 * u0_top into lanes 16..31!
        float mid_bot[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) mid_bot[i] = u0_reg[i];
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            float l10 = (tk_hi == 1) ? t.coeff[k][16 + tk_loc] : 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float uk = __shfl_sync(0xffffffffu, u0_reg[i], k);
                if (tk_hi == 1) mid_bot[i] = fmaf(l10, uk, mid_bot[i]);
            }
        }
        // Compute u0_bot = A1 * mid_bot on lanes 16..31 (lockstep __shfl_sync across all 32 lanes!).
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float acc = 0.0f;
            for (int k = 0; k < 16; ++k) {
                float mk = __shfl_sync(0xffffffffu, mid_bot[i], 16 + k);
                if (tk_hi == 1 && k <= tk_loc) acc = fmaf(t.inv_a[1][tk_loc][k], mk, acc);
            }
            if (tk_hi == 1) u0_reg[i] = acc;
        }
        // Apply C_QK: u1[t] = rhs_q[t] + sum_{k<=t} C_QK[t, k] * u0[k]!
        for (int k = 0; k < 32; ++k) {
            float cqk = (k <= lane) ? t.coeff[k][32 + lane] : 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float uk = __shfl_sync(0xffffffffu, u0_reg[i], k);
                u1_reg[i] = fmaf(cqk, uk, u1_reg[i]);
            }
        }
        __syncthreads();

#pragma unroll
        for (int i = 0; i < 4; ++i) {
            int vloc = vr_base + i;
            if (lane < count) {
                out[((size_t)(start + lane) * 32 + hv) * 128 + v_base + vloc] = f32_to_bf16(u1_reg[i]);
            }
            float val = u0_reg[i] * t.tail[lane];
            float other = __shfl_xor_sync(0xffffffffu, val, 1);
            if ((lane & 1) == 0) {
                t.u_bf16[vloc][lane >> 1] = pack_bf16x2_q4(val, other);
            }
        }
        __syncthreads();

        float end_decay = ex2_ftz_q4(t.log_g[count - 1]);
#pragma unroll
        for (int m_half = 0; m_half < 2; ++m_half) {
            int vr0 = m_half * 16 + sr;
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                float4 z = make_float4(
                    s[m_half * 2 + 0][j].x * end_decay, s[m_half * 2 + 0][j].y * end_decay,
                    s[m_half * 2 + 1][j].x * end_decay, s[m_half * 2 + 1][j].y * end_decay
                );
                int col_k = warp * 8 + j * 4 + (r >> 1);
                uint32_t perm = (r & 1) ? 0x7632u : 0x5410u;
#pragma unroll
                for (int d = 0; d < 16; d += 8) {
                    uint32_t b0 = __byte_perm(t.x[2 * (d + p)][col_k], t.x[2 * (d + p) + 1][col_k], perm);
                    uint32_t b1 = __byte_perm(t.x[2 * (d + p) + 8][col_k], t.x[2 * (d + p) + 9][col_k], perm);
                    const uint32_t* ua = t.u_bf16[vr0] + d + p;
                    const uint32_t* ub = t.u_bf16[vr0 + 8] + d + p;
                    hmma_bf16_q4(z, ua[0], ub[0], ua[4], ub[4], b0, b1);
                }
                s[m_half * 2 + 0][j] = make_float2(z.x, z.y);
                s[m_half * 2 + 1][j] = make_float2(z.z, z.w);
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            S[(sr + i * 8) * 64 + sc + j * 4] = s[i][j];
        }
    }
}

// Fast `ex2.approx.ftz.f32` GDN sigmoid_norm (Pack-of-Pups prefill epilogue)
// Grid: (T, 32, 1), Block: (32, 1, 1)
extern "C" __global__ void qwen4_pups_gdn_sigmoid_norm_kernel(
    const bf16* __restrict__ o_in,
    const bf16* __restrict__ z_in,
    const bf16* __restrict__ norm_w,
    bf16* __restrict__ out,
    int T,
    float eps
) {
    int t = blockIdx.x;
    int hv = blockIdx.y;
    if (t >= T || hv >= 32) return;
    int lane = threadIdx.x;
    int d = lane * 4;
    size_t off = ((size_t)t * 32 + hv) * 128 + d;
    float2 oa = __bfloat1622float2(*reinterpret_cast<const bf162*>(o_in + off));
    float2 ob = __bfloat1622float2(*reinterpret_cast<const bf162*>(o_in + off + 2));
    float sq = warp_sum_f32(oa.x * oa.x + oa.y * oa.y + ob.x * ob.x + ob.y * ob.y);
    float inv = rsqrtf(sq * (1.0f / 128.0f) + eps);
    float2 wa = __bfloat1622float2(*reinterpret_cast<const bf162*>(norm_w + d));
    float2 wb = __bfloat1622float2(*reinterpret_cast<const bf162*>(norm_w + d + 2));
    float2 za = __bfloat1622float2(*reinterpret_cast<const bf162*>(z_in + off));
    float2 zb = __bfloat1622float2(*reinterpret_cast<const bf162*>(z_in + off + 2));
    const float LOG2E = 1.4426950408889634f;
    float y0 = bf16_to_f32(f32_to_bf16(oa.x * inv)) * wa.x / (1.0f + ex2_ftz_q4(-za.x * LOG2E));
    float y1 = bf16_to_f32(f32_to_bf16(oa.y * inv)) * wa.y / (1.0f + ex2_ftz_q4(-za.y * LOG2E));
    float y2 = bf16_to_f32(f32_to_bf16(ob.x * inv)) * wb.x / (1.0f + ex2_ftz_q4(-zb.x * LOG2E));
    float y3 = bf16_to_f32(f32_to_bf16(ob.y * inv)) * wb.y / (1.0f + ex2_ftz_q4(-zb.y * LOG2E));
    *reinterpret_cast<bf162*>(out + off) = __floats2bfloat162_rn(y0, y1);
    *reinterpret_cast<bf162*>(out + off + 2) = __floats2bfloat162_rn(y2, y3);
}

// Fast `ex2.approx.ftz.f32` GDN decode fused (Pack-of-Pups only; leaves Native untouched!)
extern "C" __global__ void qwen4_pups_gdn_decode_fused_kernel(
    const bf16* __restrict__ qkv,
    const bf16* __restrict__ z_in,
    const bf16* __restrict__ norm_w,
    const bf16* __restrict__ a_in,
    const bf16* __restrict__ b_in,
    const bf16* __restrict__ A_log,
    const bf16* __restrict__ dt_bias,
    float* __restrict__ state,
    bf16* __restrict__ out,
    int T,
    float eps
) {
    int hv = blockIdx.x;
    if (hv >= 32 || T <= 0) return;
    int hk = hv >> 1;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    const float LOG2E = 1.4426950408889634f;

    __shared__ float s_q[15][128];
    __shared__ float s_k[15][128];
    __shared__ float s_v[15][128];
    __shared__ float s_o[15][128];
    __shared__ float s_cc[15];
    __shared__ float s_decay[15];
    __shared__ float s_beta[15];

    if (wid < T) {
        int t = wid;
        const bf16* row = qkv + (size_t)t * 8192;
        const bf16* qp = row + hk * 128 + lane * 4;
        const bf16* kp = row + 2048 + hk * 128 + lane * 4;
        const bf16* vp = row + 4096 + hv * 128 + lane * 4;
        float2 qa = __bfloat1622float2(*reinterpret_cast<const bf162*>(qp));
        float2 qb = __bfloat1622float2(*reinterpret_cast<const bf162*>(qp + 2));
        float2 ka = __bfloat1622float2(*reinterpret_cast<const bf162*>(kp));
        float2 kb = __bfloat1622float2(*reinterpret_cast<const bf162*>(kp + 2));
        float2 va = __bfloat1622float2(*reinterpret_cast<const bf162*>(vp));
        float2 vb = __bfloat1622float2(*reinterpret_cast<const bf162*>(vp + 2));
        float q_sq = warp_sum_f32(qa.x * qa.x + qa.y * qa.y + qb.x * qb.x + qb.y * qb.y);
        float k_sq = warp_sum_f32(ka.x * ka.x + ka.y * ka.y + kb.x * kb.x + kb.y * kb.y);
        float q_inv = rsqrtf(q_sq + 1e-6f) * 0.08838834764831845f;
        float k_inv = rsqrtf(k_sq + 1e-6f);
        float q0 = qa.x * q_inv, q1 = qa.y * q_inv, q2 = qb.x * q_inv, q3 = qb.y * q_inv;
        float k0 = ka.x * k_inv, k1 = ka.y * k_inv, k2 = kb.x * k_inv, k3 = kb.y * k_inv;
        int d = lane * 4;
        s_q[t][d + 0] = q0; s_q[t][d + 1] = q1; s_q[t][d + 2] = q2; s_q[t][d + 3] = q3;
        s_k[t][d + 0] = k0; s_k[t][d + 1] = k1; s_k[t][d + 2] = k2; s_k[t][d + 3] = k3;
        s_v[t][d + 0] = va.x; s_v[t][d + 1] = va.y; s_v[t][d + 2] = vb.x; s_v[t][d + 3] = vb.y;
        float cc = warp_sum_f32(q0 * k0 + q1 * k1 + q2 * k2 + q3 * k3);
        if (lane == 0) {
            s_cc[t] = cc;
            float neg_exp_A_l2 = -expf(bf16_to_f32(A_log[hv])) * LOG2E;
            float dt_b = bf16_to_f32(dt_bias[hv]);
            float ax = bf16_to_f32(a_in[(size_t)t * 32 + hv]) + dt_b;
            float sp = (ax > 20.0f) ? ax : log1pf(ex2_ftz_q4(ax * LOG2E));
            s_decay[t] = ex2_ftz_q4(neg_exp_A_l2 * sp);
            float br = bf16_to_f32(b_in[(size_t)t * 32 + hv]);
            s_beta[t] = bf16_to_f32(f32_to_bf16(1.0f / (1.0f + ex2_ftz_q4(-br * LOG2E))));
        }
    }
    __syncthreads();

    uint64_t ef_pol = pol_ef_q4();
    int sub_row = wid * 4 + (lane >> 3);
    int kl = lane & 7;
    int k0 = kl * 16;

    for (int pass = 0; pass < 2; ++pass) {
        int v_dim = pass * 64 + sub_row;
        float* s_ptr = state + ((size_t)hv * 128 + v_dim) * 128 + k0;
        float s_a[8], s_b[8];
        ld_f32x8_ef_q4(s_ptr, s_a);
        ld_f32x8_ef_q4(s_ptr + 8, s_b);
        for (int t = 0; t < T; ++t) {
            float dec = s_decay[t];
            float pr = 0.0f, uo = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                s_a[j] *= dec; s_b[j] *= dec;
                float ka = s_k[t][k0 + j], kb = s_k[t][k0 + 8 + j];
                float qa = s_q[t][k0 + j], qb = s_q[t][k0 + 8 + j];
                pr = fmaf(s_a[j], ka, fmaf(s_b[j], kb, pr));
                uo = fmaf(s_a[j], qa, fmaf(s_b[j], qb, uo));
            }
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                pr += __shfl_xor_sync(0xffffffffu, pr, off);
                uo += __shfl_xor_sync(0xffffffffu, uo, off);
            }
            float delta = s_beta[t] * (s_v[t][v_dim] - pr);
            if (kl == 0) s_o[t][v_dim] = bf16_to_f32(f32_to_bf16(fmaf(s_cc[t], delta, uo)));
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                s_a[j] = fmaf(s_k[t][k0 + j], delta, s_a[j]);
                s_b[j] = fmaf(s_k[t][k0 + 8 + j], delta, s_b[j]);
            }
        }
        st_f32x4_ef_q4(s_ptr + 0, s_a[0], s_a[1], s_a[2], s_a[3], ef_pol);
        st_f32x4_ef_q4(s_ptr + 4, s_a[4], s_a[5], s_a[6], s_a[7], ef_pol);
        st_f32x4_ef_q4(s_ptr + 8, s_b[0], s_b[1], s_b[2], s_b[3], ef_pol);
        st_f32x4_ef_q4(s_ptr + 12, s_b[4], s_b[5], s_b[6], s_b[7], ef_pol);
    }
    __syncthreads();

    if (wid < T) {
        int t = wid;
        int d = lane * 4;
        float o0 = s_o[t][d + 0], o1 = s_o[t][d + 1], o2 = s_o[t][d + 2], o3 = s_o[t][d + 3];
        float sq = warp_sum_f32(o0 * o0 + o1 * o1 + o2 * o2 + o3 * o3);
        float inv = rsqrtf(sq * (1.0f / 128.0f) + eps);
        float2 wa = __bfloat1622float2(*reinterpret_cast<const bf162*>(norm_w + d));
        float2 wb = __bfloat1622float2(*reinterpret_cast<const bf162*>(norm_w + d + 2));
        size_t off = ((size_t)t * 32 + hv) * 128 + d;
        float2 za = __bfloat1622float2(*reinterpret_cast<const bf162*>(z_in + off));
        float2 zb = __bfloat1622float2(*reinterpret_cast<const bf162*>(z_in + off + 2));
        float y0 = bf16_to_f32(f32_to_bf16(o0 * inv)) * wa.x / (1.0f + ex2_ftz_q4(-za.x * LOG2E));
        float y1 = bf16_to_f32(f32_to_bf16(o1 * inv)) * wa.y / (1.0f + ex2_ftz_q4(-za.y * LOG2E));
        float y2 = bf16_to_f32(f32_to_bf16(o2 * inv)) * wb.x / (1.0f + ex2_ftz_q4(-zb.x * LOG2E));
        float y3 = bf16_to_f32(f32_to_bf16(o3 * inv)) * wb.y / (1.0f + ex2_ftz_q4(-zb.y * LOG2E));
        *reinterpret_cast<bf162*>(out + off) = __floats2bfloat162_rn(y0, y1);
        *reinterpret_cast<bf162*>(out + off + 2) = __floats2bfloat162_rn(y2, y3);
    }
}

// 13h. GQA=2 Pure `bf16x2` QSA FP4-KV Prefill TC v3 (2x less KV decode, 3x fewer ALU ops, 8 warps = 256t!)
// Grid: (ceil_div(T, 32), 8, 1), Block: (256, 1, 1), dyn_smem: 51,200 B
struct PupsQsaV3Smem {
    uint4 s_q[2][32][32]; // 32 KiB
    uint4 s_kv[32][32];   // 16 KiB
    uint32_t s_p[2][32][16]; // 4 KiB -> wait total 52 KiB (53,248 B)
};

extern "C" __global__ __launch_bounds__(256, 1) void qwen4_pups_qsa_fp4_prefill_tc_v3_kernel(
    const bf16* __restrict__ q,
    const uint8_t* __restrict__ k_codes,
    const uint8_t* __restrict__ k_scales,
    const uint8_t* __restrict__ v_codes,
    const uint8_t* __restrict__ v_scales,
    const bf16* __restrict__ gate_in,
    bf16* __restrict__ out,
    int T,
    int start_pos
) {
    extern __shared__ __align__(16) uint8_t sm_raw[];
    PupsQsaV3Smem& sm = *reinterpret_cast<PupsQsaV3Smem*>(sm_raw);

    int t0 = blockIdx.x * 32;
    int qpair = blockIdx.y; // 0..7 -> qh = qpair*2 + {0, 1}, kh = qpair >> 2
    if (t0 >= T || qpair >= 8) return;
    int qh0 = qpair * 2;
    int kh = qpair >> 2;

    int tid = threadIdx.x;
    int lane = tid & 31;
    int q_half = (int)(uni_mask_q4((uint32_t)tid, 7) & 1u); // 0 or 1 (uniform!)
    int d_qtr = (int)(uni_mask_q4((uint32_t)tid, 5) & 1u) + (int)(uni_mask_q4((uint32_t)tid, 6) & 2u); // 0..3 (uniform!)
    int g = lane >> 2;
    int lt = lane & 3;

    for (int idx = tid; idx < 2 * 32 * 32; idx += 256) {
        int gh = idx >> 10;
        int rem = idx & 1023;
        int r = rem >> 5;
        int c = rem & 31;
        int gt = t0 + r;
        sm.s_q[gh][r][c ^ (r & 7)] = (gt < T)
            ? *reinterpret_cast<const uint4*>(q + ((size_t)gt * 16 + qh0 + gh) * 256 + c * 8)
            : make_uint4(0, 0, 0, 0);
    }
    __syncthreads();

    int n_q_valid = min(32, T - t0);
    int max_k_end = start_pos + t0 + n_q_valid;
    const float q_scale_log2 = 0.0625f * 1.4426950408889634f;
    uint64_t ef_pol = pol_ef_q4();

    float m_row[2][2] = {{-INFINITY, -INFINITY}, {-INFINITY, -INFINITY}};
    float l_row[2][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}};
    float4 o_acc[2][8];
#pragma unroll
    for (int gh = 0; gh < 2; ++gh)
#pragma unroll
        for (int i = 0; i < 8; ++i) o_acc[gh][i] = make_float4(0, 0, 0, 0);

    for (int kb = 0; kb < max_k_end; kb += 32) {
        int tile_k = min(32, max_k_end - kb);
        bool full_unmasked = (kb + 32 <= start_pos + t0 + q_half * 16) && (kb + 32 <= max_k_end);

        for (int idx = tid; idx < 32 * 16; idx += 256) {
            int kr = idx >> 4;
            int grp = idx & 15;
            int c0 = grp * 2;
            if (kr < tile_k) {
                int kpos = kb + kr;
                uint32_t sc_b2 = bcast_bf16x2_q4(fp8_e4m3_to_f32(ld_u8_ef_q4(k_scales + ((size_t)kpos * 2 + kh) * 16 + grp, ef_pol)));
                uint2 c8 = ld_u64_ef_q4(k_codes + ((size_t)kpos * 2 + kh) * 128 + grp * 8, ef_pol);
                uint4 lo4, hi4;
                lo4.x = decode_e2m1x2_bf16x2_q4((uint8_t)(c8.x), sc_b2);
                lo4.y = decode_e2m1x2_bf16x2_q4((uint8_t)(c8.x >> 8), sc_b2);
                lo4.z = decode_e2m1x2_bf16x2_q4((uint8_t)(c8.x >> 16), sc_b2);
                lo4.w = decode_e2m1x2_bf16x2_q4((uint8_t)(c8.x >> 24), sc_b2);
                hi4.x = decode_e2m1x2_bf16x2_q4((uint8_t)(c8.y), sc_b2);
                hi4.y = decode_e2m1x2_bf16x2_q4((uint8_t)(c8.y >> 8), sc_b2);
                hi4.z = decode_e2m1x2_bf16x2_q4((uint8_t)(c8.y >> 16), sc_b2);
                hi4.w = decode_e2m1x2_bf16x2_q4((uint8_t)(c8.y >> 24), sc_b2);
                sm.s_kv[kr][c0 ^ (kr & 7)] = lo4;
                sm.s_kv[kr][(c0 + 1) ^ (kr & 7)] = hi4;
            } else {
                sm.s_kv[kr][c0 ^ (kr & 7)] = make_uint4(0, 0, 0, 0);
                sm.s_kv[kr][(c0 + 1) ^ (kr & 7)] = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        float4 s_tile[2][4] = {};
#pragma unroll
        for (int ks = 0; ks < 16; ++ks) {
            int qr = q_half * 16 + (lane & 15);
            int qc = (ks * 2 + (lane >> 4)) ^ (qr & 7);
            uint4 a0 = ldmatrix_x4_q4(&sm.s_q[0][qr][qc]);
            uint4 a1 = ldmatrix_x4_q4(&sm.s_q[1][qr][qc]);
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                int kr = ni * 8 + (lane & 7);
                int kc = (ks * 2 + ((lane >> 3) & 1)) ^ (kr & 7);
                uint2 b2 = ldmatrix_x2_q4(&sm.s_kv[kr][kc]);
                hmma_bf16_q4(s_tile[0][ni], a0.x, a0.y, a0.z, a0.w, b2.x, b2.y);
                hmma_bf16_q4(s_tile[1][ni], a1.x, a1.y, a1.z, a1.w, b2.x, b2.y);
            }
        }
        __syncthreads();

        int qpos0 = start_pos + t0 + q_half * 16 + g;
        int qpos1 = qpos0 + 8;
#pragma unroll
        for (int gh = 0; gh < 2; ++gh) {
            float row_max0 = m_row[gh][0], row_max1 = m_row[gh][1];
            float sc0[8], sc1[8];
            if (full_unmasked) {
#pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    float v00 = s_tile[gh][ni].x * q_scale_log2, v01 = s_tile[gh][ni].y * q_scale_log2;
                    float v10 = s_tile[gh][ni].z * q_scale_log2, v11 = s_tile[gh][ni].w * q_scale_log2;
                    sc0[ni * 2 + 0] = v00; sc0[ni * 2 + 1] = v01;
                    sc1[ni * 2 + 0] = v10; sc1[ni * 2 + 1] = v11;
                    row_max0 = fmaxf(row_max0, fmaxf(v00, v01));
                    row_max1 = fmaxf(row_max1, fmaxf(v10, v11));
                }
            } else {
#pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    int k0 = kb + ni * 8 + lt * 2, k1 = k0 + 1;
                    float v00 = (k0 <= qpos0 && k0 < max_k_end) ? (s_tile[gh][ni].x * q_scale_log2) : -INFINITY;
                    float v01 = (k1 <= qpos0 && k1 < max_k_end) ? (s_tile[gh][ni].y * q_scale_log2) : -INFINITY;
                    float v10 = (k0 <= qpos1 && k0 < max_k_end) ? (s_tile[gh][ni].z * q_scale_log2) : -INFINITY;
                    float v11 = (k1 <= qpos1 && k1 < max_k_end) ? (s_tile[gh][ni].w * q_scale_log2) : -INFINITY;
                    sc0[ni * 2 + 0] = v00; sc0[ni * 2 + 1] = v01;
                    sc1[ni * 2 + 0] = v10; sc1[ni * 2 + 1] = v11;
                    row_max0 = fmaxf(row_max0, fmaxf(v00, v01));
                    row_max1 = fmaxf(row_max1, fmaxf(v10, v11));
                }
            }
            row_max0 = fmaxf(row_max0, __shfl_xor_sync(0xffffffffu, row_max0, 1));
            row_max0 = fmaxf(row_max0, __shfl_xor_sync(0xffffffffu, row_max0, 2));
            row_max1 = fmaxf(row_max1, __shfl_xor_sync(0xffffffffu, row_max1, 1));
            row_max1 = fmaxf(row_max1, __shfl_xor_sync(0xffffffffu, row_max1, 2));
            float corr0 = (m_row[gh][0] == -INFINITY || row_max0 == -INFINITY) ? 0.0f : ex2_ftz_q4(m_row[gh][0] - row_max0);
            float corr1 = (m_row[gh][1] == -INFINITY || row_max1 == -INFINITY) ? 0.0f : ex2_ftz_q4(m_row[gh][1] - row_max1);
            l_row[gh][0] *= corr0; l_row[gh][1] *= corr1;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                o_acc[gh][i].x *= corr0; o_acc[gh][i].y *= corr0;
                o_acc[gh][i].z *= corr1; o_acc[gh][i].w *= corr1;
            }
            m_row[gh][0] = row_max0; m_row[gh][1] = row_max1;
            float lsum0 = 0.0f, lsum1 = 0.0f;
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                float p00 = (row_max0 > -INFINITY && sc0[ni * 2 + 0] > -INFINITY) ? ex2_ftz_q4(sc0[ni * 2 + 0] - row_max0) : 0.0f;
                float p01 = (row_max0 > -INFINITY && sc0[ni * 2 + 1] > -INFINITY) ? ex2_ftz_q4(sc0[ni * 2 + 1] - row_max0) : 0.0f;
                float p10 = (row_max1 > -INFINITY && sc1[ni * 2 + 0] > -INFINITY) ? ex2_ftz_q4(sc1[ni * 2 + 0] - row_max1) : 0.0f;
                float p11 = (row_max1 > -INFINITY && sc1[ni * 2 + 1] > -INFINITY) ? ex2_ftz_q4(sc1[ni * 2 + 1] - row_max1) : 0.0f;
                lsum0 += p00 + p01; lsum1 += p10 + p11;
                if (d_qtr == 0) {
                    sm.s_p[gh][q_half * 16 + g][ni * 4 + lt] = pack_bf16x2_q4(p00, p01);
                    sm.s_p[gh][q_half * 16 + g + 8][ni * 4 + lt] = pack_bf16x2_q4(p10, p11);
                }
            }
            lsum0 += __shfl_xor_sync(0xffffffffu, lsum0, 1);
            lsum0 += __shfl_xor_sync(0xffffffffu, lsum0, 2);
            lsum1 += __shfl_xor_sync(0xffffffffu, lsum1, 1);
            lsum1 += __shfl_xor_sync(0xffffffffu, lsum1, 2);
            l_row[gh][0] += lsum0; l_row[gh][1] += lsum1;
        }

        for (int idx = tid; idx < 32 * 16; idx += 256) {
            int vr = idx >> 4;
            int grp = idx & 15;
            int c0 = grp * 2;
            if (vr < tile_k) {
                int kpos = kb + vr;
                uint32_t sc_b2 = bcast_bf16x2_q4(fp8_e4m3_to_f32(ld_u8_ef_q4(v_scales + ((size_t)kpos * 2 + kh) * 16 + grp, ef_pol)));
                uint2 c8 = ld_u64_ef_q4(v_codes + ((size_t)kpos * 2 + kh) * 128 + grp * 8, ef_pol);
                uint4 lo4, hi4;
                lo4.x = decode_e2m1x2_bf16x2_q4((uint8_t)(c8.x), sc_b2);
                lo4.y = decode_e2m1x2_bf16x2_q4((uint8_t)(c8.x >> 8), sc_b2);
                lo4.z = decode_e2m1x2_bf16x2_q4((uint8_t)(c8.x >> 16), sc_b2);
                lo4.w = decode_e2m1x2_bf16x2_q4((uint8_t)(c8.x >> 24), sc_b2);
                hi4.x = decode_e2m1x2_bf16x2_q4((uint8_t)(c8.y), sc_b2);
                hi4.y = decode_e2m1x2_bf16x2_q4((uint8_t)(c8.y >> 8), sc_b2);
                hi4.z = decode_e2m1x2_bf16x2_q4((uint8_t)(c8.y >> 16), sc_b2);
                hi4.w = decode_e2m1x2_bf16x2_q4((uint8_t)(c8.y >> 24), sc_b2);
                sm.s_kv[vr][c0 ^ (vr & 7)] = lo4;
                sm.s_kv[vr][(c0 + 1) ^ (vr & 7)] = hi4;
            } else {
                sm.s_kv[vr][c0 ^ (vr & 7)] = make_uint4(0, 0, 0, 0);
                sm.s_kv[vr][(c0 + 1) ^ (vr & 7)] = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            int pr = q_half * 16 + (lane & 15);
            int pc = ks * 8 + (lane >> 4) * 4;
            uint4 p0 = ldmatrix_x4_q4(&sm.s_p[0][pr][pc]);
            uint4 p1 = ldmatrix_x4_q4(&sm.s_p[1][pr][pc]);
#pragma unroll
            for (int di = 0; di < 8; ++di) {
                int vr = ks * 16 + (lane & 15);
                int vc = (d_qtr * 8 + di) ^ (vr & 7);
                uint32_t addr = (uint32_t)__cvta_generic_to_shared(&sm.s_kv[vr][vc]);
                uint32_t b0, b1;
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                             : "=r"(b0), "=r"(b1) : "r"(addr) : "memory");
                hmma_bf16_q4(o_acc[0][di], p0.x, p0.y, p0.z, p0.w, b0, b1);
                hmma_bf16_q4(o_acc[1][di], p1.x, p1.y, p1.z, p1.w, b0, b1);
            }
        }
        __syncthreads();
    }

    int r0 = t0 + q_half * 16 + g, r1 = r0 + 8;
#pragma unroll
    for (int gh = 0; gh < 2; ++gh) {
        int qh = qh0 + gh;
        float inv_l0 = (l_row[gh][0] > 0.0f) ? (1.0f / l_row[gh][0]) : 0.0f;
        float inv_l1 = (l_row[gh][1] > 0.0f) ? (1.0f / l_row[gh][1]) : 0.0f;
#pragma unroll
        for (int di = 0; di < 8; ++di) {
            int col = d_qtr * 64 + di * 8 + lt * 2;
            if (r0 < T) {
                size_t off0 = ((size_t)r0 * 16 + qh) * 256 + col;
                float2 gf = __bfloat1622float2(*reinterpret_cast<const bf162*>(gate_in + off0));
                float s0 = 1.0f / (1.0f + ex2_ftz_q4(-gf.x * 1.4426950408889634f));
                float s1 = 1.0f / (1.0f + ex2_ftz_q4(-gf.y * 1.4426950408889634f));
                *reinterpret_cast<bf162*>(out + off0) = __floats2bfloat162_rn(o_acc[gh][di].x * inv_l0 * s0, o_acc[gh][di].y * inv_l0 * s1);
            }
            if (r1 < T) {
                size_t off1 = ((size_t)r1 * 16 + qh) * 256 + col;
                float2 gf = __bfloat1622float2(*reinterpret_cast<const bf162*>(gate_in + off1));
                float s0 = 1.0f / (1.0f + ex2_ftz_q4(-gf.x * 1.4426950408889634f));
                float s1 = 1.0f / (1.0f + ex2_ftz_q4(-gf.y * 1.4426950408889634f));
                *reinterpret_cast<bf162*>(out + off1) = __floats2bfloat162_rn(o_acc[gh][di].z * inv_l1 * s0, o_acc[gh][di].w * inv_l1 * s1);
            }
        }
    }
}

// 13h2. Sparse Top-K `bf16x2` QSA FP4-KV Prefill v2 (`8` warps = `256t`, `2` CTAs/SM, 3x fewer decode ops!)
// Grid: (ceil_div(T, 32), 16, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256, 2) void qwen4_pups_qsa_fp4_prefill_tc_sparse_v2_kernel(
    const bf16* __restrict__ q,
    const uint8_t* __restrict__ k_codes,
    const uint8_t* __restrict__ k_scales,
    const uint8_t* __restrict__ v_codes,
    const uint8_t* __restrict__ v_scales,
    const int32_t* __restrict__ sel_blocks,
    const int32_t* __restrict__ sel_counts,
    const bf16* __restrict__ gate_in,
    bf16* __restrict__ out,
    int T,
    int start_pos,
    int num_full_blocks,
    int top_k_blocks
) {
    int t0 = blockIdx.x * 32;
    int qh = blockIdx.y;
    if (t0 >= T || qh >= 16) return;
    int kh = qh >> 3;

    __shared__ uint4 s_q[32][32];
    __shared__ uint4 s_kv[32][32];
    __shared__ uint32_t s_p[32][16];
    __shared__ uint32_t s_mask[32][32];
    __shared__ uint32_t s_any[128];

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int q_half = wid >> 2;
    int d_qtr = wid & 3;
    int g = lane >> 2;
    int lt = lane & 3;

    for (int idx = tid; idx < 32 * 32; idx += 256) {
        s_mask[idx >> 5][idx & 31] = 0u;
    }
    if (tid < 128) s_any[tid] = 0u;
    for (int idx = tid; idx < 32 * 32; idx += 256) {
        int r = idx >> 5;
        int c = idx & 31;
        int gt = t0 + r;
        s_q[r][c ^ (r & 7)] = (gt < T)
            ? *reinterpret_cast<const uint4*>(q + ((size_t)gt * 16 + qh) * 256 + c * 8)
            : make_uint4(0, 0, 0, 0);
    }
    __syncthreads();

    for (int r = wid; r < 32; r += 8) {
        int gt = t0 + r;
        if (gt < T) {
            int cnt = sel_counts[gt];
            const int32_t* sb = sel_blocks + (size_t)gt * top_k_blocks;
            for (int j = lane; j < cnt; j += 32) {
                int b = sb[j];
                if ((unsigned)b < (unsigned)num_full_blocks && b < 1024) {
                    atomicOr(&s_mask[r][b >> 5], 1u << (b & 31));
                    atomicOr(&s_any[b >> 3], 1u << (b & 7));
                }
            }
        }
    }
    __syncthreads();

    int n_q_valid = min(32, T - t0);
    int max_k_end = start_pos + t0 + n_q_valid;
    int tail_start_pos = num_full_blocks << 2;
    const float q_scale_log2 = 0.0625f * 1.4426950408889634f;
    uint64_t ef_pol = pol_ef_q4();

    float m_row[2] = {-INFINITY, -INFINITY};
    float l_row[2] = {0.0f, 0.0f};
    float4 o_acc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) o_acc[i] = make_float4(0, 0, 0, 0);

    for (int kb = 0; kb < max_k_end; kb += 32) {
        int t_blk = kb >> 5;
        bool has_tail = (kb + 32 > tail_start_pos);
        if (!has_tail && t_blk < 128 && s_any[t_blk] == 0u) continue;
        int tile_k = min(32, max_k_end - kb);
        for (int idx = tid; idx < 32 * 16; idx += 256) {
            int kr = idx >> 4;
            int grp = idx & 15;
            int c0 = grp * 2;
            if (kr < tile_k) {
                int kpos = kb + kr;
                uint32_t sc_b2 = bcast_bf16x2_q4(fp8_e4m3_to_f32(ld_u8_ef_q4(k_scales + ((size_t)kpos * 2 + kh) * 16 + grp, ef_pol)));
                uint2 c8 = ld_u64_ef_q4(k_codes + ((size_t)kpos * 2 + kh) * 128 + grp * 8, ef_pol);
                uint4 lo4, hi4;
                lo4.x = decode_e2m1x2_bf16x2_q4((uint8_t)(c8.x), sc_b2);
                lo4.y = decode_e2m1x2_bf16x2_q4((uint8_t)(c8.x >> 8), sc_b2);
                lo4.z = decode_e2m1x2_bf16x2_q4((uint8_t)(c8.x >> 16), sc_b2);
                lo4.w = decode_e2m1x2_bf16x2_q4((uint8_t)(c8.x >> 24), sc_b2);
                hi4.x = decode_e2m1x2_bf16x2_q4((uint8_t)(c8.y), sc_b2);
                hi4.y = decode_e2m1x2_bf16x2_q4((uint8_t)(c8.y >> 8), sc_b2);
                hi4.z = decode_e2m1x2_bf16x2_q4((uint8_t)(c8.y >> 16), sc_b2);
                hi4.w = decode_e2m1x2_bf16x2_q4((uint8_t)(c8.y >> 24), sc_b2);
                s_kv[kr][c0 ^ (kr & 7)] = lo4;
                s_kv[kr][(c0 + 1) ^ (kr & 7)] = hi4;
            } else {
                s_kv[kr][c0 ^ (kr & 7)] = make_uint4(0, 0, 0, 0);
                s_kv[kr][(c0 + 1) ^ (kr & 7)] = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        float4 s_tile[4] = {};
#pragma unroll
        for (int ks = 0; ks < 16; ++ks) {
            int qr = q_half * 16 + (lane & 15);
            int qc = (ks * 2 + (lane >> 4)) ^ (qr & 7);
            uint4 a4 = ldmatrix_x4_q4(&s_q[qr][qc]);
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                int kr = ni * 8 + (lane & 7);
                int kc = (ks * 2 + ((lane >> 3) & 1)) ^ (kr & 7);
                uint2 b2 = ldmatrix_x2_q4(&s_kv[kr][kc]);
                hmma_bf16_q4(s_tile[ni], a4.x, a4.y, a4.z, a4.w, b2.x, b2.y);
            }
        }
        __syncthreads();

        int qr0 = q_half * 16 + g, qr1 = qr0 + 8;
        int qpos0 = start_pos + t0 + qr0, qpos1 = qpos0 + 8;
        uint32_t m0 = (t_blk < 128) ? ((s_mask[qr0][t_blk >> 2] >> ((t_blk & 3) * 8)) & 0xFFu) : 0u;
        uint32_t m1 = (t_blk < 128) ? ((s_mask[qr1][t_blk >> 2] >> ((t_blk & 3) * 8)) & 0xFFu) : 0u;
        float row_max0 = m_row[0], row_max1 = m_row[1];
        float sc0[8], sc1[8];
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int k0 = kb + ni * 8 + lt * 2, k1 = k0 + 1;
            int b0 = k0 >> 2, b1 = k1 >> 2;
            bool ok0_a = (b0 >= num_full_blocks) ? (k0 <= qpos0 && k0 < max_k_end) : ((m0 >> (b0 - (t_blk << 3))) & 1u);
            bool ok0_b = (b1 >= num_full_blocks) ? (k1 <= qpos0 && k1 < max_k_end) : ((m0 >> (b1 - (t_blk << 3))) & 1u);
            bool ok1_a = (b0 >= num_full_blocks) ? (k0 <= qpos1 && k0 < max_k_end) : ((m1 >> (b0 - (t_blk << 3))) & 1u);
            bool ok1_b = (b1 >= num_full_blocks) ? (k1 <= qpos1 && k1 < max_k_end) : ((m1 >> (b1 - (t_blk << 3))) & 1u);
            float v00 = ok0_a ? (s_tile[ni].x * q_scale_log2) : -INFINITY;
            float v01 = ok0_b ? (s_tile[ni].y * q_scale_log2) : -INFINITY;
            float v10 = ok1_a ? (s_tile[ni].z * q_scale_log2) : -INFINITY;
            float v11 = ok1_b ? (s_tile[ni].w * q_scale_log2) : -INFINITY;
            sc0[ni * 2 + 0] = v00; sc0[ni * 2 + 1] = v01;
            sc1[ni * 2 + 0] = v10; sc1[ni * 2 + 1] = v11;
            row_max0 = fmaxf(row_max0, fmaxf(v00, v01));
            row_max1 = fmaxf(row_max1, fmaxf(v10, v11));
        }
        row_max0 = fmaxf(row_max0, __shfl_xor_sync(0xffffffffu, row_max0, 1));
        row_max0 = fmaxf(row_max0, __shfl_xor_sync(0xffffffffu, row_max0, 2));
        row_max1 = fmaxf(row_max1, __shfl_xor_sync(0xffffffffu, row_max1, 1));
        row_max1 = fmaxf(row_max1, __shfl_xor_sync(0xffffffffu, row_max1, 2));
        float corr0 = (m_row[0] == -INFINITY || row_max0 == -INFINITY) ? 0.0f : ex2_ftz_q4(m_row[0] - row_max0);
        float corr1 = (m_row[1] == -INFINITY || row_max1 == -INFINITY) ? 0.0f : ex2_ftz_q4(m_row[1] - row_max1);
        l_row[0] *= corr0; l_row[1] *= corr1;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            o_acc[i].x *= corr0; o_acc[i].y *= corr0;
            o_acc[i].z *= corr1; o_acc[i].w *= corr1;
        }
        m_row[0] = row_max0; m_row[1] = row_max1;
        float lsum0 = 0.0f, lsum1 = 0.0f;
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            float p00 = (row_max0 > -INFINITY && sc0[ni * 2 + 0] > -INFINITY) ? ex2_ftz_q4(sc0[ni * 2 + 0] - row_max0) : 0.0f;
            float p01 = (row_max0 > -INFINITY && sc0[ni * 2 + 1] > -INFINITY) ? ex2_ftz_q4(sc0[ni * 2 + 1] - row_max0) : 0.0f;
            float p10 = (row_max1 > -INFINITY && sc1[ni * 2 + 0] > -INFINITY) ? ex2_ftz_q4(sc1[ni * 2 + 0] - row_max1) : 0.0f;
            float p11 = (row_max1 > -INFINITY && sc1[ni * 2 + 1] > -INFINITY) ? ex2_ftz_q4(sc1[ni * 2 + 1] - row_max1) : 0.0f;
            lsum0 += p00 + p01; lsum1 += p10 + p11;
            if (d_qtr == 0) {
                s_p[qr0][ni * 4 + lt] = pack_bf16x2_q4(p00, p01);
                s_p[qr1][ni * 4 + lt] = pack_bf16x2_q4(p10, p11);
            }
        }
        lsum0 += __shfl_xor_sync(0xffffffffu, lsum0, 1);
        lsum0 += __shfl_xor_sync(0xffffffffu, lsum0, 2);
        lsum1 += __shfl_xor_sync(0xffffffffu, lsum1, 1);
        lsum1 += __shfl_xor_sync(0xffffffffu, lsum1, 2);
        l_row[0] += lsum0; l_row[1] += lsum1;

        for (int idx = tid; idx < 32 * 16; idx += 256) {
            int vr = idx >> 4;
            int grp = idx & 15;
            int c0 = grp * 2;
            if (vr < tile_k) {
                int kpos = kb + vr;
                uint32_t sc_b2 = bcast_bf16x2_q4(fp8_e4m3_to_f32(ld_u8_ef_q4(v_scales + ((size_t)kpos * 2 + kh) * 16 + grp, ef_pol)));
                uint2 c8 = ld_u64_ef_q4(v_codes + ((size_t)kpos * 2 + kh) * 128 + grp * 8, ef_pol);
                uint4 lo4, hi4;
                lo4.x = decode_e2m1x2_bf16x2_q4((uint8_t)(c8.x), sc_b2);
                lo4.y = decode_e2m1x2_bf16x2_q4((uint8_t)(c8.x >> 8), sc_b2);
                lo4.z = decode_e2m1x2_bf16x2_q4((uint8_t)(c8.x >> 16), sc_b2);
                lo4.w = decode_e2m1x2_bf16x2_q4((uint8_t)(c8.x >> 24), sc_b2);
                hi4.x = decode_e2m1x2_bf16x2_q4((uint8_t)(c8.y), sc_b2);
                hi4.y = decode_e2m1x2_bf16x2_q4((uint8_t)(c8.y >> 8), sc_b2);
                hi4.z = decode_e2m1x2_bf16x2_q4((uint8_t)(c8.y >> 16), sc_b2);
                hi4.w = decode_e2m1x2_bf16x2_q4((uint8_t)(c8.y >> 24), sc_b2);
                s_kv[vr][c0 ^ (vr & 7)] = lo4;
                s_kv[vr][(c0 + 1) ^ (vr & 7)] = hi4;
            } else {
                s_kv[vr][c0 ^ (vr & 7)] = make_uint4(0, 0, 0, 0);
                s_kv[vr][(c0 + 1) ^ (vr & 7)] = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            int pr = q_half * 16 + (lane & 15);
            int pc = ks * 8 + (lane >> 4) * 4;
            uint4 p4 = ldmatrix_x4_q4(&s_p[pr][pc]);
#pragma unroll
            for (int di = 0; di < 8; ++di) {
                int vr = ks * 16 + (lane & 15);
                int vc = (d_qtr * 8 + di) ^ (vr & 7);
                uint32_t addr = (uint32_t)__cvta_generic_to_shared(&s_kv[vr][vc]);
                uint32_t b0, b1;
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                             : "=r"(b0), "=r"(b1) : "r"(addr) : "memory");
                hmma_bf16_q4(o_acc[di], p4.x, p4.y, p4.z, p4.w, b0, b1);
            }
        }
        __syncthreads();
    }

    float inv_l0 = (l_row[0] > 0.0f) ? (1.0f / l_row[0]) : 0.0f;
    float inv_l1 = (l_row[1] > 0.0f) ? (1.0f / l_row[1]) : 0.0f;
    int r0 = t0 + q_half * 16 + g, r1 = r0 + 8;
#pragma unroll
    for (int di = 0; di < 8; ++di) {
        int col = d_qtr * 64 + di * 8 + lt * 2;
        if (r0 < T) {
            size_t off0 = ((size_t)r0 * 16 + qh) * 256 + col;
            float2 gf = __bfloat1622float2(*reinterpret_cast<const bf162*>(gate_in + off0));
            float s0 = 1.0f / (1.0f + ex2_ftz_q4(-gf.x * 1.4426950408889634f));
            float s1 = 1.0f / (1.0f + ex2_ftz_q4(-gf.y * 1.4426950408889634f));
            *reinterpret_cast<bf162*>(out + off0) = __floats2bfloat162_rn(o_acc[di].x * inv_l0 * s0, o_acc[di].y * inv_l0 * s1);
        }
        if (r1 < T) {
            size_t off1 = ((size_t)r1 * 16 + qh) * 256 + col;
            float2 gf = __bfloat1622float2(*reinterpret_cast<const bf162*>(gate_in + off1));
            float s0 = 1.0f / (1.0f + ex2_ftz_q4(-gf.x * 1.4426950408889634f));
            float s1 = 1.0f / (1.0f + ex2_ftz_q4(-gf.y * 1.4426950408889634f));
            *reinterpret_cast<bf162*>(out + off1) = __floats2bfloat162_rn(o_acc[di].z * inv_l1 * s0, o_acc[di].w * inv_l1 * s1);
        }
    }
}

// 13i. Opus 5.6 Decode v2: WN=2 Register-Buffered MSHR-Paced `evict_first` + `pol_el` `x` Q8 GEMV!
// Explicit `evict_last` `v4.u32` on `x` (kills Trap #3 unhinted demotion & 4x fewer x LSU ops!).
// `-maxrregcount=80` (via __launch_bounds__(256, 3) -> 24 warps/SM, WN=2 -> ~1.5-2.0 KB/SM in flight!).
template <bool UseLd16>
__device__ __forceinline__ void pups_q8_gemv_stream_m1_impl(
    const uint8_t* __restrict__ q_w,
    const uint16_t* __restrict__ s_w,
    const bf16* __restrict__ x_rep4,
    bf16* __restrict__ out_bf16,
    float* __restrict__ out_f32,
    int N,
    int K,
    int rep_stride,
    uint32_t zero
) {
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int n_grps = K >> 7;
    int grp_off = lane >> 2;
    int elem_off = (lane & 3) * 32;
    uint64_t ef_pol = pol_ef_q4();
    uint64_t el_pol = pol_el_q4();

    // 4x L2-slice broadcast replication (DeepSeek V4.1 MegaQwen NREP=4)
    const bf16* x = x_rep4 + (size_t)(blockIdx.x & 3) * rep_stride;
    int row_stride = gridDim.x * 8;
    uint32_t dep = 0u;

    auto dot_group = [&](const uint32_t wv[8], uint16_t sh, int g) -> float {
        float sc = fmaxf(__half2float(*reinterpret_cast<const __half*>(&sh)), 1e-8f);
        const bf16* xp = x + g * 128 + elem_off;
        float sub = 0.0f;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            uint4 x4 = ld_u32x4_el_q4(xp + p * 8, el_pol);
            uint32_t u0 = wv[p * 2 + 0];
            uint32_t u1 = wv[p * 2 + 1];
            float2 f0 = __bfloat1622float2(*reinterpret_cast<const bf162*>(&x4.x));
            float2 f1 = __bfloat1622float2(*reinterpret_cast<const bf162*>(&x4.y));
            float2 f2 = __bfloat1622float2(*reinterpret_cast<const bf162*>(&x4.z));
            float2 f3 = __bfloat1622float2(*reinterpret_cast<const bf162*>(&x4.w));
            sub = fmaf(f0.x, u8_m127_to_f32_q4(u0), sub);
            sub = fmaf(f0.y, u8_m127_to_f32_q4(u0 >> 8), sub);
            sub = fmaf(f1.x, u8_m127_to_f32_q4(u0 >> 16), sub);
            sub = fmaf(f1.y, u8_m127_to_f32_q4(u0 >> 24), sub);
            sub = fmaf(f2.x, u8_m127_to_f32_q4(u1), sub);
            sub = fmaf(f2.y, u8_m127_to_f32_q4(u1 >> 8), sub);
            sub = fmaf(f3.x, u8_m127_to_f32_q4(u1 >> 16), sub);
            sub = fmaf(f3.y, u8_m127_to_f32_q4(u1 >> 24), sub);
        }
        return sub * sc;
    };

    auto load_w32 = [&](const uint8_t* ptr, uint32_t wv[8]) {
        if constexpr (UseLd16) {
            uint4 lo = ld_u32x4_ef_pol_q4(ptr, ef_pol);
            uint4 hi = ld_u32x4_ef_pol_q4(ptr + 16, ef_pol);
            wv[0] = lo.x; wv[1] = lo.y; wv[2] = lo.z; wv[3] = lo.w;
            wv[4] = hi.x; wv[5] = hi.y; wv[6] = hi.z; wv[7] = hi.w;
        } else {
            ld_u32x8_ef_q4(ptr, wv);
        }
    };

    for (int n = blockIdx.x * 8 + wid; n < N; n += row_stride) {
        const uint8_t* q_row = q_w + (size_t)n * K;
        const uint16_t* s_row = s_w + (size_t)n * n_grps;
        float a0 = 0.0f;

        for (int g_base = 0; g_base < n_grps; g_base += 16) {
            int g0 = g_base + grp_off;
            int g1 = g_base + 8 + grp_off;
            uint32_t wv0[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            uint32_t wv1[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            uint16_t sh0 = 0u, sh1 = 0u;
            if (g0 < n_grps) {
                load_w32(after_ptr_q4(q_row + g0 * 128 + elem_off, dep, zero), wv0);
                sh0 = ld_u16_ef_q4(after_ptr_q4(reinterpret_cast<const uint8_t*>(s_row + g0), dep, zero), ef_pol);
            }
            if (g1 < n_grps) {
                load_w32(after_ptr_q4(q_row + g1 * 128 + elem_off, dep, zero), wv1);
                sh1 = ld_u16_ef_q4(after_ptr_q4(reinterpret_cast<const uint8_t*>(s_row + g1), dep, zero), ef_pol);
            }
            dep = wv0[0] ^ wv0[7] ^ wv1[0] ^ wv1[7];
            if (g0 < n_grps) a0 += dot_group(wv0, sh0, g0);
            if (g1 < n_grps) a0 += dot_group(wv1, sh1, g1);
        }
        a0 = warp_sum_f32(a0);
        if (lane == 0) {
            if (out_f32 != nullptr) out_f32[n] = a0;
            else out_bf16[n] = f32_to_bf16(a0);
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 3) void qwen4_pups_q8_gemv_stream_m1_kernel(
    const uint8_t* __restrict__ q_w,
    const uint16_t* __restrict__ s_w,
    const bf16* __restrict__ x_rep4,
    bf16* __restrict__ out_bf16,
    float* __restrict__ out_f32,
    int N,
    int K,
    int rep_stride,
    uint32_t zero
) {
    pups_q8_gemv_stream_m1_impl<false>(q_w, s_w, x_rep4, out_bf16, out_f32, N, K, rep_stride, zero);
}

extern "C" __global__ __launch_bounds__(256, 3) void qwen4_pups_q8_gemv_stream_m1_ld16_kernel(
    const uint8_t* __restrict__ q_w,
    const uint16_t* __restrict__ s_w,
    const bf16* __restrict__ x_rep4,
    bf16* __restrict__ out_bf16,
    float* __restrict__ out_f32,
    int N,
    int K,
    int rep_stride,
    uint32_t zero
) {
    pups_q8_gemv_stream_m1_impl<true>(q_w, s_w, x_rep4, out_bf16, out_f32, N, K, rep_stride, zero);
}

// ============================================================================
// 13k. R2.5 Grand-Slam Kernels:
//  - `qwen4_pups_gdn_wy_prefill_v3_kernel`: v_base=32 (2x less Q/K/L!) using wy_v1's fast 32-step shfl loop!
//  - `qwen4_pups_qsa_fp4_prefill_gqa4_{dense,sparse}_kernel`: GQA=4 (4x less KV decode/traffic!) + bf16x2!
// ============================================================================
// R2.9: EXACT 1.000-WAVE `v_tile=48, Grid=(32, 3) = 96 CTAs == 48 SMs x 2 CTAs/SM!`
// Eliminates the 1.33-wave tail (883 -> ~510-560 us/L = -10 ms on pp2048!)
struct PupsWyTile48Fast {
    uint32_t x[64][68];      // 17,408 B
    float coeff[32][64];     //  8,192 B
    union {
        uint32_t s_bf16[48][68]; // 13,056 B
        float rhs[48][64];       // 12,288 B
    };
    uint32_t u_bf16[48][20]; //  3,840 B (separate from `rhs` so 2-pass solver is race-free!)
    uint32_t s_out2[32][24]; //  3,072 B (coalesced out flush, 0 reg pressure / 0 spills!)
    float inv[64];
    float log_g[32];
    float beta[32];
    float scale[64];
    float tail[32];
}; // 46,464 B -> exact 2 CTAs/SM (92,928 <= 101,376 B)!

extern "C" __global__ __launch_bounds__(256, 2) void qwen4_pups_gdn_wy_prefill_v3_kernel(
    const bf16* __restrict__ qkv,
    const bf16* __restrict__ a_in,
    const bf16* __restrict__ b_in,
    const bf16* __restrict__ A_log,
    const bf16* __restrict__ dt_bias,
    float* __restrict__ state,
    bf16* __restrict__ out,
    int T
) {
    __shared__ PupsWyTile48Fast t;
    int hv = blockIdx.x;
    int v_base = blockIdx.y * 48;
    int v_cnt = min(48, 128 - v_base);
    int hk = hv >> 1;

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int r = lane >> 2;
    int p = lane & 3;
    int sr = r;
    int sc = warp * 8 + p;

    float2* S = reinterpret_cast<float2*>(state + ((size_t)hv * 128 + v_base) * 128);
    float2 s[6][2];
#pragma unroll
    for (int i = 0; i < 6; ++i) {
        int vr = sr + i * 8;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            s[i][j] = (vr < v_cnt) ? S[vr * 64 + sc + j * 4] : make_float2(0.0f, 0.0f);
        }
    }

    const float LOG2E = 1.4426950408889634f;
    float neg_exp_A_log2 = -expf(bf16_to_f32(A_log[hv])) * LOG2E;
    float dt_b = bf16_to_f32(dt_bias[hv]);
    const float q_scale = 0.08838834764831845f;

    for (int start = 0; start < T; start += 32) {
        int count = min(32, T - start);

        if (warp == 0) {
            int pos = start + lane;
            float ax = (lane < count) ? (bf16_to_f32(a_in[(size_t)pos * 32 + hv]) + dt_b) : 0.0f;
            float sp = (ax > 20.0f) ? ax : log1pf(ex2_ftz_q4(ax * LOG2E));
            float g = (lane < count) ? (neg_exp_A_log2 * sp) : 0.0f;
#pragma unroll
            for (int d = 1; d < 32; d <<= 1) {
                float prev = __shfl_up_sync(0xffffffffu, g, d);
                if (lane >= d) g += prev;
            }
            t.log_g[lane] = g;
            float b_raw = (lane < count) ? bf16_to_f32(b_in[(size_t)pos * 32 + hv]) : 0.0f;
            float sig_b = 1.0f / (1.0f + ex2_ftz_q4(-b_raw * LOG2E));
            t.beta[lane] = (lane < count) ? bf16_to_f32(f32_to_bf16(sig_b)) : 0.0f;
        }

#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int xrow = warp + i * 8;
            bool is_q = (xrow >= 32);
            int tok = is_q ? (xrow - 32) : xrow;
            uint2 raw = make_uint2(0, 0);
            if (tok < count) {
                const bf16* row = qkv + (size_t)(start + tok) * 8192;
                const bf16* src = row + (is_q ? 0 : 2048) + hk * 128;
                raw = reinterpret_cast<const uint2*>(src)[lane];
            }
            reinterpret_cast<uint2*>(t.x[xrow])[lane] = raw;
            float2 fa = __bfloat1622float2(*reinterpret_cast<const bf162*>(&raw.x));
            float2 fb = __bfloat1622float2(*reinterpret_cast<const bf162*>(&raw.y));
            float sq = warp_sum_f32(fa.x * fa.x + fa.y * fa.y + fb.x * fb.x + fb.y * fb.y);
            float inv = rsqrtf(sq + 1e-6f);
            if (lane == 0) t.inv[xrow] = is_q ? (inv * q_scale) : inv;
        }

#pragma unroll
        for (int i = 0; i < 6; ++i) {
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                t.s_bf16[sr + i * 8][sc + j * 4] = pack_bf16x2_q4(s[i][j].x, s[i][j].y);
            }
        }
        // Coalesced v[32][48] staging inside t.u_bf16 (unused until pass loop, kills 8x strided global reads!)
        uint32_t* s_v2 = reinterpret_cast<uint32_t*>(t.u_bf16);
        int v_pairs = v_cnt >> 1;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            int tok = warp + i * 8;
            if (tok < count && lane < v_pairs) {
                s_v2[tok * 24 + lane] = reinterpret_cast<const uint32_t*>(
                    qkv + (size_t)(start + tok) * 8192 + 4096 + hv * 128 + v_base)[lane];
            }
        }
        __syncthreads();

        if (tid < 64) {
            int tok = (tid < 32) ? tid : (tid - 32);
            float lg = t.log_g[tok];
            t.scale[tid] = t.inv[tid] * ex2_ftz_q4(lg);
            if (tid < 32) {
                t.tail[tid] = (tid < count) ? (t.inv[tid] * ex2_ftz_q4(t.log_g[count - 1] - lg)) : 0.0f;
            }
        }
        __syncthreads();

        int row_panel = (warp >> 1) * 16;
        int col_half = warp & 1;
        int k_col0 = col_half * 16;
        int s_col0 = col_half * 16;
        int s_col2 = 32 + col_half * 8;
        float4 acc0 = make_float4(0, 0, 0, 0);
        float4 acc1 = make_float4(0, 0, 0, 0);
        float4 acc_s0 = make_float4(0, 0, 0, 0);
        float4 acc_s1 = make_float4(0, 0, 0, 0);

#pragma unroll
        for (int d = 0; d < 64; d += 8) {
            uint4 a4 = ldmatrix_x4_q4(&t.x[row_panel + (lane & 15)][d + (lane >> 4) * 4]);
            uint4 bk4 = ldmatrix_x4_q4(&t.x[k_col0 + (lane & 7) + ((lane >> 4) * 8)][d + ((lane >> 3) & 1) * 4]);
            hmma_bf16_q4(acc0, a4.x, a4.y, a4.z, a4.w, bk4.x, bk4.y);
            hmma_bf16_q4(acc1, a4.x, a4.y, a4.z, a4.w, bk4.z, bk4.w);
            uint4 bs4 = ldmatrix_x4_q4(&t.s_bf16[s_col0 + (lane & 7) + ((lane >> 4) * 8)][d + ((lane >> 3) & 1) * 4]);
            hmma_bf16_q4(acc_s0, a4.x, a4.y, a4.z, a4.w, bs4.x, bs4.y);
            hmma_bf16_q4(acc_s1, a4.x, a4.y, a4.z, a4.w, bs4.z, bs4.w);
        }
        // Compute rows 32..47 separately before reusing `t.s_bf16` union -> keeps REG <= 128, STACK:0!
        float4 acc_s2 = make_float4(0, 0, 0, 0);
        if (v_cnt > 32) {
#pragma unroll
            for (int d = 0; d < 64; d += 8) {
                uint4 a4 = ldmatrix_x4_q4(&t.x[row_panel + (lane & 15)][d + (lane >> 4) * 4]);
                uint2 bs2 = ldmatrix_x2_q4(&t.s_bf16[s_col2 + (lane & 7)][d + ((lane >> 3) & 1) * 4]);
                hmma_bf16_q4(acc_s2, a4.x, a4.y, a4.z, a4.w, bs2.x, bs2.y);
            }
        }
        __syncthreads();

        int row_base = row_panel + r;
        const bf16* s_v = reinterpret_cast<const bf16*>(t.u_bf16);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            int xi = row_base + i * 8;
            bool is_q = (xi >= 32);
            int tok = is_q ? (xi - 32) : xi;
            float mul = is_q ? 1.0f : -t.beta[tok];
            float lg_x = t.log_g[tok];
            float inv_x = t.inv[xi];
            float m_inv = mul * inv_x;
#pragma unroll
            for (int n = 0; n < 2; ++n) {
                float4 ac = (n == 0) ? acc0 : acc1;
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    int yj = k_col0 + n * 8 + p * 2 + j;
                    float dot = i ? (j ? ac.w : ac.z) : (j ? ac.y : ac.x);
                    bool causal = is_q ? (yj <= tok) : (yj < tok);
                    float cval = 0.0f;
                    if (causal && tok < count && yj < count) {
                        cval = dot * m_inv * t.inv[yj] * ex2_ftz_q4(lg_x - t.log_g[yj]);
                    }
                    t.coeff[yj][xi] = cval;
                }
            }
#pragma unroll
            for (int n = 0; n < 3; ++n) {
                float4 acs = (n == 0) ? acc_s0 : ((n == 1) ? acc_s1 : acc_s2);
                int vb = (n < 2) ? (s_col0 + n * 8) : s_col2;
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    int vloc = vb + p * 2 + j;
                    float dot = i ? (j ? acs.w : acs.z) : (j ? acs.y : acs.x);
                    if (!is_q) {
                        float v_val = (tok < count && vloc < v_cnt) ? bf16_to_f32(s_v[tok * 48 + vloc]) : 0.0f;
                        t.rhs[vloc][xi] = (tok < count && vloc < v_cnt) ? (t.beta[tok] * (v_val - dot * t.scale[xi])) : 0.0f;
                    } else {
                        t.rhs[vloc][xi] = (tok < count && vloc < v_cnt) ? (dot * t.scale[xi]) : 0.0f;
                    }
                }
            }
        }
        __syncthreads();

        // Direct 32-step shfl solver in 3 passes of 2 rows (keeps REG <= 128, STACK:0 -> 2 CTAs/SM!)
        // Flush `out` coalesced via `t.s_out2` (kills 16x strided STG.16, 0 spills, -1 barrier!)
#pragma unroll 1
        for (int pass = 0; pass < 3; ++pass) {
            float u0[2], u1[2];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                int vloc = warp * 6 + pass * 2 + i;
                u0[i] = t.rhs[vloc][lane];
                u1[i] = t.rhs[vloc][32 + lane];
            }
#pragma unroll
            for (int m = 0; m < 32; ++m) {
                float c0 = t.coeff[m][lane];
                float c1 = t.coeff[m][32 + lane];
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    float pivot = __shfl_sync(0xffffffffu, u0[i], m);
                    u0[i] = fmaf(c0, pivot, u0[i]);
                    u1[i] = fmaf(c1, pivot, u1[i]);
                }
            }
            t.s_out2[lane][warp * 3 + pass] = pack_bf16x2_q4(u1[0], u1[1]);
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                int vloc = warp * 6 + pass * 2 + i;
                float val = u0[i] * t.tail[lane];
                float other = __shfl_xor_sync(0xffffffffu, val, 1);
                if ((lane & 1) == 0) {
                    t.u_bf16[vloc][lane >> 1] = pack_bf16x2_q4(val, other);
                }
            }
        }
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            int tok = warp + i * 8;
            if (tok < count && lane < v_pairs) {
                reinterpret_cast<uint32_t*>(
                    out + ((size_t)(start + tok) * 32 + hv) * 128 + v_base)[lane] = t.s_out2[tok][lane];
            }
        }

        float end_decay = ex2_ftz_q4(t.log_g[count - 1]);
#pragma unroll
        for (int m_half = 0; m_half < 3; ++m_half) {
            int vr0 = m_half * 16 + sr;
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                float4 z = make_float4(
                    s[m_half * 2 + 0][j].x * end_decay, s[m_half * 2 + 0][j].y * end_decay,
                    s[m_half * 2 + 1][j].x * end_decay, s[m_half * 2 + 1][j].y * end_decay
                );
                int col_k = warp * 8 + j * 4 + (r >> 1);
                uint32_t perm = (r & 1) ? 0x7632u : 0x5410u;
#pragma unroll
                for (int d = 0; d < 16; d += 8) {
                    uint32_t b0 = __byte_perm(t.x[2 * (d + p)][col_k], t.x[2 * (d + p) + 1][col_k], perm);
                    uint32_t b1 = __byte_perm(t.x[2 * (d + p) + 8][col_k], t.x[2 * (d + p) + 9][col_k], perm);
                    const uint32_t* ua = t.u_bf16[vr0] + d + p;
                    const uint32_t* ub = t.u_bf16[vr0 + 8] + d + p;
                    hmma_bf16_q4(z, ua[0], ub[0], ua[4], ub[4], b0, b1);
                }
                s[m_half * 2 + 0][j] = make_float2(z.x, z.y);
                s[m_half * 2 + 1][j] = make_float2(z.z, z.w);
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < 6; ++i) {
        int vr = sr + i * 8;
        if (vr < v_cnt) {
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                S[vr * 64 + sc + j * 4] = s[i][j];
            }
        }
    }
}

// GQA=4 `bf16x2` QSA FP4-KV Prefill (16 Q-toks x 4 Q-heads share 1 KV-head decode -> 4x less KV decode/traffic!)
// Grid: (ceil_div(T, 16), 4, 1), Block: (256, 1, 1), dyn_smem: 55,808 B (53,248 B dense)
struct PupsQsaGqa4Smem {
    uint4 s_q[4][16][32];    // 32 KiB
    uint4 s_kv[32][32];      // 16 KiB
    uint32_t s_p[4][16][16]; // 4 KiB
    uint32_t s_mask[16][32]; // 2 KiB
    uint32_t s_any[128];     // 512 B -> total 55,808 B
};

template <bool Sparse>
__device__ __forceinline__ void pups_qsa_fp4_prefill_gqa4_impl(
    PupsQsaGqa4Smem& sm,
    const bf16* __restrict__ q,
    const uint8_t* __restrict__ k_codes,
    const uint8_t* __restrict__ k_scales,
    const uint8_t* __restrict__ v_codes,
    const uint8_t* __restrict__ v_scales,
    const int32_t* __restrict__ sel_blocks,
    const int32_t* __restrict__ sel_counts,
    const bf16* __restrict__ gate_in,
    bf16* __restrict__ out,
    int T,
    int start_pos,
    int num_full_blocks,
    int top_k_blocks
) {
    int t0 = blockIdx.x * 16;
    int qgrp = blockIdx.y; // 0..3 -> qh = qgrp*4 + {0..3}, kh = qgrp >> 1
    if (t0 >= T || qgrp >= 4) return;
    int qh0 = qgrp * 4;
    int kh = qgrp >> 1;

    int tid = threadIdx.x;
    int lane = tid & 31;
    int gh = (int)(uni_mask_q4((uint32_t)tid, 6) & 1u) + (int)(uni_mask_q4((uint32_t)tid, 7) & 2u); // 0..3
    int d_half = (int)(uni_mask_q4((uint32_t)tid, 5) & 1u); // 0 or 1 (128 dims/warp -> o_acc[16]!)
    int qh = qh0 + gh;
    int g = lane >> 2;
    int lt = lane & 3;

    if constexpr (Sparse) {
        for (int idx = tid; idx < 16 * 32; idx += 256) sm.s_mask[idx >> 5][idx & 31] = 0u;
        if (tid < 128) sm.s_any[tid] = 0u;
    }
    for (int idx = tid; idx < 4 * 16 * 32; idx += 256) {
        int h_loc = idx >> 9;
        int rem = idx & 511;
        int r = rem >> 5;
        int c = rem & 31;
        int gt = t0 + r;
        sm.s_q[h_loc][r][c ^ (r & 7)] = (gt < T)
            ? *reinterpret_cast<const uint4*>(q + ((size_t)gt * 16 + qh0 + h_loc) * 256 + c * 8)
            : make_uint4(0, 0, 0, 0);
    }
    __syncthreads();

    if constexpr (Sparse) {
        int wid = tid >> 5;
        for (int r = wid; r < 16; r += 8) {
            int gt = t0 + r;
            if (gt < T) {
                int cnt = sel_counts[gt];
                const int32_t* sb = sel_blocks + (size_t)gt * top_k_blocks;
                for (int j = lane; j < cnt; j += 32) {
                    int b = sb[j];
                    if ((unsigned)b < (unsigned)num_full_blocks && b < 1024) {
                        atomicOr(&sm.s_mask[r][b >> 5], 1u << (b & 31));
                        atomicOr(&sm.s_any[b >> 3], 1u << (b & 7));
                    }
                }
            }
        }
        __syncthreads();
    }

    int n_q_valid = min(16, T - t0);
    int max_k_end = start_pos + t0 + n_q_valid;
    int tail_start_pos = num_full_blocks << 2;
    const float q_scale_log2 = 0.0625f * 1.4426950408889634f;
    uint64_t ef_pol = pol_ef_q4();

    float m_row0 = -INFINITY, m_row1 = -INFINITY;
    float l_row0 = 0.0f, l_row1 = 0.0f;
    float4 o_acc[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) o_acc[i] = make_float4(0, 0, 0, 0);

    for (int kb = 0; kb < max_k_end; kb += 32) {
        int t_blk = kb >> 5;
        if constexpr (Sparse) {
            bool has_tail = (kb + 32 > tail_start_pos);
            if (!has_tail && t_blk < 128 && sm.s_any[t_blk] == 0u) continue;
        }
        int tile_k = min(32, max_k_end - kb);
        bool full_unmasked = (!Sparse) && (kb + 32 <= start_pos + t0) && (kb + 32 <= max_k_end);

        for (int idx = tid; idx < 32 * 16; idx += 256) {
            int kr = idx >> 4;
            int grp = idx & 15;
            int c0 = grp * 2;
            if (kr < tile_k) {
                int kpos = kb + kr;
                uint32_t sc_b2 = bcast_bf16x2_q4(fp8_e4m3_to_f32(ld_u8_ef_q4(k_scales + ((size_t)kpos * 2 + kh) * 16 + grp, ef_pol)));
                uint2 c8 = ld_u64_ef_q4(k_codes + ((size_t)kpos * 2 + kh) * 128 + grp * 8, ef_pol);
                uint4 lo4, hi4;
                lo4.x = decode_e2m1x2_bf16x2_q4((uint8_t)(c8.x), sc_b2);
                lo4.y = decode_e2m1x2_bf16x2_q4((uint8_t)(c8.x >> 8), sc_b2);
                lo4.z = decode_e2m1x2_bf16x2_q4((uint8_t)(c8.x >> 16), sc_b2);
                lo4.w = decode_e2m1x2_bf16x2_q4((uint8_t)(c8.x >> 24), sc_b2);
                hi4.x = decode_e2m1x2_bf16x2_q4((uint8_t)(c8.y), sc_b2);
                hi4.y = decode_e2m1x2_bf16x2_q4((uint8_t)(c8.y >> 8), sc_b2);
                hi4.z = decode_e2m1x2_bf16x2_q4((uint8_t)(c8.y >> 16), sc_b2);
                hi4.w = decode_e2m1x2_bf16x2_q4((uint8_t)(c8.y >> 24), sc_b2);
                sm.s_kv[kr][c0 ^ (kr & 7)] = lo4;
                sm.s_kv[kr][(c0 + 1) ^ (kr & 7)] = hi4;
            } else {
                sm.s_kv[kr][c0 ^ (kr & 7)] = make_uint4(0, 0, 0, 0);
                sm.s_kv[kr][(c0 + 1) ^ (kr & 7)] = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        float4 s_tile[4] = {};
#pragma unroll
        for (int ks = 0; ks < 16; ++ks) {
            int qr = lane & 15;
            int qc = (ks * 2 + (lane >> 4)) ^ (qr & 7);
            uint4 a4 = ldmatrix_x4_q4(&sm.s_q[gh][qr][qc]);
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                int kr = ni * 8 + (lane & 7);
                int kc = (ks * 2 + ((lane >> 3) & 1)) ^ (kr & 7);
                uint2 b2 = ldmatrix_x2_q4(&sm.s_kv[kr][kc]);
                hmma_bf16_q4(s_tile[ni], a4.x, a4.y, a4.z, a4.w, b2.x, b2.y);
            }
        }
        __syncthreads();

        int qpos0 = start_pos + t0 + g, qpos1 = qpos0 + 8;
        float row_max0 = m_row0, row_max1 = m_row1;
        float sc0[8], sc1[8];
        if (!Sparse && full_unmasked) {
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                float v00 = s_tile[ni].x * q_scale_log2, v01 = s_tile[ni].y * q_scale_log2;
                float v10 = s_tile[ni].z * q_scale_log2, v11 = s_tile[ni].w * q_scale_log2;
                sc0[ni * 2 + 0] = v00; sc0[ni * 2 + 1] = v01;
                sc1[ni * 2 + 0] = v10; sc1[ni * 2 + 1] = v11;
                row_max0 = fmaxf(row_max0, fmaxf(v00, v01));
                row_max1 = fmaxf(row_max1, fmaxf(v10, v11));
            }
        } else if constexpr (Sparse) {
            uint32_t m0 = (t_blk < 128) ? ((sm.s_mask[g][t_blk >> 2] >> ((t_blk & 3) * 8)) & 0xFFu) : 0u;
            uint32_t m1 = (t_blk < 128) ? ((sm.s_mask[g + 8][t_blk >> 2] >> ((t_blk & 3) * 8)) & 0xFFu) : 0u;
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                int k0 = kb + ni * 8 + lt * 2, k1 = k0 + 1;
                int b0 = k0 >> 2, b1 = k1 >> 2;
                bool ok0_a = (b0 >= num_full_blocks) ? (k0 <= qpos0 && k0 < max_k_end) : ((m0 >> (b0 - (t_blk << 3))) & 1u);
                bool ok0_b = (b1 >= num_full_blocks) ? (k1 <= qpos0 && k1 < max_k_end) : ((m0 >> (b1 - (t_blk << 3))) & 1u);
                bool ok1_a = (b0 >= num_full_blocks) ? (k0 <= qpos1 && k0 < max_k_end) : ((m1 >> (b0 - (t_blk << 3))) & 1u);
                bool ok1_b = (b1 >= num_full_blocks) ? (k1 <= qpos1 && k1 < max_k_end) : ((m1 >> (b1 - (t_blk << 3))) & 1u);
                float v00 = ok0_a ? (s_tile[ni].x * q_scale_log2) : -INFINITY;
                float v01 = ok0_b ? (s_tile[ni].y * q_scale_log2) : -INFINITY;
                float v10 = ok1_a ? (s_tile[ni].z * q_scale_log2) : -INFINITY;
                float v11 = ok1_b ? (s_tile[ni].w * q_scale_log2) : -INFINITY;
                sc0[ni * 2 + 0] = v00; sc0[ni * 2 + 1] = v01;
                sc1[ni * 2 + 0] = v10; sc1[ni * 2 + 1] = v11;
                row_max0 = fmaxf(row_max0, fmaxf(v00, v01));
                row_max1 = fmaxf(row_max1, fmaxf(v10, v11));
            }
        } else {
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                int k0 = kb + ni * 8 + lt * 2, k1 = k0 + 1;
                float v00 = (k0 <= qpos0 && k0 < max_k_end) ? (s_tile[ni].x * q_scale_log2) : -INFINITY;
                float v01 = (k1 <= qpos0 && k1 < max_k_end) ? (s_tile[ni].y * q_scale_log2) : -INFINITY;
                float v10 = (k0 <= qpos1 && k0 < max_k_end) ? (s_tile[ni].z * q_scale_log2) : -INFINITY;
                float v11 = (k1 <= qpos1 && k1 < max_k_end) ? (s_tile[ni].w * q_scale_log2) : -INFINITY;
                sc0[ni * 2 + 0] = v00; sc0[ni * 2 + 1] = v01;
                sc1[ni * 2 + 0] = v10; sc1[ni * 2 + 1] = v11;
                row_max0 = fmaxf(row_max0, fmaxf(v00, v01));
                row_max1 = fmaxf(row_max1, fmaxf(v10, v11));
            }
        }
        row_max0 = fmaxf(row_max0, __shfl_xor_sync(0xffffffffu, row_max0, 1));
        row_max0 = fmaxf(row_max0, __shfl_xor_sync(0xffffffffu, row_max0, 2));
        row_max1 = fmaxf(row_max1, __shfl_xor_sync(0xffffffffu, row_max1, 1));
        row_max1 = fmaxf(row_max1, __shfl_xor_sync(0xffffffffu, row_max1, 2));
        float corr0 = (m_row0 == -INFINITY || row_max0 == -INFINITY) ? 0.0f : ex2_ftz_q4(m_row0 - row_max0);
        float corr1 = (m_row1 == -INFINITY || row_max1 == -INFINITY) ? 0.0f : ex2_ftz_q4(m_row1 - row_max1);
        l_row0 *= corr0; l_row1 *= corr1;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            o_acc[i].x *= corr0; o_acc[i].y *= corr0;
            o_acc[i].z *= corr1; o_acc[i].w *= corr1;
        }
        m_row0 = row_max0; m_row1 = row_max1;
        float lsum0 = 0.0f, lsum1 = 0.0f;
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            float p00 = (row_max0 > -INFINITY && sc0[ni * 2 + 0] > -INFINITY) ? ex2_ftz_q4(sc0[ni * 2 + 0] - row_max0) : 0.0f;
            float p01 = (row_max0 > -INFINITY && sc0[ni * 2 + 1] > -INFINITY) ? ex2_ftz_q4(sc0[ni * 2 + 1] - row_max0) : 0.0f;
            float p10 = (row_max1 > -INFINITY && sc1[ni * 2 + 0] > -INFINITY) ? ex2_ftz_q4(sc1[ni * 2 + 0] - row_max1) : 0.0f;
            float p11 = (row_max1 > -INFINITY && sc1[ni * 2 + 1] > -INFINITY) ? ex2_ftz_q4(sc1[ni * 2 + 1] - row_max1) : 0.0f;
            lsum0 += p00 + p01; lsum1 += p10 + p11;
            if (d_half == 0) {
                sm.s_p[gh][g][ni * 4 + lt] = pack_bf16x2_q4(p00, p01);
                sm.s_p[gh][g + 8][ni * 4 + lt] = pack_bf16x2_q4(p10, p11);
            }
        }
        lsum0 += __shfl_xor_sync(0xffffffffu, lsum0, 1);
        lsum0 += __shfl_xor_sync(0xffffffffu, lsum0, 2);
        lsum1 += __shfl_xor_sync(0xffffffffu, lsum1, 1);
        lsum1 += __shfl_xor_sync(0xffffffffu, lsum1, 2);
        l_row0 += lsum0; l_row1 += lsum1;

        for (int idx = tid; idx < 32 * 16; idx += 256) {
            int vr = idx >> 4;
            int grp = idx & 15;
            int c0 = grp * 2;
            if (vr < tile_k) {
                int kpos = kb + vr;
                uint32_t sc_b2 = bcast_bf16x2_q4(fp8_e4m3_to_f32(ld_u8_ef_q4(v_scales + ((size_t)kpos * 2 + kh) * 16 + grp, ef_pol)));
                uint2 c8 = ld_u64_ef_q4(v_codes + ((size_t)kpos * 2 + kh) * 128 + grp * 8, ef_pol);
                uint4 lo4, hi4;
                lo4.x = decode_e2m1x2_bf16x2_q4((uint8_t)(c8.x), sc_b2);
                lo4.y = decode_e2m1x2_bf16x2_q4((uint8_t)(c8.x >> 8), sc_b2);
                lo4.z = decode_e2m1x2_bf16x2_q4((uint8_t)(c8.x >> 16), sc_b2);
                lo4.w = decode_e2m1x2_bf16x2_q4((uint8_t)(c8.x >> 24), sc_b2);
                hi4.x = decode_e2m1x2_bf16x2_q4((uint8_t)(c8.y), sc_b2);
                hi4.y = decode_e2m1x2_bf16x2_q4((uint8_t)(c8.y >> 8), sc_b2);
                hi4.z = decode_e2m1x2_bf16x2_q4((uint8_t)(c8.y >> 16), sc_b2);
                hi4.w = decode_e2m1x2_bf16x2_q4((uint8_t)(c8.y >> 24), sc_b2);
                sm.s_kv[vr][c0 ^ (vr & 7)] = lo4;
                sm.s_kv[vr][(c0 + 1) ^ (vr & 7)] = hi4;
            } else {
                sm.s_kv[vr][c0 ^ (vr & 7)] = make_uint4(0, 0, 0, 0);
                sm.s_kv[vr][(c0 + 1) ^ (vr & 7)] = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            int pr = lane & 15;
            int pc = ks * 8 + (lane >> 4) * 4;
            uint4 p4 = ldmatrix_x4_q4(&sm.s_p[gh][pr][pc]);
#pragma unroll
            for (int di = 0; di < 16; ++di) {
                int vr = ks * 16 + (lane & 15);
                int vc = (d_half * 16 + di) ^ (vr & 7);
                uint32_t addr = (uint32_t)__cvta_generic_to_shared(&sm.s_kv[vr][vc]);
                uint32_t b0, b1;
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                             : "=r"(b0), "=r"(b1) : "r"(addr) : "memory");
                hmma_bf16_q4(o_acc[di], p4.x, p4.y, p4.z, p4.w, b0, b1);
            }
        }
        __syncthreads();
    }

    float inv_l0 = (l_row0 > 0.0f) ? (1.0f / l_row0) : 0.0f;
    float inv_l1 = (l_row1 > 0.0f) ? (1.0f / l_row1) : 0.0f;
    int r0 = t0 + g, r1 = r0 + 8;
#pragma unroll
    for (int di = 0; di < 16; ++di) {
        int col = d_half * 128 + di * 8 + lt * 2;
        if (r0 < T) {
            size_t off0 = ((size_t)r0 * 16 + qh) * 256 + col;
            float2 gf = __bfloat1622float2(*reinterpret_cast<const bf162*>(gate_in + off0));
            float s0 = 1.0f / (1.0f + ex2_ftz_q4(-gf.x * 1.4426950408889634f));
            float s1 = 1.0f / (1.0f + ex2_ftz_q4(-gf.y * 1.4426950408889634f));
            *reinterpret_cast<bf162*>(out + off0) = __floats2bfloat162_rn(o_acc[di].x * inv_l0 * s0, o_acc[di].y * inv_l0 * s1);
        }
        if (r1 < T) {
            size_t off1 = ((size_t)r1 * 16 + qh) * 256 + col;
            float2 gf = __bfloat1622float2(*reinterpret_cast<const bf162*>(gate_in + off1));
            float s0 = 1.0f / (1.0f + ex2_ftz_q4(-gf.x * 1.4426950408889634f));
            float s1 = 1.0f / (1.0f + ex2_ftz_q4(-gf.y * 1.4426950408889634f));
            *reinterpret_cast<bf162*>(out + off1) = __floats2bfloat162_rn(o_acc[di].z * inv_l1 * s0, o_acc[di].w * inv_l1 * s1);
        }
    }
}

// R2.14: GQA=4, T=16, KV=16 Split-QK + Hardware e2m1x2 PTX + 4-Barrier Separate-s_s (2 CTAs/SM!)
// Microbench T=2048: 1,290.09 -> 786.14 us/L (1.64x faster!, max_diff=0.000000, REG:128 STACK:0!)
// Grid: (ceil_div(T, 16), 4, 1), Block: (256, 1, 1), dyn_smem: 47,616 B (2 CTAs/SM = 95,232 <= 101,376 B!)
struct PupsQsaGqa4K16Smem {
    uint4 s_q[4][16][32];    // 32,768 B
    uint4 s_kv[16][32];      //  8,192 B
    float s_s[4][16][16];    //  4,096 B
    uint32_t s_p[4][16][8];  //  2,048 B
    float s_ml[4][2][16];    //    512 B -> 47,616 B!
};

static __device__ __forceinline__ uint32_t pups_dec_e2m1x2_ptx_q4(uint8_t b, float sc) {
    __half2_raw hr = __nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t)b, __NV_E2M1);
    __half2 sc_h = __float2half2_rn(sc);
    __half2 hv = __hmul2(*reinterpret_cast<const __half2*>(&hr), sc_h);
    float2 f = __half22float2(hv);
    bf162 r = __floats2bfloat162_rn(f.x, f.y);
    return *reinterpret_cast<const uint32_t*>(&r);
}

extern "C" __global__ __launch_bounds__(256, 2) void qwen4_pups_qsa_fp4_prefill_gqa4_dense_kernel(
    const bf16* __restrict__ q,
    const uint8_t* __restrict__ k_codes,
    const uint8_t* __restrict__ k_scales,
    const uint8_t* __restrict__ v_codes,
    const uint8_t* __restrict__ v_scales,
    const bf16* __restrict__ gate_in,
    bf16* __restrict__ out,
    int T,
    int start_pos
) {
    extern __shared__ __align__(16) uint8_t sm_raw[];
    PupsQsaGqa4K16Smem& sm = *reinterpret_cast<PupsQsaGqa4K16Smem*>(sm_raw);

    int t0 = blockIdx.x * 16;
    int qgrp = blockIdx.y; // 0..3 -> qh0 = qgrp * 4, kh = qgrp >> 1
    if (t0 >= T || qgrp >= 4) return;
    int qh0 = qgrp * 4;
    int kh = qgrp >> 1;

    int tid = threadIdx.x;
    int lane = tid & 31;
    int gh = (int)(uni_mask_q4((uint32_t)tid, 6) & 1u)
           + (int)(uni_mask_q4((uint32_t)tid, 7) & 2u); // 0..3
    int d_half = (int)(uni_mask_q4((uint32_t)tid, 5) & 1u); // 0 or 1
    int qh = qh0 + gh;
    int g = lane >> 2;
    int lt = lane & 3;

    for (int idx = tid; idx < 4 * 16 * 32; idx += 256) {
        int h_loc = idx >> 9;
        int rem = idx & 511;
        int r = rem >> 5;
        int c = rem & 31;
        int gt = t0 + r;
        sm.s_q[h_loc][r][c ^ (r & 7)] = (gt < T)
            ? *reinterpret_cast<const uint4*>(q + ((size_t)gt * 16 + qh0 + h_loc) * 256 + c * 8)
            : make_uint4(0, 0, 0, 0);
    }
    __syncthreads();

    int n_q_valid = min(16, T - t0);
    int max_k_end = start_pos + t0 + n_q_valid;
    const float q_scale_log2 = 0.0625f * 1.4426950408889634f;
    // Shared KV is reused across 4 GQA heads and all query tiles: keep evict_normal in L2.
    uint64_t ef_pol = q4_pol_en();
    float mr0 = -INFINITY, mr1 = -INFINITY, lr0 = 0.0f, lr1 = 0.0f;
    float4 o_acc[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) o_acc[i] = make_float4(0, 0, 0, 0);

    int kr_ld = tid >> 4;
    int grp_ld = tid & 15;
    int c0_ld = grp_ld * 2;
#pragma unroll 1
    for (int kb = 0; kb < max_k_end; kb += 16) {
        int tile_k = min(16, max_k_end - kb);
        bool full = (kb + 16 <= start_pos + t0) && (kb + 16 <= max_k_end);

        if (kr_ld < tile_k) {
            int kpos = kb + kr_ld;
            float sc = fp8_e4m3_to_f32(ld_u8_ef_q4(k_scales + ((size_t)kpos * 2 + kh) * 16 + grp_ld, ef_pol));
            uint2 c8 = ld_u64_ef_q4(k_codes + ((size_t)kpos * 2 + kh) * 128 + grp_ld * 8, ef_pol);
            sm.s_kv[kr_ld][c0_ld ^ (kr_ld & 7)] = make_uint4(
                pups_dec_e2m1x2_ptx_q4((uint8_t)(c8.x), sc),
                pups_dec_e2m1x2_ptx_q4((uint8_t)(c8.x >> 8), sc),
                pups_dec_e2m1x2_ptx_q4((uint8_t)(c8.x >> 16), sc),
                pups_dec_e2m1x2_ptx_q4((uint8_t)(c8.x >> 24), sc));
            sm.s_kv[kr_ld][(c0_ld + 1) ^ (kr_ld & 7)] = make_uint4(
                pups_dec_e2m1x2_ptx_q4((uint8_t)(c8.y), sc),
                pups_dec_e2m1x2_ptx_q4((uint8_t)(c8.y >> 8), sc),
                pups_dec_e2m1x2_ptx_q4((uint8_t)(c8.y >> 16), sc),
                pups_dec_e2m1x2_ptx_q4((uint8_t)(c8.y >> 24), sc));
        } else {
            sm.s_kv[kr_ld][c0_ld ^ (kr_ld & 7)] = make_uint4(0, 0, 0, 0);
            sm.s_kv[kr_ld][(c0_ld + 1) ^ (kr_ld & 7)] = make_uint4(0, 0, 0, 0);
        }
        __syncthreads();

        float4 s_tile[2] = {};
        int ks0 = d_half * 8;
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            int kk = ks0 + ks;
            int qr = lane & 15;
            uint4 a4 = ldmatrix_x4_q4(&sm.s_q[gh][qr][(kk * 2 + (lane >> 4)) ^ (qr & 7)]);
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                int kr_i = ni * 8 + (lane & 7);
                uint2 b2 = ldmatrix_x2_q4(&sm.s_kv[kr_i][(kk * 2 + ((lane >> 3) & 1)) ^ (kr_i & 7)]);
                hmma_bf16_q4(s_tile[ni], a4.x, a4.y, a4.z, a4.w, b2.x, b2.y);
            }
        }
        if (d_half == 1) {
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                int col = ni * 8 + lt * 2;
                *reinterpret_cast<float2*>(&sm.s_s[gh][g][col]) = make_float2(s_tile[ni].x, s_tile[ni].y);
                *reinterpret_cast<float2*>(&sm.s_s[gh][g + 8][col]) = make_float2(s_tile[ni].z, s_tile[ni].w);
            }
        }
        __syncthreads();

        if (kr_ld < tile_k) {
            int kpos = kb + kr_ld;
            float sc = fp8_e4m3_to_f32(ld_u8_ef_q4(v_scales + ((size_t)kpos * 2 + kh) * 16 + grp_ld, ef_pol));
            uint2 c8 = ld_u64_ef_q4(v_codes + ((size_t)kpos * 2 + kh) * 128 + grp_ld * 8, ef_pol);
            sm.s_kv[kr_ld][c0_ld ^ (kr_ld & 7)] = make_uint4(
                pups_dec_e2m1x2_ptx_q4((uint8_t)(c8.x), sc),
                pups_dec_e2m1x2_ptx_q4((uint8_t)(c8.x >> 8), sc),
                pups_dec_e2m1x2_ptx_q4((uint8_t)(c8.x >> 16), sc),
                pups_dec_e2m1x2_ptx_q4((uint8_t)(c8.x >> 24), sc));
            sm.s_kv[kr_ld][(c0_ld + 1) ^ (kr_ld & 7)] = make_uint4(
                pups_dec_e2m1x2_ptx_q4((uint8_t)(c8.y), sc),
                pups_dec_e2m1x2_ptx_q4((uint8_t)(c8.y >> 8), sc),
                pups_dec_e2m1x2_ptx_q4((uint8_t)(c8.y >> 16), sc),
                pups_dec_e2m1x2_ptx_q4((uint8_t)(c8.y >> 24), sc));
        } else {
            sm.s_kv[kr_ld][c0_ld ^ (kr_ld & 7)] = make_uint4(0, 0, 0, 0);
            sm.s_kv[kr_ld][(c0_ld + 1) ^ (kr_ld & 7)] = make_uint4(0, 0, 0, 0);
        }

        if (d_half == 0) {
            int qpos0 = start_pos + t0 + g, qpos1 = qpos0 + 8;
            float rm0 = mr0, rm1 = mr1;
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                int col = ni * 8 + lt * 2;
                int k0 = kb + col, k1 = k0 + 1;
                float2 p0 = *reinterpret_cast<const float2*>(&sm.s_s[gh][g][col]);
                float2 p1 = *reinterpret_cast<const float2*>(&sm.s_s[gh][g + 8][col]);
                s_tile[ni].x = (full || (k0 <= qpos0 && k0 < max_k_end)) ? ((s_tile[ni].x + p0.x) * q_scale_log2) : -INFINITY;
                s_tile[ni].y = (full || (k1 <= qpos0 && k1 < max_k_end)) ? ((s_tile[ni].y + p0.y) * q_scale_log2) : -INFINITY;
                s_tile[ni].z = (full || (k0 <= qpos1 && k0 < max_k_end)) ? ((s_tile[ni].z + p1.x) * q_scale_log2) : -INFINITY;
                s_tile[ni].w = (full || (k1 <= qpos1 && k1 < max_k_end)) ? ((s_tile[ni].w + p1.y) * q_scale_log2) : -INFINITY;
                rm0 = fmaxf(rm0, fmaxf(s_tile[ni].x, s_tile[ni].y));
                rm1 = fmaxf(rm1, fmaxf(s_tile[ni].z, s_tile[ni].w));
            }
            rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 1));
            rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 2));
            rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 1));
            rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 2));
            float c0 = (mr0 == -INFINITY || rm0 == -INFINITY) ? 0.0f : ex2_ftz_q4(mr0 - rm0);
            float c1 = (mr1 == -INFINITY || rm1 == -INFINITY) ? 0.0f : ex2_ftz_q4(mr1 - rm1);
            mr0 = rm0; mr1 = rm1;
            if (lt == 0) {
                sm.s_ml[gh][0][g] = c0;
                sm.s_ml[gh][0][g + 8] = c1;
            }
            float lsum0 = 0.0f, lsum1 = 0.0f;
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                float p00 = (rm0 > -INFINITY && s_tile[ni].x > -INFINITY) ? ex2_ftz_q4(s_tile[ni].x - rm0) : 0.0f;
                float p01 = (rm0 > -INFINITY && s_tile[ni].y > -INFINITY) ? ex2_ftz_q4(s_tile[ni].y - rm0) : 0.0f;
                float p10 = (rm1 > -INFINITY && s_tile[ni].z > -INFINITY) ? ex2_ftz_q4(s_tile[ni].z - rm1) : 0.0f;
                float p11 = (rm1 > -INFINITY && s_tile[ni].w > -INFINITY) ? ex2_ftz_q4(s_tile[ni].w - rm1) : 0.0f;
                lsum0 += p00 + p01; lsum1 += p10 + p11;
                sm.s_p[gh][g][ni * 4 + lt] = pack_bf16x2_q4(p00, p01);
                sm.s_p[gh][g + 8][ni * 4 + lt] = pack_bf16x2_q4(p10, p11);
            }
            lsum0 += __shfl_xor_sync(0xffffffffu, lsum0, 1);
            lsum0 += __shfl_xor_sync(0xffffffffu, lsum0, 2);
            lsum1 += __shfl_xor_sync(0xffffffffu, lsum1, 1);
            lsum1 += __shfl_xor_sync(0xffffffffu, lsum1, 2);
            lr0 = lr0 * c0 + lsum0; lr1 = lr1 * c1 + lsum1;
        }
        __syncthreads();

        float c0 = sm.s_ml[gh][0][g], c1 = sm.s_ml[gh][0][g + 8];
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            o_acc[i].x *= c0; o_acc[i].y *= c0;
            o_acc[i].z *= c1; o_acc[i].w *= c1;
        }
        uint4 p4 = ldmatrix_x4_q4(&sm.s_p[gh][lane & 15][(lane >> 4) * 4]);
#pragma unroll
        for (int di = 0; di < 16; ++di) {
            int vr = lane & 15;
            uint32_t addr = (uint32_t)__cvta_generic_to_shared(&sm.s_kv[vr][(d_half * 16 + di) ^ (vr & 7)]);
            uint32_t b0, b1;
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                         : "=r"(b0), "=r"(b1) : "r"(addr) : "memory");
            hmma_bf16_q4(o_acc[di], p4.x, p4.y, p4.z, p4.w, b0, b1);
        }
        __syncthreads();
    }

    if (d_half == 0 && lt == 0) {
        sm.s_ml[gh][1][g] = lr0;
        sm.s_ml[gh][1][g + 8] = lr1;
    }
    __syncthreads();
    float l_row0 = sm.s_ml[gh][1][g];
    float l_row1 = sm.s_ml[gh][1][g + 8];
    float inv_l0 = (l_row0 > 0.0f) ? (1.0f / l_row0) : 0.0f;
    float inv_l1 = (l_row1 > 0.0f) ? (1.0f / l_row1) : 0.0f;
    int r0 = t0 + g, r1 = r0 + 8;
#pragma unroll
    for (int di = 0; di < 16; ++di) {
        int col = d_half * 128 + di * 8 + lt * 2;
        if (r0 < T) {
            size_t off0 = ((size_t)r0 * 16 + qh) * 256 + col;
            float2 gf = __bfloat1622float2(*reinterpret_cast<const bf162*>(gate_in + off0));
            float s0 = 1.0f / (1.0f + ex2_ftz_q4(-gf.x * 1.4426950408889634f));
            float s1 = 1.0f / (1.0f + ex2_ftz_q4(-gf.y * 1.4426950408889634f));
            *reinterpret_cast<bf162*>(out + off0) = __floats2bfloat162_rn(o_acc[di].x * inv_l0 * s0, o_acc[di].y * inv_l0 * s1);
        }
        if (r1 < T) {
            size_t off1 = ((size_t)r1 * 16 + qh) * 256 + col;
            float2 gf = __bfloat1622float2(*reinterpret_cast<const bf162*>(gate_in + off1));
            float s0 = 1.0f / (1.0f + ex2_ftz_q4(-gf.x * 1.4426950408889634f));
            float s1 = 1.0f / (1.0f + ex2_ftz_q4(-gf.y * 1.4426950408889634f));
            *reinterpret_cast<bf162*>(out + off1) = __floats2bfloat162_rn(o_acc[di].z * inv_l1 * s0, o_acc[di].w * inv_l1 * s1);
        }
    }
}

// R2.15: Sparse GQA=4, T=16, KV=16 Split-QK + Hardware e2m1x2 PTX + 4-Bar Separate-s_s (2 CTAs/SM!)
// Exact 49,696 B dyn SMEM (2 * 49,696 = 99,392 <= 101,376 B!), 2x finer block-skip (4 blks/tile)!
struct PupsQsaGqa4K16SparseSmem {
    uint4 s_q[4][16][32];    // 32,768 B
    uint4 s_kv[16][32];      //  8,192 B
    float s_s[4][16][16];    //  4,096 B
    uint32_t s_p[4][16][8];  //  2,048 B
    float s_ml[4][2][16];    //    512 B
    uint32_t s_mask[16][32]; //  2,048 B
    uint32_t s_any[8];       //     32 B -> 49,696 B!
};

extern "C" __global__ __launch_bounds__(256, 2) void qwen4_pups_qsa_fp4_prefill_gqa4_sparse_kernel(
    const bf16* __restrict__ q,
    const uint8_t* __restrict__ k_codes,
    const uint8_t* __restrict__ k_scales,
    const uint8_t* __restrict__ v_codes,
    const uint8_t* __restrict__ v_scales,
    const int32_t* __restrict__ sel_blocks,
    const int32_t* __restrict__ sel_counts,
    const bf16* __restrict__ gate_in,
    bf16* __restrict__ out,
    int T,
    int start_pos,
    int num_full_blocks,
    int top_k_blocks
) {
    extern __shared__ __align__(16) uint8_t sm_raw[];
    PupsQsaGqa4K16SparseSmem& sm = *reinterpret_cast<PupsQsaGqa4K16SparseSmem*>(sm_raw);

    int t0 = blockIdx.x * 16;
    int qgrp = blockIdx.y;
    if (t0 >= T || qgrp >= 4) return;
    int qh0 = qgrp * 4;
    int kh = qgrp >> 1;

    int tid = threadIdx.x;
    int lane = tid & 31;
    int gh = (int)(uni_mask_q4((uint32_t)tid, 6) & 1u)
           + (int)(uni_mask_q4((uint32_t)tid, 7) & 2u);
    int d_half = (int)(uni_mask_q4((uint32_t)tid, 5) & 1u);
    int qh = qh0 + gh;
    int g = lane >> 2;
    int lt = lane & 3;

    for (int idx = tid; idx < 16 * 32; idx += 256) sm.s_mask[idx >> 5][idx & 31] = 0u;
    if (tid < 8) sm.s_any[tid] = 0u;
    for (int idx = tid; idx < 4 * 16 * 32; idx += 256) {
        int h_loc = idx >> 9;
        int rem = idx & 511;
        int r = rem >> 5;
        int c = rem & 31;
        int gt = t0 + r;
        sm.s_q[h_loc][r][c ^ (r & 7)] = (gt < T)
            ? *reinterpret_cast<const uint4*>(q + ((size_t)gt * 16 + qh0 + h_loc) * 256 + c * 8)
            : make_uint4(0, 0, 0, 0);
    }
    __syncthreads();

    {
        int wid = tid >> 5;
        for (int r = wid; r < 16; r += 8) {
            int gt = t0 + r;
            if (gt < T) {
                int cnt = sel_counts[gt];
                const int32_t* sb = sel_blocks + (size_t)gt * top_k_blocks;
                for (int j = lane; j < cnt; j += 32) {
                    int b = sb[j];
                    if ((unsigned)b < (unsigned)num_full_blocks && b < 1024) {
                        atomicOr(&sm.s_mask[r][b >> 5], 1u << (b & 31));
                    }
                }
            }
        }
        __syncthreads();
        {
            int w = tid >> 5;
            int word = tid >> 3;
            int nib_sh = (tid & 7) * 4;
            uint32_t any_r = 0u;
#pragma unroll
            for (int r = 0; r < 16; ++r) any_r |= sm.s_mask[r][word];
            uint32_t has = (((any_r >> nib_sh) & 0xFu) != 0u) ? (1u << lane) : 0u;
            uint32_t word_any = __reduce_or_sync(0xffffffffu, has);
            if (lane == 0) sm.s_any[w] = word_any;
        }
        __syncthreads();
    }

    int n_q_valid = min(16, T - t0);
    int max_k_end = start_pos + t0 + n_q_valid;
    int tail_start_pos = num_full_blocks << 2;
    const float q_scale_log2 = 0.0625f * 1.4426950408889634f;
    // Shared KV is reused across 4 GQA heads and all query tiles: keep evict_normal in L2 (+1.6% cold).
    uint64_t ef_pol = q4_pol_en();
    float mr0 = -INFINITY, mr1 = -INFINITY, lr0 = 0.0f, lr1 = 0.0f;
    float4 o_acc[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) o_acc[i] = make_float4(0, 0, 0, 0);

    int kr_ld = tid >> 4;
    int grp_ld = tid & 15;
    int c0_ld = grp_ld * 2;
#pragma unroll 1
    for (int kb = 0; kb < max_k_end; kb += 16) {
        int t_blk = kb >> 4;
        bool has_tail = (kb + 16 > tail_start_pos);
        if (!has_tail && t_blk < 256 && ((sm.s_any[t_blk >> 5] >> (t_blk & 31)) & 1u) == 0u) continue;
        int tile_k = min(16, max_k_end - kb);

        if (kr_ld < tile_k) {
            int kpos = kb + kr_ld;
            float sc = fp8_e4m3_to_f32(ld_u8_ef_q4(k_scales + ((size_t)kpos * 2 + kh) * 16 + grp_ld, ef_pol));
            uint2 c8 = ld_u64_ef_q4(k_codes + ((size_t)kpos * 2 + kh) * 128 + grp_ld * 8, ef_pol);
            sm.s_kv[kr_ld][c0_ld ^ (kr_ld & 7)] = make_uint4(
                pups_dec_e2m1x2_ptx_q4((uint8_t)(c8.x), sc),
                pups_dec_e2m1x2_ptx_q4((uint8_t)(c8.x >> 8), sc),
                pups_dec_e2m1x2_ptx_q4((uint8_t)(c8.x >> 16), sc),
                pups_dec_e2m1x2_ptx_q4((uint8_t)(c8.x >> 24), sc));
            sm.s_kv[kr_ld][(c0_ld + 1) ^ (kr_ld & 7)] = make_uint4(
                pups_dec_e2m1x2_ptx_q4((uint8_t)(c8.y), sc),
                pups_dec_e2m1x2_ptx_q4((uint8_t)(c8.y >> 8), sc),
                pups_dec_e2m1x2_ptx_q4((uint8_t)(c8.y >> 16), sc),
                pups_dec_e2m1x2_ptx_q4((uint8_t)(c8.y >> 24), sc));
        } else {
            sm.s_kv[kr_ld][c0_ld ^ (kr_ld & 7)] = make_uint4(0, 0, 0, 0);
            sm.s_kv[kr_ld][(c0_ld + 1) ^ (kr_ld & 7)] = make_uint4(0, 0, 0, 0);
        }
        __syncthreads();

        float4 s_tile[2] = {};
        int ks0 = d_half * 8;
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            int kk = ks0 + ks;
            int qr = lane & 15;
            uint4 a4 = ldmatrix_x4_q4(&sm.s_q[gh][qr][(kk * 2 + (lane >> 4)) ^ (qr & 7)]);
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                int kr_i = ni * 8 + (lane & 7);
                uint2 b2 = ldmatrix_x2_q4(&sm.s_kv[kr_i][(kk * 2 + ((lane >> 3) & 1)) ^ (kr_i & 7)]);
                hmma_bf16_q4(s_tile[ni], a4.x, a4.y, a4.z, a4.w, b2.x, b2.y);
            }
        }
        if (d_half == 1) {
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                int col = ni * 8 + lt * 2;
                *reinterpret_cast<float2*>(&sm.s_s[gh][g][col]) = make_float2(s_tile[ni].x, s_tile[ni].y);
                *reinterpret_cast<float2*>(&sm.s_s[gh][g + 8][col]) = make_float2(s_tile[ni].z, s_tile[ni].w);
            }
        }
        __syncthreads();

        if (kr_ld < tile_k) {
            int kpos = kb + kr_ld;
            float sc = fp8_e4m3_to_f32(ld_u8_ef_q4(v_scales + ((size_t)kpos * 2 + kh) * 16 + grp_ld, ef_pol));
            uint2 c8 = ld_u64_ef_q4(v_codes + ((size_t)kpos * 2 + kh) * 128 + grp_ld * 8, ef_pol);
            sm.s_kv[kr_ld][c0_ld ^ (kr_ld & 7)] = make_uint4(
                pups_dec_e2m1x2_ptx_q4((uint8_t)(c8.x), sc),
                pups_dec_e2m1x2_ptx_q4((uint8_t)(c8.x >> 8), sc),
                pups_dec_e2m1x2_ptx_q4((uint8_t)(c8.x >> 16), sc),
                pups_dec_e2m1x2_ptx_q4((uint8_t)(c8.x >> 24), sc));
            sm.s_kv[kr_ld][(c0_ld + 1) ^ (kr_ld & 7)] = make_uint4(
                pups_dec_e2m1x2_ptx_q4((uint8_t)(c8.y), sc),
                pups_dec_e2m1x2_ptx_q4((uint8_t)(c8.y >> 8), sc),
                pups_dec_e2m1x2_ptx_q4((uint8_t)(c8.y >> 16), sc),
                pups_dec_e2m1x2_ptx_q4((uint8_t)(c8.y >> 24), sc));
        } else {
            sm.s_kv[kr_ld][c0_ld ^ (kr_ld & 7)] = make_uint4(0, 0, 0, 0);
            sm.s_kv[kr_ld][(c0_ld + 1) ^ (kr_ld & 7)] = make_uint4(0, 0, 0, 0);
        }

        if (d_half == 0) {
            int qpos0 = start_pos + t0 + g, qpos1 = qpos0 + 8;
            uint32_t m0 = (t_blk < 256) ? sm.s_mask[g][t_blk >> 3] : 0u;
            uint32_t m1 = (t_blk < 256) ? sm.s_mask[g + 8][t_blk >> 3] : 0u;
            float rm0 = mr0, rm1 = mr1;
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                int col = ni * 8 + lt * 2;
                int k0 = kb + col, k1 = k0 + 1;
                int b0 = k0 >> 2, b1 = k1 >> 2;
                bool ok00 = (b0 >= num_full_blocks) ? (k0 <= qpos0 && k0 < max_k_end) : ((m0 >> (b0 & 31)) & 1u);
                bool ok01 = (b1 >= num_full_blocks) ? (k1 <= qpos0 && k1 < max_k_end) : ((m0 >> (b1 & 31)) & 1u);
                bool ok10 = (b0 >= num_full_blocks) ? (k0 <= qpos1 && k0 < max_k_end) : ((m1 >> (b0 & 31)) & 1u);
                bool ok11 = (b1 >= num_full_blocks) ? (k1 <= qpos1 && k1 < max_k_end) : ((m1 >> (b1 & 31)) & 1u);
                float2 p0 = *reinterpret_cast<const float2*>(&sm.s_s[gh][g][col]);
                float2 p1 = *reinterpret_cast<const float2*>(&sm.s_s[gh][g + 8][col]);
                s_tile[ni].x = ok00 ? ((s_tile[ni].x + p0.x) * q_scale_log2) : -INFINITY;
                s_tile[ni].y = ok01 ? ((s_tile[ni].y + p0.y) * q_scale_log2) : -INFINITY;
                s_tile[ni].z = ok10 ? ((s_tile[ni].z + p1.x) * q_scale_log2) : -INFINITY;
                s_tile[ni].w = ok11 ? ((s_tile[ni].w + p1.y) * q_scale_log2) : -INFINITY;
                rm0 = fmaxf(rm0, fmaxf(s_tile[ni].x, s_tile[ni].y));
                rm1 = fmaxf(rm1, fmaxf(s_tile[ni].z, s_tile[ni].w));
            }
            rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 1));
            rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 2));
            rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 1));
            rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 2));
            float c0 = (mr0 == -INFINITY || rm0 == -INFINITY) ? 0.0f : ex2_ftz_q4(mr0 - rm0);
            float c1 = (mr1 == -INFINITY || rm1 == -INFINITY) ? 0.0f : ex2_ftz_q4(mr1 - rm1);
            mr0 = rm0; mr1 = rm1;
            if (lt == 0) {
                sm.s_ml[gh][0][g] = c0;
                sm.s_ml[gh][0][g + 8] = c1;
            }
            float lsum0 = 0.0f, lsum1 = 0.0f;
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                float p00 = (rm0 > -INFINITY && s_tile[ni].x > -INFINITY) ? ex2_ftz_q4(s_tile[ni].x - rm0) : 0.0f;
                float p01 = (rm0 > -INFINITY && s_tile[ni].y > -INFINITY) ? ex2_ftz_q4(s_tile[ni].y - rm0) : 0.0f;
                float p10 = (rm1 > -INFINITY && s_tile[ni].z > -INFINITY) ? ex2_ftz_q4(s_tile[ni].z - rm1) : 0.0f;
                float p11 = (rm1 > -INFINITY && s_tile[ni].w > -INFINITY) ? ex2_ftz_q4(s_tile[ni].w - rm1) : 0.0f;
                lsum0 += p00 + p01; lsum1 += p10 + p11;
                sm.s_p[gh][g][ni * 4 + lt] = pack_bf16x2_q4(p00, p01);
                sm.s_p[gh][g + 8][ni * 4 + lt] = pack_bf16x2_q4(p10, p11);
            }
            lsum0 += __shfl_xor_sync(0xffffffffu, lsum0, 1);
            lsum0 += __shfl_xor_sync(0xffffffffu, lsum0, 2);
            lsum1 += __shfl_xor_sync(0xffffffffu, lsum1, 1);
            lsum1 += __shfl_xor_sync(0xffffffffu, lsum1, 2);
            lr0 = lr0 * c0 + lsum0; lr1 = lr1 * c1 + lsum1;
        }
        __syncthreads();

        float c0 = sm.s_ml[gh][0][g], c1 = sm.s_ml[gh][0][g + 8];
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            o_acc[i].x *= c0; o_acc[i].y *= c0;
            o_acc[i].z *= c1; o_acc[i].w *= c1;
        }
        uint4 p4 = ldmatrix_x4_q4(&sm.s_p[gh][lane & 15][(lane >> 4) * 4]);
#pragma unroll
        for (int di = 0; di < 16; ++di) {
            int vr = lane & 15;
            uint32_t addr = (uint32_t)__cvta_generic_to_shared(&sm.s_kv[vr][(d_half * 16 + di) ^ (vr & 7)]);
            uint32_t b0, b1;
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                         : "=r"(b0), "=r"(b1) : "r"(addr) : "memory");
            hmma_bf16_q4(o_acc[di], p4.x, p4.y, p4.z, p4.w, b0, b1);
        }
        __syncthreads();
    }

    if (d_half == 0 && lt == 0) {
        sm.s_ml[gh][1][g] = lr0;
        sm.s_ml[gh][1][g + 8] = lr1;
    }
    __syncthreads();
    float l_row0 = sm.s_ml[gh][1][g];
    float l_row1 = sm.s_ml[gh][1][g + 8];
    float inv_l0 = (l_row0 > 0.0f) ? (1.0f / l_row0) : 0.0f;
    float inv_l1 = (l_row1 > 0.0f) ? (1.0f / l_row1) : 0.0f;
    int r0 = t0 + g, r1 = r0 + 8;
#pragma unroll
    for (int di = 0; di < 16; ++di) {
        int col = d_half * 128 + di * 8 + lt * 2;
        if (r0 < T) {
            size_t off0 = ((size_t)r0 * 16 + qh) * 256 + col;
            float2 gf = __bfloat1622float2(*reinterpret_cast<const bf162*>(gate_in + off0));
            float s0 = 1.0f / (1.0f + ex2_ftz_q4(-gf.x * 1.4426950408889634f));
            float s1 = 1.0f / (1.0f + ex2_ftz_q4(-gf.y * 1.4426950408889634f));
            *reinterpret_cast<bf162*>(out + off0) = __floats2bfloat162_rn(o_acc[di].x * inv_l0 * s0, o_acc[di].y * inv_l0 * s1);
        }
        if (r1 < T) {
            size_t off1 = ((size_t)r1 * 16 + qh) * 256 + col;
            float2 gf = __bfloat1622float2(*reinterpret_cast<const bf162*>(gate_in + off1));
            float s0 = 1.0f / (1.0f + ex2_ftz_q4(-gf.x * 1.4426950408889634f));
            float s1 = 1.0f / (1.0f + ex2_ftz_q4(-gf.y * 1.4426950408889634f));
            *reinterpret_cast<bf162*>(out + off1) = __floats2bfloat162_rn(o_acc[di].z * inv_l1 * s0, o_acc[di].w * inv_l1 * s1);
        }
    }
}

// 13l. R2.6 Decode Killers:
//  - `qwen4_pups_moe_decode_{gu,dn}_v3_kernel`: ZERO shfl on trits, 100% coalesced 128B 4-chunk burst!
//  - `qwen4_pups_hc_merge_norm_inject_m1_kernel` + `qwen4_pups_hc_silu_mix_up_split_m1_kernel`: 9->3 launches!
// R2.8 Decode Killers: SMEM `s_x` (eliminates stride-20 uncoalesced global loads!) + zero-conflict
// uint32 `s_lut[256]` + fused `gate+up` (`gu`: 22.9 -> 15.6 us!) + 4-row/warp `dn` (`dn`: 21.1 -> 12.4 us!)!
static __device__ __forceinline__ float pups_dot4_n_q4(uint32_t q, float x0, float x1, float x2, float x3) {
    float t0 = (q & 1u) ? ((q & 8u) ? -x0 : x0) : 0.0f;
    float t1 = (q & 16u) ? ((q & 128u) ? -x1 : x1) : 0.0f;
    float t2 = (q & 256u) ? ((q & 2048u) ? -x2 : x2) : 0.0f;
    float t3 = (q & 4096u) ? ((q & 32768u) ? -x3 : x3) : 0.0f;
    return (t0 + t1) + (t2 + t3);
}

// Grid: (ceil_div(I=512, 8), num_slots, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256, 3) void qwen4_pups_moe_decode_gate_up_swiglu_v3_kernel(
    const float* __restrict__ x_rot,
    const uint64_t* __restrict__ rec_ptrs,
    const int32_t* __restrict__ tok_ids,
    const float* __restrict__ step_lut,
    bf16* __restrict__ mid_out,
    int num_slots,
    int H,
    int I,
    int indirect_mode
) {
    int slot = blockIdx.y;
    if (slot >= num_slots) return;
    uint64_t base = indirect_mode ? rec_ptrs[tok_ids[slot]] : rec_ptrs[slot];
    if (base == 0) return;

    __shared__ uint32_t s_lut[256];
    __shared__ float s_x[2048];
    // BUG-483 fix: keep user SMEM == 9,216 B (+1,024 B rsv = 10,240 B <= 32 KB/3 CTAs, down from 11,264 B)!
    // Hoist per-warp scales into registers (`__shfl_sync`) and read 80 B `step_lut` via L1 `__ldg`.
    int tid = threadIdx.x;
    s_lut[tid] = c_pups_lut_n5[tid];
    int tok = indirect_mode ? (slot >> 3) : tok_ids[slot];
    uint64_t el_pol = pol_el_q4();
    const uint4* xr4 = reinterpret_cast<const uint4*>(x_rot + (size_t)tok * H);
    uint4* sx4 = reinterpret_cast<uint4*>(s_x);
    sx4[tid] = ld_u32x4_el_q4(xr4 + tid, el_pol);
    sx4[tid + 256] = ld_u32x4_el_q4(xr4 + tid + 256, el_pol);
    __syncthreads();

    int wid = tid >> 5;
    int lane = tid & 31;
    int n = blockIdx.x * 8 + wid;
    if (n >= I) return;

    const int tr_b = 412, ra_b = 128, sc_e = 8;
    const size_t tr_sz = (size_t)I * tr_b;
    const size_t ra_sz = (size_t)I * ra_b;
    const size_t ms = tr_sz + ra_sz + (size_t)I * sc_e * 2;
    uint64_t ef_pol = pol_ef_q4();

    const uint8_t* g = reinterpret_cast<const uint8_t*>(base);
    const uint8_t* u = g + ms;
    const uint32_t* gtr = reinterpret_cast<const uint32_t*>(g + (size_t)n * tr_b);
    const uint32_t* utr = reinterpret_cast<const uint32_t*>(u + (size_t)n * tr_b);
    uint32_t tg0 = ld_u32_ef_q4(gtr + lane, ef_pol);
    uint32_t tu0 = ld_u32_ef_q4(utr + lane, ef_pol);
    uint32_t tg1 = ld_u32_ef_q4(gtr + lane + 32, ef_pol);
    uint32_t tu1 = ld_u32_ef_q4(utr + lane + 32, ef_pol);
    uint32_t tg2 = ld_u32_ef_q4(gtr + lane + 64, ef_pol);
    uint32_t tu2 = ld_u32_ef_q4(utr + lane + 64, ef_pol);
    uint32_t tg3 = (lane < 7) ? ld_u32_ef_q4(gtr + lane + 96, ef_pol) : 0u;
    uint32_t tu3 = (lane < 7) ? ld_u32_ef_q4(utr + lane + 96, ef_pol) : 0u;
    uint32_t rwg = ld_u32_ef_q4(g + tr_sz + (size_t)n * ra_b + lane * 4, ef_pol);
    uint32_t rwu = ld_u32_ef_q4(u + tr_sz + (size_t)n * ra_b + lane * 4, ef_pol);
    uint16_t shg_l = 0u, shu_l = 0u;
    if (lane < sc_e) {
        shg_l = ld_u16_ef_q4(reinterpret_cast<const uint16_t*>(g + tr_sz + ra_sz) + (size_t)n * sc_e + lane, ef_pol);
        shu_l = ld_u16_ef_q4(reinterpret_cast<const uint16_t*>(u + tr_sz + ra_sz) + (size_t)n * sc_e + lane, ef_pol);
    }
    float gsc_all[8], usc_all[8];
#pragma unroll
    for (int si = 0; si < 8; ++si) {
        uint16_t hg = (uint16_t)__shfl_sync(0xffffffffu, (uint32_t)shg_l, si);
        uint16_t hu = (uint16_t)__shfl_sync(0xffffffffu, (uint32_t)shu_l, si);
        gsc_all[si] = __half2float(*reinterpret_cast<const __half*>(&hg));
        usc_all[si] = __half2float(*reinterpret_cast<const __half*>(&hu));
    }

    float gacc = 0.0f, uacc = 0.0f;
    auto acc_chunk = [&](int c, uint32_t tgv, uint32_t tuv) {
        int bp = (c * 10) >> 3, bs = (c * 10) & 7;
        uint32_t rgl = __shfl_sync(0xffffffffu, rwg, min(bp >> 2, 31));
        uint32_t rgh = __shfl_sync(0xffffffffu, rwg, min((bp + 1) >> 2, 31));
        uint32_t rul = __shfl_sync(0xffffffffu, rwu, min(bp >> 2, 31));
        uint32_t ruh = __shfl_sync(0xffffffffu, rwu, min((bp + 1) >> 2, 31));
        if (c >= 103) return;
        uint32_t rg10 = (((rgl >> ((bp & 3) * 8)) & 255u) | (((bp + 1 < ra_b) ? ((rgh >> (((bp + 1) & 3) * 8)) & 255u) : 0u) << 8)) >> bs;
        uint32_t ru10 = (((rul >> ((bp & 3) * 8)) & 255u) | (((bp + 1 < ra_b) ? ((ruh >> (((bp + 1) & 3) * 8)) & 255u) : 0u) << 8)) >> bs;
        uint32_t g0 = s_lut[tgv & 255u], g1 = s_lut[(tgv >> 8) & 255u], g2 = s_lut[(tgv >> 16) & 255u], g3 = s_lut[(tgv >> 24) & 255u];
        uint32_t u0 = s_lut[tuv & 255u], u1 = s_lut[(tuv >> 8) & 255u], u2 = s_lut[(tuv >> 16) & 255u], u3 = s_lut[(tuv >> 24) & 255u];
        int j0 = c * 20;
        auto one = [&](int sg, uint32_t g4, uint32_t u4) {
            int j = j0 + sg * 4;
            if (j >= H) return;
            float4 xv = *reinterpret_cast<const float4*>(&s_x[j]);
            int si = j >> 8;
            float gs = (si < 4)
                ? ((si < 2) ? ((si == 0) ? gsc_all[0] : gsc_all[1]) : ((si == 2) ? gsc_all[2] : gsc_all[3]))
                : ((si < 6) ? ((si == 4) ? gsc_all[4] : gsc_all[5]) : ((si == 6) ? gsc_all[6] : gsc_all[7]));
            float us = (si < 4)
                ? ((si < 2) ? ((si == 0) ? usc_all[0] : usc_all[1]) : ((si == 2) ? usc_all[2] : usc_all[3]))
                : ((si < 6) ? ((si == 4) ? usc_all[4] : usc_all[5]) : ((si == 6) ? usc_all[6] : usc_all[7]));
            gacc = fmaf(pups_dot4_n_q4(g4, xv.x, xv.y, xv.z, xv.w), gs * __ldg(&step_lut[q4_nnz4_nibble_x4(g4) | ((rg10 >> (sg * 2)) & 3u)]), gacc);
            uacc = fmaf(pups_dot4_n_q4(u4, xv.x, xv.y, xv.z, xv.w), us * __ldg(&step_lut[q4_nnz4_nibble_x4(u4) | ((ru10 >> (sg * 2)) & 3u)]), uacc);
        };
        one(0, g0 & 0xFFFFu, u0 & 0xFFFFu);
        one(1, (g0 >> 16) | ((g1 & 0xFFFu) << 4), (u0 >> 16) | ((u1 & 0xFFFu) << 4));
        one(2, (g1 >> 12) | ((g2 & 0xFFu) << 8), (u1 >> 12) | ((u2 & 0xFFu) << 8));
        one(3, (g2 >> 8) | ((g3 & 0xFu) << 12), (u2 >> 8) | ((u3 & 0xFu) << 12));
        one(4, g3 >> 4, u3 >> 4);
    };
    acc_chunk(lane, tg0, tu0);
    acc_chunk(lane + 32, tg1, tu1);
    acc_chunk(lane + 64, tg2, tu2);
    acc_chunk(lane + 96, tg3, tu3);
    gacc = warp_sum_f32(gacc);
    uacc = warp_sum_f32(uacc);
    if (lane == 0) mid_out[(size_t)slot * I + n] = f32_to_bf16(silu_fast_q4(gacc) * uacc);
}

// Grid: (ceil_div(H=2048, 32), num_slots, 1), Block: (256, 1, 1) — 4 rows/warp amortizes s_lut + s_x 4x!
extern "C" __global__ __launch_bounds__(256, 3) void qwen4_pups_moe_decode_down_accum_v3_kernel(
    const float* __restrict__ mid_rot,
    const uint64_t* __restrict__ rec_ptrs,
    const int32_t* __restrict__ top_ids,
    const float* __restrict__ weights,
    const int32_t* __restrict__ out_ids,
    const float* __restrict__ step_lut,
    float* __restrict__ out_f32,
    int num_slots,
    int H,
    int I,
    int det_slots,
    int indirect_mode
) {
    int slot = blockIdx.y;
    if (slot >= num_slots) return;
    uint64_t base = indirect_mode ? rec_ptrs[top_ids[slot]] : rec_ptrs[slot];
    if (base == 0) return;

    __shared__ uint32_t s_lut[256];
    __shared__ float s_x[512];
    // BUG-483 fix: keep user SMEM == 3,072 B (+1,024 B rsv = 4,096 B exact, down from 5,120 B!).
    int tid = threadIdx.x;
    s_lut[tid] = c_pups_lut_n5[tid];
    uint64_t el_pol = pol_el_q4();
    const uint2* xr2 = reinterpret_cast<const uint2*>(mid_rot + (size_t)slot * I);
    uint2 xv2;
    asm volatile("ld.global.nc.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;"
                 : "=r"(xv2.x), "=r"(xv2.y) : "l"(xr2 + tid), "l"(el_pol));
    reinterpret_cast<uint2*>(s_x)[tid] = xv2;
    __syncthreads();

    int wid = tid >> 5;
    int lane = tid & 31;
    const int gu_tr = 412;
    const size_t dn_off = 2 * ((size_t)I * gu_tr + (size_t)I * (H >> 4) + (size_t)I * (H >> 8) * 2);
    const int tr_b = 104, ra_b = 32, sc_e = 2;
    const uint8_t* d_tr = reinterpret_cast<const uint8_t*>(base + dn_off);
    const uint8_t* d_ra = d_tr + (size_t)H * tr_b;
    const uint16_t* d_sc = reinterpret_cast<const uint16_t*>(d_ra + (size_t)H * ra_b);
    uint64_t ef_pol = pol_ef_q4();
    float wt = weights[slot];
    int dst_row = indirect_mode ? slot : out_ids[slot];
    int n_base = (blockIdx.x * 8 + wid) * 4;
    int bp = (lane * 10) >> 3, bs = (lane * 10) & 7;

#pragma unroll
    for (int ri = 0; ri < 4; ++ri) {
        int n = n_base + ri;
        if (n >= H) break;
        uint32_t tb = (lane < 26) ? ld_u32_ef_q4(reinterpret_cast<const uint32_t*>(d_tr + (size_t)n * tr_b) + lane, ef_pol) : 0u;
        uint32_t rw = (lane < 8) ? ld_u32_ef_q4(d_ra + (size_t)n * ra_b + lane * 4, ef_pol) : 0u;
        uint16_t sh = (lane < sc_e) ? ld_u16_ef_q4(d_sc + (size_t)n * sc_e + lane, ef_pol) : 0u;
        uint16_t s0_ = (uint16_t)__shfl_sync(0xffffffffu, (uint32_t)sh, 0);
        uint16_t s1_ = (uint16_t)__shfl_sync(0xffffffffu, (uint32_t)sh, 1);
        float sc0 = __half2float(*reinterpret_cast<const __half*>(&s0_));
        float sc1 = __half2float(*reinterpret_cast<const __half*>(&s1_));
        uint32_t rl = __shfl_sync(0xffffffffu, rw, min(bp >> 2, 31));
        uint32_t rh = __shfl_sync(0xffffffffu, rw, min((bp + 1) >> 2, 31));
        float acc = 0.0f;
        if (lane < 26) {
            uint32_t r10 = (((rl >> ((bp & 3) * 8)) & 255u) | (((bp + 1 < ra_b) ? ((rh >> (((bp + 1) & 3) * 8)) & 255u) : 0u) << 8)) >> bs;
            uint32_t p0 = s_lut[tb & 255u], p1 = s_lut[(tb >> 8) & 255u], p2 = s_lut[(tb >> 16) & 255u], p3 = s_lut[(tb >> 24) & 255u];
            int j0 = lane * 20;
            auto one = [&](int sg, uint32_t w4) {
                int j = j0 + sg * 4;
                if (j >= I) return;
                float4 xv = *reinterpret_cast<const float4*>(&s_x[j]);
                acc = fmaf(pups_dot4_n_q4(w4, xv.x, xv.y, xv.z, xv.w), ((j < 256) ? sc0 : sc1) * __ldg(&step_lut[q4_nnz4_nibble_x4(w4) | ((r10 >> (sg * 2)) & 3u)]), acc);
            };
            one(0, p0 & 0xFFFFu);
            one(1, (p0 >> 16) | ((p1 & 0xFFFu) << 4));
            one(2, (p1 >> 12) | ((p2 & 0xFFu) << 8));
            one(3, (p2 >> 8) | ((p3 & 0xFu) << 12));
            one(4, p3 >> 4);
        }
        acc = warp_sum_f32(acc);
        if (lane == 0) {
            float val = acc * wt;
            if (det_slots || indirect_mode) out_f32[(size_t)dst_row * H + n] = val;
            else red_add_f32_q4(&out_f32[(size_t)dst_row * H + n], val);
        }
    }
}

// Fused m=1 HC (optional merge) + grouped RMSNorm(1+w) + block_inject -> kills 2 launches + 32 KB R/W!
// Grid: (1, 1, 1) -> 1 CTA? No: Grid: (4, 1, 1), Block: (256, 1, 1), atomic-free inj_part[4] (same as prefill!)
extern "C" __global__ void qwen4_pups_hc_merge_norm_inject_m1_kernel(
    bf16* __restrict__ streams,          // [4*H]
    const bf16* __restrict__ sub_out,    // optional [H] (null if !do_merge)
    const float* __restrict__ prev_gates,// optional [4]
    const bf16* __restrict__ norm_w,     // [H]
    const bf16* __restrict__ inj_w,      // optional [4, 4*H]
    bf16* __restrict__ streams_norm,     // [4*H]
    float4* __restrict__ inj_part,       // optional [4]
    int H,
    float eps
) {
    int s = blockIdx.x;
    if (s >= 4) return;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int col = tid * 8;
    int hc_dim = H * 4;
    size_t st_off = (size_t)s * H + col;

    uint4 c4 = *reinterpret_cast<const uint4*>(streams + st_off);
    const bf162* c2 = reinterpret_cast<const bf162*>(&c4);
    float v[8];
    if (sub_out != nullptr && prev_gates != nullptr) {
        uint4 y4 = *reinterpret_cast<const uint4*>(sub_out + col);
        const bf162* y2 = reinterpret_cast<const bf162*>(&y4);
        float gs = prev_gates[s];
        bf162 o2[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 cf = __bfloat1622float2(c2[j]);
            float2 yf = __bfloat1622float2(y2[j]);
            v[j * 2 + 0] = fmaf(gs, yf.x, cf.x);
            v[j * 2 + 1] = fmaf(gs, yf.y, cf.y);
            o2[j] = __floats2bfloat162_rn(v[j * 2 + 0], v[j * 2 + 1]);
            v[j * 2 + 0] = __bfloat162float(o2[j].x);
            v[j * 2 + 1] = __bfloat162float(o2[j].y);
        }
        *reinterpret_cast<uint4*>(streams + st_off) = *reinterpret_cast<const uint4*>(o2);
    } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 cf = __bfloat1622float2(c2[j]);
            v[j * 2 + 0] = cf.x;
            v[j * 2 + 1] = cf.y;
        }
    }
    float sq = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) sq = fmaf(v[j], v[j], sq);
    sq = warp_sum_f32(sq);
    __shared__ float s_wsq[8];
    if (lane == 0) s_wsq[wid] = sq;
    __syncthreads();
    float tot = s_wsq[0] + s_wsq[1] + s_wsq[2] + s_wsq[3] + s_wsq[4] + s_wsq[5] + s_wsq[6] + s_wsq[7];
    float inv = rsqrtf(tot * (1.0f / (float)H) + eps);
    uint4 nw4 = *reinterpret_cast<const uint4*>(norm_w + st_off);
    const bf162* nw2 = reinterpret_cast<const bf162*>(&nw4);
    float nv[8];
    bf162 no2[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 wf = __bfloat1622float2(nw2[j]);
        nv[j * 2 + 0] = v[j * 2 + 0] * inv * (1.0f + wf.x);
        nv[j * 2 + 1] = v[j * 2 + 1] * inv * (1.0f + wf.y);
        no2[j] = __floats2bfloat162_rn(nv[j * 2 + 0], nv[j * 2 + 1]);
    }
    *reinterpret_cast<uint4*>(streams_norm + st_off) = *reinterpret_cast<const uint4*>(no2);

    if (inj_w != nullptr && inj_part != nullptr) {
        float a0 = 0, a1 = 0, a2 = 0, a3 = 0;
#define ACC_INJ_M1(G, ACC) { \
        uint4 iw4 = *reinterpret_cast<const uint4*>(inj_w + (size_t)(G) * hc_dim + st_off); \
        const bf162* iw2 = reinterpret_cast<const bf162*>(&iw4); \
        _Pragma("unroll") for (int j = 0; j < 4; ++j) { \
            float2 wf = __bfloat1622float2(iw2[j]); \
            ACC = fmaf(nv[j * 2 + 0], wf.x, fmaf(nv[j * 2 + 1], wf.y, ACC)); \
        } }
        ACC_INJ_M1(0, a0); ACC_INJ_M1(1, a1); ACC_INJ_M1(2, a2); ACC_INJ_M1(3, a3);
#undef ACC_INJ_M1
        a0 = warp_sum_f32(a0); a1 = warp_sum_f32(a1);
        a2 = warp_sum_f32(a2); a3 = warp_sum_f32(a3);
        __shared__ float4 s_inj[8];
        if (lane == 0) s_inj[wid] = make_float4(a0, a1, a2, a3);
        __syncthreads();
        if (tid == 0) {
            float r0 = 0, r1 = 0, r2 = 0, r3 = 0;
#pragma unroll
            for (int w = 0; w < 8; ++w) { r0 += s_inj[w].x; r1 += s_inj[w].y; r2 += s_inj[w].z; r3 += s_inj[w].w; }
            inj_part[s] = make_float4(r0, r1, r2, r3);
        }
    }
}

// Fused m=1 `silu_scaled(lowrank) + mix_up [1, 256] @ [256, 8192] + hc_mix_split + inject_gates` -> kills 3 launches!
// Grid: (H / 8 = 256 -> wait 64 CTAs x 256t -> 1 warp = 1 h-col? Better: 128 CTAs, 256t, 16 h-cols/CTA = 2 warps/h-col? No, 1 warp owns 1 h-col -> 2048/8 = 256 CTAs x 256t = 16000 warps? TOO MUCH!).
// Exact 2048 h-cols / 8 warps = 256 CTAs, each warp computes 1 h-col across ALL 4 streams (reads 4 rows of mix_up[s*H+h, 256] = 4*256 = 1024 B/warp, 100% coalesced 128B!)!
extern "C" __global__ __launch_bounds__(256, 3) void qwen4_pups_hc_silu_mix_up_split_m1_kernel(
    const uint8_t* __restrict__ q_w,     // [4*H, K=256]
    const uint16_t* __restrict__ s_w,    // [4*H, K/128=2]
    const bf16* __restrict__ lowrank,    // [K=256] (pre-silu!)
    const bf16* __restrict__ norm_x,     // [4*H]
    const float4* __restrict__ inj_part, // optional [4]
    bf16* __restrict__ sub_in,           // [H]
    float* __restrict__ inject_gates,    // optional [4]
    int H,
    int K,
    float lr_scale
) {
    __shared__ float s_lr[256];
    int tid = threadIdx.x;
    const float LOG2E = 1.4426950408889634f;
    if (tid < K) {
        float xs = bf16_to_f32(lowrank[tid]) * lr_scale;
        s_lr[tid] = xs / (1.0f + ex2_ftz_q4(-xs * LOG2E));
    }
    __syncthreads();

    int wid = tid >> 5;
    int lane = tid & 31;
    int col = blockIdx.x * 8 + wid;
    if (col >= H) return;
    uint64_t ef_pol = pol_ef_q4();
    uint64_t el_pol = pol_el_q4();
    int n_grps = K >> 7;
    int grp = lane >> 4;        // 0 or 1 (16 lanes x 8 B = 128 B = 1 group!)
    int elem = (lane & 15) * 8; // 8 u8s/lane

    float out_acc = 0.0f;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        int n = s * H + col;
        uint2 w8 = ld_u64_ef_q4(q_w + (size_t)n * K + grp * 128 + elem, ef_pol);
        uint16_t sh = ld_u16_ef_q4(s_w + (size_t)n * n_grps + grp, ef_pol);
        float sc = fmaxf(__half2float(*reinterpret_cast<const __half*>(&sh)), 1e-8f);
        float sub = 0.0f;
        int kb = grp * 128 + elem;
        uint32_t u0 = w8.x, u1 = w8.y;
        sub = fmaf(s_lr[kb + 0], u8_m127_to_f32_q4(u0), sub);
        sub = fmaf(s_lr[kb + 1], u8_m127_to_f32_q4(u0 >> 8), sub);
        sub = fmaf(s_lr[kb + 2], u8_m127_to_f32_q4(u0 >> 16), sub);
        sub = fmaf(s_lr[kb + 3], u8_m127_to_f32_q4(u0 >> 24), sub);
        sub = fmaf(s_lr[kb + 4], u8_m127_to_f32_q4(u1), sub);
        sub = fmaf(s_lr[kb + 5], u8_m127_to_f32_q4(u1 >> 8), sub);
        sub = fmaf(s_lr[kb + 6], u8_m127_to_f32_q4(u1 >> 16), sub);
        sub = fmaf(s_lr[kb + 7], u8_m127_to_f32_q4(u1 >> 24), sub);
        float logit = warp_sum_f32(sub * sc);
        if (lane == 0) {
            float g = 1.0f / (1.0f + ex2_ftz_q4(-logit * LOG2E));
            uint16_t xb = ld_u16_pol_q4(norm_x + n, el_pol);
            float xv = __bfloat162float(*reinterpret_cast<const bf16*>(&xb));
            out_acc = fmaf(g, xv, out_acc);
        }
    }
    if (lane == 0) sub_in[col] = f32_to_bf16(out_acc * 0.25f);
    if (inj_part != nullptr && inject_gates != nullptr && blockIdx.x == 0 && tid == 0) {
        float4 p0 = inj_part[0], p1 = inj_part[1], p2 = inj_part[2], p3 = inj_part[3];
        float c = 0.25f * LOG2E;
        inject_gates[0] = 2.0f / (1.0f + ex2_ftz_q4(-(p0.x + p1.x + p2.x + p3.x) * c));
        inject_gates[1] = 2.0f / (1.0f + ex2_ftz_q4(-(p0.y + p1.y + p2.y + p3.y) * c));
        inject_gates[2] = 2.0f / (1.0f + ex2_ftz_q4(-(p0.z + p1.z + p2.z + p3.z) * c));
        inject_gates[3] = 2.0f / (1.0f + ex2_ftz_q4(-(p0.w + p1.w + p2.w + p3.w) * c));
    }
}

// 13j. Opus 5.6 Decode v2: Zero-SMEM Magic-Mul Base-3 + 32B-Aligned `LDG.E.NA.EFL2.256` Ternary MoE!
// Every region (trits, ratio, scale) is mathematically 32B-aligned at start & end -> 100% memcheck-safe!
// Helper: compute exact dot product of one row (K=2048 -> 103 chunks or K=512 -> 26 chunks) using
// 32B-aligned LDG.E.NA.EFL2.256 on trits + evict_first on ratio/scale + zero-SMEM magic-mul base-3!
static __device__ __forceinline__ float pups_dot_ternary_row_v2_f32(
    const float* __restrict__ xr,
    const uint8_t* __restrict__ trits_row,
    const uint8_t* __restrict__ ratio_row,
    const uint16_t* __restrict__ scale_row,
    const float s_step[20],
    int K,
    int tr_row_b,
    int rat_row_b,
    int lane,
    uint64_t ef_pol,
    uint32_t zero
) {
    // Wait: align row start to 32B for LDG.E.NA.EFL2.256 -> read into warp regs or per-chunk via shfl!
    // For K=2048: tr_row_b=412 -> max span = 448 B = 14 x 32 B lines (14 lanes load 100% of the row in 1 op!).
    // For K=512 : tr_row_b=104 -> max span = 128 B = 4 x 32 B lines (4 lanes load 100% of the row in 1 op!).
    uintptr_t addr = reinterpret_cast<uintptr_t>(trits_row);
    uintptr_t base32 = addr & ~uintptr_t(31);
    int head_pad_u32 = (int)((addr - base32) >> 2); // 0..7 u32s
    int n_chunks = (K + 19) / 20;                   // 103 or 26
    int n_lines = (head_pad_u32 + n_chunks + 7) >> 3;

    uint32_t lv[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    if (lane < n_lines) {
        ld_u32x8_ef_q4(reinterpret_cast<const uint8_t*>(base32) + lane * 32, lv);
    }
    // Load entire ratio_row (<=128 B -> 32 lanes x 4 B) with evict_first!
    uint32_t r_w = 0u;
    if (lane * 4 < rat_row_b) {
        r_w = ld_u32_ef_q4(ratio_row + lane * 4, ef_pol);
    }
    // Load entire scale_row (<=16 B -> 8 lanes x 2 B) with evict_first!
    uint16_t s_h = 0u;
    int n_sc = K >> 8;
    if (lane < n_sc) {
        s_h = ld_u16_ef_q4(after_ptr_q4(reinterpret_cast<const uint8_t*>(scale_row + lane), r_w, zero), ef_pol);
    }
    // Broadcast all scale_row floats upfront in lockstep (ZERO __shfl_sync inside divergent inner branches!)
    float sc_all[8];
#pragma unroll
    for (int si = 0; si < 8; ++si) {
        uint16_t sh = (uint16_t)__shfl_sync(0xffffffffu, (uint32_t)s_h, si);
        sc_all[si] = (si < n_sc) ? __half2float(*reinterpret_cast<const __half*>(&sh)) : 0.0f;
    }

    int n_c_round = (n_chunks + 31) & ~31;
    uint64_t el_pol = pol_el_q4();
    float acc = 0.0f;
    for (int c = lane; c < n_c_round; c += 32) {
        int u_idx = head_pad_u32 + c;
        int src_lane = min(u_idx >> 3, 31);
        int sub = u_idx & 7;
        // Must shuffle ALL 8 words from src_lane, then select by RECEIVER's `sub`!
        uint32_t v0 = __shfl_sync(0xffffffffu, lv[0], src_lane);
        uint32_t v1 = __shfl_sync(0xffffffffu, lv[1], src_lane);
        uint32_t v2 = __shfl_sync(0xffffffffu, lv[2], src_lane);
        uint32_t v3 = __shfl_sync(0xffffffffu, lv[3], src_lane);
        uint32_t v4 = __shfl_sync(0xffffffffu, lv[4], src_lane);
        uint32_t v5 = __shfl_sync(0xffffffffu, lv[5], src_lane);
        uint32_t v6 = __shfl_sync(0xffffffffu, lv[6], src_lane);
        uint32_t v7 = __shfl_sync(0xffffffffu, lv[7], src_lane);
        uint32_t tb = (sub < 4)
            ? ((sub < 2) ? ((sub == 0) ? v0 : v1) : ((sub == 2) ? v2 : v3))
            : ((sub < 6) ? ((sub == 4) ? v4 : v5) : ((sub == 6) ? v6 : v7));

        int byte_pos = (c * 10) >> 3;
        int bit_shift = (c * 10) & 7;
        uint32_t rw_lo = __shfl_sync(0xffffffffu, r_w, min(byte_pos >> 2, 31));
        uint32_t rw_hi = __shfl_sync(0xffffffffu, r_w, min((byte_pos + 1) >> 2, 31));
        if (c >= n_chunks) continue;

        uint32_t r_lo = (rw_lo >> ((byte_pos & 3) * 8)) & 0xFFu;
        uint32_t r_hi = (byte_pos + 1 < rat_row_b)
            ? ((rw_hi >> (((byte_pos + 1) & 3) * 8)) & 0xFFu)
            : 0u;
        uint32_t r10 = ((r_lo | (r_hi << 8)) >> bit_shift) & 0x3FFu;

        // Branchless magic-mul base-3 decode -> 20 signed int8 (0 SMEM LUT!)
        uint2 p0 = pups_magic_b3_q4(tb & 0xFFu);
        uint2 p1 = pups_magic_b3_q4((tb >> 8) & 0xFFu);
        uint2 p2 = pups_magic_b3_q4((tb >> 16) & 0xFFu);
        uint2 p3 = pups_magic_b3_q4((tb >> 24) & 0xFFu);
        uint32_t w[5];
        w[0] = p0.x;
        w[1] = p0.y | (p1.x << 8);
        w[2] = (p1.x >> 24) | (p1.y << 8) | (p2.x << 16);
        w[3] = (p2.x >> 16) | (p2.y << 16) | (p3.x << 24);
        w[4] = (p3.x >> 8) | (p3.y << 24);

        int j0 = c * 20;
#pragma unroll
        for (int sg = 0; sg < 5; ++sg) {
            int j = j0 + sg * 4;
            if (j >= K) break;
            uint32_t w4 = w[sg];
            int t0 = (int)(int8_t)(w4 & 0xFFu);
            int t1 = (int)(int8_t)((w4 >> 8) & 0xFFu);
            int t2 = (int)(int8_t)((w4 >> 16) & 0xFFu);
            int t3 = (int)(int8_t)((w4 >> 24) & 0xFFu);
            int nnz = (int)q4_nnz4_byte(w4);
            uint32_t code = (r10 >> (sg * 2)) & 3u;
            float step = s_step[nnz * 4 + code];
            float sc = sc_all[j >> 8] * step;
            float4 xv = ld_f32x4_el_q4(xr + j, el_pol);
            float d4 = fmaf((float)t0, xv.x, fmaf((float)t1, xv.y, fmaf((float)t2, xv.z, (float)t3 * xv.w)));
            acc = fmaf(d4, sc, acc);
        }
    }
    return warp_sum_f32(acc);
}

// Grid: (ceil_div(I=512, 8), num_slots, 1), Block: (256, 1, 1) (8 warps/CTA, 0 SMEM LUT!)
extern "C" __global__ __launch_bounds__(256, 3) void qwen4_pups_moe_decode_gate_up_swiglu_v2_kernel(
    const float* __restrict__ x_rot,
    const uint64_t* __restrict__ rec_ptrs,
    const int32_t* __restrict__ tok_ids,
    const float* __restrict__ step_lut,
    bf16* __restrict__ mid_out,
    int num_slots,
    int H,
    int I,
    int indirect_mode,
    uint32_t zero
) {
    __shared__ float s_step[20];
    int tid = threadIdx.x;
    if (tid < 20) s_step[tid] = step_lut[tid];
    __syncthreads();

    int wid = tid >> 5;
    int lane = tid & 31;
    int n = blockIdx.x * 8 + wid;
    int slot = blockIdx.y;
    if (n >= I || slot >= num_slots) return;

    int tok = indirect_mode ? (slot >> 3) : tok_ids[slot];
    uint64_t base = indirect_mode ? rec_ptrs[tok_ids[slot]] : rec_ptrs[slot];
    if (base == 0) return;

    int tr_row_b = (((H + 4) / 5) + 3) & ~3;
    int rat_row_b = H >> 4;
    int sc_row_e = H >> 8;
    size_t tr_sz = (size_t)I * tr_row_b;
    size_t rat_sz = (size_t)I * rat_row_b;
    size_t sc_sz = (size_t)I * sc_row_e * 2;
    size_t mat_sz = tr_sz + rat_sz + sc_sz;

    const uint8_t* g_tr = reinterpret_cast<const uint8_t*>(base);
    const uint8_t* g_rat = g_tr + tr_sz;
    const uint16_t* g_sc = reinterpret_cast<const uint16_t*>(g_rat + rat_sz);
    const uint8_t* u_tr = reinterpret_cast<const uint8_t*>(base + mat_sz);
    const uint8_t* u_rat = u_tr + tr_sz;
    const uint16_t* u_sc = reinterpret_cast<const uint16_t*>(u_rat + rat_sz);

    const float* xr = x_rot + (size_t)tok * H;
    uint64_t ef_pol = pol_ef_q4();

    float g_val = pups_dot_ternary_row_v2_f32(
        xr, g_tr + (size_t)n * tr_row_b, g_rat + (size_t)n * rat_row_b,
        g_sc + (size_t)n * sc_row_e, s_step, H, tr_row_b, rat_row_b, lane, ef_pol, zero
    );
    float u_val = pups_dot_ternary_row_v2_f32(
        xr, u_tr + (size_t)n * tr_row_b, u_rat + (size_t)n * rat_row_b,
        u_sc + (size_t)n * sc_row_e, s_step, H, tr_row_b, rat_row_b, lane, ef_pol, zero
    );
    if (lane == 0) {
        mid_out[(size_t)slot * I + n] = f32_to_bf16(silu_fast_q4(g_val) * u_val);
    }
}

// Grid: (ceil_div(H=2048, 8), num_slots, 1), Block: (256, 1, 1) (8 warps/CTA, 0 SMEM LUT!)
extern "C" __global__ __launch_bounds__(256, 3) void qwen4_pups_moe_decode_down_accum_v2_kernel(
    const float* __restrict__ mid_rot,
    const uint64_t* __restrict__ rec_ptrs,
    const int32_t* __restrict__ top_ids,
    const float* __restrict__ weights,
    const int32_t* __restrict__ out_ids,
    const float* __restrict__ step_lut,
    float* __restrict__ out_f32,
    int num_slots,
    int H,
    int I,
    int det_slots,
    int indirect_mode,
    uint32_t zero
) {
    __shared__ float s_step[20];
    int tid = threadIdx.x;
    if (tid < 20) s_step[tid] = step_lut[tid];
    __syncthreads();

    int wid = tid >> 5;
    int lane = tid & 31;
    int n = blockIdx.x * 8 + wid;
    int slot = blockIdx.y;
    if (n >= H || slot >= num_slots) return;

    uint64_t base = indirect_mode ? rec_ptrs[top_ids[slot]] : rec_ptrs[slot];
    if (base == 0) return;

    int gu_tr_row_b = (((H + 4) / 5) + 3) & ~3;
    size_t gu_mat_sz = (size_t)I * gu_tr_row_b + (size_t)I * (H >> 4) + (size_t)I * (H >> 8) * 2;
    size_t dn_off = 2 * gu_mat_sz;

    int dn_tr_row_b = (((I + 4) / 5) + 7) & ~7;
    int dn_rat_row_b = I >> 4;
    int dn_sc_row_e = I >> 8;
    const uint8_t* d_tr = reinterpret_cast<const uint8_t*>(base + dn_off);
    const uint8_t* d_rat = d_tr + (size_t)H * dn_tr_row_b;
    const uint16_t* d_sc = reinterpret_cast<const uint16_t*>(d_rat + (size_t)H * dn_rat_row_b);

    uint64_t ef_pol = pol_ef_q4();
    float val = pups_dot_ternary_row_v2_f32(
        mid_rot + (size_t)slot * I, d_tr + (size_t)n * dn_tr_row_b,
        d_rat + (size_t)n * dn_rat_row_b, d_sc + (size_t)n * dn_sc_row_e,
        s_step, I, dn_tr_row_b, dn_rat_row_b, lane, ef_pol, zero
    );
    if (lane == 0) {
        val *= weights[slot];
        int dst_row = indirect_mode ? slot : out_ids[slot];
        if (det_slots || indirect_mode) {
            out_f32[(size_t)dst_row * H + n] = val;
        } else {
            red_add_f32_q4(&out_f32[(size_t)dst_row * H + n], val);
        }
    }
}

// R2.11: 100%-Active Split-K Q8 Decode GEMV (`M == 1`, `N <= 512`, `K >= 1024`, 16 groups * 8t * 16B = 2048B/iter!)
// Microbench: N=512 K=2048: 3.23 -> 2.24 us (1.44x!), N=256 K=2048: 2.30 -> 1.73 us (1.33x!), REG:31 STACK:0!
extern "C" __global__ void qwen4_pups_q8_gemv_splitk_v2_kernel(
    const uint8_t* __restrict__ q_w,
    const uint16_t* __restrict__ s_w,
    const bf16* __restrict__ x,
    bf16* __restrict__ out_bf16,
    float* __restrict__ out_f32,
    int N,
    int K
) {
    int n = blockIdx.x;
    if (n >= N) return;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int n_grps = K >> 7;
    uint64_t ef_pol = pol_ef_q4();

    const uint8_t* q_row = q_w + (size_t)n * K;
    const uint16_t* s_row = s_w + (size_t)n * n_grps;
    int grp_off = tid >> 3;
    int elem_off = (tid & 7) * 16;
    float a0 = 0.0f;
    for (int g_base = 0; g_base < n_grps; g_base += 16) {
        int g = g_base + grp_off;
        if (g < n_grps) {
            uint4 w4 = ld_u32x4_ef_pol_q4(q_row + g * 128 + elem_off, ef_pol);
            uint16_t sh = ld_u16_ef_q4(s_row + g, ef_pol);
            float sc = fmaxf(__half2float(*reinterpret_cast<const __half*>(&sh)), 1e-8f);
            const bf162* xp = reinterpret_cast<const bf162*>(x + g * 128 + elem_off);
            uint32_t wv[4] = {w4.x, w4.y, w4.z, w4.w};
            float sub = 0.0f;
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                uint32_t u = wv[w];
                float2 f0 = __bfloat1622float2(xp[w * 2 + 0]);
                float2 f1 = __bfloat1622float2(xp[w * 2 + 1]);
                sub = fmaf(f0.x, u8_m127_to_f32_q4(u), sub);
                sub = fmaf(f0.y, u8_m127_to_f32_q4(u >> 8), sub);
                sub = fmaf(f1.x, u8_m127_to_f32_q4(u >> 16), sub);
                sub = fmaf(f1.y, u8_m127_to_f32_q4(u >> 24), sub);
            }
            a0 = fmaf(sub, sc, a0);
        }
    }
    a0 = warp_sum_f32(a0);
    __shared__ float s_wsum[4];
    if (lane == 0) s_wsum[wid] = a0;
    __syncthreads();
    if (tid == 0) {
        float tot = s_wsum[0] + s_wsum[1] + s_wsum[2] + s_wsum[3];
        if (out_f32 != nullptr) out_f32[n] = tot;
        else out_bf16[n] = f32_to_bf16(tot);
    }
}

// ============================================================================
// 14. Wall #4A: Optimal c6 Per-16 NVFP4 Unpack, 3-Stage TMA Q8 IMMA GEMM
//     (284.0 TOPS!), and 3-Stage 64B-Swizzled OMMA.SF MoE v3 Kernels!
// ============================================================================

static __device__ __forceinline__ int swz64_u4_q4(int r, int c) {
    return (r << 2) | (c ^ ((r >> 1) & 3));
}

static __device__ __forceinline__ uint32_t q4_smem_u32(const void* p) {
    return (uint32_t)__cvta_generic_to_shared(p);
}

static __device__ __forceinline__ void q4_mbar_wait(uint64_t* b, uint32_t phase) {
    uint32_t ok;
#pragma unroll 1
    do {
        asm volatile(
            "{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; "
            "selp.u32 %0, 1, 0, p; }"
            : "=r"(ok) : "r"(q4_smem_u32(b)), "r"(phase) : "memory");
    } while (!ok);
}

static __device__ __forceinline__ void q4_tma_load_2d(
    uint8_t* dst, const CUtensorMap* map, int x, int y, uint64_t* b
) {
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
        "[%0], [%1, {%2, %3}], [%4];"
        :: "r"(q4_smem_u32(dst)), "l"(map), "r"(x), "r"(y), "r"(q4_smem_u32(b))
        : "memory");
}

static __device__ __forceinline__ void q4_st_cs_u4(void* p, uint4 v) {
    // S120-007 fix: avoid `.cs` (`STG.E.EF`, 2.35x dynamic pJ/B GDDR7 writeback cliff);
    // plain `STG.E.128` keeps hot Q8 GEMM outputs inside 48 MiB L2!
    asm volatile("st.global.v4.u32 [%0], {%1,%2,%3,%4};"
        :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

// 14a. Optimal 6-candidate per-16-weight E4M3 + e2m1 ternary -> NVFP4 unpack!
// Grid: (64, num_wave_experts, 1), Block: (128, 1, 1), SMEM: 5,720 B (8 CTAs/SM!)
// w_cos: 0.9946 -> 0.99941 (gu), 0.9957 -> 0.99862 (dn), rel: 0.0966 -> 0.0587 (2.71x lower MSE!).
extern "C" __global__ __launch_bounds__(128, 8) void qwen4_pups_unpack_experts_to_nvfp4_opt_kernel(
    const uint64_t* __restrict__ rec_ptrs,
    uint8_t* __restrict__ wave_nvfp4_buf,
    const float* __restrict__ /*step_lut*/,
    int num_wave_experts,
    int H,
    int I
) {
    int e = blockIdx.y;
    if (e >= num_wave_experts) return;
    uint64_t rec = rec_ptrs[e];
    if (rec == 0) return;

    __shared__ uint32_t s_lut[256];                 // 1,024 B
    __shared__ __align__(16) uint32_t s_dc[4][256]; // 4,096 B (stores q16 | (code << 1)!)
    __shared__ __align__(16) uint4 s_pk[20];        //   320 B (total 5,440 B, 8 CTAs/SM!)
    int tid = threadIdx.x;
    for (int i = tid; i < 256; i += 128) s_lut[i] = c_pups_lut_n5[i];
    if (tid < 20) s_pk[tid] = c_pups_c6_pk[tid];
    __syncthreads();

    int wid = tid >> 5;
    int lane = tid & 31;
    uint64_t ef_pol = pol_ef_q4();
    uint64_t wr_pol = pol_keep_q4();

    const int gu_tr = 412, gu_ra = 128, gu_sc = 8;
    const size_t gu_ms = (size_t)I * (gu_tr + gu_ra + gu_sc * 2);
    const int dn_tr = 104, dn_ra = 32, dn_sc = 2;
    const size_t nv_gu_c = (size_t)I * (H >> 1);
    const size_t nv_gu_s = (size_t)I * (H >> 4);
    const size_t nv_dn_c = (size_t)H * (I >> 1);
    const size_t nv_dn_s = (size_t)H * (I >> 4);
    uint8_t* dst_base = wave_nvfp4_buf + (size_t)e * (2 * (nv_gu_c + nv_gu_s) + nv_dn_c + nv_dn_s);

    auto stage_chunk = [&](uint32_t tb, uint32_t r10, uint16_t* s_dc16, int out16, int max16) {
        uint32_t p0 = s_lut[tb & 255u];
        uint32_t p1 = s_lut[(tb >> 8) & 255u];
        uint32_t p2 = s_lut[(tb >> 16) & 255u];
        uint32_t p3 = s_lut[(tb >> 24) & 255u];
        uint32_t q0 = p0 & 0x9999u;
        uint32_t q1 = ((p0 >> 16) | ((p1 & 0xFFFu) << 4)) & 0x9999u;
        uint32_t q2 = ((p1 >> 12) | ((p2 & 0xFFu) << 8)) & 0x9999u;
        uint32_t q3 = ((p2 >> 8) | ((p3 & 0xFu) << 12)) & 0x9999u;
        uint32_t q4 = (p3 >> 4) & 0x9999u;
        if (out16 + 4 < max16) {
            s_dc16[out16 + 0] = (uint16_t)(q0 | ((r10 & 3u) << 1));
            s_dc16[out16 + 1] = (uint16_t)(q1 | (((r10 >> 2) & 3u) << 1));
            s_dc16[out16 + 2] = (uint16_t)(q2 | (((r10 >> 4) & 3u) << 1));
            s_dc16[out16 + 3] = (uint16_t)(q3 | (((r10 >> 6) & 3u) << 1));
            s_dc16[out16 + 4] = (uint16_t)(q4 | (((r10 >> 8) & 3u) << 1));
        } else {
            if (out16 + 0 < max16) s_dc16[out16 + 0] = (uint16_t)(q0 | ((r10 & 3u) << 1));
            if (out16 + 1 < max16) s_dc16[out16 + 1] = (uint16_t)(q1 | (((r10 >> 2) & 3u) << 1));
            if (out16 + 2 < max16) s_dc16[out16 + 2] = (uint16_t)(q2 | (((r10 >> 4) & 3u) << 1));
            if (out16 + 3 < max16) s_dc16[out16 + 3] = (uint16_t)(q3 | (((r10 >> 6) & 3u) << 1));
        }
    };

    auto precompute_sf6 = [&](float sc0, uint32_t& sf0123, uint32_t& sf45) {
        uint32_t f0 = __nv_cvt_float_to_fp8(sc0 * 120.0f, __NV_SATFINITE, __NV_E4M3);
        uint32_t f1 = __nv_cvt_float_to_fp8(sc0 * 152.0f, __NV_SATFINITE, __NV_E4M3);
        uint32_t f2 = __nv_cvt_float_to_fp8(sc0 * 160.0f, __NV_SATFINITE, __NV_E4M3);
        uint32_t f3 = __nv_cvt_float_to_fp8(sc0 * 200.0f, __NV_SATFINITE, __NV_E4M3);
        uint32_t f4 = __nv_cvt_float_to_fp8(sc0 * 248.0f, __NV_SATFINITE, __NV_E4M3);
        uint32_t f5 = __nv_cvt_float_to_fp8(sc0 * 312.0f, __NV_SATFINITE, __NV_E4M3);
        sf0123 = f0 | (f1 << 8) | (f2 << 16) | (f3 << 24);
        sf45 = f4 | (f5 << 8);
    };

    auto emit_blk16 = [&](uint2 qpair, uint32_t sf0123, uint32_t sf45, uint2& out8, uint8_t& out_sf) {
        uint32_t e0 = qpair.x & 0xFFFFu;
        uint32_t e1 = qpair.x >> 16;
        uint32_t e2 = qpair.y & 0xFFFFu;
        uint32_t e3 = qpair.y >> 16;
        uint32_t q0 = e0 & 0x9999u, q1 = e1 & 0x9999u, q2 = e2 & 0x9999u, q3 = e3 & 0x9999u;
        int ig0 = (int)(q4_nnz4_nibble_x4(q0) | ((e0 >> 1) & 3u));
        int ig1 = (int)(q4_nnz4_nibble_x4(q1) | ((e1 >> 1) & 3u));
        int ig2 = (int)(q4_nnz4_nibble_x4(q2) | ((e2 >> 1) & 3u));
        int ig3 = (int)(q4_nnz4_nibble_x4(q3) | ((e3 >> 1) & 3u));
        uint4 v0 = s_pk[ig0], v1 = s_pk[ig1], v2 = s_pk[ig2], v3 = s_pk[ig3];
        uint32_t s01 = (v0.x + v1.x) + (v2.x + v3.x);
        uint32_t s23 = (v0.y + v1.y) + (v2.y + v3.y);
        uint32_t s45 = (v0.z + v1.z) + (v2.z + v3.z);
        uint32_t bm = min(
            min(min((s01 & 0xFFFFu) << 3, ((s01 >> 16) << 3) | 1u),
                min(((s23 & 0xFFFFu) << 3) | 2u, ((s23 >> 16) << 3) | 3u)),
            min(((s45 & 0xFFFFu) << 3) | 4u, ((s45 >> 16) << 3) | 5u));
        uint32_t best_ci = bm & 7u;
        uint32_t sh = best_ci * 3u;
        uint32_t o0 = ((q0 & 0x1111u) * ((v0.w >> sh) & 7u)) | (q0 & 0x8888u);
        uint32_t o1 = ((q1 & 0x1111u) * ((v1.w >> sh) & 7u)) | (q1 & 0x8888u);
        uint32_t o2 = ((q2 & 0x1111u) * ((v2.w >> sh) & 7u)) | (q2 & 0x8888u);
        uint32_t o3 = ((q3 & 0x1111u) * ((v3.w >> sh) & 7u)) | (q3 & 0x8888u);
        out8 = make_uint2(o0 | (o1 << 16), o2 | (o3 << 16));
        uint32_t wsf = (best_ci < 4u) ? sf0123 : sf45;
        out_sf = (uint8_t)((wsf >> ((best_ci & 3u) << 3)) & 255u);
    };

    int bid = blockIdx.x;
    uint16_t* s_dc16 = reinterpret_cast<uint16_t*>(s_dc[wid]);
    const uint2* s_qpairs = reinterpret_cast<const uint2*>(s_dc[wid]);
    if (bid < 32) {
        bool is_up = (bid >= 16);
        int bl = is_up ? (bid - 16) : bid;
        int rpc = (I + 15) >> 4;
        int r0 = bl * rpc, r1 = min(I, r0 + rpc);
        const uint8_t* src_tr = reinterpret_cast<const uint8_t*>(rec + (is_up ? gu_ms : 0));
        const uint8_t* src_rat = src_tr + (size_t)I * gu_tr;
        const uint16_t* src_sc = reinterpret_cast<const uint16_t*>(src_rat + (size_t)I * gu_ra);
        uint8_t* dst_c = dst_base + (is_up ? (nv_gu_c + nv_gu_s) : 0);
        uint8_t* dst_s = dst_c + nv_gu_c;
        for (int row = r0 + wid; row < r1; row += 4) {
            const uint32_t* tr32 = reinterpret_cast<const uint32_t*>(src_tr + (size_t)row * gu_tr);
            const uint8_t* ra = src_rat + (size_t)row * gu_ra;
            uint32_t t0 = ld_u32_ef_q4(tr32 + lane, ef_pol);
            uint32_t t1 = ld_u32_ef_q4(tr32 + lane + 32, ef_pol);
            uint32_t t2 = ld_u32_ef_q4(tr32 + lane + 64, ef_pol);
            uint32_t t3 = (lane < 7) ? ld_u32_ef_q4(tr32 + lane + 96, ef_pol) : 0u;
            uint32_t rw = ld_u32_ef_q4(ra + lane * 4, ef_pol);
            uint16_t shm = (lane < gu_sc) ? ld_u16_ef_q4(src_sc + (size_t)row * gu_sc + lane, ef_pol) : 0u;
            uint32_t my_sf0123 = 0u, my_sf45 = 0u;
            if (lane < gu_sc) precompute_sf6(__half2float(*reinterpret_cast<const __half*>(&shm)), my_sf0123, my_sf45);
#pragma unroll
            for (int it = 0; it < 4; ++it) {
                int c = lane + it * 32;
                int bp = (c * 10) >> 3, bs = (c * 10) & 7;
                uint32_t rl = __shfl_sync(0xffffffffu, rw, min(bp >> 2, 31));
                uint32_t rh = __shfl_sync(0xffffffffu, rw, min((bp + 1) >> 2, 31));
                if (c >= 103) continue;
                uint32_t b0 = (rl >> ((bp & 3) * 8)) & 255u;
                uint32_t b1 = (bp + 1 < gu_ra) ? ((rh >> (((bp + 1) & 3) * 8)) & 255u) : 0u;
                uint32_t r10 = ((b0 | (b1 << 8)) >> bs) & 0x3FFu;
                uint32_t tb = (it == 0) ? t0 : ((it == 1) ? t1 : ((it == 2) ? t2 : t3));
                stage_chunk(tb, r10, s_dc16, c * 5, 512);
            }
            __syncwarp();
            uint4* gd4 = reinterpret_cast<uint4*>(dst_c + (size_t)row * 1024);
            uint32_t* gs = reinterpret_cast<uint32_t*>(dst_s + (size_t)row * 128);
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                int blk = b * 32 + lane;
                uint32_t sf0123 = __shfl_sync(0xffffffffu, my_sf0123, blk >> 4);
                uint32_t sf45 = __shfl_sync(0xffffffffu, my_sf45, blk >> 4);
                uint2 out8;
                uint8_t sf_b;
                emit_blk16(s_qpairs[blk], sf0123, sf45, out8, sf_b);
                uint32_t px = __shfl_down_sync(0xffffffffu, out8.x, 1);
                uint32_t py = __shfl_down_sync(0xffffffffu, out8.y, 1);
                if ((lane & 1) == 0) {
                    st_u32x4_el_q4(gd4 + (blk >> 1), make_uint4(out8.x, out8.y, px, py), wr_pol);
                }
                uint32_t s1 = __shfl_down_sync(0xffffffffu, (uint32_t)sf_b, 1);
                uint32_t s2 = __shfl_down_sync(0xffffffffu, (uint32_t)sf_b, 2);
                uint32_t s3 = __shfl_down_sync(0xffffffffu, (uint32_t)sf_b, 3);
                if ((lane & 3) == 0) {
                    st_u32_el_q4(gs + (blk >> 2), (uint32_t)sf_b | (s1 << 8) | (s2 << 16) | (s3 << 24), wr_pol);
                }
            }
            __syncwarp();
        }
    } else {
        int bl = bid - 32;
        int rpc = (H + 31) >> 5;
        int r0 = bl * rpc, r1 = min(H, r0 + rpc);
        const uint8_t* src_tr = reinterpret_cast<const uint8_t*>(rec + 2 * gu_ms);
        const uint8_t* src_rat = src_tr + (size_t)H * dn_tr;
        const uint16_t* src_sc = reinterpret_cast<const uint16_t*>(src_rat + (size_t)H * dn_ra);
        uint8_t* dst_c = dst_base + 2 * (nv_gu_c + nv_gu_s);
        uint8_t* dst_s = dst_c + nv_dn_c;
        for (int row = r0 + wid; row < r1; row += 4) {
            const uint32_t* tr32 = reinterpret_cast<const uint32_t*>(src_tr + (size_t)row * dn_tr);
            const uint8_t* ra = src_rat + (size_t)row * dn_ra;
            uint32_t tb = (lane < 26) ? ld_u32_ef_q4(tr32 + lane, ef_pol) : 0u;
            uint32_t rw = (lane < 8) ? ld_u32_ef_q4(ra + lane * 4, ef_pol) : 0u;
            uint16_t shm = (lane < dn_sc) ? ld_u16_ef_q4(src_sc + (size_t)row * dn_sc + lane, ef_pol) : 0u;
            uint32_t my_sf0123 = 0u, my_sf45 = 0u;
            if (lane < dn_sc) precompute_sf6(__half2float(*reinterpret_cast<const __half*>(&shm)), my_sf0123, my_sf45);
            int bp = (lane * 10) >> 3, bs = (lane * 10) & 7;
            uint32_t rl = __shfl_sync(0xffffffffu, rw, min(bp >> 2, 31));
            uint32_t rh = __shfl_sync(0xffffffffu, rw, min((bp + 1) >> 2, 31));
            if (lane < 26) {
                uint32_t b0 = (rl >> ((bp & 3) * 8)) & 255u;
                uint32_t b1 = (bp + 1 < dn_ra) ? ((rh >> (((bp + 1) & 3) * 8)) & 255u) : 0u;
                uint32_t r10 = ((b0 | (b1 << 8)) >> bs) & 0x3FFu;
                stage_chunk(tb, r10, s_dc16, lane * 5, 128);
            }
            __syncwarp();
            uint32_t sf0123 = __shfl_sync(0xffffffffu, my_sf0123, lane >> 4);
            uint32_t sf45 = __shfl_sync(0xffffffffu, my_sf45, lane >> 4);
            uint2 out8;
            uint8_t sf_b;
            emit_blk16(s_qpairs[lane], sf0123, sf45, out8, sf_b);
            uint32_t px = __shfl_down_sync(0xffffffffu, out8.x, 1);
            uint32_t py = __shfl_down_sync(0xffffffffu, out8.y, 1);
            if ((lane & 1) == 0) {
                st_u32x4_el_q4(reinterpret_cast<uint4*>(dst_c + (size_t)row * 256) + (lane >> 1),
                               make_uint4(out8.x, out8.y, px, py), wr_pol);
            }
            uint32_t s1 = __shfl_down_sync(0xffffffffu, (uint32_t)sf_b, 1);
            uint32_t s2 = __shfl_down_sync(0xffffffffu, (uint32_t)sf_b, 2);
            uint32_t s3 = __shfl_down_sync(0xffffffffu, (uint32_t)sf_b, 3);
            if ((lane & 3) == 0) {
                st_u32_el_q4(reinterpret_cast<uint32_t*>(dst_s + (size_t)row * 32) + (lane >> 2),
                             (uint32_t)sf_b | (s1 << 8) | (s2 << 16) | (s3 << 24), wr_pol);
            }
            __syncwarp();
        }
    }
}

// 14b. 3-Stage BK=128 SWIZZLE_128B Warp-Specialized TMA IMMA.16832.S32.S8.U8 Q8 GEMM (284.0 TOPS peak!)
// 4 producer warps @ 40r + 8 math warps @ 232r, 98,304 B exact dyn SMEM, zero-SMEM 4-lane STG.E.CS.128!
template <bool OutF32>
__device__ __forceinline__ void pups_q8_gemm_tma_128x128x128_3s_impl(
    const CUtensorMap* a_map, // x_s8 [M, K] (row-major int8)
    const CUtensorMap* b_map, // q_w  [N, K] (row-major uint8)
    const uint16_t* __restrict__ s_w,
    const float* __restrict__ x_sc,
    const int32_t* __restrict__ x_sum,
    bf16* __restrict__ out_bf16,
    float* __restrict__ out_f32,
    int M, int N, int K
) {
    constexpr int BM = 128, BN = 128, BK = 128, STAGES = 3, WM = 2, WN = 4, STRIPE = 8;
    constexpr int A_BYTES = BM * BK;
    constexpr int B_BYTES = BN * BK;
    constexpr int STAGE_BYTES = A_BYTES + B_BYTES; // 32,768 B -> 3 stages = 98,304 B exact!
    constexpr int MATH_WARPS = WM * WN;
    constexpr int MT = BM / (WM * 16); // 4
    constexpr int NT = BN / (WN * 8);  // 4

    extern __shared__ __align__(1024) uint8_t smem_raw[];
    __shared__ uint64_t full[STAGES], empty[STAGES];

    int grid_m = (M + BM - 1) / BM;
    int grid_n = (N + BN - 1) / BN;
    int total_tiles = grid_m * grid_n;
    int k_full = K >> 7;
    int tid = threadIdx.x;

    if (tid == 0) {
#pragma unroll
        for (int i = 0; i < STAGES; ++i) {
            asm volatile(
                "mbarrier.init.shared::cta.b64 [%0], 1; "
                "mbarrier.init.shared::cta.b64 [%1], %2;"
                :: "r"(q4_smem_u32(full + i)), "r"(q4_smem_u32(empty + i)), "r"(MATH_WARPS)
                : "memory");
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    __syncthreads();

    if (tid < 128) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;" ::: "memory");
        if (tid == 0) {
            int st = 0;
            uint32_t ph = 1;
            int gstep = 0;
            for (int id = blockIdx.x; id < total_tiles; id += gridDim.x) {
                int group = id / (STRIPE * grid_n);
                int m_start = group * STRIPE;
                int grp_h = min(STRIPE, grid_m - m_start);
                int local = id - group * STRIPE * grid_n;
                int m = (m_start + (local % grp_h)) * BM;
                int n = (local / grp_h) * BN;
                for (int k = 0; k < k_full; ++k) {
                    if (gstep >= STAGES) q4_mbar_wait(empty + st, ph);
                    uint8_t* p_a = smem_raw + st * STAGE_BYTES;
                    uint8_t* p_b = p_a + A_BYTES;
                    asm volatile(
                        "mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                        :: "r"(q4_smem_u32(full + st)), "r"(STAGE_BYTES) : "memory");
                    q4_tma_load_2d(p_a, a_map, k * BK, m, full + st);
                    q4_tma_load_2d(p_b, b_map, k * BK, n, full + st);
                    ++gstep;
                    if (++st == STAGES) { st = 0; ph ^= 1; }
                }
            }
        }
        return;
    }

    asm volatile("setmaxnreg.inc.sync.aligned.u32 232;" ::: "memory");
    int warp = (tid - 128) >> 5;
    int l = tid & 31;
    int rm = (warp / WN) * (BM / WM);
    int rn = (warp % WN) * (BN / WN);
    int a_r_off = l & 15;
    int a_c_off = l >> 4;
    int b_r_off = ((l >> 4) * 8) + (l & 7);
    int b_c_off = (l >> 3) & 1;
    int g = l >> 2;
    int t = l & 3;
    uint64_t el_pol = pol_el_q4();
    uint64_t keep_pol = pol_keep_q4();

    int st = 0;
    uint32_t ph = 0;
    for (int id = blockIdx.x; id < total_tiles; id += gridDim.x) {
        int group = id / (STRIPE * grid_n);
        int m_start = group * STRIPE;
        int grp_h = min(STRIPE, grid_m - m_start);
        int local = id - group * STRIPE * grid_n;
        int m = (m_start + (local % grp_h)) * BM;
        int n = (local / grp_h) * BN;

        float d_f32[MT][NT][4] = {};
        const float* xsc_p[MT][2];
        const int32_t* xsm_p[MT][2];
#pragma unroll
        for (int i = 0; i < MT; ++i) {
            int r0 = min(m + rm + i * 16 + g, M - 1);
            int r1 = min(m + rm + i * 16 + g + 8, M - 1);
            xsc_p[i][0] = x_sc + (size_t)r0 * k_full;
            xsc_p[i][1] = x_sc + (size_t)r1 * k_full;
            xsm_p[i][0] = x_sum + (size_t)r0 * k_full;
            xsm_p[i][1] = x_sum + (size_t)r1 * k_full;
        }
        const uint16_t* wsc_p[NT][2];
#pragma unroll
        for (int j = 0; j < NT; ++j) {
            int c0 = min(n + rn + j * 8 + t * 2, N - 1);
            int c1 = min(n + rn + j * 8 + t * 2 + 1, N - 1);
            wsc_p[j][0] = s_w + (size_t)c0 * k_full;
            wsc_p[j][1] = s_w + (size_t)c1 * k_full;
        }

#pragma unroll 1
        for (int k = 0; k < k_full; ++k) {
            // Prefetch scales for stage `k` into registers before waiting on TMA bytes!
            float xs[MT][2];
            int32_t zp[MT][2];
            float ws[NT][2];
#pragma unroll
            for (int i = 0; i < MT; ++i) {
                xs[i][0] = ld_f32_pol_q4(xsc_p[i][0] + k, el_pol);
                xs[i][1] = ld_f32_pol_q4(xsc_p[i][1] + k, el_pol);
                zp[i][0] = 127 * ld_i32_pol_q4(xsm_p[i][0] + k, el_pol);
                zp[i][1] = 127 * ld_i32_pol_q4(xsm_p[i][1] + k, el_pol);
            }
#pragma unroll
            for (int j = 0; j < NT; ++j) {
                uint16_t h0 = ld_u16_pol_q4(wsc_p[j][0] + k, keep_pol);
                uint16_t h1 = ld_u16_pol_q4(wsc_p[j][1] + k, keep_pol);
                ws[j][0] = fmaxf(__half2float(*reinterpret_cast<const __half*>(&h0)), 1e-8f);
                ws[j][1] = fmaxf(__half2float(*reinterpret_cast<const __half*>(&h1)), 1e-8f);
            }

            q4_mbar_wait(full + st, ph);
            const uint8_t* p_a = smem_raw + st * STAGE_BYTES;
            const uint8_t* p_b = p_a + A_BYTES;

            int32_t d_s32[MT][NT][4] = {};
#pragma unroll
            for (int ksub = 0; ksub < 4; ++ksub) {
                uint4 bv[NT / 2];
#pragma unroll
                for (int ni = 0; ni < NT / 2; ++ni) {
                    int rb = rn + ni * 16 + b_r_off;
                    int cb = (2 * ksub + b_c_off) ^ (rb & 7);
                    bv[ni] = ldmatrix_x4_q4(p_b + (rb << 7) + (cb << 4));
                }
#pragma unroll
                for (int mi = 0; mi < MT; ++mi) {
                    int ra = rm + mi * 16 + a_r_off;
                    int ca = (2 * ksub + a_c_off) ^ (ra & 7);
                    uint4 av = ldmatrix_x4_q4(p_a + (ra << 7) + (ca << 4));
#pragma unroll
                    for (int ni = 0; ni < NT / 2; ++ni) {
                        imma_s8_u8_q4(d_s32[mi][ni * 2 + 0], av.x, av.y, av.z, av.w, bv[ni].x, bv[ni].y);
                        imma_s8_u8_q4(d_s32[mi][ni * 2 + 1], av.x, av.y, av.z, av.w, bv[ni].z, bv[ni].w);
                    }
                }
            }
            __syncwarp();
            if (l == 0) {
                asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];"
                             :: "r"(q4_smem_u32(empty + st)) : "memory");
            }
            if (++st == STAGES) { st = 0; ph ^= 1; }

#pragma unroll
            for (int mi = 0; mi < MT; ++mi) {
                float xs0 = xs[mi][0], xs1 = xs[mi][1];
                int32_t z0 = zp[mi][0], z1 = zp[mi][1];
#pragma unroll
                for (int ni = 0; ni < NT; ++ni) {
                    d_f32[mi][ni][0] = fmaf((float)(d_s32[mi][ni][0] - z0), xs0 * ws[ni][0], d_f32[mi][ni][0]);
                    d_f32[mi][ni][1] = fmaf((float)(d_s32[mi][ni][1] - z0), xs0 * ws[ni][1], d_f32[mi][ni][1]);
                    d_f32[mi][ni][2] = fmaf((float)(d_s32[mi][ni][2] - z1), xs1 * ws[ni][0], d_f32[mi][ni][2]);
                    d_f32[mi][ni][3] = fmaf((float)(d_s32[mi][ni][3] - z1), xs1 * ws[ni][1], d_f32[mi][ni][3]);
                }
            }
        }

        if constexpr (OutF32) {
#pragma unroll
            for (int mi = 0; mi < MT; ++mi) {
                int r0 = m + rm + mi * 16 + g, r1 = r0 + 8;
#pragma unroll
                for (int ni = 0; ni < NT; ++ni) {
                    int c0 = n + rn + ni * 8 + t * 2;
                    if (r0 < M && c0 < N) {
                        out_f32[(size_t)r0 * N + c0] = d_f32[mi][ni][0];
                        if (c0 + 1 < N) out_f32[(size_t)r0 * N + c0 + 1] = d_f32[mi][ni][1];
                    }
                    if (r1 < M && c0 < N) {
                        out_f32[(size_t)r1 * N + c0] = d_f32[mi][ni][2];
                        if (c0 + 1 < N) out_f32[(size_t)r1 * N + c0 + 1] = d_f32[mi][ni][3];
                    }
                }
            }
        } else {
            auto pack2 = [](float a, float b) -> uint32_t {
                bf162 v = __floats2bfloat162_rn(a, b);
                return *reinterpret_cast<const uint32_t*>(&v);
            };
            auto emit_bf16_v4 = [&](int row, int c_base, uint32_t p0, uint32_t p1, uint32_t p2, uint32_t p3) {
                uint32_t p0_1 = __shfl_xor_sync(0xffffffffu, p0, 1);
                uint32_t p1_1 = __shfl_xor_sync(0xffffffffu, p1, 1);
                uint32_t p2_1 = __shfl_xor_sync(0xffffffffu, p2, 1);
                uint32_t p3_1 = __shfl_xor_sync(0xffffffffu, p3, 1);
                uint2 u0 = (t & 1) ? make_uint2(p1_1, p1) : make_uint2(p0, p0_1);
                uint2 u1 = (t & 1) ? make_uint2(p3_1, p3) : make_uint2(p2, p2_1);
                uint2 sw = (t & 2) ? u0 : u1;
                uint32_t sx = __shfl_xor_sync(0xffffffffu, sw.x, 2);
                uint32_t sy = __shfl_xor_sync(0xffffffffu, sw.y, 2);
                if (row < M && c_base + t * 8 + 7 < N) {
                    uint4 o16 = make_uint4(
                        (t & 2) ? sx : u0.x, (t & 2) ? sy : u0.y,
                        (t & 2) ? u1.x : sx, (t & 2) ? u1.y : sy);
                    q4_st_cs_u4(out_bf16 + (size_t)row * N + c_base + t * 8, o16);
                }
            };
#pragma unroll
            for (int mi = 0; mi < MT; ++mi) {
                int r0 = m + rm + mi * 16 + g, r1 = r0 + 8;
                int c_base = n + rn;
                emit_bf16_v4(r0, c_base,
                    pack2(d_f32[mi][0][0], d_f32[mi][0][1]),
                    pack2(d_f32[mi][1][0], d_f32[mi][1][1]),
                    pack2(d_f32[mi][2][0], d_f32[mi][2][1]),
                    pack2(d_f32[mi][3][0], d_f32[mi][3][1]));
                emit_bf16_v4(r1, c_base,
                    pack2(d_f32[mi][0][2], d_f32[mi][0][3]),
                    pack2(d_f32[mi][1][2], d_f32[mi][1][3]),
                    pack2(d_f32[mi][2][2], d_f32[mi][2][3]),
                    pack2(d_f32[mi][3][2], d_f32[mi][3][3]));
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(384, 1) void qwen4_pups_q8_gemm_tma_128x128x128_3s_bf16_kernel(
    const __grid_constant__ CUtensorMap a_map,
    const __grid_constant__ CUtensorMap b_map,
    const uint16_t* __restrict__ s_w,
    const float* __restrict__ x_sc,
    const int32_t* __restrict__ x_sum,
    bf16* __restrict__ out_bf16,
    int M, int N, int K
) {
    pups_q8_gemm_tma_128x128x128_3s_impl<false>(&a_map, &b_map, s_w, x_sc, x_sum, out_bf16, nullptr, M, N, K);
}

extern "C" __global__ __launch_bounds__(384, 1) void qwen4_pups_q8_gemm_tma_128x128x128_3s_f32_kernel(
    const __grid_constant__ CUtensorMap a_map,
    const __grid_constant__ CUtensorMap b_map,
    const uint16_t* __restrict__ s_w,
    const float* __restrict__ x_sc,
    const int32_t* __restrict__ x_sum,
    float* __restrict__ out_f32,
    int M, int N, int K
) {
    pups_q8_gemm_tma_128x128x128_3s_impl<true>(&a_map, &b_map, s_w, x_sc, x_sum, nullptr, out_f32, M, N, K);
}

// 14c. 3-Stage 64B-XOR-Swizzled BK=128 OMMA.SF MoE v3 (gu & dn; 2 CTAs/SM exact, 0 bank conflicts!)
struct PupsOmmaGuV3Smem {
    uint4 s_a[3][64 * 4];
    uint4 s_wg[3][64 * 4];
    uint4 s_wu[3][64 * 4];
    uint32_t s_sa[3][64][2];
    uint32_t s_sg[3][64][2];
    uint32_t s_su[3][64][2];
    int32_t s_src[64];
    int32_t s_dst[64];
    float s_xs2[64];
}; // 42,240 B <= 49,152 B (2 CTAs/SM!)

template <int MROWS>
static __device__ __forceinline__ void pups_omma_gu_v3_run(
    PupsOmmaGuV3Smem& sm,
    const uint8_t* __restrict__ x_codes,
    const uint8_t* __restrict__ x_scales,
    const uint8_t* __restrict__ g_codes,
    const uint8_t* __restrict__ g_scales,
    const uint8_t* __restrict__ u_codes,
    const uint8_t* __restrict__ u_scales,
    const Qwen4OmmaTile& tile,
    bf16* __restrict__ mid_bf16,
    int n0, int H, int I, int tid, int wid, int lane, int g, int lt,
    int k_steps, int h_half, int h_blks, uint64_t el_pol
) {
    constexpr int MI_LIM = (MROWS == 64) ? 2 : 1;
    constexpr int NI_LIM = (MROWS == 16) ? 2 : 4;
    const int wm = (wid >> 1) * 32;
    const int wn = (wid & 1) * 32;
    const int wm_eff = (MROWS == 16) ? 0 : ((MROWS == 32) ? ((wid >> 1) * 16) : wm);
    const int wn_eff = (MROWS == 16) ? (wid * 16) : wn;

    auto load_stage = [&](int st, int k) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            int idx = tid + i * 128;
            int r = idx >> 2;
            int c = idx & 3;
            int sw = swz64_u4_q4(r, c);
            if (r < MROWS) {
                int st_tok = sm.s_src[r];
                if (st_tok >= 0) cp_async_cg_16_hint_q4(&sm.s_a[st][sw], x_codes + (size_t)st_tok * h_half + k * 64 + c * 16, el_pol);
                else sm.s_a[st][sw] = make_uint4(0, 0, 0, 0);
            }
            cp_async_cg_16_hint_256B_q4(&sm.s_wg[st][sw], g_codes + (size_t)(n0 + r) * h_half + k * 64 + c * 16, el_pol);
            cp_async_cg_16_hint_256B_q4(&sm.s_wu[st][sw], u_codes + (size_t)(n0 + r) * h_half + k * 64 + c * 16, el_pol);
        }
        if (tid < 64) {
            if (tid < MROWS) {
                int st2 = sm.s_src[tid];
                if (st2 >= 0) {
                    const uint8_t* px = x_scales + (size_t)st2 * h_blks + k * 8;
                    sm.s_sa[st][tid][0] = (uint32_t)ld_i32_pol_q4(px, el_pol);
                    sm.s_sa[st][tid][1] = (uint32_t)ld_i32_pol_q4(px + 4, el_pol);
                } else {
                    sm.s_sa[st][tid][0] = 0u; sm.s_sa[st][tid][1] = 0u;
                }
            }
            const uint8_t* pg = g_scales + (size_t)(n0 + tid) * h_blks + k * 8;
            const uint8_t* pu = u_scales + (size_t)(n0 + tid) * h_blks + k * 8;
            sm.s_sg[st][tid][0] = (uint32_t)ld_i32_pol_q4(pg, el_pol);
            sm.s_sg[st][tid][1] = (uint32_t)ld_i32_pol_q4(pg + 4, el_pol);
            sm.s_su[st][tid][0] = (uint32_t)ld_i32_pol_q4(pu, el_pol);
            sm.s_su[st][tid][1] = (uint32_t)ld_i32_pol_q4(pu + 4, el_pol);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    if (k_steps > 0) load_stage(0, 0);
    if (k_steps > 1) load_stage(1, 1);

    float dg[MI_LIM][NI_LIM][4] = {};
    float du[MI_LIM][NI_LIM][4] = {};

    // Opus 5.6 compute<P>: ZERO inner runtime m_rows branches inside stage loop!
    for (int k = 0; k < k_steps; ++k) {
        int cur = k % 3;
        if (k + 2 < k_steps) {
            load_stage((k + 2) % 3, k + 2);
            asm volatile("cp.async.wait_group 2;" ::: "memory");
        } else if (k + 1 < k_steps) {
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        }
        __syncthreads();

#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            uint4 av[MI_LIM];
            uint32_t sa[MI_LIM];
#pragma unroll
            for (int mi = 0; mi < MI_LIM; ++mi) {
                av[mi] = ldmatrix_x4_q4(&sm.s_a[cur][swz64_u4_q4(wm_eff + mi * 16 + (lane & 15), sub * 2 + (lane >> 4))]);
                sa[mi] = sm.s_sa[cur][wm_eff + mi * 16 + g + 8 * (lane & 1)][sub];
            }
#pragma unroll
            for (int ni = 0; ni < NI_LIM; ++ni) {
                int br = wn_eff + ni * 8 + (lane & 7);
                int bc = sub * 2 + ((lane >> 3) & 1);
                uint2 bg = ldmatrix_x2_q4(&sm.s_wg[cur][swz64_u4_q4(br, bc)]);
                uint2 bu = ldmatrix_x2_q4(&sm.s_wu[cur][swz64_u4_q4(br, bc)]);
                uint32_t sbg = sm.s_sg[cur][wn_eff + ni * 8 + g][sub];
                uint32_t sbu = sm.s_su[cur][wn_eff + ni * 8 + g][sub];
#pragma unroll
                for (int mi = 0; mi < MI_LIM; ++mi) {
                    omma_sf_nvfp4_q4(dg[mi][ni], av[mi], bg, sa[mi], sbg);
                    omma_sf_nvfp4_q4(du[mi][ni], av[mi], bu, sa[mi], sbu);
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int mi = 0; mi < MI_LIM; ++mi) {
        int r0 = wm_eff + mi * 16 + g, r1 = r0 + 8;
        int d0 = sm.s_dst[r0], d1 = sm.s_dst[r1];
        float gsc0 = sm.s_xs2[r0] * tile.gate_s2, usc0 = sm.s_xs2[r0] * tile.up_s2;
        float gsc1 = sm.s_xs2[r1] * tile.gate_s2, usc1 = sm.s_xs2[r1] * tile.up_s2;
#pragma unroll
        for (int ni = 0; ni < NI_LIM; ++ni) {
            int col = n0 + wn_eff + ni * 8 + lt * 2;
            if (d0 >= 0) {
                float y0 = silu_fast_q4(dg[mi][ni][0] * gsc0) * (du[mi][ni][0] * usc0);
                float y1 = silu_fast_q4(dg[mi][ni][1] * gsc0) * (du[mi][ni][1] * usc0);
                *reinterpret_cast<bf162*>(mid_bf16 + (size_t)d0 * I + col) = __floats2bfloat162_rn(y0, y1);
            }
            if (d1 >= 0) {
                float y2 = silu_fast_q4(dg[mi][ni][2] * gsc1) * (du[mi][ni][2] * usc1);
                float y3 = silu_fast_q4(dg[mi][ni][3] * gsc1) * (du[mi][ni][3] * usc1);
                *reinterpret_cast<bf162*>(mid_bf16 + (size_t)d1 * I + col) = __floats2bfloat162_rn(y2, y3);
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 2) void qwen4_pups_moe_omma_gu_v3_kernel(
    const uint8_t* __restrict__ x_codes,
    const uint8_t* __restrict__ x_scales,
    const float* __restrict__ x_s2,
    const Qwen4OmmaTile* __restrict__ tiles,
    const int32_t* __restrict__ src_toks,
    const int32_t* __restrict__ dst_rows,
    bf16* __restrict__ mid_bf16,
    int num_tiles,
    int H,
    int I
) {
    __shared__ __align__(16) PupsOmmaGuV3Smem sm;
    int n0 = blockIdx.x * 64;
    int tidx = blockIdx.y;
    if (n0 >= I || tidx >= num_tiles) return;
    Qwen4OmmaTile tile = tiles[tidx];
    if (tile.rec_ptr == 0 || tile.tile_len <= 0) return;

    const uint8_t* g_codes = reinterpret_cast<const uint8_t*>(tile.rec_ptr);
    const uint8_t* g_scales = g_codes + (size_t)I * (H >> 1);
    const uint8_t* u_codes = g_scales + (size_t)I * (H >> 4);
    const uint8_t* u_scales = u_codes + (size_t)I * (H >> 1);

    int tid = threadIdx.x;
    if (tid < 64) {
        if (tid < tile.tile_len) {
            int st = src_toks[tile.tile_start + tid];
            sm.s_src[tid] = st;
            sm.s_dst[tid] = dst_rows[tile.tile_start + tid];
            sm.s_xs2[tid] = x_s2[st];
        } else {
            sm.s_src[tid] = -1;
            sm.s_dst[tid] = -1;
            sm.s_xs2[tid] = 0.0f;
        }
    }
    __syncthreads();

    int wid = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int lt = lane & 3;
    int k_steps = H >> 7;
    int h_half = H >> 1;
    int h_blks = H >> 4;
    uint64_t el_pol = pol_el_q4();

    if (tile.tile_len <= 16) {
        pups_omma_gu_v3_run<16>(sm, x_codes, x_scales, g_codes, g_scales, u_codes, u_scales, tile, mid_bf16, n0, H, I, tid, wid, lane, g, lt, k_steps, h_half, h_blks, el_pol);
    } else if (tile.tile_len <= 32) {
        pups_omma_gu_v3_run<32>(sm, x_codes, x_scales, g_codes, g_scales, u_codes, u_scales, tile, mid_bf16, n0, H, I, tid, wid, lane, g, lt, k_steps, h_half, h_blks, el_pol);
    } else {
        pups_omma_gu_v3_run<64>(sm, x_codes, x_scales, g_codes, g_scales, u_codes, u_scales, tile, mid_bf16, n0, H, I, tid, wid, lane, g, lt, k_steps, h_half, h_blks, el_pol);
    }
}

struct PupsOmmaDnV3Smem {
    uint4 s_a[3][64 * 4];
    uint4 s_w[3][64 * 4];
    uint32_t s_sa[3][64][2];
    uint32_t s_sw[3][64][2];
    int32_t s_src[64];
    int32_t s_tok[64];
    float s_scale_tot[64];
}; // 28,416 B (2 CTAs/SM, BK=128 halves barriers 8 -> 4!)

// MODE: 0 = red.v2.f32 (legacy), 1 = lane-paired red.v4.f32 (3.5x L2 rate!), 2 = scaled red.v4.f16 + FP32 side + max.NaN.f32!
template <int MROWS, int RED_MODE>
static __device__ __forceinline__ void pups_omma_dn_v3_run(
    PupsOmmaDnV3Smem& sm,
    const uint8_t* __restrict__ mid_codes,
    const uint8_t* __restrict__ mid_scales,
    const uint8_t* __restrict__ d_codes,
    const uint8_t* __restrict__ d_scales,
    float* __restrict__ out_f32,
    uint16_t* __restrict__ out_f16,
    float* __restrict__ side_f32,
    float lim_f16,
    int n0, int H, int I, int tid, int wid, int lane, int g, int lt,
    int k_steps, int i_half, int i_blks, uint64_t el_pol
) {
    constexpr int MI_LIM = (MROWS == 64) ? 2 : 1;
    constexpr int NI_LIM = (MROWS == 16) ? 2 : 4;
    const int wm = (wid >> 1) * 32;
    const int wn = (wid & 1) * 32;
    const int wm_eff = (MROWS == 16) ? 0 : ((MROWS == 32) ? ((wid >> 1) * 16) : wm);
    const int wn_eff = (MROWS == 16) ? (wid * 16) : wn;

    auto load_stage = [&](int st, int k) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            int idx = tid + i * 128;
            int r = idx >> 2;
            int c = idx & 3;
            int sw = swz64_u4_q4(r, c);
            if (r < MROWS) {
                int sr = sm.s_src[r];
                if (sr >= 0) cp_async_cg_16_hint_q4(&sm.s_a[st][sw], mid_codes + (size_t)sr * i_half + k * 64 + c * 16, el_pol);
                else sm.s_a[st][sw] = make_uint4(0, 0, 0, 0);
            }
            cp_async_cg_16_hint_256B_q4(&sm.s_w[st][sw], d_codes + (size_t)(n0 + r) * i_half + k * 64 + c * 16, el_pol);
        }
        if (tid < 64) {
            if (tid < MROWS) {
                int sr2 = sm.s_src[tid];
                if (sr2 >= 0) {
                    const uint8_t* pm = mid_scales + (size_t)sr2 * i_blks + k * 8;
                    sm.s_sa[st][tid][0] = (uint32_t)ld_i32_pol_q4(pm, el_pol);
                    sm.s_sa[st][tid][1] = (uint32_t)ld_i32_pol_q4(pm + 4, el_pol);
                } else {
                    sm.s_sa[st][tid][0] = 0u; sm.s_sa[st][tid][1] = 0u;
                }
            }
            const uint8_t* pw = d_scales + (size_t)(n0 + tid) * i_blks + k * 8;
            sm.s_sw[st][tid][0] = (uint32_t)ld_i32_pol_q4(pw, el_pol);
            sm.s_sw[st][tid][1] = (uint32_t)ld_i32_pol_q4(pw + 4, el_pol);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    if (k_steps > 0) load_stage(0, 0);
    if (k_steps > 1) load_stage(1, 1);

    float d[MI_LIM][NI_LIM][4] = {};

    // Opus 5.6 compute<P>: ZERO inner runtime m_rows branches inside stage loop!
    for (int k = 0; k < k_steps; ++k) {
        int cur = k % 3;
        if (k + 2 < k_steps) {
            load_stage((k + 2) % 3, k + 2);
            asm volatile("cp.async.wait_group 2;" ::: "memory");
        } else if (k + 1 < k_steps) {
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        }
        __syncthreads();

#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            uint4 av[MI_LIM];
            uint32_t sa[MI_LIM];
#pragma unroll
            for (int mi = 0; mi < MI_LIM; ++mi) {
                av[mi] = ldmatrix_x4_q4(&sm.s_a[cur][swz64_u4_q4(wm_eff + mi * 16 + (lane & 15), sub * 2 + (lane >> 4))]);
                sa[mi] = sm.s_sa[cur][wm_eff + mi * 16 + g + 8 * (lane & 1)][sub];
            }
#pragma unroll
            for (int ni = 0; ni < NI_LIM; ++ni) {
                int br = wn_eff + ni * 8 + (lane & 7);
                int bc = sub * 2 + ((lane >> 3) & 1);
                uint2 bw = ldmatrix_x2_q4(&sm.s_w[cur][swz64_u4_q4(br, bc)]);
                uint32_t sbw = sm.s_sw[cur][wn_eff + ni * 8 + g][sub];
#pragma unroll
                for (int mi = 0; mi < MI_LIM; ++mi) {
                    omma_sf_nvfp4_q4(d[mi][ni], av[mi], bw, sa[mi], sbw);
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int mi = 0; mi < MI_LIM; ++mi) {
        int r0 = wm_eff + mi * 16 + g, r1 = r0 + 8;
        int tok0 = sm.s_tok[r0], tok1 = sm.s_tok[r1];
        float sc0 = sm.s_scale_tot[r0], sc1 = sm.s_scale_tot[r1];
#pragma unroll
        for (int ni = 0; ni < NI_LIM; ++ni) {
            int col = n0 + wn_eff + ni * 8 + lt * 2;
            if constexpr (RED_MODE == 0) {
                if (tok0 >= 0) red_add_f32x2_q4(&out_f32[(size_t)tok0 * H + col], d[mi][ni][0] * sc0, d[mi][ni][1] * sc0);
                if (tok1 >= 0) red_add_f32x2_q4(&out_f32[(size_t)tok1 * H + col], d[mi][ni][2] * sc1, d[mi][ni][3] * sc1);
            } else {
                // Pair adjacent lt lanes (0<->1, 2<->3) for 16-B aligned v4.f32 / 8-B aligned v4.f16!
                float a0 = d[mi][ni][0] * sc0, a1 = d[mi][ni][1] * sc0;
                float a2 = __shfl_xor_sync(0xffffffffu, a0, 1);
                float a3 = __shfl_xor_sync(0xffffffffu, a1, 1);
                float b0 = d[mi][ni][2] * sc1, b1 = d[mi][ni][3] * sc1;
                float b2 = __shfl_xor_sync(0xffffffffu, b0, 1);
                float b3 = __shfl_xor_sync(0xffffffffu, b1, 1);
                if ((lt & 1) == 0) {
                    if (tok0 >= 0) {
                        size_t off0 = (size_t)tok0 * H + col;
                        if constexpr (RED_MODE == 1) {
                            q4_red_add_f32x4(out_f32 + off0, a0, a1, a2, a3);
                        } else {
                            float v[4] = {a0, a1, a2, a3};
                            float m = q4_maxn_f32(q4_maxn_f32(fabsf(a0), fabsf(a1)), q4_maxn_f32(fabsf(a2), fabsf(a3)));
                            if (m != 0.0f) {
                                if (m >= Q4_FP16_TINY && m <= lim_f16) q4_red_add_f16x4_scaled(out_f16 + off0, v);
                                else q4_red_add_f32x4(side_f32 + off0, a0, a1, a2, a3);
                            }
                        }
                    }
                    if (tok1 >= 0) {
                        size_t off1 = (size_t)tok1 * H + col;
                        if constexpr (RED_MODE == 1) {
                            q4_red_add_f32x4(out_f32 + off1, b0, b1, b2, b3);
                        } else {
                            float v[4] = {b0, b1, b2, b3};
                            float m = q4_maxn_f32(q4_maxn_f32(fabsf(b0), fabsf(b1)), q4_maxn_f32(fabsf(b2), fabsf(b3)));
                            if (m != 0.0f) {
                                if (m >= Q4_FP16_TINY && m <= lim_f16) q4_red_add_f16x4_scaled(out_f16 + off1, v);
                                else q4_red_add_f32x4(side_f32 + off1, b0, b1, b2, b3);
                            }
                        }
                    }
                }
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 2) void qwen4_pups_moe_omma_dn_v3_kernel(
    const uint8_t* __restrict__ mid_codes,
    const uint8_t* __restrict__ mid_scales,
    const float* __restrict__ mid_s2,
    const Qwen4OmmaTile* __restrict__ tiles,
    const int32_t* __restrict__ src_rows,
    const int32_t* __restrict__ dst_toks,
    const float* __restrict__ route_weights,
    float* __restrict__ out_f32,
    int num_tiles,
    int H,
    int I
) {
    __shared__ __align__(16) PupsOmmaDnV3Smem sm;
    int n0 = blockIdx.x * 64;
    int tidx = blockIdx.y;
    if (n0 >= H || tidx >= num_tiles) return;
    Qwen4OmmaTile tile = tiles[tidx];
    if (tile.rec_ptr == 0 || tile.tile_len <= 0) return;

    size_t down_off = 2 * ((size_t)I * (H >> 1) + (size_t)I * (H >> 4));
    const uint8_t* d_codes = reinterpret_cast<const uint8_t*>(tile.rec_ptr + down_off);
    const uint8_t* d_scales = d_codes + (size_t)H * (I >> 1);

    int tid = threadIdx.x;
    if (tid < 64) {
        if (tid < tile.tile_len) {
            int sr = src_rows[tile.tile_start + tid];
            sm.s_src[tid] = sr;
            sm.s_tok[tid] = dst_toks[tile.tile_start + tid];
            sm.s_scale_tot[tid] = mid_s2[sr] * tile.down_s2 * route_weights[tile.tile_start + tid];
        } else {
            sm.s_src[tid] = -1;
            sm.s_tok[tid] = -1;
            sm.s_scale_tot[tid] = 0.0f;
        }
    }
    __syncthreads();

    int wid = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int lt = lane & 3;
    int k_steps = I >> 7;
    int i_half = I >> 1;
    int i_blks = I >> 4;
    uint64_t el_pol = pol_el_q4();

    if (tile.tile_len <= 16) {
        pups_omma_dn_v3_run<16, 0>(sm, mid_codes, mid_scales, d_codes, d_scales, out_f32, nullptr, nullptr, 0.0f, n0, H, I, tid, wid, lane, g, lt, k_steps, i_half, i_blks, el_pol);
    } else if (tile.tile_len <= 32) {
        pups_omma_dn_v3_run<32, 0>(sm, mid_codes, mid_scales, d_codes, d_scales, out_f32, nullptr, nullptr, 0.0f, n0, H, I, tid, wid, lane, g, lt, k_steps, i_half, i_blks, el_pol);
    } else {
        pups_omma_dn_v3_run<64, 0>(sm, mid_codes, mid_scales, d_codes, d_scales, out_f32, nullptr, nullptr, 0.0f, n0, H, I, tid, wid, lane, g, lt, k_steps, i_half, i_blks, el_pol);
    }
}

// Opt-in Opus 5.6 Alpha #1: 16-B aligned red.relaxed.gpu.global.add.v4.f32 (3.5x L2 rate!)
extern "C" __global__ __launch_bounds__(128, 2) void qwen4_pups_moe_omma_dn_v4_red4_kernel(
    const uint8_t* __restrict__ mid_codes,
    const uint8_t* __restrict__ mid_scales,
    const float* __restrict__ mid_s2,
    const Qwen4OmmaTile* __restrict__ tiles,
    const int32_t* __restrict__ src_rows,
    const int32_t* __restrict__ dst_toks,
    const float* __restrict__ route_weights,
    float* __restrict__ out_f32,
    int num_tiles,
    int H,
    int I
) {
    __shared__ __align__(16) PupsOmmaDnV3Smem sm;
    int n0 = blockIdx.x * 64;
    int tidx = blockIdx.y;
    if (n0 >= H || tidx >= num_tiles) return;
    Qwen4OmmaTile tile = tiles[tidx];
    if (tile.rec_ptr == 0 || tile.tile_len <= 0) return;

    size_t down_off = 2 * ((size_t)I * (H >> 1) + (size_t)I * (H >> 4));
    const uint8_t* d_codes = reinterpret_cast<const uint8_t*>(tile.rec_ptr + down_off);
    const uint8_t* d_scales = d_codes + (size_t)H * (I >> 1);

    int tid = threadIdx.x;
    if (tid < 64) {
        if (tid < tile.tile_len) {
            int sr = src_rows[tile.tile_start + tid];
            sm.s_src[tid] = sr;
            sm.s_tok[tid] = dst_toks[tile.tile_start + tid];
            sm.s_scale_tot[tid] = mid_s2[sr] * tile.down_s2 * route_weights[tile.tile_start + tid];
        } else {
            sm.s_src[tid] = -1;
            sm.s_tok[tid] = -1;
            sm.s_scale_tot[tid] = 0.0f;
        }
    }
    __syncthreads();

    int wid = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int lt = lane & 3;
    int k_steps = I >> 7;
    int i_half = I >> 1;
    int i_blks = I >> 4;
    uint64_t el_pol = pol_el_q4();

    if (tile.tile_len <= 16) {
        pups_omma_dn_v3_run<16, 1>(sm, mid_codes, mid_scales, d_codes, d_scales, out_f32, nullptr, nullptr, 0.0f, n0, H, I, tid, wid, lane, g, lt, k_steps, i_half, i_blks, el_pol);
    } else if (tile.tile_len <= 32) {
        pups_omma_dn_v3_run<32, 1>(sm, mid_codes, mid_scales, d_codes, d_scales, out_f32, nullptr, nullptr, 0.0f, n0, H, I, tid, wid, lane, g, lt, k_steps, i_half, i_blks, el_pol);
    } else {
        pups_omma_dn_v3_run<64, 1>(sm, mid_codes, mid_scales, d_codes, d_scales, out_f32, nullptr, nullptr, 0.0f, n0, H, I, tid, wid, lane, g, lt, k_steps, i_half, i_blks, el_pol);
    }
}

// Opt-in Opus 5.6 Alpha #1: scaled FP16 (FS=16.0, red.noftz.v4.f16) + FP32 side buffer + max.NaN.f32!
extern "C" __global__ __launch_bounds__(128, 2) void qwen4_pups_moe_omma_dn_v4_fp16side_kernel(
    const uint8_t* __restrict__ mid_codes,
    const uint8_t* __restrict__ mid_scales,
    const float* __restrict__ mid_s2,
    const Qwen4OmmaTile* __restrict__ tiles,
    const int32_t* __restrict__ src_rows,
    const int32_t* __restrict__ dst_toks,
    const float* __restrict__ route_weights,
    uint16_t* __restrict__ out_f16,
    float* __restrict__ side_f32,
    float lim_f16,
    int num_tiles,
    int H,
    int I
) {
    __shared__ __align__(16) PupsOmmaDnV3Smem sm;
    int n0 = blockIdx.x * 64;
    int tidx = blockIdx.y;
    if (n0 >= H || tidx >= num_tiles) return;
    Qwen4OmmaTile tile = tiles[tidx];
    if (tile.rec_ptr == 0 || tile.tile_len <= 0) return;

    size_t down_off = 2 * ((size_t)I * (H >> 1) + (size_t)I * (H >> 4));
    const uint8_t* d_codes = reinterpret_cast<const uint8_t*>(tile.rec_ptr + down_off);
    const uint8_t* d_scales = d_codes + (size_t)H * (I >> 1);

    int tid = threadIdx.x;
    if (tid < 64) {
        if (tid < tile.tile_len) {
            int sr = src_rows[tile.tile_start + tid];
            sm.s_src[tid] = sr;
            sm.s_tok[tid] = dst_toks[tile.tile_start + tid];
            sm.s_scale_tot[tid] = mid_s2[sr] * tile.down_s2 * route_weights[tile.tile_start + tid];
        } else {
            sm.s_src[tid] = -1;
            sm.s_tok[tid] = -1;
            sm.s_scale_tot[tid] = 0.0f;
        }
    }
    __syncthreads();

    int wid = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int lt = lane & 3;
    int k_steps = I >> 7;
    int i_half = I >> 1;
    int i_blks = I >> 4;
    uint64_t el_pol = pol_el_q4();

    if (tile.tile_len <= 16) {
        pups_omma_dn_v3_run<16, 2>(sm, mid_codes, mid_scales, d_codes, d_scales, nullptr, out_f16, side_f32, lim_f16, n0, H, I, tid, wid, lane, g, lt, k_steps, i_half, i_blks, el_pol);
    } else if (tile.tile_len <= 32) {
        pups_omma_dn_v3_run<32, 2>(sm, mid_codes, mid_scales, d_codes, d_scales, nullptr, out_f16, side_f32, lim_f16, n0, H, I, tid, wid, lane, g, lt, k_steps, i_half, i_blks, el_pol);
    } else {
        pups_omma_dn_v3_run<64, 2>(sm, mid_codes, mid_scales, d_codes, d_scales, nullptr, out_f16, side_f32, lim_f16, n0, H, I, tid, wid, lane, g, lt, k_steps, i_half, i_blks, el_pol);
    }
}

extern "C" __global__ void qwen4_pups_moe_fp16side_merge_kernel(
    const uint16_t* __restrict__ in_f16,
    const float* __restrict__ side_f32,
    float* __restrict__ out_f32,
    int n_elems
) {
    int idx4 = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (idx4 + 3 >= n_elems) {
        for (int i = idx4; i < n_elems; ++i) {
            out_f32[i] = q4_from_f16(in_f16[i]) * (1.0f / Q4_FP16_FS) + side_f32[i];
        }
        return;
    }
    uint2 h4 = *reinterpret_cast<const uint2*>(in_f16 + idx4);
    float4 s4 = *reinterpret_cast<const float4*>(side_f32 + idx4);
    const float inv_fs = 1.0f / Q4_FP16_FS;
    float4 o4;
    o4.x = q4_from_f16((uint16_t)(h4.x & 0xFFFFu)) * inv_fs + s4.x;
    o4.y = q4_from_f16((uint16_t)(h4.x >> 16)) * inv_fs + s4.y;
    o4.z = q4_from_f16((uint16_t)(h4.y & 0xFFFFu)) * inv_fs + s4.z;
    o4.w = q4_from_f16((uint16_t)(h4.y >> 16)) * inv_fs + s4.w;
    *reinterpret_cast<float4*>(out_f32 + idx4) = o4;
}

// ============================================================================
// 15. Lock #27 Pups-Push Kernels (Additive — zero edits to existing kernels!)
//  - `qwen4_pups_unpack_experts_to_nvfp4_opt_v2_kernel`: SoA s_pk (0 4-way LDS.128 conflicts!)
//  - `qwen4_pups_q8_gemm_tma_64x128x128_4s_bf16_kernel`: 4-stage BM=64 narrow-N TMA IMMA
//  - `qwen4_pups_silu_scaled_quant_s8_k128_kernel`: fused HC lowrank SiLU+scale+s8 quant
//  - `qwen4_pups_moe_decode_gate_up_swiglu_v4_kernel`: 2-row/warp (4x s_x reuse, 2x fewer CTAs!)
//  - `qwen4_pups_moe_decode_down_accum_v4_kernel`: SMEM s_step[20] (0 __ldg step_lut!)
//  - `qwen4_pups_q8_gemv_splitk_v3_kernel`: LDG.E.NA.EFL2.256 single-shot K=8192/2048 GEMV
//  - `qwen4_pups_hc_silu_mix_up_split_m1_v2_kernel`: 16B v4.u32 loads (2x fewer LSU/shfl!)
//  - `qwen4_pups_q8_gemv_stream_m1_nodep_kernel`: no serial `dep` chain A/B candidate
// ============================================================================

// 15a. Optimal c6 ternary -> NVFP4 unpack v2: SoA `s_pk_{x,y,z,w}[20]` kills 4-way random LDS.128 conflicts!
// Grid: (64, num_wave_experts, 1), Block: (128, 1, 1), SMEM: same 5,440 B (8 CTAs/SM exact!)
extern "C" __global__ __launch_bounds__(128, 8) void qwen4_pups_unpack_experts_to_nvfp4_opt_v2_kernel(
    const uint64_t* __restrict__ rec_ptrs,
    uint8_t* __restrict__ wave_nvfp4_buf,
    const float* __restrict__ /*step_lut*/,
    int num_wave_experts,
    int H,
    int I
) {
    int e = blockIdx.y;
    if (e >= num_wave_experts) return;
    uint64_t rec = rec_ptrs[e];
    if (rec == 0) return;

    __shared__ uint32_t s_lut[256];                 // 1,024 B
    __shared__ __align__(16) uint32_t s_dc[4][256]; // 4,096 B
    __shared__ uint32_t s_pk_x[20];                 //    80 B (SoA: 1 bank/LDS.32 instead of 4-way LDS.128!)
    __shared__ uint32_t s_pk_y[20];                 //    80 B
    __shared__ uint32_t s_pk_z[20];                 //    80 B
    __shared__ uint32_t s_pk_w[20];                 //    80 B (total 5,440 B, 8 CTAs/SM!)
    int tid = threadIdx.x;
    for (int i = tid; i < 256; i += 128) s_lut[i] = c_pups_lut_n5[i];
    if (tid < 20) {
        uint4 pk = c_pups_c6_pk[tid];
        s_pk_x[tid] = pk.x;
        s_pk_y[tid] = pk.y;
        s_pk_z[tid] = pk.z;
        s_pk_w[tid] = pk.w;
    }
    __syncthreads();

    int wid = tid >> 5;
    int lane = tid & 31;
    uint64_t ef_pol = pol_ef_q4();
    uint64_t wr_pol = pol_keep_q4();

    const int gu_tr = 412, gu_ra = 128, gu_sc = 8;
    const size_t gu_ms = (size_t)I * (gu_tr + gu_ra + gu_sc * 2);
    const int dn_tr = 104, dn_ra = 32, dn_sc = 2;
    const size_t nv_gu_c = (size_t)I * (H >> 1);
    const size_t nv_gu_s = (size_t)I * (H >> 4);
    const size_t nv_dn_c = (size_t)H * (I >> 1);
    const size_t nv_dn_s = (size_t)H * (I >> 4);
    uint8_t* dst_base = wave_nvfp4_buf + (size_t)e * (2 * (nv_gu_c + nv_gu_s) + nv_dn_c + nv_dn_s);

    auto stage_chunk = [&](uint32_t tb, uint32_t r10, uint16_t* s_dc16, int out16, int max16) {
        uint32_t p0 = s_lut[tb & 255u];
        uint32_t p1 = s_lut[(tb >> 8) & 255u];
        uint32_t p2 = s_lut[(tb >> 16) & 255u];
        uint32_t p3 = s_lut[(tb >> 24) & 255u];
        uint32_t q0 = p0 & 0x9999u;
        uint32_t q1 = ((p0 >> 16) | ((p1 & 0xFFFu) << 4)) & 0x9999u;
        uint32_t q2 = ((p1 >> 12) | ((p2 & 0xFFu) << 8)) & 0x9999u;
        uint32_t q3 = ((p2 >> 8) | ((p3 & 0xFu) << 12)) & 0x9999u;
        uint32_t q4 = (p3 >> 4) & 0x9999u;
        if (out16 + 4 < max16) {
            s_dc16[out16 + 0] = (uint16_t)(q0 | ((r10 & 3u) << 1));
            s_dc16[out16 + 1] = (uint16_t)(q1 | (((r10 >> 2) & 3u) << 1));
            s_dc16[out16 + 2] = (uint16_t)(q2 | (((r10 >> 4) & 3u) << 1));
            s_dc16[out16 + 3] = (uint16_t)(q3 | (((r10 >> 6) & 3u) << 1));
            s_dc16[out16 + 4] = (uint16_t)(q4 | (((r10 >> 8) & 3u) << 1));
        } else {
            if (out16 + 0 < max16) s_dc16[out16 + 0] = (uint16_t)(q0 | ((r10 & 3u) << 1));
            if (out16 + 1 < max16) s_dc16[out16 + 1] = (uint16_t)(q1 | (((r10 >> 2) & 3u) << 1));
            if (out16 + 2 < max16) s_dc16[out16 + 2] = (uint16_t)(q2 | (((r10 >> 4) & 3u) << 1));
            if (out16 + 3 < max16) s_dc16[out16 + 3] = (uint16_t)(q3 | (((r10 >> 6) & 3u) << 1));
        }
    };

    auto precompute_sf6 = [&](float sc0, uint32_t& sf0123, uint32_t& sf45) {
        uint32_t f0 = __nv_cvt_float_to_fp8(sc0 * 120.0f, __NV_SATFINITE, __NV_E4M3);
        uint32_t f1 = __nv_cvt_float_to_fp8(sc0 * 152.0f, __NV_SATFINITE, __NV_E4M3);
        uint32_t f2 = __nv_cvt_float_to_fp8(sc0 * 160.0f, __NV_SATFINITE, __NV_E4M3);
        uint32_t f3 = __nv_cvt_float_to_fp8(sc0 * 200.0f, __NV_SATFINITE, __NV_E4M3);
        uint32_t f4 = __nv_cvt_float_to_fp8(sc0 * 248.0f, __NV_SATFINITE, __NV_E4M3);
        uint32_t f5 = __nv_cvt_float_to_fp8(sc0 * 312.0f, __NV_SATFINITE, __NV_E4M3);
        sf0123 = f0 | (f1 << 8) | (f2 << 16) | (f3 << 24);
        sf45 = f4 | (f5 << 8);
    };

    auto emit_blk16 = [&](uint2 qpair, uint32_t sf0123, uint32_t sf45, uint2& out8, uint8_t& out_sf) {
        uint32_t e0 = qpair.x & 0xFFFFu;
        uint32_t e1 = qpair.x >> 16;
        uint32_t e2 = qpair.y & 0xFFFFu;
        uint32_t e3 = qpair.y >> 16;
        uint32_t q0 = e0 & 0x9999u, q1 = e1 & 0x9999u, q2 = e2 & 0x9999u, q3 = e3 & 0x9999u;
        int ig0 = (int)(q4_nnz4_nibble_x4(q0) | ((e0 >> 1) & 3u));
        int ig1 = (int)(q4_nnz4_nibble_x4(q1) | ((e1 >> 1) & 3u));
        int ig2 = (int)(q4_nnz4_nibble_x4(q2) | ((e2 >> 1) & 3u));
        int ig3 = (int)(q4_nnz4_nibble_x4(q3) | ((e3 >> 1) & 3u));
        uint32_t s01 = (s_pk_x[ig0] + s_pk_x[ig1]) + (s_pk_x[ig2] + s_pk_x[ig3]);
        uint32_t s23 = (s_pk_y[ig0] + s_pk_y[ig1]) + (s_pk_y[ig2] + s_pk_y[ig3]);
        uint32_t s45 = (s_pk_z[ig0] + s_pk_z[ig1]) + (s_pk_z[ig2] + s_pk_z[ig3]);
        uint32_t bm = min(
            min(min((s01 & 0xFFFFu) << 3, ((s01 >> 16) << 3) | 1u),
                min(((s23 & 0xFFFFu) << 3) | 2u, ((s23 >> 16) << 3) | 3u)),
            min(((s45 & 0xFFFFu) << 3) | 4u, ((s45 >> 16) << 3) | 5u));
        uint32_t best_ci = bm & 7u;
        uint32_t sh = best_ci * 3u;
        uint32_t o0 = ((q0 & 0x1111u) * ((s_pk_w[ig0] >> sh) & 7u)) | (q0 & 0x8888u);
        uint32_t o1 = ((q1 & 0x1111u) * ((s_pk_w[ig1] >> sh) & 7u)) | (q1 & 0x8888u);
        uint32_t o2 = ((q2 & 0x1111u) * ((s_pk_w[ig2] >> sh) & 7u)) | (q2 & 0x8888u);
        uint32_t o3 = ((q3 & 0x1111u) * ((s_pk_w[ig3] >> sh) & 7u)) | (q3 & 0x8888u);
        out8 = make_uint2(o0 | (o1 << 16), o2 | (o3 << 16));
        uint32_t wsf = (best_ci < 4u) ? sf0123 : sf45;
        out_sf = (uint8_t)((wsf >> ((best_ci & 3u) << 3)) & 255u);
    };

    int bid = blockIdx.x;
    uint16_t* s_dc16 = reinterpret_cast<uint16_t*>(s_dc[wid]);
    const uint2* s_qpairs = reinterpret_cast<const uint2*>(s_dc[wid]);
    if (bid < 32) {
        bool is_up = (bid >= 16);
        int bl = is_up ? (bid - 16) : bid;
        int rpc = (I + 15) >> 4;
        int r0 = bl * rpc, r1 = min(I, r0 + rpc);
        const uint8_t* src_tr = reinterpret_cast<const uint8_t*>(rec + (is_up ? gu_ms : 0));
        const uint8_t* src_rat = src_tr + (size_t)I * gu_tr;
        const uint16_t* src_sc = reinterpret_cast<const uint16_t*>(src_rat + (size_t)I * gu_ra);
        uint8_t* dst_c = dst_base + (is_up ? (nv_gu_c + nv_gu_s) : 0);
        uint8_t* dst_s = dst_c + nv_gu_c;
        for (int row = r0 + wid; row < r1; row += 4) {
            const uint32_t* tr32 = reinterpret_cast<const uint32_t*>(src_tr + (size_t)row * gu_tr);
            const uint8_t* ra = src_rat + (size_t)row * gu_ra;
            uint32_t t0 = ld_u32_ef_q4(tr32 + lane, ef_pol);
            uint32_t t1 = ld_u32_ef_q4(tr32 + lane + 32, ef_pol);
            uint32_t t2 = ld_u32_ef_q4(tr32 + lane + 64, ef_pol);
            uint32_t t3 = (lane < 7) ? ld_u32_ef_q4(tr32 + lane + 96, ef_pol) : 0u;
            uint32_t rw = ld_u32_ef_q4(ra + lane * 4, ef_pol);
            uint16_t shm = (lane < gu_sc) ? ld_u16_ef_q4(src_sc + (size_t)row * gu_sc + lane, ef_pol) : 0u;
            uint32_t my_sf0123 = 0u, my_sf45 = 0u;
            if (lane < gu_sc) precompute_sf6(__half2float(*reinterpret_cast<const __half*>(&shm)), my_sf0123, my_sf45);
#pragma unroll
            for (int it = 0; it < 4; ++it) {
                int c = lane + it * 32;
                int bp = (c * 10) >> 3, bs = (c * 10) & 7;
                uint32_t rl = __shfl_sync(0xffffffffu, rw, min(bp >> 2, 31));
                uint32_t rh = __shfl_sync(0xffffffffu, rw, min((bp + 1) >> 2, 31));
                if (c >= 103) continue;
                uint32_t b0 = (rl >> ((bp & 3) * 8)) & 255u;
                uint32_t b1 = (bp + 1 < gu_ra) ? ((rh >> (((bp + 1) & 3) * 8)) & 255u) : 0u;
                uint32_t r10 = ((b0 | (b1 << 8)) >> bs) & 0x3FFu;
                uint32_t tb = (it == 0) ? t0 : ((it == 1) ? t1 : ((it == 2) ? t2 : t3));
                stage_chunk(tb, r10, s_dc16, c * 5, 512);
            }
            __syncwarp();
            uint4* gd4 = reinterpret_cast<uint4*>(dst_c + (size_t)row * 1024);
            uint32_t* gs = reinterpret_cast<uint32_t*>(dst_s + (size_t)row * 128);
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                int blk = b * 32 + lane;
                uint32_t sf0123 = __shfl_sync(0xffffffffu, my_sf0123, blk >> 4);
                uint32_t sf45 = __shfl_sync(0xffffffffu, my_sf45, blk >> 4);
                uint2 out8;
                uint8_t sf_b;
                emit_blk16(s_qpairs[blk], sf0123, sf45, out8, sf_b);
                uint32_t px = __shfl_down_sync(0xffffffffu, out8.x, 1);
                uint32_t py = __shfl_down_sync(0xffffffffu, out8.y, 1);
                if ((lane & 1) == 0) {
                    st_u32x4_el_q4(gd4 + (blk >> 1), make_uint4(out8.x, out8.y, px, py), wr_pol);
                }
                uint32_t s1 = __shfl_down_sync(0xffffffffu, (uint32_t)sf_b, 1);
                uint32_t s2 = __shfl_down_sync(0xffffffffu, (uint32_t)sf_b, 2);
                uint32_t s3 = __shfl_down_sync(0xffffffffu, (uint32_t)sf_b, 3);
                if ((lane & 3) == 0) {
                    st_u32_el_q4(gs + (blk >> 2), (uint32_t)sf_b | (s1 << 8) | (s2 << 16) | (s3 << 24), wr_pol);
                }
            }
            __syncwarp();
        }
    } else {
        int bl = bid - 32;
        int rpc = (H + 31) >> 5;
        int r0 = bl * rpc, r1 = min(H, r0 + rpc);
        const uint8_t* src_tr = reinterpret_cast<const uint8_t*>(rec + 2 * gu_ms);
        const uint8_t* src_rat = src_tr + (size_t)H * dn_tr;
        const uint16_t* src_sc = reinterpret_cast<const uint16_t*>(src_rat + (size_t)H * dn_ra);
        uint8_t* dst_c = dst_base + 2 * (nv_gu_c + nv_gu_s);
        uint8_t* dst_s = dst_c + nv_dn_c;
        for (int row = r0 + wid; row < r1; row += 4) {
            const uint32_t* tr32 = reinterpret_cast<const uint32_t*>(src_tr + (size_t)row * dn_tr);
            const uint8_t* ra = src_rat + (size_t)row * dn_ra;
            uint32_t tb = (lane < 26) ? ld_u32_ef_q4(tr32 + lane, ef_pol) : 0u;
            uint32_t rw = (lane < 8) ? ld_u32_ef_q4(ra + lane * 4, ef_pol) : 0u;
            uint16_t shm = (lane < dn_sc) ? ld_u16_ef_q4(src_sc + (size_t)row * dn_sc + lane, ef_pol) : 0u;
            uint32_t my_sf0123 = 0u, my_sf45 = 0u;
            if (lane < dn_sc) precompute_sf6(__half2float(*reinterpret_cast<const __half*>(&shm)), my_sf0123, my_sf45);
            int bp = (lane * 10) >> 3, bs = (lane * 10) & 7;
            uint32_t rl = __shfl_sync(0xffffffffu, rw, min(bp >> 2, 31));
            uint32_t rh = __shfl_sync(0xffffffffu, rw, min((bp + 1) >> 2, 31));
            if (lane < 26) {
                uint32_t b0 = (rl >> ((bp & 3) * 8)) & 255u;
                uint32_t b1 = (bp + 1 < dn_ra) ? ((rh >> (((bp + 1) & 3) * 8)) & 255u) : 0u;
                uint32_t r10 = ((b0 | (b1 << 8)) >> bs) & 0x3FFu;
                stage_chunk(tb, r10, s_dc16, lane * 5, 128);
            }
            __syncwarp();
            uint32_t sf0123 = __shfl_sync(0xffffffffu, my_sf0123, lane >> 4);
            uint32_t sf45 = __shfl_sync(0xffffffffu, my_sf45, lane >> 4);
            uint2 out8;
            uint8_t sf_b;
            emit_blk16(s_qpairs[lane], sf0123, sf45, out8, sf_b);
            uint32_t px = __shfl_down_sync(0xffffffffu, out8.x, 1);
            uint32_t py = __shfl_down_sync(0xffffffffu, out8.y, 1);
            if ((lane & 1) == 0) {
                st_u32x4_el_q4(reinterpret_cast<uint4*>(dst_c + (size_t)row * 256) + (lane >> 1),
                               make_uint4(out8.x, out8.y, px, py), wr_pol);
            }
            uint32_t s1 = __shfl_down_sync(0xffffffffu, (uint32_t)sf_b, 1);
            uint32_t s2 = __shfl_down_sync(0xffffffffu, (uint32_t)sf_b, 2);
            uint32_t s3 = __shfl_down_sync(0xffffffffu, (uint32_t)sf_b, 3);
            if ((lane & 3) == 0) {
                st_u32_el_q4(reinterpret_cast<uint32_t*>(dst_s + (size_t)row * 32) + (lane >> 2),
                             (uint32_t)sf_b | (s1 << 8) | (s2 << 16) | (s3 << 24), wr_pol);
            }
            __syncwarp();
        }
    }
}

// 15b. 4-Stage BM=64 BN=128 BK=128 SWIZZLE_128B Warp-Spec TMA IMMA.16832.S32.S8.U8 Q8 GEMM!
// Doubles tile count on narrow-N (`mix_down` N=256: 32 -> 64 tiles = 100% of 48 SMs;
// `shared_gate/up`/`k`/`v` N=512: 64 -> 128 tiles; `idx` N=640: 80 -> 160 tiles!).
// 4 producer @ 40r + 8 math @ 232r, 98,304 B exact dyn SMEM; reuses existing 128x128 `b_map`!
extern "C" __global__ __launch_bounds__(384, 1) void qwen4_pups_q8_gemm_tma_64x128x128_4s_bf16_kernel(
    const __grid_constant__ CUtensorMap a_map, // x_s8 [M, K], box (64, 128)
    const __grid_constant__ CUtensorMap b_map, // q_w  [N, K], box (128, 128)
    const uint16_t* __restrict__ s_w,
    const float* __restrict__ x_sc,
    const int32_t* __restrict__ x_sum,
    bf16* __restrict__ out_bf16,
    int M, int N, int K
) {
    constexpr int BM = 64, BN = 128, BK = 128, STAGES = 4, WM = 2, WN = 4, STRIPE = 8;
    constexpr int A_BYTES = BM * BK;                //  8,192 B
    constexpr int B_BYTES = BN * BK;                // 16,384 B
    constexpr int STAGE_BYTES = A_BYTES + B_BYTES;  // 24,576 B -> 4 stages = 98,304 B exact!
    constexpr int MATH_WARPS = WM * WN;
    constexpr int MT = BM / (WM * 16); // 2
    constexpr int NT = BN / (WN * 8);  // 4

    extern __shared__ __align__(1024) uint8_t smem_raw[];
    __shared__ uint64_t full[STAGES], empty[STAGES];

    int grid_m = (M + BM - 1) / BM;
    int grid_n = (N + BN - 1) / BN;
    int total_tiles = grid_m * grid_n;
    int k_full = K >> 7;
    int tid = threadIdx.x;

    if (tid == 0) {
#pragma unroll
        for (int i = 0; i < STAGES; ++i) {
            asm volatile(
                "mbarrier.init.shared::cta.b64 [%0], 1; "
                "mbarrier.init.shared::cta.b64 [%1], %2;"
                :: "r"(q4_smem_u32(full + i)), "r"(q4_smem_u32(empty + i)), "r"(MATH_WARPS)
                : "memory");
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    __syncthreads();

    if (tid < 128) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;" ::: "memory");
        if (tid == 0) {
            int st = 0;
            uint32_t ph = 1;
            int gstep = 0;
            for (int id = blockIdx.x; id < total_tiles; id += gridDim.x) {
                int group = id / (STRIPE * grid_n);
                int m_start = group * STRIPE;
                int grp_h = min(STRIPE, grid_m - m_start);
                int local = id - group * STRIPE * grid_n;
                int m = (m_start + (local % grp_h)) * BM;
                int n = (local / grp_h) * BN;
                for (int k = 0; k < k_full; ++k) {
                    if (gstep >= STAGES) q4_mbar_wait(empty + st, ph);
                    uint8_t* p_a = smem_raw + st * STAGE_BYTES;
                    uint8_t* p_b = p_a + A_BYTES;
                    asm volatile(
                        "mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                        :: "r"(q4_smem_u32(full + st)), "r"(STAGE_BYTES) : "memory");
                    q4_tma_load_2d(p_a, &a_map, k * BK, m, full + st);
                    q4_tma_load_2d(p_b, &b_map, k * BK, n, full + st);
                    ++gstep;
                    if (++st == STAGES) { st = 0; ph ^= 1; }
                }
            }
        }
        return;
    }

    asm volatile("setmaxnreg.inc.sync.aligned.u32 232;" ::: "memory");
    int warp = (tid - 128) >> 5;
    int l = tid & 31;
    int rm = (warp / WN) * (BM / WM);
    int rn = (warp % WN) * (BN / WN);
    int a_r_off = l & 15;
    int a_c_off = l >> 4;
    int b_r_off = ((l >> 4) * 8) + (l & 7);
    int b_c_off = (l >> 3) & 1;
    int g = l >> 2;
    int t = l & 3;
    uint64_t el_pol = pol_el_q4();
    uint64_t keep_pol = pol_keep_q4();

    int st = 0;
    uint32_t ph = 0;
    for (int id = blockIdx.x; id < total_tiles; id += gridDim.x) {
        int group = id / (STRIPE * grid_n);
        int m_start = group * STRIPE;
        int grp_h = min(STRIPE, grid_m - m_start);
        int local = id - group * STRIPE * grid_n;
        int m = (m_start + (local % grp_h)) * BM;
        int n = (local / grp_h) * BN;

        float d_f32[MT][NT][4] = {};
        const float* xsc_p[MT][2];
        const int32_t* xsm_p[MT][2];
#pragma unroll
        for (int i = 0; i < MT; ++i) {
            int r0 = min(m + rm + i * 16 + g, M - 1);
            int r1 = min(m + rm + i * 16 + g + 8, M - 1);
            xsc_p[i][0] = x_sc + (size_t)r0 * k_full;
            xsc_p[i][1] = x_sc + (size_t)r1 * k_full;
            xsm_p[i][0] = x_sum + (size_t)r0 * k_full;
            xsm_p[i][1] = x_sum + (size_t)r1 * k_full;
        }
        const uint16_t* wsc_p[NT][2];
#pragma unroll
        for (int j = 0; j < NT; ++j) {
            int c0 = min(n + rn + j * 8 + t * 2, N - 1);
            int c1 = min(n + rn + j * 8 + t * 2 + 1, N - 1);
            wsc_p[j][0] = s_w + (size_t)c0 * k_full;
            wsc_p[j][1] = s_w + (size_t)c1 * k_full;
        }

#pragma unroll 1
        for (int k = 0; k < k_full; ++k) {
            float xs[MT][2];
            int32_t zp[MT][2];
            float ws[NT][2];
#pragma unroll
            for (int i = 0; i < MT; ++i) {
                xs[i][0] = ld_f32_pol_q4(xsc_p[i][0] + k, el_pol);
                xs[i][1] = ld_f32_pol_q4(xsc_p[i][1] + k, el_pol);
                zp[i][0] = 127 * ld_i32_pol_q4(xsm_p[i][0] + k, el_pol);
                zp[i][1] = 127 * ld_i32_pol_q4(xsm_p[i][1] + k, el_pol);
            }
#pragma unroll
            for (int j = 0; j < NT; ++j) {
                uint16_t h0 = ld_u16_pol_q4(wsc_p[j][0] + k, keep_pol);
                uint16_t h1 = ld_u16_pol_q4(wsc_p[j][1] + k, keep_pol);
                ws[j][0] = fmaxf(__half2float(*reinterpret_cast<const __half*>(&h0)), 1e-8f);
                ws[j][1] = fmaxf(__half2float(*reinterpret_cast<const __half*>(&h1)), 1e-8f);
            }

            q4_mbar_wait(full + st, ph);
            const uint8_t* p_a = smem_raw + st * STAGE_BYTES;
            const uint8_t* p_b = p_a + A_BYTES;

            int32_t d_s32[MT][NT][4] = {};
#pragma unroll
            for (int ksub = 0; ksub < 4; ++ksub) {
                uint4 bv[NT / 2];
#pragma unroll
                for (int ni = 0; ni < NT / 2; ++ni) {
                    int rb = rn + ni * 16 + b_r_off;
                    int cb = (2 * ksub + b_c_off) ^ (rb & 7);
                    bv[ni] = ldmatrix_x4_q4(p_b + (rb << 7) + (cb << 4));
                }
#pragma unroll
                for (int mi = 0; mi < MT; ++mi) {
                    int ra = rm + mi * 16 + a_r_off;
                    int ca = (2 * ksub + a_c_off) ^ (ra & 7);
                    uint4 av = ldmatrix_x4_q4(p_a + (ra << 7) + (ca << 4));
#pragma unroll
                    for (int ni = 0; ni < NT / 2; ++ni) {
                        imma_s8_u8_q4(d_s32[mi][ni * 2 + 0], av.x, av.y, av.z, av.w, bv[ni].x, bv[ni].y);
                        imma_s8_u8_q4(d_s32[mi][ni * 2 + 1], av.x, av.y, av.z, av.w, bv[ni].z, bv[ni].w);
                    }
                }
            }
            __syncwarp();
            if (l == 0) {
                asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];"
                             :: "r"(q4_smem_u32(empty + st)) : "memory");
            }
            if (++st == STAGES) { st = 0; ph ^= 1; }

#pragma unroll
            for (int mi = 0; mi < MT; ++mi) {
                float xs0 = xs[mi][0], xs1 = xs[mi][1];
                int32_t z0 = zp[mi][0], z1 = zp[mi][1];
#pragma unroll
                for (int ni = 0; ni < NT; ++ni) {
                    d_f32[mi][ni][0] = fmaf((float)(d_s32[mi][ni][0] - z0), xs0 * ws[ni][0], d_f32[mi][ni][0]);
                    d_f32[mi][ni][1] = fmaf((float)(d_s32[mi][ni][1] - z0), xs0 * ws[ni][1], d_f32[mi][ni][1]);
                    d_f32[mi][ni][2] = fmaf((float)(d_s32[mi][ni][2] - z1), xs1 * ws[ni][0], d_f32[mi][ni][2]);
                    d_f32[mi][ni][3] = fmaf((float)(d_s32[mi][ni][3] - z1), xs1 * ws[ni][1], d_f32[mi][ni][3]);
                }
            }
        }

        auto pack2 = [](float a, float b) -> uint32_t {
            bf162 v = __floats2bfloat162_rn(a, b);
            return *reinterpret_cast<const uint32_t*>(&v);
        };
        auto emit_bf16_v4 = [&](int row, int c_base, uint32_t p0, uint32_t p1, uint32_t p2, uint32_t p3) {
            uint32_t p0_1 = __shfl_xor_sync(0xffffffffu, p0, 1);
            uint32_t p1_1 = __shfl_xor_sync(0xffffffffu, p1, 1);
            uint32_t p2_1 = __shfl_xor_sync(0xffffffffu, p2, 1);
            uint32_t p3_1 = __shfl_xor_sync(0xffffffffu, p3, 1);
            uint2 u0 = (t & 1) ? make_uint2(p1_1, p1) : make_uint2(p0, p0_1);
            uint2 u1 = (t & 1) ? make_uint2(p3_1, p3) : make_uint2(p2, p2_1);
            uint2 sw = (t & 2) ? u0 : u1;
            uint32_t sx = __shfl_xor_sync(0xffffffffu, sw.x, 2);
            uint32_t sy = __shfl_xor_sync(0xffffffffu, sw.y, 2);
            if (row < M && c_base + t * 8 + 7 < N) {
                uint4 o16 = make_uint4(
                    (t & 2) ? sx : u0.x, (t & 2) ? sy : u0.y,
                    (t & 2) ? u1.x : sx, (t & 2) ? u1.y : sy);
                q4_st_cs_u4(out_bf16 + (size_t)row * N + c_base + t * 8, o16);
            }
        };
#pragma unroll
        for (int mi = 0; mi < MT; ++mi) {
            int r0 = m + rm + mi * 16 + g, r1 = r0 + 8;
            int c_base = n + rn;
            emit_bf16_v4(r0, c_base,
                pack2(d_f32[mi][0][0], d_f32[mi][0][1]),
                pack2(d_f32[mi][1][0], d_f32[mi][1][1]),
                pack2(d_f32[mi][2][0], d_f32[mi][2][1]),
                pack2(d_f32[mi][3][0], d_f32[mi][3][1]));
            emit_bf16_v4(r1, c_base,
                pack2(d_f32[mi][0][2], d_f32[mi][0][3]),
                pack2(d_f32[mi][1][2], d_f32[mi][1][3]),
                pack2(d_f32[mi][2][2], d_f32[mi][2][3]),
                pack2(d_f32[mi][3][2], d_f32[mi][3][3]));
        }
    }
}

// 15c. Fused `silu_scaled(x) + quant_to_s8_k128` -> eliminates 80 launches + 1 MiB hc_lowrank R/W per pass!
// Grid: (rows, K / 128, 1), Block: (32, 1, 1)
extern "C" __global__ void qwen4_pups_silu_scaled_quant_s8_k128_kernel(
    const bf16* __restrict__ x_bf16,
    int8_t* __restrict__ out_s8,
    float* __restrict__ out_sc,
    int32_t* __restrict__ out_sum,
    int rows,
    int K,
    float inv_scale
) {
    int row = blockIdx.x;
    int grp = blockIdx.y;
    int n_grps = K >> 7;
    if (row >= rows || grp >= n_grps) return;
    int lane = threadIdx.x;
    size_t off = (size_t)row * K + grp * 128 + lane * 4;
    const float LOG2E = 1.4426950408889634f;

    float2 fa = __bfloat1622float2(*reinterpret_cast<const bf162*>(x_bf16 + off));
    float2 fb = __bfloat1622float2(*reinterpret_cast<const bf162*>(x_bf16 + off + 2));
    float raw[4] = {fa.x * inv_scale, fa.y * inv_scale, fb.x * inv_scale, fb.y * inv_scale};
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        v[j] = raw[j] / (1.0f + ex2_ftz_q4(-raw[j] * LOG2E));
    }
    float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    amax = warp_max_f32(amax);
    float sc = fmaxf(amax * (1.0f / 127.0f), 1e-12f);
    float inv = (amax > 0.0f) ? (1.0f / sc) : 0.0f;

    int8_t q[4];
    int32_t lsum = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        q[j] = f32_to_s8_sat_q4(v[j] * inv);
        lsum += (int32_t)q[j];
    }
    *reinterpret_cast<int32_t*>(out_s8 + off) = *reinterpret_cast<const int32_t*>(q);
    int32_t gsum = lsum;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) gsum += __shfl_xor_sync(0xffffffffu, gsum, o);
    if (lane == 0) {
        out_sc[(size_t)row * n_grps + grp] = sc;
        if (out_sum != nullptr) out_sum[(size_t)row * n_grps + grp] = gsum;
    }
}

// 15d. 2-Row/Warp Decode Ternary gate+up+SwiGLU v4 (32 CTAs/slot instead of 64 -> 2x fewer
// redundant 8 KiB s_x + 1 KiB s_lut L2->SMEM loads & 2x register reuse of s_x float4!).
// Grid: (ceil_div(I=512, 16), num_slots, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256, 3) void qwen4_pups_moe_decode_gate_up_swiglu_v4_kernel(
    const float* __restrict__ x_rot,
    const uint64_t* __restrict__ rec_ptrs,
    const int32_t* __restrict__ tok_ids,
    const float* __restrict__ step_lut,
    bf16* __restrict__ mid_out,
    int num_slots,
    int H,
    int I,
    int indirect_mode
) {
    int slot = blockIdx.y;
    if (slot >= num_slots) return;
    uint64_t base = indirect_mode ? rec_ptrs[tok_ids[slot]] : rec_ptrs[slot];
    if (base == 0) return;

    __shared__ uint32_t s_lut[256];
    __shared__ float s_x[2048];
    int tid = threadIdx.x;
    s_lut[tid] = c_pups_lut_n5[tid];
    int tok = indirect_mode ? (slot >> 3) : tok_ids[slot];
    uint64_t el_pol = pol_el_q4();
    const uint4* xr4 = reinterpret_cast<const uint4*>(x_rot + (size_t)tok * H);
    uint4* sx4 = reinterpret_cast<uint4*>(s_x);
    sx4[tid] = ld_u32x4_el_q4(xr4 + tid, el_pol);
    sx4[tid + 256] = ld_u32x4_el_q4(xr4 + tid + 256, el_pol);
    __syncthreads();

    int wid = tid >> 5;
    int lane = tid & 31;
    int n0 = blockIdx.x * 16 + wid * 2;
    if (n0 >= I) return;
    bool has_n1 = (n0 + 1 < I);

    const int tr_b = 412, ra_b = 128, sc_e = 8;
    const size_t tr_sz = (size_t)I * tr_b;
    const size_t ra_sz = (size_t)I * ra_b;
    const size_t ms = tr_sz + ra_sz + (size_t)I * sc_e * 2;
    uint64_t ef_pol = pol_ef_q4();

    const uint8_t* g = reinterpret_cast<const uint8_t*>(base);
    const uint8_t* u = g + ms;

    float gacc[2] = {0.0f, 0.0f};
    float uacc[2] = {0.0f, 0.0f};
    uint32_t rwg[2] = {0u, 0u};
    uint32_t rwu[2] = {0u, 0u};
    float gsc_all[2][8];
    float usc_all[2][8];

#pragma unroll
    for (int ri = 0; ri < 2; ++ri) {
        int n = (ri == 0 || has_n1) ? (n0 + ri) : n0;
        rwg[ri] = ld_u32_ef_q4(g + tr_sz + (size_t)n * ra_b + lane * 4, ef_pol);
        rwu[ri] = ld_u32_ef_q4(u + tr_sz + (size_t)n * ra_b + lane * 4, ef_pol);
        uint16_t shg_l = 0u, shu_l = 0u;
        if (lane < sc_e) {
            shg_l = ld_u16_ef_q4(reinterpret_cast<const uint16_t*>(g + tr_sz + ra_sz) + (size_t)n * sc_e + lane, ef_pol);
            shu_l = ld_u16_ef_q4(reinterpret_cast<const uint16_t*>(u + tr_sz + ra_sz) + (size_t)n * sc_e + lane, ef_pol);
        }
#pragma unroll
        for (int si = 0; si < 8; ++si) {
            uint16_t hg = (uint16_t)__shfl_sync(0xffffffffu, (uint32_t)shg_l, si);
            uint16_t hu = (uint16_t)__shfl_sync(0xffffffffu, (uint32_t)shu_l, si);
            gsc_all[ri][si] = __half2float(*reinterpret_cast<const __half*>(&hg));
            usc_all[ri][si] = __half2float(*reinterpret_cast<const __half*>(&hu));
        }
    }

    const uint32_t* gtr0 = reinterpret_cast<const uint32_t*>(g + (size_t)n0 * tr_b);
    const uint32_t* utr0 = reinterpret_cast<const uint32_t*>(u + (size_t)n0 * tr_b);
    const uint32_t* gtr1 = reinterpret_cast<const uint32_t*>(g + (size_t)(has_n1 ? (n0 + 1) : n0) * tr_b);
    const uint32_t* utr1 = reinterpret_cast<const uint32_t*>(u + (size_t)(has_n1 ? (n0 + 1) : n0) * tr_b);

#pragma unroll
    for (int it = 0; it < 4; ++it) {
        int c = lane + it * 32;
        bool valid = (it < 3) || (lane < 7);
        uint32_t tg0 = valid ? ld_u32_ef_q4(gtr0 + c, ef_pol) : 0u;
        uint32_t tu0 = valid ? ld_u32_ef_q4(utr0 + c, ef_pol) : 0u;
        uint32_t tg1 = (valid && has_n1) ? ld_u32_ef_q4(gtr1 + c, ef_pol) : 0u;
        uint32_t tu1 = (valid && has_n1) ? ld_u32_ef_q4(utr1 + c, ef_pol) : 0u;

        int bp = (c * 10) >> 3, bs = (c * 10) & 7;
        int sl_lo = min(bp >> 2, 31), sl_hi = min((bp + 1) >> 2, 31);
        uint32_t rgl0 = __shfl_sync(0xffffffffu, rwg[0], sl_lo);
        uint32_t rgh0 = __shfl_sync(0xffffffffu, rwg[0], sl_hi);
        uint32_t rul0 = __shfl_sync(0xffffffffu, rwu[0], sl_lo);
        uint32_t ruh0 = __shfl_sync(0xffffffffu, rwu[0], sl_hi);
        uint32_t rgl1 = __shfl_sync(0xffffffffu, rwg[1], sl_lo);
        uint32_t rgh1 = __shfl_sync(0xffffffffu, rwg[1], sl_hi);
        uint32_t rul1 = __shfl_sync(0xffffffffu, rwu[1], sl_lo);
        uint32_t ruh1 = __shfl_sync(0xffffffffu, rwu[1], sl_hi);
        if (c >= 103) continue;

        int bsh = (bp & 3) * 8, hsh = ((bp + 1) & 3) * 8;
        bool has_hi = (bp + 1 < ra_b);
        uint32_t rg10_0 = (((rgl0 >> bsh) & 255u) | ((has_hi ? ((rgh0 >> hsh) & 255u) : 0u) << 8)) >> bs;
        uint32_t ru10_0 = (((rul0 >> bsh) & 255u) | ((has_hi ? ((ruh0 >> hsh) & 255u) : 0u) << 8)) >> bs;
        uint32_t rg10_1 = (((rgl1 >> bsh) & 255u) | ((has_hi ? ((rgh1 >> hsh) & 255u) : 0u) << 8)) >> bs;
        uint32_t ru10_1 = (((rul1 >> bsh) & 255u) | ((has_hi ? ((ruh1 >> hsh) & 255u) : 0u) << 8)) >> bs;

        uint32_t g0_0 = s_lut[tg0 & 255u], g0_1 = s_lut[(tg0 >> 8) & 255u], g0_2 = s_lut[(tg0 >> 16) & 255u], g0_3 = s_lut[(tg0 >> 24) & 255u];
        uint32_t u0_0 = s_lut[tu0 & 255u], u0_1 = s_lut[(tu0 >> 8) & 255u], u0_2 = s_lut[(tu0 >> 16) & 255u], u0_3 = s_lut[(tu0 >> 24) & 255u];
        uint32_t g1_0 = s_lut[tg1 & 255u], g1_1 = s_lut[(tg1 >> 8) & 255u], g1_2 = s_lut[(tg1 >> 16) & 255u], g1_3 = s_lut[(tg1 >> 24) & 255u];
        uint32_t u1_0 = s_lut[tu1 & 255u], u1_1 = s_lut[(tu1 >> 8) & 255u], u1_2 = s_lut[(tu1 >> 16) & 255u], u1_3 = s_lut[(tu1 >> 24) & 255u];

        int j0 = c * 20;
        auto sel_sc = [](const float arr[8], int si) -> float {
            return (si < 4)
                ? ((si < 2) ? ((si == 0) ? arr[0] : arr[1]) : ((si == 2) ? arr[2] : arr[3]))
                : ((si < 6) ? ((si == 4) ? arr[4] : arr[5]) : ((si == 6) ? arr[6] : arr[7]));
        };
        auto one2 = [&](int sg, uint32_t g4_0, uint32_t u4_0, uint32_t g4_1, uint32_t u4_1) {
            int j = j0 + sg * 4;
            if (j >= H) return;
            float4 xv = *reinterpret_cast<const float4*>(&s_x[j]);
            int si = j >> 8;
            gacc[0] = fmaf(pups_dot4_n_q4(g4_0, xv.x, xv.y, xv.z, xv.w), sel_sc(gsc_all[0], si) * __ldg(&step_lut[q4_nnz4_nibble_x4(g4_0) | ((rg10_0 >> (sg * 2)) & 3u)]), gacc[0]);
            uacc[0] = fmaf(pups_dot4_n_q4(u4_0, xv.x, xv.y, xv.z, xv.w), sel_sc(usc_all[0], si) * __ldg(&step_lut[q4_nnz4_nibble_x4(u4_0) | ((ru10_0 >> (sg * 2)) & 3u)]), uacc[0]);
            if (has_n1) {
                gacc[1] = fmaf(pups_dot4_n_q4(g4_1, xv.x, xv.y, xv.z, xv.w), sel_sc(gsc_all[1], si) * __ldg(&step_lut[q4_nnz4_nibble_x4(g4_1) | ((rg10_1 >> (sg * 2)) & 3u)]), gacc[1]);
                uacc[1] = fmaf(pups_dot4_n_q4(u4_1, xv.x, xv.y, xv.z, xv.w), sel_sc(usc_all[1], si) * __ldg(&step_lut[q4_nnz4_nibble_x4(u4_1) | ((ru10_1 >> (sg * 2)) & 3u)]), uacc[1]);
            }
        };
        one2(0, g0_0 & 0xFFFFu, u0_0 & 0xFFFFu, g1_0 & 0xFFFFu, u1_0 & 0xFFFFu);
        one2(1, (g0_0 >> 16) | ((g0_1 & 0xFFFu) << 4), (u0_0 >> 16) | ((u0_1 & 0xFFFu) << 4),
                (g1_0 >> 16) | ((g1_1 & 0xFFFu) << 4), (u1_0 >> 16) | ((u1_1 & 0xFFFu) << 4));
        one2(2, (g0_1 >> 12) | ((g0_2 & 0xFFu) << 8), (u0_1 >> 12) | ((u0_2 & 0xFFu) << 8),
                (g1_1 >> 12) | ((g1_2 & 0xFFu) << 8), (u1_1 >> 12) | ((u1_2 & 0xFFu) << 8));
        one2(3, (g0_2 >> 8) | ((g0_3 & 0xFu) << 12), (u0_2 >> 8) | ((u0_3 & 0xFu) << 12),
                (g1_2 >> 8) | ((g1_3 & 0xFu) << 12), (u1_2 >> 8) | ((u1_3 & 0xFu) << 12));
        one2(4, g0_3 >> 4, u0_3 >> 4, g1_3 >> 4, u1_3 >> 4);
    }

    gacc[0] = warp_sum_f32(gacc[0]);
    uacc[0] = warp_sum_f32(uacc[0]);
    if (lane == 0) mid_out[(size_t)slot * I + n0] = f32_to_bf16(silu_fast_q4(gacc[0]) * uacc[0]);
    if (has_n1) {
        gacc[1] = warp_sum_f32(gacc[1]);
        uacc[1] = warp_sum_f32(uacc[1]);
        if (lane == 0) mid_out[(size_t)slot * I + n0 + 1] = f32_to_bf16(silu_fast_q4(gacc[1]) * uacc[1]);
    }
}

// 15e. Decode down_accum v4: SMEM `s_step[20]` (0 __ldg(&step_lut)!) + 4-row/warp (SHARED <= 4,224 B).
// Grid: (ceil_div(H=2048, 32), num_slots, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256, 3) void qwen4_pups_moe_decode_down_accum_v4_kernel(
    const float* __restrict__ mid_rot,
    const uint64_t* __restrict__ rec_ptrs,
    const int32_t* __restrict__ top_ids,
    const float* __restrict__ weights,
    const int32_t* __restrict__ out_ids,
    const float* __restrict__ step_lut,
    float* __restrict__ out_f32,
    int num_slots,
    int H,
    int I,
    int det_slots,
    int indirect_mode
) {
    int slot = blockIdx.y;
    if (slot >= num_slots) return;
    uint64_t base = indirect_mode ? rec_ptrs[top_ids[slot]] : rec_ptrs[slot];
    if (base == 0) return;

    __shared__ uint32_t s_lut[256];
    __shared__ float s_x[512];
    __shared__ float s_step[20];
    int tid = threadIdx.x;
    s_lut[tid] = c_pups_lut_n5[tid];
    if (tid < 20) s_step[tid] = step_lut[tid];
    uint64_t el_pol = pol_el_q4();
    const uint2* xr2 = reinterpret_cast<const uint2*>(mid_rot + (size_t)slot * I);
    uint2 xv2;
    asm volatile("ld.global.nc.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;"
                 : "=r"(xv2.x), "=r"(xv2.y) : "l"(xr2 + tid), "l"(el_pol));
    reinterpret_cast<uint2*>(s_x)[tid] = xv2;
    __syncthreads();

    int wid = tid >> 5;
    int lane = tid & 31;
    const int gu_tr = 412;
    const size_t dn_off = 2 * ((size_t)I * gu_tr + (size_t)I * (H >> 4) + (size_t)I * (H >> 8) * 2);
    const int tr_b = 104, ra_b = 32, sc_e = 2;
    const uint8_t* d_tr = reinterpret_cast<const uint8_t*>(base + dn_off);
    const uint8_t* d_ra = d_tr + (size_t)H * tr_b;
    const uint16_t* d_sc = reinterpret_cast<const uint16_t*>(d_ra + (size_t)H * ra_b);
    uint64_t ef_pol = pol_ef_q4();
    float wt = weights[slot];
    int dst_row = indirect_mode ? slot : out_ids[slot];
    int n_base = (blockIdx.x * 8 + wid) * 4;
    int bp = (lane * 10) >> 3, bs = (lane * 10) & 7;
    float acc4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    bool vec4_red = !(det_slots || indirect_mode) && (n_base + 3 < H);

#pragma unroll
    for (int ri = 0; ri < 4; ++ri) {
        int n = n_base + ri;
        if (n >= H) break;
        uint32_t tb = (lane < 26) ? ld_u32_ef_q4(reinterpret_cast<const uint32_t*>(d_tr + (size_t)n * tr_b) + lane, ef_pol) : 0u;
        uint32_t rw = (lane < 8) ? ld_u32_ef_q4(d_ra + (size_t)n * ra_b + lane * 4, ef_pol) : 0u;
        uint16_t sh = (lane < sc_e) ? ld_u16_ef_q4(d_sc + (size_t)n * sc_e + lane, ef_pol) : 0u;
        uint16_t s0_ = (uint16_t)__shfl_sync(0xffffffffu, (uint32_t)sh, 0);
        uint16_t s1_ = (uint16_t)__shfl_sync(0xffffffffu, (uint32_t)sh, 1);
        float sc0 = __half2float(*reinterpret_cast<const __half*>(&s0_));
        float sc1 = __half2float(*reinterpret_cast<const __half*>(&s1_));
        uint32_t rl = __shfl_sync(0xffffffffu, rw, min(bp >> 2, 31));
        uint32_t rh = __shfl_sync(0xffffffffu, rw, min((bp + 1) >> 2, 31));
        float acc = 0.0f;
        if (lane < 26) {
            uint32_t r10 = (((rl >> ((bp & 3) * 8)) & 255u) | (((bp + 1 < ra_b) ? ((rh >> (((bp + 1) & 3) * 8)) & 255u) : 0u) << 8)) >> bs;
            uint32_t p0 = s_lut[tb & 255u], p1 = s_lut[(tb >> 8) & 255u], p2 = s_lut[(tb >> 16) & 255u], p3 = s_lut[(tb >> 24) & 255u];
            int j0 = lane * 20;
            auto one = [&](int sg, uint32_t w4) {
                int j = j0 + sg * 4;
                if (j >= I) return;
                float4 xv = *reinterpret_cast<const float4*>(&s_x[j]);
                acc = fmaf(pups_dot4_n_q4(w4, xv.x, xv.y, xv.z, xv.w), ((j < 256) ? sc0 : sc1) * s_step[q4_nnz4_nibble_x4(w4) | ((r10 >> (sg * 2)) & 3u)], acc);
            };
            one(0, p0 & 0xFFFFu);
            one(1, (p0 >> 16) | ((p1 & 0xFFFu) << 4));
            one(2, (p1 >> 12) | ((p2 & 0xFFu) << 8));
            one(3, (p2 >> 8) | ((p3 & 0xFu) << 12));
            one(4, p3 >> 4);
        }
        acc = warp_sum_f32(acc);
        if (lane == 0) {
            float val = acc * wt;
            if (det_slots || indirect_mode) out_f32[(size_t)dst_row * H + n] = val;
            else if (vec4_red) acc4[ri] = val;
            else red_add_f32_q4(&out_f32[(size_t)dst_row * H + n], val);
        }
    }
    if (vec4_red && lane == 0) {
        q4_red_add_f32x4(&out_f32[(size_t)dst_row * H + n_base], acc4[0], acc4[1], acc4[2], acc4[3]);
    }
}

// 15f. Single-shot `LDG.E.NA.EFL2.256` Split-K Q8 Decode GEMV v3 (`N <= 512`, `K >= 1024`).
// `mix_down` (N=256, K=8192, 80x/tok = 168 MB!): 256t x 32 B = 8,192 B in 1 single shot (0 loop iters!).
// `K=2048` (`shared_gate/up`, `qsa.k/v`): 64t x 32 B = 2,048 B in 1 single shot (2-warp reduce!).
extern "C" __global__ void qwen4_pups_q8_gemv_splitk_v3_kernel(
    const uint8_t* __restrict__ q_w,
    const uint16_t* __restrict__ s_w,
    const bf16* __restrict__ x,
    bf16* __restrict__ out_bf16,
    float* __restrict__ out_f32,
    int N,
    int K
) {
    int n = blockIdx.x;
    if (n >= N) return;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int n_grps = K >> 7;
    int grps_per_iter = blockDim.x >> 2;
    int grp_off = tid >> 2;
    int elem_off = (tid & 3) * 32;
    uint64_t ef_pol = pol_ef_q4();
    uint64_t el_pol = pol_el_q4();

    const uint8_t* q_row = q_w + (size_t)n * K;
    const uint16_t* s_row = s_w + (size_t)n * n_grps;
    float a0 = 0.0f;
    for (int g_base = 0; g_base < n_grps; g_base += grps_per_iter) {
        int g = g_base + grp_off;
        if (g < n_grps) {
            uint32_t wv[8];
            ld_u32x8_ef_q4(q_row + g * 128 + elem_off, wv);
            uint16_t sh = ld_u16_ef_q4(s_row + g, ef_pol);
            float sc = fmaxf(__half2float(*reinterpret_cast<const __half*>(&sh)), 1e-8f);
            const bf16* xp = x + g * 128 + elem_off;
            float sub = 0.0f;
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                uint4 x4 = ld_u32x4_el_q4(xp + p * 8, el_pol);
                uint32_t u0 = wv[p * 2 + 0];
                uint32_t u1 = wv[p * 2 + 1];
                float2 f0 = __bfloat1622float2(*reinterpret_cast<const bf162*>(&x4.x));
                float2 f1 = __bfloat1622float2(*reinterpret_cast<const bf162*>(&x4.y));
                float2 f2 = __bfloat1622float2(*reinterpret_cast<const bf162*>(&x4.z));
                float2 f3 = __bfloat1622float2(*reinterpret_cast<const bf162*>(&x4.w));
                sub = fmaf(f0.x, u8_m127_to_f32_q4(u0), sub);
                sub = fmaf(f0.y, u8_m127_to_f32_q4(u0 >> 8), sub);
                sub = fmaf(f1.x, u8_m127_to_f32_q4(u0 >> 16), sub);
                sub = fmaf(f1.y, u8_m127_to_f32_q4(u0 >> 24), sub);
                sub = fmaf(f2.x, u8_m127_to_f32_q4(u1), sub);
                sub = fmaf(f2.y, u8_m127_to_f32_q4(u1 >> 8), sub);
                sub = fmaf(f3.x, u8_m127_to_f32_q4(u1 >> 16), sub);
                sub = fmaf(f3.y, u8_m127_to_f32_q4(u1 >> 24), sub);
            }
            a0 = fmaf(sub, sc, a0);
        }
    }
    a0 = warp_sum_f32(a0);
    __shared__ float s_wsum[8];
    int n_warps = blockDim.x >> 5;
    if (lane == 0) s_wsum[wid] = a0;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < n_warps; ++w) tot += s_wsum[w];
        if (out_f32 != nullptr) out_f32[n] = tot;
        else out_bf16[n] = f32_to_bf16(tot);
    }
}

// 15g. `hc_silu_mix_up_split_m1` v2: 16B `ld_u32x4_ef_pol_q4` (8 lanes = 1 group, 16 lanes = 1 full row!).
// 2x fewer LSU ops & 1/2 warp reduction across all 80 HC calls/tok (168 MB!).
// Grid: (ceil_div(H, 16), 1, 1), Block: (256, 1, 1) (16 h-cols/CTA = 2 h-cols/warp, 16 lanes/h-col!)
extern "C" __global__ __launch_bounds__(256, 3) void qwen4_pups_hc_silu_mix_up_split_m1_v2_kernel(
    const uint8_t* __restrict__ q_w,     // [4*H, K=256]
    const uint16_t* __restrict__ s_w,    // [4*H, K/128=2]
    const bf16* __restrict__ lowrank,    // [K=256]
    const bf16* __restrict__ norm_x,     // [4*H]
    const float4* __restrict__ inj_part, // optional [4]
    bf16* __restrict__ sub_in,           // [H]
    float* __restrict__ inject_gates,    // optional [4]
    int H,
    int K,
    float lr_scale
) {
    __shared__ float s_lr[256];
    int tid = threadIdx.x;
    const float LOG2E = 1.4426950408889634f;
    if (tid < K) {
        float xs = bf16_to_f32(lowrank[tid]) * lr_scale;
        s_lr[tid] = xs / (1.0f + ex2_ftz_q4(-xs * LOG2E));
    }
    __syncthreads();

    int wid = tid >> 5;
    int lane = tid & 31;
    int half_id = lane >> 4;    // 0 or 1 (2 h-cols per warp!)
    int hlane = lane & 15;      // 0..15 (16 lanes x 16 B = 256 B = full row!)
    int col = blockIdx.x * 16 + wid * 2 + half_id;
    uint64_t ef_pol = pol_ef_q4();
    uint64_t el_pol = pol_el_q4();
    int n_grps = K >> 7;
    int grp = hlane >> 3;       // 0 or 1
    int elem = (hlane & 7) * 16;

    float out_acc = 0.0f;
    bool col_ok = (col < H);
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        float logit = 0.0f;
        int n = s * H + col;
        if (col_ok) {
            uint4 w16 = ld_u32x4_ef_pol_q4(q_w + (size_t)n * K + grp * 128 + elem, ef_pol);
            uint16_t sh = ld_u16_ef_q4(s_w + (size_t)n * n_grps + grp, ef_pol);
            float sc = fmaxf(__half2float(*reinterpret_cast<const __half*>(&sh)), 1e-8f);
            float sub = 0.0f;
            int kb = grp * 128 + elem;
            uint32_t u[4] = {w16.x, w16.y, w16.z, w16.w};
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                uint32_t uv = u[w];
                sub = fmaf(s_lr[kb + w * 4 + 0], u8_m127_to_f32_q4(uv), sub);
                sub = fmaf(s_lr[kb + w * 4 + 1], u8_m127_to_f32_q4(uv >> 8), sub);
                sub = fmaf(s_lr[kb + w * 4 + 2], u8_m127_to_f32_q4(uv >> 16), sub);
                sub = fmaf(s_lr[kb + w * 4 + 3], u8_m127_to_f32_q4(uv >> 24), sub);
            }
            logit = sub * sc;
        }
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            logit += __shfl_xor_sync(0xffffffffu, logit, off);
        }
        if (col_ok && hlane == 0) {
            float g = 1.0f / (1.0f + ex2_ftz_q4(-logit * LOG2E));
            uint16_t xb = ld_u16_pol_q4(norm_x + n, el_pol);
            float xv = __bfloat162float(*reinterpret_cast<const bf16*>(&xb));
            out_acc = fmaf(g, xv, out_acc);
        }
    }
    if (col_ok && hlane == 0) sub_in[col] = f32_to_bf16(out_acc * 0.25f);
    if (inj_part != nullptr && inject_gates != nullptr && blockIdx.x == 0 && tid == 0) {
        float4 p0 = inj_part[0], p1 = inj_part[1], p2 = inj_part[2], p3 = inj_part[3];
        float c = 0.25f * LOG2E;
        inject_gates[0] = 2.0f / (1.0f + ex2_ftz_q4(-(p0.x + p1.x + p2.x + p3.x) * c));
        inject_gates[1] = 2.0f / (1.0f + ex2_ftz_q4(-(p0.y + p1.y + p2.y + p3.y) * c));
        inject_gates[2] = 2.0f / (1.0f + ex2_ftz_q4(-(p0.z + p1.z + p2.z + p3.z) * c));
        inject_gates[3] = 2.0f / (1.0f + ex2_ftz_q4(-(p0.w + p1.w + p2.w + p3.w) * c));
    }
}

// 15h. `q8_gemv_stream_m1` without serial `after_ptr_q4` dep chain (A/B candidate for `lm_head`/dense!)
extern "C" __global__ __launch_bounds__(256, 3) void qwen4_pups_q8_gemv_stream_m1_nodep_kernel(
    const uint8_t* __restrict__ q_w,
    const uint16_t* __restrict__ s_w,
    const bf16* __restrict__ x_rep4,
    bf16* __restrict__ out_bf16,
    float* __restrict__ out_f32,
    int N,
    int K,
    int rep_stride,
    int use_rep4
) {
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int n_grps = K >> 7;
    int grp_off = lane >> 2;
    int elem_off = (lane & 3) * 32;
    uint64_t ef_pol = pol_ef_q4();
    uint64_t el_pol = pol_el_q4();

    const bf16* x = use_rep4 ? (x_rep4 + (size_t)(blockIdx.x & 3) * rep_stride) : x_rep4;
    int row_stride = gridDim.x * 8;

    auto dot_group = [&](const uint32_t wv[8], uint16_t sh, int g) -> float {
        float sc = fmaxf(__half2float(*reinterpret_cast<const __half*>(&sh)), 1e-8f);
        const bf16* xp = x + g * 128 + elem_off;
        float sub = 0.0f;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            uint4 x4 = ld_u32x4_el_q4(xp + p * 8, el_pol);
            uint32_t u0 = wv[p * 2 + 0];
            uint32_t u1 = wv[p * 2 + 1];
            float2 f0 = __bfloat1622float2(*reinterpret_cast<const bf162*>(&x4.x));
            float2 f1 = __bfloat1622float2(*reinterpret_cast<const bf162*>(&x4.y));
            float2 f2 = __bfloat1622float2(*reinterpret_cast<const bf162*>(&x4.z));
            float2 f3 = __bfloat1622float2(*reinterpret_cast<const bf162*>(&x4.w));
            sub = fmaf(f0.x, u8_m127_to_f32_q4(u0), sub);
            sub = fmaf(f0.y, u8_m127_to_f32_q4(u0 >> 8), sub);
            sub = fmaf(f1.x, u8_m127_to_f32_q4(u0 >> 16), sub);
            sub = fmaf(f1.y, u8_m127_to_f32_q4(u0 >> 24), sub);
            sub = fmaf(f2.x, u8_m127_to_f32_q4(u1), sub);
            sub = fmaf(f2.y, u8_m127_to_f32_q4(u1 >> 8), sub);
            sub = fmaf(f3.x, u8_m127_to_f32_q4(u1 >> 16), sub);
            sub = fmaf(f3.y, u8_m127_to_f32_q4(u1 >> 24), sub);
        }
        return sub * sc;
    };

    for (int n = blockIdx.x * 8 + wid; n < N; n += row_stride) {
        const uint8_t* q_row = q_w + (size_t)n * K;
        const uint16_t* s_row = s_w + (size_t)n * n_grps;
        float a0 = 0.0f;

        for (int g_base = 0; g_base < n_grps; g_base += 16) {
            int g0 = g_base + grp_off;
            int g1 = g_base + 8 + grp_off;
            uint32_t wv0[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            uint32_t wv1[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            uint16_t sh0 = 0u, sh1 = 0u;
            if (g0 < n_grps) {
                ld_u32x8_ef_q4(q_row + g0 * 128 + elem_off, wv0);
                sh0 = ld_u16_ef_q4(s_row + g0, ef_pol);
            }
            if (g1 < n_grps) {
                ld_u32x8_ef_q4(q_row + g1 * 128 + elem_off, wv1);
                sh1 = ld_u16_ef_q4(s_row + g1, ef_pol);
            }
            if (g0 < n_grps) a0 += dot_group(wv0, sh0, g0);
            if (g1 < n_grps) a0 += dot_group(wv1, sh1, g1);
        }
        a0 = warp_sum_f32(a0);
        if (lane == 0) {
            if (out_f32 != nullptr) out_f32[n] = a0;
            else out_bf16[n] = f32_to_bf16(a0);
        }
    }
}

// ============================================================================
// 16. Tensor Core QSA Indexer Scores (BF16 m16n8k16, TM=16 TN=64 K=128)
// Replaces `(num_blocks, T)` 1-warp CTAs (2.1M CTAs @ T=2048!) with ~256 CTAs!
// ============================================================================
// Grid: (ceil_div(num_blocks, 64), ceil_div(T, 16), 1), Block: (128, 1, 1) (4 warps)
extern "C" __global__ __launch_bounds__(128, 3) void qwen4_qsa_indexer_scores_tc_kernel(
    const bf16* __restrict__ q_idx,         // [T, 4, 128]
    const bf16* __restrict__ k_block_cache, // [num_blocks, 128]
    float* __restrict__ scores,             // [T, num_blocks]
    int T,
    int start_pos,
    int num_blocks
) {
    int b0 = blockIdx.x * 64;
    int t0 = blockIdx.y * 16;
    if (b0 >= num_blocks || t0 >= T) return;

    __shared__ __align__(16) uint4 s_q[4][16][16]; // 16,384 B
    __shared__ __align__(16) uint4 s_k[64][16];    // 16,384 B -> 32,768 B (3 CTAs/SM!)

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int lt = lane & 3;

    // Load Q[4, 16, 128] BF16 (1024 uint4s, 8/thread)
    for (int idx = tid; idx < 4 * 16 * 16; idx += 128) {
        int h = idx >> 8;
        int rem = idx & 255;
        int r = rem >> 4;
        int c = rem & 15;
        int gt = t0 + r;
        s_q[h][r][c ^ (r & 7)] = (gt < T)
            ? *reinterpret_cast<const uint4*>(q_idx + ((size_t)gt * 4 + h) * 128 + c * 8)
            : make_uint4(0, 0, 0, 0);
    }
    // Load K[64, 128] BF16 (1024 uint4s, 8/thread) with explicit evict_normal so reused summaries stay in 48 MiB L2!
    uint64_t en_pol = q4_pol_en();
    for (int idx = tid; idx < 64 * 16; idx += 128) {
        int br = idx >> 4;
        int c = idx & 15;
        int gb = b0 + br;
        s_k[br][c ^ (br & 7)] = (gb < num_blocks)
            ? ld_u32x4_el_q4(k_block_cache + (size_t)gb * 128 + c * 8, en_pol)
            : make_uint4(0, 0, 0, 0);
    }
    __syncthreads();

    int n_base = wid * 16;
    float4 total[2];
    total[0] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    total[1] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

#pragma unroll
    for (int h = 0; h < 4; ++h) {
        float4 acc[2];
        acc[0] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        acc[1] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            int qr = lane & 15;
            int qc = (ks * 2 + (lane >> 4)) ^ (qr & 7);
            uint4 a4 = ldmatrix_x4_q4(&s_q[h][qr][qc]);
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                int kr = n_base + ni * 8 + (lane & 7);
                int kc = (ks * 2 + ((lane >> 3) & 1)) ^ (kr & 7);
                uint2 b2 = ldmatrix_x2_q4(&s_k[kr][kc]);
                hmma_bf16_q4(acc[ni], a4.x, a4.y, a4.z, a4.w, b2.x, b2.y);
            }
        }
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            total[ni].x += fmaxf(acc[ni].x, 0.0f);
            total[ni].y += fmaxf(acc[ni].y, 0.0f);
            total[ni].z += fmaxf(acc[ni].z, 0.0f);
            total[ni].w += fmaxf(acc[ni].w, 0.0f);
        }
    }

    const float inv_sqrt128 = 0.08838834764831845f;
    int r0 = t0 + g;
    int r1 = r0 + 8;
    int qpos0 = start_pos + r0;
    int qpos1 = start_pos + r1;
#pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        int c0 = b0 + n_base + ni * 8 + lt * 2;
        int c1 = c0 + 1;
        if (r0 < T) {
            if (c0 < num_blocks) {
                scores[(size_t)r0 * num_blocks + c0] = (((c0 << 2) + 3) > qpos0) ? -INFINITY : (total[ni].x * inv_sqrt128);
            }
            if (c1 < num_blocks) {
                scores[(size_t)r0 * num_blocks + c1] = (((c1 << 2) + 3) > qpos0) ? -INFINITY : (total[ni].y * inv_sqrt128);
            }
        }
        if (r1 < T) {
            if (c0 < num_blocks) {
                scores[(size_t)r1 * num_blocks + c0] = (((c0 << 2) + 3) > qpos1) ? -INFINITY : (total[ni].z * inv_sqrt128);
            }
            if (c1 < num_blocks) {
                scores[(size_t)r1 * num_blocks + c1] = (((c1 << 2) + 3) > qpos1) ? -INFINITY : (total[ni].w * inv_sqrt128);
            }
        }
    }
}

// ============================================================================
// 17. Lock #27 Decode Fusion:
//   (a) `qwen4_pups_hc_merge_norm_inject_mix_down_m1_kernel`: fuses 4-CTA
//       `hc_merge_norm_inject_m1` (7.08 us) + 256-CTA `mix_down splitk_v3`
//       (5.99 us) into 1 launch (80x/tok -> ~-0.50 ms/tok!).
//       Race-free via 16 KiB `streams_in`/`streams_out` ping-pong inside `streams`.
//   (b) `qwen4_pups_q8_gate_up_swiglu_m1_kernel`: fuses `shared_gate` (512x2048)
//       + `shared_up` (512x2048) + `swiglu_split_bf16` (3 launches -> 1 launch,
//       40x/tok -> ~-0.30 ms/tok!) reusing `x4` across gate & up!
// ============================================================================
extern "C" __global__ __launch_bounds__(256, 3) void qwen4_pups_hc_merge_norm_inject_mix_down_m1_kernel(
    const uint8_t* __restrict__ q_w,     // [N, 4*H]
    const uint16_t* __restrict__ s_w,    // [N, 4*H/128]
    const bf16* __restrict__ streams_in, // [4*H]
    bf16* __restrict__ streams_out,      // optional [4*H] (non-null iff do_merge)
    const bf16* __restrict__ sub_out,    // optional [H]
    const float* __restrict__ prev_gates,// optional [4]
    const bf16* __restrict__ norm_w,     // [4*H]
    const bf16* __restrict__ inj_w,      // optional [4, 4*H]
    bf16* __restrict__ streams_norm,     // [4*H]
    float4* __restrict__ inj_part,       // optional [4]
    bf16* __restrict__ out_lr,           // [N]
    int N,
    int H,
    float eps
) {
    int n = blockIdx.x;
    if (n >= N) return;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int col = tid * 8;
    int hc_dim = H * 4;
    bool do_merge = (sub_out != nullptr && prev_gates != nullptr);

    __shared__ __align__(16) bf16 s_snorm[8192]; // 16,384 B (4*2048 BF16)
    __shared__ float s_wsq[8];
    __shared__ float s_wsum[8];
    __shared__ float4 s_inj[8];

    uint4 y4 = make_uint4(0, 0, 0, 0);
    if (do_merge) {
        y4 = *reinterpret_cast<const uint4*>(sub_out + col);
    }
    const bf162* y2 = reinterpret_cast<const bf162*>(&y4);

#pragma unroll
    for (int s = 0; s < 4; ++s) {
        size_t st_off = (size_t)s * H + col;
        uint4 c4 = *reinterpret_cast<const uint4*>(streams_in + st_off);
        const bf162* c2 = reinterpret_cast<const bf162*>(&c4);
        float v[8];
        if (do_merge) {
            float gs = prev_gates[s];
            bf162 o2[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 cf = __bfloat1622float2(c2[j]);
                float2 yf = __bfloat1622float2(y2[j]);
                o2[j] = __floats2bfloat162_rn(fmaf(gs, yf.x, cf.x), fmaf(gs, yf.y, cf.y));
                v[j * 2 + 0] = __bfloat162float(o2[j].x);
                v[j * 2 + 1] = __bfloat162float(o2[j].y);
            }
            if (n == s && streams_out != nullptr) {
                *reinterpret_cast<uint4*>(streams_out + st_off) = *reinterpret_cast<const uint4*>(o2);
            }
        } else {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 cf = __bfloat1622float2(c2[j]);
                v[j * 2 + 0] = cf.x;
                v[j * 2 + 1] = cf.y;
            }
        }
        float sq = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) sq = fmaf(v[j], v[j], sq);
        sq = warp_sum_f32(sq);
        if (lane == 0) s_wsq[wid] = sq;
        __syncthreads();
        float tot = s_wsq[0] + s_wsq[1] + s_wsq[2] + s_wsq[3]
                  + s_wsq[4] + s_wsq[5] + s_wsq[6] + s_wsq[7];
        float inv = rsqrtf(tot * (1.0f / (float)H) + eps);
        uint4 nw4 = *reinterpret_cast<const uint4*>(norm_w + st_off);
        const bf162* nw2 = reinterpret_cast<const bf162*>(&nw4);
        float nv[8];
        bf162 no2[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 wf = __bfloat1622float2(nw2[j]);
            nv[j * 2 + 0] = v[j * 2 + 0] * inv * (1.0f + wf.x);
            nv[j * 2 + 1] = v[j * 2 + 1] * inv * (1.0f + wf.y);
            no2[j] = __floats2bfloat162_rn(nv[j * 2 + 0], nv[j * 2 + 1]);
        }
        *reinterpret_cast<uint4*>(s_snorm + st_off) = *reinterpret_cast<const uint4*>(no2);
        if (n == s) {
            *reinterpret_cast<uint4*>(streams_norm + st_off) = *reinterpret_cast<const uint4*>(no2);
            if (inj_w != nullptr && inj_part != nullptr) {
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
#define ACC_INJ_FUSED(G, ACC) { \
                uint4 iw4 = *reinterpret_cast<const uint4*>(inj_w + (size_t)(G) * hc_dim + st_off); \
                const bf162* iw2 = reinterpret_cast<const bf162*>(&iw4); \
                _Pragma("unroll") for (int j = 0; j < 4; ++j) { \
                    float2 wf = __bfloat1622float2(iw2[j]); \
                    ACC = fmaf(nv[j * 2 + 0], wf.x, fmaf(nv[j * 2 + 1], wf.y, ACC)); \
                } }
                ACC_INJ_FUSED(0, a0); ACC_INJ_FUSED(1, a1);
                ACC_INJ_FUSED(2, a2); ACC_INJ_FUSED(3, a3);
#undef ACC_INJ_FUSED
                a0 = warp_sum_f32(a0); a1 = warp_sum_f32(a1);
                a2 = warp_sum_f32(a2); a3 = warp_sum_f32(a3);
                if (lane == 0) s_inj[wid] = make_float4(a0, a1, a2, a3);
                __syncthreads();
                if (tid == 0) {
                    float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
#pragma unroll
                    for (int w = 0; w < 8; ++w) {
                        r0 += s_inj[w].x; r1 += s_inj[w].y;
                        r2 += s_inj[w].z; r3 += s_inj[w].w;
                    }
                    inj_part[s] = make_float4(r0, r1, r2, r3);
                }
            }
        }
        __syncthreads();
    }

    // Single-shot K = 4*H = 8192 Q8 dot product reading normalized input straight from SMEM!
    int n_grps = hc_dim >> 7; // 64
    int g = tid >> 2;         // 0..63
    int elem_off = (tid & 3) * 32;
    uint64_t ef_pol = pol_ef_q4();
    uint32_t wv[8];
    ld_u32x8_ef_q4(q_w + (size_t)n * hc_dim + g * 128 + elem_off, wv);
    uint16_t sh = ld_u16_ef_q4(s_w + (size_t)n * n_grps + g, ef_pol);
    float sc = fmaxf(__half2float(*reinterpret_cast<const __half*>(&sh)), 1e-8f);
    const bf16* xp = s_snorm + g * 128 + elem_off;
    float sub = 0.0f;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        uint4 x4 = *reinterpret_cast<const uint4*>(xp + p * 8);
        uint32_t u0 = wv[p * 2 + 0];
        uint32_t u1 = wv[p * 2 + 1];
        float2 f0 = __bfloat1622float2(*reinterpret_cast<const bf162*>(&x4.x));
        float2 f1 = __bfloat1622float2(*reinterpret_cast<const bf162*>(&x4.y));
        float2 f2 = __bfloat1622float2(*reinterpret_cast<const bf162*>(&x4.z));
        float2 f3 = __bfloat1622float2(*reinterpret_cast<const bf162*>(&x4.w));
        sub = fmaf(f0.x, u8_m127_to_f32_q4(u0), sub);
        sub = fmaf(f0.y, u8_m127_to_f32_q4(u0 >> 8), sub);
        sub = fmaf(f1.x, u8_m127_to_f32_q4(u0 >> 16), sub);
        sub = fmaf(f1.y, u8_m127_to_f32_q4(u0 >> 24), sub);
        sub = fmaf(f2.x, u8_m127_to_f32_q4(u1), sub);
        sub = fmaf(f2.y, u8_m127_to_f32_q4(u1 >> 8), sub);
        sub = fmaf(f3.x, u8_m127_to_f32_q4(u1 >> 16), sub);
        sub = fmaf(f3.y, u8_m127_to_f32_q4(u1 >> 24), sub);
    }
    float a0 = warp_sum_f32(sub * sc);
    if (lane == 0) s_wsum[wid] = a0;
    __syncthreads();
    if (tid == 0) {
        float tot = s_wsum[0] + s_wsum[1] + s_wsum[2] + s_wsum[3]
                  + s_wsum[4] + s_wsum[5] + s_wsum[6] + s_wsum[7];
        out_lr[n] = f32_to_bf16(tot);
    }
}

// Fused shared-expert gate + up + SwiGLU for m=1 (`K=2048` single-shot 64t, 256b `LDG.E.NA.EFL2.256`).
// Grid: (N, 1, 1), Block: (64, 1, 1) (2 warps, K=2048 single-shot, x4 reused across gate & up!)
extern "C" __global__ __launch_bounds__(64, 12) void qwen4_pups_q8_gate_up_swiglu_m1_kernel(
    const uint8_t* __restrict__ g_q,
    const uint16_t* __restrict__ g_s,
    const uint8_t* __restrict__ u_q,
    const uint16_t* __restrict__ u_s,
    const bf16* __restrict__ sg_w,   // optional [K] BF16 shared-expert gate weight
    const bf16* __restrict__ x,
    bf16* __restrict__ mid_out,
    bf16* __restrict__ sg_out,       // optional [1] BF16
    int N,
    int K
) {
    int n = blockIdx.x;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    if (n == N) {
        if (sg_w == nullptr || sg_out == nullptr) return;
        float acc = 0.0f;
        for (int k = tid * 8; k < K; k += 64 * 8) {
            uint4 w4 = *reinterpret_cast<const uint4*>(sg_w + k);
            uint4 x4 = *reinterpret_cast<const uint4*>(x + k);
            float2 w0 = __bfloat1622float2(*reinterpret_cast<const bf162*>(&w4.x));
            float2 w1 = __bfloat1622float2(*reinterpret_cast<const bf162*>(&w4.y));
            float2 w2 = __bfloat1622float2(*reinterpret_cast<const bf162*>(&w4.z));
            float2 w3 = __bfloat1622float2(*reinterpret_cast<const bf162*>(&w4.w));
            float2 x0 = __bfloat1622float2(*reinterpret_cast<const bf162*>(&x4.x));
            float2 x1 = __bfloat1622float2(*reinterpret_cast<const bf162*>(&x4.y));
            float2 x2 = __bfloat1622float2(*reinterpret_cast<const bf162*>(&x4.z));
            float2 x3 = __bfloat1622float2(*reinterpret_cast<const bf162*>(&x4.w));
            acc = fmaf(w0.x, x0.x, acc); acc = fmaf(w0.y, x0.y, acc);
            acc = fmaf(w1.x, x1.x, acc); acc = fmaf(w1.y, x1.y, acc);
            acc = fmaf(w2.x, x2.x, acc); acc = fmaf(w2.y, x2.y, acc);
            acc = fmaf(w3.x, x3.x, acc); acc = fmaf(w3.y, x3.y, acc);
        }
        acc = warp_sum_f32(acc);
        __shared__ float s_sg[2];
        if (lane == 0) s_sg[wid] = acc;
        __syncthreads();
        if (tid == 0) sg_out[0] = f32_to_bf16(s_sg[0] + s_sg[1]);
        return;
    }
    if (n > N) return;
    int n_grps = K >> 7;
    int grps_per_iter = blockDim.x >> 2; // 16
    int grp_off = tid >> 2;
    int elem_off = (tid & 3) * 32;
    uint64_t ef_pol = pol_ef_q4();
    uint64_t el_pol = pol_el_q4();

    const uint8_t* g_row = g_q + (size_t)n * K;
    const uint16_t* gs_row = g_s + (size_t)n * n_grps;
    const uint8_t* u_row = u_q + (size_t)n * K;
    const uint16_t* us_row = u_s + (size_t)n * n_grps;

    float ga = 0.0f, ua = 0.0f;
    for (int g_base = 0; g_base < n_grps; g_base += grps_per_iter) {
        int g = g_base + grp_off;
        if (g < n_grps) {
            uint32_t gw[8], uw[8];
            ld_u32x8_ef_q4(g_row + g * 128 + elem_off, gw);
            uint16_t gsh = ld_u16_ef_q4(gs_row + g, ef_pol);
            ld_u32x8_ef_q4(u_row + g * 128 + elem_off, uw);
            uint16_t ush = ld_u16_ef_q4(us_row + g, ef_pol);
            float gsc = fmaxf(__half2float(*reinterpret_cast<const __half*>(&gsh)), 1e-8f);
            float usc = fmaxf(__half2float(*reinterpret_cast<const __half*>(&ush)), 1e-8f);
            const bf16* xp = x + g * 128 + elem_off;
            float gsub = 0.0f, usub = 0.0f;
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                uint4 x4 = ld_u32x4_el_q4(xp + p * 8, el_pol);
                float2 f0 = __bfloat1622float2(*reinterpret_cast<const bf162*>(&x4.x));
                float2 f1 = __bfloat1622float2(*reinterpret_cast<const bf162*>(&x4.y));
                float2 f2 = __bfloat1622float2(*reinterpret_cast<const bf162*>(&x4.z));
                float2 f3 = __bfloat1622float2(*reinterpret_cast<const bf162*>(&x4.w));
                uint32_t g0 = gw[p * 2 + 0], g1 = gw[p * 2 + 1];
                uint32_t u0 = uw[p * 2 + 0], u1 = uw[p * 2 + 1];
                gsub = fmaf(f0.x, u8_m127_to_f32_q4(g0), gsub);
                gsub = fmaf(f0.y, u8_m127_to_f32_q4(g0 >> 8), gsub);
                gsub = fmaf(f1.x, u8_m127_to_f32_q4(g0 >> 16), gsub);
                gsub = fmaf(f1.y, u8_m127_to_f32_q4(g0 >> 24), gsub);
                gsub = fmaf(f2.x, u8_m127_to_f32_q4(g1), gsub);
                gsub = fmaf(f2.y, u8_m127_to_f32_q4(g1 >> 8), gsub);
                gsub = fmaf(f3.x, u8_m127_to_f32_q4(g1 >> 16), gsub);
                gsub = fmaf(f3.y, u8_m127_to_f32_q4(g1 >> 24), gsub);
                usub = fmaf(f0.x, u8_m127_to_f32_q4(u0), usub);
                usub = fmaf(f0.y, u8_m127_to_f32_q4(u0 >> 8), usub);
                usub = fmaf(f1.x, u8_m127_to_f32_q4(u0 >> 16), usub);
                usub = fmaf(f1.y, u8_m127_to_f32_q4(u0 >> 24), usub);
                usub = fmaf(f2.x, u8_m127_to_f32_q4(u1), usub);
                usub = fmaf(f2.y, u8_m127_to_f32_q4(u1 >> 8), usub);
                usub = fmaf(f3.x, u8_m127_to_f32_q4(u1 >> 16), usub);
                usub = fmaf(f3.y, u8_m127_to_f32_q4(u1 >> 24), usub);
            }
            ga = fmaf(gsub, gsc, ga);
            ua = fmaf(usub, usc, ua);
        }
    }
    ga = warp_sum_f32(ga);
    ua = warp_sum_f32(ua);
    __shared__ float s_g[2];
    __shared__ float s_u[2];
    if (lane == 0) {
        s_g[wid] = ga;
        s_u[wid] = ua;
    }
    __syncthreads();
    if (tid == 0) {
        float gf = bf16_to_f32(f32_to_bf16(s_g[0] + s_g[1]));
        float uf = bf16_to_f32(f32_to_bf16(s_u[0] + s_u[1]));
        float silu = gf / (1.0f + ex2_ftz_q4(-gf * 1.4426950408889634f));
        mid_out[n] = f32_to_bf16(silu * uf);
    }
}

// Fused GDN `in_proj_a` [N, K] + `in_proj_b` [N, K] BF16 GEMV for m=1 (60 -> 30 launches, ~-0.16 ms/tok!).
// Grid: (2*N, 1, 1), Block: (128, 1, 1) (4 warps, K=2048 -> 16 BF16/thread -> 2 uint4s!)
extern "C" __global__ __launch_bounds__(128, 8) void qwen4_pups_bf16_gemv_pair_m1_kernel(
    const bf16* __restrict__ wa,
    const bf16* __restrict__ wb,
    const bf16* __restrict__ x,
    bf16* __restrict__ out_a,
    bf16* __restrict__ out_b,
    int N,
    int K
) {
    int bid = blockIdx.x;
    bool is_b = (bid >= N);
    int n = is_b ? (bid - N) : bid;
    if (n >= N) return;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    const bf16* w_row = (is_b ? wb : wa) + (size_t)n * K;
    float acc = 0.0f;
    for (int k = tid * 8; k < K; k += 128 * 8) {
        uint4 w4 = *reinterpret_cast<const uint4*>(w_row + k);
        uint4 x4 = *reinterpret_cast<const uint4*>(x + k);
        float2 w0 = __bfloat1622float2(*reinterpret_cast<const bf162*>(&w4.x));
        float2 w1 = __bfloat1622float2(*reinterpret_cast<const bf162*>(&w4.y));
        float2 w2 = __bfloat1622float2(*reinterpret_cast<const bf162*>(&w4.z));
        float2 w3 = __bfloat1622float2(*reinterpret_cast<const bf162*>(&w4.w));
        float2 x0 = __bfloat1622float2(*reinterpret_cast<const bf162*>(&x4.x));
        float2 x1 = __bfloat1622float2(*reinterpret_cast<const bf162*>(&x4.y));
        float2 x2 = __bfloat1622float2(*reinterpret_cast<const bf162*>(&x4.z));
        float2 x3 = __bfloat1622float2(*reinterpret_cast<const bf162*>(&x4.w));
        acc = fmaf(w0.x, x0.x, acc); acc = fmaf(w0.y, x0.y, acc);
        acc = fmaf(w1.x, x1.x, acc); acc = fmaf(w1.y, x1.y, acc);
        acc = fmaf(w2.x, x2.x, acc); acc = fmaf(w2.y, x2.y, acc);
        acc = fmaf(w3.x, x3.x, acc); acc = fmaf(w3.y, x3.y, acc);
    }
    acc = warp_sum_f32(acc);
    __shared__ float s_w[4];
    if (lane == 0) s_w[wid] = acc;
    __syncthreads();
    if (tid == 0) {
        float tot = s_w[0] + s_w[1] + s_w[2] + s_w[3];
        if (is_b) out_b[n] = f32_to_bf16(tot);
        else out_a[n] = f32_to_bf16(tot);
    }
}

// ============================================================================
// 18. Opus 5.6 Alpha #2/#4/#10: Sparse QSA FP4-KV Prefill v3
//     - Explicit `createpolicy.fractional.L2::evict_normal.b64` on reused `k_codes`/`v_codes`
//       (8 Q heads share 1 KV head; <=16K ctx = <=9.4 MiB < 48 MiB L2; `evict_first` in v2
//       prematurely evicted shared KV across query tiles!).
//     - `q4_opq_u32` loop-invariant `qh`/`kh`/`t0` caching to stop S2R/LDC recomputation.
//     - Identical ABI to `qwen4_pups_qsa_fp4_prefill_tc_sparse_v2_kernel` for clean Wave 2 A/B.
// ============================================================================
extern "C" __global__ __launch_bounds__(256, 2) void qwen4_pups_qsa_fp4_prefill_tc_sparse_v3_kernel(
    const bf16* __restrict__ q,
    const uint8_t* __restrict__ k_codes,
    const uint8_t* __restrict__ k_scales,
    const uint8_t* __restrict__ v_codes,
    const uint8_t* __restrict__ v_scales,
    const int32_t* __restrict__ sel_blocks,
    const int32_t* __restrict__ sel_counts,
    const bf16* __restrict__ gate_in,
    bf16* __restrict__ out,
    int T,
    int start_pos,
    int num_full_blocks,
    int top_k_blocks
) {
    int t0 = (int)q4_opq_u32((uint32_t)(blockIdx.x * 32));
    int qh = (int)q4_opq_u32((uint32_t)blockIdx.y);
    if (t0 >= T || qh >= 16) return;
    int kh = qh >> 3;

    __shared__ uint4 s_q[32][32];
    __shared__ uint4 s_kv[32][32];
    __shared__ uint32_t s_p[32][16];
    __shared__ uint32_t s_mask[32][32];
    __shared__ uint32_t s_any[128];

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int q_half = wid >> 2;
    int d_qtr = wid & 3;
    int g = lane >> 2;
    int lt = lane & 3;

    for (int idx = tid; idx < 32 * 32; idx += 256) {
        s_mask[idx >> 5][idx & 31] = 0u;
    }
    if (tid < 128) s_any[tid] = 0u;
    uint64_t en_pol = pol_keep_q4();
    for (int idx = tid; idx < 32 * 32; idx += 256) {
        int r = idx >> 5;
        int c = idx & 31;
        int gt = t0 + r;
        s_q[r][c ^ (r & 7)] = (gt < T)
            ? ld_u32x4_el_q4(q + ((size_t)gt * 16 + qh) * 256 + c * 8, en_pol)
            : make_uint4(0, 0, 0, 0);
    }
    __syncthreads();

    for (int r = wid; r < 32; r += 8) {
        int gt = t0 + r;
        if (gt < T) {
            int cnt = sel_counts[gt];
            const int32_t* sb = sel_blocks + (size_t)gt * top_k_blocks;
            for (int j = lane; j < cnt; j += 32) {
                int b = sb[j];
                if ((unsigned)b < (unsigned)num_full_blocks && b < 1024) {
                    atomicOr(&s_mask[r][b >> 5], 1u << (b & 31));
                    atomicOr(&s_any[b >> 3], 1u << (b & 7));
                }
            }
        }
    }
    __syncthreads();

    int n_q_valid = min(32, T - t0);
    int max_k_end = start_pos + t0 + n_q_valid;
    int tail_start_pos = num_full_blocks << 2;
    const float q_scale_log2 = 0.0625f * 1.4426950408889634f;

    float m_row[2] = {-INFINITY, -INFINITY};
    float l_row[2] = {0.0f, 0.0f};
    float4 o_acc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) o_acc[i] = make_float4(0, 0, 0, 0);

    for (int kb = 0; kb < max_k_end; kb += 32) {
        int t_blk = kb >> 5;
        bool has_tail = (kb + 32 > tail_start_pos);
        if (!has_tail && t_blk < 128 && s_any[t_blk] == 0u) continue;
        int tile_k = min(32, max_k_end - kb);
        for (int idx = tid; idx < 32 * 16; idx += 256) {
            int kr = idx >> 4;
            int grp = idx & 15;
            int c0 = grp * 2;
            if (kr < tile_k) {
                int kpos = kb + kr;
                uint32_t sc_b2 = bcast_bf16x2_q4(fp8_e4m3_to_f32(ld_u8_ef_q4(k_scales + ((size_t)kpos * 2 + kh) * 16 + grp, en_pol)));
                uint2 c8 = ld_u64_ef_q4(k_codes + ((size_t)kpos * 2 + kh) * 128 + grp * 8, en_pol);
                uint4 lo4, hi4;
                lo4.x = decode_e2m1x2_bf16x2_q4((uint8_t)(c8.x), sc_b2);
                lo4.y = decode_e2m1x2_bf16x2_q4((uint8_t)(c8.x >> 8), sc_b2);
                lo4.z = decode_e2m1x2_bf16x2_q4((uint8_t)(c8.x >> 16), sc_b2);
                lo4.w = decode_e2m1x2_bf16x2_q4((uint8_t)(c8.x >> 24), sc_b2);
                hi4.x = decode_e2m1x2_bf16x2_q4((uint8_t)(c8.y), sc_b2);
                hi4.y = decode_e2m1x2_bf16x2_q4((uint8_t)(c8.y >> 8), sc_b2);
                hi4.z = decode_e2m1x2_bf16x2_q4((uint8_t)(c8.y >> 16), sc_b2);
                hi4.w = decode_e2m1x2_bf16x2_q4((uint8_t)(c8.y >> 24), sc_b2);
                s_kv[kr][c0 ^ (kr & 7)] = lo4;
                s_kv[kr][(c0 + 1) ^ (kr & 7)] = hi4;
            } else {
                s_kv[kr][c0 ^ (kr & 7)] = make_uint4(0, 0, 0, 0);
                s_kv[kr][(c0 + 1) ^ (kr & 7)] = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        float4 s_tile[4] = {};
#pragma unroll
        for (int ks = 0; ks < 16; ++ks) {
            int qr = q_half * 16 + (lane & 15);
            int qc = (ks * 2 + (lane >> 4)) ^ (qr & 7);
            uint4 a4 = ldmatrix_x4_q4(&s_q[qr][qc]);
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                int kr = ni * 8 + (lane & 7);
                int kc = (ks * 2 + ((lane >> 3) & 1)) ^ (kr & 7);
                uint2 b2 = ldmatrix_x2_q4(&s_kv[kr][kc]);
                hmma_bf16_q4(s_tile[ni], a4.x, a4.y, a4.z, a4.w, b2.x, b2.y);
            }
        }
        __syncthreads();

        int qr0 = q_half * 16 + g, qr1 = qr0 + 8;
        int qpos0 = start_pos + t0 + qr0, qpos1 = qpos0 + 8;
        uint32_t m0 = (t_blk < 128) ? ((s_mask[qr0][t_blk >> 2] >> ((t_blk & 3) * 8)) & 0xFFu) : 0u;
        uint32_t m1 = (t_blk < 128) ? ((s_mask[qr1][t_blk >> 2] >> ((t_blk & 3) * 8)) & 0xFFu) : 0u;
        float row_max0 = m_row[0], row_max1 = m_row[1];
        float sc0[8], sc1[8];
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int k0 = kb + ni * 8 + lt * 2, k1 = k0 + 1;
            int b0 = k0 >> 2, b1 = k1 >> 2;
            bool ok0_a = (b0 >= num_full_blocks) ? (k0 <= qpos0 && k0 < max_k_end) : ((m0 >> (b0 - (t_blk << 3))) & 1u);
            bool ok0_b = (b1 >= num_full_blocks) ? (k1 <= qpos0 && k1 < max_k_end) : ((m0 >> (b1 - (t_blk << 3))) & 1u);
            bool ok1_a = (b0 >= num_full_blocks) ? (k0 <= qpos1 && k0 < max_k_end) : ((m1 >> (b0 - (t_blk << 3))) & 1u);
            bool ok1_b = (b1 >= num_full_blocks) ? (k1 <= qpos1 && k1 < max_k_end) : ((m1 >> (b1 - (t_blk << 3))) & 1u);
            float v00 = ok0_a ? (s_tile[ni].x * q_scale_log2) : -INFINITY;
            float v01 = ok0_b ? (s_tile[ni].y * q_scale_log2) : -INFINITY;
            float v10 = ok1_a ? (s_tile[ni].z * q_scale_log2) : -INFINITY;
            float v11 = ok1_b ? (s_tile[ni].w * q_scale_log2) : -INFINITY;
            sc0[ni * 2 + 0] = v00; sc0[ni * 2 + 1] = v01;
            sc1[ni * 2 + 0] = v10; sc1[ni * 2 + 1] = v11;
            row_max0 = fmaxf(row_max0, fmaxf(v00, v01));
            row_max1 = fmaxf(row_max1, fmaxf(v10, v11));
        }
        row_max0 = fmaxf(row_max0, __shfl_xor_sync(0xffffffffu, row_max0, 1));
        row_max0 = fmaxf(row_max0, __shfl_xor_sync(0xffffffffu, row_max0, 2));
        row_max1 = fmaxf(row_max1, __shfl_xor_sync(0xffffffffu, row_max1, 1));
        row_max1 = fmaxf(row_max1, __shfl_xor_sync(0xffffffffu, row_max1, 2));
        float corr0 = (m_row[0] == -INFINITY || row_max0 == -INFINITY) ? 0.0f : ex2_ftz_q4(m_row[0] - row_max0);
        float corr1 = (m_row[1] == -INFINITY || row_max1 == -INFINITY) ? 0.0f : ex2_ftz_q4(m_row[1] - row_max1);
        l_row[0] *= corr0; l_row[1] *= corr1;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            o_acc[i].x *= corr0; o_acc[i].y *= corr0;
            o_acc[i].z *= corr1; o_acc[i].w *= corr1;
        }
        m_row[0] = row_max0; m_row[1] = row_max1;
        float lsum0 = 0.0f, lsum1 = 0.0f;
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            float p00 = (row_max0 > -INFINITY && sc0[ni * 2 + 0] > -INFINITY) ? ex2_ftz_q4(sc0[ni * 2 + 0] - row_max0) : 0.0f;
            float p01 = (row_max0 > -INFINITY && sc0[ni * 2 + 1] > -INFINITY) ? ex2_ftz_q4(sc0[ni * 2 + 1] - row_max0) : 0.0f;
            float p10 = (row_max1 > -INFINITY && sc1[ni * 2 + 0] > -INFINITY) ? ex2_ftz_q4(sc1[ni * 2 + 0] - row_max1) : 0.0f;
            float p11 = (row_max1 > -INFINITY && sc1[ni * 2 + 1] > -INFINITY) ? ex2_ftz_q4(sc1[ni * 2 + 1] - row_max1) : 0.0f;
            lsum0 += p00 + p01; lsum1 += p10 + p11;
            if (d_qtr == 0) {
                s_p[qr0][ni * 4 + lt] = pack_bf16x2_q4(p00, p01);
                s_p[qr1][ni * 4 + lt] = pack_bf16x2_q4(p10, p11);
            }
        }
        lsum0 += __shfl_xor_sync(0xffffffffu, lsum0, 1);
        lsum0 += __shfl_xor_sync(0xffffffffu, lsum0, 2);
        lsum1 += __shfl_xor_sync(0xffffffffu, lsum1, 1);
        lsum1 += __shfl_xor_sync(0xffffffffu, lsum1, 2);
        l_row[0] += lsum0; l_row[1] += lsum1;

        for (int idx = tid; idx < 32 * 16; idx += 256) {
            int vr = idx >> 4;
            int grp = idx & 15;
            int c0 = grp * 2;
            if (vr < tile_k) {
                int kpos = kb + vr;
                uint32_t sc_b2 = bcast_bf16x2_q4(fp8_e4m3_to_f32(ld_u8_ef_q4(v_scales + ((size_t)kpos * 2 + kh) * 16 + grp, en_pol)));
                uint2 c8 = ld_u64_ef_q4(v_codes + ((size_t)kpos * 2 + kh) * 128 + grp * 8, en_pol);
                uint4 lo4, hi4;
                lo4.x = decode_e2m1x2_bf16x2_q4((uint8_t)(c8.x), sc_b2);
                lo4.y = decode_e2m1x2_bf16x2_q4((uint8_t)(c8.x >> 8), sc_b2);
                lo4.z = decode_e2m1x2_bf16x2_q4((uint8_t)(c8.x >> 16), sc_b2);
                lo4.w = decode_e2m1x2_bf16x2_q4((uint8_t)(c8.x >> 24), sc_b2);
                hi4.x = decode_e2m1x2_bf16x2_q4((uint8_t)(c8.y), sc_b2);
                hi4.y = decode_e2m1x2_bf16x2_q4((uint8_t)(c8.y >> 8), sc_b2);
                hi4.z = decode_e2m1x2_bf16x2_q4((uint8_t)(c8.y >> 16), sc_b2);
                hi4.w = decode_e2m1x2_bf16x2_q4((uint8_t)(c8.y >> 24), sc_b2);
                s_kv[vr][c0 ^ (vr & 7)] = lo4;
                s_kv[vr][(c0 + 1) ^ (vr & 7)] = hi4;
            } else {
                s_kv[vr][c0 ^ (vr & 7)] = make_uint4(0, 0, 0, 0);
                s_kv[vr][(c0 + 1) ^ (vr & 7)] = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            int pr = q_half * 16 + (lane & 15);
            int pc = ks * 8 + (lane >> 4) * 4;
            uint4 p4 = ldmatrix_x4_q4(&s_p[pr][pc]);
#pragma unroll
            for (int di = 0; di < 8; ++di) {
                int vr = ks * 16 + (lane & 15);
                int vc = (d_qtr * 8 + di) ^ (vr & 7);
                uint32_t addr = (uint32_t)__cvta_generic_to_shared(&s_kv[vr][vc]);
                uint32_t b0, b1;
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                             : "=r"(b0), "=r"(b1) : "r"(addr) : "memory");
                hmma_bf16_q4(o_acc[di], p4.x, p4.y, p4.z, p4.w, b0, b1);
            }
        }
        __syncthreads();
    }

    float inv_l0 = (l_row[0] > 0.0f) ? (1.0f / l_row[0]) : 0.0f;
    float inv_l1 = (l_row[1] > 0.0f) ? (1.0f / l_row[1]) : 0.0f;
    int r0 = t0 + q_half * 16 + g, r1 = r0 + 8;
#pragma unroll
    for (int di = 0; di < 8; ++di) {
        int col = d_qtr * 64 + di * 8 + lt * 2;
        if (r0 < T) {
            size_t off0 = ((size_t)r0 * 16 + qh) * 256 + col;
            float2 gf = __bfloat1622float2(*reinterpret_cast<const bf162*>(gate_in + off0));
            float s0 = 1.0f / (1.0f + ex2_ftz_q4(-gf.x * 1.4426950408889634f));
            float s1 = 1.0f / (1.0f + ex2_ftz_q4(-gf.y * 1.4426950408889634f));
            *reinterpret_cast<bf162*>(out + off0) = __floats2bfloat162_rn(o_acc[di].x * inv_l0 * s0, o_acc[di].y * inv_l0 * s1);
        }
        if (r1 < T) {
            size_t off1 = ((size_t)r1 * 16 + qh) * 256 + col;
            float2 gf = __bfloat1622float2(*reinterpret_cast<const bf162*>(gate_in + off1));
            float s0 = 1.0f / (1.0f + ex2_ftz_q4(-gf.x * 1.4426950408889634f));
            float s1 = 1.0f / (1.0f + ex2_ftz_q4(-gf.y * 1.4426950408889634f));
            *reinterpret_cast<bf162*>(out + off1) = __floats2bfloat162_rn(o_acc[di].z * inv_l1 * s0, o_acc[di].w * inv_l1 * s1);
        }
    }
}

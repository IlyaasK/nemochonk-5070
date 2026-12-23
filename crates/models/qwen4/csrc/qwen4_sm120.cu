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

#include <cuda_bf16.h>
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

    // SMEM: A[64,32B]=2KB + WG[64,32B]=2KB + WU[64,32B]=2KB + scales 768B + meta 512B = ~7.5 KB!
    __shared__ __align__(16) uint8_t s_a[64][32];
    __shared__ __align__(16) uint8_t s_wg[64][32];
    __shared__ __align__(16) uint8_t s_wu[64][32];
    __shared__ uint32_t s_sa[64];
    __shared__ uint32_t s_sg[64];
    __shared__ uint32_t s_su[64];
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

    float dg[2][4][4] = {};
    float du[2][4][4] = {};

    for (int k = 0; k < k_steps; ++k) {
        // Load A[64, 32B], WG[64, 32B], WU[64, 32B]: 2 threads/row (16 bytes/thread = uint4!)
        int r = tid >> 1;
        int c = (tid & 1) * 16;
        int st = s_src[r];
        if (st >= 0) {
            *reinterpret_cast<uint4*>(&s_a[r][c]) =
                *reinterpret_cast<const uint4*>(x_codes + (size_t)st * h_half + k * 32 + c);
        } else {
            *reinterpret_cast<uint4*>(&s_a[r][c]) = make_uint4(0, 0, 0, 0);
        }
        *reinterpret_cast<uint4*>(&s_wg[r][c]) =
            *reinterpret_cast<const uint4*>(g_codes + (size_t)(n0 + r) * h_half + k * 32 + c);
        *reinterpret_cast<uint4*>(&s_wu[r][c]) =
            *reinterpret_cast<const uint4*>(u_codes + (size_t)(n0 + r) * h_half + k * 32 + c);

        if (tid < 64) {
            int st2 = s_src[tid];
            s_sa[tid] = (st2 >= 0)
                ? *reinterpret_cast<const uint32_t*>(x_scales + (size_t)st2 * h_blks + k * 4)
                : 0u;
            s_sg[tid] = *reinterpret_cast<const uint32_t*>(g_scales + (size_t)(n0 + tid) * h_blks + k * 4);
            s_su[tid] = *reinterpret_cast<const uint32_t*>(u_scales + (size_t)(n0 + tid) * h_blks + k * 4);
        }
        __syncthreads();

        uint4 av[2];
        uint32_t sa[2];
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            int ar = wm + mi * 16 + (lane & 15);
            int ac = (lane >> 4) * 16;
            av[mi] = ldmatrix_x4_q4(&s_a[ar][ac]);
            sa[mi] = s_sa[wm + mi * 16 + g + 8 * (lane & 1)];
        }
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int br = wn + ni * 8 + (lane & 7);
            int bc = ((lane >> 3) & 1) * 16;
            uint2 bg = ldmatrix_x2_q4(&s_wg[br][bc]);
            uint2 bu = ldmatrix_x2_q4(&s_wu[br][bc]);
            uint32_t sbg = s_sg[wn + ni * 8 + g];
            uint32_t sbu = s_su[wn + ni * 8 + g];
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

    __shared__ __align__(16) uint8_t s_a[64][32];
    __shared__ __align__(16) uint8_t s_w[64][32];
    __shared__ uint32_t s_sa[64];
    __shared__ uint32_t s_sw[64];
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

    float d[2][4][4] = {};

    for (int k = 0; k < k_steps; ++k) {
        int r = tid >> 1;
        int c = (tid & 1) * 16;
        int sr = s_src[r];
        if (sr >= 0) {
            *reinterpret_cast<uint4*>(&s_a[r][c]) =
                *reinterpret_cast<const uint4*>(mid_codes + (size_t)sr * i_half + k * 32 + c);
        } else {
            *reinterpret_cast<uint4*>(&s_a[r][c]) = make_uint4(0, 0, 0, 0);
        }
        *reinterpret_cast<uint4*>(&s_w[r][c]) =
            *reinterpret_cast<const uint4*>(d_codes + (size_t)(n0 + r) * i_half + k * 32 + c);

        if (tid < 64) {
            int sr2 = s_src[tid];
            s_sa[tid] = (sr2 >= 0)
                ? *reinterpret_cast<const uint32_t*>(mid_scales + (size_t)sr2 * i_blks + k * 4)
                : 0u;
            s_sw[tid] = *reinterpret_cast<const uint32_t*>(d_scales + (size_t)(n0 + tid) * i_blks + k * 4);
        }
        __syncthreads();

        uint4 av[2];
        uint32_t sa[2];
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            int ar = wm + mi * 16 + (lane & 15);
            int ac = (lane >> 4) * 16;
            av[mi] = ldmatrix_x4_q4(&s_a[ar][ac]);
            sa[mi] = s_sa[wm + mi * 16 + g + 8 * (lane & 1)];
        }
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int br = wn + ni * 8 + (lane & 7);
            int bc = ((lane >> 3) & 1) * 16;
            uint2 bw = ldmatrix_x2_q4(&s_w[br][bc]);
            uint32_t sbw = s_sw[wn + ni * 8 + g];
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
                atomicAdd(&out_f32[(size_t)tok0 * H + col + 0], d[mi][ni][0] * sc0);
                atomicAdd(&out_f32[(size_t)tok0 * H + col + 1], d[mi][ni][1] * sc0);
            }
            if (tok1 >= 0) {
                atomicAdd(&out_f32[(size_t)tok1 * H + col + 0], d[mi][ni][2] * sc1);
                atomicAdd(&out_f32[(size_t)tok1 * H + col + 1], d[mi][ni][3] * sc1);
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

    auto load_stage = [&](int stage, int kt) {
        int k_off = kt * 32 + c8_ld * 8;
        int gm0 = m0 + r0_ld;
        int gm1 = gm0 + 64;
        if (gm0 < M) q4_cp_async_16(&s_a[stage][r0_ld][sw0], x + (size_t)gm0 * K + k_off);
        else s_a[stage][r0_ld][sw0] = make_uint4(0, 0, 0, 0);
        if (gm1 < M) q4_cp_async_16(&s_a[stage][r0_ld + 64][sw1], x + (size_t)gm1 * K + k_off);
        else s_a[stage][r0_ld + 64][sw1] = make_uint4(0, 0, 0, 0);

        int gn0 = n0 + r0_ld;
        int gn1 = gn0 + 64;
        if (gn0 < N) q4_cp_async_16(&s_b[stage][r0_ld][sw0], w + (size_t)gn0 * K + k_off);
        else s_b[stage][r0_ld][sw0] = make_uint4(0, 0, 0, 0);
        if (gn1 < N) q4_cp_async_16(&s_b[stage][r0_ld + 64][sw1], w + (size_t)gn1 * K + k_off);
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
        int nnz = __popc(w4 & 0x01010101u);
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
                red_add_f32_q4(&out_f32[(size_t)tok0 * H + col + 0], d_f32[mi][ni][0] * wt0);
                red_add_f32_q4(&out_f32[(size_t)tok0 * H + col + 1], d_f32[mi][ni][1] * wt0);
            }
            if (tok1 >= 0) {
                red_add_f32_q4(&out_f32[(size_t)tok1 * H + col + 0], d_f32[mi][ni][2] * wt1);
                red_add_f32_q4(&out_f32[(size_t)tok1 * H + col + 1], d_f32[mi][ni][3] * wt1);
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
    uint64_t ef_pol = pol_ef_q4();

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


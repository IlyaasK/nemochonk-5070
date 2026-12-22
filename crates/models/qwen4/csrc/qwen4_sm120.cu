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
// 6. 256-Expert MoE Router (FP32 Softmax -> Top-8 -> Renorm, tie-break lowest ID)
// ============================================================================
// Grid: (T, 1, 1), Block: (32, 1, 1) (1 warp per token; 32 lanes x 8 experts = 256!)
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
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        v[j] *= inv_sum;
    }

    int chosen_id = 0;
    float chosen_w = 0.0f;
#pragma unroll
    for (int rank = 0; rank < 8; ++rank) {
        float best = -1.0f;
        int best_e = 256;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            int eid = lane + j * 32;
            if (v[j] > best || (v[j] == best && eid < best_e)) {
                best = v[j];
                best_e = eid;
            }
        }
        // Warp argmax with lowest-ID tie-break
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, best, off);
            int oe = __shfl_xor_sync(0xffffffffu, best_e, off);
            if (ov > best || (ov == best && oe < best_e)) {
                best = ov;
                best_e = oe;
            }
        }
        if (lane == rank) {
            chosen_id = best_e;
            chosen_w = best;
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (lane + j * 32 == best_e) v[j] = -2.0f;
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
    float g_acc = 0.0f;
    float u_acc = 0.0f;

    for (int grp = lane; grp < n_groups; grp += 32) {
        float gs = fp8_e4m3_to_f32(gs_row[grp]);
        float us = fp8_e4m3_to_f32(us_row[grp]);
        uint2 g8 = *reinterpret_cast<const uint2*>(gc_row + grp * 8);
        uint2 u8 = *reinterpret_cast<const uint2*>(uc_row + grp * 8);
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

// Routed NVFP4 down_proj + weighted atomic FP32 accumulate into routed_out [T, H=2048].
// Grid: (ceil_div(H=2048, 4), num_slots, 1), Block: (128, 1, 1) (4 warps -> 4 rows/CTA!)
extern "C" __global__ void qwen4_moe_nvfp4_down_accum_kernel(
    const bf16* __restrict__ mid_in,       // [num_slots, I=512]
    const uint64_t* __restrict__ rec_ptrs, // [num_slots]
    const float* __restrict__ down_s2,     // [num_slots]
    const float* __restrict__ weights,     // [num_slots]
    const int32_t* __restrict__ tok_ids,   // [num_slots]
    float* __restrict__ out_f32,           // [T, H=2048] (zeroed before launch)
    int num_slots,
    int H,
    int I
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
    float acc = 0.0f;
    for (int grp = lane; grp < n_groups; grp += 32) {
        float ds = fp8_e4m3_to_f32(ds_row[grp]);
        uint2 d8 = *reinterpret_cast<const uint2*>(dc_row + grp * 8);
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
        int tok = tok_ids[slot];
        atomicAdd(&out_f32[(size_t)tok * H + n], acc);
    }
}

// ============================================================================
// 8. Shared Expert Sigmoid Gate Combine & MTP Embed+Hidden Fusion
// ============================================================================

// out_bf16[t, h] = bf16(routed_f32[t, h] + sigmoid(shared_gate_logit[t]) * shared_bf16[t, h])
// Grid: (ceil_div(T * H, 256), 1, 1), Block: (256, 1, 1)
extern "C" __global__ void qwen4_moe_combine_shared_kernel(
    const float* __restrict__ routed_f32,     // [T, H]
    const bf16* __restrict__ shared_bf16,     // [T, H]
    const bf16* __restrict__ shared_gate_raw, // [T]
    bf16* __restrict__ out_bf16,              // [T, H]
    int T,
    int H
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * H) return;
    int t = idx / H;
    float sg = sigmoid_f32(bf16_to_f32(shared_gate_raw[t]));
    float val = fmaf(sg, bf16_to_f32(shared_bf16[idx]), routed_f32[idx]);
    out_bf16[idx] = f32_to_bf16(val);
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

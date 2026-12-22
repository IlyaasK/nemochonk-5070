// Blackwell sm_120a kernels for thinkingmachines/Inkling-2-Mini (Looped-48 MoE + 3-layer DSpark).
// Compiled with: nvcc -O3 -arch=sm_120a --cubin (strictly NO --use_fast_math).
// Every kernel is designed for 0-byte stack frame (STACK:0) and 0 spill stores/loads.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

#define DEV static __device__ __forceinline__
#define KERNEL extern "C" __global__ void

constexpr float kFltMax = 3.4028234663852886e38f;
constexpr float kNvfp4GlobalScale = 1536.0f;
constexpr float kInvSqrt5 = 0.44721359549995793f;
constexpr float kInvSqrt9 = 0.33333333333333331f;
constexpr float kAttnScale = 0.08838834764831845f; // 1 / sqrt(128)

// ============================================================================
// Device helpers
// ============================================================================

DEV float bf16_to_f32(__nv_bfloat16 v) { return __bfloat162float(v); }
DEV __nv_bfloat16 f32_to_bf16(float v) { return __float2bfloat16_rn(v); }

DEV float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

DEV float warp_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    return v;
}

DEV float block_sum_256(float v, float* smem) {
    v = warp_sum(v);
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    if (wid == 0) {
        float x = (lane < 8) ? smem[lane] : 0.0f;
        x = warp_sum(x);
        if (lane == 0) smem[0] = x;
    }
    __syncthreads();
    float total = smem[0];
    __syncthreads();
    return total;
}

DEV float block_max_256(float v, float* smem) {
    v = warp_max(v);
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    if (wid == 0) {
        float x = (lane < 8) ? smem[lane] : 0.0f;
        x = warp_max(x);
        if (lane == 0) smem[0] = x;
    }
    __syncthreads();
    float out = smem[0];
    __syncthreads();
    return out;
}

// UE8M0 ceiling exponent decode: 0 -> 2^-127 (subnormal 0x00400000), 1..254 -> 2^(e-127), 255 -> NaN.
DEV float ue8m0_to_f32(uint8_t e) {
    if (e == 255u) return NAN;
    if (e == 0u) return __uint_as_float(0x00400000u);
    return __uint_as_float((uint32_t)e << 23);
}

// Hardware E4M3FN -> f32 roundtrip + encoded byte.
DEV float e4m3_round(float v, uint8_t& bits) {
    uint16_t pair;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(pair) : "f"(0.0f), "f"(v));
    bits = (uint8_t)(pair & 0xFFu);
    uint32_t halves;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(halves) : "h"(pair));
    return __half2float(__ushort_as_half((uint16_t)(halves & 0xFFFFu)));
}

// Hardware E4M3FN single byte -> f32.
DEV float e4m3_to_f32(uint8_t bits) {
    uint16_t pair = (uint16_t)bits;
    uint32_t halves;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(halves) : "h"(pair));
    return __half2float(__ushort_as_half((uint16_t)(halves & 0xFFFFu)));
}

// Hardware E4M3FN pair -> float2.
DEV float2 e4m3x2_to_f32(uint16_t pair) {
    uint32_t halves;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(halves) : "h"(pair));
    __half2 h2;
    *reinterpret_cast<uint32_t*>(&h2) = halves;
    return __half22float2(h2);
}

// Hardware E2M1 pair decode -> float2.
DEV float2 e2m1x2_to_f32(uint8_t byte) {
    uint32_t halves;
    asm("{ .reg .b8 b; mov.b32 {b, _, _, _}, %1; cvt.rn.f16x2.e2m1x2 %0, b; }"
        : "=r"(halves)
        : "r"((uint32_t)byte));
    __half2 h2;
    *reinterpret_cast<uint32_t*>(&h2) = halves;
    return __half22float2(h2);
}

// Hardware E2M1 pair pack + dequantized roundtrip (matches SGLang/Resin expert_native.cu).
DEV uint32_t e2m1_pack_roundtrip(float low, float high, float& rlow, float& rhigh) {
    uint32_t packed, halves;
    asm("{ .reg .b8 b; cvt.rn.satfinite.e2m1x2.f32 b, %3, %2; "
        "cvt.u32.u8 %0, b; cvt.rn.f16x2.e2m1x2 %1, b; }"
        : "=r"(packed), "=r"(halves)
        : "f"(low), "f"(high));
    rlow = __half2float(__ushort_as_half((uint16_t)(halves & 0xFFFFu)));
    rhigh = __half2float(__ushort_as_half((uint16_t)(halves >> 16)));
    return packed;
}

// Capped SwiGLU with route weight gamma applied BEFORE W2 quantization:
//   4*tanh(g/4)*sigmoid(g) * 25*tanh(u/25) * gamma
DEV float capped_swiglu_dev(float gate, float up, float gamma, float gate_cap, float up_cap) {
    float sigmoid = __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-gate)));
    if (gate_cap > 0.0f) {
        gate = __fmul_rn(gate_cap, tanhf(__fdiv_rn(gate, gate_cap)));
    }
    if (up_cap > 0.0f) {
        up = __fmul_rn(up_cap, tanhf(__fdiv_rn(up, up_cap)));
    }
    return __fmul_rn(__fmul_rn(__fmul_rn(gate, sigmoid), up), gamma);
}

// Quantize one 16-value block split across 2 adjacent lanes (E = 8 values per lane)
// using exact fouroversix_mae(1536.0f).
DEV void fouroversix_quant_8(
    const float (&x)[8],
    float amax,
    uint32_t& packed_out,
    uint8_t& scale_out
) {
    float bmax = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        bmax = fmaxf(bmax, fabsf(x[i]));
    }
    bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffffu, bmax, 1));

    float encoder = fminf(__fdiv_rn(kNvfp4GlobalScale, amax), kFltMax);
    float decoder = __fdiv_rn(1.0f, encoder);
    float outer = __fmul_rn(amax, float(1.0 / 1536.0));

    uint8_t bits6 = 0, bits4 = 0;
    float scale6 = e4m3_round(
        fminf(__fmul_rn(bmax, __fmul_rn(encoder, float(1.0 / 6.0))), 448.0f),
        bits6
    );
    float scale4 = e4m3_round(
        fminf(__fmul_rn(bmax, __fmul_rn(encoder, 0.25f)), 448.0f),
        bits4
    );
    float inv6 = fminf(__fdiv_rn(1.0f, __fmul_rn(scale6, decoder)), kFltMax);
    float inv4 = fminf(__fdiv_rn(1.0f, __fmul_rn(scale4, decoder)), kFltMax);

    uint32_t p6 = 0u, p4 = 0u;
    float e6[8], e4[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float r0, r1;
        p6 |= e2m1_pack_roundtrip(
                  __fmul_rn(x[2 * i], inv6),
                  __fmul_rn(x[2 * i + 1], inv6),
                  r0,
                  r1
              ) << (8 * i);
        e6[2 * i] = fabsf(__fsub_rn(__fmul_rn(__fmul_rn(r0, scale6), outer), x[2 * i]));
        e6[2 * i + 1] = fabsf(__fsub_rn(__fmul_rn(__fmul_rn(r1, scale6), outer), x[2 * i + 1]));

        p4 |= e2m1_pack_roundtrip(
                  __fmul_rn(x[2 * i], inv4),
                  __fmul_rn(x[2 * i + 1], inv4),
                  r0,
                  r1
              ) << (8 * i);
        e4[2 * i] = fabsf(__fsub_rn(__fmul_rn(__fmul_rn(r0, scale4), outer), x[2 * i]));
        e4[2 * i + 1] = fabsf(__fsub_rn(__fmul_rn(__fmul_rn(r1, scale4), outer), x[2 * i + 1]));
    }
    // Pairwise reduction preserving exact tree order across all 16 elements.
    float s6 = __fadd_rn(
        __fadd_rn(__fadd_rn(e6[0], e6[1]), __fadd_rn(e6[2], e6[3])),
        __fadd_rn(__fadd_rn(e6[4], e6[5]), __fadd_rn(e6[6], e6[7]))
    );
    float s4 = __fadd_rn(
        __fadd_rn(__fadd_rn(e4[0], e4[1]), __fadd_rn(e4[2], e4[3])),
        __fadd_rn(__fadd_rn(e4[4], e4[5]), __fadd_rn(e4[6], e4[7]))
    );
    s6 = __fadd_rn(s6, __shfl_xor_sync(0xffffffffu, s6, 1));
    s4 = __fadd_rn(s4, __shfl_xor_sync(0xffffffffu, s4, 1));

    bool choose4 = s4 < s6;
    packed_out = choose4 ? p4 : p6;
    scale_out = choose4 ? bits4 : bits6;
}

// ============================================================================
// 1. Plain RMSNorm (BF16 -> BF16 and FP32 -> BF16, eps = 1e-6, NO unit offset)
// ============================================================================

KERNEL inkling2_rms_norm_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w, // optional (nullptr = unweighted)
    __nv_bfloat16* __restrict__ out,
    int rows,
    int dim,
    float eps
) {
    int row = blockIdx.x;
    if (row >= rows) return;
    const __nv_bfloat16* xr = x + (size_t)row * dim;
    __nv_bfloat16* orow = out + (size_t)row * dim;

    float sq = 0.0f;
    for (int i = threadIdx.x; i < dim; i += 256) {
        float v = bf16_to_f32(xr[i]);
        sq = fmaf(v, v, sq);
    }
    __shared__ float smem[8];
    float total = block_sum_256(sq, smem);
    float inv = rsqrtf(total / (float)dim + eps);

    for (int i = threadIdx.x; i < dim; i += 256) {
        float v = bf16_to_f32(xr[i]) * inv;
        if (w != nullptr) v *= bf16_to_f32(w[i]);
        orow[i] = f32_to_bf16(v);
    }
}

KERNEL inkling2_rms_norm_f32_to_bf16_kernel(
    const float* __restrict__ x,
    const __nv_bfloat16* __restrict__ w, // optional (nullptr = unweighted)
    __nv_bfloat16* __restrict__ out,
    int rows,
    int dim,
    float eps
) {
    int row = blockIdx.x;
    if (row >= rows) return;
    const float* xr = x + (size_t)row * dim;
    __nv_bfloat16* orow = out + (size_t)row * dim;

    float sq = 0.0f;
    for (int i = threadIdx.x; i < dim; i += 256) {
        float v = xr[i];
        sq = fmaf(v, v, sq);
    }
    __shared__ float smem[8];
    float total = block_sum_256(sq, smem);
    float inv = rsqrtf(total / (float)dim + eps);

    for (int i = threadIdx.x; i < dim; i += 256) {
        float v = xr[i] * inv;
        if (w != nullptr) v *= bf16_to_f32(w[i]);
        orow[i] = f32_to_bf16(v);
    }
}

// ============================================================================
// 2. Block Attention Residuals (FP32, attn_res_normalize_values = true, eps = 1e-6)
// ============================================================================

struct SrcPtrPack6 {
    const __nv_bfloat16* p0;
    const __nv_bfloat16* p1;
    const __nv_bfloat16* p2;
    const __nv_bfloat16* p3;
    const __nv_bfloat16* p4;
    const __nv_bfloat16* p5;
};

DEV const __nv_bfloat16* select_src(SrcPtrPack6 pack, int idx) {
    switch (idx) {
        case 0: return pack.p0;
        case 1: return pack.p1;
        case 2: return pack.p2;
        case 3: return pack.p3;
        case 4: return pack.p4;
        default: return pack.p5;
    }
}

// Grid: (rows, num_queries, 1), Block: (256, 1, 1)
// Output layout: y[query * rows * dim + row * dim + col] (FP32).
KERNEL inkling2_block_attn_res_kernel(
    SrcPtrPack6 sources,
    int num_sources,
    const __nv_bfloat16* __restrict__ partial_addend, // optional: added to last source before RMSNorm
    const float* __restrict__ queries,                // [num_queries, dim] FP32
    float* __restrict__ out,                          // [num_queries, rows, dim] FP32
    int rows,
    int dim,
    int normalize_values
) {
    int row = blockIdx.x;
    int qidx = blockIdx.y;
    if (row >= rows) return;

    const float* qrow = queries + (size_t)qidx * dim;
    float inv_sqrt_d = rsqrtf((float)dim);

    __shared__ float smem[8];
    __shared__ float s_inv[6];
    __shared__ float s_score[6];
    __shared__ float s_prob[6];

    for (int s = 0; s < num_sources; ++s) {
        const __nv_bfloat16* src = select_src(sources, s) + (size_t)row * dim;
        bool add_last = (partial_addend != nullptr) && (s == num_sources - 1);
        const __nv_bfloat16* add_row = add_last ? (partial_addend + (size_t)row * dim) : nullptr;

        float sq = 0.0f;
        for (int col = threadIdx.x; col < dim; col += 256) {
            float v = bf16_to_f32(src[col]);
            if (add_last) v += bf16_to_f32(add_row[col]);
            sq = fmaf(v, v, sq);
        }
        float total_sq = block_sum_256(sq, smem);
        float inv_rms = rsqrtf(total_sq / (float)dim + 1e-6f);
        if (threadIdx.x == 0) s_inv[s] = inv_rms;

        float dot = 0.0f;
        for (int col = threadIdx.x; col < dim; col += 256) {
            float v = bf16_to_f32(src[col]);
            if (add_last) v += bf16_to_f32(add_row[col]);
            dot = fmaf(v * inv_rms, qrow[col], dot);
        }
        float total_dot = block_sum_256(dot, smem);
        if (threadIdx.x == 0) s_score[s] = total_dot * inv_sqrt_d;
    }

    __syncthreads();
    if (threadIdx.x == 0) {
        float m = -INFINITY;
        for (int s = 0; s < num_sources; ++s) m = fmaxf(m, s_score[s]);
        float denom = 0.0f;
        for (int s = 0; s < num_sources; ++s) {
            float e = expf(s_score[s] - m);
            s_prob[s] = e;
            denom += e;
        }
        float inv_denom = 1.0f / denom;
        for (int s = 0; s < num_sources; ++s) s_prob[s] *= inv_denom;
    }
    __syncthreads();

    float* yrow = out + ((size_t)qidx * rows + row) * dim;
    for (int col = threadIdx.x; col < dim; col += 256) {
        float acc = 0.0f;
        for (int s = 0; s < num_sources; ++s) {
            const __nv_bfloat16* src = select_src(sources, s) + (size_t)row * dim;
            float v = bf16_to_f32(src[col]);
            if (partial_addend != nullptr && s == num_sources - 1) {
                v += bf16_to_f32(partial_addend[(size_t)row * dim + col]);
            }
            if (normalize_values) v *= s_inv[s];
            acc = fmaf(s_prob[s], v, acc);
        }
        yrow[col] = acc;
    }
}

// ============================================================================
// 3. Cross-Pass MessageController Modulation (rank = 64, (1-f)*dest + g*msg)
// ============================================================================

// Step 1: RMSNorm(dest) || RMSNorm(msg) -> BF16 [num_streams, rows, 2*dim]
// Grid: (rows, num_streams, 1), Block: (256, 1, 1)
// If dest_broadcast != 0, all streams read dest stream 0 (local layers in core passes 2 & 3).
KERNEL inkling2_controller_norm_kernel(
    const float* __restrict__ dest,
    const float* __restrict__ msg,
    __nv_bfloat16* __restrict__ normed_out,
    int rows,
    int dim,
    int dest_broadcast
) {
    int row = blockIdx.x;
    int s = blockIdx.y;
    if (row >= rows) return;

    int ds = dest_broadcast ? 0 : s;
    const float* drow = dest + ((size_t)ds * rows + row) * dim;
    const float* mrow = msg + ((size_t)s * rows + row) * dim;
    __nv_bfloat16* orow = normed_out + ((size_t)s * rows + row) * (2 * dim);

    __shared__ float smem[8];
    float sq_d = 0.0f, sq_m = 0.0f;
    for (int col = threadIdx.x; col < dim; col += 256) {
        float dv = drow[col];
        float mv = mrow[col];
        sq_d = fmaf(dv, dv, sq_d);
        sq_m = fmaf(mv, mv, sq_m);
    }
    float inv_d = rsqrtf(block_sum_256(sq_d, smem) / (float)dim + 1e-6f);
    float inv_m = rsqrtf(block_sum_256(sq_m, smem) / (float)dim + 1e-6f);

    for (int col = threadIdx.x; col < dim; col += 256) {
        orow[col] = f32_to_bf16(drow[col] * inv_d);
        orow[dim + col] = f32_to_bf16(mrow[col] * inv_m);
    }
}

// Step 3 (fused gain + forget + tanh + modulation):
//   gain   = tanh(hidden[row] @ gain_w[col]^T)
//   forget = tanh(hidden[row] @ forget_w[col]^T)
//   out[row, col] = (1 - forget) * dest[row, col] + gain * msg[row, col]
// Grid: (ceil_div(dim, 256), rows, 1), Block: (256, 1, 1)
KERNEL inkling2_controller_mix_kernel(
    const __nv_bfloat16* __restrict__ hidden,   // [rows, rank] BF16 (rank <= 64)
    const __nv_bfloat16* __restrict__ gain_w,   // [dim, rank] BF16
    const __nv_bfloat16* __restrict__ forget_w, // [dim, rank] BF16
    const float* __restrict__ dest,             // [rows, dim] FP32
    const float* __restrict__ msg,              // [rows, dim] FP32
    float* __restrict__ out,                    // [rows, dim] FP32
    int rows,
    int dim,
    int rank
) {
    int col = blockIdx.x * 256 + threadIdx.x;
    int row = blockIdx.y;
    if (row >= rows) return;

    __shared__ float s_h[64];
    if (threadIdx.x < rank) {
        s_h[threadIdx.x] = bf16_to_f32(hidden[(size_t)row * rank + threadIdx.x]);
    }
    __syncthreads();

    if (col >= dim) return;
    const __nv_bfloat16* gw = gain_w + (size_t)col * rank;
    const __nv_bfloat16* fw = forget_w + (size_t)col * rank;
    float g_acc = 0.0f;
    float f_acc = 0.0f;
    for (int r = 0; r < rank; ++r) {
        float h = s_h[r];
        g_acc = fmaf(h, bf16_to_f32(gw[r]), g_acc);
        f_acc = fmaf(h, bf16_to_f32(fw[r]), f_acc);
    }
    float gain = tanhf(g_acc);
    float forget = tanhf(f_acc);
    size_t idx = (size_t)row * dim + col;
    out[idx] = (1.0f - forget) * dest[idx] + gain * msg[idx];
}

// ============================================================================
// 4. ShortConvolution (4-tap static 1/sqrt(5) & global dynamic 1/3)
// ============================================================================

DEV float sconv_hist_val(
    const __nv_bfloat16* x,
    const __nv_bfloat16* state,
    int src_t,
    int col,
    int x_stride,
    int x_col_off,
    int state_stride
) {
    if (src_t >= 0) {
        return bf16_to_f32(x[(size_t)src_t * x_stride + x_col_off + col]);
    }
    return bf16_to_f32(state[(size_t)(src_t + 3) * state_stride + col]);
}

// Static 4-tap convolution (chronological tap order: tap 0 -> t-3, tap 3 -> t).
// Optional fused residual add: if attn_in != nullptr, writes bf16(conv_out + attn_in + (partial_in ? partial_in : 0)).
// Grid: (ceil_div(width, 256), tokens, 1), Block: (256, 1, 1)
KERNEL inkling2_sconv_static_kernel(
    const __nv_bfloat16* __restrict__ x,          // [tokens, x_stride]
    const __nv_bfloat16* __restrict__ state_in,   // [3, state_stride] offset to this channel slice
    const __nv_bfloat16* __restrict__ weight,     // [width, 4] BF16
    __nv_bfloat16* __restrict__ out,              // [tokens, width]
    __nv_bfloat16* __restrict__ state_out,        // [3, state_stride] offset to this channel slice
    __nv_bfloat16* __restrict__ raw_inputs_out,   // optional [tokens, state_stride] for rollback
    const __nv_bfloat16* __restrict__ attn_in,    // optional residual addend 1
    const __nv_bfloat16* __restrict__ partial_in, // optional residual addend 2
    int tokens,
    int width,
    int x_stride,
    int x_col_off,
    int state_stride
) {
    int col = blockIdx.x * 256 + threadIdx.x;
    int t = blockIdx.y;
    if (col >= width || t >= tokens) return;

    const __nv_bfloat16* wr = weight + (size_t)col * 4;
    float w0 = bf16_to_f32(wr[0]);
    float w1 = bf16_to_f32(wr[1]);
    float w2 = bf16_to_f32(wr[2]);
    float w3 = bf16_to_f32(wr[3]);

    float v_m3 = sconv_hist_val(x, state_in, t - 3, col, x_stride, x_col_off, state_stride);
    float v_m2 = sconv_hist_val(x, state_in, t - 2, col, x_stride, x_col_off, state_stride);
    float v_m1 = sconv_hist_val(x, state_in, t - 1, col, x_stride, x_col_off, state_stride);
    float v_0 = bf16_to_f32(x[(size_t)t * x_stride + x_col_off + col]);

    float acc = 0.0f;
    acc = fmaf(v_m3, w0, acc);
    acc = fmaf(v_m2, w1, acc);
    acc = fmaf(v_m1, w2, acc);
    acc = fmaf(v_0, w3, acc);
    float y = (acc + v_0) * kInvSqrt5;

    if (attn_in != nullptr) {
        float y_bf = bf16_to_f32(f32_to_bf16(y));
        float total = bf16_to_f32(attn_in[(size_t)t * width + col]);
        if (partial_in != nullptr) {
            total += bf16_to_f32(partial_in[(size_t)t * width + col]);
        }
        y = total + y_bf;
    }
    out[(size_t)t * width + col] = f32_to_bf16(y);

    if (raw_inputs_out != nullptr) {
        raw_inputs_out[(size_t)t * state_stride + col] = x[(size_t)t * x_stride + x_col_off + col];
    }
    if (t == 0) {
#pragma unroll
        for (int s = 0; s < 3; ++s) {
            int src_t = tokens - 3 + s;
            __nv_bfloat16 raw = (src_t >= 0)
                ? x[(size_t)src_t * x_stride + x_col_off + col]
                : state_in[(size_t)(src_t + 3) * state_stride + col];
            state_out[(size_t)s * state_stride + col] = raw;
        }
    }
}

// Dynamic 4-tap convolution for global attention K/V (reversed lag: tap 0 -> t, tap 3 -> t-3, scale 1/3).
// static_w: [4, width] FP32, dynamic: [tokens, dyn_stride] with kv_heads*4 values at dyn_col_off.
// Grid: (ceil_div(width, 256), tokens, 1), Block: (256, 1, 1)
KERNEL inkling2_sconv_dynamic_kernel(
    const __nv_bfloat16* __restrict__ x,          // [tokens, x_stride]
    const __nv_bfloat16* __restrict__ state_in,   // [3, state_stride]
    const float* __restrict__ static_w,           // [4, width] FP32
    const __nv_bfloat16* __restrict__ dynamic,    // [tokens, dyn_stride] BF16
    __nv_bfloat16* __restrict__ out,              // [tokens, width]
    __nv_bfloat16* __restrict__ state_out,        // [3, state_stride]
    __nv_bfloat16* __restrict__ raw_inputs_out,   // optional [tokens, state_stride]
    int tokens,
    int width,
    int head_dim,
    int x_stride,
    int x_col_off,
    int dyn_stride,
    int dyn_col_off,
    int state_stride
) {
    int col = blockIdx.x * 256 + threadIdx.x;
    int t = blockIdx.y;
    if (col >= width || t >= tokens) return;

    int kh = col / head_dim;
    const __nv_bfloat16* dr = dynamic + (size_t)t * dyn_stride + dyn_col_off + kh * 4;
    float c0 = static_w[0 * width + col] + bf16_to_f32(dr[0]);
    float c1 = static_w[1 * width + col] + bf16_to_f32(dr[1]);
    float c2 = static_w[2 * width + col] + bf16_to_f32(dr[2]);
    float c3 = static_w[3 * width + col] + bf16_to_f32(dr[3]);

    float v0 = bf16_to_f32(x[(size_t)t * x_stride + x_col_off + col]);
    float v1 = sconv_hist_val(x, state_in, t - 1, col, x_stride, x_col_off, state_stride);
    float v2 = sconv_hist_val(x, state_in, t - 2, col, x_stride, x_col_off, state_stride);
    float v3 = sconv_hist_val(x, state_in, t - 3, col, x_stride, x_col_off, state_stride);

    float acc = v0 * c0;
    acc = fmaf(v1, c1, acc);
    acc = fmaf(v2, c2, acc);
    acc = fmaf(v3, c3, acc);
    out[(size_t)t * width + col] = f32_to_bf16((acc + v0) * kInvSqrt9);

    if (raw_inputs_out != nullptr) {
        raw_inputs_out[(size_t)t * state_stride + col] = x[(size_t)t * x_stride + x_col_off + col];
    }
    if (t == 0) {
#pragma unroll
        for (int s = 0; s < 3; ++s) {
            int src_t = tokens - 3 + s;
            __nv_bfloat16 raw = (src_t >= 0)
                ? x[(size_t)src_t * x_stride + x_col_off + col]
                : state_in[(size_t)(src_t + 3) * state_stride + col];
            state_out[(size_t)s * state_stride + col] = raw;
        }
    }
}

// Recover exact 3-tap sconv state at accepted prefix `committed` (1..=verify_tokens) across all 48 visits.
// initial_state: [visits, 3, state_stride], raw_inputs: [visits, verify_tokens, state_stride]
// Grid: (ceil_div(visits * 3 * state_stride, 256), 1, 1), Block: (256, 1, 1)
KERNEL inkling2_sconv_commit_state_kernel(
    const __nv_bfloat16* __restrict__ initial_state,
    const __nv_bfloat16* __restrict__ raw_inputs,
    __nv_bfloat16* __restrict__ dst_state,
    int visits,
    int verify_tokens,
    int state_stride,
    int committed
) {
    size_t idx = (size_t)blockIdx.x * 256 + threadIdx.x;
    size_t total = (size_t)visits * 3 * state_stride;
    if (idx >= total) return;

    int col = (int)(idx % state_stride);
    size_t tmp = idx / state_stride;
    int slot = (int)(tmp % 3);
    int visit = (int)(tmp / 3);

    int src = committed + slot - 3;
    __nv_bfloat16 v = (src < 0)
        ? initial_state[((size_t)visit * 3 + (src + 3)) * state_stride + col]
        : raw_inputs[((size_t)visit * verify_tokens + src) * state_stride + col];
    dst_state[idx] = v;
}

// ============================================================================
// 5. Attention Prologue (Q/K/R L2-clip, V RMSNorm, log_scaling tau, KV store)
// ============================================================================

// Grid: (n_q + n_kv + n_q, tokens, 1), Block: (32, 1, 1)
//   blockIdx.x in [0, n_q)                -> Q head (scale + L2 clip + BF16 round + optional tau)
//   blockIdx.x in [n_q, n_q + n_kv)       -> KV head (K L2 clip + V unweighted RMSNorm + store cache)
//   blockIdx.x in [n_q + n_kv, 2*n_q+n_kv)-> R head (scale + L2 clip + BF16 round + optional tau)
KERNEL inkling2_attn_prep_kv_store_kernel(
    const __nv_bfloat16* __restrict__ q_in,      // [tokens, q_stride]
    const __nv_bfloat16* __restrict__ r_in,      // [tokens, r_stride]
    const __nv_bfloat16* __restrict__ k_in,      // [tokens, n_kv * 128] (post k_sconv)
    const __nv_bfloat16* __restrict__ v_in,      // [tokens, n_kv * 128] (post v_sconv)
    const __nv_bfloat16* __restrict__ q_scale,   // [n_q, 128]
    const __nv_bfloat16* __restrict__ rel_scale, // [n_q, 16]
    __nv_bfloat16* __restrict__ q_out,           // [tokens, n_q, 128]
    __nv_bfloat16* __restrict__ r_out,           // [tokens, n_q, 16]
    __nv_bfloat16* __restrict__ k_cache,         // [cap, n_kv, 128]
    __nv_bfloat16* __restrict__ v_cache,         // [cap, n_kv, 128]
    int tokens,
    int start_pos,
    int n_q,
    int n_kv,
    int q_stride,
    int r_stride,
    int q_col_off,
    int r_col_off,
    float qk_clip,
    float rel_clip,
    float eps,
    int is_global,
    float log_n_floor,
    float log_alpha,
    int ring_cap,
    const int32_t* __restrict__ pos_ptr // optional device start_pos for CUDA graph replay
) {
    int h = blockIdx.x;
    int t = blockIdx.y;
    if (t >= tokens) return;
    int lane = threadIdx.x;
    int eff_start = (pos_ptr != nullptr) ? *pos_ptr : start_pos;
    int pos = eff_start + t;

    float tau = 1.0f;
    if (is_global) {
        float ratio = fmaxf((float)(pos + 1) / log_n_floor, 1.0f);
        tau = 1.0f + log_alpha * logf(ratio);
    }

    if (h < n_q) {
        // Q head: 4 elements/lane (128 dims total)
        const __nv_bfloat16* src = q_in + (size_t)t * q_stride + q_col_off + h * 128;
        const __nv_bfloat16* sc = q_scale + h * 128;
        int d = lane * 4;
        float v0 = bf16_to_f32(src[d + 0]) * bf16_to_f32(sc[d + 0]);
        float v1 = bf16_to_f32(src[d + 1]) * bf16_to_f32(sc[d + 1]);
        float v2 = bf16_to_f32(src[d + 2]) * bf16_to_f32(sc[d + 2]);
        float v3 = bf16_to_f32(src[d + 3]) * bf16_to_f32(sc[d + 3]);

        float sq = v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
        float norm = sqrtf(warp_sum(sq));
        float mult = fminf(qk_clip / (norm + 1e-6f), 1.0f);

        // Clip rounds to BF16 BEFORE optional long-context tau scaling!
        v0 = bf16_to_f32(f32_to_bf16(v0 * mult));
        v1 = bf16_to_f32(f32_to_bf16(v1 * mult));
        v2 = bf16_to_f32(f32_to_bf16(v2 * mult));
        v3 = bf16_to_f32(f32_to_bf16(v3 * mult));
        if (is_global) {
            v0 *= tau; v1 *= tau; v2 *= tau; v3 *= tau;
        }
        __nv_bfloat16* dst = q_out + ((size_t)t * n_q + h) * 128 + d;
        dst[0] = f32_to_bf16(v0);
        dst[1] = f32_to_bf16(v1);
        dst[2] = f32_to_bf16(v2);
        dst[3] = f32_to_bf16(v3);
    } else if (h < n_q + n_kv) {
        // K L2-clip + V unweighted RMSNorm + KV cache store
        int kh = h - n_q;
        int d = lane * 4;
        const __nv_bfloat16* ks = k_in + ((size_t)t * n_kv + kh) * 128 + d;
        const __nv_bfloat16* vs = v_in + ((size_t)t * n_kv + kh) * 128 + d;

        float k0 = bf16_to_f32(ks[0]), k1 = bf16_to_f32(ks[1]);
        float k2 = bf16_to_f32(ks[2]), k3 = bf16_to_f32(ks[3]);
        float ksq = warp_sum(k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3);
        float km = fminf(qk_clip / (sqrtf(ksq) + 1e-6f), 1.0f);

        float v0 = bf16_to_f32(vs[0]), v1 = bf16_to_f32(vs[1]);
        float v2 = bf16_to_f32(vs[2]), v3 = bf16_to_f32(vs[3]);
        float vsq = warp_sum(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3);
        float vinv = rsqrtf(vsq * (1.0f / 128.0f) + eps);

        int slot = (ring_cap > 0) ? (pos % ring_cap) : pos;
        size_t off = ((size_t)slot * n_kv + kh) * 128 + d;
        k_cache[off + 0] = f32_to_bf16(k0 * km);
        k_cache[off + 1] = f32_to_bf16(k1 * km);
        k_cache[off + 2] = f32_to_bf16(k2 * km);
        k_cache[off + 3] = f32_to_bf16(k3 * km);

        v_cache[off + 0] = f32_to_bf16(v0 * vinv);
        v_cache[off + 1] = f32_to_bf16(v1 * vinv);
        v_cache[off + 2] = f32_to_bf16(v2 * vinv);
        v_cache[off + 3] = f32_to_bf16(v3 * vinv);
    } else {
        // R head (d_rel = 16): lanes 0..15 hold one dim each
        int rh = h - n_q - n_kv;
        if (rh >= n_q) return;
        const __nv_bfloat16* src = r_in + (size_t)t * r_stride + r_col_off + rh * 16;
        const __nv_bfloat16* sc = rel_scale + rh * 16;
        float rv = (lane < 16) ? (bf16_to_f32(src[lane]) * bf16_to_f32(sc[lane])) : 0.0f;
        float norm = sqrtf(warp_sum(rv * rv));
        float mult = fminf(rel_clip / (norm + 1e-6f), 1.0f);
        rv = bf16_to_f32(f32_to_bf16(rv * mult));
        if (is_global) rv *= tau;
        if (lane < 16) {
            r_out[((size_t)t * n_q + rh) * 16 + lane] = f32_to_bf16(rv);
        }
    }
}

// Project r_out [rows, n_q, 16] @ rel_proj [16, rel_extent] -> rel_logits [rows, n_q, rel_extent] BF16.
// Grid: (n_q, rows, 1), Block: (128, 1, 1)
KERNEL inkling2_rel_logits_proj_kernel(
    const __nv_bfloat16* __restrict__ r_out,    // [rows, n_q, 16]
    const __nv_bfloat16* __restrict__ rel_proj, // [16, rel_extent]
    __nv_bfloat16* __restrict__ rel_logits,     // [rows, n_q, rel_extent]
    int rows,
    int n_q,
    int rel_extent
) {
    int qh = blockIdx.x;
    int t = blockIdx.y;
    if (t >= rows || qh >= n_q) return;

    __shared__ float s_r[16];
    if (threadIdx.x < 16) {
        s_r[threadIdx.x] = bf16_to_f32(r_out[((size_t)t * n_q + qh) * 16 + threadIdx.x]);
    }
    __syncthreads();

    __nv_bfloat16* dst = rel_logits + ((size_t)t * n_q + qh) * rel_extent;
    for (int col = threadIdx.x; col < rel_extent; col += 128) {
        float acc = 0.0f;
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            acc = fmaf(s_r[k], bf16_to_f32(rel_proj[(size_t)k * rel_extent + col]), acc);
        }
        dst[col] = f32_to_bf16(acc);
    }
}

// ============================================================================
// 6. NoPE + rel_logits + Sink + Channel Gate Attention (Decode/Verify & Prefill)
// ============================================================================

// Split-KV Decode/Verify (T = 1..8, GQA 3:1, D = 128, exact column-stable fixed splits).
// Grid: (num_splits, n_kv, ceil_div(T, 4)), Block: (96, 1, 1) -> 3 warps (1 warp per Q head in KV group!)
KERNEL inkling2_attn_decode_split_kernel(
    const __nv_bfloat16* __restrict__ q,          // [T, n_q, 128]
    const __nv_bfloat16* __restrict__ k_cache,    // [cap, n_kv, 128]
    const __nv_bfloat16* __restrict__ v_cache,    // [cap, n_kv, 128]
    const __nv_bfloat16* __restrict__ rel_logits, // [T, n_q, rel_extent]
    float* __restrict__ part_out,                 // [T, n_q, num_splits, 128]
    float* __restrict__ part_m,                   // [T, n_q, num_splits]
    float* __restrict__ part_l,                   // [T, n_q, num_splits]
    int T,
    int start_pos,
    int n_q,
    int n_kv,
    int window_size, // > 0 => local SWA [max(0, qpos - window + 1), qpos], else global [0, qpos]
    int rel_extent,
    int ring_cap,
    int num_splits,
    const int32_t* __restrict__ pos_ptr // optional device start_pos for CUDA graph replay
) {
    int split_id = blockIdx.x;
    int kv_h = blockIdx.y;
    int col0 = blockIdx.z * 4;
    if (col0 >= T || kv_h >= n_kv || split_id >= num_splits) return;

    int gqa = n_q / n_kv;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n_cols = min(4, T - col0);

    int eff_start = (pos_ptr != nullptr) ? *pos_ptr : start_pos;
    int min_qpos = eff_start + col0;
    int max_qpos = eff_start + col0 + n_cols - 1;
    int global_k_start = (window_size > 0) ? max(0, min_qpos - window_size + 1) : 0;
    int global_k_end = max_qpos + 1;

    // Column-stable absolute-aligned key buckets guarantee 0-ULP T=1 == T=8 parity:
    // - Local SWA (window <= 1024): aligned 256-key buckets (num_splits == 1 or 5)
    // - Global: starts at kpos=0 with fixed power-of-2 bucket size aligned to 256!
    int k_begin, k_end;
    if (num_splits <= 1) {
        k_begin = global_k_start;
        k_end = global_k_end;
    } else if (window_size > 0) {
        int bucket0 = global_k_start & ~255;
        k_begin = bucket0 + split_id * 256;
        k_end = min(global_k_end, k_begin + 256);
    } else {
        int total_keys = global_k_end;
        int raw = (total_keys + num_splits - 1) / num_splits;
        int bucket = 256;
        while (bucket < raw) bucket <<= 1;
        k_begin = split_id * bucket;
        k_end = min(global_k_end, k_begin + bucket);
    }

    __shared__ __nv_bfloat16 smem_k[16][128];
    __shared__ __nv_bfloat16 smem_v[16][128];

    int qh = kv_h * gqa + wid;
    bool active_warp = (wid < gqa);
    int d = lane * 4;

    // Load Q for up to 4 columns into registers.
    float q0[4] = {}, q1[4] = {}, q2[4] = {}, q3[4] = {};
    if (active_warp) {
        if (0 < n_cols) {
            const __nv_bfloat16* qp = q + ((size_t)(col0 + 0) * n_q + qh) * 128 + d;
#pragma unroll
            for (int j = 0; j < 4; ++j) q0[j] = bf16_to_f32(qp[j]);
        }
        if (1 < n_cols) {
            const __nv_bfloat16* qp = q + ((size_t)(col0 + 1) * n_q + qh) * 128 + d;
#pragma unroll
            for (int j = 0; j < 4; ++j) q1[j] = bf16_to_f32(qp[j]);
        }
        if (2 < n_cols) {
            const __nv_bfloat16* qp = q + ((size_t)(col0 + 2) * n_q + qh) * 128 + d;
#pragma unroll
            for (int j = 0; j < 4; ++j) q2[j] = bf16_to_f32(qp[j]);
        }
        if (3 < n_cols) {
            const __nv_bfloat16* qp = q + ((size_t)(col0 + 3) * n_q + qh) * 128 + d;
#pragma unroll
            for (int j = 0; j < 4; ++j) q3[j] = bf16_to_f32(qp[j]);
        }
    }

    float o0[4] = {}, o1[4] = {}, o2[4] = {}, o3[4] = {};
    float m0 = -INFINITY, m1 = -INFINITY, m2 = -INFINITY, m3 = -INFINITY;
    float l0 = 0.0f, l1 = 0.0f, l2 = 0.0f, l3 = 0.0f;

    for (int kb = k_begin; kb < k_end; kb += 16) {
        int tile_k = min(16, k_end - kb);
        // 96 threads load up to 16 * 128 = 2048 bf16s (512 uint2s) for K and V.
        for (int idx = threadIdx.x; idx < tile_k * 32; idx += blockDim.x) {
            int tk = idx >> 5;
            int td = (idx & 31) * 4;
            int kpos = kb + tk;
            int slot = (ring_cap > 0) ? (kpos % ring_cap) : kpos;
            size_t kv_off = ((size_t)slot * n_kv + kv_h) * 128 + td;
            *reinterpret_cast<uint2*>(&smem_k[tk][td]) = *reinterpret_cast<const uint2*>(k_cache + kv_off);
            *reinterpret_cast<uint2*>(&smem_v[tk][td]) = *reinterpret_cast<const uint2*>(v_cache + kv_off);
        }
        __syncthreads();

        if (active_warp) {
            for (int tk = 0; tk < tile_k; ++tk) {
                int kpos = kb + tk;
                float kv[4], vv[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    kv[j] = bf16_to_f32(smem_k[tk][d + j]);
                    vv[j] = bf16_to_f32(smem_v[tk][d + j]);
                }

                // Macro-like inline step for each active column
                if (0 < n_cols) {
                    int qpos = eff_start + col0 + 0;
                    int dist = qpos - kpos;
                    if (dist >= 0 && (window_size == 0 || dist < window_size)) {
                        float dot = q0[0] * kv[0] + q0[1] * kv[1] + q0[2] * kv[2] + q0[3] * kv[3];
                        float s = warp_sum(dot) * kAttnScale;
                        if (dist < rel_extent) {
                            s += bf16_to_f32(rel_logits[((size_t)(col0 + 0) * n_q + qh) * rel_extent + dist]);
                        }
                        float nm = fmaxf(m0, s);
                        float corr = expf(m0 - nm);
                        float p = expf(s - nm);
#pragma unroll
                        for (int j = 0; j < 4; ++j) o0[j] = fmaf(p, vv[j], o0[j] * corr);
                        l0 = l0 * corr + p;
                        m0 = nm;
                    }
                }
                if (1 < n_cols) {
                    int qpos = eff_start + col0 + 1;
                    int dist = qpos - kpos;
                    if (dist >= 0 && (window_size == 0 || dist < window_size)) {
                        float dot = q1[0] * kv[0] + q1[1] * kv[1] + q1[2] * kv[2] + q1[3] * kv[3];
                        float s = warp_sum(dot) * kAttnScale;
                        if (dist < rel_extent) {
                            s += bf16_to_f32(rel_logits[((size_t)(col0 + 1) * n_q + qh) * rel_extent + dist]);
                        }
                        float nm = fmaxf(m1, s);
                        float corr = expf(m1 - nm);
                        float p = expf(s - nm);
#pragma unroll
                        for (int j = 0; j < 4; ++j) o1[j] = fmaf(p, vv[j], o1[j] * corr);
                        l1 = l1 * corr + p;
                        m1 = nm;
                    }
                }
                if (2 < n_cols) {
                    int qpos = eff_start + col0 + 2;
                    int dist = qpos - kpos;
                    if (dist >= 0 && (window_size == 0 || dist < window_size)) {
                        float dot = q2[0] * kv[0] + q2[1] * kv[1] + q2[2] * kv[2] + q2[3] * kv[3];
                        float s = warp_sum(dot) * kAttnScale;
                        if (dist < rel_extent) {
                            s += bf16_to_f32(rel_logits[((size_t)(col0 + 2) * n_q + qh) * rel_extent + dist]);
                        }
                        float nm = fmaxf(m2, s);
                        float corr = expf(m2 - nm);
                        float p = expf(s - nm);
#pragma unroll
                        for (int j = 0; j < 4; ++j) o2[j] = fmaf(p, vv[j], o2[j] * corr);
                        l2 = l2 * corr + p;
                        m2 = nm;
                    }
                }
                if (3 < n_cols) {
                    int qpos = eff_start + col0 + 3;
                    int dist = qpos - kpos;
                    if (dist >= 0 && (window_size == 0 || dist < window_size)) {
                        float dot = q3[0] * kv[0] + q3[1] * kv[1] + q3[2] * kv[2] + q3[3] * kv[3];
                        float s = warp_sum(dot) * kAttnScale;
                        if (dist < rel_extent) {
                            s += bf16_to_f32(rel_logits[((size_t)(col0 + 3) * n_q + qh) * rel_extent + dist]);
                        }
                        float nm = fmaxf(m3, s);
                        float corr = expf(m3 - nm);
                        float p = expf(s - nm);
#pragma unroll
                        for (int j = 0; j < 4; ++j) o3[j] = fmaf(p, vv[j], o3[j] * corr);
                        l3 = l3 * corr + p;
                        m3 = nm;
                    }
                }
            }
        }
        __syncthreads();
    }

    if (!active_warp) return;

    auto write_split = [&](int c, const float (&ov)[4], float mv, float lv) {
        size_t base = ((size_t)(col0 + c) * n_q + qh) * num_splits + split_id;
        if (lane == 0) {
            part_m[base] = mv;
            part_l[base] = lv;
        }
        float* op = part_out + base * 128 + d;
#pragma unroll
        for (int j = 0; j < 4; ++j) op[j] = ov[j];
    };
    if (0 < n_cols) write_split(0, o0, m0, l0);
    if (1 < n_cols) write_split(1, o1, m1, l1);
    if (2 < n_cols) write_split(2, o2, m2, l2);
    if (3 < n_cols) write_split(3, o3, m3, l3);
}

// Merge splits + apply Inkling-2 sink & channel gate:
//   out = bf16(o * sigmoid(gate) * sigmoid(lse - sink))
// Grid: (n_q, T, 1), Block: (32, 1, 1)
KERNEL inkling2_attn_decode_merge_gate_kernel(
    const float* __restrict__ part_out,         // [T, n_q, num_splits, 128]
    const float* __restrict__ part_m,           // [T, n_q, num_splits]
    const float* __restrict__ part_l,           // [T, n_q, num_splits]
    const __nv_bfloat16* __restrict__ gate_buf, // [T, gate_stride]
    const __nv_bfloat16* __restrict__ sink_buf, // [T, sink_stride]
    __nv_bfloat16* __restrict__ out,            // [T, n_q, 128]
    int T,
    int n_q,
    int num_splits,
    int gate_stride,
    int gate_col_off,
    int sink_stride,
    int sink_col_off
) {
    int qh = blockIdx.x;
    int t = blockIdx.y;
    if (t >= T || qh >= n_q) return;
    int lane = threadIdx.x;
    int d = lane * 4;

    size_t base = ((size_t)t * n_q + qh) * num_splits;
    float m_all = -INFINITY;
    for (int s = 0; s < num_splits; ++s) {
        m_all = fmaxf(m_all, part_m[base + s]);
    }
    float l_all = 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
        float lv = part_l[base + s];
        if (lv <= 0.0f) continue;
        float w = expf(part_m[base + s] - m_all);
        l_all += lv * w;
        const float* po = part_out + (base + s) * 128 + d;
        acc0 = fmaf(po[0], w, acc0);
        acc1 = fmaf(po[1], w, acc1);
        acc2 = fmaf(po[2], w, acc2);
        acc3 = fmaf(po[3], w, acc3);
    }

    float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
    float lse = (l_all > 0.0f) ? (m_all + logf(l_all)) : -INFINITY;
    float sink_val = bf16_to_f32(sink_buf[(size_t)t * sink_stride + sink_col_off + qh]);
    float sink_sig = 1.0f / (1.0f + expf(-(lse - sink_val)));

    const __nv_bfloat16* gp = gate_buf + (size_t)t * gate_stride + gate_col_off + qh * 128 + d;
    __nv_bfloat16* op = out + ((size_t)t * n_q + qh) * 128 + d;

    float g0 = 1.0f / (1.0f + expf(-bf16_to_f32(gp[0])));
    float g1 = 1.0f / (1.0f + expf(-bf16_to_f32(gp[1])));
    float g2 = 1.0f / (1.0f + expf(-bf16_to_f32(gp[2])));
    float g3 = 1.0f / (1.0f + expf(-bf16_to_f32(gp[3])));

    op[0] = f32_to_bf16((acc0 * inv_l) * g0 * sink_sig);
    op[1] = f32_to_bf16((acc1 * inv_l) * g1 * sink_sig);
    op[2] = f32_to_bf16((acc2 * inv_l) * g2 * sink_sig);
    op[3] = f32_to_bf16((acc3 * inv_l) * g3 * sink_sig);
}

// Prefill NoPE + rel_logits + Sink + Channel Gate Attention (T > 8).
// Grid: (ceil_div(T, 4), n_kv, 1), Block: (128, 1, 1) -> 4 warps (1 warp per query token, loops over gqa=3 heads).
KERNEL inkling2_attn_prefill_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    const __nv_bfloat16* __restrict__ rel_logits,
    const __nv_bfloat16* __restrict__ gate_buf,
    const __nv_bfloat16* __restrict__ sink_buf,
    __nv_bfloat16* __restrict__ out,
    int T,
    int start_pos,
    int n_q,
    int n_kv,
    int window_size,
    int rel_extent,
    int ring_cap,
    int gate_stride,
    int gate_col_off,
    int sink_stride,
    int sink_col_off
) {
    int col0 = blockIdx.x * 4;
    int kv_h = blockIdx.y;
    if (col0 >= T || kv_h >= n_kv) return;

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int d = lane * 4;
    int gqa = n_q / n_kv;
    int n_cols = min(4, T - col0);
    int t = col0 + wid;
    bool valid_t = (wid < n_cols);
    int qpos = start_pos + t;

    int k_start = (window_size > 0) ? max(0, start_pos + col0 - window_size + 1) : 0;
    int k_end = start_pos + col0 + n_cols;

    __shared__ __nv_bfloat16 smem_k[16][128];
    __shared__ __nv_bfloat16 smem_v[16][128];

    // Hold 3 Q heads in registers per warp (gqa == 3 for Inkling-2-Mini).
    for (int h_rel = 0; h_rel < gqa; ++h_rel) {
        int qh = kv_h * gqa + h_rel;
        float qv0 = 0.0f, qv1 = 0.0f, qv2 = 0.0f, qv3 = 0.0f;
        if (valid_t) {
            const __nv_bfloat16* qp = q + ((size_t)t * n_q + qh) * 128 + d;
            qv0 = bf16_to_f32(qp[0]);
            qv1 = bf16_to_f32(qp[1]);
            qv2 = bf16_to_f32(qp[2]);
            qv3 = bf16_to_f32(qp[3]);
        }
        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
        float mv = -INFINITY, lv = 0.0f;

        for (int kb = k_start; kb < k_end; kb += 16) {
            int tile_k = min(16, k_end - kb);
            for (int idx = threadIdx.x; idx < tile_k * 32; idx += 128) {
                int tk = idx >> 5;
                int td = (idx & 31) * 4;
                int kpos = kb + tk;
                int slot = (ring_cap > 0) ? (kpos % ring_cap) : kpos;
                size_t kv_off = ((size_t)slot * n_kv + kv_h) * 128 + td;
                *reinterpret_cast<uint2*>(&smem_k[tk][td]) = *reinterpret_cast<const uint2*>(k_cache + kv_off);
                *reinterpret_cast<uint2*>(&smem_v[tk][td]) = *reinterpret_cast<const uint2*>(v_cache + kv_off);
            }
            __syncthreads();

            if (valid_t) {
                for (int tk = 0; tk < tile_k; ++tk) {
                    int kpos = kb + tk;
                    int dist = qpos - kpos;
                    if (dist < 0 || (window_size > 0 && dist >= window_size)) continue;
                    float dot = qv0 * bf16_to_f32(smem_k[tk][d + 0])
                              + qv1 * bf16_to_f32(smem_k[tk][d + 1])
                              + qv2 * bf16_to_f32(smem_k[tk][d + 2])
                              + qv3 * bf16_to_f32(smem_k[tk][d + 3]);
                    float s = warp_sum(dot) * kAttnScale;
                    if (dist < rel_extent) {
                        s += bf16_to_f32(rel_logits[((size_t)t * n_q + qh) * rel_extent + dist]);
                    }
                    float nm = fmaxf(mv, s);
                    float corr = expf(mv - nm);
                    float p = expf(s - nm);
                    o0 = fmaf(p, bf16_to_f32(smem_v[tk][d + 0]), o0 * corr);
                    o1 = fmaf(p, bf16_to_f32(smem_v[tk][d + 1]), o1 * corr);
                    o2 = fmaf(p, bf16_to_f32(smem_v[tk][d + 2]), o2 * corr);
                    o3 = fmaf(p, bf16_to_f32(smem_v[tk][d + 3]), o3 * corr);
                    lv = lv * corr + p;
                    mv = nm;
                }
            }
            __syncthreads();
        }

        if (valid_t) {
            float inv_l = (lv > 0.0f) ? (1.0f / lv) : 0.0f;
            float lse = (lv > 0.0f) ? (mv + logf(lv)) : -INFINITY;
            float sink_val = bf16_to_f32(sink_buf[(size_t)t * sink_stride + sink_col_off + qh]);
            float sink_sig = 1.0f / (1.0f + expf(-(lse - sink_val)));
            const __nv_bfloat16* gp = gate_buf + (size_t)t * gate_stride + gate_col_off + qh * 128 + d;
            __nv_bfloat16* op = out + ((size_t)t * n_q + qh) * 128 + d;
            op[0] = f32_to_bf16((o0 * inv_l) * (1.0f / (1.0f + expf(-bf16_to_f32(gp[0])))) * sink_sig);
            op[1] = f32_to_bf16((o1 * inv_l) * (1.0f / (1.0f + expf(-bf16_to_f32(gp[1])))) * sink_sig);
            op[2] = f32_to_bf16((o2 * inv_l) * (1.0f / (1.0f + expf(-bf16_to_f32(gp[2])))) * sink_sig);
            op[3] = f32_to_bf16((o3 * inv_l) * (1.0f / (1.0f + expf(-bf16_to_f32(gp[3])))) * sink_sig);
        }
    }
}

// ============================================================================
// 7. MoE Router (128 experts, top-8, biased sigmoid selection, unbiased logsigmoid renorm)
// ============================================================================

DEV uint32_t ordered_f32_key(float score) {
    uint32_t b = (score == 0.0f) ? 0u : __float_as_uint(score);
    return b ^ ((uint32_t)((int32_t)b >> 31) | 0x80000000u);
}

// Grid: (rows, 1, 1), Block: (32, 1, 1) (1 warp per token, 4 experts per lane)
KERNEL inkling2_route_experts_kernel(
    const float* __restrict__ logits, // [rows, 128] FP32
    const float* __restrict__ bias,   // [128] FP32
    int32_t* __restrict__ out_ids,    // [rows, 8]
    float* __restrict__ out_weights,  // [rows, 8]
    int rows,
    float route_scale
) {
    int row = blockIdx.x;
    if (row >= rows) return;
    int lane = threadIdx.x;

    const float* lr = logits + (size_t)row * 128;
    uint32_t keys[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        int e = lane + 32 * j;
        float z = lr[e];
        float sel = __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-z))) + bias[e];
        keys[j] = ordered_f32_key(sel);
    }

    int chosen_id = 0;
#pragma unroll
    for (int rank = 0; rank < 8; ++rank) {
        uint32_t best = max(max(keys[0], keys[1]), max(keys[2], keys[3]));
        best = __reduce_max_sync(0xffffffffu, best);
        uint32_t tie = 0u;
#pragma unroll
        for (int j = 3; j >= 0; --j) {
            if (keys[j] == best) tie = 65535u - (uint32_t)(lane + 32 * j);
        }
        int winner = (int)(65535u - __reduce_max_sync(0xffffffffu, tie));
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (winner == lane + 32 * j) keys[j] = 0u;
        }
        if (lane == rank) chosen_id = winner;
    }

    float lp = 0.0f;
    if (lane < 8) {
        float z = lr[chosen_id];
        lp = fminf(z, 0.0f) - log1pf(expf(-fabsf(z)));
    }
    // Broadcast top-8 log_probs across warp lanes 0..7 for exact pairwise sum order.
    float lp0 = __shfl_sync(0xffffffffu, lp, 0);
    float lp1 = __shfl_sync(0xffffffffu, lp, 1);
    float lp2 = __shfl_sync(0xffffffffu, lp, 2);
    float lp3 = __shfl_sync(0xffffffffu, lp, 3);
    float lp4 = __shfl_sync(0xffffffffu, lp, 4);
    float lp5 = __shfl_sync(0xffffffffu, lp, 5);
    float lp6 = __shfl_sync(0xffffffffu, lp, 6);
    float lp7 = __shfl_sync(0xffffffffu, lp, 7);

    float m = fmaxf(
        fmaxf(fmaxf(lp0, lp1), fmaxf(lp2, lp3)),
        fmaxf(fmaxf(lp4, lp5), fmaxf(lp6, lp7))
    );
    float s0 = expf(lp0 - m), s1 = expf(lp1 - m), s2 = expf(lp2 - m), s3 = expf(lp3 - m);
    float s4 = expf(lp4 - m), s5 = expf(lp5 - m), s6 = expf(lp6 - m), s7 = expf(lp7 - m);
    float total = ((s0 + s2) + (s1 + s3)) + ((s4 + s6) + (s5 + s7));
    float lse = m + logf(total);

    if (lane < 8) {
        out_ids[(size_t)row * 8 + lane] = chosen_id;
        out_weights[(size_t)row * 8 + lane] = expf(lp - lse) * route_scale;
    }
}

// ============================================================================
// 8. NVFP4 fouroversix_mae(1536.0) Activation Quantization & Capped SwiGLU
// ============================================================================

// Quantize BF16 [rows, K] (K % 16 == 0) using exact fouroversix_mae(1536.0f).
// Grid: (rows, 1, 1), Block: (256, 1, 1) -> 128 lane-pairs, 8 values per lane per 16-elem block.
KERNEL inkling2_nvfp4_quant_fouroversix_kernel(
    const __nv_bfloat16* __restrict__ x,
    uint8_t* __restrict__ out_codes,  // [rows, K/2]
    uint8_t* __restrict__ out_scales, // [rows, K/16] E4M3FN
    float* __restrict__ out_amax,     // [rows]
    int rows,
    int K
) {
    int row = blockIdx.x;
    if (row >= rows) return;
    const __nv_bfloat16* xr = x + (size_t)row * K;

    __shared__ float smem[8];
    float local_max = 0.0f;
    for (int i = threadIdx.x; i < K; i += 256) {
        local_max = fmaxf(local_max, fabsf(bf16_to_f32(xr[i])));
    }
    float amax = block_max_256(local_max, smem);
    if (threadIdx.x == 0) out_amax[row] = amax;

    int pair_id = threadIdx.x >> 1;
    int part = threadIdx.x & 1; // 0 -> elems 0..7, 1 -> elems 8..15
    int n_blocks = K / 16;

    uint8_t* cr = out_codes + (size_t)row * (K / 2);
    uint8_t* sr = out_scales + (size_t)row * n_blocks;

    for (int blk = pair_id; blk < n_blocks; blk += 128) {
        int base = blk * 16 + part * 8;
        float v[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            v[j] = bf16_to_f32(xr[base + j]);
        }
        uint32_t packed;
        uint8_t sc;
        fouroversix_quant_8(v, amax, packed, sc);
        *reinterpret_cast<uint32_t*>(cr + blk * 8 + part * 4) = packed;
        if (part == 0) sr[blk] = sc;
    }
}

// Fused Interleaved Capped SwiGLU * gamma + fouroversix_mae(1536.0f) NVFP4 quantization.
// Input: w13_out [routes, 2*F] BF16 (interleaved [gate_0, up_0, ...]), gammas [routes] FP32.
// Supports F <= 4608 (Inkling-2-Mini has F = 1152).
// Grid: (routes, 1, 1), Block: (256, 1, 1)
KERNEL inkling2_capped_swiglu_nvfp4_quant_kernel(
    const __nv_bfloat16* __restrict__ w13_out,
    const float* __restrict__ gammas,
    const int32_t* __restrict__ route_indices, // optional: maps compact row r -> original route index in gammas
    uint8_t* __restrict__ out_codes,  // [routes, F/2]
    uint8_t* __restrict__ out_scales, // [routes, F/16]
    float* __restrict__ out_amax,     // [routes]
    int routes,
    int F,
    float gate_cap,
    float up_cap
) {
    int r = blockIdx.x;
    if (r >= routes) return;
    const __nv_bfloat16* src = w13_out + (size_t)r * (2 * F);
    int orig_r = (route_indices != nullptr) ? route_indices[r] : r;
    float gamma = gammas[orig_r];

    // 1152 * 2 = 2304 B (supports up to 4608 -> 9216 B).
    __shared__ __nv_bfloat16 s_mid[4608];
    __shared__ float smem[8];

    float local_max = 0.0f;
    for (int col = threadIdx.x; col < F; col += 256) {
        float g = bf16_to_f32(src[2 * col]);
        float u = bf16_to_f32(src[2 * col + 1]);
        __nv_bfloat16 b = f32_to_bf16(capped_swiglu_dev(g, u, gamma, gate_cap, up_cap));
        s_mid[col] = b;
        local_max = fmaxf(local_max, fabsf(bf16_to_f32(b)));
    }
    float amax = block_max_256(local_max, smem);
    if (threadIdx.x == 0) out_amax[r] = amax;

    int pair_id = threadIdx.x >> 1;
    int part = threadIdx.x & 1;
    int n_blocks = F / 16;

    uint8_t* cr = out_codes + (size_t)r * (F / 2);
    uint8_t* sr = out_scales + (size_t)r * n_blocks;

    for (int blk = pair_id; blk < n_blocks; blk += 128) {
        int base = blk * 16 + part * 8;
        float v[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            v[j] = bf16_to_f32(s_mid[base + j]);
        }
        uint32_t packed;
        uint8_t sc;
        fouroversix_quant_8(v, amax, packed, sc);
        *reinterpret_cast<uint32_t*>(cr + blk * 8 + part * 4) = packed;
        if (part == 0) sr[blk] = sc;
    }
}

// Interleaved Capped SwiGLU * gamma -> BF16 (for MXFP8 layers 20..23).
// Grid: (ceil_div(routes * F, 256), 1, 1), Block: (256, 1, 1)
KERNEL inkling2_capped_swiglu_bf16_kernel(
    const __nv_bfloat16* __restrict__ w13_out,
    const float* __restrict__ gammas,
    const int32_t* __restrict__ route_indices, // optional: maps compact row r -> original route index in gammas
    __nv_bfloat16* __restrict__ out_bf16,
    int routes,
    int F,
    float gate_cap,
    float up_cap
) {
    size_t idx = (size_t)blockIdx.x * 256 + threadIdx.x;
    size_t total = (size_t)routes * F;
    if (idx >= total) return;
    int r = (int)(idx / F);
    int col = (int)(idx % F);
    const __nv_bfloat16* src = w13_out + (size_t)r * (2 * F) + 2 * col;
    float g = bf16_to_f32(src[0]);
    float u = bf16_to_f32(src[1]);
    int orig_r = (route_indices != nullptr) ? route_indices[r] : r;
    out_bf16[idx] = f32_to_bf16(capped_swiglu_dev(g, u, gammas[orig_r], gate_cap, up_cap));
}

// ============================================================================
// 9. Unified Tiled NVFP4 MoE GEMV/GEMM (fouroversix_mae(1536.0), Layers 0..19)
// ============================================================================

struct MoeTile {
    int32_t expert_slot; // local expert index in w_codes/w_scales/w_amax
    int32_t tile_start;  // start index in tile_src_rows / tile_dst_rows
    int32_t tile_len;    // 1..=8
};

// Grid: (ceil_div(N, 8), num_tiles, 1), Block: (256, 1, 1) -> 8 warps, 1 warp per output row n.
// Weights are read ONCE per tile and shared across up to 8 tokens hitting the same expert!
// Exact outer scale: (x_amax[src] * w_amax[slot]) / (1536.0f * w_denom).
KERNEL inkling2_nvfp4_moe_gemm_kernel(
    const uint8_t* __restrict__ x_codes,      // [R_in, K/2]
    const uint8_t* __restrict__ x_scales,     // [R_in, K/16] E4M3FN
    const float* __restrict__ x_amax,         // [R_in]
    const uint8_t* __restrict__ w_codes,      // [E_slot, N, K/2]
    const uint8_t* __restrict__ w_scales,     // [E_slot, N, K/16] E4M3FN
    const float* __restrict__ w_amax,         // [E_slot]
    float w_denom,
    const MoeTile* __restrict__ tiles,        // [num_tiles]
    const int32_t* __restrict__ src_rows,     // [total_routes]
    const int32_t* __restrict__ dst_rows,     // [total_routes]
    __nv_bfloat16* __restrict__ y_out,        // [R_out, N] BF16
    int N,
    int K,
    int num_tiles
) {
    int tile_idx = blockIdx.y;
    if (tile_idx >= num_tiles) return;

    MoeTile tile = tiles[tile_idx];
    int tlen = tile.tile_len;
    int tstart = tile.tile_start;
    int eslot = tile.expert_slot;

    int k_bytes = K / 2;
    int k_blks = K / 16;

    // Static shared memory for up to 8 quantized activations (K <= 2304):
    // 8 * 1152 = 9216 B codes + 8 * 144 = 1152 B scales + 32 B amax = 10,400 B.
    __shared__ __align__(16) uint8_t s_xc[8 * 1152];
    __shared__ __align__(16) uint8_t s_xs[8 * 144];
    __shared__ float s_xa[8];
    __shared__ int32_t s_dst[8];

    if (threadIdx.x < tlen) {
        int srow = src_rows[tstart + threadIdx.x];
        s_xa[threadIdx.x] = x_amax[srow];
        s_dst[threadIdx.x] = dst_rows[tstart + threadIdx.x];
    }
    // Load codes (4 bytes/iter) and scales (1 byte/iter) into shared memory.
    int total_c4 = tlen * (k_bytes / 4);
    for (int i = threadIdx.x; i < total_c4; i += 256) {
        int m = i / (k_bytes / 4);
        int c4 = i % (k_bytes / 4);
        int srow = src_rows[tstart + m];
        *reinterpret_cast<uint32_t*>(s_xc + m * k_bytes + c4 * 4) =
            *reinterpret_cast<const uint32_t*>(x_codes + (size_t)srow * k_bytes + c4 * 4);
    }
    int total_s = tlen * k_blks;
    for (int i = threadIdx.x; i < total_s; i += 256) {
        int m = i / k_blks;
        int sb = i % k_blks;
        int srow = src_rows[tstart + m];
        s_xs[m * k_blks + sb] = x_scales[(size_t)srow * k_blks + sb];
    }
    __syncthreads();

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n = blockIdx.x * 8 + wid;
    if (n >= N) return;

    const uint8_t* wr = w_codes + ((size_t)eslot * N + n) * k_bytes;
    const uint8_t* wsr = w_scales + ((size_t)eslot * N + n) * k_blks;

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    // 2 lanes per 16-element block (lane_pair = lane >> 1, half = lane & 1 -> 4 bytes = 8 nibbles/lane).
    // 16 blocks per warp step -> 128 bytes coalesced load per warp!
    int half = lane & 1;
    int pair = lane >> 1;
    for (int blk = pair; blk < k_blks; blk += 16) {
        uint32_t w4 = *reinterpret_cast<const uint32_t*>(wr + blk * 8 + half * 4);
        float ws = e4m3_to_f32(wsr[blk]);

        float2 w01 = e2m1x2_to_f32((uint8_t)(w4 & 0xFFu));
        float2 w23 = e2m1x2_to_f32((uint8_t)((w4 >> 8) & 0xFFu));
        float2 w45 = e2m1x2_to_f32((uint8_t)((w4 >> 16) & 0xFFu));
        float2 w67 = e2m1x2_to_f32((uint8_t)((w4 >> 24) & 0xFFu));

#pragma unroll
        for (int m = 0; m < 8; ++m) {
            if (m < tlen) {
                uint32_t x4 = *reinterpret_cast<const uint32_t*>(s_xc + m * k_bytes + blk * 8 + half * 4);
                float xs = e4m3_to_f32(s_xs[m * k_blks + blk]);
                float2 x01 = e2m1x2_to_f32((uint8_t)(x4 & 0xFFu));
                float2 x23 = e2m1x2_to_f32((uint8_t)((x4 >> 8) & 0xFFu));
                float2 x45 = e2m1x2_to_f32((uint8_t)((x4 >> 16) & 0xFFu));
                float2 x67 = e2m1x2_to_f32((uint8_t)((x4 >> 24) & 0xFFu));

                float dot = fmaf(w01.x, x01.x, w01.y * x01.y);
                dot = fmaf(w23.x, x23.x, fmaf(w23.y, x23.y, dot));
                dot = fmaf(w45.x, x45.x, fmaf(w45.y, x45.y, dot));
                dot = fmaf(w67.x, x67.x, fmaf(w67.y, x67.y, dot));
                acc[m] = fmaf(dot, ws * xs, acc[m]);
            }
        }
    }

    float wa = w_amax[eslot];
    float inv_outer_denom = __frcp_rn(__fmul_rn(kNvfp4GlobalScale, w_denom));

#pragma unroll
    for (int m = 0; m < 8; ++m) {
        if (m < tlen) {
            float sum = warp_sum(acc[m]);
            if (lane == 0) {
                float outer = __fmul_rn(__fmul_rn(s_xa[m], wa), inv_outer_denom);
                y_out[(size_t)s_dst[m] * N + n] = f32_to_bf16(__fmul_rn(sum, outer));
            }
        }
    }
}

// ============================================================================
// 10. Unified Tiled MXFP8 W8A16 MoE GEMV/GEMM (F8E4M3 + UE8M0 blk32, Layers 20..23)
// ============================================================================

// Grid: (ceil_div(N, 8), num_tiles, 1), Block: (256, 1, 1) -> 8 warps, 1 warp per output row n.
// Weights are read ONCE per tile and shared across up to 8 BF16 activation rows in smem!
KERNEL inkling2_mxfp8_w8a16_moe_gemm_kernel(
    const __nv_bfloat16* __restrict__ x_bf16, // [R_in, K] BF16
    const uint8_t* __restrict__ w_fp8,        // [E_slot, N, K] F8E4M3FN
    const uint8_t* __restrict__ w_scales,     // [E_slot, N, K/32] UE8M0
    const MoeTile* __restrict__ tiles,        // [num_tiles]
    const int32_t* __restrict__ src_rows,     // [total_routes]
    const int32_t* __restrict__ dst_rows,     // [total_routes]
    __nv_bfloat16* __restrict__ y_out,        // [R_out, N] BF16
    int N,
    int K,
    int num_tiles
) {
    int tile_idx = blockIdx.y;
    if (tile_idx >= num_tiles) return;

    MoeTile tile = tiles[tile_idx];
    int tlen = tile.tile_len;
    int tstart = tile.tile_start;
    int eslot = tile.expert_slot;

    // 8 * 2304 * 2 B = 36,864 B static shared memory (fits in 48 KiB default smem!).
    __shared__ __align__(16) __nv_bfloat16 s_x[8 * 2304];
    __shared__ int32_t s_dst[8];

    if (threadIdx.x < tlen) {
        s_dst[threadIdx.x] = dst_rows[tstart + threadIdx.x];
    }
    int k_vec8 = K / 8;
    int total_v = tlen * k_vec8;
    for (int i = threadIdx.x; i < total_v; i += 256) {
        int m = i / k_vec8;
        int v = i % k_vec8;
        int srow = src_rows[tstart + m];
        *reinterpret_cast<uint4*>(s_x + m * K + v * 8) =
            *reinterpret_cast<const uint4*>(x_bf16 + (size_t)srow * K + v * 8);
    }
    __syncthreads();

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n = blockIdx.x * 8 + wid;
    if (n >= N) return;

    int k_blks = K / 32;
    const uint8_t* wr = w_fp8 + ((size_t)eslot * N + n) * K;
    const uint8_t* wsr = w_scales + ((size_t)eslot * N + n) * k_blks;

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    // 4 lanes per 32-element MXFP8 block -> each lane owns 8 consecutive FP8 weights (uint2),
    // 8 blocks per warp step -> 256 bytes coalesced load per warp!
    int qtr = lane & 3;
    int grp = lane >> 2;
    for (int blk = grp; blk < k_blks; blk += 8) {
        int k_off = blk * 32 + qtr * 8;
        uint2 w8 = *reinterpret_cast<const uint2*>(wr + k_off);
        float ws = ue8m0_to_f32(wsr[blk]);

        float2 w01 = e4m3x2_to_f32((uint16_t)(w8.x & 0xFFFFu));
        float2 w23 = e4m3x2_to_f32((uint16_t)(w8.x >> 16));
        float2 w45 = e4m3x2_to_f32((uint16_t)(w8.y & 0xFFFFu));
        float2 w67 = e4m3x2_to_f32((uint16_t)(w8.y >> 16));

#pragma unroll
        for (int m = 0; m < 8; ++m) {
            if (m < tlen) {
                uint4 xpack = *reinterpret_cast<const uint4*>(s_x + m * K + k_off);
                const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xpack);
                float2 x01 = __bfloat1622float2(x2[0]);
                float2 x23 = __bfloat1622float2(x2[1]);
                float2 x45 = __bfloat1622float2(x2[2]);
                float2 x67 = __bfloat1622float2(x2[3]);

                float dot = fmaf(w01.x, x01.x, w01.y * x01.y);
                dot = fmaf(w23.x, x23.x, fmaf(w23.y, x23.y, dot));
                dot = fmaf(w45.x, x45.x, fmaf(w45.y, x45.y, dot));
                dot = fmaf(w67.x, x67.x, fmaf(w67.y, x67.y, dot));
                acc[m] = fmaf(dot, ws, acc[m]);
            }
        }
    }

#pragma unroll
    for (int m = 0; m < 8; ++m) {
        if (m < tlen) {
            float sum = warp_sum(acc[m]);
            if (lane == 0) {
                y_out[(size_t)s_dst[m] * N + n] = f32_to_bf16(sum);
            }
        }
    }
}

// Sum top-8 MoE routes per token in FP32 -> BF16 [tokens, dim].
// Grid: (ceil_div(dim, 256), tokens, 1), Block: (256, 1, 1)
KERNEL inkling2_moe_combine_top8_kernel(
    const __nv_bfloat16* __restrict__ route_out, // [tokens * 8, dim]
    __nv_bfloat16* __restrict__ out,             // [tokens, dim]
    int tokens,
    int dim
) {
    int col = blockIdx.x * 256 + threadIdx.x;
    int t = blockIdx.y;
    if (col >= dim || t >= tokens) return;
    const __nv_bfloat16* base = route_out + (size_t)t * 8 * dim + col;
    float sum = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        sum += bf16_to_f32(base[(size_t)k * dim]);
    }
    out[(size_t)t * dim + col] = f32_to_bf16(sum);
}

// ============================================================================
// 11. Final Softcap Logits (30.0 * tanh(z / 30.0), optional BF16 bias add)
// ============================================================================

// Grid: (ceil_div(vocab, 256), rows, 1), Block: (256, 1, 1)
// When bias != nullptr (DSpark), adds base + bias in BF16 before FP32 softcap!
KERNEL inkling2_softcap_logits_kernel(
    const float* __restrict__ base_f32,          // [rows, base_stride] (used if base_is_bf16 == 0)
    const __nv_bfloat16* __restrict__ base_bf16, // [rows, base_stride] (used if base_is_bf16 != 0)
    const __nv_bfloat16* __restrict__ bias_bf16, // optional [rows, bias_stride]
    float* __restrict__ out_f32,                 // [rows, vocab]
    int rows,
    int vocab,
    int base_stride,
    int bias_stride,
    int base_is_bf16,
    float cap
) {
    int col = blockIdx.x * 256 + threadIdx.x;
    int row = blockIdx.y;
    if (col >= vocab || row >= rows) return;

    float v = base_is_bf16
        ? bf16_to_f32(base_bf16[(size_t)row * base_stride + col])
        : base_f32[(size_t)row * base_stride + col];
    if (bias_bf16 != nullptr) {
        float b = bf16_to_f32(bias_bf16[(size_t)row * bias_stride + col]);
        v = bf16_to_f32(f32_to_bf16(__fadd_rn(v, b)));
    }
    float scaled = __fmul_rn(v, __fdiv_rn(1.0f, cap));
    float act = (fabsf(scaled) < 0.0001220703125f) ? scaled : tanhf(scaled);
    out_f32[(size_t)row * vocab + col] = __fmul_rn(act, cap);
}

// ============================================================================
// 12. DSpark 3-Layer Drafter Kernels (mix_rmsnorm, NeoX RoPE, Non-Causal SWA, Markov RNN)
// ============================================================================

// Mix 4 target taps [4, rows, dim] BF16 with softmax alpha[4] in FP32, then plain RMSNorm.
// Grid: (rows, 1, 1), Block: (256, 1, 1)
KERNEL inkling2_dspark_mix_rmsnorm_kernel(
    const __nv_bfloat16* __restrict__ taps,   // [4, tap_row_stride, dim] BF16
    float a0,
    float a1,
    float a2,
    float a3,
    const __nv_bfloat16* __restrict__ weight, // [dim] BF16
    __nv_bfloat16* __restrict__ out,          // [rows, dim] BF16
    int rows,
    int tap_row_stride,
    int dim,
    float eps
) {
    int row = blockIdx.x;
    if (row >= rows) return;

    const __nv_bfloat16* t0 = taps + ((size_t)0 * tap_row_stride + row) * dim;
    const __nv_bfloat16* t1 = taps + ((size_t)1 * tap_row_stride + row) * dim;
    const __nv_bfloat16* t2 = taps + ((size_t)2 * tap_row_stride + row) * dim;
    const __nv_bfloat16* t3 = taps + ((size_t)3 * tap_row_stride + row) * dim;

    __shared__ float smem[8];
    float sq = 0.0f;
    for (int col = threadIdx.x; col < dim; col += 256) {
        float m = a0 * bf16_to_f32(t0[col])
                + a1 * bf16_to_f32(t1[col])
                + a2 * bf16_to_f32(t2[col])
                + a3 * bf16_to_f32(t3[col]);
        sq = fmaf(m, m, sq);
    }
    float inv = rsqrtf(block_sum_256(sq, smem) / (float)dim + eps);

    __nv_bfloat16* dst = out + (size_t)row * dim;
    for (int col = threadIdx.x; col < dim; col += 256) {
        float m = a0 * bf16_to_f32(t0[col])
                + a1 * bf16_to_f32(t1[col])
                + a2 * bf16_to_f32(t2[col])
                + a3 * bf16_to_f32(t3[col]);
        dst[col] = f32_to_bf16(m * inv * bf16_to_f32(weight[col]));
    }
}

// DSpark plain RMSNorm (BF16 round before RoPE!) + NeoX RoPE (theta = 1e6) + KV cache store.
// Mode 0 (ctx inject): reads kv_ctx [rows, 2*n_kv*128], norms K with k_norm, applies RoPE, stores K/V into cache.
// Mode 1 (block prep): reads qkv [rows, (n_q+2*n_kv)*128], norms Q/K with q_norm/k_norm, applies RoPE, writes q_out & stores K/V into cache.
// Grid: (mode == 0 ? n_kv : (n_q + n_kv), rows, 1), Block: (32, 1, 1)
KERNEL inkling2_dspark_rope_kv_store_kernel(
    const __nv_bfloat16* __restrict__ in_buf,
    const __nv_bfloat16* __restrict__ q_norm_w, // [128] (mode 1 only)
    const __nv_bfloat16* __restrict__ k_norm_w, // [128]
    __nv_bfloat16* __restrict__ q_out,          // [rows, n_q, 128] (mode 1 only)
    __nv_bfloat16* __restrict__ k_cache,        // [cap, n_kv, 128]
    __nv_bfloat16* __restrict__ v_cache,        // [cap, n_kv, 128]
    int rows,
    int start_pos,
    int n_q,
    int n_kv,
    int ring_cap,
    int mode,
    float eps,
    float rope_theta
) {
    int h = blockIdx.x;
    int row = blockIdx.y;
    if (row >= rows) return;
    int lane = threadIdx.x;
    int pos = start_pos + row;

    int d0 = 2 * lane;
    int d1 = 64 + 2 * lane;

    bool is_q = (mode == 1) && (h < n_q);
    int kh = (mode == 1) ? (h - n_q) : h;
    int row_stride = (mode == 1) ? ((n_q + 2 * n_kv) * 128) : (2 * n_kv * 128);
    const __nv_bfloat16* base = in_buf + (size_t)row * row_stride;
    const __nv_bfloat16* src = is_q
        ? (base + h * 128)
        : (base + (mode == 1 ? n_q * 128 : 0) + kh * 128);
    const __nv_bfloat16* nw = is_q ? q_norm_w : k_norm_w;

    float2 lo = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(src + d0));
    float2 hi = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(src + d1));
    float sq = warp_sum(lo.x * lo.x + lo.y * lo.y + hi.x * hi.x + hi.y * hi.y);
    float inv = rsqrtf(sq * (1.0f / 128.0f) + eps);

    float2 wlo = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(nw + d0));
    float2 whi = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(nw + d1));
    // Exact BF16 materialization before NeoX RoPE (dspark_kernels.py line 127).
    lo.x = bf16_to_f32(f32_to_bf16((lo.x * inv) * wlo.x));
    lo.y = bf16_to_f32(f32_to_bf16((lo.y * inv) * wlo.y));
    hi.x = bf16_to_f32(f32_to_bf16((hi.x * inv) * whi.x));
    hi.y = bf16_to_f32(f32_to_bf16((hi.y * inv) * whi.y));

    float inv_f0 = powf(rope_theta, -((float)(2 * d0) / 128.0f));
    float inv_f1 = powf(rope_theta, -((float)(2 * (d0 + 1)) / 128.0f));
    float s0, c0, s1, c1;
    sincosf((float)pos * inv_f0, &s0, &c0);
    sincosf((float)pos * inv_f1, &s1, &c1);

    float rlo_x = lo.x * c0 - hi.x * s0;
    float rhi_x = hi.x * c0 + lo.x * s0;
    float rlo_y = lo.y * c1 - hi.y * s1;
    float rhi_y = hi.y * c1 + lo.y * s1;

    __nv_bfloat162 blo = __floats2bfloat162_rn(rlo_x, rlo_y);
    __nv_bfloat162 bhi = __floats2bfloat162_rn(rhi_x, rhi_y);

    if (is_q) {
        __nv_bfloat16* dst = q_out + ((size_t)row * n_q + h) * 128;
        *reinterpret_cast<__nv_bfloat162*>(dst + d0) = blo;
        *reinterpret_cast<__nv_bfloat162*>(dst + d1) = bhi;
    } else {
        int slot = (ring_cap > 0) ? (pos % ring_cap) : pos;
        size_t kv_off = ((size_t)slot * n_kv + kh) * 128;
        *reinterpret_cast<__nv_bfloat162*>(k_cache + kv_off + d0) = blo;
        *reinterpret_cast<__nv_bfloat162*>(k_cache + kv_off + d1) = bhi;

        const __nv_bfloat16* vsrc = base + ((mode == 1 ? n_q : 0) + n_kv + kh) * 128;
        *reinterpret_cast<__nv_bfloat162*>(v_cache + kv_off + d0) =
            *reinterpret_cast<const __nv_bfloat162*>(vsrc + d0);
        *reinterpret_cast<__nv_bfloat162*>(v_cache + kv_off + d1) =
            *reinterpret_cast<const __nv_bfloat162*>(vsrc + d1);
    }
}

// DSpark Non-Causal Block Attention (block_size = 8, window_anchor_at_start = true).
// All 8 block tokens attend symmetrically to [k_start, frontier + block_size),
// where k_start = (window_size > 0) ? max(0, frontier - window_size) : 0.
// Grid: (n_q, block_size, 1), Block: (32, 1, 1)
KERNEL inkling2_dspark_noncausal_attn_kernel(
    const __nv_bfloat16* __restrict__ q_blk,   // [block_size, n_q, 128]
    const __nv_bfloat16* __restrict__ k_cache, // [cap, n_kv, 128]
    const __nv_bfloat16* __restrict__ v_cache, // [cap, n_kv, 128]
    __nv_bfloat16* __restrict__ out,           // [block_size, n_q, 128]
    int block_size,
    int frontier,
    int n_q,
    int n_kv,
    int window_size, // 1024 for local layers [0, 2], 0 for global layer [1]
    int ring_cap     // 1032 for local, 0 for global
) {
    int qh = blockIdx.x;
    int col = blockIdx.y;
    if (qh >= n_q || col >= block_size) return;
    int lane = threadIdx.x;
    int d = lane * 4;
    int kh = qh / (n_q / n_kv);

    const __nv_bfloat16* qp = q_blk + ((size_t)col * n_q + qh) * 128 + d;
    float q0 = bf16_to_f32(qp[0]);
    float q1 = bf16_to_f32(qp[1]);
    float q2 = bf16_to_f32(qp[2]);
    float q3 = bf16_to_f32(qp[3]);

    int k_start = (window_size > 0) ? max(0, frontier - window_size) : 0;
    int k_end = frontier + block_size;

    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float mv = -INFINITY, lv = 0.0f;

    for (int kpos = k_start; kpos < k_end; ++kpos) {
        int slot = (ring_cap > 0) ? (kpos % ring_cap) : kpos;
        size_t off = ((size_t)slot * n_kv + kh) * 128 + d;
        float dot = q0 * bf16_to_f32(k_cache[off + 0])
                  + q1 * bf16_to_f32(k_cache[off + 1])
                  + q2 * bf16_to_f32(k_cache[off + 2])
                  + q3 * bf16_to_f32(k_cache[off + 3]);
        float s = warp_sum(dot) * kAttnScale;
        float nm = fmaxf(mv, s);
        float corr = expf(mv - nm);
        float p = expf(s - nm);
        o0 = fmaf(p, bf16_to_f32(v_cache[off + 0]), o0 * corr);
        o1 = fmaf(p, bf16_to_f32(v_cache[off + 1]), o1 * corr);
        o2 = fmaf(p, bf16_to_f32(v_cache[off + 2]), o2 * corr);
        o3 = fmaf(p, bf16_to_f32(v_cache[off + 3]), o3 * corr);
        lv = lv * corr + p;
        mv = nm;
    }

    float inv_l = (lv > 0.0f) ? (1.0f / lv) : 0.0f;
    __nv_bfloat16* op = out + ((size_t)col * n_q + qh) * 128 + d;
    op[0] = f32_to_bf16(o0 * inv_l);
    op[1] = f32_to_bf16(o1 * inv_l);
    op[2] = f32_to_bf16(o2 * inv_l);
    op[3] = f32_to_bf16(o3 * inv_l);
}

// DSpark plain SwiGLU (split halves: [gate(F), up(F)]) -> BF16 [rows, F].
// Grid: (ceil_div(rows * F, 256), 1, 1), Block: (256, 1, 1)
KERNEL inkling2_dspark_swiglu_kernel(
    const __nv_bfloat16* __restrict__ gate_up, // [rows, 2*F]
    __nv_bfloat16* __restrict__ out,           // [rows, F]
    int rows,
    int F
) {
    size_t idx = (size_t)blockIdx.x * 256 + threadIdx.x;
    size_t total = (size_t)rows * F;
    if (idx >= total) return;
    int r = (int)(idx / F);
    int c = (int)(idx % F);
    float g = bf16_to_f32(gate_up[(size_t)r * (2 * F) + c]);
    float u = bf16_to_f32(gate_up[(size_t)r * (2 * F) + F + c]);
    float silu = g / (1.0f + expf(-g));
    out[idx] = f32_to_bf16(silu * u);
}

// DSpark BF16 residual add in-place: dst[i] = bf16(dst[i] + src[i]).
KERNEL inkling2_add_bf16_inplace_kernel(
    __nv_bfloat16* __restrict__ dst,
    const __nv_bfloat16* __restrict__ src,
    int n
) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;
    dst[i] = f32_to_bf16(bf16_to_f32(dst[i]) + bf16_to_f32(src[i]));
}

// DSpark Markov RNN input concat: [state(R), markov_w1[prev](R), hidden(H), f_rnn(H)] -> [2*R + 2*H] BF16.
// Grid: (ceil_div(2*R + 2*H, 256), 1, 1), Block: (256, 1, 1)
KERNEL inkling2_dspark_rnn_inputs_kernel(
    const __nv_bfloat16* __restrict__ state,     // [R]
    const __nv_bfloat16* __restrict__ markov_w1, // [vocab, R]
    const __nv_bfloat16* __restrict__ hidden,    // [H]
    const __nv_bfloat16* __restrict__ f_rnn,     // [H]
    __nv_bfloat16* __restrict__ out,             // [2*R + 2*H]
    uint32_t prev_token,
    int R,
    int H
) {
    int col = blockIdx.x * 256 + threadIdx.x;
    int total = 2 * R + 2 * H;
    if (col >= total) return;
    if (col < R) {
        out[col] = state[col];
    } else if (col < 2 * R) {
        out[col] = markov_w1[(size_t)prev_token * R + (col - R)];
    } else if (col < 2 * R + H) {
        out[col] = hidden[col - 2 * R];
    } else {
        out[col] = f_rnn[col - 2 * R - H];
    }
}

// DSpark Markov RNN bias add + gates (exact BF16 intermediate rounding from dspark_kernels.py).
// proj_out [3*R] BF16 (from linear(inputs, rnn_proj.weight)), rnn_bias [3*R] BF16.
// Grid: (1, 1, 1), Block: (256, 1, 1) (R = 256)
KERNEL inkling2_dspark_rnn_gates_kernel(
    const __nv_bfloat16* __restrict__ proj_out, // [3*R]
    const __nv_bfloat16* __restrict__ rnn_bias, // [3*R]
    const __nv_bfloat16* __restrict__ state_in, // [R]
    __nv_bfloat16* __restrict__ state_out,      // [R]
    __nv_bfloat16* __restrict__ latent_out,     // [R]
    int R
) {
    int col = threadIdx.x;
    if (col >= R) return;
    float g_raw = bf16_to_f32(f32_to_bf16(bf16_to_f32(proj_out[col]) + bf16_to_f32(rnn_bias[col])));
    float c_raw = bf16_to_f32(f32_to_bf16(bf16_to_f32(proj_out[R + col]) + bf16_to_f32(rnn_bias[R + col])));
    float o_raw = bf16_to_f32(f32_to_bf16(bf16_to_f32(proj_out[2 * R + col]) + bf16_to_f32(rnn_bias[2 * R + col])));
    float st = bf16_to_f32(state_in[col]);

    float gate = bf16_to_f32(f32_to_bf16(__fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-g_raw)))));
    float kept = bf16_to_f32(f32_to_bf16(gate * st));
    float one_m_g = bf16_to_f32(f32_to_bf16(1.0f - gate));
    float cand = bf16_to_f32(f32_to_bf16(tanhf(c_raw)));
    float blend = bf16_to_f32(f32_to_bf16(one_m_g * cand));

    state_out[col] = f32_to_bf16(kept + blend);
    latent_out[col] = f32_to_bf16(tanhf(o_raw));
}

// Add fold_bias [vocab] BF16 to folded Markov logits [vocab] BF16 in-place.
KERNEL inkling2_add_bias_bf16_kernel(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ bias,
    int n
) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;
    x[i] = f32_to_bf16(bf16_to_f32(x[i]) + bf16_to_f32(bias[i]));
}

// Batched row-wise FP32 argmax (tie-breaks strictly toward lowest token ID).
// Grid: (rows, 1, 1), Block: (256, 1, 1)
KERNEL inkling2_argmax_rows_f32_kernel(
    const float* __restrict__ logits,
    uint32_t* __restrict__ out_ids,
    int rows,
    int vocab
) {
    int row = blockIdx.x;
    if (row >= rows) return;
    const float* lr = logits + (size_t)row * vocab;

    float best_v = -INFINITY;
    uint32_t best_i = 0u;
    for (int i = threadIdx.x; i < vocab; i += 256) {
        float v = lr[i];
        if (v > best_v || (v == best_v && (uint32_t)i < best_i)) {
            best_v = v;
            best_i = (uint32_t)i;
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

    __shared__ float s_v[8];
    __shared__ uint32_t s_i[8];
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    if (lane == 0) {
        s_v[wid] = best_v;
        s_i[wid] = best_i;
    }
    __syncthreads();

    if (wid == 0) {
        float v = (lane < 8) ? s_v[lane] : -INFINITY;
        uint32_t id = (lane < 8) ? s_i[lane] : 0xffffffffu;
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
// 13. LookAtMyQuant (`lamq_trellis` v4) Helper Kernels
// ============================================================================

// Split-halves Capped SwiGLU * gamma -> BF16 for LAMQ `gu` (`[gate(0..F), up(F..2*F)]`).
// Grid: (ceil_div(routes * F, 256), 1, 1), Block: (256, 1, 1)
KERNEL inkling2_capped_swiglu_split_bf16_kernel(
    const __nv_bfloat16* __restrict__ w13_out, // [routes, 2*F] ([gate(F), up(F)])
    const float* __restrict__ gammas,
    const int32_t* __restrict__ route_indices, // optional
    __nv_bfloat16* __restrict__ out_bf16,      // [routes, F]
    int routes,
    int F,
    float gate_cap,
    float up_cap
) {
    size_t idx = (size_t)blockIdx.x * 256 + threadIdx.x;
    size_t total = (size_t)routes * F;
    if (idx >= total) return;
    int r = (int)(idx / F);
    int col = (int)(idx % F);
    const __nv_bfloat16* row = w13_out + (size_t)r * (2 * F);
    float g = bf16_to_f32(row[col]);
    float u = bf16_to_f32(row[F + col]);
    int orig_r = (route_indices != nullptr) ? route_indices[r] : r;
    out_bf16[idx] = f32_to_bf16(capped_swiglu_dev(g, u, gammas[orig_r], gate_cap, up_cap));
}

// Copy contiguous [rows, cols] BF16 into strided dst[row * dst_stride + dst_col_off + col].
// Grid: (ceil_div(rows * cols, 256), 1, 1), Block: (256, 1, 1)
KERNEL inkling2_copy_strided_bf16_kernel(
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    int rows,
    int cols,
    int dst_stride,
    int dst_col_off
) {
    size_t idx = (size_t)blockIdx.x * 256 + threadIdx.x;
    size_t total = (size_t)rows * cols;
    if (idx >= total) return;
    int r = (int)(idx / cols);
    int c = (int)(idx % cols);
    dst[(size_t)r * dst_stride + dst_col_off + c] = src[idx];
}

// Gather indexed rows: dst[i, c] = src[row_ids[i], c].
// Grid: (ceil_div(num_rows * dim, 256), 1, 1), Block: (256, 1, 1)
KERNEL inkling2_gather_rows_bf16_kernel(
    const __nv_bfloat16* __restrict__ src,
    const int32_t* __restrict__ row_ids,
    __nv_bfloat16* __restrict__ dst,
    int num_rows,
    int dim
) {
    size_t idx = (size_t)blockIdx.x * 256 + threadIdx.x;
    size_t total = (size_t)num_rows * dim;
    if (idx >= total) return;
    int r = (int)(idx / dim);
    int c = (int)(idx % dim);
    int srow = row_ids[r];
    dst[idx] = src[(size_t)srow * dim + c];
}

// Scatter indexed rows: dst[row_ids[i], c] = src[i, c].
// Grid: (ceil_div(num_rows * dim, 256), 1, 1), Block: (256, 1, 1)
KERNEL inkling2_scatter_rows_bf16_kernel(
    const __nv_bfloat16* __restrict__ src,
    const int32_t* __restrict__ row_ids,
    __nv_bfloat16* __restrict__ dst,
    int num_rows,
    int dim
) {
    size_t idx = (size_t)blockIdx.x * 256 + threadIdx.x;
    size_t total = (size_t)num_rows * dim;
    if (idx >= total) return;
    int r = (int)(idx / dim);
    int c = (int)(idx % dim);
    int drow = row_ids[r];
    dst[(size_t)drow * dim + c] = src[idx];
}

// Scatter bucketed LAMQ head outputs [rows, bucket_rows] BF16 by vocab permutation `order[j]`:
//   mode == 0: dst_f32[row * vocab + order[j]] = bf16_to_f32(src[row * bucket_rows + j])
//   mode == 1: dst_bf16[row * vocab + order[j]] = src[row * bucket_rows + j]
//   mode == 2: dst_bf16[order[j] * total_cols + (col_off + row)] = src[row * bucket_rows + j] (DSpark fold)
// Grid: (ceil_div(bucket_rows, 256), rows, 1), Block: (256, 1, 1)
KERNEL inkling2_scatter_vocab_cols_kernel(
    const __nv_bfloat16* __restrict__ src_bf16,
    const int32_t* __restrict__ order,
    float* __restrict__ dst_f32,
    __nv_bfloat16* __restrict__ dst_bf16,
    int rows,
    int bucket_rows,
    int vocab,
    int total_cols,
    int col_off,
    int mode
) {
    int j = blockIdx.x * 256 + threadIdx.x;
    int r = blockIdx.y;
    if (j >= bucket_rows || r >= rows) return;
    int vid = order[j];
    if (vid < 0 || vid >= vocab) return;
    __nv_bfloat16 v = src_bf16[(size_t)r * bucket_rows + j];
    if (mode == 0) {
        dst_f32[(size_t)r * vocab + vid] = bf16_to_f32(v);
    } else if (mode == 1) {
        dst_bf16[(size_t)r * vocab + vid] = v;
    } else {
        dst_bf16[(size_t)vid * total_cols + (col_off + r)] = v;
    }
}

// GPU-direct tile builder for M=1 VRAM-pinned Native MoE (eliminates CPU-GPU sync!).
// Grid: (1, 1, 1), Block: (32, 1, 1)
KERNEL inkling2_build_vram_tiles_m1_kernel(
    const int32_t* __restrict__ expert_ids, // [top_k]
    MoeTile* __restrict__ tiles,            // [top_k]
    int32_t* __restrict__ w13_src,          // [top_k]
    int32_t* __restrict__ w13_dst,          // [top_k]
    int32_t* __restrict__ w2_rows,          // [top_k]
    int top_k
) {
    int k = threadIdx.x;
    if (k >= top_k) return;
    tiles[k].expert_slot = expert_ids[k];
    tiles[k].tile_start = k;
    tiles[k].tile_len = 1;
    w13_src[k] = 0;
    w13_dst[k] = k;
    w2_rows[k] = k;
}

// Per-format descriptor slot (indexed by LAMQ fmt_id 0..13) for GPU-direct MoE dispatch.
struct LamqFmtSlot {
    uint64_t codes_base;
    uint64_t scales_base;
    uint64_t lut_ptr;
    uint64_t outer_ptr;
    uint64_t codes_stride;
    uint64_t scales_stride;
    int32_t wpr;
    int32_t period_len;
    int32_t bits_per_period;
    uint32_t period_offs;
};

DEV float lamq_f16_to_f32(uint16_t bits) {
    return __half2float(__ushort_as_half(bits));
}

DEV float lamq_fp8_e4m3_to_f32(uint8_t s) {
    if ((s & 0x7fu) == 0x7fu) return 0.0f;
    __nv_fp8_e4m3 f;
    f.__x = s;
    return float(f);
}

// GPU-direct batched LAMQ MoE GEMV for ALL active routes in ONE kernel launch (ZERO CPU sync!).
// - 8 warps (256 threads) x 2 FUSED rows/warp = 16 output rows/CTA!
// - 256 threads load the 8 KiB LUT in 2 x uint4/thread and keep 8 warps hiding GDDR7 latency!
// Grid: (ceil_div(M_out, 16), routes, 1), Block: (256, 1, 1)
KERNEL inkling2_lamq_moe_direct_gemv_kernel(
    const __nv_bfloat16* __restrict__ x_unrot, // [R_x, N]
    const __nv_bfloat16* __restrict__ x_rot,   // [R_x, N]
    const int32_t* __restrict__ expert_ids,    // [routes]
    const int16_t* __restrict__ exp_map,       // [128, 2] -> (fid, loc)
    const LamqFmtSlot* __restrict__ table,     // [14]
    __nv_bfloat16* __restrict__ y_rot,         // [routes, M_out]
    __nv_bfloat16* __restrict__ y_final,       // [routes, M_out]
    int routes,
    int src_div, // 8 for gu (r / 8), 1 for dn (r)
    int M_out,
    int N
) {
    int r = blockIdx.y;
    if (r >= routes) return;
    int eid = expert_ids[r];
    int fid = (int)exp_map[eid * 2];
    int loc = (int)exp_map[eid * 2 + 1];
    LamqFmtSlot slot = table[fid];

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int m0 = blockIdx.x * 16 + wid * 2;
    int x_row = (src_div > 1) ? (r / src_div) : r;

    if (fid == 7) {
        if (m0 >= M_out) return;
        const __nv_bfloat16* xr = x_unrot + (size_t)x_row * N;
        const uint8_t* e_codes = reinterpret_cast<const uint8_t*>(slot.codes_base + (size_t)loc * slot.codes_stride);
        const uint8_t* e_scales = reinterpret_cast<const uint8_t*>(slot.scales_base + (size_t)loc * slot.scales_stride);
        float outer = reinterpret_cast<const float*>(slot.outer_ptr)[loc];
        int n_groups = N >> 4;
#pragma unroll
        for (int ri = 0; ri < 2; ++ri) {
            int m = m0 + ri;
            if (m >= M_out) break;
            const uint8_t* cr = e_codes + (size_t)m * (N >> 1);
            const uint8_t* sr = e_scales + (size_t)m * n_groups;
            float acc = 0.0f;
            for (int grp = lane; grp < n_groups; grp += 32) {
                float sc = lamq_fp8_e4m3_to_f32(sr[grp]);
                uint2 c8 = *reinterpret_cast<const uint2*>(cr + grp * 8);
                const __nv_bfloat162* xp2 = reinterpret_cast<const __nv_bfloat162*>(xr + grp * 16);
                float sub = 0.0f;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 xf = __bfloat1622float2(xp2[j]);
                    float2 wf = e2m1x2_to_f32((uint8_t)(c8.x >> (8 * j)));
                    sub = fmaf(xf.x, wf.x, fmaf(xf.y, wf.y, sub));
                }
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 xf = __bfloat1622float2(xp2[4 + j]);
                    float2 wf = e2m1x2_to_f32((uint8_t)(c8.y >> (8 * j)));
                    sub = fmaf(xf.x, wf.x, fmaf(xf.y, wf.y, sub));
                }
                acc = fmaf(sub, sc, acc);
            }
            acc = warp_sum(acc) * outer;
            if (lane == 0) y_final[(size_t)r * M_out + m] = f32_to_bf16(acc);
        }
        return;
    }

    // RTR format: load 8 KiB FP16 LUT via 2 x uint4/thread!
    __shared__ __half s_lut[4096];
    const uint4* lsrc = reinterpret_cast<const uint4*>(slot.lut_ptr);
    uint4* ldst = reinterpret_cast<uint4*>(s_lut);
    ldst[threadIdx.x +   0] = lsrc[threadIdx.x +   0];
    ldst[threadIdx.x + 256] = lsrc[threadIdx.x + 256];
    __syncthreads();

    if (m0 >= M_out) return;
    bool has_m1 = (m0 + 1 < M_out);
    const __nv_bfloat16* xr = x_rot + (size_t)x_row * N;
    const uint32_t* e_codes = reinterpret_cast<const uint32_t*>(slot.codes_base + (size_t)loc * slot.codes_stride);
    const uint16_t* e_scales = reinterpret_cast<const uint16_t*>(slot.scales_base + (size_t)loc * slot.scales_stride);

    int WPR = slot.wpr;
    int P = slot.period_len;
    int S = slot.bits_per_period;
    uint32_t poffs = slot.period_offs;
    int p_shift = (P == 1) ? 0 : ((P == 2) ? 1 : 2);
    int p_mask = P - 1;
    int n_periods = N >> p_shift;
    int total_bits = n_periods * S;
    int rem_bits = total_bits & 31;
    uint32_t tail_mask = (rem_bits == 0) ? 0xffffffffu : ((1u << rem_bits) - 1u);

    const uint32_t* cw0 = e_codes + (size_t)m0 * WPR;
    const uint32_t* cw1 = has_m1 ? (cw0 + WPR) : cw0;
    float r0 = 0.0f, r1 = 0.0f;

    for (int c = lane; c < N; c += 32) {
        int p = c >> p_shift;
        int rr = c & p_mask;
        int roff = (P == 1) ? 0 : (int)((poffs >> (rr << 3)) & 0xffu);
        int bp = (n_periods - 1 - p) * S + roff;
        int wi = bp >> 5;
        int off = bp & 31;
        float xv = bf16_to_f32(xr[c]);
        bool last0 = (wi == WPR - 1);
        bool last1 = (wi + 1 == WPR - 1);
        bool has_hi = (wi + 1 < WPR);

        uint32_t a0 = cw0[wi], a1 = has_hi ? cw0[wi + 1] : 0u;
        if (last0) a0 &= tail_mask;
        if (last1) a1 &= tail_mask;
        r0 = fmaf(xv, __half2float(s_lut[__funnelshift_r(a0, a1, off) & 0xfffu]), r0);

        if (has_m1) {
            uint32_t b0 = cw1[wi], b1 = has_hi ? cw1[wi + 1] : 0u;
            if (last0) b0 &= tail_mask;
            if (last1) b1 &= tail_mask;
            r1 = fmaf(xv, __half2float(s_lut[__funnelshift_r(b0, b1, off) & 0xfffu]), r1);
        }
    }
    r0 = warp_sum(r0) * lamq_f16_to_f32(e_scales[m0]);
    if (lane == 0) y_rot[(size_t)r * M_out + m0] = f32_to_bf16(r0);
    if (has_m1) {
        r1 = warp_sum(r1) * lamq_f16_to_f32(e_scales[m0 + 1]);
        if (lane == 0) y_rot[(size_t)r * M_out + m0 + 1] = f32_to_bf16(r1);
    }
}

// Batched Kronecker RHT-out over all `routes` rows (skips rows where `exp_map[expert_ids[r]].fid == 7`!).
// Fixed Inkling-2 output dim N = a * b = 32 * 72 = 2304; int8_t s_paley (5 KiB) + warp-shuffle H_32!
// Grid: (routes, 1, 1), Block: (256, 1, 1), dynamic smem = 2 * a * b * 4.
KERNEL inkling2_lamq_rht_out_masked_kernel(
    const __nv_bfloat16* __restrict__ u_rot, // [routes, N]
    const int8_t* __restrict__ signs_out,    // [N]
    const int8_t* __restrict__ paley,        // [b, b]
    const int32_t* __restrict__ expert_ids,  // [routes]
    const int16_t* __restrict__ exp_map,     // [128, 2]
    __nv_bfloat16* __restrict__ y_final,     // [routes, N]
    int routes,
    int a,
    int b
) {
    int r = blockIdx.x;
    if (r >= routes) return;
    int eid = expert_ids[r];
    if (exp_map[eid * 2] == 7) return;

    extern __shared__ float smem[];
    __shared__ int8_t s_paley[72 * 72];
    int N = a * b;
    float* buf0 = smem;
    float* buf1 = smem + N;
    int tid = threadIdx.x;
    const __nv_bfloat16* ur = u_rot + (size_t)r * N;

    int bb = b * b;
    for (int idx = tid; idx < bb; idx += 256) {
        int c = idx / b;
        int k = idx - c * b;
        s_paley[idx] = paley[k * b + c];
    }
    for (int i = tid; i < N; i += 256) {
        buf0[i] = bf16_to_f32(ur[i]);
    }
    __syncthreads();

    for (int idx = tid; idx < N; idx += 256) {
        int row = idx / b;
        int c = idx - row * b;
        const float* xrow = buf0 + row * b;
        const int8_t* prow = s_paley + c * b;
        float acc = 0.0f;
        int k = 0;
        for (; k + 3 < b; k += 4) {
            acc = fmaf(xrow[k + 0], (float)prow[k + 0], acc);
            acc = fmaf(xrow[k + 1], (float)prow[k + 1], acc);
            acc = fmaf(xrow[k + 2], (float)prow[k + 2], acc);
            acc = fmaf(xrow[k + 3], (float)prow[k + 3], acc);
        }
        for (; k < b; ++k) {
            acc = fmaf(xrow[k], (float)prow[k], acc);
        }
        buf1[idx] = acc;
    }
    __syncthreads();

    float inv_sqrt = rsqrtf((float)N);
    __nv_bfloat16* orow = y_final + (size_t)r * N;

    int wid = tid >> 5;
    int lane = tid & 31;
    for (int c = wid; c < b; c += 8) {
        int idx = lane * b + c;
        float v = buf1[idx];
#pragma unroll
        for (int mask = 1; mask < 32; mask <<= 1) {
            float other = __shfl_xor_sync(0xffffffffu, v, mask);
            v = (lane & mask) ? (other - v) : (v + other);
        }
        orow[idx] = f32_to_bf16(v * inv_sqrt * (float)signs_out[idx]);
    }
}

// Batched 5-CTA parallel input Kronecker RHT (N = 2304 = 32 x 72) for (q, r, gate, k, v)!
// Replaces 5 serial 1-CTA launches with ONE 5-SM parallel launch!
// Grid: (5, 1, 1), Block: (256, 1, 1), dynamic smem = 2 * 2304 * 4 = 18,432 B.
KERNEL inkling2_lamq_rht_in_batch5_kernel(
    const __nv_bfloat16* __restrict__ x_q,
    const __nv_bfloat16* __restrict__ x_k,
    const __nv_bfloat16* __restrict__ x_v,
    const int8_t* __restrict__ s0,
    const int8_t* __restrict__ s1,
    const int8_t* __restrict__ s2,
    const int8_t* __restrict__ s3,
    const int8_t* __restrict__ s4,
    const int8_t* __restrict__ paley72,
    __nv_bfloat16* __restrict__ out_5x2304 // [5, 2304] BF16
) {
    int slot = blockIdx.x;
    const __nv_bfloat16* xr = (slot < 3) ? x_q : ((slot == 3) ? x_k : x_v);
    const int8_t* signs = (slot == 0) ? s0 : ((slot == 1) ? s1 : ((slot == 2) ? s2 : ((slot == 3) ? s3 : s4)));

    extern __shared__ float smem[];
    __shared__ int8_t s_paley[72 * 72];
    const int N = 2304;
    const int b = 72;
    float* buf0 = smem;
    float* buf1 = smem + N;
    int tid = threadIdx.x;

    for (int idx = tid; idx < 72 * 72; idx += 256) {
        s_paley[idx] = paley72[idx];
    }
    for (int i = tid; i < N; i += 256) {
        buf0[i] = bf16_to_f32(xr[i]) * (float)signs[i];
    }
    __syncthreads();

    for (int idx = tid; idx < N; idx += 256) {
        int row = idx / b;
        int c = idx - row * b;
        const float* xrow = buf0 + row * b;
        const int8_t* prow = s_paley + c * b;
        float acc = 0.0f;
        for (int k = 0; k < 72; k += 4) {
            acc = fmaf(xrow[k + 0], (float)prow[k + 0], acc);
            acc = fmaf(xrow[k + 1], (float)prow[k + 1], acc);
            acc = fmaf(xrow[k + 2], (float)prow[k + 2], acc);
            acc = fmaf(xrow[k + 3], (float)prow[k + 3], acc);
        }
        buf1[idx] = acc;
    }
    __syncthreads();

    float inv_sqrt = rsqrtf((float)N);
    __nv_bfloat16* orow = out_5x2304 + (size_t)slot * N;
    int wid = tid >> 5;
    int lane = tid & 31;
    for (int c = wid; c < b; c += 8) {
        int idx = lane * b + c;
        float v = buf1[idx];
#pragma unroll
        for (int mask = 1; mask < 32; mask <<= 1) {
            float other = __shfl_xor_sync(0xffffffffu, v, mask);
            v = (lane & mask) ? (other - v) : (v + other);
        }
        orow[idx] = f32_to_bf16(v * inv_sqrt);
    }
}




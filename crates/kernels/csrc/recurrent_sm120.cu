// Shared Blackwell sm_120a Recurrent & State-Space Kernels:
//   - Qwen4-35B-A3B: Gated DeltaNet (32v/16k, D=128, sigmoid gate), 4-stream Hyper-Connections, PLE dilated conv
//   - Nemotron-3.5-Super-VL: Mamba-2 SSD (128 heads, P=64, N=128, G=8, grouped norm_before_gate=False), ReLU^2
//   - Inkling-2-Mini: 4-tap static/dynamic sconv, Block Attention Residual, Capped Interleaved SwiGLU
// Compiled with: nvcc -O3 -arch=sm_120a -cubin (strictly NO --use_fast_math).

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>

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

static __device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

static __device__ __forceinline__ float softplus_f32(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

// ============================================================================
// 1. Qwen4 Gated DeltaNet (GDN): Conv1d+SiLU, Delta Recurrence, Sigmoid Gated RMSNorm
// ============================================================================

// Causal depthwise Conv1d (K=4, no bias) + SiLU for Qwen4 GDN (D=8192).
// conv_state: [3, D] BF16 (oldest to newest [t-3, t-2, t-1]), updated in-place.
// Grid: (ceil_div(D, 256), 1, 1), Block: (256, 1, 1)
extern "C" __global__ void qwen4_gdn_conv1d_silu_kernel(
    const __nv_bfloat16* __restrict__ x,          // [T, D]
    const __nv_bfloat16* __restrict__ weight,     // [D, 4]
    __nv_bfloat16* __restrict__ conv_state,       // [3, D]
    __nv_bfloat16* __restrict__ out,              // [T, D]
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

    for (int t = 0; t < T; ++t) {
        float cur = bf16_to_f32(x[(size_t)t * D + c]);
        float acc = fmaf(w0, s0, fmaf(w1, s1, fmaf(w2, s2, w3 * cur)));
        out[(size_t)t * D + c] = f32_to_bf16(silu_f32(acc));
        s0 = s1;
        s1 = s2;
        s2 = cur;
    }
    conv_state[(size_t)0 * D + c] = f32_to_bf16(s0);
    conv_state[(size_t)1 * D + c] = f32_to_bf16(s1);
    conv_state[(size_t)2 * D + c] = f32_to_bf16(s2);
}

// Qwen4 Gated DeltaNet recurrent step/sequence (Hv=32, Hk=16, Dk=128, Dv=128, state FP32 [32, 128, 128]).
// Each CTA owns 1 value head hv (0..31); 128 threads = 1 thread per value dim j (0..127),
// holding the 128-element column S[0..127, j] or looping across rows in registers/smem.
// To keep STACK:0 and high bandwidth on 672 GB/s GDDR7:
// 1 CTA per value head, 128 threads; each thread owns 1 row i (0..127) of S^T -> i.e. 128 floats would spill,
// so instead launch Grid = (Hv=32, 4) -> 4 CTAs per head, each CTA owns 32 value dims j (128 threads = 4 warps,
// 1 warp owns 8 value dims, or 1 thread owns 1 value dim j in 0..31 and loops over 128 k-dims? No:
// S[hv, k_dim, v_dim] stored [32, 128, 128] FP32 -> 1 CTA per (hv, v_tile of 32), 128 threads (4 warps):
// thread owns (k_chunk, v_col) -> wait: 1 warp per v_col -> 4 v_cols/CTA, 32 lanes x 4 k_elems = 128 k_elems in 4 regs!).
// Count registers: S_reg[4] + q[4] + k[4] = 12 regs -> ZERO SPILLS, 100% coalesced, runs across 32*32=1024 CTAs!!
//
// Grid: (Hv, Dv / 4, 1) = (32, 32, 1) -> 1024 CTAs! Block: (128, 1, 1) (4 warps, 1 warp per v-dim!).
extern "C" __global__ void qwen4_gdn_recurrence_kernel(
    const __nv_bfloat16* __restrict__ qkv,     // [T, 8192] = [Q(2048), K(2048), V(4096)]
    const __nv_bfloat16* __restrict__ a_in,    // [T, 32]
    const __nv_bfloat16* __restrict__ b_in,    // [T, 32]
    const __nv_bfloat16* __restrict__ A_log,   // [32]
    const __nv_bfloat16* __restrict__ dt_bias, // [32]
    float* __restrict__ state,                 // [32, 128(v), 128(k)] FP32 (v-major for coalesced 1-warp-per-v!)
    __nv_bfloat16* __restrict__ out,           // [T, 32, 128]
    int T
) {
    int hv = blockIdx.x;
    int v_base = blockIdx.y * 4;
    int wid = threadIdx.x >> 5;  // 0..3
    int lane = threadIdx.x & 31; // 0..31 -> k_dims: lane*4 .. lane*4+3
    int v_dim = v_base + wid;
    int hk = hv >> 1;            // 2:1 GVA

    float* s_row = state + ((size_t)hv * 128 + v_dim) * 128 + lane * 4;
    float s0 = s_row[0], s1 = s_row[1], s2 = s_row[2], s3 = s_row[3];

    float neg_exp_A = -expf(bf16_to_f32(A_log[hv]));
    float dt_b = bf16_to_f32(dt_bias[hv]);
    const float q_scale = 0.08838834764831845f; // 1 / sqrt(128)

    for (int t = 0; t < T; ++t) {
        const __nv_bfloat16* row = qkv + (size_t)t * 8192;
        const __nv_bfloat16* qp = row + hk * 128 + lane * 4;
        const __nv_bfloat16* kp = row + 2048 + hk * 128 + lane * 4;

        float2 qa = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(qp));
        float2 qb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(qp + 2));
        float2 ka = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(kp));
        float2 kb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(kp + 2));

        float q_sq = warp_sum_f32(qa.x * qa.x + qa.y * qa.y + qb.x * qb.x + qb.y * qb.y);
        float k_sq = warp_sum_f32(ka.x * ka.x + ka.y * ka.y + kb.x * kb.x + kb.y * kb.y);
        float q_inv = rsqrtf(q_sq + 1e-6f) * q_scale;
        float k_inv = rsqrtf(k_sq + 1e-6f);
        float q0 = qa.x * q_inv, q1 = qa.y * q_inv, q2 = qb.x * q_inv, q3 = qb.y * q_inv;
        float k0 = ka.x * k_inv, k1 = ka.y * k_inv, k2 = kb.x * k_inv, k3 = kb.y * k_inv;

        float g = neg_exp_A * softplus_f32(bf16_to_f32(a_in[(size_t)t * 32 + hv]) + dt_b);
        float decay = expf(g);
        float beta = bf16_to_f32(f32_to_bf16(1.0f / (1.0f + expf(-bf16_to_f32(b_in[(size_t)t * 32 + hv])))));
        float v_val = bf16_to_f32(row[4096 + hv * 128 + v_dim]);

        s0 *= decay; s1 *= decay; s2 *= decay; s3 *= decay;
        float pred = warp_sum_f32(s0 * k0 + s1 * k1 + s2 * k2 + s3 * k3);
        float delta = beta * (v_val - pred);
        s0 = fmaf(k0, delta, s0);
        s1 = fmaf(k1, delta, s1);
        s2 = fmaf(k2, delta, s2);
        s3 = fmaf(k3, delta, s3);

        float o_val = warp_sum_f32(s0 * q0 + s1 * q1 + s2 * q2 + s3 * q3);
        if (lane == 0) {
            out[((size_t)t * 32 + hv) * 128 + v_dim] = f32_to_bf16(o_val);
        }
    }
    s_row[0] = s0; s_row[1] = s1; s_row[2] = s2; s_row[3] = s3;
}

// Qwen4 Sigmoid-Gated RMSNorm (direct weight w, NOT 1+w, head_dim=128).
// Grid: (32, T, 1), Block: (32, 1, 1)
extern "C" __global__ void qwen4_gdn_sigmoid_norm_kernel(
    const __nv_bfloat16* __restrict__ o, // [T, 32, 128]
    const __nv_bfloat16* __restrict__ z, // [T, 32, 128]
    const __nv_bfloat16* __restrict__ w, // [128]
    __nv_bfloat16* __restrict__ out,     // [T, 32, 128]
    int T,
    float eps
) {
    int h = blockIdx.x;
    int t = blockIdx.y;
    int lane = threadIdx.x;
    size_t off = ((size_t)t * 32 + h) * 128 + lane * 4;
    float2 oa = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(o + off));
    float2 ob = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(o + off + 2));
    float sq = warp_sum_f32(oa.x * oa.x + oa.y * oa.y + ob.x * ob.x + ob.y * ob.y);
    float inv = rsqrtf(sq * (1.0f / 128.0f) + eps);

    float2 wa = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(w + lane * 4));
    float2 wb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(w + lane * 4 + 2));
    float2 za = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(z + off));
    float2 zb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(z + off + 2));

    float y0 = bf16_to_f32(f32_to_bf16(oa.x * inv)) * wa.x * (1.0f / (1.0f + expf(-za.x)));
    float y1 = bf16_to_f32(f32_to_bf16(oa.y * inv)) * wa.y * (1.0f / (1.0f + expf(-za.y)));
    float y2 = bf16_to_f32(f32_to_bf16(ob.x * inv)) * wb.x * (1.0f / (1.0f + expf(-zb.x)));
    float y3 = bf16_to_f32(f32_to_bf16(ob.y * inv)) * wb.y * (1.0f / (1.0f + expf(-zb.y)));

    *reinterpret_cast<__nv_bfloat162*>(out + off) = __floats2bfloat162_rn(y0, y1);
    *reinterpret_cast<__nv_bfloat162*>(out + off + 2) = __floats2bfloat162_rn(y2, y3);
}

// ============================================================================
// 2. Nemotron-3.5 Mamba-2 (H_m=128, P=64, N=128, G=8, conv_kernel=4 with bias)
// ============================================================================

// Causal depthwise Conv1d (K=4, WITH bias) + SiLU for Nemotron-3.5 Mamba-2 (conv_dim=10240).
extern "C" __global__ void mamba2_conv1d_silu_kernel(
    const __nv_bfloat16* __restrict__ in_proj,    // [T, 18560]; x_BC starts at offset 8192
    const __nv_bfloat16* __restrict__ weight,     // [10240, 4]
    const __nv_bfloat16* __restrict__ bias,       // [10240]
    __nv_bfloat16* __restrict__ conv_state,       // [3, 10240]
    __nv_bfloat16* __restrict__ xbc_out,          // [T, 10240]
    int T,
    int conv_dim,
    int in_proj_stride,
    int xbc_offset
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= conv_dim) return;
    float w0 = bf16_to_f32(weight[(size_t)c * 4 + 0]);
    float w1 = bf16_to_f32(weight[(size_t)c * 4 + 1]);
    float w2 = bf16_to_f32(weight[(size_t)c * 4 + 2]);
    float w3 = bf16_to_f32(weight[(size_t)c * 4 + 3]);
    float b = bf16_to_f32(bias[c]);

    float s0 = bf16_to_f32(conv_state[(size_t)0 * conv_dim + c]);
    float s1 = bf16_to_f32(conv_state[(size_t)1 * conv_dim + c]);
    float s2 = bf16_to_f32(conv_state[(size_t)2 * conv_dim + c]);

    for (int t = 0; t < T; ++t) {
        float cur = bf16_to_f32(in_proj[(size_t)t * in_proj_stride + xbc_offset + c]);
        float acc = fmaf(w0, s0, fmaf(w1, s1, fmaf(w2, s2, fmaf(w3, cur, b))));
        xbc_out[(size_t)t * conv_dim + c] = f32_to_bf16(silu_f32(acc));
        s0 = s1; s1 = s2; s2 = cur;
    }
    conv_state[(size_t)0 * conv_dim + c] = f32_to_bf16(s0);
    conv_state[(size_t)1 * conv_dim + c] = f32_to_bf16(s1);
    conv_state[(size_t)2 * conv_dim + c] = f32_to_bf16(s2);
}

// Nemotron-3.5 Mamba-2 selective state update (H_m=128, P=64, N=128, G=8 -> 16 heads/group).
// State layout: [128(h), 64(p), 128(n)] FP32.
// Grid: (128(h), 16(p/4), 1) = 2048 CTAs! Block: (128, 1, 1) (4 warps, 1 warp per p-row, 32 lanes x 4 n-elems).
// Zero spills, 100% coalesced FP32 state reads/writes!
extern "C" __global__ void mamba2_ssm_recurrence_kernel(
    const __nv_bfloat16* __restrict__ xbc,        // [T, 10240] = [x_ssm(8192), B(1024), C(1024)]
    const __nv_bfloat16* __restrict__ in_proj,    // [T, 18560]; dt_raw starts at 18432
    const __nv_bfloat16* __restrict__ A_log,      // [128]
    const __nv_bfloat16* __restrict__ D_skip,     // [128]
    const __nv_bfloat16* __restrict__ dt_bias,    // [128]
    float* __restrict__ state,                    // [128, 64, 128] FP32
    __nv_bfloat16* __restrict__ out,              // [T, 8192]
    int T
) {
    int h = blockIdx.x;
    int p_base = blockIdx.y * 4;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int p = p_base + wid;
    int g = h >> 4; // 16 heads per group (G=8)

    float* s_row = state + ((size_t)h * 64 + p) * 128 + lane * 4;
    float s0 = s_row[0], s1 = s_row[1], s2 = s_row[2], s3 = s_row[3];

    float A_val = -expf(bf16_to_f32(A_log[h]));
    float D_val = bf16_to_f32(D_skip[h]);
    float dt_b = bf16_to_f32(dt_bias[h]);

    for (int t = 0; t < T; ++t) {
        const __nv_bfloat16* xbc_t = xbc + (size_t)t * 10240;
        float dt = softplus_f32(bf16_to_f32(in_proj[(size_t)t * 18560 + 18432 + h]) + dt_b);
        float dA = expf(dt * A_val);
        float x_val = bf16_to_f32(xbc_t[h * 64 + p]);
        float dtx = dt * x_val;

        const __nv_bfloat16* Bp = xbc_t + 8192 + g * 128 + lane * 4;
        const __nv_bfloat16* Cp = xbc_t + 9216 + g * 128 + lane * 4;
        float2 Ba = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(Bp));
        float2 Bb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(Bp + 2));
        float2 Ca = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(Cp));
        float2 Cb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(Cp + 2));

        s0 = fmaf(dtx, Ba.x, s0 * dA);
        s1 = fmaf(dtx, Ba.y, s1 * dA);
        s2 = fmaf(dtx, Bb.x, s2 * dA);
        s3 = fmaf(dtx, Bb.y, s3 * dA);

        float y = warp_sum_f32(s0 * Ca.x + s1 * Ca.y + s2 * Cb.x + s3 * Cb.y);
        if (lane == 0) {
            out[(size_t)t * 8192 + h * 64 + p] = f32_to_bf16(y + D_val * x_val);
        }
    }
    s_row[0] = s0; s_row[1] = s1; s_row[2] = s2; s_row[3] = s3;
}

// Nemotron-3.5 Grouped Gated RMSNorm (`norm_before_gate = False`, 8 groups x 1024 ch, eps=1e-5).
// Grid: (8, T, 1), Block: (256, 1, 1)
extern "C" __global__ void mamba2_grouped_gated_rmsnorm_kernel(
    const __nv_bfloat16* __restrict__ y,       // [T, 8192]
    const __nv_bfloat16* __restrict__ in_proj, // [T, 18560]; z is at offset 0..8192
    const __nv_bfloat16* __restrict__ w,       // [8192]
    __nv_bfloat16* __restrict__ out,           // [T, 8192]
    int T,
    float eps
) {
    int grp = blockIdx.x; // 0..7
    int t = blockIdx.y;
    int tid = threadIdx.x; // 0..255 -> 4 elems/thread = 1024 ch/group!
    int base = grp * 1024 + tid * 4;
    const __nv_bfloat16* yp = y + (size_t)t * 8192 + base;
    const __nv_bfloat16* zp = in_proj + (size_t)t * 18560 + base;

    float2 ya = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(yp));
    float2 yb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(yp + 2));
    float2 za = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(zp));
    float2 zb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(zp + 2));

    float g0 = ya.x * silu_f32(za.x);
    float g1 = ya.y * silu_f32(za.y);
    float g2 = yb.x * silu_f32(zb.x);
    float g3 = yb.y * silu_f32(zb.y);

    float sq = warp_sum_f32(g0 * g0 + g1 * g1 + g2 * g2 + g3 * g3);
    __shared__ float smem[8];
    int wid = tid >> 5;
    int lane = tid & 31;
    if (lane == 0) smem[wid] = sq;
    __syncthreads();
    if (wid == 0) {
        float acc = (lane < 8) ? smem[lane] : 0.0f;
        acc = warp_sum_f32(acc);
        if (lane == 0) smem[0] = rsqrtf(acc * (1.0f / 1024.0f) + eps);
    }
    __syncthreads();
    float inv = smem[0];

    float2 wa = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(w + base));
    float2 wb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(w + base + 2));
    __nv_bfloat16* dp = out + (size_t)t * 8192 + base;
    *reinterpret_cast<__nv_bfloat162*>(dp) = __floats2bfloat162_rn(
        wa.x * bf16_to_f32(f32_to_bf16(g0 * inv)),
        wa.y * bf16_to_f32(f32_to_bf16(g1 * inv))
    );
    *reinterpret_cast<__nv_bfloat162*>(dp + 2) = __floats2bfloat162_rn(
        wb.x * bf16_to_f32(f32_to_bf16(g2 * inv)),
        wb.y * bf16_to_f32(f32_to_bf16(g3 * inv))
    );
}

// Nemotron-3.5 non-gated ReLU^2 activation in-place (BF16).
extern "C" __global__ void relu2_inplace_bf16_kernel(__nv_bfloat16* __restrict__ x, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float v = bf16_to_f32(x[idx]);
        float r = (v > 0.0f) ? (v * v) : 0.0f;
        x[idx] = f32_to_bf16(r);
    }
}

// ============================================================================
// 3. Inkling-2-Mini Primitives: Static/Dynamic sconv & Interleaved Capped SwiGLU
// ============================================================================

// Static 4-tap sconv with +x[t] residual skip and 1/sqrt(5) scale (chronological taps 0..3).
extern "C" __global__ void inkling2_sconv_static_kernel(
    const __nv_bfloat16* __restrict__ x,      // [T, C]
    const __nv_bfloat16* __restrict__ weight, // [C, 4]
    __nv_bfloat16* __restrict__ state,        // [3, C] (raw pre-conv inputs [t-3, t-2, t-1])
    __nv_bfloat16* __restrict__ out,          // [T, C]
    int T,
    int C
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const float inv_sqrt5 = 0.44721359549995793f;
    float w0 = bf16_to_f32(weight[(size_t)c * 4 + 0]);
    float w1 = bf16_to_f32(weight[(size_t)c * 4 + 1]);
    float w2 = bf16_to_f32(weight[(size_t)c * 4 + 2]);
    float w3 = bf16_to_f32(weight[(size_t)c * 4 + 3]);

    float s0 = bf16_to_f32(state[(size_t)0 * C + c]);
    float s1 = bf16_to_f32(state[(size_t)1 * C + c]);
    float s2 = bf16_to_f32(state[(size_t)2 * C + c]);

    for (int t = 0; t < T; ++t) {
        float cur = bf16_to_f32(x[(size_t)t * C + c]);
        float acc = cur + fmaf(w0, s0, fmaf(w1, s1, fmaf(w2, s2, w3 * cur)));
        out[(size_t)t * C + c] = f32_to_bf16(acc * inv_sqrt5);
        s0 = s1; s1 = s2; s2 = cur;
    }
    state[(size_t)0 * C + c] = f32_to_bf16(s0);
    state[(size_t)1 * C + c] = f32_to_bf16(s1);
    state[(size_t)2 * C + c] = f32_to_bf16(s2);
}

// Dynamic 4-tap sconv for Inkling-2 global layers (REVERSED lag taps 0->x[t]..3->x[t-3], 1/3 scale).
extern "C" __global__ void inkling2_sconv_dynamic_kernel(
    const __nv_bfloat16* __restrict__ x,        // [T, 1024] (8 heads x 128)
    const __nv_bfloat16* __restrict__ static_w, // [4, 1024]
    const __nv_bfloat16* __restrict__ dyn_w,    // [T, 8, 4]
    __nv_bfloat16* __restrict__ state,          // [3, 1024] ([t-3, t-2, t-1])
    __nv_bfloat16* __restrict__ out,            // [T, 1024]
    int T
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= 1024) return;
    int h = c >> 7; // 0..7
    const float inv3 = 0.3333333333333333f;
    float sw0 = bf16_to_f32(static_w[0 * 1024 + c]);
    float sw1 = bf16_to_f32(static_w[1 * 1024 + c]);
    float sw2 = bf16_to_f32(static_w[2 * 1024 + c]);
    float sw3 = bf16_to_f32(static_w[3 * 1024 + c]);

    float s0 = bf16_to_f32(state[0 * 1024 + c]); // t-3
    float s1 = bf16_to_f32(state[1 * 1024 + c]); // t-2
    float s2 = bf16_to_f32(state[2 * 1024 + c]); // t-1

    for (int t = 0; t < T; ++t) {
        float cur = bf16_to_f32(x[(size_t)t * 1024 + c]);
        const __nv_bfloat16* dw = dyn_w + ((size_t)t * 8 + h) * 4;
        float acc = cur
            + (sw0 + bf16_to_f32(dw[0])) * cur
            + (sw1 + bf16_to_f32(dw[1])) * s2
            + (sw2 + bf16_to_f32(dw[2])) * s1
            + (sw3 + bf16_to_f32(dw[3])) * s0;
        out[(size_t)t * 1024 + c] = f32_to_bf16(acc * inv3);
        s0 = s1; s1 = s2; s2 = cur;
    }
    state[0 * 1024 + c] = f32_to_bf16(s0);
    state[1 * 1024 + c] = f32_to_bf16(s1);
    state[2 * 1024 + c] = f32_to_bf16(s2);
}

// Inkling-2-Mini interleaved capped SwiGLU + pre-W2 route weight multiplication!
// w13_out: [rows, 2*I] interleaved [gate_0, up_0, gate_1, up_1, ...]
// out: [rows, I] = bf16((4*tanh(g/4)*sigmoid(g)) * (25*tanh(u/25)) * gamma[row])
extern "C" __global__ void inkling2_capped_swiglu_kernel(
    const __nv_bfloat16* __restrict__ w13_out,
    const float* __restrict__ gamma, // [rows]
    __nv_bfloat16* __restrict__ out,
    int rows,
    int I
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * I) return;
    int r = idx / I;
    int j = idx - r * I;
    float g = bf16_to_f32(w13_out[(size_t)r * (2 * I) + 2 * j]);
    float u = bf16_to_f32(w13_out[(size_t)r * (2 * I) + 2 * j + 1]);
    float g_act = (4.0f * tanhf(g * 0.25f)) * (1.0f / (1.0f + expf(-g)));
    float u_act = 25.0f * tanhf(u * 0.04f);
    out[idx] = f32_to_bf16(g_act * u_act * gamma[r]);
}

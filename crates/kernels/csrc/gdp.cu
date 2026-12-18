// Gated DeltaProduct linear attention kernels (SPEC §3.2).
#include "common.cuh"

__device__ __forceinline__ float softplus_dev(float x) {
    return x > 20.0f ? x : log1pf(expf(x));
}

// Each lane contributes four interleaved columns to a 128-element row.
__device__ __forceinline__ float gdp_row_dot(const float4 (&s)[8],
                                             const float4 (&x)[8]) {
    float a = 0, b = 0, c = 0, d = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        a = fmaf(s[i].x, x[i].x, a);
        b = fmaf(s[i].y, x[i].y, b);
        c = fmaf(s[i].z, x[i].z, c);
        d = fmaf(s[i].w, x[i].w, d);
    }
    float dot = (a + b) + (c + d);
    dot += __shfl_xor_sync(0xffffffffu, dot, 2);
    return dot + __shfl_xor_sync(0xffffffffu, dot, 1);
}

// ---------------------------------------------------------------------------
// Causal depthwise conv1d (k=4) + SiLU, plus conv state update and optional
// per-token state snapshots for MTP rollback.
// mixed_qkv [M, C] BF16, conv_w [C, 4] BF16, out [M, C] BF16,
// state [C, 3] F32 in/out, snapshots [M, C, 3] F32 (nullable, post-token state).
// ---------------------------------------------------------------------------
extern "C" __global__ void gdp_conv1d_silu_kernel(
    const uint16_t* __restrict__ mixed_qkv,
    const uint16_t* __restrict__ conv_w,
    uint16_t* __restrict__ out,
    float* __restrict__ state,
    float* __restrict__ snapshots,
    int M, int C) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const uint16_t* w = conv_w + (size_t)c * 4;
    float w0 = bf16_to_f32_dev(w[0]);
    float w1 = bf16_to_f32_dev(w[1]);
    float w2 = bf16_to_f32_dev(w[2]);
    float w3 = bf16_to_f32_dev(w[3]);
    float s0 = state[(size_t)c * 3 + 0];
    float s1 = state[(size_t)c * 3 + 1];
    float s2 = state[(size_t)c * 3 + 2];

    for (int t = 0; t < M; ++t) {
        float x = bf16_to_f32_dev(mixed_qkv[(size_t)t * C + c]);
        float y = s0 * w0;
        y = fmaf(s1, w1, y);
        y = fmaf(s2, w2, y);
        y = fmaf(x, w3, y);
        float z = y / (1.0f + expf(-y));
        out[(size_t)t * C + c] = f32_to_bf16_bits_dev(z);

        s0 = s1;
        s1 = s2;
        s2 = x;
        state[(size_t)c * 3 + 0] = s0;
        state[(size_t)c * 3 + 1] = s1;
        state[(size_t)c * 3 + 2] = s2;
        if (snapshots) {
            float* snap = snapshots + ((size_t)t * C + c) * 3;
            snap[0] = s0;
            snap[1] = s1;
            snap[2] = s2;
        }
    }
}

// Generic copy for MTP state snapshot/restore (F32 arrays).
extern "C" __global__ void gdp_state_copy_kernel(const float* __restrict__ src,
                                                 float* __restrict__ dst,
                                                 int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    for (; i < n; i += stride) dst[i] = src[i];
}

// ---------------------------------------------------------------------------
// GDP delta rule h3 + gate norm (SPEC §3.2).
// Fixed model dims: 24 heads, qk_dim=128, v_dim=64, 3 restarts.
// One block (256 threads) per head; loops tokens sequentially.
// ---------------------------------------------------------------------------
extern "C" __global__ void gdp_delta_h3_gate_norm_kernel(
    const uint16_t* __restrict__ q,         // [M, 24, 128] BF16
    const uint16_t* __restrict__ k,         // [M, 24, 3, 128] BF16
    const uint16_t* __restrict__ v,         // [M, 24, 3, 64] BF16
    const uint16_t* __restrict__ gate_raw,  // [M, 24, 64] BF16
    const float* __restrict__ decay,        // [M, 24] F32
    const float* __restrict__ beta,         // [M, 24, 3] F32
    const uint16_t* __restrict__ a_log,     // [24] BF16
    const uint16_t* __restrict__ dt_bias,   // [24] BF16
    const uint16_t* __restrict__ o_norm,    // [24, 64] BF16
    float* __restrict__ state,              // [24, 64, 128] F32
    float* __restrict__ snapshots,          // [M, 24, 64, 128] F32 (nullable)
    uint16_t* __restrict__ out,             // [M, 24, 64] BF16
    int M) {
    constexpr int HEADS = 24;
    constexpr int DQK = 128;
    constexpr int DV = 64;
    constexpr int NR = 3;
    constexpr int SDIM = DV * DQK; // 8192

    int h = blockIdx.x;
    if (h >= HEADS) return;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;

    // One warp normalizes each of the three keys and the query. The other
    // warps prepare the gate, beta and decay while those reductions run.
    __shared__ float4 unit[NR + 1][DQK / 4];
    __shared__ float gain[NR], decay_factor, gate[DV], gated[DV];
    int row = tid >> 2;
    int part = tid & 3;
    int idx = row * (DQK / 4) + part;
    float4* S = reinterpret_cast<float4*>(state + h * SDIM);
    float4 s[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) s[i] = S[idx + i * 4];

    float a = -expf(bf16_to_f32_dev(a_log[h]));
    float bias = bf16_to_f32_dev(dt_bias[h]);
    float norm0 = bf16_to_f32_dev(o_norm[h * DV + lane]);
    float norm1 = bf16_to_f32_dev(o_norm[h * DV + lane + 32]);

    for (int m = 0; m < M; ++m) {
        size_t head = (size_t)m * HEADS + h;
        float values[NR];
        #pragma unroll
        for (int r = 0; r < NR; ++r)
            values[r] = bf16_to_f32_dev(v[(head * NR + r) * DV + row]);

        if (warp < 4) {
            const uint16_t* src = warp == NR ? q + head * DQK : k + (head * NR + warp) * DQK;
            ushort4 x = reinterpret_cast<const ushort4*>(src)[lane];
            float x0 = bf16_to_f32_dev(x.x), x1 = bf16_to_f32_dev(x.y);
            float x2 = bf16_to_f32_dev(x.z), x3 = bf16_to_f32_dev(x.w);
            float ss = (x0*x0 + x1*x1) + (x2*x2 + x3*x3);
            float inv = rsqrtf(warp_sum_xor(ss) + 1e-6f);
            if (warp == NR) inv *= 1.0f / sqrtf(128.0f);
            unit[warp][lane] = make_float4(x0*inv, x1*inv, x2*inv, x3*inv);
        } else if (warp < 6) {
            int j = tid - 128;
            float gr = bf16_to_f32_dev(gate_raw[head * DV + j]);
            gate[j] = gr / (1.0f + expf(-gr));
        } else if (warp == 6 && lane < NR) {
            gain[lane] = sigmoid_dev(beta[head * NR + lane]);
        } else if (tid == 224) {
            decay_factor = expf(a * softplus_dev(decay[head] + bias));
        }
        // Also protects the previous token's gated[] reads against reuse.
        __syncthreads();

        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            s[i].x *= decay_factor;
            s[i].y *= decay_factor;
            s[i].z *= decay_factor;
            s[i].w *= decay_factor;
        }
        #pragma unroll
        for (int r = 0; r < NR; ++r) {
            float4 key[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) key[i] = unit[r][part + i * 4];
            float c = gain[r] * (values[r] - gdp_row_dot(s, key));
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                s[i].x = fmaf(c, key[i].x, s[i].x);
                s[i].y = fmaf(c, key[i].y, s[i].y);
                s[i].z = fmaf(c, key[i].z, s[i].z);
                s[i].w = fmaf(c, key[i].w, s[i].w);
            }
        }

        float4 query[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) query[i] = unit[NR][part + i * 4];
        float y = gdp_row_dot(s, query) * gate[row];
        if (part == 0) gated[row] = y;
        // All readers of unit, gain, decay_factor and gate have finished.
        __syncthreads();

        if (warp == 0) {
            float y0 = gated[lane], y1 = gated[lane + 32];
            float ss = warp_sum_xor(y0*y0 + y1*y1);
            float inv = rsqrtf(ss / DV + 1e-5f);
            out[head * DV + lane] = f32_to_bf16_bits_dev((y0 * inv) * norm0);
            out[head * DV + lane + 32] = f32_to_bf16_bits_dev((y1 * inv) * norm1);
        }
        if (snapshots) {
            float4* snap = reinterpret_cast<float4*>(snapshots + head * SDIM);
            #pragma unroll
            for (int i = 0; i < 8; ++i) snap[idx + i * 4] = s[i];
        }
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) S[idx + i * 4] = s[i];
}

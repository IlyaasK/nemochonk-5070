// Gated DeltaProduct linear attention kernels (SPEC §3.2).
#include "common.cuh"

__device__ __forceinline__ float softplus_dev(float x) {
    return x > 20.0f ? x : log1pf(expf(x));
}

__device__ __forceinline__ float block_sum_256(float v, float* smem) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    v = warp_sum(v);
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    if (warp == 0) {
        float x = (lane < 8) ? smem[lane] : 0.0f;
        x = warp_sum(x);
        if (lane == 0) smem[0] = x;
    }
    __syncthreads();
    return smem[0];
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

    __shared__ float qhat[DQK];
    __shared__ float khat[NR][DQK];
    __shared__ float dvec[DV];
    __shared__ float cvec[DV];
    __shared__ float ytilde[DV];
    __shared__ float beta_s[NR];
    __shared__ float red[8];

    float* S = state + (size_t)h * SDIM;
    float a_val = bf16_to_f32_dev(a_log[h]);
    float dtb = bf16_to_f32_dev(dt_bias[h]);

    for (int m = 0; m < M; ++m) {
        const uint16_t* q_m = q + ((size_t)m * HEADS + h) * DQK;
        const uint16_t* k_m = k + (((size_t)m * HEADS + h) * NR) * DQK;
        const uint16_t* v_m = v + (((size_t)m * HEADS + h) * NR) * DV;
        const uint16_t* gate_m = gate_raw + ((size_t)m * HEADS + h) * DV;
        const uint16_t* onorm_m = o_norm + h * DV;
        float decay_m = decay[(size_t)m * HEADS + h];
        const float* beta_m = beta + ((size_t)m * HEADS + h) * NR;

        // g_h = exp(-exp(A_log) * softplus(a + dt_bias))
        float sp = softplus_dev(decay_m + dtb);
        float g_h = expf(-expf(a_val) * sp);
        // beta_{h,r} = sigmoid(raw w_beta projection) in F32
        if (tid < NR) beta_s[tid] = sigmoid_dev(beta_m[tid]);

        // qhat = L2norm(q) * 1/sqrt(128)
        float qv = (tid < DQK) ? bf16_to_f32_dev(q_m[tid]) : 0.0f;
        float qsum = block_sum_256(qv * qv, red);
        float qinv = 1.0f / sqrtf(qsum + 1e-6f);
        if (tid < DQK) qhat[tid] = qv * qinv * (1.0f / sqrtf(128.0f));

        // khat[r] = L2norm(k_r)
        #pragma unroll
        for (int r = 0; r < NR; ++r) {
            float kv = (tid < DQK) ? bf16_to_f32_dev(k_m[r * DQK + tid]) : 0.0f;
            float ksum = block_sum_256(kv * kv, red);
            float kinv = 1.0f / sqrtf(ksum + 1e-6f);
            if (tid < DQK) khat[r][tid] = kv * kinv;
        }
        __syncthreads();

        #pragma unroll
        for (int r = 0; r < NR; ++r) {
            // S *= g_h
            for (int idx = tid; idx < SDIM; idx += 256) {
                S[idx] *= g_h;
            }
            __syncthreads();

            // d = S * khat_r (64 rows, one warp per row in 8 waves)
            for (int row = warp; row < DV; row += 8) {
                float acc = 0.0f;
                const float* srow = S + row * DQK;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    int col = lane * 4 + j;
                    acc = fmaf(srow[col], khat[r][col], acc);
                }
                acc = warp_sum(acc);
                if (lane == 0) dvec[row] = acc;
            }
            __syncthreads();

            if (tid < DV) {
                float vv = bf16_to_f32_dev(v_m[r * DV + tid]);
                cvec[tid] = beta_s[r] * (vv - dvec[tid]);
            }
            __syncthreads();

            // Rank-1 update: S += c * khat_r^T
            for (int idx = tid; idx < SDIM; idx += 256) {
                int row = idx >> 7;
                int col = idx & 127;
                S[idx] = fmaf(cvec[row], khat[r][col], S[idx]);
            }
            __syncthreads();
        }

        // y = S * qhat
        for (int row = warp; row < DV; row += 8) {
            float acc = 0.0f;
            const float* srow = S + row * DQK;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int col = lane * 4 + j;
                acc = fmaf(srow[col], qhat[col], acc);
            }
            acc = warp_sum(acc);
            if (lane == 0) dvec[row] = acc;
        }
        __syncthreads();

        if (tid < DV) {
            float gr = bf16_to_f32_dev(gate_m[tid]);
            float silu = gr / (1.0f + expf(-gr));
            ytilde[tid] = dvec[tid] * silu;
        }
        __syncthreads();

        float ss = (tid < DV) ? ytilde[tid] * ytilde[tid] : 0.0f;
        float ysum = block_sum_256(ss, red);
        float inv = 1.0f / sqrtf(ysum / (float)DV + 1e-5f);
        if (tid < DV) {
            float onw = bf16_to_f32_dev(onorm_m[tid]);
            float y = (ytilde[tid] * inv) * onw;
            out[((size_t)m * HEADS + h) * DV + tid] = f32_to_bf16_bits_dev(y);
        }
        __syncthreads();

        if (snapshots) {
            float* snap = snapshots + ((size_t)m * HEADS + h) * SDIM;
            for (int idx = tid; idx < SDIM; idx += 256) snap[idx] = S[idx];
        }
        __syncthreads();
    }
}

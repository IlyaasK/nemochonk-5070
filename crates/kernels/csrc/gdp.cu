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
// ---------------------------------------------------------------------------
namespace {
constexpr int HEADS = 24, DQK = 128, DV = 64, NR = 3, SDIM = DV * DQK;

struct GdpToken {
    float4 unit[NR + 1][DQK / 4];
    float gain[NR], decay_factor;
};

__device__ __forceinline__ void prepare_vector(
    GdpToken& dst, const uint16_t* q, const uint16_t* k, int head, int w, int lane) {
    const uint16_t* src = w == NR ? q + head * DQK : k + (head * NR + w) * DQK;
    ushort4 x = reinterpret_cast<const ushort4*>(src)[lane];
    float x0 = bf16_to_f32_dev(x.x), x1 = bf16_to_f32_dev(x.y);
    float x2 = bf16_to_f32_dev(x.z), x3 = bf16_to_f32_dev(x.w);
    float ss = (x0*x0 + x1*x1) + (x2*x2 + x3*x3);
    float inv = rsqrtf(warp_sum_xor(ss) + 1e-6f);
    if (w == NR) inv *= 1.0f / sqrtf(128.0f);
    dst.unit[w][lane] = make_float4(x0*inv, x1*inv, x2*inv, x3*inv);
}

__device__ __forceinline__ float update_state(
    float4 (&s)[8], const GdpToken& src, const float values[NR], int part) {
    // Decay precedes all three Householder updates, exactly once per token.
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        s[i].x *= src.decay_factor;
        s[i].y *= src.decay_factor;
        s[i].z *= src.decay_factor;
        s[i].w *= src.decay_factor;
    }
    #pragma unroll
    for (int r = 0; r < NR; ++r) {
        float4 key[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) key[i] = src.unit[r][part + i * 4];
        float c = src.gain[r] * (values[r] - gdp_row_dot(s, key));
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
    for (int i = 0; i < 8; ++i) query[i] = src.unit[NR][part + i * 4];
    return gdp_row_dot(s, query);
}

__device__ __forceinline__ void normalize_head(
    float y0, float y1, float norm0, float norm1, uint16_t* out, int lane) {
    float ss = warp_sum_xor(y0*y0 + y1*y1);
    float inv = rsqrtf(ss / DV + 1e-5f);
    out[lane] = f32_to_bf16_bits_dev((y0 * inv) * norm0);
    out[lane + 32] = f32_to_bf16_bits_dev((y1 * inv) * norm1);
}
} // namespace

// Decode: keep the gated outputs local and avoid a second launch.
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
    int h = blockIdx.x;
    if (h >= HEADS) return;
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    __shared__ GdpToken token;
    __shared__ float gate[DV], gated[DV];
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
            prepare_vector(token, q, k, head, warp, lane);
        } else if (warp < 6) {
            int j = tid - 128;
            float gr = bf16_to_f32_dev(gate_raw[head * DV + j]);
            gate[j] = gr / (1.0f + expf(-gr));
        } else if (warp == 6 && lane < NR) {
            token.gain[lane] = sigmoid_dev(beta[head * NR + lane]);
        } else if (tid == 224) {
            token.decay_factor = expf(a * softplus_dev(decay[head] + bias));
        }
        __syncthreads();
        float y = update_state(s, token, values, part) * gate[row];
        if (!part) gated[row] = y;
        __syncthreads();
        if (!warp)
            normalize_head(gated[lane], gated[lane + 32], norm0, norm1, out + head * DV, lane);
        if (snapshots) {
            float4* snap = reinterpret_cast<float4*>(snapshots + head * SDIM);
            #pragma unroll
            for (int i = 0; i < 8; ++i) snap[idx + i * 4] = s[i];
        }
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) S[idx + i * 4] = s[i];
}

// Two disjoint 32-row CTAs per head. The upper four warps prepare the next
// pair of tokens while the lower four advance the current pair. Ping-pong
// storage needs only one barrier per pair, including the pipeline drain.
extern "C" __global__ void gdp_delta_h3_split_kernel(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ k,
    const uint16_t* __restrict__ v, const uint16_t* __restrict__ gate_raw,
    const float* __restrict__ decay, const float* __restrict__ beta,
    const uint16_t* __restrict__ a_log, const uint16_t* __restrict__ dt_bias,
    float* __restrict__ state, float* __restrict__ snapshots,
    float* __restrict__ gated, int M) {
    constexpr int Batch = 2;
    struct Prepared {
        GdpToken token;
        float gate[32];
    };
    __shared__ Prepared tile[2][Batch];
    int h = blockIdx.x % HEADS, half_row = (blockIdx.x / HEADS) * 32;
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int row = half_row + tid / 4, part = tid & 3;
    int idx = row * (DQK / 4) + part;
    float4* S = reinterpret_cast<float4*>(state + h * SDIM);
    float4 s[8];
    if (warp < 4) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) s[i] = S[idx + i * 4];
    }
    float a = -expf(bf16_to_f32_dev(a_log[h]));
    float bias = bf16_to_f32_dev(dt_bias[h]);
    for (int next = 0; next < M + Batch; next += Batch) {
        int slot = (next / Batch) & 1;
        if (warp >= 4 && next < M) {
            int w = warp - 4;
            // Process both tokens' scalar gates in parallel, rather than
            // serializing two softplus evaluations on the same lane.
            if (w == 2 && lane < Batch && next + lane < M) {
                int head = (next + lane) * HEADS + h;
                tile[slot][lane].token.decay_factor = expf(a * softplus_dev(decay[head] + bias));
            } else if (w == 1 && lane < NR * Batch && next + lane / NR < M) {
                int head = (next + lane / NR) * HEADS + h;
                tile[slot][lane / NR].token.gain[lane % NR] = sigmoid_dev(beta[head * NR + lane % NR]);
            }
            #pragma unroll
            for (int t = 0; t < Batch; ++t) {
                if (next + t >= M) break;
                int head = (next + t) * HEADS + h;
                Prepared& dst = tile[slot][t];
                prepare_vector(dst.token, q, k, head, w, lane);
                if (w == 0) {
                    float gr = bf16_to_f32_dev(gate_raw[head * DV + half_row + lane]);
                    dst.gate[lane] = gr / (1.0f + expf(-gr));
                }
            }
        } else if (warp < 4 && next > 0) {
            int m = next - Batch;
            float values[Batch][NR];
            #pragma unroll
            for (int t = 0; t < Batch; ++t) {
                int head = (m + t) * HEADS + h;
                #pragma unroll
                for (int r = 0; r < NR; ++r)
                    values[t][r] = m + t < M ? bf16_to_f32_dev(v[(head * NR + r) * DV + row]) : 0;
            }
            #pragma unroll
            for (int t = 0; t < Batch; ++t) {
                if (m + t >= M) break;
                int head = (m + t) * HEADS + h;
                const Prepared& src = tile[slot ^ 1][t];
                float y = update_state(s, src.token, values[t], part) * src.gate[row % 32];
                if (!part) gated[head * DV + row] = y;
                if (snapshots) {
                    float4* snap = reinterpret_cast<float4*>(snapshots + (size_t)head * SDIM);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) snap[idx + i * 4] = s[i];
                }
            }
        }
        __syncthreads();
    }
    if (warp < 4) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) S[idx + i * 4] = s[i];
    }
}

extern "C" __global__ void gdp_gate_norm_kernel(
    const float* gated, const uint16_t* norm, uint16_t* out) {
    int head = blockIdx.x, lane = threadIdx.x;
    gated += head * DV;
    norm += (head % HEADS) * DV;
    normalize_head(gated[lane], gated[lane + 32], bf16_to_f32_dev(norm[lane]),
                   bf16_to_f32_dev(norm[lane + 32]), out + head * DV, lane);
}

// Gated DeltaProduct linear attention kernels (SPEC §3.2).
#include "common.cuh"

__device__ __forceinline__ float softplus_dev(float x) {
    return x > 20.0f ? x : log1pf(expf(x));
}

// Opus 5.6 SM120 persisting-L2 cache hints: all 32 GDP S states = 24.0 MiB, fitting
// 100% inside RTX 5070's 48 MiB L2 cache with zero DRAM write-backs (bit-exact!).
__device__ __forceinline__ float4 gdp_ld_f4_last(const float4* p) {
    float4 v;
    asm volatile(
        "{ .reg .b64 pol; createpolicy.fractional.L2::evict_last.b64 pol, 1.0; "
        "ld.global.L2::cache_hint.v4.f32 {%0,%1,%2,%3}, [%4], pol; }"
        : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
        : "l"(p)
        : "memory");
    return v;
}

__device__ __forceinline__ void gdp_st_f4_last(float4* p, float4 v) {
    asm volatile(
        "{ .reg .b64 pol; createpolicy.fractional.L2::evict_last.b64 pol, 1.0; "
        "st.global.L2::cache_hint.v4.f32 [%0], {%1,%2,%3,%4}, pol; }"
        :
        : "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
        : "memory");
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
// Tile zero owns the state for both reads and writes. In a multi-tile
// launch other CTAs read only the immutable input, including their halo.
// A last-tile store to state would race tile zero across CTAs.
__device__ __forceinline__ void conv_channel(
    const uint16_t* x, const uint16_t* weight, uint16_t* out, float* state,
    float* snapshots, int M, int C, int c) {
    const ushort4 w = reinterpret_cast<const ushort4*>(weight)[c];
    float w0 = bf16_to_f32_dev(w.x), w1 = bf16_to_f32_dev(w.y);
    float w2 = bf16_to_f32_dev(w.z), w3 = bf16_to_f32_dev(w.w);
    int first = blockIdx.y * 16, end = gridDim.y == 1 ? M : min(M, first + 16);
    state += 3 * c;
    x += c;
    out += c;
    float s0 = first ? bf16_to_f32_dev(x[(first-3)*C]) : state[0];
    float s1 = first ? bf16_to_f32_dev(x[(first-2)*C]) : state[1];
    float s2 = first ? bf16_to_f32_dev(x[(first-1)*C]) : state[2];
    #pragma unroll 4
    for (int t = first; t < end; ++t) {
        float v = bf16_to_f32_dev(x[t*C]);
        float y = fmaf(s1, w1, s0 * w0);
        y = fmaf(s2, w2, y);
        y = fmaf(v, w3, y);
        out[t*C] = f32_to_bf16_bits_dev(y * fast_sigmoid(y));
        s0 = s1;
        s1 = s2;
        s2 = v;
        if (snapshots && t < 7) {
            float* snap = snapshots + ((size_t)t * C + c) * 3;
            snap[0] = s0;
            snap[1] = s1;
            snap[2] = s2;
        }
    }
    if (!first) {
        state[0] = end == M ? s0 : bf16_to_f32_dev(x[(M-3)*C]);
        state[1] = end == M ? s1 : bf16_to_f32_dev(x[(M-2)*C]);
        state[2] = end == M ? s2 : bf16_to_f32_dev(x[(M-1)*C]);
    }
}

extern "C" __global__ void gdp_conv1d_silu_qkv_kernel(
    const uint16_t* q, const uint16_t* qw, uint16_t* qo, float* qs, float* q_snap,
    const uint16_t* k, const uint16_t* kw, uint16_t* ko, float* ks, float* k_snap,
    const uint16_t* v, const uint16_t* vw, uint16_t* vo, float* vs, float* v_snap, int M) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    bool is_q = c < 3072, is_v = c >= 12288;
    conv_channel(is_q ? q : is_v ? v : k, is_q ? qw : is_v ? vw : kw,
                 is_q ? qo : is_v ? vo : ko, is_q ? qs : is_v ? vs : ks,
                 is_q ? q_snap : is_v ? v_snap : k_snap, M,
                 is_q ? 3072 : is_v ? 4608 : 9216, c - (is_q ? 0 : is_v ? 12288 : 3072));
}

// Vectorized 4-channel-per-thread (uint2 = 4 BF16s), TILE=64 bit-exact prefill conv1d+SiLU.
// Grid: (33, ceil_div(M, 64), 1), Block: (128, 1, 1) -> 33*128*4 = 16896 (Q=3072, K=9216, V=4608).
// Cuts cache-sector traffic & halo reloads 4x while preserving exact per-channel fmaf order!
extern "C" __global__ void gdp_conv1d_silu_qkv_vec4_kernel(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ qw, uint16_t* __restrict__ qo, float* __restrict__ qs,
    const uint16_t* __restrict__ k, const uint16_t* __restrict__ kw, uint16_t* __restrict__ ko, float* __restrict__ ks,
    const uint16_t* __restrict__ v, const uint16_t* __restrict__ vw, uint16_t* __restrict__ vo, float* __restrict__ vs,
    int M) {
    int b = blockIdx.x;
    bool is_q = b < 6;
    bool is_v = b >= 24;
    const uint16_t* x = is_q ? q : (is_v ? v : k);
    const uint16_t* weight = is_q ? qw : (is_v ? vw : kw);
    uint16_t* out = is_q ? qo : (is_v ? vo : ko);
    float* state = is_q ? qs : (is_v ? vs : ks);
    int C = is_q ? 3072 : (is_v ? 4608 : 9216);
    int c = (b * 128 + threadIdx.x) * 4 - (is_q ? 0 : (is_v ? 12288 : 3072));
    if (c >= C) return;

    float w0[4], w1[4], w2[4], w3[4], s0[4], s1[4], s2[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const ushort4 w = reinterpret_cast<const ushort4*>(weight)[c + i];
        w0[i] = bf16_to_f32_dev(w.x); w1[i] = bf16_to_f32_dev(w.y);
        w2[i] = bf16_to_f32_dev(w.z); w3[i] = bf16_to_f32_dev(w.w);
    }

    int first = blockIdx.y * 64;
    int end = (gridDim.y == 1) ? M : min(M, first + 64);
    if (first > 0) {
        uint2 h0 = *reinterpret_cast<const uint2*>(x + (size_t)(first - 3) * C + c);
        uint2 h1 = *reinterpret_cast<const uint2*>(x + (size_t)(first - 2) * C + c);
        uint2 h2 = *reinterpret_cast<const uint2*>(x + (size_t)(first - 1) * C + c);
        const uint16_t* p0 = reinterpret_cast<const uint16_t*>(&h0);
        const uint16_t* p1 = reinterpret_cast<const uint16_t*>(&h1);
        const uint16_t* p2 = reinterpret_cast<const uint16_t*>(&h2);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            s0[i] = bf16_to_f32_dev(p0[i]);
            s1[i] = bf16_to_f32_dev(p1[i]);
            s2[i] = bf16_to_f32_dev(p2[i]);
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float* st = state + 3 * (c + i);
            s0[i] = st[0]; s1[i] = st[1]; s2[i] = st[2];
        }
    }

    #pragma unroll 4
    for (int t = first; t < end; ++t) {
        uint2 raw = *reinterpret_cast<const uint2*>(x + (size_t)t * C + c);
        const uint16_t* rp = reinterpret_cast<const uint16_t*>(&raw);
        uint16_t o16[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float val = bf16_to_f32_dev(rp[i]);
            float y = fmaf(s1[i], w1[i], s0[i] * w0[i]);
            y = fmaf(s2[i], w2[i], y);
            y = fmaf(val, w3[i], y);
            o16[i] = f32_to_bf16_bits_dev(y * fast_sigmoid(y));
            s0[i] = s1[i];
            s1[i] = s2[i];
            s2[i] = val;
        }
        *reinterpret_cast<uint2*>(out + (size_t)t * C + c) = *reinterpret_cast<const uint2*>(o16);
    }

    if (first == 0) {
        if (end == M) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float* st = state + 3 * (c + i);
                st[0] = s0[i]; st[1] = s1[i]; st[2] = s2[i];
            }
        } else {
            uint2 t0 = *reinterpret_cast<const uint2*>(x + (size_t)(M - 3) * C + c);
            uint2 t1 = *reinterpret_cast<const uint2*>(x + (size_t)(M - 2) * C + c);
            uint2 t2 = *reinterpret_cast<const uint2*>(x + (size_t)(M - 1) * C + c);
            const uint16_t* p0 = reinterpret_cast<const uint16_t*>(&t0);
            const uint16_t* p1 = reinterpret_cast<const uint16_t*>(&t1);
            const uint16_t* p2 = reinterpret_cast<const uint16_t*>(&t2);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float* st = state + 3 * (c + i);
                st[0] = bf16_to_f32_dev(p0[i]);
                st[1] = bf16_to_f32_dev(p1[i]);
                st[2] = bf16_to_f32_dev(p2[i]);
            }
        }
    }
}

// Tree-structured conv1d+SiLU for M <= 8 speculative verification trees.
// Nibble t of parent_packed gives parent[t] (< t; 0xF for root t=0).
__device__ __forceinline__ void conv_channel_tree(
    const uint16_t* x, const uint16_t* weight, uint16_t* out, float* state,
    float* snapshots, int M, int C, int c, uint32_t parent_packed) {
    const ushort4 w = reinterpret_cast<const ushort4*>(weight)[c];
    float w0 = bf16_to_f32_dev(w.x), w1 = bf16_to_f32_dev(w.y);
    float w2 = bf16_to_f32_dev(w.z), w3 = bf16_to_f32_dev(w.w);
    state += 3 * c;
    x += c;
    out += c;
    float s0 = state[0], s1 = state[1], s2 = state[2];
    for (int t = 0; t < M; ++t) {
        if (t > 0) {
            int p = (parent_packed >> (4 * t)) & 0xF;
            if (p != t - 1) {
                const float* sp = snapshots + ((size_t)p * C + c) * 3;
                s0 = sp[0];
                s1 = sp[1];
                s2 = sp[2];
            }
        }
        float v = bf16_to_f32_dev(x[t * C]);
        float y = fmaf(s1, w1, s0 * w0);
        y = fmaf(s2, w2, y);
        y = fmaf(v, w3, y);
        out[t * C] = f32_to_bf16_bits_dev(y * fast_sigmoid(y));
        s0 = s1;
        s1 = s2;
        s2 = v;
        if (snapshots && t < 7) {
            float* snap = snapshots + ((size_t)t * C + c) * 3;
            snap[0] = s0;
            snap[1] = s1;
            snap[2] = s2;
        }
    }
    state[0] = s0;
    state[1] = s1;
    state[2] = s2;
}

extern "C" __global__ void gdp_conv1d_silu_qkv_tree_kernel(
    const uint16_t* q, const uint16_t* qw, uint16_t* qo, float* qs, float* q_snap,
    const uint16_t* k, const uint16_t* kw, uint16_t* ko, float* ks, float* k_snap,
    const uint16_t* v, const uint16_t* vw, uint16_t* vo, float* vs, float* v_snap,
    int M, uint32_t parent_packed) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    bool is_q = c < 3072, is_v = c >= 12288;
    conv_channel_tree(is_q ? q : is_v ? v : k, is_q ? qw : is_v ? vw : kw,
                      is_q ? qo : is_v ? vo : ko, is_q ? qs : is_v ? vs : ks,
                      is_q ? q_snap : is_v ? v_snap : k_snap, M,
                      is_q ? 3072 : is_v ? 4608 : 9216,
                      c - (is_q ? 0 : is_v ? 12288 : 3072), parent_packed);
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
    for (int i = 0; i < 8; ++i) s[i] = gdp_ld_f4_last(S + idx + i * 4);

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
        if (snapshots && m < 7) {
            float4* snap = reinterpret_cast<float4*>(snapshots + head * SDIM);
            #pragma unroll
            for (int i = 0; i < 8; ++i) snap[idx + i * 4] = s[i];
        }
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) gdp_st_f4_last(S + idx + i * 4, s[i]);
}

// Tree-structured GDP recurrence + gate norm for M <= 8 speculative trees.
// Reloads state from snapshots[parent[m]] whenever parent[m] != m - 1.
extern "C" __global__ void gdp_delta_h3_gate_norm_tree_kernel(
    const uint16_t* __restrict__ q,
    const uint16_t* __restrict__ k,
    const uint16_t* __restrict__ v,
    const uint16_t* __restrict__ gate_raw,
    const float* __restrict__ decay,
    const float* __restrict__ beta,
    const uint16_t* __restrict__ a_log,
    const uint16_t* __restrict__ dt_bias,
    const uint16_t* __restrict__ o_norm,
    float* __restrict__ state,
    float* __restrict__ snapshots,
    uint16_t* __restrict__ out,
    int M,
    uint32_t parent_packed) {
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
        if (m > 0) {
            int p = (parent_packed >> (4 * m)) & 0xF;
            if (p != m - 1) {
                const float4* sp = reinterpret_cast<const float4*>(
                    snapshots + ((size_t)p * HEADS + h) * SDIM);
                #pragma unroll
                for (int i = 0; i < 8; ++i) s[i] = sp[idx + i * 4];
            }
        }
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
        if (snapshots && m < 7) {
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
        for (int i = 0; i < 8; ++i) s[i] = gdp_ld_f4_last(S + idx + i * 4);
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
                if (snapshots && (m + t) < 7) {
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
        for (int i = 0; i < 8; ++i) gdp_st_f4_last(S + idx + i * 4, s[i]);
    }
}

namespace {
// Keep K and Q in their original (exact) BF16 representation. Pull their
// normalization factors outside all contractions. For the other operand
// retain the rounding residual in a second BF16 product.
__device__ __forceinline__ unsigned wy_pack(float x, float y) {
    unsigned p;
    asm("cvt.rn.bf16x2.f32 %0,%1,%2;" : "=r"(p) : "f"(y), "f"(x));
    return p;
}

__device__ __forceinline__ void wy_mma(float4& d, unsigned a0, unsigned a1,
                                      unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d.x), "+f"(d.y), "+f"(d.z), "+f"(d.w)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

struct WyTile {
    unsigned x[64][68]; // 48 raw keys followed by 16 queries
    float coeff[48][64]; // transposed -M and causal QK
    union {
        unsigned s[2][32][68];
        float rhs[32][66];
        unsigned u[2][32][28];
    };
    float inv[64], log_g[32], gain[96], scale[64], tail[48];
};

__device__ __forceinline__ void wy_split(float x, float y, unsigned& hi, unsigned& lo) {
    hi = wy_pack(x, y);
    lo = wy_pack(x - bf16_to_f32_dev(hi), y - bf16_to_f32_dev(hi >> 16));
}
} // namespace

// 16 tokens, 48 micro-steps. Each CTA retains 32 x 128 state elements
// across all chunks. Solve (I+M)U = beta*(V - exp(g)*K*S') directly:
// applying the triangular factor to the RHS avoids materializing T or W.
extern "C" __global__ __launch_bounds__(512, 1) void gdp_delta_h3_wy_kernel(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ k,
    const uint16_t* __restrict__ v, const uint16_t* __restrict__ gate_raw,
    const float* __restrict__ decay, const float* __restrict__ beta,
    const uint16_t* __restrict__ a_log, const uint16_t* __restrict__ dt_bias,
    float* __restrict__ state, float*, float* __restrict__ gated, int M) {
    __shared__ WyTile t;
    int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    int h = blockIdx.x % HEADS, base = blockIdx.x / HEADS * 32;
    int r = lane / 4, p = lane % 4;
    int sr = warp / 8 * 16 + r, sc = warp % 8 * 8 + p;
    float2* S = reinterpret_cast<float2*>(state + h * SDIM + base * DQK);
    float2 s[2][2];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 2; ++j)
            s[i][j] = S[(sr + i*8)*64 + sc + j*4];
    float a = -expf(bf16_to_f32_dev(a_log[h]));
    float bias = bf16_to_f32_dev(dt_bias[h]);
    // Keep S in registers across both 16-token systems. One warp prepares
    // the two independent half-warp scans without changing their tree.
    for (int start = 0; start < M; start += 16) {
        int count = min(16, M - start);
        if (warp == 0 && !(start & 16)) {
            float g = start + lane < M ? a * softplus_dev(decay[(start+lane)*HEADS+h] + bias) : 0;
            #pragma unroll
            for (int d = 1; d < 16; d *= 2) {
                float prev = __shfl_up_sync(0xffffffff, g, d, 16);
                if ((lane & 15) >= d) g += prev;
            }
            t.log_g[lane] = g;
        }
        if (tid < 96 && !(start & 16))
            t.gain[tid] = start+tid/3 < M ? sigmoid_dev(beta[((start+tid/3)*HEADS+h)*3+tid%3]) : 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int row = warp + 16*i;
            int token = i == 3 ? warp : row/3;
            int head = (start+token)*HEADS+h;
            const uint16_t* src = i == 3 ? q + head*128 : k + (head*3+row%3)*128;
            uint2 raw = token < count ? reinterpret_cast<const uint2*>(src)[lane] : make_uint2(0,0);
            reinterpret_cast<uint2*>(t.x[row])[lane] = raw;
            float x = bf16_to_f32_dev(raw.x), y = bf16_to_f32_dev(raw.x>>16);
            float z = bf16_to_f32_dev(raw.y), w = bf16_to_f32_dev(raw.y>>16);
            float inv = rsqrtf(warp_sum_xor((x*x+y*y)+(z*z+w*w))+1e-6f);
            if (!lane) t.inv[row] = i == 3 ? inv * rsqrtf(128.f) : inv;
        }
        #pragma unroll
        for (int i = 0; i < 2; ++i)
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                float2 f = s[i][j];
                wy_split(f.x, f.y, t.s[0][sr+i*8][sc+j*4], t.s[1][sr+i*8][sc+j*4]);
            }
        __syncthreads();
        if (tid < 64) {
            int token = tid < 48 ? tid/3 : tid-48;
            t.scale[tid] = t.inv[tid] * expf(t.log_g[(start & 16) + token]);
            if (tid < 48) t.tail[tid] = t.inv[tid] * expf(t.log_g[(start & 16) + 15]-t.log_g[(start & 16) + token]);
        }
        // Four warps share each 16-row panel: two for Gram, two for X*S'.
        int row = warp/4*16 + r, col = (warp%2)*(warp%4 < 2 ? 24 : 16);
        float4 acc[3] = {};
        #pragma unroll
        for (int d = 0; d < 64; d += 8) {
            unsigned a0 = t.x[row][d+p], a1 = t.x[row+8][d+p];
            unsigned a2 = t.x[row][d+p+4], a3 = t.x[row+8][d+p+4];
            if (warp%4 < 2) {
                #pragma unroll
                for (int n = 0; n < 3; ++n) {
                    const unsigned* b = t.x[col+n*8+r]+d+p;
                    wy_mma(acc[n],a0,a1,a2,a3,b[0],b[4]);
                }
            } else {
                #pragma unroll
                for (int n = 0; n < 2; ++n)
                    #pragma unroll
                    for (int l = 0; l < 2; ++l) {
                        const unsigned* b = t.s[l][col+n*8+r]+d+p;
                        wy_mma(acc[n],a0,a1,a2,a3,b[0],b[4]);
                    }
            }
        }
        __syncthreads(); // s -> rhs
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            int x = row+i*8, token = x < 48 ? x/3 : x-48;
            float mul = x < 48 ? -t.gain[(start & 16)*3+x] : 1.f;
            #pragma unroll
            for (int n = 0; n < 3; ++n)
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    int y = col+n*8+p*2+j;
                    float dot = i ? (j ? acc[n].w : acc[n].z) : (j ? acc[n].y : acc[n].x);
                    if (warp%4 < 2) {
                        bool causal = x < 48 ? y < x : y/3 <= token;
                        t.coeff[y][x] = causal ? dot * (mul*t.inv[x]) * t.inv[y]
                            * expf(t.log_g[(start & 16) + token]-t.log_g[(start & 16) + y/3]) : 0.f;
                    } else if (n < 2) {
                        int head = (start+token)*HEADS+h;
                        float val = x < 48 && token < count ?
                            bf16_to_f32_dev(v[(head*3+x%3)*DV+base+y]) : 0.f;
                        t.rhs[y][x] = mul * (dot*t.scale[x]-val);
                    }
                }
        }
        __syncthreads();
        // One warp per pair of value channels. A pivot is broadcast only
        // after all earlier pivots have been applied, including same-token ones.
        float u[2][2];
        #pragma unroll
        for (int i = 0; i < 2; ++i)
            #pragma unroll
            for (int j = 0; j < 2; ++j)
                u[i][j] = t.rhs[warp*2+i][lane+j*32];
        #pragma unroll
        for (int m = 0; m < 48; ++m) {
            float c0 = t.coeff[m][lane], c1 = t.coeff[m][lane+32];
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                float pivot = __shfl_sync(0xffffffff, u[i][m/32], m%32);
                if (m < 32) u[i][0] += c0*pivot;
                u[i][1] += c1*pivot;
            }
        }
        __syncthreads(); // rhs -> u
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            int channel = warp*2+i;
            if (lane >= 16 && lane-16 < count) {
                int idx = ((start+lane-16)*HEADS+h)*DV+base+channel;
                float g = bf16_to_f32_dev(gate_raw[idx]);
                gated[idx] = u[i][1] * (g * sigmoid_dev(g));
            }
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                int x = lane+j*32;
                float val = x < 48 ? u[i][j]*t.tail[x] : 0;
                float other = __shfl_xor_sync(0xffffffff,val,1);
                if (x < 48 && !(lane&1))
                    wy_split(val,other,t.u[0][channel][x/2],t.u[1][channel][x/2]);
            }
        }
        __syncthreads();
        float end = expf(t.log_g[(start & 16) + 15]);
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            float4 z = make_float4(s[0][j].x*end, s[0][j].y*end, s[1][j].x*end, s[1][j].y*end);
            #pragma unroll
            for (int d = 0; d < 24; d += 8) {
                int col_k = warp%8*8+j*4+r/2;
                unsigned b0 = __byte_perm(t.x[2*(d+p)][col_k],t.x[2*(d+p)+1][col_k],r%2 ? 0x7632 : 0x5410);
                unsigned b1 = __byte_perm(t.x[2*(d+p)+8][col_k],t.x[2*(d+p)+9][col_k],r%2 ? 0x7632 : 0x5410);
                #pragma unroll
                for (int l = 0; l < 2; ++l) {
                    const unsigned* b = t.u[l][sr]+d+p;
                    const unsigned* c = t.u[l][sr+8]+d+p;
                    wy_mma(z,b[0],c[0],b[4],c[4],b0,b1);
                }
            }
            s[0][j] = make_float2(z.x,z.y);
            s[1][j] = make_float2(z.z,z.w);
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 2; ++j)
            S[(sr+i*8)*64+sc+j*4] = s[i][j];
}

extern "C" __global__ void gdp_gate_norm_kernel(
    const float* gated, const uint16_t* norm, uint16_t* out) {
    int head = blockIdx.x * (blockDim.x/32) + threadIdx.x/32, lane = threadIdx.x % 32;
    gated += head * DV;
    norm += (head % HEADS) * DV;
    normalize_head(gated[lane], gated[lane + 32], bf16_to_f32_dev(norm[lane]),
                   bf16_to_f32_dev(norm[lane + 32]), out + head * DV, lane);
}

namespace {
struct WyFastTile {
    unsigned x[64][68];   // 48 raw keys followed by 16 queries
    float coeff[48][64];  // transposed -M and causal QK
    union {
        unsigned s[16][68];
        float rhs[16][64];
        unsigned u[16][28];
    };
    float inv[64], log_g[32], gain[96], scale[64], tail[48], inv_exp[48];
};

__device__ __forceinline__ uint4 wy_l4(const void* ptr) {
    unsigned addr = __cvta_generic_to_shared(ptr);
    uint4 v;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(addr) : "memory");
    return v;
}

__device__ __forceinline__ uint4 wy_l4t(const void* ptr) {
    unsigned addr = __cvta_generic_to_shared(ptr);
    uint4 v;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(addr) : "memory");
    return v;
}
} // namespace

// Fast prefill WY (PrefillMath::Fast, rows >= 64). 96 x 256 (2 CTAs/SM),
// single-term BF16 S/U with LDSM, XOR-swizzled coefficients/RHS, packed
// BF16x2 pivot broadcast, next-system prefetch, and late gate loads.
// Keeps recurrent state S in FP32 registers across all 16-token systems.
extern "C" __global__ __launch_bounds__(256, 2) void gdp_delta_h3_wy_fast_kernel(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ k,
    const uint16_t* __restrict__ v, const uint16_t* __restrict__ gate_raw,
    const float* __restrict__ decay, const float* __restrict__ beta,
    const uint16_t* __restrict__ a_log, const uint16_t* __restrict__ dt_bias,
    float* __restrict__ state, float*, float* __restrict__ gated, int M) {
    __shared__ WyFastTile t;
    int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    int h = blockIdx.x % HEADS, base = blockIdx.x / HEADS * 16;
    int r = lane / 4, p = lane % 4;
    int sr = r, sc = warp % 8 * 8 + p;
    float2* S = reinterpret_cast<float2*>(state + h * SDIM + base * DQK);
    float2 s[2][2];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 2; ++j)
            s[i][j] = S[(sr + i*8)*64 + sc + j*4];
    float a = -expf(bf16_to_f32_dev(a_log[h]));
    float bias = bf16_to_f32_dev(dt_bias[h]);
    uint2 raw_rows[8];
    auto fetch = [&](int next) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int row = warp + 8*i;
            int token = i >= 6 ? row - 48 : row / 3;
            int head = (next + token) * HEADS + h;
            const uint16_t* src = i >= 6 ? q + head*128 : k + (head*3 + row%3)*128;
            raw_rows[i] = next + token < M
                ? reinterpret_cast<const uint2*>(src)[lane]
                : make_uint2(0, 0);
        }
    };
    fetch(0);
    for (int start = 0; start < M; start += 16) {
        int count = min(16, M - start);
        int row = warp/2*16 + r, col = (warp%2)*24;
        unsigned packed_v[2];
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            int x = row + i*8;
            int idx = (((start + x/3)*HEADS + h)*3 + x%3)*DV + base + (warp%2)*8 + p*2;
            packed_v[i] = x < 48 && x/3 < count
                ? *reinterpret_cast<const unsigned*>(v + idx) : 0;
        }
        if (warp == 0 && !(start & 16)) {
            float g = start + lane < M
                ? a * softplus_dev(decay[(start + lane)*HEADS + h] + bias) : 0;
            #pragma unroll
            for (int d = 1; d < 16; d *= 2) {
                float prev = __shfl_up_sync(0xffffffff, g, d, 16);
                if ((lane & 15) >= d) g += prev;
            }
            t.log_g[lane] = g;
        }
        if (tid < 96 && !(start & 16))
            t.gain[tid] = start + tid/3 < M
                ? fast_sigmoid(beta[((start + tid/3)*HEADS + h)*3 + tid%3]) : 0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int xrow = warp + 8*i;
            uint2 raw = raw_rows[i];
            reinterpret_cast<uint2*>(t.x[xrow])[lane] = raw;
            float x = bf16_to_f32_dev(raw.x), y = bf16_to_f32_dev(raw.x >> 16);
            float z = bf16_to_f32_dev(raw.y), w = bf16_to_f32_dev(raw.y >> 16);
            float inv = rsqrtf(warp_sum_xor((x*x + y*y) + (z*z + w*w)) + 1e-6f);
            if (!lane) t.inv[xrow] = i >= 6 ? inv * rsqrtf(128.f) : inv;
        }
        #pragma unroll
        for (int i = 0; i < 2; ++i)
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                float2 f = s[i][j];
                t.s[sr + i*8][sc + j*4] = wy_pack(f.x, f.y);
            }
        __syncthreads();
        if (tid < 64) {
            int token = tid < 48 ? tid/3 : tid - 48;
            float lg = t.log_g[(start & 16) + token];
            t.scale[tid] = t.inv[tid] * __expf(lg);
            if (tid < 48) {
                t.tail[tid] = t.inv[tid]
                    * __expf(t.log_g[(start & 16) + 15] - lg);
                t.inv_exp[tid] = t.inv[tid] * __expf(-lg);
            }
        }
        float4 acc[4] = {};
        #pragma unroll
        for (int d = 0; d < 64; d += 8) {
            uint4 a4 = wy_l4(&t.x[warp/2*16 + (lane%16)][d + (lane/16)*4]);
            uint4 b4 = wy_l4(&t.x[col + lane%8 + (lane/16)*8][d + (lane/8%2)*4]);
            wy_mma(acc[0], a4.x, a4.y, a4.z, a4.w, b4.x, b4.y);
            wy_mma(acc[1], a4.x, a4.y, a4.z, a4.w, b4.z, b4.w);
            const unsigned* part = lane < 16 ? t.x[col + 16 + lane%8] : t.s[(warp%2)*8 + lane%8];
            uint4 c4 = wy_l4(part + d + (lane/8%2)*4);
            wy_mma(acc[2], a4.x, a4.y, a4.z, a4.w, c4.x, c4.y);
            wy_mma(acc[3], a4.x, a4.y, a4.z, a4.w, c4.z, c4.w);
        }
        __syncthreads(); // s -> rhs
        bool fast_exp = t.log_g[(start & 16) + 15] > -60.f;
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            int x = row + i*8, token = x < 48 ? x/3 : x - 48;
            float mul = x < 48 ? -t.gain[(start & 16)*3 + x] : 1.f;
            float mx_scale = mul * t.scale[x];
            #pragma unroll
            for (int n = 0; n < 4; ++n)
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    int y = (n == 3 ? (warp%2)*8 : col + n*8) + p*2 + j;
                    float dot = i ? (j ? acc[n].w : acc[n].z) : (j ? acc[n].y : acc[n].x);
                    if (n < 3) {
                        bool causal = x < 48 ? y < x : y/3 <= token;
                        float c = 0.f;
                        if (causal) {
                            if (fast_exp) {
                                c = (dot * mx_scale) * t.inv_exp[y];
                            } else {
                                c = dot * (mul * t.inv[x]) * t.inv[y]
                                    * __expf(t.log_g[(start & 16) + token] - t.log_g[(start & 16) + y/3]);
                            }
                        }
                        t.coeff[y][x ^ ((y & 6) << 2)] = c;
                    } else {
                        float val = bf16_to_f32_dev(packed_v[i] >> (16*j));
                        t.rhs[y][x ^ ((y & 6) << 2)] = mul * (dot * t.scale[x] - val);
                    }
                }
        }
        __syncthreads();
        int output_idx = ((start + lane - 16)*HEADS + h)*DV + base + warp*2;
        unsigned gates = lane >= 16 && lane - 16 < count
            ? *reinterpret_cast<const unsigned*>(gate_raw + output_idx) : 0;
        fetch(start + 16);
        float u[2][2];
        #pragma unroll
        for (int i = 0; i < 2; ++i)
            #pragma unroll
            for (int j = 0; j < 2; ++j)
                u[i][j] = t.rhs[warp*2 + i][(lane ^ ((warp & 3) << 3)) + j*32];
        #pragma unroll
        for (int m = 0; m < 48; ++m) {
            float c0 = t.coeff[m][lane ^ ((m & 6) << 2)];
            float c1 = t.coeff[m][(lane ^ ((m & 6) << 2)) + 32];
            unsigned pair;
            asm("cvt.rn.bf16x2.f32 %0,%1,%2;" : "=r"(pair) : "f"(u[1][m/32]), "f"(u[0][m/32]));
            pair = __shfl_sync(0xffffffff, pair, m%32);
            float lo = bf16_to_f32_dev(pair), hi = bf16_to_f32_dev(pair >> 16);
            if (m < 32) { u[0][0] += c0*lo; u[1][0] += c0*hi; }
            u[0][1] += c1*lo;
            u[1][1] += c1*hi;
        }
        __syncthreads(); // rhs -> u
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            int channel = warp*2 + i;
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                int x = lane + j*32;
                float val = x < 48 ? u[i][j] * t.tail[x] : 0;
                float other = __shfl_xor_sync(0xffffffff, val, 1);
                if (x < 48 && !(lane & 1))
                    t.u[channel][x/2] = wy_pack(val, other);
            }
        }
        if (lane >= 16 && lane - 16 < count) {
            float g0 = bf16_to_f32_dev(gates), g1 = bf16_to_f32_dev(gates >> 16);
            *reinterpret_cast<float2*>(gated + output_idx) = make_float2(
                u[0][1] * (g0 * fast_sigmoid(g0)), u[1][1] * (g1 * fast_sigmoid(g1)));
        }
        __syncthreads();
        float end = __expf(t.log_g[(start & 16) + 15]);
        float4 out[2];
        #pragma unroll
        for (int j = 0; j < 2; ++j)
            out[j] = make_float4(s[0][j].x*end, s[0][j].y*end, s[1][j].x*end, s[1][j].y*end);
        #pragma unroll
        for (int d = 0; d < 24; d += 8) {
            uint4 k4 = wy_l4t(&t.x[d*2 + (lane%16)][warp*8 + (lane/16)*4]);
            uint4 v4 = wy_l4(&t.u[lane%16][d + (lane/16)*4]);
            wy_mma(out[0], v4.x, v4.y, v4.z, v4.w, k4.x, k4.y);
            wy_mma(out[1], v4.x, v4.y, v4.z, v4.w, k4.z, k4.w);
        }
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            float4 z = out[j];
            s[0][j] = make_float2(z.x, z.y);
            s[1][j] = make_float2(z.z, z.w);
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 2; ++j)
            S[(sr + i*8)*64 + sc + j*4] = s[i][j];
}

// RMSNorm, LayerNorm, wide residual read/write, clamped_relu2, MTP pre-norm concat.
#include "common.cuh"

__device__ __forceinline__ float rms_inv_dev(float sumsq, float eps, int dim) {
    float inv;
    asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(inv) : "f"(__fdividef(sumsq, (float)dim) + eps));
    return inv;
}

__device__ __forceinline__ void rms_norm_row_warp(const uint16_t* x, const uint16_t* w,
                                                  uint16_t* out, int dim, float eps, int lane) {
    float ss = 0.0f;
    for (int i = lane; i < dim; i += 32) {
        float v = bf16_to_f32_dev(x[i]);
        ss += v * v;
    }
    ss = warp_sum_xor(ss);
    float inv = rms_inv_dev(ss, eps, dim);
    for (int i = lane; i < dim; i += 32) {
        float v = bf16_to_f32_dev(x[i]);
        float wv = bf16_to_f32_dev(w[i]);
        out[i] = f32_to_bf16_bits_dev((v * inv) * wv);
    }
}

// One warp per row. grid.x = rows, block.x = 32.
extern "C" __global__ void layer_norm_bf16_kernel(const uint16_t* __restrict__ x,
                                                  const uint16_t* __restrict__ w,
                                                  const uint16_t* __restrict__ b,
                                                  uint16_t* __restrict__ out,
                                                  int rows, int dim, float eps) {
    int row = blockIdx.x;
    if (row >= rows) return;
    const uint16_t* xr = x + (size_t)row * dim;
    uint16_t* orow = out + (size_t)row * dim;
    int lane = threadIdx.x & 31;

    float sum = 0.0f;
    for (int i = lane; i < dim; i += 32) sum += bf16_to_f32_dev(xr[i]);
    sum = warp_sum_xor(sum);
    float mean = __fdividef(sum, (float)dim);

    float varsum = 0.0f;
    for (int i = lane; i < dim; i += 32) {
        float d = bf16_to_f32_dev(xr[i]) - mean;
        varsum += d * d;
    }
    varsum = warp_sum_xor(varsum);
    float inv = rms_inv_dev(varsum, eps, dim);

    for (int i = lane; i < dim; i += 32) {
        float d = bf16_to_f32_dev(xr[i]) - mean;
        float y = (d * inv) * bf16_to_f32_dev(w[i]) + bf16_to_f32_dev(b[i]);
        orow[i] = f32_to_bf16_bits_dev(y);
    }
}

// One thread holds eight consecutive elements of a 3072-wide row.
// FP32 streams use full-precision gates. BF16 streams round the gates
// as well as the mix. Both paths normalize the rounded mix in FP32.
__device__ __forceinline__ float stream_value(float v) { return v; }
__device__ __forceinline__ float stream_value(uint16_t v) { return bf16_to_f32_dev(v); }

__device__ __forceinline__ void load_vec(const uint16_t* src, float* v) {
    uint4 bits = *reinterpret_cast<const uint4*>(src);
    const uint16_t* h = reinterpret_cast<const uint16_t*>(&bits);
    #pragma unroll
    for (int j = 0; j < 8; ++j) v[j] = bf16_to_f32_dev(h[j]);
}

__device__ __forceinline__ void load_vec(const float* src, float* v) {
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        float4 x = reinterpret_cast<const float4*>(src)[i];
        v[4 * i] = x.x;
        v[4 * i + 1] = x.y;
        v[4 * i + 2] = x.z;
        v[4 * i + 3] = x.w;
    }
}

__device__ __forceinline__ uint32_t bf16_pair(float x, float y) {
    uint32_t bits;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(bits) : "f"(y), "f"(x));
    return bits;
}

__device__ __forceinline__ void store_vec(uint16_t* dst, const float* v) {
    *reinterpret_cast<uint4*>(dst) = make_uint4(
        bf16_pair(v[0], v[1]), bf16_pair(v[2], v[3]),
        bf16_pair(v[4], v[5]), bf16_pair(v[6], v[7]));
}

// Wide writes own 32-byte aligned F32 vectors and may update them in place.
__device__ __forceinline__ void store_vec(float* dst, const float* v) {
    asm volatile("st.global.v8.f32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};"
        :: "l"(dst), "f"(v[0]), "f"(v[1]), "f"(v[2]), "f"(v[3]),
           "f"(v[4]), "f"(v[5]), "f"(v[6]), "f"(v[7]) : "memory");
}

// The host launches a single warp per row. Process aligned rows in 16-byte chunks.
extern "C" __global__ void rms_norm_bf16_kernel(const uint16_t* __restrict__ x,
                                                const uint16_t* __restrict__ w,
                                                uint16_t* __restrict__ out,
                                                int rows, int dim, float eps) {
    int row = blockIdx.x, lane = threadIdx.x & 31;
    if (row >= rows) return;
    x += (size_t)row * dim;
    out += (size_t)row * dim;
    if ((dim & 7) || (((uintptr_t)x | (uintptr_t)w | (uintptr_t)out) & 15)) {
        rms_norm_row_warp(x, w, out, dim, eps, lane);
        return;
    }
    float ss = 0.f;
    for (int i = lane * 8; i < dim; i += 256) {
        float v[8];
        load_vec(x + i, v);
        #pragma unroll
        for (int j = 0; j < 8; ++j) ss = fmaf(v[j], v[j], ss);
    }
    float inv = rms_inv_dev(warp_sum_xor(ss), eps, dim);
    for (int i = lane * 8; i < dim; i += 256) {
        float v[8], weight[8];
        load_vec(x + i, v);
        load_vec(w + i, weight);
        #pragma unroll
        for (int j = 0; j < 8; ++j) v[j] = (v[j] * inv) * weight[j];
        store_vec(out + i, v);
    }
}

__device__ __forceinline__ float mix_streams(const float* gates, float a, float b, float c) {
    float x = gates[0] * a + gates[1] * b + gates[2] * c;
    uint16_t bits;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(bits) : "f"(x));
    return bf16_to_f32_dev(bits);
}

template<int Outputs, bool Update = false, typename S, typename D = float>
__device__ __forceinline__ void wide_read(
    const S* streams, const uint16_t* logit0, const uint16_t* norm0, uint16_t* out0,
    const uint16_t* logit1, const uint16_t* norm1, uint16_t* out1,
    int rows, int dim, float eps, D* updated = nullptr,
    const uint16_t* write = nullptr, const uint16_t* retention = nullptr,
    const uint16_t* delta = nullptr, const uint16_t* extra = nullptr) {
    int row = blockIdx.x, tid = threadIdx.x;
    if (row >= rows) return;
    size_t off = (size_t)row * dim;
    const S* src = streams + 3 * off;
    const uint16_t* norm[2] = {norm0, norm1};
    uint16_t* dst[2] = {out0 + off, out1 ? out1 + off : nullptr};
    float gate[Outputs][3];
    #pragma unroll
    for (int p = 0; p < Outputs; ++p) {
        #pragma unroll
        for (int i = 0; i < 3; ++i) {
            float g = fast_sigmoid(bf16_to_f32_dev((p ? logit1 : logit0)[i]));
            gate[p][i] = sizeof(S) == 2 && !Update ? round_bf16_dev(g) : g;
        }
    }
    bool vector = Update || (dim == blockDim.x * 8 &&
        !(((uintptr_t)src | (uintptr_t)norm0 | (uintptr_t)norm1 |
           (uintptr_t)out0 | (uintptr_t)out1) & 15));
    float ss[Outputs] = {}, mix[Outputs][8], weights[Outputs][8];
    if (vector) {
        float streams_v[3][8], upd[8];
        if constexpr (Update) {
            load_vec(delta + off + tid * 8, upd);
            if (extra) {
                float add[8];
                load_vec(extra + off + tid * 8, add);
                #pragma unroll
                for (int j = 0; j < 8; ++j) upd[j] += add[j];
            }
        }
        #pragma unroll
        for (int i = 0; i < 3; ++i) {
            int col = i * dim + tid * 8;
            float* v = streams_v[i];
            load_vec(src + col, v);
            if constexpr (Update) {
                float beta = 2.f * fast_sigmoid(bf16_to_f32_dev(write[i]));
                float rho = 1.f - 0.1f * fast_sigmoid(-bf16_to_f32_dev(retention[i]));
                #pragma unroll
                for (int j = 0; j < 8; ++j) v[j] = fmaf(upd[j], beta, rho * v[j]);
                store_vec(updated + 3 * off + col, v);
            }
        }
        #pragma unroll
        for (int p = 0; p < Outputs; ++p) load_vec(norm[p] + tid * 8, weights[p]);
        #pragma unroll
        for (int p = 0; p < Outputs; ++p) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float o = mix_streams(gate[p], streams_v[0][i], streams_v[1][i], streams_v[2][i]);
                mix[p][i] = o;
                ss[p] = fmaf(o, o, ss[p]);
            }
        }
    } else {
        // For arbitrary widths the output doubles as temporary BF16 storage.
        for (int j = tid; j < dim; j += blockDim.x) {
            float a = stream_value(src[j]), b = stream_value(src[dim + j]);
            float c = stream_value(src[2 * dim + j]);
            #pragma unroll
            for (int p = 0; p < Outputs; ++p) {
                float o = mix_streams(gate[p], a, b, c);
                dst[p][j] = __float_as_uint(o) >> 16;
                ss[p] = fmaf(o, o, ss[p]);
            }
        }
    }

    __shared__ float partial[Outputs][32];
    int lane = tid & 31;
    #pragma unroll
    for (int p = 0; p < Outputs; ++p) {
        float sum = warp_sum(ss[p]);
        if (!lane) partial[p][tid >> 5] = sum;
    }
    __syncthreads();
    #pragma unroll
    for (int p = 0; p < Outputs; ++p) {
        float s = lane < blockDim.x / 32 ? partial[p][lane] : 0.f;
        float inv = rms_inv_dev(warp_sum_xor(s), eps, dim);
        if (vector) {
            float* w = weights[p];
            #pragma unroll
            for (int i = 0; i < 8; ++i) w[i] *= mix[p][i] * inv;
            store_vec(dst[p] + tid * 8, w);
        } else {
            for (int j = tid; j < dim; j += blockDim.x) {
                float o = bf16_to_f32_dev(dst[p][j]);
                dst[p][j] = f32_to_bf16_bits_dev((o * inv) * bf16_to_f32_dev(norm[p][j]));
            }
        }
    }
}

extern "C" __global__ void wide_residual_read_norm_kernel(
    const uint16_t* streams, const uint16_t* logits, const uint16_t* norm, uint16_t* out,
    int rows, int dim, float eps) {
    wide_read<1>(streams, logits, norm, out, nullptr, nullptr, nullptr, rows, dim, eps);
}

extern "C" __global__ void wide_residual_read_norm_f32_kernel(
    const float* streams, const uint16_t* logits, const uint16_t* norm, uint16_t* out,
    int rows, int dim, float eps) {
    wide_read<1>(streams, logits, norm, out, nullptr, nullptr, nullptr, rows, dim, eps);
}

extern "C" __global__ void wide_residual_dual_read_norm_kernel(
    const uint16_t* streams, const uint16_t* attn_logit, const uint16_t* attn_norm,
    const uint16_t* sc_logit, const uint16_t* sc_norm, uint16_t* attn, uint16_t* sc,
    int rows, int dim, float eps) {
    wide_read<2>(streams, attn_logit, attn_norm, attn, sc_logit, sc_norm, sc, rows, dim, eps);
}

// F32 streams variant used by the engine's 3-stream wide residual.
extern "C" __global__ void wide_residual_dual_read_norm_f32_kernel(
    const float* streams, const uint16_t* attn_logit, const uint16_t* attn_norm,
    const uint16_t* sc_logit, const uint16_t* sc_norm, uint16_t* attn, uint16_t* sc,
    int rows, int dim, float eps) {
    wide_read<2>(streams, attn_logit, attn_norm, attn, sc_logit, sc_norm, sc, rows, dim, eps);
}

// Engine specialization. One CTA owns a 3072-wide row. The grouped path
// can recycle delta/extra for the two outputs after the reduction barrier.
extern "C" __global__ void wide_residual_write_read_norm_f32_kernel(
    float* streams, const uint16_t* write, const uint16_t* retention,
    const uint16_t* delta, const uint16_t* extra,
    const uint16_t* logit, const uint16_t* norm, uint16_t* out) {
    wide_read<1, true>(streams, logit, norm, out, nullptr, nullptr, nullptr,
                       gridDim.x, 3072, 1e-5f, streams, write, retention, delta, extra);
}

extern "C" __global__ void wide_residual_write_dual_read_norm_f32_kernel(
    float* streams, const uint16_t* write, const uint16_t* retention,
    const uint16_t* delta, const uint16_t* extra,
    const uint16_t* logit, const uint16_t* norm, uint16_t* out,
    const uint16_t* logit1, const uint16_t* norm1, uint16_t* out1) {
    wide_read<2, true>(streams, logit, norm, out, logit1, norm1, out1,
                       gridDim.x, 3072, 1e-5f, streams, write, retention, delta, extra);
}

// Preserve the lane-strided reduction order of the scalar reference. Only
// vectorize the second pass so BF16 rounding stays identical at midpoints.
template<class T>
__device__ __forceinline__ void rms_aligned(
    const T* x, const uint16_t* w, uint16_t* out, int dim, float eps, int lane) {
    float ss = 0;
    #pragma unroll 8
    for (int i = lane; i < dim; i += 32) {
        float v = stream_value(x[i]);
        ss = fmaf(v, v, ss);
    }
    float inv = rms_inv_dev(warp_sum_xor(ss), eps, dim);
    for (int i = lane * 8; i < dim; i += 256) {
        float v[8], weight[8];
        load_vec(x + i, v);
        load_vec(w + i, weight);
        #pragma unroll
        for (int j = 0; j < 8; ++j) v[j] = (v[j] * inv) * weight[j];
        store_vec(out + i, v);
    }
}

// F32 activation -> BF16 output RMSNorm (used for routed_expert_norm over F32 z_out [768]).
extern "C" __global__ void rms_norm_f32_to_bf16_kernel(const float* __restrict__ x,
                                                       const uint16_t* __restrict__ w,
                                                       uint16_t* __restrict__ out,
                                                       int rows, int dim, float eps) {
    int row = blockIdx.x;
    if (row >= rows) return;
    const float* xr = x + (size_t)row * dim;
    int lane = threadIdx.x & 31;
    if (!(dim & 7) && !(((uintptr_t)xr | (uintptr_t)w | (uintptr_t)out) & 15)) {
        rms_aligned(xr, w, out + (size_t)row * dim, dim, eps, lane);
        return;
    }
    float ss = 0.0f;
    for (int i = lane; i < dim; i += 32) {
        float v = xr[i];
        ss += v * v;
    }
    ss = warp_sum_xor(ss);
    float inv = rms_inv_dev(ss, eps, dim);
    uint16_t* orow = out + (size_t)row * dim;
    for (int i = lane; i < dim; i += 32) {
        float wv = bf16_to_f32_dev(w[i]);
        orow[i] = f32_to_bf16_bits_dev((xr[i] * inv) * wv);
    }
}

// The engine may update streams in place. Each thread owns disjoint
// columns of all three streams, including on the scalar tail path.
template<class S, class D>
__device__ __forceinline__ void wide_write(
    const S* streams_in, const uint16_t* write_logit, const uint16_t* retention_logit,
    const uint16_t* delta, const uint16_t* extra, D* streams_out,
    int rows, int dim, float max_forget) {
    int row = blockIdx.x, tid = blockIdx.y * blockDim.x + threadIdx.x;
    int step = blockDim.x * gridDim.y;
    if (row >= rows) return;
    float beta[3], rho[3];
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        beta[i] = 2.f * fast_sigmoid(bf16_to_f32_dev(write_logit[i]));
        rho[i] = 1.f - max_forget * fast_sigmoid(-bf16_to_f32_dev(retention_logit[i]));
    }
    size_t off = (size_t)row * dim;
    const S* src = streams_in + off * 3;
    D* dst = streams_out + off * 3;
    delta += off;
    if (extra) extra += off;
    if (!(dim & 7) && !(((uintptr_t)src | (uintptr_t)dst) & (8 * sizeof(S) - 1))
        && !(((uintptr_t)delta | (uintptr_t)extra) & 15)) {
        for (int j = tid * 8; j < dim; j += step * 8) {
            float upd[8], add[8];
            load_vec(delta + j, upd);
            if (extra) {
                load_vec(extra + j, add);
                #pragma unroll
                for (int i = 0; i < 8; ++i) upd[i] += add[i];
            }
            #pragma unroll
            for (int p = 0; p < 3; ++p) {
                float v[8];
                if constexpr (sizeof(S) == 4) {
                    asm("ld.global.v8.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                        : "=f"(v[0]), "=f"(v[1]), "=f"(v[2]), "=f"(v[3]),
                          "=f"(v[4]), "=f"(v[5]), "=f"(v[6]), "=f"(v[7])
                        : "l"(src + p * dim + j));
                } else load_vec(src + p * dim + j, v);
                #pragma unroll
                for (int i = 0; i < 8; ++i) v[i] = fmaf(upd[i], beta[p], rho[p] * v[i]);
                store_vec(dst + p * dim + j, v);
            }
        }
    } else {
        for (int j = tid; j < dim; j += step) {
            float upd = bf16_to_f32_dev(delta[j]);
            if (extra) upd += bf16_to_f32_dev(extra[j]);
            #pragma unroll
            for (int p = 0; p < 3; ++p) {
                int i = p * dim + j;
                float y = fmaf(upd, beta[p], rho[p] * stream_value(src[i]));
                if constexpr (sizeof(D) == 2) dst[i] = f32_to_bf16_bits_dev(y);
                else dst[i] = y;
            }
        }
    }
}

extern "C" __global__ void host_pack_residual_kernel(
    const float* streams, const uint16_t* write, const uint16_t* retention, const uint16_t* delta,
    const uint16_t* logit, const uint16_t* norm, uint16_t* out, uint16_t* dst) {
    wide_read<1, true>(streams, logit, norm, out, nullptr, nullptr, nullptr, gridDim.x, 3072, 1e-5f,
                       dst, write, retention, delta, nullptr);
}

extern "C" __global__ void host_unpack_dual_kernel(
    const uint16_t* src, const uint16_t* write, const uint16_t* retention,
    const uint16_t* delta, const uint16_t* extra, float* streams,
    const uint16_t* logit, const uint16_t* norm, uint16_t* out,
    const uint16_t* logit1, const uint16_t* norm1, uint16_t* out1) {
    wide_read<2, true>(src, logit, norm, out, logit1, norm1, out1, gridDim.x, 3072, 1e-5f,
                       streams, write, retention, delta, extra);
}

extern "C" __global__ void host_unpack_kernel(
    const uint16_t* src, const uint16_t* write, const uint16_t* retention,
    const uint16_t* delta, const uint16_t* extra, float* streams) {
    wide_write(src, write, retention, delta, extra, streams, gridDim.x, 3072, 0.1f);
}

extern "C" __global__ void wide_residual_write_f32_kernel(
    const float* src, const uint16_t* write_logit, const uint16_t* retention_logit,
    const uint16_t* delta, const uint16_t* extra, float* dst,
    int rows, int dim, float max_forget) {
    wide_write(src, write_logit, retention_logit, delta, extra, dst, rows, dim, max_forget);
}

extern "C" __global__ void wide_residual_write_kernel(
    const uint16_t* src, const uint16_t* write_logit, const uint16_t* retention_logit,
    const uint16_t* delta, const uint16_t* extra, uint16_t* dst,
    int rows, int dim, float max_forget) {
    wide_write(src, write_logit, retention_logit, delta, extra, dst, rows, dim, max_forget);
}

// clamped_relu2_inplace on BF16 array (grid-stride).
extern "C" __global__ void clamped_relu2_inplace_kernel(uint16_t* __restrict__ x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    if (!((uintptr_t)x & 15)) {
        int bulk = n / 8;
        for (int j = i; j < bulk; j += stride) {
            float v[8];
            load_vec(x + 8*j, v);
            uint32_t pairs[4];
            #pragma unroll
            for (int t = 0; t < 8; ++t)
                v[t] = 16.f * fast_tanh(fminf(fmaxf(v[t] / 16.f, -10.f), 10.f));
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                uint32_t r;
                asm("cvt.rn.relu.bf16x2.f32 %0, %1, %2;" : "=r"(r)
                    : "f"(v[2*t+1]), "f"(v[2*t]));
                asm("mul.rn.bf16x2 %0, %1, %1;" : "=r"(pairs[t]) : "r"(r));
            }
            reinterpret_cast<uint4*>(x)[j] = make_uint4(pairs[0], pairs[1], pairs[2], pairs[3]);
        }
        i += 8 * bulk;
    }
    for (; i < n; i += stride) {
        float v = bf16_to_f32_dev(x[i]);
        x[i] = f32_to_bf16_bits_dev(clamped_relu2_dev(v));
    }
}

// MTP input construction: out [rows, 6144] = [RMSNorm(embed, w_e, 1e-5) || RMSNorm(target, w_h, 1e-5)]
extern "C" __global__ void mtp_embed_concat_norm_kernel(
    const uint16_t* __restrict__ embed,
    const uint16_t* __restrict__ target,
    const uint16_t* __restrict__ w_e,
    const uint16_t* __restrict__ w_h,
    uint16_t* __restrict__ out,
    int rows, int dim, float eps) {
    int row = blockIdx.x;
    if (row >= rows) return;
    int lane = threadIdx.x & 31;
    const uint16_t* e = embed + (size_t)row * dim;
    const uint16_t* h = target + (size_t)row * dim;
    uint16_t* o = out + (size_t)row * 2 * dim;
    for (int i = blockIdx.y; i < 2; i += gridDim.y) {
        const uint16_t* x = i ? h : e;
        const uint16_t* w = i ? w_h : w_e;
        uint16_t* dst = o + i * dim;
        if (!(dim & 7) && !(((uintptr_t)x | (uintptr_t)w | (uintptr_t)dst) & 15))
            rms_aligned(x, w, dst, dim, eps, lane);
        else
            rms_norm_row_warp(x, w, dst, dim, eps, lane);
    }
}

// RMSNorm, LayerNorm, wide residual read/write, clamped_relu2, MTP pre-norm concat.
#include "common.cuh"

__device__ __forceinline__ float rms_inv_dev(float sumsq, float eps, int dim) {
    return 1.0f / sqrtf(sumsq / (float)dim + eps);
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
extern "C" __global__ void rms_norm_bf16_kernel(const uint16_t* __restrict__ x,
                                                const uint16_t* __restrict__ w,
                                                uint16_t* __restrict__ out,
                                                int rows, int dim, float eps) {
    int row = blockIdx.x;
    if (row >= rows) return;
    int lane = threadIdx.x & 31;
    rms_norm_row_warp(x + (size_t)row * dim, w, out + (size_t)row * dim, dim, eps, lane);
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
    float mean = sum / (float)dim;

    float varsum = 0.0f;
    for (int i = lane; i < dim; i += 32) {
        float d = bf16_to_f32_dev(xr[i]) - mean;
        varsum += d * d;
    }
    varsum = warp_sum_xor(varsum);
    float inv = 1.0f / sqrtf(varsum / (float)dim + eps);

    for (int i = lane; i < dim; i += 32) {
        float d = bf16_to_f32_dev(xr[i]) - mean;
        float y = (d * inv) * bf16_to_f32_dev(w[i]) + bf16_to_f32_dev(b[i]);
        orow[i] = f32_to_bf16_bits_dev(y);
    }
}

// wide_residual_read_norm:
// streams [rows, 3, dim] BF16; read_logit [3] BF16; alpha_i = bf16(sigmoid(r_i));
// mix = sum_i alpha_i * streams[i] in F32; o = bf16(mix) BEFORE RMSNorm;
// out = bf16(o * inv_rms * norm_w). One warp per row.
extern "C" __global__ void wide_residual_read_norm_kernel(
    const uint16_t* __restrict__ streams,
    const uint16_t* __restrict__ read_logit,
    const uint16_t* __restrict__ norm_w,
    uint16_t* __restrict__ out,
    int rows, int dim, float eps) {
    int row = blockIdx.x;
    if (row >= rows) return;
    int lane = threadIdx.x & 31;

    float alpha[3];
    for (int i = 0; i < 3; ++i) {
        float sig = sigmoid_dev(bf16_to_f32_dev(read_logit[i]));
        alpha[i] = bf16_to_f32_dev(f32_to_bf16_bits_dev(sig));
    }
    const uint16_t* base = streams + (size_t)row * 3 * dim;

    float ss = 0.0f;
    for (int j = lane; j < dim; j += 32) {
        float mix = alpha[0] * bf16_to_f32_dev(base[j])
                  + alpha[1] * bf16_to_f32_dev(base[dim + j])
                  + alpha[2] * bf16_to_f32_dev(base[2 * dim + j]);
        float o = bf16_to_f32_dev(f32_to_bf16_bits_dev(mix));
        ss += o * o;
    }
    ss = warp_sum_xor(ss);
    float inv = 1.0f / sqrtf(ss / (float)dim + eps);

    uint16_t* orow = out + (size_t)row * dim;
    for (int j = lane; j < dim; j += 32) {
        float mix = alpha[0] * bf16_to_f32_dev(base[j])
                  + alpha[1] * bf16_to_f32_dev(base[dim + j])
                  + alpha[2] * bf16_to_f32_dev(base[2 * dim + j]);
        float o = bf16_to_f32_dev(f32_to_bf16_bits_dev(mix));
        float wv = bf16_to_f32_dev(norm_w[j]);
        orow[j] = f32_to_bf16_bits_dev((o * inv) * wv);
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
    float ss = 0.0f;
    for (int i = lane; i < dim; i += 32) {
        float v = xr[i];
        ss += v * v;
    }
    ss = warp_sum_xor(ss);
    float inv = 1.0f / sqrtf(ss / (float)dim + eps);
    uint16_t* orow = out + (size_t)row * dim;
    for (int i = lane; i < dim; i += 32) {
        float wv = bf16_to_f32_dev(w[i]);
        orow[i] = f32_to_bf16_bits_dev((xr[i] * inv) * wv);
    }
}

// Siphon-5090 exact FP32-stream wide residual read:
// alpha_i = sigmoid(read_logit_i) F32 (not rounded); mix = sum alpha_i*S_i F32;
// o = bf16(mix); RMSNorm over o with norm_w, eps=1e-5.
// Multi-warp block (256 threads) per row; BF16 o cached in shared memory.
extern "C" __global__ void wide_residual_read_norm_f32_kernel(
    const float* __restrict__ streams,
    const uint16_t* __restrict__ read_logit,
    const uint16_t* __restrict__ norm_w,
    uint16_t* __restrict__ out,
    int rows, int dim, float eps) {
    int row = blockIdx.x;
    if (row >= rows) return;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    int nwarps = (blockDim.x + 31) >> 5;
    __shared__ float s_alpha[3];
    __shared__ float s_part[32];
    __shared__ float s_inv;
    __shared__ float s_o[3072];
    if (tid == 0) {
        for (int i = 0; i < 3; ++i) {
            s_alpha[i] = sigmoid_dev(bf16_to_f32_dev(read_logit[i]));
        }
    }
    __syncthreads();
    float a0 = s_alpha[0], a1 = s_alpha[1], a2 = s_alpha[2];
    const float* base = streams + (size_t)row * 3 * dim;
    float ss = 0.0f;
    for (int j = tid; j < dim; j += blockDim.x) {
        float mix = a0 * base[j] + a1 * base[dim + j] + a2 * base[2 * dim + j];
        float o = bf16_to_f32_dev(f32_to_bf16_bits_dev(mix));
        if (dim <= 3072) s_o[j] = o;
        ss += o * o;
    }
    ss = warp_sum_xor(ss);
    if (lane == 0) s_part[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < nwarps) ? s_part[lane] : 0.0f;
        v = warp_sum_xor(v);
        if (lane == 0) s_inv = 1.0f / sqrtf(v / (float)dim + eps);
    }
    __syncthreads();
    float inv = s_inv;
    uint16_t* orow = out + (size_t)row * dim;
    for (int j = tid; j < dim; j += blockDim.x) {
        float o;
        if (dim <= 3072) {
            o = s_o[j];
        } else {
            float mix = a0 * base[j] + a1 * base[dim + j] + a2 * base[2 * dim + j];
            o = bf16_to_f32_dev(f32_to_bf16_bits_dev(mix));
        }
        orow[j] = f32_to_bf16_bits_dev((o * inv) * bf16_to_f32_dev(norm_w[j]));
    }
}

// Siphon-5090 exact FP32-stream wide residual write:
// wf_i=2*sigmoid(write_logit_i); rf_i=1-max_forget*sigmoid(-retention_logit_i);
// upd = bf16(delta) + optional bf16(extra); S_i = fma(upd, wf_i, S_i * rf_i) in F32.
extern "C" __global__ void wide_residual_write_f32_kernel(
    const float* __restrict__ streams_in,
    const uint16_t* __restrict__ write_logit,
    const uint16_t* __restrict__ retention_logit,
    const uint16_t* __restrict__ delta,
    const uint16_t* __restrict__ extra,
    float* __restrict__ streams_out,
    int rows, int dim, float max_forget) {
    int row = blockIdx.x;
    if (row >= rows) return;
    int tid = threadIdx.x;
    __shared__ float s_beta[3];
    __shared__ float s_rho[3];
    if (tid == 0) {
        for (int i = 0; i < 3; ++i) {
            s_beta[i] = 2.0f * sigmoid_dev(bf16_to_f32_dev(write_logit[i]));
            s_rho[i] = 1.0f - max_forget * sigmoid_dev(-bf16_to_f32_dev(retention_logit[i]));
        }
    }
    __syncthreads();
    float beta0 = s_beta[0], beta1 = s_beta[1], beta2 = s_beta[2];
    float rho0 = s_rho[0], rho1 = s_rho[1], rho2 = s_rho[2];
    const float* sin = streams_in + (size_t)row * 3 * dim;
    float* sout = streams_out + (size_t)row * 3 * dim;
    const uint16_t* drow = delta + (size_t)row * dim;
    const uint16_t* erow = extra ? (extra + (size_t)row * dim) : nullptr;
    for (int j = tid; j < dim; j += blockDim.x) {
        float upd = bf16_to_f32_dev(drow[j]);
        if (erow) upd += bf16_to_f32_dev(erow[j]);
        sout[j] = fmaf(upd, beta0, sin[j] * rho0);
        sout[dim + j] = fmaf(upd, beta1, sin[dim + j] * rho1);
        sout[2 * dim + j] = fmaf(upd, beta2, sin[2 * dim + j] * rho2);
    }
}

// wide_residual_write:
// wide_residual_write:
// beta_i = 2*sigmoid(write_logit_i), rho_i = 1 - max_forget*sigmoid(-retention_logit_i)
// update = bf16(delta) + (extra ? bf16(extra) : 0) in F32
// out_stream[i] = bf16(beta_i * update + rho_i * in_stream[i]).
// streams layout [rows, 3, dim].
extern "C" __global__ void wide_residual_write_kernel(
    const uint16_t* __restrict__ streams_in,
    const uint16_t* __restrict__ write_logit,
    const uint16_t* __restrict__ retention_logit,
    const uint16_t* __restrict__ delta,
    const uint16_t* __restrict__ extra,
    uint16_t* __restrict__ streams_out,
    int rows, int dim, float max_forget) {
    int row = blockIdx.x;
    if (row >= rows) return;
    int lane = threadIdx.x & 31;

    float beta[3], rho[3];
    for (int i = 0; i < 3; ++i) {
        beta[i] = 2.0f * sigmoid_dev(bf16_to_f32_dev(write_logit[i]));
        rho[i] = 1.0f - max_forget * sigmoid_dev(-bf16_to_f32_dev(retention_logit[i]));
    }
    const uint16_t* sin = streams_in + (size_t)row * 3 * dim;
    uint16_t* sout = streams_out + (size_t)row * 3 * dim;
    const uint16_t* drow = delta + (size_t)row * dim;
    const uint16_t* erow = extra ? (extra + (size_t)row * dim) : nullptr;

    for (int j = lane; j < dim; j += 32) {
        float upd = bf16_to_f32_dev(drow[j]);
        if (erow) upd += bf16_to_f32_dev(erow[j]);
        for (int i = 0; i < 3; ++i) {
            float s = bf16_to_f32_dev(sin[i * dim + j]);
            float y = beta[i] * upd + rho[i] * s;
            sout[i * dim + j] = f32_to_bf16_bits_dev(y);
        }
    }
}

// clamped_relu2_inplace on BF16 array (grid-stride).
extern "C" __global__ void clamped_relu2_inplace_kernel(uint16_t* __restrict__ x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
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
    rms_norm_row_warp(e, w_e, o, dim, eps, lane);
    rms_norm_row_warp(h, w_h, o + dim, dim, eps, lane);
}

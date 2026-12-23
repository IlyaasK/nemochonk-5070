// Bare-metal Blackwell sm_120a (RTX 5070 GB205) kernels for:
//   - LoyalAI/Underdog-Bark-3.0-Pro  (BF16 Parakeet-TDT-0.6B)
//   - LoyalAI/Underdog-Bark-3.0-Plus (model.bark lossless 4-bit-code+BF16-LUT levels2)
//
// Compile flags: -O3 -arch=sm_120a -cubin (NO --use_fast_math!)
// Hard gates: STACK:0, LOCAL:0, BAD_SPILLS=0 on EVERY kernel.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>

// ---------------------------------------------------------------------------
// sm_120a PTX Primitives (verified in mfu_research_sm120_playbook.md)
// ---------------------------------------------------------------------------

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
    return (uint32_t)__cvta_generic_to_shared(p);
}

__device__ __forceinline__ void ld_pin_256(uint32_t r[8], const void* p) {
    asm("ld.global.L1::evict_last.L2::evict_last.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
        : "=r"(r[0]),"=r"(r[1]),"=r"(r[2]),"=r"(r[3]),
          "=r"(r[4]),"=r"(r[5]),"=r"(r[6]),"=r"(r[7])
        : "l"(p));
}

__device__ __forceinline__ uint64_t pol_l2_last() {
    uint64_t p;
    asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p));
    return p;
}

__device__ __forceinline__ uint4 ld_pin_128(const void* p, uint64_t policy) {
    uint4 v;
    asm("ld.global.ca.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
        : "=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w)
        : "l"(p), "l"(policy));
    return v;
}

__device__ __forceinline__ void cp_async_ca_16(void* dst_smem, const void* src_gmem, bool valid) {
    uint32_t s = smem_u32(dst_smem);
    uint32_t bytes = valid ? 16u : 0u;
    asm volatile(
        "cp.async.ca.shared.global [%0], [%1], 16, %2;"
        :: "r"(s), "l"(src_gmem), "r"(bytes) : "memory");
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait_group() {
    asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory");
}

__device__ __forceinline__ void mma_bf16_m16n8k16(
    float d[4], const uint32_t a[4], const uint32_t b[2]
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]));
}

template <uint16_t BID>
__device__ __forceinline__ void mma_mxfp8_1x_m16n8k32(
    float d[4], const uint32_t a[4], const uint32_t b[2], uint32_t sa, uint32_t sb
) {
    constexpr uint16_t ZERO = 0;
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%12,%13}, {%11}, {%12,%13};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "r"(sa), "r"(sb),
          "h"(BID), "h"(ZERO));
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t r[4], const void* smem_ptr) {
    uint32_t addr = smem_u32(smem_ptr);
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x2(uint32_t r[2], const void* smem_ptr) {
    uint32_t addr = smem_u32(smem_ptr);
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
        : "=r"(r[0]), "=r"(r[1]) : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x2_trans(uint32_t r[2], const void* smem_ptr) {
    uint32_t addr = smem_u32(smem_ptr);
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
        : "=r"(r[0]), "=r"(r[1]) : "r"(addr));
}

__device__ __forceinline__ float fast_exp2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float fast_tanh(float x) {
    float y;
    asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float fast_sigmoid(float x) {
    return fmaf(0.5f, fast_tanh(0.5f * x), 0.5f);
}

__device__ __forceinline__ float fast_silu(float x) {
    return x * fast_sigmoid(x);
}

__device__ __forceinline__ uint32_t pack_bf16x2(float a, float b) {
    __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&v);
}

__device__ __forceinline__ uint32_t pack_4xf32_to_e4m3(float a, float b, float c, float d) {
    uint32_t out;
    asm("{ .reg .b16 lo, hi;\n"
        "  cvt.rn.satfinite.e4m3x2.f32 lo, %2, %1;\n"
        "  cvt.rn.satfinite.e4m3x2.f32 hi, %4, %3;\n"
        "  mov.b32 %0, {lo, hi}; }"
        : "=r"(out) : "f"(a), "f"(b), "f"(c), "f"(d));
    return out;
}

__device__ __forceinline__ uint32_t ue8m0_from_absmax(float amax) {
    // E4M3 max finite value is 448.0f; pick smallest power-of-2 scale >= amax / 448.0f.
    float target = amax * (1.0f / 448.0f);
    if (!(target > 0.0f)) return 127u; // 2^0 = 1.0 for zero block
    uint32_t bits = __float_as_uint(target);
    uint32_t exp = (bits >> 23) & 0xFFu;
    if (bits & 0x007FFFFFu) exp += 1u;
    if (exp < 1u) exp = 1u;
    if (exp > 253u) exp = 253u; // keep 254 - exp >= 1 so inv_s is a normal float32
    return exp;
}

// 64B XOR swizzle index (in 16B / uint4 units) for rows of 4 uint4 chunks (64 B).
__device__ __forceinline__ int swz64_u4(int r, int c) {
    return (r << 2) | (c ^ ((r >> 1) & 3));
}

// 128B XOR swizzle index (in 16B / uint4 units) for rows of 8 uint4 chunks (128 B).
__device__ __forceinline__ int swz128_u4(int r, int c) {
    return (r << 3) | (c ^ (r & 7));
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, m);
    return v;
}

__device__ __forceinline__ float block_reduce_sum(float v, float smem_red[8]) {
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    int nw = blockDim.x >> 5;
    v = warp_reduce_sum(v);
    if (lane == 0) smem_red[wid] = v;
    __syncthreads();
    if (wid == 0) {
        float x = (lane < nw) ? smem_red[lane] : 0.0f;
        x = warp_reduce_sum(x);
        if (lane == 0) smem_red[0] = x;
    }
    __syncthreads();
    return smem_red[0];
}

// ---------------------------------------------------------------------------
// 0. GPU Log-Mel Spectrogram Frontend (exact match to ParakeetFeatureExtractor)
// ---------------------------------------------------------------------------

extern "C" __global__ void bark_stft_mel_kernel(
    const float* __restrict__ pcm,
    int raw_samples,
    int pad_leading,
    const float* __restrict__ window,
    const float* __restrict__ tw_re,
    const float* __restrict__ tw_im,
    const float* __restrict__ mel_filters,
    float* __restrict__ out_mel,
    int n_frames,
    int valid_frames
) {
    int t = blockIdx.x;
    if (t >= n_frames) return;
    int tid = threadIdx.x;
    if (t >= valid_frames) {
        if (tid < 128) out_mel[(size_t)t * 128 + tid] = 0.0f;
        return;
    }

    __shared__ float s_re[512];
    __shared__ float s_im[512];
    __shared__ float s_pow[257];

    int total_len = pad_leading + raw_samples;
    int base = t * 160;
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        int i = tid + p * 256;
        int src = base + i - 256;
        float x = 0.0f;
        if (src >= 0 && src < total_len) {
            int ri = src - pad_leading;
            if (ri >= 0 && ri < raw_samples) {
                float cur = pcm[ri];
                float prev = (src == 0) ? 0.0f : ((ri > 0) ? pcm[ri - 1] : 0.0f);
                x = (src == 0) ? cur : fmaf(-0.97f, prev, cur);
            }
        }
        int br = __brev(i) >> 23;
        s_re[br] = x * window[i];
        s_im[br] = 0.0f;
    }
    __syncthreads();

    int tw_off = 0;
    #pragma unroll
    for (int stage = 0; stage < 9; ++stage) {
        int half = 1 << stage;
        int mask = half - 1;
        int k = tid & mask;
        int group = tid >> stage;
        int i0 = (group << (stage + 1)) + k;
        int i1 = i0 + half;
        float wr = tw_re[tw_off + k];
        float wi = tw_im[tw_off + k];
        float r1 = s_re[i1], im1 = s_im[i1];
        float tr = fmaf(wr, r1, -wi * im1);
        float ti = fmaf(wr, im1, wi * r1);
        float r0 = s_re[i0], im0 = s_im[i0];
        s_re[i0] = r0 + tr;
        s_im[i0] = im0 + ti;
        s_re[i1] = r0 - tr;
        s_im[i1] = im0 - ti;
        tw_off += half;
        __syncthreads();
    }

    {
        float r = s_re[tid], ii = s_im[tid];
        s_pow[tid] = fmaf(r, r, ii * ii);
        if (tid == 0) {
            float r2 = s_re[256], i2 = s_im[256];
            s_pow[256] = fmaf(r2, r2, i2 * i2);
        }
    }
    __syncthreads();

    if (tid < 128) {
        const float* wrow = mel_filters + tid * 257;
        float acc = 0.0f;
        for (int k = 0; k < 257; ++k) acc = fmaf(s_pow[k], wrow[k], acc);
        out_mel[(size_t)t * 128 + tid] = logf(acc + (1.0f / 16777216.0f));
    }
}

extern "C" __global__ void bark_mel_norm_kernel(
    float* __restrict__ mel,
    int valid_frames
) {
    int m = blockIdx.x;
    if (m >= 128 || valid_frames <= 0) return;
    __shared__ float smem_red[8];
    float sum = 0.0f;
    for (int t = threadIdx.x; t < valid_frames; t += blockDim.x) {
        sum += mel[(size_t)t * 128 + m];
    }
    float mean = block_reduce_sum(sum, smem_red) / (float)valid_frames;

    float vsum = 0.0f;
    for (int t = threadIdx.x; t < valid_frames; t += blockDim.x) {
        float d = mel[(size_t)t * 128 + m] - mean;
        vsum = fmaf(d, d, vsum);
    }
    float denom = (float)((valid_frames > 1) ? (valid_frames - 1) : 1);
    float inv_std = 1.0f / (sqrtf(block_reduce_sum(vsum, smem_red) / denom) + 1e-5f);
    for (int t = threadIdx.x; t < valid_frames; t += blockDim.x) {
        mel[(size_t)t * 128 + m] = (mel[(size_t)t * 128 + m] - mean) * inv_std;
    }
}

// ---------------------------------------------------------------------------
// 1. Subsampling Conv2D Frontend (dw_striding, 8x downsample, [T, C, F] layout)
// ---------------------------------------------------------------------------

// layers.0: Conv2d(1 -> 256, k=3x3, s=2, p=1) + bias + mask + ReLU
// Input: mel[T_mel, 128] f32 (valid frames t < valid_mel; padded zeros beyond)
// Output: out[T1, 256, 64] bf16
extern "C" __global__ void bark_subsampling_conv0_relu_kernel(
    const float* __restrict__ mel,
    const __nv_bfloat16* __restrict__ weight, // [256, 9]
    const __nv_bfloat16* __restrict__ bias,   // [256]
    __nv_bfloat16* __restrict__ out,          // [T1, 256, 64]
    int T_mel,
    int valid_mel,
    int T1,
    int valid_t1
) {
    int total = T1 * 256 * 64;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int b = blockIdx.y;
    mel += (size_t)b * T_mel * 128;
    out += (size_t)b * total;
    int f = idx & 63;
    int cf = idx >> 6;
    int c = cf & 255;
    int t = cf >> 8;
    if (t >= valid_t1) {
        out[idx] = __float2bfloat16_rn(0.0f);
        return;
    }
    const __nv_bfloat16* wc = weight + c * 9;
    float acc = __bfloat162float(bias[c]);
    int t0 = t * 2 - 1;
    int f0 = f * 2 - 1;
    #pragma unroll
    for (int kt = 0; kt < 3; ++kt) {
        int ti = t0 + kt;
        if (ti >= 0 && ti < valid_mel && ti < T_mel) {
            const float* mrow = mel + ti * 128;
            #pragma unroll
            for (int kf = 0; kf < 3; ++kf) {
                int fi = f0 + kf;
                if (fi >= 0 && fi < 128) {
                    acc = fmaf(mrow[fi], __bfloat162float(wc[kt * 3 + kf]), acc);
                }
            }
        }
    }
    out[idx] = __float2bfloat16_rn(acc > 0.0f ? acc : 0.0f);
}

// Depthwise Conv2d(C -> C, groups=C, k=3x3, s=2, p=1) + bias + mask (no ReLU)
// Input: [Tin, C, Fin] bf16 -> Output: [Tout, C, Fout] bf16 (Fout = Fin / 2)
extern "C" __global__ void bark_subsampling_dw_conv_kernel(
    const __nv_bfloat16* __restrict__ inp,
    const __nv_bfloat16* __restrict__ weight, // [C, 9]
    const __nv_bfloat16* __restrict__ bias,   // [C]
    __nv_bfloat16* __restrict__ out,
    int C,
    int Tin,
    int valid_in,
    int Fin,
    int Tout,
    int valid_out,
    int Fout
) {
    int total = Tout * C * Fout;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int b = blockIdx.y;
    inp += (size_t)b * Tin * C * Fin;
    out += (size_t)b * total;
    int fo = idx % Fout;
    int tmp = idx / Fout;
    int c = tmp % C;
    int to = tmp / C;
    if (to >= valid_out) {
        out[idx] = __float2bfloat16_rn(0.0f);
        return;
    }
    const __nv_bfloat16* wc = weight + c * 9;
    float acc = __bfloat162float(bias[c]);
    int t0 = to * 2 - 1;
    int f0 = fo * 2 - 1;
    #pragma unroll
    for (int kt = 0; kt < 3; ++kt) {
        int ti = t0 + kt;
        if (ti >= 0 && ti < valid_in && ti < Tin) {
            const __nv_bfloat16* row = inp + (ti * C + c) * Fin;
            #pragma unroll
            for (int kf = 0; kf < 3; ++kf) {
                int fi = f0 + kf;
                if (fi >= 0 && fi < Fin) {
                    acc = fmaf(__bfloat162float(row[fi]), __bfloat162float(wc[kt * 3 + kf]), acc);
                }
            }
        }
    }
    out[idx] = __float2bfloat16_rn(acc);
}

// Pointwise Conv2d(C -> C, k=1x1) + bias + mask + ReLU on [T, C, F] layout
extern "C" __global__ void bark_subsampling_pw_relu_kernel(
    const __nv_bfloat16* __restrict__ inp,    // [T, C, F]
    const __nv_bfloat16* __restrict__ weight, // [C, C]
    const __nv_bfloat16* __restrict__ bias,   // [C]
    __nv_bfloat16* __restrict__ out,          // [T, C, F]
    int C,
    int T,
    int valid_t,
    int F
) {
    int total = T * C * F;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int b = blockIdx.y;
    inp += (size_t)b * total;
    out += (size_t)b * total;
    int f = idx % F;
    int tmp = idx / F;
    int co = tmp % C;
    int t = tmp / C;
    if (t >= valid_t) {
        out[idx] = __float2bfloat16_rn(0.0f);
        return;
    }
    const __nv_bfloat16* wrow = weight + co * C;
    const __nv_bfloat16* xbase = inp + t * C * F + f;
    float acc = __bfloat162float(bias[co]);
    for (int ci = 0; ci < C; ++ci) {
        acc = fmaf(__bfloat162float(xbase[ci * F]), __bfloat162float(wrow[ci]), acc);
    }
    out[idx] = __float2bfloat16_rn(acc > 0.0f ? acc : 0.0f);
}

// Fast transpose helpers so subsampling pointwise Conv2d (k=1x1) runs on HMMA Tensor Cores!
// [T, C, F] -> [T, F, C] bf16
extern "C" __global__ void bark_tcf_to_tfc_bf16_kernel(
    const __nv_bfloat16* __restrict__ inp,
    __nv_bfloat16* __restrict__ out,
    int T, int C, int F
) {
    int total = T * C * F;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int b = blockIdx.y;
    inp += (size_t)b * total;
    out += (size_t)b * total;
    int f = idx % F;
    int tmp = idx / F;
    int c = tmp % C;
    int t = tmp / C;
    out[((size_t)t * F + f) * C + c] = inp[idx];
}

// [T, F, C] + bias[C] + mask(t < valid_t) + ReLU -> [T, C, F] bf16
extern "C" __global__ void bark_tfc_to_tcf_bias_relu_bf16_kernel(
    const __nv_bfloat16* __restrict__ inp,
    const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ out,
    int T, int valid_t, int C, int F
) {
    int total = T * C * F;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int b = blockIdx.y;
    inp += (size_t)b * total;
    out += (size_t)b * total;
    int f = idx % F;
    int tmp = idx / F;
    int c = tmp % C;
    int t = tmp / C;
    if (t >= valid_t) {
        out[idx] = __float2bfloat16_rn(0.0f);
        return;
    }
    float v = __bfloat162float(inp[((size_t)t * F + f) * C + c]) + __bfloat162float(bias[c]);
    out[idx] = __float2bfloat16_rn(v > 0.0f ? v : 0.0f);
}

// ---------------------------------------------------------------------------
// 2. Relative Positional Embedding (Transformer-XL interleaved sin/cos)
// ---------------------------------------------------------------------------

// Output: pos_emb[2*T - 1, D] bf16 where position_ids[p] = (T - 1) - p,
// pos_emb[p, 2*i] = sin(pos * inv_freq[i]), pos_emb[p, 2*i+1] = cos(pos * inv_freq[i]).
extern "C" __global__ void bark_rel_pos_embed_kernel(
    const float* __restrict__ inv_freq, // [D/2]
    __nv_bfloat16* __restrict__ out,    // [2*T - 1, D]
    int T,
    int D
) {
    int half_d = D >> 1;
    int n_pos = 2 * T - 1;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_pos * half_d) return;
    int p = idx / half_d;
    int i = idx - p * half_d;
    float pos = (float)((T - 1) - p);
    float ang = pos * inv_freq[i];
    float s, c;
    __sincosf(ang, &s, &c);
    reinterpret_cast<uint32_t*>(out)[idx] = pack_bf16x2(s, c);
}

// ---------------------------------------------------------------------------
// 3. Fused LayerNorm, Residual+LayerNorm, GLU+Mask, DepthwiseConv+BN+SiLU
// ---------------------------------------------------------------------------

extern "C" __global__ void bark_layernorm_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ gamma,
    const __nv_bfloat16* __restrict__ beta,
    __nv_bfloat16* __restrict__ out,
    int rows,
    int D,
    float eps
) {
    int row = blockIdx.x;
    if (row >= rows) return;
    __shared__ float smem_red[8];
    const __nv_bfloat16* xr = x + (size_t)row * D;
    __nv_bfloat16* orow = out + (size_t)row * D;

    float sum = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        sum += __bfloat162float(xr[i]);
    }
    float mean = block_reduce_sum(sum, smem_red) / (float)D;

    float vsum = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float d = __bfloat162float(xr[i]) - mean;
        vsum = fmaf(d, d, vsum);
    }
    float inv_std = rsqrtf(block_reduce_sum(vsum, smem_red) / (float)D + eps);

    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float v = (__bfloat162float(xr[i]) - mean) * inv_std;
        v = fmaf(v, __bfloat162float(gamma[i]), __bfloat162float(beta[i]));
        orow[i] = __float2bfloat16_rn(v);
    }
}

// Fused: x[row] = x[row] + scale * y[row]; norm_out[row] = LayerNorm(x[row], gamma, beta).
// Halves DRAM/L2 traffic between every Conformer sub-block!
extern "C" __global__ void bark_residual_scale_layernorm_bf16_kernel(
    __nv_bfloat16* x,
    const __nv_bfloat16* __restrict__ y,
    const __nv_bfloat16* __restrict__ gamma,
    const __nv_bfloat16* __restrict__ beta,
    __nv_bfloat16* norm_out,
    int rows,
    int D,
    float scale,
    float eps
) {
    int row = blockIdx.x;
    if (row >= rows) return;
    __shared__ float smem_red[8];
    __nv_bfloat16* xr = x + (size_t)row * D;
    const __nv_bfloat16* yr = y + (size_t)row * D;
    __nv_bfloat16* orow = norm_out + (size_t)row * D;

    float sum = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float xv = fmaf(scale, __bfloat162float(yr[i]), __bfloat162float(xr[i]));
        xr[i] = __float2bfloat16_rn(xv);
        sum += xv;
    }
    float mean = block_reduce_sum(sum, smem_red) / (float)D;

    float vsum = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float d = __bfloat162float(xr[i]) - mean;
        vsum = fmaf(d, d, vsum);
    }
    float inv_std = rsqrtf(block_reduce_sum(vsum, smem_red) / (float)D + eps);

    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float v = (__bfloat162float(xr[i]) - mean) * inv_std;
        v = fmaf(v, __bfloat162float(gamma[i]), __bfloat162float(beta[i]));
        orow[i] = __float2bfloat16_rn(v);
    }
}

// Residual update only (used when chaining into final LN without extra writeback).
extern "C" __global__ void bark_residual_scale_add_bf16_kernel(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ y,
    int n,
    float scale
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float xv = fmaf(scale, __bfloat162float(y[i]), __bfloat162float(x[i]));
    x[i] = __float2bfloat16_rn(xv);
}

// GLU + valid-frame mask: u[T, 2*C] -> g[T, C]
extern "C" __global__ void bark_glu_mask_bf16_kernel(
    const __nv_bfloat16* __restrict__ u,
    __nv_bfloat16* __restrict__ g,
    int T,
    int valid_t,
    int C
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * C) return;
    int bi = blockIdx.y;
    u += (size_t)bi * T * (2 * C);
    g += (size_t)bi * T * C;
    int t = idx / C;
    int c = idx - t * C;
    if (t >= valid_t) {
        g[idx] = __float2bfloat16_rn(0.0f);
        return;
    }
    const __nv_bfloat16* ur = u + (size_t)t * (2 * C);
    float a = __bfloat162float(ur[c]);
    float b = __bfloat162float(ur[c + C]);
    g[idx] = __float2bfloat16_rn(a * fast_sigmoid(b));
}

// Fused Depthwise Conv1d (k=9, pad=4, groups=C) + folded BatchNorm1d + SiLU!
// Input/output: [T, C] bf16 (zero-padded outside [0, valid_t)).
// bn_scale[c] = gamma[c] / sqrt(running_var[c] + 1e-5)
// bn_bias[c]  = beta[c] - running_mean[c] * bn_scale[c]
extern "C" __global__ void bark_conv_dw_bn_silu_bf16_kernel(
    const __nv_bfloat16* __restrict__ inp,
    const __nv_bfloat16* __restrict__ dw_w, // [C, K]
    const float* __restrict__ bn_scale,     // [C]
    const float* __restrict__ bn_bias,      // [C]
    __nv_bfloat16* __restrict__ out,        // [T, C]
    int T,
    int valid_t,
    int C,
    int K
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * C) return;
    int b = blockIdx.y;
    inp += (size_t)b * T * C;
    out += (size_t)b * T * C;
    int t = idx / C;
    int c = idx - t * C;
    int pad = K >> 1;
    float acc = 0.0f;
    const __nv_bfloat16* wc = dw_w + c * K;
    for (int k = 0; k < K; ++k) {
        int ti = t + k - pad;
        if (ti >= 0 && ti < valid_t && ti < T) {
            acc = fmaf(__bfloat162float(inp[(size_t)ti * C + c]), __bfloat162float(wc[k]), acc);
        }
    }
    float bn = fmaf(acc, bn_scale[c], bn_bias[c]);
    out[idx] = __float2bfloat16_rn(fast_silu(bn));
}

// ---------------------------------------------------------------------------
// 4. High-MFU BF16 HMMA GEMM (m16n8k16, 64B XOR-swizzled SMEM, cp.async.ca)
//    C[M, N] = act(A[M, K] @ B[N, K]^T + bias[N])
//    ACT: 0=none, 1=SiLU, 2=bias, 3=bias+SiLU
// ---------------------------------------------------------------------------

template <int BM, int BN, int WM, int WN, int STAGES>
__device__ __forceinline__ void bf16_gemm_hmma_body(
    const __nv_bfloat16* __restrict__ A,
    const __nv_bfloat16* __restrict__ B,
    const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ C,
    int M, int N, int K, int act,
    uint4* sA, uint4* sB
) {
    constexpr int BK = 32;            // 64B per row = 4 uint4 chunks
    constexpr int WARPS = WM * WN;
    constexpr int THREADS = WARPS * 32;
    constexpr int MT = BM / (WM * 16); // m16 tiles per warp
    constexpr int NT = BN / (WN * 8);  // n8 tiles per warp
    constexpr int A_STAGE_U4 = BM * 4;
    constexpr int B_STAGE_U4 = BN * 4;

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int wm = (wid / WN) * (BM / WM);
    int wn = (wid % WN) * (BN / WN);

    // L2-swizzled CTA ordering (stripe=8) to maximize B-tile L2 reuse.
    int grid_n = (N + BN - 1) / BN;
    int grid_m = (M + BM - 1) / BM;
    int bm, bn;
    if (grid_m >= 2 && grid_n >= 8) {
        int id = blockIdx.x;
        constexpr int STRIPE = 8;
        int group = id / (STRIPE * grid_n);
        int m_start = group * STRIPE;
        int grp_h = min(STRIPE, grid_m - m_start);
        int local = id - group * STRIPE * grid_n;
        bm = (m_start + (local % grp_h)) * BM;
        bn = (local / grp_h) * BN;
    } else {
        bm = blockIdx.y * BM;
        bn = blockIdx.x * BN;
    }
    if (bm >= M || bn >= N) return;

    float acc[MT][NT][4];
    #pragma unroll
    for (int i = 0; i < MT; ++i)
        #pragma unroll
        for (int j = 0; j < NT; ++j) {
            acc[i][j][0] = 0.0f; acc[i][j][1] = 0.0f;
            acc[i][j][2] = 0.0f; acc[i][j][3] = 0.0f;
        }

    int k_tiles = (K + BK - 1) / BK;

    auto issue_stage = [&](int kt, int st) {
        int k0 = kt * BK;
        uint4* sa_st = sA + st * A_STAGE_U4;
        uint4* sb_st = sB + st * B_STAGE_U4;
        #pragma unroll
        for (int idx = tid; idx < A_STAGE_U4; idx += THREADS) {
            int r = idx >> 2;
            int c = idx & 3;
            int gm = bm + r;
            int gk = k0 + c * 8;
            bool ok = (gm < M) && (gk < K);
            cp_async_ca_16(&sa_st[swz64_u4(r, c)], A + (size_t)(ok ? gm : 0) * K + (ok ? gk : 0), ok);
        }
        #pragma unroll
        for (int idx = tid; idx < B_STAGE_U4; idx += THREADS) {
            int r = idx >> 2;
            int c = idx & 3;
            int gn = bn + r;
            int gk = k0 + c * 8;
            bool ok = (gn < N) && (gk < K);
            cp_async_ca_16(&sb_st[swz64_u4(r, c)], B + (size_t)(ok ? gn : 0) * K + (ok ? gk : 0), ok);
        }
        cp_async_commit();
    };

    // Prime pipeline.
    #pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < k_tiles) issue_stage(s, s);
        else cp_async_commit();
    }

    int r_a = lane & 15;
    int c_a_off = (lane >> 4) & 1;
    int r_b = lane & 7;
    int c_b_off = (lane >> 3) & 1;

    for (int kt = 0; kt < k_tiles; ++kt) {
        int next_kt = kt + STAGES - 1;
        if (next_kt < k_tiles) issue_stage(next_kt, next_kt % STAGES);
        else cp_async_commit();

        cp_async_wait_group<STAGES - 1>();
        __syncthreads();

        int st = kt % STAGES;
        const uint4* sa_st = sA + st * A_STAGE_U4;
        const uint4* sb_st = sB + st * B_STAGE_U4;

        #pragma unroll
        for (int ksub = 0; ksub < 2; ++ksub) {
            uint32_t a_frag[MT][4];
            uint32_t b_frag[NT][2];
            #pragma unroll
            for (int i = 0; i < MT; ++i) {
                int ra = wm + i * 16 + r_a;
                int ca = ksub * 2 + c_a_off;
                ldmatrix_x4(a_frag[i], &sa_st[swz64_u4(ra, ca)]);
            }
            #pragma unroll
            for (int j = 0; j < NT; ++j) {
                int rb = wn + j * 8 + r_b;
                int cb = ksub * 2 + c_b_off;
                ldmatrix_x2(b_frag[j], &sb_st[swz64_u4(rb, cb)]);
            }
            #pragma unroll
            for (int i = 0; i < MT; ++i) {
                #pragma unroll
                for (int j = 0; j < NT; ++j) {
                    mma_bf16_m16n8k16(acc[i][j], a_frag[i], b_frag[j]);
                }
            }
        }
        __syncthreads();
    }

    int g = lane >> 2;
    int t = lane & 3;
    #pragma unroll
    for (int i = 0; i < MT; ++i) {
        int r0 = bm + wm + i * 16 + g;
        int r1 = r0 + 8;
        #pragma unroll
        for (int j = 0; j < NT; ++j) {
            int c0 = bn + wn + j * 8 + t * 2;
            float b0 = 0.0f, b1 = 0.0f;
            if ((act == 2 || act == 3) && bias != nullptr) {
                if (c0 < N) b0 = __bfloat162float(bias[c0]);
                if (c0 + 1 < N) b1 = __bfloat162float(bias[c0 + 1]);
            }
            auto ep = [act](float v, float bv) -> float {
                if (act == 2 || act == 3) v += bv;
                if (act == 1 || act == 3) v = fast_silu(v);
                return v;
            };
            if (r0 < M && c0 + 1 < N) {
                *reinterpret_cast<uint32_t*>(C + (size_t)r0 * N + c0) =
                    pack_bf16x2(ep(acc[i][j][0], b0), ep(acc[i][j][1], b1));
            } else if (r0 < M && c0 < N) {
                C[(size_t)r0 * N + c0] = __float2bfloat16_rn(ep(acc[i][j][0], b0));
            }
            if (r1 < M && c0 + 1 < N) {
                *reinterpret_cast<uint32_t*>(C + (size_t)r1 * N + c0) =
                    pack_bf16x2(ep(acc[i][j][2], b0), ep(acc[i][j][3], b1));
            } else if (r1 < M && c0 < N) {
                C[(size_t)r1 * N + c0] = __float2bfloat16_rn(ep(acc[i][j][2], b0));
            }
        }
    }
}

// 128x128x32 (8 warps = 256t, 3 stages = 48 KiB dynamic SMEM, 1D swizzled grid when M>=2, N>=8)
extern "C" __global__ __launch_bounds__(256, 2) void bark_bf16_gemm_128x128_kernel(
    const __nv_bfloat16* __restrict__ A,
    const __nv_bfloat16* __restrict__ B,
    const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ C,
    int M, int N, int K, int act
) {
    extern __shared__ __align__(16) uint4 dyn_smem[];
    uint4* sA = dyn_smem;
    uint4* sB = dyn_smem + 3 * 128 * 4;
    bf16_gemm_hmma_body<128, 128, 4, 2, 3>(A, B, bias, C, M, N, K, act, sA, sB);
}

// 64x64x32 (4 warps = 128t, 3 stages = 24 KiB SMEM -> fills all 48 SMs on short clips!)
extern "C" __global__ __launch_bounds__(128, 2) void bark_bf16_gemm_64x64_kernel(
    const __nv_bfloat16* __restrict__ A,
    const __nv_bfloat16* __restrict__ B,
    const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ C,
    int M, int N, int K, int act
) {
    __shared__ __align__(16) uint4 sA[3 * 64 * 4];
    __shared__ __align__(16) uint4 sB[3 * 64 * 4];
    bf16_gemm_hmma_body<64, 64, 2, 2, 3>(A, B, bias, C, M, N, K, act, sA, sB);
}

// ---------------------------------------------------------------------------
// 5. Lossless Underdog-Bark-3.0-Plus levels2 GEMM (4-bit nibbles + BF16 LUT8 -> HMMA)
//    2-stage cp.async A + fast nibble decode B + L2-swizzled tiles!
// ---------------------------------------------------------------------------

template <int BM, int BN, int WM, int WN>
__device__ __forceinline__ void levels2_gemm_hmma_v2_body(
    const __nv_bfloat16* __restrict__ A,
    const uint8_t* __restrict__ W_codes,
    const uint16_t* __restrict__ W_lut8,
    __nv_bfloat16* __restrict__ C,
    int M, int N, int K, int act,
    uint4* sA, uint4* sB, uint32_t* sLut32
) {
    constexpr int BK = 32;
    constexpr int THREADS = WM * WN * 32;
    constexpr int MT = BM / (WM * 16);
    constexpr int NT = BN / (WN * 8);
    constexpr int A_U4 = BM * 4;
    constexpr int B_U4 = BN * 4;

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int wm = (wid / WN) * (BM / WM);
    int wn = (wid % WN) * (BN / WN);
    int grid_n = (N + BN - 1) / BN;
    int grid_m = (M + BM - 1) / BM;
    int bm, bn;
    if (grid_m >= 2 && grid_n >= 8) {
        int id = blockIdx.x;
        constexpr int STRIPE = 8;
        int group = id / (STRIPE * grid_n);
        int m_start = group * STRIPE;
        int grp_h = min(STRIPE, grid_m - m_start);
        int local = id - group * STRIPE * grid_n;
        bm = (m_start + (local % grp_h)) * BM;
        bn = (local / grp_h) * BN;
    } else {
        bm = blockIdx.y * BM;
        bn = blockIdx.x * BN;
    }
    if (bm >= M || bn >= N) return;

    // Preload per-row BF16 LUT8 into SMEM as uint32_t (zero bank-stride aliasing!).
    for (int r = tid; r < BN; r += THREADS) {
        int gn = bn + r;
        uint32_t* dst = sLut32 + r * 8;
        if (gn < N) {
            uint4 luv = *reinterpret_cast<const uint4*>(W_lut8 + (size_t)gn * 8);
            dst[0] = luv.x & 0xFFFFu; dst[1] = luv.x >> 16;
            dst[2] = luv.y & 0xFFFFu; dst[3] = luv.y >> 16;
            dst[4] = luv.z & 0xFFFFu; dst[5] = luv.z >> 16;
            dst[6] = luv.w & 0xFFFFu; dst[7] = luv.w >> 16;
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) dst[i] = 0u;
        }
    }
    __syncthreads();

    float acc[MT][NT][4];
    #pragma unroll
    for (int i = 0; i < MT; ++i)
        #pragma unroll
        for (int j = 0; j < NT; ++j) {
            acc[i][j][0] = 0.0f; acc[i][j][1] = 0.0f;
            acc[i][j][2] = 0.0f; acc[i][j][3] = 0.0f;
        }

    int k_tiles = (K + BK - 1) / BK;
    int half_k = K >> 1;
    int r_a = lane & 15;
    int c_a_off = (lane >> 4) & 1;
    int r_b = lane & 7;
    int c_b_off = (lane >> 3) & 1;

    auto load_stage = [&](int kt, int st) {
        int k0 = kt * BK;
        uint4* sa_st = sA + st * A_U4;
        uint4* sb_st = sB + st * B_U4;
        #pragma unroll
        for (int idx = tid; idx < A_U4; idx += THREADS) {
            int r = idx >> 2, c = idx & 3;
            int gm = bm + r, gk = k0 + c * 8;
            bool ok = (gm < M) && (gk < K);
            cp_async_ca_16(&sa_st[swz64_u4(r, c)], A + (size_t)(ok ? gm : 0) * K + (ok ? gk : 0), ok);
        }
        cp_async_commit();
        #pragma unroll
        for (int idx = tid; idx < B_U4; idx += THREADS) {
            int r = idx >> 2, c = idx & 3;
            int gn = bn + r, gk = k0 + c * 8;
            uint4 val = {0u, 0u, 0u, 0u};
            if (gn < N && gk < K) {
                const uint32_t* lut = sLut32 + r * 8;
                uint32_t packed = *reinterpret_cast<const uint32_t*>(
                    W_codes + (size_t)gn * half_k + (gk >> 1));
                uint32_t w0 = lut[packed & 7u] | (lut[(packed >> 4) & 7u] << 16);
                uint32_t w1 = lut[(packed >> 8) & 7u] | (lut[(packed >> 12) & 7u] << 16);
                uint32_t w2 = lut[(packed >> 16) & 7u] | (lut[(packed >> 20) & 7u] << 16);
                uint32_t w3 = lut[(packed >> 24) & 7u] | (lut[(packed >> 28) & 7u] << 16);
                val = make_uint4(w0, w1, w2, w3);
            }
            sb_st[swz64_u4(r, c)] = val;
        }
    };

    if (k_tiles > 0) load_stage(0, 0);
    for (int kt = 0; kt < k_tiles; ++kt) {
        cp_async_wait_group<0>();
        __syncthreads();
        int st = kt & 1;
        const uint4* sa_st = sA + st * A_U4;
        const uint4* sb_st = sB + st * B_U4;

        uint32_t a_frag[2][MT][4];
        uint32_t b_frag[2][NT][2];
        #pragma unroll
        for (int ksub = 0; ksub < 2; ++ksub) {
            #pragma unroll
            for (int i = 0; i < MT; ++i)
                ldmatrix_x4(a_frag[ksub][i], &sa_st[swz64_u4(wm + i * 16 + r_a, ksub * 2 + c_a_off)]);
            #pragma unroll
            for (int j = 0; j < NT; ++j)
                ldmatrix_x2(b_frag[ksub][j], &sb_st[swz64_u4(wn + j * 8 + r_b, ksub * 2 + c_b_off)]);
        }
        if (kt + 1 < k_tiles) load_stage(kt + 1, 1 - st);

        #pragma unroll
        for (int ksub = 0; ksub < 2; ++ksub) {
            #pragma unroll
            for (int i = 0; i < MT; ++i)
                #pragma unroll
                for (int j = 0; j < NT; ++j)
                    mma_bf16_m16n8k16(acc[i][j], a_frag[ksub][i], b_frag[ksub][j]);
        }
    }

    int g = lane >> 2, t = lane & 3;
    #pragma unroll
    for (int i = 0; i < MT; ++i) {
        int r0 = bm + wm + i * 16 + g, r1 = r0 + 8;
        #pragma unroll
        for (int j = 0; j < NT; ++j) {
            int c0 = bn + wn + j * 8 + t * 2;
            float v00 = acc[i][j][0], v01 = acc[i][j][1];
            float v10 = acc[i][j][2], v11 = acc[i][j][3];
            if (act == 1) {
                v00 = fast_silu(v00); v01 = fast_silu(v01);
                v10 = fast_silu(v10); v11 = fast_silu(v11);
            }
            if (r0 < M && c0 + 1 < N)
                *reinterpret_cast<uint32_t*>(C + (size_t)r0 * N + c0) = pack_bf16x2(v00, v01);
            else if (r0 < M && c0 < N)
                C[(size_t)r0 * N + c0] = __float2bfloat16_rn(v00);
            if (r1 < M && c0 + 1 < N)
                *reinterpret_cast<uint32_t*>(C + (size_t)r1 * N + c0) = pack_bf16x2(v10, v11);
            else if (r1 < M && c0 < N)
                C[(size_t)r1 * N + c0] = __float2bfloat16_rn(v10);
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 2) void bark_levels2_gemm_64x64_kernel(
    const __nv_bfloat16* __restrict__ A,
    const uint8_t* __restrict__ W_codes,
    const uint16_t* __restrict__ W_lut8,
    __nv_bfloat16* __restrict__ C,
    int M, int N, int K, int act
) {
    __shared__ __align__(16) uint4 sA[2 * 64 * 4];
    __shared__ __align__(16) uint4 sB[2 * 64 * 4];
    __shared__ __align__(16) uint32_t sLut[64 * 8];
    levels2_gemm_hmma_v2_body<64, 64, 2, 2>(A, W_codes, W_lut8, C, M, N, K, act, sA, sB, sLut);
}

extern "C" __global__ __launch_bounds__(256, 1) void bark_levels2_gemm_128x128_kernel(
    const __nv_bfloat16* __restrict__ A,
    const uint8_t* __restrict__ W_codes,
    const uint16_t* __restrict__ W_lut8,
    __nv_bfloat16* __restrict__ C,
    int M, int N, int K, int act
) {
    __shared__ __align__(16) uint4 sA[2 * 128 * 4];
    __shared__ __align__(16) uint4 sB[2 * 128 * 4];
    __shared__ __align__(16) uint32_t sLut[128 * 8];
    levels2_gemm_hmma_v2_body<128, 128, 4, 2>(A, W_codes, W_lut8, C, M, N, K, act, sA, sB, sLut);
}

// ---------------------------------------------------------------------------
// 6. Double-Rate MXFP8 QMMA.SF (m16n8k32, block-32 UE8M0, 247-286 TF sm_120a)
// ---------------------------------------------------------------------------

// Quantize BF16 [M, K] -> E4M3 [M, K] + UE8M0 scales [M, K/32] (K % 32 == 0).
// 1 warp per block of 32 elements -> single warp shfl_xor max reduction!
// Vectorized MXFP8 block-32 quantizer: 4 threads per 32-elem block (16B uint4 load = 8 BF16/thread,
// 2 shuffles, 4x e4m3x2 pack, single 8B uint2 store -> ~4x faster DRAM bandwidth!).
extern "C" __global__ void bark_mxfp8_quant_bf16_kernel(
    const __nv_bfloat16* __restrict__ inp,
    uint8_t* __restrict__ q_out,
    uint8_t* __restrict__ s_out,
    int M,
    int K
) {
    int kb = K >> 5;
    int total_blocks = M * kb;
    int tid_g = blockIdx.x * blockDim.x + threadIdx.x;
    int block_id = tid_g >> 2;
    if (block_id >= total_blocks) return;
    int lane4 = tid_g & 3;
    int r = block_id / kb;
    int k32 = block_id - r * kb;
    size_t idx = (size_t)r * K + (k32 << 5) + (lane4 << 3);

    uint4 raw = *reinterpret_cast<const uint4*>(inp + idx);
    float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
    float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
    float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.z));
    float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.w));

    float amax = fmaxf(
        fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))),
        fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
    uint32_t mask4 = 0xFu << (threadIdx.x & 28);
    amax = fmaxf(amax, __shfl_xor_sync(mask4, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(mask4, amax, 1));
    uint32_t exp = ue8m0_from_absmax(amax);
    float inv_s = __uint_as_float((254u - exp) << 23);

    uint16_t p01, p23, p45, p67;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(p01) : "f"(f0.x * inv_s), "f"(f0.y * inv_s));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(p23) : "f"(f1.x * inv_s), "f"(f1.y * inv_s));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(p45) : "f"(f2.x * inv_s), "f"(f2.y * inv_s));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(p67) : "f"(f3.x * inv_s), "f"(f3.y * inv_s));
    uint2 out8;
    out8.x = (uint32_t)p01 | ((uint32_t)p23 << 16);
    out8.y = (uint32_t)p45 | ((uint32_t)p67 << 16);
    *reinterpret_cast<uint2*>(q_out + idx) = out8;
    if (lane4 == 0) {
        s_out[(size_t)r * kb + k32] = (uint8_t)exp;
    }
}

// MXFP8 templated GEMM (supports 64x64, 64x128, and 128x128 for 100% SM48 saturation!).
template <int BM, int BN, int WM, int WN, int STAGES>
__device__ __forceinline__ void mxfp8_gemm_body(
    const uint8_t* __restrict__ A_q,
    const uint8_t* __restrict__ A_s,
    const uint8_t* __restrict__ B_q,
    const uint8_t* __restrict__ B_s,
    __nv_bfloat16* __restrict__ C,
    int M, int N, int K, int act,
    uint4* dyn_smem
) {
    constexpr int BK = 64;
    constexpr int THREADS = WM * WN * 32;
    constexpr int MT = BM / (WM * 16);
    constexpr int NT = BN / (WN * 8);
    constexpr int A_U4 = BM * 4;
    constexpr int B_U4 = BN * 4;

    uint4* sA = dyn_smem;
    uint4* sB = dyn_smem + STAGES * A_U4;
    uint32_t* sSA = reinterpret_cast<uint32_t*>(sB + STAGES * B_U4);
    uint32_t* sSB = sSA + STAGES * BM;

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int wm = (wid / WN) * (BM / WM);
    int wn = (wid % WN) * (BN / WN);
    int grid_n = (N + BN - 1) / BN;
    int grid_m = (M + BM - 1) / BM;
    int bm, bn;
    if (grid_m >= 2 && grid_n >= 8) {
        int id = blockIdx.x;
        constexpr int STRIPE = 8;
        int group = id / (STRIPE * grid_n);
        int m_start = group * STRIPE;
        int grp_h = min(STRIPE, grid_m - m_start);
        int local = id - group * STRIPE * grid_n;
        bm = (m_start + (local % grp_h)) * BM;
        bn = (local / grp_h) * BN;
    } else {
        bm = blockIdx.y * BM;
        bn = blockIdx.x * BN;
    }
    if (bm >= M || bn >= N) return;

    float acc[MT][NT][4];
    #pragma unroll
    for (int i = 0; i < MT; ++i)
        #pragma unroll
        for (int j = 0; j < NT; ++j) {
            acc[i][j][0] = 0.0f; acc[i][j][1] = 0.0f;
            acc[i][j][2] = 0.0f; acc[i][j][3] = 0.0f;
        }

    int k_tiles = (K + BK - 1) / BK;
    int kb = K >> 5;

    auto issue_stage = [&](int kt, int st) {
        int k0 = kt * BK;
        int kb0 = kt * 2;
        uint4* sa_st = sA + st * A_U4;
        uint4* sb_st = sB + st * B_U4;
        #pragma unroll
        for (int idx = tid; idx < A_U4; idx += THREADS) {
            int r = idx >> 2, c = idx & 3;
            int gm = bm + r, gk = k0 + c * 16;
            bool ok = (gm < M) && (gk < K);
            cp_async_ca_16(&sa_st[swz64_u4(r, c)], A_q + (size_t)(ok ? gm : 0) * K + (ok ? gk : 0), ok);
        }
        #pragma unroll
        for (int idx = tid; idx < B_U4; idx += THREADS) {
            int r = idx >> 2, c = idx & 3;
            int gn = bn + r, gk = k0 + c * 16;
            bool ok = (gn < N) && (gk < K);
            cp_async_ca_16(&sb_st[swz64_u4(r, c)], B_q + (size_t)(ok ? gn : 0) * K + (ok ? gk : 0), ok);
        }
        if (tid < BM) {
            int gm = bm + tid;
            uint32_t s0 = (gm < M && kb0 < kb) ? A_s[(size_t)gm * kb + kb0] : 127u;
            uint32_t s1 = (gm < M && kb0 + 1 < kb) ? A_s[(size_t)gm * kb + kb0 + 1] : 127u;
            sSA[st * BM + tid] = s0 | (s1 << 8);
        }
        if (tid < BN) {
            int gn = bn + tid;
            uint32_t s0 = (gn < N && kb0 < kb) ? B_s[(size_t)gn * kb + kb0] : 127u;
            uint32_t s1 = (gn < N && kb0 + 1 < kb) ? B_s[(size_t)gn * kb + kb0 + 1] : 127u;
            sSB[st * BN + tid] = s0 | (s1 << 8);
        }
        cp_async_commit();
    };

    #pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < k_tiles) issue_stage(s, s);
        else cp_async_commit();
    }

    int r_a = lane & 15;
    int c_a_off = (lane >> 4) & 1;
    int r_b = lane & 7;
    int c_b_off = (lane >> 3) & 1;
    int sf_a_off = (lane >> 2) + 8 * (lane & 1);
    int sf_b_off = (lane >> 2);

    for (int kt = 0; kt < k_tiles; ++kt) {
        int next_kt = kt + STAGES - 1;
        if (next_kt < k_tiles) issue_stage(next_kt, next_kt % STAGES);
        else cp_async_commit();
        cp_async_wait_group<STAGES - 1>();
        __syncthreads();

        int st = kt % STAGES;
        const uint4* sa_st = sA + st * A_U4;
        const uint4* sb_st = sB + st * B_U4;
        const uint32_t* ssa_st = sSA + st * BM;
        const uint32_t* ssb_st = sSB + st * BN;

        uint32_t a0[MT][4], b0[NT][2], a1[MT][4], b1[NT][2];
        uint32_t sa_reg[MT], sb_reg[NT];
        #pragma unroll
        for (int i = 0; i < MT; ++i) {
            ldmatrix_x4(a0[i], &sa_st[swz64_u4(wm + i * 16 + r_a, c_a_off)]);
            sa_reg[i] = ssa_st[wm + i * 16 + sf_a_off];
        }
        #pragma unroll
        for (int j = 0; j < NT; ++j) {
            ldmatrix_x2(b0[j], &sb_st[swz64_u4(wn + j * 8 + r_b, c_b_off)]);
            sb_reg[j] = ssb_st[wn + j * 8 + sf_b_off];
        }
        // Double-buffer ksub 1 ldmatrix BEFORE ksub 0 MMA!
        #pragma unroll
        for (int i = 0; i < MT; ++i)
            ldmatrix_x4(a1[i], &sa_st[swz64_u4(wm + i * 16 + r_a, 2 + c_a_off)]);
        #pragma unroll
        for (int j = 0; j < NT; ++j)
            ldmatrix_x2(b1[j], &sb_st[swz64_u4(wn + j * 8 + r_b, 2 + c_b_off)]);

        #pragma unroll
        for (int i = 0; i < MT; ++i)
            #pragma unroll
            for (int j = 0; j < NT; ++j)
                mma_mxfp8_1x_m16n8k32<0>(acc[i][j], a0[i], b0[j], sa_reg[i], sb_reg[j]);
        #pragma unroll
        for (int i = 0; i < MT; ++i)
            #pragma unroll
            for (int j = 0; j < NT; ++j)
                mma_mxfp8_1x_m16n8k32<1>(acc[i][j], a1[i], b1[j], sa_reg[i], sb_reg[j]);
        __syncthreads();
    }

    int g = lane >> 2, t = lane & 3;
    #pragma unroll
    for (int i = 0; i < MT; ++i) {
        int r0 = bm + wm + i * 16 + g, r1 = r0 + 8;
        #pragma unroll
        for (int j = 0; j < NT; ++j) {
            int c0 = bn + wn + j * 8 + t * 2;
            float v00 = acc[i][j][0], v01 = acc[i][j][1];
            float v10 = acc[i][j][2], v11 = acc[i][j][3];
            if (act == 1) {
                v00 = fast_silu(v00); v01 = fast_silu(v01);
                v10 = fast_silu(v10); v11 = fast_silu(v11);
            }
            if (r0 < M && c0 + 1 < N)
                *reinterpret_cast<uint32_t*>(C + (size_t)r0 * N + c0) = pack_bf16x2(v00, v01);
            else if (r0 < M && c0 < N)
                C[(size_t)r0 * N + c0] = __float2bfloat16_rn(v00);
            if (r1 < M && c0 + 1 < N)
                *reinterpret_cast<uint32_t*>(C + (size_t)r1 * N + c0) = pack_bf16x2(v10, v11);
            else if (r1 < M && c0 < N)
                C[(size_t)r1 * N + c0] = __float2bfloat16_rn(v10);
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void bark_mxfp8_gemm_128x128_kernel(
    const uint8_t* __restrict__ A_q,
    const uint8_t* __restrict__ A_s,
    const uint8_t* __restrict__ B_q,
    const uint8_t* __restrict__ B_s,
    __nv_bfloat16* __restrict__ C,
    int M, int N, int K, int act
) {
    extern __shared__ __align__(16) uint4 dyn_smem[];
    mxfp8_gemm_body<128, 128, 4, 2, 2>(A_q, A_s, B_q, B_s, C, M, N, K, act, dyn_smem);
}

extern "C" __global__ __launch_bounds__(128, 2) void bark_mxfp8_gemm_64x64_kernel(
    const uint8_t* __restrict__ A_q,
    const uint8_t* __restrict__ A_s,
    const uint8_t* __restrict__ B_q,
    const uint8_t* __restrict__ B_s,
    __nv_bfloat16* __restrict__ C,
    int M, int N, int K, int act
) {
    extern __shared__ __align__(16) uint4 dyn_smem[];
    mxfp8_gemm_body<64, 64, 2, 2, 3>(A_q, A_s, B_q, B_s, C, M, N, K, act, dyn_smem);
}

// High-MFU BK=128 MXFP8 QMMA.SF kernel (128B XOR swizzle, STAGES=2 = 66 KiB dyn SMEM,
// 2x fewer __syncthreads(), 4x K32 scales packed into 1 u32 register -> BID=0..3, L2-swizzled!).
extern "C" __global__ __launch_bounds__(256, 1) void bark_mxfp8_gemm_128x128x128_kernel(
    const uint8_t* __restrict__ A_q,
    const uint8_t* __restrict__ A_s,
    const uint8_t* __restrict__ B_q,
    const uint8_t* __restrict__ B_s,
    __nv_bfloat16* __restrict__ C,
    int M, int N, int K, int act
) {
    constexpr int BM = 128, BN = 128, BK = 128, STAGES = 2;
    constexpr int WM = 4, WN = 2, THREADS = 256;
    constexpr int MT = BM / (WM * 16); // 2
    constexpr int NT = BN / (WN * 8);  // 8
    constexpr int A_U4 = BM * 8;       // 128B/row = 8 uint4/row
    constexpr int B_U4 = BN * 8;

    extern __shared__ __align__(16) uint4 dyn_smem[];
    uint4* sA = dyn_smem;
    uint4* sB = dyn_smem + STAGES * A_U4;
    uint32_t* sSA = reinterpret_cast<uint32_t*>(sB + STAGES * B_U4);
    uint32_t* sSB = sSA + STAGES * BM;

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int wm = (wid / WN) * (BM / WM);
    int wn = (wid % WN) * (BN / WN);

    int grid_n = (N + BN - 1) / BN;
    int grid_m = (M + BM - 1) / BM;
    int bm, bn;
    if (grid_m >= 2 && grid_n >= 8) {
        int id = blockIdx.x;
        constexpr int STRIPE = 8;
        int group = id / (STRIPE * grid_n);
        int m_start = group * STRIPE;
        int grp_h = min(STRIPE, grid_m - m_start);
        int local = id - group * STRIPE * grid_n;
        bm = (m_start + (local % grp_h)) * BM;
        bn = (local / grp_h) * BN;
    } else {
        bm = blockIdx.y * BM;
        bn = blockIdx.x * BN;
    }
    if (bm >= M || bn >= N) return;

    float acc[MT][NT][4];
    #pragma unroll
    for (int i = 0; i < MT; ++i)
        #pragma unroll
        for (int j = 0; j < NT; ++j) {
            acc[i][j][0] = 0.0f; acc[i][j][1] = 0.0f;
            acc[i][j][2] = 0.0f; acc[i][j][3] = 0.0f;
        }

    int k_tiles = (K + BK - 1) / BK;
    int kb = K >> 5; // K / 32

    auto issue_stage = [&](int kt, int st) {
        int k0 = kt * BK;
        int kb0 = kt * 4;
        uint4* sa_st = sA + st * A_U4;
        uint4* sb_st = sB + st * B_U4;
        #pragma unroll
        for (int idx = tid; idx < A_U4; idx += THREADS) {
            int r = idx >> 3, c = idx & 7;
            int gm = bm + r, gk = k0 + c * 16;
            bool ok = (gm < M) && (gk < K);
            cp_async_ca_16(&sa_st[swz128_u4(r, c)], A_q + (size_t)(ok ? gm : 0) * K + (ok ? gk : 0), ok);
        }
        #pragma unroll
        for (int idx = tid; idx < B_U4; idx += THREADS) {
            int r = idx >> 3, c = idx & 7;
            int gn = bn + r, gk = k0 + c * 16;
            bool ok = (gn < N) && (gk < K);
            cp_async_ca_16(&sb_st[swz128_u4(r, c)], B_q + (size_t)(ok ? gn : 0) * K + (ok ? gk : 0), ok);
        }
        if (tid < BM) {
            int gm = bm + tid;
            uint32_t packed = 0x7F7F7F7Fu;
            if (gm < M && kb0 + 3 < kb) {
                packed = *reinterpret_cast<const uint32_t*>(A_s + (size_t)gm * kb + kb0);
            } else if (gm < M) {
                uint32_t s0 = (kb0 < kb) ? A_s[(size_t)gm * kb + kb0] : 127u;
                uint32_t s1 = (kb0 + 1 < kb) ? A_s[(size_t)gm * kb + kb0 + 1] : 127u;
                uint32_t s2 = (kb0 + 2 < kb) ? A_s[(size_t)gm * kb + kb0 + 2] : 127u;
                packed = s0 | (s1 << 8) | (s2 << 16) | (127u << 24);
            }
            sSA[st * BM + tid] = packed;
        }
        if (tid < BN) {
            int gn = bn + tid;
            uint32_t packed = 0x7F7F7F7Fu;
            if (gn < N && kb0 + 3 < kb) {
                packed = *reinterpret_cast<const uint32_t*>(B_s + (size_t)gn * kb + kb0);
            } else if (gn < N) {
                uint32_t s0 = (kb0 < kb) ? B_s[(size_t)gn * kb + kb0] : 127u;
                uint32_t s1 = (kb0 + 1 < kb) ? B_s[(size_t)gn * kb + kb0 + 1] : 127u;
                uint32_t s2 = (kb0 + 2 < kb) ? B_s[(size_t)gn * kb + kb0 + 2] : 127u;
                packed = s0 | (s1 << 8) | (s2 << 16) | (127u << 24);
            }
            sSB[st * BN + tid] = packed;
        }
        cp_async_commit();
    };

    if (k_tiles > 0) issue_stage(0, 0);
    int r_a = lane & 15, c_a_off = (lane >> 4) & 1;
    int r_b = lane & 7, c_b_off = (lane >> 3) & 1;
    int sf_a_off = (lane >> 2) + 8 * (lane & 1);
    int sf_b_off = (lane >> 2);

    for (int kt = 0; kt < k_tiles; ++kt) {
        if (kt + 1 < k_tiles) issue_stage(kt + 1, (kt + 1) & 1);
        else cp_async_commit();
        cp_async_wait_group<1>();
        __syncthreads();

        int st = kt & 1;
        const uint4* sa_st = sA + st * A_U4;
        const uint4* sb_st = sB + st * B_U4;
        const uint32_t* ssa_st = sSA + st * BM;
        const uint32_t* ssb_st = sSB + st * BN;

        uint32_t sa_reg[MT], sb_reg[NT];
        #pragma unroll
        for (int i = 0; i < MT; ++i) sa_reg[i] = ssa_st[wm + i * 16 + sf_a_off];
        #pragma unroll
        for (int j = 0; j < NT; ++j) sb_reg[j] = ssb_st[wn + j * 8 + sf_b_off];

        #pragma unroll
        for (int ksub = 0; ksub < 4; ++ksub) {
            uint32_t a_frag[MT][4], b_frag[NT][2];
            #pragma unroll
            for (int i = 0; i < MT; ++i)
                ldmatrix_x4(a_frag[i], &sa_st[swz128_u4(wm + i * 16 + r_a, ksub * 2 + c_a_off)]);
            #pragma unroll
            for (int j = 0; j < NT; ++j)
                ldmatrix_x2(b_frag[j], &sb_st[swz128_u4(wn + j * 8 + r_b, ksub * 2 + c_b_off)]);
            #pragma unroll
            for (int i = 0; i < MT; ++i)
                #pragma unroll
                for (int j = 0; j < NT; ++j) {
                    if constexpr (true) {
                        if (ksub == 0) mma_mxfp8_1x_m16n8k32<0>(acc[i][j], a_frag[i], b_frag[j], sa_reg[i], sb_reg[j]);
                        else if (ksub == 1) mma_mxfp8_1x_m16n8k32<1>(acc[i][j], a_frag[i], b_frag[j], sa_reg[i], sb_reg[j]);
                        else if (ksub == 2) mma_mxfp8_1x_m16n8k32<2>(acc[i][j], a_frag[i], b_frag[j], sa_reg[i], sb_reg[j]);
                        else mma_mxfp8_1x_m16n8k32<3>(acc[i][j], a_frag[i], b_frag[j], sa_reg[i], sb_reg[j]);
                    }
                }
        }
        __syncthreads();
    }

    int g = lane >> 2, t = lane & 3;
    #pragma unroll
    for (int i = 0; i < MT; ++i) {
        int r0 = bm + wm + i * 16 + g, r1 = r0 + 8;
        #pragma unroll
        for (int j = 0; j < NT; ++j) {
            int c0 = bn + wn + j * 8 + t * 2;
            float v00 = acc[i][j][0], v01 = acc[i][j][1];
            float v10 = acc[i][j][2], v11 = acc[i][j][3];
            if (act == 1) {
                v00 = fast_silu(v00); v01 = fast_silu(v01);
                v10 = fast_silu(v10); v11 = fast_silu(v11);
            }
            if (r0 < M && c0 + 1 < N)
                *reinterpret_cast<uint32_t*>(C + (size_t)r0 * N + c0) = pack_bf16x2(v00, v01);
            else if (r0 < M && c0 < N)
                C[(size_t)r0 * N + c0] = __float2bfloat16_rn(v00);
            if (r1 < M && c0 + 1 < N)
                *reinterpret_cast<uint32_t*>(C + (size_t)r1 * N + c0) = pack_bf16x2(v10, v11);
            else if (r1 < M && c0 < N)
                C[(size_t)r1 * N + c0] = __float2bfloat16_rn(v10);
        }
    }
}

// ---------------------------------------------------------------------------
// 7. Fused Relative-Position Attention (Parakeet FastConformer, D=128, H=8)
//    Step A: BD_raw[H, T, 2T-1] = (Q + bias_v) @ R^T  (HMMA m16n8k16, L2-resident!)
//    Step B: FlashAttention online-softmax with AC + BD_raw[(T-1)+j-i],
//            ex2.approx.ftz.f32, cp.async.ca, register-resident P (0 SMEM bounce!)
// ---------------------------------------------------------------------------

// Batched head BD_raw: grid = (ceil((2T-1)/64), ceil(T/64), H)
extern "C" __global__ __launch_bounds__(128, 2) void bark_rel_bd_hmma_kernel(
    const __nv_bfloat16* __restrict__ Q,      // [T, H, 128]
    const __nv_bfloat16* __restrict__ bias_v, // [H, 128]
    const __nv_bfloat16* __restrict__ R,      // [2T-1, H, 128]
    __nv_bfloat16* __restrict__ BD_raw,       // [H, T, 2T-1]
    int T,
    int valid_t,
    int H
) {
    constexpr int BM = 64, BN = 64, BK = 32, WN = 2, THREADS = 128;
    constexpr int MT = 2, NT = 4; // 32x32 per warp
    int b = blockIdx.z / H;
    int h = blockIdx.z - b * H;
    int bm = blockIdx.y * BM;
    int bn = blockIdx.x * BN;
    int n_pos = 2 * T - 1;
    int bd_stride = (n_pos + 7) & ~7; // 16B-aligned row stride for odd n_pos!
    if (bm >= valid_t || bn >= n_pos) return;
    Q += (size_t)b * T * H * 128;
    BD_raw += (size_t)b * H * T * bd_stride;

    __shared__ __align__(16) uint4 sQ[BM * 4];
    __shared__ __align__(16) uint4 sR[BN * 4];

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int wm = (wid / WN) * 32;
    int wn = (wid % WN) * 32;

    float acc[MT][NT][4];
    #pragma unroll
    for (int i = 0; i < MT; ++i)
        #pragma unroll
        for (int j = 0; j < NT; ++j) {
            acc[i][j][0] = 0.0f; acc[i][j][1] = 0.0f;
            acc[i][j][2] = 0.0f; acc[i][j][3] = 0.0f;
        }

    const __nv_bfloat16* bv_h = bias_v + h * 128;
    int r_a = lane & 15, c_a_off = (lane >> 4) & 1;
    int r_b = lane & 7, c_b_off = (lane >> 3) & 1;
    int stride_q = H * 128;

    #pragma unroll
    for (int k0 = 0; k0 < 128; k0 += BK) {
        // Load Q + bias_v into sQ (fp32 add -> bf16)
        #pragma unroll
        for (int idx = tid; idx < BM * 4; idx += THREADS) {
            int r = idx >> 2, c = idx & 3;
            int gm = bm + r, gk = k0 + c * 8;
            uint4 v = {0u, 0u, 0u, 0u};
            if (gm < valid_t) {
                const uint4 qv = *reinterpret_cast<const uint4*>(Q + (size_t)gm * stride_q + h * 128 + gk);
                const uint4 bvv = *reinterpret_cast<const uint4*>(bv_h + gk);
                const __nv_bfloat16* qp = reinterpret_cast<const __nv_bfloat16*>(&qv);
                const __nv_bfloat16* bp = reinterpret_cast<const __nv_bfloat16*>(&bvv);
                uint32_t* op = reinterpret_cast<uint32_t*>(&v);
                #pragma unroll
                for (int e = 0; e < 4; ++e) {
                    op[e] = pack_bf16x2(
                        __bfloat162float(qp[2 * e]) + __bfloat162float(bp[2 * e]),
                        __bfloat162float(qp[2 * e + 1]) + __bfloat162float(bp[2 * e + 1]));
                }
            }
            sQ[swz64_u4(r, c)] = v;
        }
        // Async load R
        #pragma unroll
        for (int idx = tid; idx < BN * 4; idx += THREADS) {
            int r = idx >> 2, c = idx & 3;
            int gn = bn + r, gk = k0 + c * 8;
            bool ok = (gn < n_pos);
            cp_async_ca_16(&sR[swz64_u4(r, c)], R + (size_t)(ok ? gn : 0) * stride_q + h * 128 + gk, ok);
        }
        cp_async_commit();
        cp_async_wait_group<0>();
        __syncthreads();

        #pragma unroll
        for (int ksub = 0; ksub < 2; ++ksub) {
            uint32_t a_frag[MT][4], b_frag[NT][2];
            #pragma unroll
            for (int i = 0; i < MT; ++i)
                ldmatrix_x4(a_frag[i], &sQ[swz64_u4(wm + i * 16 + r_a, ksub * 2 + c_a_off)]);
            #pragma unroll
            for (int j = 0; j < NT; ++j)
                ldmatrix_x2(b_frag[j], &sR[swz64_u4(wn + j * 8 + r_b, ksub * 2 + c_b_off)]);
            #pragma unroll
            for (int i = 0; i < MT; ++i)
                #pragma unroll
                for (int j = 0; j < NT; ++j)
                    mma_bf16_m16n8k16(acc[i][j], a_frag[i], b_frag[j]);
        }
        __syncthreads();
    }

    __nv_bfloat16* bd_h = BD_raw + (size_t)h * T * bd_stride;
    int g = lane >> 2, t = lane & 3;
    #pragma unroll
    for (int i = 0; i < MT; ++i) {
        int r0 = bm + wm + i * 16 + g, r1 = r0 + 8;
        #pragma unroll
        for (int j = 0; j < NT; ++j) {
            int c0 = bn + wn + j * 8 + t * 2;
            if (r0 < valid_t && c0 + 1 < n_pos)
                *reinterpret_cast<uint32_t*>(bd_h + (size_t)r0 * bd_stride + c0) = pack_bf16x2(acc[i][j][0], acc[i][j][1]);
            else if (r0 < valid_t && c0 < n_pos)
                bd_h[(size_t)r0 * bd_stride + c0] = __float2bfloat16_rn(acc[i][j][0]);
            if (r1 < valid_t && c0 + 1 < n_pos)
                *reinterpret_cast<uint32_t*>(bd_h + (size_t)r1 * bd_stride + c0) = pack_bf16x2(acc[i][j][2], acc[i][j][3]);
            else if (r1 < valid_t && c0 < n_pos)
                bd_h[(size_t)r1 * bd_stride + c0] = __float2bfloat16_rn(acc[i][j][2]);
        }
    }
}

// Fused Relative-Position FlashAttention (D=128, BQ=64, BK=64, 4 warps = 128t).
// P stays purely in registers between QK^T and P@V (0 SMEM bounce, 0 T*T global write!).
// grid = (ceil(T/64), H), block = (128, 1, 1)
extern "C" __global__ __launch_bounds__(128, 1) void bark_rel_flash_attn_hmma_kernel(
    const __nv_bfloat16* __restrict__ Q,      // [T, H, 128]
    const __nv_bfloat16* __restrict__ K,      // [T, H, 128]
    const __nv_bfloat16* __restrict__ V,      // [T, H, 128]
    const __nv_bfloat16* __restrict__ bias_u, // [H, 128]
    const __nv_bfloat16* __restrict__ BD_raw, // [H, T, 2T-1]
    __nv_bfloat16* __restrict__ O,            // [T, H, 128]
    int T,
    int valid_t,
    int H,
    float scale_log2e // (1/sqrt(128)) * log2(e)
) {
    constexpr int BQ = 64, BK = 64, D = 128;
    constexpr int U4_PER_ROW = D / 8; // 16 uint4 = 256B per row -> 2x 128B swizzle chunks!
    // Store each 128-elem BF16 row as two 128B-swizzled halves (c0 = 0..7, c1 = 8..15).
    // Offset = r * 16 + (c & 8) + ((c & 7) ^ (r & 7))
    auto swz256_u4 = [](int r, int c) -> int {
        return (r << 4) | (c & 8) | ((c & 7) ^ (r & 7));
    };

    extern __shared__ __align__(16) uint4 dyn_smem[];
    uint4* sQ = dyn_smem;                  // 16 KiB
    uint4* sK = sQ + BQ * U4_PER_ROW;      // 16 KiB
    uint4* sV = sK + BK * U4_PER_ROW;      // 16 KiB (total 48 KiB dynamic SMEM)

    int q_base = blockIdx.x * BQ;
    int h = blockIdx.y;
    int b = blockIdx.z;
    if (q_base >= valid_t) return;
    size_t qkv_b_off = (size_t)b * T * H * D;
    Q += qkv_b_off;
    K += qkv_b_off;
    V += qkv_b_off;
    O += qkv_b_off;
    BD_raw += (size_t)b * H * T * ((2 * T - 1 + 7) & ~7);

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int wm = wid * 16; // each warp handles 16 query rows & ALL 128 output dims!
    int stride_qkv = H * D;
    int n_pos = 2 * T - 1;
    int bd_stride = (n_pos + 7) & ~7;
    const __nv_bfloat16* bu_h = bias_u + h * D;
    const __nv_bfloat16* bd_h = BD_raw + (size_t)h * T * bd_stride;

    // Load Q + bias_u into sQ once per CTA.
    #pragma unroll
    for (int idx = tid; idx < BQ * U4_PER_ROW; idx += 128) {
        int r = idx >> 4, c = idx & 15;
        int gm = q_base + r, gk = c * 8;
        uint4 v = {0u, 0u, 0u, 0u};
        if (gm < valid_t) {
            uint4 qv = *reinterpret_cast<const uint4*>(Q + (size_t)gm * stride_qkv + h * D + gk);
            uint4 buv = *reinterpret_cast<const uint4*>(bu_h + gk);
            const __nv_bfloat16* qp = reinterpret_cast<const __nv_bfloat16*>(&qv);
            const __nv_bfloat16* bp = reinterpret_cast<const __nv_bfloat16*>(&buv);
            uint32_t* op = reinterpret_cast<uint32_t*>(&v);
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                op[e] = pack_bf16x2(
                    __bfloat162float(qp[2 * e]) + __bfloat162float(bp[2 * e]),
                    __bfloat162float(qp[2 * e + 1]) + __bfloat162float(bp[2 * e + 1]));
            }
        }
        sQ[swz256_u4(r, c)] = v;
    }

    float o_acc[16][4];
    #pragma unroll
    for (int n = 0; n < 16; ++n) {
        o_acc[n][0] = 0.0f; o_acc[n][1] = 0.0f;
        o_acc[n][2] = 0.0f; o_acc[n][3] = 0.0f;
    }
    float m0 = -INFINITY, m1 = -INFINITY;
    float l0 = 0.0f, l1 = 0.0f;

    int q_r0 = q_base + wm + g;
    int q_r1 = q_r0 + 8;
    int r_a = lane & 15, c_a_off = (lane >> 4) & 1;
    int r_b = lane & 7, c_b_off = (lane >> 3) & 1;

    for (int k_base = 0; k_base < valid_t; k_base += BK) {
        // Async load K and V tiles into SMEM.
        #pragma unroll
        for (int idx = tid; idx < BK * U4_PER_ROW; idx += 128) {
            int r = idx >> 4, c = idx & 15;
            int gk_row = k_base + r;
            bool ok = (gk_row < valid_t);
            const uint4* src_k = reinterpret_cast<const uint4*>(K + (size_t)(ok ? gk_row : 0) * stride_qkv + h * D + c * 8);
            const uint4* src_v = reinterpret_cast<const uint4*>(V + (size_t)(ok ? gk_row : 0) * stride_qkv + h * D + c * 8);
            cp_async_ca_16(&sK[swz256_u4(r, c)], src_k, ok);
            cp_async_ca_16(&sV[swz256_u4(r, c)], src_v, ok);
        }
        cp_async_commit();
        cp_async_wait_group<0>();
        __syncthreads();

        // 1) Compute S = (Q + bias_u) @ K^T [16 x 64] per warp (8 tiles of n=8).
        float s_acc[8][4];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            s_acc[j][0] = 0.0f; s_acc[j][1] = 0.0f;
            s_acc[j][2] = 0.0f; s_acc[j][3] = 0.0f;
        }
        #pragma unroll
        for (int kd = 0; kd < 16; kd += 2) {
            uint32_t a_frag[4];
            ldmatrix_x4(a_frag, &sQ[swz256_u4(wm + r_a, kd + c_a_off)]);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint32_t b_frag[2];
                ldmatrix_x2(b_frag, &sK[swz256_u4(j * 8 + r_b, kd + c_b_off)]);
                mma_bf16_m16n8k16(s_acc[j], a_frag, b_frag);
            }
        }

        // 2) Add BD_raw[(T-1) + k_col - q_row], scale by log2(e)/sqrt(128), online softmax!
        float bm0 = -INFINITY, bm1 = -INFINITY;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int kc0 = k_base + j * 8 + t * 2;
            int kc1 = kc0 + 1;
            if (q_r0 < valid_t && kc0 < valid_t) {
                int p0 = (T - 1) + kc0 - q_r0;
                s_acc[j][0] = (s_acc[j][0] + __bfloat162float(bd_h[(size_t)q_r0 * bd_stride + p0])) * scale_log2e;
                bm0 = fmaxf(bm0, s_acc[j][0]);
            } else s_acc[j][0] = -INFINITY;
            if (q_r0 < valid_t && kc1 < valid_t) {
                int p1 = (T - 1) + kc1 - q_r0;
                s_acc[j][1] = (s_acc[j][1] + __bfloat162float(bd_h[(size_t)q_r0 * bd_stride + p1])) * scale_log2e;
                bm0 = fmaxf(bm0, s_acc[j][1]);
            } else s_acc[j][1] = -INFINITY;
            if (q_r1 < valid_t && kc0 < valid_t) {
                int p0 = (T - 1) + kc0 - q_r1;
                s_acc[j][2] = (s_acc[j][2] + __bfloat162float(bd_h[(size_t)q_r1 * bd_stride + p0])) * scale_log2e;
                bm1 = fmaxf(bm1, s_acc[j][2]);
            } else s_acc[j][2] = -INFINITY;
            if (q_r1 < valid_t && kc1 < valid_t) {
                int p1 = (T - 1) + kc1 - q_r1;
                s_acc[j][3] = (s_acc[j][3] + __bfloat162float(bd_h[(size_t)q_r1 * bd_stride + p1])) * scale_log2e;
                bm1 = fmaxf(bm1, s_acc[j][3]);
            } else s_acc[j][3] = -INFINITY;
        }
        // Reduce row max across 4 lanes (lane & 3).
        bm0 = fmaxf(bm0, __shfl_xor_sync(0xFFFFFFFFu, bm0, 1));
        bm0 = fmaxf(bm0, __shfl_xor_sync(0xFFFFFFFFu, bm0, 2));
        bm1 = fmaxf(bm1, __shfl_xor_sync(0xFFFFFFFFu, bm1, 1));
        bm1 = fmaxf(bm1, __shfl_xor_sync(0xFFFFFFFFu, bm1, 2));

        float m0_new = fmaxf(m0, bm0);
        float m1_new = fmaxf(m1, bm1);
        float alpha0 = (m0 == -INFINITY) ? 0.0f : fast_exp2(m0 - m0_new);
        float alpha1 = (m1 == -INFINITY) ? 0.0f : fast_exp2(m1 - m1_new);
        l0 *= alpha0;
        l1 *= alpha1;
        #pragma unroll
        for (int n = 0; n < 16; ++n) {
            o_acc[n][0] *= alpha0; o_acc[n][1] *= alpha0;
            o_acc[n][2] *= alpha1; o_acc[n][3] *= alpha1;
        }

        float bl0 = 0.0f, bl1 = 0.0f;
        uint32_t p_frag[4][4]; // 4 chunks of k=16 -> EXACT mma.m16n8k16 A-fragment layout!
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            int j0 = 2 * u, j1 = 2 * u + 1;
            float p00 = (s_acc[j0][0] == -INFINITY) ? 0.0f : fast_exp2(s_acc[j0][0] - m0_new);
            float p01 = (s_acc[j0][1] == -INFINITY) ? 0.0f : fast_exp2(s_acc[j0][1] - m0_new);
            float p10 = (s_acc[j0][2] == -INFINITY) ? 0.0f : fast_exp2(s_acc[j0][2] - m1_new);
            float p11 = (s_acc[j0][3] == -INFINITY) ? 0.0f : fast_exp2(s_acc[j0][3] - m1_new);
            float q00 = (s_acc[j1][0] == -INFINITY) ? 0.0f : fast_exp2(s_acc[j1][0] - m0_new);
            float q01 = (s_acc[j1][1] == -INFINITY) ? 0.0f : fast_exp2(s_acc[j1][1] - m0_new);
            float q10 = (s_acc[j1][2] == -INFINITY) ? 0.0f : fast_exp2(s_acc[j1][2] - m1_new);
            float q11 = (s_acc[j1][3] == -INFINITY) ? 0.0f : fast_exp2(s_acc[j1][3] - m1_new);
            bl0 += p00 + p01 + q00 + q01;
            bl1 += p10 + p11 + q10 + q11;
            p_frag[u][0] = pack_bf16x2(p00, p01);
            p_frag[u][1] = pack_bf16x2(p10, p11);
            p_frag[u][2] = pack_bf16x2(q00, q01);
            p_frag[u][3] = pack_bf16x2(q10, q11);
        }
        bl0 += __shfl_xor_sync(0xFFFFFFFFu, bl0, 1);
        bl0 += __shfl_xor_sync(0xFFFFFFFFu, bl0, 2);
        bl1 += __shfl_xor_sync(0xFFFFFFFFu, bl1, 1);
        bl1 += __shfl_xor_sync(0xFFFFFFFFu, bl1, 2);
        l0 += bl0;
        l1 += bl1;
        m0 = m0_new;
        m1 = m1_new;

        // 3) O += P @ V directly from registers using ldmatrix.m8n8.x2.trans!
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            int vr = u * 16 + (lane & 15);
            #pragma unroll
            for (int n = 0; n < 16; ++n) {
                uint32_t vb[2];
                ldmatrix_x2_trans(vb, &sV[swz256_u4(vr, n)]);
                mma_bf16_m16n8k16(o_acc[n], p_frag[u], vb);
            }
        }
        __syncthreads();
    }

    float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    #pragma unroll
    for (int n = 0; n < 16; ++n) {
        int d0 = h * D + n * 8 + t * 2;
        if (q_r0 < valid_t) {
            *reinterpret_cast<uint32_t*>(O + (size_t)q_r0 * stride_qkv + d0) =
                pack_bf16x2(o_acc[n][0] * inv_l0, o_acc[n][1] * inv_l0);
        }
        if (q_r1 < valid_t) {
            *reinterpret_cast<uint32_t*>(O + (size_t)q_r1 * stride_qkv + d0) =
                pack_bf16x2(o_acc[n][2] * inv_l1, o_acc[n][3] * inv_l1);
        }
    }
}

// ---------------------------------------------------------------------------
// 8. Zero-Sync Single-Launch Persistent GPU TDT Greedy Decoder
//    Total decoder+joint weights = 35.4 MB -> 100% fits in RTX 5070 48 MiB L2!
//    Supports grid = (1..48, 1) CTAs with monotonic release/acquire barrier.
// ---------------------------------------------------------------------------

struct TdtSyncState {
    uint32_t arrive;
    uint32_t epoch;
    int32_t t;
    int32_t sym;
    int32_t out_count;
    int32_t last_tok;
    int32_t last_dur;
    int32_t max_tok_idx;
};

__device__ __forceinline__ void grid_barrier(TdtSyncState* st, uint32_t& local_epoch, int num_ctas) {
    if (num_ctas <= 1) return;
    __syncthreads();
    if (threadIdx.x == 0) {
        uint32_t target = local_epoch + 1u;
        asm volatile("fence.acq_rel.gpu;" ::: "memory");
        uint32_t old = atomicAdd(&st->arrive, 1u);
        if (old == (uint32_t)(num_ctas - 1)) {
            st->arrive = 0u;
            asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(&st->epoch), "r"(target) : "memory");
        } else {
            uint32_t cur;
            #pragma unroll 1
            do {
                asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(cur) : "l"(&st->epoch) : "memory");
            } while (cur < target);
        }
    }
    local_epoch += 1u;
    __syncthreads();
}

// 100%-coalesced 8-lane sub-warp dot product using L2-pinned 128b loads (0 spills, STACK:0 LOCAL:0!).
// For H=640: 10 x 64 = 640 EXACT (128B coalesced cache line per load, ZERO remainder branch, 3 shuffles!).
__device__ __forceinline__ float dot_bf16_f32_row8(
    const __nv_bfloat16* __restrict__ wrow,
    const float* __restrict__ sx,
    int lane8
) {
    uint64_t pol = pol_l2_last();
    float acc0 = 0.0f, acc1 = 0.0f;
    #pragma unroll 2
    for (int k = 0; k < 10; ++k) {
        int base = k * 64 + lane8 * 8;
        uint4 v = ld_pin_128(wrow + base, pol);
        const __nv_bfloat162 p0 = *reinterpret_cast<const __nv_bfloat162*>(&v.x);
        const __nv_bfloat162 p1 = *reinterpret_cast<const __nv_bfloat162*>(&v.y);
        const __nv_bfloat162 p2 = *reinterpret_cast<const __nv_bfloat162*>(&v.z);
        const __nv_bfloat162 p3 = *reinterpret_cast<const __nv_bfloat162*>(&v.w);
        float2 f0 = __bfloat1622float2(p0);
        float2 f1 = __bfloat1622float2(p1);
        float2 f2 = __bfloat1622float2(p2);
        float2 f3 = __bfloat1622float2(p3);
        acc0 = fmaf(f0.x, sx[base + 0], acc0);
        acc1 = fmaf(f0.y, sx[base + 1], acc1);
        acc0 = fmaf(f1.x, sx[base + 2], acc0);
        acc1 = fmaf(f1.y, sx[base + 3], acc1);
        acc0 = fmaf(f2.x, sx[base + 4], acc0);
        acc1 = fmaf(f2.y, sx[base + 5], acc1);
        acc0 = fmaf(f3.x, sx[base + 6], acc0);
        acc1 = fmaf(f3.y, sx[base + 7], acc1);
    }
    float acc = acc0 + acc1;
    uint32_t mask8 = 0xFFu << (threadIdx.x & 24);
    acc += __shfl_xor_sync(mask8, acc, 4);
    acc += __shfl_xor_sync(mask8, acc, 2);
    acc += __shfl_xor_sync(mask8, acc, 1);
    return acc;
}

__device__ __forceinline__ void tdt_pred_step(
    int tok,
    int num_ctas,
    int cta_id,
    int H,
    const __nv_bfloat16* __restrict__ emb,
    const __nv_bfloat16* __restrict__ w_ih0,
    const __nv_bfloat16* __restrict__ w_hh0,
    const __nv_bfloat16* __restrict__ b0,
    const __nv_bfloat16* __restrict__ w_ih1,
    const __nv_bfloat16* __restrict__ w_hh1,
    const __nv_bfloat16* __restrict__ b1,
    const __nv_bfloat16* __restrict__ proj_w,
    const __nv_bfloat16* __restrict__ proj_b,
    float* __restrict__ h0,
    float* __restrict__ c0,
    float* __restrict__ h1,
    float* __restrict__ c1,
    float* __restrict__ h0_new,
    float* __restrict__ h1_new,
    float* __restrict__ dec_out,
    TdtSyncState* __restrict__ sync,
    uint32_t& local_epoch
) {
    // Shared scratch holds x[640] + h[640] + g[2560] -> fast coalesced 4-gate LSTM!
    __shared__ float s_x[640];
    __shared__ float s_h[640];

    int tid = threadIdx.x;
    int stride = blockDim.x;
    int lane8 = tid & 7;
    int row_global = (cta_id * stride + tid) >> 3;
    int row_stride = (num_ctas * stride) >> 3;

    // Layer 0 LSTM: 4*H=2560 gate rows computed coalesced across 8-lane sub-warps!
    const __nv_bfloat16* emb_row = emb + (size_t)tok * H;
    for (int i = tid; i < H; i += stride) {
        s_x[i] = __bfloat162float(emb_row[i]);
        s_h[i] = h0[i];
    }
    __syncthreads();

    // Abuse h0_new? Keep gate outputs in global temp: wait, write gate preacts directly per o!
    // Even simpler: compute all 4 gates per o (32 rows/CTA * 48 = 1536 -> 1 pass for 640!).
    for (int o = row_global; o < H; o += row_stride) {
        float gi = __bfloat162float(b0[o]) + dot_bf16_f32_row8(w_ih0 + (size_t)o * H, s_x, lane8)
                   + dot_bf16_f32_row8(w_hh0 + (size_t)o * H, s_h, lane8);
        float gf = __bfloat162float(b0[H + o]) + dot_bf16_f32_row8(w_ih0 + (size_t)(H + o) * H, s_x, lane8)
                   + dot_bf16_f32_row8(w_hh0 + (size_t)(H + o) * H, s_h, lane8);
        float gg = __bfloat162float(b0[2 * H + o]) + dot_bf16_f32_row8(w_ih0 + (size_t)(2 * H + o) * H, s_x, lane8)
                   + dot_bf16_f32_row8(w_hh0 + (size_t)(2 * H + o) * H, s_h, lane8);
        float go = __bfloat162float(b0[3 * H + o]) + dot_bf16_f32_row8(w_ih0 + (size_t)(3 * H + o) * H, s_x, lane8)
                   + dot_bf16_f32_row8(w_hh0 + (size_t)(3 * H + o) * H, s_h, lane8);
        if (lane8 == 0) {
            float cn = fmaf(fast_sigmoid(gf), c0[o], fast_sigmoid(gi) * fast_tanh(gg));
            c0[o] = cn;
            h0_new[o] = fast_sigmoid(go) * fast_tanh(cn);
        }
    }
    grid_barrier(sync, local_epoch, num_ctas);

    // Layer 1 LSTM
    for (int i = tid; i < H; i += stride) {
        h0[i] = h0_new[i];
        s_x[i] = h0_new[i];
        s_h[i] = h1[i];
    }
    __syncthreads();

    for (int o = row_global; o < H; o += row_stride) {
        float gi = __bfloat162float(b1[o]) + dot_bf16_f32_row8(w_ih1 + (size_t)o * H, s_x, lane8)
                   + dot_bf16_f32_row8(w_hh1 + (size_t)o * H, s_h, lane8);
        float gf = __bfloat162float(b1[H + o]) + dot_bf16_f32_row8(w_ih1 + (size_t)(H + o) * H, s_x, lane8)
                   + dot_bf16_f32_row8(w_hh1 + (size_t)(H + o) * H, s_h, lane8);
        float gg = __bfloat162float(b1[2 * H + o]) + dot_bf16_f32_row8(w_ih1 + (size_t)(2 * H + o) * H, s_x, lane8)
                   + dot_bf16_f32_row8(w_hh1 + (size_t)(2 * H + o) * H, s_h, lane8);
        float go = __bfloat162float(b1[3 * H + o]) + dot_bf16_f32_row8(w_ih1 + (size_t)(3 * H + o) * H, s_x, lane8)
                   + dot_bf16_f32_row8(w_hh1 + (size_t)(3 * H + o) * H, s_h, lane8);
        if (lane8 == 0) {
            float cn = fmaf(fast_sigmoid(gf), c1[o], fast_sigmoid(gi) * fast_tanh(gg));
            c1[o] = cn;
            h1_new[o] = fast_sigmoid(go) * fast_tanh(cn);
        }
    }
    grid_barrier(sync, local_epoch, num_ctas);

    // Decoder projector: dec_out = proj_w @ h1_new + proj_b
    for (int i = tid; i < H; i += stride) {
        h1[i] = h1_new[i];
        s_x[i] = h1_new[i];
    }
    __syncthreads();

    for (int o = row_global; o < H; o += row_stride) {
        float val = __bfloat162float(proj_b[o]) + dot_bf16_f32_row8(proj_w + (size_t)o * H, s_x, lane8);
        if (lane8 == 0) dec_out[o] = val;
    }
    grid_barrier(sync, local_epoch, num_ctas);
}

// Persistent greedy TDT decoding kernel (0 host syncs!).
// Workspace layout (zero-initialized by caller or reset inside kernel):
//   sync: TdtSyncState (32 B)
//   scratch_f32: 6 * 640 floats (h0, c0, h1, c1, h0_new, h1_new) + 640 dec_out = 7 * 640 floats
//   cta_max_val: num_ctas floats, cta_max_idx: num_ctas ints
//   cta_dur_val: num_ctas floats, cta_dur_idx: num_ctas ints
extern "C" __global__ __launch_bounds__(256, 1) void bark_tdt_greedy_decode_kernel(
    const __nv_bfloat16* __restrict__ enc_proj,   // [T_enc, H] (H=640)
    int T_enc,
    int H,
    int vocab_size,                               // 8193
    int blank_id,                                 // 8192
    int num_durs,                                 // 5
    uint64_t durations_packed,                    // up to 8 bytes (durations[0..num_durs])
    int max_sym,                                  // 10
    int max_out_tokens,
    const __nv_bfloat16* __restrict__ emb,        // [8193, 640]
    const __nv_bfloat16* __restrict__ w_ih0,
    const __nv_bfloat16* __restrict__ w_hh0,
    const __nv_bfloat16* __restrict__ b0,
    const __nv_bfloat16* __restrict__ w_ih1,
    const __nv_bfloat16* __restrict__ w_hh1,
    const __nv_bfloat16* __restrict__ b1,
    const __nv_bfloat16* __restrict__ proj_w,
    const __nv_bfloat16* __restrict__ proj_b,
    const __nv_bfloat16* __restrict__ joint_w,    // [vocab_size + num_durs, 640]
    const __nv_bfloat16* __restrict__ joint_b,
    uint8_t* __restrict__ workspace,
    int32_t* __restrict__ out_tokens,
    int32_t* __restrict__ out_frames,
    int32_t* __restrict__ out_durs,
    int32_t* __restrict__ out_count
) {
    int num_ctas = gridDim.x;
    int cta_id = blockIdx.x;
    int tid = threadIdx.x;
    int global_tid = cta_id * blockDim.x + tid;
    int global_stride = num_ctas * blockDim.x;

    TdtSyncState* sync = reinterpret_cast<TdtSyncState*>(workspace);
    float* fbuf = reinterpret_cast<float*>(workspace + 64);
    float* h0 = fbuf + 0 * H;
    float* c0 = fbuf + 1 * H;
    float* h1 = fbuf + 2 * H;
    float* c1 = fbuf + 3 * H;
    float* h0_new = fbuf + 4 * H;
    float* h1_new = fbuf + 5 * H;
    float* dec_out = fbuf + 6 * H;
    float* cta_tok_val = fbuf + 7 * H;
    int32_t* cta_tok_idx = reinterpret_cast<int32_t*>(cta_tok_val + 64);
    float* cta_dur_val = reinterpret_cast<float*>(cta_tok_idx + 64);
    int32_t* cta_dur_idx = reinterpret_cast<int32_t*>(cta_dur_val + 64);

    // Zero LSTM state before starting. Caller zeroes sync header (first 64 B) before launch
    // so multi-CTA epoch barriers never observe stale epoch from a prior call!
    for (int i = global_tid; i < 6 * H; i += global_stride) fbuf[i] = 0.0f;
    if (cta_id == 0 && tid == 0) {
        sync->t = 0;
        sync->sym = 0;
        sync->out_count = 0;
        sync->last_tok = blank_id;
        sync->last_dur = 1;
    }
    __syncthreads();
    uint32_t local_epoch = 0u;
    grid_barrier(sync, local_epoch, num_ctas);

    // Initial prediction-net step on blank token.
    tdt_pred_step(blank_id, num_ctas, cta_id, H, emb, w_ih0, w_hh0, b0,
                  w_ih1, w_hh1, b1, proj_w, proj_b,
                  h0, c0, h1, c1, h0_new, h1_new, dec_out, sync, local_epoch);

    __shared__ float s_jh[640];
    __shared__ float sw_val[8];
    __shared__ int32_t sw_idx[8];
    int total_joint = vocab_size + num_durs;

    int t_local = 0;
    int n_out_local = 0;

    while (t_local < T_enc) {
        const __nv_bfloat16* ep = enc_proj + (size_t)t_local * H;
        for (int i = tid; i < H; i += blockDim.x) {
            float v = __bfloat162float(ep[i]) + dec_out[i];
            s_jh[i] = (v > 0.0f) ? v : 0.0f;
        }
        __syncthreads();

        // Thread-local best token & duration (lowest index wins ties, matching PyTorch argmax).
        float best_tv = -INFINITY;
        int32_t best_ti = vocab_size;
        float best_dv = -INFINITY;
        int32_t best_di = num_durs;

        int lane8 = tid & 7;
        int row_global = (cta_id * blockDim.x + tid) >> 3;
        int row_stride = (num_ctas * blockDim.x) >> 3;
        for (int o = row_global; o < total_joint; o += row_stride) {
            float lg = __bfloat162float(joint_b[o]) + dot_bf16_f32_row8(joint_w + (size_t)o * H, s_jh, lane8);
            if (lane8 == 0) {
                if (o < vocab_size) {
                    if (lg > best_tv || (lg == best_tv && o < best_ti)) {
                        best_tv = lg;
                        best_ti = o;
                    }
                } else {
                    int di = o - vocab_size;
                    if (lg > best_dv || (lg == best_dv && di < best_di)) {
                        best_dv = lg;
                        best_di = di;
                    }
                }
            }
        }

        // Warp-reduce token argmax
        #pragma unroll
        for (int m = 16; m > 0; m >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, best_tv, m);
            int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_ti, m);
            if (ov > best_tv || (ov == best_tv && oi < best_ti)) {
                best_tv = ov;
                best_ti = oi;
            }
        }
        int lane = tid & 31, wid = tid >> 5;
        if (lane == 0) { sw_val[wid] = best_tv; sw_idx[wid] = best_ti; }
        __syncthreads();
        if (wid == 0) {
            float v = (lane < 8) ? sw_val[lane] : -INFINITY;
            int32_t ix = (lane < 8) ? sw_idx[lane] : vocab_size;
            #pragma unroll
            for (int m = 4; m > 0; m >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, v, m);
                int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, ix, m);
                if (ov > v || (ov == v && oi < ix)) { v = ov; ix = oi; }
            }
            if (lane == 0) { cta_tok_val[cta_id] = v; cta_tok_idx[cta_id] = ix; }
        }
        __syncthreads();

        // Warp-reduce duration argmax
        #pragma unroll
        for (int m = 16; m > 0; m >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, best_dv, m);
            int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_di, m);
            if (ov > best_dv || (ov == best_dv && oi < best_di)) {
                best_dv = ov;
                best_di = oi;
            }
        }
        if (lane == 0) { sw_val[wid] = best_dv; sw_idx[wid] = best_di; }
        __syncthreads();
        if (wid == 0) {
            float v = (lane < 8) ? sw_val[lane] : -INFINITY;
            int32_t ix = (lane < 8) ? sw_idx[lane] : num_durs;
            #pragma unroll
            for (int m = 4; m > 0; m >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, v, m);
                int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, ix, m);
                if (ov > v || (ov == v && oi < ix)) { v = ov; ix = oi; }
            }
            if (lane == 0) { cta_dur_val[cta_id] = v; cta_dur_idx[cta_id] = ix; }
        }
        grid_barrier(sync, local_epoch, num_ctas);

        // CTA 0 picks global argmax and emits token/advances frame.
        if (cta_id == 0 && tid == 0) {
            float tv = -INFINITY; int32_t ti = 0;
            float dv = -INFINITY; int32_t di = 0;
            for (int c = 0; c < num_ctas; ++c) {
                float cv = cta_tok_val[c]; int32_t ci = cta_tok_idx[c];
                if (cv > tv || (cv == tv && ci < ti)) { tv = cv; ti = ci; }
                float cdv = cta_dur_val[c]; int32_t cdi = cta_dur_idx[c];
                if (cdv > dv || (cdv == dv && cdi < di)) { dv = cdv; di = cdi; }
            }
            int32_t dur = (int32_t)((durations_packed >> (di * 8)) & 0xFFu);
            if (ti == blank_id) {
                sync->t += (dur > 0) ? dur : 1;
                sync->sym = 0;
            } else {
                int idx_o = sync->out_count;
                if (idx_o < max_out_tokens) {
                    out_tokens[idx_o] = ti;
                    out_frames[idx_o] = sync->t;
                    out_durs[idx_o] = dur;
                    sync->out_count = idx_o + 1;
                }
                sync->sym += 1;
                int adv = dur;
                if (adv == 0 && sync->sym >= max_sym) adv = 1;
                if (adv > 0) sync->sym = 0;
                sync->t += adv;
            }
            sync->last_tok = ti;
            sync->last_dur = dur;
        }
        grid_barrier(sync, local_epoch, num_ctas);

        int tok_decided = sync->last_tok;
        t_local = sync->t;
        n_out_local = sync->out_count;

        if (tok_decided != blank_id && t_local <= T_enc) {
            // Note: even if advancing past T_enc, loop exits right after so skip LSTM when t >= T_enc!
            if (t_local < T_enc) {
                tdt_pred_step(tok_decided, num_ctas, cta_id, H, emb, w_ih0, w_hh0, b0,
                              w_ih1, w_hh1, b1, proj_w, proj_b,
                              h0, c0, h1, c1, h0_new, h1_new, dec_out, sync, local_epoch);
            }
        }
    }

    if (cta_id == 0 && tid == 0) {
        *out_count = n_out_local;
    }
}

// ---------------------------------------------------------------------------
// 9. L2-Pinned FP8 E4M3 TDT Greedy Decoder (17.7 MB total vs 35.4 MB BF16!)
//    8 lanes/row x 5 exact 16B loads = 128B full cache line per load, 0 spills!
// ---------------------------------------------------------------------------

// One-shot load-time quantizer: BF16 [rows, K] -> FP8 E4M3 [rows, K] + per-row f32 scale.
extern "C" __global__ void bark_quant_bf16_row_to_fp8_kernel(
    const __nv_bfloat16* __restrict__ inp,
    uint8_t* __restrict__ q_out,
    float* __restrict__ s_out,
    int rows,
    int K
) {
    int r = blockIdx.x;
    if (r >= rows) return;
    __shared__ float smem_red[8];
    const __nv_bfloat16* xr = inp + (size_t)r * K;
    float amax = 0.0f;
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        amax = fmaxf(amax, fabsf(__bfloat162float(xr[i])));
    }
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, m));
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) smem_red[wid] = amax;
    __syncthreads();
    if (wid == 0) {
        float x = (lane < 8) ? smem_red[lane] : 0.0f;
        #pragma unroll
        for (int m = 4; m > 0; m >>= 1) x = fmaxf(x, __shfl_xor_sync(0xFFFFFFFFu, x, m));
        if (lane == 0) smem_red[0] = (x > 0.0f) ? (x / 448.0f) : 1.0f;
    }
    __syncthreads();
    float scale = smem_red[0];
    float inv_s = 1.0f / scale;
    if (threadIdx.x == 0) s_out[r] = scale;
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        float v = __bfloat162float(xr[i]) * inv_s;
        uint32_t packed;
        asm("{ .reg .b16 lo, z; mov.b16 z, 0; cvt.rn.satfinite.e4m3x2.f32 lo, %1, %1; mov.b32 %0, {lo, z}; }"
            : "=r"(packed) : "f"(v));
        q_out[(size_t)r * K + i] = (uint8_t)(packed & 0xFFu);
    }
}

__device__ __forceinline__ float dot_fp8_f32_row8(
    const uint8_t* __restrict__ wrow,
    float row_scale,
    const float* __restrict__ sx,
    int lane8
) {
    uint64_t pol = pol_l2_last();
    float acc0 = 0.0f, acc1 = 0.0f;
    #pragma unroll 1
    for (int k = 0; k < 5; ++k) {
        int base = k * 128 + lane8 * 16;
        uint4 v = ld_pin_128(wrow + base, pol);
        uint32_t wv;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            wv = (w == 0) ? v.x : (w == 1 ? v.y : (w == 2 ? v.z : v.w));
            uint32_t h01, h23;
            asm("{ .reg .b16 lo, hi; mov.b32 {lo, hi}, %2;\n"
                "  cvt.rn.f16x2.e4m3x2 %0, lo;\n"
                "  cvt.rn.f16x2.e4m3x2 %1, hi; }"
                : "=r"(h01), "=r"(h23) : "r"(wv));
            float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&h01));
            float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&h23));
            acc0 = fmaf(f01.x, sx[base + w * 4 + 0], acc0);
            acc1 = fmaf(f01.y, sx[base + w * 4 + 1], acc1);
            acc0 = fmaf(f23.x, sx[base + w * 4 + 2], acc0);
            acc1 = fmaf(f23.y, sx[base + w * 4 + 3], acc1);
        }
    }
    float acc = acc0 + acc1;
    uint32_t mask8 = 0xFFu << (threadIdx.x & 24);
    acc += __shfl_xor_sync(mask8, acc, 4);
    acc += __shfl_xor_sync(mask8, acc, 2);
    acc += __shfl_xor_sync(mask8, acc, 1);
    return acc * row_scale;
}

__device__ __forceinline__ void tdt_pred_step_fp8(
    int tok, int num_ctas, int cta_id, int H,
    const __nv_bfloat16* __restrict__ emb,
    const uint8_t* __restrict__ w_ih0, const float* __restrict__ s_ih0,
    const uint8_t* __restrict__ w_hh0, const float* __restrict__ s_hh0,
    const __nv_bfloat16* __restrict__ b0,
    const uint8_t* __restrict__ w_ih1, const float* __restrict__ s_ih1,
    const uint8_t* __restrict__ w_hh1, const float* __restrict__ s_hh1,
    const __nv_bfloat16* __restrict__ b1,
    const uint8_t* __restrict__ proj_w, const float* __restrict__ proj_s,
    const __nv_bfloat16* __restrict__ proj_b,
    float* __restrict__ h0, float* __restrict__ c0,
    float* __restrict__ h1, float* __restrict__ c1,
    float* __restrict__ h0_new, float* __restrict__ h1_new,
    float* __restrict__ dec_out,
    TdtSyncState* __restrict__ sync, uint32_t& local_epoch
) {
    __shared__ float s_x[640];
    __shared__ float s_h[640];
    int tid = threadIdx.x, stride = blockDim.x;
    int lane8 = tid & 7;
    int row_global = (cta_id * stride + tid) >> 3;
    int row_stride = (num_ctas * stride) >> 3;

    const __nv_bfloat16* emb_row = emb + (size_t)tok * H;
    for (int i = tid; i < H; i += stride) { s_x[i] = __bfloat162float(emb_row[i]); s_h[i] = h0[i]; }
    __syncthreads();
    for (int o = row_global; o < H; o += row_stride) {
        float gi = __bfloat162float(b0[o]) + dot_fp8_f32_row8(w_ih0 + (size_t)o * H, s_ih0[o], s_x, lane8)
                   + dot_fp8_f32_row8(w_hh0 + (size_t)o * H, s_hh0[o], s_h, lane8);
        float gf = __bfloat162float(b0[H + o]) + dot_fp8_f32_row8(w_ih0 + (size_t)(H + o) * H, s_ih0[H + o], s_x, lane8)
                   + dot_fp8_f32_row8(w_hh0 + (size_t)(H + o) * H, s_hh0[H + o], s_h, lane8);
        float gg = __bfloat162float(b0[2 * H + o]) + dot_fp8_f32_row8(w_ih0 + (size_t)(2 * H + o) * H, s_ih0[2 * H + o], s_x, lane8)
                   + dot_fp8_f32_row8(w_hh0 + (size_t)(2 * H + o) * H, s_hh0[2 * H + o], s_h, lane8);
        float go = __bfloat162float(b0[3 * H + o]) + dot_fp8_f32_row8(w_ih0 + (size_t)(3 * H + o) * H, s_ih0[3 * H + o], s_x, lane8)
                   + dot_fp8_f32_row8(w_hh0 + (size_t)(3 * H + o) * H, s_hh0[3 * H + o], s_h, lane8);
        if (lane8 == 0) {
            float cn = fmaf(fast_sigmoid(gf), c0[o], fast_sigmoid(gi) * fast_tanh(gg));
            c0[o] = cn;
            h0_new[o] = fast_sigmoid(go) * fast_tanh(cn);
        }
    }
    grid_barrier(sync, local_epoch, num_ctas);

    for (int i = tid; i < H; i += stride) { h0[i] = h0_new[i]; s_x[i] = h0_new[i]; s_h[i] = h1[i]; }
    __syncthreads();
    for (int o = row_global; o < H; o += row_stride) {
        float gi = __bfloat162float(b1[o]) + dot_fp8_f32_row8(w_ih1 + (size_t)o * H, s_ih1[o], s_x, lane8)
                   + dot_fp8_f32_row8(w_hh1 + (size_t)o * H, s_hh1[o], s_h, lane8);
        float gf = __bfloat162float(b1[H + o]) + dot_fp8_f32_row8(w_ih1 + (size_t)(H + o) * H, s_ih1[H + o], s_x, lane8)
                   + dot_fp8_f32_row8(w_hh1 + (size_t)(H + o) * H, s_hh1[H + o], s_h, lane8);
        float gg = __bfloat162float(b1[2 * H + o]) + dot_fp8_f32_row8(w_ih1 + (size_t)(2 * H + o) * H, s_ih1[2 * H + o], s_x, lane8)
                   + dot_fp8_f32_row8(w_hh1 + (size_t)(2 * H + o) * H, s_hh1[2 * H + o], s_h, lane8);
        float go = __bfloat162float(b1[3 * H + o]) + dot_fp8_f32_row8(w_ih1 + (size_t)(3 * H + o) * H, s_ih1[3 * H + o], s_x, lane8)
                   + dot_fp8_f32_row8(w_hh1 + (size_t)(3 * H + o) * H, s_hh1[3 * H + o], s_h, lane8);
        if (lane8 == 0) {
            float cn = fmaf(fast_sigmoid(gf), c1[o], fast_sigmoid(gi) * fast_tanh(gg));
            c1[o] = cn;
            h1_new[o] = fast_sigmoid(go) * fast_tanh(cn);
        }
    }
    grid_barrier(sync, local_epoch, num_ctas);

    for (int i = tid; i < H; i += stride) { h1[i] = h1_new[i]; s_x[i] = h1_new[i]; }
    __syncthreads();
    for (int o = row_global; o < H; o += row_stride) {
        float val = __bfloat162float(proj_b[o]) + dot_fp8_f32_row8(proj_w + (size_t)o * H, proj_s[o], s_x, lane8);
        if (lane8 == 0) dec_out[o] = val;
    }
    grid_barrier(sync, local_epoch, num_ctas);
}

struct TdtFp8Ptrs {
    const __nv_bfloat16* emb;
    const uint8_t* w_ih0;
    const float* s_ih0;
    const uint8_t* w_hh0;
    const float* s_hh0;
    const __nv_bfloat16* b0;
    const uint8_t* w_ih1;
    const float* s_ih1;
    const uint8_t* w_hh1;
    const float* s_hh1;
    const __nv_bfloat16* b1;
    const uint8_t* proj_w;
    const float* proj_s;
    const __nv_bfloat16* proj_b;
    const uint8_t* joint_w;
    const float* joint_s;
    const __nv_bfloat16* joint_b;
};

extern "C" __global__ __launch_bounds__(256, 1) void bark_tdt_greedy_decode_fp8_kernel(
    const __nv_bfloat16* __restrict__ enc_proj,
    int T_enc, int H, int vocab_size, int blank_id, int num_durs,
    uint64_t durations_packed, int max_sym, int max_out_tokens,
    const TdtFp8Ptrs* __restrict__ w,
    uint8_t* __restrict__ workspace,
    int32_t* __restrict__ out_tokens,
    int32_t* __restrict__ out_frames,
    int32_t* __restrict__ out_durs,
    int32_t* __restrict__ out_count
) {
    int num_ctas = gridDim.x, cta_id = blockIdx.x, tid = threadIdx.x;
    int global_tid = cta_id * blockDim.x + tid;
    int global_stride = num_ctas * blockDim.x;
    TdtSyncState* sync = reinterpret_cast<TdtSyncState*>(workspace);
    float* fbuf = reinterpret_cast<float*>(workspace + 64);
    float* h0 = fbuf + 0 * H; float* c0 = fbuf + 1 * H;
    float* h1 = fbuf + 2 * H; float* c1 = fbuf + 3 * H;
    float* h0_new = fbuf + 4 * H; float* h1_new = fbuf + 5 * H;
    float* dec_out = fbuf + 6 * H;
    float* cta_tok_val = fbuf + 7 * H;
    int32_t* cta_tok_idx = reinterpret_cast<int32_t*>(cta_tok_val + 64);
    float* cta_dur_val = reinterpret_cast<float*>(cta_tok_idx + 64);
    int32_t* cta_dur_idx = reinterpret_cast<int32_t*>(cta_dur_val + 64);

    for (int i = global_tid; i < 6 * H; i += global_stride) fbuf[i] = 0.0f;
    if (cta_id == 0 && tid == 0) {
        sync->t = 0; sync->sym = 0; sync->out_count = 0;
        sync->last_tok = blank_id; sync->last_dur = 1;
    }
    __syncthreads();
    uint32_t local_epoch = 0u;
    grid_barrier(sync, local_epoch, num_ctas);

    tdt_pred_step_fp8(blank_id, num_ctas, cta_id, H, w->emb,
                      w->w_ih0, w->s_ih0, w->w_hh0, w->s_hh0, w->b0,
                      w->w_ih1, w->s_ih1, w->w_hh1, w->s_hh1, w->b1,
                      w->proj_w, w->proj_s, w->proj_b,
                      h0, c0, h1, c1, h0_new, h1_new, dec_out, sync, local_epoch);

    __shared__ float s_jh[640];
    __shared__ float sw_val[8];
    __shared__ int32_t sw_idx[8];
    int total_joint = vocab_size + num_durs;
    int t_local = 0, n_out_local = 0;

    while (t_local < T_enc) {
        const __nv_bfloat16* ep = enc_proj + (size_t)t_local * H;
        for (int i = tid; i < H; i += blockDim.x) {
            float v = __bfloat162float(ep[i]) + dec_out[i];
            s_jh[i] = (v > 0.0f) ? v : 0.0f;
        }
        __syncthreads();

        float best_tv = -INFINITY; int32_t best_ti = vocab_size;
        float best_dv = -INFINITY; int32_t best_di = num_durs;
        int lane8 = tid & 7;
        int row_global = (cta_id * blockDim.x + tid) >> 3;
        int row_stride = (num_ctas * blockDim.x) >> 3;
        for (int o = row_global; o < total_joint; o += row_stride) {
            float lg = __bfloat162float(w->joint_b[o]) + dot_fp8_f32_row8(w->joint_w + (size_t)o * H, w->joint_s[o], s_jh, lane8);
            if (lane8 == 0) {
                if (o < vocab_size) {
                    if (lg > best_tv || (lg == best_tv && o < best_ti)) { best_tv = lg; best_ti = o; }
                } else {
                    int di = o - vocab_size;
                    if (lg > best_dv || (lg == best_dv && di < best_di)) { best_dv = lg; best_di = di; }
                }
            }
        }
        #pragma unroll
        for (int m = 16; m > 0; m >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, best_tv, m);
            int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_ti, m);
            if (ov > best_tv || (ov == best_tv && oi < best_ti)) { best_tv = ov; best_ti = oi; }
        }
        int lane = tid & 31, wid = tid >> 5;
        if (lane == 0) { sw_val[wid] = best_tv; sw_idx[wid] = best_ti; }
        __syncthreads();
        if (wid == 0) {
            int nwarps = blockDim.x >> 5;
            float v = (lane < nwarps) ? sw_val[lane] : -INFINITY;
            int32_t ix = (lane < nwarps) ? sw_idx[lane] : vocab_size;
            #pragma unroll
            for (int m = 16; m > 0; m >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, v, m);
                int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, ix, m);
                if (ov > v || (ov == v && oi < ix)) { v = ov; ix = oi; }
            }
            if (lane == 0) { cta_tok_val[cta_id] = v; cta_tok_idx[cta_id] = ix; }
        }
        __syncthreads();
        #pragma unroll
        for (int m = 16; m > 0; m >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, best_dv, m);
            int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_di, m);
            if (ov > best_dv || (ov == best_dv && oi < best_di)) { best_dv = ov; best_di = oi; }
        }
        if (lane == 0) { sw_val[wid] = best_dv; sw_idx[wid] = best_di; }
        __syncthreads();
        if (wid == 0) {
            int nwarps = blockDim.x >> 5;
            float v = (lane < nwarps) ? sw_val[lane] : -INFINITY;
            int32_t ix = (lane < nwarps) ? sw_idx[lane] : num_durs;
            #pragma unroll
            for (int m = 16; m > 0; m >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, v, m);
                int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, ix, m);
                if (ov > v || (ov == v && oi < ix)) { v = ov; ix = oi; }
            }
            if (lane == 0) { cta_dur_val[cta_id] = v; cta_dur_idx[cta_id] = ix; }
        }
        grid_barrier(sync, local_epoch, num_ctas);

        if (cta_id == 0 && tid == 0) {
            float tv = -INFINITY; int32_t ti = 0;
            float dv = -INFINITY; int32_t di = 0;
            for (int c = 0; c < num_ctas; ++c) {
                float cv = cta_tok_val[c]; int32_t ci = cta_tok_idx[c];
                if (cv > tv || (cv == tv && ci < ti)) { tv = cv; ti = ci; }
                float cdv = cta_dur_val[c]; int32_t cdi = cta_dur_idx[c];
                if (cdv > dv || (cdv == dv && cdi < di)) { dv = cdv; di = cdi; }
            }
            int32_t dur = (int32_t)((durations_packed >> (di * 8)) & 0xFFu);
            if (ti == blank_id) {
                sync->t += (dur > 0) ? dur : 1; sync->sym = 0;
            } else {
                int idx_o = sync->out_count;
                if (idx_o < max_out_tokens) {
                    out_tokens[idx_o] = ti; out_frames[idx_o] = sync->t; out_durs[idx_o] = dur;
                    sync->out_count = idx_o + 1;
                }
                sync->sym += 1;
                int adv = dur;
                if (adv == 0 && sync->sym >= max_sym) adv = 1;
                if (adv > 0) sync->sym = 0;
                sync->t += adv;
            }
            sync->last_tok = ti; sync->last_dur = dur;
        }
        grid_barrier(sync, local_epoch, num_ctas);

        int tok_decided = sync->last_tok;
        t_local = sync->t;
        n_out_local = sync->out_count;
        if (tok_decided != blank_id && t_local < T_enc) {
            tdt_pred_step_fp8(tok_decided, num_ctas, cta_id, H, w->emb,
                              w->w_ih0, w->s_ih0, w->w_hh0, w->s_hh0, w->b0,
                              w->w_ih1, w->s_ih1, w->w_hh1, w->s_hh1, w->b1,
                              w->proj_w, w->proj_s, w->proj_b,
                              h0, c0, h1, c1, h0_new, h1_new, dec_out, sync, local_epoch);
        }
    }
    if (cta_id == 0 && tid == 0) {
        *out_count = n_out_local;
    }
}

// ---------------------------------------------------------------------------
// 10. L2-Pinned INT8 __dp4a TDT Greedy Decoder (17.7 MB total, 7.5x fewer ALU!)
//     8 lanes/row x 5 exact 16B loads = 128B full cache line, 20 __dp4a/row!
//     Eliminates 2nd grid_barrier per frame (all CTAs deterministically reduce 48 locals!).
// ---------------------------------------------------------------------------

extern "C" __global__ void bark_quant_bf16_row_to_i8_kernel(
    const __nv_bfloat16* __restrict__ inp,
    int8_t* __restrict__ q_out,
    float* __restrict__ s_out,
    int rows,
    int K
) {
    int r = blockIdx.x;
    if (r >= rows) return;
    __shared__ float smem_red[8];
    const __nv_bfloat16* xr = inp + (size_t)r * K;
    float amax = 0.0f;
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        amax = fmaxf(amax, fabsf(__bfloat162float(xr[i])));
    }
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, m));
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) smem_red[wid] = amax;
    __syncthreads();
    if (wid == 0) {
        float x = (lane < 8) ? smem_red[lane] : 0.0f;
        #pragma unroll
        for (int m = 4; m > 0; m >>= 1) x = fmaxf(x, __shfl_xor_sync(0xFFFFFFFFu, x, m));
        if (lane == 0) smem_red[0] = (x > 0.0f) ? (x / 127.0f) : 1.0f;
    }
    __syncthreads();
    float scale = smem_red[0];
    float inv_s = 1.0f / scale;
    if (threadIdx.x == 0) s_out[r] = scale;
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        int q = __float2int_rn(__bfloat162float(xr[i]) * inv_s);
        q = max(-127, min(127, q));
        q_out[(size_t)r * K + i] = (int8_t)q;
    }
}

__device__ __forceinline__ int32_t pack_4xf32_to_s8(float a, float b, float c, float d, float inv_s) {
    int qa = max(-127, min(127, __float2int_rn(a * inv_s)));
    int qb = max(-127, min(127, __float2int_rn(b * inv_s)));
    int qc = max(-127, min(127, __float2int_rn(c * inv_s)));
    int qd = max(-127, min(127, __float2int_rn(d * inv_s)));
    return (qa & 0xFF) | ((qb & 0xFF) << 8) | ((qc & 0xFF) << 16) | ((qd & 0xFF) << 24);
}

__device__ __forceinline__ uint4 ld_pin_128_l2only(const void* p, uint64_t policy) {
    uint4 v;
    asm("ld.global.cg.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
        : "=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w)
        : "l"(p), "l"(policy));
    return v;
}

__device__ __forceinline__ float quant_f32_smem_to_i8(
    const float* __restrict__ sx,
    int32_t* __restrict__ sq,
    int H
) {
    __shared__ float smem_max[32];
    int tid = threadIdx.x;
    float amax = 0.0f;
    for (int i = tid; i < H; i += blockDim.x) amax = fmaxf(amax, fabsf(sx[i]));
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, m));
    int lane = tid & 31, wid = tid >> 5;
    if (lane == 0) smem_max[wid] = amax;
    __syncthreads();
    if (wid == 0) {
        int nwarps = blockDim.x >> 5;
        float x = (lane < nwarps) ? smem_max[lane] : 0.0f;
        #pragma unroll
        for (int m = 16; m > 0; m >>= 1) x = fmaxf(x, __shfl_xor_sync(0xFFFFFFFFu, x, m));
        if (lane == 0) smem_max[0] = (x > 0.0f) ? x : 1.0f;
    }
    __syncthreads();
    float s_max = smem_max[0];
    float inv_s = 127.0f / s_max;
    int h4 = H >> 2;
    for (int i = tid; i < h4; i += blockDim.x) {
        sq[i] = pack_4xf32_to_s8(sx[4 * i], sx[4 * i + 1], sx[4 * i + 2], sx[4 * i + 3], inv_s);
    }
    __syncthreads();
    return s_max * (1.0f / 127.0f);
}

__device__ __forceinline__ float dot_i8_dp4a_row8(
    const int8_t* __restrict__ wrow,
    float row_scale,
    const int32_t* __restrict__ sq,
    float x_scale,
    int lane8,
    uint64_t pol
) {
    int b0 = lane8 * 16;
    const int8_t* p = wrow + b0;
    // Issue all 5 x 16B loads up front with L1-bypass + L2 evict_last!
    uint4 v0 = ld_pin_128_l2only(p + 0,   pol);
    uint4 v1 = ld_pin_128_l2only(p + 128, pol);
    uint4 v2 = ld_pin_128_l2only(p + 256, pol);
    uint4 v3 = ld_pin_128_l2only(p + 384, pol);
    uint4 v4 = ld_pin_128_l2only(p + 512, pol);
    const int32_t* xq = sq + (b0 >> 2);
    int32_t acc = 0;
    acc = __dp4a((int32_t)v0.x, xq[0],   acc);
    acc = __dp4a((int32_t)v0.y, xq[1],   acc);
    acc = __dp4a((int32_t)v0.z, xq[2],   acc);
    acc = __dp4a((int32_t)v0.w, xq[3],   acc);
    acc = __dp4a((int32_t)v1.x, xq[32],  acc);
    acc = __dp4a((int32_t)v1.y, xq[33],  acc);
    acc = __dp4a((int32_t)v1.z, xq[34],  acc);
    acc = __dp4a((int32_t)v1.w, xq[35],  acc);
    acc = __dp4a((int32_t)v2.x, xq[64],  acc);
    acc = __dp4a((int32_t)v2.y, xq[65],  acc);
    acc = __dp4a((int32_t)v2.z, xq[66],  acc);
    acc = __dp4a((int32_t)v2.w, xq[67],  acc);
    acc = __dp4a((int32_t)v3.x, xq[96],  acc);
    acc = __dp4a((int32_t)v3.y, xq[97],  acc);
    acc = __dp4a((int32_t)v3.z, xq[98],  acc);
    acc = __dp4a((int32_t)v3.w, xq[99],  acc);
    acc = __dp4a((int32_t)v4.x, xq[128], acc);
    acc = __dp4a((int32_t)v4.y, xq[129], acc);
    acc = __dp4a((int32_t)v4.z, xq[130], acc);
    acc = __dp4a((int32_t)v4.w, xq[131], acc);
    uint32_t mask8 = 0xFFu << (threadIdx.x & 24);
    acc += __shfl_xor_sync(mask8, acc, 4);
    acc += __shfl_xor_sync(mask8, acc, 2);
    acc += __shfl_xor_sync(mask8, acc, 1);
    return (float)acc * (row_scale * x_scale);
}

__device__ __forceinline__ void tdt_pred_step_i8(
    int tok, int num_ctas, int cta_id, int H,
    const __nv_bfloat16* __restrict__ emb,
    const int8_t* __restrict__ w_ih0, const float* __restrict__ s_ih0,
    const int8_t* __restrict__ w_hh0, const float* __restrict__ s_hh0,
    const __nv_bfloat16* __restrict__ b0,
    const int8_t* __restrict__ w_ih1, const float* __restrict__ s_ih1,
    const int8_t* __restrict__ w_hh1, const float* __restrict__ s_hh1,
    const __nv_bfloat16* __restrict__ b1,
    const int8_t* __restrict__ proj_w, const float* __restrict__ proj_s,
    const __nv_bfloat16* __restrict__ proj_b,
    float* __restrict__ c0_cur, float* __restrict__ c0_nxt,
    float* __restrict__ c1_cur, float* __restrict__ c1_nxt,
    float* __restrict__ h0_state, float* __restrict__ h1_state,
    float* __restrict__ dec_out,
    float* __restrict__ gates,
    TdtSyncState* __restrict__ sync, uint32_t& local_epoch, uint64_t pol
) {
    __shared__ float s_x[640];
    __shared__ float s_h[640];
    __shared__ __align__(16) int32_t s_qx[160];
    __shared__ __align__(16) int32_t s_qh[160];
    int tid = threadIdx.x, stride = blockDim.x;
    int lane8 = tid & 7;
    int row_global = (cta_id * stride + tid) >> 3;
    int row_stride = (num_ctas * stride) >> 3;
    int H4 = 4 * H;

    // Layer 0 writes gates0; Layer 1 reads gates0 and writes gates1; Projector reads gates1! (0 race, 0 extra barrier!)
    float* gates0 = gates;
    float* gates1 = gates + H4;
    const __nv_bfloat16* emb_row = emb + (size_t)tok * H;
    for (int i = tid; i < H; i += stride) { s_x[i] = __bfloat162float(emb_row[i]); s_h[i] = h0_state[i]; }
    __syncthreads();
    float xs = quant_f32_smem_to_i8(s_x, s_qx, H);
    float hs = quant_f32_smem_to_i8(s_h, s_qh, H);
    for (int g = row_global; g < H4; g += row_stride) {
        float val = __bfloat162float(b0[g])
            + dot_i8_dp4a_row8(w_ih0 + (size_t)g * H, s_ih0[g], s_qx, xs, lane8, pol)
            + dot_i8_dp4a_row8(w_hh0 + (size_t)g * H, s_hh0[g], s_qh, hs, lane8, pol);
        if (lane8 == 0) gates0[g] = val;
    }
    grid_barrier(sync, local_epoch, num_ctas);

    for (int i = tid; i < H; i += stride) {
        float cn = fmaf(fast_sigmoid(gates0[H + i]), c0_cur[i],
                        fast_sigmoid(gates0[i]) * fast_tanh(gates0[2 * H + i]));
        float hn = fast_sigmoid(gates0[3 * H + i]) * fast_tanh(cn);
        s_x[i] = hn;
        s_h[i] = h1_state[i];
        if (cta_id == 0) { c0_nxt[i] = cn; h0_state[i] = hn; }
    }
    __syncthreads();
    xs = quant_f32_smem_to_i8(s_x, s_qx, H);
    hs = quant_f32_smem_to_i8(s_h, s_qh, H);
    for (int g = row_global; g < H4; g += row_stride) {
        float val = __bfloat162float(b1[g])
            + dot_i8_dp4a_row8(w_ih1 + (size_t)g * H, s_ih1[g], s_qx, xs, lane8, pol)
            + dot_i8_dp4a_row8(w_hh1 + (size_t)g * H, s_hh1[g], s_qh, hs, lane8, pol);
        if (lane8 == 0) gates1[g] = val;
    }
    grid_barrier(sync, local_epoch, num_ctas);

    for (int i = tid; i < H; i += stride) {
        float cn = fmaf(fast_sigmoid(gates1[H + i]), c1_cur[i],
                        fast_sigmoid(gates1[i]) * fast_tanh(gates1[2 * H + i]));
        float hn = fast_sigmoid(gates1[3 * H + i]) * fast_tanh(cn);
        s_x[i] = hn;
        if (cta_id == 0) { c1_nxt[i] = cn; h1_state[i] = hn; }
    }
    __syncthreads();
    xs = quant_f32_smem_to_i8(s_x, s_qx, H);
    for (int o = row_global; o < H; o += row_stride) {
        float val = __bfloat162float(proj_b[o])
            + dot_i8_dp4a_row8(proj_w + (size_t)o * H, proj_s[o], s_qx, xs, lane8, pol);
        if (lane8 == 0) dec_out[o] = val;
    }
    grid_barrier(sync, local_epoch, num_ctas);
}

extern "C" __global__ __launch_bounds__(512, 1) void bark_tdt_greedy_decode_i8_dp4a_kernel(
    const __nv_bfloat16* __restrict__ enc_proj,
    int T_enc, int H, int vocab_size, int blank_id, int num_durs,
    uint64_t durations_packed, int max_sym, int max_out_tokens,
    const TdtFp8Ptrs* __restrict__ w,
    uint8_t* __restrict__ workspace,
    int32_t* __restrict__ out_tokens,
    int32_t* __restrict__ out_frames,
    int32_t* __restrict__ out_durs,
    int32_t* __restrict__ out_count
) {
    int num_ctas = gridDim.x, cta_id = blockIdx.x, tid = threadIdx.x;
    int global_tid = cta_id * blockDim.x + tid;
    int global_stride = num_ctas * blockDim.x;
    TdtSyncState* sync = reinterpret_cast<TdtSyncState*>(workspace);
    float* fbuf = reinterpret_cast<float*>(workspace + 64);
    float* h0_state = fbuf + 0 * H; float* h1_state = fbuf + 1 * H;
    float* c0_a = fbuf + 2 * H; float* c0_b = fbuf + 3 * H;
    float* c1_a = fbuf + 4 * H; float* c1_b = fbuf + 5 * H;
    float* dec_out = fbuf + 6 * H;
    int pred_parity = 0;
    float* cta_tok_val_base = fbuf + 7 * H;
    int32_t* cta_tok_idx_base = reinterpret_cast<int32_t*>(cta_tok_val_base + 128);
    float* cta_dur_val_base = reinterpret_cast<float*>(cta_tok_idx_base + 128);
    int32_t* cta_dur_idx_base = reinterpret_cast<int32_t*>(cta_dur_val_base + 128);
    float* gates = reinterpret_cast<float*>(cta_dur_idx_base + 128);

    uint64_t pol = pol_l2_last();
    for (int i = global_tid; i < 6 * H; i += global_stride) fbuf[i] = 0.0f;
    __syncthreads();
    uint32_t local_epoch = 0u;
    grid_barrier(sync, local_epoch, num_ctas);

    tdt_pred_step_i8(blank_id, num_ctas, cta_id, H, w->emb,
                     reinterpret_cast<const int8_t*>(w->w_ih0), w->s_ih0,
                     reinterpret_cast<const int8_t*>(w->w_hh0), w->s_hh0, w->b0,
                     reinterpret_cast<const int8_t*>(w->w_ih1), w->s_ih1,
                     reinterpret_cast<const int8_t*>(w->w_hh1), w->s_hh1, w->b1,
                     reinterpret_cast<const int8_t*>(w->proj_w), w->proj_s, w->proj_b,
                     c0_a, c0_b, c1_a, c1_b, h0_state, h1_state, dec_out, gates, sync, local_epoch, pol);
    pred_parity ^= 1;

    __shared__ float s_jh[640];
    __shared__ __align__(16) int32_t s_qjh[160];
    __shared__ float sw_val[32];
    __shared__ int32_t sw_idx[32];
    int total_joint = vocab_size + num_durs;
    int t_local = 0, sym_local = 0, n_out_local = 0, step_parity = 0;
    const int8_t* jw = reinterpret_cast<const int8_t*>(w->joint_w);

    while (t_local < T_enc) {
        int slot_off = (step_parity & 1) * 64;
        float* cta_tok_val = cta_tok_val_base + slot_off;
        int32_t* cta_tok_idx = cta_tok_idx_base + slot_off;
        float* cta_dur_val = cta_dur_val_base + slot_off;
        int32_t* cta_dur_idx = cta_dur_idx_base + slot_off;
        step_parity ^= 1;
        const __nv_bfloat16* ep = enc_proj + (size_t)t_local * H;
        for (int i = tid; i < H; i += blockDim.x) {
            float v = __bfloat162float(ep[i]) + dec_out[i];
            s_jh[i] = (v > 0.0f) ? v : 0.0f;
        }
        __syncthreads();
        float jxs = quant_f32_smem_to_i8(s_jh, s_qjh, H);

        float best_tv = -INFINITY; int32_t best_ti = vocab_size;
        float best_dv = -INFINITY; int32_t best_di = num_durs;
        int lane8 = tid & 7;
        int row_global = (cta_id * blockDim.x + tid) >> 3;
        int row_stride = (num_ctas * blockDim.x) >> 3;
        for (int o = row_global; o < total_joint; o += row_stride) {
            float lg = __bfloat162float(w->joint_b[o])
                + dot_i8_dp4a_row8(jw + (size_t)o * H, w->joint_s[o], s_qjh, jxs, lane8, pol);
            if (lane8 == 0) {
                if (o < vocab_size) {
                    if (lg > best_tv || (lg == best_tv && o < best_ti)) { best_tv = lg; best_ti = o; }
                } else {
                    int di = o - vocab_size;
                    if (lg > best_dv || (lg == best_dv && di < best_di)) { best_dv = lg; best_di = di; }
                }
            }
        }
        #pragma unroll
        for (int m = 16; m > 0; m >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, best_tv, m);
            int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_ti, m);
            if (ov > best_tv || (ov == best_tv && oi < best_ti)) { best_tv = ov; best_ti = oi; }
        }
        int lane = tid & 31, wid = tid >> 5;
        if (lane == 0) { sw_val[wid] = best_tv; sw_idx[wid] = best_ti; }
        __syncthreads();
        if (wid == 0) {
            int nwarps = blockDim.x >> 5;
            float v = (lane < nwarps) ? sw_val[lane] : -INFINITY;
            int32_t ix = (lane < nwarps) ? sw_idx[lane] : vocab_size;
            #pragma unroll
            for (int m = 16; m > 0; m >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, v, m);
                int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, ix, m);
                if (ov > v || (ov == v && oi < ix)) { v = ov; ix = oi; }
            }
            if (lane == 0) { cta_tok_val[cta_id] = v; cta_tok_idx[cta_id] = ix; }
        }
        __syncthreads();
        #pragma unroll
        for (int m = 16; m > 0; m >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, best_dv, m);
            int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_di, m);
            if (ov > best_dv || (ov == best_dv && oi < best_di)) { best_dv = ov; best_di = oi; }
        }
        if (lane == 0) { sw_val[wid] = best_dv; sw_idx[wid] = best_di; }
        __syncthreads();
        if (wid == 0) {
            int nwarps = blockDim.x >> 5;
            float v = (lane < nwarps) ? sw_val[lane] : -INFINITY;
            int32_t ix = (lane < nwarps) ? sw_idx[lane] : num_durs;
            #pragma unroll
            for (int m = 16; m > 0; m >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, v, m);
                int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, ix, m);
                if (ov > v || (ov == v && oi < ix)) { v = ov; ix = oi; }
            }
            if (lane == 0) { cta_dur_val[cta_id] = v; cta_dur_idx[cta_id] = ix; }
        }
        // Single grid_barrier per joint step! All CTAs deterministically reduce the 48 CTA winners.
        grid_barrier(sync, local_epoch, num_ctas);

        // Wait: all CTAs reduce cta_tok_val[0..num_ctas] in warp 0 (384 bytes from L2) -> broadcast via sw_idx[0..1].
        if (wid == 0) {
            float tv = -INFINITY; int32_t ti = 0;
            float dv = -INFINITY; int32_t di = 0;
            for (int c = lane; c < num_ctas; c += 32) {
                float cv = cta_tok_val[c]; int32_t ci = cta_tok_idx[c];
                if (cv > tv || (cv == tv && ci < ti)) { tv = cv; ti = ci; }
                float cdv = cta_dur_val[c]; int32_t cdi = cta_dur_idx[c];
                if (cdv > dv || (cdv == dv && cdi < di)) { dv = cdv; di = cdi; }
            }
            #pragma unroll
            for (int m = 16; m > 0; m >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, tv, m);
                int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, ti, m);
                if (ov > tv || (ov == tv && oi < ti)) { tv = ov; ti = oi; }
                float odv = __shfl_xor_sync(0xFFFFFFFFu, dv, m);
                int32_t odi = __shfl_xor_sync(0xFFFFFFFFu, di, m);
                if (odv > dv || (odv == dv && odi < di)) { dv = odv; di = odi; }
            }
            if (lane == 0) { sw_idx[0] = ti; sw_idx[1] = di; }
        }
        __syncthreads();
        int32_t ti = sw_idx[0];
        int32_t di = sw_idx[1];
        int32_t dur = (int32_t)((durations_packed >> (di * 8)) & 0xFFu);
        if (ti == blank_id) {
            t_local += (dur > 0) ? dur : 1;
            sym_local = 0;
        } else {
            if (cta_id == 0 && tid == 0 && n_out_local < max_out_tokens) {
                out_tokens[n_out_local] = ti;
                out_frames[n_out_local] = t_local;
                out_durs[n_out_local] = dur;
            }
            n_out_local += 1;
            sym_local += 1;
            int adv = dur;
            if (adv == 0 && sym_local >= max_sym) adv = 1;
            if (adv > 0) sym_local = 0;
            t_local += adv;
            if (t_local < T_enc) {
                float* c0_cur = (pred_parity & 1) ? c0_b : c0_a;
                float* c0_nxt = (pred_parity & 1) ? c0_a : c0_b;
                float* c1_cur = (pred_parity & 1) ? c1_b : c1_a;
                float* c1_nxt = (pred_parity & 1) ? c1_a : c1_b;
                tdt_pred_step_i8(ti, num_ctas, cta_id, H, w->emb,
                                 reinterpret_cast<const int8_t*>(w->w_ih0), w->s_ih0,
                                 reinterpret_cast<const int8_t*>(w->w_hh0), w->s_hh0, w->b0,
                                 reinterpret_cast<const int8_t*>(w->w_ih1), w->s_ih1,
                                 reinterpret_cast<const int8_t*>(w->w_hh1), w->s_hh1, w->b1,
                                 reinterpret_cast<const int8_t*>(w->proj_w), w->proj_s, w->proj_b,
                                 c0_cur, c0_nxt, c1_cur, c1_nxt, h0_state, h1_state, dec_out, gates, sync, local_epoch, pol);
                pred_parity ^= 1;
            }
        }
    }
    if (cta_id == 0 && tid == 0) *out_count = n_out_local;
}

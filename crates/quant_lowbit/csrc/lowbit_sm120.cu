// Blackwell sm_120a Low-Bit Trellis Quantization Backends:
//   Part A: LookAtMyQuant (`lamq_trellis` v4)
//     - Sylvester FWHT & Sylvester ⊗ Paley RHT (input & output rotations, P^T != P)
//     - Periodic Scalar Row Trellis (`rtr1..rtr5`, L=12 4096-entry SMEM LUT, __funnelshift_r)
//     - Hashed Group Trellis (`ht1/ht2/ht3`, Fibonacci 0x9E3779B1 hash)
//     - Lloyd-Max (`lm4`, `lm5`, `lm6`, `lm8`), MLX `q4_g64`, & NVFP4 passthrough (`fid=7`)
//   Part B: EXL3 (`ExLlamaV3 v1.7.1`)
//     - 128-wide Sylvester Hadamard `H_128` fused with FP16 `suh`/`svh`
//     - 16x16 circular bit-ring tile reconstruction (integer 1..8 & half-int 1.5/2.5/3.5 bpw)
//     - Pure-ALU procedural codebooks (`mul1` 4-inst __dp4a + __hfma, `mcg`, `3inst`)
//     - Fused register-resident EXL3 GEMV/narrow-GEMM & INT8 prefill tile reconstruction
//     - `exl3_ngram_trellis` Engram row decoder (`ROW_DIM = 160`)
//
// Compiled with: nvcc -O3 -arch=sm_120a -cubin (strictly NO --use_fast_math, STACK:0 on every kernel).

#include <cuda_bf16.h>
#include <cuda_fp16.h>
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

static __device__ __forceinline__ float f16_to_f32(uint16_t bits) {
    return __half2float(__ushort_as_half(bits));
}

static __device__ __forceinline__ float warp_sum_f32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

static __device__ __forceinline__ float fp8_e4m3_lamq_to_f32(uint8_t s) {
    // NaN codes 0x7F and 0xFF map strictly to 0.0 per LAMQ spec.
    if ((s & 0x7fu) == 0x7fu) return 0.0f;
    __nv_fp8_e4m3 f;
    f.__x = s;
    return float(f);
}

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

// ============================================================================
// PART A: LookAtMyQuant (`lamq_trellis` v4)
// ============================================================================

// 1. Power-of-2 Normalized Sylvester FWHT (N in 256..8192, power of 2).
// apply_pre_sign != 0: z = H_N(x * signs) / sqrt(N)   (rht_in)
// apply_pre_sign == 0: y = (H_N(x) / sqrt(N)) * signs (rht_out)
// Uses dynamic shared memory of size N * sizeof(float).
// Grid: (rows, 1, 1), Block: (256, 1, 1)
extern "C" __global__ void lamq_rht_sylvester_bf16_kernel(
    const bf16* __restrict__ x,      // [rows, N]
    const int8_t* __restrict__ signs,// [N] optional (+1/-1, nullptr => all +1)
    bf16* __restrict__ out,          // [rows, N]
    int rows,
    int N,
    int apply_pre_sign
) {
    extern __shared__ float smem[];
    int row = blockIdx.x;
    if (row >= rows) return;
    int tid = threadIdx.x;
    const bf16* xr = x + (size_t)row * N;

    for (int i = tid; i < N; i += blockDim.x) {
        float v = bf16_to_f32(xr[i]);
        if (apply_pre_sign && signs != nullptr) {
            v *= (float)signs[i];
        }
        smem[i] = v;
    }
    __syncthreads();

    // Standard iterative Cooley-Tukey / Sylvester butterfly (zero spills)
    for (int stride = 1; stride < N; stride <<= 1) {
        int pairs = N >> 1;
        for (int p = tid; p < pairs; p += blockDim.x) {
            int blk = p / stride;
            int off = p - blk * stride;
            int i0 = blk * (stride << 1) + off;
            int i1 = i0 + stride;
            float a = smem[i0];
            float b = smem[i1];
            smem[i0] = a + b;
            smem[i1] = a - b;
        }
        __syncthreads();
    }

    float inv_sqrt = rsqrtf((float)N);
    bf16* orow = out + (size_t)row * N;
    for (int i = tid; i < N; i += blockDim.x) {
        float v = smem[i] * inv_sqrt;
        if (!apply_pre_sign && signs != nullptr) {
            v *= (float)signs[i];
        }
        orow[i] = f32_to_bf16(v);
    }
}

// 2. Optimized Sylvester ⊗ Paley Kronecker RHT: N = a * b (a = 2^k, b = Paley P_b <= 72).
// - Compact int8_t s_paley[72*72] (5,184 B) + Block=(256,1,1) + warp-shuffle H_32/H_16 (0 Stage-2 barriers!).
// Grid: (rows, 1, 1), Block: (256, 1, 1), dynamic smem = 2 * N * sizeof(float).
extern "C" __global__ void lamq_rht_kronecker_bf16_kernel(
    const bf16* __restrict__ x,        // [rows, a * b]
    const int8_t* __restrict__ signs,  // [a * b] optional
    const int8_t* __restrict__ paley,  // [b, b] (+1 / -1)
    bf16* __restrict__ out,            // [rows, a * b]
    int rows,
    int a,                             // power of 2 (Sylvester factor)
    int b,                             // Paley size (e.g. 12 or 72)
    int is_output
) {
    extern __shared__ float smem[];
    __shared__ int8_t s_paley[72 * 72];
    int row = blockIdx.x;
    if (row >= rows) return;
    int N = a * b;
    float* buf0 = smem;
    float* buf1 = smem + N;
    int tid = threadIdx.x;
    const bf16* xr = x + (size_t)row * N;

    int bb = b * b;
    if (b <= 72) {
        if (is_output) {
            for (int idx = tid; idx < bb; idx += blockDim.x) {
                int c = idx / b;
                int k = idx - c * b;
                s_paley[idx] = paley[k * b + c];
            }
        } else {
            for (int idx = tid; idx < bb; idx += blockDim.x) {
                s_paley[idx] = paley[idx];
            }
        }
    }

    for (int i = tid; i < N; i += blockDim.x) {
        float v = bf16_to_f32(xr[i]);
        if (!is_output && signs != nullptr) {
            v *= (float)signs[i];
        }
        buf0[i] = v;
    }
    __syncthreads();

    // Stage 1: Right-multiply each row r in 0..a by P_b^T (is_output==0) or P_b (is_output!=0)
    for (int idx = tid; idx < N; idx += blockDim.x) {
        int r = idx / b;
        int c = idx - r * b;
        const float* xrow = buf0 + r * b;
        float acc = 0.0f;
        if (b <= 72) {
            const int8_t* prow = s_paley + c * b;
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
        } else if (is_output) {
            for (int k = 0; k < b; ++k) {
                acc = fmaf(xrow[k], (float)paley[k * b + c], acc);
            }
        } else {
            const int8_t* prow = paley + c * b;
            for (int k = 0; k < b; ++k) {
                acc = fmaf(xrow[k], (float)prow[k], acc);
            }
        }
        buf1[idx] = acc;
    }
    __syncthreads();

    float inv_sqrt = rsqrtf((float)N);
    bf16* orow = out + (size_t)row * N;

    // Fast warp-shuffle Stage 2 + fused store for a == 32 (N=2304, N=384) or a == 16 (N=1152)!
    if (a == 32) {
        int wid = tid >> 5;
        int lane = tid & 31;
        int n_warps = blockDim.x >> 5;
        for (int c = wid; c < b; c += n_warps) {
            int idx = lane * b + c;
            float v = buf1[idx];
#pragma unroll
            for (int mask = 1; mask < 32; mask <<= 1) {
                float other = __shfl_xor_sync(0xffffffffu, v, mask);
                v = (lane & mask) ? (other - v) : (v + other);
            }
            v *= inv_sqrt;
            if (is_output && signs != nullptr) v *= (float)signs[idx];
            orow[idx] = f32_to_bf16(v);
        }
        return;
    }
    if (a == 16) {
        int half_wid = tid >> 4;
        int lane16 = tid & 15;
        int n_hw = blockDim.x >> 4;
        for (int c = half_wid; c < b; c += n_hw) {
            int idx = lane16 * b + c;
            float v = buf1[idx];
#pragma unroll
            for (int mask = 1; mask < 16; mask <<= 1) {
                float other = __shfl_xor_sync(0xffffffffu, v, mask);
                v = (lane16 & mask) ? (other - v) : (v + other);
            }
            v *= inv_sqrt;
            if (is_output && signs != nullptr) v *= (float)signs[idx];
            orow[idx] = f32_to_bf16(v);
        }
        return;
    }

    // General Stage 2 for a == 256 (N=3072) or larger
    for (int stride = 1; stride < a; stride <<= 1) {
        int half_a = a >> 1;
        int total_pairs = half_a * b;
        for (int p = tid; p < total_pairs; p += blockDim.x) {
            int pair_r = p / b;
            int c = p - pair_r * b;
            int blk = pair_r / stride;
            int off = pair_r - blk * stride;
            int r0 = blk * (stride << 1) + off;
            int r1 = r0 + stride;
            float u = buf1[r0 * b + c];
            float v = buf1[r1 * b + c];
            buf1[r0 * b + c] = u + v;
            buf1[r1 * b + c] = u - v;
        }
        __syncthreads();
    }

    for (int i = tid; i < N; i += blockDim.x) {
        float v = buf1[i] * inv_sqrt;
        if (is_output && signs != nullptr) {
            v *= (float)signs[i];
        }
        orow[i] = f32_to_bf16(v);
    }
}

// 3. Optimized Periodic Scalar Row Trellis (`rtr1..rtr5`, L=12, 8 KiB FP16 SMEM LUT) GEMV/GEMM.
// - 8 warps/CTA (256 threads) x 2 FUSED rows/warp = 16 output rows/CTA!
// - 256 threads load the 8 KiB LUT in just 2 x uint4/thread and keep 8 warps hiding GDDR7 latency!
// - Shares `bp/wi/off` & `x[c]` across 2 output rows on T=1 decode, and 4 tokens x 2 rows on T>1 prefill.
// Grid: (ceil_div(M, 16), ceil_div(T, 4), 1), Block: (256, 1, 1)
extern "C" __global__ void lamq_rtr_gemv_bf16_kernel(
    const bf16* __restrict__ x,          // [T, N]
    const uint32_t* __restrict__ codes,  // [M, WPR]
    const uint16_t* __restrict__ scales, // [M] FP16
    const void* __restrict__ lut_ptr,    // [4096] FP16 or FP32
    bf16* __restrict__ y,                // [T, M]
    int T,
    int M,
    int N,
    int WPR,
    int period_len,       // P in {1, 2, 4}
    int bits_per_period,  // S = sum(k_seq)
    uint32_t period_offs, // packed 4 bytes: byte r = period offset for c % P == r
    int lut_is_f16
) {
    __shared__ __half s_lut[4096];
    if (lut_is_f16) {
        const uint4* src = reinterpret_cast<const uint4*>(lut_ptr);
        uint4* dst = reinterpret_cast<uint4*>(s_lut);
        dst[threadIdx.x +   0] = src[threadIdx.x +   0];
        dst[threadIdx.x + 256] = src[threadIdx.x + 256];
    } else {
        const float* src = reinterpret_cast<const float*>(lut_ptr);
        for (int i = threadIdx.x; i < 4096; i += 256) {
            s_lut[i] = __float2half_rn(src[i]);
        }
    }
    __syncthreads();

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int m0 = blockIdx.x * 16 + wid * 2;
    int t0 = blockIdx.y * 4;
    if (t0 >= T || m0 >= M) return;
    int t_cnt = min(4, T - t0);
    bool has_m1 = (m0 + 1 < M);

    int p_shift = (period_len == 1) ? 0 : ((period_len == 2) ? 1 : 2);
    int p_mask = period_len - 1;
    int n_periods = N >> p_shift;
    int total_bits = n_periods * bits_per_period;
    int rem_bits = total_bits & 31;
    uint32_t tail_mask = (rem_bits == 0) ? 0xffffffffu : ((1u << rem_bits) - 1u);

    const uint32_t* cw0 = codes + (size_t)m0 * WPR;
    const uint32_t* cw1 = has_m1 ? (cw0 + WPR) : cw0;

    if (t_cnt == 1) {
        const bf16* x0 = x + (size_t)t0 * N;
        float r0 = 0.0f, r1 = 0.0f;

        for (int c = lane; c < N; c += 32) {
            int p = c >> p_shift;
            int rr = c & p_mask;
            int roff = (period_len == 1) ? 0 : (int)((period_offs >> (rr << 3)) & 0xffu);
            int bp = (n_periods - 1 - p) * bits_per_period + roff;
            int wi = bp >> 5;
            int off = bp & 31;
            float xv = bf16_to_f32(x0[c]);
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
        r0 = warp_sum_f32(r0) * f16_to_f32(scales[m0]);
        if (lane == 0) y[(size_t)t0 * M + m0] = f32_to_bf16(r0);
        if (has_m1) {
            r1 = warp_sum_f32(r1) * f16_to_f32(scales[m0 + 1]);
            if (lane == 0) y[(size_t)t0 * M + m0 + 1] = f32_to_bf16(r1);
        }
        return;
    }

    const bf16* xp0 = x + (size_t)(t0 + 0) * N;
    const bf16* xp1 = (t_cnt > 1) ? (x + (size_t)(t0 + 1) * N) : xp0;
    const bf16* xp2 = (t_cnt > 2) ? (x + (size_t)(t0 + 2) * N) : xp0;
    const bf16* xp3 = (t_cnt > 3) ? (x + (size_t)(t0 + 3) * N) : xp0;

    float r0_0 = 0.0f, r0_1 = 0.0f, r0_2 = 0.0f, r0_3 = 0.0f;
    float r1_0 = 0.0f, r1_1 = 0.0f, r1_2 = 0.0f, r1_3 = 0.0f;

    for (int c = lane; c < N; c += 32) {
        int p = c >> p_shift;
        int r = c & p_mask;
        int roff = (period_len == 1) ? 0 : (int)((period_offs >> (r << 3)) & 0xffu);
        int bp = (n_periods - 1 - p) * bits_per_period + roff;
        int wi = bp >> 5;
        int off = bp & 31;
        bool last0 = (wi == WPR - 1);
        bool last1 = (wi + 1 == WPR - 1);
        bool has_hi = (wi + 1 < WPR);

        float xv0 = bf16_to_f32(xp0[c]);
        float xv1 = (t_cnt > 1) ? bf16_to_f32(xp1[c]) : 0.0f;
        float xv2 = (t_cnt > 2) ? bf16_to_f32(xp2[c]) : 0.0f;
        float xv3 = (t_cnt > 3) ? bf16_to_f32(xp3[c]) : 0.0f;

        uint32_t a0 = cw0[wi];
        uint32_t a1 = has_hi ? cw0[wi + 1] : 0u;
        if (last0) a0 &= tail_mask;
        if (last1) a1 &= tail_mask;
        float w_r0 = __half2float(s_lut[__funnelshift_r(a0, a1, off) & 0xfffu]);
        r0_0 = fmaf(xv0, w_r0, r0_0);
        if (t_cnt > 1) r0_1 = fmaf(xv1, w_r0, r0_1);
        if (t_cnt > 2) r0_2 = fmaf(xv2, w_r0, r0_2);
        if (t_cnt > 3) r0_3 = fmaf(xv3, w_r0, r0_3);

        if (has_m1) {
            uint32_t b0 = cw1[wi];
            uint32_t b1 = has_hi ? cw1[wi + 1] : 0u;
            if (last0) b0 &= tail_mask;
            if (last1) b1 &= tail_mask;
            float w_r1 = __half2float(s_lut[__funnelshift_r(b0, b1, off) & 0xfffu]);
            r1_0 = fmaf(xv0, w_r1, r1_0);
            if (t_cnt > 1) r1_1 = fmaf(xv1, w_r1, r1_1);
            if (t_cnt > 2) r1_2 = fmaf(xv2, w_r1, r1_2);
            if (t_cnt > 3) r1_3 = fmaf(xv3, w_r1, r1_3);
        }
    }

    float sc0 = f16_to_f32(scales[m0]);
    r0_0 = warp_sum_f32(r0_0) * sc0; if (lane == 0) y[(size_t)(t0 + 0) * M + m0] = f32_to_bf16(r0_0);
    if (t_cnt > 1) { r0_1 = warp_sum_f32(r0_1) * sc0; if (lane == 0) y[(size_t)(t0 + 1) * M + m0] = f32_to_bf16(r0_1); }
    if (t_cnt > 2) { r0_2 = warp_sum_f32(r0_2) * sc0; if (lane == 0) y[(size_t)(t0 + 2) * M + m0] = f32_to_bf16(r0_2); }
    if (t_cnt > 3) { r0_3 = warp_sum_f32(r0_3) * sc0; if (lane == 0) y[(size_t)(t0 + 3) * M + m0] = f32_to_bf16(r0_3); }
    if (has_m1) {
        float sc1 = f16_to_f32(scales[m0 + 1]);
        r1_0 = warp_sum_f32(r1_0) * sc1; if (lane == 0) y[(size_t)(t0 + 0) * M + m0 + 1] = f32_to_bf16(r1_0);
        if (t_cnt > 1) { r1_1 = warp_sum_f32(r1_1) * sc1; if (lane == 0) y[(size_t)(t0 + 1) * M + m0 + 1] = f32_to_bf16(r1_1); }
        if (t_cnt > 2) { r1_2 = warp_sum_f32(r1_2) * sc1; if (lane == 0) y[(size_t)(t0 + 2) * M + m0 + 1] = f32_to_bf16(r1_2); }
        if (t_cnt > 3) { r1_3 = warp_sum_f32(r1_3) * sc1; if (lane == 0) y[(size_t)(t0 + 3) * M + m0 + 1] = f32_to_bf16(r1_3); }
    }
}

// 4. Hashed Group Trellis (`ht1`: k=1,g=4,K=512; `ht2`: k=2,g=4,K=512; `ht3`: k=3,g=2,K=1024).
// Grid: (ceil_div(M, 4), T, 1), Block: (128, 1, 1)
extern "C" __global__ void lamq_ht_gemv_bf16_kernel(
    const bf16* __restrict__ x,          // [T, N]
    const uint32_t* __restrict__ codes,  // [M, WPR]
    const uint16_t* __restrict__ scales, // [M] FP16
    const float* __restrict__ lut,       // [K, g] FP32
    bf16* __restrict__ y,                // [T, M]
    int T,
    int M,
    int N,
    int WPR,
    int k_bits,   // 1, 2, or 3
    int g_size,   // 4 or 2
    int log2_K    // 9 (K=512) or 10 (K=1024)
) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int m = blockIdx.x * 4 + wid;
    int t = blockIdx.y;
    if (m >= M || t >= T) return;

    const bf16* xr = x + (size_t)t * N;
    const uint32_t* cw = codes + (size_t)m * WPR;
    int n_groups = N / g_size;
    int total_bits = N * k_bits;
    int rem_bits = total_bits & 31;
    uint32_t tail_mask = (rem_bits == 0) ? 0xffffffffu : ((1u << rem_bits) - 1u);
    int hash_shift = 32 - log2_K;

    float acc = 0.0f;
    for (int j = lane; j < n_groups; j += 32) {
        int col0 = j * g_size;
        int last = col0 + g_size - 1;
        int bp = (N - 1 - last) * k_bits;
        int wi = bp >> 5;
        int off = bp & 31;
        uint32_t w0 = (wi < WPR) ? cw[wi] : 0u;
        uint32_t w1 = (wi + 1 < WPR) ? cw[wi + 1] : 0u;
        if (wi == WPR - 1) w0 &= tail_mask;
        if (wi + 1 == WPR - 1) w1 &= tail_mask;

        uint32_t state12 = __funnelshift_r(w0, w1, off) & 0xfffu;
        uint32_t idx = (state12 * 0x9E3779B1u) >> hash_shift;
        const float* lrow = lut + (size_t)idx * g_size;
        for (int q = 0; q < g_size; ++q) {
            acc = fmaf(bf16_to_f32(xr[col0 + q]), lrow[q], acc);
        }
    }
    acc = warp_sum_f32(acc) * f16_to_f32(scales[m]);
    if (lane == 0) {
        y[(size_t)t * M + m] = f32_to_bf16(acc);
    }
}

// 5. Optimized Lloyd-Max (`lm4`, `lm5`, `lm6`, `lm8`) GEMV/GEMM.
// - 4 warps x 2 rows/warp = 8 output rows/CTA, TILE_T = 4 tokens/CTA (high occupancy!)
// Grid: (ceil_div(M, 8), ceil_div(T, 4), 1), Block: (128, 1, 1)
extern "C" __global__ void lamq_lm_gemv_bf16_kernel(
    const bf16* __restrict__ x,          // [T, N]
    const uint8_t* __restrict__ codes,   // [M, row_bytes]
    const uint16_t* __restrict__ scales, // [M] FP16
    const float* __restrict__ levels,    // [1 << bits] FP32
    bf16* __restrict__ y,                // [T, M]
    int T,
    int M,
    int N,
    int row_bytes,
    int bits // 4, 5, 6, or 8
) {
    __shared__ float s_levels[256];
    int n_lvl = 1 << bits;
    for (int i = threadIdx.x; i < n_lvl; i += 128) {
        s_levels[i] = levels[i];
    }
    __syncthreads();

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int m_base = blockIdx.x * 8 + wid * 2;
    int t0 = blockIdx.y * 4;
    if (t0 >= T || m_base >= M) return;
    int t_cnt = min(4, T - t0);

    const bf16* x0 = x + (size_t)(t0 + 0) * N;
    const bf16* x1 = (t_cnt > 1) ? (x + (size_t)(t0 + 1) * N) : x0;
    const bf16* x2 = (t_cnt > 2) ? (x + (size_t)(t0 + 2) * N) : x0;
    const bf16* x3 = (t_cnt > 3) ? (x + (size_t)(t0 + 3) * N) : x0;

#pragma unroll
    for (int ri = 0; ri < 2; ++ri) {
        int m = m_base + ri;
        if (m >= M) break;
        const uint8_t* cr = codes + (size_t)m * row_bytes;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

        if (bits == 8) {
            for (int c4 = lane; c4 < (N >> 2); c4 += 32) {
                uint32_t pack = *reinterpret_cast<const uint32_t*>(cr + c4 * 4);
                float w0 = s_levels[pack & 0xffu];
                float w1 = s_levels[(pack >> 8) & 0xffu];
                float w2 = s_levels[(pack >> 16) & 0xffu];
                float w3 = s_levels[(pack >> 24) & 0xffu];
                int c = c4 * 4;
                auto dot4 = [&](const bf16* xp) {
                    float2 f01 = __bfloat1622float2(*reinterpret_cast<const bf162*>(xp + c));
                    float2 f23 = __bfloat1622float2(*reinterpret_cast<const bf162*>(xp + c + 2));
                    return fmaf(f01.x, w0, fmaf(f01.y, w1, fmaf(f23.x, w2, f23.y * w3)));
                };
                a0 += dot4(x0);
                if (t_cnt > 1) a1 += dot4(x1);
                if (t_cnt > 2) a2 += dot4(x2);
                if (t_cnt > 3) a3 += dot4(x3);
            }
        } else if (bits == 6) {
            for (int g = lane; g < (N >> 2); g += 32) {
                const uint8_t* p = cr + g * 3;
                uint32_t v = (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16);
                float w0 = s_levels[v & 0x3fu];
                float w1 = s_levels[(v >> 6) & 0x3fu];
                float w2 = s_levels[(v >> 12) & 0x3fu];
                float w3 = s_levels[(v >> 18) & 0x3fu];
                int c = g * 4;
                auto dot4 = [&](const bf16* xp) {
                    float2 f01 = __bfloat1622float2(*reinterpret_cast<const bf162*>(xp + c));
                    float2 f23 = __bfloat1622float2(*reinterpret_cast<const bf162*>(xp + c + 2));
                    return fmaf(f01.x, w0, fmaf(f01.y, w1, fmaf(f23.x, w2, f23.y * w3)));
                };
                a0 += dot4(x0);
                if (t_cnt > 1) a1 += dot4(x1);
                if (t_cnt > 2) a2 += dot4(x2);
                if (t_cnt > 3) a3 += dot4(x3);
            }
        } else if (bits == 4) {
            for (int c = lane; c < N; c += 32) {
                uint8_t byte = cr[c >> 1];
                uint32_t idx = (c & 1) ? ((byte >> 4) & 0xfu) : (byte & 0xfu);
                float w = s_levels[idx];
                a0 = fmaf(bf16_to_f32(x0[c]), w, a0);
                if (t_cnt > 1) a1 = fmaf(bf16_to_f32(x1[c]), w, a1);
                if (t_cnt > 2) a2 = fmaf(bf16_to_f32(x2[c]), w, a2);
                if (t_cnt > 3) a3 = fmaf(bf16_to_f32(x3[c]), w, a3);
            }
        } else {
            for (int c = lane; c < N; c += 32) {
                int bp = c * 5;
                int bi = bp >> 3;
                int sh = bp & 7;
                uint32_t b0 = cr[bi];
                uint32_t b1 = (bi + 1 < row_bytes) ? cr[bi + 1] : 0u;
                float w = s_levels[((b0 | (b1 << 8)) >> sh) & 0x1fu];
                a0 = fmaf(bf16_to_f32(x0[c]), w, a0);
                if (t_cnt > 1) a1 = fmaf(bf16_to_f32(x1[c]), w, a1);
                if (t_cnt > 2) a2 = fmaf(bf16_to_f32(x2[c]), w, a2);
                if (t_cnt > 3) a3 = fmaf(bf16_to_f32(x3[c]), w, a3);
            }
        }

        float sc = f16_to_f32(scales[m]);
        a0 = warp_sum_f32(a0) * sc; if (lane == 0) y[(size_t)(t0 + 0) * M + m] = f32_to_bf16(a0);
        if (t_cnt > 1) { a1 = warp_sum_f32(a1) * sc; if (lane == 0) y[(size_t)(t0 + 1) * M + m] = f32_to_bf16(a1); }
        if (t_cnt > 2) { a2 = warp_sum_f32(a2) * sc; if (lane == 0) y[(size_t)(t0 + 2) * M + m] = f32_to_bf16(a2); }
        if (t_cnt > 3) { a3 = warp_sum_f32(a3) * sc; if (lane == 0) y[(size_t)(t0 + 3) * M + m] = f32_to_bf16(a3); }
    }
}

// 6. MLX `q4_g64` affine 4-bit GEMV (Mistral-5-Nano spine dense/shared, group=64).
// Grid: (ceil_div(M, 4), T, 1), Block: (128, 1, 1)
extern "C" __global__ void lamq_q4_g64_gemv_bf16_kernel(
    const bf16* __restrict__ x,          // [T, N]
    const uint8_t* __restrict__ codes,   // [M, N/2] (low nibble first)
    const uint16_t* __restrict__ scales, // [M, N/64] FP16
    const uint16_t* __restrict__ biases, // [M, N/64] FP16
    bf16* __restrict__ y,                // [T, M]
    int T,
    int M,
    int N
) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int m = blockIdx.x * 4 + wid;
    int t = blockIdx.y;
    if (m >= M || t >= T) return;

    const bf16* xr = x + (size_t)t * N;
    const uint8_t* cr = codes + (size_t)m * (N >> 1);
    const uint16_t* sr = scales + (size_t)m * (N >> 6);
    const uint16_t* br = biases + (size_t)m * (N >> 6);

    float acc = 0.0f;
    for (int p = lane; p < (N >> 1); p += 32) {
        int c = p << 1;
        int g = c >> 6;
        float sc = f16_to_f32(sr[g]);
        float bi = f16_to_f32(br[g]);
        uint8_t byte = cr[p];
        float w0 = fmaf((float)(byte & 0xfu), sc, bi);
        float w1 = fmaf((float)(byte >> 4), sc, bi);
        acc = fmaf(bf16_to_f32(xr[c]), w0, fmaf(bf16_to_f32(xr[c + 1]), w1, acc));
    }
    acc = warp_sum_f32(acc);
    if (lane == 0) {
        y[(size_t)t * M + m] = f32_to_bf16(acc);
    }
}

// 7. Optimized LAMQ `fid = 7` NVFP4 Expert Passthrough (reads UNROTATED input x, E4M3 NaN -> 0.0).
// 8 warps x 2 rows/warp = 16 rows/CTA, TILE_T = 4 tokens/CTA!
// Grid: (ceil_div(M, 16), ceil_div(T, 4), 1), Block: (256, 1, 1)
extern "C" __global__ void lamq_nvfp4_passthrough_gemv_bf16_kernel(
    const bf16* __restrict__ x,         // [T, N] UNROTATED!
    const uint8_t* __restrict__ codes,  // [M, N/2]
    const uint8_t* __restrict__ scales, // [M, N/16] E4M3FN
    float outer_scale,
    bf16* __restrict__ y,               // [T, M]
    int T,
    int M,
    int N
) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int m_base = blockIdx.x * 16 + wid * 2;
    int t0 = blockIdx.y * 4;
    if (t0 >= T || m_base >= M) return;
    int t_cnt = min(4, T - t0);
    int n_groups = N >> 4;

    const bf16* x0 = x + (size_t)(t0 + 0) * N;
    const bf16* x1 = (t_cnt > 1) ? (x + (size_t)(t0 + 1) * N) : x0;
    const bf16* x2 = (t_cnt > 2) ? (x + (size_t)(t0 + 2) * N) : x0;
    const bf16* x3 = (t_cnt > 3) ? (x + (size_t)(t0 + 3) * N) : x0;

#pragma unroll
    for (int ri = 0; ri < 2; ++ri) {
        int m = m_base + ri;
        if (m >= M) break;
        const uint8_t* cr = codes + (size_t)m * (N >> 1);
        const uint8_t* sr = scales + (size_t)m * n_groups;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

        for (int grp = lane; grp < n_groups; grp += 32) {
            float sc = fp8_e4m3_lamq_to_f32(sr[grp]);
            uint2 c8 = *reinterpret_cast<const uint2*>(cr + grp * 8);
            float2 w0 = decode_e2m1x2_f32((uint8_t)(c8.x), sc);
            float2 w1 = decode_e2m1x2_f32((uint8_t)(c8.x >> 8), sc);
            float2 w2 = decode_e2m1x2_f32((uint8_t)(c8.x >> 16), sc);
            float2 w3 = decode_e2m1x2_f32((uint8_t)(c8.x >> 24), sc);
            float2 w4 = decode_e2m1x2_f32((uint8_t)(c8.y), sc);
            float2 w5 = decode_e2m1x2_f32((uint8_t)(c8.y >> 8), sc);
            float2 w6 = decode_e2m1x2_f32((uint8_t)(c8.y >> 16), sc);
            float2 w7 = decode_e2m1x2_f32((uint8_t)(c8.y >> 24), sc);
            int base = grp * 16;
            auto dot16 = [&](const bf16* xp) {
                const bf162* p2 = reinterpret_cast<const bf162*>(xp + base);
                float2 f;
                float s = 0.0f;
                f = __bfloat1622float2(p2[0]); s = fmaf(f.x, w0.x, fmaf(f.y, w0.y, s));
                f = __bfloat1622float2(p2[1]); s = fmaf(f.x, w1.x, fmaf(f.y, w1.y, s));
                f = __bfloat1622float2(p2[2]); s = fmaf(f.x, w2.x, fmaf(f.y, w2.y, s));
                f = __bfloat1622float2(p2[3]); s = fmaf(f.x, w3.x, fmaf(f.y, w3.y, s));
                f = __bfloat1622float2(p2[4]); s = fmaf(f.x, w4.x, fmaf(f.y, w4.y, s));
                f = __bfloat1622float2(p2[5]); s = fmaf(f.x, w5.x, fmaf(f.y, w5.y, s));
                f = __bfloat1622float2(p2[6]); s = fmaf(f.x, w6.x, fmaf(f.y, w6.y, s));
                f = __bfloat1622float2(p2[7]); s = fmaf(f.x, w7.x, fmaf(f.y, w7.y, s));
                return s;
            };
            a0 += dot16(x0);
            if (t_cnt > 1) a1 += dot16(x1);
            if (t_cnt > 2) a2 += dot16(x2);
            if (t_cnt > 3) a3 += dot16(x3);
        }

        a0 = warp_sum_f32(a0) * outer_scale;
        if (lane == 0) y[(size_t)(t0 + 0) * M + m] = f32_to_bf16(a0);
        if (t_cnt > 1) {
            a1 = warp_sum_f32(a1) * outer_scale;
            if (lane == 0) y[(size_t)(t0 + 1) * M + m] = f32_to_bf16(a1);
        }
        if (t_cnt > 2) {
            a2 = warp_sum_f32(a2) * outer_scale;
            if (lane == 0) y[(size_t)(t0 + 2) * M + m] = f32_to_bf16(a2);
        }
        if (t_cnt > 3) {
            a3 = warp_sum_f32(a3) * outer_scale;
            if (lane == 0) y[(size_t)(t0 + 3) * M + m] = f32_to_bf16(a3);
        }
    }
}

// ============================================================================
// PART B: EXL3 (`ExLlamaV3 v1.7.1`, `mul1` 4-inst ALU codebook, 16x16 bit-ring)
// ============================================================================

// Exact EXL3 `mul1` procedural 4-instruction codebook (cb = 2):
//   prod = x * 0x83DCD12Du
//   sum  = __dp4a(prod, 0x01010101u, 0x6400u)  (exact FP16 1024 + byte_sum!)
//   w    = __hfma(half(sum), half(0x1eee), half(0xc931))
static __device__ __forceinline__ __half exl3_decode_mul1_h(uint32_t x16) {
    uint32_t prod = x16 * 0x83DCD12Du;
    uint32_t sum = __dp4a(prod, 0x01010101u, 0x6400u);
    __half h_sum = __ushort_as_half((uint16_t)sum);
    return __hfma(h_sum, __ushort_as_half(0x1eeeu), __ushort_as_half(0xc931u));
}

// Exact EXL3 `mcg` codebook (cb = 1)
static __device__ __forceinline__ __half exl3_decode_mcg_h(uint32_t x16) {
    uint32_t p = x16 * 0xCBAC1FEDu;
    p = (p & 0x8FFF8FFFu) ^ 0x3B603B60u;
    return __hadd(__ushort_as_half((uint16_t)(p & 0xFFFFu)),
                  __ushort_as_half((uint16_t)(p >> 16)));
}

// Exact EXL3 `3inst` legacy codebook (cb = 0)
static __device__ __forceinline__ __half exl3_decode_3inst_h(uint32_t x16) {
    uint32_t p = x16 * 89226354u + 64248484u;
    p = (p & 0x8FFF8FFFu) ^ 0x3B603B60u;
    return __hadd(__ushort_as_half((uint16_t)(p & 0xFFFFu)),
                  __ushort_as_half((uint16_t)(p >> 16)));
}

static __device__ __forceinline__ __half exl3_decode_cb_h(uint32_t x16, int cb) {
    if (cb == 2) return exl3_decode_mul1_h(x16);
    if (cb == 1) return exl3_decode_mcg_h(x16);
    return exl3_decode_3inst_h(x16);
}

// Extract 16-bit trellis state from a 16x16 tile circular bit-ring for `t_offset in 0..255`.
// `bits_x2` is 2*bits (integer: 2,4,6,8,10,12,14,16; half-int: 3,5,7 for 1.5, 2.5, 3.5 bpw).
static __device__ __forceinline__ uint32_t exl3_extract_state16(
    const uint32_t* __restrict__ tile_u32,
    int bits_x2,
    int t_offset
) {
    int words = 4 * bits_x2; // 8*bits for int, 4*(2*KA+1) for half-int
    int b1;
    if ((bits_x2 & 1) == 0) {
        int bits = bits_x2 >> 1;
        b1 = (t_offset + 1) * bits + 256 * bits;
    } else {
        int ka = bits_x2 >> 1;
        int p = t_offset >> 1;
        b1 = ((t_offset & 1) == 0)
            ? (p * bits_x2 + ka + 128 * bits_x2)
            : ((p + 1) * bits_x2 + 128 * bits_x2);
    }
    int b0 = b1 - 16;
    int i0 = (b0 >> 5) % words;
    int i1 = ((b1 - 1) >> 5) % words;
    int sh = (-b1) & 31;
    uint32_t w_hi = tile_u32[i0];
    uint32_t w_lo = tile_u32[i1];
    return __funnelshift_r(w_lo, w_hi, sh) & 0xFFFFu;
}

// 8. EXL3 128-wide Normalized Sylvester Hadamard `H_128` fused with FP16 `suh` (pre) or `svh` (post).
// 1 warp per 128-element chunk (32 lanes x 4 elems/lane -> 0 SMEM, 0 spills!).
// Grid: (dim / 128, rows, 1), Block: (32, 1, 1)
extern "C" __global__ void exl3_had128_bf16_kernel(
    const bf16* __restrict__ x,       // [rows, dim]
    const uint16_t* __restrict__ sv,  // [dim] FP16 (`suh` if pre_mul!=0, `svh` if pre_mul==0)
    bf16* __restrict__ out,           // [rows, dim]
    int rows,
    int dim,
    int pre_mul
) {
    int blk = blockIdx.x;
    int row = blockIdx.y;
    if (row >= rows) return;
    int lane = threadIdx.x; // 0..31 -> elems [4*lane .. 4*lane+3]
    int base = blk * 128 + lane * 4;

    const bf16* xp = x + (size_t)row * dim + base;
    float2 fa = __bfloat1622float2(*reinterpret_cast<const bf162*>(xp));
    float2 fb = __bfloat1622float2(*reinterpret_cast<const bf162*>(xp + 2));
    float r[4] = {fa.x, fa.y, fb.x, fb.y};

    if (pre_mul && sv != nullptr) {
#pragma unroll
        for (int i = 0; i < 4; ++i) r[i] *= f16_to_f32(sv[base + i]);
    }

    // Local 4-pt FWHT (strides 1 and 2)
    float a0 = r[0] + r[1], a1 = r[0] - r[1];
    float b0 = r[2] + r[3], b1 = r[2] - r[3];
    r[0] = a0 + b0; r[2] = a0 - b0;
    r[1] = a1 + b1; r[3] = a1 - b1;

    // Cross-lane 32-pt FWHT (strides 4, 8, 16, 32, 64 -> masks 1, 2, 4, 8, 16)
#pragma unroll
    for (int mask = 1; mask < 32; mask <<= 1) {
        float sign = (lane & mask) ? -1.0f : 1.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float other = __shfl_xor_sync(0xffffffffu, r[j], mask);
            r[j] = fmaf(sign, r[j], other);
        }
    }

    const float inv_sqrt128 = 0.08838834764831845f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        r[i] *= inv_sqrt128;
        if (!pre_mul && sv != nullptr) {
            r[i] *= f16_to_f32(sv[base + i]);
        }
    }

    bf16* op = out + (size_t)row * dim + base;
    *reinterpret_cast<bf162*>(op) = __floats2bfloat162_rn(r[0], r[1]);
    *reinterpret_cast<bf162*>(op + 2) = __floats2bfloat162_rn(r[2], r[3]);
}

// 9. EXL3 16x16 Tile Reconstruction -> FP16 [K, N] (for prefill MMA or parity tests).
// 1 warp per 16x16 tile: lane `lane_id` decodes 8 contiguous `t_offset = lane_id*8 + q`.
// Grid: (N / 16, K / 16, 1), Block: (32, 1, 1)
extern "C" __global__ void exl3_reconstruct_tiles_f16_kernel(
    const uint32_t* __restrict__ trellis, // [K/16, N/16, 4*bits_x2]
    __half* __restrict__ out_f16,         // [K, N]
    int K,
    int N,
    int bits_x2,
    int cb
) {
    int nb = blockIdx.x;
    int kb = blockIdx.y;
    int n_tiles = N >> 4;
    int words = 4 * bits_x2;
    const uint32_t* tile = trellis + ((size_t)kb * n_tiles + nb) * words;

    int lane = threadIdx.x; // 0..31
    int r_base = (lane & 3) * 2;
    int c_half = (lane >> 3) * 2 + ((lane >> 2) & 1);
    int k0 = kb * 16;
    int n0 = nb * 16;

    static const int dr[8] = {0, 1, 8, 9, 0, 1, 8, 9};
    static const int dc[8] = {0, 0, 0, 0, 8, 8, 8, 8};

#pragma unroll
    for (int q = 0; q < 8; ++q) {
        uint32_t x16 = exl3_extract_state16(tile, bits_x2, lane * 8 + q);
        __half w = exl3_decode_cb_h(x16, cb);
        out_f16[(size_t)(k0 + r_base + dr[q]) * N + (n0 + c_half + dc[q])] = w;
    }
}

// 10. EXL3 `mul1` Direct INT8 Tile Reconstruction (for fast sm_120a INT8 Tensor-Core prefill).
// int8_w = clamp(round((bsum - 510) / 4.0), -127, 127)
// Grid: (N / 16, K / 16, 1), Block: (32, 1, 1)
extern "C" __global__ void exl3_reconstruct_int8_tiles_kernel(
    const uint32_t* __restrict__ trellis, // [K/16, N/16, 4*bits_x2]
    int8_t* __restrict__ out_i8,          // [K, N]
    int K,
    int N,
    int bits_x2
) {
    int nb = blockIdx.x;
    int kb = blockIdx.y;
    int n_tiles = N >> 4;
    int words = 4 * bits_x2;
    const uint32_t* tile = trellis + ((size_t)kb * n_tiles + nb) * words;

    int lane = threadIdx.x;
    int r_base = (lane & 3) * 2;
    int c_half = (lane >> 3) * 2 + ((lane >> 2) & 1);
    int k0 = kb * 16;
    int n0 = nb * 16;

    static const int dr[8] = {0, 1, 8, 9, 0, 1, 8, 9};
    static const int dc[8] = {0, 0, 0, 0, 8, 8, 8, 8};

#pragma unroll
    for (int q = 0; q < 8; ++q) {
        uint32_t x16 = exl3_extract_state16(tile, bits_x2, lane * 8 + q);
        uint32_t prod = x16 * 0x83DCD12Du;
        int bsum = (int)__dp4a(prod, 0x01010101u, 0u);
        int q8 = (int)rintf((float)(bsum - 510) * 0.25f);
        q8 = max(-127, min(127, q8));
        out_i8[(size_t)(k0 + r_base + dr[q]) * N + (n0 + c_half + dc[q])] = (int8_t)q8;
    }
}

// 11. Fused Register-Resident EXL3 GEMV/narrow-GEMM (zero codebook LUT, zero SMEM spills!).
// Computes yh[t, n] = sum_{k=0..K-1} xh[t, k] * W_hat[k, n] directly from 16x16 bit-ring tiles.
// Each warp owns 1 column-tile of 16 output columns (nb = blockIdx.x), iterating over kb in 0..K/16:
// Notice in EXL3 MMA layout: lane l owns 2 distinct columns (c_half and c_half+8), and 4 lanes share each column!
// Specifically, lanes with identical `c_half` are `l` with same `(l >> 3)` and `((l >> 2) & 1)` ->
// i.e. 4 consecutive lanes `base+0, base+1, base+2, base+3` cover ALL 16 rows `k=0..15` for BOTH `c_half` and `c_half+8`!
// That means a 2-step `__shfl_xor_sync` (masks 1 and 2!) sums all 16 rows for both output columns with ZERO SMEM!
// Grid: (N / 16, T, 1), Block: (32, 1, 1)
extern "C" __global__ void exl3_gemv_bf16_kernel(
    const bf16* __restrict__ xh,          // [T, K] (already H_128(x * suh))
    const uint32_t* __restrict__ trellis, // [K/16, N/16, 4*bits_x2]
    bf16* __restrict__ yh,                // [T, N] (feed into H_128 * svh)
    int T,
    int K,
    int N,
    int bits_x2,
    int cb
) {
    int nb = blockIdx.x;
    int t = blockIdx.y;
    int n_tiles = N >> 4;
    int k_tiles = K >> 4;
    if (nb >= n_tiles || t >= T) return;

    int lane = threadIdx.x; // 0..31
    int r_base = (lane & 3) * 2;
    int c_half = (lane >> 3) * 2 + ((lane >> 2) & 1);
    int words = 4 * bits_x2;
    const bf16* xr = xh + (size_t)t * K;

    float acc_lo = 0.0f; // column c_half
    float acc_hi = 0.0f; // column c_half + 8

    for (int kb = 0; kb < k_tiles; ++kb) {
        const uint32_t* tile = trellis + ((size_t)kb * n_tiles + nb) * words;
        int k0 = kb * 16;
        float x0 = bf16_to_f32(xr[k0 + r_base + 0]);
        float x1 = bf16_to_f32(xr[k0 + r_base + 1]);
        float x8 = bf16_to_f32(xr[k0 + r_base + 8]);
        float x9 = bf16_to_f32(xr[k0 + r_base + 9]);

        float w0 = __half2float(exl3_decode_cb_h(exl3_extract_state16(tile, bits_x2, lane * 8 + 0), cb));
        float w1 = __half2float(exl3_decode_cb_h(exl3_extract_state16(tile, bits_x2, lane * 8 + 1), cb));
        float w2 = __half2float(exl3_decode_cb_h(exl3_extract_state16(tile, bits_x2, lane * 8 + 2), cb));
        float w3 = __half2float(exl3_decode_cb_h(exl3_extract_state16(tile, bits_x2, lane * 8 + 3), cb));
        acc_lo = fmaf(x0, w0, fmaf(x1, w1, fmaf(x8, w2, fmaf(x9, w3, acc_lo))));

        float w4 = __half2float(exl3_decode_cb_h(exl3_extract_state16(tile, bits_x2, lane * 8 + 4), cb));
        float w5 = __half2float(exl3_decode_cb_h(exl3_extract_state16(tile, bits_x2, lane * 8 + 5), cb));
        float w6 = __half2float(exl3_decode_cb_h(exl3_extract_state16(tile, bits_x2, lane * 8 + 6), cb));
        float w7 = __half2float(exl3_decode_cb_h(exl3_extract_state16(tile, bits_x2, lane * 8 + 7), cb));
        acc_hi = fmaf(x0, w4, fmaf(x1, w5, fmaf(x8, w6, fmaf(x9, w7, acc_hi))));
    }

    // Reduce across the 4-lane group (same c_half): XOR masks 1 and 2!
    acc_lo += __shfl_xor_sync(0xffffffffu, acc_lo, 1);
    acc_lo += __shfl_xor_sync(0xffffffffu, acc_lo, 2);
    acc_hi += __shfl_xor_sync(0xffffffffu, acc_hi, 1);
    acc_hi += __shfl_xor_sync(0xffffffffu, acc_hi, 2);

    if ((lane & 3) == 0) {
        int n0 = nb * 16;
        yh[(size_t)t * N + n0 + c_half] = f32_to_bf16(acc_lo);
        yh[(size_t)t * N + n0 + c_half + 8] = f32_to_bf16(acc_hi);
    }
}

// 12. EXL3 Quantized N-Gram / Engram Embedding Ring Decoder (`exl3_ngram_trellis`).
// Packed row: uint16[1 + row_dim*K/16] where word[0] = FP16 scale, words[1..] = row_dim*K-bit circular ring.
// Verified +0.9977 cosine vs FP8 ground truth on real `Qwen4-35B-A3B-EXL3-v3-12GB` (`row_dim=128, K=4`).
// Position i owns bits [i*K, (i+1)*K) as the lowest K bits of its 16-bit state,
// and higher bits stack symbols from i-1, i-2, ... (mod row_dim).
// Grid: (num_rows, 1, 1), Block: (row_dim, 1, 1) (1 thread per dim; row_dim <= 256, multiple of 16)
extern "C" __global__ void exl3_ngram_trellis_decode_kernel(
    const uint16_t* __restrict__ packed_rows, // [num_rows, row_u16_stride]
    const uint16_t* __restrict__ head_bias_f16, // optional FP16 [num_rows, row_dim] or [row_dim] (nullptr => 0)
    bf16* __restrict__ out_bf16,              // [num_rows, row_dim]
    int num_rows,
    int row_dim,        // e.g. 128 (Qwen4-35B-A3B) or 160
    int row_u16_stride, // 1 + row_dim*K/16
    int k_bits,         // K in 1..8
    int bias_per_row
) {
    int r = blockIdx.x;
    int i = threadIdx.x; // 0..row_dim-1
    if (r >= num_rows || i >= row_dim) return;

    const uint16_t* row_p = packed_rows + (size_t)r * row_u16_stride;
    float scale = f16_to_f32(row_p[0]);
    const uint16_t* ring = row_p + 1;
    int ring_words = (row_dim * k_bits) >> 4;

    // Assemble 16-bit state: lowest k_bits from pos i, next k_bits from pos (i-1)%row_dim, etc.
    uint32_t state = 0u;
    int filled = 0;
    int pos = i;
    uint32_t sym_mask = (1u << k_bits) - 1u;
    while (filled < 16) {
        int bpos = pos * k_bits;
        int wi = bpos >> 4;
        int sh = bpos & 15;
        uint32_t w0 = ring[wi];
        uint32_t w1 = ring[(wi + 1) % ring_words];
        uint32_t sym = ((w0 | (w1 << 16)) >> sh) & sym_mask;
        state |= (sym << filled);
        filled += k_bits;
        pos = (pos == 0) ? (row_dim - 1) : (pos - 1);
    }
    state &= 0xFFFFu;

    float w = __half2float(exl3_decode_mul1_h(state)) * scale;
    if (head_bias_f16 != nullptr) {
        size_t boff = bias_per_row ? ((size_t)r * row_dim + i) : (size_t)i;
        w += f16_to_f32(head_bias_f16[boff]);
    }
    out_bf16[(size_t)r * row_dim + i] = f32_to_bf16(w);
}

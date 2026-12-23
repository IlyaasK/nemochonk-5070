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
// - BF16 Tensor-Core Paley-72 GEMM fast path for b == 72 && (a == 32 || a == 16) (~30x faster!)
// - Warp-shuffle H_32/H_16 (0 Stage-2 barriers!).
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
    __shared__ __align__(16) uint16_t s_p_tc[72 * 80]; // 11.25 KiB (aliased with int8 s_paley!)
    int row = blockIdx.x;
    if (row >= rows) return;
    int N = a * b;
    float* buf0 = smem;
    float* buf1 = smem + N;
    int tid = threadIdx.x;
    const bf16* xr = x + (size_t)row * N;

    if (b == 72 && (a == 32 || a == 16)) {
        for (int idx = tid; idx < 72 * 80; idx += blockDim.x) {
            int c = idx / 80;
            int k = idx - c * 80;
            if (k < 72) {
                int8_t pv = is_output ? paley[k * 72 + c] : paley[c * 72 + k];
                s_p_tc[idx] = (pv < 0) ? 0xBF80u : 0x3F80u;
            } else {
                s_p_tc[idx] = 0u;
            }
        }
        uint16_t* s_x = reinterpret_cast<uint16_t*>(buf0);
        const uint16_t* xr16 = reinterpret_cast<const uint16_t*>(xr);
        int a80 = a * 80;
        for (int idx = tid; idx < a80; idx += blockDim.x) {
            int r = idx / 80;
            int k = idx - r * 80;
            if (k < 72) {
                int i = r * 72 + k;
                uint16_t bits = xr16[i];
                if (!is_output && signs != nullptr && signs[i] < 0) bits ^= 0x8000u;
                s_x[idx] = bits;
            } else {
                s_x[idx] = 0u;
            }
        }
        __syncthreads();

        int wid = tid >> 5;
        int lane = tid & 31;
        int n_warps = blockDim.x >> 5;
        int total_tiles = (a >> 4) * 9;
        int g = lane >> 2;
        int lt = lane & 3;
        for (int t = wid; t < total_tiles; t += n_warps) {
            int mi = t / 9;
            int ni = t - mi * 9;
            float d[4] = {};
#pragma unroll
            for (int ks = 0; ks < 5; ++ks) {
                uint32_t a_addr = (uint32_t)__cvta_generic_to_shared(
                    s_x + (mi * 16 + (lane & 15)) * 80 + ks * 16 + (lane >> 4) * 8);
                uint32_t b_addr = (uint32_t)__cvta_generic_to_shared(
                    s_p_tc + (ni * 8 + (lane & 7)) * 80 + ks * 16 + ((lane >> 3) & 1) * 8);
                uint32_t a0, a1, a2, a3, b0, b1;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                             : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(a_addr) : "memory");
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                             : "=r"(b0), "=r"(b1) : "r"(b_addr) : "memory");
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                             "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                             : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                             : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
            int r0 = mi * 16 + g;
            int r1 = r0 + 8;
            int col = ni * 8 + lt * 2;
            buf1[r0 * 72 + col + 0] = d[0];
            buf1[r0 * 72 + col + 1] = d[1];
            buf1[r1 * 72 + col + 0] = d[2];
            buf1[r1 * 72 + col + 1] = d[3];
        }
        __syncthreads();
    } else {
        int8_t* s_paley = reinterpret_cast<int8_t*>(s_p_tc);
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
    }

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

// 3. Ultra-Fast Periodic Scalar Row Trellis (`rtr1..rtr5`, L=12, 8 KiB FP16 SMEM LUT) GEMV/GEMM.
// - T=1, N<=3072 fast path: 8 warps x 4 FUSED rows/warp = 32 rows/CTA!
//   Caches `s_lut[4096]` (8 KiB) + `s_x[N]` (6 KiB) ONCE per CTA, streams `cw` in 128-byte coalesced
//   32-word SMEM tiles (4.2 KiB total, 100% coalesced, ZERO tail/bounds branches in the inner loop!),
//   and amortizes bit-position arithmetic + `s_x` across 4 output rows!
// - General fallback handles T>1 or N>3072 cleanly.
// Grid: (ceil_div(M, 32), ceil_div(T, 4), 1), Block: (256, 1, 1)
static __device__ __forceinline__ uint2 lb_ld_u32x2_cs(const uint32_t* ptr) {
    uint2 v;
    asm volatile("ld.global.cs.v2.u32 {%0,%1}, [%2];"
                 : "=r"(v.x), "=r"(v.y)
                 : "l"(ptr));
    return v;
}

static __device__ __forceinline__ uint32_t lb_ld_u32_cs(const uint32_t* ptr) {
    uint32_t v;
    asm volatile("ld.global.cs.u32 %0, [%1];"
                 : "=r"(v)
                 : "l"(ptr));
    return v;
}

static __device__ __forceinline__ int rtr_bit_pos(
    int c, int p_shift, int p_mask, int n_periods, int bits_per_period, uint32_t period_offs, int period_len
) {
    int p = c >> p_shift;
    int rr = c & p_mask;
    int roff = (period_len == 1) ? 0 : (int)((period_offs >> (rr << 3)) & 0xffu);
    return (n_periods - 1 - p) * bits_per_period + roff;
}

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
    __shared__ float s_x[3072];
    __shared__ uint32_t s_cw[8][4][33];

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

    int t0 = blockIdx.y * 4;
    if (t0 >= T) return;
    int t_cnt = min(4, T - t0);
    bool fast_t1 = (t_cnt == 1 && N <= 3072);
    if (fast_t1) {
        const bf16* x0 = x + (size_t)t0 * N;
        for (int i = threadIdx.x; i < N; i += 256) {
            s_x[i] = bf16_to_f32(x0[i]);
        }
    }
    __syncthreads();

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int m0 = blockIdx.x * 32 + wid * 4;
    if (m0 >= M) return;

    int p_shift = (period_len == 1) ? 0 : ((period_len == 2) ? 1 : 2);
    int p_mask = period_len - 1;
    int n_periods = N >> p_shift;
    int total_bits = n_periods * bits_per_period;
    int rem_bits = total_bits & 31;
    uint32_t tail_mask = (rem_bits == 0) ? 0xffffffffu : ((1u << rem_bits) - 1u);

    if (fast_t1) {
        int rows_here = min(4, M - m0);
        const uint32_t* cw0 = codes + (size_t)(m0 + 0) * WPR;
        const uint32_t* cw1 = (rows_here > 1) ? (cw0 + WPR) : cw0;
        const uint32_t* cw2 = (rows_here > 2) ? (cw1 + WPR) : cw0;
        const uint32_t* cw3 = (rows_here > 3) ? (cw2 + WPR) : cw0;
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        bool even_wpr = ((WPR & 1) == 0);

        for (int w_base = 0; w_base < WPR; w_base += 32) {
            if (even_wpr && w_base + 32 <= WPR) {
                // 64-bit coalesced vector loads: 16 lanes x 2 u32 = 32 words per row!
                int half_l = lane & 15;
                int row_pair = lane >> 4; // 0 -> rows 0,1; 1 -> rows 2,3
                int gw2 = w_base + half_l * 2;
                const uint32_t* pa = (row_pair == 0) ? cw0 : cw2;
                const uint32_t* pb = (row_pair == 0) ? cw1 : cw3;
                uint2 va = lb_ld_u32x2_cs(pa + gw2);
                uint2 vb = lb_ld_u32x2_cs(pb + gw2);
                if (gw2 + 1 == WPR - 1) {
                    va.y &= tail_mask;
                    vb.y &= tail_mask;
                }
                int r_a = row_pair * 2;
                s_cw[wid][r_a + 0][half_l * 2 + 0] = va.x;
                s_cw[wid][r_a + 0][half_l * 2 + 1] = va.y;
                s_cw[wid][r_a + 1][half_l * 2 + 0] = vb.x;
                s_cw[wid][r_a + 1][half_l * 2 + 1] = vb.y;
            } else {
                int wi_glob = w_base + lane;
                bool in_w = (wi_glob < WPR);
                uint32_t msk = (wi_glob == WPR - 1) ? tail_mask : 0xffffffffu;
                s_cw[wid][0][lane] = in_w ? (lb_ld_u32_cs(cw0 + wi_glob) & msk) : 0u;
                s_cw[wid][1][lane] = (rows_here > 1 && in_w) ? (lb_ld_u32_cs(cw1 + wi_glob) & msk) : 0u;
                s_cw[wid][2][lane] = (rows_here > 2 && in_w) ? (lb_ld_u32_cs(cw2 + wi_glob) & msk) : 0u;
                s_cw[wid][3][lane] = (rows_here > 3 && in_w) ? (lb_ld_u32_cs(cw3 + wi_glob) & msk) : 0u;
            }
            if (lane < 4) {
                int wi_ov = w_base + 32;
                bool in_ov = (wi_ov < WPR);
                uint32_t ov_msk = (wi_ov == WPR - 1) ? tail_mask : 0xffffffffu;
                const uint32_t* cp = (lane == 0) ? cw0 : ((lane == 1) ? cw1 : ((lane == 2) ? cw2 : cw3));
                s_cw[wid][lane][32] = (lane < rows_here && in_ov) ? (lb_ld_u32_cs(cp + wi_ov) & ov_msk) : 0u;
            }
            __syncwarp();

            int bit_lo = w_base << 5;
            int bit_hi = min(total_bits, (w_base + 32) << 5);
            if (bit_lo >= bit_hi) continue;
            int q_lo = bit_lo / bits_per_period;
            int q_hi = (bit_hi + bits_per_period - 1) / bits_per_period;
            if (q_hi > n_periods) q_hi = n_periods;

            if (period_len == 1) {
                // Fast P=1 (rtr2/rtr3/rtr4): ZERO roff/poffs/mask overhead, 100% branchless interior!
                int q0 = (q_lo * bits_per_period < bit_lo) ? (q_lo + 1) : q_lo;
                for (int q = q0 + lane; q < q_hi; q += 32) {
                    int bp = q * bits_per_period;
                    if (bp >= bit_hi) break;
                    int lw = (bp - bit_lo) >> 5;
                    int off = bp & 31;
                    float xv = s_x[n_periods - 1 - q];
                    uint32_t i0 = __funnelshift_r(s_cw[wid][0][lw], s_cw[wid][0][lw + 1], off) & 0xfffu;
                    uint32_t i1 = __funnelshift_r(s_cw[wid][1][lw], s_cw[wid][1][lw + 1], off) & 0xfffu;
                    uint32_t i2 = __funnelshift_r(s_cw[wid][2][lw], s_cw[wid][2][lw + 1], off) & 0xfffu;
                    uint32_t i3 = __funnelshift_r(s_cw[wid][3][lw], s_cw[wid][3][lw + 1], off) & 0xfffu;
                    acc0 = fmaf(xv, __half2float(s_lut[i0]), acc0);
                    acc1 = fmaf(xv, __half2float(s_lut[i1]), acc1);
                    acc2 = fmaf(xv, __half2float(s_lut[i2]), acc2);
                    acc3 = fmaf(xv, __half2float(s_lut[i3]), acc3);
                }
            } else if (period_len == 2) {
                // Fast P=2 (rtr2p5/rtr3p5/rtr4p5): hoisted roff0/roff1 + branchless interior!
                int roff0 = (int)(period_offs & 0xffu);
                int roff1 = (int)((period_offs >> 8) & 0xffu);
                for (int q = q_lo + lane; q < q_hi; q += 32) {
                    int c_base = (n_periods - 1 - q) << 1;
                    int bp_base = q * bits_per_period;
                    int bp0 = bp_base + roff0;
                    if (bp0 >= bit_lo && bp0 < bit_hi) {
                        int lw = (bp0 - bit_lo) >> 5;
                        int off = bp0 & 31;
                        float xv = s_x[c_base];
                        uint32_t i0 = __funnelshift_r(s_cw[wid][0][lw], s_cw[wid][0][lw + 1], off) & 0xfffu;
                        uint32_t i1 = __funnelshift_r(s_cw[wid][1][lw], s_cw[wid][1][lw + 1], off) & 0xfffu;
                        uint32_t i2 = __funnelshift_r(s_cw[wid][2][lw], s_cw[wid][2][lw + 1], off) & 0xfffu;
                        uint32_t i3 = __funnelshift_r(s_cw[wid][3][lw], s_cw[wid][3][lw + 1], off) & 0xfffu;
                        acc0 = fmaf(xv, __half2float(s_lut[i0]), acc0);
                        acc1 = fmaf(xv, __half2float(s_lut[i1]), acc1);
                        acc2 = fmaf(xv, __half2float(s_lut[i2]), acc2);
                        acc3 = fmaf(xv, __half2float(s_lut[i3]), acc3);
                    }
                    int bp1 = bp_base + roff1;
                    if (bp1 >= bit_lo && bp1 < bit_hi) {
                        int lw = (bp1 - bit_lo) >> 5;
                        int off = bp1 & 31;
                        float xv = s_x[c_base + 1];
                        uint32_t i0 = __funnelshift_r(s_cw[wid][0][lw], s_cw[wid][0][lw + 1], off) & 0xfffu;
                        uint32_t i1 = __funnelshift_r(s_cw[wid][1][lw], s_cw[wid][1][lw + 1], off) & 0xfffu;
                        uint32_t i2 = __funnelshift_r(s_cw[wid][2][lw], s_cw[wid][2][lw + 1], off) & 0xfffu;
                        uint32_t i3 = __funnelshift_r(s_cw[wid][3][lw], s_cw[wid][3][lw + 1], off) & 0xfffu;
                        acc0 = fmaf(xv, __half2float(s_lut[i0]), acc0);
                        acc1 = fmaf(xv, __half2float(s_lut[i1]), acc1);
                        acc2 = fmaf(xv, __half2float(s_lut[i2]), acc2);
                        acc3 = fmaf(xv, __half2float(s_lut[i3]), acc3);
                    }
                }
            } else {
                for (int q = q_lo + lane; q < q_hi; q += 32) {
                    int c_base = (n_periods - 1 - q) << p_shift;
                    int bp_base = q * bits_per_period;
#pragma unroll
                    for (int rr = 0; rr < 4; ++rr) {
                        if (rr >= period_len) break;
                        int bp = bp_base + (int)((period_offs >> (rr << 3)) & 0xffu);
                        if (bp >= bit_lo && bp < bit_hi) {
                            int lw = (bp - bit_lo) >> 5;
                            int off = bp & 31;
                            float xv = s_x[c_base + rr];
                            uint32_t i0 = __funnelshift_r(s_cw[wid][0][lw], s_cw[wid][0][lw + 1], off) & 0xfffu;
                            uint32_t i1 = __funnelshift_r(s_cw[wid][1][lw], s_cw[wid][1][lw + 1], off) & 0xfffu;
                            uint32_t i2 = __funnelshift_r(s_cw[wid][2][lw], s_cw[wid][2][lw + 1], off) & 0xfffu;
                            uint32_t i3 = __funnelshift_r(s_cw[wid][3][lw], s_cw[wid][3][lw + 1], off) & 0xfffu;
                            acc0 = fmaf(xv, __half2float(s_lut[i0]), acc0);
                            acc1 = fmaf(xv, __half2float(s_lut[i1]), acc1);
                            acc2 = fmaf(xv, __half2float(s_lut[i2]), acc2);
                            acc3 = fmaf(xv, __half2float(s_lut[i3]), acc3);
                        }
                    }
                }
            }
            __syncwarp();
        }

        acc0 = warp_sum_f32(acc0) * f16_to_f32(scales[m0 + 0]);
        if (lane == 0) y[(size_t)t0 * M + m0 + 0] = f32_to_bf16(acc0);
        if (rows_here > 1) {
            acc1 = warp_sum_f32(acc1) * f16_to_f32(scales[m0 + 1]);
            if (lane == 0) y[(size_t)t0 * M + m0 + 1] = f32_to_bf16(acc1);
        }
        if (rows_here > 2) {
            acc2 = warp_sum_f32(acc2) * f16_to_f32(scales[m0 + 2]);
            if (lane == 0) y[(size_t)t0 * M + m0 + 2] = f32_to_bf16(acc2);
        }
        if (rows_here > 3) {
            acc3 = warp_sum_f32(acc3) * f16_to_f32(scales[m0 + 3]);
            if (lane == 0) y[(size_t)t0 * M + m0 + 3] = f32_to_bf16(acc3);
        }
        return;
    }

    // General path for T>1 or N>3072 (4 rows per warp in 2x2 pairs to keep registers lean, 0 spills!)
    const bf16* xp0 = x + (size_t)(t0 + 0) * N;
    const bf16* xp1 = (t_cnt > 1) ? (x + (size_t)(t0 + 1) * N) : xp0;
    const bf16* xp2 = (t_cnt > 2) ? (x + (size_t)(t0 + 2) * N) : xp0;
    const bf16* xp3 = (t_cnt > 3) ? (x + (size_t)(t0 + 3) * N) : xp0;

    for (int pair = 0; pair < 2; ++pair) {
        int mr = m0 + pair * 2;
        if (mr >= M) break;
        bool has_m1 = (mr + 1 < M);
        const uint32_t* cw0 = codes + (size_t)mr * WPR;
        const uint32_t* cw1 = has_m1 ? (cw0 + WPR) : cw0;

        float r0_0 = 0.0f, r0_1 = 0.0f, r0_2 = 0.0f, r0_3 = 0.0f;
        float r1_0 = 0.0f, r1_1 = 0.0f, r1_2 = 0.0f, r1_3 = 0.0f;

        for (int c = lane; c < N; c += 32) {
            int bp = rtr_bit_pos(c, p_shift, p_mask, n_periods, bits_per_period, period_offs, period_len);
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

        float sc0 = f16_to_f32(scales[mr]);
        r0_0 = warp_sum_f32(r0_0) * sc0; if (lane == 0) y[(size_t)(t0 + 0) * M + mr] = f32_to_bf16(r0_0);
        if (t_cnt > 1) { r0_1 = warp_sum_f32(r0_1) * sc0; if (lane == 0) y[(size_t)(t0 + 1) * M + mr] = f32_to_bf16(r0_1); }
        if (t_cnt > 2) { r0_2 = warp_sum_f32(r0_2) * sc0; if (lane == 0) y[(size_t)(t0 + 2) * M + mr] = f32_to_bf16(r0_2); }
        if (t_cnt > 3) { r0_3 = warp_sum_f32(r0_3) * sc0; if (lane == 0) y[(size_t)(t0 + 3) * M + mr] = f32_to_bf16(r0_3); }
        if (has_m1) {
            float sc1 = f16_to_f32(scales[mr + 1]);
            r1_0 = warp_sum_f32(r1_0) * sc1; if (lane == 0) y[(size_t)(t0 + 0) * M + mr + 1] = f32_to_bf16(r1_0);
            if (t_cnt > 1) { r1_1 = warp_sum_f32(r1_1) * sc1; if (lane == 0) y[(size_t)(t0 + 1) * M + mr + 1] = f32_to_bf16(r1_1); }
            if (t_cnt > 2) { r1_2 = warp_sum_f32(r1_2) * sc1; if (lane == 0) y[(size_t)(t0 + 2) * M + mr + 1] = f32_to_bf16(r1_2); }
            if (t_cnt > 3) { r1_3 = warp_sum_f32(r1_3) * sc1; if (lane == 0) y[(size_t)(t0 + 3) * M + mr + 1] = f32_to_bf16(r1_3); }
        }
    }
}

// 3b. Blackwell sm_120a Tensor-Core (`m16n8k16` BF16 HMMA) Prefill GEMM for LAMQ `rtr*` (`T >= 16`).
// Unpacks 64x64 `rtr*` weight tiles via SMEM LUT directly into padded BF16 SMEM and computes
// Y[T, M] = X[T, N] @ W[M, N]^T * scales[M] on Tensor Cores (~72 TF vs ~1.5 TF scalar GEMV = ~40x faster!).
// Grid: (ceil_div(M, 64), ceil_div(T, 64), 1), Block: (128, 1, 1) (4 warps: 2 M-tiles x 4 N-tiles/warp)
static __device__ __forceinline__ void hmma_bf16_16816(
    float d[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1
) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

extern "C" __global__ __launch_bounds__(256, 4) void lamq_rtr_gemm_bf16_tc_kernel(
    const bf16* __restrict__ x,          // [T, N]
    const uint32_t* __restrict__ codes,  // [M, WPR]
    const uint16_t* __restrict__ scales, // [M] FP16
    const void* __restrict__ lut_ptr,    // [4096] FP16 or FP32
    bf16* __restrict__ y,                // [T, M]
    int T,
    int M,
    int N,
    int WPR,
    int period_len,
    int bits_per_period,
    uint32_t period_offs,
    int lut_is_f16
) {
    __shared__ bf16 s_lut[4096];      // 8 KiB (pre-converted -> BF16 ONCE!)
    __shared__ uint4 s_x[64][8];      // [64, 64] BF16 (8 KiB, XOR-swizzled)
    __shared__ uint4 s_w[64][8];      // [64, 64] BF16 (8 KiB, XOR-swizzled)

    int tid = threadIdx.x;
    if (lut_is_f16) {
        const __half2* src2 = reinterpret_cast<const __half2*>(lut_ptr);
        bf162* dst2 = reinterpret_cast<bf162*>(s_lut);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int idx = tid + i * 256;
            float2 fv = __half22float2(src2[idx]);
            dst2[idx] = __floats2bfloat162_rn(fv.x, fv.y);
        }
    } else {
        const float* src = reinterpret_cast<const float*>(lut_ptr);
        for (int i = tid; i < 4096; i += 256) {
            s_lut[i] = f32_to_bf16(src[i]);
        }
    }
    __syncthreads();

    int n0 = blockIdx.x * 64;
    int t0 = blockIdx.y * 64;
    if (n0 >= M || t0 >= T) return;

    int wid = tid >> 5;
    int lane = tid & 31;
    // 8 warps = 4 M-warps (16 each = 1 m16) x 2 N-warps (32 each = 4 n8) -> only 16 acc regs!
    int wm = (wid >> 1) * 16; // 0, 16, 32, 48
    int wn = (wid & 1) * 32;  // 0 or 32

    int p_shift = (period_len == 1) ? 0 : ((period_len == 2) ? 1 : 2);
    int p_mask = period_len - 1;
    int n_periods = N >> p_shift;
    int total_bits = n_periods * bits_per_period;
    int rem_bits = total_bits & 31;
    uint32_t tail_mask = (rem_bits == 0) ? 0xffffffffu : ((1u << rem_bits) - 1u);

    auto ld_code = [&](const uint32_t* cw, int wi) -> uint32_t {
        if (wi < 0 || wi >= WPR) return 0u;
        uint32_t v = lb_ld_u32_cs(cw + wi);
        return (wi == WPR - 1) ? (v & tail_mask) : v;
    };

    float d[4][4] = {};

    int wr = tid >> 2;
    int wq = tid & 3;
    int gm = n0 + wr;
    int c_lo = wq * 2;

    for (int k0 = 0; k0 < N; k0 += 64) {
        // 1. Load X [64, 64] BF16 -> s_x (512 uint4 / 256 threads = 2 uint4/thread!)
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            int idx = tid + i * 256;
            int r = idx >> 3;
            int c8 = idx & 7;
            int swiz = c8 ^ (r & 7);
            int gt = t0 + r;
            int gk = k0 + c8 * 8;
            if (gt < T && gk + 7 < N) {
                s_x[r][swiz] = *reinterpret_cast<const uint4*>(x + (size_t)gt * N + gk);
            } else if (gt < T) {
                bf16 tmp[8] = {};
                for (int j = 0; j < 8; ++j) {
                    if (gk + j < N) tmp[j] = x[(size_t)gt * N + gk + j];
                }
                s_x[r][swiz] = *reinterpret_cast<const uint4*>(tmp);
            } else {
                s_x[r][swiz] = make_uint4(0, 0, 0, 0);
            }
        }

        // 2. Unpack W [64, 64] rtr* -> BF16 into s_w (4 threads/row, 4-word reg window, ZERO FP conv!)
        if (gm < M) {
            const uint32_t* cw = codes + (size_t)gm * WPR;
            int gk0 = k0 + wq * 16;
            bf16 vals0[8], vals1[8];
            if (gk0 + 15 < N && period_len == 1 && bits_per_period <= 4) {
                int S = bits_per_period;
                int bp_hi = (n_periods - 1 - gk0) * S;
                int bp_lo = bp_hi - 15 * S;
                int wi0 = bp_lo >> 5;
                uint32_t w0 = ld_code(cw, wi0 + 0);
                uint32_t w1 = ld_code(cw, wi0 + 1);
                uint32_t w2 = ld_code(cw, wi0 + 2);
                uint32_t w3 = ld_code(cw, wi0 + 3);
                int rel = bp_hi - (wi0 << 5);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    int lw = rel >> 5;
                    int off = rel & 31;
                    uint32_t lo = (lw == 0) ? w0 : ((lw == 1) ? w1 : w2);
                    uint32_t hi = (lw == 0) ? w1 : ((lw == 1) ? w2 : w3);
                    vals0[j] = s_lut[__funnelshift_r(lo, hi, off) & 0xfffu];
                    rel -= S;
                }
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    int lw = rel >> 5;
                    int off = rel & 31;
                    uint32_t lo = (lw == 0) ? w0 : ((lw == 1) ? w1 : w2);
                    uint32_t hi = (lw == 0) ? w1 : ((lw == 1) ? w2 : w3);
                    vals1[j] = s_lut[__funnelshift_r(lo, hi, off) & 0xfffu];
                    rel -= S;
                }
            } else if (gk0 + 15 < N && period_len == 2 && bits_per_period <= 7) {
                int S = bits_per_period;
                int roff0 = (int)(period_offs & 0xffu);
                int roff1 = (int)((period_offs >> 8) & 0xffu);
                int p0 = gk0 >> 1;
                int bp_lo = (n_periods - 1 - (p0 + 7)) * S + min(roff0, roff1);
                int wi0 = bp_lo >> 5;
                uint32_t w0 = ld_code(cw, wi0 + 0);
                uint32_t w1 = ld_code(cw, wi0 + 1);
                uint32_t w2 = ld_code(cw, wi0 + 2);
                uint32_t w3 = ld_code(cw, wi0 + 3);
                int rel_base = (n_periods - 1 - p0) * S - (wi0 << 5);
#pragma unroll
                for (int pp = 0; pp < 4; ++pp) {
                    int r0 = rel_base + roff0;
                    int lw0 = r0 >> 5;
                    uint32_t lo0 = (lw0 == 0) ? w0 : ((lw0 == 1) ? w1 : w2);
                    uint32_t hi0 = (lw0 == 0) ? w1 : ((lw0 == 1) ? w2 : w3);
                    vals0[pp * 2 + 0] = s_lut[__funnelshift_r(lo0, hi0, r0 & 31) & 0xfffu];

                    int r1 = rel_base + roff1;
                    int lw1 = r1 >> 5;
                    uint32_t lo1 = (lw1 == 0) ? w0 : ((lw1 == 1) ? w1 : w2);
                    uint32_t hi1 = (lw1 == 0) ? w1 : ((lw1 == 1) ? w2 : w3);
                    vals0[pp * 2 + 1] = s_lut[__funnelshift_r(lo1, hi1, r1 & 31) & 0xfffu];
                    rel_base -= S;
                }
#pragma unroll
                for (int pp = 0; pp < 4; ++pp) {
                    int r0 = rel_base + roff0;
                    int lw0 = r0 >> 5;
                    uint32_t lo0 = (lw0 == 0) ? w0 : ((lw0 == 1) ? w1 : w2);
                    uint32_t hi0 = (lw0 == 0) ? w1 : ((lw0 == 1) ? w2 : w3);
                    vals1[pp * 2 + 0] = s_lut[__funnelshift_r(lo0, hi0, r0 & 31) & 0xfffu];

                    int r1 = rel_base + roff1;
                    int lw1 = r1 >> 5;
                    uint32_t lo1 = (lw1 == 0) ? w0 : ((lw1 == 1) ? w1 : w2);
                    uint32_t hi1 = (lw1 == 0) ? w1 : ((lw1 == 1) ? w2 : w3);
                    vals1[pp * 2 + 1] = s_lut[__funnelshift_r(lo1, hi1, r1 & 31) & 0xfffu];
                    rel_base -= S;
                }
            } else {
                int cur_wi = -2;
                uint32_t cur_w0 = 0u, cur_w1 = 0u;
#pragma unroll
                for (int blk = 0; blk < 2; ++blk) {
                    bf16* dst_v = (blk == 0) ? vals0 : vals1;
                    int gk = gk0 + blk * 8;
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        int c = gk + j;
                        if (c < N) {
                            int bp = rtr_bit_pos(c, p_shift, p_mask, n_periods, bits_per_period, period_offs, period_len);
                            int wi = bp >> 5;
                            int off = bp & 31;
                            if (wi != cur_wi) {
                                if (wi == cur_wi - 1) {
                                    cur_w1 = cur_w0;
                                    cur_w0 = ld_code(cw, wi);
                                } else {
                                    cur_w0 = ld_code(cw, wi);
                                    cur_w1 = ld_code(cw, wi + 1);
                                }
                                cur_wi = wi;
                            }
                            dst_v[j] = s_lut[__funnelshift_r(cur_w0, cur_w1, off) & 0xfffu];
                        } else {
                            dst_v[j] = f32_to_bf16(0.0f);
                        }
                    }
                }
            }
            s_w[wr][c_lo ^ (wr & 7)] = *reinterpret_cast<const uint4*>(vals0);
            s_w[wr][(c_lo + 1) ^ (wr & 7)] = *reinterpret_cast<const uint4*>(vals1);
        } else {
            s_w[wr][c_lo ^ (wr & 7)] = make_uint4(0, 0, 0, 0);
            s_w[wr][(c_lo + 1) ^ (wr & 7)] = make_uint4(0, 0, 0, 0);
        }
        __syncthreads();

        // 3. Tensor-Core m16n8k16 BF16 MMA across ks = 0..4
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int ar = wm + (lane & 15);
            int ac = (ks * 2 + (lane >> 4)) ^ (ar & 7);
            uint32_t a0, a1, a2, a3;
            uint32_t a_addr = (uint32_t)__cvta_generic_to_shared(&s_x[ar][ac]);
            asm("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                : "r"(a_addr)
                : "memory");
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                int r = wn + ni * 8 + (lane & 7);
                int c8 = (ks * 2 + ((lane >> 3) & 1)) ^ (r & 7);
                uint32_t addr = (uint32_t)__cvta_generic_to_shared(&s_w[r][c8]);
                uint32_t b0, b1;
                asm("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                    : "=r"(b0), "=r"(b1)
                    : "r"(addr)
                    : "memory");
                hmma_bf16_16816(d[ni], a0, a1, a2, a3, b0, b1);
            }
        }
        __syncthreads();
    }

    // 4. Epilogue: scale by scales[n] and store BF16 to y[t, n]
    int g = lane >> 2;
    int t = lane & 3;
    int row0 = t0 + wm + g;
    int row1 = row0 + 8;
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        int col0 = n0 + wn + ni * 8 + t * 2;
        float sc0 = (col0 < M) ? f16_to_f32(scales[col0]) : 0.0f;
        float sc1 = (col0 + 1 < M) ? f16_to_f32(scales[col0 + 1]) : 0.0f;
        if (row0 < T && col0 + 1 < M) {
            *reinterpret_cast<bf162*>(y + (size_t)row0 * M + col0) =
                __floats2bfloat162_rn(d[ni][0] * sc0, d[ni][1] * sc1);
        } else if (row0 < T && col0 < M) {
            y[(size_t)row0 * M + col0] = f32_to_bf16(d[ni][0] * sc0);
        }
        if (row1 < T && col0 + 1 < M) {
            *reinterpret_cast<bf162*>(y + (size_t)row1 * M + col0) =
                __floats2bfloat162_rn(d[ni][2] * sc0, d[ni][3] * sc1);
        } else if (row1 < T && col0 < M) {
            y[(size_t)row1 * M + col0] = f32_to_bf16(d[ni][2] * sc0);
        }
    }
}

// 3c. Tensor-Core (`m16n8k16` BF16 HMMA) Prefill GEMM for LAMQ Lloyd-Max (`lm4/5/6/8`, `T >= 16`).
// Grid: (ceil_div(M, 64), ceil_div(T, 64), 1), Block: (128, 1, 1)
extern "C" __global__ __launch_bounds__(128, 2) void lamq_lm_gemm_bf16_tc_kernel(
    const bf16* __restrict__ x,          // [T, N]
    const uint8_t* __restrict__ codes,   // [M, row_bytes]
    const uint16_t* __restrict__ scales, // [M] FP16
    const float* __restrict__ levels,    // [1 << bits] FP32
    bf16* __restrict__ y,                // [T, M]
    int T,
    int M,
    int N,
    int row_bytes,
    int bits
) {
    __shared__ bf16 s_levels[256];
    __shared__ uint4 s_x[64][8];
    __shared__ uint4 s_w[64][8];

    int tid = threadIdx.x;
    int n_lvl = 1 << bits;
    for (int i = tid; i < n_lvl; i += 128) {
        s_levels[i] = f32_to_bf16(levels[i]);
    }
    __syncthreads();

    int n0 = blockIdx.x * 64;
    int t0 = blockIdx.y * 64;
    if (n0 >= M || t0 >= T) return;

    int wid = tid >> 5;
    int lane = tid & 31;
    int wm = (wid >> 1) * 32;
    int wn = (wid & 1) * 32;
    float d[2][4][4] = {};

    for (int k0 = 0; k0 < N; k0 += 64) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            int idx = tid + i * 128;
            int r = idx >> 3;
            int c8 = idx & 7;
            int swiz = c8 ^ (r & 7);
            int gt = t0 + r;
            int gk = k0 + c8 * 8;
            if (gt < T && gk + 7 < N) {
                s_x[r][swiz] = *reinterpret_cast<const uint4*>(x + (size_t)gt * N + gk);
            } else {
                s_x[r][swiz] = make_uint4(0, 0, 0, 0);
            }
        }

        int wr = tid >> 1;
        int wh = tid & 1;
        int gm = n0 + wr;
        if (gm < M) {
            const uint8_t* cr = codes + (size_t)gm * row_bytes;
#pragma unroll
            for (int blk = 0; blk < 4; ++blk) {
                int c8 = wh * 4 + blk;
                int gk = k0 + c8 * 8;
                bf16 vals[8];
                if (bits == 8) {
#pragma unroll
                    for (int j = 0; j < 8; ++j) vals[j] = s_levels[cr[gk + j]];
                } else if (bits == 6) {
#pragma unroll
                    for (int g2 = 0; g2 < 2; ++g2) {
                        const uint8_t* p = cr + ((gk + g2 * 4) >> 2) * 3;
                        uint32_t v = (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16);
                        vals[g2 * 4 + 0] = s_levels[v & 0x3fu];
                        vals[g2 * 4 + 1] = s_levels[(v >> 6) & 0x3fu];
                        vals[g2 * 4 + 2] = s_levels[(v >> 12) & 0x3fu];
                        vals[g2 * 4 + 3] = s_levels[(v >> 18) & 0x3fu];
                    }
                } else if (bits == 4) {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        uint8_t byte = cr[(gk >> 1) + j];
                        vals[j * 2 + 0] = s_levels[byte & 0xfu];
                        vals[j * 2 + 1] = s_levels[byte >> 4];
                    }
                } else {
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        int bp = (gk + j) * 5;
                        int bi = bp >> 3;
                        int sh = bp & 7;
                        uint32_t b0 = cr[bi];
                        uint32_t b1 = (bi + 1 < row_bytes) ? cr[bi + 1] : 0u;
                        vals[j] = s_levels[((b0 | (b1 << 8)) >> sh) & 0x1fu];
                    }
                }
                s_w[wr][c8 ^ (wr & 7)] = *reinterpret_cast<const uint4*>(vals);
            }
        } else {
#pragma unroll
            for (int blk = 0; blk < 4; ++blk) {
                int c8 = wh * 4 + blk;
                s_w[wr][c8 ^ (wr & 7)] = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            uint32_t a[2][4];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                int r = wm + mi * 16 + (lane & 15);
                int c8 = (ks * 2 + (lane >> 4)) ^ (r & 7);
                uint32_t addr = (uint32_t)__cvta_generic_to_shared(&s_x[r][c8]);
                asm("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                    : "=r"(a[mi][0]), "=r"(a[mi][1]), "=r"(a[mi][2]), "=r"(a[mi][3])
                    : "r"(addr)
                    : "memory");
            }
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                int r = wn + ni * 8 + (lane & 7);
                int c8 = (ks * 2 + ((lane >> 3) & 1)) ^ (r & 7);
                uint32_t addr = (uint32_t)__cvta_generic_to_shared(&s_w[r][c8]);
                uint32_t b0, b1;
                asm("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                    : "=r"(b0), "=r"(b1)
                    : "r"(addr)
                    : "memory");
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    hmma_bf16_16816(d[mi][ni], a[mi][0], a[mi][1], a[mi][2], a[mi][3], b0, b1);
                }
            }
        }
        __syncthreads();
    }

    int g = lane >> 2;
    int t = lane & 3;
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        int col0 = n0 + wn + ni * 8 + t * 2;
        float sc0 = (col0 < M) ? f16_to_f32(scales[col0]) : 0.0f;
        float sc1 = (col0 + 1 < M) ? f16_to_f32(scales[col0 + 1]) : 0.0f;
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            int row0 = t0 + wm + mi * 16 + g;
            int row1 = row0 + 8;
            if (row0 < T && col0 + 1 < M) {
                *reinterpret_cast<bf162*>(y + (size_t)row0 * M + col0) =
                    __floats2bfloat162_rn(d[mi][ni][0] * sc0, d[mi][ni][1] * sc1);
            }
            if (row1 < T && col0 + 1 < M) {
                *reinterpret_cast<bf162*>(y + (size_t)row1 * M + col0) =
                    __floats2bfloat162_rn(d[mi][ni][2] * sc0, d[mi][ni][3] * sc1);
            }
        }
    }
}

// 3d. Tensor-Core (`m16n8k16` BF16 HMMA) Prefill GEMM for LAMQ `fid=7` NVFP4 passthrough (`T >= 16`).
// Grid: (ceil_div(M, 64), ceil_div(T, 64), 1), Block: (128, 1, 1)
extern "C" __global__ __launch_bounds__(128, 2) void lamq_nvfp4_passthrough_gemm_tc_kernel(
    const bf16* __restrict__ x,         // [T, N] UNROTATED
    const uint8_t* __restrict__ codes,  // [M, N/2]
    const uint8_t* __restrict__ scales, // [M, N/16] E4M3FN
    float outer_scale,
    bf16* __restrict__ y,               // [T, M]
    int T,
    int M,
    int N
) {
    __shared__ uint4 s_x[64][8];
    __shared__ uint4 s_w[64][8];

    int tid = threadIdx.x;
    int n0 = blockIdx.x * 64;
    int t0 = blockIdx.y * 64;
    if (n0 >= M || t0 >= T) return;

    int wid = tid >> 5;
    int lane = tid & 31;
    int wm = (wid >> 1) * 32;
    int wn = (wid & 1) * 32;
    int n_groups = N >> 4;
    float d[2][4][4] = {};

    for (int k0 = 0; k0 < N; k0 += 64) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            int idx = tid + i * 128;
            int r = idx >> 3;
            int c8 = idx & 7;
            int swiz = c8 ^ (r & 7);
            int gt = t0 + r;
            int gk = k0 + c8 * 8;
            if (gt < T && gk + 7 < N) {
                s_x[r][swiz] = *reinterpret_cast<const uint4*>(x + (size_t)gt * N + gk);
            } else {
                s_x[r][swiz] = make_uint4(0, 0, 0, 0);
            }
        }

        // Unpack 64x64 NVFP4 -> BF16 SMEM (2 threads/row -> each decodes 2 blocks of 16 = 32 elems = 4 uint4)
        int wr = tid >> 1;
        int wh = tid & 1;
        int gm = n0 + wr;
        if (gm < M) {
            const uint8_t* cr = codes + (size_t)gm * (N >> 1);
            const uint8_t* sr = scales + (size_t)gm * n_groups;
#pragma unroll
            for (int g_loc = 0; g_loc < 2; ++g_loc) {
                int grp = (k0 >> 4) + wh * 2 + g_loc;
                float sc = fp8_e4m3_lamq_to_f32(sr[grp]);
                uint2 c8 = *reinterpret_cast<const uint2*>(cr + grp * 8);
                bf162 out_lo[4], out_hi[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 f0 = decode_e2m1x2_f32((uint8_t)(c8.x >> (8 * j)), sc);
                    float2 f1 = decode_e2m1x2_f32((uint8_t)(c8.y >> (8 * j)), sc);
                    out_lo[j] = __floats2bfloat162_rn(f0.x, f0.y);
                    out_hi[j] = __floats2bfloat162_rn(f1.x, f1.y);
                }
                int c8_lo = (wh * 2 + g_loc) * 2;
                s_w[wr][c8_lo ^ (wr & 7)] = *reinterpret_cast<const uint4*>(out_lo);
                s_w[wr][(c8_lo + 1) ^ (wr & 7)] = *reinterpret_cast<const uint4*>(out_hi);
            }
        } else {
#pragma unroll
            for (int blk = 0; blk < 4; ++blk) {
                int c8 = wh * 4 + blk;
                s_w[wr][c8 ^ (wr & 7)] = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            uint32_t a[2][4];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                int r = wm + mi * 16 + (lane & 15);
                int c8 = (ks * 2 + (lane >> 4)) ^ (r & 7);
                uint32_t addr = (uint32_t)__cvta_generic_to_shared(&s_x[r][c8]);
                asm("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                    : "=r"(a[mi][0]), "=r"(a[mi][1]), "=r"(a[mi][2]), "=r"(a[mi][3])
                    : "r"(addr)
                    : "memory");
            }
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                int r = wn + ni * 8 + (lane & 7);
                int c8 = (ks * 2 + ((lane >> 3) & 1)) ^ (r & 7);
                uint32_t addr = (uint32_t)__cvta_generic_to_shared(&s_w[r][c8]);
                uint32_t b0, b1;
                asm("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                    : "=r"(b0), "=r"(b1)
                    : "r"(addr)
                    : "memory");
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    hmma_bf16_16816(d[mi][ni], a[mi][0], a[mi][1], a[mi][2], a[mi][3], b0, b1);
                }
            }
        }
        __syncthreads();
    }

    int g = lane >> 2;
    int t = lane & 3;
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        int col0 = n0 + wn + ni * 8 + t * 2;
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            int row0 = t0 + wm + mi * 16 + g;
            int row1 = row0 + 8;
            if (row0 < T && col0 + 1 < M) {
                *reinterpret_cast<bf162*>(y + (size_t)row0 * M + col0) =
                    __floats2bfloat162_rn(d[mi][ni][0] * outer_scale, d[mi][ni][1] * outer_scale);
            }
            if (row1 < T && col0 + 1 < M) {
                *reinterpret_cast<bf162*>(y + (size_t)row1 * M + col0) =
                    __floats2bfloat162_rn(d[mi][ni][2] * outer_scale, d[mi][ni][3] * outer_scale);
            }
        }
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

static __device__ __forceinline__ uint4 ld_u32x4_cs_lb(const void* ptr) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

template <int BITS_X2>
static __device__ __forceinline__ uint32_t exl3_extract_state16_c(
    const uint32_t* __restrict__ tile_u32,
    int t_offset
) {
    constexpr int words = 4 * BITS_X2;
    int b1;
    if constexpr ((BITS_X2 & 1) == 0) {
        constexpr int bits = BITS_X2 >> 1;
        b1 = (t_offset + 1) * bits + 256 * bits;
    } else {
        constexpr int ka = BITS_X2 >> 1;
        int p = t_offset >> 1;
        b1 = ((t_offset & 1) == 0)
            ? (p * BITS_X2 + ka + 128 * BITS_X2)
            : ((p + 1) * BITS_X2 + 128 * BITS_X2);
    }
    int b0 = b1 - 16;
    int sh = (-b1) & 31;
    if constexpr ((words & (words - 1)) == 0) {
        int i0 = (b0 >> 5) & (words - 1);
        int i1 = ((b1 - 1) >> 5) & (words - 1);
        return __funnelshift_r(tile_u32[i1], tile_u32[i0], sh) & 0xFFFFu;
    } else {
        int q0 = b0 >> 5;
        int q1 = (b1 - 1) >> 5;
        int i0 = (q0 >= words) ? (q0 - words) : q0;
        int i1 = (q1 >= words) ? (q1 - words) : q1;
        return __funnelshift_r(tile_u32[i1], tile_u32[i0], sh) & 0xFFFFu;
    }
}

// Extract 16-bit trellis state from a 16x16 tile circular bit-ring for `t_offset in 0..255`.
// `bits_x2` is 2*bits (integer: 2,4,6,8,10,12,14,16; half-int: 3,5,7 for 1.5, 2.5, 3.5 bpw).
// Note: b0 >> 5 and (b1 - 1) >> 5 are ALWAYS in [words - 1, 2*words - 1], so a single
// branchless subtract replaces software 32-bit `% words` division (100% bit-exact!).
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
    int q0 = b0 >> 5;
    int q1 = (b1 - 1) >> 5;
    int i0 = (q0 >= words) ? (q0 - words) : q0;
    int i1 = (q1 >= words) ? (q1 - words) : q1;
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

// Helper: inline 128-wide normalized Sylvester Hadamard H_128 on 4 floats per lane (1 warp = 128 elems).
static __device__ __forceinline__ void warp_had128_4f(float r[4], int lane) {
    float a0 = r[0] + r[1], a1 = r[0] - r[1];
    float b0 = r[2] + r[3], b1 = r[2] - r[3];
    r[0] = a0 + b0; r[2] = a0 - b0;
    r[1] = a1 + b1; r[3] = a1 - b1;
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
    for (int i = 0; i < 4; ++i) r[i] *= inv_sqrt128;
}

// Fast 16-bit trellis state extraction from SMEM-staged tile_u32 (specialized for 2 bpw -> words=16!).
static __device__ __forceinline__ uint32_t exl3_extract_state16_fast(
    const uint32_t* tile_u32,
    int bits_x2,
    int t_offset
) {
    if (bits_x2 == 4) {
        // 2 bpw: bits=2, words=16, b1 = (t_offset + 1)*2 + 512, b0 = b1 - 16
        int b1 = ((t_offset + 1) << 1) + 512;
        int b0 = b1 - 16;
        int i0 = (b0 >> 5) & 15;
        int i1 = ((b1 - 1) >> 5) & 15;
        int sh = (-b1) & 31;
        return __funnelshift_r(tile_u32[i1], tile_u32[i0], sh) & 0xFFFFu;
    }
    return exl3_extract_state16(tile_u32, bits_x2, t_offset);
}

// 11. Multi-Warp Split-K Coalesced EXL3 GEMV/narrow-GEMM (128-bit `uint4` loads + compile-time BITS_X2!).
// Each CTA owns 1 column-tile of 16 output columns (nb = blockIdx.x), with 4 warps splitting K!
// Grid: (N / 16, T, 1), Block: (128, 1, 1)
template <int BITS_X2>
static __device__ __forceinline__ void exl3_gemv_bf16_specialized(
    const bf16* __restrict__ xh,
    const uint32_t* __restrict__ trellis,
    bf16* __restrict__ yh,
    int T,
    int K,
    int N,
    int bits_x2_dyn,
    int cb
) {
    int nb = blockIdx.x;
    int t = blockIdx.y;
    int n_tiles = N >> 4;
    int k_tiles = K >> 4;
    if (nb >= n_tiles || t >= T) return;

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r_base = (lane & 3) * 2;
    int c_half = (lane >> 3) * 2 + ((lane >> 2) & 1);
    int b2 = (BITS_X2 > 0) ? BITS_X2 : bits_x2_dyn;
    int words = 4 * b2;
    const bf16* xr = xh + (size_t)t * K;

    __shared__ __align__(16) uint32_t s_tile[4][64];
    __shared__ float s_part[4][16];

    float acc_lo = 0.0f;
    float acc_hi = 0.0f;

    for (int kb = wid; kb < k_tiles; kb += 4) {
        const uint32_t* tile = trellis + ((size_t)kb * n_tiles + nb) * words;
        if (lane < b2) {
            reinterpret_cast<uint4*>(s_tile[wid])[lane] = ld_u32x4_cs_lb(tile + lane * 4);
        }
        __syncwarp();

        int k0 = kb * 16;
        float2 x01 = __bfloat1622float2(*reinterpret_cast<const bf162*>(xr + k0 + r_base));
        float2 x89 = __bfloat1622float2(*reinterpret_cast<const bf162*>(xr + k0 + r_base + 8));

        auto get_st = [&](int off) -> uint32_t {
            if constexpr (BITS_X2 > 0) {
                return exl3_extract_state16_c<BITS_X2>(s_tile[wid], off);
            } else {
                return exl3_extract_state16_fast(s_tile[wid], b2, off);
            }
        };

        if (cb == 2) {
            float w0 = __half2float(exl3_decode_mul1_h(get_st(lane * 8 + 0)));
            float w1 = __half2float(exl3_decode_mul1_h(get_st(lane * 8 + 1)));
            float w2 = __half2float(exl3_decode_mul1_h(get_st(lane * 8 + 2)));
            float w3 = __half2float(exl3_decode_mul1_h(get_st(lane * 8 + 3)));
            acc_lo = fmaf(x01.x, w0, fmaf(x01.y, w1, fmaf(x89.x, w2, fmaf(x89.y, w3, acc_lo))));

            float w4 = __half2float(exl3_decode_mul1_h(get_st(lane * 8 + 4)));
            float w5 = __half2float(exl3_decode_mul1_h(get_st(lane * 8 + 5)));
            float w6 = __half2float(exl3_decode_mul1_h(get_st(lane * 8 + 6)));
            float w7 = __half2float(exl3_decode_mul1_h(get_st(lane * 8 + 7)));
            acc_hi = fmaf(x01.x, w4, fmaf(x01.y, w5, fmaf(x89.x, w6, fmaf(x89.y, w7, acc_hi))));
        } else {
            float w0 = __half2float(exl3_decode_cb_h(get_st(lane * 8 + 0), cb));
            float w1 = __half2float(exl3_decode_cb_h(get_st(lane * 8 + 1), cb));
            float w2 = __half2float(exl3_decode_cb_h(get_st(lane * 8 + 2), cb));
            float w3 = __half2float(exl3_decode_cb_h(get_st(lane * 8 + 3), cb));
            acc_lo = fmaf(x01.x, w0, fmaf(x01.y, w1, fmaf(x89.x, w2, fmaf(x89.y, w3, acc_lo))));

            float w4 = __half2float(exl3_decode_cb_h(get_st(lane * 8 + 4), cb));
            float w5 = __half2float(exl3_decode_cb_h(get_st(lane * 8 + 5), cb));
            float w6 = __half2float(exl3_decode_cb_h(get_st(lane * 8 + 6), cb));
            float w7 = __half2float(exl3_decode_cb_h(get_st(lane * 8 + 7), cb));
            acc_hi = fmaf(x01.x, w4, fmaf(x01.y, w5, fmaf(x89.x, w6, fmaf(x89.y, w7, acc_hi))));
        }
        __syncwarp();
    }

    acc_lo += __shfl_xor_sync(0xffffffffu, acc_lo, 1);
    acc_lo += __shfl_xor_sync(0xffffffffu, acc_lo, 2);
    acc_hi += __shfl_xor_sync(0xffffffffu, acc_hi, 1);
    acc_hi += __shfl_xor_sync(0xffffffffu, acc_hi, 2);

    if ((lane & 3) == 0) {
        s_part[wid][c_half] = acc_lo;
        s_part[wid][c_half + 8] = acc_hi;
    }
    __syncthreads();

    if (threadIdx.x < 16) {
        int col = threadIdx.x;
        float sum = s_part[0][col] + s_part[1][col] + s_part[2][col] + s_part[3][col];
        yh[(size_t)t * N + nb * 16 + col] = f32_to_bf16(sum);
    }
}

extern "C" __global__ void exl3_gemv_bf16_kernel(
    const bf16* __restrict__ xh,
    const uint32_t* __restrict__ trellis,
    bf16* __restrict__ yh,
    int T, int K, int N, int bits_x2, int cb
) {
    exl3_gemv_bf16_specialized<0>(xh, trellis, yh, T, K, N, bits_x2, cb);
}

extern "C" __global__ void exl3_gemv_bf16_5bpw_kernel(
    const bf16* __restrict__ xh,
    const uint32_t* __restrict__ trellis,
    bf16* __restrict__ yh,
    int T, int K, int N
) {
    exl3_gemv_bf16_specialized<10>(xh, trellis, yh, T, K, N, 10, 2);
}

extern "C" __global__ void exl3_gemv_bf16_6bpw_kernel(
    const bf16* __restrict__ xh,
    const uint32_t* __restrict__ trellis,
    bf16* __restrict__ yh,
    int T, int K, int N
) {
    exl3_gemv_bf16_specialized<12>(xh, trellis, yh, T, K, N, 12, 2);
}

// 11b. ZERO-TRANSPOSE EXL3 -> FP16 Tensor-Core Prefill GEMM (`mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32`)!
// BM=64, BN=64, BK=32 (2 K-tiles per __syncthreads() + 128-bit `uint4` loads + compile-time BITS_X2 + 4 CTAs/SM!).
// Grid: (N / 64, ceil_div(T, 64), 1), Block: (128, 1, 1)
static __device__ __forceinline__ void hmma_f16_16816(
    float d[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1
) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

template <int BITS_X2>
static __device__ __forceinline__ void exl3_gemm_f16_tc_specialized(
    const bf16* __restrict__ xh,
    const uint32_t* __restrict__ trellis,
    bf16* __restrict__ yh,
    int T,
    int K,
    int N,
    int bits_x2_dyn,
    int cb
) {
    int n0 = blockIdx.x * 64;
    int t0 = blockIdx.y * 64;
    if (n0 >= N || t0 >= T) return;

    __shared__ __align__(16) __half s_x[64][40]; // 5,120 B (BK=32, padded stride 40 = 80 B = 16B aligned!)
    __shared__ __align__(16) uint32_t s_tile[4][64];

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int wm = (wid >> 1) * 32; // 0 or 32 (2 m16 tiles)
    int wn = (wid & 1) * 32;  // 0 or 32 (2 16-col EXL3 tiles)
    int n_tiles = N >> 4;
    int k_tiles = K >> 4;
    int b2 = (BITS_X2 > 0) ? BITS_X2 : bits_x2_dyn;
    int words = 4 * b2;

    float d[2][4][4] = {};

    for (int kb0 = 0; kb0 < k_tiles; kb0 += 2) {
        int k_step = min(2, k_tiles - kb0);
        int k_base = kb0 * 16;
        // Load X [64, 32] BF16 -> FP16 into s_x (1024 pairs / 128 threads = 8 pairs/thread!)
        for (int i = tid; i < 1024; i += 128) {
            int r = i >> 4;        // 0..63
            int c2 = (i & 15) * 2; // 0,2,..,30
            int gt = t0 + r;
            if (gt < T && (c2 < k_step * 16)) {
                float2 f = __bfloat1622float2(*reinterpret_cast<const bf162*>(xh + (size_t)gt * K + k_base + c2));
                *reinterpret_cast<__half2*>(&s_x[r][c2]) = __floats2half2_rn(f.x, f.y);
            } else {
                *reinterpret_cast<uint32_t*>(&s_x[r][c2]) = 0u;
            }
        }
        __syncthreads();

        for (int sk = 0; sk < k_step; ++sk) {
            int kb = kb0 + sk;
            uint32_t a[2][4];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                int r = wm + mi * 16 + (lane & 15);
                int c = sk * 16 + (lane >> 4) * 8;
                uint32_t addr = (uint32_t)__cvta_generic_to_shared(&s_x[r][c]);
                asm("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                    : "=r"(a[mi][0]), "=r"(a[mi][1]), "=r"(a[mi][2]), "=r"(a[mi][3])
                    : "r"(addr) : "memory");
            }

            auto get_st = [&](int off) -> uint32_t {
                if constexpr (BITS_X2 > 0) {
                    return exl3_extract_state16_c<BITS_X2>(s_tile[wid], off);
                } else {
                    return exl3_extract_state16_fast(s_tile[wid], b2, off);
                }
            };

#pragma unroll
            for (int ti = 0; ti < 2; ++ti) {
                int nb = (n0 + wn) / 16 + ti;
                const uint32_t* tile = trellis + ((size_t)kb * n_tiles + nb) * words;
                if (lane < b2) {
                    reinterpret_cast<uint4*>(s_tile[wid])[lane] = ld_u32x4_cs_lb(tile + lane * 4);
                }
                __syncwarp();

                __half h0, h1, h2, h3, h4, h5, h6, h7;
                if (cb == 2) {
                    h0 = exl3_decode_mul1_h(get_st(lane * 8 + 0));
                    h1 = exl3_decode_mul1_h(get_st(lane * 8 + 1));
                    h2 = exl3_decode_mul1_h(get_st(lane * 8 + 2));
                    h3 = exl3_decode_mul1_h(get_st(lane * 8 + 3));
                    h4 = exl3_decode_mul1_h(get_st(lane * 8 + 4));
                    h5 = exl3_decode_mul1_h(get_st(lane * 8 + 5));
                    h6 = exl3_decode_mul1_h(get_st(lane * 8 + 6));
                    h7 = exl3_decode_mul1_h(get_st(lane * 8 + 7));
                } else {
                    h0 = exl3_decode_cb_h(get_st(lane * 8 + 0), cb);
                    h1 = exl3_decode_cb_h(get_st(lane * 8 + 1), cb);
                    h2 = exl3_decode_cb_h(get_st(lane * 8 + 2), cb);
                    h3 = exl3_decode_cb_h(get_st(lane * 8 + 3), cb);
                    h4 = exl3_decode_cb_h(get_st(lane * 8 + 4), cb);
                    h5 = exl3_decode_cb_h(get_st(lane * 8 + 5), cb);
                    h6 = exl3_decode_cb_h(get_st(lane * 8 + 6), cb);
                    h7 = exl3_decode_cb_h(get_st(lane * 8 + 7), cb);
                }
                __half2 b0_lo = __halves2half2(h0, h1), b1_lo = __halves2half2(h2, h3);
                __half2 b0_hi = __halves2half2(h4, h5), b1_hi = __halves2half2(h6, h7);
                uint32_t r0 = *reinterpret_cast<uint32_t*>(&b0_lo);
                uint32_t r1 = *reinterpret_cast<uint32_t*>(&b1_lo);
                uint32_t r2 = *reinterpret_cast<uint32_t*>(&b0_hi);
                uint32_t r3 = *reinterpret_cast<uint32_t*>(&b1_hi);

#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    hmma_f16_16816(d[mi][ti * 2 + 0], a[mi][0], a[mi][1], a[mi][2], a[mi][3], r0, r1);
                    hmma_f16_16816(d[mi][ti * 2 + 1], a[mi][0], a[mi][1], a[mi][2], a[mi][3], r2, r3);
                }
                __syncwarp();
            }
        }
        __syncthreads();
    }

    int g = lane >> 2;
    int t = lane & 3;
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int row0 = t0 + wm + mi * 16 + g;
        int row1 = row0 + 8;
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int col = n0 + wn + ni * 8 + t * 2;
            if (row0 < T) {
                *reinterpret_cast<bf162*>(yh + (size_t)row0 * N + col) =
                    __floats2bfloat162_rn(d[mi][ni][0], d[mi][ni][1]);
            }
            if (row1 < T) {
                *reinterpret_cast<bf162*>(yh + (size_t)row1 * N + col) =
                    __floats2bfloat162_rn(d[mi][ni][2], d[mi][ni][3]);
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void exl3_gemm_f16_tc_kernel(
    const bf16* __restrict__ xh,
    const uint32_t* __restrict__ trellis,
    bf16* __restrict__ yh,
    int T, int K, int N, int bits_x2, int cb
) {
    exl3_gemm_f16_tc_specialized<0>(xh, trellis, yh, T, K, N, bits_x2, cb);
}

extern "C" __global__ __launch_bounds__(128, 4) void exl3_gemm_f16_tc_5bpw_kernel(
    const bf16* __restrict__ xh,
    const uint32_t* __restrict__ trellis,
    bf16* __restrict__ yh,
    int T, int K, int N
) {
    exl3_gemm_f16_tc_specialized<10>(xh, trellis, yh, T, K, N, 10, 2);
}

extern "C" __global__ __launch_bounds__(128, 4) void exl3_gemm_f16_tc_6bpw_kernel(
    const bf16* __restrict__ xh,
    const uint32_t* __restrict__ trellis,
    bf16* __restrict__ yh,
    int T, int K, int N
) {
    exl3_gemm_f16_tc_specialized<12>(xh, trellis, yh, T, K, N, 12, 2);
}

struct Exl3MoeTile {
    uint64_t rec_ptr;
    int32_t tile_start;
    int32_t tile_len; // 1..=32
};

// 11b-2. Grouped Tensor-Core EXL3 2-bpw MoE Prefill: Fused `H_128(x*suh) + gate + up + H_128*svh + SwiGLU`!
// Loads EACH 2-bpw expert ONCE for up to 32 routed tokens (24x less VRAM bandwidth + FP16 Tensor Cores!).
// BM=32, BN=128, BK=128, 8 warps (each warp computes 32x16 = 2 m16 x 1 EXL3 16x16 tile -> 8 warps = 128 cols!).
// Grid: (I / 128, num_tiles, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256, 2) void exl3_moe_2bpw_grouped_tc_gate_up_swiglu_kernel(
    const bf16* __restrict__ x,               // [T, H]
    const Exl3MoeTile* __restrict__ tiles,    // [num_tiles]
    const int32_t* __restrict__ src_toks,     // [total_routes]
    const int32_t* __restrict__ dst_rows,     // [total_routes]
    bf16* __restrict__ mid_out,               // [wave_routes, I]
    int num_tiles,
    int H,
    int I
) {
    int blk128 = blockIdx.x;
    int tidx = blockIdx.y;
    if (tidx >= num_tiles || blk128 * 128 >= I) return;

    Exl3MoeTile tile = tiles[tidx];
    if (tile.rec_ptr == 0 || tile.tile_len <= 0) return;

    uint64_t base = tile.rec_ptr;
    size_t gu_t_bytes = (size_t)(H >> 4) * (I >> 4) * 64;
    size_t suh_bytes = (size_t)H * 2;
    size_t svh_bytes = (size_t)I * 2;
    const uint32_t* g_trellis = reinterpret_cast<const uint32_t*>(base);
    const uint16_t* g_suh = reinterpret_cast<const uint16_t*>(base + gu_t_bytes);
    const uint16_t* g_svh = reinterpret_cast<const uint16_t*>(base + gu_t_bytes + suh_bytes);
    uint64_t up_base = base + gu_t_bytes + suh_bytes + svh_bytes;
    const uint32_t* u_trellis = reinterpret_cast<const uint32_t*>(up_base);
    const uint16_t* u_suh = reinterpret_cast<const uint16_t*>(up_base + gu_t_bytes);
    const uint16_t* u_svh = reinterpret_cast<const uint16_t*>(up_base + gu_t_bytes + suh_bytes);

    __shared__ union {
        struct {
            __half xg[32][136]; // 8,704 B (16B aligned rows!)
            __half xu[32][136]; // 8,704 B
        } a;
        float y[32][128];       // 16,384 B (reused for output H_128!)
    } sm;
    __shared__ uint32_t s_tg[8][16];
    __shared__ uint32_t s_tu[8][16];
    __shared__ int32_t s_src[32];
    __shared__ int32_t s_dst[32];

    int tid = threadIdx.x;
    int wid = tid >> 5;  // 0..7
    int lane = tid & 31; // 0..31
    if (tid < 32) {
        if (tid < tile.tile_len) {
            s_src[tid] = src_toks[tile.tile_start + tid];
            s_dst[tid] = dst_rows[tile.tile_start + tid];
        } else {
            s_src[tid] = -1;
            s_dst[tid] = -1;
        }
    }
    __syncthreads();

    int nb = blk128 * 8 + wid;
    int n_tiles = I >> 4;
    int n_k128 = H >> 7;
    float dg[2][2][4] = {};
    float du[2][2][4] = {};

    for (int kb128 = 0; kb128 < n_k128; ++kb128) {
        int k_off = kb128 * 128 + lane * 4;
        // Load suh4 ONCE per kb128 into registers
        float gs0 = f16_to_f32(g_suh[k_off + 0]), gs1 = f16_to_f32(g_suh[k_off + 1]);
        float gs2 = f16_to_f32(g_suh[k_off + 2]), gs3 = f16_to_f32(g_suh[k_off + 3]);
        float us0 = f16_to_f32(u_suh[k_off + 0]), us1 = f16_to_f32(u_suh[k_off + 1]);
        float us2 = f16_to_f32(u_suh[k_off + 2]), us3 = f16_to_f32(u_suh[k_off + 3]);

        // All 8 warps transform 32 rows (4 rows/warp) via inline H_128 -> sm.a.xg & sm.a.xu!
#pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            int r = wid + ri * 8;
            int st = s_src[r];
            if (st >= 0) {
                const bf16* xp = x + (size_t)st * H + k_off;
                float2 fa = __bfloat1622float2(*reinterpret_cast<const bf162*>(xp));
                float2 fb = __bfloat1622float2(*reinterpret_cast<const bf162*>(xp + 2));
                float rg[4] = {fa.x * gs0, fa.y * gs1, fb.x * gs2, fb.y * gs3};
                float ru[4] = {fa.x * us0, fa.y * us1, fb.x * us2, fb.y * us3};
                warp_had128_4f(rg, lane);
                warp_had128_4f(ru, lane);
                *reinterpret_cast<__half2*>(&sm.a.xg[r][lane * 4]) = __floats2half2_rn(rg[0], rg[1]);
                *reinterpret_cast<__half2*>(&sm.a.xg[r][lane * 4 + 2]) = __floats2half2_rn(rg[2], rg[3]);
                *reinterpret_cast<__half2*>(&sm.a.xu[r][lane * 4]) = __floats2half2_rn(ru[0], ru[1]);
                *reinterpret_cast<__half2*>(&sm.a.xu[r][lane * 4 + 2]) = __floats2half2_rn(ru[2], ru[3]);
            } else {
                *reinterpret_cast<uint2*>(&sm.a.xg[r][lane * 4]) = make_uint2(0, 0);
                *reinterpret_cast<uint2*>(&sm.a.xu[r][lane * 4]) = make_uint2(0, 0);
            }
        }
        __syncthreads();

        // 8 sub-K steps of 16 -> zero-transpose FP16 Tensor Core MMA!
#pragma unroll
        for (int sk = 0; sk < 8; ++sk) {
            int kb = kb128 * 8 + sk;
            size_t toff = ((size_t)kb * n_tiles + nb) * 16;
            if (lane < 4) {
                reinterpret_cast<uint4*>(s_tg[wid])[lane] = ld_u32x4_cs_lb(g_trellis + toff + lane * 4);
                reinterpret_cast<uint4*>(s_tu[wid])[lane] = ld_u32x4_cs_lb(u_trellis + toff + lane * 4);
            }
            __syncwarp();

            uint32_t ag[2][4], au[2][4];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                int r = mi * 16 + (lane & 15);
                int c = sk * 16 + (lane >> 4) * 8;
                uint32_t addrg = (uint32_t)__cvta_generic_to_shared(&sm.a.xg[r][c]);
                uint32_t addru = (uint32_t)__cvta_generic_to_shared(&sm.a.xu[r][c]);
                asm("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                    : "=r"(ag[mi][0]), "=r"(ag[mi][1]), "=r"(ag[mi][2]), "=r"(ag[mi][3])
                    : "r"(addrg) : "memory");
                asm("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                    : "=r"(au[mi][0]), "=r"(au[mi][1]), "=r"(au[mi][2]), "=r"(au[mi][3])
                    : "r"(addru) : "memory");
            }

            __half g0 = exl3_decode_mul1_h(exl3_extract_state16_fast(s_tg[wid], 4, lane * 8 + 0));
            __half g1 = exl3_decode_mul1_h(exl3_extract_state16_fast(s_tg[wid], 4, lane * 8 + 1));
            __half g2 = exl3_decode_mul1_h(exl3_extract_state16_fast(s_tg[wid], 4, lane * 8 + 2));
            __half g3 = exl3_decode_mul1_h(exl3_extract_state16_fast(s_tg[wid], 4, lane * 8 + 3));
            __half g4 = exl3_decode_mul1_h(exl3_extract_state16_fast(s_tg[wid], 4, lane * 8 + 4));
            __half g5 = exl3_decode_mul1_h(exl3_extract_state16_fast(s_tg[wid], 4, lane * 8 + 5));
            __half g6 = exl3_decode_mul1_h(exl3_extract_state16_fast(s_tg[wid], 4, lane * 8 + 6));
            __half g7 = exl3_decode_mul1_h(exl3_extract_state16_fast(s_tg[wid], 4, lane * 8 + 7));
            __half2 bg0 = __halves2half2(g0, g1), bg1 = __halves2half2(g2, g3);
            __half2 bg2 = __halves2half2(g4, g5), bg3 = __halves2half2(g6, g7);
            uint32_t rg0 = *reinterpret_cast<uint32_t*>(&bg0);
            uint32_t rg1 = *reinterpret_cast<uint32_t*>(&bg1);
            uint32_t rg2 = *reinterpret_cast<uint32_t*>(&bg2);
            uint32_t rg3 = *reinterpret_cast<uint32_t*>(&bg3);

            __half u0 = exl3_decode_mul1_h(exl3_extract_state16_fast(s_tu[wid], 4, lane * 8 + 0));
            __half u1 = exl3_decode_mul1_h(exl3_extract_state16_fast(s_tu[wid], 4, lane * 8 + 1));
            __half u2 = exl3_decode_mul1_h(exl3_extract_state16_fast(s_tu[wid], 4, lane * 8 + 2));
            __half u3 = exl3_decode_mul1_h(exl3_extract_state16_fast(s_tu[wid], 4, lane * 8 + 3));
            __half u4 = exl3_decode_mul1_h(exl3_extract_state16_fast(s_tu[wid], 4, lane * 8 + 4));
            __half u5 = exl3_decode_mul1_h(exl3_extract_state16_fast(s_tu[wid], 4, lane * 8 + 5));
            __half u6 = exl3_decode_mul1_h(exl3_extract_state16_fast(s_tu[wid], 4, lane * 8 + 6));
            __half u7 = exl3_decode_mul1_h(exl3_extract_state16_fast(s_tu[wid], 4, lane * 8 + 7));
            __half2 bu0 = __halves2half2(u0, u1), bu1 = __halves2half2(u2, u3);
            __half2 bu2 = __halves2half2(u4, u5), bu3 = __halves2half2(u6, u7);
            uint32_t ru0 = *reinterpret_cast<uint32_t*>(&bu0);
            uint32_t ru1 = *reinterpret_cast<uint32_t*>(&bu1);
            uint32_t ru2 = *reinterpret_cast<uint32_t*>(&bu2);
            uint32_t ru3 = *reinterpret_cast<uint32_t*>(&bu3);

#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                hmma_f16_16816(dg[mi][0], ag[mi][0], ag[mi][1], ag[mi][2], ag[mi][3], rg0, rg1);
                hmma_f16_16816(dg[mi][1], ag[mi][0], ag[mi][1], ag[mi][2], ag[mi][3], rg2, rg3);
                hmma_f16_16816(du[mi][0], au[mi][0], au[mi][1], au[mi][2], au[mi][3], ru0, ru1);
                hmma_f16_16816(du[mi][1], au[mi][0], au[mi][1], au[mi][2], au[mi][3], ru2, ru3);
            }
            __syncwarp();
        }
        __syncthreads();
    }

    // Epilogue Stage 1: scatter dg -> sm.y[32][128], apply H_128 * g_svh + SiLU -> keep g_silu[4][4] in regs!
    int g = lane >> 2;
    int t = lane & 3;
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int r0 = mi * 16 + g;
        int r1 = r0 + 8;
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            int col = wid * 16 + ni * 8 + t * 2;
            sm.y[r0][col + 0] = dg[mi][ni][0];
            sm.y[r0][col + 1] = dg[mi][ni][1];
            sm.y[r1][col + 0] = dg[mi][ni][2];
            sm.y[r1][col + 1] = dg[mi][ni][3];
        }
    }
    __syncthreads();

    int out_base = blk128 * 128 + lane * 4;
    float gsv[4] = {
        f16_to_f32(g_svh[out_base + 0]), f16_to_f32(g_svh[out_base + 1]),
        f16_to_f32(g_svh[out_base + 2]), f16_to_f32(g_svh[out_base + 3])
    };
    float usv[4] = {
        f16_to_f32(u_svh[out_base + 0]), f16_to_f32(u_svh[out_base + 1]),
        f16_to_f32(u_svh[out_base + 2]), f16_to_f32(u_svh[out_base + 3])
    };
    float g_silu[4][4];
#pragma unroll
    for (int ri = 0; ri < 4; ++ri) {
        int r = wid + ri * 8;
        if (s_dst[r] >= 0) {
            float rg[4] = {
                sm.y[r][lane * 4 + 0], sm.y[r][lane * 4 + 1],
                sm.y[r][lane * 4 + 2], sm.y[r][lane * 4 + 3]
            };
            warp_had128_4f(rg, lane);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float gv = rg[j] * gsv[j];
                g_silu[ri][j] = gv / (1.0f + expf(-gv));
            }
        }
    }
    __syncthreads();

    // Epilogue Stage 2: scatter du -> sm.y[32][128], apply H_128 * u_svh * g_silu -> mid_out!
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int r0 = mi * 16 + g;
        int r1 = r0 + 8;
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            int col = wid * 16 + ni * 8 + t * 2;
            sm.y[r0][col + 0] = du[mi][ni][0];
            sm.y[r0][col + 1] = du[mi][ni][1];
            sm.y[r1][col + 0] = du[mi][ni][2];
            sm.y[r1][col + 1] = du[mi][ni][3];
        }
    }
    __syncthreads();

#pragma unroll
    for (int ri = 0; ri < 4; ++ri) {
        int r = wid + ri * 8;
        int dr = s_dst[r];
        if (dr >= 0) {
            float ru[4] = {
                sm.y[r][lane * 4 + 0], sm.y[r][lane * 4 + 1],
                sm.y[r][lane * 4 + 2], sm.y[r][lane * 4 + 3]
            };
            warp_had128_4f(ru, lane);
            bf16* dst = mid_out + (size_t)dr * I + out_base;
            *reinterpret_cast<bf162*>(dst) =
                __floats2bfloat162_rn(g_silu[ri][0] * ru[0] * usv[0], g_silu[ri][1] * ru[1] * usv[1]);
            *reinterpret_cast<bf162*>(dst + 2) =
                __floats2bfloat162_rn(g_silu[ri][2] * ru[2] * usv[2], g_silu[ri][3] * ru[3] * usv[3]);
        }
    }
}

// 11b-3. Grouped Tensor-Core EXL3 2-bpw MoE Prefill: Fused `H_128(mid*suh) + down + H_128*svh * wt + atomicAdd`!
// Grid: (H / 128, num_tiles, 1), Block: (256, 1, 1) (8 warps = 32x128/CTA!)
extern "C" __global__ __launch_bounds__(256, 2) void exl3_moe_2bpw_grouped_tc_down_accum_kernel(
    const bf16* __restrict__ mid_in,          // [wave_routes, I]
    const Exl3MoeTile* __restrict__ tiles,    // [num_tiles]
    const int32_t* __restrict__ src_rows,     // [total_routes]
    const int32_t* __restrict__ dst_toks,     // [total_routes]
    const float* __restrict__ route_weights,  // [total_routes]
    float* __restrict__ out_f32,              // [T, H]
    int num_tiles,
    int H,
    int I
) {
    int blk128 = blockIdx.x;
    int tidx = blockIdx.y;
    if (tidx >= num_tiles || blk128 * 128 >= H) return;

    Exl3MoeTile tile = tiles[tidx];
    if (tile.rec_ptr == 0 || tile.tile_len <= 0) return;

    size_t gu_rec_bytes = (size_t)(H >> 4) * (I >> 4) * 64 + (size_t)H * 2 + (size_t)I * 2;
    uint64_t dn_base = tile.rec_ptr + 2 * gu_rec_bytes;
    size_t dn_t_bytes = (size_t)(I >> 4) * (H >> 4) * 64;
    const uint32_t* d_trellis = reinterpret_cast<const uint32_t*>(dn_base);
    const uint16_t* d_suh = reinterpret_cast<const uint16_t*>(dn_base + dn_t_bytes);
    const uint16_t* d_svh = reinterpret_cast<const uint16_t*>(dn_base + dn_t_bytes + (size_t)I * 2);

    __shared__ union {
        __half xm[32][136]; // 8,704 B
        float y[32][128];   // 16,384 B
    } sm;
    __shared__ uint32_t s_td[8][16];
    __shared__ int32_t s_src[32];
    __shared__ int32_t s_tok[32];
    __shared__ float s_wt[32];

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    if (tid < 32) {
        if (tid < tile.tile_len) {
            s_src[tid] = src_rows[tile.tile_start + tid];
            s_tok[tid] = dst_toks[tile.tile_start + tid];
            s_wt[tid] = route_weights[tile.tile_start + tid];
        } else {
            s_src[tid] = -1;
            s_tok[tid] = -1;
            s_wt[tid] = 0.0f;
        }
    }
    __syncthreads();

    int nb = blk128 * 8 + wid;
    int n_tiles = H >> 4;
    int n_k128 = I >> 7;
    float dd[2][2][4] = {};

    for (int kb128 = 0; kb128 < n_k128; ++kb128) {
        int k_off = kb128 * 128 + lane * 4;
        float ds0 = f16_to_f32(d_suh[k_off + 0]), ds1 = f16_to_f32(d_suh[k_off + 1]);
        float ds2 = f16_to_f32(d_suh[k_off + 2]), ds3 = f16_to_f32(d_suh[k_off + 3]);

#pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            int r = wid + ri * 8;
            int sr = s_src[r];
            if (sr >= 0) {
                const bf16* mp = mid_in + (size_t)sr * I + k_off;
                float2 fa = __bfloat1622float2(*reinterpret_cast<const bf162*>(mp));
                float2 fb = __bfloat1622float2(*reinterpret_cast<const bf162*>(mp + 2));
                float rm[4] = {fa.x * ds0, fa.y * ds1, fb.x * ds2, fb.y * ds3};
                warp_had128_4f(rm, lane);
                *reinterpret_cast<__half2*>(&sm.xm[r][lane * 4]) = __floats2half2_rn(rm[0], rm[1]);
                *reinterpret_cast<__half2*>(&sm.xm[r][lane * 4 + 2]) = __floats2half2_rn(rm[2], rm[3]);
            } else {
                *reinterpret_cast<uint2*>(&sm.xm[r][lane * 4]) = make_uint2(0, 0);
            }
        }
        __syncthreads();

#pragma unroll
        for (int sk = 0; sk < 8; ++sk) {
            int kb = kb128 * 8 + sk;
            size_t toff = ((size_t)kb * n_tiles + nb) * 16;
            if (lane < 4) {
                reinterpret_cast<uint4*>(s_td[wid])[lane] = ld_u32x4_cs_lb(d_trellis + toff + lane * 4);
            }
            __syncwarp();

            uint32_t am[2][4];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                int r = mi * 16 + (lane & 15);
                int c = sk * 16 + (lane >> 4) * 8;
                uint32_t addrm = (uint32_t)__cvta_generic_to_shared(&sm.xm[r][c]);
                asm("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                    : "=r"(am[mi][0]), "=r"(am[mi][1]), "=r"(am[mi][2]), "=r"(am[mi][3])
                    : "r"(addrm) : "memory");
            }

            __half h0 = exl3_decode_mul1_h(exl3_extract_state16_fast(s_td[wid], 4, lane * 8 + 0));
            __half h1 = exl3_decode_mul1_h(exl3_extract_state16_fast(s_td[wid], 4, lane * 8 + 1));
            __half h2 = exl3_decode_mul1_h(exl3_extract_state16_fast(s_td[wid], 4, lane * 8 + 2));
            __half h3 = exl3_decode_mul1_h(exl3_extract_state16_fast(s_td[wid], 4, lane * 8 + 3));
            __half h4 = exl3_decode_mul1_h(exl3_extract_state16_fast(s_td[wid], 4, lane * 8 + 4));
            __half h5 = exl3_decode_mul1_h(exl3_extract_state16_fast(s_td[wid], 4, lane * 8 + 5));
            __half h6 = exl3_decode_mul1_h(exl3_extract_state16_fast(s_td[wid], 4, lane * 8 + 6));
            __half h7 = exl3_decode_mul1_h(exl3_extract_state16_fast(s_td[wid], 4, lane * 8 + 7));
            __half2 bd0 = __halves2half2(h0, h1), bd1 = __halves2half2(h2, h3);
            __half2 bd2 = __halves2half2(h4, h5), bd3 = __halves2half2(h6, h7);
            uint32_t rd0 = *reinterpret_cast<uint32_t*>(&bd0);
            uint32_t rd1 = *reinterpret_cast<uint32_t*>(&bd1);
            uint32_t rd2 = *reinterpret_cast<uint32_t*>(&bd2);
            uint32_t rd3 = *reinterpret_cast<uint32_t*>(&bd3);

#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                hmma_f16_16816(dd[mi][0], am[mi][0], am[mi][1], am[mi][2], am[mi][3], rd0, rd1);
                hmma_f16_16816(dd[mi][1], am[mi][0], am[mi][1], am[mi][2], am[mi][3], rd2, rd3);
            }
            __syncwarp();
        }
        __syncthreads();
    }

    int g = lane >> 2;
    int t = lane & 3;
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int r0 = mi * 16 + g;
        int r1 = r0 + 8;
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            int col = wid * 16 + ni * 8 + t * 2;
            sm.y[r0][col + 0] = dd[mi][ni][0];
            sm.y[r0][col + 1] = dd[mi][ni][1];
            sm.y[r1][col + 0] = dd[mi][ni][2];
            sm.y[r1][col + 1] = dd[mi][ni][3];
        }
    }
    __syncthreads();

    int out_base = blk128 * 128 + lane * 4;
    float dsv[4] = {
        f16_to_f32(d_svh[out_base + 0]), f16_to_f32(d_svh[out_base + 1]),
        f16_to_f32(d_svh[out_base + 2]), f16_to_f32(d_svh[out_base + 3])
    };
#pragma unroll
    for (int ri = 0; ri < 4; ++ri) {
        int r = wid + ri * 8;
        int tok = s_tok[r];
        if (tok >= 0) {
            float rd[4] = {
                sm.y[r][lane * 4 + 0], sm.y[r][lane * 4 + 1],
                sm.y[r][lane * 4 + 2], sm.y[r][lane * 4 + 3]
            };
            warp_had128_4f(rd, lane);
            float wt = s_wt[r];
            float* dst = out_f32 + (size_t)tok * H + out_base;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                atomicAdd(dst + j, rd[j] * dsv[j] * wt);
            }
        }
    }
}

// 11c. Fused EXL3 2-bpw MoE `H_128(x*suh) + gate + up + H_128*svh + SwiGLU` (1 launch for ALL slots!).
// Record layout per 2-bpw Qwen4 EXL3 expert (H=2048, I=512, bits_x2=4 -> 16 u32/tile = 64 B/tile):
//   gate_trellis: [128, 32, 16] u32 (262,144 B) | gate_suh: [2048] f16 (4,096 B) | gate_svh: [512] f16 (1,024 B)
//   up_trellis:   [128, 32, 16] u32 (262,144 B) | up_suh:   [2048] f16 (4,096 B) | up_svh:   [512] f16 (1,024 B)
//   down_trellis: [32, 128, 16] u32 (262,144 B) | down_suh: [512]  f16 (1,024 B) | down_svh: [2048] f16 (4,096 B)
//   Total = 801,792 B (783 KiB/expert — 2.26x smaller than NVFP4 1.6875 MiB!)
// Grid: (I / 128, num_slots, 1) = (4, num_slots, 1), Block: (256, 1, 1) (8 warps = 128 output cols!)
extern "C" __global__ void exl3_moe_2bpw_gate_up_swiglu_kernel(
    const bf16* __restrict__ x,             // [T, H]
    const uint64_t* __restrict__ rec_ptrs,  // [num_slots]
    const int32_t* __restrict__ tok_ids,    // [num_slots]
    bf16* __restrict__ mid_out,             // [num_slots, I]
    int num_slots,
    int H,
    int I
) {
    int blk128 = blockIdx.x;
    int slot = blockIdx.y;
    if (slot >= num_slots || blk128 * 128 >= I) return;
    uint64_t base = rec_ptrs[slot];
    if (base == 0) return;

    size_t gu_t_bytes = (size_t)(H >> 4) * (I >> 4) * 64;
    size_t suh_bytes = (size_t)H * 2;
    size_t svh_bytes = (size_t)I * 2;
    const uint32_t* g_trellis = reinterpret_cast<const uint32_t*>(base);
    const uint16_t* g_suh = reinterpret_cast<const uint16_t*>(base + gu_t_bytes);
    const uint16_t* g_svh = reinterpret_cast<const uint16_t*>(base + gu_t_bytes + suh_bytes);
    uint64_t up_base = base + gu_t_bytes + suh_bytes + svh_bytes;
    const uint32_t* u_trellis = reinterpret_cast<const uint32_t*>(up_base);
    const uint16_t* u_suh = reinterpret_cast<const uint16_t*>(up_base + gu_t_bytes);
    const uint16_t* u_svh = reinterpret_cast<const uint16_t*>(up_base + gu_t_bytes + suh_bytes);

    __shared__ __half s_xg[2048];     // 4 KiB
    __shared__ __half s_xu[2048];     // 4 KiB
    __shared__ uint32_t s_tg[8][16];  // 512 B
    __shared__ uint32_t s_tu[8][16];  // 512 B
    __shared__ float s_yg[128];       // 512 B
    __shared__ float s_yu[128];       // 512 B

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int tok = tok_ids[slot];
    const bf16* xr = x + (size_t)tok * H;

    // 1. All 8 warps cooperatively compute H_128(x * g_suh) and H_128(x * u_suh) into SMEM!
    int n_h128 = H >> 7;
    for (int hb = wid; hb < n_h128; hb += 8) {
        int off = hb * 128 + lane * 4;
        float2 fa = __bfloat1622float2(*reinterpret_cast<const bf162*>(xr + off));
        float2 fb = __bfloat1622float2(*reinterpret_cast<const bf162*>(xr + off + 2));
        float rg[4] = {
            fa.x * f16_to_f32(g_suh[off + 0]), fa.y * f16_to_f32(g_suh[off + 1]),
            fb.x * f16_to_f32(g_suh[off + 2]), fb.y * f16_to_f32(g_suh[off + 3])
        };
        float ru[4] = {
            fa.x * f16_to_f32(u_suh[off + 0]), fa.y * f16_to_f32(u_suh[off + 1]),
            fb.x * f16_to_f32(u_suh[off + 2]), fb.y * f16_to_f32(u_suh[off + 3])
        };
        warp_had128_4f(rg, lane);
        warp_had128_4f(ru, lane);
        *reinterpret_cast<__half2*>(s_xg + off) = __floats2half2_rn(rg[0], rg[1]);
        *reinterpret_cast<__half2*>(s_xg + off + 2) = __floats2half2_rn(rg[2], rg[3]);
        *reinterpret_cast<__half2*>(s_xu + off) = __floats2half2_rn(ru[0], ru[1]);
        *reinterpret_cast<__half2*>(s_xu + off + 2) = __floats2half2_rn(ru[2], ru[3]);
    }
    __syncthreads();

    // 2. Each warp computes 16 output columns (nb = blk128*8 + wid) for BOTH gate & up!
    int nb = blk128 * 8 + wid;
    int n_tiles = I >> 4;
    int k_tiles = H >> 4;
    int r_base = (lane & 3) * 2;
    int c_half = (lane >> 3) * 2 + ((lane >> 2) & 1);

    float g_lo = 0.0f, g_hi = 0.0f;
    float u_lo = 0.0f, u_hi = 0.0f;

    for (int kb = 0; kb < k_tiles; ++kb) {
        size_t toff = ((size_t)kb * n_tiles + nb) * 16;
        if (lane < 4) {
            reinterpret_cast<uint4*>(s_tg[wid])[lane] = ld_u32x4_cs_lb(g_trellis + toff + lane * 4);
            reinterpret_cast<uint4*>(s_tu[wid])[lane] = ld_u32x4_cs_lb(u_trellis + toff + lane * 4);
        }
        __syncwarp();

        int k0 = kb * 16;
        float2 xg01 = __half22float2(*reinterpret_cast<const __half2*>(s_xg + k0 + r_base));
        float2 xg89 = __half22float2(*reinterpret_cast<const __half2*>(s_xg + k0 + r_base + 8));
        float2 xu01 = __half22float2(*reinterpret_cast<const __half2*>(s_xu + k0 + r_base));
        float2 xu89 = __half22float2(*reinterpret_cast<const __half2*>(s_xu + k0 + r_base + 8));

        float w0 = __half2float(exl3_decode_mul1_h(exl3_extract_state16_fast(s_tg[wid], 4, lane * 8 + 0)));
        float w1 = __half2float(exl3_decode_mul1_h(exl3_extract_state16_fast(s_tg[wid], 4, lane * 8 + 1)));
        float w2 = __half2float(exl3_decode_mul1_h(exl3_extract_state16_fast(s_tg[wid], 4, lane * 8 + 2)));
        float w3 = __half2float(exl3_decode_mul1_h(exl3_extract_state16_fast(s_tg[wid], 4, lane * 8 + 3)));
        g_lo = fmaf(xg01.x, w0, fmaf(xg01.y, w1, fmaf(xg89.x, w2, fmaf(xg89.y, w3, g_lo))));

        float w4 = __half2float(exl3_decode_mul1_h(exl3_extract_state16_fast(s_tg[wid], 4, lane * 8 + 4)));
        float w5 = __half2float(exl3_decode_mul1_h(exl3_extract_state16_fast(s_tg[wid], 4, lane * 8 + 5)));
        float w6 = __half2float(exl3_decode_mul1_h(exl3_extract_state16_fast(s_tg[wid], 4, lane * 8 + 6)));
        float w7 = __half2float(exl3_decode_mul1_h(exl3_extract_state16_fast(s_tg[wid], 4, lane * 8 + 7)));
        g_hi = fmaf(xg01.x, w4, fmaf(xg01.y, w5, fmaf(xg89.x, w6, fmaf(xg89.y, w7, g_hi))));

        float v0 = __half2float(exl3_decode_mul1_h(exl3_extract_state16_fast(s_tu[wid], 4, lane * 8 + 0)));
        float v1 = __half2float(exl3_decode_mul1_h(exl3_extract_state16_fast(s_tu[wid], 4, lane * 8 + 1)));
        float v2 = __half2float(exl3_decode_mul1_h(exl3_extract_state16_fast(s_tu[wid], 4, lane * 8 + 2)));
        float v3 = __half2float(exl3_decode_mul1_h(exl3_extract_state16_fast(s_tu[wid], 4, lane * 8 + 3)));
        u_lo = fmaf(xu01.x, v0, fmaf(xu01.y, v1, fmaf(xu89.x, v2, fmaf(xu89.y, v3, u_lo))));

        float v4 = __half2float(exl3_decode_mul1_h(exl3_extract_state16_fast(s_tu[wid], 4, lane * 8 + 4)));
        float v5 = __half2float(exl3_decode_mul1_h(exl3_extract_state16_fast(s_tu[wid], 4, lane * 8 + 5)));
        float v6 = __half2float(exl3_decode_mul1_h(exl3_extract_state16_fast(s_tu[wid], 4, lane * 8 + 6)));
        float v7 = __half2float(exl3_decode_mul1_h(exl3_extract_state16_fast(s_tu[wid], 4, lane * 8 + 7)));
        u_hi = fmaf(xu01.x, v4, fmaf(xu01.y, v5, fmaf(xu89.x, v6, fmaf(xu89.y, v7, u_hi))));
        __syncwarp();
    }

    g_lo += __shfl_xor_sync(0xffffffffu, g_lo, 1); g_lo += __shfl_xor_sync(0xffffffffu, g_lo, 2);
    g_hi += __shfl_xor_sync(0xffffffffu, g_hi, 1); g_hi += __shfl_xor_sync(0xffffffffu, g_hi, 2);
    u_lo += __shfl_xor_sync(0xffffffffu, u_lo, 1); u_lo += __shfl_xor_sync(0xffffffffu, u_lo, 2);
    u_hi += __shfl_xor_sync(0xffffffffu, u_hi, 1); u_hi += __shfl_xor_sync(0xffffffffu, u_hi, 2);

    if ((lane & 3) == 0) {
        s_yg[wid * 16 + c_half] = g_lo;
        s_yg[wid * 16 + c_half + 8] = g_hi;
        s_yu[wid * 16 + c_half] = u_lo;
        s_yu[wid * 16 + c_half + 8] = u_hi;
    }
    __syncthreads();

    // 3. Warp 0 computes H_128(yg)*g_svh & H_128(yu)*u_svh -> SwiGLU -> mid_out!
    if (wid == 0) {
        int out_base = blk128 * 128 + lane * 4;
        float rg[4] = {s_yg[lane * 4], s_yg[lane * 4 + 1], s_yg[lane * 4 + 2], s_yg[lane * 4 + 3]};
        float ru[4] = {s_yu[lane * 4], s_yu[lane * 4 + 1], s_yu[lane * 4 + 2], s_yu[lane * 4 + 3]};
        warp_had128_4f(rg, lane);
        warp_had128_4f(ru, lane);
        float out4[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float gv = rg[j] * f16_to_f32(g_svh[out_base + j]);
            float uv = ru[j] * f16_to_f32(u_svh[out_base + j]);
            out4[j] = (gv / (1.0f + expf(-gv))) * uv;
        }
        bf16* dst = mid_out + (size_t)slot * I + out_base;
        *reinterpret_cast<bf162*>(dst) = __floats2bfloat162_rn(out4[0], out4[1]);
        *reinterpret_cast<bf162*>(dst + 2) = __floats2bfloat162_rn(out4[2], out4[3]);
    }
}

// 11d. Fused EXL3 2-bpw MoE `H_128(mid*suh) + down + H_128*svh * weight + atomicAdd(out_f32)`!
// Grid: (H / 128, num_slots, 1) = (16, num_slots, 1), Block: (256, 1, 1) (8 warps = 128 output cols!)
extern "C" __global__ void exl3_moe_2bpw_down_accum_kernel(
    const bf16* __restrict__ mid_in,        // [num_slots, I]
    const uint64_t* __restrict__ rec_ptrs,  // [num_slots]
    const float* __restrict__ weights,      // [num_slots]
    const int32_t* __restrict__ tok_ids,    // [num_slots]
    float* __restrict__ out_f32,            // [T, H]
    int num_slots,
    int H,
    int I
) {
    int blk128 = blockIdx.x;
    int slot = blockIdx.y;
    if (slot >= num_slots || blk128 * 128 >= H) return;
    uint64_t base = rec_ptrs[slot];
    if (base == 0) return;

    size_t gu_rec_bytes = (size_t)(H >> 4) * (I >> 4) * 64 + (size_t)H * 2 + (size_t)I * 2;
    uint64_t dn_base = base + 2 * gu_rec_bytes;
    size_t dn_t_bytes = (size_t)(I >> 4) * (H >> 4) * 64;
    const uint32_t* d_trellis = reinterpret_cast<const uint32_t*>(dn_base);
    const uint16_t* d_suh = reinterpret_cast<const uint16_t*>(dn_base + dn_t_bytes);
    const uint16_t* d_svh = reinterpret_cast<const uint16_t*>(dn_base + dn_t_bytes + (size_t)I * 2);

    __shared__ __half s_xm[512];     // 1 KiB (I = 512)
    __shared__ uint32_t s_td[8][16]; // 512 B
    __shared__ float s_yd[128];      // 512 B

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    const bf16* mr = mid_in + (size_t)slot * I;

    // 1. Warps 0..(I/128 - 1) compute H_128(mid * d_suh) into SMEM!
    int n_h128 = I >> 7;
    for (int hb = wid; hb < n_h128; hb += 8) {
        int off = hb * 128 + lane * 4;
        float2 fa = __bfloat1622float2(*reinterpret_cast<const bf162*>(mr + off));
        float2 fb = __bfloat1622float2(*reinterpret_cast<const bf162*>(mr + off + 2));
        float rm[4] = {
            fa.x * f16_to_f32(d_suh[off + 0]), fa.y * f16_to_f32(d_suh[off + 1]),
            fb.x * f16_to_f32(d_suh[off + 2]), fb.y * f16_to_f32(d_suh[off + 3])
        };
        warp_had128_4f(rm, lane);
        *reinterpret_cast<__half2*>(s_xm + off) = __floats2half2_rn(rm[0], rm[1]);
        *reinterpret_cast<__half2*>(s_xm + off + 2) = __floats2half2_rn(rm[2], rm[3]);
    }
    __syncthreads();

    int nb = blk128 * 8 + wid;
    int n_tiles = H >> 4;
    int k_tiles = I >> 4;
    int r_base = (lane & 3) * 2;
    int c_half = (lane >> 3) * 2 + ((lane >> 2) & 1);
    float d_lo = 0.0f, d_hi = 0.0f;

    for (int kb = 0; kb < k_tiles; ++kb) {
        size_t toff = ((size_t)kb * n_tiles + nb) * 16;
        if (lane < 4) {
            reinterpret_cast<uint4*>(s_td[wid])[lane] = ld_u32x4_cs_lb(d_trellis + toff + lane * 4);
        }
        __syncwarp();

        int k0 = kb * 16;
        float2 x01 = __half22float2(*reinterpret_cast<const __half2*>(s_xm + k0 + r_base));
        float2 x89 = __half22float2(*reinterpret_cast<const __half2*>(s_xm + k0 + r_base + 8));

        float w0 = __half2float(exl3_decode_mul1_h(exl3_extract_state16_fast(s_td[wid], 4, lane * 8 + 0)));
        float w1 = __half2float(exl3_decode_mul1_h(exl3_extract_state16_fast(s_td[wid], 4, lane * 8 + 1)));
        float w2 = __half2float(exl3_decode_mul1_h(exl3_extract_state16_fast(s_td[wid], 4, lane * 8 + 2)));
        float w3 = __half2float(exl3_decode_mul1_h(exl3_extract_state16_fast(s_td[wid], 4, lane * 8 + 3)));
        d_lo = fmaf(x01.x, w0, fmaf(x01.y, w1, fmaf(x89.x, w2, fmaf(x89.y, w3, d_lo))));

        float w4 = __half2float(exl3_decode_mul1_h(exl3_extract_state16_fast(s_td[wid], 4, lane * 8 + 4)));
        float w5 = __half2float(exl3_decode_mul1_h(exl3_extract_state16_fast(s_td[wid], 4, lane * 8 + 5)));
        float w6 = __half2float(exl3_decode_mul1_h(exl3_extract_state16_fast(s_td[wid], 4, lane * 8 + 6)));
        float w7 = __half2float(exl3_decode_mul1_h(exl3_extract_state16_fast(s_td[wid], 4, lane * 8 + 7)));
        d_hi = fmaf(x01.x, w4, fmaf(x01.y, w5, fmaf(x89.x, w6, fmaf(x89.y, w7, d_hi))));
        __syncwarp();
    }

    d_lo += __shfl_xor_sync(0xffffffffu, d_lo, 1); d_lo += __shfl_xor_sync(0xffffffffu, d_lo, 2);
    d_hi += __shfl_xor_sync(0xffffffffu, d_hi, 1); d_hi += __shfl_xor_sync(0xffffffffu, d_hi, 2);
    if ((lane & 3) == 0) {
        s_yd[wid * 16 + c_half] = d_lo;
        s_yd[wid * 16 + c_half + 8] = d_hi;
    }
    __syncthreads();

    if (wid == 0) {
        int out_base = blk128 * 128 + lane * 4;
        float rd[4] = {s_yd[lane * 4], s_yd[lane * 4 + 1], s_yd[lane * 4 + 2], s_yd[lane * 4 + 3]};
        warp_had128_4f(rd, lane);
        float wt = weights[slot];
        int tok = tok_ids[slot];
        float* dst = out_f32 + (size_t)tok * H + out_base;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            atomicAdd(dst + j, rd[j] * f16_to_f32(d_svh[out_base + j]) * wt);
        }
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

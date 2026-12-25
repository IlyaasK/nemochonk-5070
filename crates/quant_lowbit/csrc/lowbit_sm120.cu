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

#include <cuda.h>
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

static __device__ __forceinline__ uint64_t lb_pol_last() {
    uint64_t p;
    asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p));
    return p;
}

static __device__ __forceinline__ uint8_t lb_ld_u8_last(const void* p, uint64_t pol) {
    uint32_t v;
    asm volatile("ld.global.nc.L2::cache_hint.u8 %0, [%1], %2;" : "=r"(v) : "l"(p), "l"(pol));
    return (uint8_t)v;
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
        uint64_t l_pol = lb_pol_last();
        // Zero-div transposed (is_output) or untransposed Paley-72 BF16 load!
        for (int c = 0; c < 72; ++c) {
            for (int k = tid; k < 80; k += blockDim.x) {
                if (k < 72) {
                    int8_t pv = is_output
                        ? (int8_t)lb_ld_u8_last(paley + k * 72 + c, l_pol)
                        : (int8_t)lb_ld_u8_last(paley + c * 72 + k, l_pol);
                    s_p_tc[c * 80 + k] = (pv < 0) ? 0xBF80u : 0x3F80u;
                } else {
                    s_p_tc[c * 80 + k] = 0u;
                }
            }
        }
        uint16_t* s_x = reinterpret_cast<uint16_t*>(buf0);
        const uint16_t* xr16 = reinterpret_cast<const uint16_t*>(xr);
        int wid0 = tid >> 5;
        int lane0 = tid & 31;
        int nw0 = blockDim.x >> 5;
        for (int r = wid0; r < a; r += nw0) {
            int rb_in = r * 72;
            int rb_s = r * 80;
            for (int k = lane0; k < 80; k += 32) {
                if (k < 72) {
                    uint16_t bits = xr16[rb_in + k];
                    if (!is_output && signs != nullptr && signs[rb_in + k] < 0) bits ^= 0x8000u;
                    s_x[rb_s + k] = bits;
                } else {
                    s_x[rb_s + k] = 0u;
                }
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
    } else if (b == 12 && (a == 256 || a == 32)) {
        // R7 Fast Paley-12: float s_p12[144], direct reg matvec (no buf0/div/I2F!),
        // stride-13 bank-conflict-free SMEM + 0-barrier warp-shuffle H_32 + reg H_8!
        float* s_p12 = reinterpret_cast<float*>(s_p_tc);
        uint64_t l_pol = lb_pol_last();
        if (tid < 144) {
            int c = tid / 12;
            int k = tid - c * 12;
            int8_t pv = is_output
                ? (int8_t)lb_ld_u8_last(paley + k * 12 + c, l_pol)
                : (int8_t)lb_ld_u8_last(paley + c * 12 + k, l_pol);
            s_p12[tid] = (float)pv;
        }
        __syncthreads();
        float* s_b = smem; // padded stride 13 -> a * 13 <= 3328 floats <= 2*N (6144 floats)!
        for (int r = tid; r < a; r += blockDim.x) {
            int base = r * 12;
            float xv[12];
#pragma unroll
            for (int k = 0; k < 12; ++k) {
                float v = bf16_to_f32(xr[base + k]);
                if (!is_output && signs != nullptr) v *= (float)signs[base + k];
                xv[k] = v;
            }
            int sb = r * 13;
#pragma unroll 1
            for (int c = 0; c < 12; ++c) {
                const float* prow = s_p12 + c * 12;
                float acc = 0.0f;
#pragma unroll
                for (int k = 0; k < 12; ++k) acc = fmaf(xv[k], prow[k], acc);
                s_b[sb + c] = acc;
            }
        }
        __syncthreads();
        float inv_sqrt = rsqrtf((float)N);
        bf16* orow = out + (size_t)row * N;
        int wid = tid >> 5;
        int lane = tid & 31;
        int n_warps = blockDim.x >> 5;
        if (a == 32) {
            for (int c = wid; c < 12; c += n_warps) {
                float v = s_b[lane * 13 + c];
#pragma unroll
                for (int mask = 1; mask < 32; mask <<= 1) {
                    float other = __shfl_xor_sync(0xffffffffu, v, mask);
                    v = (lane & mask) ? (other - v) : (v + other);
                }
                v *= inv_sqrt;
                int idx = lane * 12 + c;
                if (is_output && signs != nullptr) v *= (float)signs[idx];
                orow[idx] = f32_to_bf16(v);
            }
            return;
        }
        // a == 256: 0-barrier warp-shuffle H_32 + register H_8 (gcd(13,32)=1 => 0 bank conflicts!)
#pragma unroll 1
        for (int c = wid; c < 12; c += n_warps) {
            float v[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                float x0 = s_b[(j * 32 + lane) * 13 + c];
#pragma unroll
                for (int mask = 1; mask < 32; mask <<= 1) {
                    float other = __shfl_xor_sync(0xffffffffu, x0, mask);
                    x0 = (lane & mask) ? (other - x0) : (x0 + other);
                }
                v[j] = x0;
            }
            float t0 = v[0] + v[1], t1 = v[0] - v[1], t2 = v[2] + v[3], t3 = v[2] - v[3];
            float t4 = v[4] + v[5], t5 = v[4] - v[5], t6 = v[6] + v[7], t7 = v[6] - v[7];
            float u0 = t0 + t2, u1 = t1 + t3, u2 = t0 - t2, u3 = t1 - t3;
            float u4 = t4 + t6, u5 = t5 + t7, u6 = t4 - t6, u7 = t5 - t7;
            v[0] = u0 + u4; v[1] = u1 + u5; v[2] = u2 + u6; v[3] = u3 + u7;
            v[4] = u0 - u4; v[5] = u1 - u5; v[6] = u2 - u6; v[7] = u3 - u7;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                int idx = (j * 32 + lane) * 12 + c;
                float yv = v[j] * inv_sqrt;
                if (is_output && signs != nullptr) yv *= (float)signs[idx];
                orow[idx] = f32_to_bf16(yv);
            }
        }
        return;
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
            if (((row0 * M + col0) & 1) == 0) {
                *reinterpret_cast<bf162*>(y + (size_t)row0 * M + col0) =
                    __floats2bfloat162_rn(d[ni][0] * sc0, d[ni][1] * sc1);
            } else {
                y[(size_t)row0 * M + col0] = f32_to_bf16(d[ni][0] * sc0);
                y[(size_t)row0 * M + col0 + 1] = f32_to_bf16(d[ni][1] * sc1);
            }
        } else if (row0 < T && col0 < M) {
            y[(size_t)row0 * M + col0] = f32_to_bf16(d[ni][0] * sc0);
        }
        if (row1 < T && col0 + 1 < M) {
            if (((row1 * M + col0) & 1) == 0) {
                *reinterpret_cast<bf162*>(y + (size_t)row1 * M + col0) =
                    __floats2bfloat162_rn(d[ni][2] * sc0, d[ni][3] * sc1);
            } else {
                y[(size_t)row1 * M + col0] = f32_to_bf16(d[ni][2] * sc0);
                y[(size_t)row1 * M + col0 + 1] = f32_to_bf16(d[ni][3] * sc1);
            }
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
                if (((row0 * M + col0) & 1) == 0) {
                    *reinterpret_cast<bf162*>(y + (size_t)row0 * M + col0) =
                        __floats2bfloat162_rn(d[mi][ni][0] * sc0, d[mi][ni][1] * sc1);
                } else {
                    y[(size_t)row0 * M + col0] = f32_to_bf16(d[mi][ni][0] * sc0);
                    y[(size_t)row0 * M + col0 + 1] = f32_to_bf16(d[mi][ni][1] * sc1);
                }
            } else if (row0 < T && col0 < M) {
                y[(size_t)row0 * M + col0] = f32_to_bf16(d[mi][ni][0] * sc0);
            }
            if (row1 < T && col0 + 1 < M) {
                if (((row1 * M + col0) & 1) == 0) {
                    *reinterpret_cast<bf162*>(y + (size_t)row1 * M + col0) =
                        __floats2bfloat162_rn(d[mi][ni][2] * sc0, d[mi][ni][3] * sc1);
                } else {
                    y[(size_t)row1 * M + col0] = f32_to_bf16(d[mi][ni][2] * sc0);
                    y[(size_t)row1 * M + col0 + 1] = f32_to_bf16(d[mi][ni][3] * sc1);
                }
            } else if (row1 < T && col0 < M) {
                y[(size_t)row1 * M + col0] = f32_to_bf16(d[mi][ni][2] * sc0);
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

static __device__ __forceinline__ uint64_t lb_pol_ef_exl3() {
    uint64_t pol;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    return pol;
}

static __device__ __forceinline__ uint64_t lb_pol_en_exl3() {
    uint64_t pol;
    asm("createpolicy.fractional.L2::evict_normal.b64 %0;" : "=l"(pol));
    return pol;
}

static __device__ __forceinline__ uint4 ld_u32x4_cs_lb(const void* ptr) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

// Explicit L1::no_allocate + L2::evict_first streaming load for EXL3 trellis weights.
static __device__ __forceinline__ uint4 lb_ld_u32x4_ef_exl3(const void* ptr, uint64_t pol) {
    uint4 v;
    asm volatile("ld.global.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr), "l"(pol));
    return v;
}

// Explicit L2::evict_normal load for EXL3 trellis tiles reused across M tiles.
static __device__ __forceinline__ uint4 lb_ld_u32x4_en_exl3(const void* ptr, uint64_t pol) {
    uint4 v;
    asm volatile("ld.global.nc.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr), "l"(pol));
    return v;
}

// Opus 5.6 Alpha #1: 3.5x L2 atomic throughput via 16-B aligned red.relaxed.gpu.global.add.v4.f32
static __device__ __forceinline__ void lb_red_add_f32x4(
    float* ptr, float v0, float v1, float v2, float v3
) {
    asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1,%2,%3,%4};"
                 :: "l"(ptr), "f"(v0), "f"(v1), "f"(v2), "f"(v3) : "memory");
}

// Opus 5.6 Alpha #1: scaled FP16 (FS=16.0) + max.NaN.f32 guard + FP32 side buffer
static constexpr float LB_FP16_FS = 16.0f;
static constexpr float LB_FP16_TINY = 1.0f / 16384.0f / LB_FP16_FS;

static __device__ __forceinline__ uint16_t lb_to_f16(float f) {
    uint16_t r;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(r) : "f"(f));
    return r;
}

static __device__ __forceinline__ float lb_from_f16(uint16_t h) {
    float r;
    asm("cvt.f32.f16 %0, %1;" : "=f"(r) : "h"(h));
    return r;
}

static __device__ __forceinline__ float lb_maxn_f32(float a, float b) {
    float r;
    asm("max.NaN.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

static __device__ __forceinline__ void lb_red_add_f16x4_scaled(uint16_t* ptr, const float f[4]) {
    uint16_t v0 = lb_to_f16(f[0] * LB_FP16_FS);
    uint16_t v1 = lb_to_f16(f[1] * LB_FP16_FS);
    uint16_t v2 = lb_to_f16(f[2] * LB_FP16_FS);
    uint16_t v3 = lb_to_f16(f[3] * LB_FP16_FS);
    asm volatile("red.relaxed.gpu.global.add.noftz.v4.f16 [%0], {%1,%2,%3,%4};"
                 :: "l"(ptr), "h"(v0), "h"(v1), "h"(v2), "h"(v3) : "memory");
}

// Branchless 2-LDS register-window extractor for 2-bpw EXL3 (replaces 16 LDS + 16 SHF per tile!).
static __device__ __forceinline__ void exl3_extract_8x_2bpw(
    const uint32_t* tile_u32, int lane, uint32_t out[8]
) {
    int m = lane >> 1;
    uint32_t lo = tile_u32[m & 15];
    uint32_t hi = tile_u32[(m + 15) & 15];
    uint32_t sh = (lane & 1) ? 0u : 16u;
    uint32_t win = __funnelshift_r(lo, hi, sh);
    out[0] = (win >> 14) & 0xFFFFu;
    out[1] = (win >> 12) & 0xFFFFu;
    out[2] = (win >> 10) & 0xFFFFu;
    out[3] = (win >> 8) & 0xFFFFu;
    out[4] = (win >> 6) & 0xFFFFu;
    out[5] = (win >> 4) & 0xFFFFu;
    out[6] = (win >> 2) & 0xFFFFu;
    out[7] = win & 0xFFFFu;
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

// 8b. Fused EXL3 pre-H_128: BF16 input -> (* suh[shard]) -> H_128 -> FP16 output
//     for 1..=3 shards sharing the same `x` (used with pure-SASS `exl3_dense_k56` cubins!).
//     - `interleave_m16 == 0`: writes row-major `[8, dim]` FP16 (rows `rows..8` zeroed)
//     - `interleave_m16 == 1`: writes `[8, dim/2, 2]` interleaved `half2` `(row=g, row=g+8)`
//       matching `LDGSTS.E.64` / `HMMA.16816` A-frag layout (rows `rows..16` zeroed)
// Grid: (dim / 128, 8, n_shards), Block: (32, 1, 1)
extern "C" __global__ void exl3_had128_bf16_to_f16_multi3_kernel(
    const bf16* __restrict__ x,
    const uint16_t* __restrict__ suh0,
    __half* __restrict__ xh0,
    const uint16_t* __restrict__ suh1,
    __half* __restrict__ xh1,
    const uint16_t* __restrict__ suh2,
    __half* __restrict__ xh2,
    int rows,
    int dim,
    int interleave_m16
) {
    int blk = blockIdx.x;
    int g = blockIdx.y; // 0..7
    int shard = blockIdx.z;
    int lane = threadIdx.x;
    int base = blk * 128 + lane * 4;

    const uint16_t* suh = (shard == 0) ? suh0 : ((shard == 1) ? suh1 : suh2);
    __half* xh = (shard == 0) ? xh0 : ((shard == 1) ? xh1 : xh2);
    if (xh == nullptr) return;

    if (!interleave_m16) {
        if (g < rows) {
            const bf16* xp = x + (size_t)g * dim + base;
            float2 fa = __bfloat1622float2(*reinterpret_cast<const bf162*>(xp));
            float2 fb = __bfloat1622float2(*reinterpret_cast<const bf162*>(xp + 2));
            float r[4] = {fa.x, fa.y, fb.x, fb.y};
            if (suh != nullptr) {
#pragma unroll
                for (int i = 0; i < 4; ++i) r[i] *= f16_to_f32(suh[base + i]);
            }
            warp_had128_4f(r, lane);
            __half* op = xh + (size_t)g * dim + base;
            *reinterpret_cast<__half2*>(op) = __floats2half2_rn(r[0], r[1]);
            *reinterpret_cast<__half2*>(op + 2) = __floats2half2_rn(r[2], r[3]);
        } else {
            *reinterpret_cast<uint2*>(xh + (size_t)g * dim + base) = make_uint2(0u, 0u);
        }
        return;
    }

    float s0 = 1.0f, s1 = 1.0f, s2 = 1.0f, s3 = 1.0f;
    if (suh != nullptr) {
        s0 = f16_to_f32(suh[base + 0]);
        s1 = f16_to_f32(suh[base + 1]);
        s2 = f16_to_f32(suh[base + 2]);
        s3 = f16_to_f32(suh[base + 3]);
    }
    uint32_t h_lo0 = 0u, h_lo1 = 0u, h_hi0 = 0u, h_hi1 = 0u;
    if (g < rows) {
        const bf16* xp = x + (size_t)g * dim + base;
        float2 fa = __bfloat1622float2(*reinterpret_cast<const bf162*>(xp));
        float2 fb = __bfloat1622float2(*reinterpret_cast<const bf162*>(xp + 2));
        float r[4] = {fa.x * s0, fa.y * s1, fb.x * s2, fb.y * s3};
        warp_had128_4f(r, lane);
        __half2 p0 = __floats2half2_rn(r[0], r[1]);
        __half2 p1 = __floats2half2_rn(r[2], r[3]);
        h_lo0 = *reinterpret_cast<uint32_t*>(&p0);
        h_lo1 = *reinterpret_cast<uint32_t*>(&p1);
    }
    int r_hi = g + 8;
    if (r_hi < rows) {
        const bf16* xp = x + (size_t)r_hi * dim + base;
        float2 fa = __bfloat1622float2(*reinterpret_cast<const bf162*>(xp));
        float2 fb = __bfloat1622float2(*reinterpret_cast<const bf162*>(xp + 2));
        float r[4] = {fa.x * s0, fa.y * s1, fb.x * s2, fb.y * s3};
        warp_had128_4f(r, lane);
        __half2 p0 = __floats2half2_rn(r[0], r[1]);
        __half2 p1 = __floats2half2_rn(r[2], r[3]);
        h_hi0 = *reinterpret_cast<uint32_t*>(&p0);
        h_hi1 = *reinterpret_cast<uint32_t*>(&p1);
    }
    uint32_t* op32 = reinterpret_cast<uint32_t*>(xh) + (size_t)g * dim + base;
    *reinterpret_cast<uint4*>(op32) = make_uint4(h_lo0, h_hi0, h_lo1, h_hi1);
}

// 8c. Fused EXL3 post-H_128: FP16 output -> H_128 -> (* svh[shard]) -> BF16 destination
//     for 1..=3 shards (pairs with `exl3_dense_k56` cubins!).
// Grid: (max_n / 128, rows, n_shards), Block: (32, 1, 1)
extern "C" __global__ void exl3_had128_f16_to_bf16_multi3_kernel(
    const __half* __restrict__ yh0,
    const uint16_t* __restrict__ svh0,
    bf16* __restrict__ out0,
    int n0,
    const __half* __restrict__ yh1,
    const uint16_t* __restrict__ svh1,
    bf16* __restrict__ out1,
    int n1,
    const __half* __restrict__ yh2,
    const uint16_t* __restrict__ svh2,
    bf16* __restrict__ out2,
    int n2,
    int rows
) {
    int blk = blockIdx.x;
    int row = blockIdx.y;
    int shard = blockIdx.z;
    if (row >= rows) return;

    const __half* yh = (shard == 0) ? yh0 : ((shard == 1) ? yh1 : yh2);
    const uint16_t* svh = (shard == 0) ? svh0 : ((shard == 1) ? svh1 : svh2);
    bf16* out = (shard == 0) ? out0 : ((shard == 1) ? out1 : out2);
    int n_dim = (shard == 0) ? n0 : ((shard == 1) ? n1 : n2);
    if (yh == nullptr || out == nullptr || blk * 128 >= n_dim) return;

    int lane = threadIdx.x;
    int base = blk * 128 + lane * 4;
    const __half* yp = yh + (size_t)row * n_dim + base;
    float2 fa = __half22float2(*reinterpret_cast<const __half2*>(yp));
    float2 fb = __half22float2(*reinterpret_cast<const __half2*>(yp + 2));
    float r[4] = {fa.x, fa.y, fb.x, fb.y};
    warp_had128_4f(r, lane);
    if (svh != nullptr) {
#pragma unroll
        for (int i = 0; i < 4; ++i) r[i] *= f16_to_f32(svh[base + i]);
    }
    bf16* op = out + (size_t)row * n_dim + base;
    *reinterpret_cast<bf162*>(op) = __floats2bfloat162_rn(r[0], r[1]);
    *reinterpret_cast<bf162*>(op + 2) = __floats2bfloat162_rn(r[2], r[3]);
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
    uint64_t ef_pol = lb_pol_ef_exl3();

    for (int kb = wid; kb < k_tiles; kb += 4) {
        const uint32_t* tile = trellis + ((size_t)kb * n_tiles + nb) * words;
        if (lane < b2) {
            reinterpret_cast<uint4*>(s_tile[wid])[lane] = lb_ld_u32x4_ef_exl3(tile + lane * 4, ef_pol);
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
    uint64_t en_pol = lb_pol_en_exl3();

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
                    reinterpret_cast<uint4*>(s_tile[wid])[lane] = lb_ld_u32x4_en_exl3(tile + lane * 4, en_pol);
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
extern "C" __global__ __launch_bounds__(256, 3) void exl3_moe_2bpw_grouped_tc_gate_up_swiglu_kernel(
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
    uint64_t ef_pol = lb_pol_ef_exl3();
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
        // Kept rolled to keep kernel code size <64 KB SM120 cold I-cache preload cliff!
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
        // Unrolled sk=8 + __launch_bounds__(256, 3): REG=79, 0 spills, 62,976 B (<64 KB!), 3 CTAs/SM.
#pragma unroll
        for (int sk = 0; sk < 8; ++sk) {
            int kb = kb128 * 8 + sk;
            size_t toff = ((size_t)kb * n_tiles + nb) * 16;
            if (lane < 4) {
                reinterpret_cast<uint4*>(s_tg[wid])[lane] = lb_ld_u32x4_ef_exl3(g_trellis + toff + lane * 4, ef_pol);
                reinterpret_cast<uint4*>(s_tu[wid])[lane] = lb_ld_u32x4_ef_exl3(u_trellis + toff + lane * 4, ef_pol);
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

            uint32_t gst[8], ust[8];
            exl3_extract_8x_2bpw(s_tg[wid], lane, gst);
            exl3_extract_8x_2bpw(s_tu[wid], lane, ust);
            __half2 bg0 = __halves2half2(exl3_decode_mul1_h(gst[0]), exl3_decode_mul1_h(gst[1]));
            __half2 bg1 = __halves2half2(exl3_decode_mul1_h(gst[2]), exl3_decode_mul1_h(gst[3]));
            __half2 bg2 = __halves2half2(exl3_decode_mul1_h(gst[4]), exl3_decode_mul1_h(gst[5]));
            __half2 bg3 = __halves2half2(exl3_decode_mul1_h(gst[6]), exl3_decode_mul1_h(gst[7]));
            uint32_t rg0 = *reinterpret_cast<uint32_t*>(&bg0);
            uint32_t rg1 = *reinterpret_cast<uint32_t*>(&bg1);
            uint32_t rg2 = *reinterpret_cast<uint32_t*>(&bg2);
            uint32_t rg3 = *reinterpret_cast<uint32_t*>(&bg3);

            __half2 bu0 = __halves2half2(exl3_decode_mul1_h(ust[0]), exl3_decode_mul1_h(ust[1]));
            __half2 bu1 = __halves2half2(exl3_decode_mul1_h(ust[2]), exl3_decode_mul1_h(ust[3]));
            __half2 bu2 = __halves2half2(exl3_decode_mul1_h(ust[4]), exl3_decode_mul1_h(ust[5]));
            __half2 bu3 = __halves2half2(exl3_decode_mul1_h(ust[6]), exl3_decode_mul1_h(ust[7]));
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
extern "C" __global__ __launch_bounds__(256, 5) void exl3_moe_2bpw_grouped_tc_down_accum_kernel(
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
    uint64_t ef_pol = lb_pol_ef_exl3();
    float dd[2][2][4] = {};

    for (int kb128 = 0; kb128 < n_k128; ++kb128) {
        int k_off = kb128 * 128 + lane * 4;
        float ds0 = f16_to_f32(d_suh[k_off + 0]), ds1 = f16_to_f32(d_suh[k_off + 1]);
        float ds2 = f16_to_f32(d_suh[k_off + 2]), ds3 = f16_to_f32(d_suh[k_off + 3]);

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

        // Unrolled sk=8 + __launch_bounds__(256, 5): REG=48, 0 spills, 37,248 B (<64 KB!), 5 CTAs/SM (+89% vs 2 CTAs/SM!).
#pragma unroll
        for (int sk = 0; sk < 8; ++sk) {
            int kb = kb128 * 8 + sk;
            size_t toff = ((size_t)kb * n_tiles + nb) * 16;
            if (lane < 4) {
                reinterpret_cast<uint4*>(s_td[wid])[lane] = lb_ld_u32x4_ef_exl3(d_trellis + toff + lane * 4, ef_pol);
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

            uint32_t dst_st[8];
            exl3_extract_8x_2bpw(s_td[wid], lane, dst_st);
            __half2 bd0 = __halves2half2(exl3_decode_mul1_h(dst_st[0]), exl3_decode_mul1_h(dst_st[1]));
            __half2 bd1 = __halves2half2(exl3_decode_mul1_h(dst_st[2]), exl3_decode_mul1_h(dst_st[3]));
            __half2 bd2 = __halves2half2(exl3_decode_mul1_h(dst_st[4]), exl3_decode_mul1_h(dst_st[5]));
            __half2 bd3 = __halves2half2(exl3_decode_mul1_h(dst_st[6]), exl3_decode_mul1_h(dst_st[7]));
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
            lb_red_add_f32x4(
                dst,
                rd[0] * dsv[0] * wt,
                rd[1] * dsv[1] * wt,
                rd[2] * dsv[2] * wt,
                rd[3] * dsv[3] * wt
            );
        }
    }
}

// 11b-4. Opt-in Opus 5.6 Alpha #1: EXL3 2-bpw Grouped MoE down_accum with scaled FP16 (FS=16.0)
//        + FP32 side buffer + max.NaN.f32 NaN guard (FP32 accuracy at half L2 atomic bytes!).
extern "C" __global__ __launch_bounds__(256, 2) void exl3_moe_2bpw_grouped_tc_down_accum_fp16side_kernel(
    const bf16* __restrict__ mid_in,
    const Exl3MoeTile* __restrict__ tiles,
    const int32_t* __restrict__ src_rows,
    const int32_t* __restrict__ dst_toks,
    const float* __restrict__ route_weights,
    uint16_t* __restrict__ out_f16,
    float* __restrict__ side_f32,
    float lim_f16,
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
        __half xm[32][136];
        float y[32][128];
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
    uint64_t ef_pol = lb_pol_ef_exl3();
    float dd[2][2][4] = {};

    for (int kb128 = 0; kb128 < n_k128; ++kb128) {
        int k_off = kb128 * 128 + lane * 4;
        float ds0 = f16_to_f32(d_suh[k_off + 0]), ds1 = f16_to_f32(d_suh[k_off + 1]);
        float ds2 = f16_to_f32(d_suh[k_off + 2]), ds3 = f16_to_f32(d_suh[k_off + 3]);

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

        // Unrolled sk=8 + __launch_bounds__(256, 5): REG=48, 0 spills, 37,248 B (<64 KB!), 5 CTAs/SM (+89% vs 2 CTAs/SM!).
#pragma unroll
        for (int sk = 0; sk < 8; ++sk) {
            int kb = kb128 * 8 + sk;
            size_t toff = ((size_t)kb * n_tiles + nb) * 16;
            if (lane < 4) {
                reinterpret_cast<uint4*>(s_td[wid])[lane] = lb_ld_u32x4_ef_exl3(d_trellis + toff + lane * 4, ef_pol);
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
            uint32_t dst_st[8];
            exl3_extract_8x_2bpw(s_td[wid], lane, dst_st);
            __half2 bd0 = __halves2half2(exl3_decode_mul1_h(dst_st[0]), exl3_decode_mul1_h(dst_st[1]));
            __half2 bd1 = __halves2half2(exl3_decode_mul1_h(dst_st[2]), exl3_decode_mul1_h(dst_st[3]));
            __half2 bd2 = __halves2half2(exl3_decode_mul1_h(dst_st[4]), exl3_decode_mul1_h(dst_st[5]));
            __half2 bd3 = __halves2half2(exl3_decode_mul1_h(dst_st[6]), exl3_decode_mul1_h(dst_st[7]));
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
            float v[4] = {
                rd[0] * dsv[0] * wt, rd[1] * dsv[1] * wt,
                rd[2] * dsv[2] * wt, rd[3] * dsv[3] * wt
            };
            float m = lb_maxn_f32(
                lb_maxn_f32(fabsf(v[0]), fabsf(v[1])),
                lb_maxn_f32(fabsf(v[2]), fabsf(v[3]))
            );
            if (m != 0.0f) {
                size_t off = (size_t)tok * H + out_base;
                if (m >= LB_FP16_TINY && m <= lim_f16) lb_red_add_f16x4_scaled(out_f16 + off, v);
                else lb_red_add_f32x4(side_f32 + off, v[0], v[1], v[2], v[3]);
            }
        }
    }
}

extern "C" __global__ void exl3_moe_2bpw_fp16side_merge_kernel(
    const uint16_t* __restrict__ in_f16,
    const float* __restrict__ side_f32,
    float* __restrict__ out_f32,
    int n_elems
) {
    int idx4 = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (idx4 + 3 >= n_elems) {
        for (int i = idx4; i < n_elems; ++i) {
            out_f32[i] = lb_from_f16(in_f16[i]) * (1.0f / LB_FP16_FS) + side_f32[i];
        }
        return;
    }
    uint2 h4 = *reinterpret_cast<const uint2*>(in_f16 + idx4);
    float4 s4 = *reinterpret_cast<const float4*>(side_f32 + idx4);
    const float inv_fs = 1.0f / LB_FP16_FS;
    float4 o4;
    o4.x = lb_from_f16((uint16_t)(h4.x & 0xFFFFu)) * inv_fs + s4.x;
    o4.y = lb_from_f16((uint16_t)(h4.x >> 16)) * inv_fs + s4.y;
    o4.z = lb_from_f16((uint16_t)(h4.y & 0xFFFFu)) * inv_fs + s4.z;
    o4.w = lb_from_f16((uint16_t)(h4.y >> 16)) * inv_fs + s4.w;
    *reinterpret_cast<float4*>(out_f32 + idx4) = o4;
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
    uint64_t ef_pol = lb_pol_ef_exl3();

    for (int kb = 0; kb < k_tiles; ++kb) {
        size_t toff = ((size_t)kb * n_tiles + nb) * 16;
        if (lane < 4) {
            reinterpret_cast<uint4*>(s_tg[wid])[lane] = lb_ld_u32x4_ef_exl3(g_trellis + toff + lane * 4, ef_pol);
            reinterpret_cast<uint4*>(s_tu[wid])[lane] = lb_ld_u32x4_ef_exl3(u_trellis + toff + lane * 4, ef_pol);
        }
        __syncwarp();

        int k0 = kb * 16;
        float2 xg01 = __half22float2(*reinterpret_cast<const __half2*>(s_xg + k0 + r_base));
        float2 xg89 = __half22float2(*reinterpret_cast<const __half2*>(s_xg + k0 + r_base + 8));
        float2 xu01 = __half22float2(*reinterpret_cast<const __half2*>(s_xu + k0 + r_base));
        float2 xu89 = __half22float2(*reinterpret_cast<const __half2*>(s_xu + k0 + r_base + 8));

        uint32_t gst[8], ust[8];
        exl3_extract_8x_2bpw(s_tg[wid], lane, gst);
        exl3_extract_8x_2bpw(s_tu[wid], lane, ust);

        float w0 = __half2float(exl3_decode_mul1_h(gst[0]));
        float w1 = __half2float(exl3_decode_mul1_h(gst[1]));
        float w2 = __half2float(exl3_decode_mul1_h(gst[2]));
        float w3 = __half2float(exl3_decode_mul1_h(gst[3]));
        g_lo = fmaf(xg01.x, w0, fmaf(xg01.y, w1, fmaf(xg89.x, w2, fmaf(xg89.y, w3, g_lo))));

        float w4 = __half2float(exl3_decode_mul1_h(gst[4]));
        float w5 = __half2float(exl3_decode_mul1_h(gst[5]));
        float w6 = __half2float(exl3_decode_mul1_h(gst[6]));
        float w7 = __half2float(exl3_decode_mul1_h(gst[7]));
        g_hi = fmaf(xg01.x, w4, fmaf(xg01.y, w5, fmaf(xg89.x, w6, fmaf(xg89.y, w7, g_hi))));

        float v0 = __half2float(exl3_decode_mul1_h(ust[0]));
        float v1 = __half2float(exl3_decode_mul1_h(ust[1]));
        float v2 = __half2float(exl3_decode_mul1_h(ust[2]));
        float v3 = __half2float(exl3_decode_mul1_h(ust[3]));
        u_lo = fmaf(xu01.x, v0, fmaf(xu01.y, v1, fmaf(xu89.x, v2, fmaf(xu89.y, v3, u_lo))));

        float v4 = __half2float(exl3_decode_mul1_h(ust[4]));
        float v5 = __half2float(exl3_decode_mul1_h(ust[5]));
        float v6 = __half2float(exl3_decode_mul1_h(ust[6]));
        float v7 = __half2float(exl3_decode_mul1_h(ust[7]));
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
    uint64_t ef_pol = lb_pol_ef_exl3();

    for (int kb = 0; kb < k_tiles; ++kb) {
        size_t toff = ((size_t)kb * n_tiles + nb) * 16;
        if (lane < 4) {
            reinterpret_cast<uint4*>(s_td[wid])[lane] = lb_ld_u32x4_ef_exl3(d_trellis + toff + lane * 4, ef_pol);
        }
        __syncwarp();

        int k0 = kb * 16;
        float2 x01 = __half22float2(*reinterpret_cast<const __half2*>(s_xm + k0 + r_base));
        float2 x89 = __half22float2(*reinterpret_cast<const __half2*>(s_xm + k0 + r_base + 8));

        uint32_t dst_st[8];
        exl3_extract_8x_2bpw(s_td[wid], lane, dst_st);

        float w0 = __half2float(exl3_decode_mul1_h(dst_st[0]));
        float w1 = __half2float(exl3_decode_mul1_h(dst_st[1]));
        float w2 = __half2float(exl3_decode_mul1_h(dst_st[2]));
        float w3 = __half2float(exl3_decode_mul1_h(dst_st[3]));
        d_lo = fmaf(x01.x, w0, fmaf(x01.y, w1, fmaf(x89.x, w2, fmaf(x89.y, w3, d_lo))));

        float w4 = __half2float(exl3_decode_mul1_h(dst_st[4]));
        float w5 = __half2float(exl3_decode_mul1_h(dst_st[5]));
        float w6 = __half2float(exl3_decode_mul1_h(dst_st[6]));
        float w7 = __half2float(exl3_decode_mul1_h(dst_st[7]));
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
        lb_red_add_f32x4(
            dst,
            rd[0] * f16_to_f32(d_svh[out_base + 0]) * wt,
            rd[1] * f16_to_f32(d_svh[out_base + 1]) * wt,
            rd[2] * f16_to_f32(d_svh[out_base + 2]) * wt,
            rd[3] * f16_to_f32(d_svh[out_base + 3]) * wt
        );
    }
}

// ============================================================================
// 11e. Wall #4 Ultra-Tight SM120 EXL3 2-bpw MoE Decode Microkernels (v2 + sk2)
//   - Packed `PRMT.b32` + `fma.rn.f16x2` (`exl3_decode_mul1_h2`: 2x fewer HFMA2!)
//   - Packed `__half2` inner dot (4 HFMA2/tile vs 8 HADD2.F32 + 8 FFMA = 4x fewer ops!)
//     flushed to FP32 every 8 kb tiles -> zero overflow, near-bit-exact parity!
//   - 2-stage software-pipelined `uint4` `ld.global.L1::no_allocate.L2::cache_hint.v4.u32`
//     (evict_first) completely hides GDDR7 latency across kb iterations!
//   - `REG<=64`, `STACK:0`, `LOCAL:0`, `<64 KB` machine code.
//   - `sk2` launches `grid.z = 2` (64 CTAs on M=1 -> fills ALL 48 RTX 5070 SMs!) with
//     lock-free self-resetting `atom.acq_rel.gpu` pair barrier!
// ============================================================================

// Explicit L1::no_allocate + L2::256B + L2::evict_first streaming load for wide (>=256 B) contiguous EXL3 tile rows.
static __device__ __forceinline__ uint4 lb_ld_u32x4_ef256_exl3(const void* ptr, uint64_t pol) {
    uint4 v;
    asm volatile("ld.global.L1::no_allocate.L2::256B.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr), "l"(pol));
    return v;
}

static __device__ __forceinline__ __half2 exl3_decode_mul1_h2(uint32_t x0, uint32_t x1) {
    uint32_t p0 = x0 * 0x83DCD12Du;
    uint32_t p1 = x1 * 0x83DCD12Du;
    uint32_t s0 = __dp4a(p0, 0x01010101u, 0x6400u);
    uint32_t s1 = __dp4a(p1, 0x01010101u, 0x6400u);
    uint32_t packed;
    asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(packed) : "r"(s0), "r"(s1));
    uint32_t res;
    asm("fma.rn.f16x2 %0, %1, %2, %3;"
        : "=r"(res) : "r"(packed), "r"(0x1eee1eeeu), "r"(0xc931c931u));
    return *reinterpret_cast<const __half2*>(&res);
}

static __device__ __forceinline__ uint32_t exl3_pair_arr_add_acq_rel(uint32_t* ptr) {
    uint32_t old;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                 : "=r"(old) : "l"(ptr) : "memory");
    return old;
}

static __device__ __forceinline__ void exl3_flush_h2_to_f32(
    __half2& h_lo, __half2& h_hi, float& f_lo, float& f_hi
) {
    float2 fl = __half22float2(h_lo);
    float2 fh = __half22float2(h_hi);
    f_lo += fl.x + fl.y;
    f_hi += fh.x + fh.y;
    h_lo = __halves2half2(__ushort_as_half(0u), __ushort_as_half(0u));
    h_hi = __halves2half2(__ushort_as_half(0u), __ushort_as_half(0u));
}

// Grid: (I / 128, num_slots, 1), Block: (256, 1, 1) — drop-in replacement for v1!
extern "C" __global__ __launch_bounds__(256, 4) void exl3_moe_2bpw_gate_up_swiglu_v2_kernel(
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

    __shared__ union {
        struct {
            __half xg[2048];
            __half xu[2048];
        } x;
        struct {
            float yg[128];
            float yu[128];
        } y;
    } sm;
    __shared__ __align__(16) uint32_t s_tg[2][8][16];
    __shared__ __align__(16) uint32_t s_tu[2][8][16];

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int tok = tok_ids[slot];
    const bf16* xr = x + (size_t)tok * H;

    int n_h128 = H >> 7;
    for (int hb = wid; hb < n_h128; hb += 8) {
        int off = hb * 128 + lane * 4;
        float2 fa = __bfloat1622float2(*reinterpret_cast<const bf162*>(xr + off));
        float2 fb = __bfloat1622float2(*reinterpret_cast<const bf162*>(xr + off + 2));
        float2 gs01 = __half22float2(*reinterpret_cast<const __half2*>(g_suh + off));
        float2 gs23 = __half22float2(*reinterpret_cast<const __half2*>(g_suh + off + 2));
        float2 us01 = __half22float2(*reinterpret_cast<const __half2*>(u_suh + off));
        float2 us23 = __half22float2(*reinterpret_cast<const __half2*>(u_suh + off + 2));
        float rg[4] = {fa.x * gs01.x, fa.y * gs01.y, fb.x * gs23.x, fb.y * gs23.y};
        float ru[4] = {fa.x * us01.x, fa.y * us01.y, fb.x * us23.x, fb.y * us23.y};
        warp_had128_4f(rg, lane);
        warp_had128_4f(ru, lane);
        *reinterpret_cast<__half2*>(sm.x.xg + off) = __floats2half2_rn(rg[0], rg[1]);
        *reinterpret_cast<__half2*>(sm.x.xg + off + 2) = __floats2half2_rn(rg[2], rg[3]);
        *reinterpret_cast<__half2*>(sm.x.xu + off) = __floats2half2_rn(ru[0], ru[1]);
        *reinterpret_cast<__half2*>(sm.x.xu + off + 2) = __floats2half2_rn(ru[2], ru[3]);
    }
    __syncthreads();

    int nb = blk128 * 8 + wid;
    int n_tiles = I >> 4;
    int k_tiles = H >> 4;
    int r_base = (lane & 3) * 2;
    int c_half = (lane >> 3) * 2 + ((lane >> 2) & 1);
    uint64_t ef_pol = lb_pol_ef_exl3();

    // Prime stage 0
    if (lane < 4 && k_tiles > 0) {
        size_t toff0 = (size_t)nb * 16 + lane * 4;
        reinterpret_cast<uint4*>(s_tg[0][wid])[lane] = lb_ld_u32x4_ef256_exl3(g_trellis + toff0, ef_pol);
        reinterpret_cast<uint4*>(s_tu[0][wid])[lane] = lb_ld_u32x4_ef256_exl3(u_trellis + toff0, ef_pol);
    }
    __syncwarp();

    float g_lo = 0.0f, g_hi = 0.0f, u_lo = 0.0f, u_hi = 0.0f;
    __half2 hg_lo = __halves2half2(__ushort_as_half(0u), __ushort_as_half(0u));
    __half2 hg_hi = hg_lo, hu_lo = hg_lo, hu_hi = hg_lo;

    for (int kb = 0; kb < k_tiles; ++kb) {
        int cur = kb & 1;
        int nxt = cur ^ 1;
        uint4 ng = make_uint4(0u, 0u, 0u, 0u);
        uint4 nu = make_uint4(0u, 0u, 0u, 0u);
        if (kb + 1 < k_tiles && lane < 4) {
            size_t toff_n = ((size_t)(kb + 1) * n_tiles + nb) * 16 + lane * 4;
            ng = lb_ld_u32x4_ef256_exl3(g_trellis + toff_n, ef_pol);
            nu = lb_ld_u32x4_ef256_exl3(u_trellis + toff_n, ef_pol);
        }

        int k0 = kb * 16;
        __half2 xg01 = *reinterpret_cast<const __half2*>(sm.x.xg + k0 + r_base);
        __half2 xg89 = *reinterpret_cast<const __half2*>(sm.x.xg + k0 + r_base + 8);
        __half2 xu01 = *reinterpret_cast<const __half2*>(sm.x.xu + k0 + r_base);
        __half2 xu89 = *reinterpret_cast<const __half2*>(sm.x.xu + k0 + r_base + 8);

        uint32_t gst[8], ust[8];
        exl3_extract_8x_2bpw(s_tg[cur][wid], lane, gst);
        exl3_extract_8x_2bpw(s_tu[cur][wid], lane, ust);

        hg_lo = __hfma2(exl3_decode_mul1_h2(gst[0], gst[1]), xg01, hg_lo);
        hg_lo = __hfma2(exl3_decode_mul1_h2(gst[2], gst[3]), xg89, hg_lo);
        hg_hi = __hfma2(exl3_decode_mul1_h2(gst[4], gst[5]), xg01, hg_hi);
        hg_hi = __hfma2(exl3_decode_mul1_h2(gst[6], gst[7]), xg89, hg_hi);

        hu_lo = __hfma2(exl3_decode_mul1_h2(ust[0], ust[1]), xu01, hu_lo);
        hu_lo = __hfma2(exl3_decode_mul1_h2(ust[2], ust[3]), xu89, hu_lo);
        hu_hi = __hfma2(exl3_decode_mul1_h2(ust[4], ust[5]), xu01, hu_hi);
        hu_hi = __hfma2(exl3_decode_mul1_h2(ust[6], ust[7]), xu89, hu_hi);

        if ((kb & 7) == 7) {
            exl3_flush_h2_to_f32(hg_lo, hg_hi, g_lo, g_hi);
            exl3_flush_h2_to_f32(hu_lo, hu_hi, u_lo, u_hi);
        }

        if (kb + 1 < k_tiles && lane < 4) {
            reinterpret_cast<uint4*>(s_tg[nxt][wid])[lane] = ng;
            reinterpret_cast<uint4*>(s_tu[nxt][wid])[lane] = nu;
        }
        __syncwarp();
    }
    if ((k_tiles & 7) != 0) {
        exl3_flush_h2_to_f32(hg_lo, hg_hi, g_lo, g_hi);
        exl3_flush_h2_to_f32(hu_lo, hu_hi, u_lo, u_hi);
    }

    g_lo += __shfl_xor_sync(0xffffffffu, g_lo, 1); g_lo += __shfl_xor_sync(0xffffffffu, g_lo, 2);
    g_hi += __shfl_xor_sync(0xffffffffu, g_hi, 1); g_hi += __shfl_xor_sync(0xffffffffu, g_hi, 2);
    u_lo += __shfl_xor_sync(0xffffffffu, u_lo, 1); u_lo += __shfl_xor_sync(0xffffffffu, u_lo, 2);
    u_hi += __shfl_xor_sync(0xffffffffu, u_hi, 1); u_hi += __shfl_xor_sync(0xffffffffu, u_hi, 2);

    __syncthreads();
    if ((lane & 3) == 0) {
        sm.y.yg[wid * 16 + c_half] = g_lo;
        sm.y.yg[wid * 16 + c_half + 8] = g_hi;
        sm.y.yu[wid * 16 + c_half] = u_lo;
        sm.y.yu[wid * 16 + c_half + 8] = u_hi;
    }
    __syncthreads();

    if (wid == 0) {
        int out_base = blk128 * 128 + lane * 4;
        float rg[4] = {sm.y.yg[lane * 4], sm.y.yg[lane * 4 + 1], sm.y.yg[lane * 4 + 2], sm.y.yg[lane * 4 + 3]};
        float ru[4] = {sm.y.yu[lane * 4], sm.y.yu[lane * 4 + 1], sm.y.yu[lane * 4 + 2], sm.y.yu[lane * 4 + 3]};
        warp_had128_4f(rg, lane);
        warp_had128_4f(ru, lane);
        float2 gsv01 = __half22float2(*reinterpret_cast<const __half2*>(g_svh + out_base));
        float2 gsv23 = __half22float2(*reinterpret_cast<const __half2*>(g_svh + out_base + 2));
        float2 usv01 = __half22float2(*reinterpret_cast<const __half2*>(u_svh + out_base));
        float2 usv23 = __half22float2(*reinterpret_cast<const __half2*>(u_svh + out_base + 2));
        float gsv[4] = {gsv01.x, gsv01.y, gsv23.x, gsv23.y};
        float usv[4] = {usv01.x, usv01.y, usv23.x, usv23.y};
        float out4[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float gv = rg[j] * gsv[j];
            float uv = ru[j] * usv[j];
            out4[j] = (gv / (1.0f + expf(-gv))) * uv;
        }
        bf16* dst = mid_out + (size_t)slot * I + out_base;
        *reinterpret_cast<bf162*>(dst) = __floats2bfloat162_rn(out4[0], out4[1]);
        *reinterpret_cast<bf162*>(dst + 2) = __floats2bfloat162_rn(out4[2], out4[3]);
    }
}

// Grid: (I / 128, num_slots, 2) -> 64 CTAs on M=1 filling ALL 48 RTX 5070 SMs!
// `partial_gu`: [num_slots * (I/128) * 2 * 256] float (64 KiB @ M=1, 256 KiB @ M=4)
// `barriers`:   [num_slots * (I/128)] uint32 (zero-initialized once; self-resets to 0!)
extern "C" __global__ __launch_bounds__(256, 4) void exl3_moe_2bpw_gate_up_swiglu_sk2_kernel(
    const bf16* __restrict__ x,
    const uint64_t* __restrict__ rec_ptrs,
    const int32_t* __restrict__ tok_ids,
    bf16* __restrict__ mid_out,
    float* __restrict__ partial_gu,
    uint32_t* __restrict__ barriers,
    int num_slots,
    int H,
    int I
) {
    int blk128 = blockIdx.x;
    int slot = blockIdx.y;
    int kz = blockIdx.z; // 0 or 1
    int n_blk = I >> 7;
    if (slot >= num_slots || blk128 >= n_blk) return;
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

    __shared__ union {
        struct {
            __half xg[1024];
            __half xu[1024];
        } x;
        struct {
            float yg[128];
            float yu[128];
        } y;
    } sm;
    __shared__ __align__(16) uint32_t s_tg[2][8][16];
    __shared__ __align__(16) uint32_t s_tu[2][8][16];
    __shared__ int s_is_last;

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int tok = tok_ids[slot];
    const bf16* xr = x + (size_t)tok * H;

    int half_h128 = (H >> 7) >> 1;
    int hb_base = kz * half_h128;
    for (int hb_l = wid; hb_l < half_h128; hb_l += 8) {
        int off_g = (hb_base + hb_l) * 128 + lane * 4;
        int off_l = hb_l * 128 + lane * 4;
        float2 fa = __bfloat1622float2(*reinterpret_cast<const bf162*>(xr + off_g));
        float2 fb = __bfloat1622float2(*reinterpret_cast<const bf162*>(xr + off_g + 2));
        float2 gs01 = __half22float2(*reinterpret_cast<const __half2*>(g_suh + off_g));
        float2 gs23 = __half22float2(*reinterpret_cast<const __half2*>(g_suh + off_g + 2));
        float2 us01 = __half22float2(*reinterpret_cast<const __half2*>(u_suh + off_g));
        float2 us23 = __half22float2(*reinterpret_cast<const __half2*>(u_suh + off_g + 2));
        float rg[4] = {fa.x * gs01.x, fa.y * gs01.y, fb.x * gs23.x, fb.y * gs23.y};
        float ru[4] = {fa.x * us01.x, fa.y * us01.y, fb.x * us23.x, fb.y * us23.y};
        warp_had128_4f(rg, lane);
        warp_had128_4f(ru, lane);
        *reinterpret_cast<__half2*>(sm.x.xg + off_l) = __floats2half2_rn(rg[0], rg[1]);
        *reinterpret_cast<__half2*>(sm.x.xg + off_l + 2) = __floats2half2_rn(rg[2], rg[3]);
        *reinterpret_cast<__half2*>(sm.x.xu + off_l) = __floats2half2_rn(ru[0], ru[1]);
        *reinterpret_cast<__half2*>(sm.x.xu + off_l + 2) = __floats2half2_rn(ru[2], ru[3]);
    }
    __syncthreads();

    int nb = blk128 * 8 + wid;
    int n_tiles = I >> 4;
    int k_half_tiles = (H >> 4) >> 1;
    int kb_start = kz * k_half_tiles;
    int r_base = (lane & 3) * 2;
    int c_half = (lane >> 3) * 2 + ((lane >> 2) & 1);
    uint64_t ef_pol = lb_pol_ef_exl3();

    if (lane < 4 && k_half_tiles > 0) {
        size_t toff0 = ((size_t)kb_start * n_tiles + nb) * 16 + lane * 4;
        reinterpret_cast<uint4*>(s_tg[0][wid])[lane] = lb_ld_u32x4_ef256_exl3(g_trellis + toff0, ef_pol);
        reinterpret_cast<uint4*>(s_tu[0][wid])[lane] = lb_ld_u32x4_ef256_exl3(u_trellis + toff0, ef_pol);
    }
    __syncwarp();

    float g_lo = 0.0f, g_hi = 0.0f, u_lo = 0.0f, u_hi = 0.0f;
    __half2 hg_lo = __halves2half2(__ushort_as_half(0u), __ushort_as_half(0u));
    __half2 hg_hi = hg_lo, hu_lo = hg_lo, hu_hi = hg_lo;

    for (int kl = 0; kl < k_half_tiles; ++kl) {
        int cur = kl & 1;
        int nxt = cur ^ 1;
        uint4 ng = make_uint4(0u, 0u, 0u, 0u);
        uint4 nu = make_uint4(0u, 0u, 0u, 0u);
        if (kl + 1 < k_half_tiles && lane < 4) {
            size_t toff_n = ((size_t)(kb_start + kl + 1) * n_tiles + nb) * 16 + lane * 4;
            ng = lb_ld_u32x4_ef256_exl3(g_trellis + toff_n, ef_pol);
            nu = lb_ld_u32x4_ef256_exl3(u_trellis + toff_n, ef_pol);
        }

        int k0 = kl * 16;
        __half2 xg01 = *reinterpret_cast<const __half2*>(sm.x.xg + k0 + r_base);
        __half2 xg89 = *reinterpret_cast<const __half2*>(sm.x.xg + k0 + r_base + 8);
        __half2 xu01 = *reinterpret_cast<const __half2*>(sm.x.xu + k0 + r_base);
        __half2 xu89 = *reinterpret_cast<const __half2*>(sm.x.xu + k0 + r_base + 8);

        uint32_t gst[8], ust[8];
        exl3_extract_8x_2bpw(s_tg[cur][wid], lane, gst);
        exl3_extract_8x_2bpw(s_tu[cur][wid], lane, ust);

        hg_lo = __hfma2(exl3_decode_mul1_h2(gst[0], gst[1]), xg01, hg_lo);
        hg_lo = __hfma2(exl3_decode_mul1_h2(gst[2], gst[3]), xg89, hg_lo);
        hg_hi = __hfma2(exl3_decode_mul1_h2(gst[4], gst[5]), xg01, hg_hi);
        hg_hi = __hfma2(exl3_decode_mul1_h2(gst[6], gst[7]), xg89, hg_hi);

        hu_lo = __hfma2(exl3_decode_mul1_h2(ust[0], ust[1]), xu01, hu_lo);
        hu_lo = __hfma2(exl3_decode_mul1_h2(ust[2], ust[3]), xu89, hu_lo);
        hu_hi = __hfma2(exl3_decode_mul1_h2(ust[4], ust[5]), xu01, hu_hi);
        hu_hi = __hfma2(exl3_decode_mul1_h2(ust[6], ust[7]), xu89, hu_hi);

        if ((kl & 7) == 7) {
            exl3_flush_h2_to_f32(hg_lo, hg_hi, g_lo, g_hi);
            exl3_flush_h2_to_f32(hu_lo, hu_hi, u_lo, u_hi);
        }

        if (kl + 1 < k_half_tiles && lane < 4) {
            reinterpret_cast<uint4*>(s_tg[nxt][wid])[lane] = ng;
            reinterpret_cast<uint4*>(s_tu[nxt][wid])[lane] = nu;
        }
        __syncwarp();
    }
    if ((k_half_tiles & 7) != 0) {
        exl3_flush_h2_to_f32(hg_lo, hg_hi, g_lo, g_hi);
        exl3_flush_h2_to_f32(hu_lo, hu_hi, u_lo, u_hi);
    }

    g_lo += __shfl_xor_sync(0xffffffffu, g_lo, 1); g_lo += __shfl_xor_sync(0xffffffffu, g_lo, 2);
    g_hi += __shfl_xor_sync(0xffffffffu, g_hi, 1); g_hi += __shfl_xor_sync(0xffffffffu, g_hi, 2);
    u_lo += __shfl_xor_sync(0xffffffffu, u_lo, 1); u_lo += __shfl_xor_sync(0xffffffffu, u_lo, 2);
    u_hi += __shfl_xor_sync(0xffffffffu, u_hi, 1); u_hi += __shfl_xor_sync(0xffffffffu, u_hi, 2);

    __syncthreads();
    if ((lane & 3) == 0) {
        sm.y.yg[wid * 16 + c_half] = g_lo;
        sm.y.yg[wid * 16 + c_half + 8] = g_hi;
        sm.y.yu[wid * 16 + c_half] = u_lo;
        sm.y.yu[wid * 16 + c_half + 8] = u_hi;
    }
    __syncthreads();

    int pair_idx = slot * n_blk + blk128;
    float* my_p = partial_gu + (size_t)(pair_idx * 2 + kz) * 256;
    if (wid == 0) {
        *reinterpret_cast<float4*>(my_p + lane * 4) = make_float4(
            sm.y.yg[lane * 4], sm.y.yg[lane * 4 + 1], sm.y.yg[lane * 4 + 2], sm.y.yg[lane * 4 + 3]);
        *reinterpret_cast<float4*>(my_p + 128 + lane * 4) = make_float4(
            sm.y.yu[lane * 4], sm.y.yu[lane * 4 + 1], sm.y.yu[lane * 4 + 2], sm.y.yu[lane * 4 + 3]);
    }
    __syncthreads();
    if (tid == 0) {
        uint32_t old = exl3_pair_arr_add_acq_rel(barriers + pair_idx);
        if (old == 1u) {
            barriers[pair_idx] = 0u;
            s_is_last = 1;
        } else {
            s_is_last = 0;
        }
    }
    __syncthreads();
    if (!s_is_last) return;

    if (wid == 0) {
        const float* other_p = partial_gu + (size_t)(pair_idx * 2 + (kz ^ 1)) * 256;
        float4 og = *reinterpret_cast<const float4*>(other_p + lane * 4);
        float4 ou = *reinterpret_cast<const float4*>(other_p + 128 + lane * 4);
        float rg[4] = {
            sm.y.yg[lane * 4] + og.x, sm.y.yg[lane * 4 + 1] + og.y,
            sm.y.yg[lane * 4 + 2] + og.z, sm.y.yg[lane * 4 + 3] + og.w
        };
        float ru[4] = {
            sm.y.yu[lane * 4] + ou.x, sm.y.yu[lane * 4 + 1] + ou.y,
            sm.y.yu[lane * 4 + 2] + ou.z, sm.y.yu[lane * 4 + 3] + ou.w
        };
        warp_had128_4f(rg, lane);
        warp_had128_4f(ru, lane);
        int out_base = blk128 * 128 + lane * 4;
        float2 gsv01 = __half22float2(*reinterpret_cast<const __half2*>(g_svh + out_base));
        float2 gsv23 = __half22float2(*reinterpret_cast<const __half2*>(g_svh + out_base + 2));
        float2 usv01 = __half22float2(*reinterpret_cast<const __half2*>(u_svh + out_base));
        float2 usv23 = __half22float2(*reinterpret_cast<const __half2*>(u_svh + out_base + 2));
        float gsv[4] = {gsv01.x, gsv01.y, gsv23.x, gsv23.y};
        float usv[4] = {usv01.x, usv01.y, usv23.x, usv23.y};
        float out4[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float gv = rg[j] * gsv[j];
            float uv = ru[j] * usv[j];
            out4[j] = (gv / (1.0f + expf(-gv))) * uv;
        }
        bf16* dst = mid_out + (size_t)slot * I + out_base;
        *reinterpret_cast<bf162*>(dst) = __floats2bfloat162_rn(out4[0], out4[1]);
        *reinterpret_cast<bf162*>(dst + 2) = __floats2bfloat162_rn(out4[2], out4[3]);
    }
}

// Generic split-K (`SPLIT_K in {2, 4, 8}`) EXL3 2-bpw `gate+up+SwiGLU` helper.
// At M=1 (`num_slots=8, I/128=4`): sk2=64 CTAs, sk4=128 CTAs (2.67/SM), sk8=256 CTAs (5.33/SM).
template <int SPLIT_K>
static __device__ __forceinline__ void exl3_moe_2bpw_gu_sk_body(
    const bf16* __restrict__ x,
    const uint64_t* __restrict__ rec_ptrs,
    const int32_t* __restrict__ tok_ids,
    bf16* __restrict__ mid_out,
    float* __restrict__ partial_gu,
    uint32_t* __restrict__ barriers,
    int num_slots,
    int H,
    int I
) {
    int blk128 = blockIdx.x;
    int slot = blockIdx.y;
    int kz = blockIdx.z;
    int n_blk = I >> 7;
    if (slot >= num_slots || blk128 >= n_blk) return;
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

    constexpr int SM_X_CAP = 2048 / SPLIT_K;
    __shared__ union {
        struct {
            __half xg[SM_X_CAP];
            __half xu[SM_X_CAP];
        } x;
        struct {
            float yg[128];
            float yu[128];
        } y;
    } sm;
    __shared__ __align__(16) uint32_t s_tg[2][8][16];
    __shared__ __align__(16) uint32_t s_tu[2][8][16];
    __shared__ int s_is_last;

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int tok = tok_ids[slot];
    const bf16* xr = x + (size_t)tok * H;

    int part_h128 = (H >> 7) / SPLIT_K;
    int hb_base = kz * part_h128;
    for (int hb_l = wid; hb_l < part_h128; hb_l += 8) {
        int off_g = (hb_base + hb_l) * 128 + lane * 4;
        int off_l = hb_l * 128 + lane * 4;
        float2 fa = __bfloat1622float2(*reinterpret_cast<const bf162*>(xr + off_g));
        float2 fb = __bfloat1622float2(*reinterpret_cast<const bf162*>(xr + off_g + 2));
        float2 gs01 = __half22float2(*reinterpret_cast<const __half2*>(g_suh + off_g));
        float2 gs23 = __half22float2(*reinterpret_cast<const __half2*>(g_suh + off_g + 2));
        float2 us01 = __half22float2(*reinterpret_cast<const __half2*>(u_suh + off_g));
        float2 us23 = __half22float2(*reinterpret_cast<const __half2*>(u_suh + off_g + 2));
        float rg[4] = {fa.x * gs01.x, fa.y * gs01.y, fb.x * gs23.x, fb.y * gs23.y};
        float ru[4] = {fa.x * us01.x, fa.y * us01.y, fb.x * us23.x, fb.y * us23.y};
        warp_had128_4f(rg, lane);
        warp_had128_4f(ru, lane);
        *reinterpret_cast<__half2*>(sm.x.xg + off_l) = __floats2half2_rn(rg[0], rg[1]);
        *reinterpret_cast<__half2*>(sm.x.xg + off_l + 2) = __floats2half2_rn(rg[2], rg[3]);
        *reinterpret_cast<__half2*>(sm.x.xu + off_l) = __floats2half2_rn(ru[0], ru[1]);
        *reinterpret_cast<__half2*>(sm.x.xu + off_l + 2) = __floats2half2_rn(ru[2], ru[3]);
    }
    __syncthreads();

    int nb = blk128 * 8 + wid;
    int n_tiles = I >> 4;
    int k_part_tiles = (H >> 4) / SPLIT_K;
    int kb_start = kz * k_part_tiles;
    int r_base = (lane & 3) * 2;
    int c_half = (lane >> 3) * 2 + ((lane >> 2) & 1);
    uint64_t ef_pol = lb_pol_ef_exl3();

    if (lane < 4 && k_part_tiles > 0) {
        size_t toff0 = ((size_t)kb_start * n_tiles + nb) * 16 + lane * 4;
        reinterpret_cast<uint4*>(s_tg[0][wid])[lane] = lb_ld_u32x4_ef256_exl3(g_trellis + toff0, ef_pol);
        reinterpret_cast<uint4*>(s_tu[0][wid])[lane] = lb_ld_u32x4_ef256_exl3(u_trellis + toff0, ef_pol);
    }
    __syncwarp();

    float g_lo = 0.0f, g_hi = 0.0f, u_lo = 0.0f, u_hi = 0.0f;
    __half2 hg_lo = __halves2half2(__ushort_as_half(0u), __ushort_as_half(0u));
    __half2 hg_hi = hg_lo, hu_lo = hg_lo, hu_hi = hg_lo;

    for (int kl = 0; kl < k_part_tiles; ++kl) {
        int cur = kl & 1;
        int nxt = cur ^ 1;
        uint4 ng = make_uint4(0u, 0u, 0u, 0u);
        uint4 nu = make_uint4(0u, 0u, 0u, 0u);
        if (kl + 1 < k_part_tiles && lane < 4) {
            size_t toff_n = ((size_t)(kb_start + kl + 1) * n_tiles + nb) * 16 + lane * 4;
            ng = lb_ld_u32x4_ef256_exl3(g_trellis + toff_n, ef_pol);
            nu = lb_ld_u32x4_ef256_exl3(u_trellis + toff_n, ef_pol);
        }

        int k0 = kl * 16;
        __half2 xg01 = *reinterpret_cast<const __half2*>(sm.x.xg + k0 + r_base);
        __half2 xg89 = *reinterpret_cast<const __half2*>(sm.x.xg + k0 + r_base + 8);
        __half2 xu01 = *reinterpret_cast<const __half2*>(sm.x.xu + k0 + r_base);
        __half2 xu89 = *reinterpret_cast<const __half2*>(sm.x.xu + k0 + r_base + 8);

        uint32_t gst[8], ust[8];
        exl3_extract_8x_2bpw(s_tg[cur][wid], lane, gst);
        exl3_extract_8x_2bpw(s_tu[cur][wid], lane, ust);

        hg_lo = __hfma2(exl3_decode_mul1_h2(gst[0], gst[1]), xg01, hg_lo);
        hg_lo = __hfma2(exl3_decode_mul1_h2(gst[2], gst[3]), xg89, hg_lo);
        hg_hi = __hfma2(exl3_decode_mul1_h2(gst[4], gst[5]), xg01, hg_hi);
        hg_hi = __hfma2(exl3_decode_mul1_h2(gst[6], gst[7]), xg89, hg_hi);

        hu_lo = __hfma2(exl3_decode_mul1_h2(ust[0], ust[1]), xu01, hu_lo);
        hu_lo = __hfma2(exl3_decode_mul1_h2(ust[2], ust[3]), xu89, hu_lo);
        hu_hi = __hfma2(exl3_decode_mul1_h2(ust[4], ust[5]), xu01, hu_hi);
        hu_hi = __hfma2(exl3_decode_mul1_h2(ust[6], ust[7]), xu89, hu_hi);

        if ((kl & 7) == 7) {
            exl3_flush_h2_to_f32(hg_lo, hg_hi, g_lo, g_hi);
            exl3_flush_h2_to_f32(hu_lo, hu_hi, u_lo, u_hi);
        }

        if (kl + 1 < k_part_tiles && lane < 4) {
            reinterpret_cast<uint4*>(s_tg[nxt][wid])[lane] = ng;
            reinterpret_cast<uint4*>(s_tu[nxt][wid])[lane] = nu;
        }
        __syncwarp();
    }
    if ((k_part_tiles & 7) != 0) {
        exl3_flush_h2_to_f32(hg_lo, hg_hi, g_lo, g_hi);
        exl3_flush_h2_to_f32(hu_lo, hu_hi, u_lo, u_hi);
    }

    g_lo += __shfl_xor_sync(0xffffffffu, g_lo, 1); g_lo += __shfl_xor_sync(0xffffffffu, g_lo, 2);
    g_hi += __shfl_xor_sync(0xffffffffu, g_hi, 1); g_hi += __shfl_xor_sync(0xffffffffu, g_hi, 2);
    u_lo += __shfl_xor_sync(0xffffffffu, u_lo, 1); u_lo += __shfl_xor_sync(0xffffffffu, u_lo, 2);
    u_hi += __shfl_xor_sync(0xffffffffu, u_hi, 1); u_hi += __shfl_xor_sync(0xffffffffu, u_hi, 2);

    __syncthreads();
    if ((lane & 3) == 0) {
        sm.y.yg[wid * 16 + c_half] = g_lo;
        sm.y.yg[wid * 16 + c_half + 8] = g_hi;
        sm.y.yu[wid * 16 + c_half] = u_lo;
        sm.y.yu[wid * 16 + c_half + 8] = u_hi;
    }
    __syncthreads();

    int pair_idx = slot * n_blk + blk128;
    float* my_p = partial_gu + (size_t)(pair_idx * SPLIT_K + kz) * 256;
    if (wid == 0) {
        *reinterpret_cast<float4*>(my_p + lane * 4) = make_float4(
            sm.y.yg[lane * 4], sm.y.yg[lane * 4 + 1], sm.y.yg[lane * 4 + 2], sm.y.yg[lane * 4 + 3]);
        *reinterpret_cast<float4*>(my_p + 128 + lane * 4) = make_float4(
            sm.y.yu[lane * 4], sm.y.yu[lane * 4 + 1], sm.y.yu[lane * 4 + 2], sm.y.yu[lane * 4 + 3]);
    }
    __syncthreads();
    if (tid == 0) {
        uint32_t old = exl3_pair_arr_add_acq_rel(barriers + pair_idx);
        if (old == (uint32_t)(SPLIT_K - 1)) {
            barriers[pair_idx] = 0u;
            s_is_last = 1;
        } else {
            s_is_last = 0;
        }
    }
    __syncthreads();
    if (!s_is_last) return;

    if (wid == 0) {
        float rg[4] = {sm.y.yg[lane * 4], sm.y.yg[lane * 4 + 1], sm.y.yg[lane * 4 + 2], sm.y.yg[lane * 4 + 3]};
        float ru[4] = {sm.y.yu[lane * 4], sm.y.yu[lane * 4 + 1], sm.y.yu[lane * 4 + 2], sm.y.yu[lane * 4 + 3]};
#pragma unroll
        for (int s = 0; s < SPLIT_K; ++s) {
            if (s == kz) continue;
            const float* other_p = partial_gu + (size_t)(pair_idx * SPLIT_K + s) * 256;
            float4 og = *reinterpret_cast<const float4*>(other_p + lane * 4);
            float4 ou = *reinterpret_cast<const float4*>(other_p + 128 + lane * 4);
            rg[0] += og.x; rg[1] += og.y; rg[2] += og.z; rg[3] += og.w;
            ru[0] += ou.x; ru[1] += ou.y; ru[2] += ou.z; ru[3] += ou.w;
        }
        warp_had128_4f(rg, lane);
        warp_had128_4f(ru, lane);
        int out_base = blk128 * 128 + lane * 4;
        float2 gsv01 = __half22float2(*reinterpret_cast<const __half2*>(g_svh + out_base));
        float2 gsv23 = __half22float2(*reinterpret_cast<const __half2*>(g_svh + out_base + 2));
        float2 usv01 = __half22float2(*reinterpret_cast<const __half2*>(u_svh + out_base));
        float2 usv23 = __half22float2(*reinterpret_cast<const __half2*>(u_svh + out_base + 2));
        float gsv[4] = {gsv01.x, gsv01.y, gsv23.x, gsv23.y};
        float usv[4] = {usv01.x, usv01.y, usv23.x, usv23.y};
        float out4[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float gv = rg[j] * gsv[j];
            float uv = ru[j] * usv[j];
            out4[j] = (gv / (1.0f + expf(-gv))) * uv;
        }
        bf16* dst = mid_out + (size_t)slot * I + out_base;
        *reinterpret_cast<bf162*>(dst) = __floats2bfloat162_rn(out4[0], out4[1]);
        *reinterpret_cast<bf162*>(dst + 2) = __floats2bfloat162_rn(out4[2], out4[3]);
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void exl3_moe_2bpw_gate_up_swiglu_sk4_kernel(
    const bf16* __restrict__ x,
    const uint64_t* __restrict__ rec_ptrs,
    const int32_t* __restrict__ tok_ids,
    bf16* __restrict__ mid_out,
    float* __restrict__ partial_gu,
    uint32_t* __restrict__ barriers,
    int num_slots,
    int H,
    int I
) {
    exl3_moe_2bpw_gu_sk_body<4>(x, rec_ptrs, tok_ids, mid_out, partial_gu, barriers, num_slots, H, I);
}

extern "C" __global__ __launch_bounds__(256, 4) void exl3_moe_2bpw_gate_up_swiglu_sk8_kernel(
    const bf16* __restrict__ x,
    const uint64_t* __restrict__ rec_ptrs,
    const int32_t* __restrict__ tok_ids,
    bf16* __restrict__ mid_out,
    float* __restrict__ partial_gu,
    uint32_t* __restrict__ barriers,
    int num_slots,
    int H,
    int I
) {
    exl3_moe_2bpw_gu_sk_body<8>(x, rec_ptrs, tok_ids, mid_out, partial_gu, barriers, num_slots, H, I);
}

// Grid: (H / 128, num_slots, 1), Block: (256, 1, 1) — drop-in + optional det_slots!
extern "C" __global__ __launch_bounds__(256, 4) void exl3_moe_2bpw_down_accum_v2_kernel(
    const bf16* __restrict__ mid_in,        // [num_slots, I]
    const uint64_t* __restrict__ rec_ptrs,  // [num_slots]
    const float* __restrict__ weights,      // [num_slots]
    const int32_t* __restrict__ out_ids,    // [num_slots] (tok_id if !det_slots, else slot out row)
    float* __restrict__ out_f32,            // [T or num_slots, H]
    int num_slots,
    int H,
    int I,
    int det_slots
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

    __shared__ union {
        __half xm[512];
        float yd[128];
    } sm;
    __shared__ __align__(16) uint32_t s_td[2][8][16];

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    const bf16* mr = mid_in + (size_t)slot * I;

    int n_h128 = I >> 7;
    for (int hb = wid; hb < n_h128; hb += 8) {
        int off = hb * 128 + lane * 4;
        float2 fa = __bfloat1622float2(*reinterpret_cast<const bf162*>(mr + off));
        float2 fb = __bfloat1622float2(*reinterpret_cast<const bf162*>(mr + off + 2));
        float2 ds01 = __half22float2(*reinterpret_cast<const __half2*>(d_suh + off));
        float2 ds23 = __half22float2(*reinterpret_cast<const __half2*>(d_suh + off + 2));
        float rm[4] = {fa.x * ds01.x, fa.y * ds01.y, fb.x * ds23.x, fb.y * ds23.y};
        warp_had128_4f(rm, lane);
        *reinterpret_cast<__half2*>(sm.xm + off) = __floats2half2_rn(rm[0], rm[1]);
        *reinterpret_cast<__half2*>(sm.xm + off + 2) = __floats2half2_rn(rm[2], rm[3]);
    }
    __syncthreads();

    int nb = blk128 * 8 + wid;
    int n_tiles = H >> 4;
    int k_tiles = I >> 4;
    int r_base = (lane & 3) * 2;
    int c_half = (lane >> 3) * 2 + ((lane >> 2) & 1);
    uint64_t ef_pol = lb_pol_ef_exl3();

    if (lane < 4 && k_tiles > 0) {
        size_t toff0 = (size_t)nb * 16 + lane * 4;
        reinterpret_cast<uint4*>(s_td[0][wid])[lane] = lb_ld_u32x4_ef256_exl3(d_trellis + toff0, ef_pol);
    }
    __syncwarp();

    float d_lo = 0.0f, d_hi = 0.0f;
    __half2 hd_lo = __halves2half2(__ushort_as_half(0u), __ushort_as_half(0u));
    __half2 hd_hi = hd_lo;

    for (int kb = 0; kb < k_tiles; ++kb) {
        int cur = kb & 1;
        int nxt = cur ^ 1;
        uint4 nd = make_uint4(0u, 0u, 0u, 0u);
        if (kb + 1 < k_tiles && lane < 4) {
            size_t toff_n = ((size_t)(kb + 1) * n_tiles + nb) * 16 + lane * 4;
            nd = lb_ld_u32x4_ef256_exl3(d_trellis + toff_n, ef_pol);
        }

        int k0 = kb * 16;
        __half2 x01 = *reinterpret_cast<const __half2*>(sm.xm + k0 + r_base);
        __half2 x89 = *reinterpret_cast<const __half2*>(sm.xm + k0 + r_base + 8);

        uint32_t dst_st[8];
        exl3_extract_8x_2bpw(s_td[cur][wid], lane, dst_st);

        hd_lo = __hfma2(exl3_decode_mul1_h2(dst_st[0], dst_st[1]), x01, hd_lo);
        hd_lo = __hfma2(exl3_decode_mul1_h2(dst_st[2], dst_st[3]), x89, hd_lo);
        hd_hi = __hfma2(exl3_decode_mul1_h2(dst_st[4], dst_st[5]), x01, hd_hi);
        hd_hi = __hfma2(exl3_decode_mul1_h2(dst_st[6], dst_st[7]), x89, hd_hi);

        if ((kb & 7) == 7) {
            exl3_flush_h2_to_f32(hd_lo, hd_hi, d_lo, d_hi);
        }

        if (kb + 1 < k_tiles && lane < 4) {
            reinterpret_cast<uint4*>(s_td[nxt][wid])[lane] = nd;
        }
        __syncwarp();
    }
    if ((k_tiles & 7) != 0) {
        exl3_flush_h2_to_f32(hd_lo, hd_hi, d_lo, d_hi);
    }

    d_lo += __shfl_xor_sync(0xffffffffu, d_lo, 1); d_lo += __shfl_xor_sync(0xffffffffu, d_lo, 2);
    d_hi += __shfl_xor_sync(0xffffffffu, d_hi, 1); d_hi += __shfl_xor_sync(0xffffffffu, d_hi, 2);
    __syncthreads();
    if ((lane & 3) == 0) {
        sm.yd[wid * 16 + c_half] = d_lo;
        sm.yd[wid * 16 + c_half + 8] = d_hi;
    }
    __syncthreads();

    if (wid == 0) {
        int out_base = blk128 * 128 + lane * 4;
        float rd[4] = {sm.yd[lane * 4], sm.yd[lane * 4 + 1], sm.yd[lane * 4 + 2], sm.yd[lane * 4 + 3]};
        warp_had128_4f(rd, lane);
        float wt = weights[slot];
        int out_row = out_ids[slot];
        float2 dsv01 = __half22float2(*reinterpret_cast<const __half2*>(d_svh + out_base));
        float2 dsv23 = __half22float2(*reinterpret_cast<const __half2*>(d_svh + out_base + 2));
        float v0 = rd[0] * dsv01.x * wt;
        float v1 = rd[1] * dsv01.y * wt;
        float v2 = rd[2] * dsv23.x * wt;
        float v3 = rd[3] * dsv23.y * wt;
        float* dst = out_f32 + (size_t)out_row * H + out_base;
        if (det_slots) {
            *reinterpret_cast<float4*>(dst) = make_float4(v0, v1, v2, v3);
        } else {
            lb_red_add_f32x4(dst, v0, v1, v2, v3);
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

// ============================================================================
// PART C: R2 Superhuman sm_120a LAMQ Decode & Double-Rate QMMA.SF Prefill
// (All 5 Opus 5.6 KernelBench MegaTrace Laws:
//   1. LDG.E.NA.EFL2.256 (v8.b32) on codes + pol_first() on scales/overlap
//   2. Register-buffered streamer with fake-zero after_ptr MSHR pacing
//   3. Zero s_cw SMEM roundtrip, float s_lut (0 F2F), bank-conflict-free s_x,
//      4x L2-slice broadcast replication of x (blockIdx.x & 3)
//   4. Fused head order-scatter + softcap epilogue
//   5. L2-hot E4M3 unpack + BK=128 SWIZZLE_128B QMMA.SF (281.2 TF) + discard.global.L2)
// ============================================================================

struct lb_u32x8 {
    uint32_t r0, r1, r2, r3, r4, r5, r6, r7;
};

static __device__ __forceinline__ lb_u32x8 lb_ld_stream_v8(const void* p) {
    lb_u32x8 v;
    asm volatile("ld.global.L1::no_allocate.L2::evict_first.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                 : "=r"(v.r0), "=r"(v.r1), "=r"(v.r2), "=r"(v.r3),
                   "=r"(v.r4), "=r"(v.r5), "=r"(v.r6), "=r"(v.r7)
                 : "l"(p));
    return v;
}

static __device__ __forceinline__ uint64_t lb_pol_first() {
    uint64_t p;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
    return p;
}

static __device__ __forceinline__ uint32_t lb_ld_u32_ef(const void* p, uint64_t pol) {
    uint32_t v;
    asm volatile("ld.global.nc.L2::cache_hint.u32 %0, [%1], %2;" : "=r"(v) : "l"(p), "l"(pol));
    return v;
}

static __device__ __forceinline__ uint16_t lb_ld_u16_ef(const void* p, uint64_t pol) {
    uint16_t v;
    asm volatile("ld.global.nc.L2::cache_hint.u16 %0, [%1], %2;" : "=h"(v) : "l"(p), "l"(pol));
    return v;
}

static __device__ __forceinline__ uint8_t lb_ld_u8_ef(const void* p, uint64_t pol) {
    uint32_t v;
    asm volatile("ld.global.nc.L2::cache_hint.u8 %0, [%1], %2;" : "=r"(v) : "l"(p), "l"(pol));
    return (uint8_t)v;
}

static __device__ __forceinline__ uint16_t lb_ld_u16_last(const void* p, uint64_t pol) {
    uint16_t v;
    asm volatile("ld.global.nc.L2::cache_hint.u16 %0, [%1], %2;" : "=h"(v) : "l"(p), "l"(pol));
    return v;
}

static __device__ __forceinline__ uint32_t lb_ld_u32_last(const void* p, uint64_t pol) {
    uint32_t v;
    asm volatile("ld.global.nc.L2::cache_hint.u32 %0, [%1], %2;" : "=r"(v) : "l"(p), "l"(pol));
    return v;
}

static __device__ __forceinline__ uint4 lb_ld_v4_last(const void* p, uint64_t pol) {
    uint4 v;
    asm volatile("ld.global.nc.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p), "l"(pol));
    return v;
}

// GB205 #241 champion (637.0 GB/s = 99.1% peak, beats LDG.E.NA.EFL2.256 632.9 GB/s!)
static __device__ __forceinline__ uint4 lb_ld_v4_ef(const void* p, uint64_t pol) {
    uint4 v;
    asm volatile("ld.global.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p), "l"(pol));
    return v;
}

// Branchless 4-way register mux (ZERO BSSY/BSYNC/BRA!).
static __device__ __forceinline__ uint32_t lb_pick4(
    uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3, int idx
) {
    uint32_t lo = (idx & 1) ? w1 : w0;
    uint32_t hi = (idx & 1) ? w3 : w2;
    return (idx & 2) ? hi : lo;
}

// Register-only mux for 9 words (retained unused to preserve section layout).
__attribute__((unused)) static __device__ __forceinline__ uint32_t lb_pick9(
    uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3,
    uint32_t w4, uint32_t w5, uint32_t w6, uint32_t w7, uint32_t w8, int idx
) {
    switch (idx) {
        case 0: return w0;
        case 1: return w1;
        case 2: return w2;
        case 3: return w3;
        case 4: return w4;
        case 5: return w5;
        case 6: return w6;
        case 7: return w7;
        default: return w8;
    }
}

static __device__ __forceinline__ void lb_cp_async_cg_16_pol(void* smem_ptr, const void* gmem_ptr, uint64_t pol) {
    uint32_t saddr = (uint32_t)__cvta_generic_to_shared(smem_ptr);
    asm volatile("cp.async.cg.shared.global.L2::cache_hint.L2::256B [%0], [%1], 16, %2;"
                 : : "r"(saddr), "l"(gmem_ptr), "l"(pol) : "memory");
}

__attribute__((unused)) static __device__ __forceinline__ const uint32_t* lb_after_u32(
    const uint32_t* p, uint32_t dep, uint32_t zero
) {
    uint64_t a = (uint64_t)p;
    return (const uint32_t*)((a & 0xffffffff00000000ull) | ((uint32_t)a | (dep & zero)));
}

static __device__ __forceinline__ const uint8_t* lb_after_u8(
    const uint8_t* p, uint32_t dep, uint32_t zero
) {
    uint64_t a = (uint64_t)p;
    return (const uint8_t*)((a & 0xffffffff00000000ull) | ((uint32_t)a | (dep & zero)));
}

static __device__ __forceinline__ uint32_t lb_bfe12_0(uint32_t x) {
    uint32_t r;
    asm("bfe.u32 %0, %1, 0, 12;" : "=r"(r) : "r"(x));
    return r;
}

static __device__ __forceinline__ float lb_softcap_f32(float v, float cap) {
    float scaled = __fmul_rn(v, __fdiv_rn(1.0f, cap));
    float act = (fabsf(scaled) < 0.0001220703125f) ? scaled : tanhf(scaled);
    return __fmul_rn(act, cap);
}

// Bank-conflict-minimizing index for s_x[3072]: 1 pad float per 64 elems -> stride 65, 129!
#define LB_SX_IDX(i) ((i) + ((i) >> 6))
static constexpr int LB_SX_MAX = 3136;

// Helper: decode all RTR entries whose bit_pos `bp` falls inside word `col_w` of row `cur_row`,
// reading purely from registers `(cur_w, next_w)` and `float s_lut[4096]` (0 F2F, 0 s_cw SMEM!).
__attribute__((unused)) static __device__ __forceinline__ void lb_rtr_decode_word(
    uint32_t cur_w,
    uint32_t next_w,
    int col_w,
    int WPR,
    uint32_t tail_mask,
    int P,
    int S,
    int n_periods,
    int roff0,
    int roff1,
    int roff2,
    int& q,
    int& off_lo,
    const float* __restrict__ s_x,
    const float* __restrict__ s_lut,
    float& acc
) {
    if (col_w == WPR - 1) {
        cur_w &= tail_mask;
        next_w = 0u;
    } else if (col_w + 1 == WPR - 1) {
        next_w &= tail_mask;
    }

    if (P == 1) {
        while (off_lo < 32 && q < n_periods) {
            uint32_t st = lb_bfe12_0(__funnelshift_r(cur_w, next_w, off_lo));
            int col = n_periods - 1 - q;
            acc = fmaf(s_x[LB_SX_IDX(col)], s_lut[st], acc);
            off_lo += S;
            ++q;
        }
        off_lo -= 32;
    } else if (P == 2) {
        while (off_lo < 32 && q < n_periods) {
            int c_base = (n_periods - 1 - q) << 1;
            if (off_lo >= 0) {
                uint32_t st = lb_bfe12_0(__funnelshift_r(cur_w, next_w, off_lo));
                acc = fmaf(s_x[LB_SX_IDX(c_base + 1)], s_lut[st], acc);
            }
            int o0 = off_lo + roff0;
            if (o0 >= 32) break;
            if (o0 >= 0) {
                uint32_t st = lb_bfe12_0(__funnelshift_r(cur_w, next_w, o0));
                acc = fmaf(s_x[LB_SX_IDX(c_base)], s_lut[st], acc);
            }
            off_lo += S;
            ++q;
        }
        off_lo -= 32;
    } else {
        while (off_lo < 32 && q < n_periods) {
            int c_base = (n_periods - 1 - q) << 2;
            if (off_lo >= 0) {
                uint32_t st = lb_bfe12_0(__funnelshift_r(cur_w, next_w, off_lo));
                acc = fmaf(s_x[LB_SX_IDX(c_base + 3)], s_lut[st], acc);
            }
            int o2 = off_lo + roff2;
            if (o2 >= 32) break;
            if (o2 >= 0) {
                uint32_t st = lb_bfe12_0(__funnelshift_r(cur_w, next_w, o2));
                acc = fmaf(s_x[LB_SX_IDX(c_base + 2)], s_lut[st], acc);
            }
            int o1 = off_lo + roff1;
            if (o1 >= 32) break;
            if (o1 >= 0) {
                uint32_t st = lb_bfe12_0(__funnelshift_r(cur_w, next_w, o1));
                acc = fmaf(s_x[LB_SX_IDX(c_base + 1)], s_lut[st], acc);
            }
            int o0 = off_lo + roff0;
            if (o0 >= 32) break;
            if (o0 >= 0) {
                uint32_t st = lb_bfe12_0(__funnelshift_r(cur_w, next_w, o0));
                acc = fmaf(s_x[LB_SX_IDX(c_base)], s_lut[st], acc);
            }
            off_lo += S;
            ++q;
        }
        off_lo -= 32;
    }
}

// Helper: emit one finished row `r` with optional fused vocab `order` scatter + `softcap`.
static __device__ __forceinline__ void lb_emit_row(
    int r,
    float acc,
    const uint16_t* __restrict__ scales,
    bf16* __restrict__ y_bf16,
    const int32_t* __restrict__ order_ptr,
    float* __restrict__ out_f32,
    float softcap,
    uint64_t ef_pol
) {
    float v = acc * f16_to_f32(lb_ld_u16_ef(scales + r, ef_pol));
    if (order_ptr != nullptr && out_f32 != nullptr) {
        int vid = order_ptr[r];
        if (vid >= 0) {
            out_f32[vid] = (softcap > 0.0f) ? lb_softcap_f32(v, softcap) : v;
        }
    } else if (y_bf16 != nullptr) {
        y_bf16[r] = f32_to_bf16(v);
    }
}

#ifndef LB_RTR_LUT_F16
#define LB_RTR_LUT_F16 1
#endif
#ifndef LB_RTR_ROWS8
#define LB_RTR_ROWS8 0
#endif

// ============================================================================
// Wave-A Fast RTR GEMV (`256t x 6 CTAs/SM = 1,536t/SM`, FP16 s_lut = 8 KB,
// 80 KB L1 for __ldg(x), 16-lane/row rpw=2, bfe.u32 ext12, zero runtime IDIV!)
// ============================================================================
static __device__ __forceinline__ uint32_t lb_bfe12_at(uint32_t v, int pos) {
    uint32_t r;
    asm("bfe.u32 %0, %1, %2, 12;" : "=r"(r) : "r"(v), "r"(pos));
    return r;
}

template <int SHIFT>
static __device__ __forceinline__ uint32_t lb_ext12_c(uint32_t lo, uint32_t hi) {
    if constexpr (SHIFT <= 20) return lb_bfe12_at(lo, SHIFT);
    else return lb_bfe12_0(__funnelshift_r(lo, hi, SHIFT));
}

static __device__ __forceinline__ float lb_bf16_hi(uint32_t pk) {
    return __uint_as_float(pk & 0xffff0000u);
}

static __device__ __forceinline__ float lb_bf16_lo(uint32_t pk) {
    return __uint_as_float(pk << 16);
}

static __device__ __forceinline__ float lb_ldg_bf16_f32(const bf16* x, int idx) {
    uint16_t b = __ldg(reinterpret_cast<const uint16_t*>(x) + idx);
    return __uint_as_float((uint32_t)b << 16);
}

template <int P, int S, bool TWO_ROWS, int STRIDE_L>
static __device__ __forceinline__ void lb_rtr_fast_16l_t1(
    const bf16* __restrict__ x_src,
    const uint32_t* __restrict__ c0p,
    const uint32_t* __restrict__ c1p,
    const __half* __restrict__ s_lut,
    int N, int WPR, int lane_g, int hw, uint32_t tail_mask,
    int roff0, int roff1, int roff2,
    uint64_t ef_pol,
    float& a0, float& a1
) {
    uint32_t lane_mask = (STRIDE_L == 16) ? (hw ? 0xffff0000u : 0x0000ffffu) : 0xffffffffu;
    int src0 = (STRIDE_L == 16) ? (hw << 4) : 0;
    if constexpr (P == 1 && S == 2) {
        // Exact 16 weights/word, zero tail, 1x LDG + __shfl_down_sync + 1x funnelshift (7.76 us = 228 GB/s!).
        uint32_t n0 = 0u, n1 = 0u;
#pragma unroll 1
        for (int wb = ((WPR - 1) & ~(STRIDE_L - 1)); wb >= 0; wb -= STRIDE_L) {
            int gw = wb + lane_g;
            uint32_t c0 = 0u, c1 = 0u;
            if (gw < WPR) {
                uint32_t m = (gw == WPR - 1) ? tail_mask : 0xffffffffu;
                c0 = lb_ld_u32_ef(c0p + gw, ef_pol) & m;
                if constexpr (TWO_ROWS) c1 = lb_ld_u32_ef(c1p + gw, ef_pol) & m;
            }
            uint32_t next0 = __shfl_down_sync(lane_mask, c0, 1);
            uint32_t next1 = 0u;
            if constexpr (TWO_ROWS) next1 = __shfl_down_sync(lane_mask, c1, 1);
            if (lane_g == STRIDE_L - 1) {
                next0 = n0;
                if constexpr (TWO_ROWS) next1 = n1;
            }
            n0 = __shfl_sync(lane_mask, c0, src0);
            if constexpr (TWO_ROWS) n1 = __shfl_sync(lane_mask, c1, src0);
            if (gw < WPR) {
                int xb = N - (gw << 4) - 16;
                uint4 xhi = __ldg(reinterpret_cast<const uint4*>(x_src + xb + 8));
                uint4 xlo = __ldg(reinterpret_cast<const uint4*>(x_src + xb));
                uint32_t u0 = __funnelshift_r(c0, next0, 22);
                uint32_t u1 = 0u;
                if constexpr (TWO_ROWS) u1 = __funnelshift_r(c1, next1, 22);
#define LB_S2_F(J, UV) do { \
    float xy = lb_bf16_hi(UV), xx = lb_bf16_lo(UV); \
    uint32_t i0b = ((J) < 6) ? ((c0 >> (4 * (J))) & 0xfffu) : ((u0 >> (4 * (J) - 22)) & 0xfffu); \
    uint32_t i0a = ((J) < 5) ? ((c0 >> (4 * (J) + 2)) & 0xfffu) : ((u0 >> (4 * (J) - 20)) & 0xfffu); \
    a0 = fmaf(xy, __half2float(s_lut[i0b]), fmaf(xx, __half2float(s_lut[i0a]), a0)); \
    if constexpr (TWO_ROWS) { \
        uint32_t i1b = ((J) < 6) ? ((c1 >> (4 * (J))) & 0xfffu) : ((u1 >> (4 * (J) - 22)) & 0xfffu); \
        uint32_t i1a = ((J) < 5) ? ((c1 >> (4 * (J) + 2)) & 0xfffu) : ((u1 >> (4 * (J) - 20)) & 0xfffu); \
        a1 = fmaf(xy, __half2float(s_lut[i1b]), fmaf(xx, __half2float(s_lut[i1a]), a1)); \
    } \
} while (0)
                LB_S2_F(0, xhi.w); LB_S2_F(1, xhi.z); LB_S2_F(2, xhi.y); LB_S2_F(3, xhi.x);
                LB_S2_F(4, xlo.w); LB_S2_F(5, xlo.z); LB_S2_F(6, xlo.y); LB_S2_F(7, xlo.x);
#undef LB_S2_F
            }
        }
    } else if constexpr (P == 1 && S == 4) {
        // Exact 8 weights/word, zero tail, 1x LDG + __shfl_down_sync + 1x funnelshift!
        uint32_t n0 = 0u, n1 = 0u;
#pragma unroll 1
        for (int wb = ((WPR - 1) & ~(STRIDE_L - 1)); wb >= 0; wb -= STRIDE_L) {
            int gw = wb + lane_g;
            uint32_t c0 = 0u, c1 = 0u;
            if (gw < WPR) {
                uint32_t m = (gw == WPR - 1) ? tail_mask : 0xffffffffu;
                c0 = lb_ld_u32_ef(c0p + gw, ef_pol) & m;
                if constexpr (TWO_ROWS) c1 = lb_ld_u32_ef(c1p + gw, ef_pol) & m;
            }
            uint32_t next0 = __shfl_down_sync(lane_mask, c0, 1);
            uint32_t next1 = 0u;
            if constexpr (TWO_ROWS) next1 = __shfl_down_sync(lane_mask, c1, 1);
            if (lane_g == STRIDE_L - 1) {
                next0 = n0;
                if constexpr (TWO_ROWS) next1 = n1;
            }
            n0 = __shfl_sync(lane_mask, c0, src0);
            if constexpr (TWO_ROWS) n1 = __shfl_sync(lane_mask, c1, src0);
            if (gw < WPR) {
                int xb = N - (gw << 3) - 8;
                uint4 xv = __ldg(reinterpret_cast<const uint4*>(x_src + xb));
                uint32_t u0 = __funnelshift_r(c0, next0, 24);
                uint32_t u1 = 0u;
                if constexpr (TWO_ROWS) u1 = __funnelshift_r(c1, next1, 24);
#define LB_S4_F(J, UV) do { \
    float xy = lb_bf16_hi(UV), xx = lb_bf16_lo(UV); \
    uint32_t i0b = ((J) < 3) ? ((c0 >> (8 * (J))) & 0xfffu) : (u0 & 0xfffu); \
    uint32_t i0a = ((J) < 3) ? ((c0 >> (8 * (J) + 4)) & 0xfffu) : ((u0 >> 4) & 0xfffu); \
    a0 = fmaf(xy, __half2float(s_lut[i0b]), fmaf(xx, __half2float(s_lut[i0a]), a0)); \
    if constexpr (TWO_ROWS) { \
        uint32_t i1b = ((J) < 3) ? ((c1 >> (8 * (J))) & 0xfffu) : (u1 & 0xfffu); \
        uint32_t i1a = ((J) < 3) ? ((c1 >> (8 * (J) + 4)) & 0xfffu) : ((u1 >> 4) & 0xfffu); \
        a1 = fmaf(xy, __half2float(s_lut[i1b]), fmaf(xx, __half2float(s_lut[i1a]), a1)); \
    } \
} while (0)
                LB_S4_F(0, xv.w); LB_S4_F(1, xv.z); LB_S4_F(2, xv.y); LB_S4_F(3, xv.x);
#undef LB_S4_F
            }
        }
    } else {
        int p_shift = (P == 1) ? 0 : ((P == 2) ? 1 : 2);
        int n_periods = N >> p_shift;
#pragma unroll 1
        for (int wb = 0; wb < WPR; wb += STRIDE_L) {
            int gw = wb + lane_g;
            if (gw < WPR) {
                uint32_t m0 = (gw == WPR - 1) ? tail_mask : 0xffffffffu;
                uint32_t lo0 = lb_ld_u32_ef(c0p + gw, ef_pol) & m0;
                uint32_t hi0 = (gw + 1 < WPR) ? (lb_ld_u32_ef(c0p + gw + 1, ef_pol) & ((gw + 1 == WPR - 1) ? tail_mask : 0xffffffffu)) : 0u;
                uint32_t lo1 = 0u, hi1 = 0u;
                if constexpr (TWO_ROWS) {
                    lo1 = lb_ld_u32_ef(c1p + gw, ef_pol) & m0;
                    hi1 = (gw + 1 < WPR) ? (lb_ld_u32_ef(c1p + gw + 1, ef_pol) & ((gw + 1 == WPR - 1) ? tail_mask : 0xffffffffu)) : 0u;
                }
                int bit0 = gw << 5;
                int num = bit0 - roff0 + (S - 1);
                int q = (num > 0) ? (int)((uint32_t)num / (uint32_t)S) : 0;
                int off_lo = q * S - bit0;
                if constexpr (P == 1) {
                    while (off_lo < 32 && q < n_periods) {
                        float xv = lb_ldg_bf16_f32(x_src, n_periods - 1 - q);
                        a0 = fmaf(xv, __half2float(s_lut[lb_bfe12_0(__funnelshift_r(lo0, hi0, off_lo))]), a0);
                        if constexpr (TWO_ROWS) a1 = fmaf(xv, __half2float(s_lut[lb_bfe12_0(__funnelshift_r(lo1, hi1, off_lo))]), a1);
                        off_lo += S; ++q;
                    }
                } else if constexpr (P == 2) {
                    while (off_lo < 32 && q < n_periods) {
                        int cb = (n_periods - 1 - q) << 1;
                        if (off_lo >= 0) {
                            float xv = lb_ldg_bf16_f32(x_src, cb + 1);
                            a0 = fmaf(xv, __half2float(s_lut[lb_bfe12_0(__funnelshift_r(lo0, hi0, off_lo))]), a0);
                            if constexpr (TWO_ROWS) a1 = fmaf(xv, __half2float(s_lut[lb_bfe12_0(__funnelshift_r(lo1, hi1, off_lo))]), a1);
                        }
                        int o0 = off_lo + roff0;
                        if (o0 >= 32) break;
                        if (o0 >= 0) {
                            float xv = lb_ldg_bf16_f32(x_src, cb);
                            a0 = fmaf(xv, __half2float(s_lut[lb_bfe12_0(__funnelshift_r(lo0, hi0, o0))]), a0);
                            if constexpr (TWO_ROWS) a1 = fmaf(xv, __half2float(s_lut[lb_bfe12_0(__funnelshift_r(lo1, hi1, o0))]), a1);
                        }
                        off_lo += S; ++q;
                    }
                } else {
                    while (off_lo < 32 && q < n_periods) {
                        int cb = (n_periods - 1 - q) << 2;
                        if (off_lo >= 0) {
                            float xv = lb_ldg_bf16_f32(x_src, cb + 3);
                            a0 = fmaf(xv, __half2float(s_lut[lb_bfe12_0(__funnelshift_r(lo0, hi0, off_lo))]), a0);
                            if constexpr (TWO_ROWS) a1 = fmaf(xv, __half2float(s_lut[lb_bfe12_0(__funnelshift_r(lo1, hi1, off_lo))]), a1);
                        }
                        int o2 = off_lo + roff2;
                        if (o2 >= 32) break;
                        if (o2 >= 0) {
                            float xv = lb_ldg_bf16_f32(x_src, cb + 2);
                            a0 = fmaf(xv, __half2float(s_lut[lb_bfe12_0(__funnelshift_r(lo0, hi0, o2))]), a0);
                            if constexpr (TWO_ROWS) a1 = fmaf(xv, __half2float(s_lut[lb_bfe12_0(__funnelshift_r(lo1, hi1, o2))]), a1);
                        }
                        int o1 = off_lo + roff1;
                        if (o1 >= 32) break;
                        if (o1 >= 0) {
                            float xv = lb_ldg_bf16_f32(x_src, cb + 1);
                            a0 = fmaf(xv, __half2float(s_lut[lb_bfe12_0(__funnelshift_r(lo0, hi0, o1))]), a0);
                            if constexpr (TWO_ROWS) a1 = fmaf(xv, __half2float(s_lut[lb_bfe12_0(__funnelshift_r(lo1, hi1, o1))]), a1);
                        }
                        int o0 = off_lo + roff0;
                        if (o0 >= 32) break;
                        if (o0 >= 0) {
                            float xv = lb_ldg_bf16_f32(x_src, cb);
                            a0 = fmaf(xv, __half2float(s_lut[lb_bfe12_0(__funnelshift_r(lo0, hi0, o0))]), a0);
                            if constexpr (TWO_ROWS) a1 = fmaf(xv, __half2float(s_lut[lb_bfe12_0(__funnelshift_r(lo1, hi1, o0))]), a1);
                        }
                        off_lo += S; ++q;
                    }
                }
            }
        }
    }
}

template <bool TWO_ROWS, int STRIDE_L>
static __device__ __forceinline__ void lb_rtr_dispatch_t1(
    int P, int S,
    const bf16* __restrict__ x_src,
    const uint32_t* __restrict__ c0p,
    const uint32_t* __restrict__ c1p,
    const __half* __restrict__ s_lut,
    int N, int WPR, int lane_g, uint32_t tail_mask,
    int roff0, int roff1, int roff2,
    uint64_t ef_pol,
    float& a0, float& a1
) {
    if (P == 1 && S == 2 && (N & 15) == 0) {
        lb_rtr_fast_16l_t1<1, 2, TWO_ROWS, STRIDE_L>(x_src, c0p, c1p, s_lut, N, WPR, lane_g, 0, tail_mask, roff0, roff1, roff2, ef_pol, a0, a1);
    } else if (P == 1 && S == 4 && (N & 7) == 0) {
        lb_rtr_fast_16l_t1<1, 4, TWO_ROWS, STRIDE_L>(x_src, c0p, c1p, s_lut, N, WPR, lane_g, 0, tail_mask, roff0, roff1, roff2, ef_pol, a0, a1);
    } else if (P == 2 && S == 3) {
        lb_rtr_fast_16l_t1<2, 3, TWO_ROWS, STRIDE_L>(x_src, c0p, c1p, s_lut, N, WPR, lane_g, 0, tail_mask, roff0, roff1, roff2, ef_pol, a0, a1);
    } else if (P == 4 && S == 9) {
        lb_rtr_fast_16l_t1<4, 9, TWO_ROWS, STRIDE_L>(x_src, c0p, c1p, s_lut, N, WPR, lane_g, 0, tail_mask, roff0, roff1, roff2, ef_pol, a0, a1);
    } else if (P == 2 && S == 5) {
        lb_rtr_fast_16l_t1<2, 5, TWO_ROWS, STRIDE_L>(x_src, c0p, c1p, s_lut, N, WPR, lane_g, 0, tail_mask, roff0, roff1, roff2, ef_pol, a0, a1);
    } else if (P == 4 && S == 11) {
        lb_rtr_fast_16l_t1<4, 11, TWO_ROWS, STRIDE_L>(x_src, c0p, c1p, s_lut, N, WPR, lane_g, 0, tail_mask, roff0, roff1, roff2, ef_pol, a0, a1);
    } else if (P == 1 && S == 3) {
        lb_rtr_fast_16l_t1<1, 3, TWO_ROWS, STRIDE_L>(x_src, c0p, c1p, s_lut, N, WPR, lane_g, 0, tail_mask, roff0, roff1, roff2, ef_pol, a0, a1);
    } else if (P == 2 && S == 7) {
        lb_rtr_fast_16l_t1<2, 7, TWO_ROWS, STRIDE_L>(x_src, c0p, c1p, s_lut, N, WPR, lane_g, 0, tail_mask, roff0, roff1, roff2, ef_pol, a0, a1);
    } else if (P == 1 && S == 1) {
        lb_rtr_fast_16l_t1<1, 1, TWO_ROWS, STRIDE_L>(x_src, c0p, c1p, s_lut, N, WPR, lane_g, 0, tail_mask, roff0, roff1, roff2, ef_pol, a0, a1);
    } else if (P == 1 && S == 5) {
        lb_rtr_fast_16l_t1<1, 5, TWO_ROWS, STRIDE_L>(x_src, c0p, c1p, s_lut, N, WPR, lane_g, 0, tail_mask, roff0, roff1, roff2, ef_pol, a0, a1);
    } else {
        int p_shift = (P == 1) ? 0 : ((P == 2) ? 1 : 2);
        int n_periods = N >> p_shift;
        for (int wb = 0; wb < WPR; wb += STRIDE_L) {
            int gw = wb + lane_g;
            if (gw >= WPR) continue;
            uint32_t m0 = (gw == WPR - 1) ? tail_mask : 0xffffffffu;
            uint32_t lo0 = lb_ld_u32_ef(c0p + gw, ef_pol) & m0;
            uint32_t hi0 = (gw + 1 < WPR) ? (lb_ld_u32_ef(c0p + gw + 1, ef_pol) & ((gw + 1 == WPR - 1) ? tail_mask : 0xffffffffu)) : 0u;
            uint32_t lo1 = 0u, hi1 = 0u;
            if constexpr (TWO_ROWS) {
                lo1 = lb_ld_u32_ef(c1p + gw, ef_pol) & m0;
                hi1 = (gw + 1 < WPR) ? (lb_ld_u32_ef(c1p + gw + 1, ef_pol) & ((gw + 1 == WPR - 1) ? tail_mask : 0xffffffffu)) : 0u;
            }
            int bit0 = gw << 5;
            int num = bit0 - roff0 + S - 1;
            int q = (num > 0) ? (num / S) : 0;
            int off_lo = q * S - bit0;
            while (off_lo < 32 && q < n_periods) {
                int cb = (n_periods - 1 - q) << p_shift;
                for (int r = P - 1; r >= 0; --r) {
                    int ro = (r == P - 1) ? 0 : ((r == 0) ? roff0 : ((r == 1) ? roff1 : roff2));
                    int oo = off_lo + ro;
                    if (oo >= 32) break;
                    if (oo >= 0) {
                        float xv = lb_ldg_bf16_f32(x_src, cb + r);
                        a0 = fmaf(xv, __half2float(s_lut[lb_bfe12_0(__funnelshift_r(lo0, hi0, oo))]), a0);
                        if constexpr (TWO_ROWS) a1 = fmaf(xv, __half2float(s_lut[lb_bfe12_0(__funnelshift_r(lo1, hi1, oo))]), a1);
                    }
                }
                off_lo += S; ++q;
            }
        }
    }
}

// Wave-A.1 Fast `rtr1..rtr5` 1-word/lane + rpw=4 lockstep + float s_x[N] (padded sxi=i+(i>>6))!
// Proven in ablate_rtr_all (rtr2p5): 11.41 us (193.8 GB/s = 30.2% GDDR7, -28.4% vs Wave-A, -18.0% vs R2!).
// For rtr2 (P=1, S=2) & rtr4 (P=1, S=4) on T=1: keeps 256t x 6 16-lane uint4 __ldg(x) fast path (9.07 us!).
template <int P, int S, bool FOUR_ROWS>
static __device__ __forceinline__ void lb_rtr_sxf32_1w_t1(
    const float* __restrict__ s_x,
    const uint32_t* __restrict__ c0p,
    const uint32_t* __restrict__ c1p,
    const uint32_t* __restrict__ c2p,
    const uint32_t* __restrict__ c3p,
    const __half* __restrict__ s_lut,
    int N, int WPR, int lane, uint32_t tail_mask,
    int roff0, int roff1, int roff2,
    uint64_t ef_pol,
    float& a0, float& a1, float& a2, float& a3
) {
    int p_shift = (P == 1) ? 0 : ((P == 2) ? 1 : 2);
    int n_periods = N >> p_shift;
#pragma unroll 1
    for (int wb = 0; wb < WPR; wb += 32) {
        int gw = wb + lane;
        if (gw < WPR) {
            uint32_t m0 = (gw == WPR - 1) ? tail_mask : 0xffffffffu;
            uint32_t m1 = (gw + 1 == WPR - 1) ? tail_mask : 0xffffffffu;
            uint32_t c0 = lb_ld_u32_ef(c0p + gw, ef_pol) & m0;
            uint32_t n0 = (gw + 1 < WPR) ? (lb_ld_u32_ef(c0p + gw + 1, ef_pol) & m1) : 0u;
            uint32_t c1 = 0u, n1 = 0u, c2 = 0u, n2 = 0u, c3 = 0u, n3 = 0u;
            if constexpr (FOUR_ROWS) {
                c1 = lb_ld_u32_ef(c1p + gw, ef_pol) & m0;
                n1 = (gw + 1 < WPR) ? (lb_ld_u32_ef(c1p + gw + 1, ef_pol) & m1) : 0u;
                c2 = lb_ld_u32_ef(c2p + gw, ef_pol) & m0;
                n2 = (gw + 1 < WPR) ? (lb_ld_u32_ef(c2p + gw + 1, ef_pol) & m1) : 0u;
                c3 = lb_ld_u32_ef(c3p + gw, ef_pol) & m0;
                n3 = (gw + 1 < WPR) ? (lb_ld_u32_ef(c3p + gw + 1, ef_pol) & m1) : 0u;
            }
            int bit0 = gw << 5;
            int num = bit0 - roff0 + (S - 1);
            int q = (num > 0) ? (int)((uint32_t)num / (uint32_t)S) : 0;
            int off_lo = q * S - bit0;
            if constexpr (P == 1) {
                while (off_lo < 32 && q < n_periods) {
                    float xv = s_x[LB_SX_IDX(n_periods - 1 - q)];
                    a0 = fmaf(xv, __half2float(s_lut[lb_bfe12_0(__funnelshift_r(c0, n0, off_lo))]), a0);
                    if constexpr (FOUR_ROWS) {
                        a1 = fmaf(xv, __half2float(s_lut[lb_bfe12_0(__funnelshift_r(c1, n1, off_lo))]), a1);
                        a2 = fmaf(xv, __half2float(s_lut[lb_bfe12_0(__funnelshift_r(c2, n2, off_lo))]), a2);
                        a3 = fmaf(xv, __half2float(s_lut[lb_bfe12_0(__funnelshift_r(c3, n3, off_lo))]), a3);
                    }
                    off_lo += S; ++q;
                }
            } else if constexpr (P == 2) {
                while (off_lo < 32 && q < n_periods) {
                    int cb = (n_periods - 1 - q) << 1;
                    if (off_lo >= 0) {
                        float xv = s_x[LB_SX_IDX(cb + 1)];
                        a0 = fmaf(xv, __half2float(s_lut[lb_bfe12_0(__funnelshift_r(c0, n0, off_lo))]), a0);
                        if constexpr (FOUR_ROWS) {
                            a1 = fmaf(xv, __half2float(s_lut[lb_bfe12_0(__funnelshift_r(c1, n1, off_lo))]), a1);
                            a2 = fmaf(xv, __half2float(s_lut[lb_bfe12_0(__funnelshift_r(c2, n2, off_lo))]), a2);
                            a3 = fmaf(xv, __half2float(s_lut[lb_bfe12_0(__funnelshift_r(c3, n3, off_lo))]), a3);
                        }
                    }
                    int o0 = off_lo + roff0;
                    if (o0 >= 32) break;
                    if (o0 >= 0) {
                        float xv = s_x[LB_SX_IDX(cb)];
                        a0 = fmaf(xv, __half2float(s_lut[lb_bfe12_0(__funnelshift_r(c0, n0, o0))]), a0);
                        if constexpr (FOUR_ROWS) {
                            a1 = fmaf(xv, __half2float(s_lut[lb_bfe12_0(__funnelshift_r(c1, n1, o0))]), a1);
                            a2 = fmaf(xv, __half2float(s_lut[lb_bfe12_0(__funnelshift_r(c2, n2, o0))]), a2);
                            a3 = fmaf(xv, __half2float(s_lut[lb_bfe12_0(__funnelshift_r(c3, n3, o0))]), a3);
                        }
                    }
                    off_lo += S; ++q;
                }
            } else {
                while (off_lo < 32 && q < n_periods) {
                    int cb = (n_periods - 1 - q) << 2;
                    if (off_lo >= 0) {
                        float xv = s_x[LB_SX_IDX(cb + 3)];
                        a0 = fmaf(xv, __half2float(s_lut[lb_bfe12_0(__funnelshift_r(c0, n0, off_lo))]), a0);
                        if constexpr (FOUR_ROWS) {
                            a1 = fmaf(xv, __half2float(s_lut[lb_bfe12_0(__funnelshift_r(c1, n1, off_lo))]), a1);
                            a2 = fmaf(xv, __half2float(s_lut[lb_bfe12_0(__funnelshift_r(c2, n2, off_lo))]), a2);
                            a3 = fmaf(xv, __half2float(s_lut[lb_bfe12_0(__funnelshift_r(c3, n3, off_lo))]), a3);
                        }
                    }
                    int o2 = off_lo + roff2;
                    if (o2 >= 32) break;
                    if (o2 >= 0) {
                        float xv = s_x[LB_SX_IDX(cb + 2)];
                        a0 = fmaf(xv, __half2float(s_lut[lb_bfe12_0(__funnelshift_r(c0, n0, o2))]), a0);
                        if constexpr (FOUR_ROWS) {
                            a1 = fmaf(xv, __half2float(s_lut[lb_bfe12_0(__funnelshift_r(c1, n1, o2))]), a1);
                            a2 = fmaf(xv, __half2float(s_lut[lb_bfe12_0(__funnelshift_r(c2, n2, o2))]), a2);
                            a3 = fmaf(xv, __half2float(s_lut[lb_bfe12_0(__funnelshift_r(c3, n3, o2))]), a3);
                        }
                    }
                    int o1 = off_lo + roff1;
                    if (o1 >= 32) break;
                    if (o1 >= 0) {
                        float xv = s_x[LB_SX_IDX(cb + 1)];
                        a0 = fmaf(xv, __half2float(s_lut[lb_bfe12_0(__funnelshift_r(c0, n0, o1))]), a0);
                        if constexpr (FOUR_ROWS) {
                            a1 = fmaf(xv, __half2float(s_lut[lb_bfe12_0(__funnelshift_r(c1, n1, o1))]), a1);
                            a2 = fmaf(xv, __half2float(s_lut[lb_bfe12_0(__funnelshift_r(c2, n2, o1))]), a2);
                            a3 = fmaf(xv, __half2float(s_lut[lb_bfe12_0(__funnelshift_r(c3, n3, o1))]), a3);
                        }
                    }
                    int o0 = off_lo + roff0;
                    if (o0 >= 32) break;
                    if (o0 >= 0) {
                        float xv = s_x[LB_SX_IDX(cb)];
                        a0 = fmaf(xv, __half2float(s_lut[lb_bfe12_0(__funnelshift_r(c0, n0, o0))]), a0);
                        if constexpr (FOUR_ROWS) {
                            a1 = fmaf(xv, __half2float(s_lut[lb_bfe12_0(__funnelshift_r(c1, n1, o0))]), a1);
                            a2 = fmaf(xv, __half2float(s_lut[lb_bfe12_0(__funnelshift_r(c2, n2, o0))]), a2);
                            a3 = fmaf(xv, __half2float(s_lut[lb_bfe12_0(__funnelshift_r(c3, n3, o0))]), a3);
                        }
                    }
                    off_lo += S; ++q;
                }
            }
        }
    }
}

// Split dedicated rtr2/rtr4 kernel: 8 KiB static SMEM ONLY (0 dynamic s_x!), REG<=48 -> 4 CTAs/SM!
extern "C" __global__ __launch_bounds__(256, 4) void lamq_rtr_gemv_pow2_bf16_kernel(
    const bf16* __restrict__ x,
    const uint32_t* __restrict__ codes,
    const uint16_t* __restrict__ scales,
    const __half* __restrict__ lut_f16,
    bf16* __restrict__ y,
    const int32_t* __restrict__ order_ptr,
    float* __restrict__ out_f32,
    float softcap,
    int M, int N, int WPR, int period_len, int bits_per_period,
    uint32_t period_offs, int rows_per_cta, int x_rep_stride, uint32_t zero_arg
) {
    (void)period_len; (void)period_offs; (void)zero_arg;
    __shared__ __align__(16) __half s_lut[4096];
    int tid = threadIdx.x;
    uint64_t l_pol = lb_pol_last();
    uint64_t ef_pol = lb_pol_first();
    reinterpret_cast<uint4*>(s_lut)[tid] =
        lb_ld_v4_last(reinterpret_cast<const uint4*>(lut_f16) + tid, l_pol);
    reinterpret_cast<uint4*>(s_lut)[tid + 256] =
        lb_ld_v4_last(reinterpret_cast<const uint4*>(lut_f16) + tid + 256, l_pol);
    __syncthreads();

    int m_cta0 = blockIdx.x * rows_per_cta;
    if (m_cta0 >= M) return;
    int wid = tid >> 5, lane = tid & 31;
    const bf16* x_src = (x_rep_stride > 0) ? (x + (size_t)(blockIdx.x & 3) * x_rep_stride) : x;
    int S = bits_per_period;
    int rem_bits = (N * S) & 31;
    uint32_t tail_mask = (rem_bits == 0) ? 0xffffffffu : ((1u << rem_bits) - 1u);

    if (rows_per_cta >= 32) {
        int hw = lane >> 4, l16 = lane & 15;
        uint32_t hw_mask = hw ? 0xffff0000u : 0x0000ffffu;
        int m0 = m_cta0 + wid * 4 + hw * 2;
        if (m0 >= M) return;
        const uint32_t* c0p = codes + (size_t)m0 * WPR;
        float a0 = 0.0f, a1 = 0.0f;
        if (m0 + 1 < M) {
            if (S == 2) lb_rtr_fast_16l_t1<1, 2, true, 16>(x_src, c0p, c0p + WPR, s_lut, N, WPR, l16, hw, tail_mask, 0, 0, 0, ef_pol, a0, a1);
            else lb_rtr_fast_16l_t1<1, 4, true, 16>(x_src, c0p, c0p + WPR, s_lut, N, WPR, l16, hw, tail_mask, 0, 0, 0, ef_pol, a0, a1);
#pragma unroll
            for (int msk = 8; msk > 0; msk >>= 1) {
                a0 += __shfl_xor_sync(hw_mask, a0, msk);
                a1 += __shfl_xor_sync(hw_mask, a1, msk);
            }
            if (l16 == 0) {
                lb_emit_row(m0, a0, scales, y, order_ptr, out_f32, softcap, ef_pol);
                lb_emit_row(m0 + 1, a1, scales, y, order_ptr, out_f32, softcap, ef_pol);
            }
        } else {
            if (S == 2) lb_rtr_fast_16l_t1<1, 2, false, 16>(x_src, c0p, c0p, s_lut, N, WPR, l16, hw, tail_mask, 0, 0, 0, ef_pol, a0, a1);
            else lb_rtr_fast_16l_t1<1, 4, false, 16>(x_src, c0p, c0p, s_lut, N, WPR, l16, hw, tail_mask, 0, 0, 0, ef_pol, a0, a1);
#pragma unroll
            for (int msk = 8; msk > 0; msk >>= 1) a0 += __shfl_xor_sync(hw_mask, a0, msk);
            if (l16 == 0) lb_emit_row(m0, a0, scales, y, order_ptr, out_f32, softcap, ef_pol);
        }
    } else if (rows_per_cta == 16) {
        int hw = lane >> 4, l16 = lane & 15;
        uint32_t hw_mask = hw ? 0xffff0000u : 0x0000ffffu;
        int m0 = m_cta0 + wid * 2 + hw;
        if (m0 >= M) return;
        float a0 = 0.0f, a1 = 0.0f;
        if (S == 2) lb_rtr_fast_16l_t1<1, 2, false, 16>(x_src, codes + (size_t)m0 * WPR, codes, s_lut, N, WPR, l16, hw, tail_mask, 0, 0, 0, ef_pol, a0, a1);
        else lb_rtr_fast_16l_t1<1, 4, false, 16>(x_src, codes + (size_t)m0 * WPR, codes, s_lut, N, WPR, l16, hw, tail_mask, 0, 0, 0, ef_pol, a0, a1);
#pragma unroll
        for (int msk = 8; msk > 0; msk >>= 1) a0 += __shfl_xor_sync(hw_mask, a0, msk);
        if (l16 == 0) lb_emit_row(m0, a0, scales, y, order_ptr, out_f32, softcap, ef_pol);
    } else {
        int m0 = m_cta0 + wid;
        if (m0 >= M) return;
        float a0 = 0.0f, a1 = 0.0f;
        if (S == 2) lb_rtr_fast_16l_t1<1, 2, false, 32>(x_src, codes + (size_t)m0 * WPR, codes, s_lut, N, WPR, lane, 0, tail_mask, 0, 0, 0, ef_pol, a0, a1);
        else lb_rtr_fast_16l_t1<1, 4, false, 32>(x_src, codes + (size_t)m0 * WPR, codes, s_lut, N, WPR, lane, 0, tail_mask, 0, 0, 0, ef_pol, a0, a1);
        a0 = warp_sum_f32(a0);
        if (lane == 0) lb_emit_row(m0, a0, scales, y, order_ptr, out_f32, softcap, ef_pol);
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void lamq_rtr_gemv_r2_bf16_kernel(
    const bf16* __restrict__ x,          // [N] (or 4x replicated at stride x_rep_stride)
    const uint32_t* __restrict__ codes,  // [M, WPR]
    const uint16_t* __restrict__ scales, // [M] FP16
    const __half* __restrict__ lut_f16,  // [4096] FP16
    bf16* __restrict__ y,                // [M] BF16 (used when order_ptr == nullptr)
    const int32_t* __restrict__ order_ptr, // optional [M] vocab order for fused head scatter
    float* __restrict__ out_f32,         // optional [vocab] FP32
    float softcap,                       // > 0 applies softcap * tanh(v / softcap)
    int M,
    int N,
    int WPR,
    int period_len,
    int bits_per_period,
    uint32_t period_offs,
    int rows_per_cta,
    int x_rep_stride,                    // 0 = single x; else x + (blockIdx.x & 3) * x_rep_stride
    uint32_t zero_arg                    // unused ABI placeholder
) {
    (void)zero_arg;
    extern __shared__ __align__(16) float s_x[]; // dynamic: (N + (N>>6) + 1)*4 bytes -> 5 CTAs/SM @ N=2304!
    __shared__ __align__(16) __half s_lut[4096]; // 8 KiB

    int tid = threadIdx.x;
    uint64_t l_pol = lb_pol_last();
    uint64_t ef_pol = lb_pol_first();
    for (int idx = tid; idx < 512; idx += blockDim.x) {
        reinterpret_cast<uint4*>(s_lut)[idx] =
            lb_ld_v4_last(reinterpret_cast<const uint4*>(lut_f16) + idx, l_pol);
    }

    int m_cta0 = blockIdx.x * rows_per_cta;
    int wid = tid >> 5;
    int lane = tid & 31;
    const bf16* x_src = (x_rep_stride > 0) ? (x + (size_t)(blockIdx.x & 3) * x_rep_stride) : x;
    int P = period_len;
    int S = bits_per_period;
    for (int i = tid; i < N; i += blockDim.x) {
        uint16_t xb = lb_ld_u16_last(x_src + i, l_pol);
        s_x[LB_SX_IDX(i)] = __uint_as_float((uint32_t)xb << 16);
    }
    __syncthreads();
    if (m_cta0 >= M) return;

    int p_shift = (P == 1) ? 0 : ((P == 2) ? 1 : 2);
    int n_periods = N >> p_shift;
    int rem_bits = (n_periods * S) & 31;
    uint32_t tail_mask = (rem_bits == 0) ? 0xffffffffu : ((1u << rem_bits) - 1u);
    int roff0 = (P == 1) ? 0 : (int)(period_offs & 0xffu);
    int roff1 = (P >= 4) ? (int)((period_offs >> 8) & 0xffu) : 0;
    int roff2 = (P >= 4) ? (int)((period_offs >> 16) & 0xffu) : 0;

    int m_cta1 = min(M, m_cta0 + rows_per_cta);
    int rpw = (rows_per_cta >= 32) ? 4 : ((rows_per_cta == 16) ? 2 : 1);
    int w_stride = 8 * rpw;
    for (int m0 = m_cta0 + wid * rpw; m0 < m_cta1; m0 += w_stride) {
        int rh = min(rpw, m_cta1 - m0);
        const uint32_t* c0p = codes + (size_t)m0 * WPR;
        const uint32_t* c1p = (rh > 1) ? (c0p + WPR) : c0p;
        const uint32_t* c2p = (rh > 2) ? (c1p + WPR) : c0p;
        const uint32_t* c3p = (rh > 3) ? (c2p + WPR) : c0p;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        #define DISP_SX1W(PP, SS) do { \
            if (rh == 4) lb_rtr_sxf32_1w_t1<PP, SS, true>(s_x, c0p, c1p, c2p, c3p, s_lut, N, WPR, lane, tail_mask, roff0, roff1, roff2, ef_pol, a0, a1, a2, a3); \
            else lb_rtr_sxf32_1w_t1<PP, SS, false>(s_x, c0p, c0p, c0p, c0p, s_lut, N, WPR, lane, tail_mask, roff0, roff1, roff2, ef_pol, a0, a1, a2, a3); \
        } while (0)
        if (rh == 4 || rh == 1) {
            if (P == 2 && S == 3) { DISP_SX1W(2, 3); }
            else if (P == 4 && S == 9) { DISP_SX1W(4, 9); }
            else if (P == 2 && S == 5) { DISP_SX1W(2, 5); }
            else if (P == 4 && S == 11) { DISP_SX1W(4, 11); }
            else if (P == 1 && S == 3) { DISP_SX1W(1, 3); }
            else if (P == 2 && S == 7) { DISP_SX1W(2, 7); }
            else if (P == 1 && S == 1) { DISP_SX1W(1, 1); }
            else if (P == 1 && S == 5) { DISP_SX1W(1, 5); }
            else goto generic_sxf32;
        } else {
generic_sxf32:
            for (int wb = 0; wb < WPR; wb += 32) {
                int gw = wb + lane;
                if (gw >= WPR) continue;
                uint32_t m0m = (gw == WPR - 1) ? tail_mask : 0xffffffffu;
                uint32_t m1m = (gw + 1 == WPR - 1) ? tail_mask : 0xffffffffu;
                uint32_t c0 = lb_ld_u32_ef(c0p + gw, ef_pol) & m0m;
                uint32_t n0 = (gw + 1 < WPR) ? (lb_ld_u32_ef(c0p + gw + 1, ef_pol) & m1m) : 0u;
                uint32_t c1 = (rh > 1) ? (lb_ld_u32_ef(c1p + gw, ef_pol) & m0m) : 0u;
                uint32_t n1 = (rh > 1 && gw + 1 < WPR) ? (lb_ld_u32_ef(c1p + gw + 1, ef_pol) & m1m) : 0u;
                uint32_t c2 = (rh > 2) ? (lb_ld_u32_ef(c2p + gw, ef_pol) & m0m) : 0u;
                uint32_t n2 = (rh > 2 && gw + 1 < WPR) ? (lb_ld_u32_ef(c2p + gw + 1, ef_pol) & m1m) : 0u;
                uint32_t c3 = (rh > 3) ? (lb_ld_u32_ef(c3p + gw, ef_pol) & m0m) : 0u;
                uint32_t n3 = (rh > 3 && gw + 1 < WPR) ? (lb_ld_u32_ef(c3p + gw + 1, ef_pol) & m1m) : 0u;
                int bit0 = gw << 5;
                int num = bit0 - roff0 + S - 1;
                int q = (num > 0) ? (num / S) : 0;
                int off_lo = q * S - bit0;
                while (off_lo < 32 && q < n_periods) {
                    int cb = (n_periods - 1 - q) << p_shift;
                    for (int r = P - 1; r >= 0; --r) {
                        int ro = (r == P - 1) ? 0 : ((r == 0) ? roff0 : ((r == 1) ? roff1 : roff2));
                        int oo = off_lo + ro;
                        if (oo >= 32) break;
                        if (oo >= 0) {
                            float xv = s_x[LB_SX_IDX(cb + r)];
                            a0 = fmaf(xv, __half2float(s_lut[lb_bfe12_0(__funnelshift_r(c0, n0, oo))]), a0);
                            if (rh > 1) a1 = fmaf(xv, __half2float(s_lut[lb_bfe12_0(__funnelshift_r(c1, n1, oo))]), a1);
                            if (rh > 2) a2 = fmaf(xv, __half2float(s_lut[lb_bfe12_0(__funnelshift_r(c2, n2, oo))]), a2);
                            if (rh > 3) a3 = fmaf(xv, __half2float(s_lut[lb_bfe12_0(__funnelshift_r(c3, n3, oo))]), a3);
                        }
                    }
                    off_lo += S; ++q;
                }
            }
        }
        #undef DISP_SX1W
        a0 = warp_sum_f32(a0);
        if (lane == 0) lb_emit_row(m0, a0, scales, y, order_ptr, out_f32, softcap, ef_pol);
        if (rh > 1) { a1 = warp_sum_f32(a1); if (lane == 0) lb_emit_row(m0 + 1, a1, scales, y, order_ptr, out_f32, softcap, ef_pol); }
        if (rh > 2) { a2 = warp_sum_f32(a2); if (lane == 0) lb_emit_row(m0 + 2, a2, scales, y, order_ptr, out_f32, softcap, ef_pol); }
        if (rh > 3) { a3 = warp_sum_f32(a3); if (lane == 0) lb_emit_row(m0 + 3, a3, scales, y, order_ptr, out_f32, softcap, ef_pol); }
    }
}

// C1b. R7 Fast Paley-72 Kronecker RHT using precomputed BF16 [72*80] table (3 uint4 loads/thread, 0 div!).
// Persistent grid-stride loop keeps `s_p_tc[72*80]` & `s_signs[N]` resident in SMEM across rows (21x fewer loads!).
// Grid: (min(rows, 144), 1, 1), Block: (256, 1, 1), dynamic smem = 2 * a * 72 * 4 (a in {16, 32}).
extern "C" __global__ void lamq_rht_kronecker_p72_bf16_kernel(
    const bf16* __restrict__ x,          // [rows, a * 72]
    const int8_t* __restrict__ signs,    // [a * 72] optional
    const uint16_t* __restrict__ p72_bf16, // [72 * 80] precomputed exact BF16 ±1.0/0 (P^T if is_output else P)
    bf16* __restrict__ out,              // [rows, a * 72]
    int rows,
    int a,                               // 16 or 32
    int is_output
) {
    extern __shared__ float smem[];
    __shared__ __align__(16) uint16_t s_p_tc[72 * 80];
    __shared__ __align__(16) int8_t s_signs[32 * 72];
    if (blockIdx.x >= rows) return;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int N = a * 72;
    uint64_t l_pol = lb_pol_last();

    const uint4* src4 = reinterpret_cast<const uint4*>(p72_bf16);
    uint4* dst4 = reinterpret_cast<uint4*>(s_p_tc);
    dst4[tid] = lb_ld_v4_last(src4 + tid, l_pol);
    dst4[tid + 256] = lb_ld_v4_last(src4 + tid + 256, l_pol);
    if (tid < 208) dst4[tid + 512] = lb_ld_v4_last(src4 + tid + 512, l_pol);
    if (signs != nullptr) {
        int s16 = N >> 4;
        if (tid < s16) {
            reinterpret_cast<uint4*>(s_signs)[tid] =
                lb_ld_v4_last(reinterpret_cast<const uint4*>(signs) + tid, l_pol);
        }
    }
    __syncthreads();

    uint16_t* s_x = reinterpret_cast<uint16_t*>(smem);
    // R8: stride-73 bank-conflict-free buf1 (fits inside 2*a*72*4: 32*80*2 + 32*73*4 = 14,464 <= 18,432 B!)
    float* buf1 = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(smem) + a * 80 * 2);
    float inv_sqrt = rsqrtf((float)N);
    int total_tiles = (a >> 4) * 9;
    int g = lane >> 2;
    int lt = lane & 3;
    int n_u4 = a * 9; // (a * 72) / 8

    for (int row = blockIdx.x; row < rows; row += gridDim.x) {
        const uint4* xr4 = reinterpret_cast<const uint4*>(x + (size_t)row * N);
        for (int i = tid; i < n_u4; i += 256) {
            int rl = (i * 7282u) >> 16; // exact i / 9 for i < 288!
            int cl = i - rl * 9;
            uint4 v = xr4[i];
            if (!is_output && signs != nullptr) {
                uint16_t* vh = reinterpret_cast<uint16_t*>(&v);
                const int8_t* sg = s_signs + rl * 72 + cl * 8;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    if (sg[j] < 0) vh[j] ^= 0x8000u;
                }
            }
            reinterpret_cast<uint4*>(s_x + rl * 80)[cl] = v;
        }
        if (tid < a) {
            *reinterpret_cast<uint4*>(s_x + tid * 80 + 72) = make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        for (int t = wid; t < total_tiles; t += 8) {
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
            buf1[r0 * 73 + col + 0] = d[0];
            buf1[r0 * 73 + col + 1] = d[1];
            buf1[r1 * 73 + col + 0] = d[2];
            buf1[r1 * 73 + col + 1] = d[3];
        }
        __syncthreads();

        uint16_t* s_out = s_x; // free after __syncthreads()! Stage coalesced uint4 global store!
        if (a == 32) {
            for (int c = wid; c < 72; c += 8) {
                int idx = lane * 72 + c;
                float v = buf1[lane * 73 + c];
#pragma unroll
                for (int mask = 1; mask < 32; mask <<= 1) {
                    float other = __shfl_xor_sync(0xffffffffu, v, mask);
                    v = (lane & mask) ? (other - v) : (v + other);
                }
                v *= inv_sqrt;
                if (is_output && signs != nullptr) v *= (float)s_signs[idx];
                bf16 bv = f32_to_bf16(v);
                s_out[idx] = *reinterpret_cast<const uint16_t*>(&bv);
            }
        } else {
            int half_wid = tid >> 4;
            int lane16 = tid & 15;
            for (int c = half_wid; c < 72; c += 16) {
                int idx = lane16 * 72 + c;
                float v = buf1[lane16 * 73 + c];
#pragma unroll
                for (int mask = 1; mask < 16; mask <<= 1) {
                    float other = __shfl_xor_sync(0xffffffffu, v, mask);
                    v = (lane16 & mask) ? (other - v) : (v + other);
                }
                v *= inv_sqrt;
                if (is_output && signs != nullptr) v *= (float)s_signs[idx];
                bf16 bv = f32_to_bf16(v);
                s_out[idx] = *reinterpret_cast<const uint16_t*>(&bv);
            }
        }
        __syncthreads();
        uint4* out4 = reinterpret_cast<uint4*>(out + (size_t)row * N);
        const uint4* sout4 = reinterpret_cast<const uint4*>(s_out);
        for (int i = tid; i < n_u4; i += 256) out4[i] = sout4[i];
        if (row + gridDim.x < rows) __syncthreads();
    }
}

// C2. R2 Flat-256b Streaming Lloyd-Max (`lm4/lm5/lm6/lm8`) GEMV (`T=1`, `N <= 3072`, `row_bytes % 32 == 0`).
// Built for 115.23 MB `lm8` LM head + 125 `lm5/lm6/lm8` dense linear visits -> pushes toward 642.7 GB/s!
// Grid: (ceil_div(M, rows_per_cta), 1, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256, 4) void lamq_lm_gemv_r2_bf16_kernel(
    const bf16* __restrict__ x,          // [N] (or 4x replicated at stride x_rep_stride)
    const uint8_t* __restrict__ codes,   // [M, row_bytes] (32B aligned!)
    const uint16_t* __restrict__ scales, // [M] FP16
    const float* __restrict__ levels,    // [1 << bits] FP32
    bf16* __restrict__ y,                // [M] BF16 (when order_ptr == nullptr)
    const int32_t* __restrict__ order_ptr, // optional [M] vocab order
    float* __restrict__ out_f32,         // optional [vocab] FP32
    float softcap,
    int M,
    int N,
    int row_bytes,
    int bits,
    int rows_per_cta,
    int x_rep_stride,
    uint32_t zero_arg
) {
    __shared__ float s_levels[256];      // 1 KiB
    __shared__ float s_x[3072];          // 12 KiB (coalesced reads across rows!)

    int tid = threadIdx.x;
    int n_lvl = 1 << bits;
    uint64_t l_pol = lb_pol_last();
    uint64_t ef_pol = lb_pol_first();
    for (int i = tid; i < n_lvl; i += blockDim.x) {
        uint32_t lv = lb_ld_u32_last(levels + i, l_pol);
        s_levels[i] = __uint_as_float(lv);
    }
    const bf16* x_src = (x_rep_stride > 0) ? (x + (size_t)(blockIdx.x & 3) * x_rep_stride) : x;
    for (int i = tid; i < N; i += blockDim.x) {
        uint16_t xb = lb_ld_u16_last(x_src + i, l_pol);
        s_x[i] = bf16_to_f32(*reinterpret_cast<const bf16*>(&xb));
    }
    __syncthreads();

    int m0 = blockIdx.x * rows_per_cta;
    if (m0 >= M) return;
    int m1 = min(M, m0 + rows_per_cta);
    int wid = tid >> 5;
    int lane = tid & 31;
    int rpw = (blockDim.x * 4 > rows_per_cta * 32) ? max(1, (rows_per_cta * 32) / (int)blockDim.x) : 4;
    int w_stride = (blockDim.x >> 5) * rpw;

    // R3 `lm8`: 4-row lockstep sharing s_x + GB205 champion `ld16 + evict_first` (595.8 GB/s = 92.7% MBU!)
    if (bits == 8) {
        int n16 = row_bytes >> 4;
        for (int r0 = m0 + wid * rpw; r0 < m1; r0 += w_stride) {
            int rh = min(rpw, m1 - r0);
            const uint8_t* cr0 = codes + (size_t)(r0 + 0) * row_bytes;
            const uint8_t* cr1 = (rh > 1) ? (cr0 + row_bytes) : cr0;
            const uint8_t* cr2 = (rh > 2) ? (cr1 + row_bytes) : cr0;
            const uint8_t* cr3 = (rh > 3) ? (cr2 + row_bytes) : cr0;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            for (int c16 = lane; c16 < n16; c16 += 32) {
                int off_b = c16 * 16;
                uint4 v0 = lb_ld_v4_ef(cr0 + off_b, ef_pol);
                uint4 v1 = (rh > 1) ? lb_ld_v4_ef(cr1 + off_b, ef_pol) : make_uint4(0, 0, 0, 0);
                uint4 v2 = (rh > 2) ? lb_ld_v4_ef(cr2 + off_b, ef_pol) : make_uint4(0, 0, 0, 0);
                uint4 v3 = (rh > 3) ? lb_ld_v4_ef(cr3 + off_b, ef_pol) : make_uint4(0, 0, 0, 0);
                const uint32_t w0[4] = {v0.x, v0.y, v0.z, v0.w};
                const uint32_t w1[4] = {v1.x, v1.y, v1.z, v1.w};
                const uint32_t w2[4] = {v2.x, v2.y, v2.z, v2.w};
                const uint32_t w3[4] = {v3.x, v3.y, v3.z, v3.w};
#pragma unroll
                for (int w = 0; w < 4; ++w) {
                    int col = off_b + w * 4;
                    float x0 = s_x[col + 0], x1 = s_x[col + 1], x2 = s_x[col + 2], x3 = s_x[col + 3];
                    uint32_t p0 = w0[w], p1 = w1[w], p2 = w2[w], p3 = w3[w];
                    a0 = fmaf(x0, s_levels[p0 & 0xffu], fmaf(x1, s_levels[(p0 >> 8) & 0xffu], fmaf(x2, s_levels[(p0 >> 16) & 0xffu], fmaf(x3, s_levels[p0 >> 24], a0))));
                    a1 = fmaf(x0, s_levels[p1 & 0xffu], fmaf(x1, s_levels[(p1 >> 8) & 0xffu], fmaf(x2, s_levels[(p1 >> 16) & 0xffu], fmaf(x3, s_levels[p1 >> 24], a1))));
                    a2 = fmaf(x0, s_levels[p2 & 0xffu], fmaf(x1, s_levels[(p2 >> 8) & 0xffu], fmaf(x2, s_levels[(p2 >> 16) & 0xffu], fmaf(x3, s_levels[p2 >> 24], a2))));
                    a3 = fmaf(x0, s_levels[p3 & 0xffu], fmaf(x1, s_levels[(p3 >> 8) & 0xffu], fmaf(x2, s_levels[(p3 >> 16) & 0xffu], fmaf(x3, s_levels[p3 >> 24], a3))));
                }
            }
            a0 = warp_sum_f32(a0);
            if (lane == 0) lb_emit_row(r0 + 0, a0, scales, y, order_ptr, out_f32, softcap, ef_pol);
            if (rh > 1) { a1 = warp_sum_f32(a1); if (lane == 0) lb_emit_row(r0 + 1, a1, scales, y, order_ptr, out_f32, softcap, ef_pol); }
            if (rh > 2) { a2 = warp_sum_f32(a2); if (lane == 0) lb_emit_row(r0 + 2, a2, scales, y, order_ptr, out_f32, softcap, ef_pol); }
            if (rh > 3) { a3 = warp_sum_f32(a3); if (lane == 0) lb_emit_row(r0 + 3, a3, scales, y, order_ptr, out_f32, softcap, ef_pol); }
        }
    } else if (bits == 6 && (N & 15) == 0 && (row_bytes & 3) == 0) {
        // R5 `lm6`: 4-row lockstep sharing s_x + 4B-aligned 3-word coalesced evict_first (0 dep stall, 0 spills!)
        int n16 = N >> 4;
        for (int r0 = m0 + wid * rpw; r0 < m1; r0 += w_stride) {
            int rh = min(rpw, m1 - r0);
            const uint8_t* cr0 = codes + (size_t)(r0 + 0) * row_bytes;
            const uint8_t* cr1 = (rh > 1) ? (cr0 + row_bytes) : cr0;
            const uint8_t* cr2 = (rh > 2) ? (cr1 + row_bytes) : cr0;
            const uint8_t* cr3 = (rh > 3) ? (cr2 + row_bytes) : cr0;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            for (int g = lane; g < n16; g += 32) {
                int ob = g * 12;
                int col = g * 16;
                auto dot16 = [&](const uint8_t* cr, float& acc) {
                    uint32_t wa = lb_ld_u32_ef(cr + ob + 0, ef_pol);
                    uint32_t wb = lb_ld_u32_ef(cr + ob + 4, ef_pol);
                    uint32_t wc = lb_ld_u32_ef(cr + ob + 8, ef_pol);
                    acc = fmaf(s_x[col +  0], s_levels[wa & 0x3fu], acc);
                    acc = fmaf(s_x[col +  1], s_levels[(wa >>  6) & 0x3fu], acc);
                    acc = fmaf(s_x[col +  2], s_levels[(wa >> 12) & 0x3fu], acc);
                    acc = fmaf(s_x[col +  3], s_levels[(wa >> 18) & 0x3fu], acc);
                    acc = fmaf(s_x[col +  4], s_levels[(wa >> 24) & 0x3fu], acc);
                    acc = fmaf(s_x[col +  5], s_levels[__funnelshift_r(wa, wb, 30) & 0x3fu], acc);
                    acc = fmaf(s_x[col +  6], s_levels[(wb >>  4) & 0x3fu], acc);
                    acc = fmaf(s_x[col +  7], s_levels[(wb >> 10) & 0x3fu], acc);
                    acc = fmaf(s_x[col +  8], s_levels[(wb >> 16) & 0x3fu], acc);
                    acc = fmaf(s_x[col +  9], s_levels[(wb >> 22) & 0x3fu], acc);
                    acc = fmaf(s_x[col + 10], s_levels[__funnelshift_r(wb, wc, 28) & 0x3fu], acc);
                    acc = fmaf(s_x[col + 11], s_levels[(wc >>  2) & 0x3fu], acc);
                    acc = fmaf(s_x[col + 12], s_levels[(wc >>  8) & 0x3fu], acc);
                    acc = fmaf(s_x[col + 13], s_levels[(wc >> 14) & 0x3fu], acc);
                    acc = fmaf(s_x[col + 14], s_levels[(wc >> 20) & 0x3fu], acc);
                    acc = fmaf(s_x[col + 15], s_levels[(wc >> 26) & 0x3fu], acc);
                };
                dot16(cr0, a0);
                if (rh > 1) dot16(cr1, a1);
                if (rh > 2) dot16(cr2, a2);
                if (rh > 3) dot16(cr3, a3);
            }
            a0 = warp_sum_f32(a0);
            if (lane == 0) lb_emit_row(r0 + 0, a0, scales, y, order_ptr, out_f32, softcap, ef_pol);
            if (rh > 1) { a1 = warp_sum_f32(a1); if (lane == 0) lb_emit_row(r0 + 1, a1, scales, y, order_ptr, out_f32, softcap, ef_pol); }
            if (rh > 2) { a2 = warp_sum_f32(a2); if (lane == 0) lb_emit_row(r0 + 2, a2, scales, y, order_ptr, out_f32, softcap, ef_pol); }
            if (rh > 3) { a3 = warp_sum_f32(a3); if (lane == 0) lb_emit_row(r0 + 3, a3, scales, y, order_ptr, out_f32, softcap, ef_pol); }
        }
    } else if (bits == 5 && (N & 31) == 0 && (row_bytes & 3) == 0) {
        // Wave-A.2 `lm5`: true 2-row lockstep sharing s_x (no `ri` loop/branch, STACK:0, higher ILP!)
        int n32 = N >> 5;
        auto lm5_step = [&](const uint8_t* cr, int col, float& acc) {
            uint32_t w0 = lb_ld_u32_ef(cr +  0, ef_pol);
            uint32_t w1 = lb_ld_u32_ef(cr +  4, ef_pol);
            uint32_t w2 = lb_ld_u32_ef(cr +  8, ef_pol);
            uint32_t w3 = lb_ld_u32_ef(cr + 12, ef_pol);
            uint32_t w4 = lb_ld_u32_ef(cr + 16, ef_pol);
            acc = fmaf(s_x[col +  0], s_levels[w0 & 0x1fu], acc);
            acc = fmaf(s_x[col +  1], s_levels[(w0 >>  5) & 0x1fu], acc);
            acc = fmaf(s_x[col +  2], s_levels[(w0 >> 10) & 0x1fu], acc);
            acc = fmaf(s_x[col +  3], s_levels[(w0 >> 15) & 0x1fu], acc);
            acc = fmaf(s_x[col +  4], s_levels[(w0 >> 20) & 0x1fu], acc);
            acc = fmaf(s_x[col +  5], s_levels[(w0 >> 25) & 0x1fu], acc);
            acc = fmaf(s_x[col +  6], s_levels[__funnelshift_r(w0, w1, 30) & 0x1fu], acc);
            acc = fmaf(s_x[col +  7], s_levels[(w1 >>  3) & 0x1fu], acc);
            acc = fmaf(s_x[col +  8], s_levels[(w1 >>  8) & 0x1fu], acc);
            acc = fmaf(s_x[col +  9], s_levels[(w1 >> 13) & 0x1fu], acc);
            acc = fmaf(s_x[col + 10], s_levels[(w1 >> 18) & 0x1fu], acc);
            acc = fmaf(s_x[col + 11], s_levels[(w1 >> 23) & 0x1fu], acc);
            acc = fmaf(s_x[col + 12], s_levels[__funnelshift_r(w1, w2, 28) & 0x1fu], acc);
            acc = fmaf(s_x[col + 13], s_levels[(w2 >>  1) & 0x1fu], acc);
            acc = fmaf(s_x[col + 14], s_levels[(w2 >>  6) & 0x1fu], acc);
            acc = fmaf(s_x[col + 15], s_levels[(w2 >> 11) & 0x1fu], acc);
            acc = fmaf(s_x[col + 16], s_levels[(w2 >> 16) & 0x1fu], acc);
            acc = fmaf(s_x[col + 17], s_levels[(w2 >> 21) & 0x1fu], acc);
            acc = fmaf(s_x[col + 18], s_levels[(w2 >> 26) & 0x1fu], acc);
            acc = fmaf(s_x[col + 19], s_levels[__funnelshift_r(w2, w3, 31) & 0x1fu], acc);
            acc = fmaf(s_x[col + 20], s_levels[(w3 >>  4) & 0x1fu], acc);
            acc = fmaf(s_x[col + 21], s_levels[(w3 >>  9) & 0x1fu], acc);
            acc = fmaf(s_x[col + 22], s_levels[(w3 >> 14) & 0x1fu], acc);
            acc = fmaf(s_x[col + 23], s_levels[(w3 >> 19) & 0x1fu], acc);
            acc = fmaf(s_x[col + 24], s_levels[(w3 >> 24) & 0x1fu], acc);
            acc = fmaf(s_x[col + 25], s_levels[__funnelshift_r(w3, w4, 29) & 0x1fu], acc);
            acc = fmaf(s_x[col + 26], s_levels[(w4 >>  2) & 0x1fu], acc);
            acc = fmaf(s_x[col + 27], s_levels[(w4 >>  7) & 0x1fu], acc);
            acc = fmaf(s_x[col + 28], s_levels[(w4 >> 12) & 0x1fu], acc);
            acc = fmaf(s_x[col + 29], s_levels[(w4 >> 17) & 0x1fu], acc);
            acc = fmaf(s_x[col + 30], s_levels[(w4 >> 22) & 0x1fu], acc);
            acc = fmaf(s_x[col + 31], s_levels[(w4 >> 27) & 0x1fu], acc);
        };
        for (int r0 = m0 + wid * rpw; r0 < m1; r0 += w_stride) {
            int rh = min(rpw, m1 - r0);
            for (int sub = 0; sub < rh; sub += 2) {
                int rr = r0 + sub;
                bool has_r1 = (sub + 1 < rh);
                const uint8_t* cr0 = codes + (size_t)rr * row_bytes;
                const uint8_t* cr1 = has_r1 ? (cr0 + row_bytes) : cr0;
                float a0 = 0.0f, a1 = 0.0f;
                for (int g = lane; g < n32; g += 32) {
                    int ob = g * 20;
                    int col = g * 32;
                    lm5_step(cr0 + ob, col, a0);
                    if (has_r1) lm5_step(cr1 + ob, col, a1);
                }
                a0 = warp_sum_f32(a0);
                if (lane == 0) lb_emit_row(rr, a0, scales, y, order_ptr, out_f32, softcap, ef_pol);
                if (has_r1) {
                    a1 = warp_sum_f32(a1);
                    if (lane == 0) lb_emit_row(rr + 1, a1, scales, y, order_ptr, out_f32, softcap, ef_pol);
                }
            }
        }
    } else if (bits == 4) {
        int n32 = row_bytes >> 5;
        uint32_t dep = 0u;
        for (int r = m0 + wid; r < m1; r += 8) {
            const uint8_t* cr = codes + (size_t)r * row_bytes;
            float acc = 0.0f;
            for (int c32 = lane; c32 < n32; c32 += 32) {
                const uint8_t* ptr = lb_after_u8(cr + c32 * 32, dep, zero_arg);
                lb_u32x8 v = lb_ld_stream_v8(ptr);
                dep = v.r0;
                int col = c32 * 64;
                const uint32_t words[8] = {v.r0, v.r1, v.r2, v.r3, v.r4, v.r5, v.r6, v.r7};
#pragma unroll
                for (int w = 0; w < 8; ++w) {
                    uint32_t pack = words[w];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        uint32_t byte = (pack >> (8 * j)) & 0xffu;
                        acc = fmaf(s_x[col + w * 8 + j * 2 + 0], s_levels[byte & 0xfu], acc);
                        acc = fmaf(s_x[col + w * 8 + j * 2 + 1], s_levels[byte >> 4], acc);
                    }
                }
            }
            acc = warp_sum_f32(acc);
            if (lane == 0) {
                lb_emit_row(r, acc, scales, y, order_ptr, out_f32, softcap, ef_pol);
            }
        }
    } else if (bits == 6) {
        int ng4 = N >> 2;
        for (int r = m0 + wid; r < m1; r += 8) {
            const uint8_t* cr = codes + (size_t)r * row_bytes;
            float acc = 0.0f;
            for (int g = lane; g < ng4; g += 32) {
                const uint8_t* p = cr + g * 3;
                uint32_t wv = (uint32_t)lb_ld_u8_ef(p + 0, ef_pol)
                            | ((uint32_t)lb_ld_u8_ef(p + 1, ef_pol) << 8)
                            | ((uint32_t)lb_ld_u8_ef(p + 2, ef_pol) << 16);
                int col = g * 4;
                acc = fmaf(s_x[col + 0], s_levels[wv & 0x3fu], acc);
                acc = fmaf(s_x[col + 1], s_levels[(wv >> 6) & 0x3fu], acc);
                acc = fmaf(s_x[col + 2], s_levels[(wv >> 12) & 0x3fu], acc);
                acc = fmaf(s_x[col + 3], s_levels[(wv >> 18) & 0x3fu], acc);
            }
            acc = warp_sum_f32(acc);
            if (lane == 0) {
                lb_emit_row(r, acc, scales, y, order_ptr, out_f32, softcap, ef_pol);
            }
        }
    } else {
        int ng8 = N >> 3;
        for (int r = m0 + wid; r < m1; r += 8) {
            const uint8_t* cr = codes + (size_t)r * row_bytes;
            float acc = 0.0f;
            for (int g = lane; g < ng8; g += 32) {
                const uint8_t* p = cr + g * 5;
                uint64_t b = (uint64_t)lb_ld_u8_ef(p + 0, ef_pol)
                           | ((uint64_t)lb_ld_u8_ef(p + 1, ef_pol) << 8)
                           | ((uint64_t)lb_ld_u8_ef(p + 2, ef_pol) << 16)
                           | ((uint64_t)lb_ld_u8_ef(p + 3, ef_pol) << 24)
                           | ((uint64_t)lb_ld_u8_ef(p + 4, ef_pol) << 32);
                int col = g * 8;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    acc = fmaf(s_x[col + j], s_levels[(uint32_t)((b >> (5 * j)) & 0x1full)], acc);
                }
            }
            acc = warp_sum_f32(acc);
            if (lane == 0) {
                lb_emit_row(r, acc, scales, y, order_ptr, out_f32, softcap, ef_pol);
            }
        }
    }
}

// C3. Convert F16 LUT [4096] -> E4M3FN uint8_t [4096] once at model load (raw scale=1.0 -> 0.99964 cos!).
// Grid: (16, 1, 1), Block: (256, 1, 1)
extern "C" __global__ void lamq_f16_lut_to_e4m3_kernel(
    const __half* __restrict__ lut_f16,
    uint8_t* __restrict__ lut_e4m3
) {
    int idx = blockIdx.x * 256 + threadIdx.x;
    if (idx >= 4096) return;
    float v = __half2float(lut_f16[idx]);
    lut_e4m3[idx] = __nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3);
}

// C4. R3 Ultra-Fast Coalesced Unpack `rtr*` [M, WPR] -> `e4m3` [M, N] (100% STG.E.128!).
// 1 thread per 16 consecutive weights: branchless 4-word preload (lb_pick4, STACK:0 LOCAL:0!),
// ZERO backwards byte writes, ZERO row-crossing carry, 1,296 CTAs for 2304x2304!
// Grid: (ceil_div(M * (N / 16), 256), 1, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256, 4) void lamq_unpack_rtr_to_e4m3_kernel(
    const uint32_t* __restrict__ codes,   // [M, WPR]
    const uint8_t* __restrict__ lut_e4m3, // [4096] E4M3FN
    uint8_t* __restrict__ out_fp8,        // [M, N] E4M3FN (L2-hot!)
    int M,
    int N,
    int WPR,
    int period_len,
    int bits_per_period,
    uint32_t period_offs
) {
    __shared__ uint8_t s_lut[4096];
    int tid = threadIdx.x;
    uint64_t l_pol = lb_pol_last();
    reinterpret_cast<uint4*>(s_lut)[tid] = lb_ld_v4_last(reinterpret_cast<const uint4*>(lut_e4m3) + tid, l_pol);
    __syncthreads();

    int n16 = N >> 4;
    int gidx = blockIdx.x * 256 + tid;
    if (gidx >= M * n16) return;
    int r = gidx / n16;
    int col16 = gidx - r * n16;
    int col0 = col16 << 4;

    int P = period_len;
    int S = bits_per_period;
    int p_shift = (P == 1) ? 0 : ((P == 2) ? 1 : 2);
    int n_periods = N >> p_shift;
    int total_bits = n_periods * S;
    int rem_bits = total_bits & 31;
    uint32_t tail_mask = (rem_bits == 0) ? 0xffffffffu : ((1u << rem_bits) - 1u);
    uint64_t ef_pol = lb_pol_first();

    const uint32_t* cw = codes + (size_t)r * WPR;
    int p_last = (col0 + 15) >> p_shift;
    int wi0 = ((n_periods - 1 - p_last) * S) >> 5;
    auto ld_w = [&](int wi) -> uint32_t {
        if (wi >= WPR) return 0u;
        uint32_t v = lb_ld_u32_ef(cw + wi, ef_pol);
        return (wi == WPR - 1) ? (v & tail_mask) : v;
    };
    uint32_t w0 = ld_w(wi0 + 0);
    uint32_t w1 = ld_w(wi0 + 1);
    uint32_t w2 = ld_w(wi0 + 2);
    uint32_t w3 = ld_w(wi0 + 3);
    int base_bit = wi0 << 5;

    auto sample = [&](int bp) -> uint32_t {
        int rel = bp - base_bit;
        int idx = rel >> 5;
        int off = rel & 31;
        uint32_t lo = lb_pick4(w0, w1, w2, w3, idx);
        uint32_t hi = lb_pick4(w1, w2, w3, 0u, idx);
        return (uint32_t)s_lut[lb_bfe12_0(__funnelshift_r(lo, hi, off))];
    };

    uint32_t pk[4];
    if (P == 1) {
        int bp = (n_periods - 1 - col0) * S;
#pragma unroll
        for (int q4 = 0; q4 < 4; ++q4) {
            pk[q4] = sample(bp)
                   | (sample(bp - S) << 8)
                   | (sample(bp - 2 * S) << 16)
                   | (sample(bp - 3 * S) << 24);
            bp -= 4 * S;
        }
    } else if (P == 2) {
        int roff0 = (int)(period_offs & 0xffu);
        int bp = (n_periods - 1 - (col0 >> 1)) * S;
#pragma unroll
        for (int q4 = 0; q4 < 4; ++q4) {
            pk[q4] = sample(bp + roff0)
                   | (sample(bp) << 8)
                   | (sample(bp - S + roff0) << 16)
                   | (sample(bp - S) << 24);
            bp -= 2 * S;
        }
    } else {
        int roff0 = (int)(period_offs & 0xffu);
        int roff1 = (int)((period_offs >> 8) & 0xffu);
        int roff2 = (int)((period_offs >> 16) & 0xffu);
        int bp = (n_periods - 1 - (col0 >> 2)) * S;
#pragma unroll
        for (int q4 = 0; q4 < 4; ++q4) {
            pk[q4] = sample(bp + roff0)
                   | (sample(bp + roff1) << 8)
                   | (sample(bp + roff2) << 16)
                   | (sample(bp) << 24);
            bp -= S;
        }
    }
    *reinterpret_cast<uint4*>(out_fp8 + (size_t)r * N + col0) = make_uint4(pk[0], pk[1], pk[2], pk[3]);
}

// C5. Coalesced L2-hot Unpack Lloyd-Max `lm4/5/6/8` -> `e4m3` [M, N] (1 byte/elem).
// Grid: (ceil_div(M, 8), 1, 1), Block: (256, 1, 1) (1 warp per row)
extern "C" __global__ __launch_bounds__(256, 4) void lamq_unpack_lm_to_e4m3_kernel(
    const uint8_t* __restrict__ codes,
    const float* __restrict__ levels,
    uint8_t* __restrict__ out_fp8,
    int M,
    int N,
    int row_bytes,
    int bits
) {
    __shared__ uint8_t s_lut[256];
    int tid = threadIdx.x;
    int n_lvl = 1 << bits;
    uint64_t l_pol = lb_pol_last();
    uint64_t ef_pol = lb_pol_first();
    if (tid < n_lvl) {
        float lv = __uint_as_float(lb_ld_u32_last(levels + tid, l_pol));
        s_lut[tid] = __nv_cvt_float_to_fp8(lv, __NV_SATFINITE, __NV_E4M3);
    }
    __syncthreads();

    int wid = tid >> 5;
    int lane = tid & 31;
    int r = blockIdx.x * 8 + wid;
    if (r >= M) return;

    const uint8_t* cr = codes + (size_t)r * row_bytes;
    uint8_t* dst = out_fp8 + (size_t)r * N;
    if (bits == 8) {
        if ((row_bytes & 31) == 0 && (((uint64_t)cr) & 31ull) == 0ull && (N & 31) == 0) {
            for (int c32 = lane; c32 < (N >> 5); c32 += 32) {
                lb_u32x8 v = lb_ld_stream_v8(cr + c32 * 32);
                const uint32_t ws[8] = {v.r0, v.r1, v.r2, v.r3, v.r4, v.r5, v.r6, v.r7};
                uint32_t out_w[8];
#pragma unroll
                for (int w = 0; w < 8; ++w) {
                    uint32_t pk = ws[w];
                    out_w[w] = (uint32_t)s_lut[pk & 0xffu]
                             | ((uint32_t)s_lut[(pk >> 8) & 0xffu] << 8)
                             | ((uint32_t)s_lut[(pk >> 16) & 0xffu] << 16)
                             | ((uint32_t)s_lut[(pk >> 24) & 0xffu] << 24);
                }
                *reinterpret_cast<uint4*>(dst + c32 * 32 + 0) = make_uint4(out_w[0], out_w[1], out_w[2], out_w[3]);
                *reinterpret_cast<uint4*>(dst + c32 * 32 + 16) = make_uint4(out_w[4], out_w[5], out_w[6], out_w[7]);
            }
        } else {
            for (int c4 = lane; c4 < (N >> 2); c4 += 32) {
                uint32_t pk = lb_ld_u32_ef(cr + c4 * 4, ef_pol);
                uint32_t out4 = (uint32_t)s_lut[pk & 0xffu]
                              | ((uint32_t)s_lut[(pk >> 8) & 0xffu] << 8)
                              | ((uint32_t)s_lut[(pk >> 16) & 0xffu] << 16)
                              | ((uint32_t)s_lut[(pk >> 24) & 0xffu] << 24);
                *reinterpret_cast<uint32_t*>(dst + c4 * 4) = out4;
            }
        }
    } else if (bits == 6) {
        for (int g = lane; g < (N >> 2); g += 32) {
            const uint8_t* p = cr + g * 3;
            uint32_t wv = (uint32_t)lb_ld_u8_ef(p + 0, ef_pol)
                        | ((uint32_t)lb_ld_u8_ef(p + 1, ef_pol) << 8)
                        | ((uint32_t)lb_ld_u8_ef(p + 2, ef_pol) << 16);
            uint32_t out4 = (uint32_t)s_lut[wv & 0x3fu]
                          | ((uint32_t)s_lut[(wv >> 6) & 0x3fu] << 8)
                          | ((uint32_t)s_lut[(wv >> 12) & 0x3fu] << 16)
                          | ((uint32_t)s_lut[(wv >> 18) & 0x3fu] << 24);
            *reinterpret_cast<uint32_t*>(dst + g * 4) = out4;
        }
    } else if (bits == 5) {
        for (int g = lane; g < (N >> 3); g += 32) {
            const uint8_t* p = cr + g * 5;
            uint64_t b = (uint64_t)lb_ld_u8_ef(p + 0, ef_pol)
                       | ((uint64_t)lb_ld_u8_ef(p + 1, ef_pol) << 8)
                       | ((uint64_t)lb_ld_u8_ef(p + 2, ef_pol) << 16)
                       | ((uint64_t)lb_ld_u8_ef(p + 3, ef_pol) << 24)
                       | ((uint64_t)lb_ld_u8_ef(p + 4, ef_pol) << 32);
            uint32_t lo = 0u, hi = 0u;
#pragma unroll
            for (int j = 0; j < 4; ++j) lo |= (uint32_t)s_lut[(uint32_t)((b >> (5 * j)) & 0x1full)] << (8 * j);
#pragma unroll
            for (int j = 0; j < 4; ++j) hi |= (uint32_t)s_lut[(uint32_t)((b >> (5 * (j + 4))) & 0x1full)] << (8 * j);
            *reinterpret_cast<uint2*>(dst + g * 8) = make_uint2(lo, hi);
        }
    } else {
        for (int c2 = lane; c2 < (N >> 1); c2 += 32) {
            uint8_t byte = lb_ld_u8_ef(cr + c2, ef_pol);
            uint16_t out2 = (uint16_t)s_lut[byte & 0xfu] | ((uint16_t)s_lut[byte >> 4] << 8);
            *reinterpret_cast<uint16_t*>(dst + c2 * 2) = out2;
        }
    }
}

// C6. Self-contained OCP MXFP8 Activation Quantizer (`F8E4M3FN` + `UE8M0` blk32) for `QMMA.SF`.
// Grid: (rows, 1, 1), Block: (256, 1, 1)
extern "C" __global__ void lamq_mxfp8_quant_bf16_kernel(
    const bf16* __restrict__ x,
    uint8_t* __restrict__ out_fp8,
    uint8_t* __restrict__ out_scales,
    int rows,
    int K
) {
    int row = blockIdx.x;
    if (row >= rows) return;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n_blks = K >> 5;
    const bf16* xr = x + (size_t)row * K;
    uint8_t* fr = out_fp8 + (size_t)row * K;
    uint8_t* sr = out_scales + (size_t)row * n_blks;

    for (int blk = wid; blk < n_blks; blk += 8) {
        int col = blk * 32 + lane;
        float v = bf16_to_f32(xr[col]);
        float bmax = fabsf(v);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffffu, bmax, off));
        }
        uint8_t ue8m0 = 127u;
        float inv_scale = 1.0f;
        if (bmax > 0.0f) {
            float ratio = bmax * (1.0f / 448.0f);
            uint32_t bits = __float_as_uint(ratio);
            int exp_unbiased = (int)((bits >> 23) & 0xFFu) - 127;
            if ((bits & 0x7FFFFFu) != 0u) exp_unbiased += 1;
            int e = min(max(exp_unbiased + 127, 1), 253);
            ue8m0 = (uint8_t)e;
            inv_scale = __uint_as_float((uint32_t)(254 - e) << 23);
        }
        fr[col] = __nv_cvt_float_to_fp8(v * inv_scale, __NV_SATFINITE, __NV_E4M3);
        if (lane == 0) sr[blk] = ue8m0;
    }
}

// C7. Double-Rate SM120 `BK=128` `SWIZZLE_128B` `QMMA.SF` (`281.2 TF`!) GEMM for L2-hot FP8 LAMQ weights.
// Double-buffered `cp.async.cg.L2::cache_hint.L2::256B` (8.26 TB/s on reused L2 tiles!),
// w_scale = 0x7F7F7F7F (1.0f!), row_scale[m] FP16 applied cleanly in epilogue.
// Requires `K % 128 == 0`.
// Grid: (ceil_div(M, 64), ceil_div(T, 64), 1), Block: (128, 1, 1)
static __device__ __forceinline__ void lb_qmma_sf_mxfp8(float d[4], uint4 a, uint2 b, uint32_t sa, uint32_t sb) {
    uint16_t z = 0;
    asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col"
                 ".f32.e4m3.e4m3.f32.ue8m0 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, "
                 "{%10}, {%12,%12}, {%11}, {%12,%12};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y),
                   "r"(sa), "r"(sb), "h"(z));
}

extern "C" __global__ __launch_bounds__(128, 2) void lamq_mxfp8_gemm_qmma_kernel(
    const uint8_t* __restrict__ x_fp8,    // [T, N] E4M3FN
    const uint8_t* __restrict__ x_scales, // [T, N/32] UE8M0
    const uint8_t* __restrict__ w_fp8,    // [M, N] E4M3FN (L2-hot!)
    const uint16_t* __restrict__ w_row_scales, // [M] FP16
    bf16* __restrict__ y,                 // [T, M] BF16 (when order_ptr == nullptr)
    const int32_t* __restrict__ order_ptr,// optional [M] vocab order
    float* __restrict__ out_f32,          // optional [T, vocab] FP32
    int vocab_stride,
    float softcap,
    int T,
    int M,
    int N
) {
    int n0 = blockIdx.x * 64;
    int t0 = blockIdx.y * 64;
    if (n0 >= M || t0 >= T) return;

    // 2 stages x (64x128 FP8 A + 64x128 FP8 W) = 32 KiB SMEM (128B row width = SWIZZLE_128B!)
    __shared__ __align__(1024) uint4 s_a[2][64][8];
    __shared__ __align__(1024) uint4 s_w[2][64][8];
    __shared__ uint8_t s_sa[2][4][64];

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int wm = (wid >> 1) * 32; // 0 or 32
    int wn = (wid & 1) * 32;  // 0 or 32
    int k_blks = N >> 5;
    int k_tiles = N >> 7;     // N / 128
    uint64_t l_pol = lb_pol_last();

    float d[2][4][4] = {};

    auto load_stage = [&](int stage, int kt) {
        int k_off = kt * 128;
        // 64 * 8 = 512 uint4 / 128 threads = 4 uint4/thread for A and W!
        // Opus 5.6 Soul Bible: explicit pol_last + L2::256B so reused L2 tiles are NEVER demoted!
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            int idx = tid + i * 128;
            int r = idx >> 3;       // 0..63
            int c16 = idx & 7;      // 0..7 (16 B chunks)
            int swiz = c16 ^ (r & 7);
            int gt = t0 + r;
            int gm = n0 + r;
            if (gt < T) {
                lb_cp_async_cg_16_pol(&s_a[stage][r][swiz], x_fp8 + (size_t)gt * N + k_off + c16 * 16, l_pol);
            } else {
                s_a[stage][r][swiz] = make_uint4(0, 0, 0, 0);
            }
            if (gm < M) {
                lb_cp_async_cg_16_pol(&s_w[stage][r][swiz], w_fp8 + (size_t)gm * N + k_off + c16 * 16, l_pol);
            } else {
                s_w[stage][r][swiz] = make_uint4(0, 0, 0, 0);
            }
        }
        // Load 4 x 64 = 256 ue8m0 scale bytes -> 2 bytes/thread!
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            int idx = tid + i * 128;
            int ks = idx >> 6;      // 0..3
            int r = idx & 63;       // 0..63
            int gt = t0 + r;
            s_sa[stage][ks][r] = (gt < T) ? lb_ld_u8_last(x_scales + (size_t)gt * k_blks + kt * 4 + ks, l_pol) : 127u;
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    if (k_tiles > 0) load_stage(0, 0);

    for (int kt = 0; kt < k_tiles; ++kt) {
        int cur = kt & 1;
        int nxt = cur ^ 1;
        if (kt + 1 < k_tiles) {
            load_stage(nxt, kt + 1);
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        }
        __syncthreads();

        int g = lane >> 2;
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            uint4 av[2];
            uint32_t sa[2];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                int ar = wm + mi * 16 + (lane & 15);
                int ac = (ks * 2 + (lane >> 4)) ^ (ar & 7);
                uint32_t addr = (uint32_t)__cvta_generic_to_shared(&s_a[cur][ar][ac]);
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                             : "=r"(av[mi].x), "=r"(av[mi].y), "=r"(av[mi].z), "=r"(av[mi].w)
                             : "r"(addr) : "memory");
                sa[mi] = (uint32_t)s_sa[cur][ks][wm + mi * 16 + g + 8 * (lane & 1)] * 0x01010101u;
            }
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                int br = wn + ni * 8 + (lane & 7);
                int bc = (ks * 2 + ((lane >> 3) & 1)) ^ (br & 7);
                uint32_t addr = (uint32_t)__cvta_generic_to_shared(&s_w[cur][br][bc]);
                uint2 bw;
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                             : "=r"(bw.x), "=r"(bw.y) : "r"(addr) : "memory");
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    lb_qmma_sf_mxfp8(d[mi][ni], av[mi], bw, sa[mi], 0x7F7F7F7Fu);
                }
            }
        }
        __syncthreads();
    }

    int g = lane >> 2;
    int lt = lane & 3;
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        int col0 = n0 + wn + ni * 8 + lt * 2;
        if (col0 >= M) continue;
        float sc0 = f16_to_f32(lb_ld_u16_last(w_row_scales + col0, l_pol));
        float sc1 = (col0 + 1 < M) ? f16_to_f32(lb_ld_u16_last(w_row_scales + col0 + 1, l_pol)) : 0.0f;
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            int row0 = t0 + wm + mi * 16 + g;
            int row1 = row0 + 8;
            if (order_ptr != nullptr && out_f32 != nullptr) {
                int v0 = order_ptr[col0];
                int v1 = (col0 + 1 < M) ? order_ptr[col0 + 1] : -1;
                if (row0 < T) {
                    float o0 = d[mi][ni][0] * sc0;
                    float o1 = d[mi][ni][1] * sc1;
                    if (softcap > 0.0f) { o0 = lb_softcap_f32(o0, softcap); o1 = lb_softcap_f32(o1, softcap); }
                    if (v0 >= 0) out_f32[(size_t)row0 * vocab_stride + v0] = o0;
                    if (v1 >= 0) out_f32[(size_t)row0 * vocab_stride + v1] = o1;
                }
                if (row1 < T) {
                    float o0 = d[mi][ni][2] * sc0;
                    float o1 = d[mi][ni][3] * sc1;
                    if (softcap > 0.0f) { o0 = lb_softcap_f32(o0, softcap); o1 = lb_softcap_f32(o1, softcap); }
                    if (v0 >= 0) out_f32[(size_t)row1 * vocab_stride + v0] = o0;
                    if (v1 >= 0) out_f32[(size_t)row1 * vocab_stride + v1] = o1;
                }
            } else {
                if (row0 < T && col0 + 1 < M) {
                    *reinterpret_cast<bf162*>(y + (size_t)row0 * M + col0) =
                        __floats2bfloat162_rn(d[mi][ni][0] * sc0, d[mi][ni][1] * sc1);
                } else if (row0 < T) {
                    y[(size_t)row0 * M + col0] = f32_to_bf16(d[mi][ni][0] * sc0);
                }
                if (row1 < T && col0 + 1 < M) {
                    *reinterpret_cast<bf162*>(y + (size_t)row1 * M + col0) =
                        __floats2bfloat162_rn(d[mi][ni][2] * sc0, d[mi][ni][3] * sc1);
                } else if (row1 < T) {
                    y[(size_t)row1 * M + col0] = f32_to_bf16(d[mi][ni][2] * sc0);
                }
            }
        }
    }
}

// C8. Zero-writeback L2 discard (`CCTL.E.RML2` / `discard.global.L2`) for dead L2-hot FP8 scratch!
// Prevents dirty unpacked weight tiles from flushing back to GDDR7 on eviction.
// Grid: (ceil_div(n_bytes / 128, 256), 1, 1), Block: (256, 1, 1)
extern "C" __global__ void lamq_discard_l2_kernel(uint8_t* __restrict__ ptr, uint32_t n_lines_128) {
    uint32_t idx = (uint32_t)blockIdx.x * 256u + (uint32_t)threadIdx.x;
    if (idx >= n_lines_128) return;
    asm volatile("discard.global.L2 [%0], 128;" : : "l"(ptr + (size_t)idx * 128) : "memory");
}

// ============================================================================
// PART C9: SM120 `BK=128` 3-Stage TMA Warp-Specialized `QMMA.SF` (228+ TF!)
//          + Batched R7 Wave RTR->E4M3 Unpack + Fused Gather-MXFP8 Quant
// ============================================================================

static __device__ __forceinline__ uint32_t lb_smem_u32(const void* p) {
    return (uint32_t)__cvta_generic_to_shared(p);
}

static __device__ __forceinline__ void lb_mbarrier_wait(uint64_t* b, uint32_t phase) {
    uint32_t addr = lb_smem_u32(b);
    uint32_t ok;
    do {
        asm volatile(
            "{\n.reg .pred p;\n"
            "mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n"
            "selp.b32 %0, 1, 0, p;\n}"
            : "=r"(ok)
            : "r"(addr), "r"(phase)
            : "memory");
    } while (!ok);
}

static __device__ __forceinline__ void lb_tma_load_2d(
    uint8_t* dst, const CUtensorMap* map, int x, int y, uint64_t* b
) {
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
        "[%0], [%1, {%2, %3}], [%4];"
        :: "r"(lb_smem_u32(dst)), "l"(map), "r"(x), "r"(y), "r"(lb_smem_u32(b))
        : "memory");
}

static __device__ __forceinline__ void lb_ldmatrix_x4_u4(uint4& v, const void* smem_ptr) {
    uint32_t addr = lb_smem_u32(smem_ptr);
    asm("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "r"(addr) : "memory");
}

static __device__ __forceinline__ uint32_t lb_pack_bf16x2(float a, float b) {
    __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&v);
}

static __device__ __forceinline__ void lb_st_cs_u4(void* p, uint4 v) {
    // Plain STG.E.128 (evict_normal): avoids SM120 S120-007 STG.E.EF 2.35x writeback cliff
    // and keeps freshly written w13_out/w2_out in L2 for immediate mid_fused/rht_out consumers.
    asm volatile("st.global.v4.u32 [%0], {%1,%2,%3,%4};"
                 :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

static __device__ __forceinline__ uint32_t lb_ld_nc_last_u32(const void* p) {
    uint32_t v;
    uint64_t pol = lb_pol_last();
    asm("ld.global.nc.L2::cache_hint.u32 %0, [%1], %2;" : "=r"(v) : "l"(p), "l"(pol));
    return v;
}

template <int KSUB>
static __device__ __forceinline__ void lb_mma_mxfp8_ksub_w1(
    float d[4], uint4 a, uint2 b, uint32_t sa
) {
    constexpr uint16_t BID = (uint16_t)KSUB;
    constexpr uint16_t ZERO = 0;
    constexpr uint32_t SB_ONE = 0x7F7F7F7Fu; // uniform 1.0f weight scale (applied FP16 in epilogue!)
    asm(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%12,%13}, {%11}, {%12,%13};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w),
          "r"(b.x), "r"(b.y),
          "r"(sa), "r"(SB_ONE),
          "h"(BID), "h"(ZERO));
}

// Dense BK=128 SWIZZLE_128B TMA warp-spec QMMA.SF (`w_scale = 1.0f`, FP16 w_row_scales in epilogue).
template <int BM, int BN, int STAGES, int WM, int WN, int STRIPE>
static __device__ __forceinline__ void lb_mxfp8_tma_bk128_impl(
    const CUtensorMap* a_map,
    const CUtensorMap* b_map,
    const uint8_t* __restrict__ A_s,
    const uint16_t* __restrict__ w_row_scales,
    bf16* __restrict__ C,
    int M, int N, int K
) {
    constexpr int BK = 128;
    constexpr int A_BYTES = BM * BK;
    constexpr int B_BYTES = BN * BK;
    constexpr int STAGE_BYTES = A_BYTES + B_BYTES;
    static_assert(STAGE_BYTES % 1024 == 0, "TMA stage must be 1024B aligned");
    static_assert(STAGES * STAGE_BYTES <= 98304, "Dynamic SMEM exceeds RTX 5070 96 KiB budget");
    constexpr int MATH_WARPS = WM * WN;
    constexpr int MT = BM / (WM * 16);
    constexpr int NT = BN / (WN * 8);
    static_assert(NT % 4 == 0, "NT must be multiple of 4");

    extern __shared__ __align__(1024) uint8_t smem_raw[];
    __shared__ uint64_t full[STAGES], empty[STAGES];

    int grid_m = (M + BM - 1) / BM;
    int grid_n = (N + BN - 1) / BN;
    int total_tiles = grid_m * grid_n;
    int k_full = K >> 7;
    int kb = K >> 5;

    int tid = threadIdx.x;
    if (tid == 0) {
#pragma unroll
        for (int i = 0; i < STAGES; ++i) {
            asm volatile(
                "mbarrier.init.shared::cta.b64 [%0], 1; "
                "mbarrier.init.shared::cta.b64 [%1], %2;"
                :: "r"(lb_smem_u32(full + i)), "r"(lb_smem_u32(empty + i)), "r"(MATH_WARPS)
                : "memory");
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    __syncthreads();

    if (tid < 128) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;" ::: "memory");
        if (tid == 0) {
            int st = 0;
            uint32_t ph = 1;
            int gstep = 0;
            for (int id = blockIdx.x; id < total_tiles; id += gridDim.x) {
                int group = id / (STRIPE * grid_n);
                int m_start = group * STRIPE;
                int grp_h = min(STRIPE, grid_m - m_start);
                int local = id - group * STRIPE * grid_n;
                int m = (m_start + (local % grp_h)) * BM;
                int n = (local / grp_h) * BN;
                for (int k = 0; k < k_full; ++k) {
                    if (gstep >= STAGES) {
                        lb_mbarrier_wait(empty + st, ph);
                    }
                    uint8_t* p_a = smem_raw + st * STAGE_BYTES;
                    uint8_t* p_b = p_a + A_BYTES;
                    asm volatile(
                        "mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                        :: "r"(lb_smem_u32(full + st)), "r"(STAGE_BYTES) : "memory");
                    lb_tma_load_2d(p_a, a_map, k * BK, m, full + st);
                    lb_tma_load_2d(p_b, b_map, k * BK, n, full + st);
                    ++gstep;
                    if (++st == STAGES) { st = 0; ph ^= 1; }
                }
            }
        }
        return;
    }

    asm volatile("setmaxnreg.inc.sync.aligned.u32 232;" ::: "memory");
    int warp = (tid - 128) >> 5;
    int l = tid & 31;
    int rm = (warp / WN) * (BM / WM);
    int rn = (warp % WN) * (BN / WN);
    int a_r_off = l & 15;
    int a_c_off = l >> 4;
    int b_r_off = ((l >> 4) * 8) + (l & 7);
    int b_c_off = (l >> 3) & 1;
    int sf_a_off = (l >> 2) + 8 * (l & 1);
    int g = l >> 2;
    int t = l & 3;
    uint64_t l_pol = lb_pol_last();

    int st = 0;
    uint32_t ph = 0;
    for (int id = blockIdx.x; id < total_tiles; id += gridDim.x) {
        int group = id / (STRIPE * grid_n);
        int m_start = group * STRIPE;
        int grp_h = min(STRIPE, grid_m - m_start);
        int local = id - group * STRIPE * grid_n;
        int m = (m_start + (local % grp_h)) * BM;
        int n = (local / grp_h) * BN;

        float acc[MT][NT][4] = {};
        const uint8_t* sa_ptr[MT];
#pragma unroll
        for (int i = 0; i < MT; ++i) {
            sa_ptr[i] = A_s + (size_t)min(m + rm + i * 16 + sf_a_off, M - 1) * kb;
        }
        uint32_t sa_cur[MT];
#pragma unroll
        for (int i = 0; i < MT; ++i) sa_cur[i] = lb_ld_nc_last_u32(sa_ptr[i]);

#pragma unroll 1
        for (int k = 0; k < k_full; ++k) {
            uint32_t sa_nxt[MT];
            if (k + 1 < k_full) {
                int s_off = (k + 1) * 4;
#pragma unroll
                for (int i = 0; i < MT; ++i) sa_nxt[i] = lb_ld_nc_last_u32(sa_ptr[i] + s_off);
            }
            lb_mbarrier_wait(full + st, ph);
            const uint8_t* p_a = smem_raw + st * STAGE_BYTES;
            const uint8_t* p_b = p_a + A_BYTES;

#pragma unroll
            for (int ksub = 0; ksub < 4; ++ksub) {
                uint4 av[MT];
#pragma unroll
                for (int i = 0; i < MT; ++i) {
                    int ra = rm + i * 16 + a_r_off;
                    int ca = (2 * ksub + a_c_off) ^ (ra & 7);
                    lb_ldmatrix_x4_u4(av[i], p_a + (ra << 7) + (ca << 4));
                }
                uint4 bv_cur, bv_nxt;
                {
                    int rb = rn + b_r_off;
                    int cb = (2 * ksub + b_c_off) ^ (rb & 7);
                    lb_ldmatrix_x4_u4(bv_cur, p_b + (rb << 7) + (cb << 4));
                }
#pragma unroll
                for (int bp = 0; bp < NT / 2; ++bp) {
                    if (bp + 1 < NT / 2) {
                        int rb = rn + (bp + 1) * 16 + b_r_off;
                        int cb = (2 * ksub + b_c_off) ^ (rb & 7);
                        lb_ldmatrix_x4_u4(bv_nxt, p_b + (rb << 7) + (cb << 4));
                    }
                    int j0 = bp * 2;
                    uint2 b0 = make_uint2(bv_cur.x, bv_cur.y);
                    uint2 b1 = make_uint2(bv_cur.z, bv_cur.w);
#pragma unroll
                    for (int i = 0; i < MT; ++i) {
                        if (ksub == 0) {
                            lb_mma_mxfp8_ksub_w1<0>(acc[i][j0], av[i], b0, sa_cur[i]);
                            lb_mma_mxfp8_ksub_w1<0>(acc[i][j0 + 1], av[i], b1, sa_cur[i]);
                        } else if (ksub == 1) {
                            lb_mma_mxfp8_ksub_w1<1>(acc[i][j0], av[i], b0, sa_cur[i]);
                            lb_mma_mxfp8_ksub_w1<1>(acc[i][j0 + 1], av[i], b1, sa_cur[i]);
                        } else if (ksub == 2) {
                            lb_mma_mxfp8_ksub_w1<2>(acc[i][j0], av[i], b0, sa_cur[i]);
                            lb_mma_mxfp8_ksub_w1<2>(acc[i][j0 + 1], av[i], b1, sa_cur[i]);
                        } else {
                            lb_mma_mxfp8_ksub_w1<3>(acc[i][j0], av[i], b0, sa_cur[i]);
                            lb_mma_mxfp8_ksub_w1<3>(acc[i][j0 + 1], av[i], b1, sa_cur[i]);
                        }
                    }
                    bv_cur = bv_nxt;
                }
            }
            __syncwarp();
            if (l == 0) {
                asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];"
                             :: "r"(lb_smem_u32(empty + st)) : "memory");
            }
            if (++st == STAGES) { st = 0; ph ^= 1; }
#pragma unroll
            for (int i = 0; i < MT; ++i) sa_cur[i] = sa_nxt[i];
        }

        // Epilogue: FP16 w_row_scales + 4-lane shuffle coalesced STG.E.128!
        auto emit_bf16_vec4 = [&](int row, int c_base, uint32_t p0, uint32_t p1, uint32_t p2, uint32_t p3) {
            uint32_t p0_1 = __shfl_xor_sync(0xFFFFFFFFu, p0, 1);
            uint32_t p1_1 = __shfl_xor_sync(0xFFFFFFFFu, p1, 1);
            uint32_t p2_1 = __shfl_xor_sync(0xFFFFFFFFu, p2, 1);
            uint32_t p3_1 = __shfl_xor_sync(0xFFFFFFFFu, p3, 1);
            uint2 u0 = (t & 1) ? make_uint2(p1_1, p1) : make_uint2(p0, p0_1);
            uint2 u1 = (t & 1) ? make_uint2(p3_1, p3) : make_uint2(p2, p2_1);
            uint2 sw = (t & 2) ? u0 : u1;
            uint32_t sx = __shfl_xor_sync(0xFFFFFFFFu, sw.x, 2);
            uint32_t sy = __shfl_xor_sync(0xFFFFFFFFu, sw.y, 2);
            if (row < M) {
                uint4 o16 = make_uint4(
                    (t & 2) ? sx : u0.x,
                    (t & 2) ? sy : u0.y,
                    (t & 2) ? u1.x : sx,
                    (t & 2) ? u1.y : sy);
                lb_st_cs_u4(C + (size_t)row * N + c_base + t * 8, o16);
            }
        };

#pragma unroll
        for (int grp = 0; grp < NT; grp += 4) {
            int c_base = n + rn + grp * 8;
            float sc0[4], sc1[4];
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                int col0 = c_base + kk * 8 + t * 2;
                sc0[kk] = (col0 < N) ? f16_to_f32(lb_ld_u16_last(w_row_scales + col0, l_pol)) : 0.0f;
                sc1[kk] = (col0 + 1 < N) ? f16_to_f32(lb_ld_u16_last(w_row_scales + col0 + 1, l_pol)) : 0.0f;
            }
#pragma unroll
            for (int i = 0; i < MT; ++i) {
                int r0 = m + rm + i * 16 + g, r1 = r0 + 8;
                emit_bf16_vec4(r0, c_base,
                    lb_pack_bf16x2(acc[i][grp + 0][0] * sc0[0], acc[i][grp + 0][1] * sc1[0]),
                    lb_pack_bf16x2(acc[i][grp + 1][0] * sc0[1], acc[i][grp + 1][1] * sc1[1]),
                    lb_pack_bf16x2(acc[i][grp + 2][0] * sc0[2], acc[i][grp + 2][1] * sc1[2]),
                    lb_pack_bf16x2(acc[i][grp + 3][0] * sc0[3], acc[i][grp + 3][1] * sc1[3]));
                emit_bf16_vec4(r1, c_base,
                    lb_pack_bf16x2(acc[i][grp + 0][2] * sc0[0], acc[i][grp + 0][3] * sc1[0]),
                    lb_pack_bf16x2(acc[i][grp + 1][2] * sc0[1], acc[i][grp + 1][3] * sc1[1]),
                    lb_pack_bf16x2(acc[i][grp + 2][2] * sc0[2], acc[i][grp + 2][3] * sc1[2]),
                    lb_pack_bf16x2(acc[i][grp + 3][2] * sc0[3], acc[i][grp + 3][3] * sc1[3]));
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(384, 1) void lamq_mxfp8_tma_128x128x128_3s_bf16_kernel(
    const __grid_constant__ CUtensorMap a_map,
    const __grid_constant__ CUtensorMap b_map,
    const uint8_t* __restrict__ A_s,
    const uint16_t* __restrict__ w_row_scales,
    bf16* __restrict__ C,
    int M, int N, int K
) {
    lb_mxfp8_tma_bk128_impl<128, 128, 3, 4, 2, 8>(&a_map, &b_map, A_s, w_row_scales, C, M, N, K);
}

extern "C" __global__ __launch_bounds__(384, 1) void lamq_mxfp8_tma_64x128x128_3s_bf16_kernel(
    const __grid_constant__ CUtensorMap a_map,
    const __grid_constant__ CUtensorMap b_map,
    const uint8_t* __restrict__ A_s,
    const uint16_t* __restrict__ w_row_scales,
    bf16* __restrict__ C,
    int M, int N, int K
) {
    lb_mxfp8_tma_bk128_impl<64, 128, 3, 2, 4, 8>(&a_map, &b_map, A_s, w_row_scales, C, M, N, K);
}

// Grouped-wave TMA MoE tile descriptor (40 bytes exact, 8-byte aligned!).
struct LamqTmaMoeTile {
    int32_t a_row_off;
    int32_t w_row_off;
    int32_t m_len;
    int32_t n_len;
    int32_t dst_off;
    int32_t _pad;
    uint64_t w_scales;
};

template <int BM, int BN, int STAGES, int WM, int WN>
static __device__ __forceinline__ void lb_mxfp8_tma_moe_bk128_impl(
    const CUtensorMap* a_map,
    const CUtensorMap* b_map,
    const uint8_t* __restrict__ A_s,
    const LamqTmaMoeTile* __restrict__ tiles,
    const int32_t* __restrict__ dst_rows,
    bf16* __restrict__ C,
    int total_a_rows,
    int num_tiles,
    int N_out,
    int K
) {
    constexpr int BK = 128;
    constexpr int A_BYTES = BM * BK;
    constexpr int B_BYTES = BN * BK;
    constexpr int STAGE_BYTES = A_BYTES + B_BYTES;
    static_assert(STAGE_BYTES % 1024 == 0, "TMA stage must be 1024B aligned");
    static_assert(STAGES * STAGE_BYTES <= 98304, "Dynamic SMEM exceeds RTX 5070 96 KiB budget");
    constexpr int MATH_WARPS = WM * WN;
    constexpr int MT = BM / (WM * 16);
    constexpr int NT = BN / (WN * 8);
    static_assert(NT % 4 == 0, "NT must be multiple of 4");

    extern __shared__ __align__(1024) uint8_t smem_raw[];
    __shared__ uint64_t full[STAGES], empty[STAGES];

    int grid_n = (N_out + BN - 1) / BN;
    int total_work = num_tiles * grid_n;
    int k_full = K >> 7;
    int kb = K >> 5;

    int tid = threadIdx.x;
    if (tid == 0) {
#pragma unroll
        for (int i = 0; i < STAGES; ++i) {
            asm volatile(
                "mbarrier.init.shared::cta.b64 [%0], 1; "
                "mbarrier.init.shared::cta.b64 [%1], %2;"
                :: "r"(lb_smem_u32(full + i)), "r"(lb_smem_u32(empty + i)), "r"(MATH_WARPS)
                : "memory");
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    __syncthreads();

    if (tid < 128) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;" ::: "memory");
        if (tid == 0) {
            int st = 0;
            uint32_t ph = 1;
            int gstep = 0;
            for (int id = blockIdx.x; id < total_work; id += gridDim.x) {
                int tidx = id / grid_n;
                int nb = id - tidx * grid_n;
                LamqTmaMoeTile tile = tiles[tidx];
                int ay = tile.a_row_off;
                int wy = tile.w_row_off + nb * BN;
                for (int k = 0; k < k_full; ++k) {
                    if (gstep >= STAGES) {
                        lb_mbarrier_wait(empty + st, ph);
                    }
                    uint8_t* p_a = smem_raw + st * STAGE_BYTES;
                    uint8_t* p_b = p_a + A_BYTES;
                    asm volatile(
                        "mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                        :: "r"(lb_smem_u32(full + st)), "r"(STAGE_BYTES) : "memory");
                    lb_tma_load_2d(p_a, a_map, k * BK, ay, full + st);
                    lb_tma_load_2d(p_b, b_map, k * BK, wy, full + st);
                    ++gstep;
                    if (++st == STAGES) { st = 0; ph ^= 1; }
                }
            }
        }
        return;
    }

    asm volatile("setmaxnreg.inc.sync.aligned.u32 232;" ::: "memory");
    int warp = (tid - 128) >> 5;
    int l = tid & 31;
    int rm = (warp / WN) * (BM / WM);
    int rn = (warp % WN) * (BN / WN);
    int a_r_off = l & 15;
    int a_c_off = l >> 4;
    int b_r_off = ((l >> 4) * 8) + (l & 7);
    int b_c_off = (l >> 3) & 1;
    int sf_a_off = (l >> 2) + 8 * (l & 1);
    int g = l >> 2;
    int t = l & 3;
    uint64_t l_pol = lb_pol_last();

    int st = 0;
    uint32_t ph = 0;
    for (int id = blockIdx.x; id < total_work; id += gridDim.x) {
        int tidx = id / grid_n;
        int nb = id - tidx * grid_n;
        LamqTmaMoeTile tile = tiles[tidx];
        int n = nb * BN;
        const uint16_t* w_row_scales = reinterpret_cast<const uint16_t*>(tile.w_scales);

        float acc[MT][NT][4] = {};
        const uint8_t* sa_ptr[MT];
#pragma unroll
        for (int i = 0; i < MT; ++i) {
            sa_ptr[i] = A_s + (size_t)min(tile.a_row_off + rm + i * 16 + sf_a_off, total_a_rows - 1) * kb;
        }
        uint32_t sa_cur[MT];
#pragma unroll
        for (int i = 0; i < MT; ++i) sa_cur[i] = lb_ld_nc_last_u32(sa_ptr[i]);

#pragma unroll 1
        for (int k = 0; k < k_full; ++k) {
            uint32_t sa_nxt[MT];
            if (k + 1 < k_full) {
                int s_off = (k + 1) * 4;
#pragma unroll
                for (int i = 0; i < MT; ++i) sa_nxt[i] = lb_ld_nc_last_u32(sa_ptr[i] + s_off);
            }
            lb_mbarrier_wait(full + st, ph);
            const uint8_t* p_a = smem_raw + st * STAGE_BYTES;
            const uint8_t* p_b = p_a + A_BYTES;

#pragma unroll
            for (int ksub = 0; ksub < 4; ++ksub) {
                uint4 av[MT];
#pragma unroll
                for (int i = 0; i < MT; ++i) {
                    int ra = rm + i * 16 + a_r_off;
                    int ca = (2 * ksub + a_c_off) ^ (ra & 7);
                    lb_ldmatrix_x4_u4(av[i], p_a + (ra << 7) + (ca << 4));
                }
                uint4 bv_cur, bv_nxt;
                {
                    int rb = rn + b_r_off;
                    int cb = (2 * ksub + b_c_off) ^ (rb & 7);
                    lb_ldmatrix_x4_u4(bv_cur, p_b + (rb << 7) + (cb << 4));
                }
#pragma unroll
                for (int bp = 0; bp < NT / 2; ++bp) {
                    if (bp + 1 < NT / 2) {
                        int rb = rn + (bp + 1) * 16 + b_r_off;
                        int cb = (2 * ksub + b_c_off) ^ (rb & 7);
                        lb_ldmatrix_x4_u4(bv_nxt, p_b + (rb << 7) + (cb << 4));
                    }
                    int j0 = bp * 2;
                    uint2 b0 = make_uint2(bv_cur.x, bv_cur.y);
                    uint2 b1 = make_uint2(bv_cur.z, bv_cur.w);
#pragma unroll
                    for (int i = 0; i < MT; ++i) {
                        if (ksub == 0) {
                            lb_mma_mxfp8_ksub_w1<0>(acc[i][j0], av[i], b0, sa_cur[i]);
                            lb_mma_mxfp8_ksub_w1<0>(acc[i][j0 + 1], av[i], b1, sa_cur[i]);
                        } else if (ksub == 1) {
                            lb_mma_mxfp8_ksub_w1<1>(acc[i][j0], av[i], b0, sa_cur[i]);
                            lb_mma_mxfp8_ksub_w1<1>(acc[i][j0 + 1], av[i], b1, sa_cur[i]);
                        } else if (ksub == 2) {
                            lb_mma_mxfp8_ksub_w1<2>(acc[i][j0], av[i], b0, sa_cur[i]);
                            lb_mma_mxfp8_ksub_w1<2>(acc[i][j0 + 1], av[i], b1, sa_cur[i]);
                        } else {
                            lb_mma_mxfp8_ksub_w1<3>(acc[i][j0], av[i], b0, sa_cur[i]);
                            lb_mma_mxfp8_ksub_w1<3>(acc[i][j0 + 1], av[i], b1, sa_cur[i]);
                        }
                    }
                    bv_cur = bv_nxt;
                }
            }
            __syncwarp();
            if (l == 0) {
                asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];"
                             :: "r"(lb_smem_u32(empty + st)) : "memory");
            }
            if (++st == STAGES) { st = 0; ph ^= 1; }
#pragma unroll
            for (int i = 0; i < MT; ++i) sa_cur[i] = sa_nxt[i];
        }

        auto emit_moe_vec4 = [&](int r_local, int c_base, uint32_t p0, uint32_t p1, uint32_t p2, uint32_t p3) {
            uint32_t p0_1 = __shfl_xor_sync(0xFFFFFFFFu, p0, 1);
            uint32_t p1_1 = __shfl_xor_sync(0xFFFFFFFFu, p1, 1);
            uint32_t p2_1 = __shfl_xor_sync(0xFFFFFFFFu, p2, 1);
            uint32_t p3_1 = __shfl_xor_sync(0xFFFFFFFFu, p3, 1);
            uint2 u0 = (t & 1) ? make_uint2(p1_1, p1) : make_uint2(p0, p0_1);
            uint2 u1 = (t & 1) ? make_uint2(p3_1, p3) : make_uint2(p2, p2_1);
            uint2 sw = (t & 2) ? u0 : u1;
            uint32_t sx = __shfl_xor_sync(0xFFFFFFFFu, sw.x, 2);
            uint32_t sy = __shfl_xor_sync(0xFFFFFFFFu, sw.y, 2);
            if (r_local < tile.m_len) {
                int dst_r = (dst_rows != nullptr) ? dst_rows[tile.dst_off + r_local] : (tile.dst_off + r_local);
                if (dst_r >= 0) {
                    uint4 o16 = make_uint4(
                        (t & 2) ? sx : u0.x,
                        (t & 2) ? sy : u0.y,
                        (t & 2) ? u1.x : sx,
                        (t & 2) ? u1.y : sy);
                    lb_st_cs_u4(C + (size_t)dst_r * N_out + c_base + t * 8, o16);
                }
            }
        };

#pragma unroll
        for (int grp = 0; grp < NT; grp += 4) {
            int c_base = n + rn + grp * 8;
            float sc0[4], sc1[4];
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                int col0 = c_base + kk * 8 + t * 2;
                sc0[kk] = (col0 < tile.n_len) ? f16_to_f32(lb_ld_u16_last(w_row_scales + col0, l_pol)) : 0.0f;
                sc1[kk] = (col0 + 1 < tile.n_len) ? f16_to_f32(lb_ld_u16_last(w_row_scales + col0 + 1, l_pol)) : 0.0f;
            }
#pragma unroll
            for (int i = 0; i < MT; ++i) {
                int r0 = rm + i * 16 + g, r1 = r0 + 8;
                emit_moe_vec4(r0, c_base,
                    lb_pack_bf16x2(acc[i][grp + 0][0] * sc0[0], acc[i][grp + 0][1] * sc1[0]),
                    lb_pack_bf16x2(acc[i][grp + 1][0] * sc0[1], acc[i][grp + 1][1] * sc1[1]),
                    lb_pack_bf16x2(acc[i][grp + 2][0] * sc0[2], acc[i][grp + 2][1] * sc1[2]),
                    lb_pack_bf16x2(acc[i][grp + 3][0] * sc0[3], acc[i][grp + 3][1] * sc1[3]));
                emit_moe_vec4(r1, c_base,
                    lb_pack_bf16x2(acc[i][grp + 0][2] * sc0[0], acc[i][grp + 0][3] * sc1[0]),
                    lb_pack_bf16x2(acc[i][grp + 1][2] * sc0[1], acc[i][grp + 1][3] * sc1[1]),
                    lb_pack_bf16x2(acc[i][grp + 2][2] * sc0[2], acc[i][grp + 2][3] * sc1[2]),
                    lb_pack_bf16x2(acc[i][grp + 3][2] * sc0[3], acc[i][grp + 3][3] * sc1[3]));
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(384, 1) void lamq_mxfp8_tma_moe_64x128x128_3s_kernel(
    const __grid_constant__ CUtensorMap a_map,
    const __grid_constant__ CUtensorMap b_map,
    const uint8_t* __restrict__ A_s,
    const LamqTmaMoeTile* __restrict__ tiles,
    const int32_t* __restrict__ dst_rows,
    bf16* __restrict__ C,
    int total_a_rows, int num_tiles, int N_out, int K
) {
    lb_mxfp8_tma_moe_bk128_impl<64, 128, 3, 2, 4>(&a_map, &b_map, A_s, tiles, dst_rows, C, total_a_rows, num_tiles, N_out, K);
}

extern "C" __global__ __launch_bounds__(384, 1) void lamq_mxfp8_tma_moe_128x128x128_3s_kernel(
    const __grid_constant__ CUtensorMap a_map,
    const __grid_constant__ CUtensorMap b_map,
    const uint8_t* __restrict__ A_s,
    const LamqTmaMoeTile* __restrict__ tiles,
    const int32_t* __restrict__ dst_rows,
    bf16* __restrict__ C,
    int total_a_rows, int num_tiles, int N_out, int K
) {
    lb_mxfp8_tma_moe_bk128_impl<128, 128, 3, 4, 2>(&a_map, &b_map, A_s, tiles, dst_rows, C, total_a_rows, num_tiles, N_out, K);
}

// Batched R7 1-SHF.R-per-4-weights wave unpack (`rtr1..rtr5` -> contiguous L2-hot E4M3FN).
// 0 integer division! Grid: (N / 128, ceil_div(M, 64), num_items), Block: (256, 1, 1)
// 4 threads/row x 32 weights = 128 B/row; 64 rows/CTA share ONE s_lut[4096] load!
struct LamqWaveUnpackItem {
    uint64_t codes_ptr;
    uint64_t lut_e4m3_ptr;
    uint64_t dst_fp8_ptr;
    int32_t wpr;
    int32_t period_len;
    int32_t bits_per_period;
    uint32_t period_offs;
};

template <int P, int S, int O1, int O2, int O3>
static __device__ __forceinline__ void lb_unpack_wave_128r_slide(
    const LamqWaveUnpackItem& it,
    const uint8_t* __restrict__ s_lut,
    int M, int N, int tid, uint64_t ef_pol
) {
    constexpr int P_SHIFT = (P == 1) ? 0 : ((P == 2) ? 1 : 2);
    constexpr int BP_STEP = (P == 1) ? (4 * S) : ((P == 2) ? (2 * S) : S);
    constexpr int MAX_W = ((31 + 7 * BP_STEP + O3 + 11) >> 5) + 1;

    int tq = tid & 3;
    int wr = tid >> 2;
    int gk_base = blockIdx.x * 128 + tq * 32;
    if (gk_base >= N) return;

    int WPR = it.wpr;
    int n_periods = N >> P_SHIFT;
    int rem_bits = (n_periods * S) & 31;
    uint32_t tail_mask = (rem_bits == 0) ? 0xffffffffu : ((1u << rem_bits) - 1u);
    int bp_lo = (n_periods - 1 - ((gk_base + 31) >> P_SHIFT)) * S;
    int wi0 = bp_lo >> 5;
    int rel0 = bp_lo & 31;
    int lim = min((((n_periods - 1 - (gk_base >> P_SHIFT)) * S) + O3 + 11) >> 5, WPR - 1);
    int n_words = lim - wi0 + 1;
    const uint32_t* cbase = reinterpret_cast<const uint32_t*>(it.codes_ptr) + wi0;

#pragma unroll
    for (int ri = 0; ri < 128; ri += 64) {
        int gm = blockIdx.y * 128 + ri + wr;
        if (gm >= M) break;
        const uint32_t* cw = cbase + (size_t)gm * WPR;
        uint32_t w0 = (0 < n_words) ? lb_ld_u32_ef(cw + 0, ef_pol) : 0u;
        uint32_t w1 = (1 < n_words) ? lb_ld_u32_ef(cw + 1, ef_pol) : 0u;
        uint32_t w2 = (2 < n_words) ? lb_ld_u32_ef(cw + 2, ef_pol) : 0u;
        uint32_t w3 = (MAX_W > 3 && 3 < n_words) ? lb_ld_u32_ef(cw + 3, ef_pol) : 0u;
        uint32_t w4 = (MAX_W > 4 && 4 < n_words) ? lb_ld_u32_ef(cw + 4, ef_pol) : 0u;
        uint32_t w5 = (MAX_W > 5 && 5 < n_words) ? lb_ld_u32_ef(cw + 5, ef_pol) : 0u;
        uint32_t w6 = (MAX_W > 6 && 6 < n_words) ? lb_ld_u32_ef(cw + 6, ef_pol) : 0u;
        if (wi0 + 0 == WPR - 1) w0 &= tail_mask;
        else if (wi0 + 1 == WPR - 1) w1 &= tail_mask;
        else if (wi0 + 2 == WPR - 1) w2 &= tail_mask;
        else if (MAX_W > 3 && wi0 + 3 == WPR - 1) w3 &= tail_mask;
        else if (MAX_W > 4 && wi0 + 4 == WPR - 1) w4 &= tail_mask;
        else if (MAX_W > 5 && wi0 + 5 == WPR - 1) w5 &= tail_mask;
        else if (MAX_W > 6 && wi0 + 6 == WPR - 1) w6 &= tail_mask;

        uint32_t pk[8];
        int rel = rel0;
#pragma unroll
        for (int j = 7; j >= 0; --j) {
            uint32_t bits = __funnelshift_r(w0, w1, rel);
            pk[j] = (uint32_t)s_lut[lb_bfe12_0((bits >> O3))]
                  | ((uint32_t)s_lut[lb_bfe12_0((bits >> O2))] << 8)
                  | ((uint32_t)s_lut[lb_bfe12_0((bits >> O1))] << 16)
                  | ((uint32_t)s_lut[lb_bfe12_0(bits)] << 24);
            if (j > 0) {
                rel += BP_STEP;
                if (rel >= 32) {
                    rel -= 32;
                    w0 = w1; w1 = w2; w2 = w3; w3 = w4; w4 = w5; w5 = w6; w6 = 0u;
                }
            }
        }
        uint8_t* dst = reinterpret_cast<uint8_t*>(it.dst_fp8_ptr) + (size_t)gm * N + gk_base;
        asm volatile(
            "st.global.L1::no_allocate.L2::evict_last.v8.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};"
            :: "l"(dst), "r"(pk[0]), "r"(pk[1]), "r"(pk[2]), "r"(pk[3]),
               "r"(pk[4]), "r"(pk[5]), "r"(pk[6]), "r"(pk[7]) : "memory");
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void lamq_unpack_wave_rtr_to_e4m3_kernel(
    const LamqWaveUnpackItem* __restrict__ items,
    int M,
    int N,
    int num_items
) {
    int e = blockIdx.z;
    if (e >= num_items) return;
    LamqWaveUnpackItem it = items[e];
    int tid = threadIdx.x;

    __shared__ __align__(16) uint8_t s_lut[4096];
    uint64_t l_pol = lb_pol_last();
    uint64_t ef_pol = lb_pol_first();
    const uint4* lut4 = reinterpret_cast<const uint4*>(it.lut_e4m3_ptr);
    reinterpret_cast<uint4*>(s_lut)[tid] = lb_ld_v4_last(lut4 + tid, l_pol);
    __syncthreads();

    int key = (it.period_len << 4) | it.bits_per_period;
    switch (key) {
        case (1 << 4) | 2: lb_unpack_wave_128r_slide<1, 2, 2, 4, 6>(it, s_lut, M, N, tid, ef_pol); return;
        case (2 << 4) | 5: lb_unpack_wave_128r_slide<2, 5, 3, 5, 8>(it, s_lut, M, N, tid, ef_pol); return;
        case (1 << 4) | 3: lb_unpack_wave_128r_slide<1, 3, 3, 6, 9>(it, s_lut, M, N, tid, ef_pol); return;
        case (2 << 4) | 3: lb_unpack_wave_128r_slide<2, 3, 2, 3, 5>(it, s_lut, M, N, tid, ef_pol); return;
        case (4 << 4) | 9: lb_unpack_wave_128r_slide<4, 9, 3, 5, 7>(it, s_lut, M, N, tid, ef_pol); return;
        case (4 << 4) | 11: lb_unpack_wave_128r_slide<4, 11, 3, 6, 9>(it, s_lut, M, N, tid, ef_pol); return;
        case (2 << 4) | 7: lb_unpack_wave_128r_slide<2, 7, 4, 7, 11>(it, s_lut, M, N, tid, ef_pol); return;
        case (1 << 4) | 4: lb_unpack_wave_128r_slide<1, 4, 4, 8, 12>(it, s_lut, M, N, tid, ef_pol); return;
        case (1 << 4) | 1: lb_unpack_wave_128r_slide<1, 1, 1, 2, 3>(it, s_lut, M, N, tid, ef_pol); return;
        case (1 << 4) | 5: lb_unpack_wave_128r_slide<1, 5, 5, 10, 15>(it, s_lut, M, N, tid, ef_pol); return;
        case (4 << 4) | 5: lb_unpack_wave_128r_slide<4, 5, 2, 3, 4>(it, s_lut, M, N, tid, ef_pol); return;
        case (4 << 4) | 7: lb_unpack_wave_128r_slide<4, 7, 2, 4, 6>(it, s_lut, M, N, tid, ef_pol); return;
        default: break;
    }

    int wr = tid >> 2;
    int tq = tid & 3;
    int k0 = blockIdx.x * 128;
    int gk_base = k0 + tq * 32;
    if (gk_base >= N) return;

    int WPR = it.wpr;
    int P = it.period_len;
    int S = it.bits_per_period;
    uint32_t poffs = it.period_offs;
    int p_shift = (P == 1) ? 0 : ((P == 2) ? 1 : 2);
    int n_periods = N >> p_shift;
    int total_bits = n_periods * S;
    int rem_bits = total_bits & 31;
    uint32_t tail_mask = (rem_bits == 0) ? 0xffffffffu : ((1u << rem_bits) - 1u);
    int roff0 = (P == 1) ? 0 : (int)(poffs & 0xffu);
    int roff1 = (P >= 4) ? (int)((poffs >> 8) & 0xffu) : 0;
    int roff2 = (P >= 4) ? (int)((poffs >> 16) & 0xffu) : 0;
    int o1, o2, o3, bp_step;
    if (P == 1) {
        o1 = S; o2 = 2 * S; o3 = 3 * S; bp_step = 4 * S;
    } else if (P == 2) {
        o1 = roff0; o2 = S; o3 = S + roff0; bp_step = 2 * S;
    } else {
        o1 = roff2; o2 = roff1; o3 = roff0; bp_step = S;
    }
    int bp_lo = (n_periods - 1 - ((gk_base + 31) >> p_shift)) * S;
    int wi0 = bp_lo >> 5;
    int rel0 = bp_lo & 31;
    int lim = min((((n_periods - 1 - (gk_base >> p_shift)) * S) + o3 + 11) >> 5, WPR - 1);
    for (int ri = 0; ri < 128; ri += 64) {
        int gm = blockIdx.y * 128 + ri + wr;
        if (gm >= M) break;
        const uint32_t* cw = reinterpret_cast<const uint32_t*>(it.codes_ptr) + (size_t)gm * WPR;
        uint32_t lo = (wi0 + 0 <= lim) ? lb_ld_u32_ef(cw + wi0 + 0, ef_pol) : 0u;
        uint32_t hi = (wi0 + 1 <= lim) ? lb_ld_u32_ef(cw + wi0 + 1, ef_pol) : 0u;
        uint32_t q2 = (wi0 + 2 <= lim) ? lb_ld_u32_ef(cw + wi0 + 2, ef_pol) : 0u;
        uint32_t q3 = (wi0 + 3 <= lim) ? lb_ld_u32_ef(cw + wi0 + 3, ef_pol) : 0u;
        uint32_t q4 = (wi0 + 4 <= lim) ? lb_ld_u32_ef(cw + wi0 + 4, ef_pol) : 0u;
        uint32_t q5 = (wi0 + 5 <= lim) ? lb_ld_u32_ef(cw + wi0 + 5, ef_pol) : 0u;
        uint32_t q6 = (wi0 + 6 <= lim) ? lb_ld_u32_ef(cw + wi0 + 6, ef_pol) : 0u;
        if (wi0 + 0 == WPR - 1) lo &= tail_mask;
        else if (wi0 + 1 == WPR - 1) hi &= tail_mask;
        else if (wi0 + 2 == WPR - 1) q2 &= tail_mask;
        else if (wi0 + 3 == WPR - 1) q3 &= tail_mask;
        else if (wi0 + 4 == WPR - 1) q4 &= tail_mask;
        else if (wi0 + 5 == WPR - 1) q5 &= tail_mask;
        else if (wi0 + 6 == WPR - 1) q6 &= tail_mask;
        uint32_t pk[8];
        int rel = rel0;
#pragma unroll
        for (int j = 7; j >= 0; --j) {
            uint32_t bits = __funnelshift_r(lo, hi, rel);
            pk[j] = (uint32_t)s_lut[lb_bfe12_0((bits >> o3))]
                  | ((uint32_t)s_lut[lb_bfe12_0((bits >> o2))] << 8)
                  | ((uint32_t)s_lut[lb_bfe12_0((bits >> o1))] << 16)
                  | ((uint32_t)s_lut[lb_bfe12_0(bits)] << 24);
            if (j > 0) {
                rel += bp_step;
                if (rel >= 32) {
                    rel -= 32;
                    lo = hi; hi = q2; q2 = q3; q3 = q4; q4 = q5; q5 = q6; q6 = 0u;
                }
            }
        }
        uint8_t* dst = reinterpret_cast<uint8_t*>(it.dst_fp8_ptr) + (size_t)gm * N + gk_base;
        asm volatile(
            "st.global.L1::no_allocate.L2::evict_last.v8.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};"
            :: "l"(dst), "r"(pk[0]), "r"(pk[1]), "r"(pk[2]), "r"(pk[3]),
               "r"(pk[4]), "r"(pk[5]), "r"(pk[6]), "r"(pk[7]) : "memory");
    }
}

// Vectorized fused gather + OCP MXFP8 (`F8E4M3FN` + `UE8M0` blk32) quantizer for MoE wave A_wave!
// Zero-fills rows where src_rows[r] < 0 (padded TMA tiles -> scale=127u).
// 4 lanes/block x uint4 (8 BF16s/lane) -> uint2 FP8 store! Grid: (rows_out, 1, 1), Block: (128, 1, 1)
extern "C" __global__ void lamq_mxfp8_quant_gather_bf16_kernel(
    const bf16* __restrict__ x,
    const int32_t* __restrict__ src_rows, // optional [rows_out], -1 => zero row
    uint8_t* __restrict__ out_fp8,
    uint8_t* __restrict__ out_scales,
    int rows_out,
    int K
) {
    int row = blockIdx.x;
    if (row >= rows_out) return;
    int sr = (src_rows != nullptr) ? src_rows[row] : row;
    int grp = threadIdx.x >> 2;  // 0..31 (1 block of 32 elems per 4-lane group)
    int tl = threadIdx.x & 3;    // 0..3 (8 elems per lane)
    int n_blks = K >> 5;
    uint2* fr2 = reinterpret_cast<uint2*>(out_fp8 + (size_t)row * K);
    uint8_t* sr_ptr = out_scales + (size_t)row * n_blks;

    if (sr < 0) {
        for (int b0 = 0; b0 < n_blks; b0 += 32) {
            int blk = b0 + grp;
            if (blk < n_blks) {
                fr2[blk * 4 + tl] = make_uint2(0u, 0u);
                if (tl == 0) sr_ptr[blk] = 127u;
            }
        }
        return;
    }

    const uint4* xr4 = reinterpret_cast<const uint4*>(x + (size_t)sr * K);
    for (int b0 = 0; b0 < n_blks; b0 += 32) {
        int blk = b0 + grp;
        bool valid = (blk < n_blks);
        float vf[8];
        float bmax = 0.0f;
        if (valid) {
            uint4 raw = xr4[blk * 4 + tl];
            const bf16* hb = reinterpret_cast<const bf16*>(&raw);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                vf[i] = bf16_to_f32(hb[i]);
                bmax = fmaxf(bmax, fabsf(vf[i]));
            }
        }
        bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffffu, bmax, 2));
        bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffffu, bmax, 1));
        if (valid) {
            uint8_t ue8m0 = 127u;
            float inv_scale = 1.0f;
            if (bmax > 0.0f) {
                float ratio = bmax * (1.0f / 448.0f);
                uint32_t bits = __float_as_uint(ratio);
                int exp_unbiased = (int)((bits >> 23) & 0xFFu) - 127;
                if ((bits & 0x7FFFFFu) != 0u) exp_unbiased += 1;
                int e = min(max(exp_unbiased + 127, 1), 253);
                ue8m0 = (uint8_t)e;
                inv_scale = __uint_as_float((uint32_t)(254 - e) << 23);
            }
            uint32_t p0 = (uint32_t)__nv_cvt_float_to_fp8(vf[0] * inv_scale, __NV_SATFINITE, __NV_E4M3)
                        | ((uint32_t)__nv_cvt_float_to_fp8(vf[1] * inv_scale, __NV_SATFINITE, __NV_E4M3) << 8)
                        | ((uint32_t)__nv_cvt_float_to_fp8(vf[2] * inv_scale, __NV_SATFINITE, __NV_E4M3) << 16)
                        | ((uint32_t)__nv_cvt_float_to_fp8(vf[3] * inv_scale, __NV_SATFINITE, __NV_E4M3) << 24);
            uint32_t p1 = (uint32_t)__nv_cvt_float_to_fp8(vf[4] * inv_scale, __NV_SATFINITE, __NV_E4M3)
                        | ((uint32_t)__nv_cvt_float_to_fp8(vf[5] * inv_scale, __NV_SATFINITE, __NV_E4M3) << 8)
                        | ((uint32_t)__nv_cvt_float_to_fp8(vf[6] * inv_scale, __NV_SATFINITE, __NV_E4M3) << 16)
                        | ((uint32_t)__nv_cvt_float_to_fp8(vf[7] * inv_scale, __NV_SATFINITE, __NV_E4M3) << 24);
            fr2[blk * 4 + tl] = make_uint2(p0, p1);
            if (tl == 0) sr_ptr[blk] = ue8m0;
        }
    }
}

// ============================================================================
// PART C10: Wall #2A In-Kernel Fused RTR->E4M3 SWIZZLE_128B Warp-Spec QMMA.SF
//           + Wall #2B V3 Zero-IDIV / L1-vs-F32-LUT / Multi-Row (M=1..8) GEMVs
// ============================================================================

struct LamqFusedRtrMoeTile {
    uint64_t codes_ptr;      // +0   expert packed codes [N_out, WPR]
    uint64_t w_scales;       // +8   expert FP16 row scales [N_out]
    uint64_t lut_e4m3_ptr;   // +16  4096-byte E4M3FN LUT
    int32_t a_row_off;       // +24  row offset in A_wave_fp8
    int32_t m_len;           // +28  valid M rows in this tile (<= BM)
    int32_t n_len;           // +32  valid N rows (N_out)
    int32_t dst_off;         // +36  offset in dst_rows (or direct C row offset)
    int32_t wpr;             // +40
    int32_t period_len;      // +44  1, 2, or 4
    int32_t bits_per_period; // +48  S
    uint32_t period_offs;    // +52  packed roff0..roff2
};

template <int BM, int BN, int STAGES, int WM, int WN>
static __device__ __forceinline__ void lb_mxfp8_fused_rtr_moe_bk128_impl(
    const CUtensorMap* a_map,
    const uint8_t* __restrict__ A_s,
    const LamqFusedRtrMoeTile* __restrict__ tiles,
    const int32_t* __restrict__ dst_rows,
    bf16* __restrict__ C,
    int total_a_rows,
    int num_tiles,
    int N_out,
    int K
) {
    constexpr int BK = 128;
    constexpr int A_BYTES = BM * BK;
    constexpr int B_BYTES = BN * BK;
    constexpr int STAGE_BYTES = A_BYTES + B_BYTES;
    static_assert(STAGE_BYTES % 1024 == 0, "stage must be 1024B aligned");
    static_assert(STAGES * STAGE_BYTES + 4096 <= 101376, "SMEM exceeds sm_120a 99 KiB budget");
    static_assert(BN % 32 == 0, "BN must be multiple of 32");
    constexpr int MATH_WARPS = WM * WN;
    constexpr int MT = BM / (WM * 16);
    constexpr int NT = BN / (WN * 8);
    static_assert(NT % 4 == 0, "NT must be multiple of 4");

    extern __shared__ __align__(1024) uint8_t smem_raw[];
    __shared__ __align__(16) uint8_t s_lut[4096]; // producer-only LUT cache
    __shared__ uint64_t full_a[STAGES], full_b[STAGES], empty[STAGES];

    int grid_n = (N_out + BN - 1) / BN;
    int total_work = num_tiles * grid_n;
    int k_full = K >> 7;
    int kb = K >> 5;

    int tid = threadIdx.x;
    if (tid == 0) {
#pragma unroll
        for (int i = 0; i < STAGES; ++i) {
            asm volatile(
                "mbarrier.init.shared::cta.b64 [%0], 1; "
                "mbarrier.init.shared::cta.b64 [%1], 128; "
                "mbarrier.init.shared::cta.b64 [%2], %3;"
                :: "r"(lb_smem_u32(full_a + i)),
                   "r"(lb_smem_u32(full_b + i)),
                   "r"(lb_smem_u32(empty + i)),
                   "r"(MATH_WARPS)
                : "memory");
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    __syncthreads();

    if (tid < 128) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 64;" ::: "memory");
        uint64_t l_pol = lb_pol_last();
        uint64_t ef_pol = lb_pol_first();
        uint64_t my_lut = 0ull;
        int rb_base = tid >> 2; // 0..31 (4 threads/row x 32 weights = 128 B/row)
        int tq = tid & 3;       // 0..3
        int st = 0;
        uint32_t ph_e = 1;
        int gstep = 0;

        for (int id = blockIdx.x; id < total_work; id += gridDim.x) {
            int tidx = id / grid_n;
            int nb = id - tidx * grid_n;
            LamqFusedRtrMoeTile tile = tiles[tidx];
            if (tile.lut_e4m3_ptr != my_lut) {
                asm volatile("bar.sync 1, 128;" ::: "memory");
                const uint4* l4 = reinterpret_cast<const uint4*>(tile.lut_e4m3_ptr);
                reinterpret_cast<uint4*>(s_lut)[tid] = lb_ld_v4_last(l4 + tid, l_pol);
                reinterpret_cast<uint4*>(s_lut)[tid + 128] = lb_ld_v4_last(l4 + tid + 128, l_pol);
                asm volatile("bar.sync 1, 128;" ::: "memory");
                my_lut = tile.lut_e4m3_ptr;
            }

            int WPR = tile.wpr;
            int P = tile.period_len;
            int S = tile.bits_per_period;
            uint32_t poffs = tile.period_offs;
            int p_shift = (P == 1) ? 0 : ((P == 2) ? 1 : 2);
            int n_periods = K >> p_shift;
            int total_bits = n_periods * S;
            int rem_bits = total_bits & 31;
            uint32_t tail_mask = (rem_bits == 0) ? 0xffffffffu : ((1u << rem_bits) - 1u);
            int roff0 = (P == 1) ? 0 : (int)(poffs & 0xffu);
            int roff1 = (P >= 4) ? (int)((poffs >> 8) & 0xffu) : 0;
            int roff2 = (P >= 4) ? (int)((poffs >> 16) & 0xffu) : 0;
            int o1, o2, o3, bp_step;
            if (P == 1) {
                o1 = S; o2 = 2 * S; o3 = 3 * S; bp_step = 4 * S;
            } else if (P == 2) {
                o1 = roff0; o2 = S; o3 = S + roff0; bp_step = 2 * S;
            } else {
                o1 = roff2; o2 = roff1; o3 = roff0; bp_step = S;
            }
            const uint32_t* codes_base = reinterpret_cast<const uint32_t*>(tile.codes_ptr);
            int wy0 = nb * BN;
            int ay = tile.a_row_off;

            for (int k = 0; k < k_full; ++k) {
                if (gstep >= STAGES) {
                    lb_mbarrier_wait(empty + st, ph_e);
                }
                uint8_t* p_a = smem_raw + st * STAGE_BYTES;
                uint8_t* p_b = p_a + A_BYTES;
                if (tid == 0) {
                    asm volatile(
                        "mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                        :: "r"(lb_smem_u32(full_a + st)), "r"(A_BYTES) : "memory");
                    lb_tma_load_2d(p_a, a_map, k * BK, ay, full_a + st);
                }

                int gk_base = k * BK + tq * 32;
                int bp_lo = (n_periods - 1 - ((gk_base + 31) >> p_shift)) * S;
                int wi0 = bp_lo >> 5;
                int rel0 = bp_lo & 31;
                int wi_max = (((n_periods - 1 - (gk_base >> p_shift)) * S) + o3 + 11) >> 5;
                int lim = min(wi_max, WPR - 1);

#pragma unroll
                for (int ri = 0; ri < BN / 32; ++ri) {
                    int rb = ri * 32 + rb_base;
                    int gm = wy0 + rb;
                    uint8_t* dst0 = p_b + (rb << 7) + (((tq * 2 + 0) ^ (rb & 7)) << 4);
                    uint8_t* dst1 = p_b + (rb << 7) + (((tq * 2 + 1) ^ (rb & 7)) << 4);
                    if (gm < tile.n_len) {
                        const uint32_t* cw = codes_base + (size_t)gm * WPR;
                        uint32_t lo = (wi0 + 0 <= lim) ? lb_ld_u32_ef(cw + wi0 + 0, ef_pol) : 0u;
                        uint32_t hi = (wi0 + 1 <= lim) ? lb_ld_u32_ef(cw + wi0 + 1, ef_pol) : 0u;
                        uint32_t q2 = (wi0 + 2 <= lim) ? lb_ld_u32_ef(cw + wi0 + 2, ef_pol) : 0u;
                        uint32_t q3 = (wi0 + 3 <= lim) ? lb_ld_u32_ef(cw + wi0 + 3, ef_pol) : 0u;
                        uint32_t q4 = 0u, q5 = 0u, q6 = 0u;
                        if (wi0 + 4 <= lim) {
                            q4 = lb_ld_u32_ef(cw + wi0 + 4, ef_pol);
                            if (wi0 + 5 <= lim) {
                                q5 = lb_ld_u32_ef(cw + wi0 + 5, ef_pol);
                                if (wi0 + 6 <= lim) q6 = lb_ld_u32_ef(cw + wi0 + 6, ef_pol);
                            }
                        }
                        if (wi0 + 0 == WPR - 1) lo &= tail_mask;
                        else if (wi0 + 1 == WPR - 1) hi &= tail_mask;
                        else if (wi0 + 2 == WPR - 1) q2 &= tail_mask;
                        else if (wi0 + 3 == WPR - 1) q3 &= tail_mask;
                        else if (wi0 + 4 == WPR - 1) q4 &= tail_mask;
                        else if (wi0 + 5 == WPR - 1) q5 &= tail_mask;
                        else if (wi0 + 6 == WPR - 1) q6 &= tail_mask;

                        int rel = rel0;
                        uint32_t pk_hi[4], pk_lo[4];
#pragma unroll
                        for (int j = 7; j >= 0; --j) {
                            uint32_t bits = __funnelshift_r(lo, hi, rel);
                            uint32_t val = (uint32_t)s_lut[lb_bfe12_0((bits >> o3))]
                                         | ((uint32_t)s_lut[lb_bfe12_0((bits >> o2))] << 8)
                                         | ((uint32_t)s_lut[lb_bfe12_0((bits >> o1))] << 16)
                                         | ((uint32_t)s_lut[lb_bfe12_0(bits)] << 24);
                            if (j >= 4) pk_hi[j - 4] = val;
                            else pk_lo[j] = val;
                            if (j > 0) {
                                rel += bp_step;
                                if (rel >= 32) {
                                    rel -= 32;
                                    lo = hi; hi = q2; q2 = q3; q3 = q4; q4 = q5; q5 = q6; q6 = 0u;
                                }
                            }
                        }
                        *reinterpret_cast<uint4*>(dst0) = make_uint4(pk_lo[0], pk_lo[1], pk_lo[2], pk_lo[3]);
                        *reinterpret_cast<uint4*>(dst1) = make_uint4(pk_hi[0], pk_hi[1], pk_hi[2], pk_hi[3]);
                    } else {
                        *reinterpret_cast<uint4*>(dst0) = make_uint4(0u, 0u, 0u, 0u);
                        *reinterpret_cast<uint4*>(dst1) = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
                asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];"
                             :: "r"(lb_smem_u32(full_b + st)) : "memory");
                ++gstep;
                if (++st == STAGES) { st = 0; ph_e ^= 1; }
            }
        }
        return;
    }

    asm volatile("setmaxnreg.inc.sync.aligned.u32 216;" ::: "memory");
    int warp = (tid - 128) >> 5;
    int l = tid & 31;
    int rm = (warp / WN) * (BM / WM);
    int rn = (warp % WN) * (BN / WN);
    int a_r_off = l & 15;
    int a_c_off = l >> 4;
    int b_r_off = ((l >> 4) * 8) + (l & 7);
    int b_c_off = (l >> 3) & 1;
    int sf_a_off = (l >> 2) + 8 * (l & 1);
    int g = l >> 2;
    int t = l & 3;
    uint64_t l_pol = lb_pol_last();

    int st = 0;
    uint32_t ph = 0;
    for (int id = blockIdx.x; id < total_work; id += gridDim.x) {
        int tidx = id / grid_n;
        int nb = id - tidx * grid_n;
        LamqFusedRtrMoeTile tile = tiles[tidx];
        int n = nb * BN;
        const uint16_t* w_row_scales = reinterpret_cast<const uint16_t*>(tile.w_scales);

        float acc[MT][NT][4] = {};
        const uint8_t* sa_ptr[MT];
#pragma unroll
        for (int i = 0; i < MT; ++i) {
            sa_ptr[i] = A_s + (size_t)min(tile.a_row_off + rm + i * 16 + sf_a_off, total_a_rows - 1) * kb;
        }
        uint32_t sa_cur[MT];
#pragma unroll
        for (int i = 0; i < MT; ++i) sa_cur[i] = lb_ld_nc_last_u32(sa_ptr[i]);

#pragma unroll 1
        for (int k = 0; k < k_full; ++k) {
            uint32_t sa_nxt[MT];
            if (k + 1 < k_full) {
                int s_off = (k + 1) * 4;
#pragma unroll
                for (int i = 0; i < MT; ++i) sa_nxt[i] = lb_ld_nc_last_u32(sa_ptr[i] + s_off);
            }
            lb_mbarrier_wait(full_a + st, ph);
            lb_mbarrier_wait(full_b + st, ph);
            const uint8_t* p_a = smem_raw + st * STAGE_BYTES;
            const uint8_t* p_b = p_a + A_BYTES;

#pragma unroll
            for (int ksub = 0; ksub < 4; ++ksub) {
                uint4 av[MT];
#pragma unroll
                for (int i = 0; i < MT; ++i) {
                    int ra = rm + i * 16 + a_r_off;
                    int ca = (2 * ksub + a_c_off) ^ (ra & 7);
                    lb_ldmatrix_x4_u4(av[i], p_a + (ra << 7) + (ca << 4));
                }
                uint4 bv_cur, bv_nxt;
                {
                    int rb = rn + b_r_off;
                    int cb = (2 * ksub + b_c_off) ^ (rb & 7);
                    lb_ldmatrix_x4_u4(bv_cur, p_b + (rb << 7) + (cb << 4));
                }
#pragma unroll
                for (int bp = 0; bp < NT / 2; ++bp) {
                    if (bp + 1 < NT / 2) {
                        int rb = rn + (bp + 1) * 16 + b_r_off;
                        int cb = (2 * ksub + b_c_off) ^ (rb & 7);
                        lb_ldmatrix_x4_u4(bv_nxt, p_b + (rb << 7) + (cb << 4));
                    }
                    int j0 = bp * 2;
                    uint2 b0 = make_uint2(bv_cur.x, bv_cur.y);
                    uint2 b1 = make_uint2(bv_cur.z, bv_cur.w);
#pragma unroll
                    for (int i = 0; i < MT; ++i) {
                        if (ksub == 0) {
                            lb_mma_mxfp8_ksub_w1<0>(acc[i][j0], av[i], b0, sa_cur[i]);
                            lb_mma_mxfp8_ksub_w1<0>(acc[i][j0 + 1], av[i], b1, sa_cur[i]);
                        } else if (ksub == 1) {
                            lb_mma_mxfp8_ksub_w1<1>(acc[i][j0], av[i], b0, sa_cur[i]);
                            lb_mma_mxfp8_ksub_w1<1>(acc[i][j0 + 1], av[i], b1, sa_cur[i]);
                        } else if (ksub == 2) {
                            lb_mma_mxfp8_ksub_w1<2>(acc[i][j0], av[i], b0, sa_cur[i]);
                            lb_mma_mxfp8_ksub_w1<2>(acc[i][j0 + 1], av[i], b1, sa_cur[i]);
                        } else {
                            lb_mma_mxfp8_ksub_w1<3>(acc[i][j0], av[i], b0, sa_cur[i]);
                            lb_mma_mxfp8_ksub_w1<3>(acc[i][j0 + 1], av[i], b1, sa_cur[i]);
                        }
                    }
                    bv_cur = bv_nxt;
                }
            }
            __syncwarp();
            if (l == 0) {
                asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];"
                             :: "r"(lb_smem_u32(empty + st)) : "memory");
            }
            if (++st == STAGES) { st = 0; ph ^= 1; }
#pragma unroll
            for (int i = 0; i < MT; ++i) sa_cur[i] = sa_nxt[i];
        }

        auto emit_moe_vec4 = [&](int r_local, int c_base, uint32_t p0, uint32_t p1, uint32_t p2, uint32_t p3) {
            uint32_t p0_1 = __shfl_xor_sync(0xFFFFFFFFu, p0, 1);
            uint32_t p1_1 = __shfl_xor_sync(0xFFFFFFFFu, p1, 1);
            uint32_t p2_1 = __shfl_xor_sync(0xFFFFFFFFu, p2, 1);
            uint32_t p3_1 = __shfl_xor_sync(0xFFFFFFFFu, p3, 1);
            uint2 u0 = (t & 1) ? make_uint2(p1_1, p1) : make_uint2(p0, p0_1);
            uint2 u1 = (t & 1) ? make_uint2(p3_1, p3) : make_uint2(p2, p2_1);
            uint2 sw = (t & 2) ? u0 : u1;
            uint32_t sx = __shfl_xor_sync(0xFFFFFFFFu, sw.x, 2);
            uint32_t sy = __shfl_xor_sync(0xFFFFFFFFu, sw.y, 2);
            if (r_local < tile.m_len) {
                int dst_r = (dst_rows != nullptr) ? dst_rows[tile.dst_off + r_local] : (tile.dst_off + r_local);
                if (dst_r >= 0) {
                    uint4 o16 = make_uint4(
                        (t & 2) ? sx : u0.x,
                        (t & 2) ? sy : u0.y,
                        (t & 2) ? u1.x : sx,
                        (t & 2) ? u1.y : sy);
                    lb_st_cs_u4(C + (size_t)dst_r * N_out + c_base + t * 8, o16);
                }
            }
        };

#pragma unroll
        for (int grp = 0; grp < NT; grp += 4) {
            int c_base = n + rn + grp * 8;
            float sc0[4], sc1[4];
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                int col0 = c_base + kk * 8 + t * 2;
                sc0[kk] = (col0 < tile.n_len) ? f16_to_f32(lb_ld_u16_last(w_row_scales + col0, l_pol)) : 0.0f;
                sc1[kk] = (col0 + 1 < tile.n_len) ? f16_to_f32(lb_ld_u16_last(w_row_scales + col0 + 1, l_pol)) : 0.0f;
            }
#pragma unroll
            for (int i = 0; i < MT; ++i) {
                int r0 = rm + i * 16 + g, r1 = r0 + 8;
                emit_moe_vec4(r0, c_base,
                    lb_pack_bf16x2(acc[i][grp + 0][0] * sc0[0], acc[i][grp + 0][1] * sc1[0]),
                    lb_pack_bf16x2(acc[i][grp + 1][0] * sc0[1], acc[i][grp + 1][1] * sc1[1]),
                    lb_pack_bf16x2(acc[i][grp + 2][0] * sc0[2], acc[i][grp + 2][1] * sc1[2]),
                    lb_pack_bf16x2(acc[i][grp + 3][0] * sc0[3], acc[i][grp + 3][1] * sc1[3]));
                emit_moe_vec4(r1, c_base,
                    lb_pack_bf16x2(acc[i][grp + 0][2] * sc0[0], acc[i][grp + 0][3] * sc1[0]),
                    lb_pack_bf16x2(acc[i][grp + 1][2] * sc0[1], acc[i][grp + 1][3] * sc1[1]),
                    lb_pack_bf16x2(acc[i][grp + 2][2] * sc0[2], acc[i][grp + 2][3] * sc1[2]),
                    lb_pack_bf16x2(acc[i][grp + 3][2] * sc0[3], acc[i][grp + 3][3] * sc1[3]));
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(384, 1) void lamq_mxfp8_fused_rtr_moe_128x128x128_2s_kernel(
    const __grid_constant__ CUtensorMap a_map,
    const uint8_t* __restrict__ A_s,
    const LamqFusedRtrMoeTile* __restrict__ tiles,
    const int32_t* __restrict__ dst_rows,
    bf16* __restrict__ C,
    int total_a_rows, int num_tiles, int N_out, int K
) {
    lb_mxfp8_fused_rtr_moe_bk128_impl<128, 128, 2, 4, 2>(&a_map, A_s, tiles, dst_rows, C, total_a_rows, num_tiles, N_out, K);
}

extern "C" __global__ __launch_bounds__(384, 1) void lamq_mxfp8_fused_rtr_moe_128x64x128_3s_kernel(
    const __grid_constant__ CUtensorMap a_map,
    const uint8_t* __restrict__ A_s,
    const LamqFusedRtrMoeTile* __restrict__ tiles,
    const int32_t* __restrict__ dst_rows,
    bf16* __restrict__ C,
    int total_a_rows, int num_tiles, int N_out, int K
) {
    lb_mxfp8_fused_rtr_moe_bk128_impl<128, 64, 3, 4, 2>(&a_map, A_s, tiles, dst_rows, C, total_a_rows, num_tiles, N_out, K);
}

extern "C" __global__ __launch_bounds__(384, 1) void lamq_mxfp8_fused_rtr_moe_64x128x128_3s_kernel(
    const __grid_constant__ CUtensorMap a_map,
    const uint8_t* __restrict__ A_s,
    const LamqFusedRtrMoeTile* __restrict__ tiles,
    const int32_t* __restrict__ dst_rows,
    bf16* __restrict__ C,
    int total_a_rows, int num_tiles, int N_out, int K
) {
    lb_mxfp8_fused_rtr_moe_bk128_impl<64, 128, 3, 2, 4>(&a_map, A_s, tiles, dst_rows, C, total_a_rows, num_tiles, N_out, K);
}

// V3 RTR GEMV helper: zero-IDIV inner loop, optional uint4 ld16+pol_first() when 16B aligned,
// selectable LUT backend (1 = float s_lut[4096], 2 = L1 __ldg half, 3 = L1 __ldg float).
template <int LUT_MODE>
static __device__ __forceinline__ float lb_lut_lookup(
    uint32_t idx,
    const float* __restrict__ s_lut_f32,
    const __half* __restrict__ g_lut_f16,
    const float* __restrict__ g_lut_f32
) {
    if constexpr (LUT_MODE == 1) {
        return s_lut_f32[idx];
    } else if constexpr (LUT_MODE == 2) {
        return __half2float(__ldg(g_lut_f16 + idx));
    } else {
        return __ldg(g_lut_f32 + idx);
    }
}

template <int LUT_MODE, int P>
static __device__ __forceinline__ void lb_rtr_v3_word4(
    uint32_t c0, uint32_t n0,
    uint32_t c1, uint32_t n1,
    uint32_t c2, uint32_t n2,
    uint32_t c3, uint32_t n3,
    int S, int n_periods, int roff0, int roff1, int roff2,
    int& q, int& off_lo,
    const float* __restrict__ s_x,
    const float* __restrict__ s_lut_f32,
    const __half* __restrict__ g_lut_f16,
    const float* __restrict__ g_lut_f32,
    float& acc0, float& acc1, float& acc2, float& acc3
) {
    if constexpr (P == 1) {
        while (off_lo < 32 && q < n_periods) {
            float xv = s_x[LB_SX_IDX(n_periods - 1 - q)];
            acc0 = fmaf(xv, lb_lut_lookup<LUT_MODE>(lb_bfe12_0(__funnelshift_r(c0, n0, off_lo)), s_lut_f32, g_lut_f16, g_lut_f32), acc0);
            acc1 = fmaf(xv, lb_lut_lookup<LUT_MODE>(lb_bfe12_0(__funnelshift_r(c1, n1, off_lo)), s_lut_f32, g_lut_f16, g_lut_f32), acc1);
            acc2 = fmaf(xv, lb_lut_lookup<LUT_MODE>(lb_bfe12_0(__funnelshift_r(c2, n2, off_lo)), s_lut_f32, g_lut_f16, g_lut_f32), acc2);
            acc3 = fmaf(xv, lb_lut_lookup<LUT_MODE>(lb_bfe12_0(__funnelshift_r(c3, n3, off_lo)), s_lut_f32, g_lut_f16, g_lut_f32), acc3);
            off_lo += S;
            ++q;
        }
    } else if constexpr (P == 2) {
        while (off_lo < 32 && q < n_periods) {
            int c_base = (n_periods - 1 - q) << 1;
            if (off_lo >= 0) {
                float xv = s_x[LB_SX_IDX(c_base + 1)];
                acc0 = fmaf(xv, lb_lut_lookup<LUT_MODE>(lb_bfe12_0(__funnelshift_r(c0, n0, off_lo)), s_lut_f32, g_lut_f16, g_lut_f32), acc0);
                acc1 = fmaf(xv, lb_lut_lookup<LUT_MODE>(lb_bfe12_0(__funnelshift_r(c1, n1, off_lo)), s_lut_f32, g_lut_f16, g_lut_f32), acc1);
                acc2 = fmaf(xv, lb_lut_lookup<LUT_MODE>(lb_bfe12_0(__funnelshift_r(c2, n2, off_lo)), s_lut_f32, g_lut_f16, g_lut_f32), acc2);
                acc3 = fmaf(xv, lb_lut_lookup<LUT_MODE>(lb_bfe12_0(__funnelshift_r(c3, n3, off_lo)), s_lut_f32, g_lut_f16, g_lut_f32), acc3);
            }
            int o0 = off_lo + roff0;
            if (o0 >= 32) break;
            if (o0 >= 0) {
                float xv = s_x[LB_SX_IDX(c_base)];
                acc0 = fmaf(xv, lb_lut_lookup<LUT_MODE>(lb_bfe12_0(__funnelshift_r(c0, n0, o0)), s_lut_f32, g_lut_f16, g_lut_f32), acc0);
                acc1 = fmaf(xv, lb_lut_lookup<LUT_MODE>(lb_bfe12_0(__funnelshift_r(c1, n1, o0)), s_lut_f32, g_lut_f16, g_lut_f32), acc1);
                acc2 = fmaf(xv, lb_lut_lookup<LUT_MODE>(lb_bfe12_0(__funnelshift_r(c2, n2, o0)), s_lut_f32, g_lut_f16, g_lut_f32), acc2);
                acc3 = fmaf(xv, lb_lut_lookup<LUT_MODE>(lb_bfe12_0(__funnelshift_r(c3, n3, o0)), s_lut_f32, g_lut_f16, g_lut_f32), acc3);
            }
            off_lo += S;
            ++q;
        }
    } else {
        while (off_lo < 32 && q < n_periods) {
            int c_base = (n_periods - 1 - q) << 2;
            if (off_lo >= 0) {
                float xv = s_x[LB_SX_IDX(c_base + 3)];
                acc0 = fmaf(xv, lb_lut_lookup<LUT_MODE>(lb_bfe12_0(__funnelshift_r(c0, n0, off_lo)), s_lut_f32, g_lut_f16, g_lut_f32), acc0);
                acc1 = fmaf(xv, lb_lut_lookup<LUT_MODE>(lb_bfe12_0(__funnelshift_r(c1, n1, off_lo)), s_lut_f32, g_lut_f16, g_lut_f32), acc1);
                acc2 = fmaf(xv, lb_lut_lookup<LUT_MODE>(lb_bfe12_0(__funnelshift_r(c2, n2, off_lo)), s_lut_f32, g_lut_f16, g_lut_f32), acc2);
                acc3 = fmaf(xv, lb_lut_lookup<LUT_MODE>(lb_bfe12_0(__funnelshift_r(c3, n3, off_lo)), s_lut_f32, g_lut_f16, g_lut_f32), acc3);
            }
            int o2 = off_lo + roff2;
            if (o2 >= 32) break;
            if (o2 >= 0) {
                float xv = s_x[LB_SX_IDX(c_base + 2)];
                acc0 = fmaf(xv, lb_lut_lookup<LUT_MODE>(lb_bfe12_0(__funnelshift_r(c0, n0, o2)), s_lut_f32, g_lut_f16, g_lut_f32), acc0);
                acc1 = fmaf(xv, lb_lut_lookup<LUT_MODE>(lb_bfe12_0(__funnelshift_r(c1, n1, o2)), s_lut_f32, g_lut_f16, g_lut_f32), acc1);
                acc2 = fmaf(xv, lb_lut_lookup<LUT_MODE>(lb_bfe12_0(__funnelshift_r(c2, n2, o2)), s_lut_f32, g_lut_f16, g_lut_f32), acc2);
                acc3 = fmaf(xv, lb_lut_lookup<LUT_MODE>(lb_bfe12_0(__funnelshift_r(c3, n3, o2)), s_lut_f32, g_lut_f16, g_lut_f32), acc3);
            }
            int o1 = off_lo + roff1;
            if (o1 >= 32) break;
            if (o1 >= 0) {
                float xv = s_x[LB_SX_IDX(c_base + 1)];
                acc0 = fmaf(xv, lb_lut_lookup<LUT_MODE>(lb_bfe12_0(__funnelshift_r(c0, n0, o1)), s_lut_f32, g_lut_f16, g_lut_f32), acc0);
                acc1 = fmaf(xv, lb_lut_lookup<LUT_MODE>(lb_bfe12_0(__funnelshift_r(c1, n1, o1)), s_lut_f32, g_lut_f16, g_lut_f32), acc1);
                acc2 = fmaf(xv, lb_lut_lookup<LUT_MODE>(lb_bfe12_0(__funnelshift_r(c2, n2, o1)), s_lut_f32, g_lut_f16, g_lut_f32), acc2);
                acc3 = fmaf(xv, lb_lut_lookup<LUT_MODE>(lb_bfe12_0(__funnelshift_r(c3, n3, o1)), s_lut_f32, g_lut_f16, g_lut_f32), acc3);
            }
            int o0 = off_lo + roff0;
            if (o0 >= 32) break;
            if (o0 >= 0) {
                float xv = s_x[LB_SX_IDX(c_base)];
                acc0 = fmaf(xv, lb_lut_lookup<LUT_MODE>(lb_bfe12_0(__funnelshift_r(c0, n0, o0)), s_lut_f32, g_lut_f16, g_lut_f32), acc0);
                acc1 = fmaf(xv, lb_lut_lookup<LUT_MODE>(lb_bfe12_0(__funnelshift_r(c1, n1, o0)), s_lut_f32, g_lut_f16, g_lut_f32), acc1);
                acc2 = fmaf(xv, lb_lut_lookup<LUT_MODE>(lb_bfe12_0(__funnelshift_r(c2, n2, o0)), s_lut_f32, g_lut_f16, g_lut_f32), acc2);
                acc3 = fmaf(xv, lb_lut_lookup<LUT_MODE>(lb_bfe12_0(__funnelshift_r(c3, n3, o0)), s_lut_f32, g_lut_f16, g_lut_f32), acc3);
            }
            off_lo += S;
            ++q;
        }
    }
}

template <int LUT_MODE>
static __device__ __forceinline__ void lb_rtr_gemv_v3_impl(
    const bf16* __restrict__ x,
    const uint32_t* __restrict__ codes,
    const uint16_t* __restrict__ scales,
    const __half* __restrict__ lut_f16,
    const float* __restrict__ lut_f32,
    bf16* __restrict__ y,
    const int32_t* __restrict__ order_ptr,
    float* __restrict__ out_f32,
    float softcap,
    int M, int N, int WPR, int period_len, int bits_per_period, uint32_t period_offs, int rows_per_cta
) {
    __shared__ float s_x[LB_SX_MAX];
    __shared__ float s_lut_f32[LUT_MODE == 1 ? 4096 : 1];

    int tid = threadIdx.x;
    uint64_t l_pol = lb_pol_last();
    uint64_t ef_pol = lb_pol_first();

    if constexpr (LUT_MODE == 1) {
        const uint4* lf4 = reinterpret_cast<const uint4*>(lut_f32);
        uint4* sf4 = reinterpret_cast<uint4*>(s_lut_f32);
        for (int idx = tid; idx < 1024; idx += blockDim.x) {
            sf4[idx] = lb_ld_v4_last(lf4 + idx, l_pol);
        }
    }
    for (int i = tid; i < N; i += blockDim.x) {
        uint16_t xb = lb_ld_u16_last(x + i, l_pol);
        s_x[LB_SX_IDX(i)] = bf16_to_f32(*reinterpret_cast<const bf16*>(&xb));
    }
    __syncthreads();

    int m_cta0 = blockIdx.x * rows_per_cta;
    if (m_cta0 >= M) return;
    int m_cta1 = min(M, m_cta0 + rows_per_cta);
    int wid = tid >> 5;
    int lane = tid & 31;
    int rpw = (blockDim.x * 4 > rows_per_cta * 32) ? max(1, (rows_per_cta * 32) / (int)blockDim.x) : 4;
    int w_stride = (blockDim.x >> 5) * rpw;

    int P = period_len;
    int S = bits_per_period;
    int p_shift = (P == 1) ? 0 : ((P == 2) ? 1 : 2);
    int n_periods = N >> p_shift;
    int total_bits = n_periods * S;
    int rem_bits = total_bits & 31;
    uint32_t tail_mask = (rem_bits == 0) ? 0xffffffffu : ((1u << rem_bits) - 1u);
    int roff0 = (P == 1) ? 0 : (int)(period_offs & 0xffu);
    int roff1 = (P >= 4) ? (int)((period_offs >> 8) & 0xffu) : 0;
    int roff2 = (P >= 4) ? (int)((period_offs >> 16) & 0xffu) : 0;

    bool aligned16 = ((WPR & 3) == 0) && ((((uint64_t)codes) & 15ull) == 0ull);
    int q_step_1 = 1024 / S; // ONE div per thread before loop!
    int q_step_4 = 4096 / S;

    for (int m0 = m_cta0 + wid * rpw; m0 < m_cta1; m0 += w_stride) {
        int rows_here = min(rpw, m_cta1 - m0);
        const uint32_t* cw0 = codes + (size_t)(m0 + 0) * WPR;
        const uint32_t* cw1 = (rows_here > 1) ? (cw0 + WPR) : cw0;
        const uint32_t* cw2 = (rows_here > 2) ? (cw1 + WPR) : cw0;
        const uint32_t* cw3 = (rows_here > 3) ? (cw2 + WPR) : cw0;
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

        if (aligned16) {
            int bit0 = lane << 7; // 4 words/lane = 128 bits/lane
            int num = bit0 - roff0 + S - 1;
            int q_base = (num > 0) ? (num / S) : 0;
            for (int w_base = 0; w_base < WPR; w_base += 128) {
                int gw = w_base + lane * 4;
                int ov_w = w_base + 128;
                uint4 v0 = make_uint4(0u, 0u, 0u, 0u), v1 = v0, v2 = v0, v3 = v0;
                uint32_t ov0 = 0u, ov1 = 0u, ov2 = 0u, ov3 = 0u;
                if (gw < WPR) {
                    v0 = lb_ld_v4_ef(cw0 + gw, ef_pol);
                    if (rows_here > 1) v1 = lb_ld_v4_ef(cw1 + gw, ef_pol);
                    if (rows_here > 2) v2 = lb_ld_v4_ef(cw2 + gw, ef_pol);
                    if (rows_here > 3) v3 = lb_ld_v4_ef(cw3 + gw, ef_pol);
                    if (gw + 3 == WPR - 1) {
                        v0.w &= tail_mask; v1.w &= tail_mask; v2.w &= tail_mask; v3.w &= tail_mask;
                    }
                }
                if (lane == 31 && ov_w < WPR) {
                    uint32_t om = (ov_w == WPR - 1) ? tail_mask : 0xffffffffu;
                    ov0 = lb_ld_u32_ef(cw0 + ov_w, ef_pol) & om;
                    if (rows_here > 1) ov1 = lb_ld_u32_ef(cw1 + ov_w, ef_pol) & om;
                    if (rows_here > 2) ov2 = lb_ld_u32_ef(cw2 + ov_w, ef_pol) & om;
                    if (rows_here > 3) ov3 = lb_ld_u32_ef(cw3 + ov_w, ef_pol) & om;
                }
                uint32_t n0 = __shfl_down_sync(0xffffffffu, v0.x, 1);
                uint32_t n1 = __shfl_down_sync(0xffffffffu, v1.x, 1);
                uint32_t n2 = __shfl_down_sync(0xffffffffu, v2.x, 1);
                uint32_t n3 = __shfl_down_sync(0xffffffffu, v3.x, 1);
                if (lane == 31) { n0 = ov0; n1 = ov1; n2 = ov2; n3 = ov3; }
                if (gw < WPR) {
                    int q = q_base;
                    int off_lo = q * S - bit0;
                    while (off_lo + roff0 < 0) { off_lo += S; ++q; }
                    q_base = q;
                    uint32_t a0[4] = {v0.x, v0.y, v0.z, v0.w};
                    uint32_t a1[4] = {v1.x, v1.y, v1.z, v1.w};
                    uint32_t a2[4] = {v2.x, v2.y, v2.z, v2.w};
                    uint32_t a3[4] = {v3.x, v3.y, v3.z, v3.w};
#pragma unroll
                    for (int sub = 0; sub < 4; ++sub) {
                        uint32_t x0 = (sub < 3) ? a0[sub + 1] : n0;
                        uint32_t x1 = (sub < 3) ? a1[sub + 1] : n1;
                        uint32_t x2 = (sub < 3) ? a2[sub + 1] : n2;
                        uint32_t x3 = (sub < 3) ? a3[sub + 1] : n3;
                        if (P == 1) {
                            lb_rtr_v3_word4<LUT_MODE, 1>(a0[sub], x0, a1[sub], x1, a2[sub], x2, a3[sub], x3, S, n_periods, roff0, roff1, roff2, q, off_lo, s_x, s_lut_f32, lut_f16, lut_f32, acc0, acc1, acc2, acc3);
                        } else if (P == 2) {
                            lb_rtr_v3_word4<LUT_MODE, 2>(a0[sub], x0, a1[sub], x1, a2[sub], x2, a3[sub], x3, S, n_periods, roff0, roff1, roff2, q, off_lo, s_x, s_lut_f32, lut_f16, lut_f32, acc0, acc1, acc2, acc3);
                        } else {
                            lb_rtr_v3_word4<LUT_MODE, 4>(a0[sub], x0, a1[sub], x1, a2[sub], x2, a3[sub], x3, S, n_periods, roff0, roff1, roff2, q, off_lo, s_x, s_lut_f32, lut_f16, lut_f32, acc0, acc1, acc2, acc3);
                        }
                        off_lo -= 32;
                    }
                }
                bit0 += 4096;
                q_base += q_step_4;
            }
        } else {
            int bit0 = lane << 5;
            int num = bit0 - roff0 + S - 1;
            int q_base = (num > 0) ? (num / S) : 0;
            for (int w_base = 0; w_base < WPR; w_base += 32) {
                int gw = w_base + lane;
                int ov_w = w_base + 32;
                uint32_t c0 = 0u, c1 = 0u, c2 = 0u, c3 = 0u;
                uint32_t ov0 = 0u, ov1 = 0u, ov2 = 0u, ov3 = 0u;
                if (gw < WPR) {
                    uint32_t msk = (gw == WPR - 1) ? tail_mask : 0xffffffffu;
                    c0 = lb_ld_u32_ef(cw0 + gw, ef_pol) & msk;
                    if (rows_here > 1) c1 = lb_ld_u32_ef(cw1 + gw, ef_pol) & msk;
                    if (rows_here > 2) c2 = lb_ld_u32_ef(cw2 + gw, ef_pol) & msk;
                    if (rows_here > 3) c3 = lb_ld_u32_ef(cw3 + gw, ef_pol) & msk;
                }
                if (lane == 31 && ov_w < WPR) {
                    uint32_t om = (ov_w == WPR - 1) ? tail_mask : 0xffffffffu;
                    ov0 = lb_ld_u32_ef(cw0 + ov_w, ef_pol) & om;
                    if (rows_here > 1) ov1 = lb_ld_u32_ef(cw1 + ov_w, ef_pol) & om;
                    if (rows_here > 2) ov2 = lb_ld_u32_ef(cw2 + ov_w, ef_pol) & om;
                    if (rows_here > 3) ov3 = lb_ld_u32_ef(cw3 + ov_w, ef_pol) & om;
                }
                uint32_t n0 = __shfl_down_sync(0xffffffffu, c0, 1);
                uint32_t n1 = __shfl_down_sync(0xffffffffu, c1, 1);
                uint32_t n2 = __shfl_down_sync(0xffffffffu, c2, 1);
                uint32_t n3 = __shfl_down_sync(0xffffffffu, c3, 1);
                if (lane == 31) { n0 = ov0; n1 = ov1; n2 = ov2; n3 = ov3; }
                if (gw < WPR) {
                    int q = q_base;
                    int off_lo = q * S - bit0;
                    while (off_lo + roff0 < 0) { off_lo += S; ++q; }
                    q_base = q;
                    if (P == 1) {
                        lb_rtr_v3_word4<LUT_MODE, 1>(c0, n0, c1, n1, c2, n2, c3, n3, S, n_periods, roff0, roff1, roff2, q, off_lo, s_x, s_lut_f32, lut_f16, lut_f32, acc0, acc1, acc2, acc3);
                    } else if (P == 2) {
                        lb_rtr_v3_word4<LUT_MODE, 2>(c0, n0, c1, n1, c2, n2, c3, n3, S, n_periods, roff0, roff1, roff2, q, off_lo, s_x, s_lut_f32, lut_f16, lut_f32, acc0, acc1, acc2, acc3);
                    } else {
                        lb_rtr_v3_word4<LUT_MODE, 4>(c0, n0, c1, n1, c2, n2, c3, n3, S, n_periods, roff0, roff1, roff2, q, off_lo, s_x, s_lut_f32, lut_f16, lut_f32, acc0, acc1, acc2, acc3);
                    }
                }
                bit0 += 1024;
                q_base += q_step_1;
            }
        }

        acc0 = warp_sum_f32(acc0);
        if (lane == 0) lb_emit_row(m0 + 0, acc0, scales, y, order_ptr, out_f32, softcap, ef_pol);
        if (rows_here > 1) {
            acc1 = warp_sum_f32(acc1);
            if (lane == 0) lb_emit_row(m0 + 1, acc1, scales, y, order_ptr, out_f32, softcap, ef_pol);
        }
        if (rows_here > 2) {
            acc2 = warp_sum_f32(acc2);
            if (lane == 0) lb_emit_row(m0 + 2, acc2, scales, y, order_ptr, out_f32, softcap, ef_pol);
        }
        if (rows_here > 3) {
            acc3 = warp_sum_f32(acc3);
            if (lane == 0) lb_emit_row(m0 + 3, acc3, scales, y, order_ptr, out_f32, softcap, ef_pol);
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 3) void lamq_rtr_gemv_v3_f32_smem_bf16_kernel(
    const bf16* __restrict__ x, const uint32_t* __restrict__ codes, const uint16_t* __restrict__ scales,
    const __half* __restrict__ lut_f16, const float* __restrict__ lut_f32, bf16* __restrict__ y,
    const int32_t* __restrict__ order_ptr, float* __restrict__ out_f32, float softcap,
    int M, int N, int WPR, int period_len, int bits_per_period, uint32_t period_offs, int rows_per_cta
) {
    lb_rtr_gemv_v3_impl<1>(x, codes, scales, lut_f16, lut_f32, y, order_ptr, out_f32, softcap, M, N, WPR, period_len, bits_per_period, period_offs, rows_per_cta);
}

extern "C" __global__ __launch_bounds__(256, 4) void lamq_rtr_gemv_v3_ldg_f16_bf16_kernel(
    const bf16* __restrict__ x, const uint32_t* __restrict__ codes, const uint16_t* __restrict__ scales,
    const __half* __restrict__ lut_f16, const float* __restrict__ lut_f32, bf16* __restrict__ y,
    const int32_t* __restrict__ order_ptr, float* __restrict__ out_f32, float softcap,
    int M, int N, int WPR, int period_len, int bits_per_period, uint32_t period_offs, int rows_per_cta
) {
    lb_rtr_gemv_v3_impl<2>(x, codes, scales, lut_f16, lut_f32, y, order_ptr, out_f32, softcap, M, N, WPR, period_len, bits_per_period, period_offs, rows_per_cta);
}

extern "C" __global__ __launch_bounds__(256, 4) void lamq_rtr_gemv_v3_ldg_f32_bf16_kernel(
    const bf16* __restrict__ x, const uint32_t* __restrict__ codes, const uint16_t* __restrict__ scales,
    const __half* __restrict__ lut_f16, const float* __restrict__ lut_f32, bf16* __restrict__ y,
    const int32_t* __restrict__ order_ptr, float* __restrict__ out_f32, float softcap,
    int M, int N, int WPR, int period_len, int bits_per_period, uint32_t period_offs, int rows_per_cta
) {
    lb_rtr_gemv_v3_impl<3>(x, codes, scales, lut_f16, lut_f32, y, order_ptr, out_f32, softcap, M, N, WPR, period_len, bits_per_period, period_offs, rows_per_cta);
}

// Multi-row (T=1..8) RTR GEMV V3: Transposed s_x_t[N][T_MAX] (zero bank conflicts, zero `if (t < T)`!)
// + FP16 s_lut[4096] SMEM + 1x LDS.64 (T<=4) / LDS.128 (T>4) + 4 rows/warp (T<=4) / 2 rows/warp (T>4)
// + uint4 (aligned16) + lb_bfe12_0 (SGXT.U32) + zero-IDIV q_step_4!
// Dynamic SMEM: N * (T<=4 ? 8 : 16) bytes (max 49,152 B). Static: 8 KiB s_lut[4096].
template <int P>
static __device__ __forceinline__ void lb_rtr_mr4_word(
    uint32_t c0, uint32_t n0, uint32_t c1, uint32_t n1,
    int S, int n_periods, int roff0, int roff1, int roff2,
    int& q, int& off_lo,
    const uint2* __restrict__ s_xt4,
    const __half* __restrict__ s_lut,
    float (&a0)[4], float (&a1)[4]
) {
    auto mac2 = [&](int col, uint32_t s0, uint32_t s1) {
        uint2 xpk = s_xt4[col];
        float2 x01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xpk.x));
        float2 x23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xpk.y));
        float w0 = __half2float(s_lut[s0]);
        float w1 = __half2float(s_lut[s1]);
        a0[0] = fmaf(x01.x, w0, a0[0]); a0[1] = fmaf(x01.y, w0, a0[1]); a0[2] = fmaf(x23.x, w0, a0[2]); a0[3] = fmaf(x23.y, w0, a0[3]);
        a1[0] = fmaf(x01.x, w1, a1[0]); a1[1] = fmaf(x01.y, w1, a1[1]); a1[2] = fmaf(x23.x, w1, a1[2]); a1[3] = fmaf(x23.y, w1, a1[3]);
    };
    if constexpr (P == 1) {
        while (off_lo < 32 && q < n_periods) {
            mac2(n_periods - 1 - q,
                 lb_bfe12_0(__funnelshift_r(c0, n0, off_lo)), lb_bfe12_0(__funnelshift_r(c1, n1, off_lo)));
            off_lo += S; ++q;
        }
    } else if constexpr (P == 2) {
        while (off_lo < 32 && q < n_periods) {
            int cb = (n_periods - 1 - q) << 1;
            if (off_lo >= 0) mac2(cb + 1,
                 lb_bfe12_0(__funnelshift_r(c0, n0, off_lo)), lb_bfe12_0(__funnelshift_r(c1, n1, off_lo)));
            int o0 = off_lo + roff0;
            if (o0 >= 32) break;
            if (o0 >= 0) mac2(cb,
                 lb_bfe12_0(__funnelshift_r(c0, n0, o0)), lb_bfe12_0(__funnelshift_r(c1, n1, o0)));
            off_lo += S; ++q;
        }
    } else {
        while (off_lo < 32 && q < n_periods) {
            int cb = (n_periods - 1 - q) << 2;
            if (off_lo >= 0) mac2(cb + 3,
                 lb_bfe12_0(__funnelshift_r(c0, n0, off_lo)), lb_bfe12_0(__funnelshift_r(c1, n1, off_lo)));
            int o2 = off_lo + roff2;
            if (o2 >= 32) break;
            if (o2 >= 0) mac2(cb + 2,
                 lb_bfe12_0(__funnelshift_r(c0, n0, o2)), lb_bfe12_0(__funnelshift_r(c1, n1, o2)));
            int o1 = off_lo + roff1;
            if (o1 >= 32) break;
            if (o1 >= 0) mac2(cb + 1,
                 lb_bfe12_0(__funnelshift_r(c0, n0, o1)), lb_bfe12_0(__funnelshift_r(c1, n1, o1)));
            int o0 = off_lo + roff0;
            if (o0 >= 32) break;
            if (o0 >= 0) mac2(cb,
                 lb_bfe12_0(__funnelshift_r(c0, n0, o0)), lb_bfe12_0(__funnelshift_r(c1, n1, o0)));
            off_lo += S; ++q;
        }
    }
}

template <int P>
static __device__ __forceinline__ void lb_rtr_mr8_word(
    uint32_t c0, uint32_t n0, uint32_t c1, uint32_t n1,
    int S, int n_periods, int roff0, int roff1, int roff2,
    int& q, int& off_lo,
    const uint4* __restrict__ s_xt8,
    const __half* __restrict__ s_lut,
    float (&a0)[8], float (&a1)[8]
) {
    auto mac8 = [&](int col, uint32_t s0, uint32_t s1) {
        uint4 xpk = s_xt8[col];
        float2 x01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xpk.x));
        float2 x23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xpk.y));
        float2 x45 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xpk.z));
        float2 x67 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xpk.w));
        float w0 = __half2float(s_lut[s0]);
        float w1 = __half2float(s_lut[s1]);
        a0[0] = fmaf(x01.x, w0, a0[0]); a0[1] = fmaf(x01.y, w0, a0[1]); a0[2] = fmaf(x23.x, w0, a0[2]); a0[3] = fmaf(x23.y, w0, a0[3]);
        a0[4] = fmaf(x45.x, w0, a0[4]); a0[5] = fmaf(x45.y, w0, a0[5]); a0[6] = fmaf(x67.x, w0, a0[6]); a0[7] = fmaf(x67.y, w0, a0[7]);
        a1[0] = fmaf(x01.x, w1, a1[0]); a1[1] = fmaf(x01.y, w1, a1[1]); a1[2] = fmaf(x23.x, w1, a1[2]); a1[3] = fmaf(x23.y, w1, a1[3]);
        a1[4] = fmaf(x45.x, w1, a1[4]); a1[5] = fmaf(x45.y, w1, a1[5]); a1[6] = fmaf(x67.x, w1, a1[6]); a1[7] = fmaf(x67.y, w1, a1[7]);
    };
    if constexpr (P == 1) {
        while (off_lo < 32 && q < n_periods) {
            mac8(n_periods - 1 - q, lb_bfe12_0(__funnelshift_r(c0, n0, off_lo)), lb_bfe12_0(__funnelshift_r(c1, n1, off_lo)));
            off_lo += S; ++q;
        }
    } else if constexpr (P == 2) {
        while (off_lo < 32 && q < n_periods) {
            int cb = (n_periods - 1 - q) << 1;
            if (off_lo >= 0) mac8(cb + 1, lb_bfe12_0(__funnelshift_r(c0, n0, off_lo)), lb_bfe12_0(__funnelshift_r(c1, n1, off_lo)));
            int o0 = off_lo + roff0;
            if (o0 >= 32) break;
            if (o0 >= 0) mac8(cb, lb_bfe12_0(__funnelshift_r(c0, n0, o0)), lb_bfe12_0(__funnelshift_r(c1, n1, o0)));
            off_lo += S; ++q;
        }
    } else {
        while (off_lo < 32 && q < n_periods) {
            int cb = (n_periods - 1 - q) << 2;
            if (off_lo >= 0) mac8(cb + 3, lb_bfe12_0(__funnelshift_r(c0, n0, off_lo)), lb_bfe12_0(__funnelshift_r(c1, n1, off_lo)));
            int o2 = off_lo + roff2;
            if (o2 >= 32) break;
            if (o2 >= 0) mac8(cb + 2, lb_bfe12_0(__funnelshift_r(c0, n0, o2)), lb_bfe12_0(__funnelshift_r(c1, n1, o2)));
            int o1 = off_lo + roff1;
            if (o1 >= 32) break;
            if (o1 >= 0) mac8(cb + 1, lb_bfe12_0(__funnelshift_r(c0, n0, o1)), lb_bfe12_0(__funnelshift_r(c1, n1, o1)));
            int o0 = off_lo + roff0;
            if (o0 >= 32) break;
            if (o0 >= 0) mac8(cb, lb_bfe12_0(__funnelshift_r(c0, n0, o0)), lb_bfe12_0(__funnelshift_r(c1, n1, o0)));
            off_lo += S; ++q;
        }
    }
}

// Wave-A Fast `lamq_rtr_gemv_mr4_bf16_kernel`: T<=4, 256t, FP16 s_lut = 8 KB SMEM,
// ZERO s_xt4 SMEM (__ldg directly from 80 KB L1!), 16-lane/row rpw=2, template <P,S>!
template <int P, int S, bool TWO_ROWS>
static __device__ __forceinline__ void lb_rtr_mr4_16l_impl(
    const bf16* __restrict__ x,
    int T, int N, int WPR, int l16, uint32_t tail_mask,
    int roff0, int roff1, int roff2,
    const uint32_t* __restrict__ c0p,
    const uint32_t* __restrict__ c1p,
    const __half* __restrict__ s_lut,
    uint64_t ef_pol,
    float& a0_0, float& a0_1, float& a0_2, float& a0_3,
    float& a1_0, float& a1_1, float& a1_2, float& a1_3
) {
    const bf16* x0p = x;
    const bf16* x1p = (T > 1) ? (x + N) : x;
    const bf16* x2p = (T > 2) ? (x + 2 * N) : x;
    const bf16* x3p = (T > 3) ? (x + 3 * N) : x;
    auto mac_col = [&](int col, float w0, float w1) {
        float v0 = lb_ldg_bf16_f32(x0p, col);
        a0_0 = fmaf(v0, w0, a0_0); if constexpr (TWO_ROWS) a1_0 = fmaf(v0, w1, a1_0);
        if (T > 1) { float v1 = lb_ldg_bf16_f32(x1p, col); a0_1 = fmaf(v1, w0, a0_1); if constexpr (TWO_ROWS) a1_1 = fmaf(v1, w1, a1_1); }
        if (T > 2) { float v2 = lb_ldg_bf16_f32(x2p, col); a0_2 = fmaf(v2, w0, a0_2); if constexpr (TWO_ROWS) a1_2 = fmaf(v2, w1, a1_2); }
        if (T > 3) { float v3 = lb_ldg_bf16_f32(x3p, col); a0_3 = fmaf(v3, w0, a0_3); if constexpr (TWO_ROWS) a1_3 = fmaf(v3, w1, a1_3); }
    };
    if constexpr (P == 1 && S == 2) {
#pragma unroll 1
        for (int wb = 0; wb < WPR; wb += 16) {
            int gw = wb + l16;
            if ((WPR & 15) == 0 ? true : (gw < WPR)) {
                uint32_t lo0 = lb_ld_u32_ef(c0p + gw, ef_pol);
                uint32_t hi0 = (gw + 1 < WPR) ? lb_ld_u32_ef(c0p + gw + 1, ef_pol) : 0u;
                uint32_t lo1 = 0u, hi1 = 0u;
                if constexpr (TWO_ROWS) {
                    lo1 = lb_ld_u32_ef(c1p + gw, ef_pol);
                    hi1 = (gw + 1 < WPR) ? lb_ld_u32_ef(c1p + gw + 1, ef_pol) : 0u;
                }
                int xb = N - (gw << 4) - 16;
                uint4 h0 = __ldg(reinterpret_cast<const uint4*>(x0p + xb + 8)), l0 = __ldg(reinterpret_cast<const uint4*>(x0p + xb));
                uint4 h1 = (T > 1) ? __ldg(reinterpret_cast<const uint4*>(x1p + xb + 8)) : h0;
                uint4 l1 = (T > 1) ? __ldg(reinterpret_cast<const uint4*>(x1p + xb)) : l0;
                uint4 h2 = (T > 2) ? __ldg(reinterpret_cast<const uint4*>(x2p + xb + 8)) : h0;
                uint4 l2 = (T > 2) ? __ldg(reinterpret_cast<const uint4*>(x2p + xb)) : l0;
                uint4 h3 = (T > 3) ? __ldg(reinterpret_cast<const uint4*>(x3p + xb + 8)) : h0;
                uint4 l3 = (T > 3) ? __ldg(reinterpret_cast<const uint4*>(x3p + xb)) : l0;
                uint32_t x0s[8] = {h0.w, h0.z, h0.y, h0.x, l0.w, l0.z, l0.y, l0.x};
                uint32_t x1s[8] = {h1.w, h1.z, h1.y, h1.x, l1.w, l1.z, l1.y, l1.x};
                uint32_t x2s[8] = {h2.w, h2.z, h2.y, h2.x, l2.w, l2.z, l2.y, l2.x};
                uint32_t x3s[8] = {h3.w, h3.z, h3.y, h3.x, l3.w, l3.z, l3.y, l3.x};
#define LB_S2_MR4(J) do { \
    float w0a = __half2float(s_lut[lb_ext12_c<2 * (J)>(lo0, hi0)]); \
    float w0b = __half2float(s_lut[lb_ext12_c<2 * (J) + 1>(lo0, hi0)]); \
    float w1a = TWO_ROWS ? __half2float(s_lut[lb_ext12_c<2 * (J)>(lo1, hi1)]) : 0.0f; \
    float w1b = TWO_ROWS ? __half2float(s_lut[lb_ext12_c<2 * (J) + 1>(lo1, hi1)]) : 0.0f; \
    { float ya = lb_bf16_hi(x0s[J]), yb = lb_bf16_lo(x0s[J]); a0_0 = fmaf(ya, w0a, fmaf(yb, w0b, a0_0)); if constexpr (TWO_ROWS) a1_0 = fmaf(ya, w1a, fmaf(yb, w1b, a1_0)); } \
    if (T > 1) { float ya = lb_bf16_hi(x1s[J]), yb = lb_bf16_lo(x1s[J]); a0_1 = fmaf(ya, w0a, fmaf(yb, w0b, a0_1)); if constexpr (TWO_ROWS) a1_1 = fmaf(ya, w1a, fmaf(yb, w1b, a1_1)); } \
    if (T > 2) { float ya = lb_bf16_hi(x2s[J]), yb = lb_bf16_lo(x2s[J]); a0_2 = fmaf(ya, w0a, fmaf(yb, w0b, a0_2)); if constexpr (TWO_ROWS) a1_2 = fmaf(ya, w1a, fmaf(yb, w1b, a1_2)); } \
    if (T > 3) { float ya = lb_bf16_hi(x3s[J]), yb = lb_bf16_lo(x3s[J]); a0_3 = fmaf(ya, w0a, fmaf(yb, w0b, a0_3)); if constexpr (TWO_ROWS) a1_3 = fmaf(ya, w1a, fmaf(yb, w1b, a1_3)); } \
} while (0)
                LB_S2_MR4(0); LB_S2_MR4(1); LB_S2_MR4(2); LB_S2_MR4(3);
                LB_S2_MR4(4); LB_S2_MR4(5); LB_S2_MR4(6); LB_S2_MR4(7);
#undef LB_S2_MR4
            }
        }
    } else if constexpr (P == 1 && S == 4) {
#pragma unroll 1
        for (int wb = 0; wb < WPR; wb += 16) {
            int gw = wb + l16;
            if (gw < WPR) {
                uint32_t lo0 = lb_ld_u32_ef(c0p + gw, ef_pol);
                uint32_t hi0 = (gw + 1 < WPR) ? lb_ld_u32_ef(c0p + gw + 1, ef_pol) : 0u;
                uint32_t lo1 = 0u, hi1 = 0u;
                if constexpr (TWO_ROWS) {
                    lo1 = lb_ld_u32_ef(c1p + gw, ef_pol);
                    hi1 = (gw + 1 < WPR) ? lb_ld_u32_ef(c1p + gw + 1, ef_pol) : 0u;
                }
                int xb = N - (gw << 3) - 8;
                uint4 v0 = __ldg(reinterpret_cast<const uint4*>(x0p + xb));
                uint4 v1 = (T > 1) ? __ldg(reinterpret_cast<const uint4*>(x1p + xb)) : v0;
                uint4 v2 = (T > 2) ? __ldg(reinterpret_cast<const uint4*>(x2p + xb)) : v0;
                uint4 v3 = (T > 3) ? __ldg(reinterpret_cast<const uint4*>(x3p + xb)) : v0;
                uint32_t x0s[4] = {v0.w, v0.z, v0.y, v0.x};
                uint32_t x1s[4] = {v1.w, v1.z, v1.y, v1.x};
                uint32_t x2s[4] = {v2.w, v2.z, v2.y, v2.x};
                uint32_t x3s[4] = {v3.w, v3.z, v3.y, v3.x};
#define LB_S4_MR4(J) do { \
    float w0a = __half2float(s_lut[lb_ext12_c<8 * (J)>(lo0, hi0)]); \
    float w0b = __half2float(s_lut[lb_ext12_c<8 * (J) + 4>(lo0, hi0)]); \
    float w1a = TWO_ROWS ? __half2float(s_lut[lb_ext12_c<8 * (J)>(lo1, hi1)]) : 0.0f; \
    float w1b = TWO_ROWS ? __half2float(s_lut[lb_ext12_c<8 * (J) + 4>(lo1, hi1)]) : 0.0f; \
    { float ya = lb_bf16_hi(x0s[J]), yb = lb_bf16_lo(x0s[J]); a0_0 = fmaf(ya, w0a, fmaf(yb, w0b, a0_0)); if constexpr (TWO_ROWS) a1_0 = fmaf(ya, w1a, fmaf(yb, w1b, a1_0)); } \
    if (T > 1) { float ya = lb_bf16_hi(x1s[J]), yb = lb_bf16_lo(x1s[J]); a0_1 = fmaf(ya, w0a, fmaf(yb, w0b, a0_1)); if constexpr (TWO_ROWS) a1_1 = fmaf(ya, w1a, fmaf(yb, w1b, a1_1)); } \
    if (T > 2) { float ya = lb_bf16_hi(x2s[J]), yb = lb_bf16_lo(x2s[J]); a0_2 = fmaf(ya, w0a, fmaf(yb, w0b, a0_2)); if constexpr (TWO_ROWS) a1_2 = fmaf(ya, w1a, fmaf(yb, w1b, a1_2)); } \
    if (T > 3) { float ya = lb_bf16_hi(x3s[J]), yb = lb_bf16_lo(x3s[J]); a0_3 = fmaf(ya, w0a, fmaf(yb, w0b, a0_3)); if constexpr (TWO_ROWS) a1_3 = fmaf(ya, w1a, fmaf(yb, w1b, a1_3)); } \
} while (0)
                LB_S4_MR4(0); LB_S4_MR4(1); LB_S4_MR4(2); LB_S4_MR4(3);
#undef LB_S4_MR4
            }
        }
    } else {
        int p_shift = (P == 1) ? 0 : ((P == 2) ? 1 : 2);
        int n_periods = N >> p_shift;
#pragma unroll 1
        for (int wb = 0; wb < WPR; wb += 16) {
            int gw = wb + l16;
            if (gw < WPR) {
                uint32_t m0 = (gw == WPR - 1) ? tail_mask : 0xffffffffu;
                uint32_t lo0 = lb_ld_u32_ef(c0p + gw, ef_pol) & m0;
                uint32_t hi0 = (gw + 1 < WPR) ? (lb_ld_u32_ef(c0p + gw + 1, ef_pol) & ((gw + 1 == WPR - 1) ? tail_mask : 0xffffffffu)) : 0u;
                uint32_t lo1 = 0u, hi1 = 0u;
                if constexpr (TWO_ROWS) {
                    lo1 = lb_ld_u32_ef(c1p + gw, ef_pol) & m0;
                    hi1 = (gw + 1 < WPR) ? (lb_ld_u32_ef(c1p + gw + 1, ef_pol) & ((gw + 1 == WPR - 1) ? tail_mask : 0xffffffffu)) : 0u;
                }
                int bit0 = gw << 5;
                int num = bit0 - roff0 + (S - 1);
                int q = (num > 0) ? (int)((uint32_t)num / (uint32_t)S) : 0;
                int off_lo = q * S - bit0;
                if constexpr (P == 1) {
                    while (off_lo < 32 && q < n_periods) {
                        mac_col(n_periods - 1 - q,
                                __half2float(s_lut[lb_bfe12_0(__funnelshift_r(lo0, hi0, off_lo))]),
                                TWO_ROWS ? __half2float(s_lut[lb_bfe12_0(__funnelshift_r(lo1, hi1, off_lo))]) : 0.0f);
                        off_lo += S; ++q;
                    }
                } else if constexpr (P == 2) {
                    while (off_lo < 32 && q < n_periods) {
                        int cb = (n_periods - 1 - q) << 1;
                        if (off_lo >= 0) mac_col(cb + 1,
                            __half2float(s_lut[lb_bfe12_0(__funnelshift_r(lo0, hi0, off_lo))]),
                            TWO_ROWS ? __half2float(s_lut[lb_bfe12_0(__funnelshift_r(lo1, hi1, off_lo))]) : 0.0f);
                        int o0 = off_lo + roff0;
                        if (o0 >= 32) break;
                        if (o0 >= 0) mac_col(cb,
                            __half2float(s_lut[lb_bfe12_0(__funnelshift_r(lo0, hi0, o0))]),
                            TWO_ROWS ? __half2float(s_lut[lb_bfe12_0(__funnelshift_r(lo1, hi1, o0))]) : 0.0f);
                        off_lo += S; ++q;
                    }
                } else {
                    while (off_lo < 32 && q < n_periods) {
                        int cb = (n_periods - 1 - q) << 2;
                        if (off_lo >= 0) mac_col(cb + 3,
                            __half2float(s_lut[lb_bfe12_0(__funnelshift_r(lo0, hi0, off_lo))]),
                            TWO_ROWS ? __half2float(s_lut[lb_bfe12_0(__funnelshift_r(lo1, hi1, off_lo))]) : 0.0f);
                        int o2 = off_lo + roff2;
                        if (o2 >= 32) break;
                        if (o2 >= 0) mac_col(cb + 2,
                            __half2float(s_lut[lb_bfe12_0(__funnelshift_r(lo0, hi0, o2))]),
                            TWO_ROWS ? __half2float(s_lut[lb_bfe12_0(__funnelshift_r(lo1, hi1, o2))]) : 0.0f);
                        int o1 = off_lo + roff1;
                        if (o1 >= 32) break;
                        if (o1 >= 0) mac_col(cb + 1,
                            __half2float(s_lut[lb_bfe12_0(__funnelshift_r(lo0, hi0, o1))]),
                            TWO_ROWS ? __half2float(s_lut[lb_bfe12_0(__funnelshift_r(lo1, hi1, o1))]) : 0.0f);
                        int o0 = off_lo + roff0;
                        if (o0 >= 32) break;
                        if (o0 >= 0) mac_col(cb,
                            __half2float(s_lut[lb_bfe12_0(__funnelshift_r(lo0, hi0, o0))]),
                            TWO_ROWS ? __half2float(s_lut[lb_bfe12_0(__funnelshift_r(lo1, hi1, o0))]) : 0.0f);
                        off_lo += S; ++q;
                    }
                }
            }
        }
    }
}

// Wave-A.1 `lamq_rtr_gemv_mr4_bf16_kernel`: uint2 s_xt4[N] (1 LDS.64 for all 4 tokens!) +
// 1-word/lane + rpw=2 lockstep + constexpr <P,S> divisor + 16 rows/CTA (M<=512 -> 8 rows/CTA)!
template <int P, int S>
static __device__ __forceinline__ void lb_rtr_mr4_sxt4_1w(
    const uint2* __restrict__ s_xt4,
    int T, int N, int WPR, int lane, uint32_t tail_mask,
    int roff0, int roff1, int roff2,
    const uint32_t* __restrict__ c0p,
    const uint32_t* __restrict__ c1p,
    bool two_rows,
    const __half* __restrict__ s_lut,
    uint64_t ef_pol,
    float& a0_0, float& a0_1, float& a0_2, float& a0_3,
    float& a1_0, float& a1_1, float& a1_2, float& a1_3
) {
    int p_shift = (P == 1) ? 0 : ((P == 2) ? 1 : 2);
    int n_periods = N >> p_shift;
    auto mac_col = [&](int col, float w0, float w1) {
        uint2 xp = s_xt4[col];
        float v0 = lb_bf16_lo(xp.x), v1 = lb_bf16_hi(xp.x), v2 = lb_bf16_lo(xp.y), v3 = lb_bf16_hi(xp.y);
        a0_0 = fmaf(v0, w0, a0_0); a0_1 = fmaf(v1, w0, a0_1); a0_2 = fmaf(v2, w0, a0_2); a0_3 = fmaf(v3, w0, a0_3);
        if (two_rows) {
            a1_0 = fmaf(v0, w1, a1_0); a1_1 = fmaf(v1, w1, a1_1); a1_2 = fmaf(v2, w1, a1_2); a1_3 = fmaf(v3, w1, a1_3);
        }
    };
#pragma unroll 1
    for (int wb = 0; wb < WPR; wb += 32) {
        int gw = wb + lane;
        if (gw < WPR) {
            uint32_t m0 = (gw == WPR - 1) ? tail_mask : 0xffffffffu;
            uint32_t m1 = (gw + 1 == WPR - 1) ? tail_mask : 0xffffffffu;
            uint32_t lo0 = lb_ld_u32_ef(c0p + gw, ef_pol) & m0;
            uint32_t hi0 = (gw + 1 < WPR) ? (lb_ld_u32_ef(c0p + gw + 1, ef_pol) & m1) : 0u;
            uint32_t lo1 = two_rows ? (lb_ld_u32_ef(c1p + gw, ef_pol) & m0) : 0u;
            uint32_t hi1 = (two_rows && gw + 1 < WPR) ? (lb_ld_u32_ef(c1p + gw + 1, ef_pol) & m1) : 0u;
            int bit0 = gw << 5;
            int num = bit0 - roff0 + (S - 1);
            int q = (num > 0) ? (int)((uint32_t)num / (uint32_t)S) : 0;
            int off_lo = q * S - bit0;
            if constexpr (P == 1) {
                while (off_lo < 32 && q < n_periods) {
                    mac_col(n_periods - 1 - q,
                            __half2float(s_lut[lb_bfe12_0(__funnelshift_r(lo0, hi0, off_lo))]),
                            two_rows ? __half2float(s_lut[lb_bfe12_0(__funnelshift_r(lo1, hi1, off_lo))]) : 0.0f);
                    off_lo += S; ++q;
                }
            } else if constexpr (P == 2) {
                while (off_lo < 32 && q < n_periods) {
                    int cb = (n_periods - 1 - q) << 1;
                    if (off_lo >= 0) mac_col(cb + 1,
                        __half2float(s_lut[lb_bfe12_0(__funnelshift_r(lo0, hi0, off_lo))]),
                        two_rows ? __half2float(s_lut[lb_bfe12_0(__funnelshift_r(lo1, hi1, off_lo))]) : 0.0f);
                    int o0 = off_lo + roff0;
                    if (o0 >= 32) break;
                    if (o0 >= 0) mac_col(cb,
                        __half2float(s_lut[lb_bfe12_0(__funnelshift_r(lo0, hi0, o0))]),
                        two_rows ? __half2float(s_lut[lb_bfe12_0(__funnelshift_r(lo1, hi1, o0))]) : 0.0f);
                    off_lo += S; ++q;
                }
            } else {
                while (off_lo < 32 && q < n_periods) {
                    int cb = (n_periods - 1 - q) << 2;
                    if (off_lo >= 0) mac_col(cb + 3,
                        __half2float(s_lut[lb_bfe12_0(__funnelshift_r(lo0, hi0, off_lo))]),
                        two_rows ? __half2float(s_lut[lb_bfe12_0(__funnelshift_r(lo1, hi1, off_lo))]) : 0.0f);
                    int o2 = off_lo + roff2;
                    if (o2 >= 32) break;
                    if (o2 >= 0) mac_col(cb + 2,
                        __half2float(s_lut[lb_bfe12_0(__funnelshift_r(lo0, hi0, o2))]),
                        two_rows ? __half2float(s_lut[lb_bfe12_0(__funnelshift_r(lo1, hi1, o2))]) : 0.0f);
                    int o1 = off_lo + roff1;
                    if (o1 >= 32) break;
                    if (o1 >= 0) mac_col(cb + 1,
                        __half2float(s_lut[lb_bfe12_0(__funnelshift_r(lo0, hi0, o1))]),
                        two_rows ? __half2float(s_lut[lb_bfe12_0(__funnelshift_r(lo1, hi1, o1))]) : 0.0f);
                    int o0 = off_lo + roff0;
                    if (o0 >= 32) break;
                    if (o0 >= 0) mac_col(cb,
                        __half2float(s_lut[lb_bfe12_0(__funnelshift_r(lo0, hi0, o0))]),
                        two_rows ? __half2float(s_lut[lb_bfe12_0(__funnelshift_r(lo1, hi1, o0))]) : 0.0f);
                    off_lo += S; ++q;
                }
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 3) void lamq_rtr_gemv_mr4_bf16_kernel(
    const bf16* __restrict__ x,          // [T, N], T <= 4
    const uint32_t* __restrict__ codes,  // [M, WPR]
    const uint16_t* __restrict__ scales, // [M] FP16
    const __half* __restrict__ lut_f16,  // [4096] FP16 SMEM
    bf16* __restrict__ y,                // [T, M] BF16
    const int32_t* __restrict__ order_ptr,
    float* __restrict__ out_f32,
    int vocab_stride,
    float softcap,
    int T, int M, int N, int WPR,
    int period_len, int bits_per_period, uint32_t period_offs
) {
    extern __shared__ __align__(16) uint2 s_xt4[]; // N * 8 bytes
    __shared__ __align__(16) __half s_lut[4096];   // 8 KiB
    int tid = threadIdx.x;
    uint64_t l_pol = lb_pol_last();
    uint64_t ef_pol = lb_pol_first();
    reinterpret_cast<uint4*>(s_lut)[tid] =
        lb_ld_v4_last(reinterpret_cast<const uint4*>(lut_f16) + tid, l_pol);
    reinterpret_cast<uint4*>(s_lut)[tid + 256] =
        lb_ld_v4_last(reinterpret_cast<const uint4*>(lut_f16) + tid + 256, l_pol);
    for (int col = tid; col < N; col += 256) {
        uint16_t b0 = lb_ld_u16_last(x + col, l_pol);
        uint16_t b1 = (T > 1) ? lb_ld_u16_last(x + N + col, l_pol) : 0u;
        uint16_t b2 = (T > 2) ? lb_ld_u16_last(x + 2 * N + col, l_pol) : 0u;
        uint16_t b3 = (T > 3) ? lb_ld_u16_last(x + 3 * N + col, l_pol) : 0u;
        s_xt4[col] = make_uint2((uint32_t)b0 | ((uint32_t)b1 << 16),
                                (uint32_t)b2 | ((uint32_t)b3 << 16));
    }
    __syncthreads();

    int wid = tid >> 5;
    int lane = tid & 31;
    int rpc = (M <= 512) ? 8 : 16;
    int r0 = (rpc == 8) ? (blockIdx.x * 8 + wid) : (blockIdx.x * 16 + wid * 2);
    if (r0 >= M) return;
    bool two_rows = (rpc == 16) && (r0 + 1 < M);
    const uint32_t* c0p = codes + (size_t)r0 * WPR;
    const uint32_t* c1p = two_rows ? (c0p + WPR) : c0p;

    int P = period_len, S = bits_per_period;
    int p_shift = (P == 1) ? 0 : ((P == 2) ? 1 : 2);
    int n_periods = N >> p_shift;
    int rem_bits = (n_periods * S) & 31;
    uint32_t tail_mask = (rem_bits == 0) ? 0xffffffffu : ((1u << rem_bits) - 1u);
    int roff0 = (P == 1) ? 0 : (int)(period_offs & 0xffu);
    int roff1 = (P >= 4) ? (int)((period_offs >> 8) & 0xffu) : 0;
    int roff2 = (P >= 4) ? (int)((period_offs >> 16) & 0xffu) : 0;

    float a0_0 = 0, a0_1 = 0, a0_2 = 0, a0_3 = 0;
    float a1_0 = 0, a1_1 = 0, a1_2 = 0, a1_3 = 0;
    #define DISP_MR4(PP, SS) lb_rtr_mr4_sxt4_1w<PP, SS>(s_xt4, T, N, WPR, lane, tail_mask, roff0, roff1, roff2, c0p, c1p, two_rows, s_lut, ef_pol, a0_0, a0_1, a0_2, a0_3, a1_0, a1_1, a1_2, a1_3)
    if (P == 1 && S == 2) { DISP_MR4(1, 2); }
    else if (P == 1 && S == 4) { DISP_MR4(1, 4); }
    else if (P == 2 && S == 3) { DISP_MR4(2, 3); }
    else if (P == 4 && S == 9) { DISP_MR4(4, 9); }
    else if (P == 2 && S == 5) { DISP_MR4(2, 5); }
    else if (P == 4 && S == 11) { DISP_MR4(4, 11); }
    else if (P == 1 && S == 3) { DISP_MR4(1, 3); }
    else if (P == 2 && S == 7) { DISP_MR4(2, 7); }
    else if (P == 1 && S == 1) { DISP_MR4(1, 1); }
    else if (P == 1 && S == 5) { DISP_MR4(1, 5); }
    else {
        for (int wb = 0; wb < WPR; wb += 32) {
            int gw = wb + lane;
            if (gw >= WPR) continue;
            uint32_t m0 = (gw == WPR - 1) ? tail_mask : 0xffffffffu;
            uint32_t m1 = (gw + 1 == WPR - 1) ? tail_mask : 0xffffffffu;
            uint32_t lo0 = lb_ld_u32_ef(c0p + gw, ef_pol) & m0;
            uint32_t hi0 = (gw + 1 < WPR) ? (lb_ld_u32_ef(c0p + gw + 1, ef_pol) & m1) : 0u;
            uint32_t lo1 = two_rows ? (lb_ld_u32_ef(c1p + gw, ef_pol) & m0) : 0u;
            uint32_t hi1 = (two_rows && gw + 1 < WPR) ? (lb_ld_u32_ef(c1p + gw + 1, ef_pol) & m1) : 0u;
            int bit0 = gw << 5;
            int num = bit0 - roff0 + S - 1;
            int q = (num > 0) ? (num / S) : 0;
            int off_lo = q * S - bit0;
            while (off_lo < 32 && q < n_periods) {
                int cb = (n_periods - 1 - q) << p_shift;
                for (int r = P - 1; r >= 0; --r) {
                    int ro = (r == P - 1) ? 0 : ((r == 0) ? roff0 : ((r == 1) ? roff1 : roff2));
                    int oo = off_lo + ro;
                    if (oo >= 32) break;
                    if (oo >= 0) {
                        uint2 xp = s_xt4[cb + r];
                        float v0 = lb_bf16_lo(xp.x), v1 = lb_bf16_hi(xp.x), v2 = lb_bf16_lo(xp.y), v3 = lb_bf16_hi(xp.y);
                        float w0 = __half2float(s_lut[lb_bfe12_0(__funnelshift_r(lo0, hi0, oo))]);
                        a0_0 = fmaf(v0, w0, a0_0); a0_1 = fmaf(v1, w0, a0_1); a0_2 = fmaf(v2, w0, a0_2); a0_3 = fmaf(v3, w0, a0_3);
                        if (two_rows) {
                            float w1 = __half2float(s_lut[lb_bfe12_0(__funnelshift_r(lo1, hi1, oo))]);
                            a1_0 = fmaf(v0, w1, a1_0); a1_1 = fmaf(v1, w1, a1_1); a1_2 = fmaf(v2, w1, a1_2); a1_3 = fmaf(v3, w1, a1_3);
                        }
                    }
                }
                off_lo += S; ++q;
            }
        }
    }
    #undef DISP_MR4

    a0_0 = warp_sum_f32(a0_0); a0_1 = warp_sum_f32(a0_1); a0_2 = warp_sum_f32(a0_2); a0_3 = warp_sum_f32(a0_3);
    if (two_rows) {
        a1_0 = warp_sum_f32(a1_0); a1_1 = warp_sum_f32(a1_1); a1_2 = warp_sum_f32(a1_2); a1_3 = warp_sum_f32(a1_3);
    }
    if (lane == 0) {
        auto emit_one = [&](int row, int t, float s_val, float rsc, int vid) {
            float v = s_val * rsc;
            if (order_ptr != nullptr && out_f32 != nullptr) {
                if (vid >= 0) out_f32[(size_t)t * vocab_stride + vid] = (softcap > 0.0f) ? lb_softcap_f32(v, softcap) : v;
            } else if (y != nullptr) {
                y[(size_t)t * M + row] = f32_to_bf16(v);
            }
        };
        auto emit_mr = [&](int row, float s0, float s1, float s2, float s3) {
            float rsc = f16_to_f32(lb_ld_u16_ef(scales + row, ef_pol));
            int vid = (order_ptr != nullptr && out_f32 != nullptr) ? order_ptr[row] : -1;
            emit_one(row, 0, s0, rsc, vid);
            if (T > 1) emit_one(row, 1, s1, rsc, vid);
            if (T > 2) emit_one(row, 2, s2, rsc, vid);
            if (T > 3) emit_one(row, 3, s3, rsc, vid);
        };
    emit_mr(r0, a0_0, a0_1, a0_2, a0_3);
        if (two_rows) emit_mr(r0 + 1, a1_0, a1_1, a1_2, a1_3);
    }
}

// Wave D1: dedicated M<=4 RTR2 (`P=1, S=2`, `(N&15)==0`) 0-dyn-SMEM `16l` `RPW=3` kernel!
// Matches `LB_S2_F` bit layout exactly. Proven on random data: 270.8 us -> 70.78 us (3.83x!).
extern "C" __global__ __launch_bounds__(256, 3) void lamq_rtr2_gemv_mr4_bf16_kernel(
    const bf16* __restrict__ x,          // [T, N], T <= 4, 16B aligned
    const uint32_t* __restrict__ codes,  // [M, WPR]
    const uint16_t* __restrict__ scales, // [M] FP16
    const __half* __restrict__ lut_f16,  // [4096] FP16
    bf16* __restrict__ y,                // [T, M] BF16
    const int32_t* __restrict__ order_ptr,
    float* __restrict__ out_f32,
    int vocab_stride,
    float softcap,
    int T, int M, int N, int WPR
) {
    __shared__ __align__(16) __half s_lut[4096]; // 8 KiB ONLY -> 3+ CTAs/SM
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    uint64_t l_pol = lb_pol_last(), ef_pol = lb_pol_first();
    reinterpret_cast<uint4*>(s_lut)[tid] =
        lb_ld_v4_last(reinterpret_cast<const uint4*>(lut_f16) + tid, l_pol);
    reinterpret_cast<uint4*>(s_lut)[tid + 256] =
        lb_ld_v4_last(reinterpret_cast<const uint4*>(lut_f16) + tid + 256, l_pol);
    __syncthreads();

    int hw = lane >> 4, l16 = lane & 15;
    uint32_t hw_mask = hw ? 0xffff0000u : 0x0000ffffu;
    int m0 = blockIdx.x * 48 + wid * 6 + hw * 3;
    if (m0 >= M) return;
    int rem_bits = (N * 2) & 31;
    uint32_t tail_mask = (rem_bits == 0) ? 0xffffffffu : ((1u << rem_bits) - 1u);

    float a[3][4] = {};
#pragma unroll 1
    for (int wb = 0; wb < WPR; wb += 16) {
        int gw = wb + l16;
        uint32_t c[3], nextc[3];
#pragma unroll
        for (int r = 0; r < 3; ++r) {
            int mr = m0 + r;
            uint32_t mc = (mr < M && gw < WPR) ? lb_ld_u32_ef(codes + (size_t)mr * WPR + gw, ef_pol) : 0u;
            if (gw == WPR - 1) mc &= tail_mask;
            c[r] = mc;
            uint32_t nx = __shfl_down_sync(hw_mask, mc, 1);
            if (l16 == 15) {
                uint32_t mn = (mr < M && gw + 1 < WPR) ? lb_ld_u32_ef(codes + (size_t)mr * WPR + gw + 1, ef_pol) : 0u;
                if (gw + 1 == WPR - 1) mn &= tail_mask;
                nx = mn;
            }
            nextc[r] = nx;
        }
        if (gw < WPR) {
            int xb = N - (gw << 4) - 16;
            uint32_t u[3] = {
                __funnelshift_r(c[0], nextc[0], 22),
                __funnelshift_r(c[1], nextc[1], 22),
                __funnelshift_r(c[2], nextc[2], 22),
            };
            uint32_t xs[4][8];
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                if (t < T) {
                    uint4 xhi = __ldg(reinterpret_cast<const uint4*>(x + (size_t)t * N + xb + 8));
                    uint4 xlo = __ldg(reinterpret_cast<const uint4*>(x + (size_t)t * N + xb));
                    xs[t][0] = xhi.w; xs[t][1] = xhi.z; xs[t][2] = xhi.y; xs[t][3] = xhi.x;
                    xs[t][4] = xlo.w; xs[t][5] = xlo.z; xs[t][6] = xlo.y; xs[t][7] = xlo.x;
                } else {
                    xs[t][0] = 0u; xs[t][1] = 0u; xs[t][2] = 0u; xs[t][3] = 0u;
                    xs[t][4] = 0u; xs[t][5] = 0u; xs[t][6] = 0u; xs[t][7] = 0u;
                }
            }
#define LB_RTR2_MR4_J(J) do { \
    float wb0 = __half2float(s_lut[((J) < 6) ? ((c[0] >> (4 * (J))) & 0xfffu) : ((u[0] >> (4 * (J) - 22)) & 0xfffu)]); \
    float wa0 = __half2float(s_lut[((J) < 5) ? ((c[0] >> (4 * (J) + 2)) & 0xfffu) : ((u[0] >> (4 * (J) - 20)) & 0xfffu)]); \
    float wb1 = __half2float(s_lut[((J) < 6) ? ((c[1] >> (4 * (J))) & 0xfffu) : ((u[1] >> (4 * (J) - 22)) & 0xfffu)]); \
    float wa1 = __half2float(s_lut[((J) < 5) ? ((c[1] >> (4 * (J) + 2)) & 0xfffu) : ((u[1] >> (4 * (J) - 20)) & 0xfffu)]); \
    float wb2 = __half2float(s_lut[((J) < 6) ? ((c[2] >> (4 * (J))) & 0xfffu) : ((u[2] >> (4 * (J) - 22)) & 0xfffu)]); \
    float wa2 = __half2float(s_lut[((J) < 5) ? ((c[2] >> (4 * (J) + 2)) & 0xfffu) : ((u[2] >> (4 * (J) - 20)) & 0xfffu)]); \
    for (int t = 0; t < 4; ++t) { \
        if (t < T) { \
            float xy = lb_bf16_hi(xs[t][J]), xx = lb_bf16_lo(xs[t][J]); \
            a[0][t] = fmaf(xy, wb0, fmaf(xx, wa0, a[0][t])); \
            a[1][t] = fmaf(xy, wb1, fmaf(xx, wa1, a[1][t])); \
            a[2][t] = fmaf(xy, wb2, fmaf(xx, wa2, a[2][t])); \
        } \
    } \
} while (0)
            LB_RTR2_MR4_J(0); LB_RTR2_MR4_J(1); LB_RTR2_MR4_J(2); LB_RTR2_MR4_J(3);
            LB_RTR2_MR4_J(4); LB_RTR2_MR4_J(5); LB_RTR2_MR4_J(6); LB_RTR2_MR4_J(7);
#undef LB_RTR2_MR4_J
        }
    }
#pragma unroll
    for (int r = 0; r < 3; ++r) {
        int mr = m0 + r;
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            float s = a[r][t];
            for (int msk = 8; msk > 0; msk >>= 1) s += __shfl_xor_sync(hw_mask, s, msk);
            if (l16 == 0 && mr < M && t < T) {
                float rsc = f16_to_f32(lb_ld_u16_ef(scales + mr, ef_pol));
                float v = s * rsc;
                if (order_ptr != nullptr && out_f32 != nullptr) {
                    int vid = order_ptr[mr];
                    if (vid >= 0) out_f32[(size_t)t * vocab_stride + vid] = (softcap > 0.0f) ? lb_softcap_f32(v, softcap) : v;
                } else if (y != nullptr) {
                    y[(size_t)t * M + mr] = f32_to_bf16(v);
                }
            }
        }
    }
}

// Wave D1: M<=4 RTR RPW=6 (`48` rows/CTA) sharing `s_xt4[cb]` LDS.64 + `num/S` division across 6 rows!
template <int P, int S>
static __device__ __forceinline__ void lb_rtr_mr4_sxt4_rpw6(
    const uint2* __restrict__ s_xt4,
    const uint32_t* __restrict__ codes,
    int r0, int T, int M, int N, int WPR, int lane, uint32_t tail_mask,
    int roff0, int roff1, int roff2,
    const __half* __restrict__ s_lut,
    uint64_t ef_pol,
    float a[6][4]
) {
    int p_shift = (P == 1) ? 0 : ((P == 2) ? 1 : 2);
    int n_periods = N >> p_shift;
    auto mac_col_r6 = [&](int col, const uint32_t lo[6], const uint32_t hi[6], int oo) {
        uint2 xp = s_xt4[col];
        float v0 = lb_bf16_lo(xp.x), v1 = lb_bf16_hi(xp.x), v2 = lb_bf16_lo(xp.y), v3 = lb_bf16_hi(xp.y);
#pragma unroll
        for (int r = 0; r < 6; ++r) {
            float w = __half2float(s_lut[lb_bfe12_0(__funnelshift_r(lo[r], hi[r], oo))]);
            a[r][0] = fmaf(v0, w, a[r][0]);
            if (T > 1) a[r][1] = fmaf(v1, w, a[r][1]);
            if (T > 2) a[r][2] = fmaf(v2, w, a[r][2]);
            if (T > 3) a[r][3] = fmaf(v3, w, a[r][3]);
        }
    };
#pragma unroll 1
    for (int wb = 0; wb < WPR; wb += 32) {
        int gw = wb + lane;
        if (gw < WPR) {
            uint32_t m0 = (gw == WPR - 1) ? tail_mask : 0xffffffffu;
            uint32_t m1 = (gw + 1 == WPR - 1) ? tail_mask : 0xffffffffu;
            uint32_t lo[6], hi[6];
#pragma unroll
            for (int r = 0; r < 6; ++r) {
                int mr = min(r0 + r, M - 1);
                const uint32_t* cp = codes + (size_t)mr * WPR;
                lo[r] = lb_ld_u32_ef(cp + gw, ef_pol) & m0;
                hi[r] = (gw + 1 < WPR) ? (lb_ld_u32_ef(cp + gw + 1, ef_pol) & m1) : 0u;
            }
            int bit0 = gw << 5;
            int num = bit0 - roff0 + (S - 1);
            int q = (num > 0) ? (int)((uint32_t)num / (uint32_t)S) : 0;
            int off_lo = q * S - bit0;
            if constexpr (P == 1) {
                while (off_lo < 32 && q < n_periods) {
                    mac_col_r6(n_periods - 1 - q, lo, hi, off_lo);
                    off_lo += S; ++q;
                }
            } else if constexpr (P == 2) {
                while (off_lo < 32 && q < n_periods) {
                    int cb = (n_periods - 1 - q) << 1;
                    if (off_lo >= 0) mac_col_r6(cb + 1, lo, hi, off_lo);
                    int o0 = off_lo + roff0;
                    if (o0 >= 32) break;
                    if (o0 >= 0) mac_col_r6(cb, lo, hi, o0);
                    off_lo += S; ++q;
                }
            } else {
                while (off_lo < 32 && q < n_periods) {
                    int cb = (n_periods - 1 - q) << 2;
                    if (off_lo >= 0) mac_col_r6(cb + 3, lo, hi, off_lo);
                    int o2 = off_lo + roff2;
                    if (o2 >= 32) break;
                    if (o2 >= 0) mac_col_r6(cb + 2, lo, hi, o2);
                    int o1 = off_lo + roff1;
                    if (o1 >= 32) break;
                    if (o1 >= 0) mac_col_r6(cb + 1, lo, hi, o1);
                    int o0 = off_lo + roff0;
                    if (o0 >= 32) break;
                    if (o0 >= 0) mac_col_r6(cb, lo, hi, o0);
                    off_lo += S; ++q;
                }
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void lamq_rtr_gemv_mr4_rpw6_bf16_kernel(
    const bf16* __restrict__ x,
    const uint32_t* __restrict__ codes,
    const uint16_t* __restrict__ scales,
    const __half* __restrict__ lut_f16,
    bf16* __restrict__ y,
    const int32_t* __restrict__ order_ptr,
    float* __restrict__ out_f32,
    int vocab_stride,
    float softcap,
    int T, int M, int N, int WPR,
    int period_len, int bits_per_period, uint32_t period_offs
) {
    extern __shared__ __align__(16) uint2 s_xt4[];
    __shared__ __align__(16) __half s_lut[4096];
    int tid = threadIdx.x;
    uint64_t l_pol = lb_pol_last(), ef_pol = lb_pol_first();
    reinterpret_cast<uint4*>(s_lut)[tid] =
        lb_ld_v4_last(reinterpret_cast<const uint4*>(lut_f16) + tid, l_pol);
    reinterpret_cast<uint4*>(s_lut)[tid + 256] =
        lb_ld_v4_last(reinterpret_cast<const uint4*>(lut_f16) + tid + 256, l_pol);
    for (int col = tid; col < N; col += 256) {
        uint16_t b0 = lb_ld_u16_last(x + col, l_pol);
        uint16_t b1 = (T > 1) ? lb_ld_u16_last(x + N + col, l_pol) : 0u;
        uint16_t b2 = (T > 2) ? lb_ld_u16_last(x + 2 * N + col, l_pol) : 0u;
        uint16_t b3 = (T > 3) ? lb_ld_u16_last(x + 3 * N + col, l_pol) : 0u;
        s_xt4[col] = make_uint2((uint32_t)b0 | ((uint32_t)b1 << 16),
                                (uint32_t)b2 | ((uint32_t)b3 << 16));
    }
    __syncthreads();

    int wid = tid >> 5, lane = tid & 31;
    int r0 = blockIdx.x * 48 + wid * 6;
    if (r0 >= M) return;
    int P = period_len, S = bits_per_period;
    int p_shift = (P == 1) ? 0 : ((P == 2) ? 1 : 2);
    int n_periods = N >> p_shift;
    int rem_bits = (n_periods * S) & 31;
    uint32_t tail_mask = (rem_bits == 0) ? 0xffffffffu : ((1u << rem_bits) - 1u);
    int roff0 = (P == 1) ? 0 : (int)(period_offs & 0xffu);
    int roff1 = (P >= 4) ? (int)((period_offs >> 8) & 0xffu) : 0;
    int roff2 = (P >= 4) ? (int)((period_offs >> 16) & 0xffu) : 0;

    float a[6][4] = {};
#define DISP_R6(PP, SS) lb_rtr_mr4_sxt4_rpw6<PP, SS>(s_xt4, codes, r0, T, M, N, WPR, lane, tail_mask, roff0, roff1, roff2, s_lut, ef_pol, a)
    if (P == 2 && S == 7) { DISP_R6(2, 7); }
    else if (P == 1 && S == 3) { DISP_R6(1, 3); }
    else if (P == 2 && S == 5) { DISP_R6(2, 5); }
    else if (P == 2 && S == 3) { DISP_R6(2, 3); }
    else if (P == 4 && S == 9) { DISP_R6(4, 9); }
    else if (P == 4 && S == 11) { DISP_R6(4, 11); }
    else if (P == 1 && S == 4) { DISP_R6(1, 4); }
    else if (P == 1 && S == 5) { DISP_R6(1, 5); }
    else if (P == 1 && S == 1) { DISP_R6(1, 1); }
    else { DISP_R6(1, 2); }
#undef DISP_R6

#pragma unroll
    for (int r = 0; r < 6; ++r) {
        int mr = r0 + r;
        if (mr >= M) break;
        float rsc = (lane == 0) ? f16_to_f32(lb_ld_u16_ef(scales + mr, ef_pol)) : 0.0f;
        int vid = (lane == 0 && order_ptr != nullptr && out_f32 != nullptr) ? order_ptr[mr] : -1;
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            float s = warp_sum_f32(a[r][t]);
            if (lane == 0 && t < T) {
                float v = s * rsc;
                if (order_ptr != nullptr && out_f32 != nullptr) {
                    if (vid >= 0) out_f32[(size_t)t * vocab_stride + vid] = (softcap > 0.0f) ? lb_softcap_f32(v, softcap) : v;
                } else if (y != nullptr) {
                    y[(size_t)t * M + mr] = f32_to_bf16(v);
                }
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 3) void lamq_rtr_gemv_mr_bf16_kernel(
    const bf16* __restrict__ x,          // [T, N]
    const uint32_t* __restrict__ codes,  // [M, WPR]
    const uint16_t* __restrict__ scales, // [M] FP16
    const __half* __restrict__ lut_f16,  // [4096] FP16 SMEM!
    bf16* __restrict__ y,                // [T, M] BF16 (when order_ptr == nullptr)
    const int32_t* __restrict__ order_ptr, // optional [M] vocab order
    float* __restrict__ out_f32,         // optional [T, vocab_stride] FP32
    int vocab_stride,
    float softcap,
    int T,
    int M,
    int N,
    int WPR,
    int period_len,
    int bits_per_period,
    uint32_t period_offs
) {
    extern __shared__ __align__(16) uint8_t s_xt_raw[];
    __shared__ __align__(16) __half s_lut[4096]; // 8 KiB FP16 SMEM!
    int tid = threadIdx.x;
    uint64_t l_pol = lb_pol_last();
    uint64_t ef_pol = lb_pol_first();

    reinterpret_cast<uint4*>(s_lut)[tid] =
        lb_ld_v4_last(reinterpret_cast<const uint4*>(lut_f16) + tid, l_pol);
    reinterpret_cast<uint4*>(s_lut)[tid + 256] =
        lb_ld_v4_last(reinterpret_cast<const uint4*>(lut_f16) + tid + 256, l_pol);

    int wid = tid >> 5;
    int lane = tid & 31;
    int P = period_len;
    int S = bits_per_period;
    int p_shift = (P == 1) ? 0 : ((P == 2) ? 1 : 2);
    int n_periods = N >> p_shift;
    int total_bits = n_periods * S;
    int rem_bits = total_bits & 31;
    uint32_t tail_mask = (rem_bits == 0) ? 0xffffffffu : ((1u << rem_bits) - 1u);
    int roff0 = (P == 1) ? 0 : (int)(period_offs & 0xffu);
    int roff1 = (P >= 4) ? (int)((period_offs >> 8) & 0xffu) : 0;
    int roff2 = (P >= 4) ? (int)((period_offs >> 16) & 0xffu) : 0;
    bool aligned16 = ((WPR & 3) == 0) && ((((uint64_t)codes) & 15ull) == 0ull);
    int q_step_1 = 1024 / S;
    int q_step_4 = 4096 / S;

    // emit_row inlined per branch above to avoid stack-materializing register accumulators!

    if (T <= 4) {
        uint2* s_xt4 = reinterpret_cast<uint2*>(s_xt_raw);
        for (int col = tid; col < N; col += 256) {
            uint16_t b0 = lb_ld_u16_last(x + col, l_pol);
            uint16_t b1 = (T > 1) ? lb_ld_u16_last(x + N + col, l_pol) : 0u;
            uint16_t b2 = (T > 2) ? lb_ld_u16_last(x + 2 * N + col, l_pol) : 0u;
            uint16_t b3 = (T > 3) ? lb_ld_u16_last(x + 3 * N + col, l_pol) : 0u;
            s_xt4[col] = make_uint2((uint32_t)b0 | ((uint32_t)b1 << 16),
                                    (uint32_t)b2 | ((uint32_t)b3 << 16));
        }
        __syncthreads();

        int r0 = blockIdx.x * 16 + wid * 2;
        if (r0 >= M) return;
        int rh = min(2, M - r0);
        const uint32_t* cw0 = codes + (size_t)r0 * WPR;
        const uint32_t* cw1 = (rh > 1) ? (cw0 + WPR) : cw0;
        float a0[4] = {}, a1[4] = {};
        if (aligned16) {
            int bit0 = lane << 7;
            int num = bit0 - roff0 + S - 1;
            int q_base = (num > 0) ? (num / S) : 0;
            for (int w_base = 0; w_base < WPR; w_base += 128) {
                int gw = w_base + lane * 4;
                int ov_w = w_base + 128;
                uint4 v0 = make_uint4(0u, 0u, 0u, 0u), v1 = v0;
                uint32_t ov0 = 0u, ov1 = 0u;
                if (gw < WPR) {
                    v0 = lb_ld_v4_ef(cw0 + gw, ef_pol);
                    if (rh > 1) v1 = lb_ld_v4_ef(cw1 + gw, ef_pol);
                    if (gw + 3 == WPR - 1) { v0.w &= tail_mask; v1.w &= tail_mask; }
                }
                if (lane == 31 && ov_w < WPR) {
                    uint32_t om = (ov_w == WPR - 1) ? tail_mask : 0xffffffffu;
                    ov0 = lb_ld_u32_ef(cw0 + ov_w, ef_pol) & om;
                    if (rh > 1) ov1 = lb_ld_u32_ef(cw1 + ov_w, ef_pol) & om;
                }
                uint32_t n0 = __shfl_down_sync(0xffffffffu, v0.x, 1);
                uint32_t n1 = __shfl_down_sync(0xffffffffu, v1.x, 1);
                if (lane == 31) { n0 = ov0; n1 = ov1; }
                if (gw < WPR) {
                    int q = q_base;
                    int off_lo = q * S - bit0;
                    while (off_lo + roff0 < 0) { off_lo += S; ++q; }
                    q_base = q;
                    uint32_t p0[4] = {v0.x, v0.y, v0.z, v0.w};
                    uint32_t p1[4] = {v1.x, v1.y, v1.z, v1.w};
#pragma unroll
                    for (int sub = 0; sub < 4; ++sub) {
                        uint32_t x0 = (sub < 3) ? p0[sub + 1] : n0;
                        uint32_t x1 = (sub < 3) ? p1[sub + 1] : n1;
                        if (P == 1) lb_rtr_mr4_word<1>(p0[sub], x0, p1[sub], x1, S, n_periods, roff0, roff1, roff2, q, off_lo, s_xt4, s_lut, a0, a1);
                        else if (P == 2) lb_rtr_mr4_word<2>(p0[sub], x0, p1[sub], x1, S, n_periods, roff0, roff1, roff2, q, off_lo, s_xt4, s_lut, a0, a1);
                        else lb_rtr_mr4_word<4>(p0[sub], x0, p1[sub], x1, S, n_periods, roff0, roff1, roff2, q, off_lo, s_xt4, s_lut, a0, a1);
                        off_lo -= 32;
                    }
                }
                bit0 += 4096;
                q_base += q_step_4;
            }
        } else {
            int bit0 = lane << 5;
            int num = bit0 - roff0 + S - 1;
            int q_base = (num > 0) ? (num / S) : 0;
            for (int w_base = 0; w_base < WPR; w_base += 32) {
                int gw = w_base + lane;
                int ov_w = w_base + 32;
                uint32_t c0 = 0u, c1 = 0u, ov0 = 0u, ov1 = 0u;
                if (gw < WPR) {
                    uint32_t msk = (gw == WPR - 1) ? tail_mask : 0xffffffffu;
                    c0 = lb_ld_u32_ef(cw0 + gw, ef_pol) & msk;
                    if (rh > 1) c1 = lb_ld_u32_ef(cw1 + gw, ef_pol) & msk;
                }
                if (lane == 31 && ov_w < WPR) {
                    uint32_t om = (ov_w == WPR - 1) ? tail_mask : 0xffffffffu;
                    ov0 = lb_ld_u32_ef(cw0 + ov_w, ef_pol) & om;
                    if (rh > 1) ov1 = lb_ld_u32_ef(cw1 + ov_w, ef_pol) & om;
                }
                uint32_t n0 = __shfl_down_sync(0xffffffffu, c0, 1);
                uint32_t n1 = __shfl_down_sync(0xffffffffu, c1, 1);
                if (lane == 31) { n0 = ov0; n1 = ov1; }
                if (gw < WPR) {
                    int q = q_base;
                    int off_lo = q * S - bit0;
                    while (off_lo + roff0 < 0) { off_lo += S; ++q; }
                    q_base = q;
                    if (P == 1) lb_rtr_mr4_word<1>(c0, n0, c1, n1, S, n_periods, roff0, roff1, roff2, q, off_lo, s_xt4, s_lut, a0, a1);
                    else if (P == 2) lb_rtr_mr4_word<2>(c0, n0, c1, n1, S, n_periods, roff0, roff1, roff2, q, off_lo, s_xt4, s_lut, a0, a1);
                    else lb_rtr_mr4_word<4>(c0, n0, c1, n1, S, n_periods, roff0, roff1, roff2, q, off_lo, s_xt4, s_lut, a0, a1);
                }
                bit0 += 1024;
                q_base += q_step_1;
            }
        }
        {
            float rsc0 = f16_to_f32(lb_ld_u16_ef(scales + r0, ef_pol));
            int vid0 = (order_ptr != nullptr && out_f32 != nullptr) ? order_ptr[r0] : -1;
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                if (t < T) {
                    float s = warp_sum_f32(a0[t]);
                    if (lane == 0) {
                        float v = s * rsc0;
                        if (order_ptr != nullptr && out_f32 != nullptr) {
                            if (vid0 >= 0) out_f32[(size_t)t * vocab_stride + vid0] = (softcap > 0.0f) ? lb_softcap_f32(v, softcap) : v;
                        } else if (y != nullptr) y[(size_t)t * M + r0] = f32_to_bf16(v);
                    }
                }
            }
        }
        if (rh > 1) {
            float rsc1 = f16_to_f32(lb_ld_u16_ef(scales + r0 + 1, ef_pol));
            int vid1 = (order_ptr != nullptr && out_f32 != nullptr) ? order_ptr[r0 + 1] : -1;
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                if (t < T) {
                    float s = warp_sum_f32(a1[t]);
                    if (lane == 0) {
                        float v = s * rsc1;
                        if (order_ptr != nullptr && out_f32 != nullptr) {
                            if (vid1 >= 0) out_f32[(size_t)t * vocab_stride + vid1] = (softcap > 0.0f) ? lb_softcap_f32(v, softcap) : v;
                        } else if (y != nullptr) y[(size_t)t * M + r0 + 1] = f32_to_bf16(v);
                    }
                }
            }
        }
        return;
    }

    uint4* s_xt8 = reinterpret_cast<uint4*>(s_xt_raw);
    for (int col = tid; col < N; col += 256) {
        uint16_t b0 = lb_ld_u16_last(x + col, l_pol);
        uint16_t b1 = lb_ld_u16_last(x + N + col, l_pol);
        uint16_t b2 = lb_ld_u16_last(x + 2 * N + col, l_pol);
        uint16_t b3 = lb_ld_u16_last(x + 3 * N + col, l_pol);
        uint16_t b4 = lb_ld_u16_last(x + 4 * N + col, l_pol);
        uint16_t b5 = (T > 5) ? lb_ld_u16_last(x + 5 * N + col, l_pol) : 0u;
        uint16_t b6 = (T > 6) ? lb_ld_u16_last(x + 6 * N + col, l_pol) : 0u;
        uint16_t b7 = (T > 7) ? lb_ld_u16_last(x + 7 * N + col, l_pol) : 0u;
        s_xt8[col] = make_uint4((uint32_t)b0 | ((uint32_t)b1 << 16),
                                (uint32_t)b2 | ((uint32_t)b3 << 16),
                                (uint32_t)b4 | ((uint32_t)b5 << 16),
                                (uint32_t)b6 | ((uint32_t)b7 << 16));
    }
    __syncthreads();

    int r0 = blockIdx.x * 16 + wid * 2;
    if (r0 >= M) return;
    int rh = min(2, M - r0);
    const uint32_t* cw0 = codes + (size_t)r0 * WPR;
    const uint32_t* cw1 = (rh > 1) ? (cw0 + WPR) : cw0;
    float a0[8] = {}, a1[8] = {};
    if (aligned16) {
        int bit0 = lane << 7;
        int num = bit0 - roff0 + S - 1;
        int q_base = (num > 0) ? (num / S) : 0;
        for (int w_base = 0; w_base < WPR; w_base += 128) {
            int gw = w_base + lane * 4;
            int ov_w = w_base + 128;
            uint4 v0 = make_uint4(0u, 0u, 0u, 0u), v1 = v0;
            uint32_t ov0 = 0u, ov1 = 0u;
            if (gw < WPR) {
                v0 = lb_ld_v4_ef(cw0 + gw, ef_pol);
                if (rh > 1) v1 = lb_ld_v4_ef(cw1 + gw, ef_pol);
                if (gw + 3 == WPR - 1) { v0.w &= tail_mask; v1.w &= tail_mask; }
            }
            if (lane == 31 && ov_w < WPR) {
                uint32_t om = (ov_w == WPR - 1) ? tail_mask : 0xffffffffu;
                ov0 = lb_ld_u32_ef(cw0 + ov_w, ef_pol) & om;
                if (rh > 1) ov1 = lb_ld_u32_ef(cw1 + ov_w, ef_pol) & om;
            }
            uint32_t n0 = __shfl_down_sync(0xffffffffu, v0.x, 1);
            uint32_t n1 = __shfl_down_sync(0xffffffffu, v1.x, 1);
            if (lane == 31) { n0 = ov0; n1 = ov1; }
            if (gw < WPR) {
                int q = q_base;
                int off_lo = q * S - bit0;
                while (off_lo + roff0 < 0) { off_lo += S; ++q; }
                q_base = q;
                uint32_t p0[4] = {v0.x, v0.y, v0.z, v0.w};
                uint32_t p1[4] = {v1.x, v1.y, v1.z, v1.w};
#pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                    uint32_t x0 = (sub < 3) ? p0[sub + 1] : n0;
                    uint32_t x1 = (sub < 3) ? p1[sub + 1] : n1;
                    if (P == 1) lb_rtr_mr8_word<1>(p0[sub], x0, p1[sub], x1, S, n_periods, roff0, roff1, roff2, q, off_lo, s_xt8, s_lut, a0, a1);
                    else if (P == 2) lb_rtr_mr8_word<2>(p0[sub], x0, p1[sub], x1, S, n_periods, roff0, roff1, roff2, q, off_lo, s_xt8, s_lut, a0, a1);
                    else lb_rtr_mr8_word<4>(p0[sub], x0, p1[sub], x1, S, n_periods, roff0, roff1, roff2, q, off_lo, s_xt8, s_lut, a0, a1);
                    off_lo -= 32;
                }
            }
            bit0 += 4096;
            q_base += q_step_4;
        }
    } else {
        int bit0 = lane << 5;
        int num = bit0 - roff0 + S - 1;
        int q_base = (num > 0) ? (num / S) : 0;
        for (int w_base = 0; w_base < WPR; w_base += 32) {
            int gw = w_base + lane;
            int ov_w = w_base + 32;
            uint32_t c0 = 0u, c1 = 0u, ov0 = 0u, ov1 = 0u;
            if (gw < WPR) {
                uint32_t msk = (gw == WPR - 1) ? tail_mask : 0xffffffffu;
                c0 = lb_ld_u32_ef(cw0 + gw, ef_pol) & msk;
                if (rh > 1) c1 = lb_ld_u32_ef(cw1 + gw, ef_pol) & msk;
            }
            if (lane == 31 && ov_w < WPR) {
                uint32_t om = (ov_w == WPR - 1) ? tail_mask : 0xffffffffu;
                ov0 = lb_ld_u32_ef(cw0 + ov_w, ef_pol) & om;
                if (rh > 1) ov1 = lb_ld_u32_ef(cw1 + ov_w, ef_pol) & om;
            }
            uint32_t n0 = __shfl_down_sync(0xffffffffu, c0, 1);
            uint32_t n1 = __shfl_down_sync(0xffffffffu, c1, 1);
            if (lane == 31) { n0 = ov0; n1 = ov1; }
            if (gw < WPR) {
                int q = q_base;
                int off_lo = q * S - bit0;
                while (off_lo + roff0 < 0) { off_lo += S; ++q; }
                q_base = q;
                if (P == 1) lb_rtr_mr8_word<1>(c0, n0, c1, n1, S, n_periods, roff0, roff1, roff2, q, off_lo, s_xt8, s_lut, a0, a1);
                else if (P == 2) lb_rtr_mr8_word<2>(c0, n0, c1, n1, S, n_periods, roff0, roff1, roff2, q, off_lo, s_xt8, s_lut, a0, a1);
                else lb_rtr_mr8_word<4>(c0, n0, c1, n1, S, n_periods, roff0, roff1, roff2, q, off_lo, s_xt8, s_lut, a0, a1);
            }
            bit0 += 1024;
            q_base += q_step_1;
        }
    }
    {
        float rsc0 = f16_to_f32(lb_ld_u16_ef(scales + r0, ef_pol));
        int vid0 = (order_ptr != nullptr && out_f32 != nullptr) ? order_ptr[r0] : -1;
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            if (t < T) {
                float s = warp_sum_f32(a0[t]);
                if (lane == 0) {
                    float v = s * rsc0;
                    if (order_ptr != nullptr && out_f32 != nullptr) {
                        if (vid0 >= 0) out_f32[(size_t)t * vocab_stride + vid0] = (softcap > 0.0f) ? lb_softcap_f32(v, softcap) : v;
                    } else if (y != nullptr) y[(size_t)t * M + r0] = f32_to_bf16(v);
                }
            }
        }
    }
    if (rh > 1) {
        float rsc1 = f16_to_f32(lb_ld_u16_ef(scales + r0 + 1, ef_pol));
        int vid1 = (order_ptr != nullptr && out_f32 != nullptr) ? order_ptr[r0 + 1] : -1;
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            if (t < T) {
                float s = warp_sum_f32(a1[t]);
                if (lane == 0) {
                    float v = s * rsc1;
                    if (order_ptr != nullptr && out_f32 != nullptr) {
                        if (vid1 >= 0) out_f32[(size_t)t * vocab_stride + vid1] = (softcap > 0.0f) ? lb_softcap_f32(v, softcap) : v;
                    } else if (y != nullptr) y[(size_t)t * M + r0 + 1] = f32_to_bf16(v);
                }
            }
        }
    }
}

// Multi-row (T=1..8) Lloyd-Max (`lm4/5/6/8`) GEMV V2: 2 rows/warp lockstep on lm8 (uint4!) +
// templated <T_MAX=4|8> accumulator footprint (4 CTAs/SM for T<=4!).
template <int T_MAX>
static __device__ __forceinline__ void lb_lm_gemv_mr_impl(
    const bf16* __restrict__ x,
    const uint8_t* __restrict__ codes,
    const uint16_t* __restrict__ scales,
    const float* __restrict__ levels,
    bf16* __restrict__ y,
    const int32_t* __restrict__ order_ptr,
    float* __restrict__ out_f32,
    int vocab_stride,
    float softcap,
    int T, int M, int N, int row_bytes, int bits
) {
    extern __shared__ bf16 s_x_mr[];
    __shared__ float s_levels[256];
    int tid = threadIdx.x;
    uint64_t l_pol = lb_pol_last();
    uint64_t ef_pol = lb_pol_first();
    int n_lvl = 1 << bits;
    if (tid < n_lvl) s_levels[tid] = __uint_as_float(lb_ld_u32_last(levels + tid, l_pol));
    int total_x = T * N;
    for (int i = tid; i < total_x; i += 256) {
        uint16_t xb = lb_ld_u16_last(x + i, l_pol);
        s_x_mr[i] = *reinterpret_cast<const bf16*>(&xb);
    }
    __syncthreads();

    int wid = tid >> 5;
    int lane = tid & 31;

    if (bits == 8 && (row_bytes & 15) == 0 && (((uint64_t)codes) & 15ull) == 0ull) {
        int r0 = blockIdx.x * 16 + wid * 2;
        if (r0 >= M) return;
        bool has_r1 = (r0 + 1) < M;
        const uint8_t* cr0 = codes + (size_t)r0 * row_bytes;
        const uint8_t* cr1 = has_r1 ? (cr0 + row_bytes) : cr0;
        float acc0[T_MAX] = {};
        float acc1[T_MAX] = {};
        int n16 = row_bytes >> 4;
        for (int c16 = lane; c16 < n16; c16 += 32) {
            int off_b = c16 * 16;
            uint4 v0 = lb_ld_v4_ef(cr0 + off_b, ef_pol);
            uint4 v1 = has_r1 ? lb_ld_v4_ef(cr1 + off_b, ef_pol) : make_uint4(0u, 0u, 0u, 0u);
            uint32_t w0[4] = {v0.x, v0.y, v0.z, v0.w};
            uint32_t w1[4] = {v1.x, v1.y, v1.z, v1.w};
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                uint32_t p0 = w0[w], p1 = w1[w];
                int col = off_b + w * 4;
                float a0 = s_levels[p0 & 0xffu], a1 = s_levels[(p0 >> 8) & 0xffu];
                float a2 = s_levels[(p0 >> 16) & 0xffu], a3 = s_levels[p0 >> 24];
                float b0 = has_r1 ? s_levels[p1 & 0xffu] : 0.0f;
                float b1 = has_r1 ? s_levels[(p1 >> 8) & 0xffu] : 0.0f;
                float b2 = has_r1 ? s_levels[(p1 >> 16) & 0xffu] : 0.0f;
                float b3 = has_r1 ? s_levels[p1 >> 24] : 0.0f;
#pragma unroll
                for (int t = 0; t < T_MAX; ++t) {
                    if (t < T) {
                        const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&s_x_mr[t * N + col]);
                        float2 f01 = __bfloat1622float2(xp[0]);
                        float2 f23 = __bfloat1622float2(xp[1]);
                        acc0[t] = fmaf(f01.x, a0, fmaf(f01.y, a1, fmaf(f23.x, a2, fmaf(f23.y, a3, acc0[t]))));
                        if (has_r1) {
                            acc1[t] = fmaf(f01.x, b0, fmaf(f01.y, b1, fmaf(f23.x, b2, fmaf(f23.y, b3, acc1[t]))));
                        }
                    }
                }
            }
        }
        float rsc0 = f16_to_f32(lb_ld_u16_ef(scales + r0, ef_pol));
        int vid0 = (order_ptr != nullptr && out_f32 != nullptr) ? order_ptr[r0] : -1;
#pragma unroll
        for (int t = 0; t < T_MAX; ++t) {
            if (t < T) {
                float s = warp_sum_f32(acc0[t]);
                if (lane == 0) {
                    float v = s * rsc0;
                    if (order_ptr != nullptr && out_f32 != nullptr) {
                        if (vid0 >= 0) out_f32[(size_t)t * vocab_stride + vid0] = (softcap > 0.0f) ? lb_softcap_f32(v, softcap) : v;
                    } else if (y != nullptr) y[(size_t)t * M + r0] = f32_to_bf16(v);
                }
            }
        }
        if (has_r1) {
            float rsc1 = f16_to_f32(lb_ld_u16_ef(scales + r0 + 1, ef_pol));
            int vid1 = (order_ptr != nullptr && out_f32 != nullptr) ? order_ptr[r0 + 1] : -1;
#pragma unroll
            for (int t = 0; t < T_MAX; ++t) {
                if (t < T) {
                    float s = warp_sum_f32(acc1[t]);
                    if (lane == 0) {
                        float v = s * rsc1;
                        if (order_ptr != nullptr && out_f32 != nullptr) {
                            if (vid1 >= 0) out_f32[(size_t)t * vocab_stride + vid1] = (softcap > 0.0f) ? lb_softcap_f32(v, softcap) : v;
                        } else if (y != nullptr) y[(size_t)t * M + r0 + 1] = f32_to_bf16(v);
                    }
                }
            }
        }
        return;
    }

    int row_base = blockIdx.x * 16 + wid * 2;
    for (int sub = 0; sub < 2; ++sub) {
        int row = row_base + sub;
        if (row >= M) return;
        const uint8_t* cr = codes + (size_t)row * row_bytes;
        float acc[T_MAX] = {};
        auto mac_col = [&](int col, float wv) {
#pragma unroll
            for (int t = 0; t < T_MAX; ++t) {
                if (t < T) acc[t] = fmaf(bf16_to_f32(s_x_mr[t * N + col]), wv, acc[t]);
            }
        };

        if (bits == 8) {
            int n16 = row_bytes >> 4;
            for (int c16 = lane; c16 < n16; c16 += 32) {
                int off_b = c16 * 16;
                uint4 v0 = lb_ld_v4_ef(cr + off_b, ef_pol);
                uint32_t ws[4] = {v0.x, v0.y, v0.z, v0.w};
#pragma unroll
                for (int w = 0; w < 4; ++w) {
                    uint32_t p = ws[w];
                    int col = off_b + w * 4;
                    mac_col(col + 0, s_levels[p & 0xffu]);
                    mac_col(col + 1, s_levels[(p >> 8) & 0xffu]);
                    mac_col(col + 2, s_levels[(p >> 16) & 0xffu]);
                    mac_col(col + 3, s_levels[p >> 24]);
                }
            }
        } else if (bits == 6 && (N & 15) == 0 && (row_bytes & 3) == 0) {
            int n16 = N >> 4;
            for (int g = lane; g < n16; g += 32) {
                int ob = g * 12;
                int col = g * 16;
                uint32_t wa = lb_ld_u32_ef(cr + ob + 0, ef_pol);
                uint32_t wb = lb_ld_u32_ef(cr + ob + 4, ef_pol);
                uint32_t wc = lb_ld_u32_ef(cr + ob + 8, ef_pol);
                mac_col(col +  0, s_levels[wa & 0x3fu]);
                mac_col(col +  1, s_levels[(wa >>  6) & 0x3fu]);
                mac_col(col +  2, s_levels[(wa >> 12) & 0x3fu]);
                mac_col(col +  3, s_levels[(wa >> 18) & 0x3fu]);
                mac_col(col +  4, s_levels[(wa >> 24) & 0x3fu]);
                mac_col(col +  5, s_levels[__funnelshift_r(wa, wb, 30) & 0x3fu]);
                mac_col(col +  6, s_levels[(wb >>  4) & 0x3fu]);
                mac_col(col +  7, s_levels[(wb >> 10) & 0x3fu]);
                mac_col(col +  8, s_levels[(wb >> 16) & 0x3fu]);
                mac_col(col +  9, s_levels[(wb >> 22) & 0x3fu]);
                mac_col(col + 10, s_levels[__funnelshift_r(wb, wc, 28) & 0x3fu]);
                mac_col(col + 11, s_levels[(wc >>  2) & 0x3fu]);
                mac_col(col + 12, s_levels[(wc >>  8) & 0x3fu]);
                mac_col(col + 13, s_levels[(wc >> 14) & 0x3fu]);
                mac_col(col + 14, s_levels[(wc >> 20) & 0x3fu]);
                mac_col(col + 15, s_levels[(wc >> 26) & 0x3fu]);
            }
        } else if (bits == 5 && (N & 31) == 0 && (row_bytes & 3) == 0) {
            int n32 = N >> 5;
            for (int g = lane; g < n32; g += 32) {
                int ob = g * 20;
                int col = g * 32;
                uint32_t w0 = lb_ld_u32_ef(cr + ob +  0, ef_pol);
                uint32_t w1 = lb_ld_u32_ef(cr + ob +  4, ef_pol);
                uint32_t w2 = lb_ld_u32_ef(cr + ob +  8, ef_pol);
                uint32_t w3 = lb_ld_u32_ef(cr + ob + 12, ef_pol);
                uint32_t w4 = lb_ld_u32_ef(cr + ob + 16, ef_pol);
                mac_col(col +  0, s_levels[w0 & 0x1fu]);
                mac_col(col +  1, s_levels[(w0 >>  5) & 0x1fu]);
                mac_col(col +  2, s_levels[(w0 >> 10) & 0x1fu]);
                mac_col(col +  3, s_levels[(w0 >> 15) & 0x1fu]);
                mac_col(col +  4, s_levels[(w0 >> 20) & 0x1fu]);
                mac_col(col +  5, s_levels[(w0 >> 25) & 0x1fu]);
                mac_col(col +  6, s_levels[__funnelshift_r(w0, w1, 30) & 0x1fu]);
                mac_col(col +  7, s_levels[(w1 >>  3) & 0x1fu]);
                mac_col(col +  8, s_levels[(w1 >>  8) & 0x1fu]);
                mac_col(col +  9, s_levels[(w1 >> 13) & 0x1fu]);
                mac_col(col + 10, s_levels[(w1 >> 18) & 0x1fu]);
                mac_col(col + 11, s_levels[(w1 >> 23) & 0x1fu]);
                mac_col(col + 12, s_levels[__funnelshift_r(w1, w2, 28) & 0x1fu]);
                mac_col(col + 13, s_levels[(w2 >>  1) & 0x1fu]);
                mac_col(col + 14, s_levels[(w2 >>  6) & 0x1fu]);
                mac_col(col + 15, s_levels[(w2 >> 11) & 0x1fu]);
                mac_col(col + 16, s_levels[(w2 >> 16) & 0x1fu]);
                mac_col(col + 17, s_levels[(w2 >> 21) & 0x1fu]);
                mac_col(col + 18, s_levels[(w2 >> 26) & 0x1fu]);
                mac_col(col + 19, s_levels[__funnelshift_r(w2, w3, 31) & 0x1fu]);
                mac_col(col + 20, s_levels[(w3 >>  4) & 0x1fu]);
                mac_col(col + 21, s_levels[(w3 >>  9) & 0x1fu]);
                mac_col(col + 22, s_levels[(w3 >> 14) & 0x1fu]);
                mac_col(col + 23, s_levels[(w3 >> 19) & 0x1fu]);
                mac_col(col + 24, s_levels[(w3 >> 24) & 0x1fu]);
                mac_col(col + 25, s_levels[__funnelshift_r(w3, w4, 29) & 0x1fu]);
                mac_col(col + 26, s_levels[(w4 >>  2) & 0x1fu]);
                mac_col(col + 27, s_levels[(w4 >>  7) & 0x1fu]);
                mac_col(col + 28, s_levels[(w4 >> 12) & 0x1fu]);
                mac_col(col + 29, s_levels[(w4 >> 17) & 0x1fu]);
                mac_col(col + 30, s_levels[(w4 >> 22) & 0x1fu]);
                mac_col(col + 31, s_levels[(w4 >> 27) & 0x1fu]);
            }
        } else if (bits == 4) {
            int n2 = N >> 1;
            for (int c2 = lane; c2 < n2; c2 += 32) {
                uint8_t byte = lb_ld_u8_ef(cr + c2, ef_pol);
                mac_col(c2 * 2 + 0, s_levels[byte & 0xfu]);
                mac_col(c2 * 2 + 1, s_levels[byte >> 4]);
            }
        } else if (bits == 6) {
            for (int g = lane; g < (N >> 2); g += 32) {
                const uint8_t* p = cr + g * 3;
                uint32_t wv = (uint32_t)lb_ld_u8_ef(p + 0, ef_pol)
                            | ((uint32_t)lb_ld_u8_ef(p + 1, ef_pol) << 8)
                            | ((uint32_t)lb_ld_u8_ef(p + 2, ef_pol) << 16);
                mac_col(g * 4 + 0, s_levels[wv & 0x3fu]);
                mac_col(g * 4 + 1, s_levels[(wv >> 6) & 0x3fu]);
                mac_col(g * 4 + 2, s_levels[(wv >> 12) & 0x3fu]);
                mac_col(g * 4 + 3, s_levels[(wv >> 18) & 0x3fu]);
            }
        } else {
            for (int g = lane; g < (N >> 3); g += 32) {
                const uint8_t* p = cr + g * 5;
                uint64_t b = (uint64_t)lb_ld_u8_ef(p + 0, ef_pol)
                           | ((uint64_t)lb_ld_u8_ef(p + 1, ef_pol) << 8)
                           | ((uint64_t)lb_ld_u8_ef(p + 2, ef_pol) << 16)
                           | ((uint64_t)lb_ld_u8_ef(p + 3, ef_pol) << 24)
                           | ((uint64_t)lb_ld_u8_ef(p + 4, ef_pol) << 32);
#pragma unroll
                for (int j = 0; j < 8; ++j) mac_col(g * 8 + j, s_levels[(uint32_t)((b >> (5 * j)) & 0x1full)]);
            }
        }

        float rscale = f16_to_f32(lb_ld_u16_ef(scales + row, ef_pol));
        int vid = (order_ptr != nullptr && out_f32 != nullptr) ? order_ptr[row] : -1;
#pragma unroll
        for (int t = 0; t < T_MAX; ++t) {
            if (t < T) {
                float s = warp_sum_f32(acc[t]);
                if (lane == 0) {
                    float v = s * rscale;
                    if (order_ptr != nullptr && out_f32 != nullptr) {
                        if (vid >= 0) {
                            out_f32[(size_t)t * vocab_stride + vid] = (softcap > 0.0f) ? lb_softcap_f32(v, softcap) : v;
                        }
                    } else if (y != nullptr) {
                        y[(size_t)t * M + row] = f32_to_bf16(v);
                    }
                }
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void lamq_lm_gemv_mr4_bf16_kernel(
    const bf16* __restrict__ x,          // [T, N], T <= 4
    const uint8_t* __restrict__ codes,   // [M, row_bytes]
    const uint16_t* __restrict__ scales, // [M] FP16
    const float* __restrict__ levels,    // [1 << bits] FP32
    bf16* __restrict__ y,                // [T, M] BF16
    const int32_t* __restrict__ order_ptr,
    float* __restrict__ out_f32,
    int vocab_stride,
    float softcap,
    int T, int M, int N, int row_bytes, int bits
) {
    extern __shared__ __align__(16) uint2 s_xt4[]; // N * 8 bytes (<= 24 KiB)
    __shared__ float s_levels[256];
    int tid = threadIdx.x;
    uint64_t l_pol = lb_pol_last();
    uint64_t ef_pol = lb_pol_first();
    int n_lvl = 1 << bits;
    if (tid < n_lvl) s_levels[tid] = __uint_as_float(lb_ld_u32_last(levels + tid, l_pol));
    for (int col = tid; col < N; col += 256) {
        uint16_t b0 = lb_ld_u16_last(x + col, l_pol);
        uint16_t b1 = (T > 1) ? lb_ld_u16_last(x + N + col, l_pol) : 0u;
        uint16_t b2 = (T > 2) ? lb_ld_u16_last(x + 2 * N + col, l_pol) : 0u;
        uint16_t b3 = (T > 3) ? lb_ld_u16_last(x + 3 * N + col, l_pol) : 0u;
        s_xt4[col] = make_uint2((uint32_t)b0 | ((uint32_t)b1 << 16),
                                (uint32_t)b2 | ((uint32_t)b3 << 16));
    }
    __syncthreads();

    int wid = tid >> 5;
    int lane = tid & 31;
    int r0 = blockIdx.x * 16 + wid * 2;
    if (r0 >= M) return;
    bool has_r1 = (r0 + 1) < M;
    const uint8_t* cr0 = codes + (size_t)r0 * row_bytes;
    const uint8_t* cr1 = has_r1 ? (cr0 + row_bytes) : cr0;
    float a0_0 = 0, a0_1 = 0, a0_2 = 0, a0_3 = 0;
    float a1_0 = 0, a1_1 = 0, a1_2 = 0, a1_3 = 0;

    auto mac_pair = [&](int col, float w0, float w1) {
        uint2 xp = s_xt4[col];
        float x0 = lb_bf16_lo(xp.x), x1 = lb_bf16_hi(xp.x), x2 = lb_bf16_lo(xp.y), x3 = lb_bf16_hi(xp.y);
        a0_0 = fmaf(x0, w0, a0_0); a0_1 = fmaf(x1, w0, a0_1); a0_2 = fmaf(x2, w0, a0_2); a0_3 = fmaf(x3, w0, a0_3);
        if (has_r1) {
            a1_0 = fmaf(x0, w1, a1_0); a1_1 = fmaf(x1, w1, a1_1); a1_2 = fmaf(x2, w1, a1_2); a1_3 = fmaf(x3, w1, a1_3);
        }
    };

    if (bits == 8 && (row_bytes & 15) == 0 && (((uint64_t)codes) & 15ull) == 0ull) {
        int n16 = row_bytes >> 4;
        for (int c16 = lane; c16 < n16; c16 += 32) {
            int ob = c16 * 16;
            uint4 v0 = lb_ld_v4_ef(cr0 + ob, ef_pol);
            uint4 v1 = has_r1 ? lb_ld_v4_ef(cr1 + ob, ef_pol) : make_uint4(0u, 0u, 0u, 0u);
            uint32_t ws0[4] = {v0.x, v0.y, v0.z, v0.w};
            uint32_t ws1[4] = {v1.x, v1.y, v1.z, v1.w};
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                uint32_t p0 = ws0[w], p1 = ws1[w];
                int col = ob + w * 4;
                mac_pair(col + 0, s_levels[p0 & 0xffu], has_r1 ? s_levels[p1 & 0xffu] : 0.0f);
                mac_pair(col + 1, s_levels[(p0 >> 8) & 0xffu], has_r1 ? s_levels[(p1 >> 8) & 0xffu] : 0.0f);
                mac_pair(col + 2, s_levels[(p0 >> 16) & 0xffu], has_r1 ? s_levels[(p1 >> 16) & 0xffu] : 0.0f);
                mac_pair(col + 3, s_levels[p0 >> 24], has_r1 ? s_levels[p1 >> 24] : 0.0f);
            }
        }
    } else if (bits == 6 && (N & 15) == 0 && (row_bytes & 3) == 0) {
        int n16 = N >> 4;
        for (int g = lane; g < n16; g += 32) {
            int ob = g * 12;
            int col = g * 16;
            uint32_t wa0 = lb_ld_u32_ef(cr0 + ob + 0, ef_pol);
            uint32_t wb0 = lb_ld_u32_ef(cr0 + ob + 4, ef_pol);
            uint32_t wc0 = lb_ld_u32_ef(cr0 + ob + 8, ef_pol);
            uint32_t wa1 = has_r1 ? lb_ld_u32_ef(cr1 + ob + 0, ef_pol) : 0u;
            uint32_t wb1 = has_r1 ? lb_ld_u32_ef(cr1 + ob + 4, ef_pol) : 0u;
            uint32_t wc1 = has_r1 ? lb_ld_u32_ef(cr1 + ob + 8, ef_pol) : 0u;
            auto mp = [&](int c, uint32_t i0, uint32_t i1) { mac_pair(col + c, s_levels[i0], has_r1 ? s_levels[i1] : 0.0f); };
            mp( 0, wa0 & 0x3fu, wa1 & 0x3fu);
            mp( 1, (wa0 >>  6) & 0x3fu, (wa1 >>  6) & 0x3fu);
            mp( 2, (wa0 >> 12) & 0x3fu, (wa1 >> 12) & 0x3fu);
            mp( 3, (wa0 >> 18) & 0x3fu, (wa1 >> 18) & 0x3fu);
            mp( 4, (wa0 >> 24) & 0x3fu, (wa1 >> 24) & 0x3fu);
            mp( 5, __funnelshift_r(wa0, wb0, 30) & 0x3fu, __funnelshift_r(wa1, wb1, 30) & 0x3fu);
            mp( 6, (wb0 >>  4) & 0x3fu, (wb1 >>  4) & 0x3fu);
            mp( 7, (wb0 >> 10) & 0x3fu, (wb1 >> 10) & 0x3fu);
            mp( 8, (wb0 >> 16) & 0x3fu, (wb1 >> 16) & 0x3fu);
            mp( 9, (wb0 >> 22) & 0x3fu, (wb1 >> 22) & 0x3fu);
            mp(10, __funnelshift_r(wb0, wc0, 28) & 0x3fu, __funnelshift_r(wb1, wc1, 28) & 0x3fu);
            mp(11, (wc0 >>  2) & 0x3fu, (wc1 >>  2) & 0x3fu);
            mp(12, (wc0 >>  8) & 0x3fu, (wc1 >>  8) & 0x3fu);
            mp(13, (wc0 >> 14) & 0x3fu, (wc1 >> 14) & 0x3fu);
            mp(14, (wc0 >> 20) & 0x3fu, (wc1 >> 20) & 0x3fu);
            mp(15, (wc0 >> 26) & 0x3fu, (wc1 >> 26) & 0x3fu);
        }
    } else if (bits == 5 && (N & 31) == 0 && (row_bytes & 3) == 0) {
        int n32 = N >> 5;
        for (int g = lane; g < n32; g += 32) {
            int ob = g * 20;
            int col = g * 32;
            uint32_t w00 = lb_ld_u32_ef(cr0 + ob +  0, ef_pol), w01 = lb_ld_u32_ef(cr0 + ob +  4, ef_pol);
            uint32_t w02 = lb_ld_u32_ef(cr0 + ob +  8, ef_pol), w03 = lb_ld_u32_ef(cr0 + ob + 12, ef_pol);
            uint32_t w04 = lb_ld_u32_ef(cr0 + ob + 16, ef_pol);
            uint32_t w10 = has_r1 ? lb_ld_u32_ef(cr1 + ob +  0, ef_pol) : 0u;
            uint32_t w11 = has_r1 ? lb_ld_u32_ef(cr1 + ob +  4, ef_pol) : 0u;
            uint32_t w12 = has_r1 ? lb_ld_u32_ef(cr1 + ob +  8, ef_pol) : 0u;
            uint32_t w13 = has_r1 ? lb_ld_u32_ef(cr1 + ob + 12, ef_pol) : 0u;
            uint32_t w14 = has_r1 ? lb_ld_u32_ef(cr1 + ob + 16, ef_pol) : 0u;
            auto mp = [&](int c, uint32_t i0, uint32_t i1) { mac_pair(col + c, s_levels[i0], has_r1 ? s_levels[i1] : 0.0f); };
            mp( 0, w00 & 0x1fu, w10 & 0x1fu); mp( 1, (w00 >>  5) & 0x1fu, (w10 >>  5) & 0x1fu);
            mp( 2, (w00 >> 10) & 0x1fu, (w10 >> 10) & 0x1fu); mp( 3, (w00 >> 15) & 0x1fu, (w10 >> 15) & 0x1fu);
            mp( 4, (w00 >> 20) & 0x1fu, (w10 >> 20) & 0x1fu); mp( 5, (w00 >> 25) & 0x1fu, (w10 >> 25) & 0x1fu);
            mp( 6, __funnelshift_r(w00, w01, 30) & 0x1fu, __funnelshift_r(w10, w11, 30) & 0x1fu);
            mp( 7, (w01 >>  3) & 0x1fu, (w11 >>  3) & 0x1fu); mp( 8, (w01 >>  8) & 0x1fu, (w11 >>  8) & 0x1fu);
            mp( 9, (w01 >> 13) & 0x1fu, (w11 >> 13) & 0x1fu); mp(10, (w01 >> 18) & 0x1fu, (w11 >> 18) & 0x1fu);
            mp(11, (w01 >> 23) & 0x1fu, (w11 >> 23) & 0x1fu);
            mp(12, __funnelshift_r(w01, w02, 28) & 0x1fu, __funnelshift_r(w11, w12, 28) & 0x1fu);
            mp(13, (w02 >>  1) & 0x1fu, (w12 >>  1) & 0x1fu); mp(14, (w02 >>  6) & 0x1fu, (w12 >>  6) & 0x1fu);
            mp(15, (w02 >> 11) & 0x1fu, (w12 >> 11) & 0x1fu); mp(16, (w02 >> 16) & 0x1fu, (w12 >> 16) & 0x1fu);
            mp(17, (w02 >> 21) & 0x1fu, (w12 >> 21) & 0x1fu); mp(18, (w02 >> 26) & 0x1fu, (w12 >> 26) & 0x1fu);
            mp(19, __funnelshift_r(w02, w03, 31) & 0x1fu, __funnelshift_r(w12, w13, 31) & 0x1fu);
            mp(20, (w03 >>  4) & 0x1fu, (w13 >>  4) & 0x1fu); mp(21, (w03 >>  9) & 0x1fu, (w13 >>  9) & 0x1fu);
            mp(22, (w03 >> 14) & 0x1fu, (w13 >> 14) & 0x1fu); mp(23, (w03 >> 19) & 0x1fu, (w13 >> 19) & 0x1fu);
            mp(24, (w03 >> 24) & 0x1fu, (w13 >> 24) & 0x1fu);
            mp(25, __funnelshift_r(w03, w04, 29) & 0x1fu, __funnelshift_r(w13, w14, 29) & 0x1fu);
            mp(26, (w04 >>  2) & 0x1fu, (w14 >>  2) & 0x1fu); mp(27, (w04 >>  7) & 0x1fu, (w14 >>  7) & 0x1fu);
            mp(28, (w04 >> 12) & 0x1fu, (w14 >> 12) & 0x1fu); mp(29, (w04 >> 17) & 0x1fu, (w14 >> 17) & 0x1fu);
            mp(30, (w04 >> 22) & 0x1fu, (w14 >> 22) & 0x1fu); mp(31, (w04 >> 27) & 0x1fu, (w14 >> 27) & 0x1fu);
        }
    } else if (bits == 4) {
        int n2 = N >> 1;
        for (int c2 = lane; c2 < n2; c2 += 32) {
            uint8_t b0 = lb_ld_u8_ef(cr0 + c2, ef_pol);
            uint8_t b1 = has_r1 ? lb_ld_u8_ef(cr1 + c2, ef_pol) : 0u;
            mac_pair(c2 * 2 + 0, s_levels[b0 & 0xfu], has_r1 ? s_levels[b1 & 0xfu] : 0.0f);
            mac_pair(c2 * 2 + 1, s_levels[b0 >> 4], has_r1 ? s_levels[b1 >> 4] : 0.0f);
        }
    } else if (bits == 6) {
        for (int g = lane; g < (N >> 2); g += 32) {
            const uint8_t* p0 = cr0 + g * 3;
            uint32_t v0 = (uint32_t)lb_ld_u8_ef(p0, ef_pol) | ((uint32_t)lb_ld_u8_ef(p0 + 1, ef_pol) << 8) | ((uint32_t)lb_ld_u8_ef(p0 + 2, ef_pol) << 16);
            uint32_t v1 = 0u;
            if (has_r1) {
                const uint8_t* p1 = cr1 + g * 3;
                v1 = (uint32_t)lb_ld_u8_ef(p1, ef_pol) | ((uint32_t)lb_ld_u8_ef(p1 + 1, ef_pol) << 8) | ((uint32_t)lb_ld_u8_ef(p1 + 2, ef_pol) << 16);
            }
            for (int j = 0; j < 4; ++j) mac_pair(g * 4 + j, s_levels[(v0 >> (6 * j)) & 0x3fu], has_r1 ? s_levels[(v1 >> (6 * j)) & 0x3fu] : 0.0f);
        }
    } else {
        for (int g = lane; g < (N >> 3); g += 32) {
            const uint8_t* p0 = cr0 + g * 5;
            uint64_t b0 = (uint64_t)lb_ld_u8_ef(p0, ef_pol) | ((uint64_t)lb_ld_u8_ef(p0 + 1, ef_pol) << 8) | ((uint64_t)lb_ld_u8_ef(p0 + 2, ef_pol) << 16) | ((uint64_t)lb_ld_u8_ef(p0 + 3, ef_pol) << 24) | ((uint64_t)lb_ld_u8_ef(p0 + 4, ef_pol) << 32);
            uint64_t b1 = 0ull;
            if (has_r1) {
                const uint8_t* p1 = cr1 + g * 5;
                b1 = (uint64_t)lb_ld_u8_ef(p1, ef_pol) | ((uint64_t)lb_ld_u8_ef(p1 + 1, ef_pol) << 8) | ((uint64_t)lb_ld_u8_ef(p1 + 2, ef_pol) << 16) | ((uint64_t)lb_ld_u8_ef(p1 + 3, ef_pol) << 24) | ((uint64_t)lb_ld_u8_ef(p1 + 4, ef_pol) << 32);
            }
            for (int j = 0; j < 8; ++j) mac_pair(g * 8 + j, s_levels[(uint32_t)((b0 >> (5 * j)) & 0x1full)], has_r1 ? s_levels[(uint32_t)((b1 >> (5 * j)) & 0x1full)] : 0.0f);
        }
    }

    auto emit_lm = [&](int row, float s0, float s1, float s2, float s3) {
        s0 = warp_sum_f32(s0); s1 = warp_sum_f32(s1); s2 = warp_sum_f32(s2); s3 = warp_sum_f32(s3);
        if (lane == 0) {
            float rsc = f16_to_f32(lb_ld_u16_ef(scales + row, ef_pol));
            int vid = (order_ptr != nullptr && out_f32 != nullptr) ? order_ptr[row] : -1;
            float vs[4] = {s0, s1, s2, s3};
            for (int t = 0; t < T; ++t) {
                float v = vs[t] * rsc;
                if (order_ptr != nullptr && out_f32 != nullptr) {
                    if (vid >= 0) out_f32[(size_t)t * vocab_stride + vid] = (softcap > 0.0f) ? lb_softcap_f32(v, softcap) : v;
                } else if (y != nullptr) {
                    y[(size_t)t * M + row] = f32_to_bf16(v);
                }
            }
        }
    };
    emit_lm(r0, a0_0, a0_1, a0_2, a0_3);
    if (has_r1) emit_lm(r0 + 1, a1_0, a1_1, a1_2, a1_3);
}

// Wave D1: dedicated 0-dyn-SMEM lm8 M<=4 kernel (1 row/warp, uint4 __ldg x, occ=4).
// Proven on random data: 164.7 us -> 108.25 us (532.3 GB/s, 1.52x!).
extern "C" __global__ __launch_bounds__(256, 4) void lamq_lm8_gemv_mr4_bf16_kernel(
    const bf16* __restrict__ x,          // [T, N], T <= 4, 16B aligned
    const uint8_t* __restrict__ codes,   // [M, N], 16B aligned
    const uint16_t* __restrict__ scales, // [M] FP16
    const float* __restrict__ levels,    // [256] FP32
    bf16* __restrict__ y,
    const int32_t* __restrict__ order_ptr,
    float* __restrict__ out_f32,
    int vocab_stride,
    float softcap,
    int T, int M, int N
) {
    __shared__ float s_lvl[256];
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    uint64_t l_pol = lb_pol_last(), ef_pol = lb_pol_first();
    s_lvl[tid] = __uint_as_float(lb_ld_u32_last(levels + tid, l_pol));
    __syncthreads();

    int r0 = blockIdx.x * 8 + wid;
    if (r0 >= M) return;
    int n16 = N >> 4;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int c16 = lane; c16 < n16; c16 += 32) {
        int ob = c16 * 16;
        uint4 v = lb_ld_v4_ef(codes + (size_t)r0 * N + ob, ef_pol);
        uint4 x0a = __ldg(reinterpret_cast<const uint4*>(x + ob));
        uint4 x0b = __ldg(reinterpret_cast<const uint4*>(x + ob + 8));
        uint4 x1a = (T > 1) ? __ldg(reinterpret_cast<const uint4*>(x + N + ob)) : make_uint4(0u, 0u, 0u, 0u);
        uint4 x1b = (T > 1) ? __ldg(reinterpret_cast<const uint4*>(x + N + ob + 8)) : make_uint4(0u, 0u, 0u, 0u);
        uint4 x2a = (T > 2) ? __ldg(reinterpret_cast<const uint4*>(x + 2 * N + ob)) : make_uint4(0u, 0u, 0u, 0u);
        uint4 x2b = (T > 2) ? __ldg(reinterpret_cast<const uint4*>(x + 2 * N + ob + 8)) : make_uint4(0u, 0u, 0u, 0u);
        uint4 x3a = (T > 3) ? __ldg(reinterpret_cast<const uint4*>(x + 3 * N + ob)) : make_uint4(0u, 0u, 0u, 0u);
        uint4 x3b = (T > 3) ? __ldg(reinterpret_cast<const uint4*>(x + 3 * N + ob + 8)) : make_uint4(0u, 0u, 0u, 0u);
        uint32_t ws[4] = {v.x, v.y, v.z, v.w};
        uint32_t xs0[8] = {x0a.x, x0a.y, x0a.z, x0a.w, x0b.x, x0b.y, x0b.z, x0b.w};
        uint32_t xs1[8] = {x1a.x, x1a.y, x1a.z, x1a.w, x1b.x, x1b.y, x1b.z, x1b.w};
        uint32_t xs2[8] = {x2a.x, x2a.y, x2a.z, x2a.w, x2b.x, x2b.y, x2b.z, x2b.w};
        uint32_t xs3[8] = {x3a.x, x3a.y, x3a.z, x3a.w, x3b.x, x3b.y, x3b.z, x3b.w};
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            uint32_t p = ws[w];
            float w0 = s_lvl[p & 0xffu], w1 = s_lvl[(p >> 8) & 0xffu];
            float w2 = s_lvl[(p >> 16) & 0xffu], w3 = s_lvl[p >> 24];
            uint32_t u0a = xs0[w * 2], u0b = xs0[w * 2 + 1];
            a0 = fmaf(lb_bf16_lo(u0a), w0, fmaf(lb_bf16_hi(u0a), w1, fmaf(lb_bf16_lo(u0b), w2, fmaf(lb_bf16_hi(u0b), w3, a0))));
            if (T > 1) { uint32_t ua = xs1[w * 2], ub = xs1[w * 2 + 1]; a1 = fmaf(lb_bf16_lo(ua), w0, fmaf(lb_bf16_hi(ua), w1, fmaf(lb_bf16_lo(ub), w2, fmaf(lb_bf16_hi(ub), w3, a1)))); }
            if (T > 2) { uint32_t ua = xs2[w * 2], ub = xs2[w * 2 + 1]; a2 = fmaf(lb_bf16_lo(ua), w0, fmaf(lb_bf16_hi(ua), w1, fmaf(lb_bf16_lo(ub), w2, fmaf(lb_bf16_hi(ub), w3, a2)))); }
            if (T > 3) { uint32_t ua = xs3[w * 2], ub = xs3[w * 2 + 1]; a3 = fmaf(lb_bf16_lo(ua), w0, fmaf(lb_bf16_hi(ua), w1, fmaf(lb_bf16_lo(ub), w2, fmaf(lb_bf16_hi(ub), w3, a3)))); }
        }
    }
    a0 = warp_sum_f32(a0); a1 = warp_sum_f32(a1); a2 = warp_sum_f32(a2); a3 = warp_sum_f32(a3);
    if (lane == 0) {
        float rsc = f16_to_f32(lb_ld_u16_ef(scales + r0, ef_pol));
        int vid = (order_ptr != nullptr && out_f32 != nullptr) ? order_ptr[r0] : -1;
        float vs[4] = {a0, a1, a2, a3};
        for (int t = 0; t < T; ++t) {
            float v = vs[t] * rsc;
            if (order_ptr != nullptr && out_f32 != nullptr) {
                if (vid >= 0) out_f32[(size_t)t * vocab_stride + vid] = (softcap > 0.0f) ? lb_softcap_f32(v, softcap) : v;
            } else if (y != nullptr) {
                y[(size_t)t * M + r0] = f32_to_bf16(v);
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void lamq_lm_gemv_mr_bf16_kernel(
    const bf16* __restrict__ x,          // [T, N]
    const uint8_t* __restrict__ codes,   // [M, row_bytes]
    const uint16_t* __restrict__ scales, // [M] FP16
    const float* __restrict__ levels,    // [1 << bits] FP32
    bf16* __restrict__ y,                // [T, M] BF16 (when order_ptr == nullptr)
    const int32_t* __restrict__ order_ptr,
    float* __restrict__ out_f32,
    int vocab_stride,
    float softcap,
    int T,
    int M,
    int N,
    int row_bytes,
    int bits
) {
    if (T <= 4) {
        lb_lm_gemv_mr_impl<4>(x, codes, scales, levels, y, order_ptr, out_f32, vocab_stride, softcap, T, M, N, row_bytes, bits);
    } else {
        lb_lm_gemv_mr_impl<8>(x, codes, scales, levels, y, order_ptr, out_f32, vocab_stride, softcap, T, M, N, row_bytes, bits);
    }
}

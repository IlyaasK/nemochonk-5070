// Symmetric per-row INT8 linear (GEMV + tiled GEMM) and BF16 linear (GEMV + tiled GEMM).
#include "common.cuh"
#include <cuda.h>

// One warp per output channel. The caller always launches eight warps per CTA.
// Specialize the token count so neither the partial sums nor the vector loads
// need local memory. The same weight vector feeds all active tokens.
__device__ __forceinline__ void store_output(float* out, float v) {
    *out = v;
}

__device__ __forceinline__ void store_output(uint16_t* out, float v) {
    uint16_t bits;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(bits) : "f"(v));
    *out = bits;
}

// W1 is rounded to BF16 *before* the nonlinearity, and again before the
// square. Match the two separate kernels, including BF16 round-to-nearest.
__device__ __forceinline__ float clipped_tanh(uint16_t x) {
    float t = bf16_to_f32_dev(x) * (1.f / 16.f);
    return 16.f * fast_tanh(fminf(fmaxf(t, -10.f), 10.f));
}

template <bool Relu2, class Out>
__device__ __forceinline__ void store_projection(Out* out, float v) {
    if constexpr (Relu2) {
        uint16_t bits, r;
        asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(bits) : "f"(v));
        asm("cvt.rn.relu.bf16.f32 %0, %1;" : "=h"(r) : "f"(clipped_tanh(bits)));
        asm("mul.rn.bf16 %0, %1, %1;" : "=h"(bits) : "h"(r));
        *out = bits;
    } else {
        store_output(out, v);
    }
}

__device__ __forceinline__ uint32_t activate_pair(uint32_t bits) {
    uint32_t r;
    asm("cvt.rn.relu.bf16x2.f32 %0, %1, %2;" : "=r"(r)
        : "f"(clipped_tanh(bits >> 16)), "f"(clipped_tanh(uint16_t(bits))));
    asm("mul.rn.bf16x2 %0, %1, %1;" : "=r"(bits) : "r"(r));
    return bits;
}

__device__ __forceinline__ float as_float(int8_t v) { return float(v); }
__device__ __forceinline__ float as_float(uint16_t v) { return bf16_to_f32_dev(v); }

__device__ __forceinline__ void unpack_bf16(uint32_t pair, float* dst) {
    dst[0] = __uint_as_float(pair << 16);
    dst[1] = __uint_as_float(pair & 0xffff0000u);
}

__device__ __forceinline__ void unpack_bf16(uint4 v, float* dst) {
    unpack_bf16(v.x, dst);
    unpack_bf16(v.y, dst + 2);
    unpack_bf16(v.z, dst + 4);
    unpack_bf16(v.w, dst + 6);
}

// S2.6 interprets a signed byte as b / 64. A UE8M0 exponent of
// 127 + 6 in both lanes recovers the exact BF16 integers, including -128.
template <int OFFSET>
__device__ __forceinline__ uint32_t int8_pair(uint32_t bytes) {
    uint32_t result;
    asm("cvt.rn.scaled::n2::ue8m0.bf16x2.s2f6x2 %0, %1, %2;"
        : "=r"(result) : "h"(uint16_t(bytes >> (8 * OFFSET))), "h"(uint16_t(0x8585)));
    return result;
}

__device__ __forceinline__ void unpack_int8(uint32_t bytes, float* dst) {
    unpack_bf16(int8_pair<0>(bytes), dst);
    unpack_bf16(int8_pair<2>(bytes), dst + 2);
}

// With 32-byte-aligned activations the two unrolled halves share one
// LDG.256. Keep 16 INT8 weights per lane to preserve the reduction order.
__device__ __forceinline__ uint4 activation_half(const uint16_t* x, int half) {
    uint4 lo, hi;
    asm("ld.global.ca.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
        : "=r"(lo.x), "=r"(lo.y), "=r"(lo.z), "=r"(lo.w),
          "=r"(hi.x), "=r"(hi.y), "=r"(hi.z), "=r"(hi.w)
        : "l"(x));
    return half ? hi : lo;
}

template <int ROWS, bool Stream = false, bool WideX = false, bool Relu2 = false, class W, class Out>
__device__ __forceinline__ void gemv_rows(const W* __restrict__ w,
                                          const float* __restrict__ scales,
                                          const uint16_t* __restrict__ x,
                                          Out* __restrict__ out, int M, int N, int K,
                                          const uint32_t* ids = nullptr,
                                          int block = blockIdx.x) {
    constexpr int width = 16 / sizeof(W);
    int lane = threadIdx.x & 31;
    int n = block * 8 + threadIdx.x / 32;
    if (n >= N) return;
    const int row = ids ? ids[n] : n;
    const W* weights = w + (size_t)row * K;
    float acc[ROWS] = {};
    const bool aligned = WideX || (((uintptr_t)weights | (uintptr_t)x | (K * sizeof(*x))) & 15) == 0;
    const int end = aligned ? K / width * width : 0;
    for (int k = lane * width; k < end; k += 32 * width) {
        uint4 v;
        if constexpr (Stream) {
            // Prefer the reused activations over streaming weights.
            unsigned long long policy;
            asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
            asm("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v4.u32 "
                "{%0,%1,%2,%3}, [%4], %5;"
                : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                : "l"(weights + k), "l"(policy));
        } else {
            v = *reinterpret_cast<const uint4*>(weights + k);
        }
        // Keep only half the INT8 vector expanded at once for M=5..8.
        #pragma unroll (ROWS == 8 ? 1 : 2)
        for (int h = 0; h < width / 8; ++h) {
            float wf[8];
            if constexpr (sizeof(W) == 1) {
                unpack_int8(h == 0 ? v.x : v.z, wf);
                unpack_int8(h == 0 ? v.y : v.w, wf + 4);
            } else {
                unpack_bf16(v, wf);
            }
            #pragma unroll
            for (int m = 0; m < ROWS; ++m) {
                if (ROWS == 8 && m >= M) continue;
                const uint16_t* p = x + (size_t)m * K + k;
                float xf[8];
                if constexpr (WideX) {
                    unpack_bf16(activation_half(p, h), xf);
                } else {
                    unpack_bf16(reinterpret_cast<const uint4*>(p)[h], xf);
                }
                float sum = 0.0f;
                #pragma unroll
                for (int j = 0; j < 8; ++j)
                    sum = fmaf(wf[j], xf[j], sum);
                acc[m] += sum;
            }
        }
    }
    // Unaligned views and odd strides use the same warp reduction.
    for (int k = end + lane; k < K; k += 32) {
        float wf = as_float(weights[k]);
        #pragma unroll
        for (int m = 0; m < ROWS; ++m) {
            if (ROWS != 8 || m < M)
                acc[m] = fmaf(wf, bf16_to_f32_dev(x[(size_t)m * K + k]), acc[m]);
        }
    }
    float scale = sizeof(W) == 1 ? scales[row] : 1.0f;
    #pragma unroll
    for (int m = 0; m < ROWS; ++m) {
        if (ROWS == 8 && m >= M) continue;
        float v = warp_sum(acc[m]);
        if (lane == 0) store_projection<Relu2>(out + (size_t)m * N + n, v * scale);
    }
}

template <bool WideX = false, class W, class Out>
__device__ __forceinline__ void gemv(const W* w, const float* scales, const uint16_t* x,
                                     Out* out, int M, int N, int K) {
    switch (M) {
        case 1: return gemv_rows<1, false, WideX>(w, scales, x, out, M, N, K);
        case 2: return gemv_rows<2, false, WideX>(w, scales, x, out, M, N, K);
        case 3: return gemv_rows<3, false, WideX>(w, scales, x, out, M, N, K);
        case 4: return gemv_rows<4, false, WideX>(w, scales, x, out, M, N, K);
        default: return gemv_rows<8>(w, scales, x, out, M, N, K);
    }
}

extern "C" __global__ void bf16_gemv_bf16_kernel(const uint16_t* w, const uint16_t* x,
                                                 uint16_t* out, int M, int N, int K) {
    gemv(w, nullptr, x, out, M, N, K);
}

extern "C" __global__ void bf16_gemv_f32_kernel(const uint16_t* w, const uint16_t* x,
                                                float* out, int M, int N, int K) {
    gemv(w, nullptr, x, out, M, N, K);
}

// ---------------------------------------------------------------------------
// Tensor Core linears. All products accumulate in FP32.
// ---------------------------------------------------------------------------

__device__ __forceinline__ void mma_bf16(float* c, uint32_t a0, uint32_t a1,
                                         uint32_t a2, uint32_t a3,
                                         uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ bool aligned16(const void* a, const void* b) {
    return (((uintptr_t)a | (uintptr_t)b) & 15) == 0;
}

// One 16x8 MMA tile per CTA, with eight disjoint K slices. No global partial
// buffer or atomics. Put the longer output axis on the m16 operand: tokens
// for BF16 gate/decay and channels for four-token INT8 decode.
template <bool Relu2 = false, bool Attention = false, class A, class Out>
__device__ __forceinline__ void narrow_mma(const A* a, const uint16_t* b,
                                           const float* scales, Out* out, int M, int N,
                                           int block = blockIdx.x) {
    constexpr bool quant = sizeof(A) == 1;
    constexpr int K = 3072;
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    int group = lane / 4, pair = lane % 4;
    int row = (quant ? block : int(blockIdx.y)) * 16 + group;
    int col = quant ? group : block * 8 + group;
    int rows = quant ? N : M, cols = quant ? M : N;
    const A* a0 = a + (size_t)min(row, rows - 1) * K + pair * 8;
    const A* a1 = a + (size_t)min(row + 8, rows - 1) * K + pair * 8;
    b += (size_t)min(col, cols - 1) * K + pair * 8;
    float acc[4] = {};
    #pragma unroll (quant && !Attention ? 2 : 3)
    for (int k = warp * 32; k < K; k += 8 * 32) {
        uint4 v = *reinterpret_cast<const uint4*>(b + k);
        if constexpr (quant) {
            uint2 u, w;
            if constexpr (Attention) {
                asm("ld.global.nc.L2::256B.v2.u32 {%0,%1}, [%2];"
                    : "=r"(u.x), "=r"(u.y) : "l"(a0 + k));
                asm("ld.global.nc.L2::256B.v2.u32 {%0,%1}, [%2];"
                    : "=r"(w.x), "=r"(w.y) : "l"(a1 + k));
            } else {
                u = *reinterpret_cast<const uint2*>(a0 + k);
                w = *reinterpret_cast<const uint2*>(a1 + k);
            }
            mma_bf16(acc, int8_pair<0>(u.x), int8_pair<0>(w.x),
                     int8_pair<2>(u.x), int8_pair<2>(w.x), v.x, v.y);
            mma_bf16(acc, int8_pair<0>(u.y), int8_pair<0>(w.y),
                     int8_pair<2>(u.y), int8_pair<2>(w.y), v.z, v.w);
        } else {
            uint4 u = *reinterpret_cast<const uint4*>(a0 + k);
            uint4 w = *reinterpret_cast<const uint4*>(a1 + k);
            mma_bf16(acc, u.x, w.x, u.y, w.y, v.x, v.y);
            mma_bf16(acc, u.z, w.z, u.w, w.w, v.z, v.w);
        }
    }
    __shared__ float4 partial[8][32];
    partial[warp][lane] = {acc[0], acc[1], acc[2], acc[3]};
    __syncthreads();
    if (warp != 0) return;
    #pragma unroll
    for (int s = 1; s < 8; ++s) {
        float4 v = partial[s][lane];
        acc[0] += v.x;
        acc[1] += v.y;
        acc[2] += v.z;
        acc[3] += v.w;
    }
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        int r = row + 8 * i;
        if (r >= rows) continue;
        float scale = quant ? scales[r] : 1.0f;
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            int c = (quant ? 0 : block * 8) + pair * 2 + j;
            if (c < cols) {
                size_t idx = quant ? (size_t)c * N + r : (size_t)r * N + c;
                store_projection<Relu2>(out + idx, acc[2 * i + j] * scale);
            }
        }
    }
}

template<bool Stream>
__device__ __forceinline__ void attention_gemv(
    const int8_t* w, const float* scale, const uint16_t* x, uint16_t* out, int M, int N, int block) {
    if (M == 1)
        gemv_rows<1, Stream, true>(w, scale, x, out, M, N, 3072, nullptr, block);
    else if (M == 2)
        gemv_rows<2, Stream, true>(w, scale, x, out, M, N, 3072, nullptr, block);
    else
        gemv_rows<3, Stream, true>(w, scale, x, out, M, N, 3072, nullptr, block);
}

// The GDP and DSA projections share x and K. Each block owns a complete
// channel tile of one projection, with the original per-token output stride.
extern "C" __global__ void __launch_bounds__(256, 4)
int8_attention_bf16_kernel(
    const uint16_t* x, int M, int use_mma,
    const int8_t* w, const float* scale, uint16_t* out, int N,
    const int8_t* wk, const float* sk, uint16_t* k, int nk,
    const int8_t* wv, const float* sv, uint16_t* v, int nv,
    const int8_t* wg, const float* sg, uint16_t* gate, int ng) {
    int width = use_mma ? 16 : 8;
    int first = blockIdx.x * width;
    if (first >= N + nk + nv) {
        first -= N + nk + nv;
        w = wg; scale = sg; out = gate; N = ng;
    } else if (first >= N + nk) {
        first -= N + nk;
        w = wv; scale = sv; out = v; N = nv;
    } else if (first >= N) {
        first -= N;
        w = wk; scale = sk; out = k; N = nk;
    }
    if (use_mma) {
        narrow_mma<false, true>(w, x, scale, out, M, N, first / 16);
    } else if (gridDim.x * 8 * 3072 > (48 << 20)) {
        // GDP's four projections exceed L2. Stream the weights but keep x.
        attention_gemv<true>(w, scale, x, out, M, N, first / 8);
    } else {
        attention_gemv<false>(w, scale, x, out, M, N, first / 8);
    }
}

// Preserve the four-row verifier's MMA reduction order at shorter depths.
// narrow_mma clamps unused input columns and predicates the output stores.
extern "C" __global__ void int8_verify_bf16_kernel(
    const int8_t* w, const float* scales, const uint16_t* x, uint16_t* out, int M, int N) {
    narrow_mma(w, x, scales, out, M, N);
}

// K=3072, aligned FFN W1. Split-K must match the verifier even for M=1.
extern "C" __global__ void __launch_bounds__(256, 4)
int8_ffn_bf16_kernel(const int8_t* w, const float* scales, const uint16_t* x,
                     uint16_t* out, int M, int N) {
    if (M == 1) {
        gemv_rows<1, false, true, true>(w, scales, x, out, M, N, 3072);
    } else if (M == 2) {
        gemv_rows<2, false, true, true>(w, scales, x, out, M, N, 3072);
    } else {
        gemv_rows<3, false, true, true>(w, scales, x, out, M, N, 3072);
    }
}

// Keep verify separate: a 4096-channel grid needs six resident CTAs/SM.
extern "C" __global__ void __launch_bounds__(256, 6)
int8_verify_ffn_bf16_kernel(const int8_t* w, const float* scales, const uint16_t* x,
                            uint16_t* out, int M, int N) {
    narrow_mma<true>(w, x, scales, out, M, N);
}

template <class Out>
__device__ __forceinline__ void int8_gemv(const int8_t* w, const float* scales,
                                          const uint16_t* x, Out* out, int M, int N, int K) {
    // Keep the verifier arithmetic at K=3072. Switching the other K
    // widths to split-K MMA changes BF16 rounding and greedy tokens.
    // The raw grid has twice as many CTAs as narrow_mma needs.
    const bool wide = ((uintptr_t)x & 31) == 0 && ((uintptr_t)w & 15) == 0 && K % 16 == 0;
    if (M >= 4 && M <= 8 && K == 3072 && N < 16384 && aligned16(w, x)) {
        if (blockIdx.x * 16 < N) narrow_mma(w, x, scales, out, M, N);
    } else if (wide && M >= 1 && M <= 4) {
        gemv<true>(w, scales, x, out, M, N, K);
    } else {
        gemv(w, scales, x, out, M, N, K);
    }
}

extern "C" __global__ void __launch_bounds__(256, 4)
int8_gemv_bf16_kernel(const int8_t* w, const float* scales, const uint16_t* x,
                      uint16_t* out, int M, int N, int K) {
    int8_gemv(w, scales, x, out, M, N, K);
}

extern "C" __global__ void __launch_bounds__(256, 4)
int8_gemv_f32_kernel(const int8_t* w, const float* scales, const uint16_t* x,
                     float* out, int M, int N, int K) {
    if (N >= 16384 && (M == 1 || (M >= 4 && M <= 8))) {
        if (M == 1) gemv_rows<1, true>(w, scales, x, out, M, N, K);
        else if (M == 4) gemv_rows<4, true>(w, scales, x, out, M, N, K);
        else gemv_rows<8, true>(w, scales, x, out, M, N, K);
    } else {
        int8_gemv(w, scales, x, out, M, N, K);
    }
}

extern "C" __global__ void __launch_bounds__(256, 4)
int8_gemv_f32_indexed_kernel(const int8_t* w, const float* scales, const uint16_t* x,
                            float* out, int N, int K, const uint32_t* ids) {
    gemv_rows<1, true>(w, scales, x, out, 1, N, K, ids);
}

__device__ __forceinline__ void copy_async(void* dst, const void* src) {
    uint32_t addr = __cvta_generic_to_shared(dst);
    asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;"
                 :: "r"(addr), "l"(src) : "memory");
}

__device__ __forceinline__ void copy_async_hint(void* dst, const void* src, uint64_t pol) {
    uint32_t addr = __cvta_generic_to_shared(dst);
    sm120_cp_async_16_evict_normal_256B(addr, src, pol);
}

__device__ __forceinline__ void copy_async_stream(void* dst, const void* src, uint64_t pol) {
    uint32_t addr = __cvta_generic_to_shared(dst);
    sm120_cp_async_16_evict_first_256B(addr, src, pol);
}

__device__ __forceinline__ void commit_stage() {
    asm volatile("cp.async.commit_group;" ::: "memory");
}

template <int Stages>
__device__ __forceinline__ void await_stage() {
    asm volatile("cp.async.wait_group %0;" :: "n"(Stages - 2) : "memory");
    __syncthreads();
}

// Each 128-thread copy covers 16 or 32 panel rows. Clamp M/N loads;
// stores predicate those rows away. Only odd K or unaligned views need the
// scalar copy, which zero-pads K before using the same MMA loop.
template <bool Aligned, int XorMask, int Shift, class T, int Rows, int Cols>
__device__ __forceinline__ void load_panel(T (&dst)[Rows][Cols], const T* src,
                                           int row, int limit, int K, int k) {
    constexpr int width = 16 / sizeof(T);
    constexpr int lanes = Cols / width;
    constexpr int stride = 128 / lanes;
    int p = threadIdx.x % lanes * width;
    #pragma unroll
    for (int i = 0; i < Rows; i += stride) {
        int r = threadIdx.x / lanes + i;
        int col = p ^ ((r & XorMask) << Shift);
        unsigned input_row = min(row + r, limit - 1);
        const T* input = src + (size_t)input_row * (unsigned)K;
        if constexpr (Aligned) {
            copy_async(&dst[r][col], input + k + p);
        } else {
            #pragma unroll 1
            for (int j = 0; j < width; ++j)
                dst[r][col + j] = k + p + j < K ? input[k + p + j] : 0;
        }
    }
}

template <int BM, int BN>
struct alignas(16) DenseTile {
    uint16_t x[BM][64];
    int8_t w[BN][64];
};

template <bool Aligned, int BM, int BN>
__device__ __forceinline__ void stage_int8(DenseTile<BM, BN>& tile, const int8_t* w,
                                           const uint16_t* x, int m, int n,
                                           int M, int N, int K, int k) {
    // Full tiles: each lane reads 16 contiguous weights, and two 8-element
    // activation vectors. XOR bit 3 on odd X rows to alternate the banks.
    // For two K slices a lane reads just eight weights and eight activations.
    if constexpr (BN == 64) {
        load_panel<Aligned, 0, 0>(tile.w, w, n, N, K, k);
        load_panel<Aligned, 1, 3>(tile.x, x, m, M, K, k);
    } else {
        load_panel<Aligned, 2, 4>(tile.w, w, n, N, K, k);
        load_panel<Aligned, 1, 5>(tile.x, x, m, M, K, k);
    }
}

// The tiled HMMA loop is faster with the integer permutation sequence.
// For a two's complement byte b, the desired integer is (b & 127) - (b & 128).
// BF16 bits 0x4300 | (b & 127) encode 128 + (b & 127), with unit spacing.
// Bits 0x4300 | (b & 128) encode either 128 or 256. Their difference is an
// exactly representable integer in [-128,127], including for b = 0x80.
template <int OFFSET>
__device__ __forceinline__ uint32_t tile_int8_pair(uint32_t bytes) {
    uint32_t pair = __byte_perm(bytes, 0x43434343u, 0x4140 + OFFSET * 0x101);
    uint32_t a = pair & 0xff7fff7fu;
    uint32_t b = pair & 0xff80ff80u;
    uint32_t result;
    asm("sub.rn.bf16x2 %0, %1, %2;" : "=r"(result) : "r"(a), "r"(b));
    return result;
}

template <int BM, int BN>
__device__ __forceinline__ void compute_int8(const DenseTile<BM, BN>& tile,
                                             float (&acc)[BM / 8][4]) {
    constexpr bool split = BN == 32;
    int warp = threadIdx.x / 32, group = threadIdx.x % 32 / 4, pair = threadIdx.x % 4;
    int row = (split ? warp / 2 : warp) * 16 + group;
    int k = split ? (warp % 2) * 32 + pair * 8 : pair * 16;
    uint4 b[2];
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int8_t* p = &tile.w[row + 8 * i][k ^ (split ? (row & 2) * 16 : 0)];
        if constexpr (split) {
            auto v = *reinterpret_cast<const uint2*>(p);
            b[i] = make_uint4(v.x, v.y, 0, 0);
        } else {
            b[i] = *reinterpret_cast<const uint4*>(p);
        }
    }
    #pragma unroll
    for (int h = 0; h < (split ? 1 : 2); ++h) {
        // Pair the same permutation of K on both operands. Each LDS.128
        // feeds two k16 steps; reuse each converted W fragment across BM.
        uint4 a[BM / 8];
        int col = (k + h * 8) ^ ((group & 1) * (split ? 32 : 8));
        #pragma unroll
        for (int i = 0; i < BM / 8; ++i)
            a[i] = *reinterpret_cast<const uint4*>(&tile.x[group + i * 8][col]);
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            uint32_t u = h ? (j ? b[0].w : b[0].z) : (j ? b[0].y : b[0].x);
            uint32_t v = h ? (j ? b[1].w : b[1].z) : (j ? b[1].y : b[1].x);
            uint32_t a0 = tile_int8_pair<0>(u), a1 = tile_int8_pair<0>(v);
            uint32_t a2 = tile_int8_pair<2>(u), a3 = tile_int8_pair<2>(v);
            #pragma unroll
            for (int i = 0; i < BM / 8; ++i)
                mma_bf16(acc[i], a0, a1, a2, a3, j ? a[i].z : a[i].x, j ? a[i].w : a[i].y);
        }
    }
}

union Int8Storage {
    DenseTile<64, 64> full[2];
    DenseTile<32, 64> half[4];
    DenseTile<32, 32> quarter[4];
};

template <int Unroll, bool Aligned, int BM, int BN, int Stages, class Out>
__device__ __forceinline__ void int8_tiles(DenseTile<BM, BN> (&tiles)[Stages],
                                           const int8_t* __restrict__ w,
                                           const float* __restrict__ scales,
                                           const uint16_t* __restrict__ x, Out* __restrict__ out,
                                           int M, int N, int K, int index) {
    int mt = (M + BM - 1) / BM;
    if (index >= mt * ((N + BN - 1) / BN)) return;
    int m0 = index % mt * BM, n0 = index / mt * BN;
    float acc[BM / 8][4] = {};
    #pragma unroll
    for (int i = 0; i < Stages - 1; ++i) {
        if (i * 64 < K) stage_int8<Aligned>(tiles[i], w, x, m0, n0, M, N, K, i * 64);
        commit_stage();
    }

    // Production K is a multiple of 768. Strip-mine explicitly: unrolling
    // a dynamic remainder loop made ptxas spill the panel pointers.
    for (int base = 0; base < K; base += 64 * Unroll) {
        #pragma unroll
        for (int u = 0; u < Unroll; ++u) {
            int k = base + u * 64;
            int s = k / 64 % Stages;
            await_stage<Stages>();
            int next = k + (Stages - 1) * 64;
            if (next < K)
                stage_int8<Aligned>(tiles[(s + Stages - 1) % Stages], w, x, m0, n0, M, N, K, next);
            // Empty groups drain the pipeline without an out-of-bounds copy.
            commit_stage();
            compute_int8(tiles[s], acc);
        }
    }

    int t = threadIdx.x, warp = t / 32;
    if constexpr (BN == 32) {
        // Reuse the drained pipeline to reduce paired warps before scaling.
        __syncthreads();
        float4* tmp = reinterpret_cast<float4*>(tiles);
        if (warp & 1) {
            #pragma unroll
            for (int i = 0; i < BM / 8; ++i)
                tmp[i * 128 + t] = {acc[i][0], acc[i][1], acc[i][2], acc[i][3]};
        }
        __syncthreads();
        if (warp & 1) return;
        #pragma unroll
        for (int i = 0; i < BM / 8; ++i) {
            float4 v = tmp[i * 128 + t + 32];
            acc[i][0] += v.x;
            acc[i][1] += v.y;
            acc[i][2] += v.z;
            acc[i][3] += v.w;
        }
        warp /= 2;
    }
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        int n = n0 + warp * 16 + t % 32 / 4 + j * 8;
        if (n >= N) continue;
        float scale = scales[n];
        #pragma unroll
        for (int i = 0; i < BM / 8; ++i) {
            #pragma unroll
            for (int d = 0; d < 2; ++d) {
                int m = m0 + i * 8 + t % 4 * 2 + d;
                if (m < M) store_output(out + (size_t)m * N + n, acc[i][2 * j + d] * scale);
            }
        }
    }
}

template <class Out>
__device__ __forceinline__ void int8_gemm_dispatch(const int8_t* w, const float* scales,
                                                   const uint16_t* x, Out* out,
                                                   int M, int N, int K) {
    // Retain the legacy 32x32 grid and 256-thread raw ABI. Four warps do
    // the work; typed callers need only launch those four.
    if (threadIdx.x >= 128) return;
    __shared__ Int8Storage storage;
    int index = blockIdx.y * gridDim.x + blockIdx.x;
    if (!aligned16(w, x) || K % 64 != 0)
        return int8_tiles<1, false>(storage.full, w, scales, x, out, M, N, K, index);
    if (K == 3072) {
        int count = ((M + 63) / 64) * ((N + 63) / 64);
        int tail = count % 48;
        // Subdivide only if that cuts the last wave. Quarter tiles pay
        // for a CTA-local K reduction, worth it only on short grids.
        if (count <= 144 && ((tail > 0 && tail <= 12) || (tail > 24 && tail <= 36)))
            return int8_tiles<12, true>(storage.quarter, w, scales, x, out, M, N, 3072, index);
        // With complete M tiles the two rasters agree at every pair of
        // half tiles. Keep full waves intact and split just the last wave.
        // Legacy 256-thread blocks also benefit from splitting an odd wave.
        if ((tail > 0 && tail <= 24) || (blockDim.x == 256 && count % 96 == 48)) {
            int prefix = M % 64 == 0 && count > 144 && tail ? count - tail : 0;
            if (index >= prefix)
                return int8_tiles<12, true>(storage.half, w, scales, x, out, M, N, 3072,
                                            index + prefix);
        }
        return int8_tiles<24, true>(storage.full, w, scales, x, out, M, N, 3072, index);
    }
    if (K % 768 == 0)
        return int8_tiles<12, true>(storage.full, w, scales, x, out, M, N, K, index);
    int8_tiles<1, true>(storage.full, w, scales, x, out, M, N, K, index);
}

extern "C" __global__ void __launch_bounds__(256)
int8_gemm_bf16_kernel(const int8_t* w, const float* scales, const uint16_t* x,
                      uint16_t* out, int M, int N, int K) {
    int8_gemm_dispatch(w, scales, x, out, M, N, K);
}

extern "C" __global__ void __launch_bounds__(256)
int8_gemm_f32_kernel(const int8_t* w, const float* scales, const uint16_t* x,
                     float* out, int M, int N, int K) {
    int8_gemm_dispatch(w, scales, x, out, M, N, K);
}

struct alignas(16) Bf16Tile {
    uint16_t x[32][64];
    uint16_t w[32][64];
};

template <bool Aligned>
__device__ __forceinline__ void stage_bf16(Bf16Tile& tile, const uint16_t* w,
                                           const uint16_t* x, int m, int n,
                                           int M, int N, int K, int k) {
    load_panel<Aligned, 7, 3>(tile.x, x, m, M, K, k);
    load_panel<Aligned, 7, 3>(tile.w, w, n, N, K, k);
}

template <bool Weight = false, bool Tma64 = false, class T, int Cols>
__device__ __forceinline__ uint4 matrix16(const T panel[][Cols], int base, int k) {
    constexpr int width = 16 / sizeof(T);
    int lane = threadIdx.x % 32;
    // IMMA B consumes two adjacent registers per n8. Swap the middle
    // two 8x8 matrix addresses so LDSM writes those pairs directly.
    if constexpr (Weight) lane = (lane & 7) | ((lane & 8) << 1) | ((lane & 16) >> 1);
    int r = base + lane % 16;
    // The TMA swizzle XORs bits 7:8 into bits 4:5 for a 64-byte row.
    static_assert(!Tma64 || (sizeof(T) == 1 && Cols == 64));
    int swizzle = Tma64 ? ((r >> 1) & 3) : (r & 7);
    int col = (k + lane / 16 * width) ^ (swizzle * width);
    uint32_t addr = __cvta_generic_to_shared(&panel[r][col]);
    uint4 v;
    asm("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(addr) : "memory");
    return v;
}

template <int Stages, bool Aligned, class Out>
__device__ __forceinline__ void bf16_tiles(Bf16Tile* tiles, const uint16_t* __restrict__ w,
                                           const uint16_t* __restrict__ x, Out* __restrict__ out,
                                           int M, int N, int K) {
    if (threadIdx.x >= 128) return;
    int m0 = blockIdx.y * 32, n0 = blockIdx.x * 32;
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    int wm = warp / 2 * 16, wn = warp % 2 * 16;
    float acc[2][4] = {};
    #pragma unroll
    for (int i = 0; i < Stages - 1; ++i) {
        if (i * 64 < K) stage_bf16<Aligned>(tiles[i], w, x, m0, n0, M, N, K, i * 64);
        commit_stage();
    }
    #pragma unroll (Aligned ? Stages : 1)
    for (int k = 0; k < K; k += 64) {
        int s = k / 64 % Stages;
        await_stage<Stages>();
        int next = k + (Stages - 1) * 64;
        if (next < K)
            stage_bf16<Aligned>(tiles[(s + Stages - 1) % Stages], w, x, m0, n0, M, N, K, next);
        commit_stage();
        #pragma unroll
        for (int j = 0; j < 64; j += 16) {
            uint4 a = matrix16(tiles[s].x, wm, j);
            uint4 b = matrix16(tiles[s].w, wn, j);
            mma_bf16(acc[0], a.x, a.y, a.z, a.w, b.x, b.z);
            mma_bf16(acc[1], a.x, a.y, a.z, a.w, b.y, b.w);
        }
    }
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        int m = m0 + wm + lane / 4 + i * 8;
        if (m >= M) continue;
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            int n = n0 + wn + lane % 4 * 2 + j * 8;
            if constexpr (sizeof(Out) == 4) {
                if ((N & 1) == 0 && ((uintptr_t)out & 7) == 0) {
                    if (n < N) *reinterpret_cast<float2*>(out + (size_t)m * N + n) =
                        make_float2(acc[j][2 * i], acc[j][2 * i + 1]);
                    continue;
                }
            }
            if (n < N) store_output(out + (size_t)m * N + n, acc[j][2 * i]);
            if (n + 1 < N) store_output(out + (size_t)m * N + n + 1, acc[j][2 * i + 1]);
        }
    }
}

template <class Out>
__device__ __forceinline__ void bf16_gemm_dispatch(const uint16_t* w, const uint16_t* x,
                                                   Out* out, int M, int N, int K) {
    __shared__ Bf16Tile tiles[4];
    bool aligned = aligned16(w, x);
    if (K == 3072 && aligned)
        bf16_tiles<4, true>(tiles, w, x, out, M, N, 3072);
    else if (aligned && K % 64 == 0 && K >= 256)
        bf16_tiles<4, true>(tiles, w, x, out, M, N, K);
    else if (aligned && K % 64 == 0)
        bf16_tiles<2, true>(tiles, w, x, out, M, N, K);
    else
        bf16_tiles<2, false>(tiles, w, x, out, M, N, K);
}

extern "C" __global__ void bf16_gemm_bf16_kernel(const uint16_t* w, const uint16_t* x,
                                                 uint16_t* out, int M, int N, int K) {
    bf16_gemm_dispatch(w, x, out, M, N, K);
}

extern "C" __global__ void bf16_gemm_f32_kernel(const uint16_t* w, const uint16_t* x,
                                                float* out, int M, int N, int K) {
    bf16_gemm_dispatch(w, x, out, M, N, K);
}

// The narrow launchers select this only for aligned K=3072 projections.
extern "C" __global__ void __launch_bounds__(256, 4)
bf16_gemm_narrow_f32_kernel(const uint16_t* w, const uint16_t* x,
                            float* out, int M, int N, int K) {
    narrow_mma(x, w, nullptr, out, M, N);
}

// Grid.x covers the three decay tiles then the nine beta tiles.
extern "C" __global__ void gdp_decay_beta_kernel(
    const uint16_t* x, const uint16_t* wd, const uint16_t* wb,
    float* decay, float* beta, int M) {
    bool first = blockIdx.x < 3;
    int block = first ? blockIdx.x : blockIdx.x - 3;
    const uint16_t* w = first ? wd : wb;
    float* out = first ? decay : beta;
    int n = first ? 24 : 72;
    if (M > 8) {
        narrow_mma(x, w, nullptr, out, M, n, block);
    } else {
        switch (M) {
            case 1: return gemv_rows<1>(w, nullptr, x, out, M, n, 3072, nullptr, block);
            case 2: return gemv_rows<2>(w, nullptr, x, out, M, n, 3072, nullptr, block);
            case 3: return gemv_rows<3>(w, nullptr, x, out, M, n, 3072, nullptr, block);
            case 4: return gemv_rows<4>(w, nullptr, x, out, M, n, 3072, nullptr, block);
            default: return gemv_rows<8>(w, nullptr, x, out, M, n, 3072, nullptr, block);
        }
    }
}

// ---------------------------------------------------------------------------
// Prefill: each CTA reuses two 16-row X tiles across four 8-channel
// projections. The first CTA straddles the decay/beta boundary. Each
// accumulator follows narrow_mma's eight K slices and ordered FP32 merge.
extern "C" __global__ void gdp_decay_beta_tiled_kernel(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ wd,
    const uint16_t* __restrict__ wb, float* __restrict__ decay,
    float* __restrict__ beta, int M) {
    constexpr int K = 3072;
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    int p = lane % 4, q = lane / 4;
    int row = blockIdx.y * 32, base = blockIdx.x * 4;
    const uint16_t* w[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int y = base + j;
        w[j] = (y < 3 ? wd : wb) + (8 * (y < 3 ? y : y - 3) + q) * K + p * 8;
    }
    float acc[2][4][4] = {};
    #pragma unroll 3
    for (int k = warp * 32; k < K; k += 8 * 32) {
        uint4 v[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = *reinterpret_cast<const uint4*>(w[j] + k);
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            int r = row + 16 * i + q;
            auto a = *reinterpret_cast<const uint4*>(x + min(r, M - 1) * K + p * 8 + k);
            auto b = *reinterpret_cast<const uint4*>(x + min(r + 8, M - 1) * K + p * 8 + k);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                mma_bf16(acc[i][j], a.x, b.x, a.y, b.y, v[j].x, v[j].y);
                mma_bf16(acc[i][j], a.z, b.z, a.w, b.w, v[j].z, v[j].w);
            }
        }
    }
    __shared__ float4 partial[8][8][32];
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            auto c = acc[i][j];
            partial[warp][i * 4 + j][lane] = make_float4(c[0], c[1], c[2], c[3]);
        }
    }
    __syncthreads();
    float4 v = partial[0][warp][lane];
    #pragma unroll
    for (int j = 1; j < 8; ++j) {
        float4 t = partial[j][warp][lane];
        v.x += t.x; v.y += t.y; v.z += t.z; v.w += t.w;
    }
    int r = row + 16 * (warp / 4) + q, y = base + warp % 4;
    int n = y < 3 ? 24 : 72;
    float* out = (y < 3 ? decay : beta) + (y < 3 ? y : y - 3) * 8 + p * 2;
    if (r < M) *reinterpret_cast<float2*>(out + r * n) = make_float2(v.x, v.y);
    if (r + 8 < M) *reinterpret_cast<float2*>(out + (r + 8) * n) = make_float2(v.z, v.w);
}

// ---------------------------------------------------------------------------
// Optional W8A8 prefill. The row-major quantized activations and group scales
// can be reused by multiple projections; the exact BF16 path never calls this.
// ---------------------------------------------------------------------------

// One half-warp per group. K is a multiple of 128; the last warp may have
// just its low half active. BF16 magnitudes sort as unsigned 16-bit integers.
extern "C" __global__ void quantize_bf16_to_int8_g128_kernel(
    const uint16_t* __restrict__ x, int8_t* __restrict__ q, float* __restrict__ scales,
    int M, int K) {
    unsigned t = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned g = t / 16;
    if (g >= M * (unsigned(K) / 128)) return;
    uint4 v = reinterpret_cast<const uint4*>(x)[t];
    unsigned a = __vmaxu2(v.x & 0x7fff7fff, v.y & 0x7fff7fff);
    unsigned b = __vmaxu2(v.z & 0x7fff7fff, v.w & 0x7fff7fff);
    unsigned c = __vmaxu2(a, b);
    unsigned mask = 0xffffu << (t & 16);
    unsigned mx = max(c & 0x7fffu, c >> 16);
    // Two independent 16-lane groups; avoid serializing their REDUX masks.
    #pragma unroll
    for (int i = 8; i; i >>= 1) mx = max(mx, __shfl_xor_sync(mask, mx, i));
    // Refine the product with the exact residual. The divisor is odd,
    // so the exact quotient cannot be a binary halfway case.
    constexpr float r = 1.0f / 127.0f;
    float peak = __uint_as_float(mx << 16);
    float p = __fmul_rn(peak, r);
    // Preserve the original Inf/NaN scale and zero bytes. The residual
    // below would turn an infinite peak into NaN.
    if (mx >= 0x7f80) {
        if ((t & 15) == 0) scales[g] = p;
        reinterpret_cast<uint2*>(q)[t] = make_uint2(0, 0);
        return;
    }
    float s = fmaf(fmaf(-127.0f, p, peak), r, p);
    if ((t & 15) == 0) scales[g] = s;

    // Lift tiny groups by an exact power of two *after* rounding s.
    // The reciprocal and the division residual near a tie stay normal.
    float values[8];
    unpack_bf16(v, values);
    if (s < 0x1p-100f) {
        s = s == 0.0f ? 1.0f : s * 0x1p64f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) values[i] *= 0x1p64f;
    }
    float inv;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(inv) : "f"(s));
    inv = fmaf(fmaf(-s, inv, 1.0f), inv, inv);
    // Even the smallest nonzero BF16 peak gives a scale of at least
    // 516 FP32 subnormal units. Rounding s keeps |a / s| below 127.5.
    int z[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float a = values[i];
        float q0 = a * inv;
        float ratio = fmaf(fmaf(-s, q0, a), inv, q0);
        // At 1.5 * 2^23 the FP32 spacing is one on both sides and the
        // low byte is zero. RN-even addition therefore gives exactly the
        // signed byte needed by PRMT, including negative half-integers.
        z[i] = __float_as_uint(__fadd_rn(0x1.8p23f, ratio));
    }
    uint2 bits;
    bits.x = __byte_perm(__byte_perm(z[0], z[1], 0x40), __byte_perm(z[2], z[3], 0x40), 0x5410);
    bits.y = __byte_perm(__byte_perm(z[4], z[5], 0x40), __byte_perm(z[6], z[7], 0x40), 0x5410);
    reinterpret_cast<uint2*>(q)[t] = bits;
}

__device__ __forceinline__ void mma_s8(int* c, uint4 a, uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void store_pair(float* out, float a, float b) {
    *reinterpret_cast<float2*>(out) = make_float2(a, b);
}

__device__ __forceinline__ uint32_t pack_bf16(float a, float b) {
    uint32_t bits;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(bits) : "f"(b), "f"(a));
    return bits;
}

__device__ __forceinline__ void store_pair(uint16_t* out, float a, float b) {
    *reinterpret_cast<uint32_t*>(out) = pack_bf16(a, b);
}

template <int BN>
struct alignas(16) ImmaTile {
    int8_t x[64][128];
    int8_t w[BN][128];
};

// One warp copies four complete rows. The XOR maps the eight rows of
// each LDSM matrix to distinct 16-byte bank groups.
template <bool Predicated, int Rows, bool StreamWeight = false>
__device__ __forceinline__ void copy_imma(int8_t (&dst)[Rows][128],
                                          const int8_t* src, int K, int g) {
    int p = threadIdx.x % 8 * 16;
    const uint64_t pol = StreamWeight ? sm120_evict_first_policy() : sm120_evict_normal_policy();
    #pragma unroll
    for (int i = 0; i < Rows; i += 16) {
        int r = i + threadIdx.x / 8;
        int8_t* ptr = &dst[r][p ^ ((r & 7) * 16)];
        if constexpr (Predicated) {
            // The short three-stage path drains up to two empty groups.
            unsigned addr = __cvta_generic_to_shared(ptr);
            // The launch guard bounds the tile to INT_MAX bytes. Add
            // the drain distance in unsigned arithmetic before widening.
            unsigned offset = r * (unsigned)K + g * 128 + p;
            uintptr_t input = (uintptr_t)src + offset;
            asm volatile("{ .reg .pred valid; setp.lt.s32 valid, %2, %3; "
                         "@valid cp.async.cg.shared.global.L2::cache_hint.L2::256B [%0], [%1], 16, %4; }"
                         :: "r"(addr), "l"(input), "r"(g), "r"(K / 128), "l"(pol) : "memory");
        } else {
            if constexpr (StreamWeight) {
                copy_async_stream(ptr, src + (size_t)r * K + g * 128 + p, pol);
            } else {
                copy_async_hint(ptr, src + (size_t)r * K + g * 128 + p, pol);
            }
        }
    }
}

template <bool Full, int BN>
__device__ __forceinline__ void stage_imma(ImmaTile<BN>& tile, const int8_t* w,
                                           const int8_t* x, int M, int N, int K, int g) {
    if constexpr (Full && BN == 64) {
        copy_imma<true, 64, false>(tile.x, x, K, g);
        copy_imma<true, BN, true>(tile.w, w, K, g);
    } else if (g < K / 128) {
        if constexpr (Full) {
            copy_imma<false, 64, false>(tile.x, x, K, g);
            copy_imma<false, BN, true>(tile.w, w, K, g);
        } else {
            load_panel<true, 7, 4>(tile.x, x, 0, M, K, g * 128);
            load_panel<true, 7, 4>(tile.w, w, 0, N, K, g * 128);
        }
    }
    commit_stage(); // Even an empty group advances the pipeline.
}

// A warp owns a 32x64 rectangle. STSM writes four 8x8 matrices per
// instruction, swizzled so each row of eight BF16s hits different banks.
// Read the same rectangle back as contiguous 128-bit global stores.
template <bool Relu2>
__device__ __forceinline__ void store_wide_bf16(
    uint16_t (*tmp)[128], const float (&sum)[2][8][4], const float* sw,
    uint16_t* out, int N, int wm, int wn) {
    int lane = threadIdx.x % 32;
    #pragma unroll
    for (int j = 0; j < 8; j += 2) {
        int n = wn + lane % 4 * 2 + j * 8;
        float a0 = sw[n], a1 = sw[n + 1], b0 = sw[n + 8], b1 = sw[n + 9];
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            uint32_t v[4];
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                float lo = sum[i][j + t / 2][2 * (t % 2)] * (t < 2 ? a0 : b0);
                float hi = sum[i][j + t / 2][2 * (t % 2) + 1] * (t < 2 ? a1 : b1);
                v[t] = pack_bf16(lo, hi);
                if constexpr (Relu2) v[t] = activate_pair(v[t]);
            }
            int row = wm + i * 16 + lane % 16;
            int col = wn + (j + lane / 16) * 8;
            unsigned sm = __cvta_generic_to_shared(&tmp[row][col ^ ((row & 7) * 8)]);
            asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};"
                         :: "r"(sm), "r"(v[0]), "r"(v[1]), "r"(v[2]), "r"(v[3]) : "memory");
        }
    }
    __syncwarp();
    #pragma unroll
    for (int i = 0; i < 32; i += 4) {
        int row = wm + i + lane / 8;
        int col = wn + lane % 8 * 8;
        uint4 values = *reinterpret_cast<const uint4*>(&tmp[row][col ^ ((row & 7) * 8)]);
        *reinterpret_cast<uint4*>(out + (size_t)row * N + col) = values;
    }
}

// One CTA owns a complete BF16 row. K is a multiple of 128.
extern "C" __global__ void quantize_bf16_to_int8_row_kernel(
    const uint16_t* x, int8_t* q, float* scales, int K) {
    __shared__ unsigned peaks[8];
    int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    int base = blockIdx.x * (K / 8);
    unsigned mx = 0;
    for (int t = tid; t < K / 8; t += 256) {
        uint4 u = reinterpret_cast<const uint4*>(x)[base + t];
        unsigned a = __vmaxu2(u.x & 0x7fff7fff, u.y & 0x7fff7fff);
        unsigned b = __vmaxu2(u.z & 0x7fff7fff, u.w & 0x7fff7fff);
        unsigned c = __vmaxu2(a, b);
        mx = max(mx, max(c & 0xffffu, c >> 16));
    }
    mx = __reduce_max_sync(0xffffffffu, mx);
    if (!lane) peaks[warp] = mx;
    __syncthreads();
    mx = __reduce_max_sync(0xffffffffu, peaks[lane & 7]);
    float peak = __uint_as_float(mx << 16);
    float inv = __fdividef(127.f, fmaxf(peak, 1.e-20f));
    if (!tid) scales[blockIdx.x] = peak * (1.f / 127.f);
    for (int t = tid; t < K / 8; t += 256) {
        float v[8];
        unpack_bf16(reinterpret_cast<const uint4*>(x)[base + t], v);
        uint32_t u[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) u[i] = __float_as_uint(fmaf(v[i], inv, 0x1.8p23f));
        uint2 out;
        out.x = __byte_perm(__byte_perm(u[0], u[1], 0x40), __byte_perm(u[2], u[3], 0x40), 0x5410);
        out.y = __byte_perm(__byte_perm(u[4], u[5], 0x40), __byte_perm(u[6], u[7], 0x40), 0x5410);
        reinterpret_cast<uint2*>(q)[base + t] = out;
    }
}

struct alignas(16) RowTile {
    int8_t x[128][128], w[128][128];
};

__device__ __forceinline__ void stage_row(RowTile& tile, const int8_t* w, const int8_t* x,
                                          int K, int g) {
    if (g < K / 128) {
        int k = threadIdx.x % 8 * 16;
        #pragma unroll
        for (int i = 0; i < 128; i += 32) {
            int r = i + threadIdx.x / 8, c = k ^ ((r & 7) * 16);
            int off = r * K + g * 128 + k;
            copy_async(&tile.x[r][c], x + off);
            copy_async(&tile.w[r][c], w + off);
        }
    }
    commit_stage();
}

template<bool Relu>
__device__ __forceinline__ void finish_row(
    uint16_t (*tmp)[128], const int (&dot)[2][8][4], const float* sw, const float* sx,
    uint16_t* out, int N, int wm, int wn) {
    float sums[2][8][4];
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            #pragma unroll
            for (int e = 0; e < 4; ++e)
                sums[i][j][e] = float(dot[i][j][e]) * sx[wm + threadIdx.x % 32 / 4 + i * 16 + e / 2 * 8];
        }
    }
    store_wide_bf16<Relu>(tmp, sums, sw, out, N, wm, wn);
}

// 8 warps per CTA, K divisible by 384. Even K=12288 at the
// extrema of the signed byte range fits a signed 32-bit accumulator.
template<bool Relu>
__device__ __forceinline__ void imma_row(const int8_t* w, const float* sw, const int8_t* x,
                                         const float* sx, uint16_t* out, int N, int K, int first = 0) {
    extern __shared__ RowTile tiles[];
    int wm = threadIdx.x / 64 * 32, wn = threadIdx.x / 32 % 2 * 64;
    int m = blockIdx.x * 128, n = blockIdx.y * 128;
    x += m * K;
    w += n * K;
    int dot[2][8][4] = {};
    stage_row(tiles[0], w, x, K, 0);
    stage_row(tiles[1], w, x, K, 1);
    #pragma unroll 1
    for (int g = 0; g < K / 128; g += 3) {
        #pragma unroll
        for (int s = 0; s < 3; ++s) {
            await_stage<3>();
            stage_row(tiles[(s + 2) % 3], w, x, K, g + s + 2);
            #pragma unroll
            for (int k = 0; k < 128; k += 32) {
                uint4 a[2] = {matrix16(tiles[s].x, wm, k), matrix16(tiles[s].x, wm + 16, k)};
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    uint4 b = matrix16<true>(tiles[s].w, wn + 16 * j, k);
                    #pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        mma_s8(dot[i][2*j], a[i], b.x, b.y);
                        mma_s8(dot[i][2*j+1], a[i], b.z, b.w);
                    }
                }
            }
        }
    }
    finish_row<Relu>(reinterpret_cast<uint16_t (*)[128]>(tiles), dot, sw + n, sx + m,
                     out + m * N + (n - first), N, wm, wn);
}

extern "C" __global__ void __launch_bounds__(256) int8_gemm_imma_row_bf16_kernel(
    const int8_t* w, const float* sw, const int8_t* x, const float* sx,
    uint16_t* out, int N, int K) {
    imma_row<false>(w, sw, x, sx, out, N, K);
}

extern "C" __global__ void __launch_bounds__(256) int8_ffn_imma_row_bf16_kernel(
    const int8_t* w, const float* sw, const int8_t* x, const float* sx,
    uint16_t* out, int N, int K) {
    imma_row<true>(w, sw, x, sx, out, N, K);
}

// Four warps in a 2x2 grid. Each warp owns 32 rows and 32 or 64 columns.
// The wide grid advances M first to reuse weights across neighboring CTAs.
template <bool Full, bool Relu2 = false, int BN, int Stages, class Out>
__device__ __forceinline__ void imma_tiles(ImmaTile<BN> (&tiles)[Stages],
    const int8_t* __restrict__ w, const float* __restrict__ sw,
    const int8_t* __restrict__ x, const float* __restrict__ sx,
    Out* __restrict__ out, int M, int N, int K, int first = 0) {
    constexpr int WN = BN / 2;
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    int m0 = (BN == 128 ? blockIdx.x : blockIdx.y) * 64;
    int n0 = (BN == 128 ? blockIdx.y : blockIdx.x) * BN;
    x += (size_t)m0 * K;
    w += (size_t)n0 * K;
    int wm = warp / 2 * 32, wn = warp % 2 * WN;
    int groups = K / 128;
    sx += (size_t)m0 * groups;
    float sum[2][WN / 8][4] = {};
    #pragma unroll
    for (int i = 0; i < Stages - 1; ++i)
        stage_imma<Full>(tiles[i], w, x, M - m0, N - n0, K, i);

    // Complete rotations have constant shared addresses and no remainder
    // loop. Only the general path needs bounds checks on the last rotation.
    #pragma unroll 1
    for (int start = 0; start < groups; start += Stages) {
        constexpr bool WideBF16 = Full && BN == 128 && sizeof(Out) == 2;
        // A wide rotation consumes two adjacent scales per row.
        float2 pair[4];
        if constexpr (WideBF16) {
            static_assert(Stages == 2);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int row = wm + lane / 4 + 8 * i;
                pair[i] = *reinterpret_cast<const float2*>(sx + row * groups + start);
            }
        }
        #pragma unroll
        for (int s = 0; s < Stages; ++s) {
            int g = start + s;
            if (!Full && g >= groups) break;
            float scale[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                if constexpr (WideBF16) {
                    scale[i] = s ? pair[i].y : pair[i].x;
                } else {
                    int row = wm + lane / 4 + 8 * i;
                    if (!Full) row = min(row, M - m0 - 1);
                    scale[i] = sx[row * groups + g];
                }
            }
            await_stage<Stages>();
            stage_imma<Full>(tiles[(s + Stages - 1) % Stages], w, x,
                             M - m0, N - n0, K, g + Stages - 1);

            // Keep two activation fragments and stream one weight
            // fragment at a time. Four k32 steps make one exact INT32 dot.
            int dot[2][WN / 8][4] = {};
            #pragma unroll
            for (int k = 0; k < 128; k += 32) {
                uint4 a[2];
                #pragma unroll
                for (int i = 0; i < 2; ++i)
                    a[i] = matrix16(tiles[s].x, wm + 16 * i, k);
                #pragma unroll
                for (int j = 0; j < WN / 16; ++j) {
                    uint4 b = matrix16<true>(tiles[s].w, wn + 16 * j, k);
                    #pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        mma_s8(dot[i][2 * j], a[i], b.x, b.y);
                        mma_s8(dot[i][2 * j + 1], a[i], b.z, b.w);
                        // Retire each finished pair while other fragments
                        // still execute IMMA. Do not change the order over g.
                        if (WideBF16 && k == 96) {
                            #pragma unroll
                            for (int e = 0; e < 8; ++e) {
                                float& dst = sum[i][2 * j + e / 4][e % 4];
                                int v = dot[i][2 * j + e / 4][e % 4];
                                dst = fmaf(float(v), scale[2 * i + e % 4 / 2], dst);
                            }
                        }
                    }
                }
            }
            if constexpr (!WideBF16) {
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    #pragma unroll
                    for (int j = 0; j < WN / 8; ++j) {
                        #pragma unroll
                        for (int d = 0; d < 4; ++d)
                            sum[i][j][d] = fmaf(float(dot[i][j][d]), scale[2 * i + d / 2], sum[i][j][d]);
                    }
                }
            }
        }
    }
    if constexpr (Full && BN == 128 && sizeof(Out) == 2) {
        // K is a multiple of 256. The last await synchronized all reads
        // of stage zero and its final refill was empty. Each warp now
        // reuses its own disjoint region, so only a warp fence is needed.
        static_assert(Stages == 2);
        if (Relu2 || ((uintptr_t)out & 15) == 0) {
            store_wide_bf16<Relu2>(reinterpret_cast<uint16_t (*)[128]>(tiles), sum, sw + n0,
                            out + (size_t)m0 * N + (n0 - first), N, wm, wn);
            return;
        }
    }
    // The fused entry point only accepts complete, aligned wide tiles.
    static_assert(!Relu2 || (Full && BN == 128 && sizeof(Out) == 2));
    if constexpr (!Relu2) {
        #pragma unroll
        for (int j = 0; j < WN / 8; ++j) {
            int n = n0 + wn + lane % 4 * 2 + j * 8;
            if (!Full && n >= N) continue;
            float s0 = sw[n], s1 = sw[Full ? n + 1 : min(n + 1, N - 1)];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int m = m0 + wm + lane / 4 + i * 8;
                if (!Full && m >= M) continue;
                float a = sum[i / 2][j][i % 2 * 2] * s0;
                float b = sum[i / 2][j][i % 2 * 2 + 1] * s1;
                Out* p = out + (size_t)m * N + (n - first);
                if (Full || N % 2 == 0) store_pair(p, a, b);
                else {
                    store_output(p, a);
                    if (n + 1 < N) store_output(p + 1, b);
                }
            }
        }
    }
}

template <class Out>
__device__ __forceinline__ void imma_g128(const int8_t* w, const float* sw, const int8_t* x,
                                         const float* sx, Out* out, int M, int N, int K) {
    __shared__ ImmaTile<64> tiles[3];
    if (M % 64 == 0 && N % 64 == 0 && K % 384 == 0 && K <= INT_MAX / 64)
        imma_tiles<true>(tiles, w, sw, x, sx, out, M, N, K);
    else
        imma_tiles<false>(tiles, w, sw, x, sx, out, M, N, K);
}

extern "C" __global__ void __launch_bounds__(128)
int8_gemm_imma_g128_bf16_kernel(const int8_t* w, const float* sw, const int8_t* x,
                                const float* sx, uint16_t* out, int M, int N, int K) {
    imma_g128(w, sw, x, sx, out, M, N, K);
}

extern "C" __global__ void __launch_bounds__(128)
int8_gemm_imma_g128_f32_kernel(const int8_t* w, const float* sw, const int8_t* x,
                               const float* sx, float* out, int M, int N, int K) {
    imma_g128(w, sw, x, sx, out, M, N, K);
}

extern "C" __global__ void __launch_bounds__(128)
int8_gemm_imma_g128_bf16_wide_kernel(const int8_t* w, const float* sw, const int8_t* x,
                                     const float* sx, uint16_t* out, int M, int N, int K) {
    __shared__ ImmaTile<128> tiles[2];
    imma_tiles<true>(tiles, w, sw, x, sx, out, M, N, K);
}

extern "C" __global__ void __launch_bounds__(128)
int8_ffn_imma_bf16_kernel(const int8_t* w, const float* sw, const int8_t* x,
                          const float* sx, uint16_t* out, int M, int N, int K) {
    __shared__ ImmaTile<128> tiles[2];
    imma_tiles<true, true>(tiles, w, sw, x, sx, out, M, N, K);
}

extern "C" __global__ void __launch_bounds__(128)
int8_gemm_imma_g128_f32_wide_kernel(const int8_t* w, const float* sw, const int8_t* x,
                                    const float* sx, float* out, int M, int N, int K) {
    __shared__ ImmaTile<128> tiles[2];
    imma_tiles<true>(tiles, w, sw, x, sx, out, M, N, K);
}

// A complete N tile belongs to exactly one output matrix. Keep the three
// existing row-major strides; no transpose or contiguous output is needed.
struct QkvTile {
    uint16_t* dst;
    int columns, first;
};

__device__ __forceinline__ QkvTile qkv_tile(uint16_t* q, uint16_t* k, uint16_t* v,
                                             int nq, int nk, int nv) {
    int col = blockIdx.y * 128;
    if (col < nq) return {q, nq, 0};
    if (col < nq + nk) return {k, nk, nq};
    return {v, nv, nq + nk};
}

extern "C" __global__ void __launch_bounds__(128) int8_gemm_imma_g128_qkv_kernel(
    const int8_t* w, const float* sw, const int8_t* x, const float* sx,
    uint16_t* q, uint16_t* k, uint16_t* v, int nq, int nk, int nv) {
    QkvTile tile = qkv_tile(q, k, v, nq, nk, nv);
    __shared__ ImmaTile<128> tiles[2];
    imma_tiles<true>(tiles, w, sw, x, sx, tile.dst, gridDim.x * 64, tile.columns, 3072, tile.first);
}

extern "C" __global__ void __launch_bounds__(256) int8_gemm_imma_row_qkv_kernel(
    const int8_t* w, const float* sw, const int8_t* x, const float* sx,
    uint16_t* q, uint16_t* k, uint16_t* v, int nq, int nk, int nv) {
    QkvTile tile = qkv_tile(q, k, v, nq, nk, nv);
    imma_row<false>(w, sw, x, sx, tile.dst, tile.columns, 3072, tile.first);
}

// TMA loads two 128 x 64 byte panels into each stage. Alignment keeps the
// swizzle phase at zero for all six panels. The 48 KiB ring fits twice per SM.
struct RowStage {
    int8_t x[128][64], w[128][64];
};

__device__ __forceinline__ void load_row_stage(
    RowStage& stage, uint64_t* ready, const CUtensorMap* w, const CUtensorMap* x,
    int m, int n, int k) {
    unsigned bar = __cvta_generic_to_shared(ready);
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                 :: "r"(bar), "r"(unsigned(sizeof(RowStage))) : "memory");
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes "
                 "[%0], [%1, {%2, %3}], [%4];"
                 :: "r"(unsigned(__cvta_generic_to_shared(stage.x))), "l"(x),
                    "r"(k), "r"(m), "r"(bar) : "memory");
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes "
                 "[%0], [%1, {%2, %3}], [%4];"
                 :: "r"(unsigned(__cvta_generic_to_shared(stage.w))), "l"(w),
                    "r"(k), "r"(n), "r"(bar) : "memory");
}

// Same signed dot products and rounding points as imma_row. The caller
// supplies complete 128 x 128 tiles with K divisible by 384.
template<bool Relu>
__device__ __forceinline__ void imma_row_tma(
    const CUtensorMap* w, const float* sw, const CUtensorMap* x, const float* sx,
    uint16_t* out, int N, int K, int first = 0) {
    // Keep ready[] inside dynamic SMEM so static SMEM stays 0 (1024B driver pad)
    // and 2 CTAs/SM fit inside SM120's 101,376 B usable SMEM/SM (2 * 50,304 = 100,608 B)!
    extern __shared__ __align__(1024) uint8_t raw_smem[];
    RowStage* stages = reinterpret_cast<RowStage*>(raw_smem);
    uint64_t* ready = reinterpret_cast<uint64_t*>(raw_smem + 3 * sizeof(RowStage));
    int wm = threadIdx.x / 64 * 32, wn = threadIdx.x / 32 % 2 * 64;
    int m = blockIdx.x * 128, n = blockIdx.y * 128;
    unsigned producer = 0;
    if (threadIdx.x < 32) {
        asm volatile("{ .reg .pred p; elect.sync _|p, 0xffffffff; selp.b32 %0, 1, 0, p; }"
                     : "=r"(producer));
    }
    if (producer) {
        #pragma unroll
        for (int s = 0; s < 3; ++s) {
            unsigned bar = __cvta_generic_to_shared(&ready[s]);
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(bar) : "memory");
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    __syncthreads();
    if (producer) {
        #pragma unroll
        for (int s = 0; s < 3; ++s)
            load_row_stage(stages[s], &ready[s], w, x, m, n, s * 64);
    }
    int dot[2][8][4] = {};
    unsigned phase = 0;
    #pragma unroll 1
    for (int base = 0; base < K; base += 3 * 64) {
        #pragma unroll
        for (int s = 0; s < 3; ++s) {
            unsigned bar = __cvta_generic_to_shared(&ready[s]);
            asm volatile("{ .reg .pred p; wait_%=: "
                         "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;"
                         " @!p bra wait_%=; }" :: "r"(bar), "r"(phase) : "memory");
            #pragma unroll
            for (int k = 0; k < 64; k += 32) {
                uint4 a[2] = {matrix16<false, true>(stages[s].x, wm, k),
                              matrix16<false, true>(stages[s].x, wm + 16, k)};
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    uint4 b = matrix16<true, true>(stages[s].w, wn + 16 * j, k);
                    #pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        mma_s8(dot[i][2*j], a[i], b.x, b.y);
                        mma_s8(dot[i][2*j+1], a[i], b.z, b.w);
                    }
                }
            }
            // Drain generic reads in every warp before the producer may
            // overwrite this stage through the async proxy.
            asm volatile("fence.proxy.async::generic.release.sync_restrict::shared::cluster::read.cluster;"
                         ::: "memory");
            __syncthreads();
            int next = base + (s + 3) * 64;
            if (producer && next < K)
                load_row_stage(stages[s], &ready[s], w, x, m, n, next);
        }
        phase ^= 1;
    }
    finish_row<Relu>(reinterpret_cast<uint16_t (*)[128]>(stages), dot, sw + n, sx + m,
                     out + m * N + (n - first), N, wm, wn);
}

extern "C" __global__ void __launch_bounds__(256, 2) int8_gemm_imma_row_qkv_tma_kernel(
    const __grid_constant__ CUtensorMap w, const float* sw,
    const __grid_constant__ CUtensorMap x, const float* sx,
    uint16_t* q, uint16_t* k, uint16_t* v, int nq, int nk, int nv) {
    QkvTile tile = qkv_tile(q, k, v, nq, nk, nv);
    imma_row_tma<false>(&w, sw, &x, sx, tile.dst, tile.columns, 3072, tile.first);
}

extern "C" __global__ void __launch_bounds__(256, 2) int8_gemm_imma_row_bf16_tma_kernel(
    const __grid_constant__ CUtensorMap w, const float* sw,
    const __grid_constant__ CUtensorMap x, const float* sx, uint16_t* out, int N, int K) {
    imma_row_tma<false>(&w, sw, &x, sx, out, N, K);
}

extern "C" __global__ void __launch_bounds__(256, 2) int8_ffn_imma_row_bf16_tma_kernel(
    const __grid_constant__ CUtensorMap w, const float* sw,
    const __grid_constant__ CUtensorMap x, const float* sx, uint16_t* out, int N, int K) {
    imma_row_tma<true>(&w, sw, &x, sx, out, N, K);
}

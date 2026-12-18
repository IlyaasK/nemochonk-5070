// Symmetric per-row INT8 linear (GEMV + tiled GEMM) and BF16 linear (GEMV + tiled GEMM).
#include "common.cuh"

// One warp per output channel. The caller always launches eight warps per CTA.
// Specialize the token count so neither the partial sums nor the vector loads
// need local memory. The same weight vector feeds all active tokens.
__device__ __forceinline__ void store_output(float* out, float v) {
    *out = v;
}

__device__ __forceinline__ void store_output(uint16_t* out, float v) {
    *out = f32_to_bf16_bits_dev(v);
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

__device__ __forceinline__ void unpack_int8(uint32_t bytes, float* dst) {
    // Flipping each sign bit gives w+128. The FP32 spacing at 2^23 is
    // exactly one, so inserting that byte and removing both biases is exact.
    bytes ^= 0x80808080u;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint32_t bits = __byte_perm(bytes, 0x4b000000u, 0x7650 + j);
        dst[j] = __uint_as_float(bits) - 8388736.0f;
    }
}

template <int ROWS, class W, class Out>
__device__ __forceinline__ void gemv_rows(const W* __restrict__ w,
                                          const float* __restrict__ scales,
                                          const uint16_t* __restrict__ x,
                                          Out* __restrict__ out, int M, int N, int K) {
    constexpr int width = 16 / sizeof(W);
    int lane = threadIdx.x & 31;
    int n = blockIdx.x * 8 + threadIdx.x / 32;
    if (n >= N) return;
    const W* weights = w + (size_t)n * K;
    float acc[ROWS] = {};
    const bool aligned = (((uintptr_t)weights | (uintptr_t)x | (K * sizeof(*x))) & 15) == 0;
    const int end = aligned ? K / width * width : 0;
    for (int k = lane * width; k < end; k += 32 * width) {
        uint4 v = *reinterpret_cast<const uint4*>(weights + k);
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
                const uint16_t* p = x + (size_t)m * K + k + h * 8;
                float xf[8];
                unpack_bf16(*reinterpret_cast<const uint4*>(p), xf);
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
    float scale = sizeof(W) == 1 ? scales[n] : 1.0f;
    #pragma unroll
    for (int m = 0; m < ROWS; ++m) {
        if (ROWS == 8 && m >= M) continue;
        float v = warp_sum(acc[m]);
        if (lane == 0) store_output(out + (size_t)m * N + n, v * scale);
    }
}

template <class W, class Out>
__device__ __forceinline__ void gemv(const W* w, const float* scales, const uint16_t* x,
                                     Out* out, int M, int N, int K) {
    switch (M) {
        case 1: return gemv_rows<1>(w, scales, x, out, M, N, K);
        case 2: return gemv_rows<2>(w, scales, x, out, M, N, K);
        case 3: return gemv_rows<3>(w, scales, x, out, M, N, K);
        case 4: return gemv_rows<4>(w, scales, x, out, M, N, K);
        default: return gemv_rows<8>(w, scales, x, out, M, N, K);
    }
}

// Limit register use to allow four 256-thread CTAs per SM.
extern "C" __global__ void __launch_bounds__(256, 4)
int8_gemv_bf16_kernel(const int8_t* w, const float* scales, const uint16_t* x,
                      uint16_t* out, int M, int N, int K) {
    gemv(w, scales, x, out, M, N, K);
}

extern "C" __global__ void __launch_bounds__(256, 4)
int8_gemv_f32_kernel(const int8_t* w, const float* scales, const uint16_t* x,
                     float* out, int M, int N, int K) {
    gemv(w, scales, x, out, M, N, K);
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
// INT8 GEMM. Eight warps per CTA with FP32 accumulation.
// ---------------------------------------------------------------------------

// For a two's complement byte b, the desired integer is (b & 127) - (b & 128).
// BF16 bits 0x4300 | (b & 127) encode 128 + (b & 127), with unit spacing.
// Bits 0x4300 | (b & 128) encode either 128 or 256. Their difference is an
// exactly representable integer in [-128,127], including for b = 0x80.
template <int OFFSET>
__device__ __forceinline__ uint32_t int8_pair(uint32_t bytes) {
    uint32_t pair = __byte_perm(bytes, 0x43434343u, 0x4140 + OFFSET * 0x101);
    uint32_t a = pair & 0xff7fff7fu;
    uint32_t b = pair & 0xff80ff80u;
    uint32_t result;
    asm("sub.rn.bf16x2 %0, %1, %2;" : "=r"(result) : "r"(a), "r"(b));
    return result;
}

__device__ __forceinline__ void mma_bf16(float* c, uint32_t a0, uint32_t a1,
                                         uint32_t a2, uint32_t a3,
                                         uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

struct alignas(16) DenseTile {
    uint16_t x[64][64];
    int8_t w[64][64];
};

// Skew 16-element chunks so each shared load visits all 32 banks.
// The 128-byte transactions cover four BF16 rows or eight INT8 rows.
__device__ __forceinline__ int x_col(int r, int k) { return k ^ ((r & 3) << 4); }
__device__ __forceinline__ int w_col(int r, int k) {
    return k ^ ((r & 2) << 4) ^ ((r & 4) << 2);
}

__device__ __forceinline__ void copy_async(void* dst, const void* src) {
    uint32_t addr = __cvta_generic_to_shared(dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                 :: "r"(addr), "l"(src) : "memory");
}

// Hoist row clamping and address calculations out of the main loop.
struct TileSource {
    const int8_t* w;
    const uint16_t* x0;
    const uint16_t* x1;
};

template<bool Aligned>
__device__ __forceinline__ void stage_tile(DenseTile& tile, TileSource src, int K, int k0) {
    int tid = threadIdx.x;
    int n = tid / 4, wk = (tid & 3) * 16;
    int m = tid / 8, xk = (tid & 7) * 8;
    if constexpr (Aligned) {
        copy_async(&tile.w[n][w_col(n, wk)], src.w + k0 + wk);
        copy_async(&tile.x[m][x_col(m, xk)], src.x0 + k0 + xk);
        copy_async(&tile.x[m + 32][x_col(m, xk)], src.x1 + k0 + xk);
    } else {
        // Match the async mapping, zero-padding the final K tile.
        #pragma unroll 1
        for (int k = wk; k < wk + 16; ++k)
            tile.w[n][w_col(n, k)] = k0 + k < K ? src.w[k0 + k] : 0;
        #pragma unroll 1
        for (int k = xk; k < xk + 8; ++k) {
            tile.x[m][x_col(m, k)] = k0 + k < K ? src.x0[k0 + k] : 0;
            tile.x[m + 32][x_col(m, k)] = k0 + k < K ? src.x1[k0 + k] : 0;
        }
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}

template <class Out, bool Aligned>
__device__ __forceinline__ void int8_gemm_impl(DenseTile* tiles,
                                               const int8_t* __restrict__ w,
                                               const float* __restrict__ scales,
                                               const uint16_t* __restrict__ x,
                                               Out* __restrict__ out,
                                               int M, int N, int K) {
    // Adjacent M tiles share W in L2. Also accept legacy 32x32 grids.
    int index = blockIdx.y * gridDim.x + blockIdx.x;
    int mt = (M + 63) / 64;
    if (index >= mt * ((N + 63) / 64)) return;
    int m0 = index % mt * 64, n0 = index / mt * 64;
    int warp = threadIdx.x / 32, lane = threadIdx.x & 31;
    int wm = (warp / 4) * 32, wn = (warp % 4) * 16;
    int group = lane / 4, pair = lane & 3;
    float acc[4][4] = {};
    int tx = threadIdx.x / 8, tw = threadIdx.x / 4;
    TileSource src = {
        w + (size_t)min(n0 + tw, N - 1) * K,
        x + (size_t)min(m0 + tx, M - 1) * K,
        x + (size_t)min(m0 + tx + 32, M - 1) * K
    };
    if (K > 0) stage_tile<Aligned>(tiles[0], src, K, 0);
    #pragma unroll (Aligned ? 2 : 1)
    for (int k0 = 0; k0 < K; k0 += 64) {
        int stage = (k0 / 64) & 1;
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        if (k0 + 64 < K)
            stage_tile<Aligned>(tiles[stage ^ 1], src, K, k0 + 64);

        // Use W as the m16 operand and X as n8. Each ldmatrix covers 16
        // outputs x 32 bytes. Within each row lane t takes bytes 4t..4t+3,
        // exactly the two BF16 pairs needed for one K=16 step.
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            int row = wn + (lane & 15);
            int k = h * 32 + (lane / 16) * 16;
            uint32_t addr = __cvta_generic_to_shared(&tiles[stage].w[row][w_col(row, k)]);
            uint32_t b[4];
            asm("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3])
                : "r"(addr) : "memory");
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                uint32_t a0 = int8_pair<0>(b[2 * j]), a1 = int8_pair<0>(b[2 * j + 1]);
                uint32_t a2 = int8_pair<2>(b[2 * j]), a3 = int8_pair<2>(b[2 * j + 1]);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    int m = wm + group + i * 8;
                    int p = x_col(m, h * 32 + j * 16 + pair * 4);
                    uint2 v = *reinterpret_cast<const uint2*>(&tiles[stage].x[m][p]);
                    mma_bf16(acc[i], a0, a1, a2, a3, v.x, v.y);
                }
            }
        }
    }

    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        int n = n0 + wn + group + j * 8;
        if (n >= N) continue;
        float scale = scales[n];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            #pragma unroll
            for (int d = 0; d < 2; ++d) {
                int m = m0 + wm + i * 8 + pair * 2 + d;
                if (m < M)
                    store_output(out + (size_t)m * N + n, acc[i][2 * j + d] * scale);
            }
        }
    }
}

template <class Out>
__device__ __forceinline__ void int8_gemm_dispatch(const int8_t* w, const float* scales,
                                                   const uint16_t* x, Out* out,
                                                   int M, int N, int K) {
    __shared__ DenseTile tiles[2];
    bool aligned = (((uintptr_t)w | (uintptr_t)x) & 15) == 0;
    if (aligned && K == 3072)
        int8_gemm_impl<Out, true>(tiles, w, scales, x, out, M, N, 3072);
    else if (aligned && (K & 63) == 0)
        int8_gemm_impl<Out, true>(tiles, w, scales, x, out, M, N, K);
    else
        int8_gemm_impl<Out, false>(tiles, w, scales, x, out, M, N, K);
}

extern "C" __global__ void __launch_bounds__(256, 3)
int8_gemm_bf16_kernel(const int8_t* w, const float* scales, const uint16_t* x,
                      uint16_t* out, int M, int N, int K) {
    int8_gemm_dispatch(w, scales, x, out, M, N, K);
}

extern "C" __global__ void int8_gemm_f32_kernel(const int8_t* w, const float* scales,
                                                const uint16_t* x, float* out,
                                                int M, int N, int K) {
    int8_gemm_dispatch(w, scales, x, out, M, N, K);
}

// ---------------------------------------------------------------------------
// BF16 tiled GEMM: BM=32 x BN=32, BK=64, shared BF16 tiles.
// ---------------------------------------------------------------------------

template <bool OUT_F32>
__device__ __forceinline__ void bf16_gemm_impl(const uint16_t* __restrict__ w,
                                               const uint16_t* __restrict__ x,
                                               void* __restrict__ out,
                                               int M, int N, int K) {
    constexpr int BM = 32, BN = 32, BK = 64;
    __shared__ uint16_t xs[BM][BK + 1];
    __shared__ uint16_t ws[BN][BK + 1];

    int tid = threadIdx.x;
    int ty = tid >> 3;
    int cg = tid & 7;
    int m0 = blockIdx.y * BM;
    int n0 = blockIdx.x * BN;
    int row = m0 + ty;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    for (int k0 = 0; k0 < K; k0 += BK) {
        for (int idx = tid; idx < BM * BK; idx += 256) {
            int r = idx / BK;
            int k = idx - r * BK;
            int gm = m0 + r;
            int gk = k0 + k;
            xs[r][k] = (gm < M && gk < K) ? x[(size_t)gm * K + gk] : (uint16_t)0;
        }
        for (int idx = tid; idx < BN * BK; idx += 256) {
            int c = idx / BK;
            int k = idx - c * BK;
            int gn = n0 + c;
            int gk = k0 + k;
            ws[c][k] = (gn < N && gk < K) ? w[(size_t)gn * K + gk] : (uint16_t)0;
        }
        __syncthreads();

        int col_base = cg * 4;
        for (int k = 0; k < BK; ++k) {
            float xv = bf16_to_f32_dev(xs[ty][k]);
            acc0 = fmaf(bf16_to_f32_dev(ws[col_base + 0][k]), xv, acc0);
            acc1 = fmaf(bf16_to_f32_dev(ws[col_base + 1][k]), xv, acc1);
            acc2 = fmaf(bf16_to_f32_dev(ws[col_base + 2][k]), xv, acc2);
            acc3 = fmaf(bf16_to_f32_dev(ws[col_base + 3][k]), xv, acc3);
        }
        __syncthreads();
    }

    if (row < M) {
        int c0 = n0 + cg * 4;
        float vals[4] = {acc0, acc1, acc2, acc3};
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            int col = c0 + q;
            if (col < N) {
                if (OUT_F32) {
                    ((float*)out)[(size_t)row * N + col] = vals[q];
                } else {
                    ((uint16_t*)out)[(size_t)row * N + col] = f32_to_bf16_bits_dev(vals[q]);
                }
            }
        }
    }
}

extern "C" __global__ void bf16_gemm_bf16_kernel(const uint16_t* w, const uint16_t* x,
                                                 uint16_t* out, int M, int N, int K) {
    bf16_gemm_impl<false>(w, x, out, M, N, K);
}

extern "C" __global__ void bf16_gemm_f32_kernel(const uint16_t* w, const uint16_t* x,
                                                float* out, int M, int N, int K) {
    bf16_gemm_impl<true>(w, x, out, M, N, K);
}

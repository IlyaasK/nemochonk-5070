// Symmetric per-row INT8 linear (GEMV + tiled GEMM) and BF16 linear (GEMV + tiled GEMM).
#include "common.cuh"

// ---------------------------------------------------------------------------
// INT8 GEMV (M = 1..8): one warp per output row, int4 (16B) weight loads.
// ---------------------------------------------------------------------------

template <bool OUT_F32>
__device__ __forceinline__ void int8_gemv_impl(const int8_t* __restrict__ w,
                                               const float* __restrict__ scales,
                                               const uint16_t* __restrict__ x,
                                               void* __restrict__ out,
                                               int M, int N, int K) {
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp >= N) return;
    int o = warp;
    const int8_t* wrow = w + (size_t)o * K;
    float acc[8];
    for (int m = 0; m < M; ++m) acc[m] = 0.0f;

    for (int base = 0; base < K; base += 512) {
        int k0 = base + lane * 16;
        if (k0 + 16 <= K) {
            bool aligned = (((uintptr_t)(wrow + k0)) & 15u) == 0u;
            if (aligned) {
                int4 wv = *reinterpret_cast<const int4*>(wrow + k0);
                const int8_t* wb = reinterpret_cast<const int8_t*>(&wv);
                for (int m = 0; m < M; ++m) {
                    const uint16_t* xp = x + (size_t)m * K + k0;
                    float s = 0.0f;
                    #pragma unroll
                    for (int j = 0; j < 16; ++j) {
                        s = fmaf((float)wb[j], bf16_to_f32_dev(xp[j]), s);
                    }
                    acc[m] += s;
                }
            } else {
                for (int m = 0; m < M; ++m) {
                    const uint16_t* xp = x + (size_t)m * K + k0;
                    float s = 0.0f;
                    for (int j = 0; j < 16; ++j) {
                        s = fmaf((float)wrow[k0 + j], bf16_to_f32_dev(xp[j]), s);
                    }
                    acc[m] += s;
                }
            }
        } else if (k0 < K) {
            for (int m = 0; m < M; ++m) {
                const uint16_t* xp = x + (size_t)m * K + k0;
                float s = 0.0f;
                for (int j = 0; j < K - k0; ++j) {
                    s = fmaf((float)wrow[k0 + j], bf16_to_f32_dev(xp[j]), s);
                }
                acc[m] += s;
            }
        }
    }

    float scale = scales[o];
    for (int m = 0; m < M; ++m) {
        float v = warp_sum(acc[m]);
        if (lane == 0) {
            float y = v * scale;
            if (OUT_F32) {
                ((float*)out)[(size_t)m * N + o] = y;
            } else {
                ((uint16_t*)out)[(size_t)m * N + o] = f32_to_bf16_bits_dev(y);
            }
        }
    }
}

extern "C" __global__ void int8_gemv_bf16_kernel(const int8_t* w, const float* scales,
                                                 const uint16_t* x, uint16_t* out,
                                                 int M, int N, int K) {
    int8_gemv_impl<false>(w, scales, x, out, M, N, K);
}

extern "C" __global__ void int8_gemv_f32_kernel(const int8_t* w, const float* scales,
                                                const uint16_t* x, float* out,
                                                int M, int N, int K) {
    int8_gemv_impl<true>(w, scales, x, out, M, N, K);
}

// ---------------------------------------------------------------------------
// INT8 tiled GEMM: BM=32 tokens x BN=32 outputs, BK=64.
// Block 256 threads; thread tid = row (tid/8) x 4 columns (tid%8).
// Shared xs[32][65] float, ws[32][65] int8.
// ---------------------------------------------------------------------------

template <bool OUT_F32>
__device__ __forceinline__ void int8_gemm_impl(const int8_t* __restrict__ w,
                                               const float* __restrict__ scales,
                                               const uint16_t* __restrict__ x,
                                               void* __restrict__ out,
                                               int M, int N, int K) {
    constexpr int BM = 32, BN = 32, BK = 64;
    __shared__ float xs[BM][BK + 1];
    __shared__ int8_t ws[BN][BK + 1];
    __shared__ float ss[BN];

    int tid = threadIdx.x;
    int ty = tid >> 3;         // 0..31 token row
    int cg = tid & 7;          // column group 0..7 -> 4 cols each
    int m0 = blockIdx.y * BM;
    int n0 = blockIdx.x * BN;
    int row = m0 + ty;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    for (int k0 = 0; k0 < K; k0 += BK) {
        // Load activation tile: xs[r][k] = bf16_to_f32(x[m0+r, k0+k]) or 0.
        for (int idx = tid; idx < BM * BK; idx += 256) {
            int r = idx / BK;
            int k = idx - r * BK;
            int gm = m0 + r;
            int gk = k0 + k;
            float v = 0.0f;
            if (gm < M && gk < K) {
                v = bf16_to_f32_dev(x[(size_t)gm * K + gk]);
            }
            xs[r][k] = v;
        }
        // Load weight tile: ws[c][k] = w[n0+c, k0+k] or 0.
        for (int idx = tid; idx < BN * BK; idx += 256) {
            int c = idx / BK;
            int k = idx - c * BK;
            int gn = n0 + c;
            int gk = k0 + k;
            ws[c][k] = (gn < N && gk < K) ? w[(size_t)gn * K + gk] : (int8_t)0;
        }
        if (tid < BN) {
            int gn = n0 + tid;
            ss[tid] = (gn < N) ? scales[gn] : 0.0f;
        }
        __syncthreads();

        int col_base = cg * 4;
        for (int k = 0; k < BK; ++k) {
            float xv = xs[ty][k];
            acc0 = fmaf((float)ws[col_base + 0][k], xv, acc0);
            acc1 = fmaf((float)ws[col_base + 1][k], xv, acc1);
            acc2 = fmaf((float)ws[col_base + 2][k], xv, acc2);
            acc3 = fmaf((float)ws[col_base + 3][k], xv, acc3);
        }
        __syncthreads();
    }

    if (row < M) {
        int c0 = n0 + cg * 4;
        float vals[4] = {acc0 * ss[cg * 4 + 0], acc1 * ss[cg * 4 + 1],
                         acc2 * ss[cg * 4 + 2], acc3 * ss[cg * 4 + 3]};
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

extern "C" __global__ void int8_gemm_bf16_kernel(const int8_t* w, const float* scales,
                                                 const uint16_t* x, uint16_t* out,
                                                 int M, int N, int K) {
    int8_gemm_impl<false>(w, scales, x, out, M, N, K);
}

extern "C" __global__ void int8_gemm_f32_kernel(const int8_t* w, const float* scales,
                                                const uint16_t* x, float* out,
                                                int M, int N, int K) {
    int8_gemm_impl<true>(w, scales, x, out, M, N, K);
}

// ---------------------------------------------------------------------------
// BF16 GEMV (M <= 8): one warp per output row, 8 BF16 per 16B load.
// ---------------------------------------------------------------------------

template <bool OUT_F32>
__device__ __forceinline__ void bf16_gemv_impl(const uint16_t* __restrict__ w,
                                               const uint16_t* __restrict__ x,
                                               void* __restrict__ out,
                                               int M, int N, int K) {
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp >= N) return;
    int o = warp;
    const uint16_t* wrow = w + (size_t)o * K;
    float acc[8];
    for (int m = 0; m < M; ++m) acc[m] = 0.0f;

    for (int base = 0; base < K; base += 256) {
        int k0 = base + lane * 8;
        if (k0 + 8 <= K) {
            bool walign = (((uintptr_t)(wrow + k0)) & 15u) == 0u;
            for (int m = 0; m < M; ++m) {
                const uint16_t* xp = x + (size_t)m * K + k0;
                bool xalign = (((uintptr_t)xp) & 15u) == 0u;
                if (walign && xalign) {
                    uint4 wv = *reinterpret_cast<const uint4*>(wrow + k0);
                    const uint16_t* wb = reinterpret_cast<const uint16_t*>(&wv);
                    uint4 xv4 = *reinterpret_cast<const uint4*>(xp);
                    const uint16_t* xb = reinterpret_cast<const uint16_t*>(&xv4);
                    float s = 0.0f;
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        s = fmaf(bf16_to_f32_dev(wb[j]), bf16_to_f32_dev(xb[j]), s);
                    }
                    acc[m] += s;
                } else {
                    float s = 0.0f;
                    for (int j = 0; j < 8; ++j) {
                        s = fmaf(bf16_to_f32_dev(wrow[k0 + j]), bf16_to_f32_dev(xp[j]), s);
                    }
                    acc[m] += s;
                }
            }
        } else if (k0 < K) {
            for (int m = 0; m < M; ++m) {
                const uint16_t* xp = x + (size_t)m * K + k0;
                float s = 0.0f;
                for (int j = 0; j < K - k0; ++j) {
                    s = fmaf(bf16_to_f32_dev(wrow[k0 + j]), bf16_to_f32_dev(xp[j]), s);
                }
                acc[m] += s;
            }
        }
    }

    for (int m = 0; m < M; ++m) {
        float v = warp_sum(acc[m]);
        if (lane == 0) {
            if (OUT_F32) {
                ((float*)out)[(size_t)m * N + o] = v;
            } else {
                ((uint16_t*)out)[(size_t)m * N + o] = f32_to_bf16_bits_dev(v);
            }
        }
    }
}

extern "C" __global__ void bf16_gemv_bf16_kernel(const uint16_t* w, const uint16_t* x,
                                                 uint16_t* out, int M, int N, int K) {
    bf16_gemv_impl<false>(w, x, out, M, N, K);
}

extern "C" __global__ void bf16_gemv_f32_kernel(const uint16_t* w, const uint16_t* x,
                                                float* out, int M, int N, int K) {
    bf16_gemv_impl<true>(w, x, out, M, N, K);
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

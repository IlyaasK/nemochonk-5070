// MoE router top-10, activation H_256, AbsVQ/MXFP4 W1 + clamped_relu2 + H_256, W2 accumulation.
#include "common.cuh"
#include <type_traits>

// ---------------------------------------------------------------------------
// Router top-10 (gate [512, 3072] BF16 -> F32 logits -> sigmoid + bias -> top10)
// One block (256 threads = 8 warps) per token. Deterministic tie break: lowest idx.
// ---------------------------------------------------------------------------
extern "C" __global__ void moe_router_top10_kernel(
    const uint16_t* __restrict__ gate_w,        // [512, 3072] BF16
    const float* __restrict__ router_biases,    // [512] F32 (nullable)
    const uint16_t* __restrict__ x_sc,          // [M, 3072] BF16
    int32_t* __restrict__ out_ids,              // [M, 10]
    float* __restrict__ out_weights,            // [M, 10]
    uint32_t* __restrict__ hit_counters,        // [28, 512] u32 (nullable)
    int M, int layer, float routed_scale) {
    int m = blockIdx.x;
    if (m >= M) return;
    constexpr int N = 512, K = 3072, TOPK = 10;
    __shared__ uint16_t sx[K];
    __shared__ float logits[N];

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    for (int i = tid; i < K; i += 256) {
        sx[i] = x_sc[(size_t)m * K + i];
    }
    __syncthreads();

    for (int e = warp; e < N; e += 8) {
        const uint16_t* wrow = gate_w + (size_t)e * K;
        float dot = 0.0f;
        for (int k0 = lane * 8; k0 < K; k0 += 256) {
            uint4 wv = *reinterpret_cast<const uint4*>(wrow + k0);
            const uint16_t* wb = reinterpret_cast<const uint16_t*>(&wv);
            float s = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                s = fmaf(bf16_to_f32_dev(wb[j]), bf16_to_f32_dev(sx[k0 + j]), s);
            }
            dot += s;
        }
        dot = warp_sum(dot);
        if (lane == 0) logits[e] = dot;
    }
    __syncthreads();
    if (warp == 0) {
        uint32_t keys[16];
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            int e = lane + 32 * j;
            logits[e] = router_sigmoid(logits[e]);
            keys[j] = router_key(logits[e] + (router_biases ? router_biases[e] : 0.f));
        }
        router_top10(keys, logits, out_ids + m * TOPK, out_weights + m * TOPK,
                     hit_counters, layer, routed_scale);
    }
}

// ---------------------------------------------------------------------------
// H_256 pre-transform: BF16 [rows, dim] -> F32 [rows, dim] (dim multiple of 256).
// ---------------------------------------------------------------------------
extern "C" __global__ void fwht_256_vec_kernel(const uint16_t* __restrict__ x_bf16,
                                               float* __restrict__ out_f32,
                                               int rows, int dim) {
    int chunks_per_row = dim / 256;
    int idx = blockIdx.x;
    int row = idx / chunks_per_row;
    int chunk = idx - row * chunks_per_row;
    if (row >= rows) return;
    int lane = threadIdx.x & 31;
    const uint16_t* src = x_bf16 + (size_t)row * dim + chunk * 256 + lane * 8;
    float r[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) r[j] = bf16_to_f32_dev(src[j]);
    warp_fwht_256(r, lane);
    float* dst = out_f32 + (size_t)row * dim + chunk * 256 + lane * 8;
    #pragma unroll
    for (int j = 0; j < 8; ++j) dst[j] = r[j];
}

// BF16-output variant for layer-major grouped prefill: the rotated MoE input
// is kept in a compact BF16 group buffer instead of F32 per-chunk scratch.
extern "C" __global__ void fwht_256_vec_bf16_kernel(const uint16_t* __restrict__ x_bf16,
                                                    uint16_t* __restrict__ out_bf16,
                                                    int rows, int dim) {
    int chunks_per_row = dim / 256;
    int idx = blockIdx.x;
    int row = idx / chunks_per_row;
    int chunk = idx - row * chunks_per_row;
    if (row >= rows) return;
    int lane = threadIdx.x & 31;
    const uint16_t* src = x_bf16 + (size_t)row * dim + chunk * 256 + lane * 8;
    float r[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) r[j] = bf16_to_f32_dev(src[j]);
    warp_fwht_256(r, lane);
    uint16_t* dst = out_bf16 + (size_t)row * dim + chunk * 256 + lane * 8;
    #pragma unroll
    for (int j = 0; j < 8; ++j) dst[j] = f32_to_bf16_bits_dev(r[j]);
}

// ---------------------------------------------------------------------------
// W1: each warp owns 32 consecutive rows. Lane l keeps the same eight
// activation columns of all three chunks in registers across those rows.
// ---------------------------------------------------------------------------
__device__ __forceinline__ float half_scale(const uint8_t* p) {
    uint16_t bits = __ldg(reinterpret_cast<const uint16_t*>(p));
    float x;
    asm("cvt.f32.f16 %0, %1;" : "=f"(x) : "h"(bits));
    return x;
}

__device__ __forceinline__ float moe_round_bf16(float x) {
    uint16_t b;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(b) : "f"(x));
    return bf16_to_f32_dev(b);
}

__device__ __forceinline__ float moe_clamp(float x) {
    return 16.f * fast_tanh(fminf(fmaxf(x / 16.f, -10.f), 10.f));
}

// Same two rounding points as clamped_relu2_dev, using native BF16 conversion.
__device__ __forceinline__ float moe_activate(float x) {
    float r = fmaxf(moe_round_bf16(moe_clamp(x)), 0.f);
    return moe_round_bf16(r * r);
}

__device__ __forceinline__ float hadamard_step(float x, int mask) {
    float other = __shfl_xor_sync(0xffffffffu, x, mask);
    unsigned sign = (threadIdx.x & mask) << (32 - __ffs(mask));
    return fmaf(__uint_as_float(0x3f800000u | sign), x, other);
}

// Run the nonlinearity once per thread. After strides 1..16, transpose
// eight groups of 32 into 32 groups of eight for the remaining strides.
template<class Out>
__device__ __forceinline__ void w1_finish(float* dots, Out* out) {
    __shared__ float tmp[8][36];
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    __syncwarp();
    float x = moe_activate(dots[threadIdx.x]);
    #pragma unroll
    for (int d = 1; d < 32; d *= 2) x = hadamard_step(x, d);
    tmp[warp][lane] = x;
    __syncthreads();
    int hi = lane % 8, lo = threadIdx.x / 8;
    x = tmp[hi][lo];
    #pragma unroll
    for (int d = 1; d < 8; d *= 2) x = hadamard_step(x, d);
    x *= 0.0625f;
    if constexpr (sizeof(Out) == 2) {
        // Top-10 W2 rounds h to FP16 before its first product. Round here
        // once per element instead of repeating the conversion in 96 CTAs.
        uint16_t h;
        asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(x));
        out[hi * 32 + lo] = h;
    } else {
        out[hi * 32 + lo] = x;
    }
}

__device__ __forceinline__ float dot4(float4 w, float4 x) {
    return fmaf(w.w, x.w, fmaf(w.z, x.z, fmaf(w.y, x.y, w.x * x.x)));
}

__device__ __forceinline__ float with_sign(float x, unsigned signs, int bit) {
    return __uint_as_float(__float_as_uint(x) ^ ((signs << (31 - bit)) & 0x80000000u));
}

__device__ __forceinline__ float4 signed_four(float4 x, unsigned signs) {
    return make_float4(with_sign(x.x, signs, 0), with_sign(x.y, signs, 1),
                       with_sign(x.z, signs, 2), with_sign(x.w, signs, 3));
}

// All u8/64 centroids have at most eight significant bits, so packing
// each adjacent pair into one BF16x2 word loses no precision.
__device__ __forceinline__ uint32_t packed_pair(float a, float b) {
    return (__float_as_uint(a) >> 16) | (__float_as_uint(b) & 0xffff0000u);
}

__device__ __forceinline__ float4 unpack_four(uint32_t lo, uint32_t hi) {
    return make_float4(__uint_as_float(lo << 16), __uint_as_float(lo & 0xffff0000u),
                       __uint_as_float(hi << 16), __uint_as_float(hi & 0xffff0000u));
}

__device__ __forceinline__ void load_eight(const float* p, float4& a, float4& b) {
    asm("ld.global.nc.v8.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
        : "=f"(a.x), "=f"(a.y), "=f"(a.z), "=f"(a.w),
          "=f"(b.x), "=f"(b.y), "=f"(b.z), "=f"(b.w) : "l"(p));
}

// For an eight-bit sign field, multiplying by a shifted constant puts
// bits 2*Pair and 2*Pair+1 at the BF16 sign positions. No dynamic shifts.
template<int Pair>
__device__ __forceinline__ uint32_t apply_pair_signs(uint32_t v, uint32_t signs) {
    return v ^ ((signs * (0x40008000u >> (2 * Pair))) & 0x80008000u);
}

// Use the same two signed bytes for DP4A decode and IMMA prefill. For a
// centroid w (before /64) store ceil(w/2) for each possible sign. Their
// low bits differ exactly when w is odd. Then w = 2*a - parity, and for
// q = 256*hi + lo, with b = -128*parity,
//   w*q = 2*(256*a*hi + a*lo + b*hi) - parity*lo.
// Decode includes all four products. Prefill approximates the last term
// with the mean parity (one half), shared across all 256 output rows.
// A 256-wide reduction fits in int32 for |w| <= 255 and |q| <= 32512.
__device__ __forceinline__ uint2 vq_halves(const uint8_t* p) {
    unsigned pos = 0, neg = 0;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        pos |= ((p[j] + 1u) / 2) << (8 * j);
        neg |= ((0u - p[j] / 2u) & 255u) << (8 * j);
    }
    return make_uint2(pos, neg);
}

template<bool Delta = false>
__device__ __forceinline__ uint2 vq_signed_digits(uint2 entry, unsigned signs) {
    // Spread four sign bits to the byte MSBs and sign-extend each byte.
    unsigned mask;
    asm("prmt.b32 %0, %1, 0, 0xba98;" : "=r"(mask) : "r"(signs * 0x10204080u));
    // The DP4A table stores pos XOR neg: its low bits already encode parity.
    // IMMA uses pos/neg directly to keep its much larger tiles in registers.
    if constexpr (Delta)
        return make_uint2(entry.x ^ (entry.y & mask), (entry.y << 7) & 0x80808080u);
    return make_uint2((entry.x & ~mask) | (entry.y & mask),
                      ((entry.x ^ entry.y) << 7) & 0x80808080u);
}

__device__ __forceinline__ float vq_absmax(float4 a, float4 b) {
    float x = fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(a.z), fabsf(a.w)));
    float y = fmaxf(fmaxf(fabsf(b.x), fabsf(b.y)), fmaxf(fabsf(b.z), fabsf(b.w)));
    // Nonnegative floats have the same ordering as their unsigned bits.
    return __uint_as_float(__reduce_max_sync(0xffffffffu, __float_as_uint(fmaxf(x, y))));
}

__device__ __forceinline__ uint2 vq_quantize(float4 x, float inv) {
    // At 1.5 * 2^23 the float spacing is one. FMA rounds once and the
    // extra 128 biases the low byte so that both digits are signed.
    constexpr float bias = 12582912.f + 128.f;
    unsigned a = __float_as_uint(fmaf(x.x, inv, bias));
    unsigned b = __float_as_uint(fmaf(x.y, inv, bias));
    unsigned c = __float_as_uint(fmaf(x.z, inv, bias));
    unsigned d = __float_as_uint(fmaf(x.w, inv, bias));
    unsigned lo = __byte_perm(a, b, 0x5410), hi = __byte_perm(c, d, 0x5410);
    return make_uint2(__byte_perm(lo, hi, 0x7531), __byte_perm(lo, hi, 0x6420) ^ 0x80808080u);
}

__device__ __forceinline__ int vq_dot8(uint2 a, uint2 b, unsigned signs, uint2 x, uint2 y) {
    uint2 w = vq_signed_digits<true>(a, signs & 15), v = vq_signed_digits<true>(b, signs >> 4);
    int high = __dp4a((int)w.x, (int)x.x, __dp4a((int)v.x, (int)y.x, 0));
    int low = __dp4a((int)w.x, (int)x.y, __dp4a((int)v.x, (int)y.y, 0));
    low = __dp4a((int)w.y, (int)x.x, __dp4a((int)v.y, (int)y.x, low));
    int rem = __dp4a((int)w.y, (int)x.y, __dp4a((int)v.y, (int)y.y, 0));
    return high * 512 + low * 2 + (rem >> 7);
}

template<int D, bool Stage = false, class Out>
__device__ __forceinline__ void w1_vq_decode(const float* z_rot, const uint8_t* record,
                                             const uint8_t* cb, Out* out, int chunk) {
    constexpr int Stride = D == 4 ? 96 : 64;
    __shared__ __align__(16) uint2 table[256][D / 4];
    __shared__ float scale[256][3], dots[256];
    int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    // Start the first few 256-column weight blocks while computing the
    // activation scales. The larger grid already has enough work in flight.
    static_assert(!Stage || D == 4, "Only 4D blocks have a separate sign plane.");
    constexpr int Size = 2 * 3 * Stride;
    __shared__ __align__(16) uint8_t first_rows[8][Size];
    if constexpr (Stage) {
        const uint8_t* src = record + (chunk * 256 + warp * 32) * 3 * Stride;
        #pragma unroll
        for (int p = lane * 16; p < Size; p += 512) {
            asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;"
                         :: "r"((uint32_t)__cvta_generic_to_shared(&first_rows[warp][p])),
                            "l"(src + p) : "memory");
        }
    }
    uint2 z[3][2];
    float norm[3];
    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        float4 a, b;
        load_eight(z_rot + c * 256 + lane * 8, a, b);
        float peak = vq_absmax(a, b);
        float inv = __fdividef(32512.f, fmaxf(peak, 1.e-20f));
        norm[c] = peak * (1.f / (64.f * 32512.f));
        z[c][0] = vq_quantize(a, inv);
        z[c][1] = vq_quantize(b, inv);
    }
    const uint8_t* scales = record + 4096 * 3 * Stride + (chunk * 256 + tid) * 6;
    #pragma unroll
    for (int c = 0; c < 3; ++c) scale[tid][c] = half_scale(scales + c * 2) * norm[c];
    #pragma unroll
    for (int j = 0; j < D / 4; ++j) {
        uint2 d = vq_halves(cb + tid * D + j * 4);
        table[tid][j] = make_uint2(d.x, d.x ^ d.y);
    }
    if constexpr (Stage) asm volatile("cp.async.wait_all;" ::: "memory");
    __syncthreads();

    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        int local = warp * 32 + i;
        int row = chunk * 256 + local;
        float acc = 0;
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            unsigned code, signs;
            if (Stage && i < 2) {
                const uint8_t* p = first_rows[warp] + (i * 3 + c) * Stride;
                code = reinterpret_cast<const uint16_t*>(p)[lane];
                signs = p[64 + lane];
            } else {
                const uint8_t* p = record + (row * 3 + c) * Stride;
                asm("ld.global.nc.L2::256B.u16 %0, [%1];" : "=r"(code) : "l"(p + lane * 2));
                if constexpr (D == 4)
                    asm("ld.global.nc.L2::256B.u8 %0, [%1];" : "=r"(signs) : "l"(p + 64 + lane));
                else
                    signs = code >> 8;
            }
            unsigned first = code & 255, second = D == 4 ? code >> 8 : first;
            int dot = vq_dot8(table[first][0], table[second][D / 4 - 1], signs, z[c][0], z[c][1]);
            acc = fmaf(float(__reduce_add_sync(0xffffffffu, dot)), scale[local][c], acc);
        }
        if (lane == 0) dots[local] = acc;
    }
    w1_finish(dots, out + chunk * 256);
}

extern "C" __global__ void moe_w1_absvq4d256_single_kernel(const float* z_rot,
                                                           const uint8_t* record,
                                                           const uint8_t* cb4d,
                                                           float* out) {
    w1_vq_decode<4>(z_rot, record, cb4d, out, blockIdx.x);
}

extern "C" __global__ void __launch_bounds__(256, 4) moe_w1_absvq4d256_multi_kernel(const float* __restrict__ z_rot,
                                                           const uint64_t* __restrict__ record_addrs,
                                                           const uint8_t* __restrict__ cb4d,
                                                           float* __restrict__ out,
                                                           int M, int E) {
    int token = blockIdx.z;
    int slot = blockIdx.y;
    if (token >= M || slot >= E) return;
    const uint8_t* record = (const uint8_t*)(uintptr_t)record_addrs[(size_t)token * E + slot];
    const float* z = z_rot + (size_t)token * 768;
    float* o = out + ((size_t)token * E + slot) * 4096;
    if (M == 1) w1_vq_decode<4, true>(z, record, cb4d, o, blockIdx.x);
    else w1_vq_decode<4>(z, record, cb4d, o, blockIdx.x);
}

// ---------------------------------------------------------------------------
// W1 MXFP4 (blocks 13/14): unrotated z BF16 [768] -> clamped_relu2 -> H_256 -> F32 [4096].
// Record layout: w1_weight at 0 (4096*384 u8), w1_scale at 4096*384 (4096*24 u8 UE8M0).
// ---------------------------------------------------------------------------
// Blackwell converts a pair of E2M1 nibbles exactly, including signed zero.
__device__ __forceinline__ float2 decode_pair(uint32_t byte) {
    uint32_t pair;
    asm("{ .reg .b8 low, high; mov.b16 {low, high}, %1; "
        "cvt.rn.bf16x2.e2m1x2 %0, low; }" : "=r"(pair) : "h"((uint16_t)byte));
    return make_float2(__uint_as_float(pair << 16), __uint_as_float(pair & 0xffff0000u));
}

__device__ __forceinline__ uint32_t load_weight_word(const void* p) {
    uint32_t v;
    asm("ld.global.nc.L2::256B.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}

template<bool Stream = false, class Out>
__device__ __forceinline__ void w1_mxfp4_chunk_block(const uint16_t* __restrict__ z_bf16,
                                                     const uint8_t* __restrict__ record,
                                                     Out* __restrict__ out,
                                                     int chunk) {
    __shared__ float dots[256];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    // All 24 UE8M0 bytes per output row, in three coalesced passes.
    __shared__ uint2 sm_scales[256 * 3];
    const uint2* src = reinterpret_cast<const uint2*>(record + 4096 * 384) + chunk * 768;
    uint32_t z[3][4];
    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        int i = c * 256 + threadIdx.x;
        uint2 v;
        asm("ld.global.nc.L2::256B.v2.u32 {%0,%1}, [%2];"
            : "=r"(v.x), "=r"(v.y) : "l"(src + i));
        sm_scales[i] = v;
        const uint16_t* p = z_bf16 + c * 256 + lane * 8;
        #pragma unroll
        for (int j = 0; j < 4; ++j) z[c][j] = reinterpret_cast<const uint32_t*>(p)[j];
    }
    __syncthreads();

    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        int local = warp * 32 + i;
        int row = chunk * 256 + local;
        const uint8_t* scales = reinterpret_cast<const uint8_t*>(sm_scales) + local * 24;
        float acc = 0;
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            const uint8_t* p = record + row * 384 + c * 128 + lane * 4;
            uint32_t bits;
            if constexpr (Stream)
                asm("ld.global.nc.L1::no_allocate.L2::256B.u32 %0, [%1];" : "=r"(bits) : "l"(p));
            else
                bits = load_weight_word(p);
            float scale = e8m0_to_f32_dev(scales[c * 8 + lane / 4]);
            // E2M1 is exactly representable in BF16. FHFMA keeps both FP32
            // accumulation chains and applies the UE8M0 scale only at the end.
            uint32_t w[4];
            asm("{ .reg .b8 a,b,c,d; mov.b32 {a,b,c,d}, %4; "
                "cvt.rn.bf16x2.e2m1x2 %0, a; cvt.rn.bf16x2.e2m1x2 %1, b; "
                "cvt.rn.bf16x2.e2m1x2 %2, c; cvt.rn.bf16x2.e2m1x2 %3, d; }"
                : "=r"(w[0]), "=r"(w[1]), "=r"(w[2]), "=r"(w[3]) : "r"(bits));
            float even = 0, odd = 0;
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                asm("{ .reg .b16 a,b,x,y; mov.b32 {a,b}, %2; mov.b32 {x,y}, %3; "
                    "fma.rn.f32.bf16 %0, a, x, %0; fma.rn.f32.bf16 %1, b, y, %1; }"
                    : "+f"(even), "+f"(odd) : "r"(w[b]), "r"(z[c][b]));
            }
            acc = fmaf(even + odd, scale, acc);
        }
        float y = warp_sum(acc);
        if (lane == 0) dots[local] = y;
    }
    w1_finish(dots, out + chunk * 256);
}

extern "C" __global__ void moe_w1_mxfp4_single_kernel(const uint16_t* z_bf16,
                                                      const uint8_t* record,
                                                      float* out) {
    w1_mxfp4_chunk_block(z_bf16, record, out, blockIdx.x);
}

extern "C" __global__ void moe_w1_mxfp4_multi_kernel(const uint16_t* __restrict__ z_bf16,
                                                     const uint64_t* __restrict__ record_addrs,
                                                     float* __restrict__ out,
                                                     int M, int E) {
    int token = blockIdx.z;
    int slot = blockIdx.y;
    if (token >= M || slot >= E) return;
    const uint8_t* record = (const uint8_t*)(uintptr_t)record_addrs[(size_t)token * E + slot];
    const uint16_t* z = z_bf16 + (size_t)token * 768;
    float* o = out + ((size_t)token * E + slot) * 4096;
    // Large rectangular waves can stream more than GB205's 48 MiB L2.
    // Keep short and potentially duplicate-heavy routed waves cacheable.
    constexpr int Cached = (48 << 20) / (4096 * (384 + 24));
    if (M * E > Cached) w1_mxfp4_chunk_block<true>(z, record, o, blockIdx.x);
    else w1_mxfp4_chunk_block(z, record, o, blockIdx.x);
}

// ---------------------------------------------------------------------------
// W1 AbsVQ-8D-256 (MTP): rotated z F32 [768] -> clamped_relu2 -> H_256 -> F32 [4096].
// Record layout: w1_weight at 0 (4096*192 u8 = 32 u16 LE codes/row/chunk),
// w1_scale at 4096*192 (4096*3 f16).
// ---------------------------------------------------------------------------
extern "C" __global__ void moe_w1_absvq8d256_single_kernel(const float* z_rot,
                                                           const uint8_t* record,
                                                           const uint8_t* cb8d256,
                                                           float* out) {
    w1_vq_decode<8>(z_rot, record, cb8d256, out, blockIdx.x);
}

extern "C" __global__ void __launch_bounds__(256, 4) moe_w1_absvq8d256_multi_kernel(const float* __restrict__ z_rot,
                                                           const uint64_t* __restrict__ record_addrs,
                                                           const uint8_t* __restrict__ cb8d256,
                                                           float* __restrict__ out,
                                                           int M, int E) {
    int token = blockIdx.z;
    int slot = blockIdx.y;
    if (token >= M || slot >= E) return;
    const uint8_t* record = (const uint8_t*)(uintptr_t)record_addrs[(size_t)token * E + slot];
    const float* z = z_rot + (size_t)token * 768;
    float* o = out + ((size_t)token * E + slot) * 4096;
    w1_vq_decode<8>(z, record, cb8d256, o, blockIdx.x);
}

// ---------------------------------------------------------------------------
// Small decode blocks pass this packet by value (engine::ops::DecodeRoutes).
// W1 can issue slots by readiness. W2 always sees contiguous token/rank order.
struct DecodeRoutes {
    uint64_t records[8 * 10];
    float weights[8 * 10];
    uint8_t order[8 * 10];
};

extern "C" __global__ void __launch_bounds__(256, 4) moe_w1_absvq4d256_routed_kernel(
    const float* z, const uint8_t* cb, uint16_t* h, int first,
    const __grid_constant__ DecodeRoutes routes) {
    int slot = routes.order[first + blockIdx.y];
    const uint8_t* record = reinterpret_cast<const uint8_t*>(routes.records[slot]);
    w1_vq_decode<4>(z + slot / 10 * 768, record, cb, h + slot * 4096, blockIdx.x);
}

extern "C" __global__ void moe_w1_mxfp4_routed_kernel(
    const uint16_t* z, uint16_t* h, int first, const __grid_constant__ DecodeRoutes routes) {
    int slot = routes.order[first + blockIdx.y];
    const uint8_t* record = reinterpret_cast<const uint8_t*>(routes.records[slot]);
    w1_mxfp4_chunk_block(z + slot / 10 * 768, record, h + slot * 4096, blockIdx.x);
}

extern "C" __global__ void __launch_bounds__(256, 4) moe_w1_absvq8d256_mtp_kernel(
    const float* z, const int* ids, const uint8_t* base, int stride, const uint8_t* cb,
    uint16_t* h, uint64_t* records) {
    int slot = blockIdx.z * 10 + blockIdx.y;
    const uint8_t* record = base + ids[slot] * stride;
    if (!blockIdx.x && !threadIdx.x) records[slot] = reinterpret_cast<uint64_t>(record);
    w1_vq_decode<8>(z + blockIdx.z * 768, record, cb, h + slot * 4096, blockIdx.x);
}

// ---------------------------------------------------------------------------
// W2 AbsVQ-8D-16. Split K across all eight warps. A lane owns two adjacent
// vectors, so a single byte contains both indices and a ushort both signs.
// Each of the 4096 activations is loaded once per block and reused for 8 rows.
// ---------------------------------------------------------------------------
__device__ __forceinline__ void init_w2_table(const uint8_t* cb8d16, uint4 (&table)[16]) {
    int tid = threadIdx.x;
    if (tid < 16) {
        const uint8_t* p = cb8d16 + tid * 8;
        table[tid] = make_uint4(packed_pair(p[0] / 64.f, p[1] / 64.f),
                                packed_pair(p[2] / 64.f, p[3] / 64.f),
                                packed_pair(p[4] / 64.f, p[5] / 64.f),
                                packed_pair(p[6] / 64.f, p[7] / 64.f));
    }
    __syncthreads();
}

__device__ __forceinline__ float w2_dot8(const uint2 (&table)[2][16],
                                        unsigned idx, unsigned signs,
                                        float4 x0, float4 x1) {
    uint2 a = table[0][idx], b = table[1][idx];
    float4 lo = unpack_four(apply_pair_signs<0>(a.x, signs), apply_pair_signs<1>(a.y, signs));
    float4 hi = unpack_four(apply_pair_signs<2>(b.x, signs), apply_pair_signs<3>(b.y, signs));
    float dot = dot4(lo, x0);
    dot = fmaf(hi.x, x1.x, dot);
    dot = fmaf(hi.y, x1.y, dot);
    dot = fmaf(hi.z, x1.z, dot);
    return fmaf(hi.w, x1.w, dot);
}

// For top-10 decode, keep both halves of a dot product packed until the
// scale. The codebook is exact in FP16. Only four products contribute to
// either half sum, then the two halves and expert sums accumulate in F32.
__device__ __forceinline__ uint32_t half_pair(float a, float b) {
    uint32_t v;
    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(v) : "f"(b), "f"(a));
    return v;
}

__device__ __forceinline__ uint2 half_four(float4 v) {
    return make_uint2(half_pair(v.x, v.y), half_pair(v.z, v.w));
}

__device__ __forceinline__ uint32_t half_fma(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t v;
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(v) : "r"(a), "r"(b), "r"(c));
    return v;
}

__device__ __forceinline__ float half_dot8(const uint2 (&table)[2][16], unsigned idx,
                                           unsigned signs, uint2 x0, uint2 x1) {
    uint2 a = table[0][idx], b = table[1][idx];
    uint32_t v = half_fma(apply_pair_signs<0>(a.x, signs), x0.x, 0);
    v = half_fma(apply_pair_signs<1>(a.y, signs), x0.y, v);
    v = half_fma(apply_pair_signs<2>(b.x, signs), x1.x, v);
    v = half_fma(apply_pair_signs<3>(b.y, signs), x1.y, v);
    float lo, hi;
    asm("{ .reg .f16 a, b; mov.b32 {a,b}, %2; cvt.f32.f16 %0, a; cvt.f32.f16 %1, b; }"
        : "=f"(lo), "=f"(hi) : "r"(v));
    return lo + hi;
}

template<bool MULTI, bool Top10 = false, class Input = float>
__device__ __forceinline__ void w2_block(
    const Input* h, const uint8_t* record, float weight,
    const uint64_t* h_addrs, const uint64_t* record_addrs, const float* weights,
    int E, int w2_weight_off, int w2_scale_off, const uint8_t* cb8d16,
    float* z_out, bool add_existing) {
    constexpr bool Packed = sizeof(Input) == 2;
    static_assert(!Packed || Top10);
    int tid = threadIdx.x;
    int lane = tid & 31, warp = tid >> 5;
    int c = tid / 16, pair = tid % 16;
    int first_row = blockIdx.x * 8;
    // 16 uint2 entries span exactly 32 banks. Repeated indices broadcast.
    __shared__ uint2 table[2][16];
    if constexpr (Top10) {
        // Issue this warp's first record read while building the centroid LUT.
        int first = (warp + blockIdx.x) % 10;
        auto p = reinterpret_cast<const uint8_t*>(record_addrs[first]);
        if (p) {
            asm volatile("prefetch.global.L2 [%0];" ::
                         "l"(p + w2_weight_off + first_row * 768 + c * 48 + pair));
        }
    }
    if (tid < 32) {
        const uint8_t* p = cb8d16 + tid * 4;
        if constexpr (Top10) {
            table[tid % 2][tid / 2] = make_uint2(half_pair(p[0] / 64.f, p[1] / 64.f),
                                                 half_pair(p[2] / 64.f, p[3] / 64.f));
        } else {
            table[tid % 2][tid / 2] = make_uint2(packed_pair(p[0] / 64.f, p[1] / 64.f),
                                                 packed_pair(p[2] / 64.f, p[3] / 64.f));
        }
    }
    __syncthreads();

    // Overlap independent record and activation loads for the next experts.
    float sums[8] = {};
    constexpr int Unroll = Top10 ? 10 : 5;
    #pragma unroll Unroll
    for (int i = 0; i < (Top10 ? 10 : E); ++i) {
        // Preserve the staggered record order for every K partition.
        int e = Top10 ? (i + warp + blockIdx.x) % 10 : i;
        if constexpr (MULTI) {
            record = reinterpret_cast<const uint8_t*>(record_addrs[e]);
            if constexpr (Top10 && Packed) {
                if (!record) continue;
            }
            if constexpr (!Packed) h = reinterpret_cast<const float*>(h_addrs[e]);
            weight = weights[e];
        }
        float4 x0, x1, x2, x3;
        uint2 z0, z1, z2, z3;
        if constexpr (Packed) {
            asm("ld.global.nc.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                : "=r"(z0.x), "=r"(z0.y), "=r"(z1.x), "=r"(z1.y),
                  "=r"(z2.x), "=r"(z2.y), "=r"(z3.x), "=r"(z3.y)
                : "l"(h + e * 4096 + tid * 16));
        } else {
            load_eight(h + tid * 16, x0, x1);
            load_eight(h + tid * 16 + 8, x2, x3);
            if constexpr (Top10) {
                z0 = half_four(x0);
                z1 = half_four(x1);
                z2 = half_four(x2);
                z3 = half_four(x3);
            }
        }
        const uint8_t* w = record + w2_weight_off + first_row * 768 + c * 48;
        const uint8_t* scales = record + w2_scale_off + first_row * 32 + c * 2;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const uint8_t* chunk = w + r * 768;
            unsigned codes, signs;
            asm("ld.global.nc.L2::256B.u8 %0, [%1];" : "=r"(codes) : "l"(chunk + pair));
            asm("ld.global.nc.L2::256B.u16 %0, [%1];" : "=r"(signs) : "l"(chunk + 16 + pair * 2));
            float a, b;
            if constexpr (Top10) {
                a = half_dot8(table, codes & 15, signs & 255, z0, z1);
                b = half_dot8(table, codes >> 4, signs >> 8, z2, z3);
            } else {
                a = w2_dot8(table, codes & 15, signs & 255, x0, x1);
                b = w2_dot8(table, codes >> 4, signs >> 8, x2, x3);
            }
            sums[r] = fmaf(a + b, weight * half_scale(scales + r * 32), sums[r]);
        }
    }
    // The eight row sums are independent across experts and K partitions.
    // Only the final merge needs a block barrier.
    __shared__ float partial[8][8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        float v = warp_sum(sums[r]);
        if (lane == 0) partial[r][warp] = v;
    }
    __syncthreads();
    float total = partial[warp][lane & 7];
    #pragma unroll
    for (int d = 4; d > 0; d >>= 1) total += __shfl_down_sync(0xffffffffu, total, d);
    int row = first_row + warp;
    if (lane == 0) z_out[row] = add_existing ? z_out[row] + total : total;
}

extern "C" __global__ void moe_w2_absvq8d16_accum_kernel(
    const float* __restrict__ h_rot,
    const uint8_t* __restrict__ record,
    int w2_weight_off,
    int w2_scale_off,
    float weight,
    const uint8_t* __restrict__ cb8d16,
    float* __restrict__ z_out) {
    w2_block<false>(h_rot, record, weight, nullptr, nullptr, nullptr, 1,
                    w2_weight_off, w2_scale_off, cb8d16, z_out, true);
}

extern "C" __global__ void __launch_bounds__(256, 2) moe_w2_absvq8d16_accum_multi_kernel(
    const uint64_t* __restrict__ h_addrs,
    const uint64_t* __restrict__ record_addrs,
    const float* __restrict__ weights,
    int E,
    int w2_weight_off,
    int w2_scale_off,
    const uint8_t* __restrict__ cb8d16,
    float* __restrict__ z_out,
    int add_existing) {
    if (E == 10) {
        w2_block<true, true, float>(nullptr, nullptr, 0, h_addrs, record_addrs, weights, 10,
                                    w2_weight_off, w2_scale_off, cb8d16, z_out, add_existing);
    } else {
        w2_block<true, false, float>(nullptr, nullptr, 0, h_addrs, record_addrs, weights, E,
                                     w2_weight_off, w2_scale_off, cb8d16, z_out, add_existing);
    }
}

extern "C" __global__ void __launch_bounds__(256, 2) moe_w2_absvq8d16_routed_kernel(
    const uint16_t* h, int wo, int so, const uint8_t* cb, float* out,
    const __grid_constant__ DecodeRoutes routes) {
    int first = blockIdx.y * 10;
    w2_block<true, true>(h + first * 4096, nullptr, 0, nullptr, routes.records + first,
                         routes.weights + first, 10, wo, so, cb, out + blockIdx.y * 768, false);
}

extern "C" __global__ void __launch_bounds__(256, 2) moe_w2_absvq8d16_mtp_kernel(
    const uint16_t* h, const uint64_t* records, const float* weights, int wo, int so,
    const uint8_t* cb, float* out) {
    int first = blockIdx.y * 10;
    w2_block<true, true>(h + first * 4096, nullptr, 0, nullptr, records + first,
                         weights + first, 10, wo, so, cb, out + blockIdx.y * 768, false);
}

__device__ __forceinline__ float warp_max_xor(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    return v;
}

// ---------------------------------------------------------------------------
// MXFP4 activation quantizer (for OMMA.SF path): BF16 [rows, dim] -> payload + UE8M0 scales.
// Per 32-element block: scale = 2^ceil(log2(amax/6)) (0 if amax==0).
// ---------------------------------------------------------------------------
extern "C" __global__ void mxfp4_quantize_vec_kernel(const uint16_t* __restrict__ x_bf16,
                                                     uint8_t* __restrict__ bq,
                                                     uint8_t* __restrict__ bs,
                                                     int rows, int dim) {
    int nblocks_per_row = dim / 32;
    int idx = blockIdx.x;
    int row = idx / nblocks_per_row;
    int blk = idx - row * nblocks_per_row;
    if (row >= rows) return;
    int lane = threadIdx.x & 31;
    float x = bf16_to_f32_dev(x_bf16[(size_t)row * dim + blk * 32 + lane]);
    float amax = warp_max_xor(fabsf(x));

    float scaled = amax * (1.0f / 6.0f);
    uint8_t sbyte = 0;
    if (scaled > 0.0f) {
        uint32_t bits = __float_as_uint(scaled);
        int exp_biased = (int)((bits >> 23) & 0xffu);
        uint32_t mant = bits & 0x007fffffu;
        int e_unb = exp_biased - 127 + (mant != 0 ? 1 : 0);
        int sb = e_unb + 127;
        if (sb < 1) sb = 1;
        if (sb > 254) sb = 254;
        sbyte = (uint8_t)sb;
        if (exp_biased == 0 && mant == 0) sbyte = 0;
    }
    float inv = (sbyte == 0) ? 0.0f : (1.0f / e8m0_to_f32_dev(sbyte));
    uint8_t q = (sbyte == 0) ? 0 : e2m1_encode_dev(x * inv);
    uint8_t partner = __shfl_xor_sync(0xffffffffu, q, 1);
    if ((lane & 1) == 0) {
        bq[(size_t)row * (dim / 2) + blk * 16 + (lane >> 1)] =
            (uint8_t)((q & 0x0f) | ((partner & 0x0f) << 4));
    }
    if (lane == 0) {
        bs[(size_t)row * nblocks_per_row + blk] = sbyte;
    }
}

// ---------------------------------------------------------------------------
// OMMA.SF W1. One CTA per 256 rows and up to eight quantized tokens.
// A warp computes two m16n8 tiles with a common B fragment.
// ---------------------------------------------------------------------------
__device__ __forceinline__ void mma_mxf4_dev(float (&c)[4],
                                            const uint32_t (&a)[4],
                                            uint32_t b0, uint32_t b1,
                                            uint32_t sa, uint32_t sb) {
    asm volatile(
        "mma.sync.aligned.kind::mxf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0, 0}, %11, {0, 0};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sa), "r"(sb));
}

extern "C" __global__ void moe_w1_mxfp4_omma_kernel(
    const uint8_t* __restrict__ record,
    const uint8_t* __restrict__ z_bq,
    const uint8_t* __restrict__ z_bs,
    float* __restrict__ out,
    int M) {
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    int group = lane / 4, kcol = lane % 4;
    int row = blockIdx.x * 256 + warp * 32 + group;
    int m0 = blockIdx.y * 8;
    // A tail lane can use any valid column. Only active columns are stored.
    int m = m0 + group < M ? m0 + group : m0;
    const uint4* a = reinterpret_cast<const uint4*>(record) + (row - group) * 24;
    const uint32_t* b = reinterpret_cast<const uint32_t*>(z_bq + (size_t)m * 384) + kcol;
    // Lanes 0 and 1 of each quad supply packed scales for rows g and g+8.
    const uint32_t* sa = reinterpret_cast<const uint32_t*>(record + 4096 * 384)
                         + (row + 8 * (lane & 1)) * 6;
    const uint32_t* sb = reinterpret_cast<const uint32_t*>(z_bs + (size_t)m * 24);
    __shared__ uint4 stage[8][32][8];
    float acc[2][4] = {};
    #pragma unroll
    for (int base = 0; base < 12; base += 4) {
        // Four K tiles per stage, swizzled so that one 128-byte stripe
        // uses all banks both during the stores and in ldmatrix.
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int r = lane / 8 + 4 * i;
            int col = lane % 8;
            stage[warp][r][col ^ (r & 7)] = a[r * 24 + 2 * base + col];
        }
        __syncwarp();
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int t = base + i, k = t * 8;
            uint32_t b0 = b[k], b1 = b[k + 4];
            int shift = (t % 2) * 16;
            uint32_t bs = sb[t / 2] >> shift;
            #pragma unroll
            for (int tile = 0; tile < 2; ++tile) {
                uint32_t as = sa[tile * 16 * 6 + t / 2] >> shift;
                int r = tile * 16 + lane % 16;
                int col = 2 * i + lane / 16;
                uint32_t addr = __cvta_generic_to_shared(&stage[warp][r][col ^ (r & 7)]);
                uint32_t frag[4];
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                             : "=r"(frag[0]), "=r"(frag[1]), "=r"(frag[2]), "=r"(frag[3])
                             : "r"(addr) : "memory");
                mma_mxf4_dev(acc[tile], frag, b0, b1, as, bs);
            }
        }
        __syncwarp();
    }

    // Each lane has two adjacent tokens and four rows separated by eight.
    __shared__ float dots[8][260];
    #pragma unroll
    for (int tile = 0; tile < 2; ++tile) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int r = warp * 32 + tile * 16 + group + 8 * (i / 2);
            dots[2 * kcol + (i & 1)][r] = acc[tile][i];
        }
    }
    if (M - m0 == 1) {
        w1_finish(dots[0], out + (size_t)m0 * 4096 + blockIdx.x * 256);
        return;
    }
    __syncthreads();
    if (m0 + warp < M) {
        float r[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i)
            r[i] = moe_activate(dots[warp][lane * 8 + i]);
        warp_fwht_256(r, lane);
        float* dst = out + (size_t)(m0 + warp) * 4096 + blockIdx.x * 256 + lane * 8;
        #pragma unroll
        for (int i = 0; i < 8; ++i) dst[i] = r[i];
    }
}

// MXFP4 weights are E2M1 times powers of two, exactly representable
// in BF16. Each warp retains the compressed 16 x 768 weights for its
// output channels. A lane owns two rows and eight columns per K step.
__device__ __forceinline__ uint32_t scaled_pair(unsigned bits, float scale) {
    float2 v = decode_pair(bits);
    return packed_pair(v.x * scale, v.y * scale);
}

__device__ __forceinline__ void grouped_mma(float (&v)[4], uint32_t a0, uint32_t a1,
                                           uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(v[0]), "+f"(v[1]), "+f"(v[2]), "+f"(v[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Fixed model centroids (ABSVQ4D_U8_K256 and ABSVQ8D_U8_K16 from model/codebooks).
// Use coalesced global loads rather than serializing divergent constant reads.
static __device__ const uint8_t batched_cb4d[1024] = {
     12,  15,  40,  76,  21,  96, 111,  65,  36,  59,  82, 193,  20,  65,  29, 168,
     32, 111,  71,  61,  17,  65,  14,  90, 167,  93,  95,  47, 148,  76,  43,  18,
     20,  14,  91,  91,  49,  26, 180,  78, 119,  35,  39,  41,  96,  20,  23, 130,
    108,  67,  31, 143,  41,  35,   9,  28,  19, 126,  56,  96,  45,  12,  71,  76,
     15,  79,  45,  12, 126, 168,  24,  28, 112,  41,  17,  13,  60,  35,  13,   9,
     16,  76, 143,  23,  17,  18, 143,  44,  14,  53,  96,  88,  95,  20, 161,  31,
     92,  50,  16, 100,  37,  59,  34,  13,  76,  13,  53,  73,  28,  11,  84,  42,
     18,  78,  84,  53,  65, 110,  61,  89, 116, 116,  19,  20,  52, 144,  20,  61,
     27, 183,  93,  35,  16, 134,  17,  62,  45,  52,  40,  40,  17, 171,  19,  29,
     10,  13,  64,  34,  14,  16,  58, 101,  44,  17,  53, 113,  68, 101,  19,  43,
     10,  30,  41,  39,  13,  49,  41,  64,  54,  72,  15,  36,  18,  78,  80, 119,
     14,  36,   9,  11,  21, 123,  38, 151, 109,  14,  63,  54,  30,  63,  12,  37,
     24, 175,  38,  96,  80,  88,  98,  55,  51,  64,  61,  73,  60,  44,  12,  84,
    101,  10,  19,  52, 157,  33, 139,  48,  10, 103,  60,  20,  55,  20,  81,  41,
    109,  50,  65,  17,  16, 112,  45,  49,  43,  38,  97,  66,  14,  44,  18, 123,
     22,  36, 188,  25,  44, 105,  30,  69,  78,  69,  71,  18,  24,  67, 138, 107,
    119,  18,  48,  90,  90, 120,  84, 153,  96,  36, 126, 143, 114,  45,  13,  61,
     13,  63,  13,  12,  11,  19,  73,  66,  13,  53,  46,  13,  71,  98,  92,  14,
     58,  14,  15, 110,  76,  41,  79,  77,  21, 143,  98,  74,  88,  33,  32,  66,
     13,   9,  32,  32,  63,  81,  23, 165,  87,  33,  40,  20,  44,  18, 115,  22,
     95,  61,  35,  15,  68, 123, 114,  96, 104,  40,  85,  43,  14,  51,  46, 100,
     91,  37,  13,  41,  83,  80,  20,  79,  56,  95,  13,  12,  16,  23, 111, 122,
     94,  17,  72,  13,  38,  70,  34,  66,  75,  12,  33,  12,  81,  15,  35,  99,
     61,  31, 139,  17,  54, 129,  21, 119, 140,  16,  22,  60,  47,  59,  71,  45,
     68,  47,  46,  96,  10,  13,  15,  49,  81,  14,  66,  39,  77,  16, 100,  20,
    101,  22, 115,  85,  49,  54,  22, 121,  60,  14,  50,  28,  32,  14,  63,  11,
     79,  67, 142,  98,  83, 160,  46,  89,  33,  11,  52,  32,  25,  13,  30,  10,
     18, 145,  60,  24,  19,  54, 108,  12,  10,  10,  48,  12, 122, 126,  77,  21,
    106,  82,  16,  48,  66, 140,  82,  32,  34,  31,  12, 106,  78,  47, 111,  53,
     14,  59,  32,  38, 128,  67,  15,  19, 161,  77,  75, 112,  56,  17, 131,  59,
     18,  21, 137,  87,  26,  20,  28, 178,  62,  12,  62,  10,  43,  60, 136,  53,
     12, 125,  19,  19,  27, 101, 169,  63,  73,  14,  12,  36,  18,  14,  18, 132,
     76,  44,  62,  42,  12,  35,  84,  38,  21, 110,  16,  98,  11,  83,  23,  37,
      9,  32,  30,  14,  13,  16,   9,  29, 100,  52,  50,  67, 162, 115,  29,  49,
     58,  18,  16,  55, 125,  78,  87,  23,  47,  71,  99,  33,  50,  14,  51,  54,
    153,  32,  93,  16,  43,  61,  69,  13,  45,  10,  26,  32,  87,  81,  62,  83,
     80,  51,  12,  15,  13,  38,  14,  84,  36,  13,   8,  46,  18,  81,  23, 126,
     14,  53, 114,  49, 110,  52,  67, 102,  34,  34,  56,  79,  63,  91,  57,  48,
     18,  36,  81,  11,  36,  14,  10,  78,  15,  50,  60,  40,  47,  76,  10,  63,
    151,  27,  26, 129,  11,  12,  12,  71,  40, 134,  22,  15, 110,  17, 110,  23,
     34, 107,  38,  14,  13,  17, 113,  17,  65,  67,  75, 133, 113,  65, 127,  23,
     43,  79,  48, 103,  35,  37,  26,  10,  54,  74,  95,  87,  57,  84, 130,  18,
     78,  67,  38,  41,  41,  43,  12,  57,  36,  40,  30,  82,  35,  14,  10,  13,
     71, 138,  15,  20,  10,  10,  15,  10,  75,  16,  12,  75,  29, 132, 139,  22,
     15,  52,  71,  70,  87, 131,  49,  29,  14,  92,  15,  68,  95, 179, 104,  45,
     56,  20, 114, 100,  78,  12,  38,  43,  58,  75,  44,  14, 101,  24,  42, 182,
     33,  33,  62,  48,  29,  14,  30,  59,  19,  15, 107,  58,  13,  65,  75,  17,
    101,  90,  52,  17, 159,  62,  20,  54,  11,  95,  14,  14,  39,  46,  78, 106,
     37,  82,  43,  34, 103, 118, 135,  32, 119, 124,  74,  84, 114,  83,  57,  53,
     64,  40,  73,  13, 118,  71, 114,  82, 191,  39,  42,  20,  10,  32,  57,  12,
     77,  55, 103,  15,  50,  12,  35,  81,  13,  37,  14,  56,  59,  40,  40,  60,
     94, 119,  25,  64,  15,  78,  57,  48,  64,  46,  44,  11, 183,  28,  28,  76,
     82,  17,  76, 110,  23, 118, 116, 130,  85,  82,  13,  16,  43, 117,  67,  17,
     31,  84,  14,  14,  32, 103,  12,  41, 142,  51,  62,  61,  40,  17,  91, 143,
     41,  43,  95,  29,  13,  63,  13,  60,  21, 120,  98,  25, 133,  71,  26,  92,
     69, 104,  46,  17,  74,  58,  15,  56, 139,  19,  90, 125, 127, 118,  20, 115,
     91,  16,  13,  13,  57, 187,  39,  25,  49,  81,  15,  95,  11,  46,  10,  32,
     15,  11,  52,  54, 105,  13,  43,  17, 122,  14,  14,  19,  55,  32,  33,  29,
     38,  89,  73,  21,  60,  11,  11,  13,  55,  22,  13, 151,  15,  26,  57, 137,
    112,  17,  13,  88,  23,  23, 149,  13,  14,  84,  51,  83,  75,  11,  93,  63,
     79,  91,  25, 117,  15,  13,  21, 101,  46,  12,  37,   9, 142,  18,  86,  64,
    137,  18,  58,  19,  47,  61,  11,  12,  29,  34,  28,  37,  13,  11,  83,  14,
     63,  28,  50, 143,  37,  36,  54,  16, 153,  22,  19,  23,  73,  67, 178,  29,
     31,  31, 154, 150,  65,  44,  14,  37,  45,  15,  89,  12,  16,  89,  99,  14,
};
static __device__ const uint8_t batched_cb8d[128] = {
    108,  42,  40, 102,  42,  44,  47,  44,  95,  38,  33,  28,  37,  38,  34,  34,
     45,  46, 124,  43,  45,  44,  45,  31,  38,  58,  59, 137,  42,  37,  59,  53,
     41,  46,  46, 106,  80, 103,  43,  49,  47, 113,  44,  42,  48,  47,  45, 101,
     43, 123,  44,  45,  45,  45,  45,  29,  44,  45,  45,  41, 124,  44,  46,  44,
     46,  33,  30,  44,  46,  43,  45, 122, 139,  58,  64,  36,  56,  56,  54,  56,
     43,  45,  45,  37,  40, 123,  45,  43,  32,  33,  34,  84,  38,  36,  30,  34,
     56,  52,  53,  51,  56,  61, 141,  52,  43,  40, 105,  47,  43,  48,  45, 104,
     36,  36,  37,  37,  36,  33,  99,  37,  26,  35,  37,  24,  36,  36,  27,  37,
};

// A quad owns two rows and 64 K columns per lane. Both MMA operands use
// the same K permutation: one vector of eight per lane, two MMAs per vector.
// A warp of producers reads 32 contiguous vectors. XOR the quad and token
// into the bank index so consumers can read four vectors 64 columns apart.
__device__ __forceinline__ int stage_col(int token, int vec) {
    return vec ^ (vec >> 3) ^ ((token & 1) << 2);
}

__device__ __forceinline__ uint32_t round_pair(float a, float b) {
    uint32_t v;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(v) : "f"(b), "f"(a));
    return v;
}

// Each iteration consumes one 256-column scale block. Decode just the
// current two rows x eight columns per lane, not a 64-register weight panel.
template<int Tiles>
__device__ __forceinline__ void down_chunk(
    const uint8_t* bytes, const uint8_t* scales, const uint2* table,
    int row, int c, const uint4 (*stage)[32], float (&acc)[Tiles][4]) {
    constexpr int Stride = 48, Chunks = 16;
    int q = threadIdx.x % 32 / 4, pair = threadIdx.x % 4;
    uint32_t codes[2];
    uint2 signs[2];
    float sc[2];
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        int index = (row + r * 8) * Chunks + c;
        const uint8_t* w = bytes + index * Stride;
        sc[r] = half_scale(scales + index * 2);
        codes[r] = load_weight_word(w + pair * 4);
        asm("ld.global.nc.L2::256B.v2.u32 {%0,%1}, [%2];"
            : "=r"(signs[r].x), "=r"(signs[r].y) : "l"(w + 16 + pair * 8));
    }
    float partial[Tiles][4] = {};
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        uint4 a[2];
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            unsigned s = ((k < 4 ? signs[r].x : signs[r].y) >> (8 * (k % 4))) & 255;
            int idx = (codes[r] >> (k * 4)) & 15;
            uint2 lo = table[idx], hi = table[16 + idx];
            a[r] = make_uint4(apply_pair_signs<0>(lo.x, s), apply_pair_signs<1>(lo.y, s),
                              apply_pair_signs<2>(hi.x, s), apply_pair_signs<3>(hi.y, s));
        }
        #pragma unroll
        for (int i = 0; i < Tiles; ++i) {
            uint4 b = stage[i * 8 + q][stage_col(q, pair * 8 + k)];
            grouped_mma(partial[i], a[0].x, a[1].x, a[0].y, a[1].y, b.x, b.y);
            grouped_mma(partial[i], a[0].z, a[1].z, a[0].w, a[1].w, b.z, b.w);
        }
    }
    #pragma unroll
    for (int i = 0; i < Tiles; ++i) {
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            acc[i][j] = fmaf(partial[i][j], sc[j / 2], acc[i][j]);
    }
}

__device__ __forceinline__ void init_down_table(uint2* table) {
    int tid = threadIdx.x;
    if (tid < 32) {
        const uint8_t* cb = batched_cb8d + tid * 4;
        int idx = tid / 2 + (tid % 2) * 16;
        table[idx] = make_uint2(packed_pair(cb[0] / 64.f, cb[1] / 64.f),
                                packed_pair(cb[2] / 64.f, cb[3] / 64.f));
    }
}

template<int Tiles, class Input>
__device__ __forceinline__ void stage_down(const Input* h, const int (&slot)[Tiles],
                                           int c, uint4 (*stage)[32]) {
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    #pragma unroll
    for (int i = 0; i < Tiles; ++i) {
        const Input* p = h + (size_t)slot[i] * 4096 + c * 256 + lane * 8;
        uint4* dst = &stage[i * 8 + warp][stage_col(warp, lane)];
        if constexpr (sizeof(Input) == 2) {
            asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;"
                         :: "r"((uint32_t)__cvta_generic_to_shared(dst)), "l"(p) : "memory");
        } else {
            float4 a, b;
            load_eight(p, a, b);
            *dst = make_uint4(round_pair(a.x, a.y), round_pair(a.z, a.w),
                              round_pair(b.x, b.y), round_pair(b.z, b.w));
        }
    }
    if constexpr (sizeof(Input) == 2) asm volatile("cp.async.commit_group;" ::: "memory");
}

struct DownSlots {
    float* slots;

    __device__ __forceinline__ void store(int slot, int row, float lo, float hi) const {
        float* dst = slots + (size_t)slot * 768 + row;
        dst[0] = lo;
        dst[8] = hi;
    }
};

struct DownQ39 {
    const int* tok_ids;
    unsigned long long* acc;

    // Match moe_scatter_add_slots_i64_kernel: round the already weighted
    // FP32 value, ties away from zero, then add modulo 2^64.
    __device__ __forceinline__ static void add(unsigned long long* dst, float v) {
        long long q = llroundf(v * 16777216.0f);
        asm volatile("red.relaxed.gpu.global.add.u64 [%0], %1;"
                     :: "l"(dst), "l"((unsigned long long)q) : "memory");
    }

    __device__ __forceinline__ void store(int slot, int row, float lo, float hi) const {
        int token = tok_ids[slot];
        if (token < 0) return;
        unsigned long long* dst = acc + (size_t)token * 768 + row;
        add(dst, lo);
        add(dst + 8, hi);
    }
};

template<int Tiles, class Input, class Output>
__device__ __forceinline__ void down_panel(
    const Input* h, const int* slots, const float* weights, const uint8_t* bytes,
    const uint8_t* scales, const uint2* table, uint4 (*stage)[32], int count, Output out) {
    int warp = threadIdx.x / 32, pair = threadIdx.x % 4;
    int row = blockIdx.x * 128 + warp * 16 + threadIdx.x % 32 / 4;
    // Tail lanes may duplicate the first slot: no MMA mixes token columns.
    int slot[Tiles];
    #pragma unroll
    for (int i = 0; i < Tiles; ++i) slot[i] = slots[min(i * 8 + warp, count - 1)];
    float acc[Tiles][4] = {};
    stage_down(h, slot, 0, stage);
    #pragma unroll 1
    for (int c = 0; c < 16; ++c) {
        if constexpr (sizeof(Input) == 2) asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        if (c != 15) stage_down(h, slot, c + 1, stage + ((c + 1) & 1) * 32);
        down_chunk<Tiles>(bytes, scales, table, row, c, stage + (c & 1) * 32, acc);
    }
    #pragma unroll
    for (int i = 0; i < Tiles; ++i) {
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            int t = i * 8 + 2 * pair + j;
            if (t < count) {
                out.store(slots[t], row, weights[t] * acc[i][j], weights[t] * acc[i][j + 2]);
            }
        }
    }
}

template<class Input, class Output>
__device__ __forceinline__ void down_batch(
    const Input* h, const int* slots, const float* weights, const uint64_t* records,
    const int* offsets, const int* lengths, uint64_t wo, uint64_t so, int groups, Output out) {
    int g = blockIdx.y;
    if (g >= groups || lengths[g] <= blockIdx.z * 32) return;
    __shared__ uint2 table[32];
    __shared__ uint4 stage[64][32];
    init_down_table(table);
    const uint8_t* rec = reinterpret_cast<const uint8_t*>(records[g]);
    for (int t = blockIdx.z * 32; t < lengths[g]; t += gridDim.z * 32) {
        int off = offsets[g] + t, count = min(32, lengths[g] - t);
        if (count <= 8)
            down_panel<1>(h, slots + off, weights + off, rec + wo, rec + so, table, stage, count, out);
        else if (count <= 16)
            down_panel<2>(h, slots + off, weights + off, rec + wo, rec + so, table, stage, count, out);
        else
            down_panel<4>(h, slots + off, weights + off, rec + wo, rec + so, table, stage, count, out);
    }
}

// Pack adjacent token columns of one MMA fragment. The two rounding
// points (before and after squaring) are identical to moe_activate.
__device__ __forceinline__ uint32_t activate_pair(float a, float b) {
    uint32_t v;
    asm("cvt.rn.relu.bf16x2.f32 %0, %1, %2;" : "=r"(v) : "f"(moe_clamp(b)), "f"(moe_clamp(a)));
    asm("mul.rn.bf16x2 %0, %0, %0;" : "+r"(v));
    return v;
}

// A hidden row keeps one FP32 scale for each of the 16 rotated blocks.
// Fold the codebook's conversion (integer / 64 -> signed byte) into it.
// One warp produces a 256-element hidden block. The scale already includes
// the W2 centroid's 141/64 maximum, leaving an integer dot and a single FFMA.
struct HiddenS8 {
    uint2 digits[16][32];
    float scale[16];
};
static_assert(sizeof(HiddenS8) == 4160);

__device__ __forceinline__ unsigned pack_s8(float4 a, float inv) {
    constexpr float bias = 0x1.8p23f;
    unsigned x = __float_as_uint(fmaf(a.x, inv, bias));
    unsigned y = __float_as_uint(fmaf(a.y, inv, bias));
    unsigned z = __float_as_uint(fmaf(a.z, inv, bias));
    unsigned w = __float_as_uint(fmaf(a.w, inv, bias));
    return __byte_perm(__byte_perm(x, y, 0x5410), __byte_perm(z, w, 0x5410), 0x6420);
}

__device__ __forceinline__ void store_hidden_s8(HiddenS8& out, float (&v)[8], int lane) {
    float4 a = make_float4(v[0], v[1], v[2], v[3]);
    float4 b = make_float4(v[4], v[5], v[6], v[7]);
    float peak = vq_absmax(a, b);
    float inv = __fdividef(127.f, fmaxf(peak, 1.e-20f));
    out.digits[blockIdx.x][lane] = make_uint2(pack_s8(a, inv), pack_s8(b, inv));
    if (!lane) out.scale[blockIdx.x] = peak * (141.f / (127.f * 127.f * 64.f));
}

template<int Tiles, class Output>
__device__ __forceinline__ void finish_w1(
    float (&acc)[Tiles][4], uint4 (*stage)[32], const int* slots, int count, Output* out) {
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    // The last MMA barrier releases stage. Each transposed 8x8 matrix
    // gives one contiguous 16-byte vector per token for the warp FWHT.
    #pragma unroll
    for (int i = 0; i < Tiles; i += 2) {
        int token = i * 8 + (lane & 7) + (Tiles == 1 ? 0 : (lane >> 4) * 8);
        int vec = (2 * warp + ((lane >> 3) & 1)) ^ (lane & 7);
        unsigned address = __cvta_generic_to_shared(&stage[token][vec]);
        uint32_t a = activate_pair(acc[i][0], acc[i][1]);
        uint32_t b = activate_pair(acc[i][2], acc[i][3]);
        if constexpr (Tiles == 1) {
            asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0], {%1,%2};"
                         :: "r"(address), "r"(a), "r"(b) : "memory");
        } else {
            uint32_t c = activate_pair(acc[i + 1][0], acc[i + 1][1]);
            uint32_t d = activate_pair(acc[i + 1][2], acc[i + 1][3]);
            asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1,%2,%3,%4};"
                         :: "r"(address), "r"(a), "r"(b), "r"(c), "r"(d) : "memory");
        }
    }
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < Tiles; i += 2) {
        int t = i * 8 + warp;
        // Keep every warp converged through the shuffles, including tails.
        uint4 words = stage[Tiles == 1 ? (t & 7) : t][lane ^ (warp & 7)];
        float4 lo = unpack_four(words.x, words.y), hi = unpack_four(words.z, words.w);
        float v[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
        warp_fwht_256(v, lane);
        if (t < count) {
            if constexpr (std::is_same_v<Output, HiddenS8>) {
                store_hidden_s8(out[slots[t]], v, lane);
            } else {
                Output* dst = out + (size_t)slots[t] * 4096 + blockIdx.x * 256 + lane * 8;
                if constexpr (sizeof(Output) == 2) {
                    *reinterpret_cast<uint4*>(dst) = make_uint4(round_pair(v[0], v[1]), round_pair(v[2], v[3]),
                                                                round_pair(v[4], v[5]), round_pair(v[6], v[7]));
                } else {
                    asm volatile("st.global.v8.f32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};"
                                 :: "l"(dst), "f"(v[0]), "f"(v[1]), "f"(v[2]), "f"(v[3]),
                                    "f"(v[4]), "f"(v[5]), "f"(v[6]), "f"(v[7]) : "memory");
                }
            }
        }
    }
    __syncthreads();
}

__device__ __forceinline__ void vq_imma(int (&acc)[4], uint4 w, uint32_t x, uint32_t y) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+r"(acc[0]), "+r"(acc[1]), "+r"(acc[2]), "+r"(acc[3])
        : "r"(w.x), "r"(w.y), "r"(w.z), "r"(w.w), "r"(x), "r"(y));
}

// In a wide union, each token feeds ten experts and sixteen row CTAs
// per expert. Quantize the three rotated blocks once on the way from
// dense scratch to the union input. The padding keeps vector loads aligned.
struct PackedW1 {
    uint4 digits[3][32];
    float2 scale[3];
};
static_assert(sizeof(PackedW1) <= 768 * sizeof(float));

template<bool Rotate = false, class Input>
__device__ __forceinline__ uint4 pack_w1_block(const Input* p, float2& scale) {
    float4 a, b;
    if constexpr (sizeof(Input) == 2) {
        uint4 v = *reinterpret_cast<const uint4*>(p);
        a = unpack_four(v.x, v.y);
        b = unpack_four(v.z, v.w);
        if constexpr (Rotate) {
            float r[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
            warp_fwht_256(r, threadIdx.x % 32);
            a = make_float4(r[0], r[1], r[2], r[3]);
            b = make_float4(r[4], r[5], r[6], r[7]);
        }
    } else {
        load_eight(p, a, b);
    }
    float peak = vq_absmax(a, b);
    float inv = __fdividef(32512.f, fmaxf(peak, 1.e-20f));
    uint2 lo = vq_quantize(a, inv), hi = vq_quantize(b, inv);
    // Center the omitted parity term using this token's low bytes.
    int total = __dp4a((int)hi.y, 0x01010101, __dp4a((int)lo.y, 0x01010101, 0));
    int sum = __reduce_add_sync(0xffffffffu, total);
    scale = make_float2(peak * (1.f / (32512.f * 64.f)), -0.5f * sum);
    return make_uint4(lo.x, hi.x, lo.y, hi.y);
}

template<class Input>
__device__ __forceinline__ void pack_w1(const Input* x, PackedW1* packed, int rows) {
    int t = (blockIdx.x * 256 + threadIdx.x) / 32;
    if (t >= rows * 3) return;
    int lane = threadIdx.x % 32;
    float2 scale;
    packed[t / 3].digits[t % 3][lane] =
        pack_w1_block<sizeof(Input) == 2>(x + t * 256 + lane * 8, scale);
    if (lane == 0) packed[t / 3].scale[t % 3] = scale;
}

extern "C" __global__ void moe_pack_w1_kernel(const float* rotated, PackedW1* packed, int rows) {
    pack_w1(rotated, packed, rows);
}

// Wide groups retain the BF16 down projection, not a full FP32 rotation.
extern "C" __global__ void moe_rotate_pack_w1_kernel(
    const uint16_t* x, PackedW1* packed, int rows) {
    pack_w1(x, packed, rows);
}

// Each 260-byte block has two coalesced planes. Avoid an unaligned
// vector access on alternate blocks while retaining a 780-byte row.
struct A8Block {
    uint32_t lo[32], hi[32];
    float scale;
};
static_assert(sizeof(A8Block) == 260);

extern "C" __global__ void moe_rotate_pack_w1_a8_kernel(
    const uint16_t* x, A8Block* packed, int rows) {
    int t = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (t >= rows * 3) return;
    uint4 u = reinterpret_cast<const uint4*>(x)[t * 32 + lane];
    float4 a = unpack_four(u.x, u.y), b = unpack_four(u.z, u.w);
    float v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    warp_fwht_256(v, lane);
    a = make_float4(v[0], v[1], v[2], v[3]);
    b = make_float4(v[4], v[5], v[6], v[7]);
    float peak = vq_absmax(a, b);
    float inv = __fdividef(127.f, fmaxf(peak, 1.e-20f));
    packed[t].lo[lane] = pack_s8(a, inv);
    packed[t].hi[lane] = pack_s8(b, inv);
    // Include the scale for the 4D codebook (maximum magnitude 193).
    if (!lane) packed[t].scale = peak * (193.f / (127.f * 127.f * 64.f));
}

template<int Max>
__device__ __forceinline__ uint2 signed_centroid(const uint8_t* p) {
    unsigned pos = 0, neg = 0;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        unsigned a = (p[j] * 127u + Max / 2) / Max;
        pos |= a << (j * 8);
        neg |= ((0u - a) & 255u) << (j * 8);
    }
    return make_uint2(pos, neg);
}

template<int Tiles, class Input, class Output>
__device__ __forceinline__ void up_panel(
    const Input* x, const int* ids, const int* slots, const uint8_t* bytes, const uint8_t* scales,
    const uint2* table, uint4 (*stage)[32], int count, Output* out) {
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    int q = lane / 4, pair = lane % 4;
    int row = blockIdx.x * 256 + warp * 16 + q;
    __shared__ float norm[Tiles == 8 ? 64 : 32], correction[32];
    // Packed panels have room for both token indices in registers. Keep
    // shared staging for the inline quantizer's higher register pressure.
    constexpr bool A8 = std::is_same_v<Input, A8Block>;
    constexpr bool Packed = std::is_same_v<Input, PackedW1> || A8;
    auto bytes8 = reinterpret_cast<uint2 (*)[32]>(stage);
    __shared__ int dest[Tiles == 8 ? 64 : 32], input_id[32];
    if (threadIdx.x < count) dest[threadIdx.x] = slots[threadIdx.x];
    int id0, id1;
    if constexpr (Packed && Tiles <= 4) {
        id0 = ids[min(warp, count - 1)];
        id1 = Tiles == 4 ? ids[min(warp + 16, count - 1)] : id0;
    } else if constexpr (Tiles == 4) {
        if (threadIdx.x < 32) input_id[threadIdx.x] = ids[min(int(threadIdx.x), count - 1)];
        __syncthreads();
    }
    float acc[Tiles][4] = {};
    #pragma unroll 1
    for (int c = 0; c < 3; ++c) {
        #pragma unroll
        for (int t = warp; t < Tiles * 8; t += 16) {
            float2 scale;
            uint4 digits;
            if constexpr (A8) {
                int id = Tiles == 8 ? ids[min(t, count - 1)] : (t < 16 ? id0 : id1);
                const A8Block& block = x[3 * id + c];
                if (!lane) norm[t] = block.scale;
                bytes8[t][lane ^ (lane >> 3) ^ ((t & 3) << 2)] = make_uint2(block.lo[lane], block.hi[lane]);
                continue;
            } else if constexpr (Packed) {
                int id = t < 16 ? id0 : id1;
                scale = x[id].scale[c];
                digits = x[id].digits[c][lane];
            } else {
                int id = Tiles == 4 ? input_id[t] : ids[min(t, count - 1)];
                digits = pack_w1_block(x + (size_t)id * 768 + c * 256 + lane * 8, scale);
            }
            if (lane == 0) {
                correction[t] = scale.y;
                norm[t] = scale.x;
            }
            stage[t][stage_col(t, lane)] = digits;
        }

        uint4 codes[2];
        uint2 signs[2];
        float sc[2];
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            int index = (row + r * 8) * 3 + c;
            const uint8_t* w = bytes + index * 96;
            codes[r] = reinterpret_cast<const uint4*>(w)[pair];
            signs[r] = reinterpret_cast<const uint2*>(w + 64)[pair];
            sc[r] = half_scale(scales + index * 2);
        }
        __syncthreads();

        // Keep the two cross products in one accumulator. Both have
        // coefficient 2 in the expansion above, saving four regs per tile.
        int high[Tiles][4] = {}, low[Tiles][4] = {};
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            uint4 a, b;
            #pragma unroll
            for (int r = 0; r < 2; ++r) {
                unsigned s = ((k < 4 ? signs[r].x : signs[r].y) >> (8 * (k % 4))) & 255;
                unsigned ix = reinterpret_cast<const uint32_t*>(&codes[r])[k / 2] >> (16 * (k % 2));
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    unsigned code = (ix >> (8 * j)) & 255, sign = (s >> (4 * j)) & 15;
                    if constexpr (A8) {
                        // All magnitudes are nonzero, so adding one to inverted
                        // bytes cannot carry into a neighboring centroid lane.
                        unsigned mag = reinterpret_cast<const unsigned*>(table)[code];
                        unsigned mask;
                        asm("prmt.b32 %0, %1, 0, 0xba98;" : "=r"(mask) : "r"(sign * 0x10204080u));
                        unsigned w = (mag ^ mask) + (mask & 0x01010101u);
                        reinterpret_cast<unsigned*>(&a)[j * 2 + r] = w;
                    } else {
                        uint2 w = vq_signed_digits(table[code], sign);
                        reinterpret_cast<unsigned*>(&a)[j * 2 + r] = w.x;
                        reinterpret_cast<unsigned*>(&b)[j * 2 + r] = w.y;
                    }
                }
            }
            #pragma unroll
            for (int i = 0; i < Tiles; ++i) {
                if constexpr (A8) {
                    uint2 z = bytes8[i * 8 + q][(pair * 8 + k) ^ pair ^ ((q & 3) << 2)];
                    vq_imma(high[i], a, z.x, z.y);
                } else {
                    uint4 z = stage[i * 8 + q][stage_col(q, pair * 8 + k)];
                    vq_imma(high[i], a, z.x, z.y);
                    vq_imma(low[i], a, z.z, z.w);
                    vq_imma(low[i], b, z.x, z.y);
                }
            }
        }
        #pragma unroll
        for (int i = 0; i < Tiles; ++i) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int t = i * 8 + 2 * pair + j % 2;
                // Multiplication by two commutes with INT32 -> FP32
                // rounding here. Fold it into the packed path's FFMA.
                float sum = A8 ? float(high[i][j]) : Packed
                    ? float(high[i][j] * 256 + low[i][j]) * 2.f + correction[t]
                    : float(high[i][j] * 512 + low[i][j] * 2) + correction[t];
                acc[i][j] = fmaf(sum, sc[j / 2] * norm[t], acc[i][j]);
            }
        }
        __syncthreads();
    }
    finish_w1(acc, stage, dest, count, out);
}

template<int Width = 32, class Input, class Output>
__device__ __forceinline__ void up_batch(
    const Input* x, const int* ids, const int* slots, const uint64_t* records,
    const int* offsets, const int* lengths, uint64_t so, int groups, Output* out) {
    int g = blockIdx.y;
    constexpr bool A8 = std::is_same_v<Input, A8Block>;
    static_assert(Width == 32 || (A8 && Width == 64));
    if (g >= groups || lengths[g] <= blockIdx.z * Width) return;
    __shared__ uint2 table[A8 ? 128 : 256];
    __shared__ uint4 stage[Width][32];
    if (threadIdx.x < 256) {
        const uint8_t* p = batched_cb4d + threadIdx.x * 4;
        if constexpr (A8) {
            uint2 entry = signed_centroid<193>(p);
            reinterpret_cast<unsigned*>(table)[threadIdx.x] = entry.x;
        } else {
            table[threadIdx.x] = vq_halves(p);
        }
    }
    const uint8_t* rec = reinterpret_cast<const uint8_t*>(records[g]);
    for (int t = blockIdx.z * Width; t < lengths[g]; t += gridDim.z * Width) {
        int off = offsets[g] + t, count = min(Width, lengths[g] - t);
        if constexpr (Width == 64) {
            // Each expanded weight fragment feeds eight IMMA instructions.
            if (count > 32) {
                up_panel<8>(x, ids + off, slots + off, rec, rec + so, table, stage, count, out);
                continue;
            }
        }
        if (count <= 8)
            up_panel<1>(x, ids + off, slots + off, rec, rec + so, table, stage, count, out);
        else if (count <= 16)
            up_panel<2>(x, ids + off, slots + off, rec, rec + so, table, stage, count, out);
        else
            up_panel<4>(x, ids + off, slots + off, rec, rec + so, table, stage, count, out);
    }
}

extern "C" __global__ void __launch_bounds__(512) moe_w1_absvq4d256_batched_kernel(
    const uint16_t* z_rot_all, const int32_t* tok_ids, const int32_t* slot_ids,
    const uint64_t* rec_ptrs, const int32_t* group_offs, const int32_t* group_lens,
    uint64_t w1_scale_off, int num_groups, float* h_slots_out) {
    up_batch(z_rot_all, tok_ids, slot_ids, rec_ptrs, group_offs, group_lens,
             w1_scale_off, num_groups, h_slots_out);
}

// Direct path for ScratchLayout::moe_z_rot, which is F32, not BF16.
extern "C" __global__ void __launch_bounds__(512) moe_w1_absvq4d256_batched_f32_kernel(
    const float* z_rot_all, const int32_t* tok_ids, const int32_t* slot_ids,
    const uint64_t* rec_ptrs, const int32_t* group_offs, const int32_t* group_lens,
    uint64_t w1_scale_off, int num_groups, float* h_slots_out) {
    up_batch(z_rot_all, tok_ids, slot_ids, rec_ptrs, group_offs, group_lens,
             w1_scale_off, num_groups, h_slots_out);
}

extern "C" __global__ void __launch_bounds__(512) moe_w1_absvq4d256_batched_bf16_kernel(
    const float* z_rot_all, const int32_t* tok_ids, const int32_t* slot_ids,
    const uint64_t* rec_ptrs, const int32_t* group_offs, const int32_t* group_lens,
    uint64_t w1_scale_off, int num_groups, uint16_t* h_slots_out) {
    up_batch(z_rot_all, tok_ids, slot_ids, rec_ptrs, group_offs, group_lens,
             w1_scale_off, num_groups, h_slots_out);
}

extern "C" __global__ void __launch_bounds__(512) moe_w1_packed_kernel(
    const PackedW1* x, const int32_t* tok_ids, const int32_t* slot_ids,
    const uint64_t* rec_ptrs, const int32_t* group_offs, const int32_t* group_lens,
    uint64_t w1_scale_off, int num_groups, uint16_t* h_slots_out) {
    up_batch(x, tok_ids, slot_ids, rec_ptrs, group_offs, group_lens,
             w1_scale_off, num_groups, h_slots_out);
}

// BF16 rotated input and BF16 h_slots output (grouped-prefill compact buffer).
extern "C" __global__ void __launch_bounds__(512) moe_w1_absvq4d256_batched_bf16in_bf16_kernel(
    const uint16_t* z_rot_all, const int32_t* tok_ids, const int32_t* slot_ids,
    const uint64_t* rec_ptrs, const int32_t* group_offs, const int32_t* group_lens,
    uint64_t w1_scale_off, int num_groups, uint16_t* h_slots_out) {
    up_batch(z_rot_all, tok_ids, slot_ids, rec_ptrs, group_offs, group_lens,
             w1_scale_off, num_groups, h_slots_out);
}

// Native m16n8k64 accepts packed E2M1 on both sides. Four residual digits
// cost four MMAs but avoid both padding the weights and quantizing the
// activations to the precision of a single FP4 (or FP8) value.
__device__ __forceinline__ uint32_t mx_pack(uint4& x, bool residual) {
    uint32_t bits;
    asm("{ .reg .b8 a,b,c,d;"
        "cvt.rn.satfinite.e2m1x2.bf16x2 a, %1;"
        "cvt.rn.satfinite.e2m1x2.bf16x2 b, %2;"
        "cvt.rn.satfinite.e2m1x2.bf16x2 c, %3;"
        "cvt.rn.satfinite.e2m1x2.bf16x2 d, %4;"
        "mov.b32 %0, {a,b,c,d}; }"
        : "=r"(bits) : "r"(x.x), "r"(x.y), "r"(x.z), "r"(x.w));
    if (residual) {
        uint4 w;
        asm("{ .reg .b8 a,b,c,d; mov.b32 {a,b,c,d}, %4;"
            "cvt.rn.bf16x2.e2m1x2 %0, a; cvt.rn.bf16x2.e2m1x2 %1, b;"
            "cvt.rn.bf16x2.e2m1x2 %2, c; cvt.rn.bf16x2.e2m1x2 %3, d; }"
            : "=r"(w.x), "=r"(w.y), "=r"(w.z), "=r"(w.w) : "r"(bits));
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            uint32_t& v = reinterpret_cast<uint32_t*>(&x)[i];
            asm("sub.rn.bf16x2 %0, %0, %1;" : "+r"(v) : "r"(reinterpret_cast<uint32_t*>(&w)[i]));
            asm("mul.rn.bf16x2 %0, %0, %1;" : "+r"(v) : "r"(0x41004100u));
        }
    }
    return bits;
}

__device__ __forceinline__ uint4 mx_input(uint4 x, uint32_t& scale) {
    uint32_t peak2 = 0;
    #pragma unroll
    for (int j = 0; j < 4; ++j)
        asm("max.bf16x2 %0, %0, %1;" : "+r"(peak2)
            : "r"(reinterpret_cast<uint32_t*>(&x)[j] & 0x7fff7fffu));
    unsigned peak = max(peak2 >> 16, peak2 & 0xffffu);
    peak = max(peak, __shfl_xor_sync(0xffffffffu, peak, 1));
    peak = max(peak, __shfl_xor_sync(0xffffffffu, peak, 2));
    // Normalize to [2,4): max rounding error is 1/2. Each residual
    // consequently fits in [-4,4] after shifting the exponent by three.
    scale = max(10, int(peak >> 7) - 1);
    uint32_t inv = (254u - scale) * 0x00800080u;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint32_t& v = reinterpret_cast<uint32_t*>(&x)[j];
        asm("mul.rn.bf16x2 %0, %0, %1;" : "+r"(v) : "r"(inv));
    }
    uint4 b;
    b.x = mx_pack(x, true);
    b.y = mx_pack(x, true);
    b.z = mx_pack(x, true);
    b.w = mx_pack(x, false);
    return b;
}

template<int Tiles, class Output>
__device__ __forceinline__ void mx_panel(
    const uint16_t* z, const int* ids, const int* slots, const uint8_t* bytes,
    const uint8_t* scales, uint4 (*stage)[32], uint32_t (*bs)[8], int count, Output* out) {
    __shared__ int dest[64];
    if (threadIdx.x < count) dest[threadIdx.x] = slots[threadIdx.x];
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    int q = lane / 4, pair = lane % 4;
    int row = blockIdx.x * 256 + warp * 16 + q;
    float acc[Tiles][4] = {};
    #pragma unroll 1
    for (int c = 0; c < 3; ++c) {
        #pragma unroll
        for (int t = warp; t < Tiles * 8; t += 16) {
            int id = ids[min(t, count - 1)];
            uint4 x = reinterpret_cast<const uint4*>(z + (size_t)id * 768 + c * 256)[lane];
            uint32_t scale;
            stage[t][lane ^ ((t & 1) * 4)] = mx_input(x, scale);
            if (!pair) bs[t][q] = scale;
        }
        // Lanes 0 and 1 supply the scales for the two rows of their quad.
        uint2 sa = *reinterpret_cast<const uint2*>(scales + (row + 8 * (pair & 1)) * 24 + c * 8);
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int col = c * 32 + k * 8 + pair;
            const uint32_t* w = reinterpret_cast<const uint32_t*>(bytes) + row * 96 + col;
            uint32_t a[4] = {load_weight_word(w), load_weight_word(w + 8 * 96),
                             load_weight_word(w + 4), load_weight_word(w + 8 * 96 + 4)};
            uint32_t as = (k < 2 ? sa.x : sa.y) >> (16 * (k % 2));
            #pragma unroll
            for (int i = 0; i < Tiles; ++i) {
                int t = i * 8 + q;
                int j = (k * 8 + pair) ^ ((q & 1) * 4);
                uint4 lo = stage[t][j], hi = stage[t][j ^ 4];
                uint2 sv = reinterpret_cast<const uint2*>(bs[t])[k];
                uint32_t sb = sv.x | (sv.y << 8);
                mma_mxf4_dev(acc[i], a, lo.x, hi.x, as, sb);
                mma_mxf4_dev(acc[i], a, lo.y, hi.y, as, sb - 0x0303);
                mma_mxf4_dev(acc[i], a, lo.z, hi.z, as, sb - 0x0606);
                mma_mxf4_dev(acc[i], a, lo.w, hi.w, as, sb - 0x0909);
            }
        }
        __syncthreads();
    }
    finish_w1(acc, stage, dest, count, out);
}

template<class Output>
__device__ __forceinline__ void mx_batch(
    const uint16_t* x, const int* ids, const int* slots, const uint64_t* records,
    const int* offsets, const int* lengths, uint64_t so, int groups, Output* out) {
    int g = blockIdx.y;
    if (g >= groups || lengths[g] <= blockIdx.z * 64) return;
    __shared__ uint4 stage[64][32];
    __shared__ __align__(8) uint32_t bs[64][8];
    const uint8_t* rec = reinterpret_cast<const uint8_t*>(records[g]);
    for (int t = blockIdx.z * 64; t < lengths[g]; t += gridDim.z * 64) {
        int off = offsets[g] + t, count = min(64, lengths[g] - t);
        if (count <= 8)
            mx_panel<1>(x, ids + off, slots + off, rec, rec + so, stage, bs, count, out);
        else if (count <= 16)
            mx_panel<2>(x, ids + off, slots + off, rec, rec + so, stage, bs, count, out);
        else if (count <= 32)
            mx_panel<4>(x, ids + off, slots + off, rec, rec + so, stage, bs, count, out);
        else
            mx_panel<8>(x, ids + off, slots + off, rec, rec + so, stage, bs, count, out);
    }
}

extern "C" __global__ void __launch_bounds__(512) moe_w1_mxfp4_batched_bf16_kernel(
    const uint16_t* z_all, const int32_t* tok_ids, const int32_t* slot_ids,
    const uint64_t* rec_ptrs, const int32_t* group_offs, const int32_t* group_lens,
    uint64_t w1_scale_off, int num_groups, uint16_t* h_slots_out) {
    mx_batch(z_all, tok_ids, slot_ids, rec_ptrs, group_offs, group_lens,
             w1_scale_off, num_groups, h_slots_out);
}

extern "C" __global__ void __launch_bounds__(512) moe_w1_mxfp4_batched_kernel(
    const uint16_t* z_all, const int32_t* tok_ids, const int32_t* slot_ids,
    const uint64_t* rec_ptrs, const int32_t* group_offs, const int32_t* group_lens,
    uint64_t w1_scale_off, int num_groups, float* h_slots_out) {
    mx_batch(z_all, tok_ids, slot_ids, rec_ptrs, group_offs, group_lens,
             w1_scale_off, num_groups, h_slots_out);
}

__device__ __forceinline__ void down8(
    const HiddenS8* h, const int* slots, const float* weights, const uint64_t* records,
    const int* offsets, const int* lengths, uint64_t wo, uint64_t so, int groups, DownQ39 out) {
    int g = blockIdx.y, tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    if (g >= groups || lengths[g] <= blockIdx.z * 64) return;
    int q = lane / 4, pair = lane % 4;
    int row = blockIdx.x * 128 + warp * 16 + q;
    const uint8_t* rec = reinterpret_cast<const uint8_t*>(records[g]);
    __shared__ uint32_t lut[2][16][16];
    // Alternating stages let the next K tile load while other warps still
    // read this one. The barrier for c+1 releases stage c for use at c+2.
    __shared__ uint2 stage[2][64][32];
    // Resolve each indirect slot once per panel, rather than in every
    // output row's integer scatter epilogue. The first K barrier publishes it.
    __shared__ float norm[16][66], router[64];
    __shared__ int token[64];
    // Expand the 128-byte codebook for all 16 possible sign nibbles.
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        const uint8_t* cb = batched_cb8d + (tid % 16) * 8 + j * 4;
        unsigned s = tid / 16;
        lut[j][s][tid % 16] = vq_signed_digits(signed_centroid<141>(cb), s).x;
    }
    for (int t = blockIdx.z * 64; t < lengths[g]; t += gridDim.z * 64) {
        int off = offsets[g] + t, count = min(64, lengths[g] - t);
        if (tid < count) {
            token[tid] = out.tok_ids[slots[off + tid]];
            router[tid] = weights[off + tid];
        }
        // Load all 16 scales per slot contiguously before entering the K loop.
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int n = i * 16 + tid / 16;
            norm[tid % 16][n] = h[slots[off + min(n, count - 1)]].scale[tid % 16];
        }
        int src[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) src[i] = slots[off + min(8 * i + warp, count - 1)];
        float acc[8][4] = {};
        #pragma unroll 1
        for (int c = 0; c < 16; ++c) {
            uint32_t codes[2];
            uint2 signs[2];
            float sc[2];
            #pragma unroll
            for (int r = 0; r < 2; ++r) {
                int index = (row + 8 * r) * 16 + c;
                const uint8_t* w = rec + wo + index * 48;
                codes[r] = load_weight_word(w + 4 * pair);
                signs[r] = reinterpret_cast<const uint2*>(w + 16)[pair];
                sc[r] = half_scale(rec + so + index * 2);
            }
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int n = 8 * i + warp;
                stage[c & 1][n][lane ^ (lane >> 3) ^ ((warp & 3) << 2)] = h[src[i]].digits[c][lane];
            }
            __syncthreads();
            int dot[8][4] = {};
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                uint4 a;
                #pragma unroll
                for (int r = 0; r < 2; ++r) {
                    unsigned s = (k < 4 ? signs[r].x : signs[r].y) >> (8 * (k % 4));
                    int ix = (codes[r] >> (4 * k)) & 15;
                    reinterpret_cast<unsigned*>(&a)[r] = lut[0][s & 15][ix];
                    reinterpret_cast<unsigned*>(&a)[r + 2] = lut[1][(s >> 4) & 15][ix];
                }
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    uint2 b = stage[c & 1][i * 8 + q][(pair * 8 + k) ^ pair ^ ((q & 3) << 2)];
                    vq_imma(dot[i], a, b.x, b.y);
                }
            }
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float scale = sc[j / 2] * norm[c][8 * i + 2 * pair + j % 2];
                    acc[i][j] = fmaf(float(dot[i][j]), scale, acc[i][j]);
                }
            }
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                int n = 8 * i + 2 * pair + j;
                if (n < count) {
                    float w = router[n];
                    DownQ39{token, out.acc}.store(n, row, w * acc[i][j], w * acc[i][j + 2]);
                }
            }
        }
        __syncthreads();
    }
}

extern "C" __global__ void __launch_bounds__(512, 2) moe_w1_a8_s8_kernel(
    const A8Block* x, const int* ids, const int* slots, const uint64_t* recs, const int* offs,
    const int* lens, uint64_t so, int groups, HiddenS8* out) {
    up_batch(x, ids, slots, recs, offs, lens, so, groups, out);
}

extern "C" __global__ void __launch_bounds__(512) moe_w1_a8_s8_wide_kernel(
    const A8Block* x, const int* ids, const int* slots, const uint64_t* recs, const int* offs,
    const int* lens, uint64_t so, int groups, HiddenS8* out) {
    up_batch<64>(x, ids, slots, recs, offs, lens, so, groups, out);
}

extern "C" __global__ void __launch_bounds__(512) moe_w1_mx_s8_kernel(
    const uint16_t* x, const int* ids, const int* slots, const uint64_t* recs, const int* offs,
    const int* lens, uint64_t so, int groups, HiddenS8* out) {
    mx_batch(x, ids, slots, recs, offs, lens, so, groups, out);
}

extern "C" __global__ void __launch_bounds__(256, 2) moe_w2_s8_kernel(
    const HiddenS8* h, const int* slots, const float* weights, const uint64_t* recs,
    const int* offs, const int* lens, uint64_t wo, uint64_t so, int groups, const int* tokens, unsigned long long* z) {
    down8(h, slots, weights, recs, offs, lens, wo, so, groups, DownQ39{tokens, z});
}

extern "C" __global__ void __launch_bounds__(256, 2) moe_w2_absvq8d16_batched_q39_bf16_kernel(
    const uint16_t* h_slots, const int32_t* slot_ids, const float* weights,
    const uint64_t* rec_ptrs, const int32_t* group_offs, const int32_t* group_lens,
    uint64_t w2_weight_off, uint64_t w2_scale_off, int num_groups,
    const int32_t* tok_ids, unsigned long long* z_acc) {
    down_batch(h_slots, slot_ids, weights, rec_ptrs, group_offs, group_lens,
               w2_weight_off, w2_scale_off, num_groups, DownQ39{tok_ids, z_acc});
}

extern "C" __global__ void __launch_bounds__(256, 2) moe_w2_absvq8d16_batched_slots_bf16_kernel(
    const uint16_t* h_slots, const int32_t* slot_ids, const float* weights,
    const uint64_t* rec_ptrs, const int32_t* group_offs, const int32_t* group_lens,
    uint64_t w2_weight_off, uint64_t w2_scale_off, int num_groups, float* z_slots_out) {
    down_batch(h_slots, slot_ids, weights, rec_ptrs, group_offs, group_lens,
               w2_weight_off, w2_scale_off, num_groups, DownSlots{z_slots_out});
}

extern "C" __global__ void __launch_bounds__(256, 2) moe_w2_absvq8d16_batched_slots_kernel(
    const float* h_slots, const int32_t* slot_ids, const float* weights,
    const uint64_t* rec_ptrs, const int32_t* group_offs, const int32_t* group_lens,
    uint64_t w2_weight_off, uint64_t w2_scale_off, int num_groups, float* z_slots_out) {
    down_batch(h_slots, slot_ids, weights, rec_ptrs, group_offs, group_lens,
               w2_weight_off, w2_scale_off, num_groups, DownSlots{z_slots_out});
}

// Each warp computes 16 output rows. MXFP4 uses BF16 inputs directly.
// AbsVQ uses three nonoverlapping BF16 parts of each rotated FP32 input,
// then applies one FP16 row scale per 256 columns after the reduction.
template<bool MX, class Input, class Scale>
__device__ __forceinline__ void grouped_w1(
    const Input* z, const int32_t* ids, const uint8_t* bytes, const Scale* scales,
    const uint8_t* cb, float* out, int T) {
    constexpr int Tiles = 4;
    int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    int group = lane / 4, pair = lane & 3;
    int start = blockIdx.x * 256, row = warp * 16 + group;
    __shared__ uint8_t mx_scales[MX ? 256 : 1][24];
    __shared__ float abs_scales[MX ? 1 : 256][3];
    __shared__ uint2 table[MX ? 1 : 256];
    __shared__ __align__(16) uint32_t parts[MX ? 1 : 3][Tiles * 8][16];
    __shared__ float dots[8][256];
    if constexpr (MX) {
        for (int i = tid; i < 256 * 24; i += 512)
            mx_scales[i / 24][i % 24] = scales[start * 24 + i];
    } else if (tid < 256) {
        const uint8_t* p = cb + tid * 4;
        table[tid] = make_uint2(packed_pair(p[0] / 64.f, p[1] / 64.f),
                                 packed_pair(p[2] / 64.f, p[3] / 64.f));
        #pragma unroll
        for (int c = 0; c < 3; ++c)
            abs_scales[tid][c] = half_scale(reinterpret_cast<const uint8_t*>(scales + (start + tid) * 3 + c));
    }
    uint32_t words[24][2];
    #pragma unroll
    for (int k = 0; k < 24; ++k) {
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            int n = start + row + 8 * r;
            if constexpr (MX) {
                words[k][r] = reinterpret_cast<const uint32_t*>(bytes)[n * 96 + k * 4 + pair];
            } else {
                int vec = (k % 8) * 4 + pair;
                const uint8_t* p = bytes + (n * 3 + k / 8) * 96;
                words[k][r] = reinterpret_cast<const uint16_t*>(p)[vec] | (uint32_t(p[64 + vec]) << 16);
            }
        }
    }
    __syncthreads();
    for (int base = 0; base < T; base += Tiles * 8) {
        int token[Tiles];
        #pragma unroll
        for (int i = 0; i < Tiles; ++i)
            token[i] = ids[min(base + 8 * i + group, T - 1)];
        float acc[Tiles][4] = {}, chunk[Tiles][4] = {};
        #pragma unroll
        for (int k = 0; k < 24; ++k) {
            if constexpr (!MX) {
                // Truncate eight significant bits at a time. The residual
                // is formed in FP32 before extracting the next part.
                int t = tid / 16, col = tid % 16;
                int id = ids[min(base + t, T - 1)];
                float2 x = reinterpret_cast<const float2*>(z + (size_t)id * 768 + k * 32)[col];
                #pragma unroll
                for (int i = 0; i < 3; ++i) {
                    unsigned bits = packed_pair(x.x, x.y);
                    parts[i][t][col] = bits;
                    x.x -= __uint_as_float(bits << 16);
                    x.y -= __uint_as_float(bits & 0xffff0000u);
                }
                __syncthreads();
            }
            uint32_t a[2][4];
            #pragma unroll
            for (int r = 0; r < 2; ++r) {
                uint32_t word;
                // Keep only the compressed words live between token tiles.
                asm volatile("mov.b32 %0, %1;" : "=r"(word) : "r"(words[k][r]));
                if constexpr (MX) {
                    float scale = e8m0_to_f32_dev(mx_scales[row + r * 8][k]);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) a[r][j] = scaled_pair(word >> (8 * j), scale);
                } else {
                    uint2 lo = table[word & 255], hi = table[(word >> 8) & 255];
                    unsigned s = word >> 16;
                    a[r][0] = apply_pair_signs<0>(lo.x, s);
                    a[r][1] = apply_pair_signs<1>(lo.y, s);
                    a[r][2] = apply_pair_signs<2>(hi.x, s);
                    a[r][3] = apply_pair_signs<3>(hi.y, s);
                }
            }
            #pragma unroll
            for (int i = 0; i < Tiles; ++i) {
                if (base + 8 * i >= T) break;
                #pragma unroll
                for (int part = 0; part < (MX ? 1 : 3); ++part) {
                    uint4 x;
                    if constexpr (MX) {
                        const Input* p = z + (size_t)token[i] * 768 + k * 32 + pair * 8;
                        x = *reinterpret_cast<const uint4*>(p);
                    } else {
                        x = reinterpret_cast<const uint4*>(parts[part][i * 8 + group])[pair];
                    }
                    auto& sum = MX ? acc[i] : chunk[i];
                    grouped_mma(sum, a[0][0], a[1][0], a[0][1], a[1][1], x.x, x.y);
                    grouped_mma(sum, a[0][2], a[1][2], a[0][3], a[1][3], x.z, x.w);
                }
                if (!MX && k % 8 == 7) {
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float sc = abs_scales[row + (j / 2) * 8][k / 8];
                        acc[i][j] = fmaf(chunk[i][j], sc, acc[i][j]);
                        chunk[i][j] = 0.f;
                    }
                }
            }
            if constexpr (!MX) __syncthreads();
        }
        #pragma unroll
        for (int i = 0; i < Tiles; ++i) {
            int first = base + 8 * i;
            if (first >= T) break;
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                dots[pair * 2 + j % 2][row + (j / 2) * 8] = moe_activate(acc[i][j]);
            __syncthreads();
            if (warp < 8 && first + warp < T) {
                float v[8];
                #pragma unroll
                for (int j = 0; j < 8; ++j) v[j] = dots[warp][lane * 8 + j];
                warp_fwht_256(v, lane);
                float* dst = out + (size_t)(first + warp) * 4096 + start + lane * 8;
                #pragma unroll
                for (int j = 0; j < 8; ++j) dst[j] = v[j];
            }
            __syncthreads();
        }
    }
}

extern "C" __global__ void __launch_bounds__(512)
moe_w1_absvq4d256_grouped_kernel(
    const float* z_rot_all, const int32_t* tok_ids, const uint8_t* w1_bytes,
    const uint16_t* w1_scales, const uint8_t* cb4d, float* h_out_all, int T) {
    grouped_w1<false>(z_rot_all, tok_ids, w1_bytes, w1_scales, cb4d, h_out_all, T);
}

extern "C" __global__ void __launch_bounds__(512)
moe_w1_mxfp4_grouped_kernel(
    const uint16_t* z_bf16_all, const int32_t* tok_ids, const uint8_t* w1_bytes,
    const uint8_t* w1_scales, float* h_out_all, int T) {
    grouped_w1<true>(z_bf16_all, tok_ids, w1_bytes, w1_scales, nullptr, h_out_all, T);
}

// Eight output rows per block. Keep their signed centroids in registers.
// A single warp owns each destination column across the entire token list,
// so repeated token IDs accumulate in list order within a launch.
extern "C" __global__ void moe_w2_absvq8d16_grouped_accum_kernel(
    const float* h_rot_all, const int32_t* tok_ids, const float* weights,
    const uint8_t* w2_bytes, const uint16_t* w2_scales, const uint8_t* cb8d16,
    float* z_out_all, int T) {
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int first = blockIdx.x * 8, chunk = tid / 16, pair = tid & 15;
    __shared__ uint4 table[16];
    __shared__ float partial[8][8];
    init_w2_table(cb8d16, table);
    uint4 signed_w[8][2];
    float scale[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        int idx = (first + r) * 16 + chunk;
        const uint8_t* p = w2_bytes + idx * 48;
        unsigned codes = p[pair];
        unsigned signs = reinterpret_cast<const uint16_t*>(p + 16)[pair];
        scale[r] = half_scale(reinterpret_cast<const uint8_t*>(w2_scales + idx));
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            uint4 v = table[(codes >> (4 * j)) & 15];
            unsigned s = (signs >> (8 * j)) & 255;
            signed_w[r][j] = make_uint4(apply_pair_signs<0>(v.x, s), apply_pair_signs<1>(v.y, s),
                                         apply_pair_signs<2>(v.z, s), apply_pair_signs<3>(v.w, s));
        }
    }
    for (int t = 0; t < T; ++t) {
        const float* src = h_rot_all + (size_t)t * 4096 + tid * 16;
        float4 x[4];
        load_eight(src, x[0], x[1]);
        load_eight(src + 8, x[2], x[3]);
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            float sum = 0;
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                uint4 v = signed_w[r][j];
                sum += dot4(unpack_four(v.x, v.y), x[2 * j])
                     + dot4(unpack_four(v.z, v.w), x[2 * j + 1]);
            }
            sum = warp_sum(sum * scale[r]);
            if (lane == 0) partial[r][warp] = sum;
        }
        __syncthreads();
        float total = partial[warp][lane & 7];
        #pragma unroll
        for (int d = 4; d; d >>= 1) total += __shfl_down_sync(0xffffffffu, total, d);
        if (lane == 0)
            atomicAdd(z_out_all + (size_t)tok_ids[t] * 768 + first + warp, weights[t] * total);
        __syncthreads();
    }
}

// Non-atomic, slot-indexed variant used by the engine prefill path: each
// routed (token, rank) slot is written exactly once, so results are invariant
// to expert residency and execution order.
extern "C" __global__ void moe_w2_absvq8d16_grouped_slots_kernel(
    const float* h_rot_all, const int32_t* slot_ids, const float* weights,
    const uint8_t* w2_bytes, const uint16_t* w2_scales, const uint8_t* cb8d16,
    float* z_slots, int T) {
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int first = blockIdx.x * 8, chunk = tid / 16, pair = tid & 15;
    __shared__ uint4 table[16];
    __shared__ float partial[8][8];
    init_w2_table(cb8d16, table);
    uint4 signed_w[8][2];
    float scale[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        int idx = (first + r) * 16 + chunk;
        const uint8_t* p = w2_bytes + idx * 48;
        unsigned codes = p[pair];
        unsigned signs = reinterpret_cast<const uint16_t*>(p + 16)[pair];
        scale[r] = half_scale(reinterpret_cast<const uint8_t*>(w2_scales + idx));
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            uint4 v = table[(codes >> (4 * j)) & 15];
            unsigned s = (signs >> (8 * j)) & 255;
            signed_w[r][j] = make_uint4(apply_pair_signs<0>(v.x, s), apply_pair_signs<1>(v.y, s),
                                         apply_pair_signs<2>(v.z, s), apply_pair_signs<3>(v.w, s));
        }
    }
    for (int t = 0; t < T; ++t) {
        const float* src = h_rot_all + (size_t)t * 4096 + tid * 16;
        float4 x[4];
        load_eight(src, x[0], x[1]);
        load_eight(src + 8, x[2], x[3]);
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            float sum = 0;
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                uint4 v = signed_w[r][j];
                sum += dot4(unpack_four(v.x, v.y), x[2 * j])
                     + dot4(unpack_four(v.z, v.w), x[2 * j + 1]);
            }
            sum = warp_sum(sum * scale[r]);
            if (lane == 0) partial[r][warp] = sum;
        }
        __syncthreads();
        float total = partial[warp][lane & 7];
        #pragma unroll
        for (int d = 4; d; d >>= 1) total += __shfl_down_sync(0xffffffffu, total, d);
        if (lane == 0)
            z_slots[(size_t)slot_ids[t] * 768 + first + warp] = weights[t] * total;
        __syncthreads();
    }
}

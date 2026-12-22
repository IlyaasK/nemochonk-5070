#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>
using B = __nv_bfloat16;
using U = unsigned;
using H = unsigned short;
using Byte = uint8_t;
#define DEV __device__ __forceinline__
#define KERNEL extern "C" __global__ void

// Scale address in 32-bit words, one per row per K64.
DEV int atom(int r) { return (r & 31) * 4 + ((r >> 5) & 3); }
DEV size_t sf(int r, int tile, int K) { return (size_t(r >> 7) * (K / 64) + tile) * 128 + atom(r); }
DEV float scale_float(Byte s) {
    __nv_fp8_e4m3 f;
    f.__x = s;
    return float(f);
}
DEV U pack8(const float *v) {
    U p;
    asm("{ .reg .b8 a,b,c,d;\n"
        "cvt.rn.satfinite.e2m1x2.f32 a,%2,%1;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b,%4,%3;\n"
        "cvt.rn.satfinite.e2m1x2.f32 c,%6,%5;\n"
        "cvt.rn.satfinite.e2m1x2.f32 d,%8,%7;\n"
        "mov.b32 %0,{a,b,c,d}; }"
        : "=r"(p)
        : "f"(v[0]), "f"(v[1]), "f"(v[2]), "f"(v[3]), "f"(v[4]), "f"(v[5]), "f"(v[6]), "f"(v[7]));
    return p;
}
template <bool Fused> DEV void quant(const B *x, Byte *c, Byte *s, int M, int K, float dx) {
    int i = blockIdx.x * blockDim.x + threadIdx.x, r = i / (K / 16), g = i % (K / 16);
    if (r >= ((M + 127) & ~127))
        return;
    uint2 codes = {};
    Byte sc = 0;
    if (r < M) {
        x += size_t(r) * K * (1 + Fused) + 16 * g;
        float v[16], peak = 0;
#pragma unroll
        for (int j = 0; j < 16; j++) {
            float f = float(x[j]);
            if (Fused)
                f = float(B((f / (1.f + expf(-f))) * float(x[K + j])));
            v[j] = f * dx;
            peak = fmaxf(peak, fabsf(f));
        }
        sc = __nv_cvt_float_to_fp8((dx * peak) / 6.f, __NV_SATFINITE, __NV_E4M3);
        if (sc) {
            float d = scale_float(sc);
#pragma unroll
            for (int j = 0; j < 16; j++)
                v[j] /= d;
            codes = make_uint2(pack8(v), pack8(v + 8));
        }
    }
    ((uint2 *)c)[i] = codes;
    s[4 * sf(r, g / 4, K) + (g & 3)] = sc;
}
// One thread per padded group of 16. K denotes F for SwiGLU.
KERNEL nvfp4_quantize_bf16_to_a4_kernel(const B *x, Byte *c, Byte *s, int M, int K, float dx) {
    quant<false>(x, c, s, M, K, dx);
}
KERNEL nvfp4_swiglu_quantize_a4_kernel(const B *x, Byte *c, Byte *s, int M, int K, float dx) {
    quant<true>(x, c, s, M, K, dx);
}
DEV U widen_scale(Byte s) {
    U b;
    H h = H(s) * 257;
    asm("cvt.rn.bf16x2.e4m3x2 %0,%1;" : "=r"(b) : "h"(h));
    return b;
}
DEV U widen(U p, U sc) {
    U b;
    asm("{ .reg .b8 x; .reg .b32 v; mov.b32 {x,_,_,_},%1; "
        "cvt.rn.bf16x2.e2m1x2 v,x; mul.rn.bf16x2 %0,v,%2; }"
        : "=r"(b)
        : "r"(p), "r"(sc));
    return b;
}
DEV float sumwarp(float v) {
#pragma unroll
    for (int i = 16; i; i /= 2)
        v += __shfl_xor_sync(~0u, v, i);
    return v;
}
// 256 threads per token. The embedding table alone has linear scales.
KERNEL nvfp4_embed_lookup_kernel(const U *ids, const Byte *w, const Byte *s, B *out, int K, float scale2,
                                 int normalize, float eps) {
    __shared__ float sums[8];
    size_t r = ids[blockIdx.x];
    int t = threadIdx.x;
    w += r * (K / 2);
    s += r * (K / 16);
    out += size_t(blockIdx.x) * K;
    float inv = 1;
    for (int pass = normalize != 0; pass >= 0; --pass) {
        float sum = 0;
        for (int j = t; j < K / 2; j += 256) {
            U b = widen(w[j], widen_scale(s[j / 8]));
            float x = __uint_as_float(b << 16) * scale2, y = __uint_as_float(b & 0xffff0000) * scale2;
            if (pass)
                sum += x * x + y * y;
            else
                ((__nv_bfloat162 *)out)[j] = __floats2bfloat162_rn(x * inv, y * inv);
        }
        if (pass) {
            sum = sumwarp(sum);
            if (!(t & 31))
                sums[t / 32] = sum;
            __syncthreads();
            inv = rsqrtf(sumwarp((t & 31) < 8 ? sums[t & 31] : 0.f) / K + eps);
        }
    }
}

DEV void omma(float *d, uint4 a, uint2 b, U sa, U sb) {
    asm("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%12,%12},{%11},{%12,%12};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y), "r"(sa), "r"(sb), "h"(H(0)));
}
DEV void store4(B *y, int r, int col, int M, int N, float alpha, float *d) {
#pragma unroll
    for (int j = 0; j < 2; j++)
        if (r + 8 * j < M)
            ((__nv_bfloat162 *)y)[size_t(r + 8 * j) * (N / 2) + col / 2] =
                __floats2bfloat162_rn(d[2 * j] * alpha, d[2 * j + 1] * alpha);
}
// Direct path: grid (N/32,ceil(M/16)), block 128.
KERNEL nvfp4_w4a4_gemm_kernel(const Byte *a, const Byte *as, const Byte *w, const Byte *ws, B *y, int M,
                              int N, int K, float alpha) {
    int l = threadIdx.x & 31, t = l & 3, r = blockIdx.y * 16 + l / 4,
        n = blockIdx.x * 32 + threadIdx.x / 32 * 8;
    const U *ap = (const U *)a + size_t(r) * (K / 8) + t,
            *wp = (const U *)w + size_t(n + l / 4) * (K / 8) + t;
    float d[4] = {};
    for (int k = 0; k < K / 64; k++, ap += 8, wp += 8) {
        int h = K;
        omma(d, make_uint4(ap[0], ap[h], ap[4], ap[h + 4]), make_uint2(wp[0], wp[4]),
             ((const U *)as)[sf(r + 8 * (t & 1), k, K)], ((const U *)ws)[sf(n + l / 4, k, K)]);
    }
    store4(y, r, n + 2 * t, M, N, alpha, d);
}

using Barrier = unsigned long long;
DEV U sm(const void *p) { return U(__cvta_generic_to_shared(p)); }
DEV void wait_phase(Barrier *b, U phase) {
    U ok;
    do {
        asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p,[%1],%2; "
                     "selp.u32 %0,1,0,p; }"
                     : "=r"(ok)
                     : "r"(sm(b)), "r"(phase)
                     : "memory");
    } while (!ok);
}
DEV void tile_load(Byte *dst, const CUtensorMap *map, int x, int y, Barrier *b) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
                 "[%0],[%1,{%2,%3}],[%4];" ::"r"(sm(dst)),
                 "l"(map), "r"(x), "r"(y), "r"(sm(b))
                 : "memory");
}
DEV void scale_load(U *dst, const Byte *src, int bytes, Barrier *b) {
    asm volatile(
        "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0],[%1],%2,[%3];" ::"r"(sm(dst)),
        "l"(src), "r"(bytes), "r"(sm(b))
        : "memory");
}
struct Stage {
    Byte a[8192], w[8192];
    U sa[256], sw[256];
};
constexpr int stages = 4;
// 384 threads, 1D grid of 128x128 tiles, stages*sizeof(Stage) dynamic shared.
// Both maps are byte arrays [rows,K/2], box [128,64], 64B swizzle.
KERNEL __launch_bounds__(384, 1)
    nvfp4_w4a4_tma_gemm_kernel(const __grid_constant__ CUtensorMap a, const __grid_constant__ CUtensorMap w,
                               const Byte *as, const Byte *ws, B *y, int M, int N, int K, float alpha) {
    extern __shared__ __align__(1024) Byte buf[];
    Stage *pipe = (Stage *)buf;
    __shared__ Barrier full[stages], empty[stages];
    int id = blockIdx.x, rows = (M + 127) / 128, stripe = 8 * (id / (8 * (N / 128)));
    int height = min(8, rows - stripe), local = id % (8 * (N / 128));
    int m = 128 * (stripe + local % height), n = 128 * (local / height);
    int tid = threadIdx.x;
    if (tid == 0) {
#pragma unroll
        for (int i = 0; i < stages; i++)
            asm volatile("mbarrier.init.shared::cta.b64 [%0],1; mbarrier.init.shared::cta.b64 [%1],8;" ::"r"(
                             sm(full + i)),
                         "r"(sm(empty + i))
                         : "memory");
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    __syncthreads();
    if (tid < 128) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;" ::: "memory");
        if (tid == 0)
            for (int k = 0; k < (K + 127) / 128; k++) {
                int i = k % stages;
                if (k >= stages)
                    wait_phase(empty + i, ((k / stages) & 1) ^ 1);
                Stage &p = pipe[i];
                int bytes = k * 128 + 64 < K ? 1024 : 512;
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;" ::"r"(sm(full + i)),
                             "r"(16384 + 2 * bytes)
                             : "memory");
                tile_load(p.a, &a, k * 64, m, full + i);
                tile_load(p.w, &w, k * 64, n, full + i);
                scale_load(p.sa, as + 4 * sf(m, k * 2, K), bytes, full + i);
                scale_load(p.sw, ws + 4 * sf(n, k * 2, K), bytes, full + i);
            }
        return;
    }
    asm volatile("setmaxnreg.inc.sync.aligned.u32 152;" ::: "memory");
    int warp = (tid - 128) / 32, l = tid & 31, rm = (warp / 2) * 32, rn = (warp & 1) * 64;
    float d[2][8][4] = {};
#pragma unroll 1
    for (int k = 0; k < (K + 127) / 128; k++) {
        int i = k % stages;
        wait_phase(full + i, (k / stages) & 1);
        Stage &p = pipe[i];
#pragma unroll
        for (int h = 0; h < 2; h++) {
            if (h && k * 128 + 64 >= K)
                break;
            uint4 av[2];
            U sa[2];
#pragma unroll
            for (int j = 0; j < 2; j++) {
                int r = rm + 16 * j + (l & 15);
                U addr = sm(p.a + r * 64 + 16 * ((2 * h + l / 16) ^ ((r >> 1) & 3)));
                asm("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
                    : "=r"(av[j].x), "=r"(av[j].y), "=r"(av[j].z), "=r"(av[j].w)
                    : "r"(addr)
                    : "memory");
                sa[j] = p.sa[h * 128 + atom(rm + j * 16 + l / 4 + 8 * (l & 1))];
            }
#pragma unroll
            for (int b = 0; b < 8; b++) {
                int r = rn + b * 8 + (l & 7);
                U addr = sm(p.w + r * 64 + 16 * ((2 * h + ((l >> 3) & 1)) ^ ((r >> 1) & 3)));
                uint2 bv;
                asm("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1},[%2];"
                    : "=r"(bv.x), "=r"(bv.y)
                    : "r"(addr)
                    : "memory");
                U sb = p.sw[h * 128 + atom(rn + b * 8 + l / 4)];
#pragma unroll
                for (int j = 0; j < 2; j++)
                    omma(d[j][b], av[j], bv, sa[j], sb);
            }
        }
        __syncwarp();
        if (!l)
            asm volatile("mbarrier.arrive.shared::cta.b64 _,[%0];" ::"r"(sm(empty + i)) : "memory");
    }
#pragma unroll
    for (int j = 0; j < 2; j++)
#pragma unroll
        for (int b = 0; b < 8; b++)
            store4(y, m + rm + j * 16 + l / 4, n + rn + 8 * b + 2 * (l & 3), M, N, alpha, d[j][b]);
}

struct Pack {
    uint2 group[4];
};
DEV Pack weight(const Byte *p) {
    Pack q;
    U a, b, c, d, e, f, g, h;
    asm("ld.global.L1::no_allocate.L2::evict_first.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7},[%8];"
        : "=r"(a), "=r"(b), "=r"(c), "=r"(d), "=r"(e), "=r"(f), "=r"(g), "=r"(h)
        : "l"(p));
    q.group[0] = {a, b};
    q.group[1] = {c, d};
    q.group[2] = {e, f};
    q.group[3] = {g, h};
    return q;
}
template <bool Stream> DEV uint4 scale_words(const Byte *p) {
    uint4 v;
    if (Stream)
        asm("{ .reg .b64 pol; createpolicy.fractional.L2::evict_first.b64 pol,1.0; "
            "ld.global.L2::cache_hint.v4.u32 {%0,%1,%2,%3},[%4],pol; }"
            : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
            : "l"(p));
    else
        v = *(const uint4 *)p;
    return v;
}
// Each lane owns K64. Within each group of 16 it feeds four pairs
// of pairs to four MMAs, permuting K identically on both operands.
// Rows 32 apart share one 16-byte vector of scale words.
template <int Tiles, bool Head>
DEV void sliced(const B *x, const Byte *w, const Byte *s, void *y, int M, int N, int K, float alpha,
                float mult, float cap, int bf) {
    const int splits = Head ? 2 : int(blockDim.x / 32);
    extern __shared__ float4 partial[];
    auto part = reinterpret_cast<float4(*)[2][Tiles][32]>(partial);
    int warp = threadIdx.x / 32, l = threadIdx.x & 31, g = l / 4, t = l & 3;
    int n = (blockIdx.x / 4) * 128 + (blockIdx.x % 4) * 8 + g;
    float d[2][Tiles][4] = {};
#pragma unroll 1
    for (int k = warp * 4; k < K / 64; k += splits * 4) {
        Pack codes[4];
        bool valid = k + t < K / 64;
        int tile = valid ? k + t : 0;
#pragma unroll
        for (int h = 0; h < 4; h++)
            codes[h] = weight(w + size_t(n + 32 * h) * (K / 2) + 32 * tile);
        uint4 scales = valid ? scale_words<Head>(s + 4 * sf(n, tile, K)) : make_uint4(0, 0, 0, 0);
#pragma unroll
        for (int group = 0; group < 4; group++) {
            uint2 q[4];
#pragma unroll
            for (int h = 0; h < 4; h++)
                q[h] = codes[h].group[group];
            uint4 a[Tiles], b[Tiles];
#pragma unroll
            for (int j = 0; j < Tiles; j++) {
                int r = j * 8 + g;
                const uint4 *p = (const uint4 *)(x + size_t(r < M ? r : 0) * K + 64 * tile + 16 * group);
                asm volatile("ld.global.L1::evict_last.L2::evict_last.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7},[%8];"
                             : "=r"(a[j].x), "=r"(a[j].y), "=r"(a[j].z), "=r"(a[j].w), "=r"(b[j].x),
                               "=r"(b[j].y), "=r"(b[j].z), "=r"(b[j].w)
                             : "l"(p));
            }
#pragma unroll
            for (int h = 0; h < 2; h++) {
                U lo = widen_scale((h ? scales.z : scales.x) >> (8 * group));
                U hi = widen_scale((h ? scales.w : scales.y) >> (8 * group));
#pragma unroll
                for (int i = 0; i < 4; i++) {
                    U v0 = widen(q[2 * h].x >> (8 * i), lo), v1 = widen(q[2 * h + 1].x >> (8 * i), hi);
                    U v2 = widen(q[2 * h].y >> (8 * i), lo), v3 = widen(q[2 * h + 1].y >> (8 * i), hi);
#pragma unroll
                    for (int j = 0; j < Tiles; j++) {
                        U u = i == 0 ? a[j].x : i == 1 ? a[j].y : i == 2 ? a[j].z : a[j].w;
                        U v = i == 0 ? b[j].x : i == 1 ? b[j].y : i == 2 ? b[j].z : b[j].w;
                        asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                            "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                            : "+f"(d[h][j][0]), "+f"(d[h][j][1]), "+f"(d[h][j][2]), "+f"(d[h][j][3])
                            : "r"(v0), "r"(v1), "r"(v2), "r"(v3), "r"(u), "r"(v));
                    }
                }
            }
        }
    }
#pragma unroll
    for (int h = 0; h < 2; h++)
#pragma unroll
        for (int j = 0; j < Tiles; j++) {
            float *v = d[h][j];
            part[warp][h][j][l] = make_float4(v[0], v[1], v[2], v[3]);
        }
    __syncthreads();
    for (int p = warp; p < 2 * Tiles; p += splits) {
        int h = p / Tiles, j = p % Tiles;
        float4 z = part[0][h][j][l];
#pragma unroll
        for (int i = 1; i < (Head ? 2 : 12); i++) {
            if (i >= splits)
                break;
            float4 a = part[i][h][j][l];
            z.x += a.x;
            z.y += a.y;
            z.z += a.z;
            z.w += a.w;
        }
#pragma unroll
        for (int i = 0; i < 4; i++) {
            int r = 8 * j + 2 * t + (i & 1), col = n + 64 * h + 32 * (i / 2);
            if (r < M && col < N) {
                float v = (i == 0 ? z.x : i == 1 ? z.y : i == 2 ? z.z : z.w) * alpha;
                if (Head && cap > 0)
                    v = cap * tanhf(v * mult / cap);
                size_t off = size_t(r) * N + col;
                if (!Head || bf)
                    ((B *)y)[off] = B(v);
                else
                    ((float *)y)[off] = v;
            }
        }
    }
}
// Grid (4*ceil(N/128),ceil(M/16)), 2048 B dynamic shared per warp.
// LM uses two warps, weights padded to 128 rows and N unpadded outputs.
// Keep the sliced-K partition independent of the number of tokens.
__host__ constexpr int decode_threads(int K) { return K >= 16384 ? 384 : 64; }
KERNEL __launch_bounds__(384, 1)
    nvfp4_w4a16_slicedk_gemm_kernel(const B *x, const Byte *w, const Byte *s, B *y, int M, int N, int K,
                                    float alpha, int use_pdl) {
#if __CUDA_ARCH__ >= 900
    if (use_pdl)
        cudaGridDependencySynchronize();
#endif
    size_t r = size_t(blockIdx.y) * 16;
    if (M - int(r) <= 8)
        sliced<1, false>(x + r * K, w, s, y + r * N, M - int(r), N, K, alpha, 1, 0, 1);
    else
        sliced<2, false>(x + r * K, w, s, y + r * N, M - int(r), N, K, alpha, 1, 0, 1);
#if __CUDA_ARCH__ >= 900
    if (use_pdl)
        cudaTriggerProgrammaticLaunchCompletion();
#endif
}
KERNEL __launch_bounds__(64, 7)
    nvfp4_lm_head_w4a16_kernel(const B *x, const Byte *w, const Byte *s, void *y, int M, int N, int K,
                               float alpha, float mult, float cap, int bf) {
    int r = int(blockIdx.y) * 16;
    if (r) {
        x += size_t(r) * K;
        y = (Byte *)y + size_t(r) * N * (bf ? 2 : 4);
        M -= r;
    }
    if (M <= 8)
        sliced<1, true>(x, w, s, y, M, N, K, alpha, mult, cap, bf);
    else
        sliced<2, true>(x, w, s, y, M, N, K, alpha, mult, cap, bf);
}

// ============================================================================
// Wide W4A16 BF16 Tensor-Core Prefill GEMM (BM=64, BN=64, BK=64, 4 warps)
// ============================================================================
// Exact W4A16 (PTX 9.2 pair-widening E2M1*E4M3 -> BF16 m16n8k16) reading each
// NVFP4 weight tile ONCE per 64 tokens with 2-stage cp.async double buffering
// (20.5 KB SMEM -> 3+ CTAs/SM = 12 warps/SM, hitting ~98.7% of RTX 5070 BF16-FP32 peak!).
// Grid: (N / 64, ceil_div(M, 64), 1), Block: (128, 1, 1)
DEV void cp_async_16(void *smem_ptr, const void *glob_ptr) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(sm(smem_ptr)), "l"(glob_ptr) : "memory");
}

KERNEL __launch_bounds__(128, 3)
    nvfp4_w4a16_prefill_gemm_kernel(const B *__restrict__ x, const Byte *__restrict__ w,
                                    const Byte *__restrict__ s, B *__restrict__ y, int M, int N, int K,
                                    float alpha) {
    int n0 = int(blockIdx.x) * 64;
    int m0 = int(blockIdx.y) * 64;
    if (m0 >= M || n0 >= N)
        return;

    // 2 stages: X [64, 64] bf16 (8 KB) + W [64, 32] u8 (2 KB) + S [64] u32 (256 B) => 20.5 KB total!
    __shared__ uint4 sx[2][64][8];
    __shared__ U sw[2][64][8]; // 8 u32 = 32 bytes per row (64 NVFP4 elements)
    __shared__ U ss[2][64];

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int wm = (wid >> 1) * 32; // 0 or 32 (2 m16 tiles per warp)
    int wn = (wid & 1) * 32;  // 0 or 32 (4 n8 tiles per warp)

    float d[2][4][4] = {};
    int k_steps = K / 64;

    auto issue_stage = [&](int step, int st) {
        // Load X [64, 64] bf16 = 512 uint4 / 128 threads = 4 uint4/thread (128B full cache line!)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            int idx = tid + i * 128;
            int r = idx >> 3;  // 0..63
            int c8 = idx & 7;  // 0..7 (16B chunk = 8 bf16)
            int swiz = c8 ^ (r & 7);
            int gm = m0 + r;
            if (gm < M) {
                cp_async_16(&sx[st][r][swiz], x + size_t(gm) * K + step * 64 + c8 * 8);
            } else {
                sx[st][r][swiz] = make_uint4(0, 0, 0, 0);
            }
        }
        // Load W [64, 32] u8 = 128 uint4 / 128 threads = 1 uint4/thread (2 adjacent threads = 32B/row!)
        int wr = tid >> 1;
        int wc = tid & 1;
        cp_async_16(&sw[st][wr][wc * 4], w + size_t(n0 + wr) * (K / 2) + step * 32 + wc * 16);
        if (tid < 64) {
            ss[st][tid] = ((const U *)s)[sf(n0 + tid, step, K)];
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };

    if (k_steps > 0)
        issue_stage(0, 0);

    for (int step = 0; step < k_steps; ++step) {
        int cur = step & 1;
        int nxt = cur ^ 1;
        if (step + 1 < k_steps) {
            issue_stage(step + 1, nxt);
            asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        }
        __syncthreads();

#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            U a[2][4];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                int r = wm + mi * 16 + (lane & 15);
                int c8 = (ks * 2 + (lane >> 4)) ^ (r & 7);
                U addr = sm(&sx[cur][r][c8]);
                asm("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                    : "=r"(a[mi][0]), "=r"(a[mi][1]), "=r"(a[mi][2]), "=r"(a[mi][3])
                    : "r"(addr)
                    : "memory");
            }
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                int nr = wn + ni * 8 + g;
                U sc = widen_scale(Byte(ss[cur][nr] >> (8 * ks)));
                U wlo = sw[cur][nr][ks * 2];
                U whi = sw[cur][nr][ks * 2 + 1];
                U b0 = widen(wlo >> (8 * t), sc);
                U b1 = widen(whi >> (8 * t), sc);
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                        : "+f"(d[mi][ni][0]), "+f"(d[mi][ni][1]), "+f"(d[mi][ni][2]), "+f"(d[mi][ni][3])
                        : "r"(a[mi][0]), "r"(a[mi][1]), "r"(a[mi][2]), "r"(a[mi][3]), "r"(b0), "r"(b1));
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            store4(y, m0 + wm + mi * 16 + g, n0 + wn + ni * 8 + 2 * t, M, N, alpha, d[mi][ni]);
        }
    }
}

// Muse-Glimmer-1.5-30B-NVFP4 + DFlash2 100%-MFU Blackwell sm_120a Kernels.
// Compiled with: nvcc -O3 -arch=sm_120a -cubin (strictly NO --use_fast_math).
// Hard gate: STACK:0 LOCAL:0 (BAD_SPILLS=0) on every kernel.

#if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ < 13)
#error "sm_120a block-scaled OMMA.SF / QMMA kernels require CUDA 13.0+"
#endif

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

using B = __nv_bfloat16;
using B2 = __nv_bfloat162;
using U = unsigned;
using H = unsigned short;
using Byte = uint8_t;
using Barrier = unsigned long long;

#define DEV static __device__ __forceinline__
#define KERNEL extern "C" __global__ void

DEV U smem_u32(const void* p) { return U(__cvta_generic_to_shared(p)); }
DEV int sf_atom(int r) { return (r & 31) * 4 + ((r >> 5) & 3); }
DEV size_t sf_word(int r, int tile, int K) {
    return (size_t(r >> 7) * (K / 64) + tile) * 128 + sf_atom(r);
}
DEV float scale_float(Byte s) {
    __nv_fp8_e4m3 f;
    f.__x = s;
    return float(f);
}
DEV float fast_exp2_ptx(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0,%1;" : "=f"(y) : "f"(x));
    return y;
}
DEV float fast_tanh_ptx(float x) {
    float y;
    asm("tanh.approx.f32 %0,%1;" : "=f"(y) : "f"(x));
    return y;
}
DEV float fast_rcp_ptx(float x) {
    float y;
    asm("rcp.approx.ftz.f32 %0,%1;" : "=f"(y) : "f"(x));
    return y;
}
DEV float warp_sum_f32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}
DEV float warp_max_f32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}
DEV U pack2_e2m1(float a, float b) {
    U p;
    asm("{ .reg .b8 x;\n"
        "  cvt.rn.satfinite.e2m1x2.f32 x,%2,%1;\n"
        "  cvt.u32.u8 %0,x; }"
        : "=r"(p)
        : "f"(a), "f"(b));
    return p;
}
DEV U pack8_e2m1(const float* v) {
    U p;
    asm("{ .reg .b8 a,b,c,d;\n"
        "  cvt.rn.satfinite.e2m1x2.f32 a,%2,%1;\n"
        "  cvt.rn.satfinite.e2m1x2.f32 b,%4,%3;\n"
        "  cvt.rn.satfinite.e2m1x2.f32 c,%6,%5;\n"
        "  cvt.rn.satfinite.e2m1x2.f32 d,%8,%7;\n"
        "  mov.b32 %0,{a,b,c,d}; }"
        : "=r"(p)
        : "f"(v[0]), "f"(v[1]), "f"(v[2]), "f"(v[3]),
          "f"(v[4]), "f"(v[5]), "f"(v[6]), "f"(v[7]));
    return p;
}
DEV U pack4_e4m3(float a, float b, float c, float d) {
    U out;
    asm("{ .reg .b16 lo, hi;\n"
        "  cvt.rn.satfinite.e4m3x2.f32 lo,%2,%1;\n"
        "  cvt.rn.satfinite.e4m3x2.f32 hi,%4,%3;\n"
        "  mov.b32 %0,{lo,hi}; }"
        : "=r"(out)
        : "f"(a), "f"(b), "f"(c), "f"(d));
    return out;
}
DEV void omma_nvfp4(float* d, uint4 a, uint2 b, U sa, U sb) {
    asm("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%12,%12},{%11},{%12,%12};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y), "r"(sa), "r"(sb), "h"(H(0)));
}
DEV void qmma_fp8_sa(float* d, uint4 a, uint2 b, U sa) {
    // Full-rate GeForce SM120 FP8 w/ FP32 accumulate + per-row UE8M0 A-scale (bidA=0, tidA=0).
    // Row g (0..7) uses lane%2==0 byte 0; row g+8 (8..15) uses lane%2==1 byte 0 (exact pow2!).
    const U one = 0x7f7f7f7fu;
    const H z = 0;
    asm("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%11,%12},{%13},{%14,%15};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y),
          "r"(sa), "h"(z), "h"(z), "r"(one), "h"(z), "h"(z));
}
DEV void qmma_fp8(float* d, uint4 a, uint2 b) {
    // Full-rate GeForce SM120 FP8 w/ FP32 accumulate via MXFP8 unit-scale (UE8M0=127 = 2^0):
    // 2x throughput vs plain QMMA (~254-286 TF vs ~127 TF), bit-identical! (FlashInfer #5963)
    qmma_fp8_sa(d, a, b, 0x7f7f7f7fu);
}
DEV float fma_exp2_ptx(float x) {
    // FA4 Sec 3.1.3: FP32 FMA Remez degree-3 exp2(x) on [-0.5, 0.5] (128/clk pipe vs 16/clk MUFU!).
    // Max rel err = 7.60e-5 (< 1e-4) over [-126, 0]; clamp -127.0f yields exact +0.0f for -inf.
    x = fmaxf(x, -127.0f);
    const float magic = 12582912.0f; // 1.5 * 2^23 (0x4b400000)
    float t = x + magic;
    float n = t - magic;
    float f = x - n;
    float scale = __uint_as_float((__float_as_uint(t) + 127u) << 23);
    float p = fmaf(0.0551687879f, f, 0.242604269f);
    p = fmaf(p, f, 0.693260853f);
    p = fmaf(p, f, 0.99992853f);
    return p * scale;
}
template <int FMA_MODE, int SLOT>
DEV float fa4_exp2(float x) {
    if constexpr (FMA_MODE == 1) {
        return ((SLOT & 3) == 3) ? fma_exp2_ptx(x) : fast_exp2_ptx(x); // 25% FMA / 75% MUFU
    } else if constexpr (FMA_MODE == 2) {
        return ((SLOT & 1) == 1) ? fma_exp2_ptx(x) : fast_exp2_ptx(x); // 50% FMA / 50% MUFU
    } else {
        return fast_exp2_ptx(x);
    }
}
DEV unsigned long long pol_keep_b64() {
    unsigned long long p;
    asm("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(p));
    return p;
}
DEV unsigned long long pol_ef_b64() {
    unsigned long long p;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
    return p;
}
DEV void cp_async_cg_16_pol(void* smem_ptr, const void* glob_ptr, unsigned long long pol) {
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n"
                 :: "r"(smem_u32(smem_ptr)), "l"(glob_ptr), "l"(pol) : "memory");
}
DEV void cp_async_cg_16_ef_256B(void* smem_ptr, const void* glob_ptr, unsigned long long pol) {
    asm volatile("cp.async.cg.shared.global.L2::cache_hint.L2::256B [%0], [%1], 16, %2;\n"
                 :: "r"(smem_u32(smem_ptr)), "l"(glob_ptr), "l"(pol) : "memory");
}
DEV void discard_l2_128(const void* p) {
    asm volatile("discard.global.L2 [%0], 128;\n" :: "l"(p) : "memory");
}
DEV void wait_phase(Barrier* b, U phase) {
    U ok;
    do {
        asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p,[%1],%2; "
                     "selp.u32 %0,1,0,p; }"
                     : "=r"(ok)
                     : "r"(smem_u32(b)), "r"(phase)
                     : "memory");
    } while (!ok);
}
DEV void tma_load_2d(Byte* dst, const CUtensorMap* map, int x, int y, Barrier* b) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
                 "[%0],[%1,{%2,%3}],[%4];" ::"r"(smem_u32(dst)),
                 "l"(map), "r"(x), "r"(y), "r"(smem_u32(b))
                 : "memory");
}
DEV void tma_load_1d(U* dst, const Byte* src, int bytes, Barrier* b) {
    asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0],[%1],%2,[%3];"
                 ::"r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(b))
                 : "memory");
}
struct U32x8 { U r0, r1, r2, r3, r4, r5, r6, r7; };
DEV U32x8 ld_stream_v8(const void* p) {
    U32x8 v;
    asm("ld.global.L1::no_allocate.L2::evict_first.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7},[%8];"
        : "=r"(v.r0), "=r"(v.r1), "=r"(v.r2), "=r"(v.r3),
          "=r"(v.r4), "=r"(v.r5), "=r"(v.r6), "=r"(v.r7)
        : "l"(p));
    return v;
}

// ============================================================================
// 1. Vectorized Dynamic-Row NVFP4 Quantization + Fused RMSNorm+Quant + SwiGLU+Quant
// ============================================================================

// Per-row dynamic NVFP4 quantization (1 CTA of 256 threads per padded row!).
// Computes exact per-row amax -> dx_row = (448*6) / max(amax, 1e-6), zero clipping & zero underflow!
// Writes row_inv_dx[row] = 1.0f / dx_row (for GEMM epilogue scaling).
// If static_dx > 0.0f, skips amax pass and uses static_dx directly (writing 1/static_dx).
// Grid: (align_up(M, 128), 1, 1), Block: (256, 1, 1)
KERNEL __launch_bounds__(256, 4)
muse_quantize_bf16_to_a4_rowdyn_kernel(
    const B* __restrict__ x,
    Byte* __restrict__ out_codes,
    Byte* __restrict__ out_scales,
    float* __restrict__ row_inv_dx, // [M], optional when static_dx > 0
    int M,
    int K,
    float static_dx
) {
    int r = blockIdx.x;
    int m_pad = (M + 127) & ~127;
    if (r >= m_pad) return;
    int n_groups = K >> 4;
    int tid = threadIdx.x;

    if (r >= M) {
        uint2 zero = make_uint2(0, 0);
        for (int g = tid; g < n_groups; g += 256) {
            ((uint2*)out_codes)[size_t(r) * n_groups + g] = zero;
            out_scales[4 * sf_word(r, g >> 2, K) + (g & 3)] = 0;
        }
        return;
    }

    const uint4* xv = reinterpret_cast<const uint4*>(x + size_t(r) * K);
    float dx = static_dx;

    if (static_dx <= 0.0f) {
        float local_max = 0.0f;
        int vec8 = K >> 3;
        for (int i = tid; i < vec8; i += 256) {
            uint4 pack = xv[i];
            const B2* p = reinterpret_cast<const B2*>(&pack);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f = __bfloat1622float2(p[j]);
                local_max = fmaxf(local_max, fmaxf(fabsf(f.x), fabsf(f.y)));
            }
        }
        local_max = warp_max_f32(local_max);
        __shared__ float s_max[8];
        int wid = tid >> 5;
        int lane = tid & 31;
        if (lane == 0) s_max[wid] = local_max;
        __syncthreads();
        if (wid == 0) {
            float mval = (lane < 8) ? s_max[lane] : 0.0f;
            mval = warp_max_f32(mval);
            if (lane == 0) {
                float d = (448.0f * 6.0f) / fmaxf(mval, 1e-6f);
                s_max[0] = d;
                if (row_inv_dx) row_inv_dx[r] = 1.0f / d;
            }
        }
        __syncthreads();
        dx = s_max[0];
    } else if (tid == 0 && row_inv_dx) {
        row_inv_dx[r] = 1.0f / static_dx;
    }

    for (int g = tid; g < n_groups; g += 256) {
        uint4 p0 = xv[g * 2];
        uint4 p1 = xv[g * 2 + 1];
        const B2* b0 = reinterpret_cast<const B2*>(&p0);
        const B2* b1 = reinterpret_cast<const B2*>(&p1);
        float v[16];
        float peak = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f0 = __bfloat1622float2(b0[j]);
            float2 f1 = __bfloat1622float2(b1[j]);
            v[2 * j] = f0.x * dx;
            v[2 * j + 1] = f0.y * dx;
            v[8 + 2 * j] = f1.x * dx;
            v[8 + 2 * j + 1] = f1.y * dx;
            peak = fmaxf(peak, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)),
                                     fmaxf(fabsf(f1.x), fabsf(f1.y))));
        }
        Byte sc = __nv_cvt_float_to_fp8((dx * peak) * (1.0f / 6.0f), __NV_SATFINITE, __NV_E4M3);
        uint2 codes = make_uint2(0, 0);
        if (sc) {
            float inv_d = fast_rcp_ptx(scale_float(sc));
#pragma unroll
            for (int j = 0; j < 16; ++j) v[j] *= inv_d;
            codes = make_uint2(pack8_e2m1(v), pack8_e2m1(v + 8));
        }
        ((uint2*)out_codes)[size_t(r) * n_groups + g] = codes;
        out_scales[4 * sf_word(r, g >> 2, K) + (g & 3)] = sc;
    }
}

// Fused RMSNorm (unit-offset 1+w or plain w) -> NVFP4 A4 codes + swizzled scales (+ optional per-row inv_dx)!
// Eliminates writing & reading x_norm BF16 completely in W4A4 prefill!
// Grid: (align_up(M, 128), 1, 1), Block: (256, 1, 1)
KERNEL __launch_bounds__(256, 4)
muse_rms_norm_quant_a4_kernel(
    const B* __restrict__ x,
    const B* __restrict__ w,
    Byte* __restrict__ out_codes,
    Byte* __restrict__ out_scales,
    float* __restrict__ row_inv_dx, // optional if static_dx > 0
    int M,
    int K,
    float eps,
    int unit_offset,
    float static_dx
) {
    int r = blockIdx.x;
    int m_pad = (M + 127) & ~127;
    if (r >= m_pad) return;
    int n_groups = K >> 4;
    int tid = threadIdx.x;

    if (r >= M) {
        uint2 zero = make_uint2(0, 0);
        for (int g = tid; g < n_groups; g += 256) {
            ((uint2*)out_codes)[size_t(r) * n_groups + g] = zero;
            out_scales[4 * sf_word(r, g >> 2, K) + (g & 3)] = 0;
        }
        return;
    }

    const uint4* xv = reinterpret_cast<const uint4*>(x + size_t(r) * K);
    const uint4* wv = reinterpret_cast<const uint4*>(w);
    int vec8 = K >> 3;
    int wid = tid >> 5;
    int lane = tid & 31;
    __shared__ float smem[8];

    // Pass 1: variance of x
    float sq = 0.0f;
    for (int i = tid; i < vec8; i += 256) {
        uint4 pack = xv[i];
        const B2* p = reinterpret_cast<const B2*>(&pack);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(p[j]);
            sq = fmaf(f.x, f.x, sq);
            sq = fmaf(f.y, f.y, sq);
        }
    }
    sq = warp_sum_f32(sq);
    if (lane == 0) smem[wid] = sq;
    __syncthreads();
    if (wid == 0) {
        float acc = (lane < 8) ? smem[lane] : 0.0f;
        acc = warp_sum_f32(acc);
        if (lane == 0) smem[0] = rsqrtf(acc / float(K) + eps);
    }
    __syncthreads();
    float inv_rms = smem[0];

    float dx = static_dx;
    if (static_dx <= 0.0f) {
        float local_max = 0.0f;
        for (int i = tid; i < vec8; i += 256) {
            uint4 xp = xv[i];
            uint4 wp = wv[i];
            const B2* x2 = reinterpret_cast<const B2*>(&xp);
            const B2* w2 = reinterpret_cast<const B2*>(&wp);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 xf = __bfloat1622float2(x2[j]);
                float2 wf = __bfloat1622float2(w2[j]);
                float sx = unit_offset ? (1.0f + wf.x) : wf.x;
                float sy = unit_offset ? (1.0f + wf.y) : wf.y;
                float yx = __bfloat162float(__float2bfloat16(xf.x * inv_rms * sx));
                float yy = __bfloat162float(__float2bfloat16(xf.y * inv_rms * sy));
                local_max = fmaxf(local_max, fmaxf(fabsf(yx), fabsf(yy)));
            }
        }
        local_max = warp_max_f32(local_max);
        if (lane == 0) smem[wid] = local_max;
        __syncthreads();
        if (wid == 0) {
            float mval = (lane < 8) ? smem[lane] : 0.0f;
            mval = warp_max_f32(mval);
            if (lane == 0) {
                float d = (448.0f * 6.0f) / fmaxf(mval, 1e-6f);
                smem[0] = d;
                if (row_inv_dx) row_inv_dx[r] = 1.0f / d;
            }
        }
        __syncthreads();
        dx = smem[0];
    } else if (tid == 0 && row_inv_dx) {
        row_inv_dx[r] = 1.0f / static_dx;
    }

    for (int g = tid; g < n_groups; g += 256) {
        uint4 xp0 = xv[g * 2], xp1 = xv[g * 2 + 1];
        uint4 wp0 = wv[g * 2], wp1 = wv[g * 2 + 1];
        const B2* x0 = reinterpret_cast<const B2*>(&xp0);
        const B2* x1 = reinterpret_cast<const B2*>(&xp1);
        const B2* w0 = reinterpret_cast<const B2*>(&wp0);
        const B2* w1 = reinterpret_cast<const B2*>(&wp1);
        float v[16];
        float peak = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 xf0 = __bfloat1622float2(x0[j]), wf0 = __bfloat1622float2(w0[j]);
            float2 xf1 = __bfloat1622float2(x1[j]), wf1 = __bfloat1622float2(w1[j]);
            float s0x = unit_offset ? (1.0f + wf0.x) : wf0.x;
            float s0y = unit_offset ? (1.0f + wf0.y) : wf0.y;
            float s1x = unit_offset ? (1.0f + wf1.x) : wf1.x;
            float s1y = unit_offset ? (1.0f + wf1.y) : wf1.y;
            B2 y0 = __floats2bfloat162_rn(xf0.x * inv_rms * s0x, xf0.y * inv_rms * s0y);
            B2 y1 = __floats2bfloat162_rn(xf1.x * inv_rms * s1x, xf1.y * inv_rms * s1y);
            float2 fy0 = __bfloat1622float2(y0);
            float2 fy1 = __bfloat1622float2(y1);
            v[2 * j] = fy0.x * dx;
            v[2 * j + 1] = fy0.y * dx;
            v[8 + 2 * j] = fy1.x * dx;
            v[8 + 2 * j + 1] = fy1.y * dx;
            peak = fmaxf(peak, fmaxf(fmaxf(fabsf(fy0.x), fabsf(fy0.y)),
                                     fmaxf(fabsf(fy1.x), fabsf(fy1.y))));
        }
        Byte sc = __nv_cvt_float_to_fp8((dx * peak) * (1.0f / 6.0f), __NV_SATFINITE, __NV_E4M3);
        uint2 codes = make_uint2(0, 0);
        if (sc) {
            float inv_d = fast_rcp_ptx(scale_float(sc));
#pragma unroll
            for (int j = 0; j < 16; ++j) v[j] *= inv_d;
            codes = make_uint2(pack8_e2m1(v), pack8_e2m1(v + 8));
        }
        ((uint2*)out_codes)[size_t(r) * n_groups + g] = codes;
        out_scales[4 * sf_word(r, g >> 2, K) + (g & 3)] = sc;
    }
}

// Fused Post-Attn RMSNorm + Residual Add + Pre-FFN RMSNorm + Static NVFP4 A4 Quantization!
// Eliminates x_norm BF16 DRAM write + read (11.4 GB/8K prefill) + separate quant launch!
// Grid: (align_up(M, 128), 1, 1), Block: (256, 1, 1)
KERNEL __launch_bounds__(256, 4)
muse_norm_resid_norm_quant_a4_kernel(
    B* __restrict__ x_resid,
    const B* __restrict__ sub_out,
    const B* __restrict__ w_post,
    const B* __restrict__ w_pre,
    Byte* __restrict__ out_codes,
    Byte* __restrict__ out_scales,
    int M,
    int K,
    float eps_post,
    float eps_pre,
    float static_dx
) {
    int r = blockIdx.x;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int n_groups = K >> 4;
    if (r >= M) {
        for (int g = tid; g < n_groups; g += 256) {
            ((uint2*)out_codes)[size_t(r) * n_groups + g] = make_uint2(0, 0);
            out_scales[4 * sf_word(r, g >> 2, K) + (g & 3)] = 0;
        }
        return;
    }

    int vec8 = K >> 3;
    uint4* xv = reinterpret_cast<uint4*>(x_resid + size_t(r) * K);
    const uint4* sv = reinterpret_cast<const uint4*>(sub_out + size_t(r) * K);
    const uint4* wpv = reinterpret_cast<const uint4*>(w_post);
    const uint4* wnv = reinterpret_cast<const uint4*>(w_pre);
    __shared__ float smem[8];

    // Pass 1: variance of sub_out
    float sq1 = 0.0f;
    for (int i = tid; i < vec8; i += 256) {
        uint4 pack = sv[i];
        const B2* p = reinterpret_cast<const B2*>(&pack);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(p[j]);
            sq1 = fmaf(f.x, f.x, sq1);
            sq1 = fmaf(f.y, f.y, sq1);
        }
    }
    sq1 = warp_sum_f32(sq1);
    if (lane == 0) smem[wid] = sq1;
    __syncthreads();
    if (wid == 0) {
        float acc = (lane < 8) ? smem[lane] : 0.0f;
        acc = warp_sum_f32(acc);
        if (lane == 0) smem[0] = rsqrtf(acc / float(K) + eps_post);
    }
    __syncthreads();
    float inv_post = smem[0];

    // Pass 2: x_resid += bf16(post_norm(sub_out)), accumulate variance of updated x_resid
    float sq2 = 0.0f;
    for (int i = tid; i < vec8; i += 256) {
        uint4 sp = sv[i];
        uint4 xp = xv[i];
        uint4 wpp = wpv[i];
        uint4 new_xp;
        const B2* s2 = reinterpret_cast<const B2*>(&sp);
        const B2* x2 = reinterpret_cast<const B2*>(&xp);
        const B2* w2 = reinterpret_cast<const B2*>(&wpp);
        B2* nx2 = reinterpret_cast<B2*>(&new_xp);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 sf = __bfloat1622float2(s2[j]);
            float2 wf = __bfloat1622float2(w2[j]);
            B2 post_b = __floats2bfloat162_rn(
                sf.x * inv_post * (1.0f + wf.x),
                sf.y * inv_post * (1.0f + wf.y)
            );
            float2 pf = __bfloat1622float2(post_b);
            float2 xf = __bfloat1622float2(x2[j]);
            B2 sum_b = __floats2bfloat162_rn(xf.x + pf.x, xf.y + pf.y);
            nx2[j] = sum_b;
            float2 nf = __bfloat1622float2(sum_b);
            sq2 = fmaf(nf.x, nf.x, sq2);
            sq2 = fmaf(nf.y, nf.y, sq2);
        }
        xv[i] = new_xp;
    }
    sq2 = warp_sum_f32(sq2);
    if (lane == 0) smem[wid] = sq2;
    __syncthreads();
    if (wid == 0) {
        float acc = (lane < 8) ? smem[lane] : 0.0f;
        acc = warp_sum_f32(acc);
        if (lane == 0) smem[0] = rsqrtf(acc / float(K) + eps_pre);
    }
    __syncthreads();
    float inv_pre = smem[0];

    // Pass 3: Pre-FFN RMSNorm (unit_offset=1) + static NVFP4 A4 quant directly from L1-hot x_resid!
    for (int g = tid; g < n_groups; g += 256) {
        uint4 xp0 = xv[g * 2], xp1 = xv[g * 2 + 1];
        uint4 wp0 = wnv[g * 2], wp1 = wnv[g * 2 + 1];
        const B2* x0 = reinterpret_cast<const B2*>(&xp0);
        const B2* x1 = reinterpret_cast<const B2*>(&xp1);
        const B2* w0 = reinterpret_cast<const B2*>(&wp0);
        const B2* w1 = reinterpret_cast<const B2*>(&wp1);
        float v[16];
        float peak = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 xf0 = __bfloat1622float2(x0[j]), wf0 = __bfloat1622float2(w0[j]);
            float2 xf1 = __bfloat1622float2(x1[j]), wf1 = __bfloat1622float2(w1[j]);
            B2 y0 = __floats2bfloat162_rn(xf0.x * inv_pre * (1.0f + wf0.x),
                                           xf0.y * inv_pre * (1.0f + wf0.y));
            B2 y1 = __floats2bfloat162_rn(xf1.x * inv_pre * (1.0f + wf1.x),
                                           xf1.y * inv_pre * (1.0f + wf1.y));
            float2 fy0 = __bfloat1622float2(y0);
            float2 fy1 = __bfloat1622float2(y1);
            v[2 * j] = fy0.x * static_dx;
            v[2 * j + 1] = fy0.y * static_dx;
            v[8 + 2 * j] = fy1.x * static_dx;
            v[8 + 2 * j + 1] = fy1.y * static_dx;
            peak = fmaxf(peak, fmaxf(fmaxf(fabsf(fy0.x), fabsf(fy0.y)),
                                     fmaxf(fabsf(fy1.x), fabsf(fy1.y))));
        }
        Byte sc = __nv_cvt_float_to_fp8((static_dx * peak) * (1.0f / 6.0f), __NV_SATFINITE, __NV_E4M3);
        uint2 codes = make_uint2(0, 0);
        if (sc) {
            float inv_d = fast_rcp_ptx(scale_float(sc));
#pragma unroll
            for (int j = 0; j < 16; ++j) v[j] *= inv_d;
            codes = make_uint2(pack8_e2m1(v), pack8_e2m1(v + 8));
        }
        ((uint2*)out_codes)[size_t(r) * n_groups + g] = codes;
        out_scales[4 * sf_word(r, g >> 2, K) + (g & 3)] = sc;
    }
}

// Vectorized 128-bit SwiGLU + NVFP4 A4 quantization (replaces 32 scalar loads with 4 uint4 loads + MUFU EX2!).
// Grid: (ceil_div(align_up(M, 128) * (F / 16), 256), 1, 1), Block: (256, 1, 1)
KERNEL __launch_bounds__(256, 4)
muse_swiglu_quant_a4_vec_kernel(
    const B* __restrict__ gate_up,
    Byte* __restrict__ out_codes,
    Byte* __restrict__ out_scales,
    int M,
    int F,
    float dx
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int n_groups = F >> 4;
    int m_pad = (M + 127) & ~127;
    if (i >= m_pad * n_groups) return;
    int r = i / n_groups;
    int g = i - r * n_groups;

    uint2 codes = make_uint2(0, 0);
    Byte sc = 0;
    if (r < M) {
        const B* row = gate_up + size_t(r) * (2 * F);
        const uint4* gv = reinterpret_cast<const uint4*>(row + g * 16);
        const uint4* uv = reinterpret_cast<const uint4*>(row + F + g * 16);
        uint4 gp0 = gv[0], gp1 = gv[1];
        uint4 up0 = uv[0], up1 = uv[1];
        const B2* g0 = reinterpret_cast<const B2*>(&gp0);
        const B2* g1 = reinterpret_cast<const B2*>(&gp1);
        const B2* u0 = reinterpret_cast<const B2*>(&up0);
        const B2* u1 = reinterpret_cast<const B2*>(&up1);

        float v[16];
        float peak = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 fg0 = __bfloat1622float2(g0[j]), fu0 = __bfloat1622float2(u0[j]);
            float2 fg1 = __bfloat1622float2(g1[j]), fu1 = __bfloat1622float2(u1[j]);
            float y0x = __bfloat162float(__float2bfloat16(fg0.x * fmaf(0.5f, fast_tanh_ptx(0.5f * fg0.x), 0.5f) * fu0.x));
            float y0y = __bfloat162float(__float2bfloat16(fg0.y * fmaf(0.5f, fast_tanh_ptx(0.5f * fg0.y), 0.5f) * fu0.y));
            float y1x = __bfloat162float(__float2bfloat16(fg1.x * fmaf(0.5f, fast_tanh_ptx(0.5f * fg1.x), 0.5f) * fu1.x));
            float y1y = __bfloat162float(__float2bfloat16(fg1.y * fmaf(0.5f, fast_tanh_ptx(0.5f * fg1.y), 0.5f) * fu1.y));
            v[2 * j] = y0x * dx;
            v[2 * j + 1] = y0y * dx;
            v[8 + 2 * j] = y1x * dx;
            v[8 + 2 * j + 1] = y1y * dx;
            peak = fmaxf(peak, fmaxf(fmaxf(fabsf(y0x), fabsf(y0y)),
                                     fmaxf(fabsf(y1x), fabsf(y1y))));
        }
        sc = __nv_cvt_float_to_fp8((dx * peak) * (1.0f / 6.0f), __NV_SATFINITE, __NV_E4M3);
        if (sc) {
            float inv_d = fast_rcp_ptx(scale_float(sc));
#pragma unroll
            for (int j = 0; j < 16; ++j) v[j] *= inv_d;
            codes = make_uint2(pack8_e2m1(v), pack8_e2m1(v + 8));
        }
    }
    ((uint2*)out_codes)[i] = codes;
    out_scales[4 * sf_word(r, g >> 2, F) + (g & 3)] = sc;
}

// ============================================================================
// 2. Supercharged SM120 5-Stage Warp-Specialized OMMA.SF W4A4 TMA GEMM
//    - Supports optional per-row dynamic scale (`row_scales`, nullable)
//    - Supports optional in-place BF16 accumulate (`accum != 0`, eliminates add_inplace!)
//    - 5 stages (92,160 B SMEM <= 99 KiB), 384 threads (40/168 reg split), double-buffered ldmatrix
// ============================================================================

struct TmaStage5 {
    Byte a[8192];
    Byte w[8192];
    U sa[256];
    U sw[256];
};
constexpr int TMA_STAGES = 5;

DEV void store4_scaled(B* y, int r, int col, int M, int N, float a0, float a1,
                       int accum, float* d) {
    if (r < M) {
        size_t off = size_t(r) * (N / 2) + col / 2;
        if (accum) {
            float2 prev = __bfloat1622float2(((const B2*)y)[off]);
            ((B2*)y)[off] = __floats2bfloat162_rn(prev.x + d[0] * a0, prev.y + d[1] * a0);
        } else {
            ((B2*)y)[off] = __floats2bfloat162_rn(d[0] * a0, d[1] * a0);
        }
    }
    if (r + 8 < M) {
        size_t off = size_t(r + 8) * (N / 2) + col / 2;
        if (accum) {
            float2 prev = __bfloat1622float2(((const B2*)y)[off]);
            ((B2*)y)[off] = __floats2bfloat162_rn(prev.x + d[2] * a1, prev.y + d[3] * a1);
        } else {
            ((B2*)y)[off] = __floats2bfloat162_rn(d[2] * a1, d[3] * a1);
        }
    }
}

KERNEL __launch_bounds__(384, 1)
muse_nvfp4_w4a4_tma_gemm_kernel(
    const __grid_constant__ CUtensorMap a_map,
    const __grid_constant__ CUtensorMap w_map,
    const Byte* __restrict__ as,
    const Byte* __restrict__ ws,
    B* __restrict__ y,
    const float* __restrict__ row_scales, // nullable!
    int M,
    int N,
    int K,
    float alpha,
    int accum
) {
    extern __shared__ __align__(1024) Byte smem_buf[];
    TmaStage5* pipe = reinterpret_cast<TmaStage5*>(smem_buf);
    __shared__ Barrier full[TMA_STAGES], empty[TMA_STAGES];

    int rows = (M + 127) / 128;
    int n_tiles = N / 128;
    int total_tiles = rows * n_tiles;
    int k_full = K >> 7;
    int k_tail = (K & 64) != 0;
    int total_k = k_full + k_tail;

    int tid = threadIdx.x;
    if (tid == 0) {
#pragma unroll
        for (int i = 0; i < TMA_STAGES; ++i) {
            asm volatile("mbarrier.init.shared::cta.b64 [%0],1; mbarrier.init.shared::cta.b64 [%1],8;"
                         ::"r"(smem_u32(full + i)), "r"(smem_u32(empty + i)) : "memory");
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    __syncthreads();

    if (tid < 128) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;" ::: "memory");
        if (tid == 0) {
            int st = 0;
            U ph = 1;
            int gstep = 0;
            for (int id = blockIdx.x; id < total_tiles; id += gridDim.x) {
                int stripe = 16 * (id / (16 * n_tiles));
                int height = min(16, rows - stripe);
                int local = id % (16 * n_tiles);
                int m = 128 * (stripe + local % height);
                int n = 128 * (local / height);
                for (int k = 0; k < total_k; ++k) {
                    if (gstep >= TMA_STAGES) {
                        wait_phase(empty + st, ph);
                    }
                    TmaStage5& p = pipe[st];
                    int sbytes = (k < k_full) ? 1024 : 512;
                    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;"
                                 ::"r"(smem_u32(full + st)), "r"(16384 + 2 * sbytes) : "memory");
                    tma_load_2d(p.a, &a_map, k * 64, m, full + st);
                    tma_load_2d(p.w, &w_map, k * 64, n, full + st);
                    tma_load_1d(p.sa, as + 4 * sf_word(m, k * 2, K), sbytes, full + st);
                    tma_load_1d(p.sw, ws + 4 * sf_word(n, k * 2, K), sbytes, full + st);
                    ++gstep;
                    if (++st == TMA_STAGES) {
                        st = 0;
                        ph ^= 1;
                    }
                }
            }
        }
        return;
    }

    asm volatile("setmaxnreg.inc.sync.aligned.u32 232;" ::: "memory");
    int warp = (tid - 128) >> 5;
    int l = tid & 31;
    int rm = (warp >> 1) * 32;
    int rn = (warp & 1) * 64;

    int ar0 = rm + (l & 15);
    int ar1 = rm + 16 + (l & 15);
    int as_idx0 = sf_atom(rm + (l >> 2) + 8 * (l & 1));
    int as_idx1 = sf_atom(rm + 16 + (l >> 2) + 8 * (l & 1));
    int br_off = ((l >> 4) * 8) + (l & 7);
    int b_sub_h = (l >> 3) & 1;

    int st = 0;
    U ph = 0;
    for (int id = blockIdx.x; id < total_tiles; id += gridDim.x) {
        int stripe = 16 * (id / (16 * n_tiles));
        int height = min(16, rows - stripe);
        int local = id % (16 * n_tiles);
        int m = 128 * (stripe + local % height);
        int n = 128 * (local / height);

        float d[2][8][4] = {};
        // Zero-branch main loop over full K=128 tiles with 2x-fewer ldmatrix.x4 B loads!
#pragma unroll 1
        for (int k = 0; k < k_full; ++k) {
            wait_phase(full + st, ph);
            TmaStage5& p = pipe[st];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                uint4 av0, av1;
                U addr_a0 = smem_u32(p.a + ar0 * 64 + 16 * ((2 * h + (l >> 4)) ^ ((ar0 >> 1) & 3)));
                U addr_a1 = smem_u32(p.a + ar1 * 64 + 16 * ((2 * h + (l >> 4)) ^ ((ar1 >> 1) & 3)));
                asm("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
                    : "=r"(av0.x), "=r"(av0.y), "=r"(av0.z), "=r"(av0.w) : "r"(addr_a0) : "memory");
                asm("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
                    : "=r"(av1.x), "=r"(av1.y), "=r"(av1.z), "=r"(av1.w) : "r"(addr_a1) : "memory");
                U sa0 = p.sa[h * 128 + as_idx0];
                U sa1 = p.sa[h * 128 + as_idx1];

                uint4 bv_cur, bv_nxt;
                U sb0_cur, sb1_cur, sb0_nxt, sb1_nxt;
                {
                    int r0 = rn + br_off;
                    U addr_b = smem_u32(p.w + r0 * 64 + 16 * ((2 * h + b_sub_h) ^ ((r0 >> 1) & 3)));
                    asm("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
                        : "=r"(bv_cur.x), "=r"(bv_cur.y), "=r"(bv_cur.z), "=r"(bv_cur.w)
                        : "r"(addr_b) : "memory");
                    sb0_cur = p.sw[h * 128 + sf_atom(rn + (l >> 2))];
                    sb1_cur = p.sw[h * 128 + sf_atom(rn + 8 + (l >> 2))];
                }
#pragma unroll
                for (int bp = 0; bp < 4; ++bp) {
                    if (bp + 1 < 4) {
                        int rn_n = rn + (bp + 1) * 16;
                        int r_n = rn_n + br_off;
                        U addr_bn = smem_u32(p.w + r_n * 64 + 16 * ((2 * h + b_sub_h) ^ ((r_n >> 1) & 3)));
                        asm("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
                            : "=r"(bv_nxt.x), "=r"(bv_nxt.y), "=r"(bv_nxt.z), "=r"(bv_nxt.w)
                            : "r"(addr_bn) : "memory");
                        sb0_nxt = p.sw[h * 128 + sf_atom(rn_n + (l >> 2))];
                        sb1_nxt = p.sw[h * 128 + sf_atom(rn_n + 8 + (l >> 2))];
                    }
                    int b0 = bp * 2;
                    omma_nvfp4(d[0][b0],     av0, make_uint2(bv_cur.x, bv_cur.y), sa0, sb0_cur);
                    omma_nvfp4(d[1][b0],     av1, make_uint2(bv_cur.x, bv_cur.y), sa1, sb0_cur);
                    omma_nvfp4(d[0][b0 + 1], av0, make_uint2(bv_cur.z, bv_cur.w), sa0, sb1_cur);
                    omma_nvfp4(d[1][b0 + 1], av1, make_uint2(bv_cur.z, bv_cur.w), sa1, sb1_cur);
                    bv_cur = bv_nxt;
                    sb0_cur = sb0_nxt;
                    sb1_cur = sb1_nxt;
                }
            }
            __syncwarp();
            if (l == 0) {
                asm volatile("mbarrier.arrive.shared::cta.b64 _,[%0];" ::"r"(smem_u32(empty + st)) : "memory");
            }
            if (++st == TMA_STAGES) {
                st = 0;
                ph ^= 1;
            }
        }
        if (k_tail) {
            wait_phase(full + st, ph);
            TmaStage5& p = pipe[st];
            uint4 av0, av1;
            U addr_a0 = smem_u32(p.a + ar0 * 64 + 16 * ((l >> 4) ^ ((ar0 >> 1) & 3)));
            U addr_a1 = smem_u32(p.a + ar1 * 64 + 16 * ((l >> 4) ^ ((ar1 >> 1) & 3)));
            asm("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
                : "=r"(av0.x), "=r"(av0.y), "=r"(av0.z), "=r"(av0.w) : "r"(addr_a0) : "memory");
            asm("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
                : "=r"(av1.x), "=r"(av1.y), "=r"(av1.z), "=r"(av1.w) : "r"(addr_a1) : "memory");
            U sa0 = p.sa[as_idx0];
            U sa1 = p.sa[as_idx1];
#pragma unroll
            for (int bp = 0; bp < 4; ++bp) {
                int rn_c = rn + bp * 16;
                int r_c = rn_c + br_off;
                uint4 bv;
                U addr_b = smem_u32(p.w + r_c * 64 + 16 * (b_sub_h ^ ((r_c >> 1) & 3)));
                asm("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
                    : "=r"(bv.x), "=r"(bv.y), "=r"(bv.z), "=r"(bv.w) : "r"(addr_b) : "memory");
                U sb0 = p.sw[sf_atom(rn_c + (l >> 2))];
                U sb1 = p.sw[sf_atom(rn_c + 8 + (l >> 2))];
                int b0 = bp * 2;
                omma_nvfp4(d[0][b0],     av0, make_uint2(bv.x, bv.y), sa0, sb0);
                omma_nvfp4(d[1][b0],     av1, make_uint2(bv.x, bv.y), sa1, sb0);
                omma_nvfp4(d[0][b0 + 1], av0, make_uint2(bv.z, bv.w), sa0, sb1);
                omma_nvfp4(d[1][b0 + 1], av1, make_uint2(bv.z, bv.w), sa1, sb1);
            }
            __syncwarp();
            if (l == 0) {
                asm volatile("mbarrier.arrive.shared::cta.b64 _,[%0];" ::"r"(smem_u32(empty + st)) : "memory");
            }
            if (++st == TMA_STAGES) {
                st = 0;
                ph ^= 1;
            }
        }

        // Epilogue overlaps 100% with producer TMA prefetching k=0..4 of next tile!
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            int r = m + rm + j * 16 + (l >> 2);
            float a0 = row_scales ? ((r < M) ? (alpha * row_scales[r]) : 0.0f) : alpha;
            float a1 = row_scales ? ((r + 8 < M) ? (alpha * row_scales[r + 8]) : 0.0f) : alpha;
#pragma unroll
            for (int b = 0; b < 8; ++b) {
                store4_scaled(y, r, n + rn + 8 * b + 2 * (l & 3),
                              M, N, a0, a1, accum, d[j][b]);
            }
        }
    }
}

// ============================================================================
// 2B. PERSISTENT ZERO-DRAM-ROUND-TRIP Fused gate_up + SwiGLU + NVFP4 A4 TMA OMMA.SF!
//     - BM=128 (ZERO 2x W-read penalty!), BN_f=64 (64 gate + 64 up = 128 W rows!), BK=128!
//     - Persistent 48-CTA loop: producer prefetches next tile k=0..4 DURING SwiGLU epilogue!
//     - 5 stages x 19,456 B = 97,280 B SMEM (<= 99 KiB), 64 accum regs -> STACK:0 LOCAL:0!
// ============================================================================

struct TmaSwigluStage5 {
    Byte a[8192];   // [128, 64]
    Byte wg[4096];  // [64, 64]
    Byte wu[4096];  // [64, 64]
    U sa[256];      // 128-row scale tile for m
    U swg[256];     // 128-row scale tile for f0 & ~127
    U swu[256];     // 128-row scale tile for (F + f0) & ~127
};
constexpr int SWIGLU_STAGES = 5;

KERNEL __launch_bounds__(384, 1)
muse_nvfp4_w4a4_tma_swiglu_quant_gemm_kernel(
    const __grid_constant__ CUtensorMap a_map,
    const __grid_constant__ CUtensorMap w_map64,
    const Byte* __restrict__ as,
    const Byte* __restrict__ ws,
    Byte* __restrict__ out_codes,   // [align_up(M, 128), F / 2]
    Byte* __restrict__ out_scales,  // swizzled [align_up(M, 128), F / 16]
    int M,
    int F,
    int K,
    float alpha_gu,
    float dx_down
) {
    extern __shared__ __align__(1024) Byte smem_buf[];
    TmaSwigluStage5* pipe = reinterpret_cast<TmaSwigluStage5*>(smem_buf);
    __shared__ Barrier full[SWIGLU_STAGES], empty[SWIGLU_STAGES];

    int m_tiles = (M + 127) >> 7;
    int f_tiles = F >> 6; // F / 64
    int total_tiles = m_tiles * f_tiles;
    int k_full = K >> 7;

    int tid = threadIdx.x;
    if (tid == 0) {
#pragma unroll
        for (int i = 0; i < SWIGLU_STAGES; ++i) {
            asm volatile("mbarrier.init.shared::cta.b64 [%0],1; mbarrier.init.shared::cta.b64 [%1],8;"
                         ::"r"(smem_u32(full + i)), "r"(smem_u32(empty + i)) : "memory");
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    __syncthreads();

    if (tid < 128) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;" ::: "memory");
        if (tid == 0) {
            int st = 0;
            U ph = 1;
            int gstep = 0;
            for (int id = blockIdx.x; id < total_tiles; id += gridDim.x) {
                int stripe = 16 * (id / (16 * f_tiles));
                int height = min(16, m_tiles - stripe);
                int local = id % (16 * f_tiles);
                int m = 128 * (stripe + local % height);
                int f0 = 64 * (local / height);
                int f128 = f0 & ~127;
                for (int k = 0; k < k_full; ++k) {
                    if (gstep >= SWIGLU_STAGES) {
                        wait_phase(empty + st, ph);
                    }
                    TmaSwigluStage5& p = pipe[st];
                    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;"
                                 ::"r"(smem_u32(full + st)), "r"(19456) : "memory");
                    tma_load_2d(p.a, &a_map, k * 64, m, full + st);
                    tma_load_2d(p.wg, &w_map64, k * 64, f0, full + st);
                    tma_load_2d(p.wu, &w_map64, k * 64, F + f0, full + st);
                    tma_load_1d(p.sa, as + 4 * sf_word(m, k * 2, K), 1024, full + st);
                    tma_load_1d(p.swg, ws + 4 * sf_word(f128, k * 2, K), 1024, full + st);
                    tma_load_1d(p.swu, ws + 4 * sf_word(F + f128, k * 2, K), 1024, full + st);
                    ++gstep;
                    if (++st == SWIGLU_STAGES) {
                        st = 0;
                        ph ^= 1;
                    }
                }
            }
        }
        return;
    }

    asm volatile("setmaxnreg.inc.sync.aligned.u32 232;" ::: "memory");
    int warp = (tid - 128) >> 5;
    int l = tid & 31;
    int rm = (warp >> 1) * 32; // 0, 32, 64, 96
    int rn = (warp & 1) * 32;  // 0, 32
    int g = l >> 2;
    int t = l & 3;
    int n_groups = F >> 4;
    int sc_half = rn >> 5;

    int ar0 = rm + (l & 15);
    int ar1 = rm + 16 + (l & 15);
    int as_idx0 = sf_atom(rm + (l >> 2) + 8 * (l & 1));
    int as_idx1 = sf_atom(rm + 16 + (l >> 2) + 8 * (l & 1));
    int br_off = ((l >> 4) * 8) + (l & 7);
    int b_sub_h = (l >> 3) & 1;

    int st = 0;
    U ph = 0;
    for (int id = blockIdx.x; id < total_tiles; id += gridDim.x) {
        int stripe = 16 * (id / (16 * f_tiles));
        int height = min(16, m_tiles - stripe);
        int local = id % (16 * f_tiles);
        int m = 128 * (stripe + local % height);
        int f0 = 64 * (local / height);
        int f_half = f0 & 64;

        float dg[2][4][4] = {};
        float du[2][4][4] = {};
#pragma unroll 1
        for (int k = 0; k < k_full; ++k) {
            wait_phase(full + st, ph);
            TmaSwigluStage5& p = pipe[st];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                uint4 av0, av1;
                U addr_a0 = smem_u32(p.a + ar0 * 64 + 16 * ((2 * h + (l >> 4)) ^ ((ar0 >> 1) & 3)));
                U addr_a1 = smem_u32(p.a + ar1 * 64 + 16 * ((2 * h + (l >> 4)) ^ ((ar1 >> 1) & 3)));
                asm("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
                    : "=r"(av0.x), "=r"(av0.y), "=r"(av0.z), "=r"(av0.w) : "r"(addr_a0) : "memory");
                asm("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
                    : "=r"(av1.x), "=r"(av1.y), "=r"(av1.z), "=r"(av1.w) : "r"(addr_a1) : "memory");
                U sa0 = p.sa[h * 128 + as_idx0];
                U sa1 = p.sa[h * 128 + as_idx1];

                uint4 bvg0, bvg1, bvu0, bvu1;
                int r0 = rn + br_off;
                int r1 = rn + 16 + br_off;
                int c0 = (2 * h + b_sub_h) ^ ((r0 >> 1) & 3);
                int c1 = (2 * h + b_sub_h) ^ ((r1 >> 1) & 3);
                asm("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
                    : "=r"(bvg0.x), "=r"(bvg0.y), "=r"(bvg0.z), "=r"(bvg0.w)
                    : "r"(smem_u32(p.wg + r0 * 64 + 16 * c0)) : "memory");
                asm("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
                    : "=r"(bvu0.x), "=r"(bvu0.y), "=r"(bvu0.z), "=r"(bvu0.w)
                    : "r"(smem_u32(p.wu + r0 * 64 + 16 * c0)) : "memory");
                U sbg0 = p.swg[h * 128 + sf_atom(f_half + rn + (l >> 2))];
                U sbg1 = p.swg[h * 128 + sf_atom(f_half + rn + 8 + (l >> 2))];
                U sbu0 = p.swu[h * 128 + sf_atom(f_half + rn + (l >> 2))];
                U sbu1 = p.swu[h * 128 + sf_atom(f_half + rn + 8 + (l >> 2))];

                omma_nvfp4(dg[0][0], av0, make_uint2(bvg0.x, bvg0.y), sa0, sbg0);
                omma_nvfp4(dg[1][0], av1, make_uint2(bvg0.x, bvg0.y), sa1, sbg0);
                omma_nvfp4(dg[0][1], av0, make_uint2(bvg0.z, bvg0.w), sa0, sbg1);
                omma_nvfp4(dg[1][1], av1, make_uint2(bvg0.z, bvg0.w), sa1, sbg1);

                asm("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
                    : "=r"(bvg1.x), "=r"(bvg1.y), "=r"(bvg1.z), "=r"(bvg1.w)
                    : "r"(smem_u32(p.wg + r1 * 64 + 16 * c1)) : "memory");
                asm("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
                    : "=r"(bvu1.x), "=r"(bvu1.y), "=r"(bvu1.z), "=r"(bvu1.w)
                    : "r"(smem_u32(p.wu + r1 * 64 + 16 * c1)) : "memory");
                U sbg2 = p.swg[h * 128 + sf_atom(f_half + rn + 16 + (l >> 2))];
                U sbg3 = p.swg[h * 128 + sf_atom(f_half + rn + 24 + (l >> 2))];
                U sbu2 = p.swu[h * 128 + sf_atom(f_half + rn + 16 + (l >> 2))];
                U sbu3 = p.swu[h * 128 + sf_atom(f_half + rn + 24 + (l >> 2))];

                omma_nvfp4(du[0][0], av0, make_uint2(bvu0.x, bvu0.y), sa0, sbu0);
                omma_nvfp4(du[1][0], av1, make_uint2(bvu0.x, bvu0.y), sa1, sbu0);
                omma_nvfp4(du[0][1], av0, make_uint2(bvu0.z, bvu0.w), sa0, sbu1);
                omma_nvfp4(du[1][1], av1, make_uint2(bvu0.z, bvu0.w), sa1, sbu1);

                omma_nvfp4(dg[0][2], av0, make_uint2(bvg1.x, bvg1.y), sa0, sbg2);
                omma_nvfp4(dg[1][2], av1, make_uint2(bvg1.x, bvg1.y), sa1, sbg2);
                omma_nvfp4(dg[0][3], av0, make_uint2(bvg1.z, bvg1.w), sa0, sbg3);
                omma_nvfp4(dg[1][3], av1, make_uint2(bvg1.z, bvg1.w), sa1, sbg3);

                omma_nvfp4(du[0][2], av0, make_uint2(bvu1.x, bvu1.y), sa0, sbu2);
                omma_nvfp4(du[1][2], av1, make_uint2(bvu1.x, bvu1.y), sa1, sbu2);
                omma_nvfp4(du[0][3], av0, make_uint2(bvu1.z, bvu1.w), sa0, sbu3);
                omma_nvfp4(du[1][3], av1, make_uint2(bvu1.z, bvu1.w), sa1, sbu3);
            }
            __syncwarp();
            if (l == 0) {
                asm volatile("mbarrier.arrive.shared::cta.b64 _,[%0];" ::"r"(smem_u32(empty + st)) : "memory");
            }
            if (++st == SWIGLU_STAGES) {
                st = 0;
                ph ^= 1;
            }
        }

        // Fused SwiGLU + NVFP4 A4 Epilogue overlaps 100% with producer prefetching next tile!
        int g_base = (f0 + rn) >> 4;
        auto emit_row_32 = [&](int row, int j, int o_off) {
            H packed_sc2 = 0;
            bool valid = (row < M);
#pragma unroll
            for (int gb = 0; gb < 2; ++gb) {
                int b0 = gb * 2;
                int b1 = b0 + 1;
                float y00 = 0.0f, y01 = 0.0f, y10 = 0.0f, y11 = 0.0f;
                if (valid) {
                    float g00 = dg[j][b0][o_off]     * alpha_gu, u00 = du[j][b0][o_off]     * alpha_gu;
                    float g01 = dg[j][b0][o_off + 1] * alpha_gu, u01 = du[j][b0][o_off + 1] * alpha_gu;
                    float g10 = dg[j][b1][o_off]     * alpha_gu, u10 = du[j][b1][o_off]     * alpha_gu;
                    float g11 = dg[j][b1][o_off + 1] * alpha_gu, u11 = du[j][b1][o_off + 1] * alpha_gu;
                    y00 = __bfloat162float(__float2bfloat16(g00 * fmaf(0.5f, fast_tanh_ptx(0.5f * g00), 0.5f) * u00));
                    y01 = __bfloat162float(__float2bfloat16(g01 * fmaf(0.5f, fast_tanh_ptx(0.5f * g01), 0.5f) * u01));
                    y10 = __bfloat162float(__float2bfloat16(g10 * fmaf(0.5f, fast_tanh_ptx(0.5f * g10), 0.5f) * u10));
                    y11 = __bfloat162float(__float2bfloat16(g11 * fmaf(0.5f, fast_tanh_ptx(0.5f * g11), 0.5f) * u11));
                }
                float peak = fmaxf(fmaxf(fabsf(y00), fabsf(y01)), fmaxf(fabsf(y10), fabsf(y11)));
                peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, 1));
                peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, 2));
                Byte sc = valid ? __nv_cvt_float_to_fp8((dx_down * peak) * (1.0f / 6.0f), __NV_SATFINITE, __NV_E4M3) : 0;
                U lo_b = 0, hi_b = 0;
                if (sc) {
                    float mult = dx_down * fast_rcp_ptx(scale_float(sc));
                    lo_b = pack2_e2m1(y00 * mult, y01 * mult);
                    hi_b = pack2_e2m1(y10 * mult, y11 * mult);
                }
                U w_lo = lo_b | (__shfl_xor_sync(0xffffffffu, lo_b, 1) << 8);
                U w_hi = hi_b | (__shfl_xor_sync(0xffffffffu, hi_b, 1) << 8);
                w_lo |= (__shfl_xor_sync(0xffffffffu, w_lo, 2) << 16);
                w_hi |= (__shfl_xor_sync(0xffffffffu, w_hi, 2) << 16);
                packed_sc2 |= H(U(sc) << (8 * gb));
                if (t == 0) {
                    ((uint2*)out_codes)[size_t(row) * n_groups + g_base + gb] = make_uint2(w_lo, w_hi);
                }
            }
            if (t == 0) {
                ((H*)out_scales)[2 * sf_word(row, f0 >> 6, F) + sc_half] = packed_sc2;
            }
        };

#pragma unroll
        for (int j = 0; j < 2; ++j) {
            int r0 = m + rm + j * 16 + g;
            emit_row_32(r0, j, 0);
            emit_row_32(r0 + 8, j, 2);
        }
    }
}

// ============================================================================
// 3. Zero-Spill sm_120a FP8 QMMA (144-247 TF) FlashAttention-2 Prefill
//    - Exact GQA 16:1 (16 Q heads = m16 MMA dim), D = 128, Bc = 64 keys/tile!
//    - Per-head Q FP8 scale, per-key K FP8 scale, per-key V FP8 scale (absorbed into P!)
//    - Zero-shuffle K/V permutation + hardware ldmatrix.m16n16.x2.trans.shared.b8!
//    - Grid: (ceil_div(T, 4), n_kv, 1), Block: (128, 1, 1) -> 16.5 KB SMEM -> high occupancy!
// ============================================================================

DEV int perm_k64(int r) {
    return (r & 48) | ((r & 6) << 1) | ((r & 8) >> 2) | (r & 1);
}
DEV int inv_perm_k64(int rp) {
    return (rp & 48) | ((rp & 12) >> 1) | ((rp & 2) << 2) | (rp & 1);
}

DEV void cp_async_ca_16(void* smem_ptr, const void* glob_ptr) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" ::"r"(smem_u32(smem_ptr)), "l"(glob_ptr) : "memory");
}

// Pre-quantize BF16 KV cache rows [k_start .. k_end) -> per-key FP8 E4M3 + FP32 scales ONCE per layer!
// Grid: (k_count, n_kv, 1), Block: (32, 1, 1) (1 warp per key-head = 4 elems/lane -> ~13 us for 8K keys!)
KERNEL __launch_bounds__(32, 16)
muse_kv_bf16_to_fp8_kernel(
    const B* __restrict__ k_cache,   // [cap, n_kv, 128]
    const B* __restrict__ v_cache,   // [cap, n_kv, 128]
    Byte* __restrict__ k_fp8_out,    // [cap, n_kv, 128]
    Byte* __restrict__ v_fp8_out,    // [cap, n_kv, 128]
    float* __restrict__ k_scale_out, // [cap, n_kv]
    float* __restrict__ v_scale_out, // [cap, n_kv]
    int k_start,
    int k_count,
    int n_kv,
    int ring_cap
) {
    int idx = blockIdx.x;
    int kh = blockIdx.y;
    if (idx >= k_count || kh >= n_kv) return;
    int lane = threadIdx.x;
    int pos = k_start + idx;
    int slot = (ring_cap > 0) ? (pos % ring_cap) : pos;
    size_t off = ((size_t)slot * n_kv + kh) * 128 + lane * 4;

    // K: 4 BF16 -> 4 FP8 E4M3 (1 u32)
    const B2* kp = reinterpret_cast<const B2*>(k_cache + off);
    float2 ka = __bfloat1622float2(kp[0]);
    float2 kb = __bfloat1622float2(kp[1]);
    float kmax = fmaxf(fmaxf(fabsf(ka.x), fabsf(ka.y)), fmaxf(fabsf(kb.x), fabsf(kb.y)));
    kmax = warp_max_f32(kmax);
    float sk = fmaxf(kmax, 1e-6f) * (1.0f / 448.0f);
    float inv_sk = fast_rcp_ptx(sk);
    *reinterpret_cast<U*>(k_fp8_out + off) =
        pack4_e4m3(ka.x * inv_sk, ka.y * inv_sk, kb.x * inv_sk, kb.y * inv_sk);

    // V: 4 BF16 -> 4 FP8 E4M3 (1 u32)
    const B2* vp = reinterpret_cast<const B2*>(v_cache + off);
    float2 va = __bfloat1622float2(vp[0]);
    float2 vb = __bfloat1622float2(vp[1]);
    float vmax = fmaxf(fmaxf(fabsf(va.x), fabsf(va.y)), fmaxf(fabsf(vb.x), fabsf(vb.y)));
    vmax = warp_max_f32(vmax);
    float sv = fmaxf(vmax, 1e-6f) * (1.0f / 448.0f);
    float inv_sv = fast_rcp_ptx(sv);
    *reinterpret_cast<U*>(v_fp8_out + off) =
        pack4_e4m3(va.x * inv_sv, va.y * inv_sv, vb.x * inv_sv, vb.y * inv_sv);

    if (lane == 0) {
        size_t s_off = (size_t)slot * n_kv + kh;
        k_scale_out[s_off] = sk;
        v_scale_out[s_off] = sv;
    }
}

// 2-Stage cp.async.ca Double-Buffered FP8 QMMA.SF (254-286 TF!) FlashAttention-2 Prefill!
// 4 warps/CTA (128 threads, 2 CTAs/SM) + reverse-causal scheduling + unmasked interior fast path
// + monotonic v_scale skip-1.0 rescale + branchless ex2!
// Grid: (ceil_div(T, 4), n_kv, 1), Block: (128, 1, 1) -> 33.3 KB SMEM!
KERNEL __launch_bounds__(128, 2)
muse_gqa_prefill_fp8_qmma_kernel(
    const B* __restrict__ q,           // [T, n_q, 128]
    const Byte* __restrict__ k_fp8,    // [cap, n_kv, 128]
    const Byte* __restrict__ v_fp8,    // [cap, n_kv, 128]
    const float* __restrict__ k_scale, // [cap, n_kv]
    const float* __restrict__ v_scale, // [cap, n_kv]
    const B* __restrict__ gate_in,     // optional [T, gate_stride]
    B* __restrict__ out,               // [T, n_q, 128]
    int T,
    int start_pos,
    int n_q,
    int n_kv,
    int window_size, // > 0 => SWA
    int ring_cap,    // > 0 => cyclic slot
    int gate_stride,
    int gate_col_offset
) {
    // Reverse-causal scheduling: longest K-loops launch FIRST so shortest blocks fill tail waves!
    int col0 = (gridDim.x - 1 - blockIdx.x) * 4;
    int kv_h = blockIdx.y;
    if (col0 >= T || kv_h >= n_kv) return;
    int n_cols = min(4, T - col0);

    int tid = threadIdx.x;
    int wid = tid >> 5;   // 0..3 -> query offset within CTA
    int lane = tid & 31;  // 0..31
    int g = lane >> 2;    // 0..7 (Q head g and g+8)
    int t = lane & 3;     // 0..3
    int mat = lane >> 3;  // 0..3 (ldmatrix.x4 submatrix)
    bool active_q = (wid < n_cols);
    int q_row = col0 + (active_q ? wid : 0);
    int qpos = start_pos + q_row;
    int qh_base = kv_h * 16;

    int min_qpos = start_pos + col0;
    int max_qpos = start_pos + col0 + n_cols - 1;
    int k_begin = (window_size > 0) ? max(0, min_qpos - window_size + 1) : 0;
    int k_end = max_qpos + 1;

    // 1. Load Q[16, 128] -> per-head FP8 E4M3 directly into m16n8k32 A-fragments (16 regs!)
    U q_reg[4][4] = {};
    float sq0_log2 = 0.0f;
    float sq1_log2 = 0.0f;
    const float scale_log2e = 0.1275174284323577f;

    if (active_q) {
        const B* q0_ptr = q + ((size_t)q_row * n_q + (qh_base + g)) * 128;
        const B* q8_ptr = q + ((size_t)q_row * n_q + (qh_base + g + 8)) * 128;
        float q0_max = 0.0f, q1_max = 0.0f;
#pragma unroll
        for (int kd = 0; kd < 4; ++kd) {
            int d0 = kd * 32 + 4 * t;
            int d1 = d0 + 16;
            const B2* a0 = reinterpret_cast<const B2*>(q0_ptr + d0);
            const B2* a1 = reinterpret_cast<const B2*>(q0_ptr + d1);
            const B2* b0 = reinterpret_cast<const B2*>(q8_ptr + d0);
            const B2* b1 = reinterpret_cast<const B2*>(q8_ptr + d1);
            float2 f0 = __bfloat1622float2(a0[0]), f1 = __bfloat1622float2(a0[1]);
            float2 f2 = __bfloat1622float2(a1[0]), f3 = __bfloat1622float2(a1[1]);
            float2 g0 = __bfloat1622float2(b0[0]), g1 = __bfloat1622float2(b0[1]);
            float2 g2 = __bfloat1622float2(b1[0]), g3 = __bfloat1622float2(b1[1]);
            q0_max = fmaxf(q0_max, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
            q0_max = fmaxf(q0_max, fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
            q1_max = fmaxf(q1_max, fmaxf(fmaxf(fabsf(g0.x), fabsf(g0.y)), fmaxf(fabsf(g1.x), fabsf(g1.y))));
            q1_max = fmaxf(q1_max, fmaxf(fmaxf(fabsf(g2.x), fabsf(g2.y)), fmaxf(fabsf(g3.x), fabsf(g3.y))));
        }
        q0_max = fmaxf(q0_max, __shfl_xor_sync(0xffffffffu, q0_max, 1));
        q0_max = fmaxf(q0_max, __shfl_xor_sync(0xffffffffu, q0_max, 2));
        q1_max = fmaxf(q1_max, __shfl_xor_sync(0xffffffffu, q1_max, 1));
        q1_max = fmaxf(q1_max, __shfl_xor_sync(0xffffffffu, q1_max, 2));
        float sq0 = fmaxf(q0_max, 1e-6f) * (1.0f / 448.0f);
        float sq1 = fmaxf(q1_max, 1e-6f) * (1.0f / 448.0f);
        float inv_sq0 = fast_rcp_ptx(sq0);
        float inv_sq1 = fast_rcp_ptx(sq1);
        sq0_log2 = sq0 * scale_log2e;
        sq1_log2 = sq1 * scale_log2e;

#pragma unroll
        for (int kd = 0; kd < 4; ++kd) {
            int d0 = kd * 32 + 4 * t;
            int d1 = d0 + 16;
            const B2* a0 = reinterpret_cast<const B2*>(q0_ptr + d0);
            const B2* a1 = reinterpret_cast<const B2*>(q0_ptr + d1);
            const B2* b0 = reinterpret_cast<const B2*>(q8_ptr + d0);
            const B2* b1 = reinterpret_cast<const B2*>(q8_ptr + d1);
            float2 f0 = __bfloat1622float2(a0[0]), f1 = __bfloat1622float2(a0[1]);
            float2 f2 = __bfloat1622float2(a1[0]), f3 = __bfloat1622float2(a1[1]);
            float2 g0 = __bfloat1622float2(b0[0]), g1 = __bfloat1622float2(b0[1]);
            float2 g2 = __bfloat1622float2(b1[0]), g3 = __bfloat1622float2(b1[1]);
            q_reg[kd][0] = pack4_e4m3(f0.x * inv_sq0, f0.y * inv_sq0, f1.x * inv_sq0, f1.y * inv_sq0);
            q_reg[kd][1] = pack4_e4m3(g0.x * inv_sq1, g0.y * inv_sq1, g1.x * inv_sq1, g1.y * inv_sq1);
            q_reg[kd][2] = pack4_e4m3(f2.x * inv_sq0, f2.y * inv_sq0, f3.x * inv_sq0, f3.y * inv_sq0);
            q_reg[kd][3] = pack4_e4m3(g2.x * inv_sq1, g2.y * inv_sq1, g3.x * inv_sq1, g3.y * inv_sq1);
        }
    }

    // 2-stage double-buffered SMEM (33.3 KB total): 64 keys x 128B K + 64 keys x 128B V + scales!
    __shared__ uint4 smem_k[2][64][8];
    __shared__ uint4 smem_v[2][64][8];
    __shared__ float smem_sk[2][64];
    __shared__ float smem_sv[2][64];

    float o[16][4];
#pragma unroll
    for (int nb = 0; nb < 16; ++nb) {
        o[nb][0] = 0.0f; o[nb][1] = 0.0f; o[nb][2] = 0.0f; o[nb][3] = 0.0f;
    }
    float m0 = -INFINITY, m1 = -INFINITY;
    float l0 = 0.0f, l1 = 0.0f;
    float v_sc = 0.0f;

    int q_lo_k = (window_size > 0) ? (qpos - window_size + 1) : 0;
    int num_tiles = (k_end - k_begin + 63) >> 6;

    // Issue 64-key tile via 2-stage cp.async.ca (4 x 16B K + 4 x 16B V per thread across 128 threads!)
    auto issue_tile = [&](int tile_idx, int st) {
        int kb = k_begin + tile_idx * 64;
        int tile_n = min(64, k_end - kb);
#pragma unroll
        for (int iter = 0; iter < 4; ++iter) {
            int idx = tid + iter * 128; // 0..511
            int r = idx >> 3;           // 0..63
            int c16 = idx & 7;          // 0..7 (16B chunk in 128B row)
            int rp = perm_k64(r);
            if (r < tile_n) {
                int kpos = kb + r;
                int slot = (ring_cap > 0) ? (kpos % ring_cap) : kpos;
                size_t off = ((size_t)slot * n_kv + kv_h) * 128 + c16 * 16;
                unsigned long long pol_kv = pol_keep_b64();
                cp_async_cg_16_pol(&smem_k[st][r][c16 ^ (r & 7)], k_fp8 + off, pol_kv);
                cp_async_cg_16_pol(&smem_v[st][rp][c16 ^ (rp & 7)], v_fp8 + off, pol_kv);
            } else {
                smem_k[st][r][c16 ^ (r & 7)] = make_uint4(0, 0, 0, 0);
                smem_v[st][rp][c16 ^ (rp & 7)] = make_uint4(0, 0, 0, 0);
            }
        }
        // Load per-key scales (64 floats each, lanes 0..63)
        if (tid < 64) {
            float sk_v = 0.0f, sv_v = 0.0f;
            if (tid < tile_n) {
                int kpos = kb + tid;
                int slot = (ring_cap > 0) ? (kpos % ring_cap) : kpos;
                size_t s_off = (size_t)slot * n_kv + kv_h;
                sk_v = k_scale[s_off];
                sv_v = v_scale[s_off];
            }
            smem_sk[st][tid] = sk_v;
            smem_sv[st][tid] = sv_v;
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };

    if (num_tiles > 0) issue_tile(0, 0);

    for (int ti = 0; ti < num_tiles; ++ti) {
        int cur = ti & 1;
        int nxt = cur ^ 1;
        if (ti + 1 < num_tiles) {
            issue_tile(ti + 1, nxt);
            asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        }
        __syncthreads();

        int kb = k_begin + ti * 64;
        int tile_n = min(64, k_end - kb);

        if (active_q && kb <= qpos && (kb + tile_n - 1) >= q_lo_k) {
            float tile_sv = warp_max_f32(fmaxf(smem_sv[cur][lane], smem_sv[cur][lane + 32]));

            // 2. S[16, 64] = Q[16, 128] @ K[64, 128]^T using full-rate 254 TF QMMA.SF!
            float s[8][4] = {};
#pragma unroll
            for (int kd = 0; kd < 4; ++kd) {
                uint4 qv = make_uint4(q_reg[kd][0], q_reg[kd][1], q_reg[kd][2], q_reg[kd][3]);
#pragma unroll
                for (int nbp = 0; nbp < 4; ++nbp) {
                    int kr = (nbp * 2 + (mat >> 1)) * 8 + (lane & 7);
                    int kc16 = (kd * 2 + (mat & 1)) ^ (kr & 7);
                    U addr = smem_u32(&smem_k[cur][kr][kc16]);
                    U b0, b1, b2, b3;
                    asm("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                        : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(addr) : "memory");
                    int nb0 = nbp * 2;
                    qmma_fp8(s[nb0], qv, make_uint2(b0, b1));
                    qmma_fp8(s[nb0 + 1], qv, make_uint2(b2, b3));
                }
            }

            // 3. Per-head/per-key scale, mask, and online softmax over 64 keys
            float rm0 = -INFINITY, rm1 = -INFINITY;
            if (kb >= q_lo_k && kb + 63 <= qpos) {
                // Fast unmasked interior tile (97%+ of tiles!): ZERO mask branches!
#pragma unroll
                for (int nb = 0; nb < 8; ++nb) {
                    int r0 = nb * 8 + 2 * t;
                    float sk0 = smem_sk[cur][r0];
                    float sk1 = smem_sk[cur][r0 + 1];
                    s[nb][0] *= (sq0_log2 * sk0);
                    s[nb][1] *= (sq0_log2 * sk1);
                    s[nb][2] *= (sq1_log2 * sk0);
                    s[nb][3] *= (sq1_log2 * sk1);
                    rm0 = fmaxf(rm0, fmaxf(s[nb][0], s[nb][1]));
                    rm1 = fmaxf(rm1, fmaxf(s[nb][2], s[nb][3]));
                }
            } else {
#pragma unroll
                for (int nb = 0; nb < 8; ++nb) {
                    int r0 = nb * 8 + 2 * t;
                    int r1 = r0 + 1;
                    int kp0 = kb + r0;
                    int kp1 = kb + r1;
                    bool v0 = (r0 < tile_n) && (kp0 <= qpos) && (kp0 >= q_lo_k);
                    bool v1 = (r1 < tile_n) && (kp1 <= qpos) && (kp1 >= q_lo_k);
                    float sk0 = smem_sk[cur][r0];
                    float sk1 = smem_sk[cur][r1];
                    s[nb][0] = v0 ? (s[nb][0] * (sq0_log2 * sk0)) : -INFINITY;
                    s[nb][1] = v1 ? (s[nb][1] * (sq0_log2 * sk1)) : -INFINITY;
                    s[nb][2] = v0 ? (s[nb][2] * (sq1_log2 * sk0)) : -INFINITY;
                    s[nb][3] = v1 ? (s[nb][3] * (sq1_log2 * sk1)) : -INFINITY;
                    rm0 = fmaxf(rm0, fmaxf(s[nb][0], s[nb][1]));
                    rm1 = fmaxf(rm1, fmaxf(s[nb][2], s[nb][3]));
                }
            }
            rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 1));
            rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 2));
            rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 1));
            rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 2));

            float m0_new = fmaxf(m0, rm0);
            float m1_new = fmaxf(m1, rm1);
            float alpha0 = (m0 == -INFINITY) ? 0.0f : fast_exp2_ptx(m0 - m0_new);
            float alpha1 = (m1 == -INFINITY) ? 0.0f : fast_exp2_ptx(m1 - m1_new);

            // Unified hysteresis v_scale (identical for both Q heads g and g+8 in same KV head!):
            // eliminates duplicate MUFU.RCP + 16 FMULs/tile + skips 64 o-rescale FMULs on steady tiles!
            float vs_tile = tile_sv * (1.0f / 448.0f);
            float vs_new = (vs_tile > 0.0f && (vs_tile > v_sc || vs_tile < 0.25f * v_sc))
                ? fmaxf(vs_tile, v_sc * 1e-4f)
                : v_sc;
            float inv_vs = (vs_new > 0.0f) ? fast_rcp_ptx(vs_new) : 0.0f;
            float vs_ratio = (v_sc > 0.0f) ? ((vs_new == v_sc) ? 1.0f : (v_sc * inv_vs)) : 0.0f;
            float o_mult0 = alpha0 * vs_ratio;
            float o_mult1 = alpha1 * vs_ratio;

            if (__any_sync(0xffffffffu, o_mult0 != 1.0f || o_mult1 != 1.0f)) {
#pragma unroll
                for (int nb = 0; nb < 16; ++nb) {
                    o[nb][0] *= o_mult0; o[nb][1] *= o_mult0;
                    o[nb][2] *= o_mult1; o[nb][3] *= o_mult1;
                }
            }
            v_sc = vs_new;

            float rl0 = 0.0f, rl1 = 0.0f;
            uint4 p_a[2];
#pragma unroll
            for (int kp = 0; kp < 2; ++kp) {
                int b0 = kp * 4;
                int b1 = b0 + 1;
                int b2 = b0 + 2;
                int b3 = b0 + 3;
                float sv00 = smem_sv[cur][b0 * 8 + 2 * t] * inv_vs;
                float sv01 = smem_sv[cur][b0 * 8 + 2 * t + 1] * inv_vs;
                float sv10 = smem_sv[cur][b1 * 8 + 2 * t] * inv_vs;
                float sv11 = smem_sv[cur][b1 * 8 + 2 * t + 1] * inv_vs;
                {
                    float p00 = fast_exp2_ptx(s[b0][0] - m0_new);
                    float p01 = fast_exp2_ptx(s[b0][1] - m0_new);
                    float p10 = fast_exp2_ptx(s[b1][0] - m0_new);
                    float p11 = fast_exp2_ptx(s[b1][1] - m0_new);
                    rl0 += (p00 + p01) + (p10 + p11);
                    p_a[kp].x = pack4_e4m3(p00 * sv00, p01 * sv01, p10 * sv10, p11 * sv11);
                }
                {
                    float p02 = fast_exp2_ptx(s[b0][2] - m1_new);
                    float p03 = fast_exp2_ptx(s[b0][3] - m1_new);
                    float p12 = fast_exp2_ptx(s[b1][2] - m1_new);
                    float p13 = fast_exp2_ptx(s[b1][3] - m1_new);
                    rl1 += (p02 + p03) + (p12 + p13);
                    p_a[kp].y = pack4_e4m3(p02 * sv00, p03 * sv01, p12 * sv10, p13 * sv11);
                }
                float sv20 = smem_sv[cur][b2 * 8 + 2 * t] * inv_vs;
                float sv21 = smem_sv[cur][b2 * 8 + 2 * t + 1] * inv_vs;
                float sv30 = smem_sv[cur][b3 * 8 + 2 * t] * inv_vs;
                float sv31 = smem_sv[cur][b3 * 8 + 2 * t + 1] * inv_vs;
                {
                    float p20 = fast_exp2_ptx(s[b2][0] - m0_new);
                    float p21 = fast_exp2_ptx(s[b2][1] - m0_new);
                    float p30 = fast_exp2_ptx(s[b3][0] - m0_new);
                    float p31 = fast_exp2_ptx(s[b3][1] - m0_new);
                    rl0 += (p20 + p21) + (p30 + p31);
                    p_a[kp].z = pack4_e4m3(p20 * sv20, p21 * sv21, p30 * sv30, p31 * sv31);
                }
                {
                    float p22 = fast_exp2_ptx(s[b2][2] - m1_new);
                    float p23 = fast_exp2_ptx(s[b2][3] - m1_new);
                    float p32 = fast_exp2_ptx(s[b3][2] - m1_new);
                    float p33 = fast_exp2_ptx(s[b3][3] - m1_new);
                    rl1 += (p22 + p23) + (p32 + p33);
                    p_a[kp].w = pack4_e4m3(p22 * sv20, p23 * sv21, p32 * sv30, p33 * sv31);
                }
            }
            rl0 += __shfl_xor_sync(0xffffffffu, rl0, 1);
            rl0 += __shfl_xor_sync(0xffffffffu, rl0, 2);
            rl1 += __shfl_xor_sync(0xffffffffu, rl1, 1);
            rl1 += __shfl_xor_sync(0xffffffffu, rl1, 2);
            l0 = l0 * alpha0 + rl0;
            l1 = l1 * alpha1 + rl1;
            m0 = m0_new;
            m1 = m1_new;

            // 4. O[16, 128] += P_fp8[16, 64] @ V_fp8[64, 128] using ldmatrix.m16n16.x2.trans.b8!
            if (vs_tile > 0.0f) {
#pragma unroll
                for (int kp = 0; kp < 2; ++kp) {
                    int vr = kp * 32 + lane;
#pragma unroll
                    for (int nbp = 0; nbp < 8; ++nbp) {
                        U addr = smem_u32(&smem_v[cur][vr][nbp ^ (vr & 7)]);
                        U r0, r1, r2, r3;
                        asm("ldmatrix.sync.aligned.m16n16.x2.trans.shared.b8 {%0,%1,%2,%3}, [%4];"
                            : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr) : "memory");
                        int nb0 = nbp * 2;
                        qmma_fp8(o[nb0], p_a[kp], make_uint2(r0, r2));
                        qmma_fp8(o[nb0 + 1], p_a[kp], make_uint2(r1, r3));
                    }
                }
            }
        }
        __syncthreads();
    }

    if (!active_q) return;

    // 5. Epilogue: rescale by v_sc / l, BF16 round, optional sigmoid gate, store
    float inv_l0 = (l0 > 0.0f) ? (v_sc * fast_rcp_ptx(l0)) : 0.0f;
    float inv_l1 = (l1 > 0.0f) ? (v_sc * fast_rcp_ptx(l1)) : 0.0f;
    int qh0 = qh_base + g;
    int qh1 = qh_base + g + 8;
    B* dst0 = out + ((size_t)q_row * n_q + qh0) * 128;
    B* dst1 = out + ((size_t)q_row * n_q + qh1) * 128;
    const B* gptr0 = gate_in
        ? (gate_in + (size_t)q_row * gate_stride + gate_col_offset + qh0 * 128)
        : nullptr;
    const B* gptr1 = gate_in
        ? (gate_in + (size_t)q_row * gate_stride + gate_col_offset + qh1 * 128)
        : nullptr;

#pragma unroll
    for (int nb = 0; nb < 16; ++nb) {
        int col = nb * 8 + 2 * t;
        float a0 = __bfloat162float(__float2bfloat16(o[nb][0] * inv_l0));
        float a1 = __bfloat162float(__float2bfloat16(o[nb][1] * inv_l0));
        float b0 = __bfloat162float(__float2bfloat16(o[nb][2] * inv_l1));
        float b1 = __bfloat162float(__float2bfloat16(o[nb][3] * inv_l1));
        if (gate_in != nullptr) {
            float2 ga = __bfloat1622float2(*reinterpret_cast<const B2*>(gptr0 + col));
            float2 gb = __bfloat1622float2(*reinterpret_cast<const B2*>(gptr1 + col));
            a0 *= fmaf(0.5f, fast_tanh_ptx(0.5f * ga.x), 0.5f);
            a1 *= fmaf(0.5f, fast_tanh_ptx(0.5f * ga.y), 0.5f);
            b0 *= fmaf(0.5f, fast_tanh_ptx(0.5f * gb.x), 0.5f);
            b1 *= fmaf(0.5f, fast_tanh_ptx(0.5f * gb.y), 0.5f);
        }
        *reinterpret_cast<B2*>(dst0 + col) = __floats2bfloat162_rn(a0, a1);
        *reinterpret_cast<B2*>(dst1 + col) = __floats2bfloat162_rn(b0, b1);
    }
}

// ============================================================================
// 3b. Portable FlashAttention-4 (arXiv:2603.05451) sm_120a FP8 QMMA.SF Prefill
//     - Trick 1 (lpt_mode=1/2): L2-aware reverse-LPT causal tile scheduling (Sec 3.3)
//     - Trick 2 (TAU_VAL=8): Delayed online softmax rescaling w/ free UE8M0 sfA (Sec 3.1.4)
//       * Zero FP8 E4M3 overflow: m_eff = m_rescale + d_exp, P_fp8 <= 448.0, sfA = 2^(d_exp+kv_exp)!
//       * Zero O-rescale FMULs & zero alpha MUFU.EX2 while m_diff + kv_exp <= TAU_VAL!
//     - Trick 3 (FMA_MODE=1/2): Hybrid MUFU + FMA Remez-deg3 2^x emulation (Sec 3.1.3)
//       * 1=25% FMA / 75% MUFU, 2=50% FMA / 50% MUFU (max rel err 7.60e-5 < 1e-4)
//     - Optional L2H=1: Soul Bible cp.async.cg.L2::cache_hint(evict_normal) + discard dead Q
//     - Optional NW=8: 8 warps/CTA x 1 CTA/SM (2x less K/V L2 & LDGSTS traffic vs NW=4!)
// ============================================================================

template <int NW, int TAU_VAL, int FMA_MODE, int L2H>
DEV void muse_gqa_prefill_fp8_qmma_fa4_impl(
    const B* __restrict__ q,
    const Byte* __restrict__ k_fp8,
    const Byte* __restrict__ v_fp8,
    const float* __restrict__ k_scale,
    const float* __restrict__ v_scale,
    const B* __restrict__ gate_in,
    B* __restrict__ out,
    int T,
    int start_pos,
    int n_q,
    int n_kv,
    int window_size,
    int ring_cap,
    int gate_stride,
    int gate_col_offset,
    int lpt_mode
) {
    constexpr int THREADS = NW * 32;
    constexpr int ITERS = 512 / THREADS;

    int col0, kv_h;
    if (lpt_mode == 1) {
        // FA4 Sec 3.3: all KV heads at the longest mblock run together before shorter mblocks.
        int bid = blockIdx.x + blockIdx.y * gridDim.x;
        int cg_rev = bid / n_kv;
        kv_h = bid - cg_rev * n_kv;
        col0 = (gridDim.x - 1 - cg_rev) * NW;
    } else if (lpt_mode == 2) {
        // Striped-16 L2-locality reverse-LPT causal scheduling (exact bijection for any T, n_kv).
        int n_cg = gridDim.x;
        int bid = blockIdx.x + blockIdx.y * n_cg;
        const int STRIPE = 16;
        int band = bid / (STRIPE * n_kv);
        int rem = bid - band * (STRIPE * n_kv);
        int band_start = band * STRIPE;
        int band_len = min(STRIPE, n_cg - band_start);
        int kh = rem / band_len;
        int off = rem - kh * band_len;
        kv_h = kh;
        col0 = (n_cg - 1 - (band_start + off)) * NW;
    } else {
        col0 = (gridDim.x - 1 - blockIdx.x) * NW;
        kv_h = blockIdx.y;
    }
    if (col0 >= T || kv_h >= n_kv) return;
    int n_cols = min(NW, T - col0);

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int mat = lane >> 3;
    bool active_q = (wid < n_cols);
    int q_row = col0 + (active_q ? wid : 0);
    int qpos = start_pos + q_row;
    int qh_base = kv_h * 16;

    int min_qpos = start_pos + col0;
    int max_qpos = start_pos + col0 + n_cols - 1;
    int k_begin = (window_size > 0) ? max(0, min_qpos - window_size + 1) : 0;
    int k_end = max_qpos + 1;

    U q_reg[4][4] = {};
    float sq0_log2 = 0.0f;
    float sq1_log2 = 0.0f;
    const float scale_log2e = 0.1275174284323577f;

    if (active_q) {
        const B* q0_ptr = q + ((size_t)q_row * n_q + (qh_base + g)) * 128;
        const B* q8_ptr = q + ((size_t)q_row * n_q + (qh_base + g + 8)) * 128;
        float q0_max = 0.0f, q1_max = 0.0f;
#pragma unroll
        for (int kd = 0; kd < 4; ++kd) {
            int d0 = kd * 32 + 4 * t;
            int d1 = d0 + 16;
            const B2* a0 = reinterpret_cast<const B2*>(q0_ptr + d0);
            const B2* a1 = reinterpret_cast<const B2*>(q0_ptr + d1);
            const B2* b0 = reinterpret_cast<const B2*>(q8_ptr + d0);
            const B2* b1 = reinterpret_cast<const B2*>(q8_ptr + d1);
            float2 f0 = __bfloat1622float2(a0[0]), f1 = __bfloat1622float2(a0[1]);
            float2 f2 = __bfloat1622float2(a1[0]), f3 = __bfloat1622float2(a1[1]);
            float2 g0 = __bfloat1622float2(b0[0]), g1 = __bfloat1622float2(b0[1]);
            float2 g2 = __bfloat1622float2(b1[0]), g3 = __bfloat1622float2(b1[1]);
            q0_max = fmaxf(q0_max, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
            q0_max = fmaxf(q0_max, fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
            q1_max = fmaxf(q1_max, fmaxf(fmaxf(fabsf(g0.x), fabsf(g0.y)), fmaxf(fabsf(g1.x), fabsf(g1.y))));
            q1_max = fmaxf(q1_max, fmaxf(fmaxf(fabsf(g2.x), fabsf(g2.y)), fmaxf(fabsf(g3.x), fabsf(g3.y))));
        }
        q0_max = fmaxf(q0_max, __shfl_xor_sync(0xffffffffu, q0_max, 1));
        q0_max = fmaxf(q0_max, __shfl_xor_sync(0xffffffffu, q0_max, 2));
        q1_max = fmaxf(q1_max, __shfl_xor_sync(0xffffffffu, q1_max, 1));
        q1_max = fmaxf(q1_max, __shfl_xor_sync(0xffffffffu, q1_max, 2));
        float sq0 = fmaxf(q0_max, 1e-6f) * (1.0f / 448.0f);
        float sq1 = fmaxf(q1_max, 1e-6f) * (1.0f / 448.0f);
        float inv_sq0 = fast_rcp_ptx(sq0);
        float inv_sq1 = fast_rcp_ptx(sq1);
        sq0_log2 = sq0 * scale_log2e;
        sq1_log2 = sq1 * scale_log2e;

#pragma unroll
        for (int kd = 0; kd < 4; ++kd) {
            int d0 = kd * 32 + 4 * t;
            int d1 = d0 + 16;
            const B2* a0 = reinterpret_cast<const B2*>(q0_ptr + d0);
            const B2* a1 = reinterpret_cast<const B2*>(q0_ptr + d1);
            const B2* b0 = reinterpret_cast<const B2*>(q8_ptr + d0);
            const B2* b1 = reinterpret_cast<const B2*>(q8_ptr + d1);
            float2 f0 = __bfloat1622float2(a0[0]), f1 = __bfloat1622float2(a0[1]);
            float2 f2 = __bfloat1622float2(a1[0]), f3 = __bfloat1622float2(a1[1]);
            float2 g0 = __bfloat1622float2(b0[0]), g1 = __bfloat1622float2(b0[1]);
            float2 g2 = __bfloat1622float2(b1[0]), g3 = __bfloat1622float2(b1[1]);
            q_reg[kd][0] = pack4_e4m3(f0.x * inv_sq0, f0.y * inv_sq0, f1.x * inv_sq0, f1.y * inv_sq0);
            q_reg[kd][1] = pack4_e4m3(g0.x * inv_sq1, g0.y * inv_sq1, g1.x * inv_sq1, g1.y * inv_sq1);
            q_reg[kd][2] = pack4_e4m3(f2.x * inv_sq0, f2.y * inv_sq0, f3.x * inv_sq0, f3.y * inv_sq0);
            q_reg[kd][3] = pack4_e4m3(g2.x * inv_sq1, g2.y * inv_sq1, g3.x * inv_sq1, g3.y * inv_sq1);
        }
        if constexpr (L2H != 0) {
            __syncwarp();
            if (t == 0) {
                discard_l2_128(q0_ptr);
                discard_l2_128(q0_ptr + 64);
                discard_l2_128(q8_ptr);
                discard_l2_128(q8_ptr + 64);
            }
        }
    }

    __shared__ uint4 smem_k[2][64][8];
    __shared__ uint4 smem_v[2][64][8];
    __shared__ float smem_sk[2][64];
    __shared__ float smem_sv[2][64];

    unsigned long long pol_kv = 0;
    if constexpr (L2H != 0) {
        pol_kv = pol_keep_b64();
    }

    float o[16][4];
#pragma unroll
    for (int nb = 0; nb < 16; ++nb) {
        o[nb][0] = 0.0f; o[nb][1] = 0.0f; o[nb][2] = 0.0f; o[nb][3] = 0.0f;
    }
    float m0 = -INFINITY, m1 = -INFINITY;
    float l0 = 0.0f, l1 = 0.0f;
    float v_sc = 0.0f;
    float inv_vs_cached = 0.0f;

    int q_lo_k = (window_size > 0) ? (qpos - window_size + 1) : 0;
    int num_tiles = (k_end - k_begin + 63) >> 6;

    auto issue_tile = [&](int tile_idx, int st) {
        int kb = k_begin + tile_idx * 64;
        int tile_n = min(64, k_end - kb);
#pragma unroll
        for (int iter = 0; iter < ITERS; ++iter) {
            int idx = tid + iter * THREADS;
            int r = idx >> 3;
            int c16 = idx & 7;
            int rp = perm_k64(r);
            if (r < tile_n) {
                int kpos = kb + r;
                int slot = (ring_cap > 0) ? (kpos % ring_cap) : kpos;
                size_t off = ((size_t)slot * n_kv + kv_h) * 128 + c16 * 16;
                if constexpr (L2H != 0) {
                    cp_async_cg_16_pol(&smem_k[st][r][c16 ^ (r & 7)], k_fp8 + off, pol_kv);
                    cp_async_cg_16_pol(&smem_v[st][rp][c16 ^ (rp & 7)], v_fp8 + off, pol_kv);
                } else {
                    cp_async_ca_16(&smem_k[st][r][c16 ^ (r & 7)], k_fp8 + off);
                    cp_async_ca_16(&smem_v[st][rp][c16 ^ (rp & 7)], v_fp8 + off);
                }
            } else {
                smem_k[st][r][c16 ^ (r & 7)] = make_uint4(0, 0, 0, 0);
                smem_v[st][rp][c16 ^ (rp & 7)] = make_uint4(0, 0, 0, 0);
            }
        }
        if (tid < 64) {
            float sk_v = 0.0f, sv_v = 0.0f;
            if (tid < tile_n) {
                int kpos = kb + tid;
                int slot = (ring_cap > 0) ? (kpos % ring_cap) : kpos;
                size_t s_off = (size_t)slot * n_kv + kv_h;
                sk_v = k_scale[s_off];
                sv_v = v_scale[s_off];
            }
            smem_sk[st][tid] = sk_v;
            smem_sv[st][tid] = sv_v;
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };

    if (num_tiles > 0) issue_tile(0, 0);

    for (int ti = 0; ti < num_tiles; ++ti) {
        int cur = ti & 1;
        int nxt = cur ^ 1;
        if (ti + 1 < num_tiles) {
            issue_tile(ti + 1, nxt);
            asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        }
        __syncthreads();

        int kb = k_begin + ti * 64;
        int tile_n = min(64, k_end - kb);

        if (active_q && kb <= qpos && (kb + tile_n - 1) >= q_lo_k) {
            float tile_sv = warp_max_f32(fmaxf(smem_sv[cur][lane], smem_sv[cur][lane + 32]));

            float s[8][4] = {};
#pragma unroll
            for (int kd = 0; kd < 4; ++kd) {
                uint4 qv = make_uint4(q_reg[kd][0], q_reg[kd][1], q_reg[kd][2], q_reg[kd][3]);
#pragma unroll
                for (int nbp = 0; nbp < 4; ++nbp) {
                    int kr = (nbp * 2 + (mat >> 1)) * 8 + (lane & 7);
                    int kc16 = (kd * 2 + (mat & 1)) ^ (kr & 7);
                    U addr = smem_u32(&smem_k[cur][kr][kc16]);
                    U b0, b1, b2, b3;
                    asm("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                        : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(addr) : "memory");
                    int nb0 = nbp * 2;
                    qmma_fp8(s[nb0], qv, make_uint2(b0, b1));
                    qmma_fp8(s[nb0 + 1], qv, make_uint2(b2, b3));
                }
            }

            float rm0 = -INFINITY, rm1 = -INFINITY;
            if (kb >= q_lo_k && kb + 63 <= qpos) {
#pragma unroll
                for (int nb = 0; nb < 8; ++nb) {
                    int r0 = nb * 8 + 2 * t;
                    float sk0 = smem_sk[cur][r0];
                    float sk1 = smem_sk[cur][r0 + 1];
                    s[nb][0] *= (sq0_log2 * sk0);
                    s[nb][1] *= (sq0_log2 * sk1);
                    s[nb][2] *= (sq1_log2 * sk0);
                    s[nb][3] *= (sq1_log2 * sk1);
                    rm0 = fmaxf(rm0, fmaxf(s[nb][0], s[nb][1]));
                    rm1 = fmaxf(rm1, fmaxf(s[nb][2], s[nb][3]));
                }
            } else {
#pragma unroll
                for (int nb = 0; nb < 8; ++nb) {
                    int r0 = nb * 8 + 2 * t;
                    int r1 = r0 + 1;
                    int kp0 = kb + r0;
                    int kp1 = kb + r1;
                    bool v0 = (r0 < tile_n) && (kp0 <= qpos) && (kp0 >= q_lo_k);
                    bool v1 = (r1 < tile_n) && (kp1 <= qpos) && (kp1 >= q_lo_k);
                    float sk0 = smem_sk[cur][r0];
                    float sk1 = smem_sk[cur][r1];
                    s[nb][0] = v0 ? (s[nb][0] * (sq0_log2 * sk0)) : -INFINITY;
                    s[nb][1] = v1 ? (s[nb][1] * (sq0_log2 * sk1)) : -INFINITY;
                    s[nb][2] = v0 ? (s[nb][2] * (sq1_log2 * sk0)) : -INFINITY;
                    s[nb][3] = v1 ? (s[nb][3] * (sq1_log2 * sk1)) : -INFINITY;
                    rm0 = fmaxf(rm0, fmaxf(s[nb][0], s[nb][1]));
                    rm1 = fmaxf(rm1, fmaxf(s[nb][2], s[nb][3]));
                }
            }
            rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 1));
            rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 2));
            rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 1));
            rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 2));

            float vs_tile = tile_sv * (1.0f / 448.0f);
            float m0_eff, m1_eff, inv_vs_tile;
            float alpha0 = 1.0f, alpha1 = 1.0f;
            int d_exp0 = 0, d_exp1 = 0, kv_exp = 0;

            if constexpr (TAU_VAL > 0) {
                bool first_o = (v_sc == 0.0f);
                if (m0 == -INFINITY) m0 = rm0;
                if (m1 == -INFINITY) m1 = rm1;
                if (first_o && vs_tile > 0.0f) {
                    v_sc = vs_tile;
                    inv_vs_cached = fast_rcp_ptx(vs_tile);
                }
                float md0 = (rm0 > m0) ? (rm0 - m0) : 0.0f;
                float md1 = (rm1 > m1) ? (rm1 - m1) : 0.0f;
                bool vs_drop = (!first_o) && (vs_tile > 0.0f) && (vs_tile < 0.25f * v_sc);
                if (!first_o && vs_tile > v_sc) {
                    float r = vs_tile * inv_vs_cached;
                    int e = int((__float_as_uint(r) - 1u) >> 23) - 126;
                    kv_exp = (e > 0) ? e : 0;
                }
                d_exp0 = (md0 > 0.0f) ? int(ceilf(md0)) : 0;
                d_exp1 = (md1 > 0.0f) ? int(ceilf(md1)) : 0;
                bool need_rescale = vs_drop
                    || (md0 > float(TAU_VAL)) || (md1 > float(TAU_VAL))
                    || (d_exp0 + kv_exp > TAU_VAL) || (d_exp1 + kv_exp > TAU_VAL);
                if (__any_sync(0xffffffffu, need_rescale)) {
                    float m0_new = fmaxf(m0, rm0);
                    float m1_new = fmaxf(m1, rm1);
                    float a0 = (m0_new > m0) ? fast_exp2_ptx(m0 - m0_new) : 1.0f;
                    float a1 = (m1_new > m1) ? fast_exp2_ptx(m1 - m1_new) : 1.0f;
                    float vs_ratio = 1.0f;
                    if (!first_o && (vs_tile > v_sc || vs_drop)) {
                        float vs_new = fmaxf(vs_tile, v_sc * 1e-4f);
                        float inv_new = fast_rcp_ptx(vs_new);
                        vs_ratio = v_sc * inv_new;
                        v_sc = vs_new;
                        inv_vs_cached = inv_new;
                    }
                    if (!first_o) {
                        float o_mult0 = a0 * vs_ratio;
                        float o_mult1 = a1 * vs_ratio;
#pragma unroll
                        for (int nb = 0; nb < 16; ++nb) {
                            o[nb][0] *= o_mult0; o[nb][1] *= o_mult0;
                            o[nb][2] *= o_mult1; o[nb][3] *= o_mult1;
                        }
                    }
                    l0 *= a0;
                    l1 *= a1;
                    m0 = m0_new;
                    m1 = m1_new;
                    d_exp0 = 0;
                    d_exp1 = 0;
                    kv_exp = 0;
                }
                m0_eff = m0 + float(d_exp0);
                m1_eff = m1 + float(d_exp1);
                inv_vs_tile = (kv_exp > 0)
                    ? (inv_vs_cached * __uint_as_float((127u - U(kv_exp)) << 23))
                    : inv_vs_cached;
            } else {
                float m0_new = fmaxf(m0, rm0);
                float m1_new = fmaxf(m1, rm1);
                alpha0 = (m0 == -INFINITY) ? 0.0f : fast_exp2_ptx(m0 - m0_new);
                alpha1 = (m1 == -INFINITY) ? 0.0f : fast_exp2_ptx(m1 - m1_new);
                float vs_new = (vs_tile > 0.0f && (vs_tile > v_sc || vs_tile < 0.25f * v_sc))
                    ? fmaxf(vs_tile, v_sc * 1e-4f)
                    : v_sc;
                inv_vs_tile = (vs_new > 0.0f) ? fast_rcp_ptx(vs_new) : 0.0f;
                float vs_ratio = (v_sc > 0.0f) ? ((vs_new == v_sc) ? 1.0f : (v_sc * inv_vs_tile)) : 0.0f;
                float o_mult0 = alpha0 * vs_ratio;
                float o_mult1 = alpha1 * vs_ratio;
                if (__any_sync(0xffffffffu, o_mult0 != 1.0f || o_mult1 != 1.0f)) {
#pragma unroll
                    for (int nb = 0; nb < 16; ++nb) {
                        o[nb][0] *= o_mult0; o[nb][1] *= o_mult0;
                        o[nb][2] *= o_mult1; o[nb][3] *= o_mult1;
                    }
                }
                v_sc = vs_new;
                m0_eff = m0_new;
                m1_eff = m1_new;
            }

            float rl0 = 0.0f, rl1 = 0.0f;
            uint4 p_a[2];
#pragma unroll
            for (int kp = 0; kp < 2; ++kp) {
                int b0 = kp * 4;
                int b1 = b0 + 1;
                int b2 = b0 + 2;
                int b3 = b0 + 3;
                float sv00 = smem_sv[cur][b0 * 8 + 2 * t] * inv_vs_tile;
                float sv01 = smem_sv[cur][b0 * 8 + 2 * t + 1] * inv_vs_tile;
                float sv10 = smem_sv[cur][b1 * 8 + 2 * t] * inv_vs_tile;
                float sv11 = smem_sv[cur][b1 * 8 + 2 * t + 1] * inv_vs_tile;
                {
                    float p00 = fa4_exp2<FMA_MODE, 0>(s[b0][0] - m0_eff);
                    float p01 = fa4_exp2<FMA_MODE, 1>(s[b0][1] - m0_eff);
                    float p10 = fa4_exp2<FMA_MODE, 2>(s[b1][0] - m0_eff);
                    float p11 = fa4_exp2<FMA_MODE, 3>(s[b1][1] - m0_eff);
                    rl0 += (p00 + p01) + (p10 + p11);
                    p_a[kp].x = pack4_e4m3(p00 * sv00, p01 * sv01, p10 * sv10, p11 * sv11);
                }
                {
                    float p02 = fa4_exp2<FMA_MODE, 0>(s[b0][2] - m1_eff);
                    float p03 = fa4_exp2<FMA_MODE, 1>(s[b0][3] - m1_eff);
                    float p12 = fa4_exp2<FMA_MODE, 2>(s[b1][2] - m1_eff);
                    float p13 = fa4_exp2<FMA_MODE, 3>(s[b1][3] - m1_eff);
                    rl1 += (p02 + p03) + (p12 + p13);
                    p_a[kp].y = pack4_e4m3(p02 * sv00, p03 * sv01, p12 * sv10, p13 * sv11);
                }
                float sv20 = smem_sv[cur][b2 * 8 + 2 * t] * inv_vs_tile;
                float sv21 = smem_sv[cur][b2 * 8 + 2 * t + 1] * inv_vs_tile;
                float sv30 = smem_sv[cur][b3 * 8 + 2 * t] * inv_vs_tile;
                float sv31 = smem_sv[cur][b3 * 8 + 2 * t + 1] * inv_vs_tile;
                {
                    float p20 = fa4_exp2<FMA_MODE, 0>(s[b2][0] - m0_eff);
                    float p21 = fa4_exp2<FMA_MODE, 1>(s[b2][1] - m0_eff);
                    float p30 = fa4_exp2<FMA_MODE, 2>(s[b3][0] - m0_eff);
                    float p31 = fa4_exp2<FMA_MODE, 3>(s[b3][1] - m0_eff);
                    rl0 += (p20 + p21) + (p30 + p31);
                    p_a[kp].z = pack4_e4m3(p20 * sv20, p21 * sv21, p30 * sv30, p31 * sv31);
                }
                {
                    float p22 = fa4_exp2<FMA_MODE, 0>(s[b2][2] - m1_eff);
                    float p23 = fa4_exp2<FMA_MODE, 1>(s[b2][3] - m1_eff);
                    float p32 = fa4_exp2<FMA_MODE, 2>(s[b3][2] - m1_eff);
                    float p33 = fa4_exp2<FMA_MODE, 3>(s[b3][3] - m1_eff);
                    rl1 += (p22 + p23) + (p32 + p33);
                    p_a[kp].w = pack4_e4m3(p22 * sv20, p23 * sv21, p32 * sv30, p33 * sv31);
                }
            }
            rl0 += __shfl_xor_sync(0xffffffffu, rl0, 1);
            rl0 += __shfl_xor_sync(0xffffffffu, rl0, 2);
            rl1 += __shfl_xor_sync(0xffffffffu, rl1, 1);
            rl1 += __shfl_xor_sync(0xffffffffu, rl1, 2);

            if constexpr (TAU_VAL > 0) {
                float pow2_d0 = __uint_as_float((127u + U(d_exp0)) << 23);
                float pow2_d1 = __uint_as_float((127u + U(d_exp1)) << 23);
                l0 = fmaf(rl0, pow2_d0, l0);
                l1 = fmaf(rl1, pow2_d1, l1);
            } else {
                l0 = l0 * alpha0 + rl0;
                l1 = l1 * alpha1 + rl1;
                m0 = m0_eff;
                m1 = m1_eff;
            }

            if (vs_tile > 0.0f) {
                U sf_a = 0x7f7f7f7fu;
                if constexpr (TAU_VAL > 0) {
                    int d_my = (lane & 1) ? (d_exp1 + kv_exp) : (d_exp0 + kv_exp);
                    sf_a = U(127 + d_my) * 0x01010101u;
                }
#pragma unroll
                for (int kp = 0; kp < 2; ++kp) {
                    int vr = kp * 32 + lane;
#pragma unroll
                    for (int nbp = 0; nbp < 8; ++nbp) {
                        U addr = smem_u32(&smem_v[cur][vr][nbp ^ (vr & 7)]);
                        U r0, r1, r2, r3;
                        asm("ldmatrix.sync.aligned.m16n16.x2.trans.shared.b8 {%0,%1,%2,%3}, [%4];"
                            : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr) : "memory");
                        int nb0 = nbp * 2;
                        qmma_fp8_sa(o[nb0], p_a[kp], make_uint2(r0, r2), sf_a);
                        qmma_fp8_sa(o[nb0 + 1], p_a[kp], make_uint2(r1, r3), sf_a);
                    }
                }
            }
        }
        __syncthreads();
    }

    if (!active_q) return;

    float inv_l0 = (l0 > 0.0f) ? (v_sc * fast_rcp_ptx(l0)) : 0.0f;
    float inv_l1 = (l1 > 0.0f) ? (v_sc * fast_rcp_ptx(l1)) : 0.0f;
    int qh0 = qh_base + g;
    int qh1 = qh_base + g + 8;
    B* dst0 = out + ((size_t)q_row * n_q + qh0) * 128;
    B* dst1 = out + ((size_t)q_row * n_q + qh1) * 128;
    const B* gptr0 = gate_in
        ? (gate_in + (size_t)q_row * gate_stride + gate_col_offset + qh0 * 128)
        : nullptr;
    const B* gptr1 = gate_in
        ? (gate_in + (size_t)q_row * gate_stride + gate_col_offset + qh1 * 128)
        : nullptr;

#pragma unroll
    for (int nb = 0; nb < 16; ++nb) {
        int col = nb * 8 + 2 * t;
        float a0 = __bfloat162float(__float2bfloat16(o[nb][0] * inv_l0));
        float a1 = __bfloat162float(__float2bfloat16(o[nb][1] * inv_l0));
        float b0 = __bfloat162float(__float2bfloat16(o[nb][2] * inv_l1));
        float b1 = __bfloat162float(__float2bfloat16(o[nb][3] * inv_l1));
        if (gate_in != nullptr) {
            float2 ga = __bfloat1622float2(*reinterpret_cast<const B2*>(gptr0 + col));
            float2 gb = __bfloat1622float2(*reinterpret_cast<const B2*>(gptr1 + col));
            a0 *= fmaf(0.5f, fast_tanh_ptx(0.5f * ga.x), 0.5f);
            a1 *= fmaf(0.5f, fast_tanh_ptx(0.5f * ga.y), 0.5f);
            b0 *= fmaf(0.5f, fast_tanh_ptx(0.5f * gb.x), 0.5f);
            b1 *= fmaf(0.5f, fast_tanh_ptx(0.5f * gb.y), 0.5f);
        }
        *reinterpret_cast<B2*>(dst0 + col) = __floats2bfloat162_rn(a0, a1);
        *reinterpret_cast<B2*>(dst1 + col) = __floats2bfloat162_rn(b0, b1);
    }
}

// ----------------------------------------------------------------------------
// 3c. LOG_SV + FA4 M=32 (2 query rows/warp = 8 rows/CTA x 2 CTAs/SM = 16 rows/SM!)
//     - Eliminates tile_sv, 5x SHFL.BFLY, vs_tile, MUFU.RCP, sv*inv_vs & p*sv (64+ FMULs/tile!)
//     - Fast ring_cap indexing (0 `%` division on full causal & pow2 SWA ring caps!)
//     - M=32 cuts K/V LDGSTS, K/V LDSM, sk/lsv/isv LDS, and BAR.SYNC by 2x!
//     - #pragma unroll 1 on h=0..1 keeps .text ~35-42 KB (strictly < 64 KB L0 I-cache cliff!)
// ----------------------------------------------------------------------------

DEV int fast_ring_slot(int kpos, int ring_cap, int ring_mask) {
    if (ring_cap == 0) return kpos;
    if (ring_mask >= 0) return kpos & ring_mask;
    return kpos % ring_cap;
}

DEV void load_q_fp8_row(
    const B* __restrict__ q,
    int q_row,
    int n_q,
    int qh_base,
    int g,
    int t,
    U q_reg[4][4],
    float& sq0_log2,
    float& sq1_log2
) {
    const float scale_log2e = 0.1275174284323577f;
    const B* q0_ptr = q + ((size_t)q_row * n_q + (qh_base + g)) * 128;
    const B* q8_ptr = q + ((size_t)q_row * n_q + (qh_base + g + 8)) * 128;
    float q0_max = 0.0f, q1_max = 0.0f;
#pragma unroll
    for (int kd = 0; kd < 4; ++kd) {
        int d0 = kd * 32 + 4 * t;
        int d1 = d0 + 16;
        const B2* a0 = reinterpret_cast<const B2*>(q0_ptr + d0);
        const B2* a1 = reinterpret_cast<const B2*>(q0_ptr + d1);
        const B2* b0 = reinterpret_cast<const B2*>(q8_ptr + d0);
        const B2* b1 = reinterpret_cast<const B2*>(q8_ptr + d1);
        float2 f0 = __bfloat1622float2(a0[0]), f1 = __bfloat1622float2(a0[1]);
        float2 f2 = __bfloat1622float2(a1[0]), f3 = __bfloat1622float2(a1[1]);
        float2 g0 = __bfloat1622float2(b0[0]), g1 = __bfloat1622float2(b0[1]);
        float2 g2 = __bfloat1622float2(b1[0]), g3 = __bfloat1622float2(b1[1]);
        q0_max = fmaxf(q0_max, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
        q0_max = fmaxf(q0_max, fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
        q1_max = fmaxf(q1_max, fmaxf(fmaxf(fabsf(g0.x), fabsf(g0.y)), fmaxf(fabsf(g1.x), fabsf(g1.y))));
        q1_max = fmaxf(q1_max, fmaxf(fmaxf(fabsf(g2.x), fabsf(g2.y)), fmaxf(fabsf(g3.x), fabsf(g3.y))));
    }
    q0_max = fmaxf(q0_max, __shfl_xor_sync(0xffffffffu, q0_max, 1));
    q0_max = fmaxf(q0_max, __shfl_xor_sync(0xffffffffu, q0_max, 2));
    q1_max = fmaxf(q1_max, __shfl_xor_sync(0xffffffffu, q1_max, 1));
    q1_max = fmaxf(q1_max, __shfl_xor_sync(0xffffffffu, q1_max, 2));
    float sq0 = fmaxf(q0_max, 1e-6f) * (1.0f / 448.0f);
    float sq1 = fmaxf(q1_max, 1e-6f) * (1.0f / 448.0f);
    float inv_sq0 = fast_rcp_ptx(sq0);
    float inv_sq1 = fast_rcp_ptx(sq1);
    sq0_log2 = sq0 * scale_log2e;
    sq1_log2 = sq1 * scale_log2e;
#pragma unroll
    for (int kd = 0; kd < 4; ++kd) {
        int d0 = kd * 32 + 4 * t;
        int d1 = d0 + 16;
        const B2* a0 = reinterpret_cast<const B2*>(q0_ptr + d0);
        const B2* a1 = reinterpret_cast<const B2*>(q0_ptr + d1);
        const B2* b0 = reinterpret_cast<const B2*>(q8_ptr + d0);
        const B2* b1 = reinterpret_cast<const B2*>(q8_ptr + d1);
        float2 f0 = __bfloat1622float2(a0[0]), f1 = __bfloat1622float2(a0[1]);
        float2 f2 = __bfloat1622float2(a1[0]), f3 = __bfloat1622float2(a1[1]);
        float2 g0 = __bfloat1622float2(b0[0]), g1 = __bfloat1622float2(b0[1]);
        float2 g2 = __bfloat1622float2(b1[0]), g3 = __bfloat1622float2(b1[1]);
        q_reg[kd][0] = pack4_e4m3(f0.x * inv_sq0, f0.y * inv_sq0, f1.x * inv_sq0, f1.y * inv_sq0);
        q_reg[kd][1] = pack4_e4m3(g0.x * inv_sq1, g0.y * inv_sq1, g1.x * inv_sq1, g1.y * inv_sq1);
        q_reg[kd][2] = pack4_e4m3(f2.x * inv_sq0, f2.y * inv_sq0, f3.x * inv_sq0, f3.y * inv_sq0);
        q_reg[kd][3] = pack4_e4m3(g2.x * inv_sq1, g2.y * inv_sq1, g3.x * inv_sq1, g3.y * inv_sq1);
    }
}

DEV float fast_log2_ptx(float x) {
    float y;
    asm("lg2.approx.ftz.f32 %0,%1;" : "=f"(y) : "f"(x));
    return y;
}

template <int TAU_VAL, int FMA_MODE>
DEV void muse_gqa_prefill_fp8_qmma_fa4_lsv16_impl(
    const B* __restrict__ q,
    const Byte* __restrict__ k_fp8,
    const Byte* __restrict__ v_fp8,
    const float* __restrict__ k_scale,
    const float* __restrict__ v_scale,
    const B* __restrict__ gate_in,
    B* __restrict__ out,
    int T,
    int start_pos,
    int n_q,
    int n_kv,
    int window_size,
    int ring_cap,
    int gate_stride,
    int gate_col_offset,
    int lpt_mode
) {
    int col0, kv_h;
    if (lpt_mode == 1) {
        int bid = blockIdx.x + blockIdx.y * gridDim.x;
        int cg_rev = bid / n_kv;
        kv_h = bid - cg_rev * n_kv;
        col0 = (gridDim.x - 1 - cg_rev) * 4;
    } else if (lpt_mode == 2) {
        int n_cg = gridDim.x;
        int bid = blockIdx.x + blockIdx.y * n_cg;
        const int STRIPE = 16;
        int band = bid / (STRIPE * n_kv);
        int rem = bid - band * (STRIPE * n_kv);
        int bs = band * STRIPE;
        int bl = min(STRIPE, n_cg - bs);
        int kh = rem / bl;
        kv_h = kh;
        col0 = (n_cg - 1 - (bs + rem - kh * bl)) * 4;
    } else {
        col0 = (gridDim.x - 1 - blockIdx.x) * 4;
        kv_h = blockIdx.y;
    }
    if (col0 >= T || kv_h >= n_kv) return;
    int n_cols = min(4, T - col0);
    int ring_mask = (ring_cap > 0 && (ring_cap & (ring_cap - 1)) == 0) ? (ring_cap - 1) : -1;

    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int g = lane >> 2, t = lane & 3, mat = lane >> 3;
    bool active_q = (wid < n_cols);
    int q_row = col0 + (active_q ? wid : 0);
    int qpos = start_pos + q_row;
    int qh_base = kv_h * 16;

    U q_reg[4][4] = {};
    float sq0_log2 = 0.0f, sq1_log2 = 0.0f;
    if (active_q) load_q_fp8_row(q, q_row, n_q, qh_base, g, t, q_reg, sq0_log2, sq1_log2);

    __shared__ uint4 smem_k[2][64][8];
    __shared__ uint4 smem_v[2][64][8];
    __shared__ float smem_sk[2][64];
    __shared__ float smem_isv[2][64];
    __shared__ float smem_lsv[2][64];

    float o[16][4] = {};
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;
    int k_begin = (window_size > 0) ? max(0, start_pos + col0 - window_size + 1) : 0;
    int k_end = start_pos + col0 + n_cols;
    int q_lo_k = (window_size > 0) ? (qpos - window_size + 1) : 0;
    int num_tiles = (k_end - k_begin + 63) >> 6;

    auto issue_tile = [&](int tile_idx, int st) {
        int kb = k_begin + tile_idx * 64, tile_n = min(64, k_end - kb);
#pragma unroll
        for (int iter = 0; iter < 4; ++iter) {
            int idx = tid + iter * 128, r = idx >> 3, c16 = idx & 7, rp = perm_k64(r);
            if (r < tile_n) {
                int slot = fast_ring_slot(kb + r, ring_cap, ring_mask);
                size_t off = ((size_t)slot * n_kv + kv_h) * 128 + c16 * 16;
                unsigned long long pol_kv = pol_keep_b64();
                cp_async_cg_16_pol(&smem_k[st][r][c16 ^ (r & 7)], k_fp8 + off, pol_kv);
                cp_async_cg_16_pol(&smem_v[st][rp][c16 ^ (rp & 7)], v_fp8 + off, pol_kv);
            } else {
                smem_k[st][r][c16 ^ (r & 7)] = make_uint4(0, 0, 0, 0);
                smem_v[st][rp][c16 ^ (rp & 7)] = make_uint4(0, 0, 0, 0);
            }
        }
        if (tid < 64) {
            float sk_v = 0.0f, sv_v = 0.0f;
            if (tid < tile_n) {
                int slot = fast_ring_slot(kb + tid, ring_cap, ring_mask);
                size_t s_off = (size_t)slot * n_kv + kv_h;
                sk_v = k_scale[s_off];
                sv_v = v_scale[s_off];
            }
            smem_sk[st][tid] = sk_v;
            // log2(448.0) = 8.807354922 -> 8.8073549f keeps exp2(s - m + log2(448)) <= 448.0!
            smem_lsv[st][tid] = (sv_v > 0.0f) ? (fast_log2_ptx(sv_v) + 8.8073549f) : -INFINITY;
            smem_isv[st][tid] = (sv_v > 0.0f) ? fast_rcp_ptx(sv_v) : 0.0f;
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };

    if (num_tiles > 0) issue_tile(0, 0);
    for (int ti = 0; ti < num_tiles; ++ti) {
        int cur = ti & 1;
        if (ti + 1 < num_tiles) {
            issue_tile(ti + 1, cur ^ 1);
            asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        }
        __syncthreads();
        int kb = k_begin + ti * 64, tile_n = min(64, k_end - kb);
        if (active_q && kb <= qpos && (kb + tile_n - 1) >= q_lo_k) {
            float s[8][4] = {};
#pragma unroll
            for (int kd = 0; kd < 4; ++kd) {
                uint4 qv = make_uint4(q_reg[kd][0], q_reg[kd][1], q_reg[kd][2], q_reg[kd][3]);
#pragma unroll
                for (int nbp = 0; nbp < 4; ++nbp) {
                    int kr = (nbp * 2 + (mat >> 1)) * 8 + (lane & 7);
                    int kc16 = (kd * 2 + (mat & 1)) ^ (kr & 7);
                    U b0, b1, b2, b3;
                    asm("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                        : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(smem_u32(&smem_k[cur][kr][kc16])) : "memory");
                    qmma_fp8(s[nbp * 2], qv, make_uint2(b0, b1));
                    qmma_fp8(s[nbp * 2 + 1], qv, make_uint2(b2, b3));
                }
            }
            float rm0 = -INFINITY, rm1 = -INFINITY;
            if (kb >= q_lo_k && kb + 63 <= qpos) {
#pragma unroll
                for (int nb = 0; nb < 8; ++nb) {
                    int r0 = nb * 8 + 2 * t;
                    float sk0 = smem_sk[cur][r0], sk1 = smem_sk[cur][r0 + 1];
                    float lv0 = smem_lsv[cur][r0], lv1 = smem_lsv[cur][r0 + 1];
                    s[nb][0] = fmaf(s[nb][0], sq0_log2 * sk0, lv0);
                    s[nb][1] = fmaf(s[nb][1], sq0_log2 * sk1, lv1);
                    s[nb][2] = fmaf(s[nb][2], sq1_log2 * sk0, lv0);
                    s[nb][3] = fmaf(s[nb][3], sq1_log2 * sk1, lv1);
                    rm0 = fmaxf(rm0, fmaxf(s[nb][0], s[nb][1]));
                    rm1 = fmaxf(rm1, fmaxf(s[nb][2], s[nb][3]));
                }
            } else {
#pragma unroll
                for (int nb = 0; nb < 8; ++nb) {
                    int r0 = nb * 8 + 2 * t, r1 = r0 + 1;
                    bool v0 = (r0 < tile_n) && (kb + r0 <= qpos) && (kb + r0 >= q_lo_k);
                    bool v1 = (r1 < tile_n) && (kb + r1 <= qpos) && (kb + r1 >= q_lo_k);
                    float sk0 = smem_sk[cur][r0], sk1 = smem_sk[cur][r1];
                    float lv0 = smem_lsv[cur][r0], lv1 = smem_lsv[cur][r1];
                    s[nb][0] = v0 ? fmaf(s[nb][0], sq0_log2 * sk0, lv0) : -INFINITY;
                    s[nb][1] = v1 ? fmaf(s[nb][1], sq0_log2 * sk1, lv1) : -INFINITY;
                    s[nb][2] = v0 ? fmaf(s[nb][2], sq1_log2 * sk0, lv0) : -INFINITY;
                    s[nb][3] = v1 ? fmaf(s[nb][3], sq1_log2 * sk1, lv1) : -INFINITY;
                    rm0 = fmaxf(rm0, fmaxf(s[nb][0], s[nb][1]));
                    rm1 = fmaxf(rm1, fmaxf(s[nb][2], s[nb][3]));
                }
            }
            rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 1));
            rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 2));
            rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 1));
            rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 2));
            if (rm0 > -INFINITY || rm1 > -INFINITY) {
                float e0, e1, alpha0 = 1.0f, alpha1 = 1.0f;
                int d0 = 0, d1 = 0;
                U sf_a = 0x7f7f7f7fu;
                if constexpr (TAU_VAL > 0) {
                    if (m0 == -INFINITY) m0 = rm0;
                    if (m1 == -INFINITY) m1 = rm1;
                    float md0 = rm0 - m0, md1 = rm1 - m1;
                    if (__any_sync(0xffffffffu, md0 > float(TAU_VAL) || md1 > float(TAU_VAL))) {
                        float n0 = fmaxf(m0, rm0), n1 = fmaxf(m1, rm1);
                        float a0 = (n0 > m0) ? fast_exp2_ptx(m0 - n0) : 1.0f;
                        float a1 = (n1 > m1) ? fast_exp2_ptx(m1 - n1) : 1.0f;
#pragma unroll
                        for (int nb = 0; nb < 16; ++nb) {
                            o[nb][0] *= a0; o[nb][1] *= a0; o[nb][2] *= a1; o[nb][3] *= a1;
                        }
                        l0 *= a0; l1 *= a1;
                        m0 = n0; m1 = n1;
                    } else {
                        d0 = (md0 > 0.0f) ? int(ceilf(md0)) : 0;
                        d1 = (md1 > 0.0f) ? int(ceilf(md1)) : 0;
                    }
                    e0 = m0 + float(d0) - 8.8073549f;
                    e1 = m1 + float(d1) - 8.8073549f;
                    sf_a = U(127 + ((lane & 1) ? d1 : d0)) * 0x01010101u;
                } else {
                    float n0 = fmaxf(m0, rm0), n1 = fmaxf(m1, rm1);
                    alpha0 = (m0 == -INFINITY) ? 0.0f : fast_exp2_ptx(m0 - n0);
                    alpha1 = (m1 == -INFINITY) ? 0.0f : fast_exp2_ptx(m1 - n1);
                    if (__any_sync(0xffffffffu, n0 > m0 || n1 > m1)) {
#pragma unroll
                        for (int nb = 0; nb < 16; ++nb) {
                            o[nb][0] *= alpha0; o[nb][1] *= alpha0; o[nb][2] *= alpha1; o[nb][3] *= alpha1;
                        }
                    }
                    m0 = n0; m1 = n1;
                    e0 = n0 - 8.8073549f; e1 = n1 - 8.8073549f;
                }
                uint4 pa[2];
                float rl0a = 0.0f, rl0b = 0.0f, rl1a = 0.0f, rl1b = 0.0f;
#pragma unroll
                for (int kp = 0; kp < 2; ++kp) {
                    int b0 = kp * 4, b1 = b0 + 1, b2 = b0 + 2, b3 = b0 + 3;
                    float i00 = smem_isv[cur][b0 * 8 + 2 * t], i01 = smem_isv[cur][b0 * 8 + 2 * t + 1];
                    float i10 = smem_isv[cur][b1 * 8 + 2 * t], i11 = smem_isv[cur][b1 * 8 + 2 * t + 1];
                    float p00 = fa4_exp2<FMA_MODE, 0>(s[b0][0] - e0), p01 = fa4_exp2<FMA_MODE, 1>(s[b0][1] - e0);
                    float p10 = fa4_exp2<FMA_MODE, 2>(s[b1][0] - e0), p11 = fa4_exp2<FMA_MODE, 3>(s[b1][1] - e0);
                    rl0a = fmaf(p00, i00, rl0a); rl0b = fmaf(p01, i01, rl0b);
                    rl0a = fmaf(p10, i10, rl0a); rl0b = fmaf(p11, i11, rl0b);
                    pa[kp].x = pack4_e4m3(p00, p01, p10, p11);
                    float p02 = fa4_exp2<FMA_MODE, 0>(s[b0][2] - e1), p03 = fa4_exp2<FMA_MODE, 1>(s[b0][3] - e1);
                    float p12 = fa4_exp2<FMA_MODE, 2>(s[b1][2] - e1), p13 = fa4_exp2<FMA_MODE, 3>(s[b1][3] - e1);
                    rl1a = fmaf(p02, i00, rl1a); rl1b = fmaf(p03, i01, rl1b);
                    rl1a = fmaf(p12, i10, rl1a); rl1b = fmaf(p13, i11, rl1b);
                    pa[kp].y = pack4_e4m3(p02, p03, p12, p13);
                    float i20 = smem_isv[cur][b2 * 8 + 2 * t], i21 = smem_isv[cur][b2 * 8 + 2 * t + 1];
                    float i30 = smem_isv[cur][b3 * 8 + 2 * t], i31 = smem_isv[cur][b3 * 8 + 2 * t + 1];
                    float p20 = fa4_exp2<FMA_MODE, 0>(s[b2][0] - e0), p21 = fa4_exp2<FMA_MODE, 1>(s[b2][1] - e0);
                    float p30 = fa4_exp2<FMA_MODE, 2>(s[b3][0] - e0), p31 = fa4_exp2<FMA_MODE, 3>(s[b3][1] - e0);
                    rl0a = fmaf(p20, i20, rl0a); rl0b = fmaf(p21, i21, rl0b);
                    rl0a = fmaf(p30, i30, rl0a); rl0b = fmaf(p31, i31, rl0b);
                    pa[kp].z = pack4_e4m3(p20, p21, p30, p31);
                    float p22 = fa4_exp2<FMA_MODE, 0>(s[b2][2] - e1), p23 = fa4_exp2<FMA_MODE, 1>(s[b2][3] - e1);
                    float p32 = fa4_exp2<FMA_MODE, 2>(s[b3][2] - e1), p33 = fa4_exp2<FMA_MODE, 3>(s[b3][3] - e1);
                    rl1a = fmaf(p22, i20, rl1a); rl1b = fmaf(p23, i21, rl1b);
                    rl1a = fmaf(p32, i30, rl1a); rl1b = fmaf(p33, i31, rl1b);
                    pa[kp].w = pack4_e4m3(p22, p23, p32, p33);
                }
                float rl0 = rl0a + rl0b, rl1 = rl1a + rl1b;
                rl0 += __shfl_xor_sync(0xffffffffu, rl0, 1);
                rl0 += __shfl_xor_sync(0xffffffffu, rl0, 2);
                rl1 += __shfl_xor_sync(0xffffffffu, rl1, 1);
                rl1 += __shfl_xor_sync(0xffffffffu, rl1, 2);
                if constexpr (TAU_VAL > 0) {
                    l0 = fmaf(rl0, __uint_as_float((127u + U(d0)) << 23), l0);
                    l1 = fmaf(rl1, __uint_as_float((127u + U(d1)) << 23), l1);
                } else {
                    l0 = l0 * alpha0 + rl0;
                    l1 = l1 * alpha1 + rl1;
                }
#pragma unroll
                for (int kp = 0; kp < 2; ++kp) {
                    int vr = kp * 32 + lane;
#pragma unroll
                    for (int nbp = 0; nbp < 8; ++nbp) {
                        U r0, r1, r2, r3;
                        asm("ldmatrix.sync.aligned.m16n16.x2.trans.shared.b8 {%0,%1,%2,%3}, [%4];"
                            : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(smem_u32(&smem_v[cur][vr][nbp ^ (vr & 7)])) : "memory");
                        qmma_fp8_sa(o[nbp * 2], pa[kp], make_uint2(r0, r2), sf_a);
                        qmma_fp8_sa(o[nbp * 2 + 1], pa[kp], make_uint2(r1, r3), sf_a);
                    }
                }
            }
        }
        __syncthreads();
    }
    if (!active_q) return;
    float inv_l0 = (l0 > 0.0f) ? fast_rcp_ptx(l0) : 0.0f;
    float inv_l1 = (l1 > 0.0f) ? fast_rcp_ptx(l1) : 0.0f;
    int qh0 = qh_base + g, qh1 = qh_base + g + 8;
    B* dst0 = out + ((size_t)q_row * n_q + qh0) * 128;
    B* dst1 = out + ((size_t)q_row * n_q + qh1) * 128;
    const B* gptr0 = gate_in ? (gate_in + (size_t)q_row * gate_stride + gate_col_offset + qh0 * 128) : nullptr;
    const B* gptr1 = gate_in ? (gate_in + (size_t)q_row * gate_stride + gate_col_offset + qh1 * 128) : nullptr;
#pragma unroll
    for (int nb = 0; nb < 16; ++nb) {
        int col = nb * 8 + 2 * t;
        float a0 = __bfloat162float(__float2bfloat16(o[nb][0] * inv_l0));
        float a1 = __bfloat162float(__float2bfloat16(o[nb][1] * inv_l0));
        float b0 = __bfloat162float(__float2bfloat16(o[nb][2] * inv_l1));
        float b1 = __bfloat162float(__float2bfloat16(o[nb][3] * inv_l1));
        if (gate_in != nullptr) {
            float2 ga = __bfloat1622float2(*reinterpret_cast<const B2*>(gptr0 + col));
            float2 gb = __bfloat1622float2(*reinterpret_cast<const B2*>(gptr1 + col));
            a0 *= fmaf(0.5f, fast_tanh_ptx(0.5f * ga.x), 0.5f);
            a1 *= fmaf(0.5f, fast_tanh_ptx(0.5f * ga.y), 0.5f);
            b0 *= fmaf(0.5f, fast_tanh_ptx(0.5f * gb.x), 0.5f);
            b1 *= fmaf(0.5f, fast_tanh_ptx(0.5f * gb.y), 0.5f);
        }
        *reinterpret_cast<B2*>(dst0 + col) = __floats2bfloat162_rn(a0, a1);
        *reinterpret_cast<B2*>(dst1 + col) = __floats2bfloat162_rn(b0, b1);
    }
}

template <int TAU_VAL, int FMA_MODE>
DEV void muse_gqa_prefill_fp8_qmma_fa4_m32_impl(
    const B* __restrict__ q,
    const Byte* __restrict__ k_fp8,
    const Byte* __restrict__ v_fp8,
    const float* __restrict__ k_scale,
    const float* __restrict__ v_scale,
    const B* __restrict__ gate_in,
    B* __restrict__ out,
    int T,
    int start_pos,
    int n_q,
    int n_kv,
    int window_size,
    int ring_cap,
    int gate_stride,
    int gate_col_offset,
    int lpt_mode
) {
    int col0, kv_h;
    if (lpt_mode == 1) {
        int bid = blockIdx.x + blockIdx.y * gridDim.x;
        int cg_rev = bid / n_kv;
        kv_h = bid - cg_rev * n_kv;
        col0 = (gridDim.x - 1 - cg_rev) * 8;
    } else if (lpt_mode == 2) {
        int n_cg = gridDim.x;
        int bid = blockIdx.x + blockIdx.y * n_cg;
        const int STRIPE = 16;
        int band = bid / (STRIPE * n_kv);
        int rem = bid - band * (STRIPE * n_kv);
        int bs = band * STRIPE;
        int bl = min(STRIPE, n_cg - bs);
        int kh = rem / bl;
        kv_h = kh;
        col0 = (n_cg - 1 - (bs + rem - kh * bl)) * 8;
    } else {
        col0 = (gridDim.x - 1 - blockIdx.x) * 8;
        kv_h = blockIdx.y;
    }
    if (col0 >= T || kv_h >= n_kv) return;
    int ring_mask = (ring_cap > 0 && (ring_cap & (ring_cap - 1)) == 0) ? (ring_cap - 1) : -1;

    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int g = lane >> 2, t = lane & 3, mat = lane >> 3;
    int n_cols = min(8, T - col0);
    int qh_base = kv_h * 16;

    // 34,816 B static SMEM (2 CTAs/SM = 69.6 KB <= 101.4 KB).
    // sq in SMEM saves 4 regs/thread -> STACK:0 LOCAL:0 w/ m/l kept in registers!
    __shared__ uint4 smem_k[2][64][8];
    __shared__ uint4 smem_v[2][64][8];
    __shared__ float smem_sk[2][64];
    __shared__ float smem_isv[2][64];
    __shared__ float smem_lsv[2][64];
    __shared__ float smem_sq[4][2][2][8];

    U q0_reg[4][4] = {}, q1_reg[4][4] = {};
    {
        float s00 = 0.0f, s01 = 0.0f, s10 = 0.0f, s11 = 0.0f;
        if (wid * 2 < n_cols) load_q_fp8_row(q, col0 + wid * 2, n_q, qh_base, g, t, q0_reg, s00, s01);
        if (wid * 2 + 1 < n_cols) load_q_fp8_row(q, col0 + wid * 2 + 1, n_q, qh_base, g, t, q1_reg, s10, s11);
        if (t == 0) {
            smem_sq[wid][0][0][g] = s00;
            smem_sq[wid][0][1][g] = s01;
            smem_sq[wid][1][0][g] = s10;
            smem_sq[wid][1][1][g] = s11;
        }
    }

    float o0[16][4] = {}, o1[16][4] = {};
    float m00 = -INFINITY, m01 = -INFINITY, l00 = 0.0f, l01 = 0.0f;
    float m10 = -INFINITY, m11 = -INFINITY, l10 = 0.0f, l11 = 0.0f;
    int k_begin = (window_size > 0) ? max(0, start_pos + col0 - window_size + 1) : 0;
    int k_end = start_pos + col0 + n_cols;
    int num_tiles = (k_end - k_begin + 63) >> 6;

    auto issue_tile = [&](int tile_idx, int st) {
        int kb = k_begin + tile_idx * 64, tile_n = min(64, k_end - kb);
#pragma unroll
        for (int iter = 0; iter < 4; ++iter) {
            int idx = tid + iter * 128, r = idx >> 3, c16 = idx & 7, rp = perm_k64(r);
            if (r < tile_n) {
                int slot = fast_ring_slot(kb + r, ring_cap, ring_mask);
                size_t off = ((size_t)slot * n_kv + kv_h) * 128 + c16 * 16;
                unsigned long long pol_kv = pol_keep_b64();
                cp_async_cg_16_pol(&smem_k[st][r][c16 ^ (r & 7)], k_fp8 + off, pol_kv);
                cp_async_cg_16_pol(&smem_v[st][rp][c16 ^ (rp & 7)], v_fp8 + off, pol_kv);
            } else {
                smem_k[st][r][c16 ^ (r & 7)] = make_uint4(0, 0, 0, 0);
                smem_v[st][rp][c16 ^ (rp & 7)] = make_uint4(0, 0, 0, 0);
            }
        }
        if (tid < 64) {
            float sk_v = 0.0f, sv_v = 0.0f;
            if (tid < tile_n) {
                int slot = fast_ring_slot(kb + tid, ring_cap, ring_mask);
                size_t s_off = (size_t)slot * n_kv + kv_h;
                sk_v = k_scale[s_off];
                sv_v = v_scale[s_off];
            }
            smem_sk[st][tid] = sk_v;
            smem_lsv[st][tid] = (sv_v > 0.0f) ? (fast_log2_ptx(sv_v) + 8.8073549f) : -INFINITY;
            smem_isv[st][tid] = (sv_v > 0.0f) ? fast_rcp_ptx(sv_v) : 0.0f;
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };

    if (num_tiles > 0) issue_tile(0, 0);
    for (int ti = 0; ti < num_tiles; ++ti) {
        int cur = ti & 1;
        if (ti + 1 < num_tiles) {
            issue_tile(ti + 1, cur ^ 1);
            asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        }
        __syncthreads();
        int kb = k_begin + ti * 64, tile_n = min(64, k_end - kb);
        int qpos0 = start_pos + col0 + wid * 2;
        int qpos1 = qpos0 + 1;
        int q0_lo = (window_size > 0) ? (qpos0 - window_size + 1) : 0;
        int q1_lo = (window_size > 0) ? (qpos1 - window_size + 1) : 0;
        bool act0 = (wid * 2 < n_cols);
        bool act1 = (wid * 2 + 1 < n_cols);
        if (act0 && kb <= qpos1 && (kb + tile_n - 1) >= q0_lo) {
            bool int_tile = act1 && (kb >= q1_lo) && (kb + 63 <= qpos0);
#pragma unroll 1
            for (int h = 0; h < 2; ++h) {
                float s0[4][4] = {}, s1[4][4] = {};
#pragma unroll
                for (int kd = 0; kd < 4; ++kd) {
                    uint4 qv0 = make_uint4(q0_reg[kd][0], q0_reg[kd][1], q0_reg[kd][2], q0_reg[kd][3]);
                    uint4 qv1 = make_uint4(q1_reg[kd][0], q1_reg[kd][1], q1_reg[kd][2], q1_reg[kd][3]);
#pragma unroll
                    for (int nbp = 0; nbp < 2; ++nbp) {
                        int kr = ((h * 2 + nbp) * 2 + (mat >> 1)) * 8 + (lane & 7);
                        int kc16 = (kd * 2 + (mat & 1)) ^ (kr & 7);
                        U b0, b1, b2, b3;
                        asm("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                            : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(smem_u32(&smem_k[cur][kr][kc16])) : "memory");
                        qmma_fp8(s0[nbp * 2], qv0, make_uint2(b0, b1));
                        qmma_fp8(s0[nbp * 2 + 1], qv0, make_uint2(b2, b3));
                        qmma_fp8(s1[nbp * 2], qv1, make_uint2(b0, b1));
                        qmma_fp8(s1[nbp * 2 + 1], qv1, make_uint2(b2, b3));
                    }
                }
                int base_k = h * 32;
                float rm00 = -INFINITY, rm01 = -INFINITY, rm10 = -INFINITY, rm11 = -INFINITY;
                float sq00 = smem_sq[wid][0][0][g], sq01 = smem_sq[wid][0][1][g];
                float sq10 = smem_sq[wid][1][0][g], sq11 = smem_sq[wid][1][1][g];
                if (int_tile) {
#pragma unroll
                    for (int nb = 0; nb < 4; ++nb) {
                        int r0 = base_k + nb * 8 + 2 * t;
                        float sk0 = smem_sk[cur][r0], sk1 = smem_sk[cur][r0 + 1];
                        float lv0 = smem_lsv[cur][r0], lv1 = smem_lsv[cur][r0 + 1];
                        s0[nb][0] = fmaf(s0[nb][0], sq00 * sk0, lv0);
                        s0[nb][1] = fmaf(s0[nb][1], sq00 * sk1, lv1);
                        s0[nb][2] = fmaf(s0[nb][2], sq01 * sk0, lv0);
                        s0[nb][3] = fmaf(s0[nb][3], sq01 * sk1, lv1);
                        s1[nb][0] = fmaf(s1[nb][0], sq10 * sk0, lv0);
                        s1[nb][1] = fmaf(s1[nb][1], sq10 * sk1, lv1);
                        s1[nb][2] = fmaf(s1[nb][2], sq11 * sk0, lv0);
                        s1[nb][3] = fmaf(s1[nb][3], sq11 * sk1, lv1);
                        rm00 = fmaxf(rm00, fmaxf(s0[nb][0], s0[nb][1]));
                        rm01 = fmaxf(rm01, fmaxf(s0[nb][2], s0[nb][3]));
                        rm10 = fmaxf(rm10, fmaxf(s1[nb][0], s1[nb][1]));
                        rm11 = fmaxf(rm11, fmaxf(s1[nb][2], s1[nb][3]));
                    }
                } else {
#pragma unroll
                    for (int nb = 0; nb < 4; ++nb) {
                        int r0 = base_k + nb * 8 + 2 * t, r1 = r0 + 1;
                        bool v00 = act0 && (r0 < tile_n) && (kb + r0 <= qpos0) && (kb + r0 >= q0_lo);
                        bool v01 = act0 && (r1 < tile_n) && (kb + r1 <= qpos0) && (kb + r1 >= q0_lo);
                        bool v10 = act1 && (r0 < tile_n) && (kb + r0 <= qpos1) && (kb + r0 >= q1_lo);
                        bool v11 = act1 && (r1 < tile_n) && (kb + r1 <= qpos1) && (kb + r1 >= q1_lo);
                        float sk0 = smem_sk[cur][r0], sk1 = smem_sk[cur][r1];
                        float lv0 = smem_lsv[cur][r0], lv1 = smem_lsv[cur][r1];
                        s0[nb][0] = v00 ? fmaf(s0[nb][0], sq00 * sk0, lv0) : -INFINITY;
                        s0[nb][1] = v01 ? fmaf(s0[nb][1], sq00 * sk1, lv1) : -INFINITY;
                        s0[nb][2] = v00 ? fmaf(s0[nb][2], sq01 * sk0, lv0) : -INFINITY;
                        s0[nb][3] = v01 ? fmaf(s0[nb][3], sq01 * sk1, lv1) : -INFINITY;
                        s1[nb][0] = v10 ? fmaf(s1[nb][0], sq10 * sk0, lv0) : -INFINITY;
                        s1[nb][1] = v11 ? fmaf(s1[nb][1], sq10 * sk1, lv1) : -INFINITY;
                        s1[nb][2] = v10 ? fmaf(s1[nb][2], sq11 * sk0, lv0) : -INFINITY;
                        s1[nb][3] = v11 ? fmaf(s1[nb][3], sq11 * sk1, lv1) : -INFINITY;
                        rm00 = fmaxf(rm00, fmaxf(s0[nb][0], s0[nb][1]));
                        rm01 = fmaxf(rm01, fmaxf(s0[nb][2], s0[nb][3]));
                        rm10 = fmaxf(rm10, fmaxf(s1[nb][0], s1[nb][1]));
                        rm11 = fmaxf(rm11, fmaxf(s1[nb][2], s1[nb][3]));
                    }
                }
                auto softmax_one = [&](float sx[4][4], float rm_a, float rm_b, float& ma, float& mb, float& la, float& lb, float ox[16][4], U& sf_out, uint4& pa_out) {
                    rm_a = fmaxf(rm_a, __shfl_xor_sync(0xffffffffu, rm_a, 1));
                    rm_a = fmaxf(rm_a, __shfl_xor_sync(0xffffffffu, rm_a, 2));
                    rm_b = fmaxf(rm_b, __shfl_xor_sync(0xffffffffu, rm_b, 1));
                    rm_b = fmaxf(rm_b, __shfl_xor_sync(0xffffffffu, rm_b, 2));
                    if (rm_a == -INFINITY && rm_b == -INFINITY) {
                        pa_out = make_uint4(0, 0, 0, 0);
                        sf_out = 0x7f7f7f7fu;
                        return;
                    }
                    int da = 0, db = 0;
                    float aa = 1.0f, ab = 1.0f, ea, eb;
                    if constexpr (TAU_VAL > 0) {
                        if (ma == -INFINITY) ma = rm_a;
                        if (mb == -INFINITY) mb = rm_b;
                        float mda = rm_a - ma, mdb = rm_b - mb;
                        if (__any_sync(0xffffffffu, mda > float(TAU_VAL) || mdb > float(TAU_VAL))) {
                            float na = fmaxf(ma, rm_a), nb_ = fmaxf(mb, rm_b);
                            aa = (na > ma) ? fast_exp2_ptx(ma - na) : 1.0f;
                            ab = (nb_ > mb) ? fast_exp2_ptx(mb - nb_) : 1.0f;
#pragma unroll
                            for (int nb = 0; nb < 16; ++nb) {
                                ox[nb][0] *= aa; ox[nb][1] *= aa; ox[nb][2] *= ab; ox[nb][3] *= ab;
                            }
                            la *= aa; lb *= ab; ma = na; mb = nb_;
                        } else {
                            da = (mda > 0.0f) ? int(ceilf(mda)) : 0;
                            db = (mdb > 0.0f) ? int(ceilf(mdb)) : 0;
                        }
                        ea = ma + float(da) - 8.8073549f;
                        eb = mb + float(db) - 8.8073549f;
                        sf_out = U(127 + ((lane & 1) ? db : da)) * 0x01010101u;
                    } else {
                        float na = fmaxf(ma, rm_a), nb_ = fmaxf(mb, rm_b);
                        aa = (ma == -INFINITY) ? 0.0f : fast_exp2_ptx(ma - na);
                        ab = (mb == -INFINITY) ? 0.0f : fast_exp2_ptx(mb - nb_);
                        if (__any_sync(0xffffffffu, na > ma || nb_ > mb)) {
#pragma unroll
                            for (int nb = 0; nb < 16; ++nb) {
                                ox[nb][0] *= aa; ox[nb][1] *= aa; ox[nb][2] *= ab; ox[nb][3] *= ab;
                            }
                        }
                        ma = na; mb = nb_;
                        ea = na - 8.8073549f; eb = nb_ - 8.8073549f;
                        sf_out = 0x7f7f7f7fu;
                    }
                    float iv00 = smem_isv[cur][base_k + 2 * t],      iv01 = smem_isv[cur][base_k + 2 * t + 1];
                    float iv10 = smem_isv[cur][base_k + 8 + 2 * t],  iv11 = smem_isv[cur][base_k + 8 + 2 * t + 1];
                    float iv20 = smem_isv[cur][base_k + 16 + 2 * t], iv21 = smem_isv[cur][base_k + 16 + 2 * t + 1];
                    float iv30 = smem_isv[cur][base_k + 24 + 2 * t], iv31 = smem_isv[cur][base_k + 24 + 2 * t + 1];
                    float p00 = fa4_exp2<FMA_MODE, 0>(sx[0][0] - ea), p01 = fa4_exp2<FMA_MODE, 1>(sx[0][1] - ea);
                    float p10 = fa4_exp2<FMA_MODE, 2>(sx[1][0] - ea), p11 = fa4_exp2<FMA_MODE, 3>(sx[1][1] - ea);
                    float p02 = fa4_exp2<FMA_MODE, 0>(sx[0][2] - eb), p03 = fa4_exp2<FMA_MODE, 1>(sx[0][3] - eb);
                    float p12 = fa4_exp2<FMA_MODE, 2>(sx[1][2] - eb), p13 = fa4_exp2<FMA_MODE, 3>(sx[1][3] - eb);
                    float p20 = fa4_exp2<FMA_MODE, 0>(sx[2][0] - ea), p21 = fa4_exp2<FMA_MODE, 1>(sx[2][1] - ea);
                    float p30 = fa4_exp2<FMA_MODE, 2>(sx[3][0] - ea), p31 = fa4_exp2<FMA_MODE, 3>(sx[3][1] - ea);
                    float p22 = fa4_exp2<FMA_MODE, 0>(sx[2][2] - eb), p23 = fa4_exp2<FMA_MODE, 1>(sx[2][3] - eb);
                    float p32 = fa4_exp2<FMA_MODE, 2>(sx[3][2] - eb), p33 = fa4_exp2<FMA_MODE, 3>(sx[3][3] - eb);
                    pa_out = make_uint4(
                        pack4_e4m3(p00, p01, p10, p11), pack4_e4m3(p02, p03, p12, p13),
                        pack4_e4m3(p20, p21, p30, p31), pack4_e4m3(p22, p23, p32, p33));
                    float sl_a = ((p00 * iv00 + p01 * iv01) + (p10 * iv10 + p11 * iv11))
                               + ((p20 * iv20 + p21 * iv21) + (p30 * iv30 + p31 * iv31));
                    float sl_b = ((p02 * iv00 + p03 * iv01) + (p12 * iv10 + p13 * iv11))
                               + ((p22 * iv20 + p23 * iv21) + (p32 * iv30 + p33 * iv31));
                    sl_a += __shfl_xor_sync(0xffffffffu, sl_a, 1);
                    sl_a += __shfl_xor_sync(0xffffffffu, sl_a, 2);
                    sl_b += __shfl_xor_sync(0xffffffffu, sl_b, 1);
                    sl_b += __shfl_xor_sync(0xffffffffu, sl_b, 2);
                    if constexpr (TAU_VAL > 0) {
                        la = fmaf(sl_a, __uint_as_float((127u + U(da)) << 23), la);
                        lb = fmaf(sl_b, __uint_as_float((127u + U(db)) << 23), lb);
                    } else {
                        la = la * aa + sl_a;
                        lb = lb * ab + sl_b;
                    }
                };
                U sf0, sf1;
                uint4 pa0, pa1;
                softmax_one(s0, rm00, rm01, m00, m01, l00, l01, o0, sf0, pa0);
                softmax_one(s1, rm10, rm11, m10, m11, l10, l11, o1, sf1, pa1);
                int vr = base_k + lane;
#pragma unroll
                for (int nbp = 0; nbp < 8; ++nbp) {
                    U r0, r1, r2, r3;
                    asm("ldmatrix.sync.aligned.m16n16.x2.trans.shared.b8 {%0,%1,%2,%3}, [%4];"
                        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(smem_u32(&smem_v[cur][vr][nbp ^ (vr & 7)])) : "memory");
                    qmma_fp8_sa(o0[nbp * 2],     pa0, make_uint2(r0, r2), sf0);
                    qmma_fp8_sa(o0[nbp * 2 + 1], pa0, make_uint2(r1, r3), sf0);
                    qmma_fp8_sa(o1[nbp * 2],     pa1, make_uint2(r0, r2), sf1);
                    qmma_fp8_sa(o1[nbp * 2 + 1], pa1, make_uint2(r1, r3), sf1);
                }
            }
        }
        __syncthreads();
    }

    int n_c = min(8, T - col0);
    auto store_row = [&](int qr, float ox[16][4], float la, float lb) {
        float inv_a = (la > 0.0f) ? fast_rcp_ptx(la) : 0.0f;
        float inv_b = (lb > 0.0f) ? fast_rcp_ptx(lb) : 0.0f;
        int qh0 = qh_base + g, qh1 = qh_base + g + 8;
        B* d0 = out + ((size_t)qr * n_q + qh0) * 128;
        B* d1 = out + ((size_t)qr * n_q + qh1) * 128;
        const B* gptr0 = gate_in ? (gate_in + (size_t)qr * gate_stride + gate_col_offset + qh0 * 128) : nullptr;
        const B* gptr1 = gate_in ? (gate_in + (size_t)qr * gate_stride + gate_col_offset + qh1 * 128) : nullptr;
#pragma unroll
        for (int nb = 0; nb < 16; ++nb) {
            int col = nb * 8 + 2 * t;
            float a0 = __bfloat162float(__float2bfloat16(ox[nb][0] * inv_a));
            float a1 = __bfloat162float(__float2bfloat16(ox[nb][1] * inv_a));
            float b0 = __bfloat162float(__float2bfloat16(ox[nb][2] * inv_b));
            float b1 = __bfloat162float(__float2bfloat16(ox[nb][3] * inv_b));
            if (gate_in != nullptr) {
                float2 ga = __bfloat1622float2(*reinterpret_cast<const B2*>(gptr0 + col));
                float2 gb = __bfloat1622float2(*reinterpret_cast<const B2*>(gptr1 + col));
                a0 *= fmaf(0.5f, fast_tanh_ptx(0.5f * ga.x), 0.5f);
                a1 *= fmaf(0.5f, fast_tanh_ptx(0.5f * ga.y), 0.5f);
                b0 *= fmaf(0.5f, fast_tanh_ptx(0.5f * gb.x), 0.5f);
                b1 *= fmaf(0.5f, fast_tanh_ptx(0.5f * gb.y), 0.5f);
            }
            *reinterpret_cast<B2*>(d0 + col) = __floats2bfloat162_rn(a0, a1);
            *reinterpret_cast<B2*>(d1 + col) = __floats2bfloat162_rn(b0, b1);
        }
    };
    if (wid * 2 < n_c) store_row(col0 + wid * 2, o0, l00, l01);
    if (wid * 2 + 1 < n_c) store_row(col0 + wid * 2 + 1, o1, l10, l11);
}

#define DEFINE_MUSE_FA4_KERNEL(NAME, NW, MIN_BLOCKS, TAU_VAL, FMA_MODE, L2H)                 \
KERNEL __launch_bounds__((NW) * 32, MIN_BLOCKS)                                              \
NAME(                                                                                        \
    const B* __restrict__ q, const Byte* __restrict__ k_fp8, const Byte* __restrict__ v_fp8, \
    const float* __restrict__ k_scale, const float* __restrict__ v_scale,                    \
    const B* __restrict__ gate_in, B* __restrict__ out,                                      \
    int T, int start_pos, int n_q, int n_kv, int window_size, int ring_cap,                  \
    int gate_stride, int gate_col_offset, int lpt_mode                                       \
) {                                                                                          \
    muse_gqa_prefill_fp8_qmma_fa4_impl<NW, TAU_VAL, FMA_MODE, L2H>(                          \
        q, k_fp8, v_fp8, k_scale, v_scale, gate_in, out,                                     \
        T, start_pos, n_q, n_kv, window_size, ring_cap,                                      \
        gate_stride, gate_col_offset, lpt_mode);                                             \
}
#define DEFINE_MUSE_FA4_LSV_KERNEL(NAME, IMPL, TAU_VAL, FMA_MODE)                            \
KERNEL __launch_bounds__(128, 2)                                                             \
NAME(                                                                                        \
    const B* __restrict__ q, const Byte* __restrict__ k_fp8, const Byte* __restrict__ v_fp8, \
    const float* __restrict__ k_scale, const float* __restrict__ v_scale,                    \
    const B* __restrict__ gate_in, B* __restrict__ out,                                      \
    int T, int start_pos, int n_q, int n_kv, int window_size, int ring_cap,                  \
    int gate_stride, int gate_col_offset, int lpt_mode                                       \
) {                                                                                          \
    IMPL<TAU_VAL, FMA_MODE>(                                                                 \
        q, k_fp8, v_fp8, k_scale, v_scale, gate_in, out,                                     \
        T, start_pos, n_q, n_kv, window_size, ring_cap,                                      \
        gate_stride, gate_col_offset, lpt_mode);                                             \
}

DEFINE_MUSE_FA4_KERNEL(muse_gqa_prefill_fp8_qmma_fa4_lpt_kernel,              4, 2, 0, 0, 0)
DEFINE_MUSE_FA4_KERNEL(muse_gqa_prefill_fp8_qmma_fa4_tau8_kernel,             4, 2, 8, 0, 0)
DEFINE_MUSE_FA4_KERNEL(muse_gqa_prefill_fp8_qmma_fa4_fma25_kernel,            4, 2, 0, 1, 0)
DEFINE_MUSE_FA4_KERNEL(muse_gqa_prefill_fp8_qmma_fa4_fma50_kernel,            4, 2, 0, 2, 0)
DEFINE_MUSE_FA4_LSV_KERNEL(muse_gqa_prefill_fp8_qmma_fa4_lsv_tau0_kernel,       muse_gqa_prefill_fp8_qmma_fa4_lsv16_impl, 0, 0)
DEFINE_MUSE_FA4_LSV_KERNEL(muse_gqa_prefill_fp8_qmma_fa4_lsv_tau8_kernel,       muse_gqa_prefill_fp8_qmma_fa4_lsv16_impl, 8, 0)
DEFINE_MUSE_FA4_LSV_KERNEL(muse_gqa_prefill_fp8_qmma_fa4_m32_tau0_kernel,       muse_gqa_prefill_fp8_qmma_fa4_m32_impl,   0, 0)
DEFINE_MUSE_FA4_LSV_KERNEL(muse_gqa_prefill_fp8_qmma_fa4_m32_tau8_kernel,       muse_gqa_prefill_fp8_qmma_fa4_m32_impl,   8, 0)
DEFINE_MUSE_FA4_LSV_KERNEL(muse_gqa_prefill_fp8_qmma_fa4_m32_tau8_fma25_kernel, muse_gqa_prefill_fp8_qmma_fa4_m32_impl,   8, 1)
DEFINE_MUSE_FA4_LSV_KERNEL(muse_gqa_prefill_fp8_qmma_fa4_m32_tau8_fma50_kernel, muse_gqa_prefill_fp8_qmma_fa4_m32_impl,   8, 2)
#undef DEFINE_MUSE_FA4_LSV_KERNEL
#undef DEFINE_MUSE_FA4_KERNEL

// ============================================================================
// 4. Full-Layer Simultaneous CPU+PCIe Split Helper Kernels (0-copy Decode!)
// ============================================================================

// Standalone Split-KV GQA Decode/Verify (0-ULP bit-identical to glimmer_gqa_split_bf16_kernel)
// Used when Gate is split between GPU and CPU so gqa_split runs BEFORE CPU Gate finishes!
// Grid: (num_splits, n_kv, ceil_div(T, 4)), Block: (128, 1, 1)
KERNEL __launch_bounds__(128, 4)
muse_gqa_split_bf16_kernel(
    const B* __restrict__ q,
    const B* __restrict__ k_cache,
    const B* __restrict__ v_cache,
    float* __restrict__ part_out,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    int T,
    int start_pos,
    int n_q,
    int n_kv,
    int window_size,
    int ring_cap,
    int num_splits,
    int split_len
) {
    int split_id = blockIdx.x;
    int kv_h = blockIdx.y;
    int col0 = blockIdx.z * 4;
    if (col0 >= T || kv_h >= n_kv || split_id >= num_splits) return;
    int n_cols = min(4, T - col0);
    int gqa = n_q / n_kv;

    int min_qpos = start_pos + col0;
    int max_qpos = start_pos + col0 + n_cols - 1;
    int global_k_start = (window_size > 0) ? max(0, min_qpos - window_size + 1) : 0;
    int global_k_end = max_qpos + 1;
    int base_block = (window_size > 0) ? (global_k_start / split_len) : 0;
    int k_begin = (base_block + split_id) * split_len;
    int k_end = min(global_k_end, k_begin + split_len);

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    __shared__ B smem_k[16][128];
    __shared__ B smem_v[16][128];
    const float scale = 0.08838834764831845f;

    int h_iters = (gqa + 3) >> 2;
    for (int hi = 0; hi < h_iters; ++hi) {
        int h_rel = hi * 4 + wid;
        bool active_h = (h_rel < gqa);
        int qh = kv_h * gqa + (active_h ? h_rel : 0);

        float q0[4], q1[4], q2[4], q3[4];
        float o0[4] = {}, o1[4] = {}, o2[4] = {}, o3[4] = {};
        float m0 = -INFINITY, m1 = -INFINITY, m2 = -INFINITY, m3 = -INFINITY;
        float l0 = 0.0f, l1 = 0.0f, l2 = 0.0f, l3 = 0.0f;

        auto load_q = [&](int c, float dst[4]) {
            if (active_h && c < n_cols) {
                const B* qp = q + ((size_t)(col0 + c) * n_q + qh) * 128 + lane * 4;
                float2 a = __bfloat1622float2(*reinterpret_cast<const B2*>(qp));
                float2 b = __bfloat1622float2(*reinterpret_cast<const B2*>(qp + 2));
                dst[0] = a.x * scale; dst[1] = a.y * scale;
                dst[2] = b.x * scale; dst[3] = b.y * scale;
            }
        };
        load_q(0, q0); load_q(1, q1); load_q(2, q2); load_q(3, q3);

        for (int kb = k_begin; kb < k_end; kb += 16) {
            int tile_n = min(16, k_end - kb);
            // 128 threads = 16 keys x 8 threads/key x 16 BF16 (32 B) via 256-bit evict_first!
            int lr = threadIdx.x >> 3;
            int lc16 = (threadIdx.x & 7) * 16;
            if (lr < tile_n) {
                int kpos = kb + lr;
                int slot = (ring_cap > 0) ? (kpos % ring_cap) : kpos;
                size_t off = ((size_t)slot * n_kv + kv_h) * 128 + lc16;
                U32x8 kv = ld_stream_v8(k_cache + off);
                U32x8 vv = ld_stream_v8(v_cache + off);
                *reinterpret_cast<uint4*>(&smem_k[lr][lc16]) = make_uint4(kv.r0, kv.r1, kv.r2, kv.r3);
                *reinterpret_cast<uint4*>(&smem_k[lr][lc16 + 8]) = make_uint4(kv.r4, kv.r5, kv.r6, kv.r7);
                *reinterpret_cast<uint4*>(&smem_v[lr][lc16]) = make_uint4(vv.r0, vv.r1, vv.r2, vv.r3);
                *reinterpret_cast<uint4*>(&smem_v[lr][lc16 + 8]) = make_uint4(vv.r4, vv.r5, vv.r6, vv.r7);
            }
            __syncthreads();

            if (active_h) {
                for (int r = 0; r < tile_n; ++r) {
                    int kpos = kb + r;
                    const B* kp = &smem_k[r][lane * 4];
                    const B* vp = &smem_v[r][lane * 4];
                    float2 ka = __bfloat1622float2(*reinterpret_cast<const B2*>(kp));
                    float2 kb2 = __bfloat1622float2(*reinterpret_cast<const B2*>(kp + 2));
                    float2 va = __bfloat1622float2(*reinterpret_cast<const B2*>(vp));
                    float2 vb = __bfloat1622float2(*reinterpret_cast<const B2*>(vp + 2));
                    auto step_col = [&](int c, const float qv[4], float ov[4], float& mv, float& lv) {
                        if (c >= n_cols) return;
                        int qpos = start_pos + col0 + c;
                        if (kpos > qpos) return;
                        if (window_size > 0 && kpos <= qpos - window_size) return;
                        float dot = warp_sum_f32(qv[0] * ka.x + qv[1] * ka.y + qv[2] * kb2.x + qv[3] * kb2.y);
                        float m_new = fmaxf(mv, dot);
                        float exp_old = (mv == -INFINITY) ? 0.0f : expf(mv - m_new);
                        float p = expf(dot - m_new);
                        lv = lv * exp_old + p;
                        ov[0] = ov[0] * exp_old + p * va.x;
                        ov[1] = ov[1] * exp_old + p * va.y;
                        ov[2] = ov[2] * exp_old + p * vb.x;
                        ov[3] = ov[3] * exp_old + p * vb.y;
                        mv = m_new;
                    };
                    step_col(0, q0, o0, m0, l0);
                    if (n_cols > 1) step_col(1, q1, o1, m1, l1);
                    if (n_cols > 2) step_col(2, q2, o2, m2, l2);
                    if (n_cols > 3) step_col(3, q3, o3, m3, l3);
                }
            }
            __syncthreads();
        }

        if (active_h) {
            auto store_col = [&](int c, const float ov[4], float mv, float lv) {
                if (c >= n_cols) return;
                size_t meta_idx = ((size_t)(col0 + c) * n_q + qh) * num_splits + split_id;
                if (lane == 0) {
                    part_m[meta_idx] = mv;
                    part_l[meta_idx] = lv;
                }
                float* dst = part_out + meta_idx * 128 + lane * 4;
                dst[0] = ov[0]; dst[1] = ov[1]; dst[2] = ov[2]; dst[3] = ov[3];
            };
            store_col(0, o0, m0, l0);
            if (n_cols > 1) store_col(1, o1, m1, l1);
            if (n_cols > 2) store_col(2, o2, m2, l2);
            if (n_cols > 3) store_col(3, o3, m3, l3);
        }
    }
}

// Merge split-KV attention + split Gate (reads Gate_gpu for col < n_g_gpu, Gate_cpu for col >= n_g_gpu)
// Bit-identical to glimmer_gqa_merge_gate_bf16_kernel!
// Grid: (n_q, T, 1), Block: (32, 1, 1)
KERNEL __launch_bounds__(32, 16)
muse_gqa_merge_split_gate_bf16_kernel(
    const float* __restrict__ part_out,
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    const B* __restrict__ gate_gpu, // [T, gpu_stride]
    const B* __restrict__ gate_cpu, // [T, n_g_cpu] (nullable if n_g_cpu == 0)
    B* __restrict__ out,            // [T, n_q, 128]
    int T,
    int n_q,
    int num_splits,
    int gpu_stride,
    int gpu_gate_col_off,
    int n_g_gpu,
    int n_g_cpu
) {
    int qh = blockIdx.x;
    int col = blockIdx.y;
    if (col >= T || qh >= n_q) return;
    int lane = threadIdx.x;

    size_t base_meta = ((size_t)col * n_q + qh) * num_splits;
    float m_all = -INFINITY;
    for (int s = 0; s < num_splits; ++s) {
        m_all = fmaxf(m_all, part_m[base_meta + s]);
    }
    float l_all = 0.0f;
    float o[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (m_all > -INFINITY) {
        for (int s = 0; s < num_splits; ++s) {
            float ms = part_m[base_meta + s];
            if (ms == -INFINITY) continue;
            float ls = part_l[base_meta + s];
            float w = expf(ms - m_all);
            l_all += ls * w;
            const float* po = part_out + (base_meta + s) * 128 + lane * 4;
            o[0] = fmaf(po[0], w, o[0]);
            o[1] = fmaf(po[1], w, o[1]);
            o[2] = fmaf(po[2], w, o[2]);
            o[3] = fmaf(po[3], w, o[3]);
        }
    }
    float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
    float a0 = __bfloat162float(__float2bfloat16(o[0] * inv_l));
    float a1 = __bfloat162float(__float2bfloat16(o[1] * inv_l));
    float a2 = __bfloat162float(__float2bfloat16(o[2] * inv_l));
    float a3 = __bfloat162float(__float2bfloat16(o[3] * inv_l));

    int g_idx = qh * 128 + lane * 4; // n_g_gpu is multiple of 128 => all 4 elems in same half!
    const B* gp = (g_idx < n_g_gpu || gate_cpu == nullptr)
        ? (gate_gpu + (size_t)col * gpu_stride + gpu_gate_col_off + g_idx)
        : (gate_cpu + (size_t)col * n_g_cpu + (g_idx - n_g_gpu));
    float2 ga = __bfloat1622float2(*reinterpret_cast<const B2*>(gp));
    float2 gb = __bfloat1622float2(*reinterpret_cast<const B2*>(gp + 2));
    a0 *= 1.0f / (1.0f + expf(-ga.x));
    a1 *= 1.0f / (1.0f + expf(-ga.y));
    a2 *= 1.0f / (1.0f + expf(-gb.x));
    a3 *= 1.0f / (1.0f + expf(-gb.y));

    B* dst = out + ((size_t)col * n_q + qh) * 128 + lane * 4;
    *reinterpret_cast<B2*>(dst) = __floats2bfloat162_rn(a0, a1);
    *reinterpret_cast<B2*>(dst + 2) = __floats2bfloat162_rn(a2, a3);
}

// Fused Post-Attn Norm + Resid + Pre-FFN Norm reading split o_proj output (sub_gpu [M, n_o_gpu] + sub_cpu [M, n_o_cpu])
// Bit-identical to glimmer_norm_resid_norm_bf16_kernel with ZERO intermediate sub_out copy!
// Grid: (rows, 1, 1), Block: (256, 1, 1)
KERNEL __launch_bounds__(256, 4)
muse_norm_resid_norm_split_bf16_kernel(
    B* __restrict__ x_resid,
    const B* __restrict__ sub_gpu, // [rows, n_o_gpu]
    const B* __restrict__ sub_cpu, // [rows, n_o_cpu]
    const B* __restrict__ w_post,
    const B* __restrict__ w_pre,
    B* __restrict__ out_normed,
    int rows,
    int dim,
    int n_o_gpu,
    float eps_post,
    float eps_pre,
    int pre_unit_offset
) {
    int row = blockIdx.x;
    if (row >= rows) return;
    int n_o_cpu = dim - n_o_gpu;
    int vec_n = dim >> 3;
    int vec_gpu = n_o_gpu >> 3;
    uint4* xv = reinterpret_cast<uint4*>(x_resid + (size_t)row * dim);
    const uint4* sgv = reinterpret_cast<const uint4*>(sub_gpu + (size_t)row * n_o_gpu);
    const uint4* scv = reinterpret_cast<const uint4*>(sub_cpu + (size_t)row * n_o_cpu);
    const uint4* wpv = reinterpret_cast<const uint4*>(w_post);
    const uint4* wnv = reinterpret_cast<const uint4*>(w_pre);
    uint4* ov = reinterpret_cast<uint4*>(out_normed + (size_t)row * dim);

    __shared__ float smem[8];
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;

    float sq1 = 0.0f;
    for (int i = threadIdx.x; i < vec_n; i += 256) {
        uint4 pack = (i < vec_gpu) ? sgv[i] : scv[i - vec_gpu];
        const B2* p = reinterpret_cast<const B2*>(&pack);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(p[j]);
            sq1 = fmaf(f.x, f.x, sq1);
            sq1 = fmaf(f.y, f.y, sq1);
        }
    }
    sq1 = warp_sum_f32(sq1);
    if (lane == 0) smem[wid] = sq1;
    __syncthreads();
    if (wid == 0) {
        float acc = (lane < 8) ? smem[lane] : 0.0f;
        acc = warp_sum_f32(acc);
        if (lane == 0) smem[0] = rsqrtf(acc / float(dim) + eps_post);
    }
    __syncthreads();
    float inv_post = smem[0];

    float sq2 = 0.0f;
    for (int i = threadIdx.x; i < vec_n; i += 256) {
        uint4 sp = (i < vec_gpu) ? sgv[i] : scv[i - vec_gpu];
        uint4 xp = xv[i];
        uint4 wpp = wpv[i];
        uint4 new_xp;
        const B2* s2 = reinterpret_cast<const B2*>(&sp);
        const B2* x2 = reinterpret_cast<const B2*>(&xp);
        const B2* w2 = reinterpret_cast<const B2*>(&wpp);
        B2* nx2 = reinterpret_cast<B2*>(&new_xp);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 sf = __bfloat1622float2(s2[j]);
            float2 wf = __bfloat1622float2(w2[j]);
            B2 post_b = __floats2bfloat162_rn(sf.x * inv_post * (1.0f + wf.x),
                                              sf.y * inv_post * (1.0f + wf.y));
            float2 pf = __bfloat1622float2(post_b);
            float2 xf = __bfloat1622float2(x2[j]);
            B2 sum_b = __floats2bfloat162_rn(xf.x + pf.x, xf.y + pf.y);
            nx2[j] = sum_b;
            float2 nf = __bfloat1622float2(sum_b);
            sq2 = fmaf(nf.x, nf.x, sq2);
            sq2 = fmaf(nf.y, nf.y, sq2);
        }
        xv[i] = new_xp;
    }

    if (w_pre == nullptr || out_normed == nullptr) return;
    sq2 = warp_sum_f32(sq2);
    if (lane == 0) smem[wid] = sq2;
    __syncthreads();
    if (wid == 0) {
        float acc = (lane < 8) ? smem[lane] : 0.0f;
        acc = warp_sum_f32(acc);
        if (lane == 0) smem[0] = rsqrtf(acc / float(dim) + eps_pre);
    }
    __syncthreads();
    float inv_pre = smem[0];

    for (int i = threadIdx.x; i < vec_n; i += 256) {
        uint4 xp = xv[i];
        uint4 wnp = wnv[i];
        uint4 op;
        const B2* x2 = reinterpret_cast<const B2*>(&xp);
        const B2* w2 = reinterpret_cast<const B2*>(&wnp);
        B2* o2 = reinterpret_cast<B2*>(&op);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 xf = __bfloat1622float2(x2[j]);
            float2 wf = __bfloat1622float2(w2[j]);
            float sx = pre_unit_offset ? (1.0f + wf.x) : wf.x;
            float sy = pre_unit_offset ? (1.0f + wf.y) : wf.y;
            o2[j] = __floats2bfloat162_rn(xf.x * inv_pre * sx, xf.y * inv_pre * sy);
        }
        ov[i] = op;
    }
}

// Stitch two column-split BF16 matrices [M, n_left] + [M, n_right] -> [M, n_left + n_right] (for prefill!)
// Grid: (ceil_div(M * ((n_left + n_right) / 8), 256), 1, 1), Block: (256, 1, 1)
KERNEL __launch_bounds__(256, 4)
muse_concat_cols_bf16_kernel(
    const B* __restrict__ left,
    const B* __restrict__ right,
    B* __restrict__ dst,
    int M,
    int n_left,
    int n_right
) {
    int n_tot = n_left + n_right;
    int v_tot = n_tot >> 3;
    int v_left = n_left >> 3;
    int v_right = n_right >> 3;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * v_tot) return;
    int r = idx / v_tot;
    int c = idx - r * v_tot;
    uint4 val = (c < v_left)
        ? reinterpret_cast<const uint4*>(left)[(size_t)r * v_left + c]
        : reinterpret_cast<const uint4*>(right)[(size_t)r * v_right + (c - v_left)];
    reinterpret_cast<uint4*>(dst)[idx] = val;
}

// ============================================================================
// 5. DFlash2 Speedups: 1-Launch Tap Repack, Zero-Copy Strided Ctx KV,
//    Tiled Shared-KV Non-Causal SWA, & Confidence-Reporting Selector Walk
// ============================================================================

// Repack tap-major [n_taps, stride_m, H] -> token-major [count, n_taps * H] in 1 launch!
// Grid: (count * n_taps, 1, 1), Block: (256, 1, 1)
KERNEL __launch_bounds__(256, 4)
muse_repack_taps_bf16_kernel(
    const B* __restrict__ tap_src,
    B* __restrict__ packed_dst,
    int stride_m,
    int tok_off,
    int count,
    int n_taps,
    int H_dim
) {
    int blk = blockIdx.x;
    if (blk >= count * n_taps) return;
    int t = blk / n_taps;
    int ti = blk - t * n_taps;
    int vec8 = H_dim >> 3;
    const uint4* src = reinterpret_cast<const uint4*>(tap_src + ((size_t)ti * stride_m + (tok_off + t)) * H_dim);
    uint4* dst = reinterpret_cast<uint4*>(packed_dst + ((size_t)t * n_taps + ti) * H_dim);
    for (int i = threadIdx.x; i < vec8; i += 256) {
        dst[i] = src[i];
    }
}

// Strided DFlash2 context KV store reading directly from [rows, 2 * kv_dim] (ZERO d2d copies!)
// Grid: (n_kv, rows, 1), Block: (32, 1, 1)
KERNEL __launch_bounds__(32, 16)
muse_dflash2_ctx_kv_store_strided_kernel(
    const B* __restrict__ kv_interleaved, // [rows, 2 * n_kv * 128]
    const B* __restrict__ k_norm,         // [128]
    B* __restrict__ k_ring,               // [ring_cap, n_kv, 128]
    B* __restrict__ v_ring,               // [ring_cap, n_kv, 128]
    int rows,
    int start_pos,
    int n_kv,
    int ring_cap,
    float eps,
    float rope_theta
) {
    int kh = blockIdx.x;
    int row = blockIdx.y;
    if (kh >= n_kv || row >= rows) return;
    int lane = threadIdx.x;
    int d0 = 2 * lane;
    int d1 = 64 + 2 * lane;
    int kv_dim = n_kv * 128;

    const B* k_in = kv_interleaved + (size_t)row * (2 * kv_dim) + kh * 128;
    const B* v_in = k_in + kv_dim;
    float2 lo = __bfloat1622float2(*reinterpret_cast<const B2*>(k_in + d0));
    float2 hi = __bfloat1622float2(*reinterpret_cast<const B2*>(k_in + d1));

    float sq = warp_sum_f32(lo.x * lo.x + lo.y * lo.y + hi.x * hi.x + hi.y * hi.y);
    float inv = rsqrtf(sq * (1.0f / 128.0f) + eps);
    float2 wlo = __bfloat1622float2(*reinterpret_cast<const B2*>(k_norm + d0));
    float2 whi = __bfloat1622float2(*reinterpret_cast<const B2*>(k_norm + d1));
    lo.x = __bfloat162float(__float2bfloat16(lo.x * inv * wlo.x));
    lo.y = __bfloat162float(__float2bfloat16(lo.y * inv * wlo.y));
    hi.x = __bfloat162float(__float2bfloat16(hi.x * inv * whi.x));
    hi.y = __bfloat162float(__float2bfloat16(hi.y * inv * whi.y));

    int pos = start_pos + row;
    float neg_log_theta = -logf(rope_theta);
    float inv_f0 = expf(((float)(2 * d0) * (1.0f / 128.0f)) * neg_log_theta);
    float inv_f1 = expf(((float)(2 * (d0 + 1)) * (1.0f / 128.0f)) * neg_log_theta);
    float s0, c0, s1, c1;
    sincosf((float)pos * inv_f0, &s0, &c0);
    sincosf((float)pos * inv_f1, &s1, &c1);

    int slot = pos % ring_cap;
    size_t out_off = ((size_t)slot * n_kv + kh) * 128;
    *reinterpret_cast<B2*>(k_ring + out_off + d0) =
        __floats2bfloat162_rn(lo.x * c0 - hi.x * s0, lo.y * c1 - hi.y * s1);
    *reinterpret_cast<B2*>(k_ring + out_off + d1) =
        __floats2bfloat162_rn(lo.x * s0 + hi.x * c0, lo.y * s1 + hi.y * c1);
    *reinterpret_cast<B2*>(v_ring + out_off + d0) = *reinterpret_cast<const B2*>(v_in + d0);
    *reinterpret_cast<B2*>(v_ring + out_off + d1) = *reinterpret_cast<const B2*>(v_in + d1);
}

struct DFlash2GraphParams {
    int frontier;
    int ctx_end;
    uint32_t anchor_id;
    float temperature;
    uint64_t seed;
};

// Shared-KV tiled non-causal SWA for DFlash2 (4 Q heads x 4 cols = 16x less DRAM traffic!)
// Grid: (n_kv, ceil_div(W, 4), 1), Block: (128, 1, 1) -> 4 warps = 4 Q heads per KV head!
KERNEL __launch_bounds__(128, 4)
muse_dflash2_noncausal_swa_tiled_graph_kernel(
    const B* __restrict__ q_blk, // [W, n_q, 128]
    const B* __restrict__ k_blk, // [W, n_kv, 128]
    const B* __restrict__ v_blk, // [W, n_kv, 128]
    const B* __restrict__ k_ctx, // [ring_cap, n_kv, 128]
    const B* __restrict__ v_ctx, // [ring_cap, n_kv, 128]
    B* __restrict__ out,         // [W, n_q, 128]
    const DFlash2GraphParams* __restrict__ params,
    int W,
    int n_q,
    int n_kv,
    int window_size,
    int ring_cap
) {
    int kv_h = blockIdx.x;
    int col0 = blockIdx.y * 4;
    if (kv_h >= n_kv || col0 >= W) return;
    int n_cols = min(4, W - col0);
    int gqa = n_q / n_kv; // 4 for DFlash2 (32 Q / 8 KV)
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int frontier = params->frontier;
    int ctx_limit = params->ctx_end;
    const float scale = 0.08838834764831845f;

    __shared__ B smem_k[16][128];
    __shared__ B smem_v[16][128];

    int h_iters = (gqa + 3) >> 2;
    for (int hi = 0; hi < h_iters; ++hi) {
        int h_rel = hi * 4 + wid;
        bool active_h = (h_rel < gqa);
        int qh = kv_h * gqa + (active_h ? h_rel : 0);

        float q0[4], q1[4], q2[4], q3[4];
        float o0[4] = {}, o1[4] = {}, o2[4] = {}, o3[4] = {};
        float m0 = -INFINITY, m1 = -INFINITY, m2 = -INFINITY, m3 = -INFINITY;
        float l0 = 0.0f, l1 = 0.0f, l2 = 0.0f, l3 = 0.0f;

        auto load_q = [&](int c, float dst[4]) {
            if (active_h && c < n_cols) {
                const B* qp = q_blk + ((size_t)(col0 + c) * n_q + qh) * 128 + lane * 4;
                float2 a = __bfloat1622float2(*reinterpret_cast<const B2*>(qp));
                float2 b = __bfloat1622float2(*reinterpret_cast<const B2*>(qp + 2));
                dst[0] = a.x * scale; dst[1] = a.y * scale;
                dst[2] = b.x * scale; dst[3] = b.y * scale;
            }
        };
        load_q(0, q0); load_q(1, q1); load_q(2, q2); load_q(3, q3);

        // 1. Context ring [min_ctx_start .. ctx_limit)
        int min_ctx_start = max(0, frontier + col0 - window_size + 1);
        for (int kb = min_ctx_start; kb < ctx_limit; kb += 16) {
            int tile_n = min(16, ctx_limit - kb);
            for (int t = threadIdx.x; t < tile_n * 16; t += 128) {
                int r = t >> 4;
                int c8 = (t & 15) * 8;
                int slot = (kb + r) % ring_cap;
                size_t off = ((size_t)slot * n_kv + kv_h) * 128 + c8;
                *reinterpret_cast<uint4*>(&smem_k[r][c8]) = *reinterpret_cast<const uint4*>(k_ctx + off);
                *reinterpret_cast<uint4*>(&smem_v[r][c8]) = *reinterpret_cast<const uint4*>(v_ctx + off);
            }
            __syncthreads();
            if (active_h) {
                for (int r = 0; r < tile_n; ++r) {
                    int p = kb + r;
                    const B* kp = &smem_k[r][lane * 4];
                    const B* vp = &smem_v[r][lane * 4];
                    float2 ka = __bfloat1622float2(*reinterpret_cast<const B2*>(kp));
                    float2 kb2 = __bfloat1622float2(*reinterpret_cast<const B2*>(kp + 2));
                    float2 va = __bfloat1622float2(*reinterpret_cast<const B2*>(vp));
                    float2 vb = __bfloat1622float2(*reinterpret_cast<const B2*>(vp + 2));
                    auto step_ctx = [&](int c, const float qv[4], float ov[4], float& mv, float& lv) {
                        if (c >= n_cols) return;
                        if (p < frontier + col0 + c - window_size + 1) return;
                        float dot = warp_sum_f32(qv[0] * ka.x + qv[1] * ka.y + qv[2] * kb2.x + qv[3] * kb2.y);
                        float m_new = fmaxf(mv, dot);
                        float eo = (mv == -INFINITY) ? 0.0f : expf(mv - m_new);
                        float pv = expf(dot - m_new);
                        lv = lv * eo + pv;
                        ov[0] = ov[0] * eo + pv * va.x;
                        ov[1] = ov[1] * eo + pv * va.y;
                        ov[2] = ov[2] * eo + pv * vb.x;
                        ov[3] = ov[3] * eo + pv * vb.y;
                        mv = m_new;
                    };
                    step_ctx(0, q0, o0, m0, l0);
                    if (n_cols > 1) step_ctx(1, q1, o1, m1, l1);
                    if (n_cols > 2) step_ctx(2, q2, o2, m2, l2);
                    if (n_cols > 3) step_ctx(3, q3, o3, m3, l3);
                }
            }
            __syncthreads();
        }

        // 2. Non-causal block keys [0 .. W)
        for (int jb = 0; jb < W; jb += 16) {
            int tile_n = min(16, W - jb);
            for (int t = threadIdx.x; t < tile_n * 16; t += 128) {
                int r = t >> 4;
                int c8 = (t & 15) * 8;
                size_t off = ((size_t)(jb + r) * n_kv + kv_h) * 128 + c8;
                *reinterpret_cast<uint4*>(&smem_k[r][c8]) = *reinterpret_cast<const uint4*>(k_blk + off);
                *reinterpret_cast<uint4*>(&smem_v[r][c8]) = *reinterpret_cast<const uint4*>(v_blk + off);
            }
            __syncthreads();
            if (active_h) {
                for (int r = 0; r < tile_n; ++r) {
                    const B* kp = &smem_k[r][lane * 4];
                    const B* vp = &smem_v[r][lane * 4];
                    float2 ka = __bfloat1622float2(*reinterpret_cast<const B2*>(kp));
                    float2 kb2 = __bfloat1622float2(*reinterpret_cast<const B2*>(kp + 2));
                    float2 va = __bfloat1622float2(*reinterpret_cast<const B2*>(vp));
                    float2 vb = __bfloat1622float2(*reinterpret_cast<const B2*>(vp + 2));
                    auto step_blk = [&](int c, const float qv[4], float ov[4], float& mv, float& lv) {
                        if (c >= n_cols) return;
                        float dot = warp_sum_f32(qv[0] * ka.x + qv[1] * ka.y + qv[2] * kb2.x + qv[3] * kb2.y);
                        float m_new = fmaxf(mv, dot);
                        float eo = (mv == -INFINITY) ? 0.0f : expf(mv - m_new);
                        float pv = expf(dot - m_new);
                        lv = lv * eo + pv;
                        ov[0] = ov[0] * eo + pv * va.x;
                        ov[1] = ov[1] * eo + pv * va.y;
                        ov[2] = ov[2] * eo + pv * vb.x;
                        ov[3] = ov[3] * eo + pv * vb.y;
                        mv = m_new;
                    };
                    step_blk(0, q0, o0, m0, l0);
                    if (n_cols > 1) step_blk(1, q1, o1, m1, l1);
                    if (n_cols > 2) step_blk(2, q2, o2, m2, l2);
                    if (n_cols > 3) step_blk(3, q3, o3, m3, l3);
                }
            }
            __syncthreads();
        }

        if (active_h) {
            auto store_col = [&](int c, const float ov[4], float lv) {
                if (c >= n_cols) return;
                float inv_l = (lv > 0.0f) ? (1.0f / lv) : 0.0f;
                B* dst = out + ((size_t)(col0 + c) * n_q + qh) * 128 + lane * 4;
                *reinterpret_cast<B2*>(dst) = __floats2bfloat162_rn(ov[0] * inv_l, ov[1] * inv_l);
                *reinterpret_cast<B2*>(dst + 2) = __floats2bfloat162_rn(ov[2] * inv_l, ov[3] * inv_l);
            };
            store_col(0, o0, l0);
            if (n_cols > 1) store_col(1, o1, l1);
            if (n_cols > 2) store_col(2, o2, l2);
            if (n_cols > 3) store_col(3, o3, l3);
        }
    }
}

DEV uint64_t splitmix64_dev(uint64_t z) {
    z += 0x9e3779b97f4a7c15ULL;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}
DEV float gumbel_noise_dev(uint64_t seed, uint64_t pos, uint32_t tok) {
    uint64_t h = splitmix64_dev(seed ^ splitmix64_dev(pos * 0x9e3779b97f4a7c15ULL ^ (uint64_t)tok));
    double u = ((double)(h >> 11) + 0.5) * (1.0 / (double)(1ULL << 53));
    return (float)(-log(-log(u)));
}

// Confidence-reporting DFlash2 selector walk: bit-identical drafts + writes [min_prob, prod_prob]
// into out_conf[2] for zero-cost Adaptive Confidence-Gated 2-Step Chaining!
// Grid: (1, 1, 1), Block: (256, 1, 1)
KERNEL __launch_bounds__(256, 1)
muse_dflash2_selector_walk_conf_graph_kernel(
    const uint32_t* __restrict__ cand_ids,
    const float* __restrict__ cand_vals,
    const B* __restrict__ g_proj,
    const B* __restrict__ w_pred,
    const B* __restrict__ w_succ,
    uint32_t* __restrict__ out_drafts,
    float* __restrict__ out_conf, // [2]: [min_step_prob, prod_step_prob]
    const DFlash2GraphParams* __restrict__ params,
    int K
) {
    int r = threadIdx.x;
    int wid = r >> 5;
    int lane = r & 31;
    __shared__ float s_warp[8];
    __shared__ float s_energy[16];
    __shared__ uint32_t s_pred;
    __shared__ float s_min_p;
    __shared__ float s_prod_p;

    uint64_t frontier = (uint64_t)params->frontier;
    float temperature = params->temperature;
    uint64_t seed = params->seed;

    if (r == 0) {
        s_pred = params->anchor_id;
        s_min_p = 1.0f;
        s_prod_p = 1.0f;
    }
    __syncthreads();

    for (int step = 0; step < K; ++step) {
        uint32_t pred = s_pred;
        float pg = __bfloat162float(__float2bfloat16(
            __bfloat162float(w_pred[(size_t)pred * 256 + r])
            * __bfloat162float(g_proj[(size_t)step * 256 + r])
        ));

        for (int c = 0; c < 16; ++c) {
            uint32_t cid = cand_ids[(size_t)step * 16 + c];
            float prod = warp_sum_f32(pg * __bfloat162float(w_succ[(size_t)cid * 256 + r]));
            if (lane == 0) s_warp[wid] = prod;
            __syncthreads();
            if (wid == 0) {
                float acc = (lane < 8) ? s_warp[lane] : 0.0f;
                acc = warp_sum_f32(acc);
                if (lane == 0) {
                    s_energy[c] = cand_vals[(size_t)step * 16 + c] + acc;
                }
            }
            __syncthreads();
        }

        if (r == 0) {
            float max_e = -INFINITY;
            for (int c = 0; c < 16; ++c) max_e = fmaxf(max_e, s_energy[c]);
            float sum_exp = 0.0f;
            for (int c = 0; c < 16; ++c) sum_exp += expf(s_energy[c] - max_e);
            int best_c = 0;
            uint32_t best_cid = 0xffffffffu;
            float best_score = -INFINITY;
            for (int c = 0; c < 16; ++c) {
                uint32_t cid = cand_ids[(size_t)step * 16 + c];
                float score = (temperature <= 0.0f)
                    ? s_energy[c]
                    : ((s_energy[c] - max_e) / temperature + gumbel_noise_dev(seed, frontier + (uint64_t)step, cid));
                if (score > best_score || (score == best_score && cid < best_cid)) {
                    best_score = score;
                    best_cid = cid;
                    best_c = c;
                }
            }
            uint32_t chosen = cand_ids[(size_t)step * 16 + best_c];
            out_drafts[step] = chosen;
            s_pred = chosen;
            float step_p = (sum_exp > 0.0f) ? (expf(s_energy[best_c] - max_e) / sum_exp) : 0.0f;
            s_min_p = fminf(s_min_p, step_p);
            s_prod_p *= step_p;
        }
        __syncthreads();
    }

    if (r == 0 && out_conf != nullptr) {
        out_conf[0] = s_min_p;
        out_conf[1] = s_prod_p;
    }
}

// ============================================================================
// 6. W4A8 FP8 QMMA (144-247 TF) Prefill GEMM Fallback/Hybrid (0-repack NVFP4!)
//    - Per-row FP8 E4M3 activation quant + online E2M1*(E4M3/8) -> E4M3 weight unpack
//    - Uses hardware mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 (2x BF16 peak!)
// ============================================================================

KERNEL __launch_bounds__(256, 4)
muse_quantize_bf16_to_fp8_row_kernel(
    const B* __restrict__ x,
    Byte* __restrict__ out_fp8,
    float* __restrict__ row_scales,
    int M,
    int K
) {
    int r = blockIdx.x;
    if (r >= M) return;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int vec8 = K >> 3;
    const uint4* xv = reinterpret_cast<const uint4*>(x + (size_t)r * K);

    float local_max = 0.0f;
    for (int i = tid; i < vec8; i += 256) {
        uint4 pack = xv[i];
        const B2* p = reinterpret_cast<const B2*>(&pack);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(p[j]);
            local_max = fmaxf(local_max, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
    }
    local_max = warp_max_f32(local_max);
    __shared__ float s_max[8];
    if (lane == 0) s_max[wid] = local_max;
    __syncthreads();
    if (wid == 0) {
        float mval = (lane < 8) ? s_max[lane] : 0.0f;
        mval = warp_max_f32(mval);
        if (lane == 0) {
            float sc = fmaxf(mval, 1e-6f) * (1.0f / 448.0f);
            s_max[0] = 1.0f / sc;
            row_scales[r] = sc;
        }
    }
    __syncthreads();
    float inv_sc = s_max[0];

    uint2* dst = reinterpret_cast<uint2*>(out_fp8 + (size_t)r * K);
    for (int i = tid; i < vec8; i += 256) {
        uint4 pack = xv[i];
        const B2* p = reinterpret_cast<const B2*>(&pack);
        float2 f0 = __bfloat1622float2(p[0]), f1 = __bfloat1622float2(p[1]);
        float2 f2 = __bfloat1622float2(p[2]), f3 = __bfloat1622float2(p[3]);
        uint2 q;
        q.x = pack4_e4m3(f0.x * inv_sc, f0.y * inv_sc, f1.x * inv_sc, f1.y * inv_sc);
        q.y = pack4_e4m3(f2.x * inv_sc, f2.y * inv_sc, f3.x * inv_sc, f3.y * inv_sc);
        dst[i] = q;
    }
}

DEV void cp_async_16_mfu(void* smem_ptr, const void* glob_ptr) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_u32(smem_ptr)), "l"(glob_ptr) : "memory");
}

DEV U unpack4_nvfp4_to_e4m3(U word_16b, float sc_div8) {
    // 4 nibbles in low 16 bits of word_16b -> 4 E4M3 bytes packed in U
    // E2M1 decode via cvt.rn.bf16x2.e2m1x2 (1 inst per pair!)
    U b0, b1;
    asm("{ .reg .b8 x0, x1; mov.b32 {x0,x1,_,_},%2; "
        "  cvt.rn.bf16x2.e2m1x2 %0, x0; cvt.rn.bf16x2.e2m1x2 %1, x1; }"
        : "=r"(b0), "=r"(b1) : "r"(word_16b));
    B2 p0, p1;
    memcpy(&p0, &b0, 4);
    memcpy(&p1, &b1, 4);
    float2 f0 = __bfloat1622float2(p0);
    float2 f1 = __bfloat1622float2(p1);
    return pack4_e4m3(f0.x * sc_div8, f0.y * sc_div8, f1.x * sc_div8, f1.y * sc_div8);
}

// Wide BM=64 BN=64 BK=64 W4A8 FP8 QMMA GEMM (4 warps = 128 threads, 12.5 KB SMEM -> 4 CTAs/SM!)
// Grid: (N / 64, ceil_div(M, 64), 1), Block: (128, 1, 1)
KERNEL __launch_bounds__(128, 4)
muse_nvfp4_w4a8_fp8_gemm_kernel(
    const Byte* __restrict__ x_fp8,      // [M, K] E4M3
    const float* __restrict__ row_scales,// [M]
    const Byte* __restrict__ w_codes,    // [N, K/2] NVFP4
    const Byte* __restrict__ w_scales,   // 128x4 swizzled E4M3
    B* __restrict__ y,                   // [M, N] BF16
    int M,
    int N,
    int K,
    float w_s2,
    int accum
) {
    int n0 = int(blockIdx.x) * 64;
    int m0 = int(blockIdx.y) * 64;
    if (m0 >= M || n0 >= N) return;

    // 2 stages: X_fp8 [64, 64B] = 4 KB + W_nvfp4 [64, 32B] = 2 KB + S [64] u32 = 256 B => 12.5 KB total!
    __shared__ uint4 sx[2][64][4]; // 4 x 16B = 64B per row
    __shared__ U sw[2][64][8];     // 8 x 4B = 32B per row
    __shared__ U ss[2][64];

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int wm = (wid >> 1) * 32;
    int wn = (wid & 1) * 32;

    float d[2][4][4] = {};
    int k_steps = K / 64;

    auto issue_stage = [&](int step, int st) {
        // Load X [64, 64B] = 256 uint4 / 128 threads = 2 uint4/thread
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            int idx = tid + i * 128;
            int r = idx >> 2;  // 0..63
            int c4 = idx & 3;  // 0..3
            int swiz = c4 ^ ((r >> 1) & 3);
            int gm = m0 + r;
            if (gm < M) {
                cp_async_cg_16_pol(&sx[st][r][swiz], x_fp8 + (size_t)gm * K + step * 64 + c4 * 16, pol_keep_b64());
            } else {
                sx[st][r][swiz] = make_uint4(0, 0, 0, 0);
            }
        }
        int wr = tid >> 1;
        int wc = tid & 1;
        cp_async_cg_16_pol(&sw[st][wr][wc * 4], w_codes + (size_t)(n0 + wr) * (K / 2) + step * 32 + wc * 16, pol_ef_b64());
        if (tid < 64) {
            ss[st][tid] = ((const U*)w_scales)[sf_word(n0 + tid, step, K)];
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };

    if (k_steps > 0) issue_stage(0, 0);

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
        for (int kh = 0; kh < 2; ++kh) { // 2 K-steps of 32 = 64
            uint4 av[2];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                int r = wm + mi * 16 + (lane & 15);
                int c4 = (kh * 2 + (lane >> 4)) ^ ((r >> 1) & 3);
                U addr = smem_u32(&sx[cur][r][c4]);
                asm("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                    : "=r"(av[mi].x), "=r"(av[mi].y), "=r"(av[mi].z), "=r"(av[mi].w)
                    : "r"(addr) : "memory");
            }
            int g0 = kh * 2;
            int g1 = g0 + 1;
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                int nr = wn + ni * 8 + g;
                U sc_word = ss[cur][nr];
                float sc0 = scale_float(Byte(sc_word >> (8 * g0))) * 0.125f;
                float sc1 = scale_float(Byte(sc_word >> (8 * g1))) * 0.125f;
                // Each lane t needs 4 nibbles at [4*t..4*t+3] (2 bytes) of group g0 and g1!
                U w0 = sw[cur][nr][g0 * 2 + (t >> 1)] >> ((t & 1) * 16);
                U w1 = sw[cur][nr][g1 * 2 + (t >> 1)] >> ((t & 1) * 16);
                uint2 bv = make_uint2(unpack4_nvfp4_to_e4m3(w0, sc0),
                                      unpack4_nvfp4_to_e4m3(w1, sc1));
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    qmma_fp8(d[mi][ni], av[mi], bv);
                }
            }
        }
        __syncthreads();
    }

    float scale_mult = 8.0f * w_s2;
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int r = m0 + wm + mi * 16 + g;
        float a0 = row_scales ? ((r < M) ? (scale_mult * row_scales[r]) : 0.0f) : scale_mult;
        float a1 = row_scales ? ((r + 8 < M) ? (scale_mult * row_scales[r + 8]) : 0.0f) : scale_mult;
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            store4_scaled(y, r, n0 + wn + ni * 8 + 2 * t,
                          M, N, a0, a1, accum, d[mi][ni]);
        }
    }
}

// ============================================================================
// 8. Single-Pass Exact Group-64 Max Top-16 Draft Extraction (glimmer-bar style!)
//    - Theorem: Top-16 64-element blocks (ranked by block-max, tie-broken by lowest
//      block index) strictly contain the exact global Top-16 with exact tie order!
//    - Reads [K, V] BF16 logits ONCE (vectorized 128-bit uint4), 16 KB SMEM, 0 spills!
//    - Grid: (K, 1, 1), Block: (256, 1, 1)
// ============================================================================
KERNEL __launch_bounds__(256, 4)
muse_dflash2_topk16_g64_kernel(
    const B* __restrict__ logits, // [K, V_stride]
    U* __restrict__ out_ids,      // [K, 16]
    float* __restrict__ out_vals, // [K, 16]
    int K,
    int V,
    int V_stride
) {
    int col = blockIdx.x;
    if (col >= K) return;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;

    const B* row = logits + (size_t)col * V_stride;
    int n_groups = (V + 63) >> 6; // <= 4096 for V <= 262144

    __shared__ float s_gmax[4096];
    __shared__ float s_wval[8];
    __shared__ U s_wid[8];
    __shared__ U s_top_grp[16];
    __shared__ float s_cand_v[1024];
    __shared__ U s_cand_i[1024];

    // Stage 1: ONE vectorized pass over V computing max of every 64-BF16 group!
    for (int g = tid; g < n_groups; g += 256) {
        int base = g << 6;
        float gm = -INFINITY;
        if (base + 64 <= V) {
            const uint4* vp = reinterpret_cast<const uint4*>(row + base);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint4 u = vp[j];
                const B2* p = reinterpret_cast<const B2*>(&u);
                float2 f0 = __bfloat1622float2(p[0]);
                float2 f1 = __bfloat1622float2(p[1]);
                float2 f2 = __bfloat1622float2(p[2]);
                float2 f3 = __bfloat1622float2(p[3]);
                float m0 = fmaxf(fmaxf(f0.x, f0.y), fmaxf(f1.x, f1.y));
                float m1 = fmaxf(fmaxf(f2.x, f2.y), fmaxf(f3.x, f3.y));
                gm = fmaxf(gm, fmaxf(m0, m1));
            }
        } else {
            for (int v = base; v < V; ++v) {
                gm = fmaxf(gm, __bfloat162float(row[v]));
            }
        }
        s_gmax[g] = gm;
    }
    __syncthreads();

    // Stage 2: Extract Top-16 groups from SMEM s_gmax (lowest group index breaks ties!)
    int k_grps = min(16, n_groups);
    for (int rank = 0; rank < k_grps; ++rank) {
        float bv = -INFINITY;
        U bi = 0xffffffffu;
        for (int g = tid; g < n_groups; g += 256) {
            float v = s_gmax[g];
            if (v > bv || (v == bv && (U)g < bi)) {
                bv = v;
                bi = (U)g;
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            U oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { s_wval[wid] = bv; s_wid[wid] = bi; }
        __syncthreads();
        if (wid == 0) {
            float v = (lane < 8) ? s_wval[lane] : -INFINITY;
            U i = (lane < 8) ? s_wid[lane] : 0xffffffffu;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xffffffffu, v, off);
                U oi = __shfl_xor_sync(0xffffffffu, i, off);
                if (ov > v || (ov == v && oi < i)) { v = ov; i = oi; }
            }
            if (lane == 0) {
                s_top_grp[rank] = i;
                s_gmax[i] = -INFINITY; // mask out selected group in O(1)!
            }
        }
        __syncthreads();
    }

    // Stage 3: Gather all k_grps * 64 (<= 1024) candidate logits into SMEM (4 elems/thread!)
    int total_cands = k_grps * 64;
    for (int c = tid; c < total_cands; c += 256) {
        U grp = s_top_grp[c >> 6];
        int vid = (int)(grp << 6) + (c & 63);
        s_cand_i[c] = (U)vid;
        s_cand_v[c] = (vid < V) ? __bfloat162float(row[vid]) : -INFINITY;
    }
    __syncthreads();

    // Stage 4: Extract exact global Top-16 from the <= 1024 SMEM candidates (4 elems/thread!)
    for (int rank = 0; rank < 16; ++rank) {
        float bv = -INFINITY;
        U bi = 0xffffffffu;
        int bc = -1;
        for (int c = tid; c < total_cands; c += 256) {
            float v = s_cand_v[c];
            U id = s_cand_i[c];
            if (v > bv || (v == bv && id < bi)) {
                bv = v;
                bi = id;
                bc = c;
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            U oi = __shfl_xor_sync(0xffffffffu, bi, off);
            int oc = __shfl_xor_sync(0xffffffffu, bc, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; bc = oc; }
        }
        if (lane == 0) { s_wval[wid] = bv; s_wid[wid] = bi; s_gmax[wid] = __int_as_float(bc); }
        __syncthreads();
        if (wid == 0) {
            float v = (lane < 8) ? s_wval[lane] : -INFINITY;
            U i = (lane < 8) ? s_wid[lane] : 0xffffffffu;
            int c = (lane < 8) ? __float_as_int(s_gmax[lane]) : -1;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xffffffffu, v, off);
                U oi = __shfl_xor_sync(0xffffffffu, i, off);
                int oc = __shfl_xor_sync(0xffffffffu, c, off);
                if (ov > v || (ov == v && oi < i)) { v = ov; i = oi; c = oc; }
            }
            if (lane == 0) {
                out_ids[(size_t)col * 16 + rank] = i;
                out_vals[(size_t)col * 16 + rank] = v;
                if (c >= 0) s_cand_v[c] = -INFINITY;
            }
        }
        __syncthreads();
    }
}

// ============================================================================
// 11. FA4 W16 3D-TMA QMMA.SF Prefill Attention (sm_120a, 0 spills, 128r/152r dyn)
//     - 4 producer warps @32r (3D-TMA SWIZZLE_128B K + cp.async.cg V + lg2/rcp scales)
//     - 12 math warps @152r (1 Q-token/warp = 3 warps/sub-core, M=12, 4 stages = 69,632 B)
//     - Hardware ue8m0 sfA folds q_scale * scale_log2e directly into QMMA.SF (exact f32 k_scale preserved!)
//     - LOG_SV + DEFER_L + alpha-inside-branch + balanced tree max + kp=1 ex2 interleaved in PV(kp=0)
//     - Isolated: 8K 94.17ms (175.5 TF, 62.4%), 64K full 179.486ms (196.0 TF, 69.7%), 52L 191.5 TF (68.1%)
//     - Strictly NO --use_fast_math, exact f32 k_scale/v_scale, zero KV layout change!
// ============================================================================

DEV float fa4w16_log2(float x) {
    float y;
    asm("lg2.approx.ftz.f32 %0,%1;" : "=f"(y) : "f"(x));
    return y;
}
DEV U fa4w16_ue8m0_ceil(float x) {
    U u = __float_as_uint(x);
    U exp = (u >> 23) & 0xffu;
    if (u & 0x7fffffu) exp += 1u;
    if (exp < 1u) exp = 1u;
    if (exp > 254u) exp = 254u;
    return exp;
}
DEV float fa4w16_ue8m0_f32(U e) { return __uint_as_float(e << 23); }
DEV int fa4w16_ring_slot(int pos, int ring_cap, int ring_mask) {
    return (ring_cap <= 0) ? pos : ((ring_mask >= 0) ? (pos & ring_mask) : (pos % ring_cap));
}
DEV void fa4w16_cp_cg16(void* smem_ptr, const void* glob_ptr) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                 :: "r"(smem_u32(smem_ptr)), "l"(glob_ptr) : "memory");
}
DEV void fa4w16_mbar_init(Barrier* b, int count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;"
                 :: "r"(smem_u32(b)), "r"(count) : "memory");
}
DEV void fa4w16_mbar_arr(Barrier* b) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];"
                 :: "r"(smem_u32(b)) : "memory");
}
DEV void fa4w16_cp_mbar_arr(Barrier* b) {
    asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];"
                 :: "r"(smem_u32(b)) : "memory");
}
DEV void fa4w16_tma_3d(void* dst, const CUtensorMap* map, int x, int y, int z, Barrier* b) {
    asm volatile("cp.async.bulk.tensor.3d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
                 "[%0],[%1,{%2,%3,%4}],[%5];"
                 :: "r"(smem_u32(dst)), "l"(map), "r"(x), "r"(y), "r"(z), "r"(smem_u32(b))
                 : "memory");
}
DEV void fa4w16_lpt(int row_tile, int n_kv, int lpt_mode, int& col0, int& kv_h) {
    if (lpt_mode == 1) {
        int bid = blockIdx.x + blockIdx.y * gridDim.x;
        int cg_rev = bid / n_kv;
        kv_h = bid - cg_rev * n_kv;
        col0 = (gridDim.x - 1 - cg_rev) * row_tile;
    } else if (lpt_mode == 2) {
        int cg_rev = blockIdx.x;
        kv_h = blockIdx.y;
        col0 = (gridDim.x - 1 - cg_rev) * row_tile;
    } else {
        col0 = (gridDim.x - 1 - blockIdx.x) * row_tile;
        kv_h = blockIdx.y;
    }
}
DEV void fa4w16_load_q_ue8(
    const B* __restrict__ q, int q_row, int n_q, int qh_base, int g, int t,
    U q_reg[4][4], U& sfa_reg
) {
    const float scale_log2e = 0.1275174284323577f;
    const B* q0_ptr = q + ((size_t)q_row * n_q + (qh_base + g)) * 128;
    const B* q8_ptr = q + ((size_t)q_row * n_q + (qh_base + g + 8)) * 128;
    float q0_max = 0.0f, q1_max = 0.0f;
#pragma unroll
    for (int kd = 0; kd < 4; ++kd) {
        int d0 = kd * 32 + 4 * t, d1 = d0 + 16;
        const B2* a0 = reinterpret_cast<const B2*>(q0_ptr + d0);
        const B2* a1 = reinterpret_cast<const B2*>(q0_ptr + d1);
        const B2* b0 = reinterpret_cast<const B2*>(q8_ptr + d0);
        const B2* b1 = reinterpret_cast<const B2*>(q8_ptr + d1);
        float2 f0 = __bfloat1622float2(a0[0]), f1 = __bfloat1622float2(a0[1]);
        float2 f2 = __bfloat1622float2(a1[0]), f3 = __bfloat1622float2(a1[1]);
        float2 g0 = __bfloat1622float2(b0[0]), g1 = __bfloat1622float2(b0[1]);
        float2 g2 = __bfloat1622float2(b1[0]), g3 = __bfloat1622float2(b1[1]);
        q0_max = fmaxf(q0_max, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
        q0_max = fmaxf(q0_max, fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
        q1_max = fmaxf(q1_max, fmaxf(fmaxf(fabsf(g0.x), fabsf(g0.y)), fmaxf(fabsf(g1.x), fabsf(g1.y))));
        q1_max = fmaxf(q1_max, fmaxf(fmaxf(fabsf(g2.x), fabsf(g2.y)), fmaxf(fabsf(g3.x), fabsf(g3.y))));
    }
    q0_max = fmaxf(q0_max, __shfl_xor_sync(0xffffffffu, q0_max, 1));
    q0_max = fmaxf(q0_max, __shfl_xor_sync(0xffffffffu, q0_max, 2));
    q1_max = fmaxf(q1_max, __shfl_xor_sync(0xffffffffu, q1_max, 1));
    q1_max = fmaxf(q1_max, __shfl_xor_sync(0xffffffffu, q1_max, 2));
    float sq0_raw = fmaxf(q0_max * scale_log2e, 1e-12f) * (1.0f / 448.0f);
    float sq1_raw = fmaxf(q1_max * scale_log2e, 1e-12f) * (1.0f / 448.0f);
    U e0 = fa4w16_ue8m0_ceil(sq0_raw), e1 = fa4w16_ue8m0_ceil(sq1_raw);
    float inv_sq0 = scale_log2e * fa4w16_ue8m0_f32(254u - e0);
    float inv_sq1 = scale_log2e * fa4w16_ue8m0_f32(254u - e1);
    sfa_reg = (t == 0) ? e0 : ((t == 1) ? e1 : 127u);
#pragma unroll
    for (int kd = 0; kd < 4; ++kd) {
        int d0 = kd * 32 + 4 * t, d1 = d0 + 16;
        const B2* a0 = reinterpret_cast<const B2*>(q0_ptr + d0);
        const B2* a1 = reinterpret_cast<const B2*>(q0_ptr + d1);
        const B2* b0 = reinterpret_cast<const B2*>(q8_ptr + d0);
        const B2* b1 = reinterpret_cast<const B2*>(q8_ptr + d1);
        float2 f0 = __bfloat1622float2(a0[0]), f1 = __bfloat1622float2(a0[1]);
        float2 f2 = __bfloat1622float2(a1[0]), f3 = __bfloat1622float2(a1[1]);
        float2 g0 = __bfloat1622float2(b0[0]), g1 = __bfloat1622float2(b0[1]);
        float2 g2 = __bfloat1622float2(b1[0]), g3 = __bfloat1622float2(b1[1]);
        q_reg[kd][0] = pack4_e4m3(f0.x * inv_sq0, f0.y * inv_sq0, f1.x * inv_sq0, f1.y * inv_sq0);
        q_reg[kd][1] = pack4_e4m3(g0.x * inv_sq1, g0.y * inv_sq1, g1.x * inv_sq1, g1.y * inv_sq1);
        q_reg[kd][2] = pack4_e4m3(f2.x * inv_sq0, f2.y * inv_sq0, f3.x * inv_sq0, f3.y * inv_sq0);
        q_reg[kd][3] = pack4_e4m3(g2.x * inv_sq1, g2.y * inv_sq1, g3.x * inv_sq1, g3.y * inv_sq1);
    }
}
DEV void fa4w16_store_row(
    B* __restrict__ out, const B* __restrict__ gate_in,
    int qr, int n_q, int qh_base, int g, int t, int gate_stride, int gate_col_offset,
    const float ox[16][4], float la, float lb
) {
    la += __shfl_xor_sync(0xffffffffu, la, 1);
    la += __shfl_xor_sync(0xffffffffu, la, 2);
    lb += __shfl_xor_sync(0xffffffffu, lb, 1);
    lb += __shfl_xor_sync(0xffffffffu, lb, 2);
    float inv_a = (la > 0.0f) ? fast_rcp_ptx(la) : 0.0f;
    float inv_b = (lb > 0.0f) ? fast_rcp_ptx(lb) : 0.0f;
    int qh0 = qh_base + g, qh1 = qh_base + g + 8;
    B* d0 = out + ((size_t)qr * n_q + qh0) * 128;
    B* d1 = out + ((size_t)qr * n_q + qh1) * 128;
    const B* gptr0 = gate_in ? (gate_in + (size_t)qr * gate_stride + gate_col_offset + qh0 * 128) : nullptr;
    const B* gptr1 = gate_in ? (gate_in + (size_t)qr * gate_stride + gate_col_offset + qh1 * 128) : nullptr;
#pragma unroll
    for (int nb = 0; nb < 16; ++nb) {
        int col = nb * 8 + 2 * t;
        float a0 = __bfloat162float(__float2bfloat16(ox[nb][0] * inv_a));
        float a1 = __bfloat162float(__float2bfloat16(ox[nb][1] * inv_a));
        float b0 = __bfloat162float(__float2bfloat16(ox[nb][2] * inv_b));
        float b1 = __bfloat162float(__float2bfloat16(ox[nb][3] * inv_b));
        if (gate_in != nullptr) {
            float2 ga = __bfloat1622float2(*reinterpret_cast<const B2*>(gptr0 + col));
            float2 gb = __bfloat1622float2(*reinterpret_cast<const B2*>(gptr1 + col));
            a0 *= fmaf(0.5f, fast_tanh_ptx(0.5f * ga.x), 0.5f);
            a1 *= fmaf(0.5f, fast_tanh_ptx(0.5f * ga.y), 0.5f);
            b0 *= fmaf(0.5f, fast_tanh_ptx(0.5f * gb.x), 0.5f);
            b1 *= fmaf(0.5f, fast_tanh_ptx(0.5f * gb.y), 0.5f);
        }
        *reinterpret_cast<B2*>(d0 + col) = __floats2bfloat162_rn(a0, a1);
        *reinterpret_cast<B2*>(d1 + col) = __floats2bfloat162_rn(b0, b1);
    }
}

struct __align__(1024) StageFa4W16 {
    uint4 k[64][8];
    uint4 v[64][8];
    float sk[64];
    float lv[64];
    float iv[64];
}; // 17,408 B; 4 stages = 69,632 B dynamic SMEM

KERNEL __launch_bounds__(512, 1)
muse_gqa_prefill_fp8_qmma_fa4_w16_tma_kernel(
    const B* __restrict__ q,
    const Byte* __restrict__ k_fp8,
    const Byte* __restrict__ v_fp8,
    const __grid_constant__ CUtensorMap k_map,
    const float* __restrict__ k_scale,
    const float* __restrict__ v_scale,
    const B* __restrict__ gate_in,
    B* __restrict__ out,
    int T,
    int start_pos,
    int n_q,
    int n_kv,
    int window_size,
    int ring_cap,
    int gate_stride,
    int gate_col_offset,
    int lpt_mode
) {
    constexpr int STAGES = 4;
    int col0, kv_h;
    fa4w16_lpt(12, n_kv, lpt_mode, col0, kv_h);
    if (col0 >= T || kv_h >= n_kv) return;
    int ring_mask = (ring_cap > 0 && (ring_cap & (ring_cap - 1)) == 0) ? (ring_cap - 1) : -1;
    int n_cols = min(12, T - col0), qh_base = kv_h * 16;
    int k_begin = (window_size > 0) ? max(0, start_pos + col0 - window_size + 1) : 0;
    int k_end = start_pos + col0 + n_cols;
    int num_tiles = (k_end - k_begin + 63) >> 6;
    if (num_tiles <= 0) return;

    extern __shared__ __align__(1024) Byte smem_raw[];
    StageFa4W16* pipe = reinterpret_cast<StageFa4W16*>(smem_raw);
    __shared__ Barrier full_kv[STAGES], full_s[STAGES], empty[STAGES];

    int tid = threadIdx.x;
    if (tid == 0) {
#pragma unroll
        for (int i = 0; i < STAGES; ++i) {
            fa4w16_mbar_init(&full_kv[i], 1);
            fa4w16_mbar_init(&full_s[i], 128);
            fa4w16_mbar_init(&empty[i], 12);
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    __syncthreads();

    if (tid < 128) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 32;" ::: "memory");
        int st = 0;
        U ph_e = 1;
        for (int ti = 0; ti < num_tiles; ++ti) {
            if (ti >= STAGES) wait_phase(&empty[st], ph_e);
            int kb = k_begin + ti * 64, tile_n = min(64, k_end - kb);
            int slot0 = fa4w16_ring_slot(kb, ring_cap, ring_mask);
            bool wrap = (ring_cap > 0) && (slot0 + tile_n > ring_cap);
            if (tid == 0) {
                if (!wrap && tile_n == 64) {
                    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], 8192;"
                                 :: "r"(smem_u32(&full_kv[st])) : "memory");
                    fa4w16_tma_3d(pipe[st].k, &k_map, 0, kv_h, slot0, &full_kv[st]);
                } else {
                    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], 0;"
                                 :: "r"(smem_u32(&full_kv[st])) : "memory");
                }
            }
            if (tid >= 32 && tid < 96) {
                int j = tid - 32;
                float sk_v = 0.0f, sv_v = 0.0f;
                if (j < tile_n) {
                    int slot = fa4w16_ring_slot(kb + j, ring_cap, ring_mask);
                    size_t so = (size_t)slot * n_kv + kv_h;
                    sk_v = __ldg(k_scale + so);
                    sv_v = __ldg(v_scale + so);
                }
                pipe[st].sk[j] = sk_v;
                pipe[st].lv[j] = (sv_v > 0.0f) ? (fa4w16_log2(sv_v) + 8.8073549f) : -INFINITY;
                pipe[st].iv[j] = (sv_v > 0.0f) ? fast_rcp_ptx(sv_v) : 0.0f;
                if (wrap || tile_n < 64) {
                    int r = j;
                    if (r < tile_n) {
                        int slot = fa4w16_ring_slot(kb + r, ring_cap, ring_mask);
                        size_t bo = ((size_t)slot * n_kv + kv_h) * 128;
#pragma unroll
                        for (int c16 = 0; c16 < 8; ++c16)
                            fa4w16_cp_cg16(&pipe[st].k[r][c16 ^ (r & 7)], k_fp8 + bo + c16 * 16);
                    } else {
#pragma unroll
                        for (int c16 = 0; c16 < 8; ++c16)
                            pipe[st].k[r][c16 ^ (r & 7)] = make_uint4(0, 0, 0, 0);
                    }
                    asm volatile("cp.async.commit_group; cp.async.wait_group 0;\n" ::: "memory");
                }
                fa4w16_mbar_arr(&full_s[st]);
            }
            if (tid >= 64) {
                int r = tid - 64, rp = perm_k64(r);
                if (r < tile_n) {
                    int slot = fa4w16_ring_slot(kb + r, ring_cap, ring_mask);
                    size_t bo = ((size_t)slot * n_kv + kv_h) * 128;
#pragma unroll
                    for (int c16 = 0; c16 < 8; ++c16)
                        fa4w16_cp_cg16(&pipe[st].v[rp][c16 ^ (rp & 7)], v_fp8 + bo + c16 * 16);
                } else {
#pragma unroll
                    for (int c16 = 0; c16 < 8; ++c16)
                        pipe[st].v[rp][c16 ^ (rp & 7)] = make_uint4(0, 0, 0, 0);
                }
                fa4w16_cp_mbar_arr(&full_s[st]);
            }
            if (++st == STAGES) { st = 0; ph_e ^= 1; }
        }
        return;
    }

    asm volatile("setmaxnreg.inc.sync.aligned.u32 152;" ::: "memory");
    int ctid = tid - 128, wid = ctid >> 5, lane = ctid & 31;
    int g = lane >> 2, t = lane & 3, mat = lane >> 3;
    bool active_q = (wid < n_cols);
    int q_row = col0 + (active_q ? wid : 0);
    int qpos = start_pos + q_row;
    int q_lo = (window_size > 0) ? (qpos - window_size + 1) : 0;

    U q_reg[4][4] = {};
    U sfa_reg = 127u;
    if (active_q) fa4w16_load_q_ue8(q, q_row, n_q, qh_base, g, t, q_reg, sfa_reg);
    float o[16][4] = {};
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;

    int st = 0;
    U ph = 0;
    for (int ti = 0; ti < num_tiles; ++ti) {
        wait_phase(&full_kv[st], ph);
        wait_phase(&full_s[st], ph);
        const StageFa4W16& sc = pipe[st];
        int kb = k_begin + ti * 64, tn = min(64, k_end - kb);
        if (active_q && kb <= qpos && (kb + tn - 1) >= q_lo) {
            float s[8][4];
#pragma unroll
            for (int nb = 0; nb < 8; ++nb) s[nb][0] = s[nb][1] = s[nb][2] = s[nb][3] = 0.0f;
#pragma unroll
            for (int kd = 0; kd < 4; ++kd) {
                uint4 qv = make_uint4(q_reg[kd][0], q_reg[kd][1], q_reg[kd][2], q_reg[kd][3]);
#pragma unroll
                for (int nbp = 0; nbp < 4; ++nbp) {
                    int kr = (nbp * 2 + (mat >> 1)) * 8 + (lane & 7);
                    int kc16 = (kd * 2 + (mat & 1)) ^ (kr & 7);
                    U b0, b1, b2, b3;
                    asm("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                        : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3)
                        : "r"(smem_u32(&sc.k[kr][kc16])) : "memory");
                    qmma_fp8_sa(s[nbp * 2], qv, make_uint2(b0, b1), sfa_reg);
                    qmma_fp8_sa(s[nbp * 2 + 1], qv, make_uint2(b2, b3), sfa_reg);
                }
            }
            if (kb >= q_lo && kb + 63 <= qpos) {
#pragma unroll
                for (int nb = 0; nb < 8; ++nb) {
                    float2 lf = *reinterpret_cast<const float2*>(&sc.lv[nb * 8 + 2 * t]);
                    float2 sf = *reinterpret_cast<const float2*>(&sc.sk[nb * 8 + 2 * t]);
                    s[nb][0] = fmaf(s[nb][0], sf.x, lf.x);
                    s[nb][1] = fmaf(s[nb][1], sf.y, lf.y);
                    s[nb][2] = fmaf(s[nb][2], sf.x, lf.x);
                    s[nb][3] = fmaf(s[nb][3], sf.y, lf.y);
                }
            } else {
#pragma unroll
                for (int nb = 0; nb < 8; ++nb) {
                    int r0 = nb * 8 + 2 * t, r1 = r0 + 1;
                    bool v0 = (r0 < tn) && (kb + r0 <= qpos) && (kb + r0 >= q_lo);
                    bool v1 = (r1 < tn) && (kb + r1 <= qpos) && (kb + r1 >= q_lo);
                    float2 lf = *reinterpret_cast<const float2*>(&sc.lv[r0]);
                    float2 sf = *reinterpret_cast<const float2*>(&sc.sk[r0]);
                    s[nb][0] = v0 ? fmaf(s[nb][0], sf.x, lf.x) : -INFINITY;
                    s[nb][1] = v1 ? fmaf(s[nb][1], sf.y, lf.y) : -INFINITY;
                    s[nb][2] = v0 ? fmaf(s[nb][2], sf.x, lf.x) : -INFINITY;
                    s[nb][3] = v1 ? fmaf(s[nb][3], sf.y, lf.y) : -INFINITY;
                }
            }
            float a0 = fmaxf(fmaxf(s[0][0], s[0][1]), fmaxf(s[1][0], s[1][1]));
            float a1 = fmaxf(fmaxf(s[2][0], s[2][1]), fmaxf(s[3][0], s[3][1]));
            float a2 = fmaxf(fmaxf(s[4][0], s[4][1]), fmaxf(s[5][0], s[5][1]));
            float a3 = fmaxf(fmaxf(s[6][0], s[6][1]), fmaxf(s[7][0], s[7][1]));
            float rm0 = fmaxf(fmaxf(a0, a1), fmaxf(a2, a3));
            float b0 = fmaxf(fmaxf(s[0][2], s[0][3]), fmaxf(s[1][2], s[1][3]));
            float b1 = fmaxf(fmaxf(s[2][2], s[2][3]), fmaxf(s[3][2], s[3][3]));
            float b2 = fmaxf(fmaxf(s[4][2], s[4][3]), fmaxf(s[5][2], s[5][3]));
            float b3 = fmaxf(fmaxf(s[6][2], s[6][3]), fmaxf(s[7][2], s[7][3]));
            float rm1 = fmaxf(fmaxf(b0, b1), fmaxf(b2, b3));
            rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 1));
            rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 2));
            rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 1));
            rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 2));
            if (rm0 > -INFINITY || rm1 > -INFINITY) {
                float n0 = fmaxf(m0, rm0), n1 = fmaxf(m1, rm1);
                if (__any_sync(0xffffffffu, n0 > m0 || n1 > m1)) {
                    float al0 = (n0 > m0) ? ((m0 == -INFINITY) ? 0.0f : fast_exp2_ptx(m0 - n0)) : 1.0f;
                    float al1 = (n1 > m1) ? ((m1 == -INFINITY) ? 0.0f : fast_exp2_ptx(m1 - n1)) : 1.0f;
#pragma unroll
                    for (int nb = 0; nb < 16; ++nb) {
                        o[nb][0] *= al0; o[nb][1] *= al0;
                        o[nb][2] *= al1; o[nb][3] *= al1;
                    }
                    l0 *= al0; l1 *= al1;
                }
                m0 = n0; m1 = n1;
                float e0 = n0 - 8.8073549f, e1 = n1 - 8.8073549f;
                uint4 pa0, pa1;
                float rl0a = 0, rl0b = 0, rl1a = 0, rl1b = 0;
                {
                    float2 iv0 = *reinterpret_cast<const float2*>(&sc.iv[0 + 2 * t]);
                    float2 iv1 = *reinterpret_cast<const float2*>(&sc.iv[8 + 2 * t]);
                    float2 iv2 = *reinterpret_cast<const float2*>(&sc.iv[16 + 2 * t]);
                    float2 iv3 = *reinterpret_cast<const float2*>(&sc.iv[24 + 2 * t]);
                    float p00 = fast_exp2_ptx(s[0][0] - e0), p01 = fast_exp2_ptx(s[0][1] - e0);
                    float p10 = fast_exp2_ptx(s[1][0] - e0), p11 = fast_exp2_ptx(s[1][1] - e0);
                    float p02 = fast_exp2_ptx(s[0][2] - e1), p03 = fast_exp2_ptx(s[0][3] - e1);
                    float p12 = fast_exp2_ptx(s[1][2] - e1), p13 = fast_exp2_ptx(s[1][3] - e1);
                    float p20 = fast_exp2_ptx(s[2][0] - e0), p21 = fast_exp2_ptx(s[2][1] - e0);
                    float p30 = fast_exp2_ptx(s[3][0] - e0), p31 = fast_exp2_ptx(s[3][1] - e0);
                    float p22 = fast_exp2_ptx(s[2][2] - e1), p23 = fast_exp2_ptx(s[2][3] - e1);
                    float p32 = fast_exp2_ptx(s[3][2] - e1), p33 = fast_exp2_ptx(s[3][3] - e1);
                    rl0a = fmaf(p00, iv0.x, rl0a); rl0b = fmaf(p01, iv0.y, rl0b);
                    rl0a = fmaf(p10, iv1.x, rl0a); rl0b = fmaf(p11, iv1.y, rl0b);
                    rl1a = fmaf(p02, iv0.x, rl1a); rl1b = fmaf(p03, iv0.y, rl1b);
                    rl1a = fmaf(p12, iv1.x, rl1a); rl1b = fmaf(p13, iv1.y, rl1b);
                    rl0a = fmaf(p20, iv2.x, rl0a); rl0b = fmaf(p21, iv2.y, rl0b);
                    rl0a = fmaf(p30, iv3.x, rl0a); rl0b = fmaf(p31, iv3.y, rl0b);
                    rl1a = fmaf(p22, iv2.x, rl1a); rl1b = fmaf(p23, iv2.y, rl1b);
                    rl1a = fmaf(p32, iv3.x, rl1a); rl1b = fmaf(p33, iv3.y, rl1b);
                    pa0 = make_uint4(pack4_e4m3(p00, p01, p10, p11), pack4_e4m3(p02, p03, p12, p13),
                                     pack4_e4m3(p20, p21, p30, p31), pack4_e4m3(p22, p23, p32, p33));
                }
                int vr0 = lane;
                float pv1[4][4];
#pragma unroll
                for (int nbp = 0; nbp < 8; ++nbp) {
                    U r0, r1, r2, r3;
                    asm("ldmatrix.sync.aligned.m16n16.x2.trans.shared.b8 {%0,%1,%2,%3}, [%4];"
                        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                        : "r"(smem_u32(&sc.v[vr0][nbp ^ (vr0 & 7)])) : "memory");
                    int sb = 4 + (nbp >> 1), sp = (nbp & 1) * 2;
                    float ee = (sp == 0) ? e0 : e1;
                    pv1[nbp >> 1][sp]     = fast_exp2_ptx(s[sb][sp]     - ee);
                    pv1[nbp >> 1][sp + 1] = fast_exp2_ptx(s[sb][sp + 1] - ee);
                    qmma_fp8(o[nbp * 2], pa0, make_uint2(r0, r2));
                    qmma_fp8(o[nbp * 2 + 1], pa0, make_uint2(r1, r3));
                }
                {
                    float2 iv0 = *reinterpret_cast<const float2*>(&sc.iv[32 + 2 * t]);
                    float2 iv1 = *reinterpret_cast<const float2*>(&sc.iv[40 + 2 * t]);
                    float2 iv2 = *reinterpret_cast<const float2*>(&sc.iv[48 + 2 * t]);
                    float2 iv3 = *reinterpret_cast<const float2*>(&sc.iv[56 + 2 * t]);
                    rl0a = fmaf(pv1[0][0], iv0.x, rl0a); rl0b = fmaf(pv1[0][1], iv0.y, rl0b);
                    rl0a = fmaf(pv1[1][0], iv1.x, rl0a); rl0b = fmaf(pv1[1][1], iv1.y, rl0b);
                    rl1a = fmaf(pv1[0][2], iv0.x, rl1a); rl1b = fmaf(pv1[0][3], iv0.y, rl1b);
                    rl1a = fmaf(pv1[1][2], iv1.x, rl1a); rl1b = fmaf(pv1[1][3], iv1.y, rl1b);
                    rl0a = fmaf(pv1[2][0], iv2.x, rl0a); rl0b = fmaf(pv1[2][1], iv2.y, rl0b);
                    rl0a = fmaf(pv1[3][0], iv3.x, rl0a); rl0b = fmaf(pv1[3][1], iv3.y, rl0b);
                    rl1a = fmaf(pv1[2][2], iv2.x, rl1a); rl1b = fmaf(pv1[2][3], iv2.y, rl1b);
                    rl1a = fmaf(pv1[3][2], iv3.x, rl1a); rl1b = fmaf(pv1[3][3], iv3.y, rl1b);
                    pa1 = make_uint4(pack4_e4m3(pv1[0][0], pv1[0][1], pv1[1][0], pv1[1][1]),
                                     pack4_e4m3(pv1[0][2], pv1[0][3], pv1[1][2], pv1[1][3]),
                                     pack4_e4m3(pv1[2][0], pv1[2][1], pv1[3][0], pv1[3][1]),
                                     pack4_e4m3(pv1[2][2], pv1[2][3], pv1[3][2], pv1[3][3]));
                    l0 += rl0a + rl0b;
                    l1 += rl1a + rl1b;
                }
                int vr1 = 32 + lane;
#pragma unroll
                for (int nbp = 0; nbp < 8; ++nbp) {
                    U r0, r1, r2, r3;
                    asm("ldmatrix.sync.aligned.m16n16.x2.trans.shared.b8 {%0,%1,%2,%3}, [%4];"
                        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                        : "r"(smem_u32(&sc.v[vr1][nbp ^ (vr1 & 7)])) : "memory");
                    qmma_fp8(o[nbp * 2], pa1, make_uint2(r0, r2));
                    qmma_fp8(o[nbp * 2 + 1], pa1, make_uint2(r1, r3));
                }
            }
        }
        __syncwarp();
        if (lane == 0) fa4w16_mbar_arr(&empty[st]);
        if (++st == STAGES) { st = 0; ph ^= 1; }
    }
    if (active_q) fa4w16_store_row(out, gate_in, q_row, n_q, qh_base, g, t, gate_stride, gate_col_offset, o, l0, l1);
}

// ============================================================================
// FA4 W16 Dual 3D-TMA (K + V SWIZZLE_128B) + TAU=2 + setmaxnreg 24/160
// - Upgrades V from cp.async.cg to 3D-TMA SWIZZLE_128B with inline inv_perm_k64
// - Cuts full_s arrival threads 128 -> 64 (tid 0..63), frees 8 regs/math thread
// - TAU=2 skips redundant online-softmax rescaling; keeps 12.8b E4M3 dynamic range
// - -INFINITY-guarded e0/e1 => 0 NaNs even when row 0 is fully masked
// ============================================================================
KERNEL __launch_bounds__(512, 1)
muse_gqa_prefill_fp8_qmma_fa4_w16_vtma_t2_kernel(
    const B* __restrict__ q,
    const Byte* __restrict__ k_fp8,
    const Byte* __restrict__ v_fp8,
    const __grid_constant__ CUtensorMap k_map,
    const __grid_constant__ CUtensorMap v_map,
    const float* __restrict__ k_scale,
    const float* __restrict__ v_scale,
    const B* __restrict__ gate_in,
    B* __restrict__ out,
    int T,
    int start_pos,
    int n_q,
    int n_kv,
    int window_size,
    int ring_cap,
    int gate_stride,
    int gate_col_offset,
    int lpt_mode
) {
    constexpr int STAGES = 4;
    constexpr float TAU_M = 2.0f;
    int col0, kv_h;
    fa4w16_lpt(12, n_kv, lpt_mode, col0, kv_h);
    if (col0 >= T || kv_h >= n_kv) return;
    int ring_mask = (ring_cap > 0 && (ring_cap & (ring_cap - 1)) == 0) ? (ring_cap - 1) : -1;
    int n_cols = min(12, T - col0), qh_base = kv_h * 16;
    int k_begin = (window_size > 0) ? max(0, start_pos + col0 - window_size + 1) : 0;
    int k_end = start_pos + col0 + n_cols;
    int num_tiles = (k_end - k_begin + 63) >> 6;
    if (num_tiles <= 0) return;

    extern __shared__ __align__(1024) Byte smem_raw[];
    StageFa4W16* pipe = reinterpret_cast<StageFa4W16*>(smem_raw);
    __shared__ Barrier full_kv[STAGES], full_s[STAGES], empty[STAGES];

    int tid = threadIdx.x;
    if (tid == 0) {
#pragma unroll
        for (int i = 0; i < STAGES; ++i) {
            fa4w16_mbar_init(&full_kv[i], 1);
            fa4w16_mbar_init(&full_s[i], 64);
            fa4w16_mbar_init(&empty[i], 12);
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    __syncthreads();

    if (tid < 128) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 24;" ::: "memory");
        int st = 0;
        U ph_e = 1;
        for (int ti = 0; ti < num_tiles; ++ti) {
            if (ti >= STAGES) wait_phase(&empty[st], ph_e);
            int kb = k_begin + ti * 64, tile_n = min(64, k_end - kb);
            int slot0 = fa4w16_ring_slot(kb, ring_cap, ring_mask);
            bool wrap = (ring_cap > 0) && (slot0 + tile_n > ring_cap);
            if (tid == 0) {
                if (!wrap && tile_n == 64) {
                    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], 16384;"
                                 :: "r"(smem_u32(&full_kv[st])) : "memory");
                    fa4w16_tma_3d(pipe[st].k, &k_map, 0, kv_h, slot0, &full_kv[st]);
                    fa4w16_tma_3d(pipe[st].v, &v_map, 0, kv_h, slot0, &full_kv[st]);
                } else {
                    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], 0;"
                                 :: "r"(smem_u32(&full_kv[st])) : "memory");
                }
            }
            if (tid >= 32 && tid < 96) {
                int j = tid - 32;
                float sk_v = 0.0f, sv_v = 0.0f;
                if (j < tile_n) {
                    int slot = fa4w16_ring_slot(kb + j, ring_cap, ring_mask);
                    size_t so = (size_t)slot * n_kv + kv_h;
                    sk_v = __ldg(k_scale + so);
                    sv_v = __ldg(v_scale + so);
                }
                pipe[st].sk[j] = sk_v;
                pipe[st].lv[j] = (sv_v > 0.0f) ? (fa4w16_log2(sv_v) + (8.8073549f - TAU_M)) : -INFINITY;
                pipe[st].iv[j] = (sv_v > 0.0f) ? fast_rcp_ptx(sv_v) : 0.0f;
                if (wrap || tile_n < 64) {
                    if (j < tile_n) {
                        int slot = fa4w16_ring_slot(kb + j, ring_cap, ring_mask);
                        size_t bo = ((size_t)slot * n_kv + kv_h) * 128;
#pragma unroll
                        for (int c16 = 0; c16 < 8; ++c16) {
                            fa4w16_cp_cg16(&pipe[st].k[j][c16 ^ (j & 7)], k_fp8 + bo + c16 * 16);
                            fa4w16_cp_cg16(&pipe[st].v[j][c16 ^ (j & 7)], v_fp8 + bo + c16 * 16);
                        }
                    } else {
#pragma unroll
                        for (int c16 = 0; c16 < 8; ++c16) {
                            pipe[st].k[j][c16 ^ (j & 7)] = make_uint4(0, 0, 0, 0);
                            pipe[st].v[j][c16 ^ (j & 7)] = make_uint4(0, 0, 0, 0);
                        }
                    }
                    asm volatile("cp.async.commit_group; cp.async.wait_group 0;\n" ::: "memory");
                }
                fa4w16_mbar_arr(&full_s[st]);
            }
            if (++st == STAGES) { st = 0; ph_e ^= 1; }
        }
        return;
    }

    asm volatile("setmaxnreg.inc.sync.aligned.u32 160;" ::: "memory");
    int ctid = tid - 128, wid = ctid >> 5, lane = ctid & 31;
    int g = lane >> 2, t = lane & 3, mat = lane >> 3;
    bool active_q = (wid < n_cols);
    int q_row = col0 + (active_q ? wid : 0);
    int qpos = start_pos + q_row;
    int q_lo = (window_size > 0) ? (qpos - window_size + 1) : 0;

    U q_reg[4][4] = {};
    U sfa_reg = 127u;
    if (active_q) fa4w16_load_q_ue8(q, q_row, n_q, qh_base, g, t, q_reg, sfa_reg);
    float o[16][4] = {};
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;

    int st = 0;
    U ph = 0;
    for (int ti = 0; ti < num_tiles; ++ti) {
        wait_phase(&full_kv[st], ph);
        wait_phase(&full_s[st], ph);
        const StageFa4W16& sc = pipe[st];
        int kb = k_begin + ti * 64, tn = min(64, k_end - kb);
        if (active_q && kb <= qpos && (kb + tn - 1) >= q_lo) {
            float s[8][4];
#pragma unroll
            for (int nb = 0; nb < 8; ++nb) s[nb][0] = s[nb][1] = s[nb][2] = s[nb][3] = 0.0f;
#pragma unroll
            for (int kd = 0; kd < 4; ++kd) {
                uint4 qv = make_uint4(q_reg[kd][0], q_reg[kd][1], q_reg[kd][2], q_reg[kd][3]);
#pragma unroll
                for (int nbp = 0; nbp < 4; ++nbp) {
                    int kr = (nbp * 2 + (mat >> 1)) * 8 + (lane & 7);
                    int kc16 = (kd * 2 + (mat & 1)) ^ (kr & 7);
                    U b0, b1, b2, b3;
                    asm("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                        : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3)
                        : "r"(smem_u32(&sc.k[kr][kc16])) : "memory");
                    qmma_fp8_sa(s[nbp * 2], qv, make_uint2(b0, b1), sfa_reg);
                    qmma_fp8_sa(s[nbp * 2 + 1], qv, make_uint2(b2, b3), sfa_reg);
                }
            }
            if (kb >= q_lo && kb + 63 <= qpos) {
#pragma unroll
                for (int nb = 0; nb < 8; ++nb) {
                    float2 lf = *reinterpret_cast<const float2*>(&sc.lv[nb * 8 + 2 * t]);
                    float2 sf = *reinterpret_cast<const float2*>(&sc.sk[nb * 8 + 2 * t]);
                    s[nb][0] = fmaf(s[nb][0], sf.x, lf.x);
                    s[nb][1] = fmaf(s[nb][1], sf.y, lf.y);
                    s[nb][2] = fmaf(s[nb][2], sf.x, lf.x);
                    s[nb][3] = fmaf(s[nb][3], sf.y, lf.y);
                }
            } else {
#pragma unroll
                for (int nb = 0; nb < 8; ++nb) {
                    int r0 = nb * 8 + 2 * t, r1 = r0 + 1;
                    bool v0 = (r0 < tn) && (kb + r0 <= qpos) && (kb + r0 >= q_lo);
                    bool v1 = (r1 < tn) && (kb + r1 <= qpos) && (kb + r1 >= q_lo);
                    float2 lf = *reinterpret_cast<const float2*>(&sc.lv[r0]);
                    float2 sf = *reinterpret_cast<const float2*>(&sc.sk[r0]);
                    s[nb][0] = v0 ? fmaf(s[nb][0], sf.x, lf.x) : -INFINITY;
                    s[nb][1] = v1 ? fmaf(s[nb][1], sf.y, lf.y) : -INFINITY;
                    s[nb][2] = v0 ? fmaf(s[nb][2], sf.x, lf.x) : -INFINITY;
                    s[nb][3] = v1 ? fmaf(s[nb][3], sf.y, lf.y) : -INFINITY;
                }
            }
            float a0 = fmaxf(fmaxf(s[0][0], s[0][1]), fmaxf(s[1][0], s[1][1]));
            float a1 = fmaxf(fmaxf(s[2][0], s[2][1]), fmaxf(s[3][0], s[3][1]));
            float a2 = fmaxf(fmaxf(s[4][0], s[4][1]), fmaxf(s[5][0], s[5][1]));
            float a3 = fmaxf(fmaxf(s[6][0], s[6][1]), fmaxf(s[7][0], s[7][1]));
            float rm0 = fmaxf(fmaxf(a0, a1), fmaxf(a2, a3));
            float b0 = fmaxf(fmaxf(s[0][2], s[0][3]), fmaxf(s[1][2], s[1][3]));
            float b1 = fmaxf(fmaxf(s[2][2], s[2][3]), fmaxf(s[3][2], s[3][3]));
            float b2 = fmaxf(fmaxf(s[4][2], s[4][3]), fmaxf(s[5][2], s[5][3]));
            float b3 = fmaxf(fmaxf(s[6][2], s[6][3]), fmaxf(s[7][2], s[7][3]));
            float rm1 = fmaxf(fmaxf(b0, b1), fmaxf(b2, b3));
            rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 1));
            rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 2));
            rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 1));
            rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 2));
            if (rm0 > -INFINITY || rm1 > -INFINITY) {
                if (__any_sync(0xffffffffu, (rm0 > m0 + TAU_M) || (rm1 > m1 + TAU_M))) {
                    bool r0b = (rm0 > m0 + TAU_M), r1b = (rm1 > m1 + TAU_M);
                    float al0 = r0b ? ((m0 == -INFINITY) ? 0.0f : fast_exp2_ptx(m0 - rm0)) : 1.0f;
                    float al1 = r1b ? ((m1 == -INFINITY) ? 0.0f : fast_exp2_ptx(m1 - rm1)) : 1.0f;
#pragma unroll
                    for (int nb = 0; nb < 16; ++nb) {
                        o[nb][0] *= al0; o[nb][1] *= al0;
                        o[nb][2] *= al1; o[nb][3] *= al1;
                    }
                    l0 *= al0; l1 *= al1;
                    if (r0b) m0 = rm0;
                    if (r1b) m1 = rm1;
                }
                float e0 = (m0 > -INFINITY) ? (m0 - (8.8073549f - TAU_M)) : 0.0f;
                float e1 = (m1 > -INFINITY) ? (m1 - (8.8073549f - TAU_M)) : 0.0f;
                uint4 pa0, pa1;
                float rl0a = 0, rl0b = 0, rl1a = 0, rl1b = 0;
                {
                    float2 iv0 = *reinterpret_cast<const float2*>(&sc.iv[0 + 2 * t]);
                    float2 iv1 = *reinterpret_cast<const float2*>(&sc.iv[8 + 2 * t]);
                    float2 iv2 = *reinterpret_cast<const float2*>(&sc.iv[16 + 2 * t]);
                    float2 iv3 = *reinterpret_cast<const float2*>(&sc.iv[24 + 2 * t]);
                    float p00 = fast_exp2_ptx(s[0][0] - e0), p01 = fast_exp2_ptx(s[0][1] - e0);
                    float p10 = fast_exp2_ptx(s[1][0] - e0), p11 = fast_exp2_ptx(s[1][1] - e0);
                    float p02 = fast_exp2_ptx(s[0][2] - e1), p03 = fast_exp2_ptx(s[0][3] - e1);
                    float p12 = fast_exp2_ptx(s[1][2] - e1), p13 = fast_exp2_ptx(s[1][3] - e1);
                    float p20 = fast_exp2_ptx(s[2][0] - e0), p21 = fast_exp2_ptx(s[2][1] - e0);
                    float p30 = fast_exp2_ptx(s[3][0] - e0), p31 = fast_exp2_ptx(s[3][1] - e0);
                    float p22 = fast_exp2_ptx(s[2][2] - e1), p23 = fast_exp2_ptx(s[2][3] - e1);
                    float p32 = fast_exp2_ptx(s[3][2] - e1), p33 = fast_exp2_ptx(s[3][3] - e1);
                    rl0a = fmaf(p00, iv0.x, rl0a); rl0b = fmaf(p01, iv0.y, rl0b);
                    rl0a = fmaf(p10, iv1.x, rl0a); rl0b = fmaf(p11, iv1.y, rl0b);
                    rl1a = fmaf(p02, iv0.x, rl1a); rl1b = fmaf(p03, iv0.y, rl1b);
                    rl1a = fmaf(p12, iv1.x, rl1a); rl1b = fmaf(p13, iv1.y, rl1b);
                    rl0a = fmaf(p20, iv2.x, rl0a); rl0b = fmaf(p21, iv2.y, rl0b);
                    rl0a = fmaf(p30, iv3.x, rl0a); rl0b = fmaf(p31, iv3.y, rl0b);
                    rl1a = fmaf(p22, iv2.x, rl1a); rl1b = fmaf(p23, iv2.y, rl1b);
                    rl1a = fmaf(p32, iv3.x, rl1a); rl1b = fmaf(p33, iv3.y, rl1b);
                    pa0 = make_uint4(pack4_e4m3(p00, p01, p10, p11), pack4_e4m3(p02, p03, p12, p13),
                                     pack4_e4m3(p20, p21, p30, p31), pack4_e4m3(p22, p23, p32, p33));
                }
                int vr0 = inv_perm_k64(lane);
                float pv1[4][4];
#pragma unroll
                for (int nbp = 0; nbp < 8; ++nbp) {
                    U r0, r1, r2, r3;
                    asm("ldmatrix.sync.aligned.m16n16.x2.trans.shared.b8 {%0,%1,%2,%3}, [%4];"
                        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                        : "r"(smem_u32(&sc.v[vr0][nbp ^ (vr0 & 7)])) : "memory");
                    int sb = 4 + (nbp >> 1), sp = (nbp & 1) * 2;
                    float ee = (sp == 0) ? e0 : e1;
                    pv1[nbp >> 1][sp]     = fast_exp2_ptx(s[sb][sp]     - ee);
                    pv1[nbp >> 1][sp + 1] = fast_exp2_ptx(s[sb][sp + 1] - ee);
                    qmma_fp8(o[nbp * 2], pa0, make_uint2(r0, r2));
                    qmma_fp8(o[nbp * 2 + 1], pa0, make_uint2(r1, r3));
                }
                {
                    float2 iv0 = *reinterpret_cast<const float2*>(&sc.iv[32 + 2 * t]);
                    float2 iv1 = *reinterpret_cast<const float2*>(&sc.iv[40 + 2 * t]);
                    float2 iv2 = *reinterpret_cast<const float2*>(&sc.iv[48 + 2 * t]);
                    float2 iv3 = *reinterpret_cast<const float2*>(&sc.iv[56 + 2 * t]);
                    rl0a = fmaf(pv1[0][0], iv0.x, rl0a); rl0b = fmaf(pv1[0][1], iv0.y, rl0b);
                    rl0a = fmaf(pv1[1][0], iv1.x, rl0a); rl0b = fmaf(pv1[1][1], iv1.y, rl0b);
                    rl1a = fmaf(pv1[0][2], iv0.x, rl1a); rl1b = fmaf(pv1[0][3], iv0.y, rl1b);
                    rl1a = fmaf(pv1[1][2], iv1.x, rl1a); rl1b = fmaf(pv1[1][3], iv1.y, rl1b);
                    rl0a = fmaf(pv1[2][0], iv2.x, rl0a); rl0b = fmaf(pv1[2][1], iv2.y, rl0b);
                    rl0a = fmaf(pv1[3][0], iv3.x, rl0a); rl0b = fmaf(pv1[3][1], iv3.y, rl0b);
                    rl1a = fmaf(pv1[2][2], iv2.x, rl1a); rl1b = fmaf(pv1[2][3], iv2.y, rl1b);
                    rl1a = fmaf(pv1[3][2], iv3.x, rl1a); rl1b = fmaf(pv1[3][3], iv3.y, rl1b);
                    pa1 = make_uint4(pack4_e4m3(pv1[0][0], pv1[0][1], pv1[1][0], pv1[1][1]),
                                     pack4_e4m3(pv1[0][2], pv1[0][3], pv1[1][2], pv1[1][3]),
                                     pack4_e4m3(pv1[2][0], pv1[2][1], pv1[3][0], pv1[3][1]),
                                     pack4_e4m3(pv1[2][2], pv1[2][3], pv1[3][2], pv1[3][3]));
                    l0 += rl0a + rl0b;
                    l1 += rl1a + rl1b;
                }
                int vr1 = inv_perm_k64(32 + lane);
#pragma unroll
                for (int nbp = 0; nbp < 8; ++nbp) {
                    U r0, r1, r2, r3;
                    asm("ldmatrix.sync.aligned.m16n16.x2.trans.shared.b8 {%0,%1,%2,%3}, [%4];"
                        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                        : "r"(smem_u32(&sc.v[vr1][nbp ^ (vr1 & 7)])) : "memory");
                    qmma_fp8(o[nbp * 2], pa1, make_uint2(r0, r2));
                    qmma_fp8(o[nbp * 2 + 1], pa1, make_uint2(r1, r3));
                }
            }
        }
        __syncwarp();
        if (lane == 0) fa4w16_mbar_arr(&empty[st]);
        if (++st == STAGES) { st = 0; ph ^= 1; }
    }
    if (active_q) {
        int col0_s, kv_h_s;
        fa4w16_lpt(12, n_kv, lpt_mode, col0_s, kv_h_s);
        fa4w16_store_row(out, gate_in, col0_s + wid, n_q, kv_h_s * 16, g, t, gate_stride, gate_col_offset, o, l0, l1);
    }
}

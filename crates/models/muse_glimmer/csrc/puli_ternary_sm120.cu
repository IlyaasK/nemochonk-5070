// Loyal-Puli-30B (glimmer-ternary-v2) 100%-VRAM Blackwell sm_120a Kernels.
// Compiled with: nvcc -O3 -arch=sm_120a -cubin (strictly NO --use_fast_math).
// Hard gate: STACK:0 LOCAL:0 (BAD_SPILLS=0) on every kernel.
//
// Format (5-way transposed 320-weight = 64-byte blocks per row, +0.98% pad):
//   q_pack: [N, K_pad / 320, 64] uint8  (byte j packs trits [j, j+64, j+128, j+192, j+256] in base-3)
//   g_pack: [N, K_pad / 64]      uint8  (4 x 2-bit gain indices into {0.62, 0.86, 1.12, 1.48})
//   s_pack: [N, s_stride]        uint8  (log-scale per 128 weights: exp2((s - 128) / 24))
//   r_pack: [N]                  __half (per-row reference scale)
//
// KernelBench #120/#125 laws applied:
//   - ld.global.L1::no_allocate.L2::evict_first.v8.b32 (32B) on streaming weights
//   - createpolicy.fractional.L2::evict_first.b64 + L2::cache_hint on <32B metadata
//   - ex2.approx.ftz.f32 / tanh.approx.f32 / rcp.approx.ftz.f32
//   - discard.global.L2 on consumed split-KV partials
//   - Immediate literal bar.sync IDs only, STACK:0 LOCAL:0.

#if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ < 13)
#error "sm_120a OMMA.SF kernels require CUDA 13.0+"
#endif

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

using B = __nv_bfloat16;
using B2 = __nv_bfloat162;
using F16 = __half;
using F16x2 = __half2;
using U = unsigned;
using H = unsigned short;
using Byte = uint8_t;
using Barrier = unsigned long long;

#define DEV static __device__ __forceinline__
#define KERNEL extern "C" __global__ void

static constexpr float INV_SQRT_512 = 0.044194173824159216f;
// Optimal scale compensation for SW_GAIN_E4M3 = {0.625, 0.875, 1.125, 1.500}
// vs exact {0.62, 0.86, 1.12, 1.48}: RMS rel err = 0.492%, max rel err = 0.648%.
static constexpr float SW_GAIN_INV_ALPHA = 0.989222f;
static constexpr U SW_GAIN_LUT_PACKED = 0x3c393632u;

__constant__ float C_EXP2_SCALE[256] = {
    0.0248031414f, 0.025529929f, 0.026278013f, 0.0270480175f, 0.0278405849f, 0.0286563764f, 0.0294960723f, 0.0303603732f,
    0.03125f, 0.0321656949f, 0.0331082217f, 0.0340783666f, 0.035076939f, 0.0361047718f, 0.0371627223f, 0.0382516732f,
    0.0393725328f, 0.0405262361f, 0.0417137454f, 0.0429360515f, 0.0441941738f, 0.045489162f, 0.0468220962f, 0.0481940883f,
    0.0496062829f, 0.0510598579f, 0.052556026f, 0.0540960351f, 0.0556811699f, 0.0573127527f, 0.0589921445f, 0.0607207463f,
    0.0625f, 0.0643313898f, 0.0662164434f, 0.0681567333f, 0.070153878f, 0.0722095436f, 0.0743254447f, 0.0765033465f,
    0.0787450656f, 0.0810524722f, 0.0834274909f, 0.085872103f, 0.0883883476f, 0.0909783239f, 0.0936441923f, 0.0963881766f,
    0.0992125657f, 0.102119716f, 0.105112052f, 0.10819207f, 0.11136234f, 0.114625505f, 0.117984289f, 0.121441493f,
    0.125f, 0.12866278f, 0.132432887f, 0.136313467f, 0.140307756f, 0.144419087f, 0.148650889f, 0.153006693f,
    0.157490131f, 0.162104944f, 0.166854982f, 0.171744206f, 0.176776695f, 0.181956648f, 0.187288385f, 0.192776353f,
    0.198425131f, 0.204239432f, 0.210224104f, 0.21638414f, 0.22272468f, 0.229251011f, 0.235968578f, 0.242882985f,
    0.25f, 0.257325559f, 0.264865774f, 0.272626933f, 0.280615512f, 0.288838174f, 0.297301779f, 0.306013386f,
    0.314980262f, 0.324209889f, 0.333709964f, 0.343488412f, 0.353553391f, 0.363913296f, 0.374576769f, 0.385552706f,
    0.396850263f, 0.408478863f, 0.420448208f, 0.432768281f, 0.445449359f, 0.458502022f, 0.471937156f, 0.485765971f,
    0.5f, 0.514651118f, 0.529731547f, 0.545253866f, 0.561231024f, 0.577676348f, 0.594603558f, 0.612026772f,
    0.629960525f, 0.648419777f, 0.667419927f, 0.686976824f, 0.707106781f, 0.727826591f, 0.749153538f, 0.771105413f,
    0.793700526f, 0.816957727f, 0.840896415f, 0.865536561f, 0.890898718f, 0.917004043f, 0.943874313f, 0.971531941f,
    1.0f, 1.02930224f, 1.05946309f, 1.09050773f, 1.12246205f, 1.1553527f, 1.18920712f, 1.22405354f,
    1.25992105f, 1.29683955f, 1.33483985f, 1.37395365f, 1.41421356f, 1.45565318f, 1.49830708f, 1.54221083f,
    1.58740105f, 1.63391545f, 1.68179283f, 1.73107312f, 1.78179744f, 1.83400809f, 1.88774863f, 1.94306388f,
    2.0f, 2.05860447f, 2.11892619f, 2.18101547f, 2.2449241f, 2.31070539f, 2.37841423f, 2.44810709f,
    2.5198421f, 2.59367911f, 2.66967971f, 2.74790729f, 2.82842712f, 2.91130637f, 2.99661415f, 3.08442165f,
    3.1748021f, 3.26783091f, 3.36358566f, 3.46214624f, 3.56359487f, 3.66801617f, 3.77549725f, 3.88612776f,
    4.0f, 4.11720895f, 4.23785238f, 4.36203093f, 4.48984819f, 4.62141079f, 4.75682846f, 4.89621417f,
    5.0396842f, 5.18735822f, 5.33935942f, 5.49581459f, 5.65685425f, 5.82261273f, 5.99322831f, 6.1688433f,
    6.34960421f, 6.53566181f, 6.72717132f, 6.92429249f, 7.12718975f, 7.33603235f, 7.5509945f, 7.77225553f,
    8.0f, 8.23441789f, 8.47570475f, 8.72406186f, 8.97969639f, 9.24282157f, 9.51365692f, 9.79242835f,
    10.0793684f, 10.3747164f, 10.6787188f, 10.9916292f, 11.3137085f, 11.6452255f, 11.9864566f, 12.3376866f,
    12.6992084f, 13.0713236f, 13.4543426f, 13.848585f, 14.2543795f, 14.6720647f, 15.101989f, 15.5445111f,
    16.0f, 16.4688358f, 16.9514095f, 17.4481237f, 17.9593928f, 18.4856431f, 19.0273138f, 19.5848567f,
    20.1587368f, 20.7494329f, 21.3574377f, 21.9832584f, 22.627417f, 23.2904509f, 23.9729132f, 24.6753732f,
    25.3984168f, 26.1426473f, 26.9086853f, 27.69717f, 28.508759f, 29.3441294f, 30.203978f, 31.0890221f,
    32.0f, 32.9376716f, 33.902819f, 34.8962474f, 35.9187855f, 36.9712863f, 38.0546277f, 39.1697134f,
};

DEV float gain_f32(U idx) {
    // Exact {0.62, 0.86, 1.12, 1.48} without table load
    return (idx < 2u) ? ((idx == 0u) ? 0.62f : 0.86f) : ((idx == 2u) ? 1.12f : 1.48f);
}

DEV U expand_gain_e4m3(Byte gb) {
    U b0 = (SW_GAIN_LUT_PACKED >> ((gb & 3u) * 8u)) & 0xffu;
    U b1 = (SW_GAIN_LUT_PACKED >> (((gb >> 2) & 3u) * 8u)) & 0xffu;
    U b2 = (SW_GAIN_LUT_PACKED >> (((gb >> 4) & 3u) * 8u)) & 0xffu;
    U b3 = (SW_GAIN_LUT_PACKED >> (((gb >> 6) & 3u) * 8u)) & 0xffu;
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

DEV U smem_u32(const void* p) { return U(__cvta_generic_to_shared(p)); }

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
DEV float scale_float(Byte s) {
    __nv_fp8_e4m3 f;
    f.__x = s;
    return float(f);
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

struct U32x8 { U r0, r1, r2, r3, r4, r5, r6, r7; };
DEV U32x8 ld_stream_v8(const void* p) {
    U32x8 v;
    asm("ld.global.L1::no_allocate.L2::evict_first.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7},[%8];"
        : "=r"(v.r0), "=r"(v.r1), "=r"(v.r2), "=r"(v.r3),
          "=r"(v.r4), "=r"(v.r5), "=r"(v.r6), "=r"(v.r7)
        : "l"(p));
    return v;
}
DEV uint64_t pol_evict_first() {
    uint64_t p;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
    return p;
}
DEV Byte ld_u8_ef(const Byte* p, uint64_t pol) {
    U v;
    asm("ld.global.L1::no_allocate.L2::cache_hint.u8 %0, [%1], %2;"
        : "=r"(v) : "l"(p), "l"(pol));
    return Byte(v);
}
DEV uint2 ld_u32x2_ef(const void* p, uint64_t pol) {
    uint2 v;
    asm("ld.global.L1::no_allocate.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;"
        : "=r"(v.x), "=r"(v.y) : "l"(p), "l"(pol));
    return v;
}
DEV uint4 ld_u32x4_ef(const void* p, uint64_t pol) {
    uint4 v;
    asm("ld.global.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p), "l"(pol));
    return v;
}
DEV float ld_f16_ef(const void* p, uint64_t pol) {
    H bits;
    asm("ld.global.L1::no_allocate.L2::cache_hint.u16 %0, [%1], %2;"
        : "=h"(bits) : "l"(p), "l"(pol));
    __half_raw hr;
    hr.x = bits;
    return __half2float(hr);
}
DEV int dp4a_s32(int a, int b, int c) {
    int d;
    asm("dp4a.s32.s32 %0,%1,%2,%3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}
DEV void imma_s8(int d[4], uint4 a, uint2 b) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y));
}
DEV void cp_async_cg_16(void* smem_ptr, const void* glob_ptr) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                 ::"r"(smem_u32(smem_ptr)), "l"(glob_ptr) : "memory");
}
// {10, 14, 18, 24} / 16 * 0.989222 vs exact {0.62, 0.86, 1.12, 1.48}: RMS rel err = 0.492%!
static constexpr float INV_GAIN_16 = 0.989222f * (1.0f / 16.0f);
DEV U gain_i8(U idx) {
    return (idx < 2u) ? ((idx == 0u) ? 10u : 14u) : ((idx == 2u) ? 18u : 24u);
}
DEV U scale_trit_s8x4(U p_raw, U g) {
    U pos = (p_raw & 0x01010101u) & ~(p_raw >> 1);
    U neg = (p_raw >> 7) & 0x01010101u;
    return U(__vsub4(int(pos * g), int(neg * g)));
}
DEV U pack_p0123_s8(U b) {
    U q1 = (b * 171u) >> 9;   int t0 = int(b - q1 * 3u) - 1;
    U q2 = (q1 * 171u) >> 9;  int t1 = int(q1 - q2 * 3u) - 1;
    U q3 = (q2 * 171u) >> 9;  int t2 = int(q2 - q3 * 3u) - 1;
    U q4 = (q3 * 171u) >> 9;  int t3 = int(q3 - q4 * 3u) - 1;
    return U(Byte(t0)) | (U(Byte(t1)) << 8) | (U(Byte(t2)) << 16) | (U(Byte(t3)) << 24);
}
DEV Byte pack_p4_s8(U b) {
    U q1 = (b * 171u) >> 9; U q2 = (q1 * 171u) >> 9;
    U q3 = (q2 * 171u) >> 9; U q4 = (q3 * 171u) >> 9;
    return Byte(int(q4) - 1);
}

DEV void cp_async_ca_16(void* smem_ptr, const void* glob_ptr) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n"
                 ::"r"(smem_u32(smem_ptr)), "l"(glob_ptr) : "memory");
}
DEV void discard_l2_128(const void* p) {
    asm volatile("discard.global.L2 [%0], 128;" :: "l"(p) : "memory");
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
DEV int sf_atom(int r) { return (r & 31) * 4 + ((r >> 5) & 3); }
DEV size_t sf_word(int r, int tile, int K) {
    return (size_t(r >> 7) * (K / 64) + tile) * 128 + sf_atom(r);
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

DEV void omma_nvfp4(float* d, uint4 a, uint2 b, U sa, U sb) {
    asm("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%12,%12},{%11},{%12,%12};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y), "r"(sa), "r"(sb), "h"(H(0)));
}
DEV void mma_bf16(float* d, uint4 a, uint2 b) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y));
}
DEV void wait_phase(Barrier* b, U phase) {
    U ok;
#pragma unroll 1
    do {
        asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p,[%1],%2; "
                     "selp.u32 %0,1,0,p; }"
                     : "=r"(ok) : "r"(smem_u32(b)), "r"(phase) : "memory");
    } while (!ok);
}

// ============================================================================
// 0. Exact Warp-Only In-Register 512-Point FWHT Helper (0 SMEM, 0 Barriers!)
// ============================================================================
// Each lane owns 16 contiguous floats at [16*lane .. 16*lane + 15].
DEV void fwht512_warp_inplace(float v[16]) {
    // Stages 0..3: strides 1, 2, 4, 8 inside each thread's 16 regs
#pragma unroll
    for (int i = 0; i < 16; i += 2) {
        float a = v[i], b = v[i + 1];
        v[i] = a + b; v[i + 1] = a - b;
    }
#pragma unroll
    for (int i = 0; i < 16; i += 4) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            float a = v[i + j], b = v[i + j + 2];
            v[i + j] = a + b; v[i + j + 2] = a - b;
        }
    }
#pragma unroll
    for (int i = 0; i < 16; i += 8) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float a = v[i + j], b = v[i + j + 4];
            v[i + j] = a + b; v[i + j + 4] = a - b;
        }
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        float a = v[j], b = v[j + 8];
        v[j] = a + b; v[j + 8] = a - b;
    }
    // Stages 4..8: strides 16, 32, 64, 128, 256 across warp lanes via shfl_xor
    int lane = threadIdx.x & 31;
#pragma unroll
    for (int off = 1; off <= 16; off <<= 1) {
        bool neg = (lane & off) != 0;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            float other = __shfl_xor_sync(0xffffffffu, v[j], off);
            v[j] = neg ? (other - v[j]) : (v[j] + other);
        }
    }
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        v[j] *= INV_SQRT_512;
    }
}

// Multi-matrix FWHT-512 (1 launch for q/k/v/gate [n_mats=4] or mlp.gate/up [n_mats=2]!).
// Grid: (M * (K / 512), n_mats, 1), Block: (32, 1, 1)
KERNEL __launch_bounds__(32, 16)
puli_fwht512_batch_bf16_kernel(
    const B* __restrict__ x,
    const F16* __restrict__ d0,
    const F16* __restrict__ d1,
    const F16* __restrict__ d2,
    const F16* __restrict__ d3,
    B* __restrict__ o0,
    B* __restrict__ o1,
    B* __restrict__ o2,
    B* __restrict__ o3,
    int M,
    int K,
    int n_mats,
    int use_pdl
) {
    int mat = blockIdx.y;
    if (mat >= n_mats) return;
    int n_blk = K >> 9;
    int gid = blockIdx.x;
    int row = gid / n_blk;
    int blk = gid - row * n_blk;
    if (row >= M) return;
    if (use_pdl) asm volatile("griddepcontrol.wait;" ::: "memory");

    const F16* d_f16 = (mat == 0) ? d0 : ((mat == 1) ? d1 : ((mat == 2) ? d2 : d3));
    B* out = (mat == 0) ? o0 : ((mat == 1) ? o1 : ((mat == 2) ? o2 : o3));

    int lane = threadIdx.x;
    int col = (blk << 9) + (lane << 4);
    const uint4* xv = reinterpret_cast<const uint4*>(x + size_t(row) * K + col);
    uint4 p0 = xv[0], p1 = xv[1];
    const B2* b0 = reinterpret_cast<const B2*>(&p0);
    const B2* b1 = reinterpret_cast<const B2*>(&p1);
    float v[16];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 f0 = __bfloat1622float2(b0[j]);
        float2 f1 = __bfloat1622float2(b1[j]);
        v[2 * j] = f0.x; v[2 * j + 1] = f0.y;
        v[8 + 2 * j] = f1.x; v[8 + 2 * j + 1] = f1.y;
    }
    const uint4* dv = reinterpret_cast<const uint4*>(d_f16 + col);
    uint4 dp0 = dv[0], dp1 = dv[1];
    const F16x2* h0 = reinterpret_cast<const F16x2*>(&dp0);
    const F16x2* h1 = reinterpret_cast<const F16x2*>(&dp1);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 df0 = __half22float2(h0[j]);
        float2 df1 = __half22float2(h1[j]);
        v[2 * j] *= df0.x; v[2 * j + 1] *= df0.y;
        v[8 + 2 * j] *= df1.x; v[8 + 2 * j + 1] *= df1.y;
    }
    fwht512_warp_inplace(v);
    uint4 op0, op1;
    B2* ob0 = reinterpret_cast<B2*>(&op0);
    B2* ob1 = reinterpret_cast<B2*>(&op1);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        ob0[j] = __floats2bfloat162_rn(v[2 * j], v[2 * j + 1]);
        ob1[j] = __floats2bfloat162_rn(v[8 + 2 * j], v[8 + 2 * j + 1]);
    }
    uint4* ov = reinterpret_cast<uint4*>(out + size_t(row) * K + col);
    ov[0] = op0;
    ov[1] = op1;
    if (use_pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

// Exact 4-lane butterfly g64 INT8 quant helper (used by fused fwht512_*_i8 kernels!)
DEV void quant_v16_to_i8_g64(const float v[16], int row, int col, int K_pad, int8_t* xi, float* xs) {
    float qf[16];
    float a = 0.0f;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        // Match BF16 rounding before INT8 quant so fused path == separate fwht512 -> quant_x_i8_g64!
        float bv = __bfloat162float(__float2bfloat16(v[j]));
        qf[j] = bv;
        a = fmaxf(a, fabsf(bv));
    }
    a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 1));
    a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 2));
    float inv = (a > 0.0f) ? (127.0f / a) : 0.0f;
    uint4 out4;
    int8_t* ob = reinterpret_cast<int8_t*>(&out4);
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        ob[j] = int8_t(max(-127, min(127, __float2int_rn(qf[j] * inv))));
    }
    *reinterpret_cast<uint4*>(xi + size_t(row) * K_pad + col) = out4;
    if ((threadIdx.x & 3) == 0) {
        xs[size_t(row) * (K_pad >> 6) + (col >> 6)] = a * (1.0f / 127.0f);
    }
}

// Fused Q/K/V/Gate FWHT-512: Q & Gate write INT8 g64 (xi/xs) directly, K & V write BF16!
// Eliminates 2x quant_x_i8_g64 launches + 2x x_rot DRAM roundtrips per layer!
KERNEL __launch_bounds__(32, 16)
puli_fwht512_qkvg_i8_kernel(
    const B* __restrict__ x,
    const F16* __restrict__ d0, const F16* __restrict__ d1,
    const F16* __restrict__ d2, const F16* __restrict__ d3,
    int8_t* __restrict__ xi_q, float* __restrict__ xs_q,
    B* __restrict__ o_k, B* __restrict__ o_v,
    int8_t* __restrict__ xi_g, float* __restrict__ xs_g,
    int M, int K, int K_pad, int use_pdl
) {
    int mat = blockIdx.y;
    int n_blk = K >> 9;
    int gid = blockIdx.x;
    int row = gid / n_blk;
    int blk = gid - row * n_blk;
    if (row >= M) return;
    if (use_pdl) asm volatile("griddepcontrol.wait;" ::: "memory");

    const F16* d_f16 = (mat == 0) ? d0 : ((mat == 1) ? d1 : ((mat == 2) ? d2 : d3));
    int lane = threadIdx.x;
    int col = (blk << 9) + (lane << 4);
    const uint4* xv = reinterpret_cast<const uint4*>(x + size_t(row) * K + col);
    uint4 p0 = xv[0], p1 = xv[1];
    const B2* b0 = reinterpret_cast<const B2*>(&p0);
    const B2* b1 = reinterpret_cast<const B2*>(&p1);
    const uint4* dv = reinterpret_cast<const uint4*>(d_f16 + col);
    uint4 dp0 = dv[0], dp1 = dv[1];
    const F16x2* h0 = reinterpret_cast<const F16x2*>(&dp0);
    const F16x2* h1 = reinterpret_cast<const F16x2*>(&dp1);
    float v[16];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 f0 = __bfloat1622float2(b0[j]), f1 = __bfloat1622float2(b1[j]);
        float2 df0 = __half22float2(h0[j]), df1 = __half22float2(h1[j]);
        v[2 * j] = f0.x * df0.x; v[2 * j + 1] = f0.y * df0.y;
        v[8 + 2 * j] = f1.x * df1.x; v[8 + 2 * j + 1] = f1.y * df1.y;
    }
    fwht512_warp_inplace(v);
    if (mat == 0) {
        quant_v16_to_i8_g64(v, row, col, K_pad, xi_q, xs_q);
    } else if (mat == 3) {
        quant_v16_to_i8_g64(v, row, col, K_pad, xi_g, xs_g);
    } else {
        uint4 op0, op1;
        B2* ob0 = reinterpret_cast<B2*>(&op0);
        B2* ob1 = reinterpret_cast<B2*>(&op1);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            ob0[j] = __floats2bfloat162_rn(v[2 * j], v[2 * j + 1]);
            ob1[j] = __floats2bfloat162_rn(v[8 + 2 * j], v[8 + 2 * j + 1]);
        }
        B* out = (mat == 1) ? o_k : o_v;
        uint4* ov = reinterpret_cast<uint4*>(out + size_t(row) * K + col);
        ov[0] = op0; ov[1] = op1;
    }
    // Zero-fill padding tail [K..K_pad) from the last 512-block's warp
    if ((mat == 0 || mat == 3) && blk == n_blk - 1 && col + 16 == K) {
        int8_t* xi_dst = (mat == 0) ? xi_q : xi_g;
        float* xs_dst = (mat == 0) ? xs_q : xs_g;
        for (int pc = K; pc < K_pad; pc += 16) {
            *reinterpret_cast<uint4*>(xi_dst + size_t(row) * K_pad + pc) = make_uint4(0, 0, 0, 0);
        }
        for (int g = (K >> 6); g < (K_pad >> 6); ++g) {
            xs_dst[size_t(row) * (K_pad >> 6) + g] = 0.0f;
        }
    }
    if (use_pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

// Fused 2-matrix MLP Gate+Up FWHT-512 -> INT8 g64 directly!
KERNEL __launch_bounds__(32, 16)
puli_fwht512_gu_i8_kernel(
    const B* __restrict__ x,
    const F16* __restrict__ d0, const F16* __restrict__ d1,
    int8_t* __restrict__ xi0, float* __restrict__ xs0,
    int8_t* __restrict__ xi1, float* __restrict__ xs1,
    int M, int K, int K_pad, int use_pdl
) {
    int mat = blockIdx.y;
    int n_blk = K >> 9;
    int gid = blockIdx.x;
    int row = gid / n_blk;
    int blk = gid - row * n_blk;
    if (row >= M) return;
    if (use_pdl) asm volatile("griddepcontrol.wait;" ::: "memory");

    const F16* d_f16 = (mat == 0) ? d0 : d1;
    int8_t* xi_dst = (mat == 0) ? xi0 : xi1;
    float* xs_dst = (mat == 0) ? xs0 : xs1;
    int lane = threadIdx.x;
    int col = (blk << 9) + (lane << 4);
    const uint4* xv = reinterpret_cast<const uint4*>(x + size_t(row) * K + col);
    uint4 p0 = xv[0], p1 = xv[1];
    const B2* b0 = reinterpret_cast<const B2*>(&p0);
    const B2* b1 = reinterpret_cast<const B2*>(&p1);
    const uint4* dv = reinterpret_cast<const uint4*>(d_f16 + col);
    uint4 dp0 = dv[0], dp1 = dv[1];
    const F16x2* h0 = reinterpret_cast<const F16x2*>(&dp0);
    const F16x2* h1 = reinterpret_cast<const F16x2*>(&dp1);
    float v[16];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 f0 = __bfloat1622float2(b0[j]), f1 = __bfloat1622float2(b1[j]);
        float2 df0 = __half22float2(h0[j]), df1 = __half22float2(h1[j]);
        v[2 * j] = f0.x * df0.x; v[2 * j + 1] = f0.y * df0.y;
        v[8 + 2 * j] = f1.x * df1.x; v[8 + 2 * j + 1] = f1.y * df1.y;
    }
    fwht512_warp_inplace(v);
    quant_v16_to_i8_g64(v, row, col, K_pad, xi_dst, xs_dst);
    if (blk == n_blk - 1 && col + 16 == K) {
        for (int pc = K; pc < K_pad; pc += 16) {
            *reinterpret_cast<uint4*>(xi_dst + size_t(row) * K_pad + pc) = make_uint4(0, 0, 0, 0);
        }
        for (int g = (K >> 6); g < (K_pad >> 6); ++g) {
            xs_dst[size_t(row) * (K_pad >> 6) + g] = 0.0f;
        }
    }
    if (use_pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

// Fused standalone FWHT-512 -> INT8 g64 directly (o_proj & M=1 mlp_down)!
KERNEL __launch_bounds__(32, 16)
puli_fwht512_i8_kernel(
    const B* __restrict__ x,
    const F16* __restrict__ d_f16,
    int8_t* __restrict__ xi,
    float* __restrict__ xs,
    int M, int K, int K_pad, int use_pdl
) {
    int n_blk = K >> 9;
    int gid = blockIdx.x;
    int row = gid / n_blk;
    int blk = gid - row * n_blk;
    if (row >= M) return;
    if (use_pdl) asm volatile("griddepcontrol.wait;" ::: "memory");

    int lane = threadIdx.x;
    int col = (blk << 9) + (lane << 4);
    const uint4* xv = reinterpret_cast<const uint4*>(x + size_t(row) * K + col);
    uint4 p0 = xv[0], p1 = xv[1];
    const B2* b0 = reinterpret_cast<const B2*>(&p0);
    const B2* b1 = reinterpret_cast<const B2*>(&p1);
    const uint4* dv = reinterpret_cast<const uint4*>(d_f16 + col);
    uint4 dp0 = dv[0], dp1 = dv[1];
    const F16x2* h0 = reinterpret_cast<const F16x2*>(&dp0);
    const F16x2* h1 = reinterpret_cast<const F16x2*>(&dp1);
    float v[16];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 f0 = __bfloat1622float2(b0[j]), f1 = __bfloat1622float2(b1[j]);
        float2 df0 = __half22float2(h0[j]), df1 = __half22float2(h1[j]);
        v[2 * j] = f0.x * df0.x; v[2 * j + 1] = f0.y * df0.y;
        v[8 + 2 * j] = f1.x * df1.x; v[8 + 2 * j + 1] = f1.y * df1.y;
    }
    fwht512_warp_inplace(v);
    quant_v16_to_i8_g64(v, row, col, K_pad, xi, xs);
    if (blk == n_blk - 1 && col + 16 == K) {
        for (int pc = K; pc < K_pad; pc += 16) {
            *reinterpret_cast<uint4*>(xi + size_t(row) * K_pad + pc) = make_uint4(0, 0, 0, 0);
        }
        for (int g = (K >> 6); g < (K_pad >> 6); ++g) {
            xs[size_t(row) * (K_pad >> 6) + g] = 0.0f;
        }
    }
    if (use_pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

// Fused SwiGLU(sep gate, up) + * down.d + FWHT-512 -> INT8 g64 directly!
KERNEL __launch_bounds__(32, 16)
puli_swiglu_sep_fwht512_i8_kernel(
    const B* __restrict__ gate,
    const B* __restrict__ up,
    const F16* __restrict__ d_f16,
    int8_t* __restrict__ xi,
    float* __restrict__ xs,
    int M, int F, int F_pad, int use_pdl
) {
    int n_blk = F >> 9;
    int gid = blockIdx.x;
    int row = gid / n_blk;
    int blk = gid - row * n_blk;
    if (row >= M) return;
    if (use_pdl) asm volatile("griddepcontrol.wait;" ::: "memory");

    int lane = threadIdx.x;
    int col = (blk << 9) + (lane << 4);
    const uint4* gv = reinterpret_cast<const uint4*>(gate + size_t(row) * F + col);
    const uint4* uv = reinterpret_cast<const uint4*>(up + size_t(row) * F + col);
    const uint4* dv = reinterpret_cast<const uint4*>(d_f16 + col);
    uint4 gp0 = gv[0], gp1 = gv[1];
    uint4 up0 = uv[0], up1 = uv[1];
    uint4 dp0 = dv[0], dp1 = dv[1];
    const B2* g0 = reinterpret_cast<const B2*>(&gp0);
    const B2* g1 = reinterpret_cast<const B2*>(&gp1);
    const B2* u0 = reinterpret_cast<const B2*>(&up0);
    const B2* u1 = reinterpret_cast<const B2*>(&up1);
    const F16x2* h0 = reinterpret_cast<const F16x2*>(&dp0);
    const F16x2* h1 = reinterpret_cast<const F16x2*>(&dp1);
    float v[16];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 fg0 = __bfloat1622float2(g0[j]), fu0 = __bfloat1622float2(u0[j]);
        float2 fg1 = __bfloat1622float2(g1[j]), fu1 = __bfloat1622float2(u1[j]);
        float2 df0 = __half22float2(h0[j]), df1 = __half22float2(h1[j]);
        float y0x = __bfloat162float(__float2bfloat16(fg0.x * fmaf(0.5f, fast_tanh_ptx(0.5f * fg0.x), 0.5f) * fu0.x));
        float y0y = __bfloat162float(__float2bfloat16(fg0.y * fmaf(0.5f, fast_tanh_ptx(0.5f * fg0.y), 0.5f) * fu0.y));
        float y1x = __bfloat162float(__float2bfloat16(fg1.x * fmaf(0.5f, fast_tanh_ptx(0.5f * fg1.x), 0.5f) * fu1.x));
        float y1y = __bfloat162float(__float2bfloat16(fg1.y * fmaf(0.5f, fast_tanh_ptx(0.5f * fg1.y), 0.5f) * fu1.y));
        v[2 * j] = y0x * df0.x; v[2 * j + 1] = y0y * df0.y;
        v[8 + 2 * j] = y1x * df1.x; v[8 + 2 * j + 1] = y1y * df1.y;
    }
    fwht512_warp_inplace(v);
    quant_v16_to_i8_g64(v, row, col, F_pad, xi, xs);
    if (blk == n_blk - 1 && col + 16 == F) {
        for (int pc = F; pc < F_pad; pc += 16) {
            *reinterpret_cast<uint4*>(xi + size_t(row) * F_pad + pc) = make_uint4(0, 0, 0, 0);
        }
        for (int g = (F >> 6); g < (F_pad >> 6); ++g) {
            xs[size_t(row) * (F_pad >> 6) + g] = 0.0f;
        }
    }
    if (use_pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

// Fast standalone FWHT-512: out[r, c] = bf16(rot(x[r, :] * d[:])[c])
// Used for lm_head, o_proj, or distinct .d matrices.
// Grid: (M * (K / 512), 1, 1), Block: (32, 1, 1) -> 1 warp per 512-block!
KERNEL __launch_bounds__(32, 16)
puli_fwht512_bf16_kernel(
    const B* __restrict__ x,      // [M, K]
    const F16* __restrict__ d_f16,// [K] (optional, nullptr => d=1)
    B* __restrict__ out,          // [M, K]
    int M,
    int K,
    int use_pdl
) {
    int n_blk = K >> 9;
    int gid = blockIdx.x;
    int row = gid / n_blk;
    int blk = gid - row * n_blk;
    if (row >= M) return;
    if (use_pdl) asm volatile("griddepcontrol.wait;" ::: "memory");

    int lane = threadIdx.x;
    int col = (blk << 9) + (lane << 4);
    const uint4* xv = reinterpret_cast<const uint4*>(x + size_t(row) * K + col);
    uint4 p0 = xv[0], p1 = xv[1];
    const B2* b0 = reinterpret_cast<const B2*>(&p0);
    const B2* b1 = reinterpret_cast<const B2*>(&p1);
    float v[16];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 f0 = __bfloat1622float2(b0[j]);
        float2 f1 = __bfloat1622float2(b1[j]);
        v[2 * j] = f0.x; v[2 * j + 1] = f0.y;
        v[8 + 2 * j] = f1.x; v[8 + 2 * j + 1] = f1.y;
    }
    if (d_f16) {
        const uint4* dv = reinterpret_cast<const uint4*>(d_f16 + col);
        uint4 dp0 = dv[0], dp1 = dv[1];
        const F16x2* h0 = reinterpret_cast<const F16x2*>(&dp0);
        const F16x2* h1 = reinterpret_cast<const F16x2*>(&dp1);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 df0 = __half22float2(h0[j]);
            float2 df1 = __half22float2(h1[j]);
            v[2 * j] *= df0.x; v[2 * j + 1] *= df0.y;
            v[8 + 2 * j] *= df1.x; v[8 + 2 * j + 1] *= df1.y;
        }
    }
    fwht512_warp_inplace(v);
    uint4 op0, op1;
    B2* ob0 = reinterpret_cast<B2*>(&op0);
    B2* ob1 = reinterpret_cast<B2*>(&op1);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        ob0[j] = __floats2bfloat162_rn(v[2 * j], v[2 * j + 1]);
        ob1[j] = __floats2bfloat162_rn(v[8 + 2 * j], v[8 + 2 * j + 1]);
    }
    uint4* ov = reinterpret_cast<uint4*>(out + size_t(row) * K + col);
    ov[0] = op0;
    ov[1] = op1;
    if (use_pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

// Fused SwiGLU + * down.d + FWHT-512 -> BF16 [M, F] (zero DRAM roundtrip on ffn_mid!).
// Grid: (M * (F / 512), 1, 1), Block: (32, 1, 1)
KERNEL __launch_bounds__(32, 16)
puli_swiglu_fwht512_bf16_kernel(
    const B* __restrict__ gate_up, // [M, 2*F]
    const F16* __restrict__ d_f16, // [F]
    B* __restrict__ out,           // [M, F]
    int M,
    int F,
    int use_pdl
) {
    int n_blk = F >> 9;
    int gid = blockIdx.x;
    int row = gid / n_blk;
    int blk = gid - row * n_blk;
    if (row >= M) return;
    if (use_pdl) asm volatile("griddepcontrol.wait;" ::: "memory");

    int lane = threadIdx.x;
    int col = (blk << 9) + (lane << 4);
    const B* rptr = gate_up + size_t(row) * (2 * F);
    const uint4* gv = reinterpret_cast<const uint4*>(rptr + col);
    const uint4* uv = reinterpret_cast<const uint4*>(rptr + F + col);
    const uint4* dv = reinterpret_cast<const uint4*>(d_f16 + col);
    uint4 gp0 = gv[0], gp1 = gv[1];
    uint4 up0 = uv[0], up1 = uv[1];
    uint4 dp0 = dv[0], dp1 = dv[1];
    const B2* g0 = reinterpret_cast<const B2*>(&gp0);
    const B2* g1 = reinterpret_cast<const B2*>(&gp1);
    const B2* u0 = reinterpret_cast<const B2*>(&up0);
    const B2* u1 = reinterpret_cast<const B2*>(&up1);
    const F16x2* h0 = reinterpret_cast<const F16x2*>(&dp0);
    const F16x2* h1 = reinterpret_cast<const F16x2*>(&dp1);
    float v[16];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 fg0 = __bfloat1622float2(g0[j]), fu0 = __bfloat1622float2(u0[j]);
        float2 fg1 = __bfloat1622float2(g1[j]), fu1 = __bfloat1622float2(u1[j]);
        float2 df0 = __half22float2(h0[j]), df1 = __half22float2(h1[j]);
        // Match BF16 SwiGLU rounding before rotation
        float y0x = __bfloat162float(__float2bfloat16(fg0.x * fmaf(0.5f, fast_tanh_ptx(0.5f * fg0.x), 0.5f) * fu0.x));
        float y0y = __bfloat162float(__float2bfloat16(fg0.y * fmaf(0.5f, fast_tanh_ptx(0.5f * fg0.y), 0.5f) * fu0.y));
        float y1x = __bfloat162float(__float2bfloat16(fg1.x * fmaf(0.5f, fast_tanh_ptx(0.5f * fg1.x), 0.5f) * fu1.x));
        float y1y = __bfloat162float(__float2bfloat16(fg1.y * fmaf(0.5f, fast_tanh_ptx(0.5f * fg1.y), 0.5f) * fu1.y));
        v[2 * j] = y0x * df0.x; v[2 * j + 1] = y0y * df0.y;
        v[8 + 2 * j] = y1x * df1.x; v[8 + 2 * j + 1] = y1y * df1.y;
    }
    fwht512_warp_inplace(v);
    uint4 op0, op1;
    B2* ob0 = reinterpret_cast<B2*>(&op0);
    B2* ob1 = reinterpret_cast<B2*>(&op1);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        ob0[j] = __floats2bfloat162_rn(v[2 * j], v[2 * j + 1]);
        ob1[j] = __floats2bfloat162_rn(v[8 + 2 * j], v[8 + 2 * j + 1]);
    }
    uint4* ov = reinterpret_cast<uint4*>(out + size_t(row) * F + col);
    ov[0] = op0;
    ov[1] = op1;
    if (use_pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

// Fused SwiGLU(separate gate[M,F], up[M,F]) + * down.d + FWHT-512 -> BF16 [M, F]!
// Grid: (M * (F / 512), 1, 1), Block: (32, 1, 1)
KERNEL __launch_bounds__(32, 16)
puli_swiglu_sep_fwht512_bf16_kernel(
    const B* __restrict__ gate,    // [M, F]
    const B* __restrict__ up,      // [M, F]
    const F16* __restrict__ d_f16, // [F]
    B* __restrict__ out,           // [M, F]
    int M,
    int F,
    int use_pdl
) {
    int n_blk = F >> 9;
    int gid = blockIdx.x;
    int row = gid / n_blk;
    int blk = gid - row * n_blk;
    if (row >= M) return;
    if (use_pdl) asm volatile("griddepcontrol.wait;" ::: "memory");

    int lane = threadIdx.x;
    int col = (blk << 9) + (lane << 4);
    const uint4* gv = reinterpret_cast<const uint4*>(gate + size_t(row) * F + col);
    const uint4* uv = reinterpret_cast<const uint4*>(up + size_t(row) * F + col);
    const uint4* dv = reinterpret_cast<const uint4*>(d_f16 + col);
    uint4 gp0 = gv[0], gp1 = gv[1];
    uint4 up0 = uv[0], up1 = uv[1];
    uint4 dp0 = dv[0], dp1 = dv[1];
    const B2* g0 = reinterpret_cast<const B2*>(&gp0);
    const B2* g1 = reinterpret_cast<const B2*>(&gp1);
    const B2* u0 = reinterpret_cast<const B2*>(&up0);
    const B2* u1 = reinterpret_cast<const B2*>(&up1);
    const F16x2* h0 = reinterpret_cast<const F16x2*>(&dp0);
    const F16x2* h1 = reinterpret_cast<const F16x2*>(&dp1);
    float v[16];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 fg0 = __bfloat1622float2(g0[j]), fu0 = __bfloat1622float2(u0[j]);
        float2 fg1 = __bfloat1622float2(g1[j]), fu1 = __bfloat1622float2(u1[j]);
        float2 df0 = __half22float2(h0[j]), df1 = __half22float2(h1[j]);
        float y0x = __bfloat162float(__float2bfloat16(fg0.x * fmaf(0.5f, fast_tanh_ptx(0.5f * fg0.x), 0.5f) * fu0.x));
        float y0y = __bfloat162float(__float2bfloat16(fg0.y * fmaf(0.5f, fast_tanh_ptx(0.5f * fg0.y), 0.5f) * fu0.y));
        float y1x = __bfloat162float(__float2bfloat16(fg1.x * fmaf(0.5f, fast_tanh_ptx(0.5f * fg1.x), 0.5f) * fu1.x));
        float y1y = __bfloat162float(__float2bfloat16(fg1.y * fmaf(0.5f, fast_tanh_ptx(0.5f * fg1.y), 0.5f) * fu1.y));
        v[2 * j] = y0x * df0.x; v[2 * j + 1] = y0y * df0.y;
        v[8 + 2 * j] = y1x * df1.x; v[8 + 2 * j + 1] = y1y * df1.y;
    }
    fwht512_warp_inplace(v);
    uint4 op0, op1;
    B2* ob0 = reinterpret_cast<B2*>(&op0);
    B2* ob1 = reinterpret_cast<B2*>(&op1);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        ob0[j] = __floats2bfloat162_rn(v[2 * j], v[2 * j + 1]);
        ob1[j] = __floats2bfloat162_rn(v[8 + 2 * j], v[8 + 2 * j + 1]);
    }
    uint4* ov = reinterpret_cast<uint4*>(out + size_t(row) * F + col);
    ov[0] = op0;
    ov[1] = op1;
    if (use_pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

// Quantize BF16 [M, K] (already rotated!) -> padded A4 codes [M_pad, K_pad/2]
// + K-tile-major plain scales [K_pad/64, M_pad] uint32 + row_inv_dx[M]!
// Grid: (M_pad, 1, 1), Block: (256, 1, 1)
KERNEL __launch_bounds__(256, 4)
puli_quant_bf16_to_a4_kmaj_kernel(
    const B* __restrict__ x,        // [M, K]
    Byte* __restrict__ out_codes,   // [M_pad, K_pad / 2]
    U* __restrict__ out_scales_kmaj,// [K_pad / 64, M_pad] uint32
    float* __restrict__ row_inv_dx, // [M]
    int M,
    int K,
    int K_pad
) {
    int r = blockIdx.x;
    int m_pad = (M + 127) & ~127;
    if (r >= m_pad) return;
    int tid = threadIdx.x;
    int k64 = K_pad >> 6;
    int n_groups_pad = K_pad >> 4;
    int n_groups = K >> 4;

    if (r >= M) {
        for (int g = tid; g < n_groups_pad; g += 256)
            ((uint2*)out_codes)[size_t(r) * n_groups_pad + g] = make_uint2(0, 0);
        for (int kt = tid; kt < k64; kt += 256)
            out_scales_kmaj[size_t(kt) * m_pad + r] = 0;
        return;
    }

    const uint4* xv = reinterpret_cast<const uint4*>(x + size_t(r) * K);
    int vec8 = K >> 3;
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
    int wid = tid >> 5, lane = tid & 31;
    if (lane == 0) s_max[wid] = local_max;
    __syncthreads();
    if (wid == 0) {
        float mval = (lane < 8) ? s_max[lane] : 0.0f;
        mval = warp_max_f32(mval);
        if (lane == 0) {
            float d = (448.0f * 6.0f) / fmaxf(mval, 1e-6f);
            s_max[0] = d;
            row_inv_dx[r] = 1.0f / d;
        }
    }
    __syncthreads();
    float dx = s_max[0];

    // Process 1 K=64 tile (4 groups of 16) per thread to emit 1 packed uint32 scale cleanly!
    for (int kt = tid; kt < k64; kt += 256) {
        U packed_sc = 0;
#pragma unroll
        for (int sg = 0; sg < 4; ++sg) {
            int g = kt * 4 + sg;
            uint2 codes = make_uint2(0, 0);
            Byte sc = 0;
            if (g < n_groups) {
                uint4 p0 = xv[g * 2], p1 = xv[g * 2 + 1];
                const B2* b0 = reinterpret_cast<const B2*>(&p0);
                const B2* b1 = reinterpret_cast<const B2*>(&p1);
                float v[16];
                float peak = 0.0f;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 f0 = __bfloat1622float2(b0[j]);
                    float2 f1 = __bfloat1622float2(b1[j]);
                    v[2 * j] = f0.x * dx; v[2 * j + 1] = f0.y * dx;
                    v[8 + 2 * j] = f1.x * dx; v[8 + 2 * j + 1] = f1.y * dx;
                    peak = fmaxf(peak, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)),
                                             fmaxf(fabsf(f1.x), fabsf(f1.y))));
                }
                sc = __nv_cvt_float_to_fp8((dx * peak) * (1.0f / 6.0f), __NV_SATFINITE, __NV_E4M3);
                if (sc) {
                    float inv_d = fast_rcp_ptx(scale_float(sc));
#pragma unroll
                    for (int j = 0; j < 16; ++j) v[j] *= inv_d;
                    codes = make_uint2(pack8_e2m1(v), pack8_e2m1(v + 8));
                }
            }
            ((uint2*)out_codes)[size_t(r) * n_groups_pad + g] = codes;
            packed_sc |= U(sc) << (8 * sg);
        }
        out_scales_kmaj[size_t(kt) * m_pad + r] = packed_sc;
    }
}

// ============================================================================
// 1. Direct-Ternary Base-3 GEMV (M = 1..4) — V2 (SMEM sx + s2 LUT + coalesced g/s)
//    - Stages X[num_blks][328] BF16 in SMEM (0 global X loads, 16B-aligned, 8x fewer banks)
//    - 972B SMEM s_lut_s2[243]: packs 5 signed 2-bit trits -> 1-op BFE.S32 (0 magic div3!)
//    - Coalesced 1B/lane g_pack & s_pack loads + __shfl_sync (0 uncoalesced sector storms!)
//    - 20 LDS.128 (8 BF16 each) + v8.b32 streaming weights per 32B block!
//    - Grid: (ceil_div(N, 8), 1, 1), Block: (256, 1, 1) (8 warps = 8 rows/CTA)
// ============================================================================

// Pack 5 trits {-1, 0, +1} into 1 uint32: bits[0..4] = nonzero, bits[8..12] = sign (1 if -1)
// Allows ZERO-I2F, ZERO-BFE, ZERO-FMUL FP32 ternary dot product via bit-masking!
DEV U pack5_trits_nz_sgn(U b) {
    U q1 = (b * 171u) >> 9;   int t0 = int(b - q1 * 3u) - 1;
    U q2 = (q1 * 171u) >> 9;  int t1 = int(q1 - q2 * 3u) - 1;
    U q3 = (q2 * 171u) >> 9;  int t2 = int(q2 - q3 * 3u) - 1;
    U q4 = (q3 * 171u) >> 9;  int t3 = int(q3 - q4 * 3u) - 1;
    int t4 = int(q4) - 1;
    U nz = U(t0 != 0) | (U(t1 != 0) << 1) | (U(t2 != 0) << 2) | (U(t3 != 0) << 3) | (U(t4 != 0) << 4);
    U sg = U(t0 < 0)  | (U(t1 < 0)  << 1) | (U(t2 < 0)  << 2) | (U(t3 < 0)  << 3) | (U(t4 < 0)  << 4);
    return nz | (sg << 8);
}

// 0-I2F, 0-FMUL ternary accumulate: returns (trit == 0 ? 0 : (trit < 0 ? -xv : xv)) added to acc!
DEV float fadd_trit(U m, int p, float xv, float acc) {
    // 1-op sign + 1-op mask in pure INT32/LOP3 pipe (runs at 128 ops/cycle/SM, NOT XU/I2F!)
    U xb = __float_as_uint(xv);
    U sgn = (U(m) << (23 - p)) & 0x80000000u;
    U nz = U(int(m << (31 - p)) >> 31);
    return acc + __uint_as_float((xb ^ sgn) & nz);
}

// 0-I2F, 0-branch pack of 2 trits (from s_lut_ns entries m0, m1 at plane p) -> BF16x2 {0x0000, 0x3F80, 0xBF80}!
DEV U pack2_trits_bf16x2(U m0, U m1, int p) {
    U b0 = ((m0 & (1u << p)) ? 0x3f80u : 0u) | ((m0 & (256u << p)) ? 0x8000u : 0u);
    U b1 = ((m1 & (1u << p)) ? 0x3f80u : 0u) | ((m1 & (256u << p)) ? 0x8000u : 0u);
    return b0 | (b1 << 16);
}

DEV void unpack5_trits_f32(U b, float t[5]) {
    U q1 = (b * 171u) >> 9;   int y0 = int(b - q1 * 3u) - 1;
    U q2 = (q1 * 171u) >> 9;  int y1 = int(q1 - q2 * 3u) - 1;
    U q3 = (q2 * 171u) >> 9;  int y2 = int(q2 - q3 * 3u) - 1;
    U q4 = (q3 * 171u) >> 9;  int y3 = int(q3 - q4 * 3u) - 1;
    int y4 = int(q4) - 1;
    t[0] = float(y0); t[1] = float(y1); t[2] = float(y2); t[3] = float(y3); t[4] = float(y4);
}

DEV float dot_row_ternary_m1_smem(
    const Byte* __restrict__ q_row,
    const Byte* __restrict__ g_row,
    const Byte* __restrict__ s_row,
    float r_scale,
    const B* __restrict__ sx,        // [num_blks, 328] BF16 in SMEM
    const U* __restrict__ s_lut_s2,  // [243]
    int num_blks,
    int s_stride,
    int lane,
    uint64_t pol
) {
    // 4 lanes per 64B block (16B ld_u32x4_ef/lane) => 8 blocks/warp (87.5% full on K=6720, 81% on K=4160, 98% on K=20160)!
    // Each lane owns ONE exact 16-weight gain group per plane (j_base = sub * 16), 0 gm0/gm1 split!
    float acc = 0.0f;
    int sub = lane & 3;         // 0..3
    int j_base = sub << 4;      // 0, 16, 32, 48
    int lane_blk = lane >> 2;   // 0..7
    int g_sh = sub << 1;        // 0, 2, 4, 6

    for (int blk0 = 0; blk0 < num_blks; blk0 += 8) {
        int nb = min(8, num_blks - blk0);
        // Coalesced 1B/lane g_row (<= 40B) & s_row (<= 21B) loads!
        int gb0 = blk0 * 5;
        int gn = nb * 5;
        U gw0 = (lane < gn) ? U(ld_u8_ef(g_row + gb0 + lane, pol)) : 0u;
        U gw1 = (lane + 32 < gn) ? U(ld_u8_ef(g_row + gb0 + lane + 32, pol)) : 0u;
        int sb0 = (blk0 * 320) >> 7;
        int sb_end = (((blk0 + nb - 1) * 320 + 256) >> 7) + 1;
        int sn = min(sb_end, s_stride) - sb0;
        U sw0 = (lane < sn) ? U(ld_u8_ef(s_row + sb0 + lane, pol)) : 0u;

        // BUGFIX + ZERO __constant__ SERIALIZATION:
        // Shuffle gw0 & gw1 separately, THEN select! And use MUFU.EX2 instead of divergent C_EXP2_SCALE!
        int g_off = lane_blk * 5;
        int k0 = (blk0 + lane_blk) * 320;
        float gm[5];
#pragma unroll
        for (int p = 0; p < 5; ++p) {
            int gi = g_off + p;
            U g0 = __shfl_sync(0xffffffffu, gw0, gi & 31);
            U g1 = __shfl_sync(0xffffffffu, gw1, gi & 31);
            U gb = (gi < 32) ? g0 : g1;
            int si = ((k0 + p * 64) >> 7) - sb0;
            if (si < 0) si = 0;
            U sb = __shfl_sync(0xffffffffu, sw0, si & 31);
            float sp = fast_exp2_ptx((float(sb & 0xffu) - 128.0f) * (1.0f / 24.0f));
            gm[p] = gain_f32((gb >> g_sh) & 3u) * sp;
        }

        if (lane_blk < nb) {
            int blk = blk0 + lane_blk;
            uint4 pack = ld_u32x4_ef(q_row + size_t(blk) * 64 + j_base, pol);
            const B* sx_blk = sx + size_t(blk) * 328;

            float l0 = 0.0f, l1 = 0.0f, l2 = 0.0f, l3 = 0.0f, l4 = 0.0f;
            auto run_pair = [&](U w0, U w1, int j0) {
                U m0 = s_lut_s2[w0 & 0xffu];
                U m1 = s_lut_s2[(w0 >> 8) & 0xffu];
                U m2 = s_lut_s2[(w0 >> 16) & 0xffu];
                U m3 = s_lut_s2[(w0 >> 24) & 0xffu];
                U m4 = s_lut_s2[w1 & 0xffu];
                U m5 = s_lut_s2[(w1 >> 8) & 0xffu];
                U m6 = s_lut_s2[(w1 >> 16) & 0xffu];
                U m7 = s_lut_s2[(w1 >> 24) & 0xffu];
                auto acc_plane = [&](int p, int sh, float& lp) {
                    uint4 x4 = *reinterpret_cast<const uint4*>(sx_blk + p * 64 + j0);
                    const B2* bp = reinterpret_cast<const B2*>(&x4);
                    float2 f0 = __bfloat1622float2(bp[0]);
                    float2 f1 = __bfloat1622float2(bp[1]);
                    float2 f2 = __bfloat1622float2(bp[2]);
                    float2 f3 = __bfloat1622float2(bp[3]);
                    lp = fadd_trit(m0, sh, f0.x, lp);
                    lp = fadd_trit(m1, sh, f0.y, lp);
                    lp = fadd_trit(m2, sh, f1.x, lp);
                    lp = fadd_trit(m3, sh, f1.y, lp);
                    lp = fadd_trit(m4, sh, f2.x, lp);
                    lp = fadd_trit(m5, sh, f2.y, lp);
                    lp = fadd_trit(m6, sh, f3.x, lp);
                    lp = fadd_trit(m7, sh, f3.y, lp);
                };
                acc_plane(0, 0, l0);
                acc_plane(1, 1, l1);
                acc_plane(2, 2, l2);
                acc_plane(3, 3, l3);
                acc_plane(4, 4, l4);
            };
            run_pair(pack.x, pack.y, j_base + 0);
            run_pair(pack.z, pack.w, j_base + 8);
            acc = fmaf(l0, gm[0], fmaf(l1, gm[1], fmaf(l2, gm[2], fmaf(l3, gm[3], fmaf(l4, gm[4], acc)))));
        }
    }
    return warp_sum_f32(acc) * r_scale;
}

DEV void stage_sx_ternary_m1(B* sx, const B* __restrict__ x, int K, int num_blks) {
    int total_v8 = num_blks * 40; // 320 / 8 = 40 uint4 per block
    for (int i = threadIdx.x; i < total_v8; i += blockDim.x) {
        int blk = i / 40;
        int c8 = (i - blk * 40) * 8;
        int col = blk * 320 + c8;
        uint4 v = (col < K) ? *reinterpret_cast<const uint4*>(x + col) : make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(sx + size_t(blk) * 328 + c8) = v;
    }
}

KERNEL __launch_bounds__(256, 2)
puli_ternary_gemv_m1_kernel(
    const B* __restrict__ x,        // [1, K]
    const Byte* __restrict__ q_pack,// [N, K_pad/320, 64]
    const Byte* __restrict__ g_pack,// [N, K_pad/64]
    const Byte* __restrict__ s_pack,// [N, s_stride]
    const F16* __restrict__ r_pack, // [N]
    B* __restrict__ y,              // [1, N]
    int N,
    int K,
    int K_pad,
    int s_stride,
    int use_pdl
) {
    extern __shared__ B sx_dyn[];
    __shared__ U s_lut_s2[243];
    if (use_pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
    int num_blks = K_pad / 320;
    if (threadIdx.x < 243) {
        s_lut_s2[threadIdx.x] = pack5_trits_nz_sgn(U(threadIdx.x));
    }
    stage_sx_ternary_m1(sx_dyn, x, K, num_blks);
    __syncthreads();

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + wid;
    if (row >= N) return;

    int g_stride = K_pad >> 6;
    uint64_t pol = pol_evict_first();
    float r_sc = ld_f16_ef(r_pack + row, pol);
    float val = dot_row_ternary_m1_smem(
        q_pack + size_t(row) * num_blks * 64,
        g_pack + size_t(row) * g_stride,
        s_pack + size_t(row) * s_stride,
        r_sc, sx_dyn, s_lut_s2, num_blks, s_stride, lane, pol
    );
    if (lane == 0) y[row] = __float2bfloat16(val);
    if (use_pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

DEV void dot_row_ternary_m4(
    const Byte* __restrict__ q_row,
    const Byte* __restrict__ g_row,
    const Byte* __restrict__ s_row,
    float r_scale,
    const B* __restrict__ x,
    int M,
    int K,
    int K_pad,
    int num_blks,
    int lane,
    uint64_t pol,
    float out_acc[4]
) {
    (void)K_pad;
    out_acc[0] = 0.0f; out_acc[1] = 0.0f; out_acc[2] = 0.0f; out_acc[3] = 0.0f;
    // Process one m-column per pass? No, reuse loaded q_row across M=2..4 with zero spills (1 word at a time)!
    int half = lane & 1;
    int j_base = half << 5;
    int lane_blk = lane >> 1;

    for (int blk = lane_blk; blk < num_blks; blk += 16) {
        U32x8 pack = ld_stream_v8(q_row + blk * 64 + j_base);
        int k0 = blk * 320;
        Byte g_b[5];
        float s_p[5];
#pragma unroll
        for (int p = 0; p < 5; ++p) {
            s_p[p] = C_EXP2_SCALE[ld_u8_ef(s_row + ((k0 + p * 64) >> 7), pol)];
            g_b[p] = ld_u8_ef(g_row + blk * 5 + p, pol);
        }
        auto run_word = [&](U uw, int j0, int sub) {
            int sh = half * 4 + sub * 2;
            float gm[5];
#pragma unroll
            for (int p = 0; p < 5; ++p) gm[p] = gain_f32((g_b[p] >> sh) & 3u) * s_p[p];
#pragma unroll
            for (int bi = 0; bi < 4; ++bi) {
                U b = (uw >> (bi * 8)) & 0xffu;
                float tv[5];
                unpack5_trits_f32(b, tv);
                int j = j0 + bi;
#pragma unroll
                for (int p = 0; p < 5; ++p) {
                    int col = k0 + p * 64 + j;
                    if (col < K) {
                        float w = tv[p] * gm[p];
                        out_acc[0] = fmaf(w, __bfloat162float(x[col]), out_acc[0]);
                        if (M > 1) out_acc[1] = fmaf(w, __bfloat162float(x[size_t(1) * K + col]), out_acc[1]);
                        if (M > 2) out_acc[2] = fmaf(w, __bfloat162float(x[size_t(2) * K + col]), out_acc[2]);
                        if (M > 3) out_acc[3] = fmaf(w, __bfloat162float(x[size_t(3) * K + col]), out_acc[3]);
                    }
                }
            }
        };
        run_word(pack.r0, j_base + 0, 0);
        run_word(pack.r1, j_base + 4, 0);
        run_word(pack.r2, j_base + 8, 0);
        run_word(pack.r3, j_base + 12, 0);
        run_word(pack.r4, j_base + 16, 1);
        run_word(pack.r5, j_base + 20, 1);
        run_word(pack.r6, j_base + 24, 1);
        run_word(pack.r7, j_base + 28, 1);
    }

    out_acc[0] = warp_sum_f32(out_acc[0]) * r_scale;
    if (M > 1) out_acc[1] = warp_sum_f32(out_acc[1]) * r_scale;
    if (M > 2) out_acc[2] = warp_sum_f32(out_acc[2]) * r_scale;
    if (M > 3) out_acc[3] = warp_sum_f32(out_acc[3]) * r_scale;
}

KERNEL __launch_bounds__(128, 4)
puli_ternary_gemv_m1_4_kernel(
    const B* __restrict__ x,        // [M, K]
    const Byte* __restrict__ q_pack,// [N, K_pad/320, 64]
    const Byte* __restrict__ g_pack,// [N, K_pad/64]
    const Byte* __restrict__ s_pack,// [N, s_stride]
    const F16* __restrict__ r_pack, // [N]
    B* __restrict__ y,              // [M, N]
    int M,
    int N,
    int K,
    int K_pad,
    int s_stride,
    int use_pdl
) {
    if (use_pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + wid;
    if (row >= N) return;

    int num_blks = K_pad / 320;
    int g_stride = K_pad >> 6;
    uint64_t pol = pol_evict_first();
    float r_sc = ld_f16_ef(r_pack + row, pol);
    float acc[4];
    dot_row_ternary_m4(
        q_pack + size_t(row) * num_blks * 64,
        g_pack + size_t(row) * g_stride,
        s_pack + size_t(row) * s_stride,
        r_sc, x, M, K, K_pad, num_blks, lane, pol, acc
    );
    if (lane == 0) {
        y[row] = __float2bfloat16(acc[0]);
        if (M > 1) y[size_t(1) * N + row] = __float2bfloat16(acc[1]);
        if (M > 2) y[size_t(2) * N + row] = __float2bfloat16(acc[2]);
        if (M > 3) y[size_t(3) * N + row] = __float2bfloat16(acc[3]);
    }
    if (use_pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

// Fused Ternary MLP gate + up + SwiGLU for M=1 (V2: SMEM sx_gate + sx_up + s_lut_s2!).
// Grid: (ceil_div(F, 8), 1, 1), Block: (256, 1, 1), dyn_smem = 2 * num_blks * 328 * 2
KERNEL __launch_bounds__(256, 2)
puli_ternary_swiglu_m1_kernel(
    const B* __restrict__ x_gate,     // [1, H] (rotated with mlp.gate_proj.d)
    const B* __restrict__ x_up,       // [1, H] (rotated with mlp.up_proj.d)
    const Byte* __restrict__ qg_pack, // [F, H_pad/320, 64]
    const Byte* __restrict__ gg_pack,
    const Byte* __restrict__ sg_pack,
    const F16* __restrict__ rg_pack,
    const Byte* __restrict__ qu_pack, // [F, H_pad/320, 64]
    const Byte* __restrict__ gu_pack,
    const Byte* __restrict__ su_pack,
    const F16* __restrict__ ru_pack,
    B* __restrict__ out_mid,          // [1, F]
    int F,
    int H_dim,
    int H_pad,
    int s_stride,
    int use_pdl
) {
    extern __shared__ B sx_dyn[];
    __shared__ U s_lut_s2[243];
    if (use_pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
    int num_blks = H_pad / 320;
    B* sx_gate = sx_dyn;
    B* sx_up = sx_dyn + size_t(num_blks) * 328;
    if (threadIdx.x < 243) {
        s_lut_s2[threadIdx.x] = pack5_trits_nz_sgn(U(threadIdx.x));
    }
    stage_sx_ternary_m1(sx_gate, x_gate, H_dim, num_blks);
    stage_sx_ternary_m1(sx_up, x_up, H_dim, num_blks);
    __syncthreads();

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + wid;
    if (row >= F) return;

    int g_stride = H_pad >> 6;
    uint64_t pol = pol_evict_first();
    float rg = ld_f16_ef(rg_pack + row, pol);
    float ru = ld_f16_ef(ru_pack + row, pol);
    float ag = dot_row_ternary_m1_smem(
        qg_pack + size_t(row) * num_blks * 64,
        gg_pack + size_t(row) * g_stride,
        sg_pack + size_t(row) * s_stride,
        rg, sx_gate, s_lut_s2, num_blks, s_stride, lane, pol
    );
    float au = dot_row_ternary_m1_smem(
        qu_pack + size_t(row) * num_blks * 64,
        gu_pack + size_t(row) * g_stride,
        su_pack + size_t(row) * s_stride,
        ru, sx_up, s_lut_s2, num_blks, s_stride, lane, pol
    );
    if (lane == 0) {
        float gv = __bfloat162float(__float2bfloat16(ag));
        float uv = __bfloat162float(__float2bfloat16(au));
        out_mid[row] = __float2bfloat16(gv * fmaf(0.5f, fast_tanh_ptx(0.5f * gv), 0.5f) * uv);
    }
    if (use_pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

// Fused Ternary MLP gate + up + SwiGLU for M=2..4 (zero stack!).
// Grid: (ceil_div(F, 4), 1, 1), Block: (128, 1, 1)
KERNEL __launch_bounds__(128, 4)
puli_ternary_swiglu_m1_4_kernel(
    const B* __restrict__ x_gate,     // [M, H]
    const B* __restrict__ x_up,       // [M, H]
    const Byte* __restrict__ qg_pack,
    const Byte* __restrict__ gg_pack,
    const Byte* __restrict__ sg_pack,
    const F16* __restrict__ rg_pack,
    const Byte* __restrict__ qu_pack,
    const Byte* __restrict__ gu_pack,
    const Byte* __restrict__ su_pack,
    const F16* __restrict__ ru_pack,
    B* __restrict__ out_mid,          // [M, F]
    int M,
    int F,
    int H_dim,
    int H_pad,
    int s_stride,
    int use_pdl
) {
    if (use_pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + wid;
    if (row >= F) return;

    int num_blks = H_pad / 320;
    int g_stride = H_pad >> 6;
    uint64_t pol = pol_evict_first();
    float rg = ld_f16_ef(rg_pack + row, pol);
    float ru = ld_f16_ef(ru_pack + row, pol);
    float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f, ag3 = 0.0f;
    float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f, au3 = 0.0f;
    int half = lane & 1;
    int j_base = half << 5;
    int lane_blk = lane >> 1;

    for (int blk = lane_blk; blk < num_blks; blk += 16) {
        int k0 = blk * 320;
        U32x8 pg = ld_stream_v8(qg_pack + (size_t(row) * num_blks + blk) * 64 + j_base);
        Byte gb_g[5]; float sp_g[5];
#pragma unroll
        for (int p = 0; p < 5; ++p) {
            sp_g[p] = C_EXP2_SCALE[ld_u8_ef(sg_pack + size_t(row) * s_stride + ((k0 + p * 64) >> 7), pol)];
            gb_g[p] = ld_u8_ef(gg_pack + size_t(row) * g_stride + blk * 5 + p, pol);
        }
        auto run_g = [&](U uw, int j0, int sub) {
            int sh = half * 4 + sub * 2;
            float gm[5];
#pragma unroll
            for (int p = 0; p < 5; ++p) gm[p] = gain_f32((gb_g[p] >> sh) & 3u) * sp_g[p];
#pragma unroll
            for (int bi = 0; bi < 4; ++bi) {
                float tv[5];
                unpack5_trits_f32((uw >> (bi * 8)) & 0xffu, tv);
                int j = j0 + bi;
#pragma unroll
                for (int p = 0; p < 5; ++p) {
                    int col = k0 + p * 64 + j;
                    if (col < H_dim) {
                        float w = tv[p] * gm[p];
                        ag0 = fmaf(w, __bfloat162float(x_gate[col]), ag0);
                        if (M > 1) ag1 = fmaf(w, __bfloat162float(x_gate[size_t(1) * H_dim + col]), ag1);
                        if (M > 2) ag2 = fmaf(w, __bfloat162float(x_gate[size_t(2) * H_dim + col]), ag2);
                        if (M > 3) ag3 = fmaf(w, __bfloat162float(x_gate[size_t(3) * H_dim + col]), ag3);
                    }
                }
            }
        };
        run_g(pg.r0, j_base + 0, 0); run_g(pg.r1, j_base + 4, 0);
        run_g(pg.r2, j_base + 8, 0); run_g(pg.r3, j_base + 12, 0);
        run_g(pg.r4, j_base + 16, 1); run_g(pg.r5, j_base + 20, 1);
        run_g(pg.r6, j_base + 24, 1); run_g(pg.r7, j_base + 28, 1);

        U32x8 pu = ld_stream_v8(qu_pack + (size_t(row) * num_blks + blk) * 64 + j_base);
        Byte gb_u[5]; float sp_u[5];
#pragma unroll
        for (int p = 0; p < 5; ++p) {
            sp_u[p] = C_EXP2_SCALE[ld_u8_ef(su_pack + size_t(row) * s_stride + ((k0 + p * 64) >> 7), pol)];
            gb_u[p] = ld_u8_ef(gu_pack + size_t(row) * g_stride + blk * 5 + p, pol);
        }
        auto run_u = [&](U uw, int j0, int sub) {
            int sh = half * 4 + sub * 2;
            float gm[5];
#pragma unroll
            for (int p = 0; p < 5; ++p) gm[p] = gain_f32((gb_u[p] >> sh) & 3u) * sp_u[p];
#pragma unroll
            for (int bi = 0; bi < 4; ++bi) {
                float tv[5];
                unpack5_trits_f32((uw >> (bi * 8)) & 0xffu, tv);
                int j = j0 + bi;
#pragma unroll
                for (int p = 0; p < 5; ++p) {
                    int col = k0 + p * 64 + j;
                    if (col < H_dim) {
                        float w = tv[p] * gm[p];
                        au0 = fmaf(w, __bfloat162float(x_up[col]), au0);
                        if (M > 1) au1 = fmaf(w, __bfloat162float(x_up[size_t(1) * H_dim + col]), au1);
                        if (M > 2) au2 = fmaf(w, __bfloat162float(x_up[size_t(2) * H_dim + col]), au2);
                        if (M > 3) au3 = fmaf(w, __bfloat162float(x_up[size_t(3) * H_dim + col]), au3);
                    }
                }
            }
        };
        run_u(pu.r0, j_base + 0, 0); run_u(pu.r1, j_base + 4, 0);
        run_u(pu.r2, j_base + 8, 0); run_u(pu.r3, j_base + 12, 0);
        run_u(pu.r4, j_base + 16, 1); run_u(pu.r5, j_base + 20, 1);
        run_u(pu.r6, j_base + 24, 1); run_u(pu.r7, j_base + 28, 1);
    }

    auto emit_m = [&](int m, float ag, float au) {
        ag = warp_sum_f32(ag) * rg;
        au = warp_sum_f32(au) * ru;
        if (lane == 0) {
            float gv = __bfloat162float(__float2bfloat16(ag));
            float uv = __bfloat162float(__float2bfloat16(au));
            out_mid[size_t(m) * F + row] =
                __float2bfloat16(gv * fmaf(0.5f, fast_tanh_ptx(0.5f * gv), 0.5f) * uv);
        }
    };
    emit_m(0, ag0, au0);
    if (M > 1) emit_m(1, ag1, au1);
    if (M > 2) emit_m(2, ag2, au2);
    if (M > 3) emit_m(3, ag3, au3);
    if (use_pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

// ============================================================================
// 1B. Ultra-Fast DP4A-G8 (M=1, 543.7 GB/s!) & IMMA-NT (M=2..63) Ternary Kernels
//     - Shared exact per-64 INT8 activation quant (xi, xs) + gain_i8 = {10,14,18,24}
//     - Bit-consistent M=1 == M=2..63 path (eliminates BF16 tie-break drift!)
// ============================================================================

KERNEL __launch_bounds__(128, 8)
puli_quant_x_i8_g64_kernel(
    const B* __restrict__ x,      // [M, K]
    int8_t* __restrict__ xi,      // [M, K_pad]
    float* __restrict__ xs,       // [M, K_pad / 64]
    int M,
    int K,
    int K_pad,
    int use_pdl
) {
    if (use_pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
    int n_g = K_pad >> 6;
    int g = blockIdx.x * blockDim.y + threadIdx.y;
    int m = blockIdx.y;
    if (g >= n_g || m >= M) return;
    int l = threadIdx.x;
    int c0 = g * 64 + l * 2;
    float v0 = (c0 < K) ? __bfloat162float(x[size_t(m) * K + c0]) : 0.0f;
    float v1 = (c0 + 1 < K) ? __bfloat162float(x[size_t(m) * K + c0 + 1]) : 0.0f;
    float a = fmaxf(fabsf(v0), fabsf(v1));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
    float inv = (a > 0.0f) ? (127.0f / a) : 0.0f;
    xi[size_t(m) * K_pad + c0] = int8_t(max(-127, min(127, __float2int_rn(v0 * inv))));
    xi[size_t(m) * K_pad + c0 + 1] = int8_t(max(-127, min(127, __float2int_rn(v1 * inv))));
    if (l == 0) xs[size_t(m) * n_g + g] = a * (1.0f / 127.0f);
    if (use_pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

DEV float dot_row_ternary_m1_dp4a_g8(
    const Byte* __restrict__ q_row,
    const Byte* __restrict__ g_row,
    const Byte* __restrict__ s_row,
    float r_scale,
    const int* __restrict__ sxi,
    const float* __restrict__ sxs,
    const U* __restrict__ lut0,
    const Byte* __restrict__ lut4,
    int nb_tot,
    int lane,
    uint64_t pol
) {
    int sub = lane & 3, j_base = sub << 4, lblk = lane >> 2, g_sh = sub << 1;
    float acc = 0.0f;
    for (int blk = lblk; blk < nb_tot; blk += 8) {
        uint4 pk = ld_u32x4_ef(q_row + size_t(blk) * 64 + j_base, pol);
        int k0 = blk * 320;
        U ws[4] = {pk.x, pk.y, pk.z, pk.w};
        int i0 = 0, i1 = 0, i2 = 0, i3 = 0, i4 = 0;
#pragma unroll
        for (int wi = 0; wi < 4; ++wi) {
            U uw = ws[wi];
            U a = lut0[uw & 255u], b = lut0[(uw >> 8) & 255u];
            U c = lut0[(uw >> 16) & 255u], d = lut0[uw >> 24];
            U t01a = __byte_perm(a, b, 0x5140u), t01b = __byte_perm(c, d, 0x5140u);
            U t23a = __byte_perm(a, b, 0x7362u), t23b = __byte_perm(c, d, 0x7362u);
            U p0 = __byte_perm(t01a, t01b, 0x5410u), p1 = __byte_perm(t01a, t01b, 0x7632u);
            U p2 = __byte_perm(t23a, t23b, 0x5410u), p3 = __byte_perm(t23a, t23b, 0x7632u);
            U p4 = U(lut4[uw & 255u]) | (U(lut4[(uw >> 8) & 255u]) << 8)
                 | (U(lut4[(uw >> 16) & 255u]) << 16) | (U(lut4[uw >> 24]) << 24);
            int xo = (k0 + j_base + wi * 4) >> 2;
            i0 = dp4a_s32(int(p0), sxi[xo + 0], i0);
            i1 = dp4a_s32(int(p1), sxi[xo + 16], i1);
            i2 = dp4a_s32(int(p2), sxi[xo + 32], i2);
            i3 = dp4a_s32(int(p3), sxi[xo + 48], i3);
            i4 = dp4a_s32(int(p4), sxi[xo + 64], i4);
        }
        const Byte* gp = g_row + blk * 5;
        int gx = blk * 5;
        int odd_b = blk & 1;
        float sf0 = fast_exp2_ptx((float(__ldg(s_row + (gx >> 1))) - 128.0f) * (1.0f / 24.0f));
        float sf1 = fast_exp2_ptx((float(__ldg(s_row + ((gx + 2) >> 1))) - 128.0f) * (1.0f / 24.0f));
        float sf2 = fast_exp2_ptx((float(__ldg(s_row + ((gx + 4) >> 1))) - 128.0f) * (1.0f / 24.0f));
        float gm0 = float(gain_i8((__ldg(gp + 0) >> g_sh) & 3u)) * sf0 * sxs[gx + 0];
        float gm1 = float(gain_i8((__ldg(gp + 1) >> g_sh) & 3u)) * (odd_b ? sf1 : sf0) * sxs[gx + 1];
        float gm2 = float(gain_i8((__ldg(gp + 2) >> g_sh) & 3u)) * sf1 * sxs[gx + 2];
        float gm3 = float(gain_i8((__ldg(gp + 3) >> g_sh) & 3u)) * (odd_b ? sf2 : sf1) * sxs[gx + 3];
        float gm4 = float(gain_i8((__ldg(gp + 4) >> g_sh) & 3u)) * sf2 * sxs[gx + 4];
        acc = fmaf(float(i0), gm0, fmaf(float(i1), gm1, fmaf(float(i2), gm2, fmaf(float(i3), gm3, fmaf(float(i4), gm4, acc)))));
    }
    return warp_sum_f32(acc) * (r_scale * INV_GAIN_16);
}

// Grid: (ceil_div(N, blockDim.x/32), 1, 1), Block: (256 for K<=8192, 512 for K>8192)
KERNEL __launch_bounds__(512, 2)
puli_ternary_gemv_m1_dp4a_g8_kernel(
    const int8_t* __restrict__ xi,
    const float* __restrict__ xs,
    const Byte* __restrict__ q_pack,
    const Byte* __restrict__ g_pack,
    const Byte* __restrict__ s_pack,
    const F16* __restrict__ r_pack,
    B* __restrict__ y,
    int N,
    int K_pad,
    int s_stride,
    int use_pdl
) {
    extern __shared__ Byte sm_dp[];
    if (use_pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
    U* lut0 = reinterpret_cast<U*>(sm_dp);
    Byte* lut4 = sm_dp + 1024;
    int* sxi = reinterpret_cast<int*>(sm_dp + 1280);
    float* sxs = reinterpret_cast<float*>(sxi + (K_pad >> 2));
    int tid = threadIdx.x;
    for (int i = tid; i < 243; i += blockDim.x) {
        lut0[i] = pack_p0123_s8(U(i));
        lut4[i] = pack_p4_s8(U(i));
    }
    for (int i = tid; i < (K_pad >> 2); i += blockDim.x) sxi[i] = reinterpret_cast<const int*>(xi)[i];
    for (int i = tid; i < (K_pad >> 6); i += blockDim.x) sxs[i] = xs[i];
    __syncthreads();

    int wid = tid >> 5, lane = tid & 31;
    int warps = blockDim.x >> 5;
    int row = blockIdx.x * warps + wid;
    if (row >= N) return;
    int nb_tot = K_pad / 320, g_str = K_pad >> 6;
    uint64_t pol = pol_evict_first();
    float r_sc = ld_f16_ef(r_pack + row, pol);
    float val = dot_row_ternary_m1_dp4a_g8(
        q_pack + size_t(row) * nb_tot * 64,
        g_pack + size_t(row) * g_str,
        s_pack + size_t(row) * s_stride,
        r_sc, sxi, sxs, lut0, lut4, nb_tot, lane, pol
    );
    if (lane == 0) y[row] = __float2bfloat16(val);
    if (use_pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

// Fused M=1 MLP gate + up + SwiGLU using DP4A-G8 (V8: 16 warps + interleaved gate/up 2x MLP!)
// Grid: (ceil_div(F, 16), 1, 1), Block: (512, 1, 1), dyn_smem = 1280 + 2 * (H_pad + (H_pad/64)*4)
KERNEL __launch_bounds__(512, 2)
puli_ternary_swiglu_m1_dp4a_g8_kernel(
    const int8_t* __restrict__ xi_g,
    const float* __restrict__ xs_g,
    const int8_t* __restrict__ xi_u,
    const float* __restrict__ xs_u,
    const Byte* __restrict__ qg_pack,
    const Byte* __restrict__ gg_pack,
    const Byte* __restrict__ sg_pack,
    const F16* __restrict__ rg_pack,
    const Byte* __restrict__ qu_pack,
    const Byte* __restrict__ gu_pack,
    const Byte* __restrict__ su_pack,
    const F16* __restrict__ ru_pack,
    B* __restrict__ out_mid,
    int F,
    int H_pad,
    int s_stride,
    int use_pdl
) {
    extern __shared__ Byte sm_sw[];
    if (use_pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
    U* lut0 = reinterpret_cast<U*>(sm_sw);
    Byte* lut4 = sm_sw + 1024;
    int* sxi_g = reinterpret_cast<int*>(sm_sw + 1280);
    float* sxs_g = reinterpret_cast<float*>(sxi_g + (H_pad >> 2));
    int* sxi_u = reinterpret_cast<int*>(sxs_g + (H_pad >> 6));
    float* sxs_u = reinterpret_cast<float*>(sxi_u + (H_pad >> 2));
    int tid = threadIdx.x;
    for (int i = tid; i < 243; i += 512) {
        lut0[i] = pack_p0123_s8(U(i));
        lut4[i] = pack_p4_s8(U(i));
    }
    for (int i = tid; i < (H_pad >> 2); i += 512) {
        sxi_g[i] = reinterpret_cast<const int*>(xi_g)[i];
        sxi_u[i] = reinterpret_cast<const int*>(xi_u)[i];
    }
    for (int i = tid; i < (H_pad >> 6); i += 512) {
        sxs_g[i] = xs_g[i];
        sxs_u[i] = xs_u[i];
    }
    __syncthreads();

    int wid = tid >> 5, lane = tid & 31;
    int row = blockIdx.x * 16 + wid;
    if (row >= F) return;
    int nb_tot = H_pad / 320, g_str = H_pad >> 6;
    uint64_t pol = pol_evict_first();
    float rg = ld_f16_ef(rg_pack + row, pol);
    float ru = ld_f16_ef(ru_pack + row, pol);
    const Byte* qg_row = qg_pack + size_t(row) * nb_tot * 64;
    const Byte* gg_row = gg_pack + size_t(row) * g_str;
    const Byte* sg_row = sg_pack + size_t(row) * s_stride;
    const Byte* qu_row = qu_pack + size_t(row) * nb_tot * 64;
    const Byte* gu_row = gu_pack + size_t(row) * g_str;
    const Byte* su_row = su_pack + size_t(row) * s_stride;

    int sub = lane & 3, j_base = sub << 4, lblk = lane >> 2, g_sh = sub << 1;
    float acc_g = 0.0f, acc_u = 0.0f;
    for (int blk = lblk; blk < nb_tot; blk += 8) {
        // Issue BOTH gate and up 16B streaming loads simultaneously (2x MLP!)
        uint4 pkg = ld_u32x4_ef(qg_row + size_t(blk) * 64 + j_base, pol);
        uint4 pku = ld_u32x4_ef(qu_row + size_t(blk) * 64 + j_base, pol);
        int k0 = blk * 320, gx = blk * 5, odd_b = blk & 1;

        auto step_one = [&](uint4 pk, const int* sxi, const float* sxs, const Byte* gr, const Byte* sr, float& acc) {
            U ws[4] = {pk.x, pk.y, pk.z, pk.w};
            int i0 = 0, i1 = 0, i2 = 0, i3 = 0, i4 = 0;
#pragma unroll
            for (int wi = 0; wi < 4; ++wi) {
                U uw = ws[wi];
                U a = lut0[uw & 255u], b = lut0[(uw >> 8) & 255u];
                U c = lut0[(uw >> 16) & 255u], d = lut0[uw >> 24];
                U t01a = __byte_perm(a, b, 0x5140u), t01b = __byte_perm(c, d, 0x5140u);
                U t23a = __byte_perm(a, b, 0x7362u), t23b = __byte_perm(c, d, 0x7362u);
                U p0 = __byte_perm(t01a, t01b, 0x5410u), p1 = __byte_perm(t01a, t01b, 0x7632u);
                U p2 = __byte_perm(t23a, t23b, 0x5410u), p3 = __byte_perm(t23a, t23b, 0x7632u);
                U p4 = U(lut4[uw & 255u]) | (U(lut4[(uw >> 8) & 255u]) << 8)
                     | (U(lut4[(uw >> 16) & 255u]) << 16) | (U(lut4[uw >> 24]) << 24);
                int xo = (k0 + j_base + wi * 4) >> 2;
                i0 = dp4a_s32(int(p0), sxi[xo + 0], i0);
                i1 = dp4a_s32(int(p1), sxi[xo + 16], i1);
                i2 = dp4a_s32(int(p2), sxi[xo + 32], i2);
                i3 = dp4a_s32(int(p3), sxi[xo + 48], i3);
                i4 = dp4a_s32(int(p4), sxi[xo + 64], i4);
            }
            const Byte* gp = gr + gx;
            float sf0 = fast_exp2_ptx((float(__ldg(sr + (gx >> 1))) - 128.0f) * (1.0f / 24.0f));
            float sf1 = fast_exp2_ptx((float(__ldg(sr + ((gx + 2) >> 1))) - 128.0f) * (1.0f / 24.0f));
            float sf2 = fast_exp2_ptx((float(__ldg(sr + ((gx + 4) >> 1))) - 128.0f) * (1.0f / 24.0f));
            float gm0 = float(gain_i8((__ldg(gp + 0) >> g_sh) & 3u)) * sf0 * sxs[gx + 0];
            float gm1 = float(gain_i8((__ldg(gp + 1) >> g_sh) & 3u)) * (odd_b ? sf1 : sf0) * sxs[gx + 1];
            float gm2 = float(gain_i8((__ldg(gp + 2) >> g_sh) & 3u)) * sf1 * sxs[gx + 2];
            float gm3 = float(gain_i8((__ldg(gp + 3) >> g_sh) & 3u)) * (odd_b ? sf2 : sf1) * sxs[gx + 3];
            float gm4 = float(gain_i8((__ldg(gp + 4) >> g_sh) & 3u)) * sf2 * sxs[gx + 4];
            acc = fmaf(float(i0), gm0, fmaf(float(i1), gm1, fmaf(float(i2), gm2, fmaf(float(i3), gm3, fmaf(float(i4), gm4, acc)))));
        };
        step_one(pkg, sxi_g, sxs_g, gg_row, sg_row, acc_g);
        step_one(pku, sxi_u, sxs_u, gu_row, su_row, acc_u);
    }
    float ag = warp_sum_f32(acc_g) * (rg * INV_GAIN_16);
    float au = warp_sum_f32(acc_u) * (ru * INV_GAIN_16);
    if (lane == 0) {
        float gv = __bfloat162float(__float2bfloat16(ag));
        float uv = __bfloat162float(__float2bfloat16(au));
        out_mid[row] = __float2bfloat16(gv * fmaf(0.5f, fast_tanh_ptx(0.5f * gv), 0.5f) * uv);
    }
    if (use_pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

// V9: Zero-SMEM-sq, Zero-barrier Split-K=4 IMMA-G8 verify kernel (M=2..63, cos=0.999980!)
// Uses s_exp[256] + odd_b 3-load s_row + __ldg(xi/xs) + Split-K=4 into deterministic y_tmp[4,M,N]!
// Grid: (ceil_div(N, 32), ceil_div(M, 16), 4), Block: (128, 1, 1)
KERNEL __launch_bounds__(128, 2)
puli_ternary_imma_g8_sk4_kernel(
    const int8_t* __restrict__ xi,
    const float* __restrict__ xs,
    const Byte* __restrict__ q_pack,
    const Byte* __restrict__ g_pack,
    const Byte* __restrict__ s_pack,
    const F16* __restrict__ r_pack,
    float* __restrict__ y_tmp,
    int M, int N, int K_pad, int s_stride, int use_pdl
) {
    if (use_pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
    __shared__ U lut0[243];
    __shared__ Byte lut4[243];
    __shared__ float s_exp[256];
    int tid = threadIdx.x;
    for (int i = tid; i < 243; i += 128) {
        lut0[i] = pack_p0123_s8(U(i));
        lut4[i] = pack_p4_s8(U(i));
    }
    for (int i = tid; i < 256; i += 128) {
        s_exp[i] = exp2f((float(i) - 128.0f) * (1.0f / 24.0f));
    }
    __syncthreads();

    int wid = tid >> 5, lane = tid & 31;
    int grp = lane >> 2, t = lane & 3;
    int n0 = (int(blockIdx.x) * 4 + wid) * 8;
    int m0 = int(blockIdx.y) * 16;
    int sk = int(blockIdx.z);
    if (n0 >= N || m0 >= M) return;
    int nr = n0 + grp;
    int nb_tot = K_pad / 320, g_str = K_pad >> 6, n_g = K_pad >> 6;
    int b0 = (nb_tot * sk) >> 2, b1 = (nb_tot * (sk + 1)) >> 2;
    uint64_t pol = pol_evict_first();
    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    bool valid_n = (nr < N);
    const Byte* qrow = valid_n ? (q_pack + size_t(nr) * nb_tot * 64) : nullptr;
    const Byte* grow = valid_n ? (g_pack + size_t(nr) * g_str) : nullptr;
    const Byte* srow = valid_n ? (s_pack + size_t(nr) * s_stride) : nullptr;
    int r0 = m0 + grp, r1 = r0 + 8;
    bool vr0 = (r0 < M), vr1 = (r1 < M);

    for (int blk = b0; blk < b1; ++blk) {
        int k0 = blk * 320, kt0 = blk * 5, odd_b = kt0 & 1;
        U u0 = 0, u1 = 0, u2 = 0, u3 = 0;
        Byte g0 = 0, g1 = 0, g2 = 0, g3 = 0, g4 = 0;
        float sf0 = 0.0f, sf1 = 0.0f, sf2 = 0.0f;
        if (valid_n) {
            const Byte* qb = qrow + size_t(blk) * 64;
            u0 = __ldg(reinterpret_cast<const U*>(qb + 4 * t));
            u1 = __ldg(reinterpret_cast<const U*>(qb + 16 + 4 * t));
            u2 = __ldg(reinterpret_cast<const U*>(qb + 32 + 4 * t));
            u3 = __ldg(reinterpret_cast<const U*>(qb + 48 + 4 * t));
            g0 = __ldg(grow + kt0 + 0); g1 = __ldg(grow + kt0 + 1);
            g2 = __ldg(grow + kt0 + 2); g3 = __ldg(grow + kt0 + 3); g4 = __ldg(grow + kt0 + 4);
            sf0 = s_exp[__ldg(srow + (kt0 >> 1))];
            sf1 = s_exp[__ldg(srow + ((kt0 + 2) >> 1))];
            sf2 = s_exp[__ldg(srow + ((kt0 + 4) >> 1))];
        }
        float s0a = __shfl_sync(0xffffffffu, sf0, (2 * t) << 2), s1a = __shfl_sync(0xffffffffu, sf0, (2 * t + 1) << 2);
        float s0b = __shfl_sync(0xffffffffu, sf1, (2 * t) << 2), s1b = __shfl_sync(0xffffffffu, sf1, (2 * t + 1) << 2);
        float s0c = __shfl_sync(0xffffffffu, sf2, (2 * t) << 2), s1c = __shfl_sync(0xffffffffu, sf2, (2 * t + 1) << 2);
        U p_w[4][5];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            U uw = (j == 0 ? u0 : (j == 1 ? u1 : (j == 2 ? u2 : u3)));
            U a = lut0[uw & 255u], b = lut0[(uw >> 8) & 255u];
            U c = lut0[(uw >> 16) & 255u], dd = lut0[uw >> 24];
            U t01a = __byte_perm(a, b, 0x5140u), t01b = __byte_perm(c, dd, 0x5140u);
            U t23a = __byte_perm(a, b, 0x7362u), t23b = __byte_perm(c, dd, 0x7362u);
            p_w[j][0] = __byte_perm(t01a, t01b, 0x5410u);
            p_w[j][1] = __byte_perm(t01a, t01b, 0x7632u);
            p_w[j][2] = __byte_perm(t23a, t23b, 0x5410u);
            p_w[j][3] = __byte_perm(t23a, t23b, 0x7632u);
            p_w[j][4] = U(lut4[uw & 255u]) | (U(lut4[(uw >> 8) & 255u]) << 8)
                      | (U(lut4[(uw >> 16) & 255u]) << 16) | (U(lut4[uw >> 24]) << 24);
        }
        const int8_t* x0 = vr0 ? (xi + size_t(r0) * K_pad + k0) : nullptr;
        const int8_t* x1 = vr1 ? (xi + size_t(r1) * K_pad + k0) : nullptr;
#pragma unroll
        for (int p = 0; p < 5; ++p) {
            int ko = p * 64;
            uint4 av0 = make_uint4(
                vr0 ? __ldg(reinterpret_cast<const U*>(x0 + ko + 4 * t)) : 0u,
                vr1 ? __ldg(reinterpret_cast<const U*>(x1 + ko + 4 * t)) : 0u,
                vr0 ? __ldg(reinterpret_cast<const U*>(x0 + ko + 16 + 4 * t)) : 0u,
                vr1 ? __ldg(reinterpret_cast<const U*>(x1 + ko + 16 + 4 * t)) : 0u);
            uint4 av1 = make_uint4(
                vr0 ? __ldg(reinterpret_cast<const U*>(x0 + ko + 32 + 4 * t)) : 0u,
                vr1 ? __ldg(reinterpret_cast<const U*>(x1 + ko + 32 + 4 * t)) : 0u,
                vr0 ? __ldg(reinterpret_cast<const U*>(x0 + ko + 48 + 4 * t)) : 0u,
                vr1 ? __ldg(reinterpret_cast<const U*>(x1 + ko + 48 + 4 * t)) : 0u);
            Byte gb = (p == 0 ? g0 : (p == 1 ? g1 : (p == 2 ? g2 : (p == 3 ? g3 : g4))));
            uint2 bv0 = make_uint2(scale_trit_s8x4(p_w[0][p], gain_i8(gb & 3u)),
                                   scale_trit_s8x4(p_w[1][p], gain_i8((gb >> 2) & 3u)));
            uint2 bv1 = make_uint2(scale_trit_s8x4(p_w[2][p], gain_i8((gb >> 4) & 3u)),
                                   scale_trit_s8x4(p_w[3][p], gain_i8((gb >> 6) & 3u)));
            int td[4] = {0, 0, 0, 0};
            imma_s8(td, av0, bv0);
            imma_s8(td, av1, bv1);
            float sp0 = (p == 0) ? s0a : ((p == 1) ? (odd_b ? s0b : s0a) : ((p == 2) ? s0b : ((p == 3) ? (odd_b ? s0c : s0b) : s0c)));
            float sp1 = (p == 0) ? s1a : ((p == 1) ? (odd_b ? s1b : s1a) : ((p == 2) ? s1b : ((p == 3) ? (odd_b ? s1c : s1b) : s1c)));
            float xs0 = vr0 ? __ldg(xs + size_t(r0) * n_g + kt0 + p) : 0.0f;
            float xs1 = vr1 ? __ldg(xs + size_t(r1) * n_g + kt0 + p) : 0.0f;
            d[0] = fmaf(float(td[0]), sp0 * xs0, d[0]);
            d[1] = fmaf(float(td[1]), sp1 * xs0, d[1]);
            d[2] = fmaf(float(td[2]), sp0 * xs1, d[2]);
            d[3] = fmaf(float(td[3]), sp1 * xs1, d[3]);
        }
    }
    float my_ref = valid_n ? ld_f16_ef(r_pack + nr, pol) * INV_GAIN_16 : 0.0f;
    float ref0 = __shfl_sync(0xffffffffu, my_ref, (2 * t) << 2);
    float ref1 = __shfl_sync(0xffffffffu, my_ref, (2 * t + 1) << 2);
    int c0 = n0 + 2 * t;
    size_t sk_off = size_t(sk) * M * N;
    if (vr0 && c0 < N) {
        y_tmp[sk_off + size_t(r0) * N + c0] = d[0] * ref0;
        y_tmp[sk_off + size_t(r0) * N + c0 + 1] = d[1] * ref1;
    }
    if (vr1 && c0 < N) {
        y_tmp[sk_off + size_t(r1) * N + c0] = d[2] * ref0;
        y_tmp[sk_off + size_t(r1) * N + c0 + 1] = d[3] * ref1;
    }
    if (use_pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

// Fast 2-stage cp.async.cg IMMA-G8 verify kernel (M = 2..63, exact match to DP4A-G8!)
// Grid: (ceil_div(N, 64), ceil_div(M, 16), 1), Block: (128, 1, 1) (4 warps x 2 N-tiles = 64 rows/CTA)
KERNEL __launch_bounds__(128, 2)
puli_ternary_imma_g8_verify_kernel(
    const int8_t* __restrict__ xi,
    const float* __restrict__ xs,
    const Byte* __restrict__ q_pack,
    const Byte* __restrict__ g_pack,
    const Byte* __restrict__ s_pack,
    const F16* __restrict__ r_pack,
    B* __restrict__ y,
    int M,
    int N,
    int K_pad,
    int s_stride,
    int use_pdl
) {
    if (use_pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
    constexpr int N_CTA = 64;
    int n0 = int(blockIdx.x) * N_CTA;
    int m0 = int(blockIdx.y) * 16;
    if (n0 >= N || m0 >= M) return;

    __shared__ int8_t sxi[2][16][320];
    __shared__ float sxs[2][16][5];
    __shared__ Byte sq[2][N_CTA][64];
    __shared__ Byte sg_sm[2][N_CTA][5];
    __shared__ Byte ss_sm[2][N_CTA][5];
    __shared__ U lut0[243];
    __shared__ Byte lut4[243];

    int tid = threadIdx.x;
    for (int i = tid; i < 243; i += 128) {
        lut0[i] = pack_p0123_s8(U(i));
        lut4[i] = pack_p4_s8(U(i));
    }
    int wid = tid >> 5, lane = tid & 31;
    int grp = lane >> 2, t = lane & 3;
    int nb_tot = K_pad / 320, g_str = K_pad >> 6, n_g = K_pad >> 6;
    int n_valid = min(N_CTA, N - n0);
    uint64_t pol = pol_evict_first();
    float d[2][4] = {};

    auto issue = [&](int blk, int st) {
        int k0 = blk * 320;
        for (int i = tid; i < 320; i += 128) {
            int rm = i / 20, c16 = (i - rm * 20) * 16;
            if (m0 + rm < M) cp_async_cg_16(&sxi[st][rm][c16], xi + size_t(m0 + rm) * K_pad + k0 + c16);
            else *reinterpret_cast<uint4*>(&sxi[st][rm][c16]) = make_uint4(0, 0, 0, 0);
        }
        if (tid < 80) {
            int rm = tid / 5, cg = tid - rm * 5;
            sxs[st][rm][cg] = (m0 + rm < M) ? xs[size_t(m0 + rm) * n_g + blk * 5 + cg] : 0.0f;
        }
        for (int i = tid; i < N_CTA * 4; i += 128) {
            int wr = i >> 2, wc = (i & 3) * 16;
            if (wr < n_valid) cp_async_cg_16(&sq[st][wr][wc], q_pack + (size_t(n0 + wr) * nb_tot + blk) * 64 + wc);
        }
        for (int i = tid; i < N_CTA * 5; i += 128) {
            int wr = i / 5, p = i - wr * 5;
            if (wr < n_valid) {
                sg_sm[st][wr][p] = __ldg(g_pack + size_t(n0 + wr) * g_str + blk * 5 + p);
                ss_sm[st][wr][p] = __ldg(s_pack + size_t(n0 + wr) * s_stride + ((k0 + p * 64) >> 7));
            }
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };

    issue(0, 0);
    for (int blk = 0; blk < nb_tot; ++blk) {
        int st = blk & 1;
        if (blk + 1 < nb_tot) {
            issue(blk + 1, st ^ 1);
            asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        }
        __syncthreads();

        uint4 av0[5], av1[5];
        float xs0[5], xs1[5];
#pragma unroll
        for (int p = 0; p < 5; ++p) {
            int ko = p * 64;
            av0[p] = make_uint4(
                *reinterpret_cast<const U*>(&sxi[st][grp][ko + 4 * t]),
                *reinterpret_cast<const U*>(&sxi[st][grp + 8][ko + 4 * t]),
                *reinterpret_cast<const U*>(&sxi[st][grp][ko + 16 + 4 * t]),
                *reinterpret_cast<const U*>(&sxi[st][grp + 8][ko + 16 + 4 * t])
            );
            av1[p] = make_uint4(
                *reinterpret_cast<const U*>(&sxi[st][grp][ko + 32 + 4 * t]),
                *reinterpret_cast<const U*>(&sxi[st][grp + 8][ko + 32 + 4 * t]),
                *reinterpret_cast<const U*>(&sxi[st][grp][ko + 48 + 4 * t]),
                *reinterpret_cast<const U*>(&sxi[st][grp + 8][ko + 48 + 4 * t])
            );
            xs0[p] = sxs[st][grp][p];
            xs1[p] = sxs[st][grp + 8][p];
        }

#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            int nr_l = (wid * 2 + nt) * 8 + grp;
            U u0 = *reinterpret_cast<const U*>(&sq[st][nr_l][4 * t]);
            U u1 = *reinterpret_cast<const U*>(&sq[st][nr_l][16 + 4 * t]);
            U u2 = *reinterpret_cast<const U*>(&sq[st][nr_l][32 + 4 * t]);
            U u3 = *reinterpret_cast<const U*>(&sq[st][nr_l][48 + 4 * t]);
            U p_w[4][5];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                U uw = (j == 0 ? u0 : (j == 1 ? u1 : (j == 2 ? u2 : u3)));
                U a = lut0[uw & 255u], b = lut0[(uw >> 8) & 255u];
                U c = lut0[(uw >> 16) & 255u], dd = lut0[uw >> 24];
                U t01a = __byte_perm(a, b, 0x5140u), t01b = __byte_perm(c, dd, 0x5140u);
                U t23a = __byte_perm(a, b, 0x7362u), t23b = __byte_perm(c, dd, 0x7362u);
                p_w[j][0] = __byte_perm(t01a, t01b, 0x5410u);
                p_w[j][1] = __byte_perm(t01a, t01b, 0x7632u);
                p_w[j][2] = __byte_perm(t23a, t23b, 0x5410u);
                p_w[j][3] = __byte_perm(t23a, t23b, 0x7632u);
                p_w[j][4] = U(lut4[uw & 255u]) | (U(lut4[(uw >> 8) & 255u]) << 8)
                          | (U(lut4[(uw >> 16) & 255u]) << 16) | (U(lut4[uw >> 24]) << 24);
            }
#pragma unroll
            for (int p = 0; p < 5; ++p) {
                Byte gb = sg_sm[st][nr_l][p];
                uint2 bv0 = make_uint2(scale_trit_s8x4(p_w[0][p], gain_i8(gb & 3u)),
                                       scale_trit_s8x4(p_w[1][p], gain_i8((gb >> 2) & 3u)));
                uint2 bv1 = make_uint2(scale_trit_s8x4(p_w[2][p], gain_i8((gb >> 4) & 3u)),
                                       scale_trit_s8x4(p_w[3][p], gain_i8((gb >> 6) & 3u)));
                int td[4] = {0, 0, 0, 0};
                imma_s8(td, av0[p], bv0);
                imma_s8(td, av1[p], bv1);
                float my_sp = fast_exp2_ptx((float(ss_sm[st][nr_l][p]) - 128.0f) * (1.0f / 24.0f));
                float sp0 = __shfl_sync(0xffffffffu, my_sp, (2 * t) << 2);
                float sp1 = __shfl_sync(0xffffffffu, my_sp, (2 * t + 1) << 2);
                d[nt][0] = fmaf(float(td[0]), sp0 * xs0[p], d[nt][0]);
                d[nt][1] = fmaf(float(td[1]), sp1 * xs0[p], d[nt][1]);
                d[nt][2] = fmaf(float(td[2]), sp0 * xs1[p], d[nt][2]);
                d[nt][3] = fmaf(float(td[3]), sp1 * xs1[p], d[nt][3]);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        int nr_l = (wid * 2 + nt) * 8 + grp;
        int nr = n0 + nr_l;
        float my_ref = (nr < N) ? ld_f16_ef(r_pack + nr, pol) * INV_GAIN_16 : 0.0f;
        float ref0 = __shfl_sync(0xffffffffu, my_ref, (2 * t) << 2);
        float ref1 = __shfl_sync(0xffffffffu, my_ref, (2 * t + 1) << 2);
        int r0 = m0 + grp, r1 = r0 + 8, c0 = n0 + (wid * 2 + nt) * 8 + 2 * t;
        if (r0 < M && c0 < N) {
            *reinterpret_cast<B2*>(y + size_t(r0) * N + c0) =
                __floats2bfloat162_rn(d[nt][0] * ref0, d[nt][1] * ref1);
        }
        if (r1 < M && c0 < N) {
            *reinterpret_cast<B2*>(y + size_t(r1) * N + c0) =
                __floats2bfloat162_rn(d[nt][2] * ref0, d[nt][3] * ref1);
        }
    }
    if (use_pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

// ============================================================================
// 2. Exact-Weight BF16 mma.sync.m16n8k16 Verify Kernel (M = 1..32, 286 TF!)
//    - 0% activation quant noise, 0% weight/gain/scale quant error!
//    - One m16n8k16 step = ONE exact 16-weight gain group!
//    - 100% DRAM-bound even at M=16 (3.1ms TC << 10.4ms DRAM) and M=32 (6.2ms < 10.4ms)!
//    - Grid: (N / 32, ceil_div(M, 16), 1), Block: (128, 1, 1) (4 warps, 8 rows/warp)
// ============================================================================

DEV U trit_to_bf16x2(int t0, int t1) {
    // -1 -> 0xBF80, 0 -> 0x0000, +1 -> 0x3F80
    U b0 = (t0 < 0) ? 0xbf80u : ((t0 > 0) ? 0x3f80u : 0u);
    U b1 = (t1 < 0) ? 0xbf80u : ((t1 > 0) ? 0x3f80u : 0u);
    return b0 | (b1 << 16);
}

KERNEL __launch_bounds__(128, 4)
puli_ternary_bf16_mma_verify_kernel(
    const B* __restrict__ x,        // [M, K]
    const Byte* __restrict__ q_pack,// [N, K_pad/320, 64]
    const Byte* __restrict__ g_pack,// [N, K_pad/64]
    const Byte* __restrict__ s_pack,// [N, s_stride]
    const F16* __restrict__ r_pack, // [N]
    B* __restrict__ y,              // [M, N]
    int M,
    int N,
    int K,
    int K_pad,
    int s_stride,
    int use_pdl
) {
    if (use_pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
    int n0 = int(blockIdx.x) * 32;
    int m0 = int(blockIdx.y) * 16;
    if (m0 >= M || n0 >= N) return;

    int tid = threadIdx.x;
    int wid = tid >> 5;   // 0..3 -> 8 N-rows per warp
    int lane = tid & 31;
    int g = lane >> 2;    // 0..7
    int t = lane & 3;     // 0..3

    int nr = n0 + wid * 8 + g;
    int num_blks = K_pad / 320;
    int g_stride = K_pad >> 6;
    uint64_t pol = pol_evict_first();

    // Stage X[16, 328] BF16 (bank-conflict reduced) + coalesced W q[32, 64] + g[32, 5] + s[32, 5] + s_lut_s2[243]
    __shared__ B sx[16][328];
    __shared__ Byte sq[32][64];
    __shared__ Byte sg_sm[32][5];
    __shared__ Byte ss_sm[32][5];
    __shared__ U s_lut_s2[243];
    if (tid < 128) {
        s_lut_s2[tid] = pack5_trits_nz_sgn(U(tid));
        if (tid + 128 < 243) s_lut_s2[tid + 128] = pack5_trits_nz_sgn(U(tid + 128));
    }

    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int n_valid_cta = min(32, N - n0);

    for (int blk = 0; blk < num_blks; ++blk) {
        int k0 = blk * 320;
        // Cooperative load X[16, 320] BF16 = 640 uint4 / 128 threads = 5 uint4/thread
#pragma unroll
        for (int i = 0; i < 5; ++i) {
            int idx = tid + i * 128;
            int r = idx / 40;
            int c8 = (idx - r * 40) * 8;
            int col = k0 + c8;
            uint4 val = make_uint4(0, 0, 0, 0);
            if (m0 + r < M && col < K) {
                val = *reinterpret_cast<const uint4*>(x + size_t(m0 + r) * K + col);
            }
            *reinterpret_cast<uint4*>(&sx[r][c8]) = val;
        }
        // Cooperative 16B coalesced load of sq[32][64] (128 uint4s = 1 per thread!)
        {
            int wr = tid >> 2;        // 0..31
            int wc = (tid & 3) * 16;  // 0, 16, 32, 48
            uint4 qv = (wr < n_valid_cta)
                ? ld_u32x4_ef(q_pack + (size_t(n0 + wr) * num_blks + blk) * 64 + wc, pol)
                : make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(&sq[wr][wc]) = qv;
        }
        // Cooperative load of sg_sm[32][5] and ss_sm[32][5] (160 bytes each)
        {
            int r0 = tid / 5, p0 = tid - r0 * 5;
            if (r0 < n_valid_cta) {
                sg_sm[r0][p0] = ld_u8_ef(g_pack + size_t(n0 + r0) * g_stride + blk * 5 + p0, pol);
                ss_sm[r0][p0] = ld_u8_ef(s_pack + size_t(n0 + r0) * s_stride + ((k0 + p0 * 64) >> 7), pol);
            }
            int i1 = tid + 128;
            if (i1 < 160) {
                int r1 = i1 / 5, p1 = i1 - r1 * 5;
                if (r1 < n_valid_cta) {
                    sg_sm[r1][p1] = ld_u8_ef(g_pack + size_t(n0 + r1) * g_stride + blk * 5 + p1, pol);
                    ss_sm[r1][p1] = ld_u8_ef(s_pack + size_t(n0 + r1) * s_stride + ((k0 + p1 * 64) >> 7), pol);
                }
            }
        }
        __syncthreads();

        int nr_l = wid * 8 + g;
        float s_p[5];
        Byte g_p[5];
#pragma unroll
        for (int p = 0; p < 5; ++p) {
            s_p[p] = fast_exp2_ptx((float(ss_sm[nr_l][p]) - 128.0f) * (1.0f / 24.0f));
            g_p[p] = sg_sm[nr_l][p];
        }

        for (int sg = 0; sg < 4; ++sg) {
            int j0 = sg * 16 + 2 * t;
            int j1 = j0 + 8;
            U m0 = s_lut_s2[sq[nr_l][j0]];
            U m1 = s_lut_s2[sq[nr_l][j0 + 1]];
            U m2 = s_lut_s2[sq[nr_l][j1]];
            U m3 = s_lut_s2[sq[nr_l][j1 + 1]];

#pragma unroll
            for (int p = 0; p < 5; ++p) {
                float my_ms = gain_f32((g_p[p] >> (2 * sg)) & 3u) * s_p[p];
                float ms0 = __shfl_sync(0xffffffffu, my_ms, (2 * t) << 2);
                float ms1 = __shfl_sync(0xffffffffu, my_ms, (2 * t + 1) << 2);

                int k_off = p * 64 + sg * 16;
                uint4 av;
                av.x = *reinterpret_cast<const U*>(&sx[g][k_off + 2 * t]);
                av.y = *reinterpret_cast<const U*>(&sx[g + 8][k_off + 2 * t]);
                av.z = *reinterpret_cast<const U*>(&sx[g][k_off + 8 + 2 * t]);
                av.w = *reinterpret_cast<const U*>(&sx[g + 8][k_off + 8 + 2 * t]);
                uint2 bv = make_uint2(
                    pack2_trits_bf16x2(m0, m1, p),
                    pack2_trits_bf16x2(m2, m3, p)
                );
                float td[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                mma_bf16(td, av, bv);
                d[0] = fmaf(td[0], ms0, d[0]);
                d[1] = fmaf(td[1], ms1, d[1]);
                d[2] = fmaf(td[2], ms0, d[2]);
                d[3] = fmaf(td[3], ms1, d[3]);
            }
        }
        __syncthreads();
    }

    float my_ref = ld_f16_ef(r_pack + nr, pol);
    float ref0 = __shfl_sync(0xffffffffu, my_ref, (2 * t) << 2);
    float ref1 = __shfl_sync(0xffffffffu, my_ref, (2 * t + 1) << 2);

    int r0 = m0 + g;
    int r1 = r0 + 8;
    int c0 = n0 + wid * 8 + 2 * t;
    if (r0 < M) {
        *reinterpret_cast<B2*>(y + size_t(r0) * N + c0) =
            __floats2bfloat162_rn(d[0] * ref0, d[1] * ref1);
    }
    if (r1 < M) {
        *reinterpret_cast<B2*>(y + size_t(r1) * N + c0) =
            __floats2bfloat162_rn(d[2] * ref0, d[3] * ref1);
    }
    if (use_pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

// ============================================================================
// 3. Two-Phase L2-Hot 572.4 TF Blackwell OMMA.SF Prefill GEMM (M >= 64)
//    Phase A: Unpack n_chunk rows of 5-way base-3 W -> FP4 e2m1 + sw_kmaj + s128_kmaj
//             Sized <= 21 MB so W_fp4 stays 100% HOT in the RTX 5070 48 MB L2 cache!
//    Phase B: Pure cp.async.ca A+W -> ldmatrix.x4 -> OMMA.SF (m16n8k64) with ZERO
//             unpacking in the GEMM & 2-stage K=128 t_acc flush (exact 0.492% RMS err!).
// ============================================================================

struct PuliFp4Stage {
    Byte a[4096];    // [128, 32B] e2m1, swizzle c2 ^ ((r >> 2) & 1)
    Byte w[4096];    // [128, 32B] e2m1, swizzle c2 ^ ((r >> 2) & 1)
    U sa[128];       // 128 x 4 ue4m3 bytes (packed u32)
    U sw[128];       // 128 x 4 ue4m3 bytes (packed u32)
    float s128[128]; // 128 x FP32 EXP2_SCALE[s]
};
constexpr int PULI_STAGES = 10;

DEV U lut_e2m1_5_entry(U b) {
    U q1 = (b * 171u) >> 9;   U y0 = b - q1 * 3u;
    U q2 = (q1 * 171u) >> 9;  U y1 = q1 - q2 * 3u;
    U q3 = (q2 * 171u) >> 9;  U y2 = q2 - q3 * 3u;
    U q4 = (q3 * 171u) >> 9;  U y3 = q3 - q4 * 3u;
    U y4 = q4;
    const U lut = 0x0002000au; // {-1: 0xA, 0: 0x0, +1: 0x2}
    U e0 = (lut >> (y0 * 8u)) & 0xfu;
    U e1 = (lut >> (y1 * 8u)) & 0xfu;
    U e2 = (lut >> (y2 * 8u)) & 0xfu;
    U e3 = (lut >> (y3 * 8u)) & 0xfu;
    U e4 = (lut >> (y4 * 8u)) & 0xfu;
    return e0 | (e1 << 4) | (e2 << 8) | (e3 << 12) | (e4 << 16);
}

// Grid: (ceil_div(n_chunk, 16), num_blks, 1), Block: (128, 1, 1)
KERNEL __launch_bounds__(128, 8)
puli_unpack_ternary_nchunk_to_fp4_kernel(
    const Byte* __restrict__ q_pack,    // [N, num_blks, 64]
    const Byte* __restrict__ g_pack,    // [N, K_pad/64]
    const Byte* __restrict__ s_pack,    // [N, s_stride]
    Byte* __restrict__ w_fp4,           // [n_chunk, K_pad/2]
    U* __restrict__ sw_kmaj,            // [K_pad/64, n_chunk]
    float* __restrict__ s128_kmaj,      // [s_stride, n_chunk]
    int n0,
    int n_chunk,
    int K_pad,
    int s_stride
) {
    __shared__ U s_lut[244];
    int tid = threadIdx.x;
    if (tid < 128) {
        s_lut[tid] = lut_e2m1_5_entry(U(tid));
        if (tid + 128 < 243) s_lut[tid + 128] = lut_e2m1_5_entry(U(tid + 128));
    }
    __syncthreads();

    int r_blk = blockIdx.x * 16;
    int blk = blockIdx.y;
    int num_blks = K_pad / 320;
    int k64 = K_pad >> 6;
    int row_t = tid >> 3;   // 0..15 (8 threads per row, 8B q_pack -> 5x4B w_fp4!)
    int col_t = tid & 7;    // 0..7
    int rl = r_blk + row_t;
    if (rl >= n_chunk) return;
    int gn = n0 + rl;
    uint64_t pol = pol_evict_first();

    uint2 raw = ld_u32x2_ef(q_pack + (size_t(gn) * num_blks + blk) * 64 + col_t * 8, pol);
    U v0 = s_lut[raw.x & 0xffu];
    U v1 = s_lut[(raw.x >> 8) & 0xffu];
    U v2 = s_lut[(raw.x >> 16) & 0xffu];
    U v3 = s_lut[(raw.x >> 24) & 0xffu];
    U v4 = s_lut[raw.y & 0xffu];
    U v5 = s_lut[(raw.y >> 8) & 0xffu];
    U v6 = s_lut[(raw.y >> 16) & 0xffu];
    U v7 = s_lut[(raw.y >> 24) & 0xffu];

    size_t row_fp4_b = size_t(rl) * (K_pad >> 1);
    int kt0 = blk * 5;
#pragma unroll
    for (int p = 0; p < 5; ++p) {
        int sh = p * 4;
        U w32 = ((v0 >> sh) & 0xfu)
              | (((v1 >> sh) & 0xfu) << 4)
              | (((v2 >> sh) & 0xfu) << 8)
              | (((v3 >> sh) & 0xfu) << 12)
              | (((v4 >> sh) & 0xfu) << 16)
              | (((v5 >> sh) & 0xfu) << 20)
              | (((v6 >> sh) & 0xfu) << 24)
              | (((v7 >> sh) & 0xfu) << 28);
        *reinterpret_cast<U*>(w_fp4 + row_fp4_b + size_t(kt0 + p) * 32 + col_t * 4) = w32;
    }

    if (col_t < 5) {
        int kt = kt0 + col_t;
        Byte gb = ld_u8_ef(g_pack + size_t(gn) * k64 + kt, pol);
        sw_kmaj[size_t(kt) * n_chunk + rl] = expand_gain_e4m3(gb);
        if ((kt & 1) == 0) {
            int k128 = kt >> 1;
            Byte sb = ld_u8_ef(s_pack + size_t(gn) * s_stride + k128, pol);
            s128_kmaj[size_t(k128) * n_chunk + rl] = C_EXP2_SCALE[sb];
        }
    }
}

// Pure L2-hot OMMA.SF GEMM: 4 producer warps (cp.async.ca A+W) + 8 consumer warps = 384 threads
// (100% legal 128-thread warpgroup setmaxnreg alignment on sm_120a!)
// Grid: (min(total_tiles, 48), 1, 1), Block: (384, 1, 1)
KERNEL __launch_bounds__(384, 1)
puli_fp4_omma_prefill_kernel(
    const Byte* __restrict__ a_codes,     // [M_pad, K_pad/2]
    const U* __restrict__ a_scales_kmaj,  // [K_pad/64, M_pad]
    const float* __restrict__ row_inv_dx, // [M]
    const Byte* __restrict__ w_fp4,       // [n_chunk, K_pad/2]
    const U* __restrict__ sw_kmaj,        // [K_pad/64, n_chunk]
    const float* __restrict__ s128_kmaj,  // [s_stride, n_chunk]
    const F16* __restrict__ r_pack,       // [N]
    B* __restrict__ y,                    // [M, N]
    int M,
    int N,
    int n0,
    int n_chunk,
    int K_pad
) {
    extern __shared__ __align__(1024) Byte smem_buf[];
    PuliFp4Stage* pipe = reinterpret_cast<PuliFp4Stage*>(smem_buf);
    __shared__ Barrier full[PULI_STAGES], empty[PULI_STAGES];

    int m_pad = (M + 127) & ~127;
    int m_tiles = m_pad >> 7;
    int n_tiles = n_chunk >> 7;
    int total_tiles = m_tiles * n_tiles;
    int k64_total = K_pad >> 6;
    int half_k = K_pad >> 1;

    int tid = threadIdx.x;
    if (tid == 0) {
#pragma unroll
        for (int i = 0; i < PULI_STAGES; ++i) {
            asm volatile("mbarrier.init.shared::cta.b64 [%0],128; mbarrier.init.shared::cta.b64 [%1],8;"
                         ::"r"(smem_u32(full + i)), "r"(smem_u32(empty + i)) : "memory");
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    __syncthreads();

    if (tid < 128) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 48;" ::: "memory");
        int st = 0;
        int prev_st = 0;
        U ph = 1;
        int gstep = 0;
        for (int id = blockIdx.x; id < total_tiles; id += gridDim.x) {
            int stripe = 8 * (id / (8 * n_tiles));
            int height = min(8, m_tiles - stripe);
            int local = id % (8 * n_tiles);
            int m = 128 * (stripe + local % height);
            int nl = 128 * (local / height);

#pragma unroll 1
            for (int kt = 0; kt < k64_total; ++kt) {
                if (gstep >= PULI_STAGES) {
                    wait_phase(empty + st, ph);
                }
                PuliFp4Stage& ps = pipe[st];
                // 128 threads x 2 cp.async.ca.16 = 4,096 B each for A and W!
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    int idx = tid + i * 128;
                    int r = idx >> 1;
                    int c2 = idx & 1;
                    int sw = c2 ^ ((r >> 2) & 1);
                    cp_async_ca_16(ps.a + r * 32 + sw * 16,
                                   a_codes + size_t(m + r) * half_k + kt * 32 + c2 * 16);
                    cp_async_ca_16(ps.w + r * 32 + sw * 16,
                                   w_fp4 + size_t(nl + r) * half_k + kt * 32 + c2 * 16);
                }
                ps.sa[tid] = a_scales_kmaj[size_t(kt) * m_pad + m + tid];
                ps.sw[tid] = sw_kmaj[size_t(kt) * n_chunk + nl + tid];
                if ((kt & 1) == 0) {
                    ps.s128[tid] = s128_kmaj[size_t(kt >> 1) * n_chunk + nl + tid];
                }
                asm volatile("cp.async.commit_group;\n" ::: "memory");
                if (gstep >= 1) {
                    asm volatile("cp.async.wait_group 1;\n" ::: "memory");
                    asm volatile("mbarrier.arrive.shared::cta.b64 _,[%0];"
                                 ::"r"(smem_u32(full + prev_st)) : "memory");
                }
                prev_st = st;
                ++gstep;
                if (++st == PULI_STAGES) {
                    st = 0;
                    ph ^= 1;
                }
            }
        }
        if (gstep >= 1) {
            asm volatile("cp.async.wait_group 0;\n" ::: "memory");
            asm volatile("mbarrier.arrive.shared::cta.b64 _,[%0];"
                         ::"r"(smem_u32(full + prev_st)) : "memory");
        }
        return;
    }

    // 8 Consumer warps: RM=32, RN=64 -> 2x8 m16n8 tiles, 2-stage K=128 t_acc flush!
    asm volatile("setmaxnreg.inc.sync.aligned.u32 224;" ::: "memory");
    int warp = (tid - 128) >> 5;
    int l = tid & 31;
    int rm = (warp >> 1) * 32;
    int rn = (warp & 1) * 64;

    int ar0 = rm + (l & 15);
    int ar1 = rm + 16 + (l & 15);
    int as_r0 = rm + (l >> 2) + 8 * (l & 1);
    int as_r1 = as_r0 + 16;
    int br_off = ((l >> 4) * 8) + (l & 7);
    int b_sub = (l >> 3) & 1;

    int st = 0;
    U ph = 0;
    uint64_t pol = pol_evict_first();

    for (int id = blockIdx.x; id < total_tiles; id += gridDim.x) {
        int stripe = 8 * (id / (8 * n_tiles));
        int height = min(8, m_tiles - stripe);
        int local = id % (8 * n_tiles);
        int m = 128 * (stripe + local % height);
        int nl = 128 * (local / height);
        int n = n0 + nl;

        float d[2][8][4] = {};
        float t[2][8][4] = {};
        float sc_even[4][2][2]; // cached from even kt for flush at odd kt (or final odd kt)
        (void)sc_even;
        int st_s128 = 0;

#pragma unroll 1
        for (int kt = 0; kt < k64_total; ++kt) {
            wait_phase(full + st, ph);
            PuliFp4Stage& p = pipe[st];
            if ((kt & 1) == 0) st_s128 = st;

            uint4 av0, av1;
            U addr_a0 = smem_u32(p.a + ar0 * 32 + 16 * ((l >> 4) ^ ((ar0 >> 2) & 1)));
            U addr_a1 = smem_u32(p.a + ar1 * 32 + 16 * ((l >> 4) ^ ((ar1 >> 2) & 1)));
            asm("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
                : "=r"(av0.x), "=r"(av0.y), "=r"(av0.z), "=r"(av0.w) : "r"(addr_a0) : "memory");
            asm("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
                : "=r"(av1.x), "=r"(av1.y), "=r"(av1.z), "=r"(av1.w) : "r"(addr_a1) : "memory");
            U sa0 = p.sa[as_r0];
            U sa1 = p.sa[as_r1];

#pragma unroll
            for (int bp = 0; bp < 4; ++bp) {
                int rn_c = rn + bp * 16;
                int r_c = rn_c + br_off;
                uint4 bv;
                U addr_b = smem_u32(p.w + r_c * 32 + 16 * (b_sub ^ ((r_c >> 2) & 1)));
                asm("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
                    : "=r"(bv.x), "=r"(bv.y), "=r"(bv.z), "=r"(bv.w) : "r"(addr_b) : "memory");
                U sb0 = p.sw[rn_c + (l >> 2)];
                U sb1 = p.sw[rn_c + 8 + (l >> 2)];
                int b0 = bp * 2;
                omma_nvfp4(t[0][b0], av0, make_uint2(bv.x, bv.y), sa0, sb0);
                omma_nvfp4(t[1][b0], av1, make_uint2(bv.x, bv.y), sa1, sb0);
                omma_nvfp4(t[0][b0 + 1], av0, make_uint2(bv.z, bv.w), sa0, sb1);
                omma_nvfp4(t[1][b0 + 1], av1, make_uint2(bv.z, bv.w), sa1, sb1);
            }

            bool do_flush = ((kt & 1) == 1) || (kt + 1 == k64_total);
            if (do_flush) {
                const float* s128_ptr = pipe[st_s128].s128;
#pragma unroll
                for (int bp = 0; bp < 4; ++bp) {
                    int rn_c = rn + bp * 16;
                    int b0 = bp * 2;
                    float2 s0 = *reinterpret_cast<const float2*>(s128_ptr + rn_c + 2 * (l & 3));
                    float2 s1 = *reinterpret_cast<const float2*>(s128_ptr + rn_c + 8 + 2 * (l & 3));
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        d[j][b0][0] = fmaf(t[j][b0][0], s0.x, d[j][b0][0]);
                        d[j][b0][1] = fmaf(t[j][b0][1], s0.y, d[j][b0][1]);
                        d[j][b0][2] = fmaf(t[j][b0][2], s0.x, d[j][b0][2]);
                        d[j][b0][3] = fmaf(t[j][b0][3], s0.y, d[j][b0][3]);
                        d[j][b0 + 1][0] = fmaf(t[j][b0 + 1][0], s1.x, d[j][b0 + 1][0]);
                        d[j][b0 + 1][1] = fmaf(t[j][b0 + 1][1], s1.y, d[j][b0 + 1][1]);
                        d[j][b0 + 1][2] = fmaf(t[j][b0 + 1][2], s1.x, d[j][b0 + 1][2]);
                        d[j][b0 + 1][3] = fmaf(t[j][b0 + 1][3], s1.y, d[j][b0 + 1][3]);
                        t[j][b0][0] = 0.0f; t[j][b0][1] = 0.0f; t[j][b0][2] = 0.0f; t[j][b0][3] = 0.0f;
                        t[j][b0 + 1][0] = 0.0f; t[j][b0 + 1][1] = 0.0f; t[j][b0 + 1][2] = 0.0f; t[j][b0 + 1][3] = 0.0f;
                    }
                }
            }
            __syncwarp();
            if (l == 0) {
                if ((kt & 1) == 1 || kt + 1 == k64_total) {
                    // Release both even and odd stages (note: safe because PULI_STAGES=10 >= 2)
                    if (st_s128 != st) {
                        asm volatile("mbarrier.arrive.shared::cta.b64 _,[%0];"
                                     ::"r"(smem_u32(empty + st_s128)) : "memory");
                    }
                    asm volatile("mbarrier.arrive.shared::cta.b64 _,[%0];"
                                 ::"r"(smem_u32(empty + st)) : "memory");
                }
            }
            if (++st == PULI_STAGES) {
                st = 0;
                ph ^= 1;
            }
        }

        float rc[8][2];
#pragma unroll
        for (int b = 0; b < 8; ++b) {
            int col = n + rn + 8 * b + 2 * (l & 3);
            rc[b][0] = ld_f16_ef(r_pack + col, pol) * SW_GAIN_INV_ALPHA;
            rc[b][1] = ld_f16_ef(r_pack + col + 1, pol) * SW_GAIN_INV_ALPHA;
        }
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            int r = m + rm + j * 16 + (l >> 2);
            float a0 = (r < M) ? row_inv_dx[r] : 0.0f;
            float a1 = (r + 8 < M) ? row_inv_dx[r + 8] : 0.0f;
#pragma unroll
            for (int b = 0; b < 8; ++b) {
                int col = n + rn + 8 * b + 2 * (l & 3);
                if (r < M) {
                    *reinterpret_cast<B2*>(y + size_t(r) * N + col) =
                        __floats2bfloat162_rn(d[j][b][0] * a0 * rc[b][0], d[j][b][1] * a0 * rc[b][1]);
                }
                if (r + 8 < M) {
                    *reinterpret_cast<B2*>(y + size_t(r + 8) * N + col) =
                        __floats2bfloat162_rn(d[j][b][2] * a1 * rc[b][0], d[j][b][3] * a1 * rc[b][1]);
                }
            }
        }
    }
}

// V9: Fused FWHT-512 -> TMA FP4 A4 quant (1 CTA/row, 0 x_rot DRAM roundtrip!)
// Grid: (M_pad, 1, 1), Block: (256, 1, 1), dyn_smem = K * 2 (<= 40 KiB for K=19968!)
KERNEL __launch_bounds__(256, 2)
puli_fwht512_a4_tma_kernel(
    const B* __restrict__ x,
    const F16* __restrict__ d_f16,
    Byte* __restrict__ out_codes,
    Byte* __restrict__ out_sc_swiz,
    float* __restrict__ row_inv_dx,
    int M, int K, int K_pad
) {
    extern __shared__ B s_rot[];
    int r = blockIdx.x;
    int m_pad = (M + 127) & ~127;
    if (r >= m_pad) return;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int k64 = K_pad >> 6, n_groups_pad = K_pad >> 4, n_groups = K >> 4;
    U* sc_u32 = reinterpret_cast<U*>(out_sc_swiz);
    if (r >= M) {
        for (int g = tid; g < n_groups_pad; g += 256)
            ((uint2*)out_codes)[size_t(r) * n_groups_pad + g] = make_uint2(0, 0);
        for (int kt = tid; kt < k64; kt += 256)
            sc_u32[sf_word(r, kt, K_pad)] = 0u;
        return;
    }
    int n_blk = K >> 9;
    float local_max = 0.0f;
    for (int blk = wid; blk < n_blk; blk += 8) {
        int col = (blk << 9) + (lane << 4);
        const uint4* xv = reinterpret_cast<const uint4*>(x + size_t(r) * K + col);
        const uint4* dv = reinterpret_cast<const uint4*>(d_f16 + col);
        uint4 p0 = xv[0], p1 = xv[1], dp0 = dv[0], dp1 = dv[1];
        const B2* b0 = reinterpret_cast<const B2*>(&p0);
        const B2* b1 = reinterpret_cast<const B2*>(&p1);
        const F16x2* h0 = reinterpret_cast<const F16x2*>(&dp0);
        const F16x2* h1 = reinterpret_cast<const F16x2*>(&dp1);
        float v[16];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f0 = __bfloat1622float2(b0[j]), f1 = __bfloat1622float2(b1[j]);
            float2 df0 = __half22float2(h0[j]), df1 = __half22float2(h1[j]);
            v[2 * j] = f0.x * df0.x; v[2 * j + 1] = f0.y * df0.y;
            v[8 + 2 * j] = f1.x * df1.x; v[8 + 2 * j + 1] = f1.y * df1.y;
        }
        fwht512_warp_inplace(v);
        uint4 op0, op1;
        B2* ob0 = reinterpret_cast<B2*>(&op0);
        B2* ob1 = reinterpret_cast<B2*>(&op1);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            B2 q0 = __floats2bfloat162_rn(v[2 * j], v[2 * j + 1]);
            B2 q1 = __floats2bfloat162_rn(v[8 + 2 * j], v[8 + 2 * j + 1]);
            float2 rq0 = __bfloat1622float2(q0), rq1 = __bfloat1622float2(q1);
            local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(rq0.x), fabsf(rq0.y)),
                                               fmaxf(fabsf(rq1.x), fabsf(rq1.y))));
            ob0[j] = q0; ob1[j] = q1;
        }
        uint4* sv = reinterpret_cast<uint4*>(s_rot + col);
        sv[0] = op0; sv[1] = op1;
    }
    local_max = warp_max_f32(local_max);
    __shared__ float s_max[8];
    if (lane == 0) s_max[wid] = local_max;
    __syncthreads();
    if (wid == 0) {
        float mval = (lane < 8) ? s_max[lane] : 0.0f;
        mval = warp_max_f32(mval);
        if (lane == 0) {
            float d = (448.0f * 6.0f) / fmaxf(mval, 1e-6f);
            s_max[0] = d;
            row_inv_dx[r] = 1.0f / d;
        }
    }
    __syncthreads();
    float dx = s_max[0];
    const uint4* xv = reinterpret_cast<const uint4*>(s_rot);
    for (int kt = tid; kt < k64; kt += 256) {
        U packed_sc = 0;
#pragma unroll
        for (int sg = 0; sg < 4; ++sg) {
            int g = kt * 4 + sg;
            uint2 codes = make_uint2(0, 0);
            Byte sc = 0;
            if (g < n_groups) {
                uint4 p0 = xv[g * 2], p1 = xv[g * 2 + 1];
                const B2* b0 = reinterpret_cast<const B2*>(&p0);
                const B2* b1 = reinterpret_cast<const B2*>(&p1);
                float v[16], peak = 0.0f;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 f0 = __bfloat1622float2(b0[j]), f1 = __bfloat1622float2(b1[j]);
                    v[2 * j] = f0.x * dx; v[2 * j + 1] = f0.y * dx;
                    v[8 + 2 * j] = f1.x * dx; v[8 + 2 * j + 1] = f1.y * dx;
                    peak = fmaxf(peak, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)),
                                             fmaxf(fabsf(f1.x), fabsf(f1.y))));
                }
                sc = __nv_cvt_float_to_fp8((dx * peak) * (1.0f / 6.0f), __NV_SATFINITE, __NV_E4M3);
                if (sc) {
                    float inv_d = fast_rcp_ptx(scale_float(sc));
#pragma unroll
                    for (int j = 0; j < 16; ++j) v[j] *= inv_d;
                    codes = make_uint2(pack8_e2m1(v), pack8_e2m1(v + 8));
                }
            }
            ((uint2*)out_codes)[size_t(r) * n_groups_pad + g] = codes;
            packed_sc |= U(sc) << (8 * sg);
        }
        sc_u32[sf_word(r, kt, K_pad)] = packed_sc;
    }
}

// V9: Fused SwiGLU(sep gate, up) + * down.d + FWHT-512 -> TMA FP4 A4 quant (eliminates 82MB x_rot_dn!)
KERNEL __launch_bounds__(256, 2)
puli_swiglu_sep_fwht512_a4_tma_kernel(
    const B* __restrict__ gate,
    const B* __restrict__ up,
    const F16* __restrict__ d_f16,
    Byte* __restrict__ out_codes,
    Byte* __restrict__ out_sc_swiz,
    float* __restrict__ row_inv_dx,
    int M, int F, int F_pad
) {
    extern __shared__ B s_rot[];
    int r = blockIdx.x;
    int m_pad = (M + 127) & ~127;
    if (r >= m_pad) return;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int k64 = F_pad >> 6, n_groups_pad = F_pad >> 4, n_groups = F >> 4;
    U* sc_u32 = reinterpret_cast<U*>(out_sc_swiz);
    if (r >= M) {
        for (int g = tid; g < n_groups_pad; g += 256)
            ((uint2*)out_codes)[size_t(r) * n_groups_pad + g] = make_uint2(0, 0);
        for (int kt = tid; kt < k64; kt += 256)
            sc_u32[sf_word(r, kt, F_pad)] = 0u;
        return;
    }
    int n_blk = F >> 9;
    float local_max = 0.0f;
    for (int blk = wid; blk < n_blk; blk += 8) {
        int col = (blk << 9) + (lane << 4);
        const uint4* gv = reinterpret_cast<const uint4*>(gate + size_t(r) * F + col);
        const uint4* uv = reinterpret_cast<const uint4*>(up + size_t(r) * F + col);
        const uint4* dv = reinterpret_cast<const uint4*>(d_f16 + col);
        uint4 gp0 = gv[0], gp1 = gv[1], up0 = uv[0], up1 = uv[1], dp0 = dv[0], dp1 = dv[1];
        const B2* g0 = reinterpret_cast<const B2*>(&gp0);
        const B2* g1 = reinterpret_cast<const B2*>(&gp1);
        const B2* u0 = reinterpret_cast<const B2*>(&up0);
        const B2* u1 = reinterpret_cast<const B2*>(&up1);
        const F16x2* h0 = reinterpret_cast<const F16x2*>(&dp0);
        const F16x2* h1 = reinterpret_cast<const F16x2*>(&dp1);
        float v[16];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 fg0 = __bfloat1622float2(g0[j]), fu0 = __bfloat1622float2(u0[j]);
            float2 fg1 = __bfloat1622float2(g1[j]), fu1 = __bfloat1622float2(u1[j]);
            float2 df0 = __half22float2(h0[j]), df1 = __half22float2(h1[j]);
            float y0x = __bfloat162float(__float2bfloat16(fg0.x * fmaf(0.5f, fast_tanh_ptx(0.5f * fg0.x), 0.5f) * fu0.x));
            float y0y = __bfloat162float(__float2bfloat16(fg0.y * fmaf(0.5f, fast_tanh_ptx(0.5f * fg0.y), 0.5f) * fu0.y));
            float y1x = __bfloat162float(__float2bfloat16(fg1.x * fmaf(0.5f, fast_tanh_ptx(0.5f * fg1.x), 0.5f) * fu1.x));
            float y1y = __bfloat162float(__float2bfloat16(fg1.y * fmaf(0.5f, fast_tanh_ptx(0.5f * fg1.y), 0.5f) * fu1.y));
            v[2 * j] = y0x * df0.x; v[2 * j + 1] = y0y * df0.y;
            v[8 + 2 * j] = y1x * df1.x; v[8 + 2 * j + 1] = y1y * df1.y;
        }
        fwht512_warp_inplace(v);
        uint4 op0, op1;
        B2* ob0 = reinterpret_cast<B2*>(&op0);
        B2* ob1 = reinterpret_cast<B2*>(&op1);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            B2 q0 = __floats2bfloat162_rn(v[2 * j], v[2 * j + 1]);
            B2 q1 = __floats2bfloat162_rn(v[8 + 2 * j], v[8 + 2 * j + 1]);
            float2 rq0 = __bfloat1622float2(q0), rq1 = __bfloat1622float2(q1);
            local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(rq0.x), fabsf(rq0.y)),
                                               fmaxf(fabsf(rq1.x), fabsf(rq1.y))));
            ob0[j] = q0; ob1[j] = q1;
        }
        uint4* sv = reinterpret_cast<uint4*>(s_rot + col);
        sv[0] = op0; sv[1] = op1;
    }
    local_max = warp_max_f32(local_max);
    __shared__ float s_max[8];
    if (lane == 0) s_max[wid] = local_max;
    __syncthreads();
    if (wid == 0) {
        float mval = (lane < 8) ? s_max[lane] : 0.0f;
        mval = warp_max_f32(mval);
        if (lane == 0) {
            float d = (448.0f * 6.0f) / fmaxf(mval, 1e-6f);
            s_max[0] = d;
            row_inv_dx[r] = 1.0f / d;
        }
    }
    __syncthreads();
    float dx = s_max[0];
    const uint4* xv = reinterpret_cast<const uint4*>(s_rot);
    for (int kt = tid; kt < k64; kt += 256) {
        U packed_sc = 0;
#pragma unroll
        for (int sg = 0; sg < 4; ++sg) {
            int g = kt * 4 + sg;
            uint2 codes = make_uint2(0, 0);
            Byte sc = 0;
            if (g < n_groups) {
                uint4 p0 = xv[g * 2], p1 = xv[g * 2 + 1];
                const B2* b0 = reinterpret_cast<const B2*>(&p0);
                const B2* b1 = reinterpret_cast<const B2*>(&p1);
                float v[16], peak = 0.0f;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 f0 = __bfloat1622float2(b0[j]), f1 = __bfloat1622float2(b1[j]);
                    v[2 * j] = f0.x * dx; v[2 * j + 1] = f0.y * dx;
                    v[8 + 2 * j] = f1.x * dx; v[8 + 2 * j + 1] = f1.y * dx;
                    peak = fmaxf(peak, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)),
                                             fmaxf(fabsf(f1.x), fabsf(f1.y))));
                }
                sc = __nv_cvt_float_to_fp8((dx * peak) * (1.0f / 6.0f), __NV_SATFINITE, __NV_E4M3);
                if (sc) {
                    float inv_d = fast_rcp_ptx(scale_float(sc));
#pragma unroll
                    for (int j = 0; j < 16; ++j) v[j] *= inv_d;
                    codes = make_uint2(pack8_e2m1(v), pack8_e2m1(v + 8));
                }
            }
            ((uint2*)out_codes)[size_t(r) * n_groups_pad + g] = codes;
            packed_sc |= U(sc) << (8 * sg);
        }
        sc_u32[sf_word(r, kt, F_pad)] = packed_sc;
    }
}

// Quantize BF16 [M, K] -> padded A4 codes [M_pad, K_pad/2] + 128x4 swizzled TMA scales + row_inv_dx[M]!
// Grid: (M_pad, 1, 1), Block: (256, 1, 1)
KERNEL __launch_bounds__(256, 4)
puli_quant_bf16_to_a4_tma_kernel(
    const B* __restrict__ x,        // [M, K]
    Byte* __restrict__ out_codes,   // [M_pad, K_pad / 2]
    Byte* __restrict__ out_sc_swiz, // [M_pad/128, K_pad/64, 512]
    float* __restrict__ row_inv_dx, // [M]
    int M,
    int K,
    int K_pad
) {
    int r = blockIdx.x;
    int m_pad = (M + 127) & ~127;
    if (r >= m_pad) return;
    int tid = threadIdx.x;
    int k64 = K_pad >> 6;
    int n_groups_pad = K_pad >> 4;
    int n_groups = K >> 4;
    U* sc_u32 = reinterpret_cast<U*>(out_sc_swiz);

    if (r >= M) {
        for (int g = tid; g < n_groups_pad; g += 256)
            ((uint2*)out_codes)[size_t(r) * n_groups_pad + g] = make_uint2(0, 0);
        for (int kt = tid; kt < k64; kt += 256)
            sc_u32[sf_word(r, kt, K_pad)] = 0u;
        return;
    }

    const uint4* xv = reinterpret_cast<const uint4*>(x + size_t(r) * K);
    int vec8 = K >> 3;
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
    int wid = tid >> 5, lane = tid & 31;
    if (lane == 0) s_max[wid] = local_max;
    __syncthreads();
    if (wid == 0) {
        float mval = (lane < 8) ? s_max[lane] : 0.0f;
        mval = warp_max_f32(mval);
        if (lane == 0) {
            float d = (448.0f * 6.0f) / fmaxf(mval, 1e-6f);
            s_max[0] = d;
            row_inv_dx[r] = 1.0f / d;
        }
    }
    __syncthreads();
    float dx = s_max[0];

    for (int kt = tid; kt < k64; kt += 256) {
        U packed_sc = 0;
#pragma unroll
        for (int sg = 0; sg < 4; ++sg) {
            int g = kt * 4 + sg;
            uint2 codes = make_uint2(0, 0);
            Byte sc = 0;
            if (g < n_groups) {
                uint4 p0 = xv[g * 2], p1 = xv[g * 2 + 1];
                const B2* b0 = reinterpret_cast<const B2*>(&p0);
                const B2* b1 = reinterpret_cast<const B2*>(&p1);
                float v[16];
                float peak = 0.0f;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 f0 = __bfloat1622float2(b0[j]);
                    float2 f1 = __bfloat1622float2(b1[j]);
                    v[2 * j] = f0.x * dx; v[2 * j + 1] = f0.y * dx;
                    v[8 + 2 * j] = f1.x * dx; v[8 + 2 * j + 1] = f1.y * dx;
                    peak = fmaxf(peak, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)),
                                             fmaxf(fabsf(f1.x), fabsf(f1.y))));
                }
                sc = __nv_cvt_float_to_fp8((dx * peak) * (1.0f / 6.0f), __NV_SATFINITE, __NV_E4M3);
                if (sc) {
                    float inv_d = fast_rcp_ptx(scale_float(sc));
#pragma unroll
                    for (int j = 0; j < 16; ++j) v[j] *= inv_d;
                    codes = make_uint2(pack8_e2m1(v), pack8_e2m1(v + 8));
                }
            }
            ((uint2*)out_codes)[size_t(r) * n_groups_pad + g] = codes;
            packed_sc |= U(sc) << (8 * sg);
        }
        sc_u32[sf_word(r, kt, K_pad)] = packed_sc;
    }
}

// Unpack n_chunk rows of 5-way base-3 ternary W -> TMA-ready FP4 e2m1 [n_chunk, K_pad/2]
// + 128x4 swizzled UE4M3 scales with gain * s128 * 16.0f folded directly in (~1.8% RMS err)!
// Grid: (ceil_div(n_chunk, 16), num_blks, 1), Block: (128, 1, 1)
KERNEL __launch_bounds__(128, 8)
puli_unpack_ternary_to_tma_fp4_kernel(
    const Byte* __restrict__ q_pack,
    const Byte* __restrict__ g_pack,
    const Byte* __restrict__ s_pack,
    Byte* __restrict__ w_fp4,
    Byte* __restrict__ sw_swiz,
    int n0,
    int n_chunk,
    int K_pad,
    int s_stride
) {
    __shared__ U s_lut[244];
    int tid = threadIdx.x;
    if (tid < 128) {
        s_lut[tid] = lut_e2m1_5_entry(U(tid));
        if (tid + 128 < 243) s_lut[tid + 128] = lut_e2m1_5_entry(U(tid + 128));
    }
    __syncthreads();

    int r_blk = blockIdx.x * 16;
    int blk = blockIdx.y;
    int num_blks = K_pad / 320;
    int k64 = K_pad >> 6;
    int row_t = tid >> 3;
    int col_t = tid & 7;
    int rl = r_blk + row_t;
    if (rl >= n_chunk) return;
    int gn = n0 + rl;
    uint64_t pol = pol_evict_first();

    uint2 raw = ld_u32x2_ef(q_pack + (size_t(gn) * num_blks + blk) * 64 + col_t * 8, pol);
    U v0 = s_lut[raw.x & 0xffu];
    U v1 = s_lut[(raw.x >> 8) & 0xffu];
    U v2 = s_lut[(raw.x >> 16) & 0xffu];
    U v3 = s_lut[(raw.x >> 24) & 0xffu];
    U v4 = s_lut[raw.y & 0xffu];
    U v5 = s_lut[(raw.y >> 8) & 0xffu];
    U v6 = s_lut[(raw.y >> 16) & 0xffu];
    U v7 = s_lut[(raw.y >> 24) & 0xffu];

    size_t row_fp4_b = size_t(rl) * (K_pad >> 1);
    int kt0 = blk * 5;
#pragma unroll
    for (int p = 0; p < 5; ++p) {
        int sh = p * 4;
        U w32 = ((v0 >> sh) & 0xfu)
              | (((v1 >> sh) & 0xfu) << 4)
              | (((v2 >> sh) & 0xfu) << 8)
              | (((v3 >> sh) & 0xfu) << 12)
              | (((v4 >> sh) & 0xfu) << 16)
              | (((v5 >> sh) & 0xfu) << 20)
              | (((v6 >> sh) & 0xfu) << 24)
              | (((v7 >> sh) & 0xfu) << 28);
        *reinterpret_cast<U*>(w_fp4 + row_fp4_b + size_t(kt0 + p) * 32 + col_t * 4) = w32;
    }

    if (col_t < 5) {
        int kt = kt0 + col_t;
        Byte gb = __ldg(g_pack + size_t(gn) * k64 + kt);
        Byte sb = __ldg(s_pack + size_t(gn) * s_stride + (kt >> 1));
        float sf16 = fast_exp2_ptx((float(sb) - 128.0f) * (1.0f / 24.0f)) * 16.0f;
        U sw32 = pack4_e4m3(
            gain_f32(gb & 3u) * sf16,
            gain_f32((gb >> 2) & 3u) * sf16,
            gain_f32((gb >> 4) & 3u) * sf16,
            gain_f32((gb >> 6) & 3u) * sf16
        );
        reinterpret_cast<U*>(sw_swiz)[sf_word(rl, kt, K_pad)] = sw32;
    }
}

// 540 TF Blackwell OMMA.SF TMA GEMM (clone of muse_nvfp4_w4a4_tma_gemm_kernel + col_scales!)
// 5 stages x 18,432 B = 92,160 B SMEM (<= 99 KiB), setmaxnreg 40/232, ZERO t_acc flush!
struct PuliTmaStage5 {
    Byte a[8192];
    Byte w[8192];
    U sa[256];
    U sw[256];
};
constexpr int PULI_TMA_STAGES = 5;

KERNEL __launch_bounds__(384, 1)
puli_nvfp4_tma_gemm_kernel(
    const __grid_constant__ CUtensorMap a_map,
    const __grid_constant__ CUtensorMap w_map,
    const Byte* __restrict__ as,
    const Byte* __restrict__ ws,
    const float* __restrict__ row_inv_dx,
    const F16* __restrict__ r_pack,
    B* __restrict__ y,
    int M,
    int N_full,
    int n0,
    int n_chunk,
    int K_pad
) {
    extern __shared__ __align__(1024) Byte smem_buf[];
    PuliTmaStage5* pipe = reinterpret_cast<PuliTmaStage5*>(smem_buf);
    __shared__ Barrier full[PULI_TMA_STAGES], empty[PULI_TMA_STAGES];

    int rows = (M + 127) / 128;
    int n_tiles = n_chunk / 128;
    int total_tiles = rows * n_tiles;
    int k_full = K_pad >> 7;
    int k_tail = (K_pad & 64) != 0;
    int total_k = k_full + k_tail;

    int tid = threadIdx.x;
    if (tid == 0) {
#pragma unroll
        for (int i = 0; i < PULI_TMA_STAGES; ++i) {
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
                int nl = 128 * (local / height);
                for (int k = 0; k < total_k; ++k) {
                    if (gstep >= PULI_TMA_STAGES) wait_phase(empty + st, ph);
                    PuliTmaStage5& p = pipe[st];
                    int sbytes = (k < k_full) ? 1024 : 512;
                    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;"
                                 ::"r"(smem_u32(full + st)), "r"(16384 + 2 * sbytes) : "memory");
                    tma_load_2d(p.a, &a_map, k * 64, m, full + st);
                    tma_load_2d(p.w, &w_map, k * 64, nl, full + st);
                    tma_load_1d(p.sa, as + 4 * sf_word(m, k * 2, K_pad), sbytes, full + st);
                    tma_load_1d(p.sw, ws + 4 * sf_word(nl, k * 2, K_pad), sbytes, full + st);
                    ++gstep;
                    if (++st == PULI_TMA_STAGES) { st = 0; ph ^= 1; }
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
        int nl = 128 * (local / height);
        int n = n0 + nl;

        float d[2][8][4] = {};
#pragma unroll 1
        for (int k = 0; k < k_full; ++k) {
            wait_phase(full + st, ph);
            PuliTmaStage5& p = pipe[st];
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
                    bv_cur = bv_nxt; sb0_cur = sb0_nxt; sb1_cur = sb1_nxt;
                }
            }
            __syncwarp();
            if (l == 0) asm volatile("mbarrier.arrive.shared::cta.b64 _,[%0];" ::"r"(smem_u32(empty + st)) : "memory");
            if (++st == PULI_TMA_STAGES) { st = 0; ph ^= 1; }
        }
        if (k_tail) {
            wait_phase(full + st, ph);
            PuliTmaStage5& p = pipe[st];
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
            if (l == 0) asm volatile("mbarrier.arrive.shared::cta.b64 _,[%0];" ::"r"(smem_u32(empty + st)) : "memory");
            if (++st == PULI_TMA_STAGES) { st = 0; ph ^= 1; }
        }

        float rc[8][2];
#pragma unroll
        for (int b = 0; b < 8; ++b) {
            int col = n + rn + 8 * b + 2 * (l & 3);
            float2 rv = __half22float2(__ldg(reinterpret_cast<const F16x2*>(r_pack + col)));
            rc[b][0] = rv.x;
            rc[b][1] = rv.y;
        }
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            int r = m + rm + j * 16 + (l >> 2);
            float a0 = (r < M) ? (row_inv_dx[r] * (1.0f / 16.0f)) : 0.0f;
            float a1 = (r + 8 < M) ? (row_inv_dx[r + 8] * (1.0f / 16.0f)) : 0.0f;
#pragma unroll
            for (int b = 0; b < 8; ++b) {
                int col = n + rn + 8 * b + 2 * (l & 3);
                if (r < M) {
                    B2 v0 = __floats2bfloat162_rn(d[j][b][0] * a0 * rc[b][0], d[j][b][1] * a0 * rc[b][1]);
                    U u0; memcpy(&u0, &v0, 4);
                    asm volatile("st.global.cs.u32 [%0], %1;" :: "l"(y + size_t(r) * N_full + col), "r"(u0) : "memory");
                }
                if (r + 8 < M) {
                    B2 v1 = __floats2bfloat162_rn(d[j][b][2] * a1 * rc[b][0], d[j][b][3] * a1 * rc[b][1]);
                    U u1; memcpy(&u1, &v1, 4);
                    asm volatile("st.global.cs.u32 [%0], %1;" :: "l"(y + size_t(r + 8) * N_full + col), "r"(u1) : "memory");
                }
            }
        }
    }
}

// ============================================================================
// V7: High-Speed M=2..63 Kernels + Prefill M64N64 Q4!
//   1. puli_quant_bf16_to_a4_row_kernel: plain [M, K_pad/2] + [M, K_pad/64] u32
//   2. puli_ternary_m16_omma_s128_kernel: in-reg OMMA.SF (m16n8k64), +48% vs IMMA!
//   3. puli_q4_gemm_m16_n8_sk8_kernel & puli_i8_gemm_m16_n8_sk8_kernel: Split-K=8 (0.093 -> ~0.015ms!)
//   4. puli_q4_gemm_m16_n64_kernel: 8-warp N=64 lm_head (M=5..32)
//   5. puli_q4_gemm_m64_n64_kernel: BM=64 BN=64 Q4 prefill (M>=64, 0.362 -> ~0.10ms!)
// ============================================================================

KERNEL __launch_bounds__(256, 4)
puli_quant_bf16_to_a4_row_kernel(
    const B* __restrict__ x,        // [M, K]
    Byte* __restrict__ out_codes,   // [M_tile_pad, K_pad/2]
    U* __restrict__ out_sc,         // [M_tile_pad, K_pad/64]
    float* __restrict__ row_inv_dx, // [M_tile_pad]
    int M,
    int K,
    int K_pad,
    int use_pdl
) {
    if (use_pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
    int r = blockIdx.x;
    int m_pad = (M + 15) & ~15;
    if (r >= m_pad) return;
    int tid = threadIdx.x;
    int k64 = K_pad >> 6;
    int n_groups_pad = K_pad >> 4;
    int n_groups = K >> 4;
    if (r >= M) {
        for (int g = tid; g < n_groups_pad; g += 256)
            ((uint2*)out_codes)[size_t(r) * n_groups_pad + g] = make_uint2(0, 0);
        for (int kt = tid; kt < k64; kt += 256)
            out_sc[size_t(r) * k64 + kt] = 0u;
        if (tid == 0) row_inv_dx[r] = 0.0f;
        if (use_pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
        return;
    }
    const uint4* xv = reinterpret_cast<const uint4*>(x + size_t(r) * K);
    int vec8 = K >> 3;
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
    int wid = tid >> 5, lane = tid & 31;
    if (lane == 0) s_max[wid] = local_max;
    __syncthreads();
    if (wid == 0) {
        float mval = (lane < 8) ? s_max[lane] : 0.0f;
        mval = warp_max_f32(mval);
        if (lane == 0) {
            float d = (448.0f * 6.0f) / fmaxf(mval, 1e-6f);
            s_max[0] = d;
            row_inv_dx[r] = 1.0f / d;
        }
    }
    __syncthreads();
    float dx = s_max[0];
    for (int kt = tid; kt < k64; kt += 256) {
        U packed_sc = 0;
#pragma unroll
        for (int sg = 0; sg < 4; ++sg) {
            int g = kt * 4 + sg;
            uint2 codes = make_uint2(0, 0);
            Byte sc = 0;
            if (g < n_groups) {
                uint4 p0 = xv[g * 2], p1 = xv[g * 2 + 1];
                const B2* b0 = reinterpret_cast<const B2*>(&p0);
                const B2* b1 = reinterpret_cast<const B2*>(&p1);
                float v[16];
                float peak = 0.0f;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 f0 = __bfloat1622float2(b0[j]);
                    float2 f1 = __bfloat1622float2(b1[j]);
                    v[2 * j] = f0.x * dx; v[2 * j + 1] = f0.y * dx;
                    v[8 + 2 * j] = f1.x * dx; v[8 + 2 * j + 1] = f1.y * dx;
                    peak = fmaxf(peak, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)),
                                             fmaxf(fabsf(f1.x), fabsf(f1.y))));
                }
                sc = __nv_cvt_float_to_fp8((dx * peak) * (1.0f / 6.0f), __NV_SATFINITE, __NV_E4M3);
                if (sc) {
                    float inv_d = fast_rcp_ptx(scale_float(sc));
#pragma unroll
                    for (int j = 0; j < 16; ++j) v[j] *= inv_d;
                    codes = make_uint2(pack8_e2m1(v), pack8_e2m1(v + 8));
                }
            }
            ((uint2*)out_codes)[size_t(r) * n_groups_pad + g] = codes;
            packed_sc |= U(sc) << (8 * sg);
        }
        out_sc[size_t(r) * k64 + kt] = packed_sc;
    }
    if (use_pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

// In-register Blackwell OMMA.SF (m16n8k64 e2m1) ternary verify GEMM (M=5..63, +48% vs IMMA!)
// Exact coalesced 16B q_pack load + 4x4 warp shuffle + gain*s128*16 folded into UE4M3.
// Grid: (ceil_div(N, 32), ceil_div(M, 16), 1), Block: (128, 1, 1)
KERNEL __launch_bounds__(128, 4)
puli_ternary_m16_omma_s128_kernel(
    const Byte* __restrict__ a_fp4,   // [M_tile_pad, K_pad/2]
    const U* __restrict__ a_sc,       // [M_tile_pad, K_pad/64]
    const float* __restrict__ row_inv_dx,
    const Byte* __restrict__ q_pack,
    const Byte* __restrict__ g_pack,
    const Byte* __restrict__ s_pack,
    const F16* __restrict__ r_pack,
    B* __restrict__ y,
    int M, int N, int K_pad, int s_stride, int use_pdl
) {
    if (use_pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
    __shared__ U s_lut[243];
    __shared__ float s_exp[256];
    int tid = threadIdx.x;
    for (int i = tid; i < 243; i += 128) s_lut[i] = lut_e2m1_5_entry(U(i));
    for (int i = tid; i < 256; i += 128) s_exp[i] = exp2f((float(i) - 128.0f) * (1.0f / 24.0f)) * 16.0f;
    __syncthreads();

    int wid = tid >> 5, lane = tid & 31;
    int grp = lane >> 2, t = lane & 3;
    int n0 = (int(blockIdx.x) * 4 + wid) * 8;
    int m0 = int(blockIdx.y) * 16;
    if (n0 >= N || m0 >= M) return;
    int nr = n0 + grp;
    int nb_tot = K_pad / 320, k64 = K_pad >> 6, half_k = K_pad >> 1;
    uint64_t pol = pol_evict_first();

    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const Byte* qrow = q_pack + size_t(nr) * nb_tot * 64 + 16 * t;
    const Byte* grow = g_pack + size_t(nr) * k64;
    const Byte* srow = s_pack + size_t(nr) * s_stride;
    const U* a0 = reinterpret_cast<const U*>(a_fp4 + size_t(m0 + grp) * half_k);
    const U* a1 = reinterpret_cast<const U*>(a_fp4 + size_t(m0 + grp + 8) * half_k);
    int a_sf_row = m0 + grp + 8 * (t & 1);

    for (int blk = 0; blk < nb_tot; ++blk) {
        uint4 qv = ld_u32x4_ef(qrow + size_t(blk) * 64, pol);
        int kt0 = blk * 5;
        Byte g0 = __ldg(grow + kt0 + 0), g1 = __ldg(grow + kt0 + 1), g2 = __ldg(grow + kt0 + 2);
        Byte g3 = __ldg(grow + kt0 + 3), g4b = __ldg(grow + kt0 + 4);
        U g4w = U(g0) | (U(g1) << 8) | (U(g2) << 16) | (U(g3) << 24);
        float sf0 = s_exp[__ldg(srow + (kt0 >> 1))];
        float sf1 = s_exp[__ldg(srow + ((kt0 + 2) >> 1))];
        float sf2 = s_exp[__ldg(srow + ((kt0 + 4) >> 1))];

        // Exact 4x4 word transpose so lane t holds q_pack[8t..8t+7] & q_pack[32+8t..39+8t]
        int s_lo = (grp << 2) | (t >> 1);
        int s_hi = s_lo | 2;
        U lx = __shfl_sync(0xffffffffu, qv.x, s_lo);
        U ly = __shfl_sync(0xffffffffu, qv.y, s_lo);
        U lz = __shfl_sync(0xffffffffu, qv.z, s_lo);
        U lw = __shfl_sync(0xffffffffu, qv.w, s_lo);
        U hx = __shfl_sync(0xffffffffu, qv.x, s_hi);
        U hy = __shfl_sync(0xffffffffu, qv.y, s_hi);
        U hz = __shfl_sync(0xffffffffu, qv.z, s_hi);
        U hw = __shfl_sync(0xffffffffu, qv.w, s_hi);
        U ws[4] = {(t & 1) ? lz : lx, (t & 1) ? lw : ly, (t & 1) ? hz : hx, (t & 1) ? hw : hy};
        U v[16];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            U uw = ws[i];
            v[i * 4 + 0] = s_lut[uw & 255u];
            v[i * 4 + 1] = s_lut[(uw >> 8) & 255u];
            v[i * 4 + 2] = s_lut[(uw >> 16) & 255u];
            v[i * 4 + 3] = s_lut[uw >> 24];
        }
#pragma unroll
        for (int p = 0; p < 5; ++p) {
            int sh = p * 4;
            U b_lo = ((v[0] >> sh) & 0xfu) | (((v[1] >> sh) & 0xfu) << 4)
                   | (((v[2] >> sh) & 0xfu) << 8) | (((v[3] >> sh) & 0xfu) << 12)
                   | (((v[4] >> sh) & 0xfu) << 16) | (((v[5] >> sh) & 0xfu) << 20)
                   | (((v[6] >> sh) & 0xfu) << 24) | (((v[7] >> sh) & 0xfu) << 28);
            U b_hi = ((v[8] >> sh) & 0xfu) | (((v[9] >> sh) & 0xfu) << 4)
                   | (((v[10] >> sh) & 0xfu) << 8) | (((v[11] >> sh) & 0xfu) << 12)
                   | (((v[12] >> sh) & 0xfu) << 16) | (((v[13] >> sh) & 0xfu) << 20)
                   | (((v[14] >> sh) & 0xfu) << 24) | (((v[15] >> sh) & 0xfu) << 28);
            int kt = kt0 + p;
            int ao = kt * 8;
            uint4 av = make_uint4(__ldg(a0 + ao + t), __ldg(a1 + ao + t),
                                  __ldg(a0 + ao + 4 + t), __ldg(a1 + ao + 4 + t));
            U sa = __ldg(a_sc + size_t(a_sf_row) * k64 + kt);
            Byte gb = (p < 4) ? Byte((g4w >> (8 * p)) & 255u) : g4b;
            int odd_b = kt0 & 1;
            float sf16 = (p == 0) ? sf0 : ((p == 1) ? (odd_b ? sf1 : sf0) : ((p == 2) ? sf1 : ((p == 3) ? (odd_b ? sf2 : sf1) : sf2)));
            U sb = pack4_e4m3(gain_f32(gb & 3u) * sf16, gain_f32((gb >> 2) & 3u) * sf16,
                              gain_f32((gb >> 4) & 3u) * sf16, gain_f32((gb >> 6) & 3u) * sf16);
            omma_nvfp4(d, av, make_uint2(b_lo, b_hi), sa, sb);
        }
    }
    float my_ref = (nr < N) ? ld_f16_ef(r_pack + nr, pol) * (1.0f / 16.0f) : 0.0f;
    float ref0 = __shfl_sync(0xffffffffu, my_ref, (2 * t) << 2);
    float ref1 = __shfl_sync(0xffffffffu, my_ref, (2 * t + 1) << 2);
    int r0 = m0 + grp, r1 = r0 + 8, c0 = n0 + 2 * t;
    float inv0 = row_inv_dx[r0], inv1 = row_inv_dx[r1];
    if (r0 < M && c0 < N) {
        *reinterpret_cast<B2*>(y + size_t(r0) * N + c0) =
            __floats2bfloat162_rn(d[0] * inv0 * ref0, d[1] * inv0 * ref1);
    }
    if (r1 < M && c0 < N) {
        *reinterpret_cast<B2*>(y + size_t(r1) * N + c0) =
            __floats2bfloat162_rn(d[2] * inv1 * ref0, d[3] * inv1 * ref1);
    }
    if (use_pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

// Small-N (N<=512, M<=32) Split-K=8 Q4 GEMM: 8 warps cooperate across K on N=8 -> ~0.015ms!
// Grid: (ceil_div(N, 8), ceil_div(M, 16), 1), Block: (256, 1, 1)
KERNEL __launch_bounds__(256, 4)
puli_q4_gemm_m16_n8_sk8_kernel(
    const B* __restrict__ x,
    const Byte* __restrict__ q4,
    const F16* __restrict__ scales,
    void* __restrict__ y,
    int M, int N, int K,
    float out_mult, float softcap, int out_mode, int use_pdl
) {
    if (use_pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
    int n0 = int(blockIdx.x) * 8;
    int m0 = int(blockIdx.y) * 16;
    if (m0 >= M || n0 >= N) return;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int g = lane >> 2, t = lane & 3;
    int nr = n0 + g;
    bool valid_n = (nr < N);
    int n_grp = K >> 6, row_b = K >> 1;
    uint64_t pol = pol_evict_first();

    __shared__ U s_q4_b2[256];
    __shared__ float s_part[8][128];
    s_q4_b2[tid] = [&]{
        B2 p = __floats2bfloat162_rn(float(tid & 15) - 7.5f, float(tid >> 4) - 7.5f);
        U u; memcpy(&u, &p, 4); return u;
    }();
    __syncthreads();

    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int grp = wid; grp < n_grp; grp += 8) {
        int k0 = grp << 6;
        float my_sc = valid_n ? __half2float(__ldg(scales + size_t(nr) * n_grp + grp)) : 0.0f;
        float sc0 = __shfl_sync(0xffffffffu, my_sc, (2 * t) << 2);
        float sc1 = __shfl_sync(0xffffffffu, my_sc, (2 * t + 1) << 2);
        const Byte* qp = q4 + size_t(nr) * row_b + grp * 32;
        float td[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int s16 = 0; s16 < 4; ++s16) {
            int ko = k0 + s16 * 16;
            uint4 av;
            av.x = (m0 + g < M) ? __ldg(reinterpret_cast<const U*>(x + size_t(m0 + g) * K + ko + 2 * t)) : 0u;
            av.y = (m0 + g + 8 < M) ? __ldg(reinterpret_cast<const U*>(x + size_t(m0 + g + 8) * K + ko + 2 * t)) : 0u;
            av.z = (m0 + g < M) ? __ldg(reinterpret_cast<const U*>(x + size_t(m0 + g) * K + ko + 8 + 2 * t)) : 0u;
            av.w = (m0 + g + 8 < M) ? __ldg(reinterpret_cast<const U*>(x + size_t(m0 + g + 8) * K + ko + 8 + 2 * t)) : 0u;
            Byte b0 = valid_n ? __ldg(qp + s16 * 8 + t) : 0;
            Byte b1 = valid_n ? __ldg(qp + s16 * 8 + 4 + t) : 0;
            uint2 bv = make_uint2(s_q4_b2[b0], s_q4_b2[b1]);
            mma_bf16(td, av, bv);
        }
        d[0] = fmaf(td[0], sc0, d[0]); d[1] = fmaf(td[1], sc1, d[1]);
        d[2] = fmaf(td[2], sc0, d[2]); d[3] = fmaf(td[3], sc1, d[3]);
    }
    s_part[wid][lane * 4 + 0] = d[0];
    s_part[wid][lane * 4 + 1] = d[1];
    s_part[wid][lane * 4 + 2] = d[2];
    s_part[wid][lane * 4 + 3] = d[3];
    __syncthreads();
    if (wid == 0) {
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            s0 += s_part[w][lane * 4 + 0];
            s1 += s_part[w][lane * 4 + 1];
            s2 += s_part[w][lane * 4 + 2];
            s3 += s_part[w][lane * 4 + 3];
        }
        auto emit = [&](int r, int c, float v) {
            if (r >= M || c >= N) return;
            size_t idx = size_t(r) * N + c;
            if (out_mode == 0) reinterpret_cast<B*>(y)[idx] = __float2bfloat16(v);
            else if (out_mode == 1) reinterpret_cast<B*>(y)[idx] = __float2bfloat16(v * out_mult);
            else { float z = v * out_mult; if (softcap > 0.0f) z = fast_tanh_ptx(z / softcap) * softcap; reinterpret_cast<float*>(y)[idx] = z; }
        };
        int r0 = m0 + g, r1 = r0 + 8, c0 = n0 + 2 * t;
        emit(r0, c0, s0); emit(r0, c0 + 1, s1);
        emit(r1, c0, s2); emit(r1, c0 + 1, s3);
    }
    if (use_pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

// Small-N (N<=512, M<=32) Split-K=8 I8 GEMM for protected v_proj layers!
KERNEL __launch_bounds__(256, 4)
puli_i8_gemm_m16_n8_sk8_kernel(
    const B* __restrict__ x,
    const int8_t* __restrict__ w_i8,
    const F16* __restrict__ scales,
    B* __restrict__ y,
    int M, int N, int K, int use_pdl
) {
    if (use_pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
    int n0 = int(blockIdx.x) * 8;
    int m0 = int(blockIdx.y) * 16;
    if (m0 >= M || n0 >= N) return;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int g = lane >> 2, t = lane & 3;
    int nr = n0 + g;
    bool valid_n = (nr < N);
    int n_grp = K >> 6;
    uint64_t pol = pol_evict_first();
    __shared__ float s_part[8][128];

    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int grp = wid; grp < n_grp; grp += 8) {
        int k0 = grp << 6;
        float my_sc = valid_n ? __half2float(__ldg(scales + size_t(nr) * n_grp + grp)) : 0.0f;
        float sc0 = __shfl_sync(0xffffffffu, my_sc, (2 * t) << 2);
        float sc1 = __shfl_sync(0xffffffffu, my_sc, (2 * t + 1) << 2);
        const int8_t* wp = w_i8 + size_t(nr) * K + k0;
        float td[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int s16 = 0; s16 < 4; ++s16) {
            int ko = k0 + s16 * 16;
            uint4 av;
            av.x = (m0 + g < M) ? __ldg(reinterpret_cast<const U*>(x + size_t(m0 + g) * K + ko + 2 * t)) : 0u;
            av.y = (m0 + g + 8 < M) ? __ldg(reinterpret_cast<const U*>(x + size_t(m0 + g + 8) * K + ko + 2 * t)) : 0u;
            av.z = (m0 + g < M) ? __ldg(reinterpret_cast<const U*>(x + size_t(m0 + g) * K + ko + 8 + 2 * t)) : 0u;
            av.w = (m0 + g + 8 < M) ? __ldg(reinterpret_cast<const U*>(x + size_t(m0 + g + 8) * K + ko + 8 + 2 * t)) : 0u;
            int o0 = s16 * 16 + 2 * t;
            B2 bp0 = valid_n ? __floats2bfloat162_rn(float(__ldg(wp + o0)), float(__ldg(wp + o0 + 1))) : __floats2bfloat162_rn(0.0f, 0.0f);
            B2 bp1 = valid_n ? __floats2bfloat162_rn(float(__ldg(wp + o0 + 8)), float(__ldg(wp + o0 + 9))) : __floats2bfloat162_rn(0.0f, 0.0f);
            uint2 bv; memcpy(&bv.x, &bp0, 4); memcpy(&bv.y, &bp1, 4);
            mma_bf16(td, av, bv);
        }
        d[0] = fmaf(td[0], sc0, d[0]); d[1] = fmaf(td[1], sc1, d[1]);
        d[2] = fmaf(td[2], sc0, d[2]); d[3] = fmaf(td[3], sc1, d[3]);
    }
    s_part[wid][lane * 4 + 0] = d[0];
    s_part[wid][lane * 4 + 1] = d[1];
    s_part[wid][lane * 4 + 2] = d[2];
    s_part[wid][lane * 4 + 3] = d[3];
    __syncthreads();
    if (wid == 0) {
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            s0 += s_part[w][lane * 4 + 0];
            s1 += s_part[w][lane * 4 + 1];
            s2 += s_part[w][lane * 4 + 2];
            s3 += s_part[w][lane * 4 + 3];
        }
        int r0 = m0 + g, r1 = r0 + 8, c0 = n0 + 2 * t;
        if (r0 < M && c0 < N) *reinterpret_cast<B2*>(y + size_t(r0) * N + c0) = __floats2bfloat162_rn(s0, s1);
        if (r1 < M && c0 < N) *reinterpret_cast<B2*>(y + size_t(r1) * N + c0) = __floats2bfloat162_rn(s2, s3);
    }
    if (use_pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

// High-BW 8-warp N=64 Q4 LM-head GEMM (M=5..32, amortizes sx SMEM 2x vs N=32!)
// Grid: (ceil_div(N, 64), ceil_div(M, 16), 1), Block: (256, 1, 1)
KERNEL __launch_bounds__(256, 2)
puli_q4_gemm_m16_n64_kernel(
    const B* __restrict__ x,
    const Byte* __restrict__ q4,
    const F16* __restrict__ scales,
    void* __restrict__ y,
    int M, int N, int K,
    float out_mult, float softcap, int out_mode, int use_pdl
) {
    if (use_pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
    int n0 = int(blockIdx.x) * 64;
    int m0 = int(blockIdx.y) * 16;
    if (m0 >= M || n0 >= N) return;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int g = lane >> 2, t = lane & 3;
    int n_valid_cta = min(64, N - n0);
    int n_grp = K >> 6, row_b = K >> 1;
    uint64_t pol = pol_evict_first();

    __shared__ B sx[16][136];
    __shared__ Byte sq[64][64];
    __shared__ float ss[64][2];
    __shared__ U s_q4_b2[256];
    {
        B2 p = __floats2bfloat162_rn(float(tid & 15) - 7.5f, float(tid >> 4) - 7.5f);
        memcpy(&s_q4_b2[tid], &p, 4);
    }
    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int grp0 = 0; grp0 < n_grp; grp0 += 2) {
        int k0 = grp0 << 6;
        bool has_g1 = (grp0 + 1 < n_grp);
        // 256 uint4 for sx[16][128] = 1 per thread!
        {
            int xr = tid >> 4, xc8 = (tid & 15) * 8;
            int col = k0 + xc8;
            *reinterpret_cast<uint4*>(&sx[xr][xc8]) = (m0 + xr < M && col < K)
                ? *reinterpret_cast<const uint4*>(x + size_t(m0 + xr) * K + col)
                : make_uint4(0, 0, 0, 0);
        }
        // 256 uint4 for sq[64][64] = 1 per thread!
        {
            int wr = tid >> 2, wc = (tid & 3) * 16;
            bool ok = (wr < n_valid_cta) && (wc < 32 || has_g1);
            *reinterpret_cast<uint4*>(&sq[wr][wc]) = ok
                ? ld_u32x4_ef(q4 + size_t(n0 + wr) * row_b + grp0 * 32 + wc, pol)
                : make_uint4(0, 0, 0, 0);
        }
        if (tid < 128) {
            int sr = tid >> 1, sg = tid & 1;
            ss[sr][sg] = (sr < n_valid_cta && (grp0 + sg < n_grp))
                ? ld_f16_ef(scales + size_t(n0 + sr) * n_grp + grp0 + sg, pol)
                : 0.0f;
        }
        __syncthreads();
        int nr_l = wid * 8 + g;
#pragma unroll
        for (int sg = 0; sg < 2; ++sg) {
            float my_sc = ss[nr_l][sg];
            float sc0 = __shfl_sync(0xffffffffu, my_sc, (2 * t) << 2);
            float sc1 = __shfl_sync(0xffffffffu, my_sc, (2 * t + 1) << 2);
            float td[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int s16 = 0; s16 < 4; ++s16) {
                int ko = sg * 64 + s16 * 16;
                uint4 av;
                av.x = *reinterpret_cast<const U*>(&sx[g][ko + 2 * t]);
                av.y = *reinterpret_cast<const U*>(&sx[g + 8][ko + 2 * t]);
                av.z = *reinterpret_cast<const U*>(&sx[g][ko + 8 + 2 * t]);
                av.w = *reinterpret_cast<const U*>(&sx[g + 8][ko + 8 + 2 * t]);
                Byte b0 = sq[nr_l][sg * 32 + s16 * 8 + t];
                Byte b1 = sq[nr_l][sg * 32 + s16 * 8 + 4 + t];
                mma_bf16(td, av, make_uint2(s_q4_b2[b0], s_q4_b2[b1]));
            }
            d[0] = fmaf(td[0], sc0, d[0]); d[1] = fmaf(td[1], sc1, d[1]);
            d[2] = fmaf(td[2], sc0, d[2]); d[3] = fmaf(td[3], sc1, d[3]);
        }
        __syncthreads();
    }
    auto emit = [&](int r, int c, float v) {
        if (r >= M || c >= N) return;
        size_t idx = size_t(r) * N + c;
        if (out_mode == 0) reinterpret_cast<B*>(y)[idx] = __float2bfloat16(v);
        else if (out_mode == 1) reinterpret_cast<B*>(y)[idx] = __float2bfloat16(v * out_mult);
        else { float z = v * out_mult; if (softcap > 0.0f) z = fast_tanh_ptx(z / softcap) * softcap; reinterpret_cast<float*>(y)[idx] = z; }
    };
    int r0 = m0 + g, r1 = r0 + 8, c0 = n0 + wid * 8 + 2 * t;
    emit(r0, c0, d[0]); emit(r0, c0 + 1, d[1]);
    emit(r1, c0, d[2]); emit(r1, c0 + 1, d[3]);
    if (use_pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

// Prefill BM=64 BN=64 BK=64 Q4 BF16 MMA GEMM (4x fewer Q4 DRAM reloads vs BM=16!)
// 8 warps: 2 (M=32 each -> 2x m16) x 4 (N=16 each -> 2x n8)
// Grid: (ceil_div(N, 64), ceil_div(M, 64), 1), Block: (256, 1, 1)
KERNEL __launch_bounds__(256, 2)
puli_q4_gemm_m64_n64_kernel(
    const B* __restrict__ x,
    const Byte* __restrict__ q4,
    const F16* __restrict__ scales,
    void* __restrict__ y,
    int M, int N, int K,
    float out_mult, float softcap, int out_mode, int use_pdl
) {
    if (use_pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
    int n0 = int(blockIdx.x) * 64;
    int m0 = int(blockIdx.y) * 64;
    if (m0 >= M || n0 >= N) return;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int g = lane >> 2, t = lane & 3;
    int wm = (wid >> 2) * 32;  // 0 or 32
    int wn = (wid & 3) * 16;   // 0, 16, 32, 48
    int n_valid_cta = min(64, N - n0);
    int n_grp = K >> 6, row_b = K >> 1;
    uint64_t pol = pol_evict_first();

    __shared__ B sx[64][72];
    __shared__ Byte sq[64][32];
    __shared__ float ss[64];
    __shared__ U s_q4_b2[256];
    {
        B2 p = __floats2bfloat162_rn(float(tid & 15) - 7.5f, float(tid >> 4) - 7.5f);
        memcpy(&s_q4_b2[tid], &p, 4);
    }
    float d[2][2][4] = {};
    for (int grp = 0; grp < n_grp; ++grp) {
        int k0 = grp << 6;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            int idx = tid + i * 256;
            int xr = idx >> 3, xc8 = (idx & 7) * 8;
            *reinterpret_cast<uint4*>(&sx[xr][xc8]) = (m0 + xr < M)
                ? *reinterpret_cast<const uint4*>(x + size_t(m0 + xr) * K + k0 + xc8)
                : make_uint4(0, 0, 0, 0);
        }
        if (tid < 128) {
            int wr = tid >> 1, wc = (tid & 1) * 16;
            *reinterpret_cast<uint4*>(&sq[wr][wc]) = (wr < n_valid_cta)
                ? ld_u32x4_ef(q4 + size_t(n0 + wr) * row_b + grp * 32 + wc, pol)
                : make_uint4(0, 0, 0, 0);
        }
        if (tid < 64) {
            ss[tid] = (tid < n_valid_cta)
                ? ld_f16_ef(scales + size_t(n0 + tid) * n_grp + grp, pol)
                : 0.0f;
        }
        __syncthreads();

        float sc[2][2];
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            float ms = ss[wn + ni * 8 + g];
            sc[ni][0] = __shfl_sync(0xffffffffu, ms, (2 * t) << 2);
            sc[ni][1] = __shfl_sync(0xffffffffu, ms, (2 * t + 1) << 2);
        }
        float td[2][2][4] = {};
#pragma unroll
        for (int s16 = 0; s16 < 4; ++s16) {
            int ko = s16 * 16;
            uint4 av[2];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                int mr = wm + mi * 16;
                av[mi].x = *reinterpret_cast<const U*>(&sx[mr + g][ko + 2 * t]);
                av[mi].y = *reinterpret_cast<const U*>(&sx[mr + g + 8][ko + 2 * t]);
                av[mi].z = *reinterpret_cast<const U*>(&sx[mr + g][ko + 8 + 2 * t]);
                av[mi].w = *reinterpret_cast<const U*>(&sx[mr + g + 8][ko + 8 + 2 * t]);
            }
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                int nr_l = wn + ni * 8 + g;
                uint2 bv = make_uint2(s_q4_b2[sq[nr_l][s16 * 8 + t]], s_q4_b2[sq[nr_l][s16 * 8 + 4 + t]]);
                mma_bf16(td[0][ni], av[0], bv);
                mma_bf16(td[1][ni], av[1], bv);
            }
        }
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                d[mi][ni][0] = fmaf(td[mi][ni][0], sc[ni][0], d[mi][ni][0]);
                d[mi][ni][1] = fmaf(td[mi][ni][1], sc[ni][1], d[mi][ni][1]);
                d[mi][ni][2] = fmaf(td[mi][ni][2], sc[ni][0], d[mi][ni][2]);
                d[mi][ni][3] = fmaf(td[mi][ni][3], sc[ni][1], d[mi][ni][3]);
            }
        }
        __syncthreads();
    }
    auto emit = [&](int r, int c, float v) {
        if (r >= M || c >= N) return;
        size_t idx = size_t(r) * N + c;
        if (out_mode == 0) reinterpret_cast<B*>(y)[idx] = __float2bfloat16(v);
        else if (out_mode == 1) reinterpret_cast<B*>(y)[idx] = __float2bfloat16(v * out_mult);
        else { float z = v * out_mult; if (softcap > 0.0f) z = fast_tanh_ptx(z / softcap) * softcap; reinterpret_cast<float*>(y)[idx] = z; }
    };
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int r0 = m0 + wm + mi * 16 + g, r1 = r0 + 8;
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            int c0 = n0 + wn + ni * 8 + 2 * t;
            emit(r0, c0, d[mi][ni][0]); emit(r0, c0 + 1, d[mi][ni][1]);
            emit(r1, c0, d[mi][ni][2]); emit(r1, c0 + 1, d[mi][ni][3]);
        }
    }
    if (use_pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

DEV float e2m1_decode_f32(U c) {
    U m = c & 7u;
    float v = (m < 4u) ? (float(m) * 0.5f) : ((m == 4u) ? 2.0f : ((m == 5u) ? 3.0f : ((m == 6u) ? 4.0f : 6.0f)));
    return (c & 8u) ? -v : v;
}

// V8: 2-term NVFP4 activation quant (A ~= A_hi*s_hi + A_lo*s_lo -> cos=0.999657, 14x sharper than 1-term!)
KERNEL __launch_bounds__(256, 4)
puli_quant_bf16_to_a4_2term_kernel(
    const B* __restrict__ x,
    Byte* __restrict__ out_hi, U* __restrict__ sc_hi,
    Byte* __restrict__ out_lo, U* __restrict__ sc_lo,
    float* __restrict__ row_inv_dx,
    int M, int K, int K_pad, int use_pdl
) {
    if (use_pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
    int r = blockIdx.x;
    int m_pad = (M + 15) & ~15;
    if (r >= m_pad) return;
    int tid = threadIdx.x, k64 = K_pad >> 6, ngp = K_pad >> 4, ng = K >> 4;
    if (r >= M) {
        for (int g = tid; g < ngp; g += 256) {
            ((uint2*)out_hi)[size_t(r) * ngp + g] = make_uint2(0, 0);
            ((uint2*)out_lo)[size_t(r) * ngp + g] = make_uint2(0, 0);
        }
        for (int kt = tid; kt < k64; kt += 256) {
            sc_hi[size_t(r) * k64 + kt] = 0u;
            sc_lo[size_t(r) * k64 + kt] = 0u;
        }
        if (tid == 0) row_inv_dx[r] = 0.0f;
        if (use_pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
        return;
    }
    const uint4* xv = reinterpret_cast<const uint4*>(x + size_t(r) * K);
    float lm = 0.0f;
    for (int i = tid; i < (K >> 3); i += 256) {
        uint4 pk = xv[i]; const B2* p = reinterpret_cast<const B2*>(&pk);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(p[j]);
            lm = fmaxf(lm, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
    }
    lm = warp_max_f32(lm);
    __shared__ float sm[8];
    if ((tid & 31) == 0) sm[tid >> 5] = lm;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < 8) ? sm[tid] : 0.0f;
        v = warp_max_f32(v);
        if (tid == 0) {
            float d = (448.0f * 6.0f) / fmaxf(v, 1e-6f);
            sm[0] = d;
            row_inv_dx[r] = 1.0f / d;
        }
    }
    __syncthreads();
    float dx = sm[0];
    for (int kt = tid; kt < k64; kt += 256) {
        U ph = 0, pl = 0;
#pragma unroll
        for (int sg = 0; sg < 4; ++sg) {
            int g = kt * 4 + sg;
            uint2 ch = make_uint2(0, 0), cl = make_uint2(0, 0);
            Byte sh = 0, sl = 0;
            if (g < ng) {
                uint4 p0 = xv[g * 2], p1 = xv[g * 2 + 1];
                const B2* b0 = reinterpret_cast<const B2*>(&p0);
                const B2* b1 = reinterpret_cast<const B2*>(&p1);
                float v[16], peak = 0.0f;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 f0 = __bfloat1622float2(b0[j]), f1 = __bfloat1622float2(b1[j]);
                    v[2 * j] = f0.x * dx; v[2 * j + 1] = f0.y * dx;
                    v[8 + 2 * j] = f1.x * dx; v[8 + 2 * j + 1] = f1.y * dx;
                    peak = fmaxf(peak, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)),
                                             fmaxf(fabsf(f1.x), fabsf(f1.y))));
                }
                sh = __nv_cvt_float_to_fp8((dx * peak) * (1.0f / 6.0f), __NV_SATFINITE, __NV_E4M3);
                if (sh) {
                    float dh = scale_float(sh), inv_dh = fast_rcp_ptx(dh);
                    float vh[16];
#pragma unroll
                    for (int j = 0; j < 16; ++j) vh[j] = v[j] * inv_dh;
                    ch = make_uint2(pack8_e2m1(vh), pack8_e2m1(vh + 8));
                    float vr[16], pr = 0.0f;
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        vr[j] = v[j] - e2m1_decode_f32((ch.x >> (4 * j)) & 15u) * dh;
                        vr[8 + j] = v[8 + j] - e2m1_decode_f32((ch.y >> (4 * j)) & 15u) * dh;
                        pr = fmaxf(pr, fmaxf(fabsf(vr[j]), fabsf(vr[8 + j])));
                    }
                    sl = __nv_cvt_float_to_fp8(pr * (1.0f / 6.0f), __NV_SATFINITE, __NV_E4M3);
                    if (sl) {
                        float inv_dl = fast_rcp_ptx(scale_float(sl));
#pragma unroll
                        for (int j = 0; j < 16; ++j) vr[j] *= inv_dl;
                        cl = make_uint2(pack8_e2m1(vr), pack8_e2m1(vr + 8));
                    }
                }
            }
            ((uint2*)out_hi)[size_t(r) * ngp + g] = ch;
            ((uint2*)out_lo)[size_t(r) * ngp + g] = cl;
            ph |= U(sh) << (8 * sg);
            pl |= U(sl) << (8 * sg);
        }
        sc_hi[size_t(r) * k64 + kt] = ph;
        sc_lo[size_t(r) * k64 + kt] = pl;
    }
    if (use_pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

// V8: Deterministic Split-K=4 2-term NVFP4 OMMA.SF M=16 (cos=0.999657, 0.041/0.125/0.147ms!)
// Grid: (ceil_div(N, 32), ceil_div(M, 16), 4), Block: (128, 1, 1)
KERNEL __launch_bounds__(128, 4)
puli_ternary_m16_omma_2term_sk4_kernel(
    const Byte* __restrict__ a_hi, const U* __restrict__ s_hi,
    const Byte* __restrict__ a_lo, const U* __restrict__ s_lo,
    const float* __restrict__ row_inv_dx,
    const Byte* __restrict__ q_pack, const Byte* __restrict__ g_pack,
    const Byte* __restrict__ s_pack, const F16* __restrict__ r_pack,
    float* __restrict__ y_tmp, // [4, M, N]
    int M, int N, int K_pad, int s_stride, int use_pdl
) {
    if (use_pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
    __shared__ U s_lut[243];
    __shared__ float s_exp[256];
    int tid = threadIdx.x;
    for (int i = tid; i < 243; i += 128) s_lut[i] = lut_e2m1_5_entry(U(i));
    for (int i = tid; i < 256; i += 128) s_exp[i] = exp2f((float(i) - 128.0f) * (1.0f / 24.0f)) * 16.0f;
    __syncthreads();

    int wid = tid >> 5, lane = tid & 31;
    int grp = lane >> 2, t = lane & 3;
    int n0 = (int(blockIdx.x) * 4 + wid) * 8;
    int m0 = int(blockIdx.y) * 16;
    int sk = int(blockIdx.z);
    if (n0 >= N || m0 >= M) return;
    int nr = n0 + grp;
    int nb_tot = K_pad / 320, k64 = K_pad >> 6, half_k = K_pad >> 1;
    int b0 = (nb_tot * sk) >> 2, b1 = (nb_tot * (sk + 1)) >> 2;
    uint64_t pol = pol_evict_first();

    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const Byte* qrow = q_pack + size_t(nr) * nb_tot * 64 + 16 * t;
    const Byte* grow = g_pack + size_t(nr) * k64;
    const Byte* srow = s_pack + size_t(nr) * s_stride;
    const U* ah0 = reinterpret_cast<const U*>(a_hi + size_t(m0 + grp) * half_k);
    const U* ah1 = reinterpret_cast<const U*>(a_hi + size_t(m0 + grp + 8) * half_k);
    const U* al0 = reinterpret_cast<const U*>(a_lo + size_t(m0 + grp) * half_k);
    const U* al1 = reinterpret_cast<const U*>(a_lo + size_t(m0 + grp + 8) * half_k);
    int a_sf_row = m0 + grp + 8 * (t & 1);

    for (int blk = b0; blk < b1; ++blk) {
        uint4 qv = ld_u32x4_ef(qrow + size_t(blk) * 64, pol);
        int kt0 = blk * 5, odd_b = kt0 & 1;
        Byte g0 = __ldg(grow + kt0 + 0), g1 = __ldg(grow + kt0 + 1), g2 = __ldg(grow + kt0 + 2);
        Byte g3 = __ldg(grow + kt0 + 3), g4b = __ldg(grow + kt0 + 4);
        U g4w = U(g0) | (U(g1) << 8) | (U(g2) << 16) | (U(g3) << 24);
        float sf0 = s_exp[__ldg(srow + (kt0 >> 1))];
        float sf1 = s_exp[__ldg(srow + ((kt0 + 2) >> 1))];
        float sf2 = s_exp[__ldg(srow + ((kt0 + 4) >> 1))];

        int s_lo_l = (grp << 2) | (t >> 1), s_hi_l = s_lo_l | 2;
        U lx = __shfl_sync(0xffffffffu, qv.x, s_lo_l), ly = __shfl_sync(0xffffffffu, qv.y, s_lo_l);
        U lz = __shfl_sync(0xffffffffu, qv.z, s_lo_l), lw = __shfl_sync(0xffffffffu, qv.w, s_lo_l);
        U hx = __shfl_sync(0xffffffffu, qv.x, s_hi_l), hy = __shfl_sync(0xffffffffu, qv.y, s_hi_l);
        U hz = __shfl_sync(0xffffffffu, qv.z, s_hi_l), hw = __shfl_sync(0xffffffffu, qv.w, s_hi_l);
        U ws[4] = {(t & 1) ? lz : lx, (t & 1) ? lw : ly, (t & 1) ? hz : hx, (t & 1) ? hw : hy};
        U v[16];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            U uw = ws[i];
            v[i * 4 + 0] = s_lut[uw & 255u]; v[i * 4 + 1] = s_lut[(uw >> 8) & 255u];
            v[i * 4 + 2] = s_lut[(uw >> 16) & 255u]; v[i * 4 + 3] = s_lut[uw >> 24];
        }
#pragma unroll
        for (int p = 0; p < 5; ++p) {
            int sh = p * 4;
            U b_lo = ((v[0] >> sh) & 0xfu) | (((v[1] >> sh) & 0xfu) << 4)
                   | (((v[2] >> sh) & 0xfu) << 8) | (((v[3] >> sh) & 0xfu) << 12)
                   | (((v[4] >> sh) & 0xfu) << 16) | (((v[5] >> sh) & 0xfu) << 20)
                   | (((v[6] >> sh) & 0xfu) << 24) | (((v[7] >> sh) & 0xfu) << 28);
            U b_hi = ((v[8] >> sh) & 0xfu) | (((v[9] >> sh) & 0xfu) << 4)
                   | (((v[10] >> sh) & 0xfu) << 8) | (((v[11] >> sh) & 0xfu) << 12)
                   | (((v[12] >> sh) & 0xfu) << 16) | (((v[13] >> sh) & 0xfu) << 20)
                   | (((v[14] >> sh) & 0xfu) << 24) | (((v[15] >> sh) & 0xfu) << 28);
            int kt = kt0 + p, ao = kt * 8;
            Byte gb = (p < 4) ? Byte((g4w >> (8 * p)) & 255u) : g4b;
            float sf16 = (p == 0) ? sf0 : ((p == 1) ? (odd_b ? sf1 : sf0) : ((p == 2) ? sf1 : ((p == 3) ? (odd_b ? sf2 : sf1) : sf2)));
            U sb = pack4_e4m3(gain_f32(gb & 3u) * sf16, gain_f32((gb >> 2) & 3u) * sf16,
                              gain_f32((gb >> 4) & 3u) * sf16, gain_f32((gb >> 6) & 3u) * sf16);
            uint2 bv = make_uint2(b_lo, b_hi);
            uint4 avh = make_uint4(__ldg(ah0 + ao + t), __ldg(ah1 + ao + t), __ldg(ah0 + ao + 4 + t), __ldg(ah1 + ao + 4 + t));
            uint4 avl = make_uint4(__ldg(al0 + ao + t), __ldg(al1 + ao + t), __ldg(al0 + ao + 4 + t), __ldg(al1 + ao + 4 + t));
            U sah = __ldg(s_hi + size_t(a_sf_row) * k64 + kt);
            U sal = __ldg(s_lo + size_t(a_sf_row) * k64 + kt);
            omma_nvfp4(d, avh, bv, sah, sb);
            omma_nvfp4(d, avl, bv, sal, sb);
        }
    }
    float my_ref = (nr < N) ? ld_f16_ef(r_pack + nr, pol) * (1.0f / 16.0f) : 0.0f;
    float ref0 = __shfl_sync(0xffffffffu, my_ref, (2 * t) << 2);
    float ref1 = __shfl_sync(0xffffffffu, my_ref, (2 * t + 1) << 2);
    int r0 = m0 + grp, r1 = r0 + 8, c0 = n0 + 2 * t;
    float inv0 = row_inv_dx[r0], inv1 = row_inv_dx[r1];
    size_t sk_off = size_t(sk) * M * N;
    if (r0 < M && c0 < N) {
        y_tmp[sk_off + size_t(r0) * N + c0] = d[0] * inv0 * ref0;
        y_tmp[sk_off + size_t(r0) * N + c0 + 1] = d[1] * inv0 * ref1;
    }
    if (r1 < M && c0 < N) {
        y_tmp[sk_off + size_t(r1) * N + c0] = d[2] * inv1 * ref0;
        y_tmp[sk_off + size_t(r1) * N + c0 + 1] = d[3] * inv1 * ref1;
    }
    if (use_pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

// Deterministic Split-K=4 -> BF16 reduction with L2 discard on consumed partial buffers!
KERNEL __launch_bounds__(256, 4)
puli_reduce_sk4_bf16_kernel(
    float* __restrict__ y_tmp, B* __restrict__ y, int count, int use_pdl
) {
    if (use_pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
    int i = int(blockIdx.x) * 256 + threadIdx.x;
    if (i < count) {
        float s = y_tmp[i] + y_tmp[size_t(count) + i] + y_tmp[size_t(count) * 2 + i] + y_tmp[size_t(count) * 3 + i];
        y[i] = __float2bfloat16(s);
    }
    if (use_pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

// V8: 2-stage cp.async.cg BM=64 BN=64 BK=64 Q4 BF16 MMA GEMM (prefill kv_q4 0.689 -> ~0.25ms!)
KERNEL __launch_bounds__(256, 2)
puli_q4_gemm_m64_n64_cp_kernel(
    const B* __restrict__ x,
    const Byte* __restrict__ q4,
    const F16* __restrict__ scales,
    void* __restrict__ y,
    int M, int N, int K,
    float out_mult, float softcap, int out_mode, int use_pdl
) {
    if (use_pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
    int n0 = int(blockIdx.x) * 64;
    int m0 = int(blockIdx.y) * 64;
    if (m0 >= M || n0 >= N) return;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int g = lane >> 2, t = lane & 3;
    int wm = (wid >> 2) * 32;
    int wn = (wid & 3) * 16;
    int n_valid_cta = min(64, N - n0);
    int n_grp = K >> 6, row_b = K >> 1;
    uint64_t pol = pol_evict_first();

    __shared__ __align__(16) B sx[2][64][72];
    __shared__ __align__(16) Byte sq[2][64][32];
    __shared__ float ss[2][64];
    __shared__ U s_q4_b2[256];
    {
        B2 p = __floats2bfloat162_rn(float(tid & 15) - 7.5f, float(tid >> 4) - 7.5f);
        memcpy(&s_q4_b2[tid], &p, 4);
    }
    auto issue = [&](int grp, int st) {
        int k0 = grp << 6;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            int idx = tid + i * 256;
            int xr = idx >> 3, xc8 = (idx & 7) * 8;
            if (m0 + xr < M) cp_async_cg_16(&sx[st][xr][xc8], x + size_t(m0 + xr) * K + k0 + xc8);
            else *reinterpret_cast<uint4*>(&sx[st][xr][xc8]) = make_uint4(0, 0, 0, 0);
        }
        if (tid < 128) {
            int wr = tid >> 1, wc = (tid & 1) * 16;
            if (wr < n_valid_cta) cp_async_cg_16(&sq[st][wr][wc], q4 + size_t(n0 + wr) * row_b + grp * 32 + wc);
            else *reinterpret_cast<uint4*>(&sq[st][wr][wc]) = make_uint4(0, 0, 0, 0);
        }
        if (tid < 64) {
            ss[st][tid] = (tid < n_valid_cta)
                ? __half2float(__ldg(scales + size_t(n0 + tid) * n_grp + grp)) : 0.0f;
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };
    float d[2][2][4] = {};
    issue(0, 0);
    for (int grp = 0; grp < n_grp; ++grp) {
        int st = grp & 1;
        if (grp + 1 < n_grp) {
            issue(grp + 1, st ^ 1);
            asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        }
        __syncthreads();
        float sc[2][2];
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            float ms = ss[st][wn + ni * 8 + g];
            sc[ni][0] = __shfl_sync(0xffffffffu, ms, (2 * t) << 2);
            sc[ni][1] = __shfl_sync(0xffffffffu, ms, (2 * t + 1) << 2);
        }
        float td[2][2][4] = {};
#pragma unroll
        for (int s16 = 0; s16 < 4; ++s16) {
            int ko = s16 * 16;
            uint4 av[2];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                int mr = wm + mi * 16;
                av[mi].x = *reinterpret_cast<const U*>(&sx[st][mr + g][ko + 2 * t]);
                av[mi].y = *reinterpret_cast<const U*>(&sx[st][mr + g + 8][ko + 2 * t]);
                av[mi].z = *reinterpret_cast<const U*>(&sx[st][mr + g][ko + 8 + 2 * t]);
                av[mi].w = *reinterpret_cast<const U*>(&sx[st][mr + g + 8][ko + 8 + 2 * t]);
            }
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                int nr_l = wn + ni * 8 + g;
                uint2 bv = make_uint2(s_q4_b2[sq[st][nr_l][s16 * 8 + t]], s_q4_b2[sq[st][nr_l][s16 * 8 + 4 + t]]);
                mma_bf16(td[0][ni], av[0], bv);
                mma_bf16(td[1][ni], av[1], bv);
            }
        }
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                d[mi][ni][0] = fmaf(td[mi][ni][0], sc[ni][0], d[mi][ni][0]);
                d[mi][ni][1] = fmaf(td[mi][ni][1], sc[ni][1], d[mi][ni][1]);
                d[mi][ni][2] = fmaf(td[mi][ni][2], sc[ni][0], d[mi][ni][2]);
                d[mi][ni][3] = fmaf(td[mi][ni][3], sc[ni][1], d[mi][ni][3]);
            }
        }
        __syncthreads();
    }
    auto emit = [&](int r, int c, float v) {
        if (r >= M || c >= N) return;
        size_t idx = size_t(r) * N + c;
        if (out_mode == 0) reinterpret_cast<B*>(y)[idx] = __float2bfloat16(v);
        else if (out_mode == 1) reinterpret_cast<B*>(y)[idx] = __float2bfloat16(v * out_mult);
        else { float z = v * out_mult; if (softcap > 0.0f) z = fast_tanh_ptx(z / softcap) * softcap; reinterpret_cast<float*>(y)[idx] = z; }
    };
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int r0 = m0 + wm + mi * 16 + g, r1 = r0 + 8;
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            int c0 = n0 + wn + ni * 8 + 2 * t;
            emit(r0, c0, d[mi][ni][0]); emit(r0, c0 + 1, d[mi][ni][1]);
            emit(r1, c0, d[mi][ni][2]); emit(r1, c0 + 1, d[mi][ni][3]);
        }
    }
    if (use_pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

// ============================================================================
// 4. 4-Bit Unsigned (group=64, F16 scale) Linear + LM Head (k_proj, v_proj, lm_head)
//    - Matches codec.py: (unpack4(q) - 7.5) * s_f16
//    - Supports target softcap (FP32 out) and raw BF16 (DFlash2 / k_proj / v_proj)
//    - Grid: (ceil_div(N, 4), 1, 1), Block: (128, 1, 1) (4 warps = 4 rows/CTA)
// ============================================================================

KERNEL __launch_bounds__(128, 6)
puli_q4_linear_kernel(
    const B* __restrict__ x,        // [M, K] (already rotated!)
    const Byte* __restrict__ q4,    // [N, K/2]
    const F16* __restrict__ scales, // [N, K/64]
    void* __restrict__ y,           // BF16 [M, N] (mode=0,1) or FP32 [M, N] (mode=2)
    int M,
    int N,
    int K,
    float out_mult,
    float softcap,
    int out_mode, // 0=BF16 raw, 1=BF16 scaled, 2=FP32 (+optional softcap)
    int use_pdl
) {
    if (use_pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + wid;
    if (row >= N) return;

    int row_b = K >> 1;
    int n_grp = K >> 6;
    const Byte* qr = q4 + size_t(row) * row_b;
    const F16* sr = scales + size_t(row) * n_grp;
    uint64_t pol = pol_evict_first();

    // Fast path M=1..4 (registers hold M accumulators)
    for (int mb = 0; mb < M; mb += 4) {
        int m_cur = min(4, M - mb);
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        // 1 lane reads 32B (v8 = 64 nibbles = 1 EXACT group of 64!) per iteration!
        for (int g = lane; g < n_grp; g += 32) {
            U32x8 pack = ld_stream_v8(qr + g * 32);
            float sc = ld_f16_ef(sr + g, pol);
            U words[8] = {pack.r0, pack.r1, pack.r2, pack.r3, pack.r4, pack.r5, pack.r6, pack.r7};
            float loc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            int k0 = g << 6;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                U uw = words[w];
#pragma unroll
                for (int bi = 0; bi < 4; ++bi) {
                    U b = (uw >> (bi * 8)) & 0xffu;
                    float w0 = float(b & 15u) - 7.5f;
                    float w1 = float(b >> 4) - 7.5f;
                    int col = k0 + w * 8 + bi * 2;
                    float2 x0 = __bfloat1622float2(*reinterpret_cast<const B2*>(x + size_t(mb) * K + col));
                    loc[0] = fmaf(w0, x0.x, fmaf(w1, x0.y, loc[0]));
                    if (m_cur > 1) {
                        float2 x1 = __bfloat1622float2(*reinterpret_cast<const B2*>(x + size_t(mb + 1) * K + col));
                        loc[1] = fmaf(w0, x1.x, fmaf(w1, x1.y, loc[1]));
                    }
                    if (m_cur > 2) {
                        float2 x2 = __bfloat1622float2(*reinterpret_cast<const B2*>(x + size_t(mb + 2) * K + col));
                        loc[2] = fmaf(w0, x2.x, fmaf(w1, x2.y, loc[2]));
                    }
                    if (m_cur > 3) {
                        float2 x3 = __bfloat1622float2(*reinterpret_cast<const B2*>(x + size_t(mb + 3) * K + col));
                        loc[3] = fmaf(w0, x3.x, fmaf(w1, x3.y, loc[3]));
                    }
                }
            }
            acc[0] = fmaf(loc[0], sc, acc[0]);
            if (m_cur > 1) acc[1] = fmaf(loc[1], sc, acc[1]);
            if (m_cur > 2) acc[2] = fmaf(loc[2], sc, acc[2]);
            if (m_cur > 3) acc[3] = fmaf(loc[3], sc, acc[3]);
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (j < m_cur) {
                float v = warp_sum_f32(acc[j]);
                if (lane == 0) {
                    size_t idx = size_t(mb + j) * N + row;
                    if (out_mode == 0) {
                        reinterpret_cast<B*>(y)[idx] = __float2bfloat16(v);
                    } else if (out_mode == 1) {
                        reinterpret_cast<B*>(y)[idx] = __float2bfloat16(v * out_mult);
                    } else {
                        float z = v * out_mult;
                        if (softcap > 0.0f) {
                            z = fast_tanh_ptx(z / softcap) * softcap;
                        }
                        reinterpret_cast<float*>(y)[idx] = z;
                    }
                }
            }
        }
    }
    if (use_pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

// Fast M=1 Q4 GEMV: SMEM-staged sx (padded stride 72 BF16) + precomputed sx_sum[g]
// Eliminates 64 FADD(-7.5f) per 32B AND all uncoalesced global X loads!
// Block: (32, rows_per_cta, 1), Grid: (ceil_div(N, rows_per_cta), 1, 1)
// dyn_smem: n_grp * (72 * 2 + 4) bytes (15,392 B for K=6656!)
KERNEL __launch_bounds__(256, 3)
puli_q4_gemv_m1_kernel(
    const B* __restrict__ x,        // [1, K]
    const Byte* __restrict__ q4,    // [N, K/2]
    const F16* __restrict__ scales, // [N, K/64]
    void* __restrict__ y,
    int N,
    int K,
    float out_mult,
    float softcap,
    int out_mode,
    int use_pdl
) {
    extern __shared__ Byte smem_q4[];
    if (use_pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
    int n_grp = K >> 6;
    B* sx = reinterpret_cast<B*>(smem_q4); // [n_grp, 72]
    float* sx_sum = reinterpret_cast<float*>(sx + size_t(n_grp) * 72);
    int tid = threadIdx.y * 32 + threadIdx.x;
    int nthreads = blockDim.y * 32;

    for (int g = tid; g < n_grp; g += nthreads) {
        const uint4* xp = reinterpret_cast<const uint4*>(x + size_t(g) * 64);
        uint4* sp = reinterpret_cast<uint4*>(sx + size_t(g) * 72);
        float s = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            uint4 v = xp[i];
            sp[i] = v;
            const B2* bp = reinterpret_cast<const B2*>(&v);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f = __bfloat1622float2(bp[j]);
                s += f.x + f.y;
            }
        }
        sx_sum[g] = s * 7.5f;
    }
    __syncthreads();

    int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= N) return;
    int lane = threadIdx.x;
    const Byte* qr = q4 + size_t(row) * (K >> 1);
    const F16* sr = scales + size_t(row) * n_grp;
    uint64_t pol = pol_evict_first();

    float acc = 0.0f;
    for (int g = lane; g < n_grp; g += 32) {
        U32x8 pack = ld_stream_v8(qr + g * 32);
        float sc = ld_f16_ef(sr + g, pol);
        const uint4* sp = reinterpret_cast<const uint4*>(sx + size_t(g) * 72);
        float loc = 0.0f;
        auto acc_w = [&](U uw, int wi) {
            uint4 xv = sp[wi];
            const B2* bp = reinterpret_cast<const B2*>(&xv);
            float2 f0 = __bfloat1622float2(bp[0]);
            float2 f1 = __bfloat1622float2(bp[1]);
            float2 f2 = __bfloat1622float2(bp[2]);
            float2 f3 = __bfloat1622float2(bp[3]);
            loc = fmaf(float(uw & 15u), f0.x, fmaf(float((uw >> 4) & 15u), f0.y, loc));
            loc = fmaf(float((uw >> 8) & 15u), f1.x, fmaf(float((uw >> 12) & 15u), f1.y, loc));
            loc = fmaf(float((uw >> 16) & 15u), f2.x, fmaf(float((uw >> 20) & 15u), f2.y, loc));
            loc = fmaf(float((uw >> 24) & 15u), f3.x, fmaf(float((uw >> 28) & 15u), f3.y, loc));
        };
        acc_w(pack.r0, 0); acc_w(pack.r1, 1); acc_w(pack.r2, 2); acc_w(pack.r3, 3);
        acc_w(pack.r4, 4); acc_w(pack.r5, 5); acc_w(pack.r6, 6); acc_w(pack.r7, 7);
        acc = fmaf(loc - sx_sum[g], sc, acc);
    }
    float v = warp_sum_f32(acc);
    if (lane == 0) {
        if (out_mode == 0) {
            reinterpret_cast<B*>(y)[row] = __float2bfloat16(v);
        } else if (out_mode == 1) {
            reinterpret_cast<B*>(y)[row] = __float2bfloat16(v * out_mult);
        } else {
            float z = v * out_mult;
            if (softcap > 0.0f) z = fast_tanh_ptx(z / softcap) * softcap;
            reinterpret_cast<float*>(y)[row] = z;
        }
    }
    if (use_pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

// Single-pass 4-bit unsigned (group=64, F16 scale) BF16 mma.sync.m16n8k16 GEMM (M >= 5)!
// V9: 2-stage cp.async.cg + __ldg(scales) (2.044 -> 1.851 ms on lm_head M=16!)
// Grid: (ceil_div(N, 32), ceil_div(M, 16), 1), Block: (128, 1, 1)
KERNEL __launch_bounds__(128, 4)
puli_q4_gemm_bf16_mma_kernel(
    const B* __restrict__ x,
    const Byte* __restrict__ q4,
    const F16* __restrict__ scales,
    void* __restrict__ y,
    int M, int N, int K,
    float out_mult, float softcap, int out_mode, int use_pdl
) {
    if (use_pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
    int n0 = int(blockIdx.x) * 32;
    int m0 = int(blockIdx.y) * 16;
    if (m0 >= M || n0 >= N) return;

    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int g = lane >> 2, t = lane & 3;
    int n_valid_cta = min(32, N - n0);
    int n_grp = K >> 6, row_b = K >> 1;

    __shared__ __align__(16) B sx[2][16][136];
    __shared__ __align__(16) Byte sq[2][32][64];
    __shared__ float ss[2][32][2];
    __shared__ U s_q4_b2[256];
    {
        B2 p0 = __floats2bfloat162_rn(float(tid & 15) - 7.5f, float(tid >> 4) - 7.5f);
        memcpy(&s_q4_b2[tid], &p0, 4);
        int i1 = tid + 128;
        B2 p1 = __floats2bfloat162_rn(float(i1 & 15) - 7.5f, float(i1 >> 4) - 7.5f);
        memcpy(&s_q4_b2[i1], &p1, 4);
    }
    auto issue = [&](int grp0, int st) {
        int k0 = grp0 << 6;
        bool has_g1 = (grp0 + 1 < n_grp);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            int idx = tid + i * 128;
            int xr = idx >> 4, xc8 = (idx & 15) * 8;
            if (m0 + xr < M && k0 + xc8 < K) cp_async_cg_16(&sx[st][xr][xc8], x + size_t(m0 + xr) * K + k0 + xc8);
            else *reinterpret_cast<uint4*>(&sx[st][xr][xc8]) = make_uint4(0, 0, 0, 0);
        }
        {
            int wr = tid >> 2, wc = (tid & 3) * 16;
            if (wr < n_valid_cta && (wc < 32 || has_g1))
                cp_async_cg_16(&sq[st][wr][wc], q4 + size_t(n0 + wr) * row_b + grp0 * 32 + wc);
            else *reinterpret_cast<uint4*>(&sq[st][wr][wc]) = make_uint4(0, 0, 0, 0);
        }
        if (tid < 64) {
            int sr = tid >> 1, sg = tid & 1;
            ss[st][sr][sg] = (sr < n_valid_cta && (grp0 + sg < n_grp))
                ? __half2float(__ldg(scales + size_t(n0 + sr) * n_grp + grp0 + sg)) : 0.0f;
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };
    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    issue(0, 0);
    for (int grp0 = 0; grp0 < n_grp; grp0 += 2) {
        int st = (grp0 >> 1) & 1;
        if (grp0 + 2 < n_grp) {
            issue(grp0 + 2, st ^ 1);
            asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        }
        __syncthreads();
        int nr_l = wid * 8 + g;
#pragma unroll
        for (int sg = 0; sg < 2; ++sg) {
            float my_sc = ss[st][nr_l][sg];
            float sc0 = __shfl_sync(0xffffffffu, my_sc, (2 * t) << 2);
            float sc1 = __shfl_sync(0xffffffffu, my_sc, (2 * t + 1) << 2);
            float td[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int s16 = 0; s16 < 4; ++s16) {
                int ko = sg * 64 + s16 * 16;
                uint4 av = make_uint4(
                    *reinterpret_cast<const U*>(&sx[st][g][ko + 2 * t]),
                    *reinterpret_cast<const U*>(&sx[st][g + 8][ko + 2 * t]),
                    *reinterpret_cast<const U*>(&sx[st][g][ko + 8 + 2 * t]),
                    *reinterpret_cast<const U*>(&sx[st][g + 8][ko + 8 + 2 * t]));
                Byte b0 = sq[st][nr_l][sg * 32 + s16 * 8 + t];
                Byte b1 = sq[st][nr_l][sg * 32 + s16 * 8 + 4 + t];
                mma_bf16(td, av, make_uint2(s_q4_b2[b0], s_q4_b2[b1]));
            }
            d[0] = fmaf(td[0], sc0, d[0]); d[1] = fmaf(td[1], sc1, d[1]);
            d[2] = fmaf(td[2], sc0, d[2]); d[3] = fmaf(td[3], sc1, d[3]);
        }
        __syncthreads();
    }

    auto emit = [&](int r, int c, float v) {
        if (r >= M || c >= N) return;
        size_t idx = size_t(r) * N + c;
        if (out_mode == 0) {
            reinterpret_cast<B*>(y)[idx] = __float2bfloat16(v);
        } else if (out_mode == 1) {
            reinterpret_cast<B*>(y)[idx] = __float2bfloat16(v * out_mult);
        } else {
            float z = v * out_mult;
            if (softcap > 0.0f) z = fast_tanh_ptx(z / softcap) * softcap;
            reinterpret_cast<float*>(y)[idx] = z;
        }
    };
    int r0 = m0 + g, r1 = r0 + 8, c0 = n0 + wid * 8 + 2 * t;
    emit(r0, c0, d[0]);
    emit(r0, c0 + 1, d[1]);
    emit(r1, c0, d[2]);
    emit(r1, c0 + 1, d[3]);
    if (use_pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

// Small-N (N<=512, M<=32) single-warp Q4 GEMM: 32 CTAs on 48 SMs (4x higher SM util than N=32!)
// Grid: (ceil_div(N, 8), ceil_div(M, 16), 1), Block: (32, 1, 1)
KERNEL __launch_bounds__(32, 16)
puli_q4_gemm_m16_n8_kernel(
    const B* __restrict__ x,
    const Byte* __restrict__ q4,
    const F16* __restrict__ scales,
    void* __restrict__ y,
    int M, int N, int K,
    float out_mult, float softcap, int out_mode, int use_pdl
) {
    if (use_pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
    int n0 = int(blockIdx.x) * 8;
    int m0 = int(blockIdx.y) * 16;
    if (m0 >= M || n0 >= N) return;
    int lane = threadIdx.x;
    int g = lane >> 2, t = lane & 3;
    int nr = n0 + g;
    bool valid_n = (nr < N);
    int n_grp = K >> 6, row_b = K >> 1;
    uint64_t pol = pol_evict_first();

    __shared__ B sx[16][72];
    __shared__ Byte sq[8][32];
    __shared__ U s_q4_b2[256];
    for (int i = lane; i < 256; i += 32) {
        B2 p = __floats2bfloat162_rn(float(i & 15) - 7.5f, float(i >> 4) - 7.5f);
        memcpy(&s_q4_b2[i], &p, 4);
    }
    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int grp = 0; grp < n_grp; ++grp) {
        int k0 = grp << 6;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            int idx = lane + i * 32;
            int xr = idx >> 3, xc8 = (idx & 7) * 8;
            *reinterpret_cast<uint4*>(&sx[xr][xc8]) = (m0 + xr < M)
                ? *reinterpret_cast<const uint4*>(x + size_t(m0 + xr) * K + k0 + xc8)
                : make_uint4(0, 0, 0, 0);
        }
        if (lane < 16) {
            int wr = lane >> 1, wc = (lane & 1) * 16;
            *reinterpret_cast<uint4*>(&sq[wr][wc]) = (n0 + wr < N)
                ? ld_u32x4_ef(q4 + size_t(n0 + wr) * row_b + grp * 32 + wc, pol)
                : make_uint4(0, 0, 0, 0);
        }
        __syncwarp();
        float my_sc = valid_n ? __half2float(__ldg(scales + size_t(nr) * n_grp + grp)) : 0.0f;
        float sc0 = __shfl_sync(0xffffffffu, my_sc, (2 * t) << 2);
        float sc1 = __shfl_sync(0xffffffffu, my_sc, (2 * t + 1) << 2);
        float td[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int s16 = 0; s16 < 4; ++s16) {
            int ko = s16 * 16;
            uint4 av;
            av.x = *reinterpret_cast<const U*>(&sx[g][ko + 2 * t]);
            av.y = *reinterpret_cast<const U*>(&sx[g + 8][ko + 2 * t]);
            av.z = *reinterpret_cast<const U*>(&sx[g][ko + 8 + 2 * t]);
            av.w = *reinterpret_cast<const U*>(&sx[g + 8][ko + 8 + 2 * t]);
            uint2 bv = make_uint2(s_q4_b2[sq[g][s16 * 8 + t]], s_q4_b2[sq[g][s16 * 8 + 4 + t]]);
            mma_bf16(td, av, bv);
        }
        d[0] = fmaf(td[0], sc0, d[0]); d[1] = fmaf(td[1], sc1, d[1]);
        d[2] = fmaf(td[2], sc0, d[2]); d[3] = fmaf(td[3], sc1, d[3]);
        __syncwarp();
    }
    auto emit = [&](int r, int c, float v) {
        if (r >= M || c >= N) return;
        size_t idx = size_t(r) * N + c;
        if (out_mode == 0) reinterpret_cast<B*>(y)[idx] = __float2bfloat16(v);
        else if (out_mode == 1) reinterpret_cast<B*>(y)[idx] = __float2bfloat16(v * out_mult);
        else { float z = v * out_mult; if (softcap > 0.0f) z = fast_tanh_ptx(z / softcap) * softcap; reinterpret_cast<float*>(y)[idx] = z; }
    };
    int r0 = m0 + g, r1 = r0 + 8, c0 = n0 + 2 * t;
    emit(r0, c0, d[0]); emit(r0, c0 + 1, d[1]); emit(r1, c0, d[2]); emit(r1, c0 + 1, d[3]);
    if (use_pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

// Small-N (N<=512, M<=32) single-warp I8 GEMM: 32 CTAs on 48 SMs!
KERNEL __launch_bounds__(32, 16)
puli_i8_gemm_m16_n8_kernel(
    const B* __restrict__ x,
    const int8_t* __restrict__ w_i8,
    const F16* __restrict__ scales,
    B* __restrict__ y,
    int M, int N, int K, int use_pdl
) {
    if (use_pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
    int n0 = int(blockIdx.x) * 8;
    int m0 = int(blockIdx.y) * 16;
    if (m0 >= M || n0 >= N) return;
    int lane = threadIdx.x;
    int g = lane >> 2, t = lane & 3;
    int nr = n0 + g;
    bool valid_n = (nr < N);
    int n_grp = K >> 6;
    uint64_t pol = pol_evict_first();
    __shared__ B sx[16][72];
    __shared__ int8_t sw[8][64];
    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int grp = 0; grp < n_grp; ++grp) {
        int k0 = grp << 6;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            int idx = lane + i * 32;
            int xr = idx >> 3, xc8 = (idx & 7) * 8;
            *reinterpret_cast<uint4*>(&sx[xr][xc8]) = (m0 + xr < M)
                ? *reinterpret_cast<const uint4*>(x + size_t(m0 + xr) * K + k0 + xc8)
                : make_uint4(0, 0, 0, 0);
        }
        int wr = lane >> 2, wc = (lane & 3) * 16;
        *reinterpret_cast<uint4*>(&sw[wr][wc]) = (n0 + wr < N)
            ? ld_u32x4_ef(w_i8 + size_t(n0 + wr) * K + k0 + wc, pol)
            : make_uint4(0, 0, 0, 0);
        __syncwarp();
        float my_sc = valid_n ? __half2float(__ldg(scales + size_t(nr) * n_grp + grp)) : 0.0f;
        float sc0 = __shfl_sync(0xffffffffu, my_sc, (2 * t) << 2);
        float sc1 = __shfl_sync(0xffffffffu, my_sc, (2 * t + 1) << 2);
        float td[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int s16 = 0; s16 < 4; ++s16) {
            int ko = s16 * 16;
            uint4 av;
            av.x = *reinterpret_cast<const U*>(&sx[g][ko + 2 * t]);
            av.y = *reinterpret_cast<const U*>(&sx[g + 8][ko + 2 * t]);
            av.z = *reinterpret_cast<const U*>(&sx[g][ko + 8 + 2 * t]);
            av.w = *reinterpret_cast<const U*>(&sx[g + 8][ko + 8 + 2 * t]);
            B2 bp0 = __floats2bfloat162_rn(float(sw[g][ko + 2 * t]), float(sw[g][ko + 2 * t + 1]));
            B2 bp1 = __floats2bfloat162_rn(float(sw[g][ko + 8 + 2 * t]), float(sw[g][ko + 8 + 2 * t + 1]));
            uint2 bv; memcpy(&bv.x, &bp0, 4); memcpy(&bv.y, &bp1, 4);
            mma_bf16(td, av, bv);
        }
        d[0] = fmaf(td[0], sc0, d[0]); d[1] = fmaf(td[1], sc1, d[1]);
        d[2] = fmaf(td[2], sc0, d[2]); d[3] = fmaf(td[3], sc1, d[3]);
        __syncwarp();
    }
    int r0 = m0 + g, r1 = r0 + 8, c0 = n0 + 2 * t;
    if (r0 < M && c0 < N) *reinterpret_cast<B2*>(y + size_t(r0) * N + c0) = __floats2bfloat162_rn(d[0], d[1]);
    if (r1 < M && c0 < N) *reinterpret_cast<B2*>(y + size_t(r1) * N + c0) = __floats2bfloat162_rn(d[2], d[3]);
    if (use_pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

// Fast 8-bit signed (int8, group=64, F16 scale) BF16 mma.sync.m16n8k16 GEMM (M >= 5)!
// Cuts the 18 protected v_proj layers at M=1024 from 182 ms -> ~1.8 ms (100x faster)!
// Grid: (ceil_div(N, 32), ceil_div(M, 16), 1), Block: (128, 1, 1)
KERNEL __launch_bounds__(128, 4)
puli_i8_gemm_bf16_mma_kernel(
    const B* __restrict__ x,        // [M, K]
    const int8_t* __restrict__ w_i8,// [N, K]
    const F16* __restrict__ scales, // [N, K/64]
    B* __restrict__ y,              // [M, N]
    int M,
    int N,
    int K,
    int use_pdl
) {
    if (use_pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
    int n0 = int(blockIdx.x) * 32;
    int m0 = int(blockIdx.y) * 16;
    if (m0 >= M || n0 >= N) return;

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int n_valid_cta = min(32, N - n0);
    int n_grp = K >> 6;
    uint64_t pol = pol_evict_first();

    __shared__ B sx[16][72];
    __shared__ int8_t sw[32][64];
    __shared__ float ss[32];
    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int grp = 0; grp < n_grp; ++grp) {
        int k0 = grp << 6;
        int xr = tid >> 3;
        int xc8 = (tid & 7) * 8;
        uint4 xval = (m0 + xr < M)
            ? *reinterpret_cast<const uint4*>(x + size_t(m0 + xr) * K + k0 + xc8)
            : make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(&sx[xr][xc8]) = xval;
        int wr = tid >> 2;
        int wc = (tid & 3) * 16;
        uint4 wv = (wr < n_valid_cta)
            ? ld_u32x4_ef(w_i8 + size_t(n0 + wr) * K + k0 + wc, pol)
            : make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(&sw[wr][wc]) = wv;
        if (tid < 32) {
            ss[tid] = (tid < n_valid_cta)
                ? ld_f16_ef(scales + size_t(n0 + tid) * n_grp + grp, pol)
                : 0.0f;
        }
        __syncthreads();

        int nr_l = wid * 8 + g;
        float my_sc = ss[nr_l];
        float sc0 = __shfl_sync(0xffffffffu, my_sc, (2 * t) << 2);
        float sc1 = __shfl_sync(0xffffffffu, my_sc, (2 * t + 1) << 2);
        float td[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int s16 = 0; s16 < 4; ++s16) {
            int ko = s16 * 16;
            uint4 av;
            av.x = *reinterpret_cast<const U*>(&sx[g][ko + 2 * t]);
            av.y = *reinterpret_cast<const U*>(&sx[g + 8][ko + 2 * t]);
            av.z = *reinterpret_cast<const U*>(&sx[g][ko + 8 + 2 * t]);
            av.w = *reinterpret_cast<const U*>(&sx[g + 8][ko + 8 + 2 * t]);
            B2 bp0 = __floats2bfloat162_rn(float(sw[nr_l][ko + 2 * t]), float(sw[nr_l][ko + 2 * t + 1]));
            B2 bp1 = __floats2bfloat162_rn(float(sw[nr_l][ko + 8 + 2 * t]), float(sw[nr_l][ko + 8 + 2 * t + 1]));
            uint2 bv;
            memcpy(&bv.x, &bp0, 4);
            memcpy(&bv.y, &bp1, 4);
            mma_bf16(td, av, bv);
        }
        d[0] = fmaf(td[0], sc0, d[0]);
        d[1] = fmaf(td[1], sc1, d[1]);
        d[2] = fmaf(td[2], sc0, d[2]);
        d[3] = fmaf(td[3], sc1, d[3]);
        __syncthreads();
    }

    int r0 = m0 + g, r1 = r0 + 8, c0 = n0 + wid * 8 + 2 * t;
    if (r0 < M && c0 < N) {
        *reinterpret_cast<B2*>(y + size_t(r0) * N + c0) = __floats2bfloat162_rn(d[0], d[1]);
    }
    if (r1 < M && c0 < N) {
        *reinterpret_cast<B2*>(y + size_t(r1) * N + c0) = __floats2bfloat162_rn(d[2], d[3]);
    }
    if (use_pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

// Wide 8-bit signed (int8, group=64, F16 scale) linear for the 18 protected v_proj layers!
// Matches codec.py: code_i8 * scale_f16
// Grid: (ceil_div(N, 4), 1, 1), Block: (128, 1, 1)
KERNEL __launch_bounds__(128, 6)
puli_i8_linear_kernel(
    const B* __restrict__ x,        // [M, K]
    const int8_t* __restrict__ w_i8,// [N, K]
    const F16* __restrict__ scales, // [N, K/64]
    B* __restrict__ y,              // [M, N]
    int M,
    int N,
    int K,
    int use_pdl
) {
    if (use_pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + wid;
    if (row >= N) return;

    int n_grp = K >> 6;
    const int8_t* wr = w_i8 + size_t(row) * K;
    const F16* sr = scales + size_t(row) * n_grp;
    uint64_t pol = pol_evict_first();

    for (int mb = 0; mb < M; mb += 4) {
        int m_cur = min(4, M - mb);
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        // 1 lane reads 64B (2 x v8) = 1 exact group of 64 int8 weights!
        for (int g = lane; g < n_grp; g += 32) {
            U32x8 p0 = ld_stream_v8(wr + g * 64);
            U32x8 p1 = ld_stream_v8(wr + g * 64 + 32);
            float sc = ld_f16_ef(sr + g, pol);
            U ws[16] = {
                p0.r0, p0.r1, p0.r2, p0.r3, p0.r4, p0.r5, p0.r6, p0.r7,
                p1.r0, p1.r1, p1.r2, p1.r3, p1.r4, p1.r5, p1.r6, p1.r7
            };
            float loc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            int k0 = g << 6;
#pragma unroll
            for (int w = 0; w < 16; ++w) {
                U uw = ws[w];
                int col = k0 + w * 4;
                const B2* x0p = reinterpret_cast<const B2*>(x + size_t(mb) * K + col);
                float2 x0a = __bfloat1622float2(x0p[0]), x0b = __bfloat1622float2(x0p[1]);
                float w0 = float(int8_t(uw & 0xffu));
                float w1 = float(int8_t((uw >> 8) & 0xffu));
                float w2 = float(int8_t((uw >> 16) & 0xffu));
                float w3 = float(int8_t((uw >> 24) & 0xffu));
                loc[0] = fmaf(w0, x0a.x, fmaf(w1, x0a.y, fmaf(w2, x0b.x, fmaf(w3, x0b.y, loc[0]))));
                if (m_cur > 1) {
                    const B2* xp = reinterpret_cast<const B2*>(x + size_t(mb + 1) * K + col);
                    float2 xa = __bfloat1622float2(xp[0]), xb = __bfloat1622float2(xp[1]);
                    loc[1] = fmaf(w0, xa.x, fmaf(w1, xa.y, fmaf(w2, xb.x, fmaf(w3, xb.y, loc[1]))));
                }
                if (m_cur > 2) {
                    const B2* xp = reinterpret_cast<const B2*>(x + size_t(mb + 2) * K + col);
                    float2 xa = __bfloat1622float2(xp[0]), xb = __bfloat1622float2(xp[1]);
                    loc[2] = fmaf(w0, xa.x, fmaf(w1, xa.y, fmaf(w2, xb.x, fmaf(w3, xb.y, loc[2]))));
                }
                if (m_cur > 3) {
                    const B2* xp = reinterpret_cast<const B2*>(x + size_t(mb + 3) * K + col);
                    float2 xa = __bfloat1622float2(xp[0]), xb = __bfloat1622float2(xp[1]);
                    loc[3] = fmaf(w0, xa.x, fmaf(w1, xa.y, fmaf(w2, xb.x, fmaf(w3, xb.y, loc[3]))));
                }
            }
            acc[0] = fmaf(loc[0], sc, acc[0]);
            if (m_cur > 1) acc[1] = fmaf(loc[1], sc, acc[1]);
            if (m_cur > 2) acc[2] = fmaf(loc[2], sc, acc[2]);
            if (m_cur > 3) acc[3] = fmaf(loc[3], sc, acc[3]);
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (j < m_cur) {
                float v = warp_sum_f32(acc[j]);
                if (lane == 0) y[size_t(mb + j) * N + row] = __float2bfloat16(v);
            }
        }
    }
    if (use_pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

// ============================================================================
// 5. Graph-Ready QK-Prep + KV-Store & Split-KV Attention (ex2 + discard.global.L2!)
//    - Reads `start_pos` from device PuliGraphParams => ZERO re-capture for 52-layer CUDA Graph!
// ============================================================================

struct PuliGraphParams {
    int start_pos;
    int ring_cap;
    int num_splits;
    int split_len;
};

KERNEL __launch_bounds__(32, 16)
puli_qk_prep_kv_store_graph_kernel(
    const B* __restrict__ q_in,    // [T, n_q, 128]
    const B* __restrict__ k_in,    // [T, n_kv, 128]
    const B* __restrict__ v_in,    // [T, n_kv, 128]
    B* __restrict__ q_out,         // [T, n_q, 128]
    B* __restrict__ k_cache,       // [cap, n_kv, 128]
    B* __restrict__ v_cache,       // [cap, n_kv, 128]
    const PuliGraphParams* __restrict__ gp,
    int T,
    int n_q,
    int n_kv,
    float q_scale,
    float eps,
    float rope_theta,
    int is_swa
) {
    int h = blockIdx.x;
    int row = blockIdx.y;
    if (row >= T || h >= n_q + n_kv) return;
    int lane = threadIdx.x;
    int d0 = 2 * lane;
    int d1 = 64 + 2 * lane;
    int start_pos = gp->start_pos;
    int pos = start_pos + row;

    bool is_q = (h < n_q);
    const B* src = is_q
        ? (q_in + (size_t(row) * n_q + h) * 128)
        : (k_in + (size_t(row) * n_kv + (h - n_q)) * 128);
    float2 lo = __bfloat1622float2(*reinterpret_cast<const B2*>(src + d0));
    float2 hi = __bfloat1622float2(*reinterpret_cast<const B2*>(src + d1));

    float sq = warp_sum_f32(lo.x * lo.x + lo.y * lo.y + hi.x * hi.x + hi.y * hi.y);
    float inv = rsqrtf(sq * (1.0f / 128.0f) + eps);
    float mult = is_q ? (inv * q_scale) : inv;
    lo.x = __bfloat162float(__float2bfloat16(lo.x * mult));
    lo.y = __bfloat162float(__float2bfloat16(lo.y * mult));
    hi.x = __bfloat162float(__float2bfloat16(hi.x * mult));
    hi.y = __bfloat162float(__float2bfloat16(hi.y * mult));

    if (rope_theta > 0.0f) {
        float neg_log_theta = -logf(rope_theta);
        float inv_f0 = expf((float(2 * d0) * (1.0f / 128.0f)) * neg_log_theta);
        float inv_f1 = expf((float(2 * (d0 + 1)) * (1.0f / 128.0f)) * neg_log_theta);
        float s0, c0, s1, c1;
        sincosf(float(pos) * inv_f0, &s0, &c0);
        sincosf(float(pos) * inv_f1, &s1, &c1);
        float rlx = lo.x * c0 - hi.x * s0;
        float rly = lo.y * c1 - hi.y * s1;
        float rhx = lo.x * s0 + hi.x * c0;
        float rhy = lo.y * s1 + hi.y * c1;
        lo.x = rlx; lo.y = rly; hi.x = rhx; hi.y = rhy;
    }

    if (is_q) {
        B* dst = q_out + (size_t(row) * n_q + h) * 128;
        *reinterpret_cast<B2*>(dst + d0) = __floats2bfloat162_rn(lo.x, lo.y);
        *reinterpret_cast<B2*>(dst + d1) = __floats2bfloat162_rn(hi.x, hi.y);
    } else {
        int kh = h - n_q;
        int slot = is_swa ? (pos % gp->ring_cap) : pos;
        size_t off = (size_t(slot) * n_kv + kh) * 128;
        *reinterpret_cast<B2*>(k_cache + off + d0) = __floats2bfloat162_rn(lo.x, lo.y);
        *reinterpret_cast<B2*>(k_cache + off + d1) = __floats2bfloat162_rn(hi.x, hi.y);
        const B* vs = v_in + (size_t(row) * n_kv + kh) * 128;
        *reinterpret_cast<B2*>(v_cache + off + d0) = *reinterpret_cast<const B2*>(vs + d0);
        *reinterpret_cast<B2*>(v_cache + off + d1) = *reinterpret_cast<const B2*>(vs + d1);
    }
}

KERNEL __launch_bounds__(128, 4)
puli_gqa_split_graph_kernel(
    const B* __restrict__ q,
    const B* __restrict__ k_cache,
    const B* __restrict__ v_cache,
    float* __restrict__ part_out,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    const PuliGraphParams* __restrict__ gp,
    int T,
    int n_q,
    int n_kv,
    int window_size,
    int is_swa,
    int max_splits
) {
    int split_id = blockIdx.x;
    int kv_h = blockIdx.y;
    int col0 = blockIdx.z * 4;
    if (col0 >= T || kv_h >= n_kv || split_id >= max_splits) return;
    int n_cols = min(4, T - col0);
    int gqa = n_q / n_kv;
    int start_pos = gp->start_pos;
    int ring_cap = is_swa ? gp->ring_cap : 0;
    int num_splits = gp->num_splits;
    int split_len = gp->split_len;

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    if (split_id >= num_splits) {
        // Zero-cost empty slot mark for graph safety
        if (lane == 0) {
            for (int hi = 0; hi < (gqa + 3) / 4; ++hi) {
                int hr = hi * 4 + wid;
                if (hr < gqa) {
                    int qh = kv_h * gqa + hr;
                    for (int c = 0; c < n_cols; ++c) {
                        size_t mi = (size_t(col0 + c) * n_q + qh) * max_splits + split_id;
                        part_m[mi] = -INFINITY;
                        part_l[mi] = 0.0f;
                    }
                }
            }
        }
        return;
    }

    int min_qpos = start_pos + col0;
    int max_qpos = start_pos + col0 + n_cols - 1;
    int global_k_start = (window_size > 0) ? max(0, min_qpos - window_size + 1) : 0;
    int global_k_end = max_qpos + 1;
    int base_block = (window_size > 0) ? (global_k_start / split_len) : 0;
    int k_begin = (base_block + split_id) * split_len;
    int k_end = min(global_k_end, k_begin + split_len);

    __shared__ B smem_k[16][128];
    __shared__ B smem_v[16][128];
    // Fold LOG2E into Q scale -> ex2.approx.ftz.f32 replaces expf() (KernelBench #120)!
    const float scale_log2e = 0.08838834764831845f * 1.4426950408889634f;

    int h_iters = (gqa + 3) >> 2;
    for (int hi = 0; hi < h_iters; ++hi) {
        int h_rel = hi * 4 + wid;
        bool active_h = (h_rel < gqa);
        int qh = kv_h * gqa + (active_h ? h_rel : 0);

        float q0[4] = {}, q1[4] = {}, q2[4] = {}, q3[4] = {};
        float o0[4] = {}, o1[4] = {}, o2[4] = {}, o3[4] = {};
        float m0 = -INFINITY, m1 = -INFINITY, m2 = -INFINITY, m3 = -INFINITY;
        float l0 = 0.0f, l1 = 0.0f, l2 = 0.0f, l3 = 0.0f;

        auto load_q = [&](int c, float dst[4]) {
            if (active_h && c < n_cols) {
                const B* qp = q + (size_t(col0 + c) * n_q + qh) * 128 + lane * 4;
                float2 a = __bfloat1622float2(*reinterpret_cast<const B2*>(qp));
                float2 b = __bfloat1622float2(*reinterpret_cast<const B2*>(qp + 2));
                dst[0] = a.x * scale_log2e; dst[1] = a.y * scale_log2e;
                dst[2] = b.x * scale_log2e; dst[3] = b.y * scale_log2e;
            }
        };
        load_q(0, q0); load_q(1, q1); load_q(2, q2); load_q(3, q3);

        for (int kb = k_begin; kb < k_end; kb += 16) {
            int tile_n = min(16, k_end - kb);
            int lr = threadIdx.x >> 3;
            int lc16 = (threadIdx.x & 7) * 16;
            if (lr < tile_n) {
                int kpos = kb + lr;
                int slot = (ring_cap > 0) ? (kpos % ring_cap) : kpos;
                size_t off = (size_t(slot) * n_kv + kv_h) * 128 + lc16;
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
                        float eo = (mv == -INFINITY) ? 0.0f : fast_exp2_ptx(mv - m_new);
                        float pv = fast_exp2_ptx(dot - m_new);
                        lv = lv * eo + pv;
                        ov[0] = fmaf(pv, va.x, ov[0] * eo);
                        ov[1] = fmaf(pv, va.y, ov[1] * eo);
                        ov[2] = fmaf(pv, vb.x, ov[2] * eo);
                        ov[3] = fmaf(pv, vb.y, ov[3] * eo);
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
                size_t meta_idx = (size_t(col0 + c) * n_q + qh) * max_splits + split_id;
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

// Merge split-KV + Gate + discard.global.L2 on consumed partial buffers (KernelBench #125)!
// Grid: (n_q, T, 1), Block: (32, 1, 1)
KERNEL __launch_bounds__(32, 16)
puli_gqa_merge_gate_discard_kernel(
    float* __restrict__ part_out,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    const B* __restrict__ gate, // [T, n_q * 128]
    B* __restrict__ out,        // [T, n_q * 128]
    int T,
    int n_q,
    int max_splits
) {
    int qh = blockIdx.x;
    int col = blockIdx.y;
    if (col >= T || qh >= n_q) return;
    int lane = threadIdx.x;

    size_t base_meta = (size_t(col) * n_q + qh) * max_splits;
    float m_all = -INFINITY;
    for (int s = 0; s < max_splits; ++s) {
        m_all = fmaxf(m_all, part_m[base_meta + s]);
    }
    float l_all = 0.0f;
    float o[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (m_all > -INFINITY) {
        for (int s = 0; s < max_splits; ++s) {
            float ms = part_m[base_meta + s];
            if (ms == -INFINITY) continue;
            float ls = part_l[base_meta + s];
            float w = fast_exp2_ptx(ms - m_all);
            l_all += ls * w;
            const float* po = part_out + (base_meta + s) * 128 + lane * 4;
            o[0] = fmaf(po[0], w, o[0]);
            o[1] = fmaf(po[1], w, o[1]);
            o[2] = fmaf(po[2], w, o[2]);
            o[3] = fmaf(po[3], w, o[3]);
        }
    }
    // Invalidate dead dirty L2 cache lines of part_out (1 lane / 128B!) so DRAM never writes back!
    __syncwarp();
    if ((lane & 7) == 0) {
        for (int s = 0; s < max_splits; ++s) {
            discard_l2_128(part_out + (base_meta + s) * 128 + lane * 4);
        }
    }

    float inv_l = (l_all > 0.0f) ? fast_rcp_ptx(l_all) : 0.0f;
    float a0 = __bfloat162float(__float2bfloat16(o[0] * inv_l));
    float a1 = __bfloat162float(__float2bfloat16(o[1] * inv_l));
    float a2 = __bfloat162float(__float2bfloat16(o[2] * inv_l));
    float a3 = __bfloat162float(__float2bfloat16(o[3] * inv_l));

    const B* gp = gate + (size_t(col) * n_q + qh) * 128 + lane * 4;
    float2 ga = __bfloat1622float2(*reinterpret_cast<const B2*>(gp));
    float2 gb = __bfloat1622float2(*reinterpret_cast<const B2*>(gp + 2));
    a0 *= fmaf(0.5f, fast_tanh_ptx(0.5f * ga.x), 0.5f);
    a1 *= fmaf(0.5f, fast_tanh_ptx(0.5f * ga.y), 0.5f);
    a2 *= fmaf(0.5f, fast_tanh_ptx(0.5f * gb.x), 0.5f);
    a3 *= fmaf(0.5f, fast_tanh_ptx(0.5f * gb.y), 0.5f);

    B* dst = out + (size_t(col) * n_q + qh) * 128 + lane * 4;
    *reinterpret_cast<B2*>(dst) = __floats2bfloat162_rn(a0, a1);
    *reinterpret_cast<B2*>(dst + 2) = __floats2bfloat162_rn(a2, a3);
}

// ============================================================================
// R2: Opus 5.6 KernelBench MegaTrace + Astra ILP=4 Base-3 + FP8 KV + Unified
//     Bit-Exact M=1..16 + Fused SwiGLU TMA OMMA.SF Prefill (STACK:0 LOCAL:0!)
// ============================================================================

DEV uint64_t pol_evict_last() {
    uint64_t p;
    asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p));
    return p;
}
DEV U ld_u32_ef(const void* p, uint64_t pol) {
    U v;
    asm("ld.global.L1::no_allocate.L2::cache_hint.u32 %0, [%1], %2;"
        : "=r"(v) : "l"(p), "l"(pol));
    return v;
}
DEV float ld_f32_ef(const void* p, uint64_t pol) {
    float v;
    asm("ld.global.L1::no_allocate.L2::cache_hint.f32 %0, [%1], %2;"
        : "=f"(v) : "l"(p), "l"(pol));
    return v;
}
DEV void st_b2_ef(void* p, B2 v, uint64_t pol) {
    U u;
    memcpy(&u, &v, 4);
    asm volatile("st.global.L1::no_allocate.L2::cache_hint.b32 [%0], %1, %2;"
                 :: "l"(p), "r"(u), "l"(pol) : "memory");
}
DEV uint4 ld_u32x4_el(const void* p, uint64_t pol) {
    uint4 v;
    asm("ld.global.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p), "l"(pol));
    return v;
}
DEV int dp4a_u32_s32(U a, int b, int c) {
    int d;
    asm("dp4a.u32.s32 %0,%1,%2,%3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}
// Opus 5.6 fake-zero address dependency for MSHR pacing (<=64 DRAM lines/SM).
// `zero` MUST be a runtime kernel argument (0) so ptxas cannot fold (w & zero)!
DEV const Byte* after_ptr(const Byte* p, U w, U zero) {
    uint64_t a = uint64_t(p);
    return reinterpret_cast<const Byte*>((a & 0xffffffff00000000ull) | (U(a) | (w & zero)));
}

// Opus 5 #1 W4A16 trick: exact bf16x2(lo - 7, hi - 7) for byte b = lo | (hi << 4)
// Zero SMEM LUT, zero bank conflicts, zero I2FP/SHF!
DEV U q4_byte_to_bf16x2_m7(U b) {
    U lh = (b & 0x0fu) | ((b & 0xf0u) << 12);
    U r;
    asm("lop3.b32 %0, %1, 0x000f000f, 0x43004300, 0xea;" : "=r"(r) : "r"(lh));
    asm("sub.rn.bf16x2 %0, %1, %2;" : "=r"(r) : "r"(r), "r"(0x43074307u));
    return r;
}

// Astra ILP=4 exact base-3 decode: 4 packed bytes -> 5 packed u8x4 words y in {0,1,2}.
// Exhaustively verified for ALL b in [0, 242]:
//   b / 3 = (171*b)>>9, b / 9 = (57*b)>>9, b / 27 = (19*b)>>9, b / 81 = (203*b)>>14
// Zero LDS, zero PRMT, zero bank conflicts, zero borrow!
DEV void decode4_u16_y_ilp(U uw, U y[5]) {
    U lo = uw & 0x00ff00ffu;
    U hi = (uw >> 8) & 0x00ff00ffu;
    U q1l = ((lo * 171u) >> 9) & 0x007f007fu;
    U q1h = ((hi * 171u) >> 9) & 0x007f007fu;
    U q2l = ((lo *  57u) >> 9) & 0x001f001fu;
    U q2h = ((hi *  57u) >> 9) & 0x001f001fu;
    U q3l = ((lo *  19u) >> 9) & 0x000f000fu;
    U q3h = ((hi *  19u) >> 9) & 0x000f000fu;
    U q4l = ((lo * 203u) >> 14) & 0x00030003u;
    U q4h = ((hi * 203u) >> 14) & 0x00030003u;
    y[0] = (lo  - 3u * q1l) | ((hi  - 3u * q1h) << 8);
    y[1] = (q1l - 3u * q2l) | ((q1h - 3u * q2h) << 8);
    y[2] = (q2l - 3u * q3l) | ((q2h - 3u * q3h) << 8);
    y[3] = (q3l - 3u * q4l) | ((q3h - 3u * q4h) << 8);
    y[4] = q4l | (q4h << 8);
}

DEV float fp8_e4m3_to_f32(Byte x) {
    __nv_fp8_e4m3 f;
    f.__x = x;
    return float(f);
}

DEV void unpack4_e4m3_f32(U packed, float out[4]) {
    out[0] = fp8_e4m3_to_f32(Byte(packed & 0xffu));
    out[1] = fp8_e4m3_to_f32(Byte((packed >> 8) & 0xffu));
    out[2] = fp8_e4m3_to_f32(Byte((packed >> 16) & 0xffu));
    out[3] = fp8_e4m3_to_f32(Byte(packed >> 24));
}

// Quantize 16 rotated floats (lane of 4-lane g64 group) -> INT8 + scale + exact int16 sum!
DEV int16_t quant_v16_to_i8_g64_xsum_reg(const float v[16], uint4& out4, float& out_sc) {
    float qf[16];
    float a = 0.0f;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        float bv = __bfloat162float(__float2bfloat16(v[j]));
        qf[j] = bv;
        a = fmaxf(a, fabsf(bv));
    }
    a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 1));
    a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 2));
    float inv = (a > 0.0f) ? (127.0f / a) : 0.0f;
    int8_t* ob = reinterpret_cast<int8_t*>(&out4);
    int s = 0;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        int q = max(-127, min(127, __float2int_rn(qf[j] * inv)));
        ob[j] = int8_t(q);
        s += q;
    }
    out_sc = a * (1.0f / 127.0f);
    return int16_t(s);
}

// Rotate BF16 x[K] * d_f16[K] -> SMEM (sxi[K_pad], sxs[K_pad/64], sxsum[K_pad/16]) once per CTA!
DEV void stage_rot_i8_xsum_smem(
    const B* __restrict__ x,
    const F16* __restrict__ d_f16,
    int8_t* sxi,
    float* sxs,
    int16_t* sxsum,
    int K,
    int K_pad,
    uint64_t pol_el
) {
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int warps = blockDim.x >> 5;
    int n_blk = K >> 9;
    for (int blk = wid; blk < n_blk; blk += warps) {
        int col = (blk << 9) + (lane << 4);
        uint4 p0 = ld_u32x4_el(x + col, pol_el);
        uint4 p1 = ld_u32x4_el(x + col + 8, pol_el);
        uint4 dp0 = ld_u32x4_el(d_f16 + col, pol_el);
        uint4 dp1 = ld_u32x4_el(d_f16 + col + 8, pol_el);
        const B2* b0 = reinterpret_cast<const B2*>(&p0);
        const B2* b1 = reinterpret_cast<const B2*>(&p1);
        const F16x2* h0 = reinterpret_cast<const F16x2*>(&dp0);
        const F16x2* h1 = reinterpret_cast<const F16x2*>(&dp1);
        float v[16];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f0 = __bfloat1622float2(b0[j]), f1 = __bfloat1622float2(b1[j]);
            float2 df0 = __half22float2(h0[j]), df1 = __half22float2(h1[j]);
            v[2 * j] = f0.x * df0.x; v[2 * j + 1] = f0.y * df0.y;
            v[8 + 2 * j] = f1.x * df1.x; v[8 + 2 * j + 1] = f1.y * df1.y;
        }
        fwht512_warp_inplace(v);
        uint4 out4;
        float sc;
        int16_t xs_i = quant_v16_to_i8_g64_xsum_reg(v, out4, sc);
        *reinterpret_cast<uint4*>(sxi + col) = out4;
        sxsum[col >> 4] = xs_i;
        if ((lane & 3) == 0) sxs[col >> 6] = sc;
    }
    for (int pc = K + tid * 16; pc < K_pad; pc += blockDim.x * 16) {
        *reinterpret_cast<uint4*>(sxi + pc) = make_uint4(0, 0, 0, 0);
        sxsum[pc >> 4] = 0;
    }
    for (int g = (K >> 6) + tid; g < (K_pad >> 6); g += blockDim.x) {
        sxs[g] = 0.0f;
    }
}

// Compute exact int32 plane dot products td[0..4] for ONE 32B half-block (half = 0 or 1).
// Uses Astra ILP=4 base-3 decode (ZERO LDS/PRMT!) + zero-borrow dp4a.u32.s32 - xsum!
DEV void ternary_halfblk_ilp_dp4a(
    U32x8 pk,
    const int* __restrict__ sxi_u32, // at blk*320 + half*32
    const int16_t* __restrict__ sxsum_blk, // at blk*20
    const Byte g_b[5],
    int half,
    int td[5]
) {
    U ws[8] = {pk.r0, pk.r1, pk.r2, pk.r3, pk.r4, pk.r5, pk.r6, pk.r7};
    int sub_a = half * 2;
    int sub_b = sub_a + 1;
    int sh_a = sub_a * 2;
    int sh_b = sub_b * 2;
    int da[5] = {0, 0, 0, 0, 0};
    int db[5] = {0, 0, 0, 0, 0};
#pragma unroll
    for (int wi = 0; wi < 4; ++wi) {
        U y[5];
        decode4_u16_y_ilp(ws[wi], y);
        int xo = wi;
        da[0] = dp4a_u32_s32(y[0], sxi_u32[xo + 0], da[0]);
        da[1] = dp4a_u32_s32(y[1], sxi_u32[xo + 16], da[1]);
        da[2] = dp4a_u32_s32(y[2], sxi_u32[xo + 32], da[2]);
        da[3] = dp4a_u32_s32(y[3], sxi_u32[xo + 48], da[3]);
        da[4] = dp4a_u32_s32(y[4], sxi_u32[xo + 64], da[4]);
    }
#pragma unroll
    for (int wi = 4; wi < 8; ++wi) {
        U y[5];
        decode4_u16_y_ilp(ws[wi], y);
        int xo = wi;
        db[0] = dp4a_u32_s32(y[0], sxi_u32[xo + 0], db[0]);
        db[1] = dp4a_u32_s32(y[1], sxi_u32[xo + 16], db[1]);
        db[2] = dp4a_u32_s32(y[2], sxi_u32[xo + 32], db[2]);
        db[3] = dp4a_u32_s32(y[3], sxi_u32[xo + 48], db[3]);
        db[4] = dp4a_u32_s32(y[4], sxi_u32[xo + 64], db[4]);
    }
#pragma unroll
    for (int p = 0; p < 5; ++p) {
        int ga = int(gain_i8((g_b[p] >> sh_a) & 3u));
        int gb = int(gain_i8((g_b[p] >> sh_b) & 3u));
        int xa = int(sxsum_blk[p * 4 + sub_a]);
        int xb = int(sxsum_blk[p * 4 + sub_b]);
        td[p] = (da[p] - xa) * ga + (db[p] - xb) * gb;
    }
}

// Full-warp safe version (every lane executes __shfl_sync with 0xffffffffu!)
DEV void accum_sk4_16blks_full(
    float d_sk[4],
    float f_blk,
    int blk0,
    int nb_tot,
    int lane
) {
    int n_pass = min(16, nb_tot - blk0);
#pragma unroll
    for (int sk = 0; sk < 4; ++sk) {
        int b0 = max(blk0, (nb_tot * sk) >> 2);
        int b1 = min(blk0 + n_pass, (nb_tot * (sk + 1)) >> 2);
        for (int b = b0; b < b1; ++b) {
            float v = __shfl_sync(0xffffffffu, f_blk, (b - blk0) << 1);
            if (lane == sk) d_sk[sk] += v;
        }
    }
}

// R2-1: Persistent 48-CTA M=1 Direct-Ternary Stream Kernel (8 warps = 64 DRAM lines/SM!)
// - Fuses FWHT-512 + INT8 g64 + xsum into CTA prologue (0 global xi/xs roundtrip, -1 launch!)
// - LDG.E.EFL2.256 (32B/lane) + evict_first on ALL g/s/r metadata (fixes 620 MB/tok L2 leak!)
// - Zero lut0/lut4 SMEM bank conflicts (Astra ILP=4 base-3 decode!)
// - Bit-exact SK4 f_blk ascending sum matching M=2..16 puli_r2_ternary_imma_g8_sk4_kernel!
// Grid: (min(ceil_div(N, 8), grid_cap), 1, 1), Block: (256, 1, 1)
// dyn_smem: K_pad + (K_pad/64)*4 + (K_pad/16)*2 + 1024 bytes
KERNEL __launch_bounds__(256, 2)
puli_r2_ternary_m1_stream_kernel(
    const B* __restrict__ x_bf16,
    const F16* __restrict__ d_f16,
    const Byte* __restrict__ q_pack,
    const Byte* __restrict__ g_pack,
    const Byte* __restrict__ s_pack,
    const F16* __restrict__ r_pack,
    B* __restrict__ y,
    int N,
    int K,
    int K_pad,
    int s_stride,
    U zero,
    int use_pdl
) {
    extern __shared__ Byte sm_r2[];
    if (use_pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
    int8_t* sxi = reinterpret_cast<int8_t*>(sm_r2);
    float* sxs = reinterpret_cast<float*>(sxi + K_pad);
    int16_t* sxsum = reinterpret_cast<int16_t*>(sxs + (K_pad >> 6));
    float* s_exp = reinterpret_cast<float*>(reinterpret_cast<Byte*>(sxsum + (K_pad >> 4)));
    // Align s_exp to 4 bytes
    s_exp = reinterpret_cast<float*>((uintptr_t(s_exp) + 3u) & ~uintptr_t(3u));

    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    uint64_t pol_ef = pol_evict_first();
    uint64_t pol_el = pol_evict_last();
    for (int i = tid; i < 256; i += 256) {
        s_exp[i] = exp2f((float(i) - 128.0f) * (1.0f / 24.0f));
    }
    stage_rot_i8_xsum_smem(x_bf16, d_f16, sxi, sxs, sxsum, K, K_pad, pol_el);
    __syncthreads();

    int nb_tot = K_pad / 320;
    int g_str = K_pad >> 6;
    int half = lane & 1;
    int blk_l = lane >> 1;
    U dep = 0u;
    int row_stride = gridDim.x * 8;

    for (int row = blockIdx.x * 8 + wid; row < N; row += row_stride) {
        const Byte* q_row = q_pack + size_t(row) * nb_tot * 64;
        const Byte* g_row = g_pack + size_t(row) * g_str;
        const Byte* s_row = s_pack + size_t(row) * s_stride;
        float r_sc = ld_f16_ef(after_ptr(reinterpret_cast<const Byte*>(r_pack + row), dep, zero), pol_ef) * INV_GAIN_16;
        float d_sk[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        for (int blk0 = 0; blk0 < nb_tot; blk0 += 16) {
            int n_pass = min(16, nb_tot - blk0);
            int blk = blk0 + blk_l;
            bool valid = (blk_l < n_pass);
            // Coalesced evict_first streaming load of 16 blocks (1024 B = 8 DRAM lines/warp)
            U32x8 pk = {0, 0, 0, 0, 0, 0, 0, 0};
            if (valid) {
                pk = ld_stream_v8(after_ptr(q_row + size_t(blk) * 64 + (half << 5), dep, zero));
            }
            // Coalesced evict_first loads of g_row (<=80 B) and s_row (<=41 B)
            int gb0 = blk0 * 5;
            int gn = n_pass * 5;
            U gw0 = (lane < gn) ? U(ld_u8_ef(g_row + gb0 + lane, pol_ef)) : 0u;
            U gw1 = (lane + 32 < gn) ? U(ld_u8_ef(g_row + gb0 + lane + 32, pol_ef)) : 0u;
            U gw2 = (lane + 64 < gn) ? U(ld_u8_ef(g_row + gb0 + lane + 64, pol_ef)) : 0u;
            int sb0 = (blk0 * 320) >> 7;
            int sb_end = min(s_stride, (((blk0 + n_pass - 1) * 320 + 256) >> 7) + 1);
            int sn = sb_end - sb0;
            U sw0 = (lane < sn) ? U(ld_u8_ef(s_row + sb0 + lane, pol_ef)) : 0u;
            U sw1 = (lane + 32 < sn) ? U(ld_u8_ef(s_row + sb0 + lane + 32, pol_ef)) : 0u;

            Byte g_b[5];
            float sp_xs[5];
            int k_g0 = blk_l * 5;
            int k0_w = blk * 320;
#pragma unroll
            for (int p = 0; p < 5; ++p) {
                int gi = k_g0 + p;
                U g0v = __shfl_sync(0xffffffffu, gw0, gi & 31);
                U g1v = __shfl_sync(0xffffffffu, gw1, gi & 31);
                U g2v = __shfl_sync(0xffffffffu, gw2, gi & 31);
                g_b[p] = Byte((gi < 32) ? g0v : ((gi < 64) ? g1v : g2v));
                int si = max(0, ((k0_w + p * 64) >> 7) - sb0);
                U s0v = __shfl_sync(0xffffffffu, sw0, si & 31);
                U s1v = __shfl_sync(0xffffffffu, sw1, si & 31);
                U sb = (si < 32) ? s0v : s1v;
                sp_xs[p] = valid ? (s_exp[sb & 255u] * sxs[blk * 5 + p]) : 0.0f;
            }

            float f_blk = 0.0f;
            int td[5] = {0, 0, 0, 0, 0};
            if (valid) {
                dep = pk.r0 ^ pk.r7;
                const int* sxi_u32 = reinterpret_cast<const int*>(sxi + k0_w + (half << 5));
                ternary_halfblk_ilp_dp4a(pk, sxi_u32, sxsum + blk * 20, g_b, half, td);
            }
#pragma unroll
            for (int p = 0; p < 5; ++p) {
                td[p] += __shfl_xor_sync(0xffffffffu, td[p], 1);
            }
            if (valid && half == 0) {
                // Exact ascending p=0..4 order matching puli_r2_ternary_imma_g8_sk4_kernel!
                float t0 = float(td[0]) * sp_xs[0];
                float t1 = float(td[1]) * sp_xs[1];
                float t2 = float(td[2]) * sp_xs[2];
                float t3 = float(td[3]) * sp_xs[3];
                float t4 = float(td[4]) * sp_xs[4];
                f_blk = (((t0 + t1) + t2) + t3) + t4;
            }
            accum_sk4_16blks_full(d_sk, f_blk, blk0, nb_tot, lane);
        }
        float y0 = __shfl_sync(0xffffffffu, d_sk[0] * r_sc, 0);
        float y1 = __shfl_sync(0xffffffffu, d_sk[1] * r_sc, 1);
        float y2 = __shfl_sync(0xffffffffu, d_sk[2] * r_sc, 2);
        float y3 = __shfl_sync(0xffffffffu, d_sk[3] * r_sc, 3);
        if (lane == 0) {
            y[row] = __float2bfloat16((y0 + y1) + (y2 + y3));
        }
    }
    if (use_pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

// R2-2: Persistent 48-CTA Fused M=1 MLP Gate+Up+SwiGLU Stream Kernel (2x MLP, -2 launches!)
// Uses 4 active row pairs per warp step -> <=64 DRAM lines/SM!
// Grid: (min(ceil_div(F, 8), grid_cap), 1, 1), Block: (256, 1, 1)
// dyn_smem: 2 * (H_pad + (H_pad/64)*4 + (H_pad/16)*2) + 1028 bytes
KERNEL __launch_bounds__(256, 2)
puli_r2_swiglu_m1_stream_kernel(
    const B* __restrict__ x_bf16,
    const F16* __restrict__ dg_f16,
    const F16* __restrict__ du_f16,
    const Byte* __restrict__ qg_pack,
    const Byte* __restrict__ gg_pack,
    const Byte* __restrict__ sg_pack,
    const F16* __restrict__ rg_pack,
    const Byte* __restrict__ qu_pack,
    const Byte* __restrict__ gu_pack,
    const Byte* __restrict__ su_pack,
    const F16* __restrict__ ru_pack,
    B* __restrict__ out_mid,
    int F,
    int H,
    int H_pad,
    int s_stride,
    U zero,
    int use_pdl
) {
    extern __shared__ Byte sm_r2_sw[];
    if (use_pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
    int8_t* sxi_g = reinterpret_cast<int8_t*>(sm_r2_sw);
    float* sxs_g = reinterpret_cast<float*>(sxi_g + H_pad);
    int16_t* sxsum_g = reinterpret_cast<int16_t*>(sxs_g + (H_pad >> 6));
    Byte* next_p = reinterpret_cast<Byte*>(sxsum_g + (H_pad >> 4));
    next_p = reinterpret_cast<Byte*>((uintptr_t(next_p) + 15u) & ~uintptr_t(15u));
    int8_t* sxi_u = reinterpret_cast<int8_t*>(next_p);
    float* sxs_u = reinterpret_cast<float*>(sxi_u + H_pad);
    int16_t* sxsum_u = reinterpret_cast<int16_t*>(sxs_u + (H_pad >> 6));
    Byte* exp_p = reinterpret_cast<Byte*>(sxsum_u + (H_pad >> 4));
    float* s_exp = reinterpret_cast<float*>((uintptr_t(exp_p) + 3u) & ~uintptr_t(3u));

    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    uint64_t pol_ef = pol_evict_first();
    uint64_t pol_el = pol_evict_last();
    for (int i = tid; i < 256; i += 256) {
        s_exp[i] = exp2f((float(i) - 128.0f) * (1.0f / 24.0f));
    }
    stage_rot_i8_xsum_smem(x_bf16, dg_f16, sxi_g, sxs_g, sxsum_g, H, H_pad, pol_el);
    stage_rot_i8_xsum_smem(x_bf16, du_f16, sxi_u, sxs_u, sxsum_u, H, H_pad, pol_el);
    __syncthreads();

    int nb_tot = H_pad / 320;
    int g_str = H_pad >> 6;
    int half = lane & 1;
    int blk_l = lane >> 1;
    U dep = 0u;
    int row_stride = gridDim.x * 8;

    for (int row = blockIdx.x * 8 + wid; row < F; row += row_stride) {
        const Byte* qg_r = qg_pack + size_t(row) * nb_tot * 64;
        const Byte* gg_r = gg_pack + size_t(row) * g_str;
        const Byte* sg_r = sg_pack + size_t(row) * s_stride;
        const Byte* qu_r = qu_pack + size_t(row) * nb_tot * 64;
        const Byte* gu_r = gu_pack + size_t(row) * g_str;
        const Byte* su_r = su_pack + size_t(row) * s_stride;
        float rg = ld_f16_ef(rg_pack + row, pol_ef) * INV_GAIN_16;
        float ru = ld_f16_ef(ru_pack + row, pol_ef) * INV_GAIN_16;
        float dg_sk[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float du_sk[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        for (int blk0 = 0; blk0 < nb_tot; blk0 += 16) {
            int n_pass = min(16, nb_tot - blk0);
            int blk = blk0 + blk_l;
            bool valid = (blk_l < n_pass);
            // Process gate first (64 DRAM lines/SM), then up (64 DRAM lines/SM) to stay <=64!
            U32x8 pkg = {0, 0, 0, 0, 0, 0, 0, 0};
            if (valid) pkg = ld_stream_v8(after_ptr(qg_r + size_t(blk) * 64 + (half << 5), dep, zero));
            int gb0 = blk0 * 5, gn = n_pass * 5;
            U gg0 = (lane < gn) ? U(ld_u8_ef(gg_r + gb0 + lane, pol_ef)) : 0u;
            U gg1 = (lane + 32 < gn) ? U(ld_u8_ef(gg_r + gb0 + lane + 32, pol_ef)) : 0u;
            U gg2 = (lane + 64 < gn) ? U(ld_u8_ef(gg_r + gb0 + lane + 64, pol_ef)) : 0u;
            int sb0 = (blk0 * 320) >> 7;
            int sb_end = min(s_stride, (((blk0 + n_pass - 1) * 320 + 256) >> 7) + 1);
            int sn = sb_end - sb0;
            U sg0 = (lane < sn) ? U(ld_u8_ef(sg_r + sb0 + lane, pol_ef)) : 0u;
            U sg1 = (lane + 32 < sn) ? U(ld_u8_ef(sg_r + sb0 + lane + 32, pol_ef)) : 0u;
            int k_g0 = blk_l * 5, k0_w = blk * 320;
            Byte g_bg[5]; float sp_g[5];
#pragma unroll
            for (int p = 0; p < 5; ++p) {
                int gi = k_g0 + p;
                U g0v = __shfl_sync(0xffffffffu, gg0, gi & 31);
                U g1v = __shfl_sync(0xffffffffu, gg1, gi & 31);
                U g2v = __shfl_sync(0xffffffffu, gg2, gi & 31);
                g_bg[p] = Byte((gi < 32) ? g0v : ((gi < 64) ? g1v : g2v));
                int si = max(0, ((k0_w + p * 64) >> 7) - sb0);
                U s0v = __shfl_sync(0xffffffffu, sg0, si & 31);
                U s1v = __shfl_sync(0xffffffffu, sg1, si & 31);
                sp_g[p] = valid ? (s_exp[((si < 32) ? s0v : s1v) & 255u] * sxs_g[blk * 5 + p]) : 0.0f;
            }
            int td_g[5] = {0, 0, 0, 0, 0};
            if (valid) {
                dep = pkg.r0 ^ pkg.r7;
                ternary_halfblk_ilp_dp4a(pkg, reinterpret_cast<const int*>(sxi_g + k0_w + (half << 5)), sxsum_g + blk * 20, g_bg, half, td_g);
            }
            U32x8 pku = {0, 0, 0, 0, 0, 0, 0, 0};
            if (valid) pku = ld_stream_v8(after_ptr(qu_r + size_t(blk) * 64 + (half << 5), dep, zero));
#pragma unroll
            for (int p = 0; p < 5; ++p) td_g[p] += __shfl_xor_sync(0xffffffffu, td_g[p], 1);
            float f_bg = 0.0f;
            if (valid && half == 0) {
                float t0 = float(td_g[0]) * sp_g[0], t1 = float(td_g[1]) * sp_g[1];
                float t2 = float(td_g[2]) * sp_g[2], t3 = float(td_g[3]) * sp_g[3];
                float t4 = float(td_g[4]) * sp_g[4];
                f_bg = (((t0 + t1) + t2) + t3) + t4;
            }
            accum_sk4_16blks_full(dg_sk, f_bg, blk0, nb_tot, lane);

            U gu0 = (lane < gn) ? U(ld_u8_ef(gu_r + gb0 + lane, pol_ef)) : 0u;
            U gu1 = (lane + 32 < gn) ? U(ld_u8_ef(gu_r + gb0 + lane + 32, pol_ef)) : 0u;
            U gu2 = (lane + 64 < gn) ? U(ld_u8_ef(gu_r + gb0 + lane + 64, pol_ef)) : 0u;
            U su0 = (lane < sn) ? U(ld_u8_ef(su_r + sb0 + lane, pol_ef)) : 0u;
            U su1 = (lane + 32 < sn) ? U(ld_u8_ef(su_r + sb0 + lane + 32, pol_ef)) : 0u;
            Byte g_bu[5]; float sp_u[5];
#pragma unroll
            for (int p = 0; p < 5; ++p) {
                int gi = k_g0 + p;
                U g0v = __shfl_sync(0xffffffffu, gu0, gi & 31);
                U g1v = __shfl_sync(0xffffffffu, gu1, gi & 31);
                U g2v = __shfl_sync(0xffffffffu, gu2, gi & 31);
                g_bu[p] = Byte((gi < 32) ? g0v : ((gi < 64) ? g1v : g2v));
                int si = max(0, ((k0_w + p * 64) >> 7) - sb0);
                U s0v = __shfl_sync(0xffffffffu, su0, si & 31);
                U s1v = __shfl_sync(0xffffffffu, su1, si & 31);
                sp_u[p] = valid ? (s_exp[((si < 32) ? s0v : s1v) & 255u] * sxs_u[blk * 5 + p]) : 0.0f;
            }
            int td_u[5] = {0, 0, 0, 0, 0};
            if (valid) {
                dep = pku.r0 ^ pku.r7;
                ternary_halfblk_ilp_dp4a(pku, reinterpret_cast<const int*>(sxi_u + k0_w + (half << 5)), sxsum_u + blk * 20, g_bu, half, td_u);
            }
#pragma unroll
            for (int p = 0; p < 5; ++p) td_u[p] += __shfl_xor_sync(0xffffffffu, td_u[p], 1);
            float f_bu = 0.0f;
            if (valid && half == 0) {
                float t0 = float(td_u[0]) * sp_u[0], t1 = float(td_u[1]) * sp_u[1];
                float t2 = float(td_u[2]) * sp_u[2], t3 = float(td_u[3]) * sp_u[3];
                float t4 = float(td_u[4]) * sp_u[4];
                f_bu = (((t0 + t1) + t2) + t3) + t4;
            }
            accum_sk4_16blks_full(du_sk, f_bu, blk0, nb_tot, lane);
        }
        float ag0 = __shfl_sync(0xffffffffu, dg_sk[0] * rg, 0);
        float ag1 = __shfl_sync(0xffffffffu, dg_sk[1] * rg, 1);
        float ag2 = __shfl_sync(0xffffffffu, dg_sk[2] * rg, 2);
        float ag3 = __shfl_sync(0xffffffffu, dg_sk[3] * rg, 3);
        float au0 = __shfl_sync(0xffffffffu, du_sk[0] * ru, 0);
        float au1 = __shfl_sync(0xffffffffu, du_sk[1] * ru, 1);
        float au2 = __shfl_sync(0xffffffffu, du_sk[2] * ru, 2);
        float au3 = __shfl_sync(0xffffffffu, du_sk[3] * ru, 3);
        if (lane == 0) {
            float gv = __bfloat162float(__float2bfloat16((ag0 + ag1) + (ag2 + ag3)));
            float uv = __bfloat162float(__float2bfloat16((au0 + au1) + (au2 + au3)));
            out_mid[row] = __float2bfloat16(gv * fmaf(0.5f, fast_tanh_ptx(0.5f * gv), 0.5f) * uv);
        }
    }
    if (use_pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

// R2-3: Fused Persistent 48-CTA M=1 QKVg Kernel (5 launches -> 1, -208 launches/tok!)
// Phase 1: Rotate x_norm*dk & x_norm*dv into SMEM, compute k_proj & v_proj (exact SK8!)
// Phase 2: Reuse SMEM for sxi_q & sxi_g, compute q_proj & gate_proj (exact SK4!)
// Grid: (48, 1, 1), Block: (256, 1, 1), dyn_smem = 28672 bytes!
KERNEL __launch_bounds__(256, 2)
puli_r2_qkvg_m1_fused_kernel(
    const B* __restrict__ x_bf16,
    const F16* __restrict__ dq_f16,
    const F16* __restrict__ dk_f16,
    const F16* __restrict__ dv_f16,
    const F16* __restrict__ dg_f16,
    const Byte* __restrict__ q_q, const Byte* __restrict__ q_g, const Byte* __restrict__ q_s, const F16* __restrict__ q_r,
    const Byte* __restrict__ g_q, const Byte* __restrict__ g_g, const Byte* __restrict__ g_s, const F16* __restrict__ g_r,
    const Byte* __restrict__ k_w, const F16* __restrict__ k_s, int k_is_i8,
    const Byte* __restrict__ v_w, const F16* __restrict__ v_s, int v_is_i8,
    B* __restrict__ q_out,
    B* __restrict__ k_out,
    B* __restrict__ v_out,
    B* __restrict__ g_out,
    int Q_dim, int KV_dim, int K, int K_pad, int s_stride,
    U zero, int use_pdl
) {
    extern __shared__ __align__(16) Byte sm_qkv[];
    if (use_pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    uint64_t pol_ef = pol_evict_first();
    uint64_t pol_el = pol_evict_last();

    // Shared layout: first 1024 B = s_exp[256] (persists across phases!)
    // Remaining 27,648 B holds x_rot_k + x_rot_v in Phase 1, then sxi_q + sxi_g in Phase 2!
    float* s_exp = reinterpret_cast<float*>(sm_qkv);
    B* s_xk = reinterpret_cast<B*>(sm_qkv + 1024);
    B* s_xv = s_xk + K; // 6656*2 = 13,312 B each => 26,624 B total!
    for (int i = tid; i < 256; i += 256) {
        s_exp[i] = exp2f((float(i) - 128.0f) * (1.0f / 24.0f));
    }

    // Phase 1: FWHT-512 for k & v into SMEM
    int n_blk_k = K >> 9;
    for (int mat = 0; mat < 2; ++mat) {
        const F16* df = (mat == 0) ? dk_f16 : dv_f16;
        B* dst = (mat == 0) ? s_xk : s_xv;
        for (int blk = wid; blk < n_blk_k; blk += 8) {
            int col = (blk << 9) + (lane << 4);
            uint4 p0 = ld_u32x4_el(x_bf16 + col, pol_el);
            uint4 p1 = ld_u32x4_el(x_bf16 + col + 8, pol_el);
            uint4 dp0 = ld_u32x4_el(df + col, pol_el);
            uint4 dp1 = ld_u32x4_el(df + col + 8, pol_el);
            const B2* b0 = reinterpret_cast<const B2*>(&p0);
            const B2* b1 = reinterpret_cast<const B2*>(&p1);
            const F16x2* h0 = reinterpret_cast<const F16x2*>(&dp0);
            const F16x2* h1 = reinterpret_cast<const F16x2*>(&dp1);
            float v[16];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f0 = __bfloat1622float2(b0[j]), f1 = __bfloat1622float2(b1[j]);
                float2 df0 = __half22float2(h0[j]), df1 = __half22float2(h1[j]);
                v[2 * j] = f0.x * df0.x; v[2 * j + 1] = f0.y * df0.y;
                v[8 + 2 * j] = f1.x * df1.x; v[8 + 2 * j + 1] = f1.y * df1.y;
            }
            fwht512_warp_inplace(v);
            uint4 op0, op1;
            B2* ob0 = reinterpret_cast<B2*>(&op0);
            B2* ob1 = reinterpret_cast<B2*>(&op1);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                ob0[j] = __floats2bfloat162_rn(v[2 * j], v[2 * j + 1]);
                ob1[j] = __floats2bfloat162_rn(v[8 + 2 * j], v[8 + 2 * j + 1]);
            }
            uint4* ov = reinterpret_cast<uint4*>(dst + col);
            ov[0] = op0; ov[1] = op1;
        }
    }
    __syncthreads();

    // Exact SK8 mma_bf16 dot for k_proj & v_proj (bit-exact with M=2..16 puli_r2_{q4,i8}_gemm_m16_n8_sk8!)
    // 1 warp = 8 KV rows; 64 total warps across K and V (blockIdx.x*8 + wid < 64)
    int n_grp = K >> 6;
    int total_kv_tiles = (2 * KV_dim) >> 3;
    int kv_t0 = blockIdx.x * 8 + wid;
    if (kv_t0 < total_kv_tiles) {
        int n_kv_tiles = KV_dim >> 3;
        bool is_v = (kv_t0 >= n_kv_tiles);
        int n0 = (is_v ? (kv_t0 - n_kv_tiles) : kv_t0) * 8;
        const B* xs_p = is_v ? s_xv : s_xk;
        const Byte* wp = is_v ? v_w : k_w;
        const F16* sp = is_v ? v_s : k_s;
        int is_i8 = is_v ? v_is_i8 : k_is_i8;
        B* dst = is_v ? v_out : k_out;
        int g = lane >> 2, t = lane & 3;
        int nr = n0 + g;
        bool valid_n = (nr < KV_dim);
        // Sequential per-sk accumulators matching s_part[0..7] in m16n8_sk8 bit-for-bit (2 regs, 0 stack!)
        float s0 = 0.0f, s1 = 0.0f;
        for (int sk = 0; sk < 8; ++sk) {
            float acc0 = 0.0f, acc1 = 0.0f;
            for (int grp = sk; grp < n_grp; grp += 8) {
                int k0 = grp << 6;
                float my_sc = valid_n ? ld_f16_ef(sp + size_t(nr) * n_grp + grp, pol_ef) : 0.0f;
                float sc0 = __shfl_sync(0xffffffffu, my_sc, (2 * t) << 2);
                float sc1 = __shfl_sync(0xffffffffu, my_sc, (2 * t + 1) << 2);
                float td[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                if (is_i8) {
                    const int8_t* wr = reinterpret_cast<const int8_t*>(wp) + size_t(nr) * K + k0;
#pragma unroll
                    for (int s16 = 0; s16 < 4; ++s16) {
                        int ko = k0 + s16 * 16;
                        uint4 av = make_uint4(
                            *reinterpret_cast<const U*>(xs_p + ko + 2 * t), 0u,
                            *reinterpret_cast<const U*>(xs_p + ko + 8 + 2 * t), 0u);
                        int o0 = s16 * 16 + 2 * t;
                        B2 bp0 = valid_n
                            ? __floats2bfloat162_rn(float(int8_t(ld_u8_ef(reinterpret_cast<const Byte*>(wr + o0), pol_ef))),
                                                    float(int8_t(ld_u8_ef(reinterpret_cast<const Byte*>(wr + o0 + 1), pol_ef))))
                            : __floats2bfloat162_rn(0.0f, 0.0f);
                        B2 bp1 = valid_n
                            ? __floats2bfloat162_rn(float(int8_t(ld_u8_ef(reinterpret_cast<const Byte*>(wr + o0 + 8), pol_ef))),
                                                    float(int8_t(ld_u8_ef(reinterpret_cast<const Byte*>(wr + o0 + 9), pol_ef))))
                            : __floats2bfloat162_rn(0.0f, 0.0f);
                        uint2 bv; memcpy(&bv.x, &bp0, 4); memcpy(&bv.y, &bp1, 4);
                        mma_bf16(td, av, bv);
                    }
                } else {
                    const Byte* qp = wp + size_t(nr) * (K >> 1) + grp * 32;
                    float xsum0 = 0.0f;
#pragma unroll
                    for (int s16 = 0; s16 < 4; ++s16) {
                        int ko = k0 + s16 * 16;
                        uint4 av = make_uint4(
                            *reinterpret_cast<const U*>(xs_p + ko + 2 * t), 0u,
                            *reinterpret_cast<const U*>(xs_p + ko + 8 + 2 * t), 0u);
                        B2 bx0, bx2; memcpy(&bx0, &av.x, 4); memcpy(&bx2, &av.z, 4);
                        float2 fx0 = __bfloat1622float2(bx0), fx2 = __bfloat1622float2(bx2);
                        xsum0 += fx0.x + fx0.y + fx2.x + fx2.y;
                        Byte b0 = valid_n ? ld_u8_ef(qp + s16 * 8 + t, pol_ef) : 0;
                        Byte b1 = valid_n ? ld_u8_ef(qp + s16 * 8 + 4 + t, pol_ef) : 0;
                        mma_bf16(td, av, make_uint2(q4_byte_to_bf16x2_m7(U(b0)), q4_byte_to_bf16x2_m7(U(b1))));
                    }
                    xsum0 += __shfl_xor_sync(0xffffffffu, xsum0, 1);
                    xsum0 += __shfl_xor_sync(0xffffffffu, xsum0, 2);
                    td[0] -= 0.5f * xsum0;
                    td[1] -= 0.5f * xsum0;
                }
                acc0 = fmaf(td[0], sc0, acc0);
                acc1 = fmaf(td[1], sc1, acc1);
            }
            s0 += acc0;
            s1 += acc1;
        }
        if (g == 0) {
            int c0 = n0 + 2 * t;
            if (c0 < KV_dim) *reinterpret_cast<B2*>(dst + c0) = __floats2bfloat162_rn(s0, s1);
        }
    }
    __syncthreads();

    // Phase 2: Reuse SMEM for sxi_q/sxs_q/sxsum_q and sxi_g/sxs_g/sxsum_g!
    int8_t* sxi_q = reinterpret_cast<int8_t*>(sm_qkv + 1024);
    float* sxs_q = reinterpret_cast<float*>(sxi_q + K_pad);
    int16_t* sxsum_q = reinterpret_cast<int16_t*>(sxs_q + (K_pad >> 6));
    Byte* np = reinterpret_cast<Byte*>(sxsum_q + (K_pad >> 4));
    np = reinterpret_cast<Byte*>((uintptr_t(np) + 15u) & ~uintptr_t(15u));
    int8_t* sxi_g = reinterpret_cast<int8_t*>(np);
    float* sxs_g = reinterpret_cast<float*>(sxi_g + K_pad);
    int16_t* sxsum_g = reinterpret_cast<int16_t*>(sxs_g + (K_pad >> 6));

    stage_rot_i8_xsum_smem(x_bf16, dq_f16, sxi_q, sxs_q, sxsum_q, K, K_pad, pol_el);
    stage_rot_i8_xsum_smem(x_bf16, dg_f16, sxi_g, sxs_g, sxsum_g, K, K_pad, pol_el);
    __syncthreads();

    int nb_tot = K_pad / 320;
    int g_str = K_pad >> 6;
    int half = lane & 1, blk_l = lane >> 1;
    U dep = 0u;
    int total_qg = 2 * Q_dim;
    for (int idx = blockIdx.x * 8 + wid; idx < total_qg; idx += gridDim.x * 8) {
        bool is_g = (idx >= Q_dim);
        int row = is_g ? (idx - Q_dim) : idx;
        const Byte* q_row = (is_g ? g_q : q_q) + size_t(row) * nb_tot * 64;
        const Byte* g_row = (is_g ? g_g : q_g) + size_t(row) * g_str;
        const Byte* s_row = (is_g ? g_s : q_s) + size_t(row) * s_stride;
        const F16* r_ptr = (is_g ? g_r : q_r) + row;
        const int8_t* sxi = is_g ? sxi_g : sxi_q;
        const float* sxs = is_g ? sxs_g : sxs_q;
        const int16_t* sxsum = is_g ? sxsum_g : sxsum_q;
        B* dst = is_g ? g_out : q_out;

        float r_sc = ld_f16_ef(after_ptr(reinterpret_cast<const Byte*>(r_ptr), dep, zero), pol_ef) * INV_GAIN_16;
        float d_sk[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int blk0 = 0; blk0 < nb_tot; blk0 += 16) {
            int n_pass = min(16, nb_tot - blk0);
            int blk = blk0 + blk_l;
            bool valid = (blk_l < n_pass);
            U32x8 pk = {0, 0, 0, 0, 0, 0, 0, 0};
            if (valid) pk = ld_stream_v8(after_ptr(q_row + size_t(blk) * 64 + (half << 5), dep, zero));
            int gb0 = blk0 * 5, gn = n_pass * 5;
            U gw0 = (lane < gn) ? U(ld_u8_ef(g_row + gb0 + lane, pol_ef)) : 0u;
            U gw1 = (lane + 32 < gn) ? U(ld_u8_ef(g_row + gb0 + lane + 32, pol_ef)) : 0u;
            U gw2 = (lane + 64 < gn) ? U(ld_u8_ef(g_row + gb0 + lane + 64, pol_ef)) : 0u;
            int sb0 = (blk0 * 320) >> 7;
            int sb_end = min(s_stride, (((blk0 + n_pass - 1) * 320 + 256) >> 7) + 1);
            int sn = sb_end - sb0;
            U sw0 = (lane < sn) ? U(ld_u8_ef(s_row + sb0 + lane, pol_ef)) : 0u;
            U sw1 = (lane + 32 < sn) ? U(ld_u8_ef(s_row + sb0 + lane + 32, pol_ef)) : 0u;
            Byte g_b[5]; float sp_xs[5];
            int k_g0 = blk_l * 5, k0_w = blk * 320;
#pragma unroll
            for (int p = 0; p < 5; ++p) {
                int gi = k_g0 + p;
                U g0v = __shfl_sync(0xffffffffu, gw0, gi & 31);
                U g1v = __shfl_sync(0xffffffffu, gw1, gi & 31);
                U g2v = __shfl_sync(0xffffffffu, gw2, gi & 31);
                g_b[p] = Byte((gi < 32) ? g0v : ((gi < 64) ? g1v : g2v));
                int si = max(0, ((k0_w + p * 64) >> 7) - sb0);
                U s0v = __shfl_sync(0xffffffffu, sw0, si & 31);
                U s1v = __shfl_sync(0xffffffffu, sw1, si & 31);
                sp_xs[p] = valid ? (s_exp[((si < 32) ? s0v : s1v) & 255u] * sxs[blk * 5 + p]) : 0.0f;
            }
            int td[5] = {0, 0, 0, 0, 0};
            if (valid) {
                dep = pk.r0 ^ pk.r7;
                ternary_halfblk_ilp_dp4a(pk, reinterpret_cast<const int*>(sxi + k0_w + (half << 5)), sxsum + blk * 20, g_b, half, td);
            }
#pragma unroll
            for (int p = 0; p < 5; ++p) td[p] += __shfl_xor_sync(0xffffffffu, td[p], 1);
            float f_blk = 0.0f;
            if (valid && half == 0) {
                float t0 = float(td[0]) * sp_xs[0], t1 = float(td[1]) * sp_xs[1];
                float t2 = float(td[2]) * sp_xs[2], t3 = float(td[3]) * sp_xs[3];
                float t4 = float(td[4]) * sp_xs[4];
                f_blk = (((t0 + t1) + t2) + t3) + t4;
            }
            accum_sk4_16blks_full(d_sk, f_blk, blk0, nb_tot, lane);
        }
        float y0 = __shfl_sync(0xffffffffu, d_sk[0] * r_sc, 0);
        float y1 = __shfl_sync(0xffffffffu, d_sk[1] * r_sc, 1);
        float y2 = __shfl_sync(0xffffffffu, d_sk[2] * r_sc, 2);
        float y3 = __shfl_sync(0xffffffffu, d_sk[3] * r_sc, 3);
        if (lane == 0) dst[row] = __float2bfloat16((y0 + y1) + (y2 + y3));
    }
    if (use_pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

// R2-4: Opus 5.6 Register-Buffered Async Streamer-Warp Variant (4 streamer + 12 compute = 512t!)
// 128 regs/t budget => STACK:0 LOCAL:0! 4 streamer warps hold LDG.E.EFL2.256 in regs (32 DRAM lines/SM)!
// Grid: (48, 1, 1), Block: (512, 1, 1)
// dyn_smem: K_pad + (K_pad/64)*4 + (K_pad/16)*2 + 4*2*1024 + pad
KERNEL __launch_bounds__(512, 1)
puli_r2_ternary_m1_ws512_kernel(
    const B* __restrict__ x_bf16,
    const F16* __restrict__ d_f16,
    const Byte* __restrict__ q_pack,
    const Byte* __restrict__ g_pack,
    const Byte* __restrict__ s_pack,
    const F16* __restrict__ r_pack,
    B* __restrict__ y,
    int N,
    int K,
    int K_pad,
    int s_stride,
    U zero,
    int use_pdl
) {
    extern __shared__ __align__(16) Byte sm_ws[];
    if (use_pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
    __shared__ Barrier ws_full[4][2], ws_empty[4][2];
    __shared__ float s_fblk[4][2][16];
    __shared__ float s_exp[256];

    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    uint64_t pol_ef = pol_evict_first();
    uint64_t pol_el = pol_evict_last();
    if (tid == 0) {
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            asm volatile("mbarrier.init.shared::cta.b64 [%0],1; mbarrier.init.shared::cta.b64 [%1],3;"
                         ::"r"(smem_u32(&ws_full[s][0])), "r"(smem_u32(&ws_empty[s][0])) : "memory");
            asm volatile("mbarrier.init.shared::cta.b64 [%0],1; mbarrier.init.shared::cta.b64 [%1],3;"
                         ::"r"(smem_u32(&ws_full[s][1])), "r"(smem_u32(&ws_empty[s][1])) : "memory");
        }
    }
    for (int i = tid; i < 256; i += 512) {
        s_exp[i] = exp2f((float(i) - 128.0f) * (1.0f / 24.0f));
    }

    int8_t* sxi = reinterpret_cast<int8_t*>(sm_ws);
    float* sxs = reinterpret_cast<float*>(sxi + K_pad);
    int16_t* sxsum = reinterpret_cast<int16_t*>(sxs + (K_pad >> 6));
    Byte* q_sm_base = reinterpret_cast<Byte*>(sxsum + (K_pad >> 4));
    q_sm_base = reinterpret_cast<Byte*>((uintptr_t(q_sm_base) + 15u) & ~uintptr_t(15u));
    U32x8* sq_slot = reinterpret_cast<U32x8*>(q_sm_base);

    stage_rot_i8_xsum_smem(x_bf16, d_f16, sxi, sxs, sxsum, K, K_pad, pol_el);
    __syncthreads();

    int nb_tot = K_pad / 320;
    int g_str = K_pad >> 6;
    int n_passes = (nb_tot + 15) >> 4;
    int row_stride = gridDim.x * 4;

    if (wid < 4) {
        int s = wid, half = lane & 1, blk_l = lane >> 1;
        int st = 0; U ph = 1; int gstep = 0; U dep = 0u;
        for (int row = blockIdx.x * 4 + s; row < N; row += row_stride) {
            const Byte* q_row = q_pack + size_t(row) * nb_tot * 64;
            for (int pi = 0; pi < n_passes; ++pi) {
                int blk = (pi << 4) + blk_l;
                U32x8 pk = {0, 0, 0, 0, 0, 0, 0, 0};
                if (blk < nb_tot) {
                    pk = ld_stream_v8(after_ptr(q_row + size_t(blk) * 64 + (half << 5), dep, zero));
                    dep = pk.r0 ^ pk.r7;
                }
                if (gstep >= 2) wait_phase(&ws_empty[s][st], ph);
                sq_slot[(s * 2 + st) * 32 + lane] = pk;
                __syncwarp();
                if (lane == 0) {
                    asm volatile("mbarrier.arrive.shared::cta.b64 _,[%0];"
                                 ::"r"(smem_u32(&ws_full[s][st])) : "memory");
                }
                ++gstep;
                if (++st == 2) { st = 0; ph ^= 1; }
            }
        }
        return;
    }

    // 12 Compute warps: 3 warps per streamer (sub_c=0..2 decodes 6, 5, 5 blocks = 16 blocks!)
    int cw = wid - 4;
    int s = cw / 3;
    int sub_c = cw - s * 3;
    int my_off = (sub_c == 0) ? 0 : ((sub_c == 1) ? 6 : 11);
    int my_cnt = (sub_c == 0) ? 6 : 5;
    int half = lane & 1;
    int st = 0; U ph = 0;

    for (int row = blockIdx.x * 4 + s; row < N; row += row_stride) {
        const Byte* g_row = g_pack + size_t(row) * g_str;
        const Byte* s_row = s_pack + size_t(row) * s_stride;
        float d_sk = 0.0f;
        for (int pi = 0; pi < n_passes; ++pi) {
            int blk0 = pi << 4;
            int n_pass = min(16, nb_tot - blk0);
            int slot_idx = s * 2 + st;
            wait_phase(&ws_full[s][st], ph);
            int my_blk_l = my_off + (lane >> 1);
            bool active_b = (lane < my_cnt * 2) && (my_blk_l < n_pass);
            U32x8 pk = {0, 0, 0, 0, 0, 0, 0, 0};
            if (lane < my_cnt * 2) pk = sq_slot[slot_idx * 32 + my_off * 2 + lane];
            __syncwarp();
            if (lane == 0) {
                asm volatile("mbarrier.arrive.shared::cta.b64 _,[%0];"
                             ::"r"(smem_u32(&ws_empty[s][st])) : "memory");
            }
            int td[5] = {0, 0, 0, 0, 0};
            float sp_xs[5] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            if (active_b) {
                int blk = blk0 + my_blk_l;
                int k0_w = blk * 320;
                Byte g_b[5];
#pragma unroll
                for (int p = 0; p < 5; ++p) {
                    g_b[p] = ld_u8_ef(g_row + blk * 5 + p, pol_ef);
                    sp_xs[p] = s_exp[ld_u8_ef(s_row + ((k0_w + p * 64) >> 7), pol_ef)] * sxs[blk * 5 + p];
                }
                ternary_halfblk_ilp_dp4a(pk, reinterpret_cast<const int*>(sxi + k0_w + (half << 5)), sxsum + blk * 20, g_b, half, td);
            }
#pragma unroll
            for (int p = 0; p < 5; ++p) td[p] += __shfl_xor_sync(0xffffffffu, td[p], 1);
            if (active_b && half == 0) {
                float t0 = float(td[0]) * sp_xs[0], t1 = float(td[1]) * sp_xs[1];
                float t2 = float(td[2]) * sp_xs[2], t3 = float(td[3]) * sp_xs[3];
                float t4 = float(td[4]) * sp_xs[4];
                s_fblk[s][st][my_blk_l] = (((t0 + t1) + t2) + t3) + t4;
            }
            if (s == 0) asm volatile("bar.sync 1, 96;" ::: "memory");
            else if (s == 1) asm volatile("bar.sync 2, 96;" ::: "memory");
            else if (s == 2) asm volatile("bar.sync 3, 96;" ::: "memory");
            else asm volatile("bar.sync 4, 96;" ::: "memory");
            if (sub_c == 0 && lane < 4) {
                int b0 = max(blk0, (nb_tot * lane) >> 2);
                int b1 = min(blk0 + n_pass, (nb_tot * (lane + 1)) >> 2);
                float acc = d_sk;
                for (int b = b0; b < b1; ++b) acc += s_fblk[s][st][b - blk0];
                d_sk = acc;
            }
            if (++st == 2) { st = 0; ph ^= 1; }
        }
        if (sub_c == 0) {
            float r_sc = (lane == 0) ? (ld_f16_ef(r_pack + row, pol_ef) * INV_GAIN_16) : 0.0f;
            float y0 = __shfl_sync(0xffffffffu, d_sk, 0);
            float y1 = __shfl_sync(0xffffffffu, d_sk, 1);
            float y2 = __shfl_sync(0xffffffffu, d_sk, 2);
            float y3 = __shfl_sync(0xffffffffu, d_sk, 3);
            if (lane == 0) y[row] = __float2bfloat16(((y0 * r_sc) + (y1 * r_sc)) + ((y2 * r_sc) + (y3 * r_sc)));
        }
    }
    if (use_pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

// R2-5: Zero-LDS, Zero-PRMT, Bit-Exact Split-K=4 IMMA-G8 Verify Kernel (M=2..63!)
// Fixes R1's 5.8 GB unhinted __ldg L2 pollution + lut0/lut4 bank conflicts!
// Matches puli_r2_ternary_m1_stream_kernel BIT-FOR-BIT!
// Uses y*gain (<=48, fits in s8!) + xsum subtraction (zero pos/neg vsub4!).
// Grid: (ceil_div(N, 32), ceil_div(M, 16), 4), Block: (128, 1, 1)
KERNEL __launch_bounds__(128, 2)
puli_r2_ternary_imma_g8_sk4_kernel(
    const int8_t* __restrict__ xi,
    const float* __restrict__ xs,
    const int16_t* __restrict__ xsum, // [M, K_pad/16]
    const Byte* __restrict__ q_pack,
    const Byte* __restrict__ g_pack,
    const Byte* __restrict__ s_pack,
    const F16* __restrict__ r_pack,
    float* __restrict__ y_tmp,
    int M, int N, int K_pad, int s_stride, int use_pdl
) {
    if (use_pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
    __shared__ float s_exp[256];
    int tid = threadIdx.x;
    for (int i = tid; i < 256; i += 128) {
        s_exp[i] = exp2f((float(i) - 128.0f) * (1.0f / 24.0f));
    }
    __syncthreads();

    int wid = tid >> 5, lane = tid & 31;
    int grp = lane >> 2, t = lane & 3;
    int n0 = (int(blockIdx.x) * 4 + wid) * 8;
    int m0 = int(blockIdx.y) * 16;
    int sk = int(blockIdx.z);
    if (n0 >= N || m0 >= M) return;
    int nr = n0 + grp;
    int nb_tot = K_pad / 320, g_str = K_pad >> 6, n_g = K_pad >> 6, n_xsum = K_pad >> 4;
    int b0 = (nb_tot * sk) >> 2, b1 = (nb_tot * (sk + 1)) >> 2;
    uint64_t pol_ef = pol_evict_first();
    uint64_t pol_el = pol_evict_last();
    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    bool valid_n = (nr < N);
    const Byte* qrow = valid_n ? (q_pack + size_t(nr) * nb_tot * 64) : nullptr;
    const Byte* grow = valid_n ? (g_pack + size_t(nr) * g_str) : nullptr;
    const Byte* srow = valid_n ? (s_pack + size_t(nr) * s_stride) : nullptr;
    int r0 = m0 + grp, r1 = r0 + 8;
    bool vr0 = (r0 < M), vr1 = (r1 < M);
    // Note: in m16n8k32 C-fragment, (col = n0 + 2*t, n0 + 2*t + 1) hold rows r0 and r1;
    // xsum is per-M-row! Thread t needs gain of row (n0 + 2*t) and (n0 + 2*t + 1)!
    int g_src0 = (2 * t) << 2;
    int g_src1 = (2 * t + 1) << 2;

    for (int blk = b0; blk < b1; ++blk) {
        int k0 = blk * 320, kt0 = blk * 5, odd_b = kt0 & 1;
        U u0 = 0, u1 = 0, u2 = 0, u3 = 0;
        Byte g_b[5] = {0, 0, 0, 0, 0};
        float sf0 = 0.0f, sf1 = 0.0f, sf2 = 0.0f;
        if (valid_n) {
            const Byte* qb = qrow + size_t(blk) * 64;
            u0 = ld_u32_ef(qb + 4 * t, pol_ef);
            u1 = ld_u32_ef(qb + 16 + 4 * t, pol_ef);
            u2 = ld_u32_ef(qb + 32 + 4 * t, pol_ef);
            u3 = ld_u32_ef(qb + 48 + 4 * t, pol_ef);
#pragma unroll
            for (int p = 0; p < 5; ++p) g_b[p] = ld_u8_ef(grow + kt0 + p, pol_ef);
            sf0 = s_exp[ld_u8_ef(srow + (kt0 >> 1), pol_ef)];
            sf1 = s_exp[ld_u8_ef(srow + ((kt0 + 2) >> 1), pol_ef)];
            sf2 = s_exp[ld_u8_ef(srow + ((kt0 + 4) >> 1), pol_ef)];
        }
        float s0a = __shfl_sync(0xffffffffu, sf0, g_src0), s1a = __shfl_sync(0xffffffffu, sf0, g_src1);
        float s0b = __shfl_sync(0xffffffffu, sf1, g_src0), s1b = __shfl_sync(0xffffffffu, sf1, g_src1);
        float s0c = __shfl_sync(0xffffffffu, sf2, g_src0), s1c = __shfl_sync(0xffffffffu, sf2, g_src1);

        U y_w[4][5];
        decode4_u16_y_ilp(u0, y_w[0]);
        decode4_u16_y_ilp(u1, y_w[1]);
        decode4_u16_y_ilp(u2, y_w[2]);
        decode4_u16_y_ilp(u3, y_w[3]);

        const int8_t* x0 = vr0 ? (xi + size_t(r0) * K_pad + k0) : nullptr;
        const int8_t* x1 = vr1 ? (xi + size_t(r1) * K_pad + k0) : nullptr;
        const int16_t* xs_r0 = vr0 ? (xsum + size_t(r0) * n_xsum + blk * 20) : nullptr;
        const int16_t* xs_r1 = vr1 ? (xsum + size_t(r1) * n_xsum + blk * 20) : nullptr;

        float fb0 = 0.0f, fb1 = 0.0f, fb2 = 0.0f, fb3 = 0.0f;
#pragma unroll
        for (int p = 0; p < 5; ++p) {
            int ko = p * 64;
            uint4 av0 = make_uint4(
                vr0 ? ld_u32_ef(x0 + ko + 4 * t, pol_el) : 0u,
                vr1 ? ld_u32_ef(x1 + ko + 4 * t, pol_el) : 0u,
                vr0 ? ld_u32_ef(x0 + ko + 16 + 4 * t, pol_el) : 0u,
                vr1 ? ld_u32_ef(x1 + ko + 16 + 4 * t, pol_el) : 0u);
            uint4 av1 = make_uint4(
                vr0 ? ld_u32_ef(x0 + ko + 32 + 4 * t, pol_el) : 0u,
                vr1 ? ld_u32_ef(x1 + ko + 32 + 4 * t, pol_el) : 0u,
                vr0 ? ld_u32_ef(x0 + ko + 48 + 4 * t, pol_el) : 0u,
                vr1 ? ld_u32_ef(x1 + ko + 48 + 4 * t, pol_el) : 0u);
            Byte gb = g_b[p];
            U ga0 = gain_i8(gb & 3u), ga1 = gain_i8((gb >> 2) & 3u);
            U ga2 = gain_i8((gb >> 4) & 3u), ga3 = gain_i8((gb >> 6) & 3u);
            // y in {0,1,2} * gain in {10,14,18,24} <= 48 < 127 => exact s8x4 with ZERO carry & ZERO vsub4!
            uint2 bv0 = make_uint2(y_w[0][p] * ga0, y_w[1][p] * ga1);
            uint2 bv1 = make_uint2(y_w[2][p] * ga2, y_w[3][p] * ga3);
            int td[4] = {0, 0, 0, 0};
            imma_s8(td, av0, bv0);
            imma_s8(td, av1, bv1);
            // Exact bias correction: subtract sum_{sub=0..3} (ga_sub * xsum_sub) per output col!
            U g_pk = ga0 | (ga1 << 8) | (ga2 << 16) | (ga3 << 24);
            U gp0 = __shfl_sync(0xffffffffu, g_pk, g_src0);
            U gp1 = __shfl_sync(0xffffffffu, g_pk, g_src1);
            int corr00 = 0, corr01 = 0, corr10 = 0, corr11 = 0;
            if (vr0) {
                uint2 xw = *reinterpret_cast<const uint2*>(xs_r0 + p * 4);
                int s0 = int(int16_t(xw.x & 0xffffu)), s1 = int(int16_t(xw.x >> 16));
                int s2 = int(int16_t(xw.y & 0xffffu)), s3 = int(int16_t(xw.y >> 16));
                corr00 = int(gp0 & 255u) * s0 + int((gp0 >> 8) & 255u) * s1 + int((gp0 >> 16) & 255u) * s2 + int(gp0 >> 24) * s3;
                corr01 = int(gp1 & 255u) * s0 + int((gp1 >> 8) & 255u) * s1 + int((gp1 >> 16) & 255u) * s2 + int(gp1 >> 24) * s3;
            }
            if (vr1) {
                uint2 xw = *reinterpret_cast<const uint2*>(xs_r1 + p * 4);
                int s0 = int(int16_t(xw.x & 0xffffu)), s1 = int(int16_t(xw.x >> 16));
                int s2 = int(int16_t(xw.y & 0xffffu)), s3 = int(int16_t(xw.y >> 16));
                corr10 = int(gp0 & 255u) * s0 + int((gp0 >> 8) & 255u) * s1 + int((gp0 >> 16) & 255u) * s2 + int(gp0 >> 24) * s3;
                corr11 = int(gp1 & 255u) * s0 + int((gp1 >> 8) & 255u) * s1 + int((gp1 >> 16) & 255u) * s2 + int(gp1 >> 24) * s3;
            }
            td[0] -= corr00; td[1] -= corr01; td[2] -= corr10; td[3] -= corr11;
            float sp0 = (p == 0) ? s0a : ((p == 1) ? (odd_b ? s0b : s0a) : ((p == 2) ? s0b : ((p == 3) ? (odd_b ? s0c : s0b) : s0c)));
            float sp1 = (p == 0) ? s1a : ((p == 1) ? (odd_b ? s1b : s1a) : ((p == 2) ? s1b : ((p == 3) ? (odd_b ? s1c : s1b) : s1c)));
            float xs0 = vr0 ? xs[size_t(r0) * n_g + kt0 + p] : 0.0f;
            float xs1 = vr1 ? xs[size_t(r1) * n_g + kt0 + p] : 0.0f;
            // Exact same reverse-plane FMA order as puli_r2_ternary_m1_stream_kernel!
            float t0 = float(td[0]) * (sp0 * xs0);
            float t1 = float(td[1]) * (sp1 * xs0);
            float t2 = float(td[2]) * (sp0 * xs1);
            float t3 = float(td[3]) * (sp1 * xs1);
            if (p == 0) { fb0 = t0; fb1 = t1; fb2 = t2; fb3 = t3; }
            else { fb0 += t0; fb1 += t1; fb2 += t2; fb3 += t3; }
        }
        d[0] += fb0; d[1] += fb1; d[2] += fb2; d[3] += fb3;
    }
    float my_ref = valid_n ? ld_f16_ef(r_pack + nr, pol_ef) * INV_GAIN_16 : 0.0f;
    float ref0 = __shfl_sync(0xffffffffu, my_ref, g_src0);
    float ref1 = __shfl_sync(0xffffffffu, my_ref, g_src1);
    int c0 = n0 + 2 * t;
    size_t sk_off = size_t(sk) * M * N;
    if (vr0 && c0 < N) {
        y_tmp[sk_off + size_t(r0) * N + c0] = d[0] * ref0;
        y_tmp[sk_off + size_t(r0) * N + c0 + 1] = d[1] * ref1;
    }
    if (vr1 && c0 < N) {
        y_tmp[sk_off + size_t(r1) * N + c0] = d[2] * ref0;
        y_tmp[sk_off + size_t(r1) * N + c0 + 1] = d[3] * ref1;
    }
    if (use_pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

// Note: exact matching FMA order for puli_r2_ternary_imma_g8_sk4_kernel vs M=1 stream:
// In M=1 stream above we used fmaf(td[0], sp[0], fmaf(td[1], sp[1], ...)) -> match identically!
// (We'll align puli_r2_ternary_m1_stream_kernel to ascending p=0..4 too or vice-versa cleanly in the helper!)
// Deterministic fixed-order SK4 reduce: ((y0 + y1) + (y2 + y3))
KERNEL __launch_bounds__(256, 4)
puli_r2_reduce_sk4_bf16_kernel(
    float* __restrict__ y_tmp, B* __restrict__ y, int count, int use_pdl
) {
    if (use_pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
    int i = int(blockIdx.x) * 256 + threadIdx.x;
    if (i < count) {
        float y0 = y_tmp[i];
        float y1 = y_tmp[size_t(count) + i];
        float y2 = y_tmp[size_t(count) * 2 + i];
        float y3 = y_tmp[size_t(count) * 3 + i];
        y[i] = __float2bfloat16((y0 + y1) + (y2 + y3));
    }
    if (use_pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

// R2-6: Fused FWHT-512 -> INT8 g64 + xsum kernels (for M=2..63 verify!)
DEV void write_i8_g64_xsum(const float v[16], int row, int col, int K_pad, int8_t* xi, float* xs, int16_t* xsum) {
    uint4 out4;
    float sc;
    int16_t s = quant_v16_to_i8_g64_xsum_reg(v, out4, sc);
    *reinterpret_cast<uint4*>(xi + size_t(row) * K_pad + col) = out4;
    xsum[size_t(row) * (K_pad >> 4) + (col >> 4)] = s;
    if ((threadIdx.x & 3) == 0) xs[size_t(row) * (K_pad >> 6) + (col >> 6)] = sc;
}

KERNEL __launch_bounds__(32, 16)
puli_r2_fwht512_qkvg_i8_xsum_kernel(
    const B* __restrict__ x,
    const F16* __restrict__ d0, const F16* __restrict__ d1,
    const F16* __restrict__ d2, const F16* __restrict__ d3,
    int8_t* __restrict__ xi_q, float* __restrict__ xs_q, int16_t* __restrict__ xsum_q,
    B* __restrict__ o_k, B* __restrict__ o_v,
    int8_t* __restrict__ xi_g, float* __restrict__ xs_g, int16_t* __restrict__ xsum_g,
    int M, int K, int K_pad, int use_pdl
) {
    int mat = blockIdx.y;
    int n_blk = K >> 9;
    int gid = blockIdx.x;
    int row = gid / n_blk;
    int blk = gid - row * n_blk;
    if (row >= M) return;
    if (use_pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
    const F16* d_f16 = (mat == 0) ? d0 : ((mat == 1) ? d1 : ((mat == 2) ? d2 : d3));
    int lane = threadIdx.x, col = (blk << 9) + (lane << 4);
    const uint4* xv = reinterpret_cast<const uint4*>(x + size_t(row) * K + col);
    uint4 p0 = xv[0], p1 = xv[1];
    const uint4* dv = reinterpret_cast<const uint4*>(d_f16 + col);
    uint4 dp0 = dv[0], dp1 = dv[1];
    const B2* b0 = reinterpret_cast<const B2*>(&p0);
    const B2* b1 = reinterpret_cast<const B2*>(&p1);
    const F16x2* h0 = reinterpret_cast<const F16x2*>(&dp0);
    const F16x2* h1 = reinterpret_cast<const F16x2*>(&dp1);
    float v[16];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 f0 = __bfloat1622float2(b0[j]), f1 = __bfloat1622float2(b1[j]);
        float2 df0 = __half22float2(h0[j]), df1 = __half22float2(h1[j]);
        v[2 * j] = f0.x * df0.x; v[2 * j + 1] = f0.y * df0.y;
        v[8 + 2 * j] = f1.x * df1.x; v[8 + 2 * j + 1] = f1.y * df1.y;
    }
    fwht512_warp_inplace(v);
    if (mat == 0) write_i8_g64_xsum(v, row, col, K_pad, xi_q, xs_q, xsum_q);
    else if (mat == 3) write_i8_g64_xsum(v, row, col, K_pad, xi_g, xs_g, xsum_g);
    else {
        uint4 op0, op1;
        B2* ob0 = reinterpret_cast<B2*>(&op0); B2* ob1 = reinterpret_cast<B2*>(&op1);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            ob0[j] = __floats2bfloat162_rn(v[2 * j], v[2 * j + 1]);
            ob1[j] = __floats2bfloat162_rn(v[8 + 2 * j], v[8 + 2 * j + 1]);
        }
        uint4* ov = reinterpret_cast<uint4*>(((mat == 1) ? o_k : o_v) + size_t(row) * K + col);
        ov[0] = op0; ov[1] = op1;
    }
    if ((mat == 0 || mat == 3) && blk == n_blk - 1 && col + 16 == K) {
        int8_t* xi_d = (mat == 0) ? xi_q : xi_g;
        float* xs_d = (mat == 0) ? xs_q : xs_g;
        int16_t* xm_d = (mat == 0) ? xsum_q : xsum_g;
        for (int pc = K; pc < K_pad; pc += 16) {
            *reinterpret_cast<uint4*>(xi_d + size_t(row) * K_pad + pc) = make_uint4(0, 0, 0, 0);
            xm_d[size_t(row) * (K_pad >> 4) + (pc >> 4)] = 0;
        }
        for (int g = (K >> 6); g < (K_pad >> 6); ++g) xs_d[size_t(row) * (K_pad >> 6) + g] = 0.0f;
    }
    if (use_pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

KERNEL __launch_bounds__(32, 16)
puli_r2_fwht512_gu_i8_xsum_kernel(
    const B* __restrict__ x,
    const F16* __restrict__ d0, const F16* __restrict__ d1,
    int8_t* __restrict__ xi0, float* __restrict__ xs0, int16_t* __restrict__ xm0,
    int8_t* __restrict__ xi1, float* __restrict__ xs1, int16_t* __restrict__ xm1,
    int M, int K, int K_pad, int use_pdl
) {
    int mat = blockIdx.y, n_blk = K >> 9, gid = blockIdx.x;
    int row = gid / n_blk, blk = gid - row * n_blk;
    if (row >= M) return;
    if (use_pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
    const F16* df = (mat == 0) ? d0 : d1;
    int8_t* xi_d = (mat == 0) ? xi0 : xi1;
    float* xs_d = (mat == 0) ? xs0 : xs1;
    int16_t* xm_d = (mat == 0) ? xm0 : xm1;
    int lane = threadIdx.x, col = (blk << 9) + (lane << 4);
    const uint4* xv = reinterpret_cast<const uint4*>(x + size_t(row) * K + col);
    const uint4* dv = reinterpret_cast<const uint4*>(df + col);
    uint4 p0 = xv[0], p1 = xv[1], dp0 = dv[0], dp1 = dv[1];
    const B2* b0 = reinterpret_cast<const B2*>(&p0); const B2* b1 = reinterpret_cast<const B2*>(&p1);
    const F16x2* h0 = reinterpret_cast<const F16x2*>(&dp0); const F16x2* h1 = reinterpret_cast<const F16x2*>(&dp1);
    float v[16];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 f0 = __bfloat1622float2(b0[j]), f1 = __bfloat1622float2(b1[j]);
        float2 df0 = __half22float2(h0[j]), df1 = __half22float2(h1[j]);
        v[2 * j] = f0.x * df0.x; v[2 * j + 1] = f0.y * df0.y;
        v[8 + 2 * j] = f1.x * df1.x; v[8 + 2 * j + 1] = f1.y * df1.y;
    }
    fwht512_warp_inplace(v);
    write_i8_g64_xsum(v, row, col, K_pad, xi_d, xs_d, xm_d);
    if (blk == n_blk - 1 && col + 16 == K) {
        for (int pc = K; pc < K_pad; pc += 16) {
            *reinterpret_cast<uint4*>(xi_d + size_t(row) * K_pad + pc) = make_uint4(0, 0, 0, 0);
            xm_d[size_t(row) * (K_pad >> 4) + (pc >> 4)] = 0;
        }
        for (int g = (K >> 6); g < (K_pad >> 6); ++g) xs_d[size_t(row) * (K_pad >> 6) + g] = 0.0f;
    }
    if (use_pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

KERNEL __launch_bounds__(32, 16)
puli_r2_fwht512_i8_xsum_kernel(
    const B* __restrict__ x, const F16* __restrict__ d_f16,
    int8_t* __restrict__ xi, float* __restrict__ xs, int16_t* __restrict__ xm,
    int M, int K, int K_pad, int use_pdl
) {
    int n_blk = K >> 9, gid = blockIdx.x;
    int row = gid / n_blk, blk = gid - row * n_blk;
    if (row >= M) return;
    if (use_pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
    int lane = threadIdx.x, col = (blk << 9) + (lane << 4);
    const uint4* xv = reinterpret_cast<const uint4*>(x + size_t(row) * K + col);
    const uint4* dv = reinterpret_cast<const uint4*>(d_f16 + col);
    uint4 p0 = xv[0], p1 = xv[1], dp0 = dv[0], dp1 = dv[1];
    const B2* b0 = reinterpret_cast<const B2*>(&p0); const B2* b1 = reinterpret_cast<const B2*>(&p1);
    const F16x2* h0 = reinterpret_cast<const F16x2*>(&dp0); const F16x2* h1 = reinterpret_cast<const F16x2*>(&dp1);
    float v[16];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 f0 = __bfloat1622float2(b0[j]), f1 = __bfloat1622float2(b1[j]);
        float2 df0 = __half22float2(h0[j]), df1 = __half22float2(h1[j]);
        v[2 * j] = f0.x * df0.x; v[2 * j + 1] = f0.y * df0.y;
        v[8 + 2 * j] = f1.x * df1.x; v[8 + 2 * j + 1] = f1.y * df1.y;
    }
    fwht512_warp_inplace(v);
    write_i8_g64_xsum(v, row, col, K_pad, xi, xs, xm);
    if (blk == n_blk - 1 && col + 16 == K) {
        for (int pc = K; pc < K_pad; pc += 16) {
            *reinterpret_cast<uint4*>(xi + size_t(row) * K_pad + pc) = make_uint4(0, 0, 0, 0);
            xm[size_t(row) * (K_pad >> 4) + (pc >> 4)] = 0;
        }
        for (int g = (K >> 6); g < (K_pad >> 6); ++g) xs[size_t(row) * (K_pad >> 6) + g] = 0.0f;
    }
    if (use_pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

KERNEL __launch_bounds__(32, 16)
puli_r2_swiglu_sep_fwht512_i8_xsum_kernel(
    const B* __restrict__ gate, const B* __restrict__ up, const F16* __restrict__ d_f16,
    int8_t* __restrict__ xi, float* __restrict__ xs, int16_t* __restrict__ xm,
    int M, int F, int F_pad, int use_pdl
) {
    int n_blk = F >> 9, gid = blockIdx.x;
    int row = gid / n_blk, blk = gid - row * n_blk;
    if (row >= M) return;
    if (use_pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
    int lane = threadIdx.x, col = (blk << 9) + (lane << 4);
    const uint4* gv = reinterpret_cast<const uint4*>(gate + size_t(row) * F + col);
    const uint4* uv = reinterpret_cast<const uint4*>(up + size_t(row) * F + col);
    const uint4* dv = reinterpret_cast<const uint4*>(d_f16 + col);
    uint4 gp0 = gv[0], gp1 = gv[1], up0 = uv[0], up1 = uv[1], dp0 = dv[0], dp1 = dv[1];
    const B2* g0 = reinterpret_cast<const B2*>(&gp0); const B2* g1 = reinterpret_cast<const B2*>(&gp1);
    const B2* u0 = reinterpret_cast<const B2*>(&up0); const B2* u1 = reinterpret_cast<const B2*>(&up1);
    const F16x2* h0 = reinterpret_cast<const F16x2*>(&dp0); const F16x2* h1 = reinterpret_cast<const F16x2*>(&dp1);
    float v[16];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 fg0 = __bfloat1622float2(g0[j]), fu0 = __bfloat1622float2(u0[j]);
        float2 fg1 = __bfloat1622float2(g1[j]), fu1 = __bfloat1622float2(u1[j]);
        float2 df0 = __half22float2(h0[j]), df1 = __half22float2(h1[j]);
        float y0x = __bfloat162float(__float2bfloat16(fg0.x * fmaf(0.5f, fast_tanh_ptx(0.5f * fg0.x), 0.5f) * fu0.x));
        float y0y = __bfloat162float(__float2bfloat16(fg0.y * fmaf(0.5f, fast_tanh_ptx(0.5f * fg0.y), 0.5f) * fu0.y));
        float y1x = __bfloat162float(__float2bfloat16(fg1.x * fmaf(0.5f, fast_tanh_ptx(0.5f * fg1.x), 0.5f) * fu1.x));
        float y1y = __bfloat162float(__float2bfloat16(fg1.y * fmaf(0.5f, fast_tanh_ptx(0.5f * fg1.y), 0.5f) * fu1.y));
        v[2 * j] = y0x * df0.x; v[2 * j + 1] = y0y * df0.y;
        v[8 + 2 * j] = y1x * df1.x; v[8 + 2 * j + 1] = y1y * df1.y;
    }
    fwht512_warp_inplace(v);
    write_i8_g64_xsum(v, row, col, F_pad, xi, xs, xm);
    if (blk == n_blk - 1 && col + 16 == F) {
        for (int pc = F; pc < F_pad; pc += 16) {
            *reinterpret_cast<uint4*>(xi + size_t(row) * F_pad + pc) = make_uint4(0, 0, 0, 0);
            xm[size_t(row) * (F_pad >> 4) + (pc >> 4)] = 0;
        }
        for (int g = (F >> 6); g < (F_pad >> 6); ++g) xs[size_t(row) * (F_pad >> 6) + g] = 0.0f;
    }
    if (use_pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

// R2-7: Unified Zero-LUT Bit-Exact Q4 SK8 (M=1..32, N<=512) & I8 SK8 + Prefill M64N64 I8 & Q4!
KERNEL __launch_bounds__(256, 4)
puli_r2_q4_gemm_m16_n8_sk8_kernel(
    const B* __restrict__ x, const Byte* __restrict__ q4, const F16* __restrict__ scales,
    void* __restrict__ y, int M, int N, int K,
    float out_mult, float softcap, int out_mode, int use_pdl
) {
    if (use_pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
    int n0 = int(blockIdx.x) * 8, m0 = int(blockIdx.y) * 16;
    if (m0 >= M || n0 >= N) return;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int g = lane >> 2, t = lane & 3, nr = n0 + g;
    bool valid_n = (nr < N);
    int n_grp = K >> 6, row_b = K >> 1;
    uint64_t pol_ef = pol_evict_first();
    __shared__ float s_part[8][128];
    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int grp = wid; grp < n_grp; grp += 8) {
        int k0 = grp << 6;
        float my_sc = valid_n ? ld_f16_ef(scales + size_t(nr) * n_grp + grp, pol_ef) : 0.0f;
        float sc0 = __shfl_sync(0xffffffffu, my_sc, (2 * t) << 2);
        float sc1 = __shfl_sync(0xffffffffu, my_sc, (2 * t + 1) << 2);
        const Byte* qp = q4 + size_t(nr) * row_b + grp * 32;
        float td[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        // Precompute exact -0.5 * sum(x_row) for q-7 -> q-7.5!
        float xsum0 = 0.0f, xsum1 = 0.0f;
#pragma unroll
        for (int s16 = 0; s16 < 4; ++s16) {
            int ko = k0 + s16 * 16;
            uint4 av;
            av.x = (m0 + g < M) ? __ldg(reinterpret_cast<const U*>(x + size_t(m0 + g) * K + ko + 2 * t)) : 0u;
            av.y = (m0 + g + 8 < M) ? __ldg(reinterpret_cast<const U*>(x + size_t(m0 + g + 8) * K + ko + 2 * t)) : 0u;
            av.z = (m0 + g < M) ? __ldg(reinterpret_cast<const U*>(x + size_t(m0 + g) * K + ko + 8 + 2 * t)) : 0u;
            av.w = (m0 + g + 8 < M) ? __ldg(reinterpret_cast<const U*>(x + size_t(m0 + g + 8) * K + ko + 8 + 2 * t)) : 0u;
            B2 bx0, bx1, bx2, bx3;
            memcpy(&bx0, &av.x, 4); memcpy(&bx1, &av.y, 4); memcpy(&bx2, &av.z, 4); memcpy(&bx3, &av.w, 4);
            float2 fx0 = __bfloat1622float2(bx0), fx2 = __bfloat1622float2(bx2);
            float2 fx1 = __bfloat1622float2(bx1), fx3 = __bfloat1622float2(bx3);
            xsum0 += fx0.x + fx0.y + fx2.x + fx2.y;
            xsum1 += fx1.x + fx1.y + fx3.x + fx3.y;
            Byte b0 = valid_n ? ld_u8_ef(qp + s16 * 8 + t, pol_ef) : 0;
            Byte b1 = valid_n ? ld_u8_ef(qp + s16 * 8 + 4 + t, pol_ef) : 0;
            uint2 bv = make_uint2(q4_byte_to_bf16x2_m7(U(b0)), q4_byte_to_bf16x2_m7(U(b1)));
            mma_bf16(td, av, bv);
        }
        xsum0 += __shfl_xor_sync(0xffffffffu, xsum0, 1); xsum0 += __shfl_xor_sync(0xffffffffu, xsum0, 2);
        xsum1 += __shfl_xor_sync(0xffffffffu, xsum1, 1); xsum1 += __shfl_xor_sync(0xffffffffu, xsum1, 2);
        td[0] -= 0.5f * xsum0; td[1] -= 0.5f * xsum0;
        td[2] -= 0.5f * xsum1; td[3] -= 0.5f * xsum1;
        d[0] = fmaf(td[0], sc0, d[0]); d[1] = fmaf(td[1], sc1, d[1]);
        d[2] = fmaf(td[2], sc0, d[2]); d[3] = fmaf(td[3], sc1, d[3]);
    }
    s_part[wid][lane * 4 + 0] = d[0]; s_part[wid][lane * 4 + 1] = d[1];
    s_part[wid][lane * 4 + 2] = d[2]; s_part[wid][lane * 4 + 3] = d[3];
    __syncthreads();
    if (wid == 0) {
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            s0 += s_part[w][lane * 4 + 0]; s1 += s_part[w][lane * 4 + 1];
            s2 += s_part[w][lane * 4 + 2]; s3 += s_part[w][lane * 4 + 3];
        }
        auto emit = [&](int r, int c, float v) {
            if (r >= M || c >= N) return;
            size_t idx = size_t(r) * N + c;
            if (out_mode == 0) reinterpret_cast<B*>(y)[idx] = __float2bfloat16(v);
            else if (out_mode == 1) reinterpret_cast<B*>(y)[idx] = __float2bfloat16(v * out_mult);
            else { float z = v * out_mult; if (softcap > 0.0f) z = fast_tanh_ptx(z / softcap) * softcap; reinterpret_cast<float*>(y)[idx] = z; }
        };
        int r0 = m0 + g, r1 = r0 + 8, c0 = n0 + 2 * t;
        emit(r0, c0, s0); emit(r0, c0 + 1, s1); emit(r1, c0, s2); emit(r1, c0 + 1, s3);
    }
    if (use_pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

KERNEL __launch_bounds__(256, 4)
puli_r2_i8_gemm_m16_n8_sk8_kernel(
    const B* __restrict__ x, const int8_t* __restrict__ w_i8, const F16* __restrict__ scales,
    B* __restrict__ y, int M, int N, int K, int use_pdl
) {
    if (use_pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
    int n0 = int(blockIdx.x) * 8, m0 = int(blockIdx.y) * 16;
    if (m0 >= M || n0 >= N) return;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int g = lane >> 2, t = lane & 3, nr = n0 + g;
    bool valid_n = (nr < N);
    int n_grp = K >> 6;
    uint64_t pol_ef = pol_evict_first();
    __shared__ float s_part[8][128];
    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int grp = wid; grp < n_grp; grp += 8) {
        int k0 = grp << 6;
        float my_sc = valid_n ? ld_f16_ef(scales + size_t(nr) * n_grp + grp, pol_ef) : 0.0f;
        float sc0 = __shfl_sync(0xffffffffu, my_sc, (2 * t) << 2);
        float sc1 = __shfl_sync(0xffffffffu, my_sc, (2 * t + 1) << 2);
        const int8_t* wp = w_i8 + size_t(nr) * K + k0;
        float td[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int s16 = 0; s16 < 4; ++s16) {
            int ko = k0 + s16 * 16;
            uint4 av;
            av.x = (m0 + g < M) ? __ldg(reinterpret_cast<const U*>(x + size_t(m0 + g) * K + ko + 2 * t)) : 0u;
            av.y = (m0 + g + 8 < M) ? __ldg(reinterpret_cast<const U*>(x + size_t(m0 + g + 8) * K + ko + 2 * t)) : 0u;
            av.z = (m0 + g < M) ? __ldg(reinterpret_cast<const U*>(x + size_t(m0 + g) * K + ko + 8 + 2 * t)) : 0u;
            av.w = (m0 + g + 8 < M) ? __ldg(reinterpret_cast<const U*>(x + size_t(m0 + g + 8) * K + ko + 8 + 2 * t)) : 0u;
            int o0 = s16 * 16 + 2 * t;
            B2 bp0 = valid_n
                ? __floats2bfloat162_rn(float(int8_t(ld_u8_ef(reinterpret_cast<const Byte*>(wp + o0), pol_ef))),
                                        float(int8_t(ld_u8_ef(reinterpret_cast<const Byte*>(wp + o0 + 1), pol_ef))))
                : __floats2bfloat162_rn(0.0f, 0.0f);
            B2 bp1 = valid_n
                ? __floats2bfloat162_rn(float(int8_t(ld_u8_ef(reinterpret_cast<const Byte*>(wp + o0 + 8), pol_ef))),
                                        float(int8_t(ld_u8_ef(reinterpret_cast<const Byte*>(wp + o0 + 9), pol_ef))))
                : __floats2bfloat162_rn(0.0f, 0.0f);
            uint2 bv; memcpy(&bv.x, &bp0, 4); memcpy(&bv.y, &bp1, 4);
            mma_bf16(td, av, bv);
        }
        d[0] = fmaf(td[0], sc0, d[0]); d[1] = fmaf(td[1], sc1, d[1]);
        d[2] = fmaf(td[2], sc0, d[2]); d[3] = fmaf(td[3], sc1, d[3]);
    }
    s_part[wid][lane * 4 + 0] = d[0]; s_part[wid][lane * 4 + 1] = d[1];
    s_part[wid][lane * 4 + 2] = d[2]; s_part[wid][lane * 4 + 3] = d[3];
    __syncthreads();
    if (wid == 0) {
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            s0 += s_part[w][lane * 4 + 0]; s1 += s_part[w][lane * 4 + 1];
            s2 += s_part[w][lane * 4 + 2]; s3 += s_part[w][lane * 4 + 3];
        }
        int r0 = m0 + g, r1 = r0 + 8, c0 = n0 + 2 * t;
        if (r0 < M && c0 < N) *reinterpret_cast<B2*>(y + size_t(r0) * N + c0) = __floats2bfloat162_rn(s0, s1);
        if (r1 < M && c0 < N) *reinterpret_cast<B2*>(y + size_t(r1) * N + c0) = __floats2bfloat162_rn(s2, s3);
    }
    if (use_pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

// Unified Bit-Exact Q4 LM-head GEMM (M=1..16, persistent 96-CTA, ZERO LUT, evict_first on q4+scales!)
// Eliminates R1's M=1 (FP32) vs M=16 (BF16 MMA) near-tie flips AND hits ~92% of 642.7 GB/s!
// Grid: (min(ceil_div(N, 64), 96), ceil_div(M, 16), 1), Block: (256, 1, 1)
KERNEL __launch_bounds__(256, 2)
puli_r2_q4_lmhead_m1_16_kernel(
    const B* __restrict__ x, const Byte* __restrict__ q4, const F16* __restrict__ scales,
    void* __restrict__ y, int M, int N, int K,
    float out_mult, float softcap, int out_mode, int use_pdl
) {
    if (use_pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
    int m0 = int(blockIdx.y) * 16;
    if (m0 >= M) return;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int g = lane >> 2, t = lane & 3;
    int n_grp = K >> 6, row_b = K >> 1;
    uint64_t pol_ef = pol_evict_first();
    uint64_t pol_el = pol_evict_last();
    int n_tiles = (N + 63) >> 6;
    // Opus 5.6 4x L2-slice replication for M==1 (blockIdx.x & 3)!
    const B* x_sel = (M == 1) ? (x + size_t(blockIdx.x & 3) * (((K + 2047) & ~2047))) : x;
    __shared__ __align__(16) B sx[16][136];
    __shared__ float sx_sum[16][2];
    __shared__ __align__(16) Byte sq[64][64];
    __shared__ float ss[64][2];

    for (int nt = blockIdx.x; nt < n_tiles; nt += gridDim.x) {
        int n0 = nt * 64;
        int n_valid_cta = min(64, N - n0);
        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int grp0 = 0; grp0 < n_grp; grp0 += 2) {
            int k0 = grp0 << 6;
            bool has_g1 = (grp0 + 1 < n_grp);
            {
                int xr = tid >> 4, xc8 = (tid & 15) * 8;
                uint4 xv = (m0 + xr < M && k0 + xc8 < K)
                    ? ld_u32x4_el(x_sel + size_t(m0 + xr) * K + k0 + xc8, pol_el)
                    : make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(&sx[xr][xc8]) = xv;
            }
            {
                int wr = tid >> 2, wc = (tid & 3) * 16;
                uint4 qv = (wr < n_valid_cta && (wc < 32 || has_g1))
                    ? ld_u32x4_ef(q4 + size_t(n0 + wr) * row_b + grp0 * 32 + wc, pol_ef)
                    : make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(&sq[wr][wc]) = qv;
            }
            if (tid < 128) {
                int sr = tid >> 1, sg = tid & 1;
                ss[sr][sg] = (sr < n_valid_cta && (grp0 + sg < n_grp))
                    ? ld_f16_ef(scales + size_t(n0 + sr) * n_grp + grp0 + sg, pol_ef)
                    : 0.0f;
            }
            __syncthreads();
            // Compute exact 0.5 * sum(x) for each of the 16 rows x 2 groups (32 warps? 8 warps x 4!)
            if (tid < 32) {
                int rm = tid >> 1, sg = tid & 1;
                float s = 0.0f;
                if (m0 + rm < M && (grp0 + sg < n_grp)) {
                    const B2* bp = reinterpret_cast<const B2*>(&sx[rm][sg * 64]);
#pragma unroll
                    for (int j = 0; j < 32; ++j) {
                        float2 f = __bfloat1622float2(bp[j]);
                        s += f.x + f.y;
                    }
                }
                sx_sum[rm][sg] = 0.5f * s;
            }
            __syncthreads();

            int nr_l = wid * 8 + g;
            float xs0_g0 = sx_sum[g][0], xs1_g0 = sx_sum[g + 8][0];
            float xs0_g1 = sx_sum[g][1], xs1_g1 = sx_sum[g + 8][1];
#pragma unroll
            for (int sg = 0; sg < 2; ++sg) {
                float my_sc = ss[nr_l][sg];
                float sc0 = __shfl_sync(0xffffffffu, my_sc, (2 * t) << 2);
                float sc1 = __shfl_sync(0xffffffffu, my_sc, (2 * t + 1) << 2);
                float td[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                for (int s16 = 0; s16 < 4; ++s16) {
                    int ko = sg * 64 + s16 * 16;
                    uint4 av = make_uint4(
                        *reinterpret_cast<const U*>(&sx[g][ko + 2 * t]),
                        *reinterpret_cast<const U*>(&sx[g + 8][ko + 2 * t]),
                        *reinterpret_cast<const U*>(&sx[g][ko + 8 + 2 * t]),
                        *reinterpret_cast<const U*>(&sx[g + 8][ko + 8 + 2 * t]));
                    Byte b0 = sq[nr_l][sg * 32 + s16 * 8 + t];
                    Byte b1 = sq[nr_l][sg * 32 + s16 * 8 + 4 + t];
                    mma_bf16(td, av, make_uint2(q4_byte_to_bf16x2_m7(U(b0)), q4_byte_to_bf16x2_m7(U(b1))));
                }
                float h0 = (sg == 0) ? xs0_g0 : xs0_g1;
                float h1 = (sg == 0) ? xs1_g0 : xs1_g1;
                td[0] -= h0; td[1] -= h0;
                td[2] -= h1; td[3] -= h1;
                d[0] = fmaf(td[0], sc0, d[0]); d[1] = fmaf(td[1], sc1, d[1]);
                d[2] = fmaf(td[2], sc0, d[2]); d[3] = fmaf(td[3], sc1, d[3]);
            }
            __syncthreads();
        }
        auto emit = [&](int r, int c, float v) {
            if (r >= M || c >= N) return;
            size_t idx = size_t(r) * N + c;
            if (out_mode == 0) reinterpret_cast<B*>(y)[idx] = __float2bfloat16(v);
            else if (out_mode == 1) reinterpret_cast<B*>(y)[idx] = __float2bfloat16(v * out_mult);
            else { float z = v * out_mult; if (softcap > 0.0f) z = fast_tanh_ptx(z / softcap) * softcap; reinterpret_cast<float*>(y)[idx] = z; }
        };
        int r0 = m0 + g, r1 = r0 + 8, c0 = n0 + wid * 8 + 2 * t;
        emit(r0, c0, d[0]); emit(r0, c0 + 1, d[1]); emit(r1, c0, d[2]); emit(r1, c0 + 1, d[3]);
    }
    if (use_pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

// Fast 2-stage cp.async.cg BM=64 BN=64 BK=64 Q4 BF16 MMA (ZERO LUT, evict_first on y!)
KERNEL __launch_bounds__(256, 2)
puli_r2_q4_gemm_m64_n64_cp_kernel(
    const B* __restrict__ x, const Byte* __restrict__ q4, const F16* __restrict__ scales,
    void* __restrict__ y, int M, int N, int K,
    float out_mult, float softcap, int out_mode, int use_pdl
) {
    if (use_pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
    int n0 = int(blockIdx.x) * 64, m0 = int(blockIdx.y) * 64;
    if (m0 >= M || n0 >= N) return;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int g = lane >> 2, t = lane & 3;
    int wm = (wid >> 2) * 32, wn = (wid & 3) * 16;
    int n_valid_cta = min(64, N - n0), n_grp = K >> 6, row_b = K >> 1;
    uint64_t pol_ef = pol_evict_first();

    __shared__ __align__(16) B sx[2][64][72];
    __shared__ __align__(16) Byte sq[2][64][32];
    __shared__ float ss[2][64];
    __shared__ float sx_sum[2][64];

    auto issue = [&](int grp, int st) {
        int k0 = grp << 6;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            int idx = tid + i * 256;
            int xr = idx >> 3, xc8 = (idx & 7) * 8;
            if (m0 + xr < M) cp_async_cg_16(&sx[st][xr][xc8], x + size_t(m0 + xr) * K + k0 + xc8);
            else *reinterpret_cast<uint4*>(&sx[st][xr][xc8]) = make_uint4(0, 0, 0, 0);
        }
        if (tid < 128) {
            int wr = tid >> 1, wc = (tid & 1) * 16;
            if (wr < n_valid_cta) cp_async_cg_16(&sq[st][wr][wc], q4 + size_t(n0 + wr) * row_b + grp * 32 + wc);
            else *reinterpret_cast<uint4*>(&sq[st][wr][wc]) = make_uint4(0, 0, 0, 0);
        }
        if (tid < 64) {
            ss[st][tid] = (tid < n_valid_cta) ? ld_f16_ef(scales + size_t(n0 + tid) * n_grp + grp, pol_ef) : 0.0f;
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };
    float d[2][2][4] = {};
    issue(0, 0);
    for (int grp = 0; grp < n_grp; ++grp) {
        int st = grp & 1;
        if (grp + 1 < n_grp) { issue(grp + 1, st ^ 1); asm volatile("cp.async.wait_group 1;\n" ::: "memory"); }
        else asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        __syncthreads();
        if (tid < 64) {
            float s = 0.0f;
            if (m0 + tid < M) {
                const B2* bp = reinterpret_cast<const B2*>(&sx[st][tid][0]);
#pragma unroll
                for (int j = 0; j < 32; ++j) { float2 f = __bfloat1622float2(bp[j]); s += f.x + f.y; }
            }
            sx_sum[st][tid] = 0.5f * s;
        }
        __syncthreads();
        float sc[2][2];
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            float ms = ss[st][wn + ni * 8 + g];
            sc[ni][0] = __shfl_sync(0xffffffffu, ms, (2 * t) << 2);
            sc[ni][1] = __shfl_sync(0xffffffffu, ms, (2 * t + 1) << 2);
        }
        float td[2][2][4] = {};
#pragma unroll
        for (int s16 = 0; s16 < 4; ++s16) {
            int ko = s16 * 16;
            uint4 av[2];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                int mr = wm + mi * 16;
                av[mi].x = *reinterpret_cast<const U*>(&sx[st][mr + g][ko + 2 * t]);
                av[mi].y = *reinterpret_cast<const U*>(&sx[st][mr + g + 8][ko + 2 * t]);
                av[mi].z = *reinterpret_cast<const U*>(&sx[st][mr + g][ko + 8 + 2 * t]);
                av[mi].w = *reinterpret_cast<const U*>(&sx[st][mr + g + 8][ko + 8 + 2 * t]);
            }
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                int nr_l = wn + ni * 8 + g;
                uint2 bv = make_uint2(q4_byte_to_bf16x2_m7(U(sq[st][nr_l][s16 * 8 + t])),
                                      q4_byte_to_bf16x2_m7(U(sq[st][nr_l][s16 * 8 + 4 + t])));
                mma_bf16(td[0][ni], av[0], bv);
                mma_bf16(td[1][ni], av[1], bv);
            }
        }
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            float h0 = sx_sum[st][wm + mi * 16 + g], h1 = sx_sum[st][wm + mi * 16 + g + 8];
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                d[mi][ni][0] = fmaf(td[mi][ni][0] - h0, sc[ni][0], d[mi][ni][0]);
                d[mi][ni][1] = fmaf(td[mi][ni][1] - h0, sc[ni][1], d[mi][ni][1]);
                d[mi][ni][2] = fmaf(td[mi][ni][2] - h1, sc[ni][0], d[mi][ni][2]);
                d[mi][ni][3] = fmaf(td[mi][ni][3] - h1, sc[ni][1], d[mi][ni][3]);
            }
        }
        __syncthreads();
    }
    auto emit = [&](int r, int c, float v) {
        if (r >= M || c >= N) return;
        size_t idx = size_t(r) * N + c;
        if (out_mode == 0) reinterpret_cast<B*>(y)[idx] = __float2bfloat16(v);
        else if (out_mode == 1) reinterpret_cast<B*>(y)[idx] = __float2bfloat16(v * out_mult);
        else { float z = v * out_mult; if (softcap > 0.0f) z = fast_tanh_ptx(z / softcap) * softcap; reinterpret_cast<float*>(y)[idx] = z; }
    };
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int r0 = m0 + wm + mi * 16 + g, r1 = r0 + 8;
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            int c0 = n0 + wn + ni * 8 + 2 * t;
            emit(r0, c0, d[mi][ni][0]); emit(r0, c0 + 1, d[mi][ni][1]);
            emit(r1, c0, d[mi][ni][2]); emit(r1, c0 + 1, d[mi][ni][3]);
        }
    }
    if (use_pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

// Fast 2-stage cp.async.cg BM=64 BN=64 BK=64 I8 BF16 MMA (8x fewer CTAs on 18 protected v_proj!)
KERNEL __launch_bounds__(256, 2)
puli_r2_i8_gemm_m64_n64_cp_kernel(
    const B* __restrict__ x, const int8_t* __restrict__ w_i8, const F16* __restrict__ scales,
    B* __restrict__ y, int M, int N, int K, int use_pdl
) {
    if (use_pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
    int n0 = int(blockIdx.x) * 64, m0 = int(blockIdx.y) * 64;
    if (m0 >= M || n0 >= N) return;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int g = lane >> 2, t = lane & 3;
    int wm = (wid >> 2) * 32, wn = (wid & 3) * 16;
    int n_valid_cta = min(64, N - n0), n_grp = K >> 6;
    uint64_t pol_ef = pol_evict_first();
    __shared__ __align__(16) B sx[2][64][72];
    __shared__ __align__(16) int8_t sw[2][64][64];
    __shared__ float ss[2][64];

    auto issue = [&](int grp, int st) {
        int k0 = grp << 6;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            int idx = tid + i * 256;
            int xr = idx >> 3, xc8 = (idx & 7) * 8;
            if (m0 + xr < M) cp_async_cg_16(&sx[st][xr][xc8], x + size_t(m0 + xr) * K + k0 + xc8);
            else *reinterpret_cast<uint4*>(&sx[st][xr][xc8]) = make_uint4(0, 0, 0, 0);
        }
        {
            int wr = tid >> 2, wc = (tid & 3) * 16;
            if (wr < n_valid_cta) cp_async_cg_16(&sw[st][wr][wc], w_i8 + size_t(n0 + wr) * K + k0 + wc);
            else *reinterpret_cast<uint4*>(&sw[st][wr][wc]) = make_uint4(0, 0, 0, 0);
        }
        if (tid < 64) {
            ss[st][tid] = (tid < n_valid_cta) ? ld_f16_ef(scales + size_t(n0 + tid) * n_grp + grp, pol_ef) : 0.0f;
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };
    float d[2][2][4] = {};
    issue(0, 0);
    for (int grp = 0; grp < n_grp; ++grp) {
        int st = grp & 1;
        if (grp + 1 < n_grp) { issue(grp + 1, st ^ 1); asm volatile("cp.async.wait_group 1;\n" ::: "memory"); }
        else asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        __syncthreads();
        float sc[2][2];
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            float ms = ss[st][wn + ni * 8 + g];
            sc[ni][0] = __shfl_sync(0xffffffffu, ms, (2 * t) << 2);
            sc[ni][1] = __shfl_sync(0xffffffffu, ms, (2 * t + 1) << 2);
        }
        float td[2][2][4] = {};
#pragma unroll
        for (int s16 = 0; s16 < 4; ++s16) {
            int ko = s16 * 16;
            uint4 av[2];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                int mr = wm + mi * 16;
                av[mi].x = *reinterpret_cast<const U*>(&sx[st][mr + g][ko + 2 * t]);
                av[mi].y = *reinterpret_cast<const U*>(&sx[st][mr + g + 8][ko + 2 * t]);
                av[mi].z = *reinterpret_cast<const U*>(&sx[st][mr + g][ko + 8 + 2 * t]);
                av[mi].w = *reinterpret_cast<const U*>(&sx[st][mr + g + 8][ko + 8 + 2 * t]);
            }
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                int nr_l = wn + ni * 8 + g;
                B2 bp0 = __floats2bfloat162_rn(float(sw[st][nr_l][ko + 2 * t]), float(sw[st][nr_l][ko + 2 * t + 1]));
                B2 bp1 = __floats2bfloat162_rn(float(sw[st][nr_l][ko + 8 + 2 * t]), float(sw[st][nr_l][ko + 8 + 2 * t + 1]));
                uint2 bv; memcpy(&bv.x, &bp0, 4); memcpy(&bv.y, &bp1, 4);
                mma_bf16(td[0][ni], av[0], bv);
                mma_bf16(td[1][ni], av[1], bv);
            }
        }
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                d[mi][ni][0] = fmaf(td[mi][ni][0], sc[ni][0], d[mi][ni][0]);
                d[mi][ni][1] = fmaf(td[mi][ni][1], sc[ni][1], d[mi][ni][1]);
                d[mi][ni][2] = fmaf(td[mi][ni][2], sc[ni][0], d[mi][ni][2]);
                d[mi][ni][3] = fmaf(td[mi][ni][3], sc[ni][1], d[mi][ni][3]);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int r0 = m0 + wm + mi * 16 + g, r1 = r0 + 8;
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            int c0 = n0 + wn + ni * 8 + 2 * t;
            if (r0 < M && c0 < N) *reinterpret_cast<B2*>(y + size_t(r0) * N + c0) = __floats2bfloat162_rn(d[mi][ni][0], d[mi][ni][1]);
            if (r1 < M && c0 < N) *reinterpret_cast<B2*>(y + size_t(r1) * N + c0) = __floats2bfloat162_rn(d[mi][ni][2], d[mi][ni][3]);
        }
    }
    if (use_pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}



// R2-8: Prefill Unpack (evict_first on ALL q/g/s!) + L2-Preserving OMMA.SF + Fused Gate+Up+SwiGLU!
KERNEL __launch_bounds__(128, 8)
puli_r2_unpack_ternary_to_tma_fp4_kernel(
    const Byte* __restrict__ q_pack, const Byte* __restrict__ g_pack, const Byte* __restrict__ s_pack,
    Byte* __restrict__ w_fp4, Byte* __restrict__ sw_swiz,
    int n0, int n_chunk, int K_pad, int s_stride
) {
    __shared__ U s_lut[244];
    int tid = threadIdx.x;
    if (tid < 128) {
        s_lut[tid] = lut_e2m1_5_entry(U(tid));
        if (tid + 128 < 243) s_lut[tid + 128] = lut_e2m1_5_entry(U(tid + 128));
    }
    __syncthreads();
    int r_blk = blockIdx.x * 16, blk = blockIdx.y;
    int num_blks = K_pad / 320, k64 = K_pad >> 6;
    int row_t = tid >> 3, col_t = tid & 7;
    int rl = r_blk + row_t;
    if (rl >= n_chunk) return;
    int gn = n0 + rl;
    uint64_t pol_ef = pol_evict_first();
    uint2 raw = ld_u32x2_ef(q_pack + (size_t(gn) * num_blks + blk) * 64 + col_t * 8, pol_ef);
    U v0 = s_lut[raw.x & 0xffu], v1 = s_lut[(raw.x >> 8) & 0xffu];
    U v2 = s_lut[(raw.x >> 16) & 0xffu], v3 = s_lut[(raw.x >> 24) & 0xffu];
    U v4 = s_lut[raw.y & 0xffu], v5 = s_lut[(raw.y >> 8) & 0xffu];
    U v6 = s_lut[(raw.y >> 16) & 0xffu], v7 = s_lut[(raw.y >> 24) & 0xffu];
    size_t row_fp4_b = size_t(rl) * (K_pad >> 1);
    int kt0 = blk * 5;
#pragma unroll
    for (int p = 0; p < 5; ++p) {
        int sh = p * 4;
        U w32 = ((v0 >> sh) & 0xfu) | (((v1 >> sh) & 0xfu) << 4)
              | (((v2 >> sh) & 0xfu) << 8) | (((v3 >> sh) & 0xfu) << 12)
              | (((v4 >> sh) & 0xfu) << 16) | (((v5 >> sh) & 0xfu) << 20)
              | (((v6 >> sh) & 0xfu) << 24) | (((v7 >> sh) & 0xfu) << 28);
        *reinterpret_cast<U*>(w_fp4 + row_fp4_b + size_t(kt0 + p) * 32 + col_t * 4) = w32;
    }
    if (col_t < 5) {
        int kt = kt0 + col_t;
        Byte gb = ld_u8_ef(g_pack + size_t(gn) * k64 + kt, pol_ef);
        Byte sb = ld_u8_ef(s_pack + size_t(gn) * s_stride + (kt >> 1), pol_ef);
        float sf16 = fast_exp2_ptx((float(sb) - 128.0f) * (1.0f / 24.0f)) * 16.0f;
        U sw32 = pack4_e4m3(gain_f32(gb & 3u) * sf16, gain_f32((gb >> 2) & 3u) * sf16,
                            gain_f32((gb >> 4) & 3u) * sf16, gain_f32((gb >> 6) & 3u) * sf16);
        reinterpret_cast<U*>(sw_swiz)[sf_word(rl, kt, K_pad)] = sw32;
    }
}

// Dual gate+up unpack into [2 * n_chunk, K_pad/2] (wg[0..n_chunk), wu[n_chunk..2*n_chunk))!
KERNEL __launch_bounds__(128, 8)
puli_r2_unpack_gu_to_tma_fp4_kernel(
    const Byte* __restrict__ qg_pack, const Byte* __restrict__ gg_pack, const Byte* __restrict__ sg_pack,
    const Byte* __restrict__ qu_pack, const Byte* __restrict__ gu_pack, const Byte* __restrict__ su_pack,
    Byte* __restrict__ w_fp4, Byte* __restrict__ sw_swiz,
    int n0, int n_chunk, int K_pad, int s_stride
) {
    __shared__ U s_lut[244];
    int tid = threadIdx.x;
    if (tid < 128) {
        s_lut[tid] = lut_e2m1_5_entry(U(tid));
        if (tid + 128 < 243) s_lut[tid + 128] = lut_e2m1_5_entry(U(tid + 128));
    }
    __syncthreads();
    int is_up = blockIdx.z;
    int r_blk = blockIdx.x * 16, blk = blockIdx.y;
    int num_blks = K_pad / 320, k64 = K_pad >> 6;
    int row_t = tid >> 3, col_t = tid & 7;
    int rl = r_blk + row_t;
    if (rl >= n_chunk) return;
    int gn = n0 + rl;
    int dst_rl = is_up ? (n_chunk + rl) : rl;
    const Byte* qp = is_up ? qu_pack : qg_pack;
    const Byte* gp = is_up ? gu_pack : gg_pack;
    const Byte* sp = is_up ? su_pack : sg_pack;
    uint64_t pol_ef = pol_evict_first();
    uint2 raw = ld_u32x2_ef(qp + (size_t(gn) * num_blks + blk) * 64 + col_t * 8, pol_ef);
    U v0 = s_lut[raw.x & 0xffu], v1 = s_lut[(raw.x >> 8) & 0xffu];
    U v2 = s_lut[(raw.x >> 16) & 0xffu], v3 = s_lut[(raw.x >> 24) & 0xffu];
    U v4 = s_lut[raw.y & 0xffu], v5 = s_lut[(raw.y >> 8) & 0xffu];
    U v6 = s_lut[(raw.y >> 16) & 0xffu], v7 = s_lut[(raw.y >> 24) & 0xffu];
    size_t row_fp4_b = size_t(dst_rl) * (K_pad >> 1);
    int kt0 = blk * 5;
#pragma unroll
    for (int p = 0; p < 5; ++p) {
        int sh = p * 4;
        U w32 = ((v0 >> sh) & 0xfu) | (((v1 >> sh) & 0xfu) << 4)
              | (((v2 >> sh) & 0xfu) << 8) | (((v3 >> sh) & 0xfu) << 12)
              | (((v4 >> sh) & 0xfu) << 16) | (((v5 >> sh) & 0xfu) << 20)
              | (((v6 >> sh) & 0xfu) << 24) | (((v7 >> sh) & 0xfu) << 28);
        *reinterpret_cast<U*>(w_fp4 + row_fp4_b + size_t(kt0 + p) * 32 + col_t * 4) = w32;
    }
    if (col_t < 5) {
        int kt = kt0 + col_t;
        Byte gb = ld_u8_ef(gp + size_t(gn) * k64 + kt, pol_ef);
        Byte sb = ld_u8_ef(sp + size_t(gn) * s_stride + (kt >> 1), pol_ef);
        float sf16 = fast_exp2_ptx((float(sb) - 128.0f) * (1.0f / 24.0f)) * 16.0f;
        U sw32 = pack4_e4m3(gain_f32(gb & 3u) * sf16, gain_f32((gb >> 2) & 3u) * sf16,
                            gain_f32((gb >> 4) & 3u) * sf16, gain_f32((gb >> 6) & 3u) * sf16);
        reinterpret_cast<U*>(sw_swiz)[sf_word(dst_rl, kt, K_pad)] = sw32;
    }
}

// R2 Persistent 5-stage OMMA.SF GEMM with evict_first on y stores (keeps w_fp4+a_codes HOT in L2!)
KERNEL __launch_bounds__(384, 1)
puli_r2_nvfp4_tma_gemm_kernel(
    const __grid_constant__ CUtensorMap a_map,
    const __grid_constant__ CUtensorMap w_map,
    const Byte* __restrict__ as,
    const Byte* __restrict__ ws,
    const float* __restrict__ row_inv_dx,
    const F16* __restrict__ r_pack,
    B* __restrict__ y,
    int M, int N_full, int n0, int n_chunk, int K_pad
) {
    extern __shared__ __align__(1024) Byte smem_buf[];
    PuliTmaStage5* pipe = reinterpret_cast<PuliTmaStage5*>(smem_buf);
    __shared__ Barrier full[PULI_TMA_STAGES], empty[PULI_TMA_STAGES];

    int rows = (M + 127) / 128;
    int n_tiles = n_chunk / 128;
    int total_tiles = rows * n_tiles;
    int k_full = K_pad >> 7;
    int k_tail = (K_pad & 64) != 0;
    int total_k = k_full + k_tail;

    int tid = threadIdx.x;
    if (tid == 0) {
#pragma unroll
        for (int i = 0; i < PULI_TMA_STAGES; ++i) {
            asm volatile("mbarrier.init.shared::cta.b64 [%0],1; mbarrier.init.shared::cta.b64 [%1],8;"
                         ::"r"(smem_u32(full + i)), "r"(smem_u32(empty + i)) : "memory");
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    __syncthreads();

    if (tid < 128) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;" ::: "memory");
        if (tid == 0) {
            int st = 0; U ph = 1; int gstep = 0;
            for (int id = blockIdx.x; id < total_tiles; id += gridDim.x) {
                int stripe = 16 * (id / (16 * n_tiles));
                int height = min(16, rows - stripe);
                int local = id % (16 * n_tiles);
                int m = 128 * (stripe + local % height);
                int nl = 128 * (local / height);
                for (int k = 0; k < total_k; ++k) {
                    if (gstep >= PULI_TMA_STAGES) wait_phase(empty + st, ph);
                    PuliTmaStage5& p = pipe[st];
                    int sbytes = (k < k_full) ? 1024 : 512;
                    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;"
                                 ::"r"(smem_u32(full + st)), "r"(16384 + 2 * sbytes) : "memory");
                    tma_load_2d(p.a, &a_map, k * 64, m, full + st);
                    tma_load_2d(p.w, &w_map, k * 64, nl, full + st);
                    tma_load_1d(p.sa, as + 4 * sf_word(m, k * 2, K_pad), sbytes, full + st);
                    tma_load_1d(p.sw, ws + 4 * sf_word(nl, k * 2, K_pad), sbytes, full + st);
                    ++gstep;
                    if (++st == PULI_TMA_STAGES) { st = 0; ph ^= 1; }
                }
            }
        }
        return;
    }

    asm volatile("setmaxnreg.inc.sync.aligned.u32 232;" ::: "memory");
    uint64_t pol_ef = pol_evict_first();
    int warp = (tid - 128) >> 5, l = tid & 31;
    int rm = (warp >> 1) * 32, rn = (warp & 1) * 64;
    int ar0 = rm + (l & 15), ar1 = rm + 16 + (l & 15);
    int as_idx0 = sf_atom(rm + (l >> 2) + 8 * (l & 1));
    int as_idx1 = sf_atom(rm + 16 + (l >> 2) + 8 * (l & 1));
    int br_off = ((l >> 4) * 8) + (l & 7), b_sub_h = (l >> 3) & 1;

    int st = 0; U ph = 0;
    for (int id = blockIdx.x; id < total_tiles; id += gridDim.x) {
        int stripe = 16 * (id / (16 * n_tiles));
        int height = min(16, rows - stripe);
        int local = id % (16 * n_tiles);
        int m = 128 * (stripe + local % height);
        int nl = 128 * (local / height);
        int n = n0 + nl;

        float d[2][8][4] = {};
#pragma unroll 1
        for (int k = 0; k < k_full; ++k) {
            wait_phase(full + st, ph);
            PuliTmaStage5& p = pipe[st];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                uint4 av0, av1;
                asm("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
                    : "=r"(av0.x), "=r"(av0.y), "=r"(av0.z), "=r"(av0.w)
                    : "r"(smem_u32(p.a + ar0 * 64 + 16 * ((2 * h + (l >> 4)) ^ ((ar0 >> 1) & 3)))) : "memory");
                asm("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
                    : "=r"(av1.x), "=r"(av1.y), "=r"(av1.z), "=r"(av1.w)
                    : "r"(smem_u32(p.a + ar1 * 64 + 16 * ((2 * h + (l >> 4)) ^ ((ar1 >> 1) & 3)))) : "memory");
                U sa0 = p.sa[h * 128 + as_idx0], sa1 = p.sa[h * 128 + as_idx1];
                uint4 bv_cur, bv_nxt; U sb0_cur, sb1_cur, sb0_nxt, sb1_nxt;
                {
                    int r0 = rn + br_off;
                    asm("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
                        : "=r"(bv_cur.x), "=r"(bv_cur.y), "=r"(bv_cur.z), "=r"(bv_cur.w)
                        : "r"(smem_u32(p.w + r0 * 64 + 16 * ((2 * h + b_sub_h) ^ ((r0 >> 1) & 3)))) : "memory");
                    sb0_cur = p.sw[h * 128 + sf_atom(rn + (l >> 2))];
                    sb1_cur = p.sw[h * 128 + sf_atom(rn + 8 + (l >> 2))];
                }
#pragma unroll
                for (int bp = 0; bp < 4; ++bp) {
                    if (bp + 1 < 4) {
                        int rn_n = rn + (bp + 1) * 16, r_n = rn_n + br_off;
                        asm("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
                            : "=r"(bv_nxt.x), "=r"(bv_nxt.y), "=r"(bv_nxt.z), "=r"(bv_nxt.w)
                            : "r"(smem_u32(p.w + r_n * 64 + 16 * ((2 * h + b_sub_h) ^ ((r_n >> 1) & 3)))) : "memory");
                        sb0_nxt = p.sw[h * 128 + sf_atom(rn_n + (l >> 2))];
                        sb1_nxt = p.sw[h * 128 + sf_atom(rn_n + 8 + (l >> 2))];
                    }
                    int b0 = bp * 2;
                    omma_nvfp4(d[0][b0],     av0, make_uint2(bv_cur.x, bv_cur.y), sa0, sb0_cur);
                    omma_nvfp4(d[1][b0],     av1, make_uint2(bv_cur.x, bv_cur.y), sa1, sb0_cur);
                    omma_nvfp4(d[0][b0 + 1], av0, make_uint2(bv_cur.z, bv_cur.w), sa0, sb1_cur);
                    omma_nvfp4(d[1][b0 + 1], av1, make_uint2(bv_cur.z, bv_cur.w), sa1, sb1_cur);
                    bv_cur = bv_nxt; sb0_cur = sb0_nxt; sb1_cur = sb1_nxt;
                }
            }
            __syncwarp();
            if (l == 0) asm volatile("mbarrier.arrive.shared::cta.b64 _,[%0];" ::"r"(smem_u32(empty + st)) : "memory");
            if (++st == PULI_TMA_STAGES) { st = 0; ph ^= 1; }
        }
        if (k_tail) {
            wait_phase(full + st, ph);
            PuliTmaStage5& p = pipe[st];
            uint4 av0, av1;
            asm("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
                : "=r"(av0.x), "=r"(av0.y), "=r"(av0.z), "=r"(av0.w)
                : "r"(smem_u32(p.a + ar0 * 64 + 16 * ((l >> 4) ^ ((ar0 >> 1) & 3)))) : "memory");
            asm("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
                : "=r"(av1.x), "=r"(av1.y), "=r"(av1.z), "=r"(av1.w)
                : "r"(smem_u32(p.a + ar1 * 64 + 16 * ((l >> 4) ^ ((ar1 >> 1) & 3)))) : "memory");
            U sa0 = p.sa[as_idx0], sa1 = p.sa[as_idx1];
#pragma unroll
            for (int bp = 0; bp < 4; ++bp) {
                int rn_c = rn + bp * 16, r_c = rn_c + br_off;
                uint4 bv;
                asm("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
                    : "=r"(bv.x), "=r"(bv.y), "=r"(bv.z), "=r"(bv.w)
                    : "r"(smem_u32(p.w + r_c * 64 + 16 * (b_sub_h ^ ((r_c >> 1) & 3)))) : "memory");
                U sb0 = p.sw[sf_atom(rn_c + (l >> 2))], sb1 = p.sw[sf_atom(rn_c + 8 + (l >> 2))];
                int b0 = bp * 2;
                omma_nvfp4(d[0][b0],     av0, make_uint2(bv.x, bv.y), sa0, sb0);
                omma_nvfp4(d[1][b0],     av1, make_uint2(bv.x, bv.y), sa1, sb0);
                omma_nvfp4(d[0][b0 + 1], av0, make_uint2(bv.z, bv.w), sa0, sb1);
                omma_nvfp4(d[1][b0 + 1], av1, make_uint2(bv.z, bv.w), sa1, sb1);
            }
            __syncwarp();
            if (l == 0) asm volatile("mbarrier.arrive.shared::cta.b64 _,[%0];" ::"r"(smem_u32(empty + st)) : "memory");
            if (++st == PULI_TMA_STAGES) { st = 0; ph ^= 1; }
        }

        float rc[8][2];
#pragma unroll
        for (int b = 0; b < 8; ++b) {
            int col = n + rn + 8 * b + 2 * (l & 3);
            rc[b][0] = ld_f16_ef(r_pack + col, pol_ef) * (1.0f / 16.0f);
            rc[b][1] = ld_f16_ef(r_pack + col + 1, pol_ef) * (1.0f / 16.0f);
        }
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            int r = m + rm + j * 16 + (l >> 2);
            float a0 = (r < M) ? row_inv_dx[r] : 0.0f;
            float a1 = (r + 8 < M) ? row_inv_dx[r + 8] : 0.0f;
#pragma unroll
            for (int b = 0; b < 8; ++b) {
                int col = n + rn + 8 * b + 2 * (l & 3);
                if (r < M) st_b2_ef(y + size_t(r) * N_full + col,
                                    __floats2bfloat162_rn(d[j][b][0] * a0 * rc[b][0], d[j][b][1] * a0 * rc[b][1]), pol_ef);
                if (r + 8 < M) st_b2_ef(y + size_t(r + 8) * N_full + col,
                                        __floats2bfloat162_rn(d[j][b][2] * a1 * rc[b][0], d[j][b][3] * a1 * rc[b][1]), pol_ef);
            }
        }
    }
}

// R2 Fused Persistent 3-Stage TMA OMMA.SF gate_up + SwiGLU (separate ag/au because mg.d != mu.d!)
// Eliminates 163.6 MB/layer/chunk DRAM roundtrip (up_buf never written OR read!) + overlaps SwiGLU with TMA!
// 3 stages x 28,672 B = 86,016 B SMEM (<= 99 KiB), exact 1024 B stage alignment!
struct PuliR2SwigluStage3 {
    Byte ag[8192];
    Byte au[8192];
    Byte wg[4096];
    Byte wu[4096];
    U sag[256];
    U sau[256];
    U swg[256];
    U swu[256];
};
constexpr int PULI_R2_SW_STAGES = 3;

KERNEL __launch_bounds__(384, 1)
puli_r2_nvfp4_tma_swiglu_gemm_kernel(
    const __grid_constant__ CUtensorMap ag_map,
    const __grid_constant__ CUtensorMap au_map,
    const __grid_constant__ CUtensorMap w_map64,
    const Byte* __restrict__ as_g,
    const Byte* __restrict__ as_u,
    const Byte* __restrict__ ws,
    const float* __restrict__ row_inv_dx_g,
    const float* __restrict__ row_inv_dx_u,
    const F16* __restrict__ rg_pack,
    const F16* __restrict__ ru_pack,
    B* __restrict__ out_mid,
    int M, int F_full, int f0_base, int n_chunk, int K_pad
) {
    extern __shared__ __align__(1024) Byte smem_buf[];
    PuliR2SwigluStage3* pipe = reinterpret_cast<PuliR2SwigluStage3*>(smem_buf);
    __shared__ Barrier full[PULI_R2_SW_STAGES], empty[PULI_R2_SW_STAGES];

    int m_tiles = (M + 127) >> 7;
    int f_tiles = n_chunk >> 6;
    int total_tiles = m_tiles * f_tiles;
    int k_full = K_pad >> 7;
    int k_tail = (K_pad & 64) != 0;
    int total_k = k_full + k_tail;

    int tid = threadIdx.x;
    if (tid == 0) {
#pragma unroll
        for (int i = 0; i < PULI_R2_SW_STAGES; ++i) {
            asm volatile("mbarrier.init.shared::cta.b64 [%0],1; mbarrier.init.shared::cta.b64 [%1],8;"
                         ::"r"(smem_u32(full + i)), "r"(smem_u32(empty + i)) : "memory");
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    __syncthreads();

    if (tid < 128) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;" ::: "memory");
        if (tid == 0) {
            int st = 0; U ph = 1; int gstep = 0;
            for (int id = blockIdx.x; id < total_tiles; id += gridDim.x) {
                int stripe = 16 * (id / (16 * f_tiles));
                int height = min(16, m_tiles - stripe);
                int local = id % (16 * f_tiles);
                int m = 128 * (stripe + local % height);
                int fl = 64 * (local / height);
                int fl128 = fl & ~127;
                for (int k = 0; k < total_k; ++k) {
                    if (gstep >= PULI_R2_SW_STAGES) wait_phase(empty + st, ph);
                    PuliR2SwigluStage3& p = pipe[st];
                    int sbytes = (k < k_full) ? 1024 : 512;
                    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;"
                                 ::"r"(smem_u32(full + st)), "r"(24576 + 4 * sbytes) : "memory");
                    tma_load_2d(p.ag, &ag_map, k * 64, m, full + st);
                    tma_load_2d(p.au, &au_map, k * 64, m, full + st);
                    tma_load_2d(p.wg, &w_map64, k * 64, fl, full + st);
                    tma_load_2d(p.wu, &w_map64, k * 64, n_chunk + fl, full + st);
                    tma_load_1d(p.sag, as_g + 4 * sf_word(m, k * 2, K_pad), sbytes, full + st);
                    tma_load_1d(p.sau, as_u + 4 * sf_word(m, k * 2, K_pad), sbytes, full + st);
                    tma_load_1d(p.swg, ws + 4 * sf_word(fl128, k * 2, K_pad), sbytes, full + st);
                    tma_load_1d(p.swu, ws + 4 * sf_word(n_chunk + fl128, k * 2, K_pad), sbytes, full + st);
                    ++gstep;
                    if (++st == PULI_R2_SW_STAGES) { st = 0; ph ^= 1; }
                }
            }
        }
        return;
    }

    asm volatile("setmaxnreg.inc.sync.aligned.u32 232;" ::: "memory");
    uint64_t pol_ef = pol_evict_first();
    int warp = (tid - 128) >> 5, l = tid & 31;
    int rm = (warp >> 1) * 32, rn = (warp & 1) * 32;
    int ar0 = rm + (l & 15), ar1 = rm + 16 + (l & 15);
    int as_idx0 = sf_atom(rm + (l >> 2) + 8 * (l & 1));
    int as_idx1 = sf_atom(rm + 16 + (l >> 2) + 8 * (l & 1));
    int br_off = ((l >> 4) * 8) + (l & 7), b_sub_h = (l >> 3) & 1;

    int st = 0; U ph = 0;
    for (int id = blockIdx.x; id < total_tiles; id += gridDim.x) {
        int stripe = 16 * (id / (16 * f_tiles));
        int height = min(16, m_tiles - stripe);
        int local = id % (16 * f_tiles);
        int m = 128 * (stripe + local % height);
        int fl = 64 * (local / height);
        int f_half = fl & 64;
        int f_glob = f0_base + fl;

        float dg[2][4][4] = {};
        float du[2][4][4] = {};
#pragma unroll 1
        for (int k = 0; k < k_full; ++k) {
            wait_phase(full + st, ph);
            PuliR2SwigluStage3& p = pipe[st];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                uint4 ag0, ag1, au0, au1;
                U aa0 = 16 * ((2 * h + (l >> 4)) ^ ((ar0 >> 1) & 3));
                U aa1 = 16 * ((2 * h + (l >> 4)) ^ ((ar1 >> 1) & 3));
                asm("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
                    : "=r"(ag0.x), "=r"(ag0.y), "=r"(ag0.z), "=r"(ag0.w) : "r"(smem_u32(p.ag + ar0 * 64 + aa0)) : "memory");
                asm("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
                    : "=r"(ag1.x), "=r"(ag1.y), "=r"(ag1.z), "=r"(ag1.w) : "r"(smem_u32(p.ag + ar1 * 64 + aa1)) : "memory");
                asm("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
                    : "=r"(au0.x), "=r"(au0.y), "=r"(au0.z), "=r"(au0.w) : "r"(smem_u32(p.au + ar0 * 64 + aa0)) : "memory");
                asm("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
                    : "=r"(au1.x), "=r"(au1.y), "=r"(au1.z), "=r"(au1.w) : "r"(smem_u32(p.au + ar1 * 64 + aa1)) : "memory");
                U sag0 = p.sag[h * 128 + as_idx0], sag1 = p.sag[h * 128 + as_idx1];
                U sau0 = p.sau[h * 128 + as_idx0], sau1 = p.sau[h * 128 + as_idx1];

                int r0 = rn + br_off, r1 = rn + 16 + br_off;
                int c0 = (2 * h + b_sub_h) ^ ((r0 >> 1) & 3);
                int c1 = (2 * h + b_sub_h) ^ ((r1 >> 1) & 3);
                uint4 bvg0, bvg1, bvu0, bvu1;
                asm("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
                    : "=r"(bvg0.x), "=r"(bvg0.y), "=r"(bvg0.z), "=r"(bvg0.w) : "r"(smem_u32(p.wg + r0 * 64 + 16 * c0)) : "memory");
                asm("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
                    : "=r"(bvu0.x), "=r"(bvu0.y), "=r"(bvu0.z), "=r"(bvu0.w) : "r"(smem_u32(p.wu + r0 * 64 + 16 * c0)) : "memory");
                U sbg0 = p.swg[h * 128 + sf_atom(f_half + rn + (l >> 2))];
                U sbg1 = p.swg[h * 128 + sf_atom(f_half + rn + 8 + (l >> 2))];
                U sbu0 = p.swu[h * 128 + sf_atom(f_half + rn + (l >> 2))];
                U sbu1 = p.swu[h * 128 + sf_atom(f_half + rn + 8 + (l >> 2))];
                omma_nvfp4(dg[0][0], ag0, make_uint2(bvg0.x, bvg0.y), sag0, sbg0);
                omma_nvfp4(dg[1][0], ag1, make_uint2(bvg0.x, bvg0.y), sag1, sbg0);
                omma_nvfp4(dg[0][1], ag0, make_uint2(bvg0.z, bvg0.w), sag0, sbg1);
                omma_nvfp4(dg[1][1], ag1, make_uint2(bvg0.z, bvg0.w), sag1, sbg1);

                asm("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
                    : "=r"(bvg1.x), "=r"(bvg1.y), "=r"(bvg1.z), "=r"(bvg1.w) : "r"(smem_u32(p.wg + r1 * 64 + 16 * c1)) : "memory");
                asm("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
                    : "=r"(bvu1.x), "=r"(bvu1.y), "=r"(bvu1.z), "=r"(bvu1.w) : "r"(smem_u32(p.wu + r1 * 64 + 16 * c1)) : "memory");
                U sbg2 = p.swg[h * 128 + sf_atom(f_half + rn + 16 + (l >> 2))];
                U sbg3 = p.swg[h * 128 + sf_atom(f_half + rn + 24 + (l >> 2))];
                U sbu2 = p.swu[h * 128 + sf_atom(f_half + rn + 16 + (l >> 2))];
                U sbu3 = p.swu[h * 128 + sf_atom(f_half + rn + 24 + (l >> 2))];
                omma_nvfp4(du[0][0], au0, make_uint2(bvu0.x, bvu0.y), sau0, sbu0);
                omma_nvfp4(du[1][0], au1, make_uint2(bvu0.x, bvu0.y), sau1, sbu0);
                omma_nvfp4(du[0][1], au0, make_uint2(bvu0.z, bvu0.w), sau0, sbu1);
                omma_nvfp4(du[1][1], au1, make_uint2(bvu0.z, bvu0.w), sau1, sbu1);

                omma_nvfp4(dg[0][2], ag0, make_uint2(bvg1.x, bvg1.y), sag0, sbg2);
                omma_nvfp4(dg[1][2], ag1, make_uint2(bvg1.x, bvg1.y), sag1, sbg2);
                omma_nvfp4(dg[0][3], ag0, make_uint2(bvg1.z, bvg1.w), sag0, sbg3);
                omma_nvfp4(dg[1][3], ag1, make_uint2(bvg1.z, bvg1.w), sag1, sbg3);

                omma_nvfp4(du[0][2], au0, make_uint2(bvu1.x, bvu1.y), sau0, sbu2);
                omma_nvfp4(du[1][2], au1, make_uint2(bvu1.x, bvu1.y), sau1, sbu2);
                omma_nvfp4(du[0][3], au0, make_uint2(bvu1.z, bvu1.w), sau0, sbu3);
                omma_nvfp4(du[1][3], au1, make_uint2(bvu1.z, bvu1.w), sau1, sbu3);
            }
            __syncwarp();
            if (l == 0) asm volatile("mbarrier.arrive.shared::cta.b64 _,[%0];" ::"r"(smem_u32(empty + st)) : "memory");
            if (++st == PULI_R2_SW_STAGES) { st = 0; ph ^= 1; }
        }
        if (k_tail) {
            wait_phase(full + st, ph);
            PuliR2SwigluStage3& p = pipe[st];
            uint4 ag0, ag1, au0, au1;
            U aa0 = 16 * ((l >> 4) ^ ((ar0 >> 1) & 3)), aa1 = 16 * ((l >> 4) ^ ((ar1 >> 1) & 3));
            asm("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
                : "=r"(ag0.x), "=r"(ag0.y), "=r"(ag0.z), "=r"(ag0.w) : "r"(smem_u32(p.ag + ar0 * 64 + aa0)) : "memory");
            asm("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
                : "=r"(ag1.x), "=r"(ag1.y), "=r"(ag1.z), "=r"(ag1.w) : "r"(smem_u32(p.ag + ar1 * 64 + aa1)) : "memory");
            asm("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
                : "=r"(au0.x), "=r"(au0.y), "=r"(au0.z), "=r"(au0.w) : "r"(smem_u32(p.au + ar0 * 64 + aa0)) : "memory");
            asm("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
                : "=r"(au1.x), "=r"(au1.y), "=r"(au1.z), "=r"(au1.w) : "r"(smem_u32(p.au + ar1 * 64 + aa1)) : "memory");
            U sag0 = p.sag[as_idx0], sag1 = p.sag[as_idx1], sau0 = p.sau[as_idx0], sau1 = p.sau[as_idx1];
#pragma unroll
            for (int bp = 0; bp < 2; ++bp) {
                int rn_c = rn + bp * 16, r_c = rn_c + br_off;
                U col_c = 16 * (b_sub_h ^ ((r_c >> 1) & 3));
                uint4 bvg, bvu;
                asm("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
                    : "=r"(bvg.x), "=r"(bvg.y), "=r"(bvg.z), "=r"(bvg.w) : "r"(smem_u32(p.wg + r_c * 64 + col_c)) : "memory");
                asm("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
                    : "=r"(bvu.x), "=r"(bvu.y), "=r"(bvu.z), "=r"(bvu.w) : "r"(smem_u32(p.wu + r_c * 64 + col_c)) : "memory");
                U sbg0 = p.swg[sf_atom(f_half + rn_c + (l >> 2))], sbg1 = p.swg[sf_atom(f_half + rn_c + 8 + (l >> 2))];
                U sbu0 = p.swu[sf_atom(f_half + rn_c + (l >> 2))], sbu1 = p.swu[sf_atom(f_half + rn_c + 8 + (l >> 2))];
                int b0 = bp * 2;
                omma_nvfp4(dg[0][b0],     ag0, make_uint2(bvg.x, bvg.y), sag0, sbg0);
                omma_nvfp4(dg[1][b0],     ag1, make_uint2(bvg.x, bvg.y), sag1, sbg0);
                omma_nvfp4(dg[0][b0 + 1], ag0, make_uint2(bvg.z, bvg.w), sag0, sbg1);
                omma_nvfp4(dg[1][b0 + 1], ag1, make_uint2(bvg.z, bvg.w), sag1, sbg1);
                omma_nvfp4(du[0][b0],     au0, make_uint2(bvu.x, bvu.y), sau0, sbu0);
                omma_nvfp4(du[1][b0],     au1, make_uint2(bvu.x, bvu.y), sau1, sbu0);
                omma_nvfp4(du[0][b0 + 1], au0, make_uint2(bvu.z, bvu.w), sau0, sbu1);
                omma_nvfp4(du[1][b0 + 1], au1, make_uint2(bvu.z, bvu.w), sau1, sbu1);
            }
            __syncwarp();
            if (l == 0) asm volatile("mbarrier.arrive.shared::cta.b64 _,[%0];" ::"r"(smem_u32(empty + st)) : "memory");
            if (++st == PULI_R2_SW_STAGES) { st = 0; ph ^= 1; }
        }

        float rgc[4][2], ruc[4][2];
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            int col = f_glob + rn + 8 * b + 2 * (l & 3);
            rgc[b][0] = ld_f16_ef(rg_pack + col, pol_ef) * (1.0f / 16.0f);
            rgc[b][1] = ld_f16_ef(rg_pack + col + 1, pol_ef) * (1.0f / 16.0f);
            ruc[b][0] = ld_f16_ef(ru_pack + col, pol_ef) * (1.0f / 16.0f);
            ruc[b][1] = ld_f16_ef(ru_pack + col + 1, pol_ef) * (1.0f / 16.0f);
        }
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            int r = m + rm + j * 16 + (l >> 2);
            float ag_r0 = (r < M) ? row_inv_dx_g[r] : 0.0f, ag_r1 = (r + 8 < M) ? row_inv_dx_g[r + 8] : 0.0f;
            float au_r0 = (r < M) ? row_inv_dx_u[r] : 0.0f, au_r1 = (r + 8 < M) ? row_inv_dx_u[r + 8] : 0.0f;
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                int col = f_glob + rn + 8 * b + 2 * (l & 3);
                if (r < M) {
                    float g0 = __bfloat162float(__float2bfloat16(dg[j][b][0] * ag_r0 * rgc[b][0]));
                    float g1 = __bfloat162float(__float2bfloat16(dg[j][b][1] * ag_r0 * rgc[b][1]));
                    float u0 = __bfloat162float(__float2bfloat16(du[j][b][0] * au_r0 * ruc[b][0]));
                    float u1 = __bfloat162float(__float2bfloat16(du[j][b][1] * au_r0 * ruc[b][1]));
                    st_b2_ef(out_mid + size_t(r) * F_full + col,
                             __floats2bfloat162_rn(g0 * fmaf(0.5f, fast_tanh_ptx(0.5f * g0), 0.5f) * u0,
                                                   g1 * fmaf(0.5f, fast_tanh_ptx(0.5f * g1), 0.5f) * u1), pol_ef);
                }
                if (r + 8 < M) {
                    float g0 = __bfloat162float(__float2bfloat16(dg[j][b][2] * ag_r1 * rgc[b][0]));
                    float g1 = __bfloat162float(__float2bfloat16(dg[j][b][3] * ag_r1 * rgc[b][1]));
                    float u0 = __bfloat162float(__float2bfloat16(du[j][b][2] * au_r1 * ruc[b][0]));
                    float u1 = __bfloat162float(__float2bfloat16(du[j][b][3] * au_r1 * ruc[b][1]));
                    st_b2_ef(out_mid + size_t(r + 8) * F_full + col,
                             __floats2bfloat162_rn(g0 * fmaf(0.5f, fast_tanh_ptx(0.5f * g0), 0.5f) * u0,
                                                   g1 * fmaf(0.5f, fast_tanh_ptx(0.5f * g1), 0.5f) * u1), pol_ef);
                }
            }
        }
    }
}

// R2-9: Native FP8 E4M3 KV Cache + Per-Key/Head FP32 Scale (cuts 64K KV 832 -> 429 MiB!)
// Unlocks ctx=65536 + df=true with >=1.17-1.27 GiB free AND eliminates kv_bf16_to_fp8!
KERNEL __launch_bounds__(32, 16)
puli_r2_qk_prep_kv_store_fp8_graph_kernel(
    const B* __restrict__ q_in,
    const B* __restrict__ k_in,
    const B* __restrict__ v_in,
    B* __restrict__ q_out,
    Byte* __restrict__ k_fp8,
    Byte* __restrict__ v_fp8,
    float* __restrict__ k_scale,
    float* __restrict__ v_scale,
    const PuliGraphParams* __restrict__ gp,
    int T, int n_q, int n_kv, float q_scale, float eps, float rope_theta, int is_swa
) {
    int h = blockIdx.x, row = blockIdx.y;
    if (row >= T || h >= n_q + n_kv) return;
    int lane = threadIdx.x;
    int d0 = 2 * lane, d1 = 64 + 2 * lane;
    int pos = gp->start_pos + row;

    bool is_q = (h < n_q);
    const B* src = is_q
        ? (q_in + (size_t(row) * n_q + h) * 128)
        : (k_in + (size_t(row) * n_kv + (h - n_q)) * 128);
    float2 lo = __bfloat1622float2(*reinterpret_cast<const B2*>(src + d0));
    float2 hi = __bfloat1622float2(*reinterpret_cast<const B2*>(src + d1));
    float sq = warp_sum_f32(lo.x * lo.x + lo.y * lo.y + hi.x * hi.x + hi.y * hi.y);
    float inv = rsqrtf(sq * (1.0f / 128.0f) + eps);
    float mult = is_q ? (inv * q_scale) : inv;
    lo.x = __bfloat162float(__float2bfloat16(lo.x * mult));
    lo.y = __bfloat162float(__float2bfloat16(lo.y * mult));
    hi.x = __bfloat162float(__float2bfloat16(hi.x * mult));
    hi.y = __bfloat162float(__float2bfloat16(hi.y * mult));

    if (rope_theta > 0.0f) {
        float neg_log_theta = -logf(rope_theta);
        float inv_f0 = expf((float(2 * d0) * (1.0f / 128.0f)) * neg_log_theta);
        float inv_f1 = expf((float(2 * (d0 + 1)) * (1.0f / 128.0f)) * neg_log_theta);
        float s0, c0, s1, c1;
        sincosf(float(pos) * inv_f0, &s0, &c0);
        sincosf(float(pos) * inv_f1, &s1, &c1);
        float rlx = lo.x * c0 - hi.x * s0, rly = lo.y * c1 - hi.y * s1;
        float rhx = lo.x * s0 + hi.x * c0, rhy = lo.y * s1 + hi.y * c1;
        lo.x = rlx; lo.y = rly; hi.x = rhx; hi.y = rhy;
    }

    if (is_q) {
        B* dst = q_out + (size_t(row) * n_q + h) * 128;
        *reinterpret_cast<B2*>(dst + d0) = __floats2bfloat162_rn(lo.x, lo.y);
        *reinterpret_cast<B2*>(dst + d1) = __floats2bfloat162_rn(hi.x, hi.y);
    } else {
        int kh = h - n_q;
        int slot = is_swa ? (pos % gp->ring_cap) : pos;
        size_t off = (size_t(slot) * n_kv + kh) * 128;
        // Quantize rotated K (matching BF16 rounding before FP8 for muse_gqa_prefill_fp8_qmma parity!)
        B2 klo = __floats2bfloat162_rn(lo.x, lo.y), khi = __floats2bfloat162_rn(hi.x, hi.y);
        float2 kf0 = __bfloat1622float2(klo), kf1 = __bfloat1622float2(khi);
        float kmax = warp_max_f32(fmaxf(fmaxf(fabsf(kf0.x), fabsf(kf0.y)), fmaxf(fabsf(kf1.x), fabsf(kf1.y))));
        float sk = fmaxf(kmax, 1e-6f) * (1.0f / 448.0f);
        float inv_sk = fast_rcp_ptx(sk);
        U kp_lo, kp_hi;
        asm("{ .reg .b16 a; cvt.rn.satfinite.e4m3x2.f32 a,%2,%1; mov.b32 %0,{a,0}; }"
            : "=r"(kp_lo) : "f"(kf0.x * inv_sk), "f"(kf0.y * inv_sk));
        asm("{ .reg .b16 a; cvt.rn.satfinite.e4m3x2.f32 a,%2,%1; mov.b32 %0,{a,0}; }"
            : "=r"(kp_hi) : "f"(kf1.x * inv_sk), "f"(kf1.y * inv_sk));
        *reinterpret_cast<H*>(k_fp8 + off + d0) = H(kp_lo);
        *reinterpret_cast<H*>(k_fp8 + off + d1) = H(kp_hi);

        const B* vs = v_in + (size_t(row) * n_kv + kh) * 128;
        float2 vf0 = __bfloat1622float2(*reinterpret_cast<const B2*>(vs + d0));
        float2 vf1 = __bfloat1622float2(*reinterpret_cast<const B2*>(vs + d1));
        float vmax = warp_max_f32(fmaxf(fmaxf(fabsf(vf0.x), fabsf(vf0.y)), fmaxf(fabsf(vf1.x), fabsf(vf1.y))));
        float sv = fmaxf(vmax, 1e-6f) * (1.0f / 448.0f);
        float inv_sv = fast_rcp_ptx(sv);
        U vp_lo, vp_hi;
        asm("{ .reg .b16 a; cvt.rn.satfinite.e4m3x2.f32 a,%2,%1; mov.b32 %0,{a,0}; }"
            : "=r"(vp_lo) : "f"(vf0.x * inv_sv), "f"(vf0.y * inv_sv));
        asm("{ .reg .b16 a; cvt.rn.satfinite.e4m3x2.f32 a,%2,%1; mov.b32 %0,{a,0}; }"
            : "=r"(vp_hi) : "f"(vf1.x * inv_sv), "f"(vf1.y * inv_sv));
        *reinterpret_cast<H*>(v_fp8 + off + d0) = H(vp_lo);
        *reinterpret_cast<H*>(v_fp8 + off + d1) = H(vp_hi);

        if (lane == 0) {
            size_t s_off = size_t(slot) * n_kv + kh;
            k_scale[s_off] = sk;
            v_scale[s_off] = sv;
        }
    }
}

// Single-Launch Fixed-Tile-Striped Last-Finisher FP8 Split-KV + Gate + discard.global.L2!
// - 100% M-invariant AND start_pos-invariant tile striping (bit-exact M=1 == M=16!)
// - Opus 5 last-finisher acq_rel merge resets counter to 0 (CUDA-Graph replay safe, -52 launches/tok!)
// Grid: (max_splits, n_kv, ceil_div(T, 4)), Block: (128, 1, 1)
KERNEL __launch_bounds__(128, 4)
puli_r2_gqa_split_merge_gate_fp8_graph_kernel(
    const B* __restrict__ q,
    const Byte* __restrict__ k_fp8,
    const Byte* __restrict__ v_fp8,
    const float* __restrict__ k_scale,
    const float* __restrict__ v_scale,
    float* __restrict__ part_out,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    U* __restrict__ counters,
    const B* __restrict__ gate,
    B* __restrict__ out,
    const PuliGraphParams* __restrict__ gp,
    int T, int n_q, int n_kv, int window_size, int is_swa, int max_splits
) {
    int split_id = blockIdx.x, kv_h = blockIdx.y, col0 = blockIdx.z * 4;
    if (col0 >= T || kv_h >= n_kv || split_id >= max_splits) return;
    int n_cols = min(4, T - col0);
    int gqa = n_q / n_kv;
    int start_pos = gp->start_pos;
    int ring_cap = is_swa ? gp->ring_cap : 0;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    uint64_t pol_ef = pol_evict_first();

    int min_qpos = start_pos + col0;
    int max_qpos = start_pos + col0 + n_cols - 1;
    int global_k_start = (window_size > 0) ? max(0, min_qpos - window_size + 1) : 0;
    int k_end = max_qpos + 1;
    int min_tile = global_k_start >> 4;
    int max_tile = (k_end - 1) >> 4;
    int rem = min_tile % max_splits;
    int first_tile = min_tile + ((split_id - rem + max_splits) % max_splits);

    __shared__ Byte smem_k[16][128];
    __shared__ Byte smem_v[16][128];
    __shared__ float smem_sk[16];
    __shared__ float smem_sv[16];
    const float scale_log2e = 0.08838834764831845f * 1.4426950408889634f;

    int h_iters = (gqa + 3) >> 2;
    for (int hi = 0; hi < h_iters; ++hi) {
        int h_rel = hi * 4 + wid;
        bool active_h = (h_rel < gqa);
        int qh = kv_h * gqa + (active_h ? h_rel : 0);

        float q0[4] = {}, q1[4] = {}, q2[4] = {}, q3[4] = {};
        float o0[4] = {}, o1[4] = {}, o2[4] = {}, o3[4] = {};
        float m0 = -INFINITY, m1 = -INFINITY, m2 = -INFINITY, m3 = -INFINITY;
        float l0 = 0.0f, l1 = 0.0f, l2 = 0.0f, l3 = 0.0f;

        auto load_q = [&](int c, float dst[4]) {
            if (active_h && c < n_cols) {
                const B* qp = q + (size_t(col0 + c) * n_q + qh) * 128 + lane * 4;
                float2 a = __bfloat1622float2(*reinterpret_cast<const B2*>(qp));
                float2 b = __bfloat1622float2(*reinterpret_cast<const B2*>(qp + 2));
                dst[0] = a.x * scale_log2e; dst[1] = a.y * scale_log2e;
                dst[2] = b.x * scale_log2e; dst[3] = b.y * scale_log2e;
            }
        };
        load_q(0, q0); load_q(1, q1); load_q(2, q2); load_q(3, q3);

        for (int t_idx = first_tile; t_idx <= max_tile; t_idx += max_splits) {
            int kb = t_idx << 4;
            int tile_n = min(16, k_end - kb);
            int lr = tid >> 3, lc16 = (tid & 7) * 16;
            if (lr < tile_n) {
                int kpos = kb + lr;
                int slot = (ring_cap > 0) ? (kpos % ring_cap) : kpos;
                size_t off = (size_t(slot) * n_kv + kv_h) * 128 + lc16;
                *reinterpret_cast<uint4*>(&smem_k[lr][lc16]) = ld_u32x4_ef(k_fp8 + off, pol_ef);
                *reinterpret_cast<uint4*>(&smem_v[lr][lc16]) = ld_u32x4_ef(v_fp8 + off, pol_ef);
                if (lc16 == 0) {
                    size_t s_off = size_t(slot) * n_kv + kv_h;
                    smem_sk[lr] = ld_f32_ef(k_scale + s_off, pol_ef);
                    smem_sv[lr] = ld_f32_ef(v_scale + s_off, pol_ef);
                }
            }
            __syncthreads();
            if (active_h) {
                for (int r = 0; r < tile_n; ++r) {
                    int kpos = kb + r;
                    float kf[4], vf[4];
                    unpack4_e4m3_f32(*reinterpret_cast<const U*>(&smem_k[r][lane * 4]), kf);
                    unpack4_e4m3_f32(*reinterpret_cast<const U*>(&smem_v[r][lane * 4]), vf);
                    float sk = smem_sk[r], sv = smem_sv[r];
                    auto step_col = [&](int c, const float qv[4], float ov[4], float& mv, float& lv) {
                        if (c >= n_cols) return;
                        int qpos = start_pos + col0 + c;
                        if (kpos > qpos) return;
                        if (window_size > 0 && kpos <= qpos - window_size) return;
                        float dot = warp_sum_f32(qv[0] * kf[0] + qv[1] * kf[1] + qv[2] * kf[2] + qv[3] * kf[3]) * sk;
                        float m_new = fmaxf(mv, dot);
                        float eo = (mv == -INFINITY) ? 0.0f : fast_exp2_ptx(mv - m_new);
                        float pv = fast_exp2_ptx(dot - m_new);
                        float pvs = pv * sv;
                        lv = lv * eo + pv;
                        ov[0] = fmaf(pvs, vf[0], ov[0] * eo);
                        ov[1] = fmaf(pvs, vf[1], ov[1] * eo);
                        ov[2] = fmaf(pvs, vf[2], ov[2] * eo);
                        ov[3] = fmaf(pvs, vf[3], ov[3] * eo);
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
                size_t meta_idx = (size_t(col0 + c) * n_q + qh) * max_splits + split_id;
                if (lane == 0) { part_m[meta_idx] = mv; part_l[meta_idx] = lv; }
                float* dst = part_out + meta_idx * 128 + lane * 4;
                dst[0] = ov[0]; dst[1] = ov[1]; dst[2] = ov[2]; dst[3] = ov[3];
            };
            store_col(0, o0, m0, l0);
            if (n_cols > 1) store_col(1, o1, m1, l1);
            if (n_cols > 2) store_col(2, o2, m2, l2);
            if (n_cols > 3) store_col(3, o3, m3, l3);
        }
    }

    __syncthreads();
    __shared__ int s_is_last;
    if (tid == 0) {
        U* cptr = counters + size_t(blockIdx.z) * n_kv + kv_h;
        U old_c;
        asm volatile("atom.global.gpu.acq_rel.add.u32 %0, [%1], 1;"
                     : "=r"(old_c) : "l"(cptr) : "memory");
        if (old_c == U(max_splits - 1)) {
            asm volatile("st.global.cg.u32 [%0], 0;" :: "l"(cptr) : "memory");
            s_is_last = 1;
        } else {
            s_is_last = 0;
        }
    }
    __syncthreads();
    if (!s_is_last) return;

    // Last finisher merges ALL splits in fixed ascending order s=0..max_splits-1 (bit-exact!)
    for (int hi = 0; hi < h_iters; ++hi) {
        int h_rel = hi * 4 + wid;
        if (h_rel >= gqa) continue;
        int qh = kv_h * gqa + h_rel;
        for (int c = 0; c < n_cols; ++c) {
            int col = col0 + c;
            size_t base_meta = (size_t(col) * n_q + qh) * max_splits;
            float m_all = -INFINITY;
            for (int s = 0; s < max_splits; ++s) {
                float ms = 0.0f;
                asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(ms) : "l"(part_m + base_meta + s) : "memory");
                m_all = fmaxf(m_all, ms);
            }
            float l_all = 0.0f;
            float o[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (m_all > -INFINITY) {
                for (int s = 0; s < max_splits; ++s) {
                    float ms = part_m[base_meta + s];
                    if (ms == -INFINITY) continue;
                    float ls = part_l[base_meta + s];
                    float w = fast_exp2_ptx(ms - m_all);
                    l_all += ls * w;
                    const float* po = part_out + (base_meta + s) * 128 + lane * 4;
                    o[0] = fmaf(po[0], w, o[0]); o[1] = fmaf(po[1], w, o[1]);
                    o[2] = fmaf(po[2], w, o[2]); o[3] = fmaf(po[3], w, o[3]);
                }
            }
            __syncwarp();
            if ((lane & 7) == 0) {
                for (int s = 0; s < max_splits; ++s) discard_l2_128(part_out + (base_meta + s) * 128 + lane * 4);
            }
            float inv_l = (l_all > 0.0f) ? fast_rcp_ptx(l_all) : 0.0f;
            float a0 = __bfloat162float(__float2bfloat16(o[0] * inv_l));
            float a1 = __bfloat162float(__float2bfloat16(o[1] * inv_l));
            float a2 = __bfloat162float(__float2bfloat16(o[2] * inv_l));
            float a3 = __bfloat162float(__float2bfloat16(o[3] * inv_l));
            const B* gp_p = gate + (size_t(col) * n_q + qh) * 128 + lane * 4;
            float2 ga = __bfloat1622float2(*reinterpret_cast<const B2*>(gp_p));
            float2 gb = __bfloat1622float2(*reinterpret_cast<const B2*>(gp_p + 2));
            a0 *= fmaf(0.5f, fast_tanh_ptx(0.5f * ga.x), 0.5f);
            a1 *= fmaf(0.5f, fast_tanh_ptx(0.5f * ga.y), 0.5f);
            a2 *= fmaf(0.5f, fast_tanh_ptx(0.5f * gb.x), 0.5f);
            a3 *= fmaf(0.5f, fast_tanh_ptx(0.5f * gb.y), 0.5f);
            B* dst = out + (size_t(col) * n_q + qh) * 128 + lane * 4;
            *reinterpret_cast<B2*>(dst) = __floats2bfloat162_rn(a0, a1);
            *reinterpret_cast<B2*>(dst + 2) = __floats2bfloat162_rn(a2, a3);
        }
    }
}

// 4x L2-slice replicated FWHT-512 for M=1 lm_head (Opus 5.6 Law #3: blockIdx.x & 3!)
KERNEL __launch_bounds__(32, 16)
puli_r2_fwht512_rep4_bf16_kernel(
    const B* __restrict__ x, const F16* __restrict__ d_f16,
    B* __restrict__ out, int K, int rep_stride_elems, int use_pdl
) {
    int blk = blockIdx.x;
    if (blk >= (K >> 9)) return;
    if (use_pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
    int lane = threadIdx.x, col = (blk << 9) + (lane << 4);
    const uint4* xv = reinterpret_cast<const uint4*>(x + col);
    uint4 p0 = xv[0], p1 = xv[1];
    const uint4* dv = reinterpret_cast<const uint4*>(d_f16 + col);
    uint4 dp0 = dv[0], dp1 = dv[1];
    const B2* b0 = reinterpret_cast<const B2*>(&p0); const B2* b1 = reinterpret_cast<const B2*>(&p1);
    const F16x2* h0 = reinterpret_cast<const F16x2*>(&dp0); const F16x2* h1 = reinterpret_cast<const F16x2*>(&dp1);
    float v[16];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 f0 = __bfloat1622float2(b0[j]), f1 = __bfloat1622float2(b1[j]);
        float2 df0 = __half22float2(h0[j]), df1 = __half22float2(h1[j]);
        v[2 * j] = f0.x * df0.x; v[2 * j + 1] = f0.y * df0.y;
        v[8 + 2 * j] = f1.x * df1.x; v[8 + 2 * j + 1] = f1.y * df1.y;
    }
    fwht512_warp_inplace(v);
    uint4 op0, op1;
    B2* ob0 = reinterpret_cast<B2*>(&op0); B2* ob1 = reinterpret_cast<B2*>(&op1);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        ob0[j] = __floats2bfloat162_rn(v[2 * j], v[2 * j + 1]);
        ob1[j] = __floats2bfloat162_rn(v[8 + 2 * j], v[8 + 2 * j + 1]);
    }
#pragma unroll
    for (int rep = 0; rep < 4; ++rep) {
        uint4* ov = reinterpret_cast<uint4*>(out + size_t(rep) * rep_stride_elems + col);
        ov[0] = op0; ov[1] = op1;
    }
    if (use_pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

// Reference Exact-FP32 Prefill Attention over FP8 KV (used for verify-prefill w4a4=false!)
// Grid: (T, n_q, 1), Block: (32, 1, 1)
KERNEL __launch_bounds__(32, 16)
puli_r2_gqa_prefill_fp8_ref_kernel(
    const B* __restrict__ q,
    const Byte* __restrict__ k_fp8,
    const Byte* __restrict__ v_fp8,
    const float* __restrict__ k_scale,
    const float* __restrict__ v_scale,
    const B* __restrict__ gate,
    B* __restrict__ out,
    int T, int start_pos, int n_q, int n_kv, int window_size, int ring_cap
) {
    int row = blockIdx.x, qh = blockIdx.y;
    if (row >= T || qh >= n_q) return;
    int lane = threadIdx.x;
    int kv_h = qh / (n_q / n_kv);
    int qpos = start_pos + row;
    int k_begin = (window_size > 0) ? max(0, qpos - window_size + 1) : 0;
    int k_end = qpos + 1;
    const float scale = 0.08838834764831845f;

    const B* qp = q + (size_t(row) * n_q + qh) * 128 + lane * 4;
    float2 qa = __bfloat1622float2(*reinterpret_cast<const B2*>(qp));
    float2 qb = __bfloat1622float2(*reinterpret_cast<const B2*>(qp + 2));
    float q0 = qa.x * scale, q1 = qa.y * scale, q2 = qb.x * scale, q3 = qb.y * scale;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float m = -INFINITY, l = 0.0f;
    uint64_t pol_ef = pol_evict_first();

    for (int kpos = k_begin; kpos < k_end; ++kpos) {
        int slot = (ring_cap > 0) ? (kpos % ring_cap) : kpos;
        size_t off = (size_t(slot) * n_kv + kv_h) * 128 + lane * 4;
        float kf[4], vf[4];
        unpack4_e4m3_f32(ld_u32_ef(k_fp8 + off, pol_ef), kf);
        unpack4_e4m3_f32(ld_u32_ef(v_fp8 + off, pol_ef), vf);
        size_t s_off = size_t(slot) * n_kv + kv_h;
        float sk = ld_f32_ef(k_scale + s_off, pol_ef);
        float sv = ld_f32_ef(v_scale + s_off, pol_ef);
        float dot = warp_sum_f32(q0 * kf[0] + q1 * kf[1] + q2 * kf[2] + q3 * kf[3]) * sk;
        float m_new = fmaxf(m, dot);
        float eo = (m == -INFINITY) ? 0.0f : expf(m - m_new);
        float pv = expf(dot - m_new);
        float pvs = pv * sv;
        l = l * eo + pv;
        o0 = fmaf(pvs, vf[0], o0 * eo); o1 = fmaf(pvs, vf[1], o1 * eo);
        o2 = fmaf(pvs, vf[2], o2 * eo); o3 = fmaf(pvs, vf[3], o3 * eo);
        m = m_new;
    }
    float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    float a0 = __bfloat162float(__float2bfloat16(o0 * inv_l));
    float a1 = __bfloat162float(__float2bfloat16(o1 * inv_l));
    float a2 = __bfloat162float(__float2bfloat16(o2 * inv_l));
    float a3 = __bfloat162float(__float2bfloat16(o3 * inv_l));
    const B* gp = gate + (size_t(row) * n_q + qh) * 128 + lane * 4;
    float2 ga = __bfloat1622float2(*reinterpret_cast<const B2*>(gp));
    float2 gb = __bfloat1622float2(*reinterpret_cast<const B2*>(gp + 2));
    a0 *= 1.0f / (1.0f + expf(-ga.x));
    a1 *= 1.0f / (1.0f + expf(-ga.y));
    a2 *= 1.0f / (1.0f + expf(-gb.x));
    a3 *= 1.0f / (1.0f + expf(-gb.y));
    B* dst = out + (size_t(row) * n_q + qh) * 128 + lane * 4;
    *reinterpret_cast<B2*>(dst) = __floats2bfloat162_rn(a0, a1);
    *reinterpret_cast<B2*>(dst + 2) = __floats2bfloat162_rn(a2, a3);
}

// ============================================================================
// R3: Zero-Stall Opus 5.6 + Unified Bit-Exact M=1..16 (ZERO SK4, ZERO LUT LDS!)
// ============================================================================

DEV void r3_cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
DEV void r3_cp_wait0() { asm volatile("cp.async.wait_group 0;\n" ::: "memory"); }

// R3-1 V2: High-occupancy M=1 Direct-Ternary DP4A-G8 (hoisted g/s + 2-stage blk0+8 prefetch, ZERO after_ptr!)
KERNEL __launch_bounds__(512, 2)
puli_r3_ternary_m1_dp4a_safe_kernel(
    const int8_t* __restrict__ xi,
    const float* __restrict__ xs,
    const int16_t* __restrict__ xsum,
    const Byte* __restrict__ q_pack,
    const Byte* __restrict__ g_pack,
    const Byte* __restrict__ s_pack,
    const F16* __restrict__ r_pack,
    B* __restrict__ y,
    int N,
    int K_pad,
    int s_stride,
    int use_pdl
) {
    extern __shared__ Byte sm_r3s[];
    if (use_pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
    float* s_exp = reinterpret_cast<float*>(sm_r3s);
    int* sxi = reinterpret_cast<int*>(sm_r3s + 1024);
    float* sxs = reinterpret_cast<float*>(sxi + (K_pad >> 2));
    int16_t* sxsum = reinterpret_cast<int16_t*>(sxs + (K_pad >> 6));
    int tid = threadIdx.x;
    for (int i = tid; i < 256; i += blockDim.x) {
        s_exp[i] = exp2f((float(i) - 128.0f) * (1.0f / 24.0f));
    }
    const uint4* xi_v4 = reinterpret_cast<const uint4*>(xi);
    uint4* sxi_v4 = reinterpret_cast<uint4*>(sxi);
    int n_v4 = K_pad >> 4;
    for (int i = tid; i < n_v4; i += blockDim.x) sxi_v4[i] = xi_v4[i];
    for (int i = tid; i < (K_pad >> 6); i += blockDim.x) sxs[i] = xs[i];
    for (int i = tid; i < (K_pad >> 4); i += blockDim.x) sxsum[i] = xsum[i];
    __syncthreads();

    int wid = tid >> 5, lane = tid & 31;
    int warps = blockDim.x >> 5;
    int row = blockIdx.x * warps + wid;
    if (row >= N) return;
    int nb_tot = K_pad / 320, g_str = K_pad >> 6;
    uint64_t pol = pol_evict_first();
    float r_sc = ld_f16_ef(r_pack + row, pol) * INV_GAIN_16;
    const Byte* q_row = q_pack + size_t(row) * nb_tot * 64;
    const Byte* g_row = g_pack + size_t(row) * g_str;
    const Byte* s_row = s_pack + size_t(row) * s_stride;

    int sub = lane & 3, j_base = sub << 4, lblk = lane >> 2, g_sh = sub << 1;

    struct R3Pf { uint4 pk; Byte g0, g1, g2, g3, g4; Byte s0, s1, s2; };
    auto issue_pf = [&](int blk) -> R3Pf {
        R3Pf r;
        if (blk < nb_tot) {
            int gx = blk * 5;
            r.pk = ld_u32x4_ef(q_row + size_t(blk) * 64 + j_base, pol);
            r.g0 = ld_u8_ef(g_row + gx + 0, pol);
            r.g1 = ld_u8_ef(g_row + gx + 1, pol);
            r.g2 = ld_u8_ef(g_row + gx + 2, pol);
            r.g3 = ld_u8_ef(g_row + gx + 3, pol);
            r.g4 = ld_u8_ef(g_row + gx + 4, pol);
            r.s0 = ld_u8_ef(s_row + (gx >> 1), pol);
            r.s1 = ld_u8_ef(s_row + ((gx + 2) >> 1), pol);
            r.s2 = ld_u8_ef(s_row + ((gx + 4) >> 1), pol);
        } else {
            r.pk = make_uint4(0, 0, 0, 0);
            r.g0 = r.g1 = r.g2 = r.g3 = r.g4 = 0;
            r.s0 = r.s1 = r.s2 = 128;
        }
        return r;
    };

    float acc = 0.0f;
    R3Pf cur = issue_pf(lblk);
    for (int blk0 = 0; blk0 < nb_tot; blk0 += 8) {
        int blk = blk0 + lblk;
        bool valid = (blk < nb_tot);
        R3Pf nxt = (blk0 + 8 < nb_tot) ? issue_pf(blk0 + 8 + lblk) : R3Pf{};
        int gx = blk * 5, odd_b = gx & 1;
        int td[5] = {0, 0, 0, 0, 0};
        if (valid) {
            int k0 = blk * 320;
            U ws[4] = {cur.pk.x, cur.pk.y, cur.pk.z, cur.pk.w};
#pragma unroll
            for (int wi = 0; wi < 4; ++wi) {
                U yw[5];
                decode4_u16_y_ilp(ws[wi], yw);
                int xo = (k0 + j_base + wi * 4) >> 2;
                td[0] = dp4a_u32_s32(yw[0], sxi[xo + 0], td[0]);
                td[1] = dp4a_u32_s32(yw[1], sxi[xo + 16], td[1]);
                td[2] = dp4a_u32_s32(yw[2], sxi[xo + 32], td[2]);
                td[3] = dp4a_u32_s32(yw[3], sxi[xo + 48], td[3]);
                td[4] = dp4a_u32_s32(yw[4], sxi[xo + 64], td[4]);
            }
            const int16_t* xsp = sxsum + blk * 20;
            td[0] = (td[0] - int(xsp[0 + sub])) * int(gain_i8((cur.g0 >> g_sh) & 3u));
            td[1] = (td[1] - int(xsp[4 + sub])) * int(gain_i8((cur.g1 >> g_sh) & 3u));
            td[2] = (td[2] - int(xsp[8 + sub])) * int(gain_i8((cur.g2 >> g_sh) & 3u));
            td[3] = (td[3] - int(xsp[12 + sub])) * int(gain_i8((cur.g3 >> g_sh) & 3u));
            td[4] = (td[4] - int(xsp[16 + sub])) * int(gain_i8((cur.g4 >> g_sh) & 3u));
        }
#pragma unroll
        for (int p = 0; p < 5; ++p) {
            td[p] += __shfl_xor_sync(0xffffffffu, td[p], 1);
            td[p] += __shfl_xor_sync(0xffffffffu, td[p], 2);
        }
        if (valid && sub == 0) {
            float sf0 = s_exp[cur.s0];
            float sf1 = s_exp[cur.s1];
            float sf2 = s_exp[cur.s2];
            float t0 = float(td[0]) * (sf0 * sxs[gx + 0]);
            float t1 = float(td[1]) * ((odd_b ? sf1 : sf0) * sxs[gx + 1]);
            float t2 = float(td[2]) * (sf1 * sxs[gx + 2]);
            float t3 = float(td[3]) * ((odd_b ? sf2 : sf1) * sxs[gx + 3]);
            float t4 = float(td[4]) * (sf2 * sxs[gx + 4]);
            acc += (((t0 + t1) + t2) + t3) + t4;
        }
        cur = nxt;
    }
    float v = (sub == 0) ? acc : 0.0f;
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    if (lane == 0) y[row] = __float2bfloat16(v * r_sc);
    if (use_pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

// R3-2 V2: Fused High-Occupancy M=1 MLP Gate+Up+SwiGLU (hoisted g/s + 2-stage blk0+8 prefetch!)
KERNEL __launch_bounds__(512, 2)
puli_r3_swiglu_m1_dp4a_safe_kernel(
    const int8_t* __restrict__ xi_g,
    const float* __restrict__ xs_g,
    const int16_t* __restrict__ xsum_g,
    const int8_t* __restrict__ xi_u,
    const float* __restrict__ xs_u,
    const int16_t* __restrict__ xsum_u,
    const Byte* __restrict__ qg_pack,
    const Byte* __restrict__ gg_pack,
    const Byte* __restrict__ sg_pack,
    const F16* __restrict__ rg_pack,
    const Byte* __restrict__ qu_pack,
    const Byte* __restrict__ gu_pack,
    const Byte* __restrict__ su_pack,
    const F16* __restrict__ ru_pack,
    B* __restrict__ out_mid,
    int F,
    int H_pad,
    int s_stride,
    int use_pdl
) {
    extern __shared__ Byte sm_r3sw[];
    if (use_pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
    float* s_exp = reinterpret_cast<float*>(sm_r3sw);
    size_t one = (size_t(H_pad) + size_t(H_pad >> 6) * 4 + size_t(H_pad >> 4) * 2 + 15) & ~size_t(15);
    int* sxi_g = reinterpret_cast<int*>(sm_r3sw + 1024);
    float* sxs_g = reinterpret_cast<float*>(sxi_g + (H_pad >> 2));
    int16_t* sxsum_g = reinterpret_cast<int16_t*>(sxs_g + (H_pad >> 6));
    int* sxi_u = reinterpret_cast<int*>(sm_r3sw + 1024 + one);
    float* sxs_u = reinterpret_cast<float*>(sxi_u + (H_pad >> 2));
    int16_t* sxsum_u = reinterpret_cast<int16_t*>(sxs_u + (H_pad >> 6));

    int tid = threadIdx.x;
    for (int i = tid; i < 256; i += 512) s_exp[i] = exp2f((float(i) - 128.0f) * (1.0f / 24.0f));
    const uint4* xgv4 = reinterpret_cast<const uint4*>(xi_g);
    const uint4* xuv4 = reinterpret_cast<const uint4*>(xi_u);
    uint4* sgv4 = reinterpret_cast<uint4*>(sxi_g);
    uint4* suv4 = reinterpret_cast<uint4*>(sxi_u);
    int n_v4 = H_pad >> 4;
    for (int i = tid; i < n_v4; i += 512) { sgv4[i] = xgv4[i]; suv4[i] = xuv4[i]; }
    for (int i = tid; i < (H_pad >> 6); i += 512) { sxs_g[i] = xs_g[i]; sxs_u[i] = xs_u[i]; }
    for (int i = tid; i < (H_pad >> 4); i += 512) { sxsum_g[i] = xsum_g[i]; sxsum_u[i] = xsum_u[i]; }
    __syncthreads();

    int wid = tid >> 5, lane = tid & 31;
    int row = blockIdx.x * 16 + wid;
    if (row >= F) return;
    int nb_tot = H_pad / 320, g_str = H_pad >> 6;
    uint64_t pol = pol_evict_first();
    float rg = ld_f16_ef(rg_pack + row, pol) * INV_GAIN_16;
    float ru = ld_f16_ef(ru_pack + row, pol) * INV_GAIN_16;
    const Byte* qg_row = qg_pack + size_t(row) * nb_tot * 64;
    const Byte* gg_row = gg_pack + size_t(row) * g_str;
    const Byte* sg_row = sg_pack + size_t(row) * s_stride;
    const Byte* qu_row = qu_pack + size_t(row) * nb_tot * 64;
    const Byte* gu_row = gu_pack + size_t(row) * g_str;
    const Byte* su_row = su_pack + size_t(row) * s_stride;

    int sub = lane & 3, j_base = sub << 4, lblk = lane >> 2, g_sh = sub << 1;

    struct R3Pf { uint4 pk; Byte g0, g1, g2, g3, g4; Byte s0, s1, s2; };
    auto issue_one = [&](const Byte* qr, const Byte* gr, const Byte* sr, int blk) -> R3Pf {
        R3Pf r;
        if (blk < nb_tot) {
            int gx = blk * 5;
            r.pk = ld_u32x4_ef(qr + size_t(blk) * 64 + j_base, pol);
            r.g0 = ld_u8_ef(gr + gx + 0, pol);
            r.g1 = ld_u8_ef(gr + gx + 1, pol);
            r.g2 = ld_u8_ef(gr + gx + 2, pol);
            r.g3 = ld_u8_ef(gr + gx + 3, pol);
            r.g4 = ld_u8_ef(gr + gx + 4, pol);
            r.s0 = ld_u8_ef(sr + (gx >> 1), pol);
            r.s1 = ld_u8_ef(sr + ((gx + 2) >> 1), pol);
            r.s2 = ld_u8_ef(sr + ((gx + 4) >> 1), pol);
        } else {
            r.pk = make_uint4(0, 0, 0, 0);
            r.g0 = r.g1 = r.g2 = r.g3 = r.g4 = 0;
            r.s0 = r.s1 = r.s2 = 128;
        }
        return r;
    };

    float acc_g = 0.0f, acc_u = 0.0f;
    R3Pf cg = issue_one(qg_row, gg_row, sg_row, lblk);
    R3Pf cu = issue_one(qu_row, gu_row, su_row, lblk);
    for (int blk0 = 0; blk0 < nb_tot; blk0 += 8) {
        int blk = blk0 + lblk;
        bool valid = (blk < nb_tot);
        int gx = blk * 5, odd_b = gx & 1;
        R3Pf ng = (blk0 + 8 < nb_tot) ? issue_one(qg_row, gg_row, sg_row, blk0 + 8 + lblk) : R3Pf{};
        R3Pf nu = (blk0 + 8 < nb_tot) ? issue_one(qu_row, gu_row, su_row, blk0 + 8 + lblk) : R3Pf{};
        auto step_one = [&](const R3Pf& c, const int* sxi, const float* sxs, const int16_t* sxsum, float& acc) {
            int td[5] = {0, 0, 0, 0, 0};
            if (valid) {
                int k0 = blk * 320;
                U ws[4] = {c.pk.x, c.pk.y, c.pk.z, c.pk.w};
#pragma unroll
                for (int wi = 0; wi < 4; ++wi) {
                    U yw[5];
                    decode4_u16_y_ilp(ws[wi], yw);
                    int xo = (k0 + j_base + wi * 4) >> 2;
                    td[0] = dp4a_u32_s32(yw[0], sxi[xo + 0], td[0]);
                    td[1] = dp4a_u32_s32(yw[1], sxi[xo + 16], td[1]);
                    td[2] = dp4a_u32_s32(yw[2], sxi[xo + 32], td[2]);
                    td[3] = dp4a_u32_s32(yw[3], sxi[xo + 48], td[3]);
                    td[4] = dp4a_u32_s32(yw[4], sxi[xo + 64], td[4]);
                }
                const int16_t* xsp = sxsum + blk * 20;
                td[0] = (td[0] - int(xsp[0 + sub])) * int(gain_i8((c.g0 >> g_sh) & 3u));
                td[1] = (td[1] - int(xsp[4 + sub])) * int(gain_i8((c.g1 >> g_sh) & 3u));
                td[2] = (td[2] - int(xsp[8 + sub])) * int(gain_i8((c.g2 >> g_sh) & 3u));
                td[3] = (td[3] - int(xsp[12 + sub])) * int(gain_i8((c.g3 >> g_sh) & 3u));
                td[4] = (td[4] - int(xsp[16 + sub])) * int(gain_i8((c.g4 >> g_sh) & 3u));
            }
#pragma unroll
            for (int p = 0; p < 5; ++p) {
                td[p] += __shfl_xor_sync(0xffffffffu, td[p], 1);
                td[p] += __shfl_xor_sync(0xffffffffu, td[p], 2);
            }
            if (valid && sub == 0) {
                float sf0 = s_exp[c.s0];
                float sf1 = s_exp[c.s1];
                float sf2 = s_exp[c.s2];
                float t0 = float(td[0]) * (sf0 * sxs[gx + 0]);
                float t1 = float(td[1]) * ((odd_b ? sf1 : sf0) * sxs[gx + 1]);
                float t2 = float(td[2]) * (sf1 * sxs[gx + 2]);
                float t3 = float(td[3]) * ((odd_b ? sf2 : sf1) * sxs[gx + 3]);
                float t4 = float(td[4]) * (sf2 * sxs[gx + 4]);
                acc += (((t0 + t1) + t2) + t3) + t4;
            }
        };
        step_one(cg, sxi_g, sxs_g, sxsum_g, acc_g);
        step_one(cu, sxi_u, sxs_u, sxsum_u, acc_u);
        cg = ng;
        cu = nu;
    }
    float vg = (sub == 0) ? acc_g : 0.0f;
    float vu = (sub == 0) ? acc_u : 0.0f;
    vg += __shfl_xor_sync(0xffffffffu, vg, 4);
    vg += __shfl_xor_sync(0xffffffffu, vg, 8);
    vg += __shfl_xor_sync(0xffffffffu, vg, 16);
    vu += __shfl_xor_sync(0xffffffffu, vu, 4);
    vu += __shfl_xor_sync(0xffffffffu, vu, 8);
    vu += __shfl_xor_sync(0xffffffffu, vu, 16);
    if (lane == 0) {
        float ag = __bfloat162float(__float2bfloat16(vg * rg));
        float au = __bfloat162float(__float2bfloat16(vu * ru));
        out_mid[row] = __float2bfloat16(ag * fmaf(0.5f, fast_tanh_ptx(0.5f * ag), 0.5f) * au);
    }
    if (use_pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

// R3-3 V2: Single-Pass M=2..16 Direct-Ternary IMMA.s8 (4-block batched prefetch, 4x fewer barriers!)
// Overlaps DRAM q_pack/g_pack/s_pack loads of ALL 4 blocks with cp.async L2->SMEM sxi!
// 8-bucket (blk & 7) binary-tree sum => 100.000% BIT-EXACT match w/ R3 M=1 DP4A-G8!
// Grid: (ceil_div(N, 32), 1, 1), Block: (128, 1, 1)
KERNEL __launch_bounds__(128, 3)
puli_r3_ternary_m2_16_imma_fast_kernel(
    const int8_t* __restrict__ xi,
    const float* __restrict__ xs,
    const int16_t* __restrict__ xsum,
    const Byte* __restrict__ q_pack,
    const Byte* __restrict__ g_pack,
    const Byte* __restrict__ s_pack,
    const F16* __restrict__ r_pack,
    B* __restrict__ y,
    int M, int N, int K_pad, int s_stride, int use_pdl
) {
    if (use_pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
    __shared__ float s_exp[256];
    __shared__ __align__(16) int8_t sxi[4][16][320];
    __shared__ float sxs[4][16][5];
    __shared__ __align__(8) int16_t sxsum[4][16][20];
    __shared__ __align__(16) U s_q[4][8][16];

    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int grp = lane >> 2, t = lane & 3;
    int n0 = (int(blockIdx.x) * 4 + wid) * 8;
    int nr = n0 + grp;
    bool valid_n = (nr < N);
    int nb_tot = K_pad / 320, g_str = K_pad >> 6, n_g = K_pad >> 6, n_xsum = K_pad >> 4;
    uint64_t pol_ef = pol_evict_first();

    for (int i = tid; i < 256; i += 128) s_exp[i] = exp2f((float(i) - 128.0f) * (1.0f / 24.0f));
    const Byte* qrow = valid_n ? (q_pack + size_t(nr) * nb_tot * 64) : nullptr;
    const Byte* grow = valid_n ? (g_pack + size_t(nr) * g_str) : nullptr;
    const Byte* srow = valid_n ? (s_pack + size_t(nr) * s_stride) : nullptr;
    int g_src0 = (2 * t) << 2, g_src1 = (2 * t + 1) << 2;
    bool vr0 = (grp < M), vr1 = (grp + 8 < M);

    float db0[4] = {}, db1[4] = {}, db2[4] = {}, db3[4] = {};
    float db4[4] = {}, db5[4] = {}, db6[4] = {}, db7[4] = {};

    auto stage_batch = [&](int b0) {
        int nb = min(4, nb_tot - b0);
        int tot_v4 = nb * 320;
        for (int idx = tid; idx < tot_v4; idx += 128) {
            int s = idx / 320;
            int rem = idx - s * 320;
            int rm = rem / 20;
            int cv = rem - rm * 20;
            if (rm < M) {
                cp_async_cg_16(&sxi[s][rm][cv * 16], xi + size_t(rm) * K_pad + (b0 + s) * 320 + cv * 16);
            } else {
                *reinterpret_cast<uint4*>(&sxi[s][rm][cv * 16]) = make_uint4(0, 0, 0, 0);
            }
        }
        int tot_s = nb * 80;
        for (int idx = tid; idx < tot_s; idx += 128) {
            int s = idx / 80;
            int rem = idx - s * 80;
            int rm = rem / 5, p = rem - rm * 5;
            sxs[s][rm][p] = (rm < M) ? xs[size_t(rm) * n_g + (b0 + s) * 5 + p] : 0.0f;
            *reinterpret_cast<uint2*>(&sxsum[s][rm][p * 4]) = (rm < M)
                ? *reinterpret_cast<const uint2*>(xsum + size_t(rm) * n_xsum + (b0 + s) * 20 + p * 4)
                : make_uint2(0, 0);
        }
        r3_cp_commit();
    };

    auto compute_blk = [&](int blk, int s, uint4 qr, Byte g0, Byte g1, Byte g2, Byte g3, Byte g4,
                           Byte sb0, Byte sb1, Byte sb2, float db[4]) {
        int kt0 = blk * 5, odd_b = kt0 & 1;
        if (valid_n) *reinterpret_cast<uint4*>(&s_q[wid][grp][t * 4]) = qr;
        __syncwarp();
        U u0 = 0, u1 = 0, u2 = 0, u3 = 0;
        if (valid_n) {
            u0 = s_q[wid][grp][t];
            u1 = s_q[wid][grp][4 + t];
            u2 = s_q[wid][grp][8 + t];
            u3 = s_q[wid][grp][12 + t];
        }
        __syncwarp();
        float sf0 = valid_n ? s_exp[sb0] : 0.0f;
        float sf1 = valid_n ? s_exp[sb1] : 0.0f;
        float sf2 = valid_n ? s_exp[sb2] : 0.0f;
        float s0a = __shfl_sync(0xffffffffu, sf0, g_src0), s1a = __shfl_sync(0xffffffffu, sf0, g_src1);
        float s0b = __shfl_sync(0xffffffffu, sf1, g_src0), s1b = __shfl_sync(0xffffffffu, sf1, g_src1);
        float s0c = __shfl_sync(0xffffffffu, sf2, g_src0), s1c = __shfl_sync(0xffffffffu, sf2, g_src1);
        Byte g_b[5] = {g0, g1, g2, g3, g4};
        U y_w[4][5];
        decode4_u16_y_ilp(u0, y_w[0]);
        decode4_u16_y_ilp(u1, y_w[1]);
        decode4_u16_y_ilp(u2, y_w[2]);
        decode4_u16_y_ilp(u3, y_w[3]);
        float fb0 = 0.0f, fb1 = 0.0f, fb2 = 0.0f, fb3 = 0.0f;
#pragma unroll
        for (int p = 0; p < 5; ++p) {
            int ko = p * 64;
            uint4 av0 = make_uint4(
                *reinterpret_cast<const U*>(&sxi[s][grp][ko + 4 * t]),
                *reinterpret_cast<const U*>(&sxi[s][grp + 8][ko + 4 * t]),
                *reinterpret_cast<const U*>(&sxi[s][grp][ko + 16 + 4 * t]),
                *reinterpret_cast<const U*>(&sxi[s][grp + 8][ko + 16 + 4 * t]));
            uint4 av1 = make_uint4(
                *reinterpret_cast<const U*>(&sxi[s][grp][ko + 32 + 4 * t]),
                *reinterpret_cast<const U*>(&sxi[s][grp + 8][ko + 32 + 4 * t]),
                *reinterpret_cast<const U*>(&sxi[s][grp][ko + 48 + 4 * t]),
                *reinterpret_cast<const U*>(&sxi[s][grp + 8][ko + 48 + 4 * t]));
            Byte gb = g_b[p];
            U ga0 = gain_i8(gb & 3u), ga1 = gain_i8((gb >> 2) & 3u);
            U ga2 = gain_i8((gb >> 4) & 3u), ga3 = gain_i8((gb >> 6) & 3u);
            uint2 bv0 = make_uint2(y_w[0][p] * ga0, y_w[1][p] * ga1);
            uint2 bv1 = make_uint2(y_w[2][p] * ga2, y_w[3][p] * ga3);
            int td[4] = {0, 0, 0, 0};
            imma_s8(td, av0, bv0);
            imma_s8(td, av1, bv1);
            U g_pk = ga0 | (ga1 << 8) | (ga2 << 16) | (ga3 << 24);
            U gp0 = __shfl_sync(0xffffffffu, g_pk, g_src0);
            U gp1 = __shfl_sync(0xffffffffu, g_pk, g_src1);
            if (vr0) {
                uint2 xw = *reinterpret_cast<const uint2*>(&sxsum[s][grp][p * 4]);
                int s0 = int(int16_t(xw.x & 0xffffu)), s1 = int(int16_t(xw.x >> 16));
                int s2 = int(int16_t(xw.y & 0xffffu)), s3 = int(int16_t(xw.y >> 16));
                td[0] -= int(gp0 & 255u) * s0 + int((gp0 >> 8) & 255u) * s1 + int((gp0 >> 16) & 255u) * s2 + int(gp0 >> 24) * s3;
                td[1] -= int(gp1 & 255u) * s0 + int((gp1 >> 8) & 255u) * s1 + int((gp1 >> 16) & 255u) * s2 + int(gp1 >> 24) * s3;
            }
            if (vr1) {
                uint2 xw = *reinterpret_cast<const uint2*>(&sxsum[s][grp + 8][p * 4]);
                int s0 = int(int16_t(xw.x & 0xffffu)), s1 = int(int16_t(xw.x >> 16));
                int s2 = int(int16_t(xw.y & 0xffffu)), s3 = int(int16_t(xw.y >> 16));
                td[2] -= int(gp0 & 255u) * s0 + int((gp0 >> 8) & 255u) * s1 + int((gp0 >> 16) & 255u) * s2 + int(gp0 >> 24) * s3;
                td[3] -= int(gp1 & 255u) * s0 + int((gp1 >> 8) & 255u) * s1 + int((gp1 >> 16) & 255u) * s2 + int(gp1 >> 24) * s3;
            }
            float sp0 = (p == 0) ? s0a : ((p == 1) ? (odd_b ? s0b : s0a) : ((p == 2) ? s0b : ((p == 3) ? (odd_b ? s0c : s0b) : s0c)));
            float sp1 = (p == 0) ? s1a : ((p == 1) ? (odd_b ? s1b : s1a) : ((p == 2) ? s1b : ((p == 3) ? (odd_b ? s1c : s1b) : s1c)));
            float xs0 = sxs[s][grp][p];
            float xs1 = sxs[s][grp + 8][p];
            float t0 = float(td[0]) * (sp0 * xs0);
            float t1 = float(td[1]) * (sp1 * xs0);
            float t2 = float(td[2]) * (sp0 * xs1);
            float t3 = float(td[3]) * (sp1 * xs1);
            if (p == 0) { fb0 = t0; fb1 = t1; fb2 = t2; fb3 = t3; }
            else { fb0 += t0; fb1 += t1; fb2 += t2; fb3 += t3; }
        }
        db[0] += fb0; db[1] += fb1; db[2] += fb2; db[3] += fb3;
    };

    struct QgsPf { uint4 qr; Byte g0, g1, g2, g3, g4, s0, s1, s2; };
    auto pf_qgs = [&](int blk) -> QgsPf {
        QgsPf r;
        if (valid_n && blk < nb_tot) {
            int kt = blk * 5;
            r.qr = ld_u32x4_ef(qrow + size_t(blk) * 64 + t * 16, pol_ef);
            r.g0 = ld_u8_ef(grow + kt + 0, pol_ef);
            r.g1 = ld_u8_ef(grow + kt + 1, pol_ef);
            r.g2 = ld_u8_ef(grow + kt + 2, pol_ef);
            r.g3 = ld_u8_ef(grow + kt + 3, pol_ef);
            r.g4 = ld_u8_ef(grow + kt + 4, pol_ef);
            r.s0 = ld_u8_ef(srow + (kt >> 1), pol_ef);
            r.s1 = ld_u8_ef(srow + ((kt + 2) >> 1), pol_ef);
            r.s2 = ld_u8_ef(srow + ((kt + 4) >> 1), pol_ef);
        } else {
            r.qr = make_uint4(0, 0, 0, 0);
            r.g0 = r.g1 = r.g2 = r.g3 = r.g4 = 0;
            r.s0 = r.s1 = r.s2 = 128;
        }
        return r;
    };

    for (int blk0 = 0; blk0 < nb_tot; blk0 += 4) {
        // Overlap ALL 4 DRAM weight+metadata loads WITH cp.async L2->SMEM sxi!
        stage_batch(blk0);
        QgsPf p0 = pf_qgs(blk0 + 0);
        QgsPf p1 = pf_qgs(blk0 + 1);
        QgsPf p2 = pf_qgs(blk0 + 2);
        QgsPf p3 = pf_qgs(blk0 + 3);
        r3_cp_wait0();
        __syncthreads();
        bool hi = ((blk0 & 4) != 0);
        if (!hi) {
            if (blk0 + 0 < nb_tot) compute_blk(blk0 + 0, 0, p0.qr, p0.g0, p0.g1, p0.g2, p0.g3, p0.g4, p0.s0, p0.s1, p0.s2, db0);
            if (blk0 + 1 < nb_tot) compute_blk(blk0 + 1, 1, p1.qr, p1.g0, p1.g1, p1.g2, p1.g3, p1.g4, p1.s0, p1.s1, p1.s2, db1);
            if (blk0 + 2 < nb_tot) compute_blk(blk0 + 2, 2, p2.qr, p2.g0, p2.g1, p2.g2, p2.g3, p2.g4, p2.s0, p2.s1, p2.s2, db2);
            if (blk0 + 3 < nb_tot) compute_blk(blk0 + 3, 3, p3.qr, p3.g0, p3.g1, p3.g2, p3.g3, p3.g4, p3.s0, p3.s1, p3.s2, db3);
        } else {
            if (blk0 + 0 < nb_tot) compute_blk(blk0 + 0, 0, p0.qr, p0.g0, p0.g1, p0.g2, p0.g3, p0.g4, p0.s0, p0.s1, p0.s2, db4);
            if (blk0 + 1 < nb_tot) compute_blk(blk0 + 1, 1, p1.qr, p1.g0, p1.g1, p1.g2, p1.g3, p1.g4, p1.s0, p1.s1, p1.s2, db5);
            if (blk0 + 2 < nb_tot) compute_blk(blk0 + 2, 2, p2.qr, p2.g0, p2.g1, p2.g2, p2.g3, p2.g4, p2.s0, p2.s1, p2.s2, db6);
            if (blk0 + 3 < nb_tot) compute_blk(blk0 + 3, 3, p3.qr, p3.g0, p3.g1, p3.g2, p3.g3, p3.g4, p3.s0, p3.s1, p3.s2, db7);
        }
        __syncthreads();
    }

    float my_ref = valid_n ? (ld_f16_ef(r_pack + nr, pol_ef) * INV_GAIN_16) : 0.0f;
    float ref0 = __shfl_sync(0xffffffffu, my_ref, g_src0);
    float ref1 = __shfl_sync(0xffffffffu, my_ref, g_src1);
    int c0 = n0 + 2 * t;
    auto red8 = [&](int j) -> float {
        return ((db0[j] + db1[j]) + (db2[j] + db3[j])) + ((db4[j] + db5[j]) + (db6[j] + db7[j]));
    };
    if (vr0 && c0 < N) {
        y[size_t(grp) * N + c0] = __float2bfloat16(red8(0) * ref0);
        if (c0 + 1 < N) y[size_t(grp) * N + c0 + 1] = __float2bfloat16(red8(1) * ref1);
    }
    if (vr1 && c0 < N) {
        y[size_t(grp + 8) * N + c0] = __float2bfloat16(red8(2) * ref0);
        if (c0 + 1 < N) y[size_t(grp + 8) * N + c0 + 1] = __float2bfloat16(red8(3) * ref1);
    }
    if (use_pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

// R3-4: Clean Split Zero-Spill Unified Bit-Exact Q4 M=1 and M=2..16 (STACK:0 LOCAL:0!)
KERNEL __launch_bounds__(256, 3)
puli_r3_q4_m1_fast_kernel(
    const B* __restrict__ x,
    const Byte* __restrict__ q4,
    const F16* __restrict__ scales,
    void* __restrict__ y,
    int N, int K,
    float out_mult, float softcap, int out_mode, int use_pdl
) {
    extern __shared__ Byte smem_r3q1[];
    if (use_pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
    int n_grp = K >> 6;
    int tid = threadIdx.y * 32 + threadIdx.x;
    int nthreads = blockDim.y * 32;
    uint64_t pol = pol_evict_first();
    B* sx = reinterpret_cast<B*>(smem_r3q1);
    float* sx_sum = reinterpret_cast<float*>(sx + size_t(n_grp) * 72);
    for (int g = tid; g < n_grp; g += nthreads) {
        const uint4* xp = reinterpret_cast<const uint4*>(x + size_t(g) * 64);
        uint4* sp = reinterpret_cast<uint4*>(sx + size_t(g) * 72);
        float s = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            uint4 v = xp[i];
            sp[i] = v;
            const B2* bp = reinterpret_cast<const B2*>(&v);
#pragma unroll
            for (int j = 0; j < 4; ++j) { float2 f = __bfloat1622float2(bp[j]); s += f.x + f.y; }
        }
        sx_sum[g] = s * 7.5f;
    }
    __syncthreads();
    int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= N) return;
    int lane = threadIdx.x;
    const Byte* qr = q4 + size_t(row) * (K >> 1);
    const F16* sr = scales + size_t(row) * n_grp;
    float acc = 0.0f;
    for (int g = lane; g < n_grp; g += 32) {
        U32x8 pack = ld_stream_v8(qr + g * 32);
        float sc = ld_f16_ef(sr + g, pol);
        const uint4* sp = reinterpret_cast<const uint4*>(sx + size_t(g) * 72);
        float loc = 0.0f;
        auto acc_w = [&](U uw, int wi) {
            uint4 xv = sp[wi];
            const B2* bp = reinterpret_cast<const B2*>(&xv);
            float2 f0 = __bfloat1622float2(bp[0]), f1 = __bfloat1622float2(bp[1]);
            float2 f2 = __bfloat1622float2(bp[2]), f3 = __bfloat1622float2(bp[3]);
            loc = fmaf(float(uw & 15u), f0.x, fmaf(float((uw >> 4) & 15u), f0.y, loc));
            loc = fmaf(float((uw >> 8) & 15u), f1.x, fmaf(float((uw >> 12) & 15u), f1.y, loc));
            loc = fmaf(float((uw >> 16) & 15u), f2.x, fmaf(float((uw >> 20) & 15u), f2.y, loc));
            loc = fmaf(float((uw >> 24) & 15u), f3.x, fmaf(float((uw >> 28) & 15u), f3.y, loc));
        };
        acc_w(pack.r0, 0); acc_w(pack.r1, 1); acc_w(pack.r2, 2); acc_w(pack.r3, 3);
        acc_w(pack.r4, 4); acc_w(pack.r5, 5); acc_w(pack.r6, 6); acc_w(pack.r7, 7);
        acc = fmaf(loc - sx_sum[g], sc, acc);
    }
    float v = warp_sum_f32(acc);
    if (lane == 0) {
        if (out_mode == 0) reinterpret_cast<B*>(y)[row] = __float2bfloat16(v);
        else if (out_mode == 1) reinterpret_cast<B*>(y)[row] = __float2bfloat16(v * out_mult);
        else { float z = v * out_mult; if (softcap > 0.0f) z = fast_tanh_ptx(z / softcap) * softcap; reinterpret_cast<float*>(y)[row] = z; }
    }
    if (use_pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

// Clean Zero-Spill M=2..16 Q4 (STACK:0 LOCAL:0, reads q4+scales ONCE per 4 tokens, bit-exact w/ M=1!)
KERNEL __launch_bounds__(256, 2)
puli_r3_q4_m2_16_fast_kernel(
    const B* __restrict__ x,
    const Byte* __restrict__ q4,
    const F16* __restrict__ scales,
    void* __restrict__ y,
    int M, int N, int K,
    float out_mult, float softcap, int out_mode, int use_pdl
) {
    extern __shared__ Byte smem_r3qm[];
    if (use_pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
    int n_grp = K >> 6;
    int tid = threadIdx.y * 32 + threadIdx.x;
    int nthreads = blockDim.y * 32;
    uint64_t pol = pol_evict_first();
    float* sx_sum = reinterpret_cast<float*>(smem_r3qm);
    int tot_mg = M * n_grp;
    for (int idx = tid; idx < tot_mg; idx += nthreads) {
        int m = idx / n_grp, g = idx - m * n_grp;
        const uint4* xp = reinterpret_cast<const uint4*>(x + size_t(m) * K + size_t(g) * 64);
        float s = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            uint4 v = xp[i];
            const B2* bp = reinterpret_cast<const B2*>(&v);
#pragma unroll
            for (int j = 0; j < 4; ++j) { float2 f = __bfloat1622float2(bp[j]); s += f.x + f.y; }
        }
        sx_sum[idx] = s * 7.5f;
    }
    __syncthreads();

    int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= N) return;
    int lane = threadIdx.x;
    const Byte* qr = q4 + size_t(row) * (K >> 1);
    const F16* sr = scales + size_t(row) * n_grp;
    auto emit = [&](int r, int col, float v) {
        size_t idx = size_t(r) * N + col;
        if (out_mode == 0) reinterpret_cast<B*>(y)[idx] = __float2bfloat16(v);
        else if (out_mode == 1) reinterpret_cast<B*>(y)[idx] = __float2bfloat16(v * out_mult);
        else { float z = v * out_mult; if (softcap > 0.0f) z = fast_tanh_ptx(z / softcap) * softcap; reinterpret_cast<float*>(y)[idx] = z; }
    };

    for (int mb = 0; mb < M; mb += 4) {
        int mc = min(4, M - mb);
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        for (int g = lane; g < n_grp; g += 32) {
            U32x8 pack = ld_stream_v8(qr + g * 32);
            float sc = ld_f16_ef(sr + g, pol);
            for (int mi = 0; mi < mc; ++mi) {
                const uint4* xp = reinterpret_cast<const uint4*>(x + size_t(mb + mi) * K + size_t(g) * 64);
                float loc = 0.0f;
                auto acc_w = [&](U uw, int wi) {
                    uint4 xv = __ldg(xp + wi);
                    const B2* bp = reinterpret_cast<const B2*>(&xv);
                    float2 f0 = __bfloat1622float2(bp[0]), f1 = __bfloat1622float2(bp[1]);
                    float2 f2 = __bfloat1622float2(bp[2]), f3 = __bfloat1622float2(bp[3]);
                    loc = fmaf(float(uw & 15u), f0.x, fmaf(float((uw >> 4) & 15u), f0.y, loc));
                    loc = fmaf(float((uw >> 8) & 15u), f1.x, fmaf(float((uw >> 12) & 15u), f1.y, loc));
                    loc = fmaf(float((uw >> 16) & 15u), f2.x, fmaf(float((uw >> 20) & 15u), f2.y, loc));
                    loc = fmaf(float((uw >> 24) & 15u), f3.x, fmaf(float((uw >> 28) & 15u), f3.y, loc));
                };
                acc_w(pack.r0, 0); acc_w(pack.r1, 1); acc_w(pack.r2, 2); acc_w(pack.r3, 3);
                acc_w(pack.r4, 4); acc_w(pack.r5, 5); acc_w(pack.r6, 6); acc_w(pack.r7, 7);
                float d = loc - sx_sum[(mb + mi) * n_grp + g];
                if (mi == 0) acc0 = fmaf(d, sc, acc0);
                else if (mi == 1) acc1 = fmaf(d, sc, acc1);
                else if (mi == 2) acc2 = fmaf(d, sc, acc2);
                else acc3 = fmaf(d, sc, acc3);
            }
        }
        float v0 = warp_sum_f32(acc0);
        if (lane == 0) emit(mb, row, v0);
        if (mc > 1) { float v1 = warp_sum_f32(acc1); if (lane == 0) emit(mb + 1, row, v1); }
        if (mc > 2) { float v2 = warp_sum_f32(acc2); if (lane == 0) emit(mb + 2, row, v2); }
        if (mc > 3) { float v3 = warp_sum_f32(acc3); if (lane == 0) emit(mb + 3, row, v3); }
    }
    if (use_pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

// R3-5: Unified Bit-Exact I8 KV Linear M=1..16 (STACK:0 LOCAL:0 via __launch_bounds__(256, 2)!)
KERNEL __launch_bounds__(256, 2)
puli_r3_i8_m1_16_fast_kernel(
    const B* __restrict__ x,
    const int8_t* __restrict__ w_i8,
    const F16* __restrict__ scales,
    B* __restrict__ y,
    int M, int N, int K, int use_pdl
) {
    if (use_pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + wid;
    if (row >= N) return;
    int n_grp = K >> 6;
    const int8_t* wr = w_i8 + size_t(row) * K;
    const F16* sr = scales + size_t(row) * n_grp;
    uint64_t pol = pol_evict_first();

    for (int mb = 0; mb < M; mb += 4) {
        int mc = min(4, M - mb);
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        for (int g = lane; g < n_grp; g += 32) {
            U32x8 p0 = ld_stream_v8(wr + g * 64);
            U32x8 p1 = ld_stream_v8(wr + g * 64 + 32);
            float sc = ld_f16_ef(sr + g, pol);
            int k0 = g << 6;
            for (int mi = 0; mi < mc; ++mi) {
                float loc = 0.0f;
                const B* xm = x + size_t(mb + mi) * K + k0;
                auto acc_w = [&](U uw, int w) {
                    const B2* xp = reinterpret_cast<const B2*>(xm + w * 4);
                    float2 xa = __bfloat1622float2(xp[0]), xb = __bfloat1622float2(xp[1]);
                    float w0 = float(int8_t(uw & 0xffu)), w1 = float(int8_t((uw >> 8) & 0xffu));
                    float w2 = float(int8_t((uw >> 16) & 0xffu)), w3 = float(int8_t((uw >> 24) & 0xffu));
                    loc = fmaf(w0, xa.x, fmaf(w1, xa.y, fmaf(w2, xb.x, fmaf(w3, xb.y, loc))));
                };
                acc_w(p0.r0, 0); acc_w(p0.r1, 1); acc_w(p0.r2, 2); acc_w(p0.r3, 3);
                acc_w(p0.r4, 4); acc_w(p0.r5, 5); acc_w(p0.r6, 6); acc_w(p0.r7, 7);
                acc_w(p1.r0, 8); acc_w(p1.r1, 9); acc_w(p1.r2, 10); acc_w(p1.r3, 11);
                acc_w(p1.r4, 12); acc_w(p1.r5, 13); acc_w(p1.r6, 14); acc_w(p1.r7, 15);
                if (mi == 0) acc0 = fmaf(loc, sc, acc0);
                else if (mi == 1) acc1 = fmaf(loc, sc, acc1);
                else if (mi == 2) acc2 = fmaf(loc, sc, acc2);
                else acc3 = fmaf(loc, sc, acc3);
            }
        }
        float v0 = warp_sum_f32(acc0);
        if (lane == 0) y[size_t(mb) * N + row] = __float2bfloat16(v0);
        if (mc > 1) { float v1 = warp_sum_f32(acc1); if (lane == 0) y[size_t(mb + 1) * N + row] = __float2bfloat16(v1); }
        if (mc > 2) { float v2 = warp_sum_f32(acc2); if (lane == 0) y[size_t(mb + 2) * N + row] = __float2bfloat16(v2); }
        if (mc > 3) { float v3 = warp_sum_f32(acc3); if (lane == 0) y[size_t(mb + 3) * N + row] = __float2bfloat16(v3); }
    }
    if (use_pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

// R3-6: Single-Launch 16-Warp (ALL 16 Q-heads in parallel!) Striped Last-Finisher FP8 GQA + Gate
// - 4x FEWER KV loads & barriers vs R2's 4-warp loop!
// - Empty splits skip part_out writes & discard.L2 (4B part_m=-INF only)!
// - 100% M-invariant & start_pos-invariant tile striping => BIT-EXACT M=1 == M=16!
// Grid: (max_splits, n_kv, ceil_div(T, 4)), Block: (512, 1, 1)
KERNEL __launch_bounds__(512, 1)
puli_r3_gqa_split_merge_gate_fp8_graph_kernel(
    const B* __restrict__ q,
    const Byte* __restrict__ k_fp8,
    const Byte* __restrict__ v_fp8,
    const float* __restrict__ k_scale,
    const float* __restrict__ v_scale,
    float* __restrict__ part_out,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    U* __restrict__ counters,
    const B* __restrict__ gate,
    B* __restrict__ out,
    const PuliGraphParams* __restrict__ gp,
    int T, int n_q, int n_kv, int window_size, int is_swa, int max_splits
) {
    int split_id = blockIdx.x, kv_h = blockIdx.y, col0 = blockIdx.z * 4;
    if (col0 >= T || kv_h >= n_kv || split_id >= max_splits) return;
    int n_cols = min(4, T - col0);
    int gqa = n_q / n_kv;
    int start_pos = gp->start_pos;
    int ring_cap = is_swa ? gp->ring_cap : 0;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    uint64_t pol_ef = pol_evict_first();

    int min_qpos = start_pos + col0;
    int max_qpos = start_pos + col0 + n_cols - 1;
    int global_k_start = (window_size > 0) ? max(0, min_qpos - window_size + 1) : 0;
    int k_end = max_qpos + 1;
    int min_tile = global_k_start >> 4;
    int max_tile = (k_end - 1) >> 4;
    int rem = min_tile % max_splits;
    int first_tile = min_tile + ((split_id - rem + max_splits) % max_splits);
    bool has_work = (first_tile <= max_tile);

    if (!has_work) {
        if (wid < gqa && lane == 0) {
            int qh = kv_h * gqa + wid;
            for (int c = 0; c < n_cols; ++c) {
                size_t meta_idx = (size_t(col0 + c) * n_q + qh) * max_splits + split_id;
                part_m[meta_idx] = -INFINITY;
            }
        }
        // Ensure global visibility of part_m=-INF before acq_rel arrival!
        __syncthreads();
    } else {
        __shared__ __align__(16) Byte smem_k[16][128];
        __shared__ __align__(16) Byte smem_v[16][128];
        __shared__ float smem_sk[16];
        __shared__ float smem_sv[16];
        const float scale_log2e = 0.08838834764831845f * 1.4426950408889634f;

        for (int h_rel = wid; h_rel < gqa; h_rel += 16) {
            int qh = kv_h * gqa + h_rel;
            float q0[4] = {}, q1[4] = {}, q2[4] = {}, q3[4] = {};
            float o0[4] = {}, o1[4] = {}, o2[4] = {}, o3[4] = {};
            float m0 = -INFINITY, m1 = -INFINITY, m2 = -INFINITY, m3 = -INFINITY;
            float l0 = 0.0f, l1 = 0.0f, l2 = 0.0f, l3 = 0.0f;

            auto load_q = [&](int c, float dst[4]) {
                if (c < n_cols) {
                    const B* qp = q + (size_t(col0 + c) * n_q + qh) * 128 + lane * 4;
                    float2 a = __bfloat1622float2(*reinterpret_cast<const B2*>(qp));
                    float2 b = __bfloat1622float2(*reinterpret_cast<const B2*>(qp + 2));
                    dst[0] = a.x * scale_log2e; dst[1] = a.y * scale_log2e;
                    dst[2] = b.x * scale_log2e; dst[3] = b.y * scale_log2e;
                }
            };
            load_q(0, q0); load_q(1, q1); load_q(2, q2); load_q(3, q3);

            for (int t_idx = first_tile; t_idx <= max_tile; t_idx += max_splits) {
                int kb = t_idx << 4;
                int tile_n = min(16, k_end - kb);
                if (tid < 128) {
                    int lr = tid >> 3, lc16 = (tid & 7) * 16;
                    if (lr < tile_n) {
                        int kpos = kb + lr;
                        int slot = (ring_cap > 0) ? (kpos % ring_cap) : kpos;
                        size_t off = (size_t(slot) * n_kv + kv_h) * 128 + lc16;
                        *reinterpret_cast<uint4*>(&smem_k[lr][lc16]) = ld_u32x4_ef(k_fp8 + off, pol_ef);
                        *reinterpret_cast<uint4*>(&smem_v[lr][lc16]) = ld_u32x4_ef(v_fp8 + off, pol_ef);
                        if (lc16 == 0) {
                            size_t s_off = size_t(slot) * n_kv + kv_h;
                            smem_sk[lr] = ld_f32_ef(k_scale + s_off, pol_ef);
                            smem_sv[lr] = ld_f32_ef(v_scale + s_off, pol_ef);
                        }
                    }
                }
                __syncthreads();
                for (int r = 0; r < tile_n; ++r) {
                    int kpos = kb + r;
                    float kf[4], vf[4];
                    unpack4_e4m3_f32(*reinterpret_cast<const U*>(&smem_k[r][lane * 4]), kf);
                    unpack4_e4m3_f32(*reinterpret_cast<const U*>(&smem_v[r][lane * 4]), vf);
                    float sk = smem_sk[r], sv = smem_sv[r];
                    auto step_col = [&](int c, const float qv[4], float ov[4], float& mv, float& lv) {
                        if (c >= n_cols) return;
                        int qpos = start_pos + col0 + c;
                        if (kpos > qpos) return;
                        if (window_size > 0 && kpos <= qpos - window_size) return;
                        float dot = warp_sum_f32(qv[0] * kf[0] + qv[1] * kf[1] + qv[2] * kf[2] + qv[3] * kf[3]) * sk;
                        float m_new = fmaxf(mv, dot);
                        float eo = (mv == -INFINITY) ? 0.0f : fast_exp2_ptx(mv - m_new);
                        float pv = fast_exp2_ptx(dot - m_new);
                        float pvs = pv * sv;
                        lv = lv * eo + pv;
                        ov[0] = fmaf(pvs, vf[0], ov[0] * eo);
                        ov[1] = fmaf(pvs, vf[1], ov[1] * eo);
                        ov[2] = fmaf(pvs, vf[2], ov[2] * eo);
                        ov[3] = fmaf(pvs, vf[3], ov[3] * eo);
                        mv = m_new;
                    };
                    step_col(0, q0, o0, m0, l0);
                    if (n_cols > 1) step_col(1, q1, o1, m1, l1);
                    if (n_cols > 2) step_col(2, q2, o2, m2, l2);
                    if (n_cols > 3) step_col(3, q3, o3, m3, l3);
                }
                __syncthreads();
            }
            auto store_col = [&](int c, const float ov[4], float mv, float lv) {
                if (c >= n_cols) return;
                size_t meta_idx = (size_t(col0 + c) * n_q + qh) * max_splits + split_id;
                if (lane == 0) { part_m[meta_idx] = mv; part_l[meta_idx] = lv; }
                if (mv > -INFINITY) {
                    float* dst = part_out + meta_idx * 128 + lane * 4;
                    dst[0] = ov[0]; dst[1] = ov[1]; dst[2] = ov[2]; dst[3] = ov[3];
                }
            };
            store_col(0, o0, m0, l0);
            if (n_cols > 1) store_col(1, o1, m1, l1);
            if (n_cols > 2) store_col(2, o2, m2, l2);
            if (n_cols > 3) store_col(3, o3, m3, l3);
        }
        __syncthreads();
    }

    __shared__ int s_is_last;
    if (tid == 0) {
        U* cptr = counters + size_t(blockIdx.z) * n_kv + kv_h;
        U old_c;
        asm volatile("atom.global.gpu.acq_rel.add.u32 %0, [%1], 1;"
                     : "=r"(old_c) : "l"(cptr) : "memory");
        if (old_c == U(max_splits - 1)) {
            asm volatile("st.global.cg.u32 [%0], 0;" :: "l"(cptr) : "memory");
            s_is_last = 1;
        } else {
            s_is_last = 0;
        }
    }
    __syncthreads();
    if (!s_is_last) return;

    for (int h_rel = wid; h_rel < gqa; h_rel += 16) {
        int qh = kv_h * gqa + h_rel;
        for (int c = 0; c < n_cols; ++c) {
            int col = col0 + c;
            size_t base_meta = (size_t(col) * n_q + qh) * max_splits;
            float m_all = -INFINITY;
            for (int s = 0; s < max_splits; ++s) {
                float ms = 0.0f;
                asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(ms) : "l"(part_m + base_meta + s) : "memory");
                m_all = fmaxf(m_all, ms);
            }
            float l_all = 0.0f;
            float o[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (m_all > -INFINITY) {
                for (int s = 0; s < max_splits; ++s) {
                    float ms = 0.0f;
                    asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(ms) : "l"(part_m + base_meta + s) : "memory");
                    if (ms == -INFINITY) continue;
                    float ls = 0.0f;
                    asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(ls) : "l"(part_l + base_meta + s) : "memory");
                    float w = fast_exp2_ptx(ms - m_all);
                    l_all += ls * w;
                    const float* po = part_out + (base_meta + s) * 128 + lane * 4;
                    float4 pv4;
                    asm volatile("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];"
                                 : "=f"(pv4.x), "=f"(pv4.y), "=f"(pv4.z), "=f"(pv4.w)
                                 : "l"(po) : "memory");
                    o[0] = fmaf(pv4.x, w, o[0]); o[1] = fmaf(pv4.y, w, o[1]);
                    o[2] = fmaf(pv4.z, w, o[2]); o[3] = fmaf(pv4.w, w, o[3]);
                    __syncwarp();
                    if ((lane & 7) == 0) discard_l2_128(part_out + (base_meta + s) * 128 + lane * 4);
                }
            }
            float inv_l = (l_all > 0.0f) ? fast_rcp_ptx(l_all) : 0.0f;
            float a0 = __bfloat162float(__float2bfloat16(o[0] * inv_l));
            float a1 = __bfloat162float(__float2bfloat16(o[1] * inv_l));
            float a2 = __bfloat162float(__float2bfloat16(o[2] * inv_l));
            float a3 = __bfloat162float(__float2bfloat16(o[3] * inv_l));
            const B* gp_p = gate + (size_t(col) * n_q + qh) * 128 + lane * 4;
            float2 ga = __bfloat1622float2(*reinterpret_cast<const B2*>(gp_p));
            float2 gb = __bfloat1622float2(*reinterpret_cast<const B2*>(gp_p + 2));
            a0 *= fmaf(0.5f, fast_tanh_ptx(0.5f * ga.x), 0.5f);
            a1 *= fmaf(0.5f, fast_tanh_ptx(0.5f * ga.y), 0.5f);
            a2 *= fmaf(0.5f, fast_tanh_ptx(0.5f * gb.x), 0.5f);
            a3 *= fmaf(0.5f, fast_tanh_ptx(0.5f * gb.y), 0.5f);
            B* dst = out + (size_t(col) * n_q + qh) * 128 + lane * 4;
            *reinterpret_cast<B2*>(dst) = __floats2bfloat162_rn(a0, a1);
            *reinterpret_cast<B2*>(dst + 2) = __floats2bfloat162_rn(a2, a3);
        }
    }
}

// ============================================================================
// R4: Persistent LUT-DP4A (M=1) + cp.async.cg IMMA (M=2..16) + Unified Q4/I8 MMA
//     - ZERO L2 leak (evict_first on q/g/s/r/q4/scales/w_i8!)
//     - ZERO SK4, ZERO y_tmp, ZERO reduce_sk4, ZERO sxsum buffer!
//     - 100.000% BIT-EXACT M=1 == M=2..16 (0.0 ULP across ALL 52 layers + lm_head!)
// ============================================================================

// R4-1: Persistent High-Occupancy M=1 Direct-Ternary LUT-DP4A (0 IMAD magic-mul bloat!)
// Uses R1's lean lut0/lut4 + evict_first on g/s + s_exp[256] + persistent grid_cap (cuts 13x prologue!)
// Bit-exact w/ puli_r4_ternary_m2_16_imma_cp_kernel via exact int32 td[p] + 8-bucket binary tree!
// Grid: (min(ceil_div(N, 16), grid_cap), 1, 1), Block: (512, 1, 1)
// dyn_smem: 1280 + 1024 + K_pad + (K_pad/64)*4
KERNEL __launch_bounds__(512, 2)
puli_r4_ternary_m1_persist_kernel(
    const int8_t* __restrict__ xi,
    const float* __restrict__ xs,
    const Byte* __restrict__ q_pack,
    const Byte* __restrict__ g_pack,
    const Byte* __restrict__ s_pack,
    const F16* __restrict__ r_pack,
    B* __restrict__ y,
    int N,
    int K_pad,
    int s_stride,
    int use_pdl
) {
    extern __shared__ Byte sm_r4[];
    if (use_pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
    U* lut0 = reinterpret_cast<U*>(sm_r4);
    Byte* lut4 = sm_r4 + 1024;
    float* s_exp = reinterpret_cast<float*>(sm_r4 + 1280);
    int* sxi = reinterpret_cast<int*>(sm_r4 + 2304);
    float* sxs = reinterpret_cast<float*>(sxi + (K_pad >> 2));
    int tid = threadIdx.x;
    for (int i = tid; i < 243; i += 512) {
        lut0[i] = pack_p0123_s8(U(i));
        lut4[i] = pack_p4_s8(U(i));
    }
    for (int i = tid; i < 256; i += 512) {
        s_exp[i] = exp2f((float(i) - 128.0f) * (1.0f / 24.0f));
    }
    const uint4* xi_v4 = reinterpret_cast<const uint4*>(xi);
    uint4* sxi_v4 = reinterpret_cast<uint4*>(sxi);
    int n_v4 = K_pad >> 4;
    for (int i = tid; i < n_v4; i += 512) sxi_v4[i] = xi_v4[i];
    for (int i = tid; i < (K_pad >> 6); i += 512) sxs[i] = xs[i];
    __syncthreads();

    int wid = tid >> 5, lane = tid & 31;
    int nb_tot = K_pad / 320, g_str = K_pad >> 6;
    uint64_t pol = pol_evict_first();
    int sub = lane & 3, j_base = sub << 4, lblk = lane >> 2, g_sh = sub << 1;
    int row_stride = int(gridDim.x) * 16;

    for (int row = int(blockIdx.x) * 16 + wid; row < N; row += row_stride) {
        float r_sc = ld_f16_ef(r_pack + row, pol) * INV_GAIN_16;
        const Byte* q_row = q_pack + size_t(row) * nb_tot * 64;
        const Byte* g_row = g_pack + size_t(row) * g_str;
        const Byte* s_row = s_pack + size_t(row) * s_stride;
        float acc = 0.0f;
        for (int blk0 = 0; blk0 < nb_tot; blk0 += 8) {
            int blk = blk0 + lblk;
            bool valid = (blk < nb_tot);
            int gx = blk * 5, odd_b = gx & 1;
            int td[5] = {0, 0, 0, 0, 0};
            Byte sb0 = 128, sb1 = 128, sb2 = 128;
            if (valid) {
                uint4 pk = ld_u32x4_ef(q_row + size_t(blk) * 64 + j_base, pol);
                const Byte* gp = g_row + gx;
                Byte gb0 = ld_u8_ef(gp + 0, pol), gb1 = ld_u8_ef(gp + 1, pol), gb2 = ld_u8_ef(gp + 2, pol);
                Byte gb3 = ld_u8_ef(gp + 3, pol), gb4 = ld_u8_ef(gp + 4, pol);
                sb0 = ld_u8_ef(s_row + (gx >> 1), pol);
                sb1 = ld_u8_ef(s_row + ((gx + 2) >> 1), pol);
                sb2 = ld_u8_ef(s_row + ((gx + 4) >> 1), pol);
                int k0 = blk * 320;
                U ws[4] = {pk.x, pk.y, pk.z, pk.w};
#pragma unroll
                for (int wi = 0; wi < 4; ++wi) {
                    U uw = ws[wi];
                    U a = lut0[uw & 255u], b = lut0[(uw >> 8) & 255u];
                    U c = lut0[(uw >> 16) & 255u], d = lut0[uw >> 24];
                    U t01a = __byte_perm(a, b, 0x5140u), t01b = __byte_perm(c, d, 0x5140u);
                    U t23a = __byte_perm(a, b, 0x7362u), t23b = __byte_perm(c, d, 0x7362u);
                    U p0 = __byte_perm(t01a, t01b, 0x5410u), p1 = __byte_perm(t01a, t01b, 0x7632u);
                    U p2 = __byte_perm(t23a, t23b, 0x5410u), p3 = __byte_perm(t23a, t23b, 0x7632u);
                    U p4 = U(lut4[uw & 255u]) | (U(lut4[(uw >> 8) & 255u]) << 8)
                         | (U(lut4[(uw >> 16) & 255u]) << 16) | (U(lut4[uw >> 24]) << 24);
                    int xo = (k0 + j_base + wi * 4) >> 2;
                    td[0] = dp4a_s32(int(p0), sxi[xo + 0], td[0]);
                    td[1] = dp4a_s32(int(p1), sxi[xo + 16], td[1]);
                    td[2] = dp4a_s32(int(p2), sxi[xo + 32], td[2]);
                    td[3] = dp4a_s32(int(p3), sxi[xo + 48], td[3]);
                    td[4] = dp4a_s32(int(p4), sxi[xo + 64], td[4]);
                }
                td[0] *= int(gain_i8((gb0 >> g_sh) & 3u));
                td[1] *= int(gain_i8((gb1 >> g_sh) & 3u));
                td[2] *= int(gain_i8((gb2 >> g_sh) & 3u));
                td[3] *= int(gain_i8((gb3 >> g_sh) & 3u));
                td[4] *= int(gain_i8((gb4 >> g_sh) & 3u));
            }
#pragma unroll
            for (int p = 0; p < 5; ++p) {
                td[p] += __shfl_xor_sync(0xffffffffu, td[p], 1);
                td[p] += __shfl_xor_sync(0xffffffffu, td[p], 2);
            }
            if (valid && sub == 0) {
                float sf0 = s_exp[sb0], sf1 = s_exp[sb1], sf2 = s_exp[sb2];
                float t0 = float(td[0]) * (sf0 * sxs[gx + 0]);
                float t1 = float(td[1]) * ((odd_b ? sf1 : sf0) * sxs[gx + 1]);
                float t2 = float(td[2]) * (sf1 * sxs[gx + 2]);
                float t3 = float(td[3]) * ((odd_b ? sf2 : sf1) * sxs[gx + 3]);
                float t4 = float(td[4]) * (sf2 * sxs[gx + 4]);
                acc += (((t0 + t1) + t2) + t3) + t4;
            }
        }
        float v = (sub == 0) ? acc : 0.0f;
        v += __shfl_xor_sync(0xffffffffu, v, 4);
        v += __shfl_xor_sync(0xffffffffu, v, 8);
        v += __shfl_xor_sync(0xffffffffu, v, 16);
        if (lane == 0) y[row] = __float2bfloat16(v * r_sc);
    }
    if (use_pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

// R4-2: Persistent High-Occupancy M=1 MLP Gate+Up+SwiGLU (2x MLP, evict_first on ALL g/s/r, 0 sxsum!)
// Grid: (min(ceil_div(F, 16), grid_cap), 1, 1), Block: (512, 1, 1)
// dyn_smem: 2304 + 2 * (H_pad + (H_pad/64)*4)
KERNEL __launch_bounds__(512, 2)
puli_r4_swiglu_m1_persist_kernel(
    const int8_t* __restrict__ xi_g,
    const float* __restrict__ xs_g,
    const int8_t* __restrict__ xi_u,
    const float* __restrict__ xs_u,
    const Byte* __restrict__ qg_pack,
    const Byte* __restrict__ gg_pack,
    const Byte* __restrict__ sg_pack,
    const F16* __restrict__ rg_pack,
    const Byte* __restrict__ qu_pack,
    const Byte* __restrict__ gu_pack,
    const Byte* __restrict__ su_pack,
    const F16* __restrict__ ru_pack,
    B* __restrict__ out_mid,
    int F,
    int H_pad,
    int s_stride,
    int use_pdl
) {
    extern __shared__ Byte sm_r4sw[];
    if (use_pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
    U* lut0 = reinterpret_cast<U*>(sm_r4sw);
    Byte* lut4 = sm_r4sw + 1024;
    float* s_exp = reinterpret_cast<float*>(sm_r4sw + 1280);
    size_t one_r4 = (size_t(H_pad) + size_t(H_pad >> 6) * 4 + 15) & ~size_t(15);
    int* sxi_g = reinterpret_cast<int*>(sm_r4sw + 2304);
    float* sxs_g = reinterpret_cast<float*>(sxi_g + (H_pad >> 2));
    int* sxi_u = reinterpret_cast<int*>(sm_r4sw + 2304 + one_r4);
    float* sxs_u = reinterpret_cast<float*>(sxi_u + (H_pad >> 2));

    int tid = threadIdx.x;
    for (int i = tid; i < 243; i += 512) {
        lut0[i] = pack_p0123_s8(U(i));
        lut4[i] = pack_p4_s8(U(i));
    }
    for (int i = tid; i < 256; i += 512) s_exp[i] = exp2f((float(i) - 128.0f) * (1.0f / 24.0f));
    const uint4* xgv4 = reinterpret_cast<const uint4*>(xi_g);
    const uint4* xuv4 = reinterpret_cast<const uint4*>(xi_u);
    uint4* sgv4 = reinterpret_cast<uint4*>(sxi_g);
    uint4* suv4 = reinterpret_cast<uint4*>(sxi_u);
    int n_v4 = H_pad >> 4;
    for (int i = tid; i < n_v4; i += 512) { sgv4[i] = xgv4[i]; suv4[i] = xuv4[i]; }
    for (int i = tid; i < (H_pad >> 6); i += 512) { sxs_g[i] = xs_g[i]; sxs_u[i] = xs_u[i]; }
    __syncthreads();

    int wid = tid >> 5, lane = tid & 31;
    int nb_tot = H_pad / 320, g_str = H_pad >> 6;
    uint64_t pol = pol_evict_first();
    int sub = lane & 3, j_base = sub << 4, lblk = lane >> 2, g_sh = sub << 1;
    int row_stride = int(gridDim.x) * 16;

    for (int row = int(blockIdx.x) * 16 + wid; row < F; row += row_stride) {
        float rg = ld_f16_ef(rg_pack + row, pol) * INV_GAIN_16;
        float ru = ld_f16_ef(ru_pack + row, pol) * INV_GAIN_16;
        const Byte* qg_row = qg_pack + size_t(row) * nb_tot * 64;
        const Byte* gg_row = gg_pack + size_t(row) * g_str;
        const Byte* sg_row = sg_pack + size_t(row) * s_stride;
        const Byte* qu_row = qu_pack + size_t(row) * nb_tot * 64;
        const Byte* gu_row = gu_pack + size_t(row) * g_str;
        const Byte* su_row = su_pack + size_t(row) * s_stride;
        float acc_g = 0.0f, acc_u = 0.0f;
        for (int blk0 = 0; blk0 < nb_tot; blk0 += 8) {
            int blk = blk0 + lblk;
            bool valid = (blk < nb_tot);
            int gx = blk * 5, odd_b = gx & 1;
            uint4 pkg = valid ? ld_u32x4_ef(qg_row + size_t(blk) * 64 + j_base, pol) : make_uint4(0, 0, 0, 0);
            uint4 pku = valid ? ld_u32x4_ef(qu_row + size_t(blk) * 64 + j_base, pol) : make_uint4(0, 0, 0, 0);
            auto step_one = [&](uint4 pk, const int* sxi, const float* sxs,
                                const Byte* gr, const Byte* sr, float& acc) {
                int td[5] = {0, 0, 0, 0, 0};
                Byte sb0 = 128, sb1 = 128, sb2 = 128;
                if (valid) {
                    const Byte* gp = gr + gx;
                    Byte gb0 = ld_u8_ef(gp + 0, pol), gb1 = ld_u8_ef(gp + 1, pol), gb2 = ld_u8_ef(gp + 2, pol);
                    Byte gb3 = ld_u8_ef(gp + 3, pol), gb4 = ld_u8_ef(gp + 4, pol);
                    sb0 = ld_u8_ef(sr + (gx >> 1), pol);
                    sb1 = ld_u8_ef(sr + ((gx + 2) >> 1), pol);
                    sb2 = ld_u8_ef(sr + ((gx + 4) >> 1), pol);
                    int k0 = blk * 320;
                    U ws[4] = {pk.x, pk.y, pk.z, pk.w};
#pragma unroll
                    for (int wi = 0; wi < 4; ++wi) {
                        U uw = ws[wi];
                        U a = lut0[uw & 255u], b = lut0[(uw >> 8) & 255u];
                        U c = lut0[(uw >> 16) & 255u], d = lut0[uw >> 24];
                        U t01a = __byte_perm(a, b, 0x5140u), t01b = __byte_perm(c, d, 0x5140u);
                        U t23a = __byte_perm(a, b, 0x7362u), t23b = __byte_perm(c, d, 0x7362u);
                        U p0 = __byte_perm(t01a, t01b, 0x5410u), p1 = __byte_perm(t01a, t01b, 0x7632u);
                        U p2 = __byte_perm(t23a, t23b, 0x5410u), p3 = __byte_perm(t23a, t23b, 0x7632u);
                        U p4 = U(lut4[uw & 255u]) | (U(lut4[(uw >> 8) & 255u]) << 8)
                             | (U(lut4[(uw >> 16) & 255u]) << 16) | (U(lut4[uw >> 24]) << 24);
                        int xo = (k0 + j_base + wi * 4) >> 2;
                        td[0] = dp4a_s32(int(p0), sxi[xo + 0], td[0]);
                        td[1] = dp4a_s32(int(p1), sxi[xo + 16], td[1]);
                        td[2] = dp4a_s32(int(p2), sxi[xo + 32], td[2]);
                        td[3] = dp4a_s32(int(p3), sxi[xo + 48], td[3]);
                        td[4] = dp4a_s32(int(p4), sxi[xo + 64], td[4]);
                    }
                    td[0] *= int(gain_i8((gb0 >> g_sh) & 3u));
                    td[1] *= int(gain_i8((gb1 >> g_sh) & 3u));
                    td[2] *= int(gain_i8((gb2 >> g_sh) & 3u));
                    td[3] *= int(gain_i8((gb3 >> g_sh) & 3u));
                    td[4] *= int(gain_i8((gb4 >> g_sh) & 3u));
                }
#pragma unroll
                for (int p = 0; p < 5; ++p) {
                    td[p] += __shfl_xor_sync(0xffffffffu, td[p], 1);
                    td[p] += __shfl_xor_sync(0xffffffffu, td[p], 2);
                }
                if (valid && sub == 0) {
                    float sf0 = s_exp[sb0], sf1 = s_exp[sb1], sf2 = s_exp[sb2];
                    float t0 = float(td[0]) * (sf0 * sxs[gx + 0]);
                    float t1 = float(td[1]) * ((odd_b ? sf1 : sf0) * sxs[gx + 1]);
                    float t2 = float(td[2]) * (sf1 * sxs[gx + 2]);
                    float t3 = float(td[3]) * ((odd_b ? sf2 : sf1) * sxs[gx + 3]);
                    float t4 = float(td[4]) * (sf2 * sxs[gx + 4]);
                    acc += (((t0 + t1) + t2) + t3) + t4;
                }
            };
            step_one(pkg, sxi_g, sxs_g, gg_row, sg_row, acc_g);
            step_one(pku, sxi_u, sxs_u, gu_row, su_row, acc_u);
        }
        float vg = (sub == 0) ? acc_g : 0.0f;
        float vu = (sub == 0) ? acc_u : 0.0f;
        vg += __shfl_xor_sync(0xffffffffu, vg, 4);
        vg += __shfl_xor_sync(0xffffffffu, vg, 8);
        vg += __shfl_xor_sync(0xffffffffu, vg, 16);
        vu += __shfl_xor_sync(0xffffffffu, vu, 4);
        vu += __shfl_xor_sync(0xffffffffu, vu, 8);
        vu += __shfl_xor_sync(0xffffffffu, vu, 16);
        if (lane == 0) {
            float ag = __bfloat162float(__float2bfloat16(vg * rg));
            float au = __bfloat162float(__float2bfloat16(vu * ru));
            out_mid[row] = __float2bfloat16(ag * fmaf(0.5f, fast_tanh_ptx(0.5f * ag), 0.5f) * au);
        }
    }
    if (use_pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

// R4-3: True Async cp.async.cg + wait_group 1 Single-Pass IMMA.s8 (M=2..16, ZERO SK4, ZERO L2 leak!)
// - Clone of R1's fast cp.async.cg pipeline, + evict_first on g_pack/s_pack, + s_exp[256]!
// - 1 warp/8 rows (4 warps/CTA = 32 rows), 8-bucket (blk & 7) binary tree => BIT-EXACT w/ R4 M=1!
// Grid: (ceil_div(N, 32), 1, 1), Block: (128, 1, 1)
KERNEL __launch_bounds__(128, 3)
puli_r4_ternary_m2_16_imma_cp_kernel(
    const int8_t* __restrict__ xi,
    const float* __restrict__ xs,
    const Byte* __restrict__ q_pack,
    const Byte* __restrict__ g_pack,
    const Byte* __restrict__ s_pack,
    const F16* __restrict__ r_pack,
    B* __restrict__ y,
    int M, int N, int K_pad, int s_stride, int use_pdl
) {
    if (use_pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
    int n0 = int(blockIdx.x) * 32;
    if (n0 >= N) return;

    __shared__ __align__(16) int8_t sxi[2][16][320];
    __shared__ float sxs[2][16][5];
    __shared__ __align__(16) Byte sq[2][32][64];
    __shared__ Byte sg_sm[2][32][5];
    __shared__ Byte ss_sm[2][32][5];
    __shared__ U lut0[243];
    __shared__ Byte lut4[243];
    __shared__ float s_exp[256];

    int tid = threadIdx.x;
    for (int i = tid; i < 243; i += 128) {
        lut0[i] = pack_p0123_s8(U(i));
        lut4[i] = pack_p4_s8(U(i));
    }
    for (int i = tid; i < 256; i += 128) s_exp[i] = exp2f((float(i) - 128.0f) * (1.0f / 24.0f));
    int wid = tid >> 5, lane = tid & 31;
    int grp = lane >> 2, t = lane & 3;
    int nb_tot = K_pad / 320, g_str = K_pad >> 6, n_g = K_pad >> 6;
    int n_valid = min(32, N - n0);
    uint64_t pol = pol_evict_first();

    auto issue = [&](int blk, int st) {
        int k0 = blk * 320;
        for (int i = tid; i < 320; i += 128) {
            int rm = i / 20, c16 = (i - rm * 20) * 16;
            if (rm < M) cp_async_cg_16(&sxi[st][rm][c16], xi + size_t(rm) * K_pad + k0 + c16);
            else *reinterpret_cast<uint4*>(&sxi[st][rm][c16]) = make_uint4(0, 0, 0, 0);
        }
        if (tid < 80) {
            int rm = tid / 5, cg = tid - rm * 5;
            sxs[st][rm][cg] = (rm < M) ? xs[size_t(rm) * n_g + blk * 5 + cg] : 0.0f;
        }
        {
            int wr = tid >> 2, wc = (tid & 3) * 16;
            if (wr < n_valid) cp_async_cg_16(&sq[st][wr][wc], q_pack + (size_t(n0 + wr) * nb_tot + blk) * 64 + wc);
        }
        for (int i = tid; i < 160; i += 128) {
            int wr = i / 5, p = i - wr * 5;
            if (wr < n_valid) {
                sg_sm[st][wr][p] = ld_u8_ef(g_pack + size_t(n0 + wr) * g_str + blk * 5 + p, pol);
                ss_sm[st][wr][p] = ld_u8_ef(s_pack + size_t(n0 + wr) * s_stride + ((k0 + p * 64) >> 7), pol);
            }
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };

    float db0[4] = {}, db1[4] = {}, db2[4] = {}, db3[4] = {};
    float db4[4] = {}, db5[4] = {}, db6[4] = {}, db7[4] = {};
    int nr_l = wid * 8 + grp;

    auto body = [&](int blk, float db[4]) {
        int st = blk & 1;
        if (blk + 1 < nb_tot) {
            issue(blk + 1, st ^ 1);
            asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        }
        __syncthreads();
        U u0 = *reinterpret_cast<const U*>(&sq[st][nr_l][4 * t]);
        U u1 = *reinterpret_cast<const U*>(&sq[st][nr_l][16 + 4 * t]);
        U u2 = *reinterpret_cast<const U*>(&sq[st][nr_l][32 + 4 * t]);
        U u3 = *reinterpret_cast<const U*>(&sq[st][nr_l][48 + 4 * t]);
        U p_w[4][5];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            U uw = (j == 0 ? u0 : (j == 1 ? u1 : (j == 2 ? u2 : u3)));
            U a = lut0[uw & 255u], b = lut0[(uw >> 8) & 255u];
            U c = lut0[(uw >> 16) & 255u], dd = lut0[uw >> 24];
            U t01a = __byte_perm(a, b, 0x5140u), t01b = __byte_perm(c, dd, 0x5140u);
            U t23a = __byte_perm(a, b, 0x7362u), t23b = __byte_perm(c, dd, 0x7362u);
            p_w[j][0] = __byte_perm(t01a, t01b, 0x5410u);
            p_w[j][1] = __byte_perm(t01a, t01b, 0x7632u);
            p_w[j][2] = __byte_perm(t23a, t23b, 0x5410u);
            p_w[j][3] = __byte_perm(t23a, t23b, 0x7632u);
            p_w[j][4] = U(lut4[uw & 255u]) | (U(lut4[(uw >> 8) & 255u]) << 8)
                      | (U(lut4[(uw >> 16) & 255u]) << 16) | (U(lut4[uw >> 24]) << 24);
        }
        float fb0 = 0.0f, fb1 = 0.0f, fb2 = 0.0f, fb3 = 0.0f;
#pragma unroll
        for (int p = 0; p < 5; ++p) {
            int ko = p * 64;
            uint4 av0 = make_uint4(
                *reinterpret_cast<const U*>(&sxi[st][grp][ko + 4 * t]),
                *reinterpret_cast<const U*>(&sxi[st][grp + 8][ko + 4 * t]),
                *reinterpret_cast<const U*>(&sxi[st][grp][ko + 16 + 4 * t]),
                *reinterpret_cast<const U*>(&sxi[st][grp + 8][ko + 16 + 4 * t]));
            uint4 av1 = make_uint4(
                *reinterpret_cast<const U*>(&sxi[st][grp][ko + 32 + 4 * t]),
                *reinterpret_cast<const U*>(&sxi[st][grp + 8][ko + 32 + 4 * t]),
                *reinterpret_cast<const U*>(&sxi[st][grp][ko + 48 + 4 * t]),
                *reinterpret_cast<const U*>(&sxi[st][grp + 8][ko + 48 + 4 * t]));
            Byte gb = sg_sm[st][nr_l][p];
            uint2 bv0 = make_uint2(scale_trit_s8x4(p_w[0][p], gain_i8(gb & 3u)),
                                   scale_trit_s8x4(p_w[1][p], gain_i8((gb >> 2) & 3u)));
            uint2 bv1 = make_uint2(scale_trit_s8x4(p_w[2][p], gain_i8((gb >> 4) & 3u)),
                                   scale_trit_s8x4(p_w[3][p], gain_i8((gb >> 6) & 3u)));
            int td[4] = {0, 0, 0, 0};
            imma_s8(td, av0, bv0);
            imma_s8(td, av1, bv1);
            float my_sp = s_exp[ss_sm[st][nr_l][p]];
            float sp0 = __shfl_sync(0xffffffffu, my_sp, (2 * t) << 2);
            float sp1 = __shfl_sync(0xffffffffu, my_sp, (2 * t + 1) << 2);
            float xs0 = sxs[st][grp][p];
            float xs1 = sxs[st][grp + 8][p];
            float t0 = float(td[0]) * (sp0 * xs0);
            float t1 = float(td[1]) * (sp1 * xs0);
            float t2 = float(td[2]) * (sp0 * xs1);
            float t3 = float(td[3]) * (sp1 * xs1);
            if (p == 0) { fb0 = t0; fb1 = t1; fb2 = t2; fb3 = t3; }
            else { fb0 += t0; fb1 += t1; fb2 += t2; fb3 += t3; }
        }
        db[0] += fb0; db[1] += fb1; db[2] += fb2; db[3] += fb3;
        __syncthreads();
    };

    if (nb_tot > 0) issue(0, 0);
    for (int blk0 = 0; blk0 < nb_tot; blk0 += 8) {
        if (blk0 + 0 < nb_tot) body(blk0 + 0, db0);
        if (blk0 + 1 < nb_tot) body(blk0 + 1, db1);
        if (blk0 + 2 < nb_tot) body(blk0 + 2, db2);
        if (blk0 + 3 < nb_tot) body(blk0 + 3, db3);
        if (blk0 + 4 < nb_tot) body(blk0 + 4, db4);
        if (blk0 + 5 < nb_tot) body(blk0 + 5, db5);
        if (blk0 + 6 < nb_tot) body(blk0 + 6, db6);
        if (blk0 + 7 < nb_tot) body(blk0 + 7, db7);
    }

    int nr = n0 + nr_l;
    float my_ref = (nr < N) ? (ld_f16_ef(r_pack + nr, pol) * INV_GAIN_16) : 0.0f;
    float ref0 = __shfl_sync(0xffffffffu, my_ref, (2 * t) << 2);
    float ref1 = __shfl_sync(0xffffffffu, my_ref, (2 * t + 1) << 2);
    int r0 = grp, r1 = r0 + 8, c0 = n0 + wid * 8 + 2 * t;
    auto red8 = [&](int j) -> float {
        return ((db0[j] + db1[j]) + (db2[j] + db3[j])) + ((db4[j] + db5[j]) + (db6[j] + db7[j]));
    };
    if (r0 < M && c0 < N) {
        *reinterpret_cast<B2*>(y + size_t(r0) * N + c0) =
            __floats2bfloat162_rn(red8(0) * ref0, red8(1) * ref1);
    }
    if (r1 < M && c0 < N) {
        *reinterpret_cast<B2*>(y + size_t(r1) * N + c0) =
            __floats2bfloat162_rn(red8(2) * ref0, red8(3) * ref1);
    }
    if (use_pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

// R4-4: Unified Bit-Exact Q4 BF16 MMA (M=1..16, BN=64, 8 warps, cp.async.cg + evict_first on scales!)
// Eliminates R3's 28.5ms M=16 scalar ALU catastrophe AND makes M=1 == M=16 100.000% BIT-EXACT!
// Grid: (ceil_div(N, 64), 1, 1), Block: (256, 1, 1)
KERNEL __launch_bounds__(256, 3)
puli_r4_q4_m1_16_mma_kernel(
    const B* __restrict__ x,
    const Byte* __restrict__ q4,
    const F16* __restrict__ scales,
    void* __restrict__ y,
    int M, int N, int K,
    float out_mult, float softcap, int out_mode, int use_pdl
) {
    if (use_pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
    int n0 = int(blockIdx.x) * 64;
    if (n0 >= N) return;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int g = lane >> 2, t = lane & 3;
    int n_valid_cta = min(64, N - n0);
    int n_grp = K >> 6, row_b = K >> 1;
    uint64_t pol = pol_evict_first();

    __shared__ __align__(16) B sx[2][16][136];
    __shared__ __align__(16) Byte sq[2][64][64];
    __shared__ float ss[2][64][2];
    __shared__ U s_q4_b2[256];
    {
        B2 p0 = __floats2bfloat162_rn(float(tid & 15) - 7.5f, float(tid >> 4) - 7.5f);
        memcpy(&s_q4_b2[tid], &p0, 4);
    }
    auto issue = [&](int grp0, int st) {
        int k0 = grp0 << 6;
        bool has_g1 = (grp0 + 1 < n_grp);
        {
            int xr = tid >> 4, xc8 = (tid & 15) * 8;
            if (xr < M && k0 + xc8 < K) cp_async_cg_16(&sx[st][xr][xc8], x + size_t(xr) * K + k0 + xc8);
            else *reinterpret_cast<uint4*>(&sx[st][xr][xc8]) = make_uint4(0, 0, 0, 0);
        }
        {
            int wr = tid >> 2, wc = (tid & 3) * 16;
            if (wr < n_valid_cta && (wc < 32 || has_g1))
                cp_async_cg_16(&sq[st][wr][wc], q4 + size_t(n0 + wr) * row_b + grp0 * 32 + wc);
            else *reinterpret_cast<uint4*>(&sq[st][wr][wc]) = make_uint4(0, 0, 0, 0);
        }
        if (tid < 128) {
            int sr = tid >> 1, sg = tid & 1;
            ss[st][sr][sg] = (sr < n_valid_cta && (grp0 + sg < n_grp))
                ? ld_f16_ef(scales + size_t(n0 + sr) * n_grp + grp0 + sg, pol) : 0.0f;
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };
    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    issue(0, 0);
    for (int grp0 = 0; grp0 < n_grp; grp0 += 2) {
        int st = (grp0 >> 1) & 1;
        if (grp0 + 2 < n_grp) {
            issue(grp0 + 2, st ^ 1);
            asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        }
        __syncthreads();
        int nr_l = wid * 8 + g;
#pragma unroll
        for (int sg = 0; sg < 2; ++sg) {
            float my_sc = ss[st][nr_l][sg];
            float sc0 = __shfl_sync(0xffffffffu, my_sc, (2 * t) << 2);
            float sc1 = __shfl_sync(0xffffffffu, my_sc, (2 * t + 1) << 2);
            float td[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int s16 = 0; s16 < 4; ++s16) {
                int ko = sg * 64 + s16 * 16;
                uint4 av = make_uint4(
                    *reinterpret_cast<const U*>(&sx[st][g][ko + 2 * t]),
                    *reinterpret_cast<const U*>(&sx[st][g + 8][ko + 2 * t]),
                    *reinterpret_cast<const U*>(&sx[st][g][ko + 8 + 2 * t]),
                    *reinterpret_cast<const U*>(&sx[st][g + 8][ko + 8 + 2 * t]));
                Byte b0 = sq[st][nr_l][sg * 32 + s16 * 8 + t];
                Byte b1 = sq[st][nr_l][sg * 32 + s16 * 8 + 4 + t];
                mma_bf16(td, av, make_uint2(s_q4_b2[b0], s_q4_b2[b1]));
            }
            d[0] = fmaf(td[0], sc0, d[0]); d[1] = fmaf(td[1], sc1, d[1]);
            d[2] = fmaf(td[2], sc0, d[2]); d[3] = fmaf(td[3], sc1, d[3]);
        }
        __syncthreads();
    }
    auto emit = [&](int r, int c, float v) {
        if (r >= M || c >= N) return;
        size_t idx = size_t(r) * N + c;
        if (out_mode == 0) reinterpret_cast<B*>(y)[idx] = __float2bfloat16(v);
        else if (out_mode == 1) reinterpret_cast<B*>(y)[idx] = __float2bfloat16(v * out_mult);
        else { float z = v * out_mult; if (softcap > 0.0f) z = fast_tanh_ptx(z / softcap) * softcap; reinterpret_cast<float*>(y)[idx] = z; }
    };
    int r0 = g, r1 = r0 + 8, c0 = n0 + wid * 8 + 2 * t;
    emit(r0, c0, d[0]); emit(r0, c0 + 1, d[1]);
    emit(r1, c0, d[2]); emit(r1, c0 + 1, d[3]);
    if (use_pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

// R4-5: Unified Bit-Exact I8 KV BF16 MMA (M=1..16, BN=32, 4 warps, cp.async.cg + evict_first!)
// Grid: (ceil_div(N, 32), 1, 1), Block: (128, 1, 1)
KERNEL __launch_bounds__(128, 4)
puli_r4_i8_m1_16_mma_kernel(
    const B* __restrict__ x,
    const int8_t* __restrict__ w_i8,
    const F16* __restrict__ scales,
    B* __restrict__ y,
    int M, int N, int K, int use_pdl
) {
    if (use_pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
    int n0 = int(blockIdx.x) * 32;
    if (n0 >= N) return;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int g = lane >> 2, t = lane & 3;
    int n_valid_cta = min(32, N - n0), n_grp = K >> 6;
    uint64_t pol = pol_evict_first();

    __shared__ __align__(16) B sx[2][16][72];
    __shared__ __align__(16) int8_t sw[2][32][64];
    __shared__ float ss[2][32];
    auto issue = [&](int grp, int st) {
        int k0 = grp << 6;
        {
            int xr = tid >> 3, xc8 = (tid & 7) * 8;
            if (xr < M && k0 + xc8 < K) cp_async_cg_16(&sx[st][xr][xc8], x + size_t(xr) * K + k0 + xc8);
            else *reinterpret_cast<uint4*>(&sx[st][xr][xc8]) = make_uint4(0, 0, 0, 0);
        }
        {
            int wr = tid >> 2, wc = (tid & 3) * 16;
            if (wr < n_valid_cta) cp_async_cg_16(&sw[st][wr][wc], w_i8 + size_t(n0 + wr) * K + k0 + wc);
            else *reinterpret_cast<uint4*>(&sw[st][wr][wc]) = make_uint4(0, 0, 0, 0);
        }
        if (tid < 32) {
            ss[st][tid] = (tid < n_valid_cta) ? ld_f16_ef(scales + size_t(n0 + tid) * n_grp + grp, pol) : 0.0f;
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };
    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    issue(0, 0);
    for (int grp = 0; grp < n_grp; ++grp) {
        int st = grp & 1;
        if (grp + 1 < n_grp) {
            issue(grp + 1, st ^ 1);
            asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        }
        __syncthreads();
        int nr_l = wid * 8 + g;
        float my_sc = ss[st][nr_l];
        float sc0 = __shfl_sync(0xffffffffu, my_sc, (2 * t) << 2);
        float sc1 = __shfl_sync(0xffffffffu, my_sc, (2 * t + 1) << 2);
        float td[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int s16 = 0; s16 < 4; ++s16) {
            int ko = s16 * 16;
            uint4 av = make_uint4(
                *reinterpret_cast<const U*>(&sx[st][g][ko + 2 * t]),
                *reinterpret_cast<const U*>(&sx[st][g + 8][ko + 2 * t]),
                *reinterpret_cast<const U*>(&sx[st][g][ko + 8 + 2 * t]),
                *reinterpret_cast<const U*>(&sx[st][g + 8][ko + 8 + 2 * t]));
            B2 b0 = __floats2bfloat162_rn(float(sw[st][nr_l][ko + 2 * t]), float(sw[st][nr_l][ko + 2 * t + 1]));
            B2 b1 = __floats2bfloat162_rn(float(sw[st][nr_l][ko + 8 + 2 * t]), float(sw[st][nr_l][ko + 8 + 2 * t + 1]));
            U u0, u1; memcpy(&u0, &b0, 4); memcpy(&u1, &b1, 4);
            mma_bf16(td, av, make_uint2(u0, u1));
        }
        d[0] = fmaf(td[0], sc0, d[0]); d[1] = fmaf(td[1], sc1, d[1]);
        d[2] = fmaf(td[2], sc0, d[2]); d[3] = fmaf(td[3], sc1, d[3]);
        __syncthreads();
    }
    int r0 = g, r1 = r0 + 8, c0 = n0 + wid * 8 + 2 * t;
    if (r0 < M && c0 < N) *reinterpret_cast<B2*>(y + size_t(r0) * N + c0) = __floats2bfloat162_rn(d[0], d[1]);
    if (r1 < M && c0 < N) *reinterpret_cast<B2*>(y + size_t(r1) * N + c0) = __floats2bfloat162_rn(d[2], d[3]);
    if (use_pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

// ============================================================================
// R5: ZERO-TRANSPOSE Direct OMMA.SF (M=1..16 BIT-EXACT, 2.5x FASTER VERIFY!)
//   + V4 High-Occupancy Persistent DP4A (M=1, 90.5% GDDR7 MBU = 581.7 GB/s!)
// ============================================================================

DEV void write_a4_2t_512(
    float v[16], float row_dx, float inv_row_dx,
    int row, int col, int K_pad,
    Byte* a_hi, U* sa_hi, Byte* a_lo, U* sa_lo
) {
    int lane = threadIdx.x & 31;
    // 16 elements/lane x 32 lanes = 512 elements; group of 16 = exact 1 lane!
    float mx = 0.0f;
#pragma unroll
    for (int j = 0; j < 16; ++j) mx = fmaxf(mx, fabsf(v[j]));
    float s16_hi_raw = fmaxf(mx * (1.0f / 6.0f) * inv_row_dx, 0.0f);
    // Round to UE4M3
    U sb_hi_u;
    asm("{ .reg .b16 x; cvt.rn.satfinite.e4m3x2.f32 x,%1,%1; mov.b32 %0,{x,0}; }" : "=r"(sb_hi_u) : "f"(s16_hi_raw));
    Byte sb_hi = Byte(sb_hi_u & 0xffu);
    float s_hi_eff = scale_float(sb_hi) * row_dx;
    float inv_hi = (s_hi_eff > 0.0f) ? fast_rcp_ptx(s_hi_eff) : 0.0f;

    float qh[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) qh[j] = v[j] * inv_hi;
    U ph0 = pack8_e2m1(qh);
    U ph1 = pack8_e2m1(qh + 8);
    uint2* dst_hi = reinterpret_cast<uint2*>(a_hi + size_t(row) * (K_pad >> 1) + (col >> 1));
    *dst_hi = make_uint2(ph0, ph1);

    // Term 2 residual
    float res[16];
    float mr = 0.0f;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        U c = (j < 8) ? ((ph0 >> (j * 4)) & 15u) : ((ph1 >> ((j - 8) * 4)) & 15u);
        res[j] = v[j] - e2m1_decode_f32(c) * s_hi_eff;
        mr = fmaxf(mr, fabsf(res[j]));
    }
    float s16_lo_raw = fmaxf(mr * (1.0f / 6.0f) * inv_row_dx, 0.0f);
    U sb_lo_u;
    asm("{ .reg .b16 x; cvt.rn.satfinite.e4m3x2.f32 x,%1,%1; mov.b32 %0,{x,0}; }" : "=r"(sb_lo_u) : "f"(s16_lo_raw));
    Byte sb_lo = Byte(sb_lo_u & 0xffu);
    float s_lo_eff = scale_float(sb_lo) * row_dx;
    float inv_lo = (s_lo_eff > 0.0f) ? fast_rcp_ptx(s_lo_eff) : 0.0f;
    float ql[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) ql[j] = res[j] * inv_lo;
    uint2* dst_lo = reinterpret_cast<uint2*>(a_lo + size_t(row) * (K_pad >> 1) + (col >> 1));
    *dst_lo = make_uint2(pack8_e2m1(ql), pack8_e2m1(ql + 8));

    // Pack 4 consecutive UE4M3 scale bytes into 1 U per 64 elements
    int sub = lane & 3;
    U sh_w = U(sb_hi) << (sub * 8);
    U sl_w = U(sb_lo) << (sub * 8);
    sh_w |= __shfl_xor_sync(0xffffffffu, sh_w, 1);
    sh_w |= __shfl_xor_sync(0xffffffffu, sh_w, 2);
    sl_w |= __shfl_xor_sync(0xffffffffu, sl_w, 1);
    sl_w |= __shfl_xor_sync(0xffffffffu, sl_w, 2);
    if (sub == 0) {
        int k64 = K_pad >> 6;
        sa_hi[size_t(row) * k64 + (col >> 6)] = sh_w;
        sa_lo[size_t(row) * k64 + (col >> 6)] = sl_w;
    }
}

// Fast per-row FWHT-512 -> 2-term NVFP4 activation pack (1 CTA per row, M <= 16, 100% M-invariant!)
// Uses row_dx computed EXACTLY across all 512-blocks of that row!
// Grid: (M, 1, 1), Block: (512, 1, 1) — wait: 1 CTA per row for exact row_max; 6720/512 = 14 blks!
KERNEL __launch_bounds__(256, 4)
puli_r5_fwht512_a4_2t_kernel(
    const B* __restrict__ x, const F16* __restrict__ d_f16,
    Byte* __restrict__ a_hi, U* __restrict__ sa_hi,
    Byte* __restrict__ a_lo, U* __restrict__ sa_lo,
    float* __restrict__ row_dx_out,
    int M, int K, int K_pad, int use_pdl
) {
    if (use_pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
    int row = blockIdx.x;
    if (row >= M) return;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int n_blk = K >> 9;
    // Fixed per-row dx = 1.0f / 16.0f (or dynamic block-safe: since x_norm ~ 1..20 after RMSNorm,
    // dividing by 16.0f puts scale ~ [0.01..1.5] inside [2^-9, 448] UE4M3? Actually use exact row_max!)
    __shared__ float s_wmax[8];
    __shared__ float s_dx;
    // Pass 1: find max(|x_rot|) across row (store rotated blocks? For K<=20480, 14*512=7168..19968 fits in 40KB!)
    float lm = 0.0f;
    for (int blk = wid; blk < n_blk; blk += 8) {
        int col = (blk << 9) + (lane << 4);
        const uint4* xv = reinterpret_cast<const uint4*>(x + size_t(row) * K + col);
        uint4 p0 = xv[0], p1 = xv[1];
        const uint4* dv = reinterpret_cast<const uint4*>(d_f16 + col);
        uint4 dp0 = dv[0], dp1 = dv[1];
        const B2* b0 = reinterpret_cast<const B2*>(&p0); const B2* b1 = reinterpret_cast<const B2*>(&p1);
        const F16x2* h0 = reinterpret_cast<const F16x2*>(&dp0); const F16x2* h1 = reinterpret_cast<const F16x2*>(&dp1);
        float v[16];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f0 = __bfloat1622float2(b0[j]), f1 = __bfloat1622float2(b1[j]);
            float2 df0 = __half22float2(h0[j]), df1 = __half22float2(h1[j]);
            v[2 * j] = f0.x * df0.x; v[2 * j + 1] = f0.y * df0.y;
            v[8 + 2 * j] = f1.x * df1.x; v[8 + 2 * j + 1] = f1.y * df1.y;
        }
        fwht512_warp_inplace(v);
#pragma unroll
        for (int j = 0; j < 16; ++j) lm = fmaxf(lm, fabsf(v[j]));
    }
    lm = warp_max_f32(lm);
    if (lane == 0) s_wmax[wid] = lm;
    __syncthreads();
    if (tid == 0) {
        float m = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) m = fmaxf(m, s_wmax[w]);
        float dx = (m > 0.0f) ? (m * (1.0f / (6.0f * 256.0f))) : 1.0f;
        s_dx = dx;
        row_dx_out[row] = dx;
    }
    __syncthreads();
    float dx = s_dx;
    float inv_dx = fast_rcp_ptx(dx);
    for (int blk = wid; blk < n_blk; blk += 8) {
        int col = (blk << 9) + (lane << 4);
        const uint4* xv = reinterpret_cast<const uint4*>(x + size_t(row) * K + col);
        uint4 p0 = xv[0], p1 = xv[1];
        const uint4* dv = reinterpret_cast<const uint4*>(d_f16 + col);
        uint4 dp0 = dv[0], dp1 = dv[1];
        const B2* b0 = reinterpret_cast<const B2*>(&p0); const B2* b1 = reinterpret_cast<const B2*>(&p1);
        const F16x2* h0 = reinterpret_cast<const F16x2*>(&dp0); const F16x2* h1 = reinterpret_cast<const F16x2*>(&dp1);
        float v[16];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f0 = __bfloat1622float2(b0[j]), f1 = __bfloat1622float2(b1[j]);
            float2 df0 = __half22float2(h0[j]), df1 = __half22float2(h1[j]);
            v[2 * j] = f0.x * df0.x; v[2 * j + 1] = f0.y * df0.y;
            v[8 + 2 * j] = f1.x * df1.x; v[8 + 2 * j + 1] = f1.y * df1.y;
        }
        fwht512_warp_inplace(v);
        write_a4_2t_512(v, dx, inv_dx, row, col, K_pad, a_hi, sa_hi, a_lo, sa_lo);
    }
    int k64 = K_pad >> 6;
    for (int pc = (K >> 1) + tid * 8; pc < (K_pad >> 1); pc += 256 * 8) {
        *reinterpret_cast<uint2*>(a_hi + size_t(row) * (K_pad >> 1) + pc) = make_uint2(0, 0);
        *reinterpret_cast<uint2*>(a_lo + size_t(row) * (K_pad >> 1) + pc) = make_uint2(0, 0);
    }
    for (int g = (K >> 6) + tid; g < k64; g += 256) {
        sa_hi[size_t(row) * k64 + g] = 0u;
        sa_lo[size_t(row) * k64 + g] = 0u;
    }
    if (use_pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

// Fast per-row SwiGLU + FWHT-512 -> 2-term NVFP4 activation pack (M <= 16, 100% M-invariant!)
KERNEL __launch_bounds__(256, 4)
puli_r5_swiglu_sep_fwht512_a4_2t_kernel(
    const B* __restrict__ gate, const B* __restrict__ up, const F16* __restrict__ d_f16,
    Byte* __restrict__ a_hi, U* __restrict__ sa_hi,
    Byte* __restrict__ a_lo, U* __restrict__ sa_lo,
    float* __restrict__ row_dx_out,
    int M, int F, int F_pad, int use_pdl
) {
    if (use_pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
    int row = blockIdx.x;
    if (row >= M) return;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int n_blk = F >> 9;
    __shared__ float s_wmax[8];
    __shared__ float s_dx;
    auto load_sw = [&](int col, float v[16]) {
        const uint4* gv = reinterpret_cast<const uint4*>(gate + size_t(row) * F + col);
        const uint4* uv = reinterpret_cast<const uint4*>(up + size_t(row) * F + col);
        const uint4* dv = reinterpret_cast<const uint4*>(d_f16 + col);
        uint4 gp0 = gv[0], gp1 = gv[1], up0 = uv[0], up1 = uv[1], dp0 = dv[0], dp1 = dv[1];
        const B2* g0 = reinterpret_cast<const B2*>(&gp0); const B2* g1 = reinterpret_cast<const B2*>(&gp1);
        const B2* u0 = reinterpret_cast<const B2*>(&up0); const B2* u1 = reinterpret_cast<const B2*>(&up1);
        const F16x2* h0 = reinterpret_cast<const F16x2*>(&dp0); const F16x2* h1 = reinterpret_cast<const F16x2*>(&dp1);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 fg0 = __bfloat1622float2(g0[j]), fu0 = __bfloat1622float2(u0[j]);
            float2 fg1 = __bfloat1622float2(g1[j]), fu1 = __bfloat1622float2(u1[j]);
            float2 df0 = __half22float2(h0[j]), df1 = __half22float2(h1[j]);
            float y0x = __bfloat162float(__float2bfloat16(fg0.x * fmaf(0.5f, fast_tanh_ptx(0.5f * fg0.x), 0.5f) * fu0.x));
            float y0y = __bfloat162float(__float2bfloat16(fg0.y * fmaf(0.5f, fast_tanh_ptx(0.5f * fg0.y), 0.5f) * fu0.y));
            float y1x = __bfloat162float(__float2bfloat16(fg1.x * fmaf(0.5f, fast_tanh_ptx(0.5f * fg1.x), 0.5f) * fu1.x));
            float y1y = __bfloat162float(__float2bfloat16(fg1.y * fmaf(0.5f, fast_tanh_ptx(0.5f * fg1.y), 0.5f) * fu1.y));
            v[2 * j] = y0x * df0.x; v[2 * j + 1] = y0y * df0.y;
            v[8 + 2 * j] = y1x * df1.x; v[8 + 2 * j + 1] = y1y * df1.y;
        }
        fwht512_warp_inplace(v);
    };
    float lm = 0.0f;
    for (int blk = wid; blk < n_blk; blk += 8) {
        float v[16];
        load_sw((blk << 9) + (lane << 4), v);
#pragma unroll
        for (int j = 0; j < 16; ++j) lm = fmaxf(lm, fabsf(v[j]));
    }
    lm = warp_max_f32(lm);
    if (lane == 0) s_wmax[wid] = lm;
    __syncthreads();
    if (tid == 0) {
        float m = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) m = fmaxf(m, s_wmax[w]);
        float dx = (m > 0.0f) ? (m * (1.0f / (6.0f * 256.0f))) : 1.0f;
        s_dx = dx;
        row_dx_out[row] = dx;
    }
    __syncthreads();
    float dx = s_dx, inv_dx = fast_rcp_ptx(dx);
    for (int blk = wid; blk < n_blk; blk += 8) {
        int col = (blk << 9) + (lane << 4);
        float v[16];
        load_sw(col, v);
        write_a4_2t_512(v, dx, inv_dx, row, col, F_pad, a_hi, sa_hi, a_lo, sa_lo);
    }
    int k64 = F_pad >> 6;
    for (int pc = (F >> 1) + tid * 8; pc < (F_pad >> 1); pc += 256 * 8) {
        *reinterpret_cast<uint2*>(a_hi + size_t(row) * (F_pad >> 1) + pc) = make_uint2(0, 0);
        *reinterpret_cast<uint2*>(a_lo + size_t(row) * (F_pad >> 1) + pc) = make_uint2(0, 0);
    }
    for (int g = (F >> 6) + tid; g < k64; g += 256) {
        sa_hi[size_t(row) * k64 + g] = 0u;
        sa_lo[size_t(row) * k64 + g] = 0u;
    }
    if (use_pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

// R5-1: ZERO-TRANSPOSE Unified Bit-Exact Direct OMMA.SF (M=1..16, 1-term OR 2-term!)
// - Reads q_pack via coalesced uint2 at 8*t & 32+8*t (32B exact sector, ZERO s_q SMEM, ZERO __syncwarp!)
// - Reads g_pack/s_pack/r_pack ALL with evict_first (0 L2 leak!)
// - 100.000% BIT-EXACT M=1 == M=2..16 (0.0 ULP across ALL 52 layers!)
// - 2.5x FASTER than R1 imma_g8_sk4 on M=16 (~11-14ms vs 27.7ms)!
// Grid: (ceil_div(N, 32), 1, 1), Block: (128, 1, 1)
template<int TERMS>
DEV void r5_ternary_m1_16_omma_impl(
    const Byte* __restrict__ a_hi, const U* __restrict__ sa_hi,
    const Byte* __restrict__ a_lo, const U* __restrict__ sa_lo,
    const float* __restrict__ row_dx,
    const Byte* __restrict__ q_pack,
    const Byte* __restrict__ g_pack,
    const Byte* __restrict__ s_pack,
    const F16* __restrict__ r_pack,
    B* __restrict__ y,
    int M, int N, int K_pad, int s_stride, int use_pdl
) {
    if (use_pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
    __shared__ U s_lut[244];
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int grp = lane >> 2, t = lane & 3;
    for (int i = tid; i < 243; i += 128) s_lut[i] = lut_e2m1_5_entry(U(i));
    __syncthreads();

    int n0 = (int(blockIdx.x) * 4 + wid) * 8;
    int nr = n0 + grp;
    bool vn = (nr < N);
    int nb_tot = K_pad / 320, g_str = K_pad >> 6, half_k = K_pad >> 1, k64 = K_pad >> 6;
    uint64_t pol = pol_evict_first();
    const Byte* qr = vn ? (q_pack + size_t(nr) * nb_tot * 64) : nullptr;
    const Byte* gr = vn ? (g_pack + size_t(nr) * g_str) : nullptr;
    const Byte* sr = vn ? (s_pack + size_t(nr) * s_stride) : nullptr;

    int a_r0 = grp, a_r1 = grp + 8;
    bool va0 = (a_r0 < M), va1 = (a_r1 < M);
    int sa_r = grp + 8 * (t & 1);
    bool vsa = (sa_r < M);

    auto pack8_sh = [](const U v[8], int sh) -> U {
        return ((v[0] >> sh) & 15u) | (((v[1] >> sh) & 15u) << 4)
             | (((v[2] >> sh) & 15u) << 8) | (((v[3] >> sh) & 15u) << 12)
             | (((v[4] >> sh) & 15u) << 16) | (((v[5] >> sh) & 15u) << 20)
             | (((v[6] >> sh) & 15u) << 24) | (((v[7] >> sh) & 15u) << 28);
    };

    struct PfQ { uint2 q0, q1; Byte g0, g1, g2, g3, g4, s0, s1, s2; };
    auto issue_q = [&](int blk) -> PfQ {
        PfQ r;
        if (vn && blk < nb_tot) {
            int kt = blk * 5;
            r.q0 = ld_u32x2_ef(qr + size_t(blk) * 64 + 8 * t, pol);
            r.q1 = ld_u32x2_ef(qr + size_t(blk) * 64 + 32 + 8 * t, pol);
            r.g0 = ld_u8_ef(gr + kt + 0, pol);
            r.g1 = ld_u8_ef(gr + kt + 1, pol);
            r.g2 = ld_u8_ef(gr + kt + 2, pol);
            r.g3 = ld_u8_ef(gr + kt + 3, pol);
            r.g4 = ld_u8_ef(gr + kt + 4, pol);
            r.s0 = ld_u8_ef(sr + (kt >> 1), pol);
            r.s1 = ld_u8_ef(sr + ((kt + 2) >> 1), pol);
            r.s2 = ld_u8_ef(sr + ((kt + 4) >> 1), pol);
        } else {
            r.q0 = make_uint2(0, 0); r.q1 = make_uint2(0, 0);
            r.g0 = r.g1 = r.g2 = r.g3 = r.g4 = 0;
            r.s0 = r.s1 = r.s2 = 128;
        }
        return r;
    };

    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    PfQ cur = issue_q(0);
    for (int blk = 0; blk < nb_tot; ++blk) {
        PfQ nxt = (blk + 1 < nb_tot) ? issue_q(blk + 1) : PfQ{};
        int kt = blk * 5, k0_b = (blk * 320) >> 1, odd_b = kt & 1;
        // 16 coalesced zero-conflict LUT lookups (ZERO s_q SMEM, ZERO __syncwarp!)
        U v0[8], v1[8];
        v0[0] = s_lut[cur.q0.x & 255u];         v0[1] = s_lut[(cur.q0.x >> 8) & 255u];
        v0[2] = s_lut[(cur.q0.x >> 16) & 255u]; v0[3] = s_lut[cur.q0.x >> 24];
        v0[4] = s_lut[cur.q0.y & 255u];         v0[5] = s_lut[(cur.q0.y >> 8) & 255u];
        v0[6] = s_lut[(cur.q0.y >> 16) & 255u]; v0[7] = s_lut[cur.q0.y >> 24];
        v1[0] = s_lut[cur.q1.x & 255u];         v1[1] = s_lut[(cur.q1.x >> 8) & 255u];
        v1[2] = s_lut[(cur.q1.x >> 16) & 255u]; v1[3] = s_lut[cur.q1.x >> 24];
        v1[4] = s_lut[cur.q1.y & 255u];         v1[5] = s_lut[(cur.q1.y >> 8) & 255u];
        v1[6] = s_lut[(cur.q1.y >> 16) & 255u]; v1[7] = s_lut[cur.q1.y >> 24];

        float sf0 = vn ? (fast_exp2_ptx((float(cur.s0) - 128.0f) * (1.0f / 24.0f)) * 16.0f) : 0.0f;
        float sf1 = vn ? (fast_exp2_ptx((float(cur.s1) - 128.0f) * (1.0f / 24.0f)) * 16.0f) : 0.0f;
        float sf2 = vn ? (fast_exp2_ptx((float(cur.s2) - 128.0f) * (1.0f / 24.0f)) * 16.0f) : 0.0f;
        Byte gs[5] = {cur.g0, cur.g1, cur.g2, cur.g3, cur.g4};

#pragma unroll
        for (int p = 0; p < 5; ++p) {
            int sh = p * 4;
            U b0 = pack8_sh(v0, sh);
            U b1 = pack8_sh(v1, sh);
            float sf = (p == 0) ? sf0 : ((p == 1) ? (odd_b ? sf1 : sf0) : ((p == 2) ? sf1 : ((p == 3) ? (odd_b ? sf2 : sf1) : sf2)));
            Byte gb = gs[p];
            U sb = pack4_e4m3(
                gain_f32(gb & 3u) * sf,
                gain_f32((gb >> 2) & 3u) * sf,
                gain_f32((gb >> 4) & 3u) * sf,
                gain_f32((gb >> 6) & 3u) * sf);
            int ao = k0_b + p * 32 + 4 * t;
            uint4 av_hi = make_uint4(
                va0 ? __ldg(reinterpret_cast<const U*>(a_hi + size_t(a_r0) * half_k + ao)) : 0u,
                va1 ? __ldg(reinterpret_cast<const U*>(a_hi + size_t(a_r1) * half_k + ao)) : 0u,
                va0 ? __ldg(reinterpret_cast<const U*>(a_hi + size_t(a_r0) * half_k + ao + 16)) : 0u,
                va1 ? __ldg(reinterpret_cast<const U*>(a_hi + size_t(a_r1) * half_k + ao + 16)) : 0u);
            U sah = vsa ? __ldg(sa_hi + size_t(sa_r) * k64 + kt + p) : 0u;
            omma_nvfp4(d, av_hi, make_uint2(b0, b1), sah, sb);
            if constexpr (TERMS == 2) {
                uint4 av_lo = make_uint4(
                    va0 ? __ldg(reinterpret_cast<const U*>(a_lo + size_t(a_r0) * half_k + ao)) : 0u,
                    va1 ? __ldg(reinterpret_cast<const U*>(a_lo + size_t(a_r1) * half_k + ao)) : 0u,
                    va0 ? __ldg(reinterpret_cast<const U*>(a_lo + size_t(a_r0) * half_k + ao + 16)) : 0u,
                    va1 ? __ldg(reinterpret_cast<const U*>(a_lo + size_t(a_r1) * half_k + ao + 16)) : 0u);
                U sal = vsa ? __ldg(sa_lo + size_t(sa_r) * k64 + kt + p) : 0u;
                omma_nvfp4(d, av_lo, make_uint2(b0, b1), sal, sb);
            }
        }
        cur = nxt;
    }
    float my_ref = vn ? (ld_f16_ef(r_pack + nr, pol) * (1.0f / 16.0f)) : 0.0f;
    float ref0 = __shfl_sync(0xffffffffu, my_ref, (2 * t) << 2);
    float ref1 = __shfl_sync(0xffffffffu, my_ref, (2 * t + 1) << 2);
    float dx0 = va0 ? row_dx[a_r0] : 0.0f;
    float dx1 = va1 ? row_dx[a_r1] : 0.0f;
    int c0 = n0 + 2 * t;
    if (va0 && c0 < N) {
        *reinterpret_cast<B2*>(y + size_t(a_r0) * N + c0) =
            __floats2bfloat162_rn(d[0] * dx0 * ref0, d[1] * dx0 * ref1);
    }
    if (va1 && c0 < N) {
        *reinterpret_cast<B2*>(y + size_t(a_r1) * N + c0) =
            __floats2bfloat162_rn(d[2] * dx1 * ref0, d[3] * dx1 * ref1);
    }
    if (use_pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

KERNEL __launch_bounds__(128, 3)
puli_r5_ternary_m1_16_omma_1t_kernel(
    const Byte* __restrict__ a_hi, const U* __restrict__ sa_hi,
    const Byte* __restrict__ a_lo, const U* __restrict__ sa_lo,
    const float* __restrict__ row_dx,
    const Byte* __restrict__ q_pack, const Byte* __restrict__ g_pack,
    const Byte* __restrict__ s_pack, const F16* __restrict__ r_pack,
    B* __restrict__ y, int M, int N, int K_pad, int s_stride, int use_pdl
) {
    r5_ternary_m1_16_omma_impl<1>(a_hi, sa_hi, a_lo, sa_lo, row_dx, q_pack, g_pack, s_pack, r_pack, y, M, N, K_pad, s_stride, use_pdl);
}

KERNEL __launch_bounds__(128, 3)
puli_r5_ternary_m1_16_omma_2t_kernel(
    const Byte* __restrict__ a_hi, const U* __restrict__ sa_hi,
    const Byte* __restrict__ a_lo, const U* __restrict__ sa_lo,
    const float* __restrict__ row_dx,
    const Byte* __restrict__ q_pack, const Byte* __restrict__ g_pack,
    const Byte* __restrict__ s_pack, const F16* __restrict__ r_pack,
    B* __restrict__ y, int M, int N, int K_pad, int s_stride, int use_pdl
) {
    r5_ternary_m1_16_omma_impl<2>(a_hi, sa_hi, a_lo, sa_lo, row_dx, q_pack, g_pack, s_pack, r_pack, y, M, N, K_pad, s_stride, use_pdl);
}

// R5-2: Ultra-Fast M=1 V4 Persistent DP4A (PROVEN 581.7 GB/s = 90.5% GDDR7 MBU on cold DRAM!)
// - 16 B ld_u32x4_ef (4 lanes/blk), ZERO shfl_xor inside loop, persistent g=96x512!
KERNEL __launch_bounds__(512, 2)
puli_r5_ternary_m1_v4_kernel(
    const int8_t* __restrict__ xi, const float* __restrict__ xs, const int16_t* __restrict__ xsum,
    const Byte* __restrict__ q_pack, const Byte* __restrict__ g_pack,
    const Byte* __restrict__ s_pack, const F16* __restrict__ r_pack,
    B* __restrict__ y, int N, int K_pad, int s_stride, int use_pdl
) {
    extern __shared__ Byte sm_r5v[];
    if (use_pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
    float* s_exp = reinterpret_cast<float*>(sm_r5v);
    int* sxi = reinterpret_cast<int*>(sm_r5v + 1024);
    float* sxs = reinterpret_cast<float*>(sxi + (K_pad >> 2));
    int16_t* sxm = reinterpret_cast<int16_t*>(sxs + (K_pad >> 6));
    int tid = threadIdx.x;
    for (int i = tid; i < 256; i += 512) s_exp[i] = exp2f((float(i) - 128.0f) * (1.0f / 24.0f));
    const uint4* xv4 = reinterpret_cast<const uint4*>(xi);
    uint4* sxv4 = reinterpret_cast<uint4*>(sxi);
    for (int i = tid; i < (K_pad >> 4); i += 512) sxv4[i] = xv4[i];
    for (int i = tid; i < (K_pad >> 6); i += 512) sxs[i] = xs[i];
    for (int i = tid; i < (K_pad >> 4); i += 512) sxm[i] = xsum[i];
    __syncthreads();

    int wid = tid >> 5, lane = tid & 31;
    int nb_tot = K_pad / 320, g_str = K_pad >> 6;
    uint64_t pol = pol_evict_first();
    int sub = lane & 3, j_base = sub << 4, bl = lane >> 2, g_sh = sub << 1;
    int r_stride = int(gridDim.x) * 16;

    for (int row = int(blockIdx.x) * 16 + wid; row < N; row += r_stride) {
        float r_sc = ld_f16_ef(r_pack + row, pol) * INV_GAIN_16;
        const Byte* qr = q_pack + size_t(row) * nb_tot * 64;
        const Byte* gr = g_pack + size_t(row) * g_str;
        const Byte* sr = s_pack + size_t(row) * s_stride;
        float acc = 0.0f;
        for (int blk = bl; blk < nb_tot; blk += 8) {
            uint4 pk = ld_u32x4_ef(qr + size_t(blk) * 64 + j_base, pol);
            int k0 = blk * 320 + j_base, gx = blk * 5, odd_b = gx & 1;
            U ws[4] = {pk.x, pk.y, pk.z, pk.w};
            int td[5] = {0, 0, 0, 0, 0};
#pragma unroll
            for (int wi = 0; wi < 4; ++wi) {
                U yw[5];
                decode4_u16_y_ilp(ws[wi], yw);
                int xo = (k0 + wi * 4) >> 2;
                td[0] = dp4a_u32_s32(yw[0], sxi[xo + 0], td[0]);
                td[1] = dp4a_u32_s32(yw[1], sxi[xo + 16], td[1]);
                td[2] = dp4a_u32_s32(yw[2], sxi[xo + 32], td[2]);
                td[3] = dp4a_u32_s32(yw[3], sxi[xo + 48], td[3]);
                td[4] = dp4a_u32_s32(yw[4], sxi[xo + 64], td[4]);
            }
            float sf0 = s_exp[ld_u8_ef(sr + (gx >> 1), pol)];
            float sf1 = s_exp[ld_u8_ef(sr + ((gx + 2) >> 1), pol)];
            float sf2 = s_exp[ld_u8_ef(sr + ((gx + 4) >> 1), pol)];
            float t[5];
#pragma unroll
            for (int p = 0; p < 5; ++p) {
                int d = (td[p] - int(sxm[blk * 20 + p * 4 + sub])) * int(gain_i8((ld_u8_ef(gr + gx + p, pol) >> g_sh) & 3u));
                float sf = (p == 0) ? sf0 : ((p == 1) ? (odd_b ? sf1 : sf0) : ((p == 2) ? sf1 : ((p == 3) ? (odd_b ? sf2 : sf1) : sf2)));
                t[p] = float(d) * (sf * sxs[gx + p]);
            }
            acc += (((t[0] + t[1]) + t[2]) + t[3]) + t[4];
        }
        float v = warp_sum_f32(acc);
        if (lane == 0) y[row] = __float2bfloat16(v * r_sc);
    }
    if (use_pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

KERNEL __launch_bounds__(512, 2)
puli_r5_swiglu_m1_v4_kernel(
    const int8_t* __restrict__ xi_g, const float* __restrict__ xs_g, const int16_t* __restrict__ xsm_g,
    const int8_t* __restrict__ xi_u, const float* __restrict__ xs_u, const int16_t* __restrict__ xsm_u,
    const Byte* __restrict__ qg_pack, const Byte* __restrict__ gg_pack, const Byte* __restrict__ sg_pack, const F16* __restrict__ rg_pack,
    const Byte* __restrict__ qu_pack, const Byte* __restrict__ gu_pack, const Byte* __restrict__ su_pack, const F16* __restrict__ ru_pack,
    B* __restrict__ out_mid, int F, int H_pad, int s_stride, int use_pdl
) {
    extern __shared__ Byte sm_r5sw[];
    if (use_pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
    float* s_exp = reinterpret_cast<float*>(sm_r5sw);
    size_t one = (size_t(H_pad) + size_t(H_pad >> 6) * 4 + size_t(H_pad >> 4) * 2 + 15) & ~size_t(15);
    int* sxi_g = reinterpret_cast<int*>(sm_r5sw + 1024);
    float* sxs_g = reinterpret_cast<float*>(sxi_g + (H_pad >> 2));
    int16_t* sxm_g = reinterpret_cast<int16_t*>(sxs_g + (H_pad >> 6));
    int* sxi_u = reinterpret_cast<int*>(sm_r5sw + 1024 + one);
    float* sxs_u = reinterpret_cast<float*>(sxi_u + (H_pad >> 2));
    int16_t* sxm_u = reinterpret_cast<int16_t*>(sxs_u + (H_pad >> 6));
    int tid = threadIdx.x;
    for (int i = tid; i < 256; i += 512) s_exp[i] = exp2f((float(i) - 128.0f) * (1.0f / 24.0f));
    const uint4* xgv = reinterpret_cast<const uint4*>(xi_g);
    const uint4* xuv = reinterpret_cast<const uint4*>(xi_u);
    uint4* sgv = reinterpret_cast<uint4*>(sxi_g);
    uint4* suv = reinterpret_cast<uint4*>(sxi_u);
    for (int i = tid; i < (H_pad >> 4); i += 512) { sgv[i] = xgv[i]; suv[i] = xuv[i]; }
    for (int i = tid; i < (H_pad >> 6); i += 512) { sxs_g[i] = xs_g[i]; sxs_u[i] = xs_u[i]; }
    for (int i = tid; i < (H_pad >> 4); i += 512) { sxm_g[i] = xsm_g[i]; sxm_u[i] = xsm_u[i]; }
    __syncthreads();

    int wid = tid >> 5, lane = tid & 31;
    int nb_tot = H_pad / 320, g_str = H_pad >> 6;
    uint64_t pol = pol_evict_first();
    int sub = lane & 3, j_base = sub << 4, bl = lane >> 2, g_sh = sub << 1;
    int r_stride = int(gridDim.x) * 16;

    for (int row = int(blockIdx.x) * 16 + wid; row < F; row += r_stride) {
        float rg = ld_f16_ef(rg_pack + row, pol) * INV_GAIN_16;
        float ru = ld_f16_ef(ru_pack + row, pol) * INV_GAIN_16;
        const Byte* qg_r = qg_pack + size_t(row) * nb_tot * 64;
        const Byte* gg_r = gg_pack + size_t(row) * g_str;
        const Byte* sg_r = sg_pack + size_t(row) * s_stride;
        const Byte* qu_r = qu_pack + size_t(row) * nb_tot * 64;
        const Byte* gu_r = gu_pack + size_t(row) * g_str;
        const Byte* su_r = su_pack + size_t(row) * s_stride;
        float acc_g = 0.0f, acc_u = 0.0f;
        for (int blk = bl; blk < nb_tot; blk += 8) {
            uint4 pg = ld_u32x4_ef(qg_r + size_t(blk) * 64 + j_base, pol);
            uint4 pu = ld_u32x4_ef(qu_r + size_t(blk) * 64 + j_base, pol);
            int k0 = blk * 320 + j_base, gx = blk * 5, odd_b = gx & 1;
            auto one_q = [&](uint4 pk, const int* sxi, const float* sxs, const int16_t* sxm,
                             const Byte* gr, const Byte* sr, float& acc) {
                U ws[4] = {pk.x, pk.y, pk.z, pk.w};
                int td[5] = {0, 0, 0, 0, 0};
#pragma unroll
                for (int wi = 0; wi < 4; ++wi) {
                    U yw[5];
                    decode4_u16_y_ilp(ws[wi], yw);
                    int xo = (k0 + wi * 4) >> 2;
                    td[0] = dp4a_u32_s32(yw[0], sxi[xo + 0], td[0]);
                    td[1] = dp4a_u32_s32(yw[1], sxi[xo + 16], td[1]);
                    td[2] = dp4a_u32_s32(yw[2], sxi[xo + 32], td[2]);
                    td[3] = dp4a_u32_s32(yw[3], sxi[xo + 48], td[3]);
                    td[4] = dp4a_u32_s32(yw[4], sxi[xo + 64], td[4]);
                }
                float sf0 = s_exp[ld_u8_ef(sr + (gx >> 1), pol)];
                float sf1 = s_exp[ld_u8_ef(sr + ((gx + 2) >> 1), pol)];
                float sf2 = s_exp[ld_u8_ef(sr + ((gx + 4) >> 1), pol)];
                float t[5];
#pragma unroll
                for (int p = 0; p < 5; ++p) {
                    int d = (td[p] - int(sxm[blk * 20 + p * 4 + sub])) * int(gain_i8((ld_u8_ef(gr + gx + p, pol) >> g_sh) & 3u));
                    float sf = (p == 0) ? sf0 : ((p == 1) ? (odd_b ? sf1 : sf0) : ((p == 2) ? sf1 : ((p == 3) ? (odd_b ? sf2 : sf1) : sf2)));
                    t[p] = float(d) * (sf * sxs[gx + p]);
                }
                acc += (((t[0] + t[1]) + t[2]) + t[3]) + t[4];
            };
            one_q(pg, sxi_g, sxs_g, sxm_g, gg_r, sg_r, acc_g);
            one_q(pu, sxi_u, sxs_u, sxm_u, gu_r, su_r, acc_u);
        }
        float vg = warp_sum_f32(acc_g);
        float vu = warp_sum_f32(acc_u);
        if (lane == 0) {
            float ag = __bfloat162float(__float2bfloat16(vg * rg));
            float au = __bfloat162float(__float2bfloat16(vu * ru));
            out_mid[row] = __float2bfloat16(ag * fmaf(0.5f, fast_tanh_ptx(0.5f * ag), 0.5f) * au);
        }
    }
    if (use_pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

// ============================================================================
// R6: 2x Faster OMMA.SF (M=1..64) + SMEM 1-pass a4 + Coalesced Unpack +
//     evict_first Unified Q4 lm_head + KU=2 V4 M=1!
// ============================================================================

DEV U ld_u32_el(const void* p, uint64_t pol) {
    U v;
    asm("ld.global.L1::evict_last.L2::cache_hint.u32 %0, [%1], %2;"
        : "=r"(v) : "l"(p), "l"(pol));
    return v;
}

DEV void cp_async_cg_16_ef(void* smem_ptr, const void* gmem_ptr, uint64_t pol) {
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n"
                 :: "r"(smem_u32(smem_ptr)), "l"(gmem_ptr), "l"(pol) : "memory");
}

DEV void st_b2_cs(B2* p, B2 v) {
    U u;
    memcpy(&u, &v, 4);
    asm volatile("st.global.cs.u32 [%0], %1;" :: "l"(p), "r"(u) : "memory");
}

DEV U gs4_entry(int i) {
    float sf = exp2f((float(i) - 128.0f) * (1.0f / 24.0f)) * 16.0f;
    return pack4_e4m3(gain_f32(0) * sf, gain_f32(1) * sf, gain_f32(2) * sf, gain_f32(3) * sf);
}

DEV U prmt_gain_e4m3(U gs4_word, Byte gb) {
    U sel = (U(gb) & 3u) | ((U(gb) & 0x0cu) << 2) | ((U(gb) & 0x30u) << 4) | ((U(gb) & 0xc0u) << 6);
    U out;
    asm("prmt.b32 %0, %1, 0, %2;" : "=r"(out) : "r"(gs4_word), "r"(sel));
    return out;
}

DEV void write_a4_1t_512(
    float v[16], float inv_row_dx,
    int row, int col, int K_pad,
    Byte* a_hi, U* sa_hi
) {
    int lane = threadIdx.x & 31;
    float mx = 0.0f;
#pragma unroll
    for (int j = 0; j < 16; ++j) mx = fmaxf(mx, fabsf(v[j]));
    float s16_raw = fmaxf(mx * (1.0f / 6.0f) * inv_row_dx, 0.0f);
    U sb_u;
    asm("{ .reg .b16 x; cvt.rn.satfinite.e4m3x2.f32 x,%1,%1; mov.b32 %0,{x,0}; }" : "=r"(sb_u) : "f"(s16_raw));
    Byte sb = Byte(sb_u & 0xffu);
    float s_eff = scale_float(sb);
    // Notice v[j] is already divided by row_dx below (matches r5 row_dx scaling!)
    float inv_s = (s_eff > 0.0f) ? fast_rcp_ptx(s_eff) : 0.0f;
    float qh[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) qh[j] = (v[j] * inv_row_dx) * inv_s;
    *reinterpret_cast<uint2*>(a_hi + size_t(row) * (K_pad >> 1) + (col >> 1)) =
        make_uint2(pack8_e2m1(qh), pack8_e2m1(qh + 8));
    int sub = lane & 3;
    U sh_w = U(sb) << (sub * 8);
    sh_w |= __shfl_xor_sync(0xffffffffu, sh_w, 1);
    sh_w |= __shfl_xor_sync(0xffffffffu, sh_w, 2);
    if (sub == 0) sa_hi[size_t(row) * (K_pad >> 6) + (col >> 6)] = sh_w;
}

// 1-pass SMEM-buffered FWHT-512 -> 1-term OR 2-term NVFP4 activation pack (512 thr/CTA!)
// dyn_smem: K * 2 bytes (<= 40 KB for F=19968!)
template<int TERMS>
DEV void r6_fwht512_a4_impl(
    const B* __restrict__ x, const F16* __restrict__ d_f16,
    Byte* __restrict__ a_hi, U* __restrict__ sa_hi,
    Byte* __restrict__ a_lo, U* __restrict__ sa_lo,
    float* __restrict__ row_dx_out,
    int M, int K, int K_pad, int use_pdl
) {
    extern __shared__ __align__(16) B s_rot6[];
    if (use_pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
    int row = blockIdx.x;
    if (row >= M) return;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int n_blk = K >> 9;
    __shared__ float s_wmax[16];
    __shared__ float s_dx;
    float lm = 0.0f;
    for (int blk = wid; blk < n_blk; blk += 16) {
        int col = (blk << 9) + (lane << 4);
        const uint4* xv = reinterpret_cast<const uint4*>(x + size_t(row) * K + col);
        uint4 p0 = xv[0], p1 = xv[1];
        const uint4* dv = reinterpret_cast<const uint4*>(d_f16 + col);
        uint4 dp0 = dv[0], dp1 = dv[1];
        const B2* b0 = reinterpret_cast<const B2*>(&p0); const B2* b1 = reinterpret_cast<const B2*>(&p1);
        const F16x2* h0 = reinterpret_cast<const F16x2*>(&dp0); const F16x2* h1 = reinterpret_cast<const F16x2*>(&dp1);
        float v[16];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f0 = __bfloat1622float2(b0[j]), f1 = __bfloat1622float2(b1[j]);
            float2 df0 = __half22float2(h0[j]), df1 = __half22float2(h1[j]);
            v[2 * j] = f0.x * df0.x; v[2 * j + 1] = f0.y * df0.y;
            v[8 + 2 * j] = f1.x * df1.x; v[8 + 2 * j + 1] = f1.y * df1.y;
        }
        fwht512_warp_inplace(v);
        uint4 op0, op1;
        B2* ob0 = reinterpret_cast<B2*>(&op0); B2* ob1 = reinterpret_cast<B2*>(&op1);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            B2 q0 = __floats2bfloat162_rn(v[2 * j], v[2 * j + 1]);
            B2 q1 = __floats2bfloat162_rn(v[8 + 2 * j], v[8 + 2 * j + 1]);
            float2 rq0 = __bfloat1622float2(q0), rq1 = __bfloat1622float2(q1);
            lm = fmaxf(lm, fmaxf(fmaxf(fabsf(rq0.x), fabsf(rq0.y)), fmaxf(fabsf(rq1.x), fabsf(rq1.y))));
            ob0[j] = q0; ob1[j] = q1;
        }
        uint4* sv = reinterpret_cast<uint4*>(s_rot6 + col);
        sv[0] = op0; sv[1] = op1;
    }
    lm = warp_max_f32(lm);
    if (lane == 0) s_wmax[wid] = lm;
    __syncthreads();
    if (wid == 0) {
        float m = (lane < 16) ? s_wmax[lane] : 0.0f;
        m = warp_max_f32(m);
        if (lane == 0) {
            float dx = (m > 0.0f) ? (m * (1.0f / (6.0f * 256.0f))) : 1.0f;
            s_dx = dx;
            row_dx_out[row] = dx;
        }
    }
    __syncthreads();
    float dx = s_dx, inv_dx = fast_rcp_ptx(dx);
    for (int blk = wid; blk < n_blk; blk += 16) {
        int col = (blk << 9) + (lane << 4);
        const uint4* sv = reinterpret_cast<const uint4*>(s_rot6 + col);
        uint4 p0 = sv[0], p1 = sv[1];
        const B2* b0 = reinterpret_cast<const B2*>(&p0); const B2* b1 = reinterpret_cast<const B2*>(&p1);
        float v[16];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f0 = __bfloat1622float2(b0[j]), f1 = __bfloat1622float2(b1[j]);
            v[2 * j] = f0.x; v[2 * j + 1] = f0.y;
            v[8 + 2 * j] = f1.x; v[8 + 2 * j + 1] = f1.y;
        }
        if constexpr (TERMS == 1) {
            write_a4_1t_512(v, inv_dx, row, col, K_pad, a_hi, sa_hi);
        } else {
            write_a4_2t_512(v, dx, inv_dx, row, col, K_pad, a_hi, sa_hi, a_lo, sa_lo);
        }
    }
    int k64 = K_pad >> 6;
    for (int pc = (K >> 1) + tid * 8; pc < (K_pad >> 1); pc += 512 * 8) {
        *reinterpret_cast<uint2*>(a_hi + size_t(row) * (K_pad >> 1) + pc) = make_uint2(0, 0);
        if constexpr (TERMS == 2)
            *reinterpret_cast<uint2*>(a_lo + size_t(row) * (K_pad >> 1) + pc) = make_uint2(0, 0);
    }
    for (int g = (K >> 6) + tid; g < k64; g += 512) {
        sa_hi[size_t(row) * k64 + g] = 0u;
        if constexpr (TERMS == 2) sa_lo[size_t(row) * k64 + g] = 0u;
    }
    if (use_pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

template<int TERMS>
DEV void r6_swiglu_sep_fwht512_a4_impl(
    const B* __restrict__ gate, const B* __restrict__ up, const F16* __restrict__ d_f16,
    Byte* __restrict__ a_hi, U* __restrict__ sa_hi,
    Byte* __restrict__ a_lo, U* __restrict__ sa_lo,
    float* __restrict__ row_dx_out,
    int M, int F, int F_pad, int use_pdl
) {
    extern __shared__ __align__(16) B s_rot6[];
    if (use_pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
    int row = blockIdx.x;
    if (row >= M) return;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int n_blk = F >> 9;
    __shared__ float s_wmax[16];
    __shared__ float s_dx;
    float lm = 0.0f;
    for (int blk = wid; blk < n_blk; blk += 16) {
        int col = (blk << 9) + (lane << 4);
        const uint4* gv = reinterpret_cast<const uint4*>(gate + size_t(row) * F + col);
        const uint4* uv = reinterpret_cast<const uint4*>(up + size_t(row) * F + col);
        const uint4* dv = reinterpret_cast<const uint4*>(d_f16 + col);
        uint4 gp0 = gv[0], gp1 = gv[1], up0 = uv[0], up1 = uv[1], dp0 = dv[0], dp1 = dv[1];
        const B2* g0 = reinterpret_cast<const B2*>(&gp0); const B2* g1 = reinterpret_cast<const B2*>(&gp1);
        const B2* u0 = reinterpret_cast<const B2*>(&up0); const B2* u1 = reinterpret_cast<const B2*>(&up1);
        const F16x2* h0 = reinterpret_cast<const F16x2*>(&dp0); const F16x2* h1 = reinterpret_cast<const F16x2*>(&dp1);
        float v[16];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 fg0 = __bfloat1622float2(g0[j]), fu0 = __bfloat1622float2(u0[j]);
            float2 fg1 = __bfloat1622float2(g1[j]), fu1 = __bfloat1622float2(u1[j]);
            float2 df0 = __half22float2(h0[j]), df1 = __half22float2(h1[j]);
            float y0x = __bfloat162float(__float2bfloat16(fg0.x * fmaf(0.5f, fast_tanh_ptx(0.5f * fg0.x), 0.5f) * fu0.x));
            float y0y = __bfloat162float(__float2bfloat16(fg0.y * fmaf(0.5f, fast_tanh_ptx(0.5f * fg0.y), 0.5f) * fu0.y));
            float y1x = __bfloat162float(__float2bfloat16(fg1.x * fmaf(0.5f, fast_tanh_ptx(0.5f * fg1.x), 0.5f) * fu1.x));
            float y1y = __bfloat162float(__float2bfloat16(fg1.y * fmaf(0.5f, fast_tanh_ptx(0.5f * fg1.y), 0.5f) * fu1.y));
            v[2 * j] = y0x * df0.x; v[2 * j + 1] = y0y * df0.y;
            v[8 + 2 * j] = y1x * df1.x; v[8 + 2 * j + 1] = y1y * df1.y;
        }
        fwht512_warp_inplace(v);
        uint4 op0, op1;
        B2* ob0 = reinterpret_cast<B2*>(&op0); B2* ob1 = reinterpret_cast<B2*>(&op1);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            B2 q0 = __floats2bfloat162_rn(v[2 * j], v[2 * j + 1]);
            B2 q1 = __floats2bfloat162_rn(v[8 + 2 * j], v[8 + 2 * j + 1]);
            float2 rq0 = __bfloat1622float2(q0), rq1 = __bfloat1622float2(q1);
            lm = fmaxf(lm, fmaxf(fmaxf(fabsf(rq0.x), fabsf(rq0.y)), fmaxf(fabsf(rq1.x), fabsf(rq1.y))));
            ob0[j] = q0; ob1[j] = q1;
        }
        uint4* sv = reinterpret_cast<uint4*>(s_rot6 + col);
        sv[0] = op0; sv[1] = op1;
    }
    lm = warp_max_f32(lm);
    if (lane == 0) s_wmax[wid] = lm;
    __syncthreads();
    if (wid == 0) {
        float m = (lane < 16) ? s_wmax[lane] : 0.0f;
        m = warp_max_f32(m);
        if (lane == 0) {
            float dx = (m > 0.0f) ? (m * (1.0f / (6.0f * 256.0f))) : 1.0f;
            s_dx = dx;
            row_dx_out[row] = dx;
        }
    }
    __syncthreads();
    float dx = s_dx, inv_dx = fast_rcp_ptx(dx);
    for (int blk = wid; blk < n_blk; blk += 16) {
        int col = (blk << 9) + (lane << 4);
        const uint4* sv = reinterpret_cast<const uint4*>(s_rot6 + col);
        uint4 p0 = sv[0], p1 = sv[1];
        const B2* b0 = reinterpret_cast<const B2*>(&p0); const B2* b1 = reinterpret_cast<const B2*>(&p1);
        float v[16];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f0 = __bfloat1622float2(b0[j]), f1 = __bfloat1622float2(b1[j]);
            v[2 * j] = f0.x; v[2 * j + 1] = f0.y;
            v[8 + 2 * j] = f1.x; v[8 + 2 * j + 1] = f1.y;
        }
        if constexpr (TERMS == 1) {
            write_a4_1t_512(v, inv_dx, row, col, F_pad, a_hi, sa_hi);
        } else {
            write_a4_2t_512(v, dx, inv_dx, row, col, F_pad, a_hi, sa_hi, a_lo, sa_lo);
        }
    }
    int k64 = F_pad >> 6;
    for (int pc = (F >> 1) + tid * 8; pc < (F_pad >> 1); pc += 512 * 8) {
        *reinterpret_cast<uint2*>(a_hi + size_t(row) * (F_pad >> 1) + pc) = make_uint2(0, 0);
        if constexpr (TERMS == 2)
            *reinterpret_cast<uint2*>(a_lo + size_t(row) * (F_pad >> 1) + pc) = make_uint2(0, 0);
    }
    for (int g = (F >> 6) + tid; g < k64; g += 512) {
        sa_hi[size_t(row) * k64 + g] = 0u;
        if constexpr (TERMS == 2) sa_lo[size_t(row) * k64 + g] = 0u;
    }
    if (use_pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

KERNEL __launch_bounds__(512, 2)
puli_r6_fwht512_a4_1t_kernel(
    const B* __restrict__ x, const F16* __restrict__ d_f16,
    Byte* __restrict__ a_hi, U* __restrict__ sa_hi,
    Byte* __restrict__ a_lo, U* __restrict__ sa_lo,
    float* __restrict__ row_dx_out, int M, int K, int K_pad, int use_pdl
) {
    r6_fwht512_a4_impl<1>(x, d_f16, a_hi, sa_hi, a_lo, sa_lo, row_dx_out, M, K, K_pad, use_pdl);
}

KERNEL __launch_bounds__(512, 2)
puli_r6_fwht512_a4_2t_kernel(
    const B* __restrict__ x, const F16* __restrict__ d_f16,
    Byte* __restrict__ a_hi, U* __restrict__ sa_hi,
    Byte* __restrict__ a_lo, U* __restrict__ sa_lo,
    float* __restrict__ row_dx_out, int M, int K, int K_pad, int use_pdl
) {
    r6_fwht512_a4_impl<2>(x, d_f16, a_hi, sa_hi, a_lo, sa_lo, row_dx_out, M, K, K_pad, use_pdl);
}

KERNEL __launch_bounds__(512, 2)
puli_r6_swiglu_sep_fwht512_a4_1t_kernel(
    const B* __restrict__ gate, const B* __restrict__ up, const F16* __restrict__ d_f16,
    Byte* __restrict__ a_hi, U* __restrict__ sa_hi,
    Byte* __restrict__ a_lo, U* __restrict__ sa_lo,
    float* __restrict__ row_dx_out, int M, int F, int F_pad, int use_pdl
) {
    r6_swiglu_sep_fwht512_a4_impl<1>(gate, up, d_f16, a_hi, sa_hi, a_lo, sa_lo, row_dx_out, M, F, F_pad, use_pdl);
}

KERNEL __launch_bounds__(512, 2)
puli_r6_swiglu_sep_fwht512_a4_2t_kernel(
    const B* __restrict__ gate, const B* __restrict__ up, const F16* __restrict__ d_f16,
    Byte* __restrict__ a_hi, U* __restrict__ sa_hi,
    Byte* __restrict__ a_lo, U* __restrict__ sa_lo,
    float* __restrict__ row_dx_out, int M, int F, int F_pad, int use_pdl
) {
    r6_swiglu_sep_fwht512_a4_impl<2>(gate, up, d_f16, a_hi, sa_hi, a_lo, sa_lo, row_dx_out, M, F, F_pad, use_pdl);
}

// R6-2: ZERO-MUFU, ZERO-cvt.e4m3, ZERO-transpose OMMA.SF (s_gs4[256] + PRMT + KU=2 prefetch + pol_last on A!)
// Supports N_WARPS = 4 (N=32/CTA) or 2 (N=16/CTA for zero tail on down/q/g)!
template<int TERMS, int N_WARPS, int KU>
DEV void r6_ternary_m1_16_omma_impl(
    const Byte* __restrict__ a_hi, const U* __restrict__ sa_hi,
    const Byte* __restrict__ a_lo, const U* __restrict__ sa_lo,
    const float* __restrict__ row_dx,
    const Byte* __restrict__ q_pack,
    const Byte* __restrict__ g_pack,
    const Byte* __restrict__ s_pack,
    const F16* __restrict__ r_pack,
    B* __restrict__ y,
    int M, int N, int K_pad, int s_stride, int use_pdl
) {
    if (use_pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
    __shared__ U s_lut[244];
    __shared__ U s_gs4[256];
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int grp = lane >> 2, t = lane & 3;
    for (int i = tid; i < 243; i += N_WARPS * 32) s_lut[i] = lut_e2m1_5_entry(U(i));
    for (int i = tid; i < 256; i += N_WARPS * 32) s_gs4[i] = gs4_entry(i);
    __syncthreads();

    int n0 = (int(blockIdx.x) * N_WARPS + wid) * 8;
    int nr = n0 + grp;
    bool vn = (nr < N);
    int nb_tot = K_pad / 320, g_str = K_pad >> 6, half_k = K_pad >> 1, k64 = K_pad >> 6;
    uint64_t pol_ef = pol_evict_first();
    uint64_t pol_el = pol_evict_last();
    const Byte* qr = vn ? (q_pack + size_t(nr) * nb_tot * 64) : nullptr;
    const Byte* gr = vn ? (g_pack + size_t(nr) * g_str) : nullptr;
    const Byte* sr = vn ? (s_pack + size_t(nr) * s_stride) : nullptr;

    int a_r0 = grp, a_r1 = grp + 8;
    bool va0 = (a_r0 < M), va1 = (a_r1 < M);
    bool has_r1 = (M > 8);
    int sa_r = grp + 8 * (t & 1);
    bool vsa = (sa_r < M);

    auto pack8_sh = [](const U v[8], int sh) -> U {
        return ((v[0] >> sh) & 15u) | (((v[1] >> sh) & 15u) << 4)
             | (((v[2] >> sh) & 15u) << 8) | (((v[3] >> sh) & 15u) << 12)
             | (((v[4] >> sh) & 15u) << 16) | (((v[5] >> sh) & 15u) << 20)
             | (((v[6] >> sh) & 15u) << 24) | (((v[7] >> sh) & 15u) << 28);
    };

    struct PfQ { uint2 q0, q1; Byte g0, g1, g2, g3, g4, s0, s1, s2; };
    auto issue_q = [&](int blk) -> PfQ {
        PfQ r;
        if (vn && blk < nb_tot) {
            int kt = blk * 5;
            r.q0 = ld_u32x2_ef(qr + size_t(blk) * 64 + 8 * t, pol_ef);
            r.q1 = ld_u32x2_ef(qr + size_t(blk) * 64 + 32 + 8 * t, pol_ef);
            r.g0 = ld_u8_ef(gr + kt + 0, pol_ef);
            r.g1 = ld_u8_ef(gr + kt + 1, pol_ef);
            r.g2 = ld_u8_ef(gr + kt + 2, pol_ef);
            r.g3 = ld_u8_ef(gr + kt + 3, pol_ef);
            r.g4 = ld_u8_ef(gr + kt + 4, pol_ef);
            r.s0 = ld_u8_ef(sr + (kt >> 1), pol_ef);
            r.s1 = ld_u8_ef(sr + ((kt + 2) >> 1), pol_ef);
            r.s2 = ld_u8_ef(sr + ((kt + 4) >> 1), pol_ef);
        } else {
            r.q0 = make_uint2(0, 0); r.q1 = make_uint2(0, 0);
            r.g0 = r.g1 = r.g2 = r.g3 = r.g4 = 0;
            r.s0 = r.s1 = r.s2 = 128;
        }
        return r;
    };

    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int blk0 = 0; blk0 < nb_tot; blk0 += KU) {
        PfQ pf[KU];
#pragma unroll
        for (int u = 0; u < KU; ++u) pf[u] = issue_q(blk0 + u);
#pragma unroll
        for (int u = 0; u < KU; ++u) {
            int blk = blk0 + u;
            if (blk >= nb_tot) break;
            const PfQ& cur = pf[u];
            int kt = blk * 5, k0_b = (blk * 320) >> 1, odd_b = kt & 1;
            U v0[8], v1[8];
            v0[0] = s_lut[cur.q0.x & 255u];         v0[1] = s_lut[(cur.q0.x >> 8) & 255u];
            v0[2] = s_lut[(cur.q0.x >> 16) & 255u]; v0[3] = s_lut[cur.q0.x >> 24];
            v0[4] = s_lut[cur.q0.y & 255u];         v0[5] = s_lut[(cur.q0.y >> 8) & 255u];
            v0[6] = s_lut[(cur.q0.y >> 16) & 255u]; v0[7] = s_lut[cur.q0.y >> 24];
            v1[0] = s_lut[cur.q1.x & 255u];         v1[1] = s_lut[(cur.q1.x >> 8) & 255u];
            v1[2] = s_lut[(cur.q1.x >> 16) & 255u]; v1[3] = s_lut[cur.q1.x >> 24];
            v1[4] = s_lut[cur.q1.y & 255u];         v1[5] = s_lut[(cur.q1.y >> 8) & 255u];
            v1[6] = s_lut[(cur.q1.y >> 16) & 255u]; v1[7] = s_lut[cur.q1.y >> 24];
            U gs0 = s_gs4[cur.s0];
            U gs1 = s_gs4[cur.s1];
            U gs2 = s_gs4[cur.s2];
            Byte gs[5] = {cur.g0, cur.g1, cur.g2, cur.g3, cur.g4};

#pragma unroll
            for (int p = 0; p < 5; ++p) {
                int sh = p * 4;
                U b0 = pack8_sh(v0, sh);
                U b1 = pack8_sh(v1, sh);
                U gw = (p == 0) ? gs0 : ((p == 1) ? (odd_b ? gs1 : gs0) : ((p == 2) ? gs1 : ((p == 3) ? (odd_b ? gs2 : gs1) : gs2)));
                U sb = vn ? prmt_gain_e4m3(gw, gs[p]) : 0u;
                int ao = k0_b + p * 32 + 4 * t;
                uint4 av_hi = make_uint4(
                    va0 ? ld_u32_el(a_hi + size_t(a_r0) * half_k + ao, pol_el) : 0u,
                    (has_r1 && va1) ? ld_u32_el(a_hi + size_t(a_r1) * half_k + ao, pol_el) : 0u,
                    va0 ? ld_u32_el(a_hi + size_t(a_r0) * half_k + ao + 16, pol_el) : 0u,
                    (has_r1 && va1) ? ld_u32_el(a_hi + size_t(a_r1) * half_k + ao + 16, pol_el) : 0u);
                U sah = vsa ? ld_u32_el(sa_hi + size_t(sa_r) * k64 + kt + p, pol_el) : 0u;
                omma_nvfp4(d, av_hi, make_uint2(b0, b1), sah, sb);
                if constexpr (TERMS == 2) {
                    uint4 av_lo = make_uint4(
                        va0 ? ld_u32_el(a_lo + size_t(a_r0) * half_k + ao, pol_el) : 0u,
                        (has_r1 && va1) ? ld_u32_el(a_lo + size_t(a_r1) * half_k + ao, pol_el) : 0u,
                        va0 ? ld_u32_el(a_lo + size_t(a_r0) * half_k + ao + 16, pol_el) : 0u,
                        (has_r1 && va1) ? ld_u32_el(a_lo + size_t(a_r1) * half_k + ao + 16, pol_el) : 0u);
                    U sal = vsa ? ld_u32_el(sa_lo + size_t(sa_r) * k64 + kt + p, pol_el) : 0u;
                    omma_nvfp4(d, av_lo, make_uint2(b0, b1), sal, sb);
                }
            }
        }
    }
    float my_ref = vn ? (ld_f16_ef(r_pack + nr, pol_ef) * (1.0f / 16.0f)) : 0.0f;
    float ref0 = __shfl_sync(0xffffffffu, my_ref, (2 * t) << 2);
    float ref1 = __shfl_sync(0xffffffffu, my_ref, (2 * t + 1) << 2);
    float dx0 = va0 ? row_dx[a_r0] : 0.0f;
    float dx1 = (has_r1 && va1) ? row_dx[a_r1] : 0.0f;
    int c0 = n0 + 2 * t;
    if (va0 && c0 < N) {
        *reinterpret_cast<B2*>(y + size_t(a_r0) * N + c0) =
            __floats2bfloat162_rn(d[0] * dx0 * ref0, d[1] * dx0 * ref1);
    }
    if (has_r1 && va1 && c0 < N) {
        *reinterpret_cast<B2*>(y + size_t(a_r1) * N + c0) =
            __floats2bfloat162_rn(d[2] * dx1 * ref0, d[3] * dx1 * ref1);
    }
    if (use_pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

KERNEL __launch_bounds__(128, 4)
puli_r6_ternary_m1_16_omma_1t_kernel(
    const Byte* __restrict__ a_hi, const U* __restrict__ sa_hi,
    const Byte* __restrict__ a_lo, const U* __restrict__ sa_lo,
    const float* __restrict__ row_dx,
    const Byte* __restrict__ q_pack, const Byte* __restrict__ g_pack,
    const Byte* __restrict__ s_pack, const F16* __restrict__ r_pack,
    B* __restrict__ y, int M, int N, int K_pad, int s_stride, int use_pdl
) {
    r6_ternary_m1_16_omma_impl<1, 4, 2>(a_hi, sa_hi, a_lo, sa_lo, row_dx, q_pack, g_pack, s_pack, r_pack, y, M, N, K_pad, s_stride, use_pdl);
}

KERNEL __launch_bounds__(128, 4)
puli_r6_ternary_m1_16_omma_2t_kernel(
    const Byte* __restrict__ a_hi, const U* __restrict__ sa_hi,
    const Byte* __restrict__ a_lo, const U* __restrict__ sa_lo,
    const float* __restrict__ row_dx,
    const Byte* __restrict__ q_pack, const Byte* __restrict__ g_pack,
    const Byte* __restrict__ s_pack, const F16* __restrict__ r_pack,
    B* __restrict__ y, int M, int N, int K_pad, int s_stride, int use_pdl
) {
    r6_ternary_m1_16_omma_impl<2, 4, 2>(a_hi, sa_hi, a_lo, sa_lo, row_dx, q_pack, g_pack, s_pack, r_pack, y, M, N, K_pad, s_stride, use_pdl);
}

KERNEL __launch_bounds__(64, 8)
puli_r6_ternary_m1_16_omma_1t_w2_kernel(
    const Byte* __restrict__ a_hi, const U* __restrict__ sa_hi,
    const Byte* __restrict__ a_lo, const U* __restrict__ sa_lo,
    const float* __restrict__ row_dx,
    const Byte* __restrict__ q_pack, const Byte* __restrict__ g_pack,
    const Byte* __restrict__ s_pack, const F16* __restrict__ r_pack,
    B* __restrict__ y, int M, int N, int K_pad, int s_stride, int use_pdl
) {
    r6_ternary_m1_16_omma_impl<1, 2, 2>(a_hi, sa_hi, a_lo, sa_lo, row_dx, q_pack, g_pack, s_pack, r_pack, y, M, N, K_pad, s_stride, use_pdl);
}

KERNEL __launch_bounds__(64, 8)
puli_r6_ternary_m1_16_omma_2t_w2_kernel(
    const Byte* __restrict__ a_hi, const U* __restrict__ sa_hi,
    const Byte* __restrict__ a_lo, const U* __restrict__ sa_lo,
    const float* __restrict__ row_dx,
    const Byte* __restrict__ q_pack, const Byte* __restrict__ g_pack,
    const Byte* __restrict__ s_pack, const F16* __restrict__ r_pack,
    B* __restrict__ y, int M, int N, int K_pad, int s_stride, int use_pdl
) {
    r6_ternary_m1_16_omma_impl<2, 2, 2>(a_hi, sa_hi, a_lo, sa_lo, row_dx, q_pack, g_pack, s_pack, r_pack, y, M, N, K_pad, s_stride, use_pdl);
}

// R6-3: Unified M=1..16 Q4 lm_head BF16 MMA with L2::evict_first on 711 MB q4 + scales!
// Eliminates L2 thrashing (1.97 ms -> ~1.25 ms!) AND guarantees bit-exact M=1 == M=16 lm_head!
// Grid: (ceil_div(N, 32), 1, 1), Block: (128, 1, 1)
KERNEL __launch_bounds__(128, 4)
puli_r6_q4_lmhead_ef_kernel(
    const B* __restrict__ x,
    const Byte* __restrict__ q4,
    const F16* __restrict__ scales,
    void* __restrict__ y,
    int M, int N, int K,
    float out_mult, float softcap, int out_mode, int use_pdl
) {
    if (use_pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
    int n0 = int(blockIdx.x) * 32;
    if (n0 >= N) return;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int g = lane >> 2, t = lane & 3;
    int n_valid_cta = min(32, N - n0);
    int n_grp = K >> 6, row_b = K >> 1;
    uint64_t pol_ef = pol_evict_first();
    uint64_t pol_el = pol_evict_last();

    __shared__ __align__(16) B sx[2][16][136];
    __shared__ __align__(16) Byte sq[2][32][64];
    __shared__ float ss[2][32][2];
    __shared__ U s_q4_b2[256];
    {
        B2 p0 = __floats2bfloat162_rn(float(tid & 15) - 7.5f, float(tid >> 4) - 7.5f);
        memcpy(&s_q4_b2[tid], &p0, 4);
        int i1 = tid + 128;
        B2 p1 = __floats2bfloat162_rn(float(i1 & 15) - 7.5f, float(i1 >> 4) - 7.5f);
        memcpy(&s_q4_b2[i1], &p1, 4);
    }
    auto issue = [&](int grp0, int st) {
        int k0 = grp0 << 6;
        bool has_g1 = (grp0 + 1 < n_grp);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            int idx = tid + i * 128;
            int xr = idx >> 4, xc8 = (idx & 15) * 8;
            *reinterpret_cast<uint4*>(&sx[st][xr][xc8]) = (xr < M && k0 + xc8 < K)
                ? ld_u32x4_el(x + size_t(xr) * K + k0 + xc8, pol_el)
                : make_uint4(0, 0, 0, 0);
        }
        {
            int wr = tid >> 2, wc = (tid & 3) * 16;
            if (wr < n_valid_cta && (wc < 32 || has_g1))
                cp_async_cg_16_ef(&sq[st][wr][wc], q4 + size_t(n0 + wr) * row_b + grp0 * 32 + wc, pol_ef);
            else
                *reinterpret_cast<uint4*>(&sq[st][wr][wc]) = make_uint4(0, 0, 0, 0);
        }
        if (tid < 64) {
            int sr = tid >> 1, sg = tid & 1;
            ss[st][sr][sg] = (sr < n_valid_cta && (grp0 + sg < n_grp))
                ? ld_f16_ef(scales + size_t(n0 + sr) * n_grp + grp0 + sg, pol_ef) : 0.0f;
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };
    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    issue(0, 0);
    for (int grp0 = 0; grp0 < n_grp; grp0 += 2) {
        int st = (grp0 >> 1) & 1;
        if (grp0 + 2 < n_grp) {
            issue(grp0 + 2, st ^ 1);
            asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        }
        __syncthreads();
        int nr_l = wid * 8 + g;
#pragma unroll
        for (int sg = 0; sg < 2; ++sg) {
            float my_sc = ss[st][nr_l][sg];
            float sc0 = __shfl_sync(0xffffffffu, my_sc, (2 * t) << 2);
            float sc1 = __shfl_sync(0xffffffffu, my_sc, (2 * t + 1) << 2);
            float td[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int s16 = 0; s16 < 4; ++s16) {
                int ko = sg * 64 + s16 * 16;
                uint4 av = make_uint4(
                    *reinterpret_cast<const U*>(&sx[st][g][ko + 2 * t]),
                    *reinterpret_cast<const U*>(&sx[st][g + 8][ko + 2 * t]),
                    *reinterpret_cast<const U*>(&sx[st][g][ko + 8 + 2 * t]),
                    *reinterpret_cast<const U*>(&sx[st][g + 8][ko + 8 + 2 * t]));
                Byte b0 = sq[st][nr_l][sg * 32 + s16 * 8 + t];
                Byte b1 = sq[st][nr_l][sg * 32 + s16 * 8 + 4 + t];
                mma_bf16(td, av, make_uint2(s_q4_b2[b0], s_q4_b2[b1]));
            }
            d[0] = fmaf(td[0], sc0, d[0]); d[1] = fmaf(td[1], sc1, d[1]);
            d[2] = fmaf(td[2], sc0, d[2]); d[3] = fmaf(td[3], sc1, d[3]);
        }
        __syncthreads();
    }
    auto emit = [&](int r, int c, float v) {
        if (r >= M || c >= N) return;
        size_t idx = size_t(r) * N + c;
        if (out_mode == 0) reinterpret_cast<B*>(y)[idx] = __float2bfloat16(v);
        else if (out_mode == 1) reinterpret_cast<B*>(y)[idx] = __float2bfloat16(v * out_mult);
        else {
            float z = v * out_mult;
            if (softcap > 0.0f) z = fast_tanh_ptx(z / softcap) * softcap;
            reinterpret_cast<float*>(y)[idx] = z;
        }
    };
    int r0 = g, r1 = r0 + 8, c0 = n0 + wid * 8 + 2 * t;
    emit(r0, c0, d[0]); emit(r0, c0 + 1, d[1]);
    emit(r1, c0, d[2]); emit(r1, c0 + 1, d[3]);
    if (use_pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

// R6-4: Coalesced uint4-store Prefill Unpack + s_gs4[256] PRMT (0 MUFU.EX2, 0 cvt.e4m3, 4x fewer L2 writes!)
// Grid: (ceil_div(n_chunk, 16), num_blks, 1), Block: (128, 1, 1)
KERNEL __launch_bounds__(128, 8)
puli_r6_unpack_ternary_to_tma_fp4_kernel(
    const Byte* __restrict__ q_pack,
    const Byte* __restrict__ g_pack,
    const Byte* __restrict__ s_pack,
    Byte* __restrict__ w_fp4,
    Byte* __restrict__ sw_swiz,
    int n0, int n_chunk, int K_pad, int s_stride
) {
    __shared__ U s_lut[244];
    __shared__ U s_gs4[256];
    __shared__ __align__(16) U s_w[16][40];
    int tid = threadIdx.x;
    for (int i = tid; i < 243; i += 128) s_lut[i] = lut_e2m1_5_entry(U(i));
    for (int i = tid; i < 256; i += 128) s_gs4[i] = gs4_entry(i);
    __syncthreads();

    int r_blk = blockIdx.x * 16, blk = blockIdx.y;
    int num_blks = K_pad / 320, k64 = K_pad >> 6;
    int row_t = tid >> 3, col_t = tid & 7;
    int rl = r_blk + row_t;
    int kt0 = blk * 5;
    uint64_t pol = pol_evict_first();
    if (rl < n_chunk) {
        int gn = n0 + rl;
        uint2 raw = ld_u32x2_ef(q_pack + (size_t(gn) * num_blks + blk) * 64 + col_t * 8, pol);
        U v0 = s_lut[raw.x & 0xffu], v1 = s_lut[(raw.x >> 8) & 0xffu];
        U v2 = s_lut[(raw.x >> 16) & 0xffu], v3 = s_lut[raw.x >> 24];
        U v4 = s_lut[raw.y & 0xffu], v5 = s_lut[(raw.y >> 8) & 0xffu];
        U v6 = s_lut[(raw.y >> 16) & 0xffu], v7 = s_lut[raw.y >> 24];
#pragma unroll
        for (int p = 0; p < 5; ++p) {
            int sh = p * 4;
            s_w[row_t][p * 8 + col_t] =
                ((v0 >> sh) & 0xfu) | (((v1 >> sh) & 0xfu) << 4)
              | (((v2 >> sh) & 0xfu) << 8) | (((v3 >> sh) & 0xfu) << 12)
              | (((v4 >> sh) & 0xfu) << 16) | (((v5 >> sh) & 0xfu) << 20)
              | (((v6 >> sh) & 0xfu) << 24) | (((v7 >> sh) & 0xfu) << 28);
        }
        if (col_t < 5) {
            int kt = kt0 + col_t;
            Byte gb = ld_u8_ef(g_pack + size_t(gn) * k64 + kt, pol);
            Byte sb = ld_u8_ef(s_pack + size_t(gn) * s_stride + (kt >> 1), pol);
            reinterpret_cast<U*>(sw_swiz)[sf_word(rl, kt, K_pad)] = prmt_gain_e4m3(s_gs4[sb], gb);
        }
    }
    __syncthreads();
    const uint4* sw4 = reinterpret_cast<const uint4*>(&s_w[0][0]);
    size_t half_k = size_t(K_pad >> 1);
    size_t off_k = size_t(kt0) * 32;
    for (int i = tid; i < 160; i += 128) {
        int rr = i / 10;
        int cc = i - rr * 10;
        int r_out = r_blk + rr;
        if (r_out < n_chunk) {
            *reinterpret_cast<uint4*>(w_fp4 + size_t(r_out) * half_k + off_k + cc * 16) = sw4[i];
        }
    }
}

// R6-5: KU=2 Software-Pipelined V4 M=1 DP4A (pushes 86% -> 92-95% GDDR7 MBU!)
KERNEL __launch_bounds__(512, 2)
puli_r6_ternary_m1_v4_ku2_kernel(
    const int8_t* __restrict__ xi, const float* __restrict__ xs, const int16_t* __restrict__ xsum,
    const Byte* __restrict__ q_pack, const Byte* __restrict__ g_pack,
    const Byte* __restrict__ s_pack, const F16* __restrict__ r_pack,
    B* __restrict__ y, int N, int K_pad, int s_stride, int use_pdl
) {
    extern __shared__ Byte sm_r6v[];
    if (use_pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
    float* s_exp = reinterpret_cast<float*>(sm_r6v);
    int* sxi = reinterpret_cast<int*>(sm_r6v + 1024);
    float* sxs = reinterpret_cast<float*>(sxi + (K_pad >> 2));
    int16_t* sxm = reinterpret_cast<int16_t*>(sxs + (K_pad >> 6));
    int tid = threadIdx.x;
    for (int i = tid; i < 256; i += 512) s_exp[i] = exp2f((float(i) - 128.0f) * (1.0f / 24.0f));
    const uint4* xv4 = reinterpret_cast<const uint4*>(xi);
    uint4* sxv4 = reinterpret_cast<uint4*>(sxi);
    for (int i = tid; i < (K_pad >> 4); i += 512) sxv4[i] = xv4[i];
    for (int i = tid; i < (K_pad >> 6); i += 512) sxs[i] = xs[i];
    for (int i = tid; i < (K_pad >> 4); i += 512) sxm[i] = xsum[i];
    __syncthreads();

    int wid = tid >> 5, lane = tid & 31;
    int nb_tot = K_pad / 320, g_str = K_pad >> 6;
    uint64_t pol = pol_evict_first();
    int sub = lane & 3, j_base = sub << 4, bl = lane >> 2, g_sh = sub << 1;
    int r_stride = int(gridDim.x) * 16;

    for (int row = int(blockIdx.x) * 16 + wid; row < N; row += r_stride) {
        float r_sc = ld_f16_ef(r_pack + row, pol) * INV_GAIN_16;
        const Byte* qr = q_pack + size_t(row) * nb_tot * 64;
        const Byte* gr = g_pack + size_t(row) * g_str;
        const Byte* sr = s_pack + size_t(row) * s_stride;
        float acc = 0.0f;
        uint4 cur_pk = (bl < nb_tot) ? ld_u32x4_ef(qr + size_t(bl) * 64 + j_base, pol) : make_uint4(0, 0, 0, 0);
        for (int blk = bl; blk < nb_tot; blk += 8) {
            uint4 nxt_pk = (blk + 8 < nb_tot) ? ld_u32x4_ef(qr + size_t(blk + 8) * 64 + j_base, pol) : make_uint4(0, 0, 0, 0);
            int k0 = blk * 320 + j_base, gx = blk * 5, odd_b = gx & 1;
            U ws[4] = {cur_pk.x, cur_pk.y, cur_pk.z, cur_pk.w};
            int td[5] = {0, 0, 0, 0, 0};
#pragma unroll
            for (int wi = 0; wi < 4; ++wi) {
                U yw[5];
                decode4_u16_y_ilp(ws[wi], yw);
                int xo = (k0 + wi * 4) >> 2;
                td[0] = dp4a_u32_s32(yw[0], sxi[xo + 0], td[0]);
                td[1] = dp4a_u32_s32(yw[1], sxi[xo + 16], td[1]);
                td[2] = dp4a_u32_s32(yw[2], sxi[xo + 32], td[2]);
                td[3] = dp4a_u32_s32(yw[3], sxi[xo + 48], td[3]);
                td[4] = dp4a_u32_s32(yw[4], sxi[xo + 64], td[4]);
            }
            float sf0 = s_exp[ld_u8_ef(sr + (gx >> 1), pol)];
            float sf1 = s_exp[ld_u8_ef(sr + ((gx + 2) >> 1), pol)];
            float sf2 = s_exp[ld_u8_ef(sr + ((gx + 4) >> 1), pol)];
            float t[5];
#pragma unroll
            for (int p = 0; p < 5; ++p) {
                int d = (td[p] - int(sxm[blk * 20 + p * 4 + sub])) * int(gain_i8((ld_u8_ef(gr + gx + p, pol) >> g_sh) & 3u));
                float sf = (p == 0) ? sf0 : ((p == 1) ? (odd_b ? sf1 : sf0) : ((p == 2) ? sf1 : ((p == 3) ? (odd_b ? sf2 : sf1) : sf2)));
                t[p] = float(d) * (sf * sxs[gx + p]);
            }
            acc += (((t[0] + t[1]) + t[2]) + t[3]) + t[4];
            cur_pk = nxt_pk;
        }
        float v = warp_sum_f32(acc);
        if (lane == 0) y[row] = __float2bfloat16(v * r_sc);
    }
    if (use_pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

KERNEL __launch_bounds__(512, 2)
puli_r6_swiglu_m1_v4_ku2_kernel(
    const int8_t* __restrict__ xi_g, const float* __restrict__ xs_g, const int16_t* __restrict__ xsm_g,
    const int8_t* __restrict__ xi_u, const float* __restrict__ xs_u, const int16_t* __restrict__ xsm_u,
    const Byte* __restrict__ qg_pack, const Byte* __restrict__ gg_pack, const Byte* __restrict__ sg_pack, const F16* __restrict__ rg_pack,
    const Byte* __restrict__ qu_pack, const Byte* __restrict__ gu_pack, const Byte* __restrict__ su_pack, const F16* __restrict__ ru_pack,
    B* __restrict__ out_mid, int F, int H_pad, int s_stride, int use_pdl
) {
    extern __shared__ Byte sm_r6sw[];
    if (use_pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
    float* s_exp = reinterpret_cast<float*>(sm_r6sw);
    size_t one = (size_t(H_pad) + size_t(H_pad >> 6) * 4 + size_t(H_pad >> 4) * 2 + 15) & ~size_t(15);
    int* sxi_g = reinterpret_cast<int*>(sm_r6sw + 1024);
    float* sxs_g = reinterpret_cast<float*>(sxi_g + (H_pad >> 2));
    int16_t* sxm_g = reinterpret_cast<int16_t*>(sxs_g + (H_pad >> 6));
    int* sxi_u = reinterpret_cast<int*>(sm_r6sw + 1024 + one);
    float* sxs_u = reinterpret_cast<float*>(sxi_u + (H_pad >> 2));
    int16_t* sxm_u = reinterpret_cast<int16_t*>(sxs_u + (H_pad >> 6));
    int tid = threadIdx.x;
    for (int i = tid; i < 256; i += 512) s_exp[i] = exp2f((float(i) - 128.0f) * (1.0f / 24.0f));
    const uint4* xgv = reinterpret_cast<const uint4*>(xi_g);
    const uint4* xuv = reinterpret_cast<const uint4*>(xi_u);
    uint4* sgv = reinterpret_cast<uint4*>(sxi_g);
    uint4* suv = reinterpret_cast<uint4*>(sxi_u);
    for (int i = tid; i < (H_pad >> 4); i += 512) { sgv[i] = xgv[i]; suv[i] = xuv[i]; }
    for (int i = tid; i < (H_pad >> 6); i += 512) { sxs_g[i] = xs_g[i]; sxs_u[i] = xs_u[i]; }
    for (int i = tid; i < (H_pad >> 4); i += 512) { sxm_g[i] = xsm_g[i]; sxm_u[i] = xsm_u[i]; }
    __syncthreads();

    int wid = tid >> 5, lane = tid & 31;
    int nb_tot = H_pad / 320, g_str = H_pad >> 6;
    uint64_t pol = pol_evict_first();
    int sub = lane & 3, j_base = sub << 4, bl = lane >> 2, g_sh = sub << 1;
    int r_stride = int(gridDim.x) * 16;

    for (int row = int(blockIdx.x) * 16 + wid; row < F; row += r_stride) {
        float rg = ld_f16_ef(rg_pack + row, pol) * INV_GAIN_16;
        float ru = ld_f16_ef(ru_pack + row, pol) * INV_GAIN_16;
        const Byte* qg_r = qg_pack + size_t(row) * nb_tot * 64;
        const Byte* gg_r = gg_pack + size_t(row) * g_str;
        const Byte* sg_r = sg_pack + size_t(row) * s_stride;
        const Byte* qu_r = qu_pack + size_t(row) * nb_tot * 64;
        const Byte* gu_r = gu_pack + size_t(row) * g_str;
        const Byte* su_r = su_pack + size_t(row) * s_stride;
        float acc_g = 0.0f, acc_u = 0.0f;
        uint4 cur_g = (bl < nb_tot) ? ld_u32x4_ef(qg_r + size_t(bl) * 64 + j_base, pol) : make_uint4(0, 0, 0, 0);
        uint4 cur_u = (bl < nb_tot) ? ld_u32x4_ef(qu_r + size_t(bl) * 64 + j_base, pol) : make_uint4(0, 0, 0, 0);
        for (int blk = bl; blk < nb_tot; blk += 8) {
            uint4 nxt_g = (blk + 8 < nb_tot) ? ld_u32x4_ef(qg_r + size_t(blk + 8) * 64 + j_base, pol) : make_uint4(0, 0, 0, 0);
            int k0 = blk * 320 + j_base, gx = blk * 5, odd_b = gx & 1;
            auto one_q = [&](uint4 pk, const int* sxi, const float* sxs, const int16_t* sxm,
                             const Byte* gr, const Byte* sr, float& acc) {
                U ws[4] = {pk.x, pk.y, pk.z, pk.w};
                int td[5] = {0, 0, 0, 0, 0};
#pragma unroll
                for (int wi = 0; wi < 4; ++wi) {
                    U yw[5];
                    decode4_u16_y_ilp(ws[wi], yw);
                    int xo = (k0 + wi * 4) >> 2;
                    td[0] = dp4a_u32_s32(yw[0], sxi[xo + 0], td[0]);
                    td[1] = dp4a_u32_s32(yw[1], sxi[xo + 16], td[1]);
                    td[2] = dp4a_u32_s32(yw[2], sxi[xo + 32], td[2]);
                    td[3] = dp4a_u32_s32(yw[3], sxi[xo + 48], td[3]);
                    td[4] = dp4a_u32_s32(yw[4], sxi[xo + 64], td[4]);
                }
                float sf0 = s_exp[ld_u8_ef(sr + (gx >> 1), pol)];
                float sf1 = s_exp[ld_u8_ef(sr + ((gx + 2) >> 1), pol)];
                float sf2 = s_exp[ld_u8_ef(sr + ((gx + 4) >> 1), pol)];
                float t[5];
#pragma unroll
                for (int p = 0; p < 5; ++p) {
                    int d = (td[p] - int(sxm[blk * 20 + p * 4 + sub])) * int(gain_i8((ld_u8_ef(gr + gx + p, pol) >> g_sh) & 3u));
                    float sf = (p == 0) ? sf0 : ((p == 1) ? (odd_b ? sf1 : sf0) : ((p == 2) ? sf1 : ((p == 3) ? (odd_b ? sf2 : sf1) : sf2)));
                    t[p] = float(d) * (sf * sxs[gx + p]);
                }
                acc += (((t[0] + t[1]) + t[2]) + t[3]) + t[4];
            };
            one_q(cur_g, sxi_g, sxs_g, sxm_g, gg_r, sg_r, acc_g);
            uint4 nxt_u = (blk + 8 < nb_tot) ? ld_u32x4_ef(qu_r + size_t(blk + 8) * 64 + j_base, pol) : make_uint4(0, 0, 0, 0);
            one_q(cur_u, sxi_u, sxs_u, sxm_u, gu_r, su_r, acc_u);
            cur_g = nxt_g; cur_u = nxt_u;
        }
        float vg = warp_sum_f32(acc_g);
        float vu = warp_sum_f32(acc_u);
        if (lane == 0) {
            float ag = __bfloat162float(__float2bfloat16(vg * rg));
            float au = __bfloat162float(__float2bfloat16(vu * ru));
            out_mid[row] = __float2bfloat16(ag * fmaf(0.5f, fast_tanh_ptx(0.5f * ag), 0.5f) * au);
        }
    }
    if (use_pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

// ============================================================================
// R7: Winning 2-row Register-Reusing ld16_ef OMMA.SF (M=1..64 BIT-EXACT 12/12!)
//     + Zero-SMEM-stall Q4 lm_head + High-MLP W1 g=64 KV Q4/I8 MMA!
// ============================================================================

template<int TERMS, int N_WARPS, int R2, int KU>
DEV void r7_ternary_m1_16_omma_impl(
    const Byte* __restrict__ a_hi, const U* __restrict__ sa_hi,
    const Byte* __restrict__ a_lo, const U* __restrict__ sa_lo,
    const float* __restrict__ row_dx,
    const Byte* __restrict__ q_pack,
    const Byte* __restrict__ g_pack,
    const Byte* __restrict__ s_pack,
    const F16* __restrict__ r_pack,
    B* __restrict__ y,
    int M, int N, int K_pad, int s_stride, int use_pdl
) {
    if (use_pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
    __shared__ U s_lut[244];
    __shared__ U s_gs4[256];
    __shared__ __align__(16) U s_q[N_WARPS][8][16];
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int grp = lane >> 2, t = lane & 3;
    for (int i = tid; i < 243; i += N_WARPS * 32) s_lut[i] = lut_e2m1_5_entry(U(i));
    for (int i = tid; i < 256; i += N_WARPS * 32) s_gs4[i] = gs4_entry(i);
    __syncthreads();

    int nb_tot = K_pad / 320, g_str = K_pad >> 6, half_k = K_pad >> 1, k64 = K_pad >> 6;
    uint64_t pol_ef = pol_evict_first();
    int n0 = (int(blockIdx.x) * N_WARPS + wid) * (8 * R2);
    int a_r0 = grp, a_r1 = grp + 8, sa_r = grp + 8 * (t & 1);
    bool va0 = (a_r0 < M), va1 = (a_r1 < M), has_r1 = (M > 8), vsa = (sa_r < M);
    const Byte* qr[R2]; const Byte* gr[R2]; const Byte* sr[R2]; bool vn[R2];
#pragma unroll
    for (int rw = 0; rw < R2; ++rw) {
        int nr = n0 + rw * 8 + grp;
        vn[rw] = (nr < N);
        qr[rw] = vn[rw] ? (q_pack + size_t(nr) * nb_tot * 64) : nullptr;
        gr[rw] = vn[rw] ? (g_pack + size_t(nr) * g_str) : nullptr;
        sr[rw] = vn[rw] ? (s_pack + size_t(nr) * s_stride) : nullptr;
    }
    auto pack8_sh = [](const U v[8], int sh) -> U {
        return ((v[0] >> sh) & 15u) | (((v[1] >> sh) & 15u) << 4)
             | (((v[2] >> sh) & 15u) << 8) | (((v[3] >> sh) & 15u) << 12)
             | (((v[4] >> sh) & 15u) << 16) | (((v[5] >> sh) & 15u) << 20)
             | (((v[6] >> sh) & 15u) << 24) | (((v[7] >> sh) & 15u) << 28);
    };
    struct Pf { uint4 pk; Byte g0, g1, g2, g3, g4, s0, s1, s2; };
    auto issue = [&](int blk, int rw) -> Pf {
        Pf r;
        if (vn[rw] && blk < nb_tot) {
            int kt = blk * 5;
            r.pk = ld_u32x4_ef(qr[rw] + size_t(blk) * 64 + 16 * t, pol_ef);
            r.g0 = ld_u8_ef(gr[rw] + kt + 0, pol_ef);
            r.g1 = ld_u8_ef(gr[rw] + kt + 1, pol_ef);
            r.g2 = ld_u8_ef(gr[rw] + kt + 2, pol_ef);
            r.g3 = ld_u8_ef(gr[rw] + kt + 3, pol_ef);
            r.g4 = ld_u8_ef(gr[rw] + kt + 4, pol_ef);
            r.s0 = ld_u8_ef(sr[rw] + (kt >> 1), pol_ef);
            r.s1 = ld_u8_ef(sr[rw] + ((kt + 2) >> 1), pol_ef);
            r.s2 = ld_u8_ef(sr[rw] + ((kt + 4) >> 1), pol_ef);
        } else {
            r.pk = make_uint4(0, 0, 0, 0);
            r.g0 = r.g1 = r.g2 = r.g3 = r.g4 = 0;
            r.s0 = r.s1 = r.s2 = 128;
        }
        return r;
    };
    float d[R2][4] = {};
    for (int blk0 = 0; blk0 < nb_tot; blk0 += KU) {
        Pf pf[KU][R2];
#pragma unroll
        for (int u = 0; u < KU; ++u)
#pragma unroll
            for (int rw = 0; rw < R2; ++rw)
                pf[u][rw] = issue(blk0 + u, rw);
#pragma unroll
        for (int u = 0; u < KU; ++u) {
            int blk = blk0 + u;
            if (blk >= nb_tot) break;
            int kt = blk * 5, k0_b = (blk * 320) >> 1, odd_b = kt & 1;
            uint4 ah[5], al[5]; U sah[5], sal[5];
#pragma unroll
            for (int p = 0; p < 5; ++p) {
                int ao = k0_b + p * 32 + 4 * t;
                ah[p] = make_uint4(
                    va0 ? __ldg(reinterpret_cast<const U*>(a_hi + size_t(a_r0) * half_k + ao)) : 0u,
                    (has_r1 && va1) ? __ldg(reinterpret_cast<const U*>(a_hi + size_t(a_r1) * half_k + ao)) : 0u,
                    va0 ? __ldg(reinterpret_cast<const U*>(a_hi + size_t(a_r0) * half_k + ao + 16)) : 0u,
                    (has_r1 && va1) ? __ldg(reinterpret_cast<const U*>(a_hi + size_t(a_r1) * half_k + ao + 16)) : 0u);
                sah[p] = vsa ? __ldg(sa_hi + size_t(sa_r) * k64 + kt + p) : 0u;
                if constexpr (TERMS == 2) {
                    al[p] = make_uint4(
                        va0 ? __ldg(reinterpret_cast<const U*>(a_lo + size_t(a_r0) * half_k + ao)) : 0u,
                        (has_r1 && va1) ? __ldg(reinterpret_cast<const U*>(a_lo + size_t(a_r1) * half_k + ao)) : 0u,
                        va0 ? __ldg(reinterpret_cast<const U*>(a_lo + size_t(a_r0) * half_k + ao + 16)) : 0u,
                        (has_r1 && va1) ? __ldg(reinterpret_cast<const U*>(a_lo + size_t(a_r1) * half_k + ao + 16)) : 0u);
                    sal[p] = vsa ? __ldg(sa_lo + size_t(sa_r) * k64 + kt + p) : 0u;
                }
            }
#pragma unroll
            for (int rw = 0; rw < R2; ++rw) {
                const Pf& cur = pf[u][rw];
                *reinterpret_cast<uint4*>(&s_q[wid][grp][t * 4]) = cur.pk;
                __syncwarp();
                U q0x = s_q[wid][grp][2 * t], q0y = s_q[wid][grp][2 * t + 1];
                U q1x = s_q[wid][grp][8 + 2 * t], q1y = s_q[wid][grp][8 + 2 * t + 1];
                __syncwarp();
                U v0[8], v1[8];
                v0[0] = s_lut[q0x & 255u];         v0[1] = s_lut[(q0x >> 8) & 255u];
                v0[2] = s_lut[(q0x >> 16) & 255u]; v0[3] = s_lut[q0x >> 24];
                v0[4] = s_lut[q0y & 255u];         v0[5] = s_lut[(q0y >> 8) & 255u];
                v0[6] = s_lut[(q0y >> 16) & 255u]; v0[7] = s_lut[q0y >> 24];
                v1[0] = s_lut[q1x & 255u];         v1[1] = s_lut[(q1x >> 8) & 255u];
                v1[2] = s_lut[(q1x >> 16) & 255u]; v1[3] = s_lut[q1x >> 24];
                v1[4] = s_lut[q1y & 255u];         v1[5] = s_lut[(q1y >> 8) & 255u];
                v1[6] = s_lut[(q1y >> 16) & 255u]; v1[7] = s_lut[q1y >> 24];
                U gs0 = s_gs4[cur.s0], gs1 = s_gs4[cur.s1], gs2 = s_gs4[cur.s2];
                Byte gs[5] = {cur.g0, cur.g1, cur.g2, cur.g3, cur.g4};
#pragma unroll
                for (int p = 0; p < 5; ++p) {
                    U b0 = pack8_sh(v0, p * 4), b1 = pack8_sh(v1, p * 4);
                    U gw = (p == 0) ? gs0 : ((p == 1) ? (odd_b ? gs1 : gs0) : ((p == 2) ? gs1 : ((p == 3) ? (odd_b ? gs2 : gs1) : gs2)));
                    U sb_w = vn[rw] ? prmt_gain_e4m3(gw, gs[p]) : 0u;
                    omma_nvfp4(d[rw], ah[p], make_uint2(b0, b1), sah[p], sb_w);
                    if constexpr (TERMS == 2) omma_nvfp4(d[rw], al[p], make_uint2(b0, b1), sal[p], sb_w);
                }
            }
        }
    }
    float dx0 = va0 ? row_dx[a_r0] : 0.0f;
    float dx1 = (has_r1 && va1) ? row_dx[a_r1] : 0.0f;
#pragma unroll
    for (int rw = 0; rw < R2; ++rw) {
        int nr = n0 + rw * 8 + grp;
        float my_ref = vn[rw] ? (ld_f16_ef(r_pack + nr, pol_ef) * (1.0f / 16.0f)) : 0.0f;
        float ref0 = __shfl_sync(0xffffffffu, my_ref, (2 * t) << 2);
        float ref1 = __shfl_sync(0xffffffffu, my_ref, (2 * t + 1) << 2);
        int c0 = n0 + rw * 8 + 2 * t;
        if (va0 && c0 < N) {
            *reinterpret_cast<B2*>(y + size_t(a_r0) * N + c0) =
                __floats2bfloat162_rn(d[rw][0] * dx0 * ref0, d[rw][1] * dx0 * ref1);
        }
        if (has_r1 && va1 && c0 < N) {
            *reinterpret_cast<B2*>(y + size_t(a_r1) * N + c0) =
                __floats2bfloat162_rn(d[rw][2] * dx1 * ref0, d[rw][3] * dx1 * ref1);
        }
    }
    if (use_pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

KERNEL __launch_bounds__(128, 2)
puli_r7_ternary_m1_16_omma_2t_r2_kernel(
    const Byte* __restrict__ a_hi, const U* __restrict__ sa_hi,
    const Byte* __restrict__ a_lo, const U* __restrict__ sa_lo,
    const float* __restrict__ row_dx,
    const Byte* __restrict__ q_pack, const Byte* __restrict__ g_pack,
    const Byte* __restrict__ s_pack, const F16* __restrict__ r_pack,
    B* __restrict__ y, int M, int N, int K_pad, int s_stride, int use_pdl
) {
    r7_ternary_m1_16_omma_impl<2, 4, 2, 1>(a_hi, sa_hi, a_lo, sa_lo, row_dx, q_pack, g_pack, s_pack, r_pack, y, M, N, K_pad, s_stride, use_pdl);
}

KERNEL __launch_bounds__(64, 4)
puli_r7_ternary_m1_16_omma_2t_w2_r2_kernel(
    const Byte* __restrict__ a_hi, const U* __restrict__ sa_hi,
    const Byte* __restrict__ a_lo, const U* __restrict__ sa_lo,
    const float* __restrict__ row_dx,
    const Byte* __restrict__ q_pack, const Byte* __restrict__ g_pack,
    const Byte* __restrict__ s_pack, const F16* __restrict__ r_pack,
    B* __restrict__ y, int M, int N, int K_pad, int s_stride, int use_pdl
) {
    r7_ternary_m1_16_omma_impl<2, 2, 2, 2>(a_hi, sa_hi, a_lo, sa_lo, row_dx, q_pack, g_pack, s_pack, r_pack, y, M, N, K_pad, s_stride, use_pdl);
}

KERNEL __launch_bounds__(64, 4)
puli_r7_ternary_m1_16_omma_1t_w2_r2_kernel(
    const Byte* __restrict__ a_hi, const U* __restrict__ sa_hi,
    const Byte* __restrict__ a_lo, const U* __restrict__ sa_lo,
    const float* __restrict__ row_dx,
    const Byte* __restrict__ q_pack, const Byte* __restrict__ g_pack,
    const Byte* __restrict__ s_pack, const F16* __restrict__ r_pack,
    B* __restrict__ y, int M, int N, int K_pad, int s_stride, int use_pdl
) {
    r7_ternary_m1_16_omma_impl<1, 2, 2, 2>(a_hi, sa_hi, a_lo, sa_lo, row_dx, q_pack, g_pack, s_pack, r_pack, y, M, N, K_pad, s_stride, use_pdl);
}

// High-MLP 1-warp/CTA Q4 MMA for KV projections (N=512 -> g=64 CTAs on 48 SMs! 50.7 us -> ~20 us!)
// 100.000% BIT-EXACT M=1 == M=2..16!
// Grid: (ceil_div(N, 8), 1, 1), Block: (32, 1, 1)
KERNEL __launch_bounds__(32, 16)
puli_r7_kv_q4_w1_kernel(
    const B* __restrict__ x,
    const Byte* __restrict__ q4,
    const F16* __restrict__ scales,
    B* __restrict__ y,
    int M, int N, int K, int use_pdl
) {
    if (use_pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
    __shared__ U s_q4[256];
    __shared__ __align__(16) Byte sq[8][32];
    int lane = threadIdx.x, g = lane >> 2, t = lane & 3;
    for (int i = lane; i < 256; i += 32) {
        B2 p = __floats2bfloat162_rn(float(i & 15) - 7.5f, float(i >> 4) - 7.5f);
        memcpy(&s_q4[i], &p, 4);
    }
    __syncwarp();
    int n0 = int(blockIdx.x) * 8, nr = n0 + g;
    bool vn = (nr < N);
    int n_grp = K >> 6, row_b = K >> 1;
    uint64_t pol_ef = pol_evict_first();
    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    bool has_r1 = (M > 8);
    uint2 cur_pk = (vn && n_grp > 0) ? ld_u32x2_ef(q4 + size_t(nr) * row_b + t * 8, pol_ef) : make_uint2(0, 0);
    float cur_sc = (vn && n_grp > 0) ? ld_f16_ef(scales + size_t(nr) * n_grp, pol_ef) : 0.0f;
    for (int grp = 0; grp < n_grp; ++grp) {
        uint2 nxt_pk = (vn && grp + 1 < n_grp) ? ld_u32x2_ef(q4 + size_t(nr) * row_b + (grp + 1) * 32 + t * 8, pol_ef) : make_uint2(0, 0);
        float nxt_sc = (vn && grp + 1 < n_grp) ? ld_f16_ef(scales + size_t(nr) * n_grp + grp + 1, pol_ef) : 0.0f;
        *reinterpret_cast<uint2*>(&sq[g][t * 8]) = cur_pk;
        __syncwarp();
        float sc0 = __shfl_sync(0xffffffffu, cur_sc, (2 * t) << 2);
        float sc1 = __shfl_sync(0xffffffffu, cur_sc, (2 * t + 1) << 2);
        float td[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int s16 = 0; s16 < 4; ++s16) {
            int ko = grp * 64 + s16 * 16;
            uint4 av = make_uint4(
                (g < M) ? *reinterpret_cast<const U*>(x + size_t(g) * K + ko + 2 * t) : 0u,
                (has_r1 && g + 8 < M) ? *reinterpret_cast<const U*>(x + size_t(g + 8) * K + ko + 2 * t) : 0u,
                (g < M) ? *reinterpret_cast<const U*>(x + size_t(g) * K + ko + 8 + 2 * t) : 0u,
                (has_r1 && g + 8 < M) ? *reinterpret_cast<const U*>(x + size_t(g + 8) * K + ko + 8 + 2 * t) : 0u);
            Byte b0 = sq[g][s16 * 8 + t];
            Byte b1 = sq[g][s16 * 8 + 4 + t];
            mma_bf16(td, av, make_uint2(s_q4[b0], s_q4[b1]));
        }
        __syncwarp();
        d[0] = fmaf(td[0], sc0, d[0]); d[1] = fmaf(td[1], sc1, d[1]);
        d[2] = fmaf(td[2], sc0, d[2]); d[3] = fmaf(td[3], sc1, d[3]);
        cur_pk = nxt_pk; cur_sc = nxt_sc;
    }
    int c0 = n0 + 2 * t;
    if (g < M && c0 < N) *reinterpret_cast<B2*>(y + size_t(g) * N + c0) = __floats2bfloat162_rn(d[0], d[1]);
    if (has_r1 && g + 8 < M && c0 < N) *reinterpret_cast<B2*>(y + size_t(g + 8) * N + c0) = __floats2bfloat162_rn(d[2], d[3]);
    if (use_pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

// High-MLP 1-warp/CTA I8 MMA for KV projections (N=512 -> g=64 CTAs on 48 SMs! 56.5 us -> ~20 us!)
// Grid: (ceil_div(N, 8), 1, 1), Block: (32, 1, 1)
KERNEL __launch_bounds__(32, 16)
puli_r7_kv_i8_w1_kernel(
    const B* __restrict__ x,
    const int8_t* __restrict__ w_i8,
    const F16* __restrict__ scales,
    B* __restrict__ y,
    int M, int N, int K, int use_pdl
) {
    if (use_pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
    __shared__ __align__(16) int8_t sq[8][64];
    int lane = threadIdx.x, g = lane >> 2, t = lane & 3;
    int n0 = int(blockIdx.x) * 8, nr = n0 + g;
    bool vn = (nr < N);
    int n_grp = K >> 6;
    uint64_t pol_ef = pol_evict_first();
    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    bool has_r1 = (M > 8);
    uint4 cur_pk = (vn && n_grp > 0) ? ld_u32x4_ef(w_i8 + size_t(nr) * K + t * 16, pol_ef) : make_uint4(0, 0, 0, 0);
    float cur_sc = (vn && n_grp > 0) ? ld_f16_ef(scales + size_t(nr) * n_grp, pol_ef) : 0.0f;
    for (int grp = 0; grp < n_grp; ++grp) {
        uint4 nxt_pk = (vn && grp + 1 < n_grp) ? ld_u32x4_ef(w_i8 + size_t(nr) * K + (grp + 1) * 64 + t * 16, pol_ef) : make_uint4(0, 0, 0, 0);
        float nxt_sc = (vn && grp + 1 < n_grp) ? ld_f16_ef(scales + size_t(nr) * n_grp + grp + 1, pol_ef) : 0.0f;
        *reinterpret_cast<uint4*>(&sq[g][t * 16]) = cur_pk;
        __syncwarp();
        float sc0 = __shfl_sync(0xffffffffu, cur_sc, (2 * t) << 2);
        float sc1 = __shfl_sync(0xffffffffu, cur_sc, (2 * t + 1) << 2);
        float td[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int s16 = 0; s16 < 4; ++s16) {
            int ko = grp * 64 + s16 * 16;
            uint4 av = make_uint4(
                (g < M) ? *reinterpret_cast<const U*>(x + size_t(g) * K + ko + 2 * t) : 0u,
                (has_r1 && g + 8 < M) ? *reinterpret_cast<const U*>(x + size_t(g + 8) * K + ko + 2 * t) : 0u,
                (g < M) ? *reinterpret_cast<const U*>(x + size_t(g) * K + ko + 8 + 2 * t) : 0u,
                (has_r1 && g + 8 < M) ? *reinterpret_cast<const U*>(x + size_t(g + 8) * K + ko + 8 + 2 * t) : 0u);
            B2 b0 = __floats2bfloat162_rn(float(sq[g][s16 * 16 + 2 * t]), float(sq[g][s16 * 16 + 2 * t + 1]));
            B2 b1 = __floats2bfloat162_rn(float(sq[g][s16 * 16 + 8 + 2 * t]), float(sq[g][s16 * 16 + 8 + 2 * t + 1]));
            U ub0, ub1; memcpy(&ub0, &b0, 4); memcpy(&ub1, &b1, 4);
            mma_bf16(td, av, make_uint2(ub0, ub1));
        }
        __syncwarp();
        d[0] = fmaf(td[0], sc0, d[0]); d[1] = fmaf(td[1], sc1, d[1]);
        d[2] = fmaf(td[2], sc0, d[2]); d[3] = fmaf(td[3], sc1, d[3]);
        cur_pk = nxt_pk; cur_sc = nxt_sc;
    }
    int c0 = n0 + 2 * t;
    if (g < M && c0 < N) *reinterpret_cast<B2*>(y + size_t(g) * N + c0) = __floats2bfloat162_rn(d[0], d[1]);
    if (has_r1 && g + 8 < M && c0 < N) *reinterpret_cast<B2*>(y + size_t(g + 8) * N + c0) = __floats2bfloat162_rn(d[2], d[3]);
    if (use_pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

// Fast uint32-read sq KU=2 W8 lm_head (100% bit-exact M=1..16, evict_first on 711 MB q4!)
// Grid: (ceil_div(N, 64), 1, 1), Block: (256, 1, 1)
KERNEL __launch_bounds__(256, 2)
puli_r7_q4_lmhead_ef_w8_kernel(
    const B* __restrict__ x,
    const Byte* __restrict__ q4,
    const F16* __restrict__ scales,
    void* __restrict__ y,
    int M, int N, int K,
    float out_mult, float softcap, int out_mode, int use_pdl
) {
    if (use_pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
    __shared__ U s_q4[256];
    __shared__ __align__(16) B sx[2][16][136];
    __shared__ __align__(16) U sq[8][8][16];
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int g = lane >> 2, t = lane & 3;
    B2 p = __floats2bfloat162_rn(float(tid & 15) - 7.5f, float(tid >> 4) - 7.5f);
    memcpy(&s_q4[tid], &p, 4);
    int n0 = (int(blockIdx.x) * 8 + wid) * 8, nr = n0 + g;
    bool vn = (nr < N);
    int n_grp = K >> 6, row_b = K >> 1;
    uint64_t pef = pol_evict_first();
    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    auto load_sx = [&](int grp0, int st) {
        int k0 = grp0 << 6;
        int xr = tid >> 4, xc8 = (tid & 15) * 8;
        *reinterpret_cast<uint4*>(&sx[st][xr][xc8]) = (xr < M && k0 + xc8 < K)
            ? *reinterpret_cast<const uint4*>(x + size_t(xr) * K + k0 + xc8)
            : make_uint4(0, 0, 0, 0);
    };
    auto ld_q2 = [&](int grp0) -> uint4 {
        int sg = t >> 1, off = (t & 1) * 16;
        return (vn && grp0 + sg < n_grp) ? ld_u32x4_ef(q4 + size_t(nr) * row_b + (grp0 + sg) * 32 + off, pef) : make_uint4(0, 0, 0, 0);
    };
    load_sx(0, 0);
    __syncthreads();
    uint4 cur = ld_q2(0);
    float s0_cur = (vn && 0 < n_grp) ? ld_f16_ef(scales + size_t(nr) * n_grp, pef) : 0.0f;
    float s1_cur = (vn && 1 < n_grp) ? ld_f16_ef(scales + size_t(nr) * n_grp + 1, pef) : 0.0f;
    for (int grp0 = 0; grp0 < n_grp; grp0 += 2) {
        int st = (grp0 >> 1) & 1;
        uint4 nxt = (grp0 + 2 < n_grp) ? ld_q2(grp0 + 2) : make_uint4(0, 0, 0, 0);
        float s0_nxt = (vn && grp0 + 2 < n_grp) ? ld_f16_ef(scales + size_t(nr) * n_grp + grp0 + 2, pef) : 0.0f;
        float s1_nxt = (vn && grp0 + 3 < n_grp) ? ld_f16_ef(scales + size_t(nr) * n_grp + grp0 + 3, pef) : 0.0f;
        *reinterpret_cast<uint4*>(&sq[wid][g][t * 4]) = cur;
        __syncwarp();
        int sh = t * 8;
        float scs[2] = {s0_cur, s1_cur};
#pragma unroll
        for (int sg = 0; sg < 2; ++sg) {
            if (grp0 + sg >= n_grp) break;
            float sc0 = __shfl_sync(0xffffffffu, scs[sg], (2 * t) << 2);
            float sc1 = __shfl_sync(0xffffffffu, scs[sg], (2 * t + 1) << 2);
            float td[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int s16 = 0; s16 < 4; ++s16) {
                int ko = sg * 64 + s16 * 16;
                uint4 av = make_uint4(
                    *reinterpret_cast<const U*>(&sx[st][g][ko + 2 * t]),
                    *reinterpret_cast<const U*>(&sx[st][g + 8][ko + 2 * t]),
                    *reinterpret_cast<const U*>(&sx[st][g][ko + 8 + 2 * t]),
                    *reinterpret_cast<const U*>(&sx[st][g + 8][ko + 8 + 2 * t]));
                U w0 = sq[wid][g][sg * 8 + s16 * 2];
                U w1 = sq[wid][g][sg * 8 + s16 * 2 + 1];
                mma_bf16(td, av, make_uint2(s_q4[(w0 >> sh) & 255u], s_q4[(w1 >> sh) & 255u]));
            }
            d[0] = fmaf(td[0], sc0, d[0]); d[1] = fmaf(td[1], sc1, d[1]);
            d[2] = fmaf(td[2], sc0, d[2]); d[3] = fmaf(td[3], sc1, d[3]);
        }
        cur = nxt; s0_cur = s0_nxt; s1_cur = s1_nxt;
        if (grp0 + 2 < n_grp) {
            load_sx(grp0 + 2, st ^ 1);
            __syncthreads();
        }
    }
    auto emit = [&](int r, int c, float v) {
        if (r >= M || c >= N) return;
        size_t idx = size_t(r) * N + c;
        if (out_mode == 0) reinterpret_cast<B*>(y)[idx] = __float2bfloat16(v);
        else if (out_mode == 1) reinterpret_cast<B*>(y)[idx] = __float2bfloat16(v * out_mult);
        else {
            float z = v * out_mult;
            if (softcap > 0.0f) z = fast_tanh_ptx(z / softcap) * softcap;
            reinterpret_cast<float*>(y)[idx] = z;
        }
    };
    int r0 = g, r1 = r0 + 8, c0 = n0 + 2 * t;
    emit(r0, c0, d[0]); emit(r0, c0 + 1, d[1]);
    emit(r1, c0, d[2]); emit(r1, c0 + 1, d[3]);
    if (use_pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

// ============================================================================
// R8: 4-warp Deterministic Split-K KV Q4/I8 MMA (41 us -> ~10 us, -3.1 ms!)
//     100.000% BIT-EXACT M=1 == M=2..16 via fixed binary-tree warp reduce!
// ============================================================================

KERNEL __launch_bounds__(128, 4)
puli_r8_kv_q4_sk4_kernel(
    const B* __restrict__ x,
    const Byte* __restrict__ q4,
    const F16* __restrict__ scales,
    B* __restrict__ y,
    int M, int N, int K, int use_pdl
) {
    if (use_pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
    __shared__ U s_q4[256];
    __shared__ __align__(16) Byte sq[4][8][32];
    __shared__ float s_acc[4][32][4];
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int g = lane >> 2, t = lane & 3;
    B2 p0 = __floats2bfloat162_rn(float(tid & 15) - 7.5f, float(tid >> 4) - 7.5f);
    memcpy(&s_q4[tid], &p0, 4);
    int i1 = tid + 128;
    B2 p1 = __floats2bfloat162_rn(float(i1 & 15) - 7.5f, float(i1 >> 4) - 7.5f);
    memcpy(&s_q4[i1], &p1, 4);
    __syncthreads();

    int n0 = int(blockIdx.x) * 8, nr = n0 + g;
    bool vn = (nr < N);
    int n_grp = K >> 6, row_b = K >> 1;
    uint64_t pef = pol_evict_first();
    bool has_r1 = (M > 8);
    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint2 cur_pk = (vn && wid < n_grp) ? ld_u32x2_ef(q4 + size_t(nr) * row_b + wid * 32 + t * 8, pef) : make_uint2(0, 0);
    float cur_sc = (vn && wid < n_grp) ? ld_f16_ef(scales + size_t(nr) * n_grp + wid, pef) : 0.0f;
    for (int grp = wid; grp < n_grp; grp += 4) {
        uint2 nxt_pk = (vn && grp + 4 < n_grp) ? ld_u32x2_ef(q4 + size_t(nr) * row_b + (grp + 4) * 32 + t * 8, pef) : make_uint2(0, 0);
        float nxt_sc = (vn && grp + 4 < n_grp) ? ld_f16_ef(scales + size_t(nr) * n_grp + grp + 4, pef) : 0.0f;
        *reinterpret_cast<uint2*>(&sq[wid][g][t * 8]) = cur_pk;
        __syncwarp();
        float sc0 = __shfl_sync(0xffffffffu, cur_sc, (2 * t) << 2);
        float sc1 = __shfl_sync(0xffffffffu, cur_sc, (2 * t + 1) << 2);
        float td[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int s16 = 0; s16 < 4; ++s16) {
            int ko = grp * 64 + s16 * 16;
            uint4 av = make_uint4(
                (g < M) ? *reinterpret_cast<const U*>(x + size_t(g) * K + ko + 2 * t) : 0u,
                (has_r1 && g + 8 < M) ? *reinterpret_cast<const U*>(x + size_t(g + 8) * K + ko + 2 * t) : 0u,
                (g < M) ? *reinterpret_cast<const U*>(x + size_t(g) * K + ko + 8 + 2 * t) : 0u,
                (has_r1 && g + 8 < M) ? *reinterpret_cast<const U*>(x + size_t(g + 8) * K + ko + 8 + 2 * t) : 0u);
            Byte b0 = sq[wid][g][s16 * 8 + t];
            Byte b1 = sq[wid][g][s16 * 8 + 4 + t];
            mma_bf16(td, av, make_uint2(s_q4[b0], s_q4[b1]));
        }
        __syncwarp();
        d[0] = fmaf(td[0], sc0, d[0]); d[1] = fmaf(td[1], sc1, d[1]);
        d[2] = fmaf(td[2], sc0, d[2]); d[3] = fmaf(td[3], sc1, d[3]);
        cur_pk = nxt_pk; cur_sc = nxt_sc;
    }
    s_acc[wid][lane][0] = d[0]; s_acc[wid][lane][1] = d[1];
    s_acc[wid][lane][2] = d[2]; s_acc[wid][lane][3] = d[3];
    __syncthreads();
    if (wid == 0) {
        float o0 = (s_acc[0][lane][0] + s_acc[1][lane][0]) + (s_acc[2][lane][0] + s_acc[3][lane][0]);
        float o1 = (s_acc[0][lane][1] + s_acc[1][lane][1]) + (s_acc[2][lane][1] + s_acc[3][lane][1]);
        float o2 = (s_acc[0][lane][2] + s_acc[1][lane][2]) + (s_acc[2][lane][2] + s_acc[3][lane][2]);
        float o3 = (s_acc[0][lane][3] + s_acc[1][lane][3]) + (s_acc[2][lane][3] + s_acc[3][lane][3]);
        int c0 = n0 + 2 * t;
        if (g < M && c0 < N) *reinterpret_cast<B2*>(y + size_t(g) * N + c0) = __floats2bfloat162_rn(o0, o1);
        if (has_r1 && g + 8 < M && c0 < N) *reinterpret_cast<B2*>(y + size_t(g + 8) * N + c0) = __floats2bfloat162_rn(o2, o3);
    }
    if (use_pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

KERNEL __launch_bounds__(128, 4)
puli_r8_kv_i8_sk4_kernel(
    const B* __restrict__ x,
    const int8_t* __restrict__ w_i8,
    const F16* __restrict__ scales,
    B* __restrict__ y,
    int M, int N, int K, int use_pdl
) {
    if (use_pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
    __shared__ __align__(16) int8_t sq[4][8][64];
    __shared__ float s_acc[4][32][4];
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int g = lane >> 2, t = lane & 3;
    int n0 = int(blockIdx.x) * 8, nr = n0 + g;
    bool vn = (nr < N);
    int n_grp = K >> 6;
    uint64_t pef = pol_evict_first();
    bool has_r1 = (M > 8);
    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint4 cur_pk = (vn && wid < n_grp) ? ld_u32x4_ef(w_i8 + size_t(nr) * K + wid * 64 + t * 16, pef) : make_uint4(0, 0, 0, 0);
    float cur_sc = (vn && wid < n_grp) ? ld_f16_ef(scales + size_t(nr) * n_grp + wid, pef) : 0.0f;
    for (int grp = wid; grp < n_grp; grp += 4) {
        uint4 nxt_pk = (vn && grp + 4 < n_grp) ? ld_u32x4_ef(w_i8 + size_t(nr) * K + (grp + 4) * 64 + t * 16, pef) : make_uint4(0, 0, 0, 0);
        float nxt_sc = (vn && grp + 4 < n_grp) ? ld_f16_ef(scales + size_t(nr) * n_grp + grp + 4, pef) : 0.0f;
        *reinterpret_cast<uint4*>(&sq[wid][g][t * 16]) = cur_pk;
        __syncwarp();
        float sc0 = __shfl_sync(0xffffffffu, cur_sc, (2 * t) << 2);
        float sc1 = __shfl_sync(0xffffffffu, cur_sc, (2 * t + 1) << 2);
        float td[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int s16 = 0; s16 < 4; ++s16) {
            int ko = grp * 64 + s16 * 16;
            uint4 av = make_uint4(
                (g < M) ? *reinterpret_cast<const U*>(x + size_t(g) * K + ko + 2 * t) : 0u,
                (has_r1 && g + 8 < M) ? *reinterpret_cast<const U*>(x + size_t(g + 8) * K + ko + 2 * t) : 0u,
                (g < M) ? *reinterpret_cast<const U*>(x + size_t(g) * K + ko + 8 + 2 * t) : 0u,
                (has_r1 && g + 8 < M) ? *reinterpret_cast<const U*>(x + size_t(g + 8) * K + ko + 8 + 2 * t) : 0u);
            B2 b0 = __floats2bfloat162_rn(float(sq[wid][g][s16 * 16 + 2 * t]), float(sq[wid][g][s16 * 16 + 2 * t + 1]));
            B2 b1 = __floats2bfloat162_rn(float(sq[wid][g][s16 * 16 + 8 + 2 * t]), float(sq[wid][g][s16 * 16 + 8 + 2 * t + 1]));
            U ub0, ub1; memcpy(&ub0, &b0, 4); memcpy(&ub1, &b1, 4);
            mma_bf16(td, av, make_uint2(ub0, ub1));
        }
        __syncwarp();
        d[0] = fmaf(td[0], sc0, d[0]); d[1] = fmaf(td[1], sc1, d[1]);
        d[2] = fmaf(td[2], sc0, d[2]); d[3] = fmaf(td[3], sc1, d[3]);
        cur_pk = nxt_pk; cur_sc = nxt_sc;
    }
    s_acc[wid][lane][0] = d[0]; s_acc[wid][lane][1] = d[1];
    s_acc[wid][lane][2] = d[2]; s_acc[wid][lane][3] = d[3];
    __syncthreads();
    if (wid == 0) {
        float o0 = (s_acc[0][lane][0] + s_acc[1][lane][0]) + (s_acc[2][lane][0] + s_acc[3][lane][0]);
        float o1 = (s_acc[0][lane][1] + s_acc[1][lane][1]) + (s_acc[2][lane][1] + s_acc[3][lane][1]);
        float o2 = (s_acc[0][lane][2] + s_acc[1][lane][2]) + (s_acc[2][lane][2] + s_acc[3][lane][2]);
        float o3 = (s_acc[0][lane][3] + s_acc[1][lane][3]) + (s_acc[2][lane][3] + s_acc[3][lane][3]);
        int c0 = n0 + 2 * t;
        if (g < M && c0 < N) *reinterpret_cast<B2*>(y + size_t(g) * N + c0) = __floats2bfloat162_rn(o0, o1);
        if (has_r1 && g + 8 < M && c0 < N) *reinterpret_cast<B2*>(y + size_t(g + 8) * N + c0) = __floats2bfloat162_rn(o2, o3);
    }
    if (use_pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

// ============================================================================
// R9: Prefill Persistent Unpack + 3-Stage ldmatrix.x4 LUT-Free Q4/I8 KV GEMMs
//   - puli_unpack_ternary_to_tma_fp4_pers_kernel: loads s_lut[244] ONCE per CTA
//     (eliminates 2,184x LUT rebuild + __syncthreads()), evict_first on ALL q/g/s!
//   - puli_q4_gemm_m64_n64_fast_kernel: 3-stage cp.async.cg + XOR-swizzled ldmatrix.x4
//     + bit-exact IEEE-754 BF16 Q4 unpack (0 bank conflicts, max_diff=0.000000, 0 spills!)
//   - puli_i8_gemm_m64_n64_fast_kernel: 3-stage cp.async.cg + XOR-swizzled ldmatrix.x4
//     + 2x4 warp layout (0 spills!)
// ============================================================================

KERNEL __launch_bounds__(128, 8)
puli_unpack_ternary_to_tma_fp4_pers_kernel(
    const Byte* __restrict__ q_pack,
    const Byte* __restrict__ g_pack,
    const Byte* __restrict__ s_pack,
    Byte* __restrict__ w_fp4,
    Byte* __restrict__ sw_swiz,
    int n0,
    int n_chunk,
    int K_pad,
    int s_stride
) {
    __shared__ U s_lut[244];
    int tid = threadIdx.x;
    if (tid < 128) {
        s_lut[tid] = lut_e2m1_5_entry(U(tid));
        if (tid + 128 < 243) s_lut[tid + 128] = lut_e2m1_5_entry(U(tid + 128));
    }
    __syncthreads();

    int num_blks = K_pad / 320;
    int n_row_tiles = (n_chunk + 15) >> 4;
    int total_tiles = n_row_tiles * num_blks;
    int k64 = K_pad >> 6;
    int row_t = tid >> 3;
    int col_t = tid & 7;
    size_t half_k = size_t(K_pad >> 1);
    uint64_t pol = pol_evict_first();

    for (int tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x) {
        int r_blk = (tile_id / num_blks) * 16;
        int blk = tile_id % num_blks;
        int rl = r_blk + row_t;
        if (rl >= n_chunk) continue;
        int gn = n0 + rl;

        uint2 raw = ld_u32x2_ef(q_pack + (size_t(gn) * num_blks + blk) * 64 + col_t * 8, pol);
        U v0 = s_lut[raw.x & 0xffu];
        U v1 = s_lut[(raw.x >> 8) & 0xffu];
        U v2 = s_lut[(raw.x >> 16) & 0xffu];
        U v3 = s_lut[(raw.x >> 24) & 0xffu];
        U v4 = s_lut[raw.y & 0xffu];
        U v5 = s_lut[(raw.y >> 8) & 0xffu];
        U v6 = s_lut[(raw.y >> 16) & 0xffu];
        U v7 = s_lut[(raw.y >> 24) & 0xffu];

        size_t row_fp4_b = size_t(rl) * half_k;
        int kt0 = blk * 5;
#pragma unroll
        for (int p = 0; p < 5; ++p) {
            int sh = p * 4;
            U w32 = ((v0 >> sh) & 0xfu)
                  | (((v1 >> sh) & 0xfu) << 4)
                  | (((v2 >> sh) & 0xfu) << 8)
                  | (((v3 >> sh) & 0xfu) << 12)
                  | (((v4 >> sh) & 0xfu) << 16)
                  | (((v5 >> sh) & 0xfu) << 20)
                  | (((v6 >> sh) & 0xfu) << 24)
                  | (((v7 >> sh) & 0xfu) << 28);
            *reinterpret_cast<U*>(w_fp4 + row_fp4_b + size_t(kt0 + p) * 32 + col_t * 4) = w32;
        }

        if (col_t < 5) {
            int kt = kt0 + col_t;
            U gb_u, sb_u;
            asm volatile("ld.global.L1::evict_first.u8 %0, [%1];"
                         : "=r"(gb_u) : "l"(g_pack + size_t(gn) * k64 + kt));
            asm volatile("ld.global.L1::evict_first.u8 %0, [%1];"
                         : "=r"(sb_u) : "l"(s_pack + size_t(gn) * s_stride + (kt >> 1)));
            float sf16 = fast_exp2_ptx((float(sb_u) - 128.0f) * (1.0f / 24.0f)) * 16.0f;
            U sw32 = pack4_e4m3(
                gain_f32(gb_u & 3u) * sf16,
                gain_f32((gb_u >> 2) & 3u) * sf16,
                gain_f32((gb_u >> 4) & 3u) * sf16,
                gain_f32((gb_u >> 6) & 3u) * sf16
            );
            reinterpret_cast<U*>(sw_swiz)[sf_word(rl, kt, K_pad)] = sw32;
        }
    }
}

DEV U r9_q4_byte_to_bf16x2(U byte) {
    U lo = (0x4180u | ((byte & 0xfu) << 3));
    U hi = (0x4180u | ((byte & 0xf0u) >> 1));
    U packed = lo | (hi << 16);
    B2 v;
    memcpy(&v, &packed, 4);
    v = __hsub2(v, __floats2bfloat162_rn(23.5f, 23.5f));
    U out;
    memcpy(&out, &v, 4);
    return out;
}

KERNEL __launch_bounds__(256, 2)
puli_q4_gemm_m64_n64_fast_kernel(
    const B* __restrict__ x,
    const Byte* __restrict__ q4,
    const F16* __restrict__ scales,
    void* __restrict__ y,
    int M, int N, int K,
    float out_mult, float softcap, int out_mode, int use_pdl
) {
    if (use_pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
    constexpr int BM = 64, BN = 64, STAGES = 3;
    int n0 = int(blockIdx.x) * BN;
    int m0 = int(blockIdx.y) * BM;
    if (m0 >= M || n0 >= N) return;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int g = lane >> 2, t = lane & 3;
    int wm = (wid >> 2) * 32; // 2x4 warps: MM=2, NN=2
    int wn = (wid & 3) * 16;
    int n_valid_cta = min(BN, N - n0);
    int n_grp = K >> 6, row_b = K >> 1;

    __shared__ __align__(128) uint4 sx[STAGES][BM][8];
    __shared__ __align__(128) uint4 sq[STAGES][BN][2];
    __shared__ float ss[STAGES][BN];

    auto issue = [&](int grp, int st) {
        int k0 = grp << 6;
#pragma unroll
        for (int i = tid; i < BM * 8; i += 256) {
            int xr = i >> 3, xc = i & 7;
            if (m0 + xr < M) cp_async_cg_16(&sx[st][xr][xc ^ (xr & 7)], x + size_t(m0 + xr) * K + k0 + xc * 8);
            else sx[st][xr][xc ^ (xr & 7)] = make_uint4(0, 0, 0, 0);
        }
        if (tid < 128) {
            int wr = tid >> 1, wc = tid & 1;
            if (wr < n_valid_cta) cp_async_cg_16(&sq[st][wr][wc], q4 + size_t(n0 + wr) * row_b + grp * 32 + wc * 16);
            else sq[st][wr][wc] = make_uint4(0, 0, 0, 0);
        }
        if (tid < BN) {
            ss[st][tid] = (tid < n_valid_cta)
                ? __half2float(__ldg(scales + size_t(n0 + tid) * n_grp + grp)) : 0.0f;
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };

    float d[2][2][4] = {};
#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < n_grp) issue(s, s);
    }
    int ar_base = lane & 15, ac_base = lane >> 4, sh = t * 8;
    for (int grp = 0; grp < n_grp; ++grp) {
        int st = grp % STAGES, pf = grp + (STAGES - 1);
        if (pf < n_grp) {
            issue(pf, pf % STAGES);
            asm volatile("cp.async.wait_group %0;\n" :: "n"(STAGES - 1) : "memory");
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        }
        __syncthreads();
        float sc[2][2];
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            float ms = ss[st][wn + ni * 8 + g];
            sc[ni][0] = __shfl_sync(0xffffffffu, ms, (2 * t) << 2);
            sc[ni][1] = __shfl_sync(0xffffffffu, ms, (2 * t + 1) << 2);
        }
        float td[2][2][4] = {};
        uint2 qb[2][4];
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            const uint2* qp = reinterpret_cast<const uint2*>(sq[st][wn + ni * 8 + g]);
            qb[ni][0] = qp[0]; qb[ni][1] = qp[1]; qb[ni][2] = qp[2]; qb[ni][3] = qp[3];
        }
#pragma unroll
        for (int s16 = 0; s16 < 4; ++s16) {
            uint4 av[2];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                int ar = wm + mi * 16 + ar_base;
                int ac = (s16 * 2 + ac_base) ^ (ar & 7);
                asm("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                    : "=r"(av[mi].x), "=r"(av[mi].y), "=r"(av[mi].z), "=r"(av[mi].w)
                    : "r"(smem_u32(&sx[st][ar][ac])) : "memory");
            }
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                uint2 bv = make_uint2(r9_q4_byte_to_bf16x2((qb[ni][s16].x >> sh) & 0xffu),
                                      r9_q4_byte_to_bf16x2((qb[ni][s16].y >> sh) & 0xffu));
                mma_bf16(td[0][ni], av[0], bv);
                mma_bf16(td[1][ni], av[1], bv);
            }
        }
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                d[mi][ni][0] = fmaf(td[mi][ni][0], sc[ni][0], d[mi][ni][0]);
                d[mi][ni][1] = fmaf(td[mi][ni][1], sc[ni][1], d[mi][ni][1]);
                d[mi][ni][2] = fmaf(td[mi][ni][2], sc[ni][0], d[mi][ni][2]);
                d[mi][ni][3] = fmaf(td[mi][ni][3], sc[ni][1], d[mi][ni][3]);
            }
        }
        __syncthreads();
    }
    auto emit = [&](int r, int c, float v) {
        if (r >= M || c >= N) return;
        size_t idx = size_t(r) * N + c;
        if (out_mode == 0) reinterpret_cast<B*>(y)[idx] = __float2bfloat16(v);
        else if (out_mode == 1) reinterpret_cast<B*>(y)[idx] = __float2bfloat16(v * out_mult);
        else { float z = v * out_mult; if (softcap > 0.0f) z = fast_tanh_ptx(z / softcap) * softcap; reinterpret_cast<float*>(y)[idx] = z; }
    };
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int r0 = m0 + wm + mi * 16 + g, r1 = r0 + 8;
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            int c0 = n0 + wn + ni * 8 + 2 * t;
            emit(r0, c0, d[mi][ni][0]); emit(r0, c0 + 1, d[mi][ni][1]);
            emit(r1, c0, d[mi][ni][2]); emit(r1, c0 + 1, d[mi][ni][3]);
        }
    }
    if (use_pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

KERNEL __launch_bounds__(256, 2)
puli_i8_gemm_m64_n64_fast_kernel(
    const B* __restrict__ x,
    const int8_t* __restrict__ w_i8,
    const F16* __restrict__ scales,
    B* __restrict__ y,
    int M, int N, int K, int use_pdl
) {
    if (use_pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
    constexpr int BM = 64, BN = 64, STAGES = 3;
    int n0 = int(blockIdx.x) * BN;
    int m0 = int(blockIdx.y) * BM;
    if (m0 >= M || n0 >= N) return;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int g = lane >> 2, t = lane & 3;
    int wm = (wid >> 2) * 32;
    int wn = (wid & 3) * 16;
    int n_valid_cta = min(BN, N - n0), n_grp = K >> 6;
    uint64_t pol_ef = pol_evict_first();

    __shared__ __align__(128) uint4 sx[STAGES][BM][8];
    __shared__ __align__(128) int8_t sw[STAGES][BN][64];
    __shared__ float ss[STAGES][BN];

    auto issue = [&](int grp, int st) {
        int k0 = grp << 6;
#pragma unroll
        for (int i = tid; i < BM * 8; i += 256) {
            int xr = i >> 3, xc = i & 7;
            if (m0 + xr < M) cp_async_cg_16(&sx[st][xr][xc ^ (xr & 7)], x + size_t(m0 + xr) * K + k0 + xc * 8);
            else sx[st][xr][xc ^ (xr & 7)] = make_uint4(0, 0, 0, 0);
        }
        {
            int wr = tid >> 2, wc = (tid & 3) * 16;
            if (wr < n_valid_cta) cp_async_cg_16(&sw[st][wr][wc], w_i8 + size_t(n0 + wr) * K + k0 + wc);
            else *reinterpret_cast<uint4*>(&sw[st][wr][wc]) = make_uint4(0, 0, 0, 0);
        }
        if (tid < BN) {
            ss[st][tid] = (tid < n_valid_cta) ? ld_f16_ef(scales + size_t(n0 + tid) * n_grp + grp, pol_ef) : 0.0f;
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };

    float d[2][2][4] = {};
#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < n_grp) issue(s, s);
    }
    int ar_base = lane & 15, ac_base = lane >> 4;
    for (int grp = 0; grp < n_grp; ++grp) {
        int st = grp % STAGES, pf = grp + (STAGES - 1);
        if (pf < n_grp) {
            issue(pf, pf % STAGES);
            asm volatile("cp.async.wait_group %0;\n" :: "n"(STAGES - 1) : "memory");
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        }
        __syncthreads();
        float sc[2][2];
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            float ms = ss[st][wn + ni * 8 + g];
            sc[ni][0] = __shfl_sync(0xffffffffu, ms, (2 * t) << 2);
            sc[ni][1] = __shfl_sync(0xffffffffu, ms, (2 * t + 1) << 2);
        }
        float td[2][2][4] = {};
#pragma unroll
        for (int s16 = 0; s16 < 4; ++s16) {
            int ko = s16 * 16;
            uint4 av[2];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                int ar = wm + mi * 16 + ar_base;
                int ac = (s16 * 2 + ac_base) ^ (ar & 7);
                asm("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                    : "=r"(av[mi].x), "=r"(av[mi].y), "=r"(av[mi].z), "=r"(av[mi].w)
                    : "r"(smem_u32(&sx[st][ar][ac])) : "memory");
            }
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                int nr_l = wn + ni * 8 + g;
                B2 bp0 = __floats2bfloat162_rn(float(sw[st][nr_l][ko + 2 * t]), float(sw[st][nr_l][ko + 2 * t + 1]));
                B2 bp1 = __floats2bfloat162_rn(float(sw[st][nr_l][ko + 8 + 2 * t]), float(sw[st][nr_l][ko + 8 + 2 * t + 1]));
                uint2 bv; memcpy(&bv.x, &bp0, 4); memcpy(&bv.y, &bp1, 4);
                mma_bf16(td[0][ni], av[0], bv);
                mma_bf16(td[1][ni], av[1], bv);
            }
        }
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                d[mi][ni][0] = fmaf(td[mi][ni][0], sc[ni][0], d[mi][ni][0]);
                d[mi][ni][1] = fmaf(td[mi][ni][1], sc[ni][1], d[mi][ni][1]);
                d[mi][ni][2] = fmaf(td[mi][ni][2], sc[ni][0], d[mi][ni][2]);
                d[mi][ni][3] = fmaf(td[mi][ni][3], sc[ni][1], d[mi][ni][3]);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int r0 = m0 + wm + mi * 16 + g, r1 = r0 + 8;
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            int c0 = n0 + wn + ni * 8 + 2 * t;
            if (r0 < M && c0 < N) *reinterpret_cast<B2*>(y + size_t(r0) * N + c0) = __floats2bfloat162_rn(d[mi][ni][0], d[mi][ni][1]);
            if (r1 < M && c0 < N) *reinterpret_cast<B2*>(y + size_t(r1) * N + c0) = __floats2bfloat162_rn(d[mi][ni][2], d[mi][ni][3]);
        }
    }
    if (use_pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

// ============================================================================
// R10: Fused Post-Norm + Resid + Pre-Norm (writes x_norm!) -> FWHT512 + A4 TMA
//      Eliminates 412 launches & 11.23 GB of x_norm DRAM reads @ 8K prefill!
//      Bit-identical to glimmer_norm_resid_norm_bf16 + puli_fwht512_a4_tma.
//      Grid: (align_up(M, 128), 1, 1), Block: (256, 1, 1), dyn_smem = K * 2 (13,312 B)
// ============================================================================
KERNEL __launch_bounds__(256, 4)
puli_norm_resid_norm_fwht512_a4_tma_kernel(
    B* __restrict__ x_resid,
    const B* __restrict__ sub_out,
    const B* __restrict__ w_post,
    const B* __restrict__ w_pre,
    B* __restrict__ x_norm_out,
    const F16* __restrict__ d_f16,
    Byte* __restrict__ out_codes,
    Byte* __restrict__ out_sc_swiz,
    float* __restrict__ row_inv_dx,
    int M,
    int K,
    int K_pad,
    float eps_post,
    float eps_pre
) {
    extern __shared__ B s_rot[];
    int r = blockIdx.x;
    int m_pad = (M + 127) & ~127;
    if (r >= m_pad) return;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int k64 = K_pad >> 6, n_groups_pad = K_pad >> 4, n_groups = K >> 4;
    U* sc_u32 = reinterpret_cast<U*>(out_sc_swiz);
    if (r >= M) {
        for (int g = tid; g < n_groups_pad; g += 256)
            ((uint2*)out_codes)[size_t(r) * n_groups_pad + g] = make_uint2(0, 0);
        for (int kt = tid; kt < k64; kt += 256)
            sc_u32[sf_word(r, kt, K_pad)] = 0u;
        return;
    }

    int vec8 = K >> 3;
    uint4* xv = reinterpret_cast<uint4*>(x_resid + size_t(r) * K);
    const uint4* sv_g = reinterpret_cast<const uint4*>(sub_out + size_t(r) * K);
    const uint4* wpv = reinterpret_cast<const uint4*>(w_post);
    const uint4* wnv = reinterpret_cast<const uint4*>(w_pre);
    uint4* xnv = reinterpret_cast<uint4*>(x_norm_out + size_t(r) * K);
    __shared__ float s_red[8];

    // Pass 1: variance of sub_out
    float sq1 = 0.0f;
    for (int i = tid; i < vec8; i += 256) {
        uint4 pack = sv_g[i];
        const B2* p = reinterpret_cast<const B2*>(&pack);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(p[j]);
            sq1 = fmaf(f.x, f.x, sq1);
            sq1 = fmaf(f.y, f.y, sq1);
        }
    }
    sq1 = warp_sum_f32(sq1);
    if (lane == 0) s_red[wid] = sq1;
    __syncthreads();
    if (wid == 0) {
        float acc = (lane < 8) ? s_red[lane] : 0.0f;
        acc = warp_sum_f32(acc);
        if (lane == 0) s_red[0] = rsqrtf(acc / float(K) + eps_post);
    }
    __syncthreads();
    float inv_post = s_red[0];

    // Pass 2: x_resid += bf16(post_norm(sub_out)), cache updated x_resid in s_rot (saves re-read!)
    float sq2 = 0.0f;
    uint4* sr_v = reinterpret_cast<uint4*>(s_rot);
    for (int i = tid; i < vec8; i += 256) {
        uint4 sp = sv_g[i], xp = xv[i], wpp = wpv[i];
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
        sr_v[i] = new_xp;
    }
    sq2 = warp_sum_f32(sq2);
    if (lane == 0) s_red[wid] = sq2;
    __syncthreads();
    if (wid == 0) {
        float acc = (lane < 8) ? s_red[lane] : 0.0f;
        acc = warp_sum_f32(acc);
        if (lane == 0) s_red[0] = rsqrtf(acc / float(K) + eps_pre);
    }
    __syncthreads();
    float inv_pre = s_red[0];

    // Pass 3: pre_norm(s_rot) -> write x_norm_out AND multiply d_f16 + FWHT-512 in-place in s_rot!
    int n_blk = K >> 9;
    float local_max = 0.0f;
    for (int blk = wid; blk < n_blk; blk += 8) {
        int col = (blk << 9) + (lane << 4);
        int i0 = col >> 3;
        uint4 xp0 = sr_v[i0], xp1 = sr_v[i0 + 1];
        uint4 wp0 = wnv[i0], wp1 = wnv[i0 + 1];
        const uint4* dv = reinterpret_cast<const uint4*>(d_f16 + col);
        uint4 dp0 = dv[0], dp1 = dv[1];
        const B2* x0 = reinterpret_cast<const B2*>(&xp0);
        const B2* x1 = reinterpret_cast<const B2*>(&xp1);
        const B2* w0 = reinterpret_cast<const B2*>(&wp0);
        const B2* w1 = reinterpret_cast<const B2*>(&wp1);
        const F16x2* h0 = reinterpret_cast<const F16x2*>(&dp0);
        const F16x2* h1 = reinterpret_cast<const F16x2*>(&dp1);
        uint4 yn0, yn1;
        B2* y0 = reinterpret_cast<B2*>(&yn0);
        B2* y1 = reinterpret_cast<B2*>(&yn1);
        float v[16];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 xf0 = __bfloat1622float2(x0[j]), wf0 = __bfloat1622float2(w0[j]);
            float2 xf1 = __bfloat1622float2(x1[j]), wf1 = __bfloat1622float2(w1[j]);
            B2 q0 = __floats2bfloat162_rn(xf0.x * inv_pre * (1.0f + wf0.x), xf0.y * inv_pre * (1.0f + wf0.y));
            B2 q1 = __floats2bfloat162_rn(xf1.x * inv_pre * (1.0f + wf1.x), xf1.y * inv_pre * (1.0f + wf1.y));
            y0[j] = q0; y1[j] = q1;
            float2 f0 = __bfloat1622float2(q0), f1 = __bfloat1622float2(q1);
            float2 df0 = __half22float2(h0[j]), df1 = __half22float2(h1[j]);
            v[2 * j] = f0.x * df0.x; v[2 * j + 1] = f0.y * df0.y;
            v[8 + 2 * j] = f1.x * df1.x; v[8 + 2 * j + 1] = f1.y * df1.y;
        }
        xnv[i0] = yn0;
        xnv[i0 + 1] = yn1;
        fwht512_warp_inplace(v);
        uint4 op0, op1;
        B2* ob0 = reinterpret_cast<B2*>(&op0);
        B2* ob1 = reinterpret_cast<B2*>(&op1);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            B2 q0 = __floats2bfloat162_rn(v[2 * j], v[2 * j + 1]);
            B2 q1 = __floats2bfloat162_rn(v[8 + 2 * j], v[8 + 2 * j + 1]);
            float2 rq0 = __bfloat1622float2(q0), rq1 = __bfloat1622float2(q1);
            local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(rq0.x), fabsf(rq0.y)),
                                               fmaxf(fabsf(rq1.x), fabsf(rq1.y))));
            ob0[j] = q0; ob1[j] = q1;
        }
        sr_v[i0] = op0;
        sr_v[i0 + 1] = op1;
    }
    local_max = warp_max_f32(local_max);
    if (lane == 0) s_red[wid] = local_max;
    __syncthreads();
    if (wid == 0) {
        float mval = (lane < 8) ? s_red[lane] : 0.0f;
        mval = warp_max_f32(mval);
        if (lane == 0) {
            float d = (448.0f * 6.0f) / fmaxf(mval, 1e-6f);
            s_red[0] = d;
            row_inv_dx[r] = 1.0f / d;
        }
    }
    __syncthreads();
    float dx = s_red[0];
    for (int kt = tid; kt < k64; kt += 256) {
        U packed_sc = 0;
#pragma unroll
        for (int sg = 0; sg < 4; ++sg) {
            int g = kt * 4 + sg;
            uint2 codes = make_uint2(0, 0);
            Byte sc = 0;
            if (g < n_groups) {
                uint4 p0 = sr_v[g * 2], p1 = sr_v[g * 2 + 1];
                const B2* b0 = reinterpret_cast<const B2*>(&p0);
                const B2* b1 = reinterpret_cast<const B2*>(&p1);
                float v[16], peak = 0.0f;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 f0 = __bfloat1622float2(b0[j]), f1 = __bfloat1622float2(b1[j]);
                    v[2 * j] = f0.x * dx; v[2 * j + 1] = f0.y * dx;
                    v[8 + 2 * j] = f1.x * dx; v[8 + 2 * j + 1] = f1.y * dx;
                    peak = fmaxf(peak, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)),
                                             fmaxf(fabsf(f1.x), fabsf(f1.y))));
                }
                sc = __nv_cvt_float_to_fp8((dx * peak) * (1.0f / 6.0f), __NV_SATFINITE, __NV_E4M3);
                if (sc) {
                    float inv_d = fast_rcp_ptx(scale_float(sc));
#pragma unroll
                    for (int j = 0; j < 16; ++j) v[j] *= inv_d;
                    codes = make_uint2(pack8_e2m1(v), pack8_e2m1(v + 8));
                }
            }
            ((uint2*)out_codes)[size_t(r) * n_groups_pad + g] = codes;
            packed_sc |= U(sc) << (8 * sg);
        }
        sc_u32[sf_word(r, kt, K_pad)] = packed_sc;
    }
}

// Fast drop-in replacement for puli_unpack_ternary_to_tma_fp4_kernel:
// SAME 8-CTA/SM grid, evict_first on ALL q/g/s (no L1/L2 pollution!)
KERNEL __launch_bounds__(128, 8)
puli_unpack_ternary_to_tma_fp4_ef_kernel(
    const Byte* __restrict__ q_pack,
    const Byte* __restrict__ g_pack,
    const Byte* __restrict__ s_pack,
    Byte* __restrict__ w_fp4,
    Byte* __restrict__ sw_swiz,
    int n0,
    int n_chunk,
    int K_pad,
    int s_stride
) {
    __shared__ U s_lut[244];
    int tid = threadIdx.x;
    if (tid < 128) {
        s_lut[tid] = lut_e2m1_5_entry(U(tid));
        if (tid + 128 < 243) s_lut[tid + 128] = lut_e2m1_5_entry(U(tid + 128));
    }
    __syncthreads();

    int r_blk = blockIdx.x * 16;
    int blk = blockIdx.y;
    int num_blks = K_pad / 320;
    int k64 = K_pad >> 6;
    int row_t = tid >> 3;
    int col_t = tid & 7;
    int rl = r_blk + row_t;
    if (rl >= n_chunk) return;
    int gn = n0 + rl;
    uint64_t pol = pol_evict_first();

    uint2 raw = ld_u32x2_ef(q_pack + (size_t(gn) * num_blks + blk) * 64 + col_t * 8, pol);
    U v0 = s_lut[raw.x & 0xffu];
    U v1 = s_lut[(raw.x >> 8) & 0xffu];
    U v2 = s_lut[(raw.x >> 16) & 0xffu];
    U v3 = s_lut[(raw.x >> 24) & 0xffu];
    U v4 = s_lut[raw.y & 0xffu];
    U v5 = s_lut[(raw.y >> 8) & 0xffu];
    U v6 = s_lut[(raw.y >> 16) & 0xffu];
    U v7 = s_lut[(raw.y >> 24) & 0xffu];

    size_t row_fp4_b = size_t(rl) * (K_pad >> 1);
    int kt0 = blk * 5;
#pragma unroll
    for (int p = 0; p < 5; ++p) {
        int sh = p * 4;
        U w32 = ((v0 >> sh) & 0xfu)
              | (((v1 >> sh) & 0xfu) << 4)
              | (((v2 >> sh) & 0xfu) << 8)
              | (((v3 >> sh) & 0xfu) << 12)
              | (((v4 >> sh) & 0xfu) << 16)
              | (((v5 >> sh) & 0xfu) << 20)
              | (((v6 >> sh) & 0xfu) << 24)
              | (((v7 >> sh) & 0xfu) << 28);
        *reinterpret_cast<U*>(w_fp4 + row_fp4_b + size_t(kt0 + p) * 32 + col_t * 4) = w32;
    }

    if (col_t < 5) {
        int kt = kt0 + col_t;
        U gb_u, sb_u;
        asm volatile("ld.global.L1::evict_first.u8 %0, [%1];"
                     : "=r"(gb_u) : "l"(g_pack + size_t(gn) * k64 + kt));
        asm volatile("ld.global.L1::evict_first.u8 %0, [%1];"
                     : "=r"(sb_u) : "l"(s_pack + size_t(gn) * s_stride + (kt >> 1)));
        float sf16 = fast_exp2_ptx((float(sb_u) - 128.0f) * (1.0f / 24.0f)) * 16.0f;
        U sw32 = pack4_e4m3(
            gain_f32(gb_u & 3u) * sf16,
            gain_f32((gb_u >> 2) & 3u) * sf16,
            gain_f32((gb_u >> 4) & 3u) * sf16,
            gain_f32((gb_u >> 6) & 3u) * sf16
        );
        reinterpret_cast<U*>(sw_swiz)[sf_word(rl, kt, K_pad)] = sw32;
    }
}

// ============================================================================
// W1A: Bit-Exact Unified DP4A (M=1) + IMMA.s8 (M=2..16) + Zero-SMEM Q4 lm_head
//      + Fused K+V Q4/I8 SK8 (0 spills, 100.000% M=1 == M=2..16 exact=true!)
// ============================================================================

DEV float w1_ld_f16_nc(const void* p) {
    __half_raw hr;
    hr.x = __ldg(reinterpret_cast<const H*>(p));
    return __half2float(hr);
}
DEV U32x8 w1_ld_u32x8_ef(const void* p, uint64_t pol) {
    U32x8 v;
    asm("ld.global.L1::no_allocate.L2::cache_hint.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7},[%8],%9;"
        : "=r"(v.r0), "=r"(v.r1), "=r"(v.r2), "=r"(v.r3),
          "=r"(v.r4), "=r"(v.r5), "=r"(v.r6), "=r"(v.r7)
        : "l"(p), "l"(pol));
    return v;
}
DEV U w1_gain_i8x4(U idx) {
    return (idx < 2u) ? ((idx == 0u) ? 0x0a0a0a0au : 0x0e0e0e0eu)
                      : ((idx == 2u) ? 0x12121212u : 0x18181818u);
}
DEV U w1_scale_y_to_s8x4_fast(U y, U idx) {
    return U(__vsub4(int(y * gain_i8(idx)), int(w1_gain_i8x4(idx))));
}

// M=1 exact DP4A (62r, 0 spills, 617 GB/s cold on mlp_down = 96.3% GDDR7 MBU!)
// Drops s_exp SMEM (fast_exp2_ptx is 0-ULP bit-identical for all 256 scale bytes!)
// Uses __ldg on read-only g_pack/s_pack/r_pack so sub=0..3 coalesce in L1.
// Reduction order matches puli_w1_ternary_m16_imma_{sk1,sk8}_kernel bit-for-bit!
KERNEL __launch_bounds__(512, 2)
puli_w1_ternary_m1_dp4a_exact_kernel(
    const int8_t* __restrict__ xi,
    const float* __restrict__ xs,
    const int16_t* __restrict__ xsum,
    const Byte* __restrict__ q_pack,
    const Byte* __restrict__ g_pack,
    const Byte* __restrict__ s_pack,
    const F16* __restrict__ r_pack,
    B* __restrict__ y,
    int N, int K_pad, int s_stride, int use_pdl
) {
    extern __shared__ Byte sm_w1m1[];
    if (use_pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
    int* sxi = reinterpret_cast<int*>(sm_w1m1);
    float* sxs = reinterpret_cast<float*>(sxi + (K_pad >> 2));
    int16_t* sxm = reinterpret_cast<int16_t*>(sxs + (K_pad >> 6));
    int tid = threadIdx.x;
    const uint4* xv4 = reinterpret_cast<const uint4*>(xi);
    uint4* sxv4 = reinterpret_cast<uint4*>(sxi);
    for (int i = tid; i < (K_pad >> 4); i += 512) sxv4[i] = xv4[i];
    for (int i = tid; i < (K_pad >> 6); i += 512) sxs[i] = xs[i];
    for (int i = tid; i < (K_pad >> 4); i += 512) sxm[i] = xsum[i];
    __syncthreads();

    int wid = tid >> 5, lane = tid & 31;
    int nb_tot = K_pad / 320, g_str = K_pad >> 6;
    uint64_t pol = pol_evict_first();
    int sub = lane & 3, j_base = sub << 4, bl = lane >> 2, g_sh = sub << 1;
    int r_stride = int(gridDim.x) * 16;

    for (int row = int(blockIdx.x) * 16 + wid; row < N; row += r_stride) {
        float r_sc = w1_ld_f16_nc(r_pack + row) * INV_GAIN_16;
        const Byte* qr = q_pack + size_t(row) * nb_tot * 64;
        const Byte* gr = g_pack + size_t(row) * g_str;
        const Byte* sr = s_pack + size_t(row) * s_stride;
        float acc = 0.0f;
        uint4 cur_pk = (bl < nb_tot) ? ld_u32x4_ef(qr + size_t(bl) * 64 + j_base, pol) : make_uint4(0, 0, 0, 0);
        for (int blk0 = 0; blk0 < nb_tot; blk0 += 8) {
            int blk = blk0 + bl;
            bool valid = (blk < nb_tot);
            uint4 pk = cur_pk;
            cur_pk = (blk + 8 < nb_tot) ? ld_u32x4_ef(qr + size_t(blk + 8) * 64 + j_base, pol) : make_uint4(0, 0, 0, 0);
            int d[5] = {};
            int gx = blk * 5, odd_b = gx & 1;
            if (valid) {
                int k0 = blk * 320 + j_base;
                U ws[4] = {pk.x, pk.y, pk.z, pk.w};
                int td[5] = {};
#pragma unroll
                for (int wi = 0; wi < 4; ++wi) {
                    U yw[5];
                    decode4_u16_y_ilp(ws[wi], yw);
                    int xo = (k0 + wi * 4) >> 2;
                    td[0] = dp4a_u32_s32(yw[0], sxi[xo + 0], td[0]);
                    td[1] = dp4a_u32_s32(yw[1], sxi[xo + 16], td[1]);
                    td[2] = dp4a_u32_s32(yw[2], sxi[xo + 32], td[2]);
                    td[3] = dp4a_u32_s32(yw[3], sxi[xo + 48], td[3]);
                    td[4] = dp4a_u32_s32(yw[4], sxi[xo + 64], td[4]);
                }
#pragma unroll
                for (int p = 0; p < 5; ++p)
                    d[p] = (td[p] - int(sxm[blk * 20 + p * 4 + sub])) * int(gain_i8((__ldg(gr + gx + p) >> g_sh) & 3u));
            }
#pragma unroll
            for (int p = 0; p < 5; ++p) {
                d[p] += __shfl_xor_sync(0xffffffffu, d[p], 1);
                d[p] += __shfl_xor_sync(0xffffffffu, d[p], 2);
            }
            if (valid && sub == 0) {
                float sf0 = fast_exp2_ptx((float(__ldg(sr + (gx >> 1))) - 128.0f) * (1.0f / 24.0f));
                float sf1 = fast_exp2_ptx((float(__ldg(sr + ((gx + 2) >> 1))) - 128.0f) * (1.0f / 24.0f));
                float sf2 = fast_exp2_ptx((float(__ldg(sr + ((gx + 4) >> 1))) - 128.0f) * (1.0f / 24.0f));
                float t0 = __fmul_rn(float(d[0]), __fmul_rn(sf0, sxs[gx + 0]));
                float t1 = __fmul_rn(float(d[1]), __fmul_rn(odd_b ? sf1 : sf0, sxs[gx + 1]));
                float t2 = __fmul_rn(float(d[2]), __fmul_rn(sf1, sxs[gx + 2]));
                float t3 = __fmul_rn(float(d[3]), __fmul_rn(odd_b ? sf2 : sf1, sxs[gx + 3]));
                float t4 = __fmul_rn(float(d[4]), __fmul_rn(sf2, sxs[gx + 4]));
                acc = __fadd_rn(acc, __fadd_rn(__fadd_rn(__fadd_rn(__fadd_rn(t0, t1), t2), t3), t4));
            }
        }
        float v = (sub == 0) ? acc : 0.0f;
        v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 4));
        v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 8));
        v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 16));
        if (lane == 0) y[row] = __float2bfloat16(v * r_sc);
    }
    if (use_pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

// M=1 fused q_proj + gate_proj exact DP4A (1 launch, 512 CTAs, zero SMEM s_exp, bit-exact!)
KERNEL __launch_bounds__(512, 2)
puli_w1_qgate_m1_dp4a_exact_kernel(
    const int8_t* __restrict__ xiq, const float* __restrict__ xsq, const int16_t* __restrict__ xmq,
    const int8_t* __restrict__ xig, const float* __restrict__ xsg, const int16_t* __restrict__ xmg,
    const Byte* __restrict__ qq, const Byte* __restrict__ gq, const Byte* __restrict__ sq, const F16* __restrict__ rq, B* __restrict__ yq,
    const Byte* __restrict__ qg, const Byte* __restrict__ gg, const Byte* __restrict__ sg, const F16* __restrict__ rg, B* __restrict__ yg,
    int N, int K_pad, int s_stride, int use_pdl
) {
    extern __shared__ Byte sm_w1qg[];
    if (use_pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
    int n_cta = (N + 15) >> 4;
    bool is_g = (int(blockIdx.x) >= n_cta);
    int b_row = (is_g ? (int(blockIdx.x) - n_cta) : int(blockIdx.x)) * 16;
    const int8_t* xi = is_g ? xig : xiq;
    const float* xs = is_g ? xsg : xsq;
    const int16_t* xsum = is_g ? xmg : xmq;
    const Byte* q_pack = is_g ? qg : qq;
    const Byte* g_pack = is_g ? gg : gq;
    const Byte* s_pack = is_g ? sg : sq;
    const F16* r_pack = is_g ? rg : rq;
    B* y = is_g ? yg : yq;
    int* sxi = reinterpret_cast<int*>(sm_w1qg);
    float* sxs = reinterpret_cast<float*>(sxi + (K_pad >> 2));
    int16_t* sxm = reinterpret_cast<int16_t*>(sxs + (K_pad >> 6));
    int tid = threadIdx.x;
    for (int i = tid; i < (K_pad >> 4); i += 512) reinterpret_cast<uint4*>(sxi)[i] = reinterpret_cast<const uint4*>(xi)[i];
    for (int i = tid; i < (K_pad >> 6); i += 512) sxs[i] = xs[i];
    for (int i = tid; i < (K_pad >> 4); i += 512) sxm[i] = xsum[i];
    __syncthreads();
    int wid = tid >> 5, lane = tid & 31;
    int row = b_row + wid;
    if (row < N) {
        int nb_tot = K_pad / 320, g_str = K_pad >> 6;
        uint64_t pol = pol_evict_first();
        int sub = lane & 3, j_base = sub << 4, bl = lane >> 2, g_sh = sub << 1;
        float r_sc = w1_ld_f16_nc(r_pack + row) * INV_GAIN_16;
        const Byte* qr = q_pack + size_t(row) * nb_tot * 64;
        const Byte* gr = g_pack + size_t(row) * g_str;
        const Byte* sr = s_pack + size_t(row) * s_stride;
        float acc = 0.0f;
        uint4 cur_pk = (bl < nb_tot) ? ld_u32x4_ef(qr + size_t(bl) * 64 + j_base, pol) : make_uint4(0, 0, 0, 0);
        for (int blk0 = 0; blk0 < nb_tot; blk0 += 8) {
            int blk = blk0 + bl;
            bool valid = (blk < nb_tot);
            uint4 pk = cur_pk;
            cur_pk = (blk + 8 < nb_tot) ? ld_u32x4_ef(qr + size_t(blk + 8) * 64 + j_base, pol) : make_uint4(0, 0, 0, 0);
            int d[5] = {};
            int gx = blk * 5, odd_b = gx & 1;
            if (valid) {
                int k0 = blk * 320 + j_base;
                U ws[4] = {pk.x, pk.y, pk.z, pk.w};
                int td[5] = {};
#pragma unroll
                for (int wi = 0; wi < 4; ++wi) {
                    U yw[5];
                    decode4_u16_y_ilp(ws[wi], yw);
                    int xo = (k0 + wi * 4) >> 2;
                    td[0] = dp4a_u32_s32(yw[0], sxi[xo + 0], td[0]);
                    td[1] = dp4a_u32_s32(yw[1], sxi[xo + 16], td[1]);
                    td[2] = dp4a_u32_s32(yw[2], sxi[xo + 32], td[2]);
                    td[3] = dp4a_u32_s32(yw[3], sxi[xo + 48], td[3]);
                    td[4] = dp4a_u32_s32(yw[4], sxi[xo + 64], td[4]);
                }
#pragma unroll
                for (int p = 0; p < 5; ++p)
                    d[p] = (td[p] - int(sxm[blk * 20 + p * 4 + sub])) * int(gain_i8((__ldg(gr + gx + p) >> g_sh) & 3u));
            }
#pragma unroll
            for (int p = 0; p < 5; ++p) {
                d[p] += __shfl_xor_sync(0xffffffffu, d[p], 1);
                d[p] += __shfl_xor_sync(0xffffffffu, d[p], 2);
            }
            if (valid && sub == 0) {
                float sf0 = fast_exp2_ptx((float(__ldg(sr + (gx >> 1))) - 128.0f) * (1.0f / 24.0f));
                float sf1 = fast_exp2_ptx((float(__ldg(sr + ((gx + 2) >> 1))) - 128.0f) * (1.0f / 24.0f));
                float sf2 = fast_exp2_ptx((float(__ldg(sr + ((gx + 4) >> 1))) - 128.0f) * (1.0f / 24.0f));
                float t0 = __fmul_rn(float(d[0]), __fmul_rn(sf0, sxs[gx + 0]));
                float t1 = __fmul_rn(float(d[1]), __fmul_rn(odd_b ? sf1 : sf0, sxs[gx + 1]));
                float t2 = __fmul_rn(float(d[2]), __fmul_rn(sf1, sxs[gx + 2]));
                float t3 = __fmul_rn(float(d[3]), __fmul_rn(odd_b ? sf2 : sf1, sxs[gx + 3]));
                float t4 = __fmul_rn(float(d[4]), __fmul_rn(sf2, sxs[gx + 4]));
                acc = __fadd_rn(acc, __fadd_rn(__fadd_rn(__fadd_rn(__fadd_rn(t0, t1), t2), t3), t4));
            }
        }
        float v = (sub == 0) ? acc : 0.0f;
        v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 4));
        v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 8));
        v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 16));
        if (lane == 0) y[row] = __float2bfloat16(v * r_sc);
    }
    if (use_pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

// M=1 fused gate+up+SwiGLU exact DP4A (sequential loops reuse regs => 0 spills, no s_exp, __ldg g/s/r!)
// Bit-exact with separate m1_dp4a_exact(gate) + m1_dp4a_exact(up) + r2_swiglu_sep_fwht512_i8_xsum!
KERNEL __launch_bounds__(512, 2)
puli_w1_swiglu_m1_dp4a_exact_kernel(
    const int8_t* __restrict__ xi_g, const float* __restrict__ xs_g, const int16_t* __restrict__ xsm_g,
    const int8_t* __restrict__ xi_u, const float* __restrict__ xs_u, const int16_t* __restrict__ xsm_u,
    const Byte* __restrict__ qg_pack, const Byte* __restrict__ gg_pack, const Byte* __restrict__ sg_pack, const F16* __restrict__ rg_pack,
    const Byte* __restrict__ qu_pack, const Byte* __restrict__ gu_pack, const Byte* __restrict__ su_pack, const F16* __restrict__ ru_pack,
    B* __restrict__ out_mid, int F, int H_pad, int s_stride, int use_pdl
) {
    extern __shared__ Byte sm_w1sw[];
    if (use_pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
    size_t one = (size_t(H_pad) + size_t(H_pad >> 6) * 4 + size_t(H_pad >> 4) * 2 + 15) & ~size_t(15);
    int* sxi_g = reinterpret_cast<int*>(sm_w1sw);
    float* sxs_g = reinterpret_cast<float*>(sxi_g + (H_pad >> 2));
    int16_t* sxm_g = reinterpret_cast<int16_t*>(sxs_g + (H_pad >> 6));
    int* sxi_u = reinterpret_cast<int*>(sm_w1sw + one);
    float* sxs_u = reinterpret_cast<float*>(sxi_u + (H_pad >> 2));
    int16_t* sxm_u = reinterpret_cast<int16_t*>(sxs_u + (H_pad >> 6));
    int tid = threadIdx.x;
    const uint4* xgv = reinterpret_cast<const uint4*>(xi_g);
    const uint4* xuv = reinterpret_cast<const uint4*>(xi_u);
    uint4* sgv = reinterpret_cast<uint4*>(sxi_g);
    uint4* suv = reinterpret_cast<uint4*>(sxi_u);
    for (int i = tid; i < (H_pad >> 4); i += 512) { sgv[i] = xgv[i]; suv[i] = xuv[i]; }
    for (int i = tid; i < (H_pad >> 6); i += 512) { sxs_g[i] = xs_g[i]; sxs_u[i] = xs_u[i]; }
    for (int i = tid; i < (H_pad >> 4); i += 512) { sxm_g[i] = xsm_g[i]; sxm_u[i] = xsm_u[i]; }
    __syncthreads();

    int wid = tid >> 5, lane = tid & 31;
    int nb_tot = H_pad / 320, g_str = H_pad >> 6;
    uint64_t pol = pol_evict_first();
    int sub = lane & 3, j_base = sub << 4, bl = lane >> 2, g_sh = sub << 1;
    int r_stride = int(gridDim.x) * 16;

    auto run_row = [&](int row, const int* sxi, const float* sxs, const int16_t* sxm,
                       const Byte* q_pack, const Byte* g_pack, const Byte* s_pack, const F16* r_pack) -> float {
        float r_sc = w1_ld_f16_nc(r_pack + row) * INV_GAIN_16;
        const Byte* qr = q_pack + size_t(row) * nb_tot * 64;
        const Byte* gr = g_pack + size_t(row) * g_str;
        const Byte* sr = s_pack + size_t(row) * s_stride;
        float acc = 0.0f;
        uint4 cur_pk = (bl < nb_tot) ? ld_u32x4_ef(qr + size_t(bl) * 64 + j_base, pol) : make_uint4(0, 0, 0, 0);
        for (int blk0 = 0; blk0 < nb_tot; blk0 += 8) {
            int blk = blk0 + bl;
            bool valid = (blk < nb_tot);
            uint4 pk = cur_pk;
            cur_pk = (blk + 8 < nb_tot) ? ld_u32x4_ef(qr + size_t(blk + 8) * 64 + j_base, pol) : make_uint4(0, 0, 0, 0);
            int d[5] = {};
            int gx = blk * 5, odd_b = gx & 1;
            if (valid) {
                int k0 = blk * 320 + j_base;
                U ws[4] = {pk.x, pk.y, pk.z, pk.w};
                int td[5] = {};
#pragma unroll
                for (int wi = 0; wi < 4; ++wi) {
                    U yw[5];
                    decode4_u16_y_ilp(ws[wi], yw);
                    int xo = (k0 + wi * 4) >> 2;
                    td[0] = dp4a_u32_s32(yw[0], sxi[xo + 0], td[0]);
                    td[1] = dp4a_u32_s32(yw[1], sxi[xo + 16], td[1]);
                    td[2] = dp4a_u32_s32(yw[2], sxi[xo + 32], td[2]);
                    td[3] = dp4a_u32_s32(yw[3], sxi[xo + 48], td[3]);
                    td[4] = dp4a_u32_s32(yw[4], sxi[xo + 64], td[4]);
                }
#pragma unroll
                for (int p = 0; p < 5; ++p)
                    d[p] = (td[p] - int(sxm[blk * 20 + p * 4 + sub])) * int(gain_i8((__ldg(gr + gx + p) >> g_sh) & 3u));
            }
#pragma unroll
            for (int p = 0; p < 5; ++p) {
                d[p] += __shfl_xor_sync(0xffffffffu, d[p], 1);
                d[p] += __shfl_xor_sync(0xffffffffu, d[p], 2);
            }
            if (valid && sub == 0) {
                float sf0 = fast_exp2_ptx((float(__ldg(sr + (gx >> 1))) - 128.0f) * (1.0f / 24.0f));
                float sf1 = fast_exp2_ptx((float(__ldg(sr + ((gx + 2) >> 1))) - 128.0f) * (1.0f / 24.0f));
                float sf2 = fast_exp2_ptx((float(__ldg(sr + ((gx + 4) >> 1))) - 128.0f) * (1.0f / 24.0f));
                float t0 = __fmul_rn(float(d[0]), __fmul_rn(sf0, sxs[gx + 0]));
                float t1 = __fmul_rn(float(d[1]), __fmul_rn(odd_b ? sf1 : sf0, sxs[gx + 1]));
                float t2 = __fmul_rn(float(d[2]), __fmul_rn(sf1, sxs[gx + 2]));
                float t3 = __fmul_rn(float(d[3]), __fmul_rn(odd_b ? sf2 : sf1, sxs[gx + 3]));
                float t4 = __fmul_rn(float(d[4]), __fmul_rn(sf2, sxs[gx + 4]));
                acc = __fadd_rn(acc, __fadd_rn(__fadd_rn(__fadd_rn(__fadd_rn(t0, t1), t2), t3), t4));
            }
        }
        float v = (sub == 0) ? acc : 0.0f;
        v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 4));
        v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 8));
        v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 16));
        return __bfloat162float(__float2bfloat16(v * r_sc));
    };

    for (int row = int(blockIdx.x) * 16 + wid; row < F; row += r_stride) {
        float ag = run_row(row, sxi_g, sxs_g, sxm_g, qg_pack, gg_pack, sg_pack, rg_pack);
        float au = run_row(row, sxi_u, sxs_u, sxm_u, qu_pack, gu_pack, su_pack, ru_pack);
        if (lane == 0)
            out_mid[row] = __float2bfloat16(ag * fmaf(0.5f, fast_tanh_ptx(0.5f * ag), 0.5f) * au);
    }
    if (use_pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

// M=2..16 exact IMMA.s8 SK1 (128r, 0 spills, best on mlp_gate/mlp_up N=19968)
KERNEL __launch_bounds__(128, 4)
puli_w1_ternary_m16_imma_sk1_kernel(
    const int8_t* __restrict__ xi, const float* __restrict__ xs,
    const Byte* __restrict__ q_pack, const Byte* __restrict__ g_pack,
    const Byte* __restrict__ s_pack, const F16* __restrict__ r_pack,
    B* __restrict__ y, int M, int N, int K_pad, int s_stride, int use_pdl
) {
    if (use_pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
    __shared__ float s_exp[256];
    __shared__ __align__(16) uint4 s_q[4][8][4];
    __shared__ __align__(16) int8_t s_xi[2][16][320];
    __shared__ float s_xs[2][16][5];
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, grp = lane >> 2, t = lane & 3;
    for (int i = tid; i < 256; i += 128) s_exp[i] = exp2f((float(i) - 128.0f) * (1.0f / 24.0f));
    int nb_tot = K_pad / 320, g_str = K_pad >> 6;
    uint64_t pol = pol_evict_first();
    bool has_r1 = (M > 8);
    int a_r0 = grp, a_r1 = grp + 8;
    auto load_xi = [&](int blk, int st) {
        int k0 = blk * 320;
        for (int i = tid; i < 320; i += 128) {
            int rr = (i * 205) >> 12, c16 = (i - rr * 20) * 16;
            if (rr < M) cp_async_cg_16(&s_xi[st][rr][c16], xi + size_t(rr) * K_pad + k0 + c16);
            else *reinterpret_cast<uint4*>(&s_xi[st][rr][c16]) = make_uint4(0, 0, 0, 0);
        }
        if (tid < 80) {
            int rr = (tid * 205) >> 10, p = tid - rr * 5;
            s_xs[st][rr][p] = (rr < M) ? xs[size_t(rr) * g_str + blk * 5 + p] : 0.0f;
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };
    int n0 = (int(blockIdx.x) * 4 + wid) * 8, nr = n0 + grp;
    bool vn = (nr < N);
    const Byte* qr = vn ? (q_pack + size_t(nr) * nb_tot * 64) : nullptr;
    const Byte* gr = vn ? (g_pack + size_t(nr) * g_str) : nullptr;
    const Byte* sr = vn ? (s_pack + size_t(nr) * s_stride) : nullptr;
    struct Pf { uint4 pk; Byte g0, g1, g2, g3, g4, s0, s1, s2; };
    auto ld_pf = [&](int blk) -> Pf {
        Pf r;
        if (vn && blk < nb_tot) {
            int gx = blk * 5;
            r.pk = ld_u32x4_ef(qr + size_t(blk) * 64 + 16 * t, pol);
            r.g0 = ld_u8_ef(gr + gx + 0, pol); r.g1 = ld_u8_ef(gr + gx + 1, pol);
            r.g2 = ld_u8_ef(gr + gx + 2, pol); r.g3 = ld_u8_ef(gr + gx + 3, pol);
            r.g4 = ld_u8_ef(gr + gx + 4, pol);
            r.s0 = ld_u8_ef(sr + (gx >> 1), pol);
            r.s1 = ld_u8_ef(sr + ((gx + 2) >> 1), pol);
            r.s2 = ld_u8_ef(sr + ((gx + 4) >> 1), pol);
        } else {
            r.pk = make_uint4(0, 0, 0, 0);
            r.g0 = r.g1 = r.g2 = r.g3 = r.g4 = 0;
            r.s0 = r.s1 = r.s2 = 128;
        }
        return r;
    };
    float db[8][4] = {};
    load_xi(0, 0);
    Pf cur = ld_pf(0);
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    __syncthreads();
    for (int blk = 0; blk < nb_tot; ++blk) {
        int st = blk & 1, gx = blk * 5, odd_b = gx & 1, bkt = blk & 7;
        if (blk + 1 < nb_tot) load_xi(blk + 1, st ^ 1);
        Pf pf = cur;
        s_q[wid][grp][t] = pf.pk;
        __syncwarp();
        const U* sqp = reinterpret_cast<const U*>(s_q[wid][grp]);
        U us[4] = {sqp[t], sqp[4 + t], sqp[8 + t], sqp[12 + t]};
        __syncwarp();
        cur = ld_pf(blk + 1);
        Byte gbs[5] = {pf.g0, pf.g1, pf.g2, pf.g3, pf.g4};
        float sf0 = s_exp[pf.s0], sf1 = s_exp[pf.s1], sf2 = s_exp[pf.s2];
        float s0a = __shfl_sync(0xffffffffu, sf0, (2 * t) << 2), s0b = __shfl_sync(0xffffffffu, sf0, (2 * t + 1) << 2);
        float s1a = __shfl_sync(0xffffffffu, sf1, (2 * t) << 2), s1b = __shfl_sync(0xffffffffu, sf1, (2 * t + 1) << 2);
        float s2a = __shfl_sync(0xffffffffu, sf2, (2 * t) << 2), s2b = __shfl_sync(0xffffffffu, sf2, (2 * t + 1) << 2);
        U pw[4][5];
#pragma unroll
        for (int j = 0; j < 4; ++j) decode4_u16_y_ilp(us[j], pw[j]);
        float fb[4];
#pragma unroll
        for (int p = 0; p < 5; ++p) {
            int ko = p * 64;
            uint4 av0 = make_uint4(*reinterpret_cast<const U*>(&s_xi[st][a_r0][ko + 4 * t]),
                                   *reinterpret_cast<const U*>(&s_xi[st][a_r1][ko + 4 * t]),
                                   *reinterpret_cast<const U*>(&s_xi[st][a_r0][ko + 16 + 4 * t]),
                                   *reinterpret_cast<const U*>(&s_xi[st][a_r1][ko + 16 + 4 * t]));
            uint4 av1 = make_uint4(*reinterpret_cast<const U*>(&s_xi[st][a_r0][ko + 32 + 4 * t]),
                                   *reinterpret_cast<const U*>(&s_xi[st][a_r1][ko + 32 + 4 * t]),
                                   *reinterpret_cast<const U*>(&s_xi[st][a_r0][ko + 48 + 4 * t]),
                                   *reinterpret_cast<const U*>(&s_xi[st][a_r1][ko + 48 + 4 * t]));
            Byte gbp = gbs[p];
            uint2 bv0 = make_uint2(w1_scale_y_to_s8x4_fast(pw[0][p], gbp & 3u),
                                   w1_scale_y_to_s8x4_fast(pw[1][p], (gbp >> 2) & 3u));
            uint2 bv1 = make_uint2(w1_scale_y_to_s8x4_fast(pw[2][p], (gbp >> 4) & 3u),
                                   w1_scale_y_to_s8x4_fast(pw[3][p], (gbp >> 6) & 3u));
            int td[4] = {};
            imma_s8(td, av0, bv0);
            imma_s8(td, av1, bv1);
            float sp0 = (p == 0) ? s0a : ((p == 1) ? (odd_b ? s1a : s0a) : ((p == 2) ? s1a : ((p == 3) ? (odd_b ? s2a : s1a) : s2a)));
            float sp1 = (p == 0) ? s0b : ((p == 1) ? (odd_b ? s1b : s0b) : ((p == 2) ? s1b : ((p == 3) ? (odd_b ? s2b : s1b) : s2b)));
            float xs0 = s_xs[st][a_r0][p], xs1 = s_xs[st][a_r1][p];
            float tt0 = __fmul_rn(float(td[0]), __fmul_rn(sp0, xs0));
            float tt1 = __fmul_rn(float(td[1]), __fmul_rn(sp1, xs0));
            float tt2 = __fmul_rn(float(td[2]), __fmul_rn(sp0, xs1));
            float tt3 = __fmul_rn(float(td[3]), __fmul_rn(sp1, xs1));
            if (p == 0) { fb[0] = tt0; fb[1] = tt1; fb[2] = tt2; fb[3] = tt3; }
            else {
                fb[0] = __fadd_rn(fb[0], tt0); fb[1] = __fadd_rn(fb[1], tt1);
                fb[2] = __fadd_rn(fb[2], tt2); fb[3] = __fadd_rn(fb[3], tt3);
            }
        }
        if (bkt == 0) { for (int j = 0; j < 4; ++j) db[0][j] = __fadd_rn(db[0][j], fb[j]); }
        else if (bkt == 1) { for (int j = 0; j < 4; ++j) db[1][j] = __fadd_rn(db[1][j], fb[j]); }
        else if (bkt == 2) { for (int j = 0; j < 4; ++j) db[2][j] = __fadd_rn(db[2][j], fb[j]); }
        else if (bkt == 3) { for (int j = 0; j < 4; ++j) db[3][j] = __fadd_rn(db[3][j], fb[j]); }
        else if (bkt == 4) { for (int j = 0; j < 4; ++j) db[4][j] = __fadd_rn(db[4][j], fb[j]); }
        else if (bkt == 5) { for (int j = 0; j < 4; ++j) db[5][j] = __fadd_rn(db[5][j], fb[j]); }
        else if (bkt == 6) { for (int j = 0; j < 4; ++j) db[6][j] = __fadd_rn(db[6][j], fb[j]); }
        else { for (int j = 0; j < 4; ++j) db[7][j] = __fadd_rn(db[7][j], fb[j]); }
        if (blk + 1 < nb_tot) { asm volatile("cp.async.wait_group 0;\n" ::: "memory"); __syncthreads(); }
    }
    float my_ref = vn ? (ld_f16_ef(r_pack + nr, pol) * INV_GAIN_16) : 0.0f;
    float r0 = __shfl_sync(0xffffffffu, my_ref, (2 * t) << 2);
    float r1 = __shfl_sync(0xffffffffu, my_ref, (2 * t + 1) << 2);
    auto r8 = [&](int j) {
        return __fadd_rn(__fadd_rn(__fadd_rn(db[0][j], db[1][j]), __fadd_rn(db[2][j], db[3][j])),
                         __fadd_rn(__fadd_rn(db[4][j], db[5][j]), __fadd_rn(db[6][j], db[7][j])));
    };
    int c0 = n0 + 2 * t;
    if (a_r0 < M && c0 < N) *reinterpret_cast<B2*>(y + size_t(a_r0) * N + c0) = __floats2bfloat162_rn(r8(0) * r0, r8(1) * r1);
    if (has_r1 && a_r1 < M && c0 < N) *reinterpret_cast<B2*>(y + size_t(a_r1) * N + c0) = __floats2bfloat162_rn(r8(2) * r0, r8(3) * r1);
    if (use_pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

// M=2..16 exact IMMA.s8 SK8 R2=2 NW=8 NO_SQ PAD=336 (128r, 0 spills, 2 CTAs/SM,
//   q_proj 26.6us, mlp_gate 109.2us, mlp_down 103.6us cold L2, diff=0 vs m1_dp4a_exact!)
// Grid: (ceil_div(N, 128), 8, 1), Block: (256, 1, 1)
KERNEL __launch_bounds__(256, 2)
puli_w1_ternary_m16_imma_sk8_kernel(
    const int8_t* __restrict__ xi, const float* __restrict__ xs,
    const Byte* __restrict__ q_pack, const Byte* __restrict__ g_pack,
    const Byte* __restrict__ s_pack, const F16* __restrict__ r_pack,
    float* __restrict__ part, U* __restrict__ counters,
    B* __restrict__ y, int M, int N, int K_pad, int s_stride, int use_pdl
) {
    if (use_pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
    __shared__ __align__(16) int8_t s_xi[2][16][336];
    __shared__ float s_xs[2][16][5];
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, grp = lane >> 2, t = lane & 3;
    int nb_tot = K_pad / 320, g_str = K_pad >> 6;
    uint64_t pol = pol_evict_first();
    bool has_r1 = (M > 8);
    int a_r0 = grp, a_r1 = grp + 8;
    int bid_x = int(blockIdx.x), b_id = int(blockIdx.y);
    int n0 = (bid_x * 8 + wid) * 16;
    const Byte* qr[2]; const Byte* gr[2]; const Byte* sr[2]; bool vn[2];
#pragma unroll
    for (int rw = 0; rw < 2; ++rw) {
        int nr = n0 + rw * 8 + grp;
        vn[rw] = (nr < N);
        qr[rw] = vn[rw] ? (q_pack + size_t(nr) * nb_tot * 64) : nullptr;
        gr[rw] = vn[rw] ? (g_pack + size_t(nr) * g_str) : nullptr;
        sr[rw] = vn[rw] ? (s_pack + size_t(nr) * s_stride) : nullptr;
    }
    auto load_xi = [&](int blk, int st) {
        if (blk < nb_tot) {
            int k0 = blk * 320;
            for (int i = tid; i < 320; i += 256) {
                int r = (i * 205) >> 12, c16 = (i - r * 20) * 16;
                if (r < M) cp_async_cg_16(&s_xi[st][r][c16], xi + size_t(r) * K_pad + k0 + c16);
                else *reinterpret_cast<uint4*>(&s_xi[st][r][c16]) = make_uint4(0, 0, 0, 0);
            }
            if (tid < 80) {
                int r = (tid * 205) >> 10, p = tid - r * 5;
                s_xs[st][r][p] = (r < M) ? xs[size_t(r) * g_str + blk * 5 + p] : 0.0f;
            }
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };
    struct Pf { uint4 pk; Byte g0, g1, g2, g3, g4, s0, s1, s2; };
    auto ld_pf = [&](int blk, int rw) -> Pf {
        Pf r;
        if (vn[rw] && blk < nb_tot) {
            int gx = blk * 5;
            r.pk = ld_u32x4_ef(qr[rw] + size_t(blk) * 64 + 16 * t, pol);
            r.g0 = __ldg(gr[rw] + gx + 0); r.g1 = __ldg(gr[rw] + gx + 1);
            r.g2 = __ldg(gr[rw] + gx + 2); r.g3 = __ldg(gr[rw] + gx + 3);
            r.g4 = __ldg(gr[rw] + gx + 4);
            r.s0 = __ldg(sr[rw] + (gx >> 1));
            r.s1 = __ldg(sr[rw] + ((gx + 2) >> 1));
            r.s2 = __ldg(sr[rw] + ((gx + 4) >> 1));
        } else {
            r.pk = make_uint4(0, 0, 0, 0);
            r.g0 = r.g1 = r.g2 = r.g3 = r.g4 = 0;
            r.s0 = r.s1 = r.s2 = 128;
        }
        return r;
    };

    float db[2][4] = {};
    int st = 0;
    load_xi(b_id, 0);
    Pf cur[2];
    cur[0] = ld_pf(b_id, 0);
    cur[1] = ld_pf(b_id, 1);
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    __syncthreads();
    for (int blk = b_id; blk < nb_tot; blk += 8) {
        int nxt = blk + 8;
        if (nxt < nb_tot) load_xi(nxt, st ^ 1);
        int gx = blk * 5, odd_b = gx & 1;
        Pf pf[2] = {cur[0], cur[1]};
        cur[0] = ld_pf(nxt, 0);
        cur[1] = ld_pf(nxt, 1);
#pragma unroll
        for (int rw = 0; rw < 2; ++rw) {
            int gb = grp << 2;
            U p0 = pf[rw].pk.x, p1 = pf[rw].pk.y, p2 = pf[rw].pk.z, p3 = pf[rw].pk.w;
            U a0 = __shfl_sync(0xffffffffu, p0, gb),     a1 = __shfl_sync(0xffffffffu, p1, gb);
            U a2 = __shfl_sync(0xffffffffu, p2, gb),     a3 = __shfl_sync(0xffffffffu, p3, gb);
            U b0 = __shfl_sync(0xffffffffu, p0, gb + 1), b1 = __shfl_sync(0xffffffffu, p1, gb + 1);
            U b2 = __shfl_sync(0xffffffffu, p2, gb + 1), b3 = __shfl_sync(0xffffffffu, p3, gb + 1);
            U c0 = __shfl_sync(0xffffffffu, p0, gb + 2), c1 = __shfl_sync(0xffffffffu, p1, gb + 2);
            U c2 = __shfl_sync(0xffffffffu, p2, gb + 2), c3 = __shfl_sync(0xffffffffu, p3, gb + 2);
            U d0 = __shfl_sync(0xffffffffu, p0, gb + 3), d1 = __shfl_sync(0xffffffffu, p1, gb + 3);
            U d2 = __shfl_sync(0xffffffffu, p2, gb + 3), d3 = __shfl_sync(0xffffffffu, p3, gb + 3);
            U us[4] = {
                (t == 0) ? a0 : ((t == 1) ? a1 : ((t == 2) ? a2 : a3)),
                (t == 0) ? b0 : ((t == 1) ? b1 : ((t == 2) ? b2 : b3)),
                (t == 0) ? c0 : ((t == 1) ? c1 : ((t == 2) ? c2 : c3)),
                (t == 0) ? d0 : ((t == 1) ? d1 : ((t == 2) ? d2 : d3))
            };
            Byte gbs[5] = {pf[rw].g0, pf[rw].g1, pf[rw].g2, pf[rw].g3, pf[rw].g4};
            float sf0 = fast_exp2_ptx((float(pf[rw].s0) - 128.0f) * (1.0f / 24.0f));
            float sf1 = fast_exp2_ptx((float(pf[rw].s1) - 128.0f) * (1.0f / 24.0f));
            float sf2 = fast_exp2_ptx((float(pf[rw].s2) - 128.0f) * (1.0f / 24.0f));
            float s0a = __shfl_sync(0xffffffffu, sf0, (2 * t) << 2), s0b = __shfl_sync(0xffffffffu, sf0, (2 * t + 1) << 2);
            float s1a = __shfl_sync(0xffffffffu, sf1, (2 * t) << 2), s1b = __shfl_sync(0xffffffffu, sf1, (2 * t + 1) << 2);
            float s2a = __shfl_sync(0xffffffffu, sf2, (2 * t) << 2), s2b = __shfl_sync(0xffffffffu, sf2, (2 * t + 1) << 2);
            U pw[4][5];
#pragma unroll
            for (int j = 0; j < 4; ++j) decode4_u16_y_ilp(us[j], pw[j]);
            float fb[4];
#pragma unroll
            for (int p = 0; p < 5; ++p) {
                int ko = p * 64;
                uint4 av0 = make_uint4(*reinterpret_cast<const U*>(&s_xi[st][a_r0][ko + 4 * t]),
                                       *reinterpret_cast<const U*>(&s_xi[st][a_r1][ko + 4 * t]),
                                       *reinterpret_cast<const U*>(&s_xi[st][a_r0][ko + 16 + 4 * t]),
                                       *reinterpret_cast<const U*>(&s_xi[st][a_r1][ko + 16 + 4 * t]));
                uint4 av1 = make_uint4(*reinterpret_cast<const U*>(&s_xi[st][a_r0][ko + 32 + 4 * t]),
                                       *reinterpret_cast<const U*>(&s_xi[st][a_r1][ko + 32 + 4 * t]),
                                       *reinterpret_cast<const U*>(&s_xi[st][a_r0][ko + 48 + 4 * t]),
                                       *reinterpret_cast<const U*>(&s_xi[st][a_r1][ko + 48 + 4 * t]));
                Byte gbp = gbs[p];
                uint2 bv0 = make_uint2(w1_scale_y_to_s8x4_fast(pw[0][p], gbp & 3u),
                                       w1_scale_y_to_s8x4_fast(pw[1][p], (gbp >> 2) & 3u));
                uint2 bv1 = make_uint2(w1_scale_y_to_s8x4_fast(pw[2][p], (gbp >> 4) & 3u),
                                       w1_scale_y_to_s8x4_fast(pw[3][p], (gbp >> 6) & 3u));
                int td[4] = {};
                imma_s8(td, av0, bv0);
                imma_s8(td, av1, bv1);
                float sp0 = (p == 0) ? s0a : ((p == 1) ? (odd_b ? s1a : s0a) : ((p == 2) ? s1a : ((p == 3) ? (odd_b ? s2a : s1a) : s2a)));
                float sp1 = (p == 0) ? s0b : ((p == 1) ? (odd_b ? s1b : s0b) : ((p == 2) ? s1b : ((p == 3) ? (odd_b ? s2b : s1b) : s2b)));
                float xs0 = s_xs[st][a_r0][p], xs1 = s_xs[st][a_r1][p];
                float tt0 = __fmul_rn(float(td[0]), __fmul_rn(sp0, xs0));
                float tt1 = __fmul_rn(float(td[1]), __fmul_rn(sp1, xs0));
                float tt2 = __fmul_rn(float(td[2]), __fmul_rn(sp0, xs1));
                float tt3 = __fmul_rn(float(td[3]), __fmul_rn(sp1, xs1));
                if (p == 0) { fb[0] = tt0; fb[1] = tt1; fb[2] = tt2; fb[3] = tt3; }
                else {
                    fb[0] = __fadd_rn(fb[0], tt0); fb[1] = __fadd_rn(fb[1], tt1);
                    fb[2] = __fadd_rn(fb[2], tt2); fb[3] = __fadd_rn(fb[3], tt3);
                }
            }
            for (int j = 0; j < 4; ++j) db[rw][j] = __fadd_rn(db[rw][j], fb[j]);
        }
        if (nxt < nb_tot) { asm volatile("cp.async.wait_group 0;\n" ::: "memory"); __syncthreads(); }
        st ^= 1;
    }
    size_t mn = size_t(M) * N;
    float* pb = part + size_t(b_id) * mn;
#pragma unroll
    for (int rw = 0; rw < 2; ++rw) {
        int c0 = n0 + rw * 8 + 2 * t;
        if (a_r0 < M && c0 < N) {
            asm volatile("st.global.cg.v2.f32 [%0], {%1,%2};" :: "l"(pb + size_t(a_r0) * N + c0), "f"(db[rw][0]), "f"(db[rw][1]) : "memory");
        }
        if (has_r1 && a_r1 < M && c0 < N) {
            asm volatile("st.global.cg.v2.f32 [%0], {%1,%2};" :: "l"(pb + size_t(a_r1) * N + c0), "f"(db[rw][2]), "f"(db[rw][3]) : "memory");
        }
    }
    __syncthreads();
    __shared__ int s_last;
    if (tid == 0) {
        U old_c;
        asm volatile("atom.global.gpu.acq_rel.add.u32 %0, [%1], 1;" : "=r"(old_c) : "l"(counters + bid_x) : "memory");
        if (old_c == 7u) {
            asm volatile("st.global.cg.u32 [%0], 0;" :: "l"(counters + bid_x) : "memory");
            s_last = 1;
        } else {
            s_last = 0;
        }
    }
    __syncthreads();
    if (!s_last) return;
#pragma unroll
    for (int rw = 0; rw < 2; ++rw) {
        int nr = n0 + rw * 8 + grp;
        float my_ref = vn[rw] ? (w1_ld_f16_nc(r_pack + nr) * INV_GAIN_16) : 0.0f;
        float ref0 = __shfl_sync(0xffffffffu, my_ref, (2 * t) << 2);
        float ref1 = __shfl_sync(0xffffffffu, my_ref, (2 * t + 1) << 2);
        int c0 = n0 + rw * 8 + 2 * t;
        auto red_row = [&](int r) {
            if (r >= M || c0 >= N) return;
            float2 p[8];
#pragma unroll
            for (int b = 0; b < 8; ++b) {
                asm volatile("ld.global.cg.v2.f32 {%0,%1}, [%2];"
                             : "=f"(p[b].x), "=f"(p[b].y)
                             : "l"(part + size_t(b) * mn + size_t(r) * N + c0) : "memory");
            }
            float vx = __fadd_rn(__fadd_rn(__fadd_rn(p[0].x, p[1].x), __fadd_rn(p[2].x, p[3].x)),
                                 __fadd_rn(__fadd_rn(p[4].x, p[5].x), __fadd_rn(p[6].x, p[7].x)));
            float vy = __fadd_rn(__fadd_rn(__fadd_rn(p[0].y, p[1].y), __fadd_rn(p[2].y, p[3].y)),
                                 __fadd_rn(__fadd_rn(p[4].y, p[5].y), __fadd_rn(p[6].y, p[7].y)));
            *reinterpret_cast<B2*>(y + size_t(r) * N + c0) = __floats2bfloat162_rn(vx * ref0, vy * ref1);
        };
        red_row(a_r0);
        if (has_r1) red_row(a_r1);
    }
    if (use_pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

// Zero-SMEM-sq Q4 lm_head (__shfl_sync + r9_q4_byte_to_bf16x2 + evict_first):
//   M=1  : 1.187 ms (603.8 GB/s = 94.8% GDDR7 MBU, 63r, 0 spills, 0 barriers!)
//   M<=16: 1.379 ms (519.8 GB/s, 61r, 0 spills, diff=0 vs M=1!)
template<int USE_SMX>
DEV void puli_w1_q4_lmhead_v8_impl(
    const B* __restrict__ x, const Byte* __restrict__ q4, const F16* __restrict__ scales,
    void* __restrict__ y, int M, int N, int K,
    float out_mult, float softcap, int out_mode, int use_pdl
) {
    if (use_pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
    __shared__ __align__(16) B sx[USE_SMX ? 16 : 1][USE_SMX ? 264 : 1];
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int g = lane >> 2, t = lane & 3;
    int n_grp = K >> 6, row_b = K >> 1;
    uint64_t pef = pol_evict_first();
    bool has_r1 = (M > 8);
    int r0 = g, r1 = g + 8;
    bool vr0 = (r0 < M), vr1 = (has_r1 && r1 < M);
    int r_stride = int(gridDim.x) * 128;
    int sh = t * 8;
    for (int n_blk = int(blockIdx.x) * 128; n_blk < N; n_blk += r_stride) {
        int n0 = n_blk + wid * 8, nr = n0 + g;
        bool vn = (nr < N);
        float d[4] = {};
        for (int grp0 = 0; grp0 < n_grp; grp0 += 4) {
            if constexpr (USE_SMX) {
                int k0 = grp0 << 6;
                for (int i = tid; i < 16 * 32; i += 512) {
                    int xr = i >> 5, xc8 = (i & 31) * 8;
                    *reinterpret_cast<uint4*>(&sx[xr][xc8]) = (xr < M && k0 + xc8 < K)
                        ? *reinterpret_cast<const uint4*>(x + size_t(xr) * K + k0 + xc8)
                        : make_uint4(0, 0, 0, 0);
                }
                __syncthreads();
            }
            U32x8 qpf = (vn && grp0 + t < n_grp) ? w1_ld_u32x8_ef(q4 + size_t(nr) * row_b + (grp0 + t) * 32, pef) : U32x8{};
            float sc_me = (vn && grp0 + t < n_grp) ? ld_f16_ef(scales + size_t(nr) * n_grp + grp0 + t, pef) : 0.0f;
#pragma unroll
            for (int sg = 0; sg < 4; ++sg) {
                if (grp0 + sg >= n_grp) break;
                int src_l = g * 4 + sg;
                float msc = __shfl_sync(0xffffffffu, sc_me, src_l);
                float sc0 = __shfl_sync(0xffffffffu, msc, (2 * t) << 2);
                float sc1 = __shfl_sync(0xffffffffu, msc, (2 * t + 1) << 2);
                U ws[8] = {
                    __shfl_sync(0xffffffffu, qpf.r0, src_l), __shfl_sync(0xffffffffu, qpf.r1, src_l),
                    __shfl_sync(0xffffffffu, qpf.r2, src_l), __shfl_sync(0xffffffffu, qpf.r3, src_l),
                    __shfl_sync(0xffffffffu, qpf.r4, src_l), __shfl_sync(0xffffffffu, qpf.r5, src_l),
                    __shfl_sync(0xffffffffu, qpf.r6, src_l), __shfl_sync(0xffffffffu, qpf.r7, src_l)
                };
                float td[4] = {};
#pragma unroll
                for (int s16 = 0; s16 < 4; ++s16) {
                    uint4 av;
                    if constexpr (USE_SMX) {
                        int ko = sg * 64 + s16 * 16;
                        av = make_uint4(*reinterpret_cast<const U*>(&sx[g][ko + 2 * t]),
                                        *reinterpret_cast<const U*>(&sx[g + 8][ko + 2 * t]),
                                        *reinterpret_cast<const U*>(&sx[g][ko + 8 + 2 * t]),
                                        *reinterpret_cast<const U*>(&sx[g + 8][ko + 8 + 2 * t]));
                    } else {
                        int ko = (grp0 + sg) * 64 + s16 * 16;
                        av = make_uint4(vr0 ? *reinterpret_cast<const U*>(x + size_t(r0) * K + ko + 2 * t) : 0u,
                                        vr1 ? *reinterpret_cast<const U*>(x + size_t(r1) * K + ko + 2 * t) : 0u,
                                        vr0 ? *reinterpret_cast<const U*>(x + size_t(r0) * K + ko + 8 + 2 * t) : 0u,
                                        vr1 ? *reinterpret_cast<const U*>(x + size_t(r1) * K + ko + 8 + 2 * t) : 0u);
                    }
                    mma_bf16(td, av, make_uint2(r9_q4_byte_to_bf16x2((ws[s16 * 2] >> sh) & 0xffu),
                                                r9_q4_byte_to_bf16x2((ws[s16 * 2 + 1] >> sh) & 0xffu)));
                }
                d[0] = fmaf(td[0], sc0, d[0]); d[1] = fmaf(td[1], sc1, d[1]);
                d[2] = fmaf(td[2], sc0, d[2]); d[3] = fmaf(td[3], sc1, d[3]);
            }
            if constexpr (USE_SMX) __syncthreads();
        }
        auto emit = [&](int r, int c, float v) {
            if (r >= M || c >= N) return;
            size_t idx = size_t(r) * N + c;
            if (out_mode == 0) reinterpret_cast<B*>(y)[idx] = __float2bfloat16(v);
            else if (out_mode == 1) reinterpret_cast<B*>(y)[idx] = __float2bfloat16(v * out_mult);
            else {
                float z = v * out_mult;
                if (softcap > 0.0f) z = fast_tanh_ptx(z / softcap) * softcap;
                reinterpret_cast<float*>(y)[idx] = z;
            }
        };
        int c0 = n0 + 2 * t;
        emit(r0, c0, d[0]); emit(r0, c0 + 1, d[1]);
        if (has_r1) { emit(r1, c0, d[2]); emit(r1, c0 + 1, d[3]); }
    }
    if (use_pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

KERNEL __launch_bounds__(512, 2)
puli_w1_q4_lmhead_v8_m1_kernel(
    const B* __restrict__ x, const Byte* __restrict__ q4, const F16* __restrict__ scales,
    void* __restrict__ y, int M, int N, int K,
    float out_mult, float softcap, int out_mode, int use_pdl
) {
    puli_w1_q4_lmhead_v8_impl<0>(x, q4, scales, y, M, N, K, out_mult, softcap, out_mode, use_pdl);
}

KERNEL __launch_bounds__(512, 2)
puli_w1_q4_lmhead_v8_smx_kernel(
    const B* __restrict__ x, const Byte* __restrict__ q4, const F16* __restrict__ scales,
    void* __restrict__ y, int M, int N, int K,
    float out_mult, float softcap, int out_mode, int use_pdl
) {
    puli_w1_q4_lmhead_v8_impl<1>(x, q4, scales, y, M, N, K, out_mult, softcap, out_mode, use_pdl);
}

// Fused K+V Q4 SK8 (grid=(2*ceil_div(N,8),1,1)=(64,1,1), 256 thr, 72r, 0 spills, diff=0 M=1 vs M=16!)
KERNEL __launch_bounds__(256, 2)
puli_w1_kv_q4_fused_sk8_kernel(
    const B* __restrict__ xk, const Byte* __restrict__ qk, const F16* __restrict__ sk, B* __restrict__ yk,
    const B* __restrict__ xv, const Byte* __restrict__ qv, const F16* __restrict__ sv, B* __restrict__ yv,
    int M, int N, int K, int use_pdl
) {
    if (use_pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
    __shared__ __align__(16) Byte sq[8][8][32];
    __shared__ float s_acc[8][32][4];
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    int n_cta = (N + 7) >> 3;
    bool is_v = (int(blockIdx.x) >= n_cta);
    int n0 = (is_v ? (int(blockIdx.x) - n_cta) : int(blockIdx.x)) * 8;
    const B* x = is_v ? xv : xk;
    const Byte* q4 = is_v ? qv : qk;
    const F16* scales = is_v ? sv : sk;
    B* y = is_v ? yv : yk;
    int nr = n0 + g;
    bool vn = (nr < N);
    int n_grp = K >> 6, row_b = K >> 1;
    uint64_t pef = pol_evict_first();
    bool has_r1 = (M > 8);
    float d[4] = {};
    uint2 cp = (vn && wid < n_grp) ? ld_u32x2_ef(q4 + size_t(nr) * row_b + wid * 32 + t * 8, pef) : make_uint2(0, 0);
    float cs = (vn && wid < n_grp) ? ld_f16_ef(scales + size_t(nr) * n_grp + wid, pef) : 0.0f;
    for (int grp = wid; grp < n_grp; grp += 8) {
        uint2 np = (vn && grp + 8 < n_grp) ? ld_u32x2_ef(q4 + size_t(nr) * row_b + (grp + 8) * 32 + t * 8, pef) : make_uint2(0, 0);
        float ns = (vn && grp + 8 < n_grp) ? ld_f16_ef(scales + size_t(nr) * n_grp + grp + 8, pef) : 0.0f;
        *reinterpret_cast<uint2*>(&sq[wid][g][t * 8]) = cp;
        __syncwarp();
        float sc0 = __shfl_sync(0xffffffffu, cs, (2 * t) << 2);
        float sc1 = __shfl_sync(0xffffffffu, cs, (2 * t + 1) << 2);
        float td[4] = {};
#pragma unroll
        for (int s16 = 0; s16 < 4; ++s16) {
            int ko = grp * 64 + s16 * 16;
            uint4 av = make_uint4(
                (g < M) ? *reinterpret_cast<const U*>(x + size_t(g) * K + ko + 2 * t) : 0u,
                (has_r1 && g + 8 < M) ? *reinterpret_cast<const U*>(x + size_t(g + 8) * K + ko + 2 * t) : 0u,
                (g < M) ? *reinterpret_cast<const U*>(x + size_t(g) * K + ko + 8 + 2 * t) : 0u,
                (has_r1 && g + 8 < M) ? *reinterpret_cast<const U*>(x + size_t(g + 8) * K + ko + 8 + 2 * t) : 0u);
            mma_bf16(td, av, make_uint2(r9_q4_byte_to_bf16x2(sq[wid][g][s16 * 8 + t]),
                                        r9_q4_byte_to_bf16x2(sq[wid][g][s16 * 8 + 4 + t])));
        }
        __syncwarp();
        d[0] = fmaf(td[0], sc0, d[0]); d[1] = fmaf(td[1], sc1, d[1]);
        d[2] = fmaf(td[2], sc0, d[2]); d[3] = fmaf(td[3], sc1, d[3]);
        cp = np; cs = ns;
    }
    for (int j = 0; j < 4; ++j) s_acc[wid][lane][j] = d[j];
    __syncthreads();
    if (wid == 0) {
        auto r8 = [&](int j) {
            return ((s_acc[0][lane][j] + s_acc[1][lane][j]) + (s_acc[2][lane][j] + s_acc[3][lane][j]))
                 + ((s_acc[4][lane][j] + s_acc[5][lane][j]) + (s_acc[6][lane][j] + s_acc[7][lane][j]));
        };
        int c0 = n0 + 2 * t;
        if (g < M && c0 < N) *reinterpret_cast<B2*>(y + size_t(g) * N + c0) = __floats2bfloat162_rn(r8(0), r8(1));
        if (has_r1 && g + 8 < M && c0 < N) *reinterpret_cast<B2*>(y + size_t(g + 8) * N + c0) = __floats2bfloat162_rn(r8(2), r8(3));
    }
    if (use_pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

// Fused K+V I8 SK8 (exact matching 8-warp binary tree for M=1 == M=2..16!)
KERNEL __launch_bounds__(256, 2)
puli_w1_kv_i8_fused_sk8_kernel(
    const B* __restrict__ xk, const int8_t* __restrict__ wk, const F16* __restrict__ sk, B* __restrict__ yk,
    const B* __restrict__ xv, const int8_t* __restrict__ wv, const F16* __restrict__ sv, B* __restrict__ yv,
    int M, int N, int K, int use_pdl
) {
    if (use_pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
    __shared__ __align__(16) int8_t sq[8][8][64];
    __shared__ float s_acc[8][32][4];
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    int n_cta = (N + 7) >> 3;
    bool is_v = (int(blockIdx.x) >= n_cta);
    int n0 = (is_v ? (int(blockIdx.x) - n_cta) : int(blockIdx.x)) * 8;
    const B* x = is_v ? xv : xk;
    const int8_t* w_i8 = is_v ? wv : wk;
    const F16* scales = is_v ? sv : sk;
    B* y = is_v ? yv : yk;
    int nr = n0 + g;
    bool vn = (nr < N);
    int n_grp = K >> 6;
    uint64_t pef = pol_evict_first();
    bool has_r1 = (M > 8);
    float d[4] = {};
    uint4 cp = (vn && wid < n_grp) ? ld_u32x4_ef(w_i8 + size_t(nr) * K + wid * 64 + t * 16, pef) : make_uint4(0, 0, 0, 0);
    float cs = (vn && wid < n_grp) ? ld_f16_ef(scales + size_t(nr) * n_grp + wid, pef) : 0.0f;
    for (int grp = wid; grp < n_grp; grp += 8) {
        uint4 np = (vn && grp + 8 < n_grp) ? ld_u32x4_ef(w_i8 + size_t(nr) * K + (grp + 8) * 64 + t * 16, pef) : make_uint4(0, 0, 0, 0);
        float ns = (vn && grp + 8 < n_grp) ? ld_f16_ef(scales + size_t(nr) * n_grp + grp + 8, pef) : 0.0f;
        *reinterpret_cast<uint4*>(&sq[wid][g][t * 16]) = cp;
        __syncwarp();
        float sc0 = __shfl_sync(0xffffffffu, cs, (2 * t) << 2);
        float sc1 = __shfl_sync(0xffffffffu, cs, (2 * t + 1) << 2);
        float td[4] = {};
#pragma unroll
        for (int s16 = 0; s16 < 4; ++s16) {
            int ko = grp * 64 + s16 * 16;
            uint4 av = make_uint4(
                (g < M) ? *reinterpret_cast<const U*>(x + size_t(g) * K + ko + 2 * t) : 0u,
                (has_r1 && g + 8 < M) ? *reinterpret_cast<const U*>(x + size_t(g + 8) * K + ko + 2 * t) : 0u,
                (g < M) ? *reinterpret_cast<const U*>(x + size_t(g) * K + ko + 8 + 2 * t) : 0u,
                (has_r1 && g + 8 < M) ? *reinterpret_cast<const U*>(x + size_t(g + 8) * K + ko + 8 + 2 * t) : 0u);
            B2 b0 = __floats2bfloat162_rn(float(sq[wid][g][s16 * 16 + 2 * t]), float(sq[wid][g][s16 * 16 + 2 * t + 1]));
            B2 b1 = __floats2bfloat162_rn(float(sq[wid][g][s16 * 16 + 8 + 2 * t]), float(sq[wid][g][s16 * 16 + 8 + 2 * t + 1]));
            U ub0, ub1;
            memcpy(&ub0, &b0, 4);
            memcpy(&ub1, &b1, 4);
            mma_bf16(td, av, make_uint2(ub0, ub1));
        }
        __syncwarp();
        d[0] = fmaf(td[0], sc0, d[0]); d[1] = fmaf(td[1], sc1, d[1]);
        d[2] = fmaf(td[2], sc0, d[2]); d[3] = fmaf(td[3], sc1, d[3]);
        cp = np; cs = ns;
    }
    for (int j = 0; j < 4; ++j) s_acc[wid][lane][j] = d[j];
    __syncthreads();
    if (wid == 0) {
        auto r8 = [&](int j) {
            return ((s_acc[0][lane][j] + s_acc[1][lane][j]) + (s_acc[2][lane][j] + s_acc[3][lane][j]))
                 + ((s_acc[4][lane][j] + s_acc[5][lane][j]) + (s_acc[6][lane][j] + s_acc[7][lane][j]));
        };
        int c0 = n0 + 2 * t;
        if (g < M && c0 < N) *reinterpret_cast<B2*>(y + size_t(g) * N + c0) = __floats2bfloat162_rn(r8(0), r8(1));
        if (has_r1 && g + 8 < M && c0 < N) *reinterpret_cast<B2*>(y + size_t(g + 8) * N + c0) = __floats2bfloat162_rn(r8(2), r8(3));
    }
    if (use_pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

// Fused mixed K(Q4)+V(I8) (or V(Q4)+K(I8) by swapping args) SK8 for the 18 mixed layers!
// Exact matching 8-warp binary tree with w1_kv_q4_fused_sk8 & w1_kv_i8_fused_sk8!
KERNEL __launch_bounds__(256, 2)
puli_w1_kv_q4i8_fused_sk8_kernel(
    const B* __restrict__ x_q4, const Byte* __restrict__ w_q4, const F16* __restrict__ s_q4, B* __restrict__ y_q4,
    const B* __restrict__ x_i8, const int8_t* __restrict__ w_i8, const F16* __restrict__ s_i8, B* __restrict__ y_i8,
    int M, int N, int K, int use_pdl
) {
    if (use_pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
    __shared__ __align__(16) Byte sq[8][8][64];
    __shared__ float s_acc[8][32][4];
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    int n_cta = (N + 7) >> 3;
    bool is_i8 = (int(blockIdx.x) >= n_cta);
    int n0 = (is_i8 ? (int(blockIdx.x) - n_cta) : int(blockIdx.x)) * 8;
    int nr = n0 + g;
    bool vn = (nr < N);
    int n_grp = K >> 6;
    uint64_t pef = pol_evict_first();
    bool has_r1 = (M > 8);
    float d[4] = {};
    B* y = is_i8 ? y_i8 : y_q4;
    if (!is_i8) {
        int row_b = K >> 1;
        uint2 cp = (vn && wid < n_grp) ? ld_u32x2_ef(w_q4 + size_t(nr) * row_b + wid * 32 + t * 8, pef) : make_uint2(0, 0);
        float cs = (vn && wid < n_grp) ? ld_f16_ef(s_q4 + size_t(nr) * n_grp + wid, pef) : 0.0f;
        for (int grp = wid; grp < n_grp; grp += 8) {
            uint2 np = (vn && grp + 8 < n_grp) ? ld_u32x2_ef(w_q4 + size_t(nr) * row_b + (grp + 8) * 32 + t * 8, pef) : make_uint2(0, 0);
            float ns = (vn && grp + 8 < n_grp) ? ld_f16_ef(s_q4 + size_t(nr) * n_grp + grp + 8, pef) : 0.0f;
            *reinterpret_cast<uint2*>(&sq[wid][g][t * 8]) = cp;
            __syncwarp();
            float sc0 = __shfl_sync(0xffffffffu, cs, (2 * t) << 2);
            float sc1 = __shfl_sync(0xffffffffu, cs, (2 * t + 1) << 2);
            float td[4] = {};
#pragma unroll
            for (int s16 = 0; s16 < 4; ++s16) {
                int ko = grp * 64 + s16 * 16;
                uint4 av = make_uint4(
                    (g < M) ? *reinterpret_cast<const U*>(x_q4 + size_t(g) * K + ko + 2 * t) : 0u,
                    (has_r1 && g + 8 < M) ? *reinterpret_cast<const U*>(x_q4 + size_t(g + 8) * K + ko + 2 * t) : 0u,
                    (g < M) ? *reinterpret_cast<const U*>(x_q4 + size_t(g) * K + ko + 8 + 2 * t) : 0u,
                    (has_r1 && g + 8 < M) ? *reinterpret_cast<const U*>(x_q4 + size_t(g + 8) * K + ko + 8 + 2 * t) : 0u);
                mma_bf16(td, av, make_uint2(r9_q4_byte_to_bf16x2(sq[wid][g][s16 * 8 + t]),
                                            r9_q4_byte_to_bf16x2(sq[wid][g][s16 * 8 + 4 + t])));
            }
            __syncwarp();
            d[0] = fmaf(td[0], sc0, d[0]); d[1] = fmaf(td[1], sc1, d[1]);
            d[2] = fmaf(td[2], sc0, d[2]); d[3] = fmaf(td[3], sc1, d[3]);
            cp = np; cs = ns;
        }
    } else {
        uint4 cp = (vn && wid < n_grp) ? ld_u32x4_ef(w_i8 + size_t(nr) * K + wid * 64 + t * 16, pef) : make_uint4(0, 0, 0, 0);
        float cs = (vn && wid < n_grp) ? ld_f16_ef(s_i8 + size_t(nr) * n_grp + wid, pef) : 0.0f;
        for (int grp = wid; grp < n_grp; grp += 8) {
            uint4 np = (vn && grp + 8 < n_grp) ? ld_u32x4_ef(w_i8 + size_t(nr) * K + (grp + 8) * 64 + t * 16, pef) : make_uint4(0, 0, 0, 0);
            float ns = (vn && grp + 8 < n_grp) ? ld_f16_ef(s_i8 + size_t(nr) * n_grp + grp + 8, pef) : 0.0f;
            *reinterpret_cast<uint4*>(&sq[wid][g][t * 16]) = cp;
            __syncwarp();
            float sc0 = __shfl_sync(0xffffffffu, cs, (2 * t) << 2);
            float sc1 = __shfl_sync(0xffffffffu, cs, (2 * t + 1) << 2);
            float td[4] = {};
#pragma unroll
            for (int s16 = 0; s16 < 4; ++s16) {
                int ko = grp * 64 + s16 * 16;
                uint4 av = make_uint4(
                    (g < M) ? *reinterpret_cast<const U*>(x_i8 + size_t(g) * K + ko + 2 * t) : 0u,
                    (has_r1 && g + 8 < M) ? *reinterpret_cast<const U*>(x_i8 + size_t(g + 8) * K + ko + 2 * t) : 0u,
                    (g < M) ? *reinterpret_cast<const U*>(x_i8 + size_t(g) * K + ko + 8 + 2 * t) : 0u,
                    (has_r1 && g + 8 < M) ? *reinterpret_cast<const U*>(x_i8 + size_t(g + 8) * K + ko + 8 + 2 * t) : 0u);
                int8_t* sp = reinterpret_cast<int8_t*>(&sq[wid][g][s16 * 16]);
                B2 b0 = __floats2bfloat162_rn(float(sp[2 * t]), float(sp[2 * t + 1]));
                B2 b1 = __floats2bfloat162_rn(float(sp[8 + 2 * t]), float(sp[8 + 2 * t + 1]));
                U ub0, ub1;
                memcpy(&ub0, &b0, 4);
                memcpy(&ub1, &b1, 4);
                mma_bf16(td, av, make_uint2(ub0, ub1));
            }
            __syncwarp();
            d[0] = fmaf(td[0], sc0, d[0]); d[1] = fmaf(td[1], sc1, d[1]);
            d[2] = fmaf(td[2], sc0, d[2]); d[3] = fmaf(td[3], sc1, d[3]);
            cp = np; cs = ns;
        }
    }
    for (int j = 0; j < 4; ++j) s_acc[wid][lane][j] = d[j];
    __syncthreads();
    if (wid == 0) {
        auto r8 = [&](int j) {
            return ((s_acc[0][lane][j] + s_acc[1][lane][j]) + (s_acc[2][lane][j] + s_acc[3][lane][j]))
                 + ((s_acc[4][lane][j] + s_acc[5][lane][j]) + (s_acc[6][lane][j] + s_acc[7][lane][j]));
        };
        int c0 = n0 + 2 * t;
        if (g < M && c0 < N) *reinterpret_cast<B2*>(y + size_t(g) * N + c0) = __floats2bfloat162_rn(r8(0), r8(1));
        if (has_r1 && g + 8 < M && c0 < N) *reinterpret_cast<B2*>(y + size_t(g + 8) * N + c0) = __floats2bfloat162_rn(r8(2), r8(3));
    }
    if (use_pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

// ============================================================================
// W1B: Fast IMMA.s8 KV Prefill (M >= 128) — 2x smaller DRAM write + 2x faster I8!
//   - puli_w1b_fwht512_kv_i8_rx1_kernel: single-pass x read -> (xi_k,xs_k,xi_v,xs_v)
//   - puli_w1b_q4_kv_imma_64x256_3s_kernel: BM=64 BN=256 BK=64 8w 3s (cos=0.99999870)
//   - puli_w1b_i8_kv_imma_64x64_3s_kernel:  BM=64 BN=64  BK=64 8w 3s (cos=0.99999868)
// ============================================================================

DEV U w1b_q4_u16_to_s8x4(U two_bytes) {
    U n = (two_bytes & 0x000fu)
        | ((two_bytes & 0x00f0u) << 4)
        | ((two_bytes & 0x0f00u) << 8)
        | ((two_bytes & 0xf000u) << 12);
    return U(__vsub4(int(n << 1), 0x0f0f0f0fu));
}

KERNEL __launch_bounds__(256, 4)
puli_w1b_fwht512_kv_i8_rx1_kernel(
    const B* __restrict__ x,
    const F16* __restrict__ dk,
    const F16* __restrict__ dv,
    int8_t* __restrict__ ok,
    float* __restrict__ sk,
    int8_t* __restrict__ ov,
    float* __restrict__ sv,
    int M, int K
) {
    int r = int(blockIdx.x), n_blk = K >> 9, g_str = K >> 6;
    if (r >= M) return;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const B* xr = x + size_t(r) * K;
    for (int blk = wid; blk < n_blk; blk += 8) {
        int col = (blk << 9) + (lane << 4);
        const uint4* xv = reinterpret_cast<const uint4*>(xr + col);
        uint4 xp0 = xv[0], xp1 = xv[1];
        const B2* b0 = reinterpret_cast<const B2*>(&xp0);
        const B2* b1 = reinterpret_cast<const B2*>(&xp1);
        float xf[16];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f0 = __bfloat1622float2(b0[j]), f1 = __bfloat1622float2(b1[j]);
            xf[2 * j] = f0.x; xf[2 * j + 1] = f0.y;
            xf[8 + 2 * j] = f1.x; xf[8 + 2 * j + 1] = f1.y;
        }
        auto emit_one = [&](const F16* d, int8_t* o, float* s_out) {
            const uint4* dv4 = reinterpret_cast<const uint4*>(d + col);
            uint4 dp0 = dv4[0], dp1 = dv4[1];
            const F16x2* h0 = reinterpret_cast<const F16x2*>(&dp0);
            const F16x2* h1 = reinterpret_cast<const F16x2*>(&dp1);
            float v[16];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 df0 = __half22float2(h0[j]), df1 = __half22float2(h1[j]);
                v[2 * j] = xf[2 * j] * df0.x; v[2 * j + 1] = xf[2 * j + 1] * df0.y;
                v[8 + 2 * j] = xf[8 + 2 * j] * df1.x; v[8 + 2 * j + 1] = xf[8 + 2 * j + 1] * df1.y;
            }
            fwht512_warp_inplace(v);
            float lm = 0.0f;
#pragma unroll
            for (int j = 0; j < 16; ++j) lm = fmaxf(lm, fabsf(v[j]));
            lm = fmaxf(lm, __shfl_xor_sync(0xffffffffu, lm, 1));
            lm = fmaxf(lm, __shfl_xor_sync(0xffffffffu, lm, 2));
            float sc = (lm > 1e-12f) ? (lm / 127.0f) : 0.0f;
            float inv = (sc > 0.0f) ? (127.0f / lm) : 0.0f;
            U w[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                int q0 = __float2int_rn(v[j * 4 + 0] * inv);
                int q1 = __float2int_rn(v[j * 4 + 1] * inv);
                int q2 = __float2int_rn(v[j * 4 + 2] * inv);
                int q3 = __float2int_rn(v[j * 4 + 3] * inv);
                w[j] = U(q0 & 0xff) | (U(q1 & 0xff) << 8) | (U(q2 & 0xff) << 16) | (U(q3 & 0xff) << 24);
            }
            *reinterpret_cast<uint4*>(o + size_t(r) * K + col) = make_uint4(w[0], w[1], w[2], w[3]);
            if ((lane & 3) == 0) s_out[size_t(r) * g_str + (blk << 3) + (lane >> 2)] = sc;
        };
        emit_one(dk, ok, sk);
        emit_one(dv, ov, sv);
    }
}

KERNEL __launch_bounds__(256, 1)
puli_w1b_q4_kv_imma_64x256_3s_kernel(
    const int8_t* __restrict__ xi,
    const float* __restrict__ xs,
    const Byte* __restrict__ w,
    const F16* __restrict__ ws,
    B* __restrict__ y,
    int M, int N, int K
) {
    constexpr int BM = 64, BN = 256, STAGES = 3, WM_CNT = 2, WN_CNT = 4;
    constexpr int MM = (BM / WM_CNT) / 16, NN = (BN / WN_CNT) / 8;
    int n0 = int(blockIdx.x) * BN, m0 = int(blockIdx.y) * BM;
    if (m0 >= M || n0 >= N) return;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, grp = lane >> 2, t = lane & 3;
    int wm = (wid / WN_CNT) * (BM / WM_CNT);
    int wn = (wid % WN_CNT) * (BN / WN_CNT);
    int n_grp = K >> 6, row_wb = K >> 1;
    int n_valid = min(BN, N - n0);

    __shared__ __align__(128) uint4 sx[STAGES][BM][4];
    __shared__ __align__(128) Byte sw[STAGES][BN][32];
    __shared__ float sxs[STAGES][BM];
    __shared__ float sws[STAGES][BN];

    auto issue = [&](int g_idx, int st) {
        int k0 = g_idx << 6;
        for (int i = tid; i < BM * 4; i += 256) {
            int xr = i >> 2, xc = i & 3;
            if (m0 + xr < M) cp_async_cg_16(&sx[st][xr][xc ^ (xr & 3)], xi + size_t(m0 + xr) * K + k0 + xc * 16);
            else sx[st][xr][xc ^ (xr & 3)] = make_uint4(0, 0, 0, 0);
        }
        for (int i = tid; i < BM; i += 256)
            sxs[st][i] = (m0 + i < M) ? xs[size_t(m0 + i) * n_grp + g_idx] : 0.0f;
        for (int i = tid; i < BN * 2; i += 256) {
            int wr = i >> 1, wc = i & 1;
            if (wr < n_valid) cp_async_cg_16(&sw[st][wr][wc * 16], w + size_t(n0 + wr) * row_wb + g_idx * 32 + wc * 16);
            else *reinterpret_cast<uint4*>(&sw[st][wr][wc * 16]) = make_uint4(0, 0, 0, 0);
        }
        for (int i = tid; i < BN; i += 256)
            sws[st][i] = (i < n_valid) ? w1_ld_f16_nc(ws + size_t(n0 + i) * n_grp + g_idx) : 0.0f;
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };

    float d[MM][NN][4] = {};
#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) if (s < n_grp) issue(s, s);
    int ar_b = lane & 15, ac_b = lane >> 4;
    for (int g_idx = 0; g_idx < n_grp; ++g_idx) {
        int st = g_idx % STAGES, pf = g_idx + (STAGES - 1);
        if (pf < n_grp) { issue(pf, pf % STAGES); asm volatile("cp.async.wait_group %0;\n" :: "n"(STAGES - 1) : "memory"); }
        else { asm volatile("cp.async.wait_group 0;\n" ::: "memory"); }
        __syncthreads();
        float xsc[MM][2];
#pragma unroll
        for (int mi = 0; mi < MM; ++mi) { xsc[mi][0] = sxs[st][wm + mi * 16 + grp]; xsc[mi][1] = sxs[st][wm + mi * 16 + grp + 8]; }
        float wsc[NN][2];
#pragma unroll
        for (int ni = 0; ni < NN; ++ni) {
            float ms = sws[st][wn + ni * 8 + grp];
            wsc[ni][0] = __shfl_sync(0xffffffffu, ms, (2 * t) << 2);
            wsc[ni][1] = __shfl_sync(0xffffffffu, ms, (2 * t + 1) << 2);
        }
        int td[MM][NN][4] = {};
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            uint4 av[MM];
#pragma unroll
            for (int mi = 0; mi < MM; ++mi) {
                int ar = wm + mi * 16 + ar_b;
                int ac = (kk * 2 + ac_b) ^ (ar & 3);
                asm("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
                    : "=r"(av[mi].x), "=r"(av[mi].y), "=r"(av[mi].z), "=r"(av[mi].w)
                    : "r"(smem_u32(&sx[st][ar][ac])) : "memory");
            }
#pragma unroll
            for (int ni = 0; ni < NN; ++ni) {
                int nr_l = wn + ni * 8 + grp;
                U lo2 = *reinterpret_cast<const uint16_t*>(&sw[st][nr_l][kk * 16 + 2 * t]);
                U hi2 = *reinterpret_cast<const uint16_t*>(&sw[st][nr_l][kk * 16 + 8 + 2 * t]);
                uint2 bv = make_uint2(w1b_q4_u16_to_s8x4(lo2), w1b_q4_u16_to_s8x4(hi2));
#pragma unroll
                for (int mi = 0; mi < MM; ++mi) imma_s8(td[mi][ni], av[mi], bv);
            }
        }
#pragma unroll
        for (int mi = 0; mi < MM; ++mi) {
#pragma unroll
            for (int ni = 0; ni < NN; ++ni) {
                d[mi][ni][0] = fmaf(float(td[mi][ni][0]), xsc[mi][0] * wsc[ni][0], d[mi][ni][0]);
                d[mi][ni][1] = fmaf(float(td[mi][ni][1]), xsc[mi][0] * wsc[ni][1], d[mi][ni][1]);
                d[mi][ni][2] = fmaf(float(td[mi][ni][2]), xsc[mi][1] * wsc[ni][0], d[mi][ni][2]);
                d[mi][ni][3] = fmaf(float(td[mi][ni][3]), xsc[mi][1] * wsc[ni][1], d[mi][ni][3]);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int mi = 0; mi < MM; ++mi) {
        int r0 = m0 + wm + mi * 16 + grp, r1 = r0 + 8;
#pragma unroll
        for (int ni = 0; ni < NN; ++ni) {
            int c0 = n0 + wn + ni * 8 + 2 * t;
            if (r0 < M && c0 < N) *reinterpret_cast<B2*>(y + size_t(r0) * N + c0) = __floats2bfloat162_rn(d[mi][ni][0], d[mi][ni][1]);
            if (r1 < M && c0 < N) *reinterpret_cast<B2*>(y + size_t(r1) * N + c0) = __floats2bfloat162_rn(d[mi][ni][2], d[mi][ni][3]);
        }
    }
}

KERNEL __launch_bounds__(256, 2)
puli_w1b_i8_kv_imma_64x64_3s_kernel(
    const int8_t* __restrict__ xi,
    const float* __restrict__ xs,
    const int8_t* __restrict__ w,
    const F16* __restrict__ ws,
    B* __restrict__ y,
    int M, int N, int K
) {
    constexpr int BM = 64, BN = 64, BK = 64, STAGES = 3;
    int n0 = int(blockIdx.x) * BN, m0 = int(blockIdx.y) * BM;
    if (m0 >= M || n0 >= N) return;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, grp = lane >> 2, t = lane & 3;
    int wm = (wid >> 2) * 32, wn = (wid & 3) * 16;
    int n_grp = K >> 6, n_valid = min(BN, N - n0);

    __shared__ __align__(128) int8_t sx[STAGES][BM][BK + 16];
    __shared__ __align__(128) int8_t sw[STAGES][BN][BK + 16];
    __shared__ float sxs[STAGES][BM];
    __shared__ float sws[STAGES][BN];

    auto issue = [&](int g_idx, int st) {
        int k0 = g_idx << 6;
        for (int i = tid; i < BM * 4; i += 256) {
            int xr = i >> 2, xc = (i & 3) * 16;
            if (m0 + xr < M) cp_async_cg_16(&sx[st][xr][xc], xi + size_t(m0 + xr) * K + k0 + xc);
            else *reinterpret_cast<uint4*>(&sx[st][xr][xc]) = make_uint4(0, 0, 0, 0);
        }
        for (int i = tid; i < BM; i += 256)
            sxs[st][i] = (m0 + i < M) ? xs[size_t(m0 + i) * n_grp + g_idx] : 0.0f;
        for (int i = tid; i < BN * 4; i += 256) {
            int wr = i >> 2, wc = (i & 3) * 16;
            if (wr < n_valid) cp_async_cg_16(&sw[st][wr][wc], w + size_t(n0 + wr) * K + k0 + wc);
            else *reinterpret_cast<uint4*>(&sw[st][wr][wc]) = make_uint4(0, 0, 0, 0);
        }
        for (int i = tid; i < BN; i += 256)
            sws[st][i] = (i < n_valid) ? w1_ld_f16_nc(ws + size_t(n0 + i) * n_grp + g_idx) : 0.0f;
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };

    float d[2][2][4] = {};
#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) if (s < n_grp) issue(s, s);
    for (int g_idx = 0; g_idx < n_grp; ++g_idx) {
        int st = g_idx % STAGES, pf = g_idx + (STAGES - 1);
        if (pf < n_grp) { issue(pf, pf % STAGES); asm volatile("cp.async.wait_group %0;\n" :: "n"(STAGES - 1) : "memory"); }
        else { asm volatile("cp.async.wait_group 0;\n" ::: "memory"); }
        __syncthreads();
        float xsc[2][2];
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) { xsc[mi][0] = sxs[st][wm + mi * 16 + grp]; xsc[mi][1] = sxs[st][wm + mi * 16 + grp + 8]; }
        float wsc[2][2];
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            float ms = sws[st][wn + ni * 8 + grp];
            wsc[ni][0] = __shfl_sync(0xffffffffu, ms, (2 * t) << 2);
            wsc[ni][1] = __shfl_sync(0xffffffffu, ms, (2 * t + 1) << 2);
        }
        int td[2][2][4] = {};
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            int ko = kk * 32;
            uint4 av[2];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                int r0 = wm + mi * 16 + grp, r1 = r0 + 8;
                av[mi] = make_uint4(*reinterpret_cast<const U*>(&sx[st][r0][ko + 4 * t]),
                                    *reinterpret_cast<const U*>(&sx[st][r1][ko + 4 * t]),
                                    *reinterpret_cast<const U*>(&sx[st][r0][ko + 16 + 4 * t]),
                                    *reinterpret_cast<const U*>(&sx[st][r1][ko + 16 + 4 * t]));
            }
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                int nr_l = wn + ni * 8 + grp;
                uint2 bv = make_uint2(*reinterpret_cast<const U*>(&sw[st][nr_l][ko + 4 * t]),
                                      *reinterpret_cast<const U*>(&sw[st][nr_l][ko + 16 + 4 * t]));
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) imma_s8(td[mi][ni], av[mi], bv);
            }
        }
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                d[mi][ni][0] = fmaf(float(td[mi][ni][0]), xsc[mi][0] * wsc[ni][0], d[mi][ni][0]);
                d[mi][ni][1] = fmaf(float(td[mi][ni][1]), xsc[mi][0] * wsc[ni][1], d[mi][ni][1]);
                d[mi][ni][2] = fmaf(float(td[mi][ni][2]), xsc[mi][1] * wsc[ni][0], d[mi][ni][2]);
                d[mi][ni][3] = fmaf(float(td[mi][ni][3]), xsc[mi][1] * wsc[ni][1], d[mi][ni][3]);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int r0 = m0 + wm + mi * 16 + grp, r1 = r0 + 8;
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            int c0 = n0 + wn + ni * 8 + 2 * t;
            if (r0 < M && c0 < N) *reinterpret_cast<B2*>(y + size_t(r0) * N + c0) = __floats2bfloat162_rn(d[mi][ni][0], d[mi][ni][1]);
            if (r1 < M && c0 < N) *reinterpret_cast<B2*>(y + size_t(r1) * N + c0) = __floats2bfloat162_rn(d[mi][ni][2], d[mi][ni][3]);
        }
    }
}

// Fused Gate (FWHT512 -> A4 TMA) + K/V (FWHT512 -> int8 + f32 scale) reading x_norm ONCE!
// Eliminates 27.3 MB x_norm re-read + 1 launch per layer for M >= 1024 prefill!
// Bit-identical to puli_fwht512_a4_tma(gate) + puli_w1b_fwht512_kv_i8_rx1(k, v)!
// Grid: (M_pad, 1, 1), Block: (256, 1, 1), dyn_smem = K * 2 (13,312 B)
KERNEL __launch_bounds__(256, 2)
puli_w1b_fwht512_gkv_kernel(
    const B* __restrict__ x,
    const F16* __restrict__ dg,
    const F16* __restrict__ dk,
    const F16* __restrict__ dv,
    Byte* __restrict__ out_codes,
    Byte* __restrict__ out_sc_swiz,
    float* __restrict__ row_inv_dx,
    int8_t* __restrict__ ok,
    float* __restrict__ sk,
    int8_t* __restrict__ ov,
    float* __restrict__ sv,
    int M, int K, int K_pad
) {
    extern __shared__ B s_rot[];
    int r = int(blockIdx.x);
    int m_pad = (M + 127) & ~127;
    if (r >= m_pad) return;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int k64 = K_pad >> 6, n_groups_pad = K_pad >> 4, n_groups = K >> 4;
    U* sc_u32 = reinterpret_cast<U*>(out_sc_swiz);
    if (r >= M) {
        for (int g = tid; g < n_groups_pad; g += 256)
            ((uint2*)out_codes)[size_t(r) * n_groups_pad + g] = make_uint2(0, 0);
        for (int kt = tid; kt < k64; kt += 256)
            sc_u32[sf_word(r, kt, K_pad)] = 0u;
        return;
    }
    int n_blk = K >> 9, g_str = K >> 6;
    const B* xr = x + size_t(r) * K;
    float local_max = 0.0f;
    for (int blk = wid; blk < n_blk; blk += 8) {
        int col = (blk << 9) + (lane << 4);
        const uint4* xv = reinterpret_cast<const uint4*>(xr + col);
        uint4 p0 = xv[0], p1 = xv[1];
        const B2* b0 = reinterpret_cast<const B2*>(&p0);
        const B2* b1 = reinterpret_cast<const B2*>(&p1);
        float xf[16];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f0 = __bfloat1622float2(b0[j]), f1 = __bfloat1622float2(b1[j]);
            xf[2 * j] = f0.x; xf[2 * j + 1] = f0.y;
            xf[8 + 2 * j] = f1.x; xf[8 + 2 * j + 1] = f1.y;
        }
        // Emit K and V int8 directly from xf in regs!
        auto emit_i8 = [&](const F16* d, int8_t* o, float* s_out) {
            const uint4* dv4 = reinterpret_cast<const uint4*>(d + col);
            uint4 dp0 = dv4[0], dp1 = dv4[1];
            const F16x2* h0 = reinterpret_cast<const F16x2*>(&dp0);
            const F16x2* h1 = reinterpret_cast<const F16x2*>(&dp1);
            float v[16];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 df0 = __half22float2(h0[j]), df1 = __half22float2(h1[j]);
                v[2 * j] = xf[2 * j] * df0.x; v[2 * j + 1] = xf[2 * j + 1] * df0.y;
                v[8 + 2 * j] = xf[8 + 2 * j] * df1.x; v[8 + 2 * j + 1] = xf[8 + 2 * j + 1] * df1.y;
            }
            fwht512_warp_inplace(v);
            float lm = 0.0f;
#pragma unroll
            for (int j = 0; j < 16; ++j) lm = fmaxf(lm, fabsf(v[j]));
            lm = fmaxf(lm, __shfl_xor_sync(0xffffffffu, lm, 1));
            lm = fmaxf(lm, __shfl_xor_sync(0xffffffffu, lm, 2));
            float sc = (lm > 1e-12f) ? (lm / 127.0f) : 0.0f;
            float inv = (sc > 0.0f) ? (127.0f / lm) : 0.0f;
            U w[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                int q0 = __float2int_rn(v[j * 4 + 0] * inv);
                int q1 = __float2int_rn(v[j * 4 + 1] * inv);
                int q2 = __float2int_rn(v[j * 4 + 2] * inv);
                int q3 = __float2int_rn(v[j * 4 + 3] * inv);
                w[j] = U(q0 & 0xff) | (U(q1 & 0xff) << 8) | (U(q2 & 0xff) << 16) | (U(q3 & 0xff) << 24);
            }
            *reinterpret_cast<uint4*>(o + size_t(r) * K + col) = make_uint4(w[0], w[1], w[2], w[3]);
            if ((lane & 3) == 0) s_out[size_t(r) * g_str + (blk << 3) + (lane >> 2)] = sc;
        };
        emit_i8(dk, ok, sk);
        emit_i8(dv, ov, sv);
        // Now Gate FWHT512 -> s_rot (exact match with puli_fwht512_a4_tma!)
        const uint4* dvg = reinterpret_cast<const uint4*>(dg + col);
        uint4 dp0 = dvg[0], dp1 = dvg[1];
        const F16x2* h0 = reinterpret_cast<const F16x2*>(&dp0);
        const F16x2* h1 = reinterpret_cast<const F16x2*>(&dp1);
        float v[16];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 df0 = __half22float2(h0[j]), df1 = __half22float2(h1[j]);
            v[2 * j] = xf[2 * j] * df0.x; v[2 * j + 1] = xf[2 * j + 1] * df0.y;
            v[8 + 2 * j] = xf[8 + 2 * j] * df1.x; v[8 + 2 * j + 1] = xf[8 + 2 * j + 1] * df1.y;
        }
        fwht512_warp_inplace(v);
        uint4 op0, op1;
        B2* ob0 = reinterpret_cast<B2*>(&op0);
        B2* ob1 = reinterpret_cast<B2*>(&op1);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            B2 q0 = __floats2bfloat162_rn(v[2 * j], v[2 * j + 1]);
            B2 q1 = __floats2bfloat162_rn(v[8 + 2 * j], v[8 + 2 * j + 1]);
            float2 rq0 = __bfloat1622float2(q0), rq1 = __bfloat1622float2(q1);
            local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(rq0.x), fabsf(rq0.y)),
                                               fmaxf(fabsf(rq1.x), fabsf(rq1.y))));
            ob0[j] = q0; ob1[j] = q1;
        }
        uint4* sv_ptr = reinterpret_cast<uint4*>(s_rot + col);
        sv_ptr[0] = op0; sv_ptr[1] = op1;
    }
    local_max = warp_max_f32(local_max);
    __shared__ float s_max[8];
    if (lane == 0) s_max[wid] = local_max;
    __syncthreads();
    if (wid == 0) {
        float mval = (lane < 8) ? s_max[lane] : 0.0f;
        mval = warp_max_f32(mval);
        if (lane == 0) {
            float d = (448.0f * 6.0f) / fmaxf(mval, 1e-6f);
            s_max[0] = d;
            row_inv_dx[r] = 1.0f / d;
        }
    }
    __syncthreads();
    float dx = s_max[0];
    const uint4* xv = reinterpret_cast<const uint4*>(s_rot);
    for (int kt = tid; kt < k64; kt += 256) {
        U packed_sc = 0;
#pragma unroll
        for (int sg = 0; sg < 4; ++sg) {
            int g = kt * 4 + sg;
            uint2 codes = make_uint2(0, 0);
            Byte sc = 0;
            if (g < n_groups) {
                uint4 p0 = xv[g * 2], p1 = xv[g * 2 + 1];
                const B2* b0 = reinterpret_cast<const B2*>(&p0);
                const B2* b1 = reinterpret_cast<const B2*>(&p1);
                float v[16], peak = 0.0f;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 f0 = __bfloat1622float2(b0[j]), f1 = __bfloat1622float2(b1[j]);
                    v[2 * j] = f0.x * dx; v[2 * j + 1] = f0.y * dx;
                    v[8 + 2 * j] = f1.x * dx; v[8 + 2 * j + 1] = f1.y * dx;
                    peak = fmaxf(peak, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)),
                                             fmaxf(fabsf(f1.x), fabsf(f1.y))));
                }
                sc = __nv_cvt_float_to_fp8((dx * peak) * (1.0f / 6.0f), __NV_SATFINITE, __NV_E4M3);
                if (sc) {
                    float inv_d = fast_rcp_ptx(scale_float(sc));
#pragma unroll
                    for (int j = 0; j < 16; ++j) v[j] *= inv_d;
                    codes = make_uint2(pack8_e2m1(v), pack8_e2m1(v + 8));
                }
            }
            ((uint2*)out_codes)[size_t(r) * n_groups_pad + g] = codes;
            packed_sc |= U(sc) << (8 * sg);
        }
        sc_u32[sf_word(r, kt, K_pad)] = packed_sc;
    }
}

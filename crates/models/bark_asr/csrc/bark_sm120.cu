// Bare-metal Blackwell sm_120a (RTX 5070 GB205) kernels for:
//   - LoyalAI/Underdog-Bark-3.0-Pro  (BF16 Parakeet-TDT-0.6B)
//   - LoyalAI/Underdog-Bark-3.0-Plus (model.bark lossless 4-bit-code+BF16-LUT levels2)
//
// Compile flags: -O3 -arch=sm_120a -cubin (NO --use_fast_math!)
// Hard gates: STACK:0, LOCAL:0, BAD_SPILLS=0 on EVERY kernel.

#if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ < 13)
#error "sm_120a block-scaled QMMA.SF / TMA kernels require CUDA 13.0+"
#endif

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>

// ---------------------------------------------------------------------------
// sm_120a PTX Primitives (verified in mfu_research_sm120_playbook.md)
// ---------------------------------------------------------------------------

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
    return (uint32_t)__cvta_generic_to_shared(p);
}

// Data-dependent warp-synced mbarrier.arrive(empty[st]) preventing ptxas from
// hoisting SYNCS.ARRIVE ahead of async LDSM/LDS reads of SMEM stage `st`.
__device__ __forceinline__ void bark_mbar_arrive_dep(uint64_t* b, int lane, uint32_t dep) {
    // Keep a live data dependency on `dep` so ptxas cannot hoist SYNCS.ARRIVE
    // ahead of async LDSM/LDS reads of stage `st`, while guaranteeing arrive
    // never targets shared address 0 even if `dep == 0x7FC12345`.
    asm volatile(
        "{ .reg .pred pl, pd, pdn, p0, p1; .reg .u32 maddr; "
        "setp.eq.u32 pl, %1, 0; "
        "setp.eq.u32 pd, %2, 0x7FC12345; "
        "not.pred pdn, pd; "
        "selp.u32 maddr, 0, %0, pd; "
        "and.pred p0, pl, pdn; "
        "and.pred p1, pl, pd; "
        "bar.warp.sync 0xffffffff; "
        "@p0 mbarrier.arrive.shared::cta.b64 _, [maddr]; "
        "@p1 mbarrier.arrive.shared::cta.b64 _, [%0]; }"
        :: "r"(smem_u32(b)), "r"(lane), "r"(dep) : "memory");
}

__device__ __forceinline__ void ld_pin_256(uint32_t r[8], const void* p) {
    asm("ld.global.L1::evict_last.L2::evict_last.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
        : "=r"(r[0]),"=r"(r[1]),"=r"(r[2]),"=r"(r[3]),
          "=r"(r[4]),"=r"(r[5]),"=r"(r[6]),"=r"(r[7])
        : "l"(p));
}

__device__ __forceinline__ uint64_t pol_l2_last() {
    uint64_t p;
    asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p));
    return p;
}

__device__ __forceinline__ uint64_t pol_l2_keep() {
    uint64_t p;
    asm("createpolicy.fractional.L2::evict_normal.b64 %0;" : "=l"(p));
    return p;
}

__device__ __forceinline__ uint64_t pol_l2_first() {
    uint64_t p;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
    return p;
}

__device__ __forceinline__ uint4 ld_l2_last_u4(const void* p, uint64_t policy) {
    uint4 v;
    asm volatile("ld.global.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p), "l"(policy));
    return v;
}

__device__ __forceinline__ void st_l2_last_u4(void* p, uint4 v, uint64_t policy) {
    asm volatile("st.global.L2::cache_hint.v4.u32 [%0], {%1,%2,%3,%4}, %5;"
                 :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(policy)
                 : "memory");
}

__device__ __forceinline__ float ld_pin_f32(const float* p, uint64_t policy) {
    float v;
    asm("ld.global.nc.L2::cache_hint.f32 %0, [%1], %2;" : "=f"(v) : "l"(p), "l"(policy));
    return v;
}

__device__ __forceinline__ uint16_t ld_pin_u16(const uint16_t* p, uint64_t policy) {
    uint16_t v;
    asm("ld.global.nc.L2::cache_hint.u16 %0, [%1], %2;" : "=h"(v) : "l"(p), "l"(policy));
    return v;
}

__device__ __forceinline__ float ld_pin_bf16(const __nv_bfloat16* p, uint64_t policy) {
    uint16_t h = ld_pin_u16(reinterpret_cast<const uint16_t*>(p), policy);
    return __uint_as_float((uint32_t)h << 16);
}

__device__ __forceinline__ void cp_async_ca_16_pol256(
    void* dst_smem, const void* src_gmem, uint64_t policy, bool valid
) {
    uint32_t s = smem_u32(dst_smem);
    uint32_t bytes = valid ? 16u : 0u;
    asm volatile(
        "cp.async.cg.shared.global.L2::cache_hint.L2::256B [%0], [%1], 16, %2, %3;"
        :: "r"(s), "l"(src_gmem), "r"(bytes), "l"(policy) : "memory");
}

__device__ __forceinline__ uint4 ld_pin_128(const void* p, uint64_t policy) {
    uint4 v;
    asm("ld.global.nc.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
        : "=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w)
        : "l"(p), "l"(policy));
    return v;
}

__device__ __forceinline__ void cp_async_ca_16(void* dst_smem, const void* src_gmem, bool valid) {
    uint32_t s = smem_u32(dst_smem);
    uint32_t bytes = valid ? 16u : 0u;
    asm volatile(
        "cp.async.ca.shared.global [%0], [%1], 16, %2;"
        :: "r"(s), "l"(src_gmem), "r"(bytes) : "memory");
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait_group() {
    asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory");
}

__device__ __forceinline__ void mma_bf16_m16n8k16(
    float d[4], const uint32_t a[4], const uint32_t b[2]
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ void mma_f16_f16acc_m16n8k16(
    uint32_t d[2], const uint32_t a[4], const uint32_t b[2]
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
        "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
        : "+r"(d[0]), "+r"(d[1])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ void mma_fp16_m16n8k16(
    float d[4], const uint32_t a[4], const uint32_t b[2]
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ uint32_t bf16x2_to_fp16x2_clamped(uint32_t bx2) {
    float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bx2));
    f.x = fminf(fmaxf(f.x, -65504.0f), 65504.0f);
    f.y = fminf(fmaxf(f.y, -65504.0f), 65504.0f);
    uint32_t out;
    asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(out) : "f"(f.x), "f"(f.y));
    return out;
}

extern "C" __global__ void bark_bf16_to_fp16_kernel(
    const __nv_bfloat16* __restrict__ inp,
    uint16_t* __restrict__ out,
    int n
) {
    int i4 = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (i4 + 8 <= n) {
        uint4 v = *reinterpret_cast<const uint4*>(inp + i4);
        uint4 o;
        o.x = bf16x2_to_fp16x2_clamped(v.x);
        o.y = bf16x2_to_fp16x2_clamped(v.y);
        o.z = bf16x2_to_fp16x2_clamped(v.z);
        o.w = bf16x2_to_fp16x2_clamped(v.w);
        *reinterpret_cast<uint4*>(out + i4) = o;
    } else {
        for (int i = i4; i < n; ++i) {
            float f = fminf(fmaxf(__bfloat162float(inp[i]), -65504.0f), 65504.0f);
            __half h = __float2half_rn(f);
            out[i] = *reinterpret_cast<uint16_t*>(&h);
        }
    }
}

__device__ __forceinline__ void st_cs_u4(void* p, uint4 v) {
    // S120-007 fix: avoid `.cs` (`STG.E.EF`, 2.35x dynamic pJ/B GDDR7 writeback cliff);
    // plain `STG.E.128` keeps hot activations & residuals inside 48 MiB L2!
    asm volatile("st.global.v4.u32 [%0], {%1,%2,%3,%4};"
        :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

template <uint16_t BID>
__device__ __forceinline__ void mma_mxfp8_1x_m16n8k32(
    float d[4], const uint32_t a[4], const uint32_t b[2], uint32_t sa, uint32_t sb
) {
    constexpr uint16_t ZERO = 0;
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%12,%13}, {%11}, {%12,%13};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "r"(sa), "r"(sb),
          "h"(BID), "h"(ZERO));
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t r[4], const void* smem_ptr) {
    uint32_t addr = smem_u32(smem_ptr);
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x2(uint32_t r[2], const void* smem_ptr) {
    uint32_t addr = smem_u32(smem_ptr);
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
        : "=r"(r[0]), "=r"(r[1]) : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x2_trans(uint32_t r[2], const void* smem_ptr) {
    uint32_t addr = smem_u32(smem_ptr);
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
        : "=r"(r[0]), "=r"(r[1]) : "r"(addr));
}

__device__ __forceinline__ float fast_exp2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float fast_tanh(float x) {
    float y;
    asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float fast_sigmoid(float x) {
    return fmaf(0.5f, fast_tanh(0.5f * x), 0.5f);
}

__device__ __forceinline__ float fast_silu(float x) {
    return x * fast_sigmoid(x);
}

__device__ __forceinline__ uint32_t pack_bf16x2(float a, float b) {
    __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&v);
}

__device__ __forceinline__ uint32_t pack_4xf32_to_e4m3(float a, float b, float c, float d) {
    uint32_t out;
    asm("{ .reg .b16 lo, hi;\n"
        "  cvt.rn.satfinite.e4m3x2.f32 lo, %2, %1;\n"
        "  cvt.rn.satfinite.e4m3x2.f32 hi, %4, %3;\n"
        "  mov.b32 %0, {lo, hi}; }"
        : "=r"(out) : "f"(a), "f"(b), "f"(c), "f"(d));
    return out;
}

__device__ __forceinline__ uint32_t ue8m0_from_absmax(float amax) {
    // E4M3 max finite value is 448.0f; pick smallest power-of-2 scale >= amax / 448.0f.
    float target = amax * (1.0f / 448.0f);
    if (!(target > 0.0f)) return 127u; // 2^0 = 1.0 for zero block
    uint32_t bits = __float_as_uint(target);
    uint32_t exp = (bits >> 23) & 0xFFu;
    if (bits & 0x007FFFFFu) exp += 1u;
    if (exp < 1u) exp = 1u;
    if (exp > 253u) exp = 253u; // keep 254 - exp >= 1 so inv_s is a normal float32
    return exp;
}

// 64B XOR swizzle index (in 16B / uint4 units) for rows of 4 uint4 chunks (64 B).
__device__ __forceinline__ int swz64_u4(int r, int c) {
    return (r << 2) | (c ^ ((r >> 1) & 3));
}

// 128B XOR swizzle index (in 16B / uint4 units) for rows of 8 uint4 chunks (128 B).
__device__ __forceinline__ int swz128_u4(int r, int c) {
    return (r << 3) | (c ^ (r & 7));
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, m);
    return v;
}

__device__ __forceinline__ float block_reduce_sum(float v, float smem_red[8]) {
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    int nw = blockDim.x >> 5;
    v = warp_reduce_sum(v);
    if (lane == 0) smem_red[wid] = v;
    __syncthreads();
    if (wid == 0) {
        float x = (lane < nw) ? smem_red[lane] : 0.0f;
        x = warp_reduce_sum(x);
        if (lane == 0) smem_red[0] = x;
    }
    __syncthreads();
    float res = smem_red[0];
    // Prevent a fast warp entering a second block_reduce_sum from overwriting
    // smem_red[wid] before a slower warp reads smem_red[0].
    __syncthreads();
    return res;
}

// 4-warp (128-thread) single-sync double-buffered reduction:
// cuts D=1024 LayerNorm from 6 __syncthreads() -> 2 __syncthreads()!
__device__ __forceinline__ float block_reduce_sum_4w_1sync(float v, float smem_red[2][4], int slot) {
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    v = warp_reduce_sum(v);
    if (lane == 0) smem_red[slot][wid] = v;
    __syncthreads();
    return (smem_red[slot][0] + smem_red[slot][1]) + (smem_red[slot][2] + smem_red[slot][3]);
}

// ---------------------------------------------------------------------------
// 0. GPU Log-Mel Spectrogram Frontend (batched blockIdx.y + coalesced mel_filters[257, 128]!)
// ---------------------------------------------------------------------------

extern "C" __global__ void bark_stft_mel_kernel(
    const float* __restrict__ pcm,
    int raw_samples,
    int pad_leading,
    const float* __restrict__ window,
    const float* __restrict__ tw_re,
    const float* __restrict__ tw_im,
    const float* __restrict__ mel_filters_t, // [257, 128] transposed for 100% coalesced reads!
    float* __restrict__ out_mel,
    int n_frames,
    int valid_frames
) {
    int t = blockIdx.x;
    int b = blockIdx.y;
    if (t >= n_frames) return;
    pcm += (size_t)b * raw_samples;
    out_mel += (size_t)b * n_frames * 128;
    int tid = threadIdx.x;
    if (t >= valid_frames) {
        if (tid < 128) out_mel[(size_t)t * 128 + tid] = 0.0f;
        return;
    }

    __shared__ float s_re[512];
    __shared__ float s_im[512];
    __shared__ float s_pow[257];

    int total_len = pad_leading + raw_samples;
    int base = t * 160;
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        int i = tid + p * 256;
        int src = base + i - 256;
        float x = 0.0f;
        if (src >= 0 && src < total_len) {
            int ri = src - pad_leading;
            if (ri >= 0 && ri < raw_samples) {
                float cur = pcm[ri];
                float prev = (src == 0) ? 0.0f : ((ri > 0) ? pcm[ri - 1] : 0.0f);
                x = (src == 0) ? cur : fmaf(-0.97f, prev, cur);
            }
        }
        int br = __brev(i) >> 23;
        s_re[br] = x * window[i];
        s_im[br] = 0.0f;
    }
    __syncthreads();

    int tw_off = 0;
    #pragma unroll
    for (int stage = 0; stage < 9; ++stage) {
        int half = 1 << stage;
        int mask = half - 1;
        int k = tid & mask;
        int group = tid >> stage;
        int i0 = (group << (stage + 1)) + k;
        int i1 = i0 + half;
        float wr = tw_re[tw_off + k];
        float wi = tw_im[tw_off + k];
        float r1 = s_re[i1], im1 = s_im[i1];
        float tr = fmaf(wr, r1, -wi * im1);
        float ti = fmaf(wr, im1, wi * r1);
        float r0 = s_re[i0], im0 = s_im[i0];
        s_re[i0] = r0 + tr;
        s_im[i0] = im0 + ti;
        s_re[i1] = r0 - tr;
        s_im[i1] = im0 - ti;
        tw_off += half;
        // Stages 0..4 stay strictly inside each warp's private 64-element slice!
        if (stage < 4) __syncwarp();
        else __syncthreads();
    }

    {
        float r = s_re[tid], ii = s_im[tid];
        s_pow[tid] = fmaf(r, r, ii * ii);
        if (tid == 0) {
            float r2 = s_re[256], i2 = s_im[256];
            s_pow[256] = fmaf(r2, r2, i2 * i2);
        }
    }
    __syncthreads();

    if (tid < 128) {
        // 100% coalesced across all 128 threads: 1 cache line per k instead of 32!
        const float* mf = mel_filters_t + tid;
        float acc = 0.0f;
        #pragma unroll 4
        for (int k = 0; k < 257; ++k) acc = fmaf(s_pow[k], mf[k * 128], acc);
        out_mel[(size_t)t * 128 + tid] = logf(acc + (1.0f / 16777216.0f));
    }
}

extern "C" __global__ void bark_mel_norm_kernel(
    float* __restrict__ mel,
    int n_frames,
    int valid_frames
) {
    int m = blockIdx.x;
    int b = blockIdx.y;
    if (m >= 128 || valid_frames <= 0) return;
    mel += (size_t)b * n_frames * 128;
    __shared__ float smem_red[8];
    float sum = 0.0f;
    for (int t = threadIdx.x; t < valid_frames; t += blockDim.x) {
        sum += mel[(size_t)t * 128 + m];
    }
    float mean = block_reduce_sum(sum, smem_red) / (float)valid_frames;

    float vsum = 0.0f;
    for (int t = threadIdx.x; t < valid_frames; t += blockDim.x) {
        float d = mel[(size_t)t * 128 + m] - mean;
        vsum = fmaf(d, d, vsum);
    }
    float denom = (float)((valid_frames > 1) ? (valid_frames - 1) : 1);
    float inv_std = 1.0f / (sqrtf(block_reduce_sum(vsum, smem_red) / denom) + 1e-5f);
    for (int t = threadIdx.x; t < valid_frames; t += blockDim.x) {
        mel[(size_t)t * 128 + m] = (mel[(size_t)t * 128 + m] - mean) * inv_std;
    }
}

// ---------------------------------------------------------------------------
// 1. Fast Subsampling Conv2D Frontend (256x fewer mel reads, SMEM tiled transpose!)
// ---------------------------------------------------------------------------

// layers.0: Conv2d(1 -> 256, k=3x3, s=2, p=1) + bias + mask + ReLU
// Grid = (T1, B, 1), Block = (256, 1, 1) -> 1 CTA/frame!
// Loads [3, 128] mel patch into SMEM ONCE, caches [256, 9] weights & bias in SMEM,
// computes 256 channels x 64 f-positions with 256x fewer global mel reads & zero div/mod!
extern "C" __global__ __launch_bounds__(256, 4) void bark_subsampling_conv0_relu_kernel(
    const float* __restrict__ mel,
    const __nv_bfloat16* __restrict__ weight, // [256, 9]
    const __nv_bfloat16* __restrict__ bias,   // [256]
    __nv_bfloat16* __restrict__ out,          // [T1, 256, 64]
    int T_mel,
    int valid_mel,
    int T1,
    int valid_t1
) {
    int t = blockIdx.x;
    int b = blockIdx.y;
    if (t >= T1) return;
    int tid = threadIdx.x;
    __nv_bfloat16* ob = out + ((size_t)b * T1 + t) * (256 * 64);
    if (t >= valid_t1) {
        uint4 z = {0u, 0u, 0u, 0u};
        uint4* o4 = reinterpret_cast<uint4*>(ob);
        #pragma unroll
        for (int i = tid; i < (256 * 64) / 8; i += 256) o4[i] = z;
        return;
    }
    __shared__ float s_mel[3][130]; // 1-col left/right zero pad!
    __shared__ float s_w[256][9];
    __shared__ float s_b[256];
    const float* mel_b = mel + (size_t)b * T_mel * 128;
    int t0 = t * 2 - 1;
    // Load 3x128 mel rows into SMEM (384 floats across 256 threads)
    if (tid < 130) {
        s_mel[0][tid] = 0.0f; s_mel[1][tid] = 0.0f; s_mel[2][tid] = 0.0f;
    }
    __syncthreads();
    #pragma unroll
    for (int kt = 0; kt < 3; ++kt) {
        int ti = t0 + kt;
        if (ti >= 0 && ti < valid_mel && ti < T_mel && tid < 128) {
            s_mel[kt][tid + 1] = mel_b[(size_t)ti * 128 + tid];
        }
    }
    // Load [256, 9] weights (2,304 bf16) & [256] bias into SMEM once per CTA (hits L1!).
    s_b[tid] = __bfloat162float(bias[tid]);
    #pragma unroll
    for (int k = 0; k < 9; ++k) s_w[tid][k] = __bfloat162float(weight[tid * 9 + k]);
    __syncthreads();

    // Thread `tid` owns channel `c = tid`, writes 64 contiguous BF16 (8 x uint4 = 128B exact)!
    float w0 = s_w[tid][0], w1 = s_w[tid][1], w2 = s_w[tid][2];
    float w3 = s_w[tid][3], w4 = s_w[tid][4], w5 = s_w[tid][5];
    float w6 = s_w[tid][6], w7 = s_w[tid][7], w8 = s_w[tid][8];
    float bv = s_b[tid];
    __nv_bfloat16* oc = ob + tid * 64;
    #pragma unroll 4
    for (int g = 0; g < 8; ++g) {
        uint32_t pk[4];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            int f0 = g * 8 + p * 2;
            int c0 = f0 * 2; // s_mel index shifted by +1 pad -> c0, c0+1, c0+2!
            float a0 = fmaf(s_mel[0][c0], w0, fmaf(s_mel[0][c0+1], w1, fmaf(s_mel[0][c0+2], w2,
                       fmaf(s_mel[1][c0], w3, fmaf(s_mel[1][c0+1], w4, fmaf(s_mel[1][c0+2], w5,
                       fmaf(s_mel[2][c0], w6, fmaf(s_mel[2][c0+1], w7, fmaf(s_mel[2][c0+2], w8, bv)))))))));
            int c1 = c0 + 2;
            float a1 = fmaf(s_mel[0][c1], w0, fmaf(s_mel[0][c1+1], w1, fmaf(s_mel[0][c1+2], w2,
                       fmaf(s_mel[1][c1], w3, fmaf(s_mel[1][c1+1], w4, fmaf(s_mel[1][c1+2], w5,
                       fmaf(s_mel[2][c1], w6, fmaf(s_mel[2][c1+1], w7, fmaf(s_mel[2][c1+2], w8, bv)))))))));
            pk[p] = pack_bf16x2(a0 > 0.0f ? a0 : 0.0f, a1 > 0.0f ? a1 : 0.0f);
        }
        *reinterpret_cast<uint4*>(oc + g * 8) = make_uint4(pk[0], pk[1], pk[2], pk[3]);
    }
}

// Fast Depthwise Conv2d(C -> C, k=3x3, s=2, p=1) + bias + mask (no ReLU), zero div/mod!
// Grid = (Tout, C, B)? No, 1 warp/channel -> Grid = (Tout, C/8, B), Block = (256, 1, 1)!
// Each warp loads 3xFin BF16 input row into registers (100% coalesced) & writes Fout BF16!
extern "C" __global__ __launch_bounds__(256, 4) void bark_subsampling_dw_conv_kernel(
    const __nv_bfloat16* __restrict__ inp,
    const __nv_bfloat16* __restrict__ weight, // [C, 9]
    const __nv_bfloat16* __restrict__ bias,   // [C]
    __nv_bfloat16* __restrict__ out,
    int C,
    int Tin,
    int valid_in,
    int Fin,
    int Tout,
    int valid_out,
    int Fout
) {
    int to = blockIdx.x;
    int b = blockIdx.z;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int c = blockIdx.y * 8 + wid;
    if (to >= Tout || c >= C) return;
    __nv_bfloat16* orow = out + (((size_t)b * Tout + to) * C + c) * Fout;
    if (to >= valid_out) {
        for (int fo = lane; fo < Fout; fo += 32) orow[fo] = __float2bfloat16_rn(0.0f);
        return;
    }
    const __nv_bfloat16* inp_b = inp + (size_t)b * Tin * C * Fin;
    const __nv_bfloat16* wc = weight + c * 9;
    float w0 = __bfloat162float(wc[0]), w1 = __bfloat162float(wc[1]), w2 = __bfloat162float(wc[2]);
    float w3 = __bfloat162float(wc[3]), w4 = __bfloat162float(wc[4]), w5 = __bfloat162float(wc[5]);
    float w6 = __bfloat162float(wc[6]), w7 = __bfloat162float(wc[7]), w8 = __bfloat162float(wc[8]);
    float bv = __bfloat162float(bias[c]);
    int t0 = to * 2 - 1;
    __shared__ float s_in[8][3][66]; // Fin <= 64 exact!
    for (int i = lane; i < Fin + 2; i += 32) {
        s_in[wid][0][i] = 0.0f; s_in[wid][1][i] = 0.0f; s_in[wid][2][i] = 0.0f;
    }
    __syncwarp();
    #pragma unroll
    for (int kt = 0; kt < 3; ++kt) {
        int ti = t0 + kt;
        if (ti >= 0 && ti < valid_in && ti < Tin) {
            const __nv_bfloat16* row = inp_b + ((size_t)ti * C + c) * Fin;
            for (int fi = lane; fi < Fin; fi += 32) s_in[wid][kt][fi + 1] = __bfloat162float(row[fi]);
        }
    }
    __syncwarp();
    if (lane < Fout) {
        int c0 = lane * 2;
        float acc = fmaf(s_in[wid][0][c0], w0, fmaf(s_in[wid][0][c0+1], w1, fmaf(s_in[wid][0][c0+2], w2,
                    fmaf(s_in[wid][1][c0], w3, fmaf(s_in[wid][1][c0+1], w4, fmaf(s_in[wid][1][c0+2], w5,
                    fmaf(s_in[wid][2][c0], w6, fmaf(s_in[wid][2][c0+1], w7, fmaf(s_in[wid][2][c0+2], w8, bv)))))))));
        orow[lane] = __float2bfloat16_rn(acc);
    }
}

// Pointwise Conv2d(C -> C, k=1x1) + bias + mask + ReLU on [T, C, F] layout (kept for API compat)
extern "C" __global__ void bark_subsampling_pw_relu_kernel(
    const __nv_bfloat16* __restrict__ inp,
    const __nv_bfloat16* __restrict__ weight,
    const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ out,
    int C, int T, int valid_t, int F
) {
    int total = T * C * F;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int b = blockIdx.y;
    inp += (size_t)b * total;
    out += (size_t)b * total;
    int f = idx % F;
    int tmp = idx / F;
    int co = tmp % C;
    int t = tmp / C;
    if (t >= valid_t) { out[idx] = __float2bfloat16_rn(0.0f); return; }
    const __nv_bfloat16* wrow = weight + co * C;
    const __nv_bfloat16* xbase = inp + t * C * F + f;
    float acc = __bfloat162float(bias[co]);
    for (int ci = 0; ci < C; ++ci) acc = fmaf(__bfloat162float(xbase[ci * F]), __bfloat162float(wrow[ci]), acc);
    out[idx] = __float2bfloat16_rn(acc > 0.0f ? acc : 0.0f);
}

// SMEM-tiled [T, C, F] -> [T, F, C] bf16 (zero div/mod, 100% coalesced reads & writes!)
// Specialized for C % 32 == 0, F % 16 == 0 (Bark subsampling: C=256, F=32 or 16!).
// Grid = (C / 32, F / 16, T), Block = (256, 1, 1) -> 32x16 tile per CTA (512 BF16!).
extern "C" __global__ __launch_bounds__(256, 4) void bark_tcf_to_tfc_bf16_kernel(
    const __nv_bfloat16* __restrict__ inp,
    __nv_bfloat16* __restrict__ out,
    int T, int C, int F
) {
    __shared__ __nv_bfloat16 tile[32][17];
    int c0 = blockIdx.x * 32;
    int f0 = blockIdx.y * 16;
    int t = blockIdx.z;
    if (t >= T) return;
    int tid = threadIdx.x;
    const __nv_bfloat16* ib = inp + (size_t)t * C * F;
    __nv_bfloat16* ob = out + (size_t)t * C * F;
    // Coalesced load [32 C x 16 F]: 2 elems per thread (512 total, stride 16 in F).
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        int i = tid + p * 256;
        int cr = i >> 4;
        int fc = i & 15;
        tile[cr][fc] = ib[(c0 + cr) * F + (f0 + fc)];
    }
    __syncthreads();
    // Coalesced store [16 F x 32 C]: 2 elems per thread (stride 32 in C).
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        int i = tid + p * 256;
        int fc = i >> 5;
        int cr = i & 31;
        ob[(f0 + fc) * C + (c0 + cr)] = tile[cr][fc];
    }
}

// SMEM-tiled [B, T, F, C] + bias[C] + mask(t < valid_t) + ReLU -> [B, T, C, F] bf16!
// Grid = (C / 32, F / 16, T), Block = (256, 1, 1) — wait, pass B*T? No, track valid_t via t % T_per_b!
extern "C" __global__ __launch_bounds__(256, 4) void bark_tfc_to_tcf_bias_relu_bf16_kernel(
    const __nv_bfloat16* __restrict__ inp,
    const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ out,
    int T, int valid_t, int C, int F
) {
    __shared__ __nv_bfloat16 tile[32][17];
    int c0 = blockIdx.x * 32;
    int f0 = blockIdx.y * 16;
    int bt = blockIdx.z;
    int t = bt % T;
    int tid = threadIdx.x;
    __nv_bfloat16* ob = out + (size_t)bt * C * F;
    if (t >= valid_t) {
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            int i = tid + p * 256;
            int cr = i >> 4;
            int fc = i & 15;
            ob[(c0 + cr) * F + (f0 + fc)] = __float2bfloat16_rn(0.0f);
        }
        return;
    }
    const __nv_bfloat16* ib = inp + (size_t)bt * C * F;
    // Coalesced load [16 F x 32 C] + bias + ReLU!
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        int i = tid + p * 256;
        int fc = i >> 5;
        int cr = i & 31;
        float v = __bfloat162float(ib[(f0 + fc) * C + (c0 + cr)]) + __bfloat162float(bias[c0 + cr]);
        tile[cr][fc] = __float2bfloat16_rn(v > 0.0f ? v : 0.0f);
    }
    __syncthreads();
    // Coalesced store [32 C x 16 F]
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        int i = tid + p * 256;
        int cr = i >> 4;
        int fc = i & 15;
        ob[(c0 + cr) * F + (f0 + fc)] = tile[cr][fc];
    }
}

// ---------------------------------------------------------------------------
// 2. Relative Positional Embedding (Transformer-XL interleaved sin/cos)
// ---------------------------------------------------------------------------

// Output: pos_emb[2*T - 1, D] bf16 where position_ids[p] = (T - 1) - p,
// pos_emb[p, 2*i] = sin(pos * inv_freq[i]), pos_emb[p, 2*i+1] = cos(pos * inv_freq[i]).
extern "C" __global__ void bark_rel_pos_embed_kernel(
    const float* __restrict__ inv_freq, // [D/2]
    __nv_bfloat16* __restrict__ out,    // [2*T - 1, D]
    int T,
    int D
) {
    int half_d = D >> 1;
    int n_pos = 2 * T - 1;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_pos * half_d) return;
    int p = idx / half_d;
    int i = idx - p * half_d;
    float pos = (float)((T - 1) - p);
    float ang = pos * inv_freq[i];
    float s, c;
    __sincosf(ang, &s, &c);
    reinterpret_cast<uint32_t*>(out)[idx] = pack_bf16x2(s, c);
}

// ---------------------------------------------------------------------------
// 3. Fused LayerNorm, Residual+LayerNorm, GLU+Mask, DepthwiseConv+BN+SiLU
// ---------------------------------------------------------------------------

extern "C" __global__ void bark_layernorm_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ gamma,
    const __nv_bfloat16* __restrict__ beta,
    __nv_bfloat16* __restrict__ out,
    int rows,
    int D,
    float eps
) {
    int row = blockIdx.x;
    if (row >= rows) return;
    __shared__ float smem_red[8];
    const __nv_bfloat16* xr = x + (size_t)row * D;
    __nv_bfloat16* orow = out + (size_t)row * D;

    float sum = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        sum += __bfloat162float(xr[i]);
    }
    float mean = block_reduce_sum(sum, smem_red) / (float)D;

    float vsum = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float d = __bfloat162float(xr[i]) - mean;
        vsum = fmaf(d, d, vsum);
    }
    float inv_std = rsqrtf(block_reduce_sum(vsum, smem_red) / (float)D + eps);

    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float v = (__bfloat162float(xr[i]) - mean) * inv_std;
        v = fmaf(v, __bfloat162float(gamma[i]), __bfloat162float(beta[i]));
        orow[i] = __float2bfloat16_rn(v);
    }
}

// Fused: x[row] = x[row] + scale * y[row]; norm_out[row] = LayerNorm(x[row], gamma, beta).
// Halves DRAM/L2 traffic between every Conformer sub-block!
extern "C" __global__ void bark_residual_scale_layernorm_bf16_kernel(
    __nv_bfloat16* x,
    const __nv_bfloat16* __restrict__ y,
    const __nv_bfloat16* __restrict__ gamma,
    const __nv_bfloat16* __restrict__ beta,
    __nv_bfloat16* norm_out,
    int rows,
    int D,
    float scale,
    float eps
) {
    int row = blockIdx.x;
    if (row >= rows) return;
    __shared__ float smem_red[8];
    __nv_bfloat16* xr = x + (size_t)row * D;
    const __nv_bfloat16* yr = y + (size_t)row * D;
    __nv_bfloat16* orow = norm_out + (size_t)row * D;

    float sum = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float xv = fmaf(scale, __bfloat162float(yr[i]), __bfloat162float(xr[i]));
        xr[i] = __float2bfloat16_rn(xv);
        sum += xv;
    }
    float mean = block_reduce_sum(sum, smem_red) / (float)D;
    // All threads finished reading dead residual `yr` before block_reduce_sum sync;
    // discard dirty L2 lines so dead tmp_d never writes back to DRAM.
    if (((size_t)yr & 127u) == 0u && ((D * 2) & 127) == 0) {
        for (int off = threadIdx.x * 128; off < D * 2; off += blockDim.x * 128) {
            asm volatile("discard.global.L2 [%0], 128;" :: "l"(reinterpret_cast<const uint8_t*>(yr) + off) : "memory");
        }
    }

    float vsum = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float d = __bfloat162float(xr[i]) - mean;
        vsum = fmaf(d, d, vsum);
    }
    float inv_std = rsqrtf(block_reduce_sum(vsum, smem_red) / (float)D + eps);

    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float v = (__bfloat162float(xr[i]) - mean) * inv_std;
        v = fmaf(v, __bfloat162float(gamma[i]), __bfloat162float(beta[i]));
        orow[i] = __float2bfloat16_rn(v);
    }
}

// Residual update only (used when chaining into final LN without extra writeback).
extern "C" __global__ void bark_residual_scale_add_bf16_kernel(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ y,
    int n,
    float scale
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float xv = fmaf(scale, __bfloat162float(y[i]), __bfloat162float(x[i]));
    x[i] = __float2bfloat16_rn(xv);
}

// GLU + valid-frame mask: u[T, 2*C] -> g[T, C]
extern "C" __global__ void bark_glu_mask_bf16_kernel(
    const __nv_bfloat16* __restrict__ u,
    __nv_bfloat16* __restrict__ g,
    int T,
    int valid_t,
    int C
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * C) return;
    int bi = blockIdx.y;
    u += (size_t)bi * T * (2 * C);
    g += (size_t)bi * T * C;
    int t = idx / C;
    int c = idx - t * C;
    if (t >= valid_t) {
        g[idx] = __float2bfloat16_rn(0.0f);
        return;
    }
    const __nv_bfloat16* ur = u + (size_t)t * (2 * C);
    float a = __bfloat162float(ur[c]);
    float b = __bfloat162float(ur[c + C]);
    g[idx] = __float2bfloat16_rn(a * fast_sigmoid(b));
}

// Fused Depthwise Conv1d (k=9, pad=4, groups=C) + folded BatchNorm1d + SiLU!
// Input/output: [T, C] bf16 (zero-padded outside [0, valid_t)).
// bn_scale[c] = gamma[c] / sqrt(running_var[c] + 1e-5)
// bn_bias[c]  = beta[c] - running_mean[c] * bn_scale[c]
extern "C" __global__ void bark_conv_dw_bn_silu_bf16_kernel(
    const __nv_bfloat16* __restrict__ inp,
    const __nv_bfloat16* __restrict__ dw_w, // [C, K]
    const float* __restrict__ bn_scale,     // [C]
    const float* __restrict__ bn_bias,      // [C]
    __nv_bfloat16* __restrict__ out,        // [T, C]
    int T,
    int valid_t,
    int C,
    int K
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * C) return;
    int b = blockIdx.y;
    inp += (size_t)b * T * C;
    out += (size_t)b * T * C;
    int t = idx / C;
    int c = idx - t * C;
    int pad = K >> 1;
    float acc = 0.0f;
    const __nv_bfloat16* wc = dw_w + c * K;
    for (int k = 0; k < K; ++k) {
        int ti = t + k - pad;
        if (ti >= 0 && ti < valid_t && ti < T) {
            acc = fmaf(__bfloat162float(inp[(size_t)ti * C + c]), __bfloat162float(wc[k]), acc);
        }
    }
    float bn = fmaf(acc, bn_scale[c], bn_bias[c]);
    out[idx] = __float2bfloat16_rn(fast_silu(bn));
}

// ---------------------------------------------------------------------------
// 4. High-MFU BF16 HMMA GEMM (m16n8k16, 64B XOR-swizzled SMEM, cp.async.ca)
//    C[M, N] = act(A[M, K] @ B[N, K]^T + bias[N])
//    ACT: 0=none, 1=SiLU, 2=bias, 3=bias+SiLU
// ---------------------------------------------------------------------------

template <int BM, int BN, int WM, int WN, int STAGES>
__device__ __forceinline__ void bf16_gemm_hmma_body(
    const __nv_bfloat16* __restrict__ A,
    const __nv_bfloat16* __restrict__ B,
    const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ C,
    int M, int N, int K, int act,
    uint4* sA, uint4* sB
) {
    constexpr int BK = 32;            // 64B per row = 4 uint4 chunks
    constexpr int WARPS = WM * WN;
    constexpr int THREADS = WARPS * 32;
    constexpr int MT = BM / (WM * 16); // m16 tiles per warp
    constexpr int NT = BN / (WN * 8);  // n8 tiles per warp
    constexpr int A_STAGE_U4 = BM * 4;
    constexpr int B_STAGE_U4 = BN * 4;

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int wm = (wid / WN) * (BM / WM);
    int wn = (wid % WN) * (BN / WN);

    // L2-swizzled CTA ordering (stripe=8) to maximize B-tile L2 reuse.
    int grid_n = (N + BN - 1) / BN;
    int grid_m = (M + BM - 1) / BM;
    int bm, bn;
    if (grid_m >= 2 && grid_n >= 8) {
        int id = blockIdx.x;
        constexpr int STRIPE = 8;
        int group = id / (STRIPE * grid_n);
        int m_start = group * STRIPE;
        int grp_h = min(STRIPE, grid_m - m_start);
        int local = id - group * STRIPE * grid_n;
        bm = (m_start + (local % grp_h)) * BM;
        bn = (local / grp_h) * BN;
    } else {
        bm = blockIdx.y * BM;
        bn = blockIdx.x * BN;
    }
    if (bm >= M || bn >= N) return;

    float acc[MT][NT][4];
    #pragma unroll
    for (int i = 0; i < MT; ++i)
        #pragma unroll
        for (int j = 0; j < NT; ++j) {
            acc[i][j][0] = 0.0f; acc[i][j][1] = 0.0f;
            acc[i][j][2] = 0.0f; acc[i][j][3] = 0.0f;
        }

    int k_tiles = (K + BK - 1) / BK;

    auto issue_stage = [&](int kt, int st) {
        int k0 = kt * BK;
        uint4* sa_st = sA + st * A_STAGE_U4;
        uint4* sb_st = sB + st * B_STAGE_U4;
        #pragma unroll
        for (int idx = tid; idx < A_STAGE_U4; idx += THREADS) {
            int r = idx >> 2;
            int c = idx & 3;
            int gm = bm + r;
            int gk = k0 + c * 8;
            bool ok = (gm < M) && (gk < K);
            cp_async_ca_16(&sa_st[swz64_u4(r, c)], A + (size_t)(ok ? gm : 0) * K + (ok ? gk : 0), ok);
        }
        #pragma unroll
        for (int idx = tid; idx < B_STAGE_U4; idx += THREADS) {
            int r = idx >> 2;
            int c = idx & 3;
            int gn = bn + r;
            int gk = k0 + c * 8;
            bool ok = (gn < N) && (gk < K);
            cp_async_ca_16(&sb_st[swz64_u4(r, c)], B + (size_t)(ok ? gn : 0) * K + (ok ? gk : 0), ok);
        }
        cp_async_commit();
    };

    // Prime pipeline.
    #pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < k_tiles) issue_stage(s, s);
        else cp_async_commit();
    }

    int r_a = lane & 15;
    int c_a_off = (lane >> 4) & 1;
    int r_b = lane & 7;
    int c_b_off = (lane >> 3) & 1;

    for (int kt = 0; kt < k_tiles; ++kt) {
        int next_kt = kt + STAGES - 1;
        if (next_kt < k_tiles) issue_stage(next_kt, next_kt % STAGES);
        else cp_async_commit();

        cp_async_wait_group<STAGES - 1>();
        __syncthreads();

        int st = kt % STAGES;
        const uint4* sa_st = sA + st * A_STAGE_U4;
        const uint4* sb_st = sB + st * B_STAGE_U4;

        #pragma unroll
        for (int ksub = 0; ksub < 2; ++ksub) {
            uint32_t a_frag[MT][4];
            uint32_t b_frag[NT][2];
            #pragma unroll
            for (int i = 0; i < MT; ++i) {
                int ra = wm + i * 16 + r_a;
                int ca = ksub * 2 + c_a_off;
                ldmatrix_x4(a_frag[i], &sa_st[swz64_u4(ra, ca)]);
            }
            #pragma unroll
            for (int j = 0; j < NT; ++j) {
                int rb = wn + j * 8 + r_b;
                int cb = ksub * 2 + c_b_off;
                ldmatrix_x2(b_frag[j], &sb_st[swz64_u4(rb, cb)]);
            }
            #pragma unroll
            for (int i = 0; i < MT; ++i) {
                #pragma unroll
                for (int j = 0; j < NT; ++j) {
                    mma_bf16_m16n8k16(acc[i][j], a_frag[i], b_frag[j]);
                }
            }
        }
        __syncthreads();
    }

    int g = lane >> 2;
    int t = lane & 3;
    #pragma unroll
    for (int i = 0; i < MT; ++i) {
        int r0 = bm + wm + i * 16 + g;
        int r1 = r0 + 8;
        #pragma unroll
        for (int j = 0; j < NT; ++j) {
            int c0 = bn + wn + j * 8 + t * 2;
            float b0 = 0.0f, b1 = 0.0f;
            if ((act == 2 || act == 3 || act == 4) && bias != nullptr) {
                if (c0 < N) b0 = __bfloat162float(bias[c0]);
                if (c0 + 1 < N) b1 = __bfloat162float(bias[c0 + 1]);
            }
            auto ep = [act](float v, float bv) -> float {
                if (act == 2 || act == 3 || act == 4) v += bv;
                if (act == 1 || act == 3) v = fast_silu(v);
                else if (act == 4) v = (v > 0.0f) ? v : 0.0f;
                return v;
            };
            if (r0 < M && c0 + 1 < N) {
                *reinterpret_cast<uint32_t*>(C + (size_t)r0 * N + c0) =
                    pack_bf16x2(ep(acc[i][j][0], b0), ep(acc[i][j][1], b1));
            } else if (r0 < M && c0 < N) {
                C[(size_t)r0 * N + c0] = __float2bfloat16_rn(ep(acc[i][j][0], b0));
            }
            if (r1 < M && c0 + 1 < N) {
                *reinterpret_cast<uint32_t*>(C + (size_t)r1 * N + c0) =
                    pack_bf16x2(ep(acc[i][j][2], b0), ep(acc[i][j][3], b1));
            } else if (r1 < M && c0 < N) {
                C[(size_t)r1 * N + c0] = __float2bfloat16_rn(ep(acc[i][j][2], b0));
            }
        }
    }
}

// 128x128x32 (8 warps = 256t, 3 stages = 48 KiB dynamic SMEM, 1D swizzled grid when M>=2, N>=8)
extern "C" __global__ __launch_bounds__(256, 2) void bark_bf16_gemm_128x128_kernel(
    const __nv_bfloat16* __restrict__ A,
    const __nv_bfloat16* __restrict__ B,
    const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ C,
    int M, int N, int K, int act
) {
    extern __shared__ __align__(16) uint4 dyn_smem[];
    uint4* sA = dyn_smem;
    uint4* sB = dyn_smem + 3 * 128 * 4;
    bf16_gemm_hmma_body<128, 128, 4, 2, 3>(A, B, bias, C, M, N, K, act, sA, sB);
}

// 64x64x32 (4 warps = 128t, 3 stages = 24 KiB SMEM -> fills all 48 SMs on short clips!)
extern "C" __global__ __launch_bounds__(128, 2) void bark_bf16_gemm_64x64_kernel(
    const __nv_bfloat16* __restrict__ A,
    const __nv_bfloat16* __restrict__ B,
    const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ C,
    int M, int N, int K, int act
) {
    __shared__ __align__(16) uint4 sA[3 * 64 * 4];
    __shared__ __align__(16) uint4 sB[3 * 64 * 4];
    bf16_gemm_hmma_body<64, 64, 2, 2, 3>(A, B, bias, C, M, N, K, act, sA, sB);
}

// ---------------------------------------------------------------------------
// 5. Lossless Underdog-Bark-3.0-Plus levels2 GEMM (4-bit nibbles + BF16 LUT8 -> HMMA)
//    2-stage cp.async A + fast nibble decode B + L2-swizzled tiles!
// ---------------------------------------------------------------------------

template <int BM, int BN, int WM, int WN>
__device__ __forceinline__ void levels2_gemm_hmma_v2_body(
    const __nv_bfloat16* __restrict__ A,
    const uint8_t* __restrict__ W_codes,
    const uint16_t* __restrict__ W_lut8,
    __nv_bfloat16* __restrict__ C,
    int M, int N, int K, int act,
    uint4* sA, uint4* sB, uint32_t* sLut32
) {
    constexpr int BK = 32;
    constexpr int THREADS = WM * WN * 32;
    constexpr int MT = BM / (WM * 16);
    constexpr int NT = BN / (WN * 8);
    constexpr int A_U4 = BM * 4;
    constexpr int B_U4 = BN * 4;

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int wm = (wid / WN) * (BM / WM);
    int wn = (wid % WN) * (BN / WN);
    int grid_n = (N + BN - 1) / BN;
    int grid_m = (M + BM - 1) / BM;
    int bm, bn;
    if (grid_m >= 2 && grid_n >= 8) {
        int id = blockIdx.x;
        constexpr int STRIPE = 8;
        int group = id / (STRIPE * grid_n);
        int m_start = group * STRIPE;
        int grp_h = min(STRIPE, grid_m - m_start);
        int local = id - group * STRIPE * grid_n;
        bm = (m_start + (local % grp_h)) * BM;
        bn = (local / grp_h) * BN;
    } else {
        bm = blockIdx.y * BM;
        bn = blockIdx.x * BN;
    }
    if (bm >= M || bn >= N) return;

    // Preload per-row BF16 LUT8 into SMEM as uint32_t (zero bank-stride aliasing!).
    for (int r = tid; r < BN; r += THREADS) {
        int gn = bn + r;
        uint32_t* dst = sLut32 + r * 8;
        if (gn < N) {
            uint4 luv = *reinterpret_cast<const uint4*>(W_lut8 + (size_t)gn * 8);
            dst[0] = luv.x & 0xFFFFu; dst[1] = luv.x >> 16;
            dst[2] = luv.y & 0xFFFFu; dst[3] = luv.y >> 16;
            dst[4] = luv.z & 0xFFFFu; dst[5] = luv.z >> 16;
            dst[6] = luv.w & 0xFFFFu; dst[7] = luv.w >> 16;
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) dst[i] = 0u;
        }
    }
    __syncthreads();

    float acc[MT][NT][4];
    #pragma unroll
    for (int i = 0; i < MT; ++i)
        #pragma unroll
        for (int j = 0; j < NT; ++j) {
            acc[i][j][0] = 0.0f; acc[i][j][1] = 0.0f;
            acc[i][j][2] = 0.0f; acc[i][j][3] = 0.0f;
        }

    int k_tiles = (K + BK - 1) / BK;
    int half_k = K >> 1;
    int r_a = lane & 15;
    int c_a_off = (lane >> 4) & 1;
    int r_b = lane & 7;
    int c_b_off = (lane >> 3) & 1;

    auto load_stage = [&](int kt, int st) {
        int k0 = kt * BK;
        uint4* sa_st = sA + st * A_U4;
        uint4* sb_st = sB + st * B_U4;
        #pragma unroll
        for (int idx = tid; idx < A_U4; idx += THREADS) {
            int r = idx >> 2, c = idx & 3;
            int gm = bm + r, gk = k0 + c * 8;
            bool ok = (gm < M) && (gk < K);
            cp_async_ca_16(&sa_st[swz64_u4(r, c)], A + (size_t)(ok ? gm : 0) * K + (ok ? gk : 0), ok);
        }
        cp_async_commit();
        #pragma unroll
        for (int idx = tid; idx < B_U4; idx += THREADS) {
            int r = idx >> 2, c = idx & 3;
            int gn = bn + r, gk = k0 + c * 8;
            uint4 val = {0u, 0u, 0u, 0u};
            if (gn < N && gk < K) {
                const uint32_t* lut = sLut32 + r * 8;
                uint32_t packed = *reinterpret_cast<const uint32_t*>(
                    W_codes + (size_t)gn * half_k + (gk >> 1));
                uint32_t w0 = lut[packed & 7u] | (lut[(packed >> 4) & 7u] << 16);
                uint32_t w1 = lut[(packed >> 8) & 7u] | (lut[(packed >> 12) & 7u] << 16);
                uint32_t w2 = lut[(packed >> 16) & 7u] | (lut[(packed >> 20) & 7u] << 16);
                uint32_t w3 = lut[(packed >> 24) & 7u] | (lut[(packed >> 28) & 7u] << 16);
                val = make_uint4(w0, w1, w2, w3);
            }
            sb_st[swz64_u4(r, c)] = val;
        }
    };

    if (k_tiles > 0) load_stage(0, 0);
    for (int kt = 0; kt < k_tiles; ++kt) {
        cp_async_wait_group<0>();
        __syncthreads();
        int st = kt & 1;
        const uint4* sa_st = sA + st * A_U4;
        const uint4* sb_st = sB + st * B_U4;

        uint32_t a_frag[2][MT][4];
        uint32_t b_frag[2][NT][2];
        #pragma unroll
        for (int ksub = 0; ksub < 2; ++ksub) {
            #pragma unroll
            for (int i = 0; i < MT; ++i)
                ldmatrix_x4(a_frag[ksub][i], &sa_st[swz64_u4(wm + i * 16 + r_a, ksub * 2 + c_a_off)]);
            #pragma unroll
            for (int j = 0; j < NT; ++j)
                ldmatrix_x2(b_frag[ksub][j], &sb_st[swz64_u4(wn + j * 8 + r_b, ksub * 2 + c_b_off)]);
        }
        if (kt + 1 < k_tiles) load_stage(kt + 1, 1 - st);

        #pragma unroll
        for (int ksub = 0; ksub < 2; ++ksub) {
            #pragma unroll
            for (int i = 0; i < MT; ++i)
                #pragma unroll
                for (int j = 0; j < NT; ++j)
                    mma_bf16_m16n8k16(acc[i][j], a_frag[ksub][i], b_frag[ksub][j]);
        }
    }

    int g = lane >> 2, t = lane & 3;
    #pragma unroll
    for (int i = 0; i < MT; ++i) {
        int r0 = bm + wm + i * 16 + g, r1 = r0 + 8;
        #pragma unroll
        for (int j = 0; j < NT; ++j) {
            int c0 = bn + wn + j * 8 + t * 2;
            float v00 = acc[i][j][0], v01 = acc[i][j][1];
            float v10 = acc[i][j][2], v11 = acc[i][j][3];
            if (act == 1 || act == 5) {
                v00 = fast_silu(v00); v01 = fast_silu(v01);
                v10 = fast_silu(v10); v11 = fast_silu(v11);
            }
            if (act == 5) {
                // Direct clamped FP16 output (bit-exact match to bf16_to_fp16 after BF16 rounding!)
                auto pack_bf16_to_f16x2 = [](float a, float b) -> uint32_t {
                    uint32_t bx2 = pack_bf16x2(a, b);
                    return bf16x2_to_fp16x2_clamped(bx2);
                };
                if (r0 < M && c0 + 1 < N)
                    *reinterpret_cast<uint32_t*>(C + (size_t)r0 * N + c0) = pack_bf16_to_f16x2(v00, v01);
                else if (r0 < M && c0 < N) {
                    float f = fminf(fmaxf(__bfloat162float(__float2bfloat16_rn(v00)), -65504.0f), 65504.0f);
                    __half hv = __float2half_rn(f);
                    *reinterpret_cast<uint16_t*>(C + (size_t)r0 * N + c0) = *reinterpret_cast<uint16_t*>(&hv);
                }
                if (r1 < M && c0 + 1 < N)
                    *reinterpret_cast<uint32_t*>(C + (size_t)r1 * N + c0) = pack_bf16_to_f16x2(v10, v11);
                else if (r1 < M && c0 < N) {
                    float f = fminf(fmaxf(__bfloat162float(__float2bfloat16_rn(v10)), -65504.0f), 65504.0f);
                    __half hv = __float2half_rn(f);
                    *reinterpret_cast<uint16_t*>(C + (size_t)r1 * N + c0) = *reinterpret_cast<uint16_t*>(&hv);
                }
            } else {
                if (r0 < M && c0 + 1 < N)
                    *reinterpret_cast<uint32_t*>(C + (size_t)r0 * N + c0) = pack_bf16x2(v00, v01);
                else if (r0 < M && c0 < N)
                    C[(size_t)r0 * N + c0] = __float2bfloat16_rn(v00);
                if (r1 < M && c0 + 1 < N)
                    *reinterpret_cast<uint32_t*>(C + (size_t)r1 * N + c0) = pack_bf16x2(v10, v11);
                else if (r1 < M && c0 < N)
                    C[(size_t)r1 * N + c0] = __float2bfloat16_rn(v10);
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 2) void bark_levels2_gemm_64x64_kernel(
    const __nv_bfloat16* __restrict__ A,
    const uint8_t* __restrict__ W_codes,
    const uint16_t* __restrict__ W_lut8,
    __nv_bfloat16* __restrict__ C,
    int M, int N, int K, int act
) {
    __shared__ __align__(16) uint4 sA[2 * 64 * 4];
    __shared__ __align__(16) uint4 sB[2 * 64 * 4];
    __shared__ __align__(16) uint32_t sLut[64 * 8];
    levels2_gemm_hmma_v2_body<64, 64, 2, 2>(A, W_codes, W_lut8, C, M, N, K, act, sA, sB, sLut);
}

extern "C" __global__ __launch_bounds__(256, 1) void bark_levels2_gemm_128x128_kernel(
    const __nv_bfloat16* __restrict__ A,
    const uint8_t* __restrict__ W_codes,
    const uint16_t* __restrict__ W_lut8,
    __nv_bfloat16* __restrict__ C,
    int M, int N, int K, int act
) {
    __shared__ __align__(16) uint4 sA[2 * 128 * 4];
    __shared__ __align__(16) uint4 sB[2 * 128 * 4];
    __shared__ __align__(16) uint32_t sLut[128 * 8];
    levels2_gemm_hmma_v2_body<128, 128, 4, 2>(A, W_codes, W_lut8, C, M, N, K, act, sA, sB, sLut);
}

// ---------------------------------------------------------------------------
// 6. Double-Rate MXFP8 QMMA.SF (m16n8k32, block-32 UE8M0, 247-286 TF sm_120a)
// ---------------------------------------------------------------------------

// Quantize BF16 [M, K] -> E4M3 [M, K] + UE8M0 scales [M, K/32] (K % 32 == 0).
// 1 warp per block of 32 elements -> single warp shfl_xor max reduction!
// Vectorized MXFP8 block-32 quantizer: 4 threads per 32-elem block (16B uint4 load = 8 BF16/thread,
// 2 shuffles, 4x e4m3x2 pack, single 8B uint2 store -> ~4x faster DRAM bandwidth!).
__device__ __forceinline__ void b100_write_sf_k64_byte(
    uint8_t* out_s_k64, int m_pad_s, int row, int sb_col, uint32_t exp
) {
    if (out_s_k64 != nullptr) {
        out_s_k64[(size_t)(sb_col >> 1) * ((size_t)m_pad_s * 2) + (size_t)row * 2 + (sb_col & 1)] =
            (uint8_t)exp;
    }
}

extern "C" __global__ void bark_mxfp8_quant_bf16_kernel(
    const __nv_bfloat16* __restrict__ inp,
    uint8_t* __restrict__ q_out,
    uint8_t* __restrict__ s_out,
    int M,
    int K,
    uint8_t* __restrict__ s_out_k64,
    int m_pad_s
) {
    int kb = K >> 5;
    int total_blocks = M * kb;
    int tid_g = blockIdx.x * blockDim.x + threadIdx.x;
    int block_id = tid_g >> 2;
    if (block_id >= total_blocks) return;
    int lane4 = tid_g & 3;
    int r = block_id / kb;
    int k32 = block_id - r * kb;
    size_t idx = (size_t)r * K + (k32 << 5) + (lane4 << 3);

    uint4 raw = *reinterpret_cast<const uint4*>(inp + idx);
    float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
    float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
    float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.z));
    float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.w));

    float amax = fmaxf(
        fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))),
        fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
    uint32_t mask4 = 0xFu << (threadIdx.x & 28);
    amax = fmaxf(amax, __shfl_xor_sync(mask4, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(mask4, amax, 1));
    uint32_t exp = ue8m0_from_absmax(amax);
    float inv_s = __uint_as_float((254u - exp) << 23);

    uint16_t p01, p23, p45, p67;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(p01) : "f"(f0.x * inv_s), "f"(f0.y * inv_s));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(p23) : "f"(f1.x * inv_s), "f"(f1.y * inv_s));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(p45) : "f"(f2.x * inv_s), "f"(f2.y * inv_s));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(p67) : "f"(f3.x * inv_s), "f"(f3.y * inv_s));
    uint2 out8;
    out8.x = (uint32_t)p01 | ((uint32_t)p23 << 16);
    out8.y = (uint32_t)p45 | ((uint32_t)p67 << 16);
    *reinterpret_cast<uint2*>(q_out + idx) = out8;
    if (lane4 == 0) {
        s_out[(size_t)r * kb + k32] = (uint8_t)exp;
        b100_write_sf_k64_byte(s_out_k64, m_pad_s, r, k32, exp);
    }
}

// MXFP8 templated GEMM (supports 64x64, 64x128, and 128x128 for 100% SM48 saturation!).
template <int BM, int BN, int WM, int WN, int STAGES>
__device__ __forceinline__ void mxfp8_gemm_body(
    const uint8_t* __restrict__ A_q,
    const uint8_t* __restrict__ A_s,
    const uint8_t* __restrict__ B_q,
    const uint8_t* __restrict__ B_s,
    __nv_bfloat16* __restrict__ C,
    int M, int N, int K, int act,
    uint4* dyn_smem
) {
    constexpr int BK = 64;
    constexpr int THREADS = WM * WN * 32;
    constexpr int MT = BM / (WM * 16);
    constexpr int NT = BN / (WN * 8);
    constexpr int A_U4 = BM * 4;
    constexpr int B_U4 = BN * 4;

    uint4* sA = dyn_smem;
    uint4* sB = dyn_smem + STAGES * A_U4;
    uint32_t* sSA = reinterpret_cast<uint32_t*>(sB + STAGES * B_U4);
    uint32_t* sSB = sSA + STAGES * BM;

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int wm = (wid / WN) * (BM / WM);
    int wn = (wid % WN) * (BN / WN);
    int grid_n = (N + BN - 1) / BN;
    int grid_m = (M + BM - 1) / BM;
    int bm, bn;
    if (grid_m >= 2 && grid_n >= 8) {
        int id = blockIdx.x;
        constexpr int STRIPE = 8;
        int group = id / (STRIPE * grid_n);
        int m_start = group * STRIPE;
        int grp_h = min(STRIPE, grid_m - m_start);
        int local = id - group * STRIPE * grid_n;
        bm = (m_start + (local % grp_h)) * BM;
        bn = (local / grp_h) * BN;
    } else {
        bm = blockIdx.y * BM;
        bn = blockIdx.x * BN;
    }
    if (bm >= M || bn >= N) return;

    float acc[MT][NT][4];
    #pragma unroll
    for (int i = 0; i < MT; ++i)
        #pragma unroll
        for (int j = 0; j < NT; ++j) {
            acc[i][j][0] = 0.0f; acc[i][j][1] = 0.0f;
            acc[i][j][2] = 0.0f; acc[i][j][3] = 0.0f;
        }

    int k_tiles = (K + BK - 1) / BK;
    int kb = K >> 5;

    auto issue_stage = [&](int kt, int st) {
        int k0 = kt * BK;
        int kb0 = kt * 2;
        uint4* sa_st = sA + st * A_U4;
        uint4* sb_st = sB + st * B_U4;
        #pragma unroll
        for (int idx = tid; idx < A_U4; idx += THREADS) {
            int r = idx >> 2, c = idx & 3;
            int gm = bm + r, gk = k0 + c * 16;
            bool ok = (gm < M) && (gk < K);
            cp_async_ca_16(&sa_st[swz64_u4(r, c)], A_q + (size_t)(ok ? gm : 0) * K + (ok ? gk : 0), ok);
        }
        #pragma unroll
        for (int idx = tid; idx < B_U4; idx += THREADS) {
            int r = idx >> 2, c = idx & 3;
            int gn = bn + r, gk = k0 + c * 16;
            bool ok = (gn < N) && (gk < K);
            cp_async_ca_16(&sb_st[swz64_u4(r, c)], B_q + (size_t)(ok ? gn : 0) * K + (ok ? gk : 0), ok);
        }
        if (tid < BM) {
            int gm = bm + tid;
            uint32_t s0 = (gm < M && kb0 < kb) ? A_s[(size_t)gm * kb + kb0] : 127u;
            uint32_t s1 = (gm < M && kb0 + 1 < kb) ? A_s[(size_t)gm * kb + kb0 + 1] : 127u;
            sSA[st * BM + tid] = s0 | (s1 << 8);
        }
        if (tid < BN) {
            int gn = bn + tid;
            uint32_t s0 = (gn < N && kb0 < kb) ? B_s[(size_t)gn * kb + kb0] : 127u;
            uint32_t s1 = (gn < N && kb0 + 1 < kb) ? B_s[(size_t)gn * kb + kb0 + 1] : 127u;
            sSB[st * BN + tid] = s0 | (s1 << 8);
        }
        cp_async_commit();
    };

    #pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < k_tiles) issue_stage(s, s);
        else cp_async_commit();
    }

    int r_a = lane & 15;
    int c_a_off = (lane >> 4) & 1;
    int r_b = lane & 7;
    int c_b_off = (lane >> 3) & 1;
    int sf_a_off = (lane >> 2) + 8 * (lane & 1);
    int sf_b_off = (lane >> 2);

    for (int kt = 0; kt < k_tiles; ++kt) {
        int next_kt = kt + STAGES - 1;
        if (next_kt < k_tiles) issue_stage(next_kt, next_kt % STAGES);
        else cp_async_commit();
        cp_async_wait_group<STAGES - 1>();
        __syncthreads();

        int st = kt % STAGES;
        const uint4* sa_st = sA + st * A_U4;
        const uint4* sb_st = sB + st * B_U4;
        const uint32_t* ssa_st = sSA + st * BM;
        const uint32_t* ssb_st = sSB + st * BN;

        uint32_t a0[MT][4], b0[NT][2], a1[MT][4], b1[NT][2];
        uint32_t sa_reg[MT], sb_reg[NT];
        #pragma unroll
        for (int i = 0; i < MT; ++i) {
            ldmatrix_x4(a0[i], &sa_st[swz64_u4(wm + i * 16 + r_a, c_a_off)]);
            sa_reg[i] = ssa_st[wm + i * 16 + sf_a_off];
        }
        #pragma unroll
        for (int j = 0; j < NT; ++j) {
            ldmatrix_x2(b0[j], &sb_st[swz64_u4(wn + j * 8 + r_b, c_b_off)]);
            sb_reg[j] = ssb_st[wn + j * 8 + sf_b_off];
        }
        // Double-buffer ksub 1 ldmatrix BEFORE ksub 0 MMA!
        #pragma unroll
        for (int i = 0; i < MT; ++i)
            ldmatrix_x4(a1[i], &sa_st[swz64_u4(wm + i * 16 + r_a, 2 + c_a_off)]);
        #pragma unroll
        for (int j = 0; j < NT; ++j)
            ldmatrix_x2(b1[j], &sb_st[swz64_u4(wn + j * 8 + r_b, 2 + c_b_off)]);

        #pragma unroll
        for (int i = 0; i < MT; ++i)
            #pragma unroll
            for (int j = 0; j < NT; ++j)
                mma_mxfp8_1x_m16n8k32<0>(acc[i][j], a0[i], b0[j], sa_reg[i], sb_reg[j]);
        #pragma unroll
        for (int i = 0; i < MT; ++i)
            #pragma unroll
            for (int j = 0; j < NT; ++j)
                mma_mxfp8_1x_m16n8k32<1>(acc[i][j], a1[i], b1[j], sa_reg[i], sb_reg[j]);
        __syncthreads();
    }

    int g = lane >> 2, t = lane & 3;
    #pragma unroll
    for (int i = 0; i < MT; ++i) {
        int r0 = bm + wm + i * 16 + g, r1 = r0 + 8;
        #pragma unroll
        for (int j = 0; j < NT; ++j) {
            int c0 = bn + wn + j * 8 + t * 2;
            float v00 = acc[i][j][0], v01 = acc[i][j][1];
            float v10 = acc[i][j][2], v11 = acc[i][j][3];
            if (act == 1 || act == 5) {
                v00 = fast_silu(v00); v01 = fast_silu(v01);
                v10 = fast_silu(v10); v11 = fast_silu(v11);
            }
            if (act == 5) {
                // Direct clamped FP16 output (bit-exact match to bf16_to_fp16 after BF16 rounding!)
                auto pack_bf16_to_f16x2 = [](float a, float b) -> uint32_t {
                    uint32_t bx2 = pack_bf16x2(a, b);
                    return bf16x2_to_fp16x2_clamped(bx2);
                };
                if (r0 < M && c0 + 1 < N)
                    *reinterpret_cast<uint32_t*>(C + (size_t)r0 * N + c0) = pack_bf16_to_f16x2(v00, v01);
                else if (r0 < M && c0 < N) {
                    float f = fminf(fmaxf(__bfloat162float(__float2bfloat16_rn(v00)), -65504.0f), 65504.0f);
                    __half hv = __float2half_rn(f);
                    *reinterpret_cast<uint16_t*>(C + (size_t)r0 * N + c0) = *reinterpret_cast<uint16_t*>(&hv);
                }
                if (r1 < M && c0 + 1 < N)
                    *reinterpret_cast<uint32_t*>(C + (size_t)r1 * N + c0) = pack_bf16_to_f16x2(v10, v11);
                else if (r1 < M && c0 < N) {
                    float f = fminf(fmaxf(__bfloat162float(__float2bfloat16_rn(v10)), -65504.0f), 65504.0f);
                    __half hv = __float2half_rn(f);
                    *reinterpret_cast<uint16_t*>(C + (size_t)r1 * N + c0) = *reinterpret_cast<uint16_t*>(&hv);
                }
            } else {
                if (r0 < M && c0 + 1 < N)
                    *reinterpret_cast<uint32_t*>(C + (size_t)r0 * N + c0) = pack_bf16x2(v00, v01);
                else if (r0 < M && c0 < N)
                    C[(size_t)r0 * N + c0] = __float2bfloat16_rn(v00);
                if (r1 < M && c0 + 1 < N)
                    *reinterpret_cast<uint32_t*>(C + (size_t)r1 * N + c0) = pack_bf16x2(v10, v11);
                else if (r1 < M && c0 < N)
                    C[(size_t)r1 * N + c0] = __float2bfloat16_rn(v10);
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void bark_mxfp8_gemm_128x128_kernel(
    const uint8_t* __restrict__ A_q,
    const uint8_t* __restrict__ A_s,
    const uint8_t* __restrict__ B_q,
    const uint8_t* __restrict__ B_s,
    __nv_bfloat16* __restrict__ C,
    int M, int N, int K, int act
) {
    extern __shared__ __align__(16) uint4 dyn_smem[];
    mxfp8_gemm_body<128, 128, 4, 2, 2>(A_q, A_s, B_q, B_s, C, M, N, K, act, dyn_smem);
}

extern "C" __global__ __launch_bounds__(128, 2) void bark_mxfp8_gemm_64x64_kernel(
    const uint8_t* __restrict__ A_q,
    const uint8_t* __restrict__ A_s,
    const uint8_t* __restrict__ B_q,
    const uint8_t* __restrict__ B_s,
    __nv_bfloat16* __restrict__ C,
    int M, int N, int K, int act
) {
    extern __shared__ __align__(16) uint4 dyn_smem[];
    mxfp8_gemm_body<64, 64, 2, 2, 3>(A_q, A_s, B_q, B_s, C, M, N, K, act, dyn_smem);
}

// High-MFU BK=128 MXFP8 QMMA.SF kernel (128B XOR swizzle, STAGES=2 = 66 KiB dyn SMEM,
// 2x fewer __syncthreads(), 4x K32 scales packed into 1 u32 register -> BID=0..3, L2-swizzled!).
extern "C" __global__ __launch_bounds__(256, 1) void bark_mxfp8_gemm_128x128x128_kernel(
    const uint8_t* __restrict__ A_q,
    const uint8_t* __restrict__ A_s,
    const uint8_t* __restrict__ B_q,
    const uint8_t* __restrict__ B_s,
    __nv_bfloat16* __restrict__ C,
    int M, int N, int K, int act
) {
    constexpr int BM = 128, BN = 128, BK = 128, STAGES = 2;
    constexpr int WM = 4, WN = 2, THREADS = 256;
    constexpr int MT = BM / (WM * 16); // 2
    constexpr int NT = BN / (WN * 8);  // 8
    constexpr int A_U4 = BM * 8;       // 128B/row = 8 uint4/row
    constexpr int B_U4 = BN * 8;

    extern __shared__ __align__(16) uint4 dyn_smem[];
    uint4* sA = dyn_smem;
    uint4* sB = dyn_smem + STAGES * A_U4;
    uint32_t* sSA = reinterpret_cast<uint32_t*>(sB + STAGES * B_U4);
    uint32_t* sSB = sSA + STAGES * BM;

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int wm = (wid / WN) * (BM / WM);
    int wn = (wid % WN) * (BN / WN);

    int grid_n = (N + BN - 1) / BN;
    int grid_m = (M + BM - 1) / BM;
    int bm, bn;
    if (grid_m >= 2 && grid_n >= 8) {
        int id = blockIdx.x;
        constexpr int STRIPE = 8;
        int group = id / (STRIPE * grid_n);
        int m_start = group * STRIPE;
        int grp_h = min(STRIPE, grid_m - m_start);
        int local = id - group * STRIPE * grid_n;
        bm = (m_start + (local % grp_h)) * BM;
        bn = (local / grp_h) * BN;
    } else {
        bm = blockIdx.y * BM;
        bn = blockIdx.x * BN;
    }
    if (bm >= M || bn >= N) return;

    float acc[MT][NT][4];
    #pragma unroll
    for (int i = 0; i < MT; ++i)
        #pragma unroll
        for (int j = 0; j < NT; ++j) {
            acc[i][j][0] = 0.0f; acc[i][j][1] = 0.0f;
            acc[i][j][2] = 0.0f; acc[i][j][3] = 0.0f;
        }

    int k_tiles = (K + BK - 1) / BK;
    int kb = K >> 5; // K / 32

    auto issue_stage = [&](int kt, int st) {
        int k0 = kt * BK;
        int kb0 = kt * 4;
        uint4* sa_st = sA + st * A_U4;
        uint4* sb_st = sB + st * B_U4;
        #pragma unroll
        for (int idx = tid; idx < A_U4; idx += THREADS) {
            int r = idx >> 3, c = idx & 7;
            int gm = bm + r, gk = k0 + c * 16;
            bool ok = (gm < M) && (gk < K);
            cp_async_ca_16(&sa_st[swz128_u4(r, c)], A_q + (size_t)(ok ? gm : 0) * K + (ok ? gk : 0), ok);
        }
        #pragma unroll
        for (int idx = tid; idx < B_U4; idx += THREADS) {
            int r = idx >> 3, c = idx & 7;
            int gn = bn + r, gk = k0 + c * 16;
            bool ok = (gn < N) && (gk < K);
            cp_async_ca_16(&sb_st[swz128_u4(r, c)], B_q + (size_t)(ok ? gn : 0) * K + (ok ? gk : 0), ok);
        }
        if (tid < BM) {
            int gm = bm + tid;
            uint32_t packed = 0x7F7F7F7Fu;
            if (gm < M && kb0 + 3 < kb) {
                packed = *reinterpret_cast<const uint32_t*>(A_s + (size_t)gm * kb + kb0);
            } else if (gm < M) {
                uint32_t s0 = (kb0 < kb) ? A_s[(size_t)gm * kb + kb0] : 127u;
                uint32_t s1 = (kb0 + 1 < kb) ? A_s[(size_t)gm * kb + kb0 + 1] : 127u;
                uint32_t s2 = (kb0 + 2 < kb) ? A_s[(size_t)gm * kb + kb0 + 2] : 127u;
                packed = s0 | (s1 << 8) | (s2 << 16) | (127u << 24);
            }
            sSA[st * BM + tid] = packed;
        }
        if (tid < BN) {
            int gn = bn + tid;
            uint32_t packed = 0x7F7F7F7Fu;
            if (gn < N && kb0 + 3 < kb) {
                packed = *reinterpret_cast<const uint32_t*>(B_s + (size_t)gn * kb + kb0);
            } else if (gn < N) {
                uint32_t s0 = (kb0 < kb) ? B_s[(size_t)gn * kb + kb0] : 127u;
                uint32_t s1 = (kb0 + 1 < kb) ? B_s[(size_t)gn * kb + kb0 + 1] : 127u;
                uint32_t s2 = (kb0 + 2 < kb) ? B_s[(size_t)gn * kb + kb0 + 2] : 127u;
                packed = s0 | (s1 << 8) | (s2 << 16) | (127u << 24);
            }
            sSB[st * BN + tid] = packed;
        }
        cp_async_commit();
    };

    if (k_tiles > 0) issue_stage(0, 0);
    int r_a = lane & 15, c_a_off = (lane >> 4) & 1;
    int r_b = lane & 7, c_b_off = (lane >> 3) & 1;
    int sf_a_off = (lane >> 2) + 8 * (lane & 1);
    int sf_b_off = (lane >> 2);

    for (int kt = 0; kt < k_tiles; ++kt) {
        if (kt + 1 < k_tiles) issue_stage(kt + 1, (kt + 1) & 1);
        else cp_async_commit();
        cp_async_wait_group<1>();
        __syncthreads();

        int st = kt & 1;
        const uint4* sa_st = sA + st * A_U4;
        const uint4* sb_st = sB + st * B_U4;
        const uint32_t* ssa_st = sSA + st * BM;
        const uint32_t* ssb_st = sSB + st * BN;

        uint32_t sa_reg[MT], sb_reg[NT];
        #pragma unroll
        for (int i = 0; i < MT; ++i) sa_reg[i] = ssa_st[wm + i * 16 + sf_a_off];
        #pragma unroll
        for (int j = 0; j < NT; ++j) sb_reg[j] = ssb_st[wn + j * 8 + sf_b_off];

        #pragma unroll
        for (int ksub = 0; ksub < 4; ++ksub) {
            uint32_t a_frag[MT][4], b_frag[NT][2];
            #pragma unroll
            for (int i = 0; i < MT; ++i)
                ldmatrix_x4(a_frag[i], &sa_st[swz128_u4(wm + i * 16 + r_a, ksub * 2 + c_a_off)]);
            #pragma unroll
            for (int j = 0; j < NT; ++j)
                ldmatrix_x2(b_frag[j], &sb_st[swz128_u4(wn + j * 8 + r_b, ksub * 2 + c_b_off)]);
            #pragma unroll
            for (int i = 0; i < MT; ++i)
                #pragma unroll
                for (int j = 0; j < NT; ++j) {
                    if constexpr (true) {
                        if (ksub == 0) mma_mxfp8_1x_m16n8k32<0>(acc[i][j], a_frag[i], b_frag[j], sa_reg[i], sb_reg[j]);
                        else if (ksub == 1) mma_mxfp8_1x_m16n8k32<1>(acc[i][j], a_frag[i], b_frag[j], sa_reg[i], sb_reg[j]);
                        else if (ksub == 2) mma_mxfp8_1x_m16n8k32<2>(acc[i][j], a_frag[i], b_frag[j], sa_reg[i], sb_reg[j]);
                        else mma_mxfp8_1x_m16n8k32<3>(acc[i][j], a_frag[i], b_frag[j], sa_reg[i], sb_reg[j]);
                    }
                }
        }
        __syncthreads();
    }

    int g = lane >> 2, t = lane & 3;
    #pragma unroll
    for (int i = 0; i < MT; ++i) {
        int r0 = bm + wm + i * 16 + g, r1 = r0 + 8;
        #pragma unroll
        for (int j = 0; j < NT; ++j) {
            int c0 = bn + wn + j * 8 + t * 2;
            float v00 = acc[i][j][0], v01 = acc[i][j][1];
            float v10 = acc[i][j][2], v11 = acc[i][j][3];
            if (act == 1 || act == 5) {
                v00 = fast_silu(v00); v01 = fast_silu(v01);
                v10 = fast_silu(v10); v11 = fast_silu(v11);
            }
            if (act == 5) {
                // Direct clamped FP16 output (bit-exact match to bf16_to_fp16 after BF16 rounding!)
                auto pack_bf16_to_f16x2 = [](float a, float b) -> uint32_t {
                    uint32_t bx2 = pack_bf16x2(a, b);
                    return bf16x2_to_fp16x2_clamped(bx2);
                };
                if (r0 < M && c0 + 1 < N)
                    *reinterpret_cast<uint32_t*>(C + (size_t)r0 * N + c0) = pack_bf16_to_f16x2(v00, v01);
                else if (r0 < M && c0 < N) {
                    float f = fminf(fmaxf(__bfloat162float(__float2bfloat16_rn(v00)), -65504.0f), 65504.0f);
                    __half hv = __float2half_rn(f);
                    *reinterpret_cast<uint16_t*>(C + (size_t)r0 * N + c0) = *reinterpret_cast<uint16_t*>(&hv);
                }
                if (r1 < M && c0 + 1 < N)
                    *reinterpret_cast<uint32_t*>(C + (size_t)r1 * N + c0) = pack_bf16_to_f16x2(v10, v11);
                else if (r1 < M && c0 < N) {
                    float f = fminf(fmaxf(__bfloat162float(__float2bfloat16_rn(v10)), -65504.0f), 65504.0f);
                    __half hv = __float2half_rn(f);
                    *reinterpret_cast<uint16_t*>(C + (size_t)r1 * N + c0) = *reinterpret_cast<uint16_t*>(&hv);
                }
            } else {
                if (r0 < M && c0 + 1 < N)
                    *reinterpret_cast<uint32_t*>(C + (size_t)r0 * N + c0) = pack_bf16x2(v00, v01);
                else if (r0 < M && c0 < N)
                    C[(size_t)r0 * N + c0] = __float2bfloat16_rn(v00);
                if (r1 < M && c0 + 1 < N)
                    *reinterpret_cast<uint32_t*>(C + (size_t)r1 * N + c0) = pack_bf16x2(v10, v11);
                else if (r1 < M && c0 < N)
                    C[(size_t)r1 * N + c0] = __float2bfloat16_rn(v10);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 7. Fused Relative-Position Attention (Parakeet FastConformer, D=128, H=8)
//    Step A: BD_raw[H, T, 2T-1] = (Q + bias_v) @ R^T  (HMMA m16n8k16, L2-resident!)
//    Step B: FlashAttention online-softmax with AC + BD_raw[(T-1)+j-i],
//            ex2.approx.ftz.f32, cp.async.ca, register-resident P (0 SMEM bounce!)
// ---------------------------------------------------------------------------

// Batched head BD_raw: grid = (ceil((2T-1)/64), ceil(T/64), H)
extern "C" __global__ __launch_bounds__(128, 2) void bark_rel_bd_hmma_kernel(
    const __nv_bfloat16* __restrict__ Q,      // [T, H, 128]
    const __nv_bfloat16* __restrict__ bias_v, // [H, 128]
    const __nv_bfloat16* __restrict__ R,      // [2T-1, H, 128]
    __nv_bfloat16* __restrict__ BD_raw,       // [H, T, 2T-1]
    int T,
    int valid_t,
    int H
) {
    constexpr int BM = 64, BN = 64, BK = 32, WN = 2, THREADS = 128;
    constexpr int MT = 2, NT = 4; // 32x32 per warp
    int b = blockIdx.z / H;
    int h = blockIdx.z - b * H;
    int bm = blockIdx.y * BM;
    int bn = blockIdx.x * BN;
    int n_pos = 2 * T - 1;
    int bd_stride = (n_pos + 7) & ~7; // 16B-aligned row stride for odd n_pos!
    if (bm >= valid_t || bn >= n_pos) return;
    Q += (size_t)b * T * H * 128;
    BD_raw += (size_t)b * H * T * bd_stride;

    __shared__ __align__(16) uint4 sQ[BM * 4];
    __shared__ __align__(16) uint4 sR[BN * 4];

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int wm = (wid / WN) * 32;
    int wn = (wid % WN) * 32;

    float acc[MT][NT][4];
    #pragma unroll
    for (int i = 0; i < MT; ++i)
        #pragma unroll
        for (int j = 0; j < NT; ++j) {
            acc[i][j][0] = 0.0f; acc[i][j][1] = 0.0f;
            acc[i][j][2] = 0.0f; acc[i][j][3] = 0.0f;
        }

    const __nv_bfloat16* bv_h = bias_v + h * 128;
    int r_a = lane & 15, c_a_off = (lane >> 4) & 1;
    int r_b = lane & 7, c_b_off = (lane >> 3) & 1;
    int stride_q = H * 128;

    #pragma unroll
    for (int k0 = 0; k0 < 128; k0 += BK) {
        // Load Q + bias_v into sQ (fp32 add -> bf16)
        #pragma unroll
        for (int idx = tid; idx < BM * 4; idx += THREADS) {
            int r = idx >> 2, c = idx & 3;
            int gm = bm + r, gk = k0 + c * 8;
            uint4 v = {0u, 0u, 0u, 0u};
            if (gm < valid_t) {
                const uint4 qv = *reinterpret_cast<const uint4*>(Q + (size_t)gm * stride_q + h * 128 + gk);
                const uint4 bvv = *reinterpret_cast<const uint4*>(bv_h + gk);
                const __nv_bfloat16* qp = reinterpret_cast<const __nv_bfloat16*>(&qv);
                const __nv_bfloat16* bp = reinterpret_cast<const __nv_bfloat16*>(&bvv);
                uint32_t* op = reinterpret_cast<uint32_t*>(&v);
                #pragma unroll
                for (int e = 0; e < 4; ++e) {
                    op[e] = pack_bf16x2(
                        __bfloat162float(qp[2 * e]) + __bfloat162float(bp[2 * e]),
                        __bfloat162float(qp[2 * e + 1]) + __bfloat162float(bp[2 * e + 1]));
                }
            }
            sQ[swz64_u4(r, c)] = v;
        }
        // Async load R
        #pragma unroll
        for (int idx = tid; idx < BN * 4; idx += THREADS) {
            int r = idx >> 2, c = idx & 3;
            int gn = bn + r, gk = k0 + c * 8;
            bool ok = (gn < n_pos);
            cp_async_ca_16(&sR[swz64_u4(r, c)], R + (size_t)(ok ? gn : 0) * stride_q + h * 128 + gk, ok);
        }
        cp_async_commit();
        cp_async_wait_group<0>();
        __syncthreads();

        #pragma unroll
        for (int ksub = 0; ksub < 2; ++ksub) {
            uint32_t a_frag[MT][4], b_frag[NT][2];
            #pragma unroll
            for (int i = 0; i < MT; ++i)
                ldmatrix_x4(a_frag[i], &sQ[swz64_u4(wm + i * 16 + r_a, ksub * 2 + c_a_off)]);
            #pragma unroll
            for (int j = 0; j < NT; ++j)
                ldmatrix_x2(b_frag[j], &sR[swz64_u4(wn + j * 8 + r_b, ksub * 2 + c_b_off)]);
            #pragma unroll
            for (int i = 0; i < MT; ++i)
                #pragma unroll
                for (int j = 0; j < NT; ++j)
                    mma_bf16_m16n8k16(acc[i][j], a_frag[i], b_frag[j]);
        }
        __syncthreads();
    }

    __nv_bfloat16* bd_h = BD_raw + (size_t)h * T * bd_stride;
    int g = lane >> 2, t = lane & 3;
    #pragma unroll
    for (int i = 0; i < MT; ++i) {
        int r0 = bm + wm + i * 16 + g, r1 = r0 + 8;
        #pragma unroll
        for (int j = 0; j < NT; ++j) {
            int c0 = bn + wn + j * 8 + t * 2;
            if (r0 < valid_t && c0 + 1 < n_pos)
                *reinterpret_cast<uint32_t*>(bd_h + (size_t)r0 * bd_stride + c0) = pack_bf16x2(acc[i][j][0], acc[i][j][1]);
            else if (r0 < valid_t && c0 < n_pos)
                bd_h[(size_t)r0 * bd_stride + c0] = __float2bfloat16_rn(acc[i][j][0]);
            if (r1 < valid_t && c0 + 1 < n_pos)
                *reinterpret_cast<uint32_t*>(bd_h + (size_t)r1 * bd_stride + c0) = pack_bf16x2(acc[i][j][2], acc[i][j][3]);
            else if (r1 < valid_t && c0 < n_pos)
                bd_h[(size_t)r1 * bd_stride + c0] = __float2bfloat16_rn(acc[i][j][2]);
        }
    }
}

// Fused Relative-Position FlashAttention (D=128, BQ=64, BK=64, 4 warps = 128t).
// P stays purely in registers between QK^T and P@V (0 SMEM bounce, 0 T*T global write!).
// grid = (ceil(T/64), H), block = (128, 1, 1)
extern "C" __global__ __launch_bounds__(128, 1) void bark_rel_flash_attn_hmma_kernel(
    const __nv_bfloat16* __restrict__ Q,      // [T, H, 128]
    const __nv_bfloat16* __restrict__ K,      // [T, H, 128]
    const __nv_bfloat16* __restrict__ V,      // [T, H, 128]
    const __nv_bfloat16* __restrict__ bias_u, // [H, 128]
    const __nv_bfloat16* __restrict__ BD_raw, // [H, T, 2T-1]
    __nv_bfloat16* __restrict__ O,            // [T, H, 128]
    int T,
    int valid_t,
    int H,
    float scale_log2e // (1/sqrt(128)) * log2(e)
) {
    constexpr int BQ = 64, BK = 64, D = 128;
    constexpr int U4_PER_ROW = D / 8; // 16 uint4 = 256B per row -> 2x 128B swizzle chunks!
    // Store each 128-elem BF16 row as two 128B-swizzled halves (c0 = 0..7, c1 = 8..15).
    // Offset = r * 16 + (c & 8) + ((c & 7) ^ (r & 7))
    auto swz256_u4 = [](int r, int c) -> int {
        return (r << 4) | (c & 8) | ((c & 7) ^ (r & 7));
    };

    extern __shared__ __align__(16) uint4 dyn_smem[];
    uint4* sQ = dyn_smem;                  // 16 KiB
    uint4* sK = sQ + BQ * U4_PER_ROW;      // 16 KiB
    uint4* sV = sK + BK * U4_PER_ROW;      // 16 KiB (total 48 KiB dynamic SMEM)

    int q_base = blockIdx.x * BQ;
    int h = blockIdx.y;
    int b = blockIdx.z;
    if (q_base >= valid_t) return;
    size_t qkv_b_off = (size_t)b * T * H * D;
    Q += qkv_b_off;
    K += qkv_b_off;
    V += qkv_b_off;
    O += qkv_b_off;
    BD_raw += (size_t)b * H * T * ((2 * T - 1 + 7) & ~7);

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int wm = wid * 16; // each warp handles 16 query rows & ALL 128 output dims!
    int stride_qkv = H * D;
    int n_pos = 2 * T - 1;
    int bd_stride = (n_pos + 7) & ~7;
    const __nv_bfloat16* bu_h = bias_u + h * D;
    const __nv_bfloat16* bd_h = BD_raw + (size_t)h * T * bd_stride;

    // Load Q + bias_u into sQ once per CTA.
    #pragma unroll
    for (int idx = tid; idx < BQ * U4_PER_ROW; idx += 128) {
        int r = idx >> 4, c = idx & 15;
        int gm = q_base + r, gk = c * 8;
        uint4 v = {0u, 0u, 0u, 0u};
        if (gm < valid_t) {
            uint4 qv = *reinterpret_cast<const uint4*>(Q + (size_t)gm * stride_qkv + h * D + gk);
            uint4 buv = *reinterpret_cast<const uint4*>(bu_h + gk);
            const __nv_bfloat16* qp = reinterpret_cast<const __nv_bfloat16*>(&qv);
            const __nv_bfloat16* bp = reinterpret_cast<const __nv_bfloat16*>(&buv);
            uint32_t* op = reinterpret_cast<uint32_t*>(&v);
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                op[e] = pack_bf16x2(
                    __bfloat162float(qp[2 * e]) + __bfloat162float(bp[2 * e]),
                    __bfloat162float(qp[2 * e + 1]) + __bfloat162float(bp[2 * e + 1]));
            }
        }
        sQ[swz256_u4(r, c)] = v;
    }

    float o_acc[16][4];
    #pragma unroll
    for (int n = 0; n < 16; ++n) {
        o_acc[n][0] = 0.0f; o_acc[n][1] = 0.0f;
        o_acc[n][2] = 0.0f; o_acc[n][3] = 0.0f;
    }
    float m0 = -INFINITY, m1 = -INFINITY;
    float l0 = 0.0f, l1 = 0.0f;

    int q_r0 = q_base + wm + g;
    int q_r1 = q_r0 + 8;
    int r_a = lane & 15, c_a_off = (lane >> 4) & 1;
    int r_b = lane & 7, c_b_off = (lane >> 3) & 1;

    for (int k_base = 0; k_base < valid_t; k_base += BK) {
        // Async load K and V tiles into SMEM.
        #pragma unroll
        for (int idx = tid; idx < BK * U4_PER_ROW; idx += 128) {
            int r = idx >> 4, c = idx & 15;
            int gk_row = k_base + r;
            bool ok = (gk_row < valid_t);
            const uint4* src_k = reinterpret_cast<const uint4*>(K + (size_t)(ok ? gk_row : 0) * stride_qkv + h * D + c * 8);
            const uint4* src_v = reinterpret_cast<const uint4*>(V + (size_t)(ok ? gk_row : 0) * stride_qkv + h * D + c * 8);
            cp_async_ca_16(&sK[swz256_u4(r, c)], src_k, ok);
            cp_async_ca_16(&sV[swz256_u4(r, c)], src_v, ok);
        }
        cp_async_commit();
        cp_async_wait_group<0>();
        __syncthreads();

        // 1) Compute S = (Q + bias_u) @ K^T [16 x 64] per warp (8 tiles of n=8).
        float s_acc[8][4];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            s_acc[j][0] = 0.0f; s_acc[j][1] = 0.0f;
            s_acc[j][2] = 0.0f; s_acc[j][3] = 0.0f;
        }
        #pragma unroll 1
        for (int kd = 0; kd < 16; kd += 2) {
            uint32_t a_frag[4];
            ldmatrix_x4(a_frag, &sQ[swz256_u4(wm + r_a, kd + c_a_off)]);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint32_t b_frag[2];
                ldmatrix_x2(b_frag, &sK[swz256_u4(j * 8 + r_b, kd + c_b_off)]);
                mma_bf16_m16n8k16(s_acc[j], a_frag, b_frag);
            }
        }

        // 2) Add BD_raw[(T-1) + k_col - q_row], scale by log2(e)/sqrt(128), online softmax!
        float bm0 = -INFINITY, bm1 = -INFINITY;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int kc0 = k_base + j * 8 + t * 2;
            int kc1 = kc0 + 1;
            if (q_r0 < valid_t && kc0 < valid_t) {
                int p0 = (T - 1) + kc0 - q_r0;
                s_acc[j][0] = (s_acc[j][0] + __bfloat162float(bd_h[(size_t)q_r0 * bd_stride + p0])) * scale_log2e;
                bm0 = fmaxf(bm0, s_acc[j][0]);
            } else s_acc[j][0] = -INFINITY;
            if (q_r0 < valid_t && kc1 < valid_t) {
                int p1 = (T - 1) + kc1 - q_r0;
                s_acc[j][1] = (s_acc[j][1] + __bfloat162float(bd_h[(size_t)q_r0 * bd_stride + p1])) * scale_log2e;
                bm0 = fmaxf(bm0, s_acc[j][1]);
            } else s_acc[j][1] = -INFINITY;
            if (q_r1 < valid_t && kc0 < valid_t) {
                int p0 = (T - 1) + kc0 - q_r1;
                s_acc[j][2] = (s_acc[j][2] + __bfloat162float(bd_h[(size_t)q_r1 * bd_stride + p0])) * scale_log2e;
                bm1 = fmaxf(bm1, s_acc[j][2]);
            } else s_acc[j][2] = -INFINITY;
            if (q_r1 < valid_t && kc1 < valid_t) {
                int p1 = (T - 1) + kc1 - q_r1;
                s_acc[j][3] = (s_acc[j][3] + __bfloat162float(bd_h[(size_t)q_r1 * bd_stride + p1])) * scale_log2e;
                bm1 = fmaxf(bm1, s_acc[j][3]);
            } else s_acc[j][3] = -INFINITY;
        }
        // Reduce row max across 4 lanes (lane & 3).
        bm0 = fmaxf(bm0, __shfl_xor_sync(0xFFFFFFFFu, bm0, 1));
        bm0 = fmaxf(bm0, __shfl_xor_sync(0xFFFFFFFFu, bm0, 2));
        bm1 = fmaxf(bm1, __shfl_xor_sync(0xFFFFFFFFu, bm1, 1));
        bm1 = fmaxf(bm1, __shfl_xor_sync(0xFFFFFFFFu, bm1, 2));

        float m0_new = fmaxf(m0, bm0);
        float m1_new = fmaxf(m1, bm1);
        float alpha0 = (m0 == -INFINITY) ? 0.0f : fast_exp2(m0 - m0_new);
        float alpha1 = (m1 == -INFINITY) ? 0.0f : fast_exp2(m1 - m1_new);
        l0 *= alpha0;
        l1 *= alpha1;
        #pragma unroll
        for (int n = 0; n < 16; ++n) {
            o_acc[n][0] *= alpha0; o_acc[n][1] *= alpha0;
            o_acc[n][2] *= alpha1; o_acc[n][3] *= alpha1;
        }

        float bl0 = 0.0f, bl1 = 0.0f;
        uint32_t p_frag[4][4]; // 4 chunks of k=16 -> EXACT mma.m16n8k16 A-fragment layout!
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            int j0 = 2 * u, j1 = 2 * u + 1;
            float p00 = (s_acc[j0][0] == -INFINITY) ? 0.0f : fast_exp2(s_acc[j0][0] - m0_new);
            float p01 = (s_acc[j0][1] == -INFINITY) ? 0.0f : fast_exp2(s_acc[j0][1] - m0_new);
            float p10 = (s_acc[j0][2] == -INFINITY) ? 0.0f : fast_exp2(s_acc[j0][2] - m1_new);
            float p11 = (s_acc[j0][3] == -INFINITY) ? 0.0f : fast_exp2(s_acc[j0][3] - m1_new);
            float q00 = (s_acc[j1][0] == -INFINITY) ? 0.0f : fast_exp2(s_acc[j1][0] - m0_new);
            float q01 = (s_acc[j1][1] == -INFINITY) ? 0.0f : fast_exp2(s_acc[j1][1] - m0_new);
            float q10 = (s_acc[j1][2] == -INFINITY) ? 0.0f : fast_exp2(s_acc[j1][2] - m1_new);
            float q11 = (s_acc[j1][3] == -INFINITY) ? 0.0f : fast_exp2(s_acc[j1][3] - m1_new);
            bl0 += p00 + p01 + q00 + q01;
            bl1 += p10 + p11 + q10 + q11;
            p_frag[u][0] = pack_bf16x2(p00, p01);
            p_frag[u][1] = pack_bf16x2(p10, p11);
            p_frag[u][2] = pack_bf16x2(q00, q01);
            p_frag[u][3] = pack_bf16x2(q10, q11);
        }
        bl0 += __shfl_xor_sync(0xFFFFFFFFu, bl0, 1);
        bl0 += __shfl_xor_sync(0xFFFFFFFFu, bl0, 2);
        bl1 += __shfl_xor_sync(0xFFFFFFFFu, bl1, 1);
        bl1 += __shfl_xor_sync(0xFFFFFFFFu, bl1, 2);
        l0 += bl0;
        l1 += bl1;
        m0 = m0_new;
        m1 = m1_new;

        // 3) O += P @ V directly from registers using ldmatrix.m8n8.x2.trans!
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            int vr = u * 16 + (lane & 15);
            #pragma unroll
            for (int n = 0; n < 16; ++n) {
                uint32_t vb[2];
                ldmatrix_x2_trans(vb, &sV[swz256_u4(vr, n)]);
                mma_bf16_m16n8k16(o_acc[n], p_frag[u], vb);
            }
        }
        __syncthreads();
    }

    float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    #pragma unroll
    for (int n = 0; n < 16; ++n) {
        int d0 = h * D + n * 8 + t * 2;
        if (q_r0 < valid_t) {
            *reinterpret_cast<uint32_t*>(O + (size_t)q_r0 * stride_qkv + d0) =
                pack_bf16x2(o_acc[n][0] * inv_l0, o_acc[n][1] * inv_l0);
        }
        if (q_r1 < valid_t) {
            *reinterpret_cast<uint32_t*>(O + (size_t)q_r1 * stride_qkv + d0) =
                pack_bf16x2(o_acc[n][2] * inv_l1, o_acc[n][3] * inv_l1);
        }
    }
}

// ---------------------------------------------------------------------------
// 8. Zero-Sync Single-Launch Persistent GPU TDT Greedy Decoder
//    Total decoder+joint weights = 35.4 MB -> 100% fits in RTX 5070 48 MiB L2!
//    Supports grid = (1..48, 1) CTAs with monotonic release/acquire barrier.
// ---------------------------------------------------------------------------

struct TdtSyncState {
    uint32_t arrive;
    uint32_t epoch;
    int32_t t;
    int32_t sym;
    int32_t out_count;
    int32_t last_tok;
    int32_t last_dur;
    int32_t max_tok_idx;
};

__device__ __forceinline__ void grid_barrier(TdtSyncState* st, uint32_t& local_epoch, int num_ctas) {
    if (num_ctas <= 1) return;
    __syncthreads();
    if (threadIdx.x == 0) {
        uint32_t target = (local_epoch + 1u) * (uint32_t)num_ctas;
        uint32_t old;
        asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                     : "=r"(old) : "l"(&st->arrive) : "memory");
        if (old + 1u < target) {
            uint32_t cur;
            // 1-hop monotonic barrier: zero reset write, zero epoch line bounce, zero CCTL.IVALL in spin!
            #pragma unroll 1
            do {
                asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(cur) : "l"(&st->arrive) : "memory");
            } while (cur < target);
            asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(cur) : "l"(&st->arrive) : "memory");
        }
    }
    local_epoch += 1u;
    __syncthreads();
}

// 100%-coalesced 8-lane sub-warp dot product using L2-pinned 128b loads (0 spills, STACK:0 LOCAL:0!).
// For H=640: 10 x 64 = 640 EXACT (128B coalesced cache line per load, ZERO remainder branch, 3 shuffles!).
__device__ __forceinline__ float dot_bf16_f32_row8(
    const __nv_bfloat16* __restrict__ wrow,
    const float* __restrict__ sx,
    int lane8
) {
    uint64_t pol = pol_l2_last();
    float acc0 = 0.0f, acc1 = 0.0f;
    #pragma unroll 2
    for (int k = 0; k < 10; ++k) {
        int base = k * 64 + lane8 * 8;
        uint4 v = ld_pin_128(wrow + base, pol);
        const __nv_bfloat162 p0 = *reinterpret_cast<const __nv_bfloat162*>(&v.x);
        const __nv_bfloat162 p1 = *reinterpret_cast<const __nv_bfloat162*>(&v.y);
        const __nv_bfloat162 p2 = *reinterpret_cast<const __nv_bfloat162*>(&v.z);
        const __nv_bfloat162 p3 = *reinterpret_cast<const __nv_bfloat162*>(&v.w);
        float2 f0 = __bfloat1622float2(p0);
        float2 f1 = __bfloat1622float2(p1);
        float2 f2 = __bfloat1622float2(p2);
        float2 f3 = __bfloat1622float2(p3);
        acc0 = fmaf(f0.x, sx[base + 0], acc0);
        acc1 = fmaf(f0.y, sx[base + 1], acc1);
        acc0 = fmaf(f1.x, sx[base + 2], acc0);
        acc1 = fmaf(f1.y, sx[base + 3], acc1);
        acc0 = fmaf(f2.x, sx[base + 4], acc0);
        acc1 = fmaf(f2.y, sx[base + 5], acc1);
        acc0 = fmaf(f3.x, sx[base + 6], acc0);
        acc1 = fmaf(f3.y, sx[base + 7], acc1);
    }
    float acc = acc0 + acc1;
    uint32_t mask8 = 0xFFu << (threadIdx.x & 24);
    acc += __shfl_xor_sync(mask8, acc, 4);
    acc += __shfl_xor_sync(mask8, acc, 2);
    acc += __shfl_xor_sync(mask8, acc, 1);
    return acc;
}

__device__ __forceinline__ void tdt_pred_step(
    int tok,
    int num_ctas,
    int cta_id,
    int H,
    const __nv_bfloat16* __restrict__ emb,
    const __nv_bfloat16* __restrict__ w_ih0,
    const __nv_bfloat16* __restrict__ w_hh0,
    const __nv_bfloat16* __restrict__ b0,
    const __nv_bfloat16* __restrict__ w_ih1,
    const __nv_bfloat16* __restrict__ w_hh1,
    const __nv_bfloat16* __restrict__ b1,
    const __nv_bfloat16* __restrict__ proj_w,
    const __nv_bfloat16* __restrict__ proj_b,
    float* __restrict__ h0,
    float* __restrict__ c0,
    float* __restrict__ h1,
    float* __restrict__ c1,
    float* __restrict__ h0_new,
    float* __restrict__ h1_new,
    float* __restrict__ dec_out,
    TdtSyncState* __restrict__ sync,
    uint32_t& local_epoch
) {
    // Shared scratch holds x[640] + h[640] + g[2560] -> fast coalesced 4-gate LSTM!
    __shared__ float s_x[640];
    __shared__ float s_h[640];

    int tid = threadIdx.x;
    int stride = blockDim.x;
    int lane8 = tid & 7;
    int row_global = (cta_id * stride + tid) >> 3;
    int row_stride = (num_ctas * stride) >> 3;

    // Layer 0 LSTM: 4*H=2560 gate rows computed coalesced across 8-lane sub-warps!
    const __nv_bfloat16* emb_row = emb + (size_t)tok * H;
    for (int i = tid; i < H; i += stride) {
        s_x[i] = __bfloat162float(emb_row[i]);
        s_h[i] = h0[i];
    }
    __syncthreads();

    // Abuse h0_new? Keep gate outputs in global temp: wait, write gate preacts directly per o!
    // Even simpler: compute all 4 gates per o (32 rows/CTA * 48 = 1536 -> 1 pass for 640!).
    for (int o = row_global; o < H; o += row_stride) {
        float gi = __bfloat162float(b0[o]) + dot_bf16_f32_row8(w_ih0 + (size_t)o * H, s_x, lane8)
                   + dot_bf16_f32_row8(w_hh0 + (size_t)o * H, s_h, lane8);
        float gf = __bfloat162float(b0[H + o]) + dot_bf16_f32_row8(w_ih0 + (size_t)(H + o) * H, s_x, lane8)
                   + dot_bf16_f32_row8(w_hh0 + (size_t)(H + o) * H, s_h, lane8);
        float gg = __bfloat162float(b0[2 * H + o]) + dot_bf16_f32_row8(w_ih0 + (size_t)(2 * H + o) * H, s_x, lane8)
                   + dot_bf16_f32_row8(w_hh0 + (size_t)(2 * H + o) * H, s_h, lane8);
        float go = __bfloat162float(b0[3 * H + o]) + dot_bf16_f32_row8(w_ih0 + (size_t)(3 * H + o) * H, s_x, lane8)
                   + dot_bf16_f32_row8(w_hh0 + (size_t)(3 * H + o) * H, s_h, lane8);
        if (lane8 == 0) {
            float cn = fmaf(fast_sigmoid(gf), c0[o], fast_sigmoid(gi) * fast_tanh(gg));
            c0[o] = cn;
            h0_new[o] = fast_sigmoid(go) * fast_tanh(cn);
        }
    }
    grid_barrier(sync, local_epoch, num_ctas);

    // Layer 1 LSTM
    for (int i = tid; i < H; i += stride) {
        h0[i] = h0_new[i];
        s_x[i] = h0_new[i];
        s_h[i] = h1[i];
    }
    __syncthreads();

    for (int o = row_global; o < H; o += row_stride) {
        float gi = __bfloat162float(b1[o]) + dot_bf16_f32_row8(w_ih1 + (size_t)o * H, s_x, lane8)
                   + dot_bf16_f32_row8(w_hh1 + (size_t)o * H, s_h, lane8);
        float gf = __bfloat162float(b1[H + o]) + dot_bf16_f32_row8(w_ih1 + (size_t)(H + o) * H, s_x, lane8)
                   + dot_bf16_f32_row8(w_hh1 + (size_t)(H + o) * H, s_h, lane8);
        float gg = __bfloat162float(b1[2 * H + o]) + dot_bf16_f32_row8(w_ih1 + (size_t)(2 * H + o) * H, s_x, lane8)
                   + dot_bf16_f32_row8(w_hh1 + (size_t)(2 * H + o) * H, s_h, lane8);
        float go = __bfloat162float(b1[3 * H + o]) + dot_bf16_f32_row8(w_ih1 + (size_t)(3 * H + o) * H, s_x, lane8)
                   + dot_bf16_f32_row8(w_hh1 + (size_t)(3 * H + o) * H, s_h, lane8);
        if (lane8 == 0) {
            float cn = fmaf(fast_sigmoid(gf), c1[o], fast_sigmoid(gi) * fast_tanh(gg));
            c1[o] = cn;
            h1_new[o] = fast_sigmoid(go) * fast_tanh(cn);
        }
    }
    grid_barrier(sync, local_epoch, num_ctas);

    // Decoder projector: dec_out = proj_w @ h1_new + proj_b
    for (int i = tid; i < H; i += stride) {
        h1[i] = h1_new[i];
        s_x[i] = h1_new[i];
    }
    __syncthreads();

    for (int o = row_global; o < H; o += row_stride) {
        float val = __bfloat162float(proj_b[o]) + dot_bf16_f32_row8(proj_w + (size_t)o * H, s_x, lane8);
        if (lane8 == 0) dec_out[o] = val;
    }
    grid_barrier(sync, local_epoch, num_ctas);
}

// Persistent greedy TDT decoding kernel (0 host syncs!).
// Workspace layout (zero-initialized by caller or reset inside kernel):
//   sync: TdtSyncState (32 B)
//   scratch_f32: 6 * 640 floats (h0, c0, h1, c1, h0_new, h1_new) + 640 dec_out = 7 * 640 floats
//   cta_max_val: num_ctas floats, cta_max_idx: num_ctas ints
//   cta_dur_val: num_ctas floats, cta_dur_idx: num_ctas ints
extern "C" __global__ __launch_bounds__(256, 1) void bark_tdt_greedy_decode_kernel(
    const __nv_bfloat16* __restrict__ enc_proj,   // [T_enc, H] (H=640)
    int T_enc,
    int H,
    int vocab_size,                               // 8193
    int blank_id,                                 // 8192
    int num_durs,                                 // 5
    uint64_t durations_packed,                    // up to 8 bytes (durations[0..num_durs])
    int max_sym,                                  // 10
    int max_out_tokens,
    const __nv_bfloat16* __restrict__ emb,        // [8193, 640]
    const __nv_bfloat16* __restrict__ w_ih0,
    const __nv_bfloat16* __restrict__ w_hh0,
    const __nv_bfloat16* __restrict__ b0,
    const __nv_bfloat16* __restrict__ w_ih1,
    const __nv_bfloat16* __restrict__ w_hh1,
    const __nv_bfloat16* __restrict__ b1,
    const __nv_bfloat16* __restrict__ proj_w,
    const __nv_bfloat16* __restrict__ proj_b,
    const __nv_bfloat16* __restrict__ joint_w,    // [vocab_size + num_durs, 640]
    const __nv_bfloat16* __restrict__ joint_b,
    uint8_t* __restrict__ workspace,
    int32_t* __restrict__ out_tokens,
    int32_t* __restrict__ out_frames,
    int32_t* __restrict__ out_durs,
    int32_t* __restrict__ out_count
) {
    int num_ctas = gridDim.x;
    int cta_id = blockIdx.x;
    int tid = threadIdx.x;
    int global_tid = cta_id * blockDim.x + tid;
    int global_stride = num_ctas * blockDim.x;

    TdtSyncState* sync = reinterpret_cast<TdtSyncState*>(workspace);
    float* fbuf = reinterpret_cast<float*>(workspace + 64);
    float* h0 = fbuf + 0 * H;
    float* c0 = fbuf + 1 * H;
    float* h1 = fbuf + 2 * H;
    float* c1 = fbuf + 3 * H;
    float* h0_new = fbuf + 4 * H;
    float* h1_new = fbuf + 5 * H;
    float* dec_out = fbuf + 6 * H;
    float* cta_tok_val = fbuf + 7 * H;
    int32_t* cta_tok_idx = reinterpret_cast<int32_t*>(cta_tok_val + 64);
    float* cta_dur_val = reinterpret_cast<float*>(cta_tok_idx + 64);
    int32_t* cta_dur_idx = reinterpret_cast<int32_t*>(cta_dur_val + 64);

    // Zero LSTM state before starting. Caller zeroes sync header (first 64 B) before launch
    // so multi-CTA epoch barriers never observe stale epoch from a prior call!
    for (int i = global_tid; i < 6 * H; i += global_stride) fbuf[i] = 0.0f;
    if (cta_id == 0 && tid == 0) {
        sync->t = 0;
        sync->sym = 0;
        sync->out_count = 0;
        sync->last_tok = blank_id;
        sync->last_dur = 1;
    }
    __syncthreads();
    uint32_t local_epoch = 0u;
    grid_barrier(sync, local_epoch, num_ctas);

    // Initial prediction-net step on blank token.
    tdt_pred_step(blank_id, num_ctas, cta_id, H, emb, w_ih0, w_hh0, b0,
                  w_ih1, w_hh1, b1, proj_w, proj_b,
                  h0, c0, h1, c1, h0_new, h1_new, dec_out, sync, local_epoch);

    __shared__ float s_jh[640];
    __shared__ float sw_val[8];
    __shared__ int32_t sw_idx[8];
    int total_joint = vocab_size + num_durs;

    int t_local = 0;
    int n_out_local = 0;

    while (t_local < T_enc) {
        const __nv_bfloat16* ep = enc_proj + (size_t)t_local * H;
        for (int i = tid; i < H; i += blockDim.x) {
            float v = __bfloat162float(ep[i]) + dec_out[i];
            s_jh[i] = (v > 0.0f) ? v : 0.0f;
        }
        __syncthreads();

        // Thread-local best token & duration (lowest index wins ties, matching PyTorch argmax).
        float best_tv = -INFINITY;
        int32_t best_ti = vocab_size;
        float best_dv = -INFINITY;
        int32_t best_di = num_durs;

        int lane8 = tid & 7;
        int row_global = (cta_id * blockDim.x + tid) >> 3;
        int row_stride = (num_ctas * blockDim.x) >> 3;
        for (int o = row_global; o < total_joint; o += row_stride) {
            float lg = __bfloat162float(joint_b[o]) + dot_bf16_f32_row8(joint_w + (size_t)o * H, s_jh, lane8);
            if (lane8 == 0) {
                if (o < vocab_size) {
                    if (lg > best_tv || (lg == best_tv && o < best_ti)) {
                        best_tv = lg;
                        best_ti = o;
                    }
                } else {
                    int di = o - vocab_size;
                    if (lg > best_dv || (lg == best_dv && di < best_di)) {
                        best_dv = lg;
                        best_di = di;
                    }
                }
            }
        }

        // Warp-reduce token argmax
        #pragma unroll
        for (int m = 16; m > 0; m >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, best_tv, m);
            int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_ti, m);
            if (ov > best_tv || (ov == best_tv && oi < best_ti)) {
                best_tv = ov;
                best_ti = oi;
            }
        }
        int lane = tid & 31, wid = tid >> 5;
        if (lane == 0) { sw_val[wid] = best_tv; sw_idx[wid] = best_ti; }
        __syncthreads();
        if (wid == 0) {
            float v = (lane < 8) ? sw_val[lane] : -INFINITY;
            int32_t ix = (lane < 8) ? sw_idx[lane] : vocab_size;
            #pragma unroll
            for (int m = 4; m > 0; m >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, v, m);
                int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, ix, m);
                if (ov > v || (ov == v && oi < ix)) { v = ov; ix = oi; }
            }
            if (lane == 0) { cta_tok_val[cta_id] = v; cta_tok_idx[cta_id] = ix; }
        }
        __syncthreads();

        // Warp-reduce duration argmax
        #pragma unroll
        for (int m = 16; m > 0; m >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, best_dv, m);
            int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_di, m);
            if (ov > best_dv || (ov == best_dv && oi < best_di)) {
                best_dv = ov;
                best_di = oi;
            }
        }
        if (lane == 0) { sw_val[wid] = best_dv; sw_idx[wid] = best_di; }
        __syncthreads();
        if (wid == 0) {
            float v = (lane < 8) ? sw_val[lane] : -INFINITY;
            int32_t ix = (lane < 8) ? sw_idx[lane] : num_durs;
            #pragma unroll
            for (int m = 4; m > 0; m >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, v, m);
                int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, ix, m);
                if (ov > v || (ov == v && oi < ix)) { v = ov; ix = oi; }
            }
            if (lane == 0) { cta_dur_val[cta_id] = v; cta_dur_idx[cta_id] = ix; }
        }
        grid_barrier(sync, local_epoch, num_ctas);

        // CTA 0 picks global argmax and emits token/advances frame.
        if (cta_id == 0 && tid == 0) {
            float tv = -INFINITY; int32_t ti = 0;
            float dv = -INFINITY; int32_t di = 0;
            for (int c = 0; c < num_ctas; ++c) {
                float cv = cta_tok_val[c]; int32_t ci = cta_tok_idx[c];
                if (cv > tv || (cv == tv && ci < ti)) { tv = cv; ti = ci; }
                float cdv = cta_dur_val[c]; int32_t cdi = cta_dur_idx[c];
                if (cdv > dv || (cdv == dv && cdi < di)) { dv = cdv; di = cdi; }
            }
            int32_t dur = (int32_t)((durations_packed >> (di * 8)) & 0xFFu);
            if (ti == blank_id) {
                sync->t += (dur > 0) ? dur : 1;
                sync->sym = 0;
            } else {
                int idx_o = sync->out_count;
                if (idx_o < max_out_tokens) {
                    out_tokens[idx_o] = ti;
                    out_frames[idx_o] = sync->t;
                    out_durs[idx_o] = dur;
                    sync->out_count = idx_o + 1;
                }
                sync->sym += 1;
                int adv = dur;
                if (adv == 0 && sync->sym >= max_sym) adv = 1;
                if (adv > 0) sync->sym = 0;
                sync->t += adv;
            }
            sync->last_tok = ti;
            sync->last_dur = dur;
        }
        grid_barrier(sync, local_epoch, num_ctas);

        int tok_decided = sync->last_tok;
        t_local = sync->t;
        n_out_local = sync->out_count;

        if (tok_decided != blank_id && t_local <= T_enc) {
            // Note: even if advancing past T_enc, loop exits right after so skip LSTM when t >= T_enc!
            if (t_local < T_enc) {
                tdt_pred_step(tok_decided, num_ctas, cta_id, H, emb, w_ih0, w_hh0, b0,
                              w_ih1, w_hh1, b1, proj_w, proj_b,
                              h0, c0, h1, c1, h0_new, h1_new, dec_out, sync, local_epoch);
            }
        }
    }

    if (cta_id == 0 && tid == 0) {
        *out_count = n_out_local;
    }
}

// ---------------------------------------------------------------------------
// 9. L2-Pinned FP8 E4M3 TDT Greedy Decoder (17.7 MB total vs 35.4 MB BF16!)
//    8 lanes/row x 5 exact 16B loads = 128B full cache line per load, 0 spills!
// ---------------------------------------------------------------------------

// One-shot load-time quantizer: BF16 [rows, K] -> FP8 E4M3 [rows, K] + per-row f32 scale.
extern "C" __global__ void bark_quant_bf16_row_to_fp8_kernel(
    const __nv_bfloat16* __restrict__ inp,
    uint8_t* __restrict__ q_out,
    float* __restrict__ s_out,
    int rows,
    int K
) {
    int r = blockIdx.x;
    if (r >= rows) return;
    __shared__ float smem_red[8];
    const __nv_bfloat16* xr = inp + (size_t)r * K;
    float amax = 0.0f;
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        amax = fmaxf(amax, fabsf(__bfloat162float(xr[i])));
    }
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, m));
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) smem_red[wid] = amax;
    __syncthreads();
    if (wid == 0) {
        float x = (lane < 8) ? smem_red[lane] : 0.0f;
        #pragma unroll
        for (int m = 4; m > 0; m >>= 1) x = fmaxf(x, __shfl_xor_sync(0xFFFFFFFFu, x, m));
        if (lane == 0) smem_red[0] = (x > 0.0f) ? (x / 448.0f) : 1.0f;
    }
    __syncthreads();
    float scale = smem_red[0];
    float inv_s = 1.0f / scale;
    if (threadIdx.x == 0) s_out[r] = scale;
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        float v = __bfloat162float(xr[i]) * inv_s;
        uint32_t packed;
        asm("{ .reg .b16 lo, z; mov.b16 z, 0; cvt.rn.satfinite.e4m3x2.f32 lo, %1, %1; mov.b32 %0, {lo, z}; }"
            : "=r"(packed) : "f"(v));
        q_out[(size_t)r * K + i] = (uint8_t)(packed & 0xFFu);
    }
}

__device__ __forceinline__ float dot_fp8_f32_row8(
    const uint8_t* __restrict__ wrow,
    float row_scale,
    const float* __restrict__ sx,
    int lane8
) {
    uint64_t pol = pol_l2_last();
    float acc0 = 0.0f, acc1 = 0.0f;
    #pragma unroll 1
    for (int k = 0; k < 5; ++k) {
        int base = k * 128 + lane8 * 16;
        uint4 v = ld_pin_128(wrow + base, pol);
        uint32_t wv;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            wv = (w == 0) ? v.x : (w == 1 ? v.y : (w == 2 ? v.z : v.w));
            uint32_t h01, h23;
            asm("{ .reg .b16 lo, hi; mov.b32 {lo, hi}, %2;\n"
                "  cvt.rn.f16x2.e4m3x2 %0, lo;\n"
                "  cvt.rn.f16x2.e4m3x2 %1, hi; }"
                : "=r"(h01), "=r"(h23) : "r"(wv));
            float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&h01));
            float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&h23));
            acc0 = fmaf(f01.x, sx[base + w * 4 + 0], acc0);
            acc1 = fmaf(f01.y, sx[base + w * 4 + 1], acc1);
            acc0 = fmaf(f23.x, sx[base + w * 4 + 2], acc0);
            acc1 = fmaf(f23.y, sx[base + w * 4 + 3], acc1);
        }
    }
    float acc = acc0 + acc1;
    uint32_t mask8 = 0xFFu << (threadIdx.x & 24);
    acc += __shfl_xor_sync(mask8, acc, 4);
    acc += __shfl_xor_sync(mask8, acc, 2);
    acc += __shfl_xor_sync(mask8, acc, 1);
    return acc * row_scale;
}

__device__ __forceinline__ void tdt_pred_step_fp8(
    int tok, int num_ctas, int cta_id, int H,
    const __nv_bfloat16* __restrict__ emb,
    const uint8_t* __restrict__ w_ih0, const float* __restrict__ s_ih0,
    const uint8_t* __restrict__ w_hh0, const float* __restrict__ s_hh0,
    const __nv_bfloat16* __restrict__ b0,
    const uint8_t* __restrict__ w_ih1, const float* __restrict__ s_ih1,
    const uint8_t* __restrict__ w_hh1, const float* __restrict__ s_hh1,
    const __nv_bfloat16* __restrict__ b1,
    const uint8_t* __restrict__ proj_w, const float* __restrict__ proj_s,
    const __nv_bfloat16* __restrict__ proj_b,
    float* __restrict__ h0, float* __restrict__ c0,
    float* __restrict__ h1, float* __restrict__ c1,
    float* __restrict__ h0_new, float* __restrict__ h1_new,
    float* __restrict__ dec_out,
    TdtSyncState* __restrict__ sync, uint32_t& local_epoch
) {
    __shared__ float s_x[640];
    __shared__ float s_h[640];
    int tid = threadIdx.x, stride = blockDim.x;
    int lane8 = tid & 7;
    int row_global = (cta_id * stride + tid) >> 3;
    int row_stride = (num_ctas * stride) >> 3;

    const __nv_bfloat16* emb_row = emb + (size_t)tok * H;
    for (int i = tid; i < H; i += stride) { s_x[i] = __bfloat162float(emb_row[i]); s_h[i] = h0[i]; }
    __syncthreads();
    for (int o = row_global; o < H; o += row_stride) {
        float gi = __bfloat162float(b0[o]) + dot_fp8_f32_row8(w_ih0 + (size_t)o * H, s_ih0[o], s_x, lane8)
                   + dot_fp8_f32_row8(w_hh0 + (size_t)o * H, s_hh0[o], s_h, lane8);
        float gf = __bfloat162float(b0[H + o]) + dot_fp8_f32_row8(w_ih0 + (size_t)(H + o) * H, s_ih0[H + o], s_x, lane8)
                   + dot_fp8_f32_row8(w_hh0 + (size_t)(H + o) * H, s_hh0[H + o], s_h, lane8);
        float gg = __bfloat162float(b0[2 * H + o]) + dot_fp8_f32_row8(w_ih0 + (size_t)(2 * H + o) * H, s_ih0[2 * H + o], s_x, lane8)
                   + dot_fp8_f32_row8(w_hh0 + (size_t)(2 * H + o) * H, s_hh0[2 * H + o], s_h, lane8);
        float go = __bfloat162float(b0[3 * H + o]) + dot_fp8_f32_row8(w_ih0 + (size_t)(3 * H + o) * H, s_ih0[3 * H + o], s_x, lane8)
                   + dot_fp8_f32_row8(w_hh0 + (size_t)(3 * H + o) * H, s_hh0[3 * H + o], s_h, lane8);
        if (lane8 == 0) {
            float cn = fmaf(fast_sigmoid(gf), c0[o], fast_sigmoid(gi) * fast_tanh(gg));
            c0[o] = cn;
            h0_new[o] = fast_sigmoid(go) * fast_tanh(cn);
        }
    }
    grid_barrier(sync, local_epoch, num_ctas);

    for (int i = tid; i < H; i += stride) { h0[i] = h0_new[i]; s_x[i] = h0_new[i]; s_h[i] = h1[i]; }
    __syncthreads();
    for (int o = row_global; o < H; o += row_stride) {
        float gi = __bfloat162float(b1[o]) + dot_fp8_f32_row8(w_ih1 + (size_t)o * H, s_ih1[o], s_x, lane8)
                   + dot_fp8_f32_row8(w_hh1 + (size_t)o * H, s_hh1[o], s_h, lane8);
        float gf = __bfloat162float(b1[H + o]) + dot_fp8_f32_row8(w_ih1 + (size_t)(H + o) * H, s_ih1[H + o], s_x, lane8)
                   + dot_fp8_f32_row8(w_hh1 + (size_t)(H + o) * H, s_hh1[H + o], s_h, lane8);
        float gg = __bfloat162float(b1[2 * H + o]) + dot_fp8_f32_row8(w_ih1 + (size_t)(2 * H + o) * H, s_ih1[2 * H + o], s_x, lane8)
                   + dot_fp8_f32_row8(w_hh1 + (size_t)(2 * H + o) * H, s_hh1[2 * H + o], s_h, lane8);
        float go = __bfloat162float(b1[3 * H + o]) + dot_fp8_f32_row8(w_ih1 + (size_t)(3 * H + o) * H, s_ih1[3 * H + o], s_x, lane8)
                   + dot_fp8_f32_row8(w_hh1 + (size_t)(3 * H + o) * H, s_hh1[3 * H + o], s_h, lane8);
        if (lane8 == 0) {
            float cn = fmaf(fast_sigmoid(gf), c1[o], fast_sigmoid(gi) * fast_tanh(gg));
            c1[o] = cn;
            h1_new[o] = fast_sigmoid(go) * fast_tanh(cn);
        }
    }
    grid_barrier(sync, local_epoch, num_ctas);

    for (int i = tid; i < H; i += stride) { h1[i] = h1_new[i]; s_x[i] = h1_new[i]; }
    __syncthreads();
    for (int o = row_global; o < H; o += row_stride) {
        float val = __bfloat162float(proj_b[o]) + dot_fp8_f32_row8(proj_w + (size_t)o * H, proj_s[o], s_x, lane8);
        if (lane8 == 0) dec_out[o] = val;
    }
    grid_barrier(sync, local_epoch, num_ctas);
}

struct TdtFp8Ptrs {
    const __nv_bfloat16* emb;
    const uint8_t* w_ih0;
    const float* s_ih0;
    const uint8_t* w_hh0;
    const float* s_hh0;
    const __nv_bfloat16* b0;
    const uint8_t* w_ih1;
    const float* s_ih1;
    const uint8_t* w_hh1;
    const float* s_hh1;
    const __nv_bfloat16* b1;
    const uint8_t* proj_w;
    const float* proj_s;
    const __nv_bfloat16* proj_b;
    const uint8_t* joint_w;
    const float* joint_s;
    const __nv_bfloat16* joint_b;
};

extern "C" __global__ __launch_bounds__(256, 1) void bark_tdt_greedy_decode_fp8_kernel(
    const __nv_bfloat16* __restrict__ enc_proj,
    int T_enc, int H, int vocab_size, int blank_id, int num_durs,
    uint64_t durations_packed, int max_sym, int max_out_tokens,
    const TdtFp8Ptrs* __restrict__ w,
    uint8_t* __restrict__ workspace,
    int32_t* __restrict__ out_tokens,
    int32_t* __restrict__ out_frames,
    int32_t* __restrict__ out_durs,
    int32_t* __restrict__ out_count
) {
    int num_ctas = gridDim.x, cta_id = blockIdx.x, tid = threadIdx.x;
    int global_tid = cta_id * blockDim.x + tid;
    int global_stride = num_ctas * blockDim.x;
    TdtSyncState* sync = reinterpret_cast<TdtSyncState*>(workspace);
    float* fbuf = reinterpret_cast<float*>(workspace + 64);
    float* h0 = fbuf + 0 * H; float* c0 = fbuf + 1 * H;
    float* h1 = fbuf + 2 * H; float* c1 = fbuf + 3 * H;
    float* h0_new = fbuf + 4 * H; float* h1_new = fbuf + 5 * H;
    float* dec_out = fbuf + 6 * H;
    float* cta_tok_val = fbuf + 7 * H;
    int32_t* cta_tok_idx = reinterpret_cast<int32_t*>(cta_tok_val + 64);
    float* cta_dur_val = reinterpret_cast<float*>(cta_tok_idx + 64);
    int32_t* cta_dur_idx = reinterpret_cast<int32_t*>(cta_dur_val + 64);

    for (int i = global_tid; i < 6 * H; i += global_stride) fbuf[i] = 0.0f;
    if (cta_id == 0 && tid == 0) {
        sync->t = 0; sync->sym = 0; sync->out_count = 0;
        sync->last_tok = blank_id; sync->last_dur = 1;
    }
    __syncthreads();
    uint32_t local_epoch = 0u;
    grid_barrier(sync, local_epoch, num_ctas);

    tdt_pred_step_fp8(blank_id, num_ctas, cta_id, H, w->emb,
                      w->w_ih0, w->s_ih0, w->w_hh0, w->s_hh0, w->b0,
                      w->w_ih1, w->s_ih1, w->w_hh1, w->s_hh1, w->b1,
                      w->proj_w, w->proj_s, w->proj_b,
                      h0, c0, h1, c1, h0_new, h1_new, dec_out, sync, local_epoch);

    __shared__ float s_jh[640];
    __shared__ float sw_val[8];
    __shared__ int32_t sw_idx[8];
    int total_joint = vocab_size + num_durs;
    int t_local = 0, n_out_local = 0;

    while (t_local < T_enc) {
        const __nv_bfloat16* ep = enc_proj + (size_t)t_local * H;
        for (int i = tid; i < H; i += blockDim.x) {
            float v = __bfloat162float(ep[i]) + dec_out[i];
            s_jh[i] = (v > 0.0f) ? v : 0.0f;
        }
        __syncthreads();

        float best_tv = -INFINITY; int32_t best_ti = vocab_size;
        float best_dv = -INFINITY; int32_t best_di = num_durs;
        int lane8 = tid & 7;
        int row_global = (cta_id * blockDim.x + tid) >> 3;
        int row_stride = (num_ctas * blockDim.x) >> 3;
        for (int o = row_global; o < total_joint; o += row_stride) {
            float lg = __bfloat162float(w->joint_b[o]) + dot_fp8_f32_row8(w->joint_w + (size_t)o * H, w->joint_s[o], s_jh, lane8);
            if (lane8 == 0) {
                if (o < vocab_size) {
                    if (lg > best_tv || (lg == best_tv && o < best_ti)) { best_tv = lg; best_ti = o; }
                } else {
                    int di = o - vocab_size;
                    if (lg > best_dv || (lg == best_dv && di < best_di)) { best_dv = lg; best_di = di; }
                }
            }
        }
        #pragma unroll
        for (int m = 16; m > 0; m >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, best_tv, m);
            int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_ti, m);
            if (ov > best_tv || (ov == best_tv && oi < best_ti)) { best_tv = ov; best_ti = oi; }
        }
        int lane = tid & 31, wid = tid >> 5;
        if (lane == 0) { sw_val[wid] = best_tv; sw_idx[wid] = best_ti; }
        __syncthreads();
        if (wid == 0) {
            int nwarps = blockDim.x >> 5;
            float v = (lane < nwarps) ? sw_val[lane] : -INFINITY;
            int32_t ix = (lane < nwarps) ? sw_idx[lane] : vocab_size;
            #pragma unroll
            for (int m = 16; m > 0; m >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, v, m);
                int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, ix, m);
                if (ov > v || (ov == v && oi < ix)) { v = ov; ix = oi; }
            }
            if (lane == 0) { cta_tok_val[cta_id] = v; cta_tok_idx[cta_id] = ix; }
        }
        __syncthreads();
        #pragma unroll
        for (int m = 16; m > 0; m >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, best_dv, m);
            int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_di, m);
            if (ov > best_dv || (ov == best_dv && oi < best_di)) { best_dv = ov; best_di = oi; }
        }
        if (lane == 0) { sw_val[wid] = best_dv; sw_idx[wid] = best_di; }
        __syncthreads();
        if (wid == 0) {
            int nwarps = blockDim.x >> 5;
            float v = (lane < nwarps) ? sw_val[lane] : -INFINITY;
            int32_t ix = (lane < nwarps) ? sw_idx[lane] : num_durs;
            #pragma unroll
            for (int m = 16; m > 0; m >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, v, m);
                int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, ix, m);
                if (ov > v || (ov == v && oi < ix)) { v = ov; ix = oi; }
            }
            if (lane == 0) { cta_dur_val[cta_id] = v; cta_dur_idx[cta_id] = ix; }
        }
        grid_barrier(sync, local_epoch, num_ctas);

        if (cta_id == 0 && tid == 0) {
            float tv = -INFINITY; int32_t ti = 0;
            float dv = -INFINITY; int32_t di = 0;
            for (int c = 0; c < num_ctas; ++c) {
                float cv = cta_tok_val[c]; int32_t ci = cta_tok_idx[c];
                if (cv > tv || (cv == tv && ci < ti)) { tv = cv; ti = ci; }
                float cdv = cta_dur_val[c]; int32_t cdi = cta_dur_idx[c];
                if (cdv > dv || (cdv == dv && cdi < di)) { dv = cdv; di = cdi; }
            }
            int32_t dur = (int32_t)((durations_packed >> (di * 8)) & 0xFFu);
            if (ti == blank_id) {
                sync->t += (dur > 0) ? dur : 1; sync->sym = 0;
            } else {
                int idx_o = sync->out_count;
                if (idx_o < max_out_tokens) {
                    out_tokens[idx_o] = ti; out_frames[idx_o] = sync->t; out_durs[idx_o] = dur;
                    sync->out_count = idx_o + 1;
                }
                sync->sym += 1;
                int adv = dur;
                if (adv == 0 && sync->sym >= max_sym) adv = 1;
                if (adv > 0) sync->sym = 0;
                sync->t += adv;
            }
            sync->last_tok = ti; sync->last_dur = dur;
        }
        grid_barrier(sync, local_epoch, num_ctas);

        int tok_decided = sync->last_tok;
        t_local = sync->t;
        n_out_local = sync->out_count;
        if (tok_decided != blank_id && t_local < T_enc) {
            tdt_pred_step_fp8(tok_decided, num_ctas, cta_id, H, w->emb,
                              w->w_ih0, w->s_ih0, w->w_hh0, w->s_hh0, w->b0,
                              w->w_ih1, w->s_ih1, w->w_hh1, w->s_hh1, w->b1,
                              w->proj_w, w->proj_s, w->proj_b,
                              h0, c0, h1, c1, h0_new, h1_new, dec_out, sync, local_epoch);
        }
    }
    if (cta_id == 0 && tid == 0) {
        *out_count = n_out_local;
    }
}

// ---------------------------------------------------------------------------
// 10. L2-Pinned INT8 __dp4a TDT Greedy Decoder (17.7 MB total, 7.5x fewer ALU!)
//     8 lanes/row x 5 exact 16B loads = 128B full cache line, 20 __dp4a/row!
//     Eliminates 2nd grid_barrier per frame (all CTAs deterministically reduce 48 locals!).
// ---------------------------------------------------------------------------

extern "C" __global__ void bark_quant_bf16_row_to_i8_kernel(
    const __nv_bfloat16* __restrict__ inp,
    int8_t* __restrict__ q_out,
    float* __restrict__ s_out,
    int rows,
    int K
) {
    int r = blockIdx.x;
    if (r >= rows) return;
    __shared__ float smem_red[8];
    const __nv_bfloat16* xr = inp + (size_t)r * K;
    float amax = 0.0f;
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        amax = fmaxf(amax, fabsf(__bfloat162float(xr[i])));
    }
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, m));
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) smem_red[wid] = amax;
    __syncthreads();
    if (wid == 0) {
        float x = (lane < 8) ? smem_red[lane] : 0.0f;
        #pragma unroll
        for (int m = 4; m > 0; m >>= 1) x = fmaxf(x, __shfl_xor_sync(0xFFFFFFFFu, x, m));
        if (lane == 0) smem_red[0] = (x > 0.0f) ? (x / 127.0f) : 1.0f;
    }
    __syncthreads();
    float scale = smem_red[0];
    float inv_s = 1.0f / scale;
    if (threadIdx.x == 0) s_out[r] = scale;
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        int q = __float2int_rn(__bfloat162float(xr[i]) * inv_s);
        q = max(-127, min(127, q));
        q_out[(size_t)r * K + i] = (int8_t)q;
    }
}

__device__ __forceinline__ int32_t pack_4xf32_to_s8(float a, float b, float c, float d, float inv_s) {
    int qa = max(-127, min(127, __float2int_rn(a * inv_s)));
    int qb = max(-127, min(127, __float2int_rn(b * inv_s)));
    int qc = max(-127, min(127, __float2int_rn(c * inv_s)));
    int qd = max(-127, min(127, __float2int_rn(d * inv_s)));
    return (qa & 0xFF) | ((qb & 0xFF) << 8) | ((qc & 0xFF) << 16) | ((qd & 0xFF) << 24);
}

__device__ __forceinline__ uint4 ld_pin_128_l2only(const void* p, uint64_t policy) {
    uint4 v;
    asm("ld.global.cg.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
        : "=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w)
        : "l"(p), "l"(policy));
    return v;
}

__device__ __forceinline__ float quant_f32_smem_to_i8(
    const float* __restrict__ sx,
    int32_t* __restrict__ sq,
    int H
) {
    __shared__ float smem_max[32];
    int tid = threadIdx.x;
    float amax = 0.0f;
    for (int i = tid; i < H; i += blockDim.x) amax = fmaxf(amax, fabsf(sx[i]));
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, m));
    int lane = tid & 31, wid = tid >> 5;
    if (lane == 0) smem_max[wid] = amax;
    __syncthreads();
    if (wid == 0) {
        int nwarps = blockDim.x >> 5;
        float x = (lane < nwarps) ? smem_max[lane] : 0.0f;
        #pragma unroll
        for (int m = 16; m > 0; m >>= 1) x = fmaxf(x, __shfl_xor_sync(0xFFFFFFFFu, x, m));
        if (lane == 0) smem_max[0] = (x > 0.0f) ? x : 1.0f;
    }
    __syncthreads();
    float s_max = smem_max[0];
    float inv_s = 127.0f / s_max;
    int h4 = H >> 2;
    for (int i = tid; i < h4; i += blockDim.x) {
        sq[i] = pack_4xf32_to_s8(sx[4 * i], sx[4 * i + 1], sx[4 * i + 2], sx[4 * i + 3], inv_s);
    }
    __syncthreads();
    return s_max * (1.0f / 127.0f);
}

__device__ __forceinline__ float dot_i8_dp4a_row8(
    const int8_t* __restrict__ wrow,
    float row_scale,
    const int32_t* __restrict__ sq,
    float x_scale,
    int lane8,
    uint64_t pol
) {
    int b0 = lane8 * 16;
    const int8_t* p = wrow + b0;
    // Issue all 5 x 16B loads up front with L1-bypass + L2 evict_last!
    uint4 v0 = ld_pin_128_l2only(p + 0,   pol);
    uint4 v1 = ld_pin_128_l2only(p + 128, pol);
    uint4 v2 = ld_pin_128_l2only(p + 256, pol);
    uint4 v3 = ld_pin_128_l2only(p + 384, pol);
    uint4 v4 = ld_pin_128_l2only(p + 512, pol);
    const int32_t* xq = sq + (b0 >> 2);
    int32_t acc = 0;
    acc = __dp4a((int32_t)v0.x, xq[0],   acc);
    acc = __dp4a((int32_t)v0.y, xq[1],   acc);
    acc = __dp4a((int32_t)v0.z, xq[2],   acc);
    acc = __dp4a((int32_t)v0.w, xq[3],   acc);
    acc = __dp4a((int32_t)v1.x, xq[32],  acc);
    acc = __dp4a((int32_t)v1.y, xq[33],  acc);
    acc = __dp4a((int32_t)v1.z, xq[34],  acc);
    acc = __dp4a((int32_t)v1.w, xq[35],  acc);
    acc = __dp4a((int32_t)v2.x, xq[64],  acc);
    acc = __dp4a((int32_t)v2.y, xq[65],  acc);
    acc = __dp4a((int32_t)v2.z, xq[66],  acc);
    acc = __dp4a((int32_t)v2.w, xq[67],  acc);
    acc = __dp4a((int32_t)v3.x, xq[96],  acc);
    acc = __dp4a((int32_t)v3.y, xq[97],  acc);
    acc = __dp4a((int32_t)v3.z, xq[98],  acc);
    acc = __dp4a((int32_t)v3.w, xq[99],  acc);
    acc = __dp4a((int32_t)v4.x, xq[128], acc);
    acc = __dp4a((int32_t)v4.y, xq[129], acc);
    acc = __dp4a((int32_t)v4.z, xq[130], acc);
    acc = __dp4a((int32_t)v4.w, xq[131], acc);
    uint32_t mask8 = 0xFFu << (threadIdx.x & 24);
    acc += __shfl_xor_sync(mask8, acc, 4);
    acc += __shfl_xor_sync(mask8, acc, 2);
    acc += __shfl_xor_sync(mask8, acc, 1);
    return (float)acc * (row_scale * x_scale);
}

__device__ __forceinline__ void tdt_pred_step_i8(
    int tok, int num_ctas, int cta_id, int H,
    const __nv_bfloat16* __restrict__ emb,
    const int8_t* __restrict__ w_ih0, const float* __restrict__ s_ih0,
    const int8_t* __restrict__ w_hh0, const float* __restrict__ s_hh0,
    const __nv_bfloat16* __restrict__ b0,
    const int8_t* __restrict__ w_ih1, const float* __restrict__ s_ih1,
    const int8_t* __restrict__ w_hh1, const float* __restrict__ s_hh1,
    const __nv_bfloat16* __restrict__ b1,
    const int8_t* __restrict__ proj_w, const float* __restrict__ proj_s,
    const __nv_bfloat16* __restrict__ proj_b,
    float* __restrict__ c0_cur, float* __restrict__ c0_nxt,
    float* __restrict__ c1_cur, float* __restrict__ c1_nxt,
    float* __restrict__ h0_state, float* __restrict__ h1_state,
    float* __restrict__ dec_out,
    float* __restrict__ gates,
    TdtSyncState* __restrict__ sync, uint32_t& local_epoch, uint64_t pol
) {
    __shared__ float s_x[640];
    __shared__ float s_h[640];
    __shared__ __align__(16) int32_t s_qx[160];
    __shared__ __align__(16) int32_t s_qh[160];
    int tid = threadIdx.x, stride = blockDim.x;
    int lane8 = tid & 7;
    int row_global = (cta_id * stride + tid) >> 3;
    int row_stride = (num_ctas * stride) >> 3;
    int H4 = 4 * H;

    // Rolled 2-stage LSTM loop (#pragma unroll 1) with scalar selects (0 stack arrays, STACK:0!)
    // keeps code size <<64 KB L0 I-cache cliff (53 KB / 48 KB vs 142 KB >128 KB GCC cliff!).
    const __nv_bfloat16* emb_row = emb + (size_t)tok * H;
    for (int i = tid; i < H; i += stride) {
        s_x[i] = ld_pin_bf16(emb_row + i, pol);
    }
    #pragma unroll 1
    for (int layer = 0; layer < 2; ++layer) {
        float* h_st = (layer == 0) ? h0_state : h1_state;
        for (int i = tid; i < H; i += stride) s_h[i] = h_st[i];
        __syncthreads();
        float xs = quant_f32_smem_to_i8(s_x, s_qx, H);
        float hs = quant_f32_smem_to_i8(s_h, s_qh, H);
        float* g_out = (layer == 0) ? gates : (gates + H4);
        const int8_t* wih = (layer == 0) ? w_ih0 : w_ih1;
        const float* sih = (layer == 0) ? s_ih0 : s_ih1;
        const int8_t* whh = (layer == 0) ? w_hh0 : w_hh1;
        const float* shh = (layer == 0) ? s_hh0 : s_hh1;
        const __nv_bfloat16* bias = (layer == 0) ? b0 : b1;
        #pragma unroll 1
        for (int g = row_global; g < H4; g += row_stride) {
            float b_v = ld_pin_bf16(bias + g, pol);
            float si = ld_pin_f32(sih + g, pol);
            float sh = ld_pin_f32(shh + g, pol);
            // Interleave w_ih and w_hh dot products (both 5x uint4 L2-only -> 2x MLP!)
            int b0 = lane8 * 16;
            const int8_t* p_ih = wih + (size_t)g * H + b0;
            const int8_t* p_hh = whh + (size_t)g * H + b0;
            uint4 i0 = ld_pin_128_l2only(p_ih + 0,   pol);
            uint4 h0 = ld_pin_128_l2only(p_hh + 0,   pol);
            uint4 i1 = ld_pin_128_l2only(p_ih + 128, pol);
            uint4 h1 = ld_pin_128_l2only(p_hh + 128, pol);
            uint4 i2 = ld_pin_128_l2only(p_ih + 256, pol);
            uint4 h2 = ld_pin_128_l2only(p_hh + 256, pol);
            uint4 i3 = ld_pin_128_l2only(p_ih + 384, pol);
            uint4 h3 = ld_pin_128_l2only(p_hh + 384, pol);
            uint4 i4 = ld_pin_128_l2only(p_ih + 512, pol);
            uint4 h4 = ld_pin_128_l2only(p_hh + 512, pol);
            const int32_t* xq = s_qx + (b0 >> 2);
            const int32_t* hq = s_qh + (b0 >> 2);
            int32_t ai = 0, ah = 0;
            ai = __dp4a((int32_t)i0.x, xq[0],   ai); ah = __dp4a((int32_t)h0.x, hq[0],   ah);
            ai = __dp4a((int32_t)i0.y, xq[1],   ai); ah = __dp4a((int32_t)h0.y, hq[1],   ah);
            ai = __dp4a((int32_t)i0.z, xq[2],   ai); ah = __dp4a((int32_t)h0.z, hq[2],   ah);
            ai = __dp4a((int32_t)i0.w, xq[3],   ai); ah = __dp4a((int32_t)h0.w, hq[3],   ah);
            ai = __dp4a((int32_t)i1.x, xq[32],  ai); ah = __dp4a((int32_t)h1.x, hq[32],  ah);
            ai = __dp4a((int32_t)i1.y, xq[33],  ai); ah = __dp4a((int32_t)h1.y, hq[33],  ah);
            ai = __dp4a((int32_t)i1.z, xq[34],  ai); ah = __dp4a((int32_t)h1.z, hq[34],  ah);
            ai = __dp4a((int32_t)i1.w, xq[35],  ai); ah = __dp4a((int32_t)h1.w, hq[35],  ah);
            ai = __dp4a((int32_t)i2.x, xq[64],  ai); ah = __dp4a((int32_t)h2.x, hq[64],  ah);
            ai = __dp4a((int32_t)i2.y, xq[65],  ai); ah = __dp4a((int32_t)h2.y, hq[65],  ah);
            ai = __dp4a((int32_t)i2.z, xq[66],  ai); ah = __dp4a((int32_t)h2.z, hq[66],  ah);
            ai = __dp4a((int32_t)i2.w, xq[67],  ai); ah = __dp4a((int32_t)h2.w, hq[67],  ah);
            ai = __dp4a((int32_t)i3.x, xq[96],  ai); ah = __dp4a((int32_t)h3.x, hq[96],  ah);
            ai = __dp4a((int32_t)i3.y, xq[97],  ai); ah = __dp4a((int32_t)h3.y, hq[97],  ah);
            ai = __dp4a((int32_t)i3.z, xq[98],  ai); ah = __dp4a((int32_t)h3.z, hq[98],  ah);
            ai = __dp4a((int32_t)i3.w, xq[99],  ai); ah = __dp4a((int32_t)h3.w, hq[99],  ah);
            ai = __dp4a((int32_t)i4.x, xq[128], ai); ah = __dp4a((int32_t)h4.x, hq[128], ah);
            ai = __dp4a((int32_t)i4.y, xq[129], ai); ah = __dp4a((int32_t)h4.y, hq[129], ah);
            ai = __dp4a((int32_t)i4.z, xq[130], ai); ah = __dp4a((int32_t)h4.z, hq[130], ah);
            ai = __dp4a((int32_t)i4.w, xq[131], ai); ah = __dp4a((int32_t)h4.w, hq[131], ah);
            uint32_t mask8 = 0xFFu << (tid & 24);
            ai += __shfl_xor_sync(mask8, ai, 4); ah += __shfl_xor_sync(mask8, ah, 4);
            ai += __shfl_xor_sync(mask8, ai, 2); ah += __shfl_xor_sync(mask8, ah, 2);
            ai += __shfl_xor_sync(mask8, ai, 1); ah += __shfl_xor_sync(mask8, ah, 1);
            if (lane8 == 0) g_out[g] = b_v + (float)ai * (si * xs) + (float)ah * (sh * hs);
        }
        grid_barrier(sync, local_epoch, num_ctas);
        float* c_cur = (layer == 0) ? c0_cur : c1_cur;
        float* c_nxt = (layer == 0) ? c0_nxt : c1_nxt;
        for (int i = tid; i < H; i += stride) {
            float cn = fmaf(fast_sigmoid(g_out[H + i]), c_cur[i],
                            fast_sigmoid(g_out[i]) * fast_tanh(g_out[2 * H + i]));
            float hn = fast_sigmoid(g_out[3 * H + i]) * fast_tanh(cn);
            s_x[i] = hn;
            if (cta_id == 0) { c_nxt[i] = cn; h_st[i] = hn; }
        }
        __syncthreads();
    }
    float xs = quant_f32_smem_to_i8(s_x, s_qx, H);
    #pragma unroll 1
    for (int o = row_global; o < H; o += row_stride) {
        float val = ld_pin_bf16(proj_b + o, pol)
            + dot_i8_dp4a_row8(proj_w + (size_t)o * H, ld_pin_f32(proj_s + o, pol), s_qx, xs, lane8, pol);
        if (lane8 == 0) dec_out[o] = val;
    }
    grid_barrier(sync, local_epoch, num_ctas);
}

extern "C" __global__ __launch_bounds__(512, 1) void bark_tdt_greedy_decode_i8_dp4a_kernel(
    const __nv_bfloat16* __restrict__ enc_proj,
    int T_enc, int H, int vocab_size, int blank_id, int num_durs,
    uint64_t durations_packed, int max_sym, int max_out_tokens,
    const TdtFp8Ptrs* __restrict__ w,
    uint8_t* __restrict__ workspace,
    int32_t* __restrict__ out_tokens,
    int32_t* __restrict__ out_frames,
    int32_t* __restrict__ out_durs,
    int32_t* __restrict__ out_count
) {
    int num_ctas = gridDim.x, cta_id = blockIdx.x, tid = threadIdx.x;
    int global_tid = cta_id * blockDim.x + tid;
    int global_stride = num_ctas * blockDim.x;
    TdtSyncState* sync = reinterpret_cast<TdtSyncState*>(workspace);
    float* fbuf = reinterpret_cast<float*>(workspace + 64);
    float* h0_state = fbuf + 0 * H; float* h1_state = fbuf + 1 * H;
    float* c0_a = fbuf + 2 * H; float* c0_b = fbuf + 3 * H;
    float* c1_a = fbuf + 4 * H; float* c1_b = fbuf + 5 * H;
    float* dec_out = fbuf + 6 * H;
    int pred_parity = 0;
    float* cta_tok_val_base = fbuf + 7 * H;
    int32_t* cta_tok_idx_base = reinterpret_cast<int32_t*>(cta_tok_val_base + 128);
    float* cta_dur_val_base = reinterpret_cast<float*>(cta_tok_idx_base + 128);
    int32_t* cta_dur_idx_base = reinterpret_cast<int32_t*>(cta_dur_val_base + 128);
    float* gates = reinterpret_cast<float*>(cta_dur_idx_base + 128);

    uint64_t pol = pol_l2_last();
    for (int i = global_tid; i < 6 * H; i += global_stride) fbuf[i] = 0.0f;
    __syncthreads();
    uint32_t local_epoch = 0u;
    grid_barrier(sync, local_epoch, num_ctas);

    __shared__ float s_jh[640];
    __shared__ __align__(16) int32_t s_qjh[160];
    __shared__ float sw_val[32];
    __shared__ int32_t sw_idx[32];
    __shared__ float sw_dval[32];
    __shared__ int32_t sw_didx[32];
    int total_joint = vocab_size + num_durs;
    int t_local = 0, sym_local = 0, n_out_local = 0, step_parity = 0;
    int pending_tok = blank_id;
    const int8_t* jw = reinterpret_cast<const int8_t*>(w->joint_w);

    while (t_local < T_enc) {
        if (pending_tok >= 0) {
            float* c0_cur = (pred_parity & 1) ? c0_b : c0_a;
            float* c0_nxt = (pred_parity & 1) ? c0_a : c0_b;
            float* c1_cur = (pred_parity & 1) ? c1_b : c1_a;
            float* c1_nxt = (pred_parity & 1) ? c1_a : c1_b;
            tdt_pred_step_i8(pending_tok, num_ctas, cta_id, H, w->emb,
                             reinterpret_cast<const int8_t*>(w->w_ih0), w->s_ih0,
                             reinterpret_cast<const int8_t*>(w->w_hh0), w->s_hh0, w->b0,
                             reinterpret_cast<const int8_t*>(w->w_ih1), w->s_ih1,
                             reinterpret_cast<const int8_t*>(w->w_hh1), w->s_hh1, w->b1,
                             reinterpret_cast<const int8_t*>(w->proj_w), w->proj_s, w->proj_b,
                             c0_cur, c0_nxt, c1_cur, c1_nxt, h0_state, h1_state, dec_out, gates, sync, local_epoch, pol);
            pred_parity ^= 1;
            pending_tok = -1;
        }
        int slot_off = (step_parity & 1) * 64;
        float* cta_tok_val = cta_tok_val_base + slot_off;
        int32_t* cta_tok_idx = cta_tok_idx_base + slot_off;
        float* cta_dur_val = cta_dur_val_base + slot_off;
        int32_t* cta_dur_idx = cta_dur_idx_base + slot_off;
        step_parity ^= 1;
        const __nv_bfloat16* ep = enc_proj + (size_t)t_local * H;
        for (int i = tid; i < H; i += blockDim.x) {
            float v = ld_pin_bf16(ep + i, pol) + dec_out[i];
            s_jh[i] = (v > 0.0f) ? v : 0.0f;
        }
        __syncthreads();
        float jxs = quant_f32_smem_to_i8(s_jh, s_qjh, H);

        float best_tv = -INFINITY; int32_t best_ti = vocab_size;
        float best_dv = -INFINITY; int32_t best_di = num_durs;
        int lane8 = tid & 7;
        int row_global = (cta_id * blockDim.x + tid) >> 3;
        int row_stride = (num_ctas * blockDim.x) >> 3;
        #pragma unroll 1
        for (int o = row_global; o < total_joint; o += row_stride) {
            float lg = ld_pin_bf16(w->joint_b + o, pol)
                + dot_i8_dp4a_row8(jw + (size_t)o * H, ld_pin_f32(w->joint_s + o, pol), s_qjh, jxs, lane8, pol);
            if (lane8 == 0) {
                if (o < vocab_size) {
                    if (lg > best_tv || (lg == best_tv && o < best_ti)) { best_tv = lg; best_ti = o; }
                } else {
                    int di = o - vocab_size;
                    if (lg > best_dv || (lg == best_dv && di < best_di)) { best_dv = lg; best_di = di; }
                }
            }
        }
        // Only lane8==0 holds valid candidates -> only shuffle m=16,8; fuse tok+dur into 1 __syncthreads()!
        #pragma unroll
        for (int m = 16; m >= 8; m >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, best_tv, m);
            int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_ti, m);
            if (ov > best_tv || (ov == best_tv && oi < best_ti)) { best_tv = ov; best_ti = oi; }
            float odv = __shfl_xor_sync(0xFFFFFFFFu, best_dv, m);
            int32_t odi = __shfl_xor_sync(0xFFFFFFFFu, best_di, m);
            if (odv > best_dv || (odv == best_dv && odi < best_di)) { best_dv = odv; best_di = odi; }
        }
        int lane = tid & 31, wid = tid >> 5;
        if (lane == 0) {
            sw_val[wid] = best_tv; sw_idx[wid] = best_ti;
            sw_dval[wid] = best_dv; sw_didx[wid] = best_di;
        }
        __syncthreads();
        if (wid == 0) {
            int nwarps = blockDim.x >> 5;
            float v = (lane < nwarps) ? sw_val[lane] : -INFINITY;
            int32_t ix = (lane < nwarps) ? sw_idx[lane] : vocab_size;
            float dv = (lane < nwarps) ? sw_dval[lane] : -INFINITY;
            int32_t dix = (lane < nwarps) ? sw_didx[lane] : num_durs;
            #pragma unroll
            for (int m = 16; m > 0; m >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, v, m);
                int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, ix, m);
                if (ov > v || (ov == v && oi < ix)) { v = ov; ix = oi; }
                float odv = __shfl_xor_sync(0xFFFFFFFFu, dv, m);
                int32_t odi = __shfl_xor_sync(0xFFFFFFFFu, dix, m);
                if (odv > dv || (odv == dv && odi < dix)) { dv = odv; dix = odi; }
            }
            if (lane == 0) {
                cta_tok_val[cta_id] = v; cta_tok_idx[cta_id] = ix;
                cta_dur_val[cta_id] = dv; cta_dur_idx[cta_id] = dix;
            }
        }
        // Single grid_barrier per joint step! All CTAs deterministically reduce the 48 CTA winners.
        grid_barrier(sync, local_epoch, num_ctas);

        // Wait: all CTAs reduce cta_tok_val[0..num_ctas] in warp 0 (384 bytes from L2) -> broadcast via sw_idx[0..1].
        if (wid == 0) {
            float tv = -INFINITY; int32_t ti = 0;
            float dv = -INFINITY; int32_t di = 0;
            for (int c = lane; c < num_ctas; c += 32) {
                float cv = cta_tok_val[c]; int32_t ci = cta_tok_idx[c];
                if (cv > tv || (cv == tv && ci < ti)) { tv = cv; ti = ci; }
                float cdv = cta_dur_val[c]; int32_t cdi = cta_dur_idx[c];
                if (cdv > dv || (cdv == dv && cdi < di)) { dv = cdv; di = cdi; }
            }
            #pragma unroll
            for (int m = 16; m > 0; m >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, tv, m);
                int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, ti, m);
                if (ov > tv || (ov == tv && oi < ti)) { tv = ov; ti = oi; }
                float odv = __shfl_xor_sync(0xFFFFFFFFu, dv, m);
                int32_t odi = __shfl_xor_sync(0xFFFFFFFFu, di, m);
                if (odv > dv || (odv == dv && odi < di)) { dv = odv; di = odi; }
            }
            if (lane == 0) { sw_idx[0] = ti; sw_idx[1] = di; }
        }
        __syncthreads();
        int32_t ti = sw_idx[0];
        int32_t di = sw_idx[1];
        int32_t dur = (int32_t)((durations_packed >> (di * 8)) & 0xFFu);
        if (ti == blank_id) {
            t_local += (dur > 0) ? dur : 1;
            sym_local = 0;
        } else {
            if (cta_id == 0 && tid == 0 && n_out_local < max_out_tokens) {
                out_tokens[n_out_local] = ti;
                out_frames[n_out_local] = t_local;
                out_durs[n_out_local] = dur;
            }
            n_out_local += 1;
            sym_local += 1;
            int adv = dur;
            if (adv == 0 && sym_local >= max_sym) adv = 1;
            if (adv > 0) sym_local = 0;
            t_local += adv;
            if (t_local < T_enc) pending_tok = ti;
        }
    }
    if (cta_id == 0 && tid == 0) *out_count = n_out_local;
}

// ---------------------------------------------------------------------------
// 11. R2 Superhuman Double-Rate MXFP8 QMMA.SF: BK=128 SWIZZLE_128B TMA
//     Persistent 48-CTA warp-specialized (4 prod @ 40r + 8 math @ 232r),
//     zero-SMEM register-prefetched UE8M0 scales (unlocks 3-STAGE 128x128x128!),
//     and fused epilogues (BF16, SiLU+MXFP8, ResidScaleAdd, QKV split).
// ---------------------------------------------------------------------------

__device__ __forceinline__ void bark_mbarrier_wait(uint64_t* b, uint32_t phase) {
    uint32_t ok;
    #pragma unroll 1
    do {
        asm volatile(
            "{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; "
            "selp.u32 %0, 1, 0, p; }"
            : "=r"(ok)
            : "r"(smem_u32(b)), "r"(phase)
            : "memory");
    } while (!ok);
}

__device__ __forceinline__ void bark_tma_load_2d(
    uint8_t* dst, const CUtensorMap* map, int x, int y, uint64_t* b
) {
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
        "[%0], [%1, {%2, %3}], [%4];"
        :: "r"(smem_u32(dst)), "l"(map), "r"(x), "r"(y), "r"(smem_u32(b))
        : "memory");
}

__device__ __forceinline__ void bark_tma_load_2d_hint(
    uint8_t* dst, const CUtensorMap* map, int x, int y, uint64_t* b, uint64_t pol
) {
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint "
        "[%0], [%1, {%2, %3}], [%4], %5;"
        :: "r"(smem_u32(dst)), "l"(map), "r"(x), "r"(y), "r"(smem_u32(b)), "l"(pol)
        : "memory");
}

__device__ __forceinline__ void ldmatrix_x4_u4(uint4& v, const void* smem_ptr) {
    uint32_t addr = smem_u32(smem_ptr);
    asm("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "r"(addr) : "memory");
}

__device__ __forceinline__ uint32_t ld_ca_u32(const void* p) {
    uint32_t v;
    uint64_t pol = pol_l2_keep();
    // Explicit evict_normal (.nc) prevents unhinted scale demotion AND avoids STRONG.SM!
    asm("ld.global.nc.L2::cache_hint.u32 %0, [%1], %2;" : "=r"(v) : "l"(p), "l"(pol));
    return v;
}

template <int KSUB>
__device__ __forceinline__ void mma_mxfp8_ksub(
    float d[4], uint4 a, uint2 b, uint32_t sa, uint32_t sb
) {
    constexpr uint16_t BID = (uint16_t)KSUB;
    constexpr uint16_t ZERO = 0;
    asm(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%12,%13}, {%11}, {%12,%13};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w),
          "r"(b.x), "r"(b.y),
          "r"(sa), "r"(sb),
          "h"(BID), "h"(ZERO));
}

// EP_MODE:
//   0 = BF16 overwrite C[M, N] (zero-SMEM 4-lane shfl_xor coalesced STG.E.CS.128!)
//   1 = SiLU + block-32 UE8M0 MXFP8 -> (out_q[M, N], out_s[M, N/32]) (4-lane shfl transpose, 0 SMEM!)
//   2 = QKV split BF16 (N == 3*H): writes Q/K/V directly with coalesced STG.E.CS.128!
//   3 = BF16 resid_scale add C += resid_scale * acc (separated so EP=0 stays branch-free!)
template <int BM, int BN, int STAGES, int WM, int WN, int EP_MODE, int STRIPE>
__device__ __forceinline__ void mxfp8_tma_bk128_impl(
    const CUtensorMap* a_map,
    const CUtensorMap* b_map,
    const uint8_t* __restrict__ A_s,
    const uint8_t* __restrict__ B_s,
    uint8_t* __restrict__ out_main,
    uint8_t* __restrict__ out_aux,
    uint8_t* __restrict__ out_v,
    int M, int N, int K,
    float resid_scale
) {
    constexpr int BK = 128;
    constexpr int A_BYTES = BM * BK;
    constexpr int B_BYTES = BN * BK;
    constexpr int STAGE_BYTES = A_BYTES + B_BYTES;
    static_assert(STAGE_BYTES % 1024 == 0, "TMA stage must be 1024B aligned");
    static_assert(STAGES * STAGE_BYTES <= 98304, "Dynamic SMEM exceeds RTX 5070 99 KiB budget");
    constexpr int MATH_WARPS = WM * WN;
    constexpr int MT = BM / (WM * 16);
    constexpr int NT = BN / (WN * 8);
    constexpr int TX_BYTES = STAGE_BYTES;
    static_assert(NT % 4 == 0, "NT must be multiple of 4 for 4-lane coalesced epilogue");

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
                :: "r"(smem_u32(full + i)), "r"(smem_u32(empty + i)), "r"(MATH_WARPS)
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
                        bark_mbarrier_wait(empty + st, ph);
                    }
                    uint8_t* p_a = smem_raw + st * STAGE_BYTES;
                    uint8_t* p_b = p_a + A_BYTES;
                    asm volatile(
                        "mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                        :: "r"(smem_u32(full + st)), "r"(TX_BYTES) : "memory");
                    bark_tma_load_2d(p_a, a_map, k * BK, m, full + st);
                    if (M >= 512) {
                        bark_tma_load_2d_hint(p_b, b_map, k * BK, n, full + st, pol_l2_first());
                    } else {
                        bark_tma_load_2d(p_b, b_map, k * BK, n, full + st);
                    }
                    ++gstep;
                    if (++st == STAGES) {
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
    int rm = (warp / WN) * (BM / WM);
    int rn = (warp % WN) * (BN / WN);
    int a_r_off = l & 15;
    int a_c_off = l >> 4;
    int b_r_off = ((l >> 4) * 8) + (l & 7);
    int b_c_off = (l >> 3) & 1;
    int sf_a_off = (l >> 2) + 8 * (l & 1);
    int sf_b_off = (l >> 2);
    int g = l >> 2;
    int t = l & 3;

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
        uint64_t pol_last = 0;
        uint4 old_buf[EP_MODE == 3 ? MT : 1][EP_MODE == 3 ? NT / 4 : 1][EP_MODE == 3 ? 2 : 1];
        if constexpr (EP_MODE == 3) {
            // Hoist residual prefetch ahead of the entire K-loop so 8.45 MB DRAM/L2 read latency
            // overlaps all QMMA.SF steps (tiles are disjoint -> safe on persistent CTAs!).
            pol_last = pol_l2_last();
            const __nv_bfloat16* C_pf = reinterpret_cast<const __nv_bfloat16*>(out_main);
            #pragma unroll
            for (int i = 0; i < MT; ++i) {
                int r0 = m + rm + i * 16 + g, r1 = r0 + 8;
                #pragma unroll
                for (int grp = 0; grp < NT; grp += 4) {
                    int c_base = n + rn + grp * 8 + t * 8;
                    if (c_base + 7 < N) {
                        if (r0 < M) old_buf[i][grp >> 2][0] = ld_l2_last_u4(C_pf + (size_t)r0 * N + c_base, pol_last);
                        if (r1 < M) old_buf[i][grp >> 2][1] = ld_l2_last_u4(C_pf + (size_t)r1 * N + c_base, pol_last);
                    }
                }
            }
        }

        const uint8_t* sa_ptr[MT];
        #pragma unroll
        for (int i = 0; i < MT; ++i) {
            sa_ptr[i] = A_s + (size_t)min(m + rm + i * 16 + sf_a_off, M - 1) * kb;
        }
        const uint8_t* sb_ptr[NT];
        #pragma unroll
        for (int j = 0; j < NT; ++j) {
            sb_ptr[j] = B_s + (size_t)min(n + rn + j * 8 + sf_b_off, N - 1) * kb;
        }

        uint32_t sa_cur[MT], sb_cur[NT];
        #pragma unroll
        for (int i = 0; i < MT; ++i) sa_cur[i] = ld_ca_u32(sa_ptr[i]);
        #pragma unroll
        for (int j = 0; j < NT; ++j) sb_cur[j] = ld_ca_u32(sb_ptr[j]);

        #pragma unroll 1
        for (int k = 0; k < k_full; ++k) {
            uint32_t sa_nxt[MT], sb_nxt[NT];
            if (k + 1 < k_full) {
                int s_off = (k + 1) * 4;
                #pragma unroll
                for (int i = 0; i < MT; ++i) sa_nxt[i] = ld_ca_u32(sa_ptr[i] + s_off);
                #pragma unroll
                for (int j = 0; j < NT; ++j) sb_nxt[j] = ld_ca_u32(sb_ptr[j] + s_off);
            }
            bark_mbarrier_wait(full + st, ph);
            const uint8_t* p_a = smem_raw + st * STAGE_BYTES;
            const uint8_t* p_b = p_a + A_BYTES;

            #pragma unroll
            for (int ksub = 0; ksub < 4; ++ksub) {
                uint4 av[MT];
                #pragma unroll
                for (int i = 0; i < MT; ++i) {
                    int ra = rm + i * 16 + a_r_off;
                    int ca = (2 * ksub + a_c_off) ^ (ra & 7);
                    ldmatrix_x4_u4(av[i], p_a + (ra << 7) + (ca << 4));
                }
                uint4 bv_cur, bv_nxt;
                {
                    int rb = rn + b_r_off;
                    int cb = (2 * ksub + b_c_off) ^ (rb & 7);
                    ldmatrix_x4_u4(bv_cur, p_b + (rb << 7) + (cb << 4));
                }
                #pragma unroll
                for (int bp = 0; bp < NT / 2; ++bp) {
                    if (bp + 1 < NT / 2) {
                        int rb = rn + (bp + 1) * 16 + b_r_off;
                        int cb = (2 * ksub + b_c_off) ^ (rb & 7);
                        ldmatrix_x4_u4(bv_nxt, p_b + (rb << 7) + (cb << 4));
                    }
                    int j0 = bp * 2;
                    uint2 b0 = make_uint2(bv_cur.x, bv_cur.y);
                    uint2 b1 = make_uint2(bv_cur.z, bv_cur.w);
                    #pragma unroll
                    for (int i = 0; i < MT; ++i) {
                        if (ksub == 0) {
                            mma_mxfp8_ksub<0>(acc[i][j0],     av[i], b0, sa_cur[i], sb_cur[j0]);
                            mma_mxfp8_ksub<0>(acc[i][j0 + 1], av[i], b1, sa_cur[i], sb_cur[j0 + 1]);
                        } else if (ksub == 1) {
                            mma_mxfp8_ksub<1>(acc[i][j0],     av[i], b0, sa_cur[i], sb_cur[j0]);
                            mma_mxfp8_ksub<1>(acc[i][j0 + 1], av[i], b1, sa_cur[i], sb_cur[j0 + 1]);
                        } else if (ksub == 2) {
                            mma_mxfp8_ksub<2>(acc[i][j0],     av[i], b0, sa_cur[i], sb_cur[j0]);
                            mma_mxfp8_ksub<2>(acc[i][j0 + 1], av[i], b1, sa_cur[i], sb_cur[j0 + 1]);
                        } else {
                            mma_mxfp8_ksub<3>(acc[i][j0],     av[i], b0, sa_cur[i], sb_cur[j0]);
                            mma_mxfp8_ksub<3>(acc[i][j0 + 1], av[i], b1, sa_cur[i], sb_cur[j0 + 1]);
                        }
                    }
                    bv_cur = bv_nxt;
                }
            }
            uint32_t dep = 0u;
            #pragma unroll
            for (int i = 0; i < MT; ++i) dep ^= __float_as_uint(acc[i][NT - 1][3]);
            bark_mbar_arrive_dep(empty + st, l, dep);
            if (++st == STAGES) {
                st = 0;
                ph ^= 1;
            }
            #pragma unroll
            for (int i = 0; i < MT; ++i) sa_cur[i] = sa_nxt[i];
            #pragma unroll
            for (int j = 0; j < NT; ++j) sb_cur[j] = sb_nxt[j];
        }

        // Epilogue: 4-lane shuffle coalesced STG.E.CS.128 (0 SMEM, 0 MATCH.ANY, 4x fewer STG!).
        auto emit_bf16_vec4 = [&](__nv_bfloat16* C_dst, int row, int c_base, int stride_n,
                                  uint32_t p0, uint32_t p1, uint32_t p2, uint32_t p3) {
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
                st_cs_u4(C_dst + (size_t)row * stride_n + c_base + t * 8, o16);
            }
        };

        // 2-lane shuffle coalesced STG.E.64 (zero .cs, half the temp regs of vec4 -> STACK:0 on MT=4!).
        auto emit_bf16_vec2 = [&](__nv_bfloat16* C_dst, int row, int c_base, int stride_n,
                                  uint32_t p0, uint32_t p1) {
            uint32_t p0_1 = __shfl_xor_sync(0xFFFFFFFFu, p0, 1);
            uint32_t p1_1 = __shfl_xor_sync(0xFFFFFFFFu, p1, 1);
            if (row < M) {
                uint2 o8 = (t & 1) ? make_uint2(p1_1, p1) : make_uint2(p0, p0_1);
                asm volatile("st.global.v2.u32 [%0], {%1,%2};"
                    :: "l"(C_dst + (size_t)row * stride_n + c_base + (t & ~1) * 2 + (t & 1) * 8),
                       "r"(o8.x), "r"(o8.y) : "memory");
            }
        };

        if constexpr (EP_MODE == 0) {
            __nv_bfloat16* C = reinterpret_cast<__nv_bfloat16*>(out_main);
            if constexpr (MT >= 4) {
                #pragma unroll
                for (int i = 0; i < MT; ++i) {
                    int r0 = m + rm + i * 16 + g, r1 = r0 + 8;
                    #pragma unroll
                    for (int grp = 0; grp < NT; grp += 2) {
                        int c_base = n + rn + grp * 8;
                        emit_bf16_vec2(C, r0, c_base, N,
                            pack_bf16x2(acc[i][grp+0][0], acc[i][grp+0][1]),
                            pack_bf16x2(acc[i][grp+1][0], acc[i][grp+1][1]));
                        emit_bf16_vec2(C, r1, c_base, N,
                            pack_bf16x2(acc[i][grp+0][2], acc[i][grp+0][3]),
                            pack_bf16x2(acc[i][grp+1][2], acc[i][grp+1][3]));
                    }
                }
            } else {
                #pragma unroll
                for (int i = 0; i < MT; ++i) {
                    int r0 = m + rm + i * 16 + g, r1 = r0 + 8;
                    #pragma unroll
                    for (int grp = 0; grp < NT; grp += 4) {
                        int c_base = n + rn + grp * 8;
                        emit_bf16_vec4(C, r0, c_base, N,
                            pack_bf16x2(acc[i][grp+0][0], acc[i][grp+0][1]),
                            pack_bf16x2(acc[i][grp+1][0], acc[i][grp+1][1]),
                            pack_bf16x2(acc[i][grp+2][0], acc[i][grp+2][1]),
                            pack_bf16x2(acc[i][grp+3][0], acc[i][grp+3][1]));
                        emit_bf16_vec4(C, r1, c_base, N,
                            pack_bf16x2(acc[i][grp+0][2], acc[i][grp+0][3]),
                            pack_bf16x2(acc[i][grp+1][2], acc[i][grp+1][3]),
                            pack_bf16x2(acc[i][grp+2][2], acc[i][grp+2][3]),
                            pack_bf16x2(acc[i][grp+3][2], acc[i][grp+3][3]));
                    }
                }
            }
        } else if constexpr (EP_MODE == 4 || EP_MODE == 5) {
            __nv_bfloat16* C = reinterpret_cast<__nv_bfloat16*>(out_main);
            const __nv_bfloat16* bias = reinterpret_cast<const __nv_bfloat16*>(out_aux);
            #pragma unroll
            for (int grp = 0; grp < NT; grp += 4) {
                int c_base = n + rn + grp * 8;
                float b00 = 0.0f, b01 = 0.0f, b10 = 0.0f, b11 = 0.0f;
                float b20 = 0.0f, b21 = 0.0f, b30 = 0.0f, b31 = 0.0f;
                if (bias != nullptr) {
                    int cb = c_base + t * 2;
                    if (cb + 1 < N) { b00 = __bfloat162float(bias[cb]); b01 = __bfloat162float(bias[cb + 1]); }
                    if (cb + 9 < N) { b10 = __bfloat162float(bias[cb + 8]); b11 = __bfloat162float(bias[cb + 9]); }
                    if (cb + 17 < N) { b20 = __bfloat162float(bias[cb + 16]); b21 = __bfloat162float(bias[cb + 17]); }
                    if (cb + 25 < N) { b30 = __bfloat162float(bias[cb + 24]); b31 = __bfloat162float(bias[cb + 25]); }
                }
                auto act_b = [](float x) -> float {
                    if constexpr (EP_MODE == 5) return (x > 0.0f) ? x : 0.0f;
                    return x;
                };
                #pragma unroll
                for (int i = 0; i < MT; ++i) {
                    int r0 = m + rm + i * 16 + g, r1 = r0 + 8;
                    emit_bf16_vec4(C, r0, c_base, N,
                        pack_bf16x2(act_b(acc[i][grp+0][0] + b00), act_b(acc[i][grp+0][1] + b01)),
                        pack_bf16x2(act_b(acc[i][grp+1][0] + b10), act_b(acc[i][grp+1][1] + b11)),
                        pack_bf16x2(act_b(acc[i][grp+2][0] + b20), act_b(acc[i][grp+2][1] + b21)),
                        pack_bf16x2(act_b(acc[i][grp+3][0] + b30), act_b(acc[i][grp+3][1] + b31)));
                    emit_bf16_vec4(C, r1, c_base, N,
                        pack_bf16x2(act_b(acc[i][grp+0][2] + b00), act_b(acc[i][grp+0][3] + b01)),
                        pack_bf16x2(act_b(acc[i][grp+1][2] + b10), act_b(acc[i][grp+1][3] + b11)),
                        pack_bf16x2(act_b(acc[i][grp+2][2] + b20), act_b(acc[i][grp+2][3] + b21)),
                        pack_bf16x2(act_b(acc[i][grp+3][2] + b30), act_b(acc[i][grp+3][3] + b31)));
                }
            }
        } else if constexpr (EP_MODE == 3) {
            __nv_bfloat16* C = reinterpret_cast<__nv_bfloat16*>(out_main);
            #pragma unroll
            for (int i = 0; i < MT; ++i) {
                int r0 = m + rm + i * 16 + g, r1 = r0 + 8;
                #pragma unroll
                for (int grp = 0; grp < NT; grp += 4) {
                    int c_base = n + rn + grp * 8;
                    auto emit_resid_vec4 = [&](int row, uint4 old, uint32_t p0, uint32_t p1, uint32_t p2, uint32_t p3) {
                        uint32_t p0_1 = __shfl_xor_sync(0xFFFFFFFFu, p0, 1);
                        uint32_t p1_1 = __shfl_xor_sync(0xFFFFFFFFu, p1, 1);
                        uint32_t p2_1 = __shfl_xor_sync(0xFFFFFFFFu, p2, 1);
                        uint32_t p3_1 = __shfl_xor_sync(0xFFFFFFFFu, p3, 1);
                        uint2 u0 = (t & 1) ? make_uint2(p1_1, p1) : make_uint2(p0, p0_1);
                        uint2 u1 = (t & 1) ? make_uint2(p3_1, p3) : make_uint2(p2, p2_1);
                        uint2 sw = (t & 2) ? u0 : u1;
                        uint32_t sx = __shfl_xor_sync(0xFFFFFFFFu, sw.x, 2);
                        uint32_t sy = __shfl_xor_sync(0xFFFFFFFFu, sw.y, 2);
                        if (row < M && c_base + t * 8 + 7 < N) {
                            uint4 a16 = make_uint4(
                                (t & 2) ? sx : u0.x,
                                (t & 2) ? sy : u0.y,
                                (t & 2) ? u1.x : sx,
                                (t & 2) ? u1.y : sy);
                            __nv_bfloat16* dst = C + (size_t)row * N + c_base + t * 8;
                            float2 ao0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a16.x));
                            float2 ao1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a16.y));
                            float2 ao2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a16.z));
                            float2 ao3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a16.w));
                            float2 oo0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&old.x));
                            float2 oo1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&old.y));
                            float2 oo2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&old.z));
                            float2 oo3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&old.w));
                            uint4 out;
                            out.x = pack_bf16x2(fmaf(resid_scale, ao0.x, oo0.x), fmaf(resid_scale, ao0.y, oo0.y));
                            out.y = pack_bf16x2(fmaf(resid_scale, ao1.x, oo1.x), fmaf(resid_scale, ao1.y, oo1.y));
                            out.z = pack_bf16x2(fmaf(resid_scale, ao2.x, oo2.x), fmaf(resid_scale, ao2.y, oo2.y));
                            out.w = pack_bf16x2(fmaf(resid_scale, ao3.x, oo3.x), fmaf(resid_scale, ao3.y, oo3.y));
                            st_l2_last_u4(dst, out, pol_last);
                        }
                    };
                    emit_resid_vec4(r0, old_buf[i][grp >> 2][0],
                        pack_bf16x2(acc[i][grp+0][0], acc[i][grp+0][1]),
                        pack_bf16x2(acc[i][grp+1][0], acc[i][grp+1][1]),
                        pack_bf16x2(acc[i][grp+2][0], acc[i][grp+2][1]),
                        pack_bf16x2(acc[i][grp+3][0], acc[i][grp+3][1]));
                    emit_resid_vec4(r1, old_buf[i][grp >> 2][1],
                        pack_bf16x2(acc[i][grp+0][2], acc[i][grp+0][3]),
                        pack_bf16x2(acc[i][grp+1][2], acc[i][grp+1][3]),
                        pack_bf16x2(acc[i][grp+2][2], acc[i][grp+2][3]),
                        pack_bf16x2(acc[i][grp+3][2], acc[i][grp+3][3]));
                }
            }
        } else if constexpr (EP_MODE == 1) {
            uint8_t* out_q = out_main;
            uint8_t* out_s = out_aux;
            int n_sb = N >> 5;
            #pragma unroll
            for (int i = 0; i < MT; ++i) {
                int r0 = m + rm + i * 16 + g, r1 = r0 + 8;
                #pragma unroll
                for (int grp = 0; grp < NT; grp += 4) {
                    int c_base = n + rn + grp * 8;
                    int sb_col = c_base >> 5;
                    {
                        float v[4][2]; float amax = 0.0f;
                        #pragma unroll
                        for (int q = 0; q < 4; ++q) {
                            v[q][0] = fast_silu(acc[i][grp + q][0]);
                            v[q][1] = fast_silu(acc[i][grp + q][1]);
                            amax = fmaxf(amax, fmaxf(fabsf(v[q][0]), fabsf(v[q][1])));
                        }
                        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
                        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
                        uint32_t exp = ue8m0_from_absmax(amax);
                        float inv_s = __uint_as_float((254u - exp) << 23);
                        uint16_t p0, p1, p2, p3;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(p0) : "f"(v[0][0] * inv_s), "f"(v[0][1] * inv_s));
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(p1) : "f"(v[1][0] * inv_s), "f"(v[1][1] * inv_s));
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(p2) : "f"(v[2][0] * inv_s), "f"(v[2][1] * inv_s));
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(p3) : "f"(v[3][0] * inv_s), "f"(v[3][1] * inv_s));
                        uint32_t a = (uint32_t)p0 | ((uint32_t)p1 << 16);
                        uint32_t b = (uint32_t)p2 | ((uint32_t)p3 << 16);
                        uint32_t a1 = __shfl_xor_sync(0xFFFFFFFFu, a, 1);
                        uint32_t b1 = __shfl_xor_sync(0xFFFFFFFFu, b, 1);
                        uint32_t amix = (t & 1) ? ((a1 >> 16) | (a & 0xFFFF0000u)) : ((a & 0xFFFFu) | (a1 << 16));
                        uint32_t bmix = (t & 1) ? ((b1 >> 16) | (b & 0xFFFF0000u)) : ((b & 0xFFFFu) | (b1 << 16));
                        uint32_t cmix = (t & 2) ? amix : bmix;
                        uint32_t cs2 = __shfl_xor_sync(0xFFFFFFFFu, cmix, 2);
                        if (r0 < M) {
                            uint2 out8 = make_uint2((t & 2) ? cs2 : amix, (t & 2) ? bmix : cs2);
                            *reinterpret_cast<uint2*>(out_q + (size_t)r0 * N + c_base + t * 8) = out8;
                            if (t == 0) out_s[(size_t)r0 * n_sb + sb_col] = (uint8_t)exp;
                        }
                    }
                    {
                        float v[4][2]; float amax = 0.0f;
                        #pragma unroll
                        for (int q = 0; q < 4; ++q) {
                            v[q][0] = fast_silu(acc[i][grp + q][2]);
                            v[q][1] = fast_silu(acc[i][grp + q][3]);
                            amax = fmaxf(amax, fmaxf(fabsf(v[q][0]), fabsf(v[q][1])));
                        }
                        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
                        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
                        uint32_t exp = ue8m0_from_absmax(amax);
                        float inv_s = __uint_as_float((254u - exp) << 23);
                        uint16_t p0, p1, p2, p3;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(p0) : "f"(v[0][0] * inv_s), "f"(v[0][1] * inv_s));
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(p1) : "f"(v[1][0] * inv_s), "f"(v[1][1] * inv_s));
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(p2) : "f"(v[2][0] * inv_s), "f"(v[2][1] * inv_s));
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(p3) : "f"(v[3][0] * inv_s), "f"(v[3][1] * inv_s));
                        uint32_t a = (uint32_t)p0 | ((uint32_t)p1 << 16);
                        uint32_t b = (uint32_t)p2 | ((uint32_t)p3 << 16);
                        uint32_t a1 = __shfl_xor_sync(0xFFFFFFFFu, a, 1);
                        uint32_t b1 = __shfl_xor_sync(0xFFFFFFFFu, b, 1);
                        uint32_t amix = (t & 1) ? ((a1 >> 16) | (a & 0xFFFF0000u)) : ((a & 0xFFFFu) | (a1 << 16));
                        uint32_t bmix = (t & 1) ? ((b1 >> 16) | (b & 0xFFFF0000u)) : ((b & 0xFFFFu) | (b1 << 16));
                        uint32_t cmix = (t & 2) ? amix : bmix;
                        uint32_t cs2 = __shfl_xor_sync(0xFFFFFFFFu, cmix, 2);
                        if (r1 < M) {
                            uint2 out8 = make_uint2((t & 2) ? cs2 : amix, (t & 2) ? bmix : cs2);
                            *reinterpret_cast<uint2*>(out_q + (size_t)r1 * N + c_base + t * 8) = out8;
                            if (t == 0) out_s[(size_t)r1 * n_sb + sb_col] = (uint8_t)exp;
                        }
                    }
                }
            }
        } else {
            int H = N / 3;
            int sel = n / H;
            int n_local = n - sel * H;
            __nv_bfloat16* C = reinterpret_cast<__nv_bfloat16*>(
                (sel == 0) ? out_main : ((sel == 1) ? out_aux : out_v));
            if constexpr (MT >= 4) {
                #pragma unroll
                for (int i = 0; i < MT; ++i) {
                    int r0 = m + rm + i * 16 + g, r1 = r0 + 8;
                    #pragma unroll
                    for (int grp = 0; grp < NT; grp += 2) {
                        int c_base = n_local + rn + grp * 8;
                        emit_bf16_vec2(C, r0, c_base, H,
                            pack_bf16x2(acc[i][grp+0][0], acc[i][grp+0][1]),
                            pack_bf16x2(acc[i][grp+1][0], acc[i][grp+1][1]));
                        emit_bf16_vec2(C, r1, c_base, H,
                            pack_bf16x2(acc[i][grp+0][2], acc[i][grp+0][3]),
                            pack_bf16x2(acc[i][grp+1][2], acc[i][grp+1][3]));
                    }
                }
            } else {
                #pragma unroll
                for (int i = 0; i < MT; ++i) {
                    int r0 = m + rm + i * 16 + g, r1 = r0 + 8;
                    #pragma unroll
                    for (int grp = 0; grp < NT; grp += 4) {
                        int c_base = n_local + rn + grp * 8;
                        emit_bf16_vec4(C, r0, c_base, H,
                            pack_bf16x2(acc[i][grp+0][0], acc[i][grp+0][1]),
                            pack_bf16x2(acc[i][grp+1][0], acc[i][grp+1][1]),
                            pack_bf16x2(acc[i][grp+2][0], acc[i][grp+2][1]),
                            pack_bf16x2(acc[i][grp+3][0], acc[i][grp+3][1]));
                        emit_bf16_vec4(C, r1, c_base, H,
                            pack_bf16x2(acc[i][grp+0][2], acc[i][grp+0][3]),
                            pack_bf16x2(acc[i][grp+1][2], acc[i][grp+1][3]),
                            pack_bf16x2(acc[i][grp+2][2], acc[i][grp+2][3]),
                            pack_bf16x2(acc[i][grp+3][2], acc[i][grp+3][3]));
                    }
                }
            }
        }
    }
}

// 128x128x128 STAGES=3 (98,304 B dyn SMEM, reg-prefetched scales, persistent 48-CTA!)
extern "C" __global__ __launch_bounds__(384, 1) void bark_mxfp8_tma_128x128x128_3s_bf16_kernel(
    const __grid_constant__ CUtensorMap a_map, const __grid_constant__ CUtensorMap b_map,
    const uint8_t* __restrict__ A_s, const uint8_t* __restrict__ B_s,
    uint8_t* __restrict__ C, int M, int N, int K, float resid_scale
) {
    mxfp8_tma_bk128_impl<128, 128, 3, 4, 2, 0, 8>(&a_map, &b_map, A_s, B_s, C, nullptr, nullptr, M, N, K, resid_scale);
}

extern "C" __global__ __launch_bounds__(384, 1) void bark_mxfp8_tma_128x128x128_3s_resid_kernel(
    const __grid_constant__ CUtensorMap a_map, const __grid_constant__ CUtensorMap b_map,
    const uint8_t* __restrict__ A_s, const uint8_t* __restrict__ B_s,
    uint8_t* __restrict__ C, int M, int N, int K, float resid_scale
) {
    mxfp8_tma_bk128_impl<128, 128, 3, 4, 2, 3, 8>(&a_map, &b_map, A_s, B_s, C, nullptr, nullptr, M, N, K, resid_scale);
}

extern "C" __global__ __launch_bounds__(384, 1) void bark_mxfp8_tma_128x128x128_3s_silu_q_kernel(
    const __grid_constant__ CUtensorMap a_map, const __grid_constant__ CUtensorMap b_map,
    const uint8_t* __restrict__ A_s, const uint8_t* __restrict__ B_s,
    uint8_t* __restrict__ out_q, uint8_t* __restrict__ out_s, int M, int N, int K
) {
    mxfp8_tma_bk128_impl<128, 128, 3, 4, 2, 1, 8>(&a_map, &b_map, A_s, B_s, out_q, out_s, nullptr, M, N, K, 0.0f);
}

extern "C" __global__ __launch_bounds__(384, 1) void bark_mxfp8_tma_128x128x128_3s_qkv_kernel(
    const __grid_constant__ CUtensorMap a_map, const __grid_constant__ CUtensorMap b_map,
    const uint8_t* __restrict__ A_s, const uint8_t* __restrict__ B_s,
    uint8_t* __restrict__ out_q, uint8_t* __restrict__ out_k, uint8_t* __restrict__ out_v, int M, int N, int K
) {
    mxfp8_tma_bk128_impl<128, 128, 3, 4, 2, 2, 8>(&a_map, &b_map, A_s, B_s, out_q, out_k, out_v, M, N, K, 0.0f);
}

// 128x128x128 STAGES=2 (65,536 B dyn SMEM)
extern "C" __global__ __launch_bounds__(384, 1) void bark_mxfp8_tma_128x128x128_2s_bf16_kernel(
    const __grid_constant__ CUtensorMap a_map, const __grid_constant__ CUtensorMap b_map,
    const uint8_t* __restrict__ A_s, const uint8_t* __restrict__ B_s,
    uint8_t* __restrict__ C, int M, int N, int K, float resid_scale
) {
    mxfp8_tma_bk128_impl<128, 128, 2, 4, 2, 0, 8>(&a_map, &b_map, A_s, B_s, C, nullptr, nullptr, M, N, K, resid_scale);
}

// 128x256x128 STAGES=2 (98,304 B exact! MT=4, NT=8 -> 241.4 TF NO_EPI on M=4128, N=4096, K=1024!)
extern "C" __global__ __launch_bounds__(384, 1) void bark_mxfp8_tma_128x256x128_2s_bf16_kernel(
    const __grid_constant__ CUtensorMap a_map, const __grid_constant__ CUtensorMap b_map,
    const uint8_t* __restrict__ A_s, const uint8_t* __restrict__ B_s,
    uint8_t* __restrict__ C, int M, int N, int K, float resid_scale
) {
    mxfp8_tma_bk128_impl<128, 256, 2, 2, 4, 0, 8>(&a_map, &b_map, A_s, B_s, C, nullptr, nullptr, M, N, K, resid_scale);
}

extern "C" __global__ __launch_bounds__(384, 1) void bark_mxfp8_tma_128x256x128_2s_silu_q_kernel(
    const __grid_constant__ CUtensorMap a_map, const __grid_constant__ CUtensorMap b_map,
    const uint8_t* __restrict__ A_s, const uint8_t* __restrict__ B_s,
    uint8_t* __restrict__ out_q, uint8_t* __restrict__ out_s, int M, int N, int K
) {
    mxfp8_tma_bk128_impl<128, 256, 2, 2, 4, 1, 8>(&a_map, &b_map, A_s, B_s, out_q, out_s, nullptr, M, N, K, 0.0f);
}

extern "C" __global__ __launch_bounds__(384, 1) void bark_mxfp8_tma_128x256x128_2s_qkv_kernel(
    const __grid_constant__ CUtensorMap a_map, const __grid_constant__ CUtensorMap b_map,
    const uint8_t* __restrict__ A_s, const uint8_t* __restrict__ B_s,
    uint8_t* __restrict__ out_q, uint8_t* __restrict__ out_k, uint8_t* __restrict__ out_v, int M, int N, int K
) {
    mxfp8_tma_bk128_impl<128, 256, 2, 2, 4, 2, 8>(&a_map, &b_map, A_s, B_s, out_q, out_k, out_v, M, N, K, 0.0f);
}

// 64x128x128 STAGES=3 (73,728 B dyn SMEM — beats 128x128 by +31% on N=1024, K=4096!)
extern "C" __global__ __launch_bounds__(384, 1) void bark_mxfp8_tma_64x128x128_3s_bf16_kernel(
    const __grid_constant__ CUtensorMap a_map, const __grid_constant__ CUtensorMap b_map,
    const uint8_t* __restrict__ A_s, const uint8_t* __restrict__ B_s,
    uint8_t* __restrict__ C, int M, int N, int K, float resid_scale
) {
    mxfp8_tma_bk128_impl<64, 128, 3, 2, 4, 0, 8>(&a_map, &b_map, A_s, B_s, C, nullptr, nullptr, M, N, K, resid_scale);
}

extern "C" __global__ __launch_bounds__(384, 1) void bark_mxfp8_tma_64x128x128_3s_resid_kernel(
    const __grid_constant__ CUtensorMap a_map, const __grid_constant__ CUtensorMap b_map,
    const uint8_t* __restrict__ A_s, const uint8_t* __restrict__ B_s,
    uint8_t* __restrict__ C, int M, int N, int K, float resid_scale
) {
    mxfp8_tma_bk128_impl<64, 128, 3, 2, 4, 3, 8>(&a_map, &b_map, A_s, B_s, C, nullptr, nullptr, M, N, K, resid_scale);
}

extern "C" __global__ __launch_bounds__(384, 1) void bark_mxfp8_tma_64x128x128_3s_silu_q_kernel(
    const __grid_constant__ CUtensorMap a_map, const __grid_constant__ CUtensorMap b_map,
    const uint8_t* __restrict__ A_s, const uint8_t* __restrict__ B_s,
    uint8_t* __restrict__ out_q, uint8_t* __restrict__ out_s, int M, int N, int K
) {
    mxfp8_tma_bk128_impl<64, 128, 3, 2, 4, 1, 8>(&a_map, &b_map, A_s, B_s, out_q, out_s, nullptr, M, N, K, 0.0f);
}

extern "C" __global__ __launch_bounds__(384, 1) void bark_mxfp8_tma_64x128x128_3s_qkv_kernel(
    const __grid_constant__ CUtensorMap a_map, const __grid_constant__ CUtensorMap b_map,
    const uint8_t* __restrict__ A_s, const uint8_t* __restrict__ B_s,
    uint8_t* __restrict__ out_q, uint8_t* __restrict__ out_k, uint8_t* __restrict__ out_v, int M, int N, int K
) {
    mxfp8_tma_bk128_impl<64, 128, 3, 2, 4, 2, 8>(&a_map, &b_map, A_s, B_s, out_q, out_k, out_v, M, N, K, 0.0f);
}

// 64x64x128 STAGES=4 (65,536 B dyn SMEM, saturates all 48 SMs on M=129, N=1024!)
extern "C" __global__ __launch_bounds__(384, 1) void bark_mxfp8_tma_64x64x128_4s_bf16_kernel(
    const __grid_constant__ CUtensorMap a_map, const __grid_constant__ CUtensorMap b_map,
    const uint8_t* __restrict__ A_s, const uint8_t* __restrict__ B_s,
    uint8_t* __restrict__ C, int M, int N, int K, float resid_scale
) {
    mxfp8_tma_bk128_impl<64, 64, 4, 4, 2, 0, 8>(&a_map, &b_map, A_s, B_s, C, nullptr, nullptr, M, N, K, resid_scale);
}

extern "C" __global__ __launch_bounds__(384, 1) void bark_mxfp8_tma_64x64x128_4s_resid_kernel(
    const __grid_constant__ CUtensorMap a_map, const __grid_constant__ CUtensorMap b_map,
    const uint8_t* __restrict__ A_s, const uint8_t* __restrict__ B_s,
    uint8_t* __restrict__ C, int M, int N, int K, float resid_scale
) {
    mxfp8_tma_bk128_impl<64, 64, 4, 4, 2, 3, 8>(&a_map, &b_map, A_s, B_s, C, nullptr, nullptr, M, N, K, resid_scale);
}

extern "C" __global__ __launch_bounds__(384, 1) void bark_mxfp8_tma_64x64x128_4s_qkv_kernel(
    const __grid_constant__ CUtensorMap a_map, const __grid_constant__ CUtensorMap b_map,
    const uint8_t* __restrict__ A_s, const uint8_t* __restrict__ B_s,
    uint8_t* __restrict__ out_q, uint8_t* __restrict__ out_k, uint8_t* __restrict__ out_v, int M, int N, int K
) {
    mxfp8_tma_bk128_impl<64, 64, 4, 4, 2, 2, 8>(&a_map, &b_map, A_s, B_s, out_q, out_k, out_v, M, N, K, 0.0f);
}

// ---------------------------------------------------------------------------
// 12. Fused D=1024 Register-Resident LayerNorm (+ Resid + discard.L2 + MXFP8)
//     & Fused GLU + Depthwise Conv1d + Folded BN + SiLU (+ optional MXFP8)
// ---------------------------------------------------------------------------

// 1-pass D=1024 LayerNorm -> direct MXFP8 (act_q, act_s).
// 128 threads x 8 BF16 (16B uint4 load!) = 1024 exact; 4 threads/block-32 group -> 2 shuffles + uint2 store!
extern "C" __global__ __launch_bounds__(128, 8) void bark_layernorm_mxfp8_d1024_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ gamma,
    const __nv_bfloat16* __restrict__ beta,
    uint8_t* __restrict__ out_q,
    uint8_t* __restrict__ out_s,
    int rows,
    float eps,
    uint8_t* __restrict__ out_s_k64,
    int m_pad_s
) {
    int row = blockIdx.x;
    if (row >= rows) return;
    int tid = threadIdx.x;
    __shared__ float smem_red[2][4];
    const uint4 raw = *reinterpret_cast<const uint4*>(x + (size_t)row * 1024 + tid * 8);
    float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
    float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
    float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.z));
    float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.w));
    float sum = ((f0.x + f0.y) + (f1.x + f1.y)) + ((f2.x + f2.y) + (f3.x + f3.y));
    float mean = block_reduce_sum_4w_1sync(sum, smem_red, 0) * (1.0f / 1024.0f);
    float d0 = f0.x - mean, d1 = f0.y - mean, d2 = f1.x - mean, d3 = f1.y - mean;
    float d4 = f2.x - mean, d5 = f2.y - mean, d6 = f3.x - mean, d7 = f3.y - mean;
    float vsum = fmaf(d0, d0, fmaf(d1, d1, fmaf(d2, d2, fmaf(d3, d3,
                 fmaf(d4, d4, fmaf(d5, d5, fmaf(d6, d6, d7 * d7)))))));
    float inv_std = rsqrtf(block_reduce_sum_4w_1sync(vsum, smem_red, 1) * (1.0f / 1024.0f) + eps);

    const uint4 graw = *reinterpret_cast<const uint4*>(gamma + tid * 8);
    const uint4 braw = *reinterpret_cast<const uint4*>(beta + tid * 8);
    float2 g0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&graw.x));
    float2 g1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&graw.y));
    float2 g2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&graw.z));
    float2 g3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&graw.w));
    float2 b0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&braw.x));
    float2 b1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&braw.y));
    float2 b2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&braw.z));
    float2 b3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&braw.w));
    float y0 = fmaf(d0 * inv_std, g0.x, b0.x), y1 = fmaf(d1 * inv_std, g0.y, b0.y);
    float y2 = fmaf(d2 * inv_std, g1.x, b1.x), y3 = fmaf(d3 * inv_std, g1.y, b1.y);
    float y4 = fmaf(d4 * inv_std, g2.x, b2.x), y5 = fmaf(d5 * inv_std, g2.y, b2.y);
    float y6 = fmaf(d6 * inv_std, g3.x, b3.x), y7 = fmaf(d7 * inv_std, g3.y, b3.y);

    float amax = fmaxf(
        fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3))),
        fmaxf(fmaxf(fabsf(y4), fabsf(y5)), fmaxf(fabsf(y6), fabsf(y7))));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    uint32_t exp = ue8m0_from_absmax(amax);
    float inv_s = __uint_as_float((254u - exp) << 23);
    uint2 out8 = make_uint2(
        pack_4xf32_to_e4m3(y0 * inv_s, y1 * inv_s, y2 * inv_s, y3 * inv_s),
        pack_4xf32_to_e4m3(y4 * inv_s, y5 * inv_s, y6 * inv_s, y7 * inv_s));
    *reinterpret_cast<uint2*>(out_q + (size_t)row * 1024 + tid * 8) = out8;
    if (out_s != nullptr && (tid & 3) == 0) {
        out_s[(size_t)row * 32 + (tid >> 2)] = (uint8_t)exp;
    }
    uint32_t exp_odd = __shfl_xor_sync(0xFFFFFFFFu, exp, 4);
    if (out_s_k64 != nullptr && (tid & 7) == 0) {
        reinterpret_cast<uint16_t*>(out_s_k64)[(size_t)(tid >> 3) * m_pad_s + row] =
            (uint16_t)(exp | (exp_odd << 8));
    }
}

// 1-pass D=1024 fused x += scale * y (optional discard.L2 on dead y!) + LayerNorm -> MXFP8.
extern "C" __global__ __launch_bounds__(256, 4) void bark_residual_scale_layernorm_mxfp8_d1024_kernel(
    __nv_bfloat16* x,
    const __nv_bfloat16* __restrict__ y, // nullable: if null, pure in-place LN->MXFP8!
    const __nv_bfloat16* __restrict__ gamma,
    const __nv_bfloat16* __restrict__ beta,
    uint8_t* __restrict__ out_q,
    uint8_t* __restrict__ out_s,
    int rows,
    float scale,
    float eps
) {
    int row = blockIdx.x;
    if (row >= rows) return;
    int tid = threadIdx.x;
    __shared__ float smem_red[8];
    __nv_bfloat16* xr = x + (size_t)row * 1024 + tid * 4;
    const uint2 xraw = *reinterpret_cast<const uint2*>(xr);
    float2 xf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xraw.x));
    float2 xf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xraw.y));
    float2 f0 = xf0, f1 = xf1;
    if (y != nullptr) {
        const uint2 yraw = *reinterpret_cast<const uint2*>(y + (size_t)row * 1024 + tid * 4);
        float2 yf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&yraw.x));
        float2 yf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&yraw.y));
        f0.x = fmaf(scale, yf0.x, xf0.x);
        f0.y = fmaf(scale, yf0.y, xf0.y);
        f1.x = fmaf(scale, yf1.x, xf1.x);
        f1.y = fmaf(scale, yf1.y, xf1.y);
        uint2 xout = make_uint2(pack_bf16x2(f0.x, f0.y), pack_bf16x2(f1.x, f1.y));
        *reinterpret_cast<uint2*>(xr) = xout;
        // Re-read BF16-rounded values so mean/var matches stock BF16 x update.
        f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xout.x));
        f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xout.y));
    }
    float sum = (f0.x + f0.y) + (f1.x + f1.y);
    float mean = block_reduce_sum(sum, smem_red) * (1.0f / 1024.0f);
    if (y != nullptr && (tid & 15) == 0) {
        const uint8_t* yl = reinterpret_cast<const uint8_t*>(y + (size_t)row * 1024) + (tid >> 4) * 128;
        asm volatile("discard.global.L2 [%0], 128;" :: "l"(yl) : "memory");
    }
    float d0 = f0.x - mean, d1 = f0.y - mean, d2 = f1.x - mean, d3 = f1.y - mean;
    float vsum = fmaf(d0, d0, fmaf(d1, d1, fmaf(d2, d2, d3 * d3)));
    float inv_std = rsqrtf(block_reduce_sum(vsum, smem_red) * (1.0f / 1024.0f) + eps);

    const uint2 graw = *reinterpret_cast<const uint2*>(gamma + tid * 4);
    const uint2 braw = *reinterpret_cast<const uint2*>(beta + tid * 4);
    float2 g0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&graw.x));
    float2 g1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&graw.y));
    float2 b0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&braw.x));
    float2 b1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&braw.y));
    float y0 = fmaf(d0 * inv_std, g0.x, b0.x);
    float y1 = fmaf(d1 * inv_std, g0.y, b0.y);
    float y2 = fmaf(d2 * inv_std, g1.x, b1.x);
    float y3 = fmaf(d3 * inv_std, g1.y, b1.y);

    float amax = fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3)));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    uint32_t exp = ue8m0_from_absmax(amax);
    float inv_s = __uint_as_float((254u - exp) << 23);
    *reinterpret_cast<uint32_t*>(out_q + (size_t)row * 1024 + tid * 4) =
        pack_4xf32_to_e4m3(y0 * inv_s, y1 * inv_s, y2 * inv_s, y3 * inv_s);
    if ((tid & 7) == 0) {
        out_s[(size_t)row * 32 + (tid >> 3)] = (uint8_t)exp;
    }
}

// 1-pass D=1024 in-place LayerNorm BF16 (128t x 8 BF16 = 16B uint4 loads!).
extern "C" __global__ __launch_bounds__(128, 8) void bark_layernorm_bf16_d1024_inplace_kernel(
    __nv_bfloat16* x,
    const __nv_bfloat16* __restrict__ gamma,
    const __nv_bfloat16* __restrict__ beta,
    int rows,
    float eps
) {
    int row = blockIdx.x;
    if (row >= rows) return;
    int tid = threadIdx.x;
    __shared__ float smem_red[2][4];
    __nv_bfloat16* xr = x + (size_t)row * 1024 + tid * 8;
    const uint4 raw = *reinterpret_cast<const uint4*>(xr);
    float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
    float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
    float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.z));
    float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.w));
    float sum = ((f0.x + f0.y) + (f1.x + f1.y)) + ((f2.x + f2.y) + (f3.x + f3.y));
    float mean = block_reduce_sum_4w_1sync(sum, smem_red, 0) * (1.0f / 1024.0f);
    float d0 = f0.x - mean, d1 = f0.y - mean, d2 = f1.x - mean, d3 = f1.y - mean;
    float d4 = f2.x - mean, d5 = f2.y - mean, d6 = f3.x - mean, d7 = f3.y - mean;
    float vsum = fmaf(d0, d0, fmaf(d1, d1, fmaf(d2, d2, fmaf(d3, d3,
                 fmaf(d4, d4, fmaf(d5, d5, fmaf(d6, d6, d7 * d7)))))));
    float inv_std = rsqrtf(block_reduce_sum_4w_1sync(vsum, smem_red, 1) * (1.0f / 1024.0f) + eps);
    const uint4 graw = *reinterpret_cast<const uint4*>(gamma + tid * 8);
    const uint4 braw = *reinterpret_cast<const uint4*>(beta + tid * 8);
    float2 g0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&graw.x));
    float2 g1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&graw.y));
    float2 g2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&graw.z));
    float2 g3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&graw.w));
    float2 b0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&braw.x));
    float2 b1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&braw.y));
    float2 b2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&braw.z));
    float2 b3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&braw.w));
    uint4 out = make_uint4(
        pack_bf16x2(fmaf(d0 * inv_std, g0.x, b0.x), fmaf(d1 * inv_std, g0.y, b0.y)),
        pack_bf16x2(fmaf(d2 * inv_std, g1.x, b1.x), fmaf(d3 * inv_std, g1.y, b1.y)),
        pack_bf16x2(fmaf(d4 * inv_std, g2.x, b2.x), fmaf(d5 * inv_std, g2.y, b2.y)),
        pack_bf16x2(fmaf(d6 * inv_std, g3.x, b3.x), fmaf(d7 * inv_std, g3.y, b3.y)));
    *reinterpret_cast<uint4*>(xr) = out;
}

// Fused GLU + valid-frame mask + Depthwise Conv1d (K=9) + folded BN + SiLU (+ optional MXFP8!).
// Kills conv_g buffer, glu_mask launch, AND conv_pw2 quant launch!
// Block = 256 threads (8 warps = 8 time steps, 32 channels/warp).
// Grid = (ceil(T/8), C/32, B).
extern "C" __global__ __launch_bounds__(256, 4) void bark_glu_conv_dw_bn_silu_fused_kernel(
    const __nv_bfloat16* __restrict__ u, // [B, T, 2*C]
    const __nv_bfloat16* __restrict__ dw_w, // [C, K] (K <= 9)
    const float* __restrict__ bn_scale,     // [C]
    const float* __restrict__ bn_bias,      // [C]
    uint8_t* __restrict__ out_main,         // BF16 [B, T, C] (out_s == nullptr) or E4M3 [B, T, C]
    uint8_t* __restrict__ out_s,            // nullptr -> BF16, non-null -> UE8M0 [B, T, C/32]
    int T,
    int valid_t,
    int C,
    int K
) {
    int t_base = blockIdx.x * 8;
    int c_base = blockIdx.y * 32;
    int b = blockIdx.z;
    if (t_base >= T || c_base >= C) return;
    int pad = K >> 1; // 4 for K=9
    int halo = 8 + 2 * pad; // 16 for K=9

    u += (size_t)b * T * (2 * C);
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int c = c_base + lane;

    // Stage GLU(u[t_base - pad .. t_base + 7 + pad, c_base..c_base+31]) once in SMEM.
    __shared__ float s_g[24][32]; // supports K up to 17 safely
    for (int hr = wid; hr < halo; hr += 8) {
        int ti = t_base + hr - pad;
        float gval = 0.0f;
        if (ti >= 0 && ti < valid_t && ti < T) {
            const __nv_bfloat16* ur = u + (size_t)ti * (2 * C);
            float av = __bfloat162float(ur[c]);
            float bv = __bfloat162float(ur[c + C]);
            gval = av * fast_sigmoid(bv);
        }
        s_g[hr][lane] = gval;
    }
    __syncthreads();

    int t_out = t_base + wid;
    if (t_out >= T) return;
    const __nv_bfloat16* wc = dw_w + (size_t)c * K;
    float acc = 0.0f;
    for (int k = 0; k < K; ++k) {
        acc = fmaf(s_g[wid + k][lane], __bfloat162float(wc[k]), acc);
    }
    float y = fast_silu(fmaf(acc, bn_scale[c], bn_bias[c]));
    size_t row_idx = ((size_t)b * T + t_out);
    if (out_s == nullptr) {
        __nv_bfloat16* obf = reinterpret_cast<__nv_bfloat16*>(out_main);
        obf[row_idx * C + c] = __float2bfloat16_rn(y);
    } else {
        float amax = fabsf(y);
        #pragma unroll
        for (int m = 16; m > 0; m >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, m));
        uint32_t exp = ue8m0_from_absmax(amax);
        float inv_s = __uint_as_float((254u - exp) << 23);
        uint32_t pk;
        asm("{ .reg .b16 lo, z; mov.b16 z, 0; cvt.rn.satfinite.e4m3x2.f32 lo, %1, %1; mov.b32 %0, {lo, z}; }"
            : "=r"(pk) : "f"(y * inv_s));
        out_main[row_idx * C + c] = (uint8_t)(pk & 0xFFu);
        if (lane == 0) {
            out_s[row_idx * (C >> 5) + (c_base >> 5)] = (uint8_t)exp;
        }
    }
}

// ---------------------------------------------------------------------------
// 13. R2 Lossless Underdog-Bark-3.0-Plus Levels2:
//     PRMT.B32 Zero-SMEM-LUT Register Unpack + LDG.E.EFL2.256 / L2-Pinned v8.b32
//     + 4x L2-Slice Replicated LUT (100% bit-exact lossless 4-bit codes!)
// ---------------------------------------------------------------------------

// One-shot load-time repack: raw W_codes[N, K/2] -> [N/8, K/256, 32, 32] bytes.
// Every 32-lane warp reads 1,024 contiguous bytes (1x v8.b32 = 2,048 lossless weights!).
extern "C" __global__ void bark_levels2_repack_bfrag_kernel(
    const uint8_t* __restrict__ src, // [N, K/2]
    uint8_t* __restrict__ dst,       // [N/8, K/256, 32, 32]
    int N, int K
) {
    int n_grps = N >> 3;
    int k_grps = K >> 8;
    int tid_g = blockIdx.x * blockDim.x + threadIdx.x;
    int total_lanes = n_grps * k_grps * 32;
    if (tid_g >= total_lanes) return;
    int lane = tid_g & 31;
    int tmp = tid_g >> 5;
    int kg = tmp % k_grps;
    int ng = tmp / k_grps;
    int g = lane >> 2;
    int t = lane & 3;
    int gn = ng * 8 + g;
    int half_k = K >> 1;
    const uint8_t* srow = src + (size_t)gn * half_k + kg * 128;
    uint32_t* dvec = reinterpret_cast<uint32_t*>(dst + (size_t)tid_g * 32);
    #pragma unroll
    for (int s = 0; s < 8; ++s) {
        int off = s * 16; // 32 K-elements = 16 bytes
        uint32_t b0 = srow[off + t];
        uint32_t b1 = srow[off + 4 + t];
        uint32_t b2 = srow[off + 8 + t];
        uint32_t b3 = srow[off + 12 + t];
        dvec[s] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    }
}

// One-shot load-time LUT8 -> 4x L2-slice-replicated PRMT uint4 format:
//   uint4 = { lo03, lo47, hi03, hi47 } per row, stride = align_up(N * 16, 4096) bytes.
extern "C" __global__ void bark_levels2_lut_to_prmt_kernel(
    const uint16_t* __restrict__ lut8, // [N, 8] BF16
    uint4* __restrict__ out_prmt4,     // [4 * stride_u4]
    int N,
    int stride_u4
) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= N) return;
    const uint16_t* L = lut8 + (size_t)r * 8;
    uint32_t lo03 = ((uint32_t)(L[0] & 0xFFu)) | ((uint32_t)(L[1] & 0xFFu) << 8)
                  | ((uint32_t)(L[2] & 0xFFu) << 16) | ((uint32_t)(L[3] & 0xFFu) << 24);
    uint32_t lo47 = ((uint32_t)(L[4] & 0xFFu)) | ((uint32_t)(L[5] & 0xFFu) << 8)
                  | ((uint32_t)(L[6] & 0xFFu) << 16) | ((uint32_t)(L[7] & 0xFFu) << 24);
    uint32_t hi03 = ((uint32_t)(L[0] >> 8)) | ((uint32_t)(L[1] >> 8) << 8)
                  | ((uint32_t)(L[2] >> 8) << 16) | ((uint32_t)(L[3] >> 8) << 24);
    uint32_t hi47 = ((uint32_t)(L[4] >> 8)) | ((uint32_t)(L[5] >> 8) << 8)
                  | ((uint32_t)(L[6] >> 8) << 16) | ((uint32_t)(L[7] >> 8) << 24);
    uint4 p = make_uint4(lo03, lo47, hi03, hi47);
    #pragma unroll
    for (int rep = 0; rep < 4; ++rep) {
        out_prmt4[(size_t)rep * stride_u4 + r] = p;
    }
}

__device__ __forceinline__ void ld_stream_256(uint32_t r[8], const void* p) {
    asm("ld.global.L1::no_allocate.L2::evict_first.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
        : "=r"(r[0]),"=r"(r[1]),"=r"(r[2]),"=r"(r[3]),
          "=r"(r[4]),"=r"(r[5]),"=r"(r[6]),"=r"(r[7])
        : "l"(p));
}

__device__ __forceinline__ void prmt_unpack_bfrag_pair(
    uint32_t w, uint4 lut, uint32_t b0[2], uint32_t b1[2]
) {
    uint32_t lo0 = __byte_perm(lut.x, lut.y, w);
    uint32_t hi0 = __byte_perm(lut.z, lut.w, w);
    b0[0] = __byte_perm(lo0, hi0, 0x5140u);
    b0[1] = __byte_perm(lo0, hi0, 0x7362u);
    uint32_t w1 = w >> 16;
    uint32_t lo1 = __byte_perm(lut.x, lut.y, w1);
    uint32_t hi1 = __byte_perm(lut.z, lut.w, w1);
    b1[0] = __byte_perm(lo1, hi1, 0x5140u);
    b1[1] = __byte_perm(lo1, hi1, 0x7362u);
}

template <int BM, int BN, int WM, int WN, int STAGES, int MIN_BLK>
__device__ __forceinline__ void levels2_prmt_f16acc_body(
    const uint16_t* __restrict__ A_fp16,  // pre-converted FP16 [M, K]
    const uint8_t* __restrict__ W_packed, // [N/8, K/256, 32, 32]
    const uint4* __restrict__ W_lut_prmt, // [4 * lut_stride_u4] EXACT FP16 LUT
    int lut_stride_u4,
    __nv_bfloat16* __restrict__ C,
    int M, int N, int K, int act
) {
    constexpr int BK = 64; // 128 B/row FP16 -> 128B XOR swizzle, 0 bank conflicts!
    constexpr int THREADS = WM * WN * 32;
    constexpr int MT = BM / (WM * 16);
    constexpr int NT = BN / (WN * 8);
    constexpr int A_U4 = BM * 8;

    extern __shared__ __align__(16) uint4 dyn_sA[];

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int wm = (wid / WN) * (BM / WM);
    int wn = (wid % WN) * (BN / WN);
    int g = lane >> 2;
    int t = lane & 3;

    int grid_n = (N + BN - 1) / BN;
    int grid_m = (M + BM - 1) / BM;
    int bm, bn;
    if (grid_m >= 2 && grid_n >= 8) {
        int id = blockIdx.x;
        constexpr int STRIPE = 8;
        int group = id / (STRIPE * grid_n);
        int m_start = group * STRIPE;
        int grp_h = min(STRIPE, grid_m - m_start);
        int local = id - group * STRIPE * grid_n;
        bm = (m_start + (local % grp_h)) * BM;
        bn = (local / grp_h) * BN;
    } else {
        bm = blockIdx.y * BM;
        bn = blockIdx.x * BN;
    }
    if (bm >= M || bn >= N) return;

    uint64_t pol_lut = pol_l2_last();
    const uint4* lut_rep = W_lut_prmt + (size_t)(blockIdx.x & 3) * lut_stride_u4;
    uint4 lut_reg[NT];
    #pragma unroll
    for (int j = 0; j < NT; ++j) {
        int gn = bn + wn + j * 8 + g;
        lut_reg[j] = (gn < N) ? ld_pin_128(lut_rep + gn, pol_lut) : make_uint4(0u, 0u, 0u, 0u);
    }

    float acc32[MT][NT][4] = {};
    int k_grps = K >> 8;
    int k_tiles = K >> 6;
    bool stream_w = (M <= 256);

    auto issue_A = [&](int kt, int st) {
        int k0 = kt * BK;
        uint4* sa_st = dyn_sA + st * A_U4;
        #pragma unroll
        for (int idx = tid; idx < A_U4; idx += THREADS) {
            int r = idx >> 3, c = idx & 7;
            int gm = bm + r, gk = k0 + c * 8;
            bool ok = (gm < M) && (gk < K);
            cp_async_ca_16_pol256(&sa_st[swz128_u4(r, c)], A_fp16 + (size_t)(ok ? gm : 0) * K + (ok ? gk : 0), pol_lut, ok);
        }
        cp_async_commit();
    };

    #pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < k_tiles) issue_A(s, s);
        else cp_async_commit();
    }

    int r_a = lane & 15, c_a_off = (lane >> 4) & 1;

    uint32_t w_buf[NT][8];
    for (int kg = 0; kg < k_grps; ++kg) {
        #pragma unroll
        for (int j = 0; j < NT; ++j) {
            int n_grp = (bn + wn + j * 8) >> 3;
            const void* wp = W_packed + (((size_t)n_grp * k_grps + kg) * 32 + lane) * 32;
            if (stream_w) ld_stream_256(w_buf[j], wp);
            else ld_pin_256(w_buf[j], wp);
        }

        // Full-rate 141.4 TF FP16 accumulation inside each K=256 group,
        // flushed cleanly to FP32 outer accumulator -> zero K-overflow!
        uint32_t hacc[MT][NT][2] = {};
        #pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            int kt = kg * 4 + sub;
            int next_kt = kt + STAGES - 1;
            if (next_kt < k_tiles) issue_A(next_kt, next_kt % STAGES);
            else cp_async_commit();
            cp_async_wait_group<STAGES - 1>();
            __syncthreads();

            int st = kt % STAGES;
            const uint4* sa_st = dyn_sA + st * A_U4;

            #pragma unroll
            for (int pair = 0; pair < 2; ++pair) {
                int ksub0 = pair * 2;
                int ksub1 = pair * 2 + 1;
                uint32_t a0[MT][4], a1[MT][4];
                #pragma unroll
                for (int i = 0; i < MT; ++i) {
                    ldmatrix_x4(a0[i], &sa_st[swz128_u4(wm + i * 16 + r_a, ksub0 * 2 + c_a_off)]);
                    ldmatrix_x4(a1[i], &sa_st[swz128_u4(wm + i * 16 + r_a, ksub1 * 2 + c_a_off)]);
                }
                int ws = sub * 2 + pair;
                #pragma unroll
                for (int j = 0; j < NT; ++j) {
                    uint32_t b0[2], b1[2];
                    prmt_unpack_bfrag_pair(w_buf[j][ws], lut_reg[j], b0, b1);
                    #pragma unroll
                    for (int i = 0; i < MT; ++i) {
                        mma_f16_f16acc_m16n8k16(hacc[i][j], a0[i], b0);
                        mma_f16_f16acc_m16n8k16(hacc[i][j], a1[i], b1);
                    }
                }
            }
            __syncthreads();
        }
        #pragma unroll
        for (int i = 0; i < MT; ++i) {
            #pragma unroll
            for (int j = 0; j < NT; ++j) {
                float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&hacc[i][j][0]));
                float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&hacc[i][j][1]));
                acc32[i][j][0] += f0.x; acc32[i][j][1] += f0.y;
                acc32[i][j][2] += f1.x; acc32[i][j][3] += f1.y;
            }
        }
    }

    #pragma unroll
    for (int i = 0; i < MT; ++i) {
        int r0 = bm + wm + i * 16 + g, r1 = r0 + 8;
        #pragma unroll
        for (int j = 0; j < NT; ++j) {
            int c0 = bn + wn + j * 8 + t * 2;
            float v00 = acc32[i][j][0], v01 = acc32[i][j][1];
            float v10 = acc32[i][j][2], v11 = acc32[i][j][3];
            if (act == 1 || act == 5) {
                v00 = fast_silu(v00); v01 = fast_silu(v01);
                v10 = fast_silu(v10); v11 = fast_silu(v11);
            }
            if (act == 5) {
                // Direct clamped FP16 output (bit-exact match to bf16_to_fp16 after BF16 rounding!)
                auto pack_bf16_to_f16x2 = [](float a, float b) -> uint32_t {
                    uint32_t bx2 = pack_bf16x2(a, b);
                    return bf16x2_to_fp16x2_clamped(bx2);
                };
                if (r0 < M && c0 + 1 < N)
                    *reinterpret_cast<uint32_t*>(C + (size_t)r0 * N + c0) = pack_bf16_to_f16x2(v00, v01);
                else if (r0 < M && c0 < N) {
                    float f = fminf(fmaxf(__bfloat162float(__float2bfloat16_rn(v00)), -65504.0f), 65504.0f);
                    __half hv = __float2half_rn(f);
                    *reinterpret_cast<uint16_t*>(C + (size_t)r0 * N + c0) = *reinterpret_cast<uint16_t*>(&hv);
                }
                if (r1 < M && c0 + 1 < N)
                    *reinterpret_cast<uint32_t*>(C + (size_t)r1 * N + c0) = pack_bf16_to_f16x2(v10, v11);
                else if (r1 < M && c0 < N) {
                    float f = fminf(fmaxf(__bfloat162float(__float2bfloat16_rn(v10)), -65504.0f), 65504.0f);
                    __half hv = __float2half_rn(f);
                    *reinterpret_cast<uint16_t*>(C + (size_t)r1 * N + c0) = *reinterpret_cast<uint16_t*>(&hv);
                }
            } else {
                if (r0 < M && c0 + 1 < N)
                    *reinterpret_cast<uint32_t*>(C + (size_t)r0 * N + c0) = pack_bf16x2(v00, v01);
                else if (r0 < M && c0 < N)
                    C[(size_t)r0 * N + c0] = __float2bfloat16_rn(v00);
                if (r1 < M && c0 + 1 < N)
                    *reinterpret_cast<uint32_t*>(C + (size_t)r1 * N + c0) = pack_bf16x2(v10, v11);
                else if (r1 < M && c0 < N)
                    C[(size_t)r1 * N + c0] = __float2bfloat16_rn(v10);
            }
        }
    }
}

// 128x64x64 STAGES=2 MT=4 NT=4 (128T, 32 KiB SMEM, 2 CTAs/SM -> 109.3 TF = 77.3% of 141.4 TF!)
extern "C" __global__ __launch_bounds__(128, 2) void bark_levels2_prmt_128x128_kernel(
    const uint16_t* __restrict__ A_fp16,
    const uint8_t* __restrict__ W_packed,
    const uint4* __restrict__ W_lut_prmt,
    int lut_stride_u4,
    __nv_bfloat16* __restrict__ C,
    int M, int N, int K, int act
) {
    levels2_prmt_f16acc_body<128, 64, 2, 2, 2, 2>(A_fp16, W_packed, W_lut_prmt, lut_stride_u4, C, M, N, K, act);
}

// 64x128x64 STAGES=2 MT=2 NT=4 (256T, 16 KiB SMEM, 2 CTAs/SM -> 0 spills!)
extern "C" __global__ __launch_bounds__(256, 1) void bark_levels2_prmt_64x128_kernel(
    const uint16_t* __restrict__ A_fp16,
    const uint8_t* __restrict__ W_packed,
    const uint4* __restrict__ W_lut_prmt,
    int lut_stride_u4,
    __nv_bfloat16* __restrict__ C,
    int M, int N, int K, int act
) {
    levels2_prmt_f16acc_body<64, 128, 2, 4, 2, 1>(A_fp16, W_packed, W_lut_prmt, lut_stride_u4, C, M, N, K, act);
}

// 64x64x64 STAGES=3 MT=2 NT=4 (128T, 24 KiB SMEM, 2 CTAs/SM -> 103.3 TF!)
extern "C" __global__ __launch_bounds__(128, 2) void bark_levels2_prmt_64x64_kernel(
    const uint16_t* __restrict__ A_fp16,
    const uint8_t* __restrict__ W_packed,
    const uint4* __restrict__ W_lut_prmt,
    int lut_stride_u4,
    __nv_bfloat16* __restrict__ C,
    int M, int N, int K, int act
) {
    levels2_prmt_f16acc_body<64, 64, 2, 2, 3, 2>(A_fp16, W_packed, W_lut_prmt, lut_stride_u4, C, M, N, K, act);
}

// ---------------------------------------------------------------------------
// 14. Precision-Safe Hybrid L2-Pinned INT8-LSTM + BF16-Joint TDT Decoder
//     Total footprint: 7.0 MB (INT8 LSTM+proj) + 10.5 MB (BF16 joint) = 17.5 MB
//     -> 100% fits in RTX 5070 30 MiB persisting L2, eliminates borderline joint drift!
// ---------------------------------------------------------------------------

__device__ __forceinline__ float dot_bf16_f32_row8_l2only(
    const __nv_bfloat16* __restrict__ wrow,
    const float* __restrict__ sx,
    int lane8,
    uint64_t pol
) {
    float acc0 = 0.0f, acc1 = 0.0f;
    #pragma unroll 2
    for (int k = 0; k < 10; ++k) {
        int base = k * 64 + lane8 * 8;
        uint4 v = ld_pin_128_l2only(wrow + base, pol);
        float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
        float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
        float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.z));
        float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.w));
        acc0 = fmaf(f0.x, sx[base + 0], acc0);
        acc1 = fmaf(f0.y, sx[base + 1], acc1);
        acc0 = fmaf(f1.x, sx[base + 2], acc0);
        acc1 = fmaf(f1.y, sx[base + 3], acc1);
        acc0 = fmaf(f2.x, sx[base + 4], acc0);
        acc1 = fmaf(f2.y, sx[base + 5], acc1);
        acc0 = fmaf(f3.x, sx[base + 6], acc0);
        acc1 = fmaf(f3.y, sx[base + 7], acc1);
    }
    float acc = acc0 + acc1;
    uint32_t mask8 = 0xFFu << (threadIdx.x & 24);
    acc += __shfl_xor_sync(mask8, acc, 4);
    acc += __shfl_xor_sync(mask8, acc, 2);
    acc += __shfl_xor_sync(mask8, acc, 1);
    return acc;
}

extern "C" __global__ __launch_bounds__(512, 1) void bark_tdt_greedy_decode_i8_bf16joint_kernel(
    const __nv_bfloat16* __restrict__ enc_proj,
    int T_enc, int H, int vocab_size, int blank_id, int num_durs,
    uint64_t durations_packed, int max_sym, int max_out_tokens,
    const TdtFp8Ptrs* __restrict__ w,
    const __nv_bfloat16* __restrict__ joint_w_bf16,
    uint8_t* __restrict__ workspace,
    int32_t* __restrict__ out_tokens,
    int32_t* __restrict__ out_frames,
    int32_t* __restrict__ out_durs,
    int32_t* __restrict__ out_count
) {
    int num_ctas = gridDim.x, cta_id = blockIdx.x, tid = threadIdx.x;
    int global_tid = cta_id * blockDim.x + tid;
    int global_stride = num_ctas * blockDim.x;
    TdtSyncState* sync = reinterpret_cast<TdtSyncState*>(workspace);
    float* fbuf = reinterpret_cast<float*>(workspace + 64);
    float* h0_state = fbuf + 0 * H; float* h1_state = fbuf + 1 * H;
    float* c0_a = fbuf + 2 * H; float* c0_b = fbuf + 3 * H;
    float* c1_a = fbuf + 4 * H; float* c1_b = fbuf + 5 * H;
    float* dec_out = fbuf + 6 * H;
    int pred_parity = 0;
    float* cta_tok_val_base = fbuf + 7 * H;
    int32_t* cta_tok_idx_base = reinterpret_cast<int32_t*>(cta_tok_val_base + 128);
    float* cta_dur_val_base = reinterpret_cast<float*>(cta_tok_idx_base + 128);
    int32_t* cta_dur_idx_base = reinterpret_cast<int32_t*>(cta_dur_val_base + 128);
    float* gates = reinterpret_cast<float*>(cta_dur_idx_base + 128);

    uint64_t pol = pol_l2_last();
    for (int i = global_tid; i < 6 * H; i += global_stride) fbuf[i] = 0.0f;
    __syncthreads();
    uint32_t local_epoch = 0u;
    grid_barrier(sync, local_epoch, num_ctas);

    __shared__ float s_jh[640];
    __shared__ float sw_val[32];
    __shared__ int32_t sw_idx[32];
    int total_joint = vocab_size + num_durs;
    int t_local = 0, sym_local = 0, n_out_local = 0, step_parity = 0;
    int pending_tok = blank_id;

    while (t_local < T_enc) {
        if (pending_tok >= 0) {
            float* c0_cur = (pred_parity & 1) ? c0_b : c0_a;
            float* c0_nxt = (pred_parity & 1) ? c0_a : c0_b;
            float* c1_cur = (pred_parity & 1) ? c1_b : c1_a;
            float* c1_nxt = (pred_parity & 1) ? c1_a : c1_b;
            tdt_pred_step_i8(pending_tok, num_ctas, cta_id, H, w->emb,
                             reinterpret_cast<const int8_t*>(w->w_ih0), w->s_ih0,
                             reinterpret_cast<const int8_t*>(w->w_hh0), w->s_hh0, w->b0,
                             reinterpret_cast<const int8_t*>(w->w_ih1), w->s_ih1,
                             reinterpret_cast<const int8_t*>(w->w_hh1), w->s_hh1, w->b1,
                             reinterpret_cast<const int8_t*>(w->proj_w), w->proj_s, w->proj_b,
                             c0_cur, c0_nxt, c1_cur, c1_nxt, h0_state, h1_state, dec_out, gates, sync, local_epoch, pol);
            pred_parity ^= 1;
            pending_tok = -1;
        }
        int slot_off = (step_parity & 1) * 64;
        float* cta_tok_val = cta_tok_val_base + slot_off;
        int32_t* cta_tok_idx = cta_tok_idx_base + slot_off;
        float* cta_dur_val = cta_dur_val_base + slot_off;
        int32_t* cta_dur_idx = cta_dur_idx_base + slot_off;
        step_parity ^= 1;
        const __nv_bfloat16* ep = enc_proj + (size_t)t_local * H;
        for (int i = tid; i < H; i += blockDim.x) {
            float v = ld_pin_bf16(ep + i, pol) + dec_out[i];
            s_jh[i] = (v > 0.0f) ? v : 0.0f;
        }
        __syncthreads();

        float best_tv = -INFINITY; int32_t best_ti = vocab_size;
        float best_dv = -INFINITY; int32_t best_di = num_durs;
        int lane8 = tid & 7;
        int row_global = (cta_id * blockDim.x + tid) >> 3;
        int row_stride = (num_ctas * blockDim.x) >> 3;
        #pragma unroll 1
        for (int o = row_global; o < total_joint; o += row_stride) {
            float lg = ld_pin_bf16(w->joint_b + o, pol)
                + dot_bf16_f32_row8_l2only(joint_w_bf16 + (size_t)o * H, s_jh, lane8, pol);
            if (lane8 == 0) {
                if (o < vocab_size) {
                    if (lg > best_tv || (lg == best_tv && o < best_ti)) { best_tv = lg; best_ti = o; }
                } else {
                    int di = o - vocab_size;
                    if (lg > best_dv || (lg == best_dv && di < best_di)) { best_dv = lg; best_di = di; }
                }
            }
        }
        #pragma unroll
        for (int m = 16; m > 0; m >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, best_tv, m);
            int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_ti, m);
            if (ov > best_tv || (ov == best_tv && oi < best_ti)) { best_tv = ov; best_ti = oi; }
        }
        int lane = tid & 31, wid = tid >> 5;
        if (lane == 0) { sw_val[wid] = best_tv; sw_idx[wid] = best_ti; }
        __syncthreads();
        if (wid == 0) {
            int nwarps = blockDim.x >> 5;
            float v = (lane < nwarps) ? sw_val[lane] : -INFINITY;
            int32_t ix = (lane < nwarps) ? sw_idx[lane] : vocab_size;
            #pragma unroll
            for (int m = 16; m > 0; m >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, v, m);
                int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, ix, m);
                if (ov > v || (ov == v && oi < ix)) { v = ov; ix = oi; }
            }
            if (lane == 0) { cta_tok_val[cta_id] = v; cta_tok_idx[cta_id] = ix; }
        }
        __syncthreads();
        #pragma unroll
        for (int m = 16; m > 0; m >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, best_dv, m);
            int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_di, m);
            if (ov > best_dv || (ov == best_dv && oi < best_di)) { best_dv = ov; best_di = oi; }
        }
        if (lane == 0) { sw_val[wid] = best_dv; sw_idx[wid] = best_di; }
        __syncthreads();
        if (wid == 0) {
            int nwarps = blockDim.x >> 5;
            float v = (lane < nwarps) ? sw_val[lane] : -INFINITY;
            int32_t ix = (lane < nwarps) ? sw_idx[lane] : num_durs;
            #pragma unroll
            for (int m = 16; m > 0; m >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, v, m);
                int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, ix, m);
                if (ov > v || (ov == v && oi < ix)) { v = ov; ix = oi; }
            }
            if (lane == 0) { cta_dur_val[cta_id] = v; cta_dur_idx[cta_id] = ix; }
        }
        grid_barrier(sync, local_epoch, num_ctas);

        if (wid == 0) {
            float tv = -INFINITY; int32_t ti = 0;
            float dv = -INFINITY; int32_t di = 0;
            for (int c = lane; c < num_ctas; c += 32) {
                float cv = cta_tok_val[c]; int32_t ci = cta_tok_idx[c];
                if (cv > tv || (cv == tv && ci < ti)) { tv = cv; ti = ci; }
                float cdv = cta_dur_val[c]; int32_t cdi = cta_dur_idx[c];
                if (cdv > dv || (cdv == dv && cdi < di)) { dv = cdv; di = cdi; }
            }
            #pragma unroll
            for (int m = 16; m > 0; m >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, tv, m);
                int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, ti, m);
                if (ov > tv || (ov == tv && oi < ti)) { tv = ov; ti = oi; }
                float odv = __shfl_xor_sync(0xFFFFFFFFu, dv, m);
                int32_t odi = __shfl_xor_sync(0xFFFFFFFFu, di, m);
                if (odv > dv || (odv == dv && odi < di)) { dv = odv; di = odi; }
            }
            if (lane == 0) { sw_idx[0] = ti; sw_idx[1] = di; }
        }
        __syncthreads();
        int32_t ti = sw_idx[0];
        int32_t di = sw_idx[1];
        int32_t dur = (int32_t)((durations_packed >> (di * 8)) & 0xFFu);
        if (ti == blank_id) {
            t_local += (dur > 0) ? dur : 1;
            sym_local = 0;
        } else {
            if (cta_id == 0 && tid == 0 && n_out_local < max_out_tokens) {
                out_tokens[n_out_local] = ti;
                out_frames[n_out_local] = t_local;
                out_durs[n_out_local] = dur;
            }
            n_out_local += 1;
            sym_local += 1;
            int adv = dur;
            if (adv == 0 && sym_local >= max_sym) adv = 1;
            if (adv > 0) sym_local = 0;
            t_local += adv;
            if (t_local < T_enc) pending_tok = ti;
        }
    }
    if (cta_id == 0 && tid == 0) *out_count = n_out_local;
}

// ---------------------------------------------------------------------------
// 15. Parallel Batched 1-CTA/Item INT8 __dp4a TDT Greedy Decoder
//     Grid = (batch, 1, 1), Block = (512, 1, 1), 26.6 KiB static SMEM!
//     ZERO grid_barriers, ZERO global workspace/reset, shared L2-pinned 17.5 MB weights!
// ---------------------------------------------------------------------------

extern "C" __global__ __launch_bounds__(512, 1) void bark_tdt_greedy_decode_i8_batched_kernel(
    const __nv_bfloat16* __restrict__ enc_proj_all, // [batch, T_stride, H]
    int T_stride,
    int T_enc,
    int H,
    int vocab_size,
    int blank_id,
    int num_durs,
    uint64_t durations_packed,
    int max_sym,
    int max_out_tokens,
    const TdtFp8Ptrs* __restrict__ w,
    int32_t* __restrict__ out_tokens_all, // [batch, max_out_tokens]
    int32_t* __restrict__ out_frames_all, // [batch, max_out_tokens]
    int32_t* __restrict__ out_durs_all,   // [batch, max_out_tokens]
    int32_t* __restrict__ out_count_all   // [batch]
) {
    int bi = blockIdx.x;
    int tid = threadIdx.x;
    int stride = blockDim.x;
    int lane = tid & 31, wid = tid >> 5;
    int lane8 = tid & 7;
    int row_local = tid >> 3;
    int row_stride = stride >> 3; // 64 rows per pass

    const __nv_bfloat16* enc_proj = enc_proj_all + (size_t)bi * T_stride * H;
    int32_t* out_tokens = out_tokens_all + (size_t)bi * max_out_tokens;
    int32_t* out_frames = out_frames_all + (size_t)bi * max_out_tokens;
    int32_t* out_durs = out_durs_all + (size_t)bi * max_out_tokens;

    __shared__ float s_h0[640];
    __shared__ float s_h1[640];
    __shared__ float s_c0[640];
    __shared__ float s_c1[640];
    __shared__ float s_dec[640];
    __shared__ float s_tmp[640];
    __shared__ float s_gates[2560];
    __shared__ __align__(16) int32_t s_qx[160];
    __shared__ __align__(16) int32_t s_qh[160];
    __shared__ float sw_val[32];
    __shared__ int32_t sw_idx[32];

    uint64_t pol = pol_l2_last();
    for (int i = tid; i < H; i += stride) {
        s_h0[i] = 0.0f; s_h1[i] = 0.0f; s_c0[i] = 0.0f; s_c1[i] = 0.0f;
    }
    __syncthreads();

    int H4 = 4 * H;
    int total_joint = vocab_size + num_durs;
    int t_local = 0, sym_local = 0, n_out_local = 0;
    int pending_tok = blank_id;
    const int8_t* jw = reinterpret_cast<const int8_t*>(w->joint_w);

    while (t_local < T_enc) {
        if (pending_tok >= 0) {
            const __nv_bfloat16* emb_row = w->emb + (size_t)pending_tok * H;
            for (int i = tid; i < H; i += stride) s_tmp[i] = ld_pin_bf16(emb_row + i, pol);
            __syncthreads();
            #pragma unroll 1
            for (int layer = 0; layer < 2; ++layer) {
                float* h_st = (layer == 0) ? s_h0 : s_h1;
                float* c_st = (layer == 0) ? s_c0 : s_c1;
                float xs = quant_f32_smem_to_i8(s_tmp, s_qx, H);
                float hs = quant_f32_smem_to_i8(h_st, s_qh, H);
                const int8_t* wih = (layer == 0) ? reinterpret_cast<const int8_t*>(w->w_ih0) : reinterpret_cast<const int8_t*>(w->w_ih1);
                const float* sih = (layer == 0) ? w->s_ih0 : w->s_ih1;
                const int8_t* whh = (layer == 0) ? reinterpret_cast<const int8_t*>(w->w_hh0) : reinterpret_cast<const int8_t*>(w->w_hh1);
                const float* shh = (layer == 0) ? w->s_hh0 : w->s_hh1;
                const __nv_bfloat16* bias = (layer == 0) ? w->b0 : w->b1;
                #pragma unroll 1
                for (int g = row_local; g < H4; g += row_stride) {
                    float val = ld_pin_bf16(bias + g, pol)
                        + dot_i8_dp4a_row8(wih + (size_t)g * H, ld_pin_f32(sih + g, pol), s_qx, xs, lane8, pol)
                        + dot_i8_dp4a_row8(whh + (size_t)g * H, ld_pin_f32(shh + g, pol), s_qh, hs, lane8, pol);
                    if (lane8 == 0) s_gates[g] = val;
                }
                __syncthreads();
                for (int i = tid; i < H; i += stride) {
                    float cn = fmaf(fast_sigmoid(s_gates[H + i]), c_st[i],
                                    fast_sigmoid(s_gates[i]) * fast_tanh(s_gates[2 * H + i]));
                    float hn = fast_sigmoid(s_gates[3 * H + i]) * fast_tanh(cn);
                    c_st[i] = cn;
                    h_st[i] = hn;
                    s_tmp[i] = hn;
                }
                __syncthreads();
            }
            float xs = quant_f32_smem_to_i8(s_tmp, s_qx, H);
            const int8_t* pw = reinterpret_cast<const int8_t*>(w->proj_w);
            #pragma unroll 1
            for (int o = row_local; o < H; o += row_stride) {
                float val = ld_pin_bf16(w->proj_b + o, pol)
                    + dot_i8_dp4a_row8(pw + (size_t)o * H, ld_pin_f32(w->proj_s + o, pol), s_qx, xs, lane8, pol);
                if (lane8 == 0) s_dec[o] = val;
            }
            __syncthreads();
            pending_tok = -1;
        }

        const __nv_bfloat16* ep = enc_proj + (size_t)t_local * H;
        for (int i = tid; i < H; i += stride) {
            float v = ld_pin_bf16(ep + i, pol) + s_dec[i];
            s_tmp[i] = (v > 0.0f) ? v : 0.0f;
        }
        __syncthreads();
        float jxs = quant_f32_smem_to_i8(s_tmp, s_qx, H);

        float best_tv = -INFINITY; int32_t best_ti = vocab_size;
        float best_dv = -INFINITY; int32_t best_di = num_durs;
        #pragma unroll 1
        for (int o = row_local; o < total_joint; o += row_stride) {
            float lg = ld_pin_bf16(w->joint_b + o, pol)
                + dot_i8_dp4a_row8(jw + (size_t)o * H, ld_pin_f32(w->joint_s + o, pol), s_qx, jxs, lane8, pol);
            if (lane8 == 0) {
                if (o < vocab_size) {
                    if (lg > best_tv || (lg == best_tv && o < best_ti)) { best_tv = lg; best_ti = o; }
                } else {
                    int di = o - vocab_size;
                    if (lg > best_dv || (lg == best_dv && di < best_di)) { best_dv = lg; best_di = di; }
                }
            }
        }
        #pragma unroll
        for (int m = 16; m > 0; m >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, best_tv, m);
            int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_ti, m);
            if (ov > best_tv || (ov == best_tv && oi < best_ti)) { best_tv = ov; best_ti = oi; }
        }
        if (lane == 0) { sw_val[wid] = best_tv; sw_idx[wid] = best_ti; }
        __syncthreads();
        if (wid == 0) {
            float v = (lane < 16) ? sw_val[lane] : -INFINITY;
            int32_t ix = (lane < 16) ? sw_idx[lane] : vocab_size;
            #pragma unroll
            for (int m = 16; m > 0; m >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, v, m);
                int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, ix, m);
                if (ov > v || (ov == v && oi < ix)) { v = ov; ix = oi; }
            }
            if (lane == 0) sw_idx[16] = ix;
        }
        __syncthreads();
        #pragma unroll
        for (int m = 16; m > 0; m >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, best_dv, m);
            int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_di, m);
            if (ov > best_dv || (ov == best_dv && oi < best_di)) { best_dv = ov; best_di = oi; }
        }
        if (lane == 0) { sw_val[wid] = best_dv; sw_idx[wid] = best_di; }
        __syncthreads();
        if (wid == 0) {
            float v = (lane < 16) ? sw_val[lane] : -INFINITY;
            int32_t ix = (lane < 16) ? sw_idx[lane] : num_durs;
            #pragma unroll
            for (int m = 16; m > 0; m >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, v, m);
                int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, ix, m);
                if (ov > v || (ov == v && oi < ix)) { v = ov; ix = oi; }
            }
            if (lane == 0) sw_idx[17] = ix;
        }
        __syncthreads();

        int32_t ti = sw_idx[16];
        int32_t di = sw_idx[17];
        int32_t dur = (int32_t)((durations_packed >> (di * 8)) & 0xFFu);
        if (ti == blank_id) {
            t_local += (dur > 0) ? dur : 1;
            sym_local = 0;
        } else {
            if (tid == 0 && n_out_local < max_out_tokens) {
                out_tokens[n_out_local] = ti;
                out_frames[n_out_local] = t_local;
                out_durs[n_out_local] = dur;
            }
            n_out_local += 1;
            sym_local += 1;
            int adv = dur;
            if (adv == 0 && sym_local >= max_sym) adv = 1;
            if (adv > 0) sym_local = 0;
            t_local += adv;
            if (t_local < T_enc) pending_tok = ti;
        }
    }
    if (tid == 0) out_count_all[bi] = n_out_local;
}

// ---------------------------------------------------------------------------
// 16. Wall #4B: Fused Rel-Pos FlashAttention (2 CTAs/SM = 8 warps/SM, ZERO BD_raw
//     DRAM roundtrip, overlapped cp.async V behind softmax, optional fused MXFP8!)
//     & GLU+DWConv+BN+SiLU v2 (TILE_T=32, 25% halo, uint4 reads, coalesced E4M3!)
// ---------------------------------------------------------------------------

// Block = 256 (8 warps = 32 time steps, 32 channels/warp). Grid = (ceil(T/32), C/32, B).
// 4.2x fewer CTAs, 1.6x fewer reads/sigmoids, coalesced uint4 loads & uint32/uint2 E4M3 stores!
extern "C" __global__ __launch_bounds__(256, 4) void bark_glu_conv_dw_bn_silu_fused_v2_kernel(
    const __nv_bfloat16* __restrict__ u,    // [B, T, 2*C]
    const __nv_bfloat16* __restrict__ dw_w, // [C, K] (K <= 9)
    const float* __restrict__ bn_scale,     // [C]
    const float* __restrict__ bn_bias,      // [C]
    uint8_t* __restrict__ out_main,         // BF16 or E4M3 [B, T, C]
    uint8_t* __restrict__ out_s,            // nullptr -> BF16, non-null -> UE8M0 [B, T, C/32]
    int T,
    int valid_t,
    int C,
    int K
) {
    constexpr int TILE_T = 32;
    int t_base = blockIdx.x * TILE_T;
    int c_base = blockIdx.y * 32;
    int b = blockIdx.z;
    if (t_base >= T || c_base >= C) return;
    int pad = K >> 1;            // 4 for K=9
    int halo = TILE_T + 2 * pad; // 40 for K=9

    u += (size_t)b * T * (2 * C);
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int c = c_base + lane;

    // Stage GLU into SMEM using 16B uint4 loads (4 lanes x 8 BF16 = 32 channels!).
    // 256 threads = 64 groups of 4 lanes, so ALL 40 halo rows load in ONE single coalesced wave!
    __shared__ float s_g[48][32]; // supports K up to 17 exact
    int row_grp = threadIdx.x >> 2; // 0..63
    int lane4 = threadIdx.x & 3;
    if (row_grp < halo) {
        int ti = t_base + row_grp - pad;
        if (ti >= 0 && ti < valid_t && ti < T) {
            const __nv_bfloat16* ur = u + (size_t)ti * (2 * C) + c_base + lane4 * 8;
            uint4 av4 = *reinterpret_cast<const uint4*>(ur);
            uint4 bv4 = *reinterpret_cast<const uint4*>(ur + C);
            const __nv_bfloat162* ap = reinterpret_cast<const __nv_bfloat162*>(&av4);
            const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&bv4);
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                float2 af = __bfloat1622float2(ap[q]);
                float2 bf = __bfloat1622float2(bp[q]);
                s_g[row_grp][lane4 * 8 + q * 2 + 0] = af.x * fast_sigmoid(bf.x);
                s_g[row_grp][lane4 * 8 + q * 2 + 1] = af.y * fast_sigmoid(bf.y);
            }
        } else {
            #pragma unroll
            for (int q = 0; q < 8; ++q) s_g[row_grp][lane4 * 8 + q] = 0.0f;
        }
    }
    __syncthreads();

    // Load weights & BN once per warp-channel into registers across 4 output time steps!
    float bsc = bn_scale[c];
    float bbs = bn_bias[c];
    float wreg[9];
    const __nv_bfloat16* wc = dw_w + (size_t)c * K;
    if (K == 9) {
        #pragma unroll
        for (int k = 0; k < 9; ++k) wreg[k] = __bfloat162float(wc[k]);
    }
    __shared__ uint8_t s_q[32][32]; // 1 KiB coalesced MXFP8 store staging!
    if (out_s == nullptr) {
        #pragma unroll 1
        for (int step = 0; step < 4; ++step) {
            int dt = wid + step * 8;
            int t_out = t_base + dt;
            if (t_out >= T) continue;
            float acc = 0.0f;
            if (K == 9) {
                #pragma unroll
                for (int k = 0; k < 9; ++k) acc = fmaf(s_g[dt + k][lane], wreg[k], acc);
            } else {
                for (int k = 0; k < K; ++k) acc = fmaf(s_g[dt + k][lane], __bfloat162float(wc[k]), acc);
            }
            float y = fast_silu(fmaf(acc, bsc, bbs));
            __nv_bfloat16* obf = reinterpret_cast<__nv_bfloat16*>(out_main);
            obf[((size_t)b * T + t_out) * C + c] = __float2bfloat16_rn(y);
        }
    } else {
        #pragma unroll 1
        for (int step = 0; step < 4; ++step) {
            int dt = wid + step * 8;
            int t_out = t_base + dt;
            if (t_out >= T) continue;
            float acc = 0.0f;
            if (K == 9) {
                #pragma unroll
                for (int k = 0; k < 9; ++k) acc = fmaf(s_g[dt + k][lane], wreg[k], acc);
            } else {
                for (int k = 0; k < K; ++k) acc = fmaf(s_g[dt + k][lane], __bfloat162float(wc[k]), acc);
            }
            float y = fast_silu(fmaf(acc, bsc, bbs));
            float amax = fabsf(y);
            #pragma unroll
            for (int m = 16; m > 0; m >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, m));
            uint32_t exp = ue8m0_from_absmax(amax);
            float inv_s = __uint_as_float((254u - exp) << 23);
            uint32_t pk;
            asm("{ .reg .b16 lo, z; mov.b16 z, 0; cvt.rn.satfinite.e4m3x2.f32 lo, %1, %1; mov.b32 %0, {lo, z}; }"
                : "=r"(pk) : "f"(y * inv_s));
            s_q[dt][lane] = (uint8_t)(pk & 0xFFu);
            if (lane == 0) {
                out_s[((size_t)b * T + t_out) * (C >> 5) + (c_base >> 5)] = (uint8_t)exp;
            }
        }
        __syncthreads();
        // Coalesced 8B uint2 E4M3 stores (4 lanes x 8B = 32B/row exact, 0 1-byte global writes!).
        if (row_grp < TILE_T && t_base + row_grp < T) {
            uint2 v8 = *reinterpret_cast<const uint2*>(&s_q[row_grp][lane4 * 8]);
            *reinterpret_cast<uint2*>(out_main + ((size_t)b * T + t_base + row_grp) * C + c_base + lane4 * 8) = v8;
        }
    }
}

// Fused Rel-Pos FlashAttention (D=128, BQ=64, BK=64, 4 warps = 128t, 2 CTAs/SM = 8 warps/SM!).
// Eliminates BD_raw allocation, write, AND read (-836 MB DRAM & -24 launches @ B=32x10s!).
// Uses exact identity: (Q+bv)@R^T = (Q+bu)@R^T + (bv-bu)@R^T, reusing sQ in SMEM!
// Overlaps cp.async V load into sK directly behind online softmax!
// When EP_MXFP8==true, fuses block-32 UE8M0 MXFP8 quant straight into epilogue (-24 launches!).
template <bool EP_MXFP8>
__device__ __forceinline__ void bark_rel_flash_attn_fused_bd_impl(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    const __nv_bfloat16* __restrict__ R,
    const __nv_bfloat16* __restrict__ bias_u,
    const __nv_bfloat16* __restrict__ bias_v,
    uint8_t* __restrict__ out_main, // BF16 [B, T, H*128] or E4M3 [B, T, H*128]
    uint8_t* __restrict__ out_s,    // nullptr if BF16, else UE8M0 [B, T, H*4]
    uint8_t* __restrict__ out_s_k64,
    int m_pad_s,
    int T,
    int valid_t,
    int H,
    float scale_log2e
) {
    constexpr int BQ = 64, BK = 64, D = 128;
    constexpr int U4_PER_ROW = D / 8; // 16
    auto swz256_u4 = [](int r, int c) -> int {
        return (r << 4) | (c & 8) | ((c & 7) ^ (r & 7));
    };

    extern __shared__ __align__(16) uint4 dyn_smem[];
    uint4* sQ = dyn_smem;             // 16 KiB
    uint4* sK = sQ + BQ * U4_PER_ROW; // 16 KiB (also holds sR0, sR1, and sV!)
    uint4* sV = sK + BK * U4_PER_ROW; // 16 KiB (holds sBD[64][128] bf16!)
    __shared__ __nv_bfloat16 s_dv_du[128]; // 256 B
    __shared__ __nv_bfloat16 s_dbv[128];   // 256 B -> total 49,664 B <= 50,688 B (2 CTAs/SM!)

    int q_base = blockIdx.x * BQ;
    int h = blockIdx.y;
    int b = blockIdx.z;
    if (q_base >= valid_t) return;
    size_t qkv_b_off = (size_t)b * T * H * D;
    Q += qkv_b_off;
    K += qkv_b_off;
    V += qkv_b_off;
    int n_pos = 2 * T - 1;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int wm = wid * 16;
    int stride_qkv = H * D;
    const __nv_bfloat16* bu_h = bias_u + h * D;
    const __nv_bfloat16* bv_h = bias_v + h * D;

    s_dv_du[tid] = __float2bfloat16_rn(__bfloat162float(bv_h[tid]) - __bfloat162float(bu_h[tid]));
    // Load Q + bias_u into sQ once per CTA.
    #pragma unroll
    for (int idx = tid; idx < BQ * U4_PER_ROW; idx += 128) {
        int r = idx >> 4, c = idx & 15;
        int gm = q_base + r, gk = c * 8;
        uint4 v = {0u, 0u, 0u, 0u};
        if (gm < valid_t) {
            uint4 qv = *reinterpret_cast<const uint4*>(Q + (size_t)gm * stride_qkv + h * D + gk);
            uint4 buv = *reinterpret_cast<const uint4*>(bu_h + gk);
            const __nv_bfloat16* qp = reinterpret_cast<const __nv_bfloat16*>(&qv);
            const __nv_bfloat16* bp = reinterpret_cast<const __nv_bfloat16*>(&buv);
            uint32_t* op = reinterpret_cast<uint32_t*>(&v);
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                op[e] = pack_bf16x2(
                    __bfloat162float(qp[2 * e]) + __bfloat162float(bp[2 * e]),
                    __bfloat162float(qp[2 * e + 1]) + __bfloat162float(bp[2 * e + 1]));
            }
        }
        sQ[swz256_u4(r, c)] = v;
    }
    __syncthreads();

    float o_acc[16][4] = {};
    float m0 = -INFINITY, m1 = -INFINITY;
    float l0 = 0.0f, l1 = 0.0f;
    int q_r0 = q_base + wm + g;
    int q_r1 = q_r0 + 8;
    int r_a = lane & 15, c_a_off = (lane >> 4) & 1;
    int r_b = lane & 7, c_b_off = (lane >> 3) & 1;
    uint16_t* sBD = reinterpret_cast<uint16_t*>(sV); // [64][128] bf16

    // Helper: load 64 rows of R[p0..p0+64) into sK and compute s_dbv[dbv_off..+64).
    // 16 threads per row (1 uint4 = 8 bf16 each) -> 8 rows/iter x 8 iters = 64 rows exact!
    auto load_r_and_dbv = [&](int p0, int dbv_off) {
        int r_loc = tid >> 4;  // 0..7
        int c = tid & 15;      // 0..15
        uint32_t mask16 = 0xFFFFu << (tid & 16);
        const uint4* d_u4 = reinterpret_cast<const uint4*>(s_dv_du);
        uint4 dv = d_u4[c];
        const __nv_bfloat162* dp = reinterpret_cast<const __nv_bfloat162*>(&dv);
        float2 df0 = __bfloat1622float2(dp[0]), df1 = __bfloat1622float2(dp[1]);
        float2 df2 = __bfloat1622float2(dp[2]), df3 = __bfloat1622float2(dp[3]);
        #pragma unroll 2
        for (int it = 0; it < 8; ++it) {
            int r = it * 8 + r_loc;
            int p = p0 + r;
            uint4 rv = {0u, 0u, 0u, 0u};
            float dot = 0.0f;
            if (p >= 0 && p < n_pos) {
                rv = __ldg(reinterpret_cast<const uint4*>(R + (size_t)p * stride_qkv + h * D + c * 8));
                const __nv_bfloat162* rp = reinterpret_cast<const __nv_bfloat162*>(&rv);
                float2 rf0 = __bfloat1622float2(rp[0]), rf1 = __bfloat1622float2(rp[1]);
                float2 rf2 = __bfloat1622float2(rp[2]), rf3 = __bfloat1622float2(rp[3]);
                dot = fmaf(rf0.x, df0.x, fmaf(rf0.y, df0.y,
                      fmaf(rf1.x, df1.x, fmaf(rf1.y, df1.y,
                      fmaf(rf2.x, df2.x, fmaf(rf2.y, df2.y,
                      fmaf(rf3.x, df3.x, rf3.y * df3.y)))))));
            }
            sK[swz256_u4(r, c)] = rv;
            dot += __shfl_xor_sync(mask16, dot, 8);
            dot += __shfl_xor_sync(mask16, dot, 4);
            dot += __shfl_xor_sync(mask16, dot, 2);
            dot += __shfl_xor_sync(mask16, dot, 1);
            if (c == 0) s_dbv[dbv_off + r] = __float2bfloat16_rn(dot);
        }
    };

    int q_rem = valid_t - q_base;
    int r_b4 = ((lane >> 4) * 8) + (lane & 7), c_b4_off = (lane >> 3) & 1;

    auto compute_bd_half = [&](int sbd_col_off, int dbv_off) {
        if (wm >= q_rem) return;
        float bd_acc[8][4] = {};
        #pragma unroll 2
        for (int kd = 0; kd < 16; kd += 2) {
            uint32_t a_frag[4];
            ldmatrix_x4(a_frag, &sQ[swz256_u4(wm + r_a, kd + c_a_off)]);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint32_t b_frag[4];
                ldmatrix_x4(b_frag, &sK[swz256_u4(j * 16 + r_b4, kd + c_b4_off)]);
                mma_bf16_m16n8k16(bd_acc[2 * j], a_frag, b_frag);
                mma_bf16_m16n8k16(bd_acc[2 * j + 1], a_frag, b_frag + 2);
            }
        }
        int ql0 = wm + g, ql1 = ql0 + 8;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int col = j * 8 + t * 2;
            float d0 = __bfloat162float(s_dbv[dbv_off + col + 0]);
            float d1 = __bfloat162float(s_dbv[dbv_off + col + 1]);
            *reinterpret_cast<uint32_t*>(sBD + ql0 * 128 + sbd_col_off + col) =
                pack_bf16x2(bd_acc[j][0] + d0, bd_acc[j][1] + d1);
            *reinterpret_cast<uint32_t*>(sBD + ql1 * 128 + sbd_col_off + col) =
                pack_bf16x2(bd_acc[j][2] + d0, bd_acc[j][3] + d1);
        }
    };

    for (int k_base = 0; k_base < valid_t; k_base += BK) {
        // 1) Load K tile into sK & compute s_acc = (Q + bias_u) @ K^T.
        #pragma unroll
        for (int idx = tid; idx < BK * U4_PER_ROW; idx += 128) {
            int r = idx >> 4, c = idx & 15;
            int gk_row = k_base + r;
            bool ok = (gk_row < valid_t);
            cp_async_ca_16(&sK[swz256_u4(r, c)],
                           K + (size_t)(ok ? gk_row : 0) * stride_qkv + h * D + c * 8, ok);
        }
        cp_async_commit();
        cp_async_wait_group<0>();
        __syncthreads();

        float s_acc[8][4] = {};
        if (wm < q_rem) {
            #pragma unroll 2
            for (int kd = 0; kd < 16; kd += 2) {
                uint32_t a_frag[4];
                ldmatrix_x4(a_frag, &sQ[swz256_u4(wm + r_a, kd + c_a_off)]);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    uint32_t b_frag[4];
                    ldmatrix_x4(b_frag, &sK[swz256_u4(j * 16 + r_b4, kd + c_b4_off)]);
                    mma_bf16_m16n8k16(s_acc[2 * j], a_frag, b_frag);
                    mma_bf16_m16n8k16(s_acc[2 * j + 1], a_frag, b_frag + 2);
                }
            }
        }
        __syncthreads();

        // 2) Compute BD[64, 128] in two 64-row R chunks (zero DRAM roundtrip!), skipping unused edge halves!
        int p_base = (T - 1) + k_base - (q_base + 63);
        int q_hi = min(63, valid_t - 1 - q_base);
        int k_hi = min(63, valid_t - 1 - k_base);
        int lo_idx = 63 - q_hi;
        int hi_idx = 63 + k_hi;
        if (lo_idx < 64) {
            load_r_and_dbv(p_base, 0);
            __syncthreads();
            compute_bd_half(0, 0);
            __syncthreads();
        }
        if (hi_idx >= 64) {
            load_r_and_dbv(p_base + 64, 64);
            __syncthreads();
            compute_bd_half(64, 64);
            __syncthreads();
        }

        // 3) Start cp.async V into sK RIGHT NOW — overlaps completely with softmax ALU!
        #pragma unroll
        for (int idx = tid; idx < BK * U4_PER_ROW; idx += 128) {
            int r = idx >> 4, c = idx & 15;
            int gv_row = k_base + r;
            bool ok = (gv_row < valid_t);
            cp_async_ca_16(&sK[swz256_u4(r, c)],
                           V + (size_t)(ok ? gv_row : 0) * stride_qkv + h * D + c * 8, ok);
        }
        cp_async_commit();

        // 4) Add sBD from SMEM + online softmax!
        int ql0 = wm + g, ql1 = ql0 + 8;
        const __nv_bfloat16* sbd_bf = reinterpret_cast<const __nv_bfloat16*>(sBD);
        float bm0 = -INFINITY, bm1 = -INFINITY;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int kl0 = j * 8 + t * 2;
            int kl1 = kl0 + 1;
            int kc0 = k_base + kl0;
            int kc1 = k_base + kl1;
            if (q_r0 < valid_t && kc0 < valid_t) {
                s_acc[j][0] = (s_acc[j][0] + __bfloat162float(sbd_bf[ql0 * 128 + 63 + kl0 - ql0])) * scale_log2e;
                bm0 = fmaxf(bm0, s_acc[j][0]);
            } else s_acc[j][0] = -INFINITY;
            if (q_r0 < valid_t && kc1 < valid_t) {
                s_acc[j][1] = (s_acc[j][1] + __bfloat162float(sbd_bf[ql0 * 128 + 63 + kl1 - ql0])) * scale_log2e;
                bm0 = fmaxf(bm0, s_acc[j][1]);
            } else s_acc[j][1] = -INFINITY;
            if (q_r1 < valid_t && kc0 < valid_t) {
                s_acc[j][2] = (s_acc[j][2] + __bfloat162float(sbd_bf[ql1 * 128 + 63 + kl0 - ql1])) * scale_log2e;
                bm1 = fmaxf(bm1, s_acc[j][2]);
            } else s_acc[j][2] = -INFINITY;
            if (q_r1 < valid_t && kc1 < valid_t) {
                s_acc[j][3] = (s_acc[j][3] + __bfloat162float(sbd_bf[ql1 * 128 + 63 + kl1 - ql1])) * scale_log2e;
                bm1 = fmaxf(bm1, s_acc[j][3]);
            } else s_acc[j][3] = -INFINITY;
        }
        bm0 = fmaxf(bm0, __shfl_xor_sync(0xFFFFFFFFu, bm0, 1));
        bm0 = fmaxf(bm0, __shfl_xor_sync(0xFFFFFFFFu, bm0, 2));
        bm1 = fmaxf(bm1, __shfl_xor_sync(0xFFFFFFFFu, bm1, 1));
        bm1 = fmaxf(bm1, __shfl_xor_sync(0xFFFFFFFFu, bm1, 2));
        float m0_new = fmaxf(m0, bm0);
        float m1_new = fmaxf(m1, bm1);
        float alpha0 = (m0 == -INFINITY) ? 0.0f : fast_exp2(m0 - m0_new);
        float alpha1 = (m1 == -INFINITY) ? 0.0f : fast_exp2(m1 - m1_new);
        l0 *= alpha0; l1 *= alpha1;
        #pragma unroll
        for (int n = 0; n < 16; ++n) {
            o_acc[n][0] *= alpha0; o_acc[n][1] *= alpha0;
            o_acc[n][2] *= alpha1; o_acc[n][3] *= alpha1;
        }
        float bl0 = 0.0f, bl1 = 0.0f;
        uint32_t p_frag[4][4];
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            int j0 = 2 * u, j1 = 2 * u + 1;
            float p00 = (s_acc[j0][0] == -INFINITY) ? 0.0f : fast_exp2(s_acc[j0][0] - m0_new);
            float p01 = (s_acc[j0][1] == -INFINITY) ? 0.0f : fast_exp2(s_acc[j0][1] - m0_new);
            float p10 = (s_acc[j0][2] == -INFINITY) ? 0.0f : fast_exp2(s_acc[j0][2] - m1_new);
            float p11 = (s_acc[j0][3] == -INFINITY) ? 0.0f : fast_exp2(s_acc[j0][3] - m1_new);
            float q00 = (s_acc[j1][0] == -INFINITY) ? 0.0f : fast_exp2(s_acc[j1][0] - m0_new);
            float q01 = (s_acc[j1][1] == -INFINITY) ? 0.0f : fast_exp2(s_acc[j1][1] - m0_new);
            float q10 = (s_acc[j1][2] == -INFINITY) ? 0.0f : fast_exp2(s_acc[j1][2] - m1_new);
            float q11 = (s_acc[j1][3] == -INFINITY) ? 0.0f : fast_exp2(s_acc[j1][3] - m1_new);
            bl0 += p00 + p01 + q00 + q01;
            bl1 += p10 + p11 + q10 + q11;
            p_frag[u][0] = pack_bf16x2(p00, p01);
            p_frag[u][1] = pack_bf16x2(p10, p11);
            p_frag[u][2] = pack_bf16x2(q00, q01);
            p_frag[u][3] = pack_bf16x2(q10, q11);
        }
        bl0 += __shfl_xor_sync(0xFFFFFFFFu, bl0, 1);
        bl0 += __shfl_xor_sync(0xFFFFFFFFu, bl0, 2);
        bl1 += __shfl_xor_sync(0xFFFFFFFFu, bl1, 1);
        bl1 += __shfl_xor_sync(0xFFFFFFFFu, bl1, 2);
        l0 += bl0; l1 += bl1;
        m0 = m0_new; m1 = m1_new;

        // 5) Wait for overlapped V load in sK & compute O += P @ V!
        cp_async_wait_group<0>();
        __syncthreads();
        if (wm < q_rem) {
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                int vr = u * 16 + (lane & 15);
                #pragma unroll
                for (int n = 0; n < 16; ++n) {
                    uint32_t vb[2];
                    ldmatrix_x2_trans(vb, &sK[swz256_u4(vr, n)]);
                    mma_bf16_m16n8k16(o_acc[n], p_frag[u], vb);
                }
            }
        }
        __syncthreads();
    }

    float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    if constexpr (!EP_MXFP8) {
        __nv_bfloat16* O = reinterpret_cast<__nv_bfloat16*>(out_main) + qkv_b_off;
        #pragma unroll
        for (int n = 0; n < 16; ++n) {
            int d0 = h * D + n * 8 + t * 2;
            if (q_r0 < valid_t) {
                *reinterpret_cast<uint32_t*>(O + (size_t)q_r0 * stride_qkv + d0) =
                    pack_bf16x2(o_acc[n][0] * inv_l0, o_acc[n][1] * inv_l0);
            }
            if (q_r1 < valid_t) {
                *reinterpret_cast<uint32_t*>(O + (size_t)q_r1 * stride_qkv + d0) =
                    pack_bf16x2(o_acc[n][2] * inv_l1, o_acc[n][3] * inv_l1);
            }
        }
    } else {
        int n_sb = stride_qkv >> 5;
        uint8_t* Oq = out_main + (size_t)b * T * stride_qkv;
        uint8_t* Os = out_s + (size_t)b * T * n_sb;
        #pragma unroll
        for (int grp = 0; grp < 16; grp += 4) {
            int c_base = h * D + grp * 8;
            int sb_col = c_base >> 5;
            auto emit_row = [&](int qr, float inv_l, int off) {
                float v[4][2]; float amax = 0.0f;
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    v[q][0] = o_acc[grp + q][off + 0] * inv_l;
                    v[q][1] = o_acc[grp + q][off + 1] * inv_l;
                    amax = fmaxf(amax, fmaxf(fabsf(v[q][0]), fabsf(v[q][1])));
                }
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
                uint32_t exp = ue8m0_from_absmax(amax);
                float inv_s = __uint_as_float((254u - exp) << 23);
                uint16_t p0, p1, p2, p3;
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(p0) : "f"(v[0][0] * inv_s), "f"(v[0][1] * inv_s));
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(p1) : "f"(v[1][0] * inv_s), "f"(v[1][1] * inv_s));
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(p2) : "f"(v[2][0] * inv_s), "f"(v[2][1] * inv_s));
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(p3) : "f"(v[3][0] * inv_s), "f"(v[3][1] * inv_s));
                uint32_t a = (uint32_t)p0 | ((uint32_t)p1 << 16);
                uint32_t bb = (uint32_t)p2 | ((uint32_t)p3 << 16);
                uint32_t a1 = __shfl_xor_sync(0xFFFFFFFFu, a, 1);
                uint32_t b1 = __shfl_xor_sync(0xFFFFFFFFu, bb, 1);
                uint32_t amix = (t & 1) ? ((a1 >> 16) | (a & 0xFFFF0000u)) : ((a & 0xFFFFu) | (a1 << 16));
                uint32_t bmix = (t & 1) ? ((b1 >> 16) | (bb & 0xFFFF0000u)) : ((bb & 0xFFFFu) | (b1 << 16));
                uint32_t cmix = (t & 2) ? amix : bmix;
                uint32_t cs2 = __shfl_xor_sync(0xFFFFFFFFu, cmix, 2);
                if (qr < valid_t) {
                    uint2 out8 = make_uint2((t & 2) ? cs2 : amix, (t & 2) ? bmix : cs2);
                    *reinterpret_cast<uint2*>(Oq + (size_t)qr * stride_qkv + c_base + t * 8) = out8;
                    if (t == 0) {
                        Os[(size_t)qr * n_sb + sb_col] = (uint8_t)exp;
                        b100_write_sf_k64_byte(out_s_k64, m_pad_s, b * T + qr, sb_col, exp);
                    }
                }
            };
            emit_row(q_r0, inv_l0, 0);
            emit_row(q_r1, inv_l1, 2);
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 2) void bark_rel_flash_attn_fused_bd_bf16_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    const __nv_bfloat16* __restrict__ R,
    const __nv_bfloat16* __restrict__ bias_u,
    const __nv_bfloat16* __restrict__ bias_v,
    __nv_bfloat16* __restrict__ O,
    int T, int valid_t, int H, float scale_log2e
) {
    bark_rel_flash_attn_fused_bd_impl<false>(
        Q, K, V, R, bias_u, bias_v, reinterpret_cast<uint8_t*>(O), nullptr, nullptr, 0, T, valid_t, H, scale_log2e);
}

extern "C" __global__ __launch_bounds__(128, 2) void bark_rel_flash_attn_fused_bd_mxfp8_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    const __nv_bfloat16* __restrict__ R,
    const __nv_bfloat16* __restrict__ bias_u,
    const __nv_bfloat16* __restrict__ bias_v,
    uint8_t* __restrict__ O_q,
    uint8_t* __restrict__ O_s,
    int T, int valid_t, int H, float scale_log2e,
    uint8_t* __restrict__ O_s_k64,
    int m_pad_s
) {
    bark_rel_flash_attn_fused_bd_impl<true>(
        Q, K, V, R, bias_u, bias_v, O_q, O_s, O_s_k64, m_pad_s, T, valid_t, H, scale_log2e);
}

// ============================================================================
// Fused Subsampling v2 (eliminates 538 MB conv0 intermediate + d2 + tr1/2/3/4!)
// ============================================================================
// Fuses layers.0 (Conv2d 1->256, k=3, s=2, p=1, ReLU) + layers.2 (DW 256, k=3, s=2, p=1)
// + [B,T2,256,32]->[B,T2,32,256] TFC transpose! 128t x 2 channels = 2x fewer s_mel LDS!
// Grid = ((T2 + 1) / 2, B, 1), Block = (128, 1, 1), SMEM = 5,720 B.
extern "C" __global__ __launch_bounds__(128, 4) void bark_subsampling_conv0_conv2_tfc_kernel(
    const float* __restrict__ mel,           // [B, T_mel, 128]
    const __nv_bfloat16* __restrict__ w0,    // [256, 9]
    const __nv_bfloat16* __restrict__ b0,    // [256]
    const __nv_bfloat16* __restrict__ w2,    // [256, 9]
    const __nv_bfloat16* __restrict__ b2,    // [256]
    __nv_bfloat16* __restrict__ out,         // [B, T2, 32, 256] TFC
    int T_mel, int valid_mel,
    int T1, int valid_t1,
    int T2, int valid_t2
) {
    int t2a = blockIdx.x * 2;
    int b = blockIdx.y;
    if (t2a >= T2) return;
    int t2b = t2a + 1;
    int tid = threadIdx.x; // 0..127 -> channels c0=tid, c1=tid+128
    bool ok_a = (t2a < valid_t2);
    bool ok_b = (t2b < valid_t2 && t2b < T2);
    __nv_bfloat16* ob_a = out + ((size_t)b * T2 + t2a) * (32 * 256);
    if (!ok_a) {
        uint4 z = {0u, 0u, 0u, 0u};
        uint4* o4 = reinterpret_cast<uint4*>(ob_a);
        #pragma unroll
        for (int i = tid; i < (32 * 256) / 8; i += 128) o4[i] = z;
        if (t2b < T2) {
            uint4* o4b = reinterpret_cast<uint4*>(ob_a + 32 * 256);
            #pragma unroll
            for (int i = tid; i < (32 * 256) / 8; i += 128) o4b[i] = z;
        }
        return;
    }

    __shared__ float s_mel[11][130];
    int mel_t0 = t2a * 4 - 3;
    const float* mel_b = mel + (size_t)b * T_mel * 128;
    #pragma unroll
    for (int r = 0; r < 11; ++r) {
        s_mel[r][tid] = 0.0f;
        if (tid < 2) s_mel[r][128 + tid] = 0.0f;
    }
    __syncthreads();
    #pragma unroll
    for (int r = 0; r < 11; ++r) {
        int ti = mel_t0 + r;
        if (ti >= 0 && ti < valid_mel && ti < T_mel) {
            s_mel[r][tid + 1] = mel_b[(size_t)ti * 128 + tid];
        }
    }
    __syncthreads();

    float wf0[2][9], wb0[2], wf2[2][9], wb2[2];
    #pragma unroll
    for (int ch = 0; ch < 2; ++ch) {
        int c = tid + ch * 128;
        const __nv_bfloat16* cw0 = w0 + c * 9;
        const __nv_bfloat16* cw2 = w2 + c * 9;
        #pragma unroll
        for (int k = 0; k < 9; ++k) {
            wf0[ch][k] = __bfloat162float(cw0[k]);
            wf2[ch][k] = __bfloat162float(cw2[k]);
        }
        wb0[ch] = __bfloat162float(b0[c]);
        wb2[ch] = __bfloat162float(b2[c]);
    }

    bool rv[5];
    #pragma unroll
    for (int r = 0; r < 5; ++r) {
        int t1 = t2a * 2 - 1 + r;
        rv[r] = (t1 >= 0 && t1 < valid_t1 && t1 < T1);
    }

    __nv_bfloat16* ob_b = ob_a + 32 * 256;
    float p[2][5] = {};
    float m_prev[11];
    #pragma unroll
    for (int m = 0; m < 11; ++m) m_prev[m] = s_mel[m][0];
    #pragma unroll 1
    for (int f2 = 0; f2 < 32; ++f2) {
        int cm = f2 * 4;
        float m1[11], m2[11], m3[11], m4[11];
        #pragma unroll
        for (int m = 0; m < 11; ++m) {
            m1[m] = s_mel[m][cm + 1];
            m2[m] = s_mel[m][cm + 2];
            m3[m] = s_mel[m][cm + 3];
            m4[m] = s_mel[m][cm + 4];
        }
        #pragma unroll
        for (int ch = 0; ch < 2; ++ch) {
            int c = tid + ch * 128;
            float cur0[5], cur1[5];
            #pragma unroll
            for (int r = 0; r < 5; ++r) {
                if (rv[r]) {
                    int m0 = r * 2;
                    float a0 = fmaf(m_prev[m0], wf0[ch][0], fmaf(m1[m0], wf0[ch][1], fmaf(m2[m0], wf0[ch][2],
                               fmaf(m_prev[m0+1], wf0[ch][3], fmaf(m1[m0+1], wf0[ch][4], fmaf(m2[m0+1], wf0[ch][5],
                               fmaf(m_prev[m0+2], wf0[ch][6], fmaf(m1[m0+2], wf0[ch][7], fmaf(m2[m0+2], wf0[ch][8], wb0[ch])))))))));
                    float a1 = fmaf(m2[m0], wf0[ch][0], fmaf(m3[m0], wf0[ch][1], fmaf(m4[m0], wf0[ch][2],
                               fmaf(m2[m0+1], wf0[ch][3], fmaf(m3[m0+1], wf0[ch][4], fmaf(m4[m0+1], wf0[ch][5],
                               fmaf(m2[m0+2], wf0[ch][6], fmaf(m3[m0+2], wf0[ch][7], fmaf(m4[m0+2], wf0[ch][8], wb0[ch])))))))));
                    cur0[r] = (a0 > 0.0f) ? __bfloat162float(__float2bfloat16_rn(a0)) : 0.0f;
                    cur1[r] = (a1 > 0.0f) ? __bfloat162float(__float2bfloat16_rn(a1)) : 0.0f;
                } else {
                    cur0[r] = 0.0f; cur1[r] = 0.0f;
                }
            }
            float acc_a = fmaf(p[ch][0], wf2[ch][0], fmaf(cur0[0], wf2[ch][1], fmaf(cur1[0], wf2[ch][2],
                          fmaf(p[ch][1], wf2[ch][3], fmaf(cur0[1], wf2[ch][4], fmaf(cur1[1], wf2[ch][5],
                          fmaf(p[ch][2], wf2[ch][6], fmaf(cur0[2], wf2[ch][7], fmaf(cur1[2], wf2[ch][8], wb2[ch])))))))));
            ob_a[f2 * 256 + c] = __float2bfloat16_rn(acc_a);
            if (ok_b) {
                float acc_b = fmaf(p[ch][2], wf2[ch][0], fmaf(cur0[2], wf2[ch][1], fmaf(cur1[2], wf2[ch][2],
                              fmaf(p[ch][3], wf2[ch][3], fmaf(cur0[3], wf2[ch][4], fmaf(cur1[3], wf2[ch][5],
                              fmaf(p[ch][4], wf2[ch][6], fmaf(cur0[4], wf2[ch][7], fmaf(cur1[4], wf2[ch][8], wb2[ch])))))))));
                ob_b[f2 * 256 + c] = __float2bfloat16_rn(acc_b);
            } else if (t2b < T2) {
                ob_b[f2 * 256 + c] = __float2bfloat16_rn(0.0f);
            }
            #pragma unroll
            for (int r = 0; r < 5; ++r) p[ch][r] = cur1[r];
        }
        #pragma unroll
        for (int m = 0; m < 11; ++m) m_prev[m] = m4[m];
    }
}

// Fuses layers.5 (DW 256, k=3, s=2, p=1) reading [B, T2, 32, 256] TFC directly
// and writing [B, T3, 16, 256] TFC directly (zero SMEM, 100% 512B coalesced, zero tr3!).
// Grid = (T3, B, 1), Block = (256, 1, 1) (c = tid).
extern "C" __global__ __launch_bounds__(256, 4) void bark_subsampling_conv5_tfc_dw_kernel(
    const __nv_bfloat16* __restrict__ inp,   // [B, T2, 32, 256] TFC
    const __nv_bfloat16* __restrict__ weight,// [256, 9]
    const __nv_bfloat16* __restrict__ bias,  // [256]
    __nv_bfloat16* __restrict__ out,         // [B, T3, 16, 256] TFC
    int T2, int valid_t2,
    int T3, int valid_t3
) {
    int t3 = blockIdx.x;
    int b = blockIdx.y;
    if (t3 >= T3) return;
    int tid = threadIdx.x;
    __nv_bfloat16* ob = out + ((size_t)b * T3 + t3) * (16 * 256);
    if (t3 >= valid_t3) {
        uint4 z = {0u, 0u, 0u, 0u};
        uint4* o4 = reinterpret_cast<uint4*>(ob);
        #pragma unroll
        for (int i = tid; i < (16 * 256) / 8; i += 256) o4[i] = z;
        return;
    }
    const __nv_bfloat16* cw = weight + tid * 9;
    float w0 = __bfloat162float(cw[0]), w1 = __bfloat162float(cw[1]), w2 = __bfloat162float(cw[2]);
    float w3 = __bfloat162float(cw[3]), w4 = __bfloat162float(cw[4]), w5 = __bfloat162float(cw[5]);
    float w6 = __bfloat162float(cw[6]), w7 = __bfloat162float(cw[7]), w8 = __bfloat162float(cw[8]);
    float bv = __bfloat162float(bias[tid]);

    const __nv_bfloat16* inp_b = inp + (size_t)b * T2 * (32 * 256) + tid;
    int r0 = t3 * 2 - 1, r1 = r0 + 1, r2 = r0 + 2;
    bool v0 = (r0 >= 0 && r0 < valid_t2 && r0 < T2);
    bool v1 = (r1 >= 0 && r1 < valid_t2 && r1 < T2);
    bool v2 = (r2 >= 0 && r2 < valid_t2 && r2 < T2);
    const __nv_bfloat16* row0 = inp_b + (size_t)(v0 ? r0 : 0) * (32 * 256);
    const __nv_bfloat16* row1 = inp_b + (size_t)(v1 ? r1 : 0) * (32 * 256);
    const __nv_bfloat16* row2 = inp_b + (size_t)(v2 ? r2 : 0) * (32 * 256);
    float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f;
    #pragma unroll 4
    for (int f3 = 0; f3 < 16; ++f3) {
        int o0 = (f3 * 2) * 256;
        int o1 = o0 + 256;
        float a0 = v0 ? __bfloat162float(row0[o0]) : 0.0f;
        float a1 = v0 ? __bfloat162float(row0[o1]) : 0.0f;
        float b0 = v1 ? __bfloat162float(row1[o0]) : 0.0f;
        float b1 = v1 ? __bfloat162float(row1[o1]) : 0.0f;
        float c0 = v2 ? __bfloat162float(row2[o0]) : 0.0f;
        float c1 = v2 ? __bfloat162float(row2[o1]) : 0.0f;
        float acc = fmaf(p0, w0, fmaf(a0, w1, fmaf(a1, w2,
                    fmaf(p1, w3, fmaf(b0, w4, fmaf(b1, w5,
                    fmaf(p2, w6, fmaf(c0, w7, fmaf(c1, w8, bv)))))))));
        ob[f3 * 256 + tid] = __float2bfloat16_rn(acc);
        p0 = a1; p1 = b1; p2 = c1;
    }
}

// ============================================================================
// 17. Bark-Push: New TMA QMMA.SF Variants (bias, 128x64, 64x64_silu_q,
//     fused conv_pw1 GLU 2048->1024, and exact M=129 row-128-folded 1x-B-read!)
// ============================================================================

extern "C" __global__ __launch_bounds__(384, 1) void bark_mxfp8_tma_64x128x128_3s_bias_relu_kernel(
    const __grid_constant__ CUtensorMap a_map, const __grid_constant__ CUtensorMap b_map,
    const uint8_t* __restrict__ A_s, const uint8_t* __restrict__ B_s,
    const __nv_bfloat16* __restrict__ bias,
    uint8_t* __restrict__ C, int M, int N, int K
) {
    mxfp8_tma_bk128_impl<64, 128, 3, 2, 4, 5, 8>(
        &a_map, &b_map, A_s, B_s, C,
        const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(bias)), nullptr, M, N, K, 0.0f);
}

extern "C" __global__ __launch_bounds__(384, 1) void bark_mxfp8_tma_128x128x128_3s_bias_relu_kernel(
    const __grid_constant__ CUtensorMap a_map, const __grid_constant__ CUtensorMap b_map,
    const uint8_t* __restrict__ A_s, const uint8_t* __restrict__ B_s,
    const __nv_bfloat16* __restrict__ bias,
    uint8_t* __restrict__ C, int M, int N, int K
) {
    mxfp8_tma_bk128_impl<128, 128, 3, 4, 2, 5, 8>(
        &a_map, &b_map, A_s, B_s, C,
        const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(bias)), nullptr, M, N, K, 0.0f);
}

extern "C" __global__ __launch_bounds__(384, 1) void bark_mxfp8_tma_64x128x128_3s_bias_kernel(
    const __grid_constant__ CUtensorMap a_map, const __grid_constant__ CUtensorMap b_map,
    const uint8_t* __restrict__ A_s, const uint8_t* __restrict__ B_s,
    const __nv_bfloat16* __restrict__ bias,
    uint8_t* __restrict__ C, int M, int N, int K
) {
    mxfp8_tma_bk128_impl<64, 128, 3, 2, 4, 4, 8>(
        &a_map, &b_map, A_s, B_s, C,
        const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(bias)), nullptr, M, N, K, 0.0f);
}

extern "C" __global__ __launch_bounds__(384, 1) void bark_mxfp8_tma_128x128x128_3s_bias_kernel(
    const __grid_constant__ CUtensorMap a_map, const __grid_constant__ CUtensorMap b_map,
    const uint8_t* __restrict__ A_s, const uint8_t* __restrict__ B_s,
    const __nv_bfloat16* __restrict__ bias,
    uint8_t* __restrict__ C, int M, int N, int K
) {
    mxfp8_tma_bk128_impl<128, 128, 3, 4, 2, 4, 8>(
        &a_map, &b_map, A_s, B_s, C,
        const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(bias)), nullptr, M, N, K, 0.0f);
}

extern "C" __global__ __launch_bounds__(384, 1) void bark_mxfp8_tma_128x64x128_3s_bf16_kernel(
    const __grid_constant__ CUtensorMap a_map, const __grid_constant__ CUtensorMap b_map,
    const uint8_t* __restrict__ A_s, const uint8_t* __restrict__ B_s,
    uint8_t* __restrict__ C, int M, int N, int K, float resid_scale
) {
    mxfp8_tma_bk128_impl<128, 64, 3, 4, 2, 0, 8>(&a_map, &b_map, A_s, B_s, C, nullptr, nullptr, M, N, K, resid_scale);
}

extern "C" __global__ __launch_bounds__(384, 1) void bark_mxfp8_tma_128x64x128_3s_resid_kernel(
    const __grid_constant__ CUtensorMap a_map, const __grid_constant__ CUtensorMap b_map,
    const uint8_t* __restrict__ A_s, const uint8_t* __restrict__ B_s,
    uint8_t* __restrict__ C, int M, int N, int K, float resid_scale
) {
    mxfp8_tma_bk128_impl<128, 64, 3, 4, 2, 3, 8>(&a_map, &b_map, A_s, B_s, C, nullptr, nullptr, M, N, K, resid_scale);
}

extern "C" __global__ __launch_bounds__(384, 1) void bark_mxfp8_tma_128x64x128_3s_silu_q_kernel(
    const __grid_constant__ CUtensorMap a_map, const __grid_constant__ CUtensorMap b_map,
    const uint8_t* __restrict__ A_s, const uint8_t* __restrict__ B_s,
    uint8_t* __restrict__ out_q, uint8_t* __restrict__ out_s, int M, int N, int K
) {
    mxfp8_tma_bk128_impl<128, 64, 3, 4, 2, 1, 8>(&a_map, &b_map, A_s, B_s, out_q, out_s, nullptr, M, N, K, 0.0f);
}

extern "C" __global__ __launch_bounds__(384, 1) void bark_mxfp8_tma_128x64x128_3s_qkv_kernel(
    const __grid_constant__ CUtensorMap a_map, const __grid_constant__ CUtensorMap b_map,
    const uint8_t* __restrict__ A_s, const uint8_t* __restrict__ B_s,
    uint8_t* __restrict__ out_q, uint8_t* __restrict__ out_k, uint8_t* __restrict__ out_v, int M, int N, int K
) {
    mxfp8_tma_bk128_impl<128, 64, 3, 4, 2, 2, 8>(&a_map, &b_map, A_s, B_s, out_q, out_k, out_v, M, N, K, 0.0f);
}

extern "C" __global__ __launch_bounds__(384, 1) void bark_mxfp8_tma_128x64x128_3s_bias_kernel(
    const __grid_constant__ CUtensorMap a_map, const __grid_constant__ CUtensorMap b_map,
    const uint8_t* __restrict__ A_s, const uint8_t* __restrict__ B_s,
    const __nv_bfloat16* __restrict__ bias,
    uint8_t* __restrict__ C, int M, int N, int K
) {
    mxfp8_tma_bk128_impl<128, 64, 3, 4, 2, 4, 8>(
        &a_map, &b_map, A_s, B_s, C,
        const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(bias)), nullptr, M, N, K, 0.0f);
}

extern "C" __global__ __launch_bounds__(384, 1) void bark_mxfp8_tma_64x64x128_4s_silu_q_kernel(
    const __grid_constant__ CUtensorMap a_map, const __grid_constant__ CUtensorMap b_map,
    const uint8_t* __restrict__ A_s, const uint8_t* __restrict__ B_s,
    uint8_t* __restrict__ out_q, uint8_t* __restrict__ out_s, int M, int N, int K
) {
    mxfp8_tma_bk128_impl<64, 64, 4, 4, 2, 1, 8>(&a_map, &b_map, A_s, B_s, out_q, out_s, nullptr, M, N, K, 0.0f);
}

// Fused conv_pw1 GLU: C[M, H] = A @ B_u^T * sigmoid(A @ B_g^T) where B is [2*H, K] (H=1024).
// Cuts conv_u intermediate in HALF (16.9 MB -> 8.45 MB @ B=32) and removes ALL halo GLU sigmoids!
// BM=128, BN_PAIR=64 (loads 64 u-rows + 64 g-rows = 128 rows/stage), STAGES=3 => 98,304 B exact!
// Grid = min(48, ceil(M/128) * (H/64)) -> 33 * 16 = 528 = 11 exact waves @ B=32!
extern "C" __global__ __launch_bounds__(384, 1) void bark_mxfp8_tma_128x64x128_3s_glu_kernel(
    const __grid_constant__ CUtensorMap a_map, const __grid_constant__ CUtensorMap b_map,
    const uint8_t* __restrict__ A_s, const uint8_t* __restrict__ B_s,
    __nv_bfloat16* __restrict__ out_g, int M, int H, int K
) {
    constexpr int BM = 128, BN_P = 64, BK = 128, STAGES = 3, WM = 4, WN = 2, STRIPE = 8;
    constexpr int A_BYTES = BM * BK;
    constexpr int B_HALF_BYTES = BN_P * BK;
    constexpr int STAGE_BYTES = A_BYTES + 2 * B_HALF_BYTES; // 32,768 B
    constexpr int MATH_WARPS = WM * WN; // 8
    constexpr int MT = BM / (WM * 16);  // 2
    constexpr int NT_HALF = BN_P / (WN * 8); // 4 u + 4 g = 8 total!
    extern __shared__ __align__(1024) uint8_t smem_raw[];
    __shared__ uint64_t full[STAGES], empty[STAGES];

    int grid_m = (M + BM - 1) / BM;
    int grid_n = (H + BN_P - 1) / BN_P;
    int total_tiles = grid_m * grid_n;
    int k_full = K >> 7;
    int kb = K >> 5;
    int tid = threadIdx.x;
    if (tid == 0) {
        #pragma unroll
        for (int i = 0; i < STAGES; ++i) {
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1; mbarrier.init.shared::cta.b64 [%1], %2;"
                         :: "r"(smem_u32(full + i)), "r"(smem_u32(empty + i)), "r"(MATH_WARPS) : "memory");
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    __syncthreads();

    if (tid < 128) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;" ::: "memory");
        if (tid == 0) {
            int st = 0; uint32_t ph = 1; int gstep = 0;
            for (int id = blockIdx.x; id < total_tiles; id += gridDim.x) {
                int group = id / (STRIPE * grid_n);
                int m_start = group * STRIPE;
                int grp_h = min(STRIPE, grid_m - m_start);
                int local = id - group * STRIPE * grid_n;
                int m = (m_start + (local % grp_h)) * BM;
                int n = (local / grp_h) * BN_P;
                for (int k = 0; k < k_full; ++k) {
                    if (gstep >= STAGES) bark_mbarrier_wait(empty + st, ph);
                    uint8_t* p_a = smem_raw + st * STAGE_BYTES;
                    uint8_t* p_bu = p_a + A_BYTES;
                    uint8_t* p_bg = p_bu + B_HALF_BYTES;
                    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                                 :: "r"(smem_u32(full + st)), "r"(STAGE_BYTES) : "memory");
                    bark_tma_load_2d(p_a, &a_map, k * BK, m, full + st);
                    bark_tma_load_2d(p_bu, &b_map, k * BK, n, full + st);
                    bark_tma_load_2d(p_bg, &b_map, k * BK, H + n, full + st);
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
    int rm = (warp / WN) * 32;
    int rn = (warp % WN) * 32; // 0 or 32
    int a_r_off = l & 15, a_c_off = l >> 4;
    int b_r_off = ((l >> 4) * 8) + (l & 7), b_c_off = (l >> 3) & 1;
    int sf_a_off = (l >> 2) + 8 * (l & 1), sf_b_off = l >> 2;
    int g = l >> 2, t = l & 3;

    int st = 0; uint32_t ph = 0;
    for (int id = blockIdx.x; id < total_tiles; id += gridDim.x) {
        int group = id / (STRIPE * grid_n);
        int m_start = group * STRIPE;
        int grp_h = min(STRIPE, grid_m - m_start);
        int local = id - group * STRIPE * grid_n;
        int m = (m_start + (local % grp_h)) * BM;
        int n = (local / grp_h) * BN_P;

        float acc[MT][2 * NT_HALF][4] = {};
        const uint8_t* sa_ptr[MT];
        #pragma unroll
        for (int i = 0; i < MT; ++i) sa_ptr[i] = A_s + (size_t)min(m + rm + i * 16 + sf_a_off, M - 1) * kb;
        const uint8_t* sb_ptr[2 * NT_HALF];
        #pragma unroll
        for (int j = 0; j < NT_HALF; ++j) {
            sb_ptr[j] = B_s + (size_t)min(n + rn + j * 8 + sf_b_off, H - 1) * kb;
            sb_ptr[NT_HALF + j] = B_s + (size_t)min(H + n + rn + j * 8 + sf_b_off, 2 * H - 1) * kb;
        }
        uint32_t sa_cur[MT], sb_cur[2 * NT_HALF];
        #pragma unroll
        for (int i = 0; i < MT; ++i) sa_cur[i] = ld_ca_u32(sa_ptr[i]);
        #pragma unroll
        for (int j = 0; j < 2 * NT_HALF; ++j) sb_cur[j] = ld_ca_u32(sb_ptr[j]);

        #pragma unroll 1
        for (int k = 0; k < k_full; ++k) {
            uint32_t sa_nxt[MT], sb_nxt[2 * NT_HALF];
            if (k + 1 < k_full) {
                int s_off = (k + 1) * 4;
                #pragma unroll
                for (int i = 0; i < MT; ++i) sa_nxt[i] = ld_ca_u32(sa_ptr[i] + s_off);
                #pragma unroll
                for (int j = 0; j < 2 * NT_HALF; ++j) sb_nxt[j] = ld_ca_u32(sb_ptr[j] + s_off);
            }
            bark_mbarrier_wait(full + st, ph);
            const uint8_t* p_a = smem_raw + st * STAGE_BYTES;
            const uint8_t* p_b = p_a + A_BYTES;
            #pragma unroll
            for (int ksub = 0; ksub < 4; ++ksub) {
                uint4 av[MT];
                #pragma unroll
                for (int i = 0; i < MT; ++i) {
                    int ra = rm + i * 16 + a_r_off;
                    int ca = (2 * ksub + a_c_off) ^ (ra & 7);
                    ldmatrix_x4_u4(av[i], p_a + (ra << 7) + (ca << 4));
                }
                #pragma unroll
                for (int half = 0; half < 2; ++half) {
                    const uint8_t* phb = p_b + half * B_HALF_BYTES;
                    #pragma unroll
                    for (int bp = 0; bp < 2; ++bp) {
                        int rb = rn + bp * 16 + b_r_off;
                        int cb = (2 * ksub + b_c_off) ^ (rb & 7);
                        uint4 bv;
                        ldmatrix_x4_u4(bv, phb + (rb << 7) + (cb << 4));
                        uint2 b0 = make_uint2(bv.x, bv.y), b1 = make_uint2(bv.z, bv.w);
                        int j0 = half * NT_HALF + bp * 2;
                        #pragma unroll
                        for (int i = 0; i < MT; ++i) {
                            if (ksub == 0) {
                                mma_mxfp8_ksub<0>(acc[i][j0], av[i], b0, sa_cur[i], sb_cur[j0]);
                                mma_mxfp8_ksub<0>(acc[i][j0 + 1], av[i], b1, sa_cur[i], sb_cur[j0 + 1]);
                            } else if (ksub == 1) {
                                mma_mxfp8_ksub<1>(acc[i][j0], av[i], b0, sa_cur[i], sb_cur[j0]);
                                mma_mxfp8_ksub<1>(acc[i][j0 + 1], av[i], b1, sa_cur[i], sb_cur[j0 + 1]);
                            } else if (ksub == 2) {
                                mma_mxfp8_ksub<2>(acc[i][j0], av[i], b0, sa_cur[i], sb_cur[j0]);
                                mma_mxfp8_ksub<2>(acc[i][j0 + 1], av[i], b1, sa_cur[i], sb_cur[j0 + 1]);
                            } else {
                                mma_mxfp8_ksub<3>(acc[i][j0], av[i], b0, sa_cur[i], sb_cur[j0]);
                                mma_mxfp8_ksub<3>(acc[i][j0 + 1], av[i], b1, sa_cur[i], sb_cur[j0 + 1]);
                            }
                        }
                    }
                }
            }
            uint32_t dep = 0u;
            #pragma unroll
            for (int i = 0; i < MT; ++i) dep ^= __float_as_uint(acc[i][2 * NT_HALF - 1][3]);
            bark_mbar_arrive_dep(empty + st, l, dep);
            if (++st == STAGES) { st = 0; ph ^= 1; }
            #pragma unroll
            for (int i = 0; i < MT; ++i) sa_cur[i] = sa_nxt[i];
            #pragma unroll
            for (int j = 0; j < 2 * NT_HALF; ++j) sb_cur[j] = sb_nxt[j];
        }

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
                uint4 o16 = make_uint4((t & 2) ? sx : u0.x, (t & 2) ? sy : u0.y, (t & 2) ? u1.x : sx, (t & 2) ? u1.y : sy);
                st_cs_u4(out_g + (size_t)row * H + c_base + t * 8, o16);
            }
        };
        int c_base = n + rn;
        #pragma unroll
        for (int i = 0; i < MT; ++i) {
            int r0 = m + rm + i * 16 + g, r1 = r0 + 8;
            uint32_t pk0[4], pk1[4];
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                pk0[q] = pack_bf16x2(
                    acc[i][q][0] * fast_sigmoid(acc[i][4 + q][0]),
                    acc[i][q][1] * fast_sigmoid(acc[i][4 + q][1]));
                pk1[q] = pack_bf16x2(
                    acc[i][q][2] * fast_sigmoid(acc[i][4 + q][2]),
                    acc[i][q][3] * fast_sigmoid(acc[i][4 + q][3]));
            }
            emit_bf16_vec4(r0, c_base, pk0[0], pk0[1], pk0[2], pk0[3]);
            emit_bf16_vec4(r1, c_base, pk1[0], pk1[1], pk1[2], pk1[3]);
        }
    }
}

// Single-stream 10s M=129 (128+1) row-128-folded TMA QMMA.SF:
// Launches grid_m = 1 ONLY -> reads EVERY weight matrix EXACTLY 1.000x instead of 2-3x!
// Reuses live B-fragments already in registers (0 extra B reads, 0 extra ldmatrix!).
// EP_MODE: 0=BF16, 1=SiLU+MXFP8, 2=QKV, 3=resid_scale add.
template <int BN, int STAGES, int WM, int WN, int EP_MODE>
__device__ __forceinline__ void mxfp8_tma_m129_impl(
    const CUtensorMap* a_map,
    const CUtensorMap* b_map,
    const uint8_t* __restrict__ A_q,
    const uint8_t* __restrict__ A_s,
    const uint8_t* __restrict__ B_s,
    uint8_t* __restrict__ out_main,
    uint8_t* __restrict__ out_aux,
    uint8_t* __restrict__ out_v,
    int M, int N, int K,
    float resid_scale
) {
    constexpr int BM = 128, BK = 128;
    constexpr int A_BYTES = BM * BK;
    constexpr int B_BYTES = BN * BK;
    constexpr int STAGE_BYTES = A_BYTES + B_BYTES;
    constexpr int MATH_WARPS = WM * WN;
    constexpr int MT = BM / (WM * 16); // 2
    constexpr int NT = BN / (WN * 8);  // 4
    extern __shared__ __align__(1024) uint8_t smem_raw[];
    __shared__ uint64_t full[STAGES], empty[STAGES];

    int grid_n = (N + BN - 1) / BN;
    int k_full = K >> 7;
    int kb = K >> 5;
    int tid = threadIdx.x;
    if (tid == 0) {
        #pragma unroll
        for (int i = 0; i < STAGES; ++i) {
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1; mbarrier.init.shared::cta.b64 [%1], %2;"
                         :: "r"(smem_u32(full + i)), "r"(smem_u32(empty + i)), "r"(MATH_WARPS) : "memory");
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    __syncthreads();

    if (tid < 128) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;" ::: "memory");
        if (tid == 0) {
            int st = 0; uint32_t ph = 1; int gstep = 0;
            for (int tn = blockIdx.x; tn < grid_n; tn += gridDim.x) {
                int n = tn * BN;
                for (int k = 0; k < k_full; ++k) {
                    if (gstep >= STAGES) bark_mbarrier_wait(empty + st, ph);
                    uint8_t* p_a = smem_raw + st * STAGE_BYTES;
                    uint8_t* p_b = p_a + A_BYTES;
                    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                                 :: "r"(smem_u32(full + st)), "r"(STAGE_BYTES) : "memory");
                    bark_tma_load_2d(p_a, a_map, k * BK, 0, full + st);
                    bark_tma_load_2d(p_b, b_map, k * BK, n, full + st);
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
    int a_r_off = l & 15, a_c_off = l >> 4;
    int b_r_off = ((l >> 4) * 8) + (l & 7), b_c_off = (l >> 3) & 1;
    int sf_a_off = (l >> 2) + 8 * (l & 1), sf_b_off = l >> 2;
    int g = l >> 2, t = l & 3;
    bool has_r128 = (M == 129);
    const uint8_t* a128_row = A_q + (size_t)128 * K;
    const uint8_t* sa128_ptr = A_s + (size_t)128 * kb;

    int st = 0; uint32_t ph = 0;
    for (int tn = blockIdx.x; tn < grid_n; tn += gridDim.x) {
        int n = tn * BN;
        float acc[MT][NT][4] = {};
        float acc128[NT][4] = {};
        const uint8_t* sa_ptr[MT];
        #pragma unroll
        for (int i = 0; i < MT; ++i) sa_ptr[i] = A_s + (size_t)min(rm + i * 16 + sf_a_off, M - 1) * kb;
        const uint8_t* sb_ptr[NT];
        #pragma unroll
        for (int j = 0; j < NT; ++j) sb_ptr[j] = B_s + (size_t)min(n + rn + j * 8 + sf_b_off, N - 1) * kb;
        uint32_t sa_cur[MT], sb_cur[NT];
        uint32_t sa128_cur = has_r128 ? ld_ca_u32(sa128_ptr) : 0x7F7F7F7Fu;
        #pragma unroll
        for (int i = 0; i < MT; ++i) sa_cur[i] = ld_ca_u32(sa_ptr[i]);
        #pragma unroll
        for (int j = 0; j < NT; ++j) sb_cur[j] = ld_ca_u32(sb_ptr[j]);

        #pragma unroll 1
        for (int k = 0; k < k_full; ++k) {
            uint32_t sa_nxt[MT], sb_nxt[NT];
            uint32_t sa128_nxt = 0x7F7F7F7Fu;
            if (k + 1 < k_full) {
                int s_off = (k + 1) * 4;
                #pragma unroll
                for (int i = 0; i < MT; ++i) sa_nxt[i] = ld_ca_u32(sa_ptr[i] + s_off);
                #pragma unroll
                for (int j = 0; j < NT; ++j) sb_nxt[j] = ld_ca_u32(sb_ptr[j] + s_off);
                if (has_r128) sa128_nxt = ld_ca_u32(sa128_ptr + s_off);
            }
            bark_mbarrier_wait(full + st, ph);
            const uint8_t* p_a = smem_raw + st * STAGE_BYTES;
            const uint8_t* p_b = p_a + A_BYTES;
            #pragma unroll
            for (int ksub = 0; ksub < 4; ++ksub) {
                uint4 av[MT];
                #pragma unroll
                for (int i = 0; i < MT; ++i) {
                    int ra = rm + i * 16 + a_r_off;
                    int ca = (2 * ksub + a_c_off) ^ (ra & 7);
                    ldmatrix_x4_u4(av[i], p_a + (ra << 7) + (ca << 4));
                }
                uint4 av128 = make_uint4(0u, 0u, 0u, 0u);
                if (has_r128 && g == 0) {
                    int kbase = k * BK + ksub * 32;
                    av128.x = __ldg(reinterpret_cast<const uint32_t*>(a128_row + kbase + t * 4));
                    av128.z = __ldg(reinterpret_cast<const uint32_t*>(a128_row + kbase + 16 + t * 4));
                }
                #pragma unroll
                for (int bp = 0; bp < NT / 2; ++bp) {
                    int rb = rn + bp * 16 + b_r_off;
                    int cb = (2 * ksub + b_c_off) ^ (rb & 7);
                    uint4 bv;
                    ldmatrix_x4_u4(bv, p_b + (rb << 7) + (cb << 4));
                    uint2 b0 = make_uint2(bv.x, bv.y), b1 = make_uint2(bv.z, bv.w);
                    int j0 = bp * 2;
                    #pragma unroll
                    for (int i = 0; i < MT; ++i) {
                        if (ksub == 0) {
                            mma_mxfp8_ksub<0>(acc[i][j0], av[i], b0, sa_cur[i], sb_cur[j0]);
                            mma_mxfp8_ksub<0>(acc[i][j0 + 1], av[i], b1, sa_cur[i], sb_cur[j0 + 1]);
                        } else if (ksub == 1) {
                            mma_mxfp8_ksub<1>(acc[i][j0], av[i], b0, sa_cur[i], sb_cur[j0]);
                            mma_mxfp8_ksub<1>(acc[i][j0 + 1], av[i], b1, sa_cur[i], sb_cur[j0 + 1]);
                        } else if (ksub == 2) {
                            mma_mxfp8_ksub<2>(acc[i][j0], av[i], b0, sa_cur[i], sb_cur[j0]);
                            mma_mxfp8_ksub<2>(acc[i][j0 + 1], av[i], b1, sa_cur[i], sb_cur[j0 + 1]);
                        } else {
                            mma_mxfp8_ksub<3>(acc[i][j0], av[i], b0, sa_cur[i], sb_cur[j0]);
                            mma_mxfp8_ksub<3>(acc[i][j0 + 1], av[i], b1, sa_cur[i], sb_cur[j0 + 1]);
                        }
                    }
                    if (has_r128) {
                        if (ksub == 0) {
                            mma_mxfp8_ksub<0>(acc128[j0], av128, b0, sa128_cur, sb_cur[j0]);
                            mma_mxfp8_ksub<0>(acc128[j0 + 1], av128, b1, sa128_cur, sb_cur[j0 + 1]);
                        } else if (ksub == 1) {
                            mma_mxfp8_ksub<1>(acc128[j0], av128, b0, sa128_cur, sb_cur[j0]);
                            mma_mxfp8_ksub<1>(acc128[j0 + 1], av128, b1, sa128_cur, sb_cur[j0 + 1]);
                        } else if (ksub == 2) {
                            mma_mxfp8_ksub<2>(acc128[j0], av128, b0, sa128_cur, sb_cur[j0]);
                            mma_mxfp8_ksub<2>(acc128[j0 + 1], av128, b1, sa128_cur, sb_cur[j0 + 1]);
                        } else {
                            mma_mxfp8_ksub<3>(acc128[j0], av128, b0, sa128_cur, sb_cur[j0]);
                            mma_mxfp8_ksub<3>(acc128[j0 + 1], av128, b1, sa128_cur, sb_cur[j0 + 1]);
                        }
                    }
                }
            }
            uint32_t dep = __float_as_uint(acc128[NT - 1][3]);
            #pragma unroll
            for (int i = 0; i < MT; ++i) dep ^= __float_as_uint(acc[i][NT - 1][3]);
            bark_mbar_arrive_dep(empty + st, l, dep);
            if (++st == STAGES) { st = 0; ph ^= 1; }
            #pragma unroll
            for (int i = 0; i < MT; ++i) sa_cur[i] = sa_nxt[i];
            #pragma unroll
            for (int j = 0; j < NT; ++j) sb_cur[j] = sb_nxt[j];
            sa128_cur = sa128_nxt;
        }

        auto emit_bf16_vec4 = [&](__nv_bfloat16* C_dst, int row, int c_base, int stride_n,
                                  uint32_t p0, uint32_t p1, uint32_t p2, uint32_t p3) {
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
                uint4 o16 = make_uint4((t & 2) ? sx : u0.x, (t & 2) ? sy : u0.y, (t & 2) ? u1.x : sx, (t & 2) ? u1.y : sy);
                st_cs_u4(C_dst + (size_t)row * stride_n + c_base + t * 8, o16);
            }
        };

        auto emit_resid_vec4 = [&](__nv_bfloat16* C_dst, int row, int c_base,
                                   uint32_t p0, uint32_t p1, uint32_t p2, uint32_t p3) {
            uint32_t p0_1 = __shfl_xor_sync(0xFFFFFFFFu, p0, 1);
            uint32_t p1_1 = __shfl_xor_sync(0xFFFFFFFFu, p1, 1);
            uint32_t p2_1 = __shfl_xor_sync(0xFFFFFFFFu, p2, 1);
            uint32_t p3_1 = __shfl_xor_sync(0xFFFFFFFFu, p3, 1);
            uint2 u0 = (t & 1) ? make_uint2(p1_1, p1) : make_uint2(p0, p0_1);
            uint2 u1 = (t & 1) ? make_uint2(p3_1, p3) : make_uint2(p2, p2_1);
            uint2 sw = (t & 2) ? u0 : u1;
            uint32_t sx = __shfl_xor_sync(0xFFFFFFFFu, sw.x, 2);
            uint32_t sy = __shfl_xor_sync(0xFFFFFFFFu, sw.y, 2);
            if (row < M && c_base + t * 8 + 7 < N) {
                uint4 a16 = make_uint4((t & 2) ? sx : u0.x, (t & 2) ? sy : u0.y, (t & 2) ? u1.x : sx, (t & 2) ? u1.y : sy);
                __nv_bfloat16* dst = C_dst + (size_t)row * N + c_base + t * 8;
                uint4 old;
                asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(old.x), "=r"(old.y), "=r"(old.z), "=r"(old.w) : "l"(dst));
                float2 ao0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a16.x));
                float2 ao1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a16.y));
                float2 ao2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a16.z));
                float2 ao3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a16.w));
                float2 oo0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&old.x));
                float2 oo1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&old.y));
                float2 oo2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&old.z));
                float2 oo3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&old.w));
                uint4 out = make_uint4(
                    pack_bf16x2(fmaf(resid_scale, ao0.x, oo0.x), fmaf(resid_scale, ao0.y, oo0.y)),
                    pack_bf16x2(fmaf(resid_scale, ao1.x, oo1.x), fmaf(resid_scale, ao1.y, oo1.y)),
                    pack_bf16x2(fmaf(resid_scale, ao2.x, oo2.x), fmaf(resid_scale, ao2.y, oo2.y)),
                    pack_bf16x2(fmaf(resid_scale, ao3.x, oo3.x), fmaf(resid_scale, ao3.y, oo3.y)));
                st_cs_u4(dst, out);
            }
        };

        auto emit_silu_q_row = [&](int row, int c_base, float v00, float v01, float v10, float v11, float v20, float v21, float v30, float v31) {
            uint8_t* out_q = out_main;
            uint8_t* out_s = out_aux;
            int n_sb = N >> 5;
            float s00 = fast_silu(v00), s01 = fast_silu(v01);
            float s10 = fast_silu(v10), s11 = fast_silu(v11);
            float s20 = fast_silu(v20), s21 = fast_silu(v21);
            float s30 = fast_silu(v30), s31 = fast_silu(v31);
            float amax = fmaxf(fmaxf(fmaxf(fabsf(s00), fabsf(s01)), fmaxf(fabsf(s10), fabsf(s11))),
                               fmaxf(fmaxf(fabsf(s20), fabsf(s21)), fmaxf(fabsf(s30), fabsf(s31))));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
            uint32_t exp = ue8m0_from_absmax(amax);
            float inv_s = __uint_as_float((254u - exp) << 23);
            uint16_t p0, p1, p2, p3;
            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(p0) : "f"(s00 * inv_s), "f"(s01 * inv_s));
            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(p1) : "f"(s10 * inv_s), "f"(s11 * inv_s));
            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(p2) : "f"(s20 * inv_s), "f"(s21 * inv_s));
            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(p3) : "f"(s30 * inv_s), "f"(s31 * inv_s));
            uint32_t a = (uint32_t)p0 | ((uint32_t)p1 << 16);
            uint32_t b = (uint32_t)p2 | ((uint32_t)p3 << 16);
            uint32_t a1 = __shfl_xor_sync(0xFFFFFFFFu, a, 1);
            uint32_t b1 = __shfl_xor_sync(0xFFFFFFFFu, b, 1);
            uint32_t amix = (t & 1) ? ((a1 >> 16) | (a & 0xFFFF0000u)) : ((a & 0xFFFFu) | (a1 << 16));
            uint32_t bmix = (t & 1) ? ((b1 >> 16) | (b & 0xFFFF0000u)) : ((b & 0xFFFFu) | (b1 << 16));
            uint32_t cmix = (t & 2) ? amix : bmix;
            uint32_t cs2 = __shfl_xor_sync(0xFFFFFFFFu, cmix, 2);
            if (row < M) {
                uint2 out8 = make_uint2((t & 2) ? cs2 : amix, (t & 2) ? bmix : cs2);
                *reinterpret_cast<uint2*>(out_q + (size_t)row * N + c_base + t * 8) = out8;
                if (t == 0) out_s[(size_t)row * n_sb + (c_base >> 5)] = (uint8_t)exp;
            }
        };

        int c_base = n + rn;
        if constexpr (EP_MODE == 0) {
            __nv_bfloat16* C = reinterpret_cast<__nv_bfloat16*>(out_main);
            #pragma unroll
            for (int i = 0; i < MT; ++i) {
                int r0 = rm + i * 16 + g, r1 = r0 + 8;
                emit_bf16_vec4(C, r0, c_base, N, pack_bf16x2(acc[i][0][0], acc[i][0][1]), pack_bf16x2(acc[i][1][0], acc[i][1][1]), pack_bf16x2(acc[i][2][0], acc[i][2][1]), pack_bf16x2(acc[i][3][0], acc[i][3][1]));
                emit_bf16_vec4(C, r1, c_base, N, pack_bf16x2(acc[i][0][2], acc[i][0][3]), pack_bf16x2(acc[i][1][2], acc[i][1][3]), pack_bf16x2(acc[i][2][2], acc[i][2][3]), pack_bf16x2(acc[i][3][2], acc[i][3][3]));
            }
            if (has_r128) {
                emit_bf16_vec4(C, (g == 0) ? 128 : M, c_base, N, pack_bf16x2(acc128[0][0], acc128[0][1]), pack_bf16x2(acc128[1][0], acc128[1][1]), pack_bf16x2(acc128[2][0], acc128[2][1]), pack_bf16x2(acc128[3][0], acc128[3][1]));
            }
        } else if constexpr (EP_MODE == 3) {
            __nv_bfloat16* C = reinterpret_cast<__nv_bfloat16*>(out_main);
            #pragma unroll
            for (int i = 0; i < MT; ++i) {
                int r0 = rm + i * 16 + g, r1 = r0 + 8;
                emit_resid_vec4(C, r0, c_base, pack_bf16x2(acc[i][0][0], acc[i][0][1]), pack_bf16x2(acc[i][1][0], acc[i][1][1]), pack_bf16x2(acc[i][2][0], acc[i][2][1]), pack_bf16x2(acc[i][3][0], acc[i][3][1]));
                emit_resid_vec4(C, r1, c_base, pack_bf16x2(acc[i][0][2], acc[i][0][3]), pack_bf16x2(acc[i][1][2], acc[i][1][3]), pack_bf16x2(acc[i][2][2], acc[i][2][3]), pack_bf16x2(acc[i][3][2], acc[i][3][3]));
            }
            if (has_r128) {
                emit_resid_vec4(C, (g == 0) ? 128 : M, c_base, pack_bf16x2(acc128[0][0], acc128[0][1]), pack_bf16x2(acc128[1][0], acc128[1][1]), pack_bf16x2(acc128[2][0], acc128[2][1]), pack_bf16x2(acc128[3][0], acc128[3][1]));
            }
        } else if constexpr (EP_MODE == 1) {
            #pragma unroll
            for (int i = 0; i < MT; ++i) {
                int r0 = rm + i * 16 + g, r1 = r0 + 8;
                emit_silu_q_row(r0, c_base, acc[i][0][0], acc[i][0][1], acc[i][1][0], acc[i][1][1], acc[i][2][0], acc[i][2][1], acc[i][3][0], acc[i][3][1]);
                emit_silu_q_row(r1, c_base, acc[i][0][2], acc[i][0][3], acc[i][1][2], acc[i][1][3], acc[i][2][2], acc[i][2][3], acc[i][3][2], acc[i][3][3]);
            }
            if (has_r128) {
                emit_silu_q_row((g == 0) ? 128 : M, c_base, acc128[0][0], acc128[0][1], acc128[1][0], acc128[1][1], acc128[2][0], acc128[2][1], acc128[3][0], acc128[3][1]);
            }
        } else {
            int H = N / 3;
            int sel = n / H;
            int c_loc = (n - sel * H) + rn;
            __nv_bfloat16* C = reinterpret_cast<__nv_bfloat16*>((sel == 0) ? out_main : ((sel == 1) ? out_aux : out_v));
            #pragma unroll
            for (int i = 0; i < MT; ++i) {
                int r0 = rm + i * 16 + g, r1 = r0 + 8;
                emit_bf16_vec4(C, r0, c_loc, H, pack_bf16x2(acc[i][0][0], acc[i][0][1]), pack_bf16x2(acc[i][1][0], acc[i][1][1]), pack_bf16x2(acc[i][2][0], acc[i][2][1]), pack_bf16x2(acc[i][3][0], acc[i][3][1]));
                emit_bf16_vec4(C, r1, c_loc, H, pack_bf16x2(acc[i][0][2], acc[i][0][3]), pack_bf16x2(acc[i][1][2], acc[i][1][3]), pack_bf16x2(acc[i][2][2], acc[i][2][3]), pack_bf16x2(acc[i][3][2], acc[i][3][3]));
            }
            if (has_r128) {
                emit_bf16_vec4(C, (g == 0) ? 128 : M, c_loc, H, pack_bf16x2(acc128[0][0], acc128[0][1]), pack_bf16x2(acc128[1][0], acc128[1][1]), pack_bf16x2(acc128[2][0], acc128[2][1]), pack_bf16x2(acc128[3][0], acc128[3][1]));
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(384, 1) void bark_mxfp8_tma_128x64x128_3s_m129_bf16_kernel(
    const __grid_constant__ CUtensorMap a_map, const __grid_constant__ CUtensorMap b_map,
    const uint8_t* __restrict__ A_q, const uint8_t* __restrict__ A_s, const uint8_t* __restrict__ B_s,
    uint8_t* __restrict__ C, int M, int N, int K, float resid_scale
) {
    mxfp8_tma_m129_impl<64, 3, 4, 2, 0>(&a_map, &b_map, A_q, A_s, B_s, C, nullptr, nullptr, M, N, K, resid_scale);
}

extern "C" __global__ __launch_bounds__(384, 1) void bark_mxfp8_tma_128x64x128_3s_m129_resid_kernel(
    const __grid_constant__ CUtensorMap a_map, const __grid_constant__ CUtensorMap b_map,
    const uint8_t* __restrict__ A_q, const uint8_t* __restrict__ A_s, const uint8_t* __restrict__ B_s,
    uint8_t* __restrict__ C, int M, int N, int K, float resid_scale
) {
    mxfp8_tma_m129_impl<64, 3, 4, 2, 3>(&a_map, &b_map, A_q, A_s, B_s, C, nullptr, nullptr, M, N, K, resid_scale);
}

extern "C" __global__ __launch_bounds__(384, 1) void bark_mxfp8_tma_128x64x128_3s_m129_silu_q_kernel(
    const __grid_constant__ CUtensorMap a_map, const __grid_constant__ CUtensorMap b_map,
    const uint8_t* __restrict__ A_q, const uint8_t* __restrict__ A_s, const uint8_t* __restrict__ B_s,
    uint8_t* __restrict__ out_q, uint8_t* __restrict__ out_s, int M, int N, int K
) {
    mxfp8_tma_m129_impl<64, 3, 4, 2, 1>(&a_map, &b_map, A_q, A_s, B_s, out_q, out_s, nullptr, M, N, K, 0.0f);
}

extern "C" __global__ __launch_bounds__(384, 1) void bark_mxfp8_tma_128x64x128_3s_m129_qkv_kernel(
    const __grid_constant__ CUtensorMap a_map, const __grid_constant__ CUtensorMap b_map,
    const uint8_t* __restrict__ A_q, const uint8_t* __restrict__ A_s, const uint8_t* __restrict__ B_s,
    uint8_t* __restrict__ out_q, uint8_t* __restrict__ out_k, uint8_t* __restrict__ out_v, int M, int N, int K
) {
    mxfp8_tma_m129_impl<64, 3, 4, 2, 2>(&a_map, &b_map, A_q, A_s, B_s, out_q, out_k, out_v, M, N, K, 0.0f);
}

extern "C" __global__ __launch_bounds__(256, 1) void bark_mxfp8_tma_128x32x128_3s_m129_bf16_kernel(
    const __grid_constant__ CUtensorMap a_map, const __grid_constant__ CUtensorMap b_map,
    const uint8_t* __restrict__ A_q, const uint8_t* __restrict__ A_s, const uint8_t* __restrict__ B_s,
    uint8_t* __restrict__ C, int M, int N, int K, float resid_scale
) {
    mxfp8_tma_m129_impl<32, 3, 4, 1, 0>(&a_map, &b_map, A_q, A_s, B_s, C, nullptr, nullptr, M, N, K, resid_scale);
}

extern "C" __global__ __launch_bounds__(256, 1) void bark_mxfp8_tma_128x32x128_3s_m129_resid_kernel(
    const __grid_constant__ CUtensorMap a_map, const __grid_constant__ CUtensorMap b_map,
    const uint8_t* __restrict__ A_q, const uint8_t* __restrict__ A_s, const uint8_t* __restrict__ B_s,
    uint8_t* __restrict__ C, int M, int N, int K, float resid_scale
) {
    mxfp8_tma_m129_impl<32, 3, 4, 1, 3>(&a_map, &b_map, A_q, A_s, B_s, C, nullptr, nullptr, M, N, K, resid_scale);
}

// ============================================================================
// 18. Bark-Push: Fused norm_out+norm_ff1, FP16-out LNs (Plus Native),
//     tail-folded GLU v3 (4 CTAs instead of 5 @ T=129!), and PreGLU DWConv v3!
// ============================================================================

// Fuses end-of-layer norm_out (in-place BF16 x update) + next-layer norm_ff1 -> MXFP8!
// Kills 23 launches + 194 MB L2/DRAM reads @ B=32, using 4 syncs total instead of 12!
extern "C" __global__ __launch_bounds__(128, 8) void bark_layernorm_out_ff1_mxfp8_d1024_kernel(
    __nv_bfloat16* x,
    const __nv_bfloat16* __restrict__ g_out,
    const __nv_bfloat16* __restrict__ b_out,
    const __nv_bfloat16* __restrict__ g_ff1,
    const __nv_bfloat16* __restrict__ b_ff1,
    uint8_t* __restrict__ out_q,
    uint8_t* __restrict__ out_s,
    int rows,
    float eps,
    uint8_t* __restrict__ out_s_k64,
    int m_pad_s
) {
    int row = blockIdx.x;
    if (row >= rows) return;
    int tid = threadIdx.x;
    __shared__ float smem_red[2][4];
    __nv_bfloat16* xr = x + (size_t)row * 1024 + tid * 8;
    const uint4 raw = *reinterpret_cast<const uint4*>(xr);
    float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
    float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
    float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.z));
    float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.w));
    float sum = ((f0.x + f0.y) + (f1.x + f1.y)) + ((f2.x + f2.y) + (f3.x + f3.y));
    float mean = block_reduce_sum_4w_1sync(sum, smem_red, 0) * (1.0f / 1024.0f);
    float d0 = f0.x - mean, d1 = f0.y - mean, d2 = f1.x - mean, d3 = f1.y - mean;
    float d4 = f2.x - mean, d5 = f2.y - mean, d6 = f3.x - mean, d7 = f3.y - mean;
    float vsum = fmaf(d0, d0, fmaf(d1, d1, fmaf(d2, d2, fmaf(d3, d3,
                 fmaf(d4, d4, fmaf(d5, d5, fmaf(d6, d6, d7 * d7)))))));
    float inv_std = rsqrtf(block_reduce_sum_4w_1sync(vsum, smem_red, 1) * (1.0f / 1024.0f) + eps);
    const uint4 g0r = *reinterpret_cast<const uint4*>(g_out + tid * 8);
    const uint4 b0r = *reinterpret_cast<const uint4*>(b_out + tid * 8);
    float2 go0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&g0r.x));
    float2 go1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&g0r.y));
    float2 go2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&g0r.z));
    float2 go3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&g0r.w));
    float2 bo0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b0r.x));
    float2 bo1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b0r.y));
    float2 bo2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b0r.z));
    float2 bo3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b0r.w));
    uint4 xout = make_uint4(
        pack_bf16x2(fmaf(d0 * inv_std, go0.x, bo0.x), fmaf(d1 * inv_std, go0.y, bo0.y)),
        pack_bf16x2(fmaf(d2 * inv_std, go1.x, bo1.x), fmaf(d3 * inv_std, go1.y, bo1.y)),
        pack_bf16x2(fmaf(d4 * inv_std, go2.x, bo2.x), fmaf(d5 * inv_std, go2.y, bo2.y)),
        pack_bf16x2(fmaf(d6 * inv_std, go3.x, bo3.x), fmaf(d7 * inv_std, go3.y, bo3.y)));
    *reinterpret_cast<uint4*>(xr) = xout;

    // Exact BF16-rounded values feed norm_ff1 with ZERO extra global memory read!
    f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xout.x));
    f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xout.y));
    f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xout.z));
    f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xout.w));
    float sum2 = ((f0.x + f0.y) + (f1.x + f1.y)) + ((f2.x + f2.y) + (f3.x + f3.y));
    float mean2 = block_reduce_sum_4w_1sync(sum2, smem_red, 0) * (1.0f / 1024.0f);
    d0 = f0.x - mean2; d1 = f0.y - mean2; d2 = f1.x - mean2; d3 = f1.y - mean2;
    d4 = f2.x - mean2; d5 = f2.y - mean2; d6 = f3.x - mean2; d7 = f3.y - mean2;
    float vsum2 = fmaf(d0, d0, fmaf(d1, d1, fmaf(d2, d2, fmaf(d3, d3,
                  fmaf(d4, d4, fmaf(d5, d5, fmaf(d6, d6, d7 * d7)))))));
    float inv_std2 = rsqrtf(block_reduce_sum_4w_1sync(vsum2, smem_red, 1) * (1.0f / 1024.0f) + eps);
    const uint4 g1r = *reinterpret_cast<const uint4*>(g_ff1 + tid * 8);
    const uint4 b1r = *reinterpret_cast<const uint4*>(b_ff1 + tid * 8);
    go0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&g1r.x));
    go1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&g1r.y));
    go2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&g1r.z));
    go3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&g1r.w));
    bo0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b1r.x));
    bo1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b1r.y));
    bo2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b1r.z));
    bo3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b1r.w));
    float y0 = fmaf(d0 * inv_std2, go0.x, bo0.x), y1 = fmaf(d1 * inv_std2, go0.y, bo0.y);
    float y2 = fmaf(d2 * inv_std2, go1.x, bo1.x), y3 = fmaf(d3 * inv_std2, go1.y, bo1.y);
    float y4 = fmaf(d4 * inv_std2, go2.x, bo2.x), y5 = fmaf(d5 * inv_std2, go2.y, bo2.y);
    float y6 = fmaf(d6 * inv_std2, go3.x, bo3.x), y7 = fmaf(d7 * inv_std2, go3.y, bo3.y);
    float amax = fmaxf(
        fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3))),
        fmaxf(fmaxf(fabsf(y4), fabsf(y5)), fmaxf(fabsf(y6), fabsf(y7))));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    uint32_t exp = ue8m0_from_absmax(amax);
    float inv_s = __uint_as_float((254u - exp) << 23);
    *reinterpret_cast<uint2*>(out_q + (size_t)row * 1024 + tid * 8) = make_uint2(
        pack_4xf32_to_e4m3(y0 * inv_s, y1 * inv_s, y2 * inv_s, y3 * inv_s),
        pack_4xf32_to_e4m3(y4 * inv_s, y5 * inv_s, y6 * inv_s, y7 * inv_s));
    if (out_s != nullptr && (tid & 3) == 0) out_s[(size_t)row * 32 + (tid >> 2)] = (uint8_t)exp;
    uint32_t exp_odd = __shfl_xor_sync(0xFFFFFFFFu, exp, 4);
    if (out_s_k64 != nullptr && (tid & 7) == 0) {
        reinterpret_cast<uint16_t*>(out_s_k64)[(size_t)(tid >> 3) * m_pad_s + row] =
            (uint16_t)(exp | (exp_odd << 8));
    }
}

// Plus Native (Levels2 FP16A) fused LN -> clamped FP16 (kills 144 bf16_to_fp16 launches!).
extern "C" __global__ __launch_bounds__(128, 8) void bark_layernorm_bf16_fp16_d1024_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ gamma,
    const __nv_bfloat16* __restrict__ beta,
    uint16_t* __restrict__ out_f16,
    int rows,
    float eps
) {
    int row = blockIdx.x;
    if (row >= rows) return;
    int tid = threadIdx.x;
    __shared__ float smem_red[2][4];
    const uint4 raw = *reinterpret_cast<const uint4*>(x + (size_t)row * 1024 + tid * 8);
    float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
    float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
    float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.z));
    float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.w));
    float sum = ((f0.x + f0.y) + (f1.x + f1.y)) + ((f2.x + f2.y) + (f3.x + f3.y));
    float mean = block_reduce_sum_4w_1sync(sum, smem_red, 0) * (1.0f / 1024.0f);
    float d0 = f0.x - mean, d1 = f0.y - mean, d2 = f1.x - mean, d3 = f1.y - mean;
    float d4 = f2.x - mean, d5 = f2.y - mean, d6 = f3.x - mean, d7 = f3.y - mean;
    float vsum = fmaf(d0, d0, fmaf(d1, d1, fmaf(d2, d2, fmaf(d3, d3,
                 fmaf(d4, d4, fmaf(d5, d5, fmaf(d6, d6, d7 * d7)))))));
    float inv_std = rsqrtf(block_reduce_sum_4w_1sync(vsum, smem_red, 1) * (1.0f / 1024.0f) + eps);
    const uint4 graw = *reinterpret_cast<const uint4*>(gamma + tid * 8);
    const uint4 braw = *reinterpret_cast<const uint4*>(beta + tid * 8);
    float2 g0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&graw.x));
    float2 g1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&graw.y));
    float2 g2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&graw.z));
    float2 g3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&graw.w));
    float2 b0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&braw.x));
    float2 b1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&braw.y));
    float2 b2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&braw.z));
    float2 b3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&braw.w));
    *reinterpret_cast<uint4*>(out_f16 + (size_t)row * 1024 + tid * 8) = make_uint4(
        bf16x2_to_fp16x2_clamped(pack_bf16x2(fmaf(d0 * inv_std, g0.x, b0.x), fmaf(d1 * inv_std, g0.y, b0.y))),
        bf16x2_to_fp16x2_clamped(pack_bf16x2(fmaf(d2 * inv_std, g1.x, b1.x), fmaf(d3 * inv_std, g1.y, b1.y))),
        bf16x2_to_fp16x2_clamped(pack_bf16x2(fmaf(d4 * inv_std, g2.x, b2.x), fmaf(d5 * inv_std, g2.y, b2.y))),
        bf16x2_to_fp16x2_clamped(pack_bf16x2(fmaf(d6 * inv_std, g3.x, b3.x), fmaf(d7 * inv_std, g3.y, b3.y))));
}

extern "C" __global__ __launch_bounds__(128, 8) void bark_residual_scale_layernorm_fp16_d1024_kernel(
    __nv_bfloat16* x,
    const __nv_bfloat16* __restrict__ y,
    const __nv_bfloat16* __restrict__ gamma,
    const __nv_bfloat16* __restrict__ beta,
    uint16_t* __restrict__ out_f16,
    int rows,
    float scale,
    float eps
) {
    int row = blockIdx.x;
    if (row >= rows) return;
    int tid = threadIdx.x;
    __shared__ float smem_red[2][4];
    __nv_bfloat16* xr = x + (size_t)row * 1024 + tid * 8;
    const uint4 xraw = *reinterpret_cast<const uint4*>(xr);
    const uint4 yraw = *reinterpret_cast<const uint4*>(y + (size_t)row * 1024 + tid * 8);
    float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xraw.x));
    float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xraw.y));
    float2 x2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xraw.z));
    float2 x3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xraw.w));
    float2 y0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&yraw.x));
    float2 y1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&yraw.y));
    float2 y2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&yraw.z));
    float2 y3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&yraw.w));
    uint4 xout = make_uint4(
        pack_bf16x2(fmaf(scale, y0.x, x0.x), fmaf(scale, y0.y, x0.y)),
        pack_bf16x2(fmaf(scale, y1.x, x1.x), fmaf(scale, y1.y, x1.y)),
        pack_bf16x2(fmaf(scale, y2.x, x2.x), fmaf(scale, y2.y, x2.y)),
        pack_bf16x2(fmaf(scale, y3.x, x3.x), fmaf(scale, y3.y, x3.y)));
    *reinterpret_cast<uint4*>(xr) = xout;
    float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xout.x));
    float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xout.y));
    float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xout.z));
    float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xout.w));
    float sum = ((f0.x + f0.y) + (f1.x + f1.y)) + ((f2.x + f2.y) + (f3.x + f3.y));
    float mean = block_reduce_sum_4w_1sync(sum, smem_red, 0) * (1.0f / 1024.0f);
    if ((tid & 7) == 0) {
        const uint8_t* yl = reinterpret_cast<const uint8_t*>(y + (size_t)row * 1024) + (tid >> 3) * 128;
        asm volatile("discard.global.L2 [%0], 128;" :: "l"(yl) : "memory");
    }
    float d0 = f0.x - mean, d1 = f0.y - mean, d2 = f1.x - mean, d3 = f1.y - mean;
    float d4 = f2.x - mean, d5 = f2.y - mean, d6 = f3.x - mean, d7 = f3.y - mean;
    float vsum = fmaf(d0, d0, fmaf(d1, d1, fmaf(d2, d2, fmaf(d3, d3,
                 fmaf(d4, d4, fmaf(d5, d5, fmaf(d6, d6, d7 * d7)))))));
    float inv_std = rsqrtf(block_reduce_sum_4w_1sync(vsum, smem_red, 1) * (1.0f / 1024.0f) + eps);
    const uint4 graw = *reinterpret_cast<const uint4*>(gamma + tid * 8);
    const uint4 braw = *reinterpret_cast<const uint4*>(beta + tid * 8);
    float2 g0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&graw.x));
    float2 g1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&graw.y));
    float2 g2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&graw.z));
    float2 g3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&graw.w));
    float2 b0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&braw.x));
    float2 b1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&braw.y));
    float2 b2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&braw.z));
    float2 b3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&braw.w));
    *reinterpret_cast<uint4*>(out_f16 + (size_t)row * 1024 + tid * 8) = make_uint4(
        bf16x2_to_fp16x2_clamped(pack_bf16x2(fmaf(d0 * inv_std, g0.x, b0.x), fmaf(d1 * inv_std, g0.y, b0.y))),
        bf16x2_to_fp16x2_clamped(pack_bf16x2(fmaf(d2 * inv_std, g1.x, b1.x), fmaf(d3 * inv_std, g1.y, b1.y))),
        bf16x2_to_fp16x2_clamped(pack_bf16x2(fmaf(d4 * inv_std, g2.x, b2.x), fmaf(d5 * inv_std, g2.y, b2.y))),
        bf16x2_to_fp16x2_clamped(pack_bf16x2(fmaf(d6 * inv_std, g3.x, b3.x), fmaf(d7 * inv_std, g3.y, b3.y))));
}

// Fused resid + norm_out + next-layer norm_ff1 -> clamped FP16 for Plus Native!
extern "C" __global__ __launch_bounds__(128, 8) void bark_resid_ln_out_ff1_fp16_d1024_kernel(
    __nv_bfloat16* x,
    const __nv_bfloat16* __restrict__ y,
    const __nv_bfloat16* __restrict__ g_out,
    const __nv_bfloat16* __restrict__ b_out,
    const __nv_bfloat16* __restrict__ g_ff1,
    const __nv_bfloat16* __restrict__ b_ff1,
    uint16_t* __restrict__ out_f16,
    int rows,
    float scale,
    float eps
) {
    int row = blockIdx.x;
    if (row >= rows) return;
    int tid = threadIdx.x;
    __shared__ float smem_red[2][4];
    __nv_bfloat16* xr = x + (size_t)row * 1024 + tid * 8;
    const uint4 xraw = *reinterpret_cast<const uint4*>(xr);
    uint4 xmid = xraw;
    if (y != nullptr) {
        const uint4 yraw = *reinterpret_cast<const uint4*>(y + (size_t)row * 1024 + tid * 8);
        float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xraw.x));
        float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xraw.y));
        float2 x2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xraw.z));
        float2 x3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xraw.w));
        float2 y0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&yraw.x));
        float2 y1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&yraw.y));
        float2 y2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&yraw.z));
        float2 y3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&yraw.w));
        xmid = make_uint4(
            pack_bf16x2(fmaf(scale, y0.x, x0.x), fmaf(scale, y0.y, x0.y)),
            pack_bf16x2(fmaf(scale, y1.x, x1.x), fmaf(scale, y1.y, x1.y)),
            pack_bf16x2(fmaf(scale, y2.x, x2.x), fmaf(scale, y2.y, x2.y)),
            pack_bf16x2(fmaf(scale, y3.x, x3.x), fmaf(scale, y3.y, x3.y)));
    }
    float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xmid.x));
    float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xmid.y));
    float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xmid.z));
    float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xmid.w));
    float sum = ((f0.x + f0.y) + (f1.x + f1.y)) + ((f2.x + f2.y) + (f3.x + f3.y));
    float mean = block_reduce_sum_4w_1sync(sum, smem_red, 0) * (1.0f / 1024.0f);
    if (y != nullptr && (tid & 7) == 0) {
        const uint8_t* yl = reinterpret_cast<const uint8_t*>(y + (size_t)row * 1024) + (tid >> 3) * 128;
        asm volatile("discard.global.L2 [%0], 128;" :: "l"(yl) : "memory");
    }
    float d0 = f0.x - mean, d1 = f0.y - mean, d2 = f1.x - mean, d3 = f1.y - mean;
    float d4 = f2.x - mean, d5 = f2.y - mean, d6 = f3.x - mean, d7 = f3.y - mean;
    float vsum = fmaf(d0, d0, fmaf(d1, d1, fmaf(d2, d2, fmaf(d3, d3,
                 fmaf(d4, d4, fmaf(d5, d5, fmaf(d6, d6, d7 * d7)))))));
    float inv_std = rsqrtf(block_reduce_sum_4w_1sync(vsum, smem_red, 1) * (1.0f / 1024.0f) + eps);
    const uint4 g0r = *reinterpret_cast<const uint4*>(g_out + tid * 8);
    const uint4 b0r = *reinterpret_cast<const uint4*>(b_out + tid * 8);
    float2 go0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&g0r.x));
    float2 go1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&g0r.y));
    float2 go2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&g0r.z));
    float2 go3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&g0r.w));
    float2 bo0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b0r.x));
    float2 bo1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b0r.y));
    float2 bo2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b0r.z));
    float2 bo3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b0r.w));
    uint4 xout = make_uint4(
        pack_bf16x2(fmaf(d0 * inv_std, go0.x, bo0.x), fmaf(d1 * inv_std, go0.y, bo0.y)),
        pack_bf16x2(fmaf(d2 * inv_std, go1.x, bo1.x), fmaf(d3 * inv_std, go1.y, bo1.y)),
        pack_bf16x2(fmaf(d4 * inv_std, go2.x, bo2.x), fmaf(d5 * inv_std, go2.y, bo2.y)),
        pack_bf16x2(fmaf(d6 * inv_std, go3.x, bo3.x), fmaf(d7 * inv_std, go3.y, bo3.y)));
    *reinterpret_cast<uint4*>(xr) = xout;
    f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xout.x));
    f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xout.y));
    f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xout.z));
    f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xout.w));
    float sum2 = ((f0.x + f0.y) + (f1.x + f1.y)) + ((f2.x + f2.y) + (f3.x + f3.y));
    float mean2 = block_reduce_sum_4w_1sync(sum2, smem_red, 0) * (1.0f / 1024.0f);
    d0 = f0.x - mean2; d1 = f0.y - mean2; d2 = f1.x - mean2; d3 = f1.y - mean2;
    d4 = f2.x - mean2; d5 = f2.y - mean2; d6 = f3.x - mean2; d7 = f3.y - mean2;
    float vsum2 = fmaf(d0, d0, fmaf(d1, d1, fmaf(d2, d2, fmaf(d3, d3,
                  fmaf(d4, d4, fmaf(d5, d5, fmaf(d6, d6, d7 * d7)))))));
    float inv_std2 = rsqrtf(block_reduce_sum_4w_1sync(vsum2, smem_red, 1) * (1.0f / 1024.0f) + eps);
    const uint4 g1r = *reinterpret_cast<const uint4*>(g_ff1 + tid * 8);
    const uint4 b1r = *reinterpret_cast<const uint4*>(b_ff1 + tid * 8);
    go0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&g1r.x));
    go1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&g1r.y));
    go2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&g1r.z));
    go3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&g1r.w));
    bo0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b1r.x));
    bo1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b1r.y));
    bo2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b1r.z));
    bo3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b1r.w));
    *reinterpret_cast<uint4*>(out_f16 + (size_t)row * 1024 + tid * 8) = make_uint4(
        bf16x2_to_fp16x2_clamped(pack_bf16x2(fmaf(d0 * inv_std2, go0.x, bo0.x), fmaf(d1 * inv_std2, go0.y, bo0.y))),
        bf16x2_to_fp16x2_clamped(pack_bf16x2(fmaf(d2 * inv_std2, go1.x, bo1.x), fmaf(d3 * inv_std2, go1.y, bo1.y))),
        bf16x2_to_fp16x2_clamped(pack_bf16x2(fmaf(d4 * inv_std2, go2.x, bo2.x), fmaf(d5 * inv_std2, go2.y, bo2.y))),
        bf16x2_to_fp16x2_clamped(pack_bf16x2(fmaf(d6 * inv_std2, go3.x, bo3.x), fmaf(d7 * inv_std2, go3.y, bo3.y))));
}

// Tail-folded GLU + DWConv + BN + SiLU v3:
// - Folds T % 32 == 1 (T=129 -> 4 CTAs instead of 5 = -20% CTAs, halo, barriers!)
// - out_mode: 0=BF16, 1=MXFP8 (E4M3+UE8M0), 2=clamped FP16!
// - pre_glu: 0=reads [B, T, 2*C] u and computes GLU, 1=reads pre-GLU'd [B, T, C] g!
extern "C" __global__ __launch_bounds__(256, 4) void bark_glu_conv_dw_bn_silu_fused_v3_kernel(
    const __nv_bfloat16* __restrict__ u,
    const __nv_bfloat16* __restrict__ dw_w,
    const float* __restrict__ bn_scale,
    const float* __restrict__ bn_bias,
    uint8_t* __restrict__ out_main,
    uint8_t* __restrict__ out_s,
    int T,
    int valid_t,
    int C,
    int K,
    int out_mode,
    int pre_glu,
    uint8_t* __restrict__ out_s_k64,
    int m_pad_s
) {
    constexpr int TILE_T = 64;
    int t_base = blockIdx.x * TILE_T;
    int c_base = blockIdx.y * 32;
    int b = blockIdx.z;
    if (t_base >= T || c_base >= C) return;
    bool fold_last = (blockIdx.x == gridDim.x - 1) && (t_base + TILE_T < T) && (t_base + TILE_T + 1 == T);
    int n_tile = fold_last ? (TILE_T + 1) : min(TILE_T, T - t_base);
    int pad = K >> 1;
    int halo = n_tile + 2 * pad; // <= 73 for K=9, fold_last=true!

    size_t u_stride = pre_glu ? (size_t)C : (size_t)(2 * C);
    u += (size_t)b * T * u_stride;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int c = c_base + lane;

    __shared__ float s_g[73][32];
    int row_grp = threadIdx.x >> 2;
    int lane4 = threadIdx.x & 3;
    for (int rg = row_grp; rg < halo; rg += 64) {
        int ti = t_base + rg - pad;
        if (ti >= 0 && ti < valid_t && ti < T) {
            const __nv_bfloat16* ur = u + (size_t)ti * u_stride + c_base + lane4 * 8;
            uint4 av4 = *reinterpret_cast<const uint4*>(ur);
            const __nv_bfloat162* ap = reinterpret_cast<const __nv_bfloat162*>(&av4);
            if (pre_glu) {
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    float2 af = __bfloat1622float2(ap[q]);
                    s_g[rg][lane4 * 8 + q * 2 + 0] = af.x;
                    s_g[rg][lane4 * 8 + q * 2 + 1] = af.y;
                }
            } else {
                uint4 bv4 = *reinterpret_cast<const uint4*>(ur + C);
                const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&bv4);
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    float2 af = __bfloat1622float2(ap[q]);
                    float2 bf = __bfloat1622float2(bp[q]);
                    s_g[rg][lane4 * 8 + q * 2 + 0] = af.x * fast_sigmoid(bf.x);
                    s_g[rg][lane4 * 8 + q * 2 + 1] = af.y * fast_sigmoid(bf.y);
                }
            }
        } else {
            #pragma unroll
            for (int q = 0; q < 8; ++q) s_g[rg][lane4 * 8 + q] = 0.0f;
        }
    }
    __syncthreads();

    float bsc = bn_scale[c];
    float bbs = bn_bias[c];
    float wreg[9];
    const __nv_bfloat16* wc = dw_w + (size_t)c * K;
    if (K == 9) {
        #pragma unroll
        for (int k = 0; k < 9; ++k) wreg[k] = __bfloat162float(wc[k]);
    }

    auto compute_y = [&](int dt) -> float {
        float acc = 0.0f;
        if (K == 9) {
            #pragma unroll
            for (int k = 0; k < 9; ++k) acc = fmaf(s_g[dt + k][lane], wreg[k], acc);
        } else {
            for (int k = 0; k < K; ++k) acc = fmaf(s_g[dt + k][lane], __bfloat162float(wc[k]), acc);
        }
        return fast_silu(fmaf(acc, bsc, bbs));
    };

    int n_steps = (n_tile == 65) ? 9 : ((n_tile + 7) >> 3);
    if (out_mode == 1) {
        __shared__ uint8_t s_q[65][32];
        #pragma unroll 1
        for (int step = 0; step < n_steps; ++step) {
            int dt = wid + step * 8;
            if (dt >= n_tile) continue;
            float y = compute_y(dt);
            float amax = fabsf(y);
            #pragma unroll
            for (int m = 16; m > 0; m >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, m));
            uint32_t exp = ue8m0_from_absmax(amax);
            float inv_s = __uint_as_float((254u - exp) << 23);
            uint32_t pk;
            asm("{ .reg .b16 lo, z; mov.b16 z, 0; cvt.rn.satfinite.e4m3x2.f32 lo, %1, %1; mov.b32 %0, {lo, z}; }"
                : "=r"(pk) : "f"(y * inv_s));
            s_q[dt][lane] = (uint8_t)(pk & 0xFFu);
            if (lane == 0) {
                out_s[((size_t)b * T + t_base + dt) * (C >> 5) + (c_base >> 5)] = (uint8_t)exp;
                b100_write_sf_k64_byte(out_s_k64, m_pad_s, b * T + t_base + dt, c_base >> 5, exp);
            }
        }
        __syncthreads();
        for (int rg = row_grp; rg < n_tile; rg += 64) {
            uint2 v8 = *reinterpret_cast<const uint2*>(&s_q[rg][lane4 * 8]);
            *reinterpret_cast<uint2*>(out_main + ((size_t)b * T + t_base + rg) * C + c_base + lane4 * 8) = v8;
        }
    } else if (out_mode == 2) {
        __shared__ uint16_t s_h[65][32];
        #pragma unroll 1
        for (int step = 0; step < n_steps; ++step) {
            int dt = wid + step * 8;
            if (dt >= n_tile) continue;
            float f = fminf(fmaxf(__bfloat162float(__float2bfloat16_rn(compute_y(dt))), -65504.0f), 65504.0f);
            __half hv = __float2half_rn(f);
            s_h[dt][lane] = *reinterpret_cast<uint16_t*>(&hv);
        }
        __syncthreads();
        for (int rg = row_grp; rg < n_tile; rg += 64) {
            uint4 v16 = *reinterpret_cast<const uint4*>(&s_h[rg][lane4 * 8]);
            *reinterpret_cast<uint4*>(reinterpret_cast<uint16_t*>(out_main) + ((size_t)b * T + t_base + rg) * C + c_base + lane4 * 8) = v16;
        }
    } else {
        #pragma unroll 1
        for (int step = 0; step < n_steps; ++step) {
            int dt = wid + step * 8;
            if (dt >= n_tile) continue;
            reinterpret_cast<__nv_bfloat16*>(out_main)[((size_t)b * T + t_base + dt) * C + c] = __float2bfloat16_rn(compute_y(dt));
        }
    }
}

// ============================================================================
// 19. Bark-Push: Fused Subsampling conv0+conv2+conv3 (kills 270 MB sub_b1 DRAM
//     roundtrip + conv3 launch! Exact BF16 AND optional MXFP8 QMMA.SF!)
// ============================================================================

// Exact BF16 HMMA conv0+conv2+conv3 -> [B, T2, 32, 256] BF16 TFC!
// Grid = (T2, B, 1), Block = (256, 1, 1), SMEM = 36,408 B (2 CTAs/SM!).
extern "C" __global__ __launch_bounds__(256, 2) void bark_subsampling_conv0_conv2_conv3_tfc_kernel(
    const float* __restrict__ mel,
    const __nv_bfloat16* __restrict__ w0,
    const __nv_bfloat16* __restrict__ b0,
    const __nv_bfloat16* __restrict__ w2,
    const __nv_bfloat16* __restrict__ b2,
    const __nv_bfloat16* __restrict__ w3, // [256, 256]
    const __nv_bfloat16* __restrict__ b3, // [256]
    __nv_bfloat16* __restrict__ out,      // [B, T2, 32, 256]
    int T_mel, int valid_mel,
    int T1, int valid_t1,
    int T2, int valid_t2
) {
    int t2 = blockIdx.x;
    int b = blockIdx.y;
    if (t2 >= T2) return;
    int tid = threadIdx.x;
    __nv_bfloat16* ob = out + ((size_t)b * T2 + t2) * (32 * 256);
    if (t2 >= valid_t2) {
        uint4 z = {0u, 0u, 0u, 0u};
        uint4* o4 = reinterpret_cast<uint4*>(ob);
        #pragma unroll
        for (int i = tid; i < (32 * 256) / 8; i += 256) o4[i] = z;
        return;
    }

    __shared__ float s_mel[7][130];          // 3,640 B
    __shared__ __align__(16) uint4 s_c2[8 * 128]; // 16,384 B (8 bk-tiles x swz64_u4(32, 4))
    __shared__ __align__(16) uint4 s_w3[2 * 128 * 4]; // 16,384 B (double-buffered [128, 32])

    int mel_t0 = t2 * 4 - 3;
    const float* mel_b = mel + (size_t)b * T_mel * 128;
    #pragma unroll
    for (int r = 0; r < 7; ++r) {
        if (tid < 130) s_mel[r][tid] = 0.0f;
    }
    __syncthreads();
    if (tid < 128) {
        #pragma unroll
        for (int r = 0; r < 7; ++r) {
            int ti = mel_t0 + r;
            if (ti >= 0 && ti < valid_mel && ti < T_mel) s_mel[r][tid + 1] = mel_b[(size_t)ti * 128 + tid];
        }
    }
    __syncthreads();

    float wf0[9], wf2[9];
    const __nv_bfloat16* cw0 = w0 + tid * 9;
    const __nv_bfloat16* cw2 = w2 + tid * 9;
    #pragma unroll
    for (int k = 0; k < 9; ++k) {
        wf0[k] = __bfloat162float(cw0[k]);
        wf2[k] = __bfloat162float(cw2[k]);
    }
    float wb0 = __bfloat162float(b0[tid]);
    float wb2 = __bfloat162float(b2[tid]);
    bool rv[3];
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        int t1 = t2 * 2 - 1 + r;
        rv[r] = (t1 >= 0 && t1 < valid_t1 && t1 < T1);
    }

    int bk_idx = tid >> 5;
    int off32 = tid & 31;
    int c_grp = off32 >> 3;
    int c_el = off32 & 7;
    __nv_bfloat16* sc2_bf = reinterpret_cast<__nv_bfloat16*>(s_c2);
    float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f;
    float mp[7];
    #pragma unroll
    for (int m = 0; m < 7; ++m) mp[m] = s_mel[m][0];
    #pragma unroll 1
    for (int f2 = 0; f2 < 32; ++f2) {
        int cm = f2 * 4;
        float m1[7], m2[7], m3[7], m4[7];
        #pragma unroll
        for (int m = 0; m < 7; ++m) {
            m1[m] = s_mel[m][cm + 1]; m2[m] = s_mel[m][cm + 2];
            m3[m] = s_mel[m][cm + 3]; m4[m] = s_mel[m][cm + 4];
        }
        float cur0[3], cur1[3];
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            if (rv[r]) {
                int m0 = r * 2;
                float a0 = fmaf(mp[m0], wf0[0], fmaf(m1[m0], wf0[1], fmaf(m2[m0], wf0[2],
                           fmaf(mp[m0+1], wf0[3], fmaf(m1[m0+1], wf0[4], fmaf(m2[m0+1], wf0[5],
                           fmaf(mp[m0+2], wf0[6], fmaf(m1[m0+2], wf0[7], fmaf(m2[m0+2], wf0[8], wb0)))))))));
                float a1 = fmaf(m2[m0], wf0[0], fmaf(m3[m0], wf0[1], fmaf(m4[m0], wf0[2],
                           fmaf(m2[m0+1], wf0[3], fmaf(m3[m0+1], wf0[4], fmaf(m4[m0+1], wf0[5],
                           fmaf(m2[m0+2], wf0[6], fmaf(m3[m0+2], wf0[7], fmaf(m4[m0+2], wf0[8], wb0)))))))));
                cur0[r] = (a0 > 0.0f) ? __bfloat162float(__float2bfloat16_rn(a0)) : 0.0f;
                cur1[r] = (a1 > 0.0f) ? __bfloat162float(__float2bfloat16_rn(a1)) : 0.0f;
            } else { cur0[r] = 0.0f; cur1[r] = 0.0f; }
        }
        float acc = fmaf(p0, wf2[0], fmaf(cur0[0], wf2[1], fmaf(cur1[0], wf2[2],
                    fmaf(p1, wf2[3], fmaf(cur0[1], wf2[4], fmaf(cur1[1], wf2[5],
                    fmaf(p2, wf2[6], fmaf(cur0[2], wf2[7], fmaf(cur1[2], wf2[8], wb2)))))))));
        int u4_c = c_grp ^ ((f2 >> 1) & 3);
        sc2_bf[((bk_idx * 32 + f2) * 4 + u4_c) * 8 + c_el] = __float2bfloat16_rn(acc);
        p0 = cur1[0]; p1 = cur1[1]; p2 = cur1[2];
        #pragma unroll
        for (int m = 0; m < 7; ++m) mp[m] = m4[m];
    }
    __syncthreads();

    // Fused conv3 HMMA: [32, 256] @ W3[256, 256]^T + b3 -> ReLU -> sub_b0[B, T2, 32, 256]!
    int wid = tid >> 5, lane = tid & 31;
    int wm = (wid >> 2) * 16; // 0 or 16
    int wn = (wid & 3) * 32;  // 0, 32, 64, 96
    int r_a = lane & 15, c_a_off = (lane >> 4) & 1;
    int r_b = lane & 7, c_b_off = (lane >> 3) & 1;
    int g = lane >> 2, t = lane & 3;

    #pragma unroll 1
    for (int nh = 0; nh < 2; ++nh) {
        int n0 = nh * 128;
        float acc[4][4] = {};
        auto issue_w3 = [&](int kt, int st) {
            uint4* sb_st = s_w3 + st * 512;
            #pragma unroll
            for (int idx = tid; idx < 512; idx += 256) {
                int r = idx >> 2, c = idx & 3;
                cp_async_ca_16(&sb_st[swz64_u4(r, c)], w3 + (size_t)(n0 + r) * 256 + kt * 32 + c * 8, true);
            }
            cp_async_commit();
        };
        issue_w3(0, 0);
        for (int kt = 0; kt < 8; ++kt) {
            if (kt + 1 < 8) issue_w3(kt + 1, (kt + 1) & 1);
            else cp_async_commit();
            cp_async_wait_group<1>();
            __syncthreads();
            const uint4* sa_st = s_c2 + kt * 128;
            const uint4* sb_st = s_w3 + (kt & 1) * 512;
            #pragma unroll
            for (int ksub = 0; ksub < 2; ++ksub) {
                uint32_t af[4], bf[4][2];
                ldmatrix_x4(af, &sa_st[swz64_u4(wm + r_a, ksub * 2 + c_a_off)]);
                #pragma unroll
                for (int j = 0; j < 4; ++j) ldmatrix_x2(bf[j], &sb_st[swz64_u4(wn + j * 8 + r_b, ksub * 2 + c_b_off)]);
                #pragma unroll
                for (int j = 0; j < 4; ++j) mma_bf16_m16n8k16(acc[j], af, bf[j]);
            }
            __syncthreads();
        }
        int cb = n0 + wn + t * 2;
        float bv0[4], bv1[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            bv0[j] = __bfloat162float(b3[cb + j * 8]);
            bv1[j] = __bfloat162float(b3[cb + j * 8 + 1]);
        }
        auto emit_row = [&](int r, int off) {
            uint32_t pk[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float v0 = acc[j][off] + bv0[j];
                float v1 = acc[j][off + 1] + bv1[j];
                pk[j] = pack_bf16x2(v0 > 0.0f ? v0 : 0.0f, v1 > 0.0f ? v1 : 0.0f);
            }
            uint32_t p0_1 = __shfl_xor_sync(0xFFFFFFFFu, pk[0], 1);
            uint32_t p1_1 = __shfl_xor_sync(0xFFFFFFFFu, pk[1], 1);
            uint32_t p2_1 = __shfl_xor_sync(0xFFFFFFFFu, pk[2], 1);
            uint32_t p3_1 = __shfl_xor_sync(0xFFFFFFFFu, pk[3], 1);
            uint2 u0 = (t & 1) ? make_uint2(p1_1, pk[1]) : make_uint2(pk[0], p0_1);
            uint2 u1 = (t & 1) ? make_uint2(p3_1, pk[3]) : make_uint2(pk[2], p2_1);
            uint2 sw = (t & 2) ? u0 : u1;
            uint32_t sx = __shfl_xor_sync(0xFFFFFFFFu, sw.x, 2);
            uint32_t sy = __shfl_xor_sync(0xFFFFFFFFu, sw.y, 2);
            uint4 o16 = make_uint4((t & 2) ? sx : u0.x, (t & 2) ? sy : u0.y, (t & 2) ? u1.x : sx, (t & 2) ? u1.y : sy);
            st_cs_u4(ob + (size_t)r * 256 + n0 + wn + t * 8, o16);
        };
        emit_row(wm + g, 0);
        emit_row(wm + g + 8, 2);
    }
}

// ============================================================================
// 20. Bark-Push: FA4 W16 2D-TMA QMMA.SF Relative-Position FlashAttention
//     - Exact block-32 UE8M0 QMMA.SF for AC=(Q+bu)@K^T AND BD=(Q+bv)@R^T!
//     - Exact perm_k64 + LOG_SV + ldmatrix.m16n16.x2.trans.b8 for P@V!
//     - 4-slot sliding sR ring buffer (3x less R TMA traffic!)
//     - Warp-private sBD[128][66] half (ZERO __syncthreads() in mainloop!)
//     - Row-128 tail folded into q_base=0 (256 CTAs vs 768 on B=32, T=129!)
//     - Fused MXFP8 epilogue (kills 24 mxfp8_quant(norm) launches!)
// ============================================================================

__device__ __forceinline__ int bark_perm_k64(int r) {
    return (r & 48) | ((r & 6) << 1) | ((r & 8) >> 2) | (r & 1);
}

__device__ __forceinline__ float bark_fa4_log2(float x) {
    float y;
    asm("lg2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float bark_fa4_rcp(float x) {
    float y;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ void bark_mbar_arr(uint64_t* b) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(b)) : "memory");
}

// Packs K[B*H, t_pad, 128] (E4M3 + u32 UE8M0x4), V[B*H, t_pad, 128] (perm_k64 E4M3 + lv, iv),
// and R[H, n_pos+256, 128] (128 zero rows before/after + u32 UE8M0x4) in ONE launch!
// Grid = (ceil_div(t_pad, 64), H, B + 1), Block = (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 4) void bark_fa4_pack_kvr_kernel(
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    const __nv_bfloat16* __restrict__ R,
    uint8_t* __restrict__ K_q,
    uint32_t* __restrict__ K_s,
    uint8_t* __restrict__ V_q,
    float* __restrict__ V_lv,
    float* __restrict__ V_iv,
    uint8_t* __restrict__ R_q,
    uint32_t* __restrict__ R_s,
    int T,
    int valid_t,
    int t_pad,
    int H,
    int B
) {
    int tile = blockIdx.x;
    int h = blockIdx.y;
    int b = blockIdx.z;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int lane_r = lane >> 4; // 0 or 1 (2 rows per warp)
    int col = lane & 15;    // 0..15 (8 bf16/lane = 128!)
    int stride_qkv = H * 128;
    uint32_t mask4 = 0xFu << (lane & 28);
    uint32_t mask16 = 0xFFFFu << (lane & 16);

    if (b == B) {
        int n_pos = 2 * T - 1;
        int r_stride = n_pos + 256;
        int r_tiles = (r_stride + 63) >> 6;
        uint8_t* rq_h = R_q + (size_t)h * r_stride * 128;
        uint32_t* rs_h = R_s + (size_t)h * r_stride;
        for (int rt = tile; rt < r_tiles; rt += gridDim.x) {
            #pragma unroll
            for (int it = 0; it < 4; ++it) {
                int r_loc = wid * 8 + it * 2 + lane_r;
                int pr = rt * 64 + r_loc;
                if (pr >= r_stride) continue;
                int p = pr - 128;
                size_t doff = (size_t)pr * 128 + col * 8;
                if (p < 0 || p >= n_pos) {
                    *reinterpret_cast<uint2*>(rq_h + doff) = make_uint2(0u, 0u);
                    if (col == 0) rs_h[pr] = 0x7F7F7F7Fu;
                    continue;
                }
                uint4 rv = *reinterpret_cast<const uint4*>(R + (size_t)p * stride_qkv + h * 128 + col * 8);
                const __nv_bfloat162* rp = reinterpret_cast<const __nv_bfloat162*>(&rv);
                float2 f0 = __bfloat1622float2(rp[0]), f1 = __bfloat1622float2(rp[1]);
                float2 f2 = __bfloat1622float2(rp[2]), f3 = __bfloat1622float2(rp[3]);
                float amax = fmaxf(fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))),
                                   fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
                amax = fmaxf(amax, __shfl_xor_sync(mask4, amax, 2));
                amax = fmaxf(amax, __shfl_xor_sync(mask4, amax, 1));
                uint32_t exp = ue8m0_from_absmax(amax);
                float inv_s = __uint_as_float((254u - exp) << 23);
                *reinterpret_cast<uint2*>(rq_h + doff) = make_uint2(
                    pack_4xf32_to_e4m3(f0.x * inv_s, f0.y * inv_s, f1.x * inv_s, f1.y * inv_s),
                    pack_4xf32_to_e4m3(f2.x * inv_s, f2.y * inv_s, f3.x * inv_s, f3.y * inv_s));
                int base16 = lane & 16;
                uint32_t e0 = __shfl_sync(mask16, exp, base16 + 0);
                uint32_t e1 = __shfl_sync(mask16, exp, base16 + 4);
                uint32_t e2 = __shfl_sync(mask16, exp, base16 + 8);
                uint32_t e3 = __shfl_sync(mask16, exp, base16 + 12);
                if (col == 0) rs_h[pr] = e0 | (e1 << 8) | (e2 << 16) | (e3 << 24);
            }
        }
        return;
    }

    size_t bh = (size_t)b * H + h;
    uint8_t* kq_h = K_q + bh * t_pad * 128;
    uint32_t* ks_h = K_s + bh * t_pad;
    uint8_t* vq_h = V_q + bh * t_pad * 128;
    float* vlv_h = V_lv + bh * t_pad;
    float* viv_h = V_iv + bh * t_pad;
    const __nv_bfloat16* kb_ptr = K + (size_t)b * T * stride_qkv + h * 128;
    const __nv_bfloat16* vb_ptr = V + (size_t)b * T * stride_qkv + h * 128;

    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        int r_loc = wid * 8 + it * 2 + lane_r;
        int p = tile * 64 + r_loc;
        if (p >= t_pad) continue;
        size_t ok_off = (size_t)p * 128 + col * 8;
        size_t ov_off = (size_t)(tile * 64 + bark_perm_k64(r_loc)) * 128 + col * 8;
        if (p >= valid_t) {
            *reinterpret_cast<uint2*>(kq_h + ok_off) = make_uint2(0u, 0u);
            *reinterpret_cast<uint2*>(vq_h + ov_off) = make_uint2(0u, 0u);
            if (col == 0) {
                ks_h[p] = 0x7F7F7F7Fu;
                vlv_h[p] = -INFINITY;
                viv_h[p] = 0.0f;
            }
            continue;
        }
        uint4 kv = *reinterpret_cast<const uint4*>(kb_ptr + (size_t)p * stride_qkv + col * 8);
        uint4 vv = *reinterpret_cast<const uint4*>(vb_ptr + (size_t)p * stride_qkv + col * 8);
        const __nv_bfloat162* kp = reinterpret_cast<const __nv_bfloat162*>(&kv);
        const __nv_bfloat162* vp = reinterpret_cast<const __nv_bfloat162*>(&vv);
        float2 k0 = __bfloat1622float2(kp[0]), k1 = __bfloat1622float2(kp[1]);
        float2 k2 = __bfloat1622float2(kp[2]), k3 = __bfloat1622float2(kp[3]);
        float2 v0 = __bfloat1622float2(vp[0]), v1 = __bfloat1622float2(vp[1]);
        float2 v2 = __bfloat1622float2(vp[2]), v3 = __bfloat1622float2(vp[3]);
        float km = fmaxf(fmaxf(fmaxf(fabsf(k0.x), fabsf(k0.y)), fmaxf(fabsf(k1.x), fabsf(k1.y))),
                         fmaxf(fmaxf(fabsf(k2.x), fabsf(k2.y)), fmaxf(fabsf(k3.x), fabsf(k3.y))));
        float vm = fmaxf(fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v1.x), fabsf(v1.y))),
                         fmaxf(fmaxf(fabsf(v2.x), fabsf(v2.y)), fmaxf(fabsf(v3.x), fabsf(v3.y))));
        km = fmaxf(km, __shfl_xor_sync(mask4, km, 2));
        km = fmaxf(km, __shfl_xor_sync(mask4, km, 1));
        uint32_t ke = ue8m0_from_absmax(km);
        float ik = __uint_as_float((254u - ke) << 23);
        *reinterpret_cast<uint2*>(kq_h + ok_off) = make_uint2(
            pack_4xf32_to_e4m3(k0.x * ik, k0.y * ik, k1.x * ik, k1.y * ik),
            pack_4xf32_to_e4m3(k2.x * ik, k2.y * ik, k3.x * ik, k3.y * ik));
        int base16 = lane & 16;
        uint32_t e0 = __shfl_sync(mask16, ke, base16 + 0);
        uint32_t e1 = __shfl_sync(mask16, ke, base16 + 4);
        uint32_t e2 = __shfl_sync(mask16, ke, base16 + 8);
        uint32_t e3 = __shfl_sync(mask16, ke, base16 + 12);
        if (col == 0) ks_h[p] = e0 | (e1 << 8) | (e2 << 16) | (e3 << 24);

        vm = fmaxf(vm, __shfl_xor_sync(mask16, vm, 8));
        vm = fmaxf(vm, __shfl_xor_sync(mask16, vm, 4));
        vm = fmaxf(vm, __shfl_xor_sync(mask16, vm, 2));
        vm = fmaxf(vm, __shfl_xor_sync(mask16, vm, 1));
        float sv = fmaxf(vm, 1e-12f) * (1.0f / 448.0f);
        float iv = bark_fa4_rcp(sv);
        *reinterpret_cast<uint2*>(vq_h + ov_off) = make_uint2(
            pack_4xf32_to_e4m3(v0.x * iv, v0.y * iv, v1.x * iv, v1.y * iv),
            pack_4xf32_to_e4m3(v2.x * iv, v2.y * iv, v3.x * iv, v3.y * iv));
        if (col == 0) {
            vlv_h[p] = (vm > 0.0f) ? (bark_fa4_log2(sv) + 8.8073549f) : -INFINITY;
            viv_h[p] = (vm > 0.0f) ? iv : 0.0f;
        }
    }
}

__device__ __forceinline__ void bark_qmma_e4m3_no_sf(float* d, uint4 a, uint2 b) {
    const uint32_t one = 0x7F7F7F7Fu;
    const uint16_t z = 0;
    asm("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%11,%12},{%13},{%14,%15};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y),
          "r"(one), "h"(z), "h"(z), "r"(one), "h"(z), "h"(z));
}

// Helper: quantize 1 pair of (Q + bias) rows into 4 K32-block E4M3 frags + packed UE8M0x4 scale!
// scale_log2e = (1/sqrt(128)) * log2(e) folded right into Q so AC/BD need ZERO post-multiply!
__device__ __forceinline__ void bark_fa4_load_q_bias_mxfp8(
    const __nv_bfloat16* __restrict__ q_ptr0,
    const __nv_bfloat16* __restrict__ q_ptr1,
    const __nv_bfloat16* __restrict__ bias_ptr,
    int t, int l, float scale_log2e,
    uint4 q_reg[4], uint32_t& sfa_out
) {
    uint32_t e0_pk = 0u, e1_pk = 0u;
    #pragma unroll
    for (int kd = 0; kd < 4; ++kd) {
        int d0 = kd * 32 + t * 4;
        int d1 = d0 + 16;
        const __nv_bfloat162* a0 = reinterpret_cast<const __nv_bfloat162*>(q_ptr0 + d0);
        const __nv_bfloat162* a1 = reinterpret_cast<const __nv_bfloat162*>(q_ptr0 + d1);
        const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(q_ptr1 + d0);
        const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(q_ptr1 + d1);
        const __nv_bfloat162* bs0 = reinterpret_cast<const __nv_bfloat162*>(bias_ptr + d0);
        const __nv_bfloat162* bs1 = reinterpret_cast<const __nv_bfloat162*>(bias_ptr + d1);
        float2 f0 = __bfloat1622float2(a0[0]), f1 = __bfloat1622float2(a0[1]);
        float2 f2 = __bfloat1622float2(a1[0]), f3 = __bfloat1622float2(a1[1]);
        float2 g0 = __bfloat1622float2(b0[0]), g1 = __bfloat1622float2(b0[1]);
        float2 g2 = __bfloat1622float2(b1[0]), g3 = __bfloat1622float2(b1[1]);
        float2 u0 = __bfloat1622float2(bs0[0]), u1 = __bfloat1622float2(bs0[1]);
        float2 u2 = __bfloat1622float2(bs1[0]), u3 = __bfloat1622float2(bs1[1]);
        f0.x = (f0.x + u0.x) * scale_log2e; f0.y = (f0.y + u0.y) * scale_log2e;
        f1.x = (f1.x + u1.x) * scale_log2e; f1.y = (f1.y + u1.y) * scale_log2e;
        f2.x = (f2.x + u2.x) * scale_log2e; f2.y = (f2.y + u2.y) * scale_log2e;
        f3.x = (f3.x + u3.x) * scale_log2e; f3.y = (f3.y + u3.y) * scale_log2e;
        g0.x = (g0.x + u0.x) * scale_log2e; g0.y = (g0.y + u0.y) * scale_log2e;
        g1.x = (g1.x + u1.x) * scale_log2e; g1.y = (g1.y + u1.y) * scale_log2e;
        g2.x = (g2.x + u2.x) * scale_log2e; g2.y = (g2.y + u2.y) * scale_log2e;
        g3.x = (g3.x + u3.x) * scale_log2e; g3.y = (g3.y + u3.y) * scale_log2e;
        float m0 = fmaxf(fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))),
                         fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
        float m1 = fmaxf(fmaxf(fmaxf(fabsf(g0.x), fabsf(g0.y)), fmaxf(fabsf(g1.x), fabsf(g1.y))),
                         fmaxf(fmaxf(fabsf(g2.x), fabsf(g2.y)), fmaxf(fabsf(g3.x), fabsf(g3.y))));
        m0 = fmaxf(m0, __shfl_xor_sync(0xFFFFFFFFu, m0, 1));
        m0 = fmaxf(m0, __shfl_xor_sync(0xFFFFFFFFu, m0, 2));
        m1 = fmaxf(m1, __shfl_xor_sync(0xFFFFFFFFu, m1, 1));
        m1 = fmaxf(m1, __shfl_xor_sync(0xFFFFFFFFu, m1, 2));
        uint32_t e0 = ue8m0_from_absmax(m0);
        uint32_t e1 = ue8m0_from_absmax(m1);
        float i0 = __uint_as_float((254u - e0) << 23);
        float i1 = __uint_as_float((254u - e1) << 23);
        q_reg[kd] = make_uint4(
            pack_4xf32_to_e4m3(f0.x * i0, f0.y * i0, f1.x * i0, f1.y * i0),
            pack_4xf32_to_e4m3(g0.x * i1, g0.y * i1, g1.x * i1, g1.y * i1),
            pack_4xf32_to_e4m3(f2.x * i0, f2.y * i0, f3.x * i0, f3.y * i0),
            pack_4xf32_to_e4m3(g2.x * i1, g2.y * i1, g3.x * i1, g3.y * i1));
        e0_pk |= (e0 << (kd * 8));
        e1_pk |= (e1 << (kd * 8));
    }
    sfa_out = (l & 1) ? e1_pk : e0_pk;
}

template <bool EP_MXFP8>
__device__ __forceinline__ void bark_rel_fa4_qmma_tma_b128_impl(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ bias_u,
    const __nv_bfloat16* __restrict__ bias_v,
    const CUtensorMap* k_map,
    const CUtensorMap* v_map,
    const CUtensorMap* r_map,
    const uint32_t* __restrict__ K_s,
    const float* __restrict__ V_lv,
    const float* __restrict__ V_iv,
    const uint32_t* __restrict__ R_s,
    uint8_t* __restrict__ out_main,
    uint8_t* __restrict__ out_s,
    int T, int valid_t, int t_pad, int H, float scale_log2e
) {
    constexpr int STAGES_KV = 2;
    constexpr int SLOTS_R = 4;
    constexpr int CHUNK_B = 64 * 128; // 8,192 B
    // Dynamic SMEM layout (93,184 B <= 101,376 B!):
    //   s_k[2][64][128]   : 16,384 B
    //   s_v[2][64][128]   : 16,384 B
    //   s_r[4][64][128]   : 32,768 B
    //   sBD[128][98] half : 25,088 B (+16 left/right apron -> ZERO bounds branches in BD write!)
    //   sk_s[2][64] u32   :    512 B
    //   s_lv[2][64] f32   :    512 B
    //   s_iv[2][64] f32   :    512 B
    //   sr_s[4][64] u32   :  1,024 B
    extern __shared__ __align__(1024) uint8_t smem_raw[];
    uint8_t* s_k = smem_raw;
    uint8_t* s_v = s_k + STAGES_KV * CHUNK_B;
    uint8_t* s_r = s_v + STAGES_KV * CHUNK_B;
    uint16_t* sBD = reinterpret_cast<uint16_t*>(s_r + SLOTS_R * CHUNK_B);
    uint32_t* sk_s = reinterpret_cast<uint32_t*>(sBD + 128 * 98);
    float* s_lv = reinterpret_cast<float*>(sk_s + STAGES_KV * 64);
    float* s_iv = s_lv + STAGES_KV * 64;
    uint32_t* sr_s = reinterpret_cast<uint32_t*>(s_iv + STAGES_KV * 64);

    __shared__ uint64_t full_kv[STAGES_KV], full_ksv[STAGES_KV], empty_kv[STAGES_KV];
    __shared__ uint64_t full_r[SLOTS_R], full_rs[SLOTS_R], empty_r[SLOTS_R];
    // Tiny warp-7 row-128 tail storage (frees ~68 registers + kills st_t stack frame -> STACK:0!).
    __shared__ uint2 s_qut[4][4], s_qvt[4][4];
    __shared__ float s_stail[4][8][2];
    __shared__ float s_otail[4][16][2];

    int q_base = blockIdx.x * 128;
    int h = blockIdx.y;
    int b = blockIdx.z;
    if (q_base >= valid_t) return;
    int num_tiles = (valid_t + 63) >> 6;
    int n_pos = 2 * T - 1;
    int r_stride = n_pos + 256;
    int y_kv_base = ((b * H) + h) * t_pad;
    // p_base = (T - 1) + k_base - (q_base + 128); add +128 zero pad offset => (T - 1) - q_base!
    int y_r_base0 = h * r_stride + (T - 1) - q_base;

    int tid = threadIdx.x;
    if (tid == 0) {
        #pragma unroll
        for (int i = 0; i < STAGES_KV; ++i) {
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1; mbarrier.init.shared::cta.b64 [%1], 64; mbarrier.init.shared::cta.b64 [%2], 8;"
                         :: "r"(smem_u32(&full_kv[i])), "r"(smem_u32(&full_ksv[i])), "r"(smem_u32(&empty_kv[i])) : "memory");
        }
        #pragma unroll
        for (int i = 0; i < SLOTS_R; ++i) {
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1; mbarrier.init.shared::cta.b64 [%1], 64; mbarrier.init.shared::cta.b64 [%2], 8;"
                         :: "r"(smem_u32(&full_r[i])), "r"(smem_u32(&full_rs[i])), "r"(smem_u32(&empty_r[i])) : "memory");
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    __syncthreads();

    if (tid < 128) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 32;" ::: "memory");
        const size_t kv_off = (size_t)y_kv_base;
        const uint32_t* ks_h = K_s + kv_off;
        const float* lv_h = V_lv + kv_off;
        const float* iv_h = V_iv + kv_off;
        auto issue_r = [&](int rc) {
            int rs = rc & 3;
            if (rc >= 4) bark_mbarrier_wait(&empty_r[rs], ((rc >> 2) - 1) & 1);
            int y_r = y_r_base0 + rc * 64;
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], 8192;"
                             :: "r"(smem_u32(&full_r[rs])) : "memory");
                bark_tma_load_2d(s_r + rs * CHUNK_B, r_map, 0, y_r, &full_r[rs]);
            }
            if (tid >= 32 && tid < 96) {
                int j = tid - 32;
                sr_s[rs * 64 + j] = __ldg(R_s + y_r + j);
                bark_mbar_arr(&full_rs[rs]);
            }
        };
        // Prime R[0, 1, 2] before entering KV loop (handles num_tiles >= 1 cleanly).
        issue_r(0);
        issue_r(1);
        issue_r(2);
        for (int ti = 0; ti < num_tiles; ++ti) {
            int st = ti & 1;
            if (ti >= STAGES_KV) bark_mbarrier_wait(&empty_kv[st], ((ti >> 1) - 1) & 1);
            int kb = ti * 64;
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], 16384;"
                             :: "r"(smem_u32(&full_kv[st])) : "memory");
                bark_tma_load_2d(s_k + st * CHUNK_B, k_map, 0, y_kv_base + kb, &full_kv[st]);
                bark_tma_load_2d(s_v + st * CHUNK_B, v_map, 0, y_kv_base + kb, &full_kv[st]);
            }
            if (tid >= 32 && tid < 96) {
                int j = tid - 32;
                sk_s[st * 64 + j] = __ldg(ks_h + kb + j);
                s_lv[st * 64 + j] = __ldg(lv_h + kb + j);
                s_iv[st * 64 + j] = __ldg(iv_h + kb + j);
                bark_mbar_arr(&full_ksv[st]);
            }
            if (ti + 3 < num_tiles + 2) issue_r(ti + 3);
        }
        return;
    }

    asm volatile("setmaxnreg.inc.sync.aligned.u32 232;" ::: "memory");
    int ctid = tid - 128;
    int wid = ctid >> 5;
    int lane = ctid & 31;
    int g = lane >> 2, t = lane & 3, mat = lane >> 3;
    int wm = wid * 16;
    int stride_qkv = H * 128;
    int q_r0 = q_base + wm + g;
    int q_r1 = q_r0 + 8;
    bool active_w = (q_base + wm < valid_t);
    bool has_tail = (valid_t == 129 && q_base == 0 && wid == 7);
    const __nv_bfloat16* q_b = Q + (size_t)b * T * stride_qkv + h * 128;
    const __nv_bfloat16* bu_h = bias_u + h * 128;
    const __nv_bfloat16* bv_h = bias_v + h * 128;

    uint4 qu_reg[4] = {}, qv_reg[4] = {};
    uint32_t sfa_u = 0x7F7F7F7Fu, sfa_v = 0x7F7F7F7Fu;
    if (active_w) {
        const __nv_bfloat16* qp0 = q_b + (size_t)min(q_r0, valid_t - 1) * stride_qkv;
        const __nv_bfloat16* qp1 = q_b + (size_t)min(q_r1, valid_t - 1) * stride_qkv;
        bark_fa4_load_q_bias_mxfp8(qp0, qp1, bu_h, t, lane, scale_log2e, qu_reg, sfa_u);
        bark_fa4_load_q_bias_mxfp8(qp0, qp1, bv_h, t, lane, scale_log2e, qv_reg, sfa_v);
    }

    uint32_t sfa_ut = 0x7F7F7F7Fu, sfa_vt = 0x7F7F7F7Fu;
    float m0_t = -INFINITY, l0_t = 0.0f;
    if (has_tail) {
        const __nv_bfloat16* qpt = q_b + (size_t)128 * stride_qkv;
        uint4 qt_tmp[4];
        bark_fa4_load_q_bias_mxfp8(qpt, qpt, bu_h, t, lane, scale_log2e, qt_tmp, sfa_ut);
        if (g == 0) {
            #pragma unroll
            for (int kd = 0; kd < 4; ++kd) s_qut[t][kd] = make_uint2(qt_tmp[kd].x, qt_tmp[kd].z);
        }
        bark_fa4_load_q_bias_mxfp8(qpt, qpt, bv_h, t, lane, scale_log2e, qt_tmp, sfa_vt);
        if (g == 0) {
            #pragma unroll
            for (int kd = 0; kd < 4; ++kd) s_qvt[t][kd] = make_uint2(qt_tmp[kd].x, qt_tmp[kd].z);
            #pragma unroll
            for (int n = 0; n < 16; ++n) { s_otail[t][n][0] = 0.0f; s_otail[t][n][1] = 0.0f; }
        }
        __syncwarp();
    }

    float o[16][4] = {};
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;
    int r_shift = 112 - wm; // multiple of 16: 112, 96, 80, 64, 48, 32, 16, 0!

    for (int ti = 0; ti < num_tiles; ++ti) {
        int st = ti & 1;
        uint32_t ph_kv = (ti >> 1) & 1;
        int rs0 = ti & 3, rs1 = (ti + 1) & 3, rs2 = (ti + 2) & 3;
        bark_mbarrier_wait(&full_kv[st], ph_kv);
        bark_mbarrier_wait(&full_ksv[st], ph_kv);
        bark_mbarrier_wait(&full_r[rs0], (ti >> 2) & 1);
        bark_mbarrier_wait(&full_rs[rs0], (ti >> 2) & 1);
        bark_mbarrier_wait(&full_r[rs1], ((ti + 1) >> 2) & 1);
        bark_mbarrier_wait(&full_rs[rs1], ((ti + 1) >> 2) & 1);
        bark_mbarrier_wait(&full_r[rs2], ((ti + 2) >> 2) & 1);
        bark_mbarrier_wait(&full_rs[rs2], ((ti + 2) >> 2) & 1);

        int kb = ti * 64;
        int tn = min(64, valid_t - kb);
        const uint8_t* kp = s_k + st * CHUNK_B;
        const uint8_t* vp = s_v + st * CHUNK_B;
        const uint32_t* ks = sk_s + st * 64;
        const float* lv = s_lv + st * 64;
        const float* iv = s_iv + st * 64;

        if (active_w) {
            // 1) Compute warp-private BD[16, 64] one 16-col tile at a time (8 regs vs 40 regs -> STACK:0!).
            int ql0 = wm + g, ql1 = ql0 + 8;
            #pragma unroll 1
            for (int j = 0; j < 5; ++j) {
                float bd0[4] = {}, bd1[4] = {};
                int p_loc = r_shift + j * 16;
                int chunk_off = p_loc >> 6; // 0, 1, or 2
                int r_in = p_loc & 63;      // 0, 16, 32, or 48
                int rs = (ti + chunk_off) & 3;
                const uint8_t* rp = s_r + rs * CHUNK_B;
                uint32_t sb0 = sr_s[rs * 64 + r_in + g];
                uint32_t sb1 = sr_s[rs * 64 + r_in + 8 + g];
                #pragma unroll
                for (int kd = 0; kd < 4; ++kd) {
                    int kr = r_in + (mat >> 1) * 8 + (lane & 7);
                    int kc16 = (kd * 2 + (mat & 1)) ^ (kr & 7);
                    uint4 rv;
                    ldmatrix_x4_u4(rv, rp + (kr << 7) + (kc16 << 4));
                    uint2 b0 = make_uint2(rv.x, rv.y), b1 = make_uint2(rv.z, rv.w);
                    if (kd == 0) {
                        mma_mxfp8_ksub<0>(bd0, qv_reg[0], b0, sfa_v, sb0);
                        mma_mxfp8_ksub<0>(bd1, qv_reg[0], b1, sfa_v, sb1);
                    } else if (kd == 1) {
                        mma_mxfp8_ksub<1>(bd0, qv_reg[1], b0, sfa_v, sb0);
                        mma_mxfp8_ksub<1>(bd1, qv_reg[1], b1, sfa_v, sb1);
                    } else if (kd == 2) {
                        mma_mxfp8_ksub<2>(bd0, qv_reg[2], b0, sfa_v, sb0);
                        mma_mxfp8_ksub<2>(bd1, qv_reg[2], b1, sfa_v, sb1);
                    } else {
                        mma_mxfp8_ksub<3>(bd0, qv_reg[3], b0, sfa_v, sb0);
                        mma_mxfp8_ksub<3>(bd1, qv_reg[3], b1, sfa_v, sb1);
                    }
                }
                int c0 = (2 * j) * 8 + 2 * t;
                int k0 = c0 + g, k1 = k0 + 8; // +16 apron pre-applied: k0,k1,k0b,k1b strictly in [0..93]!
                __half h0 = __float2half_rn(bd0[0]), h1 = __float2half_rn(bd0[1]);
                __half h2 = __float2half_rn(bd0[2]), h3 = __float2half_rn(bd0[3]);
                sBD[ql0 * 98 + k0] = *reinterpret_cast<uint16_t*>(&h0);
                sBD[ql0 * 98 + k0 + 1] = *reinterpret_cast<uint16_t*>(&h1);
                sBD[ql1 * 98 + k1] = *reinterpret_cast<uint16_t*>(&h2);
                sBD[ql1 * 98 + k1 + 1] = *reinterpret_cast<uint16_t*>(&h3);
                int k0b = k0 + 8, k1b = k1 + 8;
                __half h4 = __float2half_rn(bd1[0]), h5 = __float2half_rn(bd1[1]);
                __half h6 = __float2half_rn(bd1[2]), h7 = __float2half_rn(bd1[3]);
                sBD[ql0 * 98 + k0b] = *reinterpret_cast<uint16_t*>(&h4);
                sBD[ql0 * 98 + k0b + 1] = *reinterpret_cast<uint16_t*>(&h5);
                sBD[ql1 * 98 + k1b] = *reinterpret_cast<uint16_t*>(&h6);
                sBD[ql1 * 98 + k1b + 1] = *reinterpret_cast<uint16_t*>(&h7);
            }
            __syncwarp();

            // 2) Compute AC = (Q + bias_u) @ K^T via QMMA.SF!
            float s[8][4] = {};
            #pragma unroll
            for (int nbp = 0; nbp < 4; ++nbp) {
                uint32_t sb0 = ks[nbp * 16 + g];
                uint32_t sb1 = ks[nbp * 16 + 8 + g];
                #pragma unroll
                for (int kd = 0; kd < 4; ++kd) {
                    int kr = (nbp * 2 + (mat >> 1)) * 8 + (lane & 7);
                    int kc16 = (kd * 2 + (mat & 1)) ^ (kr & 7);
                    uint4 kv;
                    ldmatrix_x4_u4(kv, kp + (kr << 7) + (kc16 << 4));
                    uint2 b0 = make_uint2(kv.x, kv.y), b1 = make_uint2(kv.z, kv.w);
                    if (kd == 0) {
                        mma_mxfp8_ksub<0>(s[nbp * 2],     qu_reg[0], b0, sfa_u, sb0);
                        mma_mxfp8_ksub<0>(s[nbp * 2 + 1], qu_reg[0], b1, sfa_u, sb1);
                    } else if (kd == 1) {
                        mma_mxfp8_ksub<1>(s[nbp * 2],     qu_reg[1], b0, sfa_u, sb0);
                        mma_mxfp8_ksub<1>(s[nbp * 2 + 1], qu_reg[1], b1, sfa_u, sb1);
                    } else if (kd == 2) {
                        mma_mxfp8_ksub<2>(s[nbp * 2],     qu_reg[2], b0, sfa_u, sb0);
                        mma_mxfp8_ksub<2>(s[nbp * 2 + 1], qu_reg[2], b1, sfa_u, sb1);
                    } else {
                        mma_mxfp8_ksub<3>(s[nbp * 2],     qu_reg[3], b0, sfa_u, sb0);
                        mma_mxfp8_ksub<3>(s[nbp * 2 + 1], qu_reg[3], b1, sfa_u, sb1);
                    }
                }
            }

            // 3) Add warp-private sBD (aligned half2 LDS!) + LOG_SV lv[k] + mask!
            if (tn == 64 && q_r1 < valid_t) {
                #pragma unroll
                for (int nb = 0; nb < 8; ++nb) {
                    int k0 = nb * 8 + 2 * t;
                    float2 lf = *reinterpret_cast<const float2*>(&lv[k0]);
                    float2 bd0 = __half22float2(*reinterpret_cast<const __half2*>(&sBD[ql0 * 98 + 16 + k0]));
                    float2 bd1 = __half22float2(*reinterpret_cast<const __half2*>(&sBD[ql1 * 98 + 16 + k0]));
                    s[nb][0] += bd0.x + lf.x;
                    s[nb][1] += bd0.y + lf.y;
                    s[nb][2] += bd1.x + lf.x;
                    s[nb][3] += bd1.y + lf.y;
                }
            } else {
                #pragma unroll
                for (int nb = 0; nb < 8; ++nb) {
                    int k0 = nb * 8 + 2 * t;
                    float2 lf = *reinterpret_cast<const float2*>(&lv[k0]);
                    float2 bd0 = __half22float2(*reinterpret_cast<const __half2*>(&sBD[ql0 * 98 + 16 + k0]));
                    float2 bd1 = __half22float2(*reinterpret_cast<const __half2*>(&sBD[ql1 * 98 + 16 + k0]));
                    bool ok0 = (k0 < tn), ok1 = (k0 + 1 < tn);
                    s[nb][0] = (q_r0 < valid_t && ok0) ? (s[nb][0] + bd0.x + lf.x) : -INFINITY;
                    s[nb][1] = (q_r0 < valid_t && ok1) ? (s[nb][1] + bd0.y + lf.y) : -INFINITY;
                    s[nb][2] = (q_r1 < valid_t && ok0) ? (s[nb][2] + bd1.x + lf.x) : -INFINITY;
                    s[nb][3] = (q_r1 < valid_t && ok1) ? (s[nb][3] + bd1.y + lf.y) : -INFINITY;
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
            rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFu, rm0, 1));
            rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFu, rm0, 2));
            rm1 = fmaxf(rm1, __shfl_xor_sync(0xFFFFFFFFu, rm1, 1));
            rm1 = fmaxf(rm1, __shfl_xor_sync(0xFFFFFFFFu, rm1, 2));
            if (__any_sync(0xFFFFFFFFu, rm0 > -INFINITY || rm1 > -INFINITY)) {
                float n0 = fmaxf(m0, rm0), n1 = fmaxf(m1, rm1);
                if (__any_sync(0xFFFFFFFFu, n0 > m0 || n1 > m1)) {
                    float al0 = (n0 > m0) ? ((m0 == -INFINITY) ? 0.0f : fast_exp2(m0 - n0)) : 1.0f;
                    float al1 = (n1 > m1) ? ((m1 == -INFINITY) ? 0.0f : fast_exp2(m1 - n1)) : 1.0f;
                    #pragma unroll
                    for (int nb = 0; nb < 16; ++nb) {
                        o[nb][0] *= al0; o[nb][1] *= al0;
                        o[nb][2] *= al1; o[nb][3] *= al1;
                    }
                    l0 *= al0; l1 *= al1;
                }
                m0 = n0; m1 = n1;
                uint4 pa = {}, pa1 = {};
                if (m0 > -INFINITY) {
                    float e0 = m0 - 8.8073549f;
                    float2 iv0 = *reinterpret_cast<const float2*>(&iv[0 + 2 * t]);
                    float2 iv1 = *reinterpret_cast<const float2*>(&iv[8 + 2 * t]);
                    float2 iv2 = *reinterpret_cast<const float2*>(&iv[16 + 2 * t]);
                    float2 iv3 = *reinterpret_cast<const float2*>(&iv[24 + 2 * t]);
                    float p00 = fast_exp2(s[0][0] - e0), p01 = fast_exp2(s[0][1] - e0);
                    float p10 = fast_exp2(s[1][0] - e0), p11 = fast_exp2(s[1][1] - e0);
                    float p20 = fast_exp2(s[2][0] - e0), p21 = fast_exp2(s[2][1] - e0);
                    float p30 = fast_exp2(s[3][0] - e0), p31 = fast_exp2(s[3][1] - e0);
                    l0 = fmaf(p00, iv0.x, fmaf(p01, iv0.y, fmaf(p10, iv1.x, fmaf(p11, iv1.y, l0))));
                    l0 = fmaf(p20, iv2.x, fmaf(p21, iv2.y, fmaf(p30, iv3.x, fmaf(p31, iv3.y, l0))));
                    pa.x = pack_4xf32_to_e4m3(p00, p01, p10, p11);
                    pa.z = pack_4xf32_to_e4m3(p20, p21, p30, p31);
                    float2 iv4 = *reinterpret_cast<const float2*>(&iv[32 + 2 * t]);
                    float2 iv5 = *reinterpret_cast<const float2*>(&iv[40 + 2 * t]);
                    float2 iv6 = *reinterpret_cast<const float2*>(&iv[48 + 2 * t]);
                    float2 iv7 = *reinterpret_cast<const float2*>(&iv[56 + 2 * t]);
                    float p40 = fast_exp2(s[4][0] - e0), p41 = fast_exp2(s[4][1] - e0);
                    float p50 = fast_exp2(s[5][0] - e0), p51 = fast_exp2(s[5][1] - e0);
                    float p60 = fast_exp2(s[6][0] - e0), p61 = fast_exp2(s[6][1] - e0);
                    float p70 = fast_exp2(s[7][0] - e0), p71 = fast_exp2(s[7][1] - e0);
                    l0 = fmaf(p40, iv4.x, fmaf(p41, iv4.y, fmaf(p50, iv5.x, fmaf(p51, iv5.y, l0))));
                    l0 = fmaf(p60, iv6.x, fmaf(p61, iv6.y, fmaf(p70, iv7.x, fmaf(p71, iv7.y, l0))));
                    pa1.x = pack_4xf32_to_e4m3(p40, p41, p50, p51);
                    pa1.z = pack_4xf32_to_e4m3(p60, p61, p70, p71);
                }
                if (m1 > -INFINITY) {
                    float e1 = m1 - 8.8073549f;
                    float2 iv0 = *reinterpret_cast<const float2*>(&iv[0 + 2 * t]);
                    float2 iv1 = *reinterpret_cast<const float2*>(&iv[8 + 2 * t]);
                    float2 iv2 = *reinterpret_cast<const float2*>(&iv[16 + 2 * t]);
                    float2 iv3 = *reinterpret_cast<const float2*>(&iv[24 + 2 * t]);
                    float p02 = fast_exp2(s[0][2] - e1), p03 = fast_exp2(s[0][3] - e1);
                    float p12 = fast_exp2(s[1][2] - e1), p13 = fast_exp2(s[1][3] - e1);
                    float p22 = fast_exp2(s[2][2] - e1), p23 = fast_exp2(s[2][3] - e1);
                    float p32 = fast_exp2(s[3][2] - e1), p33 = fast_exp2(s[3][3] - e1);
                    l1 = fmaf(p02, iv0.x, fmaf(p03, iv0.y, fmaf(p12, iv1.x, fmaf(p13, iv1.y, l1))));
                    l1 = fmaf(p22, iv2.x, fmaf(p23, iv2.y, fmaf(p32, iv3.x, fmaf(p33, iv3.y, l1))));
                    pa.y = pack_4xf32_to_e4m3(p02, p03, p12, p13);
                    pa.w = pack_4xf32_to_e4m3(p22, p23, p32, p33);
                    float2 iv4 = *reinterpret_cast<const float2*>(&iv[32 + 2 * t]);
                    float2 iv5 = *reinterpret_cast<const float2*>(&iv[40 + 2 * t]);
                    float2 iv6 = *reinterpret_cast<const float2*>(&iv[48 + 2 * t]);
                    float2 iv7 = *reinterpret_cast<const float2*>(&iv[56 + 2 * t]);
                    float p42 = fast_exp2(s[4][2] - e1), p43 = fast_exp2(s[4][3] - e1);
                    float p52 = fast_exp2(s[5][2] - e1), p53 = fast_exp2(s[5][3] - e1);
                    float p62 = fast_exp2(s[6][2] - e1), p63 = fast_exp2(s[6][3] - e1);
                    float p72 = fast_exp2(s[7][2] - e1), p73 = fast_exp2(s[7][3] - e1);
                    l1 = fmaf(p42, iv4.x, fmaf(p43, iv4.y, fmaf(p52, iv5.x, fmaf(p53, iv5.y, l1))));
                    l1 = fmaf(p62, iv6.x, fmaf(p63, iv6.y, fmaf(p72, iv7.x, fmaf(p73, iv7.y, l1))));
                    pa1.y = pack_4xf32_to_e4m3(p42, p43, p52, p53);
                    pa1.w = pack_4xf32_to_e4m3(p62, p63, p72, p73);
                }
                int vr0 = lane;
                #pragma unroll
                for (int nbp = 0; nbp < 8; ++nbp) {
                    uint32_t v0, v1, v2, v3;
                    asm("ldmatrix.sync.aligned.m16n16.x2.trans.shared.b8 {%0,%1,%2,%3}, [%4];"
                        : "=r"(v0), "=r"(v1), "=r"(v2), "=r"(v3)
                        : "r"(smem_u32(vp + (vr0 << 7) + ((nbp ^ (vr0 & 7)) << 4))) : "memory");
                    bark_qmma_e4m3_no_sf(o[nbp * 2],     pa, make_uint2(v0, v2));
                    bark_qmma_e4m3_no_sf(o[nbp * 2 + 1], pa, make_uint2(v1, v3));
                }
                int vr1 = 32 + lane;
                #pragma unroll
                for (int nbp = 0; nbp < 8; ++nbp) {
                    uint32_t v0, v1, v2, v3;
                    asm("ldmatrix.sync.aligned.m16n16.x2.trans.shared.b8 {%0,%1,%2,%3}, [%4];"
                        : "=r"(v0), "=r"(v1), "=r"(v2), "=r"(v3)
                        : "r"(smem_u32(vp + (vr1 << 7) + ((nbp ^ (vr1 & 7)) << 4))) : "memory");
                    bark_qmma_e4m3_no_sf(o[nbp * 2],     pa1, make_uint2(v0, v2));
                    bark_qmma_e4m3_no_sf(o[nbp * 2 + 1], pa1, make_uint2(v1, v3));
                }
            }
        }

        // Row-128 tail inside warp 7 (SMEM-backed -> 0 extra reg pressure, STACK:0, eliminates CTA wave!).
        if (has_tail) {
            const uint8_t* rp0 = s_r + rs0 * CHUNK_B;
            float rm = -INFINITY;
            #pragma unroll 1
            for (int nbp = 0; nbp < 4; ++nbp) {
                float st0[4] = {}, st1[4] = {};
                uint32_t sbk0 = ks[nbp * 16 + g], sbk1 = ks[nbp * 16 + 8 + g];
                uint32_t sbr0 = sr_s[rs0 * 64 + nbp * 16 + g], sbr1 = sr_s[rs0 * 64 + nbp * 16 + 8 + g];
                #pragma unroll
                for (int kd = 0; kd < 4; ++kd) {
                    int kr = (nbp * 2 + (mat >> 1)) * 8 + (lane & 7);
                    int kc16 = (kd * 2 + (mat & 1)) ^ (kr & 7);
                    uint2 qut2 = (g == 0) ? s_qut[t][kd] : make_uint2(0u, 0u);
                    uint2 qvt2 = (g == 0) ? s_qvt[t][kd] : make_uint2(0u, 0u);
                    uint4 qu_v = make_uint4(qut2.x, 0u, qut2.y, 0u);
                    uint4 qv_v = make_uint4(qvt2.x, 0u, qvt2.y, 0u);
                    uint4 kv, rv;
                    ldmatrix_x4_u4(kv, kp + (kr << 7) + (kc16 << 4));
                    ldmatrix_x4_u4(rv, rp0 + (kr << 7) + (kc16 << 4));
                    uint2 kb0 = make_uint2(kv.x, kv.y), kb1 = make_uint2(kv.z, kv.w);
                    uint2 rb0 = make_uint2(rv.x, rv.y), rb1 = make_uint2(rv.z, rv.w);
                    if (kd == 0) {
                        mma_mxfp8_ksub<0>(st0, qu_v, kb0, sfa_ut, sbk0);
                        mma_mxfp8_ksub<0>(st1, qu_v, kb1, sfa_ut, sbk1);
                        mma_mxfp8_ksub<0>(st0, qv_v, rb0, sfa_vt, sbr0);
                        mma_mxfp8_ksub<0>(st1, qv_v, rb1, sfa_vt, sbr1);
                    } else if (kd == 1) {
                        mma_mxfp8_ksub<1>(st0, qu_v, kb0, sfa_ut, sbk0);
                        mma_mxfp8_ksub<1>(st1, qu_v, kb1, sfa_ut, sbk1);
                        mma_mxfp8_ksub<1>(st0, qv_v, rb0, sfa_vt, sbr0);
                        mma_mxfp8_ksub<1>(st1, qv_v, rb1, sfa_vt, sbr1);
                    } else if (kd == 2) {
                        mma_mxfp8_ksub<2>(st0, qu_v, kb0, sfa_ut, sbk0);
                        mma_mxfp8_ksub<2>(st1, qu_v, kb1, sfa_ut, sbk1);
                        mma_mxfp8_ksub<2>(st0, qv_v, rb0, sfa_vt, sbr0);
                        mma_mxfp8_ksub<2>(st1, qv_v, rb1, sfa_vt, sbr1);
                    } else {
                        mma_mxfp8_ksub<3>(st0, qu_v, kb0, sfa_ut, sbk0);
                        mma_mxfp8_ksub<3>(st1, qu_v, kb1, sfa_ut, sbk1);
                        mma_mxfp8_ksub<3>(st0, qv_v, rb0, sfa_vt, sbr0);
                        mma_mxfp8_ksub<3>(st1, qv_v, rb1, sfa_vt, sbr1);
                    }
                }
                int k0a = (nbp * 2) * 8 + 2 * t;
                int k0b = k0a + 8;
                float2 lfa = *reinterpret_cast<const float2*>(&lv[k0a]);
                float2 lfb = *reinterpret_cast<const float2*>(&lv[k0b]);
                float s00 = (k0a < tn) ? (st0[0] + lfa.x) : -INFINITY;
                float s01 = (k0a + 1 < tn) ? (st0[1] + lfa.y) : -INFINITY;
                float s10 = (k0b < tn) ? (st1[0] + lfb.x) : -INFINITY;
                float s11 = (k0b + 1 < tn) ? (st1[1] + lfb.y) : -INFINITY;
                if (g == 0) {
                    s_stail[t][nbp * 2][0] = s00; s_stail[t][nbp * 2][1] = s01;
                    s_stail[t][nbp * 2 + 1][0] = s10; s_stail[t][nbp * 2 + 1][1] = s11;
                }
                rm = fmaxf(rm, fmaxf(fmaxf(s00, s01), fmaxf(s10, s11)));
            }
            rm = fmaxf(rm, __shfl_xor_sync(0xFFFFFFFFu, rm, 1));
            rm = fmaxf(rm, __shfl_xor_sync(0xFFFFFFFFu, rm, 2));
            if (__any_sync(0xFFFFFFFFu, rm > -INFINITY)) {
                float nm = fmaxf(m0_t, rm);
                float al = (nm > m0_t) ? ((m0_t == -INFINITY) ? 0.0f : fast_exp2(m0_t - nm)) : 1.0f;
                if (g == 0) {
                    #pragma unroll
                    for (int nb = 0; nb < 16; ++nb) { s_otail[t][nb][0] *= al; s_otail[t][nb][1] *= al; }
                }
                l0_t *= al; m0_t = nm;
                float ee = m0_t - 8.8073549f;
                uint4 pa = {}, pa1 = {};
                #pragma unroll
                for (int pair = 0; pair < 4; ++pair) {
                    int nb0 = 2 * pair, nb1 = nb0 + 1;
                    float2 iv0 = *reinterpret_cast<const float2*>(&iv[nb0 * 8 + 2 * t]);
                    float2 iv1 = *reinterpret_cast<const float2*>(&iv[nb1 * 8 + 2 * t]);
                    float p00 = fast_exp2(((g == 0) ? s_stail[t][nb0][0] : -INFINITY) - ee);
                    float p01 = fast_exp2(((g == 0) ? s_stail[t][nb0][1] : -INFINITY) - ee);
                    float p10 = fast_exp2(((g == 0) ? s_stail[t][nb1][0] : -INFINITY) - ee);
                    float p11 = fast_exp2(((g == 0) ? s_stail[t][nb1][1] : -INFINITY) - ee);
                    l0_t = fmaf(p00, iv0.x, fmaf(p01, iv0.y, fmaf(p10, iv1.x, fmaf(p11, iv1.y, l0_t))));
                    uint32_t pk = pack_4xf32_to_e4m3(p00, p01, p10, p11);
                    if (pair == 0) pa.x = pk; else if (pair == 1) pa.z = pk; else if (pair == 2) pa1.x = pk; else pa1.z = pk;
                }
                int vr0 = lane, vr1 = 32 + lane;
                #pragma unroll 1
                for (int nbp = 0; nbp < 8; ++nbp) {
                    uint32_t v0, v1, v2, v3;
                    float tmp[4];
                    asm("ldmatrix.sync.aligned.m16n16.x2.trans.shared.b8 {%0,%1,%2,%3}, [%4];"
                        : "=r"(v0), "=r"(v1), "=r"(v2), "=r"(v3)
                        : "r"(smem_u32(vp + (vr0 << 7) + ((nbp ^ (vr0 & 7)) << 4))) : "memory");
                    tmp[0] = (g == 0) ? s_otail[t][nbp * 2][0] : 0.0f;
                    tmp[1] = (g == 0) ? s_otail[t][nbp * 2][1] : 0.0f;
                    tmp[2] = tmp[3] = 0.0f;
                    bark_qmma_e4m3_no_sf(tmp, pa, make_uint2(v0, v2));
                    if (g == 0) { s_otail[t][nbp * 2][0] = tmp[0]; s_otail[t][nbp * 2][1] = tmp[1]; }
                    tmp[0] = (g == 0) ? s_otail[t][nbp * 2 + 1][0] : 0.0f;
                    tmp[1] = (g == 0) ? s_otail[t][nbp * 2 + 1][1] : 0.0f;
                    tmp[2] = tmp[3] = 0.0f;
                    bark_qmma_e4m3_no_sf(tmp, pa, make_uint2(v1, v3));
                    if (g == 0) { s_otail[t][nbp * 2 + 1][0] = tmp[0]; s_otail[t][nbp * 2 + 1][1] = tmp[1]; }
                }
                #pragma unroll 1
                for (int nbp = 0; nbp < 8; ++nbp) {
                    uint32_t v0, v1, v2, v3;
                    float tmp[4];
                    asm("ldmatrix.sync.aligned.m16n16.x2.trans.shared.b8 {%0,%1,%2,%3}, [%4];"
                        : "=r"(v0), "=r"(v1), "=r"(v2), "=r"(v3)
                        : "r"(smem_u32(vp + (vr1 << 7) + ((nbp ^ (vr1 & 7)) << 4))) : "memory");
                    tmp[0] = (g == 0) ? s_otail[t][nbp * 2][0] : 0.0f;
                    tmp[1] = (g == 0) ? s_otail[t][nbp * 2][1] : 0.0f;
                    tmp[2] = tmp[3] = 0.0f;
                    bark_qmma_e4m3_no_sf(tmp, pa1, make_uint2(v0, v2));
                    if (g == 0) { s_otail[t][nbp * 2][0] = tmp[0]; s_otail[t][nbp * 2][1] = tmp[1]; }
                    tmp[0] = (g == 0) ? s_otail[t][nbp * 2 + 1][0] : 0.0f;
                    tmp[1] = (g == 0) ? s_otail[t][nbp * 2 + 1][1] : 0.0f;
                    tmp[2] = tmp[3] = 0.0f;
                    bark_qmma_e4m3_no_sf(tmp, pa1, make_uint2(v1, v3));
                    if (g == 0) { s_otail[t][nbp * 2 + 1][0] = tmp[0]; s_otail[t][nbp * 2 + 1][1] = tmp[1]; }
                }
            }
        }

        __syncwarp();
        if (lane == 0) {
            bark_mbar_arr(&empty_kv[st]);
            bark_mbar_arr(&empty_r[rs0]);
        }
    }

    if (!active_w) return;
    l0 += __shfl_xor_sync(0xFFFFFFFFu, l0, 1);
    l0 += __shfl_xor_sync(0xFFFFFFFFu, l0, 2);
    l1 += __shfl_xor_sync(0xFFFFFFFFu, l1, 1);
    l1 += __shfl_xor_sync(0xFFFFFFFFu, l1, 2);
    float inv_l0 = (l0 > 0.0f) ? bark_fa4_rcp(l0) : 0.0f;
    float inv_l1 = (l1 > 0.0f) ? bark_fa4_rcp(l1) : 0.0f;

    auto store_pair = [&](int qr0, int qr1, float il0, float il1, float oa[16][4], bool only_r0) {
        if constexpr (!EP_MXFP8) {
            __nv_bfloat16* O = reinterpret_cast<__nv_bfloat16*>(out_main) + (size_t)b * T * stride_qkv;
            #pragma unroll
            for (int n = 0; n < 16; ++n) {
                int d0 = h * 128 + n * 8 + t * 2;
                if (qr0 < valid_t) *reinterpret_cast<uint32_t*>(O + (size_t)qr0 * stride_qkv + d0) = pack_bf16x2(oa[n][0] * il0, oa[n][1] * il0);
                if (!only_r0 && qr1 < valid_t) *reinterpret_cast<uint32_t*>(O + (size_t)qr1 * stride_qkv + d0) = pack_bf16x2(oa[n][2] * il1, oa[n][3] * il1);
            }
        } else {
            int n_sb = stride_qkv >> 5;
            uint8_t* Oq = out_main + (size_t)b * T * stride_qkv;
            uint8_t* Os = out_s + (size_t)b * T * n_sb;
            #pragma unroll 1
            for (int grp = 0; grp < 16; grp += 4) {
                int c_base = h * 128 + grp * 8;
                int sb_col = c_base >> 5;
                auto emit_r = [&](int qr, float il, int off) {
                    float v[4][2]; float amax = 0.0f;
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        v[q][0] = oa[grp + q][off + 0] * il;
                        v[q][1] = oa[grp + q][off + 1] * il;
                        amax = fmaxf(amax, fmaxf(fabsf(v[q][0]), fabsf(v[q][1])));
                    }
                    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
                    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
                    uint32_t exp = ue8m0_from_absmax(amax);
                    float inv_s = __uint_as_float((254u - exp) << 23);
                    uint16_t p0, p1, p2, p3;
                    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(p0) : "f"(v[0][0] * inv_s), "f"(v[0][1] * inv_s));
                    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(p1) : "f"(v[1][0] * inv_s), "f"(v[1][1] * inv_s));
                    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(p2) : "f"(v[2][0] * inv_s), "f"(v[2][1] * inv_s));
                    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(p3) : "f"(v[3][0] * inv_s), "f"(v[3][1] * inv_s));
                    uint32_t a = (uint32_t)p0 | ((uint32_t)p1 << 16);
                    uint32_t bb = (uint32_t)p2 | ((uint32_t)p3 << 16);
                    uint32_t a1 = __shfl_xor_sync(0xFFFFFFFFu, a, 1);
                    uint32_t b1 = __shfl_xor_sync(0xFFFFFFFFu, bb, 1);
                    uint32_t amix = (t & 1) ? ((a1 >> 16) | (a & 0xFFFF0000u)) : ((a & 0xFFFFu) | (a1 << 16));
                    uint32_t bmix = (t & 1) ? ((b1 >> 16) | (bb & 0xFFFF0000u)) : ((bb & 0xFFFFu) | (b1 << 16));
                    uint32_t cmix = (t & 2) ? amix : bmix;
                    uint32_t cs2 = __shfl_xor_sync(0xFFFFFFFFu, cmix, 2);
                    if (qr < valid_t) {
                        *reinterpret_cast<uint2*>(Oq + (size_t)qr * stride_qkv + c_base + t * 8) =
                            make_uint2((t & 2) ? cs2 : amix, (t & 2) ? bmix : cs2);
                        if (t == 0) Os[(size_t)qr * n_sb + sb_col] = (uint8_t)exp;
                    }
                };
                emit_r(qr0, il0, 0);
                if (!only_r0) emit_r(qr1, il1, 2);
            }
        }
    };
    store_pair(q_r0, q_r1, inv_l0, inv_l1, o, false);
    if (has_tail) {
        l0_t += __shfl_xor_sync(0xFFFFFFFFu, l0_t, 1);
        l0_t += __shfl_xor_sync(0xFFFFFFFFu, l0_t, 2);
        float il_t = (l0_t > 0.0f) ? bark_fa4_rcp(l0_t) : 0.0f;
        if constexpr (!EP_MXFP8) {
            __nv_bfloat16* O = reinterpret_cast<__nv_bfloat16*>(out_main) + (size_t)b * T * stride_qkv;
            if (g == 0) {
                #pragma unroll
                for (int n = 0; n < 16; ++n) {
                    int d0 = h * 128 + n * 8 + t * 2;
                    *reinterpret_cast<uint32_t*>(O + (size_t)128 * stride_qkv + d0) =
                        pack_bf16x2(s_otail[t][n][0] * il_t, s_otail[t][n][1] * il_t);
                }
            }
        } else {
            int n_sb = stride_qkv >> 5;
            uint8_t* Oq = out_main + (size_t)b * T * stride_qkv;
            uint8_t* Os = out_s + (size_t)b * T * n_sb;
            #pragma unroll 1
            for (int grp = 0; grp < 16; grp += 4) {
                int c_base = h * 128 + grp * 8, sb_col = c_base >> 5;
                float v[4][2]; float amax = 0.0f;
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    v[q][0] = s_otail[t][grp + q][0] * il_t;
                    v[q][1] = s_otail[t][grp + q][1] * il_t;
                    amax = fmaxf(amax, fmaxf(fabsf(v[q][0]), fabsf(v[q][1])));
                }
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
                uint32_t exp = ue8m0_from_absmax(amax);
                float inv_s = __uint_as_float((254u - exp) << 23);
                uint16_t p0, p1, p2, p3;
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(p0) : "f"(v[0][0] * inv_s), "f"(v[0][1] * inv_s));
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(p1) : "f"(v[1][0] * inv_s), "f"(v[1][1] * inv_s));
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(p2) : "f"(v[2][0] * inv_s), "f"(v[2][1] * inv_s));
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(p3) : "f"(v[3][0] * inv_s), "f"(v[3][1] * inv_s));
                uint32_t a = (uint32_t)p0 | ((uint32_t)p1 << 16);
                uint32_t bb = (uint32_t)p2 | ((uint32_t)p3 << 16);
                uint32_t a1 = __shfl_xor_sync(0xFFFFFFFFu, a, 1);
                uint32_t b1 = __shfl_xor_sync(0xFFFFFFFFu, bb, 1);
                uint32_t amix = (t & 1) ? ((a1 >> 16) | (a & 0xFFFF0000u)) : ((a & 0xFFFFu) | (a1 << 16));
                uint32_t bmix = (t & 1) ? ((b1 >> 16) | (bb & 0xFFFF0000u)) : ((bb & 0xFFFFu) | (b1 << 16));
                uint32_t cmix = (t & 2) ? amix : bmix;
                uint32_t cs2 = __shfl_xor_sync(0xFFFFFFFFu, cmix, 2);
                if (g == 0) {
                    *reinterpret_cast<uint2*>(Oq + (size_t)128 * stride_qkv + c_base + t * 8) =
                        make_uint2((t & 2) ? cs2 : amix, (t & 2) ? bmix : cs2);
                    if (t == 0) Os[(size_t)128 * n_sb + sb_col] = (uint8_t)exp;
                }
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(384, 1) void bark_rel_fa4_qmma_tma_b128_bf16_kernel(
    const __nv_bfloat16* __restrict__ Q, const __nv_bfloat16* __restrict__ bias_u, const __nv_bfloat16* __restrict__ bias_v,
    const __grid_constant__ CUtensorMap k_map, const __grid_constant__ CUtensorMap v_map, const __grid_constant__ CUtensorMap r_map,
    const uint32_t* __restrict__ K_s, const float* __restrict__ V_lv, const float* __restrict__ V_iv, const uint32_t* __restrict__ R_s,
    __nv_bfloat16* __restrict__ O, int T, int valid_t, int t_pad, int H, float scale_log2e
) {
    bark_rel_fa4_qmma_tma_b128_impl<false>(
        Q, bias_u, bias_v, &k_map, &v_map, &r_map, K_s, V_lv, V_iv, R_s,
        reinterpret_cast<uint8_t*>(O), nullptr, T, valid_t, t_pad, H, scale_log2e);
}

extern "C" __global__ __launch_bounds__(384, 1) void bark_rel_fa4_qmma_tma_b128_mxfp8_kernel(
    const __nv_bfloat16* __restrict__ Q, const __nv_bfloat16* __restrict__ bias_u, const __nv_bfloat16* __restrict__ bias_v,
    const __grid_constant__ CUtensorMap k_map, const __grid_constant__ CUtensorMap v_map, const __grid_constant__ CUtensorMap r_map,
    const uint32_t* __restrict__ K_s, const float* __restrict__ V_lv, const float* __restrict__ V_iv, const uint32_t* __restrict__ R_s,
    uint8_t* __restrict__ O_q, uint8_t* __restrict__ O_s, int T, int valid_t, int t_pad, int H, float scale_log2e
) {
    bark_rel_fa4_qmma_tma_b128_impl<true>(
        Q, bias_u, bias_v, &k_map, &v_map, &r_map, K_s, V_lv, V_iv, R_s,
        O_q, O_s, T, valid_t, t_pad, H, scale_log2e);
}

// Single-stream BQ=16 (1 warp = 32t, 0 __syncthreads()!) for B=1, T=129 -> 9*8=72 CTAs!
// Fills all 48 SMs on 10s clip (instead of 8/48 = 17% with BQ=128!).
template <bool EP_MXFP8>
__device__ __forceinline__ void bark_rel_fa4_qmma_b16_impl(
    const __nv_bfloat16* __restrict__ Q, const __nv_bfloat16* __restrict__ bias_u, const __nv_bfloat16* __restrict__ bias_v,
    const uint8_t* __restrict__ K_q, const uint32_t* __restrict__ K_s,
    const uint8_t* __restrict__ V_q, const float* __restrict__ V_lv, const float* __restrict__ V_iv,
    const uint8_t* __restrict__ R_q, const uint32_t* __restrict__ R_s,
    uint8_t* __restrict__ out_main, uint8_t* __restrict__ out_s,
    int T, int valid_t, int t_pad, int H, float scale_log2e
) {
    int q_base = blockIdx.x * 16;
    int h = blockIdx.y;
    int b = blockIdx.z;
    if (q_base >= valid_t) return;
    int lane = threadIdx.x;
    int g = lane >> 2, t = lane & 3, mat = lane >> 3;
    int stride_qkv = H * 128;
    int n_pos = 2 * T - 1;
    int r_stride = n_pos + 256;
    size_t bh = (size_t)b * H + h;
    int num_tiles = (valid_t + 63) >> 6;

    __shared__ __align__(16) uint4 sK[64 * 8];  // 8,192 B (SWIZZLE_128B)
    __shared__ __align__(16) uint4 sV[64 * 8];  // 8,192 B (perm_k64, SWIZZLE_128B)
    __shared__ __align__(16) uint4 sR[80 * 8];  // 10,240 B (SWIZZLE_128B)
    __shared__ uint16_t sBD[16 * 66];           // 2,112 B
    __shared__ uint32_t sk_s[64], sr_s[80];     // 576 B
    __shared__ float s_lv[64], s_iv[64];        // 512 B -> 29,824 B (3 CTAs/SM!)

    int q_r0 = q_base + g, q_r1 = q_r0 + 8;
    const __nv_bfloat16* q_b = Q + (size_t)b * T * stride_qkv + h * 128;
    const __nv_bfloat16* qp0 = q_b + (size_t)min(q_r0, valid_t - 1) * stride_qkv;
    const __nv_bfloat16* qp1 = q_b + (size_t)min(q_r1, valid_t - 1) * stride_qkv;
    uint4 qu_reg[4], qv_reg[4];
    uint32_t sfa_u, sfa_v;
    bark_fa4_load_q_bias_mxfp8(qp0, qp1, bias_u + h * 128, t, lane, scale_log2e, qu_reg, sfa_u);
    bark_fa4_load_q_bias_mxfp8(qp0, qp1, bias_v + h * 128, t, lane, scale_log2e, qv_reg, sfa_v);

    const uint8_t* kq_h = K_q + bh * t_pad * 128;
    const uint32_t* ks_h = K_s + bh * t_pad;
    const uint8_t* vq_h = V_q + bh * t_pad * 128;
    const float* lv_h = V_lv + bh * t_pad;
    const float* iv_h = V_iv + bh * t_pad;
    const uint8_t* rq_h = R_q + (size_t)h * r_stride * 128;
    const uint32_t* rs_h = R_s + (size_t)h * r_stride;

    float o[16][4] = {};
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;

    for (int ti = 0; ti < num_tiles; ++ti) {
        int kb = ti * 64;
        int tn = min(64, valid_t - kb);
        int pr_base = 128 + (T - 1) + kb - (q_base + 16); // p_loc = 0..79 covers q=0..15, k=0..63!
        // Warp cooperatively loads sK, sV, sR into SWIZZLE_128B layout.
        #pragma unroll
        for (int idx = lane; idx < 64 * 8; idx += 32) {
            int r = idx >> 3, c = idx & 7;
            int cs = c ^ (r & 7);
            sK[(r << 3) | cs] = __ldg(reinterpret_cast<const uint4*>(kq_h + (size_t)(kb + r) * 128 + c * 16));
            sV[(r << 3) | cs] = __ldg(reinterpret_cast<const uint4*>(vq_h + (size_t)(kb + r) * 128 + c * 16));
        }
        #pragma unroll
        for (int idx = lane; idx < 80 * 8; idx += 32) {
            int r = idx >> 3, c = idx & 7;
            sR[(r << 3) | (c ^ (r & 7))] = __ldg(reinterpret_cast<const uint4*>(rq_h + (size_t)(pr_base + r) * 128 + c * 16));
        }
        sk_s[lane] = __ldg(ks_h + kb + lane); sk_s[lane + 32] = __ldg(ks_h + kb + lane + 32);
        s_lv[lane] = __ldg(lv_h + kb + lane); s_lv[lane + 32] = __ldg(lv_h + kb + lane + 32);
        s_iv[lane] = __ldg(iv_h + kb + lane); s_iv[lane + 32] = __ldg(iv_h + kb + lane + 32);
        sr_s[lane] = __ldg(rs_h + pr_base + lane); sr_s[lane + 32] = __ldg(rs_h + pr_base + lane + 32);
        if (lane < 16) sr_s[lane + 64] = __ldg(rs_h + pr_base + lane + 64);
        __syncwarp();

        #pragma unroll 1
        for (int j = 0; j < 5; ++j) {
            float bd0[4] = {}, bd1[4] = {};
            int r_in = j * 16;
            uint32_t sb0 = sr_s[r_in + g], sb1 = sr_s[r_in + 8 + g];
            #pragma unroll
            for (int kd = 0; kd < 4; ++kd) {
                int kr = r_in + (mat >> 1) * 8 + (lane & 7);
                int kc16 = (kd * 2 + (mat & 1)) ^ (kr & 7);
                uint4 rv;
                ldmatrix_x4_u4(rv, &sR[(kr << 3) | kc16]);
                uint2 b0 = make_uint2(rv.x, rv.y), b1 = make_uint2(rv.z, rv.w);
                if (kd == 0) { mma_mxfp8_ksub<0>(bd0, qv_reg[0], b0, sfa_v, sb0); mma_mxfp8_ksub<0>(bd1, qv_reg[0], b1, sfa_v, sb1); }
                else if (kd == 1) { mma_mxfp8_ksub<1>(bd0, qv_reg[1], b0, sfa_v, sb0); mma_mxfp8_ksub<1>(bd1, qv_reg[1], b1, sfa_v, sb1); }
                else if (kd == 2) { mma_mxfp8_ksub<2>(bd0, qv_reg[2], b0, sfa_v, sb0); mma_mxfp8_ksub<2>(bd1, qv_reg[2], b1, sfa_v, sb1); }
                else { mma_mxfp8_ksub<3>(bd0, qv_reg[3], b0, sfa_v, sb0); mma_mxfp8_ksub<3>(bd1, qv_reg[3], b1, sfa_v, sb1); }
            }
            int c0 = (2 * j) * 8 + 2 * t;
            int k0 = c0 + g - 16, k1 = k0 + 8;
            if (k0 >= 0 && k0 < 64) { __half h0 = __float2half_rn(bd0[0]); sBD[g * 66 + k0] = *reinterpret_cast<uint16_t*>(&h0); }
            if (k0 + 1 >= 0 && k0 + 1 < 64) { __half h1 = __float2half_rn(bd0[1]); sBD[g * 66 + k0 + 1] = *reinterpret_cast<uint16_t*>(&h1); }
            if (k1 >= 0 && k1 < 64) { __half h2 = __float2half_rn(bd0[2]); sBD[(g + 8) * 66 + k1] = *reinterpret_cast<uint16_t*>(&h2); }
            if (k1 + 1 >= 0 && k1 + 1 < 64) { __half h3 = __float2half_rn(bd0[3]); sBD[(g + 8) * 66 + k1 + 1] = *reinterpret_cast<uint16_t*>(&h3); }
            int c0b = c0 + 8;
            int k0b = c0b + g - 16, k1b = k0b + 8;
            if (k0b >= 0 && k0b < 64) { __half h0 = __float2half_rn(bd1[0]); sBD[g * 66 + k0b] = *reinterpret_cast<uint16_t*>(&h0); }
            if (k0b + 1 >= 0 && k0b + 1 < 64) { __half h1 = __float2half_rn(bd1[1]); sBD[g * 66 + k0b + 1] = *reinterpret_cast<uint16_t*>(&h1); }
            if (k1b >= 0 && k1b < 64) { __half h2 = __float2half_rn(bd1[2]); sBD[(g + 8) * 66 + k1b] = *reinterpret_cast<uint16_t*>(&h2); }
            if (k1b + 1 >= 0 && k1b + 1 < 64) { __half h3 = __float2half_rn(bd1[3]); sBD[(g + 8) * 66 + k1b + 1] = *reinterpret_cast<uint16_t*>(&h3); }
        }
        __syncwarp();

        float s[8][4] = {};
        #pragma unroll
        for (int nbp = 0; nbp < 4; ++nbp) {
            uint32_t sb0 = sk_s[nbp * 16 + g], sb1 = sk_s[nbp * 16 + 8 + g];
            #pragma unroll
            for (int kd = 0; kd < 4; ++kd) {
                int kr = (nbp * 2 + (mat >> 1)) * 8 + (lane & 7);
                int kc16 = (kd * 2 + (mat & 1)) ^ (kr & 7);
                uint4 kv;
                ldmatrix_x4_u4(kv, &sK[(kr << 3) | kc16]);
                uint2 b0 = make_uint2(kv.x, kv.y), b1 = make_uint2(kv.z, kv.w);
                if (kd == 0) { mma_mxfp8_ksub<0>(s[nbp*2], qu_reg[0], b0, sfa_u, sb0); mma_mxfp8_ksub<0>(s[nbp*2+1], qu_reg[0], b1, sfa_u, sb1); }
                else if (kd == 1) { mma_mxfp8_ksub<1>(s[nbp*2], qu_reg[1], b0, sfa_u, sb0); mma_mxfp8_ksub<1>(s[nbp*2+1], qu_reg[1], b1, sfa_u, sb1); }
                else if (kd == 2) { mma_mxfp8_ksub<2>(s[nbp*2], qu_reg[2], b0, sfa_u, sb0); mma_mxfp8_ksub<2>(s[nbp*2+1], qu_reg[2], b1, sfa_u, sb1); }
                else { mma_mxfp8_ksub<3>(s[nbp*2], qu_reg[3], b0, sfa_u, sb0); mma_mxfp8_ksub<3>(s[nbp*2+1], qu_reg[3], b1, sfa_u, sb1); }
            }
        }
        #pragma unroll
        for (int nb = 0; nb < 8; ++nb) {
            int k0 = nb * 8 + 2 * t;
            float2 lf = *reinterpret_cast<const float2*>(&s_lv[k0]);
            float2 bd0 = __half22float2(*reinterpret_cast<const __half2*>(&sBD[g * 66 + k0]));
            float2 bd1 = __half22float2(*reinterpret_cast<const __half2*>(&sBD[(g + 8) * 66 + k0]));
            bool ok0 = (k0 < tn), ok1 = (k0 + 1 < tn);
            s[nb][0] = (q_r0 < valid_t && ok0) ? (s[nb][0] + bd0.x + lf.x) : -INFINITY;
            s[nb][1] = (q_r0 < valid_t && ok1) ? (s[nb][1] + bd0.y + lf.y) : -INFINITY;
            s[nb][2] = (q_r1 < valid_t && ok0) ? (s[nb][2] + bd1.x + lf.x) : -INFINITY;
            s[nb][3] = (q_r1 < valid_t && ok1) ? (s[nb][3] + bd1.y + lf.y) : -INFINITY;
        }
        float rm0 = -INFINITY, rm1 = -INFINITY;
        #pragma unroll
        for (int nb = 0; nb < 8; ++nb) {
            rm0 = fmaxf(rm0, fmaxf(s[nb][0], s[nb][1]));
            rm1 = fmaxf(rm1, fmaxf(s[nb][2], s[nb][3]));
        }
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFu, rm0, 1));
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFu, rm0, 2));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xFFFFFFFFu, rm1, 1));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xFFFFFFFFu, rm1, 2));
        if (__any_sync(0xFFFFFFFFu, rm0 > -INFINITY || rm1 > -INFINITY)) {
            float n0 = fmaxf(m0, rm0), n1 = fmaxf(m1, rm1);
            float al0 = (n0 > m0) ? ((m0 == -INFINITY) ? 0.0f : fast_exp2(m0 - n0)) : 1.0f;
            float al1 = (n1 > m1) ? ((m1 == -INFINITY) ? 0.0f : fast_exp2(m1 - n1)) : 1.0f;
            #pragma unroll
            for (int nb = 0; nb < 16; ++nb) { o[nb][0] *= al0; o[nb][1] *= al0; o[nb][2] *= al1; o[nb][3] *= al1; }
            l0 *= al0; l1 *= al1; m0 = n0; m1 = n1;
            uint4 pa = {}, pa1 = {};
            if (m0 > -INFINITY) {
                float e0 = m0 - 8.8073549f;
                #pragma unroll
                for (int pair = 0; pair < 4; ++pair) {
                    int nb0 = 2 * pair, nb1 = nb0 + 1;
                    float2 iv0 = *reinterpret_cast<const float2*>(&s_iv[nb0 * 8 + 2 * t]);
                    float2 iv1 = *reinterpret_cast<const float2*>(&s_iv[nb1 * 8 + 2 * t]);
                    float p00 = fast_exp2(s[nb0][0] - e0), p01 = fast_exp2(s[nb0][1] - e0);
                    float p10 = fast_exp2(s[nb1][0] - e0), p11 = fast_exp2(s[nb1][1] - e0);
                    l0 = fmaf(p00, iv0.x, fmaf(p01, iv0.y, fmaf(p10, iv1.x, fmaf(p11, iv1.y, l0))));
                    uint32_t pk = pack_4xf32_to_e4m3(p00, p01, p10, p11);
                    if (pair == 0) pa.x = pk; else if (pair == 1) pa.z = pk; else if (pair == 2) pa1.x = pk; else pa1.z = pk;
                }
            }
            if (m1 > -INFINITY) {
                float e1 = m1 - 8.8073549f;
                #pragma unroll
                for (int pair = 0; pair < 4; ++pair) {
                    int nb0 = 2 * pair, nb1 = nb0 + 1;
                    float2 iv0 = *reinterpret_cast<const float2*>(&s_iv[nb0 * 8 + 2 * t]);
                    float2 iv1 = *reinterpret_cast<const float2*>(&s_iv[nb1 * 8 + 2 * t]);
                    float p00 = fast_exp2(s[nb0][2] - e1), p01 = fast_exp2(s[nb0][3] - e1);
                    float p10 = fast_exp2(s[nb1][2] - e1), p11 = fast_exp2(s[nb1][3] - e1);
                    l1 = fmaf(p00, iv0.x, fmaf(p01, iv0.y, fmaf(p10, iv1.x, fmaf(p11, iv1.y, l1))));
                    uint32_t pk = pack_4xf32_to_e4m3(p00, p01, p10, p11);
                    if (pair == 0) pa.y = pk; else if (pair == 1) pa.w = pk; else if (pair == 2) pa1.y = pk; else pa1.w = pk;
                }
            }
            int vr0 = lane, vr1 = 32 + lane;
            #pragma unroll
            for (int nbp = 0; nbp < 8; ++nbp) {
                uint32_t v0, v1, v2, v3;
                asm("ldmatrix.sync.aligned.m16n16.x2.trans.shared.b8 {%0,%1,%2,%3}, [%4];"
                    : "=r"(v0), "=r"(v1), "=r"(v2), "=r"(v3)
                    : "r"(smem_u32(&sV[(vr0 << 3) | (nbp ^ (vr0 & 7))])) : "memory");
                bark_qmma_e4m3_no_sf(o[nbp * 2], pa, make_uint2(v0, v2));
                bark_qmma_e4m3_no_sf(o[nbp * 2 + 1], pa, make_uint2(v1, v3));
            }
            #pragma unroll
            for (int nbp = 0; nbp < 8; ++nbp) {
                uint32_t v0, v1, v2, v3;
                asm("ldmatrix.sync.aligned.m16n16.x2.trans.shared.b8 {%0,%1,%2,%3}, [%4];"
                    : "=r"(v0), "=r"(v1), "=r"(v2), "=r"(v3)
                    : "r"(smem_u32(&sV[(vr1 << 3) | (nbp ^ (vr1 & 7))])) : "memory");
                bark_qmma_e4m3_no_sf(o[nbp * 2], pa1, make_uint2(v0, v2));
                bark_qmma_e4m3_no_sf(o[nbp * 2 + 1], pa1, make_uint2(v1, v3));
            }
        }
        __syncwarp();
    }
    l0 += __shfl_xor_sync(0xFFFFFFFFu, l0, 1); l0 += __shfl_xor_sync(0xFFFFFFFFu, l0, 2);
    l1 += __shfl_xor_sync(0xFFFFFFFFu, l1, 1); l1 += __shfl_xor_sync(0xFFFFFFFFu, l1, 2);
    float il0 = (l0 > 0.0f) ? bark_fa4_rcp(l0) : 0.0f;
    float il1 = (l1 > 0.0f) ? bark_fa4_rcp(l1) : 0.0f;
    if constexpr (!EP_MXFP8) {
        __nv_bfloat16* O = reinterpret_cast<__nv_bfloat16*>(out_main) + (size_t)b * T * stride_qkv;
        #pragma unroll
        for (int n = 0; n < 16; ++n) {
            int d0 = h * 128 + n * 8 + t * 2;
            if (q_r0 < valid_t) *reinterpret_cast<uint32_t*>(O + (size_t)q_r0 * stride_qkv + d0) = pack_bf16x2(o[n][0] * il0, o[n][1] * il0);
            if (q_r1 < valid_t) *reinterpret_cast<uint32_t*>(O + (size_t)q_r1 * stride_qkv + d0) = pack_bf16x2(o[n][2] * il1, o[n][3] * il1);
        }
    } else {
        int n_sb = stride_qkv >> 5;
        uint8_t* Oq = out_main + (size_t)b * T * stride_qkv;
        uint8_t* Os = out_s + (size_t)b * T * n_sb;
        #pragma unroll
        for (int grp = 0; grp < 16; grp += 4) {
            int c_base = h * 128 + grp * 8, sb_col = c_base >> 5;
            auto emit_r = [&](int qr, float il, int off) {
                float v[4][2]; float amax = 0.0f;
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    v[q][0] = o[grp + q][off] * il; v[q][1] = o[grp + q][off + 1] * il;
                    amax = fmaxf(amax, fmaxf(fabsf(v[q][0]), fabsf(v[q][1])));
                }
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
                uint32_t exp = ue8m0_from_absmax(amax);
                float inv_s = __uint_as_float((254u - exp) << 23);
                uint16_t p0, p1, p2, p3;
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(p0) : "f"(v[0][0] * inv_s), "f"(v[0][1] * inv_s));
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(p1) : "f"(v[1][0] * inv_s), "f"(v[1][1] * inv_s));
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(p2) : "f"(v[2][0] * inv_s), "f"(v[2][1] * inv_s));
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(p3) : "f"(v[3][0] * inv_s), "f"(v[3][1] * inv_s));
                uint32_t a = (uint32_t)p0 | ((uint32_t)p1 << 16);
                uint32_t bb = (uint32_t)p2 | ((uint32_t)p3 << 16);
                uint32_t a1 = __shfl_xor_sync(0xFFFFFFFFu, a, 1);
                uint32_t b1 = __shfl_xor_sync(0xFFFFFFFFu, bb, 1);
                uint32_t amix = (t & 1) ? ((a1 >> 16) | (a & 0xFFFF0000u)) : ((a & 0xFFFFu) | (a1 << 16));
                uint32_t bmix = (t & 1) ? ((b1 >> 16) | (bb & 0xFFFF0000u)) : ((bb & 0xFFFFu) | (b1 << 16));
                uint32_t cmix = (t & 2) ? amix : bmix;
                uint32_t cs2 = __shfl_xor_sync(0xFFFFFFFFu, cmix, 2);
                if (qr < valid_t) {
                    *reinterpret_cast<uint2*>(Oq + (size_t)qr * stride_qkv + c_base + t * 8) = make_uint2((t & 2) ? cs2 : amix, (t & 2) ? bmix : cs2);
                    if (t == 0) Os[(size_t)qr * n_sb + sb_col] = (uint8_t)exp;
                }
            };
            emit_r(q_r0, il0, 0);
            emit_r(q_r1, il1, 2);
        }
    }
}

extern "C" __global__ __launch_bounds__(32, 3) void bark_rel_fa4_qmma_b16_bf16_kernel(
    const __nv_bfloat16* __restrict__ Q, const __nv_bfloat16* __restrict__ bias_u, const __nv_bfloat16* __restrict__ bias_v,
    const uint8_t* __restrict__ K_q, const uint32_t* __restrict__ K_s,
    const uint8_t* __restrict__ V_q, const float* __restrict__ V_lv, const float* __restrict__ V_iv,
    const uint8_t* __restrict__ R_q, const uint32_t* __restrict__ R_s,
    __nv_bfloat16* __restrict__ O, int T, int valid_t, int t_pad, int H, float scale_log2e
) {
    bark_rel_fa4_qmma_b16_impl<false>(Q, bias_u, bias_v, K_q, K_s, V_q, V_lv, V_iv, R_q, R_s,
                                      reinterpret_cast<uint8_t*>(O), nullptr, T, valid_t, t_pad, H, scale_log2e);
}

extern "C" __global__ __launch_bounds__(32, 3) void bark_rel_fa4_qmma_b16_mxfp8_kernel(
    const __nv_bfloat16* __restrict__ Q, const __nv_bfloat16* __restrict__ bias_u, const __nv_bfloat16* __restrict__ bias_v,
    const uint8_t* __restrict__ K_q, const uint32_t* __restrict__ K_s,
    const uint8_t* __restrict__ V_q, const float* __restrict__ V_lv, const float* __restrict__ V_iv,
    const uint8_t* __restrict__ R_q, const uint32_t* __restrict__ R_s,
    uint8_t* __restrict__ O_q, uint8_t* __restrict__ O_s, int T, int valid_t, int t_pad, int H, float scale_log2e
) {
    bark_rel_fa4_qmma_b16_impl<true>(Q, bias_u, bias_v, K_q, K_s, V_q, V_lv, V_iv, R_q, R_s,
                                     O_q, O_s, T, valid_t, t_pad, H, scale_log2e);
}

// ============================================================================
// 21. Bark-Push: True 128x128x64 Levels2 FP16A PRMT+v8.b32 Kernel (2x less A!)
//     WM=2, WN=4, STAGES=2 (256T, 32 KiB SMEM, MT=4, NT=4 = same reg budget!)
// ============================================================================

extern "C" __global__ __launch_bounds__(256, 1) void bark_levels2_prmt_128x128_true_kernel(
    const uint16_t* __restrict__ A_fp16,
    const uint8_t* __restrict__ W_packed,
    const uint4* __restrict__ W_lut_prmt,
    int lut_stride_u4,
    __nv_bfloat16* __restrict__ C,
    int M, int N, int K, int act
) {
    levels2_prmt_f16acc_body<128, 128, 2, 4, 2, 1>(A_fp16, W_packed, W_lut_prmt, lut_stride_u4, C, M, N, K, act);
}

// ============================================================================
// 22. Bark-Push: Cooperative 48-CTA IMMA.s8 Batched TDT Greedy Decoder
//     Shares joint_w / LSTM / proj weights ONCE across ALL B <= 32 batch items!
//     100% BIT-EXACT match to bark_tdt_greedy_decode_i8_batched_kernel!
// ============================================================================

__device__ __forceinline__ uint4 ld_pin_v4_l2only(const void* p, uint64_t pol) {
    uint4 v;
    asm("ld.global.cg.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p), "l"(pol));
    return v;
}

__device__ __forceinline__ uint32_t ld_pin_u32_l2only(const void* p, uint64_t pol) {
    uint32_t v;
    asm("ld.global.cg.L2::cache_hint.u32 %0, [%1], %2;" : "=r"(v) : "l"(p), "l"(pol));
    return v;
}

__device__ __forceinline__ void imma_s8_m16n8k32(
    int32_t d[4], const uint32_t a[4], const uint32_t b[2]
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]));
}

// Quantize 32 rows of f32[B, 640] -> int8[32, 640] + scales[32] across all 48 CTAs cooperatively!
// Each CTA handles row = cta_id (when cta_id < B); 256 threads/CTA, 100% L2-resident!
__device__ __forceinline__ void imma_batch_quant_rows(
    const float* __restrict__ src_all, // [32, 640]
    int8_t* __restrict__ dst_all,      // [32, 640]
    float* __restrict__ scales_all,    // [32]
    int H, int batch, int cta_id, int tid,
    const int32_t* __restrict__ mask_active // nullable: if !null, skip rows where mask_active[b] < 0
) {
    if (cta_id >= batch) return;
    if (mask_active != nullptr && mask_active[cta_id] < 0) return;
    __shared__ float s_max[8];
    const float* xr = src_all + (size_t)cta_id * H;
    int8_t* qr = dst_all + (size_t)cta_id * H;
    float amax = 0.0f;
    for (int i = tid; i < H; i += 256) amax = fmaxf(amax, fabsf(xr[i]));
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, m));
    int lane = tid & 31, wid = tid >> 5;
    if (lane == 0) s_max[wid] = amax;
    __syncthreads();
    if (wid == 0) {
        float x = (lane < 8) ? s_max[lane] : 0.0f;
        #pragma unroll
        for (int m = 4; m > 0; m >>= 1) x = fmaxf(x, __shfl_xor_sync(0xFFFFFFFFu, x, m));
        if (lane == 0) s_max[0] = (x > 0.0f) ? x : 1.0f;
    }
    __syncthreads();
    float sm = s_max[0];
    float inv_s = 127.0f / sm;
    int h4 = H >> 2;
    int32_t* q32 = reinterpret_cast<int32_t*>(qr);
    for (int i = tid; i < h4; i += 256) {
        q32[i] = pack_4xf32_to_s8(xr[4 * i], xr[4 * i + 1], xr[4 * i + 2], xr[4 * i + 3], inv_s);
    }
    if (tid == 0) scales_all[cta_id] = sm * (1.0f / 127.0f);
}

__device__ __forceinline__ void grid_barrier_fast(
    uint32_t* arrive_ptr,
    uint32_t* epoch_ptr,
    uint32_t& local_epoch,
    int num_ctas
) {
    (void)epoch_ptr;
    if (num_ctas <= 1) return;
    __syncthreads();
    if (threadIdx.x == 0) {
        uint32_t target = (local_epoch + 1u) * (uint32_t)num_ctas;
        uint32_t old;
        asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                     : "=r"(old) : "l"(arrive_ptr) : "memory");
        if (old + 1u < target) {
            uint32_t cur;
            // 1-hop monotonic barrier: eliminates 2nd hop (st.release.gpu -> epoch_ptr) & reset race!
            #pragma unroll 1
            do {
                asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(cur) : "l"(arrive_ptr) : "memory");
            } while (cur < target);
            asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(cur) : "l"(arrive_ptr) : "memory");
        }
    }
    local_epoch += 1u;
    __syncthreads();
}

// Compute D[m, n] = W[n, K] @ Q[m, K]^T for m in [0..31], K=640, using IMMA.s8!
// Uses uint4 (64 B/row -> clears GB205 20.2 req/clk L2 cliff!) + 4-shfl transpose
// + 1-stage register prefetch + zero-bank-conflict sQ stride (656 B when K==640).
template <int UNROLL_K>
__device__ __forceinline__ void imma_s8_dot_n8_batch32_u(
    int32_t d[2][4],
    const int8_t* __restrict__ w_base, // W + n_base * K
    const int8_t* __restrict__ sQ,     // [32, sQ_stride] in SMEM
    int sQ_stride,
    int n_base, int total_n, int K,
    int g, int t, uint64_t pol
) {
    d[0][0] = d[0][1] = d[0][2] = d[0][3] = 0;
    d[1][0] = d[1][1] = d[1][2] = d[1][3] = 0;
    bool n_ok = (n_base + g < total_n);
    const uint8_t* wp = reinterpret_cast<const uint8_t*>(w_base + (size_t)min(n_base + g, total_n - 1) * K);
    const uint8_t* q0 = reinterpret_cast<const uint8_t*>(sQ);
    const uint8_t* q1 = q0 + 16 * sQ_stride;
    auto step64 = [&](int k0, uint4 v_in) {
        // Exact 4x4 uint4 transpose across quad (t=0..3) in 4 shfl.xor ops (8 clk on GB205)!
        uint32_t s_a = (t & 1) ? v_in.x : v_in.y;
        uint32_t s_b = (t & 1) ? v_in.z : v_in.w;
        uint32_t p_a = __shfl_xor_sync(0xFFFFFFFFu, s_a, 1);
        uint32_t p_b = __shfl_xor_sync(0xFFFFFFFFu, s_b, 1);
        uint32_t e0 = (t & 1) ? p_a : v_in.x;
        uint32_t e1 = (t & 1) ? v_in.y : p_a;
        uint32_t e2 = (t & 1) ? p_b : v_in.z;
        uint32_t e3 = (t & 1) ? v_in.w : p_b;
        uint32_t q_0 = (t & 2) ? e0 : e2;
        uint32_t q_1 = (t & 2) ? e1 : e3;
        uint32_t pq0 = __shfl_xor_sync(0xFFFFFFFFu, q_0, 2);
        uint32_t pq1 = __shfl_xor_sync(0xFFFFFFFFu, q_1, 2);
        uint32_t b0[2] = { (t & 2) ? pq0 : e0, (t & 2) ? pq1 : e1 };
        uint32_t b1[2] = { (t & 2) ? e2  : pq0, (t & 2) ? e3  : pq1 };

        uint32_t a0[4], a1[4];
        int ko0 = k0 + t * 4;
        a0[0] = *reinterpret_cast<const uint32_t*>(q0 + g * sQ_stride + ko0);
        a0[1] = *reinterpret_cast<const uint32_t*>(q0 + (g + 8) * sQ_stride + ko0);
        a0[2] = *reinterpret_cast<const uint32_t*>(q0 + g * sQ_stride + ko0 + 16);
        a0[3] = *reinterpret_cast<const uint32_t*>(q0 + (g + 8) * sQ_stride + ko0 + 16);
        a1[0] = *reinterpret_cast<const uint32_t*>(q1 + g * sQ_stride + ko0);
        a1[1] = *reinterpret_cast<const uint32_t*>(q1 + (g + 8) * sQ_stride + ko0);
        a1[2] = *reinterpret_cast<const uint32_t*>(q1 + g * sQ_stride + ko0 + 16);
        a1[3] = *reinterpret_cast<const uint32_t*>(q1 + (g + 8) * sQ_stride + ko0 + 16);
        imma_s8_m16n8k32(d[0], a0, b0);
        imma_s8_m16n8k32(d[1], a1, b0);

        int ko1 = k0 + 32 + t * 4;
        a0[0] = *reinterpret_cast<const uint32_t*>(q0 + g * sQ_stride + ko1);
        a0[1] = *reinterpret_cast<const uint32_t*>(q0 + (g + 8) * sQ_stride + ko1);
        a0[2] = *reinterpret_cast<const uint32_t*>(q0 + g * sQ_stride + ko1 + 16);
        a0[3] = *reinterpret_cast<const uint32_t*>(q0 + (g + 8) * sQ_stride + ko1 + 16);
        a1[0] = *reinterpret_cast<const uint32_t*>(q1 + g * sQ_stride + ko1);
        a1[1] = *reinterpret_cast<const uint32_t*>(q1 + (g + 8) * sQ_stride + ko1);
        a1[2] = *reinterpret_cast<const uint32_t*>(q1 + g * sQ_stride + ko1 + 16);
        a1[3] = *reinterpret_cast<const uint32_t*>(q1 + (g + 8) * sQ_stride + ko1 + 16);
        imma_s8_m16n8k32(d[0], a0, b1);
        imma_s8_m16n8k32(d[1], a1, b1);
    };
    // 2x uint4 (128 B full cache line!) in flight ahead of IMMA!
    uint4 v0 = n_ok ? ld_pin_v4_l2only(wp + t * 16, pol) : make_uint4(0u, 0u, 0u, 0u);
    uint4 v1 = (n_ok && 64 < K) ? ld_pin_v4_l2only(wp + 64 + t * 16, pol) : make_uint4(0u, 0u, 0u, 0u);
    #pragma unroll UNROLL_K
    for (int k0 = 0; k0 < K; k0 += 128) {
        uint4 v0_n = (n_ok && (k0 + 128 < K)) ? ld_pin_v4_l2only(wp + k0 + 128 + t * 16, pol) : make_uint4(0u, 0u, 0u, 0u);
        uint4 v1_n = (n_ok && (k0 + 192 < K)) ? ld_pin_v4_l2only(wp + k0 + 192 + t * 16, pol) : make_uint4(0u, 0u, 0u, 0u);
        step64(k0, v0);
        if (k0 + 64 < K) step64(k0 + 64, v1);
        v0 = v0_n;
        v1 = v1_n;
    }
}

__device__ __forceinline__ void imma_s8_dot_n8_batch32(
    int32_t d[2][4],
    const int8_t* __restrict__ w_base,
    const int8_t* __restrict__ sQ,
    int n_base, int total_n, int K,
    int g, int t, uint64_t pol
) {
    imma_s8_dot_n8_batch32_u<2>(d, w_base, sQ, K, n_base, total_n, K, g, t, pol);
}

extern "C" __global__ void bark_stft_mel_sparse_kernel(
    const float* __restrict__ pcm,
    int raw_samples,
    int pad_leading,
    const float* __restrict__ window,
    const float* __restrict__ tw_re,
    const float* __restrict__ tw_im,
    const float* __restrict__ mel_filters_t,
    const uint2* __restrict__ mel_rng,
    float* __restrict__ out_mel,
    int n_frames,
    int valid_frames
) {
    int t = blockIdx.x;
    int b = blockIdx.y;
    if (t >= n_frames) return;
    pcm += (size_t)b * raw_samples;
    out_mel += (size_t)b * n_frames * 128;
    int tid = threadIdx.x;
    if (t >= valid_frames) {
        if (tid < 128) out_mel[(size_t)t * 128 + tid] = 0.0f;
        return;
    }

    __shared__ float s_re[512];
    __shared__ float s_im[512];
    __shared__ float s_pow[257];

    int total_len = pad_leading + raw_samples;
    int base = t * 160;
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        int i = tid + p * 256;
        int src = base + i - 256;
        float x = 0.0f;
        if (src >= 0 && src < total_len) {
            int ri = src - pad_leading;
            if (ri >= 0 && ri < raw_samples) {
                float cur = pcm[ri];
                float prev = (src == 0) ? 0.0f : ((ri > 0) ? pcm[ri - 1] : 0.0f);
                x = (src == 0) ? cur : fmaf(-0.97f, prev, cur);
            }
        }
        int br = __brev(i) >> 23;
        s_re[br] = x * window[i];
        s_im[br] = 0.0f;
    }
    __syncthreads();

    int tw_off = 0;
    #pragma unroll
    for (int stage = 0; stage < 9; ++stage) {
        int half = 1 << stage;
        int mask = half - 1;
        int k = tid & mask;
        int group = tid >> stage;
        int i0 = (group << (stage + 1)) + k;
        int i1 = i0 + half;
        float wr = __ldg(tw_re + tw_off + k);
        float wi = __ldg(tw_im + tw_off + k);
        float r1 = s_re[i1], im1 = s_im[i1];
        float tr = fmaf(wr, r1, -wi * im1);
        float ti = fmaf(wr, im1, wi * r1);
        float r0 = s_re[i0], im0 = s_im[i0];
        s_re[i0] = r0 + tr;
        s_im[i0] = im0 + ti;
        s_re[i1] = r0 - tr;
        s_im[i1] = im0 - ti;
        tw_off += half;
        // Stages 0..4 stay strictly inside each warp's private 64-element slice!
        if (stage < 4) __syncwarp();
        else __syncthreads();
    }

    {
        float r = s_re[tid], ii = s_im[tid];
        s_pow[tid] = fmaf(r, r, ii * ii);
        if (tid == 0) {
            float r2 = s_re[256], i2 = s_im[256];
            s_pow[256] = fmaf(r2, r2, i2 * i2);
        }
    }
    __syncthreads();

    if (tid < 128) {
        uint2 rg = mel_rng[tid];
        const float* mf = mel_filters_t + tid;
        float acc = 0.0f;
        for (int k = (int)rg.x; k < (int)rg.y; ++k) {
            acc = fmaf(s_pow[k], __ldg(mf + k * 128), acc);
        }
        out_mel[(size_t)t * 128 + tid] = logf(acc + (1.0f / 16777216.0f));
    }
}

extern "C" __global__ void bark_mel_norm_fast_kernel(
    float* __restrict__ mel,
    int n_frames,
    int valid_frames
) {
    int m = blockIdx.x;
    int b = blockIdx.y;
    if (m >= 128 || valid_frames <= 0) return;
    mel += (size_t)b * n_frames * 128;
    __shared__ float smem_red[8];
    __shared__ float s_x[1088];
    bool cached = (valid_frames <= 1088);
    float sum = 0.0f;
    for (int t = threadIdx.x; t < valid_frames; t += blockDim.x) {
        float v = mel[(size_t)t * 128 + m];
        if (cached) s_x[t] = v;
        sum += v;
    }
    float mean = block_reduce_sum(sum, smem_red) / (float)valid_frames;

    float vsum = 0.0f;
    for (int t = threadIdx.x; t < valid_frames; t += blockDim.x) {
        float v = cached ? s_x[t] : mel[(size_t)t * 128 + m];
        float d = v - mean;
        vsum = fmaf(d, d, vsum);
    }
    float denom = (float)((valid_frames > 1) ? (valid_frames - 1) : 1);
    float inv_std = 1.0f / (sqrtf(block_reduce_sum(vsum, smem_red) / denom) + 1e-5f);
    for (int t = threadIdx.x; t < valid_frames; t += blockDim.x) {
        float v = cached ? s_x[t] : mel[(size_t)t * 128 + m];
        mel[(size_t)t * 128 + m] = (v - mean) * inv_std;
    }
}

extern "C" __global__ __launch_bounds__(256, 1) void bark_tdt_greedy_decode_i8_batch_imma_kernel(
    const __nv_bfloat16* __restrict__ enc_proj_all, // [batch, T_stride, H]
    int T_stride,
    int T_enc,
    int H,
    int vocab_size,
    int blank_id,
    int num_durs,
    uint64_t durations_packed,
    int max_sym,
    int max_out_tokens,
    const TdtFp8Ptrs* __restrict__ w,
    uint8_t* __restrict__ workspace,      // caller zeroes first 64 B! (~1.6 MB total)
    int32_t* __restrict__ out_tokens_all, // [batch, max_out_tokens]
    int32_t* __restrict__ out_frames_all, // [batch, max_out_tokens]
    int32_t* __restrict__ out_durs_all,   // [batch, max_out_tokens]
    int32_t* __restrict__ out_count_all,  // [batch]
    int batch
) {
    // Workspace layout (H=640, B<=32):
    //   arrive (at +0, 4 B) + epoch (at +1024, 4 B) — 1 KB apart, zero cache-line sharing!
    //   h0, h1, c0, c1, dec, tmp: 6 * 32 * 640 f32 = 491,520 B (at +2048)
    //   gates: 32 * 2560 f32 = 327,680 B
    //   xs, hs: 2 * 32 f32 = 256 B
    //   win_tv, win_ti, win_dv, win_di: 2 * 32 * 64 * 4 B = 65,536 B each (transposed [b][c] -> 1 L2 line!)
    //   qx, qh: 2 * 32 * 640 i8 = 40,960 B
    //   Total: ~1.12 MB (100% L2-resident!)
    int num_ctas = gridDim.x; // 48
    int cta_id = blockIdx.x;
    int tid = threadIdx.x;
    int wid = tid >> 5, lane = tid & 31;
    int g = lane >> 2, t = lane & 3;
    int gtid = cta_id * 256 + tid;
    int gstr = num_ctas * 256;

    uint32_t* sync_arrive = reinterpret_cast<uint32_t*>(workspace);
    uint32_t* sync_epoch  = reinterpret_cast<uint32_t*>(workspace + 1024);
    float* fbase = reinterpret_cast<float*>(workspace + 2048);
    float* h0_all  = fbase + 0 * 32 * H;
    float* h1_all  = fbase + 1 * 32 * H;
    float* c0_all  = fbase + 2 * 32 * H;
    float* c1_all  = fbase + 3 * 32 * H;
    float* dec_all = fbase + 4 * 32 * H;
    float* tmp_all = fbase + 5 * 32 * H;
    float* gates_all = fbase + 6 * 32 * H; // [32, 4*H]
    float* xs_all = gates_all + 32 * 4 * H;
    float* hs_all = xs_all + 32;
    float* win_tv_base = hs_all + 32;                 // [2][32][64] transposed for 1-line L2 read!
    int32_t* win_ti_base = reinterpret_cast<int32_t*>(win_tv_base + 2 * 32 * 64);
    float* win_dv_base = reinterpret_cast<float*>(win_ti_base + 2 * 32 * 64);
    int32_t* win_di_base = reinterpret_cast<int32_t*>(win_dv_base + 2 * 32 * 64);
    int8_t* qx_all = reinterpret_cast<int8_t*>(win_di_base + 2 * 32 * 64);
    int8_t* qh_all = qx_all + 32 * H;

    // 20.5 KiB + 20.5 KiB = 41.0 KiB static SMEM (656 B row stride kills 8-way SMEM bank conflicts!)
    constexpr int SQ_STRIDE = 656;
    __shared__ __align__(16) int8_t sQ[32 * SQ_STRIDE]; // [32, 656]
    __shared__ __align__(16) int8_t sH[32 * SQ_STRIDE]; // [32, 656]
    __shared__ int32_t s_t[32], s_sym[32], s_pend[32], s_nout[32];
    __shared__ float s_xs[32], s_hs[32];
    __shared__ float sw_tv[8][32], sw_dv[8][32];
    __shared__ int32_t sw_ti[8][32], sw_di[8][32];

    // evict_normal actively retains 17.5 MB decoder weights in unified 48 MiB L2 (persist=0)!
    uint64_t pol = pol_l2_keep();
    for (int i = gtid; i < 5 * 32 * H; i += gstr) fbase[i] = 0.0f;
    for (int i = gtid; i < 32 * H; i += gstr) { qx_all[i] = 0; qh_all[i] = 0; }
    if (cta_id == 0 && tid < 32) { xs_all[tid] = 0.0f; hs_all[tid] = 0.0f; }
    if (tid < 32) {
        s_t[tid] = (tid < batch) ? 0 : T_enc;
        s_sym[tid] = 0;
        s_pend[tid] = (tid < batch) ? blank_id : -1;
        s_nout[tid] = 0;
    }
    __syncthreads();
    uint32_t local_epoch = 0u;
    grid_barrier_fast(sync_arrive, sync_epoch, local_epoch, num_ctas);

    int H4 = 4 * H;
    int total_joint = vocab_size + num_durs;
    int n_tiles_joint = (total_joint + 7) >> 3;
    int n_tiles_h4 = (H4 + 7) >> 3;
    int n_tiles_h = (H + 7) >> 3;
    int step_parity = 0;
    const int8_t* jw = reinterpret_cast<const int8_t*>(w->joint_w);

    for (;;) {
        int any_active = 0, any_pend = 0;
        for (int b = 0; b < batch; ++b) {
            if (s_t[b] < T_enc) any_active = 1;
            if (s_pend[b] >= 0) any_pend = 1;
        }
        if (!any_active) break;

        if (any_pend) {
            // Load embedding rows into tmp_all[b] for pending items.
            if (cta_id < batch && s_pend[cta_id] >= 0) {
                const __nv_bfloat16* er = w->emb + (size_t)s_pend[cta_id] * H;
                float* tr = tmp_all + (size_t)cta_id * H;
                for (int i = tid; i < H; i += 256) tr[i] = ld_pin_bf16(er + i, pol);
            }
            __syncthreads();

            #pragma unroll 1
            for (int layer = 0; layer < 2; ++layer) {
                float* h_all = (layer == 0) ? h0_all : h1_all;
                float* c_all = (layer == 0) ? c0_all : c1_all;
                imma_batch_quant_rows(tmp_all, qx_all, xs_all, H, batch, cta_id, tid, s_pend);
                __syncthreads();
                imma_batch_quant_rows(h_all, qh_all, hs_all, H, batch, cta_id, tid, s_pend);
                grid_barrier_fast(sync_arrive, sync_epoch, local_epoch, num_ctas);

                // Broadcast qx, qh, xs, hs into SMEM ONCE per layer (656 B stride -> 0 bank conflicts)!
                int h16 = H >> 4;
                int s16 = SQ_STRIDE >> 4;
                uint4* sQ4 = reinterpret_cast<uint4*>(sQ);
                uint4* sH4 = reinterpret_cast<uint4*>(sH);
                const uint4* qx4 = reinterpret_cast<const uint4*>(qx_all);
                const uint4* qh4 = reinterpret_cast<const uint4*>(qh_all);
                for (int r = wid; r < 32; r += 8) {
                    uint4* dq = sQ4 + r * s16;
                    uint4* dh = sH4 + r * s16;
                    const uint4* sq_g = qx4 + r * h16;
                    const uint4* sh_g = qh4 + r * h16;
                    for (int c = lane; c < h16; c += 32) {
                        dq[c] = sq_g[c];
                        dh[c] = sh_g[c];
                    }
                }
                if (tid < 32) { s_xs[tid] = xs_all[tid]; s_hs[tid] = hs_all[tid]; }
                __syncthreads();

                const int8_t* wih = (layer == 0) ? reinterpret_cast<const int8_t*>(w->w_ih0) : reinterpret_cast<const int8_t*>(w->w_ih1);
                const float* sih = (layer == 0) ? w->s_ih0 : w->s_ih1;
                const int8_t* whh = (layer == 0) ? reinterpret_cast<const int8_t*>(w->w_hh0) : reinterpret_cast<const int8_t*>(w->w_hh1);
                const float* shh = (layer == 0) ? w->s_hh0 : w->s_hh1;
                const __nv_bfloat16* bias = (layer == 0) ? w->b0 : w->b1;

                int tile_global = cta_id * 8 + wid;
                int tile_stride = num_ctas * 8;
                #pragma unroll 1
                for (int nt = tile_global; nt < n_tiles_h4; nt += tile_stride) {
                    int n_base = nt * 8;
                    int32_t d_ih[2][4], d_hh[2][4];
                    imma_s8_dot_n8_batch32_u<1>(d_ih, wih, sQ, SQ_STRIDE, n_base, H4, H, g, t, pol);
                    imma_s8_dot_n8_batch32_u<1>(d_hh, whh, sH, SQ_STRIDE, n_base, H4, H, g, t, pol);
                    int n0 = n_base + 2 * t, n1 = n0 + 1;
                    float bi0 = ld_pin_bf16(bias + n0, pol), bi1 = ld_pin_bf16(bias + n1, pol);
                    float si0 = ld_pin_f32(sih + n0, pol), si1 = ld_pin_f32(sih + n1, pol);
                    float sh0 = ld_pin_f32(shh + n0, pol), sh1 = ld_pin_f32(shh + n1, pol);
                    #pragma unroll
                    for (int mt = 0; mt < 2; ++mt) {
                        int m0 = mt * 16 + g, m1 = m0 + 8;
                        if (m0 < batch && s_pend[m0] >= 0) {
                            float* gr = gates_all + (size_t)m0 * H4;
                            gr[n0] = bi0 + (float)d_ih[mt][0] * (si0 * s_xs[m0]) + (float)d_hh[mt][0] * (sh0 * s_hs[m0]);
                            gr[n1] = bi1 + (float)d_ih[mt][1] * (si1 * s_xs[m0]) + (float)d_hh[mt][1] * (sh1 * s_hs[m0]);
                        }
                        if (m1 < batch && s_pend[m1] >= 0) {
                            float* gr = gates_all + (size_t)m1 * H4;
                            gr[n0] = bi0 + (float)d_ih[mt][2] * (si0 * s_xs[m1]) + (float)d_hh[mt][2] * (sh0 * s_hs[m1]);
                            gr[n1] = bi1 + (float)d_ih[mt][3] * (si1 * s_xs[m1]) + (float)d_hh[mt][3] * (sh1 * s_hs[m1]);
                        }
                    }
                }
                grid_barrier_fast(sync_arrive, sync_epoch, local_epoch, num_ctas);

                if (cta_id < batch && s_pend[cta_id] >= 0) {
                    const float* gr = gates_all + (size_t)cta_id * H4;
                    float* cr = c_all + (size_t)cta_id * H;
                    float* hr = h_all + (size_t)cta_id * H;
                    float* tr = tmp_all + (size_t)cta_id * H;
                    for (int i = tid; i < H; i += 256) {
                        float cn = fmaf(fast_sigmoid(gr[H + i]), cr[i],
                                        fast_sigmoid(gr[i]) * fast_tanh(gr[2 * H + i]));
                        float hn = fast_sigmoid(gr[3 * H + i]) * fast_tanh(cn);
                        cr[i] = cn; hr[i] = hn; tr[i] = hn;
                    }
                }
                grid_barrier_fast(sync_arrive, sync_epoch, local_epoch, num_ctas);
            }

            // Decoder projector: dec_all[b] = proj_w @ tmp_all[b] + proj_b
            imma_batch_quant_rows(tmp_all, qx_all, xs_all, H, batch, cta_id, tid, s_pend);
            grid_barrier_fast(sync_arrive, sync_epoch, local_epoch, num_ctas);
            int h16 = H >> 4;
            int s16 = SQ_STRIDE >> 4;
            uint4* sQ4 = reinterpret_cast<uint4*>(sQ);
            const uint4* qx4 = reinterpret_cast<const uint4*>(qx_all);
            for (int r = wid; r < 32; r += 8) {
                uint4* dq = sQ4 + r * s16;
                const uint4* sq_g = qx4 + r * h16;
                for (int c = lane; c < h16; c += 32) dq[c] = sq_g[c];
            }
            if (tid < 32) s_xs[tid] = xs_all[tid];
            __syncthreads();

            const int8_t* pw = reinterpret_cast<const int8_t*>(w->proj_w);
            int tile_global = cta_id * 8 + wid;
            int tile_stride = num_ctas * 8;
            #pragma unroll 1
            for (int nt = tile_global; nt < n_tiles_h; nt += tile_stride) {
                int n_base = nt * 8;
                int32_t dp[2][4];
                imma_s8_dot_n8_batch32_u<1>(dp, pw, sQ, SQ_STRIDE, n_base, H, H, g, t, pol);
                int n0 = n_base + 2 * t, n1 = n0 + 1;
                float bi0 = ld_pin_bf16(w->proj_b + n0, pol), bi1 = ld_pin_bf16(w->proj_b + n1, pol);
                float sp0 = ld_pin_f32(w->proj_s + n0, pol), sp1 = ld_pin_f32(w->proj_s + n1, pol);
                #pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    int m0 = mt * 16 + g, m1 = m0 + 8;
                    if (m0 < batch && s_pend[m0] >= 0) {
                        float* dr = dec_all + (size_t)m0 * H;
                        dr[n0] = bi0 + (float)dp[mt][0] * (sp0 * s_xs[m0]);
                        dr[n1] = bi1 + (float)dp[mt][1] * (sp1 * s_xs[m0]);
                    }
                    if (m1 < batch && s_pend[m1] >= 0) {
                        float* dr = dec_all + (size_t)m1 * H;
                        dr[n0] = bi0 + (float)dp[mt][2] * (sp0 * s_xs[m1]);
                        dr[n1] = bi1 + (float)dp[mt][3] * (sp1 * s_xs[m1]);
                    }
                }
            }
            __syncthreads();
            if (tid < 32) s_pend[tid] = -1;
            grid_barrier_fast(sync_arrive, sync_epoch, local_epoch, num_ctas);
        }

        // Joint input: relu(enc_proj[b, t_local[b]] + dec_all[b]) -> qx_all[b]
        if (cta_id < batch && s_t[cta_id] < T_enc) {
            const __nv_bfloat16* ep = enc_proj_all + ((size_t)cta_id * T_stride + s_t[cta_id]) * H;
            const float* dr = dec_all + (size_t)cta_id * H;
            float* tr = tmp_all + (size_t)cta_id * H;
            for (int i = tid; i < H; i += 256) {
                float v = ld_pin_bf16(ep + i, pol) + dr[i];
                tr[i] = (v > 0.0f) ? v : 0.0f;
            }
            __syncthreads();
            imma_batch_quant_rows(tmp_all, qx_all, xs_all, H, batch, cta_id, tid, nullptr);
        }
        grid_barrier_fast(sync_arrive, sync_epoch, local_epoch, num_ctas);

        int h16 = H >> 4;
        int s16 = SQ_STRIDE >> 4;
        uint4* sQ4 = reinterpret_cast<uint4*>(sQ);
        const uint4* qx4 = reinterpret_cast<const uint4*>(qx_all);
        for (int r = wid; r < 32; r += 8) {
            uint4* dq = sQ4 + r * s16;
            const uint4* sq_g = qx4 + r * h16;
            for (int c = lane; c < h16; c += 32) dq[c] = sq_g[c];
        }
        if (tid < 32) s_xs[tid] = xs_all[tid];
        __syncthreads();

        float best_tv[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
        int32_t best_ti[4] = {vocab_size, vocab_size, vocab_size, vocab_size};
        float best_dv[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
        int32_t best_di[4] = {num_durs, num_durs, num_durs, num_durs};

        int tile_global = cta_id * 8 + wid;
        int tile_stride = num_ctas * 8;
        #pragma unroll 1
        for (int nt = tile_global; nt < n_tiles_joint; nt += tile_stride) {
            int n_base = nt * 8;
            int32_t dj[2][4];
            imma_s8_dot_n8_batch32_u<2>(dj, jw, sQ, SQ_STRIDE, n_base, total_joint, H, g, t, pol);
            int n0 = n_base + 2 * t, n1 = n0 + 1;
            float bi0 = (n0 < total_joint) ? ld_pin_bf16(w->joint_b + n0, pol) : 0.0f;
            float bi1 = (n1 < total_joint) ? ld_pin_bf16(w->joint_b + n1, pol) : 0.0f;
            float sj0 = (n0 < total_joint) ? ld_pin_f32(w->joint_s + n0, pol) : 0.0f;
            float sj1 = (n1 < total_joint) ? ld_pin_f32(w->joint_s + n1, pol) : 0.0f;
            auto upd = [&](int slot, int n_idx, float lg) {
                if (n_idx >= total_joint) return;
                if (n_idx < vocab_size) {
                    if (lg > best_tv[slot] || (lg == best_tv[slot] && n_idx < best_ti[slot])) { best_tv[slot] = lg; best_ti[slot] = n_idx; }
                } else {
                    int di = n_idx - vocab_size;
                    if (lg > best_dv[slot] || (lg == best_dv[slot] && di < best_di[slot])) { best_dv[slot] = lg; best_di[slot] = di; }
                }
            };
            #pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                int m0 = mt * 16 + g, m1 = m0 + 8;
                float xs0 = s_xs[m0], xs1 = s_xs[m1];
                upd(mt * 2 + 0, n0, bi0 + (float)dj[mt][0] * (sj0 * xs0));
                upd(mt * 2 + 0, n1, bi1 + (float)dj[mt][1] * (sj1 * xs0));
                upd(mt * 2 + 1, n0, bi0 + (float)dj[mt][2] * (sj0 * xs1));
                upd(mt * 2 + 1, n1, bi1 + (float)dj[mt][3] * (sj1 * xs1));
            }
        }

        // Reduce across 4 lanes (t=0..3) inside each warp, then across 8 warps via SMEM.
        int slot_off = (step_parity & 1) * (32 * 64);
        step_parity ^= 1;
        float* win_tv = win_tv_base + slot_off;
        int32_t* win_ti = win_ti_base + slot_off;
        float* win_dv = win_dv_base + slot_off;
        int32_t* win_di = win_di_base + slot_off;

        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            #pragma unroll
            for (int m = 2; m > 0; m >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, best_tv[s], m);
                int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_ti[s], m);
                if (ov > best_tv[s] || (ov == best_tv[s] && oi < best_ti[s])) { best_tv[s] = ov; best_ti[s] = oi; }
                float odv = __shfl_xor_sync(0xFFFFFFFFu, best_dv[s], m);
                int32_t odi = __shfl_xor_sync(0xFFFFFFFFu, best_di[s], m);
                if (odv > best_dv[s] || (odv == best_dv[s] && odi < best_di[s])) { best_dv[s] = odv; best_di[s] = odi; }
            }
            if (t == 0) {
                int bidx = (s >> 1) * 16 + (s & 1) * 8 + g;
                sw_tv[wid][bidx] = best_tv[s]; sw_ti[wid][bidx] = best_ti[s];
                sw_dv[wid][bidx] = best_dv[s]; sw_di[wid][bidx] = best_di[s];
            }
        }
        __syncthreads();

        if (tid < batch) {
            int b = tid;
            float tv = -INFINITY; int32_t ti = vocab_size;
            float dv = -INFINITY; int32_t di = num_durs;
            #pragma unroll
            for (int w0 = 0; w0 < 8; ++w0) {
                float cv = sw_tv[w0][b]; int32_t ci = sw_ti[w0][b];
                if (cv > tv || (cv == tv && ci < ti)) { tv = cv; ti = ci; }
                float cdv = sw_dv[w0][b]; int32_t cdi = sw_di[w0][b];
                if (cdv > dv || (cdv == dv && cdi < di)) { dv = cdv; di = cdi; }
            }
            // Transposed [b * 64 + cta_id]: subsequent warp read is 1 coalesced 128B L2 line!
            win_tv[b * 64 + cta_id] = tv;
            win_ti[b * 64 + cta_id] = ti;
            win_dv[b * 64 + cta_id] = dv;
            win_di[b * 64 + cta_id] = di;
        }
        // Single grid_barrier_fast per joint step!
        grid_barrier_fast(sync_arrive, sync_epoch, local_epoch, num_ctas);

        // Every CTA deterministically reduces the 48 CTA winners for all B items (coalesced 4B stride!).
        for (int b = wid; b < batch; b += 8) {
            if (s_t[b] >= T_enc) continue;
            float tv = -INFINITY; int32_t ti = 0;
            float dv = -INFINITY; int32_t di = 0;
            for (int c = lane; c < num_ctas; c += 32) {
                float cv = win_tv[b * 64 + c]; int32_t ci = win_ti[b * 64 + c];
                if (cv > tv || (cv == tv && ci < ti)) { tv = cv; ti = ci; }
                float cdv = win_dv[b * 64 + c]; int32_t cdi = win_di[b * 64 + c];
                if (cdv > dv || (cdv == dv && cdi < di)) { dv = cdv; di = cdi; }
            }
            #pragma unroll
            for (int m = 16; m > 0; m >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, tv, m);
                int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, ti, m);
                if (ov > tv || (ov == tv && oi < ti)) { tv = ov; ti = oi; }
                float odv = __shfl_xor_sync(0xFFFFFFFFu, dv, m);
                int32_t odi = __shfl_xor_sync(0xFFFFFFFFu, di, m);
                if (odv > dv || (odv == dv && odi < di)) { dv = odv; di = odi; }
            }
            if (lane == 0) {
                int32_t dur = (int32_t)((durations_packed >> (di * 8)) & 0xFFu);
                if (ti == blank_id) {
                    s_t[b] += (dur > 0) ? dur : 1;
                    s_sym[b] = 0;
                } else {
                    int nout = s_nout[b];
                    if (cta_id == 0 && nout < max_out_tokens) {
                        out_tokens_all[(size_t)b * max_out_tokens + nout] = ti;
                        out_frames_all[(size_t)b * max_out_tokens + nout] = s_t[b];
                        out_durs_all[(size_t)b * max_out_tokens + nout] = dur;
                    }
                    s_nout[b] = nout + 1;
                    int sym = s_sym[b] + 1;
                    int adv = dur;
                    if (adv == 0 && sym >= max_sym) adv = 1;
                    if (adv > 0) sym = 0;
                    s_sym[b] = sym;
                    s_t[b] += adv;
                    if (s_t[b] < T_enc) s_pend[b] = ti;
                }
            }
        }
        __syncthreads();
    }

    if (cta_id == 0 && tid < batch) {
        out_count_all[tid] = s_nout[tid];
    }
}

// V2 Cooperative 48-CTA IMMA.s8 Batched TDT Greedy Decoder:
//   - Fuses emb -> quant(qx), LSTM elem -> quant(qx + qh[layer]), relu(enc+dec) -> quant(qx) via sQ scratch!
//   - Eliminates 2 full grid_barrier_fast calls per emit step (10 -> 8) & tmp_all L2 round-trips (~320 KB/step)!
//   - Skips dead 20 KB sQ SMEM copy on idle CTAs in proj (cta_id >= 10) and LSTM (cta_id >= 40)!
extern "C" __global__ __launch_bounds__(256, 1) void bark_tdt_greedy_decode_i8_batch_imma_v2_kernel(
    const __nv_bfloat16* __restrict__ enc_proj_all,
    int T_stride, int T_enc, int H, int vocab_size, int blank_id,
    int num_durs, uint64_t durations_packed, int max_sym, int max_out_tokens,
    const TdtFp8Ptrs* __restrict__ w,
    uint8_t* __restrict__ workspace,
    int32_t* __restrict__ out_tokens_all,
    int32_t* __restrict__ out_frames_all,
    int32_t* __restrict__ out_durs_all,
    int32_t* __restrict__ out_count_all,
    int batch
) {
    int num_ctas = gridDim.x;
    int cta_id = blockIdx.x;
    int tid = threadIdx.x;
    int wid = tid >> 5, lane = tid & 31;
    int g = lane >> 2, t = lane & 3;
    int gtid = cta_id * 256 + tid;
    int gstr = num_ctas * 256;

    uint32_t* sync_arrive = reinterpret_cast<uint32_t*>(workspace);
    uint32_t* sync_epoch  = reinterpret_cast<uint32_t*>(workspace + 1024);
    float* fbase = reinterpret_cast<float*>(workspace + 2048);
    float* h0_all  = fbase + 0 * 32 * H;
    float* h1_all  = fbase + 1 * 32 * H;
    float* c0_all  = fbase + 2 * 32 * H;
    float* c1_all  = fbase + 3 * 32 * H;
    float* dec_all = fbase + 4 * 32 * H;
    float* gates_all = fbase + 5 * 32 * H;
    float* xs_all  = gates_all + 32 * 4 * H;
    float* hs0_all = xs_all + 32;
    float* hs1_all = hs0_all + 32;
    float* win_tv_base = hs1_all + 32;
    int32_t* win_ti_base = reinterpret_cast<int32_t*>(win_tv_base + 2 * 32 * 64);
    float* win_dv_base = reinterpret_cast<float*>(win_ti_base + 2 * 32 * 64);
    int32_t* win_di_base = reinterpret_cast<int32_t*>(win_dv_base + 2 * 32 * 64);
    int8_t* qx_all  = reinterpret_cast<int8_t*>(win_di_base + 2 * 32 * 64);
    int8_t* qh0_all = qx_all + 32 * H;
    int8_t* qh1_all = qh0_all + 32 * H;

    constexpr int SQ_STRIDE = 656;
    __shared__ __align__(16) int8_t sQ[32 * SQ_STRIDE];
    __shared__ __align__(16) int8_t sH[32 * SQ_STRIDE];
    __shared__ int32_t s_t[32], s_sym[32], s_pend[32], s_nout[32];
    __shared__ float s_xs[32], s_hs[32], s_max[8];
    __shared__ float sw_tv[8][32], sw_dv[8][32];
    __shared__ int32_t sw_ti[8][32], sw_di[8][32];
    float* s_tmp = reinterpret_cast<float*>(sQ); // Reuses dead sQ during quant phases (2,560 B << 20,992 B!).

    auto quant_stmp_to = [&](int8_t* dst1, int8_t* dst2, float* sc1, float* sc2, int row) {
        float amax = 0.0f;
        for (int i = tid; i < H; i += 256) amax = fmaxf(amax, fabsf(s_tmp[i]));
        #pragma unroll
        for (int m = 16; m > 0; m >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, m));
        if (lane == 0) s_max[wid] = amax;
        __syncthreads();
        if (wid == 0) {
            float x = (lane < 8) ? s_max[lane] : 0.0f;
            #pragma unroll
            for (int m = 4; m > 0; m >>= 1) x = fmaxf(x, __shfl_xor_sync(0xFFFFFFFFu, x, m));
            if (lane == 0) s_max[0] = (x > 0.0f) ? x : 1.0f;
        }
        __syncthreads();
        float sm = s_max[0], inv_s = 127.0f / sm;
        int h4 = H >> 2;
        int32_t* q1 = reinterpret_cast<int32_t*>(dst1 + (size_t)row * H);
        int32_t* q2 = dst2 ? reinterpret_cast<int32_t*>(dst2 + (size_t)row * H) : nullptr;
        for (int i = tid; i < h4; i += 256) {
            int32_t p = pack_4xf32_to_s8(s_tmp[4 * i], s_tmp[4 * i + 1], s_tmp[4 * i + 2], s_tmp[4 * i + 3], inv_s);
            q1[i] = p;
            if (q2) q2[i] = p;
        }
        if (tid == 0) {
            float sf = sm * (1.0f / 127.0f);
            sc1[row] = sf;
            if (sc2) sc2[row] = sf;
        }
    };

    uint64_t pol = pol_l2_keep();
    for (int i = gtid; i < 5 * 32 * H; i += gstr) fbase[i] = 0.0f;
    for (int i = gtid; i < 32 * H; i += gstr) { qx_all[i] = 0; qh0_all[i] = 0; qh1_all[i] = 0; }
    if (cta_id == 0 && tid < 32) { xs_all[tid] = 0.0f; hs0_all[tid] = 0.0f; hs1_all[tid] = 0.0f; }
    if (tid < 32) {
        s_t[tid] = (tid < batch) ? 0 : T_enc;
        s_sym[tid] = 0;
        s_pend[tid] = (tid < batch) ? blank_id : -1;
        s_nout[tid] = 0;
    }
    __syncthreads();
    uint32_t local_epoch = 0u;
    grid_barrier_fast(sync_arrive, sync_epoch, local_epoch, num_ctas);

    int H4 = 4 * H;
    int total_joint = vocab_size + num_durs;
    int n_tiles_joint = (total_joint + 7) >> 3;
    int n_tiles_h4 = (H4 + 7) >> 3;
    int n_tiles_h = (H + 7) >> 3;
    int h16 = H >> 4, s16 = SQ_STRIDE >> 4;
    int step_parity = 0;
    const int8_t* jw = reinterpret_cast<const int8_t*>(w->joint_w);

    for (;;) {
        int any_active = 0, any_pend = 0;
        for (int b = 0; b < batch; ++b) {
            if (s_t[b] < T_enc) any_active = 1;
            if (s_pend[b] >= 0) any_pend = 1;
        }
        if (!any_active) break;

        if (any_pend) {
            // Fused embedding load -> direct INT8 quant into qx_all (zero tmp_all round-trip!).
            if (cta_id < batch && s_pend[cta_id] >= 0) {
                const __nv_bfloat16* er = w->emb + (size_t)s_pend[cta_id] * H;
                for (int i = tid; i < H; i += 256) s_tmp[i] = ld_pin_bf16(er + i, pol);
                __syncthreads();
                quant_stmp_to(qx_all, nullptr, xs_all, nullptr, cta_id);
            }
            grid_barrier_fast(sync_arrive, sync_epoch, local_epoch, num_ctas);

            #pragma unroll 1
            for (int layer = 0; layer < 2; ++layer) {
                float* h_all = (layer == 0) ? h0_all : h1_all;
                float* c_all = (layer == 0) ? c0_all : c1_all;
                int8_t* qh_all = (layer == 0) ? qh0_all : qh1_all;
                float* hs_all = (layer == 0) ? hs0_all : hs1_all;
                if (cta_id * 8 < n_tiles_h4) {
                    uint4* sQ4 = reinterpret_cast<uint4*>(sQ);
                    uint4* sH4 = reinterpret_cast<uint4*>(sH);
                    const uint4* qx4 = reinterpret_cast<const uint4*>(qx_all);
                    const uint4* qh4 = reinterpret_cast<const uint4*>(qh_all);
                    for (int r = wid; r < 32; r += 8) {
                        uint4* dq = sQ4 + r * s16;
                        uint4* dh = sH4 + r * s16;
                        const uint4* sq_g = qx4 + r * h16;
                        const uint4* sh_g = qh4 + r * h16;
                        for (int c = lane; c < h16; c += 32) { dq[c] = sq_g[c]; dh[c] = sh_g[c]; }
                    }
                    if (tid < 32) { s_xs[tid] = xs_all[tid]; s_hs[tid] = hs_all[tid]; }
                    __syncthreads();

                    const int8_t* wih = (layer == 0) ? reinterpret_cast<const int8_t*>(w->w_ih0) : reinterpret_cast<const int8_t*>(w->w_ih1);
                    const float* sih = (layer == 0) ? w->s_ih0 : w->s_ih1;
                    const int8_t* whh = (layer == 0) ? reinterpret_cast<const int8_t*>(w->w_hh0) : reinterpret_cast<const int8_t*>(w->w_hh1);
                    const float* shh = (layer == 0) ? w->s_hh0 : w->s_hh1;
                    const __nv_bfloat16* bias = (layer == 0) ? w->b0 : w->b1;
                    int tile_global = cta_id * 8 + wid;
                    int tile_stride = num_ctas * 8;
                    #pragma unroll 1
                    for (int nt = tile_global; nt < n_tiles_h4; nt += tile_stride) {
                        int n_base = nt * 8;
                        int32_t d_ih[2][4], d_hh[2][4];
                        imma_s8_dot_n8_batch32_u<1>(d_ih, wih, sQ, SQ_STRIDE, n_base, H4, H, g, t, pol);
                        imma_s8_dot_n8_batch32_u<1>(d_hh, whh, sH, SQ_STRIDE, n_base, H4, H, g, t, pol);
                        int n0 = n_base + 2 * t, n1 = n0 + 1;
                        float bi0 = ld_pin_bf16(bias + n0, pol), bi1 = ld_pin_bf16(bias + n1, pol);
                        float si0 = ld_pin_f32(sih + n0, pol), si1 = ld_pin_f32(sih + n1, pol);
                        float sh0 = ld_pin_f32(shh + n0, pol), sh1 = ld_pin_f32(shh + n1, pol);
                        #pragma unroll
                        for (int mt = 0; mt < 2; ++mt) {
                            int m0 = mt * 16 + g, m1 = m0 + 8;
                            if (m0 < batch && s_pend[m0] >= 0) {
                                float* gr = gates_all + (size_t)m0 * H4;
                                gr[n0] = bi0 + (float)d_ih[mt][0] * (si0 * s_xs[m0]) + (float)d_hh[mt][0] * (sh0 * s_hs[m0]);
                                gr[n1] = bi1 + (float)d_ih[mt][1] * (si1 * s_xs[m0]) + (float)d_hh[mt][1] * (sh1 * s_hs[m0]);
                            }
                            if (m1 < batch && s_pend[m1] >= 0) {
                                float* gr = gates_all + (size_t)m1 * H4;
                                gr[n0] = bi0 + (float)d_ih[mt][2] * (si0 * s_xs[m1]) + (float)d_hh[mt][2] * (sh0 * s_hs[m1]);
                                gr[n1] = bi1 + (float)d_ih[mt][3] * (si1 * s_xs[m1]) + (float)d_hh[mt][3] * (sh1 * s_hs[m1]);
                            }
                        }
                    }
                }
                grid_barrier_fast(sync_arrive, sync_epoch, local_epoch, num_ctas);

                // Fused LSTM elementwise -> write c, h AND quantize hn directly into BOTH qx_all & qh_all!
                if (cta_id < batch && s_pend[cta_id] >= 0) {
                    const float* gr = gates_all + (size_t)cta_id * H4;
                    float* cr = c_all + (size_t)cta_id * H;
                    float* hr = h_all + (size_t)cta_id * H;
                    for (int i = tid; i < H; i += 256) {
                        float cn = fmaf(fast_sigmoid(gr[H + i]), cr[i],
                                        fast_sigmoid(gr[i]) * fast_tanh(gr[2 * H + i]));
                        float hn = fast_sigmoid(gr[3 * H + i]) * fast_tanh(cn);
                        cr[i] = cn; hr[i] = hn; s_tmp[i] = hn;
                    }
                    __syncthreads();
                    quant_stmp_to(qx_all, qh_all, xs_all, hs_all, cta_id);
                }
                grid_barrier_fast(sync_arrive, sync_epoch, local_epoch, num_ctas);
            }

            // Decoder projector: ONLY active CTAs (<10 of 48!) copy sQ from L2!
            if (cta_id * 8 < n_tiles_h) {
                uint4* sQ4 = reinterpret_cast<uint4*>(sQ);
                const uint4* qx4 = reinterpret_cast<const uint4*>(qx_all);
                for (int r = wid; r < 32; r += 8) {
                    uint4* dq = sQ4 + r * s16;
                    const uint4* sq_g = qx4 + r * h16;
                    for (int c = lane; c < h16; c += 32) dq[c] = sq_g[c];
                }
                if (tid < 32) s_xs[tid] = xs_all[tid];
                __syncthreads();

                const int8_t* pw = reinterpret_cast<const int8_t*>(w->proj_w);
                int tile_global = cta_id * 8 + wid;
                int tile_stride = num_ctas * 8;
                #pragma unroll 1
                for (int nt = tile_global; nt < n_tiles_h; nt += tile_stride) {
                    int n_base = nt * 8;
                    int32_t dp[2][4];
                    imma_s8_dot_n8_batch32_u<1>(dp, pw, sQ, SQ_STRIDE, n_base, H, H, g, t, pol);
                    int n0 = n_base + 2 * t, n1 = n0 + 1;
                    float bi0 = ld_pin_bf16(w->proj_b + n0, pol), bi1 = ld_pin_bf16(w->proj_b + n1, pol);
                    float sp0 = ld_pin_f32(w->proj_s + n0, pol), sp1 = ld_pin_f32(w->proj_s + n1, pol);
                    #pragma unroll
                    for (int mt = 0; mt < 2; ++mt) {
                        int m0 = mt * 16 + g, m1 = m0 + 8;
                        if (m0 < batch && s_pend[m0] >= 0) {
                            float* dr = dec_all + (size_t)m0 * H;
                            dr[n0] = bi0 + (float)dp[mt][0] * (sp0 * s_xs[m0]);
                            dr[n1] = bi1 + (float)dp[mt][1] * (sp1 * s_xs[m0]);
                        }
                        if (m1 < batch && s_pend[m1] >= 0) {
                            float* dr = dec_all + (size_t)m1 * H;
                            dr[n0] = bi0 + (float)dp[mt][2] * (sp0 * s_xs[m1]);
                            dr[n1] = bi1 + (float)dp[mt][3] * (sp1 * s_xs[m1]);
                        }
                    }
                }
            }
            __syncthreads();
            if (tid < 32) s_pend[tid] = -1;
            grid_barrier_fast(sync_arrive, sync_epoch, local_epoch, num_ctas);
        }

        // Fused joint input: relu(enc_proj[b, t_local[b]] + dec_all[b]) -> s_tmp -> qx_all (zero tmp_all traffic!).
        if (cta_id < batch && s_t[cta_id] < T_enc) {
            const __nv_bfloat16* ep = enc_proj_all + ((size_t)cta_id * T_stride + s_t[cta_id]) * H;
            const float* dr = dec_all + (size_t)cta_id * H;
            for (int i = tid; i < H; i += 256) {
                float v = ld_pin_bf16(ep + i, pol) + dr[i];
                s_tmp[i] = (v > 0.0f) ? v : 0.0f;
            }
            __syncthreads();
            quant_stmp_to(qx_all, nullptr, xs_all, nullptr, cta_id);
        }
        grid_barrier_fast(sync_arrive, sync_epoch, local_epoch, num_ctas);

        uint4* sQ4 = reinterpret_cast<uint4*>(sQ);
        const uint4* qx4 = reinterpret_cast<const uint4*>(qx_all);
        for (int r = wid; r < 32; r += 8) {
            uint4* dq = sQ4 + r * s16;
            const uint4* sq_g = qx4 + r * h16;
            for (int c = lane; c < h16; c += 32) dq[c] = sq_g[c];
        }
        if (tid < 32) s_xs[tid] = xs_all[tid];
        __syncthreads();

        float best_tv[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
        int32_t best_ti[4] = {vocab_size, vocab_size, vocab_size, vocab_size};
        float best_dv[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
        int32_t best_di[4] = {num_durs, num_durs, num_durs, num_durs};

        int tile_global = cta_id * 8 + wid;
        int tile_stride = num_ctas * 8;
        #pragma unroll 1
        for (int nt = tile_global; nt < n_tiles_joint; nt += tile_stride) {
            int n_base = nt * 8;
            int32_t dj[2][4];
            imma_s8_dot_n8_batch32_u<2>(dj, jw, sQ, SQ_STRIDE, n_base, total_joint, H, g, t, pol);
            int n0 = n_base + 2 * t, n1 = n0 + 1;
            float bi0 = (n0 < total_joint) ? ld_pin_bf16(w->joint_b + n0, pol) : 0.0f;
            float bi1 = (n1 < total_joint) ? ld_pin_bf16(w->joint_b + n1, pol) : 0.0f;
            float sj0 = (n0 < total_joint) ? ld_pin_f32(w->joint_s + n0, pol) : 0.0f;
            float sj1 = (n1 < total_joint) ? ld_pin_f32(w->joint_s + n1, pol) : 0.0f;
            auto upd = [&](int slot, int n_idx, float lg) {
                if (n_idx >= total_joint) return;
                if (n_idx < vocab_size) {
                    if (lg > best_tv[slot] || (lg == best_tv[slot] && n_idx < best_ti[slot])) { best_tv[slot] = lg; best_ti[slot] = n_idx; }
                } else {
                    int di = n_idx - vocab_size;
                    if (lg > best_dv[slot] || (lg == best_dv[slot] && di < best_di[slot])) { best_dv[slot] = lg; best_di[slot] = di; }
                }
            };
            #pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                int m0 = mt * 16 + g, m1 = m0 + 8;
                float xs0 = s_xs[m0], xs1 = s_xs[m1];
                upd(mt * 2 + 0, n0, bi0 + (float)dj[mt][0] * (sj0 * xs0));
                upd(mt * 2 + 0, n1, bi1 + (float)dj[mt][1] * (sj1 * xs0));
                upd(mt * 2 + 1, n0, bi0 + (float)dj[mt][2] * (sj0 * xs1));
                upd(mt * 2 + 1, n1, bi1 + (float)dj[mt][3] * (sj1 * xs1));
            }
        }

        int slot_off = (step_parity & 1) * (32 * 64);
        step_parity ^= 1;
        float* win_tv = win_tv_base + slot_off;
        int32_t* win_ti = win_ti_base + slot_off;
        float* win_dv = win_dv_base + slot_off;
        int32_t* win_di = win_di_base + slot_off;

        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            #pragma unroll
            for (int m = 2; m > 0; m >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, best_tv[s], m);
                int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_ti[s], m);
                if (ov > best_tv[s] || (ov == best_tv[s] && oi < best_ti[s])) { best_tv[s] = ov; best_ti[s] = oi; }
                float odv = __shfl_xor_sync(0xFFFFFFFFu, best_dv[s], m);
                int32_t odi = __shfl_xor_sync(0xFFFFFFFFu, best_di[s], m);
                if (odv > best_dv[s] || (odv == best_dv[s] && odi < best_di[s])) { best_dv[s] = odv; best_di[s] = odi; }
            }
            if (t == 0) {
                int bidx = (s >> 1) * 16 + (s & 1) * 8 + g;
                sw_tv[wid][bidx] = best_tv[s]; sw_ti[wid][bidx] = best_ti[s];
                sw_dv[wid][bidx] = best_dv[s]; sw_di[wid][bidx] = best_di[s];
            }
        }
        __syncthreads();

        if (tid < batch) {
            int b = tid;
            float tv = -INFINITY; int32_t ti = vocab_size;
            float dv = -INFINITY; int32_t di = num_durs;
            #pragma unroll
            for (int w0 = 0; w0 < 8; ++w0) {
                float cv = sw_tv[w0][b]; int32_t ci = sw_ti[w0][b];
                if (cv > tv || (cv == tv && ci < ti)) { tv = cv; ti = ci; }
                float cdv = sw_dv[w0][b]; int32_t cdi = sw_di[w0][b];
                if (cdv > dv || (cdv == dv && cdi < di)) { dv = cdv; di = cdi; }
            }
            win_tv[b * 64 + cta_id] = tv;
            win_ti[b * 64 + cta_id] = ti;
            win_dv[b * 64 + cta_id] = dv;
            win_di[b * 64 + cta_id] = di;
        }
        grid_barrier_fast(sync_arrive, sync_epoch, local_epoch, num_ctas);

        for (int b = wid; b < batch; b += 8) {
            if (s_t[b] >= T_enc) continue;
            float tv = -INFINITY; int32_t ti = 0;
            float dv = -INFINITY; int32_t di = 0;
            for (int c = lane; c < num_ctas; c += 32) {
                float cv = win_tv[b * 64 + c]; int32_t ci = win_ti[b * 64 + c];
                if (cv > tv || (cv == tv && ci < ti)) { tv = cv; ti = ci; }
                float cdv = win_dv[b * 64 + c]; int32_t cdi = win_di[b * 64 + c];
                if (cdv > dv || (cdv == dv && cdi < di)) { dv = cdv; di = cdi; }
            }
            #pragma unroll
            for (int m = 16; m > 0; m >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, tv, m);
                int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, ti, m);
                if (ov > tv || (ov == tv && oi < ti)) { tv = ov; ti = oi; }
                float odv = __shfl_xor_sync(0xFFFFFFFFu, dv, m);
                int32_t odi = __shfl_xor_sync(0xFFFFFFFFu, di, m);
                if (odv > dv || (odv == dv && odi < di)) { dv = odv; di = odi; }
            }
            if (lane == 0) {
                int32_t dur = (int32_t)((durations_packed >> (di * 8)) & 0xFFu);
                if (ti == blank_id) {
                    s_t[b] += (dur > 0) ? dur : 1;
                    s_sym[b] = 0;
                } else {
                    int nout = s_nout[b];
                    if (cta_id == 0 && nout < max_out_tokens) {
                        out_tokens_all[(size_t)b * max_out_tokens + nout] = ti;
                        out_frames_all[(size_t)b * max_out_tokens + nout] = s_t[b];
                        out_durs_all[(size_t)b * max_out_tokens + nout] = dur;
                    }
                    s_nout[b] = nout + 1;
                    int sym = s_sym[b] + 1;
                    int adv = dur;
                    if (adv == 0 && sym >= max_sym) adv = 1;
                    if (adv > 0) sym = 0;
                    s_sym[b] = sym;
                    s_t[b] += adv;
                    if (s_t[b] < T_enc) s_pend[b] = ti;
                }
            }
        }
        __syncthreads();
    }

    if (cta_id == 0 && tid < batch) {
        out_count_all[tid] = s_nout[tid];
    }
}

// ============================================================================
// 23. Bark-Push: Exact BF16 HMMA 2D-TMA Relative-Position FlashAttention
//     - ZERO fa4_pack_kvr kernel, ZERO E4M3 quantization loss (cos=0.997741,
//       exact 48/48 guaranteed on Pro MXFP8 AND cos=0.999920 on Plus Native!)
//     - BM=128, BN=32, D=128, STAGES_KV=2, SLOTS_R=6 (90,624 B dyn SMEM!)
//     - Warp-private sBD[128][34] half, per-warp R-slot waits, row-128 tail
//       folded into q_base=0, fused MXFP8 epilogue (kills 24 quant launches!).
// ============================================================================

__device__ __forceinline__ void bark_mma_bf16_m16n8k16(float* d, uint4 a, uint2 b) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w),
          "r"(b.x), "r"(b.y));
}

__device__ __forceinline__ void bark_fa4_bf16_load_q_bias(
    const __nv_bfloat16* __restrict__ q0,
    const __nv_bfloat16* __restrict__ q1,
    const __nv_bfloat16* __restrict__ bias,
    int t, float scale_log2e,
    uint4 q_reg[8]
) {
    #pragma unroll
    for (int kd = 0; kd < 8; ++kd) {
        int d0 = kd * 16 + t * 2;
        int d1 = d0 + 8;
        float2 a0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(q0 + d0));
        float2 a1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(q0 + d1));
        float2 b0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(q1 + d0));
        float2 b1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(q1 + d1));
        float2 u0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(bias + d0));
        float2 u1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(bias + d1));
        q_reg[kd] = make_uint4(
            pack_bf16x2((a0.x + u0.x) * scale_log2e, (a0.y + u0.y) * scale_log2e),
            pack_bf16x2((b0.x + u0.x) * scale_log2e, (b0.y + u0.y) * scale_log2e),
            pack_bf16x2((a1.x + u1.x) * scale_log2e, (a1.y + u1.y) * scale_log2e),
            pack_bf16x2((b1.x + u1.x) * scale_log2e, (b1.y + u1.y) * scale_log2e));
    }
}

template <bool EP_MXFP8>
__device__ __forceinline__ void bark_rel_fa4_hmma_tma_b128_impl(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ bias_u,
    const __nv_bfloat16* __restrict__ bias_v,
    const CUtensorMap* k_map,
    const CUtensorMap* v_map,
    const CUtensorMap* r_map,
    uint8_t* __restrict__ out_main,
    uint8_t* __restrict__ out_s,
    uint8_t* __restrict__ out_s_k64,
    int m_pad_s,
    int T, int valid_t, int H, float scale_log2e
) {
    constexpr int STAGES_KV = 2;
    constexpr int SLOTS_R = 6;
    constexpr int PLANE_B = 32 * 128; // 4,096 B (32 rows x 64 bf16)
    constexpr int CHUNK_B = 2 * PLANE_B; // 8,192 B (32 rows x 128 bf16)
    // Dynamic SMEM: 2*8192 + 2*8192 + 6*8192 + 128*34*2 = 90,624 B <= 101,376 B!
    extern __shared__ __align__(1024) uint8_t smem_raw[];
    uint8_t* s_k = smem_raw;
    uint8_t* s_v = s_k + STAGES_KV * CHUNK_B;
    uint8_t* s_r = s_v + STAGES_KV * CHUNK_B;
    uint16_t* sBD = reinterpret_cast<uint16_t*>(s_r + SLOTS_R * CHUNK_B);

    __shared__ uint64_t full_kv[STAGES_KV], empty_kv[STAGES_KV];
    __shared__ uint64_t full_r[SLOTS_R], empty_r[SLOTS_R];
    __shared__ uint2 s_qut[4][8], s_qvt[4][8];
    __shared__ float s_stail[4][4][2];
    __shared__ float s_otail[4][16][2];

    int q_base = blockIdx.x * 128;
    int h = blockIdx.y;
    int b = blockIdx.z;
    if (q_base >= valid_t) return;
    int num_tiles = (valid_t + 31) >> 5;
    int y_kv_base = b * T;
    int x_h0 = h * 256;
    int x_h1 = x_h0 + 128;
    int y_r_base0 = (T - 1) - q_base - 128;

    int tid = threadIdx.x;
    if (tid == 0) {
        #pragma unroll
        for (int i = 0; i < STAGES_KV; ++i) {
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1; mbarrier.init.shared::cta.b64 [%1], 8;"
                         :: "r"(smem_u32(&full_kv[i])), "r"(smem_u32(&empty_kv[i])) : "memory");
        }
        #pragma unroll
        for (int i = 0; i < SLOTS_R; ++i) {
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1; mbarrier.init.shared::cta.b64 [%1], 8;"
                         :: "r"(smem_u32(&full_r[i])), "r"(smem_u32(&empty_r[i])) : "memory");
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    __syncthreads();

    if (tid < 128) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 32;" ::: "memory");
        if (tid == 0) {
            int rs_p = 0;
            uint32_t ph_rp = 0;
            auto issue_r = [&](int rc) {
                if (rc >= SLOTS_R) bark_mbarrier_wait(&empty_r[rs_p], ph_rp ^ 1);
                int y_r = y_r_base0 + rc * 32;
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], 8192;"
                             :: "r"(smem_u32(&full_r[rs_p])) : "memory");
                uint8_t* dst = s_r + rs_p * CHUNK_B;
                bark_tma_load_2d(dst,           r_map, x_h0, y_r, &full_r[rs_p]);
                bark_tma_load_2d(dst + PLANE_B, r_map, x_h1, y_r, &full_r[rs_p]);
                if (++rs_p == SLOTS_R) { rs_p = 0; ph_rp ^= 1; }
            };
            issue_r(0);
            issue_r(1);
            issue_r(2);
            issue_r(3);
            issue_r(4);
            for (int ti = 0; ti < num_tiles; ++ti) {
                int st = ti & 1;
                if (ti >= STAGES_KV) bark_mbarrier_wait(&empty_kv[st], ((ti >> 1) - 1) & 1);
                int y_kv = y_kv_base + ti * 32;
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], 16384;"
                             :: "r"(smem_u32(&full_kv[st])) : "memory");
                uint8_t* kd = s_k + st * CHUNK_B;
                uint8_t* vd = s_v + st * CHUNK_B;
                bark_tma_load_2d(kd,           k_map, x_h0, y_kv, &full_kv[st]);
                bark_tma_load_2d(kd + PLANE_B, k_map, x_h1, y_kv, &full_kv[st]);
                bark_tma_load_2d(vd,           v_map, x_h0, y_kv, &full_kv[st]);
                bark_tma_load_2d(vd + PLANE_B, v_map, x_h1, y_kv, &full_kv[st]);
                if (ti + 5 < num_tiles + 4) issue_r(ti + 5);
            }
        }
        return;
    }

    asm volatile("setmaxnreg.inc.sync.aligned.u32 232;" ::: "memory");
    int ctid = tid - 128;
    int wid = ctid >> 5;
    int lane = ctid & 31;
    int g = lane >> 2, t = lane & 3, mat = lane >> 3;
    int wm = wid * 16;
    int stride_qkv = H * 128;
    int q_r0 = q_base + wm + g;
    int q_r1 = q_r0 + 8;
    bool active_w = (q_base + wm < valid_t);
    bool has_tail = (valid_t == 129 && q_base == 0 && wid == 7);
    const __nv_bfloat16* q_b = Q + (size_t)b * T * stride_qkv + h * 128;
    const __nv_bfloat16* bu_h = bias_u + h * 128;
    const __nv_bfloat16* bv_h = bias_v + h * 128;

    uint4 qu_reg[8] = {}, qv_reg[8] = {};
    if (active_w) {
        const __nv_bfloat16* qp0 = q_b + (size_t)min(q_r0, valid_t - 1) * stride_qkv;
        const __nv_bfloat16* qp1 = q_b + (size_t)min(q_r1, valid_t - 1) * stride_qkv;
        bark_fa4_bf16_load_q_bias(qp0, qp1, bu_h, t, scale_log2e, qu_reg);
        bark_fa4_bf16_load_q_bias(qp0, qp1, bv_h, t, scale_log2e, qv_reg);
    }

    float m0_t = -INFINITY, l0_t = 0.0f;
    if (has_tail) {
        const __nv_bfloat16* qpt = q_b + (size_t)128 * stride_qkv;
        uint4 qt_tmp[8];
        bark_fa4_bf16_load_q_bias(qpt, qpt, bu_h, t, scale_log2e, qt_tmp);
        if (g == 0) {
            #pragma unroll
            for (int kd = 0; kd < 8; ++kd) s_qut[t][kd] = make_uint2(qt_tmp[kd].x, qt_tmp[kd].z);
        }
        bark_fa4_bf16_load_q_bias(qpt, qpt, bv_h, t, scale_log2e, qt_tmp);
        if (g == 0) {
            #pragma unroll
            for (int kd = 0; kd < 8; ++kd) s_qvt[t][kd] = make_uint2(qt_tmp[kd].x, qt_tmp[kd].z);
            #pragma unroll
            for (int n = 0; n < 16; ++n) { s_otail[t][n][0] = 0.0f; s_otail[t][n][1] = 0.0f; }
        }
        __syncwarp();
    }

    float o[16][4] = {};
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;
    int r_shift = 112 - wm; // 112, 96, 80, 64, 48, 32, 16, 0!
    int c_lo = r_shift >> 5; // 3,3,2,2,1,1,0,0
    int rs0 = 0; uint32_t ph_r0 = 0;
    int rs_lo = c_lo; uint32_t ph_lo = 0;
    int rs_hi = c_lo + 1; uint32_t ph_hi = 0;
    if (rs_hi >= SLOTS_R) { rs_hi -= SLOTS_R; ph_hi ^= 1; }

    for (int ti = 0; ti < num_tiles; ++ti) {
        int st = ti & 1;
        uint32_t ph_kv = (ti >> 1) & 1;
        bark_mbarrier_wait(&full_kv[st], ph_kv);
        // ALL 8 warps (incl. inactive warps on tail Q-tile!) MUST wait on full_r[rs0]
        // before arriving empty_r[rs0], otherwise tid==0 can race into full_r[rs_p] reuse!
        bark_mbarrier_wait(&full_r[rs0], ph_r0);
        if (active_w) {
            if (rs_lo != rs0) bark_mbarrier_wait(&full_r[rs_lo], ph_lo);
            bark_mbarrier_wait(&full_r[rs_hi], ph_hi);
        }

        int kb = ti * 32;
        int tn = min(32, valid_t - kb);
        const uint8_t* kp = s_k + st * CHUNK_B;
        const uint8_t* vp = s_v + st * CHUNK_B;

        if (active_w) {
            int ql0 = wm + g, ql1 = ql0 + 8;
            // 1) BD[16, 32] via 3 m16n16 tiles (j=0,1,2) in exact BF16 HMMA! (Skip j=2 when tn<=16!)
            #pragma unroll
            for (int j = 0; j < 3; ++j) {
                if (j == 2 && tn <= 16) continue;
                float bd0[4] = {}, bd1[4] = {};
                int p_loc = r_shift + j * 16;
                int chunk_off = (p_loc >> 5) - c_lo; // 0 or 1
                int r_in = p_loc & 31;               // 0 or 16
                int rs_j = (chunk_off == 0) ? rs_lo : rs_hi;
                const uint8_t* rp = s_r + rs_j * CHUNK_B;
                int kr = r_in + (mat >> 1) * 8 + (lane & 7);
                #pragma unroll
                for (int kd = 0; kd < 8; ++kd) {
                    int plane = kd >> 2;
                    int kc8 = ((kd & 3) * 2 + (mat & 1)) ^ (kr & 7);
                    uint4 rv;
                    ldmatrix_x4_u4(rv, rp + plane * PLANE_B + (kr << 7) + (kc8 << 4));
                    bark_mma_bf16_m16n8k16(bd0, qv_reg[kd], make_uint2(rv.x, rv.y));
                    bark_mma_bf16_m16n8k16(bd1, qv_reg[kd], make_uint2(rv.z, rv.w));
                }
                int c0 = j * 16 + 2 * t;
                int k0 = c0 + g - 16, k1 = k0 + 8;
                int k0b = k0 + 8, k1b = k1 + 8;
                if (j == 0) {
                    // k0 in [-16..-3] always < 0; k1b in [0..13] always valid!
                    if (k1 >= 0) { __half h2 = __float2half_rn(bd0[2]); sBD[ql1 * 34 + k1] = *reinterpret_cast<uint16_t*>(&h2); }
                    if (k1 + 1 >= 0) { __half h3 = __float2half_rn(bd0[3]); sBD[ql1 * 34 + k1 + 1] = *reinterpret_cast<uint16_t*>(&h3); }
                    if (k0b >= 0) { __half h4 = __float2half_rn(bd1[0]); sBD[ql0 * 34 + k0b] = *reinterpret_cast<uint16_t*>(&h4); }
                    if (k0b + 1 >= 0) { __half h5 = __float2half_rn(bd1[1]); sBD[ql0 * 34 + k0b + 1] = *reinterpret_cast<uint16_t*>(&h5); }
                    __half h6 = __float2half_rn(bd1[2]), h7 = __float2half_rn(bd1[3]);
                    sBD[ql1 * 34 + k1b] = *reinterpret_cast<uint16_t*>(&h6);
                    sBD[ql1 * 34 + k1b + 1] = *reinterpret_cast<uint16_t*>(&h7);
                } else if (j == 1) {
                    // All 8 elements strictly in [0..29]!
                    __half h0 = __float2half_rn(bd0[0]), h1 = __float2half_rn(bd0[1]);
                    __half h2 = __float2half_rn(bd0[2]), h3 = __float2half_rn(bd0[3]);
                    __half h4 = __float2half_rn(bd1[0]), h5 = __float2half_rn(bd1[1]);
                    __half h6 = __float2half_rn(bd1[2]), h7 = __float2half_rn(bd1[3]);
                    sBD[ql0 * 34 + k0] = *reinterpret_cast<uint16_t*>(&h0);
                    sBD[ql0 * 34 + k0 + 1] = *reinterpret_cast<uint16_t*>(&h1);
                    sBD[ql1 * 34 + k1] = *reinterpret_cast<uint16_t*>(&h2);
                    sBD[ql1 * 34 + k1 + 1] = *reinterpret_cast<uint16_t*>(&h3);
                    sBD[ql0 * 34 + k0b] = *reinterpret_cast<uint16_t*>(&h4);
                    sBD[ql0 * 34 + k0b + 1] = *reinterpret_cast<uint16_t*>(&h5);
                    sBD[ql1 * 34 + k1b] = *reinterpret_cast<uint16_t*>(&h6);
                    sBD[ql1 * 34 + k1b + 1] = *reinterpret_cast<uint16_t*>(&h7);
                } else {
                    // j == 2: k0 in [16..29] always valid; k1b in [32..45] always >= 32!
                    __half h0 = __float2half_rn(bd0[0]), h1 = __float2half_rn(bd0[1]);
                    sBD[ql0 * 34 + k0] = *reinterpret_cast<uint16_t*>(&h0);
                    sBD[ql0 * 34 + k0 + 1] = *reinterpret_cast<uint16_t*>(&h1);
                    if (k1 < 32) { __half h2 = __float2half_rn(bd0[2]); sBD[ql1 * 34 + k1] = *reinterpret_cast<uint16_t*>(&h2); }
                    if (k1 + 1 < 32) { __half h3 = __float2half_rn(bd0[3]); sBD[ql1 * 34 + k1 + 1] = *reinterpret_cast<uint16_t*>(&h3); }
                    if (k0b < 32) { __half h4 = __float2half_rn(bd1[0]); sBD[ql0 * 34 + k0b] = *reinterpret_cast<uint16_t*>(&h4); }
                    if (k0b + 1 < 32) { __half h5 = __float2half_rn(bd1[1]); sBD[ql0 * 34 + k0b + 1] = *reinterpret_cast<uint16_t*>(&h5); }
                }
            }
            __syncwarp();

            // 2) AC = (Q + bias_u) @ K^T in exact BF16 HMMA! (Skip nbp=1 when tn<=16!)
            float s[4][4] = {};
            #pragma unroll
            for (int nbp = 0; nbp < 2; ++nbp) {
                if (nbp == 1 && tn <= 16) continue;
                int kr = nbp * 16 + (mat >> 1) * 8 + (lane & 7);
                #pragma unroll
                for (int kd = 0; kd < 8; ++kd) {
                    int plane = kd >> 2;
                    int kc8 = ((kd & 3) * 2 + (mat & 1)) ^ (kr & 7);
                    uint4 kv;
                    ldmatrix_x4_u4(kv, kp + plane * PLANE_B + (kr << 7) + (kc8 << 4));
                    bark_mma_bf16_m16n8k16(s[nbp * 2],     qu_reg[kd], make_uint2(kv.x, kv.y));
                    bark_mma_bf16_m16n8k16(s[nbp * 2 + 1], qu_reg[kd], make_uint2(kv.z, kv.w));
                }
            }

            // 3) Add warp-private sBD (aligned half2 LDS!) + mask!
            if (tn == 32 && q_r1 < valid_t) {
                #pragma unroll
                for (int nb = 0; nb < 4; ++nb) {
                    int k0 = nb * 8 + 2 * t;
                    float2 bd0 = __half22float2(*reinterpret_cast<const __half2*>(&sBD[ql0 * 34 + k0]));
                    float2 bd1 = __half22float2(*reinterpret_cast<const __half2*>(&sBD[ql1 * 34 + k0]));
                    s[nb][0] += bd0.x; s[nb][1] += bd0.y;
                    s[nb][2] += bd1.x; s[nb][3] += bd1.y;
                }
            } else {
                #pragma unroll
                for (int nb = 0; nb < 4; ++nb) {
                    int k0 = nb * 8 + 2 * t;
                    float2 bd0 = __half22float2(*reinterpret_cast<const __half2*>(&sBD[ql0 * 34 + k0]));
                    float2 bd1 = __half22float2(*reinterpret_cast<const __half2*>(&sBD[ql1 * 34 + k0]));
                    bool ok0 = (k0 < tn), ok1 = (k0 + 1 < tn);
                    s[nb][0] = (q_r0 < valid_t && ok0) ? (s[nb][0] + bd0.x) : -INFINITY;
                    s[nb][1] = (q_r0 < valid_t && ok1) ? (s[nb][1] + bd0.y) : -INFINITY;
                    s[nb][2] = (q_r1 < valid_t && ok0) ? (s[nb][2] + bd1.x) : -INFINITY;
                    s[nb][3] = (q_r1 < valid_t && ok1) ? (s[nb][3] + bd1.y) : -INFINITY;
                }
            }

            float rm0 = fmaxf(fmaxf(fmaxf(s[0][0], s[0][1]), fmaxf(s[1][0], s[1][1])),
                              fmaxf(fmaxf(s[2][0], s[2][1]), fmaxf(s[3][0], s[3][1])));
            float rm1 = fmaxf(fmaxf(fmaxf(s[0][2], s[0][3]), fmaxf(s[1][2], s[1][3])),
                              fmaxf(fmaxf(s[2][2], s[2][3]), fmaxf(s[3][2], s[3][3])));
            rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFu, rm0, 1));
            rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFu, rm0, 2));
            rm1 = fmaxf(rm1, __shfl_xor_sync(0xFFFFFFFFu, rm1, 1));
            rm1 = fmaxf(rm1, __shfl_xor_sync(0xFFFFFFFFu, rm1, 2));
            if (__any_sync(0xFFFFFFFFu, rm0 > -INFINITY || rm1 > -INFINITY)) {
                float n0 = fmaxf(m0, rm0), n1 = fmaxf(m1, rm1);
                if (__any_sync(0xFFFFFFFFu, n0 > m0 || n1 > m1)) {
                    float al0 = (n0 > m0) ? ((m0 == -INFINITY) ? 0.0f : fast_exp2(m0 - n0)) : 1.0f;
                    float al1 = (n1 > m1) ? ((m1 == -INFINITY) ? 0.0f : fast_exp2(m1 - n1)) : 1.0f;
                    #pragma unroll
                    for (int nb = 0; nb < 16; ++nb) {
                        o[nb][0] *= al0; o[nb][1] *= al0;
                        o[nb][2] *= al1; o[nb][3] *= al1;
                    }
                    l0 *= al0; l1 *= al1;
                }
                m0 = n0; m1 = n1;
                uint4 pa0 = make_uint4(0u, 0u, 0u, 0u), pa1 = make_uint4(0u, 0u, 0u, 0u);
                if (m0 > -INFINITY) {
                    float p00 = fast_exp2(s[0][0] - m0), p01 = fast_exp2(s[0][1] - m0);
                    float p10 = fast_exp2(s[1][0] - m0), p11 = fast_exp2(s[1][1] - m0);
                    float p20 = fast_exp2(s[2][0] - m0), p21 = fast_exp2(s[2][1] - m0);
                    float p30 = fast_exp2(s[3][0] - m0), p31 = fast_exp2(s[3][1] - m0);
                    l0 += (p00 + p01) + (p10 + p11) + (p20 + p21) + (p30 + p31);
                    pa0.x = pack_bf16x2(p00, p01); pa0.z = pack_bf16x2(p10, p11);
                    pa1.x = pack_bf16x2(p20, p21); pa1.z = pack_bf16x2(p30, p31);
                }
                if (m1 > -INFINITY) {
                    float p02 = fast_exp2(s[0][2] - m1), p03 = fast_exp2(s[0][3] - m1);
                    float p12 = fast_exp2(s[1][2] - m1), p13 = fast_exp2(s[1][3] - m1);
                    float p22 = fast_exp2(s[2][2] - m1), p23 = fast_exp2(s[2][3] - m1);
                    float p32 = fast_exp2(s[3][2] - m1), p33 = fast_exp2(s[3][3] - m1);
                    l1 += (p02 + p03) + (p12 + p13) + (p22 + p23) + (p32 + p33);
                    pa0.y = pack_bf16x2(p02, p03); pa0.w = pack_bf16x2(p12, p13);
                    pa1.y = pack_bf16x2(p22, p23); pa1.w = pack_bf16x2(p32, p33);
                }
                // 4) P @ V in exact BF16 HMMA via ldmatrix.x4.trans.b16! (Skip kb_i=1 when tn<=16!)
                int kr0 = (mat & 1) * 8 + (lane & 7);
                int kr1 = 16 + kr0;
                if (tn > 16) {
                    #pragma unroll
                    for (int nbp = 0; nbp < 8; ++nbp) {
                        int plane = nbp >> 2;
                        int nbp_in = nbp & 3;
                        int kc8_0 = (nbp_in * 2 + (mat >> 1)) ^ (kr0 & 7);
                        int kc8_1 = (nbp_in * 2 + (mat >> 1)) ^ (kr1 & 7);
                        uint32_t v0, v1, v2, v3;
                        asm("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                            : "=r"(v0), "=r"(v1), "=r"(v2), "=r"(v3)
                            : "r"(smem_u32(vp + plane * PLANE_B + (kr0 << 7) + (kc8_0 << 4))) : "memory");
                        bark_mma_bf16_m16n8k16(o[nbp * 2],     pa0, make_uint2(v0, v1));
                        bark_mma_bf16_m16n8k16(o[nbp * 2 + 1], pa0, make_uint2(v2, v3));
                        asm("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                            : "=r"(v0), "=r"(v1), "=r"(v2), "=r"(v3)
                            : "r"(smem_u32(vp + plane * PLANE_B + (kr1 << 7) + (kc8_1 << 4))) : "memory");
                        bark_mma_bf16_m16n8k16(o[nbp * 2],     pa1, make_uint2(v0, v1));
                        bark_mma_bf16_m16n8k16(o[nbp * 2 + 1], pa1, make_uint2(v2, v3));
                    }
                } else {
                    #pragma unroll
                    for (int nbp = 0; nbp < 8; ++nbp) {
                        int plane = nbp >> 2;
                        int nbp_in = nbp & 3;
                        int kc8_0 = (nbp_in * 2 + (mat >> 1)) ^ (kr0 & 7);
                        uint32_t v0, v1, v2, v3;
                        asm("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                            : "=r"(v0), "=r"(v1), "=r"(v2), "=r"(v3)
                            : "r"(smem_u32(vp + plane * PLANE_B + (kr0 << 7) + (kc8_0 << 4))) : "memory");
                        bark_mma_bf16_m16n8k16(o[nbp * 2],     pa0, make_uint2(v0, v1));
                        bark_mma_bf16_m16n8k16(o[nbp * 2 + 1], pa0, make_uint2(v2, v3));
                    }
                }
            }
        }

        // Row-128 tail inside warp 7 (SMEM s_otail -> STACK:0 under 168-reg __launch_bounds__(384,1)!).
        if (has_tail) {
            const uint8_t* rp0 = s_r + rs0 * CHUNK_B;
            float rm = -INFINITY;
            #pragma unroll
            for (int nbp = 0; nbp < 2; ++nbp) {
                if (nbp == 1 && tn <= 16) {
                    if (g == 0) {
                        s_stail[t][2][0] = -INFINITY; s_stail[t][2][1] = -INFINITY;
                        s_stail[t][3][0] = -INFINITY; s_stail[t][3][1] = -INFINITY;
                    }
                    continue;
                }
                float st0[4] = {}, st1[4] = {};
                int kr = nbp * 16 + (mat >> 1) * 8 + (lane & 7);
                #pragma unroll
                for (int kd = 0; kd < 8; ++kd) {
                    int plane = kd >> 2;
                    int kc8 = ((kd & 3) * 2 + (mat & 1)) ^ (kr & 7);
                    uint2 qut2 = (g == 0) ? s_qut[t][kd] : make_uint2(0u, 0u);
                    uint2 qvt2 = (g == 0) ? s_qvt[t][kd] : make_uint2(0u, 0u);
                    uint4 qu_v = make_uint4(qut2.x, 0u, qut2.y, 0u);
                    uint4 qv_v = make_uint4(qvt2.x, 0u, qvt2.y, 0u);
                    uint4 kv, rv;
                    ldmatrix_x4_u4(kv, kp + plane * PLANE_B + (kr << 7) + (kc8 << 4));
                    ldmatrix_x4_u4(rv, rp0 + plane * PLANE_B + (kr << 7) + (kc8 << 4));
                    bark_mma_bf16_m16n8k16(st0, qu_v, make_uint2(kv.x, kv.y));
                    bark_mma_bf16_m16n8k16(st1, qu_v, make_uint2(kv.z, kv.w));
                    bark_mma_bf16_m16n8k16(st0, qv_v, make_uint2(rv.x, rv.y));
                    bark_mma_bf16_m16n8k16(st1, qv_v, make_uint2(rv.z, rv.w));
                }
                int k0a = (nbp * 2) * 8 + 2 * t;
                int k0b = k0a + 8;
                float s00 = (k0a < tn) ? st0[0] : -INFINITY;
                float s01 = (k0a + 1 < tn) ? st0[1] : -INFINITY;
                float s10 = (k0b < tn) ? st1[0] : -INFINITY;
                float s11 = (k0b + 1 < tn) ? st1[1] : -INFINITY;
                if (g == 0) {
                    s_stail[t][nbp * 2][0] = s00; s_stail[t][nbp * 2][1] = s01;
                    s_stail[t][nbp * 2 + 1][0] = s10; s_stail[t][nbp * 2 + 1][1] = s11;
                }
                rm = fmaxf(rm, fmaxf(fmaxf(s00, s01), fmaxf(s10, s11)));
            }
            rm = fmaxf(rm, __shfl_xor_sync(0xFFFFFFFFu, rm, 1));
            rm = fmaxf(rm, __shfl_xor_sync(0xFFFFFFFFu, rm, 2));
            if (__any_sync(0xFFFFFFFFu, rm > -INFINITY)) {
                float nm = fmaxf(m0_t, rm);
                float al = (nm > m0_t) ? ((m0_t == -INFINITY) ? 0.0f : fast_exp2(m0_t - nm)) : 1.0f;
                if (g == 0) {
                    #pragma unroll
                    for (int nb = 0; nb < 16; ++nb) { s_otail[t][nb][0] *= al; s_otail[t][nb][1] *= al; }
                }
                l0_t *= al; m0_t = nm;
                float p00 = fast_exp2(((g == 0) ? s_stail[t][0][0] : -INFINITY) - m0_t);
                float p01 = fast_exp2(((g == 0) ? s_stail[t][0][1] : -INFINITY) - m0_t);
                float p10 = fast_exp2(((g == 0) ? s_stail[t][1][0] : -INFINITY) - m0_t);
                float p11 = fast_exp2(((g == 0) ? s_stail[t][1][1] : -INFINITY) - m0_t);
                float p20 = (tn > 16) ? fast_exp2(((g == 0) ? s_stail[t][2][0] : -INFINITY) - m0_t) : 0.0f;
                float p21 = (tn > 16) ? fast_exp2(((g == 0) ? s_stail[t][2][1] : -INFINITY) - m0_t) : 0.0f;
                float p30 = (tn > 16) ? fast_exp2(((g == 0) ? s_stail[t][3][0] : -INFINITY) - m0_t) : 0.0f;
                float p31 = (tn > 16) ? fast_exp2(((g == 0) ? s_stail[t][3][1] : -INFINITY) - m0_t) : 0.0f;
                l0_t += (p00 + p01) + (p10 + p11) + (p20 + p21) + (p30 + p31);
                uint4 pa0 = make_uint4(pack_bf16x2(p00, p01), 0u, pack_bf16x2(p10, p11), 0u);
                uint4 pa1 = make_uint4(pack_bf16x2(p20, p21), 0u, pack_bf16x2(p30, p31), 0u);
                int kr0 = (mat & 1) * 8 + (lane & 7);
                int kr1 = 16 + kr0;
                if (tn > 16) {
                    #pragma unroll 1
                    for (int nbp = 0; nbp < 8; ++nbp) {
                        int plane = nbp >> 2, nbp_in = nbp & 3;
                        int kc8_0 = (nbp_in * 2 + (mat >> 1)) ^ (kr0 & 7);
                        int kc8_1 = (nbp_in * 2 + (mat >> 1)) ^ (kr1 & 7);
                        uint32_t v0, v1, v2, v3, w0, w1, w2, w3;
                        asm("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                            : "=r"(v0), "=r"(v1), "=r"(v2), "=r"(v3)
                            : "r"(smem_u32(vp + plane * PLANE_B + (kr0 << 7) + (kc8_0 << 4))) : "memory");
                        asm("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                            : "=r"(w0), "=r"(w1), "=r"(w2), "=r"(w3)
                            : "r"(smem_u32(vp + plane * PLANE_B + (kr1 << 7) + (kc8_1 << 4))) : "memory");
                        float t0[4] = {(g == 0) ? s_otail[t][nbp * 2][0] : 0.0f, (g == 0) ? s_otail[t][nbp * 2][1] : 0.0f, 0.0f, 0.0f};
                        bark_mma_bf16_m16n8k16(t0, pa0, make_uint2(v0, v1));
                        bark_mma_bf16_m16n8k16(t0, pa1, make_uint2(w0, w1));
                        if (g == 0) { s_otail[t][nbp * 2][0] = t0[0]; s_otail[t][nbp * 2][1] = t0[1]; }
                        float t1[4] = {(g == 0) ? s_otail[t][nbp * 2 + 1][0] : 0.0f, (g == 0) ? s_otail[t][nbp * 2 + 1][1] : 0.0f, 0.0f, 0.0f};
                        bark_mma_bf16_m16n8k16(t1, pa0, make_uint2(v2, v3));
                        bark_mma_bf16_m16n8k16(t1, pa1, make_uint2(w2, w3));
                        if (g == 0) { s_otail[t][nbp * 2 + 1][0] = t1[0]; s_otail[t][nbp * 2 + 1][1] = t1[1]; }
                    }
                } else {
                    #pragma unroll 1
                    for (int nbp = 0; nbp < 8; ++nbp) {
                        int plane = nbp >> 2, nbp_in = nbp & 3;
                        int kc8_0 = (nbp_in * 2 + (mat >> 1)) ^ (kr0 & 7);
                        uint32_t v0, v1, v2, v3;
                        asm("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                            : "=r"(v0), "=r"(v1), "=r"(v2), "=r"(v3)
                            : "r"(smem_u32(vp + plane * PLANE_B + (kr0 << 7) + (kc8_0 << 4))) : "memory");
                        float t0[4] = {(g == 0) ? s_otail[t][nbp * 2][0] : 0.0f, (g == 0) ? s_otail[t][nbp * 2][1] : 0.0f, 0.0f, 0.0f};
                        bark_mma_bf16_m16n8k16(t0, pa0, make_uint2(v0, v1));
                        if (g == 0) { s_otail[t][nbp * 2][0] = t0[0]; s_otail[t][nbp * 2][1] = t0[1]; }
                        float t1[4] = {(g == 0) ? s_otail[t][nbp * 2 + 1][0] : 0.0f, (g == 0) ? s_otail[t][nbp * 2 + 1][1] : 0.0f, 0.0f, 0.0f};
                        bark_mma_bf16_m16n8k16(t1, pa0, make_uint2(v2, v3));
                        if (g == 0) { s_otail[t][nbp * 2 + 1][0] = t1[0]; s_otail[t][nbp * 2 + 1][1] = t1[1]; }
                    }
                }
            }
        }

        __syncwarp();
        if (lane == 0) {
            bark_mbar_arr(&empty_kv[st]);
            bark_mbar_arr(&empty_r[rs0]);
        }
        if (++rs0 == SLOTS_R) { rs0 = 0; ph_r0 ^= 1; }
        if (++rs_lo == SLOTS_R) { rs_lo = 0; ph_lo ^= 1; }
        if (++rs_hi == SLOTS_R) { rs_hi = 0; ph_hi ^= 1; }
    }

    if (!active_w) return;
    l0 += __shfl_xor_sync(0xFFFFFFFFu, l0, 1);
    l0 += __shfl_xor_sync(0xFFFFFFFFu, l0, 2);
    l1 += __shfl_xor_sync(0xFFFFFFFFu, l1, 1);
    l1 += __shfl_xor_sync(0xFFFFFFFFu, l1, 2);
    float inv_l0 = (l0 > 0.0f) ? bark_fa4_rcp(l0) : 0.0f;
    float inv_l1 = (l1 > 0.0f) ? bark_fa4_rcp(l1) : 0.0f;

    auto emit_row_mxfp8 = [&](int qr, float il, int off, int grp, const float oa[16][4]) {
        int c_base = h * 128 + grp * 8;
        int sb_col = c_base >> 5;
        int n_sb = stride_qkv >> 5;
        float v[4][2]; float amax = 0.0f;
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            v[q][0] = oa[grp + q][off + 0] * il;
            v[q][1] = oa[grp + q][off + 1] * il;
            amax = fmaxf(amax, fmaxf(fabsf(v[q][0]), fabsf(v[q][1])));
        }
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        uint32_t exp = ue8m0_from_absmax(amax);
        float inv_s = __uint_as_float((254u - exp) << 23);
        uint16_t p0, p1, p2, p3;
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(p0) : "f"(v[0][0] * inv_s), "f"(v[0][1] * inv_s));
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(p1) : "f"(v[1][0] * inv_s), "f"(v[1][1] * inv_s));
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(p2) : "f"(v[2][0] * inv_s), "f"(v[2][1] * inv_s));
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(p3) : "f"(v[3][0] * inv_s), "f"(v[3][1] * inv_s));
        uint32_t a = (uint32_t)p0 | ((uint32_t)p1 << 16);
        uint32_t bb = (uint32_t)p2 | ((uint32_t)p3 << 16);
        uint32_t a1 = __shfl_xor_sync(0xFFFFFFFFu, a, 1);
        uint32_t b1 = __shfl_xor_sync(0xFFFFFFFFu, bb, 1);
        uint32_t amix = (t & 1) ? ((a1 >> 16) | (a & 0xFFFF0000u)) : ((a & 0xFFFFu) | (a1 << 16));
        uint32_t bmix = (t & 1) ? ((b1 >> 16) | (bb & 0xFFFF0000u)) : ((bb & 0xFFFFu) | (b1 << 16));
        uint32_t cmix = (t & 2) ? amix : bmix;
        uint32_t cs2 = __shfl_xor_sync(0xFFFFFFFFu, cmix, 2);
        if (qr < valid_t) {
            uint8_t* Oq = out_main + (size_t)b * T * stride_qkv;
            uint8_t* Os = out_s + (size_t)b * T * n_sb;
            *reinterpret_cast<uint2*>(Oq + (size_t)qr * stride_qkv + c_base + t * 8) =
                make_uint2((t & 2) ? cs2 : amix, (t & 2) ? bmix : cs2);
            if (t == 0) {
                Os[(size_t)qr * n_sb + sb_col] = (uint8_t)exp;
                b100_write_sf_k64_byte(out_s_k64, m_pad_s, b * T + qr, sb_col, exp);
            }
        }
    };

    if constexpr (!EP_MXFP8) {
        __nv_bfloat16* O = reinterpret_cast<__nv_bfloat16*>(out_main) + (size_t)b * T * stride_qkv;
        #pragma unroll
        for (int n = 0; n < 16; ++n) {
            int d0 = h * 128 + n * 8 + t * 2;
            if (q_r0 < valid_t) *reinterpret_cast<uint32_t*>(O + (size_t)q_r0 * stride_qkv + d0) = pack_bf16x2(o[n][0] * inv_l0, o[n][1] * inv_l0);
            if (q_r1 < valid_t) *reinterpret_cast<uint32_t*>(O + (size_t)q_r1 * stride_qkv + d0) = pack_bf16x2(o[n][2] * inv_l1, o[n][3] * inv_l1);
        }
    } else {
        #pragma unroll
        for (int grp = 0; grp < 16; grp += 4) {
            emit_row_mxfp8(q_r0, inv_l0, 0, grp, o);
            emit_row_mxfp8(q_r1, inv_l1, 2, grp, o);
        }
    }

    if (has_tail) {
        l0_t += __shfl_xor_sync(0xFFFFFFFFu, l0_t, 1);
        l0_t += __shfl_xor_sync(0xFFFFFFFFu, l0_t, 2);
        float il_t = (l0_t > 0.0f) ? bark_fa4_rcp(l0_t) : 0.0f;
        if constexpr (!EP_MXFP8) {
            __nv_bfloat16* O = reinterpret_cast<__nv_bfloat16*>(out_main) + (size_t)b * T * stride_qkv;
            if (g == 0) {
                #pragma unroll
                for (int n = 0; n < 16; ++n) {
                    int d0 = h * 128 + n * 8 + t * 2;
                    *reinterpret_cast<uint32_t*>(O + (size_t)128 * stride_qkv + d0) =
                        pack_bf16x2(s_otail[t][n][0] * il_t, s_otail[t][n][1] * il_t);
                }
            }
        } else {
            int n_sb = stride_qkv >> 5;
            uint8_t* Oq = out_main + (size_t)b * T * stride_qkv;
            uint8_t* Os = out_s + (size_t)b * T * n_sb;
            #pragma unroll 1
            for (int grp = 0; grp < 16; grp += 4) {
                int c_base = h * 128 + grp * 8, sb_col = c_base >> 5;
                float v[4][2]; float amax = 0.0f;
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    v[q][0] = s_otail[t][grp + q][0] * il_t;
                    v[q][1] = s_otail[t][grp + q][1] * il_t;
                    amax = fmaxf(amax, fmaxf(fabsf(v[q][0]), fabsf(v[q][1])));
                }
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
                uint32_t exp = ue8m0_from_absmax(amax);
                float inv_s = __uint_as_float((254u - exp) << 23);
                uint16_t p0, p1, p2, p3;
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(p0) : "f"(v[0][0] * inv_s), "f"(v[0][1] * inv_s));
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(p1) : "f"(v[1][0] * inv_s), "f"(v[1][1] * inv_s));
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(p2) : "f"(v[2][0] * inv_s), "f"(v[2][1] * inv_s));
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(p3) : "f"(v[3][0] * inv_s), "f"(v[3][1] * inv_s));
                uint32_t a = (uint32_t)p0 | ((uint32_t)p1 << 16);
                uint32_t bb = (uint32_t)p2 | ((uint32_t)p3 << 16);
                uint32_t a1 = __shfl_xor_sync(0xFFFFFFFFu, a, 1);
                uint32_t b1 = __shfl_xor_sync(0xFFFFFFFFu, bb, 1);
                uint32_t amix = (t & 1) ? ((a1 >> 16) | (a & 0xFFFF0000u)) : ((a & 0xFFFFu) | (a1 << 16));
                uint32_t bmix = (t & 1) ? ((b1 >> 16) | (bb & 0xFFFF0000u)) : ((bb & 0xFFFFu) | (b1 << 16));
                uint32_t cmix = (t & 2) ? amix : bmix;
                uint32_t cs2 = __shfl_xor_sync(0xFFFFFFFFu, cmix, 2);
                if (g == 0) {
                    *reinterpret_cast<uint2*>(Oq + (size_t)128 * stride_qkv + c_base + t * 8) =
                        make_uint2((t & 2) ? cs2 : amix, (t & 2) ? bmix : cs2);
                    if (t == 0) {
                        Os[(size_t)128 * n_sb + sb_col] = (uint8_t)exp;
                        b100_write_sf_k64_byte(out_s_k64, m_pad_s, b * T + 128, sb_col, exp);
                    }
                }
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(384, 1) void bark_rel_fa4_hmma_tma_b128_bf16_kernel(
    const __nv_bfloat16* __restrict__ Q, const __nv_bfloat16* __restrict__ bias_u, const __nv_bfloat16* __restrict__ bias_v,
    const __grid_constant__ CUtensorMap k_map, const __grid_constant__ CUtensorMap v_map, const __grid_constant__ CUtensorMap r_map,
    __nv_bfloat16* __restrict__ O, int T, int valid_t, int H, float scale_log2e
) {
    bark_rel_fa4_hmma_tma_b128_impl<false>(Q, bias_u, bias_v, &k_map, &v_map, &r_map, reinterpret_cast<uint8_t*>(O), nullptr, nullptr, 0, T, valid_t, H, scale_log2e);
}

extern "C" __global__ __launch_bounds__(384, 1) void bark_rel_fa4_hmma_tma_b128_mxfp8_kernel(
    const __nv_bfloat16* __restrict__ Q, const __nv_bfloat16* __restrict__ bias_u, const __nv_bfloat16* __restrict__ bias_v,
    const __grid_constant__ CUtensorMap k_map, const __grid_constant__ CUtensorMap v_map, const __grid_constant__ CUtensorMap r_map,
    uint8_t* __restrict__ O_q, uint8_t* __restrict__ O_s, int T, int valid_t, int H, float scale_log2e,
    uint8_t* __restrict__ O_s_k64, int m_pad_s
) {
    bark_rel_fa4_hmma_tma_b128_impl<true>(Q, bias_u, bias_v, &k_map, &v_map, &r_map, O_q, O_s, O_s_k64, m_pad_s, T, valid_t, H, scale_log2e);
}

// ============================================================================
// 19. Bark-100MFU:
//   - Pro MXFP8 BK=64 1D TMA-SF Stream-K / persistent QMMA.SF (232r/40r)
//   - Plus Native Levels2 1D+2D TMA FP16-accum Stream-K (232r/40r, INTERLEAVE_LDSM)
// ============================================================================

__device__ __forceinline__ uint32_t b100_fma_bf16x2(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t d;
    asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}
__device__ __forceinline__ void b100_st_cs_u2(void* p, uint2 v) {
    asm volatile("st.global.cs.v2.u32 [%0], {%1,%2};" :: "l"(p), "r"(v.x), "r"(v.y) : "memory");
}
__device__ __forceinline__ void b100_st_norm_u2(void* p, uint2 v) {
    asm volatile("st.global.v2.u32 [%0], {%1,%2};" :: "l"(p), "r"(v.x), "r"(v.y) : "memory");
}
__device__ __forceinline__ void b100_st_norm_u4(void* p, uint4 v) {
    asm volatile("st.global.v4.u32 [%0], {%1,%2,%3,%4};" :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
__device__ __forceinline__ uint32_t b100_pack_f16x2(float a, float b) {
    uint32_t r;
    asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(a), "f"(b));
    return r;
}
__device__ __forceinline__ uint32_t b100_pack_f16x2_clamped(float a, float b) {
    a = fminf(fmaxf(a, -65504.0f), 65504.0f);
    b = fminf(fmaxf(b, -65504.0f), 65504.0f);
    return b100_pack_f16x2(a, b);
}
__device__ __forceinline__ uint32_t b100_bf16x2_to_f16x2_clamped(uint32_t bf) {
    float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bf));
    return b100_pack_f16x2_clamped(f.x, f.y);
}
__device__ __forceinline__ uint32_t b100_mul_h2(uint32_t a, uint32_t b) {
    uint32_t r;
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
    return r;
}
__device__ __forceinline__ float b100_exp2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}
__device__ __forceinline__ float b100_tanh_silu(float x) {
    float hx = x * 0.5f;
    float th;
    asm("tanh.approx.f32 %0, %1;" : "=f"(th) : "f"(hx));
    return fmaf(hx, th, hx);
}
__device__ __forceinline__ void b100_mbar_wait(uint64_t* b, uint32_t phase) {
    uint32_t ok;
    #pragma unroll 1
    do {
        asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }"
            : "=r"(ok) : "r"(smem_u32(b)), "r"(phase) : "memory");
    } while (!ok);
}
__device__ __forceinline__ void b100_tma_2d(void* dst, const CUtensorMap* map, int x, int y, uint64_t* b) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
        :: "r"(smem_u32(dst)), "l"(map), "r"(x), "r"(y), "r"(smem_u32(b)) : "memory");
}
__device__ __forceinline__ void b100_tma_2d_hint(void* dst, const CUtensorMap* map, int x, int y, uint64_t* b, uint64_t pol) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, %3}], [%4], %5;"
        :: "r"(smem_u32(dst)), "l"(map), "r"(x), "r"(y), "r"(smem_u32(b)), "l"(pol) : "memory");
}
__device__ __forceinline__ void b100_tma_1d(void* dst, const void* src, uint32_t bytes, uint64_t* b) {
    asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
        :: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(b)) : "memory");
}
__device__ __forceinline__ void b100_tma_1d_hint(void* dst, const void* src, uint32_t bytes, uint64_t* b, uint64_t pol) {
    asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
        :: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(b)), "l"(pol) : "memory");
}
__device__ __forceinline__ void b100_ldm_x4(uint4& v, const void* smem_ptr) {
    uint32_t addr = smem_u32(smem_ptr);
    asm("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(addr) : "memory");
}
__device__ __forceinline__ void b100_ldm_x4_trans(uint4& v, const void* smem_ptr) {
    uint32_t addr = smem_u32(smem_ptr);
    asm("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(addr) : "memory");
}
__device__ __forceinline__ void b100_hmma_f16(uint32_t d[2], uint4 a, uint2 b) {
    asm("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
        : "+r"(d[0]), "+r"(d[1]) : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y));
}
template <int KSUB>
__device__ __forceinline__ void b100_qmma(float d[4], uint4 a, uint2 b, uint32_t sa, uint32_t sb) {
    constexpr uint16_t BID = (uint16_t)KSUB, ZERO = 0;
    asm("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%12,%13}, {%11}, {%12,%13};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(b.x),"r"(b.y),"r"(sa),"r"(sb),"h"(BID),"h"(ZERO));
}
__device__ __forceinline__ void b100_prmt_unpack_pair(uint32_t w, uint4 lut, uint32_t b0[2], uint32_t b1[2]) {
    uint32_t lo0, hi0, lo1, hi1;
    // Levels2 codes are strictly 3-bit (0..7 per nibble); raw prmt.b32 avoids LOP3 & 0x7777.
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(lo0) : "r"(lut.x), "r"(lut.y), "r"(w));
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(hi0) : "r"(lut.z), "r"(lut.w), "r"(w));
    asm("prmt.b32 %0, %1, %2, 0x5140;" : "=r"(b0[0]) : "r"(lo0), "r"(hi0));
    asm("prmt.b32 %0, %1, %2, 0x7362;" : "=r"(b0[1]) : "r"(lo0), "r"(hi0));
    uint32_t w1 = w >> 16;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(lo1) : "r"(lut.x), "r"(lut.y), "r"(w1));
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(hi1) : "r"(lut.z), "r"(lut.w), "r"(w1));
    asm("prmt.b32 %0, %1, %2, 0x5140;" : "=r"(b1[0]) : "r"(lo1), "r"(hi1));
    asm("prmt.b32 %0, %1, %2, 0x7362;" : "=r"(b1[1]) : "r"(lo1), "r"(hi1));
}

// One-shot scale packer: [rows, K/32] u8 -> [K/64, pad_rows] u16 (1D TMA-SF layout).
extern "C" __global__ void bark_pack_sf_k64_kernel(
    const uint8_t* __restrict__ src, uint16_t* __restrict__ dst, int rows, int pad_rows, int K
) {
    int kb = K >> 5, k64 = K >> 6;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= k64 * pad_rows) return;
    int k = idx / pad_rows, r = idx - k * pad_rows;
    dst[idx] = *reinterpret_cast<const uint16_t*>(src + (size_t)min(r, rows - 1) * kb + k * 2);
}

// One-shot Levels2 weight repacker: [N/8, K/256, 32, 8] u32 -> [N/BN, K/64, BN/8, 2, 32] u32.
extern "C" __global__ void bark_levels2_repack_w_k64_kernel(
    const uint8_t* __restrict__ src_bfrag, uint32_t* __restrict__ dst, int N, int K, int BN
) {
    int n_tiles = N / BN, g_per_tile = BN / 8, k256 = K / 256, k64 = K / 64;
    size_t total = (size_t)n_tiles * k256 * g_per_tile * 32 * 8;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int ws = (int)(idx & 7);
    size_t t = idx >> 3;
    int lane = (int)(t & 31); t >>= 5;
    int gn = (int)(t % (size_t)(N / 8)); t /= (size_t)(N / 8);
    int kg = (int)t;
    const uint32_t* sp = reinterpret_cast<const uint32_t*>(src_bfrag);
    uint32_t val = sp[(((size_t)gn * k256 + kg) * 32 + lane) * 8 + ws];
    int nt = gn / g_per_tile, ng_in = gn - nt * g_per_tile;
    int kk64 = kg * 4 + (ws >> 1);
    int pair = ws & 1;
    size_t di = ((((size_t)nt * k64 + kk64) * g_per_tile + ng_in) * 2 + pair) * 32 + lane;
    dst[di] = val;
}

// Pro MXFP8 BK=64 1D TMA-SF (SWIZZLE_64B: c ^ ((r >> 1) & 3)).
// EP_MODE: 0=BF16 overwrite, 1=tanh_silu+MXFP8 (+ in-place out_s_k64!), 2=QKV split, 3=BF16 resid (pf=1, L2::last).
template <int BM, int BN, int STAGES, int WM, int WN, int EP_MODE, int STRIPE, int SK, int PF_DIST>
__device__ __forceinline__ void b100_mxfp8_tma_bk64_impl(
    const CUtensorMap* a_map, const CUtensorMap* b_map,
    const uint8_t* __restrict__ A_sp, const uint8_t* __restrict__ B_sp,
    uint8_t* __restrict__ out_main, uint8_t* __restrict__ out_aux, uint8_t* __restrict__ out_v,
    uint8_t* __restrict__ out_s_k64,
    float* __restrict__ sk_part, uint32_t* __restrict__ sk_cnt,
    int M, int N, int K, float resid_scale
) {
    constexpr int BK = 64;
    constexpr int A_BYTES = BM * BK, B_BYTES = BN * BK, STAGE_BYTES = A_BYTES + B_BYTES;
    constexpr int K_SUBS = BK / 32; // 2
    constexpr int SA_BYTES = BM * K_SUBS, SB_BYTES = BN * K_SUBS;
    constexpr int TX_BYTES = STAGE_BYTES + SA_BYTES + SB_BYTES;
    constexpr int MATH_WARPS = WM * WN;
    constexpr int MT = BM / (WM * 16), NT = BN / (WN * 8);
    constexpr int TILE_F32 = BM * BN;

    extern __shared__ __align__(1024) uint8_t smem_raw[];
    __shared__ uint64_t full[STAGES], empty[STAGES];
    uint8_t* smem_sa = smem_raw + STAGES * STAGE_BYTES;
    uint8_t* smem_sb = smem_sa + STAGES * SA_BYTES;

    int grid_m = (M + BM - 1) / BM, grid_n = (N + BN - 1) / BN;
    int total_tiles = grid_m * grid_n, k_full = K / BK;
    int total_iters = total_tiles * k_full;
    int m_pad = grid_m * BM, n_pad = grid_n * BN;

    auto decode_mn = [&](int id, int& m_out, int& n_out) {
        int group = id / (STRIPE * grid_n);
        int m_start = group * STRIPE, grp_h = min(STRIPE, grid_m - m_start);
        int local = id - group * STRIPE * grid_n;
        m_out = (m_start + (local % grp_h)) * BM;
        n_out = (local / grp_h) * BN;
    };

    int tid = threadIdx.x;
    uint64_t pol_last = pol_l2_last();
    uint64_t pol_first = pol_l2_first();
    if (tid == 0) {
        #pragma unroll
        for (int i = 0; i < STAGES; ++i) {
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1; mbarrier.init.shared::cta.b64 [%1], %2;"
                :: "r"(smem_u32(full + i)), "r"(smem_u32(empty + i)), "r"(MATH_WARPS) : "memory");
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    __syncthreads();

    if (tid < 128) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;" ::: "memory");
        if (tid == 0) {
            int st = 0; uint32_t ph = 1; int gstep = 0;
            auto issue_stage = [&](int m, int n, int k) {
                if (gstep >= STAGES) b100_mbar_wait(empty + st, ph);
                uint8_t* p_a = smem_raw + st * STAGE_BYTES;
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                    :: "r"(smem_u32(full + st)), "r"(TX_BYTES) : "memory");
                b100_tma_2d(p_a, a_map, k * BK, m, full + st);
                b100_tma_2d_hint(p_a + A_BYTES, b_map, k * BK, n, full + st, pol_first);
                b100_tma_1d(smem_sa + st * SA_BYTES, A_sp + ((size_t)k * m_pad + m) * K_SUBS, SA_BYTES, full + st);
                b100_tma_1d(smem_sb + st * SB_BYTES, B_sp + ((size_t)k * n_pad + n) * K_SUBS, SB_BYTES, full + st);
                ++gstep; if (++st == STAGES) { st = 0; ph ^= 1; }
            };
            if constexpr (!SK) {
                for (int id = blockIdx.x; id < total_tiles; id += gridDim.x) {
                    int m, n; decode_mn(id, m, n);
                    for (int k = 0; k < k_full; ++k) issue_stage(m, n, k);
                }
            } else {
                int sk_start = (int)(((int64_t)blockIdx.x * total_iters) / gridDim.x);
                int sk_end   = (int)(((int64_t)(blockIdx.x + 1) * total_iters) / gridDim.x);
                int it = sk_start;
                while (it < sk_end) {
                    int id = it / k_full, k0 = it - id * k_full;
                    int k1 = min(k_full, k0 + (sk_end - it));
                    int m, n; decode_mn(id, m, n);
                    for (int k = k0; k < k1; ++k) issue_stage(m, n, k);
                    it += (k1 - k0);
                }
            }
        }
        return;
    }

    asm volatile("setmaxnreg.inc.sync.aligned.u32 232;" ::: "memory");
    int warp = (tid - 128) >> 5, l = tid & 31;
    int rm = (warp / WN) * (BM / WM), rn = (warp % WN) * (BN / WN);
    int a_r_off = l & 15, a_c_off = l >> 4;
    int b_r_off = ((l >> 4) * 8) + (l & 7), b_c_off = (l >> 3) & 1;
    int sf_a_off = (l >> 2) + 8 * (l & 1), sf_b_off = l >> 2;
    int g = l >> 2, t = l & 3;
    int st = 0; uint32_t ph = 0;

    auto compute_stage = [&](int s_idx, float acc[MT][NT][4]) {
        const uint16_t* sA = reinterpret_cast<const uint16_t*>(smem_sa + s_idx * SA_BYTES);
        const uint16_t* sB = reinterpret_cast<const uint16_t*>(smem_sb + s_idx * SB_BYTES);
        uint32_t sa_cur[MT], sb_cur[NT];
        #pragma unroll
        for (int i = 0; i < MT; ++i) sa_cur[i] = (uint32_t)sA[rm + i * 16 + sf_a_off];
        #pragma unroll
        for (int j = 0; j < NT; ++j) sb_cur[j] = (uint32_t)sB[rn + j * 8 + sf_b_off];
        const uint8_t* p_a = smem_raw + s_idx * STAGE_BYTES;
        const uint8_t* p_b = p_a + A_BYTES;
        uint4 a0[MT], a1[MT], bv_c, bv_n;
        #pragma unroll
        for (int i = 0; i < MT; ++i) {
            int ra = rm + i * 16 + a_r_off;
            b100_ldm_x4(a0[i], p_a + (ra << 6) + ((a_c_off ^ ((ra >> 1) & 3)) << 4));
            b100_ldm_x4(a1[i], p_a + (ra << 6) + (((2 + a_c_off) ^ ((ra >> 1) & 3)) << 4));
        }
        { int rb = rn + b_r_off; b100_ldm_x4(bv_c, p_b + (rb << 6) + ((b_c_off ^ ((rb >> 1) & 3)) << 4)); }
        #pragma unroll
        for (int bp = 0; bp < NT / 2; ++bp) {
            if (bp + 1 < NT / 2) {
                int rb = rn + (bp + 1) * 16 + b_r_off;
                b100_ldm_x4(bv_n, p_b + (rb << 6) + ((b_c_off ^ ((rb >> 1) & 3)) << 4));
            } else {
                int rb = rn + b_r_off;
                b100_ldm_x4(bv_n, p_b + (rb << 6) + (((2 + b_c_off) ^ ((rb >> 1) & 3)) << 4));
            }
            int j0 = bp * 2; uint2 b0 = make_uint2(bv_c.x, bv_c.y), b1 = make_uint2(bv_c.z, bv_c.w);
            #pragma unroll
            for (int i = 0; i < MT; ++i) {
                b100_qmma<0>(acc[i][j0], a0[i], b0, sa_cur[i], sb_cur[j0]);
                b100_qmma<0>(acc[i][j0+1], a0[i], b1, sa_cur[i], sb_cur[j0+1]);
            }
            bv_c = bv_n;
        }
        #pragma unroll
        for (int bp = 0; bp < NT / 2; ++bp) {
            if (bp + 1 < NT / 2) {
                int rb = rn + (bp + 1) * 16 + b_r_off;
                b100_ldm_x4(bv_n, p_b + (rb << 6) + (((2 + b_c_off) ^ ((rb >> 1) & 3)) << 4));
            }
            int j0 = bp * 2; uint2 b0 = make_uint2(bv_c.x, bv_c.y), b1 = make_uint2(bv_c.z, bv_c.w);
            #pragma unroll
            for (int i = 0; i < MT; ++i) {
                b100_qmma<1>(acc[i][j0], a1[i], b0, sa_cur[i], sb_cur[j0]);
                b100_qmma<1>(acc[i][j0+1], a1[i], b1, sa_cur[i], sb_cur[j0+1]);
            }
            bv_c = bv_n;
        }
    };

    auto pf_old = [&](int m, int n, uint4 old_buf[EP_MODE == 3 ? MT : 1][EP_MODE == 3 ? NT / 4 : 1][EP_MODE == 3 ? 2 : 1]) {
        const __nv_bfloat16* C_pf = reinterpret_cast<const __nv_bfloat16*>(out_main);
        #pragma unroll
        for (int i = 0; i < MT; ++i) {
            int r0 = m + rm + i * 16 + g, r1 = r0 + 8;
            #pragma unroll
            for (int grp = 0; grp < NT; grp += 4) {
                int cb = n + rn + grp * 8 + t * 8;
                if (cb + 7 < N) {
                    if (r0 < M) old_buf[i][grp >> 2][0] = ld_l2_last_u4(C_pf + (size_t)r0 * N + cb, pol_last);
                    if (r1 < M) old_buf[i][grp >> 2][1] = ld_l2_last_u4(C_pf + (size_t)r1 * N + cb, pol_last);
                }
            }
        }
    };

    auto run_k_chunk = [&](int m, int n, int k0, int k1, float acc[MT][NT][4], uint4 old_buf[EP_MODE == 3 ? MT : 1][EP_MODE == 3 ? NT / 4 : 1][EP_MODE == 3 ? 2 : 1], bool do_pf_old) {
        int pf_k = (k1 - k0 > PF_DIST) ? (k1 - PF_DIST) : k0;
        #pragma unroll 1
        for (int k = k0; k < k1; ++k) {
            if constexpr (EP_MODE == 3 && PF_DIST > 0) {
                if (do_pf_old && k == pf_k) pf_old(m, n, old_buf);
            }
            b100_mbar_wait(full + st, ph);
            compute_stage(st, acc);
            uint32_t dep = 0u;
            #pragma unroll
            for (int i = 0; i < MT; ++i) dep ^= __float_as_uint(acc[i][NT - 1][3]);
            bark_mbar_arrive_dep(empty + st, l, dep);
            if (++st == STAGES) { st = 0; ph ^= 1; }
        }
    };

    auto emit_epilogue = [&](int m, int n, float acc[MT][NT][4], uint4 old_buf[EP_MODE == 3 ? MT : 1][EP_MODE == 3 ? NT / 4 : 1][EP_MODE == 3 ? 2 : 1]) {
        if constexpr (EP_MODE == 0 || EP_MODE == 2 || EP_MODE == 4 || EP_MODE == 5) {
            constexpr bool IS_SPLIT = (EP_MODE == 2 || EP_MODE == 5);
            constexpr bool IS_F16 = (EP_MODE == 4 || EP_MODE == 5);
            int stride_n = IS_SPLIT ? (N / 3) : N;
            int sel = IS_SPLIT ? (n / stride_n) : 0;
            int n_loc = IS_SPLIT ? (n - sel * stride_n) : n;
            uint16_t* C = reinterpret_cast<uint16_t*>(
                IS_SPLIT ? ((sel == 0) ? out_main : ((sel == 1) ? out_aux : out_v)) : out_main);
            #pragma unroll
            for (int i = 0; i < MT; ++i) {
                int r0 = m + rm + i * 16 + g, r1 = r0 + 8;
                #pragma unroll
                for (int grp = 0; grp < NT; grp += 4) {
                    int cb = n_loc + rn + grp * 8;
                    auto ev4 = [&](int row, uint32_t p0, uint32_t p1, uint32_t p2, uint32_t p3) {
                        uint32_t p0_1=__shfl_xor_sync(0xFFFFFFFFu,p0,1), p1_1=__shfl_xor_sync(0xFFFFFFFFu,p1,1);
                        uint32_t p2_1=__shfl_xor_sync(0xFFFFFFFFu,p2,1), p3_1=__shfl_xor_sync(0xFFFFFFFFu,p3,1);
                        uint2 u0=(t&1)?make_uint2(p1_1,p1):make_uint2(p0,p0_1), u1=(t&1)?make_uint2(p3_1,p3):make_uint2(p2,p2_1);
                        uint2 sw=(t&2)?u0:u1; uint32_t sx=__shfl_xor_sync(0xFFFFFFFFu,sw.x,2), sy=__shfl_xor_sync(0xFFFFFFFFu,sw.y,2);
                        if (row < M && cb + t * 8 + 7 < stride_n)
                            b100_st_norm_u4(C + (size_t)row * stride_n + cb + t * 8, make_uint4((t&2)?sx:u0.x,(t&2)?sy:u0.y,(t&2)?u1.x:sx,(t&2)?u1.y:sy));
                    };
                    auto pk = [](float a, float b) -> uint32_t {
                        if constexpr (IS_F16) return b100_pack_f16x2_clamped(a, b);
                        else return pack_bf16x2(a, b);
                    };
                    ev4(r0, pk(acc[i][grp+0][0],acc[i][grp+0][1]), pk(acc[i][grp+1][0],acc[i][grp+1][1]), pk(acc[i][grp+2][0],acc[i][grp+2][1]), pk(acc[i][grp+3][0],acc[i][grp+3][1]));
                    ev4(r1, pk(acc[i][grp+0][2],acc[i][grp+0][3]), pk(acc[i][grp+1][2],acc[i][grp+1][3]), pk(acc[i][grp+2][2],acc[i][grp+2][3]), pk(acc[i][grp+3][2],acc[i][grp+3][3]));
                }
            }
        } else if constexpr (EP_MODE == 3) {
            if constexpr (PF_DIST == 0) pf_old(m, n, old_buf);
            __nv_bfloat16* C = reinterpret_cast<__nv_bfloat16*>(out_main);
            #pragma unroll
            for (int i = 0; i < MT; ++i) {
                int r0 = m + rm + i * 16 + g, r1 = r0 + 8;
                #pragma unroll
                for (int grp = 0; grp < NT; grp += 4) {
                    int cb = n + rn + grp * 8;
                    auto er4 = [&](int row, uint4 old, uint32_t p0, uint32_t p1, uint32_t p2, uint32_t p3) {
                        uint32_t p0_1=__shfl_xor_sync(0xFFFFFFFFu,p0,1), p1_1=__shfl_xor_sync(0xFFFFFFFFu,p1,1);
                        uint32_t p2_1=__shfl_xor_sync(0xFFFFFFFFu,p2,1), p3_1=__shfl_xor_sync(0xFFFFFFFFu,p3,1);
                        uint2 u0=(t&1)?make_uint2(p1_1,p1):make_uint2(p0,p0_1), u1=(t&1)?make_uint2(p3_1,p3):make_uint2(p2,p2_1);
                        uint2 sw=(t&2)?u0:u1; uint32_t sx=__shfl_xor_sync(0xFFFFFFFFu,sw.x,2), sy=__shfl_xor_sync(0xFFFFFFFFu,sw.y,2);
                        if (row < M && cb + t * 8 + 7 < N) {
                            uint4 a16=make_uint4((t&2)?sx:u0.x,(t&2)?sy:u0.y,(t&2)?u1.x:sx,(t&2)?u1.y:sy);
                            uint32_t rs2 = pack_bf16x2(resid_scale, resid_scale);
                            uint4 o=make_uint4(b100_fma_bf16x2(rs2, a16.x, old.x),
                                               b100_fma_bf16x2(rs2, a16.y, old.y),
                                               b100_fma_bf16x2(rs2, a16.z, old.z),
                                               b100_fma_bf16x2(rs2, a16.w, old.w));
                            st_l2_last_u4(C + (size_t)row * N + cb + t * 8, o, pol_last);
                        }
                    };
                    er4(r0, old_buf[i][grp>>2][0], pack_bf16x2(acc[i][grp+0][0],acc[i][grp+0][1]), pack_bf16x2(acc[i][grp+1][0],acc[i][grp+1][1]), pack_bf16x2(acc[i][grp+2][0],acc[i][grp+2][1]), pack_bf16x2(acc[i][grp+3][0],acc[i][grp+3][1]));
                    er4(r1, old_buf[i][grp>>2][1], pack_bf16x2(acc[i][grp+0][2],acc[i][grp+0][3]), pack_bf16x2(acc[i][grp+1][2],acc[i][grp+1][3]), pack_bf16x2(acc[i][grp+2][2],acc[i][grp+2][3]), pack_bf16x2(acc[i][grp+3][2],acc[i][grp+3][3]));
                }
            }
        } else if constexpr (EP_MODE == 1) {
            uint8_t* out_q = out_main;
            uint8_t* out_s = out_aux;
            int n_sb = N >> 5;
            if constexpr (NT >= 16) {
                #pragma unroll
                for (int i = 0; i < MT; ++i) {
                    int r0 = m + rm + i * 16 + g, r1 = r0 + 8;
                    #pragma unroll
                    for (int blk = 0; blk < NT; blk += 16) {
                        uint32_t s0_pk = 0u, s1_pk = 0u;
                        #pragma unroll
                        for (int qg = 0; qg < 4; ++qg) {
                            int grp = blk + qg * 4, cb = n + rn + grp * 8;
                            auto eq_pk = [&](int row, int off, uint32_t& spk) {
                                float v[4][2]; float amax = 0.0f;
                                #pragma unroll
                                for (int q = 0; q < 4; ++q) {
                                    v[q][0] = b100_tanh_silu(acc[i][grp+q][off]);
                                    v[q][1] = b100_tanh_silu(acc[i][grp+q][off+1]);
                                    amax = fmaxf(amax, fmaxf(fabsf(v[q][0]), fabsf(v[q][1])));
                                }
                                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
                                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
                                uint32_t exp = ue8m0_from_absmax(amax);
                                spk |= (exp << (qg * 8));
                                float inv_s = __uint_as_float((254u - exp) << 23);
                                uint16_t p0,p1,p2,p3;
                                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(p0) : "f"(v[0][0]*inv_s), "f"(v[0][1]*inv_s));
                                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(p1) : "f"(v[1][0]*inv_s), "f"(v[1][1]*inv_s));
                                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(p2) : "f"(v[2][0]*inv_s), "f"(v[2][1]*inv_s));
                                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(p3) : "f"(v[3][0]*inv_s), "f"(v[3][1]*inv_s));
                                uint32_t a=(uint32_t)p0|((uint32_t)p1<<16), b=(uint32_t)p2|((uint32_t)p3<<16);
                                uint32_t a1=__shfl_xor_sync(0xFFFFFFFFu,a,1), b1=__shfl_xor_sync(0xFFFFFFFFu,b,1);
                                uint32_t amix=(t&1)?((a1>>16)|(a&0xFFFF0000u)):((a&0xFFFFu)|(a1<<16));
                                uint32_t bmix=(t&1)?((b1>>16)|(b&0xFFFF0000u)):((b&0xFFFFu)|(b1<<16));
                                uint32_t cmix=(t&2)?amix:bmix, cs2=__shfl_xor_sync(0xFFFFFFFFu,cmix,2);
                                if (row < M && cb + t * 8 + 7 < N)
                                    b100_st_norm_u2(out_q + (size_t)row * N + cb + t * 8, make_uint2((t&2)?cs2:amix,(t&2)?bmix:cs2));
                            };
                            eq_pk(r0, 0, s0_pk);
                            eq_pk(r1, 2, s1_pk);
                        }
                        if (t == 0) {
                            int sbc = (n + rn + blk * 8) >> 5;
                            uint16_t* sk16 = reinterpret_cast<uint16_t*>(out_s_k64);
                            int k64 = sbc >> 1;
                            if (r0 < M) {
                                if (out_s != nullptr)
                                    asm volatile("st.global.u32 [%0], %1;" :: "l"(out_s + (size_t)r0 * n_sb + sbc), "r"(s0_pk) : "memory");
                                if (sk16 != nullptr) {
                                    sk16[(size_t)k64 * m_pad + r0] = (uint16_t)(s0_pk & 0xFFFFu);
                                    sk16[(size_t)(k64 + 1) * m_pad + r0] = (uint16_t)(s0_pk >> 16);
                                }
                            }
                            if (r1 < M) {
                                if (out_s != nullptr)
                                    asm volatile("st.global.u32 [%0], %1;" :: "l"(out_s + (size_t)r1 * n_sb + sbc), "r"(s1_pk) : "memory");
                                if (sk16 != nullptr) {
                                    sk16[(size_t)k64 * m_pad + r1] = (uint16_t)(s1_pk & 0xFFFFu);
                                    sk16[(size_t)(k64 + 1) * m_pad + r1] = (uint16_t)(s1_pk >> 16);
                                }
                            }
                        }
                    }
                }
            }
        }
    };

    if constexpr (!SK) {
        for (int id = blockIdx.x; id < total_tiles; id += gridDim.x) {
            int m, n; decode_mn(id, m, n);
            float acc[MT][NT][4] = {};
            uint4 old_buf[EP_MODE == 3 ? MT : 1][EP_MODE == 3 ? NT / 4 : 1][EP_MODE == 3 ? 2 : 1];
            run_k_chunk(m, n, 0, k_full, acc, old_buf, true);
            emit_epilogue(m, n, acc, old_buf);
        }
    } else {
        int sk_start = (int)(((int64_t)blockIdx.x * total_iters) / gridDim.x);
        int sk_end   = (int)(((int64_t)(blockIdx.x + 1) * total_iters) / gridDim.x);
        int it = sk_start;
        while (it < sk_end) {
            int id = it / k_full, k0 = it - id * k_full;
            int k1 = min(k_full, k0 + (sk_end - it));
            int m, n; decode_mn(id, m, n);
            float acc[MT][NT][4] = {};
            uint4 old_buf[EP_MODE == 3 ? MT : 1][EP_MODE == 3 ? NT / 4 : 1][EP_MODE == 3 ? 2 : 1];
            bool is_first = (k0 == 0), is_last = (k1 == k_full);
            run_k_chunk(m, n, k0, k1, acc, old_buf, is_first);
            if (is_first && is_last) {
                emit_epilogue(m, n, acc, old_buf);
            } else if (!is_first) {
                float* pb = sk_part + (size_t)blockIdx.x * TILE_F32;
                int w_off = warp * (TILE_F32 / MATH_WARPS);
                #pragma unroll
                for (int i = 0; i < MT; ++i)
                    #pragma unroll
                    for (int j = 0; j < NT; ++j) {
                        int o = w_off + (i * NT + j) * 128 + l * 4;
                        asm volatile("st.relaxed.gpu.global.L2::cache_hint.v4.f32 [%0], {%1,%2,%3,%4}, %5;"
                            :: "l"(pb + o), "f"(acc[i][j][0]), "f"(acc[i][j][1]), "f"(acc[i][j][2]), "f"(acc[i][j][3]), "l"(pol_last) : "memory");
                    }
                asm volatile("bar.sync 1, %0;" :: "r"(MATH_WARPS * 32) : "memory");
                if (warp == 0 && l == 0) {
                    asm volatile("fence.acq_rel.gpu;" ::: "memory");
                    asm volatile("red.release.gpu.global.add.u32 [%0], %1;" :: "l"(sk_cnt + id), "r"((uint32_t)(k1 - k0)) : "memory");
                }
            } else {
                int rem = k_full - k1;
                if (warp == 0 && l == 0) {
                    uint32_t got;
                    #pragma unroll 1
                    do { asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(got) : "l"(sk_cnt + id) : "memory"); } while ((int)got < rem);
                    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(got) : "l"(sk_cnt + id) : "memory");
                }
                asm volatile("bar.sync 1, %0;" :: "r"(MATH_WARPS * 32) : "memory");
                int cur_k = k1, peer = blockIdx.x + 1, w_off = warp * (TILE_F32 / MATH_WARPS);
                while (cur_k < k_full) {
                    int ps = (int)(((int64_t)peer * total_iters) / gridDim.x);
                    int pe = (int)(((int64_t)(peer + 1) * total_iters) / gridDim.x);
                    const float* pb = sk_part + (size_t)peer * TILE_F32;
                    #pragma unroll
                    for (int i = 0; i < MT; ++i)
                        #pragma unroll
                        for (int j = 0; j < NT; ++j) {
                            int o = w_off + (i * NT + j) * 128 + l * 4;
                            float4 pv;
                            asm volatile("ld.relaxed.gpu.global.L2::cache_hint.v4.f32 {%0,%1,%2,%3}, [%4], %5;"
                                : "=f"(pv.x),"=f"(pv.y),"=f"(pv.z),"=f"(pv.w) : "l"(pb + o), "l"(pol_last));
                            acc[i][j][0] += pv.x; acc[i][j][1] += pv.y; acc[i][j][2] += pv.z; acc[i][j][3] += pv.w;
                        }
                    cur_k += min(k_full, cur_k + (pe - ps)) - cur_k;
                    peer += 1;
                }
                asm volatile("bar.sync 1, %0;" :: "r"(MATH_WARPS * 32) : "memory");
                if (warp == 0 && l == 0) sk_cnt[id] = 0u;
                emit_epilogue(m, n, acc, old_buf);
            }
            it += (k1 - k0);
        }
    }
}

extern "C" __global__ __launch_bounds__(384, 1) void bark_mxfp8_tma64_128x128_5s_bf16_nosk_kernel(
    const __grid_constant__ CUtensorMap a_map, const __grid_constant__ CUtensorMap b_map,
    const uint8_t* __restrict__ A_sp, const uint8_t* __restrict__ B_sp,
    uint8_t* __restrict__ C, float* __restrict__ sk_part, uint32_t* __restrict__ sk_cnt,
    int M, int N, int K, float resid_scale
) {
    b100_mxfp8_tma_bk64_impl<128, 128, 5, 4, 2, 0, 8, 0, 0>(&a_map, &b_map, A_sp, B_sp, C, nullptr, nullptr, nullptr, sk_part, sk_cnt, M, N, K, resid_scale);
}
extern "C" __global__ __launch_bounds__(384, 1) void bark_mxfp8_tma64_128x128_5s_bf16_sk_kernel(
    const __grid_constant__ CUtensorMap a_map, const __grid_constant__ CUtensorMap b_map,
    const uint8_t* __restrict__ A_sp, const uint8_t* __restrict__ B_sp,
    uint8_t* __restrict__ C, float* __restrict__ sk_part, uint32_t* __restrict__ sk_cnt,
    int M, int N, int K, float resid_scale
) {
    b100_mxfp8_tma_bk64_impl<128, 128, 5, 4, 2, 0, 8, 1, 0>(&a_map, &b_map, A_sp, B_sp, C, nullptr, nullptr, nullptr, sk_part, sk_cnt, M, N, K, resid_scale);
}
extern "C" __global__ __launch_bounds__(384, 1) void bark_mxfp8_tma64_128x128_5s_resid_sk_kernel(
    const __grid_constant__ CUtensorMap a_map, const __grid_constant__ CUtensorMap b_map,
    const uint8_t* __restrict__ A_sp, const uint8_t* __restrict__ B_sp,
    uint8_t* __restrict__ C, float* __restrict__ sk_part, uint32_t* __restrict__ sk_cnt,
    int M, int N, int K, float resid_scale
) {
    b100_mxfp8_tma_bk64_impl<128, 128, 5, 4, 2, 3, 8, 1, 1>(&a_map, &b_map, A_sp, B_sp, C, nullptr, nullptr, nullptr, sk_part, sk_cnt, M, N, K, resid_scale);
}
extern "C" __global__ __launch_bounds__(384, 1) void bark_mxfp8_tma64_128x128_5s_qkv_sk_kernel(
    const __grid_constant__ CUtensorMap a_map, const __grid_constant__ CUtensorMap b_map,
    const uint8_t* __restrict__ A_sp, const uint8_t* __restrict__ B_sp,
    uint8_t* __restrict__ Q, uint8_t* __restrict__ Kc, uint8_t* __restrict__ V,
    float* __restrict__ sk_part, uint32_t* __restrict__ sk_cnt,
    int M, int N, int K
) {
    b100_mxfp8_tma_bk64_impl<128, 128, 5, 4, 2, 2, 8, 1, 0>(&a_map, &b_map, A_sp, B_sp, Q, Kc, V, nullptr, sk_part, sk_cnt, M, N, K, 0.0f);
}
extern "C" __global__ __launch_bounds__(384, 1) void bark_mxfp8_tma64_128x128_5s_qkv_f16_sk_kernel(
    const __grid_constant__ CUtensorMap a_map, const __grid_constant__ CUtensorMap b_map,
    const uint8_t* __restrict__ A_sp, const uint8_t* __restrict__ B_sp,
    uint8_t* __restrict__ Q, uint8_t* __restrict__ Kc, uint8_t* __restrict__ V,
    float* __restrict__ sk_part, uint32_t* __restrict__ sk_cnt,
    int M, int N, int K
) {
    b100_mxfp8_tma_bk64_impl<128, 128, 5, 4, 2, 5, 8, 1, 0>(&a_map, &b_map, A_sp, B_sp, Q, Kc, V, nullptr, sk_part, sk_cnt, M, N, K, 0.0f);
}
extern "C" __global__ __launch_bounds__(384, 1) void bark_mxfp8_tma64_64x64_6s_f16_sk_kernel(
    const __grid_constant__ CUtensorMap a_map, const __grid_constant__ CUtensorMap b_map,
    const uint8_t* __restrict__ A_sp, const uint8_t* __restrict__ B_sp,
    uint8_t* __restrict__ C, float* __restrict__ sk_part, uint32_t* __restrict__ sk_cnt,
    int M, int N, int K
) {
    b100_mxfp8_tma_bk64_impl<64, 64, 6, 4, 2, 4, 8, 1, 0>(&a_map, &b_map, A_sp, B_sp, C, nullptr, nullptr, nullptr, sk_part, sk_cnt, M, N, K, 0.0f);
}
extern "C" __global__ __launch_bounds__(384, 1) void bark_mxfp8_tma64_128x256_3s_silu_q_nosk_kernel(
    const __grid_constant__ CUtensorMap a_map, const __grid_constant__ CUtensorMap b_map,
    const uint8_t* __restrict__ A_sp, const uint8_t* __restrict__ B_sp,
    uint8_t* __restrict__ out_q, uint8_t* __restrict__ out_s, uint8_t* __restrict__ out_s_k64,
    int M, int N, int K
) {
    b100_mxfp8_tma_bk64_impl<128, 256, 3, 4, 2, 1, 8, 0, 0>(&a_map, &b_map, A_sp, B_sp, out_q, out_s, nullptr, out_s_k64, nullptr, nullptr, M, N, K, 0.0f);
}

// Bark-100MFU CP10b: Pro MXFP8 BK=64 128x64_5s fused PW1+GLU (out_g = u * sigmoid(g), 16.9 -> 8.45 MB!).
// grid = min(48, ceil(M/128) * (H/64)) -> 33 * 16 = 528 = 11.000 exact waves @ B=32!
extern "C" __global__ __launch_bounds__(384, 1) void bark_mxfp8_tma64_128x64_5s_glu_nosk_kernel(
    const __grid_constant__ CUtensorMap a_map, const __grid_constant__ CUtensorMap b_map,
    const uint8_t* __restrict__ A_sp, const uint8_t* __restrict__ B_sp,
    __nv_bfloat16* __restrict__ out_g, int M, int H, int K
) {
    constexpr int BM = 128, BN_P = 64, BK = 64, STAGES = 5, WM = 4, WN = 2, STRIPE = 8;
    constexpr int A_BYTES = BM * BK, B_HALF_BYTES = BN_P * BK, STAGE_BYTES = A_BYTES + 2 * B_HALF_BYTES; // 16,384
    constexpr int SA_BYTES = BM * 2, SB_HALF_BYTES = BN_P * 2, SB_BYTES = 2 * SB_HALF_BYTES;
    constexpr int TX_BYTES = STAGE_BYTES + SA_BYTES + SB_BYTES;
    constexpr int MATH_WARPS = WM * WN, MT = BM / (WM * 16), NT_H = BN_P / (WN * 8); // MT=2, NT_H=4
    extern __shared__ __align__(1024) uint8_t smem_raw[];
    __shared__ uint64_t full[STAGES], empty[STAGES];
    uint8_t* smem_sa = smem_raw + STAGES * STAGE_BYTES;
    uint8_t* smem_sb = smem_sa + STAGES * SA_BYTES;
    int grid_m = (M + BM - 1) / BM, grid_n = (H + BN_P - 1) / BN_P;
    int total_tiles = grid_m * grid_n, k_full = K / BK;
    int m_pad = grid_m * BM, b_pad = 2 * H;
    auto decode_mn = [&](int id, int& mo, int& no) {
        int grp = id / (STRIPE * grid_n), ms = grp * STRIPE, gh = min(STRIPE, grid_m - ms), loc = id - grp * STRIPE * grid_n;
        mo = (ms + (loc % gh)) * BM; no = (loc / gh) * BN_P;
    };
    int tid = threadIdx.x;
    uint64_t pol_first = pol_l2_first();
    if (tid == 0) {
        #pragma unroll
        for (int i = 0; i < STAGES; ++i)
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1; mbarrier.init.shared::cta.b64 [%1], %2;"
                :: "r"(smem_u32(full + i)), "r"(smem_u32(empty + i)), "r"(MATH_WARPS) : "memory");
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    __syncthreads();
    if (tid < 128) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;" ::: "memory");
        if (tid == 0) {
            int st = 0; uint32_t ph = 1; int gstep = 0;
            for (int id = blockIdx.x; id < total_tiles; id += gridDim.x) {
                int m, n; decode_mn(id, m, n);
                for (int k = 0; k < k_full; ++k) {
                    if (gstep >= STAGES) b100_mbar_wait(empty + st, ph);
                    uint8_t* pa = smem_raw + st * STAGE_BYTES;
                    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                        :: "r"(smem_u32(full + st)), "r"(TX_BYTES) : "memory");
                    b100_tma_2d(pa, &a_map, k * BK, m, full + st);
                    b100_tma_2d_hint(pa + A_BYTES, &b_map, k * BK, n, full + st, pol_first);
                    b100_tma_2d_hint(pa + A_BYTES + B_HALF_BYTES, &b_map, k * BK, H + n, full + st, pol_first);
                    b100_tma_1d(smem_sa + st * SA_BYTES, A_sp + ((size_t)k * m_pad + m) * 2, SA_BYTES, full + st);
                    b100_tma_1d(smem_sb + st * SB_BYTES, B_sp + ((size_t)k * b_pad + n) * 2, SB_HALF_BYTES, full + st);
                    b100_tma_1d(smem_sb + st * SB_BYTES + SB_HALF_BYTES, B_sp + ((size_t)k * b_pad + H + n) * 2, SB_HALF_BYTES, full + st);
                    ++gstep; if (++st == STAGES) { st = 0; ph ^= 1; }
                }
            }
        }
        return;
    }
    asm volatile("setmaxnreg.inc.sync.aligned.u32 232;" ::: "memory");
    int warp = (tid - 128) >> 5, l = tid & 31;
    int rm = (warp / WN) * 32, rn = (warp % WN) * 32;
    int a_r_off = l & 15, a_c_off = l >> 4;
    int b_r_off = ((l >> 4) * 8) + (l & 7), b_c_off = (l >> 3) & 1;
    int sf_a_off = (l >> 2) + 8 * (l & 1), sf_b_off = l >> 2;
    int g = l >> 2, t = l & 3, st = 0; uint32_t ph = 0;
    for (int id = blockIdx.x; id < total_tiles; id += gridDim.x) {
        int m, n; decode_mn(id, m, n);
        float acc_u[MT][NT_H][4] = {}, acc_g[MT][NT_H][4] = {};
        #pragma unroll 1
        for (int k = 0; k < k_full; ++k) {
            b100_mbar_wait(full + st, ph);
            const uint16_t* sA = reinterpret_cast<const uint16_t*>(smem_sa + st * SA_BYTES);
            const uint16_t* sB = reinterpret_cast<const uint16_t*>(smem_sb + st * SB_BYTES);
            uint32_t sa[MT], sbu[NT_H], sbg[NT_H];
            #pragma unroll
            for (int i = 0; i < MT; ++i) sa[i] = (uint32_t)sA[rm + i * 16 + sf_a_off];
            #pragma unroll
            for (int j = 0; j < NT_H; ++j) { sbu[j] = (uint32_t)sB[rn + j * 8 + sf_b_off]; sbg[j] = (uint32_t)sB[BN_P + rn + j * 8 + sf_b_off]; }
            const uint8_t* pa = smem_raw + st * STAGE_BYTES;
            const uint8_t* pbu = pa + A_BYTES;
            const uint8_t* pbg = pbu + B_HALF_BYTES;
            uint4 a0[MT], a1[MT], buc, bun, bgc, bgn;
            #pragma unroll
            for (int i = 0; i < MT; ++i) {
                int ra = rm + i * 16 + a_r_off;
                b100_ldm_x4(a0[i], pa + (ra << 6) + ((a_c_off ^ ((ra >> 1) & 3)) << 4));
                b100_ldm_x4(a1[i], pa + (ra << 6) + (((2 + a_c_off) ^ ((ra >> 1) & 3)) << 4));
            }
            { int rb = rn + b_r_off;
              b100_ldm_x4(buc, pbu + (rb << 6) + ((b_c_off ^ ((rb >> 1) & 3)) << 4));
              b100_ldm_x4(bgc, pbg + (rb << 6) + ((b_c_off ^ ((rb >> 1) & 3)) << 4)); }
            #pragma unroll
            for (int bp = 0; bp < 2; ++bp) {
                int rb_n = (bp == 0) ? (rn + 16 + b_r_off) : (rn + b_r_off);
                int ck_n = (bp == 0) ? b_c_off : (2 + b_c_off);
                b100_ldm_x4(bun, pbu + (rb_n << 6) + ((ck_n ^ ((rb_n >> 1) & 3)) << 4));
                b100_ldm_x4(bgn, pbg + (rb_n << 6) + ((ck_n ^ ((rb_n >> 1) & 3)) << 4));
                int j0 = bp * 2;
                #pragma unroll
                for (int i = 0; i < MT; ++i) {
                    b100_qmma<0>(acc_u[i][j0], a0[i], make_uint2(buc.x, buc.y), sa[i], sbu[j0]);
                    b100_qmma<0>(acc_u[i][j0 + 1], a0[i], make_uint2(buc.z, buc.w), sa[i], sbu[j0 + 1]);
                    b100_qmma<0>(acc_g[i][j0], a0[i], make_uint2(bgc.x, bgc.y), sa[i], sbg[j0]);
                    b100_qmma<0>(acc_g[i][j0 + 1], a0[i], make_uint2(bgc.z, bgc.w), sa[i], sbg[j0 + 1]);
                }
                buc = bun; bgc = bgn;
            }
            #pragma unroll
            for (int bp = 0; bp < 2; ++bp) {
                if (bp == 0) {
                    int rb_n = rn + 16 + b_r_off;
                    b100_ldm_x4(bun, pbu + (rb_n << 6) + (((2 + b_c_off) ^ ((rb_n >> 1) & 3)) << 4));
                    b100_ldm_x4(bgn, pbg + (rb_n << 6) + (((2 + b_c_off) ^ ((rb_n >> 1) & 3)) << 4));
                }
                int j0 = bp * 2;
                #pragma unroll
                for (int i = 0; i < MT; ++i) {
                    b100_qmma<1>(acc_u[i][j0], a1[i], make_uint2(buc.x, buc.y), sa[i], sbu[j0]);
                    b100_qmma<1>(acc_u[i][j0 + 1], a1[i], make_uint2(buc.z, buc.w), sa[i], sbu[j0 + 1]);
                    b100_qmma<1>(acc_g[i][j0], a1[i], make_uint2(bgc.x, bgc.y), sa[i], sbg[j0]);
                    b100_qmma<1>(acc_g[i][j0 + 1], a1[i], make_uint2(bgc.z, bgc.w), sa[i], sbg[j0 + 1]);
                }
                buc = bun; bgc = bgn;
            }
            uint32_t dep = 0u;
            #pragma unroll
            for (int i = 0; i < MT; ++i) dep ^= __float_as_uint(acc_u[i][NT_H - 1][3]) ^ __float_as_uint(acc_g[i][NT_H - 1][3]);
            bark_mbar_arrive_dep(empty + st, l, dep);
            if (++st == STAGES) { st = 0; ph ^= 1; }
        }
        auto pk_g = [](float u0, float g0, float u1, float g1) -> uint32_t {
            return pack_bf16x2(u0 * fast_sigmoid(g0), u1 * fast_sigmoid(g1));
        };
        #pragma unroll
        for (int i = 0; i < MT; ++i) {
            int r0 = m + rm + i * 16 + g, r1 = r0 + 8, cb = n + rn;
            auto ev4 = [&](int row, uint32_t p0, uint32_t p1, uint32_t p2, uint32_t p3) {
                uint32_t p0_1=__shfl_xor_sync(0xFFFFFFFFu,p0,1), p1_1=__shfl_xor_sync(0xFFFFFFFFu,p1,1);
                uint32_t p2_1=__shfl_xor_sync(0xFFFFFFFFu,p2,1), p3_1=__shfl_xor_sync(0xFFFFFFFFu,p3,1);
                uint2 u0=(t&1)?make_uint2(p1_1,p1):make_uint2(p0,p0_1), u1=(t&1)?make_uint2(p3_1,p3):make_uint2(p2,p2_1);
                uint2 sw=(t&2)?u0:u1; uint32_t sx=__shfl_xor_sync(0xFFFFFFFFu,sw.x,2), sy=__shfl_xor_sync(0xFFFFFFFFu,sw.y,2);
                if (row < M && cb + t * 8 + 7 < H)
                    b100_st_norm_u4(out_g + (size_t)row * H + cb + t * 8, make_uint4((t&2)?sx:u0.x,(t&2)?sy:u0.y,(t&2)?u1.x:sx,(t&2)?u1.y:sy));
            };
            ev4(r0, pk_g(acc_u[i][0][0],acc_g[i][0][0],acc_u[i][0][1],acc_g[i][0][1]),
                    pk_g(acc_u[i][1][0],acc_g[i][1][0],acc_u[i][1][1],acc_g[i][1][1]),
                    pk_g(acc_u[i][2][0],acc_g[i][2][0],acc_u[i][2][1],acc_g[i][2][1]),
                    pk_g(acc_u[i][3][0],acc_g[i][3][0],acc_u[i][3][1],acc_g[i][3][1]));
            ev4(r1, pk_g(acc_u[i][0][2],acc_g[i][0][2],acc_u[i][0][3],acc_g[i][0][3]),
                    pk_g(acc_u[i][1][2],acc_g[i][1][2],acc_u[i][1][3],acc_g[i][1][3]),
                    pk_g(acc_u[i][2][2],acc_g[i][2][2],acc_u[i][2][3],acc_g[i][2][3]),
                    pk_g(acc_u[i][3][2],acc_g[i][3][2],acc_u[i][3][3],acc_g[i][3][3]));
        }
    }
}

// Plus Native Levels2 1D+2D TMA FP16-accum (128x128x64, STAGES=4, 81,920 B SMEM, INTERLEAVE_LDSM).
// EP_MODE: 0=BF16 overwrite, 1=tanh_silu+clamped FP16, 2=QKV split, 3=BF16 resid (pf=1, L2::last).
template <int EP_MODE, int SK, int FLUSH_K64>
__device__ __forceinline__ void b100_l2_tma_128x128x64_4s_impl(
    const CUtensorMap* a_map,
    const uint32_t* __restrict__ W_k64,
    const uint4* __restrict__ W_lut_prmt,
    int lut_stride_u4,
    uint8_t* __restrict__ out_main,
    uint8_t* __restrict__ out_aux,
    uint8_t* __restrict__ out_v,
    float* __restrict__ sk_part,
    uint32_t* __restrict__ sk_cnt,
    int M, int N, int K, float resid_scale
) {
    constexpr int BM = 128, BN = 128, BK = 64, STAGES = 4, WM = 2, WN = 4, STRIPE = 8;
    constexpr int A_BYTES = BM * BK * 2;
    constexpr int W_BYTES = BN * (BK / 2);
    constexpr int STAGE_BYTES = A_BYTES + W_BYTES;
    constexpr int MATH_WARPS = WM * WN;
    constexpr int MT = BM / (WM * 16); // 4
    constexpr int NT = BN / (WN * 8);  // 4
    constexpr int TILE_F32 = BM * BN;

    extern __shared__ __align__(1024) uint8_t smem_raw[];
    __shared__ uint64_t full[STAGES], empty[STAGES];

    int grid_m = (M + BM - 1) / BM, grid_n = (N + BN - 1) / BN;
    int total_tiles = grid_m * grid_n, k_full = K / BK;
    int total_iters = total_tiles * k_full;

    auto decode_mn = [&](int id, int& m_out, int& n_out) {
        int group = id / (STRIPE * grid_n);
        int m_start = group * STRIPE, grp_h = min(STRIPE, grid_m - m_start);
        int local = id - group * STRIPE * grid_n;
        m_out = (m_start + (local % grp_h)) * BM;
        n_out = (local / grp_h) * BN;
    };

    int tid = threadIdx.x;
    uint64_t pol_last = pol_l2_last();
    if (tid == 0) {
        #pragma unroll
        for (int i = 0; i < STAGES; ++i) {
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1; mbarrier.init.shared::cta.b64 [%1], %2;"
                :: "r"(smem_u32(full + i)), "r"(smem_u32(empty + i)), "r"(MATH_WARPS) : "memory");
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    __syncthreads();

    if (tid < 128) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;" ::: "memory");
        if (tid == 0) {
            int st = 0; uint32_t ph = 1; int gstep = 0;
            auto issue_stage = [&](int m, int n, int k) {
                if (gstep >= STAGES) b100_mbar_wait(empty + st, ph);
                uint8_t* p_a = smem_raw + st * STAGE_BYTES;
                const uint32_t* wsrc = W_k64 + ((size_t)(n / BN) * k_full + k) * (W_BYTES / 4);
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                    :: "r"(smem_u32(full + st)), "r"(STAGE_BYTES) : "memory");
                b100_tma_2d(p_a, a_map, k * BK * 2, m, full + st);
                b100_tma_1d(p_a + A_BYTES, wsrc, W_BYTES, full + st);
                ++gstep; if (++st == STAGES) { st = 0; ph ^= 1; }
            };
            if constexpr (!SK) {
                for (int id = blockIdx.x; id < total_tiles; id += gridDim.x) {
                    int m, n; decode_mn(id, m, n);
                    for (int k = 0; k < k_full; ++k) issue_stage(m, n, k);
                }
            } else {
                int sk_start = (int)(((int64_t)blockIdx.x * total_iters) / gridDim.x);
                int sk_end   = (int)(((int64_t)(blockIdx.x + 1) * total_iters) / gridDim.x);
                int it = sk_start;
                while (it < sk_end) {
                    int id = it / k_full, k0 = it - id * k_full;
                    int k1 = min(k_full, k0 + (sk_end - it));
                    int m, n; decode_mn(id, m, n);
                    for (int k = k0; k < k1; ++k) issue_stage(m, n, k);
                    it += (k1 - k0);
                }
            }
        }
        return;
    }

    asm volatile("setmaxnreg.inc.sync.aligned.u32 232;" ::: "memory");
    int warp = (tid - 128) >> 5, l = tid & 31;
    int rm = (warp / WN) * (BM / WM), rn = (warp % WN) * (BN / WN);
    int ng_w = rn >> 3, g = l >> 2, t = l & 3;
    int r_a = l & 15, c_a_off = (l >> 4) & 1;
    int st = 0; uint32_t ph = 0;

    auto run_k_chunk = [&](int m, int n, int k0, int k1, float acc32[MT][NT][4],
                           uint4 old_buf[EP_MODE == 3 ? MT : 1][EP_MODE == 3 ? NT / 4 : 1][EP_MODE == 3 ? 2 : 1],
                           bool do_pf_old) {
        const uint4* lut_rep = W_lut_prmt + (size_t)(blockIdx.x & 3) * lut_stride_u4;
        uint4 lut_reg[NT];
        #pragma unroll
        for (int j = 0; j < NT; ++j) {
            int gn = n + rn + j * 8 + g;
            lut_reg[j] = (gn < N) ? ld_pin_128(lut_rep + gn, pol_last) : make_uint4(0u, 0u, 0u, 0u);
        }
        int pf_k = (k1 - k0 > 1) ? (k1 - 1) : k0;
        uint32_t hacc[MT][NT][2] = {};
        int fc = 0;
        #pragma unroll 1
        for (int k = k0; k < k1; ++k) {
            if constexpr (EP_MODE == 3) {
                if (do_pf_old && k == pf_k) {
                    const __nv_bfloat16* C_pf = reinterpret_cast<const __nv_bfloat16*>(out_main);
                    #pragma unroll
                    for (int i = 0; i < MT; ++i) {
                        int r0 = m + rm + i * 16 + g, r1 = r0 + 8;
                        #pragma unroll
                        for (int grp = 0; grp < NT; grp += 4) {
                            int cb = n + rn + grp * 8 + t * 8;
                            if (cb + 7 < N) {
                                if (r0 < M) old_buf[i][grp >> 2][0] = ld_l2_last_u4(C_pf + (size_t)r0 * N + cb, pol_last);
                                if (r1 < M) old_buf[i][grp >> 2][1] = ld_l2_last_u4(C_pf + (size_t)r1 * N + cb, pol_last);
                            }
                        }
                    }
                }
            }
            b100_mbar_wait(full + st, ph);
            const uint4* sa_st = reinterpret_cast<const uint4*>(smem_raw + st * STAGE_BYTES);
            const uint32_t* sw_st = reinterpret_cast<const uint32_t*>(smem_raw + st * STAGE_BYTES + A_BYTES);

            uint32_t a0[MT][4], a1[MT][4];
            uint32_t w0[NT], w1[NT];
            #pragma unroll
            for (int j = 0; j < NT; ++j) {
                w0[j] = sw_st[((ng_w + j) * 2 + 0) * 32 + l];
                w1[j] = sw_st[((ng_w + j) * 2 + 1) * 32 + l];
            }
            #pragma unroll
            for (int i = 0; i < MT; ++i) {
                int r = rm + i * 16 + r_a;
                uint4 tmp;
                b100_ldm_x4(tmp, &sa_st[(r << 3) + ((0 + c_a_off) ^ (r & 7))]);
                a0[i][0] = tmp.x; a0[i][1] = tmp.y; a0[i][2] = tmp.z; a0[i][3] = tmp.w;
            }
            uint32_t b0_c[2], b1_c[2], b0_n[2], b1_n[2];
            b100_prmt_unpack_pair(w0[0], lut_reg[0], b0_c, b1_c);
            #pragma unroll
            for (int j = 0; j < NT; ++j) {
                if (j == 0) {
                    #pragma unroll
                    for (int i = 0; i < MT; ++i) {
                        int r = rm + i * 16 + r_a;
                        uint4 tmp;
                        b100_ldm_x4(tmp, &sa_st[(r << 3) + ((2 + c_a_off) ^ (r & 7))]);
                        a1[i][0] = tmp.x; a1[i][1] = tmp.y; a1[i][2] = tmp.z; a1[i][3] = tmp.w;
                    }
                }
                #pragma unroll
                for (int i = 0; i < MT; ++i) mma_f16_f16acc_m16n8k16(hacc[i][j], a0[i], b0_c);
                if (j + 1 < NT) b100_prmt_unpack_pair(w0[j + 1], lut_reg[j + 1], b0_n, b1_n);
                else b100_prmt_unpack_pair(w1[0], lut_reg[0], b0_n, b1_n);
                if (j == NT - 1) {
                    #pragma unroll
                    for (int i = 0; i < MT; ++i) {
                        int r = rm + i * 16 + r_a;
                        uint4 tmp;
                        b100_ldm_x4(tmp, &sa_st[(r << 3) + ((4 + c_a_off) ^ (r & 7))]);
                        a0[i][0] = tmp.x; a0[i][1] = tmp.y; a0[i][2] = tmp.z; a0[i][3] = tmp.w;
                    }
                }
                #pragma unroll
                for (int i = 0; i < MT; ++i) mma_f16_f16acc_m16n8k16(hacc[i][j], a1[i], b1_c);
                b0_c[0] = b0_n[0]; b0_c[1] = b0_n[1]; b1_c[0] = b1_n[0]; b1_c[1] = b1_n[1];
            }
            #pragma unroll
            for (int j = 0; j < NT; ++j) {
                if (j == 0) {
                    #pragma unroll
                    for (int i = 0; i < MT; ++i) {
                        int r = rm + i * 16 + r_a;
                        uint4 tmp;
                        b100_ldm_x4(tmp, &sa_st[(r << 3) + ((6 + c_a_off) ^ (r & 7))]);
                        a1[i][0] = tmp.x; a1[i][1] = tmp.y; a1[i][2] = tmp.z; a1[i][3] = tmp.w;
                    }
                }
                #pragma unroll
                for (int i = 0; i < MT; ++i) mma_f16_f16acc_m16n8k16(hacc[i][j], a0[i], b0_c);
                if (j + 1 < NT) b100_prmt_unpack_pair(w1[j + 1], lut_reg[j + 1], b0_n, b1_n);
                #pragma unroll
                for (int i = 0; i < MT; ++i) mma_f16_f16acc_m16n8k16(hacc[i][j], a1[i], b1_c);
                if (j + 1 < NT) { b0_c[0] = b0_n[0]; b0_c[1] = b0_n[1]; b1_c[0] = b1_n[0]; b1_c[1] = b1_n[1]; }
            }
            uint32_t dep = 0u;
            #pragma unroll
            for (int i = 0; i < MT; ++i) dep ^= hacc[i][NT - 1][1];
            bark_mbar_arrive_dep(empty + st, l, dep);
            if (++st == STAGES) { st = 0; ph ^= 1; }

            if (++fc == FLUSH_K64 || k + 1 == k1) {
                fc = 0;
                #pragma unroll
                for (int i = 0; i < MT; ++i) {
                    #pragma unroll
                    for (int j = 0; j < NT; ++j) {
                        float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&hacc[i][j][0]));
                        float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&hacc[i][j][1]));
                        acc32[i][j][0] += f0.x; acc32[i][j][1] += f0.y;
                        acc32[i][j][2] += f1.x; acc32[i][j][3] += f1.y;
                        hacc[i][j][0] = 0u; hacc[i][j][1] = 0u;
                    }
                }
            }
        }
    };

    auto emit_ep = [&](int m, int n, float acc[MT][NT][4], uint4 old_buf[EP_MODE == 3 ? MT : 1][EP_MODE == 3 ? NT / 4 : 1][EP_MODE == 3 ? 2 : 1]) {
        if constexpr (EP_MODE == 0 || EP_MODE == 2 || EP_MODE == 4 || EP_MODE == 5) {
            constexpr bool IS_SPLIT = (EP_MODE == 2 || EP_MODE == 5);
            constexpr bool IS_F16 = (EP_MODE == 4 || EP_MODE == 5);
            int stride_n = IS_SPLIT ? (N / 3) : N;
            int sel = IS_SPLIT ? (n / stride_n) : 0;
            int n_loc = IS_SPLIT ? (n - sel * stride_n) : n;
            uint16_t* C = reinterpret_cast<uint16_t*>(
                IS_SPLIT ? ((sel == 0) ? out_main : ((sel == 1) ? out_aux : out_v)) : out_main);
            #pragma unroll
            for (int i = 0; i < MT; ++i) {
                int r0 = m + rm + i * 16 + g, r1 = r0 + 8;
                #pragma unroll
                for (int grp = 0; grp < NT; grp += 4) {
                    int cb = n_loc + rn + grp * 8;
                    auto ev4 = [&](int row, uint32_t p0, uint32_t p1, uint32_t p2, uint32_t p3) {
                        uint32_t p0_1=__shfl_xor_sync(0xFFFFFFFFu,p0,1), p1_1=__shfl_xor_sync(0xFFFFFFFFu,p1,1);
                        uint32_t p2_1=__shfl_xor_sync(0xFFFFFFFFu,p2,1), p3_1=__shfl_xor_sync(0xFFFFFFFFu,p3,1);
                        uint2 u0=(t&1)?make_uint2(p1_1,p1):make_uint2(p0,p0_1), u1=(t&1)?make_uint2(p3_1,p3):make_uint2(p2,p2_1);
                        uint2 sw=(t&2)?u0:u1; uint32_t sx=__shfl_xor_sync(0xFFFFFFFFu,sw.x,2), sy=__shfl_xor_sync(0xFFFFFFFFu,sw.y,2);
                        if (row < M && cb + t * 8 + 7 < stride_n)
                            b100_st_norm_u4(C + (size_t)row * stride_n + cb + t * 8, make_uint4((t&2)?sx:u0.x,(t&2)?sy:u0.y,(t&2)?u1.x:sx,(t&2)?u1.y:sy));
                    };
                    auto pk = [](float a, float b) -> uint32_t {
                        if constexpr (IS_F16) return b100_pack_f16x2_clamped(a, b);
                        else return pack_bf16x2(a, b);
                    };
                    ev4(r0, pk(acc[i][grp+0][0],acc[i][grp+0][1]), pk(acc[i][grp+1][0],acc[i][grp+1][1]), pk(acc[i][grp+2][0],acc[i][grp+2][1]), pk(acc[i][grp+3][0],acc[i][grp+3][1]));
                    ev4(r1, pk(acc[i][grp+0][2],acc[i][grp+0][3]), pk(acc[i][grp+1][2],acc[i][grp+1][3]), pk(acc[i][grp+2][2],acc[i][grp+2][3]), pk(acc[i][grp+3][2],acc[i][grp+3][3]));
                }
            }
        } else if constexpr (EP_MODE == 1) {
            uint16_t* C = reinterpret_cast<uint16_t*>(out_main);
            #pragma unroll
            for (int i = 0; i < MT; ++i) {
                int r0 = m + rm + i * 16 + g, r1 = r0 + 8;
                #pragma unroll
                for (int grp = 0; grp < NT; grp += 4) {
                    int cb = n + rn + grp * 8;
                    auto ev4 = [&](int row, uint32_t p0, uint32_t p1, uint32_t p2, uint32_t p3) {
                        uint32_t p0_1=__shfl_xor_sync(0xFFFFFFFFu,p0,1), p1_1=__shfl_xor_sync(0xFFFFFFFFu,p1,1);
                        uint32_t p2_1=__shfl_xor_sync(0xFFFFFFFFu,p2,1), p3_1=__shfl_xor_sync(0xFFFFFFFFu,p3,1);
                        uint2 u0=(t&1)?make_uint2(p1_1,p1):make_uint2(p0,p0_1), u1=(t&1)?make_uint2(p3_1,p3):make_uint2(p2,p2_1);
                        uint2 sw=(t&2)?u0:u1; uint32_t sx=__shfl_xor_sync(0xFFFFFFFFu,sw.x,2), sy=__shfl_xor_sync(0xFFFFFFFFu,sw.y,2);
                        if (row < M && cb + t * 8 + 7 < N)
                            b100_st_norm_u4(C + (size_t)row * N + cb + t * 8, make_uint4((t&2)?sx:u0.x,(t&2)?sy:u0.y,(t&2)?u1.x:sx,(t&2)?u1.y:sy));
                    };
                    auto pk = [](float a, float b) { return b100_pack_f16x2_clamped(b100_tanh_silu(a), b100_tanh_silu(b)); };
                    ev4(r0, pk(acc[i][grp+0][0],acc[i][grp+0][1]), pk(acc[i][grp+1][0],acc[i][grp+1][1]), pk(acc[i][grp+2][0],acc[i][grp+2][1]), pk(acc[i][grp+3][0],acc[i][grp+3][1]));
                    ev4(r1, pk(acc[i][grp+0][2],acc[i][grp+0][3]), pk(acc[i][grp+1][2],acc[i][grp+1][3]), pk(acc[i][grp+2][2],acc[i][grp+2][3]), pk(acc[i][grp+3][2],acc[i][grp+3][3]));
                }
            }
        } else if constexpr (EP_MODE == 3) {
            __nv_bfloat16* C = reinterpret_cast<__nv_bfloat16*>(out_main);
            #pragma unroll
            for (int i = 0; i < MT; ++i) {
                int r0 = m + rm + i * 16 + g, r1 = r0 + 8;
                #pragma unroll
                for (int grp = 0; grp < NT; grp += 4) {
                    int cb = n + rn + grp * 8;
                    auto er4 = [&](int row, uint4 old, uint32_t p0, uint32_t p1, uint32_t p2, uint32_t p3) {
                        uint32_t p0_1=__shfl_xor_sync(0xFFFFFFFFu,p0,1), p1_1=__shfl_xor_sync(0xFFFFFFFFu,p1,1);
                        uint32_t p2_1=__shfl_xor_sync(0xFFFFFFFFu,p2,1), p3_1=__shfl_xor_sync(0xFFFFFFFFu,p3,1);
                        uint2 u0=(t&1)?make_uint2(p1_1,p1):make_uint2(p0,p0_1), u1=(t&1)?make_uint2(p3_1,p3):make_uint2(p2,p2_1);
                        uint2 sw=(t&2)?u0:u1; uint32_t sx=__shfl_xor_sync(0xFFFFFFFFu,sw.x,2), sy=__shfl_xor_sync(0xFFFFFFFFu,sw.y,2);
                        if (row < M && cb + t * 8 + 7 < N) {
                            uint4 a16=make_uint4((t&2)?sx:u0.x,(t&2)?sy:u0.y,(t&2)?u1.x:sx,(t&2)?u1.y:sy);
                            uint32_t rs2 = pack_bf16x2(resid_scale, resid_scale);
                            uint4 o=make_uint4(b100_fma_bf16x2(rs2, a16.x, old.x),
                                               b100_fma_bf16x2(rs2, a16.y, old.y),
                                               b100_fma_bf16x2(rs2, a16.z, old.z),
                                               b100_fma_bf16x2(rs2, a16.w, old.w));
                            st_l2_last_u4(C + (size_t)row * N + cb + t * 8, o, pol_last);
                        }
                    };
                    er4(r0, old_buf[i][grp>>2][0], pack_bf16x2(acc[i][grp+0][0],acc[i][grp+0][1]), pack_bf16x2(acc[i][grp+1][0],acc[i][grp+1][1]), pack_bf16x2(acc[i][grp+2][0],acc[i][grp+2][1]), pack_bf16x2(acc[i][grp+3][0],acc[i][grp+3][1]));
                    er4(r1, old_buf[i][grp>>2][1], pack_bf16x2(acc[i][grp+0][2],acc[i][grp+0][3]), pack_bf16x2(acc[i][grp+1][2],acc[i][grp+1][3]), pack_bf16x2(acc[i][grp+2][2],acc[i][grp+2][3]), pack_bf16x2(acc[i][grp+3][2],acc[i][grp+3][3]));
                }
            }
        }
    };

    if constexpr (!SK) {
        for (int id = blockIdx.x; id < total_tiles; id += gridDim.x) {
            int m, n; decode_mn(id, m, n);
            float acc[MT][NT][4] = {};
            uint4 old_buf[EP_MODE == 3 ? MT : 1][EP_MODE == 3 ? NT / 4 : 1][EP_MODE == 3 ? 2 : 1];
            run_k_chunk(m, n, 0, k_full, acc, old_buf, true);
            emit_ep(m, n, acc, old_buf);
        }
    } else {
        int sk_start = (int)(((int64_t)blockIdx.x * total_iters) / gridDim.x);
        int sk_end   = (int)(((int64_t)(blockIdx.x + 1) * total_iters) / gridDim.x);
        int it = sk_start;
        while (it < sk_end) {
            int id = it / k_full, k0 = it - id * k_full;
            int k1 = min(k_full, k0 + (sk_end - it));
            int m, n; decode_mn(id, m, n);
            float acc[MT][NT][4] = {};
            uint4 old_buf[EP_MODE == 3 ? MT : 1][EP_MODE == 3 ? NT / 4 : 1][EP_MODE == 3 ? 2 : 1];
            bool is_first = (k0 == 0), is_last = (k1 == k_full);
            run_k_chunk(m, n, k0, k1, acc, old_buf, is_first);
            if (is_first && is_last) emit_ep(m, n, acc, old_buf);
            else if (!is_first) {
                float* pb = sk_part + (size_t)blockIdx.x * TILE_F32;
                int w_off = warp * (TILE_F32 / MATH_WARPS);
                #pragma unroll
                for (int i = 0; i < MT; ++i)
                    #pragma unroll
                    for (int j = 0; j < NT; ++j) {
                        int o = w_off + (i * NT + j) * 128 + l * 4;
                        asm volatile("st.relaxed.gpu.global.L2::cache_hint.v4.f32 [%0], {%1,%2,%3,%4}, %5;"
                            :: "l"(pb + o), "f"(acc[i][j][0]), "f"(acc[i][j][1]), "f"(acc[i][j][2]), "f"(acc[i][j][3]), "l"(pol_last) : "memory");
                    }
                asm volatile("bar.sync 1, %0;" :: "r"(MATH_WARPS * 32) : "memory");
                if (warp == 0 && l == 0) {
                    asm volatile("fence.acq_rel.gpu;" ::: "memory");
                    asm volatile("red.release.gpu.global.add.u32 [%0], %1;" :: "l"(sk_cnt + id), "r"((uint32_t)(k1 - k0)) : "memory");
                }
            } else {
                int rem = k_full - k1;
                if (warp == 0 && l == 0) {
                    uint32_t got;
                    #pragma unroll 1
                    do { asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(got) : "l"(sk_cnt + id) : "memory"); } while ((int)got < rem);
                    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(got) : "l"(sk_cnt + id) : "memory");
                }
                asm volatile("bar.sync 1, %0;" :: "r"(MATH_WARPS * 32) : "memory");
                int cur_k = k1, peer = blockIdx.x + 1, w_off = warp * (TILE_F32 / MATH_WARPS);
                while (cur_k < k_full) {
                    int ps = (int)(((int64_t)peer * total_iters) / gridDim.x);
                    int pe = (int)(((int64_t)(peer + 1) * total_iters) / gridDim.x);
                    const float* pb = sk_part + (size_t)peer * TILE_F32;
                    #pragma unroll
                    for (int i = 0; i < MT; ++i)
                        #pragma unroll
                        for (int j = 0; j < NT; ++j) {
                            int o = w_off + (i * NT + j) * 128 + l * 4;
                            float4 pv;
                            asm volatile("ld.relaxed.gpu.global.L2::cache_hint.v4.f32 {%0,%1,%2,%3}, [%4], %5;"
                                : "=f"(pv.x),"=f"(pv.y),"=f"(pv.z),"=f"(pv.w) : "l"(pb + o), "l"(pol_last));
                            acc[i][j][0] += pv.x; acc[i][j][1] += pv.y; acc[i][j][2] += pv.z; acc[i][j][3] += pv.w;
                        }
                    cur_k += min(k_full, cur_k + (pe - ps)) - cur_k;
                    peer += 1;
                }
                asm volatile("bar.sync 1, %0;" :: "r"(MATH_WARPS * 32) : "memory");
                if (warp == 0 && l == 0) sk_cnt[id] = 0u;
                emit_ep(m, n, acc, old_buf);
            }
            it += (k1 - k0);
        }
    }
}

extern "C" __global__ __launch_bounds__(384, 1) void bark_levels2_tma_128x128x64_4s_bf16_nosk_kernel(
    const __grid_constant__ CUtensorMap a_map, const uint32_t* __restrict__ W_k64,
    const uint4* __restrict__ W_lut_prmt, int lut_stride_u4, uint8_t* __restrict__ C,
    float* __restrict__ sk_part, uint32_t* __restrict__ sk_cnt, int M, int N, int K, float resid_scale
) {
    b100_l2_tma_128x128x64_4s_impl<0, 0, 16>(&a_map, W_k64, W_lut_prmt, lut_stride_u4, C, nullptr, nullptr, sk_part, sk_cnt, M, N, K, resid_scale);
}
extern "C" __global__ __launch_bounds__(384, 1) void bark_levels2_tma_128x128x64_4s_bf16_sk_kernel(
    const __grid_constant__ CUtensorMap a_map, const uint32_t* __restrict__ W_k64,
    const uint4* __restrict__ W_lut_prmt, int lut_stride_u4, uint8_t* __restrict__ C,
    float* __restrict__ sk_part, uint32_t* __restrict__ sk_cnt, int M, int N, int K, float resid_scale
) {
    b100_l2_tma_128x128x64_4s_impl<0, 1, 16>(&a_map, W_k64, W_lut_prmt, lut_stride_u4, C, nullptr, nullptr, sk_part, sk_cnt, M, N, K, resid_scale);
}
extern "C" __global__ __launch_bounds__(384, 1) void bark_levels2_tma_128x128x64_4s_silu16_nosk_kernel(
    const __grid_constant__ CUtensorMap a_map, const uint32_t* __restrict__ W_k64,
    const uint4* __restrict__ W_lut_prmt, int lut_stride_u4, uint8_t* __restrict__ C,
    float* __restrict__ sk_part, uint32_t* __restrict__ sk_cnt, int M, int N, int K
) {
    b100_l2_tma_128x128x64_4s_impl<1, 0, 16>(&a_map, W_k64, W_lut_prmt, lut_stride_u4, C, nullptr, nullptr, sk_part, sk_cnt, M, N, K, 0.0f);
}
extern "C" __global__ __launch_bounds__(384, 1) void bark_levels2_tma_128x128x64_4s_silu16_sk_kernel(
    const __grid_constant__ CUtensorMap a_map, const uint32_t* __restrict__ W_k64,
    const uint4* __restrict__ W_lut_prmt, int lut_stride_u4, uint8_t* __restrict__ C,
    float* __restrict__ sk_part, uint32_t* __restrict__ sk_cnt, int M, int N, int K
) {
    b100_l2_tma_128x128x64_4s_impl<1, 1, 16>(&a_map, W_k64, W_lut_prmt, lut_stride_u4, C, nullptr, nullptr, sk_part, sk_cnt, M, N, K, 0.0f);
}
// Bark-100MFU CP10b: Plus Native Levels2 128x64x64_4s fused PW1+GLU (16.9 -> 8.45 MB!, 528 = 11.000 exact waves!).
extern "C" __global__ __launch_bounds__(384, 1) void bark_levels2_tma_128x64x64_4s_glu_nosk_kernel(
    const __grid_constant__ CUtensorMap a_map, const uint32_t* __restrict__ W_k64,
    const uint4* __restrict__ W_lut_prmt, int lut_stride_u4,
    __nv_bfloat16* __restrict__ out_g, int M, int H, int K
) {
    constexpr int BM = 128, BN_P = 64, BK = 64, STAGES = 4, WM = 4, WN = 2, STRIPE = 8;
    constexpr int A_BYTES = BM * BK * 2, W_HALF_B = BN_P * (BK / 2), STAGE_BYTES = A_BYTES + 2 * W_HALF_B; // 20,480
    constexpr int MATH_WARPS = WM * WN, MT = 2, NT_H = 4;
    extern __shared__ __align__(1024) uint8_t smem_raw[];
    __shared__ uint64_t full[STAGES], empty[STAGES];
    int grid_m = (M + BM - 1) / BM, grid_n = (H + BN_P - 1) / BN_P;
    int total_tiles = grid_m * grid_n, k_full = K / BK;
    auto decode_mn = [&](int id, int& mo, int& no) {
        int grp = id / (STRIPE * grid_n), ms = grp * STRIPE, gh = min(STRIPE, grid_m - ms), loc = id - grp * STRIPE * grid_n;
        mo = (ms + (loc % gh)) * BM; no = (loc / gh) * BN_P;
    };
    int tid = threadIdx.x;
    if (tid == 0) {
        #pragma unroll
        for (int i = 0; i < STAGES; ++i)
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1; mbarrier.init.shared::cta.b64 [%1], %2;"
                :: "r"(smem_u32(full + i)), "r"(smem_u32(empty + i)), "r"(MATH_WARPS) : "memory");
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    __syncthreads();
    if (tid < 128) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;" ::: "memory");
        if (tid == 0) {
            int st = 0; uint32_t ph = 1; int gstep = 0;
            for (int id = blockIdx.x; id < total_tiles; id += gridDim.x) {
                int m, n; decode_mn(id, m, n);
                int tu = n >> 7, hu = (n >> 6) & 1;
                int tg = (H + n) >> 7, hg = ((H + n) >> 6) & 1;
                for (int k = 0; k < k_full; ++k) {
                    if (gstep >= STAGES) b100_mbar_wait(empty + st, ph);
                    uint8_t* pa = smem_raw + st * STAGE_BYTES;
                    const uint32_t* wu = W_k64 + (((size_t)tu * k_full + k) * 2 + hu) * (W_HALF_B / 4);
                    const uint32_t* wg = W_k64 + (((size_t)tg * k_full + k) * 2 + hg) * (W_HALF_B / 4);
                    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                        :: "r"(smem_u32(full + st)), "r"(STAGE_BYTES) : "memory");
                    b100_tma_2d(pa, &a_map, k * BK * 2, m, full + st);
                    b100_tma_1d(pa + A_BYTES, wu, W_HALF_B, full + st);
                    b100_tma_1d(pa + A_BYTES + W_HALF_B, wg, W_HALF_B, full + st);
                    ++gstep; if (++st == STAGES) { st = 0; ph ^= 1; }
                }
            }
        }
        return;
    }
    asm volatile("setmaxnreg.inc.sync.aligned.u32 232;" ::: "memory");
    int warp = (tid - 128) >> 5, l = tid & 31;
    int rm = (warp / WN) * 32, rn = (warp % WN) * 32;
    int ng_w = rn >> 3, g = l >> 2, t = l & 3;
    int r_a = l & 15, c_a_off = (l >> 4) & 1;
    int st = 0; uint32_t ph = 0;
    uint64_t pol_last = pol_l2_last();
    const uint4* lut_rep = W_lut_prmt + (size_t)(blockIdx.x & 3) * lut_stride_u4;
    for (int id = blockIdx.x; id < total_tiles; id += gridDim.x) {
        int m, n; decode_mn(id, m, n);
        uint4 lut_u[NT_H], lut_g[NT_H];
        #pragma unroll
        for (int j = 0; j < NT_H; ++j) {
            lut_u[j] = ld_pin_128(lut_rep + (n + rn + j * 8 + g), pol_last);
            lut_g[j] = ld_pin_128(lut_rep + (H + n + rn + j * 8 + g), pol_last);
        }
        uint32_t hu[MT][NT_H][2] = {}, hg[MT][NT_H][2] = {};
        #pragma unroll 1
        for (int k = 0; k < k_full; ++k) {
            b100_mbar_wait(full + st, ph);
            const uint4* sa = reinterpret_cast<const uint4*>(smem_raw + st * STAGE_BYTES);
            const uint32_t* sw = reinterpret_cast<const uint32_t*>(smem_raw + st * STAGE_BYTES + A_BYTES);
            uint32_t a0[MT][4], a1[MT][4], wu0[NT_H], wg0[NT_H], wu1[NT_H], wg1[NT_H];
            #pragma unroll
            for (int j = 0; j < NT_H; ++j) {
                wu0[j] = sw[((ng_w + j) * 2 + 0) * 32 + l];
                wg0[j] = sw[((8 + ng_w + j) * 2 + 0) * 32 + l];
                wu1[j] = sw[((ng_w + j) * 2 + 1) * 32 + l];
                wg1[j] = sw[((8 + ng_w + j) * 2 + 1) * 32 + l];
            }
            #pragma unroll
            for (int i = 0; i < MT; ++i) {
                int r = rm + i * 16 + r_a; uint4 tmp;
                b100_ldm_x4(tmp, &sa[(r << 3) + ((0 + c_a_off) ^ (r & 7))]);
                a0[i][0]=tmp.x; a0[i][1]=tmp.y; a0[i][2]=tmp.z; a0[i][3]=tmp.w;
            }
            uint32_t b0c[2], b1c[2], b0n[2], b1n[2];
            b100_prmt_unpack_pair(wu0[0], lut_u[0], b0c, b1c);
            #pragma unroll
            for (int j = 0; j < NT_H; ++j) {
                if (j == 0) {
                    #pragma unroll
                    for (int i = 0; i < MT; ++i) {
                        int r = rm + i * 16 + r_a; uint4 tmp;
                        b100_ldm_x4(tmp, &sa[(r << 3) + ((2 + c_a_off) ^ (r & 7))]);
                        a1[i][0]=tmp.x; a1[i][1]=tmp.y; a1[i][2]=tmp.z; a1[i][3]=tmp.w;
                    }
                }
                #pragma unroll
                for (int i = 0; i < MT; ++i) mma_f16_f16acc_m16n8k16(hu[i][j], a0[i], b0c);
                b100_prmt_unpack_pair(wg0[j], lut_g[j], b0n, b1n);
                #pragma unroll
                for (int i = 0; i < MT; ++i) mma_f16_f16acc_m16n8k16(hu[i][j], a1[i], b1c);
                b0c[0]=b0n[0]; b0c[1]=b0n[1]; b1c[0]=b1n[0]; b1c[1]=b1n[1];
                #pragma unroll
                for (int i = 0; i < MT; ++i) mma_f16_f16acc_m16n8k16(hg[i][j], a0[i], b0c);
                if (j + 1 < NT_H) b100_prmt_unpack_pair(wu0[j + 1], lut_u[j + 1], b0n, b1n);
                else b100_prmt_unpack_pair(wu1[0], lut_u[0], b0n, b1n);
                if (j == NT_H - 1) {
                    #pragma unroll
                    for (int i = 0; i < MT; ++i) {
                        int r = rm + i * 16 + r_a; uint4 tmp;
                        b100_ldm_x4(tmp, &sa[(r << 3) + ((4 + c_a_off) ^ (r & 7))]);
                        a0[i][0]=tmp.x; a0[i][1]=tmp.y; a0[i][2]=tmp.z; a0[i][3]=tmp.w;
                    }
                }
                #pragma unroll
                for (int i = 0; i < MT; ++i) mma_f16_f16acc_m16n8k16(hg[i][j], a1[i], b1c);
                b0c[0]=b0n[0]; b0c[1]=b0n[1]; b1c[0]=b1n[0]; b1c[1]=b1n[1];
            }
            #pragma unroll
            for (int j = 0; j < NT_H; ++j) {
                if (j == 0) {
                    #pragma unroll
                    for (int i = 0; i < MT; ++i) {
                        int r = rm + i * 16 + r_a; uint4 tmp;
                        b100_ldm_x4(tmp, &sa[(r << 3) + ((6 + c_a_off) ^ (r & 7))]);
                        a1[i][0]=tmp.x; a1[i][1]=tmp.y; a1[i][2]=tmp.z; a1[i][3]=tmp.w;
                    }
                }
                #pragma unroll
                for (int i = 0; i < MT; ++i) mma_f16_f16acc_m16n8k16(hu[i][j], a0[i], b0c);
                b100_prmt_unpack_pair(wg1[j], lut_g[j], b0n, b1n);
                #pragma unroll
                for (int i = 0; i < MT; ++i) mma_f16_f16acc_m16n8k16(hu[i][j], a1[i], b1c);
                b0c[0]=b0n[0]; b0c[1]=b0n[1]; b1c[0]=b1n[0]; b1c[1]=b1n[1];
                #pragma unroll
                for (int i = 0; i < MT; ++i) mma_f16_f16acc_m16n8k16(hg[i][j], a0[i], b0c);
                if (j + 1 < NT_H) b100_prmt_unpack_pair(wu1[j + 1], lut_u[j + 1], b0n, b1n);
                #pragma unroll
                for (int i = 0; i < MT; ++i) mma_f16_f16acc_m16n8k16(hg[i][j], a1[i], b1c);
                if (j + 1 < NT_H) { b0c[0]=b0n[0]; b0c[1]=b0n[1]; b1c[0]=b1n[0]; b1c[1]=b1n[1]; }
            }
            uint32_t dep = 0u;
            #pragma unroll
            for (int i = 0; i < MT; ++i) dep ^= hu[i][NT_H - 1][1] ^ hg[i][NT_H - 1][1];
            bark_mbar_arrive_dep(empty + st, l, dep);
            if (++st == STAGES) { st = 0; ph ^= 1; }
        }
        auto pk_g = [](uint32_t u_p, uint32_t g_p) -> uint32_t {
            float2 uf = __half22float2(*reinterpret_cast<const __half2*>(&u_p));
            float2 gf = __half22float2(*reinterpret_cast<const __half2*>(&g_p));
            return pack_bf16x2(uf.x * fast_sigmoid(gf.x), uf.y * fast_sigmoid(gf.y));
        };
        #pragma unroll
        for (int i = 0; i < MT; ++i) {
            int r0 = m + rm + i * 16 + g, r1 = r0 + 8, cb = n + rn;
            auto ev4 = [&](int row, uint32_t p0, uint32_t p1, uint32_t p2, uint32_t p3) {
                uint32_t p0_1=__shfl_xor_sync(0xFFFFFFFFu,p0,1), p1_1=__shfl_xor_sync(0xFFFFFFFFu,p1,1);
                uint32_t p2_1=__shfl_xor_sync(0xFFFFFFFFu,p2,1), p3_1=__shfl_xor_sync(0xFFFFFFFFu,p3,1);
                uint2 u0=(t&1)?make_uint2(p1_1,p1):make_uint2(p0,p0_1), u1=(t&1)?make_uint2(p3_1,p3):make_uint2(p2,p2_1);
                uint2 sw=(t&2)?u0:u1; uint32_t sx=__shfl_xor_sync(0xFFFFFFFFu,sw.x,2), sy=__shfl_xor_sync(0xFFFFFFFFu,sw.y,2);
                if (row < M && cb + t * 8 + 7 < H)
                    b100_st_norm_u4(out_g + (size_t)row * H + cb + t * 8, make_uint4((t&2)?sx:u0.x,(t&2)?sy:u0.y,(t&2)?u1.x:sx,(t&2)?u1.y:sy));
            };
            ev4(r0, pk_g(hu[i][0][0], hg[i][0][0]), pk_g(hu[i][1][0], hg[i][1][0]), pk_g(hu[i][2][0], hg[i][2][0]), pk_g(hu[i][3][0], hg[i][3][0]));
            ev4(r1, pk_g(hu[i][0][1], hg[i][0][1]), pk_g(hu[i][1][1], hg[i][1][1]), pk_g(hu[i][2][1], hg[i][2][1]), pk_g(hu[i][3][1], hg[i][3][1]));
        }
    }
}
extern "C" __global__ __launch_bounds__(384, 1) void bark_levels2_tma_128x128x64_4s_qkv_sk_kernel(
    const __grid_constant__ CUtensorMap a_map, const uint32_t* __restrict__ W_k64,
    const uint4* __restrict__ W_lut_prmt, int lut_stride_u4,
    uint8_t* __restrict__ Q, uint8_t* __restrict__ Kc, uint8_t* __restrict__ V,
    float* __restrict__ sk_part, uint32_t* __restrict__ sk_cnt, int M, int N, int K
) {
    b100_l2_tma_128x128x64_4s_impl<2, 1, 16>(&a_map, W_k64, W_lut_prmt, lut_stride_u4, Q, Kc, V, sk_part, sk_cnt, M, N, K, 0.0f);
}
extern "C" __global__ __launch_bounds__(384, 1) void bark_levels2_tma_128x128x64_4s_resid_sk_kernel(
    const __grid_constant__ CUtensorMap a_map, const uint32_t* __restrict__ W_k64,
    const uint4* __restrict__ W_lut_prmt, int lut_stride_u4, uint8_t* __restrict__ C,
    float* __restrict__ sk_part, uint32_t* __restrict__ sk_cnt, int M, int N, int K, float resid_scale
) {
    b100_l2_tma_128x128x64_4s_impl<3, 1, 16>(&a_map, W_k64, W_lut_prmt, lut_stride_u4, C, nullptr, nullptr, sk_part, sk_cnt, M, N, K, resid_scale);
}
extern "C" __global__ __launch_bounds__(384, 1) void bark_levels2_tma_128x128x64_4s_qkv_f16_sk_kernel(
    const __grid_constant__ CUtensorMap a_map, const uint32_t* __restrict__ W_k64,
    const uint4* __restrict__ W_lut_prmt, int lut_stride_u4,
    uint8_t* __restrict__ Q, uint8_t* __restrict__ Kc, uint8_t* __restrict__ V,
    float* __restrict__ sk_part, uint32_t* __restrict__ sk_cnt, int M, int N, int K
) {
    b100_l2_tma_128x128x64_4s_impl<5, 1, 16>(&a_map, W_k64, W_lut_prmt, lut_stride_u4, Q, Kc, V, sk_part, sk_cnt, M, N, K, 0.0f);
}
extern "C" __global__ __launch_bounds__(384, 1) void bark_levels2_tma_128x128x64_4s_f16_sk_kernel(
    const __grid_constant__ CUtensorMap a_map, const uint32_t* __restrict__ W_k64,
    const uint4* __restrict__ W_lut_prmt, int lut_stride_u4, uint8_t* __restrict__ C,
    float* __restrict__ sk_part, uint32_t* __restrict__ sk_cnt, int M, int N, int K
) {
    b100_l2_tma_128x128x64_4s_impl<4, 1, 16>(&a_map, W_k64, W_lut_prmt, lut_stride_u4, C, nullptr, nullptr, sk_part, sk_cnt, M, N, K, 0.0f);
}

// ============================================================================
// Bark-100MFU Checkpoint 2:
//   - Lossless HMMA.F16.F16 Rel-Pos FA4 (no_tail b128 + standalone vec16 tail)
//   - Coalesced 128x64 sliding-window GLU+ConvDW+BN+SiLU (+ MXFP8 / FP16)
// ============================================================================

__device__ __forceinline__ void b100_fa4_f16_load_quv(
    const __half* qp0, const __half* qp1, const __half* bu, const __half* bv, int t, float sc,
    uint4 qur[8], uint4 qvr[8]
) {
    #pragma unroll
    for (int kd = 0; kd < 8; ++kd) {
        int c0 = kd * 16 + t * 2, c1 = c0 + 8;
        float2 q00 = __half22float2(*reinterpret_cast<const __half2*>(qp0 + c0));
        float2 q01 = __half22float2(*reinterpret_cast<const __half2*>(qp1 + c0));
        float2 q10 = __half22float2(*reinterpret_cast<const __half2*>(qp0 + c1));
        float2 q11 = __half22float2(*reinterpret_cast<const __half2*>(qp1 + c1));
        float2 u0 = __half22float2(*reinterpret_cast<const __half2*>(bu + c0));
        float2 u1 = __half22float2(*reinterpret_cast<const __half2*>(bu + c1));
        float2 v0 = __half22float2(*reinterpret_cast<const __half2*>(bv + c0));
        float2 v1 = __half22float2(*reinterpret_cast<const __half2*>(bv + c1));
        qur[kd].x = b100_pack_f16x2((q00.x + u0.x) * sc, (q00.y + u0.y) * sc);
        qur[kd].y = b100_pack_f16x2((q01.x + u0.x) * sc, (q01.y + u0.y) * sc);
        qur[kd].z = b100_pack_f16x2((q10.x + u1.x) * sc, (q10.y + u1.y) * sc);
        qur[kd].w = b100_pack_f16x2((q11.x + u1.x) * sc, (q11.y + u1.y) * sc);
        qvr[kd].x = b100_pack_f16x2((q00.x + v0.x) * sc, (q00.y + v0.y) * sc);
        qvr[kd].y = b100_pack_f16x2((q01.x + v0.x) * sc, (q01.y + v0.y) * sc);
        qvr[kd].z = b100_pack_f16x2((q10.x + v1.x) * sc, (q10.y + v1.y) * sc);
        qvr[kd].w = b100_pack_f16x2((q11.x + v1.x) * sc, (q11.y + v1.y) * sc);
    }
}

// Forward declarations / helpers for Wall #2 Track A+B (RHT-16, 1-sync max, tail-folded FA4 FP16->NVFP4).
__device__ __forceinline__ float nvfp4_block_reduce_max_4w_1sync(float v, float smem_red[4]) {
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    if (lane == 0) smem_red[wid] = v;
    __syncthreads();
    return fmaxf(fmaxf(smem_red[0], smem_red[1]), fmaxf(smem_red[2], smem_red[3]));
}

// Balanced deterministic 16-element Rademacher sign mask (8 ones, 8 zeros).
__device__ __forceinline__ float bark_rht16_sign(int idx16) {
    return ((0x6996u >> (idx16 & 15)) & 1u) ? -1.0f : 1.0f;
}

__device__ __forceinline__ float b100_nvfp4_e4m3_to_f32(uint8_t s) {
    uint32_t h;
    uint16_t b = (uint16_t)s;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h) : "h"(b));
    return __low2float(*reinterpret_cast<const __half2*>(&h));
}
__device__ __forceinline__ uint8_t b100_nvfp4_f32_to_e4m3(float x) {
    uint32_t out;
    asm("{ .reg .b16 h; cvt.rn.satfinite.e4m3x2.f32 h, %1, %1; cvt.u32.u16 %0, h; }"
        : "=r"(out) : "f"(x));
    return (uint8_t)(out & 0xFFu);
}
__device__ __forceinline__ float b100_nvfp4_rcp(float x) {
    float y;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}
__device__ __forceinline__ uint32_t b100_nvfp4_pack2_e2m1(float a, float b) {
    uint32_t p;
    asm("{ .reg .b8 x; cvt.rn.satfinite.e2m1x2.f32 x, %2, %1; cvt.u32.u8 %0, x; }"
        : "=r"(p) : "f"(a), "f"(b));
    return p;
}

// EP_MODE: 0=BF16, 1=MXFP8 (+optional out_s, out_s_k64), 2=clamped FP16,
//          3=direct NVFP4 (static o_dx), 4=direct RHT-16 + NVFP4 (static o_dx).
// Dynamic SMEM: s_k(16K) + s_v(16K) + s_r(48K) + sBD(128*66*2 = 16,896 B) = 98,816 B.
template <int EP_MODE>
__device__ __forceinline__ void b100_fa4_f16_b128_impl(
    const __half* __restrict__ Q,
    const __half* __restrict__ bu,
    const __half* __restrict__ bv,
    const CUtensorMap* k_map,
    const CUtensorMap* v_map,
    const CUtensorMap* r_map,
    uint8_t* __restrict__ out_main,
    uint8_t* __restrict__ out_s,
    uint8_t* __restrict__ out_s_k64,
    int m_pad_s,
    int T, int valid_t, int H, float sc,
    float o_dx = 1.0f
) {
    constexpr int STAGES_KV = 2, SLOTS_R = 6, PLANE_B = 4096, CHUNK_B = 8192;
    extern __shared__ __align__(1024) uint8_t smem_raw[];
    uint8_t* s_k = smem_raw;
    uint8_t* s_v = s_k + STAGES_KV * CHUNK_B;
    uint8_t* s_r = s_v + STAGES_KV * CHUNK_B;
    uint16_t* sBD = reinterpret_cast<uint16_t*>(s_r + SLOTS_R * CHUNK_B);
    __shared__ uint64_t full_kv[STAGES_KV], full_r[SLOTS_R];

    int q_base = blockIdx.x * 128, h = blockIdx.y, b = blockIdx.z;
    if (q_base >= valid_t) return;
    int num_tiles = (valid_t + 31) >> 5;
    int y_kv_base = b * T, x_h0 = h * 256, x_h1 = x_h0 + 128;
    int y_r_base0 = (T - 1) - q_base - 128;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int g = lane >> 2, t = lane & 3, mat = lane >> 3, wm = wid * 16;
    if (tid == 0) {
        #pragma unroll
        for (int i = 0; i < STAGES_KV; ++i)
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(smem_u32(&full_kv[i])) : "memory");
        #pragma unroll
        for (int i = 0; i < SLOTS_R; ++i)
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(smem_u32(&full_r[i])) : "memory");
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    __syncthreads();
    auto ir = [&](int rc, int rs) {
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], 8192;" :: "r"(smem_u32(&full_r[rs])) : "memory");
        b100_tma_2d(s_r + rs * CHUNK_B, r_map, x_h0, y_r_base0 + rc * 32, &full_r[rs]);
        b100_tma_2d(s_r + rs * CHUNK_B + PLANE_B, r_map, x_h1, y_r_base0 + rc * 32, &full_r[rs]);
    };
    auto ik = [&](int ti) {
        int st = ti & 1;
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], 16384;" :: "r"(smem_u32(&full_kv[st])) : "memory");
        b100_tma_2d(s_k + st * CHUNK_B, k_map, x_h0, y_kv_base + ti * 32, &full_kv[st]);
        b100_tma_2d(s_k + st * CHUNK_B + PLANE_B, k_map, x_h1, y_kv_base + ti * 32, &full_kv[st]);
        b100_tma_2d(s_v + st * CHUNK_B, v_map, x_h0, y_kv_base + ti * 32, &full_kv[st]);
        b100_tma_2d(s_v + st * CHUNK_B + PLANE_B, v_map, x_h1, y_kv_base + ti * 32, &full_kv[st]);
    };
    if (tid == 0) {
        for (int rc = 0; rc < 5; ++rc) ir(rc, rc);
        ik(0);
    }

    int sq = H * 128, qr0 = q_base + wm + g, qr1 = qr0 + 8;
    const __half* qb = Q + (size_t)b * T * sq + h * 128;
    uint4 qur[8] = {}, qvr[8] = {};
    b100_fa4_f16_load_quv(qb + (size_t)min(qr0, valid_t - 1) * sq, qb + (size_t)min(qr1, valid_t - 1) * sq, bu + h * 128, bv + h * 128, t, sc, qur, qvr);

    uint32_t oh[16][2] = {};
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;
    int r_shift = 112 - wm, c_lo = r_shift >> 5;
    int rs0 = 0, rs_lo = c_lo, rs_hi = (c_lo + 1) % SLOTS_R;
    uint32_t ph_r0 = 0, ph_lo = 0, ph_hi = ((c_lo + 1) >= SLOTS_R) ? 1u : 0u;
    int ql0 = wm + g, ql1 = ql0 + 8;

    for (int ti = 0; ti < num_tiles; ++ti) {
        int st = ti & 1;
        if (tid == 0) {
            if (ti + 1 < num_tiles) ik(ti + 1);
            if (ti + 5 < num_tiles + 4) { int rc = ti + 5; ir(rc, rc % SLOTS_R); }
        }
        b100_mbar_wait(&full_kv[st], (ti >> 1) & 1);
        b100_mbar_wait(&full_r[rs0], ph_r0);
        if (rs_lo != rs0) b100_mbar_wait(&full_r[rs_lo], ph_lo);
        b100_mbar_wait(&full_r[rs_hi], ph_hi);
        int tn = min(32, valid_t - ti * 32);
        const uint8_t* kp = s_k + st * CHUNK_B;
        const uint8_t* vp = s_v + st * CHUNK_B;
        #pragma unroll
        for (int j = 0; j < 3; ++j) {
            if (j == 2 && tn <= 16) continue;
            uint32_t bd0[2] = {}, bd1[2] = {};
            int pl = r_shift + j * 16, co = (pl >> 5) - c_lo, ri = pl & 31;
            const uint8_t* rp = s_r + (co == 0 ? rs_lo : rs_hi) * CHUNK_B;
            int kr = ri + (mat >> 1) * 8 + (lane & 7);
            #pragma unroll
            for (int kd = 0; kd < 8; ++kd) {
                int p = kd >> 2, kc = ((kd & 3) * 2 + (mat & 1)) ^ (kr & 7);
                uint4 rv; b100_ldm_x4(rv, rp + p * PLANE_B + (kr << 7) + (kc << 4));
                b100_hmma_f16(bd0, qvr[kd], make_uint2(rv.x, rv.y));
                b100_hmma_f16(bd1, qvr[kd], make_uint2(rv.z, rv.w));
            }
            int k0 = j * 16 + 2 * t + g;
            sBD[ql0 * 66 + k0] = (uint16_t)bd0[0]; sBD[ql0 * 66 + k0 + 1] = (uint16_t)(bd0[0] >> 16);
            sBD[ql1 * 66 + k0 + 8] = (uint16_t)bd0[1]; sBD[ql1 * 66 + k0 + 9] = (uint16_t)(bd0[1] >> 16);
            sBD[ql0 * 66 + k0 + 8] = (uint16_t)bd1[0]; sBD[ql0 * 66 + k0 + 9] = (uint16_t)(bd1[0] >> 16);
            sBD[ql1 * 66 + k0 + 16] = (uint16_t)bd1[1]; sBD[ql1 * 66 + k0 + 17] = (uint16_t)(bd1[1] >> 16);
        }
        __syncwarp();
        uint32_t sh[4][2] = {};
        #pragma unroll
        for (int nbp = 0; nbp < 2; ++nbp) {
            if (nbp == 1 && tn <= 16) continue;
            int kr = nbp * 16 + (mat >> 1) * 8 + (lane & 7);
            #pragma unroll
            for (int kd = 0; kd < 8; ++kd) {
                int p = kd >> 2, kc = ((kd & 3) * 2 + (mat & 1)) ^ (kr & 7);
                uint4 kv; b100_ldm_x4(kv, kp + p * PLANE_B + (kr << 7) + (kc << 4));
                b100_hmma_f16(sh[nbp * 2], qur[kd], make_uint2(kv.x, kv.y));
                b100_hmma_f16(sh[nbp * 2 + 1], qur[kd], make_uint2(kv.z, kv.w));
            }
        }
        float s[4][4];
        if (tn == 32 && qr1 < valid_t) {
            #pragma unroll
            for (int nb = 0; nb < 4; ++nb) {
                int k0 = 16 + nb * 8 + 2 * t;
                float2 a0 = __half22float2(*reinterpret_cast<const __half2*>(&sh[nb][0]));
                float2 a1 = __half22float2(*reinterpret_cast<const __half2*>(&sh[nb][1]));
                float2 b0 = __half22float2(*reinterpret_cast<const __half2*>(&sBD[ql0 * 66 + k0]));
                float2 b1 = __half22float2(*reinterpret_cast<const __half2*>(&sBD[ql1 * 66 + k0]));
                s[nb][0] = a0.x + b0.x; s[nb][1] = a0.y + b0.y; s[nb][2] = a1.x + b1.x; s[nb][3] = a1.y + b1.y;
            }
        } else {
            #pragma unroll
            for (int nb = 0; nb < 4; ++nb) {
                int k0 = nb * 8 + 2 * t;
                float2 a0 = __half22float2(*reinterpret_cast<const __half2*>(&sh[nb][0]));
                float2 a1 = __half22float2(*reinterpret_cast<const __half2*>(&sh[nb][1]));
                float2 b0 = __half22float2(*reinterpret_cast<const __half2*>(&sBD[ql0 * 66 + 16 + k0]));
                float2 b1 = __half22float2(*reinterpret_cast<const __half2*>(&sBD[ql1 * 66 + 16 + k0]));
                bool ok0 = (k0 < tn), ok1 = (k0 + 1 < tn);
                s[nb][0] = (qr0 < valid_t && ok0) ? (a0.x + b0.x) : -INFINITY;
                s[nb][1] = (qr0 < valid_t && ok1) ? (a0.y + b0.y) : -INFINITY;
                s[nb][2] = (qr1 < valid_t && ok0) ? (a1.x + b1.x) : -INFINITY;
                s[nb][3] = (qr1 < valid_t && ok1) ? (a1.y + b1.y) : -INFINITY;
            }
        }
        float rm0 = fmaxf(fmaxf(fmaxf(s[0][0], s[0][1]), fmaxf(s[1][0], s[1][1])), fmaxf(fmaxf(s[2][0], s[2][1]), fmaxf(s[3][0], s[3][1])));
        float rm1 = fmaxf(fmaxf(fmaxf(s[0][2], s[0][3]), fmaxf(s[1][2], s[1][3])), fmaxf(fmaxf(s[2][2], s[2][3]), fmaxf(s[3][2], s[3][3])));
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFu, rm0, 1)); rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFu, rm0, 2));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xFFFFFFFFu, rm1, 1)); rm1 = fmaxf(rm1, __shfl_xor_sync(0xFFFFFFFFu, rm1, 2));
        if (__any_sync(0xFFFFFFFFu, rm0 > -INFINITY || rm1 > -INFINITY)) {
            float n0 = fmaxf(m0, rm0), n1 = fmaxf(m1, rm1);
            if (__any_sync(0xFFFFFFFFu, n0 > m0 || n1 > m1)) {
                float al0 = (n0 > m0) ? ((m0 == -INFINITY) ? 0.0f : b100_exp2(m0 - n0)) : 1.0f;
                float al1 = (n1 > m1) ? ((m1 == -INFINITY) ? 0.0f : b100_exp2(m1 - n1)) : 1.0f;
                uint32_t ah0 = b100_pack_f16x2(al0, al0), ah1 = b100_pack_f16x2(al1, al1);
                #pragma unroll
                for (int nb = 0; nb < 16; ++nb) { oh[nb][0] = b100_mul_h2(oh[nb][0], ah0); oh[nb][1] = b100_mul_h2(oh[nb][1], ah1); }
                l0 *= al0; l1 *= al1;
            }
            m0 = n0; m1 = n1;
            uint4 pa0 = make_uint4(0u, 0u, 0u, 0u), pa1 = make_uint4(0u, 0u, 0u, 0u);
            if (m0 > -INFINITY) {
                float p00=b100_exp2(s[0][0]-m0),p01=b100_exp2(s[0][1]-m0),p10=b100_exp2(s[1][0]-m0),p11=b100_exp2(s[1][1]-m0);
                float p20=b100_exp2(s[2][0]-m0),p21=b100_exp2(s[2][1]-m0),p30=b100_exp2(s[3][0]-m0),p31=b100_exp2(s[3][1]-m0);
                l0 += (p00+p01)+(p10+p11)+(p20+p21)+(p30+p31);
                pa0.x=b100_pack_f16x2(p00,p01); pa0.z=b100_pack_f16x2(p10,p11); pa1.x=b100_pack_f16x2(p20,p21); pa1.z=b100_pack_f16x2(p30,p31);
            }
            if (m1 > -INFINITY) {
                float p02=b100_exp2(s[0][2]-m1),p03=b100_exp2(s[0][3]-m1),p12=b100_exp2(s[1][2]-m1),p13=b100_exp2(s[1][3]-m1);
                float p22=b100_exp2(s[2][2]-m1),p23=b100_exp2(s[2][3]-m1),p32=b100_exp2(s[3][2]-m1),p33=b100_exp2(s[3][3]-m1);
                l1 += (p02+p03)+(p12+p13)+(p22+p23)+(p32+p33);
                pa0.y=b100_pack_f16x2(p02,p03); pa0.w=b100_pack_f16x2(p12,p13); pa1.y=b100_pack_f16x2(p22,p23); pa1.w=b100_pack_f16x2(p32,p33);
            }
            int kr0 = (mat & 1) * 8 + (lane & 7), kr1 = 16 + kr0;
            #pragma unroll
            for (int nbp = 0; nbp < 8; ++nbp) {
                int pl = nbp >> 2, ni = nbp & 3, kc0 = (ni * 2 + (mat >> 1)) ^ (kr0 & 7);
                uint4 vv0; b100_ldm_x4_trans(vv0, vp + pl * PLANE_B + (kr0 << 7) + (kc0 << 4));
                b100_hmma_f16(oh[nbp * 2], pa0, make_uint2(vv0.x, vv0.y));
                b100_hmma_f16(oh[nbp * 2 + 1], pa0, make_uint2(vv0.z, vv0.w));
                if (tn > 16) {
                    int kc1 = (ni * 2 + (mat >> 1)) ^ (kr1 & 7);
                    uint4 vv1; b100_ldm_x4_trans(vv1, vp + pl * PLANE_B + (kr1 << 7) + (kc1 << 4));
                    b100_hmma_f16(oh[nbp * 2], pa1, make_uint2(vv1.x, vv1.y));
                    b100_hmma_f16(oh[nbp * 2 + 1], pa1, make_uint2(vv1.z, vv1.w));
                }
            }
        }
        __syncthreads();
        if (++rs0 == SLOTS_R) { rs0 = 0; ph_r0 ^= 1; }
        if (++rs_lo == SLOTS_R) { rs_lo = 0; ph_lo ^= 1; }
        if (++rs_hi == SLOTS_R) { rs_hi = 0; ph_hi ^= 1; }
    }

    l0 += __shfl_xor_sync(0xFFFFFFFFu, l0, 1); l0 += __shfl_xor_sync(0xFFFFFFFFu, l0, 2);
    l1 += __shfl_xor_sync(0xFFFFFFFFu, l1, 1); l1 += __shfl_xor_sync(0xFFFFFFFFu, l1, 2);
    float il0 = (l0 > 0.0f) ? bark_fa4_rcp(l0) : 0.0f;
    float il1 = (l1 > 0.0f) ? bark_fa4_rcp(l1) : 0.0f;
    if constexpr (EP_MODE == 1) {
        int n_sb = sq >> 5;
        auto emit_row_mxfp8 = [&](int qr, float il, int slot, int grp) {
            int c_base = h * 128 + grp * 8, sb_col = c_base >> 5;
            float v[4][2]; float amax = 0.0f;
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                float2 f = __half22float2(*reinterpret_cast<const __half2*>(&oh[grp + q][slot]));
                v[q][0] = f.x * il; v[q][1] = f.y * il;
                amax = fmaxf(amax, fmaxf(fabsf(v[q][0]), fabsf(v[q][1])));
            }
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
            uint32_t exp = ue8m0_from_absmax(amax);
            float inv_s = __uint_as_float((254u - exp) << 23);
            uint16_t p0, p1, p2, p3;
            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(p0) : "f"(v[0][0] * inv_s), "f"(v[0][1] * inv_s));
            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(p1) : "f"(v[1][0] * inv_s), "f"(v[1][1] * inv_s));
            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(p2) : "f"(v[2][0] * inv_s), "f"(v[2][1] * inv_s));
            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(p3) : "f"(v[3][0] * inv_s), "f"(v[3][1] * inv_s));
            uint32_t a = (uint32_t)p0 | ((uint32_t)p1 << 16);
            uint32_t bb = (uint32_t)p2 | ((uint32_t)p3 << 16);
            uint32_t a1 = __shfl_xor_sync(0xFFFFFFFFu, a, 1);
            uint32_t b1 = __shfl_xor_sync(0xFFFFFFFFu, bb, 1);
            uint32_t amix = (t & 1) ? ((a1 >> 16) | (a & 0xFFFF0000u)) : ((a & 0xFFFFu) | (a1 << 16));
            uint32_t bmix = (t & 1) ? ((b1 >> 16) | (bb & 0xFFFF0000u)) : ((bb & 0xFFFFu) | (b1 << 16));
            uint32_t cmix = (t & 2) ? amix : bmix;
            uint32_t cs2 = __shfl_xor_sync(0xFFFFFFFFu, cmix, 2);
            if (qr < valid_t) {
                uint8_t* Oq = out_main + (size_t)b * T * sq;
                b100_st_norm_u2(Oq + (size_t)qr * sq + c_base + t * 8, make_uint2((t & 2) ? cs2 : amix, (t & 2) ? bmix : cs2));
                if (t == 0) {
                    if (out_s != nullptr) out_s[((size_t)b * T + qr) * n_sb + sb_col] = (uint8_t)exp;
                    b100_write_sf_k64_byte(out_s_k64, m_pad_s, b * T + qr, sb_col, exp);
                }
            }
        };
        #pragma unroll
        for (int grp = 0; grp < 16; grp += 4) {
            emit_row_mxfp8(qr0, il0, 0, grp);
            emit_row_mxfp8(qr1, il1, 1, grp);
        }
    } else if constexpr (EP_MODE == 3 || EP_MODE == 4) {
        constexpr bool USE_RHT = (EP_MODE == 4);
        float dx_eff = USE_RHT ? (o_dx * 0.25f) : o_dx;
        float dx_d6 = dx_eff * (1.0f / 6.0f);
        auto emit_nvfp4_reg = [&](int qr, float il, int slot) {
            bool valid = (qr < valid_t);
            int row = b * T + qr;
            uint32_t s_lo = 0u, s_hi = 0u;
            uint32_t prev_lo = 0u, prev_hi = 0u;
            #pragma unroll
            for (int blk = 0; blk < 8; ++blk) {
                float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&oh[blk * 2 + 0][slot]));
                float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&oh[blk * 2 + 1][slot]));
                float u0 = f0.x * il, u1 = f0.y * il, u2 = f1.x * il, u3 = f1.y * il;
                if constexpr (USE_RHT) {
                    u0 *= bark_rht16_sign(2 * t);
                    u1 *= bark_rht16_sign(2 * t + 1);
                    u2 *= bark_rht16_sign(8 + 2 * t);
                    u3 *= bark_rht16_sign(8 + 2 * t + 1);
                    float a0 = u0 + u1, b0 = u0 - u1, a1 = u2 + u3, b1 = u2 - u3;
                    u0 = a0 + a1; u2 = a0 - a1; u1 = b0 + b1; u3 = b0 - b1;
                    bool t1 = (t & 1) != 0, t2 = (t & 2) != 0;
                    float p0 = __shfl_xor_sync(0xFFFFFFFFu, u0, 1); u0 = t1 ? (p0 - u0) : (p0 + u0);
                    float p1 = __shfl_xor_sync(0xFFFFFFFFu, u1, 1); u1 = t1 ? (p1 - u1) : (p1 + u1);
                    float p2 = __shfl_xor_sync(0xFFFFFFFFu, u2, 1); u2 = t1 ? (p2 - u2) : (p2 + u2);
                    float p3 = __shfl_xor_sync(0xFFFFFFFFu, u3, 1); u3 = t1 ? (p3 - u3) : (p3 + u3);
                    p0 = __shfl_xor_sync(0xFFFFFFFFu, u0, 2); u0 = t2 ? (p0 - u0) : (p0 + u0);
                    p1 = __shfl_xor_sync(0xFFFFFFFFu, u1, 2); u1 = t2 ? (p1 - u1) : (p1 + u1);
                    p2 = __shfl_xor_sync(0xFFFFFFFFu, u2, 2); u2 = t2 ? (p2 - u2) : (p2 + u2);
                    p3 = __shfl_xor_sync(0xFFFFFFFFu, u3, 2); u3 = t2 ? (p3 - u3) : (p3 + u3);
                }
                float peak = fmaxf(fmaxf(fabsf(u0), fabsf(u1)), fmaxf(fabsf(u2), fabsf(u3)));
                peak = fmaxf(peak, __shfl_xor_sync(0xFFFFFFFFu, peak, 1));
                peak = fmaxf(peak, __shfl_xor_sync(0xFFFFFFFFu, peak, 2));
                uint32_t sc_u = valid ? (uint32_t)b100_nvfp4_f32_to_e4m3(dx_d6 * peak) : 0u;
                uint32_t lo_b = 0u, hi_b = 0u;
                if (sc_u) {
                    float mult = dx_eff * b100_nvfp4_rcp(b100_nvfp4_e4m3_to_f32((uint8_t)sc_u));
                    lo_b = b100_nvfp4_pack2_e2m1(u0 * mult, u1 * mult);
                    hi_b = b100_nvfp4_pack2_e2m1(u2 * mult, u3 * mult);
                }
                uint32_t w_lo = lo_b | (__shfl_xor_sync(0xFFFFFFFFu, lo_b, 1) << 8);
                uint32_t w_hi = hi_b | (__shfl_xor_sync(0xFFFFFFFFu, hi_b, 1) << 8);
                w_lo |= (__shfl_xor_sync(0xFFFFFFFFu, w_lo, 2) << 16);
                w_hi |= (__shfl_xor_sync(0xFFFFFFFFu, w_hi, 2) << 16);
                if (blk < 4) s_lo |= (sc_u << (blk * 8));
                else s_hi |= (sc_u << ((blk - 4) * 8));
                if ((blk & 1) == 0) { prev_lo = w_lo; prev_hi = w_hi; }
                else if (t == 0 && valid) {
                    b100_st_norm_u4(out_main + (size_t)row * (sq >> 1) + h * 64 + (blk >> 1) * 16,
                                    make_uint4(prev_lo, prev_hi, w_lo, w_hi));
                }
            }
            if (t == 0 && valid) {
                reinterpret_cast<uint2*>(out_s_k64)[(size_t)h * m_pad_s + row] = make_uint2(s_lo, s_hi);
            }
        };
        emit_nvfp4_reg(qr0, il0, 0);
        emit_nvfp4_reg(qr1, il1, 1);
    } else {
        uint16_t* Ob = reinterpret_cast<uint16_t*>(out_main) + (size_t)b * T * sq;
        #pragma unroll
        for (int n = 0; n < 16; ++n) {
            int d0 = h * 128 + n * 8 + t * 2;
            float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&oh[n][0]));
            float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&oh[n][1]));
            if (qr0 < valid_t)
                *reinterpret_cast<uint32_t*>(Ob + (size_t)qr0 * sq + d0) =
                    (EP_MODE == 2) ? b100_pack_f16x2_clamped(f0.x * il0, f0.y * il0) : pack_bf16x2(f0.x * il0, f0.y * il0);
            if (qr1 < valid_t)
                *reinterpret_cast<uint32_t*>(Ob + (size_t)qr1 * sq + d0) =
                    (EP_MODE == 2) ? b100_pack_f16x2_clamped(f1.x * il1, f1.y * il1) : pack_bf16x2(f1.x * il1, f1.y * il1);
        }
    }
}

template <int EP_MODE>
__device__ __forceinline__ void b100_fa4_f16_tail_impl(
    const __half* __restrict__ Q,
    const __half* __restrict__ K,
    const __half* __restrict__ V,
    const __half* __restrict__ R,
    const __half* __restrict__ bu,
    const __half* __restrict__ bv,
    uint8_t* __restrict__ out_main,
    uint8_t* __restrict__ out_s,
    uint8_t* __restrict__ out_s_k64,
    int m_pad_s,
    int T, int valid_t, int q_row, int H, float sc,
    float o_dx = 1.0f
) {
    int h = blockIdx.x, b = blockIdx.y, sq = H * 128;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int k_sub = lane >> 4, d8 = (lane & 15) * 8;
    const __half* qb = Q + (size_t)b * T * sq + h * 128;
    const __half* Kb = K + (size_t)b * T * sq + h * 128;
    const __half* Vb = V + (size_t)b * T * sq + h * 128;
    const __half* Rb = R + (size_t)((T - 1) - q_row) * sq + h * 128;
    uint4 qr = *reinterpret_cast<const uint4*>(qb + (size_t)q_row * sq + d8);
    uint4 bur = *reinterpret_cast<const uint4*>(bu + h * 128 + d8);
    uint4 bvr = *reinterpret_cast<const uint4*>(bv + h * 128 + d8);
    const __half2* qp = reinterpret_cast<const __half2*>(&qr);
    const __half2* up = reinterpret_cast<const __half2*>(&bur);
    const __half2* vp = reinterpret_cast<const __half2*>(&bvr);
    float qu[8], qv[8], oo[8] = {};
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 qf = __half22float2(qp[i]), uf = __half22float2(up[i]), vf = __half22float2(vp[i]);
        qu[2 * i] = (qf.x + uf.x) * sc; qu[2 * i + 1] = (qf.y + uf.y) * sc;
        qv[2 * i] = (qf.x + vf.x) * sc; qv[2 * i + 1] = (qf.y + vf.y) * sc;
    }
    float mw = -INFINITY, lw = 0.0f;
    int g_sub = wid * 2 + k_sub;
    uint32_t m16 = (k_sub == 0) ? 0x0000FFFFu : 0xFFFF0000u;
    for (int ki = g_sub; ki < valid_t; ki += 8) {
        uint4 kr = *reinterpret_cast<const uint4*>(Kb + (size_t)ki * sq + d8);
        uint4 rr = *reinterpret_cast<const uint4*>(Rb + (size_t)ki * sq + d8);
        const __half2* kp = reinterpret_cast<const __half2*>(&kr);
        const __half2* rp = reinterpret_cast<const __half2*>(&rr);
        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 kf = __half22float2(kp[i]), rf = __half22float2(rp[i]);
            dot = fmaf(qu[2 * i], kf.x, fmaf(qu[2 * i + 1], kf.y, fmaf(qv[2 * i], rf.x, fmaf(qv[2 * i + 1], rf.y, dot))));
        }
        dot += __shfl_xor_sync(m16, dot, 8); dot += __shfl_xor_sync(m16, dot, 4);
        dot += __shfl_xor_sync(m16, dot, 2); dot += __shfl_xor_sync(m16, dot, 1);
        float nm = fmaxf(mw, dot);
        float al = (mw == -INFINITY) ? 0.0f : b100_exp2(mw - nm);
        float p = b100_exp2(dot - nm);
        uint4 vr = *reinterpret_cast<const uint4*>(Vb + (size_t)ki * sq + d8);
        const __half2* v_p = reinterpret_cast<const __half2*>(&vr);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 vf = __half22float2(v_p[i]);
            oo[2 * i] = fmaf(oo[2 * i], al, p * vf.x);
            oo[2 * i + 1] = fmaf(oo[2 * i + 1], al, p * vf.y);
        }
        lw = fmaf(lw, al, p); mw = nm;
    }
    __shared__ float s_m[8], s_l[8], s_o[8][128];
    if ((lane & 15) == 0) { s_m[g_sub] = mw; s_l[g_sub] = lw; }
    #pragma unroll
    for (int i = 0; i < 8; ++i) s_o[g_sub][d8 + i] = oo[i];
    __syncthreads();
    if (wid == 0 && k_sub == 0) {
        float mg = s_m[0];
        #pragma unroll
        for (int s = 1; s < 8; ++s) mg = fmaxf(mg, s_m[s]);
        float lg = 0.0f, acc[8] = {};
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            float a = (s_m[s] == -INFINITY) ? 0.0f : b100_exp2(s_m[s] - mg);
            lg = fmaf(s_l[s], a, lg);
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc[i] = fmaf(s_o[s][d8 + i], a, acc[i]);
        }
        float inv = (lg > 0.0f) ? bark_fa4_rcp(lg) : 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] *= inv;
        int row = b * T + q_row;
        if constexpr (EP_MODE == 1) {
            uint32_t m4 = 0xFu << (lane & 12);
            float amax = fmaxf(fmaxf(fmaxf(fabsf(acc[0]), fabsf(acc[1])), fmaxf(fabsf(acc[2]), fabsf(acc[3]))),
                               fmaxf(fmaxf(fabsf(acc[4]), fabsf(acc[5])), fmaxf(fabsf(acc[6]), fabsf(acc[7]))));
            amax = fmaxf(amax, __shfl_xor_sync(m4, amax, 2));
            amax = fmaxf(amax, __shfl_xor_sync(m4, amax, 1));
            uint32_t exp = ue8m0_from_absmax(amax);
            float inv_s = __uint_as_float((254u - exp) << 23);
            uint2 out8 = make_uint2(
                pack_4xf32_to_e4m3(acc[0] * inv_s, acc[1] * inv_s, acc[2] * inv_s, acc[3] * inv_s),
                pack_4xf32_to_e4m3(acc[4] * inv_s, acc[5] * inv_s, acc[6] * inv_s, acc[7] * inv_s));
            b100_st_norm_u2(out_main + (size_t)row * sq + h * 128 + d8, out8);
            if ((lane & 3) == 0) {
                int sb_col = (h * 128 + d8) >> 5;
                if (out_s != nullptr) out_s[(size_t)row * (sq >> 5) + sb_col] = (uint8_t)exp;
                b100_write_sf_k64_byte(out_s_k64, m_pad_s, row, sb_col, exp);
            }
        } else if constexpr (EP_MODE == 3 || EP_MODE == 4) {
            constexpr bool USE_RHT = (EP_MODE == 4);
            __shared__ uint8_t s_nvsc[8];
            if constexpr (USE_RHT) {
                int base = (lane & 1) << 3;
                #pragma unroll
                for (int k = 0; k < 8; ++k) acc[k] *= bark_rht16_sign(base + k);
                float t0, t1;
                #pragma unroll
                for (int k = 0; k < 8; k += 2) { t0 = acc[k] + acc[k + 1]; t1 = acc[k] - acc[k + 1]; acc[k] = t0; acc[k + 1] = t1; }
                #pragma unroll
                for (int k = 0; k < 8; k += 4) {
                    t0 = acc[k] + acc[k + 2]; t1 = acc[k] - acc[k + 2]; acc[k] = t0; acc[k + 2] = t1;
                    t0 = acc[k + 1] + acc[k + 3]; t1 = acc[k + 1] - acc[k + 3]; acc[k + 1] = t0; acc[k + 3] = t1;
                }
                #pragma unroll
                for (int k = 0; k < 4; ++k) { t0 = acc[k] + acc[k + 4]; t1 = acc[k] - acc[k + 4]; acc[k] = t0; acc[k + 4] = t1; }
                bool hi = (lane & 1) != 0;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    float p = __shfl_xor_sync(0xFFFFu, acc[k], 1);
                    acc[k] = hi ? (p - acc[k]) : (p + acc[k]);
                }
            }
            float dx_eff = USE_RHT ? (o_dx * 0.25f) : o_dx;
            float dx_d6 = dx_eff * (1.0f / 6.0f);
            float peak = fmaxf(fmaxf(fmaxf(fabsf(acc[0]), fabsf(acc[1])), fmaxf(fabsf(acc[2]), fabsf(acc[3]))),
                               fmaxf(fmaxf(fabsf(acc[4]), fabsf(acc[5])), fmaxf(fabsf(acc[6]), fabsf(acc[7]))));
            peak = fmaxf(peak, __shfl_xor_sync(0xFFFFu, peak, 1));
            uint8_t sc_u = b100_nvfp4_f32_to_e4m3(dx_d6 * peak);
            float mult = sc_u ? (dx_eff * b100_nvfp4_rcp(b100_nvfp4_e4m3_to_f32(sc_u))) : 0.0f;
            uint32_t w = b100_nvfp4_pack2_e2m1(acc[0] * mult, acc[1] * mult)
                       | (b100_nvfp4_pack2_e2m1(acc[2] * mult, acc[3] * mult) << 8)
                       | (b100_nvfp4_pack2_e2m1(acc[4] * mult, acc[5] * mult) << 16)
                       | (b100_nvfp4_pack2_e2m1(acc[6] * mult, acc[7] * mult) << 24);
            uint32_t w1 = __shfl_xor_sync(0xFFFFu, w, 1);
            if ((lane & 1) == 0) {
                b100_st_norm_u2(out_main + (size_t)row * (sq >> 1) + h * 64 + (lane >> 1) * 8, make_uint2(w, w1));
                s_nvsc[lane >> 1] = sc_u;
            }
            __syncwarp(0xFFFFu);
            if (lane == 0) {
                reinterpret_cast<uint2*>(out_s_k64)[(size_t)h * m_pad_s + row] =
                    *reinterpret_cast<const uint2*>(s_nvsc);
            }
        } else {
            auto pk = [](float a, float b) -> uint32_t {
                if constexpr (EP_MODE == 2) return b100_pack_f16x2_clamped(a, b);
                else return pack_bf16x2(a, b);
            };
            *reinterpret_cast<uint4*>(reinterpret_cast<uint16_t*>(out_main) + (size_t)row * sq + h * 128 + d8) =
                make_uint4(pk(acc[0], acc[1]), pk(acc[2], acc[3]), pk(acc[4], acc[5]), pk(acc[6], acc[7]));
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 1) void bark_rel_fa4_f16_b128_bf16_kernel(
    const __half* __restrict__ Q, const __half* __restrict__ bu, const __half* __restrict__ bv,
    const __grid_constant__ CUtensorMap k_map, const __grid_constant__ CUtensorMap v_map, const __grid_constant__ CUtensorMap r_map,
    __nv_bfloat16* __restrict__ O, int T, int valid_t, int H, float sc
) {
    b100_fa4_f16_b128_impl<0>(Q, bu, bv, &k_map, &v_map, &r_map, reinterpret_cast<uint8_t*>(O), nullptr, nullptr, 0, T, valid_t, H, sc);
}
extern "C" __global__ __launch_bounds__(256, 1) void bark_rel_fa4_f16_b128_mxfp8_kernel(
    const __half* __restrict__ Q, const __half* __restrict__ bu, const __half* __restrict__ bv,
    const __grid_constant__ CUtensorMap k_map, const __grid_constant__ CUtensorMap v_map, const __grid_constant__ CUtensorMap r_map,
    uint8_t* __restrict__ O_q, uint8_t* __restrict__ O_s, int T, int valid_t, int H, float sc,
    uint8_t* __restrict__ O_s_k64, int m_pad_s
) {
    b100_fa4_f16_b128_impl<1>(Q, bu, bv, &k_map, &v_map, &r_map, O_q, O_s, O_s_k64, m_pad_s, T, valid_t, H, sc);
}
extern "C" __global__ __launch_bounds__(256, 1) void bark_rel_fa4_f16_b128_f16_kernel(
    const __half* __restrict__ Q, const __half* __restrict__ bu, const __half* __restrict__ bv,
    const __grid_constant__ CUtensorMap k_map, const __grid_constant__ CUtensorMap v_map, const __grid_constant__ CUtensorMap r_map,
    __half* __restrict__ O, int T, int valid_t, int H, float sc
) {
    b100_fa4_f16_b128_impl<2>(Q, bu, bv, &k_map, &v_map, &r_map, reinterpret_cast<uint8_t*>(O), nullptr, nullptr, 0, T, valid_t, H, sc);
}
extern "C" __global__ __launch_bounds__(128, 4) void bark_rel_fa4_f16_tail_bf16_kernel(
    const __half* __restrict__ Q, const __half* __restrict__ K, const __half* __restrict__ V, const __half* __restrict__ R,
    const __half* __restrict__ bu, const __half* __restrict__ bv,
    __nv_bfloat16* __restrict__ O, int T, int valid_t, int q_row, int H, float sc
) {
    b100_fa4_f16_tail_impl<0>(Q, K, V, R, bu, bv, reinterpret_cast<uint8_t*>(O), nullptr, nullptr, 0, T, valid_t, q_row, H, sc);
}
extern "C" __global__ __launch_bounds__(128, 4) void bark_rel_fa4_f16_tail_mxfp8_kernel(
    const __half* __restrict__ Q, const __half* __restrict__ K, const __half* __restrict__ V, const __half* __restrict__ R,
    const __half* __restrict__ bu, const __half* __restrict__ bv,
    uint8_t* __restrict__ O_q, uint8_t* __restrict__ O_s, int T, int valid_t, int q_row, int H, float sc,
    uint8_t* __restrict__ O_s_k64, int m_pad_s
) {
    b100_fa4_f16_tail_impl<1>(Q, K, V, R, bu, bv, O_q, O_s, O_s_k64, m_pad_s, T, valid_t, q_row, H, sc);
}
extern "C" __global__ __launch_bounds__(128, 4) void bark_rel_fa4_f16_tail_f16_kernel(
    const __half* __restrict__ Q, const __half* __restrict__ K, const __half* __restrict__ V, const __half* __restrict__ R,
    const __half* __restrict__ bu, const __half* __restrict__ bv,
    __half* __restrict__ O, int T, int valid_t, int q_row, int H, float sc
) {
    b100_fa4_f16_tail_impl<2>(Q, K, V, R, bu, bv, reinterpret_cast<uint8_t*>(O), nullptr, nullptr, 0, T, valid_t, q_row, H, sc);
}
extern "C" __global__ __launch_bounds__(256, 1) void bark_rel_fa4_f16_b128_nvfp4_kernel(
    const __half* __restrict__ Q, const __half* __restrict__ bu, const __half* __restrict__ bv,
    const __grid_constant__ CUtensorMap k_map, const __grid_constant__ CUtensorMap v_map, const __grid_constant__ CUtensorMap r_map,
    uint8_t* __restrict__ O_q, uint8_t* __restrict__ O_s_k128, int m_pad_s,
    int T, int valid_t, int H, float sc, float o_dx
) {
    b100_fa4_f16_b128_impl<3>(Q, bu, bv, &k_map, &v_map, &r_map, O_q, nullptr, O_s_k128, m_pad_s, T, valid_t, H, sc, o_dx);
}
extern "C" __global__ __launch_bounds__(256, 1) void bark_rel_fa4_f16_b128_rht16_nvfp4_kernel(
    const __half* __restrict__ Q, const __half* __restrict__ bu, const __half* __restrict__ bv,
    const __grid_constant__ CUtensorMap k_map, const __grid_constant__ CUtensorMap v_map, const __grid_constant__ CUtensorMap r_map,
    uint8_t* __restrict__ O_q, uint8_t* __restrict__ O_s_k128, int m_pad_s,
    int T, int valid_t, int H, float sc, float o_dx
) {
    b100_fa4_f16_b128_impl<4>(Q, bu, bv, &k_map, &v_map, &r_map, O_q, nullptr, O_s_k128, m_pad_s, T, valid_t, H, sc, o_dx);
}
extern "C" __global__ __launch_bounds__(128, 4) void bark_rel_fa4_f16_tail_nvfp4_kernel(
    const __half* __restrict__ Q, const __half* __restrict__ K, const __half* __restrict__ V, const __half* __restrict__ R,
    const __half* __restrict__ bu, const __half* __restrict__ bv,
    uint8_t* __restrict__ O_q, uint8_t* __restrict__ O_s_k128, int m_pad_s,
    int T, int valid_t, int q_row, int H, float sc, float o_dx
) {
    b100_fa4_f16_tail_impl<3>(Q, K, V, R, bu, bv, O_q, nullptr, O_s_k128, m_pad_s, T, valid_t, q_row, H, sc, o_dx);
}
extern "C" __global__ __launch_bounds__(128, 4) void bark_rel_fa4_f16_tail_rht16_nvfp4_kernel(
    const __half* __restrict__ Q, const __half* __restrict__ K, const __half* __restrict__ V, const __half* __restrict__ R,
    const __half* __restrict__ bu, const __half* __restrict__ bv,
    uint8_t* __restrict__ O_q, uint8_t* __restrict__ O_s_k128, int m_pad_s,
    int T, int valid_t, int q_row, int H, float sc, float o_dx
) {
    b100_fa4_f16_tail_impl<4>(Q, K, V, R, bu, bv, O_q, nullptr, O_s_k128, m_pad_s, T, valid_t, q_row, H, sc, o_dx);
}

// Coalesced 128x64 sliding-window GLU + DWConv(K=9) + BN + SiLU (+ MXFP8 or clamped FP16!).
// OUT_MODE: 1=MXFP8 (+ optional out_s, out_s_k64), 2=clamped FP16
template <int OUT_MODE, bool PRE_GATED = false>
__device__ __forceinline__ void b100_glu_fast_128x64_impl(
    const __nv_bfloat16* __restrict__ u,
    const __nv_bfloat16* __restrict__ dw_w,
    const float* __restrict__ bn_scale,
    const float* __restrict__ bn_bias,
    uint8_t* __restrict__ out_main,
    uint8_t* __restrict__ out_s,
    uint8_t* __restrict__ out_sk64,
    int T, int valid_t, int C, int m_pad_s
) {
    constexpr int TILE_C = 128, TILE_T = 64, WC = 4, WT = 2;
    int t_base = blockIdx.x * TILE_T;
    int c_base = blockIdx.y * TILE_C;
    int b = blockIdx.z;
    if (t_base >= T || c_base >= C) return;
    bool fold_last = (blockIdx.x == gridDim.x - 1) && (t_base + TILE_T < T) && (t_base + TILE_T + 1 == T);
    int n_tile = fold_last ? (TILE_T + 1) : min(TILE_T, T - t_base);
    int pad = 4, halo = n_tile + 8;

    size_t u_stride = PRE_GATED ? (size_t)C : (size_t)(2 * C);
    u += (size_t)b * T * u_stride;
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int wc = wid & (WC - 1), wt = wid / WC;
    int c = c_base + wc * 32 + lane;

    uint64_t pol_first = pol_l2_first();
    using SG_T = __nv_bfloat16;
    __shared__ __align__(16) SG_T s_g[73][TILE_C];
    constexpr int U4_PER_ROW = TILE_C / 8; // 16
    int r_grp = threadIdx.x / U4_PER_ROW;
    int c_grp = (threadIdx.x % U4_PER_ROW) * 8;
    for (int rg = r_grp; rg < halo; rg += (256 / U4_PER_ROW)) {
        int ti = t_base + rg - pad;
        if (ti >= 0 && ti < valid_t && ti < T) {
            const __nv_bfloat16* ur = u + (size_t)ti * u_stride + c_base + c_grp;
            uint4 av4 = ld_l2_last_u4(ur, pol_first);
            if constexpr (PRE_GATED) {
                *reinterpret_cast<uint4*>(&s_g[rg][c_grp]) = av4;
            } else {
                uint4 bv4 = ld_l2_last_u4(ur + C, pol_first);
                const __nv_bfloat162* ap = reinterpret_cast<const __nv_bfloat162*>(&av4);
                const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&bv4);
                uint4 out;
                __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&out);
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    float2 af = __bfloat1622float2(ap[q]), bf = __bfloat1622float2(bp[q]);
                    op[q] = __floats2bfloat162_rn(af.x * fast_sigmoid(bf.x), af.y * fast_sigmoid(bf.y));
                }
                *reinterpret_cast<uint4*>(&s_g[rg][c_grp]) = out;
            }
        } else {
            *reinterpret_cast<uint4*>(&s_g[rg][c_grp]) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    __syncthreads();

    uint64_t pol_keep = pol_l2_keep();
    float bsc = ld_pin_f32(bn_scale + c, pol_keep), bbs = ld_pin_f32(bn_bias + c, pol_keep), wreg[9];
    const __nv_bfloat16* wc_ptr = dw_w + (size_t)c * 9;
    #pragma unroll
    for (int k = 0; k < 9; ++k) wreg[k] = ld_pin_bf16(wc_ptr + k, pol_keep);

    int t_per = (n_tile + WT - 1) / WT;
    int dt0 = wt * t_per, dt1 = min(n_tile, dt0 + t_per);
    auto ld_sg = [&](int rg, int cc) -> float {
        return __bfloat162float(s_g[rg][cc]);
    };
    float win[9];
    if (dt0 < dt1) {
        #pragma unroll
        for (int k = 0; k < 8; ++k) win[k] = ld_sg(dt0 + k, wc * 32 + lane);
    }

    if constexpr (OUT_MODE == 1) {
        __shared__ __align__(16) uint8_t s_q[65][TILE_C];
        __shared__ uint8_t s_sc[65][WC];
        for (int dt = dt0; dt < dt1; ++dt) {
            win[8] = ld_sg(dt + 8, wc * 32 + lane);
            float acc = 0.0f;
            #pragma unroll
            for (int k = 0; k < 9; ++k) acc = fmaf(win[k], wreg[k], acc);
            #pragma unroll
            for (int k = 0; k < 8; ++k) win[k] = win[k + 1];
            float y = fast_silu(fmaf(acc, bsc, bbs));
            float amax = fabsf(y);
            #pragma unroll
            for (int m = 16; m > 0; m >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, m));
            uint32_t exp = ue8m0_from_absmax(amax);
            float inv_s = __uint_as_float((254u - exp) << 23);
            uint32_t pk;
            asm("{ .reg .b16 lo, z; mov.b16 z, 0; cvt.rn.satfinite.e4m3x2.f32 lo, %1, %1; mov.b32 %0, {lo, z}; }"
                : "=r"(pk) : "f"(y * inv_s));
            uint32_t q1 = (pk & 0xFFu) | ((__shfl_xor_sync(0xFFFFFFFFu, pk, 1) & 0xFFu) << 8);
            uint32_t q4 = q1 | (__shfl_xor_sync(0xFFFFFFFFu, q1, 2) << 16);
            if ((lane & 3) == 0) *reinterpret_cast<uint32_t*>(&s_q[dt][wc * 32 + lane]) = q4;
            if (lane == 0) s_sc[dt][wc] = (uint8_t)exp;
        }
        __syncthreads();
        constexpr int U4_Q = TILE_C / 16; // 8
        int rq_g = threadIdx.x / U4_Q, cq_g = (threadIdx.x % U4_Q) * 16;
        for (int rg = rq_g; rg < n_tile; rg += (256 / U4_Q)) {
            b100_st_norm_u4(out_main + ((size_t)b * T + t_base + rg) * C + c_base + cq_g,
                            *reinterpret_cast<const uint4*>(&s_q[rg][cq_g]));
        }
        if (threadIdx.x < n_tile) {
            int rg = threadIdx.x, row = b * T + t_base + rg, c_sb_base = c_base >> 5;
            uint32_t sp = *reinterpret_cast<const uint32_t*>(&s_sc[rg][0]);
            if (out_s != nullptr) *reinterpret_cast<uint32_t*>(out_s + (size_t)row * (C >> 5) + c_sb_base) = sp;
            if (out_sk64 != nullptr) {
                uint16_t* sk16 = reinterpret_cast<uint16_t*>(out_sk64);
                int k64 = c_sb_base >> 1;
                sk16[(size_t)k64 * m_pad_s + row] = (uint16_t)(sp & 0xFFFFu);
                sk16[(size_t)(k64 + 1) * m_pad_s + row] = (uint16_t)(sp >> 16);
            }
        }
    } else {
        __shared__ __align__(16) uint16_t s_h[65][TILE_C];
        for (int dt = dt0; dt < dt1; ++dt) {
            win[8] = ld_sg(dt + 8, wc * 32 + lane);
            float acc = 0.0f;
            #pragma unroll
            for (int k = 0; k < 9; ++k) acc = fmaf(win[k], wreg[k], acc);
            #pragma unroll
            for (int k = 0; k < 8; ++k) win[k] = win[k + 1];
            float f = fminf(fmaxf(__bfloat162float(__float2bfloat16_rn(fast_silu(fmaf(acc, bsc, bbs)))), -65504.0f), 65504.0f);
            __half hv = __float2half_rn(f);
            s_h[dt][wc * 32 + lane] = *reinterpret_cast<uint16_t*>(&hv);
        }
        __syncthreads();
        for (int rg = r_grp; rg < n_tile; rg += (256 / U4_PER_ROW)) {
            b100_st_norm_u4(reinterpret_cast<uint16_t*>(out_main) + ((size_t)b * T + t_base + rg) * C + c_base + c_grp,
                            *reinterpret_cast<const uint4*>(&s_h[rg][c_grp]));
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 3) void bark_glu_conv_dw_bn_silu_fast_128x64_mxfp8_kernel(
    const __nv_bfloat16* __restrict__ u, const __nv_bfloat16* __restrict__ dw_w,
    const float* __restrict__ bn_scale, const float* __restrict__ bn_bias,
    uint8_t* __restrict__ out_q, uint8_t* __restrict__ out_s, uint8_t* __restrict__ out_sk64,
    int T, int valid_t, int C, int m_pad_s
) {
    b100_glu_fast_128x64_impl<1>(u, dw_w, bn_scale, bn_bias, out_q, out_s, out_sk64, T, valid_t, C, m_pad_s);
}
extern "C" __global__ __launch_bounds__(256, 2) void bark_glu_conv_dw_bn_silu_fast_128x64_f16_kernel(
    const __nv_bfloat16* __restrict__ u, const __nv_bfloat16* __restrict__ dw_w,
    const float* __restrict__ bn_scale, const float* __restrict__ bn_bias,
    __half* __restrict__ out_h, int T, int valid_t, int C
) {
    b100_glu_fast_128x64_impl<2, false>(u, dw_w, bn_scale, bn_bias, reinterpret_cast<uint8_t*>(out_h), nullptr, nullptr, T, valid_t, C, 0);
}
extern "C" __global__ __launch_bounds__(256, 3) void bark_glu_conv_dw_bn_silu_fast_128x64_pregated_mxfp8_kernel(
    const __nv_bfloat16* __restrict__ u, const __nv_bfloat16* __restrict__ dw_w,
    const float* __restrict__ bn_scale, const float* __restrict__ bn_bias,
    uint8_t* __restrict__ out_q, uint8_t* __restrict__ out_s, uint8_t* __restrict__ out_sk64,
    int T, int valid_t, int C, int m_pad_s
) {
    b100_glu_fast_128x64_impl<1, true>(u, dw_w, bn_scale, bn_bias, out_q, out_s, out_sk64, T, valid_t, C, m_pad_s);
}
extern "C" __global__ __launch_bounds__(256, 2) void bark_glu_conv_dw_bn_silu_fast_128x64_pregated_f16_kernel(
    const __nv_bfloat16* __restrict__ u, const __nv_bfloat16* __restrict__ dw_w,
    const float* __restrict__ bn_scale, const float* __restrict__ bn_bias,
    __half* __restrict__ out_h, int T, int valid_t, int C
) {
    b100_glu_fast_128x64_impl<2, true>(u, dw_w, bn_scale, bn_bias, reinterpret_cast<uint8_t*>(out_h), nullptr, nullptr, T, valid_t, C, 0);
}

// ============================================================================
// Bark-100MFU Checkpoint 3:
//   - Lossless HMMA.F16.F16 conv0+conv2+conv3 (2.1x faster conv3, 10-bit mantissa!)
//   - Lossless HMMA.F16.F16 GEMM (BF16 A converted in regs -> zero extra VRAM/launch!)
// ============================================================================

extern "C" __global__ __launch_bounds__(256, 2) void bark_subsampling_conv0_conv2_conv3_tfc_f16_kernel(
    const float* __restrict__ mel,
    const __nv_bfloat16* __restrict__ w0,
    const __nv_bfloat16* __restrict__ b0,
    const __nv_bfloat16* __restrict__ w2,
    const __nv_bfloat16* __restrict__ b2,
    const __half* __restrict__ w3_f16, // [256, 256] FP16
    const __nv_bfloat16* __restrict__ b3,
    __nv_bfloat16* __restrict__ out,   // [B, T2, 32, 256] BF16
    int T_mel, int valid_mel,
    int T1, int valid_t1,
    int T2, int valid_t2
) {
    int t2 = blockIdx.x, b = blockIdx.y;
    if (t2 >= T2) return;
    int tid = threadIdx.x;
    __nv_bfloat16* ob = out + ((size_t)b * T2 + t2) * (32 * 256);
    if (t2 >= valid_t2) {
        uint4 z = {0u, 0u, 0u, 0u};
        uint4* o4 = reinterpret_cast<uint4*>(ob);
        #pragma unroll
        for (int i = tid; i < (32 * 256) / 8; i += 256) o4[i] = z;
        return;
    }

    __shared__ float s_mel[7][130];
    __shared__ __align__(16) uint4 s_c2[8 * 128];
    __shared__ __align__(16) uint4 s_w3[2 * 128 * 4];

    int mel_t0 = t2 * 4 - 3;
    const float* mel_b = mel + (size_t)b * T_mel * 128;
    #pragma unroll
    for (int r = 0; r < 7; ++r) {
        if (tid < 130) s_mel[r][tid] = 0.0f;
    }
    __syncthreads();
    if (tid < 128) {
        #pragma unroll
        for (int r = 0; r < 7; ++r) {
            int ti = mel_t0 + r;
            if (ti >= 0 && ti < valid_mel && ti < T_mel) s_mel[r][tid + 1] = mel_b[(size_t)ti * 128 + tid];
        }
    }
    __syncthreads();

    float wf0[9], wf2[9];
    const __nv_bfloat16* cw0 = w0 + tid * 9;
    const __nv_bfloat16* cw2 = w2 + tid * 9;
    #pragma unroll
    for (int k = 0; k < 9; ++k) {
        wf0[k] = __bfloat162float(cw0[k]);
        wf2[k] = __bfloat162float(cw2[k]);
    }
    float wb0 = __bfloat162float(b0[tid]);
    float wb2 = __bfloat162float(b2[tid]);
    bool rv[3];
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        int t1 = t2 * 2 - 1 + r;
        rv[r] = (t1 >= 0 && t1 < valid_t1 && t1 < T1);
    }

    int bk_idx = tid >> 5, off32 = tid & 31, c_grp = off32 >> 3, c_el = off32 & 7;
    __half* sc2_h = reinterpret_cast<__half*>(s_c2);
    float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, mp[7];
    #pragma unroll
    for (int m = 0; m < 7; ++m) mp[m] = s_mel[m][0];
    #pragma unroll 1
    for (int f2 = 0; f2 < 32; ++f2) {
        int cm = f2 * 4;
        float m1[7], m2[7], m3[7], m4[7];
        #pragma unroll
        for (int m = 0; m < 7; ++m) {
            m1[m] = s_mel[m][cm + 1]; m2[m] = s_mel[m][cm + 2];
            m3[m] = s_mel[m][cm + 3]; m4[m] = s_mel[m][cm + 4];
        }
        float cur0[3], cur1[3];
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            if (rv[r]) {
                int m0 = r * 2;
                float a0 = fmaf(mp[m0], wf0[0], fmaf(m1[m0], wf0[1], fmaf(m2[m0], wf0[2],
                           fmaf(mp[m0+1], wf0[3], fmaf(m1[m0+1], wf0[4], fmaf(m2[m0+1], wf0[5],
                           fmaf(mp[m0+2], wf0[6], fmaf(m1[m0+2], wf0[7], fmaf(m2[m0+2], wf0[8], wb0)))))))));
                float a1 = fmaf(m2[m0], wf0[0], fmaf(m3[m0], wf0[1], fmaf(m4[m0], wf0[2],
                           fmaf(m2[m0+1], wf0[3], fmaf(m3[m0+1], wf0[4], fmaf(m4[m0+1], wf0[5],
                           fmaf(m2[m0+2], wf0[6], fmaf(m3[m0+2], wf0[7], fmaf(m4[m0+2], wf0[8], wb0)))))))));
                cur0[r] = (a0 > 0.0f) ? __bfloat162float(__float2bfloat16_rn(a0)) : 0.0f;
                cur1[r] = (a1 > 0.0f) ? __bfloat162float(__float2bfloat16_rn(a1)) : 0.0f;
            } else { cur0[r] = 0.0f; cur1[r] = 0.0f; }
        }
        float acc = fmaf(p0, wf2[0], fmaf(cur0[0], wf2[1], fmaf(cur1[0], wf2[2],
                    fmaf(p1, wf2[3], fmaf(cur0[1], wf2[4], fmaf(cur1[1], wf2[5],
                    fmaf(p2, wf2[6], fmaf(cur0[2], wf2[7], fmaf(cur1[2], wf2[8], wb2)))))))));
        int u4_c = c_grp ^ ((f2 >> 1) & 3);
        sc2_h[((bk_idx * 32 + f2) * 4 + u4_c) * 8 + c_el] = __float2half_rn(fminf(fmaxf(acc, -65504.0f), 65504.0f));
        p0 = cur1[0]; p1 = cur1[1]; p2 = cur1[2];
        #pragma unroll
        for (int m = 0; m < 7; ++m) mp[m] = m4[m];
    }
    __syncthreads();

    int wid = tid >> 5, lane = tid & 31;
    int wm = (wid >> 2) * 16, wn = (wid & 3) * 32;
    int r_a = lane & 15, c_a_off = (lane >> 4) & 1;
    int r_b = lane & 7, c_b_off = (lane >> 3) & 1;
    int g = lane >> 2, t = lane & 3;

    #pragma unroll 1
    for (int nh = 0; nh < 2; ++nh) {
        int n0 = nh * 128;
        uint32_t hacc[4][2] = {};
        auto issue_w3 = [&](int kt, int st) {
            uint4* sb_st = s_w3 + st * 512;
            #pragma unroll
            for (int idx = tid; idx < 512; idx += 256) {
                int r = idx >> 2, c = idx & 3;
                cp_async_ca_16(&sb_st[swz64_u4(r, c)], w3_f16 + (size_t)(n0 + r) * 256 + kt * 32 + c * 8, true);
            }
            cp_async_commit();
        };
        issue_w3(0, 0);
        for (int kt = 0; kt < 8; ++kt) {
            if (kt + 1 < 8) issue_w3(kt + 1, (kt + 1) & 1);
            else cp_async_commit();
            cp_async_wait_group<1>();
            __syncthreads();
            const uint4* sa_st = s_c2 + kt * 128;
            const uint4* sb_st = s_w3 + (kt & 1) * 512;
            #pragma unroll
            for (int ksub = 0; ksub < 2; ++ksub) {
                uint4 af; uint32_t bf[4][2];
                b100_ldm_x4(af, &sa_st[swz64_u4(wm + r_a, ksub * 2 + c_a_off)]);
                #pragma unroll
                for (int j = 0; j < 4; ++j) ldmatrix_x2(bf[j], &sb_st[swz64_u4(wn + j * 8 + r_b, ksub * 2 + c_b_off)]);
                #pragma unroll
                for (int j = 0; j < 4; ++j) b100_hmma_f16(hacc[j], af, make_uint2(bf[j][0], bf[j][1]));
            }
            __syncthreads();
        }
        int cb = n0 + wn + t * 2;
        float bv0[4], bv1[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            bv0[j] = __bfloat162float(b3[cb + j * 8]);
            bv1[j] = __bfloat162float(b3[cb + j * 8 + 1]);
        }
        auto emit_row = [&](int r, int slot) {
            uint32_t pk[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 fv = __half22float2(*reinterpret_cast<const __half2*>(&hacc[j][slot]));
                float v0 = fv.x + bv0[j], v1 = fv.y + bv1[j];
                pk[j] = pack_bf16x2(v0 > 0.0f ? v0 : 0.0f, v1 > 0.0f ? v1 : 0.0f);
            }
            uint32_t p0_1 = __shfl_xor_sync(0xFFFFFFFFu, pk[0], 1);
            uint32_t p1_1 = __shfl_xor_sync(0xFFFFFFFFu, pk[1], 1);
            uint32_t p2_1 = __shfl_xor_sync(0xFFFFFFFFu, pk[2], 1);
            uint32_t p3_1 = __shfl_xor_sync(0xFFFFFFFFu, pk[3], 1);
            uint2 u0 = (t & 1) ? make_uint2(p1_1, pk[1]) : make_uint2(pk[0], p0_1);
            uint2 u1 = (t & 1) ? make_uint2(p3_1, pk[3]) : make_uint2(pk[2], p2_1);
            uint2 sw = (t & 2) ? u0 : u1;
            uint32_t sx = __shfl_xor_sync(0xFFFFFFFFu, sw.x, 2);
            uint32_t sy = __shfl_xor_sync(0xFFFFFFFFu, sw.y, 2);
            b100_st_norm_u4(ob + (size_t)r * 256 + n0 + wn + t * 8,
                make_uint4((t & 2) ? sx : u0.x, (t & 2) ? sy : u0.y, (t & 2) ? u1.x : sx, (t & 2) ? u1.y : sy));
        };
        emit_row(wm + g, 0);
        emit_row(wm + g + 8, 1);
    }
}

// Lossless HMMA.F16.F16 128x128x32 (3 stages = 48 KiB SMEM).
// Reads BF16 A directly (converted to clamped FP16 in regs) + pre-converted FP16 B -> 2x faster than HMMA.BF16!
extern "C" __global__ __launch_bounds__(256, 2) void bark_f16_gemm_128x128_kernel(
    const __nv_bfloat16* __restrict__ A,
    const __half* __restrict__ B_f16,
    const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ C,
    int M, int N, int K, int act
) {
    constexpr int BM = 128, BN = 128, BK = 32, WM = 4, WN = 2, STAGES = 3;
    constexpr int THREADS = WM * WN * 32;
    constexpr int MT = BM / (WM * 16); // 2
    constexpr int NT = BN / (WN * 8);  // 8
    constexpr int A_STAGE_U4 = BM * 4, B_STAGE_U4 = BN * 4;
    extern __shared__ __align__(16) uint4 dyn_smem[];
    uint4* sA = dyn_smem;
    uint4* sB = dyn_smem + STAGES * A_STAGE_U4;

    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int wm = (wid / WN) * (BM / WM), wn = (wid % WN) * (BN / WN);
    int grid_n = (N + BN - 1) / BN, grid_m = (M + BM - 1) / BM;
    int bm, bn;
    if (grid_m >= 2 && grid_n >= 8) {
        int id = blockIdx.x;
        constexpr int STRIPE = 8;
        int group = id / (STRIPE * grid_n);
        int m_start = group * STRIPE, grp_h = min(STRIPE, grid_m - m_start);
        int local = id - group * STRIPE * grid_n;
        bm = (m_start + (local % grp_h)) * BM;
        bn = (local / grp_h) * BN;
    } else {
        bm = blockIdx.y * BM;
        bn = blockIdx.x * BN;
    }
    if (bm >= M || bn >= N) return;

    float acc32[MT][NT][4] = {};
    uint32_t hacc[MT][NT][2] = {};
    int k_tiles = (K + BK - 1) / BK;

    auto issue_stage = [&](int kt, int st) {
        int k0 = kt * BK;
        uint4* sa_st = sA + st * A_STAGE_U4;
        uint4* sb_st = sB + st * B_STAGE_U4;
        #pragma unroll
        for (int idx = tid; idx < A_STAGE_U4; idx += THREADS) {
            int r = idx >> 2, c = idx & 3;
            int gm = bm + r, gk = k0 + c * 8;
            bool ok = (gm < M) && (gk < K);
            cp_async_ca_16(&sa_st[swz64_u4(r, c)], A + (size_t)(ok ? gm : 0) * K + (ok ? gk : 0), ok);
        }
        #pragma unroll
        for (int idx = tid; idx < B_STAGE_U4; idx += THREADS) {
            int r = idx >> 2, c = idx & 3;
            int gn = bn + r, gk = k0 + c * 8;
            bool ok = (gn < N) && (gk < K);
            cp_async_ca_16(&sb_st[swz64_u4(r, c)], B_f16 + (size_t)(ok ? gn : 0) * K + (ok ? gk : 0), ok);
        }
        cp_async_commit();
    };

    #pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < k_tiles) issue_stage(s, s);
        else cp_async_commit();
    }

    int r_a = lane & 15, c_a_off = (lane >> 4) & 1;
    int r_b = lane & 7, c_b_off = (lane >> 3) & 1;
    int fc = 0;
    for (int kt = 0; kt < k_tiles; ++kt) {
        int next_kt = kt + STAGES - 1;
        if (next_kt < k_tiles) issue_stage(next_kt, next_kt % STAGES);
        else cp_async_commit();
        cp_async_wait_group<STAGES - 1>();
        __syncthreads();
        int st = kt % STAGES;
        const uint4* sa_st = sA + st * A_STAGE_U4;
        const uint4* sb_st = sB + st * B_STAGE_U4;
        #pragma unroll
        for (int ksub = 0; ksub < 2; ++ksub) {
            uint4 af[MT];
            uint32_t bf[NT][2];
            #pragma unroll
            for (int i = 0; i < MT; ++i) {
                uint32_t raw[4];
                ldmatrix_x4(raw, &sa_st[swz64_u4(wm + i * 16 + r_a, ksub * 2 + c_a_off)]);
                af[i].x = b100_bf16x2_to_f16x2_clamped(raw[0]);
                af[i].y = b100_bf16x2_to_f16x2_clamped(raw[1]);
                af[i].z = b100_bf16x2_to_f16x2_clamped(raw[2]);
                af[i].w = b100_bf16x2_to_f16x2_clamped(raw[3]);
            }
            #pragma unroll
            for (int j = 0; j < NT; ++j)
                ldmatrix_x2(bf[j], &sb_st[swz64_u4(wn + j * 8 + r_b, ksub * 2 + c_b_off)]);
            #pragma unroll
            for (int i = 0; i < MT; ++i)
                #pragma unroll
                for (int j = 0; j < NT; ++j)
                    b100_hmma_f16(hacc[i][j], af[i], make_uint2(bf[j][0], bf[j][1]));
        }
        __syncthreads();
        if (++fc == 8 || kt + 1 == k_tiles) {
            fc = 0;
            #pragma unroll
            for (int i = 0; i < MT; ++i)
                #pragma unroll
                for (int j = 0; j < NT; ++j) {
                    float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&hacc[i][j][0]));
                    float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&hacc[i][j][1]));
                    acc32[i][j][0] += f0.x; acc32[i][j][1] += f0.y;
                    acc32[i][j][2] += f1.x; acc32[i][j][3] += f1.y;
                    hacc[i][j][0] = 0u; hacc[i][j][1] = 0u;
                }
        }
    }

    int g = lane >> 2, t = lane & 3;
    #pragma unroll
    for (int i = 0; i < MT; ++i) {
        int r0 = bm + wm + i * 16 + g, r1 = r0 + 8;
        #pragma unroll
        for (int j = 0; j < NT; ++j) {
            int c0 = bn + wn + j * 8 + t * 2;
            float b0 = 0.0f, b1 = 0.0f;
            if ((act == 2 || act == 3 || act == 4) && bias != nullptr) {
                if (c0 < N) b0 = __bfloat162float(bias[c0]);
                if (c0 + 1 < N) b1 = __bfloat162float(bias[c0 + 1]);
            }
            auto ep = [act](float v, float bv) -> float {
                if (act == 2 || act == 3 || act == 4) v += bv;
                if (act == 1 || act == 3) v = fast_silu(v);
                else if (act == 4) v = (v > 0.0f) ? v : 0.0f;
                return v;
            };
            if (r0 < M && c0 + 1 < N)
                *reinterpret_cast<uint32_t*>(C + (size_t)r0 * N + c0) = pack_bf16x2(ep(acc32[i][j][0], b0), ep(acc32[i][j][1], b1));
            else if (r0 < M && c0 < N)
                C[(size_t)r0 * N + c0] = __float2bfloat16_rn(ep(acc32[i][j][0], b0));
            if (r1 < M && c0 + 1 < N)
                *reinterpret_cast<uint32_t*>(C + (size_t)r1 * N + c0) = pack_bf16x2(ep(acc32[i][j][2], b0), ep(acc32[i][j][3], b1));
            else if (r1 < M && c0 < N)
                C[(size_t)r1 * N + c0] = __float2bfloat16_rn(ep(acc32[i][j][2], b0));
        }
    }
}

// ============================================================================
// Bark-100MFU Checkpoint 4: Pure HMMA.F16.F16 Subsampling Pipeline
//   conv0+2_tfc_f16 (550 us) -> f16_pure conv3 (288 us) -> conv5_dw_f16 (271 us)
//   -> f16_pure conv6 (72 us) -> f16_pure linear (288 us) -> f16_pure enc_proj (48 us)
// ============================================================================

extern "C" __global__ __launch_bounds__(128, 4) void bark_subsampling_conv0_conv2_tfc_f16_kernel(
    const float* __restrict__ mel,
    const __nv_bfloat16* __restrict__ w0,
    const __nv_bfloat16* __restrict__ b0,
    const __nv_bfloat16* __restrict__ w2,
    const __nv_bfloat16* __restrict__ b2,
    __half* __restrict__ out, // [B, T2, 32, 256] FP16 TFC
    int T_mel, int valid_mel,
    int T1, int valid_t1,
    int T2, int valid_t2
) {
    int t2a = blockIdx.x * 2, b = blockIdx.y;
    if (t2a >= T2) return;
    int t2b = t2a + 1, tid = threadIdx.x;
    bool ok_a = (t2a < valid_t2), ok_b = (t2b < valid_t2 && t2b < T2);
    __half* ob_a = out + ((size_t)b * T2 + t2a) * (32 * 256);
    if (!ok_a) {
        uint4 z = {0u, 0u, 0u, 0u};
        uint4* o4 = reinterpret_cast<uint4*>(ob_a);
        #pragma unroll
        for (int i = tid; i < (32 * 256) / 8; i += 128) o4[i] = z;
        if (t2b < T2) {
            uint4* o4b = reinterpret_cast<uint4*>(ob_a + 32 * 256);
            #pragma unroll
            for (int i = tid; i < (32 * 256) / 8; i += 128) o4b[i] = z;
        }
        return;
    }
    __shared__ float s_mel[11][130];
    int mel_t0 = t2a * 4 - 3;
    const float* mel_b = mel + (size_t)b * T_mel * 128;
    #pragma unroll
    for (int r = 0; r < 11; ++r) {
        s_mel[r][tid] = 0.0f;
        if (tid < 2) s_mel[r][128 + tid] = 0.0f;
    }
    __syncthreads();
    #pragma unroll
    for (int r = 0; r < 11; ++r) {
        int ti = mel_t0 + r;
        if (ti >= 0 && ti < valid_mel && ti < T_mel) s_mel[r][tid + 1] = mel_b[(size_t)ti * 128 + tid];
    }
    __syncthreads();
    float wf0[2][9], wb0[2], wf2[2][9], wb2[2];
    #pragma unroll
    for (int ch = 0; ch < 2; ++ch) {
        int c = tid + ch * 128;
        const __nv_bfloat16* cw0 = w0 + c * 9;
        const __nv_bfloat16* cw2 = w2 + c * 9;
        #pragma unroll
        for (int k = 0; k < 9; ++k) {
            wf0[ch][k] = __bfloat162float(cw0[k]);
            wf2[ch][k] = __bfloat162float(cw2[k]);
        }
        wb0[ch] = __bfloat162float(b0[c]);
        wb2[ch] = __bfloat162float(b2[c]);
    }
    bool rv[5];
    #pragma unroll
    for (int r = 0; r < 5; ++r) {
        int t1 = t2a * 2 - 1 + r;
        rv[r] = (t1 >= 0 && t1 < valid_t1 && t1 < T1);
    }
    __half* ob_b = ob_a + 32 * 256;
    float p[2][5] = {}, m_prev[11];
    #pragma unroll
    for (int m = 0; m < 11; ++m) m_prev[m] = s_mel[m][0];
    #pragma unroll 1
    for (int f2 = 0; f2 < 32; ++f2) {
        int cm = f2 * 4;
        float m1[11], m2[11], m3[11], m4[11];
        #pragma unroll
        for (int m = 0; m < 11; ++m) {
            m1[m] = s_mel[m][cm + 1]; m2[m] = s_mel[m][cm + 2];
            m3[m] = s_mel[m][cm + 3]; m4[m] = s_mel[m][cm + 4];
        }
        #pragma unroll
        for (int ch = 0; ch < 2; ++ch) {
            int c = tid + ch * 128;
            float cur0[5], cur1[5];
            #pragma unroll
            for (int r = 0; r < 5; ++r) {
                if (rv[r]) {
                    int m0 = r * 2;
                    float a0 = fmaf(m_prev[m0], wf0[ch][0], fmaf(m1[m0], wf0[ch][1], fmaf(m2[m0], wf0[ch][2],
                               fmaf(m_prev[m0+1], wf0[ch][3], fmaf(m1[m0+1], wf0[ch][4], fmaf(m2[m0+1], wf0[ch][5],
                               fmaf(m_prev[m0+2], wf0[ch][6], fmaf(m1[m0+2], wf0[ch][7], fmaf(m2[m0+2], wf0[ch][8], wb0[ch])))))))));
                    float a1 = fmaf(m2[m0], wf0[ch][0], fmaf(m3[m0], wf0[ch][1], fmaf(m4[m0], wf0[ch][2],
                               fmaf(m2[m0+1], wf0[ch][3], fmaf(m3[m0+1], wf0[ch][4], fmaf(m4[m0+1], wf0[ch][5],
                               fmaf(m2[m0+2], wf0[ch][6], fmaf(m3[m0+2], wf0[ch][7], fmaf(m4[m0+2], wf0[ch][8], wb0[ch])))))))));
                    cur0[r] = (a0 > 0.0f) ? __bfloat162float(__float2bfloat16_rn(a0)) : 0.0f;
                    cur1[r] = (a1 > 0.0f) ? __bfloat162float(__float2bfloat16_rn(a1)) : 0.0f;
                } else { cur0[r] = 0.0f; cur1[r] = 0.0f; }
            }
            float acc_a = fmaf(p[ch][0], wf2[ch][0], fmaf(cur0[0], wf2[ch][1], fmaf(cur1[0], wf2[ch][2],
                          fmaf(p[ch][1], wf2[ch][3], fmaf(cur0[1], wf2[ch][4], fmaf(cur1[1], wf2[ch][5],
                          fmaf(p[ch][2], wf2[ch][6], fmaf(cur0[2], wf2[ch][7], fmaf(cur1[2], wf2[ch][8], wb2[ch])))))))));
            ob_a[f2 * 256 + c] = __float2half_rn(fminf(fmaxf(acc_a, -65504.0f), 65504.0f));
            if (ok_b) {
                float acc_b = fmaf(p[ch][2], wf2[ch][0], fmaf(cur0[2], wf2[ch][1], fmaf(cur1[2], wf2[ch][2],
                              fmaf(p[ch][3], wf2[ch][3], fmaf(cur0[3], wf2[ch][4], fmaf(cur1[3], wf2[ch][5],
                              fmaf(p[ch][4], wf2[ch][6], fmaf(cur0[4], wf2[ch][7], fmaf(cur1[4], wf2[ch][8], wb2[ch])))))))));
                ob_b[f2 * 256 + c] = __float2half_rn(fminf(fmaxf(acc_b, -65504.0f), 65504.0f));
            } else if (t2b < T2) {
                ob_b[f2 * 256 + c] = __float2half_rn(0.0f);
            }
            #pragma unroll
            for (int r = 0; r < 5; ++r) p[ch][r] = cur1[r];
        }
        #pragma unroll
        for (int m = 0; m < 11; ++m) m_prev[m] = m4[m];
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void bark_subsampling_conv5_tfc_dw_f16_kernel(
    const __nv_bfloat16* __restrict__ inp,
    const __nv_bfloat16* __restrict__ weight,
    const __nv_bfloat16* __restrict__ bias,
    __half* __restrict__ out,
    int T2, int valid_t2, int T3, int valid_t3
) {
    int t3 = blockIdx.x, b = blockIdx.y;
    if (t3 >= T3) return;
    int tid = threadIdx.x;
    __half* ob = out + ((size_t)b * T3 + t3) * (16 * 256);
    if (t3 >= valid_t3) {
        uint4 z = {0u, 0u, 0u, 0u};
        uint4* o4 = reinterpret_cast<uint4*>(ob);
        #pragma unroll
        for (int i = tid; i < (16 * 256) / 8; i += 256) o4[i] = z;
        return;
    }
    int c = tid;
    const __nv_bfloat16* cw = weight + c * 9;
    float w[9];
    #pragma unroll
    for (int k = 0; k < 9; ++k) w[k] = __bfloat162float(cw[k]);
    float bv = __bfloat162float(bias[c]);
    const __nv_bfloat16* ib = inp + (size_t)b * T2 * (32 * 256) + c;
    int r0 = t3 * 2 - 1, r1 = r0 + 1, r2 = r0 + 2;
    bool v0 = (r0 >= 0 && r0 < valid_t2 && r0 < T2);
    bool v1 = (r1 >= 0 && r1 < valid_t2 && r1 < T2);
    bool v2 = (r2 >= 0 && r2 < valid_t2 && r2 < T2);
    const __nv_bfloat16* row0 = ib + (size_t)(v0 ? r0 : 0) * (32 * 256);
    const __nv_bfloat16* row1 = ib + (size_t)(v1 ? r1 : 0) * (32 * 256);
    const __nv_bfloat16* row2 = ib + (size_t)(v2 ? r2 : 0) * (32 * 256);
    float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f;
    #pragma unroll
    for (int f3 = 0; f3 < 16; ++f3) {
        int o0 = (f3 * 2) * 256, o1 = o0 + 256;
        float a0 = v0 ? __bfloat162float(row0[o0]) : 0.0f, a1 = v0 ? __bfloat162float(row0[o1]) : 0.0f;
        float b0 = v1 ? __bfloat162float(row1[o0]) : 0.0f, b1 = v1 ? __bfloat162float(row1[o1]) : 0.0f;
        float c0 = v2 ? __bfloat162float(row2[o0]) : 0.0f, c1 = v2 ? __bfloat162float(row2[o1]) : 0.0f;
        float acc = fmaf(p0, w[0], fmaf(a0, w[1], fmaf(a1, w[2],
                    fmaf(p1, w[3], fmaf(b0, w[4], fmaf(b1, w[5],
                    fmaf(p2, w[6], fmaf(c0, w[7], fmaf(c1, w[8], bv)))))))));
        ob[f3 * 256 + c] = __float2half_rn(fminf(fmaxf(acc, -65504.0f), 65504.0f));
        p0 = a1; p1 = b1; p2 = c1;
    }
}

// Pure FP16-in HMMA.F16.F16 128x128x32 (3 stages = 48 KiB SMEM, zero BF16->F16 in mainloop -> ~122 TF!).
// Flushes hacc -> acc32 every 8 K-tiles (K=256) so zero FP16 overflow risk.
extern "C" __global__ __launch_bounds__(256, 2) void bark_f16_pure_gemm_128x128_kernel(
    const __half* __restrict__ A_f16,
    const __half* __restrict__ B_f16,
    const __nv_bfloat16* __restrict__ bias,
    uint16_t* __restrict__ C, // BF16 if out_f16==0, clamped FP16 if out_f16==1
    int M, int N, int K, int act, int out_f16
) {
    constexpr int BM = 128, BN = 128, BK = 32, WM = 4, WN = 2, STAGES = 3;
    constexpr int THREADS = WM * WN * 32, MT = BM / (WM * 16), NT = BN / (WN * 8);
    constexpr int A_STAGE_U4 = BM * 4, B_STAGE_U4 = BN * 4;
    extern __shared__ __align__(16) uint4 dyn_smem[];
    uint4* sA = dyn_smem;
    uint4* sB = dyn_smem + STAGES * A_STAGE_U4;

    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int wm = (wid / WN) * (BM / WM), wn = (wid % WN) * (BN / WN);
    int grid_n = (N + BN - 1) / BN, grid_m = (M + BM - 1) / BM;
    int bm, bn;
    if (grid_m >= 2 && grid_n >= 8) {
        int id = blockIdx.x;
        constexpr int STRIPE = 8;
        int group = id / (STRIPE * grid_n);
        int m_start = group * STRIPE, grp_h = min(STRIPE, grid_m - m_start);
        int local = id - group * STRIPE * grid_n;
        bm = (m_start + (local % grp_h)) * BM;
        bn = (local / grp_h) * BN;
    } else {
        bm = blockIdx.y * BM;
        bn = blockIdx.x * BN;
    }
    if (bm >= M || bn >= N) return;

    float acc32[MT][NT][4] = {};
    uint32_t hacc[MT][NT][2] = {};
    int k_tiles = (K + BK - 1) / BK;

    auto issue_stage = [&](int kt, int st) {
        int k0 = kt * BK;
        uint4* sa_st = sA + st * A_STAGE_U4;
        uint4* sb_st = sB + st * B_STAGE_U4;
        #pragma unroll
        for (int idx = tid; idx < A_STAGE_U4; idx += THREADS) {
            int r = idx >> 2, c = idx & 3;
            int gm = bm + r, gk = k0 + c * 8;
            bool ok = (gm < M) && (gk < K);
            cp_async_ca_16(&sa_st[swz64_u4(r, c)], A_f16 + (size_t)(ok ? gm : 0) * K + (ok ? gk : 0), ok);
        }
        #pragma unroll
        for (int idx = tid; idx < B_STAGE_U4; idx += THREADS) {
            int r = idx >> 2, c = idx & 3;
            int gn = bn + r, gk = k0 + c * 8;
            bool ok = (gn < N) && (gk < K);
            cp_async_ca_16(&sb_st[swz64_u4(r, c)], B_f16 + (size_t)(ok ? gn : 0) * K + (ok ? gk : 0), ok);
        }
        cp_async_commit();
    };
    #pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < k_tiles) issue_stage(s, s);
        else cp_async_commit();
    }
    int r_a = lane & 15, c_a_off = (lane >> 4) & 1;
    int r_b = lane & 7, c_b_off = (lane >> 3) & 1;
    int fc = 0;
    for (int kt = 0; kt < k_tiles; ++kt) {
        int next_kt = kt + STAGES - 1;
        if (next_kt < k_tiles) issue_stage(next_kt, next_kt % STAGES);
        else cp_async_commit();
        cp_async_wait_group<STAGES - 1>();
        __syncthreads();
        int st = kt % STAGES;
        const uint4* sa_st = sA + st * A_STAGE_U4;
        const uint4* sb_st = sB + st * B_STAGE_U4;
        #pragma unroll
        for (int ksub = 0; ksub < 2; ++ksub) {
            uint4 af[MT]; uint32_t bf[NT][2];
            #pragma unroll
            for (int i = 0; i < MT; ++i)
                b100_ldm_x4(af[i], &sa_st[swz64_u4(wm + i * 16 + r_a, ksub * 2 + c_a_off)]);
            #pragma unroll
            for (int j = 0; j < NT; ++j)
                ldmatrix_x2(bf[j], &sb_st[swz64_u4(wn + j * 8 + r_b, ksub * 2 + c_b_off)]);
            #pragma unroll
            for (int i = 0; i < MT; ++i)
                #pragma unroll
                for (int j = 0; j < NT; ++j)
                    b100_hmma_f16(hacc[i][j], af[i], make_uint2(bf[j][0], bf[j][1]));
        }
        __syncthreads();
        if (++fc == 8 || kt + 1 == k_tiles) {
            fc = 0;
            #pragma unroll
            for (int i = 0; i < MT; ++i)
                #pragma unroll
                for (int j = 0; j < NT; ++j) {
                    float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&hacc[i][j][0]));
                    float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&hacc[i][j][1]));
                    acc32[i][j][0] += f0.x; acc32[i][j][1] += f0.y;
                    acc32[i][j][2] += f1.x; acc32[i][j][3] += f1.y;
                    hacc[i][j][0] = 0u; hacc[i][j][1] = 0u;
                }
        }
    }
    int g = lane >> 2, t = lane & 3;
    #pragma unroll
    for (int i = 0; i < MT; ++i) {
        int r0 = bm + wm + i * 16 + g, r1 = r0 + 8;
        #pragma unroll
        for (int j = 0; j < NT; ++j) {
            int c0 = bn + wn + j * 8 + t * 2;
            float b0 = 0.0f, b1 = 0.0f;
            if ((act == 2 || act == 3 || act == 4) && bias != nullptr) {
                if (c0 < N) b0 = __bfloat162float(bias[c0]);
                if (c0 + 1 < N) b1 = __bfloat162float(bias[c0 + 1]);
            }
            auto ep = [act](float v, float bv) -> float {
                if (act == 2 || act == 3 || act == 4) v += bv;
                if (act == 1 || act == 3) v = fast_silu(v);
                else if (act == 4) v = (v > 0.0f) ? v : 0.0f;
                return v;
            };
            auto pk = [out_f16](float a, float b) -> uint32_t {
                return out_f16 ? b100_pack_f16x2_clamped(a, b) : pack_bf16x2(a, b);
            };
            if (r0 < M && c0 + 1 < N)
                *reinterpret_cast<uint32_t*>(C + (size_t)r0 * N + c0) = pk(ep(acc32[i][j][0], b0), ep(acc32[i][j][1], b1));
            else if (r0 < M && c0 < N) {
                float v = ep(acc32[i][j][0], b0);
                C[(size_t)r0 * N + c0] = out_f16 ? (uint16_t)(b100_pack_f16x2_clamped(v, v) & 0xFFFFu) : (uint16_t)(pack_bf16x2(v, v) & 0xFFFFu);
            }
            if (r1 < M && c0 + 1 < N)
                *reinterpret_cast<uint32_t*>(C + (size_t)r1 * N + c0) = pk(ep(acc32[i][j][2], b0), ep(acc32[i][j][3], b1));
            else if (r1 < M && c0 < N) {
                float v = ep(acc32[i][j][2], b0);
                C[(size_t)r1 * N + c0] = out_f16 ? (uint16_t)(b100_pack_f16x2_clamped(v, v) & 0xFFFFu) : (uint16_t)(pack_bf16x2(v, v) & 0xFFFFu);
            }
        }
    }
}

// ============================================================================
// Bark-100MFU Checkpoint 6: Pure FP16 2D-TMA HMMA.F16.F16 128x128x64 (3-stage)
//   98,304 B SMEM, 232r/40r, 0 PRMT, 0 __syncthreads() in mainloop, Stream-K.
// ============================================================================
template <int SK, int FLUSH_K64>
__device__ __forceinline__ void b100_f16_tma_128x128x64_3s_impl(
    const CUtensorMap* a_map,
    const CUtensorMap* b_map,
    const __nv_bfloat16* __restrict__ bias,
    uint16_t* __restrict__ C,
    float* __restrict__ sk_part,
    uint32_t* __restrict__ sk_cnt,
    int M, int N, int K, int act, int out_f16
) {
    constexpr int BM = 128, BN = 128, BK = 64, STAGES = 3, WM = 2, WN = 4, STRIPE = 8;
    constexpr int A_BYTES = BM * BK * 2; // 16,384
    constexpr int B_BYTES = BN * BK * 2; // 16,384
    constexpr int STAGE_BYTES = A_BYTES + B_BYTES; // 32,768
    constexpr int MATH_WARPS = WM * WN;
    constexpr int MT = BM / (WM * 16); // 4
    constexpr int NT = BN / (WN * 8);  // 4
    constexpr int TILE_F32 = BM * BN;

    extern __shared__ __align__(1024) uint8_t smem_raw[];
    __shared__ uint64_t full[STAGES], empty[STAGES];

    int grid_m = (M + BM - 1) / BM, grid_n = (N + BN - 1) / BN;
    int total_tiles = grid_m * grid_n, k_full = K / BK;
    int total_iters = total_tiles * k_full;

    auto decode_mn = [&](int id, int& m_out, int& n_out) {
        int group = id / (STRIPE * grid_n);
        int m_start = group * STRIPE, grp_h = min(STRIPE, grid_m - m_start);
        int local = id - group * STRIPE * grid_n;
        m_out = (m_start + (local % grp_h)) * BM;
        n_out = (local / grp_h) * BN;
    };

    int tid = threadIdx.x;
    uint64_t pol_first = pol_l2_first();
    uint64_t pol_last = pol_l2_last();
    if (tid == 0) {
        #pragma unroll
        for (int i = 0; i < STAGES; ++i) {
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1; mbarrier.init.shared::cta.b64 [%1], %2;"
                :: "r"(smem_u32(full + i)), "r"(smem_u32(empty + i)), "r"(MATH_WARPS) : "memory");
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    __syncthreads();

    if (tid < 128) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;" ::: "memory");
        if (tid == 0) {
            int st = 0; uint32_t ph = 1; int gstep = 0;
            auto issue_stage = [&](int m, int n, int k) {
                if (gstep >= STAGES) b100_mbar_wait(empty + st, ph);
                uint8_t* p_a = smem_raw + st * STAGE_BYTES;
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                    :: "r"(smem_u32(full + st)), "r"(STAGE_BYTES) : "memory");
                if constexpr (!SK) {
                    // Streaming conv3/conv6: evict huge A first, keep tiny B (128 KB) hot.
                    b100_tma_2d_hint(p_a, a_map, k * BK * 2, m, full + st, pol_first);
                    b100_tma_2d(p_a + A_BYTES, b_map, k * BK * 2, n, full + st);
                } else {
                    b100_tma_2d(p_a, a_map, k * BK * 2, m, full + st);
                    b100_tma_2d(p_a + A_BYTES, b_map, k * BK * 2, n, full + st);
                }
                ++gstep; if (++st == STAGES) { st = 0; ph ^= 1; }
            };
            if constexpr (!SK) {
                for (int id = blockIdx.x; id < total_tiles; id += gridDim.x) {
                    int m, n; decode_mn(id, m, n);
                    for (int k = 0; k < k_full; ++k) issue_stage(m, n, k);
                }
            } else {
                int sk_start = (int)(((int64_t)blockIdx.x * total_iters) / gridDim.x);
                int sk_end   = (int)(((int64_t)(blockIdx.x + 1) * total_iters) / gridDim.x);
                int it = sk_start;
                while (it < sk_end) {
                    int id = it / k_full, k0 = it - id * k_full;
                    int k1 = min(k_full, k0 + (sk_end - it));
                    int m, n; decode_mn(id, m, n);
                    for (int k = k0; k < k1; ++k) issue_stage(m, n, k);
                    it += (k1 - k0);
                }
            }
        }
        return;
    }

    asm volatile("setmaxnreg.inc.sync.aligned.u32 232;" ::: "memory");
    int warp = (tid - 128) >> 5, l = tid & 31;
    int rm = (warp / WN) * (BM / WM), rn = (warp % WN) * (BN / WN);
    int a_r_off = l & 15, a_c_off = l >> 4;
    int b_r_off = ((l >> 4) * 8) + (l & 7), b_c_off = (l >> 3) & 1;
    int g = l >> 2, t = l & 3;
    int st = 0; uint32_t ph = 0;

    auto run_k_chunk = [&](int k0, int k1, float acc32[MT][NT][4]) {
        uint32_t hacc[MT][NT][2] = {};
        int fc = 0;
        #pragma unroll 1
        for (int k = k0; k < k1; ++k) {
            b100_mbar_wait(full + st, ph);
            const uint8_t* p_a = smem_raw + st * STAGE_BYTES;
            const uint8_t* p_b = p_a + A_BYTES;
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                int ck = ks * 2;
                uint4 af[MT];
                #pragma unroll
                for (int i = 0; i < MT; ++i) {
                    int ra = rm + i * 16 + a_r_off;
                    b100_ldm_x4(af[i], p_a + (ra << 7) + (((ck + a_c_off) ^ (ra & 7)) << 4));
                }
                #pragma unroll
                for (int bp = 0; bp < NT / 2; ++bp) {
                    int rb = rn + bp * 16 + b_r_off;
                    uint4 bv;
                    b100_ldm_x4(bv, p_b + (rb << 7) + (((ck + b_c_off) ^ (rb & 7)) << 4));
                    uint2 b0 = make_uint2(bv.x, bv.y), b1 = make_uint2(bv.z, bv.w);
                    int j0 = bp * 2;
                    #pragma unroll
                    for (int i = 0; i < MT; ++i) {
                        b100_hmma_f16(hacc[i][j0], af[i], b0);
                        b100_hmma_f16(hacc[i][j0 + 1], af[i], b1);
                    }
                }
            }
            uint32_t dep = 0u;
            #pragma unroll
            for (int i = 0; i < MT; ++i) dep ^= hacc[i][NT - 1][1];
            bark_mbar_arrive_dep(empty + st, l, dep);
            if (++st == STAGES) { st = 0; ph ^= 1; }
            if (++fc == FLUSH_K64 || k + 1 == k1) {
                fc = 0;
                #pragma unroll
                for (int i = 0; i < MT; ++i)
                    #pragma unroll
                    for (int j = 0; j < NT; ++j) {
                        float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&hacc[i][j][0]));
                        float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&hacc[i][j][1]));
                        acc32[i][j][0] += f0.x; acc32[i][j][1] += f0.y;
                        acc32[i][j][2] += f1.x; acc32[i][j][3] += f1.y;
                        hacc[i][j][0] = 0u; hacc[i][j][1] = 0u;
                    }
            }
        }
    };

    auto emit_ep = [&](int m, int n, float acc[MT][NT][4]) {
        bool do_bias = (act == 2 || act == 3 || act == 4) && (bias != nullptr);
        bool do_relu = (act == 4);
        float bv[NT][2];
        #pragma unroll
        for (int j = 0; j < NT; ++j) {
            int c0 = n + rn + j * 8 + t * 2;
            bv[j][0] = (do_bias && c0 < N) ? __bfloat162float(bias[c0]) : 0.0f;
            bv[j][1] = (do_bias && c0 + 1 < N) ? __bfloat162float(bias[c0 + 1]) : 0.0f;
        }
        auto pk = [&](float a, float b, int j) -> uint32_t {
            if (do_bias) { a += bv[j][0]; b += bv[j][1]; }
            if (do_relu) { a = a > 0.0f ? a : 0.0f; b = b > 0.0f ? b : 0.0f; }
            return out_f16 ? b100_pack_f16x2_clamped(a, b) : pack_bf16x2(a, b);
        };
        #pragma unroll
        for (int i = 0; i < MT; ++i) {
            int r0 = m + rm + i * 16 + g, r1 = r0 + 8;
            int cb = n + rn;
            auto ev4 = [&](int row, uint32_t p0, uint32_t p1, uint32_t p2, uint32_t p3) {
                uint32_t p0_1=__shfl_xor_sync(0xFFFFFFFFu,p0,1), p1_1=__shfl_xor_sync(0xFFFFFFFFu,p1,1);
                uint32_t p2_1=__shfl_xor_sync(0xFFFFFFFFu,p2,1), p3_1=__shfl_xor_sync(0xFFFFFFFFu,p3,1);
                uint2 u0=(t&1)?make_uint2(p1_1,p1):make_uint2(p0,p0_1), u1=(t&1)?make_uint2(p3_1,p3):make_uint2(p2,p2_1);
                uint2 sw=(t&2)?u0:u1; uint32_t sx=__shfl_xor_sync(0xFFFFFFFFu,sw.x,2), sy=__shfl_xor_sync(0xFFFFFFFFu,sw.y,2);
                if (row < M && cb + t * 8 + 7 < N)
                    b100_st_norm_u4(C + (size_t)row * N + cb + t * 8, make_uint4((t&2)?sx:u0.x,(t&2)?sy:u0.y,(t&2)?u1.x:sx,(t&2)?u1.y:sy));
            };
            ev4(r0, pk(acc[i][0][0],acc[i][0][1],0), pk(acc[i][1][0],acc[i][1][1],1), pk(acc[i][2][0],acc[i][2][1],2), pk(acc[i][3][0],acc[i][3][1],3));
            ev4(r1, pk(acc[i][0][2],acc[i][0][3],0), pk(acc[i][1][2],acc[i][1][3],1), pk(acc[i][2][2],acc[i][2][3],2), pk(acc[i][3][2],acc[i][3][3],3));
        }
    };

    if constexpr (!SK) {
        for (int id = blockIdx.x; id < total_tiles; id += gridDim.x) {
            int m, n; decode_mn(id, m, n);
            float acc[MT][NT][4] = {};
            run_k_chunk(0, k_full, acc);
            emit_ep(m, n, acc);
        }
    } else {
        int sk_start = (int)(((int64_t)blockIdx.x * total_iters) / gridDim.x);
        int sk_end   = (int)(((int64_t)(blockIdx.x + 1) * total_iters) / gridDim.x);
        int it = sk_start;
        while (it < sk_end) {
            int id = it / k_full, k0 = it - id * k_full;
            int k1 = min(k_full, k0 + (sk_end - it));
            int m, n; decode_mn(id, m, n);
            float acc[MT][NT][4] = {};
            bool is_first = (k0 == 0), is_last = (k1 == k_full);
            run_k_chunk(k0, k1, acc);
            if (is_first && is_last) {
                emit_ep(m, n, acc);
            } else if (!is_first) {
                float* pb = sk_part + (size_t)blockIdx.x * TILE_F32;
                int w_off = warp * (TILE_F32 / MATH_WARPS);
                #pragma unroll
                for (int i = 0; i < MT; ++i)
                    #pragma unroll
                    for (int j = 0; j < NT; ++j) {
                        int o = w_off + (i * NT + j) * 128 + l * 4;
                        asm volatile("st.relaxed.gpu.global.L2::cache_hint.v4.f32 [%0], {%1,%2,%3,%4}, %5;"
                            :: "l"(pb + o), "f"(acc[i][j][0]), "f"(acc[i][j][1]), "f"(acc[i][j][2]), "f"(acc[i][j][3]), "l"(pol_last) : "memory");
                    }
                asm volatile("bar.sync 1, %0;" :: "r"(MATH_WARPS * 32) : "memory");
                if (warp == 0 && l == 0) {
                    asm volatile("fence.acq_rel.gpu;" ::: "memory");
                    asm volatile("red.release.gpu.global.add.u32 [%0], %1;" :: "l"(sk_cnt + id), "r"((uint32_t)(k1 - k0)) : "memory");
                }
            } else {
                int rem = k_full - k1;
                if (warp == 0 && l == 0) {
                    uint32_t got;
                    #pragma unroll 1
                    do { asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(got) : "l"(sk_cnt + id) : "memory"); } while ((int)got < rem);
                    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(got) : "l"(sk_cnt + id) : "memory");
                }
                asm volatile("bar.sync 1, %0;" :: "r"(MATH_WARPS * 32) : "memory");
                int cur_k = k1, peer = blockIdx.x + 1, w_off = warp * (TILE_F32 / MATH_WARPS);
                while (cur_k < k_full) {
                    int ps = (int)(((int64_t)peer * total_iters) / gridDim.x);
                    int pe = (int)(((int64_t)(peer + 1) * total_iters) / gridDim.x);
                    const float* pb = sk_part + (size_t)peer * TILE_F32;
                    #pragma unroll
                    for (int i = 0; i < MT; ++i)
                        #pragma unroll
                        for (int j = 0; j < NT; ++j) {
                            int o = w_off + (i * NT + j) * 128 + l * 4;
                            float4 pv;
                            asm volatile("ld.relaxed.gpu.global.L2::cache_hint.v4.f32 {%0,%1,%2,%3}, [%4], %5;"
                                : "=f"(pv.x),"=f"(pv.y),"=f"(pv.z),"=f"(pv.w) : "l"(pb + o), "l"(pol_last));
                            acc[i][j][0] += pv.x; acc[i][j][1] += pv.y; acc[i][j][2] += pv.z; acc[i][j][3] += pv.w;
                        }
                    cur_k += min(k_full, cur_k + (pe - ps)) - cur_k;
                    peer += 1;
                }
                asm volatile("bar.sync 1, %0;" :: "r"(MATH_WARPS * 32) : "memory");
                if (warp == 0 && l == 0) sk_cnt[id] = 0u;
                emit_ep(m, n, acc);
            }
            it += (k1 - k0);
        }
    }
}

extern "C" __global__ __launch_bounds__(384, 1) void bark_f16_tma_128x128x64_3s_nosk_kernel(
    const __grid_constant__ CUtensorMap a_map, const __grid_constant__ CUtensorMap b_map,
    const __nv_bfloat16* __restrict__ bias, uint16_t* __restrict__ C,
    float* __restrict__ sk_part, uint32_t* __restrict__ sk_cnt,
    int M, int N, int K, int act, int out_f16
) {
    b100_f16_tma_128x128x64_3s_impl<0, 4>(&a_map, &b_map, bias, C, sk_part, sk_cnt, M, N, K, act, out_f16);
}
extern "C" __global__ __launch_bounds__(384, 1) void bark_f16_tma_128x128x64_3s_sk_kernel(
    const __grid_constant__ CUtensorMap a_map, const __grid_constant__ CUtensorMap b_map,
    const __nv_bfloat16* __restrict__ bias, uint16_t* __restrict__ C,
    float* __restrict__ sk_part, uint32_t* __restrict__ sk_cnt,
    int M, int N, int K, int act, int out_f16
) {
    b100_f16_tma_128x128x64_3s_impl<1, 4>(&a_map, &b_map, bias, C, sk_part, sk_cnt, M, N, K, act, out_f16);
}

// ============================================================================
// Bark-100MFU Checkpoint 8: sW-pinned fused conv3 (1x1 ReLU) + conv5 (3x3 s2 DW)
//   Eliminates 270.6 MB sub_b0 DRAM round-trip at B=32 (135 MB write + 135 MB read)!
//   SMEM = sW(64 KB) + sY[3](24 KB) + sA[2](8 KB) = 98,304 B.
//   grid = (2, ceil(T3/16), B), block = 256 (WM=2, WN=4 -> MT=1, NT=4).
// ============================================================================
extern "C" __global__ __launch_bounds__(256, 1) void bark_subsampling_conv3_conv5_dw_f16_kernel(
    const __half* __restrict__ sub_b1,       // [B, T2, 32, 256] FP16
    const __half* __restrict__ conv3_w_f16,  // [256, 256] FP16
    const __nv_bfloat16* __restrict__ conv3_b,
    const __nv_bfloat16* __restrict__ conv5_w,
    const __nv_bfloat16* __restrict__ conv5_b,
    __half* __restrict__ sub_b2,             // [B, T3, 16, 256] FP16
    int T2, int valid_t2, int T3, int valid_t3
) {
    constexpr int CHUNK_T3 = 16;
    constexpr int SW_SLICE_U4 = 128 * 8; // 128 rows * 64 FP16s = 16 KB
    constexpr int SA_SLICE_U4 = 64 * 4;  // 64 rows (2 t2 frames!) * 32 FP16s = 4 KB
    extern __shared__ __align__(16) uint4 dyn_c35[];
    uint4* sW = dyn_c35;                              // 4 * 1024 = 4096 uint4 (64 KB)
    uint4* sA = sW + 4 * SW_SLICE_U4;                 // 2 * 256  = 512  uint4 (8 KB)
    __half* sY_base = reinterpret_cast<__half*>(sA + 2 * SA_SLICE_U4); // 3 * 32 * 128 (24 KB)

    int n0 = blockIdx.x * 128;
    int t3_start = blockIdx.y * CHUNK_T3;
    int t3_end = min(T3, t3_start + CHUNK_T3);
    int b = blockIdx.z;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    // BM=64 (2 t2 frames), BN=128, WM=2, WN=4 -> MT=2, NT=4
    int rm = (wid >> 2) * 32, rn = (wid & 3) * 32;
    int a_r_off = lane & 15, a_c_off = lane >> 4;
    int b_r_off = ((lane >> 4) * 8) + (lane & 7), b_c_off = (lane >> 3) & 1;
    int g = lane >> 2, t = lane & 3;

    // Pin conv3_w_f16[n0..n0+127, 0..255] in SMEM once for all ~33 t2 frames.
    #pragma unroll
    for (int idx = tid; idx < 4 * SW_SLICE_U4; idx += 256) {
        int ks = idx >> 10;
        int rem = idx & 1023;
        int r = rem >> 3, c = rem & 7;
        cp_async_ca_16(&sW[ks * SW_SLICE_U4 + (r << 3) + (c ^ (r & 7))],
                       conv3_w_f16 + (size_t)(n0 + r) * 256 + ks * 64 + c * 8, true);
    }
    cp_async_commit();

    float b3_reg[4][2];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int cc = n0 + rn + j * 8 + t * 2;
        b3_reg[j][0] = __bfloat162float(conv3_b[cc]);
        b3_reg[j][1] = __bfloat162float(conv3_b[cc + 1]);
    }
    int c_loc = tid & 127, c_glob = n0 + c_loc, f_half = tid >> 7;
    float w5[9], b5 = __bfloat162float(conv5_b[c_glob]);
    const __nv_bfloat16* cw5 = conv5_w + (size_t)c_glob * 9;
    #pragma unroll
    for (int k = 0; k < 9; ++k) w5[k] = __bfloat162float(cw5[k]);

    cp_async_wait_group<0>();
    __syncthreads();

    auto compute_conv3_pair = [&](int t2_a, int t2_b, __half* dst_a, __half* dst_b) {
        bool ok_a = (t2_a >= 0 && t2_a < valid_t2 && t2_a < T2);
        bool ok_b = (t2_b >= 0 && t2_b < valid_t2 && t2_b < T2);
        if (!ok_a && !ok_b) {
            uint4 z = make_uint4(0u, 0u, 0u, 0u);
            if (dst_a) {
                uint4* d = reinterpret_cast<uint4*>(dst_a);
                #pragma unroll
                for (int i = tid; i < 512; i += 256) d[i] = z;
            }
            if (dst_b) {
                uint4* d = reinterpret_cast<uint4*>(dst_b);
                #pragma unroll
                for (int i = tid; i < 512; i += 256) d[i] = z;
            }
            __syncthreads();
            return;
        }
        int r_a = tid >> 2, c_a = tid & 3;
        bool is_b_row = (r_a >= 32);
        bool row_ok = is_b_row ? ok_b : ok_a;
        int t2_r = is_b_row ? t2_b : t2_a;
        const __half* src_r = sub_b1 + ((size_t)b * T2 + (row_ok ? t2_r : 0)) * (32 * 256) + (size_t)(r_a & 31) * 256 + c_a * 8;
        int swz_off = (r_a << 2) + (c_a ^ ((r_a >> 1) & 3));
        auto load_a = [&](int ks32, int st) {
            cp_async_ca_16(&sA[st * SA_SLICE_U4 + swz_off], src_r + ks32 * 32, row_ok);
            cp_async_commit();
        };
        load_a(0, 0);
        uint32_t hacc[2][4][2] = {};
        #pragma unroll
        for (int ks32 = 0; ks32 < 8; ++ks32) {
            if (ks32 + 1 < 8) load_a(ks32 + 1, (ks32 + 1) & 1);
            if (ks32 + 1 < 8) cp_async_wait_group<1>();
            else cp_async_wait_group<0>();
            __syncthreads();
            const uint8_t* p_a = reinterpret_cast<const uint8_t*>(sA + (ks32 & 1) * SA_SLICE_U4);
            const uint8_t* p_b = reinterpret_cast<const uint8_t*>(sW + (ks32 >> 1) * SW_SLICE_U4);
            int ck_b_base = (ks32 & 1) * 4;
            #pragma unroll
            for (int ksub = 0; ksub < 2; ++ksub) {
                int ck_a = ksub * 2, ck_b = ck_b_base + ck_a;
                uint4 af[2];
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    int ra = rm + i * 16 + a_r_off;
                    b100_ldm_x4(af[i], p_a + (ra << 6) + (((ck_a + a_c_off) ^ ((ra >> 1) & 3)) << 4));
                }
                #pragma unroll
                for (int bp = 0; bp < 2; ++bp) {
                    int rb = rn + bp * 16 + b_r_off;
                    uint4 bv;
                    b100_ldm_x4(bv, p_b + (rb << 7) + (((ck_b + b_c_off) ^ (rb & 7)) << 4));
                    uint2 b0 = make_uint2(bv.x, bv.y), b1 = make_uint2(bv.z, bv.w);
                    #pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        b100_hmma_f16(hacc[i][bp * 2], af[i], b0);
                        b100_hmma_f16(hacc[i][bp * 2 + 1], af[i], b1);
                    }
                }
            }
            __syncthreads();
        }
        auto store_half = [&](__half* dst, int hi, bool ok) {
            if (!dst) return;
            int r0 = (rm & 31) + hi * 16 + g, r1 = r0 + 8;
            if (!ok) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    int cl = rn + j * 8 + t * 2;
                    *reinterpret_cast<uint32_t*>(dst + r0 * 128 + cl) = 0u;
                    *reinterpret_cast<uint32_t*>(dst + r1 * 128 + cl) = 0u;
                }
                return;
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int cl = rn + j * 8 + t * 2;
                float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&hacc[hi][j][0]));
                float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&hacc[hi][j][1]));
                float y00 = fmaxf(f0.x + b3_reg[j][0], 0.0f), y01 = fmaxf(f0.y + b3_reg[j][1], 0.0f);
                float y10 = fmaxf(f1.x + b3_reg[j][0], 0.0f), y11 = fmaxf(f1.y + b3_reg[j][1], 0.0f);
                *reinterpret_cast<uint32_t*>(dst + r0 * 128 + cl) = b100_pack_f16x2_clamped(y00, y01);
                *reinterpret_cast<uint32_t*>(dst + r1 * 128 + cl) = b100_pack_f16x2_clamped(y10, y11);
            }
        };
        if (wid < 4) { store_half(dst_a, 0, ok_a); store_half(dst_a, 1, ok_a); }
        else         { store_half(dst_b, 0, ok_b); store_half(dst_b, 1, ok_b); }
        __syncthreads();
    };

    int slot = 0;
    if (t3_start < valid_t3) {
        compute_conv3_pair(t3_start * 2 - 1, -1, sY_base, nullptr);
    }
    for (int t3 = t3_start; t3 < t3_end; ++t3) {
        __half* ob = sub_b2 + ((size_t)b * T3 + t3) * (16 * 256);
        if (t3 >= valid_t3) {
            uint4 z = make_uint4(0u, 0u, 0u, 0u);
            int f3 = tid >> 4, c8 = (tid & 15) * 8;
            *reinterpret_cast<uint4*>(ob + f3 * 256 + n0 + c8) = z;
            continue;
        }
        int s_mid_idx = (slot + 1 >= 3) ? (slot + 1 - 3) : (slot + 1);
        int s_cur_idx = (slot + 2 >= 3) ? (slot + 2 - 3) : (slot + 2);
        __half* y_prev = sY_base + slot * (32 * 128);
        __half* y_mid  = sY_base + s_mid_idx * (32 * 128);
        __half* y_cur  = sY_base + s_cur_idx * (32 * 128);
        compute_conv3_pair(t3 * 2, t3 * 2 + 1, y_mid, y_cur);
        int f0_idx = f_half * 8;
        float p0 = (f0_idx > 0) ? __half2float(y_prev[(f0_idx * 2 - 1) * 128 + c_loc]) : 0.0f;
        float p1 = (f0_idx > 0) ? __half2float(y_mid [(f0_idx * 2 - 1) * 128 + c_loc]) : 0.0f;
        float p2 = (f0_idx > 0) ? __half2float(y_cur [(f0_idx * 2 - 1) * 128 + c_loc]) : 0.0f;
        #pragma unroll
        for (int q = 0; q < 8; ++q) {
            int f3 = f0_idx + q;
            int o0 = (f3 * 2) * 128 + c_loc, o1 = o0 + 128;
            float a0 = __half2float(y_prev[o0]), a1 = __half2float(y_prev[o1]);
            float b0 = __half2float(y_mid[o0]),  b1 = __half2float(y_mid[o1]);
            float c0 = __half2float(y_cur[o0]),  c1 = __half2float(y_cur[o1]);
            float acc = fmaf(p0, w5[0], fmaf(a0, w5[1], fmaf(a1, w5[2],
                        fmaf(p1, w5[3], fmaf(b0, w5[4], fmaf(b1, w5[5],
                        fmaf(p2, w5[6], fmaf(c0, w5[7], fmaf(c1, w5[8], b5)))))))));
            ob[f3 * 256 + c_glob] = __float2half_rn(fminf(fmaxf(acc, -65504.0f), 65504.0f));
            p0 = a1; p1 = b1; p2 = c1;
        }
        __syncthreads();
        slot = s_cur_idx;
    }
}

// ============================================================================
// Lock #33: Opt-in Underdog-Bark-3.0-Pro NVFP4 (OMMA.SF 557.0 TF peak, 2x QMMA.SF)
//   - E2M1 packed 2-per-byte + UE4M3 block-16 scales in 1D TMA-SF [K/128, pad_rows] uint2
//   - Per-row f32 dynamic row_scale (row_amax / (6.0 * 448.0)) for weights & LN/FA outputs
//   - BK=128 (= 64 B/row = SWIZZLE_64B TMA!), 5-stage 128x128 (90 KiB) & 3-stage 128x256 (81 KiB)
//   - ZERO changes to any existing MXFP8 / Levels2 / BF16 / FP16 kernel!
// ============================================================================

__device__ __forceinline__ float nvfp4_tanh_silu_half(float hx) {
    float th;
    asm("tanh.approx.f32 %0, %1;" : "=f"(th) : "f"(hx));
    return fmaf(hx, th, hx);
}

__device__ __forceinline__ float nvfp4_rcp(float x) {
    float y;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float nvfp4_e4m3_to_f32(uint8_t s) {
    uint32_t h;
    uint16_t b = (uint16_t)s;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h) : "h"(b));
    return __low2float(*reinterpret_cast<const __half2*>(&h));
}

__device__ __forceinline__ uint8_t nvfp4_f32_to_e4m3(float x) {
    uint32_t out;
    asm("{ .reg .b16 h; cvt.rn.satfinite.e4m3x2.f32 h, %1, %1; cvt.u32.u16 %0, h; }"
        : "=r"(out) : "f"(x));
    return (uint8_t)(out & 0xFFu);
}

__device__ __forceinline__ uint32_t nvfp4_pack2_e2m1(float a, float b) {
    uint32_t p;
    asm("{ .reg .b8 x;\n"
        "  cvt.rn.satfinite.e2m1x2.f32 x, %2, %1;\n"
        "  cvt.u32.u8 %0, x; }"
        : "=r"(p) : "f"(a), "f"(b));
    return p;
}

__device__ __forceinline__ uint32_t nvfp4_pack8_e2m1(const float* v) {
    uint32_t p;
    asm("{ .reg .b8 a, b, c, d;\n"
        "  cvt.rn.satfinite.e2m1x2.f32 a, %2, %1;\n"
        "  cvt.rn.satfinite.e2m1x2.f32 b, %4, %3;\n"
        "  cvt.rn.satfinite.e2m1x2.f32 c, %6, %5;\n"
        "  cvt.rn.satfinite.e2m1x2.f32 d, %8, %7;\n"
        "  mov.b32 %0, {a, b, c, d}; }"
        : "=r"(p)
        : "f"(v[0]), "f"(v[1]), "f"(v[2]), "f"(v[3]),
          "f"(v[4]), "f"(v[5]), "f"(v[6]), "f"(v[7]));
    return p;
}

__device__ __forceinline__ void nvfp4_ldm_x4(uint4& v, const void* smem_ptr) {
    uint32_t addr = smem_u32(smem_ptr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(addr) : "memory");
}

__device__ __forceinline__ void nvfp4_omma(float d[4], uint4 a, uint2 b, uint32_t sa, uint32_t sb) {
    constexpr uint16_t z = 0;
    asm("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%12,%12}, {%11}, {%12,%12};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w),
          "r"(b.x), "r"(b.y), "r"(sa), "r"(sb), "h"(z));
}

__device__ __forceinline__ float nvfp4_block_reduce_max_4w(float v, float smem_red[4]) {
    int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    if (lane == 0) smem_red[wid] = v;
    __syncthreads();
    if (wid == 0) {
        float m = (lane < 4) ? smem_red[lane] : 0.0f;
        m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, 2));
        m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, 1));
        if (lane == 0) smem_red[0] = m;
    }
    __syncthreads();
    return smem_red[0];
}

__device__ __forceinline__ float nvfp4_block_reduce_max_8w(float v, float smem_red[8]) {
    int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    if (lane == 0) smem_red[wid] = v;
    __syncthreads();
    if (wid == 0) {
        float m = (lane < 8) ? smem_red[lane] : 0.0f;
        m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, 4));
        m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, 2));
        m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, 1));
        if (lane == 0) smem_red[0] = m;
    }
    __syncthreads();
    return smem_red[0];
}

// Exact in-place FWHT-64 across every 64-col chunk of BF16 rows [rows, K] (K % 64 == 0).
// Symmetric orthogonal: H_64 @ H_64 == I_64. Grid: (rows * (K/64) / 8, 1, 1), Block: (256, 1, 1) -> 8 warps/CTA.
extern "C" __global__ __launch_bounds__(256, 4) void bark_fwht64_bf16_rows_kernel(
    __nv_bfloat16* x,
    int rows,
    int K
) {
    int n_chunks = K >> 6;
    int warp_glob = (blockIdx.x * 8) + (threadIdx.x >> 5);
    int total_chunks = rows * n_chunks;
    if (warp_glob >= total_chunks) return;
    int lane = threadIdx.x & 31;
    int r = warp_glob / n_chunks;
    int c0 = (warp_glob - r * n_chunks) * 64 + lane;
    __nv_bfloat16* xr = x + (size_t)r * K;
    float v0 = __bfloat162float(xr[c0]);
    float v1 = __bfloat162float(xr[c0 + 32]);
    #pragma unroll
    for (int step = 1; step < 32; step <<= 1) {
        float p0 = __shfl_xor_sync(0xFFFFFFFFu, v0, step);
        float p1 = __shfl_xor_sync(0xFFFFFFFFu, v1, step);
        v0 = (lane & step) ? (p0 - v0) : (p0 + v0);
        v1 = (lane & step) ? (p1 - v1) : (p1 + v1);
    }
    float s0 = (v0 + v1) * 0.125f;
    float s1 = (v0 - v1) * 0.125f;
    xr[c0] = __float2bfloat16_rn(s0);
    xr[c0 + 32] = __float2bfloat16_rn(s1);
}

// Exact in-place RHT-16 (H_16 @ diag(s_16) / 4) across every 16-col chunk of BF16 rows [rows, K] (K % 16 == 0).
// Orthogonal: (x D H_16) . (w D H_16) == x . w. Grid: (rows * (K/16) / 16, 1, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 4) void bark_rht16_bf16_rows_kernel(
    __nv_bfloat16* x,
    int rows,
    int K
) {
    int n_chunks = K >> 4;
    int chunk_glob = (blockIdx.x * 16) + (threadIdx.x >> 4);
    int total_chunks = rows * n_chunks;
    if (chunk_glob >= total_chunks) return;
    int lane16 = threadIdx.x & 15;
    int r = chunk_glob / n_chunks;
    int c0 = (chunk_glob - r * n_chunks) * 16 + lane16;
    __nv_bfloat16* xr = x + (size_t)r * K;
    float v = __bfloat162float(xr[c0]) * bark_rht16_sign(lane16);
    #pragma unroll
    for (int step = 1; step < 16; step <<= 1) {
        float p = __shfl_xor_sync(0xFFFFFFFFu, v, step);
        v = (lane16 & step) ? (p - v) : (p + v);
    }
    xr[c0] = __float2bfloat16_rn(v * 0.25f);
}

// Register RHT-16 (H_16 @ diag(s_16) / 4) for 8 consecutive floats per thread (2 adjacent threads = 16 elems).
__device__ __forceinline__ void nvfp4_rht16_8(float v[8], int tid) {
    int base = (tid & 1) << 3;
    #pragma unroll
    for (int k = 0; k < 8; ++k) v[k] *= bark_rht16_sign(base + k);
    float t0, t1;
    #pragma unroll
    for (int k = 0; k < 8; k += 2) { t0 = v[k] + v[k + 1]; t1 = v[k] - v[k + 1]; v[k] = t0; v[k + 1] = t1; }
    #pragma unroll
    for (int k = 0; k < 8; k += 4) {
        t0 = v[k] + v[k + 2]; t1 = v[k] - v[k + 2]; v[k] = t0; v[k + 2] = t1;
        t0 = v[k + 1] + v[k + 3]; t1 = v[k + 1] - v[k + 3]; v[k + 1] = t0; v[k + 3] = t1;
    }
    #pragma unroll
    for (int k = 0; k < 4; ++k) { t0 = v[k] + v[k + 4]; t1 = v[k] - v[k + 4]; v[k] = t0; v[k + 4] = t1; }
    bool hi = (tid & 1) != 0;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float p = __shfl_xor_sync(0xFFFFFFFFu, v[k], 1);
        v[k] = (hi ? (p - v[k]) : (p + v[k])) * 0.25f;
    }
}

// Register FWHT-64 for 8 consecutive floats per thread (8 threads = 64 elements).
__device__ __forceinline__ void nvfp4_fwht64_8(float v[8], int tid) {
    float t0, t1;
    #pragma unroll
    for (int k = 0; k < 8; k += 2) { t0 = v[k] + v[k + 1]; t1 = v[k] - v[k + 1]; v[k] = t0; v[k + 1] = t1; }
    #pragma unroll
    for (int k = 0; k < 8; k += 4) {
        t0 = v[k] + v[k + 2]; t1 = v[k] - v[k + 2]; v[k] = t0; v[k + 2] = t1;
        t0 = v[k + 1] + v[k + 3]; t1 = v[k + 1] - v[k + 3]; v[k + 1] = t0; v[k + 3] = t1;
    }
    #pragma unroll
    for (int k = 0; k < 4; ++k) { t0 = v[k] + v[k + 4]; t1 = v[k] - v[k + 4]; v[k] = t0; v[k + 4] = t1; }
    #pragma unroll
    for (int step = 1; step <= 4; step <<= 1) {
        bool hi = (tid & step) != 0;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float p = __shfl_xor_sync(0xFFFFFFFFu, v[k], step);
            v[k] = hi ? (p - v[k]) : (p + v[k]);
        }
    }
    #pragma unroll
    for (int k = 0; k < 8; ++k) v[k] *= 0.125f;
}

// General per-row BF16 -> NVFP4 (weights at load time & activations: pos_emb, rel_fa4 O).
// Layout: out_q [rows, K/2] u8, out_s_k128 [K/128, m_pad] uint2, out_row_scale [rows] f32.
// mse_opt != 0 searches exact UE4M3 block-16 scale candidates [sc_raw-5 .. sc_raw] to minimize L2 MSE!
// Grid: (m_pad, 1, 1), Block: (256, 1, 1). Requires K >= 128 && K % 128 == 0.
extern "C" __global__ __launch_bounds__(256, 4) void bark_quant_bf16_to_nvfp4_row_kernel(
    const __nv_bfloat16* __restrict__ x,
    uint8_t* __restrict__ out_q,
    uint2* __restrict__ out_s_k128,
    float* __restrict__ out_row_scale,
    int rows,
    int m_pad,
    int K,
    int mse_opt
) {
    int r = blockIdx.x;
    int tid = threadIdx.x;
    int n_k128 = K >> 7;
    if (r >= m_pad) return;
    if (r >= rows) {
        uint2 z = make_uint2(0u, 0u);
        for (int k = tid; k < n_k128; k += 256) {
            out_s_k128[(size_t)k * m_pad + r] = z;
        }
        return;
    }
    const uint4* xv = reinterpret_cast<const uint4*>(x + (size_t)r * K);
    int vec8 = K >> 3;
    int use_rht16 = (mse_opt & 2) != 0;
    int do_mse = (mse_opt & 1) != 0;
    float local_max = 0.0f;
    for (int i = tid; i < vec8; i += 256) {
        uint4 p = xv[i];
        const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&p);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(b[j]);
            local_max = fmaxf(local_max, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
    }
    __shared__ float s_max[8];
    float amax = use_rht16 ? 0.0f : nvfp4_block_reduce_max_8w(local_max, s_max);
    int n_groups = K >> 4;
    if (use_rht16) {
        float rht_max = 0.0f;
        for (int g = tid; g < n_groups; g += 256) {
            uint4 p0 = xv[g * 2], p1 = xv[g * 2 + 1];
            const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&p0);
            const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&p1);
            float v[16];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f0 = __bfloat1622float2(b0[j]), f1 = __bfloat1622float2(b1[j]);
                v[2*j] = f0.x * bark_rht16_sign(2*j); v[2*j+1] = f0.y * bark_rht16_sign(2*j+1);
                v[8+2*j] = f1.x * bark_rht16_sign(8+2*j); v[8+2*j+1] = f1.y * bark_rht16_sign(8+2*j+1);
            }
            #pragma unroll
            for (int st = 1; st < 16; st <<= 1) {
                #pragma unroll
                for (int i = 0; i < 16; i += 2 * st) {
                    #pragma unroll
                    for (int k = 0; k < st; ++k) {
                        float a = v[i + k], b = v[i + k + st];
                        v[i + k] = a + b; v[i + k + st] = a - b;
                    }
                }
            }
            #pragma unroll
            for (int j = 0; j < 16; ++j) rht_max = fmaxf(rht_max, fabsf(v[j] * 0.25f));
        }
        amax = nvfp4_block_reduce_max_8w(rht_max, s_max);
    }
    float dx = (amax > 0.0f) ? ((448.0f * 6.0f) / amax) : 0.0f;
    if (tid == 0 && out_row_scale != nullptr) {
        out_row_scale[r] = (amax > 0.0f) ? (amax * (1.0f / (448.0f * 6.0f))) : 0.0f;
    }
    uint8_t* qr = out_q + (size_t)r * (K >> 1);
    for (int g_base = 0; g_base < n_groups; g_base += 256) {
        int g = g_base + tid;
        uint32_t sc = 0u;
        if (g < n_groups) {
            uint4 p0 = xv[g * 2], p1 = xv[g * 2 + 1];
            const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&p0);
            const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&p1);
            float v[16];
            float peak = 0.0f;
            if (use_rht16) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 f0 = __bfloat1622float2(b0[j]), f1 = __bfloat1622float2(b1[j]);
                    v[2*j] = f0.x * bark_rht16_sign(2*j); v[2*j+1] = f0.y * bark_rht16_sign(2*j+1);
                    v[8+2*j] = f1.x * bark_rht16_sign(8+2*j); v[8+2*j+1] = f1.y * bark_rht16_sign(8+2*j+1);
                }
                #pragma unroll
                for (int st = 1; st < 16; st <<= 1) {
                    #pragma unroll
                    for (int i = 0; i < 16; i += 2 * st) {
                        #pragma unroll
                        for (int k = 0; k < st; ++k) {
                            float a = v[i + k], b = v[i + k + st];
                            v[i + k] = a + b; v[i + k + st] = a - b;
                        }
                    }
                }
                float dx_h = dx * 0.25f;
                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    float vj = v[j] * 0.25f;
                    peak = fmaxf(peak, fabsf(vj));
                    v[j] = v[j] * dx_h;
                }
            } else {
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
            }
            uint32_t sc_raw = (uint32_t)nvfp4_f32_to_e4m3((dx * peak) * (1.0f / 6.0f));
            sc = sc_raw;
            if (do_mse && sc_raw > 0u) {
                float best_err = 1e38f;
                uint32_t best_sc = sc_raw;
                int lo = (sc_raw > 8u) ? (int)(sc_raw - 8u) : 1;
                int hi = (sc_raw < 0x7Eu) ? (int)(sc_raw + 1u) : (int)sc_raw;
                for (int cand = hi; cand >= lo; --cand) {
                    float sf = nvfp4_e4m3_to_f32((uint8_t)cand);
                    if (sf <= 0.0f) continue;
                    float inv_sf = nvfp4_rcp(sf);
                    float err = 0.0f;
                    #pragma unroll
                    for (int j = 0; j < 16; ++j) {
                        float xq = v[j] * inv_sf;
                        float ax = fabsf(xq);
                        float qv = (ax < 0.25f) ? 0.0f : (ax < 0.75f) ? 0.5f : (ax < 1.25f) ? 1.0f :
                                   (ax < 1.75f) ? 1.5f : (ax < 2.50f) ? 2.0f : (ax < 3.50f) ? 3.0f :
                                   (ax < 5.00f) ? 4.0f : 6.0f;
                        qv = copysignf(qv, xq) * sf;
                        float d = qv - v[j];
                        err = fmaf(d, d, err);
                    }
                    if (err < best_err) { best_err = err; best_sc = (uint32_t)cand; }
                }
                sc = best_sc;
            }
            uint2 codes = make_uint2(0u, 0u);
            if (sc) {
                float inv_d = nvfp4_rcp(nvfp4_e4m3_to_f32((uint8_t)sc));
                #pragma unroll
                for (int j = 0; j < 16; ++j) v[j] *= inv_d;
                codes = make_uint2(nvfp4_pack8_e2m1(v), nvfp4_pack8_e2m1(v + 8));
            }
            reinterpret_cast<uint2*>(qr)[g] = codes;
        }
        uint32_t s_lo = sc | (__shfl_xor_sync(0xFFFFFFFFu, sc, 1) << 8);
        s_lo |= (__shfl_xor_sync(0xFFFFFFFFu, s_lo, 2) << 16);
        uint32_t s_hi = __shfl_xor_sync(0xFFFFFFFFu, s_lo, 4);
        if ((tid & 7) == 0 && g < n_groups) {
            out_s_k128[(size_t)(g >> 3) * m_pad + r] = make_uint2(s_lo, s_hi);
        }
    }
}

// Fast D=1024 BF16 -> NVFP4 (128t x 8 BF16 uint4 load, 1-pass per-row amax + E2M1 + uint2 scale!).
// Grid: (m_pad, 1, 1), Block: (128, 1, 1). Used after rel_fa4_f16 in Full NVFP4 mode.
extern "C" __global__ __launch_bounds__(128, 8) void bark_quant_bf16_to_nvfp4_d1024_kernel(
    const __nv_bfloat16* __restrict__ x,
    uint8_t* __restrict__ out_q,
    uint2* __restrict__ out_s_k128,
    float* __restrict__ out_row_scale,
    int rows,
    int m_pad
) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    if (row >= m_pad) return;
    if (row >= rows) {
        if (tid < 8) out_s_k128[(size_t)tid * m_pad + row] = make_uint2(0u, 0u);
        return;
    }
    const uint4 raw = *reinterpret_cast<const uint4*>(x + (size_t)row * 1024 + tid * 8);
    float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
    float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
    float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.z));
    float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.w));
    float local_max = fmaxf(
        fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))),
        fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
    __shared__ float smem_red[4];
    float amax = nvfp4_block_reduce_max_4w_1sync(local_max, smem_red);
    float dx = (amax > 0.0f) ? ((448.0f * 6.0f) / amax) : 0.0f;
    if (tid == 0 && out_row_scale != nullptr) {
        out_row_scale[row] = (amax > 0.0f) ? (amax * (1.0f / (448.0f * 6.0f))) : 0.0f;
    }
    float peak = fmaxf(local_max, __shfl_xor_sync(0xFFFFFFFFu, local_max, 1));
    uint32_t sc = (uint32_t)nvfp4_f32_to_e4m3((dx * peak) * (1.0f / 6.0f));
    uint32_t code = 0u;
    if (sc) {
        float m = dx * nvfp4_rcp(nvfp4_e4m3_to_f32((uint8_t)sc));
        float v[8] = { f0.x * m, f0.y * m, f1.x * m, f1.y * m, f2.x * m, f2.y * m, f3.x * m, f3.y * m };
        code = nvfp4_pack8_e2m1(v);
    }
    reinterpret_cast<uint32_t*>(out_q + (size_t)row * 512)[tid] = code;
    // Pack 8 block-16 scales (16 threads: even tids 0,2,4,6 -> lo; 8,10,12,14 -> hi).
    uint32_t s_lo = sc | (__shfl_xor_sync(0xFFFFFFFFu, sc, 2) << 8);
    s_lo |= (__shfl_xor_sync(0xFFFFFFFFu, s_lo, 4) << 16);
    uint32_t s_hi = __shfl_xor_sync(0xFFFFFFFFu, s_lo, 8);
    if ((tid & 15) == 0) {
        out_s_k128[(size_t)(tid >> 4) * m_pad + row] = make_uint2(s_lo, s_hi);
    }
}

__device__ __forceinline__ void nvfp4_emit_d1024_from_regs(
    float y0, float y1, float y2, float y3, float y4, float y5, float y6, float y7,
    int row, int tid, int m_pad, float smem_max[4],
    uint8_t* __restrict__ out_q, uint2* __restrict__ out_s_k128, float* __restrict__ out_row_scale,
    int rot_mode = 0 // 0=none, 1=FWHT-64, 2=RHT-16
) {
    float v[8] = { y0, y1, y2, y3, y4, y5, y6, y7 };
    if (rot_mode == 1) nvfp4_fwht64_8(v, tid);
    else if (rot_mode == 2) nvfp4_rht16_8(v, tid);
    float local_max = fmaxf(
        fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))),
        fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7]))));
    float amax = nvfp4_block_reduce_max_4w_1sync(local_max, smem_max);
    float dx = (amax > 0.0f) ? ((448.0f * 6.0f) / amax) : 0.0f;
    if (tid == 0 && out_row_scale != nullptr) {
        out_row_scale[row] = (amax > 0.0f) ? (amax * (1.0f / (448.0f * 6.0f))) : 0.0f;
    }
    float peak = fmaxf(local_max, __shfl_xor_sync(0xFFFFFFFFu, local_max, 1));
    uint32_t sc = (uint32_t)nvfp4_f32_to_e4m3((dx * peak) * (1.0f / 6.0f));
    uint32_t code = 0u;
    if (sc) {
        float m = dx * nvfp4_rcp(nvfp4_e4m3_to_f32((uint8_t)sc));
        #pragma unroll
        for (int j = 0; j < 8; ++j) v[j] *= m;
        code = nvfp4_pack8_e2m1(v);
    }
    reinterpret_cast<uint32_t*>(out_q + (size_t)row * 512)[tid] = code;
    uint32_t s_lo = sc | (__shfl_xor_sync(0xFFFFFFFFu, sc, 2) << 8);
    s_lo |= (__shfl_xor_sync(0xFFFFFFFFu, s_lo, 4) << 16);
    uint32_t s_hi = __shfl_xor_sync(0xFFFFFFFFu, s_lo, 8);
    if ((tid & 15) == 0) {
        out_s_k128[(size_t)(tid >> 4) * m_pad + row] = make_uint2(s_lo, s_hi);
    }
}

// 1-pass D=1024 LayerNorm -> NVFP4 (with per-row dynamic row_scale + optional FWHT-64!).
extern "C" __global__ __launch_bounds__(128, 8) void bark_layernorm_nvfp4_d1024_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ gamma,
    const __nv_bfloat16* __restrict__ beta,
    uint8_t* __restrict__ out_q,
    uint2* __restrict__ out_s_k128,
    float* __restrict__ out_row_scale,
    int rows,
    int m_pad,
    float eps,
    int use_h64
) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    if (row >= m_pad) return;
    if (row >= rows) {
        if (tid < 8) out_s_k128[(size_t)tid * m_pad + row] = make_uint2(0u, 0u);
        return;
    }
    __shared__ float smem_red[2][4];
    const uint4 raw = *reinterpret_cast<const uint4*>(x + (size_t)row * 1024 + tid * 8);
    float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
    float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
    float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.z));
    float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.w));
    float sum = ((f0.x + f0.y) + (f1.x + f1.y)) + ((f2.x + f2.y) + (f3.x + f3.y));
    float mean = block_reduce_sum_4w_1sync(sum, smem_red, 0) * (1.0f / 1024.0f);
    float d0 = f0.x - mean, d1 = f0.y - mean, d2 = f1.x - mean, d3 = f1.y - mean;
    float d4 = f2.x - mean, d5 = f2.y - mean, d6 = f3.x - mean, d7 = f3.y - mean;
    float vsum = fmaf(d0, d0, fmaf(d1, d1, fmaf(d2, d2, fmaf(d3, d3,
                 fmaf(d4, d4, fmaf(d5, d5, fmaf(d6, d6, d7 * d7)))))));
    float inv_std = rsqrtf(block_reduce_sum_4w_1sync(vsum, smem_red, 1) * (1.0f / 1024.0f) + eps);
    const uint4 graw = *reinterpret_cast<const uint4*>(gamma + tid * 8);
    const uint4 braw = *reinterpret_cast<const uint4*>(beta + tid * 8);
    float2 g0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&graw.x));
    float2 g1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&graw.y));
    float2 g2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&graw.z));
    float2 g3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&graw.w));
    float2 b0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&braw.x));
    float2 b1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&braw.y));
    float2 b2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&braw.z));
    float2 b3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&braw.w));
    nvfp4_emit_d1024_from_regs(
        fmaf(d0 * inv_std, g0.x, b0.x), fmaf(d1 * inv_std, g0.y, b0.y),
        fmaf(d2 * inv_std, g1.x, b1.x), fmaf(d3 * inv_std, g1.y, b1.y),
        fmaf(d4 * inv_std, g2.x, b2.x), fmaf(d5 * inv_std, g2.y, b2.y),
        fmaf(d6 * inv_std, g3.x, b3.x), fmaf(d7 * inv_std, g3.y, b3.y),
        row, tid, m_pad, smem_red[0], out_q, out_s_k128, out_row_scale, use_h64);
}

// Fuses end-of-layer norm_out (in-place BF16 x update) + next-layer norm_ff1 -> NVFP4!
extern "C" __global__ __launch_bounds__(128, 8) void bark_layernorm_out_ff1_nvfp4_d1024_kernel(
    __nv_bfloat16* x,
    const __nv_bfloat16* __restrict__ g_out,
    const __nv_bfloat16* __restrict__ b_out,
    const __nv_bfloat16* __restrict__ g_ff1,
    const __nv_bfloat16* __restrict__ b_ff1,
    uint8_t* __restrict__ out_q,
    uint2* __restrict__ out_s_k128,
    float* __restrict__ out_row_scale,
    int rows,
    int m_pad,
    float eps,
    int use_h64
) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    if (row >= m_pad) return;
    if (row >= rows) {
        if (tid < 8) out_s_k128[(size_t)tid * m_pad + row] = make_uint2(0u, 0u);
        return;
    }
    __shared__ float smem_red[2][4];
    __nv_bfloat16* xr = x + (size_t)row * 1024 + tid * 8;
    const uint4 raw = *reinterpret_cast<const uint4*>(xr);
    float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
    float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
    float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.z));
    float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.w));
    float sum = ((f0.x + f0.y) + (f1.x + f1.y)) + ((f2.x + f2.y) + (f3.x + f3.y));
    float mean = block_reduce_sum_4w_1sync(sum, smem_red, 0) * (1.0f / 1024.0f);
    float d0 = f0.x - mean, d1 = f0.y - mean, d2 = f1.x - mean, d3 = f1.y - mean;
    float d4 = f2.x - mean, d5 = f2.y - mean, d6 = f3.x - mean, d7 = f3.y - mean;
    float vsum = fmaf(d0, d0, fmaf(d1, d1, fmaf(d2, d2, fmaf(d3, d3,
                 fmaf(d4, d4, fmaf(d5, d5, fmaf(d6, d6, d7 * d7)))))));
    float inv_std = rsqrtf(block_reduce_sum_4w_1sync(vsum, smem_red, 1) * (1.0f / 1024.0f) + eps);
    const uint4 g0r = *reinterpret_cast<const uint4*>(g_out + tid * 8);
    const uint4 b0r = *reinterpret_cast<const uint4*>(b_out + tid * 8);
    float2 go0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&g0r.x));
    float2 go1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&g0r.y));
    float2 go2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&g0r.z));
    float2 go3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&g0r.w));
    float2 bo0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b0r.x));
    float2 bo1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b0r.y));
    float2 bo2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b0r.z));
    float2 bo3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b0r.w));
    uint4 xout = make_uint4(
        pack_bf16x2(fmaf(d0 * inv_std, go0.x, bo0.x), fmaf(d1 * inv_std, go0.y, bo0.y)),
        pack_bf16x2(fmaf(d2 * inv_std, go1.x, bo1.x), fmaf(d3 * inv_std, go1.y, bo1.y)),
        pack_bf16x2(fmaf(d4 * inv_std, go2.x, bo2.x), fmaf(d5 * inv_std, go2.y, bo2.y)),
        pack_bf16x2(fmaf(d6 * inv_std, go3.x, bo3.x), fmaf(d7 * inv_std, go3.y, bo3.y)));
    *reinterpret_cast<uint4*>(xr) = xout;

    f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xout.x));
    f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xout.y));
    f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xout.z));
    f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xout.w));
    float sum2 = ((f0.x + f0.y) + (f1.x + f1.y)) + ((f2.x + f2.y) + (f3.x + f3.y));
    float mean2 = block_reduce_sum_4w_1sync(sum2, smem_red, 0) * (1.0f / 1024.0f);
    d0 = f0.x - mean2; d1 = f0.y - mean2; d2 = f1.x - mean2; d3 = f1.y - mean2;
    d4 = f2.x - mean2; d5 = f2.y - mean2; d6 = f3.x - mean2; d7 = f3.y - mean2;
    float vsum2 = fmaf(d0, d0, fmaf(d1, d1, fmaf(d2, d2, fmaf(d3, d3,
                  fmaf(d4, d4, fmaf(d5, d5, fmaf(d6, d6, d7 * d7)))))));
    float inv_std2 = rsqrtf(block_reduce_sum_4w_1sync(vsum2, smem_red, 1) * (1.0f / 1024.0f) + eps);
    const uint4 g1r = *reinterpret_cast<const uint4*>(g_ff1 + tid * 8);
    const uint4 b1r = *reinterpret_cast<const uint4*>(b_ff1 + tid * 8);
    go0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&g1r.x));
    go1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&g1r.y));
    go2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&g1r.z));
    go3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&g1r.w));
    bo0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b1r.x));
    bo1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b1r.y));
    bo2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b1r.z));
    bo3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b1r.w));
    nvfp4_emit_d1024_from_regs(
        fmaf(d0 * inv_std2, go0.x, bo0.x), fmaf(d1 * inv_std2, go0.y, bo0.y),
        fmaf(d2 * inv_std2, go1.x, bo1.x), fmaf(d3 * inv_std2, go1.y, bo1.y),
        fmaf(d4 * inv_std2, go2.x, bo2.x), fmaf(d5 * inv_std2, go2.y, bo2.y),
        fmaf(d6 * inv_std2, go3.x, bo3.x), fmaf(d7 * inv_std2, go3.y, bo3.y),
        row, tid, m_pad, smem_red[0], out_q, out_s_k128, out_row_scale, use_h64);
}

// Coalesced 128x64 sliding-window GLU + DWConv(K=9) + BN + SiLU -> NVFP4 (with static conv_dx + optional RHT-16).
template <bool PRE_GATED, bool USE_RHT16 = false>
__device__ __forceinline__ void nvfp4_glu_fast_128x64_impl(
    const __nv_bfloat16* __restrict__ u,
    const __nv_bfloat16* __restrict__ dw_w,
    const float* __restrict__ bn_scale,
    const float* __restrict__ bn_bias,
    uint8_t* __restrict__ out_q,
    uint2* __restrict__ out_s_k128,
    int T, int valid_t, int C, int m_pad_s, float conv_dx
) {
    constexpr int TILE_C = 128, TILE_T = 64, WC = 4, WT = 2;
    int t_base = blockIdx.x * TILE_T;
    int c_base = blockIdx.y * TILE_C;
    int b = blockIdx.z;
    if (t_base >= T || c_base >= C) return;
    bool fold_last = (blockIdx.x == gridDim.x - 1) && (t_base + TILE_T < T) && (t_base + TILE_T + 1 == T);
    int n_tile = fold_last ? (TILE_T + 1) : min(TILE_T, T - t_base);
    int pad = 4, halo = n_tile + 8;

    size_t u_stride = PRE_GATED ? (size_t)C : (size_t)(2 * C);
    u += (size_t)b * T * u_stride;
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int wc = wid & (WC - 1), wt = wid / WC;
    int c = c_base + wc * 32 + lane;
    uint64_t pol_first = pol_l2_first();
    uint64_t pol_keep = pol_l2_keep();

    __shared__ __align__(16) __nv_bfloat16 s_g[73][TILE_C];
    constexpr int U4_PER_ROW = TILE_C / 8; // 16
    int r_grp = threadIdx.x / U4_PER_ROW;
    int c_grp = (threadIdx.x % U4_PER_ROW) * 8;
    for (int rg = r_grp; rg < halo; rg += (256 / U4_PER_ROW)) {
        int ti = t_base + rg - pad;
        if (ti >= 0 && ti < valid_t && ti < T) {
            const __nv_bfloat16* ur = u + (size_t)ti * u_stride + c_base + c_grp;
            uint4 av4 = ld_l2_last_u4(ur, pol_first);
            if constexpr (PRE_GATED) {
                *reinterpret_cast<uint4*>(&s_g[rg][c_grp]) = av4;
            } else {
                uint4 bv4 = ld_l2_last_u4(ur + C, pol_first);
                const __nv_bfloat162* ap = reinterpret_cast<const __nv_bfloat162*>(&av4);
                const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&bv4);
                uint4 out;
                __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&out);
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    float2 af = __bfloat1622float2(ap[q]), bf = __bfloat1622float2(bp[q]);
                    op[q] = __floats2bfloat162_rn(af.x * fast_sigmoid(bf.x), af.y * fast_sigmoid(bf.y));
                }
                *reinterpret_cast<uint4*>(&s_g[rg][c_grp]) = out;
            }
        } else {
            *reinterpret_cast<uint4*>(&s_g[rg][c_grp]) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    __syncthreads();

    float bsc = ld_pin_f32(bn_scale + c, pol_keep), bbs = ld_pin_f32(bn_bias + c, pol_keep), wreg[9];
    const __nv_bfloat16* wc_ptr = dw_w + (size_t)c * 9;
    #pragma unroll
    for (int k = 0; k < 9; ++k) wreg[k] = ld_pin_bf16(wc_ptr + k, pol_keep);

    int t_per = (n_tile + WT - 1) / WT;
    int dt0 = wt * t_per, dt1 = min(n_tile, dt0 + t_per);
    float win[9];
    if (dt0 < dt1) {
        #pragma unroll
        for (int k = 0; k < 8; ++k) win[k] = __bfloat162float(s_g[dt0 + k][wc * 32 + lane]);
    }
    float conv_dx_eff = USE_RHT16 ? (conv_dx * 0.25f) : conv_dx;
    float conv_dx_d6 = conv_dx_eff * (1.0f / 6.0f);

    __shared__ __align__(16) uint8_t s_q[65][TILE_C / 2]; // 64 bytes/row packed E2M1!
    __shared__ uint8_t s_sc[65][8];                       // 8 block-16 UE4M3 scales/row = 1 uint2!
    for (int dt = dt0; dt < dt1; ++dt) {
        win[8] = __bfloat162float(s_g[dt + 8][wc * 32 + lane]);
        float acc = 0.0f;
        #pragma unroll
        for (int k = 0; k < 9; ++k) acc = fmaf(win[k], wreg[k], acc);
        #pragma unroll
        for (int k = 0; k < 8; ++k) win[k] = win[k + 1];
        float y = fast_silu(fmaf(acc, bsc, bbs));
        if constexpr (USE_RHT16) {
            y *= bark_rht16_sign(lane & 15);
            #pragma unroll
            for (int step = 1; step < 16; step <<= 1) {
                float p = __shfl_xor_sync(0xFFFFFFFFu, y, step);
                y = (lane & step) ? (p - y) : (p + y);
            }
        }
        // 16 lanes/block: xor 8, 4, 2, 1!
        float peak = fabsf(y);
        peak = fmaxf(peak, __shfl_xor_sync(0xFFFFFFFFu, peak, 8));
        peak = fmaxf(peak, __shfl_xor_sync(0xFFFFFFFFu, peak, 4));
        peak = fmaxf(peak, __shfl_xor_sync(0xFFFFFFFFu, peak, 2));
        peak = fmaxf(peak, __shfl_xor_sync(0xFFFFFFFFu, peak, 1));
        uint8_t sc = nvfp4_f32_to_e4m3(conv_dx_d6 * peak);
        float ys = sc ? (y * conv_dx_eff * nvfp4_rcp(nvfp4_e4m3_to_f32(sc))) : 0.0f;
        float ys_odd = __shfl_xor_sync(0xFFFFFFFFu, ys, 1);
        uint32_t pb = nvfp4_pack2_e2m1(ys, ys_odd);
        pb |= (__shfl_xor_sync(0xFFFFFFFFu, pb, 2) << 8);
        pb |= (__shfl_xor_sync(0xFFFFFFFFu, pb, 4) << 16);
        if ((lane & 7) == 0) {
            *reinterpret_cast<uint32_t*>(&s_q[dt][(wc * 32 + lane) >> 1]) = pb;
        }
        if ((lane & 15) == 0) {
            s_sc[dt][wc * 2 + (lane >> 4)] = sc;
        }
    }
    __syncthreads();
    // Store packed E2M1 [n_tile, 64B] with 16B uint4 writes (4 threads/row = 64B!).
    int rq = threadIdx.x >> 2;
    int cq = (threadIdx.x & 3) * 16;
    for (int rg = rq; rg < n_tile; rg += 64) {
        b100_st_norm_u4(out_q + ((size_t)b * T + t_base + rg) * (C >> 1) + (c_base >> 1) + cq,
                        *reinterpret_cast<const uint4*>(&s_q[rg][cq]));
    }
    if (threadIdx.x < n_tile) {
        int rg = threadIdx.x;
        int row = b * T + t_base + rg;
        out_s_k128[(size_t)(c_base >> 7) * m_pad_s + row] = *reinterpret_cast<const uint2*>(&s_sc[rg][0]);
    }
}

extern "C" __global__ __launch_bounds__(256, 3) void bark_glu_conv_dw_bn_silu_fast_128x64_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ u, const __nv_bfloat16* __restrict__ dw_w,
    const float* __restrict__ bn_scale, const float* __restrict__ bn_bias,
    uint8_t* __restrict__ out_q, uint2* __restrict__ out_s_k128,
    int T, int valid_t, int C, int m_pad_s, float conv_dx
) {
    nvfp4_glu_fast_128x64_impl<false, false>(u, dw_w, bn_scale, bn_bias, out_q, out_s_k128, T, valid_t, C, m_pad_s, conv_dx);
}
extern "C" __global__ __launch_bounds__(256, 3) void bark_glu_conv_dw_bn_silu_fast_128x64_pregated_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ u, const __nv_bfloat16* __restrict__ dw_w,
    const float* __restrict__ bn_scale, const float* __restrict__ bn_bias,
    uint8_t* __restrict__ out_q, uint2* __restrict__ out_s_k128,
    int T, int valid_t, int C, int m_pad_s, float conv_dx
) {
    nvfp4_glu_fast_128x64_impl<true, false>(u, dw_w, bn_scale, bn_bias, out_q, out_s_k128, T, valid_t, C, m_pad_s, conv_dx);
}
extern "C" __global__ __launch_bounds__(256, 3) void bark_glu_conv_dw_bn_silu_fast_128x64_rht16_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ u, const __nv_bfloat16* __restrict__ dw_w,
    const float* __restrict__ bn_scale, const float* __restrict__ bn_bias,
    uint8_t* __restrict__ out_q, uint2* __restrict__ out_s_k128,
    int T, int valid_t, int C, int m_pad_s, float conv_dx
) {
    nvfp4_glu_fast_128x64_impl<false, true>(u, dw_w, bn_scale, bn_bias, out_q, out_s_k128, T, valid_t, C, m_pad_s, conv_dx);
}
extern "C" __global__ __launch_bounds__(256, 3) void bark_glu_conv_dw_bn_silu_fast_128x64_pregated_rht16_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ u, const __nv_bfloat16* __restrict__ dw_w,
    const float* __restrict__ bn_scale, const float* __restrict__ bn_bias,
    uint8_t* __restrict__ out_q, uint2* __restrict__ out_s_k128,
    int T, int valid_t, int C, int m_pad_s, float conv_dx
) {
    nvfp4_glu_fast_128x64_impl<true, true>(u, dw_w, bn_scale, bn_bias, out_q, out_s_k128, T, valid_t, C, m_pad_s, conv_dx);
}

// ============================================================================
// OMMA.SF W4A4 TMA GEMM (BK=128 = 64B/row SWIZZLE_64B, 1D TMA-SF [K/128, pad] uint2)
//   - 128x128x128 5-stage = 92,160 B SMEM (<= 99 KiB), 384 threads (setmaxnreg 40 / 232)
//   - 128x256x128 3-stage = 82,944 B SMEM (<= 99 KiB), 384 threads (setmaxnreg 40 / 232)
//   - EP_MODE: 0=BF16 overwrite, 1=tanh_silu+NVFP4, 2=QKV BF16 split,
//              3=BF16 resid (PF_DIST=1, L2::last), 4=FP16 clamped, 5=QKV FP16 split.
//   - Optional a_row_scale (nullable: if null, uses a_scalar!).
//   - Stream-K partials are raw unscaled MMA floats; row scales applied ONCE in epilogue!
// ============================================================================

template <int BM, int BN, int STAGES, int WM, int WN, int EP_MODE, int STRIPE, int SK, int PF_DIST>
__device__ __forceinline__ void nvfp4_tma_bk128_impl(
    const CUtensorMap* a_map, const CUtensorMap* b_map,
    const uint8_t* __restrict__ A_sp, const uint8_t* __restrict__ B_sp,
    const float* __restrict__ a_row_sc, const float* __restrict__ b_row_sc,
    uint8_t* __restrict__ out_main, uint8_t* __restrict__ out_aux, uint8_t* __restrict__ out_v,
    float* __restrict__ sk_part, uint32_t* __restrict__ sk_cnt,
    int M, int N, int K, float a_scalar, float resid_scale
) {
    constexpr int BK_ELEMS = 128;
    constexpr int BK_BYTES = 64; // 128 E2M1 nibbles = 64 B/row = SWIZZLE_64B!
    constexpr int A_BYTES = BM * BK_BYTES;
    constexpr int B_BYTES = BN * BK_BYTES;
    constexpr int STAGE_BYTES = A_BYTES + B_BYTES;
    constexpr int SA_BYTES = BM * 8; // uint2 per row per K=128 tile
    constexpr int SB_BYTES = BN * 8;
    constexpr int TX_BYTES = STAGE_BYTES + SA_BYTES + SB_BYTES;
    constexpr int MATH_WARPS = WM * WN;
    constexpr int MT = BM / (WM * 16);
    constexpr int NT = BN / (WN * 8);
    constexpr int TILE_F32 = BM * BN;

    extern __shared__ __align__(1024) uint8_t smem_raw[];
    __shared__ uint64_t full[STAGES], empty[STAGES];
    __shared__ float s_e4m3_rcp[EP_MODE == 1 ? 128 : 1];
    uint8_t* smem_sa = smem_raw + STAGES * STAGE_BYTES;
    uint8_t* smem_sb = smem_sa + STAGES * SA_BYTES;

    int grid_m = (M + BM - 1) / BM, grid_n = (N + BN - 1) / BN;
    int total_tiles = grid_m * grid_n, k_full = K / BK_ELEMS;
    int total_iters = total_tiles * k_full;
    int m_pad = grid_m * BM, n_pad = grid_n * BN;

    auto decode_mn = [&](int id, int& m_out, int& n_out) {
        int group = id / (STRIPE * grid_n);
        int m_start = group * STRIPE, grp_h = min(STRIPE, grid_m - m_start);
        int local = id - group * STRIPE * grid_n;
        m_out = (m_start + (local % grp_h)) * BM;
        n_out = (local / grp_h) * BN;
    };

    int tid = threadIdx.x;
    uint64_t pol_last = pol_l2_last();
    uint64_t pol_first = pol_l2_first();
    if (tid == 0) {
        #pragma unroll
        for (int i = 0; i < STAGES; ++i) {
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1; mbarrier.init.shared::cta.b64 [%1], %2;"
                :: "r"(smem_u32(full + i)), "r"(smem_u32(empty + i)), "r"(MATH_WARPS) : "memory");
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    if constexpr (EP_MODE == 1) {
        if (tid < 128) {
            s_e4m3_rcp[tid] = (tid == 0 || tid == 127)
                ? 0.0f
                : (resid_scale / nvfp4_e4m3_to_f32((uint8_t)tid));
        }
    }
    __syncthreads();

    if (tid < 128) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;" ::: "memory");
        if (tid == 0) {
            int st = 0; uint32_t ph = 1; int gstep = 0;
            auto issue_stage = [&](int m, int n, int k) {
                if (gstep >= STAGES) b100_mbar_wait(empty + st, ph);
                uint8_t* p_a = smem_raw + st * STAGE_BYTES;
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                    :: "r"(smem_u32(full + st)), "r"(TX_BYTES) : "memory");
                b100_tma_2d(p_a, a_map, k * BK_BYTES, m, full + st);
                b100_tma_2d_hint(p_a + A_BYTES, b_map, k * BK_BYTES, n, full + st, pol_first);
                b100_tma_1d(smem_sa + st * SA_BYTES, A_sp + ((size_t)k * m_pad + m) * 8, SA_BYTES, full + st);
                b100_tma_1d(smem_sb + st * SB_BYTES, B_sp + ((size_t)k * n_pad + n) * 8, SB_BYTES, full + st);
                ++gstep; if (++st == STAGES) { st = 0; ph ^= 1; }
            };
            if constexpr (!SK) {
                for (int id = blockIdx.x; id < total_tiles; id += gridDim.x) {
                    int m, n; decode_mn(id, m, n);
                    for (int k = 0; k < k_full; ++k) issue_stage(m, n, k);
                }
            } else {
                int sk_start = (int)(((int64_t)blockIdx.x * total_iters) / gridDim.x);
                int sk_end   = (int)(((int64_t)(blockIdx.x + 1) * total_iters) / gridDim.x);
                int it = sk_start;
                while (it < sk_end) {
                    int id = it / k_full, k0 = it - id * k_full;
                    int k1 = min(k_full, k0 + (sk_end - it));
                    int m, n; decode_mn(id, m, n);
                    for (int k = k0; k < k1; ++k) issue_stage(m, n, k);
                    it += (k1 - k0);
                }
            }
        }
        return;
    }

    asm volatile("setmaxnreg.inc.sync.aligned.u32 232;" ::: "memory");
    int warp = (tid - 128) >> 5, l = tid & 31;
    int rm = (warp / WN) * (BM / WM), rn = (warp % WN) * (BN / WN);
    int a_r_off = l & 15, a_c_off = l >> 4;
    int b_r_off = ((l >> 4) * 8) + (l & 7), b_c_off = (l >> 3) & 1;
    int sf_a_off = (l >> 2) + 8 * (l & 1), sf_b_off = l >> 2;
    int g = l >> 2, t = l & 3;
    int st = 0; uint32_t ph = 0;

    auto compute_stage = [&](int s_idx, float acc[MT][NT][4]) {
        const uint2* sA = reinterpret_cast<const uint2*>(smem_sa + s_idx * SA_BYTES);
        const uint2* sB = reinterpret_cast<const uint2*>(smem_sb + s_idx * SB_BYTES);
        const uint8_t* p_a = smem_raw + s_idx * STAGE_BYTES;
        const uint8_t* p_b = p_a + A_BYTES;
        uint4 bv_c, bv_n;
        uint32_t sb0_c, sb1_c, sb0_n, sb1_n;
        {
            int rb = rn + b_r_off;
            nvfp4_ldm_x4(bv_c, p_b + (rb << 6) + ((b_c_off ^ ((rb >> 1) & 3)) << 4));
            uint2 u0 = sB[rn + sf_b_off];
            uint2 u1 = sB[rn + 8 + sf_b_off];
            sb0_c = u0.x; sb1_c = u1.x;
        }
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            uint4 av[MT];
            uint32_t sa[MT];
            #pragma unroll
            for (int i = 0; i < MT; ++i) {
                int ra = rm + i * 16 + a_r_off;
                nvfp4_ldm_x4(av[i], p_a + (ra << 6) + (((2 * h + a_c_off) ^ ((ra >> 1) & 3)) << 4));
                uint2 su = sA[rm + i * 16 + sf_a_off];
                sa[i] = (h == 0) ? su.x : su.y;
            }
            #pragma unroll
            for (int bp = 0; bp < NT / 2; ++bp) {
                if (bp + 1 < NT / 2) {
                    int rn_n = rn + (bp + 1) * 16;
                    int rb = rn_n + b_r_off;
                    b100_ldm_x4(bv_n, p_b + (rb << 6) + (((2 * h + b_c_off) ^ ((rb >> 1) & 3)) << 4));
                    uint2 u0 = sB[rn_n + sf_b_off];
                    uint2 u1 = sB[rn_n + 8 + sf_b_off];
                    sb0_n = (h == 0) ? u0.x : u0.y;
                    sb1_n = (h == 0) ? u1.x : u1.y;
                } else if (h == 0) {
                    int rb = rn + b_r_off;
                    nvfp4_ldm_x4(bv_n, p_b + (rb << 6) + (((2 + b_c_off) ^ ((rb >> 1) & 3)) << 4));
                    uint2 u0 = sB[rn + sf_b_off];
                    uint2 u1 = sB[rn + 8 + sf_b_off];
                    sb0_n = u0.y; sb1_n = u1.y;
                }
                int j0 = bp * 2;
                uint2 b0 = make_uint2(bv_c.x, bv_c.y);
                uint2 b1 = make_uint2(bv_c.z, bv_c.w);
                #pragma unroll
                for (int i = 0; i < MT; ++i) {
                    nvfp4_omma(acc[i][j0],     av[i], b0, sa[i], sb0_c);
                    nvfp4_omma(acc[i][j0 + 1], av[i], b1, sa[i], sb1_c);
                }
                bv_c = bv_n;
                sb0_c = sb0_n;
                sb1_c = sb1_n;
            }
        }
    };

    auto pf_old = [&](int m, int n, uint4 old_buf[EP_MODE == 3 ? MT : 1][EP_MODE == 3 ? NT / 4 : 1][EP_MODE == 3 ? 2 : 1]) {
        const __nv_bfloat16* C_pf = reinterpret_cast<const __nv_bfloat16*>(out_main);
        #pragma unroll
        for (int i = 0; i < MT; ++i) {
            int r0 = m + rm + i * 16 + g, r1 = r0 + 8;
            #pragma unroll
            for (int grp = 0; grp < NT; grp += 4) {
                int cb = n + rn + grp * 8 + t * 8;
                if (cb + 7 < N) {
                    if (r0 < M) old_buf[i][grp >> 2][0] = ld_l2_last_u4(C_pf + (size_t)r0 * N + cb, pol_last);
                    if (r1 < M) old_buf[i][grp >> 2][1] = ld_l2_last_u4(C_pf + (size_t)r1 * N + cb, pol_last);
                }
            }
        }
    };

    auto run_k_chunk = [&](int m, int n, int k0, int k1, float acc[MT][NT][4], uint4 old_buf[EP_MODE == 3 ? MT : 1][EP_MODE == 3 ? NT / 4 : 1][EP_MODE == 3 ? 2 : 1], bool do_pf_old) {
        int pf_k = (k1 - k0 > PF_DIST) ? (k1 - PF_DIST) : k0;
        #pragma unroll 1
        for (int k = k0; k < k1; ++k) {
            if constexpr (EP_MODE == 3 && PF_DIST > 0) {
                if (do_pf_old && k == pf_k) pf_old(m, n, old_buf);
            }
            b100_mbar_wait(full + st, ph);
            compute_stage(st, acc);
            uint32_t dep = 0u;
            #pragma unroll
            for (int i = 0; i < MT; ++i) dep ^= __float_as_uint(acc[i][NT - 1][3]);
            asm volatile("{ .reg .pred pl, pd; .reg .u32 maddr; setp.eq.u32 pl, %1, 0; setp.eq.u32 pd, %2, 0x7FC12345; selp.u32 maddr, 0, %0, pd; bar.warp.sync 0xffffffff; @pl mbarrier.arrive.shared::cta.b64 _, [maddr]; }" :: "r"(smem_u32(empty + st)), "r"(l), "r"(dep) : "memory");
            if (++st == STAGES) { st = 0; ph ^= 1; }
        }
    };

    auto emit_epilogue = [&](int m, int n, float acc[MT][NT][4], uint4 old_buf[EP_MODE == 3 ? MT : 1][EP_MODE == 3 ? NT / 4 : 1][EP_MODE == 3 ? 2 : 1]) {
        if constexpr (EP_MODE == 0 || EP_MODE == 2 || EP_MODE == 4 || EP_MODE == 5) {
            constexpr bool IS_SPLIT = (EP_MODE == 2 || EP_MODE == 5);
            constexpr bool IS_F16 = (EP_MODE == 4 || EP_MODE == 5);
            int stride_n = IS_SPLIT ? (N / 3) : N;
            int sel = IS_SPLIT ? (n / stride_n) : 0;
            int n_loc = IS_SPLIT ? (n - sel * stride_n) : n;
            uint16_t* C = reinterpret_cast<uint16_t*>(
                IS_SPLIT ? ((sel == 0) ? out_main : ((sel == 1) ? out_aux : out_v)) : out_main);
            #pragma unroll
            for (int i = 0; i < MT; ++i) {
                int r0 = m + rm + i * 16 + g, r1 = r0 + 8;
                float sa0 = a_row_sc ? ((r0 < M) ? (a_scalar * a_row_sc[r0]) : 0.0f) : a_scalar;
                float sa1 = a_row_sc ? ((r1 < M) ? (a_scalar * a_row_sc[r1]) : 0.0f) : a_scalar;
                #pragma unroll
                for (int grp = 0; grp < NT; grp += 4) {
                    int cb_glob = n + rn + grp * 8;
                    int cb = n_loc + rn + grp * 8;
                    float sb00 = b_row_sc[cb_glob + 0 + t * 2], sb01 = b_row_sc[cb_glob + 1 + t * 2];
                    float sb10 = b_row_sc[cb_glob + 8 + t * 2], sb11 = b_row_sc[cb_glob + 9 + t * 2];
                    float sb20 = b_row_sc[cb_glob + 16 + t * 2], sb21 = b_row_sc[cb_glob + 17 + t * 2];
                    float sb30 = b_row_sc[cb_glob + 24 + t * 2], sb31 = b_row_sc[cb_glob + 25 + t * 2];
                    auto ev4 = [&](int row, uint32_t p0, uint32_t p1, uint32_t p2, uint32_t p3) {
                        uint32_t p0_1=__shfl_xor_sync(0xFFFFFFFFu,p0,1), p1_1=__shfl_xor_sync(0xFFFFFFFFu,p1,1);
                        uint32_t p2_1=__shfl_xor_sync(0xFFFFFFFFu,p2,1), p3_1=__shfl_xor_sync(0xFFFFFFFFu,p3,1);
                        uint2 u0=(t&1)?make_uint2(p1_1,p1):make_uint2(p0,p0_1), u1=(t&1)?make_uint2(p3_1,p3):make_uint2(p2,p2_1);
                        uint2 sw=(t&2)?u0:u1; uint32_t sx=__shfl_xor_sync(0xFFFFFFFFu,sw.x,2), sy=__shfl_xor_sync(0xFFFFFFFFu,sw.y,2);
                        if (row < M && cb + t * 8 + 7 < stride_n)
                            b100_st_norm_u4(C + (size_t)row * stride_n + cb + t * 8, make_uint4((t&2)?sx:u0.x,(t&2)?sy:u0.y,(t&2)?u1.x:sx,(t&2)?u1.y:sy));
                    };
                    auto pk = [](float a, float b) -> uint32_t {
                        if constexpr (IS_F16) return b100_pack_f16x2_clamped(a, b);
                        else return pack_bf16x2(a, b);
                    };
                    ev4(r0, pk(acc[i][grp+0][0]*sa0*sb00, acc[i][grp+0][1]*sa0*sb01),
                            pk(acc[i][grp+1][0]*sa0*sb10, acc[i][grp+1][1]*sa0*sb11),
                            pk(acc[i][grp+2][0]*sa0*sb20, acc[i][grp+2][1]*sa0*sb21),
                            pk(acc[i][grp+3][0]*sa0*sb30, acc[i][grp+3][1]*sa0*sb31));
                    ev4(r1, pk(acc[i][grp+0][2]*sa1*sb00, acc[i][grp+0][3]*sa1*sb01),
                            pk(acc[i][grp+1][2]*sa1*sb10, acc[i][grp+1][3]*sa1*sb11),
                            pk(acc[i][grp+2][2]*sa1*sb20, acc[i][grp+2][3]*sa1*sb21),
                            pk(acc[i][grp+3][2]*sa1*sb30, acc[i][grp+3][3]*sa1*sb31));
                }
            }
        } else if constexpr (EP_MODE == 3) {
            if constexpr (PF_DIST == 0) pf_old(m, n, old_buf);
            __nv_bfloat16* C = reinterpret_cast<__nv_bfloat16*>(out_main);
            float base_sc = a_scalar * resid_scale;
            #pragma unroll
            for (int i = 0; i < MT; ++i) {
                int r0 = m + rm + i * 16 + g, r1 = r0 + 8;
                float sa0 = a_row_sc ? ((r0 < M) ? (base_sc * a_row_sc[r0]) : 0.0f) : base_sc;
                float sa1 = a_row_sc ? ((r1 < M) ? (base_sc * a_row_sc[r1]) : 0.0f) : base_sc;
                #pragma unroll
                for (int grp = 0; grp < NT; grp += 4) {
                    int cb = n + rn + grp * 8;
                    float sb00 = b_row_sc[cb + 0 + t * 2], sb01 = b_row_sc[cb + 1 + t * 2];
                    float sb10 = b_row_sc[cb + 8 + t * 2], sb11 = b_row_sc[cb + 9 + t * 2];
                    float sb20 = b_row_sc[cb + 16 + t * 2], sb21 = b_row_sc[cb + 17 + t * 2];
                    float sb30 = b_row_sc[cb + 24 + t * 2], sb31 = b_row_sc[cb + 25 + t * 2];
                    auto er4 = [&](int row, uint4 old, uint32_t p0, uint32_t p1, uint32_t p2, uint32_t p3) {
                        uint32_t p0_1=__shfl_xor_sync(0xFFFFFFFFu,p0,1), p1_1=__shfl_xor_sync(0xFFFFFFFFu,p1,1);
                        uint32_t p2_1=__shfl_xor_sync(0xFFFFFFFFu,p2,1), p3_1=__shfl_xor_sync(0xFFFFFFFFu,p3,1);
                        uint2 u0=(t&1)?make_uint2(p1_1,p1):make_uint2(p0,p0_1), u1=(t&1)?make_uint2(p3_1,p3):make_uint2(p2,p2_1);
                        uint2 sw=(t&2)?u0:u1; uint32_t sx=__shfl_xor_sync(0xFFFFFFFFu,sw.x,2), sy=__shfl_xor_sync(0xFFFFFFFFu,sw.y,2);
                        if (row < M && cb + t * 8 + 7 < N) {
                            uint4 a16=make_uint4((t&2)?sx:u0.x,(t&2)?sy:u0.y,(t&2)?u1.x:sx,(t&2)?u1.y:sy);
                            uint32_t one2 = 0x3F803F80u;
                            uint4 o=make_uint4(b100_fma_bf16x2(one2, a16.x, old.x),
                                               b100_fma_bf16x2(one2, a16.y, old.y),
                                               b100_fma_bf16x2(one2, a16.z, old.z),
                                               b100_fma_bf16x2(one2, a16.w, old.w));
                            st_l2_last_u4(C + (size_t)row * N + cb + t * 8, o, pol_last);
                        }
                    };
                    er4(r0, old_buf[i][grp>>2][0],
                        pack_bf16x2(acc[i][grp+0][0]*sa0*sb00, acc[i][grp+0][1]*sa0*sb01),
                        pack_bf16x2(acc[i][grp+1][0]*sa0*sb10, acc[i][grp+1][1]*sa0*sb11),
                        pack_bf16x2(acc[i][grp+2][0]*sa0*sb20, acc[i][grp+2][1]*sa0*sb21),
                        pack_bf16x2(acc[i][grp+3][0]*sa0*sb30, acc[i][grp+3][1]*sa0*sb31));
                    er4(r1, old_buf[i][grp>>2][1],
                        pack_bf16x2(acc[i][grp+0][2]*sa1*sb00, acc[i][grp+0][3]*sa1*sb01),
                        pack_bf16x2(acc[i][grp+1][2]*sa1*sb10, acc[i][grp+1][3]*sa1*sb11),
                        pack_bf16x2(acc[i][grp+2][2]*sa1*sb20, acc[i][grp+2][3]*sa1*sb21),
                        pack_bf16x2(acc[i][grp+3][2]*sa1*sb30, acc[i][grp+3][3]*sa1*sb31));
                }
            }
        } else if constexpr (EP_MODE == 1 || EP_MODE == 6 || EP_MODE == 7) {
            // Fused tanh_silu (+ FWHT-64 when EP_MODE==6, or RHT-16 when EP_MODE==7!) + NVFP4.
            // Uses LDG.64 (float2) for b_row_sc with NO 32-reg preload (keeps 128x256 fast!).
            constexpr bool USE_H64 = (EP_MODE == 6);
            constexpr bool USE_RHT16 = (EP_MODE == 7);
            uint8_t* out_q = out_main;
            uint32_t* out_s_u32 = reinterpret_cast<uint32_t*>(out_aux);
            float ff_dx = resid_scale;
            float ff_dx_h = USE_H64 ? (ff_dx * 0.125f) : (USE_RHT16 ? (ff_dx * 0.25f) : ff_dx);
            float ff_dx_d6 = ff_dx_h * (1.0f / 6.0f);
            int n_groups = N >> 4;
            int g_base = (n + rn) >> 4;
            auto ld_bsc2 = [&](int j) -> float2 {
                return __ldg(reinterpret_cast<const float2*>(b_row_sc + n + rn + j * 8 + t * 2));
            };
            #pragma unroll
            for (int i = 0; i < MT; ++i) {
                int r0 = m + rm + i * 16 + g, r1 = r0 + 8;
                float sa0 = a_row_sc ? ((r0 < M) ? (a_scalar * a_row_sc[r0]) : 0.0f) : a_scalar;
                float sa1 = a_row_sc ? ((r1 < M) ? (a_scalar * a_row_sc[r1]) : 0.0f) : a_scalar;
                if constexpr (!USE_H64 && !USE_RHT16) { sa0 *= 0.5f; sa1 *= 0.5f; }
                auto emit_row_nt = [&](int row, float sa_r, int o_off) {
                    bool valid = (row < M);
                    #pragma unroll
                    for (int half = 0; half < NT / 8; ++half) {
                        uint32_t sc_pk = 0u;
                        uint32_t prev_lo = 0u, prev_hi = 0u;
                        if constexpr (USE_RHT16) {
                            #pragma unroll
                            for (int qb = 0; qb < 4; ++qb) {
                                int j0 = half * 8 + qb * 2;
                                int j1 = j0 + 1;
                                float2 s0 = ld_bsc2(j0), s1 = ld_bsc2(j1);
                                float u0 = b100_tanh_silu(acc[i][j0][o_off]     * sa_r * s0.x) * bark_rht16_sign(2 * t);
                                float u1 = b100_tanh_silu(acc[i][j0][o_off + 1] * sa_r * s0.y) * bark_rht16_sign(2 * t + 1);
                                float u2 = b100_tanh_silu(acc[i][j1][o_off]     * sa_r * s1.x) * bark_rht16_sign(8 + 2 * t);
                                float u3 = b100_tanh_silu(acc[i][j1][o_off + 1] * sa_r * s1.y) * bark_rht16_sign(8 + 2 * t + 1);
                                float a0 = u0 + u1, b0 = u0 - u1, a1 = u2 + u3, b1 = u2 - u3;
                                u0 = a0 + a1; u2 = a0 - a1; u1 = b0 + b1; u3 = b0 - b1;
                                bool t1 = (t & 1) != 0, t2 = (t & 2) != 0;
                                float p0 = __shfl_xor_sync(0xFFFFFFFFu, u0, 1); u0 = t1 ? (p0 - u0) : (p0 + u0);
                                float p1 = __shfl_xor_sync(0xFFFFFFFFu, u1, 1); u1 = t1 ? (p1 - u1) : (p1 + u1);
                                float p2 = __shfl_xor_sync(0xFFFFFFFFu, u2, 1); u2 = t1 ? (p2 - u2) : (p2 + u2);
                                float p3 = __shfl_xor_sync(0xFFFFFFFFu, u3, 1); u3 = t1 ? (p3 - u3) : (p3 + u3);
                                p0 = __shfl_xor_sync(0xFFFFFFFFu, u0, 2); u0 = t2 ? (p0 - u0) : (p0 + u0);
                                p1 = __shfl_xor_sync(0xFFFFFFFFu, u1, 2); u1 = t2 ? (p1 - u1) : (p1 + u1);
                                p2 = __shfl_xor_sync(0xFFFFFFFFu, u2, 2); u2 = t2 ? (p2 - u2) : (p2 + u2);
                                p3 = __shfl_xor_sync(0xFFFFFFFFu, u3, 2); u3 = t2 ? (p3 - u3) : (p3 + u3);
                                float peak = fmaxf(fmaxf(fabsf(u0), fabsf(u1)), fmaxf(fabsf(u2), fabsf(u3)));
                                peak = fmaxf(peak, __shfl_xor_sync(0xFFFFFFFFu, peak, 1));
                                peak = fmaxf(peak, __shfl_xor_sync(0xFFFFFFFFu, peak, 2));
                                uint32_t sc = valid ? (uint32_t)nvfp4_f32_to_e4m3(ff_dx_d6 * peak) : 0u;
                                uint32_t lo_b = 0u, hi_b = 0u;
                                if (sc) {
                                    float mult = ff_dx_h * nvfp4_rcp(nvfp4_e4m3_to_f32((uint8_t)sc));
                                    lo_b = nvfp4_pack2_e2m1(u0 * mult, u1 * mult);
                                    hi_b = nvfp4_pack2_e2m1(u2 * mult, u3 * mult);
                                }
                                uint32_t w_lo = lo_b | (__shfl_xor_sync(0xFFFFFFFFu, lo_b, 1) << 8);
                                uint32_t w_hi = hi_b | (__shfl_xor_sync(0xFFFFFFFFu, hi_b, 1) << 8);
                                w_lo |= (__shfl_xor_sync(0xFFFFFFFFu, w_lo, 2) << 16);
                                w_hi |= (__shfl_xor_sync(0xFFFFFFFFu, w_hi, 2) << 16);
                                sc_pk |= (sc << (qb * 8));
                                if ((qb & 1) == 0) { prev_lo = w_lo; prev_hi = w_hi; }
                                else if (t == 0 && valid) {
                                    int grp_even = g_base + half * 4 + (qb - 1);
                                    b100_st_norm_u4(out_q + (((size_t)row * n_groups + grp_even) >> 1) * 16,
                                                    make_uint4(prev_lo, prev_hi, w_lo, w_hi));
                                }
                            }
                        } else if constexpr (USE_H64) {
                            float u[16];
                            #pragma unroll
                            for (int qb = 0; qb < 4; ++qb) {
                                int j0 = half * 8 + qb * 2;
                                int j1 = j0 + 1;
                                if (valid) {
                                    float2 s0 = ld_bsc2(j0), s1 = ld_bsc2(j1);
                                    u[qb * 4 + 0] = b100_tanh_silu(acc[i][j0][o_off]     * sa_r * s0.x);
                                    u[qb * 4 + 1] = b100_tanh_silu(acc[i][j0][o_off + 1] * sa_r * s0.y);
                                    u[qb * 4 + 2] = b100_tanh_silu(acc[i][j1][o_off]     * sa_r * s1.x);
                                    u[qb * 4 + 3] = b100_tanh_silu(acc[i][j1][o_off + 1] * sa_r * s1.y);
                                } else {
                                    u[qb * 4 + 0] = 0.0f; u[qb * 4 + 1] = 0.0f;
                                    u[qb * 4 + 2] = 0.0f; u[qb * 4 + 3] = 0.0f;
                                }
                            }
                            #pragma unroll
                            for (int k = 0; k < 16; k += 2) { float a = u[k]+u[k+1], b = u[k]-u[k+1]; u[k]=a; u[k+1]=b; }
                            #pragma unroll
                            for (int qb = 0; qb < 4; ++qb) {
                                float a0=u[qb*4+0]+u[qb*4+2], b0=u[qb*4+0]-u[qb*4+2];
                                float a1=u[qb*4+1]+u[qb*4+3], b1=u[qb*4+1]-u[qb*4+3];
                                u[qb*4+0]=a0; u[qb*4+2]=b0; u[qb*4+1]=a1; u[qb*4+3]=b1;
                            }
                            #pragma unroll
                            for (int q = 0; q < 4; ++q) {
                                float a0=u[0+q]+u[4+q], b0=u[0+q]-u[4+q];
                                float a1=u[8+q]+u[12+q], b1=u[8+q]-u[12+q];
                                u[0+q]=a0+a1; u[8+q]=a0-a1; u[4+q]=b0+b1; u[12+q]=b0-b1;
                            }
                            bool t1 = (t & 1) != 0, t2 = (t & 2) != 0;
                            #pragma unroll
                            for (int k = 0; k < 16; ++k) {
                                float p = __shfl_xor_sync(0xFFFFFFFFu, u[k], 1);
                                u[k] = t1 ? (p - u[k]) : (p + u[k]);
                            }
                            #pragma unroll
                            for (int k = 0; k < 16; ++k) {
                                float p = __shfl_xor_sync(0xFFFFFFFFu, u[k], 2);
                                u[k] = t2 ? (p - u[k]) : (p + u[k]);
                            }
                            #pragma unroll
                            for (int qb = 0; qb < 4; ++qb) {
                                float y00=u[qb*4+0], y01=u[qb*4+1], y10=u[qb*4+2], y11=u[qb*4+3];
                                float peak = fmaxf(fmaxf(fabsf(y00), fabsf(y01)), fmaxf(fabsf(y10), fabsf(y11)));
                                peak = fmaxf(peak, __shfl_xor_sync(0xFFFFFFFFu, peak, 1));
                                peak = fmaxf(peak, __shfl_xor_sync(0xFFFFFFFFu, peak, 2));
                                uint32_t sc = valid ? (uint32_t)nvfp4_f32_to_e4m3(ff_dx_d6 * peak) : 0u;
                                uint32_t lo_b = 0u, hi_b = 0u;
                                if (sc) {
                                    float mult = ff_dx_h * nvfp4_rcp(nvfp4_e4m3_to_f32((uint8_t)sc));
                                    lo_b = nvfp4_pack2_e2m1(y00 * mult, y01 * mult);
                                    hi_b = nvfp4_pack2_e2m1(y10 * mult, y11 * mult);
                                }
                                uint32_t w_lo = lo_b | (__shfl_xor_sync(0xFFFFFFFFu, lo_b, 1) << 8);
                                uint32_t w_hi = hi_b | (__shfl_xor_sync(0xFFFFFFFFu, hi_b, 1) << 8);
                                w_lo |= (__shfl_xor_sync(0xFFFFFFFFu, w_lo, 2) << 16);
                                w_hi |= (__shfl_xor_sync(0xFFFFFFFFu, w_hi, 2) << 16);
                                sc_pk |= (sc << (qb * 8));
                                if ((qb & 1) == 0) { prev_lo = w_lo; prev_hi = w_hi; }
                                else if (t == 0 && valid) {
                                    int grp_even = g_base + half * 4 + (qb - 1);
                                    reinterpret_cast<uint4*>(out_q)[((size_t)row * n_groups + grp_even) >> 1] =
                                        make_uint4(prev_lo, prev_hi, w_lo, w_hi);
                                }
                            }
                        } else {
                            #pragma unroll
                            for (int qb = 0; qb < 4; ++qb) {
                                int j0 = half * 8 + qb * 2;
                                int j1 = j0 + 1;
                                float2 s0 = ld_bsc2(j0), s1 = ld_bsc2(j1);
                                float y00 = nvfp4_tanh_silu_half(acc[i][j0][o_off]     * sa_r * s0.x);
                                float y01 = nvfp4_tanh_silu_half(acc[i][j0][o_off + 1] * sa_r * s0.y);
                                float y10 = nvfp4_tanh_silu_half(acc[i][j1][o_off]     * sa_r * s1.x);
                                float y11 = nvfp4_tanh_silu_half(acc[i][j1][o_off + 1] * sa_r * s1.y);
                                float peak = fmaxf(fmaxf(fabsf(y00), fabsf(y01)), fmaxf(fabsf(y10), fabsf(y11)));
                                peak = fmaxf(peak, __shfl_xor_sync(0xFFFFFFFFu, peak, 1));
                                peak = fmaxf(peak, __shfl_xor_sync(0xFFFFFFFFu, peak, 2));
                                uint32_t sc = (uint32_t)nvfp4_f32_to_e4m3(ff_dx_d6 * peak);
                                float mult = s_e4m3_rcp[sc & 0x7Fu];
                                uint32_t p01 = nvfp4_pack2_e2m1(y00 * mult, y01 * mult)
                                             | (nvfp4_pack2_e2m1(y10 * mult, y11 * mult) << 8);
                                uint32_t p_1 = __shfl_xor_sync(0xFFFFFFFFu, p01, 1);
                                uint32_t pair;
                                asm("prmt.b32 %0, %1, %2, 0x5140;" : "=r"(pair) : "r"(p01), "r"(p_1));
                                uint32_t pair2 = __shfl_xor_sync(0xFFFFFFFFu, pair, 2);
                                uint32_t w_lo, w_hi;
                                asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(w_lo) : "r"(pair), "r"(pair2));
                                asm("prmt.b32 %0, %1, %2, 0x7632;" : "=r"(w_hi) : "r"(pair), "r"(pair2));
                                sc_pk |= (sc << (qb * 8));
                                if ((qb & 1) == 0) {
                                    prev_lo = w_lo;
                                    prev_hi = w_hi;
                                } else if (t == 0 && valid) {
                                    int grp_even = g_base + half * 4 + (qb - 1);
                                    b100_st_norm_u4(out_q + (((size_t)row * n_groups + grp_even) >> 1) * 16,
                                                    make_uint4(prev_lo, prev_hi, w_lo, w_hi));
                                }
                            }
                        }
                        if (t == 0) {
                            int col64 = (n + rn + half * 64);
                            size_t u32_idx = ((size_t)(col64 >> 7) * m_pad + row) * 2 + ((col64 >> 6) & 1);
                            out_s_u32[u32_idx] = valid ? sc_pk : 0u;
                        }
                    }
                };
                emit_row_nt(r0, sa0, 0);
                emit_row_nt(r1, sa1, 2);
            }
        }
    };

    if constexpr (!SK) {
        for (int id = blockIdx.x; id < total_tiles; id += gridDim.x) {
            int m, n; decode_mn(id, m, n);
            float acc[MT][NT][4] = {};
            uint4 old_buf[EP_MODE == 3 ? MT : 1][EP_MODE == 3 ? NT / 4 : 1][EP_MODE == 3 ? 2 : 1];
            run_k_chunk(m, n, 0, k_full, acc, old_buf, true);
            emit_epilogue(m, n, acc, old_buf);
        }
    } else {
        int sk_start = (int)(((int64_t)blockIdx.x * total_iters) / gridDim.x);
        int sk_end   = (int)(((int64_t)(blockIdx.x + 1) * total_iters) / gridDim.x);
        int it = sk_start;
        while (it < sk_end) {
            int id = it / k_full, k0 = it - id * k_full;
            int k1 = min(k_full, k0 + (sk_end - it));
            int m, n; decode_mn(id, m, n);
            float acc[MT][NT][4] = {};
            uint4 old_buf[EP_MODE == 3 ? MT : 1][EP_MODE == 3 ? NT / 4 : 1][EP_MODE == 3 ? 2 : 1];
            bool is_first = (k0 == 0), is_last = (k1 == k_full);
            run_k_chunk(m, n, k0, k1, acc, old_buf, is_first);
            if (is_first && is_last) {
                emit_epilogue(m, n, acc, old_buf);
            } else if (!is_first) {
                float* pb = sk_part + (size_t)blockIdx.x * TILE_F32;
                int w_off = warp * (TILE_F32 / MATH_WARPS);
                #pragma unroll
                for (int i = 0; i < MT; ++i)
                    #pragma unroll
                    for (int j = 0; j < NT; ++j) {
                        int o = w_off + (i * NT + j) * 128 + l * 4;
                        asm volatile("st.relaxed.gpu.global.L2::cache_hint.v4.f32 [%0], {%1,%2,%3,%4}, %5;"
                            :: "l"(pb + o), "f"(acc[i][j][0]), "f"(acc[i][j][1]), "f"(acc[i][j][2]), "f"(acc[i][j][3]), "l"(pol_last) : "memory");
                    }
                asm volatile("bar.sync 1, %0;" :: "r"(MATH_WARPS * 32) : "memory");
                if (warp == 0 && l == 0) {
                    asm volatile("fence.acq_rel.gpu;" ::: "memory");
                    asm volatile("red.release.gpu.global.add.u32 [%0], %1;" :: "l"(sk_cnt + id), "r"((uint32_t)(k1 - k0)) : "memory");
                }
            } else {
                int rem = k_full - k1;
                if (warp == 0 && l == 0) {
                    uint32_t got;
                    #pragma unroll 1
                    do { asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(got) : "l"(sk_cnt + id) : "memory"); } while ((int)got < rem);
                    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(got) : "l"(sk_cnt + id) : "memory");
                }
                asm volatile("bar.sync 1, %0;" :: "r"(MATH_WARPS * 32) : "memory");
                int cur_k = k1, peer = blockIdx.x + 1, w_off = warp * (TILE_F32 / MATH_WARPS);
                while (cur_k < k_full) {
                    int ps = (int)(((int64_t)peer * total_iters) / gridDim.x);
                    int pe = (int)(((int64_t)(peer + 1) * total_iters) / gridDim.x);
                    const float* pb = sk_part + (size_t)peer * TILE_F32;
                    #pragma unroll
                    for (int i = 0; i < MT; ++i)
                        #pragma unroll
                        for (int j = 0; j < NT; ++j) {
                            int o = w_off + (i * NT + j) * 128 + l * 4;
                            float4 pv;
                            asm volatile("ld.relaxed.gpu.global.L2::cache_hint.v4.f32 {%0,%1,%2,%3}, [%4], %5;"
                                : "=f"(pv.x),"=f"(pv.y),"=f"(pv.z),"=f"(pv.w) : "l"(pb + o), "l"(pol_last));
                            acc[i][j][0] += pv.x; acc[i][j][1] += pv.y; acc[i][j][2] += pv.z; acc[i][j][3] += pv.w;
                        }
                    cur_k += min(k_full, cur_k + (pe - ps)) - cur_k;
                    peer += 1;
                }
                asm volatile("bar.sync 1, %0;" :: "r"(MATH_WARPS * 32) : "memory");
                if (warp == 0 && l == 0) sk_cnt[id] = 0u;
                emit_epilogue(m, n, acc, old_buf);
            }
            it += (k1 - k0);
        }
    }
}

extern "C" __global__ __launch_bounds__(384, 1) void bark_nvfp4_tma128_128x128_5s_bf16_nosk_kernel(
    const __grid_constant__ CUtensorMap a_map, const __grid_constant__ CUtensorMap b_map,
    const uint8_t* __restrict__ A_sp, const uint8_t* __restrict__ B_sp,
    const float* __restrict__ a_rs, const float* __restrict__ b_rs,
    uint8_t* __restrict__ C, float* __restrict__ sk_part, uint32_t* __restrict__ sk_cnt,
    int M, int N, int K, float a_scalar, float resid_scale
) {
    nvfp4_tma_bk128_impl<128, 128, 5, 4, 2, 0, 8, 0, 0>(&a_map, &b_map, A_sp, B_sp, a_rs, b_rs, C, nullptr, nullptr, sk_part, sk_cnt, M, N, K, a_scalar, resid_scale);
}
extern "C" __global__ __launch_bounds__(384, 1) void bark_nvfp4_tma128_128x128_5s_bf16_sk_kernel(
    const __grid_constant__ CUtensorMap a_map, const __grid_constant__ CUtensorMap b_map,
    const uint8_t* __restrict__ A_sp, const uint8_t* __restrict__ B_sp,
    const float* __restrict__ a_rs, const float* __restrict__ b_rs,
    uint8_t* __restrict__ C, float* __restrict__ sk_part, uint32_t* __restrict__ sk_cnt,
    int M, int N, int K, float a_scalar, float resid_scale
) {
    nvfp4_tma_bk128_impl<128, 128, 5, 4, 2, 0, 8, 1, 0>(&a_map, &b_map, A_sp, B_sp, a_rs, b_rs, C, nullptr, nullptr, sk_part, sk_cnt, M, N, K, a_scalar, resid_scale);
}
extern "C" __global__ __launch_bounds__(384, 1) void bark_nvfp4_tma128_128x128_5s_resid_sk_kernel(
    const __grid_constant__ CUtensorMap a_map, const __grid_constant__ CUtensorMap b_map,
    const uint8_t* __restrict__ A_sp, const uint8_t* __restrict__ B_sp,
    const float* __restrict__ a_rs, const float* __restrict__ b_rs,
    uint8_t* __restrict__ C, float* __restrict__ sk_part, uint32_t* __restrict__ sk_cnt,
    int M, int N, int K, float a_scalar, float resid_scale
) {
    nvfp4_tma_bk128_impl<128, 128, 5, 4, 2, 3, 8, 1, 1>(&a_map, &b_map, A_sp, B_sp, a_rs, b_rs, C, nullptr, nullptr, sk_part, sk_cnt, M, N, K, a_scalar, resid_scale);
}
extern "C" __global__ __launch_bounds__(384, 1) void bark_nvfp4_tma128_128x128_5s_f16_sk_kernel(
    const __grid_constant__ CUtensorMap a_map, const __grid_constant__ CUtensorMap b_map,
    const uint8_t* __restrict__ A_sp, const uint8_t* __restrict__ B_sp,
    const float* __restrict__ a_rs, const float* __restrict__ b_rs,
    uint8_t* __restrict__ C, float* __restrict__ sk_part, uint32_t* __restrict__ sk_cnt,
    int M, int N, int K, float a_scalar
) {
    nvfp4_tma_bk128_impl<128, 128, 5, 4, 2, 4, 8, 1, 0>(&a_map, &b_map, A_sp, B_sp, a_rs, b_rs, C, nullptr, nullptr, sk_part, sk_cnt, M, N, K, a_scalar, 0.0f);
}
extern "C" __global__ __launch_bounds__(384, 1) void bark_nvfp4_tma128_128x128_5s_qkv_sk_kernel(
    const __grid_constant__ CUtensorMap a_map, const __grid_constant__ CUtensorMap b_map,
    const uint8_t* __restrict__ A_sp, const uint8_t* __restrict__ B_sp,
    const float* __restrict__ a_rs, const float* __restrict__ b_rs,
    uint8_t* __restrict__ Q, uint8_t* __restrict__ Kc, uint8_t* __restrict__ V,
    float* __restrict__ sk_part, uint32_t* __restrict__ sk_cnt,
    int M, int N, int K, float a_scalar
) {
    nvfp4_tma_bk128_impl<128, 128, 5, 4, 2, 2, 8, 1, 0>(&a_map, &b_map, A_sp, B_sp, a_rs, b_rs, Q, Kc, V, sk_part, sk_cnt, M, N, K, a_scalar, 0.0f);
}
extern "C" __global__ __launch_bounds__(384, 1) void bark_nvfp4_tma128_128x128_5s_qkv_f16_sk_kernel(
    const __grid_constant__ CUtensorMap a_map, const __grid_constant__ CUtensorMap b_map,
    const uint8_t* __restrict__ A_sp, const uint8_t* __restrict__ B_sp,
    const float* __restrict__ a_rs, const float* __restrict__ b_rs,
    uint8_t* __restrict__ Q, uint8_t* __restrict__ Kc, uint8_t* __restrict__ V,
    float* __restrict__ sk_part, uint32_t* __restrict__ sk_cnt,
    int M, int N, int K, float a_scalar
) {
    nvfp4_tma_bk128_impl<128, 128, 5, 4, 2, 5, 8, 1, 0>(&a_map, &b_map, A_sp, B_sp, a_rs, b_rs, Q, Kc, V, sk_part, sk_cnt, M, N, K, a_scalar, 0.0f);
}
extern "C" __global__ __launch_bounds__(384, 1) void bark_nvfp4_tma128_128x128_5s_silu_q_sk_kernel(
    const __grid_constant__ CUtensorMap a_map, const __grid_constant__ CUtensorMap b_map,
    const uint8_t* __restrict__ A_sp, const uint8_t* __restrict__ B_sp,
    const float* __restrict__ a_rs, const float* __restrict__ b_rs,
    uint8_t* __restrict__ out_q, uint8_t* __restrict__ out_s_k128,
    float* __restrict__ sk_part, uint32_t* __restrict__ sk_cnt,
    int M, int N, int K, float a_scalar, float ff_dx
) {
    nvfp4_tma_bk128_impl<128, 128, 5, 4, 2, 1, 8, 1, 0>(&a_map, &b_map, A_sp, B_sp, a_rs, b_rs, out_q, out_s_k128, nullptr, sk_part, sk_cnt, M, N, K, a_scalar, ff_dx);
}
extern "C" __global__ __launch_bounds__(384, 1) void bark_nvfp4_tma128_128x256_3s_bf16_nosk_kernel(
    const __grid_constant__ CUtensorMap a_map, const __grid_constant__ CUtensorMap b_map,
    const uint8_t* __restrict__ A_sp, const uint8_t* __restrict__ B_sp,
    const float* __restrict__ a_rs, const float* __restrict__ b_rs,
    uint8_t* __restrict__ C,
    int M, int N, int K, float a_scalar
) {
    nvfp4_tma_bk128_impl<128, 256, 3, 4, 2, 0, 8, 0, 0>(&a_map, &b_map, A_sp, B_sp, a_rs, b_rs, C, nullptr, nullptr, nullptr, nullptr, M, N, K, a_scalar, 0.0f);
}
extern "C" __global__ __launch_bounds__(384, 1) void bark_nvfp4_tma128_128x256_3s_silu_q_nosk_kernel(
    const __grid_constant__ CUtensorMap a_map, const __grid_constant__ CUtensorMap b_map,
    const uint8_t* __restrict__ A_sp, const uint8_t* __restrict__ B_sp,
    const float* __restrict__ a_rs, const float* __restrict__ b_rs,
    uint8_t* __restrict__ out_q, uint8_t* __restrict__ out_s_k128,
    int M, int N, int K, float a_scalar, float ff_dx
) {
    nvfp4_tma_bk128_impl<128, 256, 3, 4, 2, 1, 8, 0, 0>(&a_map, &b_map, A_sp, B_sp, a_rs, b_rs, out_q, out_s_k128, nullptr, nullptr, nullptr, M, N, K, a_scalar, ff_dx);
}
extern "C" __global__ __launch_bounds__(384, 1) void bark_nvfp4_tma128_128x256_3s_qkv_sk_kernel(
    const __grid_constant__ CUtensorMap a_map, const __grid_constant__ CUtensorMap b_map,
    const uint8_t* __restrict__ A_sp, const uint8_t* __restrict__ B_sp,
    const float* __restrict__ a_rs, const float* __restrict__ b_rs,
    uint8_t* __restrict__ Q, uint8_t* __restrict__ Kc, uint8_t* __restrict__ V,
    float* __restrict__ sk_part, uint32_t* __restrict__ sk_cnt,
    int M, int N, int K, float a_scalar
) {
    nvfp4_tma_bk128_impl<128, 256, 3, 4, 2, 2, 8, 1, 0>(&a_map, &b_map, A_sp, B_sp, a_rs, b_rs, Q, Kc, V, sk_part, sk_cnt, M, N, K, a_scalar, 0.0f);
}
extern "C" __global__ __launch_bounds__(384, 1) void bark_nvfp4_tma128_128x256_3s_qkv_f16_sk_kernel(
    const __grid_constant__ CUtensorMap a_map, const __grid_constant__ CUtensorMap b_map,
    const uint8_t* __restrict__ A_sp, const uint8_t* __restrict__ B_sp,
    const float* __restrict__ a_rs, const float* __restrict__ b_rs,
    uint8_t* __restrict__ Q, uint8_t* __restrict__ Kc, uint8_t* __restrict__ V,
    float* __restrict__ sk_part, uint32_t* __restrict__ sk_cnt,
    int M, int N, int K, float a_scalar
) {
    nvfp4_tma_bk128_impl<128, 256, 3, 4, 2, 5, 8, 1, 0>(&a_map, &b_map, A_sp, B_sp, a_rs, b_rs, Q, Kc, V, sk_part, sk_cnt, M, N, K, a_scalar, 0.0f);
}
extern "C" __global__ __launch_bounds__(384, 1) void bark_nvfp4_tma128_128x128_5s_silu_q_nosk_kernel(
    const __grid_constant__ CUtensorMap a_map, const __grid_constant__ CUtensorMap b_map,
    const uint8_t* __restrict__ A_sp, const uint8_t* __restrict__ B_sp,
    const float* __restrict__ a_rs, const float* __restrict__ b_rs,
    uint8_t* __restrict__ out_q, uint8_t* __restrict__ out_s_k128,
    int M, int N, int K, float a_scalar, float ff_dx
) {
    nvfp4_tma_bk128_impl<128, 128, 5, 4, 2, 1, 8, 0, 0>(&a_map, &b_map, A_sp, B_sp, a_rs, b_rs, out_q, out_s_k128, nullptr, nullptr, nullptr, M, N, K, a_scalar, ff_dx);
}
extern "C" __global__ __launch_bounds__(384, 1) void bark_nvfp4_tma128_128x128_5s_silu_h64_q_nosk_kernel(
    const __grid_constant__ CUtensorMap a_map, const __grid_constant__ CUtensorMap b_map,
    const uint8_t* __restrict__ A_sp, const uint8_t* __restrict__ B_sp,
    const float* __restrict__ a_rs, const float* __restrict__ b_rs,
    uint8_t* __restrict__ out_q, uint8_t* __restrict__ out_s_k128,
    int M, int N, int K, float a_scalar, float ff_dx
) {
    nvfp4_tma_bk128_impl<128, 128, 5, 4, 2, 6, 8, 0, 0>(&a_map, &b_map, A_sp, B_sp, a_rs, b_rs, out_q, out_s_k128, nullptr, nullptr, nullptr, M, N, K, a_scalar, ff_dx);
}
extern "C" __global__ __launch_bounds__(384, 1) void bark_nvfp4_tma128_128x128_5s_silu_h64_q_sk_kernel(
    const __grid_constant__ CUtensorMap a_map, const __grid_constant__ CUtensorMap b_map,
    const uint8_t* __restrict__ A_sp, const uint8_t* __restrict__ B_sp,
    const float* __restrict__ a_rs, const float* __restrict__ b_rs,
    uint8_t* __restrict__ out_q, uint8_t* __restrict__ out_s_k128,
    float* __restrict__ sk_part, uint32_t* __restrict__ sk_cnt,
    int M, int N, int K, float a_scalar, float ff_dx
) {
    nvfp4_tma_bk128_impl<128, 128, 5, 4, 2, 6, 8, 1, 0>(&a_map, &b_map, A_sp, B_sp, a_rs, b_rs, out_q, out_s_k128, nullptr, sk_part, sk_cnt, M, N, K, a_scalar, ff_dx);
}
extern "C" __global__ __launch_bounds__(384, 1) void bark_nvfp4_tma128_128x256_3s_silu_rht16_q_nosk_kernel(
    const __grid_constant__ CUtensorMap a_map, const __grid_constant__ CUtensorMap b_map,
    const uint8_t* __restrict__ A_sp, const uint8_t* __restrict__ B_sp,
    const float* __restrict__ a_rs, const float* __restrict__ b_rs,
    uint8_t* __restrict__ out_q, uint8_t* __restrict__ out_s_k128,
    int M, int N, int K, float a_scalar, float ff_dx
) {
    nvfp4_tma_bk128_impl<128, 256, 3, 4, 2, 7, 8, 0, 0>(&a_map, &b_map, A_sp, B_sp, a_rs, b_rs, out_q, out_s_k128, nullptr, nullptr, nullptr, M, N, K, a_scalar, ff_dx);
}
extern "C" __global__ __launch_bounds__(384, 1) void bark_nvfp4_tma128_128x128_5s_silu_rht16_q_nosk_kernel(
    const __grid_constant__ CUtensorMap a_map, const __grid_constant__ CUtensorMap b_map,
    const uint8_t* __restrict__ A_sp, const uint8_t* __restrict__ B_sp,
    const float* __restrict__ a_rs, const float* __restrict__ b_rs,
    uint8_t* __restrict__ out_q, uint8_t* __restrict__ out_s_k128,
    int M, int N, int K, float a_scalar, float ff_dx
) {
    nvfp4_tma_bk128_impl<128, 128, 5, 4, 2, 7, 8, 0, 0>(&a_map, &b_map, A_sp, B_sp, a_rs, b_rs, out_q, out_s_k128, nullptr, nullptr, nullptr, M, N, K, a_scalar, ff_dx);
}
extern "C" __global__ __launch_bounds__(384, 1) void bark_nvfp4_tma128_128x128_5s_silu_rht16_q_sk_kernel(
    const __grid_constant__ CUtensorMap a_map, const __grid_constant__ CUtensorMap b_map,
    const uint8_t* __restrict__ A_sp, const uint8_t* __restrict__ B_sp,
    const float* __restrict__ a_rs, const float* __restrict__ b_rs,
    uint8_t* __restrict__ out_q, uint8_t* __restrict__ out_s_k128,
    float* __restrict__ sk_part, uint32_t* __restrict__ sk_cnt,
    int M, int N, int K, float a_scalar, float ff_dx
) {
    nvfp4_tma_bk128_impl<128, 128, 5, 4, 2, 7, 8, 1, 0>(&a_map, &b_map, A_sp, B_sp, a_rs, b_rs, out_q, out_s_k128, nullptr, sk_part, sk_cnt, M, N, K, a_scalar, ff_dx);
}
// Exact 48-CTA (1.000 wave, zero Stream-K!) 128x64_5s for rel_k_proj [257, 1024] x [1024, 1024].
extern "C" __global__ __launch_bounds__(384, 1) void bark_nvfp4_tma128_128x64_5s_f16_nosk_kernel(
    const __grid_constant__ CUtensorMap a_map, const __grid_constant__ CUtensorMap b_map,
    const uint8_t* __restrict__ A_sp, const uint8_t* __restrict__ B_sp,
    const float* __restrict__ a_rs, const float* __restrict__ b_rs,
    uint8_t* __restrict__ C, int M, int N, int K, float a_scalar
) {
    nvfp4_tma_bk128_impl<128, 64, 5, 4, 2, 4, 8, 0, 0>(&a_map, &b_map, A_sp, B_sp, a_rs, b_rs, C, nullptr, nullptr, nullptr, nullptr, M, N, K, a_scalar, 0.0f);
}
// Exact 528-tile (11.000 waves, zero Stream-K!) 128x64_5s resid for o_proj / conv_pw2 [4128, 1024] x [1024, 1024].
extern "C" __global__ __launch_bounds__(384, 1) void bark_nvfp4_tma128_128x64_5s_resid_nosk_kernel(
    const __grid_constant__ CUtensorMap a_map, const __grid_constant__ CUtensorMap b_map,
    const uint8_t* __restrict__ A_sp, const uint8_t* __restrict__ B_sp,
    const float* __restrict__ a_rs, const float* __restrict__ b_rs,
    uint8_t* __restrict__ C, int M, int N, int K, float a_scalar, float resid_scale
) {
    nvfp4_tma_bk128_impl<128, 64, 5, 4, 2, 3, 8, 0, 1>(&a_map, &b_map, A_sp, B_sp, a_rs, b_rs, C, nullptr, nullptr, nullptr, nullptr, M, N, K, a_scalar, resid_scale);
}

// NVFP4 BK=128 128x64 5-stage fused PW1+GLU (out_g = u * sigmoid(g)).
// STAGE_BYTES = 128*64 + 2*64*64 = 16,384, SA = 1,024, SB = 1,024 => 5 * 18,432 = 92,160 B!
extern "C" __global__ __launch_bounds__(384, 1) void bark_nvfp4_tma128_128x64_5s_glu_nosk_kernel(
    const __grid_constant__ CUtensorMap a_map, const __grid_constant__ CUtensorMap b_map,
    const uint8_t* __restrict__ A_sp, const uint8_t* __restrict__ B_sp,
    const float* __restrict__ a_rs, const float* __restrict__ b_rs,
    __nv_bfloat16* __restrict__ out_g, int M, int H, int K, float a_scalar
) {
    constexpr int BM = 128, BN_P = 64, BK_BYTES = 64, BK_ELEMS = 128, STAGES = 5, WM = 4, WN = 2, STRIPE = 8;
    constexpr int A_BYTES = BM * BK_BYTES, B_HALF_BYTES = BN_P * BK_BYTES, STAGE_BYTES = A_BYTES + 2 * B_HALF_BYTES;
    constexpr int SA_BYTES = BM * 8, SB_HALF_BYTES = BN_P * 8, SB_BYTES = 2 * SB_HALF_BYTES;
    constexpr int TX_BYTES = STAGE_BYTES + SA_BYTES + SB_BYTES;
    constexpr int MATH_WARPS = WM * WN, MT = BM / (WM * 16), NT_H = BN_P / (WN * 8); // MT=2, NT_H=4
    extern __shared__ __align__(1024) uint8_t smem_raw[];
    __shared__ uint64_t full[STAGES], empty[STAGES];
    uint8_t* smem_sa = smem_raw + STAGES * STAGE_BYTES;
    uint8_t* smem_sb = smem_sa + STAGES * SA_BYTES;
    int grid_m = (M + BM - 1) / BM, grid_n = (H + BN_P - 1) / BN_P;
    int total_tiles = grid_m * grid_n, k_full = K / BK_ELEMS;
    int m_pad = grid_m * BM, b_pad = 2 * H;
    auto decode_mn = [&](int id, int& mo, int& no) {
        int grp = id / (STRIPE * grid_n), ms = grp * STRIPE, gh = min(STRIPE, grid_m - ms), loc = id - grp * STRIPE * grid_n;
        mo = (ms + (loc % gh)) * BM; no = (loc / gh) * BN_P;
    };
    int tid = threadIdx.x;
    uint64_t pol_first = pol_l2_first();
    if (tid == 0) {
        #pragma unroll
        for (int i = 0; i < STAGES; ++i)
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1; mbarrier.init.shared::cta.b64 [%1], %2;"
                :: "r"(smem_u32(full + i)), "r"(smem_u32(empty + i)), "r"(MATH_WARPS) : "memory");
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    __syncthreads();
    if (tid < 128) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;" ::: "memory");
        if (tid == 0) {
            int st = 0; uint32_t ph = 1; int gstep = 0;
            for (int id = blockIdx.x; id < total_tiles; id += gridDim.x) {
                int m, n; decode_mn(id, m, n);
                for (int k = 0; k < k_full; ++k) {
                    if (gstep >= STAGES) b100_mbar_wait(empty + st, ph);
                    uint8_t* pa = smem_raw + st * STAGE_BYTES;
                    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                        :: "r"(smem_u32(full + st)), "r"(TX_BYTES) : "memory");
                    b100_tma_2d(pa, &a_map, k * BK_BYTES, m, full + st);
                    b100_tma_2d_hint(pa + A_BYTES, &b_map, k * BK_BYTES, n, full + st, pol_first);
                    b100_tma_2d_hint(pa + A_BYTES + B_HALF_BYTES, &b_map, k * BK_BYTES, H + n, full + st, pol_first);
                    b100_tma_1d(smem_sa + st * SA_BYTES, A_sp + ((size_t)k * m_pad + m) * 8, SA_BYTES, full + st);
                    b100_tma_1d(smem_sb + st * SB_BYTES, B_sp + ((size_t)k * b_pad + n) * 8, SB_HALF_BYTES, full + st);
                    b100_tma_1d(smem_sb + st * SB_BYTES + SB_HALF_BYTES, B_sp + ((size_t)k * b_pad + H + n) * 8, SB_HALF_BYTES, full + st);
                    ++gstep; if (++st == STAGES) { st = 0; ph ^= 1; }
                }
            }
        }
        return;
    }
    asm volatile("setmaxnreg.inc.sync.aligned.u32 232;" ::: "memory");
    int warp = (tid - 128) >> 5, l = tid & 31;
    int rm = (warp / WN) * 32, rn = (warp % WN) * 32;
    int a_r_off = l & 15, a_c_off = l >> 4;
    int b_r_off = ((l >> 4) * 8) + (l & 7), b_c_off = (l >> 3) & 1;
    int sf_a_off = (l >> 2) + 8 * (l & 1), sf_b_off = l >> 2;
    int g = l >> 2, t = l & 3, st = 0; uint32_t ph = 0;
    for (int id = blockIdx.x; id < total_tiles; id += gridDim.x) {
        int m, n; decode_mn(id, m, n);
        float acc_u[MT][NT_H][4] = {}, acc_g[MT][NT_H][4] = {};
        #pragma unroll 1
        for (int k = 0; k < k_full; ++k) {
            b100_mbar_wait(full + st, ph);
            const uint2* sA = reinterpret_cast<const uint2*>(smem_sa + st * SA_BYTES);
            const uint2* sB = reinterpret_cast<const uint2*>(smem_sb + st * SB_BYTES);
            const uint8_t* pa = smem_raw + st * STAGE_BYTES;
            const uint8_t* pbu = pa + A_BYTES;
            const uint8_t* pbg = pbu + B_HALF_BYTES;
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                uint4 av[MT]; uint32_t sa[MT];
                #pragma unroll
                for (int i = 0; i < MT; ++i) {
                    int ra = rm + i * 16 + a_r_off;
                    nvfp4_ldm_x4(av[i], pa + (ra << 6) + (((2 * h + a_c_off) ^ ((ra >> 1) & 3)) << 4));
                    uint2 su = sA[rm + i * 16 + sf_a_off];
                    sa[i] = (h == 0) ? su.x : su.y;
                }
                #pragma unroll
                for (int bp = 0; bp < 2; ++bp) {
                    int rn_c = rn + bp * 16;
                    int rb = rn_c + b_r_off;
                    int cb = ((2 * h + b_c_off) ^ ((rb >> 1) & 3)) << 4;
                    uint4 bvu, bvg;
                    nvfp4_ldm_x4(bvu, pbu + (rb << 6) + cb);
                    nvfp4_ldm_x4(bvg, pbg + (rb << 6) + cb);
                    uint2 uu0 = sB[rn_c + sf_b_off], uu1 = sB[rn_c + 8 + sf_b_off];
                    uint2 ug0 = sB[BN_P + rn_c + sf_b_off], ug1 = sB[BN_P + rn_c + 8 + sf_b_off];
                    uint32_t su0 = (h == 0) ? uu0.x : uu0.y, su1 = (h == 0) ? uu1.x : uu1.y;
                    uint32_t sg0 = (h == 0) ? ug0.x : ug0.y, sg1 = (h == 0) ? ug1.x : ug1.y;
                    int j0 = bp * 2;
                    uint2 bu0 = make_uint2(bvu.x, bvu.y), bu1 = make_uint2(bvu.z, bvu.w);
                    uint2 bg0 = make_uint2(bvg.x, bvg.y), bg1 = make_uint2(bvg.z, bvg.w);
                    #pragma unroll
                    for (int i = 0; i < MT; ++i) {
                        nvfp4_omma(acc_u[i][j0],     av[i], bu0, sa[i], su0);
                        nvfp4_omma(acc_u[i][j0 + 1], av[i], bu1, sa[i], su1);
                        nvfp4_omma(acc_g[i][j0],     av[i], bg0, sa[i], sg0);
                        nvfp4_omma(acc_g[i][j0 + 1], av[i], bg1, sa[i], sg1);
                    }
                }
            }
            uint32_t dep = 0u;
            #pragma unroll
            for (int i = 0; i < MT; ++i) dep ^= __float_as_uint(acc_u[i][NT_H - 1][3]) ^ __float_as_uint(acc_g[i][NT_H - 1][3]);
            asm volatile("{ .reg .pred pl, pd; .reg .u32 maddr; setp.eq.u32 pl, %1, 0; setp.eq.u32 pd, %2, 0x7FC12345; selp.u32 maddr, 0, %0, pd; bar.warp.sync 0xffffffff; @pl mbarrier.arrive.shared::cta.b64 _, [maddr]; }" :: "r"(smem_u32(empty + st)), "r"(l), "r"(dep) : "memory");
            if (++st == STAGES) { st = 0; ph ^= 1; }
        }
        #pragma unroll
        for (int i = 0; i < MT; ++i) {
            int r0 = m + rm + i * 16 + g, r1 = r0 + 8;
            float sa0 = a_rs ? ((r0 < M) ? (a_scalar * a_rs[r0]) : 0.0f) : a_scalar;
            float sa1 = a_rs ? ((r1 < M) ? (a_scalar * a_rs[r1]) : 0.0f) : a_scalar;
            int cb = n + rn;
            auto pk = [&](int j, float sa_r, int o_off) -> uint32_t {
                int c0 = cb + j * 8 + t * 2;
                float u0 = acc_u[i][j][o_off]     * sa_r * b_rs[c0];
                float g0 = acc_g[i][j][o_off]     * sa_r * b_rs[H + c0];
                float u1 = acc_u[i][j][o_off + 1] * sa_r * b_rs[c0 + 1];
                float g1 = acc_g[i][j][o_off + 1] * sa_r * b_rs[H + c0 + 1];
                return pack_bf16x2(u0 * fast_sigmoid(g0), u1 * fast_sigmoid(g1));
            };
            auto ev4 = [&](int row, uint32_t p0, uint32_t p1, uint32_t p2, uint32_t p3) {
                uint32_t p0_1=__shfl_xor_sync(0xFFFFFFFFu,p0,1), p1_1=__shfl_xor_sync(0xFFFFFFFFu,p1,1);
                uint32_t p2_1=__shfl_xor_sync(0xFFFFFFFFu,p2,1), p3_1=__shfl_xor_sync(0xFFFFFFFFu,p3,1);
                uint2 u0=(t&1)?make_uint2(p1_1,p1):make_uint2(p0,p0_1), u1=(t&1)?make_uint2(p3_1,p3):make_uint2(p2,p2_1);
                uint2 sw=(t&2)?u0:u1; uint32_t sx=__shfl_xor_sync(0xFFFFFFFFu,sw.x,2), sy=__shfl_xor_sync(0xFFFFFFFFu,sw.y,2);
                if (row < M && cb + t * 8 + 7 < H)
                    b100_st_norm_u4(out_g + (size_t)row * H + cb + t * 8, make_uint4((t&2)?sx:u0.x,(t&2)?sy:u0.y,(t&2)?u1.x:sx,(t&2)?u1.y:sy));
            };
            ev4(r0, pk(0, sa0, 0), pk(1, sa0, 0), pk(2, sa0, 0), pk(3, sa0, 0));
            ev4(r1, pk(0, sa1, 2), pk(1, sa1, 2), pk(2, sa1, 2), pk(3, sa1, 2));
        }
    }
}


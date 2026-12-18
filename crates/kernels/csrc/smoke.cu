// Milestone 1 smoke kernels for RTX 5070 (sm_120a).
// Compiled to cubin with: nvcc -O3 -arch=sm_120a -cubin

extern "C" __global__ void smoke_add(const unsigned* a, const unsigned* b, unsigned* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = a[i] + b[i];
    }
}

// Warp-level block-scaled MXFP4 MMA: m16n8k64, E2M1 x E2M1 with UE8M0 scales.
// On sm_120a this lowers to SASS OMMA.SF.16864.F32.E2M1.E2M1.E8.
__device__ __forceinline__ void mma_mxf4(float (&c)[4],
                                        const unsigned (&a)[4],
                                        unsigned b0,
                                        unsigned b1,
                                        unsigned sa,
                                        unsigned sb) {
    asm volatile(
        "mma.sync.aligned.kind::mxf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0, 0}, %11, {0, 0};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sa), "r"(sb));
}

// All 32 lanes write their 4 FP32 accumulator values (128 floats total) to `out`.
// With aword/bword = 0x22222222 (all E2M1 1.0), sa = 0x0000807f
// (block0 scale 2^0, block1 scale 2^1) and sb = 0x00007f7f (both scale 2^0),
// every output must be 32*1 + 32*2 = 96.0.
extern "C" __global__ void smoke_omma_mxfp4(float* out,
                                            unsigned aword,
                                            unsigned bword,
                                            unsigned sa,
                                            unsigned sb) {
    unsigned a[4] = {aword, aword, aword, aword};
    float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    mma_mxf4(c, a, bword, bword, sa, sb);
    int lane = threadIdx.x & 31;
    out[lane * 4 + 0] = c[0];
    out[lane * 4 + 1] = c[1];
    out[lane * 4 + 2] = c[2];
    out[lane * 4 + 3] = c[3];
}

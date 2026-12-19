// Minimal Programmatic Dependent Launch (PDL) kernels used by the cuda FFI
// unit test to validate cuLaunchKernelEx attribute wiring on Blackwell.
#include <cuda_runtime.h>
#include <stdint.h>

extern "C" __global__ void pdl_producer_kernel(uint32_t* out, uint32_t value) {
    cudaTriggerProgrammaticLaunchCompletion();
    if (threadIdx.x == 0 && blockIdx.x == 0 && out != nullptr) {
        *out = value;
    }
}

extern "C" __global__ void pdl_consumer_kernel(uint32_t* out) {
    cudaGridDependencySynchronize();
    if (threadIdx.x == 0 && blockIdx.x == 0 && out != nullptr) {
        *out = *out + 1u;
    }
}

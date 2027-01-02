#include <stdint.h>
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
// version/arch guard for throughput pragma
#pragma nv_mma_throughput
#endif
#if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ >= 13) && __CUDA_ARCH__ >= 800
#pragma nv_mma_throughput
#endif
__global__ void k_ok(int* out) { out[threadIdx.x] = 1; }

#include <stdint.h>
#if __CUDA_ARCH__ >= 800
#pragma nv_mma_throughput
__device__ int smuggled_fn() { return 1; }
#endif
#if __CUDA_ARCH__ >= 890
#pragma nv_mma_throughput
#else
#pragma unroll 1
#endif
#if __CUDA_ARCH__ >= 800
#endif
#if !defined(__CUDA_ARCH__)
#pragma nv_mma_throughput
#endif
__global__ void k_bad(int* out) { out[threadIdx.x] = 2; }

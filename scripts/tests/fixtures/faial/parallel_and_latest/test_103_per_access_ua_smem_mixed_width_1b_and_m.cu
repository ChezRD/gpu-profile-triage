#include <cstdint>
#include <cuda_runtime.h>
__global__ void k_smem_strided(const uint32_t* a, uint32_t* b) {
    __shared__ uint32_t sm[32];
    int t = threadIdx.x;
    for (int it = 0; it < 2; ++it) {
        sm[t] = a[it * 1024 + t * 32];
        __syncthreads();
        b[it * 32 + t] = sm[t];
        __syncthreads();
    }
}

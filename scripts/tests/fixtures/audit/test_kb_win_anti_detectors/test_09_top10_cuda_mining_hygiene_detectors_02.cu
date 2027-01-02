#include <cuda_runtime.h>
#include <stdint.h>
template <int M>
__device__ __forceinline__ float single_lut(int idx) {
    __shared__ uint32_t lut[256];
    lut[threadIdx.x & 255] = (uint32_t)(idx + M);
    __syncthreads();
    return (float)lut[idx & 255];
}
__global__ void k_clean_top10(const int32_t* p, float* out) {
    float v = single_lut<0>(threadIdx.x);
    int s = __dp4a(p[0], 0x01010101, 0);
    uint32_t u = 0;
    asm("dp4a.u32.u32 %0, %1, 0x40404040, 0x8100;" : "=r"(u) : "r"(p[0]));
    out[threadIdx.x] = v + (float)(s + (int)u);
}

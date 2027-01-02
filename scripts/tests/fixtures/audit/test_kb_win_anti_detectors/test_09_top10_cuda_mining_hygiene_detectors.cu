#include <cuda_runtime.h>
#include <stdint.h>
template <int M>
__device__ __forceinline__ float helper_lut(int idx) {
    __shared__ uint32_t lut[256];
    lut[threadIdx.x & 255] = (uint32_t)(idx + M);
    __syncthreads();
    return (float)lut[idx & 255];
}
__global__ void k_bad_top10(const uint32_t* p, float d, float* out, int mode) {
    float v = mode == 0 ? helper_lut<0>(threadIdx.x) : helper_lut<1>(threadIdx.x);
    int q = __dp4a((int)p[0], 0x40404040u, 0x8100u);
    uint32_t sx = 0;
    asm("prmt.b32 %0, %1, 0, 0x8880;" : "=r"(sx) : "r"(p[0]));
    uint32_t bits = 0x4b400000u + sx;
    out[threadIdx.x] = v + (float)q + __uint_as_float(bits) * d;
}
void host_bad_zc(int dev, void** ptr, size_t n) {
    int integrated = 0;
    cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, dev);
    if (integrated) cudaHostAlloc(ptr, n, cudaHostAllocMapped);
}

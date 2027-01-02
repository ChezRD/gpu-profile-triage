#include <cuda_runtime.h>
__global__ void k_clean_warp(const float* __restrict__ in, float* __restrict__ out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float v = 0.0f;
    for (int k = i; k < n; k += gridDim.x * blockDim.x) v += in[k];
    for (int off = 16; off >= 1; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    unsigned m = __ballot_sync(0xFFFFFFFFu, v > 0.0f);
    if ((threadIdx.x & 31) == 0) out[blockIdx.x * 4 + (threadIdx.x >> 5)] = v + (float)__popc(m);
}

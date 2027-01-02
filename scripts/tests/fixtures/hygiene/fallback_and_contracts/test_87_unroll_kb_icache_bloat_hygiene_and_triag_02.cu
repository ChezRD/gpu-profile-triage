#include <cuda_runtime.h>
__global__ void k_clean(const float* in, float* out) {
    float acc[8];
    #pragma unroll 8
    for (int i = 0; i < 8; ++i) acc[i] = in[threadIdx.x + i];
    float s = 0.0f;
    #pragma unroll 8
    for (int i = 0; i < 8; ++i) s += acc[i];
    out[threadIdx.x] = s;
}

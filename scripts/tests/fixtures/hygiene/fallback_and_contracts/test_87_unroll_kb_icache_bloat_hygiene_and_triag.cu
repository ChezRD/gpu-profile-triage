#include <cuda_runtime.h>
__global__ void k_bad_unroll(const float* in, float* out, int k) {
    float acc[8];
    #pragma unroll 1
    for (int i = 0; i < 8; ++i) acc[i] = in[threadIdx.x + i];
    out[threadIdx.x] = acc[k & 7];
}

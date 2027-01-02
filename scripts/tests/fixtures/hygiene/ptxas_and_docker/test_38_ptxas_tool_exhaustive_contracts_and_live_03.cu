#include <cuda_runtime.h>
__device__ __noinline__ float helper_heavy(float x) {
    float y = x;
    for (int i = 0; i < 8; ++i) y = __fmaf_rn(y, 1.01f, 0.1f);
    return y;
}
__global__ void k_outlined(const float* __restrict__ in, float* __restrict__ out) {
    out[threadIdx.x] = helper_heavy(in[threadIdx.x]);
}

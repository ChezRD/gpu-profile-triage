#include <cuda_runtime.h>
__device__ void ext_touch(float* s, int i);
__global__ void k_clean(const float* in, float* out) {
    int i = threadIdx.x;
    out[i] = in[i];
}
__global__ void k_ext2(const float* in, float* out) {
    __shared__ float sm[32];
    int i = threadIdx.x;
    sm[i] = in[i];
    __syncthreads();
    ext_touch(sm, i);
    out[i] = sm[i];
}

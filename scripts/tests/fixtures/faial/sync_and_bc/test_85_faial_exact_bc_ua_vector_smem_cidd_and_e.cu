#include <cuda_runtime.h>
__global__ void k_u4_clean(const uint4* in, uint4* out) {
    __shared__ uint4 sm[128];
    int tid = threadIdx.x;
    sm[tid] = in[tid];
    __syncthreads();
    out[tid] = sm[tid];
}
__global__ void k_u4_conflict(const uint4* in, uint4* out) {
    __shared__ uint4 sm[32][8];
    int tid = threadIdx.x;
    sm[tid & 31][0] = in[tid];
    __syncthreads();
    out[tid] = sm[tid & 31][0];
}

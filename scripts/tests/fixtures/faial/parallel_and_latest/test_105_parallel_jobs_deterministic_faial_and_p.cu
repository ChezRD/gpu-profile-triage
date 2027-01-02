#include <cuda_runtime.h>
__global__ void k_par_det(const int* __restrict__ in, int* __restrict__ out) {
    __shared__ int sm[128];
    int tid = threadIdx.x;
    sm[tid] = in[blockIdx.x * 128 + tid];
    __syncthreads();
    out[blockIdx.x * 128 + tid] = sm[tid ^ 1] + 1;
}

#include <cuda_runtime.h>
__global__ void k_ff_race(const int* __restrict__ in, int* __restrict__ out) {
    __shared__ int sm[128];
    int tid = threadIdx.x;
    sm[tid] = in[tid];
    out[tid] = sm[tid ^ 1];
}

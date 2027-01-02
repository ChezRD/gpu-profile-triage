#include <cuda_runtime.h>
__device__ __noinline__ void phase_a_helper(int* sm, int tid) {
    sm[tid] = sm[tid] * 3 + 7;
    __syncthreads();
}
__global__ void k_multiphase(int* out) {
    __shared__ int sm[128];
    int tid = threadIdx.x;
    sm[tid] = tid;
    __syncthreads();
    phase_a_helper(sm, tid);
    out[tid] = sm[tid];
}

#include <cuda_runtime.h>
#include <stdint.h>
__global__ void k_bc_bad(const int* in, int* out) {
    __shared__ int32_t sm_tile[32][32];
    int tid = threadIdx.x;
    sm_tile[tid][0] = in[tid];
    __syncthreads();
    out[tid] = sm_tile[tid][0];
}

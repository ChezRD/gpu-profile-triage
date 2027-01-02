#include <cuda_runtime.h>
#include <stdint.h>
__global__ void k_bc_ok(const int* in, int* out) {
    __shared__ int32_t sm_pad4[32][33];
    int tid = threadIdx.x;
    sm_pad4[tid][0] = in[tid];
    __syncthreads();
    out[tid] = sm_pad4[tid][0];
}

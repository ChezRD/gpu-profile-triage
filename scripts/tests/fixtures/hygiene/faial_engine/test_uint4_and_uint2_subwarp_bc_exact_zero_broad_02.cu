#include <cuda_runtime.h>
#include <stdint.h>
__global__ void k_u4_conflict8(const uint4* in, uint4* out) {
  __shared__ uint4 sm[1024];
  int tid = threadIdx.x;
  sm[tid * 8] = in[tid];
  __syncthreads();
  out[tid] = sm[tid * 8];
}

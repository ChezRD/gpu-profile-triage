#include <cuda_runtime.h>
#include <stdint.h>
__global__ void k_u2_conflict16(const uint2* in, uint2* out) {
  __shared__ uint2 sm[2048];
  int tid = threadIdx.x;
  sm[tid * 16] = in[tid];
  __syncthreads();
  out[tid] = sm[tid * 16];
}

#include <cuda_runtime.h>
__global__ __launch_bounds__(32) void k_w32(int* out) {
  __shared__ int sm[32];
  int t = threadIdx.x;
  sm[t & 31] = t;
  __syncthreads();
  out[t] = sm[t & 31];
}
__global__ void k_w128(int* out) {
  __shared__ int sm[128];
  int t = threadIdx.x;
  sm[t] = t;
  __syncthreads();
  out[t] = sm[t];
}

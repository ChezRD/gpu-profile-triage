#include <cuda_runtime.h>
__global__ void k_shfl_bc(int* out) {
  __shared__ int sm[32];
  int tid = threadIdx.x;
  int peer = __shfl_xor_sync(0xFFFFFFFFu, tid, 1);
  sm[tid] = peer;
  __syncthreads();
  out[tid] = sm[peer];
}

#include <cuda_runtime.h>
__global__ void k_warp_native(const int* in, int* out) {
  __shared__ int sm[128];
  int tid = threadIdx.x;
  sm[tid] = in[tid];
  __syncthreads();
  int v = __shfl_xor_sync(0xFFFFFFFFu, sm[tid], 16);
  out[tid] = __reduce_max_sync(0xFFFFFFFFu, v);
}

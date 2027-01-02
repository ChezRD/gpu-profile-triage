#include <cuda_runtime.h>
__global__ void k_local_bitcast(const float* in, unsigned int* out) {
  int tid = threadIdx.x;
  float f = in[tid];
  unsigned int u = 0;
  __builtin_memcpy(&u, &f, sizeof(unsigned int));
  out[tid] = u;
}

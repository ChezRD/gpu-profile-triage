#include <cuda_runtime.h>
__global__ void k_smem_memcpy_race(const int* in, int* out) {
  __shared__ int sm[128];
  int tid = threadIdx.x;
  __builtin_memcpy(&sm[tid], &in[tid], sizeof(int));
  out[tid] = sm[(tid + 1) & 127];
}

#include <cuda_runtime.h>
__global__ void k_sw_ft_race(int* out, int op) {
  __shared__ int sm[128];
  int tid = threadIdx.x;
  switch (op) {
    case 2: sm[tid] = tid;
    case 1: out[tid] = sm[(tid + 1) & 127]; break;
    default: break;
  }
}

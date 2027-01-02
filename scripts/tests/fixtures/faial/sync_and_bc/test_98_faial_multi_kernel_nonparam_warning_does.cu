#include <cuda_runtime.h>
__global__ void k_lut_unmodeled(const int* lut, int* out) {
  __shared__ int s[128];
  int tid = threadIdx.x;
  int idx = lut[tid] & 127;
  s[tid] = tid;
  __syncthreads();
  out[tid] = s[idx];
}
__global__ void k_exact_bc16(int* out) {
  __shared__ int s[1024];
  int tid = threadIdx.x;
  s[tid * 16] = tid;
  __syncthreads();
  out[tid] = s[tid * 16];
}

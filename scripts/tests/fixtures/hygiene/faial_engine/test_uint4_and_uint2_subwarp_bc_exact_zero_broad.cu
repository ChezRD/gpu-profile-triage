#include <cuda_runtime.h>
#include <stdint.h>
__global__ void k_u4_stride12_and_bcast(const uint4* in, uint4* out) {
  __shared__ uint4 sm[256];
  int tid = threadIdx.x;
  int row = tid >> 3;
  int col = tid & 7;
  sm[row * 12 + col] = in[tid];
  __syncthreads();
  uint4 a = sm[row * 12 + col];
  uint4 b = sm[0];
  out[tid] = make_uint4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
}
__global__ void k_u2_linear(const uint2* in, uint2* out) {
  __shared__ uint2 sm[128];
  int tid = threadIdx.x;
  sm[tid] = in[tid];
  __syncthreads();
  out[tid] = sm[tid];
}
__global__ void k_mixed_u4_i32(const uint4* in4, const int* ini, uint4* out4, int* outi) {
  __shared__ uint4 sm4[128];
  __shared__ int smi[128];
  int tid = threadIdx.x;
  sm4[tid] = in4[tid];
  smi[tid] = ini[tid];
  __syncthreads();
  out4[tid] = sm4[tid];
  outi[tid] = smi[tid];
}

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
template <int SCALE>
__device__ __forceinline__ float dev_act(int op, float x, float y) {
  switch (op) {
    case 0: return fmaf(x, (float)SCALE, y);
    case 1: return fmaxf(x, y);
    default: return x;
  }
}
__global__ void k_hist_clean(const float* in, float* out1, float* out2, int op, int m_tokens, int hidden_dim, int fwht_block) {
  __shared__ float sm[128];
  int tid = threadIdx.x;
  float acc = 0.0f;
  switch (op) {
    case 2: acc += in[tid];
    case 1: acc = dev_act<127>(op, acc, in[tid]); break;
    default: acc = in[tid]; break;
  }
  sm[tid] = acc;
  __syncthreads();
  for (int i = tid; i < (m_tokens * hidden_dim); i += 128) {
    out1[i] = sm[tid];
  }
  int grp_cnt = hidden_dim / ((fwht_block == 64) ? 64 : 128);
  if ((tid & 31) == 0) {
    for (int g = (tid >> 5); g < grp_cnt; g += 4) {
      out2[g] = sm[tid];
    }
  }
}

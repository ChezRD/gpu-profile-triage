#include <cuda_runtime.h>
#include <stdint.h>
__global__ void k_bitwise_range(const int* pos_ptr, const float* x, float* out, int max_seq) {
  int tid = threadIdx.x;
  int lim = (max_seq < (1 + pos_ptr[0])) ? max_seq : (1 + pos_ptr[0]);
  float acc = 0.0f;
  for (int t = (tid >> 5); t < lim; t += 32) {
    acc += x[t];
  }
  for (int k = ((tid & 7) ^ 3); k < 16; k += 8) {
    acc += x[k];
  }
  for (int u = 0; u < (8 + (tid & 3)); ++u) {
    acc += x[u];
  }
  out[tid] = acc;
}

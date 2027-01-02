#include <cuda_runtime.h>
#include <stdint.h>
struct ExpertDesc { const int* W_ptr; };
struct MoeArgs { const ExpertDesc* experts; };
__global__ void k_moe_ro_race(MoeArgs args, int* out) {
  __shared__ int sm[128];
  int tid = threadIdx.x;
  ExpertDesc d = args.experts[blockIdx.x];
  sm[tid] = d.W_ptr[tid];
  out[tid] = sm[(tid + 1) & 127];
}

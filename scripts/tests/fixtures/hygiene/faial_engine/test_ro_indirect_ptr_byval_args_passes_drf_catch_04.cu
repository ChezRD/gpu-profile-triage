#include <cuda_runtime.h>
#include <stdint.h>
struct ExpertDescW { int* out_ptr; };
struct MoeArgsW { const ExpertDescW* experts; };
__global__ void k_moe_atomic_bad(MoeArgsW args) {
  int tid = threadIdx.x;
  ExpertDescW d = args.experts[blockIdx.x];
  atomicAdd(&d.out_ptr[tid], 1);
}

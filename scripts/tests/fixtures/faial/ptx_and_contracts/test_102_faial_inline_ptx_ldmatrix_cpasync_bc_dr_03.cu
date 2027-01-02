#include <cuda_runtime.h>
#include <stdint.h>
__global__ void k_cpasync_race(const uint4* in, uint4* out) {
  __shared__ __align__(128) uint8_t sm[64 * 128];
  int tid = threadIdx.x;
  uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(&sm[tid * 16]));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(&in[tid]) : "memory");
  asm volatile("cp.async.commit_group;" ::: "memory");
  asm volatile("cp.async.wait_group 0;" ::: "memory");
  out[tid] = reinterpret_cast<uint4*>(sm)[(tid + 1) & 31];
}

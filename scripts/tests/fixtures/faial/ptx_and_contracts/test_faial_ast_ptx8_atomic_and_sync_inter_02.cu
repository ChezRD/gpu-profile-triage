#include <cuda_runtime.h>
#include <stdint.h>
__global__ void k_st(uint32_t* out) {
  __shared__ __align__(128) uint8_t sm[64 * 128];
  int tid = threadIdx.x;
  uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sm[tid * 16]));
  uint32_t r0 = tid, r1 = tid, r2 = tid, r3 = tid;
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared::cta.b16 [%0], {%1, %2, %3, %4}" :: "r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
  out[tid] = reinterpret_cast<uint32_t*>(sm)[((tid + 1) & 31) * 4];
}

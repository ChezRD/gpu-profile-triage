#include <cuda_runtime.h>
#include <stdint.h>
__global__ void k_m16(uint32_t* out) {
  __shared__ __align__(128) uint8_t sm[32 * 16];
  int tid = threadIdx.x;
  if (tid == 16) reinterpret_cast<uint32_t*>(sm)[8 * 4] = 42u;
  uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sm[(tid & 15) * 16]));
  uint32_t r0, r1, r2, r3;
  asm volatile("ldmatrix.sync.aligned.m16n16.x1.trans.shared::cta.b8 {%0,%1,%2,%3}, [%4];" : "=r"(r0),"=r"(r1),"=r"(r2),"=r"(r3) : "r"(addr));
  out[tid] = r0 ^ r1 ^ r2 ^ r3;
}

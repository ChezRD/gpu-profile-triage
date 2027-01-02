#include <cuda_runtime.h>
#include <stdint.h>
__global__ void k_xor_clean(const uint32_t* in, uint32_t* out) {
  __shared__ __align__(128) uint8_t sm[32 * 128];
  int tid = threadIdx.x;
  uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sm[tid * 128]));
  addr ^= static_cast<uint32_t>((tid & 7) << 4);
  uint32_t r0, r1, r2, r3;
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
  out[tid] = r0 + in[tid];
}
__global__ void k_compound_add_conflict(const uint4* in, uint32_t* out) {
  __shared__ __align__(128) uint8_t sm[32 * 128];
  int tid = threadIdx.x;
  uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(sm));
  dst += static_cast<uint32_t>((tid & 7) << 7);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(&in[tid]) : "memory");
  asm volatile("cp.async.commit_group;" ::: "memory");
  asm volatile("cp.async.wait_group 0;" ::: "memory");
  __syncthreads();
  out[tid] = sm[tid];
}

#include <cuda_runtime.h>
#include <stdint.h>
__device__ __forceinline__ void ldsm_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__global__ void k_ptx_mixed(const uint4* in, const int* idx_in, uint32_t* out) {
  __shared__ __align__(128) uint8_t sm_good[64 * 128];
  __shared__ __align__(128) uint8_t sm_bad[64 * 128];
  __shared__ int lut[256];
  int tid = threadIdx.x;
  uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(&sm_good[tid * 16]));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(&in[tid]) : "memory");
  asm volatile("cp.async.commit_group;" ::: "memory");
  asm volatile("cp.async.wait_group 0;" ::: "memory");
  lut[tid] = tid;
  __syncthreads();
  uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sm_bad[(tid & 7) * 128]));
  uint32_t r0, r1, r2, r3;
  ldsm_x4(r0, r1, r2, r3, addr);
  int v = lut[idx_in[tid] & 255];
  out[tid] = r0 + v;
}

#include <cstdint>
__device__ __forceinline__ uint32_t smem_u32_addr(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void ldmatrix_x4(uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(a0),"=r"(a1),"=r"(a2),"=r"(a3) : "r"(addr));
}
__global__ void k(uint32_t* out) {
    __shared__ uint32_t s[1024]; int tid = threadIdx.x; s[tid] = tid; __syncthreads();
    uint32_t a0, a1, a2, a3; ldmatrix_x4(a0, a1, a2, a3, smem_u32_addr(&s[(tid & 31) * 32]));
    out[tid] = a0 + a1 + a2 + a3;
}

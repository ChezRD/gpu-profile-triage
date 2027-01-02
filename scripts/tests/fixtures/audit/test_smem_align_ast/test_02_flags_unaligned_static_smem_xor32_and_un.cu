#include <cstdint>
#include <cuda_runtime.h>
__device__ __forceinline__ uint32_t smem_u32_addr(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void ldmatrix_x4(uint32_t& r0, uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x1.shared.b16 {%0}, [%1];" : "=r"(r0) : "r"(addr));
}
__global__ void k_no_align(uint32_t* out) {
    __shared__ uint4 pad[2];
    __shared__ uint4 s_x[2][64][4];
    const uint32_t sx = smem_u32_addr(&s_x[0][threadIdx.x & 63][0]);
    uint32_t r0;
    ldmatrix_x4(r0, sx ^ 32u);
    out[threadIdx.x] = r0 + pad[0].x;
}
__global__ void k_align32_too_small(uint32_t* out) {
    __shared__ alignas(32) uint4 s_y[2][64][4];
    uint32_t sy = smem_u32_addr(&s_y[0][threadIdx.x & 63][0]);
    uint32_t r0;
    ldmatrix_x4(r0, sy ^ 32u);
    out[threadIdx.x] = r0;
}

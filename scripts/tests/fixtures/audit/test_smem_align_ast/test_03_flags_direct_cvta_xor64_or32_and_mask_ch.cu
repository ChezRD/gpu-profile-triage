#include <cstdint>
#include <cuda_runtime.h>
__device__ __forceinline__ uint32_t smem_u32_addr(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void ldmatrix_x4(uint32_t& r0, uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x1.shared.b16 {%0}, [%1];" : "=r"(r0) : "r"(addr));
}
__global__ void k_direct_xor64(uint32_t* out) {
    __shared__ alignas(64) uint4 s_a[2][64][4];
    uint32_t r0;
    ldmatrix_x4(r0, static_cast<uint32_t>(__cvta_generic_to_shared(&s_a[0][0][0])) ^ 64u);
    out[threadIdx.x] = r0;
}
__global__ void k_or_and_chained(uint32_t* out) {
    __shared__ uint4 s_b[2][64][4];
    uint32_t p0 = smem_u32_addr(&s_b[0][0][0]);
    uint32_t p1 = p0 + 16u;
    uint32_t p2 = p1 | 32u;
    uint32_t r0;
    ldmatrix_x4(r0, p2);
    out[threadIdx.x] = r0;
}
__global__ void k_align_and_mask(uint32_t* out) {
    __shared__ uint4 s_c[2][64][4];
    uint32_t p0 = smem_u32_addr(&s_c[0][0][0]);
    uint32_t p1 = p0 & ~31u;
    uint32_t r0;
    ldmatrix_x4(r0, p1);
    out[threadIdx.x] = r0;
}
__global__ void k_bounded_swizzle(uint32_t* out) {
    __shared__ uint4 s_d[2][64][4];
    int row = (int)threadIdx.x;
    uint32_t p0 = smem_u32_addr(&s_d[0][row & 63][0]);
    uint32_t r0;
    ldmatrix_x4(r0, p0 ^ (((row >> 1) & 3) << 4));
    out[threadIdx.x] = r0;
}

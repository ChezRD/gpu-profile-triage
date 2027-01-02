#include <cstdint>
__device__ __forceinline__ uint32_t smem_u32_addr(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void cp_async16(uint32_t d, const void* s) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(d), "l"(s) : "memory"); }
__global__ void k(const uint4* __restrict__ in, uint4* __restrict__ out) {
    __shared__ uint4 s[64]; int tid = threadIdx.x;
    for (int ks = 0; ks < 2; ++ks) {
        cp_async16(smem_u32_addr(s + tid), in + ks * 64 + tid);
        asm volatile("cp.async.commit_group;" ::: "memory"); asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads(); out[ks * 64 + tid] = s[tid ^ 1];
    }
}

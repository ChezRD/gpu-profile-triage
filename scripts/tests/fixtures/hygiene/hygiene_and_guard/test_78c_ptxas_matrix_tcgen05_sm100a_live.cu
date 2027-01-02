#include <cuda_runtime.h>
#include <stdint.h>
__global__ void k_tmem_alloc_dealloc(uint32_t* out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    __shared__ uint32_t sm_addr;
    if (threadIdx.x < 32) {
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 32;" :: "r"((uint32_t)__cvta_generic_to_shared(&sm_addr)));
        uint32_t t = sm_addr;
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 32;" :: "r"(t));
        if (threadIdx.x == 0) *out = t;
    }
#else
    if (threadIdx.x == 0) *out = 0;
#endif
}

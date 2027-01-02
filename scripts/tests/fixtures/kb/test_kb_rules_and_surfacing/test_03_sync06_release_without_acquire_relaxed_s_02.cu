#include <stdint.h>
__global__ void k_prod(uint32_t* flag) {
    asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(flag), "r"(1u) : "memory");
}
__global__ void k_cons(uint32_t* flag, uint32_t* out) {
    uint32_t v = 0;
    while (v == 0) {
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(flag) : "memory");
    }
    out[threadIdx.x] = v;
}

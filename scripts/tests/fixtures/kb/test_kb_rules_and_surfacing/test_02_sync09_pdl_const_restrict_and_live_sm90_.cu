#include <stdint.h>
__global__ void k_pdl_bad(const uint32_t* __restrict__ W, const uint32_t* __restrict__ X, uint32_t* Y) {
    int tid = threadIdx.x;
    uint32_t w0 = W[tid];
    asm volatile("griddepcontrol.wait;" ::: "memory");
    Y[tid] = w0 ^ X[tid];
}

#include <stdint.h>
__global__ void k_pdl_good(uint32_t* W, uint32_t* X, uint32_t* Y) {
    int tid = threadIdx.x;
    uint32_t w0 = W[tid];
    asm volatile("griddepcontrol.wait;" ::: "memory");
    Y[tid] = w0 ^ X[tid];
}

#include <stdint.h>
__global__ void k_clean_lut_k16(const uint32_t* W, const uint32_t* A, const uint32_t* B, int32_t* C, uint32_t t0, uint32_t t1) {
    int t = threadIdx.x;
    uint32_t w = __byte_perm(t0, t1, W[t]);
    uint32_t a0 = A[t], a1 = A[t + 32], b0 = B[t];
    int32_t d0 = (int32_t)w, d1 = 0, d2 = 0, d3 = 0;
    asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
                 "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%8,%9,%10};"
                 : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
                 : "r"(a0), "r"(a1), "r"(b0), "r"(d0), "r"(d1), "r"(d2), "r"(d3));
    C[t] = d0 + d1 + d2 + d3;
}

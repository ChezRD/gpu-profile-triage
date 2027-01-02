#include <stdint.h>
__constant__ int8_t c_lut[16];
__global__ void k_div_ldc(const uint32_t* W, int* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint32_t q = W[i];
    out[i] = (int)c_lut[q & 15u] + (int)c_lut[(q >> 4) & 15u];
}
__global__ void k_half_zero_k32(const uint32_t* A, const uint32_t* B, int32_t* C) {
    int t = threadIdx.x;
    uint32_t a0 = A[t], a1 = A[t + 32], b0 = B[t], z = 0u;
    int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"
                 : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
                 : "r"(a0), "r"(a1), "r"(z), "r"(z), "r"(b0), "r"(z),
                   "r"(d0), "r"(d1), "r"(d2), "r"(d3));
    C[t] = d0 + d1 + d2 + d3;
}

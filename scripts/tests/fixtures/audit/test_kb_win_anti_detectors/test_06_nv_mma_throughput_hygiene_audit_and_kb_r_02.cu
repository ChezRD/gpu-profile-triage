#include <stdint.h>
#if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ >= 13)
#pragma nv_mma_throughput
#endif
__global__ void k_r2b_imma_clean(int32_t* out) {
    int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};" : "+r"(d0),"+r"(d1),"+r"(d2),"+r"(d3) : "r"(0),"r"(0),"r"(0),"r"(0),"r"(0),"r"(0));
    out[threadIdx.x] = d0;
}
// MMA_THROUGHPUT_CHECKED(reason=ablation_regression -4.0pct on sm_89)
__global__ void k_r2b_imma_checked(int32_t* out) {
    int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};" : "+r"(d0),"+r"(d1),"+r"(d2),"+r"(d3) : "r"(0),"r"(0),"r"(0),"r"(0),"r"(0),"r"(0));
    out[threadIdx.x] = d0;
}

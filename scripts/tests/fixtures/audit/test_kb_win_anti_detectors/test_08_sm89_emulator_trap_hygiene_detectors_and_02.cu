#include <stdint.h>
__global__ void k_bad_s8_sp(int32_t* out) {
    int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
    uint32_t meta = 0;
    asm volatile("mma.sp.sync.aligned.m16n8k64.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9,%10,%11},{%0,%1,%2,%3},%12,1;" : "+r"(d0),"+r"(d1),"+r"(d2),"+r"(d3) : "r"(0),"r"(0),"r"(0),"r"(0),"r"(0),"r"(0),"r"(0),"r"(0),"r"(meta));
    out[threadIdx.x] = d0;
}

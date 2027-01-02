#include <stdint.h>
__global__ void k_bad_sm89_traps(uint32_t* out, float fv) {
    __shared__ uint32_t s_cnt;
    float d0 = 0, d1 = 0, d2 = 0, d3 = 0;
    uint32_t meta = 0, r = 0, wid = 0;
    asm volatile("mma.sp::ordered_metadata.sync.aligned.m16n8k32.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9,%10,%11},{%0,%1,%2,%3},%12,0x2;" : "+f"(d0),"+f"(d1),"+f"(d2),"+f"(d3) : "r"(0),"r"(0),"r"(0),"r"(0),"r"(0),"r"(0),"r"(0),"r"(0),"r"(meta));
    asm volatile("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5},{%6,%7},{%0,%1,%2,%3};" : "+f"(d0),"+f"(d1),"+f"(d2),"+f"(d3) : "r"(0),"r"(0),"r"(0),"r"(0));
    asm volatile("atom.shared.sys.add.u32 %0, [%1], 1;" : "=r"(r) : "l"(&s_cnt) : "memory");
    asm volatile("bar.sync 1, 0;" ::: "memory");
    asm volatile("mov.u32 %0, %%warpid;" : "=r"(wid));
    int v1 = __shfl_down_sync(0xffffffffu, (int)wid, 10, 8);
    int v2 = __shfl_xor_sync(0x55555555u, v1, 1, 32);
    unsigned mm = __match_any_sync(0xffffffffu, fv);
    out[threadIdx.x] = (uint32_t)v2 + mm + r + (uint32_t)d0;
}

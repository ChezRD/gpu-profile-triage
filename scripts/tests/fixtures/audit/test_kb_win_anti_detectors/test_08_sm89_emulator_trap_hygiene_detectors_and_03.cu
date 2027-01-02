#include <stdint.h>
__global__ void k_clean_sm89(uint32_t* out, uint32_t key) {
    __shared__ uint32_t s_cnt;
    float d0 = 0, d1 = 0, d2 = 0, d3 = 0;
    double f0 = 0, f1 = 0;
    uint32_t meta = 0, r = 0;
    asm volatile("mma.sp::ordered_metadata.sync.aligned.m16n8k32.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9,%10,%11},{%0,%1,%2,%3},%12,0x1;" : "+f"(d0),"+f"(d1),"+f"(d2),"+f"(d3) : "r"(0),"r"(0),"r"(0),"r"(0),"r"(0),"r"(0),"r"(0),"r"(0),"r"(meta));
    asm volatile("mma.sync.aligned.m8n8k4.row.col.f64.f64.f64.f64 {%0,%1},{%2},{%3},{%0,%1};" : "+d"(f0),"+d"(f1) : "d"(1.0),"d"(1.0));
    asm volatile("atom.shared.cta.add.u32 %0, [%1], 1;" : "=r"(r) : "l"(&s_cnt) : "memory");
    int v1 = __shfl_down_sync(0xffffffffu, (int)key, 4, 8);
    int v2 = __shfl_xor_sync(0xffffffffu, v1, 1, 32);
    unsigned mm = __match_any_sync(0xffffffffu, key);
    // WARPID_OK(reason=telemetry diagnostic slot only, never array index)
    uint32_t slot = 0;
    asm volatile("mov.u32 %0, %%warpid;" : "=r"(slot));
    out[threadIdx.x] = (uint32_t)v2 + mm + r + slot + (uint32_t)d0 + (uint32_t)f0;
}

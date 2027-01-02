#include <cuda_runtime.h>
#include <stdint.h>
__global__ void k_redux_pack(const float* __restrict__ x, uint32_t* __restrict__ out, float* __restrict__ mx) {
    int i = threadIdx.x * 4;
    float v0 = x[i], v1 = x[i+1], v2 = x[i+2], v3 = x[i+3];
    float am = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    uint32_t wm = __reduce_max_sync(0xFFFFFFFFu, __float_as_uint(am));
    uint32_t packed;
    asm("{ .reg .s32 p0, p1, p2, p3; .reg .b32 q; "
        "cvt.rni.s32.f32 p0, %1; cvt.rni.s32.f32 p1, %2; "
        "cvt.rni.s32.f32 p2, %3; cvt.rni.s32.f32 p3, %4; "
        "cvt.pack.sat.s8.s32.b32 q, p3, p2, 0; "
        "cvt.pack.sat.s8.s32.b32 %0, p1, p0, q; }"
        : "=r"(packed) : "f"(v0), "f"(v1), "f"(v2), "f"(v3));
    out[threadIdx.x] = packed;
    if (threadIdx.x == 0) mx[0] = __uint_as_float(wm);
}
__global__ void k_has_atomic(int* dst) { atomicAdd(dst, 1); }
int main() { return 0; }

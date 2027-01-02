#include <cuda_runtime.h>
#include <stdint.h>
__global__ void k_mufu_heavy(const float* __restrict__ in, float* __restrict__ out, int n) {
    int i = threadIdx.x;
    float x0 = in[i], x1 = in[i+32], x2 = in[i+64], x3 = in[i+96];
    float e0, r0, r1, r2, r3;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e0) : "f"(-x0));
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r0) : "f"(1.0f + e0));
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r1) : "f"(x1));
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r2) : "f"(x2));
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r3) : "f"(x3));
    out[i] = r0 + r1 + r2 + r3;
}
__global__ void k_magic_rcp_rsq(const float* __restrict__ in, float* __restrict__ out) {
    int i = threadIdx.x;
    float x = in[i];
    float yr = __uint_as_float(0x7EF311C2u - __float_as_uint(x));
    yr = __fmaf_rn(yr, __fmaf_rn(-x, yr, 1.0f), yr);
    float ys = __uint_as_float(0x5F375A86u - (__float_as_uint(x) >> 1));
    ys = __fmaf_rn(ys, __fmaf_rn(-0.5f * x, ys * ys, 0.5f), ys);
    out[i] = yr + ys;
}
__global__ void k_tanh_mod(const float* __restrict__ in, float* __restrict__ out) {
    int i = threadIdx.x;
    float x = in[i];
    float th;
    asm("tanh.approx.f32 %0, %1;" : "=f"(th) : "f"(0.5f * x));
    float q = __fmaf_rn(x, 1.0f / 253.0f, 12582912.0f) - 12582912.0f;
    float r = __fmaf_rn(-q, 253.0f, x);
    out[i] = th + r;
}
int main() { return 0; }

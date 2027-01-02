#include <cuda_runtime.h>
__global__ void k_heavy_ex2_rcp(const float* in, float* out) {
    int i = threadIdx.x;
    float x = in[i], e, r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(-x));
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(1.0f + e));
    out[i] = x * r;
}
__global__ void k_light_rcp_f2i(const float* in, int* out) {
    int i = threadIdx.x;
    float a = in[i], b = in[i+32], r0, r1;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r0) : "f"(a));
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r1) : "f"(b));
    float acc = r0 + r1;
    #pragma unroll
    for (int k = 0; k < 20; ++k) acc = __fmaf_rn(acc, 1.001f, 0.001f);
    out[i] = (int)acc;
}
int main() { return 0; }

#include <cuda_runtime.h>
#include <stdint.h>
__global__ void k_clean_fma(const float* __restrict__ in, float* __restrict__ out) {
    int i = threadIdx.x;
    float x = in[i];
    out[i] = __fmaf_rn(x, 1.5f, 0.25f);
}
__global__ void k_vq_mufu_clash(const float* __restrict__ in, int* __restrict__ out) {
    int i = threadIdx.x;
    float a, b;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(a) : "f"(in[i]));
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(b) : "f"(in[i + 32]));
    out[i] = (int)(a + b);
}
__global__ void k_native_mod(const int* __restrict__ in, int* __restrict__ out) {
    int i = threadIdx.x;
    out[i] = in[i] % 253;
}
int main() { return 0; }

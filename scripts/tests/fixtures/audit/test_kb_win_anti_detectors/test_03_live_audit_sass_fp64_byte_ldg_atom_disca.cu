#include <stdint.h>
__global__ void k_acc_fp64(const float* in, float* out) {
    int i = threadIdx.x;
    out[i] = (float)((double)in[i] * 3.141592653589793 + 0.1);
}
__global__ void k_byte_storm(const uint8_t* in, int* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int b = i * 6;
    out[i] = (int)in[b] + (int)in[b+1] + (int)in[b+2] + (int)in[b+3] + (int)in[b+4] + (int)in[b+5];
}
__global__ void k_atom_disc(const float* in, float* dst) {
    int i = threadIdx.x;
    float old;
    asm volatile("atom.global.add.f32 %0, [%1], %2;" : "=f"(old) : "l"(dst + i), "f"(in[i]) : "memory");
}
__global__ void k_scalar_f2i(const float* in, int* out) {
    int i = threadIdx.x * 8;
    #pragma unroll
    for (int k = 0; k < 8; ++k) out[i + k] = __float2int_rn(in[i + k]);
}

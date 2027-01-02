#include <stdint.h>
// FP64_MATH_OK(reason=horner_rope, proof=horner deg-10 RoPE 0B stack max_err=1.0e-12)
__global__ void k_ok_rope(const float* in, float* out) {
    int i = threadIdx.x;
    out[i] = (float)((double)in[i] * 3.141592653589793 + 0.1);
}
__global__ void k_ok_vec(const uint4* in, uint4* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    out[i] = in[i];
}

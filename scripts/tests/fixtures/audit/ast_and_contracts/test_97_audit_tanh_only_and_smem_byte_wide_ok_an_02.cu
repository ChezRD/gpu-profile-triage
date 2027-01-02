#include <cuda_runtime.h>
#include <stdint.h>
__global__ void k_tanh_f2i_clash(const float* __restrict__ in, int* __restrict__ out) {
    int i = threadIdx.x;
    float x0 = in[i], x1 = in[i + 32], t0, t1;
    asm("tanh.approx.f32 %0, %1;" : "=f"(t0) : "f"(x0));
    asm("tanh.approx.f32 %0, %1;" : "=f"(t1) : "f"(x1));
    out[i] = __float2int_rn(t0 * 127.0f) + __float2int_rn(t1 * 127.0f);
}
// SMEM_BYTE_WIDE_OK(reason=ablation_regression, proof=slower without numbers)
__global__ void k_smem_b8_bad_proof(const int8_t* __restrict__ in, int8_t* __restrict__ out, int k) {
    __shared__ int8_t sb[128];
    int i = threadIdx.x;
    sb[i] = in[i];
    __syncthreads();
    out[i] = sb[(i + k) & 127];
}
int main() {
    k_tanh_f2i_clash<<<1, 32>>>(nullptr, nullptr);
    k_smem_b8_bad_proof<<<1, 128>>>(nullptr, nullptr, 1);
    return 0;
}

#include <cuda_runtime.h>
#include <stdint.h>
namespace outer { namespace inner {
__device__ __forceinline__ uint32_t bitcast_f2u(float x) {
    uint32_t bits = 0u;
    __builtin_memcpy(&bits, &x, sizeof(bits));
    return bits;
}
__global__ void k_clean_math(const float* in, uint32_t* out) {
    __shared__ float sm[128];
    int tid = threadIdx.x;
    sm[tid] = in[tid];
    __syncthreads();
    float m = fmaxf(sm[tid], sm[tid ^ 1]);
    out[tid] = bitcast_f2u(m);
}
__global__ void k_racy_fmaxf(const float* in, float* out) {
    __shared__ float sm[128];
    int tid = threadIdx.x;
    sm[tid] = in[tid];
    out[tid] = fmaxf(sm[tid], sm[tid ^ 1]);
}
} }

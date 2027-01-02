#include <cstdint>
#include <cuda_runtime.h>
struct BadCtx { int off; };
__device__ __forceinline__ BadCtx make_bad() { BadCtx r; r.off = 0; return r; }
__global__ void k_neg_struct_race(float* __restrict__ out) { BadCtx c = make_bad(); out[c.off] = static_cast<float>(threadIdx.x); }
__global__ void k_neg_dm_div(const int* __restrict__ d_m_ptr, float* __restrict__ out) {
    __shared__ float s[64];
    if ((d_m_ptr ? d_m_ptr[threadIdx.x] : 1) > 0) { s[threadIdx.x] = 1.0f; __syncthreads(); out[threadIdx.x] = s[threadIdx.x ^ 1]; }
}

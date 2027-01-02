#include <cuda_runtime.h>
__global__ void k_f4_pad8(const float4* in, float4* out) {
    __shared__ __align__(16) float sm[16][128 + 8];
    int tid = threadIdx.x;
    int r = tid & 7, c = tid >> 3;
    reinterpret_cast<float4*>(&sm[r][c * 4])[0] = in[tid];
    __syncthreads();
    out[tid] = reinterpret_cast<float4*>(&sm[r][c * 4])[0];
}

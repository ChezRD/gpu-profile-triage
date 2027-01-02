#include <cuda_runtime.h>
#include <stdint.h>
__global__ void k_u4_cast_stride12(const uint4* __restrict__ in, uint32_t* __restrict__ out) {
    __shared__ __align__(16) uint32_t sm[4 * 48];
    int lane = threadIdx.x & 31;
    uint4* s4 = reinterpret_cast<uint4*>(sm);
    int t_i = lane >> 3;
    int in_t = lane & 7;
    s4[t_i * 12 + in_t] = in[lane];
    __syncwarp();
    out[lane] = sm[lane];
}

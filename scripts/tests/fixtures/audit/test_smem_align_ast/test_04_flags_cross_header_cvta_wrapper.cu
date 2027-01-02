#include "prims.cuh"
#include <cuda_runtime.h>
__global__ void k_cross_hdr(uint32_t* out) {
    __shared__ uint4 s_x[2][64][4];
    uint32_t sx = my_custom_to_shared(&s_x[0][0][0]);
    out[threadIdx.x] = sx ^ 32u;
}

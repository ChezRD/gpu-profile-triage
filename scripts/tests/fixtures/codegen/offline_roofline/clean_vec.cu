#include <stdint.h>

extern "C" __global__ void k_clean_vec(const uint4* __restrict__ x, uint4* __restrict__ y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    uint4 acc = make_uint4(0u, 0u, 0u, 0u);
    for (int k = 0; k < n; ++k) {
        uint4 v = x[i + k * 256];
        acc.x ^= v.x;
        acc.y ^= v.y;
        acc.z ^= v.z;
        acc.w ^= v.w;
    }
    y[i] = acc;
}

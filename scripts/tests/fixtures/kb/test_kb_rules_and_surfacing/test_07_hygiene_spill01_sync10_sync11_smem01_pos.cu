#include <stdint.h>
__device__ __noinline__ void helper_bad(const int* w, float acc[4][4]) {
    acc[0][0] += (float)w[threadIdx.x];
}
__global__ void k_bad_all(const int* w, float* out) {
    __shared__ float static_red[4];
    extern __shared__ __align__(16) unsigned char raw[];
    int lane = threadIdx.x & 31;
    uint32_t sg = 0xFu << (lane & ~3u);
    float v = (float)w[threadIdx.x];
    v = fmaxf(v, __shfl_xor_sync(sg, v, 1));
    asm volatile("bar.sync 1, 64;" ::: "memory");
    float acc[4][4] = {};
    helper_bad(w, acc);
    static_red[threadIdx.x & 3] = v;
    raw[threadIdx.x] = (unsigned char)acc[0][0];
    out[threadIdx.x] = static_red[0] + (float)raw[0];
}

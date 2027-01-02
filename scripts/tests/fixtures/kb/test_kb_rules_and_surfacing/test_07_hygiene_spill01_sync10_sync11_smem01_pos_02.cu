#include <stdint.h>
struct Acc4 { float v[4][4]; };
__device__ __noinline__ Acc4 helper_good(const int* w) {
    Acc4 a = {};
    a.v[0][0] = (float)w[threadIdx.x];
    return a;
}
__global__ void k_clean_all(const int* w, float* out) {
    __shared__ float static_red[4];
    extern __shared__ __align__(128) unsigned char raw[];
    int lane = threadIdx.x & 31;
    uint32_t sg = 0xFu << (lane & ~3u);
    float v = (float)w[threadIdx.x];
    if (__activemask() == 0xffffffffu) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    } else {
        v = fmaxf(v, __shfl_xor_sync(sg, v, 1));
    }
    asm volatile("barrier.sync 1, 64;" ::: "memory");
    Acc4 acc = helper_good(w);
    static_red[threadIdx.x & 3] = v;
    raw[threadIdx.x] = (unsigned char)acc.v[0][0];
    out[threadIdx.x] = static_red[0] + (float)raw[0];
}

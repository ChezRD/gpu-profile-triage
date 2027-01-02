#include "helpers.cuh"
__global__ void k_live_entry(const int* in, int* out) {
    int v = in[threadIdx.x];
    out[threadIdx.x] = live_helper(v) + live_tpl<2>(v);
}
int host_dispatch(int x) {
    int (*fn)(int) = &live_cb;
    return fn(x);
}

#include <cuda_runtime.h>
template <int N, bool Flag>
__global__ void k_tmpl_demo(int* out) {
    int t = threadIdx.x;
    if (t < N) out[t] = Flag ? (t + 1) : t;
}
__global__ void k_cond_update(cudaGraphConditionalHandle h, int* flag) {
    if (threadIdx.x == 0) {
        cudaGraphSetConditional(h, (*flag > 0) ? 1u : 0u);
    }
}
template __global__ void k_tmpl_demo<32, true>(int*);

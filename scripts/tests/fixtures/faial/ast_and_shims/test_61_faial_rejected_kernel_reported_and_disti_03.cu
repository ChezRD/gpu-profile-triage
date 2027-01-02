#include <cuda_runtime.h>
template <int N>
__global__ void k_tpl_only(const int* in, int* out) {
    __shared__ int sm[N];
    int i = threadIdx.x;
    if (i < N) { sm[i] = in[i]; __syncthreads(); out[i] = sm[i]; }
}

#include <cuda_runtime.h>
__global__ void k_div(int* out) {
    __shared__ int sm[64];
    int t = threadIdx.x;
    if (t < 32) {
        sm[t] = t;
        __syncthreads();
    }
    out[t] = (t < 32) ? sm[t ^ 1] : t;
}

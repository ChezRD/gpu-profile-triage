#include <cuda_runtime.h>
__global__ void k_bitshift_lut(const unsigned int* __restrict__ codes, int* __restrict__ out) {
    __shared__ int sm[256];
    int tid = threadIdx.x;
    sm[tid] = tid;
    __syncthreads();
    int acc = 0;
    for (int s = 0; s < 32; ++s) {
        acc += sm[tid ^ s];
    }
    unsigned int c = codes[tid] & 255u;
    out[tid] = acc + sm[c];
}

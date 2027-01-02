#include <cuda_runtime.h>
__global__ void k_lut(const int* in, int* out) {
    __shared__ int lut[256];
    int tid = threadIdx.x;
    lut[tid] = in[tid];
    lut[tid + 128] = in[tid + 128];
    __syncthreads();
    int w = in[tid] & 255;
    out[tid] = lut[w ^ (tid & 15)];
}

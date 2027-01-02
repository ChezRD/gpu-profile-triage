#include <cuda_runtime.h>
#include <cstdio>

extern "C" __global__ void bad_no_syncwarp(int* out) {
    __shared__ int sm[128];
    sm[threadIdx.x] = threadIdx.x;
    int v = __shfl_sync(0xFFFFFFFFu, threadIdx.x, 0);
    out[threadIdx.x] = sm[threadIdx.x ^ 1] + v;
}

int main() {
    int* d_out = nullptr;
    if (cudaMalloc(&d_out, 128 * sizeof(int)) != cudaSuccess) return 2;
    bad_no_syncwarp<<<1, 128>>>(d_out);
    cudaError_t e = cudaDeviceSynchronize();
    cudaFree(d_out);
    return (e == cudaSuccess) ? 0 : 3;
}

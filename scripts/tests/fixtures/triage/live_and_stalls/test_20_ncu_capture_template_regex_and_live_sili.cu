#include <cuda_runtime.h>
template <int N, bool FLAG>
__global__ void k_tpl_demo(int* a) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) a[i] = FLAG ? (i + 1) : (i - 1);
}
int main() {
    int *d = nullptr; cudaMalloc(&d, 256*4);
    k_tpl_demo<64, true><<<1, 64>>>(d);
    k_tpl_demo<32, false><<<1, 32>>>(d);
    cudaDeviceSynchronize(); cudaFree(d);
}

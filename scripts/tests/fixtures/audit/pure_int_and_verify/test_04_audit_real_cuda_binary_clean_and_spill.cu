#include <cuda_runtime.h>
__global__ void k_spill(int* a, int idx) {
    volatile int local_arr[64];
    for (int i = 0; i < 64; ++i) local_arr[i] = a[i] + i;
    a[threadIdx.x] = local_arr[(idx + threadIdx.x) & 63];
}
int main() { int* d = nullptr; cudaMalloc(&d, 256); k_spill<<<1, 32>>>(d, 3); cudaDeviceSynchronize(); cudaFree(d); }

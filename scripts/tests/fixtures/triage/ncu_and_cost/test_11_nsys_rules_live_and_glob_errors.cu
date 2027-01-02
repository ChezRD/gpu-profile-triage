#include <cuda_runtime.h>
__global__ void k_add(int* a) { int i = threadIdx.x; a[i] += 1; }
int main() {
    int h[32] = {0}; int *d = nullptr;
    cudaMalloc(&d, sizeof(h));
    k_add<<<1, 32>>>(d);
    cudaMemcpy(d, h, sizeof(h), cudaMemcpyHostToDevice);
    cudaDeviceSynchronize();
    cudaMemcpy(h, d, sizeof(h), cudaMemcpyDeviceToHost);
    k_add<<<1, 32>>>(d);
    cudaDeviceSynchronize();
    cudaFree(d);
}

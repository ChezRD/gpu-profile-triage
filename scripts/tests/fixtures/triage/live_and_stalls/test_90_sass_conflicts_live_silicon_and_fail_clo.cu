#include <cuda_runtime.h>
__global__ void k_smem_bc32(int* out) {
    __shared__ int sm[32][32];
    int t = threadIdx.x;
    sm[t][0] = t;
    __syncthreads();
    int acc = 0;
    for (int r = 0; r < 16; ++r) acc += sm[(t + r) & 31][0];
    out[blockIdx.x * 32 + t] = acc;
}
__global__ void k_smem_clean(int* out) {
    __shared__ int sm[32];
    int t = threadIdx.x;
    sm[t] = t;
    __syncthreads();
    int acc = 0;
    for (int r = 0; r < 16; ++r) acc += sm[(t + r) & 31];
    out[blockIdx.x * 32 + t] = acc;
}
int main() {
    int *d = nullptr; cudaMalloc(&d, 4096 * sizeof(int));
    k_smem_bc32<<<64, 32>>>(d);
    k_smem_clean<<<64, 32>>>(d);
    cudaDeviceSynchronize(); cudaFree(d);
}

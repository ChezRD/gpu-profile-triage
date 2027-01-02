#include <cuda_runtime.h>
__global__ void k_mat_ok(const int* a, int* b, int n) {
    __shared__ int sm[128];
    int i = threadIdx.x;
    sm[i] = (i < n) ? a[i] : 0;
    __syncthreads();
    if (i < n) b[i] = sm[i] + 1;
}
int main() {
    int *da = nullptr, *db = nullptr; cudaMalloc(&da, 512); cudaMalloc(&db, 512);
    cudaMemset(da, 0, 512); k_mat_ok<<<1, 128>>>(da, db, 128); cudaDeviceSynchronize();
    cudaFree(da); cudaFree(db); return 0;
}

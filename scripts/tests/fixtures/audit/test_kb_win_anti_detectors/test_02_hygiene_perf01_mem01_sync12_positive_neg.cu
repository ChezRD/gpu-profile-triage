#include <cuda_runtime.h>
#include <stdlib.h>
__global__ void k_bad_rcp_and_max(const float* x, float* out) {
    __shared__ float sm[32];
    int tid = threadIdx.x;
    sm[tid] = x[tid];
    __syncthreads();
    float m = sm[tid];
    for (int off = 16; off > 0; off >>= 1) {
        m = fmaxf(m, __shfl_down_sync(0xffffffffu, m, off));
    }
    if (tid == 0) out[0] = __frcp_rn(m);
}
void host_bad(float* d_out, size_t n, cudaStream_t s) {
    float* h_page = (float*)malloc(n * sizeof(float));
    cudaMemcpyAsync(d_out, h_page, n * sizeof(float), cudaMemcpyHostToDevice, s);
    free(h_page);
}

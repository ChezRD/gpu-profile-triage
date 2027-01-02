#include <cuda_runtime.h>
#include <math.h>
__global__ void k_good_rcp_and_max(const float* x, float* out, int nw) {
    __shared__ float sm[32];
    int tid = threadIdx.x;
    sm[tid] = x[tid];
    __syncthreads();
    float m = (tid < nw) ? sm[tid] : -INFINITY;
    for (int off = 16; off > 0; off >>= 1) {
        m = fmaxf(m, __shfl_down_sync(0xffffffffu, m, off));
    }
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(m));
    if (tid == 0) out[0] = r;
}
void host_good(float* d_out, size_t n, cudaStream_t s) {
    float* h_pin = nullptr;
    cudaMallocHost(&h_pin, n * sizeof(float));
    cudaMemcpyAsync(d_out, h_pin, n * sizeof(float), cudaMemcpyHostToDevice, s);
    cudaFreeHost(h_pin);
}

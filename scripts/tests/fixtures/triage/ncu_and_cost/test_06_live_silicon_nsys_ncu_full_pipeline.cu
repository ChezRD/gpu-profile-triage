#include <cuda_runtime.h>
__global__ void k_vec_int(int32_t* a, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) a[i] = a[i] * 3 + 7;
}
int main() {
    const int N = 1 << 16;
    int32_t *d_a = nullptr;
    int32_t h_out = 0;
    cudaMalloc(&d_a, N * sizeof(int32_t));
    cudaStream_t st; cudaStreamCreate(&st);
    cudaGraph_t g; cudaGraphExec_t ge;
    cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal);
    for (int r = 0; r < 4; ++r) k_vec_int<<<256, 256, 0, st>>>(d_a, N);
    cudaStreamEndCapture(st, &g);
    cudaGraphInstantiate(&ge, g, 0);
    for (int i = 0; i < 4; ++i) cudaGraphLaunch(ge, st);
    cudaMemcpyAsync(&h_out, d_a, sizeof(int32_t), cudaMemcpyDeviceToHost, st);
    cudaStreamSynchronize(st);
    cudaGraphExecDestroy(ge); cudaGraphDestroy(g); cudaStreamDestroy(st); cudaFree(d_a);
    return h_out & 0;
}

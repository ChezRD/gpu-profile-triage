#include <cuda_runtime.h>
__global__ void k_mut(const int* in, int* out, int K) {
    __shared__ int sm[2][128];
    int tid = threadIdx.x;
    int cur = 0;
    sm[0][tid] = in[tid];
    __syncthreads();
    int acc = 0;
    for (int kt = 0; kt < K; ++kt) {
        int nxt = cur ^ 1;
        if (kt + 1 < K) sm[nxt][tid] = in[(kt + 1) * 128 + tid];
        acc += sm[cur][(tid + 1) & 127];
        __syncthreads();
        cur = nxt;
    }
    out[tid] = acc;
}

#include <cuda_runtime.h>
#include <cstdint>
__global__ void k_bad_lds8(const int8_t* in, int32_t* out) {
    __shared__ int8_t sm[32][128];
    int tid = threadIdx.x;
    for (int c = 0; c < 4; ++c) sm[tid][c * 32 + tid] = in[tid * 4 + c];
    __syncthreads();
    int32_t acc = 0;
    for (int c = 0; c < 128; ++c) acc += static_cast<int32_t>(sm[tid][c]);
    out[tid] = acc;
}
int main() { return 0; }

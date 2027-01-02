#include <cuda_runtime.h>
#include <stdint.h>
__global__ void k_arith_div_and_i64(const uint32_t* __restrict__ a, uint64_t* __restrict__ out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint32_t v = a[i];
    uint64_t acc = 0;
    #pragma unroll
    for (int k = 0; k < 6; ++k) {
        uint32_t q = (v + k) / 3u + (v + k) / 7u;
        acc += (uint64_t)q * (uint64_t)(v + k + 1u);
    }
    out[i] = acc;
}
int main() { return 0; }

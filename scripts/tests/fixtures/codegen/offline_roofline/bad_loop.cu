#include <stdint.h>

extern "C" __global__ void k_bad_loop(const uint8_t* __restrict__ x, float* __restrict__ y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float acc = 0.0f;
    for (int k = 0; k < n; ++k) {
        uint8_t b = x[i + k * 256];
        acc += static_cast<float>(static_cast<int>(b));
    }
    y[i] = acc;
}

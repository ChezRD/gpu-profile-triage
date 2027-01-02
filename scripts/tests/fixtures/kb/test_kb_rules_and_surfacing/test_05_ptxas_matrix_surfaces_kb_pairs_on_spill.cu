#include <stdint.h>
__global__ void __launch_bounds__(1024, 1) k_spill(const float* in, float* out, int n) {
    float arr[68];
    int t = threadIdx.x;
    for (int i = 0; i < 68; ++i) arr[i] = in[(t + i * 1024) & (n - 1)];
    float s = 0.0f;
    for (int i = 0; i < 68; ++i) s += arr[(i * 7 + t) % 68];
    out[t] = s;
}

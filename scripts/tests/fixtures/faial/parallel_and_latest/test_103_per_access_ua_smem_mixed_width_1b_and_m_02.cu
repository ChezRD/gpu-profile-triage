#include <cstdint>
#include <cuda_runtime.h>
__global__ void k_mixed(const uint4* wide, const float* narrow, float* out) {
    int t = threadIdx.x;
    uint4 w = wide[t];
    out[t] = narrow[t * 32] + static_cast<float>(w.x);
}

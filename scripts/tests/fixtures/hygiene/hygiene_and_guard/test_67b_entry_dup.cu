#include "part_a.cuh"
#include "part_b.hpp"

__global__ void k_use_both(const float* in, float* out) {
    int i = threadIdx.x;
    out[i] = helper_copy_a(in[i], 1.0f) + helper_copy_b(in[i], 2.0f);
}

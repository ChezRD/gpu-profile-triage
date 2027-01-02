
#include <cstdint>
__global__ void k_bad_all_splitk(
    const int8_t* x, const float* scale_b, const float* res_in,
    float* d_part, int k_dim, int n_splits
) {
    const int split_idx = static_cast<int>(blockIdx.z);
    const int k_per = (k_dim + n_splits - 1) / n_splits;
    const int tid = static_cast<int>(threadIdx.x);
    float acc = static_cast<float>(x[tid]) * scale_b[tid] + res_in[tid] + static_cast<float>(k_per);
    atomicAdd(&d_part[tid], acc);
}

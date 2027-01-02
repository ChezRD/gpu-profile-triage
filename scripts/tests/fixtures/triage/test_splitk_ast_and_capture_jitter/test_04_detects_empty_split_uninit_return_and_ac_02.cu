
#include <cstdint>
__global__ void k_good_splitk(const int8_t* x, float* d_part, int m_dim, int n_dim, int k_dim, int n_splits) {
    const int split_idx = static_cast<int>(blockIdx.z);
    const int n_chunks = k_dim >> 6;
    const int base = n_chunks / n_splits;
    const int rem = n_chunks % n_splits;
    const int step_start = split_idx * base + min(split_idx, rem);
    const int step_end = step_start + base + ((split_idx < rem) ? 1 : 0);
    if (step_start >= step_end) {
        return;
    }
    d_part[split_idx * m_dim * n_dim + threadIdx.x] = static_cast<float>(x[threadIdx.x]);
}

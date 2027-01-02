
#include <cstdint>
__global__ void k_bad_splitk(const int8_t* x, float* d_part, int m_dim, int n_dim, int k_dim, int n_splits) {
    const int split_idx = static_cast<int>(blockIdx.z);
    const int n_chunks = k_dim >> 6;
    const int ch_per_split = (n_chunks + n_splits - 1) / n_splits;
    const int step_start = split_idx * ch_per_split;
    const int step_end = (step_start + ch_per_split < n_chunks) ? (step_start + ch_per_split) : n_chunks;
    if (step_start >= step_end) {
        return;
    }
    d_part[split_idx * m_dim * n_dim + threadIdx.x] = static_cast<float>(x[threadIdx.x]);
}

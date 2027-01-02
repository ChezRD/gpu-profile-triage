
#include <cstdint>
template <int kBlockElems>
__device__ __forceinline__ uint64_t split_bounds_helper(int k_dim, int split_idx, int n_splits) {
    const int n_chunks = k_dim >> 6;
    const int ch_per = (n_chunks + n_splits - 1) / n_splits;
    const int st_begin = split_idx * ch_per;
    const int st_end = (st_begin + ch_per < n_chunks) ? (st_begin + ch_per) : n_chunks;
    return (static_cast<uint64_t>(static_cast<uint32_t>(st_begin)) << 32u) | static_cast<uint64_t>(static_cast<uint32_t>(st_end));
}

template <bool kSplitK>
__global__ void k_helper_splitk(
    const int8_t* x, const int32_t* x_sum, float* d_c,
    int k_dim, int n_splits, bool apply_x_sum
) {
    const int split_idx = kSplitK ? static_cast<int>(blockIdx.z) : 0;
    const uint64_t sb = split_bounds_helper<256>(k_dim, split_idx, n_splits);
    const int st_begin = static_cast<int>(sb >> 32u);
    const int st_end = static_cast<int>(sb & 0xFFFFFFFFu);
    if (st_begin >= st_end) {
        return;
    }
    const int32_t xm = (apply_x_sum && x_sum) ? x_sum[threadIdx.x] : 0;
    d_c[threadIdx.x] = static_cast<float>(x[threadIdx.x]) - static_cast<float>(xm);
}


#include <cstdint>
__global__ void k_attn_splitkv(float* part_o, float* part_m, float* part_l, int seq_len, int n_splits) {
    const int split_idx = static_cast<int>(blockIdx.z);
    const int tok_per = (seq_len + n_splits - 1) / n_splits;
    const int st_begin = split_idx * tok_per;
    const int st_end = min(seq_len, st_begin + tok_per);
    if (st_begin >= st_end) {
        if (threadIdx.x == 0) {
            part_m[split_idx] = -1e30f;
            part_l[split_idx] = 0.0f;
        }
        return;
    }
    part_o[split_idx * 32 + threadIdx.x] = 1.0f;
}

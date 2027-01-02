#include <stdint.h>
__global__ void k_partial_div_minus1(
    const uint32_t* __restrict__ w_blocks,
    uint32_t* __restrict__ out,
    int n_dim
) {
    constexpr int kBn = 64;
    __shared__ uint32_t s_w[kBn][10];
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int n_cta = static_cast<int>(blockIdx.x) * kBn;
    const int w_lr = (lane < 9) ? 0 : ((lane < 18) ? 1 : ((lane < 27) ? 2 : -1));
    const int w_lc = (w_lr >= 0) ? (lane - w_lr * 9) : 0;
    for (int r_base = wid * 3; r_base < kBn; r_base += 24) {
        const int lr = r_base + w_lr;
        if (w_lr >= 0 && lr < kBn) {
            const int gn = n_cta + lr;
            s_w[lr][w_lc] = (gn < n_dim) ? w_blocks[gn * 9 + w_lc] : 0u;
        }
    }
    __syncthreads();
    if (tid < kBn) {
        out[n_cta + tid] = s_w[0][tid & 7];
    }
}

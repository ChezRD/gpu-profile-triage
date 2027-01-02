#include <stdint.h>
__global__ void k_q3k_ua_fast(
    const uint32_t* __restrict__ w_blocks,
    const uint4* __restrict__ x_u4,
    uint32_t* __restrict__ out,
    int m_dim,
    int n_dim,
    int k_dim
) {
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int n_base = static_cast<int>(blockIdx.x) * 64;
    const int row_words = (k_dim / 256) * 28;
    const int k_u4 = k_dim >> 4;
    uint32_t acc = 0u;
    for (int r = wid; r < 64; r += 8) {
        const int gn = n_base + r;
        const bool ok = (gn < n_dim);
        const uint32_t* bp = w_blocks + static_cast<size_t>(ok ? gn : (n_dim - 1)) * static_cast<size_t>(row_words);
        acc ^= bp[24] ^ bp[25] ^ bp[26] ^ bp[27];
    }
    const int rr = tid >> 2;
    const int cc = tid & 3;
    const int safe_r = (rr < m_dim) ? rr : (m_dim - 1);
    const int safe_c = (cc < k_u4) ? cc : (k_u4 - 1);
    const uint4 xv = x_u4[static_cast<size_t>(safe_r) * static_cast<size_t>(k_u4) + safe_c];
    out[tid] = acc ^ xv.x;
}

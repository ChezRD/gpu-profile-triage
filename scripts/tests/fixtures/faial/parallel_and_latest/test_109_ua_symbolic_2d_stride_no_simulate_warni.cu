#include <cuda_runtime.h>
#include <stdint.h>
__global__ void k_ua_sym_2d(const uint32_t* __restrict__ in, uint32_t* __restrict__ out, int N) {
    int tid = threadIdx.x;
    int lane = tid & 3;
    int row_blk = (tid >> 2) >> 2;
    int col_blk = (tid >> 2) & 3;
    int idx = lane + 4 * row_blk * (N >> 4) + 4 * col_blk;
    int clamped = min(tid >> 2, N - 1);
    out[tid] = in[idx] + (uint32_t)clamped;
}

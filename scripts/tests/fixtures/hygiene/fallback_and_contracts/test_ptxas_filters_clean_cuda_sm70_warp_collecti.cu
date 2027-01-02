#include <stdint.h>
__global__ void k_loop_collectives(const int* x, int* out, int n, int start, int end) {
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, acc = 0;
    for (int wi = start + wid; wi < end; wi += 8) {
        int v = (wi * 32 + lane < n) ? x[wi * 32 + lane] : 0;
        unsigned m1 = __ballot_sync(0xFFFFFFFFu, v > 0);
        int a1 = __all_sync(0xFFFFFFFFu, v >= 0);
        int a2 = __any_sync(0xFFFFFFFFu, v > 1);
        int s1 = __shfl_xor_sync(0xFFFFFFFFu, v, 16);
        int s2 = __shfl_down_sync(0xFFFFFFFFu, v, 1);
        int s3 = __shfl_up_sync(0xFFFFFFFFu, v, 1);
        int s4 = __shfl_sync(0xFFFFFFFFu, v, 0);
        unsigned ma = __match_any_sync(0xFFFFFFFFu, v);
        int pred = 0;
        unsigned mal = __match_all_sync(0xFFFFFFFFu, v, &pred);
        int r1 = __reduce_add_sync(0xFFFFFFFFu, v);
        __syncwarp(0xFFFFFFFFu);
        acc += (int)__popc(m1 ^ ma ^ mal) + a1 + a2 + s1 + s2 + s3 + s4 + r1 + pred;
    }
    if (lane == 0) out[wid] = acc;
}

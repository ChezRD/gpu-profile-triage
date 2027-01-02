#include <stdint.h>
struct MyPol { static constexpr int kStride = 1; static constexpr int kPad = 0; };
__global__ void k_shfl_tpl(const int32_t* __restrict__ inp, int32_t* __restrict__ out) {
    __shared__ int32_t sm[128];
    int tid = threadIdx.x;
    int v = inp[tid];
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    sm[tid * MyPol::kStride + MyPol::kPad] = v;
    __syncthreads();
    out[tid] = sm[tid * MyPol::kStride];
}

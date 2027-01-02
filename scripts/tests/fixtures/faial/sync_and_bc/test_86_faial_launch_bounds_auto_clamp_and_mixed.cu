#include <cuda_runtime.h>
namespace ns_lb {
__global__ __launch_bounds__(32) void k_warp32_ok(const int* in, int* out) {
    int lane = threadIdx.x & 31;
    out[lane] = in[lane];
}
}
__global__ __launch_bounds__(128) void k_cta128_ok(const int* in, int* out) {
    __shared__ int sm[128];
    int tid = threadIdx.x;
    sm[tid] = in[tid];
    __syncthreads();
    out[tid] = sm[tid];
}

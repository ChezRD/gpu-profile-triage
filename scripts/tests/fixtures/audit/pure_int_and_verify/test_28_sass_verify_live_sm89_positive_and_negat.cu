#include <cuda_runtime.h>
#include <stdint.h>
__global__ void k_exp2_good(const float* __restrict__ x, float* __restrict__ out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float xc = fmaxf(x[i], -126.0f);
        float xr = __fadd_rd(xc, 12582912.0f);
        float k = xr - 12582912.0f;
        float f = xc - k;
        float p = fmaf(f, fmaf(f, 0.0558f, 0.2402f), 0.6931f) * f + 1.0f;
        uint32_t bits = __float_as_uint(p) + (__float_as_uint(xr) << 23);
        out[i] = __uint_as_float(bits);
    }
}
__global__ void k_exp2_bad_f2i(const float* __restrict__ x, float* __restrict__ out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float xc = fmaxf(x[i], -126.0f);
        int ki = __float2int_rz(floorf(xc));
        float f = xc - (float)ki;
        float p = fmaf(f, 0.6931f, 1.0f);
        out[i] = __uint_as_float(__float_as_uint(p) + ((uint32_t)ki << 23));
    }
}
__global__ void k_copy_vec128(const int4* __restrict__ src, int4* __restrict__ dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = src[i];
}
__global__ void k_copy_u16_degraded(const uint16_t* __restrict__ src, uint16_t* __restrict__ dst, int off, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) dst[(i * 8) + off + j] = src[(i * 8) + off + j];
    }
}
__global__ void k_match_atomic(const int* __restrict__ keys, int* __restrict__ hist, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        int k = keys[i];
        unsigned active = __activemask();
        unsigned peers = __match_any_sync(active, k);
        int leader = __ffs(peers) - 1;
        if ((threadIdx.x & 31) == leader) atomicAdd(&hist[k], __popc(peers));
    }
}
__global__ void k_plain_atomic(const int* __restrict__ keys, int* __restrict__ hist, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) atomicAdd(&hist[keys[i]], 1);
}
__global__ void k_dp4a_pure(const int* __restrict__ a, const int* __restrict__ b, int* __restrict__ c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = __dp4a(a[i], b[i], 0);
}
int main() { return 0; }

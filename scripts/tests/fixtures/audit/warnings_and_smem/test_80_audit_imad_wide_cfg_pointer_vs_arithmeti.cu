#include <cuda_runtime.h>
#include <stdint.h>
__global__ void k_ptr_only_2d_strided(const float2* __restrict__ a, const float2* __restrict__ b, float2* __restrict__ out, int M, int N, int stride) {
    int r = blockIdx.y * blockDim.y + threadIdx.y;
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= M || c >= N) return;
    float2 acc = make_float2(0.f, 0.f);
    for (int k = 0; k < 4; ++k) {
        int64_t off = (int64_t)(r + k) * (int64_t)stride + c;
        float2 va = a[off];
        float2 vb = b[off];
        acc.x += va.x + vb.x;
        acc.y += va.y + vb.y;
    }
    out[(int64_t)r * (int64_t)stride + c] = acc;
}
int main() { return 0; }

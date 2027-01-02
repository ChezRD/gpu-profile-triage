#include <cuda_runtime.h>
#include <stdint.h>
__global__ void k_heavy_imad_hi(const int32_t* a, const int32_t* b, const int32_t* c, int32_t* out, int32_t f0, int32_t f1, int32_t f2, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        int32_t s = __mulhi(a[i], f0) + __mulhi(b[i], f1) + __mulhi(c[i], f2);
        out[i] = s;
    }
}
__global__ void k_heavy_i64_q31(const int32_t* a, const int32_t* b, const int32_t* c, int32_t* out, int32_t f0, int32_t f1, int32_t f2, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = (int32_t)(((int64_t)a[i] * f0 + (int64_t)b[i] * f1 + (int64_t)c[i] * f2) >> 31);
    }
}
__global__ void k_native_ffma(const int32_t* a, const int32_t* b, const int32_t* c, int32_t* out, float f0, float f1, float f2, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float s = fmaf((float)a[i], f0, fmaf((float)b[i], f1, (float)c[i] * f2));
        out[i] = __float2int_rn(s);
    }
}
int main() { return 0; }

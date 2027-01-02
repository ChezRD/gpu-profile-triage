#include <cstdint>
__global__ void k_const_smug(const float* in, uint32_t* out) {
  const uint32_t bits = __float_as_uint(in[threadIdx.x]);
  out[threadIdx.x] = bits;
}
__global__ void k_ccast_smug(const float* in, uint32_t* out) {
  out[threadIdx.x] = (uint32_t)__float_as_uint(in[threadIdx.x]);
}
template <int N>
__global__ void k_unres_smem(float* out) {
  __shared__ float sm[N];
  sm[threadIdx.x] = 1.0f;
  out[threadIdx.x] = sm[threadIdx.x];
}
void fn_ok(int n, void* st) {
  float* d_buf = nullptr;
  // FP32_BOUNDARY(reason=host_boundary, proof=Verified reference output 4B/elem 16384 elems)
  cudaMallocAsync(&d_buf, n * sizeof(float), st);
}
void fn_leak(int n, void* st) {
  float* d_buf = nullptr;
  cudaMallocAsync(&d_buf, n * sizeof(float), st);
}

#include <cuda_fp16.h>
#include <cstdint>
#define N_SMALL 16 // trailing comment
#define N_CONT (16 + \
 16)
static constexpr int N_CCAST = (int)16;
static constexpr int BIG_SEP = 1'000;
__global__ void __maxnreg__(64) k_ok(
    // FP32_BOUNDARY(reason=host_boundary, proof=Verified final host output 4B/elem 16384 elems)
    float* d_out) {
  // OZAKI_FP32_BOUNDARY(reason=ozaki_accum, proof=Verified 2-limb Ozaki FP32 accum 512 elems)
  __shared__ float sm[512];
  __shared__ float s_small1[N_SMALL];
  __shared__ float s_small2[N_CONT];
  __shared__ float s_small3[N_CCAST];
  d_out[threadIdx.x] = sm[0] + s_small1[0] + s_small2[0] + s_small3[0] + BIG_SEP;
}
__global__ void k_illegal(half* d_out, int32_t* out, const float* x) {
  __shared__ half sm[512];
  int i = threadIdx.x;
  *(out + i) = __float_as_int(x[i]);
  ((int32_t*)out)[i] = __float_as_int(x[i]);
  out[i] = __float_as_uint(x[i]) ^ (0);
  int32_t tmp = __float_as_int(x[i]);
  out[i + 1] = tmp ^ 0;
  d_out[i] = sm[i];
}

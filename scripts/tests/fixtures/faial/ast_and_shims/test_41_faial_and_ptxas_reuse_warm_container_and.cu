#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_pipeline.h>
#include <stdint.h>

__global__ void k_intrinsics_xor(const uint4* g_in, int32_t* g_out, __nv_fp8_e4m3* g_fp8) {
    __shared__ uint4 sm[128];
    int tid = threadIdx.x;
    int row = tid >> 3;
    int col = (tid & 7) ^ (row & 7);
    int swz = (row << 3) + col;
    __pipeline_memcpy_async(&sm[swz], &g_in[tid], 16u);
    __pipeline_commit();
    __pipeline_wait_prior(0);
    __syncthreads();
    uint4 v = __ldcs(&sm[swz]);
    int acc = __dp4a((int)v.x, (int)v.y, 0);
    unsigned int sh = __funnelshift_r(v.z, v.w, 4u);
    int mx = __reduce_max_sync(0xFFFFFFFFu, acc + (int)__brev(sh));
    unsigned int m = __match_any_sync(0xFFFFFFFFu, mx);
    float f = __exp2f(__log2f((float)(mx + (int)m + 1)));
    g_fp8[tid].__x = __nv_cvt_float_to_fp8(f, __NV_SATFINITE, __NV_E4M3);
    __stcs(&g_out[tid], mx);
}

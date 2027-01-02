#include <cuda_fp16.h>
__global__ void k_dead_unused(int32_t* x) { x[0] = 1; }
__global__ void k_gemm_fp16out(const int8_t* a, __half* d_ffn_out, float* d_residual, float* d_norm_out, float* d_logits, __half* d_kv_cache, float* d_tmp) {
    int i = threadIdx.x;
    d_ffn_out[i] = __float2half((float)a[i]);
    d_residual[i] = (float)a[i];
    d_norm_out[i] = (float)a[i];
    d_logits[i] = (float)a[i];
    d_kv_cache[i] = __float2half((float)a[i]);
    d_tmp[i] = (float)a[i];
}
void host_bad(__half* d_out, float* d_res, float* d_norm, float* d_log, __half* d_kv, float* d_tmp) {
    __half* d_scratch = nullptr;
    cudaMalloc(&d_scratch, 1024 * sizeof(__half));
    k_gemm_fp16out<<<1, 32>>>(nullptr, d_out, d_res, d_norm, d_log, d_kv, d_tmp);
}

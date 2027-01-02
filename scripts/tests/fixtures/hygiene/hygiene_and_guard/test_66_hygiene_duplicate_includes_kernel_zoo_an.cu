#include "common_defs.cuh"
#include "attn_decode.cuh"
#include "common_defs.cuh"
#define DF_ATTN_SPLIT 8
__global__ void k_attn_decode_k5v5_dp4a_m1(const int* q, const uint8_t* k, float* out, int pos) { out[threadIdx.x] = (float)q[0] + k[0] + pos; }
__global__ void k_mtp_attn_decode_k5v5(const int* q, const uint8_t* k, float* out, int pos) { out[threadIdx.x] = (float)q[1] + k[1] + pos; }
__global__ void k_attn_decode_splitkv_reduce(const float* part_ml, float* out, int splits) { out[threadIdx.x] = part_ml[0] + splits; }
__global__ void k_mtp_attn_splitkv_reduce(const float* part_ml, float* out, int splits) { out[threadIdx.x] = part_ml[1] + splits; }
void launch_bad(const int* q, const uint8_t* k, float* out, int pos) {
    k_attn_decode_k5v5_dp4a_m1<<<768 / 96, 128>>>(q, k, out, pos);
}

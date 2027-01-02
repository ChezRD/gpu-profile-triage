#ifdef USE_ALT
#include "common_defs.cuh"
#else
#include "common_defs.cuh"
#endif
__global__ void k_attn_decode_k5v5_splitkv(const int* q, const uint8_t* k, float* part_ml, int pos) { part_ml[threadIdx.x] = (float)q[0] + k[0] + pos; }
__global__ void k_attn_decode_splitkv_reduce(const float* part_ml, float* out, int splits) { out[threadIdx.x] = part_ml[0] + splits; }
void launch_ok(const int* q, const uint8_t* k, float* part_ml, float* out, int n, int sm_count, const int* d_pos_ptr) {
    int n_splits = makespan_splits(sm_count, *d_pos_ptr);
    k_attn_decode_k5v5_splitkv<<<dim3(n_splits, 4), 256>>>(q, k, part_ml, *d_pos_ptr);
    k_attn_decode_splitkv_reduce<<<(n + 255) / 256, 256>>>(part_ml, out, n_splits);
}

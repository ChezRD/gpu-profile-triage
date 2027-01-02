__global__ void k_bad_smem(const int8_t* x, int32_t* out) {
    alignas(16) __shared__ float sm_L[96][kLStride];
    alignas(16) __shared__ float sm_ds[16][128 + Policy::kSmemDsPad];
    __shared__ float sm_g[32][32];
    __shared__ float sm_q[16][128], sm_k[16][128];
    __shared__ float sm_h[1024];
    __shared__ alignas(16) half sm_rot[kSiluMul ? 17408 : 1];
    out[0] = (int32_t)(sm_L[0][0] + sm_ds[0][0] + sm_g[0][0] + sm_q[0][0] + sm_k[0][0] + sm_h[0]) + (int32_t)sm_rot[0] + x[0];
}
void run_bad(const int8_t* x, int32_t* o) { k_bad_smem<<<1, 32>>>(x, o); }

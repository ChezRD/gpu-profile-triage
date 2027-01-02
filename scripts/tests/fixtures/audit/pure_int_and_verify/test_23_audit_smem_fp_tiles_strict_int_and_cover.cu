__global__ void k_clean(const int8_t* x, int32_t* out) {
    __shared__ uint32_t sm_tile[16][32];
    __shared__ float sm_red[8];
    __shared__ float sm_red_grp[kGrp * 8];
    __shared__ float sm_q_sc[32];
    __shared__ float sm_beta[96];
    out[threadIdx.x] = (int32_t)sm_tile[0][0] + (int32_t)sm_red[0] + (int32_t)sm_red_grp[0] + (int32_t)sm_q_sc[0] + (int32_t)sm_beta[0] + x[0];
}
void run_clean(const int8_t* x, int32_t* o) { k_clean<<<1, 32>>>(x, o); }

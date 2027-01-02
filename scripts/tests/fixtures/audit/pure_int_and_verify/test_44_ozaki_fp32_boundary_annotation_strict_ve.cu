__global__ void k_ozaki_good(const int* in, int* out) {
    // OZAKI_FP32_BOUNDARY(reason=tri_solve, proof=WY (I+L)^-1 cond=73.9 breaks BF16 at 9.6e-3 vs FP32 2.6e-7, 32KB <= 48KB 2CTA/SM)
    __shared__ float sm_L[64][64];
    __shared__ float sm_ds[16][132]; // OZAKI_FP32_BOUNDARY(reason=ozaki_accum, proof=dynamic ue8m7 span >= 2^12 requires FP32 accum 8448B, 2CTA/SM)
    int t = threadIdx.x;
    sm_L[0][t & 63] = (float)in[t];
    sm_ds[0][t & 127] = sm_L[0][t & 63];
    __syncthreads();
    out[t] = (int)sm_ds[0][t & 127];
}

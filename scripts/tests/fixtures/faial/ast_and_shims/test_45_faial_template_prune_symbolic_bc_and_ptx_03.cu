__global__ void k_zero_bc(int* out) {
    __shared__ int sm[32];
    int t = threadIdx.x;
    sm[t] = t;
    __syncthreads();
    out[t] = sm[t];
}
__global__ void k_sym_bc(int* out, int n) {
    __shared__ int sm[128];
    int t = threadIdx.x;
    int acc = 0;
    for (int i = 0; i < n; ++i) {
        acc += sm[t * 2];
    }
    out[t] = acc;
}

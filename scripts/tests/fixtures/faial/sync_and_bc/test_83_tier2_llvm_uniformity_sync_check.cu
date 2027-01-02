__global__ void k_ok(int* out, int n) {
    __shared__ int sm[32];
    int tid = threadIdx.x;
    if (n > 0) {
        sm[tid] = tid;
        __syncthreads();
        out[tid] = sm[tid ^ 1];
    }
}
__global__ void k_div_branch(int* out, int n) {
    __shared__ int sm[32];
    int tid = threadIdx.x;
    if (tid < n) {
        sm[tid] = tid;
        __syncthreads();
        out[tid] = sm[tid ^ 1];
    }
}
__global__ void k_early_ret(int* out, int n) {
    __shared__ int sm[32];
    int tid = threadIdx.x;
    if (tid >= n) return;
    sm[tid] = tid;
    __syncthreads();
    out[tid] = sm[tid ^ 1];
}
__global__ void k_warp_uniform_shfl_ok(int* out) {
    int tid = threadIdx.x;
    int v = tid;
    if ((tid >> 5) == 0) {
        v = __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    }
    out[tid] = v;
}
__global__ void k_shfl_nonuniform_warn(int* out, int n) {
    int tid = threadIdx.x;
    int v = tid;
    if (tid < n) {
        v = __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    }
    out[tid] = v;
}
__global__ void k_uniform_loop_with_div_if_ok(int* out, int n, int m) {
    __shared__ int sm[32];
    int tid = threadIdx.x;
    for (int i = 0; i < n; ++i) {
        if (tid < m) sm[tid] = i;
        __syncthreads();
        switch (tid & 1) {
            case 0: sm[tid] += 1; break;
            case 1: sm[tid] += 2; break;
            default: __builtin_unreachable();
        }
        __syncthreads();
        if (tid < m) out[tid] += sm[tid ^ 1];
    }
}

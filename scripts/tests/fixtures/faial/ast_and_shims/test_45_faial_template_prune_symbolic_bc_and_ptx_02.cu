template <bool kGuInterleaved>
__global__ void k_uninst_header_helper(int* out, int n) {
    int i = threadIdx.x;
    if (i < n) {
        int idx = kGuInterleaved ? (i * 2) : i;
        out[idx] = i;
    }
}
template <int N>
__device__ __forceinline__ int d_add_n(int x) { return x + N; }

template <int N>
__global__ void k_inst_kernel(int* out) {
    __shared__ int sm[N];
    int t = threadIdx.x;
    sm[t] = d_add_n<N>(t);
    __syncthreads();
    out[t] = sm[t];
}
template __global__ void k_inst_kernel<32>(int*);

__global__ void k_plain_zero_bc(int* out) {
    __shared__ int sm[32];
    int t = threadIdx.x;
    sm[t] = t;
    __syncthreads();
    out[t] = sm[t];
}

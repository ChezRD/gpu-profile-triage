__global__ void k_other_noise(int* a) { a[threadIdx.x] = 1; }
template <int N>
__global__ void k_tlam(int* out) {
    __shared__ int sm[N];
    auto val = [&](int i) -> int { return i + 1; };
    sm[threadIdx.x] = val(threadIdx.x);
    __syncthreads();
    out[threadIdx.x] = sm[threadIdx.x];
}
template __global__ void k_tlam<32>(int*);

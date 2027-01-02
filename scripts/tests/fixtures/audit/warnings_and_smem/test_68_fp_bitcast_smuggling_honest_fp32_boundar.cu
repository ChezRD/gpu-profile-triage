__global__ void k_smuggle(const int32_t* x_f32bits, int32_t* out_bits) {
    __shared__ int32_t sm_red[512];
    int tid = threadIdx.x;
    float v = __int_as_float(x_f32bits[tid]) * 2.0f;
    sm_red[tid] = __float_as_int(v);
    __syncthreads();
    out_bits[tid] = __float_as_int(__int_as_float(sm_red[tid]) + 1.0f);
}
void launch_smug(const int32_t* x, int32_t* o) { k_smuggle<<<1, 256>>>(x, o); }

__global__ void k_gemv_dense(
    const int8_t* __restrict__ g_w,
    const float* __restrict__ g_bias,
    float* __restrict__ g_out_a,
    float* __restrict__ g_out_b,
    int C) {
    const int wid = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row = static_cast<int>(blockIdx.x) * 8 + wid;
    if (row >= 320) return;
    g_out_a[row] = g_bias[row] + static_cast<float>(g_w[row * C + lane]);
}

__global__ void k_gemv_sliced(
    const int8_t* __restrict__ g_s0, const int8_t* __restrict__ g_s1,
    const float* __restrict__ g_bias, float* __restrict__ g_out_a, float* __restrict__ g_out_b, int C) {
    const int wid = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row = static_cast<int>(blockIdx.x) * 8 + wid;
    if (row >= 320) return;
    g_out_b[row] = static_cast<float>(g_s0[row * C + lane] + g_s1[row * C + lane]);
}

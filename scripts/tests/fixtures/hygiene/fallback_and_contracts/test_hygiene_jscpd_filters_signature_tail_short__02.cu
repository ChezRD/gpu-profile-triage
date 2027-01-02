__global__ void k_body_dup_a(
    const int8_t* __restrict__ g_w,
    const float* __restrict__ g_bias,
    float* __restrict__ g_out_a,
    int C) {
    const int wid = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row = static_cast<int>(blockIdx.x) * 8 + wid;
    if (row >= 320) return;
    float acc = g_bias[row] * 0.5f;
    acc = __fmaf_rn(acc, 1.25f, static_cast<float>(lane));
    g_out_a[row] = acc + static_cast<float>(g_w[row * C + lane]);
}

__global__ void k_body_dup_b(
    const int8_t* __restrict__ g_x, const int8_t* __restrict__ g_y,
    const float* __restrict__ g_bias, float* __restrict__ g_out_a, int C) {
    const int wid = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row = static_cast<int>(blockIdx.x) * 8 + wid;
    if (row >= 320) return;
    float acc = g_bias[row] * 0.5f;
    acc = __fmaf_rn(acc, 1.25f, static_cast<float>(lane));
    g_out_a[row] = acc + static_cast<float>(g_x[row * C + lane] + g_y[row]);
}

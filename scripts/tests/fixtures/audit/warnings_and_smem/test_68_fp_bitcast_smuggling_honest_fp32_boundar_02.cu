__global__ void k_honest(
    const int8_t* x,
    // FP32_BOUNDARY(reason=residual_fp32, proof=FP32 4B equals int32 Q16 4B with 0% BW loss and 8.4x faster FFMA)
    float* d_residual,
    float* d_part_ml,
    float* d_lse,
    float* d_loss,
    float* d_atomic_acc,
    uint32_t* exp_out,
    int32_t* q_out
) {
    int tid = threadIdx.x;
    float v = static_cast<float>(x[tid]) * 0.5f;
    uint32_t exp_b = (__float_as_uint(v) >> 23u) & 0xFFu;
    float rcp = __uint_as_float(0x7EF311C2u - __float_as_uint(fabsf(v) + 1e-6f));
    uint32_t q = __float_as_uint(fmaf(v * rcp, 127.0f, 12582912.0f)) - 0x4B400000u;
    float reg_s0[2] = {v, rcp};
    reg_s0[0] = k5v5_combine_helper(__float_as_int(reg_s0[0]), 1);
    exp_out[tid] = (__float_as_uint(v) >> 23u) & 0xFFu;
    q_out[tid] = static_cast<int32_t>(q + exp_b);
    d_residual[tid] = v;
    d_part_ml[tid] = v;
    d_lse[tid] = v;
    d_loss[0] = v;
    atomicAdd(&d_atomic_acc[0], v);
}
void launch_honest(const int8_t* x, float* r, float* p, float* l, float* ls, float* a, uint32_t* e, int32_t* q) {
    k_honest<<<1, 32>>>(x, r, p, l, ls, a, e, q);
}

__global__ void k_bad(
    // FP32_BOUNDARY(reason=residual_fp32, proof=16MB residual buffer trying to smuggle double on 1/64 FP64 GPU)
    double* d_resid,
    // FP32_BOUNDARY(reason=atomic_accum, proof=32B half atomic accumulator forbidden by Pure-INT)
    half* d_acc) {
  // OZAKI_FP32_BOUNDARY(reason=ozaki_accum, proof=32B smem double tile forbidden on sm_89)
  __shared__ double sm_acc[4];
  sm_acc[0] = d_resid[0]; d_acc[0] = (half)sm_acc[0];
}

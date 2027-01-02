__global__ void k_val(
    // FP32_BOUNDARY(reason=atomic_accum, proof=32B 4-horizon BCE validation accumulator outside hot train loop)
    double* d_val_sum4,
    // FP32_BOUNDARY(reason=host_boundary, proof=64B host FP64 validation parity output outside hot loop)
    double* d_ref_out) {
  d_val_sum4[0] = 1.0; d_ref_out[0] = 2.0;
}
void host_alloc() {
  double* d_val_sum4 = nullptr;
  // FP32_BOUNDARY(reason=atomic_accum, proof=32B 4-horizon BCE validation accumulator outside hot train loop)
  cudaMalloc(&d_val_sum4, 4 * sizeof(double));
}

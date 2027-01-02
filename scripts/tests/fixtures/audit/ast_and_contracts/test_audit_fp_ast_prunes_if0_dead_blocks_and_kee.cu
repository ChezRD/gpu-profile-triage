#if 0
__global__ void k_disabled(half* d_dead) {
  __shared__ half sm_dead[64];
  d_dead[0] = sm_dead[0];
}
#else
__global__ void k_live_else(int* d_ok) {
  __shared__ int sm_ok[64];
  d_ok[threadIdx.x] = sm_ok[threadIdx.x];
}
#endif

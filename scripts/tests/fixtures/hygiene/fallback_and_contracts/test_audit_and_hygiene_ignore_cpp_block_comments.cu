/*
 * Notes:
 * float* d_old_tmp;
 * cudaMalloc(&d_old_tmp, sizeof(float));
 * usleep(100);
 * #include <mma.h>
 */
__global__ void k_clean(int* out) { out[threadIdx.x] = threadIdx.x; }

#include <cuda/mma.h>
using namespace nvcuda;
__global__ void k_work(int* a) {
  auto g = cooperative_groups::this_grid();
  g.sync();
  wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> f;
  a[threadIdx.x] = (int)sizeof(f);
}
void host_launch(int* a) {
  k_work<<<{36, 1, 1}, 128>>>(a);
  k_work<<<dim3{768 / 96, 1, 1}, 128>>>(a);
}

// проверка UTF-8 комментария
__global__ __maxnreg__(128) __cluster_dims__(2, 1, 1) void k_attr(int* out) {
  __shared__ __align__(128) float s_ok[12];
  int p = 0;
  while (!p) {
    asm volatile("mbarrier.try_wait.parity.shared::cta.b64 %0, [%1], 0;" : "=r"(p) : "r"(0) : "memory");
  }
  out[0] = (int)s_ok[0];
}

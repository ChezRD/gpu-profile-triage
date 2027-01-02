__global__ void k_bad(volatile int* __restrict__ flag, uint64_t* mbar, int* out) {
    int v = __shfl_xor(threadIdx.x, 1);
    int w = __shfl_xor_sync(__activemask(), v, 2);
    asm("bar.sync 0;");
    asm volatile("bar.sync 1, 2048;" ::: "memory");
    // wait for barrier completion (comment 'for' must NOT silence SYNC-05!)
    int p = 0;
    asm volatile("mbarrier.try_wait.parity.shared::cta.b64 %0, [%1], 0;" : "=r"(p) : "r"(0) : "memory");
    while (*flag == 0) {}
    this_grid().sync();
    out[threadIdx.x] = w + p;
}

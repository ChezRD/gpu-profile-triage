__global__ void k_good(int* flag, int* out) {
    int v = __shfl_xor_sync(0xFFFFFFFFu, threadIdx.x, 1);
    asm volatile("barrier.sync 1, 64;" ::: "memory");
    asm volatile("bar.arrive 2, 64;" ::: "memory");
    asm volatile(
        "{\n"
        "  .reg .pred p;\n"
        "wait_loop:\n"
        "  mbarrier.try_wait.parity.shared::cta.b64 p, [%0], 0;\n"
        "  @!p bra wait_loop;\n"
        "}\n" :: "r"(0) : "memory");
    cuda::atomic_ref<int, cuda::thread_scope_device> af(*flag);
    while (af.load(cuda::memory_order_relaxed) == 0) {}
    this_grid().sync();
    out[threadIdx.x] = v;
}
void launch() { cudaLaunchCooperativeKernel((void*)k_good, 1, 64, nullptr, 0, 0); }

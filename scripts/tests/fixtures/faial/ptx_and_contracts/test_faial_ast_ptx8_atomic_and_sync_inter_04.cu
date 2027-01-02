#include <cuda_runtime.h>
#include <cuda/atomic>
#include <stdint.h>
__global__ void k_bar_u64(uint64_t* ctr, int* out) {
  __shared__ int sm[32];
  int tid = threadIdx.x;
  sm[tid] = tid;
  asm volatile("bar.cta.sync 0;" ::: "memory");
  cuda::atomic_ref<uint64_t, cuda::thread_scope_device> ref(ctr[0]);
  ref.fetch_sub(1ull, cuda::memory_order_relaxed);
  out[tid] = sm[(tid + 1) & 31];
}

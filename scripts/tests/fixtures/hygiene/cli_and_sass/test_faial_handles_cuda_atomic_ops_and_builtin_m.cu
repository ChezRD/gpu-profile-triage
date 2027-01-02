#include <cuda/atomic>
#include <stdint.h>
__global__ void k_atomic_ok(int* flag, float* out) {
  int tid = threadIdx.x;
  cuda::atomic_ref<int, cuda::thread_scope_device> ref(*flag);
  int v = ref.load(cuda::memory_order_relaxed);
  cuda::atomic_thread_fence(cuda::memory_order_acquire, cuda::thread_scope_device);
  int expected = 0;
  (void)ref.compare_exchange_strong(expected, 1, cuda::memory_order_acq_rel);
  float f = 0.0f;
  __builtin_memcpy(&f, &v, sizeof(float));
  out[tid] = f;
}

#pragma once
#include <stddef.h>
#include <stdint.h>

/* Explicit C++ SMEM/global memory accesses so faial-drf verifies async copy data-race freedom. */
__device__ __forceinline__ void __pipeline_memcpy_async(
    void *dst_shared,
    const void *src_global,
    size_t size_and_align,
    size_t zfill = 0
) {
  (void)zfill;
  if (size_and_align == 16u) {
    *reinterpret_cast<uint4 *>(dst_shared) = *reinterpret_cast<const uint4 *>(src_global);
  } else if (size_and_align == 8u) {
    *reinterpret_cast<uint2 *>(dst_shared) = *reinterpret_cast<const uint2 *>(src_global);
  } else {
    *reinterpret_cast<uint32_t *>(dst_shared) = *reinterpret_cast<const uint32_t *>(src_global);
  }
}

__device__ __forceinline__ void __pipeline_commit(void) {}
__device__ __forceinline__ void __pipeline_wait_prior(size_t n) { (void)n; }
__device__ __forceinline__ void __pipeline_arrive_on(uint64_t *bar) { (void)bar; }

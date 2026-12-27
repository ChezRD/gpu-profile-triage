#pragma once

#ifndef GPU_TRIAGE_FAIAL_DRF
#define GPU_TRIAGE_FAIAL_DRF 1
#endif

#include <stddef.h>
#include <stdint.h>
#include <cuda_pipeline_primitives.h>

/* 1. Cache-modifier load/store templates preserving real *ptr memory accesses for DRF.
 *    (Upstream cuda_fp16.h declares non-template __ldcs for __half/__half2/int4; C++ overload
 *    resolution picks those for exact matches and this template for every other type.) */
template <typename T>
__device__ __forceinline__ T __ldcs(const T *ptr) { return *ptr; }
template <typename T>
__device__ __forceinline__ T __ldcg(const T *ptr) { return *ptr; }
template <typename T>
__device__ __forceinline__ T __ldca(const T *ptr) { return *ptr; }
template <typename T>
__device__ __forceinline__ T __ldlu(const T *ptr) { return *ptr; }
template <typename T>
__device__ __forceinline__ T __ldcv(const T *ptr) { return *ptr; }

template <typename T>
__device__ __forceinline__ void __stcs(T *ptr, T val) { *ptr = val; }
template <typename T>
__device__ __forceinline__ void __stcg(T *ptr, T val) { *ptr = val; }
template <typename T>
__device__ __forceinline__ void __stwb(T *ptr, T val) { *ptr = val; }
template <typename T>
__device__ __forceinline__ void __stwt(T *ptr, T val) { *ptr = val; }

/* 2. Integer dot-product, bit manipulation, and SIMD video intrinsics. */
__device__ int __dp4a(int srcA, int srcB, int c);
__device__ int __dp4a(unsigned int srcA, int srcB, int c);
__device__ int __dp4a(int srcA, unsigned int srcB, int c);
__device__ unsigned int __dp4a(unsigned int srcA, unsigned int srcB, unsigned int c);
__device__ int __dp2a_lo(int srcA, int srcB, int c);
__device__ int __dp2a_lo(unsigned int srcA, int srcB, int c);
__device__ int __dp2a_lo(int srcA, unsigned int srcB, int c);
__device__ unsigned int __dp2a_lo(unsigned int srcA, unsigned int srcB, unsigned int c);
__device__ int __dp2a_hi(int srcA, int srcB, int c);
__device__ int __dp2a_hi(unsigned int srcA, int srcB, int c);
__device__ int __dp2a_hi(int srcA, unsigned int srcB, int c);
__device__ unsigned int __dp2a_hi(unsigned int srcA, unsigned int srcB, unsigned int c);

__device__ unsigned int __funnelshift_l(unsigned int lo, unsigned int hi, unsigned int shift);
__device__ unsigned int __funnelshift_lc(unsigned int lo, unsigned int hi, unsigned int shift);
__device__ unsigned int __funnelshift_r(unsigned int lo, unsigned int hi, unsigned int shift);
__device__ unsigned int __funnelshift_rc(unsigned int lo, unsigned int hi, unsigned int shift);

__device__ unsigned int __brev(unsigned int x);
__device__ unsigned long long int __brevll(unsigned long long int x);
__device__ int __mulhi(int a, int b);
__device__ long long int __mul64hi(long long int a, long long int b);
__device__ unsigned long long int __umul64hi(unsigned long long int a, unsigned long long int b);
__device__ int __sad(int a, int b, int c);
__device__ unsigned int __usad(unsigned int a, unsigned int b, unsigned int c);
__device__ int __hadd(int a, int b);
__device__ unsigned int __uhadd(unsigned int a, unsigned int b);
__device__ int __rhadd(int a, int b);
__device__ unsigned int __urhadd(unsigned int a, unsigned int b);
__device__ unsigned int __vabsdiff4(unsigned int a, unsigned int b);
__device__ unsigned int __vavgu4(unsigned int a, unsigned int b);
__device__ unsigned int __vcmpeq4(unsigned int a, unsigned int b);
__device__ unsigned int __vseteq4(unsigned int a, unsigned int b);

/* 3. Shared-memory address-space conversions & sleep. */
__device__ __forceinline__ size_t __cvta_generic_to_shared(const void *ptr) {
  (void)ptr;
  return 0;
}
__device__ __forceinline__ void *__cvta_shared_to_generic(size_t addr) {
  (void)addr;
  return nullptr;
}
__device__ void __nanosleep(unsigned int ns);

/* 4. Warp-level match and sm_80+ hardware reduction intrinsics. */
__device__ unsigned int __match_any_sync(unsigned int mask, unsigned int value);
__device__ unsigned int __match_any_sync(unsigned int mask, int value);
__device__ unsigned int __match_any_sync(unsigned int mask, unsigned long long value);
__device__ unsigned int __match_any_sync(unsigned int mask, long long value);
__device__ unsigned int __match_any_sync(unsigned int mask, float value);
__device__ unsigned int __match_all_sync(unsigned int mask, unsigned int value, int *pred);
__device__ unsigned int __match_all_sync(unsigned int mask, int value, int *pred);
__device__ unsigned int __match_all_sync(unsigned int mask, unsigned long long value, int *pred);

__device__ unsigned int __reduce_add_sync(unsigned int mask, unsigned int value);
__device__ int __reduce_add_sync(unsigned int mask, int value);
__device__ unsigned int __reduce_min_sync(unsigned int mask, unsigned int value);
__device__ int __reduce_min_sync(unsigned int mask, int value);
__device__ unsigned int __reduce_max_sync(unsigned int mask, unsigned int value);
__device__ int __reduce_max_sync(unsigned int mask, int value);
__device__ unsigned int __reduce_and_sync(unsigned int mask, unsigned int value);
__device__ unsigned int __reduce_or_sync(unsigned int mask, unsigned int value);
__device__ unsigned int __reduce_xor_sync(unsigned int mask, unsigned int value);

/* 5. Fast math & half/bfloat16 conversions missing from upstream headers. */
__device__ float __powf(float x, float y);
__device__ float __log2f(float x);
__device__ float __log10f(float x);
__device__ float __exp2f(float x);
__device__ float __exp10f(float x);
__device__ float __tanf(float x);
__device__ bool isfinite(float x);
__device__ bool isfinite(double x);
__host__ __device__ __forceinline__ float __gpu_triage_fmaxf(float a, float b) { return a > b ? a : b; }
__host__ __device__ __forceinline__ float __gpu_triage_fminf(float a, float b) { return a < b ? a : b; }
#ifndef __gpu_triage_builtin_memcpy_shimmed
#define __gpu_triage_builtin_memcpy_shimmed 1
template <typename DstT, typename SrcT>
__host__ __device__ __forceinline__ void* __gpu_triage_memcpy_shim(DstT* dst, const SrcT* src, size_t n) {
  (void)src;
  (void)n;
  return (void*)dst;
}
#define __builtin_memcpy(dst, src, n) __gpu_triage_memcpy_shim((dst), (src), (n))
#endif

__host__ __device__ unsigned short __half_as_ushort(__half h);
__host__ __device__ __half __ushort_as_half(unsigned short u);
__host__ __device__ __half __int2half_rn(int i);
__host__ __device__ __half __uint2half_rn(unsigned int i);

/* 6. CUDA 12.4+ stream constants & Graph Conditional Nodes API. */
#ifndef cudaStreamLegacy
#define cudaStreamLegacy ((cudaStream_t)0x1)
#endif
#ifndef cudaStreamPerThread
#define cudaStreamPerThread ((cudaStream_t)0x2)
#endif

typedef unsigned long long cudaGraphConditionalHandle;
enum cudaGraphConditionalNodeType {
  cudaGraphCondTypeIf = 0,
  cudaGraphCondTypeWhile = 1,
  cudaGraphCondTypeSwitch = 2
};
#define cudaGraphCondAssignDefault 1u
struct cudaGraphConditionalNodeParams {
  cudaGraphConditionalHandle handle;
  cudaGraphConditionalNodeType type;
  unsigned int size;
  cudaGraph_t *phGraph_out;
};
struct cudaGraphNodeParams {
  cudaGraphNodeType type;
  int reserved0[3];
  union {
    cudaGraphConditionalNodeParams conditional;
    long long reserved1[29];
  };
  long long reserved2;
};
__host__ cudaError_t cudaGraphConditionalHandleCreate(
    cudaGraphConditionalHandle *pHandle_out, cudaGraph_t graph,
    unsigned int defaultLaunchValue = 0, unsigned int flags = 0);
__device__ void cudaGraphSetConditional(cudaGraphConditionalHandle handle, unsigned int value);
__host__ cudaError_t cudaGraphAddNode(
    cudaGraphNode_t *pGraphNode, cudaGraph_t graph,
    const cudaGraphNode_t *pDependencies, const void *dependencyData,
    size_t numDependencies, cudaGraphNodeParams *nodeParams);

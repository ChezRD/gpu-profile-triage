// OpenCL 3.0 + Intel Xe subgroup/XMX/split-barrier shim header for Faial (`cu-to-json`).
// Maps OpenCL work-item/memory/barrier constructs 1-to-1 onto CUDA/Faial AST primitives so
// `faial-drf`, `faial-cost --warp-size --bank-count`, and `faial-sync` analyze real `.cl` kernels.
// Note: CUDA built-in vector types (`char2..float4`) are already defined by `cu-to-json` with `.x/.y/.z/.w`.
#ifndef GPU_TRIAGE_OPENCL_FAIAL_SHIMS_H
#define GPU_TRIAGE_OPENCL_FAIAL_SHIMS_H

#ifndef FAIAL_XE_SG
#define FAIAL_XE_SG 8
#endif

// Address-space & kernel qualifiers (never #define bare `global` — breaks CUDA `__attribute__((global))`!)
#define __kernel __global__
#define __global
#define __constant const
#define __private
#define restrict __restrict__
#define __read_only
#define __write_only

// OpenCL scalar aliases (not in CUDA headers)
typedef unsigned char uchar;
typedef unsigned short ushort;
typedef unsigned int uint;
typedef unsigned long ulong;

// 8-wide OpenCL vector types (not in CUDA vector_types.h)
struct short8  { short s0, s1, s2, s3, s4, s5, s6, s7; short4 lo, hi; };
struct ushort8 { unsigned short s0, s1, s2, s3, s4, s5, s6, s7; ushort4 lo, hi; };
struct int8    { int s0, s1, s2, s3, s4, s5, s6, s7; int4 lo, hi; };
struct uint8   { unsigned int s0, s1, s2, s3, s4, s5, s6, s7; uint4 lo, hi; };
struct float8  { float s0, s1, s2, s3, s4, s5, s6, s7; float4 lo, hi; };

// Work-item & work-group indexing
#define get_local_id(d)    ((d) == 0 ? (int)threadIdx.x : ((d) == 1 ? (int)threadIdx.y : (int)threadIdx.z))
#define get_local_size(d)  ((d) == 0 ? (int)blockDim.x  : ((d) == 1 ? (int)blockDim.y  : (int)blockDim.z))
#define get_group_id(d)    ((d) == 0 ? (int)blockIdx.x  : ((d) == 1 ? (int)blockIdx.y  : (int)blockIdx.z))
#define get_num_groups(d)  ((d) == 0 ? (int)gridDim.x   : ((d) == 1 ? (int)gridDim.y   : (int)gridDim.z))
#define get_global_id(d)   (get_group_id(d) * get_local_size(d) + get_local_id(d))
#define get_global_size(d) (get_num_groups(d) * get_local_size(d))
#define get_local_linear_id() ((int)(threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z)))

#define get_sub_group_size()     (FAIAL_XE_SG)
#define get_sub_group_local_id() ((int)(threadIdx.x & (FAIAL_XE_SG - 1)))
#define get_sub_group_id()       ((int)(threadIdx.x / FAIAL_XE_SG))
#define get_num_sub_groups()     ((int)((blockDim.x + FAIAL_XE_SG - 1) / FAIAL_XE_SG))

// Synchronization barriers
#define CLK_LOCAL_MEM_FENCE  1
#define CLK_GLOBAL_MEM_FENCE 2
#define memory_scope_work_group 1
#define memory_scope_sub_group  2
#define memory_scope_device     3

#define barrier(flags)                                __syncthreads()
#define work_group_barrier(...)                       __syncthreads()
#define sub_group_barrier(...)                        __syncwarp()
#define intel_work_group_barrier_arrive(flags)        ((void)(flags))
#define intel_work_group_barrier_wait(flags)          __syncthreads()

// Bit-cast & conversion helpers (pure value ops, zero memory side-effects)
#define as_int(x)    ((int)(x))
#define as_uint(x)   ((unsigned int)(x))
#define as_float(x)  ((float)(x))
#define as_char4(x)  (*(const char4*)&(x))
#define as_int4(x)   (*(const int4*)&(x))
#define as_int8(x)   (*(const int8*)&(x))
#define as_uint4(x)  (*(const uint4*)&(x))
#define as_uint8(x)  (*(const uint8*)&(x))
#define as_float4(x) (*(const float4*)&(x))
#define as_float8(x) (*(const float8*)&(x))
#define convert_float(x)  ((float)(x))
#define convert_int(x)    ((int)(x))
#define convert_uint(x)   ((unsigned int)(x))

// Math helpers
#define native_exp(x)        expf(x)
#define native_exp2(x)       exp2f(x)
#define native_log2(x)       log2f(x)
#define native_rsqrt(x)      rsqrtf(x)
#define native_recip(x)      (1.0f / (x))
#define native_divide(a, b)  ((a) / (b))
#define clamp(v, lo, hi)     ((v) < (lo) ? (lo) : ((v) > (hi) ? (hi) : (v)))
#define mad24(a, b, c)       ((a) * (b) + (c))
#define mul24(a, b)          ((a) * (b))
#define popcount(x)          __popc(x)

// Subgroup shuffles & reductions (modeled as warp ops via --ignore-warp-ops)
template <typename T> __device__ inline T intel_sub_group_shuffle(T v, int lane) { return __shfl_sync(0xffffffffu, v, lane); }
template <typename T> __device__ inline T intel_sub_group_shuffle_down(T a, T b, unsigned int d) { (void)b; return __shfl_down_sync(0xffffffffu, a, d); }
template <typename T> __device__ inline T intel_sub_group_shuffle_up(T a, T b, unsigned int d) { (void)a; return __shfl_up_sync(0xffffffffu, b, d); }
template <typename T> __device__ inline T intel_sub_group_shuffle_xor(T v, unsigned int m) { return __shfl_xor_sync(0xffffffffu, v, m); }
template <typename T> __device__ inline T sub_group_broadcast(T v, unsigned int lane) { return __shfl_sync(0xffffffffu, v, (int)lane); }
template <typename T> __device__ inline T sub_group_reduce_add(T v) { return __shfl_xor_sync(0xffffffffu, v, 1); }
template <typename T> __device__ inline T sub_group_reduce_max(T v) { return __shfl_xor_sync(0xffffffffu, v, 1); }
template <typename T> __device__ inline T sub_group_reduce_min(T v) { return __shfl_xor_sync(0xffffffffu, v, 1); }
__device__ inline int sub_group_any(int p) { return __any_sync(0xffffffffu, p); }
__device__ inline int sub_group_all(int p) { return __all_sync(0xffffffffu, p); }

// Intel subgroup block read/write — PRESERVE EXACT MEMORY INDEXING for DRF, BC, and UA proofs!
__device__ inline unsigned int intel_sub_group_block_read(const unsigned int* p) {
  return p[get_sub_group_local_id()];
}
__device__ inline uint2 intel_sub_group_block_read2(const unsigned int* p) {
  uint2 r;
  int l = get_sub_group_local_id();
  r.x = p[l];
  r.y = p[l + FAIAL_XE_SG];
  return r;
}
__device__ inline uint4 intel_sub_group_block_read4(const unsigned int* p) {
  uint4 r;
  int l = get_sub_group_local_id();
  r.x = p[l];
  r.y = p[l + FAIAL_XE_SG];
  r.z = p[l + 2 * FAIAL_XE_SG];
  r.w = p[l + 3 * FAIAL_XE_SG];
  return r;
}
__device__ inline uint8 intel_sub_group_block_read8(const unsigned int* p) {
  uint8 r;
  int l = get_sub_group_local_id();
  r.s0 = p[l];
  r.s1 = p[l + FAIAL_XE_SG];
  r.s2 = p[l + 2 * FAIAL_XE_SG];
  r.s3 = p[l + 3 * FAIAL_XE_SG];
  r.s4 = p[l + 4 * FAIAL_XE_SG];
  r.s5 = p[l + 5 * FAIAL_XE_SG];
  r.s6 = p[l + 6 * FAIAL_XE_SG];
  r.s7 = p[l + 7 * FAIAL_XE_SG];
  return r;
}
__device__ inline void intel_sub_group_block_write(unsigned int* p, unsigned int v) {
  p[get_sub_group_local_id()] = v;
}
__device__ inline void intel_sub_group_block_write2(unsigned int* p, uint2 v) {
  int l = get_sub_group_local_id();
  p[l] = v.x;
  p[l + FAIAL_XE_SG] = v.y;
}
__device__ inline void intel_sub_group_block_write4(unsigned int* p, uint4 v) {
  int l = get_sub_group_local_id();
  p[l] = v.x;
  p[l + FAIAL_XE_SG] = v.y;
  p[l + 2 * FAIAL_XE_SG] = v.z;
  p[l + 3 * FAIAL_XE_SG] = v.w;
}

// Intel XMX / DPAS & DP4a intrinsics (pure register arithmetic — zero memory side-effects)
template <typename A, typename B, typename C>
__device__ inline C intel_sub_group_i8_i8_matrix_mad_k32(A a, B b, C acc) { (void)a; (void)b; return acc; }
template <typename A, typename B, typename C>
__device__ inline C intel_sub_group_i8_i8_split_matrix_mad_k32(A a, B b, C acc) { (void)a; (void)b; return acc; }
template <typename A, typename B, typename C>
__device__ inline C intel_sub_group_i8_i4_matrix_mad_k32(A a, B b, C acc) { (void)a; (void)b; return acc; }
template <typename A, typename B, typename C>
__device__ inline C intel_sub_group_f16_f16_matrix_mad_k16(A a, B b, C acc) { (void)a; (void)b; return acc; }
template <typename A, typename B, typename C>
__device__ inline C intel_sub_group_bf16_bf16_matrix_mad_k16(A a, B b, C acc) { (void)a; (void)b; return acc; }
__device__ inline int dot_4x8packed_ss_int(unsigned int a, unsigned int b) { return (int)(a ^ b); }
__device__ inline int dot_4x8packed_uu_int(unsigned int a, unsigned int b) { return (int)(a ^ b); }

// Atomics
__device__ inline int atomic_add(int* p, int v) { return atomicAdd(p, v); }
__device__ inline unsigned int atomic_add(unsigned int* p, unsigned int v) { return atomicAdd(p, v); }
__device__ inline int atomic_max(int* p, int v) { return atomicMax(p, v); }
__device__ inline unsigned int atomic_max(unsigned int* p, unsigned int v) { return atomicMax(p, v); }
__device__ inline int atomic_cmpxchg(int* p, int cmp, int v) { return atomicCAS(p, cmp, v); }
__device__ inline unsigned int atomic_cmpxchg(unsigned int* p, unsigned int cmp, unsigned int v) { return atomicCAS(p, cmp, v); }

#endif  // GPU_TRIAGE_OPENCL_FAIAL_SHIMS_H

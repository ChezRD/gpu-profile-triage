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

#ifndef INFINITY
#define INFINITY (__builtin_inff())
#endif
#ifndef NAN
#define NAN (__builtin_nanf(""))
#endif
#ifndef FLT_MAX
#define FLT_MAX 3.402823466e+38f
#endif
#ifndef M_PI_F
#define M_PI_F 3.14159265358979323846f
#endif

// OpenCL scalar aliases (not in CUDA headers; `half` & `half2` already come from Faial's `cuda.h`)
typedef unsigned char uchar;
typedef unsigned short ushort;
typedef unsigned int uint;
typedef unsigned long ulong;

// 8-wide & 16-wide OpenCL vector types via Clang ext_vector_type (supports `.s0..s7`, `.lo/.hi`, arithmetic)
typedef signed char    char8    __attribute__((ext_vector_type(8)));
typedef unsigned char  uchar8   __attribute__((ext_vector_type(8)));
typedef short          short8   __attribute__((ext_vector_type(8)));
typedef unsigned short ushort8  __attribute__((ext_vector_type(8)));
typedef unsigned short half4    __attribute__((ext_vector_type(4)));
typedef unsigned short half8    __attribute__((ext_vector_type(8)));
typedef unsigned short half16   __attribute__((ext_vector_type(16)));
typedef int            int8     __attribute__((ext_vector_type(8)));
typedef unsigned int   uint8    __attribute__((ext_vector_type(8)));
typedef float          float8   __attribute__((ext_vector_type(8)));
typedef signed char    char16   __attribute__((ext_vector_type(16)));
typedef unsigned char  uchar16  __attribute__((ext_vector_type(16)));
typedef short          short16  __attribute__((ext_vector_type(16)));
typedef unsigned short ushort16 __attribute__((ext_vector_type(16)));
typedef int            int16    __attribute__((ext_vector_type(16)));
typedef unsigned int   uint16   __attribute__((ext_vector_type(16)));
typedef float          float16  __attribute__((ext_vector_type(16)));

// OpenCL vector literal constructors `(vecT)(...)` -> `_ocl_mk_vecT(...)` (handles both 1-arg splat and N-arg init)
template <typename Vec, typename... Args>
__device__ inline Vec _ocl_mk_vec(Args... args) {
  Vec out{};
  int _sink[] = {0, ((void)args, 0)...};
  (void)_sink;
  return out;
}
#define _ocl_mk_char2(...)   _ocl_mk_vec<char2>(__VA_ARGS__)
#define _ocl_mk_char4(...)   _ocl_mk_vec<char4>(__VA_ARGS__)
#define _ocl_mk_char8(...)   _ocl_mk_vec<char8>(__VA_ARGS__)
#define _ocl_mk_uchar2(...)  _ocl_mk_vec<uchar2>(__VA_ARGS__)
#define _ocl_mk_uchar4(...)  _ocl_mk_vec<uchar4>(__VA_ARGS__)
#define _ocl_mk_uchar8(...)  _ocl_mk_vec<uchar8>(__VA_ARGS__)
#define _ocl_mk_short2(...)  _ocl_mk_vec<short2>(__VA_ARGS__)
#define _ocl_mk_short4(...)  _ocl_mk_vec<short4>(__VA_ARGS__)
#define _ocl_mk_short8(...)  _ocl_mk_vec<short8>(__VA_ARGS__)
#define _ocl_mk_ushort2(...) _ocl_mk_vec<ushort2>(__VA_ARGS__)
#define _ocl_mk_ushort4(...) _ocl_mk_vec<ushort4>(__VA_ARGS__)
#define _ocl_mk_ushort8(...) _ocl_mk_vec<ushort8>(__VA_ARGS__)
#define _ocl_mk_int2(...)    _ocl_mk_vec<int2>(__VA_ARGS__)
#define _ocl_mk_int4(...)    _ocl_mk_vec<int4>(__VA_ARGS__)
#define _ocl_mk_int8(...)    _ocl_mk_vec<int8>(__VA_ARGS__)
#define _ocl_mk_uint2(...)   _ocl_mk_vec<uint2>(__VA_ARGS__)
#define _ocl_mk_uint4(...)   _ocl_mk_vec<uint4>(__VA_ARGS__)
#define _ocl_mk_uint8(...)   _ocl_mk_vec<uint8>(__VA_ARGS__)
#define _ocl_mk_long2(...)   _ocl_mk_vec<long2>(__VA_ARGS__)
#define _ocl_mk_ulong2(...)  _ocl_mk_vec<ulong2>(__VA_ARGS__)
#define _ocl_mk_float2(...)  _ocl_mk_vec<float2>(__VA_ARGS__)
#define _ocl_mk_float4(...)  _ocl_mk_vec<float4>(__VA_ARGS__)
#define _ocl_mk_float8(...)  _ocl_mk_vec<float8>(__VA_ARGS__)
#define _ocl_mk_float16(...) _ocl_mk_vec<float16>(__VA_ARGS__)
#define _ocl_mk_half2(...)   _ocl_mk_vec<half2>(__VA_ARGS__)
#define _ocl_mk_half4(...)   _ocl_mk_vec<half4>(__VA_ARGS__)
#define _ocl_mk_half8(...)   _ocl_mk_vec<half8>(__VA_ARGS__)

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

// Synchronization barriers & fences
#define CLK_LOCAL_MEM_FENCE  1
#define CLK_GLOBAL_MEM_FENCE 2
#define memory_scope_work_item  0
#define memory_scope_work_group 1
#define memory_scope_sub_group  2
#define memory_scope_device     3
#define memory_scope_all_svm_devices 4
#define memory_order_relaxed    0
#define memory_order_acquire    1
#define memory_order_release    2
#define memory_order_acq_rel    3
#define memory_order_seq_cst    4

#define barrier(flags)                                __syncthreads()
#define work_group_barrier(...)                       __syncthreads()
#define sub_group_barrier(...)                        __syncwarp()
#define intel_work_group_barrier_arrive(flags)        ((void)(flags))
#define intel_work_group_barrier_wait(flags)          __syncthreads()
#define atomic_work_item_fence(...)                   __threadfence()
#define mem_fence(flags)                              __threadfence()
#define read_mem_fence(flags)                         __threadfence()
#define write_mem_fence(flags)                        __threadfence()

// Rvalue-safe bit-cast & conversion helpers (zero memory side-effects)
template <typename Dst, typename Src>
__device__ inline Dst _ocl_bitcast(Src v) {
  Dst out{};
  (void)v;
  return out;
}

#define as_int(x)      ((int)(x))
#define as_uint(x)     ((unsigned int)(x))
#define as_short(x)    ((short)(x))
#define as_ushort(x)   ((unsigned short)(x))
#define as_half(x)     ((half)(x))
#define as_float(x)    ((float)(x))
#define as_char4(x)    _ocl_bitcast<char4>(x)
#define as_uchar4(x)   _ocl_bitcast<uchar4>(x)
#define as_short4(x)   _ocl_bitcast<short4>(x)
#define as_ushort4(x)  _ocl_bitcast<ushort4>(x)
#define as_short8(x)   _ocl_bitcast<short8>(x)
#define as_ushort8(x)  _ocl_bitcast<ushort8>(x)
#define as_half2(x)    _ocl_bitcast<half2>(x)
#define as_half4(x)    _ocl_bitcast<half4>(x)
#define as_half8(x)    _ocl_bitcast<half8>(x)
#define as_half16(x)   _ocl_bitcast<half16>(x)
#define as_int2(x)     _ocl_bitcast<int2>(x)
#define as_int4(x)     _ocl_bitcast<int4>(x)
#define as_int8(x)     _ocl_bitcast<int8>(x)
#define as_uint2(x)    _ocl_bitcast<uint2>(x)
#define as_uint4(x)    _ocl_bitcast<uint4>(x)
#define as_uint8(x)    _ocl_bitcast<uint8>(x)
#define as_float2(x)   _ocl_bitcast<float2>(x)
#define as_float4(x)   _ocl_bitcast<float4>(x)
#define as_float8(x)   _ocl_bitcast<float8>(x)

#define convert_float(x)      ((float)(x))
#define convert_int(x)        ((int)(x))
#define convert_int_rte(x)    ((int)(x))
#define convert_int_rtz(x)    ((int)(x))
#define convert_uint(x)       ((unsigned int)(x))
#define convert_half(x)       ((half)(x))
#define convert_half_rte(x)   ((half)(x))
#define convert_float2(x)     _ocl_bitcast<float2>(x)
#define convert_float4(x)     _ocl_bitcast<float4>(x)
#define convert_float8(x)     _ocl_bitcast<float8>(x)
#define convert_float16(x)    _ocl_bitcast<float16>(x)
#define convert_int4(x)       _ocl_bitcast<int4>(x)
#define convert_int4_rte(x)   _ocl_bitcast<int4>(x)
#define convert_int8(x)       _ocl_bitcast<int8>(x)
#define convert_int8_rte(x)   _ocl_bitcast<int8>(x)
#define convert_uint8(x)      _ocl_bitcast<uint8>(x)
#define convert_half2(x)      _ocl_bitcast<half2>(x)
#define convert_half2_rte(x)  _ocl_bitcast<half2>(x)
#define convert_half4(x)      _ocl_bitcast<half4>(x)
#define convert_half4_rte(x)  _ocl_bitcast<half4>(x)
#define convert_half8(x)      _ocl_bitcast<half8>(x)
#define convert_half8_rte(x)  _ocl_bitcast<half8>(x)
#define convert_half16(x)     _ocl_bitcast<half16>(x)
#define convert_half16_rte(x) _ocl_bitcast<half16>(x)

// Math helpers
#define native_exp(x)        expf(x)
#define native_exp2(x)       exp2f(x)
#define native_log(x)        logf(x)
#define native_log2(x)       log2f(x)
#define native_sqrt(x)       sqrtf(x)
#define native_rsqrt(x)      rsqrtf(x)
#define native_recip(x)      (1.0f / (x))
#define native_divide(a, b)  ((a) / (b))
#define native_sin(x)        sinf(x)
#define native_cos(x)        cosf(x)
#define clamp(v, lo, hi)     ((v) < (lo) ? (lo) : ((v) > (hi) ? (hi) : (v)))
#define mad24(a, b, c)       ((a) * (b) + (c))
#define mul24(a, b)          ((a) * (b))
#define popcount(x)          __popc(x)
#define clz(x)               __clz(x)

// OpenCL vload / vstore / vload_half / vstore_half — PRESERVE EXACT MEMORY INDEXING for DRF, BC, and UA!
__device__ inline float vload_half(size_t off, const half* p) { (void)p[off]; return 0.0f; }
__device__ inline void vstore_half(float v, size_t off, half* p) { (void)v; half h{}; p[off] = h; }
__device__ inline void vstore_half_rte(float v, size_t off, half* p) { (void)v; half h{}; p[off] = h; }
__device__ inline float2 vload_half2(size_t off, const half* p) {
  (void)p[off * 2]; (void)p[off * 2 + 1]; float2 r{}; return r;
}
__device__ inline float4 vload_half4(size_t off, const half* p) {
  (void)p[off * 4 + 0]; (void)p[off * 4 + 1]; (void)p[off * 4 + 2]; (void)p[off * 4 + 3];
  float4 r{}; return r;
}
__device__ inline float8 vload_half8(size_t off, const half* p) {
  float8 r{};
  for (int i = 0; i < 8; ++i) { (void)p[off * 8 + i]; }
  return r;
}
__device__ inline float16 vload_half16(size_t off, const half* p) {
  float16 r{};
  for (int i = 0; i < 16; ++i) { (void)p[off * 16 + i]; }
  return r;
}
__device__ inline void vstore_half2(float2 v, size_t off, half* p) { (void)v; half h{}; p[off * 2] = h; p[off * 2 + 1] = h; }
__device__ inline void vstore_half4(float4 v, size_t off, half* p) {
  (void)v; half h{};
  p[off * 4 + 0] = h; p[off * 4 + 1] = h;
  p[off * 4 + 2] = h; p[off * 4 + 3] = h;
}
__device__ inline void vstore_half8(float8 v, size_t off, half* p) {
  (void)v; half h{};
  for (int i = 0; i < 8; ++i) p[off * 8 + i] = h;
}

__device__ inline float2 vload2(size_t off, const float* p) { float2 r; r.x = p[off * 2]; r.y = p[off * 2 + 1]; return r; }
__device__ inline float3 vload3(size_t off, const float* p) { float3 r; r.x = p[off * 3]; r.y = p[off * 3 + 1]; r.z = p[off * 3 + 2]; return r; }
__device__ inline float4 vload4(size_t off, const float* p) {
  float4 r; r.x = p[off * 4]; r.y = p[off * 4 + 1]; r.z = p[off * 4 + 2]; r.w = p[off * 4 + 3]; return r;
}
__device__ inline float8 vload8(size_t off, const float* p) {
  float8 r{}; for (int i = 0; i < 8; ++i) r[i] = p[off * 8 + i]; return r;
}
__device__ inline float16 vload16(size_t off, const float* p) {
  float16 r{}; for (int i = 0; i < 16; ++i) r[i] = p[off * 16 + i]; return r;
}
__device__ inline int4 vload4(size_t off, const int* p) {
  int4 r; r.x = p[off * 4]; r.y = p[off * 4 + 1]; r.z = p[off * 4 + 2]; r.w = p[off * 4 + 3]; return r;
}
__device__ inline uint4 vload4(size_t off, const uint* p) {
  uint4 r; r.x = p[off * 4]; r.y = p[off * 4 + 1]; r.z = p[off * 4 + 2]; r.w = p[off * 4 + 3]; return r;
}
__device__ inline uint8 vload8(size_t off, const uint* p) {
  uint8 r{}; for (int i = 0; i < 8; ++i) r[i] = p[off * 8 + i]; return r;
}
__device__ inline int8 vload8(size_t off, const int* p) {
  int8 r{}; for (int i = 0; i < 8; ++i) r[i] = p[off * 8 + i]; return r;
}
__device__ inline ushort8 vload8(size_t off, const ushort* p) {
  ushort8 r{}; for (int i = 0; i < 8; ++i) r[i] = p[off * 8 + i]; return r;
}
__device__ inline short8 vload8(size_t off, const short* p) {
  short8 r{}; for (int i = 0; i < 8; ++i) r[i] = p[off * 8 + i]; return r;
}
__device__ inline uchar8 vload8(size_t off, const uchar* p) {
  uchar8 r{}; for (int i = 0; i < 8; ++i) r[i] = p[off * 8 + i]; return r;
}
__device__ inline uchar16 vload16(size_t off, const uchar* p) {
  uchar16 r{}; for (int i = 0; i < 16; ++i) r[i] = p[off * 16 + i]; return r;
}
__device__ inline char16 vload16(size_t off, const signed char* p) {
  char16 r{}; for (int i = 0; i < 16; ++i) r[i] = p[off * 16 + i]; return r;
}
__device__ inline void vstore2(float2 v, size_t off, float* p) { p[off * 2] = v.x; p[off * 2 + 1] = v.y; }
__device__ inline void vstore4(float4 v, size_t off, float* p) {
  p[off * 4] = v.x; p[off * 4 + 1] = v.y; p[off * 4 + 2] = v.z; p[off * 4 + 3] = v.w;
}
__device__ inline void vstore8(float8 v, size_t off, float* p) { for (int i = 0; i < 8; ++i) p[off * 8 + i] = v[i]; }
__device__ inline void vstore16(float16 v, size_t off, float* p) { for (int i = 0; i < 16; ++i) p[off * 16 + i] = v[i]; }
__device__ inline void vstore4(uint4 v, size_t off, uint* p) {
  p[off * 4] = v.x; p[off * 4 + 1] = v.y; p[off * 4 + 2] = v.z; p[off * 4 + 3] = v.w;
}
__device__ inline void vstore8(uint8 v, size_t off, uint* p) { for (int i = 0; i < 8; ++i) p[off * 8 + i] = v[i]; }
__device__ inline void vstore8(ushort8 v, size_t off, ushort* p) { for (int i = 0; i < 8; ++i) p[off * 8 + i] = v[i]; }
__device__ inline void vstore16(uchar16 v, size_t off, uchar* p) { for (int i = 0; i < 16; ++i) p[off * 16 + i] = v[i]; }

// Subgroup & work-group collectives (modeled as warp ops via --ignore-warp-ops)
template <typename T> __device__ inline T intel_sub_group_shuffle(T v, int lane) { return __shfl_sync(0xffffffffu, v, lane); }
template <typename T> __device__ inline T sub_group_shuffle(T v, int lane) { return __shfl_sync(0xffffffffu, v, lane); }
template <typename T> __device__ inline T intel_sub_group_shuffle_down(T a, T b, unsigned int d) { (void)b; return __shfl_down_sync(0xffffffffu, a, d); }
template <typename T> __device__ inline T intel_sub_group_shuffle_up(T a, T b, unsigned int d) { (void)a; return __shfl_up_sync(0xffffffffu, b, d); }
template <typename T> __device__ inline T intel_sub_group_shuffle_xor(T v, unsigned int m) { return __shfl_xor_sync(0xffffffffu, v, m); }
template <typename T> __device__ inline T sub_group_broadcast(T v, unsigned int lane) { return __shfl_sync(0xffffffffu, v, (int)lane); }
template <typename T> __device__ inline T sub_group_reduce_add(T v) { return __shfl_xor_sync(0xffffffffu, v, 1); }
template <typename T> __device__ inline T sub_group_reduce_max(T v) { return __shfl_xor_sync(0xffffffffu, v, 1); }
template <typename T> __device__ inline T sub_group_reduce_min(T v) { return __shfl_xor_sync(0xffffffffu, v, 1); }
template <typename T> __device__ inline T sub_group_scan_inclusive_add(T v) { return __shfl_up_sync(0xffffffffu, v, 1); }
template <typename T> __device__ inline T sub_group_scan_exclusive_add(T v) { return __shfl_up_sync(0xffffffffu, v, 1); }
template <typename T> __device__ inline T sub_group_scan_inclusive_max(T v) { return __shfl_up_sync(0xffffffffu, v, 1); }
template <typename T> __device__ inline T sub_group_scan_inclusive_min(T v) { return __shfl_up_sync(0xffffffffu, v, 1); }
template <typename T> __device__ inline T work_group_reduce_add(T v) { __syncthreads(); return v; }
template <typename T> __device__ inline T work_group_reduce_max(T v) { __syncthreads(); return v; }
template <typename T> __device__ inline T work_group_reduce_min(T v) { __syncthreads(); return v; }
template <typename T> __device__ inline T work_group_broadcast(T v, size_t lid) { (void)lid; __syncthreads(); return v; }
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
  uint8 r{};
  int l = get_sub_group_local_id();
  for (int i = 0; i < 8; ++i) r[i] = p[l + i * FAIAL_XE_SG];
  return r;
}
__device__ inline ushort intel_sub_group_block_read_us(const ushort* p) { return p[get_sub_group_local_id()]; }
__device__ inline ushort2 intel_sub_group_block_read_us2(const ushort* p) {
  ushort2 r; int l = get_sub_group_local_id(); r.x = p[l]; r.y = p[l + FAIAL_XE_SG]; return r;
}
__device__ inline ushort4 intel_sub_group_block_read_us4(const ushort* p) {
  ushort4 r; int l = get_sub_group_local_id();
  r.x = p[l]; r.y = p[l + FAIAL_XE_SG]; r.z = p[l + 2 * FAIAL_XE_SG]; r.w = p[l + 3 * FAIAL_XE_SG]; return r;
}
__device__ inline ushort8 intel_sub_group_block_read_us8(const ushort* p) {
  ushort8 r{}; int l = get_sub_group_local_id();
  for (int i = 0; i < 8; ++i) r[i] = p[l + i * FAIAL_XE_SG]; return r;
}
__device__ inline void intel_sub_group_block_prefetch_ui8(const uint* p) { (void)p[get_sub_group_local_id()]; }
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
__device__ inline void intel_sub_group_block_write8(unsigned int* p, uint8 v) {
  int l = get_sub_group_local_id();
  for (int i = 0; i < 8; ++i) p[l + i * FAIAL_XE_SG] = v[i];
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
template <typename A, typename B, typename C>
__device__ inline C intel_sub_group_bf16_bf16_split_matrix_mad_k16(A a, B b, C acc) { (void)a; (void)b; return acc; }
__device__ inline int dot_4x8packed_ss_int(unsigned int a, unsigned int b) { return (int)(a ^ b); }
__device__ inline int dot_4x8packed_uu_int(unsigned int a, unsigned int b) { return (int)(a ^ b); }

// Atomics (both plain and `volatile` overloads for OpenCL 1.2/3.0 compatibility!)
__device__ inline int atomic_add(volatile int* p, int v) { return atomicAdd((int*)p, v); }
__device__ inline unsigned int atomic_add(volatile unsigned int* p, unsigned int v) { return atomicAdd((unsigned int*)p, v); }
__device__ inline int atomic_sub(volatile int* p, int v) { return atomicSub((int*)p, v); }
__device__ inline unsigned int atomic_sub(volatile unsigned int* p, unsigned int v) { return atomicSub((unsigned int*)p, v); }
__device__ inline int atomic_inc(volatile int* p) { return atomicAdd((int*)p, 1); }
__device__ inline unsigned int atomic_inc(volatile unsigned int* p) { return atomicAdd((unsigned int*)p, 1u); }
__device__ inline int atomic_dec(volatile int* p) { return atomicSub((int*)p, 1); }
__device__ inline unsigned int atomic_dec(volatile unsigned int* p) { return atomicSub((unsigned int*)p, 1u); }
__device__ inline int atomic_or(volatile int* p, int v) { return atomicOr((int*)p, v); }
__device__ inline unsigned int atomic_or(volatile unsigned int* p, unsigned int v) { return atomicOr((unsigned int*)p, v); }
__device__ inline int atomic_and(volatile int* p, int v) { return atomicAnd((int*)p, v); }
__device__ inline unsigned int atomic_and(volatile unsigned int* p, unsigned int v) { return atomicAnd((unsigned int*)p, v); }
__device__ inline int atomic_xor(volatile int* p, int v) { return atomicXor((int*)p, v); }
__device__ inline unsigned int atomic_xor(volatile unsigned int* p, unsigned int v) { return atomicXor((unsigned int*)p, v); }
__device__ inline int atomic_xchg(volatile int* p, int v) { return atomicExch((int*)p, v); }
__device__ inline unsigned int atomic_xchg(volatile unsigned int* p, unsigned int v) { return atomicExch((unsigned int*)p, v); }
__device__ inline float atomic_xchg(volatile float* p, float v) { return atomicExch((float*)p, v); }
__device__ inline int atomic_min(volatile int* p, int v) { return atomicMin((int*)p, v); }
__device__ inline unsigned int atomic_min(volatile unsigned int* p, unsigned int v) { return atomicMin((unsigned int*)p, v); }
__device__ inline int atomic_max(volatile int* p, int v) { return atomicMax((int*)p, v); }
__device__ inline unsigned int atomic_max(volatile unsigned int* p, unsigned int v) { return atomicMax((unsigned int*)p, v); }
__device__ inline int atomic_cmpxchg(volatile int* p, int cmp, int v) { return atomicCAS((int*)p, cmp, v); }
__device__ inline unsigned int atomic_cmpxchg(volatile unsigned int* p, unsigned int cmp, unsigned int v) { return atomicCAS((unsigned int*)p, cmp, v); }

#endif  // GPU_TRIAGE_OPENCL_FAIAL_SHIMS_H

// Minimal self-contained OpenCL 3.0 + Intel Xe built-in declarations for `clang -x cl -target spir64 -emit-llvm -S`.
// Allows static LLVM UniformityAnalysis (`xe-sync-check`) on `.cl` files without external libclc/IGC headers.
#ifndef GPU_TRIAGE_OPENCL_IR_STUBS_H
#define GPU_TRIAGE_OPENCL_IR_STUBS_H

#ifndef CLK_LOCAL_MEM_FENCE
#define CLK_LOCAL_MEM_FENCE  1u
#endif
#ifndef CLK_GLOBAL_MEM_FENCE
#define CLK_GLOBAL_MEM_FENCE 2u
#endif

// Note: Clang's built-in `opencl-c-base.h` already defines `memory_scope`.
#ifndef __OPENCL_MEMORY_SCOPE_WORK_GROUP
typedef enum {
  memory_scope_work_item = 0,
  memory_scope_work_group = 1,
  memory_scope_device = 2,
  memory_scope_all_svm_devices = 3,
  memory_scope_sub_group = 4
} memory_scope;
#endif

size_t __attribute__((overloadable)) get_global_id(uint dim);
size_t __attribute__((overloadable)) get_local_id(uint dim);
size_t __attribute__((overloadable)) get_group_id(uint dim);
size_t __attribute__((overloadable)) get_local_size(uint dim);
size_t __attribute__((overloadable)) get_global_size(uint dim);
size_t __attribute__((overloadable)) get_num_groups(uint dim);
size_t __attribute__((overloadable)) get_local_linear_id(void);

uint __attribute__((overloadable)) get_sub_group_size(void);
uint __attribute__((overloadable)) get_sub_group_local_id(void);
uint __attribute__((overloadable)) get_sub_group_id(void);
uint __attribute__((overloadable)) get_num_sub_groups(void);

void __attribute__((overloadable)) barrier(uint flags);
void __attribute__((overloadable)) work_group_barrier(uint flags);
void __attribute__((overloadable)) work_group_barrier(uint flags, memory_scope scope);
void __attribute__((overloadable)) sub_group_barrier(uint flags);
void __attribute__((overloadable)) intel_work_group_barrier_arrive(uint flags);
void __attribute__((overloadable)) intel_work_group_barrier_wait(uint flags);

int __attribute__((overloadable)) intel_sub_group_shuffle(int v, uint lane);
uint __attribute__((overloadable)) intel_sub_group_shuffle(uint v, uint lane);
float __attribute__((overloadable)) intel_sub_group_shuffle(float v, uint lane);
int __attribute__((overloadable)) sub_group_broadcast(int v, uint lane);
uint __attribute__((overloadable)) sub_group_broadcast(uint v, uint lane);
float __attribute__((overloadable)) sub_group_broadcast(float v, uint lane);
int __attribute__((overloadable)) sub_group_reduce_add(int v);
float __attribute__((overloadable)) sub_group_reduce_add(float v);
float __attribute__((overloadable)) sub_group_reduce_max(float v);
float __attribute__((overloadable)) sub_group_reduce_min(float v);
int __attribute__((overloadable)) sub_group_any(int p);
int __attribute__((overloadable)) sub_group_all(int p);

uint __attribute__((overloadable)) intel_sub_group_block_read(const __global uint* p);
uint2 __attribute__((overloadable)) intel_sub_group_block_read2(const __global uint* p);
uint4 __attribute__((overloadable)) intel_sub_group_block_read4(const __global uint* p);
uint8 __attribute__((overloadable)) intel_sub_group_block_read8(const __global uint* p);
uint __attribute__((overloadable)) intel_sub_group_block_read(const __local uint* p);
uint2 __attribute__((overloadable)) intel_sub_group_block_read2(const __local uint* p);
uint4 __attribute__((overloadable)) intel_sub_group_block_read4(const __local uint* p);
uint8 __attribute__((overloadable)) intel_sub_group_block_read8(const __local uint* p);
void __attribute__((overloadable)) intel_sub_group_block_write(__global uint* p, uint v);
void __attribute__((overloadable)) intel_sub_group_block_write2(__global uint* p, uint2 v);
void __attribute__((overloadable)) intel_sub_group_block_write4(__global uint* p, uint4 v);
void __attribute__((overloadable)) intel_sub_group_block_write(__local uint* p, uint v);

int8 __attribute__((overloadable)) intel_sub_group_i8_i8_matrix_mad_k32(int8 a, int8 b, int8 acc);
int8 __attribute__((overloadable)) intel_sub_group_i8_i8_split_matrix_mad_k32(int4 a, int8 b, int8 acc);
int8 __attribute__((overloadable)) intel_sub_group_i8_i4_matrix_mad_k32(int8 a, int4 b, int8 acc);
int __attribute__((overloadable)) dot_4x8packed_ss_int(uint a, uint b);
int __attribute__((overloadable)) dot_4x8packed_uu_int(uint a, uint b);

#endif  // GPU_TRIAGE_OPENCL_IR_STUBS_H

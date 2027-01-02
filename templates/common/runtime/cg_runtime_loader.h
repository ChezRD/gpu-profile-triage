#ifndef CG_RUNTIME_LOADER_H
#define CG_RUNTIME_LOADER_H

/* Pure-C11 multi-rung CUDA Driver API loader (zero target-rung #ifdefs; types via cg_bundle_api.h). */

#include "cg_bundle_api.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct CgRuntimeCtx CgRuntimeCtx;
typedef struct CgGraph CgGraph;
typedef struct CgGraphExec CgGraphExec;

/* Open a per-device runtime context, probe live GPU attributes via libcuda.so.1, pick the best
 * compatible emitted rung from the bundle, load its .fatbin/.cubin modules, and optionally load
 * an autotune cache JSON file (`autotune_cache_opt` may be NULL). Returns 0 on success.
 */
int32_t cg_runtime_open(
    int32_t device_id,
    const char* bundle_dir,
    const char* autotune_cache_opt,
    CgRuntimeCtx** out_ctx
);

int32_t cg_runtime_get_profile(const CgRuntimeCtx* ctx, CgLiveGpuProfile* out_prof);
const char* cg_runtime_active_rung(const CgRuntimeCtx* ctx);
const char* cg_runtime_pick_rung_for_profile(const CgLiveGpuProfile* prof);
int32_t cg_runtime_rung_count(void);
int32_t cg_runtime_device_id(const CgRuntimeCtx* ctx);
int32_t cg_runtime_module_count(const CgRuntimeCtx* ctx);

int32_t cg_runtime_has_role(const CgRuntimeCtx* ctx, const char* role);
int32_t cg_runtime_role_owns_symbol(const CgRuntimeCtx* ctx, const char* role, const char* symbol);
int32_t cg_runtime_symbol_launch_info(
    const CgRuntimeCtx* ctx,
    const char* symbol,
    int32_t* out_threads,
    int32_t* out_min_ctas,
    int32_t* out_max_regs,
    int32_t* out_static_smem
);
int32_t cg_runtime_variant_tile(
    const CgRuntimeCtx* ctx,
    const char* role,
    const char* symbol,
    int32_t* out_bm,
    int32_t* out_bn,
    int32_t* out_bk,
    int32_t* out_split_k
);
const char* cg_runtime_role_table_sha256(const CgRuntimeCtx* ctx, const char* role);

int32_t cg_runtime_select_variant(
    const CgRuntimeCtx* ctx,
    const char* role,
    int32_t m_dim,
    int32_t n_dim,
    int32_t k_dim,
    const char** out_symbol
);

int32_t cg_runtime_clear_autotune_cache(CgRuntimeCtx* ctx);
int32_t cg_runtime_set_cached_winner_for_shape(
    CgRuntimeCtx* ctx,
    const char* role,
    const char* table_sha256,
    const char* shape_key,
    const char* symbol
);
int32_t cg_runtime_load_autotune_cache(CgRuntimeCtx* ctx, const char* cache_json_path);

/* Launch a role-owned kernel symbol on `ctx`'s device context with strict role & symbol checks. */
int32_t cg_runtime_launch_role(
    const CgRuntimeCtx* ctx,
    const char* role,
    const char* symbol,
    uint32_t grid_x,
    uint32_t grid_y,
    uint32_t grid_z,
    uint32_t dyn_smem_bytes,
    void* stream,
    void** kernel_params
);

/* Thin Driver-API buffer utilities for pure-C11 / Rust / Python callers. */
int32_t cg_runtime_alloc(CgRuntimeCtx* ctx, uint64_t bytes, uint64_t* out_dev_ptr);
int32_t cg_runtime_free(CgRuntimeCtx* ctx, uint64_t dev_ptr);
int32_t cg_runtime_memcpy_h2d(CgRuntimeCtx* ctx, uint64_t dst_dev, const void* src_host, uint64_t bytes);
int32_t cg_runtime_memcpy_d2h(CgRuntimeCtx* ctx, void* dst_host, uint64_t src_dev, uint64_t bytes);
int32_t cg_runtime_memset_zero(CgRuntimeCtx* ctx, uint64_t dst_dev, uint64_t bytes);
int32_t cg_runtime_stream_create(CgRuntimeCtx* ctx, void** out_stream);
int32_t cg_runtime_stream_destroy(CgRuntimeCtx* ctx, void* stream);
int32_t cg_runtime_memcpy_h2d_async(
    CgRuntimeCtx* ctx, uint64_t dst_dev, const void* src_host, uint64_t bytes, void* stream
);
int32_t cg_runtime_memcpy_d2h_async(
    CgRuntimeCtx* ctx, void* dst_host, uint64_t src_dev, uint64_t bytes, void* stream
);
int32_t cg_runtime_memset_zero_async(CgRuntimeCtx* ctx, uint64_t dst_dev, uint64_t bytes, void* stream);
int32_t cg_runtime_stream_sync(CgRuntimeCtx* ctx, void* stream);

/* Pure-C11 CUDA Graph capture, instantiation, replay, update, and capability query. */
int32_t cg_runtime_graph_begin_capture(CgRuntimeCtx* ctx, void* stream);
int32_t cg_runtime_graph_end_capture(CgRuntimeCtx* ctx, void* stream, CgGraphExec** out_exec);
int32_t cg_runtime_graph_end_capture_raw(CgRuntimeCtx* ctx, void* stream, CgGraph** out_graph);
int32_t cg_runtime_graph_raw_destroy(CgRuntimeCtx* ctx, CgGraph* graph);
int32_t cg_runtime_graph_instantiate(CgRuntimeCtx* ctx, const CgGraph* graph, CgGraphExec** out_exec);
int32_t cg_runtime_graph_update_from_capture(
    CgRuntimeCtx* ctx,
    CgGraphExec* exec,
    void* stream,
    int32_t* out_reinstantiated
);
int32_t cg_runtime_graph_launch(const CgRuntimeCtx* ctx, const CgGraphExec* exec, void* stream);
int32_t cg_runtime_graph_destroy(CgRuntimeCtx* ctx, CgGraphExec* exec);
int32_t cg_runtime_supports_graph_conditionals(const CgRuntimeCtx* ctx);
int32_t cg_runtime_graph_while_build(
    CgRuntimeCtx* ctx,
    const char* step_role,
    const char* step_sym,
    void** step_params,
    const char* ctrl_role,
    const char* ctrl_sym,
    void** ctrl_params,
    int32_t ctrl_handle_idx,
    uint32_t default_launch_value,
    CgGraphExec** out_exec
);
int32_t cg_runtime_graph_while_build_subgraph(
    CgRuntimeCtx* ctx,
    const CgGraph* body_subgraph,
    const char* ctrl_role,
    const char* ctrl_sym,
    void** ctrl_params,
    int32_t ctrl_handle_idx,
    uint32_t default_launch_value,
    CgGraphExec** out_exec
);

/* Return the calling thread's last runtime error message (empty string after success; `ctx` may be NULL). */
const char* cg_last_error_str(const CgRuntimeCtx* ctx);

/* Set the calling thread's last runtime error message (`msg` may be NULL to clear). */
void cg_runtime_set_last_error(const char* msg);

void cg_runtime_close(CgRuntimeCtx* ctx);

#ifdef __cplusplus
}
#endif

#endif /* CG_RUNTIME_LOADER_H */

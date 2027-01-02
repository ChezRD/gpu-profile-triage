#ifndef CG_BUNDLE_API_H
#define CG_BUNDLE_API_H

/* Auto-generated portable C11 / C++20 launcher & LiveGpuProfile API for multi-rung CUDA bundles.
 * Zero CUDA runtime types and zero arch-conditional preprocessor guards; safe for C11, C++20, Rust FFI, and Python ctypes.
 */

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#define CG_API_ALIGN64 alignas(64)
#define CG_API_STATIC_ASSERT(cond, msg) static_assert((cond), msg)
#define CG_API_INLINE static inline
#else
#include <stdalign.h>
#define CG_API_ALIGN64 _Alignas(64)
#define CG_API_STATIC_ASSERT(cond, msg) _Static_assert((cond), msg)
#define CG_API_INLINE static inline
#endif

#define CG_BUNDLE_API_VERSION 1u

typedef enum CgIsaOpMask {
    CG_ISA_OP_DP4A = 1u << 0,
    CG_ISA_OP_HMMA_884 = 1u << 1,
    CG_ISA_OP_IMMA_S8 = 1u << 2,
    CG_ISA_OP_IMMA_S4 = 1u << 3,
    CG_ISA_OP_BMMA_XOR = 1u << 4,
    CG_ISA_OP_BMMA_AND = 1u << 5,
    CG_ISA_OP_CP_ASYNC = 1u << 6,
    CG_ISA_OP_QMMA_FP8 = 1u << 7,
    CG_ISA_OP_L2_EVICT_FIRST = 1u << 8,
    CG_ISA_OP_WGMMA = 1u << 9,
    CG_ISA_OP_TMA = 1u << 10,
    CG_ISA_OP_PDL = 1u << 11,
    CG_ISA_OP_TCGEN05 = 1u << 12,
    CG_ISA_OP_CREDUX = 1u << 13,
    CG_ISA_OP_OMMA_SF = 1u << 14,
    CG_ISA_OP_LDSM_MT1616 = 1u << 15,
    CG_ISA_OP_OZAKI2_WORTHY = 1u << 16
} CgIsaOpMask;

/* 64-byte live GPU capability snapshot populated dynamically at startup (zero SKU hardcodes). */
typedef struct CgLiveGpuProfile {
    CG_API_ALIGN64 int32_t sm_major;
    int32_t sm_minor;
    int32_t sm_count;
    int32_t l2_bytes;
    int32_t max_smem_per_sm;
    int32_t max_smem_optin;
    int32_t reserved_smem_per_cta;
    int32_t max_warps_per_sm;
    int32_t max_ctas_per_sm;
    int32_t fp32_to_int8_ratio_x10; /* arch_nominal; >= 30 enables OZAKI2_WORTHY */
    uint32_t isa_op_mask;           /* CgIsaOpMask bitmask */
    int32_t async_engine_count;
    int32_t has_live_tensor_cores;  /* Live IMMA.8816 probe on sm_75 (TU116-safe); architectural elsewhere */
    int32_t live_ratio_override_x10;/* Optional >0 measured FP32->INT8 ratio override (x10) */
    int32_t reserved[2];
} CgLiveGpuProfile;

/* 32-byte variant resource descriptor for fail-closed `cg_is_variant_feasible`. */
typedef struct CgVariantFeasibility {
    int32_t threads_per_cta;
    int32_t min_blocks_per_sm;
    int32_t static_smem_bytes;
    int32_t dyn_smem_bytes;
    uint32_t required_isa_mask;
    int32_t bm;
    int32_t bk;
    int32_t limbs;
} CgVariantFeasibility;

CG_API_STATIC_ASSERT(sizeof(CgLiveGpuProfile) == 64u, "CgLiveGpuProfile must be 64 B");
CG_API_STATIC_ASSERT(sizeof(CgVariantFeasibility) == 32u, "CgVariantFeasibility must be 32 B");

/* Clamp requested min_blocks_per_sm so 32-warp rungs (e.g. sm_75) never exceed hardware warps/CTAs per SM. */
CG_API_INLINE int32_t cg_eff_min_blocks_per_sm(
    int32_t threads_per_cta,
    int32_t requested_min_blocks,
    int32_t max_warps_per_sm,
    int32_t max_ctas_per_sm
) {
    int32_t eff_req = (requested_min_blocks >= 1) ? requested_min_blocks : 1;
    int32_t eff_t = (threads_per_cta >= 32) ? threads_per_cta : 32;
    int32_t warps_per_cta = (eff_t + 31) / 32;
    int32_t cap_warps = (max_warps_per_sm >= warps_per_cta) ? (max_warps_per_sm / warps_per_cta) : 1;
    int32_t cap_ctas = (max_ctas_per_sm >= 1) ? max_ctas_per_sm : cap_warps;
    int32_t cap = (cap_warps < cap_ctas) ? cap_warps : cap_ctas;
    return (eff_req > cap) ? cap : eff_req;
}

/* Fail-closed feasibility gate checking IsaOpMask, reserved SMEM + dyn SMEM <= opt-in, and warp budget. */
CG_API_INLINE int32_t cg_is_variant_feasible(
    const CgLiveGpuProfile* prof,
    const CgVariantFeasibility* vf
) {
    if (prof == NULL || vf == NULL) return 0;
    if ((vf->required_isa_mask & ~prof->isa_op_mask) != 0u) return 0;
    if (vf->static_smem_bytes < 0 || vf->dyn_smem_bytes < 0) return 0;
    int32_t min_blk = (vf->min_blocks_per_sm >= 1) ? vf->min_blocks_per_sm : 1;
    int64_t need_smem = (int64_t)vf->static_smem_bytes + (int64_t)vf->dyn_smem_bytes + (int64_t)prof->reserved_smem_per_cta;
    if (prof->max_smem_optin > 0 && need_smem > (int64_t)prof->max_smem_optin) return 0;
    if (prof->max_smem_per_sm > 0 && need_smem * (int64_t)min_blk > (int64_t)prof->max_smem_per_sm) return 0;
    if (prof->max_smem_optin <= 0 && prof->max_smem_per_sm <= 0) return 0;
    int32_t eff_t = (vf->threads_per_cta >= 32) ? vf->threads_per_cta : 32;
    int32_t warps_per_cta = (eff_t + 31) / 32;
    if (warps_per_cta * min_blk > prof->max_warps_per_sm) return 0;
    if (prof->max_ctas_per_sm > 0 && min_blk > prof->max_ctas_per_sm) return 0;
    return 1;
}

/* Dynamic L2-bounded GROUP_M <= 0.5 * L2 / (BM * K * limbs_b), forcing 1 when weights fit in 0.7 * L2. */
CG_API_INLINE int32_t cg_dynamic_l2_group_m(
    const CgLiveGpuProfile* prof,
    int32_t m_dim,
    int32_t n_dim,
    int32_t k_dim,
    int32_t bm,
    int32_t bn,
    int32_t bytes_a,
    int32_t limbs_b
) {
    if (prof == NULL || prof->l2_bytes <= 0 || bm <= 0 || bn <= 0 || k_dim <= 0) return 1;
    int32_t mb = (m_dim + bm - 1) / bm;
    int32_t nb = (n_dim + bn - 1) / bn;
    if (mb <= 1 || nb <= 1) return 1;
    int32_t eff_ba = (bytes_a > 0) ? bytes_a : 1;
    int32_t eff_lb = (limbs_b > 0) ? limbs_b : 1;
    double l2 = (double)prof->l2_bytes;
    double w_bytes = (double)n_dim * (double)k_dim * (double)eff_lb;
    if (w_bytes <= 0.7 * l2) return 1;
    double denom = (double)bm * (double)k_dim * (double)eff_ba * (double)eff_lb;
    if (denom <= 0.0) return 1;
    int32_t ub = (int32_t)((0.5 * l2) / denom);
    if (ub <= 1) return 1;
    return (ub > mb) ? mb : ub;
}

/* Pure C11 launcher & MemoryGovernor workspace sizing exports implemented in `common/cg_launcher.cu`. */
uint64_t cg_workspace_bytes_splitk_c(int32_t m_max, int32_t n_dim, int32_t n_splits, int32_t part_elem_bytes);
uint64_t cg_workspace_bytes_splitkv_c(int32_t batch_max, int32_t n_q_heads, int32_t head_dim, int32_t n_splits);
uint64_t cg_workspace_bytes_ring_c(int32_t cmd_cap, int32_t telem_cap, int32_t moe_slots);

int32_t cg_bundle_rung_count(void);
const char* cg_bundle_active_rung(void);
int32_t cg_bundle_role_count(void);
const char* cg_bundle_role_table_sha256(const char* role);
int32_t cg_bundle_role_launch_info(
    const char* role,
    int32_t* out_threads,
    int32_t* out_min_ctas,
    int32_t* out_max_regs,
    int32_t* out_static_smem
);
int32_t cg_bundle_symbol_launch_info(
    const char* symbol,
    int32_t* out_threads,
    int32_t* out_min_ctas,
    int32_t* out_max_regs,
    int32_t* out_static_smem
);
int32_t cg_bundle_role_owns_symbol(const char* role, const char* symbol);
int32_t cg_bundle_clear_autotune_cache(void);
int32_t cg_bundle_set_cached_winner(
    const char* role,
    const char* table_sha256,
    const char* symbol
);
int32_t cg_bundle_set_cached_winner_for_shape(
    const char* role,
    const char* table_sha256,
    const char* shape_key,
    const char* symbol
);
int32_t cg_bundle_load_autotune_cache(const char* cache_json_path);
int32_t cg_bundle_select_variant_c(
    const char* role,
    int32_t m_dim,
    int32_t n_dim,
    int32_t k_dim,
    const CgLiveGpuProfile* prof,
    const char** out_symbol
);
int32_t cg_bundle_probe_live_gpu(int32_t device_id, CgLiveGpuProfile* out_profile);
int32_t cg_bundle_launch_raw(
    const char* symbol,
    uint32_t grid_x,
    uint32_t grid_y,
    uint32_t grid_z,
    uint32_t block_x,
    uint32_t block_y,
    uint32_t block_z,
    uint32_t dyn_smem_bytes,
    void* stream,
    void** kernel_params
);
/* Convenience wrapper validating role ownership and fetching per-symbol CTA threads. */
CG_API_INLINE int32_t cg_launch_role_checked(
    const char* role,
    const char* symbol,
    uint32_t grid_x,
    uint32_t grid_y,
    uint32_t grid_z,
    uint32_t dyn_smem_bytes,
    void* stream,
    void** kernel_params
) {
    if (role == NULL || symbol == NULL) return -1;
    if (cg_bundle_role_owns_symbol(role, symbol) != 1) return -1;
    int32_t th = 0, mc = 0, mr = 0, sm = 0;
    if (cg_bundle_symbol_launch_info(symbol, &th, &mc, &mr, &sm) != 0 || th <= 0) return -1;
    return cg_bundle_launch_raw(symbol, grid_x, grid_y, grid_z, (uint32_t)th, 1u, 1u, dyn_smem_bytes, stream, kernel_params);
}

#ifdef __cplusplus
#define CG_API_CONSTEXPR_INLINE constexpr
#else
#define CG_API_CONSTEXPR_INLINE static inline
#endif

CG_API_INLINE uint32_t cg_derive_isa_op_mask_common(
    int32_t sm_num, int32_t ratio_override_x10, int32_t has_live_tc,
    int32_t* out_ratio_x10, int32_t* out_has_tc
) {
    uint32_t mask = 0u;
    if (sm_num >= 61) mask |= CG_ISA_OP_DP4A;
    if (sm_num >= 70 && sm_num <= 75 && has_live_tc) mask |= CG_ISA_OP_HMMA_884;
    if (sm_num >= 75 && has_live_tc) mask |= CG_ISA_OP_IMMA_S8;
    if (sm_num >= 75 && sm_num <= 89 && has_live_tc) mask |= (CG_ISA_OP_IMMA_S4 | CG_ISA_OP_BMMA_XOR);
    if (sm_num >= 80 && sm_num <= 90) mask |= CG_ISA_OP_BMMA_AND;
    if (sm_num >= 80) mask |= (CG_ISA_OP_CP_ASYNC | CG_ISA_OP_L2_EVICT_FIRST);
    if (sm_num >= 89) mask |= CG_ISA_OP_QMMA_FP8;
    if (sm_num >= 90 && sm_num < 100) mask |= CG_ISA_OP_WGMMA;
    if (sm_num >= 90) mask |= (CG_ISA_OP_TMA | CG_ISA_OP_PDL);
    if (sm_num >= 100 && sm_num < 110) mask |= (CG_ISA_OP_TCGEN05 | CG_ISA_OP_CREDUX);
    if (sm_num >= 120) mask |= (CG_ISA_OP_OMMA_SF | CG_ISA_OP_LDSM_MT1616);
    int32_t nominal_ratio_x10 = (sm_num == 86 || sm_num == 89 || sm_num >= 120) ? 40 : ((sm_num >= 80) ? 20 : 10);
    int32_t ratio_x10 = (ratio_override_x10 > 0) ? ratio_override_x10 : nominal_ratio_x10;
    if (ratio_x10 >= 30) mask |= CG_ISA_OP_OZAKI2_WORTHY;
    if (out_ratio_x10 != NULL) *out_ratio_x10 = ratio_x10;
    if (out_has_tc != NULL) *out_has_tc = (has_live_tc != 0) ? 1 : 0;
    return mask;
}

CG_API_CONSTEXPR_INLINE void cg_variant_rank_update(
    int32_t idx, int32_t in_range, int32_t split_match, int32_t spec, int32_t min_blk,
    int32_t* best_idx, int32_t* best_in_range, int32_t* best_split_match, int32_t* best_spec, int32_t* best_min_blk
) {
    int better = (*best_idx < 0);
    if (!better && in_range != *best_in_range) better = (in_range > *best_in_range);
    else if (!better && split_match != *best_split_match) better = (split_match > *best_split_match);
    else if (!better && spec != *best_spec) better = (spec > *best_spec);
    else if (!better && min_blk != *best_min_blk) better = (min_blk > *best_min_blk);
    if (better) {
        *best_idx = idx;
        *best_in_range = in_range;
        *best_split_match = split_match;
        *best_spec = spec;
        *best_min_blk = min_blk;
    }
}

#undef CG_API_CONSTEXPR_INLINE
#undef CG_API_ALIGN64
#undef CG_API_STATIC_ASSERT
#undef CG_API_INLINE

#ifdef __cplusplus
}
#endif

#endif /* CG_BUNDLE_API_H */

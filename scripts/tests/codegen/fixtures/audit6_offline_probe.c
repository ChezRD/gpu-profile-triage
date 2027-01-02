
#include "cg_requant_abi.h"
#include "cg_runtime_loader.h"

#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

struct CgRuntimeCtx {
    uint32_t role_mask;
    int32_t launches;
};

static _Thread_local char g_err[256];
static CgRuntimeCtx g_ctx;

enum {
    R_REPACK_ENTROPY = 1u << 0,
    R_REPACK_LOSSLESS = 1u << 1,
    R_REPACK_PEEL = 1u << 2,
    R_REPACK_NL = 1u << 3,
    R_REPACK = 1u << 4,
    R_DEQUANT = 1u << 5,
    R_BASIS = 1u << 6,
    R_SVD_SKETCH = 1u << 7,
    R_SVD_FIN = 1u << 8,
    R_SVD_SUB = 1u << 9,
    R_LDLQ = 1u << 10,
    R_TRELLIS = 1u << 11,
    R_QENC = 1u << 12,
    R_STATS = 1u << 13,
    R_FIN_STATS = 1u << 14,
};

static uint32_t rbit(const char* r) {
    if (!r) return 0u;
    if (strcmp(r, "repack_entropy") == 0) return R_REPACK_ENTROPY;
    if (strcmp(r, "repack_lossless") == 0) return R_REPACK_LOSSLESS;
    if (strcmp(r, "repack_peel") == 0) return R_REPACK_PEEL;
    if (strcmp(r, "repack_near_lossless") == 0) return R_REPACK_NL;
    if (strcmp(r, "repack") == 0) return R_REPACK;
    if (strcmp(r, "dequant_tile") == 0) return R_DEQUANT;
    if (strcmp(r, "basis_xform") == 0) return R_BASIS;
    if (strcmp(r, "svd_sketch_slab") == 0) return R_SVD_SKETCH;
    if (strcmp(r, "svd_finalize_v") == 0) return R_SVD_FIN;
    if (strcmp(r, "svd_subtract_slab") == 0) return R_SVD_SUB;
    if (strcmp(r, "block_ldlq") == 0) return R_LDLQ;
    if (strcmp(r, "trellis_dp") == 0) return R_TRELLIS;
    if (strcmp(r, "quant_encode") == 0) return R_QENC;
    if (strcmp(r, "requant_stats_slab") == 0) return R_STATS;
    if (strcmp(r, "requant_finalize_stats") == 0) return R_FIN_STATS;
    return 0u;
}

void cg_runtime_set_last_error(const char* msg) {
    if (!msg) { g_err[0] = '\0'; return; }
    snprintf(g_err, sizeof(g_err), "%s", msg);
}
const char* cg_last_error_str(const CgRuntimeCtx* c) { (void)c; return g_err; }
int32_t cg_runtime_has_role(const CgRuntimeCtx* c, const char* r) {
    return (c && (c->role_mask & rbit(r))) ? 1 : 0;
}
int32_t cg_runtime_select_variant(const CgRuntimeCtx* c, const char* r, int32_t m, int32_t n, int32_t k, const char** sym) {
    (void)m; (void)n; (void)k;
    if (!cg_runtime_has_role(c, r)) return -1;
    *sym = r;
    return 0;
}
int32_t cg_runtime_launch_role(
    const CgRuntimeCtx* c, const char* r, const char* s,
    uint32_t gx, uint32_t gy, uint32_t gz, uint32_t sm, void* st, void** p
) {
    (void)r; (void)s; (void)gx; (void)gy; (void)gz; (void)sm; (void)st; (void)p;
    ((CgRuntimeCtx*)c)->launches++;
    return 0;
}
int32_t cg_runtime_stream_sync(CgRuntimeCtx* c, void* s) { (void)c; (void)s; return 0; }
int32_t cg_runtime_memcpy_d2h(CgRuntimeCtx* c, void* d, uint64_t s, uint64_t n) { (void)c; (void)d; (void)s; (void)n; return 0; }
int32_t cg_runtime_memset_zero_async(CgRuntimeCtx* c, uint64_t d, uint64_t n, void* s) { (void)c; (void)d; (void)n; (void)s; return 0; }

int main(void) {
    /* 1. BUG-6.4: Pure-INT SVD layout bytes (N*r, K*r, N*4, r*4 aligned). */
    CgWeightDesc wd;
    memset(&wd, 0, sizeof(wd));
    wd.struct_size = (uint32_t)sizeof(wd);
    wd.abi_version = CG_CODEC_ABI_VERSION;
    wd.codec_id = cg_codec_from_name("int4_g128");
    wd.n_rows = 128;
    wd.k_cols = 1024;
    wd.group_size = 128;
    wd.svd_rank = 32;
    CgWeightLayoutBytes lb;
    memset(&lb, 0, sizeof(lb));
    lb.struct_size = (uint32_t)sizeof(lb);
    lb.abi_version = CG_CODEC_ABI_VERSION;
    assert(cg_weight_layout_bytes(&wd, &lb) == CG_ERR_OK);
    assert(lb.svd_u_bytes == 4096u);        /* 128 * 32 * 1B */
    assert(lb.svd_v_bytes == 32768u);       /* 1024 * 32 * 1B */
    assert(lb.svd_u_scales_bytes == 512u);  /* 128 * 4B */
    assert(lb.svd_v_scales_bytes == 128u);  /* align16(32 * 4B) */

    /* 2. BUG-6.9: cg_requant_plan_mixed_bpw rejects NaN budget / sensitivity / costs. */
    CgTensorSensitivity ts;
    memset(&ts, 0, sizeof(ts));
    ts.struct_size = (uint32_t)sizeof(ts);
    ts.abi_version = CG_CODEC_ABI_VERSION;
    ts.tensor_id = 1u;
    ts.n_rows = 128;
    ts.k_cols = 256;
    ts.sensitivity_kl_per_bit = 1.0f;
    CgPlanBudget bud;
    memset(&bud, 0, sizeof(bud));
    bud.struct_size = (uint32_t)sizeof(bud);
    bud.abi_version = CG_CODEC_ABI_VERSION;
    bud.target_bytes = 0u;
    bud.target_ear_floor = NAN;
    uint32_t allowed[2] = { cg_codec_from_name("int4_g128"), cg_codec_from_name("int8_row") };
    CgTensorCodecChoice ch;
    memset(&ch, 0, sizeof(ch));
    ch.struct_size = (uint32_t)sizeof(ch);
    ch.abi_version = CG_CODEC_ABI_VERSION;
    assert(cg_requant_plan_mixed_bpw(&ts, 1, NULL, 0, &bud, allowed, 2, &ch) == CG_ERR_INVALID_ARG);
    bud.target_ear_floor = 0.0f;
    bud.target_bytes = 1000000u;
    bud.max_cvar10_tv = NAN;
    assert(cg_requant_plan_mixed_bpw(&ts, 1, NULL, 0, &bud, allowed, 2, &ch) == CG_ERR_INVALID_ARG);
    bud.max_cvar10_tv = 0.0f;
    ts.sensitivity_kl_per_bit = NAN;
    assert(cg_requant_plan_mixed_bpw(&ts, 1, NULL, 0, &bud, allowed, 2, &ch) == CG_ERR_INVALID_ARG);
    ts.sensitivity_kl_per_bit = 1.0f;
    CgTensorCodecCost cc;
    memset(&cc, 0, sizeof(cc));
    cc.struct_size = (uint32_t)sizeof(cc);
    cc.abi_version = CG_CODEC_ABI_VERSION;
    cc.tensor_id = 1u;
    cc.codec_id = allowed[0];
    cc.delta_ear = NAN;
    assert(cg_requant_plan_mixed_bpw(&ts, 1, &cc, 1, &bud, allowed, 2, &ch) == CG_ERR_INVALID_ARG);

    /* 3. BUG-6.6: runtime slab_rows > desc->slab_rows, NaN thresholds, fq2 alignment, missing roles, escalation basis. */
    g_ctx.role_mask = 0x7fffu;
    CgRequantDesc rd;
    memset(&rd, 0, sizeof(rd));
    rd.struct_size = (uint32_t)sizeof(rd);
    rd.abi_version = CG_CODEC_ABI_VERSION;
    rd.src_codec_id = cg_codec_from_name("fp32");
    rd.dst_codec_id = cg_codec_from_name("int4_g128");
    rd.n_rows = 256;
    rd.k_cols = 256;
    rd.slab_rows = 16;
    CgRequantWorkspaceReq ws;
    memset(&ws, 0, sizeof(ws));
    ws.struct_size = (uint32_t)sizeof(ws);
    ws.abi_version = CG_CODEC_ABI_VERSION;
    assert(cg_requant_workspace_bytes(NULL, &rd, &ws) == CG_ERR_OK);
    CgWeightDesc src = wd, dst = wd;
    src.codec_id = rd.src_codec_id; src.n_rows = 256; src.k_cols = 256; src.data_ptr = 0x10000u; src.svd_rank = 0;
    dst.codec_id = rd.dst_codec_id; dst.n_rows = 256; dst.k_cols = 256; dst.data_ptr = 0x20000u; dst.svd_rank = 0;
    /* Runtime slab_rows=128 exceeds scratch sized for slab_rows=16 -> CG_ERR_SCRATCH_TOO_SMALL */
    assert(cg_requant_slab(&g_ctx, &rd, &src, &dst, NULL, 0, 128, 0x30000u, ws.scratch_bytes, NULL, NULL) == CG_ERR_SCRATCH_TOO_SMALL);
    /* NaN max_mse -> CG_ERR_INVALID_ARG */
    rd.max_mse = NAN;
    assert(cg_requant_slab(&g_ctx, &rd, &src, &dst, NULL, 0, 16, 0x30000u, ws.scratch_bytes, NULL, NULL) == CG_ERR_INVALID_ARG);
    rd.max_mse = 0.0f;
    /* Missing dequant_tile fails closed */
    g_ctx.role_mask = 0x7fffu & ~R_DEQUANT;
    assert(cg_requant_slab(&g_ctx, &rd, &src, &dst, NULL, 0, 16, 0x30000u, ws.scratch_bytes, NULL, NULL) == CG_ERR_UNSUPPORTED_SM);
    /* Missing requant_stats_slab fails closed when INLINE_STATS set */
    g_ctx.role_mask = 0x7fffu & ~R_STATS;
    rd.flags = CG_REQUANT_INLINE_STATS;
    assert(cg_requant_slab(&g_ctx, &rd, &src, &dst, NULL, 0, 16, 0x30000u, ws.scratch_bytes, NULL, NULL) == CG_ERR_UNSUPPORTED_SM);
    rd.flags = 0u;
    /* fq2 misaligned row_offset=8 fails closed */
    g_ctx.role_mask = 0x7fffu;
    rd.dst_codec_id = cg_codec_from_name("fq2");
    rd.dst_basis_id = CG_BASIS_FWHT_128;
    rd.flags = CG_REQUANT_DATA_FREE_NO_HESSIAN;
    dst.codec_id = rd.dst_codec_id;
    dst.basis_id = CG_BASIS_FWHT_128;
    assert(cg_requant_workspace_bytes(NULL, &rd, &ws) == CG_ERR_OK);
    assert(cg_requant_slab(&g_ctx, &rd, &src, &dst, NULL, 8, 16, 0x30000u, ws.scratch_bytes, NULL, NULL) == CG_ERR_INVALID_ARG);
    /* Missing basis_xform fails closed when FWHT basis transform is required */
    g_ctx.role_mask = 0x7fffu & ~R_BASIS;
    assert(cg_requant_slab(&g_ctx, &rd, &src, &dst, NULL, 16, 16, 0x30000u, ws.scratch_bytes, NULL, NULL) == CG_ERR_UNSUPPORTED_SM);
    /* Auto-escalation to codec with required_basis != dst_basis_id fails closed */
    g_ctx.role_mask = 0x7fffu;
    rd.dst_codec_id = cg_codec_from_name("mxfp4");
    rd.dst_basis_id = CG_BASIS_NONE;
    rd.escalate_codec_id = cg_codec_from_name("w8_w4_ksplit_7p625b");
    rd.flags = CG_REQUANT_AUTO_ESCALATE | CG_REQUANT_DATA_FREE_NO_HESSIAN;
    rd.max_mse = 0.001f;
    dst.codec_id = rd.dst_codec_id;
    dst.basis_id = CG_BASIS_NONE;
    assert(cg_requant_workspace_bytes(NULL, &rd, &ws) == CG_ERR_OK);
    CgRequantStats bad_st;
    memset(&bad_st, 0, sizeof(bad_st));
    bad_st.struct_size = (uint32_t)sizeof(bad_st);
    bad_st.abi_version = CG_CODEC_ABI_VERSION;
    bad_st.mse = 1.0;
    assert(cg_requant_slab(&g_ctx, &rd, &src, &dst, NULL, 0, 16, 0x30000u, ws.scratch_bytes, &bad_st, NULL) == CG_ERR_BASIS_MISMATCH);

    /* 4. Audit #8 (BUG-8.1): NEAR_LOSSLESS_REPACK mxfp8 -> int8 (GROUP_COARSEN_LOSSY) allowed without ALLOW_LOSSY,
     *    while LOSSY_TRANSCODE plain8_g32 -> plain8_g512 remains forbidden without ALLOW_LOSSY. */
    g_ctx.role_mask = 0x7fffu;
    rd.src_codec_id = cg_codec_from_name("mxfp8");
    rd.dst_codec_id = cg_codec_from_name("int8");
    rd.src_basis_id = CG_BASIS_NONE;
    rd.dst_basis_id = CG_BASIS_NONE;
    rd.escalate_codec_id = 0u;
    rd.flags = 0u;
    rd.max_mse = 0.0f;
    rd.min_sqnr_db = 0.0f;
    src.codec_id = rd.src_codec_id; src.basis_id = CG_BASIS_NONE;
    dst.codec_id = rd.dst_codec_id; dst.basis_id = CG_BASIS_NONE;
    assert(cg_requant_workspace_bytes(NULL, &rd, &ws) == CG_ERR_OK);
    /* NEAR_LOSSLESS_REPACK passes policy gate without ALLOW_LOSSY and automatically runs >=40dB SQNR gate
     * (mock d2h returns zeros -> CG_ERR_QUALITY_GATE_FAILED, NOT CG_ERR_LOSSY_REQUANT_FORBIDDEN). */
    assert(cg_requant_slab(&g_ctx, &rd, &src, &dst, NULL, 0, 16, 0x30000u, ws.scratch_bytes, NULL, NULL) == CG_ERR_QUALITY_GATE_FAILED);
    rd.src_codec_id = cg_codec_from_name("plain8_g32");
    rd.dst_codec_id = cg_codec_from_name("plain8_g512");
    src.codec_id = rd.src_codec_id;
    dst.codec_id = rd.dst_codec_id;
    assert(cg_requant_slab(&g_ctx, &rd, &src, &dst, NULL, 0, 16, 0x30000u, ws.scratch_bytes, NULL, NULL) == CG_ERR_LOSSY_REQUANT_FORBIDDEN);

    printf("OFFLINE_AUDIT6_OK\n");
    return 0;
}

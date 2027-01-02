
#include "cg_requant_abi.h"
#include "cg_runtime_loader.h"

#include <stdint.h>
#include <stdio.h>
#include <string.h>

struct CgRuntimeCtx {
    uint32_t role_mask;
    int32_t launch_count;
    char last_roles[16][48];
    uint32_t last_dst_codec[16];
    float last_alpha[16];
    float last_beta[16];
    float last_damp[16];
    uint32_t last_flags[16];
    CgRequantStats* stats_hook;
    int32_t improve_on_second;
    uint32_t escalate_target_codec;
    CgRequantStats escalated_stats;
    char err_buf[256];
};

static _Thread_local char g_tls_err[256];

enum {
    MOCK_ROLE_REPACK_ENTROPY = 1u << 0,
    MOCK_ROLE_REPACK_LOSSLESS = 1u << 1,
    MOCK_ROLE_REPACK_PEEL = 1u << 2,
    MOCK_ROLE_REPACK_NEAR_LOSSLESS = 1u << 3,
    MOCK_ROLE_REPACK = 1u << 4,
    MOCK_ROLE_DEQUANT_TILE = 1u << 5,
    MOCK_ROLE_BASIS_XFORM = 1u << 6,
    MOCK_ROLE_SVD_SKETCH = 1u << 7,
    MOCK_ROLE_SVD_FINALIZE = 1u << 8,
    MOCK_ROLE_SVD_SUBTRACT = 1u << 9,
    MOCK_ROLE_BLOCK_LDLQ = 1u << 10,
    MOCK_ROLE_TRELLIS_DP = 1u << 11,
    MOCK_ROLE_QUANT_ENCODE = 1u << 12,
    MOCK_ROLE_STATS_SLAB = 1u << 13,
    MOCK_ROLE_FINALIZE_STATS = 1u << 14,
};

static uint32_t role_bit(const char* role) {
    if (!role) return 0u;
    if (strcmp(role, "repack_entropy") == 0) return MOCK_ROLE_REPACK_ENTROPY;
    if (strcmp(role, "repack_lossless") == 0) return MOCK_ROLE_REPACK_LOSSLESS;
    if (strcmp(role, "repack_peel") == 0) return MOCK_ROLE_REPACK_PEEL;
    if (strcmp(role, "repack_near_lossless") == 0) return MOCK_ROLE_REPACK_NEAR_LOSSLESS;
    if (strcmp(role, "repack") == 0) return MOCK_ROLE_REPACK;
    if (strcmp(role, "dequant_tile") == 0) return MOCK_ROLE_DEQUANT_TILE;
    if (strcmp(role, "basis_xform") == 0) return MOCK_ROLE_BASIS_XFORM;
    if (strcmp(role, "svd_sketch_slab") == 0) return MOCK_ROLE_SVD_SKETCH;
    if (strcmp(role, "svd_finalize_v") == 0) return MOCK_ROLE_SVD_FINALIZE;
    if (strcmp(role, "svd_subtract_slab") == 0) return MOCK_ROLE_SVD_SUBTRACT;
    if (strcmp(role, "block_ldlq") == 0) return MOCK_ROLE_BLOCK_LDLQ;
    if (strcmp(role, "trellis_dp") == 0) return MOCK_ROLE_TRELLIS_DP;
    if (strcmp(role, "quant_encode") == 0) return MOCK_ROLE_QUANT_ENCODE;
    if (strcmp(role, "requant_stats_slab") == 0) return MOCK_ROLE_STATS_SLAB;
    if (strcmp(role, "requant_finalize_stats") == 0) return MOCK_ROLE_FINALIZE_STATS;
    return 0u;
}

static CgRuntimeCtx g_mock_ctx;

void cg_runtime_set_last_error(const char* msg) {
    if (msg == NULL) {
        g_tls_err[0] = '\0';
        return;
    }
    size_t n = strlen(msg);
    if (n >= sizeof(g_tls_err)) n = sizeof(g_tls_err) - 1u;
    memcpy(g_tls_err, msg, n);
    g_tls_err[n] = '\0';
}

const char* cg_last_error_str(const CgRuntimeCtx* ctx) {
    (void)ctx;
    return g_tls_err;
}

int32_t cg_runtime_open(int32_t dev, const char* bundle_dir, const char* cache, CgRuntimeCtx** out_ctx) {
    (void)dev; (void)bundle_dir; (void)cache;
    if (!out_ctx) return CG_ERR_INVALID_ARG;
    memset(&g_mock_ctx, 0, sizeof(g_mock_ctx));
    g_mock_ctx.role_mask = 0x7fffu;
    *out_ctx = &g_mock_ctx;
    cg_runtime_set_last_error(NULL);
    return CG_ERR_OK;
}

void cg_runtime_close(CgRuntimeCtx* ctx) { (void)ctx; }

int32_t cg_runtime_has_role(const CgRuntimeCtx* ctx, const char* role) {
    if (!ctx || !role) return 0;
    return (ctx->role_mask & role_bit(role)) != 0u ? 1 : 0;
}

int32_t cg_runtime_select_variant(
    const CgRuntimeCtx* ctx, const char* role, int32_t m, int32_t n, int32_t k, const char** out_sym
) {
    (void)m; (void)n; (void)k;
    if (!ctx || !role || !out_sym) return -1;
    if (cg_runtime_has_role(ctx, role) != 1) return -1;
    *out_sym = role;
    return 0;
}

int32_t cg_runtime_launch_role(
    const CgRuntimeCtx* ctx, const char* role, const char* sym,
    uint32_t gx, uint32_t gy, uint32_t gz, uint32_t smem, void* stream, void** params
) {
    (void)sym; (void)gx; (void)gy; (void)gz; (void)smem; (void)stream;
    CgRuntimeCtx* m = (CgRuntimeCtx*)ctx;
    if (!m || !role) return -1;
    int32_t idx = m->launch_count;
    if (idx < 16) {
        size_t rn = strlen(role);
        if (rn >= sizeof(m->last_roles[idx])) rn = sizeof(m->last_roles[idx]) - 1u;
        memcpy(m->last_roles[idx], role, rn);
        m->last_roles[idx][rn] = '\0';
        if (params != NULL && strcmp(role, "block_ldlq") == 0) {
            m->last_alpha[idx] = *(const float*)params[7];
            m->last_beta[idx] = *(const float*)params[8];
            m->last_damp[idx] = *(const float*)params[9];
            m->last_flags[idx] = *(const uint32_t*)params[10];
        } else if (params != NULL && (strcmp(role, "quant_encode") == 0 || strcmp(role, "trellis_dp") == 0)) {
            m->last_dst_codec[idx] = *(const uint32_t*)params[5];
            m->last_flags[idx] = *(const uint32_t*)params[6];
            m->last_alpha[idx] = *(const float*)params[7];
            m->last_beta[idx] = *(const float*)params[8];
            m->last_damp[idx] = *(const float*)params[9];
        } else if (params != NULL && strncmp(role, "repack", 6) == 0) {
            m->last_dst_codec[idx] = *(const uint32_t*)params[7];
            m->last_flags[idx] = *(const uint32_t*)params[8];
            m->last_alpha[idx] = *(const float*)params[9];
            m->last_beta[idx] = *(const float*)params[10];
            m->last_damp[idx] = *(const float*)params[11];
        }
        m->launch_count = idx + 1;
    }
    if (m->improve_on_second != 0 && m->stats_hook != NULL && params != NULL) {
        uint32_t dst_cid = 0u;
        if (strcmp(role, "quant_encode") == 0 || strcmp(role, "trellis_dp") == 0) {
            dst_cid = *(const uint32_t*)params[5];
        } else if (strncmp(role, "repack", 6) == 0) {
            dst_cid = *(const uint32_t*)params[7];
        }
        if (dst_cid != 0u && dst_cid == m->escalate_target_codec) {
            *m->stats_hook = m->escalated_stats;
        }
    }
    return 0;
}

void mock_reset(uint32_t role_mask) {
    memset(&g_mock_ctx, 0, sizeof(g_mock_ctx));
    g_mock_ctx.role_mask = role_mask;
    cg_runtime_set_last_error(NULL);
}

void mock_set_escalate_hook(CgRequantStats* stats_ptr, uint32_t esc_codec_id, const CgRequantStats* good_stats) {
    g_mock_ctx.stats_hook = stats_ptr;
    g_mock_ctx.improve_on_second = 1;
    g_mock_ctx.escalate_target_codec = esc_codec_id;
    g_mock_ctx.escalated_stats = *good_stats;
}

int32_t mock_launch_count(void) { return g_mock_ctx.launch_count; }
const char* mock_role_at(int32_t i) { return (i >= 0 && i < g_mock_ctx.launch_count) ? g_mock_ctx.last_roles[i] : ""; }
uint32_t mock_dst_codec_at(int32_t i) { return (i >= 0 && i < g_mock_ctx.launch_count) ? g_mock_ctx.last_dst_codec[i] : 0u; }
float mock_alpha_at(int32_t i) { return (i >= 0 && i < g_mock_ctx.launch_count) ? g_mock_ctx.last_alpha[i] : -1.0f; }
float mock_beta_at(int32_t i) { return (i >= 0 && i < g_mock_ctx.launch_count) ? g_mock_ctx.last_beta[i] : -1.0f; }
float mock_damp_at(int32_t i) { return (i >= 0 && i < g_mock_ctx.launch_count) ? g_mock_ctx.last_damp[i] : -1.0f; }
CgRuntimeCtx* mock_ctx_ptr(void) { return &g_mock_ctx; }

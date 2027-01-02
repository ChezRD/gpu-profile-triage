"""End-to-end cross-layer matrix, ABI/SSoT parity, and compute-sanitizer memcheck gates for Audit #6."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SKILL_DIR = Path(__file__).resolve().parents[3]
SCRIPTS_DIR = SKILL_DIR / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from gpu_diag_lib.codegen_abi_gen import (  # noqa: E402
    render_cg_codec_abi_h,
    render_cg_codec_table_c,
    render_cg_requant_abi_h,
    render_cg_requant_exec_c,
    render_cg_requant_plan_c,
    render_cg_requant_table_c,
)
from gpu_diag_lib.codegen_bundle import parse_weight_quants  # noqa: E402
from gpu_diag_lib.codegen_bundle_build import build_bundle  # noqa: E402
from gpu_diag_lib.codegen_bundle_gate import verify_bundle  # noqa: E402
from gpu_diag_lib.codegen_multirung import emit_multirung_bundle  # noqa: E402
from gpu_diag_lib.config_loader import load_codecs_cfg  # noqa: E402

_OFFLINE_PROBE_C = r"""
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
"""

_LIVE_REQUANT_PROBE_C = r"""
#include "cg_requant_abi.h"
#include "cg_runtime_loader.h"

#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint64_t splitmix64(uint64_t* s) {
    uint64_t z = (*s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static float rand_unit(uint64_t* s) {
    return ((float)(splitmix64(s) & 0xFFFFFFu) / (float)0x800000u) - 1.0f;
}

static void write_bin(const char* path, const void* buf, size_t n) {
    FILE* f = fopen(path, "wb");
    assert(f != NULL);
    assert(fwrite(buf, 1u, n, f) == n);
    fclose(f);
}

int main(int argc, char** argv) {
    assert(argc >= 3);
    const char* bundle_dir = argv[1];
    const char* dump_dir = argv[2];

    CgRuntimeCtx* ctx = NULL;
    assert(cg_runtime_open(0, bundle_dir, NULL, &ctx) == 0);
    void* stream = NULL;
    assert(cg_runtime_stream_create(ctx, &stream) == 0);

    const int32_t N = 64, K = 512;
    float* h_src = (float*)malloc((size_t)N * (size_t)K * sizeof(float));
    assert(h_src != NULL);
    uint64_t rng = 0x123456789ABCDEF0ULL;
    for (int i = 0; i < N * K; ++i) {
        h_src[i] = rand_unit(&rng) * 0.75f;
    }
    uint64_t d_src = 0u;
    assert(cg_runtime_alloc(ctx, (uint64_t)N * (uint64_t)K * 4u, &d_src) == 0);
    assert(cg_runtime_memcpy_h2d(ctx, d_src, h_src, (uint64_t)N * (uint64_t)K * 4u) == 0);

    /* Part A: ALL 23 supported_dst_codecs under exact buffer sizes + memcheck */
    typedef struct {
        const char* name;
        uint32_t basis;
        uint64_t scale_bytes;
        uint64_t aux_bytes;
        float min_cos;
        float min_sqnr;
    } CodecCase;
    const uint64_t g128 = (uint64_t)N * (uint64_t)(K / 128);
    const uint64_t g64  = (uint64_t)N * (uint64_t)(K / 64);
    const uint64_t g32  = (uint64_t)N * (uint64_t)(K / 32);
    const uint64_t g16  = (uint64_t)N * (uint64_t)(K / 16);
    const uint64_t g512 = (uint64_t)N * (uint64_t)(K / 512);
    const CodecCase cases[] = {
        {"fp32",             CG_BASIS_NONE,     0u,         0u,         0.99999f, 100.0f},
        {"fp16",             CG_BASIS_NONE,     0u,         0u,         0.99999f,  60.0f},
        {"bf16",             CG_BASIS_NONE,     0u,         0u,         0.99990f,  42.0f},
        {"fp8_e4m3_b128",    CG_BASIS_NONE,     g128 * 4u,  0u,         0.997f,    25.0f},
        {"fp8_e4m3_row",     CG_BASIS_NONE,     (uint64_t)N * 4u, 0u,   0.997f,    25.0f},
        {"mxfp8",            CG_BASIS_NONE,     g32,        0u,         0.997f,    24.0f},
        {"nvfp4",            CG_BASIS_NONE,     g16,        0u,         0.950f,    10.0f},
        {"mxfp4",            CG_BASIS_NONE,     g32,        0u,         0.940f,     9.0f},
        {"mxint8",           CG_BASIS_NONE,     g32,        0u,         0.9995f,   35.0f},
        {"int8",             CG_BASIS_NONE,     (uint64_t)N * 4u, 0u,   0.9998f,   40.0f},
        {"int8_row",         CG_BASIS_NONE,     (uint64_t)N * 2u, 0u,   0.9998f,   40.0f},
        {"int8_g64",         CG_BASIS_NONE,     g64 * 2u,   0u,         0.9998f,   40.0f},
        {"int4_g128",        CG_BASIS_NONE,     g128 * 2u,  0u,         0.985f,    16.0f},
        {"bf16_tca_tbe",     CG_BASIS_NONE,     0u,         0u,         0.99990f,  42.0f},
        {"fp8_e4m3_tca_tbe", CG_BASIS_NONE,     g128 * 4u,  0u,         0.997f,    25.0f},
        {"fq2",              CG_BASIS_FWHT_128, (uint64_t)N * 4u, 0u,   0.900f,     7.0f},
        {"q4_0",             CG_BASIS_NONE,     0u,         0u,         0.985f,    16.0f},
        {"q8_0",             CG_BASIS_NONE,     0u,         0u,         0.9998f,   40.0f},
        {"q8_0p",            CG_BASIS_NONE,     g32 * 2u,   0u,         0.9998f,   40.0f},
        {"plain8_g32",       CG_BASIS_NONE,     g32 * 2u,   0u,         0.9998f,   40.0f},
        {"plain8_g512",      CG_BASIS_NONE,     g512 * 2u,  0u,         0.9998f,   40.0f},
        {"int6_g128_peel",   CG_BASIS_NONE,     g128 * 4u,  (uint64_t)N * (uint64_t)(K / 4), 0.999f, 28.0f},
        {"int7_g128_peel",   CG_BASIS_NONE,     g128 * 4u,  (uint64_t)N * (uint64_t)(K / 2), 0.9995f, 34.0f},
    };
    const size_t n_cases = sizeof(cases) / sizeof(cases[0]);
    assert(n_cases == 23u);

    uint32_t cid_fp32 = cg_codec_from_name("fp32");
    for (size_t i = 0u; i < n_cases; ++i) {
        uint32_t dcid = cg_codec_from_name(cases[i].name);
        assert(dcid > 0u);
        CgCodecInfo ci;
        memset(&ci, 0, sizeof(ci));
        ci.struct_size = (uint32_t)sizeof(ci);
        ci.abi_version = CG_CODEC_ABI_VERSION;
        assert(cg_codec_query(dcid, &ci) == CG_ERR_OK);

        CgWeightDesc dst_probe;
        memset(&dst_probe, 0, sizeof(dst_probe));
        dst_probe.struct_size = (uint32_t)sizeof(dst_probe);
        dst_probe.abi_version = CG_CODEC_ABI_VERSION;
        dst_probe.codec_id = dcid;
        dst_probe.basis_id = cases[i].basis;
        dst_probe.n_rows = N;
        dst_probe.k_cols = K;
        CgWeightLayoutBytes lb_case;
        memset(&lb_case, 0, sizeof(lb_case));
        lb_case.struct_size = (uint32_t)sizeof(lb_case);
        lb_case.abi_version = CG_CODEC_ABI_VERSION;
        assert(cg_weight_layout_bytes(&dst_probe, &lb_case) == CG_ERR_OK);
        uint64_t data_b = (lb_case.data_bytes >= 256u) ? lb_case.data_bytes : 256u;
        uint64_t d_dst = 0u, d_sc = 0u, d_aux = 0u;
        assert(cg_runtime_alloc(ctx, data_b, &d_dst) == 0);
        if (cases[i].scale_bytes > 0u) assert(cg_runtime_alloc(ctx, cases[i].scale_bytes, &d_sc) == 0);
        if (cases[i].aux_bytes > 0u) assert(cg_runtime_alloc(ctx, cases[i].aux_bytes, &d_aux) == 0);

        CgRequantDesc rd;
        memset(&rd, 0, sizeof(rd));
        rd.struct_size = (uint32_t)sizeof(rd);
        rd.abi_version = CG_CODEC_ABI_VERSION;
        rd.src_codec_id = cid_fp32;
        rd.dst_codec_id = dcid;
        rd.dst_basis_id = cases[i].basis;
        rd.n_rows = N;
        rd.k_cols = K;
        rd.slab_rows = (strcmp(cases[i].name, "fq2") == 0) ? 16 : N;
        rd.flags = CG_REQUANT_INLINE_STATS | CG_REQUANT_DATA_FREE_NO_HESSIAN | CG_REQUANT_ALLOW_LOSSY;

        CgRequantWorkspaceReq ws;
        memset(&ws, 0, sizeof(ws));
        ws.struct_size = (uint32_t)sizeof(ws);
        ws.abi_version = CG_CODEC_ABI_VERSION;
        assert(cg_requant_workspace_bytes(ctx, &rd, &ws) == CG_ERR_OK);
        uint64_t d_scr = 0u;
        assert(cg_runtime_alloc(ctx, ws.scratch_bytes, &d_scr) == 0);

        CgWeightDesc src, dst;
        memset(&src, 0, sizeof(src));
        memset(&dst, 0, sizeof(dst));
        src.struct_size = (uint32_t)sizeof(src); src.abi_version = CG_CODEC_ABI_VERSION;
        src.codec_id = cid_fp32; src.n_rows = N; src.k_cols = K; src.data_ptr = d_src;
        dst.struct_size = (uint32_t)sizeof(dst); dst.abi_version = CG_CODEC_ABI_VERSION;
        dst.codec_id = dcid; dst.basis_id = cases[i].basis; dst.n_rows = N; dst.k_cols = K;
        dst.data_ptr = d_dst; dst.scales_ptr = d_sc; dst.aux_ptr = d_aux;

        int32_t roff = (strcmp(cases[i].name, "fq2") == 0) ? 16 : 0;
        int32_t srows = (strcmp(cases[i].name, "fq2") == 0) ? 16 : N;
        CgRequantStats st;
        memset(&st, 0, sizeof(st));
        st.struct_size = (uint32_t)sizeof(st); st.abi_version = CG_CODEC_ABI_VERSION;
        int32_t rc = cg_requant_slab(ctx, &rd, &src, &dst, NULL, roff, srows, d_scr, ws.scratch_bytes, &st, stream);
        if (rc != CG_ERR_OK) {
            fprintf(stderr, "FAIL codec=%s rc=%d err=%s\n", cases[i].name, rc, cg_last_error_str(ctx));
            return 1;
        }
        assert(cg_runtime_stream_sync(ctx, stream) == 0);
        if (!(st.cos_sim >= cases[i].min_cos && st.sqnr_db >= cases[i].min_sqnr)) {
            fprintf(stderr, "FAIL quality codec=%s cos=%.6f sqnr=%.2f (need >=%.4f, >=%.1f)\n",
                    cases[i].name, st.cos_sim, st.sqnr_db, cases[i].min_cos, cases[i].min_sqnr);
            return 2;
        }

        cg_runtime_free(ctx, d_scr);
        cg_runtime_free(ctx, d_dst);
        if (d_sc) cg_runtime_free(ctx, d_sc);
        if (d_aux) cg_runtime_free(ctx, d_aux);
    }

    /* Part B1 (BUG-6.5): nvfp4 CG_REQUANT_USE_4OVER6 (64) beats 6/6 (0) */
    {
        uint32_t c_nv = cg_codec_from_name("nvfp4");
        uint64_t d_w = 0u, d_s = 0u, d_scr = 0u;
        assert(cg_runtime_alloc(ctx, (uint64_t)N * (uint64_t)(K / 2), &d_w) == 0);
        assert(cg_runtime_alloc(ctx, g16, &d_s) == 0);
        CgRequantDesc rd;
        memset(&rd, 0, sizeof(rd));
        rd.struct_size = (uint32_t)sizeof(rd); rd.abi_version = CG_CODEC_ABI_VERSION;
        rd.src_codec_id = cid_fp32; rd.dst_codec_id = c_nv; rd.n_rows = N; rd.k_cols = K; rd.slab_rows = N;
        rd.flags = CG_REQUANT_INLINE_STATS | CG_REQUANT_DATA_FREE_NO_HESSIAN | CG_REQUANT_ALLOW_LOSSY;
        CgRequantWorkspaceReq ws;
        memset(&ws, 0, sizeof(ws)); ws.struct_size = (uint32_t)sizeof(ws); ws.abi_version = CG_CODEC_ABI_VERSION;
        assert(cg_requant_workspace_bytes(ctx, &rd, &ws) == CG_ERR_OK);
        assert(cg_runtime_alloc(ctx, ws.scratch_bytes, &d_scr) == 0);
        CgWeightDesc src, dst;
        memset(&src, 0, sizeof(src)); memset(&dst, 0, sizeof(dst));
        src.struct_size = (uint32_t)sizeof(src); src.abi_version = CG_CODEC_ABI_VERSION;
        src.codec_id = cid_fp32; src.n_rows = N; src.k_cols = K; src.data_ptr = d_src;
        dst.struct_size = (uint32_t)sizeof(dst); dst.abi_version = CG_CODEC_ABI_VERSION;
        dst.codec_id = c_nv; dst.n_rows = N; dst.k_cols = K; dst.data_ptr = d_w; dst.scales_ptr = d_s;
        CgRequantStats st66, st46;
        memset(&st66, 0, sizeof(st66)); st66.struct_size = (uint32_t)sizeof(st66); st66.abi_version = CG_CODEC_ABI_VERSION;
        memset(&st46, 0, sizeof(st46)); st46.struct_size = (uint32_t)sizeof(st46); st46.abi_version = CG_CODEC_ABI_VERSION;
        assert(cg_requant_slab(ctx, &rd, &src, &dst, NULL, 0, N, d_scr, ws.scratch_bytes, &st66, stream) == CG_ERR_OK);
        rd.flags |= CG_REQUANT_USE_4OVER6;
        assert(cg_requant_slab(ctx, &rd, &src, &dst, NULL, 0, N, d_scr, ws.scratch_bytes, &st46, stream) == CG_ERR_OK);
        assert(st46.sqnr_db > st66.sqnr_db + 0.5f);
        cg_runtime_free(ctx, d_scr); cg_runtime_free(ctx, d_s); cg_runtime_free(ctx, d_w);
    }

    /* Part B2 (BUG-6.5 & BUG-6.3): int4_g128 ROUTED_EXPERT + exact FP16 scales, int7->int4 peel FP16 scales, fp8->int8_row FP16 scales */
    {
        uint32_t c_i4 = cg_codec_from_name("int4_g128");
        uint32_t c_i7 = cg_codec_from_name("int7_g128_peel");
        uint32_t c_f8 = cg_codec_from_name("fp8_e4m3_b128");
        uint32_t c_i8r = cg_codec_from_name("int8_row");
        uint64_t d_i4 = 0u, d_i4sc = 0u, d_aux = 0u, d_i7 = 0u, d_i7sc = 0u, d_i7aux = 0u;
        uint64_t d_f8 = 0u, d_f8sc = 0u, d_i8 = 0u, d_i8sc = 0u, d_scr = 0u;
        assert(cg_runtime_alloc(ctx, (uint64_t)N * (uint64_t)(K / 2), &d_i4) == 0);
        assert(cg_runtime_alloc(ctx, g128 * 2u, &d_i4sc) == 0); /* exact FP16 scales */
        assert(cg_runtime_alloc(ctx, g128 * 4u, &d_aux) == 0);
        assert(cg_runtime_alloc(ctx, (uint64_t)N * (uint64_t)(K / 2), &d_i7) == 0);
        assert(cg_runtime_alloc(ctx, g128 * 4u, &d_i7sc) == 0);
        assert(cg_runtime_alloc(ctx, (uint64_t)N * (uint64_t)(K / 2), &d_i7aux) == 0);
        assert(cg_runtime_alloc(ctx, (uint64_t)N * (uint64_t)K, &d_f8) == 0);
        assert(cg_runtime_alloc(ctx, g128 * 4u, &d_f8sc) == 0);
        assert(cg_runtime_alloc(ctx, (uint64_t)N * (uint64_t)K, &d_i8) == 0);
        assert(cg_runtime_alloc(ctx, (uint64_t)N * 2u, &d_i8sc) == 0); /* exact FP16 scales */

        CgRequantDesc rd;
        memset(&rd, 0, sizeof(rd));
        rd.struct_size = (uint32_t)sizeof(rd); rd.abi_version = CG_CODEC_ABI_VERSION;
        rd.src_codec_id = cid_fp32; rd.dst_codec_id = c_i4; rd.n_rows = N; rd.k_cols = K; rd.slab_rows = N;
        rd.flags = CG_REQUANT_ROUTED_EXPERT | CG_REQUANT_INLINE_STATS | CG_REQUANT_DATA_FREE_NO_HESSIAN;
        CgRequantWorkspaceReq ws;
        memset(&ws, 0, sizeof(ws)); ws.struct_size = (uint32_t)sizeof(ws); ws.abi_version = CG_CODEC_ABI_VERSION;
        assert(cg_requant_workspace_bytes(ctx, &rd, &ws) == CG_ERR_OK);
        assert(cg_runtime_alloc(ctx, ws.scratch_bytes * 2u, &d_scr) == 0);

        CgWeightDesc src, dst, w_i7, w_f8, w_i8;
        memset(&src, 0, sizeof(src)); memset(&dst, 0, sizeof(dst));
        memset(&w_i7, 0, sizeof(w_i7)); memset(&w_f8, 0, sizeof(w_f8)); memset(&w_i8, 0, sizeof(w_i8));
        src.struct_size = (uint32_t)sizeof(src); src.abi_version = CG_CODEC_ABI_VERSION;
        src.codec_id = cid_fp32; src.n_rows = N; src.k_cols = K; src.data_ptr = d_src;
        dst.struct_size = (uint32_t)sizeof(dst); dst.abi_version = CG_CODEC_ABI_VERSION;
        dst.codec_id = c_i4; dst.n_rows = N; dst.k_cols = K; dst.data_ptr = d_i4; dst.scales_ptr = d_i4sc; dst.aux_ptr = d_aux;
        CgRequantStats st;
        memset(&st, 0, sizeof(st)); st.struct_size = (uint32_t)sizeof(st); st.abi_version = CG_CODEC_ABI_VERSION;
        assert(cg_requant_slab(ctx, &rd, &src, &dst, NULL, 0, N, d_scr, ws.scratch_bytes * 2u, &st, stream) == CG_ERR_OK);
        assert(st.cos_sim > 0.985f);

        /* Encode int7_g128_peel then peel -> int4_g128 into exact FP16 scale buffer (aux_ptr = 0) */
        w_i7.struct_size = (uint32_t)sizeof(w_i7); w_i7.abi_version = CG_CODEC_ABI_VERSION;
        w_i7.codec_id = c_i7; w_i7.n_rows = N; w_i7.k_cols = K;
        w_i7.data_ptr = d_i7; w_i7.scales_ptr = d_i7sc; w_i7.aux_ptr = d_i7aux;
        rd.dst_codec_id = c_i7; rd.flags = CG_REQUANT_INLINE_STATS | CG_REQUANT_DATA_FREE_NO_HESSIAN;
        assert(cg_requant_slab(ctx, &rd, &src, &w_i7, NULL, 0, N, d_scr, ws.scratch_bytes * 2u, &st, stream) == CG_ERR_OK);
        dst.aux_ptr = 0u;
        rd.src_codec_id = c_i7; rd.dst_codec_id = c_i4; rd.flags = CG_REQUANT_INLINE_STATS;
        assert(cg_requant_slab(ctx, &rd, &w_i7, &dst, NULL, 0, N, d_scr, ws.scratch_bytes * 2u, &st, stream) == CG_ERR_OK);
        assert(st.cos_sim > 0.985f);

        /* Encode fp8_e4m3_b128 then repack -> int8_row into exact FP16 scale buffer */
        w_f8.struct_size = (uint32_t)sizeof(w_f8); w_f8.abi_version = CG_CODEC_ABI_VERSION;
        w_f8.codec_id = c_f8; w_f8.n_rows = N; w_f8.k_cols = K; w_f8.data_ptr = d_f8; w_f8.scales_ptr = d_f8sc;
        w_i8.struct_size = (uint32_t)sizeof(w_i8); w_i8.abi_version = CG_CODEC_ABI_VERSION;
        w_i8.codec_id = c_i8r; w_i8.n_rows = N; w_i8.k_cols = K; w_i8.data_ptr = d_i8; w_i8.scales_ptr = d_i8sc;
        rd.src_codec_id = cid_fp32; rd.dst_codec_id = c_f8; rd.flags = CG_REQUANT_INLINE_STATS | CG_REQUANT_ALLOW_LOSSY;
        assert(cg_requant_slab(ctx, &rd, &src, &w_f8, NULL, 0, N, d_scr, ws.scratch_bytes * 2u, &st, stream) == CG_ERR_OK);
        rd.src_codec_id = c_f8; rd.dst_codec_id = c_i8r; rd.flags = CG_REQUANT_INLINE_STATS | CG_REQUANT_ALLOW_LOSSY;
        assert(cg_requant_slab(ctx, &rd, &w_f8, &w_i8, NULL, 0, N, d_scr, ws.scratch_bytes * 2u, &st, stream) == CG_ERR_OK);
        assert(st.cos_sim > 0.999f);

        cg_runtime_free(ctx, d_scr); cg_runtime_free(ctx, d_i8sc); cg_runtime_free(ctx, d_i8);
        cg_runtime_free(ctx, d_f8sc); cg_runtime_free(ctx, d_f8); cg_runtime_free(ctx, d_i7aux);
        cg_runtime_free(ctx, d_i7sc); cg_runtime_free(ctx, d_i7); cg_runtime_free(ctx, d_aux);
        cg_runtime_free(ctx, d_i4sc); cg_runtime_free(ctx, d_i4);
    }

    /* Part C (BUG-6.4): End-to-end SVD Requant using exact cg_weight_layout_bytes -> dump for probe_inf */
    {
        const int32_t SN = 128, SK = 512, SR = 16;
        float* h_w = (float*)malloc((size_t)SN * (size_t)SK * sizeof(float));
        assert(h_w != NULL);
        /* Low-rank + noise matrix so SVD captures strong orthonormal components */
        float* a_lr = (float*)malloc((size_t)SN * (size_t)SR * sizeof(float));
        float* b_lr = (float*)malloc((size_t)SR * (size_t)SK * sizeof(float));
        for (int i = 0; i < SN * SR; ++i) a_lr[i] = rand_unit(&rng) * 1.5f;
        for (int i = 0; i < SR * SK; ++i) b_lr[i] = rand_unit(&rng) * 0.4f;
        for (int r = 0; r < SN; ++r) {
            for (int c = 0; c < SK; ++c) {
                float s = rand_unit(&rng) * 0.15f;
                for (int j = 0; j < SR; ++j) s += a_lr[r * SR + j] * b_lr[j * SK + c];
                h_w[r * SK + c] = s;
            }
        }
        free(a_lr); free(b_lr);

        uint32_t c_i4 = cg_codec_from_name("int4_g128");
        CgWeightDesc sw_src, sw_dst;
        memset(&sw_src, 0, sizeof(sw_src)); memset(&sw_dst, 0, sizeof(sw_dst));
        sw_src.struct_size = (uint32_t)sizeof(sw_src); sw_src.abi_version = CG_CODEC_ABI_VERSION;
        sw_src.codec_id = cid_fp32; sw_src.n_rows = SN; sw_src.k_cols = SK;
        sw_dst.struct_size = (uint32_t)sizeof(sw_dst); sw_dst.abi_version = CG_CODEC_ABI_VERSION;
        sw_dst.codec_id = c_i4; sw_dst.n_rows = SN; sw_dst.k_cols = SK;
        sw_dst.group_size = 128; sw_dst.svd_rank = SR;

        CgWeightLayoutBytes lb;
        memset(&lb, 0, sizeof(lb)); lb.struct_size = (uint32_t)sizeof(lb); lb.abi_version = CG_CODEC_ABI_VERSION;
        assert(cg_weight_layout_bytes(&sw_dst, &lb) == CG_ERR_OK);
        assert(lb.svd_u_bytes == (uint64_t)SN * (uint64_t)SR);
        assert(lb.svd_v_bytes == (uint64_t)SK * (uint64_t)SR);

        uint64_t d_wsrc = 0u, d_wdst = 0u, d_wsc = 0u, d_u = 0u, d_v = 0u, d_usc = 0u, d_vsc = 0u;
        assert(cg_runtime_alloc(ctx, (uint64_t)SN * (uint64_t)SK * 4u, &d_wsrc) == 0);
        assert(cg_runtime_memcpy_h2d(ctx, d_wsrc, h_w, (uint64_t)SN * (uint64_t)SK * 4u) == 0);
        assert(cg_runtime_alloc(ctx, lb.data_bytes, &d_wdst) == 0);
        assert(cg_runtime_alloc(ctx, (uint64_t)SN * (uint64_t)(SK / 128) * 2u, &d_wsc) == 0);
        assert(cg_runtime_alloc(ctx, lb.svd_u_bytes, &d_u) == 0);
        assert(cg_runtime_alloc(ctx, lb.svd_v_bytes, &d_v) == 0);
        assert(cg_runtime_alloc(ctx, lb.svd_u_scales_bytes, &d_usc) == 0);
        assert(cg_runtime_alloc(ctx, lb.svd_v_scales_bytes, &d_vsc) == 0);
        sw_src.data_ptr = d_wsrc;
        sw_dst.data_ptr = d_wdst; sw_dst.scales_ptr = d_wsc;
        sw_dst.svd_u_ptr = d_u; sw_dst.svd_v_ptr = d_v;
        sw_dst.svd_u_scales_ptr = d_usc; sw_dst.svd_v_scales_ptr = d_vsc;

        CgRequantDesc rd;
        memset(&rd, 0, sizeof(rd));
        rd.struct_size = (uint32_t)sizeof(rd); rd.abi_version = CG_CODEC_ABI_VERSION;
        rd.src_codec_id = cid_fp32; rd.dst_codec_id = c_i4;
        rd.n_rows = SN; rd.k_cols = SK; rd.slab_rows = SN; rd.svd_rank = SR;
        rd.flags = CG_REQUANT_INLINE_STATS | CG_REQUANT_DATA_FREE_NO_HESSIAN | CG_REQUANT_ALLOW_LOSSY;
        CgRequantWorkspaceReq ws;
        memset(&ws, 0, sizeof(ws)); ws.struct_size = (uint32_t)sizeof(ws); ws.abi_version = CG_CODEC_ABI_VERSION;
        assert(cg_requant_workspace_bytes(ctx, &rd, &ws) == CG_ERR_OK);
        uint64_t d_scr = 0u, d_st = 0u;
        assert(cg_runtime_alloc(ctx, ws.scratch_bytes, &d_scr) == 0);
        assert(cg_runtime_alloc(ctx, ws.stats_scratch_bytes, &d_st) == 0);
        assert(cg_runtime_memset_zero(ctx, d_st, ws.stats_scratch_bytes) == 0);

        assert(cg_requant_stats_slab(ctx, &rd, &sw_src, 0, SN, d_st, ws.stats_scratch_bytes, stream) == CG_ERR_OK);
        assert(cg_requant_finalize_stats(ctx, &rd, d_st, ws.stats_scratch_bytes, &sw_dst, stream) == CG_ERR_OK);
        CgRequantStats st;
        memset(&st, 0, sizeof(st)); st.struct_size = (uint32_t)sizeof(st); st.abi_version = CG_CODEC_ABI_VERSION;
        assert(cg_requant_slab(ctx, &rd, &sw_src, &sw_dst, NULL, 0, SN, d_scr, ws.scratch_bytes, &st, stream) == CG_ERR_OK);
        assert(cg_runtime_stream_sync(ctx, stream) == 0);

        /* Verify V is orthonormal! */
        int8_t* h_v = (int8_t*)malloc(lb.svd_v_bytes);
        float* h_vsc = (float*)malloc(lb.svd_v_scales_bytes);
        int8_t* h_u = (int8_t*)malloc(lb.svd_u_bytes);
        float* h_usc = (float*)malloc(lb.svd_u_scales_bytes);
        uint8_t* h_i4 = (uint8_t*)malloc((size_t)SN * (size_t)(SK / 2));
        uint16_t* h_i4sc = (uint16_t*)malloc((size_t)SN * (size_t)(SK / 128) * 2u);
        assert(cg_runtime_memcpy_d2h(ctx, h_v, d_v, lb.svd_v_bytes) == 0);
        assert(cg_runtime_memcpy_d2h(ctx, h_vsc, d_vsc, lb.svd_v_scales_bytes) == 0);
        assert(cg_runtime_memcpy_d2h(ctx, h_u, d_u, lb.svd_u_bytes) == 0);
        assert(cg_runtime_memcpy_d2h(ctx, h_usc, d_usc, lb.svd_u_scales_bytes) == 0);
        assert(cg_runtime_memcpy_d2h(ctx, h_i4, d_wdst, (size_t)SN * (size_t)(SK / 2)) == 0);
        assert(cg_runtime_memcpy_d2h(ctx, h_i4sc, d_wsc, (size_t)SN * (size_t)(SK / 128) * 2u) == 0);

        double max_offdiag = 0.0;
        for (int i = 0; i < SR; ++i) {
            double n2 = 0.0;
            for (int c = 0; c < SK; ++c) {
                double vi = (double)h_v[i * SK + c] * (double)h_vsc[i];
                n2 += vi * vi;
            }
            assert(n2 > 0.90 && n2 < 1.10);
            for (int j = i + 1; j < SR; ++j) {
                double dot = 0.0;
                for (int c = 0; c < SK; ++c) {
                    dot += ((double)h_v[i * SK + c] * (double)h_vsc[i]) * ((double)h_v[j * SK + c] * (double)h_vsc[j]);
                }
                if (fabs(dot) > max_offdiag) max_offdiag = fabs(dot);
            }
        }
        if (max_offdiag >= 0.05) {
            fprintf(stderr, "FAIL SVD V not orthonormal: max_offdiag=%.6f\n", max_offdiag);
            return 3;
        }

        char pbuf[512];
        snprintf(pbuf, sizeof(pbuf), "%s/w_ref.bin", dump_dir); write_bin(pbuf, h_w, (size_t)SN * (size_t)SK * 4u);
        snprintf(pbuf, sizeof(pbuf), "%s/w_i4.bin", dump_dir);  write_bin(pbuf, h_i4, (size_t)SN * (size_t)(SK / 2));
        snprintf(pbuf, sizeof(pbuf), "%s/w_sc.bin", dump_dir);  write_bin(pbuf, h_i4sc, (size_t)SN * (size_t)(SK / 128) * 2u);
        snprintf(pbuf, sizeof(pbuf), "%s/svd_u.bin", dump_dir); write_bin(pbuf, h_u, (size_t)SN * (size_t)SR);
        snprintf(pbuf, sizeof(pbuf), "%s/svd_usc.bin", dump_dir); write_bin(pbuf, h_usc, (size_t)SN * 4u);
        snprintf(pbuf, sizeof(pbuf), "%s/svd_v.bin", dump_dir); write_bin(pbuf, h_v, (size_t)SR * (size_t)SK);
        snprintf(pbuf, sizeof(pbuf), "%s/svd_vsc.bin", dump_dir); write_bin(pbuf, h_vsc, (size_t)SR * 4u);

        free(h_w); free(h_v); free(h_vsc); free(h_u); free(h_usc); free(h_i4); free(h_i4sc);
        cg_runtime_free(ctx, d_st); cg_runtime_free(ctx, d_scr);
        cg_runtime_free(ctx, d_vsc); cg_runtime_free(ctx, d_usc);
        cg_runtime_free(ctx, d_v); cg_runtime_free(ctx, d_u);
        cg_runtime_free(ctx, d_wsc); cg_runtime_free(ctx, d_wdst); cg_runtime_free(ctx, d_wsrc);
    }

    /* Part D (Audit #7): lossless repack 150->149, 2-slab idemp 23->23, idemp 20/100(planar)/211, peel 211->20 w/ aux */
    {
        uint64_t d_scr = 0u;
        assert(cg_runtime_alloc(ctx, 4u * 1024u * 1024u, &d_scr) == 0);
        uint64_t d_a = 0u, d_asc = 0u, d_aaux = 0u, d_b = 0u, d_bsc = 0u, d_baux = 0u;
        assert(cg_runtime_alloc(ctx, (uint64_t)N * (uint64_t)K * 2u, &d_a) == 0);
        assert(cg_runtime_alloc(ctx, g32 * 4u, &d_asc) == 0);
        assert(cg_runtime_alloc(ctx, (uint64_t)N * (uint64_t)(K / 2), &d_aaux) == 0);
        assert(cg_runtime_alloc(ctx, (uint64_t)N * (uint64_t)K * 2u, &d_b) == 0);
        assert(cg_runtime_alloc(ctx, g32 * 4u, &d_bsc) == 0);
        assert(cg_runtime_alloc(ctx, (uint64_t)N * (uint64_t)(K / 2), &d_baux) == 0);

        CgWeightDesc w_f32; memset(&w_f32, 0, sizeof(w_f32));
        w_f32.struct_size = (uint32_t)sizeof(w_f32); w_f32.abi_version = CG_CODEC_ABI_VERSION;
        w_f32.codec_id = cid_fp32; w_f32.n_rows = N; w_f32.k_cols = K; w_f32.data_ptr = d_src;

        /* D1: plain8_g512 (150) -> plain8_g32 (149) exact lossless repack */
        uint32_t c150 = cg_codec_from_name("plain8_g512"), c149 = cg_codec_from_name("plain8_g32");
        CgWeightDesc w150 = w_f32, w149 = w_f32;
        w150.codec_id = c150; w150.data_ptr = d_a; w150.scales_ptr = d_asc;
        w149.codec_id = c149; w149.data_ptr = d_b; w149.scales_ptr = d_bsc;
        CgRequantDesc rd; memset(&rd, 0, sizeof(rd));
        rd.struct_size = (uint32_t)sizeof(rd); rd.abi_version = CG_CODEC_ABI_VERSION;
        rd.src_codec_id = cid_fp32; rd.dst_codec_id = c150; rd.n_rows = N; rd.k_cols = K; rd.slab_rows = N;
        rd.flags = CG_REQUANT_DATA_FREE_NO_HESSIAN | CG_REQUANT_ALLOW_LOSSY;
        assert(cg_requant_slab(ctx, &rd, &w_f32, &w150, NULL, 0, N, d_scr, 4u << 20, NULL, stream) == CG_ERR_OK);
        assert(cg_runtime_memset_zero(ctx, d_bsc, g32 * 4u) == 0);
        rd.src_codec_id = c150; rd.dst_codec_id = c149; rd.flags = CG_REQUANT_DATA_FREE_NO_HESSIAN | CG_REQUANT_INLINE_STATS;
        CgRequantStats st; memset(&st, 0, sizeof(st)); st.struct_size = (uint32_t)sizeof(st); st.abi_version = CG_CODEC_ABI_VERSION;
        assert(cg_requant_slab(ctx, &rd, &w150, &w149, NULL, 0, N, d_scr, 4u << 20, &st, stream) == CG_ERR_OK);
        if (!(st.cos_sim >= 0.99999f && st.sqnr_db >= 100.0f)) { fprintf(stderr, "FAIL D1 150->149 cos=%.6f sqnr=%.2f\n", st.cos_sim, st.sqnr_db); return 31; }

        /* D2: 4-slab streaming idempotent bf16_tca_tbe (23) -> 23 */
        uint32_t c23 = cg_codec_from_name("bf16_tca_tbe");
        CgWeightDesc w23a = w_f32, w23b = w_f32;
        w23a.codec_id = c23; w23a.data_ptr = d_a;
        w23b.codec_id = c23; w23b.data_ptr = d_b;
        rd.src_codec_id = cid_fp32; rd.dst_codec_id = c23; rd.slab_rows = 16; rd.flags = CG_REQUANT_DATA_FREE_NO_HESSIAN | CG_REQUANT_ALLOW_LOSSY;
        for (int off = 0; off < N; off += 16) {
            int32_t prc = cg_requant_slab(ctx, &rd, &w_f32, &w23a, NULL, off, 16, d_scr, 4u << 20, NULL, stream);
            if (prc != CG_ERR_OK) { fprintf(stderr, "FAIL D2 prep off=%d rc=%d err=%s\n", off, prc, cg_last_error_str(ctx)); return 32; }
        }
        assert(cg_runtime_stream_sync(ctx, stream) == 0);
        assert(cg_runtime_memset_zero(ctx, d_b, (uint64_t)N * (uint64_t)K * 2u) == 0);
        rd.src_codec_id = c23; rd.dst_codec_id = c23; rd.flags = CG_REQUANT_DATA_FREE_NO_HESSIAN | CG_REQUANT_INLINE_STATS;
        for (int off = 0; off < N; off += 16) {
            int32_t drc = cg_requant_slab(ctx, &rd, &w23a, &w23b, NULL, off, 16, d_scr, 4u << 20, &st, stream);
            if (drc != CG_ERR_OK) { fprintf(stderr, "FAIL D2 23->23 off=%d rc=%d err=%s\n", off, drc, cg_last_error_str(ctx)); return 32; }
            if (!(st.cos_sim >= 0.99999f && st.sqnr_db >= 100.0f)) { fprintf(stderr, "FAIL D2 23->23 off=%d cos=%.6f sqnr=%.2f\n", off, st.cos_sim, st.sqnr_db); return 32; }
        }

        /* D3: idempotent asymmetric int4_g128 (20) -> 20 with PRESERVE_SCALE_ZP */
        uint32_t c20 = cg_codec_from_name("int4_g128");
        CgWeightDesc w20a = w_f32, w20b = w_f32;
        w20a.codec_id = c20; w20a.data_ptr = d_a; w20a.scales_ptr = d_asc; w20a.aux_ptr = d_aaux;
        w20b.codec_id = c20; w20b.data_ptr = d_b; w20b.scales_ptr = d_bsc; w20b.aux_ptr = d_baux;
        rd.src_codec_id = cid_fp32; rd.dst_codec_id = c20; rd.slab_rows = N;
        rd.flags = CG_REQUANT_DATA_FREE_NO_HESSIAN | CG_REQUANT_ALLOW_LOSSY | CG_REQUANT_PRESERVE_SCALE_ZP;
        assert(cg_requant_slab(ctx, &rd, &w_f32, &w20a, NULL, 0, N, d_scr, 4u << 20, NULL, stream) == CG_ERR_OK);
        assert(cg_runtime_memset_zero(ctx, d_bsc, g32 * 4u) == 0);
        assert(cg_runtime_memset_zero(ctx, d_baux, (uint64_t)N * (uint64_t)(K / 2)) == 0);
        rd.src_codec_id = c20; rd.dst_codec_id = c20;
        rd.flags = CG_REQUANT_DATA_FREE_NO_HESSIAN | CG_REQUANT_PRESERVE_SCALE_ZP | CG_REQUANT_INLINE_STATS;
        assert(cg_requant_slab(ctx, &rd, &w20a, &w20b, NULL, 0, N, d_scr, 4u << 20, &st, stream) == CG_ERR_OK);
        if (!(st.cos_sim >= 0.99999f && st.sqnr_db >= 100.0f)) { fprintf(stderr, "FAIL D3 20->20 cos=%.6f sqnr=%.2f\n", st.cos_sim, st.sqnr_db); return 33; }

        /* D4: exact-size planar q4_0 (100) -> 100 (proves 16B/blk, NOT 18B/blk OOB!) */
        uint32_t c100 = cg_codec_from_name("q4_0");
        uint64_t d_q4a = 0u, d_q4b = 0u, d_q4sa = 0u, d_q4sb = 0u;
        assert(cg_runtime_alloc(ctx, g32 * 16u, &d_q4a) == 0);
        assert(cg_runtime_alloc(ctx, g32 * 16u, &d_q4b) == 0);
        assert(cg_runtime_alloc(ctx, g32 * 2u, &d_q4sa) == 0);
        assert(cg_runtime_alloc(ctx, g32 * 2u, &d_q4sb) == 0);
        CgWeightDesc wq4a = w_f32, wq4b = w_f32;
        wq4a.codec_id = c100; wq4a.data_ptr = d_q4a; wq4a.scales_ptr = d_q4sa;
        wq4b.codec_id = c100; wq4b.data_ptr = d_q4b; wq4b.scales_ptr = d_q4sb;
        rd.src_codec_id = cid_fp32; rd.dst_codec_id = c100; rd.flags = CG_REQUANT_DATA_FREE_NO_HESSIAN | CG_REQUANT_ALLOW_LOSSY;
        assert(cg_requant_slab(ctx, &rd, &w_f32, &wq4a, NULL, 0, N, d_scr, 4u << 20, NULL, stream) == CG_ERR_OK);
        rd.src_codec_id = c100; rd.dst_codec_id = c100; rd.flags = CG_REQUANT_DATA_FREE_NO_HESSIAN | CG_REQUANT_INLINE_STATS;
        assert(cg_requant_slab(ctx, &rd, &wq4a, &wq4b, NULL, 0, N, d_scr, 4u << 20, &st, stream) == CG_ERR_OK);
        if (!(st.cos_sim >= 0.99999f && st.sqnr_db >= 100.0f)) { fprintf(stderr, "FAIL D4 planar q4_0->q4_0 cos=%.6f sqnr=%.2f\n", st.cos_sim, st.sqnr_db); return 34; }
        cg_runtime_free(ctx, d_q4sb); cg_runtime_free(ctx, d_q4sa); cg_runtime_free(ctx, d_q4b); cg_runtime_free(ctx, d_q4a);

        /* D5: idempotent int7_g128_peel (211) -> 211 (both lo2+lo1 planes) AND peel 211->20 with non-null aux (both flags) */
        uint32_t c211 = cg_codec_from_name("int7_g128_peel");
        CgWeightDesc w211a = w_f32, w211b = w_f32;
        w211a.codec_id = c211; w211a.data_ptr = d_a; w211a.scales_ptr = d_asc; w211a.aux_ptr = d_aaux;
        w211b.codec_id = c211; w211b.data_ptr = d_b; w211b.scales_ptr = d_bsc; w211b.aux_ptr = d_baux;
        rd.src_codec_id = cid_fp32; rd.dst_codec_id = c211; rd.flags = CG_REQUANT_DATA_FREE_NO_HESSIAN | CG_REQUANT_ALLOW_LOSSY;
        assert(cg_requant_slab(ctx, &rd, &w_f32, &w211a, NULL, 0, N, d_scr, 4u << 20, NULL, stream) == CG_ERR_OK);
        assert(cg_runtime_memset_zero(ctx, d_baux, (uint64_t)N * (uint64_t)(K / 2)) == 0);
        rd.src_codec_id = c211; rd.dst_codec_id = c211; rd.flags = CG_REQUANT_DATA_FREE_NO_HESSIAN | CG_REQUANT_INLINE_STATS;
        assert(cg_requant_slab(ctx, &rd, &w211a, &w211b, NULL, 0, N, d_scr, 4u << 20, &st, stream) == CG_ERR_OK);
        if (!(st.cos_sim >= 0.99999f && st.sqnr_db >= 100.0f)) { fprintf(stderr, "FAIL D5a 211->211 cos=%.6f sqnr=%.2f\n", st.cos_sim, st.sqnr_db); return 35; }
        /* Peel 211 -> 20 with non-null dst_aux_ptr WITHOUT PRESERVE_SCALE_ZP and WITH PRESERVE_SCALE_ZP */
        rd.src_codec_id = c211; rd.dst_codec_id = c20;
        rd.flags = CG_REQUANT_DATA_FREE_NO_HESSIAN | CG_REQUANT_INLINE_STATS;
        assert(cg_requant_slab(ctx, &rd, &w211a, &w20b, NULL, 0, N, d_scr, 4u << 20, &st, stream) == CG_ERR_OK);
        if (!(st.cos_sim >= 0.985f && st.sqnr_db >= 16.0f)) { fprintf(stderr, "FAIL D5b 211->20 (no preserve) cos=%.6f sqnr=%.2f\n", st.cos_sim, st.sqnr_db); return 36; }
        rd.flags = CG_REQUANT_DATA_FREE_NO_HESSIAN | CG_REQUANT_PRESERVE_SCALE_ZP | CG_REQUANT_INLINE_STATS;
        assert(cg_requant_slab(ctx, &rd, &w211a, &w20b, NULL, 0, N, d_scr, 4u << 20, &st, stream) == CG_ERR_OK);
        if (!(st.cos_sim >= 0.985f && st.sqnr_db >= 16.0f)) { fprintf(stderr, "FAIL D5c 211->20 (preserve) cos=%.6f sqnr=%.2f\n", st.cos_sim, st.sqnr_db); return 37; }

        cg_runtime_free(ctx, d_baux); cg_runtime_free(ctx, d_bsc); cg_runtime_free(ctx, d_b);
        cg_runtime_free(ctx, d_aaux); cg_runtime_free(ctx, d_asc); cg_runtime_free(ctx, d_a);
        cg_runtime_free(ctx, d_scr);
    }

    cg_runtime_free(ctx, d_src);
    free(h_src);
    cg_runtime_stream_destroy(ctx, stream);
    cg_runtime_close(ctx);
    printf("LIVE_REQUANT_23CODEC_SVD_OK\n");
    return 0;
}
"""

_LIVE_INF_PROBE_C = r"""
#include "cg_codec_abi.h"
#include "cg_pipeline_api.h"
#include "cg_runtime_loader.h"

#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint64_t splitmix64(uint64_t* s) {
    uint64_t z = (*s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static uint16_t f32_to_f16(float f) {
    uint32_t x = 0u;
    memcpy(&x, &f, 4u);
    uint32_t sign = (x >> 16u) & 0x8000u;
    int32_t exp = (int32_t)((x >> 23u) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7BFFu);
    return (uint16_t)(sign | ((uint32_t)exp << 10u) | (mant >> 13u));
}

static float f16_to_f32(uint16_t h) {
    uint32_t s = (uint32_t)(h & 0x8000u) << 16u;
    uint32_t e = (uint32_t)(h >> 10u) & 0x1Fu;
    uint32_t m = (uint32_t)(h & 0x03FFu);
    uint32_t f = 0u;
    if (e == 0u) {
        if (m == 0u) f = s;
        else {
            float v = (float)m * (1.0f / 16777216.0f);
            return (s != 0u) ? -v : v;
        }
    } else if (e == 31u) {
        f = s | 0x7F800000u | (m << 13u);
    } else {
        f = s | ((e + 112u) << 23u) | (m << 13u);
    }
    float out = 0.0f;
    memcpy(&out, &f, 4u);
    return out;
}

static float ue8m7_to_f32(uint16_t u) {
    uint32_t bits = ((uint32_t)(u & 0x7FFFu)) << 16u;
    float out = 0.0f;
    memcpy(&out, &bits, 4u);
    return out;
}

static void read_bin(const char* path, void* buf, size_t n) {
    FILE* f = fopen(path, "rb");
    assert(f != NULL);
    assert(fread(buf, 1u, n, f) == n);
    fclose(f);
}

static double cosine_f64(const float* a, const float* b, int n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (int i = 0; i < n; ++i) {
        dot += (double)a[i] * (double)b[i];
        na += (double)a[i] * (double)a[i];
        nb += (double)b[i] * (double)b[i];
    }
    return (na > 0.0 && nb > 0.0) ? (dot / sqrt(na * nb)) : 0.0;
}

int main(int argc, char** argv) {
    assert(argc >= 3);
    const char* bundle_dir = argv[1];
    const char* dump_dir = argv[2];

    CgRuntimeCtx* ctx = NULL;
    assert(cg_runtime_open(0, bundle_dir, NULL, &ctx) == 0);
    void* stream = NULL;
    assert(cg_runtime_stream_create(ctx, &stream) == 0);

    /* 1. BUG-6.9: autotune cache rejects truncated JSON and accepts whitespace before ':' */
    {
        char bad_json[512], good_json[512];
        snprintf(bad_json, sizeof(bad_json), "%s/bad_cache.json", dump_dir);
        snprintf(good_json, sizeof(good_json), "%s/good_cache.json", dump_dir);
        FILE* f1 = fopen(bad_json, "w"); assert(f1);
        fputs("{\"kind\":\"cg_autotune_cache_v1\",\"entries\":{\"k\":{\"rung\":\"r2b_ada\"", f1);
        fclose(f1);
        assert(cg_runtime_load_autotune_cache(ctx, bad_json) < 0);

        const char* rsha = cg_runtime_role_table_sha256(ctx, "proj");
        const char* rsym = NULL;
        assert(rsha != NULL && cg_runtime_select_variant(ctx, "proj", 4, 128, 512, &rsym) == 0 && rsym != NULL);
        FILE* f2 = fopen(good_json, "w"); assert(f2);
        fprintf(
            f2,
            "{\"kind\" : \"cg_autotune_cache_v1\", \"entries\" : {\"e0\" : "
            "{\"rung\" : \"r2b_ada\", \"role\" : \"proj\", \"table_sha256\" : \"%s\", "
            "\"shape_key\" : \"m4_n128_k512\", \"winner_symbol\" : \"%s\"}}}",
            rsha, rsym
        );
        fclose(f2);
        assert(cg_runtime_load_autotune_cache(ctx, good_json) == 1);
    }

    /* 2. BUG-6.4: End-to-end SVD int4_g128 produced by probe_req -> cg_linear_exec (GPU) + cg_linear_exec_host (CPU) */
    {
        const int32_t M = 4, N = 128, K = 512, R = 16;
        float* h_wref = (float*)malloc((size_t)N * (size_t)K * 4u);
        uint8_t* h_i4 = (uint8_t*)malloc((size_t)N * (size_t)(K / 2));
        uint16_t* h_sc = (uint16_t*)malloc((size_t)N * (size_t)(K / 128) * 2u);
        int8_t* h_u = (int8_t*)malloc((size_t)N * (size_t)R);
        float* h_usc = (float*)malloc((size_t)N * 4u);
        int8_t* h_v = (int8_t*)malloc((size_t)R * (size_t)K);
        float* h_vsc = (float*)malloc((size_t)R * 4u);
        char pbuf[512];
        snprintf(pbuf, sizeof(pbuf), "%s/w_ref.bin", dump_dir); read_bin(pbuf, h_wref, (size_t)N * (size_t)K * 4u);
        snprintf(pbuf, sizeof(pbuf), "%s/w_i4.bin", dump_dir);  read_bin(pbuf, h_i4, (size_t)N * (size_t)(K / 2));
        snprintf(pbuf, sizeof(pbuf), "%s/w_sc.bin", dump_dir);  read_bin(pbuf, h_sc, (size_t)N * (size_t)(K / 128) * 2u);
        snprintf(pbuf, sizeof(pbuf), "%s/svd_u.bin", dump_dir); read_bin(pbuf, h_u, (size_t)N * (size_t)R);
        snprintf(pbuf, sizeof(pbuf), "%s/svd_usc.bin", dump_dir); read_bin(pbuf, h_usc, (size_t)N * 4u);
        snprintf(pbuf, sizeof(pbuf), "%s/svd_v.bin", dump_dir); read_bin(pbuf, h_v, (size_t)R * (size_t)K);
        snprintf(pbuf, sizeof(pbuf), "%s/svd_vsc.bin", dump_dir); read_bin(pbuf, h_vsc, (size_t)R * 4u);

        int8_t* h_x = (int8_t*)malloc((size_t)M * (size_t)K);
        float* h_xsc = (float*)malloc((size_t)M * 4u);
        int32_t* h_xsum = (int32_t*)malloc((size_t)M * 4u);
        uint64_t rng = 0xCAFEBABE1234ULL;
        for (int m = 0; m < M; ++m) {
            h_xsc[m] = 0.02f + 0.005f * (float)m;
            int32_t rs = 0;
            for (int c = 0; c < K; ++c) {
                int8_t v = (int8_t)((int)(splitmix64(&rng) % 201u) - 100);
                h_x[m * K + c] = v;
                rs += (int32_t)v;
            }
            h_xsum[m] = rs;
        }
        float* h_ref = (float*)calloc((size_t)M * (size_t)N, sizeof(float));
        for (int m = 0; m < M; ++m) {
            for (int n = 0; n < N; ++n) {
                double acc = 0.0;
                for (int c = 0; c < K; ++c) acc += ((double)h_x[m * K + c] * (double)h_xsc[m]) * (double)h_wref[n * K + c];
                h_ref[m * N + n] = (float)acc;
            }
        }

        uint64_t d_x = 0u, d_xsc = 0u, d_xsum = 0u, d_w = 0u, d_wsc = 0u, d_u = 0u, d_usc = 0u, d_v = 0u, d_vsc = 0u;
        uint64_t d_yq = 0u, d_ysc = 0u, d_scr = 0u;
        assert(cg_runtime_alloc(ctx, (uint64_t)M * (uint64_t)K, &d_x) == 0);
        assert(cg_runtime_alloc(ctx, (uint64_t)M * 4u, &d_xsc) == 0);
        assert(cg_runtime_alloc(ctx, (uint64_t)M * 4u, &d_xsum) == 0);
        assert(cg_runtime_alloc(ctx, (uint64_t)N * (uint64_t)(K / 2), &d_w) == 0);
        assert(cg_runtime_alloc(ctx, (uint64_t)N * (uint64_t)(K / 128) * 2u, &d_wsc) == 0);
        assert(cg_runtime_alloc(ctx, (uint64_t)N * (uint64_t)R, &d_u) == 0);
        assert(cg_runtime_alloc(ctx, (uint64_t)N * 4u, &d_usc) == 0);
        assert(cg_runtime_alloc(ctx, (uint64_t)R * (uint64_t)K, &d_v) == 0);
        assert(cg_runtime_alloc(ctx, (uint64_t)R * 4u, &d_vsc) == 0);
        assert(cg_runtime_alloc(ctx, (uint64_t)M * (uint64_t)N, &d_yq) == 0);
        assert(cg_runtime_alloc(ctx, (uint64_t)M * (uint64_t)(N / 128) * 2u, &d_ysc) == 0);
        assert(cg_runtime_alloc(ctx, 1u << 20, &d_scr) == 0);

        assert(cg_runtime_memcpy_h2d(ctx, d_x, h_x, (uint64_t)M * (uint64_t)K) == 0);
        assert(cg_runtime_memcpy_h2d(ctx, d_xsc, h_xsc, (uint64_t)M * 4u) == 0);
        assert(cg_runtime_memcpy_h2d(ctx, d_xsum, h_xsum, (uint64_t)M * 4u) == 0);
        assert(cg_runtime_memcpy_h2d(ctx, d_w, h_i4, (uint64_t)N * (uint64_t)(K / 2)) == 0);
        assert(cg_runtime_memcpy_h2d(ctx, d_wsc, h_sc, (uint64_t)N * (uint64_t)(K / 128) * 2u) == 0);
        assert(cg_runtime_memcpy_h2d(ctx, d_u, h_u, (uint64_t)N * (uint64_t)R) == 0);
        assert(cg_runtime_memcpy_h2d(ctx, d_usc, h_usc, (uint64_t)N * 4u) == 0);
        assert(cg_runtime_memcpy_h2d(ctx, d_v, h_v, (uint64_t)R * (uint64_t)K) == 0);
        assert(cg_runtime_memcpy_h2d(ctx, d_vsc, h_vsc, (uint64_t)R * 4u) == 0);

        uint32_t c_i4 = cg_codec_from_name("int4_g128");
        CgActDesc ax; memset(&ax, 0, sizeof(ax));
        ax.struct_size = (uint32_t)sizeof(ax); ax.abi_version = CG_CODEC_ABI_VERSION;
        ax.dtype_id = CG_DTYPE_I8_ROW_F32; ax.m_tokens = M; ax.dim = K;
        ax.data_ptr = d_x; ax.scales_ptr = d_xsc; ax.row_sum_ptr = d_xsum;

        CgWeightDesc wd; memset(&wd, 0, sizeof(wd));
        wd.struct_size = (uint32_t)sizeof(wd); wd.abi_version = CG_CODEC_ABI_VERSION;
        wd.codec_id = c_i4; wd.scale_fmt = CG_SCALE_FMT_F16;
        wd.n_rows = N; wd.k_cols = K; wd.group_size = 128; wd.svd_rank = R;
        wd.data_ptr = d_w; wd.scales_ptr = d_wsc;
        wd.svd_u_ptr = d_u; wd.svd_u_scales_ptr = d_usc;
        wd.svd_v_ptr = d_v; wd.svd_v_scales_ptr = d_vsc;

        CgActDesc ay; memset(&ay, 0, sizeof(ay));
        ay.struct_size = (uint32_t)sizeof(ay); ay.abi_version = CG_CODEC_ABI_VERSION;
        ay.dtype_id = CG_DTYPE_I8_UE8M7; ay.m_tokens = M; ay.dim = N;
        ay.data_ptr = d_yq; ay.scales_ptr = d_ysc;

        int32_t rc = cg_linear_exec(ctx, &ax, &wd, NULL, &ay, d_scr, 1u << 20, NULL, stream);
        if (rc != CG_ERR_OK) {
            fprintf(stderr, "FAIL SVD cg_linear_exec rc=%d err=%s\n", rc, cg_last_error_str(ctx));
            return 10;
        }
        assert(cg_runtime_stream_sync(ctx, stream) == 0);

        /* BUG-6.9: NaN mix_scale must fail closed in cg_linear_exec before any kernel launch */
        CgLinearOpts nan_opts;
        memset(&nan_opts, 0, sizeof(nan_opts));
        nan_opts.struct_size = (uint32_t)sizeof(nan_opts);
        nan_opts.abi_version = CG_CODEC_ABI_VERSION;
        nan_opts.mix_scale = NAN;
        assert(cg_linear_exec(ctx, &ax, &wd, NULL, &ay, d_scr, 1u << 20, &nan_opts, stream) == CG_ERR_INVALID_ARG);

        int8_t* h_yq = (int8_t*)malloc((size_t)M * (size_t)N);
        uint16_t* h_ysc = (uint16_t*)malloc((size_t)M * (size_t)(N / 128) * 2u);
        assert(cg_runtime_memcpy_d2h(ctx, h_yq, d_yq, (uint64_t)M * (uint64_t)N) == 0);
        assert(cg_runtime_memcpy_d2h(ctx, h_ysc, d_ysc, (uint64_t)M * (size_t)(N / 128) * 2u) == 0);
        float* h_ygpu = (float*)malloc((size_t)M * (size_t)N * 4u);
        for (int m = 0; m < M; ++m) {
            for (int n = 0; n < N; ++n) {
                h_ygpu[m * N + n] = (float)h_yq[m * N + n] * ue8m7_to_f32(h_ysc[m * (N / 128) + (n >> 7)]);
            }
        }
        double cos_gpu = cosine_f64(h_ygpu, h_ref, M * N);
        if (cos_gpu < 0.990) {
            fprintf(stderr, "FAIL SVD GPU cos=%.6f\n", cos_gpu);
            return 11;
        }

        /* CPU host fallback on the exact same requant-produced buffers */
        float* h_ycpu = (float*)calloc((size_t)M * (size_t)N, sizeof(float));
        CgActDesc hx = ax, hy = ay;
        hx.data_ptr = (uint64_t)(uintptr_t)h_x; hx.scales_ptr = (uint64_t)(uintptr_t)h_xsc; hx.row_sum_ptr = (uint64_t)(uintptr_t)h_xsum;
        hy.dtype_id = CG_DTYPE_FP32; hy.data_ptr = (uint64_t)(uintptr_t)h_ycpu; hy.scales_ptr = 0u;
        CgWeightDesc hw = wd;
        hw.data_ptr = (uint64_t)(uintptr_t)h_i4; hw.scales_ptr = (uint64_t)(uintptr_t)h_sc;
        hw.svd_u_ptr = (uint64_t)(uintptr_t)h_u; hw.svd_u_scales_ptr = (uint64_t)(uintptr_t)h_usc;
        hw.svd_v_ptr = (uint64_t)(uintptr_t)h_v; hw.svd_v_scales_ptr = (uint64_t)(uintptr_t)h_vsc;
        assert(cg_linear_exec_host(&hx, &hw, NULL, &hy, NULL) == CG_ERR_OK);
        double cos_cpu_gpu = cosine_f64(h_ycpu, h_ygpu, M * N);
        if (cos_cpu_gpu < 0.995) {
            fprintf(stderr, "FAIL SVD CPU vs GPU cos=%.6f\n", cos_cpu_gpu);
            return 12;
        }
        /* Audit #8 (BUG-8.2): CPU vs GPU parity with svd_rank > 0 AND mix_scale = 0.5f
         * (must compute W_q*X + 0.5f * U(V^T X), NOT 0.5f * (W_q*X + U(V^T X))). */
        CgLinearOpts mix_opts;
        memset(&mix_opts, 0, sizeof(mix_opts));
        mix_opts.struct_size = (uint32_t)sizeof(mix_opts);
        mix_opts.abi_version = CG_CODEC_ABI_VERSION;
        mix_opts.mix_scale = 0.5f;
        assert(cg_linear_exec(ctx, &ax, &wd, NULL, &ay, d_scr, 1u << 20, &mix_opts, stream) == CG_ERR_OK);
        assert(cg_runtime_stream_sync(ctx, stream) == 0);
        assert(cg_runtime_memcpy_d2h(ctx, h_yq, d_yq, (uint64_t)M * (uint64_t)N) == 0);
        assert(cg_runtime_memcpy_d2h(ctx, h_ysc, d_ysc, (uint64_t)M * (size_t)(N / 128) * 2u) == 0);
        for (int m = 0; m < M; ++m) {
            for (int n = 0; n < N; ++n) {
                h_ygpu[m * N + n] = (float)h_yq[m * N + n] * ue8m7_to_f32(h_ysc[m * (N / 128) + (n >> 7)]);
            }
        }
        assert(cg_linear_exec_host(&hx, &hw, NULL, &hy, &mix_opts) == CG_ERR_OK);
        double cos_mix = cosine_f64(h_ycpu, h_ygpu, M * N);
        double n_cpu = 0.0, n_gpu = 0.0;
        for (int i = 0; i < M * N; ++i) {
            n_cpu += (double)h_ycpu[i] * (double)h_ycpu[i];
            n_gpu += (double)h_ygpu[i] * (double)h_ygpu[i];
        }
        double ratio = (n_gpu > 0.0) ? sqrt(n_cpu / n_gpu) : 0.0;
        if (cos_mix < 0.995 || fabs(ratio - 1.0) > 0.05) {
            fprintf(stderr, "FAIL SVD mix=0.5 CPU vs GPU cos=%.6f norm_ratio=%.6f\n", cos_mix, ratio);
            return 13;
        }

        free(h_ycpu); free(h_ygpu); free(h_ysc); free(h_yq); free(h_ref);
        free(h_xsum); free(h_xsc); free(h_x);
        free(h_vsc); free(h_v); free(h_usc); free(h_u); free(h_sc); free(h_i4); free(h_wref);
        cg_runtime_free(ctx, d_scr); cg_runtime_free(ctx, d_ysc); cg_runtime_free(ctx, d_yq);
        cg_runtime_free(ctx, d_vsc); cg_runtime_free(ctx, d_v); cg_runtime_free(ctx, d_usc); cg_runtime_free(ctx, d_u);
        cg_runtime_free(ctx, d_wsc); cg_runtime_free(ctx, d_w); cg_runtime_free(ctx, d_xsum); cg_runtime_free(ctx, d_xsc); cg_runtime_free(ctx, d_x);
    }

    /* 3. BUG-6.1 & BUG-6.8: q4_1 (M=1, M=7), q2_0 (M=1, M=7) with exact M*4 row_sum_ptr AND 0u + AoS q8_0 (M=1, scales_ptr=0) */
    {
        const int32_t N = 256, K = 768;
        const int32_t Ms[2] = {1, 7};
        uint64_t rng = 0x55AA33CC77EEULL;

        /* Build valid K-major planar q4_1 weights: w_planar[K/32, N, 16B] + dm_planar[K/32, N] u32(f16 d | f16 m << 16) */
        uint8_t* h_q41 = (uint8_t*)malloc((size_t)(K / 32) * (size_t)N * 16u);
        uint32_t* h_q41_dm = (uint32_t*)malloc((size_t)(K / 32) * (size_t)N * 4u);
        for (int i = 0; i < (K / 32) * N * 16; ++i) h_q41[i] = (uint8_t)(splitmix64(&rng) & 0xFFu);
        for (int b = 0; b < (K / 32) * N; ++b) {
            uint16_t d16 = f32_to_f16(0.05f + 0.01f * (float)(b & 7));
            uint16_t m16 = f32_to_f16(-0.35f + 0.05f * (float)(b & 3));
            h_q41_dm[b] = (uint32_t)d16 | ((uint32_t)m16 << 16u);
        }

        /* Build valid K-major planar q2_0 weights: w_planar[K/64, N, 16B] + d_planar[K/64, N] u16(f16 d), (q - 1) * d */
        uint8_t* h_q20 = (uint8_t*)malloc((size_t)(K / 64) * (size_t)N * 16u);
        uint16_t* h_q20_d = (uint16_t*)malloc((size_t)(K / 64) * (size_t)N * 2u);
        for (int i = 0; i < (K / 64) * N * 16; ++i) h_q20[i] = (uint8_t)(splitmix64(&rng) & 0xFFu);
        for (int b = 0; b < (K / 64) * N; ++b) {
            h_q20_d[b] = f32_to_f16(0.12f + 0.02f * (float)(b & 7));
        }

        /* Build valid AoS q8_0 weights: N * (K/32) * 34B (half d + 32 int8 qs) */
        uint8_t* h_q80 = (uint8_t*)malloc((size_t)N * (size_t)(K / 32) * 34u);
        for (int r = 0; r < N; ++r) {
            for (int b = 0; b < K / 32; ++b) {
                uint8_t* blk = h_q80 + ((size_t)r * (size_t)(K / 32) + (size_t)b) * 34u;
                uint16_t d16 = f32_to_f16(0.015f + 0.002f * (float)((r + b) & 7));
                memcpy(blk, &d16, 2u);
                for (int j = 0; j < 32; ++j) blk[2 + j] = (uint8_t)(int8_t)((int)(splitmix64(&rng) % 201u) - 100);
            }
        }

        uint64_t d_q41 = 0u, d_q41_dm = 0u, d_q20 = 0u, d_q20_dm = 0u, d_q80 = 0u, d_scr = 0u;
        assert(cg_runtime_alloc(ctx, (uint64_t)N * (uint64_t)(K / 2), &d_q41) == 0);
        assert(cg_runtime_alloc(ctx, (uint64_t)N * (uint64_t)(K / 32) * 4u, &d_q41_dm) == 0);
        assert(cg_runtime_alloc(ctx, (uint64_t)N * (uint64_t)(K / 4), &d_q20) == 0);
        assert(cg_runtime_alloc(ctx, (uint64_t)(K / 64) * (uint64_t)N * 2u, &d_q20_dm) == 0);
        assert(cg_runtime_alloc(ctx, (uint64_t)N * (uint64_t)(K / 32) * 34u, &d_q80) == 0);
        assert(cg_runtime_alloc(ctx, 1u << 20, &d_scr) == 0);
        assert(cg_runtime_memcpy_h2d(ctx, d_q41, h_q41, (uint64_t)N * (uint64_t)(K / 2)) == 0);
        assert(cg_runtime_memcpy_h2d(ctx, d_q41_dm, h_q41_dm, (uint64_t)N * (uint64_t)(K / 32) * 4u) == 0);
        assert(cg_runtime_memcpy_h2d(ctx, d_q20, h_q20, (uint64_t)N * (uint64_t)(K / 4)) == 0);
        assert(cg_runtime_memcpy_h2d(ctx, d_q20_dm, h_q20_d, (uint64_t)(K / 64) * (uint64_t)N * 2u) == 0);
        assert(cg_runtime_memcpy_h2d(ctx, d_q80, h_q80, (uint64_t)N * (uint64_t)(K / 32) * 34u) == 0);

        for (int mi = 0; mi < 2; ++mi) {
            const int32_t M = Ms[mi];
            int8_t* h_x = (int8_t*)malloc((size_t)M * (size_t)K);
            float* h_xsc = (float*)malloc((size_t)M * 4u);
            int32_t* h_xsum = (int32_t*)malloc((size_t)M * 4u);
            for (int m = 0; m < M; ++m) {
                h_xsc[m] = 0.03f;
                int32_t rs = 0;
                for (int c = 0; c < K; ++c) {
                    int8_t v = (int8_t)((int)(splitmix64(&rng) % 201u) - 100);
                    h_x[m * K + c] = v;
                    rs += (int32_t)v;
                }
                h_xsum[m] = rs;
            }
            uint64_t d_x = 0u, d_xsc = 0u, d_xsum = 0u, d_y = 0u;
            assert(cg_runtime_alloc(ctx, (uint64_t)M * (uint64_t)K, &d_x) == 0);
            assert(cg_runtime_alloc(ctx, (uint64_t)M * 4u, &d_xsc) == 0);
            assert(cg_runtime_alloc(ctx, (uint64_t)M * 4u, &d_xsum) == 0); /* exact M*4 bytes! */
            assert(cg_runtime_alloc(ctx, (uint64_t)M * (uint64_t)N * 4u, &d_y) == 0);
            assert(cg_runtime_memcpy_h2d(ctx, d_x, h_x, (uint64_t)M * (uint64_t)K) == 0);
            assert(cg_runtime_memcpy_h2d(ctx, d_xsc, h_xsc, (uint64_t)M * 4u) == 0);
            assert(cg_runtime_memcpy_h2d(ctx, d_xsum, h_xsum, (uint64_t)M * 4u) == 0);

            CgActDesc ax, ay;
            memset(&ax, 0, sizeof(ax)); memset(&ay, 0, sizeof(ay));
            ax.struct_size = (uint32_t)sizeof(ax); ax.abi_version = CG_CODEC_ABI_VERSION;
            ax.dtype_id = CG_DTYPE_I8_ROW_F32; ax.m_tokens = M; ax.dim = K;
            ax.data_ptr = d_x; ax.scales_ptr = d_xsc; ax.row_sum_ptr = d_xsum;
            ay.struct_size = (uint32_t)sizeof(ay); ay.abi_version = CG_CODEC_ABI_VERSION;
            ay.dtype_id = CG_DTYPE_FP32; ay.m_tokens = M; ay.dim = N; ay.data_ptr = d_y;

            /* q4_1 with exact M*4 row_sum_ptr AND row_sum_ptr=0 */
            CgWeightDesc w41; memset(&w41, 0, sizeof(w41));
            w41.struct_size = (uint32_t)sizeof(w41); w41.abi_version = CG_CODEC_ABI_VERSION;
            w41.codec_id = cg_codec_from_name("q4_1"); w41.n_rows = N; w41.k_cols = K;
            w41.data_ptr = d_q41; w41.scales_ptr = d_q41_dm;
            assert(cg_linear_exec(ctx, &ax, &w41, NULL, &ay, d_scr, 1u << 20, NULL, stream) == CG_ERR_OK);
            assert(cg_runtime_stream_sync(ctx, stream) == 0);
            float* h_y = (float*)malloc((size_t)M * (size_t)N * 4u);
            float* h_ref = (float*)calloc((size_t)M * (size_t)N, sizeof(float));
            assert(cg_runtime_memcpy_d2h(ctx, h_y, d_y, (uint64_t)M * (uint64_t)N * 4u) == 0);
            for (int m = 0; m < M; ++m) {
                for (int n = 0; n < N; ++n) {
                    double acc = 0.0;
                    for (int b = 0; b < K / 32; ++b) {
                        uint32_t dm = h_q41_dm[b * N + n];
                        double sc = (double)f16_to_f32((uint16_t)(dm & 0xFFFFu));
                        double mn = (double)f16_to_f32((uint16_t)(dm >> 16u));
                        const uint8_t* blk = h_q41 + ((size_t)b * (size_t)N + (size_t)n) * 16u;
                        for (int j = 0; j < 16; ++j) {
                            uint8_t byte = blk[j];
                            double w0 = sc * (double)(byte & 0x0Fu) + mn;
                            double w1 = sc * (double)(byte >> 4u) + mn;
                            acc += w0 * ((double)h_x[m * K + b * 32 + j] * (double)h_xsc[m]);
                            acc += w1 * ((double)h_x[m * K + b * 32 + 16 + j] * (double)h_xsc[m]);
                        }
                    }
                    h_ref[m * N + n] = (float)acc;
                }
            }
            if (M > 1) {
                double c41 = cosine_f64(h_y, h_ref, M * N);
                if (c41 < 0.999) { fprintf(stderr, "FAIL q4_1 M=%d cos=%.6f\n", M, c41); return 20; }
            }
            ax.row_sum_ptr = 0u;
            assert(cg_linear_exec(ctx, &ax, &w41, NULL, &ay, d_scr, 1u << 20, NULL, stream) == CG_ERR_OK);
            assert(cg_runtime_stream_sync(ctx, stream) == 0);
            ax.row_sum_ptr = d_xsum;

            /* q2_0 with exact M*4 row_sum_ptr AND row_sum_ptr=0 */
            CgWeightDesc w20; memset(&w20, 0, sizeof(w20));
            w20.struct_size = (uint32_t)sizeof(w20); w20.abi_version = CG_CODEC_ABI_VERSION;
            w20.codec_id = cg_codec_from_name("q2_0"); w20.n_rows = N; w20.k_cols = K;
            w20.data_ptr = d_q20; w20.scales_ptr = d_q20_dm;
            assert(cg_linear_exec(ctx, &ax, &w20, NULL, &ay, d_scr, 1u << 20, NULL, stream) == CG_ERR_OK);
            assert(cg_runtime_stream_sync(ctx, stream) == 0);
            assert(cg_runtime_memcpy_d2h(ctx, h_y, d_y, (uint64_t)M * (uint64_t)N * 4u) == 0);
            for (int m = 0; m < M; ++m) {
                for (int n = 0; n < N; ++n) {
                    double acc = 0.0;
                    for (int b = 0; b < K / 64; ++b) {
                        double sc = (double)f16_to_f32(h_q20_d[b * N + n]);
                        const uint8_t* blk = h_q20 + ((size_t)b * (size_t)N + (size_t)n) * 16u;
                        for (int j = 0; j < 16; ++j) {
                            uint8_t byte = blk[j];
                            for (int q = 0; q < 4; ++q) {
                                double wv = sc * ((double)((byte >> (q * 2)) & 3u) - 1.0);
                                acc += wv * ((double)h_x[m * K + b * 64 + j * 4 + q] * (double)h_xsc[m]);
                            }
                        }
                    }
                    h_ref[m * N + n] = (float)acc;
                }
            }
            if (M > 1) {
                double c20 = cosine_f64(h_y, h_ref, M * N);
                if (c20 < 0.999) { fprintf(stderr, "FAIL q2_0 M=%d cos=%.6f\n", M, c20); return 21; }
            }
            ax.row_sum_ptr = 0u;
            assert(cg_linear_exec(ctx, &ax, &w20, NULL, &ay, d_scr, 1u << 20, NULL, stream) == CG_ERR_OK);
            assert(cg_runtime_stream_sync(ctx, stream) == 0);

            /* AoS q8_0 at M=1 with scales_ptr == 0u (BUG-6.8) */
            if (M == 1) {
                CgWeightDesc w80; memset(&w80, 0, sizeof(w80));
                w80.struct_size = (uint32_t)sizeof(w80); w80.abi_version = CG_CODEC_ABI_VERSION;
                w80.codec_id = cg_codec_from_name("q8_0"); w80.n_rows = N; w80.k_cols = K;
                w80.data_ptr = d_q80; w80.scales_ptr = 0u;
                assert(cg_linear_exec(ctx, &ax, &w80, NULL, &ay, d_scr, 1u << 20, NULL, stream) == CG_ERR_OK);
                assert(cg_runtime_stream_sync(ctx, stream) == 0);
                assert(cg_runtime_memcpy_d2h(ctx, h_y, d_y, (uint64_t)N * 4u) == 0);
                for (int n = 0; n < N; ++n) {
                    double acc = 0.0;
                    for (int b = 0; b < K / 32; ++b) {
                        const uint8_t* blk = h_q80 + ((size_t)n * (size_t)(K / 32) + (size_t)b) * 34u;
                        uint16_t d16 = 0u; memcpy(&d16, blk, 2u);
                        double sc = (double)f16_to_f32(d16);
                        for (int j = 0; j < 32; ++j) {
                            acc += (sc * (double)(int8_t)blk[2 + j]) * ((double)h_x[b * 32 + j] * (double)h_xsc[0]);
                        }
                    }
                    h_ref[n] = (float)acc;
                }
                double c80 = cosine_f64(h_y, h_ref, N);
                if (c80 < 0.999) { fprintf(stderr, "FAIL AoS q8_0 M=1 cos=%.6f\n", c80); return 22; }
            }

            free(h_ref); free(h_y); free(h_xsum); free(h_xsc); free(h_x);
            cg_runtime_free(ctx, d_y); cg_runtime_free(ctx, d_xsum); cg_runtime_free(ctx, d_xsc); cg_runtime_free(ctx, d_x);
        }

        cg_runtime_free(ctx, d_scr); cg_runtime_free(ctx, d_q80);
        cg_runtime_free(ctx, d_q20_dm); cg_runtime_free(ctx, d_q20);
        cg_runtime_free(ctx, d_q41_dm); cg_runtime_free(ctx, d_q41);
        free(h_q80); free(h_q20_d); free(h_q20); free(h_q41_dm); free(h_q41);
    }

    /* 4. Audit #7 (BUG-7.2): lm_head_screen with EXACT 4-byte x_scales (norm_quant.y_scale contract) under memcheck */
    {
        const int32_t V = 128, K = 256, NB = K / 32;
        const char* sym = NULL;
        assert(cg_runtime_select_variant(ctx, "lm_head_screen", 1, V, K, &sym) == 0 && sym != NULL);
        uint64_t rng = 0x7777AAAA12345678ULL;
        int8_t* h_w = (int8_t*)malloc((size_t)V * (size_t)K);
        uint16_t* h_ws = (uint16_t*)malloc((size_t)V * (size_t)NB * 2u);
        float* h_wb = (float*)malloc((size_t)V * 4u);
        int8_t* h_x = (int8_t*)malloc((size_t)K);
        float h_xs = 0.03f, h_seed = -1e20f;
        for (int i = 0; i < K; ++i) h_x[i] = (int8_t)((int)(splitmix64(&rng) % 19u) - 9);
        for (int v = 0; v < V; ++v) {
            h_wb[v] = 1e6f;
            for (int b = 0; b < NB; ++b) {
                h_ws[v * NB + b] = f32_to_f16(0.02f + 0.004f * (float)((v + b) & 7));
                for (int j = 0; j < 32; ++j) h_w[v * K + b * 32 + j] = (int8_t)((int)(splitmix64(&rng) % 19u) - 9);
            }
        }
        uint64_t d_w = 0u, d_ws = 0u, d_wb = 0u, d_x = 0u, d_xs = 0u, d_seed = 0u, d_val = 0u, d_idx = 0u;
        assert(cg_runtime_alloc(ctx, (uint64_t)V * (uint64_t)K, &d_w) == 0);
        assert(cg_runtime_alloc(ctx, (uint64_t)V * (uint64_t)NB * 2u, &d_ws) == 0);
        assert(cg_runtime_alloc(ctx, (uint64_t)V * 4u, &d_wb) == 0);
        assert(cg_runtime_alloc(ctx, (uint64_t)K, &d_x) == 0);
        assert(cg_runtime_alloc(ctx, 4u, &d_xs) == 0); /* EXACT 4 bytes! */
        assert(cg_runtime_alloc(ctx, 4u, &d_seed) == 0);
        assert(cg_runtime_alloc(ctx, 16u * 4u, &d_val) == 0);
        assert(cg_runtime_alloc(ctx, 16u * 4u, &d_idx) == 0);
        assert(cg_runtime_memcpy_h2d(ctx, d_w, h_w, (uint64_t)V * (uint64_t)K) == 0);
        assert(cg_runtime_memcpy_h2d(ctx, d_ws, h_ws, (uint64_t)V * (uint64_t)NB * 2u) == 0);
        assert(cg_runtime_memcpy_h2d(ctx, d_wb, h_wb, (uint64_t)V * 4u) == 0);
        assert(cg_runtime_memcpy_h2d(ctx, d_x, h_x, (uint64_t)K) == 0);
        assert(cg_runtime_memcpy_h2d(ctx, d_xs, &h_xs, 4u) == 0);
        assert(cg_runtime_memcpy_h2d(ctx, d_seed, &h_seed, 4u) == 0);
        CgArgs_lm_head_screen la; memset(&la, 0, sizeof(la));
        la.w_q_u4 = d_w; la.w_scales_f16 = d_ws; la.w_row_bound = d_wb;
        la.x_q_u4 = d_x; la.x_scales = d_xs; la.seed_best_ptr = d_seed;
        la.out_cta_val = d_val; la.out_cta_idx = d_idx;
        la.vocab_size = V; la.k_dim = K; la.x_norm = 1.0f;
        assert(cg_launch_lm_head_screen(ctx, sym, 4u, 1u, 1u, 0u, stream, &la) == 0);
        assert(cg_runtime_stream_sync(ctx, stream) == 0);
        float h_ov[4]; int32_t h_oi[4];
        assert(cg_runtime_memcpy_d2h(ctx, h_ov, d_val, 16u) == 0);
        assert(cg_runtime_memcpy_d2h(ctx, h_oi, d_idx, 16u) == 0);
        double ref_best = -1e30; int32_t ref_idx = V;
        for (int v = 0; v < V; ++v) {
            double sc = 0.0;
            for (int b = 0; b < NB; ++b) {
                double dot = 0.0;
                for (int j = 0; j < 32; ++j) dot += (double)h_w[v * K + b * 32 + j] * (double)h_x[b * 32 + j];
                sc += dot * (double)f16_to_f32(h_ws[v * NB + b]);
            }
            sc *= (double)h_xs;
            if (sc > ref_best) { ref_best = sc; ref_idx = v; }
        }
        float gpu_best = -1e30f; int32_t gpu_idx = V;
        for (int g = 0; g < 4; ++g) {
            if (h_ov[g] > gpu_best || (h_ov[g] == gpu_best && h_oi[g] < gpu_idx)) {
                gpu_best = h_ov[g]; gpu_idx = h_oi[g];
            }
        }
        if (gpu_idx != ref_idx || fabs((double)gpu_best - ref_best) > 1e-4) {
            fprintf(stderr, "FAIL lm_head_screen exact4B: gpu=(%d,%.6f) ref=(%d,%.6f)\n", gpu_idx, gpu_best, ref_idx, ref_best);
            return 38;
        }
        cg_runtime_free(ctx, d_idx); cg_runtime_free(ctx, d_val); cg_runtime_free(ctx, d_seed); cg_runtime_free(ctx, d_xs);
        cg_runtime_free(ctx, d_x); cg_runtime_free(ctx, d_wb); cg_runtime_free(ctx, d_ws); cg_runtime_free(ctx, d_w);
        free(h_x); free(h_wb); free(h_ws); free(h_w);
    }

    cg_runtime_stream_destroy(ctx, stream);
    cg_runtime_close(ctx);
    printf("LIVE_INF_Q41_Q20_Q80_SVD_OK\n");
    return 0;
}
"""


class Audit6OfflineFailClosedTests(unittest.TestCase):
    EXEC_TIER = "unit"

    def test_01_weight_quants_alias_normalization_and_requant_ssot(self) -> None:
        parsed = parse_weight_quants(["mxfp4_s3", "exl3_half_mcg", "exl3_half_mul1", "q4_1_planar", "q2_0_planar"])
        self.assertEqual(
            parsed,
            ["mxfp4", "exl3_half_mcg_1p5b", "exl3_half_mul1_2p5b", "q4_1", "q2_0"],
        )
        cfg = load_codecs_cfg()
        dst_names = cfg["requant_rules"]["supported_dst_codecs"]
        self.assertEqual(len(dst_names), 23)
        exec_c = render_cg_requant_exec_c()
        self.assertNotIn("@@", exec_c)
        for name in dst_names:
            cid = int(cfg["weight_codecs"][name]["codec_id"])
            self.assertIn(f"case {cid}u:", exec_c, f"missing supported dst codec `{name}` ({cid})")

    def test_02_offline_abi_nan_slab_bounds_and_missing_role_fail_closed(self) -> None:
        cc = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
        if not cc:
            self.skipTest("No host C11 compiler found")
        with tempfile.TemporaryDirectory(prefix="cg_a6_off_") as td:
            p = Path(td)
            (p / "cg_codec_abi.h").write_text(render_cg_codec_abi_h(), encoding="utf-8")
            (p / "cg_requant_abi.h").write_text(render_cg_requant_abi_h(), encoding="utf-8")
            rt_hdr = (SKILL_DIR / "templates" / "common" / "runtime" / "cg_runtime_loader.h").read_text(encoding="utf-8")
            rt_hdr = rt_hdr.replace('#include "cg_bundle_api.h"', "typedef struct CgLiveGpuProfile CgLiveGpuProfile;")
            (p / "cg_runtime_loader.h").write_text(rt_hdr, encoding="utf-8")
            (p / "cg_codec_table.c").write_text(render_cg_codec_table_c(), encoding="utf-8")
            (p / "cg_requant_table.c").write_text(render_cg_requant_table_c(), encoding="utf-8")
            (p / "cg_requant_plan.c").write_text(render_cg_requant_plan_c(), encoding="utf-8")
            (p / "cg_requant_exec.c").write_text(render_cg_requant_exec_c(), encoding="utf-8")
            (p / "probe.c").write_text(_OFFLINE_PROBE_C, encoding="utf-8")
            exe = p / "probe"
            subprocess.run(
                [
                    cc, "-std=c11", "-Wall", "-Wextra", "-Werror", "-O2",
                    str(p / "cg_codec_table.c"),
                    str(p / "cg_requant_table.c"),
                    str(p / "cg_requant_plan.c"),
                    str(p / "cg_requant_exec.c"),
                    str(p / "probe.c"),
                    "-I", str(p), "-lm", "-o", str(exe),
                ],
                check=True,
            )
            res = subprocess.run([str(exe)], check=False, capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, f"probe failed rc={res.returncode}: {res.stderr}")
            self.assertIn("OFFLINE_AUDIT6_OK", res.stdout)


class Audit6LiveCrossLayerSanitizerTests(unittest.TestCase):
    EXEC_TIER = "e2e"

    def test_01_live_23_codec_requant_svd_and_inference_memcheck(self) -> None:
        cc = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
        san = shutil.which("compute-sanitizer")
        if not cc or not san:
            self.skipTest("host cc or compute-sanitizer not installed")
        with tempfile.TemporaryDirectory(prefix="cg_a6_live_") as td:
            root = Path(td)
            b_req = root / "b_req"
            b_inf = root / "b_inf"
            dump = root / "dump"
            dump.mkdir()

            emit_multirung_bundle(out_dir=b_req, rungs="r2b_ada", profile="requant", variants="1", verify=False)
            br_req = build_bundle(b_req, rungs="r2b_ada")
            self.assertTrue(br_req["passed"], f"requant bundle build failed: {br_req.get('failures')}")
            req_lib_dir = Path(br_req["runtime_so"]).parent

            emit_multirung_bundle(
                out_dir=b_inf,
                rungs="r2b_ada",
                profile="llm_dense",
                weight_quants=["int4_g128", "q4_1", "q2_0", "q8_0", "mxfp4_s3"],
                variants="1",
                verify=False,
            )
            br_inf = build_bundle(b_inf, rungs="r2b_ada")
            self.assertTrue(br_inf["passed"], f"llm_dense bundle build failed: {br_inf.get('failures')}")
            inf_lib_dir = Path(br_inf["runtime_so"]).parent

            p_req_c = root / "probe_req.c"
            p_req_bin = root / "probe_req"
            p_req_c.write_text(_LIVE_REQUANT_PROBE_C, encoding="utf-8")
            subprocess.run(
                [
                    cc, "-std=c11", "-Wall", "-Wextra", "-Werror", "-O2",
                    str(p_req_c),
                    "-I", str(b_req / "common"),
                    "-L", str(req_lib_dir),
                    f"-Wl,-rpath,{req_lib_dir}",
                    "-lcg_runtime", "-lm", "-o", str(p_req_bin),
                ],
                check=True,
            )
            r1 = subprocess.run(
                [san, "--tool", "memcheck", "--error-exitcode=1", str(p_req_bin), str(b_req), str(dump)],
                check=False,
                capture_output=True,
                text=True,
                env={**os.environ, "CUDA_DEVICE_ORDER": "PCI_BUS_ID"},
            )
            self.assertEqual(r1.returncode, 0, f"probe_req failed rc={r1.returncode}\nSTDOUT:\n{r1.stdout}\nSTDERR:\n{r1.stderr}")
            self.assertIn("LIVE_REQUANT_23CODEC_SVD_OK", r1.stdout)
            self.assertIn("ERROR SUMMARY: 0 errors", r1.stdout)

            p_inf_c = root / "probe_inf.c"
            p_inf_bin = root / "probe_inf"
            p_inf_c.write_text(_LIVE_INF_PROBE_C, encoding="utf-8")
            subprocess.run(
                [
                    cc, "-std=c11", "-Wall", "-Wextra", "-Werror", "-O2",
                    str(p_inf_c),
                    "-I", str(b_inf / "common"),
                    "-L", str(inf_lib_dir),
                    f"-Wl,-rpath,{inf_lib_dir}",
                    "-lcg_runtime", "-lm", "-o", str(p_inf_bin),
                ],
                check=True,
            )
            r2 = subprocess.run(
                [san, "--tool", "memcheck", "--error-exitcode=1", str(p_inf_bin), str(b_inf), str(dump)],
                check=False,
                capture_output=True,
                text=True,
                env={**os.environ, "CUDA_DEVICE_ORDER": "PCI_BUS_ID"},
            )
            self.assertEqual(r2.returncode, 0, f"probe_inf failed rc={r2.returncode}\nSTDOUT:\n{r2.stdout}\nSTDERR:\n{r2.stderr}")
            self.assertIn("LIVE_INF_Q41_Q20_Q80_SVD_OK", r2.stdout)
            self.assertIn("ERROR SUMMARY: 0 errors", r2.stdout)

    def test_02_live_vdict_dict4d_dict8d_faial_strict_cost(self) -> None:
        with tempfile.TemporaryDirectory(prefix="cg_a6_vdict_") as td:
            b_vd = Path(td) / "b_vd"
            emit_multirung_bundle(
                out_dir=b_vd,
                rungs="r2b_ada",
                profile="llm_dense",
                weight_quants=["dict4d_sym64_12b", "dict8d_1p5b"],
                variants="regime",
                verify=True,
            )
            rep = verify_bundle(b_vd, strict=True, check_fatbins=False)
            self.assertTrue(rep["passed"], f"vdict strict bundle verify failed: {rep.get('failures')}")


if __name__ == "__main__":
    unittest.main()

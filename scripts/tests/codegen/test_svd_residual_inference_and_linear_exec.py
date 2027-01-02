"""Live RTX 4060 Ti tests for Pure-INT SVDQuant/EoRA residual (`skel_svd_residual.cuh`) & `cg_linear_exec`."""
from __future__ import annotations

import json
import random
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SKILL_DIR = Path(__file__).resolve().parents[3]
SCRIPTS_DIR = SKILL_DIR / "scripts"
DIAG_PY = SCRIPTS_DIR / "gpu_diag.py"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from gpu_diag_lib.codegen_abi_gen import (  # noqa: E402
    render_cg_codec_abi_h,
    render_cg_codec_table_c,
)
from gpu_diag_lib.codegen_multirung import emit_multirung_bundle  # noqa: E402
from gpu_diag_lib.codegen_svd_residual import (  # noqa: E402
    f32_to_ue8m7_host,
    render_svd_residual_cu,
    svd_cosine_and_tail_p999,
    svd_residual_linear_fp64,
    ue8m7_to_f32_host,
)
from gpu_diag_lib.cuda_caps import probe_live_cuda_device  # noqa: E402
from gpu_diag_lib.ptxas_tool import nvcc_arch_flags  # noqa: E402

_GPU_DRIVER_CU = r"""
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define CK(c) do { cudaError_t e_ = (c); if (e_ != cudaSuccess) { \
    std::fprintf(stderr, "CUDA ERR %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); \
    std::exit(2); } } while (0)

extern "C" {
__global__ void k_svd_residual_vx_i8(
    const int8_t*, const void*, const int8_t*, const float*, int8_t*, float*, int32_t, int32_t, int32_t, int32_t
);
__global__ void k_svd_residual_uz_add_ue8m7(
    const int8_t*, const float*, const int8_t*, const float*, int8_t*, uint16_t*, int32_t, int32_t, int32_t, float
);
}

static void rd_bin(const std::string& p, void* dst, size_t nb) {
    FILE* f = std::fopen(p.c_str(), "rb");
    if (!f || std::fread(dst, 1, nb, f) != nb) { std::fprintf(stderr, "read fail: %s\n", p.c_str()); std::exit(3); }
    std::fclose(f);
}
static void wr_bin(const std::string& p, const void* src, size_t nb) {
    FILE* f = std::fopen(p.c_str(), "wb");
    if (!f || std::fwrite(src, 1, nb, f) != nb) { std::fprintf(stderr, "write fail: %s\n", p.c_str()); std::exit(3); }
    std::fclose(f);
}
template <typename T> static T* dalloc(size_t n) { T* p = nullptr; CK(cudaMalloc(&p, n * sizeof(T))); return p; }
template <typename T> static T* dload(const std::vector<T>& v) {
    T* p = dalloc<T>(v.size()); CK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); return p;
}

int main(int argc, char** argv) {
    if (argc < 11) return 5;
    std::string dir(argv[1]);
    const int32_t m_tok = std::atoi(argv[2]), n_rows = std::atoi(argv[3]), k_cols = std::atoi(argv[4]);
    const int32_t r_rank = std::atoi(argv[5]), is_ue8 = std::atoi(argv[6]);
    const float mix_sc = static_cast<float>(std::atof(argv[7]));
    const int capture_graph = std::atoi(argv[8]);
    const std::string out_q_path(argv[9]), out_sc_path(argv[10]);
    const int32_t n_gx = k_cols / 128, n_gy = (n_rows + 127) / 128;

    std::vector<int8_t> hx(static_cast<size_t>(m_tok) * k_cols), hv(static_cast<size_t>(r_rank) * k_cols);
    std::vector<int8_t> hu(static_cast<size_t>(n_rows) * r_rank), hy(static_cast<size_t>(m_tok) * n_rows);
    std::vector<float> hvsc(r_rank), husc(n_rows);
    std::vector<uint16_t> hysc(static_cast<size_t>(m_tok) * n_gy);
    rd_bin(dir + "/x.bin", hx.data(), hx.size());
    rd_bin(dir + "/v.bin", hv.data(), hv.size());
    rd_bin(dir + "/u.bin", hu.data(), hu.size());
    rd_bin(dir + "/vsc.bin", hvsc.data(), hvsc.size() * 4u);
    rd_bin(dir + "/usc.bin", husc.data(), husc.size() * 4u);
    rd_bin(dir + "/y0.bin", hy.data(), hy.size());
    rd_bin(dir + "/ysc0.bin", hysc.data(), hysc.size() * 2u);

    void* d_xsc = nullptr;
    if (is_ue8 != 0) {
        std::vector<uint16_t> hxs(static_cast<size_t>(m_tok) * n_gx);
        rd_bin(dir + "/xsc.bin", hxs.data(), hxs.size() * 2u);
        d_xsc = dload(hxs);
    } else {
        std::vector<float> hxs(m_tok);
        rd_bin(dir + "/xsc.bin", hxs.data(), hxs.size() * 4u);
        d_xsc = dload(hxs);
    }
    auto* d_x = dload(hx); auto* d_v = dload(hv); auto* d_u = dload(hu);
    auto* d_vsc = dload(hvsc); auto* d_usc = dload(husc);
    auto* d_y = dload(hy); auto* d_ysc = dload(hysc);
    auto* d_z = dalloc<int8_t>(static_cast<size_t>(m_tok) * r_rank);
    auto* d_zsc = dalloc<float>(m_tok);
    const uint32_t gx_vx = static_cast<uint32_t>((m_tok + 3) / 4);
    const uint32_t gx_uz = static_cast<uint32_t>((n_gy + 3) / 4);

    cudaStream_t st = nullptr;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    if (capture_graph == 0) {
        k_svd_residual_vx_i8<<<gx_vx, 128, 0, st>>>(d_x, d_xsc, d_v, d_vsc, d_z, d_zsc, m_tok, r_rank, k_cols, is_ue8);
        k_svd_residual_uz_add_ue8m7<<<dim3(gx_uz, m_tok, 1), 128, 0, st>>>(d_u, d_usc, d_z, d_zsc, d_y, d_ysc, m_tok, n_rows, r_rank, mix_sc);
        CK(cudaStreamSynchronize(st));
    } else {
        cudaGraph_t g = nullptr; cudaGraphExec_t ge = nullptr;
        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
        k_svd_residual_vx_i8<<<gx_vx, 128, 0, st>>>(d_x, d_xsc, d_v, d_vsc, d_z, d_zsc, m_tok, r_rank, k_cols, is_ue8);
        k_svd_residual_uz_add_ue8m7<<<dim3(gx_uz, m_tok, 1), 128, 0, st>>>(d_u, d_usc, d_z, d_zsc, d_y, d_ysc, m_tok, n_rows, r_rank, mix_sc);
        CK(cudaStreamEndCapture(st, &g));
        CK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));
        CK(cudaGraphLaunch(ge, st));
        CK(cudaStreamSynchronize(st));
        // Replay a second time from clean base y0/ysc0 to verify deterministic bit-exact replay.
        CK(cudaMemcpyAsync(d_y, hy.data(), hy.size(), cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(d_ysc, hysc.data(), hysc.size() * 2u, cudaMemcpyHostToDevice, st));
        CK(cudaGraphLaunch(ge, st));
        CK(cudaStreamSynchronize(st));
        CK(cudaGraphExecDestroy(ge));
        CK(cudaGraphDestroy(g));
    }
    CK(cudaGetLastError());
    CK(cudaMemcpy(hy.data(), d_y, hy.size(), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hysc.data(), d_ysc, hysc.size() * 2u, cudaMemcpyDeviceToHost));
    wr_bin(out_q_path, hy.data(), hy.size());
    wr_bin(out_sc_path, hysc.data(), hysc.size() * 2u);
    cudaFree(d_x); cudaFree(d_xsc); cudaFree(d_v); cudaFree(d_u);
    cudaFree(d_vsc); cudaFree(d_usc); cudaFree(d_y); cudaFree(d_ysc);
    cudaFree(d_z); cudaFree(d_zsc); cudaStreamDestroy(st);
    return 0;
}
"""

_C11_STUB_TEST = r"""
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "cg_codec_abi.h"
#include "cg_pipeline_api.h"
#include "cg_runtime_loader.h"

struct CgRuntimeCtx { int dummy; };
static char g_last_err[256];
static int g_has_svd = 1;
static int g_launch_cnt = 0;
static char g_launch_roles[8][64];
static uint32_t g_launch_gx[8];
static uint32_t g_launch_gy[8];
static uint64_t g_seen_z_i8 = 0;
static uint64_t g_seen_z_sc = 0;
static float g_seen_mix = 0.0f;
static int32_t g_seen_is_ue8 = -1;

const char* cg_last_error_str(const CgRuntimeCtx* ctx) { (void)ctx; return g_last_err; }
void cg_runtime_set_last_error(const char* msg) { snprintf(g_last_err, sizeof(g_last_err), "%s", msg ? msg : ""); }
int32_t cg_runtime_get_profile(const CgRuntimeCtx* ctx, CgLiveGpuProfile* out_prof) {
    (void)ctx; memset(out_prof, 0, sizeof(*out_prof)); out_prof->sm_count = 34; return 0;
}
int32_t cg_runtime_has_role(const CgRuntimeCtx* ctx, const char* role) {
    (void)ctx;
    if (strcmp(role, "svd_residual_vx") == 0 || strcmp(role, "svd_residual_uz_add") == 0) return g_has_svd;
    return 1;
}
int32_t cg_runtime_role_owns_symbol(const CgRuntimeCtx* ctx, const char* role, const char* symbol) {
    (void)ctx; (void)role; (void)symbol; return 1;
}
int32_t cg_runtime_symbol_launch_info(const CgRuntimeCtx* ctx, const char* sym, int32_t* t, int32_t* mc, int32_t* mr, int32_t* sm) {
    (void)ctx; (void)sym; if (t) *t = 128; if (mc) *mc = 2; if (mr) *mr = 64; if (sm) *sm = 0; return 0;
}
int32_t cg_runtime_variant_tile(const CgRuntimeCtx* ctx, const char* role, const char* sym, int32_t* bm, int32_t* bn, int32_t* bk, int32_t* sk) {
    (void)ctx; (void)role; (void)sym; if (bm) *bm = 64; if (bn) *bn = 64; if (bk) *bk = 64; if (sk) *sk = 1; return 0;
}
int32_t cg_runtime_select_variant(const CgRuntimeCtx* ctx, const char* role, int32_t m, int32_t n, int32_t k, const char** out_sym) {
    (void)ctx; (void)m; (void)n; (void)k;
    if (strcmp(role, "svd_residual_vx") == 0) *out_sym = "k_svd_residual_vx_i8";
    else if (strcmp(role, "svd_residual_uz_add") == 0) *out_sym = "k_svd_residual_uz_add_ue8m7";
    else *out_sym = "k_base_dummy";
    return 0;
}
int32_t cg_runtime_launch_role(const CgRuntimeCtx* ctx, const char* role, const char* sym,
                               uint32_t gx, uint32_t gy, uint32_t gz, uint32_t sm, void* st, void** kp) {
    (void)ctx; (void)sym; (void)gz; (void)sm; (void)st;
    assert(g_launch_cnt < 8);
    snprintf(g_launch_roles[g_launch_cnt], 64, "%s", role);
    g_launch_gx[g_launch_cnt] = gx;
    g_launch_gy[g_launch_cnt] = gy;
    if (strcmp(role, "svd_residual_vx") == 0 && kp != NULL) {
        g_seen_z_i8 = *(const uint64_t*)kp[4];
        g_seen_z_sc = *(const uint64_t*)kp[5];
        g_seen_is_ue8 = *(const int32_t*)kp[9];
    }
    if (strcmp(role, "svd_residual_uz_add") == 0 && kp != NULL) {
        g_seen_mix = *(const float*)kp[9];
    }
    g_launch_cnt += 1;
    return 0;
}

int32_t cg_runtime_graph_begin_capture(CgRuntimeCtx* ctx, void* st) { (void)ctx; (void)st; return 0; }
int32_t cg_runtime_graph_end_capture(CgRuntimeCtx* ctx, void* st, CgGraphExec** o) { (void)ctx; (void)st; if (o) *o = NULL; return 0; }
int32_t cg_runtime_graph_end_capture_raw(CgRuntimeCtx* ctx, void* st, CgGraph** o) { (void)ctx; (void)st; if (o) *o = NULL; return 0; }
int32_t cg_runtime_graph_raw_destroy(CgRuntimeCtx* ctx, CgGraph* g) { (void)ctx; (void)g; return 0; }
int32_t cg_runtime_graph_update_from_capture(CgRuntimeCtx* ctx, CgGraphExec* e, void* st, int32_t* o) { (void)ctx; (void)e; (void)st; if (o) *o = 0; return 0; }
int32_t cg_runtime_graph_destroy(CgRuntimeCtx* ctx, CgGraphExec* e) { (void)ctx; (void)e; return 0; }

static void reset_trace(void) { g_launch_cnt = 0; g_seen_z_i8 = 0; g_seen_z_sc = 0; g_seen_mix = 0.0f; g_seen_is_ue8 = -1; g_last_err[0] = '\0'; }

int main(void) {
    CgRuntimeCtx ctx = {0};
    uint32_t cid = cg_codec_from_name("int4_g128");
    assert(cid != CG_CODEC_INVALID);
    CgActDesc x, y; CgWeightDesc w; CgLinearOpts opts;
    memset(&x, 0, sizeof(x)); memset(&y, 0, sizeof(y)); memset(&w, 0, sizeof(w)); memset(&opts, 0, sizeof(opts));
    x.struct_size = sizeof(x); x.abi_version = CG_CODEC_ABI_VERSION; x.dtype_id = CG_DTYPE_I8_ROW_F32;
    x.m_tokens = 32; x.dim = 256; x.data_ptr = 0x1000u; x.scales_ptr = 0x2000u; x.row_sum_ptr = 0x3000u;
    y.struct_size = sizeof(y); y.abi_version = CG_CODEC_ABI_VERSION; y.dtype_id = CG_DTYPE_I8_UE8M7;
    y.m_tokens = 32; y.dim = 512; y.data_ptr = 0x4000u; y.scales_ptr = 0x5000u;
    w.struct_size = sizeof(w); w.abi_version = CG_CODEC_ABI_VERSION; w.codec_id = cid;
    w.n_rows = 512; w.k_cols = 256; w.data_ptr = 0x6000u; w.scales_ptr = 0x7000u;
    opts.struct_size = sizeof(opts); opts.abi_version = CG_CODEC_ABI_VERSION; opts.mix_scale = 0.75f;

    /* 1. svd_rank == 0: base only, zero SVD launches */
    reset_trace();
    assert(cg_linear_exec(&ctx, &x, &w, NULL, &y, 0u, 0u, &opts, NULL) == CG_ERR_OK);
    assert(g_launch_cnt == 1);

    /* 2. svd_rank in {16, 32, 64}: launches base -> svd_residual_vx -> svd_residual_uz_add */
    w.svd_u_ptr = 0xA000u; w.svd_v_ptr = 0xB000u; w.svd_u_scales_ptr = 0xC000u; w.svd_v_scales_ptr = 0xD000u;
    int32_t ranks[3] = {16, 32, 64};
    for (int i = 0; i < 3; ++i) {
        w.svd_rank = ranks[i];
        uint64_t req = (uint64_t)x.m_tokens * (uint64_t)w.svd_rank * 4u + 256u;
        reset_trace();
        assert(cg_linear_exec(&ctx, &x, &w, NULL, &y, 0x100000u, req, &opts, NULL) == CG_ERR_OK);
        assert(g_launch_cnt == 3);
        assert(strcmp(g_launch_roles[1], "svd_residual_vx") == 0);
        assert(strcmp(g_launch_roles[2], "svd_residual_uz_add") == 0);
        assert(g_launch_gx[1] == 8u && g_launch_gy[1] == 1u);
        assert(g_launch_gx[2] == 1u && g_launch_gy[2] == 32u);
        assert(g_seen_z_i8 == 0x100000u && (g_seen_z_sc & 255u) == 0u && g_seen_z_sc > g_seen_z_i8);
        assert(g_seen_is_ue8 == 0);
        assert(g_seen_mix == 0.75f);
    }

    /* 3. Fail-closed negatives (zero launches!) */
    w.svd_rank = -1; reset_trace();
    assert(cg_linear_exec(&ctx, &x, &w, NULL, &y, 0x100000u, 16384u, &opts, NULL) == CG_ERR_INVALID_ARG);
    assert(g_launch_cnt == 0);
    w.svd_rank = 24; reset_trace();
    assert(cg_linear_exec(&ctx, &x, &w, NULL, &y, 0x100000u, 16384u, &opts, NULL) == CG_ERR_INVALID_ARG);
    assert(g_launch_cnt == 0);
    w.svd_rank = 32; w.svd_u_ptr = 0u; reset_trace();
    assert(cg_linear_exec(&ctx, &x, &w, NULL, &y, 0x100000u, 16384u, &opts, NULL) == CG_ERR_INVALID_ARG);
    assert(g_launch_cnt == 0);
    w.svd_u_ptr = 0xA000u; w.svd_v_ptr = 0u; reset_trace();
    assert(cg_linear_exec(&ctx, &x, &w, NULL, &y, 0x100000u, 16384u, &opts, NULL) == CG_ERR_INVALID_ARG);
    assert(g_launch_cnt == 0);
    w.svd_v_ptr = 0xB000u; w.svd_u_scales_ptr = 0u; reset_trace();
    assert(cg_linear_exec(&ctx, &x, &w, NULL, &y, 0x100000u, 16384u, &opts, NULL) == CG_ERR_INVALID_ARG);
    assert(g_launch_cnt == 0);
    w.svd_u_scales_ptr = 0xC000u; w.svd_v_scales_ptr = 0u; reset_trace();
    assert(cg_linear_exec(&ctx, &x, &w, NULL, &y, 0x100000u, 16384u, &opts, NULL) == CG_ERR_INVALID_ARG);
    assert(g_launch_cnt == 0);
    w.svd_v_scales_ptr = 0xD000u; reset_trace();
    assert(cg_linear_exec(&ctx, &x, &w, NULL, &y, 0u, 16384u, &opts, NULL) == CG_ERR_INVALID_ARG);
    assert(g_launch_cnt == 0);
    reset_trace();
    assert(cg_linear_exec(&ctx, &x, &w, NULL, &y, 0x100000u, 32u * 32u * 4u + 255u, &opts, NULL) == CG_ERR_SCRATCH_TOO_SMALL);
    assert(g_launch_cnt == 0);
    y.dtype_id = CG_DTYPE_FP32; reset_trace();
    assert(cg_linear_exec(&ctx, &x, &w, NULL, &y, 0x100000u, 16384u, &opts, NULL) == CG_ERR_DTYPE_MISMATCH);
    assert(g_launch_cnt == 0);
    y.dtype_id = CG_DTYPE_I8_UE8M7; g_has_svd = 0; reset_trace();
    assert(cg_linear_exec(&ctx, &x, &w, NULL, &y, 0x100000u, 16384u, &opts, NULL) == CG_ERR_UNSUPPORTED_SM);
    assert(g_launch_cnt == 0);
    puts("C11_SVD_DISPATCH_PASS");
    return 0;
}
"""


def _quant_i8_row(vals: list[float]) -> tuple[list[int], float]:
    amax = max((abs(v) for v in vals), default=0.0)
    sc = (amax / 127.0) if amax > 0.0 else 0.0
    if sc == 0.0:
        return [0] * len(vals), 0.0
    return [max(-127, min(127, round(v / sc))) for v in vals], sc


def _make_case(
    work: Path, seed: int, m_tok: int, n_rows: int, k_cols: int, r_rank: int, is_ue8: int, spiked: bool = False,
) -> dict[str, object]:
    rng = random.Random(seed)
    n_gx, n_gy = k_cols // 128, (n_rows + 127) // 128
    x_q: list[int] = []
    x_f: list[list[float]] = []
    x_sc_bytes = bytearray()
    for _ in range(m_tok):
        raw = [rng.gauss(0.0, 1.0) for _ in range(k_cols)]
        if is_ue8:
            row_f: list[float] = []
            for g in range(n_gx):
                grp = raw[g * 128 : (g + 1) * 128]
                amax = max(abs(v) for v in grp)
                sc_u16 = f32_to_ue8m7_host(amax / 127.0)
                sc_f = ue8m7_to_f32_host(sc_u16)
                qg = [max(-127, min(127, round(v / sc_f))) if sc_f > 0 else 0 for v in grp]
                x_q.extend(qg)
                row_f.extend(q * sc_f for q in qg)
                x_sc_bytes.extend(struct.pack("<H", sc_u16))
            x_f.append(row_f)
        else:
            q, sc = _quant_i8_row(raw)
            x_q.extend(q)
            x_f.append([v * sc for v in q])
            x_sc_bytes.extend(struct.pack("<f", sc))

    # Deliberately distinct U vs V scale magnitudes to catch scale-pointer swaps (M1).
    v_scale_mult = 0.25 if not spiked else 2.5
    u_scale_mult = 1.75 if not spiked else 3.5
    v_q: list[int] = []
    v_sc: list[float] = []
    v_f: list[list[float]] = []
    for _ in range(r_rank):
        q, sc = _quant_i8_row([rng.gauss(0.0, v_scale_mult) for _ in range(k_cols)])
        v_q.extend(q)
        v_sc.append(sc)
        v_f.append([val * sc for val in q])
    u_q: list[int] = []
    u_sc: list[float] = []
    u_f: list[list[float]] = []
    for _ in range(n_rows):
        q, sc = _quant_i8_row([rng.gauss(0.0, u_scale_mult) for _ in range(r_rank)])
        u_q.extend(q)
        u_sc.append(sc)
        u_f.append([val * sc for val in q])

    y0_q: list[int] = []
    y0_sc: list[int] = []
    y0_f: list[list[float]] = []
    base_amp = 0.4 if spiked else 1.5
    for _ in range(m_tok):
        row_f = []
        for _g in range(n_gy):
            grp = [rng.gauss(0.0, base_amp) for _ in range(128)]
            sc_u16 = f32_to_ue8m7_host(max(abs(v) for v in grp) / 127.0)
            sc_f = ue8m7_to_f32_host(sc_u16)
            qg = [max(-127, min(127, round(v / sc_f))) if sc_f > 0 else 0 for v in grp]
            y0_q.extend(qg)
            y0_sc.append(sc_u16)
            row_f.extend(val * sc_f for val in qg)
        y0_f.append(row_f)

    (work / "x.bin").write_bytes(struct.pack(f"<{len(x_q)}b", *x_q))
    (work / "xsc.bin").write_bytes(bytes(x_sc_bytes))
    (work / "v.bin").write_bytes(struct.pack(f"<{len(v_q)}b", *v_q))
    (work / "u.bin").write_bytes(struct.pack(f"<{len(u_q)}b", *u_q))
    (work / "vsc.bin").write_bytes(struct.pack(f"<{len(v_sc)}f", *v_sc))
    (work / "usc.bin").write_bytes(struct.pack(f"<{len(u_sc)}f", *u_sc))
    (work / "y0.bin").write_bytes(struct.pack(f"<{len(y0_q)}b", *y0_q))
    (work / "ysc0.bin").write_bytes(struct.pack(f"<{len(y0_sc)}H", *y0_sc))
    return {"x_f": x_f, "u_f": u_f, "v_f": v_f, "y0_f": y0_f}


def _decode_y_ue8m7(q_path: Path, sc_path: Path, m_tok: int, n_rows: int) -> list[float]:
    n_gy = (n_rows + 127) // 128
    q = struct.unpack(f"<{m_tok * n_rows}b", q_path.read_bytes())
    sc = struct.unpack(f"<{m_tok * n_gy}H", sc_path.read_bytes())
    return [q[m * n_rows + n] * ue8m7_to_f32_host(sc[m * n_gy + (n // 128)]) for m in range(m_tok) for n in range(n_rows)]


class SvdResidualInferenceAndLinearExecTests(unittest.TestCase):
    _tmp: tempfile.TemporaryDirectory[str] | None = None
    _work: Path | None = None
    _kern_cu: Path | None = None
    _exe: Path | None = None

    @classmethod
    def setUpClass(cls) -> None:
        dev = probe_live_cuda_device()
        if dev is None or int(dev.get("sm_num") or 0) < 89:
            raise AssertionError(f"Expected live sm_89+ RTX 4060 Ti, got {dev!r}")
        if not shutil.which("nvcc") or not shutil.which("cc"):
            raise AssertionError("Expected nvcc and cc in PATH")
        cls._tmp = tempfile.TemporaryDirectory(prefix="cg_r91a_")
        work = Path(cls._tmp.name)
        cls._work = work
        kern_cu = work / "svd_res_kern.cu"
        drv_cu = work / "svd_res_drv.cu"
        kern_cu.write_text(render_svd_residual_cu(mode="all", block_threads=128), encoding="utf-8")
        drv_cu.write_text(_GPU_DRIVER_CU, encoding="utf-8")
        arch = nvcc_arch_flags("sm_89")
        ko, do, exe = work / "k.o", work / "d.o", work / "svd_res_drv"
        for src, obj in ((kern_cu, ko), (drv_cu, do)):
            c = subprocess.run(["nvcc", "-O2", "-std=c++17", *arch, "-c", str(src), "-o", str(obj)], capture_output=True, text=True, check=False)
            if c.returncode != 0:
                raise AssertionError(f"nvcc compile failed for {src.name}:\n{c.stderr}")
        lnk = subprocess.run(["nvcc", "-O2", *arch, str(ko), str(do), "-o", str(exe)], capture_output=True, text=True, check=False)
        if lnk.returncode != 0:
            raise AssertionError(f"nvcc link failed:\n{lnk.stderr}")
        cls._kern_cu, cls._exe = kern_cu, exe

    @classmethod
    def tearDownClass(cls) -> None:
        if cls._tmp is not None:
            cls._tmp.cleanup()
            cls._tmp = None

    def test_01_live_gpu_svd_residual_m1_m32_ranks_16_32_64_fp64_and_spiked(self) -> None:
        assert self._exe is not None and self._work is not None
        sub = self._work / "t1"
        sub.mkdir(exist_ok=True)
        n_rows, k_cols, mix = 256, 256, 0.75
        for m_tok in (1, 32):
            for r_rank in (16, 32, 64):
                for is_ue8 in (0, 1):
                    fx = _make_case(sub, 1000 + m_tok * 97 + r_rank * 7 + is_ue8, m_tok, n_rows, k_cols, r_rank, is_ue8)
                    yq, ys = sub / "yq.bin", sub / "ys.bin"
                    run = subprocess.run(
                        [str(self._exe), str(sub), str(m_tok), str(n_rows), str(k_cols), str(r_rank), str(is_ue8), str(mix), "0", str(yq), str(ys)],
                        capture_output=True, text=True, check=False,
                    )
                    self.assertEqual(run.returncode, 0, run.stderr)
                    got = _decode_y_ue8m7(yq, ys, m_tok, n_rows)
                    ref_2d = svd_residual_linear_fp64(fx["x_f"], fx["y0_f"], fx["u_f"], fx["v_f"], mix_scale=mix)  # type: ignore[arg-type]
                    ref = [v for row in ref_2d for v in row]
                    cos_v, tail_v = svd_cosine_and_tail_p999(got, ref)
                    self.assertGreaterEqual(cos_v, 0.999, f"M={m_tok} r={r_rank} ue8={is_ue8} cos={cos_v:.6f}")
                    self.assertLess(tail_v, 0.05, f"M={m_tok} r={r_rank} ue8={is_ue8} tail={tail_v:.6f}")

        # Low-rank-spiked improvement over base-only Q_b(W_bulk)X + swapped-scale mutant (M1).
        fx_sp = _make_case(sub, 4242, 32, n_rows, k_cols, 32, 1, spiked=True)
        yq, ys = sub / "sp_yq.bin", sub / "sp_ys.bin"
        subprocess.run([str(self._exe), str(sub), "32", str(n_rows), str(k_cols), "32", "1", "1.0", "0", str(yq), str(ys)], check=True)
        got_sp = _decode_y_ue8m7(yq, ys, 32, n_rows)
        ref_sp = [v for row in svd_residual_linear_fp64(fx_sp["x_f"], fx_sp["y0_f"], fx_sp["u_f"], fx_sp["v_f"], mix_scale=1.0) for v in row]  # type: ignore[arg-type]
        base_sp = [v for row in fx_sp["y0_f"] for v in row]  # type: ignore[union-attr]
        cos_full, tail_full = svd_cosine_and_tail_p999(got_sp, ref_sp)
        cos_base, _ = svd_cosine_and_tail_p999(base_sp, ref_sp)
        self.assertGreaterEqual(cos_full, 0.999)
        self.assertLess(tail_full, 0.05)
        self.assertGreater(cos_full, cos_base + 0.50, f"expected huge SVD recovery over base: {cos_full} vs {cos_base}")

        # Swapping u/v scale buffers must break parity (M1 negative).
        vsc_orig = (sub / "vsc.bin").read_bytes()
        usc_orig = (sub / "usc.bin").read_bytes()
        (sub / "vsc.bin").write_bytes(usc_orig[: 32 * 4])
        (sub / "usc.bin").write_bytes(vsc_orig * (n_rows // 32))
        subprocess.run([str(self._exe), str(sub), "32", str(n_rows), str(k_cols), "32", "1", "1.0", "0", str(yq), str(ys)], check=True)
        got_bad = _decode_y_ue8m7(yq, ys, 32, n_rows)
        _, tail_bad = svd_cosine_and_tail_p999(got_bad, ref_sp)
        self.assertGreater(tail_bad, 0.20, f"expected swapped scales to fail tail check, got {tail_bad}")
        print(f"[SVDQuant live] M=1,32 r=16,32,64 ue8=0,1 PASS; spiked cos={cos_full:.5f} vs base={cos_base:.5f} (tail={tail_full:.4f}, swap_bad_tail={tail_bad:.3f})")

    def test_02_cuda_graph_capture_replay_bit_exact(self) -> None:
        assert self._exe is not None and self._work is not None
        sub = self._work / "t2"
        sub.mkdir(exist_ok=True)
        for m_tok in (1, 32):
            _make_case(sub, 777 + m_tok, m_tok, 256, 256, 32, 1)
            eq, es, gq, gs = sub / "eq.bin", sub / "es.bin", sub / "gq.bin", sub / "gs.bin"
            subprocess.run([str(self._exe), str(sub), str(m_tok), "256", "256", "32", "1", "0.75", "0", str(eq), str(es)], check=True)
            subprocess.run([str(self._exe), str(sub), str(m_tok), "256", "256", "32", "1", "0.75", "1", str(gq), str(gs)], check=True)
            self.assertEqual(eq.read_bytes(), gq.read_bytes(), f"graph y_q diff M={m_tok}")
            self.assertEqual(es.read_bytes(), gs.read_bytes(), f"graph y_sc diff M={m_tok}")

    def test_03_c11_linear_exec_svd_dispatch_and_negatives(self) -> None:
        assert self._work is not None
        bdir = self._work / "c11_bundle"
        emit_multirung_bundle(
            out_dir=bdir, rungs="r2b_ada", profile="llm_dense",
            weight_quants=["int4_g128"], variants="regime", emit_py_demo=False, verify=True,
        )
        cdir = bdir / "common"
        (cdir / "cg_codec_abi.h").write_text(render_cg_codec_abi_h(), encoding="utf-8")
        (cdir / "cg_codec_table.c").write_text(render_cg_codec_table_c(), encoding="utf-8")
        drv_c = self._work / "c11_svd_test.c"
        drv_c.write_text(_C11_STUB_TEST, encoding="utf-8")
        exe = self._work / "c11_svd_test"
        cc = subprocess.run(
            ["cc", "-std=c11", "-Wall", "-Wextra", "-Werror", "-O2", f"-I{cdir}",
             str(cdir / "cg_pipeline_exec.c"), str(cdir / "cg_codec_table.c"), str(drv_c), "-o", str(exe)],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(cc.returncode, 0, f"C11 compile failed:\n{cc.stderr}")
        run = subprocess.run([str(exe)], capture_output=True, text=True, check=False)
        self.assertEqual(run.returncode, 0, run.stderr + run.stdout)
        self.assertIn("C11_SVD_DISPATCH_PASS", run.stdout)

    def test_04_hygiene_ptxas_faial_and_4x_sanitize(self) -> None:
        assert self._kern_cu is not None and self._exe is not None and self._work is not None
        hyg = subprocess.run(["python3", str(DIAG_PY), "hygiene", str(self._kern_cu), "--strict"], capture_output=True, text=True, check=False)
        self.assertEqual(hyg.returncode, 0, f"hygiene --strict failed:\n{hyg.stdout}\n{hyg.stderr}")
        ptx = subprocess.run(["python3", str(DIAG_PY), "ptxas-matrix", str(self._kern_cu), "--archs", "sm_89", "--max-regs", "64"], capture_output=True, text=True, check=False)
        self.assertEqual(ptx.returncode, 0, f"ptxas-matrix failed:\n{ptx.stdout}\n{ptx.stderr}")
        for mode, params in (
            ("vx", ["-p", "m_tokens=32", "-p", "r_rank=32", "-p", "k_cols=256"]),
            ("uz_add", ["-p", "m_tokens=32", "-p", "n_rows=256", "-p", "r_rank=32"]),
        ):
            mcu = self._work / f"svd_res_{mode}.cu"
            mcu.write_text(render_svd_residual_cu(mode=mode, block_threads=128), encoding="utf-8")
            fl = subprocess.run(
                ["python3", str(DIAG_PY), "faial", str(mcu), "--mode", "all", "--strict-cost", "-b", "128", *params],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(fl.returncode, 0, f"faial {mode} failed:\n{fl.stdout}\n{fl.stderr}")

        # 4x compute-sanitizer across M=1 and M=32, r=16/32/64
        sub = self._work / "san"
        sub.mkdir(exist_ok=True)
        for m_tok, r_rank in ((1, 16), (32, 32), (32, 64)):
            _make_case(sub, 900 + m_tok + r_rank, m_tok, 256, 256, r_rank, 1)
            san_out = sub / f"san_{m_tok}_{r_rank}.json"
            san = subprocess.run(
                ["python3", str(DIAG_PY), "sanitize", "--out", str(san_out), "--", str(self._exe), str(sub),
                 str(m_tok), "256", "256", str(r_rank), "1", "1.0", "0", str(sub / "sq.bin"), str(sub / "ss.bin")],
                capture_output=True, text=True, check=False, timeout=180,
            )
            self.assertEqual(san.returncode, 0, f"sanitize failed M={m_tok} r={r_rank}:\n{san.stdout}\n{san.stderr}")
            data = json.loads(san_out.read_text(encoding="utf-8"))
            self.assertTrue(data.get("passed", False) or data.get("all_passed", False) or data.get("ok", False) or data.get("total_errors", 1) == 0, f"sanitize JSON not passed: {data}")


if __name__ == "__main__":
    unittest.main()

"""Tests for C11 `cg_linear_exec` (live RTX 4060 Ti + CUDA Graph), `cg_runtime_set_last_error`, and ABI/dispatch bundle gates."""
from __future__ import annotations

import copy
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

SKILL_DIR = Path(__file__).resolve().parents[3]
SCRIPTS_DIR = SKILL_DIR / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from gpu_diag_lib.codegen_abi_gen import (  # noqa: E402
    render_cg_codec_abi_h,
    render_cg_codec_table_c,
    render_cg_requant_abi_h,
    render_cg_requant_table_c,
)
from gpu_diag_lib.codegen_bundle_api import render_cg_bundle_api_h  # noqa: E402
from gpu_diag_lib.codegen_bundle_gate import (  # noqa: E402
    compute_abi_sha256,
    extract_global_c_abi,
    verify_bundle,
)
from gpu_diag_lib.codegen_pipeline_api import (  # noqa: E402
    render_cg_pipeline_api_h,
    render_cg_pipeline_exec_c,
)
from gpu_diag_lib.codegen_regime_basis import (  # noqa: E402
    BUNDLE_ABI_VERSION,
    BUNDLE_SCHEMA_VERSION,
    compute_config_sha256,
    compute_table_sha256,
    isa_features_to_mask,
)
from gpu_diag_lib.codegen_runtime_api import (  # noqa: E402
    render_cg_runtime_loader_c,
    render_cg_runtime_loader_h,
)
from gpu_diag_lib.codegen_tool import run_codegen  # noqa: E402
from gpu_diag_lib.config_loader import load_abi_schema_cfg, load_codecs_cfg  # noqa: E402
from gpu_diag_lib.cuda_caps import probe_live_cuda_device  # noqa: E402

_LIVE_DRIVER_CPP = r"""
#include "cg_codec_abi.h"
#include "cg_pipeline_api.h"
#include "cg_runtime_loader.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static uint64_t sm64(uint64_t& x) {
    x += 0x9e3779b97f4a7c15ULL;
    uint64_t z = x;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static float f16_to_f32(uint16_t h) {
    uint32_t s = static_cast<uint32_t>(h >> 15) << 31;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x3FFu;
    uint32_t bits = 0u;
    if (e == 0u) {
        if (m == 0u) bits = s;
        else {
            e = 127u - 14u;
            while ((m & 0x400u) == 0u) { m <<= 1; --e; }
            bits = s | (e << 23) | ((m & 0x3FFu) << 13);
        }
    } else if (e == 31u) {
        bits = s | 0x7F800000u | (m << 13);
    } else {
        bits = s | ((e + 112u) << 23) | (m << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, 4);
    return f;
}

static uint16_t f32_to_f16(float f) {
    uint32_t b = 0u;
    std::memcpy(&b, &f, 4);
    uint16_t s = static_cast<uint16_t>((b >> 16) & 0x8000u);
    int e = static_cast<int>((b >> 23) & 0xFFu) - 127 + 15;
    uint32_t m = b & 0x7FFFFFu;
    if (e <= 0) return s;
    if (e >= 31) return static_cast<uint16_t>(s | 0x7C00u);
    return static_cast<uint16_t>(s | (static_cast<uint32_t>(e) << 10) | (m >> 13));
}

static float ue8m7_to_f32(uint16_t v) {
    uint32_t bits = static_cast<uint32_t>(v) << 16;
    float f = 0.0f;
    std::memcpy(&f, &bits, 4);
    return f;
}

static uint32_t h_k0(uint32_t ph) {
    uint32_t i = ph & 3u;
    return i == 0u ? 0xA4B0A0D3u : (i == 1u ? 0x56A38BFBu : (i == 2u ? 0x67BC822Du : 0xED744423u));
}

static uint32_t h_k1(uint32_t ph) {
    uint32_t i = ph & 3u;
    return i == 0u ? 0xCA260199u : (i == 1u ? 0xE0A3BAE7u : (i == 2u ? 0x30541CA5u : 0x6764AA37u));
}

static uint32_t h_q3(uint32_t st, uint32_t k0, uint32_t k1) {
    uint32_t a = st * k0;
    uint32_t b = st * k1;
    return (a - 15u * ((a >> 4u) & 0x0F0F0F0Fu)) + (b & 0x0F0F0F0Fu);
}

static uint32_t h_fitq2_u8x4(int fb, int dl, const uint32_t* tile, int r, int tg) {
    int idx = r * 16 + tg * 4;
    int step = idx / 4;
    constexpr uint32_t wc = 16u, ksc = 8u, l = 32u;
    uint32_t b_tot = wc * 32u;
    uint32_t first = static_cast<uint32_t>(step + 1) * ksc + (b_tot - l);
    if (first >= b_tot) first -= b_tot;
    uint32_t wi = first >> 5u, off = first & 31u;
    uint64_t comb = (static_cast<uint64_t>(tile[wi]) << 32u) | static_cast<uint64_t>(tile[(wi + 1u == wc) ? 0u : (wi + 1u)]);
    uint32_t state = static_cast<uint32_t>((comb >> (64u - off - l)) & 0xFFFFFFFFULL);
    uint32_t ph = static_cast<uint32_t>(step) & 3u;
    uint32_t cw = h_q3(state, h_k0(ph), h_k1(ph));
    if (fb > 0) {
        const uint32_t* fw = tile + wc;
        uint32_t pw = 8u / static_cast<uint32_t>(fb);
        uint32_t msk = ((1u << fb) - 1u) * 0x01010101u;
        uint32_t fl = (fw[static_cast<uint32_t>(step) / pw] >> (static_cast<uint32_t>(fb) * (static_cast<uint32_t>(step) % pw))) & msk;
        return cw + static_cast<uint32_t>(dl) * fl;
    }
    return cw;
}

static double cosine_sim(const std::vector<double>& a, const std::vector<double>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += a[i] * b[i];
        na += a[i] * a[i];
        nb += b[i] * b[i];
    }
    if (na <= 0.0 || nb <= 0.0) return 0.0;
    return dot / std::sqrt(na * nb);
}

static int check_err(const CgRuntimeCtx* ctx, int32_t got, int32_t exp, const char* label) {
    if (got != exp) {
        std::fprintf(stderr, "ERR_CODE_FAIL %s: got=%d expected=%d msg='%s'\n", label, got, exp, cg_last_error_str(ctx));
        return 1;
    }
    const char* msg = cg_last_error_str(ctx);
    if (exp < 0 && (msg == nullptr || msg[0] == '\0')) {
        std::fprintf(stderr, "ERR_MSG_EMPTY %s: rc=%d\n", label, got);
        return 1;
    }
    if (exp == 0 && (msg == nullptr || msg[0] != '\0')) {
        std::fprintf(stderr, "ERR_MSG_STALE %s: got='%s'\n", label, msg);
        return 1;
    }
    return 0;
}

static CgActDesc make_act(uint32_t dtype, uint32_t basis, int32_t m, int32_t d, uint64_t data, uint64_t sc, uint64_t rsum) {
    CgActDesc a;
    std::memset(&a, 0, sizeof(a));
    a.struct_size = static_cast<uint32_t>(sizeof(CgActDesc));
    a.abi_version = CG_CODEC_ABI_VERSION;
    a.dtype_id = dtype;
    a.basis_id = basis;
    a.m_tokens = m;
    a.dim = d;
    a.data_ptr = data;
    a.scales_ptr = sc;
    a.row_sum_ptr = rsum;
    return a;
}

static CgWeightDesc make_weight(uint32_t cid, uint32_t basis, uint32_t layout, int32_t n, int32_t k, uint64_t data, uint64_t sc) {
    CgWeightDesc w;
    std::memset(&w, 0, sizeof(w));
    w.struct_size = static_cast<uint32_t>(sizeof(CgWeightDesc));
    w.abi_version = CG_CODEC_ABI_VERSION;
    w.codec_id = cid;
    w.basis_id = basis;
    w.layout_id = layout;
    w.n_rows = n;
    w.k_cols = k;
    w.data_ptr = data;
    w.scales_ptr = sc;
    return w;
}

static int run_codec_case(
    CgRuntimeCtx* ctx, void* stream, const char* name,
    uint32_t cid, uint32_t basis, uint32_t layout, int is_fq, int fb, int dl, float c_bias, float unit_f,
    int M, int N, int K
) {
    uint64_t rng = 0x123456789ABCDEF0ULL ^ (static_cast<uint64_t>(cid) << 8) ^ static_cast<uint64_t>(M);
    std::vector<int8_t> hX(static_cast<size_t>(M) * K);
    std::vector<float> hSa(static_cast<size_t>(M));
    std::vector<int32_t> hXs(static_cast<size_t>(M), 0);
    for (int m = 0; m < M; ++m) {
        hSa[m] = 0.05f + 0.01f * static_cast<float>(m & 3);
        int32_t s = 0;
        for (int k = 0; k < K; ++k) {
            int8_t v = static_cast<int8_t>(static_cast<int>(sm64(rng) % 21u) - 10);
            hX[static_cast<size_t>(m) * K + k] = v;
            s += v;
        }
        hXs[m] = s;
    }

    std::vector<uint8_t> hW;
    std::vector<uint16_t> hWsF16;
    std::vector<uint16_t> hRowScF16;
    std::vector<float> hWsF32;
    std::vector<double> hWref(static_cast<size_t>(N) * K, 0.0);
    std::vector<double> hRowSc(static_cast<size_t>(N), 1.0);
    uint64_t w_bytes = 0, ws_bytes = 0, rsc_bytes = 0;

    if (!is_fq) {
        int k_b32 = K / 32;
        int n_g = K / 128;
        hW.assign(static_cast<size_t>(N) * k_b32 * 16u, 0u);
        hWsF16.assign(static_cast<size_t>(N) * n_g, 0u);
        hRowScF16.assign(static_cast<size_t>(N), f32_to_f16(1.0f));
        for (int n = 0; n < N; ++n) {
            for (int g = 0; g < n_g; ++g) {
                uint16_t sb = f32_to_f16(0.05f + 0.01f * static_cast<float>((n + g) & 7));
                hWsF16[static_cast<size_t>(n) * n_g + g] = sb;
            }
            for (int b = 0; b < k_b32; ++b) {
                float sc = f16_to_f32(hWsF16[static_cast<size_t>(n) * n_g + (b / 4)]);
                uint8_t* dst = hW.data() + (static_cast<size_t>(n) * k_b32 + b) * 16u;
                for (int i = 0; i < 16; ++i) {
                    uint8_t lo = static_cast<uint8_t>(sm64(rng) & 15u);
                    uint8_t hi = static_cast<uint8_t>(sm64(rng) & 15u);
                    dst[i] = static_cast<uint8_t>(lo | (hi << 4));
                    hWref[static_cast<size_t>(n) * K + b * 32 + i] = static_cast<double>(static_cast<int>(lo) - 8) * sc;
                    hWref[static_cast<size_t>(n) * K + b * 32 + 16 + i] = static_cast<double>(static_cast<int>(hi) - 8) * sc;
                }
            }
        }
        w_bytes = hW.size();
        ws_bytes = hWsF16.size() * 2u;
        rsc_bytes = hRowScF16.size() * 2u;
    } else {
        int wf = (fb > 0) ? 16 : 0;
        int tw = 16 + wf;
        int n_tn = N / 16, n_tk = K / 16;
        std::vector<uint32_t> wt(static_cast<size_t>(n_tn) * n_tk * tw);
        for (auto& u : wt) u = static_cast<uint32_t>(sm64(rng));
        hWsF32.resize(static_cast<size_t>(N));
        for (int n = 0; n < N; ++n) {
            hWsF32[n] = 0.05f + 0.01f * static_cast<float>(n & 7);
            hRowSc[n] = hWsF32[n];
        }
        for (int tn = 0; tn < n_tn; ++tn) {
            for (int tk = 0; tk < n_tk; ++tk) {
                const uint32_t* tile = wt.data() + (static_cast<size_t>(tn) * n_tk + tk) * tw;
                for (int r = 0; r < 16; ++r) {
                    int n = tn * 16 + r;
                    for (int tg = 0; tg < 4; ++tg) {
                        uint32_t p = h_fitq2_u8x4(fb, dl, tile, r, tg);
                        for (int j = 0; j < 4; ++j) {
                            int k = tk * 16 + tg * 4 + j;
                            double wq = static_cast<double>((p >> (j * 8)) & 0xFFu) - static_cast<double>(c_bias);
                            hWref[static_cast<size_t>(n) * K + k] = wq * static_cast<double>(unit_f) * hRowSc[n];
                        }
                    }
                }
            }
        }
        hW.resize(wt.size() * 4u);
        std::memcpy(hW.data(), wt.data(), hW.size());
        w_bytes = hW.size();
        ws_bytes = hWsF32.size() * 4u;
    }

    size_t y_q_bytes = static_cast<size_t>(M) * N;
    size_t y_sc_bytes = static_cast<size_t>(M) * (N / 128) * 2u;
    uint64_t dX = 0, dSa = 0, dXs = 0, dW = 0, dWs = 0, dRsc = 0, dYe = 0, dYse = 0, dYg = 0, dYsg = 0;
    if (cg_runtime_alloc(ctx, hX.size(), &dX) != 0 ||
        cg_runtime_alloc(ctx, hSa.size() * 4u, &dSa) != 0 ||
        cg_runtime_alloc(ctx, hXs.size() * 4u, &dXs) != 0 ||
        cg_runtime_alloc(ctx, w_bytes, &dW) != 0 ||
        cg_runtime_alloc(ctx, ws_bytes, &dWs) != 0 ||
        (rsc_bytes > 0u && cg_runtime_alloc(ctx, rsc_bytes, &dRsc) != 0) ||
        cg_runtime_alloc(ctx, y_q_bytes, &dYe) != 0 ||
        cg_runtime_alloc(ctx, y_sc_bytes, &dYse) != 0 ||
        cg_runtime_alloc(ctx, y_q_bytes, &dYg) != 0 ||
        cg_runtime_alloc(ctx, y_sc_bytes, &dYsg) != 0) {
        std::fprintf(stderr, "CUDA alloc failed for %s M=%d\n", name, M);
        return 1;
    }
    cg_runtime_memcpy_h2d(ctx, dX, hX.data(), hX.size());
    cg_runtime_memcpy_h2d(ctx, dSa, hSa.data(), hSa.size() * 4u);
    cg_runtime_memcpy_h2d(ctx, dXs, hXs.data(), hXs.size() * 4u);
    cg_runtime_memcpy_h2d(ctx, dW, hW.data(), w_bytes);
    if (!is_fq) {
        cg_runtime_memcpy_h2d(ctx, dWs, hWsF16.data(), ws_bytes);
        cg_runtime_memcpy_h2d(ctx, dRsc, hRowScF16.data(), rsc_bytes);
    } else {
        cg_runtime_memcpy_h2d(ctx, dWs, hWsF32.data(), ws_bytes);
    }
    cg_runtime_memset_zero(ctx, dYe, y_q_bytes);
    cg_runtime_memset_zero(ctx, dYse, y_sc_bytes);
    cg_runtime_memset_zero(ctx, dYg, y_q_bytes);
    cg_runtime_memset_zero(ctx, dYsg, y_sc_bytes);

    CgActDesc x = make_act(CG_DTYPE_I8_ROW_F32, basis, M, K, dX, dSa, dXs);
    CgWeightDesc w = make_weight(
        cid, basis, layout, N, K, dW,
        (!is_fq && M > 1) ? dRsc : dWs
    );
    if (!is_fq && M > 1) w.aux_ptr = dWs;
    CgActDesc ye = make_act(CG_DTYPE_I8_UE8M7, CG_BASIS_NONE, M, N, dYe, dYse, 0u);
    CgActDesc yg = make_act(CG_DTYPE_I8_UE8M7, CG_BASIS_NONE, M, N, dYg, dYsg, 0u);
    CgLinearOpts opts;
    std::memset(&opts, 0, sizeof(opts));
    opts.struct_size = static_cast<uint32_t>(sizeof(CgLinearOpts));
    opts.abi_version = CG_CODEC_ABI_VERSION;
    opts.mix_scale = 1.0f;

    int rc = 0;
    rc |= check_err(ctx, cg_linear_exec(ctx, &x, &w, nullptr, &ye, 0u, 0u, &opts, stream), CG_ERR_OK, name);
    int32_t sync_rc = cg_runtime_stream_sync(ctx, stream);
    if (sync_rc != 0) {
        std::fprintf(stderr, "eager stream sync failed %s M=%d rc=%d\n", name, M, sync_rc);
        return 1;
    }

    CgGraphExec* gexec = nullptr;
    if (cg_runtime_graph_begin_capture(ctx, stream) != 0) {
        std::fprintf(stderr, "graph begin capture failed for %s M=%d\n", name, M);
        return 1;
    }
    int32_t grc = cg_linear_exec(ctx, &x, &w, nullptr, &yg, 0u, 0u, &opts, stream);
    if (grc != 0) {
        std::fprintf(stderr, "graph cg_linear_exec failed %s M=%d rc=%d msg='%s'\n", name, M, grc, cg_last_error_str(ctx));
        return 1;
    }
    if (cg_runtime_graph_end_capture(ctx, stream, &gexec) != 0 || gexec == nullptr) {
        std::fprintf(stderr, "graph end capture failed for %s M=%d\n", name, M);
        return 1;
    }
    if (cg_runtime_graph_launch(ctx, gexec, stream) != 0) {
        std::fprintf(stderr, "graph launch failed for %s M=%d\n", name, M);
        return 1;
    }
    cg_runtime_stream_sync(ctx, stream);
    cg_runtime_graph_destroy(ctx, gexec);

    std::vector<int8_t> hYe(y_q_bytes), hYg(y_q_bytes);
    std::vector<uint16_t> hYse(y_sc_bytes / 2u), hYsg(y_sc_bytes / 2u);
    cg_runtime_memcpy_d2h(ctx, hYe.data(), dYe, y_q_bytes);
    cg_runtime_memcpy_d2h(ctx, hYse.data(), dYse, y_sc_bytes);
    cg_runtime_memcpy_d2h(ctx, hYg.data(), dYg, y_q_bytes);
    cg_runtime_memcpy_d2h(ctx, hYsg.data(), dYsg, y_sc_bytes);

    if (std::memcmp(hYe.data(), hYg.data(), y_q_bytes) != 0 ||
        std::memcmp(hYse.data(), hYsg.data(), y_sc_bytes) != 0) {
        std::fprintf(stderr, "GRAPH_DIFF_FAIL %s M=%d: eager != graph bytes\n", name, M);
        rc = 1;
    }

    int n_g_out = N / 128;
    std::vector<double> got_f(static_cast<size_t>(M) * N), ref_f(static_cast<size_t>(M) * N);
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            double sc = static_cast<double>(ue8m7_to_f32(hYse[static_cast<size_t>(m) * n_g_out + (n / 128)]));
            got_f[static_cast<size_t>(m) * N + n] = static_cast<double>(hYe[static_cast<size_t>(m) * N + n]) * sc;
            double acc = 0.0;
            for (int k = 0; k < K; ++k) {
                acc += static_cast<double>(hX[static_cast<size_t>(m) * K + k]) * hWref[static_cast<size_t>(n) * K + k];
            }
            ref_f[static_cast<size_t>(m) * N + n] = acc * static_cast<double>(hSa[m]);
        }
    }
    double cos_v = cosine_sim(got_f, ref_f);
    std::printf("CASE %s M=%d cos=%.6f graph=BIT_EXACT\n", name, M, cos_v);
    if (!std::isfinite(cos_v) || cos_v < 0.999) {
        std::fprintf(stderr, "COS_FAIL %s M=%d cos=%.6f (< 0.999)\n", name, M, cos_v);
        rc = 1;
    }

    cg_runtime_free(ctx, dX);
    cg_runtime_free(ctx, dSa);
    cg_runtime_free(ctx, dXs);
    cg_runtime_free(ctx, dW);
    cg_runtime_free(ctx, dWs);
    if (dRsc) cg_runtime_free(ctx, dRsc);
    cg_runtime_free(ctx, dYe);
    cg_runtime_free(ctx, dYse);
    cg_runtime_free(ctx, dYg);
    cg_runtime_free(ctx, dYsg);
    return rc;
}

int main(int argc, char** argv) {
    if (argc < 2) return 2;
    CgRuntimeCtx* ctx = nullptr;
    if (cg_runtime_open(0, argv[1], nullptr, &ctx) != 0 || ctx == nullptr) {
        std::fprintf(stderr, "open failed: %s\n", cg_last_error_str(nullptr));
        return 3;
    }
    void* stream = nullptr;
    if (cg_runtime_stream_create(ctx, &stream) != 0) {
        cg_runtime_close(ctx);
        return 4;
    }

    int rc = 0;
    CgActDesc x_ok = make_act(CG_DTYPE_I8_ROW_F32, CG_BASIS_NONE, 1, 256, 0x1000u, 0x2000u, 0x3000u);
    CgWeightDesc w_ok = make_weight(20u, CG_BASIS_NONE, CG_LAYOUT_FLAT_K16B, 128, 256, 0x4000u, 0x5000u);
    CgActDesc y_ok = make_act(CG_DTYPE_I8_UE8M7, CG_BASIS_NONE, 1, 128, 0x6000u, 0x7000u, 0u);
    CgLinearOpts opts_ok;
    std::memset(&opts_ok, 0, sizeof(opts_ok));
    opts_ok.struct_size = static_cast<uint32_t>(sizeof(CgLinearOpts));
    opts_ok.abi_version = CG_CODEC_ABI_VERSION;
    opts_ok.mix_scale = 1.0f;

    /* Mode dispatch: "abi", "basis", "dtype", "live", or "all" */
    const char* mode = (argc >= 3) ? argv[2] : "all";
    auto want = [&](const char* m) -> bool {
        return std::strcmp(mode, "all") == 0 || std::strcmp(mode, m) == 0;
    };

    if (want("abi")) {
        rc |= check_err(ctx, cg_linear_exec(nullptr, &x_ok, &w_ok, nullptr, &y_ok, 0u, 0u, &opts_ok, stream), CG_ERR_INVALID_ARG, "null_ctx");
        rc |= check_err(ctx, cg_linear_exec(ctx, nullptr, &w_ok, nullptr, &y_ok, 0u, 0u, &opts_ok, stream), CG_ERR_INVALID_ARG, "null_x");
        CgActDesc bad_sz_x = x_ok; bad_sz_x.struct_size -= 4u;
        rc |= check_err(ctx, cg_linear_exec(ctx, &bad_sz_x, &w_ok, nullptr, &y_ok, 0u, 0u, &opts_ok, stream), CG_ERR_ABI_MISMATCH, "bad_x_size");
        CgWeightDesc bad_ver_w = w_ok; bad_ver_w.abi_version = 99u;
        rc |= check_err(ctx, cg_linear_exec(ctx, &x_ok, &bad_ver_w, nullptr, &y_ok, 0u, 0u, &opts_ok, stream), CG_ERR_ABI_MISMATCH, "bad_w_ver");
        CgLinearOpts bad_opts = opts_ok; bad_opts.struct_size = 8u;
        rc |= check_err(ctx, cg_linear_exec(ctx, &x_ok, &w_ok, nullptr, &y_ok, 0u, 0u, &bad_opts, stream), CG_ERR_ABI_MISMATCH, "bad_opts_size");
        CgWeightDesc inv_cid = w_ok; inv_cid.codec_id = 0u;
        rc |= check_err(ctx, cg_linear_exec(ctx, &x_ok, &inv_cid, nullptr, &y_ok, 0u, 0u, &opts_ok, stream), CG_ERR_INVALID_CODEC, "zero_codec");
        CgWeightDesc unsup_cid = w_ok; unsup_cid.codec_id = 6u; /* fp8_e4m3_b128 not emitted in test bundle */
        rc |= check_err(ctx, cg_linear_exec(ctx, &x_ok, &unsup_cid, nullptr, &y_ok, 0u, 0u, &opts_ok, stream), CG_ERR_UNSUPPORTED_SM, "unemitted_codec");
        CgActDesc bad_dim = x_ok; bad_dim.dim = 128;
        rc |= check_err(ctx, cg_linear_exec(ctx, &bad_dim, &w_ok, nullptr, &y_ok, 0u, 0u, &opts_ok, stream), CG_ERR_INVALID_ARG, "dim_mismatch");
        CgActDesc no_sc = x_ok; no_sc.scales_ptr = 0u;
        rc |= check_err(ctx, cg_linear_exec(ctx, &no_sc, &w_ok, nullptr, &y_ok, 0u, 0u, &opts_ok, stream), CG_ERR_INVALID_ARG, "missing_x_scale");
    }

    if (want("basis")) {
        CgWeightDesc fq2_bad_basis = make_weight(36u, CG_BASIS_NONE, CG_LAYOUT_TILE_16X16, 128, 256, 0x4000u, 0x5000u);
        rc |= check_err(ctx, cg_linear_exec(ctx, &x_ok, &fq2_bad_basis, nullptr, &y_ok, 0u, 0u, &opts_ok, stream), CG_ERR_BASIS_MISMATCH, "fq2_w_basis_none");
        CgWeightDesc fq2_ok_w = make_weight(36u, CG_BASIS_FWHT_128, CG_LAYOUT_TILE_16X16, 128, 256, 0x4000u, 0x5000u);
        rc |= check_err(ctx, cg_linear_exec(ctx, &x_ok, &fq2_ok_w, nullptr, &y_ok, 0u, 0u, &opts_ok, stream), CG_ERR_BASIS_MISMATCH, "fq2_x_basis_none");
        CgWeightDesc int4_bad_basis = make_weight(20u, CG_BASIS_FWHT_128, CG_LAYOUT_FLAT_K16B, 128, 256, 0x4000u, 0x5000u);
        rc |= check_err(ctx, cg_linear_exec(ctx, &x_ok, &int4_bad_basis, nullptr, &y_ok, 0u, 0u, &opts_ok, stream), CG_ERR_BASIS_MISMATCH, "int4_w_basis_fwht");
    }

    if (want("dtype")) {
        CgActDesc bad_dx = x_ok; bad_dx.dtype_id = CG_DTYPE_FP32;
        rc |= check_err(ctx, cg_linear_exec(ctx, &bad_dx, &w_ok, nullptr, &y_ok, 0u, 0u, &opts_ok, stream), CG_ERR_DTYPE_MISMATCH, "bad_x_dtype");
        CgActDesc bad_dy = y_ok; bad_dy.dtype_id = CG_DTYPE_FP32;
        rc |= check_err(ctx, cg_linear_exec(ctx, &x_ok, &w_ok, nullptr, &bad_dy, 0u, 0u, &opts_ok, stream), CG_ERR_DTYPE_MISMATCH, "bad_y_dtype");
        CgActDesc bad_res = y_ok; bad_res.dtype_id = CG_DTYPE_FP32;
        rc |= check_err(ctx, cg_linear_exec(ctx, &x_ok, &w_ok, &bad_res, &y_ok, 0u, 0u, &opts_ok, stream), CG_ERR_DTYPE_MISMATCH, "bad_res_dtype");
    }

    if (want("live")) {
        /* Live GPU execution + FP64 parity + CUDA Graph capture/replay */
        rc |= run_codec_case(ctx, stream, "int4_g128", 20u, CG_BASIS_NONE, CG_LAYOUT_FLAT_K16B, 0, 0, 0, 0.0f, 1.0f, 1, 128, 256);
        rc |= run_codec_case(ctx, stream, "int4_g128", 20u, CG_BASIS_NONE, CG_LAYOUT_FLAT_K16B, 0, 0, 0, 0.0f, 1.0f, 16, 128, 256);
        rc |= run_codec_case(ctx, stream, "fq2", 36u, CG_BASIS_FWHT_128, CG_LAYOUT_TILE_16X16, 1, 0, 0, 22.5f, 0.12524486f, 1, 128, 256);
        rc |= run_codec_case(ctx, stream, "fq2", 36u, CG_BASIS_FWHT_128, CG_LAYOUT_TILE_16X16, 1, 0, 0, 22.5f, 0.12524486f, 16, 128, 256);
        rc |= run_codec_case(ctx, stream, "fq4", 40u, CG_BASIS_FWHT_128, CG_LAYOUT_TILE_16X16, 1, 2, 4, 28.5f, 0.12019884f, 1, 128, 256);
        rc |= run_codec_case(ctx, stream, "fq4", 40u, CG_BASIS_FWHT_128, CG_LAYOUT_TILE_16X16, 1, 2, 4, 28.5f, 0.12019884f, 16, 128, 256);
    }

    cg_runtime_stream_destroy(ctx, stream);
    cg_runtime_close(ctx);
    if (rc == 0) std::printf("LINEAR_EXEC_%s: PASS\n", mode);
    return rc;
}
"""


def _write_synthetic_gate_bundle(root: Path) -> tuple[Path, dict[str, Any]]:
    """Build a minimal valid bundle with ABI headers, Rust/Python binding stubs, and `codec_dispatch_table`."""
    bdir = root / "bundle"
    common = bdir / "common"
    r_ada = bdir / "rungs" / "r2b_ada"
    py_dir = bdir / "bindings" / "python"
    rs_dir = bdir / "bindings" / "rust"
    for d in (common, r_ada, py_dir, rs_dir):
        d.mkdir(parents=True, exist_ok=True)

    (bdir / "CMakeLists.txt").write_text("# test bundle\n", encoding="utf-8")
    (common / "primitives.cuh").write_text("// primitives\n", encoding="utf-8")
    (common / "dispatch.hpp").write_text("// dispatch\n", encoding="utf-8")
    ring_bytes = b"// ring abi\n"
    (common / "cg_ring_abi.h").write_bytes(ring_bytes)
    api_bytes = render_cg_bundle_api_h().encode("utf-8")
    (common / "cg_bundle_api.h").write_bytes(api_bytes)
    (common / "cg_launcher.cu").write_text("// launcher\n", encoding="utf-8")
    codec_h = render_cg_codec_abi_h().encode("utf-8")
    req_h = render_cg_requant_abi_h().encode("utf-8")
    (common / "cg_codec_abi.h").write_bytes(codec_h)
    (common / "cg_requant_abi.h").write_bytes(req_h)

    (r_ada / "primitives.cuh").write_text("// r2b prims\n", encoding="utf-8")
    (r_ada / "overrides.cuh").write_text("// r2b overrides\n", encoding="utf-8")
    (r_ada / "rung.cmake").write_text("# r2b cmake\n", encoding="utf-8")

    schema = load_abi_schema_cfg()
    wc = load_codecs_cfg()["weight_codecs"]
    py_lines = [f"assert ctypes.sizeof({sn}) == {int(schema['structs'][sn]['size_bytes'])}" for sn in schema["struct_order"]]
    (py_dir / "cg_codec_ffi.py").write_text("\n".join(py_lines) + "\n", encoding="utf-8")
    rs_lines = [f"const _: () = assert!(core::mem::size_of::<{sn}>() == {int(schema['structs'][sn]['size_bytes'])});" for sn in schema["struct_order"]]
    (rs_dir / "cg_ffi.rs").write_text("\n".join(rs_lines) + "\n", encoding="utf-8")

    cu_src = (
        'extern "C" __global__ void k_stub_int4(const uint4* x_u4, const void* w_raw, float* d_out, int m_dim, int n_dim, int k_dim) {}\n'
        'extern "C" __global__ void k_stub_fq2(const uint4* x_u4, const void* w_raw, float* d_out, int m_dim, int n_dim, int k_dim) {}\n'
        'extern "C" __global__ void k_stub_dec_fq2(const uint32_t* w_tiles, const float* row_scales, const uint32_t* x_u32, float* d_out, int n_dim, int k_dim) {}\n'
        'extern "C" __global__ void k_stub_norm(const float* x_in, float* y_out, int n_rows, int d_dim) {}\n'
    )
    (r_ada / "kernels.cu").write_text(cu_src, encoding="utf-8")

    def _mk_var(sym: str) -> dict[str, Any]:
        abi = extract_global_c_abi(cu_src, sym)
        assert abi is not None
        feats = ["imma_s8", "cp_async"]
        v: dict[str, Any] = {
            "symbol": sym,
            "path": "rungs/r2b_ada/kernels.cu",
            "tile": {"bm": 64, "bn": 64, "bk": 64, "stages": 2, "group_m": 8, "split_k": 1},
            "launch": {"threads_per_cta": 128, "min_blocks_per_sm": 2, "max_regs": 64, "static_smem_bytes": 4096, "dyn_smem_bytes": 0},
            "regime_bounds": {"min_m": 1, "max_m": 128},
            "required_isa_features": feats,
            "required_isa_mask": isa_features_to_mask(feats),
            "abi_sha256": compute_abi_sha256(abi),
        }
        v["config_sha256"] = compute_config_sha256(v)
        return v

    def _mk_role(op: str, mode: str, sym: str, wcodec: str | None = None, cid: int | None = None) -> dict[str, Any]:
        abi = extract_global_c_abi(cu_src, sym)
        assert abi is not None
        rm: dict[str, Any] = {
            "op": op,
            "mode": mode,
            "c_abi_params": abi,
            "abi_sha256": compute_abi_sha256(abi),
        }
        if wcodec is not None:
            rm["weight_codec"] = wcodec
        if cid is not None:
            rm["codec_id"] = cid
        return rm

    roles_spec = {
        "norm_quant": _mk_role("norm_quant", "rmsnorm_quant", "k_stub_norm"),
        "norm_rot_quant": _mk_role("norm_quant", "rmsnorm_rot_quant", "k_stub_norm"),
        "proj": _mk_role("imma", "int4_g128", "k_stub_int4", "int4_g128", int(wc["int4_g128"]["codec_id"])),
        "proj_fq2": _mk_role("imma", "fq2", "k_stub_fq2", "fq2", int(wc["fq2"]["codec_id"])),
        "proj_decode_fq2": _mk_role("gemv", "fq2", "k_stub_dec_fq2", "fq2", int(wc["fq2"]["codec_id"])),
    }

    role_tables: dict[str, Any] = {}
    for rn, sym in (
        ("norm_quant", "k_stub_norm"),
        ("norm_rot_quant", "k_stub_norm"),
        ("proj", "k_stub_int4"),
        ("proj_fq2", "k_stub_fq2"),
        ("proj_decode_fq2", "k_stub_dec_fq2"),
    ):
        vs = [_mk_var(sym)]
        role_tables[rn] = {"variants": vs, "table_sha256": compute_table_sha256(vs)}

    (common / "cg_pipeline_api.h").write_text(render_cg_pipeline_api_h(roles_spec=roles_spec), encoding="utf-8")
    (common / "cg_pipeline_exec.c").write_text(render_cg_pipeline_exec_c(roles_spec=roles_spec), encoding="utf-8")

    manifest: dict[str, Any] = {
        "schema_version": BUNDLE_SCHEMA_VERSION,
        "abi_version": BUNDLE_ABI_VERSION,
        "verified": True,
        "passed": True,
        "variants_mode": "1",
        "emitted_rungs": ["r2b_ada"],
        "common": {
            "ring_abi_sha256": hashlib.sha256(ring_bytes).hexdigest(),
            "bundle_api_sha256": hashlib.sha256(api_bytes).hexdigest(),
            "codec_abi_sha256": hashlib.sha256(codec_h).hexdigest(),
            "requant_abi_sha256": hashlib.sha256(req_h).hexdigest(),
        },
        "roles_spec": roles_spec,
        "codec_dispatch_table": {
            "int4_g128": {
                "codec_id": int(wc["int4_g128"]["codec_id"]),
                "prefill_role": "proj",
                "decode_role": None,
                "required_basis": "NONE",
                "norm_role": "norm_quant",
                "rungs": {"r2b_ada": {"available": True, "reason": None}},
            },
            "fq2": {
                "codec_id": int(wc["fq2"]["codec_id"]),
                "prefill_role": "proj_fq2",
                "decode_role": "proj_decode_fq2",
                "required_basis": "FWHT_128",
                "norm_role": "norm_rot_quant",
                "rungs": {"r2b_ada": {"available": True, "reason": None}},
            },
            "fp8_e4m3_b128": {
                "codec_id": int(wc["fp8_e4m3_b128"]["codec_id"]),
                "prefill_role": None,
                "decode_role": None,
                "required_basis": "NONE",
                "norm_role": "norm_quant",
                "rungs": {"r2b_ada": {"available": False, "reason": "not emitted"}},
            },
        },
        "rungs": {"r2b_ada": {"anchor_sm": "sm_89", "role_tables": role_tables}},
    }
    (bdir / "bundle_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return bdir, manifest


def _clone_mutated_bundle(src_dir: Path, dst_dir: Path) -> None:
    if dst_dir.exists():
        shutil.rmtree(dst_dir)
    shutil.copytree(src_dir, dst_dir)


class LinearExecAndAbiGatesTests(unittest.TestCase):
    _live_tmp: tempfile.TemporaryDirectory[str] | None = None
    _live_drv: Path | None = None
    _live_bdir: Path | None = None

    @classmethod
    def tearDownClass(cls) -> None:
        if cls._live_tmp is not None:
            cls._live_tmp.cleanup()
            cls._live_tmp = None
        cls._live_drv = None
        cls._live_bdir = None

    @classmethod
    def _ensure_live_driver(cls) -> tuple[Path, Path]:
        if cls._live_drv is not None and cls._live_bdir is not None:
            return cls._live_drv, cls._live_bdir
        dev = probe_live_cuda_device()
        nvcc = shutil.which("nvcc")
        cc = shutil.which("cc")
        cxx = shutil.which("c++")
        if dev is None or int(dev.get("sm_num") or 0) < 89 or not nvcc or not cc or not cxx:
            raise unittest.SkipTest("requires live sm_89+ GPU, nvcc, cc, and c++")

        wc = load_codecs_cfg()["weight_codecs"]
        specs = [
            ("proj", "imma", "int4_g128", "int4_g128"),
            ("proj_decode", "gemv", "int4_g128", "int4_g128"),
            ("proj_fq2", "imma", "fq2", "fq2"),
            ("proj_decode_fq2", "gemv", "fq2", "fq2"),
            ("proj_fq4", "imma", "fq4", "fq4"),
            ("proj_decode_fq4", "gemv", "fq4", "fq4"),
        ]
        cls._live_tmp = tempfile.TemporaryDirectory(prefix="cg_lin_live_")
        root = Path(cls._live_tmp.name)
        bdir = root / "bundle"
        common = bdir / "common"
        r_ada = bdir / "rungs" / "r2b_ada"
        common.mkdir(parents=True)
        r_ada.mkdir(parents=True)

        roles_spec: dict[str, dict[str, Any]] = {}
        role_tables: dict[str, dict[str, Any]] = {}
        kernels: list[dict[str, Any]] = []
        for role, op, quant, wcodec in specs:
            cu_p = r_ada / f"{role}.cu"
            res = run_codegen(op=op, quant=quant, sm="sm_89", io_dtype="i8_ue8m7", out_path=cu_p, verify=False)
            sym = str(res["kernel_name"])
            src = cu_p.read_text(encoding="utf-8")
            abi = extract_global_c_abi(src, sym)
            if abi is None:
                raise AssertionError(f"Missing ABI for {role} ({sym})")
            fb_p = r_ada / f"{role}.fatbin"
            nv = subprocess.run(
                [nvcc, "-fatbin", "-O3", "-std=c++20", "-gencode", "arch=compute_89,code=sm_89", str(cu_p), "-o", str(fb_p)],
                text=True, capture_output=True, check=False, timeout=120,
            )
            if nv.returncode != 0:
                raise AssertionError(f"nvcc fatbin failed for {role}:\n{nv.stderr}")
            pol = res["selected_policy"]
            bm = int(pol.get("bm") or 64)
            bn = int(pol.get("bn") or 64)
            bk = int(pol.get("bk") or 64)
            threads = int(pol.get("threads") or 128)
            min_ctas = int(pol.get("min_ctas") or 2)
            max_regs = int(pol.get("max_regs") or 128)
            static_smem = int(pol.get("static_smem_bytes") or 0)
            feats = ["imma_s8", "cp_async"] if op == "imma" else ["dp4a"]
            var = {
                "symbol": sym,
                "path": f"rungs/r2b_ada/{role}.cu",
                "tile": {"bm": bm, "bn": bn, "bk": bk, "stages": 2, "group_m": 8, "split_k": 1},
                "launch": {
                    "threads_per_cta": threads,
                    "min_blocks_per_sm": min_ctas,
                    "max_regs": max_regs,
                    "static_smem_bytes": static_smem,
                    "dyn_smem_bytes": 0,
                },
                "regime_bounds": {"min_m": 1, "max_m": 128},
                "required_isa_features": feats,
                "required_isa_mask": isa_features_to_mask(feats),
                "abi_sha256": compute_abi_sha256(abi),
            }
            var["config_sha256"] = compute_config_sha256(var)
            role_tables[role] = {"variants": [var], "table_sha256": compute_table_sha256([var])}
            roles_spec[role] = {
                "op": op,
                "mode": quant,
                "weight_codec": wcodec,
                "codec_id": int(wc[wcodec]["codec_id"]),
                "c_abi_params": abi,
                "abi_sha256": compute_abi_sha256(abi),
            }
            kernels.append({
                "role": role,
                "path": f"rungs/r2b_ada/{role}.cu",
                "decls": [(sym, "")],
                "threads": threads,
                "min_ctas": min_ctas,
                "max_regs": max_regs,
                "static_smem_bytes": static_smem,
                "mode": quant,
                "kernel_name": sym,
            })

        (common / "cg_bundle_api.h").write_text(render_cg_bundle_api_h(), encoding="utf-8")
        (common / "cg_codec_abi.h").write_text(render_cg_codec_abi_h(), encoding="utf-8")
        (common / "cg_requant_abi.h").write_text(render_cg_requant_abi_h(), encoding="utf-8")
        (common / "cg_codec_table.c").write_text(render_cg_codec_table_c(), encoding="utf-8")
        (common / "cg_requant_table.c").write_text(render_cg_requant_table_c(), encoding="utf-8")
        (common / "cg_runtime_loader.h").write_text(render_cg_runtime_loader_h(), encoding="utf-8")
        (common / "cg_runtime_loader.c").write_text(
            render_cg_runtime_loader_c(
                emitted_rungs=["r2b_ada"],
                rung_meta={"r2b_ada": {"anchor_sm": "sm_89", "sm_num": 89, "kernels": kernels, "role_tables": role_tables}},
            ),
            encoding="utf-8",
        )
        (common / "cg_pipeline_api.h").write_text(render_cg_pipeline_api_h(roles_spec=roles_spec), encoding="utf-8")
        (common / "cg_pipeline_exec.c").write_text(render_cg_pipeline_exec_c(roles_spec=roles_spec), encoding="utf-8")

        lib_so = root / "libcg_runtime.so"
        c_bld = subprocess.run(
            [
                cc, "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC",
                f"-I{common}",
                str(common / "cg_runtime_loader.c"),
                str(common / "cg_codec_table.c"),
                str(common / "cg_requant_table.c"),
                str(common / "cg_pipeline_exec.c"),
                "-ldl", "-o", str(lib_so),
            ],
            text=True, capture_output=True, check=False,
        )
        if c_bld.returncode != 0:
            raise AssertionError(f"libcg_runtime.so build failed:\n{c_bld.stderr}")

        drv_cpp = root / "drv.cpp"
        drv_exe = root / "drv"
        drv_cpp.write_text(_LIVE_DRIVER_CPP, encoding="utf-8")
        d_bld = subprocess.run(
            [
                cxx, "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror",
                f"-I{common}", str(drv_cpp),
                f"-L{root}", f"-Wl,-rpath,{root}", "-lcg_runtime", "-ldl", "-o", str(drv_exe),
            ],
            text=True, capture_output=True, check=False,
        )
        if d_bld.returncode != 0:
            raise AssertionError(f"driver build failed:\n{d_bld.stderr}")

        cls._live_drv = drv_exe
        cls._live_bdir = bdir
        return drv_exe, bdir

    def _run_live_mode(self, mode: str) -> str:
        drv_exe, bdir = self._ensure_live_driver()
        run = subprocess.run([str(drv_exe), str(bdir), mode], text=True, capture_output=True, check=False, timeout=90)
        self.assertEqual(run.returncode, 0, f"live driver ({mode}) failed:\nstdout={run.stdout}\nstderr={run.stderr}")
        self.assertIn(f"LINEAR_EXEC_{mode}: PASS", run.stdout)
        return run.stdout

    def test_runtime_set_last_error_and_legacy_pipeline_exec_compat(self) -> None:
        cc = shutil.which("cc")
        if not cc:
            self.skipTest("requires cc compiler")
        rt_h = render_cg_runtime_loader_h()
        rt_c = render_cg_runtime_loader_c(emitted_rungs=[], rung_meta={})
        self.assertIn("void cg_runtime_set_last_error(const char* msg);", rt_h)
        self.assertIn("void cg_runtime_set_last_error(const char* msg)", rt_c)

        with tempfile.TemporaryDirectory(prefix="cg_legacy_pipe_") as td:
            p = Path(td)
            (p / "cg_bundle_api.h").write_text(render_cg_bundle_api_h(), encoding="utf-8")
            (p / "cg_runtime_loader.h").write_text(rt_h, encoding="utf-8")
            (p / "cg_runtime_loader.c").write_text(rt_c, encoding="utf-8")
            roles_spec: dict[str, dict[str, Any]] = {}
            (p / "cg_pipeline_api.h").write_text(render_cg_pipeline_api_h(roles_spec=roles_spec), encoding="utf-8")
            (p / "cg_pipeline_exec.c").write_text(render_cg_pipeline_exec_c(roles_spec=roles_spec), encoding="utf-8")
            probe_c = p / "probe.c"
            probe_c.write_text(
                '#include "cg_runtime_loader.h"\n'
                '#include <string.h>\n'
                'int main(void) {\n'
                '    cg_runtime_set_last_error("linear_err_check");\n'
                '    if (strcmp(cg_last_error_str(NULL), "linear_err_check") != 0) return 1;\n'
                '    cg_runtime_set_last_error(NULL);\n'
                '    if (cg_last_error_str(NULL)[0] != \'\\0\') return 2;\n'
                '    return 0;\n'
                '}\n',
                encoding="utf-8",
            )
            comp = subprocess.run(
                [cc, "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror", f"-I{p}", str(probe_c), str(p / "cg_runtime_loader.c"), str(p / "cg_pipeline_exec.c"), "-ldl", "-o", str(p / "probe")],
                text=True, capture_output=True, check=False,
            )
            self.assertEqual(comp.returncode, 0, comp.stderr)
            run = subprocess.run([str(p / "probe")], text=True, capture_output=True, check=False)
            self.assertEqual(run.returncode, 0, run.stderr)

    def test_linear_exec_abi_and_arg_mismatch_errors(self) -> None:
        self._run_live_mode("abi")

    def test_linear_exec_basis_mismatch_errors(self) -> None:
        self._run_live_mode("basis")

    def test_linear_exec_dtype_mismatch_errors(self) -> None:
        self._run_live_mode("dtype")

    def test_linear_exec_live_int4_fq2_fq4_graph_parity(self) -> None:
        out = self._run_live_mode("live")
        for label in ("int4_g128", "fq2", "fq4"):
            for m_tok in (1, 16):
                m_cos = re.search(rf"CASE {label} M={m_tok} cos=([0-9.]+) graph=BIT_EXACT", out)
                self.assertIsNotNone(m_cos, f"Missing live result for {label} M={m_tok}:\n{out}")
                self.assertGreaterEqual(float(m_cos.group(1)), 0.999, out)

    def test_bundle_abi_layout_mismatch_gate_tamper(self) -> None:
        with tempfile.TemporaryDirectory(prefix="cg_abi_gate_") as td:
            root = Path(td)
            base_dir, base_man = _write_synthetic_gate_bundle(root)
            ok = verify_bundle(base_dir, strict=False)
            self.assertTrue(ok["passed"], f"Baseline failed: {ok['failures']}")

            # 1. Tamper codec_abi_sha256
            d1 = root / "tamper_sha"
            _clone_mutated_bundle(base_dir, d1)
            (d1 / "common" / "cg_codec_abi.h").write_text(
                (d1 / "common" / "cg_codec_abi.h").read_text(encoding="utf-8") + "\n/* tampered */\n",
                encoding="utf-8",
            )
            r1 = verify_bundle(d1, strict=False)
            self.assertFalse(r1["passed"])
            self.assertTrue(any("BUNDLE_ABI_LAYOUT_MISMATCH" in f for f in r1["failures"]), r1["failures"])

            # 2. Tamper CgWeightDesc sizeof with re-sealed SHA (proves sizeof check itself runs!)
            d2 = root / "tamper_c_size"
            _clone_mutated_bundle(base_dir, d2)
            ch = (d2 / "common" / "cg_codec_abi.h").read_text(encoding="utf-8").replace(
                "sizeof(CgWeightDesc) == 192u", "sizeof(CgWeightDesc) == 188u"
            )
            (d2 / "common" / "cg_codec_abi.h").write_text(ch, encoding="utf-8")
            m2 = copy.deepcopy(base_man)
            m2["common"]["codec_abi_sha256"] = hashlib.sha256(ch.encode("utf-8")).hexdigest()
            (d2 / "bundle_manifest.json").write_text(json.dumps(m2, indent=2), encoding="utf-8")
            r2 = verify_bundle(d2, strict=False)
            self.assertFalse(r2["passed"])
            self.assertTrue(any("BUNDLE_ABI_LAYOUT_MISMATCH" in f and "CgWeightDesc" in f for f in r2["failures"]), r2["failures"])

            # 3. Tamper Python binding struct size
            d3 = root / "tamper_py"
            _clone_mutated_bundle(base_dir, d3)
            py_p = d3 / "bindings" / "python" / "cg_codec_ffi.py"
            py_p.write_text(py_p.read_text(encoding="utf-8").replace("== 120", "== 116"), encoding="utf-8")
            r3 = verify_bundle(d3, strict=False)
            self.assertFalse(r3["passed"])
            self.assertTrue(any("BUNDLE_ABI_LAYOUT_MISMATCH" in f and "CgRequantDesc" in f for f in r3["failures"]), r3["failures"])

            # 4. Tamper Rust binding struct size
            d4 = root / "tamper_rs"
            _clone_mutated_bundle(base_dir, d4)
            rs_p = d4 / "bindings" / "rust" / "cg_ffi.rs"
            rs_p.write_text(rs_p.read_text(encoding="utf-8").replace("CgHessianView>() == 88", "CgHessianView>() == 84"), encoding="utf-8")
            r4 = verify_bundle(d4, strict=False)
            self.assertFalse(r4["passed"])
            self.assertTrue(any("BUNDLE_ABI_LAYOUT_MISMATCH" in f and "CgHessianView" in f for f in r4["failures"]), r4["failures"])

    def test_bundle_mixed_bpw_dispatch_broken_gate_tamper(self) -> None:
        with tempfile.TemporaryDirectory(prefix="cg_disp_gate_") as td:
            root = Path(td)
            base_dir, base_man = _write_synthetic_gate_bundle(root)
            ok = verify_bundle(base_dir, strict=False)
            self.assertTrue(ok["passed"], f"Baseline failed: {ok['failures']}")

            # 1. Drop proj_fq2 from rung role_tables while available=true
            d1 = root / "drop_rtab"
            _clone_mutated_bundle(base_dir, d1)
            m1 = copy.deepcopy(base_man)
            del m1["rungs"]["r2b_ada"]["role_tables"]["proj_fq2"]
            (d1 / "bundle_manifest.json").write_text(json.dumps(m1, indent=2), encoding="utf-8")
            r1 = verify_bundle(d1, strict=False)
            self.assertFalse(r1["passed"])
            self.assertTrue(any("BUNDLE_MIXED_BPW_DISPATCH_BROKEN" in f and "proj_fq2" in f for f in r1["failures"]), r1["failures"])

            # 2. Remove C11 dispatch entry from cg_pipeline_exec.c
            d2 = root / "drop_case"
            _clone_mutated_bundle(base_dir, d2)
            ep = d2 / "common" / "cg_pipeline_exec.c"
            ep.write_text(ep.read_text(encoding="utf-8").replace("case 36u:", "case 254u:"), encoding="utf-8")
            r2 = verify_bundle(d2, strict=False)
            self.assertFalse(r2["passed"])
            self.assertTrue(any("BUNDLE_MIXED_BPW_DISPATCH_BROKEN" in f and "fq2" in f for f in r2["failures"]), r2["failures"])

            # 3. Corrupt codec_id in codec_dispatch_table
            d3 = root / "bad_cid"
            _clone_mutated_bundle(base_dir, d3)
            m3 = copy.deepcopy(base_man)
            m3["codec_dispatch_table"]["fq2"]["codec_id"] = 99
            (d3 / "bundle_manifest.json").write_text(json.dumps(m3, indent=2), encoding="utf-8")
            r3 = verify_bundle(d3, strict=False)
            self.assertFalse(r3["passed"])
            self.assertTrue(any("BUNDLE_MIXED_BPW_DISPATCH_BROKEN" in f and "codec_id" in f for f in r3["failures"]), r3["failures"])

            # 4. Drop norm_rot_quant from roles_spec
            d4 = root / "drop_norm"
            _clone_mutated_bundle(base_dir, d4)
            m4 = copy.deepcopy(base_man)
            del m4["roles_spec"]["norm_rot_quant"]
            (d4 / "bundle_manifest.json").write_text(json.dumps(m4, indent=2), encoding="utf-8")
            r4 = verify_bundle(d4, strict=False)
            self.assertFalse(r4["passed"])
            self.assertTrue(any("BUNDLE_MIXED_BPW_DISPATCH_BROKEN" in f and "norm_rot_quant" in f for f in r4["failures"]), r4["failures"])


if __name__ == "__main__":
    unittest.main()

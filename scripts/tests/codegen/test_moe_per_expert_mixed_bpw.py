"""Live RTX 4060 Ti tests for GPU-side per-expert mixed-bpw MoE execution (`cg_moe_linear_exec`)."""
from __future__ import annotations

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

from gpu_diag_lib.codegen_bundle_gate import verify_bundle  # noqa: E402
from gpu_diag_lib.codegen_multirung import emit_multirung_bundle  # noqa: E402
from gpu_diag_lib.codegen_tool import run_codegen  # noqa: E402
from gpu_diag_lib.cuda_caps import probe_live_cuda_device  # noqa: E402
from gpu_diag_lib.ptxas_tool import nvcc_arch_flags  # noqa: E402

_MOE_LIVE_DRIVER_CPP = r"""
#include "cg_codec_abi.h"
#include "cg_runtime_loader.h"

#include <algorithm>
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

static uint32_t h_fitq2_u8x4(const uint32_t* tile, int r, int tg) {
    int step = (r * 16 + tg * 4) / 4;
    constexpr uint32_t wc = 16u, ksc = 8u, l = 32u;
    uint32_t b_tot = wc * 32u;
    uint32_t first = static_cast<uint32_t>(step + 1) * ksc + (b_tot - l);
    if (first >= b_tot) first -= b_tot;
    uint32_t wi = first >> 5u, off = first & 31u;
    uint64_t comb = (static_cast<uint64_t>(tile[wi]) << 32u) | static_cast<uint64_t>(tile[(wi + 1u == wc) ? 0u : (wi + 1u)]);
    uint32_t st = static_cast<uint32_t>((comb >> (64u - off - l)) & 0xFFFFFFFFULL);
    uint32_t ph = static_cast<uint32_t>(step) & 3u;
    uint32_t a = st * h_k0(ph);
    uint32_t b = st * h_k1(ph);
    return (a - 15u * ((a >> 4u) & 0x0F0F0F0Fu)) + (b & 0x0F0F0F0Fu);
}

static void fwht128_fp64(const double* in, double* out) {
    for (int i = 0; i < 128; ++i) out[i] = in[i];
    for (int len = 1; len < 128; len <<= 1) {
        for (int i = 0; i < 128; i += (len << 1)) {
            for (int j = 0; j < len; ++j) {
                double u = out[i + j];
                double v = out[i + j + len];
                out[i + j] = u + v;
                out[i + j + len] = u - v;
            }
        }
    }
    double inv = 1.0 / std::sqrt(128.0);
    for (int i = 0; i < 128; ++i) out[i] *= inv;
}

static double cosine_sim(const std::vector<double>& a, const std::vector<double>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += a[i] * b[i];
        na += a[i] * a[i];
        nb += b[i] * b[i];
    }
    return (na > 0.0 && nb > 0.0) ? (dot / std::sqrt(na * nb)) : 0.0;
}

static uint64_t align16(uint64_t x) {
    return (x + 15ULL) & ~15ULL;
}

static uint64_t calc_moe_scratch(int E, int S, int N, int K, bool y_i8) {
    uint64_t off = 0;
    off = align16(off + static_cast<uint64_t>(E) * 4u);
    off = align16(off + static_cast<uint64_t>(E) * static_cast<uint64_t>(S) * 4u);
    off = align16(off + static_cast<uint64_t>(S) * static_cast<uint64_t>(K));
    off = align16(off + static_cast<uint64_t>(S) * 4u);
    off = align16(off + static_cast<uint64_t>(S) * 4u);
    off = align16(off + static_cast<uint64_t>(S) * static_cast<uint64_t>(N) * (y_i8 ? 1u : 4u));
    if (y_i8) off = align16(off + static_cast<uint64_t>(S) * static_cast<uint64_t>(N / 128) * 2u);
    return off;
}

struct ExpertHostGpu {
    int is_fq2 = 0;
    CgWeightDesc desc{};
    std::vector<double> w_ref;
    uint64_t d_w = 0, d_sc = 0, d_aux = 0;
};

static int check_rc(const CgRuntimeCtx* ctx, int32_t got, int32_t exp, const char* lbl) {
    if (got != exp) {
        std::fprintf(stderr, "ERR_FAIL %s: got=%d exp=%d msg='%s'\n", lbl, got, exp, cg_last_error_str(ctx));
        return 1;
    }
    if (exp < 0) {
        const char* m = cg_last_error_str(ctx);
        if (!m || !m[0]) {
            std::fprintf(stderr, "ERR_EMPTY_MSG %s\n", lbl);
            return 1;
        }
    }
    return 0;
}

static int compare_outputs(
    const char* tag, int S, int N, int K,
    const std::vector<float>& h_x,
    const std::vector<ExpertHostGpu>& exps,
    const std::vector<int32_t>& h_se,
    const std::vector<float>& h_rw,
    const std::vector<int8_t>& h_yq,
    const std::vector<uint16_t>& h_ys
) {
    int n_g = N / 128;
    std::vector<double> all_got(static_cast<size_t>(S) * N), all_ref(static_cast<size_t>(S) * N);
    std::vector<double> rel_errs;
    rel_errs.reserve(static_cast<size_t>(S) * N);
    int rc = 0;
    for (int s = 0; s < S; ++s) {
        int e = h_se[s];
        double rw = static_cast<double>(h_rw[s]);
        std::vector<double> x_row(K);
        for (int k = 0; k < K; ++k) x_row[k] = static_cast<double>(h_x[static_cast<size_t>(s) * K + k]);
        std::vector<double> x_eff(K);
        if (exps[e].is_fq2) {
            for (int c = 0; c < K; c += 128) fwht128_fp64(x_row.data() + c, x_eff.data() + c);
        } else {
            x_eff = x_row;
        }
        std::vector<double> s_got(N), s_ref(N);
        double sq = 0.0;
        for (int n = 0; n < N; ++n) {
            double sc = static_cast<double>(ue8m7_to_f32(h_ys[static_cast<size_t>(s) * n_g + (n / 128)]));
            double g = static_cast<double>(h_yq[static_cast<size_t>(s) * N + n]) * sc;
            double acc = 0.0;
            const double* wr = exps[e].w_ref.data() + static_cast<size_t>(n) * K;
            for (int k = 0; k < K; ++k) acc += x_eff[k] * wr[k];
            double rf = acc * rw;
            s_got[n] = g;
            s_ref[n] = rf;
            all_got[static_cast<size_t>(s) * N + n] = g;
            all_ref[static_cast<size_t>(s) * N + n] = rf;
            sq += rf * rf;
        }
        double rms = std::sqrt(sq / static_cast<double>(N)) + 1e-6;
        for (int n = 0; n < N; ++n) rel_errs.push_back(std::fabs(s_got[n] - s_ref[n]) / rms);
        double scos = cosine_sim(s_got, s_ref);
        if (std::fabs(rw) > 0.0 && (!std::isfinite(scos) || scos < 0.999)) {
            std::fprintf(stderr, "SLOT_COS_FAIL %s slot=%d expert=%d fq2=%d rw=%.3f cos=%.6f\n", tag, s, e, exps[e].is_fq2, rw, scos);
            rc = 1;
        }
    }
    std::sort(rel_errs.begin(), rel_errs.end());
    size_t p999_idx = std::min(rel_errs.size() - 1, static_cast<size_t>(std::floor(0.999 * static_cast<double>(rel_errs.size() - 1))));
    double tail_p999 = rel_errs[p999_idx];
    double cos_all = cosine_sim(all_got, all_ref);
    std::printf("%s cos=%.6f tail_p999=%.6f\n", tag, cos_all, tail_p999);
    if (!std::isfinite(cos_all) || cos_all < 0.999 || !std::isfinite(tail_p999) || tail_p999 >= 0.05) {
        std::fprintf(stderr, "PARITY_FAIL %s cos=%.6f tail_p999=%.6f\n", tag, cos_all, tail_p999);
        rc = 1;
    }
    return rc;
}

int main(int argc, char** argv) {
    if (argc < 3) return 2;
    const char* bundle_dir = argv[1];
    const char* mode = argv[2];
    CgRuntimeCtx* ctx = nullptr;
    if (cg_runtime_open(0, bundle_dir, nullptr, &ctx) != 0 || !ctx) {
        std::fprintf(stderr, "open failed: %s\n", cg_last_error_str(nullptr));
        return 3;
    }
    void* stream = nullptr;
    if (cg_runtime_stream_create(ctx, &stream) != 0) return 4;

    constexpr int E = 8, S = 8, N = 256, K = 256;
    uint64_t rng = 0x517CC1B727220A95ULL;
    std::vector<ExpertHostGpu> exps(E);
    std::vector<CgWeightDesc> tbl(E);
    for (int e = 0; e < E; ++e) {
        exps[e].is_fq2 = (e < 4) ? 1 : 0;
        exps[e].w_ref.assign(static_cast<size_t>(N) * K, 0.0);
        CgWeightDesc w{};
        w.struct_size = static_cast<uint32_t>(sizeof(CgWeightDesc));
        w.abi_version = CG_CODEC_ABI_VERSION;
        w.n_rows = N;
        w.k_cols = K;
        if (exps[e].is_fq2) {
            int n_tn = N / 16, n_tk = K / 16;
            std::vector<uint32_t> wt(static_cast<size_t>(n_tn) * n_tk * 16u);
            for (auto& u : wt) u = static_cast<uint32_t>(sm64(rng));
            std::vector<float> h_ws(N);
            for (int n = 0; n < N; ++n) h_ws[n] = 0.04f + 0.01f * static_cast<float>((n + e) & 7);
            for (int tn = 0; tn < n_tn; ++tn) {
                for (int tk = 0; tk < n_tk; ++tk) {
                    const uint32_t* tile = wt.data() + (static_cast<size_t>(tn) * n_tk + tk) * 16u;
                    for (int r = 0; r < 16; ++r) {
                        int n = tn * 16 + r;
                        for (int tg = 0; tg < 4; ++tg) {
                            uint32_t p = h_fitq2_u8x4(tile, r, tg);
                            for (int j = 0; j < 4; ++j) {
                                int k = tk * 16 + tg * 4 + j;
                                double wq = static_cast<double>((p >> (j * 8)) & 0xFFu) - 22.5;
                                exps[e].w_ref[static_cast<size_t>(n) * K + k] = wq * 0.12524486 * static_cast<double>(h_ws[n]);
                            }
                        }
                    }
                }
            }
            cg_runtime_alloc(ctx, wt.size() * 4u, &exps[e].d_w);
            cg_runtime_alloc(ctx, h_ws.size() * 4u, &exps[e].d_sc);
            cg_runtime_memcpy_h2d(ctx, exps[e].d_w, wt.data(), wt.size() * 4u);
            cg_runtime_memcpy_h2d(ctx, exps[e].d_sc, h_ws.data(), h_ws.size() * 4u);
            w.codec_id = 36u;
            w.basis_id = CG_BASIS_FWHT_128;
            w.layout_id = CG_LAYOUT_TILE_16X16;
            w.data_ptr = exps[e].d_w;
            w.scales_ptr = exps[e].d_sc;
        } else {
            int k_b32 = K / 32, n_g = K / 128;
            std::vector<uint8_t> hw(static_cast<size_t>(N) * k_b32 * 16u, 0u);
            std::vector<uint16_t> h_gsc(static_cast<size_t>(N) * n_g);
            std::vector<uint16_t> h_rsc(N, f32_to_f16(1.0f));
            for (int n = 0; n < N; ++n) {
                for (int g = 0; g < n_g; ++g) h_gsc[static_cast<size_t>(n) * n_g + g] = f32_to_f16(0.05f + 0.01f * static_cast<float>((n + g + e) & 7));
                for (int b = 0; b < k_b32; ++b) {
                    float sc = f16_to_f32(h_gsc[static_cast<size_t>(n) * n_g + (b / 4)]);
                    uint8_t* dst = hw.data() + (static_cast<size_t>(n) * k_b32 + b) * 16u;
                    for (int i = 0; i < 16; ++i) {
                        uint8_t lo = static_cast<uint8_t>(sm64(rng) & 15u);
                        uint8_t hi = static_cast<uint8_t>(sm64(rng) & 15u);
                        dst[i] = static_cast<uint8_t>(lo | (hi << 4));
                        exps[e].w_ref[static_cast<size_t>(n) * K + b * 32 + i] = static_cast<double>(static_cast<int>(lo) - 8) * sc;
                        exps[e].w_ref[static_cast<size_t>(n) * K + b * 32 + 16 + i] = static_cast<double>(static_cast<int>(hi) - 8) * sc;
                    }
                }
            }
            cg_runtime_alloc(ctx, hw.size(), &exps[e].d_w);
            cg_runtime_alloc(ctx, h_rsc.size() * 2u, &exps[e].d_sc);
            cg_runtime_alloc(ctx, h_gsc.size() * 2u, &exps[e].d_aux);
            cg_runtime_memcpy_h2d(ctx, exps[e].d_w, hw.data(), hw.size());
            cg_runtime_memcpy_h2d(ctx, exps[e].d_sc, h_rsc.data(), h_rsc.size() * 2u);
            cg_runtime_memcpy_h2d(ctx, exps[e].d_aux, h_gsc.data(), h_gsc.size() * 2u);
            w.codec_id = 20u;
            w.basis_id = CG_BASIS_NONE;
            w.layout_id = CG_LAYOUT_FLAT_K16B;
            w.data_ptr = exps[e].d_w;
            w.scales_ptr = exps[e].d_sc;
            w.aux_ptr = exps[e].d_aux;
        }
        exps[e].desc = w;
        tbl[e] = w;
    }

    std::vector<float> h_x(static_cast<size_t>(S) * K);
    for (size_t i = 0; i < h_x.size(); ++i) {
        h_x[i] = static_cast<float>(static_cast<int>(sm64(rng) % 2001u) - 1000) * 0.002f;
    }
    std::vector<int32_t> h_se_a = {0, 4, 1, 5, 0, 6, 3, 7};
    std::vector<float>   h_rw_a = {0.75f, 0.50f, -0.40f, 1.15f, 0.30f, 0.85f, -0.60f, 0.95f};
    std::vector<int32_t> h_se_b = {5, 2, 7, 0, 4, 4, 1, 6};
    std::vector<float>   h_rw_b = {1.10f, -0.80f, 0.45f, 0.65f, 0.55f, -0.35f, 0.90f, 0.70f};

    uint64_t scr_bytes = calc_moe_scratch(E, S, N, K, true);
    uint64_t d_x = 0, d_se = 0, d_rw = 0, d_yq = 0, d_ys = 0, d_scr = 0;
    cg_runtime_alloc(ctx, h_x.size() * 4u, &d_x);
    cg_runtime_alloc(ctx, S * 4u, &d_se);
    cg_runtime_alloc(ctx, S * 4u, &d_rw);
    cg_runtime_alloc(ctx, S * N, &d_yq);
    cg_runtime_alloc(ctx, S * (N / 128) * 2u, &d_ys);
    cg_runtime_alloc(ctx, scr_bytes, &d_scr);
    cg_runtime_memcpy_h2d(ctx, d_x, h_x.data(), h_x.size() * 4u);
    cg_runtime_memcpy_h2d(ctx, d_se, h_se_a.data(), S * 4u);
    cg_runtime_memcpy_h2d(ctx, d_rw, h_rw_a.data(), S * 4u);
    cg_runtime_memset_zero(ctx, d_yq, S * N);
    cg_runtime_memset_zero(ctx, d_ys, S * (N / 128) * 2u);

    CgActDesc x_desc{};
    x_desc.struct_size = static_cast<uint32_t>(sizeof(CgActDesc));
    x_desc.abi_version = CG_CODEC_ABI_VERSION;
    x_desc.dtype_id = CG_DTYPE_FP32;
    x_desc.basis_id = CG_BASIS_NONE;
    x_desc.m_tokens = S;
    x_desc.dim = K;
    x_desc.data_ptr = d_x;

    CgActDesc y_desc{};
    y_desc.struct_size = static_cast<uint32_t>(sizeof(CgActDesc));
    y_desc.abi_version = CG_CODEC_ABI_VERSION;
    y_desc.dtype_id = CG_DTYPE_I8_UE8M7;
    y_desc.basis_id = CG_BASIS_NONE;
    y_desc.m_tokens = S;
    y_desc.dim = N;
    y_desc.data_ptr = d_yq;
    y_desc.scales_ptr = d_ys;

    CgLinearOpts opts{};
    opts.struct_size = static_cast<uint32_t>(sizeof(CgLinearOpts));
    opts.abi_version = CG_CODEC_ABI_VERSION;
    opts.mix_scale = 1.0f;

    int rc = 0;
    if (std::strcmp(mode, "negatives") == 0) {
        rc |= check_rc(ctx, cg_moe_linear_exec(nullptr, &x_desc, tbl.data(), E, d_se, d_rw, S, &y_desc, d_scr, scr_bytes, &opts, stream), CG_ERR_INVALID_ARG, "null_ctx");
        rc |= check_rc(ctx, cg_moe_linear_exec(ctx, &x_desc, tbl.data(), 0, d_se, d_rw, S, &y_desc, d_scr, scr_bytes, &opts, stream), CG_ERR_INVALID_ARG, "zero_experts");
        rc |= check_rc(ctx, cg_moe_linear_exec(ctx, &x_desc, tbl.data(), E, 0u, d_rw, S, &y_desc, d_scr, scr_bytes, &opts, stream), CG_ERR_INVALID_ARG, "null_slot_experts");
        rc |= check_rc(ctx, cg_moe_linear_exec(ctx, &x_desc, tbl.data(), E, d_se, d_rw, S, &y_desc, d_scr, scr_bytes - 1u, &opts, stream), CG_ERR_SCRATCH_TOO_SMALL, "scratch_too_small");
        rc |= check_rc(ctx, cg_moe_linear_exec(ctx, &x_desc, tbl.data(), E, d_se, d_rw, S, &y_desc, d_scr + 4u, scr_bytes, &opts, stream), CG_ERR_INVALID_ARG, "unaligned_scratch");
        CgActDesc x_bad_ver = x_desc; x_bad_ver.abi_version = 99u;
        rc |= check_rc(ctx, cg_moe_linear_exec(ctx, &x_bad_ver, tbl.data(), E, d_se, d_rw, S, &y_desc, d_scr, scr_bytes, &opts, stream), CG_ERR_ABI_MISMATCH, "bad_x_abi_ver");
        std::vector<CgWeightDesc> tbl_bad = tbl; tbl_bad[0].abi_version = 99u;
        rc |= check_rc(ctx, cg_moe_linear_exec(ctx, &x_desc, tbl_bad.data(), E, d_se, d_rw, S, &y_desc, d_scr, scr_bytes, &opts, stream), CG_ERR_ABI_MISMATCH, "bad_w_abi_ver");
        tbl_bad = tbl; tbl_bad[0].codec_id = 0u;
        rc |= check_rc(ctx, cg_moe_linear_exec(ctx, &x_desc, tbl_bad.data(), E, d_se, d_rw, S, &y_desc, d_scr, scr_bytes, &opts, stream), CG_ERR_INVALID_CODEC, "bad_codec_zero");
        CgActDesc x_bad_basis = x_desc; x_bad_basis.basis_id = CG_BASIS_KRON_FWHT;
        rc |= check_rc(ctx, cg_moe_linear_exec(ctx, &x_bad_basis, tbl.data(), E, d_se, d_rw, S, &y_desc, d_scr, scr_bytes, &opts, stream), CG_ERR_BASIS_MISMATCH, "bad_basis_kron");
        CgActDesc y_alias = y_desc; y_alias.data_ptr = d_x;
        rc |= check_rc(ctx, cg_moe_linear_exec(ctx, &x_desc, tbl.data(), E, d_se, d_rw, S, &y_alias, d_scr, scr_bytes, &opts, stream), CG_ERR_INVALID_ARG, "alias_xy");
    } else {
        CgGraphExec* graph = nullptr;
        if (cg_runtime_graph_begin_capture(ctx, stream) != 0) return 10;
        rc |= check_rc(ctx, cg_moe_linear_exec(ctx, &x_desc, tbl.data(), E, d_se, d_rw, S, &y_desc, d_scr, scr_bytes, &opts, stream), CG_ERR_OK, "moe_capture");
        if (cg_runtime_graph_end_capture(ctx, stream, &graph) != 0 || !graph) return 11;

        if (cg_runtime_graph_launch(ctx, graph, stream) != 0 || cg_runtime_stream_sync(ctx, stream) != 0) return 12;
        std::vector<int8_t> h_yq1(S * N), h_yq2(S * N);
        std::vector<uint16_t> h_ys1(S * (N / 128)), h_ys2(S * (N / 128));
        cg_runtime_memcpy_d2h(ctx, h_yq1.data(), d_yq, h_yq1.size());
        cg_runtime_memcpy_d2h(ctx, h_ys1.data(), d_ys, h_ys1.size() * 2u);
        rc |= compare_outputs("ROUTE_A", S, N, K, h_x, exps, h_se_a, h_rw_a, h_yq1, h_ys1);

        if (std::strcmp(mode, "replay") == 0) {
            if (cg_runtime_graph_launch(ctx, graph, stream) != 0 || cg_runtime_stream_sync(ctx, stream) != 0) return 13;
            cg_runtime_memcpy_d2h(ctx, h_yq2.data(), d_yq, h_yq2.size());
            cg_runtime_memcpy_d2h(ctx, h_ys2.data(), d_ys, h_ys2.size() * 2u);
            if (std::memcmp(h_yq1.data(), h_yq2.data(), h_yq1.size()) != 0 ||
                std::memcmp(h_ys1.data(), h_ys2.data(), h_ys1.size() * 2u) != 0) {
                std::fprintf(stderr, "REPEAT_NOT_BIT_EXACT\n");
                rc = 1;
            }
            cg_runtime_memcpy_h2d(ctx, d_se, h_se_b.data(), S * 4u);
            cg_runtime_memcpy_h2d(ctx, d_rw, h_rw_b.data(), S * 4u);
            if (cg_runtime_graph_launch(ctx, graph, stream) != 0 || cg_runtime_stream_sync(ctx, stream) != 0) return 14;
            cg_runtime_memcpy_d2h(ctx, h_yq2.data(), d_yq, h_yq2.size());
            cg_runtime_memcpy_d2h(ctx, h_ys2.data(), d_ys, h_ys2.size() * 2u);
            rc |= compare_outputs("ROUTE_B", S, N, K, h_x, exps, h_se_b, h_rw_b, h_yq2, h_ys2);
        }
        cg_runtime_graph_destroy(ctx, graph);
    }

    for (int e = 0; e < E; ++e) {
        cg_runtime_free(ctx, exps[e].d_w);
        cg_runtime_free(ctx, exps[e].d_sc);
        if (exps[e].d_aux) cg_runtime_free(ctx, exps[e].d_aux);
    }
    cg_runtime_free(ctx, d_x);
    cg_runtime_free(ctx, d_se);
    cg_runtime_free(ctx, d_rw);
    cg_runtime_free(ctx, d_yq);
    cg_runtime_free(ctx, d_ys);
    cg_runtime_free(ctx, d_scr);
    cg_runtime_stream_destroy(ctx, stream);
    cg_runtime_close(ctx);
    if (rc == 0) std::printf("MOE_MIXED_%s: PASS\n", mode);
    return rc;
}
"""

_MOE_SANITIZE_DRIVER_CU = r"""
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <vector>
#include "bkt.cu"
#include "gath.cu"
#include "scat.cu"

int main() {
    constexpr int E = 4, S = 6, K = 256, N = 256;
    std::vector<int32_t> h_se = {0, 2, 0, 3, 2, 0};
    std::vector<float> h_rw = {0.75f, -0.5f, 0.0f, 1.25f, 0.4f, -1.0f};
    std::vector<float> h_xf(static_cast<size_t>(S) * K, 0.25f);
    std::vector<int8_t> h_xi(static_cast<size_t>(S) * K, 3);
    std::vector<float> h_xsc(S, 0.1f);
    std::vector<int8_t> h_yt_i8(static_cast<size_t>(S) * N, -5);
    std::vector<uint16_t> h_yts(static_cast<size_t>(S) * (N / 128), 0x3C00u);
    std::vector<float> h_yt_f32(static_cast<size_t>(S) * N, 1.5f);

    int32_t *d_se = nullptr, *d_cnt = nullptr, *d_sl = nullptr, *d_xs = nullptr;
    float *d_rw = nullptr, *d_xf = nullptr, *d_xsc = nullptr, *d_sa = nullptr, *d_yt_f = nullptr, *d_yo_f = nullptr;
    uint8_t *d_xi = nullptr, *d_yt_i = nullptr, *d_yo_i = nullptr;
    uint32_t *d_xg = nullptr;
    uint16_t *d_yts = nullptr, *d_yos = nullptr;

    cudaMalloc(&d_se, S * 4); cudaMalloc(&d_cnt, E * 4); cudaMalloc(&d_sl, E * S * 4); cudaMalloc(&d_xs, S * 4);
    cudaMalloc(&d_rw, S * 4); cudaMalloc(&d_xf, h_xf.size() * 4); cudaMalloc(&d_xsc, S * 4); cudaMalloc(&d_sa, S * 4);
    cudaMalloc(&d_xi, h_xi.size()); cudaMalloc(&d_xg, S * K);
    cudaMalloc(&d_yt_i, h_yt_i8.size()); cudaMalloc(&d_yo_i, h_yt_i8.size());
    cudaMalloc(&d_yts, h_yts.size() * 2); cudaMalloc(&d_yos, h_yts.size() * 2);
    cudaMalloc(&d_yt_f, h_yt_f32.size() * 4); cudaMalloc(&d_yo_f, h_yt_f32.size() * 4);

    cudaMemcpy(d_se, h_se.data(), S * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_rw, h_rw.data(), S * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_xf, h_xf.data(), h_xf.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_xi, h_xi.data(), h_xi.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_xsc, h_xsc.data(), S * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_yt_i, h_yt_i8.data(), h_yt_i8.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_yts, h_yts.data(), h_yts.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_yt_f, h_yt_f32.data(), h_yt_f32.size() * 4, cudaMemcpyHostToDevice);

    k_r2b_moe_gemm_bucket_slots<<<E, 32>>>(d_se, d_cnt, d_sl, S, E);
    for (int e = 0; e < E; ++e) {
        k_r2b_moe_gemm_gather_basis_quant<<<S, 128>>>(
            reinterpret_cast<const uint8_t*>(d_xf), nullptr, nullptr,
            d_cnt, d_sl, d_xg, d_sa, d_xs, e, S, K, 1, (e & 1)
        );
        k_r2b_moe_gemm_gather_basis_quant<<<S, 128>>>(
            d_xi, d_xsc, nullptr,
            d_cnt, d_sl, d_xg, d_sa, d_xs, e, S, K, 0, (e & 1)
        );
        k_r2b_moe_gemm_scatter_weighted<<<S, 128>>>(
            d_yt_i, d_yts, d_cnt, d_sl, d_rw, d_yo_i, d_yos, e, S, N, 1
        );
        k_r2b_moe_gemm_scatter_weighted<<<S, 128>>>(
            reinterpret_cast<const uint8_t*>(d_yt_f), nullptr, d_cnt, d_sl, d_rw,
            reinterpret_cast<uint8_t*>(d_yo_f), nullptr, e, S, N, 0
        );
    }
    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        std::fprintf(stderr, "CUDA_ERR: %s\n", cudaGetErrorString(err));
        return 1;
    }
    std::printf("MOE_SANITIZE_DRIVER: PASS\n");
    return 0;
}
"""


class MoePerExpertMixedBpwTests(unittest.TestCase):
    _td: tempfile.TemporaryDirectory[str]
    _bundle_dir: Path
    _driver_exe: Path

    @classmethod
    def setUpClass(cls) -> None:
        if probe_live_cuda_device() is None:
            raise RuntimeError("Live CUDA GPU required for MoE mixed-bpw parity tests")
        for tool in ("cmake", "g++", "nvcc"):
            if shutil.which(tool) is None:
                raise RuntimeError(f"Required build tool missing: {tool}")
        cls._td = tempfile.TemporaryDirectory(prefix="moe_mixed_bpw_")
        root = Path(cls._td.name)
        cls._bundle_dir = root / "bundle"
        emit_multirung_bundle(
            out_dir=cls._bundle_dir,
            rungs="r2b_ada",
            profile="llm_moe",
            weight_quants=["fq2", "int4_g128"],
            variants="regime",
            verify=True,
        )
        bdir = root / "build"
        subprocess.run(
            ["cmake", "-S", str(cls._bundle_dir), "-B", str(bdir), "-DCG_TARGET_RUNG=r2b_ada", "-DCMAKE_BUILD_TYPE=Release"],
            check=True,
            capture_output=True,
            text=True,
        )
        subprocess.run(
            ["cmake", "--build", str(bdir), "--target", "cg_runtime", "cg_fatbins", "-j4"],
            check=True,
            capture_output=True,
            text=True,
        )
        drv_cpp = root / "moe_driver.cpp"
        drv_cpp.write_text(_MOE_LIVE_DRIVER_CPP, encoding="utf-8")
        cls._driver_exe = root / "moe_driver"
        subprocess.run(
            [
                "g++", "-std=c++20", "-O2",
                f"-I{cls._bundle_dir / 'common'}",
                str(drv_cpp),
                f"-L{bdir}",
                f"-Wl,-rpath,{bdir}",
                "-lcg_runtime", "-ldl",
                "-o", str(cls._driver_exe),
            ],
            check=True,
            capture_output=True,
            text=True,
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls._td.cleanup()

    def test_01_live_mixed_bpw_fp64_parity(self) -> None:
        r = subprocess.run([str(self._driver_exe), str(self._bundle_dir), "parity"], check=False, capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, f"stdout:\n{r.stdout}\nstderr:\n{r.stderr}")
        self.assertIn("MOE_MIXED_parity: PASS", r.stdout)

    def test_02_cuda_graph_dynamic_routing_replay(self) -> None:
        exec_src = (SKILL_DIR / "templates" / "common" / "runtime" / "cg_moe_mixed_exec.c.tmpl").read_text(encoding="utf-8")
        for forbidden in ("memcpy_d2h", "stream_sync", "malloc(", "calloc(", "realloc("):
            self.assertNotIn(forbidden, exec_src, f"Forbidden host sync/alloc `{forbidden}` in cg_moe_mixed_exec.c.tmpl")
        r = subprocess.run([str(self._driver_exe), str(self._bundle_dir), "replay"], check=False, capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, f"stdout:\n{r.stdout}\nstderr:\n{r.stderr}")
        self.assertIn("ROUTE_B", r.stdout)
        self.assertIn("MOE_MIXED_replay: PASS", r.stdout)

    def test_03_fail_closed_negatives_and_strict_bundle_verify(self) -> None:
        r = subprocess.run([str(self._driver_exe), str(self._bundle_dir), "negatives"], check=False, capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, f"stdout:\n{r.stdout}\nstderr:\n{r.stderr}")
        self.assertIn("MOE_MIXED_negatives: PASS", r.stdout)
        rep = verify_bundle(self._bundle_dir, strict=True, profile="llm_moe")
        self.assertTrue(rep["passed"], f"verify_bundle(strict=True) failed:\n{rep['failures']}")

    def test_04_static_gates_and_four_tool_sanitize(self) -> None:
        with tempfile.TemporaryDirectory(prefix="moe_san_") as td:
            d = Path(td)
            for name, mode in (("bkt.cu", "bucket_slots"), ("gath.cu", "gather_basis_quant"), ("scat.cu", "scatter_weighted")):
                cu = d / name
                res = run_codegen(op="moe_gemm", quant=mode, sm="sm_89", out_path=cu, verify=False)
                self.assertTrue(res["passed"], f"codegen failed for {mode}: {res}")
                hyg = subprocess.run(
                    [sys.executable, str(SCRIPTS_DIR / "gpu_diag.py"), "hygiene", str(cu), "--strict"],
                    check=False, capture_output=True, text=True,
                )
                self.assertEqual(hyg.returncode, 0, f"hygiene failed for {mode}:\n{hyg.stdout}\n{hyg.stderr}")
                ptx = subprocess.run(
                    [sys.executable, str(SCRIPTS_DIR / "gpu_diag.py"), "ptxas-matrix", str(cu), "--archs", "sm_89", "--max-regs", "64"],
                    check=False, capture_output=True, text=True,
                )
                self.assertEqual(ptx.returncode, 0, f"ptxas failed for {mode}:\n{ptx.stdout}\n{ptx.stderr}")
                fai = subprocess.run(
                    [sys.executable, str(SCRIPTS_DIR / "gpu_diag.py"), "faial", str(cu), "--mode", "all", "--strict-cost"],
                    check=False, capture_output=True, text=True,
                )
                self.assertEqual(fai.returncode, 0, f"faial failed for {mode}:\n{fai.stdout}\n{fai.stderr}")
            # Build standalone 4x compute-sanitizer driver (dedup shared helper lines via preprocessor guard).
            for fn in ("bkt.cu", "gath.cu", "scat.cu"):
                p = d / fn
                txt = p.read_text(encoding="utf-8")
                txt = txt.replace("namespace gpu_triage_cg {", f"namespace moe_san_{p.stem} {{").replace("gpu_triage_cg::", f"moe_san_{p.stem}::")
                p.write_text(txt, encoding="utf-8")
            drv = d / "san_driver.cu"
            drv.write_text(_MOE_SANITIZE_DRIVER_CU, encoding="utf-8")
            exe = d / "san_driver"
            subprocess.run(
                ["nvcc", "-O2", "-std=c++20", *nvcc_arch_flags("sm_89"), f"-I{d}", str(drv), "-o", str(exe)],
                check=True, capture_output=True, text=True,
            )
            san = subprocess.run(
                [sys.executable, str(SCRIPTS_DIR / "gpu_diag.py"), "sanitize", "--", str(exe)],
                check=False, capture_output=True, text=True,
            )
            self.assertEqual(san.returncode, 0, f"4x compute-sanitizer failed:\n{san.stdout}\n{san.stderr}")


if __name__ == "__main__":
    unittest.main()

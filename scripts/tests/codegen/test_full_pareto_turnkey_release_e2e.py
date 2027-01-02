"""Final turnkey Rust 2024 + Python + CMake Codec-Opaque Release E2E on live RTX 4060 Ti."""
from __future__ import annotations

import copy
import ctypes
import importlib
import json
import math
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
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from gpu_diag_lib.cg_ffi import CgHostRuntimeLib  # noqa: E402
from gpu_diag_lib.codegen_bundle_build import build_bundle  # noqa: E402
from gpu_diag_lib.codegen_bundle_gate import verify_bundle  # noqa: E402
from gpu_diag_lib.codegen_encode_lattice_bmf import leech24_encode_fp64  # noqa: E402
from gpu_diag_lib.codegen_int67_ksplit import (  # noqa: E402
    cosine_sim_fp64,
    decode_peel_mode_fp64,
    encode_int7_peel_planes_fp64,
    matmul_fp64,
    quant_i8_ue8m7_fp64,
    render_int67_ksplit_cu,
    tail_p999_ratio_fp64,
)
from gpu_diag_lib.codegen_lattice_e8_leech import (  # noqa: E402
    leech24_matmul_fp64,
    render_lattice_e8_leech_cu,
    ue8m7_to_f32_host,
)
from gpu_diag_lib.codegen_multirung import emit_multirung_bundle  # noqa: E402
from gpu_diag_lib.codegen_pareto_bench import run_live_dual_pareto_13pt_bench  # noqa: E402
from gpu_diag_lib.codegen_perf_gate import (  # noqa: E402
    evaluate_dual_pareto_gate,
    load_dual_pareto_contract,
)
from gpu_diag_lib.codegen_requant_plan import plan_mixed_bpw  # noqa: E402
from gpu_diag_lib.codegen_svd_residual import (  # noqa: E402
    render_svd_residual_cu,
    svd_cosine_and_tail_p999,
    svd_residual_linear_fp64,
)
from gpu_diag_lib.config_loader import load_codecs_cfg  # noqa: E402
from gpu_diag_lib.ptxas_tool import nvcc_arch_flags  # noqa: E402

_PARETO_EXTRA_CU = r"""
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define CK(c) do { cudaError_t e_ = (c); if (e_ != cudaSuccess) { \
    std::fprintf(stderr, "CUDA ERR %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); \
    return 2; } } while (0)

template <typename T>
static bool read_bin(const char* p, std::vector<T>& v, size_t n) {
    v.resize(n);
    FILE* f = std::fopen(p, "rb");
    if (!f) return false;
    size_t got = std::fread(v.data(), sizeof(T), n, f);
    std::fclose(f);
    return got == n;
}
template <typename T>
static bool write_bin(const char* p, const std::vector<T>& v) {
    FILE* f = std::fopen(p, "wb");
    if (!f) return false;
    size_t put = std::fwrite(v.data(), sizeof(T), v.size(), f);
    std::fclose(f);
    return put == v.size();
}

extern "C" {
__global__ void k_svd_residual_vx_i8(
    const int8_t*, const void*, const int8_t*, const float*, int8_t*, float*, int32_t, int32_t, int32_t, int32_t);
__global__ void k_svd_residual_uz_add_ue8m7(
    const int8_t*, const float*, const int8_t*, const float*, int8_t*, uint16_t*, int32_t, int32_t, int32_t, float);
}

int main(int argc, char** argv) {
    if (argc < 2) return 1;
    const char* cmd = argv[1];
    if (std::strcmp(cmd, "leech24") == 0) {
        const int M = std::atoi(argv[2]), N = std::atoi(argv[3]), K = std::atoi(argv[4]);
        const int nb = K / 24, ng = (N + 127) >> 7;
        std::vector<uint64_t> hw; std::vector<float> hrs, hxs; std::vector<int8_t> hx;
        if (!read_bin(argv[5], hw, static_cast<size_t>(N) * nb) || !read_bin(argv[6], hrs, N)
            || !read_bin(argv[7], hx, static_cast<size_t>(M) * K) || !read_bin(argv[8], hxs, M)) return 3;
        uint64_t* dw = nullptr; float *drs = nullptr, *dxs = nullptr; int8_t *dx = nullptr, *dyq = nullptr; uint16_t* dysc = nullptr;
        CK(cudaMalloc(&dw, hw.size() * 8)); CK(cudaMalloc(&drs, hrs.size() * 4));
        CK(cudaMalloc(&dx, hx.size())); CK(cudaMalloc(&dxs, hxs.size() * 4));
        CK(cudaMalloc(&dyq, static_cast<size_t>(M) * N)); CK(cudaMalloc(&dysc, static_cast<size_t>(M) * ng * 2));
        CK(cudaMemcpy(dw, hw.data(), hw.size() * 8, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(drs, hrs.data(), hrs.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dx, hx.data(), hx.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dxs, hxs.data(), hxs.size() * 4, cudaMemcpyHostToDevice));
        gpu_triage_cg::k_lattice_leech24_gemv_ue8m7<<<ng, 128>>>(dw, drs, dx, dyq, dysc, hxs[0], N, K);
        CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
        std::vector<int8_t> hyq(static_cast<size_t>(N));
        std::vector<uint16_t> hysc(static_cast<size_t>(ng));
        CK(cudaMemcpy(hyq.data(), dyq, hyq.size(), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hysc.data(), dysc, hysc.size() * 2, cudaMemcpyDeviceToHost));
        std::string pfx(argv[9]);
        if (!write_bin((pfx + "_yq.bin").c_str(), hyq) || !write_bin((pfx + "_ysc.bin").c_str(), hysc)) return 4;
        cudaFree(dw); cudaFree(drs); cudaFree(dx); cudaFree(dxs); cudaFree(dyq); cudaFree(dysc);
        return 0;
    }
    if (std::strcmp(cmd, "int7_peel") == 0) {
        const int M = std::atoi(argv[2]), N = std::atoi(argv[3]), K = std::atoi(argv[4]), mode = std::atoi(argv[5]);
        const int n_grp = K >> 7, ng_n = (N + 127) >> 7;
        std::vector<uint32_t> hhi, hlo2, hlo1;
        std::vector<uint16_t> hwsc, hxsc;
        std::vector<int8_t> hx;
        if (!read_bin(argv[6], hhi, static_cast<size_t>(N) * n_grp * 16)
            || !read_bin(argv[7], hlo2, static_cast<size_t>(N) * n_grp * 8)
            || !read_bin(argv[8], hlo1, static_cast<size_t>(N) * n_grp * 4)
            || !read_bin(argv[9], hwsc, static_cast<size_t>(N) * n_grp)
            || !read_bin(argv[10], hx, static_cast<size_t>(M) * K)
            || !read_bin(argv[11], hxsc, static_cast<size_t>(M) * n_grp)) return 3;
        uint32_t *dhi = nullptr, *dlo2 = nullptr, *dlo1 = nullptr;
        uint16_t *dwsc = nullptr, *dxsc = nullptr, *dysc = nullptr;
        int8_t *dx = nullptr, *dyq = nullptr;
        CK(cudaMalloc(&dhi, hhi.size() * 4)); CK(cudaMalloc(&dlo2, hlo2.size() * 4));
        CK(cudaMalloc(&dlo1, hlo1.size() * 4)); CK(cudaMalloc(&dwsc, hwsc.size() * 2));
        CK(cudaMalloc(&dx, hx.size())); CK(cudaMalloc(&dxsc, hxsc.size() * 2));
        CK(cudaMalloc(&dyq, static_cast<size_t>(M) * N)); CK(cudaMalloc(&dysc, static_cast<size_t>(M) * ng_n * 2));
        CK(cudaMemcpy(dhi, hhi.data(), hhi.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dlo2, hlo2.data(), hlo2.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dlo1, hlo1.data(), hlo1.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dwsc, hwsc.data(), hwsc.size() * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dx, hx.data(), hx.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dxsc, hxsc.data(), hxsc.size() * 2, cudaMemcpyHostToDevice));
        for (int tok = 0; tok < M; ++tok) {
            const int8_t* xt = dx + static_cast<size_t>(tok) * K;
            const uint16_t* xst = dxsc + static_cast<size_t>(tok) * n_grp;
            int8_t* yt = dyq + static_cast<size_t>(tok) * N;
            uint16_t* yst = dysc + static_cast<size_t>(tok) * ng_n;
            if (mode == 7) {
                gpu_triage_cg::k_int67_peel_gemv_ue8m7<7, 256><<<ng_n, 256>>>(dhi, dlo2, dlo1, dwsc, xt, xst, yt, yst, N, K);
            } else if (mode == 76) {
                gpu_triage_cg::k_int67_peel_gemv_ue8m7<76, 256><<<ng_n, 256>>>(dhi, dlo2, dlo1, dwsc, xt, xst, yt, yst, N, K);
            } else {
                return 6;
            }
            CK(cudaGetLastError());
        }
        CK(cudaDeviceSynchronize());
        std::vector<int8_t> hyq(static_cast<size_t>(M) * N);
        std::vector<uint16_t> hysc(static_cast<size_t>(M) * ng_n);
        CK(cudaMemcpy(hyq.data(), dyq, hyq.size(), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hysc.data(), dysc, hysc.size() * 2, cudaMemcpyDeviceToHost));
        std::string pfx(argv[12]);
        if (!write_bin((pfx + "_yq.bin").c_str(), hyq) || !write_bin((pfx + "_ysc.bin").c_str(), hysc)) return 4;
        cudaFree(dhi); cudaFree(dlo2); cudaFree(dlo1); cudaFree(dwsc);
        cudaFree(dx); cudaFree(dxsc); cudaFree(dyq); cudaFree(dysc);
        return 0;
    }
    if (std::strcmp(cmd, "svd_res") == 0) {
        const int M = std::atoi(argv[2]), N = std::atoi(argv[3]), K = std::atoi(argv[4]), R = std::atoi(argv[5]);
        const int ng = (N + 127) >> 7;
        std::vector<int8_t> hx, hu, hv, hbase_q;
        std::vector<float> hxsc, husc, hvsc;
        std::vector<uint16_t> hbase_sc;
        if (!read_bin(argv[6], hx, static_cast<size_t>(M) * K) || !read_bin(argv[7], hxsc, M)
            || !read_bin(argv[8], hu, static_cast<size_t>(N) * R) || !read_bin(argv[9], husc, N)
            || !read_bin(argv[10], hv, static_cast<size_t>(R) * K) || !read_bin(argv[11], hvsc, R)
            || !read_bin(argv[12], hbase_q, static_cast<size_t>(M) * N) || !read_bin(argv[13], hbase_sc, static_cast<size_t>(M) * ng)) return 3;
        int8_t *dx = nullptr, *du = nullptr, *dv = nullptr, *dz = nullptr, *dyq = nullptr;
        float *dxsc = nullptr, *dusc = nullptr, *dvsc = nullptr, *dzsc = nullptr;
        uint16_t* dysc = nullptr;
        CK(cudaMalloc(&dx, hx.size())); CK(cudaMalloc(&dxsc, hxsc.size() * 4));
        CK(cudaMalloc(&du, hu.size())); CK(cudaMalloc(&dusc, husc.size() * 4));
        CK(cudaMalloc(&dv, hv.size())); CK(cudaMalloc(&dvsc, hvsc.size() * 4));
        CK(cudaMalloc(&dz, static_cast<size_t>(M) * R)); CK(cudaMalloc(&dzsc, static_cast<size_t>(M) * 4));
        CK(cudaMalloc(&dyq, hbase_q.size())); CK(cudaMalloc(&dysc, hbase_sc.size() * 2));
        CK(cudaMemcpy(dx, hx.data(), hx.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dxsc, hxsc.data(), hxsc.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(du, hu.data(), hu.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dusc, husc.data(), husc.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dv, hv.data(), hv.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dvsc, hvsc.data(), hvsc.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dyq, hbase_q.data(), hbase_q.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dysc, hbase_sc.data(), hbase_sc.size() * 2, cudaMemcpyHostToDevice));
        k_svd_residual_vx_i8<<<M, 128>>>(dx, dxsc, dv, dvsc, dz, dzsc, M, R, K, 0);
        CK(cudaGetLastError());
        k_svd_residual_uz_add_ue8m7<<<dim3(ng, M), 128>>>(du, dusc, dz, dzsc, dyq, dysc, M, N, R, 1.0f);
        CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
        std::vector<int8_t> hyq(hbase_q.size()); std::vector<uint16_t> hysc(hbase_sc.size());
        CK(cudaMemcpy(hyq.data(), dyq, hyq.size(), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hysc.data(), dysc, hysc.size() * 2, cudaMemcpyDeviceToHost));
        std::string pfx(argv[14]);
        if (!write_bin((pfx + "_yq.bin").c_str(), hyq) || !write_bin((pfx + "_ysc.bin").c_str(), hysc)) return 4;
        cudaFree(dx); cudaFree(dxsc); cudaFree(du); cudaFree(dusc); cudaFree(dv); cudaFree(dvsc);
        cudaFree(dz); cudaFree(dzsc); cudaFree(dyq); cudaFree(dysc);
        return 0;
    }
    return 5;
}
"""

_MOE_EXEC_PROBE_CPP = r"""
#include "cg_codec_abi.h"
#include "cg_runtime_loader.h"
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

static uint16_t f32_to_f16_simple(float f) {
    uint32_t b = 0u;
    std::memcpy(&b, &f, 4);
    uint16_t s = static_cast<uint16_t>((b >> 16) & 0x8000u);
    int e = static_cast<int>((b >> 23) & 0xFFu) - 127 + 15;
    uint32_t m = b & 0x7FFFFFu;
    if (e <= 0) return s;
    if (e >= 31) return static_cast<uint16_t>(s | 0x7C00u);
    return static_cast<uint16_t>(s | (static_cast<uint32_t>(e) << 10) | (m >> 13));
}

int main(int argc, char** argv) {
    if (argc < 2) return 1;
    CgRuntimeCtx* ctx = nullptr;
    if (cg_runtime_open(0, argv[1], nullptr, &ctx) != 0 || !ctx) {
        std::fprintf(stderr, "cg_runtime_open failed: %s\n", cg_last_error_str(ctx));
        return 2;
    }
    const int32_t E = 2, S = 4, N = 128, K = 256, n_g = K / 128, k_b32 = K / 32;
    const uint32_t cid_i4 = cg_codec_from_name("int4_g128");
    const uint32_t cid_fq2 = cg_codec_from_name("fq2");
    if (cid_i4 == 0u || cid_fq2 == 0u) return 3;

    std::vector<uint8_t> w_i4(static_cast<size_t>(N) * k_b32 * 16u, 0x99u);
    std::vector<uint16_t> gsc_i4(static_cast<size_t>(N) * n_g, f32_to_f16_simple(0.05f));
    std::vector<uint16_t> rsc_i4(N, f32_to_f16_simple(1.0f));
    std::vector<uint32_t> w_fq2(static_cast<size_t>(N / 16) * (K / 16) * 16u, 0x5A3C96E1u);
    std::vector<float> rs_fq2(N, 0.04f);

    uint64_t dw0 = 0, dsc0 = 0, daux0 = 0, dw1 = 0, dsc1 = 0;
    cg_runtime_alloc(ctx, w_i4.size(), &dw0);
    cg_runtime_alloc(ctx, rsc_i4.size() * 2u, &dsc0);
    cg_runtime_alloc(ctx, gsc_i4.size() * 2u, &daux0);
    cg_runtime_alloc(ctx, w_fq2.size() * 4u, &dw1);
    cg_runtime_alloc(ctx, rs_fq2.size() * 4u, &dsc1);
    cg_runtime_memcpy_h2d(ctx, dw0, w_i4.data(), w_i4.size());
    cg_runtime_memcpy_h2d(ctx, dsc0, rsc_i4.data(), rsc_i4.size() * 2u);
    cg_runtime_memcpy_h2d(ctx, daux0, gsc_i4.data(), gsc_i4.size() * 2u);
    cg_runtime_memcpy_h2d(ctx, dw1, w_fq2.data(), w_fq2.size() * 4u);
    cg_runtime_memcpy_h2d(ctx, dsc1, rs_fq2.data(), rs_fq2.size() * 4u);

    CgWeightDesc tbl[2]{};
    tbl[0].struct_size = sizeof(CgWeightDesc); tbl[0].abi_version = CG_CODEC_ABI_VERSION;
    tbl[0].codec_id = cid_i4; tbl[0].basis_id = CG_BASIS_NONE; tbl[0].layout_id = CG_LAYOUT_FLAT_K16B;
    tbl[0].n_rows = N; tbl[0].k_cols = K; tbl[0].data_ptr = dw0; tbl[0].scales_ptr = dsc0; tbl[0].aux_ptr = daux0;
    tbl[1].struct_size = sizeof(CgWeightDesc); tbl[1].abi_version = CG_CODEC_ABI_VERSION;
    tbl[1].codec_id = cid_fq2; tbl[1].basis_id = CG_BASIS_FWHT_128; tbl[1].layout_id = CG_LAYOUT_TILE_16X16;
    tbl[1].n_rows = N; tbl[1].k_cols = K; tbl[1].data_ptr = dw1; tbl[1].scales_ptr = dsc1;

    std::vector<float> hx(static_cast<size_t>(S) * K, 0.25f);
    std::vector<int32_t> hse = {0, 1, 0, 1};
    std::vector<float> hrw = {0.75f, 0.50f, -0.40f, 1.10f};
    uint64_t dx = 0, dse = 0, drw = 0, dyq = 0, dys = 0, dscr = 0;
    const uint64_t scr_bytes = 4u * 1024u * 1024u;
    cg_runtime_alloc(ctx, hx.size() * 4u, &dx);
    cg_runtime_alloc(ctx, S * 4u, &dse);
    cg_runtime_alloc(ctx, S * 4u, &drw);
    cg_runtime_alloc(ctx, static_cast<size_t>(S) * N, &dyq);
    cg_runtime_alloc(ctx, static_cast<size_t>(S) * (N / 128) * 2u, &dys);
    cg_runtime_alloc(ctx, scr_bytes, &dscr);
    cg_runtime_memcpy_h2d(ctx, dx, hx.data(), hx.size() * 4u);
    cg_runtime_memcpy_h2d(ctx, dse, hse.data(), S * 4u);
    cg_runtime_memcpy_h2d(ctx, drw, hrw.data(), S * 4u);
    cg_runtime_memset_zero(ctx, dyq, static_cast<size_t>(S) * N);
    cg_runtime_memset_zero(ctx, dys, static_cast<size_t>(S) * (N / 128) * 2u);

    CgActDesc x_d{}; x_d.struct_size = sizeof(CgActDesc); x_d.abi_version = CG_CODEC_ABI_VERSION;
    x_d.dtype_id = CG_DTYPE_FP32; x_d.basis_id = CG_BASIS_NONE; x_d.m_tokens = S; x_d.dim = K; x_d.data_ptr = dx;
    CgActDesc y_d{}; y_d.struct_size = sizeof(CgActDesc); y_d.abi_version = CG_CODEC_ABI_VERSION;
    y_d.dtype_id = CG_DTYPE_I8_UE8M7; y_d.basis_id = CG_BASIS_NONE; y_d.m_tokens = S; y_d.dim = N;
    y_d.data_ptr = dyq; y_d.scales_ptr = dys;
    CgLinearOpts opts{}; opts.struct_size = sizeof(CgLinearOpts); opts.abi_version = CG_CODEC_ABI_VERSION; opts.mix_scale = 1.0f;

    void* stream = nullptr;
    if (cg_runtime_stream_create(ctx, &stream) != 0 || !stream) {
        std::fprintf(stderr, "cg_runtime_stream_create failed: %s\n", cg_last_error_str(ctx));
        return 4;
    }
    const int32_t rc = cg_moe_linear_exec(ctx, &x_d, tbl, E, dse, drw, S, &y_d, dscr, scr_bytes, &opts, stream);
    if (rc != 0) {
        std::fprintf(stderr, "cg_moe_linear_exec eager rc=%d err=%s\n", rc, cg_last_error_str(ctx));
        return 4;
    }
    cg_runtime_stream_sync(ctx, stream);
    const size_t yq_sz = static_cast<size_t>(S) * N;
    const size_t ys_sz = static_cast<size_t>(S) * (N / 128);
    std::vector<int8_t> hyq_eager(yq_sz), hyq_graph(yq_sz);
    std::vector<uint16_t> hys_eager(ys_sz), hys_graph(ys_sz);
    cg_runtime_memcpy_d2h(ctx, hyq_eager.data(), dyq, yq_sz);
    cg_runtime_memcpy_d2h(ctx, hys_eager.data(), dys, ys_sz * 2u);
    int nonzero = 0;
    for (int8_t q : hyq_eager) if (q != 0) ++nonzero;
    if (nonzero == 0) {
        std::fprintf(stderr, "cg_moe_linear_exec returned all zeros\n");
        return 5;
    }
    cg_runtime_memset_zero_async(ctx, dyq, yq_sz, stream);
    cg_runtime_memset_zero_async(ctx, dys, ys_sz * 2u, stream);
    cg_runtime_stream_sync(ctx, stream);
    CgGraphExec* graph = nullptr;
    if (cg_runtime_graph_begin_capture(ctx, stream) != 0) {
        std::fprintf(stderr, "graph_begin_capture failed: %s\n", cg_last_error_str(ctx));
        return 6;
    }
    const int32_t rc_cap = cg_moe_linear_exec(ctx, &x_d, tbl, E, dse, drw, S, &y_d, dscr, scr_bytes, &opts, stream);
    if (rc_cap != 0) {
        std::fprintf(stderr, "cg_moe_linear_exec capture rc=%d err=%s\n", rc_cap, cg_last_error_str(ctx));
        return 7;
    }
    if (cg_runtime_graph_end_capture(ctx, stream, &graph) != 0 || !graph) {
        std::fprintf(stderr, "graph_end_capture failed: %s\n", cg_last_error_str(ctx));
        return 8;
    }
    if (cg_runtime_graph_launch(ctx, graph, stream) != 0 || cg_runtime_stream_sync(ctx, stream) != 0) {
        std::fprintf(stderr, "graph_launch failed: %s\n", cg_last_error_str(ctx));
        return 9;
    }
    cg_runtime_memcpy_d2h(ctx, hyq_graph.data(), dyq, yq_sz);
    cg_runtime_memcpy_d2h(ctx, hys_graph.data(), dys, ys_sz * 2u);
    if (hyq_graph != hyq_eager || hys_graph != hys_eager) {
        std::fprintf(stderr, "cg_moe_linear_exec graph replay != eager output\n");
        return 10;
    }
    std::printf("MOE_EXEC_LIVE_OK nonzero=%d graph_bit_exact=1\n", nonzero);
    cg_runtime_graph_destroy(ctx, graph);
    cg_runtime_stream_destroy(ctx, stream);
    cg_runtime_free(ctx, dw0); cg_runtime_free(ctx, dsc0); cg_runtime_free(ctx, daux0);
    cg_runtime_free(ctx, dw1); cg_runtime_free(ctx, dsc1);
    cg_runtime_free(ctx, dx); cg_runtime_free(ctx, dse); cg_runtime_free(ctx, drw);
    cg_runtime_free(ctx, dyq); cg_runtime_free(ctx, dys); cg_runtime_free(ctx, dscr);
    cg_runtime_close(ctx);
    return 0;
}
"""


def _softmax(logits: list[float]) -> list[float]:
    mx = max(logits)
    ex = [math.exp(v - mx) for v in logits]
    s = sum(ex)
    return [v / s for v in ex]


def _ear_and_cvar10_tv(ref_rows: list[list[float]], est_rows: list[list[float]]) -> tuple[float, float]:
    tvs: list[float] = []
    for r_row, e_row in zip(ref_rows, est_rows, strict=True):
        pr = _softmax(r_row)
        pe = _softmax(e_row)
        tv = 0.5 * sum(abs(a - b) for a, b in zip(pr, pe, strict=True))
        tvs.append(tv)
    mean_tv = sum(tvs) / max(len(tvs), 1)
    tvs_sorted = sorted(tvs, reverse=True)
    top_k = max(1, math.ceil(0.10 * len(tvs_sorted)))
    cvar10 = sum(tvs_sorted[:top_k]) / top_k
    return 1.0 - mean_tv, cvar10


def _codec_id(name: str) -> int:
    return int(load_codecs_cfg()["weight_codecs"][name]["codec_id"])


def _has_live_toolchain() -> bool:
    return (
        shutil.which("nvidia-smi") is not None
        and shutil.which("nvcc") is not None
        and shutil.which("rustc") is not None
    )


def _split_f32_to_i8(rows: list[list[float]]) -> tuple[list[list[int]], list[float]]:
    q_rows: list[list[int]] = []
    scs: list[float] = []
    for r in rows:
        mx = max(abs(v) for v in r)
        sc = (mx / 127.0) if mx > 0.0 else 1.0
        q_rows.append([max(-127, min(127, round(v / sc))) for v in r])
        scs.append(sc)
    return q_rows, scs


def _load_streaming_mod():
    return importlib.import_module("tests.codegen.test_streaming_requant_two_stream_e2e")


class FullParetoTurnkeyReleaseE2eTests(unittest.TestCase):
    _sr_cls = None
    _sr_load_module = None
    _inner = None
    _tmp: tempfile.TemporaryDirectory[str] | None = None
    _extra_exe: Path | None = None
    _live_int7_ref: list[list[float]] | None = None
    _live_int7_got: list[list[float]] | None = None
    _live_int7_bundle: dict[str, object] | None = None
    _live_metrics: dict[str, float] | None = None

    @classmethod
    def setUpClass(cls) -> None:
        if not _has_live_toolchain():
            raise unittest.SkipTest("Live RTX 4060 Ti + nvcc + rustc required")
        cls._live_metrics = {}
        sr_mod = _load_streaming_mod()
        cls._sr_cls = sr_mod.StreamingRequantTwoStreamE2eTests
        cls._sr_load_module = staticmethod(sr_mod._load_module)
        cls._sr_cls.setUpClass()
        cls._inner = cls._sr_cls()
        cls._tmp = tempfile.TemporaryDirectory(prefix="cg_r94c_")
        work = Path(cls._tmp.name)

        # Compile live extra kernels: Leech Lambda_24 (R9.2a), int7_g128_peel (R9.2b), SVDQuant residual (R9.1a).
        svd_cu = work / "svd_res.cu"
        drv_cu = work / "pareto_extra.cu"
        svd_cu.write_text(render_svd_residual_cu(mode="all", block_threads=128), encoding="utf-8")
        i7_m7 = render_int67_ksplit_cu(section="gemv_peel", mode=7, block_threads=256, emit_inst=True)
        i7_m76_inst = (
            "template __global__ void gpu_triage_cg::k_int67_peel_gemv_ue8m7<76, 256>("
            "const uint32_t*, const uint32_t*, const uint32_t*, const uint16_t*, "
            "const int8_t*, const uint16_t*, int8_t*, uint16_t*, int, int);\n"
        )
        l24_src = render_lattice_e8_leech_cu(mode="leech24_gemv", emit_inst=False)
        drv_cu.write_text(f"{l24_src}\n{i7_m7}\n{i7_m76_inst}\n{_PARETO_EXTRA_CU}", encoding="utf-8")
        arch = nvcc_arch_flags("sm_89")
        objs: list[str] = []
        for src in (svd_cu, drv_cu):
            obj = work / f"{src.stem}.o"
            r = subprocess.run(
                ["nvcc", "-O2", "-std=c++17", *arch, "-c", str(src), "-o", str(obj)],
                capture_output=True, text=True, check=False,
            )
            if r.returncode != 0:
                raise AssertionError(f"nvcc {src.name} failed:\n{r.stderr}")
            objs.append(str(obj))
        extra_exe = work / "pareto_extra_exe"
        lnk = subprocess.run(
            ["nvcc", "-O2", *arch, *objs, "-o", str(extra_exe)],
            capture_output=True, text=True, check=False,
        )
        if lnk.returncode != 0:
            raise AssertionError(f"nvcc link failed:\n{lnk.stderr}")
        cls._extra_exe = extra_exe

    @classmethod
    def tearDownClass(cls) -> None:
        if cls._tmp is not None:
            cls._tmp.cleanup()
            cls._tmp = None
        if cls._sr_cls is not None:
            cls._sr_cls.tearDownClass()

    def _run_int7_peel_live(self, mode: int, m_dim: int, n_dim: int, k_dim: int, seed: int) -> tuple[list[list[float]], list[list[float]]]:
        assert self._tmp is not None and self._extra_exe is not None
        work = Path(self._tmp.name)
        rng = random.Random(seed)
        w_f = [[rng.gauss(0.0, 0.35) for _ in range(k_dim)] for _ in range(n_dim)]
        x_f = [[rng.gauss(0.0, 0.65) for _ in range(k_dim)] for _ in range(m_dim)]
        hi_b, lo2_b, lo1_b, w_sc = encode_int7_peel_planes_fp64(w_f)
        xq, x_sc, x_dec = quant_i8_ue8m7_fp64(x_f)
        w_dec = decode_peel_mode_fp64(hi_b, lo2_b, lo1_b, w_sc, n_dim, k_dim, mode)
        ref = matmul_fp64(x_dec, w_dec)

        n_grp = k_dim // 128
        ng_n = n_dim // 128
        p_hi = work / f"i7_m{mode}_hi.bin"
        p_l2 = work / f"i7_m{mode}_l2.bin"
        p_l1 = work / f"i7_m{mode}_l1.bin"
        p_ws = work / f"i7_m{mode}_ws.bin"
        p_x = work / f"i7_m{mode}_x.bin"
        p_xs = work / f"i7_m{mode}_xs.bin"
        pfx = work / f"i7_m{mode}_out"
        p_hi.write_bytes(hi_b)
        p_l2.write_bytes(lo2_b)
        p_l1.write_bytes(lo1_b)
        p_ws.write_bytes(struct.pack(f"<{len(w_sc)}H", *w_sc))
        p_x.write_bytes(struct.pack(f"<{m_dim * k_dim}b", *[v for r in xq for v in r]))
        p_xs.write_bytes(struct.pack(f"<{len(x_sc)}H", *x_sc))
        run = subprocess.run(
            [
                str(self._extra_exe), "int7_peel", str(m_dim), str(n_dim), str(k_dim), str(mode),
                str(p_hi), str(p_l2), str(p_l1), str(p_ws), str(p_x), str(p_xs), str(pfx),
            ],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(run.returncode, 0, run.stderr)
        yq = list(struct.unpack(f"<{m_dim * n_dim}b", Path(f"{pfx}_yq.bin").read_bytes()))
        ys = list(struct.unpack(f"<{m_dim * ng_n}H", Path(f"{pfx}_ysc.bin").read_bytes()))
        got = [
            [float(yq[m * n_dim + n]) * ue8m7_to_f32_host(ys[m * ng_n + (n >> 7)]) for n in range(n_dim)]
            for m in range(m_dim)
        ]
        self.assertEqual(len(w_sc), n_dim * n_grp)
        if mode == 7:
            type(self)._live_int7_bundle = {
                "m_dim": m_dim,
                "n_dim": n_dim,
                "k_dim": k_dim,
                "hi_b": hi_b,
                "aux_b": lo2_b + lo1_b,
                "w_sc": w_sc,
                "x_q": [v for r in xq for v in r],
                "x_sc": x_sc,
                "gpu_got": got,
            }
        return ref, got

    def test_01_stage1_tca_tbe_bit_exact_and_requant_plan(self) -> None:
        """Stage 1: BF16 -> bf16_tca_tbe -> BF16 (0 bit flips, <0.80 ratio) + C11/Python EAR+TOPS planner."""
        assert self._inner is not None and self._sr_cls is not None and self._sr_load_module is not None
        self._inner.test_01_two_stream_8192x4096_tca_tbe_svd_and_nvfp4_shq()

        lib_path = self._sr_cls._lib_path
        bdir = self._sr_cls._bdir
        assert lib_path is not None and bdir is not None
        mod = self._sr_load_module(bdir / "bindings" / "python" / "cg_codec_ffi.py", "cg_codec_ffi_r94c_plan")
        lib = ctypes.CDLL(str(lib_path))
        lib.cg_requant_plan_mixed_bpw.argtypes = [
            ctypes.POINTER(mod.CgTensorSensitivity),
            ctypes.c_int32,
            ctypes.POINTER(mod.CgTensorCodecCost),
            ctypes.c_int32,
            ctypes.POINTER(mod.CgPlanBudget),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_int32,
            ctypes.POINTER(mod.CgTensorCodecChoice),
        ]
        lib.cg_requant_plan_mixed_bpw.restype = ctypes.c_int32

        c_q6k = _codec_id("q6_k")
        c_int6 = _codec_id("int6_g128_peel")
        c_int4 = _codec_id("int4_g128")
        c_fq2 = _codec_id("fq2")
        allowed = [c_q6k, c_int6, c_int4, c_fq2]
        costs = [
            mod.CgTensorCodecCost(40, 1, 0, c_q6k, 0, 0, 0.001, 0.002, 0.01, 0.0),
            mod.CgTensorCodecCost(40, 1, 0, c_int6, 0, 0, 0.003, 0.004, 0.01, 0.0),
            mod.CgTensorCodecCost(40, 1, 1, c_int4, 0, 0, 0.004, 0.005, 0.01, 0.0),
            mod.CgTensorCodecCost(40, 1, 1, c_fq2, 0, 0, 0.009, 0.012, 0.02, 0.0),
        ]
        tensors = [
            mod.CgTensorSensitivity(48, 1, 0, 0, 4096, 4096, 0, 0, 0, 2, 0.02),
            mod.CgTensorSensitivity(48, 1, 1, 2, 4096, 4096, 0, 0, 2, 2, 0.005),
        ]
        budget = mod.CgPlanBudget(
            struct_size=32, abi_version=1, target_bytes=0,
            target_ear_floor=0.985, max_cvar10_tv=0.0,
            flags=mod.CG_PLAN_OPTIMIZE_EAR | mod.CG_PLAN_ENFORCE_TOPS_FLOOR, _pad0=0,
        )
        t_arr = (mod.CgTensorSensitivity * 2)(*tensors)
        c_arr = (mod.CgTensorCodecCost * 4)(*costs)
        a_arr = (ctypes.c_uint32 * 4)(*allowed)
        out_c = (mod.CgTensorCodecChoice * 2)()
        rc_c = lib.cg_requant_plan_mixed_bpw(t_arr, 2, c_arr, 4, ctypes.byref(budget), a_arr, 4, out_c)
        rc_p, out_p = plan_mixed_bpw(tensors, costs, budget, allowed)
        self.assertEqual(rc_c, 0)
        self.assertEqual(rc_p, 0)
        self.assertEqual([x.chosen_codec_id for x in out_c], [x.chosen_codec_id for x in out_p])
        # ENFORCE_TOPS_FLOOR replaces dominated q6_k with high-TOPS int6_g128_peel.
        self.assertEqual(out_c[0].chosen_codec_id, c_int6)
        self.assertIn(out_c[1].chosen_codec_id, (c_int4, c_fq2))
        print(f"[Stage1] C11==Py planner chosen={[x.chosen_codec_id for x in out_c]}")

    def test_02_stage2_pareto_ladder_two_stream_requant_live(self) -> None:
        """Stage 2: BlockLDLQ+GPTAQ+FOEM, FITQ2 OLS, Leech24, live int7_peel (7 & 76), and SVD r=32."""
        assert self._inner is not None and self._tmp is not None and self._extra_exe is not None
        work = Path(self._tmp.name)

        # (a) FP8 -> BlockLDLQ+GPTAQ+FOEM INT4 + Rust/Python dual-FFI linear_exec.
        self._inner.test_02_fp8_ldlq_gptaq_foem_int4_g128_and_linear_exec_rust_py()
        # (b) FWHT-128 -> BlockLDLQ -> FITQ2 (w_diag + OLS row_scale) + Rust/Python dual-FFI linear_exec.
        self._inner.test_03_fwht128_ldlq_fitq2_ols_and_linear_exec_rust_py()

        # (c) Live Leech Lambda_24 (leech24_g24_2b) GEMV vs CPU FP64.
        rng = random.Random(20261231)
        m_l, n_l, k_l = 1, 128, 96
        w_l24_codes: list[list[int]] = []
        for _ in range(n_l):
            row_c = []
            for _ in range(k_l // 24):
                code, _u, _dec = leech24_encode_fp64([rng.gauss(0.0, 1.0) for _ in range(24)], 0.36)
                row_c.append(code)
            w_l24_codes.append(row_c)
        rs_l24 = [rng.uniform(0.01, 0.04) for _ in range(n_l)]
        x_l24 = [[rng.randint(-127, 127) for _ in range(k_l)]]
        xs_l24 = [0.1]
        ref_l24 = leech24_matmul_fp64(w_l24_codes, rs_l24, x_l24, xs_l24)[0]
        p_w, p_rs, p_x, p_xs = work / "l24_w.bin", work / "l24_rs.bin", work / "l24_x.bin", work / "l24_xs.bin"
        p_w.write_bytes(struct.pack(f"<{n_l * (k_l // 24)}Q", *[c for r in w_l24_codes for c in r]))
        p_rs.write_bytes(struct.pack(f"<{n_l}f", *rs_l24))
        p_x.write_bytes(struct.pack(f"<{k_l}b", *x_l24[0]))
        p_xs.write_bytes(struct.pack("<1f", *xs_l24))
        pfx_l = work / "l24_out"
        r = subprocess.run(
            [str(self._extra_exe), "leech24", str(m_l), str(n_l), str(k_l), str(p_w), str(p_rs), str(p_x), str(p_xs), str(pfx_l)],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(r.returncode, 0, r.stderr)
        yq_l = list(struct.unpack(f"<{n_l}b", Path(f"{pfx_l}_yq.bin").read_bytes()))
        ys_l = struct.unpack("<1H", Path(f"{pfx_l}_ysc.bin").read_bytes())[0]
        got_l24 = [float(q) * ue8m7_to_f32_host(ys_l) for q in yq_l]
        cos_l24, tp_l24 = svd_cosine_and_tail_p999(got_l24, ref_l24)
        self.assertGreaterEqual(cos_l24, 0.999, f"Leech24 cos={cos_l24:.6f}")
        self.assertLess(tp_l24, 0.03, f"Leech24 tail_p999={tp_l24:.6f}")

        # (d) Live int7_g128_peel execution: mode=7 (full int7) & mode=76 (unbiased zero-repack peel -> int6).
        ref_7, got_7 = self._run_int7_peel_live(7, 32, 128, 256, seed=907)
        ref_76, got_76 = self._run_int7_peel_live(76, 8, 128, 256, seed=976)
        cos_7 = cosine_sim_fp64([v for rw in ref_7 for v in rw], [v for rw in got_7 for v in rw])
        tp_7 = tail_p999_ratio_fp64([v for rw in ref_7 for v in rw], [v for rw in got_7 for v in rw])
        cos_76 = cosine_sim_fp64([v for rw in ref_76 for v in rw], [v for rw in got_76 for v in rw])
        tp_76 = tail_p999_ratio_fp64([v for rw in ref_76 for v in rw], [v for rw in got_76 for v in rw])
        self.assertGreaterEqual(cos_7, 0.999, f"int7_peel(m=7) cos={cos_7:.6f}")
        self.assertLess(tp_7, 0.05, f"int7_peel(m=7) tail_p999={tp_7:.6f}")
        self.assertGreaterEqual(cos_76, 0.999, f"int7_peel(m=76) cos={cos_76:.6f}")
        self.assertLess(tp_76, 0.05, f"int7_peel(m=76) tail_p999={tp_76:.6f}")
        type(self)._live_int7_ref = ref_7
        type(self)._live_int7_got = got_7
        assert self._live_metrics is not None
        self._live_metrics.update({
            "l24_cos": cos_l24,
            "l24_tp": tp_l24,
            "i7_cos": cos_7,
            "i7_tp": tp_7,
            "i76_cos": cos_76,
            "i76_tp": tp_76,
        })

        # (e) Live SVDQuant r=32 residual (vx + uz_add_ue8m7) vs CPU FP64.
        m_s, n_s, k_s, r_s = 8, 128, 256, 32
        x_f = [[rng.gauss(0.0, 1.0) for _ in range(k_s)] for _ in range(m_s)]
        u_f = [[rng.gauss(0.0, 0.2) for _ in range(r_s)] for _ in range(n_s)]
        v_f = [[rng.gauss(0.0, 0.2) for _ in range(k_s)] for _ in range(r_s)]
        base_f = [[rng.gauss(0.0, 0.5) for _ in range(n_s)] for _ in range(m_s)]
        xq, xsc = _split_f32_to_i8(x_f)
        uq, usc = _split_f32_to_i8(u_f)
        vq, vsc = _split_f32_to_i8(v_f)
        bq, bsc_f = _split_f32_to_i8(base_f)
        bsc_u16 = [((struct.unpack("<I", struct.pack("<f", s))[0] + 0xFFFF) >> 16) & 0xFFFF for s in bsc_f]
        ref_svd = svd_residual_linear_fp64(
            [[q * xsc[m] for q in xq[m]] for m in range(m_s)],
            [[bq[m][n] * ue8m7_to_f32_host(bsc_u16[m]) for n in range(n_s)] for m in range(m_s)],
            [[q * usc[n] for q in uq[n]] for n in range(n_s)],
            [[q * vsc[t] for q in vq[t]] for t in range(r_s)],
            mix_scale=1.0,
        )
        px, pxs = work / "sx.bin", work / "sxs.bin"
        pu, pus = work / "su.bin", work / "sus.bin"
        pv, pvs = work / "sv.bin", work / "svs.bin"
        pbq, pbs, pfxs = work / "sbq.bin", work / "sbs.bin", work / "sout"
        px.write_bytes(struct.pack(f"<{m_s * k_s}b", *[v for rw in xq for v in rw]))
        pxs.write_bytes(struct.pack(f"<{m_s}f", *xsc))
        pu.write_bytes(struct.pack(f"<{n_s * r_s}b", *[v for rw in uq for v in rw]))
        pus.write_bytes(struct.pack(f"<{n_s}f", *usc))
        pv.write_bytes(struct.pack(f"<{r_s * k_s}b", *[v for rw in vq for v in rw]))
        pvs.write_bytes(struct.pack(f"<{r_s}f", *vsc))
        pbq.write_bytes(struct.pack(f"<{m_s * n_s}b", *[v for rw in bq for v in rw]))
        pbs.write_bytes(struct.pack(f"<{m_s}H", *bsc_u16))
        rs_run = subprocess.run(
            [str(self._extra_exe), "svd_res", str(m_s), str(n_s), str(k_s), str(r_s),
             str(px), str(pxs), str(pu), str(pus), str(pv), str(pvs), str(pbq), str(pbs), str(pfxs)],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(rs_run.returncode, 0, rs_run.stderr)
        yq_s = list(struct.unpack(f"<{m_s * n_s}b", Path(f"{pfxs}_yq.bin").read_bytes()))
        ys_s = list(struct.unpack(f"<{m_s}H", Path(f"{pfxs}_ysc.bin").read_bytes()))
        got_s = [
            float(yq_s[m * n_s + n]) * ue8m7_to_f32_host(ys_s[m])
            for m in range(m_s) for n in range(n_s)
        ]
        cos_s, tp_s = svd_cosine_and_tail_p999(got_s, [v for rw in ref_svd for v in rw])
        self.assertGreaterEqual(cos_s, 0.999, f"SVD r=32 cos={cos_s:.6f}")
        self.assertLess(tp_s, 0.05, f"SVD r=32 tail_p999={tp_s:.6f}")
        print(
            f"[Stage2] Leech24 cos={cos_l24:.6f} tp={tp_l24:.5f}; "
            f"int7(m=7) cos={cos_7:.6f} tp={tp_7:.5f}; int7(m=76) cos={cos_76:.6f} tp={tp_76:.5f}; "
            f"SVD32 cos={cos_s:.6f} tp={tp_s:.5f}"
        )

    def test_03_stage3_heterogeneous_bundle_rust2024_and_ear_cvar(self) -> None:
        """Stage 3: Heterogeneous MoE bundle build+verify + Rust 2024 + live cg_moe_linear_exec + EAR/CVaR10 TV."""
        assert self._tmp is not None
        work = Path(self._tmp.name)
        bdir = work / "moe_bundle"
        emit_multirung_bundle(
            out_dir=bdir, rungs="r2_ampere,r2b_ada", profile="llm_moe",
            weight_quants=["fq2", "int4_g128"], variants="regime", emit_py_demo=True, verify=True,
        )
        bld = build_bundle(bdir, rungs="r2b_ada", build_runtime=True, prefer_docker_modern=False, timeout_secs=240)
        self.assertTrue(bld.get("passed"), f"MoE bundle build failed: {bld}")
        ver = verify_bundle(bdir, strict=True, check_fatbins=True, target_rung="r2b_ada")
        self.assertTrue(ver.get("passed"), f"MoE bundle verify failed: {ver}")

        # Compile generated Rust 2024 cg_ffi.rs with --deny warnings.
        rlib = work / "libcg_moe_ffi.rlib"
        rc = subprocess.run(
            ["rustc", "--edition", "2024", "--crate-type", "lib", "--deny", "warnings",
             str(bdir / "bindings" / "rust" / "cg_ffi.rs"), "-o", str(rlib)],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(rc.returncode, 0, rc.stderr)
        so_list = list(bdir.rglob("libcg_runtime.so"))
        self.assertTrue(so_list, "libcg_runtime.so missing in MoE bundle")
        so_dir = so_list[0].parent
        lib = ctypes.CDLL(str(so_list[0]))
        self.assertTrue(hasattr(lib, "cg_linear_exec"))
        self.assertTrue(hasattr(lib, "cg_moe_linear_exec"))

        # Live GPU invocation of cg_moe_linear_exec across mixed int4_g128 + fq2 experts.
        moe_cpp = work / "moe_probe.cpp"
        moe_exe = work / "moe_probe"
        moe_cpp.write_text(_MOE_EXEC_PROBE_CPP, encoding="utf-8")
        cc = subprocess.run(
            ["g++", "-std=c++20", "-O2", f"-I{bdir / 'common'}", str(moe_cpp),
             f"-L{so_dir}", f"-Wl,-rpath,{so_dir}", "-lcg_runtime", "-ldl", "-o", str(moe_exe)],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(cc.returncode, 0, cc.stderr)
        mr = subprocess.run([str(moe_exe), str(bdir)], capture_output=True, text=True, check=False)
        self.assertEqual(mr.returncode, 0, f"{mr.stdout}\n{mr.stderr}")
        self.assertIn("MOE_EXEC_LIVE_OK", mr.stdout)

        # Real EAR & CVaR 10% TV computed from live RTX 4060 Ti int7_g128_peel (M=32, N=128) vs CPU FP64.
        if self._live_int7_ref is None or self._live_int7_got is None:
            ref_7, got_7 = self._run_int7_peel_live(7, 32, 128, 256, seed=907)
        else:
            ref_7, got_7 = self._live_int7_ref, self._live_int7_got
        ear, cvar10 = _ear_and_cvar10_tv(ref_7, got_7)
        self.assertGreaterEqual(ear, 0.99, f"EAR={ear:.6f} < 0.99")
        self.assertLessEqual(cvar10, 0.03, f"CVaR10 TV={cvar10:.6f} > 0.03")
        assert self._live_metrics is not None
        self._live_metrics.update({"i7_ear": ear, "i7_cvar10_tv": cvar10})
        print(f"[Stage3] MoE live={mr.stdout.strip()} EAR={ear:.6f} CVaR10_TV={cvar10:.6f}")

    def test_04_stage4_tamper_negatives_and_post_merge_hooks(self) -> None:
        """Stage 4: Real manifest SHA tamper fail-closed + TCA-TBE bit-flip negative + R9.4a/R9.4b hooks."""
        assert self._inner is not None and self._tmp is not None and self._sr_cls is not None
        work = Path(self._tmp.name)

        # (a) TCA-TBE bit-flip negative + memcheck from Wave 2 live driver.
        self._inner.test_04_two_stream_memcheck_and_bitflip_negative()

        # (b) Tampering sealed `common.ring_abi_sha256` in bundle_manifest.json must fail verify_bundle strictly.
        src_bdir = self._sr_cls._bdir
        assert src_bdir is not None
        tamper_dir = work / "tampered_bundle"
        shutil.copytree(src_bdir, tamper_dir)
        mpath = tamper_dir / "bundle_manifest.json"
        mdata = json.loads(mpath.read_text(encoding="utf-8"))
        orig_sha = str(mdata["common"]["ring_abi_sha256"])
        mdata["common"]["ring_abi_sha256"] = ("0" if orig_sha[0] != "0" else "1") + orig_sha[1:]
        mpath.write_text(json.dumps(mdata, indent=2), encoding="utf-8")
        v_bad = verify_bundle(tamper_dir, strict=True, check_fatbins=True, target_rung="r2b_ada")
        self.assertFalse(v_bad.get("passed"), f"Tampered manifest unexpectedly passed verify_bundle: {v_bad}")
        self.assertTrue(
            any("BUNDLE_RING_ABI_HASH_MISMATCH" in f for f in v_bad.get("failures", [])),
            f"Expected BUNDLE_RING_ABI_HASH_MISMATCH, got: {v_bad.get('failures')}",
        )

        # (c) Live R9.4a CPU SIMD host execution (`cg_linear_exec_host`) vs live RTX 4060 Ti `int7_g128_peel`.
        lib_path = self._sr_cls._lib_path
        assert lib_path is not None
        host_lib = CgHostRuntimeLib(lib_path)
        isa_name = host_lib.active_isa_name()
        self.assertIn(isa_name, ("avx512", "avx2", "neon", "scalar"))
        if self._live_int7_bundle is None:
            ref_7, got_7 = self._run_int7_peel_live(7, 32, 128, 256, seed=907)
            type(self)._live_int7_ref = ref_7
            type(self)._live_int7_got = got_7
            ear, cvar10 = _ear_and_cvar10_tv(ref_7, got_7)
            assert self._live_metrics is not None
            self._live_metrics.update({
                "i7_cos": cosine_sim_fp64([v for rw in ref_7 for v in rw], [v for rw in got_7 for v in rw]),
                "i7_tp": tail_p999_ratio_fp64([v for rw in ref_7 for v in rw], [v for rw in got_7 for v in rw]),
                "i7_ear": ear,
                "i7_cvar10_tv": cvar10,
            })
        bnd = self._live_int7_bundle
        assert bnd is not None
        m_d, n_d, k_d = int(bnd["m_dim"]), int(bnd["n_dim"]), int(bnd["k_dim"])  # type: ignore[arg-type]
        ng_n = (n_d + 127) >> 7
        hi_buf = ctypes.create_string_buffer(bytes(bnd["hi_b"]), len(bytes(bnd["hi_b"])))  # type: ignore[arg-type]
        aux_buf = ctypes.create_string_buffer(bytes(bnd["aux_b"]), len(bytes(bnd["aux_b"])))  # type: ignore[arg-type]
        w_sc_list: list[int] = bnd["w_sc"]  # type: ignore[assignment]
        x_q_list: list[int] = bnd["x_q"]  # type: ignore[assignment]
        x_sc_list: list[int] = bnd["x_sc"]  # type: ignore[assignment]
        gpu_got: list[list[float]] = bnd["gpu_got"]  # type: ignore[assignment]
        w_sc_buf = (ctypes.c_uint16 * len(w_sc_list))(*w_sc_list)
        x_q_buf = (ctypes.c_int8 * len(x_q_list))(*x_q_list)
        x_sc_buf = (ctypes.c_uint16 * len(x_sc_list))(*x_sc_list)
        y_q_buf = (ctypes.c_int8 * (m_d * n_d))()
        y_sc_buf = (ctypes.c_uint16 * (m_d * ng_n))()
        abi = host_lib.abi
        x_desc = abi.CgActDesc(
            struct_size=ctypes.sizeof(abi.CgActDesc), abi_version=abi.CG_CODEC_ABI_VERSION,
            dtype_id=abi.CG_DTYPE_I8_UE8M7, basis_id=abi.CG_BASIS_NONE,
            m_tokens=m_d, dim=k_d, data_ptr=ctypes.addressof(x_q_buf),
            scales_ptr=ctypes.addressof(x_sc_buf), row_sum_ptr=0,
        )
        w_desc = abi.CgWeightDesc(
            struct_size=ctypes.sizeof(abi.CgWeightDesc), abi_version=abi.CG_CODEC_ABI_VERSION,
            codec_id=host_lib.codec_from_name("int7_g128_peel"), basis_id=abi.CG_BASIS_NONE,
            layout_id=abi.CG_LAYOUT_FLAT_K16B, flags=0, n_rows=n_d, k_cols=k_d,
            data_ptr=ctypes.addressof(hi_buf), scales_ptr=ctypes.addressof(w_sc_buf),
            aux_ptr=ctypes.addressof(aux_buf), basis_ptr=0,
            p_l_dim=0, p_r_dim=0, perm_idx_ptr=0,
        )
        y_desc = abi.CgActDesc(
            struct_size=ctypes.sizeof(abi.CgActDesc), abi_version=abi.CG_CODEC_ABI_VERSION,
            dtype_id=abi.CG_DTYPE_I8_UE8M7, basis_id=abi.CG_BASIS_NONE,
            m_tokens=m_d, dim=n_d, data_ptr=ctypes.addressof(y_q_buf),
            scales_ptr=ctypes.addressof(y_sc_buf), row_sum_ptr=0,
        )
        opts = abi.CgLinearOpts(
            struct_size=ctypes.sizeof(abi.CgLinearOpts), abi_version=abi.CG_CODEC_ABI_VERSION,
            mix_scale=1.0,
        )
        rc_host = host_lib.linear_exec_host(x_desc, w_desc, y_desc, opts=opts)
        self.assertEqual(rc_host, 0, f"cg_linear_exec_host rc={rc_host} err={host_lib.last_error()}")
        cpu_got = [
            float(y_q_buf[m * n_d + n]) * ue8m7_to_f32_host(int(y_sc_buf[m * ng_n + (n >> 7)]))
            for m in range(m_d) for n in range(n_d)
        ]
        gpu_flat = [v for rw in gpu_got for v in rw]
        cpu_gpu_cos = cosine_sim_fp64(gpu_flat, cpu_got)
        cpu_gpu_tp = tail_p999_ratio_fp64(gpu_flat, cpu_got)
        self.assertGreaterEqual(cpu_gpu_cos, 0.999, f"CPU({isa_name}) vs GPU cos={cpu_gpu_cos:.6f}")
        self.assertLess(cpu_gpu_tp, 0.03, f"CPU({isa_name}) vs GPU tail_p999={cpu_gpu_tp:.6f}")

        # (d) Real live-silicon 13-point Dual Pareto Quality x Speed gate + fail-closed negatives (zero fabricated speed points).
        contract = load_dual_pareto_contract()
        live_pareto = run_live_dual_pareto_13pt_bench(work_dir=work / "live_pareto_13pt")
        pts_meas = live_pareto["points"]
        lm = self._live_metrics or {}
        if "l24_cos" in lm:
            pts_meas["2.0"]["matrix"]["cos_sim"] = lm["l24_cos"]
            pts_meas["2.0"]["matrix"]["tail_p999_ratio"] = lm["l24_tp"]
        if "i7_cos" in lm:
            pts_meas["7.125"]["matrix"]["cos_sim"] = lm["i7_cos"]
            pts_meas["7.125"]["matrix"]["tail_p999_ratio"] = lm["i7_tp"]
            pts_meas["7.125"]["logit"]["ear"] = lm["i7_ear"]
            pts_meas["7.125"]["logit"]["cvar10_tv"] = lm["i7_cvar10_tv"]

        res_ok = evaluate_dual_pareto_gate({"points": pts_meas, "meta": live_pareto.get("meta", {})}, contract=contract)
        self.assertTrue(res_ok["passed"], f"Live 13-point Dual Pareto gate failed: {res_ok['errors']}")
        self.assertEqual(res_ok["points_checked"], 13)

        bad_ear = copy.deepcopy(pts_meas)
        bad_ear["7.125"]["logit"]["ear"] = float(contract["points"]["7.125"]["logit"]["ear_min"]) - 0.05
        res_bad_ear = evaluate_dual_pareto_gate({"points": bad_ear, "meta": live_pareto.get("meta", {})}, contract=contract)
        self.assertFalse(res_bad_ear["passed"])
        self.assertIn("DUAL_PARETO_LOGIT_EAR", res_bad_ear["error_codes"])

        bad_spd = copy.deepcopy(pts_meas)
        bad_spd["4.0"]["speed"]["prefill_tops"] = float(contract["points"]["4.0"]["speed"]["prefill_tops_min"]) - 10.0
        res_bad_spd = evaluate_dual_pareto_gate({"points": bad_spd, "meta": live_pareto.get("meta", {})}, contract=contract)
        self.assertFalse(res_bad_spd["passed"])
        self.assertIn("DUAL_PARETO_SPEED_PREFILL_TOPS", res_bad_spd["error_codes"])

        print(
            f"[Stage4] CPU({isa_name}) vs GPU int7 cos={cpu_gpu_cos:.6f} tp={cpu_gpu_tp:.6f}; "
            f"LiveSilicon DualPareto 13/13 PASS (fq2={pts_meas['2.0']['speed']['prefill_tops']:.1f}T/{pts_meas['2.0']['speed']['decode_us']:.1f}us, "
            f"w4a4={pts_meas['4.0']['speed']['prefill_w4a4_tops']:.1f}T, "
            f"int6={pts_meas['6.125']['speed']['prefill_g128_tops']:.1f}T/{pts_meas['6.125']['speed']['decode_gbs']:.1f}GB/s) + negatives caught"
        )


if __name__ == "__main__":
    unittest.main()

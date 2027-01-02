"""Live RTX 4060 Ti parity, 4/6, SHq, peel-bias, idempotency, GSQ, and static/sanitizer tests."""
from __future__ import annotations

import math
import random
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from gpu_diag_lib.codegen_encode_scalar import (  # noqa: E402
    SCALAR_ENCODE_MODES,
    decode_int4_g128_bytes,
    decode_int6_peel_planes,
    decode_int7_peel_planes,
    decode_mxfp4_bytes,
    decode_nvfp4_bytes,
    decode_q4_k_bytes,
    decode_q6_k_bytes,
    decode_trit5_bytes,
    decode_w158a4_bytes,
    e4m3_to_f32,
    e8m0_to_f32,
    encode_decode_fp8_e4m3_b128_fp64,
    encode_decode_int8_grouped_fp64,
    encode_decode_mxfp6_e2m3_fp64,
    encode_decode_mxfp8_fp64,
    encode_decode_mxint8_fp64,
    encode_decode_nvfp4_fp64,
    encode_decode_q8_0_fp64,
    f16_to_f32,
    gptq_warm_start_fp64,
    gsq_refine_fp64,
    render_encode_scalar_cu,
    run_gsq_guard,
    ue8m7_to_f32,
)
from gpu_diag_lib.cuda_caps import probe_live_cuda_device  # noqa: E402
from gpu_diag_lib.ptxas_tool import nvcc_arch_flags  # noqa: E402

_DRIVER_SRC = r"""
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

__CODE_BODY__

#define CK(x) do { cudaError_t _e = (x); if (_e != cudaSuccess) { fprintf(stderr, "CUDA %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); return 2; } } while (0)

static void read_bin(void* ptr, size_t nbytes, FILE* fp) {
    if (nbytes > 0 && fread(ptr, 1, nbytes, fp) != nbytes) {
        fprintf(stderr, "short read %zu\n", nbytes);
        exit(3);
    }
}

static void write_bin(const void* ptr, size_t nbytes, FILE* fp) {
    if (nbytes > 0 && fwrite(ptr, 1, nbytes, fp) != nbytes) {
        fprintf(stderr, "short write %zu\n", nbytes);
        exit(3);
    }
}

static int run_sanitize_smoke() {
    const int n_rows = 4, k_cols = 256, n_grp128 = k_cols / 128, n_blk64 = k_cols / 64, n_blk32 = k_cols / 32;
    std::vector<float> h_w(n_rows * k_cols);
    for (size_t i = 0; i < h_w.size(); ++i) h_w[i] = static_cast<float>((static_cast<int>(i * 37 % 101) - 50)) * 0.05f;
    float *d_w = nullptr, *d_f = nullptr, *d_f2 = nullptr, *d_h = nullptr, *d_ws = nullptr;
    uint32_t *d_u0 = nullptr, *d_u1 = nullptr, *d_u2 = nullptr;
    uint16_t *d_s16 = nullptr, *d_s16b = nullptr;
    uint8_t *d_u8 = nullptr, *d_s8 = nullptr;
    int32_t *d_st = nullptr, *d_perm = nullptr;
    int8_t *d_q0 = nullptr, *d_q1 = nullptr;
    CK(cudaMalloc(&d_w, h_w.size() * 4)); CK(cudaMemcpy(d_w, h_w.data(), h_w.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_u0, n_rows * 256 * 4)); CK(cudaMalloc(&d_u1, n_rows * 256 * 4)); CK(cudaMalloc(&d_u2, n_rows * 256 * 4));
    CK(cudaMalloc(&d_s16, n_rows * 64 * 2)); CK(cudaMalloc(&d_s16b, n_rows * 64 * 2));
    CK(cudaMalloc(&d_u8, n_rows * 256)); CK(cudaMalloc(&d_s8, n_rows * 256));
    CK(cudaMalloc(&d_f, n_rows * 64 * 4)); CK(cudaMalloc(&d_f2, n_rows * 64 * 4));
    CK(cudaMalloc(&d_st, 4)); CK(cudaMemset(d_st, 0, 4));
    CK(cudaMalloc(&d_perm, k_cols * 4));
    std::vector<int32_t> h_perm(k_cols); for (int i = 0; i < k_cols; ++i) h_perm[i] = k_cols - 1 - i;
    CK(cudaMemcpy(d_perm, h_perm.data(), k_cols * 4, cudaMemcpyHostToDevice));
    std::vector<float> h_h(k_cols * k_cols, 0.0f); for (int i = 0; i < k_cols; ++i) h_h[i * k_cols + i] = 1.0f;
    CK(cudaMalloc(&d_h, h_h.size() * 4)); CK(cudaMemcpy(d_h, h_h.data(), h_h.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_ws, static_cast<size_t>(n_rows) * (18 * k_cols + 3 * n_grp128) * 4));
    CK(cudaMalloc(&d_q0, n_rows * k_cols)); CK(cudaMemset(d_q0, 0, n_rows * k_cols));
    CK(cudaMalloc(&d_q1, n_rows * k_cols));
    CK(cudaMemset(d_f, 0, n_rows * 64 * 4));
    for (int i = 0; i < n_rows * n_grp128; ++i) { float one = 0.1f; CK(cudaMemcpy(d_f + i, &one, 4, cudaMemcpyHostToDevice)); }
    CK(cudaMemset(d_u2, 0, 16));
    gpu_triage_cg::k_quant_encode_fp8_e4m3_b128<128><<<n_rows, 128>>>(d_w, d_u0, d_f, 0, n_rows, k_cols);
    gpu_triage_cg::k_quant_encode_mxfp8<128><<<n_rows, 128>>>(d_w, d_u0, d_s8, 0, n_rows, k_cols);
    gpu_triage_cg::k_quant_encode_mxint8<128><<<n_rows, 128>>>(d_w, d_u8, 0, n_rows, k_cols);
    gpu_triage_cg::k_quant_encode_int8_g128_ue8m7<128><<<n_rows, 128>>>(d_w, d_u0, d_s16, 0, n_rows, k_cols);
    gpu_triage_cg::k_quant_encode_plain8_g32<128><<<n_rows, 128>>>(d_w, d_u0, d_s16, 0, n_rows, k_cols);
    gpu_triage_cg::k_quant_encode_q8_0<128><<<n_rows, 128>>>(d_w, d_u8, 0, n_rows, k_cols);
    gpu_triage_cg::k_quant_encode_int6_g128_peel<128><<<n_rows, 128>>>(d_w, d_u0, d_u1, d_s16, 0, n_rows, k_cols);
    gpu_triage_cg::k_quant_encode_int7_g128_peel<128><<<n_rows, 128>>>(d_w, d_u0, d_u1, d_u2, d_s16, 0, n_rows, k_cols);
    gpu_triage_cg::k_quant_encode_w8_w4_ksplit<128><<<n_rows, 128>>>(d_w, d_perm, d_u0, d_s16, d_u1, d_s16b, 128, 0, n_rows, k_cols);
    gpu_triage_cg::k_quant_encode_mxfp6_e2m3<128><<<n_rows, 128>>>(d_w, d_u8, 0, n_rows, k_cols);
    gpu_triage_cg::k_quant_encode_q6_k<128><<<n_rows, 128>>>(d_w, d_u8, 0, n_rows, k_cols);
    gpu_triage_cg::k_quant_encode_nvfp4<128><<<n_rows, 128>>>(d_w, d_u0, 1.0f, 1, d_u2, 0, n_rows, k_cols);
    gpu_triage_cg::k_quant_encode_mxfp4<128><<<n_rows, 128>>>(d_w, d_u0, d_s8, 0, n_rows, k_cols);
    gpu_triage_cg::k_quant_encode_int4_g128<128><<<n_rows, 128>>>(d_w, d_u0, d_f, d_f2, 1, 0, 0, n_rows, k_cols);
    gpu_triage_cg::k_quant_encode_q4_k<128><<<n_rows, 128>>>(d_w, d_u0, 0, n_rows, k_cols);
    gpu_triage_cg::k_quant_encode_shq<128><<<n_rows, 128>>>(d_w, d_u0, d_f, 1.0f, 1, 1, 0, n_rows, k_cols);
    gpu_triage_cg::k_quant_encode_gsq<128><<<n_rows, 128>>>(d_w, d_q0, d_f, d_h, d_q1, d_st, d_ws, n_rows, k_cols, 128, 2, 512, 3, 0.1f);
    gpu_triage_cg::k_quant_encode_trit5<128><<<n_rows, 128>>>(d_w, d_u0, 0, n_rows, k_cols);
    gpu_triage_cg::k_quant_encode_w158a4<128><<<n_rows, 128>>>(d_w, d_u0, d_s16, 0, n_rows, k_cols);
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    (void)n_blk64; (void)n_blk32;
    CK(cudaFree(d_w)); CK(cudaFree(d_u0)); CK(cudaFree(d_u1)); CK(cudaFree(d_u2));
    CK(cudaFree(d_s16)); CK(cudaFree(d_s16b)); CK(cudaFree(d_u8)); CK(cudaFree(d_s8));
    CK(cudaFree(d_f)); CK(cudaFree(d_f2)); CK(cudaFree(d_st)); CK(cudaFree(d_perm));
    CK(cudaFree(d_h)); CK(cudaFree(d_ws)); CK(cudaFree(d_q0)); CK(cudaFree(d_q1));
    return 0;
}

int main(int argc, char** argv) {
    if (argc < 2) return 1;
    const char* mode = argv[1];
    if (strcmp(mode, "sanitize") == 0) return run_sanitize_smoke();
    FILE* fin = fopen(argv[2], "rb");
    FILE* fout = fopen(argv[3], "wb");
    if (!fin || !fout) return 4;
    const int n_rows = atoi(argv[4]);
    const int k_cols = atoi(argv[5]);
    const int n_slabs = atoi(argv[6]);
    const int p0 = (argc > 7) ? atoi(argv[7]) : 0;
    const int p1 = (argc > 8) ? atoi(argv[8]) : 0;
    const float pf = (argc > 9) ? static_cast<float>(atof(argv[9])) : 1.0f;

    std::vector<float> h_src(static_cast<size_t>(n_rows) * k_cols);
    read_bin(h_src.data(), h_src.size() * 4, fin);
    float* d_slab = nullptr;
    CK(cudaMalloc(&d_slab, static_cast<size_t>(n_rows) * k_cols * 4));

    auto run_slabs = [&](auto launch_fn) {
        int base = n_rows / n_slabs, rem = n_rows % n_slabs, roff = 0;
        for (int s = 0; s < n_slabs; ++s) {
            int sr = base + (s < rem ? 1 : 0);
            if (sr <= 0) continue;
            CK(cudaMemcpy(d_slab, h_src.data() + static_cast<size_t>(roff) * k_cols, static_cast<size_t>(sr) * k_cols * 4, cudaMemcpyHostToDevice));
            launch_fn(roff, sr);
            CK(cudaGetLastError());
            roff += sr;
        }
        CK(cudaDeviceSynchronize());
    };

    if (strcmp(mode, "fp8_e4m3_b128") == 0) {
        size_t nb = static_cast<size_t>(n_rows) * k_cols, ns = static_cast<size_t>(n_rows) * (k_cols / 128);
        uint32_t* d_q; float* d_s; CK(cudaMalloc(&d_q, nb)); CK(cudaMalloc(&d_s, ns * 4));
        run_slabs([&](int r, int sr) { gpu_triage_cg::k_quant_encode_fp8_e4m3_b128<128><<<sr, 128>>>(d_slab, d_q, d_s, r, sr, k_cols); });
        std::vector<uint8_t> hq(nb); std::vector<float> hs(ns);
        CK(cudaMemcpy(hq.data(), d_q, nb, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(hs.data(), d_s, ns * 4, cudaMemcpyDeviceToHost));
        write_bin(hq.data(), nb, fout); write_bin(hs.data(), ns * 4, fout);
        CK(cudaFree(d_q)); CK(cudaFree(d_s));
    } else if (strcmp(mode, "mxfp8") == 0) {
        size_t nb = static_cast<size_t>(n_rows) * k_cols, ns = static_cast<size_t>(n_rows) * (k_cols / 32);
        uint32_t* d_q; uint8_t* d_s; CK(cudaMalloc(&d_q, nb)); CK(cudaMalloc(&d_s, ns));
        run_slabs([&](int r, int sr) { gpu_triage_cg::k_quant_encode_mxfp8<128><<<sr, 128>>>(d_slab, d_q, d_s, r, sr, k_cols); });
        std::vector<uint8_t> hq(nb), hs(ns);
        CK(cudaMemcpy(hq.data(), d_q, nb, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(hs.data(), d_s, ns, cudaMemcpyDeviceToHost));
        write_bin(hq.data(), nb, fout); write_bin(hs.data(), ns, fout);
        CK(cudaFree(d_q)); CK(cudaFree(d_s));
    } else if (strcmp(mode, "mxint8") == 0) {
        size_t nb = static_cast<size_t>(n_rows) * (k_cols / 32) * 33;
        uint8_t* d_q; CK(cudaMalloc(&d_q, nb));
        run_slabs([&](int r, int sr) { gpu_triage_cg::k_quant_encode_mxint8<128><<<sr, 128>>>(d_slab, d_q, r, sr, k_cols); });
        std::vector<uint8_t> hq(nb); CK(cudaMemcpy(hq.data(), d_q, nb, cudaMemcpyDeviceToHost)); write_bin(hq.data(), nb, fout); CK(cudaFree(d_q));
    } else if (strcmp(mode, "int8_g128_ue8m7") == 0) {
        size_t nb = static_cast<size_t>(n_rows) * k_cols, ns = static_cast<size_t>(n_rows) * (k_cols / 128);
        uint32_t* d_q; uint16_t* d_s; CK(cudaMalloc(&d_q, nb)); CK(cudaMalloc(&d_s, ns * 2));
        run_slabs([&](int r, int sr) { gpu_triage_cg::k_quant_encode_int8_g128_ue8m7<128><<<sr, 128>>>(d_slab, d_q, d_s, r, sr, k_cols); });
        std::vector<uint8_t> hq(nb); std::vector<uint16_t> hs(ns);
        CK(cudaMemcpy(hq.data(), d_q, nb, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(hs.data(), d_s, ns * 2, cudaMemcpyDeviceToHost));
        write_bin(hq.data(), nb, fout); write_bin(hs.data(), ns * 2, fout); CK(cudaFree(d_q)); CK(cudaFree(d_s));
    } else if (strcmp(mode, "plain8_g32") == 0) {
        size_t nb = static_cast<size_t>(n_rows) * k_cols, ns = static_cast<size_t>(n_rows) * (k_cols / 32);
        uint32_t* d_q; uint16_t* d_s; CK(cudaMalloc(&d_q, nb)); CK(cudaMalloc(&d_s, ns * 2));
        run_slabs([&](int r, int sr) { gpu_triage_cg::k_quant_encode_plain8_g32<128><<<sr, 128>>>(d_slab, d_q, d_s, r, sr, k_cols); });
        std::vector<uint8_t> hq(nb); std::vector<uint16_t> hs(ns);
        CK(cudaMemcpy(hq.data(), d_q, nb, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(hs.data(), d_s, ns * 2, cudaMemcpyDeviceToHost));
        write_bin(hq.data(), nb, fout); write_bin(hs.data(), ns * 2, fout); CK(cudaFree(d_q)); CK(cudaFree(d_s));
    } else if (strcmp(mode, "q8_0") == 0) {
        size_t nb = static_cast<size_t>(n_rows) * (k_cols / 32) * 34;
        uint8_t* d_q; CK(cudaMalloc(&d_q, nb));
        run_slabs([&](int r, int sr) { gpu_triage_cg::k_quant_encode_q8_0<128><<<sr, 128>>>(d_slab, d_q, r, sr, k_cols); });
        std::vector<uint8_t> hq(nb); CK(cudaMemcpy(hq.data(), d_q, nb, cudaMemcpyDeviceToHost)); write_bin(hq.data(), nb, fout); CK(cudaFree(d_q));
    } else if (strcmp(mode, "int6_g128_peel") == 0) {
        size_t ng = static_cast<size_t>(n_rows) * (k_cols / 128);
        uint32_t *d_h4, *d_l2; uint16_t* d_s; CK(cudaMalloc(&d_h4, ng * 64)); CK(cudaMalloc(&d_l2, ng * 32)); CK(cudaMalloc(&d_s, ng * 2));
        run_slabs([&](int r, int sr) { gpu_triage_cg::k_quant_encode_int6_g128_peel<128><<<sr, 128>>>(d_slab, d_h4, d_l2, d_s, r, sr, k_cols); });
        std::vector<uint8_t> hh(ng * 64), hl(ng * 32); std::vector<uint16_t> hs(ng);
        CK(cudaMemcpy(hh.data(), d_h4, hh.size(), cudaMemcpyDeviceToHost)); CK(cudaMemcpy(hl.data(), d_l2, hl.size(), cudaMemcpyDeviceToHost)); CK(cudaMemcpy(hs.data(), d_s, ng * 2, cudaMemcpyDeviceToHost));
        write_bin(hh.data(), hh.size(), fout); write_bin(hl.data(), hl.size(), fout); write_bin(hs.data(), ng * 2, fout);
        CK(cudaFree(d_h4)); CK(cudaFree(d_l2)); CK(cudaFree(d_s));
    } else if (strcmp(mode, "int7_g128_peel") == 0) {
        size_t ng = static_cast<size_t>(n_rows) * (k_cols / 128);
        uint32_t *d_h4, *d_l2, *d_l1; uint16_t* d_s;
        CK(cudaMalloc(&d_h4, ng * 64)); CK(cudaMalloc(&d_l2, ng * 32)); CK(cudaMalloc(&d_l1, ng * 16)); CK(cudaMalloc(&d_s, ng * 2));
        run_slabs([&](int r, int sr) { gpu_triage_cg::k_quant_encode_int7_g128_peel<128><<<sr, 128>>>(d_slab, d_h4, d_l2, d_l1, d_s, r, sr, k_cols); });
        std::vector<uint8_t> hh(ng * 64), hl2(ng * 32), hl1(ng * 16); std::vector<uint16_t> hs(ng);
        CK(cudaMemcpy(hh.data(), d_h4, hh.size(), cudaMemcpyDeviceToHost)); CK(cudaMemcpy(hl2.data(), d_l2, hl2.size(), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hl1.data(), d_l1, hl1.size(), cudaMemcpyDeviceToHost)); CK(cudaMemcpy(hs.data(), d_s, ng * 2, cudaMemcpyDeviceToHost));
        write_bin(hh.data(), hh.size(), fout); write_bin(hl2.data(), hl2.size(), fout); write_bin(hl1.data(), hl1.size(), fout); write_bin(hs.data(), ng * 2, fout);
        CK(cudaFree(d_h4)); CK(cudaFree(d_l2)); CK(cudaFree(d_l1)); CK(cudaFree(d_s));
    } else if (strcmp(mode, "w8_w4_ksplit") == 0) {
        int k_split = p0;
        std::vector<int32_t> h_perm(k_cols); read_bin(h_perm.data(), h_perm.size() * 4, fin);
        int32_t* d_perm; CK(cudaMalloc(&d_perm, h_perm.size() * 4)); CK(cudaMemcpy(d_perm, h_perm.data(), h_perm.size() * 4, cudaMemcpyHostToDevice));
        size_t nw8 = static_cast<size_t>(n_rows) * (k_split / 128), nw4 = static_cast<size_t>(n_rows) * ((k_cols - k_split) / 128);
        uint32_t *d_w8, *d_w4; uint16_t *d_s8, *d_s4;
        CK(cudaMalloc(&d_w8, nw8 * 128)); CK(cudaMalloc(&d_s8, nw8 * 2)); CK(cudaMalloc(&d_w4, nw4 * 64)); CK(cudaMalloc(&d_s4, nw4 * 2));
        run_slabs([&](int r, int sr) { gpu_triage_cg::k_quant_encode_w8_w4_ksplit<128><<<sr, 128>>>(d_slab, d_perm, d_w8, d_s8, d_w4, d_s4, k_split, r, sr, k_cols); });
        std::vector<uint8_t> hw8(nw8 * 128), hw4(nw4 * 64); std::vector<uint16_t> hs8(nw8), hs4(nw4);
        CK(cudaMemcpy(hw8.data(), d_w8, hw8.size(), cudaMemcpyDeviceToHost)); CK(cudaMemcpy(hs8.data(), d_s8, nw8 * 2, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hw4.data(), d_w4, hw4.size(), cudaMemcpyDeviceToHost)); CK(cudaMemcpy(hs4.data(), d_s4, nw4 * 2, cudaMemcpyDeviceToHost));
        write_bin(hw8.data(), hw8.size(), fout); write_bin(hs8.data(), nw8 * 2, fout); write_bin(hw4.data(), hw4.size(), fout); write_bin(hs4.data(), nw4 * 2, fout);
        CK(cudaFree(d_perm)); CK(cudaFree(d_w8)); CK(cudaFree(d_s8)); CK(cudaFree(d_w4)); CK(cudaFree(d_s4));
    } else if (strcmp(mode, "mxfp6_e2m3") == 0) {
        size_t nb = static_cast<size_t>(n_rows) * (k_cols / 32) * 25;
        uint8_t* d_q; CK(cudaMalloc(&d_q, nb));
        run_slabs([&](int r, int sr) { gpu_triage_cg::k_quant_encode_mxfp6_e2m3<128><<<sr, 128>>>(d_slab, d_q, r, sr, k_cols); });
        std::vector<uint8_t> hq(nb); CK(cudaMemcpy(hq.data(), d_q, nb, cudaMemcpyDeviceToHost)); write_bin(hq.data(), nb, fout); CK(cudaFree(d_q));
    } else if (strcmp(mode, "q6_k") == 0) {
        size_t nb = static_cast<size_t>(n_rows) * (k_cols / 256) * 210;
        uint8_t* d_q; CK(cudaMalloc(&d_q, nb));
        run_slabs([&](int r, int sr) { gpu_triage_cg::k_quant_encode_q6_k<128><<<sr, 128>>>(d_slab, d_q, r, sr, k_cols); });
        std::vector<uint8_t> hq(nb); CK(cudaMemcpy(hq.data(), d_q, nb, cudaMemcpyDeviceToHost)); write_bin(hq.data(), nb, fout); CK(cudaFree(d_q));
    } else if (strcmp(mode, "nvfp4") == 0) {
        size_t nb = static_cast<size_t>(n_rows) * (k_cols / 64) * 36;
        uint32_t *d_q, *d_wins; CK(cudaMalloc(&d_q, nb)); CK(cudaMalloc(&d_wins, 4)); CK(cudaMemset(d_wins, 0, 4));
        run_slabs([&](int r, int sr) { gpu_triage_cg::k_quant_encode_nvfp4<128><<<sr, 128>>>(d_slab, d_q, pf, p0, d_wins, r, sr, k_cols); });
        std::vector<uint8_t> hq(nb); uint32_t hw = 0;
        CK(cudaMemcpy(hq.data(), d_q, nb, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(&hw, d_wins, 4, cudaMemcpyDeviceToHost));
        write_bin(hq.data(), nb, fout); write_bin(&hw, 4, fout); CK(cudaFree(d_q)); CK(cudaFree(d_wins));
    } else if (strcmp(mode, "mxfp4") == 0) {
        size_t nb = static_cast<size_t>(n_rows) * (k_cols / 32) * 16, ns = static_cast<size_t>(n_rows) * (k_cols / 32);
        uint32_t* d_q; uint8_t* d_s; CK(cudaMalloc(&d_q, nb)); CK(cudaMalloc(&d_s, ns));
        run_slabs([&](int r, int sr) { gpu_triage_cg::k_quant_encode_mxfp4<128><<<sr, 128>>>(d_slab, d_q, d_s, r, sr, k_cols); });
        std::vector<uint8_t> hq(nb), hs(ns);
        CK(cudaMemcpy(hq.data(), d_q, nb, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(hs.data(), d_s, ns, cudaMemcpyDeviceToHost));
        write_bin(hq.data(), nb, fout); write_bin(hs.data(), ns, fout); CK(cudaFree(d_q)); CK(cudaFree(d_s));
    } else if (strcmp(mode, "int4_g128") == 0) {
        size_t ng = static_cast<size_t>(n_rows) * (k_cols / 128);
        std::vector<float> h_s(ng, 0.0f), h_zp(ng, 0.0f);
        if (p1 != 0) { read_bin(h_s.data(), ng * 4, fin); read_bin(h_zp.data(), ng * 4, fin); }
        uint32_t* d_q; float *d_s, *d_zp;
        CK(cudaMalloc(&d_q, ng * 64)); CK(cudaMalloc(&d_s, ng * 4)); CK(cudaMalloc(&d_zp, ng * 4));
        CK(cudaMemcpy(d_s, h_s.data(), ng * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(d_zp, h_zp.data(), ng * 4, cudaMemcpyHostToDevice));
        run_slabs([&](int r, int sr) { gpu_triage_cg::k_quant_encode_int4_g128<128><<<sr, 128>>>(d_slab, d_q, d_s, d_zp, p0, p1, r, sr, k_cols); });
        std::vector<uint8_t> hq(ng * 64);
        CK(cudaMemcpy(hq.data(), d_q, hq.size(), cudaMemcpyDeviceToHost)); CK(cudaMemcpy(h_s.data(), d_s, ng * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(h_zp.data(), d_zp, ng * 4, cudaMemcpyDeviceToHost));
        write_bin(hq.data(), hq.size(), fout); write_bin(h_s.data(), ng * 4, fout); write_bin(h_zp.data(), ng * 4, fout);
        CK(cudaFree(d_q)); CK(cudaFree(d_s)); CK(cudaFree(d_zp));
    } else if (strcmp(mode, "q4_k") == 0) {
        size_t nb = static_cast<size_t>(n_rows) * (k_cols / 256) * 144;
        uint32_t* d_q; CK(cudaMalloc(&d_q, nb));
        run_slabs([&](int r, int sr) { gpu_triage_cg::k_quant_encode_q4_k<128><<<sr, 128>>>(d_slab, d_q, r, sr, k_cols); });
        std::vector<uint8_t> hq(nb); CK(cudaMemcpy(hq.data(), d_q, nb, cudaMemcpyDeviceToHost)); write_bin(hq.data(), nb, fout); CK(cudaFree(d_q));
    } else if (strcmp(mode, "shq") == 0) {
        size_t nb = static_cast<size_t>(n_rows) * (k_cols / 64) * 36;
        uint32_t* d_q; float* d_rc; CK(cudaMalloc(&d_q, nb)); CK(cudaMalloc(&d_rc, n_rows * 4));
        run_slabs([&](int r, int sr) { gpu_triage_cg::k_quant_encode_shq<128><<<sr, 128>>>(d_slab, d_q, d_rc, pf, p0, p1, r, sr, k_cols); });
        std::vector<uint8_t> hq(nb); std::vector<float> hrc(n_rows);
        CK(cudaMemcpy(hq.data(), d_q, nb, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(hrc.data(), d_rc, n_rows * 4, cudaMemcpyDeviceToHost));
        write_bin(hq.data(), nb, fout); write_bin(hrc.data(), n_rows * 4, fout); CK(cudaFree(d_q)); CK(cudaFree(d_rc));
    } else if (strcmp(mode, "gsq") == 0) {
        int group_size = 32, bits = p0, cal_tokens = p1, n_iters = 40;
        int n_grp = (k_cols + group_size - 1) / group_size;
        std::vector<int8_t> h_q0(static_cast<size_t>(n_rows) * k_cols); read_bin(h_q0.data(), h_q0.size(), fin);
        std::vector<float> h_sc(static_cast<size_t>(n_rows) * n_grp); read_bin(h_sc.data(), h_sc.size() * 4, fin);
        std::vector<float> h_hcal(static_cast<size_t>(k_cols) * k_cols); read_bin(h_hcal.data(), h_hcal.size() * 4, fin);
        int8_t *d_q0, *d_out; float *d_sc, *d_h, *d_ws; int32_t* d_st;
        CK(cudaMalloc(&d_q0, h_q0.size())); CK(cudaMemcpy(d_q0, h_q0.data(), h_q0.size(), cudaMemcpyHostToDevice));
        CK(cudaMalloc(&d_out, h_q0.size())); CK(cudaMemset(d_out, 0x77, h_q0.size()));
        CK(cudaMalloc(&d_sc, h_sc.size() * 4)); CK(cudaMemcpy(d_sc, h_sc.data(), h_sc.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&d_h, h_hcal.size() * 4)); CK(cudaMemcpy(d_h, h_hcal.data(), h_hcal.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&d_ws, static_cast<size_t>(n_rows) * (18 * k_cols + 3 * n_grp) * 4));
        CK(cudaMalloc(&d_st, 4)); int32_t st_init = 99; CK(cudaMemcpy(d_st, &st_init, 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_slab, h_src.data(), h_src.size() * 4, cudaMemcpyHostToDevice));
        gpu_triage_cg::k_quant_encode_gsq<128><<<n_rows, 128>>>(d_slab, d_q0, d_sc, d_h, d_out, d_st, d_ws, n_rows, k_cols, group_size, bits, cal_tokens, n_iters, pf);
        CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
        int32_t h_st = 0; std::vector<int8_t> h_out(h_q0.size());
        CK(cudaMemcpy(&h_st, d_st, 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(h_out.data(), d_out, h_out.size(), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h_sc.data(), d_sc, h_sc.size() * 4, cudaMemcpyDeviceToHost));
        write_bin(&h_st, 4, fout); write_bin(h_out.data(), h_out.size(), fout); write_bin(h_sc.data(), h_sc.size() * 4, fout);
        CK(cudaFree(d_q0)); CK(cudaFree(d_out)); CK(cudaFree(d_sc)); CK(cudaFree(d_h)); CK(cudaFree(d_ws)); CK(cudaFree(d_st));
    } else if (strcmp(mode, "trit5") == 0) {
        size_t nb = static_cast<size_t>(n_rows) * (k_cols / 128) * 28;
        uint32_t* d_q; CK(cudaMalloc(&d_q, nb));
        run_slabs([&](int r, int sr) { gpu_triage_cg::k_quant_encode_trit5<128><<<sr, 128>>>(d_slab, d_q, r, sr, k_cols); });
        std::vector<uint8_t> hq(nb); CK(cudaMemcpy(hq.data(), d_q, nb, cudaMemcpyDeviceToHost)); write_bin(hq.data(), nb, fout); CK(cudaFree(d_q));
    } else if (strcmp(mode, "w158a4") == 0) {
        size_t ng = static_cast<size_t>(n_rows) * (k_cols / 128);
        uint32_t* d_q; uint16_t* d_s; CK(cudaMalloc(&d_q, ng * 32)); CK(cudaMalloc(&d_s, ng * 2));
        run_slabs([&](int r, int sr) { gpu_triage_cg::k_quant_encode_w158a4<128><<<sr, 128>>>(d_slab, d_q, d_s, r, sr, k_cols); });
        std::vector<uint8_t> hq(ng * 32); std::vector<uint16_t> hs(ng);
        CK(cudaMemcpy(hq.data(), d_q, hq.size(), cudaMemcpyDeviceToHost)); CK(cudaMemcpy(hs.data(), d_s, ng * 2, cudaMemcpyDeviceToHost));
        write_bin(hq.data(), hq.size(), fout); write_bin(hs.data(), ng * 2, fout); CK(cudaFree(d_q)); CK(cudaFree(d_s));
    }
    CK(cudaFree(d_slab));
    fclose(fin); fclose(fout);
    return 0;
}
"""


def _mse(a: list[list[float]], b: list[list[float]]) -> float:
    tot = 0.0
    n = 0
    for ra, rb in zip(a, b, strict=True):
        for x, y in zip(ra, rb, strict=True):
            d = float(x) - float(y)
            tot += d * d
            n += 1
    return tot / max(1, n)


def _max_abs_err(a: list[list[float]], b: list[list[float]]) -> float:
    return max(abs(float(x) - float(y)) for ra, rb in zip(a, b, strict=True) for x, y in zip(ra, rb, strict=True))


def _mean_err(ref: list[list[float]], dec: list[list[float]]) -> float:
    tot = 0.0
    n = 0
    for rr, dr in zip(ref, dec, strict=True):
        for r, d in zip(rr, dr, strict=True):
            tot += float(d) - float(r)
            n += 1
    return tot / max(1, n)


def _pack_f32_rows(rows: list[list[float]]) -> bytes:
    flat = [float(x) for r in rows for x in r]
    return struct.pack(f"<{len(flat)}f", *flat)


def _make_gauss_rows(n_rows: int, k_cols: int, seed: int) -> list[list[float]]:
    rng = random.Random(seed)
    return [[rng.gauss(0.0, 1.0) for _ in range(k_cols)] for _ in range(n_rows)]


class TestEncodeScalarEncoders(unittest.TestCase):
    _tmp: tempfile.TemporaryDirectory[str] | None = None
    _exe: Path | None = None

    @classmethod
    def tearDownClass(cls) -> None:
        if cls._tmp is not None:
            cls._tmp.cleanup()
            cls._tmp = None
        cls._exe = None

    @classmethod
    def _ensure_driver(cls) -> Path:
        if cls._exe is not None:
            return cls._exe
        dev = probe_live_cuda_device()
        nvcc = shutil.which("nvcc")
        if dev is None or int(dev.get("sm_num") or 0) < 89 or not nvcc:
            raise unittest.SkipTest("requires live sm_89+ GPU and nvcc")
        cls._tmp = tempfile.TemporaryDirectory(prefix="cg_r83b_drv_")
        src_p = Path(cls._tmp.name) / "drv.cu"
        exe_p = Path(cls._tmp.name) / "drv"
        body = render_encode_scalar_cu(mode="all", block_threads=128)
        src_p.write_text(_DRIVER_SRC.replace("__CODE_BODY__", body), encoding="utf-8")
        r = subprocess.run(
            [nvcc, "-O3", "-std=c++20", *nvcc_arch_flags("sm_89"), str(src_p), "-o", str(exe_p)],
            text=True, capture_output=True, check=False, timeout=120,
        )
        if r.returncode != 0:
            raise AssertionError(f"nvcc build failed:\n{r.stderr}")
        cls._exe = exe_p
        return exe_p

    def _run_gpu(
        self, mode: str, rows: list[list[float]], *,
        n_slabs: int = 1, p0: int = 0, p1: int = 0, pf: float = 1.0, extra_in: bytes = b"",
    ) -> bytes:
        exe = self._ensure_driver()
        n_rows, k_cols = len(rows), len(rows[0])
        with tempfile.TemporaryDirectory(prefix="cg_r83b_io_") as td:
            fin = Path(td) / "in.bin"
            fout = Path(td) / "out.bin"
            fin.write_bytes(_pack_f32_rows(rows) + extra_in)
            r = subprocess.run(
                [str(exe), mode, str(fin), str(fout), str(n_rows), str(k_cols), str(n_slabs), str(p0), str(p1), repr(pf)],
                text=True, capture_output=True, check=False, timeout=60,
            )
            self.assertEqual(r.returncode, 0, f"driver failed ({mode}):\n{r.stderr}")
            return fout.read_bytes()

    def test_parity_all_tiers_and_multislab_bit_exact(self) -> None:
        n_rows, k_cols = 8, 256
        rows = _make_gauss_rows(n_rows, k_cols, seed=101)

        # 8-bit formats: exact byte-level parity & 1-slab == multi-slab
        for mode in ("fp8_e4m3_b128", "mxfp8", "mxint8", "int8_g128_ue8m7", "plain8_g32", "q8_0"):
            raw1 = self._run_gpu(mode, rows, n_slabs=1)
            raw3 = self._run_gpu(mode, rows, n_slabs=3)
            self.assertEqual(raw1, raw3, f"{mode}: 1-slab != 3-slab")
            if mode == "fp8_e4m3_b128":
                cq, cs, _ = encode_decode_fp8_e4m3_b128_fp64(rows)
                gq = raw1[: n_rows * k_cols]
                gs = list(struct.unpack(f"<{n_rows * (k_cols // 128)}f", raw1[n_rows * k_cols :]))
                self.assertEqual(gq, cq)
                for a, b in zip(gs, cs, strict=True):
                    self.assertAlmostEqual(a, b, places=6)
                dec = [[e4m3_to_f32(gq[r * k_cols + c]) * gs[r * (k_cols // 128) + (c // 128)] for c in range(k_cols)] for r in range(n_rows)]
            elif mode == "mxfp8":
                cq, cs, _ = encode_decode_mxfp8_fp64(rows)
                self.assertEqual(raw1[: n_rows * k_cols], cq)
                self.assertEqual(raw1[n_rows * k_cols :], cs)
                dec = [[e4m3_to_f32(cq[r * k_cols + c]) * e8m0_to_f32(cs[r * (k_cols // 32) + (c // 32)]) for c in range(k_cols)] for r in range(n_rows)]
            elif mode == "mxint8":
                cb, dec = encode_decode_mxint8_fp64(rows)
                self.assertEqual(raw1, cb)
            elif mode in ("int8_g128_ue8m7", "plain8_g32"):
                gsz = 128 if mode == "int8_g128_ue8m7" else 32
                cq, cs, dec = encode_decode_int8_grouped_fp64(rows, gsz)
                self.assertEqual(raw1[: n_rows * k_cols], cq)
                gs = list(struct.unpack(f"<{len(cs)}H", raw1[n_rows * k_cols :]))
                self.assertEqual(gs, cs)
            else:
                cb, dec = encode_decode_q8_0_fp64(rows)
                self.assertEqual(raw1, cb)
                # Spot-check q8_0 f16 scale decode sanity.
                self.assertGreater(f16_to_f32(struct.unpack_from("<H", raw1, 0)[0]), 0.0)
            self.assertLess(_mse(rows, dec), 0.01, f"{mode} MSE too high")

        # 6-bit formats
        raw_m6 = self._run_gpu("mxfp6_e2m3", rows, n_slabs=1)
        self.assertEqual(raw_m6, self._run_gpu("mxfp6_e2m3", rows, n_slabs=3))
        cm6, dec_m6 = encode_decode_mxfp6_e2m3_fp64(rows)
        self.assertEqual(raw_m6, cm6)
        self.assertLess(_mse(rows, dec_m6), 0.05)

        raw_q6 = self._run_gpu("q6_k", rows, n_slabs=1)
        self.assertEqual(raw_q6, self._run_gpu("q6_k", rows, n_slabs=3))
        dec_q6 = decode_q6_k_bytes(raw_q6, n_rows, k_cols)
        self.assertLess(_mse(rows, dec_q6), 0.01)

        # 4-bit formats
        raw_m4 = self._run_gpu("mxfp4", rows, n_slabs=1)
        self.assertEqual(raw_m4, self._run_gpu("mxfp4", rows, n_slabs=3))
        qsz_m4 = n_rows * (k_cols // 32) * 16
        dec_m4 = decode_mxfp4_bytes(raw_m4[:qsz_m4], raw_m4[qsz_m4:], n_rows, k_cols)
        self.assertLess(_mse(rows, dec_m4), 0.25)

        raw_q4k = self._run_gpu("q4_k", rows, n_slabs=1)
        self.assertEqual(raw_q4k, self._run_gpu("q4_k", rows, n_slabs=3))
        dec_q4k = decode_q4_k_bytes(raw_q4k, n_rows, k_cols)
        self.assertLess(_mse(rows, dec_q4k), 0.06)

        # w8_w4_ksplit with non-trivial column permutation
        perm = [(c * 37 + 13) % k_cols for c in range(k_cols)]
        perm_b = struct.pack(f"<{k_cols}i", *perm)
        raw_ks = self._run_gpu("w8_w4_ksplit", rows, n_slabs=1, p0=128, extra_in=perm_b)
        self.assertEqual(raw_ks, self._run_gpu("w8_w4_ksplit", rows, n_slabs=3, p0=128, extra_in=perm_b))
        nw8 = n_rows * (128 // 128)
        off = nw8 * 128
        w8_q = raw_ks[:off]
        w8_s = list(struct.unpack_from(f"<{nw8}H", raw_ks, off))
        off += nw8 * 2
        w4_q = raw_ks[off : off + nw8 * 64]
        w4_s = list(struct.unpack_from(f"<{nw8}H", raw_ks, off + nw8 * 64))
        for r in range(n_rows):
            for j in range(128):
                q8_v = struct.unpack_from("<b", w8_q, r * 128 + j)[0]
                self.assertAlmostEqual(q8_v * ue8m7_to_f32(w8_s[r]), rows[r][perm[j]], delta=0.05)
        dec_w4 = [
            [
                float(((w4_q[r * 64 + (j >> 1)] >> ((j & 1) * 4)) & 0xF) - 8) * ue8m7_to_f32(w4_s[r])
                for j in range(128)
            ]
            for r in range(n_rows)
        ]
        ref_w4 = [[rows[r][perm[128 + j]] for j in range(128)] for r in range(n_rows)]
        self.assertLess(_mse(ref_w4, dec_w4), 0.1)

        # Ternary trit5 & w158a4
        raw_t5 = self._run_gpu("trit5", rows, n_slabs=1)
        self.assertEqual(raw_t5, self._run_gpu("trit5", rows, n_slabs=3))
        dec_t5 = decode_trit5_bytes(raw_t5, n_rows, k_cols)
        self.assertLess(_mse(rows, dec_t5), 0.4)

        raw_w158 = self._run_gpu("w158a4", rows, n_slabs=1)
        self.assertEqual(raw_w158, self._run_gpu("w158a4", rows, n_slabs=3))
        qsz_t = n_rows * (k_cols // 128) * 32
        sc_t = list(struct.unpack(f"<{n_rows * (k_cols // 128)}H", raw_w158[qsz_t:]))
        dec_w158 = decode_w158a4_bytes(raw_w158[:qsz_t], sc_t, n_rows, k_cols)
        self.assertLess(_mse(rows, dec_w158), 0.4)

    def test_nvfp4_four_over_six_beats_standard_mse(self) -> None:
        rows = _make_gauss_rows(32, 256, seed=77)
        raw_6 = self._run_gpu("nvfp4", rows, p0=0, pf=1.0)
        raw_46 = self._run_gpu("nvfp4", rows, p0=1, pf=1.0)
        qlen = 32 * (256 // 64) * 36
        wins_6 = struct.unpack_from("<I", raw_6, qlen)[0]
        wins_46 = struct.unpack_from("<I", raw_46, qlen)[0]
        self.assertEqual(wins_6, 0)
        self.assertGreater(wins_46, 100)
        # Verify exact GPU vs CPU FP64 byte parity for nvfp4 4/6
        cpu_raw, cpu_wins, _ = encode_decode_nvfp4_fp64(rows, tensor_scale=1.0, use_4over6=True)
        self.assertEqual(raw_46[:qlen], cpu_raw)
        self.assertEqual(wins_46, cpu_wins)
        dec_6 = decode_nvfp4_bytes(raw_6[:qlen], 32, 256)
        dec_46 = decode_nvfp4_bytes(raw_46[:qlen], 32, 256)
        mse_6 = _mse(rows, dec_6)
        mse_46 = _mse(rows, dec_46)
        gain = 1.0 - (mse_46 / mse_6)
        self.assertGreaterEqual(gain, 0.10, f"4/6 gain {gain:.4f} < 10% (mse6={mse_6}, mse46={mse_46})")

    def test_shq_sign_bit_mirroring_beats_nvfp4_and_nomirror(self) -> None:
        rng = random.Random(303)
        n_rows, k_cols = 16, 256
        # Mixed-sign shifted asymmetric blocks: half centered at +3.0, half at -3.0 with std=0.45.
        rows = [
            [(3.0 if ((c // 16) % 2 == 0) else -3.0) + rng.gauss(0.0, 0.45) for c in range(k_cols)]
            for _ in range(n_rows)
        ]
        qlen = n_rows * (k_cols // 64) * 36
        raw_std = self._run_gpu("nvfp4", rows, p0=0, pf=1.0)[:qlen]
        raw_nomir = self._run_gpu("shq", rows, p0=0, p1=0, pf=1.0)
        raw_shq = self._run_gpu("shq", rows, p0=0, p1=1, pf=1.0)

        rc_nomir = list(struct.unpack_from(f"<{n_rows}f", raw_nomir, qlen))
        rc_shq = list(struct.unpack_from(f"<{n_rows}f", raw_shq, qlen))
        # Confirm bit 7 (0x80) sign-mirror flag is actively used in SHq UE4M3 scale bytes.
        mirror_count = sum(1 for r in range(n_rows) for b in range(k_cols // 64) for s in range(4) if raw_shq[(r * (k_cols // 64) + b) * 36 + s] & 0x80)
        self.assertGreater(mirror_count, 0, "SHq failed to set UE4M3 bit-7 sign-mirror flag")

        mse_std = _mse(rows, decode_nvfp4_bytes(raw_std, n_rows, k_cols))
        mse_nomir = _mse(rows, decode_nvfp4_bytes(raw_nomir[:qlen], n_rows, k_cols, row_c=rc_nomir))
        mse_shq = _mse(rows, decode_nvfp4_bytes(raw_shq[:qlen], n_rows, k_cols, row_c=rc_shq))
        self.assertLess(mse_shq, mse_std * 0.25, f"SHq did not beat std nvfp4: shq={mse_shq} std={mse_std}")
        self.assertLess(mse_shq, mse_nomir * 0.5, f"SHq mirror did not beat no-mirror: shq={mse_shq} nomir={mse_nomir}")

    def test_int6_int7_peel_unbiased_and_int4_idempotent(self) -> None:
        n_rows, k_cols = 32, 256
        rows = _make_gauss_rows(n_rows, k_cols, seed=55)
        ng = n_rows * (k_cols // 128)

        # int6_g128_peel unbiased hi4 check
        r6 = self._run_gpu("int6_g128_peel", rows)
        h4_6 = r6[: ng * 64]
        l2_6 = r6[ng * 64 : ng * 96]
        sc_6 = list(struct.unpack_from(f"<{ng}H", r6, ng * 96))
        dec6_full = decode_int6_peel_planes(h4_6, l2_6, sc_6, n_rows, k_cols, peel_hi4_only=False)
        dec6_hi4 = decode_int6_peel_planes(h4_6, l2_6, sc_6, n_rows, k_cols, peel_hi4_only=True)
        self.assertLess(abs(_mean_err(rows, dec6_hi4)), 1.0e-2)
        self.assertLess(_mse(rows, dec6_full), _mse(rows, dec6_hi4) * 0.15)

        # int7_g128_peel unbiased hi4 & int6 peels + full 7-bit precision
        r7 = self._run_gpu("int7_g128_peel", rows)
        h4_7 = r7[: ng * 64]
        l2_7 = r7[ng * 64 : ng * 96]
        l1_7 = r7[ng * 96 : ng * 112]
        sc_7 = list(struct.unpack_from(f"<{ng}H", r7, ng * 112))
        dec7_full = decode_int7_peel_planes(h4_7, l2_7, l1_7, sc_7, n_rows, k_cols, peel_mode="full")
        dec7_int6 = decode_int7_peel_planes(h4_7, l2_7, l1_7, sc_7, n_rows, k_cols, peel_mode="int6")
        dec7_hi4 = decode_int7_peel_planes(h4_7, l2_7, l1_7, sc_7, n_rows, k_cols, peel_mode="hi4")
        self.assertLess(abs(_mean_err(rows, dec7_hi4)), 1.0e-2)
        self.assertLess(abs(_mean_err(rows, dec7_int6)), 1.0e-2)
        self.assertLess(_mse(rows, dec7_full), _mse(rows, dec7_int6) * 0.5)
        self.assertLess(_mse(rows, dec7_full), 5.0e-4)

        # int4_g128 idempotent re-encode (preserve_scale_zp=1 -> max_abs_err == 0.0)
        # Create skewed asymmetric matrix where naive re-quant drifts scale/zp!
        asym_rows = [[0.5 + 0.3 * math.sin(0.2 * c + r) for c in range(k_cols)] for r in range(8)]
        ng_a = 8 * (k_cols // 128)
        enc1 = self._run_gpu("int4_g128", asym_rows, p0=1, p1=0)
        qs1 = enc1[: ng_a * 64]
        sc1_b = enc1[ng_a * 64 : ng_a * 68]
        zp1_b = enc1[ng_a * 68 : ng_a * 72]
        sc1 = list(struct.unpack(f"<{ng_a}f", sc1_b))
        zp1 = list(struct.unpack(f"<{ng_a}f", zp1_b))
        dec1 = decode_int4_g128_bytes(qs1, sc1, zp1, 8, k_cols, is_asym=True)
        # Re-encode WITH preserve_scale_zp=1 -> 0 drift, bit-exact!
        enc2_pres = self._run_gpu("int4_g128", dec1, p0=1, p1=1, extra_in=sc1_b + zp1_b)
        qs2 = enc2_pres[: ng_a * 64]
        dec2 = decode_int4_g128_bytes(qs2, sc1, zp1, 8, k_cols, is_asym=True)
        self.assertEqual(qs1, qs2)
        self.assertEqual(_max_abs_err(dec1, dec2), 0.0)

    def test_gsq_improves_cal_and_val_and_fails_closed(self) -> None:
        rng = random.Random(909)
        n_rows, k_cols, cal_n, val_n = 4, 64, 512, 512
        # Correlated Gaussian activations X_cal and X_val -> H_cal, H_val.
        def make_h(n_tok: int, seed_val: int) -> list[list[float]]:
            lr = random.Random(seed_val)
            x_mat = []
            for _ in range(n_tok):
                z = lr.gauss(0.0, 1.0)
                x_mat.append([0.6 * z + lr.gauss(0.0, 1.0) for _ in range(k_cols)])
            h = [[0.0] * k_cols for _ in range(k_cols)]
            inv_n = 1.0 / float(n_tok)
            for row_x in x_mat:
                for i in range(k_cols):
                    xi = row_x[i] * inv_n
                    hi = h[i]
                    for j in range(k_cols):
                        hi[j] += xi * row_x[j]
            return h

        h_cal = make_h(cal_n, 17)
        h_val = make_h(val_n, 99)
        w_rows = [[rng.gauss(0.0, 0.5) for _ in range(k_cols)] for _ in range(n_rows)]

        def quad_mse(q_mat: list[list[int]], s_mat: list[list[float]], h_mat: list[list[float]]) -> float:
            tot = 0.0
            for r in range(n_rows):
                err = [float(q_mat[r][c]) * s_mat[r][c // 32] - w_rows[r][c] for c in range(k_cols)]
                for i in range(k_cols):
                    ei = err[i]
                    tot += ei * sum(h_mat[i][j] * err[j] for j in range(k_cols))
            return tot / float(n_rows)

        # 1. Fail-closed guard in Python AND on GPU when cal_tokens <= k_cols
        with self.assertRaises(ValueError):
            run_gsq_guard(k_cols, k_cols)
        with self.assertRaises(ValueError):
            run_gsq_guard(k_cols - 1, k_cols)

        q0_2, s0_2 = gptq_warm_start_fp64(w_rows, h_cal, group_size=32, bits=2)
        extra_bad = (
            bytes(q & 0xFF for r in q0_2 for q in r)
            + struct.pack(f"<{n_rows * 2}f", *[s for r in s0_2 for s in r])
            + struct.pack(f"<{k_cols * k_cols}f", *[v for r in h_cal for v in r])
        )
        out_bad = self._run_gpu("gsq", w_rows, p0=2, p1=k_cols, pf=0.2, extra_in=extra_bad)
        st_bad = struct.unpack_from("<i", out_bad, 0)[0]
        self.assertNotEqual(st_bad, 0, "GPU GSQ must fail closed when cal_tokens <= k_cols")

        # 2. Live GPU GSQ beats GPTQ warm-start on BOTH cal and held-out val for bits=2 (G2) & bits=3 (5-shift)!
        for bits in (2, 3):
            q0, s0 = gptq_warm_start_fp64(w_rows, h_cal, group_size=32, bits=bits)
            extra = (
                bytes(q & 0xFF for r in q0 for q in r)
                + struct.pack(f"<{n_rows * 2}f", *[s for r in s0 for s in r])
                + struct.pack(f"<{k_cols * k_cols}f", *[v for r in h_cal for v in r])
            )
            out_g = self._run_gpu("gsq", w_rows, p0=bits, p1=cal_n, pf=0.25, extra_in=extra)
            st_ok = struct.unpack_from("<i", out_g, 0)[0]
            self.assertEqual(st_ok, 0)
            q_flat = struct.unpack_from(f"<{n_rows * k_cols}b", out_g, 4)
            s_flat = struct.unpack_from(f"<{n_rows * 2}f", out_g, 4 + n_rows * k_cols)
            qg = [list(q_flat[r * k_cols : (r + 1) * k_cols]) for r in range(n_rows)]
            sg = [list(s_flat[r * 2 : (r + 1) * 2]) for r in range(n_rows)]
            cal_base = quad_mse(q0, s0, h_cal)
            cal_gsq = quad_mse(qg, sg, h_cal)
            val_base = quad_mse(q0, s0, h_val)
            val_gsq = quad_mse(qg, sg, h_val)
            self.assertLess(cal_gsq, cal_base, f"GPU GSQ bits={bits} did not improve cal MSE")
            self.assertLess(val_gsq, val_base, f"GPU GSQ bits={bits} did not improve held-out val MSE")

        # 3. CPU FP64 GSQ reference check
        ref = gsq_refine_fp64(w_rows, h_cal, cal_tokens=cal_n, group_size=32, bits=2, n_iters=40, lr=0.25)
        self.assertLess(quad_mse(ref["gsq_q"], ref["gsq_scales"], h_cal), quad_mse(ref["gptq_q"], ref["gptq_scales"], h_cal))
        self.assertLess(quad_mse(ref["gsq_q"], ref["gsq_scales"], h_val), quad_mse(ref["gptq_q"], ref["gptq_scales"], h_val))

    def test_static_gates_hygiene_ptxas_faial_and_four_tool_sanitize(self) -> None:
        exe = self._ensure_driver()
        skel = ROOT / "templates" / "backends" / "cuda" / "skel_encode_lattice_scalar.cuh"
        hyg_s = subprocess.run([sys.executable, str(SCRIPTS / "gpu_diag.py"), "hygiene", str(skel), "--strict"], text=True, capture_output=True, check=False)
        self.assertEqual(hyg_s.returncode, 0, f"skeleton hygiene failed:\n{hyg_s.stdout}\n{hyg_s.stderr}")

        with tempfile.TemporaryDirectory(prefix="cg_r83b_stat_") as td:
            for mode in SCALAR_ENCODE_MODES:
                cu = Path(td) / f"enc_{mode}.cu"
                cu.write_text(render_encode_scalar_cu(mode=mode, block_threads=128), encoding="utf-8")
                hyg = subprocess.run([sys.executable, str(SCRIPTS / "gpu_diag.py"), "hygiene", str(cu), "--strict"], text=True, capture_output=True, check=False)
                self.assertEqual(hyg.returncode, 0, f"hygiene failed ({mode}):\n{hyg.stdout}\n{hyg.stderr}")
                ptx = subprocess.run([sys.executable, str(SCRIPTS / "gpu_diag.py"), "ptxas-matrix", str(cu), "--archs", "sm_89", "--max-regs", "64"], text=True, capture_output=True, check=False)
                self.assertEqual(ptx.returncode, 0, f"ptxas failed ({mode}):\n{ptx.stdout}\n{ptx.stderr}")
                fai = subprocess.run([sys.executable, str(SCRIPTS / "gpu_diag.py"), "faial", str(cu), "--mode", "all", "--strict-cost"], text=True, capture_output=True, check=False)
                self.assertEqual(fai.returncode, 0, f"faial failed ({mode}):\n{fai.stdout}\n{fai.stderr}")
        san = subprocess.run([sys.executable, str(SCRIPTS / "gpu_diag.py"), "sanitize", "--", str(exe), "sanitize"], text=True, capture_output=True, check=False, timeout=180)
        self.assertEqual(san.returncode, 0, f"4x compute-sanitizer failed:\n{san.stdout}\n{san.stderr}")


if __name__ == "__main__":
    unittest.main()

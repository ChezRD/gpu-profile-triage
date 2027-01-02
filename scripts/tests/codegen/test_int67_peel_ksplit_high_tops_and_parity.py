"""Live RTX 4060 Ti parity, cold-L2 perf, sm_120a SASS, faial, and 4x sanitizer tests for skel_int67_ksplit.cuh."""
from __future__ import annotations

import json
import math
import pathlib
import random
import re
import struct
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.gpu_diag_lib.codegen_encode_scalar import (  # noqa: E402
    render_encode_scalar_cu,
    ue8m7_to_f32,
)
from scripts.gpu_diag_lib.codegen_int67_ksplit import (  # noqa: E402
    cosine_sim_fp64,
    decode_peel_mode_fp64,
    dequant_i8_ue8m7_matrix,
    encode_w8_w4_ksplit_fp64,
    matmul_fp64,
    quant_i8_ue8m7_fp64,
    render_int67_ksplit_cu,
    rmsnorm_quant_perm_fp64,
    tail_p999_ratio_fp64,
)
from scripts.gpu_diag_lib.ptxas_tool import nvcc_arch_flags  # noqa: E402

TEMPLATE_CUH = REPO_ROOT / "templates" / "backends" / "cuda" / "skel_int67_ksplit.cuh"
GPU_DIAG = REPO_ROOT / "scripts" / "gpu_diag.py"

_HARNESS_CU = r"""
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <vector>
#include <cuda_runtime.h>

#include "i67_all_sm89.cuh"
#include "enc_peel_all.cuh"

#define CHECK_CUDA(expr) do { \
    cudaError_t _e = (expr); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s at line %d: %s\n", #expr, __LINE__, cudaGetErrorString(_e)); \
        return 2; \
    } \
} while (0)

static inline uint64_t splitmix64(uint64_t& s) {
    uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static void write_bin(const char* path, const void* data, size_t nbytes) {
    FILE* f = fopen(path, "wb");
    if (!f) { fprintf(stderr, "fopen failed: %s\n", path); exit(3); }
    if (nbytes > 0 && fwrite(data, 1, nbytes, f) != nbytes) { fprintf(stderr, "fwrite failed: %s\n", path); exit(3); }
    fclose(f);
}

static std::vector<uint8_t> read_bin(const char* path) {
    FILE* f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "fopen failed: %s\n", path); exit(3); }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    if (sz > 0 && fread(buf.data(), 1, static_cast<size_t>(sz), f) != static_cast<size_t>(sz)) {
        fprintf(stderr, "fread failed: %s\n", path); exit(3);
    }
    fclose(f);
    return buf;
}

template <int kMode>
static int launch_peel_case(
    const char* op,
    const uint32_t* d_hi, const uint32_t* d_lo2, const uint32_t* d_lo1, const uint16_t* d_wsc,
    const int8_t* d_x, const uint16_t* d_xsc,
    int8_t* d_out_q, uint16_t* d_out_sc,
    int m_dim, int n_dim, int k_dim
) {
    const dim3 grid((n_dim + 127) / 128, (m_dim + 127) / 128);
    if (strcmp(op, "gemv") == 0) {
        gpu_triage_cg::k_int67_peel_gemv_ue8m7<kMode, 1024><<<(n_dim + 127) / 128, 1024>>>(
            d_hi, d_lo2, d_lo1, d_wsc, d_x, d_xsc, d_out_q, d_out_sc, n_dim, k_dim);
    } else if (strcmp(op, "imma") == 0) {
        constexpr int kSmem = 56320;
        CHECK_CUDA(cudaFuncSetAttribute(
            gpu_triage_cg::k_int67_peel_imma_ue8m7<kMode, 256>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem));
        CHECK_CUDA(cudaFuncSetAttribute(
            gpu_triage_cg::k_int67_peel_imma_ue8m7<kMode, 256>,
            cudaFuncAttributePreferredSharedMemoryCarveout, 100));
        gpu_triage_cg::k_int67_peel_imma_ue8m7<kMode, 256><<<grid, 256, kSmem>>>(
            d_hi, d_lo2, d_lo1, d_wsc, d_x, d_xsc, d_out_q, d_out_sc, m_dim, n_dim, k_dim);
    } else {
        fprintf(stderr, "unknown peel op=%s\n", op);
        return 4;
    }
    return 0;
}

static int dispatch_peel_mode(
    int mode, const char* op,
    const uint32_t* d_hi, const uint32_t* d_lo2, const uint32_t* d_lo1, const uint16_t* d_wsc,
    const int8_t* d_x, const uint16_t* d_xsc,
    int8_t* d_out_q, uint16_t* d_out_sc,
    int m_dim, int n_dim, int k_dim
) {
    switch (mode) {
        case 6:  return launch_peel_case<6>(op, d_hi, d_lo2, d_lo1, d_wsc, d_x, d_xsc, d_out_q, d_out_sc, m_dim, n_dim, k_dim);
        case 4:  return launch_peel_case<4>(op, d_hi, d_lo2, d_lo1, d_wsc, d_x, d_xsc, d_out_q, d_out_sc, m_dim, n_dim, k_dim);
        case 40: return launch_peel_case<40>(op, d_hi, d_lo2, d_lo1, d_wsc, d_x, d_xsc, d_out_q, d_out_sc, m_dim, n_dim, k_dim);
        case 7:  return launch_peel_case<7>(op, d_hi, d_lo2, d_lo1, d_wsc, d_x, d_xsc, d_out_q, d_out_sc, m_dim, n_dim, k_dim);
        case 76: return launch_peel_case<76>(op, d_hi, d_lo2, d_lo1, d_wsc, d_x, d_xsc, d_out_q, d_out_sc, m_dim, n_dim, k_dim);
        case 74: return launch_peel_case<74>(op, d_hi, d_lo2, d_lo1, d_wsc, d_x, d_xsc, d_out_q, d_out_sc, m_dim, n_dim, k_dim);
        case 70: return launch_peel_case<70>(op, d_hi, d_lo2, d_lo1, d_wsc, d_x, d_xsc, d_out_q, d_out_sc, m_dim, n_dim, k_dim);
        default: fprintf(stderr, "bad mode=%d\n", mode); return 4;
    }
}

static int cmd_bench() {
    constexpr int M = 512, N = 4096, K = 4096;
    constexpr int NGRP = K / 128;
    constexpr int KB = 4;  // 4 rotating weight buffers flushing 32 MB L2
    const size_t hi_words = static_cast<size_t>(N) * (K / 8);
    const size_t lo2_words = static_cast<size_t>(N) * (K / 16);
    const size_t lo1_words = static_cast<size_t>(N) * (K / 32);
    const size_t sc_cnt = static_cast<size_t>(N) * NGRP;
    const size_t x_cnt = static_cast<size_t>(M) * K;
    const size_t xsc_cnt = static_cast<size_t>(M) * NGRP;

    uint64_t rng = 0x123456789abcdef0ULL;
    std::vector<uint32_t> h_hi(hi_words), h_lo2(lo2_words), h_lo1(lo1_words);
    std::vector<uint16_t> h_wsc(sc_cnt), h_xsc(xsc_cnt);
    std::vector<int8_t> h_x(x_cnt);
    for (size_t i = 0; i < hi_words; ++i) h_hi[i] = static_cast<uint32_t>(splitmix64(rng));
    for (size_t i = 0; i < lo2_words; ++i) h_lo2[i] = static_cast<uint32_t>(splitmix64(rng));
    for (size_t i = 0; i < lo1_words; ++i) h_lo1[i] = static_cast<uint32_t>(splitmix64(rng));
    for (size_t i = 0; i < sc_cnt; ++i) h_wsc[i] = 0x3C00u;
    for (size_t i = 0; i < xsc_cnt; ++i) h_xsc[i] = 0x3C00u;
    for (size_t i = 0; i < x_cnt; ++i) h_x[i] = static_cast<int8_t>((splitmix64(rng) & 127u) - 64);

    uint32_t *d_hi[KB], *d_lo2[KB], *d_lo1[KB];
    uint16_t *d_wsc[KB];
    for (int b = 0; b < KB; ++b) {
        CHECK_CUDA(cudaMalloc(&d_hi[b], hi_words * 4));
        CHECK_CUDA(cudaMalloc(&d_lo2[b], lo2_words * 4));
        CHECK_CUDA(cudaMalloc(&d_lo1[b], lo1_words * 4));
        CHECK_CUDA(cudaMalloc(&d_wsc[b], sc_cnt * 2));
        CHECK_CUDA(cudaMemcpy(d_hi[b], h_hi.data(), hi_words * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_lo2[b], h_lo2.data(), lo2_words * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_lo1[b], h_lo1.data(), lo1_words * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_wsc[b], h_wsc.data(), sc_cnt * 2, cudaMemcpyHostToDevice));
    }
    int8_t* d_x = nullptr; uint16_t* d_xsc = nullptr;
    int32_t* d_raw = nullptr; int8_t* d_oq = nullptr; uint16_t* d_osc = nullptr;
    CHECK_CUDA(cudaMalloc(&d_x, x_cnt));
    CHECK_CUDA(cudaMalloc(&d_xsc, xsc_cnt * 2));
    CHECK_CUDA(cudaMalloc(&d_raw, static_cast<size_t>(M) * N * 4));
    CHECK_CUDA(cudaMalloc(&d_oq, static_cast<size_t>(M) * N));
    CHECK_CUDA(cudaMalloc(&d_osc, static_cast<size_t>(M) * (N / 128) * 2));
    CHECK_CUDA(cudaMemcpy(d_x, h_x.data(), x_cnt, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_xsc, h_xsc.data(), xsc_cnt * 2, cudaMemcpyHostToDevice));

    constexpr int kSmemRaw6 = 32768;
    constexpr int kSmemRaw7 = 32768 + 1024;
    constexpr int kSmemFold = 56320;
    CHECK_CUDA(cudaFuncSetAttribute(gpu_triage_cg::k_int67_peel_imma_raw<6, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemRaw6));
    CHECK_CUDA(cudaFuncSetAttribute(gpu_triage_cg::k_int67_peel_imma_raw<6, 2>, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
    CHECK_CUDA(cudaFuncSetAttribute(gpu_triage_cg::k_int67_peel_imma_raw<7, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemRaw7));
    CHECK_CUDA(cudaFuncSetAttribute(gpu_triage_cg::k_int67_peel_imma_raw<7, 2>, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
    CHECK_CUDA(cudaFuncSetAttribute(gpu_triage_cg::k_int67_peel_imma_ue8m7<6, 256>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemFold));
    CHECK_CUDA(cudaFuncSetAttribute(gpu_triage_cg::k_int67_peel_imma_ue8m7<6, 256>, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
    CHECK_CUDA(cudaFuncSetAttribute(gpu_triage_cg::k_int67_peel_imma_ue8m7<7, 256>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemFold));
    CHECK_CUDA(cudaFuncSetAttribute(gpu_triage_cg::k_int67_peel_imma_ue8m7<7, 256>, cudaFuncAttributePreferredSharedMemoryCarveout, 100));

    cudaEvent_t ev0, ev1;
    CHECK_CUDA(cudaEventCreate(&ev0));
    CHECK_CUDA(cudaEventCreate(&ev1));
    dim3 g_imma(N / 128, M / 128);
    int g_gemv = N / 128;
    const double flops = 2.0 * static_cast<double>(M) * static_cast<double>(N) * static_cast<double>(K);
    const double b6 = static_cast<double>(hi_words * 4 + lo2_words * 4 + sc_cnt * 2 + K + NGRP * 2 + N + (N / 128) * 2);
    const double b7 = static_cast<double>(hi_words * 4 + lo2_words * 4 + lo1_words * 4 + sc_cnt * 2 + K + NGRP * 2 + N + (N / 128) * 2);

    auto time_fn = [&](auto fn, int warm, int iters) -> float {
        for (int i = 0; i < warm; ++i) fn(i % KB);
        CHECK_CUDA(cudaDeviceSynchronize());
        float best_ms = 1e30f;
        for (int r = 0; r < 5; ++r) {
            CHECK_CUDA(cudaEventRecord(ev0));
            for (int i = 0; i < iters; ++i) fn(i % KB);
            CHECK_CUDA(cudaEventRecord(ev1));
            CHECK_CUDA(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
            if (ms / iters < best_ms) best_ms = ms / iters;
        }
        return best_ms;
    };

    float ms_raw6 = time_fn([&](int b) { gpu_triage_cg::k_int67_peel_imma_raw<6, 2><<<g_imma, 256, kSmemRaw6>>>(d_hi[b], d_lo2[b], nullptr, d_x, d_raw, M, N, K); }, 4, 24);
    float ms_raw7 = time_fn([&](int b) { gpu_triage_cg::k_int67_peel_imma_raw<7, 2><<<g_imma, 256, kSmemRaw7>>>(d_hi[b], d_lo2[b], d_lo1[b], d_x, d_raw, M, N, K); }, 4, 24);
    float ms_g6 = time_fn([&](int b) { gpu_triage_cg::k_int67_peel_imma_ue8m7<6, 256><<<g_imma, 256, kSmemFold>>>(d_hi[b], d_lo2[b], nullptr, d_wsc[b], d_x, d_xsc, d_oq, d_osc, M, N, K); }, 4, 24);
    float ms_g7 = time_fn([&](int b) { gpu_triage_cg::k_int67_peel_imma_ue8m7<7, 256><<<g_imma, 256, kSmemFold>>>(d_hi[b], d_lo2[b], d_lo1[b], d_wsc[b], d_x, d_xsc, d_oq, d_osc, M, N, K); }, 4, 24);
    float ms_v6 = time_fn([&](int b) { gpu_triage_cg::k_int67_peel_gemv_ue8m7<6, 1024><<<g_gemv, 1024>>>(d_hi[b], d_lo2[b], nullptr, d_wsc[b], d_x, d_xsc, d_oq, d_osc, N, K); }, 8, 64);
    float ms_v7 = time_fn([&](int b) { gpu_triage_cg::k_int67_peel_gemv_ue8m7<7, 1024><<<g_gemv, 1024>>>(d_hi[b], d_lo2[b], d_lo1[b], d_wsc[b], d_x, d_xsc, d_oq, d_osc, N, K); }, 8, 64);

    printf("{\"raw6_us\":%.3f,\"raw6_tops\":%.3f,\"raw7_us\":%.3f,\"raw7_tops\":%.3f,"
           "\"g128_6_us\":%.3f,\"g128_6_tops\":%.3f,\"g128_7_us\":%.3f,\"g128_7_tops\":%.3f,"
           "\"gemv6_us\":%.3f,\"gemv6_gbs\":%.3f,\"gemv7_us\":%.3f,\"gemv7_gbs\":%.3f}\n",
           ms_raw6 * 1e3, (flops / (ms_raw6 * 1e-3)) / 1e12,
           ms_raw7 * 1e3, (flops / (ms_raw7 * 1e-3)) / 1e12,
           ms_g6 * 1e3, (flops / (ms_g6 * 1e-3)) / 1e12,
           ms_g7 * 1e3, (flops / (ms_g7 * 1e-3)) / 1e12,
           ms_v6 * 1e3, (b6 / (ms_v6 * 1e-3)) / 1e9,
           ms_v7 * 1e3, (b7 / (ms_v7 * 1e-3)) / 1e9);
    CHECK_CUDA(cudaGetLastError());
    for (int b = 0; b < KB; ++b) {
        cudaFree(d_hi[b]); cudaFree(d_lo2[b]); cudaFree(d_lo1[b]); cudaFree(d_wsc[b]);
    }
    cudaFree(d_x); cudaFree(d_xsc); cudaFree(d_raw); cudaFree(d_oq); cudaFree(d_osc);
    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    return 0;
}

static int cmd_encode_peel(int bits, int n_dim, int k_dim, const char* w_path, const char* hi_path, const char* lo2_path, const char* lo1_path, const char* sc_path) {
    auto hw = read_bin(w_path);
    const int n_grp = k_dim / 128;
    const size_t hi_b = static_cast<size_t>(n_dim) * n_grp * 64;
    const size_t lo2_b = static_cast<size_t>(n_dim) * n_grp * 32;
    const size_t lo1_b = static_cast<size_t>(n_dim) * n_grp * 16;
    const size_t sc_b = static_cast<size_t>(n_dim) * n_grp * 2;
    float* d_w = nullptr; uint32_t *d_hi = nullptr, *d_lo2 = nullptr, *d_lo1 = nullptr; uint16_t* d_sc = nullptr;
    CHECK_CUDA(cudaMalloc(&d_w, hw.size()));
    CHECK_CUDA(cudaMalloc(&d_hi, hi_b));
    CHECK_CUDA(cudaMalloc(&d_lo2, lo2_b));
    CHECK_CUDA(cudaMalloc(&d_sc, sc_b));
    CHECK_CUDA(cudaMemcpy(d_w, hw.data(), hw.size(), cudaMemcpyHostToDevice));
    const int grid = n_dim;
    if (bits == 6) {
        gpu_triage_cg::k_quant_encode_int6_g128_peel<128><<<grid, 128>>>(d_w, d_hi, d_lo2, d_sc, 0, n_dim, k_dim);
    } else {
        CHECK_CUDA(cudaMalloc(&d_lo1, lo1_b));
        gpu_triage_cg::k_quant_encode_int7_g128_peel<128><<<grid, 128>>>(d_w, d_hi, d_lo2, d_lo1, d_sc, 0, n_dim, k_dim);
    }
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaDeviceSynchronize());
    std::vector<uint8_t> o_hi(hi_b), o_lo2(lo2_b), o_sc(sc_b);
    CHECK_CUDA(cudaMemcpy(o_hi.data(), d_hi, hi_b, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(o_lo2.data(), d_lo2, lo2_b, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(o_sc.data(), d_sc, sc_b, cudaMemcpyDeviceToHost));
    write_bin(hi_path, o_hi.data(), hi_b);
    write_bin(lo2_path, o_lo2.data(), lo2_b);
    write_bin(sc_path, o_sc.data(), sc_b);
    if (bits == 7) {
        std::vector<uint8_t> o_lo1(lo1_b);
        CHECK_CUDA(cudaMemcpy(o_lo1.data(), d_lo1, lo1_b, cudaMemcpyDeviceToHost));
        write_bin(lo1_path, o_lo1.data(), lo1_b);
        cudaFree(d_lo1);
    }
    cudaFree(d_w); cudaFree(d_hi); cudaFree(d_lo2); cudaFree(d_sc);
    return 0;
}

static int cmd_encode_ksplit(int n_dim, int k_dim, int k_split, int has_perm, const char* w_path, const char* p_path, const char* w8_p, const char* w8s_p, const char* w4_p, const char* w4s_p) {
    auto hw = read_bin(w_path);
    int n_w8 = k_split / 128, n_w4 = (k_dim - k_split) / 128;
    size_t w8_b = static_cast<size_t>(n_dim) * n_w8 * 128;
    size_t w8s_b = static_cast<size_t>(n_dim) * n_w8 * 2;
    size_t w4_b = static_cast<size_t>(n_dim) * n_w4 * 64;
    size_t w4s_b = static_cast<size_t>(n_dim) * n_w4 * 2;
    float* d_w = nullptr; int32_t* d_p = nullptr;
    uint32_t *d_w8 = nullptr, *d_w4 = nullptr; uint16_t *d_w8s = nullptr, *d_w4s = nullptr;
    CHECK_CUDA(cudaMalloc(&d_w, hw.size()));
    CHECK_CUDA(cudaMemcpy(d_w, hw.data(), hw.size(), cudaMemcpyHostToDevice));
    if (has_perm) {
        auto hp = read_bin(p_path);
        CHECK_CUDA(cudaMalloc(&d_p, hp.size()));
        CHECK_CUDA(cudaMemcpy(d_p, hp.data(), hp.size(), cudaMemcpyHostToDevice));
    }
    CHECK_CUDA(cudaMalloc(&d_w8, w8_b));
    CHECK_CUDA(cudaMalloc(&d_w8s, w8s_b));
    CHECK_CUDA(cudaMalloc(&d_w4, w4_b));
    CHECK_CUDA(cudaMalloc(&d_w4s, w4s_b));
    gpu_triage_cg::k_quant_encode_w8_w4_ksplit<128><<<n_dim, 128>>>(
        d_w, d_p, d_w8, d_w8s, d_w4, d_w4s, k_split, 0, n_dim, k_dim);
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaDeviceSynchronize());
    std::vector<uint8_t> ow8(w8_b), ow8s(w8s_b), ow4(w4_b), ow4s(w4s_b);
    CHECK_CUDA(cudaMemcpy(ow8.data(), d_w8, w8_b, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(ow8s.data(), d_w8s, w8s_b, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(ow4.data(), d_w4, w4_b, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(ow4s.data(), d_w4s, w4s_b, cudaMemcpyDeviceToHost));
    write_bin(w8_p, ow8.data(), w8_b);
    write_bin(w8s_p, ow8s.data(), w8s_b);
    write_bin(w4_p, ow4.data(), w4_b);
    write_bin(w4s_p, ow4s.data(), w4s_b);
    cudaFree(d_w); if (d_p) cudaFree(d_p);
    cudaFree(d_w8); cudaFree(d_w8s); cudaFree(d_w4); cudaFree(d_w4s);
    return 0;
}

static int cmd_run_peel(int mode, const char* op, int m_dim, int n_dim, int k_dim, const char* hi_p, const char* lo2_p, const char* lo1_p, const char* wsc_p, const char* x_p, const char* xsc_p, const char* oq_p, const char* osc_p) {
    auto h_hi = read_bin(hi_p), h_lo2 = read_bin(lo2_p), h_wsc = read_bin(wsc_p), h_x = read_bin(x_p), h_xsc = read_bin(xsc_p);
    std::vector<uint8_t> h_lo1;
    if (strcmp(lo1_p, "-") != 0) h_lo1 = read_bin(lo1_p);
    size_t oq_b = static_cast<size_t>(m_dim) * n_dim;
    size_t osc_b = static_cast<size_t>(m_dim) * (n_dim / 128) * 2;
    uint32_t *d_hi = nullptr, *d_lo2 = nullptr, *d_lo1 = nullptr;
    uint16_t *d_wsc = nullptr, *d_xsc = nullptr, *d_osc = nullptr;
    int8_t *d_x = nullptr, *d_oq = nullptr;
    CHECK_CUDA(cudaMalloc(&d_hi, h_hi.size())); CHECK_CUDA(cudaMemcpy(d_hi, h_hi.data(), h_hi.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMalloc(&d_lo2, h_lo2.size())); CHECK_CUDA(cudaMemcpy(d_lo2, h_lo2.data(), h_lo2.size(), cudaMemcpyHostToDevice));
    if (!h_lo1.empty()) { CHECK_CUDA(cudaMalloc(&d_lo1, h_lo1.size())); CHECK_CUDA(cudaMemcpy(d_lo1, h_lo1.data(), h_lo1.size(), cudaMemcpyHostToDevice)); }
    CHECK_CUDA(cudaMalloc(&d_wsc, h_wsc.size())); CHECK_CUDA(cudaMemcpy(d_wsc, h_wsc.data(), h_wsc.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMalloc(&d_x, h_x.size())); CHECK_CUDA(cudaMemcpy(d_x, h_x.data(), h_x.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMalloc(&d_xsc, h_xsc.size())); CHECK_CUDA(cudaMemcpy(d_xsc, h_xsc.data(), h_xsc.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMalloc(&d_oq, oq_b)); CHECK_CUDA(cudaMalloc(&d_osc, osc_b));
    int rc = dispatch_peel_mode(mode, op, d_hi, d_lo2, d_lo1, d_wsc, d_x, d_xsc, d_oq, d_osc, m_dim, n_dim, k_dim);
    if (rc != 0) return rc;
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaDeviceSynchronize());
    std::vector<uint8_t> ooq(oq_b), oosc(osc_b);
    CHECK_CUDA(cudaMemcpy(ooq.data(), d_oq, oq_b, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(oosc.data(), d_osc, osc_b, cudaMemcpyDeviceToHost));
    write_bin(oq_p, ooq.data(), oq_b);
    write_bin(osc_p, oosc.data(), osc_b);
    cudaFree(d_hi); cudaFree(d_lo2); if (d_lo1) cudaFree(d_lo1);
    cudaFree(d_wsc); cudaFree(d_x); cudaFree(d_xsc); cudaFree(d_oq); cudaFree(d_osc);
    return 0;
}

static int cmd_run_ksplit(const char* op, int m_dim, int n_dim, int k_dim, int k_split, const char* w8_p, const char* w8s_p, const char* w4_p, const char* w4s_p, const char* x_p, const char* xsc_p, const char* oq_p, const char* osc_p) {
    auto h_w8 = read_bin(w8_p), h_w8s = read_bin(w8s_p), h_w4 = read_bin(w4_p), h_w4s = read_bin(w4s_p), h_x = read_bin(x_p), h_xsc = read_bin(xsc_p);
    size_t oq_b = static_cast<size_t>(m_dim) * n_dim;
    size_t osc_b = static_cast<size_t>(m_dim) * (n_dim / 128) * 2;
    uint32_t *d_w8 = nullptr, *d_w4 = nullptr;
    uint16_t *d_w8s = nullptr, *d_w4s = nullptr, *d_xsc = nullptr, *d_osc = nullptr;
    int8_t *d_x = nullptr, *d_oq = nullptr;
    CHECK_CUDA(cudaMalloc(&d_w8, h_w8.size())); CHECK_CUDA(cudaMemcpy(d_w8, h_w8.data(), h_w8.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMalloc(&d_w8s, h_w8s.size())); CHECK_CUDA(cudaMemcpy(d_w8s, h_w8s.data(), h_w8s.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMalloc(&d_w4, h_w4.size())); CHECK_CUDA(cudaMemcpy(d_w4, h_w4.data(), h_w4.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMalloc(&d_w4s, h_w4s.size())); CHECK_CUDA(cudaMemcpy(d_w4s, h_w4s.data(), h_w4s.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMalloc(&d_x, h_x.size())); CHECK_CUDA(cudaMemcpy(d_x, h_x.data(), h_x.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMalloc(&d_xsc, h_xsc.size())); CHECK_CUDA(cudaMemcpy(d_xsc, h_xsc.data(), h_xsc.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMalloc(&d_oq, oq_b)); CHECK_CUDA(cudaMalloc(&d_osc, osc_b));
    if (strcmp(op, "gemv") == 0) {
        gpu_triage_cg::k_w8_w4_ksplit_gemv_ue8m7<256><<<(n_dim + 127) / 128, 256>>>(
            d_w8, d_w8s, d_w4, d_w4s, d_x, d_xsc, d_oq, d_osc, n_dim, k_dim, k_split);
    } else {
        dim3 grid((n_dim + 63) / 64, (m_dim + 63) / 64);
        gpu_triage_cg::k_w8_w4_ksplit_imma_ue8m7<256><<<grid, 256>>>(
            d_w8, d_w8s, d_w4, d_w4s, d_x, d_xsc, d_oq, d_osc, m_dim, n_dim, k_dim, k_split);
    }
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaDeviceSynchronize());
    std::vector<uint8_t> ooq(oq_b), oosc(osc_b);
    CHECK_CUDA(cudaMemcpy(ooq.data(), d_oq, oq_b, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(oosc.data(), d_osc, osc_b, cudaMemcpyDeviceToHost));
    write_bin(oq_p, ooq.data(), oq_b);
    write_bin(osc_p, oosc.data(), osc_b);
    cudaFree(d_w8); cudaFree(d_w8s); cudaFree(d_w4); cudaFree(d_w4s);
    cudaFree(d_x); cudaFree(d_xsc); cudaFree(d_oq); cudaFree(d_osc);
    return 0;
}

static int cmd_run_norm_perm(int m_dim, int k_dim, int has_perm, float eps, const char* x_p, const char* g_p, const char* p_p, const char* oq_p, const char* osc_p) {
    auto h_x = read_bin(x_p), h_g = read_bin(g_p);
    size_t oq_b = static_cast<size_t>(m_dim) * k_dim;
    size_t osc_b = static_cast<size_t>(m_dim) * (k_dim / 128) * 2;
    float *d_x = nullptr, *d_g = nullptr; int32_t* d_p = nullptr; int8_t* d_oq = nullptr; uint16_t* d_osc = nullptr;
    CHECK_CUDA(cudaMalloc(&d_x, h_x.size())); CHECK_CUDA(cudaMemcpy(d_x, h_x.data(), h_x.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMalloc(&d_g, h_g.size())); CHECK_CUDA(cudaMemcpy(d_g, h_g.data(), h_g.size(), cudaMemcpyHostToDevice));
    if (has_perm) {
        auto h_p = read_bin(p_p);
        CHECK_CUDA(cudaMalloc(&d_p, h_p.size())); CHECK_CUDA(cudaMemcpy(d_p, h_p.data(), h_p.size(), cudaMemcpyHostToDevice));
    }
    CHECK_CUDA(cudaMalloc(&d_oq, oq_b)); CHECK_CUDA(cudaMalloc(&d_osc, osc_b));
    gpu_triage_cg::k_norm_quant_perm_k_sort<256><<<m_dim, 256>>>(d_x, d_g, d_p, d_oq, d_osc, m_dim, k_dim, eps);
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaDeviceSynchronize());
    std::vector<uint8_t> ooq(oq_b), oosc(osc_b);
    CHECK_CUDA(cudaMemcpy(ooq.data(), d_oq, oq_b, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(oosc.data(), d_osc, osc_b, cudaMemcpyDeviceToHost));
    write_bin(oq_p, ooq.data(), oq_b);
    write_bin(osc_p, oosc.data(), osc_b);
    cudaFree(d_x); cudaFree(d_g); if (d_p) cudaFree(d_p); cudaFree(d_oq); cudaFree(d_osc);
    return 0;
}

static int cmd_sanitize() {
    // Exercise every kernel family across full, partial, and n_grp < 8 tail shapes.
    constexpr int M_FULL = 128, N_FULL = 128, K_FULL = 1024;
    constexpr int M_TAIL = 65,  N_TAIL = 129, K_TAIL = 384;
    uint32_t *d_hi = nullptr, *d_lo2 = nullptr, *d_lo1 = nullptr, *d_w8 = nullptr, *d_w4 = nullptr;
    uint16_t *d_wsc = nullptr, *d_xsc = nullptr, *d_w8s = nullptr, *d_w4s = nullptr, *d_osc = nullptr;
    int8_t *d_x = nullptr, *d_oq = nullptr; int32_t *d_raw = nullptr, *d_perm = nullptr;
    float *d_xf = nullptr, *d_gf = nullptr;
    const int n_max = 256, m_max = 128, k_max = 1024, ngrp = k_max / 128;
    CHECK_CUDA(cudaMalloc(&d_hi, n_max * ngrp * 64)); CHECK_CUDA(cudaMemset(d_hi, 0x35, n_max * ngrp * 64));
    CHECK_CUDA(cudaMalloc(&d_lo2, n_max * ngrp * 32)); CHECK_CUDA(cudaMemset(d_lo2, 0x5A, n_max * ngrp * 32));
    CHECK_CUDA(cudaMalloc(&d_lo1, n_max * ngrp * 16)); CHECK_CUDA(cudaMemset(d_lo1, 0x99, n_max * ngrp * 16));
    CHECK_CUDA(cudaMalloc(&d_wsc, n_max * ngrp * 2)); CHECK_CUDA(cudaMemset(d_wsc, 0x3C, n_max * ngrp * 2));
    CHECK_CUDA(cudaMalloc(&d_xsc, m_max * ngrp * 2)); CHECK_CUDA(cudaMemset(d_xsc, 0x3C, m_max * ngrp * 2));
    CHECK_CUDA(cudaMalloc(&d_x, m_max * k_max)); CHECK_CUDA(cudaMemset(d_x, 0x11, m_max * k_max));
    CHECK_CUDA(cudaMalloc(&d_oq, m_max * n_max)); CHECK_CUDA(cudaMemset(d_oq, 0, m_max * n_max));
    CHECK_CUDA(cudaMalloc(&d_osc, m_max * (n_max / 128) * 2)); CHECK_CUDA(cudaMemset(d_osc, 0, m_max * (n_max / 128) * 2));
    CHECK_CUDA(cudaMalloc(&d_raw, m_max * n_max * 4)); CHECK_CUDA(cudaMemset(d_raw, 0, m_max * n_max * 4));
    CHECK_CUDA(cudaMalloc(&d_w8, n_max * ngrp * 128)); CHECK_CUDA(cudaMemset(d_w8, 0x12, n_max * ngrp * 128));
    CHECK_CUDA(cudaMalloc(&d_w8s, n_max * ngrp * 2)); CHECK_CUDA(cudaMemset(d_w8s, 0x3C, n_max * ngrp * 2));
    CHECK_CUDA(cudaMalloc(&d_w4, n_max * ngrp * 64)); CHECK_CUDA(cudaMemset(d_w4, 0x48, n_max * ngrp * 64));
    CHECK_CUDA(cudaMalloc(&d_w4s, n_max * ngrp * 2)); CHECK_CUDA(cudaMemset(d_w4s, 0x3C, n_max * ngrp * 2));
    std::vector<float> h_xf(M_TAIL * K_TAIL, 0.25f), h_gf(K_TAIL, 1.0f);
    std::vector<int32_t> h_perm(K_TAIL);
    for (int i = 0; i < K_TAIL; ++i) h_perm[i] = K_TAIL - 1 - i;
    CHECK_CUDA(cudaMalloc(&d_xf, h_xf.size() * 4)); CHECK_CUDA(cudaMemcpy(d_xf, h_xf.data(), h_xf.size() * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMalloc(&d_gf, h_gf.size() * 4)); CHECK_CUDA(cudaMemcpy(d_gf, h_gf.data(), h_gf.size() * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMalloc(&d_perm, h_perm.size() * 4)); CHECK_CUDA(cudaMemcpy(d_perm, h_perm.data(), h_perm.size() * 4, cudaMemcpyHostToDevice));

    CHECK_CUDA(cudaFuncSetAttribute(gpu_triage_cg::k_int67_peel_imma_raw<6, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, 32768));
    CHECK_CUDA(cudaFuncSetAttribute(gpu_triage_cg::k_int67_peel_imma_raw<7, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, 33792));
    CHECK_CUDA(cudaFuncSetAttribute(gpu_triage_cg::k_int67_peel_imma_ue8m7<6, 256>, cudaFuncAttributeMaxDynamicSharedMemorySize, 56320));
    CHECK_CUDA(cudaFuncSetAttribute(gpu_triage_cg::k_int67_peel_imma_ue8m7<7, 256>, cudaFuncAttributeMaxDynamicSharedMemorySize, 56320));
    CHECK_CUDA(cudaFuncSetAttribute(gpu_triage_cg::k_int67_peel_imma_ue8m7<76, 256>, cudaFuncAttributeMaxDynamicSharedMemorySize, 56320));

    // Full 128x128x1024
    gpu_triage_cg::k_int67_peel_imma_raw<6, 2><<<dim3(1, 1), 256, 32768>>>(d_hi, d_lo2, nullptr, d_x, d_raw, M_FULL, N_FULL, K_FULL);
    gpu_triage_cg::k_int67_peel_imma_raw<7, 2><<<dim3(1, 1), 256, 33792>>>(d_hi, d_lo2, d_lo1, d_x, d_raw, M_FULL, N_FULL, K_FULL);
    gpu_triage_cg::k_int67_peel_imma_ue8m7<6, 256><<<dim3(1, 1), 256, 56320>>>(d_hi, d_lo2, nullptr, d_wsc, d_x, d_xsc, d_oq, d_osc, M_FULL, N_FULL, K_FULL);
    gpu_triage_cg::k_int67_peel_imma_ue8m7<7, 256><<<dim3(1, 1), 256, 56320>>>(d_hi, d_lo2, d_lo1, d_wsc, d_x, d_xsc, d_oq, d_osc, M_FULL, N_FULL, K_FULL);
    gpu_triage_cg::k_int67_peel_imma_ue8m7<76, 256><<<dim3(1, 1), 256, 56320>>>(d_hi, d_lo2, nullptr, d_wsc, d_x, d_xsc, d_oq, d_osc, M_FULL, N_FULL, K_FULL);
    gpu_triage_cg::k_int67_peel_gemv_ue8m7<6, 1024><<<1, 1024>>>(d_hi, d_lo2, nullptr, d_wsc, d_x, d_xsc, d_oq, d_osc, N_FULL, K_FULL);
    gpu_triage_cg::k_int67_peel_gemv_ue8m7<7, 1024><<<1, 1024>>>(d_hi, d_lo2, d_lo1, d_wsc, d_x, d_xsc, d_oq, d_osc, N_FULL, K_FULL);
    // Tail M=65, N=129, K=384 (n_grp=3 < 8 exercises coalesced scale tail)
    gpu_triage_cg::k_int67_peel_imma_ue8m7<6, 256><<<dim3(2, 1), 256, 56320>>>(d_hi, d_lo2, nullptr, d_wsc, d_x, d_xsc, d_oq, d_osc, M_TAIL, N_TAIL, K_TAIL);
    gpu_triage_cg::k_int67_peel_gemv_ue8m7<6, 1024><<<2, 1024>>>(d_hi, d_lo2, nullptr, d_wsc, d_x, d_xsc, d_oq, d_osc, N_TAIL, K_TAIL);
    // ksplit + norm_perm
    gpu_triage_cg::k_w8_w4_ksplit_gemv_ue8m7<256><<<2, 256>>>(d_w8, d_w8s, d_w4, d_w4s, d_x, d_xsc, d_oq, d_osc, N_TAIL, K_TAIL, 128);
    gpu_triage_cg::k_w8_w4_ksplit_imma_ue8m7<256><<<dim3(3, 2), 256>>>(d_w8, d_w8s, d_w4, d_w4s, d_x, d_xsc, d_oq, d_osc, M_TAIL, N_TAIL, K_TAIL, 128);
    gpu_triage_cg::k_norm_quant_perm_k_sort<256><<<M_TAIL, 256>>>(d_xf, d_gf, d_perm, d_oq, d_osc, M_TAIL, K_TAIL, 1e-6f);

    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaDeviceSynchronize());
    cudaFree(d_hi); cudaFree(d_lo2); cudaFree(d_lo1); cudaFree(d_wsc); cudaFree(d_xsc);
    cudaFree(d_x); cudaFree(d_oq); cudaFree(d_osc); cudaFree(d_raw);
    cudaFree(d_w8); cudaFree(d_w8s); cudaFree(d_w4); cudaFree(d_w4s);
    cudaFree(d_xf); cudaFree(d_gf); cudaFree(d_perm);
    return 0;
}

int main(int argc, char** argv) {
    if (argc < 2) return 1;
    if (strcmp(argv[1], "bench") == 0) return cmd_bench();
    if (strcmp(argv[1], "sanitize") == 0) return cmd_sanitize();
    if (strcmp(argv[1], "enc_peel") == 0)
        return cmd_encode_peel(atoi(argv[2]), atoi(argv[3]), atoi(argv[4]), argv[5], argv[6], argv[7], argv[8], argv[9]);
    if (strcmp(argv[1], "enc_ksplit") == 0)
        return cmd_encode_ksplit(atoi(argv[2]), atoi(argv[3]), atoi(argv[4]), atoi(argv[5]), argv[6], argv[7], argv[8], argv[9], argv[10], argv[11]);
    if (strcmp(argv[1], "run_peel") == 0)
        return cmd_run_peel(atoi(argv[2]), argv[3], atoi(argv[4]), atoi(argv[5]), atoi(argv[6]), argv[7], argv[8], argv[9], argv[10], argv[11], argv[12], argv[13], argv[14]);
    if (strcmp(argv[1], "run_ksplit") == 0)
        return cmd_run_ksplit(argv[2], atoi(argv[3]), atoi(argv[4]), atoi(argv[5]), atoi(argv[6]), argv[7], argv[8], argv[9], argv[10], argv[11], argv[12], argv[13], argv[14]);
    if (strcmp(argv[1], "run_norm_perm") == 0)
        return cmd_run_norm_perm(atoi(argv[2]), atoi(argv[3]), atoi(argv[4]), strtof(argv[5], nullptr), argv[6], argv[7], argv[8], argv[9], argv[10]);
    return 1;
}
"""


def _pack_f32_rows(rows: list[list[float]]) -> bytes:
    flat = [v for r in rows for v in r]
    return struct.pack(f"<{len(flat)}f", *flat)


def _pack_i8_rows(rows: list[list[int]]) -> bytes:
    flat = [v for r in rows for v in r]
    return struct.pack(f"<{len(flat)}b", *flat)


def _pack_u16(vals: list[int]) -> bytes:
    return struct.pack(f"<{len(vals)}H", *vals)


def _pack_i32(vals: list[int]) -> bytes:
    return struct.pack(f"<{len(vals)}i", *vals)


def _unpack_u16(data: bytes) -> list[int]:
    return list(struct.unpack(f"<{len(data) // 2}H", data))


def _flat(mat: list[list[float]]) -> list[float]:
    return [v for r in mat for v in r]


def _mean_bias(ref: list[float], est: list[float]) -> float:
    return sum(e - r for r, e in zip(ref, est, strict=True)) / max(len(ref), 1)


def _run_cmd(args: list[str], *, check: bool = True, timeout: int = 240) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        args, cwd=str(REPO_ROOT), text=True, capture_output=True, check=check, timeout=timeout
    )


class TestInt67PeelKsplitHighTopsAndParity(unittest.TestCase):
    _tmpdir: tempfile.TemporaryDirectory[str]
    _work: pathlib.Path
    _bin: pathlib.Path

    @classmethod
    def setUpClass(cls) -> None:
        cls._tmpdir = tempfile.TemporaryDirectory(prefix="i67_r92b_")
        cls._work = pathlib.Path(cls._tmpdir.name)
        cls._bin = cls._work / "harness"

        (cls._work / "i67_all_sm89.cuh").write_text(
            render_int67_ksplit_cu(section="all_sm89", block_threads=256), encoding="utf-8"
        )
        (cls._work / "enc_peel_all.cuh").write_text(
            render_encode_scalar_cu(mode="all", block_threads=128), encoding="utf-8"
        )
        (cls._work / "harness.cu").write_text(_HARNESS_CU, encoding="utf-8")

        cmd = [
            "nvcc", "-O3", *nvcc_arch_flags("sm_89"),
            "-I", str(cls._work),
            str(cls._work / "harness.cu"),
            "-o", str(cls._bin),
        ]
        res = _run_cmd(cmd, check=False, timeout=240)
        if res.returncode != 0:
            raise RuntimeError(f"nvcc build failed:\n{res.stdout}\n{res.stderr}")

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmpdir.cleanup()

    def _exec(self, *args: str, timeout: int = 120) -> subprocess.CompletedProcess[str]:
        res = _run_cmd([str(self._bin), *args], check=False, timeout=timeout)
        self.assertEqual(res.returncode, 0, f"harness {args[0]} failed:\n{res.stdout}\n{res.stderr}")
        return res

    def _run_peel(
        self, mode: int, op: str, m_dim: int, n_dim: int, k_dim: int,
        hi_p: pathlib.Path, lo2_p: pathlib.Path, lo1_p: pathlib.Path | None,
        wsc_p: pathlib.Path, x_q: list[list[int]], x_sc: list[int],
    ) -> list[list[float]]:
        xp = self._work / "x_q.bin"
        xsp = self._work / "x_sc.bin"
        oqp = self._work / "o_q.bin"
        osp = self._work / "o_sc.bin"
        xp.write_bytes(_pack_i8_rows(x_q))
        xsp.write_bytes(_pack_u16(x_sc))
        self._exec(
            "run_peel", str(mode), op, str(m_dim), str(n_dim), str(k_dim),
            str(hi_p), str(lo2_p), str(lo1_p) if lo1_p is not None else "-",
            str(wsc_p), str(xp), str(xsp), str(oqp), str(osp),
        )
        return dequant_i8_ue8m7_matrix(oqp.read_bytes(), _unpack_u16(osp.read_bytes()), m_dim, n_dim)

    def _run_ksplit(
        self, op: str, m_dim: int, n_dim: int, k_dim: int, k_split: int,
        w8_p: pathlib.Path, w8s_p: pathlib.Path, w4_p: pathlib.Path, w4s_p: pathlib.Path,
        x_q: list[list[int]], x_sc: list[int],
    ) -> list[list[float]]:
        xp = self._work / "ks_xq.bin"
        xsp = self._work / "ks_xsc.bin"
        oqp = self._work / "ks_oq.bin"
        osp = self._work / "ks_osc.bin"
        xp.write_bytes(_pack_i8_rows(x_q))
        xsp.write_bytes(_pack_u16(x_sc))
        self._exec(
            "run_ksplit", op, str(m_dim), str(n_dim), str(k_dim), str(k_split),
            str(w8_p), str(w8s_p), str(w4_p), str(w4s_p), str(xp), str(xsp), str(oqp), str(osp),
        )
        return dequant_i8_ue8m7_matrix(oqp.read_bytes(), _unpack_u16(osp.read_bytes()), m_dim, n_dim)

    def test_static_hygiene_and_cross_rung_ptxas_sm89_sm120a(self) -> None:
        src = TEMPLATE_CUH.read_text(encoding="utf-8")
        code_lines = "\n".join(ln for ln in src.splitlines() if not ln.lstrip().startswith("//"))
        self.assertIsNone(re.search(r"^\s*#\s*(?:if|ifdef|elif)\b.*__CUDA_ARCH__", code_lines, re.MULTILINE))
        self.assertIsNone(re.search(r"__shared__[^;]*__restrict__", code_lines))

        hyg = _run_cmd([sys.executable, str(GPU_DIAG), "hygiene", str(TEMPLATE_CUH), "--strict"], check=False)
        self.assertEqual(hyg.returncode, 0, f"hygiene failed:\n{hyg.stdout}\n{hyg.stderr}")

        sm89_cu = self._work / "vf_sm89.cu"
        sm89_cu.write_text(render_int67_ksplit_cu(section="all_sm89", block_threads=256), encoding="utf-8")
        p89 = _run_cmd([sys.executable, str(GPU_DIAG), "ptxas-matrix", str(sm89_cu), "--archs", "sm_89", "--full"], check=False)
        self.assertEqual(p89.returncode, 0, f"ptxas sm_89 failed:\n{p89.stdout}\n{p89.stderr}")
        rows = re.findall(r"sm_89\s+\|\s+reg=\s*(\d+)\s+stk=\s*(\d+)B\s+spl=(\d+)/(\d+)\s+stl/ldl=(\d+)/(\d+).*?\|\s+(\S+)", p89.stdout)
        self.assertGreaterEqual(len(rows), 19, f"Expected 19 sm_89 kernels:\n{p89.stdout}")
        for reg_s, stk_s, spl0, spl1, stl, ldl, name in rows:
            reg = int(reg_s)
            self.assertEqual(int(stk_s), 0, f"stack > 0 on {name}")
            self.assertEqual((int(spl0), int(spl1), int(stl), int(ldl)), (0, 0, 0, 0), f"spills on {name}")
            if "gemv" in name or "norm_quant" in name:
                self.assertLessEqual(reg, 64, f"decode/norm reg cap exceeded on {name}: {reg}")
            elif "imma_raw" in name:
                self.assertLessEqual(reg, 128, f"raw imma reg cap exceeded on {name}: {reg}")
            elif any(tok in name for tok in ("<6, 256>", "<7, 256>", "<76, 256>", "ksplit_imma")):
                self.assertLessEqual(reg, 240, f"g128 folded reg cap exceeded on {name}: {reg}")

        sm120_cu = self._work / "vf_sm120.cu"
        sm120_cu.write_text(render_int67_ksplit_cu(section="sm120"), encoding="utf-8")
        p120 = _run_cmd([sys.executable, str(GPU_DIAG), "ptxas-matrix", str(sm120_cu), "--archs", "sm_120a", "--full"], check=False)
        self.assertEqual(p120.returncode, 0, f"ptxas sm_120a failed:\n{p120.stdout}\n{p120.stderr}")
        self.assertRegex(p120.stdout, r"spl=0/0\s+stl/ldl=0/0")
        cubin = self._work / "vf_sm120.cubin"
        nv = _run_cmd(["nvcc", "-O3", "-cubin", *nvcc_arch_flags("sm_120a"), str(sm120_cu), "-o", str(cubin)], check=False)
        self.assertEqual(nv.returncode, 0, f"sm_120a cubin failed:\n{nv.stdout}\n{nv.stderr}")
        sass = _run_cmd(["cuobjdump", "-sass", str(cubin)], check=False)
        self.assertEqual(sass.returncode, 0, f"cuobjdump failed:\n{sass.stderr}")
        self.assertGreater(len(re.findall(r"\bOMMA\.", sass.stdout)), 0, "Expected OMMA SASS on sm_120a")
        self.assertGreater(len(re.findall(r"\bIMMA\.", sass.stdout)), 0, "Expected IMMA SASS on sm_120a")
        self.assertEqual(len(re.findall(r"\bSTL\b|\bLDL\b", sass.stdout)), 0, "Unexpected STL/LDL on sm_120a")

    def test_faial_formal_drf_sync_bc_ua(self) -> None:
        cases = [
            ("vf_raw6.cu", render_int67_ksplit_cu(section="imma_peel_raw", mode=6, stages=2),
             ["-b", "256", "-p", "m_dim=128", "-p", "n_dim=128", "-p", "k_dim=1024"]),
            ("vf_imma6.cu", render_int67_ksplit_cu(section="imma_peel", mode=6, block_threads=256),
             ["-b", "256", "-p", "m_dim=128", "-p", "n_dim=128", "-p", "k_dim=1024"]),
            ("vf_imma7.cu", render_int67_ksplit_cu(section="imma_peel", mode=7, block_threads=256),
             ["-b", "256", "-p", "m_dim=128", "-p", "n_dim=128", "-p", "k_dim=1024"]),
            ("vf_norm.cu", render_int67_ksplit_cu(section="norm_perm", block_threads=256),
             ["-b", "256", "-p", "m_dim=128", "-p", "k_dim=1024"]),
        ]
        for fname, content, extra in cases:
            cu = self._work / fname
            cu.write_text(content, encoding="utf-8")
            res = _run_cmd([sys.executable, str(GPU_DIAG), "faial", str(cu), "--mode", "all", *extra, "--strict-cost"], check=False)
            self.assertEqual(res.returncode, 0, f"faial failed on {fname}:\n{res.stdout}\n{res.stderr}")
            self.assertIn("DRF: PASS", res.stdout, fname)
            self.assertIn("SYNC: PASS", res.stdout, fname)
            self.assertIn("COST[bc]: PASS", res.stdout, fname)
            self.assertIn("COST[ua]: PASS", res.stdout, fname)

    def test_live_cold_l2_4096_perf_floors(self) -> None:
        res = self._exec("bench", timeout=120)
        metrics = json.loads(res.stdout.strip().splitlines()[-1])
        self.assertGreaterEqual(metrics["raw6_tops"], 115.0, metrics)
        self.assertGreaterEqual(metrics["g128_6_tops"], 85.0, metrics)
        self.assertGreaterEqual(metrics["raw7_tops"], 100.0, metrics)
        self.assertGreaterEqual(metrics["g128_7_tops"], 75.0, metrics)
        self.assertGreaterEqual(metrics["gemv6_gbs"], 240.0, metrics)
        self.assertLessEqual(metrics["gemv6_us"], 58.0, metrics)
        self.assertGreaterEqual(metrics["gemv7_gbs"], 240.0, metrics)
        self.assertLessEqual(metrics["gemv7_us"], 58.0, metrics)

    def test_live_peel_and_ksplit_fp64_parity_and_encoder_compat(self) -> None:
        rng = random.Random(20261231)
        m_dim, n_dim, k_dim = 130, 130, 1024
        # Pad output rows to 128-element groups for exact scale-group indexing in test fixture.
        n_pad = 256
        w_f = [[rng.gauss(0.0, 0.8) for _ in range(k_dim)] for _ in range(n_pad)]
        x_f = [[rng.gauss(0.0, 0.8) for _ in range(k_dim)] for _ in range(m_dim)]
        x_q, x_sc, x_dec = quant_i8_ue8m7_fp64(x_f)

        wp = self._work / "w_f32.bin"
        wp.write_bytes(_pack_f32_rows(w_f))

        # Encode int6 & int7 using actual R8.3b encoder kernels.
        hi6, lo2_6, sc6 = self._work / "hi6.bin", self._work / "lo2_6.bin", self._work / "sc6.bin"
        self._exec("enc_peel", "6", str(n_pad), str(k_dim), str(wp), str(hi6), str(lo2_6), "-", str(sc6))
        hi7, lo2_7, lo1_7, sc7 = self._work / "hi7.bin", self._work / "lo2_7.bin", self._work / "lo1_7.bin", self._work / "sc7.bin"
        self._exec("enc_peel", "7", str(n_pad), str(k_dim), str(wp), str(hi7), str(lo2_7), str(lo1_7), str(sc7))

        for mode, hi_p, lo2_p, lo1_p, sc_p in (
            (6, hi6, lo2_6, None, sc6),
            (4, hi6, lo2_6, None, sc6),
            (7, hi7, lo2_7, lo1_7, sc7),
            (76, hi7, lo2_7, lo1_7, sc7),
            (74, hi7, lo2_7, lo1_7, sc7),
        ):
            w_dec = decode_peel_mode_fp64(
                hi_p.read_bytes(), lo2_p.read_bytes(),
                lo1_p.read_bytes() if lo1_p is not None else b"",
                _unpack_u16(sc_p.read_bytes()), n_pad, k_dim, mode,
            )
            ref_imma = _flat(matmul_fp64(x_dec, w_dec))
            est_imma = _flat(self._run_peel(mode, "imma", m_dim, n_pad, k_dim, hi_p, lo2_p, lo1_p, sc_p, x_q, x_sc))
            self.assertGreaterEqual(cosine_sim_fp64(ref_imma, est_imma), 0.9999, f"imma mode={mode}")
            self.assertLess(tail_p999_ratio_fp64(ref_imma, est_imma), 0.02, f"imma mode={mode}")

            ref_gemv = _flat(matmul_fp64(x_dec[:1], w_dec))
            est_gemv = _flat(self._run_peel(mode, "gemv", 1, n_pad, k_dim, hi_p, lo2_p, lo1_p, sc_p, x_q[:1], x_sc[: k_dim // 128]))
            self.assertGreaterEqual(cosine_sim_fp64(ref_gemv, est_gemv), 0.9999, f"gemv mode={mode}")
            self.assertLess(tail_p999_ratio_fp64(ref_gemv, est_gemv), 0.02, f"gemv mode={mode}")

        # Exercise n_grp = 3 < 8 tail path in coalesced scale prefetch.
        kt = 384
        w_t = [[rng.gauss(0.0, 0.7) for _ in range(kt)] for _ in range(n_pad)]
        x_t = [[rng.gauss(0.0, 0.7) for _ in range(kt)] for _ in range(m_dim)]
        xt_q, xt_sc, xt_dec = quant_i8_ue8m7_fp64(x_t)
        wtp = self._work / "wt.bin"
        wtp.write_bytes(_pack_f32_rows(w_t))
        hit, lo2t, sct = self._work / "hit.bin", self._work / "lo2t.bin", self._work / "sct.bin"
        self._exec("enc_peel", "6", str(n_pad), str(kt), str(wtp), str(hit), str(lo2t), "-", str(sct))
        wt_dec = decode_peel_mode_fp64(hit.read_bytes(), lo2t.read_bytes(), b"", _unpack_u16(sct.read_bytes()), n_pad, kt, 6)
        ref_t = _flat(matmul_fp64(xt_dec, wt_dec))
        est_t = _flat(self._run_peel(6, "imma", m_dim, n_pad, kt, hit, lo2t, None, sct, xt_q, xt_sc))
        self.assertGreaterEqual(cosine_sim_fp64(ref_t, est_t), 0.9999, "imma tail K=384")
        self.assertLess(tail_p999_ratio_fp64(ref_t, est_t), 0.02, "imma tail K=384")

        # w8_w4_ksplit_{6p125,7p125,7p625}b using R8.3b encoder + fused perm_k_sort end-to-end.
        perm = list(range(k_dim))
        rng.shuffle(perm)
        pp = self._work / "perm.bin"
        pp.write_bytes(_pack_i32(perm))
        gamma = [0.5 + rng.random() for _ in range(k_dim)]
        gp = self._work / "gamma.bin"
        gp.write_bytes(_pack_f32_rows([gamma]))
        xfp = self._work / "xf.bin"
        xfp.write_bytes(_pack_f32_rows(x_f))
        nq_p, ns_p = self._work / "nq.bin", self._work / "ns.bin"
        self._exec("run_norm_perm", str(m_dim), str(k_dim), "1", "1e-6", str(xfp), str(gp), str(pp), str(nq_p), str(ns_p))
        xq_perm_bytes = nq_p.read_bytes()
        xsc_perm = _unpack_u16(ns_p.read_bytes())
        xq_perm = [list(struct.unpack_from(f"<{k_dim}b", xq_perm_bytes, r * k_dim)) for r in range(m_dim)]
        _, ref_xsc_perm, _ = rmsnorm_quant_perm_fp64(x_f, gamma, perm, 1e-6)
        max_sc_ulp = max(abs(a - b) for a, b in zip(xsc_perm, ref_xsc_perm, strict=True))
        self.assertLessEqual(max_sc_ulp, 1, f"norm_quant_perm_k_sort scale ULP diff={max_sc_ulp}")
        ref_norm_fp64 = [
            [x_f[r][p] * gamma[p] / math.sqrt(sum(v * v for v in x_f[r]) / k_dim + 1e-6) for p in perm]
            for r in range(m_dim)
        ]
        gpu_xdec_perm = dequant_i8_ue8m7_matrix(xq_perm_bytes, xsc_perm, m_dim, k_dim)
        self.assertGreaterEqual(cosine_sim_fp64(_flat(ref_norm_fp64), _flat(gpu_xdec_perm)), 0.9999, "norm_quant_perm_k_sort cos")
        self.assertLess(tail_p999_ratio_fp64(_flat(ref_norm_fp64), _flat(gpu_xdec_perm)), 0.02, "norm_quant_perm_k_sort tail")

        for k_split in (512, 768, 896):  # 6.125, 7.125, 7.625 bpw
            w8p, w8sp = self._work / f"w8_{k_split}.bin", self._work / f"w8s_{k_split}.bin"
            w4p, w4sp = self._work / f"w4_{k_split}.bin", self._work / f"w4s_{k_split}.bin"
            self._exec(
                "enc_ksplit", str(n_pad), str(k_dim), str(k_split), "1",
                str(wp), str(pp), str(w8p), str(w8sp), str(w4p), str(w4sp),
            )
            _, _, _, _, w_ks_dec = encode_w8_w4_ksplit_fp64(w_f, k_split, perm_idx=perm)
            # Use exact GPU-emitted xq_perm/xsc_perm dequantized in FP64 to isolate ksplit kernel parity.
            ref_ks_imma = _flat(matmul_fp64(gpu_xdec_perm, w_ks_dec))
            est_ks_imma = _flat(self._run_ksplit("imma", m_dim, n_pad, k_dim, k_split, w8p, w8sp, w4p, w4sp, xq_perm, xsc_perm))
            self.assertGreaterEqual(cosine_sim_fp64(ref_ks_imma, est_ks_imma), 0.9999, f"ksplit imma k_split={k_split}")
            self.assertLess(tail_p999_ratio_fp64(ref_ks_imma, est_ks_imma), 0.02, f"ksplit imma k_split={k_split}")

            ref_ks_gemv = _flat(matmul_fp64(gpu_xdec_perm[:1], w_ks_dec))
            est_ks_gemv = _flat(self._run_ksplit("gemv", 1, n_pad, k_dim, k_split, w8p, w8sp, w4p, w4sp, xq_perm[:1], xsc_perm[: k_dim // 128]))
            self.assertGreaterEqual(cosine_sim_fp64(ref_ks_gemv, est_ks_gemv), 0.9999, f"ksplit gemv k_split={k_split}")
            self.assertLess(tail_p999_ratio_fp64(ref_ks_gemv, est_ks_gemv), 0.02, f"ksplit gemv k_split={k_split}")

            # Verify perm_idx end-to-end invariance against unpermuted input ordering.
            ref_unperm = _flat(matmul_fp64(
                [[gpu_xdec_perm[r][perm.index(c)] for c in range(k_dim)] for r in range(1)],
                [[w_ks_dec[r][perm.index(c)] for c in range(k_dim)] for r in range(n_pad)],
            ))
            self.assertGreaterEqual(cosine_sim_fp64(ref_unperm, est_ks_gemv), 0.9999, f"perm invariance k_split={k_split}")

        del n_dim

    def test_live_unbiased_zero_repack_peel_dc_bias(self) -> None:
        rng = random.Random(4242)
        m_dim, n_dim, k_dim = 128, 128, 512
        w_f = [[rng.uniform(-1.0, 1.0) for _ in range(k_dim)] for _ in range(n_dim)]
        # Positive-mean activations amplify DC shift of biased truncation vs unbiased midpoint-bias.
        x_f = [[1.0 + rng.gauss(0.0, 0.25) for _ in range(k_dim)] for _ in range(m_dim)]
        x_q, x_sc, x_dec = quant_i8_ue8m7_fp64(x_f)

        wp = self._work / "bias_w.bin"
        wp.write_bytes(_pack_f32_rows(w_f))
        hi6, lo2_6, sc6 = self._work / "b_hi6.bin", self._work / "b_lo2_6.bin", self._work / "b_sc6.bin"
        hi7, lo2_7, lo1_7, sc7 = self._work / "b_hi7.bin", self._work / "b_lo2_7.bin", self._work / "b_lo1_7.bin", self._work / "b_sc7.bin"
        self._exec("enc_peel", "6", str(n_dim), str(k_dim), str(wp), str(hi6), str(lo2_6), "-", str(sc6))
        self._exec("enc_peel", "7", str(n_dim), str(k_dim), str(wp), str(hi7), str(lo2_7), str(lo1_7), str(sc7))

        w6_full = decode_peel_mode_fp64(hi6.read_bytes(), lo2_6.read_bytes(), b"", _unpack_u16(sc6.read_bytes()), n_dim, k_dim, 6)
        w7_full = decode_peel_mode_fp64(hi7.read_bytes(), lo2_7.read_bytes(), lo1_7.read_bytes(), _unpack_u16(sc7.read_bytes()), n_dim, k_dim, 7)

        for op, rows in (("imma", m_dim), ("gemv", 1)):
            xq_s = x_q[:rows]
            xsc_s = x_sc[: rows * (k_dim // 128)]
            ref6 = _flat(matmul_fp64(x_dec[:rows], w6_full))
            ref7 = _flat(matmul_fp64(x_dec[:rows], w7_full))
            est4 = _flat(self._run_peel(4, op, rows, n_dim, k_dim, hi6, lo2_6, None, sc6, xq_s, xsc_s))
            est40 = _flat(self._run_peel(40, op, rows, n_dim, k_dim, hi6, lo2_6, None, sc6, xq_s, xsc_s))
            est74 = _flat(self._run_peel(74, op, rows, n_dim, k_dim, hi7, lo2_7, lo1_7, sc7, xq_s, xsc_s))
            est70 = _flat(self._run_peel(70, op, rows, n_dim, k_dim, hi7, lo2_7, lo1_7, sc7, xq_s, xsc_s))
            est76 = _flat(self._run_peel(76, op, rows, n_dim, k_dim, hi7, lo2_7, lo1_7, sc7, xq_s, xsc_s))

            b4, b40 = abs(_mean_bias(ref6, est4)), abs(_mean_bias(ref6, est40))
            b74, b70 = abs(_mean_bias(ref7, est74)), abs(_mean_bias(ref7, est70))
            b76 = abs(_mean_bias(ref7, est76))
            self.assertLessEqual(b4 * 2.0, b40, f"{op} int6->hi4 bias unbiased={b4} biased={b40}")
            self.assertLessEqual(b74 * 2.0, b70, f"{op} int7->hi4 bias unbiased={b74} biased={b70}")
            self.assertLess(b76, b70 * 0.25, f"{op} int7->int6 bias={b76} vs biased70={b70}")
            self.assertGreater(ue8m7_to_f32(0x3C00), 0.0)
            self.assertTrue(math.isfinite(b4) and math.isfinite(b74) and math.isfinite(b76))

    def test_four_compute_sanitizer_tools(self) -> None:
        res = _run_cmd(
            [sys.executable, str(GPU_DIAG), "sanitize", "--", str(self._bin), "sanitize"],
            check=False, timeout=240,
        )
        self.assertEqual(res.returncode, 0, f"4x compute-sanitizer failed:\n{res.stdout}\n{res.stderr}")


if __name__ == "__main__":
    unittest.main()

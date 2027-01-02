"""Live RTX 4060 Ti 2-stream streaming requant + Rust 2024 & Python cg_linear_exec E2E suite."""
from __future__ import annotations

import ctypes
import importlib.util
import json
import math
import re
import shutil
import struct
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

from gpu_diag_lib.codegen_basis_xform import render_basis_xform_cu  # noqa: E402
from gpu_diag_lib.codegen_bundle_build import build_bundle  # noqa: E402
from gpu_diag_lib.codegen_bundle_gate import verify_bundle  # noqa: E402
from gpu_diag_lib.codegen_encode_scalar import render_encode_scalar_cu  # noqa: E402
from gpu_diag_lib.codegen_multirung import emit_multirung_bundle  # noqa: E402
from gpu_diag_lib.codegen_requant_stats import (  # noqa: E402
    finalize_requant_stats_host,
    render_requant_stats_cu,
)
from gpu_diag_lib.codegen_svd_keeper import render_svd_keeper_cu  # noqa: E402
from gpu_diag_lib.codegen_tool import run_codegen  # noqa: E402
from gpu_diag_lib.codegen_trellis_encode import (  # noqa: E402
    load_fitq2_descriptors,
    render_trellis_encode_cu,
)
from gpu_diag_lib.cuda_caps import probe_live_cuda_device  # noqa: E402
from gpu_diag_lib.ptxas_tool import nvcc_arch_flags  # noqa: E402

_DRIVER_CU = r"""
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include "tca_bf16_sec.cuh"

#define CK(c) do { cudaError_t e_ = (c); if (e_ != cudaSuccess) { \
    std::fprintf(stderr, "CUDA ERR %s:%d (%s): %s\n", __FILE__, __LINE__, #c, cudaGetErrorString(e_)); \
    std::exit(2); } } while (0)

struct RepackPol128 { static constexpr int kThreads = 128; };
struct RequantPass1Stats { uint32_t global_amax_bits, pad0; uint64_t total_blocks, four_over_six_wins; };
struct RequantStatsAccum {
    double sum_sq_ref, sum_sq_q, sum_dot, sum_sq_err, hessian_err;
    double sum_dot_half_cross, sum_sq_ref_lo, sum_sq_ref_hi;
    double sum_d1, sum_d2, sum_d3, sum_d4;
    uint64_t total_elems, count_broken_gt1, tail_overflow;
    uint32_t max_abs_err_bits, tail_count, hist_bins[256];
};
struct Fitq2EncCfg { int fam, vec, bits_l, ksc, wc, wf, fb, sc, dl, c256; float unit; int max_c; };

extern "C" {
__global__ void k_r2b_dequant_fp8_e4m3_b128(const uint8_t*, const void*, const void*, const uint32_t*, float4*, int, int, int);
__global__ void k_r2b_ldlq_hessian_prep(double*, double*, int*, double*, double, int);
__global__ void k_r2b_ldlq_chol_inv(const double*, const double*, double*, double*, double*, int*, double*, double, double, int, int);
__global__ void k_r2b_ldlq_step_tile16(const float*, float*, float*, const double*, const double*, const double*, const float*, float, int, int, int);
__global__ void k_svd_sketch_y_slab(const float*, const float*, double*, int, int, int);
__global__ void k_svd_sketch_g_slab(const float*, const double*, double*, int, int, int);
__global__ void k_svd_finalize_v(const double*, double*, double*, double*, double*, double*, int, int, int);
__global__ void k_svd_compute_u_slab(const float*, const double*, double*, int, int, int);
__global__ void k_svd_subtract_res_slab(const float*, const double*, const double*, float*, int, int, int);
__global__ void k_quant_trellis_fitq2_encode(const float*, const float*, int, int, Fitq2EncCfg, float*, uint32_t*, uint32_t*, uint16_t*, int, uint32_t*, float*, int*);
__global__ void k_quant_trellis_ols_row_scale(const float*, const float*, const float*, float*, int, int, float);
__global__ void k_basis_fwht128_wrap(const float*, const float*, float*, int, int, int, int);
__global__ void k_stats_p1_wrap(const float*, float*, RequantPass1Stats*, int, int, int);
__global__ void k_stats_ev_wrap(const float*, const float*, const float*, const float*, RequantStatsAccum*, float*, unsigned int, float, int, int, int);
void launch_enc_nvfp4(const float*, uint32_t*, float, int, uint32_t*, int, int, int, cudaStream_t);
void launch_enc_shq(const float*, uint32_t*, float*, float, int, int, int, int, int, cudaStream_t);
void launch_enc_int4_g128(const float*, uint32_t*, float*, float*, int, int, int, int, int, cudaStream_t);
}

extern "C" __global__ __launch_bounds__(128) void k_tca_bf16_encode(
    const uint32_t* __restrict__ s, uint32_t* __restrict__ d, const uint32_t* __restrict__ o, uint32_t* __restrict__ w, int nb) {
    repack_tca_tbe_bf16_encode_impl<RepackPol128>(s, d, o, w, nb);
}
extern "C" __global__ __launch_bounds__(128) void k_tca_bf16_decode(
    const uint32_t* __restrict__ s, const uint32_t* __restrict__ o, uint32_t* __restrict__ d, int nb) {
    repack_tca_tbe_bf16_decode_impl<RepackPol128>(s, o, d, nb);
}

__device__ __forceinline__ float d_e2m1_to_f32(uint32_t nib) {
    const float tbl[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float v = tbl[nib & 7u];
    return (nib & 8u) ? -v : v;
}
__device__ __forceinline__ float d_ue4m3_to_f32(uint32_t b) {
    const uint32_t c = b & 0x7Fu;
    if (c == 0x7Fu) return 0.0f;
    const uint32_t e = (c >> 3u) & 0xFu, m = c & 7u;
    return (e == 0u) ? ldexpf(static_cast<float>(m), -9) : ldexpf(1.0f + static_cast<float>(m) * 0.125f, static_cast<int>(e) - 7);
}
__global__ void k_dequant_nvfp4_blk64(const uint32_t* __restrict__ src, const float* __restrict__ rc, float t_sc, int mir,
                                      float* __restrict__ dst, int ro, int sr, int kc) {
    const int r = static_cast<int>(blockIdx.x);
    if (r >= sr) return;
    const int ng = kc >> 6;
    const uint32_t* rp = src + static_cast<size_t>(ro + r) * ng * 9u;
    float* op = dst + static_cast<size_t>(r) * kc;
    const float ca = rc ? rc[ro + r] : 0.0f;
    for (int b = static_cast<int>(threadIdx.x); b < ng; b += static_cast<int>(blockDim.x)) {
        const uint32_t* bp = rp + static_cast<size_t>(b) * 9u;
        const uint32_t dw = bp[0];
        for (int s = 0; s < 4; ++s) {
            const uint32_t db = (dw >> static_cast<uint32_t>(s * 8)) & 0xFFu;
            const float sc = d_ue4m3_to_f32(db & 0x7Fu) * t_sc;
            const float cs = (mir && (db & 0x80u)) ? -ca : ca;
            const uint32_t w0 = bp[1 + s * 2], w1 = bp[2 + s * 2];
            for (int i = 0; i < 8; ++i) {
                const uint32_t b8 = ((i < 4) ? w0 : w1) >> static_cast<uint32_t>((i & 3) * 8);
                op[b * 64 + s * 16 + i] = d_e2m1_to_f32(b8 & 0xFu) * sc + cs;
                op[b * 64 + s * 16 + 8 + i] = d_e2m1_to_f32((b8 >> 4u) & 0xFu) * sc + cs;
            }
        }
    }
}
__global__ void k_dequant_int4_g128_sym(const uint32_t* __restrict__ src, const float* __restrict__ sc_f,
                                        float* __restrict__ dst, int ro, int sr, int kc) {
    const int r = static_cast<int>(blockIdx.x);
    if (r >= sr) return;
    const int ng = kc >> 7;
    const uint8_t* rp = reinterpret_cast<const uint8_t*>(src + static_cast<size_t>(ro + r) * ng * 16u);
    const float* sp = sc_f + static_cast<size_t>(ro + r) * ng;
    float* op = dst + static_cast<size_t>(r) * kc;
    for (int i = static_cast<int>(threadIdx.x); i < kc / 2; i += static_cast<int>(blockDim.x)) {
        const int b32 = i >> 4, j = i & 15;
        const uint8_t bv = rp[b32 * 16 + j];
        const float sc = sp[b32 >> 2];
        op[b32 * 32 + j] = static_cast<float>(static_cast<int>(bv & 0xFu) - 8) * sc;
        op[b32 * 32 + 16 + j] = static_cast<float>(static_cast<int>((bv >> 4u) & 0xFu) - 8) * sc;
    }
}
__global__ void k_tile_16x16(const float* __restrict__ src, const float* __restrict__ rs, float* __restrict__ dst, int nr, int kc, int inv_pack) {
    const int n_tk = kc >> 4;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<size_t>(nr) * kc) return;
    const int r = static_cast<int>(idx / kc), c = static_cast<int>(idx % kc);
    const size_t tidx = (static_cast<size_t>((r >> 4) * n_tk + (c >> 4)) << 8u) + static_cast<size_t>((r & 15) * 16 + (c & 15));
    if (inv_pack == 0) {
        const float s = (rs && rs[r] > 0.0f) ? (1.0f / rs[r]) : 1.0f;
        dst[tidx] = src[idx] * s;
    } else {
        dst[idx] = src[tidx] * (rs ? rs[r] : 1.0f);
    }
}
__global__ void k_f32_to_f16(const float* __restrict__ s, uint16_t* __restrict__ d, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) d[i] = __half_as_ushort(__float2half_rn(s[i]));
}
__global__ void k_expand_rs(const float* __restrict__ rs, float* __restrict__ gs, int nr, int ng) {
    const int i = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < nr * ng) gs[i] = rs[i / ng];
}
__global__ void k_flip_one_bit(uint32_t* b, size_t idx) { if (threadIdx.x == 0 && blockIdx.x == 0) b[idx] ^= 1u; }

template <typename T> static T* dalloc(size_t n, bool zero = false) {
    T* p = nullptr; CK(cudaMalloc(&p, n * sizeof(T))); if (zero) CK(cudaMemset(p, 0, n * sizeof(T))); return p;
}
template <typename T> static T* hpin(size_t n) { T* p = nullptr; CK(cudaHostAlloc(&p, n * sizeof(T), cudaHostAllocDefault)); return p; }
static void rd_bin(const std::string& path, void* dst, size_t nb) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f || std::fread(dst, 1, nb, f) != nb) { std::fprintf(stderr, "read fail: %s\n", path.c_str()); std::exit(3); }
    std::fclose(f);
}
static void wr_bin(const std::string& path, const void* src, size_t nb) {
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f || std::fwrite(src, 1, nb, f) != nb) { std::fprintf(stderr, "write fail: %s\n", path.c_str()); std::exit(3); }
    std::fclose(f);
}
template <typename T> static T* dload(const std::vector<T>& v) {
    T* p = dalloc<T>(v.size()); CK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); return p;
}
template <typename T> static void ddump(const std::string& path, const T* dp, size_t n) {
    std::vector<T> h(n); CK(cudaMemcpy(h.data(), dp, n * sizeof(T), cudaMemcpyDeviceToHost)); wr_bin(path, h.data(), n * sizeof(T));
}
static uint64_t sm64(uint64_t& s) {
    s += 0x9E3779B97F4A7C15ULL; uint64_t z = s;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL; z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL; return z ^ (z >> 31);
}
static float f32_gauss(uint64_t& s) {
    float a = 0.0f; for (int i = 0; i < 6; ++i) a += (static_cast<float>(sm64(s) & 0xFFFFFFu) / 16777216.0f) * 2.0f - 1.0f;
    return a * 0.70710678f;
}
static uint16_t f32_to_bf16_rn(float v) {
    uint32_t u = 0u; std::memcpy(&u, &v, 4); return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16u) & 1u)) >> 16u);
}
static void print_stats_json(const char* lbl, const RequantStatsAccum& a) {
    float me = 0.0f; std::memcpy(&me, &a.max_abs_err_bits, 4);
    std::printf("\"%s\":{\"sum_sq_ref\":%.17g,\"sum_sq_q\":%.17g,\"sum_dot\":%.17g,\"sum_sq_err\":%.17g,\"hessian_err\":%.17g,"
                "\"sum_dot_half_cross\":%.17g,\"sum_sq_ref_lo\":%.17g,\"sum_sq_ref_hi\":%.17g,"
                "\"sum_d1\":%.17g,\"sum_d2\":%.17g,\"sum_d3\":%.17g,\"sum_d4\":%.17g,\"max_abs_err\":%.17g,"
                "\"total_elems\":%llu,\"count_broken_gt1\":%llu,\"tail_count\":%u,\"tail_overflow\":%llu,\"hist_bins\":[",
                lbl, a.sum_sq_ref, a.sum_sq_q, a.sum_dot, a.sum_sq_err, a.hessian_err,
                a.sum_dot_half_cross, a.sum_sq_ref_lo, a.sum_sq_ref_hi, a.sum_d1, a.sum_d2, a.sum_d3, a.sum_d4, static_cast<double>(me),
                static_cast<unsigned long long>(a.total_elems), static_cast<unsigned long long>(a.count_broken_gt1),
                a.tail_count, static_cast<unsigned long long>(a.tail_overflow));
    for (int i = 0; i < 256; ++i) std::printf("%s%u", (i ? "," : ""), a.hist_bins[i]);
    std::printf("]}");
}
static double run_stats(cudaStream_t st, const float* dr, const float* dq, const float* dd, const float* dt,
                        int nr, int kc, int sr, RequantStatsAccum& out) {
    auto* da = dalloc<RequantStatsAccum>(1, true);
    const uint32_t tc = 262144u; auto* df = dalloc<float>(tc);
    for (int s = 0; s < nr / sr; ++s) {
        const int ro = s * sr;
        k_stats_ev_wrap<<<sr, 128, 0, st>>>(dr + static_cast<size_t>(ro) * kc, dq + static_cast<size_t>(ro) * kc, dd, dt, da, df, tc, 0.0f, ro, sr, kc);
    }
    CK(cudaMemcpyAsync(&out, da, sizeof(out), cudaMemcpyDeviceToHost, st));
    CK(cudaStreamSynchronize(st));
    cudaFree(da); cudaFree(df);
    return (out.sum_sq_err > 0.0) ? (10.0 * std::log10(out.sum_sq_ref / out.sum_sq_err)) : 99.0;
}

static int cmd_stream_big(int n_rows, int k_cols, int slab_rows, int corrupt_bit) {
    const int n_slabs = n_rows / slab_rows, q_dim = 36, rank = 32;
    const size_t total = static_cast<size_t>(n_rows) * k_cols, se = static_cast<size_t>(slab_rows) * k_cols;
    const size_t bw = se / 2u, nv4w = static_cast<size_t>(slab_rows) * (k_cols / 64) * 9u;
    const int bblk = static_cast<int>(se / 128u);

    float *hw[2], *hr[2], *dw[2], *dr[2], *dq[2]; uint32_t *hb[2], *hd[2], *db[2], *dbe[2], *dbd[2], *dbw[2]; double *dy[2], *du[2];
    for (int i = 0; i < 2; ++i) {
        hw[i] = hpin<float>(se); hr[i] = hpin<float>(se); hb[i] = hpin<uint32_t>(bw); hd[i] = hpin<uint32_t>(bw);
        dw[i] = dalloc<float>(se); dr[i] = dalloc<float>(se); dq[i] = dalloc<float>(se);
        db[i] = dalloc<uint32_t>(bw); dbe[i] = dalloc<uint32_t>(static_cast<size_t>(bblk) * 65u);
        dbd[i] = dalloc<uint32_t>(bw); dbw[i] = dalloc<uint32_t>(bblk);
        dy[i] = dalloc<double>(static_cast<size_t>(slab_rows) * q_dim); du[i] = dalloc<double>(static_cast<size_t>(slab_rows) * rank);
    }
    std::vector<float> h_om(static_cast<size_t>(k_cols) * q_dim), h_dg(k_cols), h_tr(n_rows, 0.25f);
    std::vector<float> h_ut(static_cast<size_t>(n_rows) * 8u), h_vt(static_cast<size_t>(k_cols) * 8u);
    uint64_t rng = 0x517CC1B727220A95ULL;
    for (auto& x : h_om) x = f32_gauss(rng) * 0.1f;
    for (auto& x : h_ut) x = f32_gauss(rng) * 0.4f;
    for (auto& x : h_vt) x = f32_gauss(rng) * 0.4f;
    for (int c = 0; c < k_cols; ++c) h_dg[c] = 0.5f + 0.05f * static_cast<float>(c & 15);
    auto* d_om = dload(h_om); auto* d_dg = dload(h_dg); auto* d_tr = dload(h_tr);
    auto* d_g = dalloc<double>(static_cast<size_t>(k_cols) * q_dim, true);
    auto* d_qb = dalloc<double>(static_cast<size_t>(k_cols) * q_dim); auto* d_rb = dalloc<double>(static_cast<size_t>(q_dim) * q_dim);
    auto* d_sy = dalloc<double>(static_cast<size_t>(q_dim) * q_dim); auto* d_ev = dalloc<double>(static_cast<size_t>(q_dim) * q_dim);
    auto* d_v = dalloc<double>(static_cast<size_t>(k_cols) * rank);
    auto* d_n66 = dalloc<uint32_t>(static_cast<size_t>(n_slabs) * nv4w);
    auto* d_n46 = dalloc<uint32_t>(static_cast<size_t>(n_slabs) * nv4w);
    auto* d_shq = dalloc<uint32_t>(static_cast<size_t>(n_slabs) * nv4w);
    auto* d_win = dalloc<uint32_t>(1, true); auto* d_rc = dalloc<float>(n_rows);
    auto* d_tmp = dalloc<float>(65536); auto* d_ramax = dalloc<float>(n_rows);
    auto* d_p1 = dalloc<RequantPass1Stats>(1, true);
    auto *d_a66 = dalloc<RequantStatsAccum>(1, true), *d_a46 = dalloc<RequantStatsAccum>(1, true), *d_ash = dalloc<RequantStatsAccum>(1, true);

    auto fill_slab = [&](int s, float* wo, uint32_t* bo) {
        const int r0 = s * slab_rows;
        uint64_t sr = 0x9E3779B97F4A7C15ULL ^ (static_cast<uint64_t>(s + 1) * 0xBF58476D1CE4E5B9ULL);
        for (int rl = 0; rl < slab_rows; ++rl) {
            const float rb = (((r0 + rl) & 1) == 0) ? 0.42f : -0.38f;
            const float* ur = &h_ut[static_cast<size_t>(r0 + rl) * 8u];
            for (int c = 0; c < k_cols; ++c) {
                const float* vr = &h_vt[static_cast<size_t>(c) * 8u];
                float lr = 0.0f; for (int t = 0; t < 8; ++t) lr += ur[t] * vr[t];
                const float val = lr + f32_gauss(sr) * 0.18f + rb + (((c & 63) == 13) ? 1.6f : 0.0f);
                wo[static_cast<size_t>(rl) * k_cols + c] = val;
                const float av = std::fabs(val);
                const float qe = (av < 0.25f) ? 0.125f : ((av < 0.5f) ? 0.375f : ((av < 1.0f) ? 0.75f : 1.5f));
                const uint16_t h16 = f32_to_bf16_rn((val >= 0.0f ? 1.0f : -1.0f) * qe * (1.0f + static_cast<float>(sr & 127u) / 256.0f));
                const size_t wi = static_cast<size_t>(rl) * (k_cols / 2) + (c >> 1);
                bo[wi] = ((c & 1) == 0) ? static_cast<uint32_t>(h16) : (bo[wi] | (static_cast<uint32_t>(h16) << 16u));
            }
        }
    };

    cudaStream_t st_io = nullptr, st_ex = nullptr;
    CK(cudaStreamCreateWithFlags(&st_io, cudaStreamNonBlocking)); CK(cudaStreamCreateWithFlags(&st_ex, cudaStreamNonBlocking));
    cudaEvent_t ev_h[2], ev_d[2];
    for (int i = 0; i < 2; ++i) { CK(cudaEventCreateWithFlags(&ev_h[i], cudaEventDisableTiming)); CK(cudaEventCreateWithFlags(&ev_d[i], cudaEventDisableTiming)); }

    uint64_t flips = 0u, raw_w = static_cast<uint64_t>(n_slabs) * bw, enc_w = 0u;
    double w_n2 = 0.0, res_n2 = 0.0;
    uint32_t ref_n4[64] = {}, ref_sh[64] = {};
    std::vector<uint32_t> hwt(bblk);
    const float t_sc = 0.5f;
    dim3 gdy((q_dim + 127) / 128, slab_rows), gdg((q_dim + 127) / 128, k_cols);

    auto harvest_bf16 = [&](int slot) {
        CK(cudaEventSynchronize(ev_d[slot]));
        for (size_t i = 0; i < bw; ++i) if (hb[slot][i] != hd[slot][i]) flips += 1u;
        CK(cudaMemcpy(hwt.data(), dbw[slot], hwt.size() * 4u, cudaMemcpyDeviceToHost));
        for (uint32_t x : hwt) enc_w += x;
    };
    for (int s = 0; s < n_slabs; ++s) {
        const int sl = s & 1;
        if (s >= 2) harvest_bf16(sl);
        fill_slab(s, hw[sl], hb[sl]);
        for (size_t i = 0; i < se; ++i) w_n2 += static_cast<double>(hw[sl][i]) * hw[sl][i];
        CK(cudaMemcpyAsync(dw[sl], hw[sl], se * 4u, cudaMemcpyHostToDevice, st_io));
        CK(cudaMemcpyAsync(db[sl], hb[sl], bw * 4u, cudaMemcpyHostToDevice, st_io));
        CK(cudaEventRecord(ev_h[sl], st_io));
        CK(cudaStreamWaitEvent(st_ex, ev_h[sl], 0));
        const int g_tca = (bblk + 3) / 4, ro = s * slab_rows;
        k_tca_bf16_encode<<<g_tca, 128, 0, st_ex>>>(db[sl], dbe[sl], nullptr, dbw[sl], bblk);
        if (corrupt_bit && s == 0) k_flip_one_bit<<<1, 1, 0, st_ex>>>(dbe[sl], 10u);
        k_tca_bf16_decode<<<g_tca, 128, 0, st_ex>>>(dbe[sl], nullptr, dbd[sl], bblk);
        k_svd_sketch_y_slab<<<gdy, 128, 0, st_ex>>>(dw[sl], d_om, dy[sl], slab_rows, k_cols, q_dim);
        k_svd_sketch_g_slab<<<gdg, 128, 0, st_ex>>>(dw[sl], dy[sl], d_g, slab_rows, k_cols, q_dim);
        k_stats_p1_wrap<<<slab_rows, 128, 0, st_ex>>>(dw[sl], d_ramax, d_p1, ro, slab_rows, k_cols);
        launch_enc_nvfp4(dw[sl], d_n66, t_sc, 0, nullptr, ro, slab_rows, k_cols, st_ex);
        k_dequant_nvfp4_blk64<<<slab_rows, 128, 0, st_ex>>>(d_n66, nullptr, t_sc, 0, dq[sl], ro, slab_rows, k_cols);
        k_stats_ev_wrap<<<slab_rows, 128, 0, st_ex>>>(dw[sl], dq[sl], d_dg, d_tr, d_a66, d_tmp, 65536u, 0.0f, ro, slab_rows, k_cols);
        launch_enc_nvfp4(dw[sl], d_n46, t_sc, 1, d_win, ro, slab_rows, k_cols, st_ex);
        k_dequant_nvfp4_blk64<<<slab_rows, 128, 0, st_ex>>>(d_n46, nullptr, t_sc, 0, dq[sl], ro, slab_rows, k_cols);
        k_stats_ev_wrap<<<slab_rows, 128, 0, st_ex>>>(dw[sl], dq[sl], d_dg, d_tr, d_a46, d_tmp, 65536u, 0.0f, ro, slab_rows, k_cols);
        launch_enc_shq(dw[sl], d_shq, d_rc, t_sc, 1, 1, ro, slab_rows, k_cols, st_ex);
        k_dequant_nvfp4_blk64<<<slab_rows, 128, 0, st_ex>>>(d_shq, d_rc, t_sc, 1, dq[sl], ro, slab_rows, k_cols);
        k_stats_ev_wrap<<<slab_rows, 128, 0, st_ex>>>(dw[sl], dq[sl], d_dg, d_tr, d_ash, d_tmp, 65536u, 0.0f, ro, slab_rows, k_cols);
        if (s == 0) {
            CK(cudaMemcpyAsync(ref_n4, d_n46, sizeof(ref_n4), cudaMemcpyDeviceToHost, st_ex));
            CK(cudaMemcpyAsync(ref_sh, d_shq, sizeof(ref_sh), cudaMemcpyDeviceToHost, st_ex));
        }
        CK(cudaMemcpyAsync(hd[sl], dbd[sl], bw * 4u, cudaMemcpyDeviceToHost, st_ex));
        CK(cudaEventRecord(ev_d[sl], st_ex));
    }
    for (int t = 0; t < ((n_slabs < 2) ? n_slabs : 2); ++t) harvest_bf16((n_slabs - 1 - t) & 1);
    k_svd_finalize_v<<<1, 64, 0, st_ex>>>(d_g, d_qb, d_rb, d_sy, d_ev, d_v, k_cols, q_dim, rank);
    CK(cudaStreamSynchronize(st_ex));

    dim3 gdu((rank + 127) / 128, slab_rows), gds((k_cols + 127) / 128, slab_rows);
    for (int s = 0; s < n_slabs; ++s) {
        const int sl = s & 1;
        if (s >= 2) { CK(cudaEventSynchronize(ev_d[sl])); for (size_t i = 0; i < se; ++i) res_n2 += static_cast<double>(hr[sl][i]) * hr[sl][i]; }
        fill_slab(s, hw[sl], hb[sl]);
        CK(cudaMemcpyAsync(dw[sl], hw[sl], se * 4u, cudaMemcpyHostToDevice, st_io));
        CK(cudaEventRecord(ev_h[sl], st_io)); CK(cudaStreamWaitEvent(st_ex, ev_h[sl], 0));
        k_svd_compute_u_slab<<<gdu, 128, 0, st_ex>>>(dw[sl], d_v, du[sl], slab_rows, k_cols, rank);
        k_svd_subtract_res_slab<<<gds, 128, 0, st_ex>>>(dw[sl], du[sl], d_v, dr[sl], slab_rows, k_cols, rank);
        CK(cudaMemcpyAsync(hr[sl], dr[sl], se * 4u, cudaMemcpyDeviceToHost, st_ex));
        CK(cudaEventRecord(ev_d[sl], st_ex));
    }
    for (int t = 0; t < ((n_slabs < 2) ? n_slabs : 2); ++t) {
        const int sl = (n_slabs - 1 - t) & 1; CK(cudaEventSynchronize(ev_d[sl]));
        for (size_t i = 0; i < se; ++i) res_n2 += static_cast<double>(hr[sl][i]) * hr[sl][i];
    }

    uint32_t wins = 0u; RequantPass1Stats p1{}; RequantStatsAccum a66{}, a46{}, ash{};
    CK(cudaMemcpy(&wins, d_win, 4u, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(&p1, d_p1, sizeof(p1), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(&a66, d_a66, sizeof(a66), cudaMemcpyDeviceToHost)); CK(cudaMemcpy(&a46, d_a46, sizeof(a46), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(&ash, d_ash, sizeof(ash), cudaMemcpyDeviceToHost));
    float gamax = 0.0f; std::memcpy(&gamax, &p1.global_amax_bits, 4);

    // 1-slab vs multi-slab bit-exact check for NVFP4 4/6 & SHq & SVD G
    fill_slab(0, hw[0], hb[0]); CK(cudaMemcpy(dw[0], hw[0], se * 4u, cudaMemcpyHostToDevice));
    auto *cn4 = dalloc<uint32_t>(nv4w), *csh = dalloc<uint32_t>(nv4w); auto* crc = dalloc<float>(slab_rows);
    launch_enc_nvfp4(dw[0], cn4, t_sc, 1, nullptr, 0, slab_rows, k_cols, nullptr);
    launch_enc_shq(dw[0], csh, crc, t_sc, 1, 1, 0, slab_rows, k_cols, nullptr);
    CK(cudaDeviceSynchronize());
    uint32_t hn4[64] = {}, hsh[64] = {}; CK(cudaMemcpy(hn4, cn4, sizeof(hn4), cudaMemcpyDeviceToHost)); CK(cudaMemcpy(hsh, csh, sizeof(hsh), cudaMemcpyDeviceToHost));
    int n4d = 0, shd = 0; for (int i = 0; i < 64; ++i) { n4d += (hn4[i] != ref_n4[i]); shd += (hsh[i] != ref_sh[i]); }
    cudaFree(cn4); cudaFree(csh); cudaFree(crc);

    const int cr = (n_slabs >= 2) ? (2 * slab_rows) : slab_rows;
    auto* dwc = dalloc<float>(static_cast<size_t>(cr) * k_cols); auto* dyc = dalloc<double>(static_cast<size_t>(cr) * q_dim);
    auto *dg1 = dalloc<double>(static_cast<size_t>(k_cols) * q_dim, true), *dg2 = dalloc<double>(static_cast<size_t>(k_cols) * q_dim, true);
    for (int s = 0; s < cr / slab_rows; ++s) { fill_slab(s, hw[0], hb[0]); CK(cudaMemcpy(dwc + static_cast<size_t>(s) * se, hw[0], se * 4u, cudaMemcpyHostToDevice)); }
    dim3 gdy1((q_dim + 127) / 128, cr);
    k_svd_sketch_y_slab<<<gdy1, 128>>>(dwc, d_om, dyc, cr, k_cols, q_dim); k_svd_sketch_g_slab<<<gdg, 128>>>(dwc, dyc, dg1, cr, k_cols, q_dim);
    for (int s = 0; s < cr / slab_rows; ++s) {
        const float* ws = dwc + static_cast<size_t>(s) * se;
        k_svd_sketch_y_slab<<<gdy, 128>>>(ws, d_om, dy[0], slab_rows, k_cols, q_dim); k_svd_sketch_g_slab<<<gdg, 128>>>(ws, dy[0], dg2, slab_rows, k_cols, q_dim);
    }
    CK(cudaDeviceSynchronize());
    std::vector<double> g1(static_cast<size_t>(k_cols) * q_dim), g2(static_cast<size_t>(k_cols) * q_dim);
    CK(cudaMemcpy(g1.data(), dg1, g1.size() * 8u, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(g2.data(), dg2, g2.size() * 8u, cudaMemcpyDeviceToHost));
    double gdiff = 0.0; for (size_t i = 0; i < g1.size(); ++i) gdiff = std::max(gdiff, std::fabs(g1[i] - g2[i]));
    cudaFree(dwc); cudaFree(dyc); cudaFree(dg1); cudaFree(dg2);

    std::printf("{\"n_rows\":%d,\"k_cols\":%d,\"slab_rows\":%d,\"n_slabs\":%d,\"total_elems\":%llu,"
                "\"bf16_bit_flips\":%llu,\"bf16_raw_words\":%llu,\"bf16_enc_words\":%llu,\"bf16_ratio\":%.6f,"
                "\"svd_w_norm2\":%.12g,\"svd_res_norm2\":%.12g,\"svd_g_max_diff\":%.12e,"
                "\"nv4_4over6_wins\":%u,\"nv4_slab_diff\":%d,\"shq_slab_diff\":%d,\"global_amax\":%.6f,",
                n_rows, k_cols, slab_rows, n_slabs, static_cast<unsigned long long>(total),
                static_cast<unsigned long long>(flips), static_cast<unsigned long long>(raw_w), static_cast<unsigned long long>(enc_w),
                raw_w ? static_cast<double>(enc_w) / static_cast<double>(raw_w) : 1.0,
                w_n2, res_n2, gdiff, wins, n4d, shd, static_cast<double>(gamax));
    print_stats_json("stats_nv4_66", a66); std::printf(","); print_stats_json("stats_nv4_46", a46);
    std::printf(","); print_stats_json("stats_shq_46", ash); std::printf("}\n");

    for (int i = 0; i < 2; ++i) {
        cudaFreeHost(hw[i]); cudaFreeHost(hr[i]); cudaFreeHost(hb[i]); cudaFreeHost(hd[i]);
        cudaFree(dw[i]); cudaFree(dr[i]); cudaFree(dq[i]); cudaFree(db[i]); cudaFree(dbe[i]); cudaFree(dbd[i]); cudaFree(dbw[i]);
        cudaFree(dy[i]); cudaFree(du[i]); cudaEventDestroy(ev_h[i]); cudaEventDestroy(ev_d[i]);
    }
    cudaFree(d_om); cudaFree(d_dg); cudaFree(d_tr); cudaFree(d_g); cudaFree(d_qb); cudaFree(d_rb); cudaFree(d_sy); cudaFree(d_ev); cudaFree(d_v);
    cudaFree(d_n66); cudaFree(d_n46); cudaFree(d_shq); cudaFree(d_win); cudaFree(d_rc); cudaFree(d_tmp); cudaFree(d_ramax);
    cudaFree(d_p1); cudaFree(d_a66); cudaFree(d_a46); cudaFree(d_ash); cudaStreamDestroy(st_io); cudaStreamDestroy(st_ex);
    return 0;
}

static int cmd_fp8_ldlq_int4(const char* out_dir, int n_rows, int k_cols, int slab_rows) {
    const int n_slabs = n_rows / slab_rows, ng = k_cols / 128;
    const size_t wc = static_cast<size_t>(n_rows) * k_cols, kk = static_cast<size_t>(k_cols) * k_cols;
    std::string dir(out_dir);
    std::vector<uint8_t> hf(wc); std::vector<float> hfs(static_cast<size_t>(n_rows) * ng), hrs(n_rows), hdg(k_cols), htr(n_rows, 0.25f);
    std::vector<double> hH(kk), hdx(kk);
    rd_bin(dir + "/fp8_w.bin", hf.data(), hf.size()); rd_bin(dir + "/fp8_sc.bin", hfs.data(), hfs.size() * 4u);
    rd_bin(dir + "/H_fp64.bin", hH.data(), hH.size() * 8u); rd_bin(dir + "/dxxt_fp64.bin", hdx.data(), hdx.size() * 8u);
    rd_bin(dir + "/int4_row_sc.bin", hrs.data(), hrs.size() * 4u);
    for (int c = 0; c < k_cols; ++c) hdg[c] = static_cast<float>(hH[static_cast<size_t>(c) * k_cols + c]);

    auto* d_fp8 = dload(hf); auto* d_fsc = dload(hfs); auto* d_H = dload(hH); auto* d_dx = dload(hdx);
    auto* d_rs = dload(hrs); auto* d_dg = dload(hdg); auto* d_tr = dload(htr);
    auto *d_wd = dalloc<float>(wc), *d_ww = dalloc<float>(wc), *d_ql = dalloc<float>(wc);
    auto *d_qr32 = dalloc<float>(wc), *d_ql32 = dalloc<float>(wc);
    auto *d_gs = dalloc<float>(static_cast<size_t>(n_rows) * ng), *d_rts = dalloc<float>(static_cast<size_t>(n_rows) * ng);
    auto *d_i4l = dalloc<uint32_t>(static_cast<size_t>(n_rows) * ng * 16u), *d_i4r = dalloc<uint32_t>(static_cast<size_t>(n_rows) * ng * 16u);
    auto *d_ws16 = dalloc<uint16_t>(static_cast<size_t>(n_rows) * ng), *d_rsc16 = dalloc<uint16_t>(n_rows);
    auto *d_wl = dalloc<double>(kk), *d_U = dalloc<double>(kk), *d_P = dalloc<double>(kk), *d_md = dalloc<double>(1), *d_ud = dalloc<double>(1);
    auto *d_dead = dalloc<int>(k_cols), *d_st = dalloc<int>(1);
    cudaStream_t st = nullptr; CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));

    for (int s = 0; s < n_slabs; ++s) {
        const int ro = s * slab_rows;
        k_r2b_dequant_fp8_e4m3_b128<<<slab_rows, 128, 0, st>>>(d_fp8, d_fsc, nullptr, nullptr, reinterpret_cast<float4*>(d_wd + static_cast<size_t>(ro) * k_cols), ro, slab_rows, k_cols);
    }
    CK(cudaMemcpyAsync(d_ww, d_wd, wc * 4u, cudaMemcpyDeviceToDevice, st));
    k_r2b_ldlq_hessian_prep<<<1, 128, 0, st>>>(d_H, d_dx, d_dead, d_md, 0.05, k_cols);
    k_r2b_ldlq_chol_inv<<<1, 128, 0, st>>>(d_H, d_dx, d_wl, d_U, d_P, d_st, d_ud, 0.05, 0.25, 0, k_cols);
    const int g_step = (slab_rows + 7) / 8;
    for (int s = 0; s < n_slabs; ++s) {
        const int ro = s * slab_rows;
        k_r2b_ldlq_step_tile16<<<g_step, 128, 0, st>>>(d_wd + static_cast<size_t>(ro) * k_cols, d_ww + static_cast<size_t>(ro) * k_cols,
            d_ql + static_cast<size_t>(ro) * k_cols, d_U, d_P, nullptr, d_rs + ro, 0.20f, 0, slab_rows, k_cols);
    }
    k_expand_rs<<<(n_rows * ng + 127) / 128, 128, 0, st>>>(d_rs, d_gs, n_rows, ng);
    CK(cudaMemcpyAsync(d_rts, d_gs, static_cast<size_t>(n_rows) * ng * 4u, cudaMemcpyDeviceToDevice, st));
    for (int s = 0; s < n_slabs; ++s) {
        const int ro = s * slab_rows;
        launch_enc_int4_g128(d_ql + static_cast<size_t>(ro) * k_cols, d_i4l, d_gs, nullptr, 0, 1, ro, slab_rows, k_cols, st);
        k_dequant_int4_g128_sym<<<slab_rows, 128, 0, st>>>(d_i4l, d_gs, d_ql32 + static_cast<size_t>(ro) * k_cols, ro, slab_rows, k_cols);
        launch_enc_int4_g128(d_wd + static_cast<size_t>(ro) * k_cols, d_i4r, d_rts, nullptr, 0, 1, ro, slab_rows, k_cols, st);
        k_dequant_int4_g128_sym<<<slab_rows, 128, 0, st>>>(d_i4r, d_rts, d_qr32 + static_cast<size_t>(ro) * k_cols, ro, slab_rows, k_cols);
    }
    k_f32_to_f16<<<(static_cast<size_t>(n_rows) * ng + 127) / 128, 128, 0, st>>>(d_gs, d_ws16, static_cast<size_t>(n_rows) * ng);
    std::vector<float> h_ones(n_rows, 1.0f); auto* d_ones = dload(h_ones);
    k_f32_to_f16<<<(n_rows + 127) / 128, 128, 0, st>>>(d_ones, d_rsc16, n_rows);
    CK(cudaStreamSynchronize(st));

    RequantStatsAccum al{}, ar{};
    const double sq_l = run_stats(st, d_wd, d_ql32, d_dg, d_tr, n_rows, k_cols, slab_rows, al);
    const double sq_r = run_stats(st, d_wd, d_qr32, d_dg, d_tr, n_rows, k_cols, slab_rows, ar);
    int cs = -1; CK(cudaMemcpy(&cs, d_st, 4u, cudaMemcpyDeviceToHost));
    ddump(dir + "/int4_w_bytes.bin", reinterpret_cast<const uint8_t*>(d_i4l), static_cast<size_t>(n_rows) * ng * 64u);
    ddump(dir + "/int4_ws_f16.bin", d_ws16, static_cast<size_t>(n_rows) * ng);
    ddump(dir + "/int4_rsc_f16.bin", d_rsc16, n_rows);
    ddump(dir + "/w_fp8_deq.bin", d_wd, wc); ddump(dir + "/w_ldlq_f32.bin", d_ql32, wc); ddump(dir + "/w_rtn_f32.bin", d_qr32, wc);
    std::printf("{\"chol_status\":%d,\"sqnr_ldlq\":%.6f,\"sqnr_rtn\":%.6f,", cs, sq_l, sq_r);
    print_stats_json("stats_ldlq", al); std::printf(","); print_stats_json("stats_rtn", ar); std::printf("}\n");

    cudaFree(d_fp8); cudaFree(d_fsc); cudaFree(d_H); cudaFree(d_dx); cudaFree(d_rs); cudaFree(d_dg); cudaFree(d_tr);
    cudaFree(d_wd); cudaFree(d_ww); cudaFree(d_ql); cudaFree(d_qr32); cudaFree(d_ql32); cudaFree(d_gs); cudaFree(d_rts);
    cudaFree(d_i4l); cudaFree(d_i4r); cudaFree(d_ws16); cudaFree(d_rsc16); cudaFree(d_wl); cudaFree(d_U); cudaFree(d_P);
    cudaFree(d_md); cudaFree(d_ud); cudaFree(d_dead); cudaFree(d_st); cudaFree(d_ones); cudaStreamDestroy(st);
    return 0;
}

static int cmd_fwht_fitq2_ols(const char* out_dir, int n_rows, int k_cols, int slab_rows, const char* tag, int k_beam,
                              int fam, int vec, int bits_l, int ksc, int wc, int wf, int fb, int sc, int dl, int c256, float unit, int max_c) {
    const int n_slabs = n_rows / slab_rows, nt = (n_rows / 16) * (k_cols / 16), tw = wc + wf, nst = 256 / vec;
    const int cs = (ksc >= 10) ? (k_beam * 16) : (k_beam << ksc);
    const size_t wcnt = static_cast<size_t>(n_rows) * k_cols, kk = static_cast<size_t>(k_cols) * k_cols;
    std::string dir(out_dir), pfx = dir + "/" + tag;
    std::vector<float> hw(wcnt), hsg(k_cols), hrs(n_rows), hdg(k_cols), htr(n_rows, 0.25f), hdm(wcnt);
    rd_bin(dir + "/fitq2_w_in.bin", hw.data(), wcnt * 4u); rd_bin(dir + "/fwht_signs.bin", hsg.data(), k_cols * 4u);
    rd_bin(dir + "/fitq2_init_rs.bin", hrs.data(), n_rows * 4u); rd_bin(dir + "/fitq2_diag.bin", hdg.data(), k_cols * 4u);
    for (int r = 0; r < n_rows; ++r) std::memcpy(&hdm[static_cast<size_t>(r) * k_cols], hdg.data(), static_cast<size_t>(k_cols) * 4u);
    std::vector<double> hhr(kk, 0.0);
    for (int c = 0; c < k_cols; ++c) hhr[static_cast<size_t>(c) * k_cols + c] = static_cast<double>(hdg[c]);

    auto* d_wi = dload(hw); auto* d_sg = dload(hsg); auto* d_irs = dload(hrs); auto* d_dg = dload(hdg);
    auto* d_tr = dload(htr); auto* d_dm = dload(hdm); auto* d_hr = dload(hhr);
    auto *d_wr = dalloc<float>(wcnt), *d_wrec = dalloc<float>(wcnt), *d_ors = dalloc<float>(n_rows);
    auto *d_ti = dalloc<float>(wcnt), *d_tq = dalloc<float>(wcnt), *d_tw = dalloc<float>(wcnt);
    auto *d_qu = dalloc<float>(wcnt), *d_qi = dalloc<float>(wcnt), *d_qo = dalloc<float>(wcnt), *d_gc = dalloc<float>(static_cast<size_t>(nt) * cs);
    auto *d_gt = dalloc<uint32_t>(static_cast<size_t>(nt) * cs), *d_gl = dalloc<uint32_t>(static_cast<size_t>(nt) * nst * k_beam);
    auto *d_ot = dalloc<uint32_t>(static_cast<size_t>(nt) * tw); auto* d_gp = dalloc<uint16_t>(static_cast<size_t>(nt) * nst * k_beam);
    auto *d_mc = dalloc<int>(1, true), *d_hd = dalloc<int>(k_cols), *d_hs = dalloc<int>(1);
    auto *d_hm = dalloc<double>(1), *d_hu = dalloc<double>(kk), *d_hwl = dalloc<double>(kk), *d_hud = dalloc<double>(1);
    cudaStream_t st = nullptr; CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));

    for (int s = 0; s < n_slabs; ++s) {
        const int ro = s * slab_rows;
        k_basis_fwht128_wrap<<<slab_rows, 128, 0, st>>>(d_wi + static_cast<size_t>(ro) * k_cols, d_sg, d_wr + static_cast<size_t>(ro) * k_cols, ro, slab_rows, k_cols, 0);
        k_basis_fwht128_wrap<<<slab_rows, 128, 0, st>>>(d_wr + static_cast<size_t>(ro) * k_cols, d_sg, d_wrec + static_cast<size_t>(ro) * k_cols, ro, slab_rows, k_cols, 1);
    }
    k_r2b_ldlq_hessian_prep<<<1, 128, 0, st>>>(d_hr, nullptr, d_hd, d_hm, 0.05, k_cols);
    k_r2b_ldlq_chol_inv<<<1, 128, 0, st>>>(d_hr, nullptr, d_hwl, d_hu, nullptr, d_hs, d_hud, 0.05, 0.0, 1, k_cols);
    k_tile_16x16<<<(wcnt + 255) / 256, 256, 0, st>>>(d_wr, d_irs, d_ti, n_rows, k_cols, 0);
    k_tile_16x16<<<(wcnt + 255) / 256, 256, 0, st>>>(d_dm, nullptr, d_tw, n_rows, k_cols, 0);
    Fitq2EncCfg cfg{fam, vec, bits_l, ksc, wc, wf, fb, sc, dl, c256, unit, max_c};
    k_quant_trellis_fitq2_encode<<<nt, 256, 0, st>>>(d_ti, d_tw, nt, k_beam, cfg, d_gc, d_gt, d_gl, d_gp, cs, d_ot, d_tq, d_mc);
    k_tile_16x16<<<(wcnt + 255) / 256, 256, 0, st>>>(d_tq, nullptr, d_qu, n_rows, k_cols, 1);
    k_tile_16x16<<<(wcnt + 255) / 256, 256, 0, st>>>(d_tq, d_irs, d_qi, n_rows, k_cols, 1);
    k_quant_trellis_ols_row_scale<<<(n_rows + 3) / 4, 128, 0, st>>>(d_wr, d_qu, d_dg, d_ors, n_rows, k_cols, 1.0f);
    k_tile_16x16<<<(wcnt + 255) / 256, 256, 0, st>>>(d_tq, d_ors, d_qo, n_rows, k_cols, 1);
    CK(cudaStreamSynchronize(st));

    RequantStatsAccum ai{}, ao{};
    const double sq_i = run_stats(st, d_wr, d_qi, d_dg, d_tr, n_rows, k_cols, slab_rows, ai);
    const double sq_o = run_stats(st, d_wr, d_qo, d_dg, d_tr, n_rows, k_cols, slab_rows, ao);
    std::vector<float> hrec(wcnt); CK(cudaMemcpy(hrec.data(), d_wrec, wcnt * 4u, cudaMemcpyDeviceToHost));
    double fe = 0.0; for (size_t i = 0; i < wcnt; ++i) fe = std::max(fe, std::fabs(static_cast<double>(hrec[i]) - hw[i]));
    ddump(pfx + "_tiles.bin", d_ot, static_cast<size_t>(nt) * tw); ddump(pfx + "_ols_rs.bin", d_ors, n_rows);
    ddump(pfx + "_q_rot_f32.bin", d_qo, wcnt); ddump(pfx + "_w_rot_f32.bin", d_wr, wcnt);
    std::printf("{\"tag\":\"%s\",\"fwht_inv_err\":%.12e,\"sqnr_init\":%.6f,\"sqnr_ols\":%.6f,", tag, fe, sq_i, sq_o);
    print_stats_json("stats_init", ai); std::printf(","); print_stats_json("stats_ols", ao); std::printf("}\n");

    cudaFree(d_wi); cudaFree(d_sg); cudaFree(d_irs); cudaFree(d_dg); cudaFree(d_tr); cudaFree(d_dm); cudaFree(d_hr);
    cudaFree(d_wr); cudaFree(d_wrec); cudaFree(d_ors); cudaFree(d_ti); cudaFree(d_tq); cudaFree(d_tw);
    cudaFree(d_qu); cudaFree(d_qi); cudaFree(d_qo); cudaFree(d_gc); cudaFree(d_gt); cudaFree(d_gl); cudaFree(d_ot);
    cudaFree(d_gp); cudaFree(d_mc); cudaFree(d_hd); cudaFree(d_hs); cudaFree(d_hm); cudaFree(d_hu); cudaFree(d_hwl); cudaFree(d_hud);
    cudaStreamDestroy(st);
    return 0;
}

int main(int argc, char** argv) {
    if (argc < 2) return 5;
    if (std::strcmp(argv[1], "stream_big") == 0) return cmd_stream_big(std::atoi(argv[2]), std::atoi(argv[3]), std::atoi(argv[4]), std::atoi(argv[5]));
    if (std::strcmp(argv[1], "fp8_ldlq_int4") == 0) return cmd_fp8_ldlq_int4(argv[2], std::atoi(argv[3]), std::atoi(argv[4]), std::atoi(argv[5]));
    if (std::strcmp(argv[1], "fwht_fitq2_ols") == 0) {
        return cmd_fwht_fitq2_ols(argv[2], std::atoi(argv[3]), std::atoi(argv[4]), std::atoi(argv[5]), argv[6], std::atoi(argv[7]),
            std::atoi(argv[8]), std::atoi(argv[9]), std::atoi(argv[10]), std::atoi(argv[11]), std::atoi(argv[12]), std::atoi(argv[13]),
            std::atoi(argv[14]), std::atoi(argv[15]), std::atoi(argv[16]), std::atoi(argv[17]), static_cast<float>(std::atof(argv[18])), std::atoi(argv[19]));
    }
    return 6;
}
"""

_BASIS_WRAP = r"""
extern "C" __global__ __launch_bounds__(128) void k_basis_fwht128_wrap(
    const float* in_slab, const float* signs, float* out_slab, int row_offset, int slab_rows, int k_cols, int is_inverse
) { gpu_triage_cg::basis_fwht128_slab_impl<128>(in_slab, signs, out_slab, row_offset, slab_rows, k_cols, is_inverse); }
"""

_ENC_WRAP = r"""
extern "C" void launch_enc_nvfp4(const float* src, uint32_t* dst, float ts, int u46, uint32_t* wins, int ro, int sr, int kc, cudaStream_t st) {
    gpu_triage_cg::k_quant_encode_nvfp4<128><<<sr, 128, 0, st>>>(src, dst, ts, u46, wins, ro, sr, kc);
}
extern "C" void launch_enc_shq(const float* src, uint32_t* dst, float* rc, float ts, int u46, int mir, int ro, int sr, int kc, cudaStream_t st) {
    gpu_triage_cg::k_quant_encode_shq<128><<<sr, 128, 0, st>>>(src, dst, rc, ts, u46, mir, ro, sr, kc);
}
extern "C" void launch_enc_int4_g128(const float* src, uint32_t* dst, float* sc, float* zp, int asym, int pres, int ro, int sr, int kc, cudaStream_t st) {
    gpu_triage_cg::k_quant_encode_int4_g128<128><<<sr, 128, 0, st>>>(src, dst, sc, zp, asym, pres, ro, sr, kc);
}
"""

_STATS_WRAP_P1 = r"""
extern "C" __global__ __launch_bounds__(128) void k_stats_p1_wrap(
    const float* ref_slab, float* row_amax, gpu_triage_cg::RequantPass1Stats* out_stats, int row_offset, int slab_rows, int k_cols
) { gpu_triage_cg::requant_stats_pass1_amax_impl<128>(ref_slab, row_amax, out_stats, row_offset, slab_rows, k_cols); }
"""

_STATS_WRAP_EV = r"""
extern "C" __global__ __launch_bounds__(128) void k_stats_ev_wrap(
    const float* ref_slab, const float* quant_slab, const float* imatrix_diag, const float* row_tr,
    gpu_triage_cg::RequantStatsAccum* accum, float* tail_buf, unsigned int tail_cap, float tail_thresh, int row_offset, int slab_rows, int k_cols
) { gpu_triage_cg::requant_stats_eval_slab_impl<128>(ref_slab, quant_slab, imatrix_diag, row_tr, accum, tail_buf, tail_cap, tail_thresh, row_offset, slab_rows, k_cols); }
"""

_RUST_LINEAR_DRIVER = r"""
extern crate cg_ffi;
use std::ffi::{CString, c_char, c_void};
use std::{fs, path::Path};

unsafe extern "C" {
    fn dlopen(filename: *const c_char, flags: i32) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> i32;
}
type FnOpen = unsafe extern "C" fn(i32, *const c_char, *const c_char, *mut *mut c_void) -> i32;
type FnClose = unsafe extern "C" fn(*mut c_void);
type FnAlloc = unsafe extern "C" fn(*mut c_void, u64, *mut u64) -> i32;
type FnFree = unsafe extern "C" fn(*mut c_void, u64) -> i32;
type FnZero = unsafe extern "C" fn(*mut c_void, u64, u64) -> i32;
type FnH2d = unsafe extern "C" fn(*mut c_void, u64, *const c_void, u64) -> i32;
type FnD2h = unsafe extern "C" fn(*mut c_void, *mut c_void, u64, u64) -> i32;
type FnSc = unsafe extern "C" fn(*mut c_void, *mut *mut c_void) -> i32;
type FnSd = unsafe extern "C" fn(*mut c_void, *mut c_void) -> i32;

unsafe fn sym<T: Copy>(h: *mut c_void, name: &'static [u8]) -> T {
    let p = unsafe { dlsym(h, name.as_ptr().cast::<c_char>()) };
    assert!(!p.is_null(), "missing symbol");
    unsafe { core::mem::transmute_copy::<*mut c_void, T>(&p) }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    assert_eq!(a.len(), 15);
    let lib = cg_ffi::CgCodecLib::open(Path::new(&a[1])).expect("open");
    let (c_lib, c_bdir) = (CString::new(a[1].as_str()).unwrap(), CString::new(a[2].as_str()).unwrap());
    let (codec_name, m_dim, n_dim, k_dim) = (&a[3], a[4].parse::<i32>().unwrap(), a[5].parse::<i32>().unwrap(), a[6].parse::<i32>().unwrap());
    let (x_b, sa_b, xs_b, w_b, ws_b) = (fs::read(&a[7]).unwrap(), fs::read(&a[8]).unwrap(), fs::read(&a[9]).unwrap(), fs::read(&a[10]).unwrap(), fs::read(&a[11]).unwrap());
    let aux_b = if a[12] == "-" { Vec::new() } else { fs::read(&a[12]).unwrap() };
    let cid = lib.codec_from_name(codec_name).expect("codec_from_name");
    let is_fq = codec_name.starts_with("fq");
    let basis_id = if is_fq { cg_ffi::CG_BASIS_FWHT_128 } else { cg_ffi::CG_BASIS_NONE };
    let layout_id = if is_fq { cg_ffi::CG_LAYOUT_TILE_16X16 } else { cg_ffi::CG_LAYOUT_FLAT_K16B };
    let raw = unsafe { dlopen(c_lib.as_ptr(), 2) };
    assert!(!raw.is_null());
    let (rt_open, rt_close): (FnOpen, FnClose) = unsafe { (sym(raw, b"cg_runtime_open\0"), sym(raw, b"cg_runtime_close\0")) };
    let (rt_alloc, rt_free, rt_zero): (FnAlloc, FnFree, FnZero) = unsafe { (sym(raw, b"cg_runtime_alloc\0"), sym(raw, b"cg_runtime_free\0"), sym(raw, b"cg_runtime_memset_zero\0")) };
    let (rt_h2d, rt_d2h): (FnH2d, FnD2h) = unsafe { (sym(raw, b"cg_runtime_memcpy_h2d\0"), sym(raw, b"cg_runtime_memcpy_d2h\0")) };
    let (rt_sc, rt_sd, rt_sync): (FnSc, FnSd, FnSd) = unsafe { (sym(raw, b"cg_runtime_stream_create\0"), sym(raw, b"cg_runtime_stream_destroy\0"), sym(raw, b"cg_runtime_stream_sync\0")) };
    let (mut ctx, mut stream) = (core::ptr::null_mut(), core::ptr::null_mut());
    unsafe { assert_eq!(rt_open(0, c_bdir.as_ptr(), core::ptr::null(), &mut ctx), 0); assert_eq!(rt_sc(ctx, &mut stream), 0); }
    let (y_qb, y_sb) = ((m_dim * n_dim) as usize, (m_dim * (n_dim / 128) * 2) as usize);
    let (mut dx, mut dsa, mut dxs, mut dw, mut dws, mut daux, mut dy, mut dys) = (0u64, 0u64, 0u64, 0u64, 0u64, 0u64, 0u64, 0u64);
    unsafe {
        for (p, b) in [(&mut dx, &x_b), (&mut dsa, &sa_b), (&mut dxs, &xs_b), (&mut dw, &w_b), (&mut dws, &ws_b)] {
            assert_eq!(rt_alloc(ctx, b.len() as u64, p), 0); assert_eq!(rt_h2d(ctx, *p, b.as_ptr().cast(), b.len() as u64), 0);
        }
        if !aux_b.is_empty() { assert_eq!(rt_alloc(ctx, aux_b.len() as u64, &mut daux), 0); assert_eq!(rt_h2d(ctx, daux, aux_b.as_ptr().cast(), aux_b.len() as u64), 0); }
        assert_eq!(rt_alloc(ctx, y_qb as u64, &mut dy), 0); assert_eq!(rt_alloc(ctx, y_sb as u64, &mut dys), 0);
        assert_eq!(rt_zero(ctx, dy, y_qb as u64), 0); assert_eq!(rt_zero(ctx, dys, y_sb as u64), 0);
    }
    let x = cg_ffi::CgActDesc { struct_size: core::mem::size_of::<cg_ffi::CgActDesc>() as u32, abi_version: cg_ffi::CG_CODEC_ABI_VERSION, dtype_id: cg_ffi::CG_DTYPE_I8_ROW_F32, basis_id, m_tokens: m_dim, dim: k_dim, data_ptr: dx, scales_ptr: dsa, row_sum_ptr: dxs, ..Default::default() };
    let mut w = cg_ffi::CgWeightDesc::new(cid, n_dim, k_dim);
    w.basis_id = basis_id; w.layout_id = layout_id; w.data_ptr = dw; w.scales_ptr = dws; w.aux_ptr = daux;
    let mut y = cg_ffi::CgActDesc { struct_size: core::mem::size_of::<cg_ffi::CgActDesc>() as u32, abi_version: cg_ffi::CG_CODEC_ABI_VERSION, dtype_id: cg_ffi::CG_DTYPE_I8_UE8M7, m_tokens: m_dim, dim: n_dim, data_ptr: dy, scales_ptr: dys, ..Default::default() };
    let opts = cg_ffi::CgLinearOpts { struct_size: core::mem::size_of::<cg_ffi::CgLinearOpts>() as u32, abi_version: cg_ffi::CG_CODEC_ABI_VERSION, mix_scale: 1.0, ..Default::default() };
    lib.linear_exec(ctx, &x, &w, None, &mut y, 0, 0, Some(&opts), stream).expect("rust linear_exec");
    let (mut yq, mut ys) = (vec![0u8; y_qb], vec![0u8; y_sb]);
    unsafe {
        assert_eq!(rt_sync(ctx, stream), 0);
        assert_eq!(rt_d2h(ctx, yq.as_mut_ptr().cast(), dy, y_qb as u64), 0);
        assert_eq!(rt_d2h(ctx, ys.as_mut_ptr().cast(), dys, y_sb as u64), 0);
        for p in [dx, dsa, dxs, dw, dws, daux, dy, dys] { if p != 0 { let _ = rt_free(ctx, p); } }
        let _ = rt_sd(ctx, stream); rt_close(ctx); let _ = dlclose(raw);
    }
    fs::write(&a[13], &yq).unwrap(); fs::write(&a[14], &ys).unwrap();
    println!("RUST_LINEAR_OK");
}
"""


def _sm64(state: int) -> tuple[int, int]:
    state = (state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = ((state ^ (state >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return state, (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF


def _g_f(state: int) -> tuple[int, float]:
    acc = 0.0
    for _ in range(6):
        state, u = _sm64(state)
        acc += ((u & 0xFFFFFF) / 16777216.0) * 2.0 - 1.0
    return state, acc * 0.70710678


def _ue8m7_to_f32(v: int) -> float:
    return struct.unpack("<f", struct.pack("<I", (v & 0xFFFF) << 16))[0]


def _f32_to_e4m3_byte(val: float) -> int:
    sign, a, best_c, best_d = (0x80 if val < 0.0 else 0x00), min(abs(val), 448.0), 0, min(abs(val), 448.0)
    for c in range(1, 127):
        e, m = (c >> 3) & 0xF, c & 7
        dec = math.ldexp(float(m), -9) if e == 0 else math.ldexp(1.0 + m * 0.125, e - 7)
        d = abs(a - dec)
        if d < best_d:
            best_d, best_c = d, c
    return sign | best_c


def _fwht128_block(vals: list[float]) -> list[float]:
    buf, step = list(vals), 1
    while step < 128:
        for i in range(0, 128, step * 2):
            for j in range(step):
                buf[i + j], buf[i + j + step] = buf[i + j] + buf[i + j + step], buf[i + j] - buf[i + j + step]
        step *= 2
    inv = 1.0 / math.sqrt(128.0)
    return [v * inv for v in buf]


def _cosine_metrics(got: list[float], ref: list[float]) -> tuple[float, float, float]:
    def _cos(a: list[float], b: list[float]) -> float:
        na, nb = sum(x * x for x in a), sum(y * y for y in b)
        return sum(x * y for x, y in zip(a, b, strict=True)) / math.sqrt(na * nb) if na > 0.0 and nb > 0.0 else 0.0

    mid = len(ref) // 2
    denom = max(math.sqrt(sum(v * v for v in ref) / max(1, len(ref))), 1e-6)
    ratios = sorted(abs(g - r) / denom for g, r in zip(got, ref, strict=True))
    return _cos(got, ref), (abs(_cos(ref[:mid], ref[mid:])) if mid > 0 else 0.0), ratios[min(len(ratios) - 1, int(0.999 * len(ratios)))]


def _stats_summary(raw: dict[str, Any]) -> dict[str, float]:
    fin = finalize_requant_stats_host(dict(raw))
    return {k: float(fin[k]) for k in ("sqnr_db", "cos_sim", "cos_noise_floor", "hessian_err", "tail_p999_ratio", "frac_broken_gt1", "saddle_j")}


def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_activations_i8(seed: int, m_dim: int, k_dim: int) -> dict[str, Any]:
    rng, x_vals, sa_vals, xs_vals = seed, [], [], []
    for m in range(m_dim):
        sa_vals.append(0.05 + 0.01 * (m & 3))
        s = 0
        for _ in range(k_dim):
            rng, u = _sm64(rng)
            v = (u % 21) - 10
            x_vals.append(v)
            s += v
        xs_vals.append(s)
    return {
        "x_bytes": struct.pack(f"<{len(x_vals)}b", *x_vals),
        "sa_bytes": struct.pack(f"<{len(sa_vals)}f", *sa_vals),
        "xs_bytes": struct.pack(f"<{len(xs_vals)}i", *xs_vals),
        "x_vals": x_vals,
        "sa_vals": sa_vals,
    }


class StreamingRequantTwoStreamE2eTests(unittest.TestCase):
    _tmp: tempfile.TemporaryDirectory[str] | None = None
    _work: Path | None = None
    _bdir: Path | None = None
    _lib_path: Path | None = None
    _drv_exe: Path | None = None
    _rs_exe: Path | None = None
    _fq_descs: dict[str, dict[str, Any]] | None = None
    _manifest: dict[str, Any] | None = None

    @classmethod
    def setUpClass(cls) -> None:
        dev = probe_live_cuda_device()
        if dev is None or int(dev.get("sm_num") or 0) < 89:
            raise AssertionError(f"Expected live sm_89+ RTX 4060 Ti, got {dev!r}")
        if not shutil.which("nvcc") or not shutil.which("rustc"):
            raise AssertionError("Expected nvcc and rustc in PATH")
        cls._tmp = tempfile.TemporaryDirectory(prefix="cg_r84c_")
        work = Path(cls._tmp.name)
        cls._work, cls._fq_descs = work, load_fitq2_descriptors()

        bdir = work / "bundle"
        emit_multirung_bundle(
            out_dir=bdir, rungs="r2_ampere,r2b_ada", profile="llm_dense",
            weight_quants=["fq0p5", "fq2", "fq3", "int4_g128"], variants="regime", emit_py_demo=True, verify=True,
        )
        bld = build_bundle(bdir, rungs="r2b_ada", build_runtime=True, prefer_docker_modern=False, timeout_secs=240)
        if not bld.get("passed"):
            raise AssertionError(f"build_bundle failed: {bld}")
        ver = verify_bundle(bdir, strict=True, check_fatbins=True, target_rung="r2b_ada")
        if not ver.get("passed"):
            raise AssertionError(f"verify_bundle failed: {ver}")
        rt_candidates = list(bdir.rglob("libcg_runtime.so"))
        if not rt_candidates:
            raise AssertionError(f"libcg_runtime.so not found under {bdir}")
        cls._bdir, cls._lib_path = bdir, rt_candidates[0]
        cls._manifest = json.loads((bdir / "bundle_manifest.json").read_text(encoding="utf-8"))

        rs_path, rlib, rs_drv, rs_exe = bdir / "bindings" / "rust" / "cg_ffi.rs", work / "libcg_ffi.rlib", work / "rs_lin_drv.rs", work / "rs_lin_drv"
        rs_drv.write_text(_RUST_LINEAR_DRIVER, encoding="utf-8")
        for cmd, tag in (
            (["rustc", "--edition", "2024", "--crate-type", "lib", "--deny", "warnings", str(rs_path), "-o", str(rlib)], "rlib"),
            (["rustc", "--edition", "2024", "--deny", "warnings", "--extern", f"cg_ffi={rlib}", str(rs_drv), "-o", str(rs_exe)], "drv"),
        ):
            r = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if r.returncode != 0:
                raise AssertionError(f"rustc {tag} failed:\n{r.stderr}")
        cls._rs_exe = rs_exe

        cu_dir = work / "cu"
        cu_dir.mkdir()
        sources: list[Path] = []
        dq_cu = cu_dir / "dq_fp8.cu"
        if not run_codegen(op="dequant_tile", quant="fp8_e4m3_b128", sm="sm_89", out_path=dq_cu, verify=False).get("passed"):
            raise AssertionError("dequant_tile codegen failed")
        sources.append(dq_cu)
        for m in ("hessian_prep", "chol_inv", "step_tile16"):
            mp = cu_dir / f"ldlq_{m}.cu"
            if not run_codegen(op="block_ldlq", quant=m, sm="sm_89", out_path=mp, verify=False).get("passed"):
                raise AssertionError(f"block_ldlq {m} codegen failed")
            sources.append(mp)

        repack_txt = (SKILL_DIR / "templates" / "backends" / "cuda" / "skel_repack.cuh").read_text(encoding="utf-8")
        tca_parts = []
        for tag in ("repack_tca_tbe_common", "repack_tca_tbe_bf16"):
            m = re.search(rf"// @section:begin {tag}\n(.*?)// @section:end {tag}", repack_txt, re.DOTALL)
            if m is None:
                raise AssertionError(f"Missing @section {tag}")
            tca_parts.append(m.group(0))
        (cu_dir / "tca_bf16_sec.cuh").write_text("\n\n".join(tca_parts), encoding="utf-8")

        for name, body in {
            "basis_fwht.cu": render_basis_xform_cu(mode="fwht128", block_threads=128) + "\n" + _BASIS_WRAP,
            "svd_keeper.cu": render_svd_keeper_cu(mode="all", block_threads=128),
            "stats_p1.cu": render_requant_stats_cu(block_threads=128, pass_mode="pass1") + "\n" + _STATS_WRAP_P1,
            "stats_ev.cu": render_requant_stats_cu(block_threads=128, pass_mode="eval") + "\n" + _STATS_WRAP_EV,
            "enc_scalar.cu": render_encode_scalar_cu(mode="all", block_threads=128) + "\n" + _ENC_WRAP,
            "trellis_dp.cu": render_trellis_encode_cu(section="all"),
            "driver.cu": _DRIVER_CU,
        }.items():
            p = cu_dir / name
            p.write_text(body, encoding="utf-8")
            sources.append(p)

        inc_dir, arch_flags, objs = SKILL_DIR / "templates" / "backends" / "cuda", nvcc_arch_flags("sm_89"), []
        for src in sources:
            obj = cu_dir / f"{src.stem}.o"
            c = subprocess.run(["nvcc", "-O2", "-std=c++17", *arch_flags, f"-I{inc_dir}", "-c", str(src), "-o", str(obj)], capture_output=True, text=True, check=False)
            if c.returncode != 0:
                raise AssertionError(f"nvcc failed for {src.name}:\n{c.stderr}\n{c.stdout}")
            objs.append(str(obj))
        drv_exe = work / "requant_e2e_drv"
        lnk = subprocess.run(["nvcc", "-O2", *arch_flags, *objs, "-o", str(drv_exe)], capture_output=True, text=True, check=False)
        if lnk.returncode != 0:
            raise AssertionError(f"nvcc link failed:\n{lnk.stderr}\n{lnk.stdout}")
        cls._drv_exe = drv_exe

    @classmethod
    def tearDownClass(cls) -> None:
        if cls._tmp is not None:
            cls._tmp.cleanup()
            cls._tmp = None

    def _run_py_and_rust_linear_parity(
        self, *, codec_name: str, m_dim: int, n_dim: int, k_dim: int,
        w_path: Path, ws_path: Path, aux_path: Path | None, w_ref: list[float], is_fq: bool, min_cos: float = 0.99,
    ) -> tuple[float, float, float]:
        assert self._bdir and self._lib_path and self._rs_exe and self._manifest and self._work
        py_dir = str(self._bdir / "bindings" / "python")
        if py_dir not in sys.path:
            sys.path.insert(0, py_dir)
        codec_mod = _load_module(self._bdir / "bindings" / "python" / "cg_codec_ffi.py", f"cg_codec_ffi_{codec_name}_{m_dim}")
        ffi_mod = _load_module(self._bdir / "bindings" / "python" / "cg_ffi.py", f"cg_ffi_{codec_name}_{m_dim}")
        act = _make_activations_i8(0xD1B54A32 ^ (m_dim << 4) ^ n_dim, m_dim, k_dim)
        x_b, sa_b, xs_b = self._work / f"x_{codec_name}_{m_dim}.bin", self._work / f"sa_{codec_name}_{m_dim}.bin", self._work / f"xs_{codec_name}_{m_dim}.bin"
        yr_b, ysr_b = self._work / f"yrs_{codec_name}_{m_dim}.bin", self._work / f"ysrs_{codec_name}_{m_dim}.bin"
        x_b.write_bytes(act["x_bytes"])
        sa_b.write_bytes(act["sa_bytes"])
        xs_b.write_bytes(act["xs_bytes"])

        role_name = str(self._manifest["codec_dispatch_table"][codec_name]["decode_role" if m_dim == 1 else "prefill_role"])
        apply_fwht_out = bool(self._manifest["roles_spec"][role_name].get("hadamard_producer", False))
        ref_f: list[float] = []
        for m in range(m_dim):
            xr = act["x_vals"][m * k_dim : (m + 1) * k_dim]
            row = [sum(a * b for a, b in zip(xr, w_ref[n * k_dim : (n + 1) * k_dim], strict=True)) * act["sa_vals"][m] for n in range(n_dim)]
            if apply_fwht_out:
                for blk in range(0, n_dim, 128):
                    row[blk : blk + 128] = _fwht128_block(row[blk : blk + 128])
            ref_f.extend(row)

        rs_run = subprocess.run(
            [str(self._rs_exe), str(self._lib_path), str(self._bdir), codec_name, str(m_dim), str(n_dim), str(k_dim),
             str(x_b), str(sa_b), str(xs_b), str(w_path), str(ws_path), str(aux_path) if aux_path else "-", str(yr_b), str(ysr_b)],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(rs_run.returncode, 0, rs_run.stderr + rs_run.stdout)
        self.assertIn("RUST_LINEAR_OK", rs_run.stdout)
        n_g_out = n_dim // 128
        rs_yq, rs_ys = struct.unpack(f"<{m_dim * n_dim}b", yr_b.read_bytes()), struct.unpack(f"<{m_dim * n_g_out}H", ysr_b.read_bytes())
        rs_got = [rs_yq[m * n_dim + n] * _ue8m7_to_f32(rs_ys[m * n_g_out + (n // 128)]) for m in range(m_dim) for n in range(n_dim)]

        basis_id = int(codec_mod.CG_BASIS_FWHT_128 if is_fq else codec_mod.CG_BASIS_NONE)
        layout_id = int(codec_mod.CG_LAYOUT_TILE_16X16 if is_fq else codec_mod.CG_LAYOUT_FLAT_K16B)
        w_bytes, ws_bytes, aux_bytes = w_path.read_bytes(), ws_path.read_bytes(), (aux_path.read_bytes() if aux_path else b"")
        with ffi_mod.CgRuntime(self._lib_path, self._bdir) as rt:
            lib = rt._lib
            cid = int(lib.cg_codec_from_name(codec_name.encode("ascii")))
            self.assertGreaterEqual(cid, 1)
            st = rt.stream_create()
            ptrs = [rt.alloc(len(act["x_bytes"])), rt.alloc(len(act["sa_bytes"])), rt.alloc(len(act["xs_bytes"])),
                    rt.alloc(len(w_bytes)), rt.alloc(len(ws_bytes)), (rt.alloc(len(aux_bytes)) if aux_bytes else 0),
                    rt.alloc(m_dim * n_dim), rt.alloc(m_dim * n_g_out * 2)]
            try:
                for p, b in zip(ptrs[:5], (act["x_bytes"], act["sa_bytes"], act["xs_bytes"], w_bytes, ws_bytes), strict=True):
                    rt.h2d(p, b)
                if ptrs[5]:
                    rt.h2d(ptrs[5], aux_bytes)
                rt.memset_zero(ptrs[6], m_dim * n_dim)
                rt.memset_zero(ptrs[7], m_dim * n_g_out * 2)
                xd = codec_mod.CgActDesc(struct_size=ctypes.sizeof(codec_mod.CgActDesc), abi_version=codec_mod.CG_CODEC_ABI_VERSION, dtype_id=codec_mod.CG_DTYPE_I8_ROW_F32, basis_id=basis_id, m_tokens=m_dim, dim=k_dim, data_ptr=ptrs[0], scales_ptr=ptrs[1], row_sum_ptr=ptrs[2])
                wd = codec_mod.CgWeightDesc(struct_size=ctypes.sizeof(codec_mod.CgWeightDesc), abi_version=codec_mod.CG_CODEC_ABI_VERSION, codec_id=cid, layout_id=layout_id, basis_id=basis_id, n_rows=n_dim, k_cols=k_dim, data_ptr=ptrs[3], scales_ptr=ptrs[4], aux_ptr=ptrs[5])
                yd = codec_mod.CgActDesc(struct_size=ctypes.sizeof(codec_mod.CgActDesc), abi_version=codec_mod.CG_CODEC_ABI_VERSION, dtype_id=codec_mod.CG_DTYPE_I8_UE8M7, m_tokens=m_dim, dim=n_dim, data_ptr=ptrs[6], scales_ptr=ptrs[7])
                opts = codec_mod.CgLinearOpts(struct_size=ctypes.sizeof(codec_mod.CgLinearOpts), abi_version=codec_mod.CG_CODEC_ABI_VERSION, mix_scale=1.0)
                rc = lib.cg_linear_exec(rt._ctx, ctypes.byref(xd), ctypes.byref(wd), None, ctypes.byref(yd), 0, 0, ctypes.byref(opts), ctypes.c_void_p(st))
                self.assertEqual(rc, 0, f"{codec_name} M={m_dim} err={rt.last_error_str()}")
                rt.sync(st)
                py_yq_b, py_ys_b = rt.d2h(ptrs[6], m_dim * n_dim), rt.d2h(ptrs[7], m_dim * n_g_out * 2)
            finally:
                for p in ptrs:
                    if p:
                        rt.free(p)
                rt.stream_destroy(st)

        self.assertEqual((py_yq_b, py_ys_b), (yr_b.read_bytes(), ysr_b.read_bytes()), f"Rust vs Python diff {codec_name} M={m_dim}")
        cos_v, floor_v, tail_p999 = _cosine_metrics(rs_got, ref_f)
        self.assertGreaterEqual(cos_v, min_cos, f"{codec_name} M={m_dim} cos={cos_v:.6f}")
        self.assertGreater(cos_v, floor_v, f"{codec_name} M={m_dim} cos <= floor")
        self.assertLess(tail_p999, 0.25, f"{codec_name} M={m_dim} tail_p999={tail_p999:.6f}")
        return cos_v, floor_v, tail_p999

    def test_01_two_stream_8192x4096_tca_tbe_svd_and_nvfp4_shq(self) -> None:
        assert self._drv_exe is not None
        r = subprocess.run([str(self._drv_exe), "stream_big", "8192", "4096", "512", "0"], capture_output=True, text=True, check=False, timeout=180)
        self.assertEqual(r.returncode, 0, r.stderr + r.stdout)
        d = json.loads(r.stdout.strip().splitlines()[-1])
        self.assertEqual((d["n_rows"], d["k_cols"], d["slab_rows"], d["n_slabs"], d["total_elems"]), (8192, 4096, 512, 16, 33554432))
        self.assertEqual(d["bf16_bit_flips"], 0)
        self.assertLess(d["bf16_ratio"], 0.90)
        self.assertLess(d["svd_res_norm2"], d["svd_w_norm2"] * 0.95)
        self.assertLess(d["svd_g_max_diff"], 1e-5)
        self.assertGreater(d["global_amax"], 0.0)
        s66, s46, sshq = _stats_summary(d["stats_nv4_66"]), _stats_summary(d["stats_nv4_46"]), _stats_summary(d["stats_shq_46"])
        self.assertGreater(d["nv4_4over6_wins"], 0)
        self.assertGreater(s46["sqnr_db"], s66["sqnr_db"])
        self.assertLessEqual(s46["tail_p999_ratio"], s66["tail_p999_ratio"])
        self.assertGreater(sshq["sqnr_db"], s46["sqnr_db"])
        self.assertLess(sshq["tail_p999_ratio"], s46["tail_p999_ratio"])
        self.assertGreater(sshq["cos_sim"], sshq["cos_noise_floor"])
        self.assertEqual((d["nv4_slab_diff"], d["shq_slab_diff"]), (0, 0))
        print(f"[8192x4096 2-stream] bf16_flips={d['bf16_bit_flips']} ratio={d['bf16_ratio']:.4f} svd_red={d['svd_res_norm2']/d['svd_w_norm2']:.4f} "
              f"svd_diff={d['svd_g_max_diff']:.2e} amax={d['global_amax']:.3f} nv4_66={s66['sqnr_db']:.2f}dB(t={s66['tail_p999_ratio']:.3f}) "
              f"nv4_46={s46['sqnr_db']:.2f}dB(t={s46['tail_p999_ratio']:.3f}) shq_46={sshq['sqnr_db']:.2f}dB(t={sshq['tail_p999_ratio']:.3f}) wins={d['nv4_4over6_wins']}")

    def test_02_fp8_ldlq_gptaq_foem_int4_g128_and_linear_exec_rust_py(self) -> None:
        assert self._drv_exe is not None and self._work is not None
        n_rows, k_cols, slab_rows = 1024, 256, 512
        n_grp, sub = k_cols // 128, self._work / "p4"
        sub.mkdir(exist_ok=True)
        rng, factors = 0x13579BDF2468ACE0, []
        for _ in range(16):
            row_f = []
            for c in range(k_cols):
                rng, v = _g_f(rng)
                row_f.append(v * (1.8 if (c % 8 == 0) else 0.4))
            factors.append(row_f)

        def _gen_x(cnt: int) -> list[list[float]]:
            nonlocal rng
            rows = []
            for _ in range(cnt):
                coeffs = []
                for _ in range(16):
                    rng, g = _g_f(rng)
                    coeffs.append(g)
                r = []
                for c in range(k_cols):
                    rng, nz = _g_f(rng)
                    r.append(nz * 0.15 + sum(coeffs[t] * factors[t][c] for t in range(16)))
                rows.append(r)
            return rows

        x_cal, x_val = _gen_x(256), _gen_x(128)
        fp8_w, fp8_sc, row_sc = bytearray(n_rows * k_cols), [], []
        for r in range(n_rows):
            row_vals = []
            for g in range(n_grp):
                sc = 0.02 + 0.005 * ((r + g) & 3)
                fp8_sc.append(sc)
                for c in range(128):
                    rng, v = _g_f(rng)
                    fv = v * 0.45
                    fp8_w[r * k_cols + g * 128 + c] = _f32_to_e4m3_byte(fv / sc)
                    row_vals.append(fv)
            row_sc.append(max(max(abs(x) for x in row_vals) / 7.0, 1e-4))
        h_mat, inv_m = [0.0] * (k_cols * k_cols), 1.0 / len(x_cal)
        for row in x_cal:
            for i in range(k_cols):
                ri, base = row[i] * inv_m, i * k_cols
                for j in range(k_cols):
                    h_mat[base + j] += ri * row[j]
        (sub / "fp8_w.bin").write_bytes(bytes(fp8_w))
        (sub / "fp8_sc.bin").write_bytes(struct.pack(f"<{len(fp8_sc)}f", *fp8_sc))
        (sub / "H_fp64.bin").write_bytes(struct.pack(f"<{len(h_mat)}d", *h_mat))
        (sub / "dxxt_fp64.bin").write_bytes(struct.pack(f"<{len(h_mat)}d", *(0.35 * v for v in h_mat)))
        (sub / "int4_row_sc.bin").write_bytes(struct.pack(f"<{len(row_sc)}f", *row_sc))

        run = subprocess.run([str(self._drv_exe), "fp8_ldlq_int4", str(sub), str(n_rows), str(k_cols), str(slab_rows)], capture_output=True, text=True, check=False, timeout=180)
        self.assertEqual(run.returncode, 0, run.stderr + run.stdout)
        d = json.loads(run.stdout.strip().splitlines()[-1])
        self.assertEqual(d["chol_status"], 0)
        s_ldlq, s_rtn = _stats_summary(d["stats_ldlq"]), _stats_summary(d["stats_rtn"])
        self.assertGreater(s_ldlq["cos_sim"], s_ldlq["cos_noise_floor"])

        w_deq = struct.unpack(f"<{n_rows * k_cols}f", (sub / "w_fp8_deq.bin").read_bytes())
        w_ldlq = struct.unpack(f"<{n_rows * k_cols}f", (sub / "w_ldlq_f32.bin").read_bytes())
        w_rtn = struct.unpack(f"<{n_rows * k_cols}f", (sub / "w_rtn_f32.bin").read_bytes())
        mse_l, mse_r, ref_acc, el, er = 0.0, 0.0, 0.0, [], []
        for xr in x_val[:64]:
            for r in range(128):
                off = r * k_cols
                yr = sum(xr[c] * w_deq[off + c] for c in range(k_cols))
                dl = abs(sum(xr[c] * w_ldlq[off + c] for c in range(k_cols)) - yr)
                dr = abs(sum(xr[c] * w_rtn[off + c] for c in range(k_cols)) - yr)
                mse_l, mse_r, ref_acc = mse_l + dl * dl, mse_r + dr * dr, ref_acc + yr * yr
                el.append(dl)
                er.append(dr)
        el.sort()
        er.sort()
        denom, i999 = max(math.sqrt(ref_acc / len(el)), 1e-6), min(len(el) - 1, int(0.999 * len(el)))
        tail_l, tail_r = el[i999] / denom, er[i999] / denom
        self.assertLess(mse_l, mse_r)
        self.assertLess(tail_l, tail_r)

        n_lin, wp, wsp, rscp = 128, sub / "int4_w_128.bin", sub / "int4_ws_128.bin", sub / "int4_rsc_128.bin"
        wp.write_bytes((sub / "int4_w_bytes.bin").read_bytes()[: n_lin * n_grp * 64])
        wsp.write_bytes((sub / "int4_ws_f16.bin").read_bytes()[: n_lin * n_grp * 2])
        rscp.write_bytes((sub / "int4_rsc_f16.bin").read_bytes()[: n_lin * 2])
        c1, f1, t1 = self._run_py_and_rust_linear_parity(codec_name="int4_g128", m_dim=1, n_dim=n_lin, k_dim=k_cols, w_path=wp, ws_path=wsp, aux_path=None, w_ref=list(w_ldlq[: n_lin * k_cols]), is_fq=False)
        c16, f16, t16 = self._run_py_and_rust_linear_parity(codec_name="int4_g128", m_dim=16, n_dim=n_lin, k_dim=k_cols, w_path=wp, ws_path=rscp, aux_path=wsp, w_ref=list(w_ldlq[: n_lin * k_cols]), is_fq=False)
        print(f"[FP8->LDLQ+GPTAQ+FOEM->int4_g128] sqnr_ldlq={s_ldlq['sqnr_db']:.2f}dB sqnr_rtn={s_rtn['sqnr_db']:.2f}dB val_mse={mse_l:.4f}<{mse_r:.4f} tail={tail_l:.4f}<{tail_r:.4f} M1_cos={c1:.5f}(fl={f1:.3f},t={t1:.4f}) M16_cos={c16:.5f}(fl={f16:.3f},t={t16:.4f})")

    def test_03_fwht128_ldlq_fitq2_ols_and_linear_exec_rust_py(self) -> None:
        assert self._drv_exe is not None and self._work is not None and self._fq_descs is not None
        n_rows, k_cols, slab_rows, sub = 512, 256, 256, self._work / "p5"
        sub.mkdir(exist_ok=True)
        rng, w_in, init_rs, signs = 0x243F6A8885A308D3, [], [], []
        for _ in range(n_rows):
            row = []
            for _ in range(k_cols):
                rng, g = _g_f(rng)
                row.append(g * 0.45)
            w_in.extend(row)
            init_rs.append(max(math.sqrt(sum(v * v for v in row) / k_cols) * 1.35, 1e-3))
        for _ in range(k_cols):
            rng, u = _sm64(rng)
            signs.append(1.0 if (u & 1) == 0 else -1.0)
        diag = [0.5 + 0.05 * (c & 15) for c in range(k_cols)]
        (sub / "fitq2_w_in.bin").write_bytes(struct.pack(f"<{len(w_in)}f", *w_in))
        (sub / "fwht_signs.bin").write_bytes(struct.pack(f"<{len(signs)}f", *signs))
        (sub / "fitq2_init_rs.bin").write_bytes(struct.pack(f"<{len(init_rs)}f", *init_rs))
        (sub / "fitq2_diag.bin").write_bytes(struct.pack(f"<{len(diag)}f", *diag))

        sqnr_by_codec, n_lin, n_tn_lin, n_tk = {}, 128, 8, k_cols // 16
        for tag in ("fq0p5", "fq2", "fq3"):
            desc = self._fq_descs[tag]
            run = subprocess.run(
                [str(self._drv_exe), "fwht_fitq2_ols", str(sub), str(n_rows), str(k_cols), str(slab_rows), tag, "8",
                 str(desc["fam"]), str(desc["vec"]), str(desc["bits_l"]), str(desc["ksc"]), str(desc["wc"]), str(desc["wf"]),
                 str(desc["fb"]), str(desc["sc"]), str(desc["dl"]), str(desc["c256"]), f"{desc['unit']:.12g}", str(desc["max_c"])],
                capture_output=True, text=True, check=False, timeout=180,
            )
            self.assertEqual(run.returncode, 0, run.stderr + run.stdout)
            d = json.loads(run.stdout.strip().splitlines()[-1])
            self.assertLess(d["fwht_inv_err"], 1e-5)
            si, so = _stats_summary(d["stats_init"]), _stats_summary(d["stats_ols"])
            self.assertGreater(so["sqnr_db"], si["sqnr_db"])
            self.assertLessEqual(so["tail_p999_ratio"], si["tail_p999_ratio"])
            self.assertGreater(so["cos_sim"], so["cos_noise_floor"])
            sqnr_by_codec[tag] = so["sqnr_db"]

            # Verify FWHT-128 orthogonality: W_rot @ FWHT_128(S * x) == W_in @ x in FP64
            w_rot_all = struct.unpack(f"<{n_rows * k_cols}f", (sub / f"{tag}_w_rot_f32.bin").read_bytes())
            x_pr = [float(((i * 37) % 19) - 9) * 0.1 for i in range(k_cols)]
            sx_pr = [signs[i] * x_pr[i] for i in range(k_cols)]
            x_rot_pr = [v for blk in range(0, k_cols, 128) for v in _fwht128_block(sx_pr[blk : blk + 128])]
            y_orig, y_rot = sum(w_in[i] * x_pr[i] for i in range(k_cols)), sum(w_rot_all[i] * x_rot_pr[i] for i in range(k_cols))
            self.assertLess(abs(y_orig - y_rot), 1e-4 * max(1.0, abs(y_orig)))

            tw = int(desc["wc"]) + int(desc["wf"])
            t128, r128 = sub / f"{tag}_tiles_128.bin", sub / f"{tag}_rs_128.bin"
            t128.write_bytes((sub / f"{tag}_tiles.bin").read_bytes()[: n_tn_lin * n_tk * tw * 4])
            r128.write_bytes((sub / f"{tag}_ols_rs.bin").read_bytes()[: n_lin * 4])
            q_rot_all = struct.unpack(f"<{n_rows * k_cols}f", (sub / f"{tag}_q_rot_f32.bin").read_bytes())
            c1, f1, t1 = self._run_py_and_rust_linear_parity(codec_name=tag, m_dim=1, n_dim=n_lin, k_dim=k_cols, w_path=t128, ws_path=r128, aux_path=None, w_ref=list(q_rot_all[: n_lin * k_cols]), is_fq=True)
            c16, f16, t16 = self._run_py_and_rust_linear_parity(codec_name=tag, m_dim=16, n_dim=n_lin, k_dim=k_cols, w_path=t128, ws_path=r128, aux_path=None, w_ref=list(q_rot_all[: n_lin * k_cols]), is_fq=True)
            print(f"[FWHT-128+LDLQ+FITQ2+OLS {tag}] init={si['sqnr_db']:.2f}dB ols={so['sqnr_db']:.2f}dB fwht_err={d['fwht_inv_err']:.2e} M1_cos={c1:.5f}(fl={f1:.3f},t={t1:.4f}) M16_cos={c16:.5f}(fl={f16:.3f},t={t16:.4f})")

        self.assertGreater(sqnr_by_codec["fq2"], sqnr_by_codec["fq0p5"])
        self.assertGreater(sqnr_by_codec["fq3"], sqnr_by_codec["fq2"])

    def test_04_two_stream_memcheck_and_bitflip_negative(self) -> None:
        assert self._drv_exe is not None
        neg = subprocess.run([str(self._drv_exe), "stream_big", "1024", "512", "512", "1"], capture_output=True, text=True, check=False, timeout=120)
        self.assertEqual(neg.returncode, 0, neg.stderr + neg.stdout)
        nd = json.loads(neg.stdout.strip().splitlines()[-1])
        self.assertGreater(nd["bf16_bit_flips"], 0)
        if not shutil.which("compute-sanitizer"):
            raise AssertionError("Expected compute-sanitizer in PATH")
        cs = subprocess.run(["compute-sanitizer", "--tool", "memcheck", "--error-exitcode", "99", str(self._drv_exe), "stream_big", "1024", "512", "512", "0"], capture_output=True, text=True, check=False, timeout=180)
        self.assertEqual(cs.returncode, 0, f"compute-sanitizer failed:\n{cs.stdout}\n{cs.stderr}")
        self.assertIn("ERROR SUMMARY: 0 errors", cs.stdout + cs.stderr)
        cd = json.loads([ln for ln in cs.stdout.splitlines() if ln.strip().startswith("{")][-1])
        self.assertEqual((cd["bf16_bit_flips"], cd["nv4_slab_diff"], cd["shq_slab_diff"]), (0, 0, 0))
        print(f"[memcheck 2-stream] PASS 0 errors; M1 bitflip caught={nd['bf16_bit_flips']}")


if __name__ == "__main__":
    unittest.main()

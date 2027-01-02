"""Verification, 4x compute-sanitizer, fail-closed, and live RTX 4060 Ti FP64 parity for C2.3 fused decode epilogues."""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SKILL_DIR = Path(__file__).resolve().parents[3]
SCRIPTS_DIR = SKILL_DIR / "scripts"
GPU_DIAG = SCRIPTS_DIR / "gpu_diag.py"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from gpu_diag_lib.codegen_bundle_gate import extract_global_c_abi  # noqa: E402
from gpu_diag_lib.codegen_policy import synthesize_policies  # noqa: E402
from gpu_diag_lib.codegen_tool import run_codegen  # noqa: E402
from gpu_diag_lib.cuda_caps import probe_live_cuda_device  # noqa: E402
from gpu_diag_lib.ptxas_tool import nvcc_arch_flags  # noqa: E402

_GEMV_PARITY_HARNESS = r"""
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cuda_runtime.h>

extern "C" __global__ void @@KNAME@@(
    const uint4* __restrict__ w_q4_u4, const uint16_t* __restrict__ w_scales_f16,
    const uint4* __restrict__ x_q_u4, const float* __restrict__ x_scale_row,
    const uint32_t* __restrict__ res_q_in, const uint16_t* __restrict__ res_scales_in,
    uint32_t* __restrict__ d_out_q, uint16_t* __restrict__ d_out_scales,
    float mix_scale, int n_out, int k_dim
);

static float host_f16_to_f32(uint16_t h) {
    uint32_t s = (uint32_t)(h >> 15) << 31;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x3FFu;
    uint32_t bits = 0u;
    if (e == 0u) {
        if (m == 0u) bits = s;
        else {
            e = 1u;
            while ((m & 0x400u) == 0u) { m <<= 1; --e; }
            m &= 0x3FFu;
            bits = s | ((e + 112u) << 23) | (m << 13);
        }
    } else if (e == 31u) {
        bits = s | 0x7F800000u | (m << 13);
    } else {
        bits = s | ((e + 112u) << 23) | (m << 13);
    }
    float out;
    __builtin_memcpy(&out, &bits, 4);
    return out;
}

static uint16_t host_f32_to_f16(float x) {
    uint32_t b;
    __builtin_memcpy(&b, &x, 4);
    uint16_t s = (uint16_t)((b >> 16) & 0x8000u);
    int e = (int)((b >> 23) & 0xFFu) - 127 + 15;
    uint32_t m = b & 0x007FFFFFu;
    if (e <= 0) return s;
    if (e >= 31) return (uint16_t)(s | 0x7BFFu);
    return (uint16_t)(s | ((uint32_t)e << 10) | (m >> 13));
}

static float host_ue8m7_to_f32(uint16_t bits) {
    uint32_t u = ((uint32_t)bits) << 16;
    float f;
    __builtin_memcpy(&f, &u, 4);
    return f;
}

static uint16_t host_f32_to_ue8m7_ceil(float v) {
    uint32_t u;
    __builtin_memcpy(&u, &v, 4);
    u &= 0x7FFFFFFFu;
    if (u == 0u) return 0u;
    return (uint16_t)((u + 0xFFFFu) >> 16);
}

static double cosine(const std::vector<double>& a, const std::vector<double>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += a[i] * b[i];
        na += a[i] * a[i];
        nb += b[i] * b[i];
    }
    return (na > 0.0 && nb > 0.0) ? (dot / std::sqrt(na * nb)) : 0.0;
}

int main() {
    const int n_out = 256;
    const int k_dim = 1024;
    const int k_b32 = k_dim / 32;
    const int n_g = k_dim / 128;
    const int n_out_g = n_out / 128;

    std::vector<uint4> h_w(n_out * k_b32);
    std::vector<uint16_t> h_ws(n_out * n_g);
    std::vector<int8_t> h_w_ref(n_out * k_dim);
    uint64_t rng = 0x123456789ABCDEF0ULL;
    auto next_u = [&]() -> uint32_t {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        return (uint32_t)(rng >> 32);
    };
    for (int r = 0; r < n_out; ++r) {
        for (int b = 0; b < k_b32; ++b) {
            uint32_t ws[4];
            for (int w = 0; w < 4; ++w) {
                uint32_t word = 0u;
                for (int byte_i = 0; byte_i < 4; ++byte_i) {
                    int lo = (int)(next_u() % 15u) - 7;
                    int hi = (int)(next_u() % 15u) - 7;
                    int idx_lo = b * 32 + w * 4 + byte_i;
                    int idx_hi = b * 32 + 16 + w * 4 + byte_i;
                    h_w_ref[r * k_dim + idx_lo] = (int8_t)lo;
                    h_w_ref[r * k_dim + idx_hi] = (int8_t)hi;
                    uint32_t nib = ((uint32_t)(lo + 8) & 0xFu) | (((uint32_t)(hi + 8) & 0xFu) << 4);
                    word |= (nib << (byte_i * 8));
                }
                ws[w] = word;
            }
            h_w[r * k_b32 + b] = make_uint4(ws[0], ws[1], ws[2], ws[3]);
        }
        for (int g = 0; g < n_g; ++g) {
            float sc = 0.005f + 0.015f * ((float)(next_u() & 0xFFFFu) / 65535.0f);
            h_ws[r * n_g + g] = host_f32_to_f16(sc);
        }
    }

    std::vector<uint4> h_x(k_dim / 16);
    std::vector<int8_t> h_x_ref(k_dim);
    for (int i = 0; i < k_dim / 16; ++i) {
        uint32_t xs[4];
        for (int w = 0; w < 4; ++w) {
            uint32_t word = 0u;
            for (int byte_i = 0; byte_i < 4; ++byte_i) {
                int v = (int)(next_u() % 121u) - 60;
                h_x_ref[i * 16 + w * 4 + byte_i] = (int8_t)v;
                word |= ((uint32_t)(uint8_t)v << (byte_i * 8));
            }
            xs[w] = word;
        }
        h_x[i] = make_uint4(xs[0], xs[1], xs[2], xs[3]);
    }
    float h_xsc = 0.013f;

    std::vector<uint32_t> h_res_q(n_out / 4);
    std::vector<uint16_t> h_res_sc(n_out_g);
    std::vector<double> h_res_ref(n_out);
    for (int g = 0; g < n_out_g; ++g) {
        h_res_sc[g] = host_f32_to_ue8m7_ceil(0.08f + 0.04f * g);
        double rs = (double)host_ue8m7_to_f32(h_res_sc[g]);
        for (int i = 0; i < 32; ++i) {
            uint32_t word = 0u;
            for (int byte_i = 0; byte_i < 4; ++byte_i) {
                int v = (int)(next_u() % 201u) - 100;
                word |= ((uint32_t)(uint8_t)v << (byte_i * 8));
                h_res_ref[g * 128 + i * 4 + byte_i] = (double)v * rs;
            }
            h_res_q[g * 32 + i] = word;
        }
    }

    uint4 *d_w = nullptr, *d_x = nullptr;
    uint16_t *d_ws = nullptr, *d_rsc = nullptr, *d_osc = nullptr;
    float *d_xsc = nullptr;
    uint32_t *d_rq = nullptr, *d_oq = nullptr;
    cudaMalloc(&d_w, h_w.size() * sizeof(uint4));
    cudaMalloc(&d_ws, h_ws.size() * sizeof(uint16_t));
    cudaMalloc(&d_x, h_x.size() * sizeof(uint4));
    cudaMalloc(&d_xsc, sizeof(float));
    cudaMalloc(&d_rq, h_res_q.size() * sizeof(uint32_t));
    cudaMalloc(&d_rsc, h_res_sc.size() * sizeof(uint16_t));
    cudaMalloc(&d_oq, (n_out / 4) * sizeof(uint32_t));
    cudaMalloc(&d_osc, n_out_g * sizeof(uint16_t));

    cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(uint4), cudaMemcpyHostToDevice);
    cudaMemcpy(d_ws, h_ws.data(), h_ws.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(uint4), cudaMemcpyHostToDevice);
    cudaMemcpy(d_xsc, &h_xsc, sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_rq, h_res_q.data(), h_res_q.size() * sizeof(uint32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_rsc, h_res_sc.data(), h_res_sc.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);

    std::vector<uint32_t> h_oq(n_out / 4);
    std::vector<uint16_t> h_osc(n_out_g);

    for (int mode = 0; mode < 2; ++mode) {
        float mix = (mode == 0) ? 0.75f : 0.65f;
        @@KNAME@@<<<n_out_g, @@THREADS@@>>>(
            d_w, d_ws, d_x, d_xsc,
            mode == 0 ? nullptr : d_rq,
            mode == 0 ? nullptr : d_rsc,
            d_oq, d_osc, mix, n_out, k_dim
        );
        cudaError_t err = cudaDeviceSynchronize();
        if (err != cudaSuccess) {
            std::fprintf(stderr, "CUDA error mode=%d: %s\n", mode, cudaGetErrorString(err));
            return 2;
        }
        cudaMemcpy(h_oq.data(), d_oq, h_oq.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_osc.data(), d_osc, h_osc.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost);
        std::vector<double> ref(n_out), got(n_out);
        for (int r = 0; r < n_out; ++r) {
            double acc = 0.0;
            for (int g = 0; g < n_g; ++g) {
                double d_i = 0.0;
                for (int j = 0; j < 128; ++j) {
                    d_i += (double)h_w_ref[r * k_dim + g * 128 + j] * (double)h_x_ref[g * 128 + j];
                }
                acc += d_i * (double)host_f16_to_f32(h_ws[r * n_g + g]);
            }
            ref[r] = acc * (double)h_xsc * (double)mix + ((mode == 0) ? 0.0 : h_res_ref[r]);
            int g_out = r / 128;
            int word = (int)(h_oq[r / 4]);
            int8_t qv = (int8_t)((word >> ((r & 3) * 8)) & 0xFF);
            got[r] = (double)qv * (double)host_ue8m7_to_f32(h_osc[g_out]);
        }
        double c = cosine(ref, got);
        std::printf("MODE_%d_COS=%.8f\n", mode, c);
        if (c < 0.999) {
            std::fprintf(stderr, "FAIL mode=%d cos=%.8f < 0.999\n", mode, c);
            return 1;
        }
    }
    cudaFree(d_w); cudaFree(d_ws); cudaFree(d_x); cudaFree(d_xsc);
    cudaFree(d_rq); cudaFree(d_rsc); cudaFree(d_oq); cudaFree(d_osc);
    return 0;
}
"""

_QQ_PARITY_HARNESS = r"""
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>
#include <cuda_runtime.h>

extern "C" __global__ void @@KNAME@@(
@@IN_DECL@@
    const float4* __restrict__ gamma_q,
    const int32_t* __restrict__ pos,
    uint32_t* __restrict__ q_q,
    uint16_t* __restrict__ q_scales_ue8m7,
    int n_rows, int n_q_heads, int rotary_dim,
    float eps, double neg_two_log2_theta_over_d, uint32_t rad_seed
);

static float host_ue8m7_to_f32(uint16_t bits) {
    uint32_t u = ((uint32_t)bits) << 16;
    float f;
    __builtin_memcpy(&f, &u, 4);
    return f;
}

static uint16_t host_f32_to_ue8m7_ceil(float v) {
    uint32_t u;
    __builtin_memcpy(&u, &v, 4);
    u &= 0x7FFFFFFFu;
    if (u == 0u) return 0u;
    return (uint16_t)((u + 0xFFFFu) >> 16);
}

static float host_mix32_sign(uint32_t seed, uint32_t idx) {
    uint32_t h = seed ^ (idx * 0x9E3779B9u);
    h ^= h >> 16u;
    h *= 0x85EBCA6Bu;
    h ^= h >> 13u;
    h *= 0xC2B2AE35u;
    h ^= h >> 16u;
    return (h & 0x80000000u) ? -1.0f : 1.0f;
}

static double cosine(const std::vector<double>& a, const std::vector<double>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += a[i] * b[i];
        na += a[i] * a[i];
        nb += b[i] * b[i];
    }
    return (na > 0.0 && nb > 0.0) ? (dot / std::sqrt(na * nb)) : 0.0;
}

int main() {
    const int n_rows = 4;
    const int n_q_heads = 4;
    const int head_dim = 128;
    const int vec_n = head_dim / 4;
    const int total_heads = n_rows * n_q_heads;
    const int total_elems = total_heads * head_dim;
    const float eps = 1e-6f;
    const double theta = 10000.0;
    const double neg_two_log2 = -2.0 * std::log2(theta) / (double)head_dim;

    std::vector<float> h_q_f32(total_elems);
    std::vector<uint32_t> h_q_i8(total_elems / 4);
    std::vector<uint16_t> h_q_sc(total_heads);
    std::vector<float> h_gamma(n_q_heads * head_dim);
    std::vector<int32_t> h_pos = {0, 17, 129, 2047};

    uint64_t rng = 0xCAFEBABE13579BDFULL;
    auto next_f = [&]() -> float {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        return ((float)(int32_t)(rng >> 40)) / 8388608.0f * 2.5f;
    };
    for (int i = 0; i < total_elems; ++i) h_q_f32[i] = next_f();
    for (int i = 0; i < n_q_heads * head_dim; ++i) h_gamma[i] = 0.7f + 0.5f * next_f();
    for (int h = 0; h < total_heads; ++h) {
        float amax = 0.0f;
        for (int d = 0; d < head_dim; ++d) amax = std::fmax(amax, std::fabs(h_q_f32[h * head_dim + d]));
        uint16_t sb = host_f32_to_ue8m7_ceil(amax / 127.0f);
        h_q_sc[h] = sb;
        float sc = host_ue8m7_to_f32(sb);
        for (int i = 0; i < vec_n; ++i) {
            uint32_t w = 0u;
            for (int j = 0; j < 4; ++j) {
                float qf = (sc > 0.0f) ? (h_q_f32[h * head_dim + i * 4 + j] / sc) : 0.0f;
                int qi = (int)std::lrint(std::fmin(std::fmax(qf, -127.0f), 127.0f));
                w |= ((uint32_t)(uint8_t)qi << (j * 8));
            }
            h_q_i8[h * vec_n + i] = w;
        }
    }

    std::vector<float> h_q_eff(total_elems);
    for (int h = 0; h < total_heads; ++h) {
        float sc = host_ue8m7_to_f32(h_q_sc[h]);
        for (int d = 0; d < head_dim; ++d) {
            if (@@USE_I8@@) {
                uint32_t w = h_q_i8[h * vec_n + d / 4];
                int8_t qi = (int8_t)((w >> ((d & 3) * 8)) & 0xFFu);
                h_q_eff[h * head_dim + d] = (float)qi * sc;
            } else {
                h_q_eff[h * head_dim + d] = h_q_f32[h * head_dim + d];
            }
        }
    }

    float *d_qf32 = nullptr, *d_g = nullptr;
    uint32_t *d_qi8 = nullptr, *d_out = nullptr;
    uint16_t *d_qsc = nullptr, *d_osc = nullptr;
    int32_t *d_pos = nullptr;
    cudaMalloc(&d_qf32, h_q_f32.size() * sizeof(float));
    cudaMalloc(&d_qi8, h_q_i8.size() * sizeof(uint32_t));
    cudaMalloc(&d_qsc, h_q_sc.size() * sizeof(uint16_t));
    cudaMalloc(&d_g, h_gamma.size() * sizeof(float));
    cudaMalloc(&d_pos, h_pos.size() * sizeof(int32_t));
    cudaMalloc(&d_out, total_heads * vec_n * sizeof(uint32_t));
    cudaMalloc(&d_osc, total_heads * sizeof(uint16_t));

    cudaMemcpy(d_qf32, h_q_f32.data(), h_q_f32.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_qi8, h_q_i8.data(), h_q_i8.size() * sizeof(uint32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_qsc, h_q_sc.data(), h_q_sc.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_g, h_gamma.data(), h_gamma.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_pos, h_pos.data(), h_pos.size() * sizeof(int32_t), cudaMemcpyHostToDevice);

    std::vector<uint32_t> h_out(total_heads * vec_n);
    std::vector<uint16_t> h_osc(total_heads);
    const int rot_dims[2] = {128, 64};
    const uint32_t seeds[2] = {0u, 0xA5A55A5Au};
    for (int t = 0; t < 2; ++t) {
        int rot_dim = rot_dims[t];
        uint32_t seed = seeds[t];
        dim3 grid(n_rows, n_q_heads, 1);
        @@KNAME@@<<<grid, @@THREADS@@>>>(
            @@IN_ARGS@@,
            reinterpret_cast<const float4*>(d_g), d_pos,
            d_out, d_osc, n_rows, n_q_heads, rot_dim, eps, neg_two_log2, seed
        );
        cudaError_t err = cudaDeviceSynchronize();
        if (err != cudaSuccess) {
            std::fprintf(stderr, "CUDA error t=%d: %s\n", t, cudaGetErrorString(err));
            return 2;
        }
        cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_osc.data(), d_osc, h_osc.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost);

        std::vector<double> ref(total_elems), got(total_elems);
        for (int r = 0; r < n_rows; ++r) {
            for (int qh = 0; qh < n_q_heads; ++qh) {
                int hidx = r * n_q_heads + qh;
                double ssq = 0.0;
                for (int d = 0; d < head_dim; ++d) {
                    double x = (double)h_q_eff[hidx * head_dim + d];
                    ssq += x * x;
                }
                double inv_rms = 1.0 / std::sqrt(ssq / (double)head_dim + (double)eps);
                int half = head_dim / 2;
                int rot_pairs = rot_dim / 2;
                std::vector<double> y(head_dim);
                for (int p = 0; p < half; ++p) {
                    double x0 = (double)h_q_eff[hidx * head_dim + p] * (double)h_gamma[qh * head_dim + p] * inv_rms;
                    double x1 = (double)h_q_eff[hidx * head_dim + half + p] * (double)h_gamma[qh * head_dim + half + p] * inv_rms;
                    double r0 = x0, r1 = x1;
                    if (p < rot_pairs) {
                        double ang = (double)h_pos[r] * std::exp2((double)p * neg_two_log2);
                        double sv = std::sin(ang), cv = std::cos(ang);
                        r0 = cv * x0 - sv * x1;
                        r1 = sv * x0 + cv * x1;
                    }
                    if (seed != 0u) {
                        r0 *= (double)host_mix32_sign(seed, (uint32_t)p);
                        r1 *= (double)host_mix32_sign(seed, (uint32_t)(half + p));
                    }
                    y[p] = r0;
                    y[half + p] = r1;
                }
                double sc = (double)host_ue8m7_to_f32(h_osc[hidx]);
                for (int d = 0; d < head_dim; ++d) {
                    ref[hidx * head_dim + d] = y[d];
                    uint32_t w = h_out[hidx * vec_n + d / 4];
                    int8_t qi = (int8_t)((w >> ((d & 3) * 8)) & 0xFFu);
                    got[hidx * head_dim + d] = (double)qi * sc;
                }
            }
        }
        double c = cosine(ref, got);
        std::printf("TEST_%d_COS=%.8f\n", t, c);
        if (c < 0.9995) {
            std::fprintf(stderr, "FAIL t=%d cos=%.8f < 0.9995\n", t, c);
            return 1;
        }
    }
    cudaFree(d_qf32); cudaFree(d_qi8); cudaFree(d_qsc);
    cudaFree(d_g); cudaFree(d_pos); cudaFree(d_out); cudaFree(d_osc);
    return 0;
}
"""


class FusedDecodeEpiloguesR2Tests(unittest.TestCase):
    def _compile_and_sanitize(self, cu_path: Path, harness_src: str, work_dir: Path, tag: str) -> None:
        nvcc = shutil.which("nvcc")
        if not nvcc:
            self.skipTest("nvcc required for live GPU parity tests")
        dev = probe_live_cuda_device()
        if dev is None or int(dev.get("sm_num") or 0) < 89:
            self.skipTest("live sm_89+ GPU required")
        drv_cu = work_dir / f"{tag}_drv.cu"
        exe = work_dir / f"{tag}_drv"
        drv_cu.write_text(harness_src, encoding="utf-8")
        res_cc = subprocess.run(
            [nvcc, "-O3", "-std=c++20", *nvcc_arch_flags("sm_89"), str(cu_path), str(drv_cu), "-o", str(exe)],
            capture_output=True, text=True, check=False, timeout=120,
        )
        self.assertEqual(res_cc.returncode, 0, f"nvcc failed ({tag}):\n{res_cc.stderr}")
        res_run = subprocess.run([str(exe)], capture_output=True, text=True, check=False, timeout=60)
        self.assertEqual(res_run.returncode, 0, f"parity run failed ({tag}):\n{res_run.stdout}\n{res_run.stderr}")
        res_san = subprocess.run(
            [sys.executable, str(GPU_DIAG), "sanitize", "--", str(exe)],
            capture_output=True, text=True, check=False, timeout=180,
        )
        self.assertEqual(res_san.returncode, 0, f"4x sanitize failed ({tag}):\n{res_san.stdout}\n{res_san.stderr}")

    def test_01_gemv_int4_g128_i8_ue8m7_verify_and_fp64_parity(self) -> None:
        """gemv/int4_g128 --io-dtype i8_ue8m7 passes codegen --verify, 4x sanitize, and FP64 parity."""
        with tempfile.TemporaryDirectory(prefix="cg_gemv_i8_") as td:
            root = Path(td)
            # Default fp32 ABI preserved unchanged
            cu_f32 = root / "gemv_f32.cu"
            man_f32 = run_codegen(
                op="gemv", quant="int4_g128", io_dtype="fp32", rung="r2b_ada", n_dim=256, k_dim=1024, out_path=cu_f32, verify=False
            )
            f32_sym = str(man_f32["kernel_name"])
            f32_abi = extract_global_c_abi(cu_f32.read_text(encoding="utf-8"), f32_sym)
            self.assertIsNotNone(f32_abi)
            self.assertEqual(
                [p["name"] for p in (f32_abi or [])],
                ["w_q4_u4", "w_scales_f16", "x_q_u4", "x_scale_row", "d_out", "n_out", "k_dim"],
            )

            # New zero-FP32-materialization i8_ue8m7 kernel
            cu_i8 = root / "gemv_i8.cu"
            man_i8 = run_codegen(
                op="gemv", quant="int4_g128", io_dtype="i8_ue8m7", rung="r2b_ada",
                n_dim=256, k_dim=1024, out_path=cu_i8, verify=True,
            )
            self.assertTrue(man_i8.get("passed"), f"codegen --verify failed:\n{json.dumps(man_i8, indent=2)}")
            kname = str(man_i8["kernel_name"])
            th = int(man_i8["selected_policy"]["threads"])
            abi = extract_global_c_abi(cu_i8.read_text(encoding="utf-8"), kname)
            self.assertIsNotNone(abi)
            self.assertEqual(
                [p["name"] for p in (abi or [])],
                [
                    "w_q4_u4", "w_scales_f16", "x_q_u4", "x_scale_row",
                    "res_q_in", "res_scales_in", "d_out_q", "d_out_scales",
                    "mix_scale", "n_out", "k_dim",
                ],
            )
            self.assertFalse(any(p["name"] == "d_out" for p in (abi or [])))

            # Live GPU FP64 parity (no residual + i8_ue8m7 residual) + 4x compute-sanitizer
            hsrc = _GEMV_PARITY_HARNESS.replace("@@KNAME@@", kname).replace("@@THREADS@@", str(th))
            self._compile_and_sanitize(cu_i8, hsrc, root, "gemv_i8")

    def test_02_qknorm_rope_q_quant_verify_and_fp64_parity(self) -> None:
        """norm_quant/qknorm_rope_q_quant passes fail-closed K validation, codegen --verify, 4x sanitize, and FP64 parity."""
        with self.assertRaises(ValueError):
            synthesize_policies(op="norm_quant", epilogue="qknorm_rope_q_quant", rung="r2b_ada", k_dim=100)

        with tempfile.TemporaryDirectory(prefix="cg_qquant_") as td:
            root = Path(td)
            # Default qknorm_rope_kvstore ABI preserved
            cu_kv = root / "kv_plain.cu"
            man_kv = run_codegen(
                op="norm_quant", epilogue="qknorm_rope_kvstore", rung="r2b_ada", k_dim=128, out_path=cu_kv, verify=False
            )
            kv_abi = extract_global_c_abi(cu_kv.read_text(encoding="utf-8"), str(man_kv["kernel_name"]))
            self.assertIsNotNone(kv_abi)
            self.assertIn("kv_q_u32", [p["name"] for p in (kv_abi or [])])

            # Test both fp32 and i8_ue8m7 inputs live on RTX 4060 Ti
            for io_d, in_decl, in_args, use_i8 in (
                (
                    "fp32",
                    "    const float4* __restrict__ q_in,",
                    "reinterpret_cast<const float4*>(d_qf32)",
                    "0",
                ),
                (
                    "i8_ue8m7",
                    "    const uint32_t* __restrict__ q_q_in, const uint16_t* __restrict__ q_scales_in,",
                    "d_qi8, d_qsc",
                    "1",
                ),
            ):
                cu_q = root / f"qq_{io_d}.cu"
                man_q = run_codegen(
                    op="norm_quant", epilogue="qknorm_rope_q_quant", io_dtype=io_d,
                    rung="r2b_ada", k_dim=128, out_path=cu_q, verify=True,
                )
                self.assertTrue(man_q.get("passed"), f"verify failed for {io_d}:\n{json.dumps(man_q, indent=2)}")
                kname = str(man_q["kernel_name"])
                th = int(man_q["selected_policy"]["threads"])
                abi = extract_global_c_abi(cu_q.read_text(encoding="utf-8"), kname)
                self.assertIsNotNone(abi)
                pnames = [p["name"] for p in (abi or [])]
                self.assertIn("q_q", pnames)
                self.assertIn("q_scales_ue8m7", pnames)
                hsrc = (
                    _QQ_PARITY_HARNESS.replace("@@KNAME@@", kname)
                    .replace("@@THREADS@@", str(th))
                    .replace("@@IN_DECL@@", in_decl)
                    .replace("@@IN_ARGS@@", in_args)
                    .replace("@@USE_I8@@", use_i8)
                )
                self._compile_and_sanitize(cu_q, hsrc, root, f"qq_{io_d}")

            # Verify i16_ue8m7 emits and compiles cleanly too
            cu_i16 = root / "qq_i16.cu"
            man_i16 = run_codegen(
                op="norm_quant", epilogue="qknorm_rope_q_quant", io_dtype="i16_ue8m7",
                rung="r2b_ada", k_dim=128, out_path=cu_i16, verify=False,
            )
            self.assertIn("q_q", cu_i16.read_text(encoding="utf-8"))
            self.assertEqual(man_i16["io_dtype"], "i16_ue8m7")

    def test_03_zero_cuda_arch_guards_and_no_placeholders(self) -> None:
        """Touched skeleton headers stay free of #if __CUDA_ARCH__ directives and placeholders."""
        guard_re = re.compile(r"^\s*#\s*(?:if|ifdef|ifndef|elif)\b.*__CUDA_ARCH__", re.MULTILINE)
        for rel in ("templates/backends/cuda/skel_gemv_quant.cuh", "templates/backends/cuda/skel_kv_producer.cuh"):
            txt = (SKILL_DIR / rel).read_text(encoding="utf-8")
            self.assertIsNone(guard_re.search(txt), rel)
            self.assertNotIn("TODO", txt, rel)
            self.assertNotIn("FIXME", txt, rel)

    def test_04_gemv_i8_fail_closed_n_dim_128(self) -> None:
        """gemv/int4_g128 --io-dtype i8_ue8m7 fails closed when n_dim is not a positive multiple of 128."""
        for bad_n in (0, 1, 64, 127, 130, -128):
            with self.assertRaises(ValueError):
                synthesize_policies(op="gemv", quant="int4_g128", io_dtype="i8_ue8m7", rung="r2b_ada", n_dim=bad_n, k_dim=1024)

    def test_05_rendered_bench_harnesses_compile_and_plant_fault(self) -> None:
        """Rendered bench harnesses compile cleanly for sm_89, pass parity (rc=0), and catch --plant-fault (rc=2)."""
        nvcc = shutil.which("nvcc")
        if not nvcc:
            self.skipTest("nvcc required for live bench harness tests")
        dev = probe_live_cuda_device()
        if dev is None or int(dev.get("sm_num") or 0) < 89:
            self.skipTest("live sm_89+ GPU required")
        cases = (
            ("gemv_i8", {"op": "gemv", "quant": "int4_g128", "io_dtype": "i8_ue8m7", "rung": "r2b_ada", "n_dim": 256, "k_dim": 1024}),
            ("qq_fp32", {"op": "norm_quant", "epilogue": "qknorm_rope_q_quant", "io_dtype": "fp32", "rung": "r2b_ada", "k_dim": 128}),
            ("qq_i8", {"op": "norm_quant", "epilogue": "qknorm_rope_q_quant", "io_dtype": "i8_ue8m7", "rung": "r2b_ada", "k_dim": 128}),
            ("qq_i16", {"op": "norm_quant", "epilogue": "qknorm_rope_q_quant", "io_dtype": "i16_ue8m7", "rung": "r2b_ada", "k_dim": 128}),
        )
        with tempfile.TemporaryDirectory(prefix="cg_bench_r2_") as td:
            root = Path(td)
            for tag, kwargs in cases:
                cu_p = root / f"{tag}.cu"
                bench_p = root / f"{tag}_bench.cu"
                exe_p = root / f"{tag}_bench"
                man = run_codegen(**kwargs, out_path=cu_p, emit_bench_path=bench_p, verify=False)
                self.assertTrue(man.get("passed"), f"codegen failed for {tag}: {man}")
                self.assertTrue(bench_p.is_file(), f"missing bench file for {tag}")
                cc = subprocess.run(
                    [nvcc, "-O3", "-std=c++20", *nvcc_arch_flags("sm_89"), "-I", str(root), str(bench_p), "-o", str(exe_p)],
                    capture_output=True, text=True, check=False, timeout=120,
                )
                self.assertEqual(cc.returncode, 0, f"nvcc failed for bench {tag}:\n{cc.stderr}")
                ok_run = subprocess.run([str(exe_p)], capture_output=True, text=True, check=False, timeout=60)
                self.assertEqual(ok_run.returncode, 0, f"bench {tag} failed:\n{ok_run.stdout}\n{ok_run.stderr}")
                self.assertIn("PARITY: PASS", ok_run.stdout, f"bench {tag} missing PARITY: PASS:\n{ok_run.stdout}")
                pf_run = subprocess.run([str(exe_p), "--plant-fault"], capture_output=True, text=True, check=False, timeout=60)
                self.assertEqual(pf_run.returncode, 2, f"bench {tag} --plant-fault expected rc=2, got {pf_run.returncode}:\n{pf_run.stdout}\n{pf_run.stderr}")


if __name__ == "__main__":
    unittest.main()

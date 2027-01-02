"""Live CMake build, objdump ISA isolation, CPU SIMD dispatch, and RTX 4060 Ti parity tests for `cg_linear_exec_host`."""
from __future__ import annotations

import ctypes
import math
import os
import pathlib
import random
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.gpu_diag_lib import codegen_abi_gen  # noqa: E402
from scripts.gpu_diag_lib.cg_ffi import CgHostRuntimeLib  # noqa: E402
from scripts.gpu_diag_lib.codegen_bundle_api import render_cg_bundle_api_h  # noqa: E402
from scripts.gpu_diag_lib.codegen_codec_registry import render_cg_ring_abi_h  # noqa: E402
from scripts.gpu_diag_lib.codegen_encode_scalar import (  # noqa: E402
    f16_to_f32,
    f32_to_f16_bits,
    f32_to_ue8m7_ceil,
    ue8m7_to_f32,
)
from scripts.gpu_diag_lib.codegen_multirung_parts.emit_helpers import _render_cmake_lists  # noqa: E402
from scripts.gpu_diag_lib.codegen_pipeline_api import (  # noqa: E402
    render_cg_pipeline_api_h,
    render_cg_pipeline_exec_c,
)
from scripts.gpu_diag_lib.codegen_runtime_api import (  # noqa: E402
    render_cg_runtime_loader_c,
    render_cg_runtime_loader_h,
)
from scripts.gpu_diag_lib.config_loader import load_codecs_cfg, load_quant_catalog_cfg  # noqa: E402
from scripts.gpu_diag_lib.ptxas_tool import nvcc_arch_flags  # noqa: E402

_PRIMS_PATH = REPO_ROOT / "templates" / "backends" / "cuda" / "arch_primitives.cuh"
_FITQ2_PATH = REPO_ROOT / "templates" / "backends" / "cuda" / "skel_exl3_fitq2.cuh"
_NVFP4_PATH = REPO_ROOT / "templates" / "backends" / "cuda" / "skel_nvfp4_fp8.cuh"
_LATTICE_PATH = REPO_ROOT / "templates" / "backends" / "cuda" / "skel_lattice_e8_leech.cuh"


def _has_live_gpu() -> bool:
    return shutil.which("nvidia-smi") is not None and shutil.which("nvcc") is not None


def _extract_tagged(path: pathlib.Path, kind: str, tag: str) -> str:
    text = path.read_text(encoding="utf-8")
    m = re.search(rf"// @{kind}:begin {re.escape(tag)}\r?\n(.*?)\r?\n// @{kind}:end {re.escape(tag)}", text, re.DOTALL)
    if m is None:
        raise RuntimeError(f"Missing @{kind} block `{tag}` in {path}")
    return m.group(1)


def _cosine_fp64(a: list[float], b: list[float]) -> float:
    dot = sum(float(x) * float(y) for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(float(x) * float(x) for x in a))
    nb = math.sqrt(sum(float(y) * float(y) for y in b))
    if na == 0.0 and nb == 0.0:
        return 1.0
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def _tail_p999_ratio(ref: list[float], est: list[float]) -> float:
    rms = math.sqrt(sum(float(v) * float(v) for v in ref) / max(len(ref), 1))
    if rms <= 1e-18:
        return 0.0
    errs = sorted(abs(float(a) - float(b)) / rms for a, b in zip(ref, est, strict=True))
    return errs[min(len(errs) - 1, int(0.999 * (len(errs) - 1)))]


def _dequant_ue8m7_rows(q_i8: list[int], sc_u16: list[int], m_dim: int, n_dim: int) -> list[float]:
    n_g = (n_dim + 127) >> 7
    out: list[float] = []
    for m in range(m_dim):
        for n in range(n_dim):
            out.append(float(q_i8[m * n_dim + n]) * ue8m7_to_f32(sc_u16[m * n_g + (n >> 7)]))
    return out


def _render_gpu_ref_cu() -> str:
    """Build a self-contained CUDA parity kernel reusing actual `.cuh` decoder blocks."""
    tags = (
        "dp4a_s8",
        "f16_bits_to_f32",
        "e8m0_to_f32",
        "mxfp4_raw4_s8",
        "e4m3fn_decode",
        "ue8m7_to_f32",
        "f32_to_ue8m7",
        "trellis_k0",
        "trellis_k1",
        "trellis_q3_op",
        "trellis_q4_op",
        "warp_sum_i32",
    )
    prims = "\n\n".join(_extract_tagged(_PRIMS_PATH, "prim", t) for t in tags)
    nvfp4_secs = "\n\n".join(_extract_tagged(_NVFP4_PATH, "section", s) for s in ("modern_e2m1_nib", "modern_ue4m3_f32"))
    fitq_fams = "\n\n".join(
        _extract_tagged(_FITQ2_PATH, "section", s)
        for s in (
            "fitq2_fam_v16_lin",
            "fitq2_fam_v16_tern",
            "fitq2_fam_u4_v8",
            "fitq2_fam_q2",
            "fitq2_fam_q3",
            "fitq2_fam_q4",
            "fitq2_fam_syav",
            "fitq2_decode",
        )
    )
    lat_secs = "\n\n".join(_extract_tagged(_LATTICE_PATH, "section", s) for s in ("lattice_div_pow2", "lattice_e8_dec", "lattice_leech24_dec"))

    wc = load_codecs_cfg()["weight_codecs"]
    fq_specs = load_quant_catalog_cfg()["fitq2_specs"]
    fam_names = (
        "Fitq2FamV16Lin",
        "Fitq2FamV16Tern",
        "Fitq2FamU4V8",
        "Fitq2FamQ2",
        "Fitq2FamQ3",
        "Fitq2FamQ4",
        "Fitq2FamSyav",
    )
    fq_cases: list[str] = []
    for name, vals in fq_specs.items():
        if name not in wc:
            continue
        cid = int(wc[name]["codec_id"])
        fam, vec, bits_l, shift_k, wc_w, wf_w, f_bits, f_sc, f_delta, c256, unit_hex = (int(v) for v in vals[:11])
        fq_cases.append(
            f"        case {cid}u: acc = gpu_fitq2_row_dot<{fam_names[fam]}, {vec}, {bits_l}, {shift_k}, "
            f"{wc_w}, {wf_w}, {f_bits}, {f_sc}, {f_delta}, {c256}, 0x{unit_hex:08X}u>(w_data, w_scales, xr, xsc, n, k_cols); break;"
        )
    fq_switch = "\n".join(fq_cases)

    return (
        "#include <cstdio>\n#include <cstdint>\n#include <cstring>\n#include <vector>\n#include <cuda_runtime.h>\n"
        "namespace gpu_triage_cg {\n"
        + prims
        + "\n"
        + nvfp4_secs
        + "\n"
        + fitq_fams
        + "\n"
        + lat_secs
        + "\n"
        r"""
template <typename Fam, int kVec, int kBitsL, int kShiftK, int kWc, int kWf, int kFb, int kFsc, int kFd, int kC256, uint32_t kUnitHex>
__device__ double gpu_fitq2_row_dot(
    const uint8_t* w_data, const uint8_t* w_scales, const int8_t* xr, const uint16_t* xsc, int n, int k_cols
) {
    constexpr int kTileW = kWc + kWf;
    const int k_tiles = k_cols >> 4;
    const int tr = n >> 4;
    const int r_in = n & 15;
    const uint32_t* tiles = (const uint32_t*)w_data;
    const float ws = ((const float*)w_scales)[n];
    const double center = (double)kC256 / 256.0;
    const double unit = (double)__uint_as_float(kUnitHex);
    double acc = 0.0;
    for (int tk = 0; tk < k_tiles; ++tk) {
        const uint32_t* tp = tiles + ((size_t)tr * (size_t)k_tiles + (size_t)tk) * (size_t)kTileW;
        double s = 0.0;
        const int off = tk << 4;
        for (int tg = 0; tg < 4; ++tg) {
            uint32_t pk = fitq2_tile_u8x4<Fam, kVec, kBitsL, kShiftK, kWc, kFb, kFsc, kFd, false>(tp, r_in, tg);
            for (int b = 0; b < 4; ++b) {
                int wv = (int)((pk >> (b * 8)) & 0xFFu);
                s += ((double)wv - center) * (double)xr[off + tg * 4 + b];
            }
        }
        acc += s * (double)ue8m7_to_f32(xsc[off >> 7]);
    }
    return acc * unit * (double)ws;
}

__global__ void k_gpu_lattice_ref_f32(
    uint32_t codec_id,
    const uint8_t* w_data,
    const uint8_t* w_scales,
    const int8_t* x_i8,
    const uint16_t* x_sc_u16,
    const float* res_f32,
    int has_res,
    float res_mix,
    float* y_f32,
    int m_tokens,
    int n_rows,
    int k_cols
) {
    // 1 warp per (m, n) to invoke real warp-collective e8_decode_u8_to_s8x4 and leech24_decode48_to_u_warp.
    const int wid = (int)(blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5));
    const int lane = (int)(threadIdx.x & 31);
    const int m = (int)blockIdx.y;
    const int n = wid;
    if (m >= m_tokens || n >= n_rows) return;
    const int8_t* xr = x_i8 + (size_t)m * k_cols;
    const int x_grp = (k_cols + 127) >> 7;
    const uint16_t* xsc = x_sc_u16 + (size_t)m * x_grp;
    const float ws = ((const float*)w_scales)[n];
    double acc = 0.0;
    if (codec_id == 151u || codec_id == 152u) {
        const int n_blk = k_cols >> 3;
        const uint32_t* wr = (const uint32_t*)w_data + (size_t)n * (size_t)n_blk;
        const int sub = lane >> 3;
        const int lane8 = lane & 7;
        for (int b0 = 0; b0 < n_blk; b0 += 4) {
            const int b = b0 + sub;
            const uint32_t pk = (b < n_blk) ? wr[b] : 0u;
            uint32_t w_lo = 0u, w_hi = 0u;
            if (codec_id == 152u) {
                e8_decode_u8_to_s8x4<3>(pk, lane, w_lo, w_hi);
            } else {
                e8_decode_u8_to_s8x4<2>(pk, lane, w_lo, w_hi);
            }
            if (b < n_blk && lane8 == 0) {
                int32_t x0 = 0, x1 = 0;
                memcpy(&x0, xr + b * 8, 4);
                memcpy(&x1, xr + b * 8 + 4, 4);
                int32_t d = dp4a_s8((int32_t)w_lo, x0, 0);
                d = dp4a_s8((int32_t)w_hi, x1, d);
                acc += (double)d * (double)ue8m7_to_f32(xsc[(b * 8) >> 7]);
            }
        }
        for (int s = 16; s >= 1; s >>= 1) {
            acc += __shfl_xor_sync(0xFFFFFFFFu, acc, s);
        }
        acc *= 0.5 * (double)ws;
    } else if (codec_id == 153u) {
        const int n_blk = k_cols / 24;
        const uint64_t* wr = (const uint64_t*)w_data + (size_t)n * (size_t)n_blk;
        for (int b = 0; b < n_blk; ++b) {
            const int32_t u = leech24_decode48_to_u_warp(wr[b], lane);
            if (lane < 24) {
                const int k_idx = b * 24 + lane;
                acc += (double)u * (double)xr[k_idx] * (double)ue8m7_to_f32(xsc[k_idx >> 7]);
            }
        }
        for (int s = 16; s >= 1; s >>= 1) {
            acc += __shfl_xor_sync(0xFFFFFFFFu, acc, s);
        }
        acc *= (double)ws;
    }
    if (lane == 0) {
        float out_v = (res_mix != 0.0f ? res_mix : 1.0f) * (float)acc;
        if (has_res && res_f32) out_v += res_f32[(size_t)m * n_rows + n];
        y_f32[(size_t)m * n_rows + n] = out_v;
    }
}

__global__ void k_gpu_codec_ref_f32(
    uint32_t codec_id,
    const uint8_t* w_data,
    const uint8_t* w_scales,
    const uint8_t* w_aux,
    uint32_t w_flags,
    const int8_t* x_i8,
    const uint16_t* x_sc_u16,
    const float* res_f32,
    int has_res,
    float res_mix,
    float* y_f32,
    int m_tokens,
    int n_rows,
    int k_cols
) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    int m = blockIdx.y;
    if (m >= m_tokens || n >= n_rows) return;
    const int8_t* xr = x_i8 + (size_t)m * k_cols;
    const int x_grp = (k_cols + 127) >> 7;
    const uint16_t* xsc = x_sc_u16 + (size_t)m * x_grp;
    double acc = 0.0;
    if (codec_id == 18u) {
        const int8_t* wr = (const int8_t*)w_data + (size_t)n * k_cols;
        float ws = ((const float*)w_scales)[n];
        for (int g = 0; g < k_cols; g += 128) {
            int32_t d = 0;
            for (int j = 0; j < 128; j += 4) {
                int32_t w4, x4;
                memcpy(&w4, wr + g + j, 4);
                memcpy(&x4, xr + g + j, 4);
                d = dp4a_s8(w4, x4, d);
            }
            acc += (double)d * (double)ue8m7_to_f32(xsc[g >> 7]);
        }
        acc *= (double)ws;
    } else if (codec_id == 149u) {
        int n_g = k_cols >> 5;
        const int8_t* wr = (const int8_t*)w_data + (size_t)n * k_cols;
        const uint16_t* sc = (const uint16_t*)w_scales + (size_t)n * n_g;
        for (int g = 0; g < n_g; ++g) {
            int off = g << 5;
            int32_t d = 0;
            for (int j = 0; j < 32; j += 4) {
                int32_t w4, x4;
                memcpy(&w4, wr + off + j, 4);
                memcpy(&x4, xr + off + j, 4);
                d = dp4a_s8(w4, x4, d);
            }
            acc += (double)d * (double)ue8m7_to_f32(sc[g]) * (double)ue8m7_to_f32(xsc[off >> 7]);
        }
    } else if (codec_id == 12u) {
        int n_b = k_cols >> 5;
        const uint32_t* qw = (const uint32_t*)w_data + (size_t)n * (n_b * 4);
        const uint8_t* sc = w_scales + (size_t)n * n_b;
        for (int b = 0; b < n_b; ++b) {
            int off = b << 5;
            int32_t d = 0;
            for (int wj = 0; wj < 4; ++wj) {
                uint32_t word = qw[b * 4 + wj];
                int32_t w_lo = mxfp4_raw4_s8(word & 0xFFFFu);
                int32_t w_hi = mxfp4_raw4_s8((word >> 16u) & 0xFFFFu);
                int32_t x0, x1;
                memcpy(&x0, xr + off + wj * 8, 4);
                memcpy(&x1, xr + off + wj * 8 + 4, 4);
                d = dp4a_s8(w_lo, x0, d);
                d = dp4a_s8(w_hi, x1, d);
            }
            acc += (double)d * 0.5 * (double)e8m0_to_f32(sc[b]) * (double)ue8m7_to_f32(xsc[off >> 7]);
        }
    } else if (codec_id == 11u) {
        int n_b = k_cols >> 6;
        const uint8_t* blk = w_data + (size_t)n * (n_b * 36);
        double t_sc = w_aux ? (double)(*(const float*)w_aux) : 1.0;
        for (int b = 0; b < n_b; ++b) {
            const uint8_t* bp = blk + b * 36;
            const uint8_t* qs = bp + 4;
            for (int s = 0; s < 4; ++s) {
                int off = (b << 6) + (s << 4);
                double ds = (double)ue4m3_byte_to_f32(bp[s]);
                double sum = 0.0;
                for (int j = 0; j < 8; ++j) {
                    uint8_t q = qs[s * 8 + j];
                    sum += (double)e2m1_nib_to_f32(q & 0xFu) * (double)xr[off + j];
                    sum += (double)e2m1_nib_to_f32((q >> 4u) & 0xFu) * (double)xr[off + j + 8];
                }
                acc += sum * ds * (double)ue8m7_to_f32(xsc[off >> 7]);
            }
        }
        acc *= t_sc;
    } else if (codec_id == 20u) {
        int n_g = k_cols >> 7;
        const uint8_t* qs = w_data + (size_t)n * (n_g * 64);
        const float* sc = (const float*)w_scales + (size_t)n * n_g;
        const float* zpa = (w_aux && (w_flags & 1u)) ? ((const float*)w_aux + (size_t)n * n_g) : nullptr;
        for (int g = 0; g < n_g; ++g) {
            int off = g << 7;
            double s = 0.0;
            double zp = zpa ? (double)zpa[g] : 8.0;
            for (int sb = 0; sb < 4; ++sb) {
                for (int j = 0; j < 16; ++j) {
                    uint8_t b = qs[g * 64 + sb * 16 + j];
                    s += ((double)(b & 15) - zp) * (double)xr[off + sb * 32 + j];
                    s += ((double)(b >> 4) - zp) * (double)xr[off + sb * 32 + j + 16];
                }
            }
            acc += s * (double)sc[g] * (double)ue8m7_to_f32(xsc[off >> 7]);
        }
    } else if (codec_id == 210u || codec_id == 211u) {
        int is_i7 = (codec_id == 211u);
        int n_g = k_cols >> 7;
        const uint8_t* hi4 = w_data + (size_t)n * (n_g * 64);
        const uint8_t* lo2 = w_aux ? (w_aux + (size_t)n * (n_g * 32)) : nullptr;
        const uint8_t* lo1 = (is_i7 && w_aux) ? (w_aux + (size_t)n_rows * (n_g * 32) + (size_t)n * (n_g * 16)) : nullptr;
        const uint16_t* sc = (const uint16_t*)w_scales + (size_t)n * n_g;
        for (int g = 0; g < n_g; ++g) {
            int off = g << 7;
            double s = 0.0;
            for (int j = 0; j < 128; ++j) {
                int h4 = (hi4[g * 64 + (j >> 1)] >> ((j & 1) * 4)) & 15;
                double wv = 0.0;
                if (!is_i7) {
                    wv = lo2 ? (double)(((h4 << 2) | ((lo2[g * 32 + (j >> 2)] >> ((j & 3) * 2)) & 3)) - 32)
                             : ((double)((h4 << 2) - 32) + 1.5);
                } else {
                    wv = (lo2 && lo1) ? (double)(((h4 << 3) | (((lo2[g * 32 + (j >> 2)] >> ((j & 3) * 2)) & 3) << 1) | ((lo1[g * 16 + (j >> 3)] >> (j & 7)) & 1)) - 64)
                                      : ((double)((h4 << 3) - 64) + 3.5);
                }
                s += wv * (double)xr[off + j];
            }
            acc += s * (double)ue8m7_to_f32(sc[g]) * (double)ue8m7_to_f32(xsc[off >> 7]);
        }
    } else if (codec_id == 105u) {
        int n_b = k_cols >> 5;
        const uint8_t* blk = w_data + (size_t)n * (n_b * 34);
        for (int b = 0; b < n_b; ++b) {
            const uint8_t* bp = blk + b * 34;
            uint16_t hb = 0u; memcpy(&hb, bp, 2);
            const int8_t* qs = (const int8_t*)(bp + 2);
            int off = b << 5;
            int32_t d = 0;
            for (int j = 0; j < 32; j += 4) {
                int32_t w4, x4; memcpy(&w4, qs + j, 4); memcpy(&x4, xr + off + j, 4);
                d = dp4a_s8(w4, x4, d);
            }
            acc += (double)d * (double)f16_bits_to_f32(hb) * (double)ue8m7_to_f32(xsc[off >> 7]);
        }
    } else if (codec_id == 100u) {
        int n_b = k_cols >> 5;
        const uint8_t* blk = w_data + (size_t)n * (n_b * 18);
        for (int b = 0; b < n_b; ++b) {
            const uint8_t* bp = blk + b * 18;
            uint16_t hb = 0u; memcpy(&hb, bp, 2);
            int off = b << 5;
            double s = 0.0;
            for (int j = 0; j < 16; ++j) {
                uint8_t q = bp[2 + j];
                s += ((double)(q & 15) - 8.0) * (double)xr[off + j];
                s += ((double)(q >> 4) - 8.0) * (double)xr[off + j + 16];
            }
            acc += s * (double)f16_bits_to_f32(hb) * (double)ue8m7_to_f32(xsc[off >> 7]);
        }
    } else {
        switch (codec_id) {
"""
        + fq_switch
        + r"""
        default: break;
        }
    }
    float out_v = (res_mix != 0.0f ? res_mix : 1.0f) * (float)acc;
    if (has_res && res_f32) out_v += res_f32[(size_t)m * n_rows + n];
    y_f32[(size_t)m * n_rows + n] = out_v;
}
} // namespace gpu_triage_cg

static std::vector<uint8_t> read_bin(const char* p) {
    FILE* f = fopen(p, "rb");
    if (!f) return {};
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    std::vector<uint8_t> buf((size_t)sz);
    if (sz > 0 && fread(buf.data(), 1, (size_t)sz, f) != (size_t)sz) buf.clear();
    fclose(f);
    return buf;
}

int main(int argc, char** argv) {
    if (argc < 12) return 1;
    uint32_t cid = (uint32_t)atoi(argv[1]);
    uint32_t w_flags = (uint32_t)atoi(argv[2]);
    int m = atoi(argv[3]), n = atoi(argv[4]), k = atoi(argv[5]);
    int has_res = atoi(argv[6]);
    float res_mix = (float)atof(argv[7]);
    auto hw = read_bin(argv[8]);
    auto hs = read_bin(argv[9]);
    auto ha = (strcmp(argv[10], "-") == 0) ? std::vector<uint8_t>{} : read_bin(argv[10]);
    auto hx = read_bin(argv[11]);
    auto hxs = read_bin(argv[12]);
    auto hres = (has_res && argc > 14) ? read_bin(argv[13]) : std::vector<uint8_t>{};
    const char* out_p = (has_res && argc > 14) ? argv[14] : argv[13];

    uint8_t *dw = nullptr, *ds = nullptr, *da = nullptr;
    int8_t* dx = nullptr; uint16_t* dxs = nullptr; float *dres = nullptr, *dy = nullptr;
    cudaMalloc(&dw, hw.size()); cudaMemcpy(dw, hw.data(), hw.size(), cudaMemcpyHostToDevice);
    if (!hs.empty()) { cudaMalloc(&ds, hs.size()); cudaMemcpy(ds, hs.data(), hs.size(), cudaMemcpyHostToDevice); }
    if (!ha.empty()) { cudaMalloc(&da, ha.size()); cudaMemcpy(da, ha.data(), ha.size(), cudaMemcpyHostToDevice); }
    cudaMalloc(&dx, hx.size()); cudaMemcpy(dx, hx.data(), hx.size(), cudaMemcpyHostToDevice);
    cudaMalloc(&dxs, hxs.size()); cudaMemcpy(dxs, hxs.data(), hxs.size(), cudaMemcpyHostToDevice);
    if (!hres.empty()) { cudaMalloc(&dres, hres.size()); cudaMemcpy(dres, hres.data(), hres.size(), cudaMemcpyHostToDevice); }
    size_t y_cnt = (size_t)m * (size_t)n;
    cudaMalloc(&dy, y_cnt * sizeof(float));
    if (cid == 151u || cid == 152u || cid == 153u) {
        dim3 blk(128), grd((n + 3) / 4, m);
        gpu_triage_cg::k_gpu_lattice_ref_f32<<<grd, blk>>>(cid, dw, ds, dx, dxs, dres, has_res, res_mix, dy, m, n, k);
    } else {
        dim3 blk(128), grd((n + 127) / 128, m);
        gpu_triage_cg::k_gpu_codec_ref_f32<<<grd, blk>>>(cid, dw, ds, da, w_flags, dx, dxs, dres, has_res, res_mix, dy, m, n, k);
    }
    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) { fprintf(stderr, "cuda error: %s\n", cudaGetErrorString(err)); return 2; }
    std::vector<float> hy(y_cnt);
    cudaMemcpy(hy.data(), dy, y_cnt * sizeof(float), cudaMemcpyDeviceToHost);
    FILE* fo = fopen(out_p, "wb");
    if (!fo) return 3;
    fwrite(hy.data(), sizeof(float), y_cnt, fo);
    fclose(fo);
    cudaFree(dw); if (ds) cudaFree(ds); if (da) cudaFree(da); cudaFree(dx); cudaFree(dxs); if (dres) cudaFree(dres); cudaFree(dy);
    return 0;
}
"""
    )


def _materialize_cpu_bundle(out_dir: pathlib.Path) -> pathlib.Path:
    common = out_dir / "common"
    common.mkdir(parents=True, exist_ok=True)
    (common / "cg_ring_abi.h").write_text(render_cg_ring_abi_h(), encoding="utf-8")
    (common / "cg_bundle_api.h").write_text(render_cg_bundle_api_h(), encoding="utf-8")
    (common / "cg_runtime_loader.h").write_text(render_cg_runtime_loader_h(), encoding="utf-8")
    (common / "cg_runtime_loader.c").write_text(render_cg_runtime_loader_c(emitted_rungs=[], rung_meta={}), encoding="utf-8")
    (common / "cg_codec_abi.h").write_text(codegen_abi_gen.render_cg_codec_abi_h(), encoding="utf-8")
    (common / "cg_requant_abi.h").write_text(codegen_abi_gen.render_cg_requant_abi_h(), encoding="utf-8")
    (common / "cg_codec_table.c").write_text(codegen_abi_gen.render_cg_codec_table_c(), encoding="utf-8")
    (common / "cg_requant_table.c").write_text(codegen_abi_gen.render_cg_requant_table_c(), encoding="utf-8")
    (common / "cg_requant_plan.c").write_text(codegen_abi_gen.render_cg_requant_plan_c(), encoding="utf-8")
    (common / "cg_pipeline_api.h").write_text(render_cg_pipeline_api_h(roles_spec={}), encoding="utf-8")
    (common / "cg_pipeline_exec.c").write_text(render_cg_pipeline_exec_c(roles_spec={}), encoding="utf-8")
    for fname, src in codegen_abi_gen.render_cg_cpu_exec_sources().items():
        (common / fname).write_text(src, encoding="utf-8")
    cm_path = out_dir / "CMakeLists.txt"
    cm_path.write_text(_render_cmake_lists(["r2b_ada"], "r2b_ada"), encoding="utf-8")
    return cm_path


def _build_libcg_runtime(tmp_dir: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path]:
    src_dir = tmp_dir / "bundle"
    bld_dir = tmp_dir / "build"
    _materialize_cpu_bundle(src_dir)
    subprocess.run(
        ["cmake", "-S", str(src_dir), "-B", str(bld_dir), "-DCG_BUILD_CUDA_TARGETS=OFF", "-DCMAKE_BUILD_TYPE=Release"],
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run(
        ["cmake", "--build", str(bld_dir), "--target", "cg_runtime"],
        check=True,
        capture_output=True,
        text=True,
    )
    so_path = bld_dir / "libcg_runtime.so"
    if not so_path.is_file():
        raise AssertionError(f"Expected built {so_path}")
    return so_path, bld_dir


def _run_host_subprocess(
    so_path: pathlib.Path,
    isa: str,
    codec_id: int,
    w_flags: int,
    m_dim: int,
    n_dim: int,
    k_dim: int,
    w_bytes: bytes,
    s_bytes: bytes,
    a_bytes: bytes,
    x_bytes: bytes,
    xs_bytes: bytes,
    res_bytes: bytes | None,
    res_mix: float,
    y_dtype_is_ue8m7: bool,
    tmp_dir: pathlib.Path,
    x_dtype_is_row_f32: bool = False,
) -> tuple[str, list[float]]:
    """Run `cg_linear_exec_host` in a fresh subprocess with `CG_CPU_ISA=isa` to guarantee zero SIGILL."""
    pfx = tmp_dir / f"case_{codec_id}_{isa}_{int(y_dtype_is_ue8m7)}_{int(res_bytes is not None)}"
    w_p, s_p, a_p, x_p, xs_p = pfx.with_suffix(".w"), pfx.with_suffix(".s"), pfx.with_suffix(".a"), pfx.with_suffix(".x"), pfx.with_suffix(".xs")
    w_p.write_bytes(w_bytes)
    s_p.write_bytes(s_bytes)
    a_p.write_bytes(a_bytes)
    x_p.write_bytes(x_bytes)
    xs_p.write_bytes(xs_bytes)
    res_p = pfx.with_suffix(".res")
    if res_bytes is not None:
        res_p.write_bytes(res_bytes)
    out_p = pfx.with_suffix(".out")
    sc_out_p = pfx.with_suffix(".outsc")
    driver = (
        "import ctypes, pathlib, sys\n"
        f"sys.path.insert(0, {str(REPO_ROOT)!r})\n"
        "from scripts.gpu_diag_lib.cg_ffi import CgHostRuntimeLib\n"
        f"rt = CgHostRuntimeLib({str(so_path)!r})\n"
        "abi = rt.abi\n"
        f"wb = ctypes.create_string_buffer(pathlib.Path({str(w_p)!r}).read_bytes())\n"
        f"sb_raw = pathlib.Path({str(s_p)!r}).read_bytes()\n"
        "sb = ctypes.create_string_buffer(sb_raw) if sb_raw else None\n"
        f"ab_raw = pathlib.Path({str(a_p)!r}).read_bytes()\n"
        "ab = ctypes.create_string_buffer(ab_raw) if ab_raw else None\n"
        f"xb = ctypes.create_string_buffer(pathlib.Path({str(x_p)!r}).read_bytes())\n"
        f"xsb = ctypes.create_string_buffer(pathlib.Path({str(xs_p)!r}).read_bytes())\n"
        f"rb = ctypes.create_string_buffer(pathlib.Path({str(res_p)!r}).read_bytes()) if {res_bytes is not None!r} else None\n"
        f"yq_b = ctypes.create_string_buffer({m_dim * n_dim * (1 if y_dtype_is_ue8m7 else 4)})\n"
        f"ysc_b = ctypes.create_string_buffer({m_dim * ((n_dim + 127) >> 7) * 2}) if {y_dtype_is_ue8m7!r} else None\n"
        "x = abi.CgActDesc(struct_size=ctypes.sizeof(abi.CgActDesc), abi_version=abi.CG_CODEC_ABI_VERSION, "
        f"dtype_id=(abi.CG_DTYPE_I8_ROW_F32 if {x_dtype_is_row_f32!r} else abi.CG_DTYPE_I8_UE8M7), m_tokens={m_dim}, dim={k_dim}, "
        "data_ptr=ctypes.addressof(xb), scales_ptr=ctypes.addressof(xsb))\n"
        "w = abi.CgWeightDesc(struct_size=ctypes.sizeof(abi.CgWeightDesc), abi_version=abi.CG_CODEC_ABI_VERSION, "
        f"codec_id={codec_id}, n_rows={n_dim}, k_cols={k_dim}, flags={w_flags}, "
        "data_ptr=ctypes.addressof(wb), scales_ptr=(ctypes.addressof(sb) if sb is not None else 0), "
        "aux_ptr=(ctypes.addressof(ab) if ab is not None else 0))\n"
        "y = abi.CgActDesc(struct_size=ctypes.sizeof(abi.CgActDesc), abi_version=abi.CG_CODEC_ABI_VERSION, "
        f"dtype_id=(abi.CG_DTYPE_I8_UE8M7 if {y_dtype_is_ue8m7!r} else abi.CG_DTYPE_FP32), m_tokens={m_dim}, dim={n_dim}, "
        "data_ptr=ctypes.addressof(yq_b), scales_ptr=(ctypes.addressof(ysc_b) if ysc_b is not None else 0))\n"
        "res = (abi.CgActDesc(struct_size=ctypes.sizeof(abi.CgActDesc), abi_version=abi.CG_CODEC_ABI_VERSION, "
        f"dtype_id=abi.CG_DTYPE_FP32, m_tokens={m_dim}, dim={n_dim}, data_ptr=ctypes.addressof(rb))) if rb is not None else None\n"
        "opts = abi.CgLinearOpts(struct_size=ctypes.sizeof(abi.CgLinearOpts), abi_version=abi.CG_CODEC_ABI_VERSION, "
        f"mix_scale={res_mix!r})\n"
        "isa_name = rt.active_isa_name()\n"
        "rc = rt.linear_exec_host(x, w, y, res_opt_host=res, opts=opts)\n"
        "assert rc == 0, f'cg_linear_exec_host rc={rc} err={rt.last_error()}'\n"
        f"pathlib.Path({str(out_p)!r}).write_bytes(yq_b.raw)\n"
        f"if ysc_b is not None: pathlib.Path({str(sc_out_p)!r}).write_bytes(ysc_b.raw)\n"
        "print(isa_name)\n"
    )
    env = os.environ.copy()
    env["CG_CPU_ISA"] = isa
    proc = subprocess.run([sys.executable, "-c", driver], env=env, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise AssertionError(f"Subprocess failed for codec={codec_id} isa={isa} rc={proc.returncode}:\n{proc.stdout}\n{proc.stderr}")
    active_isa = proc.stdout.strip().splitlines()[-1]
    raw_out = out_p.read_bytes()
    if y_dtype_is_ue8m7:
        q_i8 = list(struct.unpack(f"<{m_dim * n_dim}b", raw_out))
        sc_u16 = list(struct.unpack(f"<{m_dim * ((n_dim + 127) >> 7)}H", sc_out_p.read_bytes()))
        return active_isa, _dequant_ue8m7_rows(q_i8, sc_u16, m_dim, n_dim)
    return active_isa, list(struct.unpack(f"<{m_dim * n_dim}f", raw_out))


def _make_codec_cases(m_dim: int, n_dim: int, k_dim: int) -> tuple[bytes, bytes, list[tuple[str, int, int, bytes, bytes, bytes]]]:
    rng = random.Random(20261231)
    # Include extreme -128 values to exercise AVX2/AVX-512 signed saturation safety (M3).
    x_i8 = [[-128 if (m == 0 and k < 8) else rng.randint(-128, 127) for k in range(k_dim)] for m in range(m_dim)]
    x_grp = (k_dim + 127) >> 7
    x_sc_u16 = [f32_to_ue8m7_ceil(rng.uniform(0.02, 0.08)) for _ in range(m_dim * x_grp)]
    x_bytes = bytes(v & 0xFF for row in x_i8 for v in row)
    xs_bytes = struct.pack(f"<{len(x_sc_u16)}H", *x_sc_u16)

    cases: list[tuple[str, int, int, bytes, bytes, bytes]] = []
    # 1) int8_row (18) with extreme -128 weights.
    w_i8 = [[-128 if (n == 0 and k < 8) else rng.randint(-128, 127) for k in range(k_dim)] for n in range(n_dim)]
    sc_i8 = [rng.uniform(0.01, 0.04) for _ in range(n_dim)]
    cases.append(("int8_row", 18, 0, bytes(v & 0xFF for r in w_i8 for v in r), struct.pack(f"<{n_dim}f", *sc_i8), b""))

    # 2) plain8_g32 (149).
    n_g32 = k_dim >> 5
    sc_p8 = [f32_to_ue8m7_ceil(rng.uniform(0.01, 0.05)) for _ in range(n_dim * n_g32)]
    cases.append(("plain8_g32", 149, 0, bytes(v & 0xFF for r in w_i8 for v in r), struct.pack(f"<{len(sc_p8)}H", *sc_p8), b""))

    # 3) int4_g128 (20) symmetric + asymmetric.
    n_g128 = k_dim >> 7
    w_i4 = bytes(rng.randint(0, 255) for _ in range(n_dim * n_g128 * 64))
    sc_i4 = struct.pack(f"<{n_dim * n_g128}f", *[rng.uniform(0.05, 0.15) for _ in range(n_dim * n_g128)])
    zp_i4 = struct.pack(f"<{n_dim * n_g128}f", *[rng.uniform(6.0, 9.5) for _ in range(n_dim * n_g128)])
    cases.append(("int4_g128_sym", 20, 0, w_i4, sc_i4, b""))
    cases.append(("int4_g128_asym", 20, 1, w_i4, sc_i4, zp_i4))

    # 4) int6_g128_peel (210) full + hi4-only peel.
    hi4 = bytes(rng.randint(0, 255) for _ in range(n_dim * n_g128 * 64))
    lo2 = bytes(rng.randint(0, 255) for _ in range(n_dim * n_g128 * 32))
    lo1 = bytes(rng.randint(0, 255) for _ in range(n_dim * n_g128 * 16))
    sc_p = struct.pack(f"<{n_dim * n_g128}H", *[f32_to_ue8m7_ceil(rng.uniform(0.02, 0.07)) for _ in range(n_dim * n_g128)])
    cases.append(("int6_g128_peel", 210, 0, hi4, sc_p, lo2))
    cases.append(("int6_peel_hi4", 210, 0, hi4, sc_p, b""))

    # 5) int7_g128_peel (211) full.
    cases.append(("int7_g128_peel", 211, 0, hi4, sc_p, lo2 + lo1))

    # 6) q8_0 (105): 34B blocks (f16 + 32 s8).
    q8_buf = bytearray()
    for _ in range(n_dim * n_g32):
        q8_buf.extend(struct.pack("<H", f32_to_f16_bits(rng.uniform(0.01, 0.05))))
        q8_buf.extend(bytes(rng.randint(-127, 127) & 0xFF for _ in range(32)))
    cases.append(("q8_0", 105, 0, bytes(q8_buf), b"", b""))

    # 7) q4_0 (100): 18B blocks (f16 + 16 packed bytes).
    q4_buf = bytearray()
    for _ in range(n_dim * n_g32):
        d_bits = f32_to_f16_bits(rng.uniform(0.05, 0.15))
        _ = f16_to_f32(d_bits)
        q4_buf.extend(struct.pack("<H", d_bits))
        q4_buf.extend(bytes(rng.randint(0, 255) for _ in range(16)))
    cases.append(("q4_0", 100, 0, bytes(q4_buf), b"", b""))

    # 8) mxfp4 (12): 32-elem blocks (16B nibbles + 1B E8M0 scale).
    mx_w = bytes(rng.randint(0, 255) for _ in range(n_dim * n_g32 * 16))
    mx_sc = bytes(rng.randint(123, 127) for _ in range(n_dim * n_g32))
    cases.append(("mxfp4", 12, 0, mx_w, mx_sc, b""))

    # 9) nvfp4 (11): 64-elem blocks (36B: d[4] UE4M3 + qs[32]) + aux tensor_scale.
    n_g64 = k_dim >> 6
    nv_buf = bytearray()
    for _ in range(n_dim * n_g64):
        # UE4M3 codes in [32..56] (0.25..2.0), plus edge subnormal/0x7F coverage.
        nv_buf.extend(bytes(rng.choice((0, 4, 32, 40, 48, 56, 127)) for _ in range(4)))
        nv_buf.extend(bytes(rng.randint(0, 255) for _ in range(32)))
    nv_tsc = struct.pack("<f", 0.75)
    cases.append(("nvfp4", 11, 0, bytes(nv_buf), b"", nv_tsc))

    # 10) e8_nestquant_2b (151) & e8_nestquant_3b (152): 1 uint32 / 8 elems + f32 row scale.
    n_e8 = k_dim >> 3
    e8_sc = struct.pack(f"<{n_dim}f", *[rng.uniform(0.4, 0.8) for _ in range(n_dim)])
    e8_2b_w = struct.pack(f"<{n_dim * n_e8}I", *[rng.getrandbits(16) for _ in range(n_dim * n_e8)])
    e8_3b_w = struct.pack(f"<{n_dim * n_e8}I", *[rng.getrandbits(24) for _ in range(n_dim * n_e8)])
    cases.append(("e8_nestquant_2b", 151, 0, e8_2b_w, e8_sc, b""))
    cases.append(("e8_nestquant_3b", 152, 0, e8_3b_w, e8_sc, b""))

    # 11) leech24_g24_2b (153): 1 uint64 (low 48b) / 24 elems + f32 row scale.
    n_l24 = k_dim // 24
    l24_w = struct.pack(f"<{n_dim * n_l24}Q", *[rng.getrandbits(48) for _ in range(n_dim * n_l24)])
    l24_sc = struct.pack(f"<{n_dim}f", *[rng.uniform(0.3, 0.6) for _ in range(n_dim)])
    cases.append(("leech24_g24_2b", 153, 0, l24_w, l24_sc, b""))

    # 12) FITQ2 & FITQ-v1 TILE_16X16 family (all 7 families, bits_l={24,32}, fine_bits={0,1,2,3,4}).
    wc = load_codecs_cfg()["weight_codecs"]
    fq_specs = load_quant_catalog_cfg()["fitq2_specs"]
    n_tiles = (n_dim >> 4) * (k_dim >> 4)
    fq_sc = struct.pack(f"<{n_dim}f", *[rng.uniform(0.4, 0.8) for _ in range(n_dim)])
    for fq_name in ("fq0p5", "fq0p75", "fq1", "fq1p5", "fq2", "fq2p5", "fq3", "fq3p5", "fq4", "fq4p5", "fq5", "fq6", "fitq_t2"):
        cid = int(wc[fq_name]["codec_id"])
        tw = int(fq_specs[fq_name][4]) + int(fq_specs[fq_name][5])
        fq_w = struct.pack(f"<{n_tiles * tw}I", *[rng.getrandbits(32) for _ in range(n_tiles * tw)])
        cases.append((fq_name, cid, 0, fq_w, fq_sc, b""))

    return x_bytes, xs_bytes, cases


def _disassemble_cpu_obj(bld_dir: pathlib.Path, obj_name: str) -> str:
    objs = {p.name: p for p in bld_dir.rglob("cg_cpu_exec_*.o")}
    if obj_name not in objs:
        raise AssertionError(f"Missing compiled object {obj_name} in {sorted(objs)}")
    return subprocess.run(["objdump", "-d", str(objs[obj_name])], check=True, capture_output=True, text=True).stdout


class TestCpuSimdHostFallbackAndGpuParity(unittest.TestCase):
    def test_cmake_per_tu_isa_isolation_no_global_flags(self) -> None:
        cm_tmpl = (REPO_ROOT / "templates" / "backends" / "cuda" / "runtime" / "CMakeLists.txt.tmpl").read_text(encoding="utf-8")
        self.assertNotIn("target_compile_options(${_cg_rt} PRIVATE -mavx", cm_tmpl)
        self.assertIn("set_source_files_properties", cm_tmpl)
        self.assertIn("cg_cpu_exec_avx2.c", cm_tmpl)
        self.assertIn("cg_cpu_exec_avx512.c", cm_tmpl)

        with tempfile.TemporaryDirectory(prefix="cg_cpu_scalar_iso_") as td:
            _, bld_dir = _build_libcg_runtime(pathlib.Path(td))
            dis_scalar = _disassemble_cpu_obj(bld_dir, "cg_cpu_exec_scalar.c.o")
            for forbidden in ("vpdpbusd", "vpmaddubsw", "%ymm", "%zmm"):
                self.assertNotIn(forbidden, dis_scalar, f"scalar TU leaked SIMD instruction/reg: {forbidden}")

    def test_objdump_emits_avx2_vpmaddubsw_and_avx512_vpdpbusd(self) -> None:
        with tempfile.TemporaryDirectory(prefix="cg_cpu_simd_obj_") as td:
            _, bld_dir = _build_libcg_runtime(pathlib.Path(td))
            dis_avx2 = _disassemble_cpu_obj(bld_dir, "cg_cpu_exec_avx2.c.o")
            dis_avx512 = _disassemble_cpu_obj(bld_dir, "cg_cpu_exec_avx512.c.o")
            self.assertIn("vpmaddubsw", dis_avx2, "AVX2 TU missing vpmaddubsw")
            self.assertIn("vpdpbusd", dis_avx512, "AVX-512 VNNI TU missing vpdpbusd")

    def test_live_cpu_isa_dispatch_residual_and_gpu_parity(self) -> None:
        m_dim, n_dim, k_dim = 4, 128, 384
        x_bytes, xs_bytes, cases = _make_codec_cases(m_dim, n_dim, k_dim)
        rng = random.Random(991122)
        res_vals = [rng.uniform(-120.0, 120.0) for _ in range(m_dim * n_dim)]
        res_bytes = struct.pack(f"<{len(res_vals)}f", *res_vals)

        with tempfile.TemporaryDirectory(prefix="cg_cpu_parity_") as td:
            tdir = pathlib.Path(td)
            so_path, _ = _build_libcg_runtime(tdir)

            gpu_exe: pathlib.Path | None = None
            if _has_live_gpu():
                gpu_cu = tdir / "gpu_ref.cu"
                gpu_exe = tdir / "gpu_ref"
                gpu_cu.write_text(_render_gpu_ref_cu(), encoding="utf-8")
                subprocess.run(
                    ["nvcc", "-std=c++17", "-O3", *nvcc_arch_flags("sm_89"), str(gpu_cu), "-o", str(gpu_exe)],
                    check=True,
                    capture_output=True,
                )

            for name, cid, w_flags, w_b, s_b, a_b in cases:
                isa_sc, y_sc = _run_host_subprocess(so_path, "scalar", cid, w_flags, m_dim, n_dim, k_dim, w_b, s_b, a_b, x_bytes, xs_bytes, None, 1.0, False, tdir)
                isa_a2, y_a2 = _run_host_subprocess(so_path, "avx2", cid, w_flags, m_dim, n_dim, k_dim, w_b, s_b, a_b, x_bytes, xs_bytes, None, 1.0, False, tdir)
                isa_a5, y_a5 = _run_host_subprocess(so_path, "avx512", cid, w_flags, m_dim, n_dim, k_dim, w_b, s_b, a_b, x_bytes, xs_bytes, None, 1.0, False, tdir)
                isa_au, y_au = _run_host_subprocess(so_path, "auto", cid, w_flags, m_dim, n_dim, k_dim, w_b, s_b, a_b, x_bytes, xs_bytes, None, 1.0, False, tdir)

                self.assertEqual(isa_sc, "scalar")
                self.assertEqual(isa_a2, "avx2")
                self.assertEqual(isa_a5, "avx512")
                self.assertEqual(isa_au, "avx512")
                self.assertGreaterEqual(_cosine_fp64(y_sc, y_a2), 0.99999, f"{name}: scalar vs avx2")
                self.assertGreaterEqual(_cosine_fp64(y_sc, y_a5), 0.99999, f"{name}: scalar vs avx512")
                self.assertGreaterEqual(_cosine_fp64(y_sc, y_au), 0.99999, f"{name}: scalar vs auto")

                # Verify i8_ue8m7 output path matches FP32 host output.
                _, y_q8 = _run_host_subprocess(so_path, "avx512", cid, w_flags, m_dim, n_dim, k_dim, w_b, s_b, a_b, x_bytes, xs_bytes, None, 1.0, True, tdir)
                self.assertGreaterEqual(_cosine_fp64(y_a5, y_q8), 0.999, f"{name}: fp32 vs i8_ue8m7 output")

                # Verify residual addition (M4): out = mix_scale * (W @ X) + res.
                _, y_res = _run_host_subprocess(so_path, "avx512", cid, w_flags, m_dim, n_dim, k_dim, w_b, s_b, a_b, x_bytes, xs_bytes, res_bytes, 0.75, False, tdir)
                expected_res = [0.75 * y_a5[i] + res_vals[i] for i in range(len(y_a5))]
                self.assertGreaterEqual(_cosine_fp64(expected_res, y_res), 0.99999, f"{name}: residual add mismatch")
                self.assertLess(_cosine_fp64(y_a5, y_res), 0.9999, f"{name}: residual did not affect output")

                if gpu_exe is not None:
                    wp, sp, ap, xp, xsp, rp, op = (tdir / f"g_{name}.{ext}" for ext in ("w", "s", "a", "x", "xs", "r", "out"))
                    wp.write_bytes(w_b)
                    sp.write_bytes(s_b)
                    xp.write_bytes(x_bytes)
                    xsp.write_bytes(xs_bytes)
                    rp.write_bytes(res_bytes)
                    if a_b:
                        ap.write_bytes(a_b)
                    subprocess.run(
                        [
                            str(gpu_exe), str(cid), str(w_flags), str(m_dim), str(n_dim), str(k_dim),
                            "1", "0.75", str(wp), str(sp), (str(ap) if a_b else "-"), str(xp), str(xsp), str(rp), str(op),
                        ],
                        check=True,
                        capture_output=True,
                    )
                    y_gpu = list(struct.unpack(f"<{m_dim * n_dim}f", op.read_bytes()))
                    self.assertGreaterEqual(_cosine_fp64(y_gpu, y_res), 0.999, f"{name}: GPU vs CPU cos failed")
                    self.assertLess(_tail_p999_ratio(y_gpu, y_res), 0.03, f"{name}: GPU vs CPU tail_p999 failed")

    def test_fail_closed_negatives(self) -> None:
        with tempfile.TemporaryDirectory(prefix="cg_cpu_neg_") as td:
            so_path, _ = _build_libcg_runtime(pathlib.Path(td))
            rt = CgHostRuntimeLib(so_path)
            abi = rt.abi
            buf = ctypes.create_string_buffer(4096)
            x = abi.CgActDesc(
                struct_size=ctypes.sizeof(abi.CgActDesc), abi_version=abi.CG_CODEC_ABI_VERSION,
                dtype_id=abi.CG_DTYPE_I8_UE8M7, m_tokens=1, dim=128,
                data_ptr=ctypes.addressof(buf), scales_ptr=ctypes.addressof(buf),
            )
            w = abi.CgWeightDesc(
                struct_size=ctypes.sizeof(abi.CgWeightDesc), abi_version=abi.CG_CODEC_ABI_VERSION,
                codec_id=18, n_rows=16, k_cols=128,
                data_ptr=ctypes.addressof(buf), scales_ptr=ctypes.addressof(buf),
            )
            y = abi.CgActDesc(
                struct_size=ctypes.sizeof(abi.CgActDesc), abi_version=abi.CG_CODEC_ABI_VERSION,
                dtype_id=abi.CG_DTYPE_FP32, m_tokens=1, dim=16,
                data_ptr=ctypes.addressof(buf),
            )
            # NULL descriptor
            lib = rt._lib
            self.assertEqual(lib.cg_linear_exec_host(None, ctypes.byref(w), None, ctypes.byref(y), None), abi.CG_ERR_INVALID_ARG)
            # ABI mismatch
            w_bad_abi = abi.CgWeightDesc.from_buffer_copy(w)
            w_bad_abi.abi_version = 99
            self.assertEqual(rt.linear_exec_host(x, w_bad_abi, y), abi.CG_ERR_ABI_MISMATCH)
            # Unsupported codec
            w_bad_cid = abi.CgWeightDesc.from_buffer_copy(w)
            w_bad_cid.codec_id = 250
            self.assertEqual(rt.linear_exec_host(x, w_bad_cid, y), abi.CG_ERR_INVALID_CODEC)
            # Unsupported dtype
            y_bad_dt = abi.CgActDesc.from_buffer_copy(y)
            y_bad_dt.dtype_id = 99
            self.assertEqual(rt.linear_exec_host(x, w, y_bad_dt), abi.CG_ERR_DTYPE_MISMATCH)
            # Unaligned k_cols (int8_row, nvfp4, leech24, e8, fq3)
            for bad_cid, bad_n, bad_k in ((18, 16, 100), (11, 16, 96), (12, 16, 48), (151, 16, 192), (153, 16, 128), (38, 24, 128)):
                x_bad = abi.CgActDesc.from_buffer_copy(x)
                w_bad = abi.CgWeightDesc.from_buffer_copy(w)
                y_bad = abi.CgActDesc.from_buffer_copy(y)
                x_bad.dim = bad_k
                w_bad.codec_id = bad_cid
                w_bad.n_rows = bad_n
                w_bad.k_cols = bad_k
                y_bad.dim = bad_n
                self.assertEqual(rt.linear_exec_host(x_bad, w_bad, y_bad), abi.CG_ERR_INVALID_ARG, f"align check failed for cid={bad_cid}")
            # Invalid CG_CPU_ISA & unsupported neon on x86_64
            old_isa = os.environ.get("CG_CPU_ISA")
            try:
                os.environ["CG_CPU_ISA"] = "bogus_isa"
                self.assertEqual(rt.linear_exec_host(x, w, y), abi.CG_ERR_INVALID_ARG)
                os.environ["CG_CPU_ISA"] = "neon"
                self.assertEqual(rt.linear_exec_host(x, w, y), abi.CG_ERR_UNSUPPORTED_SM)
            finally:
                if old_isa is None:
                    os.environ.pop("CG_CPU_ISA", None)
                else:
                    os.environ["CG_CPU_ISA"] = old_isa

    def test_pareto_extended_families_cpu_simd_and_live_gpu_parity(self) -> None:
        m_dim, n_dim, k_dim = 1, 64, 256
        rng = random.Random(20260417)
        x_i8 = [rng.randint(-127, 127) for _ in range(k_dim)]
        x_sc_f32 = 0.0375
        x_bytes = bytes(v & 0xFF for v in x_i8)
        xs_bytes = struct.pack("<f", x_sc_f32)
        row_sc = struct.pack(f"<{n_dim}f", *[rng.uniform(0.015, 0.065) for _ in range(n_dim)])

        # (name, cid, w_bytes, s_bytes, a_bytes)
        ext_cases: list[tuple[str, int, bytes, bytes, bytes]] = []
        # 1) EXL3 half-integer (MCG 2.5b=56, MUL1 1.5b=59)
        for nm, cid, two_k in (("exl3_half_mcg_2p5b", 56, 5), ("exl3_half_mul1_1p5b", 59, 3)):
            w_b = bytes(rng.randint(0, 255) for _ in range(n_dim * (k_dim >> 4) * two_k))
            ext_cases.append((nm, cid, w_b, row_sc, b""))
        # 2) QTIP (HYB 2b=66, 3INST 3b=70, XOR_TRELLIS 4b=74)
        for nm, cid, bpw in (("qtip_hyb_2b", 66, 2), ("qtip_3inst_3b", 70, 3), ("xor_trellis_4b", 74, 4)):
            n_tiles = (n_dim >> 4) * (k_dim >> 4)
            w_b = struct.pack(f"<{n_tiles * bpw * 8}I", *[rng.getrandbits(32) for _ in range(n_tiles * bpw * 8)])
            ext_cases.append((nm, cid, w_b, row_sc, b""))
        # 3) ik_llama trellis (iq1_kt=111, iq2_kt=112, iq3_nt=115, iq4_nt=116, formau1=117)
        for nm, cid, bwords in (
            ("iq1_kt", 111, 10), ("iq2_kt", 112, 18), ("iq3_nt", 115, 26), ("iq4_nt", 116, 34), ("formau1", 117, 33),
        ):
            n_w = n_dim * (k_dim >> 8) * bwords
            w_b = struct.pack(f"<{n_w}I", *[rng.getrandbits(32) for _ in range(n_w)])
            ext_cases.append((nm, cid, w_b, row_sc, b""))
        # 4) AQLM / VPTQ (aqlm_2cb_1p5b=154, vptq_res_2b=157)
        cb_i32 = struct.pack("<512I", *[rng.getrandbits(32) for _ in range(512)])
        for nm, cid, bwords in (("aqlm_2cb_1p5b", 154, 6), ("vptq_res_2b", 157, 8)):
            n_w = n_dim * (k_dim >> 7) * bwords
            w_b = struct.pack(f"<{n_w}I", *[rng.getrandbits(32) for _ in range(n_w)])
            ext_cases.append((nm, cid, w_b, row_sc, cb_i32))
        # 5) BMF NanoQuant (0p5b=158 rank=1, 1p0b=160 rank=4), tile_rows=16
        for nm, cid, rank in (("bmf_nanoquant_0p5b", 158, 1), ("bmf_nanoquant_1p0b", 160, 4)):
            n_tiles = n_dim // 16
            u_wpt = (16 * rank + 31) >> 5
            k_w = k_dim >> 5
            u_b = struct.pack(f"<{n_tiles * u_wpt}I", *[rng.getrandbits(32) for _ in range(n_tiles * u_wpt)])
            v_b = struct.pack(f"<{n_tiles * rank * k_w}I", *[rng.getrandbits(32) for _ in range(n_tiles * rank * k_w)])
            al_b = struct.pack(f"<{n_tiles}f", *[rng.uniform(0.02, 0.08) for _ in range(n_tiles)])
            ext_cases.append((nm, cid, u_b, al_b, v_b))

        with tempfile.TemporaryDirectory(prefix="cg_cpu_ext_") as td:
            tdir = pathlib.Path(td)
            so_path, _ = _build_libcg_runtime(tdir)

            gpu_exe: pathlib.Path | None = None
            if _has_live_gpu():
                prims = "\n".join(
                    _extract_tagged(_PRIMS_PATH, "prim", tag)
                    for tag in (
                        "dp4a_s8", "dp4a_u32s32", "ldg_ef_u32_sm80", "exl3_hash", "byte_sum_u8x4",
                        "warp_sum_i32", "warp_max_f32", "ue8m7_to_f32", "f32_to_ue8m7",
                        "quant_s8_cvt_helper", "pack_s8x4_sm80_helper", "load_u32_pad4_stream",
                        "swizzle_xor", "cp_async_base_sm80", "cp_async_l2_sm80", "ldmatrix_x4_sm75",
                        "mma_imma_sm80",
                    )
                )
                skel_dir = REPO_ROOT / "templates" / "backends" / "cuda"
                gpu_src = (
                    "#include <cstdio>\n#include <cstdlib>\n#include <cstdint>\n#include <cuda_runtime.h>\n"
                    "namespace gpu_triage_cg {\n" + prims + "\n}\n"
                    f'#include "{skel_dir / "skel_exl3_half_imma.cuh"}"\n'
                    f'#include "{skel_dir / "skel_qtip_trellis.cuh"}"\n'
                    f'#include "{skel_dir / "skel_ik_trellis.cuh"}"\n'
                    f'#include "{skel_dir / "skel_aqlm_vptq.cuh"}"\n'
                    f'#include "{skel_dir / "skel_bmf_nanoquant.cuh"}"\n'
                    "static void* load_dev(const char* p, size_t* out_sz) {\n"
                    "  if (!p || p[0] == '-') { *out_sz = 0; return nullptr; }\n"
                    "  FILE* f = fopen(p, \"rb\"); fseek(f, 0, SEEK_END); size_t sz = (size_t)ftell(f); rewind(f);\n"
                    "  void* h = malloc(sz ? sz : 1); if (sz) fread(h, 1, sz, f); fclose(f);\n"
                    "  void* d = nullptr; cudaMalloc(&d, sz ? sz : 16); if (sz) cudaMemcpy(d, h, sz, cudaMemcpyHostToDevice);\n"
                    "  free(h); *out_sz = sz; return d;\n"
                    "}\n"
                    "int main(int argc, char** argv) {\n"
                    "  int cid = atoi(argv[1]), n = atoi(argv[2]), k = atoi(argv[3]); float x_sc = strtof(argv[4], nullptr);\n"
                    "  size_t sw=0, ss=0, sa=0, sx=0;\n"
                    "  void* dw = load_dev(argv[5], &sw); void* ds = load_dev(argv[6], &ss);\n"
                    "  void* da = load_dev(argv[7], &sa); void* dx = load_dev(argv[8], &sx);\n"
                    "  int8_t* dyq = nullptr; uint16_t* dysc = nullptr;\n"
                    "  cudaMalloc(&dyq, (size_t)n); cudaMalloc(&dysc, (size_t)(((n+127)>>7) * 2));\n"
                    "  dim3 gx((unsigned)((n + 127) >> 7));\n"
                    "  using namespace gpu_triage_cg;\n"
                    "  if (cid == 56) k_exl3_half_gemv_ue8m7<1,5><<<gx, 128>>>((const uint8_t*)dw, (const float*)ds, (const int8_t*)dx, dyq, dysc, x_sc, n, k, (k>>4)*5);\n"
                    "  else if (cid == 59) k_exl3_half_gemv_ue8m7<2,3><<<gx, 128>>>((const uint8_t*)dw, (const float*)ds, (const int8_t*)dx, dyq, dysc, x_sc, n, k, (k>>4)*3);\n"
                    "  else if (cid == 66) k_qtip_trellis_gemv_ue8m7<0,2><<<gx, 256>>>((const uint32_t*)dw, (const float*)ds, (const int8_t*)dx, dyq, dysc, x_sc, n, k);\n"
                    "  else if (cid == 70) k_qtip_trellis_gemv_ue8m7<1,3><<<gx, 256>>>((const uint32_t*)dw, (const float*)ds, (const int8_t*)dx, dyq, dysc, x_sc, n, k);\n"
                    "  else if (cid == 74) k_qtip_trellis_gemv_ue8m7<2,4><<<gx, 256>>>((const uint32_t*)dw, (const float*)ds, (const int8_t*)dx, dyq, dysc, x_sc, n, k);\n"
                    "  else if (cid == 111) k_ik_trellis_gemv_ue8m7<0><<<gx, 256>>>((const uint32_t*)dw, (const float*)ds, (const int8_t*)dx, dyq, dysc, x_sc, n, k);\n"
                    "  else if (cid == 112) k_ik_trellis_gemv_ue8m7<1><<<gx, 256>>>((const uint32_t*)dw, (const float*)ds, (const int8_t*)dx, dyq, dysc, x_sc, n, k);\n"
                    "  else if (cid == 115) k_ik_trellis_gemv_ue8m7<4><<<gx, 256>>>((const uint32_t*)dw, (const float*)ds, (const int8_t*)dx, dyq, dysc, x_sc, n, k);\n"
                    "  else if (cid == 116) k_ik_trellis_gemv_ue8m7<5><<<gx, 256>>>((const uint32_t*)dw, (const float*)ds, (const int8_t*)dx, dyq, dysc, x_sc, n, k);\n"
                    "  else if (cid == 117) k_ik_trellis_gemv_ue8m7<6><<<gx, 256>>>((const uint32_t*)dw, (const float*)ds, (const int8_t*)dx, dyq, dysc, x_sc, n, k);\n"
                    "  else if (cid == 154) k_aqlm_vptq_gemv_ue8m7<0,0><<<gx, 256>>>((const uint32_t*)dw, (const int32_t*)da, (const float*)ds, (const int8_t*)dx, dyq, dysc, x_sc, 8, n, k);\n"
                    "  else if (cid == 157) k_aqlm_vptq_gemv_ue8m7<1,1><<<gx, 256>>>((const uint32_t*)dw, (const int32_t*)da, (const float*)ds, (const int8_t*)dx, dyq, dysc, x_sc, 8, n, k);\n"
                    "  else if (cid == 158 || cid == 160) {\n"
                    "    int rank = (cid == 158) ? 1 : 4; int kw = k >> 5; int kwp = (kw + 7) & ~7;\n"
                    "    uint32_t* dxb = nullptr; int32_t* dyi = nullptr; float* dxsc = nullptr;\n"
                    "    cudaMalloc(&dxb, (size_t)8 * (size_t)kwp * 4); cudaMalloc(&dyi, (size_t)n * 4); cudaMalloc(&dxsc, 4);\n"
                    "    cudaMemcpy(dxsc, &x_sc, 4, cudaMemcpyHostToDevice);\n"
                    "    k_bmf_bitpack_x<128><<<1, 128>>>((const uint32_t*)dx, dxb, 1, k, kwp);\n"
                    "    k_bmf_bmma_gemm<2, 128><<<(unsigned)((n+15)/16), 128>>>((const uint32_t*)dw, (const uint32_t*)da, dxb, dyi, 1, n, k, kwp, 16, rank);\n"
                    "    k_bmf_epi_ue8m7<128><<<1, 128>>>(dyi, (const float*)ds, dxsc, dyq, dysc, 1, n, 16);\n"
                    "    cudaFree(dxb); cudaFree(dyi); cudaFree(dxsc);\n"
                    "  }\n"
                    "  cudaError_t err = cudaDeviceSynchronize(); if (err != cudaSuccess) { fprintf(stderr, \"CUDA err %d\\n\", (int)err); return 2; }\n"
                    "  int8_t hq[256]; uint16_t hsc[4];\n"
                    "  cudaMemcpy(hq, dyq, (size_t)n, cudaMemcpyDeviceToHost); cudaMemcpy(hsc, dysc, 2, cudaMemcpyDeviceToHost);\n"
                    "  FILE* fo = fopen(argv[9], \"wb\"); fwrite(hq, 1, (size_t)n, fo); fclose(fo);\n"
                    "  FILE* fs = fopen(argv[10], \"wb\"); fwrite(hsc, 2, 1, fs); fclose(fs);\n"
                    "  return 0;\n"
                    "}\n"
                )
                gpu_cu = tdir / "gpu_ext_ref.cu"
                gpu_exe = tdir / "gpu_ext_ref"
                gpu_cu.write_text(gpu_src, encoding="utf-8")
                rc_c = subprocess.run(
                    ["nvcc", "-std=c++17", "-O3", *nvcc_arch_flags("sm_89"), str(gpu_cu), "-o", str(gpu_exe)],
                    capture_output=True, text=True, check=False,
                )
                self.assertEqual(rc_c.returncode, 0, f"gpu_ext_ref.cu compile failed:\n{rc_c.stderr}")

            for name, cid, w_b, s_b, a_b in ext_cases:
                _, y_sc = _run_host_subprocess(so_path, "scalar", cid, 0, m_dim, n_dim, k_dim, w_b, s_b, a_b, x_bytes, xs_bytes, None, 1.0, False, tdir, x_dtype_is_row_f32=True)
                _, y_a2 = _run_host_subprocess(so_path, "avx2", cid, 0, m_dim, n_dim, k_dim, w_b, s_b, a_b, x_bytes, xs_bytes, None, 1.0, False, tdir, x_dtype_is_row_f32=True)
                _, y_a5 = _run_host_subprocess(so_path, "avx512", cid, 0, m_dim, n_dim, k_dim, w_b, s_b, a_b, x_bytes, xs_bytes, None, 1.0, False, tdir, x_dtype_is_row_f32=True)
                self.assertGreaterEqual(_cosine_fp64(y_sc, y_a2), 0.99999, f"{name}: scalar vs avx2")
                self.assertGreaterEqual(_cosine_fp64(y_sc, y_a5), 0.99999, f"{name}: scalar vs avx512")

                if gpu_exe is not None:
                    wp, sp, ap, xp, oq, osc = (tdir / f"ge_{name}.{ext}" for ext in ("w", "s", "a", "x", "oq", "osc"))
                    wp.write_bytes(w_b)
                    sp.write_bytes(s_b)
                    xp.write_bytes(x_bytes)
                    if a_b:
                        ap.write_bytes(a_b)
                    subprocess.run(
                        [str(gpu_exe), str(cid), str(n_dim), str(k_dim), repr(x_sc_f32), str(wp), str(sp), (str(ap) if a_b else "-"), str(xp), str(oq), str(osc)],
                        check=True, capture_output=True,
                    )
                    q_i8 = list(struct.unpack(f"<{n_dim}b", oq.read_bytes()))
                    sc_u16 = list(struct.unpack("<H", osc.read_bytes()))
                    y_gpu = _dequant_ue8m7_rows(q_i8, sc_u16, 1, n_dim)
                    cos_v = _cosine_fp64(y_gpu, y_a5)
                    tp_v = _tail_p999_ratio(y_gpu, y_a5)
                    self.assertGreaterEqual(cos_v, 0.9995, f"{name} (cid={cid}): GPU vs CPU cos={cos_v:.6f}")
                    self.assertLess(tp_v, 0.025, f"{name} (cid={cid}): GPU vs CPU tail_p999={tp_v:.6f}")


if __name__ == "__main__":
    unittest.main()

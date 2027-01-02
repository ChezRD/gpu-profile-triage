"""Host FP64 reference and self-contained CUDA renderer for `skel_svd_residual.cuh`."""
from __future__ import annotations

import math
import struct

from .codegen_core import resolve_template_dir

TEMPLATE_PATH = resolve_template_dir("kernels", "cuda") / "skel_svd_residual.cuh"


def render_svd_residual_cu(*, mode: str = "all", block_threads: int = 128) -> str:
    """Render a self-contained `.cu` wrapper inlining `templates/cuda/skel_svd_residual.cuh`."""
    if block_threads not in (32, 64, 128, 256):
        raise ValueError(f"Unsupported block_threads={block_threads}")
    hdr_src = "\n".join(
        ln for ln in TEMPLATE_PATH.read_text(encoding="utf-8").splitlines()
        if ln.strip() != "#pragma once"
    )
    kernels: dict[str, str] = {
        "vx": (
            f'extern "C" __global__ __launch_bounds__({block_threads}) void k_svd_residual_vx_i8(\n'
            "    const int8_t* __restrict__ x_i8, const void* __restrict__ x_scales_ptr,\n"
            "    const int8_t* __restrict__ svd_v_i8, const float* __restrict__ svd_v_sc_f32,\n"
            "    int8_t* __restrict__ z_i8, float* __restrict__ z_sc_f32,\n"
            "    int32_t m_tokens, int32_t r_rank, int32_t k_cols, int32_t x_sc_is_ue8m7\n"
            ") {\n"
            f"    gpu_triage_cg::svd_residual_vx_i8_impl<{block_threads}>(\n"
            "        x_i8, x_scales_ptr, svd_v_i8, svd_v_sc_f32,\n"
            "        z_i8, z_sc_f32, m_tokens, r_rank, k_cols, x_sc_is_ue8m7\n"
            "    );\n"
            "}\n"
        ),
        "uz_add": (
            f'extern "C" __global__ __launch_bounds__({block_threads}) void k_svd_residual_uz_add_ue8m7(\n'
            "    const int8_t* __restrict__ svd_u_i8, const float* __restrict__ svd_u_sc_f32,\n"
            "    const int8_t* __restrict__ z_i8, const float* __restrict__ z_sc_f32,\n"
            "    int8_t* __restrict__ y_q, uint16_t* __restrict__ y_sc_ue8m7,\n"
            "    int32_t m_tokens, int32_t n_rows, int32_t r_rank, float mix_scale\n"
            ") {\n"
            f"    gpu_triage_cg::svd_residual_uz_add_ue8m7_impl<{block_threads}>(\n"
            "        svd_u_i8, svd_u_sc_f32, z_i8, z_sc_f32,\n"
            "        y_q, y_sc_ue8m7, m_tokens, n_rows, r_rank, mix_scale\n"
            "    );\n"
            "}\n"
        ),
    }
    if mode == "all":
        body = "\n".join(kernels.values())
    elif mode in kernels:
        body = kernels[mode]
    else:
        raise ValueError(f"Unsupported mode={mode!r} (expected 'all', 'vx', or 'uz_add')")
    return f"{hdr_src}\n\n{body}"


def ue8m7_to_f32_host(bits: int) -> float:
    return struct.unpack("<f", struct.pack("<I", (bits & 0xFFFF) << 16))[0]


def f32_to_ue8m7_host(val: float) -> int:
    raw = struct.unpack("<I", struct.pack("<f", float(val)))[0]
    u = 0 if ((raw & 0x80000000) != 0 or raw > 0x7F800000) else raw
    return ((u + 0xFFFF) >> 16) & 0xFFFF


def svd_residual_linear_fp64(
    x_rows: list[list[float]],
    y_base_rows: list[list[float]],
    svd_u_rows: list[list[float]],
    svd_v_rows: list[list[float]],
    *,
    mix_scale: float = 1.0,
) -> list[list[float]]:
    """Exact CPU FP64 reference for `Y_final = Y_base + mix_scale * U (V^T X)`."""
    if not x_rows:
        return []
    m_tokens = len(x_rows)
    k_cols = len(x_rows[0])
    r_rank = len(svd_v_rows)
    n_rows = len(svd_u_rows)
    out: list[list[float]] = []
    for m in range(m_tokens):
        xm = x_rows[m]
        z = [sum(float(xm[k]) * float(svd_v_rows[t][k]) for k in range(k_cols)) for t in range(r_rank)]
        ym: list[float] = []
        for n in range(n_rows):
            res = sum(float(svd_u_rows[n][t]) * z[t] for t in range(r_rank))
            ym.append(float(y_base_rows[m][n]) + float(mix_scale) * res)
        out.append(ym)
    return out


def svd_cosine_and_tail_p999(got: list[float], ref: list[float]) -> tuple[float, float]:
    """Return `(cosine_similarity, tail_p999_ratio)` between flattened GPU and FP64 vectors."""
    if len(got) != len(ref) or not ref:
        raise ValueError("got/ref length mismatch or empty")
    dot = sum(g * r for g, r in zip(got, ref, strict=True))
    ng = sum(g * g for g in got)
    nr = sum(r * r for r in ref)
    cos_v = dot / math.sqrt(ng * nr) if ng > 0.0 and nr > 0.0 else 0.0
    denom = max(math.sqrt(nr / len(ref)), 1e-6)
    ratios = sorted(abs(g - r) / denom for g, r in zip(got, ref, strict=True))
    idx = min(len(ratios) - 1, int(0.999 * len(ratios)))
    return cos_v, ratios[idx]

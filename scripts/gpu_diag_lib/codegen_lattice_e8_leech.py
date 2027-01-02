"""Self-contained renderer and exact CPU FP64 references for `skel_lattice_e8_leech.cuh`."""
from __future__ import annotations

import math
import re
import struct

from .codegen_core import resolve_template_dir
from .codegen_encode_lattice_bmf import (
    e8_decode_k_fp64,
    e8_unpack_index,
    leech24_decode48,
)

TEMPLATE_PATH = resolve_template_dir("kernels", "cuda") / "skel_lattice_e8_leech.cuh"
PRIMS_PATH = resolve_template_dir("kernels", "cuda") / "arch_primitives.cuh"

_REQUIRED_PRIMS: tuple[str, ...] = (
    "dp4a_s8",
    "ldg_ef_u32_sm80",
    "warp_sum_i32",
    "ue8m7_to_f32",
    "f32_to_ue8m7",
    "mma_imma_sm80",
    "swizzle_xor",
    "cp_async_base_sm80",
    "cp_async_l2_sm80",
    "ldmatrix_x4_sm75",
    "imma_r9_stage_x_k64",
    "imma_r9_epilogue_ue8m7",
)

_MODES: tuple[str, ...] = ("all", "e8_2b_gemv", "e8_3b_gemv", "e8_2b_imma", "e8_3b_imma", "leech24_gemv", "leech24_imma")


def _extract_prim(prims_src: str, tag: str) -> str:
    m = re.search(rf"// @prim:begin {re.escape(tag)}\r?\n(.*?)\r?\n// @prim:end {re.escape(tag)}", prims_src, re.DOTALL)
    if m is None:
        raise RuntimeError(f"Missing `@prim` block `{tag}` in {PRIMS_PATH}")
    return m.group(1)


_MODE_SECTIONS: dict[str, tuple[str, ...]] = {
    "e8_2b_gemv": ("lattice_div_pow2", "lattice_e8_dec", "lattice_epi_ue8m7", "lattice_e8_gemv_impl", "lattice_e8_gemv"),
    "e8_3b_gemv": ("lattice_div_pow2", "lattice_e8_dec", "lattice_epi_ue8m7", "lattice_e8_gemv_impl", "lattice_e8_gemv"),
    "e8_2b_imma": ("lattice_div_pow2", "lattice_e8_dec", "lattice_epi_ue8m7", "lattice_imma_epi", "lattice_e8_imma_impl", "lattice_e8_imma"),
    "e8_3b_imma": ("lattice_div_pow2", "lattice_e8_dec", "lattice_epi_ue8m7", "lattice_imma_epi", "lattice_e8_imma_impl", "lattice_e8_imma"),
    "leech24_gemv": ("lattice_div_pow2", "lattice_leech24_dec", "lattice_epi_ue8m7", "lattice_leech24_gemv_impl", "lattice_leech24_gemv"),
    "leech24_imma": ("lattice_div_pow2", "lattice_leech24_dec", "lattice_epi_ue8m7", "lattice_imma_epi", "lattice_leech24_imma_impl", "lattice_leech24_imma"),
}


def render_lattice_e8_leech_cu(*, mode: str = "all", emit_inst: bool = True) -> str:
    """Render a self-contained `.cu` inlining required `@prim` blocks + `skel_lattice_e8_leech.cuh`."""
    if mode not in _MODES:
        raise ValueError(f"Unsupported mode={mode!r} (expected one of {_MODES})")
    prims_src = PRIMS_PATH.read_text(encoding="utf-8")
    prim_body = "\n\n".join(_extract_prim(prims_src, tag) for tag in _REQUIRED_PRIMS)
    skel_raw = TEMPLATE_PATH.read_text(encoding="utf-8")
    if mode == "all":
        skel_body = "\n".join(ln for ln in skel_raw.splitlines() if ln.strip() != "#pragma once")
    else:
        parts: list[str] = []
        for sec in _MODE_SECTIONS[mode]:
            m = re.search(rf"// @section:begin {sec}\r?\n(.*?)\r?\n// @section:end {sec}", skel_raw, re.DOTALL)
            if m is None:
                raise RuntimeError(f"Missing `@section` `{sec}` in {TEMPLATE_PATH}")
            parts.append(m.group(0))
        skel_body = "#include <cstdint>\n#include <math.h>\n\nnamespace gpu_triage_cg {\n\n" + "\n\n".join(parts) + "\n\n}  // namespace gpu_triage_cg\n"
    merged = skel_body.replace("namespace gpu_triage_cg {", "namespace gpu_triage_cg {\n\n" + prim_body + "\n", 1)
    if not emit_inst:
        return merged + "\n"
    insts: list[str] = []
    for bits in (2, 3):
        if mode in ("all", f"e8_{bits}b_gemv"):
            insts.append(
                f"template __global__ void gpu_triage_cg::k_lattice_e8_gemv_ue8m7<{bits}>("
                "const uint32_t*, const float*, const int8_t*, int8_t*, uint16_t*, float, int32_t, int32_t);"
            )
        if mode in ("all", f"e8_{bits}b_imma"):
            insts.append(
                f"template __global__ void gpu_triage_cg::k_lattice_e8_imma_ue8m7<{bits}>("
                "const uint32_t*, const float*, const int8_t*, const float*, int8_t*, uint16_t*, int32_t, int32_t, int32_t);"
            )
    return merged + ("\n\n" + "\n".join(insts) if insts else "") + "\n"


def ue8m7_to_f32_host(bits: int) -> float:
    return struct.unpack("<f", struct.pack("<I", (bits & 0xFFFF) << 16))[0]


def e8_matmul_fp64(
    w_packed_rows: list[list[int]],
    row_scales: list[float],
    x_rows: list[list[int]],
    x_scales: list[float],
    bits: int,
) -> list[list[float]]:
    """Exact CPU FP64 reference matching `k_lattice_e8_{gemv,imma}_ue8m7<bits>`."""
    n_rows = len(w_packed_rows)
    w_dec: list[list[float]] = []
    for r in range(n_rows):
        sc = float(row_scales[r])
        row_f: list[float] = []
        for pk in w_packed_rows[r]:
            z = e8_decode_k_fp64(e8_unpack_index(pk, bits), bits)
            row_f.extend(v * sc for v in z)
        w_dec.append(row_f)
    out: list[list[float]] = []
    for m, xr in enumerate(x_rows):
        xs = float(x_scales[m])
        out.append([sum(float(xr[k]) * w_dec[n][k] for k in range(len(xr))) * xs for n in range(n_rows)])
    return out


def leech24_matmul_fp64(
    w_packed_rows: list[list[int]],
    row_scales: list[float],
    x_rows: list[list[int]],
    x_scales: list[float],
) -> list[list[float]]:
    """Exact CPU FP64 reference matching `k_lattice_leech24_{gemv,imma}_ue8m7`."""
    n_rows = len(w_packed_rows)
    w_dec: list[list[float]] = []
    for r in range(n_rows):
        sc = float(row_scales[r])
        row_f: list[float] = []
        for cw in w_packed_rows[r]:
            row_f.extend(float(v) * sc for v in leech24_decode48(cw))
        w_dec.append(row_f)
    out: list[list[float]] = []
    for m, xr in enumerate(x_rows):
        xs = float(x_scales[m])
        out.append([sum(float(xr[k]) * w_dec[n][k] for k in range(len(xr))) * xs for n in range(n_rows)])
    return out


def lattice_cos_and_tail_p999(got: list[float], ref: list[float]) -> tuple[float, float]:
    dot = sum(g * r for g, r in zip(got, ref, strict=True))
    ng = sum(g * g for g in got)
    nr = sum(r * r for r in ref)
    cos_v = dot / math.sqrt(ng * nr) if ng > 0.0 and nr > 0.0 else 0.0
    denom = max(math.sqrt(nr / len(ref)), 1e-6)
    ratios = sorted(abs(g - r) / denom for g, r in zip(got, ref, strict=True))
    return cos_v, ratios[min(len(ratios) - 1, int(0.999 * len(ratios)))]

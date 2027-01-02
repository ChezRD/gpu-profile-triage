"""Self-contained CUDA renderer and exact CPU FP64 references for `templates/cuda/skel_int67_ksplit.cuh`."""
from __future__ import annotations

import math
import struct

from .codegen_core import resolve_template_dir
from .codegen_encode_scalar import (
    _parse_tagged_blocks,
    decode_int6_peel_planes,
    decode_int7_peel_planes,
    f32_to_ue8m7_ceil,
    ue8m7_to_f32,
)

TEMPLATE_PATH = resolve_template_dir("kernels", "cuda") / "skel_int67_ksplit.cuh"

PEEL_MODES: tuple[int, ...] = (6, 4, 40, 7, 76, 74, 70)

_SECTION_SPECS: dict[str, tuple[tuple[str, ...], str]] = {
    "gemv_peel": (
        ("i67_core", "i67_pack4", "i67_warp_f32", "i67_peel_unpack", "i67_gemv_hlp", "i67_peel_gemv_hlp", "i67_gemv_peel_impl", "i67_gemv_peel"),
        (
            "template __global__ void gpu_triage_cg::k_int67_peel_gemv_ue8m7<{mode}, {t}>("
            "const uint32_t*, const uint32_t*, const uint32_t*, const uint16_t*, "
            "const int8_t*, const uint16_t*, int8_t*, uint16_t*, int, int);"
        ),
    ),
    "imma_peel": (
        ("i67_core", "i67_peel_unpack", "i67_imma_core", "i67_cp_async", "i67_imma_ue8m7", "i67_peel_imma_hlp", "i67_imma_peel_impl", "i67_imma_peel"),
        (
            "template __global__ void gpu_triage_cg::k_int67_peel_imma_ue8m7<{mode}, {t}>("
            "const uint32_t*, const uint32_t*, const uint32_t*, const uint16_t*, "
            "const int8_t*, const uint16_t*, int8_t*, uint16_t*, int, int, int);"
        ),
    ),
    "imma_peel_raw": (
        ("i67_core", "i67_peel_unpack", "i67_imma_core", "i67_cp_async", "i67_imma_ue8m7", "i67_peel_imma_hlp", "i67_imma_peel_raw"),
        (
            "template __global__ void gpu_triage_cg::k_int67_peel_imma_raw<{mode}, {stages}>("
            "const uint32_t*, const uint32_t*, const uint32_t*, const int8_t*, int32_t*, int, int, int);"
        ),
    ),
    "ksplit_gemv": (
        ("i67_core", "i67_pack4", "i67_w4_unpack", "i67_gemv_hlp", "i67_w8_w4_ksplit_gemv_impl", "i67_w8_w4_ksplit_gemv"),
        (
            "template __global__ void gpu_triage_cg::k_w8_w4_ksplit_gemv_ue8m7<{t}>("
            "const uint32_t*, const uint16_t*, const uint32_t*, const uint16_t*, "
            "const int8_t*, const uint16_t*, int8_t*, uint16_t*, int, int, int);"
        ),
    ),
    "ksplit_imma": (
        ("i67_core", "i67_w4_unpack", "i67_imma_core", "i67_imma_ue8m7", "i67_w8_w4_ksplit_imma_impl", "i67_w8_w4_ksplit_imma"),
        (
            "template __global__ void gpu_triage_cg::k_w8_w4_ksplit_imma_ue8m7<{t}>("
            "const uint32_t*, const uint16_t*, const uint32_t*, const uint16_t*, "
            "const int8_t*, const uint16_t*, int8_t*, uint16_t*, int, int, int, int);"
        ),
    ),
    "norm_perm": (
        ("i67_core", "i67_pack4", "i67_warp_f32", "i67_norm_quant_perm_k_sort"),
        (
            "template __global__ void gpu_triage_cg::k_norm_quant_perm_k_sort<{t}>("
            "const float*, const float*, const int32_t*, int8_t*, uint16_t*, int, int, float);"
        ),
    ),
    "sm120": (
        ("i67_core", "i67_imma_core", "i67_cp_async", "i67_imma_ue8m7", "i67_w8_fp4_ksplit_sm120"),
        "",
    ),
}

INT67_SECTIONS: tuple[str, ...] = tuple(_SECTION_SPECS.keys())


def render_int67_ksplit_cu(
    *,
    section: str = "all_sm89",
    mode: int = 6,
    block_threads: int = 256,
    stages: int = 2,
    emit_inst: bool = True,
) -> str:
    """Render a self-contained `.cu` inlining `skel_int67_ksplit.cuh` (safe for Docker faial/ptxas/hygiene)."""
    if block_threads not in (32, 64, 128, 256, 512, 1024):
        raise ValueError(f"Unsupported block_threads={block_threads}")
    if mode not in PEEL_MODES:
        raise ValueError(f"Unsupported mode={mode} (expected one of {PEEL_MODES})")
    if stages not in (2, 3):
        raise ValueError(f"Unsupported stages={stages}")

    secs = _parse_tagged_blocks(TEMPLATE_PATH.read_text(encoding="utf-8"), "section")
    if section == "all_sm89":
        chosen = [
            "i67_core",
            "i67_pack4",
            "i67_warp_f32",
            "i67_peel_unpack",
            "i67_w4_unpack",
            "i67_gemv_hlp",
            "i67_peel_gemv_hlp",
            "i67_imma_core",
            "i67_cp_async",
            "i67_imma_ue8m7",
            "i67_peel_imma_hlp",
            "i67_gemv_peel_impl",
            "i67_gemv_peel",
            "i67_imma_peel_impl",
            "i67_imma_peel",
            "i67_imma_peel_raw",
            "i67_w8_w4_ksplit_gemv_impl",
            "i67_w8_w4_ksplit_gemv",
            "i67_w8_w4_ksplit_imma_impl",
            "i67_w8_w4_ksplit_imma",
            "i67_norm_quant_perm_k_sort",
        ]
        insts: list[str] = []
        if emit_inst:
            for pm in (6, 4, 40, 7, 76, 74, 70):
                insts.append(_SECTION_SPECS["gemv_peel"][1].format(mode=pm, t=1024))
                insts.append(_SECTION_SPECS["imma_peel"][1].format(mode=pm, t=256))
            insts.append(_SECTION_SPECS["imma_peel_raw"][1].format(mode=6, stages=2))
            insts.append(_SECTION_SPECS["imma_peel_raw"][1].format(mode=7, stages=2))
            insts.append(_SECTION_SPECS["ksplit_gemv"][1].format(t=block_threads))
            insts.append(_SECTION_SPECS["ksplit_imma"][1].format(t=256))
            insts.append(_SECTION_SPECS["norm_perm"][1].format(t=block_threads))
    elif section in _SECTION_SPECS:
        sec_names, tmpl = _SECTION_SPECS[section]
        chosen = list(sec_names)
        insts = []
        if emit_inst and tmpl:
            insts.append(tmpl.format(mode=mode, t=block_threads, stages=stages))
    else:
        raise ValueError(f"Unsupported section={section!r} (expected one of {(*INT67_SECTIONS, 'all_sm89')})")

    parts = [
        "#include <cstdint>",
        "#include <math.h>",
        "",
        "namespace gpu_triage_cg {",
        "",
        *[secs[name] for name in chosen],
        "",
        "} // namespace gpu_triage_cg",
        "",
        *insts,
        "",
    ]
    return "\n".join(parts)


def encode_int6_peel_planes_fp64(rows: list[list[float]]) -> tuple[bytes, bytes, list[int]]:
    """Exact CPU FP64 encoder matching `k_quant_encode_int6_g128_peel` (`skel_encode_lattice_scalar.cuh`)."""
    k_cols = len(rows[0])
    hi_b = bytearray()
    lo2_b = bytearray()
    scales: list[int] = []
    for row in rows:
        for g in range(0, k_cols, 128):
            blk = row[g : g + 128]
            amax = max(abs(x) for x in blk)
            sc_u16 = f32_to_ue8m7_ceil(amax / 31.0)
            sc = ue8m7_to_f32(sc_u16)
            inv_sc = (1.0 / sc) if sc > 0.0 else 0.0
            scales.append(sc_u16)
            us = [max(-32, min(31, round(x * inv_sc))) + 32 for x in blk]
            for j in range(0, 128, 2):
                hi_b.append(((us[j] >> 2) & 0xF) | (((us[j + 1] >> 2) & 0xF) << 4))
            for j in range(0, 128, 4):
                lo2_b.append(
                    (us[j] & 3) | ((us[j + 1] & 3) << 2) | ((us[j + 2] & 3) << 4) | ((us[j + 3] & 3) << 6)
                )
    return bytes(hi_b), bytes(lo2_b), scales


def encode_int7_peel_planes_fp64(rows: list[list[float]]) -> tuple[bytes, bytes, bytes, list[int]]:
    """Exact CPU FP64 encoder matching `k_quant_encode_int7_g128_peel` (`skel_encode_lattice_scalar.cuh`)."""
    k_cols = len(rows[0])
    hi_b = bytearray()
    lo2_b = bytearray()
    lo1_b = bytearray()
    scales: list[int] = []
    for row in rows:
        for g in range(0, k_cols, 128):
            blk = row[g : g + 128]
            amax = max(abs(x) for x in blk)
            sc_u16 = f32_to_ue8m7_ceil(amax / 63.0)
            sc = ue8m7_to_f32(sc_u16)
            inv_sc = (1.0 / sc) if sc > 0.0 else 0.0
            scales.append(sc_u16)
            us = [max(-64, min(63, round(x * inv_sc))) + 64 for x in blk]
            for j in range(0, 128, 2):
                hi_b.append(((us[j] >> 3) & 0xF) | (((us[j + 1] >> 3) & 0xF) << 4))
            for j in range(0, 128, 4):
                lo2_b.append(
                    (((us[j] >> 1) & 3) << 0)
                    | (((us[j + 1] >> 1) & 3) << 2)
                    | (((us[j + 2] >> 1) & 3) << 4)
                    | (((us[j + 3] >> 1) & 3) << 6)
                )
            for j in range(0, 128, 8):
                b = 0
                for s in range(8):
                    b |= (us[j + s] & 1) << s
                lo1_b.append(b)
    return bytes(hi_b), bytes(lo2_b), bytes(lo1_b), scales


def encode_w8_w4_ksplit_fp64(
    rows: list[list[float]], k_split: int, *, perm_idx: list[int] | None = None
) -> tuple[bytes, list[int], bytes, list[int], list[list[float]]]:
    """Exact CPU FP64 encoder matching `k_quant_encode_w8_w4_ksplit` (`skel_encode_lattice_scalar.cuh`)."""
    k_cols = len(rows[0])
    w8_b = bytearray()
    w8_sc: list[int] = []
    w4_b = bytearray()
    w4_sc: list[int] = []
    dec_rows: list[list[float]] = []
    for row in rows:
        src = [row[p] for p in perm_idx] if perm_idx is not None else row
        drow: list[float] = []
        for g in range(0, k_split, 128):
            blk = src[g : g + 128]
            amax = max(abs(x) for x in blk)
            sc_u16 = f32_to_ue8m7_ceil(amax / 127.0)
            sc = ue8m7_to_f32(sc_u16)
            inv_sc = (1.0 / sc) if sc > 0.0 else 0.0
            w8_sc.append(sc_u16)
            for x in blk:
                q = max(-127, min(127, round(x * inv_sc)))
                w8_b.append(q & 0xFF)
                drow.append(float(q) * sc)
        for g in range(k_split, k_cols, 128):
            blk = src[g : g + 128]
            amax = max(abs(x) for x in blk)
            sc_u16 = f32_to_ue8m7_ceil(amax / 7.0)
            sc = ue8m7_to_f32(sc_u16)
            inv_sc = (1.0 / sc) if sc > 0.0 else 0.0
            w4_sc.append(sc_u16)
            us = [max(-8, min(7, round(x * inv_sc))) + 8 for x in blk]
            for j in range(0, 128, 2):
                w4_b.append((us[j] & 0xF) | ((us[j + 1] & 0xF) << 4))
            for u in us:
                drow.append(float(u - 8) * sc)
        dec_rows.append(drow)
    return bytes(w8_b), w8_sc, bytes(w4_b), w4_sc, dec_rows


def quant_i8_ue8m7_fp64(rows: list[list[float]]) -> tuple[list[list[int]], list[int], list[list[float]]]:
    """Quantize FP64 rows to i8_ue8m7 (128-element groups)."""
    k_cols = len(rows[0])
    q_rows: list[list[int]] = []
    sc_all: list[int] = []
    dec_rows: list[list[float]] = []
    for row in rows:
        qr: list[int] = []
        dr: list[float] = []
        for g in range(0, k_cols, 128):
            blk = row[g : g + 128]
            amax = max(abs(x) for x in blk)
            sc_u16 = f32_to_ue8m7_ceil(amax / 127.0) if amax > 0.0 else 0
            sc = ue8m7_to_f32(sc_u16)
            inv_sc = (1.0 / sc) if sc > 0.0 else 0.0
            sc_all.append(sc_u16)
            for x in blk:
                q = max(-127, min(127, round(x * inv_sc)))
                qr.append(q)
                dr.append(float(q) * sc)
        q_rows.append(qr)
        dec_rows.append(dr)
    return q_rows, sc_all, dec_rows


def rmsnorm_quant_perm_fp64(
    x_rows: list[list[float]],
    gamma: list[float],
    perm_idx: list[int] | None,
    eps: float = 1e-6,
) -> tuple[list[list[int]], list[int], list[list[float]]]:
    """Exact CPU FP64 reference matching `k_norm_quant_perm_k_sort`."""
    k_cols = len(x_rows[0])
    normed: list[list[float]] = []
    for row in x_rows:
        inv_rms = 1.0 / math.sqrt(sum(v * v for v in row) / k_cols + eps)
        if perm_idx is None:
            normed.append([row[c] * gamma[c] * inv_rms for c in range(k_cols)])
        else:
            normed.append([row[p] * gamma[p] * inv_rms for p in perm_idx])
    return quant_i8_ue8m7_fp64(normed)


def dequant_i8_ue8m7_matrix(q_bytes: bytes, scales_u16: list[int], m_dim: int, n_dim: int) -> list[list[float]]:
    n_grp = n_dim // 128
    out: list[list[float]] = []
    for m in range(m_dim):
        row: list[float] = []
        base = m * n_dim
        for n in range(n_dim):
            qb = struct.unpack_from("<b", q_bytes, base + n)[0]
            sc = ue8m7_to_f32(scales_u16[m * n_grp + (n >> 7)])
            row.append(float(qb) * sc)
        out.append(row)
    return out


def matmul_fp64(x_rows: list[list[float]], w_rows: list[list[float]]) -> list[list[float]]:
    return [[sum(a * b for a, b in zip(xr, wr, strict=True)) for wr in w_rows] for xr in x_rows]


def decode_peel_mode_fp64(
    hi4: bytes, lo2: bytes, lo1: bytes, scales_u16: list[int], n_rows: int, k_cols: int, mode: int
) -> list[list[float]]:
    if mode == 6:
        return decode_int6_peel_planes(hi4, lo2, scales_u16, n_rows, k_cols, peel_hi4_only=False)
    if mode == 4:
        return decode_int6_peel_planes(hi4, lo2, scales_u16, n_rows, k_cols, peel_hi4_only=True)
    if mode == 7:
        return decode_int7_peel_planes(hi4, lo2, lo1, scales_u16, n_rows, k_cols, peel_mode="full")
    if mode == 76:
        return decode_int7_peel_planes(hi4, lo2, lo1, scales_u16, n_rows, k_cols, peel_mode="int6")
    if mode == 74:
        return decode_int7_peel_planes(hi4, lo2, lo1, scales_u16, n_rows, k_cols, peel_mode="hi4")
    raise ValueError(f"Unsupported peel decode mode={mode}")


def cosine_sim_fp64(ref: list[float], est: list[float]) -> float:
    dot = sum(a * b for a, b in zip(ref, est, strict=True))
    nr = math.sqrt(sum(a * a for a in ref))
    ne = math.sqrt(sum(b * b for b in est))
    if nr == 0.0 and ne == 0.0:
        return 1.0
    if nr == 0.0 or ne == 0.0:
        return 0.0
    return dot / (nr * ne)


def tail_p999_ratio_fp64(ref: list[float], est: list[float]) -> float:
    rms = math.sqrt(sum(v * v for v in ref) / max(len(ref), 1))
    if rms <= 1e-18:
        return 0.0
    errs = sorted(abs(a - b) / rms for a, b in zip(ref, est, strict=True))
    idx = min(len(errs) - 1, int(0.999 * (len(errs) - 1)))
    return errs[idx]

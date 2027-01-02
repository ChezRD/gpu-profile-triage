"""Self-contained renderer and exact CPU FP64 references for `templates/cuda/skel_exl3_half_imma.cuh`."""
from __future__ import annotations

import re
import struct

from .codegen_core import resolve_template_dir

TEMPLATE_PATH = resolve_template_dir("kernels", "cuda") / "skel_exl3_half_imma.cuh"
PRIMS_PATH = resolve_template_dir("kernels", "cuda") / "arch_primitives.cuh"

VALID_CBS: tuple[int, ...] = (1, 2)
VALID_TWO_KS: tuple[int, ...] = (3, 5, 7, 9)

EXL3_HALF_MCG_SCALE = 0.03125
EXL3_HALF_MUL1_SCALE = 4.0 / 147.7

_REQUIRED_PRIMS: tuple[str, ...] = (
    "dp4a_s8",
    "ldg_ef_u32_sm80",
    "exl3_hash",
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


def _extract_prim(prims_src: str, tag: str) -> str:
    pat = re.compile(
        rf"// @prim:begin {re.escape(tag)}\r?\n(.*?)\r?\n// @prim:end {re.escape(tag)}",
        re.DOTALL,
    )
    m = pat.search(prims_src)
    if m is None:
        raise RuntimeError(f"Missing `@prim` block `{tag}` in {PRIMS_PATH}")
    return m.group(1)


def render_exl3_half_cu(
    *,
    cb: int | None = None,
    two_k: int | None = None,
    mode: str = "all",
    emit_inst: bool = True,
) -> str:
    """Render a self-contained `.cu` inlining required `@prim` blocks + `skel_exl3_half_imma.cuh`."""
    if mode not in ("all", "gemv", "imma"):
        raise ValueError(f"Unsupported mode={mode!r}")
    cbs = VALID_CBS if cb is None else (int(cb),)
    two_ks = VALID_TWO_KS if two_k is None else (int(two_k),)
    for c in cbs:
        if c not in VALID_CBS:
            raise ValueError(f"Unsupported cb={c} (expected one of {VALID_CBS})")
    for tk in two_ks:
        if tk not in VALID_TWO_KS:
            raise ValueError(f"Unsupported two_k={tk} (expected one of {VALID_TWO_KS})")

    prims_src = PRIMS_PATH.read_text(encoding="utf-8")
    prim_body = "\n\n".join(_extract_prim(prims_src, tag) for tag in _REQUIRED_PRIMS)
    skel_src = TEMPLATE_PATH.read_text(encoding="utf-8")
    skel_body = "\n".join(line for line in skel_src.splitlines() if line.strip() != "#pragma once")
    merged = skel_body.replace(
        "namespace gpu_triage_cg {",
        "namespace gpu_triage_cg {\n\n" + prim_body + "\n",
        1,
    )
    if not emit_inst:
        return merged + "\n"
    insts: list[str] = []
    for c in cbs:
        for tk in two_ks:
            if mode in ("all", "gemv"):
                insts.append(
                    f"template __global__ void gpu_triage_cg::k_exl3_half_gemv_ue8m7<{c}, {tk}>("
                    "const uint8_t*, const float*, const int8_t*, int8_t*, uint16_t*, float, int, int, int);",
                )
            if mode in ("all", "imma"):
                insts.append(
                    f"template __global__ void gpu_triage_cg::k_exl3_half_imma_ue8m7<{c}, {tk}>("
                    "const uint8_t*, const float*, const int8_t*, const float*, int8_t*, uint16_t*, int, int, int, int);",
                )
    return merged + "\n\n" + "\n".join(insts) + "\n"


def _mcg_h2i(h: int) -> int:
    e = ((h >> 10) & 0x1F) - 12
    m = (1024 + (h & 0x3FF)) << e
    return -m if (h & 0x8000) else m


def exl3_half_decode_s8(idx16: int, cb: int) -> int:
    idx16 &= 0xFFFF
    if cb == 1:
        xh = (idx16 * 0xCBAC1FED) & 0xFFFFFFFF
        xh = ((xh & 0x8FFF8FFF) ^ 0x3B603B60) & 0xFFFFFFFF
        s = _mcg_h2i(xh & 0xFFFF) + _mcg_h2i(xh >> 16)
        return (s + 128) >> 8
    if cb == 2:
        h = (idx16 * 0x83DCD12D) & 0xFFFFFFFF
        bs = (h & 0xFF) + ((h >> 8) & 0xFF) + ((h >> 16) & 0xFF) + ((h >> 24) & 0xFF)
        q = (bs - 510 + 2) >> 2
        return max(-127, min(127, q))
    raise ValueError(f"Unsupported cb={cb}")


def exl3_half_cb_scale(cb: int) -> float:
    return EXL3_HALF_MCG_SCALE if cb == 1 else EXL3_HALF_MUL1_SCALE


def exl3_half_extract_idx16(row_bytes: bytes, tile_base: int, elem_in_tile: int, two_k: int) -> int:
    tile_bytes = two_k
    bit_off = (elem_in_tile * two_k) >> 1
    b_off = bit_off >> 3
    sh = bit_off & 7
    w = 0
    for i in range(4):
        pos = (b_off + i) % tile_bytes
        w |= row_bytes[tile_base + pos] << (i * 8)
    return (w >> sh) & 0xFFFF


def exl3_half_decode_tile_s8(row_bytes: bytes, tile_idx: int, cb: int, two_k: int) -> list[int]:
    tile_base = tile_idx * two_k
    return [exl3_half_decode_s8(exl3_half_extract_idx16(row_bytes, tile_base, j, two_k), cb) for j in range(16)]


def exl3_half_decode_matrix_s8(w_packed: bytes, n_dim: int, k_dim: int, row_stride: int, cb: int, two_k: int) -> list[list[int]]:
    n_tiles = k_dim >> 4
    rows: list[list[int]] = []
    for n in range(n_dim):
        rb = w_packed[n * row_stride : (n + 1) * row_stride]
        row: list[int] = []
        for t in range(n_tiles):
            row.extend(exl3_half_decode_tile_s8(rb, t, cb, two_k))
        rows.append(row)
    return rows


def exl3_half_matmul_fp64(
    w_packed: bytes,
    row_scales: list[float],
    x_i8: list[list[int]],
    x_scales: list[float],
    n_dim: int,
    k_dim: int,
    row_stride: int,
    cb: int,
    two_k: int,
) -> list[list[float]]:
    w_s8 = exl3_half_decode_matrix_s8(w_packed, n_dim, k_dim, row_stride, cb, two_k)
    cb_sc = exl3_half_cb_scale(cb)
    out: list[list[float]] = []
    for m, x_row in enumerate(x_i8):
        xs = float(x_scales[m]) * cb_sc
        y_row: list[float] = []
        for n in range(n_dim):
            wn = w_s8[n]
            acc = sum(wn[k] * x_row[k] for k in range(k_dim))
            y_row.append(float(acc) * float(row_scales[n]) * xs)
        out.append(y_row)
    return out


def ue8m7_to_f32(bits: int) -> float:
    return float(struct.unpack("<f", struct.pack("<I", (bits & 0xFFFF) << 16))[0])


def dequant_i8_ue8m7_rows(q_i8: list[int], scales_u16: list[int], m_dim: int, n_dim: int) -> list[list[float]]:
    n_groups = (n_dim + 127) >> 7
    out: list[list[float]] = []
    for m in range(m_dim):
        row: list[float] = []
        for n in range(n_dim):
            sc = ue8m7_to_f32(scales_u16[m * n_groups + (n >> 7)])
            row.append(float(q_i8[m * n_dim + n]) * sc)
        out.append(row)
    return out

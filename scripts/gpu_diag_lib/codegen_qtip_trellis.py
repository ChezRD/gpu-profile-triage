"""Self-contained renderer and exact CPU FP64 references for `templates/cuda/skel_qtip_trellis.cuh`."""
from __future__ import annotations

import math
import re
import struct

from .codegen_core import resolve_template_dir
from .codegen_encode_scalar import ue8m7_to_f32

TEMPLATE_PATH = resolve_template_dir("kernels", "cuda") / "skel_qtip_trellis.cuh"
PRIMS_PATH = resolve_template_dir("kernels", "cuda") / "arch_primitives.cuh"

VALID_FAMILIES: dict[str, int] = {
    "qtip_hyb": 0,
    "qtip_3inst": 1,
    "xor_trellis": 2,
}
VALID_BPWS: tuple[int, ...] = (2, 3, 4)

# Canonical codec specs from config/codecs.toml: (codec_id, bpw_x1000, family, bpw, required_basis).
QTIP_TRELLIS_CODECS: dict[str, tuple[int, int, int, int, str]] = {
    "qtip_hyb_2b": (66, 2000, 0, 2, "FWHT_128"),
    "qtip_hyb_3b": (67, 3000, 0, 3, "FWHT_128"),
    "qtip_hyb_4b": (68, 4000, 0, 4, "FWHT_128"),
    "qtip_3inst_2b": (69, 2000, 1, 2, "FWHT_128"),
    "qtip_3inst_3b": (70, 3000, 1, 3, "FWHT_128"),
    "qtip_3inst_4b": (71, 4000, 1, 4, "FWHT_128"),
    "xor_trellis_2b": (72, 2000, 2, 2, "NONE"),
    "xor_trellis_3b": (73, 3000, 2, 3, "NONE"),
    "xor_trellis_4b": (74, 4000, 2, 4, "NONE"),
}

_REQUIRED_PRIMS: tuple[str, ...] = (
    "dp4a_s8",
    "ldg_ef_u32_sm80",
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


def render_qtip_trellis_cu(
    *,
    family: int | None = None,
    bpw: int | None = None,
    mode: str = "all",
    emit_inst: bool = True,
) -> str:
    """Render a self-contained `.cu` inlining required `@prim` blocks + `skel_qtip_trellis.cuh`."""
    if mode not in ("all", "gemv", "imma"):
        raise ValueError(f"Unsupported mode={mode!r}")
    fams = (0, 1, 2) if family is None else (int(family),)
    bpws = VALID_BPWS if bpw is None else (int(bpw),)
    for f in fams:
        if f not in (0, 1, 2):
            raise ValueError(f"Unsupported family={f} (expected 0, 1, or 2)")
    for b in bpws:
        if b not in VALID_BPWS:
            raise ValueError(f"Unsupported bpw={b} (expected one of {VALID_BPWS})")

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
    for f in fams:
        for b in bpws:
            if mode in ("all", "gemv"):
                insts.append(f"template __global__ void gpu_triage_cg::k_qtip_trellis_gemv_ue8m7<{f}, {b}>(const uint32_t*, const float*, const int8_t*, int8_t*, uint16_t*, float, int, int);")
            if mode in ("all", "imma"):
                insts.append(f"template __global__ void gpu_triage_cg::k_qtip_trellis_imma_ue8m7<{f}, {b}>(const uint32_t*, const float*, const int8_t*, const float*, int8_t*, uint16_t*, int, int, int);")
    return merged + "\n\n" + "\n".join(insts) + "\n"


def _byte_sum_u8x4(val: int) -> int:
    u = val & 0xFFFFFFFF
    return (u & 0xFF) + ((u >> 8) & 0xFF) + ((u >> 16) & 0xFF) + ((u >> 24) & 0xFF)


def _clamp_s8_sym(v: int) -> int:
    return max(-127, min(127, v))


def _extract_state16(tile_words: list[int], bpw: int, step: int) -> int:
    k_tile_words = bpw * 8
    k_tile_bits = k_tile_words * 32
    step_bits = bpw * 2
    bit_end = (step + 1) * step_bits
    bit_start = bit_end + k_tile_bits - 16
    if bit_start >= k_tile_bits:
        bit_start -= k_tile_bits
    w_idx = bit_start >> 5
    w_sh = bit_start & 31
    w0 = tile_words[w_idx] & 0xFFFFFFFF
    w1 = tile_words[0 if (w_idx + 1 == k_tile_words) else (w_idx + 1)] & 0xFFFFFFFF
    merged = w0 if w_sh == 0 else (((w0 >> w_sh) | (w1 << (32 - w_sh))) & 0xFFFFFFFF)
    return merged & 0xFFFF


def _decode_pair_s8(state16: int, family: int, tile_idx: int, step: int) -> tuple[int, int]:
    s16 = state16 & 0xFFFF
    if family == 0:
        h0 = (s16 * 0x45D9F3B) & 0xFFFFFFFF
        h1 = ((s16 ^ (s16 >> 8)) * 0x27D4EB2D) & 0xFFFFFFFF
        q0 = (_byte_sum_u8x4(h0) - 510 + 2) >> 2
        q1 = (_byte_sum_u8x4(h1) - 510 + 2) >> 2
    elif family == 1:
        h = (s16 * 0x3C6EF372) & 0xFFFFFFFF
        h = (h ^ (h >> 13)) & 0xFFFFFFFF
        q0 = ((h >> 16) & 0xFF) - 128
        q1 = ((h >> 24) & 0xFF) - 128
    elif family == 2:
        s_fold = (s16 ^ ((s16 >> 4) & 0x0FFF) ^ (((tile_idx * 0x27D4EB2D) & 0xFFFFFFFF) >> 16)) & 0xFFFF
        h = (s_fold * 0x83DCD12D) & 0xFFFFFFFF
        m0 = (_byte_sum_u8x4(h) - 510 + 2) >> 2
        m1 = (_byte_sum_u8x4(h ^ 0x5A3C96E1) - 510 + 2) >> 2
        flip = tile_idx ^ step
        q0 = -m0 if (flip & 1) else m0
        q1 = -m1 if ((flip ^ (tile_idx >> 1)) & 1) else m1
    else:
        raise ValueError(f"Unsupported family={family}")
    return _clamp_s8_sym(q0), _clamp_s8_sym(q1)


def qtip_decode_tile_s8(tile_words: list[int], family: int, bpw: int, tile_idx: int) -> list[list[int]]:
    """Decode one packed 16x16 QTIP trellis tile into a [16][16] signed int8 matrix."""
    expected_words = bpw * 8
    if len(tile_words) != expected_words:
        raise ValueError(f"Expected {expected_words} uint32 words for bpw={bpw}, got {len(tile_words)}")
    out: list[list[int]] = [[0] * 16 for _ in range(16)]
    for r in range(16):
        for p in range(8):
            step = (r << 3) + p
            st = _extract_state16(tile_words, bpw, step)
            q0, q1 = _decode_pair_s8(st, family, tile_idx, step)
            out[r][p * 2] = q0
            out[r][p * 2 + 1] = q1
    return out


def qtip_matmul_fp64(
    w_tiles_u32: list[int],
    row_scales: list[float],
    x_i8: list[list[int]],
    x_scales: list[float],
    *,
    n_dim: int,
    k_dim: int,
    family: int,
    bpw: int,
) -> list[list[float]]:
    """Exact CPU FP64 reference matching skel_qtip_trellis.cuh 1:1."""
    k_tiles = k_dim >> 4
    n_tile_rows = (n_dim + 15) >> 4
    k_tile_words = bpw * 8
    w_mat: list[list[int]] = [[0] * k_dim for _ in range(n_dim)]
    for tr in range(n_tile_rows):
        for tk in range(k_tiles):
            tile_idx = tr * k_tiles + tk
            off = tile_idx * k_tile_words
            tile_s8 = qtip_decode_tile_s8(w_tiles_u32[off : off + k_tile_words], family, bpw, tile_idx)
            for r in range(16):
                n = tr * 16 + r
                if n >= n_dim:
                    continue
                row = w_mat[n]
                c_base = tk * 16
                for c in range(16):
                    row[c_base + c] = tile_s8[r][c]

    out: list[list[float]] = []
    for m, x_row in enumerate(x_i8):
        xs = float(x_scales[m])
        y_row: list[float] = []
        for n in range(n_dim):
            acc = sum(w_mat[n][k] * x_row[k] for k in range(k_dim))
            y_row.append(float(acc) * float(row_scales[n]) * xs)
        out.append(y_row)
    return out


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


def pack_u32_bytes(vals: list[int]) -> bytes:
    return struct.pack(f"<{len(vals)}I", *[v & 0xFFFFFFFF for v in vals])

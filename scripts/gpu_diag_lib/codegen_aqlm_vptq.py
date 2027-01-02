"""Self-contained renderer and exact CPU FP64 references for `templates/cuda/skel_aqlm_vptq.cuh`."""
from __future__ import annotations

import math
import re
import struct

from .codegen_core import resolve_template_dir
from .codegen_encode_scalar import ue8m7_to_f32

TEMPLATE_PATH = resolve_template_dir("kernels", "cuda") / "skel_aqlm_vptq.cuh"
PRIMS_PATH = resolve_template_dir("kernels", "cuda") / "arch_primitives.cuh"

# Canonical codec specs from config/codecs.toml:
#   (codec_id, bpw_x1000, mode, rate, block_elems, block_bytes, aux_streams_mask, required_basis)
#   mode: 0 = AQLM_2CB, 1 = VPTQ_RES
#   rate: 0 = 1.5 bpw (24B/128), 1 = 2.0 bpw (32B/128)
AQLM_VPTQ_CODECS: dict[str, tuple[int, int, int, int, int, int, int, str]] = {
    "aqlm_2cb_1p5b": (154, 1500, 0, 0, 128, 24, 2, "NONE"),
    "aqlm_2cb_2b": (155, 2000, 0, 1, 128, 32, 2, "NONE"),
    "vptq_res_1p5b": (156, 1500, 1, 0, 128, 24, 2, "NONE"),
    "vptq_res_2b": (157, 2000, 1, 1, 128, 32, 2, "NONE"),
}

_REQUIRED_PRIMS: tuple[str, ...] = (
    "dp4a_s8",
    "ldg_ef_u32_sm80",
    "pack_s8x4_sm80_helper",
    "warp_sum_i32",
    "warp_max_f32",
    "quant_s8_cvt_helper",
    "ue8m7_to_f32",
    "f32_to_ue8m7",
    "mma_imma_sm80",
    "swizzle_xor",
    "cp_async_base_sm80",
    "cp_async_l2_sm80",
    "ldmatrix_x4_sm75",
    "imma_r9_stage_x_k64",
    "imma_r9_epilogue_ue8m7",
    "imma_r9_256_helpers",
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


def render_aqlm_vptq_cu(
    *,
    k_mode: int | None = None,
    k_rate: int | None = None,
    mode: str = "all",
    emit_inst: bool = True,
) -> str:
    """Render a self-contained `.cu` inlining required `@prim` blocks + `skel_aqlm_vptq.cuh`."""
    if mode not in ("all", "gemv", "imma"):
        raise ValueError(f"Unsupported mode={mode!r}")
    modes = (0, 1) if k_mode is None else (int(k_mode),)
    rates = (0, 1) if k_rate is None else (int(k_rate),)
    for km in modes:
        if km not in (0, 1):
            raise ValueError(f"Unsupported k_mode={km} (expected 0 or 1)")
    for kr in rates:
        if kr not in (0, 1):
            raise ValueError(f"Unsupported k_rate={kr} (expected 0 or 1)")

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
    for km in modes:
        for kr in rates:
            if mode in ("all", "gemv"):
                insts.append(
                    f"template __global__ void gpu_triage_cg::k_aqlm_vptq_gemv_ue8m7<{km}, {kr}>("
                    "const uint32_t*, const int32_t*, const float*, const int8_t*, "
                    "int8_t*, uint16_t*, float, int32_t, int, int);"
                )
            if mode in ("all", "imma"):
                insts.append(
                    f"template __global__ void gpu_triage_cg::k_aqlm_vptq_imma_ue8m7<{km}, {kr}>("
                    "const uint32_t*, const int32_t*, const float*, const int8_t*, "
                    "const float*, int8_t*, uint16_t*, int32_t, int, int, int);"
                )
    return merged + "\n\n" + "\n".join(insts) + "\n"


def _i32_to_s8x4(word: int) -> tuple[int, int, int, int]:
    u = word & 0xFFFFFFFF
    out: list[int] = []
    for sh in (0, 8, 16, 24):
        b = (u >> sh) & 0xFF
        out.append(b - 256 if b >= 128 else b)
    return (out[0], out[1], out[2], out[3])


def _clamp_s8(v: int) -> int:
    return max(-128, min(127, v))


def _unpack_block_codes(blk_words: list[int], k_rate: int) -> list[int]:
    """Unpack 16 per-8-weight vector codes from one 128-element block (6 or 8 uint32 words)."""
    expected = 6 if k_rate == 0 else 8
    if len(blk_words) != expected:
        raise ValueError(f"Expected {expected} uint32 words for k_rate={k_rate}, got {len(blk_words)}")
    codes: list[int] = []
    if k_rate == 0:
        for v in range(16):
            bit = v * 12
            wi = bit >> 5
            bs = bit & 31
            lo = blk_words[wi] & 0xFFFFFFFF
            hi = (blk_words[wi + 1] & 0xFFFFFFFF) if bs > 20 else 0
            merged = lo if bs == 0 else (((lo >> bs) | (hi << (32 - bs))) & 0xFFFFFFFF)
            codes.append(merged & 0xFFF)
    else:
        for v in range(16):
            wi = v >> 1
            sh = (v & 1) << 4
            codes.append(((blk_words[wi] & 0xFFFFFFFF) >> sh) & 0xFFFF)
    return codes


def pack_aqlm_vptq_block(codes16: list[int], k_rate: int) -> list[int]:
    """Pack 16 per-8-weight vector codes (12-bit or 16-bit) into 6 or 8 uint32 words."""
    if len(codes16) != 16:
        raise ValueError(f"Expected 16 vector codes per 128-element block, got {len(codes16)}")
    if k_rate == 0:
        words = [0] * 6
        for v, c in enumerate(codes16):
            cv = c & 0xFFF
            bit = v * 12
            wi = bit >> 5
            bs = bit & 31
            words[wi] |= (cv << bs) & 0xFFFFFFFF
            if bs > 20:
                words[wi + 1] |= cv >> (32 - bs)
        return words
    if k_rate == 1:
        return [((codes16[2 * i] & 0xFFFF) | ((codes16[2 * i + 1] & 0xFFFF) << 16)) for i in range(8)]
    raise ValueError(f"Unsupported k_rate={k_rate}")


def aqlm_vptq_decode_block_s8(
    blk_words: list[int],
    cb0_i32: list[int],
    cb1_i32: list[int],
    *,
    k_mode: int,
    k_rate: int,
    res_shift_num: int = 8,
) -> list[int]:
    """Decode one 128-element block into 128 signed int8 weights."""
    codes = _unpack_block_codes(blk_words, k_rate)
    out: list[int] = []
    for v, code_val in enumerate(codes):
        for half4 in (0, 1):
            if k_rate == 0:
                i0_6 = code_val & 0x3F
                i1_6 = (code_val >> 6) & 0x3F
                hi_bits = ((v & 1) << 6) | (half4 << 7)
                i0 = i0_6 | hi_bits
                i1 = i1_6 | hi_bits
            else:
                flip = half4 << 7
                i0 = (code_val & 0xFF) ^ flip
                i1 = ((code_val >> 8) & 0xFF) ^ flip
            a = _i32_to_s8x4(cb0_i32[i0])
            b = _i32_to_s8x4(cb1_i32[i1])
            for lane in range(4):
                if k_mode == 0:
                    w = _clamp_s8(a[lane] + b[lane])
                elif k_mode == 1:
                    w = _clamp_s8(a[lane] + ((b[lane] * res_shift_num + 8) >> 4))
                else:
                    raise ValueError(f"Unsupported k_mode={k_mode}")
                out.append(w)
    return out


def aqlm_vptq_matmul_fp64(
    w_codes_u32: list[int],
    cb0_i32: list[int],
    cb1_i32: list[int],
    row_scales: list[float],
    x_i8: list[list[int]],
    x_scales: list[float],
    *,
    n_dim: int,
    k_dim: int,
    k_mode: int,
    k_rate: int,
    res_shift_num: int = 8,
) -> list[list[float]]:
    """Exact CPU FP64 reference matching `skel_aqlm_vptq.cuh` 1:1."""
    if k_dim % 128 != 0:
        raise ValueError(f"k_dim must be a multiple of 128, got {k_dim}")
    if len(cb0_i32) != 256 or len(cb1_i32) != 256:
        raise ValueError("Codebooks cb0 and cb1 must each have 256 packed int8x4 entries")
    n_blks = k_dim >> 7
    blk_words = 6 if k_rate == 0 else 8
    w_mat: list[list[int]] = []
    for n in range(n_dim):
        row_w: list[int] = []
        row_off = n * n_blks * blk_words
        for blk in range(n_blks):
            off = row_off + blk * blk_words
            row_w.extend(
                aqlm_vptq_decode_block_s8(
                    w_codes_u32[off : off + blk_words],
                    cb0_i32,
                    cb1_i32,
                    k_mode=k_mode,
                    k_rate=k_rate,
                    res_shift_num=res_shift_num,
                )
            )
        w_mat.append(row_w)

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

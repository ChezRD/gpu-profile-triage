"""Self-contained CUDA renderer and exact CPU FP64 references for `templates/cuda/skel_ik_trellis.cuh`."""
from __future__ import annotations

import math
import re
import struct

from .codegen_core import resolve_template_dir
from .codegen_encode_scalar import ue8m7_to_f32

TEMPLATE_PATH = resolve_template_dir("kernels", "cuda") / "skel_ik_trellis.cuh"
PRIMS_PATH = resolve_template_dir("kernels", "cuda") / "arch_primitives.cuh"

# Canonical codec specs from config/codecs.toml (IDs 111..117):
#   name -> (codec_id, bpw_x1000, variant, block_elems, block_bytes, required_basis)
IK_TRELLIS_CODECS: dict[str, tuple[int, int, int, int, int, str]] = {
    "iq1_kt": (111, 1250, 0, 256, 40, "FWHT_128"),
    "iq2_kt": (112, 2250, 1, 256, 72, "FWHT_128"),
    "iq3_kt": (113, 3250, 2, 256, 104, "FWHT_128"),
    "iq4_kt": (114, 4250, 3, 256, 136, "FWHT_128"),
    "iq3_nt": (115, 3250, 4, 256, 104, "FWHT_128"),
    "iq4_nt": (116, 4250, 5, 256, 136, "FWHT_128"),
    "formau1": (117, 4125, 6, 256, 132, "FWHT_128"),
}

VALID_VARIANTS: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6)

_NT3_LEVELS: tuple[int, ...] = (-22, -13, -7, -2, 2, 7, 13, 22)
_NT4_LEVELS: tuple[int, ...] = (-32, -24, -18, -14, -10, -7, -4, -1, 1, 4, 7, 10, 14, 18, 24, 32)
_HAMMING_H: tuple[int, ...] = (0x5555, 0x6666, 0x7878, 0x7F80)
_HAMMING_DATA_POS: tuple[int, ...] = (2, 4, 5, 6, 8, 9, 10, 11, 12, 13, 14)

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


def block_words_for_variant(variant: int) -> int:
    if variant == 0:
        return 10
    if variant == 1:
        return 18
    if variant in (2, 4):
        return 26
    if variant in (3, 5):
        return 34
    if variant == 6:
        return 33
    raise ValueError(f"Unsupported ik_trellis variant={variant}")


def render_ik_trellis_cu(
    *,
    variant: int | None = None,
    mode: str = "all",
    emit_inst: bool = True,
) -> str:
    """Render a self-contained `.cu` inlining required `@prim` blocks + `skel_ik_trellis.cuh`."""
    if mode not in ("all", "gemv", "imma"):
        raise ValueError(f"Unsupported mode={mode!r}")
    variants = VALID_VARIANTS if variant is None else (int(variant),)
    for v in variants:
        if v not in VALID_VARIANTS:
            raise ValueError(f"Unsupported variant={v} (expected 0..6)")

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
    for v in variants:
        if mode in ("all", "gemv"):
            insts.append(
                f"template __global__ void gpu_triage_cg::k_ik_trellis_gemv_ue8m7<{v}>("
                "const uint32_t*, const float*, const int8_t*, int8_t*, uint16_t*, float, int, int);"
            )
        if mode in ("all", "imma"):
            insts.append(
                f"template __global__ void gpu_triage_cg::k_ik_trellis_imma_ue8m7<{v}>("
                "const uint32_t*, const float*, const int8_t*, const float*, int8_t*, uint16_t*, int, int, int);"
            )
    return merged + "\n\n" + "\n".join(insts) + "\n"


def encode_hamming16_11_4(msg11: int) -> int:
    """Encode an 11-bit message into a 16-bit `[16, 11, 4]` SECDED extended-Hamming codeword."""
    cw = 0
    for k, pos in enumerate(_HAMMING_DATA_POS):
        if (msg11 >> k) & 1:
            cw |= 1 << pos
    for p, mask in enumerate(_HAMMING_H):
        if (cw & mask).bit_count() & 1:
            cw |= 1 << ((1 << p) - 1)
    if cw.bit_count() & 1:
        cw |= 1 << 15
    return cw & 0xFFFF


def hamming16_11_4_syndrome(cw16: int) -> int:
    """Return 5-bit SECDED syndrome (0 for valid `[16, 11, 4]` codewords)."""
    cw = cw16 & 0xFFFF
    syn = 0
    for p, mask in enumerate(_HAMMING_H):
        if (cw & mask).bit_count() & 1:
            syn |= 1 << p
    ov = cw.bit_count() & 1
    return (syn << 1) | ov


def _sub_scale_i32(blk_words: list[int], variant: int, sb: int) -> int:
    if variant == 6:
        return ((blk_words[0] >> (sb * 4)) & 0xF) + 1
    return ((blk_words[sb >> 2] >> ((sb & 3) * 8)) & 0xF) + 1


def _extract_bits12(blk_words: list[int], start_word: int, g: int) -> int:
    bit_off = g * 12
    w_idx = bit_off >> 5
    w_sh = bit_off & 31
    w0 = blk_words[start_word + w_idx] & 0xFFFFFFFF
    w1 = (blk_words[start_word + w_idx + 1] & 0xFFFFFFFF) if w_idx < 2 else 0
    merged = w0 if w_sh == 0 else (((w0 >> w_sh) | (w1 << (32 - w_sh))) & 0xFFFFFFFF)
    return merged & 0x0FFF


def decode_ik_block_scaled_i32(blk_words: list[int], variant: int) -> list[int]:
    """Exact CPU reference decoding a 256-elem block with integer sub-block scales folded."""
    out: list[int] = []
    for sb in range(8):
        sc = _sub_scale_i32(blk_words, variant, sb)
        for g in range(8):
            if variant == 0:
                nib = (blk_words[2 + sb] >> (g * 4)) & 0xF
                vals = [1 if ((nib >> i) & 1) else -1 for i in range(4)]
            elif variant == 1:
                w = blk_words[2 + sb * 2 + (g >> 2)] & 0xFFFFFFFF
                b_sh = (g & 3) * 8
                raw = (w >> b_sh) & 0xFF
                prev = (sb & 3) if (g & 3) == 0 else ((w >> (b_sh - 2)) & 3)
                u0 = (raw & 3) ^ prev
                u1 = ((raw >> 2) & 3) ^ u0
                u2 = ((raw >> 4) & 3) ^ u1
                u3 = ((raw >> 6) & 3) ^ u2
                vals = [2 * u - 3 for u in (u0, u1, u2, u3)]
            elif variant == 2:
                b12 = _extract_bits12(blk_words, 2 + sb * 3, g)
                vals = [2 * ((b12 >> (3 * i)) & 7) - 7 for i in range(4)]
            elif variant == 3:
                w = blk_words[2 + sb * 4 + (g >> 1)] & 0xFFFFFFFF
                h16 = (w >> ((g & 1) * 16)) & 0xFFFF
                vals = [2 * ((h16 >> (4 * i)) & 0xF) - 15 for i in range(4)]
            elif variant == 4:
                b12 = _extract_bits12(blk_words, 2 + sb * 3, g)
                vals = [_NT3_LEVELS[(b12 >> (3 * i)) & 7] for i in range(4)]
            elif variant == 5:
                w = blk_words[2 + sb * 4 + (g >> 1)] & 0xFFFFFFFF
                h16 = (w >> ((g & 1) * 16)) & 0xFFFF
                vals = [_NT4_LEVELS[(h16 >> (4 * i)) & 0xF] for i in range(4)]
            elif variant == 6:
                grp16 = sb * 2 + (g >> 2)
                sub4 = g & 3
                w0 = blk_words[1 + grp16 * 2] & 0xFFFFFFFF
                w1 = blk_words[2 + grp16 * 2] & 0xFFFFFFFF
                cw16 = w0 & 0xFFFF
                syn5 = hamming16_11_4_syndrome(cw16)
                corrupt = ((syn5 | (syn5 << 5) | (syn5 << 10)) & 0xFFFF) if syn5 != 0 else 0
                eff16 = cw16 ^ corrupt
                s_nib = (eff16 >> (sub4 * 4)) & 0xF
                h_nib = (w0 >> (16 + sub4 * 4)) & 0xF
                lo2 = (w1 >> (sub4 * 8)) & 0xFF
                vals = []
                for i in range(4):
                    mag = (((h_nib >> i) & 1) << 2) | ((lo2 >> (2 * i)) & 3)
                    abs_q = 2 * mag + 1
                    vals.append(-abs_q if ((s_nib >> i) & 1) else abs_q)
            else:
                raise ValueError(f"Unsupported ik_trellis variant={variant}")
            out.extend(v * sc for v in vals)
    return out


def ik_trellis_matmul_fp64(
    w_words: list[int],
    row_scales: list[float],
    x_i8_rows: list[list[int]],
    x_scales: list[float],
    m_dim: int,
    n_dim: int,
    k_dim: int,
    variant: int,
) -> list[list[float]]:
    """Exact CPU FP64 reference matmul matching `k_ik_trellis_{gemv,imma}_ue8m7`."""
    k_words = block_words_for_variant(variant)
    n_blocks_k = k_dim >> 8
    row_stride = n_blocks_k * k_words
    w_dec: list[list[int]] = []
    for n in range(n_dim):
        row_i32: list[int] = []
        base = n * row_stride
        for blk in range(n_blocks_k):
            bw = w_words[base + blk * k_words : base + (blk + 1) * k_words]
            row_i32.extend(decode_ik_block_scaled_i32(bw, variant))
        w_dec.append(row_i32)

    out: list[list[float]] = []
    for m in range(m_dim):
        xm = x_i8_rows[m]
        xs = x_scales[m]
        row_out: list[float] = []
        for n in range(n_dim):
            wn = w_dec[n]
            acc = sum(a * b for a, b in zip(xm, wn, strict=True))
            row_out.append(float(acc) * row_scales[n] * xs)
        out.append(row_out)
    return out


def dequant_i8_ue8m7_rows(q_bytes: bytes, scales_u16: list[int], m_dim: int, n_dim: int) -> list[list[float]]:
    n_groups = (n_dim + 127) >> 7
    out: list[list[float]] = []
    for m in range(m_dim):
        base = m * n_dim
        row: list[float] = []
        for n in range(n_dim):
            q = struct.unpack_from("<b", q_bytes, base + n)[0]
            sc = ue8m7_to_f32(scales_u16[m * n_groups + (n >> 7)])
            row.append(float(q) * sc)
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

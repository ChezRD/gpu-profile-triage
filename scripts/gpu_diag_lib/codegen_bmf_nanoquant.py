"""Self-contained renderer and exact CPU FP64 reference for `templates/cuda/skel_bmf_nanoquant.cuh`."""
from __future__ import annotations

import math

from .codegen_core import resolve_template_dir
from .codegen_encode_lattice_bmf import pack_bitplanes_u32, unpack_bitplanes_u32
from .codegen_encode_scalar import f32_to_ue8m7_ceil, ue8m7_to_f32

TEMPLATE_PATH = resolve_template_dir("kernels", "cuda") / "skel_bmf_nanoquant.cuh"

_SM_TO_ISA_MODE: dict[str, int] = {
    "sm_61": 0,
    "sm_70": 0,
    "sm_75": 1,
    "sm_80": 2,
    "sm_86": 2,
    "sm_87": 2,
    "sm_88": 2,
    "sm_89": 2,
    "sm_90": 3,
    "sm_90a": 3,
    "sm_100": 0,
    "sm_100a": 0,
    "sm_103": 0,
    "sm_103a": 0,
    "sm_120": 0,
    "sm_120a": 0,
    "sm_121": 0,
    "sm_121a": 0,
}

# Maps canonical codec names from config/codecs.toml to (codec_id, bpw_x1000, rank, tile_rows).
BMF_NANOQUANT_TIERS: dict[str, tuple[int, int, int, int]] = {
    "bmf_nanoquant_0p5b": (158, 500, 1, 16),
    "bmf_nanoquant_0p75b": (159, 750, 2, 16),
    "bmf_nanoquant_1p0b": (160, 1000, 4, 16),
    "bmf_nanoquant_1p25b": (161, 1250, 8, 16),
}


def isa_mode_for_sm(sm: str) -> int:
    """Return the compile-time kIsaMode enum for a target SM architecture."""
    key = sm.strip().lower()
    if key not in _SM_TO_ISA_MODE:
        raise ValueError(f"Unsupported SM for BMF nanoquant: {sm!r}")
    return _SM_TO_ISA_MODE[key]


def k_words_padded(k_cols: int, isa_mode: int) -> int:
    """Return padded uint32_t word count per bitplane matching the selected ISA chunk size."""
    if k_cols <= 0 or (k_cols & 31) != 0:
        raise ValueError(f"k_cols={k_cols} must be a positive multiple of 32")
    k_words = k_cols >> 5
    if isa_mode == 1:
        return ((k_words + 3) >> 2) << 2
    if isa_mode in (2, 3):
        return ((k_words + 7) >> 3) << 3
    if isa_mode == 0:
        return k_words
    raise ValueError(f"Unsupported isa_mode={isa_mode}")


def render_bmf_nanoquant_cu(
    *,
    isa_mode: int | None = None,
    sm: str | None = None,
    block_threads: int = 128,
) -> str:
    """Render a self-contained `.cu` inlining `skel_bmf_nanoquant.cuh` (safe for Docker faial & hygiene)."""
    if block_threads not in (32, 64, 128, 256):
        raise ValueError(f"Unsupported block_threads={block_threads}")
    if isa_mode is None and sm is None:
        raise ValueError("Specify at least one of isa_mode or sm")
    if sm is not None:
        sm_mode = isa_mode_for_sm(sm)
        if isa_mode is not None and isa_mode != sm_mode:
            raise ValueError(f"isa_mode={isa_mode} mismatches sm={sm!r} (expected {sm_mode})")
        mode = sm_mode
    else:
        assert isa_mode is not None
        if isa_mode not in (0, 1, 2, 3):
            raise ValueError(f"Unsupported isa_mode={isa_mode}")
        mode = isa_mode

    src = TEMPLATE_PATH.read_text(encoding="utf-8")
    body = "\n".join(line for line in src.splitlines() if line.strip() != "#pragma once")
    insts = [
        f"template __global__ void gpu_triage_cg::k_bmf_bitpack_x<{block_threads}>(const uint32_t*, uint32_t*, int, int, int);",
        f"template __global__ void gpu_triage_cg::k_bmf_bmma_gemm<{mode}, {block_threads}>(const uint32_t*, const uint32_t*, const uint32_t*, int32_t*, int, int, int, int, int, int);",
        f"template __global__ void gpu_triage_cg::k_bmf_epi_ue8m7<{block_threads}>(const int32_t*, const float*, const float*, int8_t*, uint16_t*, int, int, int);",
    ]
    return body + "\n\n" + "\n".join(insts) + "\n"


def pack_bmf_tiles_u32(
    u_signs_tiles: list[list[list[float]]],
    v_signs_tiles: list[list[list[float]]],
    *,
    tile_rows: int,
    k_cols: int,
    rank: int,
) -> tuple[list[int], list[int]]:
    """Pack per-tile U ([rows, rank]) and V ([rank, k_cols]) sign matrices via pack_bitplanes_u32."""
    u_words_per_tile = (tile_rows * rank + 31) >> 5
    k_words = (k_cols + 31) >> 5
    u_out: list[int] = []
    v_out: list[int] = []
    for u_tile, v_tile in zip(u_signs_tiles, v_signs_tiles, strict=True):
        flat_u: list[float] = []
        for row in u_tile:
            if len(row) != rank:
                raise ValueError(f"Expected u row len {rank}, got {len(row)}")
            flat_u.extend(row)
        packed_u = pack_bitplanes_u32(flat_u)
        if len(packed_u) < u_words_per_tile:
            packed_u.extend([0] * (u_words_per_tile - len(packed_u)))
        u_out.extend(packed_u[:u_words_per_tile])
        if len(v_tile) != rank:
            raise ValueError(f"Expected v rank {rank}, got {len(v_tile)}")
        for v_row in v_tile:
            if len(v_row) != k_cols:
                raise ValueError(f"Expected v row len {k_cols}, got {len(v_row)}")
            packed_v = pack_bitplanes_u32(v_row)
            if len(packed_v) < k_words:
                packed_v.extend([0] * (k_words - len(packed_v)))
            v_out.extend(packed_v[:k_words])
    return u_out, v_out


def _round_even_clamp_i8(val: float) -> int:
    c = max(-127.0, min(127.0, val))
    return round(c)


def bmf_matmul_fp64(
    u_bits: list[int],
    v_bits: list[int],
    alphas: list[float],
    x_i8: list[list[int]],
    x_sc: list[float],
    *,
    n_out: int,
    k_cols: int,
    tile_rows: int,
    rank: int,
) -> tuple[list[list[int]], list[list[float]], list[list[int]], list[int]]:
    """Exact CPU FP64 reference matching skel_bmf_nanoquant.cuh 1:1.

    Returns (y_int, y_fp64, y_q_i8, y_sc_ue8m7).
    """
    n_tiles = (n_out + tile_rows - 1) // tile_rows
    u_words_per_tile = (tile_rows * rank + 31) >> 5
    k_words = (k_cols + 31) >> 5
    m_tokens = len(x_i8)

    n_groups = (n_out + 127) >> 7
    y_int: list[list[int]] = [[0] * n_out for _ in range(m_tokens)]
    y_fp64: list[list[float]] = [[0.0] * n_out for _ in range(m_tokens)]
    y_q: list[list[int]] = [[0] * n_out for _ in range(m_tokens)]
    y_sc_bits: list[int] = [0] * (m_tokens * n_groups)

    for t_id in range(n_tiles):
        n_base = t_id * tile_rows
        rows = min(tile_rows, n_out - n_base)
        u_slice = u_bits[t_id * u_words_per_tile : (t_id + 1) * u_words_per_tile]
        u_signs = unpack_bitplanes_u32(u_slice, rows * rank)
        v_base = t_id * rank * k_words
        v_signs = [
            unpack_bitplanes_u32(v_bits[v_base + r * k_words : v_base + (r + 1) * k_words], k_cols)
            for r in range(rank)
        ]
        alpha = float(alphas[t_id])
        for m in range(m_tokens):
            xm = x_i8[m]
            z = [sum(int(v_signs[r][k]) * int(xm[k]) for k in range(k_cols)) for r in range(rank)]
            xm_sc = float(x_sc[m])
            for n_loc in range(rows):
                yv_i = sum(int(u_signs[n_loc * rank + r]) * z[r] for r in range(rank))
                y_int[m][n_base + n_loc] = yv_i
                y_fp64[m][n_base + n_loc] = (alpha * xm_sc) * float(yv_i)

    for m in range(m_tokens):
        for g in range(n_groups):
            g_start = g * 128
            g_end = min(g_start + 128, n_out)
            amax = max((abs(y_fp64[m][n]) for n in range(g_start, g_end)), default=0.0)
            sc_u16 = f32_to_ue8m7_ceil(amax / 127.0) if amax > 0.0 else 0
            inv_sc = (1.0 / ue8m7_to_f32(sc_u16)) if sc_u16 != 0 else 0.0
            y_sc_bits[m * n_groups + g] = sc_u16
            for n in range(g_start, g_end):
                y_q[m][n] = _round_even_clamp_i8(y_fp64[m][n] * inv_sc)

    return y_int, y_fp64, y_q, y_sc_bits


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

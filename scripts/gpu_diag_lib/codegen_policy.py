"""Analytical SM-aware Policy synthesizer for `gpu_diag.py codegen`."""
from __future__ import annotations

import re
from typing import Any

from .ptxas_tool import _estimate_occupancy, _resolve_sm_hw_caps

SUPPORTED_OPS: tuple[str, ...] = (
    "gemv",
    "norm_quant",
    "imma",
    "attn_decode",
    "moe_route",
    "lm_head_screen",
    "trellis_dp",
)
GEMV_QUANTS: tuple[str, ...] = (
    "q8_0",
    "q8_0p",
    "q4_0",
    "mxfp4",
    "int8_row",
    "int8_g64",
    "int4_g128",
    "lut16",
    "vq2d_dup4",
    "sym64_12b",
    "sym64_16b",
    "mxfp4_s3",
    "trellis_2b",
    "trellis_4b",
    "trellis_8b_pair",
)
IMMA_SWAPAB_ONLY_QUANTS: tuple[str, ...] = (
    "int8_g64",
    "int4_g128",
    "lut16",
    "vq2d_dup8",
    "sym64_12b",
    "sym64_16b",
    "mxfp4_s3",
    "trellis_2b",
    "trellis_4b",
    "trellis_8b_pair",
)
IMMA_QUANTS: tuple[str, ...] = ("int8", "q8_0p", "q4_0", "mxfp4", *IMMA_SWAPAB_ONLY_QUANTS)
IMMA_OUT_EPILOGUES: tuple[str, ...] = ("plain", "fwht128_out")
NORM_EPILOGUES: tuple[str, ...] = (
    "rmsnorm_quant",
    "rmsnorm_fwht_quant",
    "swiglu_quant",
    "silu_quant",
    "fwht128_quant",
    "kronecker_fwht_quant",
)
ATTN_QUANTS: tuple[str, ...] = ("q8_kv", "k4v4_kv")
MOE_EPILOGUES: tuple[str, ...] = ("topk_softmax", "topk_sigmoid", "route_dedup_ballot")
LM_HEAD_QUANTS: tuple[str, ...] = ("q8_cert", "bitplane_screen")
TRELLIS_DP_EPILOGUES: tuple[str, ...] = ("prmt_fp32", "vabsdiff4_int")

_MAX_STATIC_SMEM_BYTES = 49152

_QUANT_MODE_MAP: dict[str, dict[str, int]] = {
    "gemv": {q: i for i, q in enumerate(GEMV_QUANTS)},
    "imma": {q: i for i, q in enumerate(IMMA_QUANTS)},
    "attn_decode": {"q8_kv": 0, "k4v4_kv": 1},
    "lm_head_screen": {"q8_cert": 0, "bitplane_screen": 1},
}
_EPI_MODE_MAP: dict[str, int] = {e: i for i, e in enumerate(NORM_EPILOGUES)}
_MOE_MODE_MAP: dict[str, int] = {e: i for i, e in enumerate(MOE_EPILOGUES)}
_TRELLIS_DP_MODE_MAP: dict[str, int] = {e: i for i, e in enumerate(TRELLIS_DP_EPILOGUES)}

# SwapAB 2-CTA/SM static SMEM geometry per quant: (bm, warps_m, warps_n, w_stage_u4, aux_words)
_SWAPAB_SPEC: dict[str, tuple[int, int, int, int, int]] = {
    "int8": (128, 2, 4, 128 * 4, 0),
    "int8_g64": (64, 1, 8, 128 * 4, 3 * 32),
    "int4_g128": (64, 1, 8, 128 * 2, 0),
    "lut16": (128, 2, 4, 128 * 2, 0),
    "vq2d_dup8": (128, 2, 4, 128 * 2, 1024),
    "sym64_12b": (128, 2, 4, 192, 64),
    "sym64_16b": (128, 2, 4, 128 * 2, 1024),
    "mxfp4_s3": (128, 2, 4, 128 * 2, 3 * 128),
    "trellis_2b": (128, 2, 4, 128, 0),
    "trellis_4b": (128, 2, 4, 256, 0),
    "trellis_8b_pair": (64, 1, 8, 512, 0),
}

_SM_NUM_RE = re.compile(r"^(?:sm_)?(\d+)([af])?$", re.I)


def parse_sm_arch(sm: str) -> tuple[str, int]:
    """Normalize and validate an SM architecture string against `_SM_HW_CAPS`."""
    raw = (sm or "").strip().lower()
    m = _SM_NUM_RE.match(raw)
    if not m:
        raise ValueError(f"Invalid `--sm` architecture `{sm}` (expected e.g. `sm_89`, `sm_80`, `sm_120a`).")
    sm_num = int(m.group(1))
    suffix = m.group(2) or ""
    if sm_num in (90, 100, 103, 107, 110, 120, 121) and not suffix:
        norm = f"sm_{sm_num}a"
    else:
        norm = f"sm_{sm_num}{suffix}"
    # Validate against canonical hardware table (raises ValueError on unknown SM)
    _resolve_sm_hw_caps(norm)
    return norm, sm_num


def rung_label(sm_num: int) -> str:
    if sm_num <= 70:
        return "r0"
    if sm_num == 75:
        return "r1"
    if sm_num in (80, 86, 87, 88):
        return "r2"
    if sm_num == 89:
        return "r2b"
    if sm_num == 90:
        return "r3"
    if sm_num in (100, 103, 107):
        return "r4"
    return "r5"


def default_kernel_name(
    op: str,
    sm_num: int,
    quant: str | None,
    epilogue: str | None,
    out_epilogue: str | None = None,
) -> str:
    rung = rung_label(sm_num)
    if op == "gemv":
        return f"k_{rung}_gemv_{quant}"
    if op == "norm_quant":
        return f"k_{rung}_epi_{epilogue}"
    if op == "attn_decode":
        return f"k_{rung}_attn_{quant}"
    if op == "moe_route":
        return f"k_{rung}_moe_{epilogue}"
    if op == "lm_head_screen":
        return f"k_{rung}_argmax_{quant}"
    if op == "trellis_dp":
        return f"k_{rung}_quant_trellis_{epilogue}"
    if out_epilogue and out_epilogue != "plain":
        return f"k_{rung}_imma_{quant}_{out_epilogue}"
    return f"k_{rung}_imma_{quant}"


def closed_form_swizzle(bk_bytes: int) -> tuple[int, int]:
    """Return proven 0-BC XOR swizzle `(shift, mask)` for 16B `uint4` columns in SMEM."""
    if bk_bytes == 32:
        return 2, 1
    if bk_bytes == 64:
        return 1, 3
    if bk_bytes == 128:
        return 0, 7
    raise ValueError(f"Unsupported IMMA BK row width `{bk_bytes}` bytes (expected 32, 64, or 128).")


def _align_up(val: int, align: int) -> int:
    return ((val + align - 1) // align) * align if align > 1 else val


def _avoid_sm86_89_dead_zone(sm_num: int, threads: int, reg_cap: int, user_max_regs: int | None) -> tuple[int, str | None]:
    """Avoid the sm_86/sm_89 `88..120 @ 256t` occupancy dead-zone (drops 3->2 CTA/SM without using 128-reg budget)."""
    if sm_num in (86, 89) and threads == 256 and 88 <= reg_cap <= 120:
        if user_max_regs is not None:
            # Respect user's hard upper bound by clamping down to the 3-CTA sweet spot (80 regs)
            return 80, (
                f"Clamped `max_regs` from {reg_cap} to 80 at 256t on sm_{sm_num} "
                "(avoids 88..120 occupancy dead-zone while respecting `--max-regs`)."
            )
        return 128, (
            f"Adjusted `max_regs` from {reg_cap} to 128 at 256t on sm_{sm_num} "
            "(avoids 88..120 occupancy dead-zone)."
        )
    return reg_cap, None


def synthesize_policies(
    *,
    op: str,
    sm: str,
    quant: str | None = None,
    epilogue: str | None = None,
    out_epilogue: str | None = None,
    group_m: int | None = None,
    states: int | None = None,
    steps: int | None = None,
    m_dim: int | None = None,
    n_dim: int | None = None,
    k_dim: int | None = None,
    head_dim: int | None = None,
    top_k: int | None = None,
    max_regs: int | None = None,
    threads: int | None = None,
    max_smem_kb: float | None = None,
    min_ctas: int | None = None,
    max_candidates: int = 3,
) -> dict[str, Any]:
    """Synthesize up to `max_candidates` ranked, hardware-legal Policies for `(op, sm, constraints)`."""
    op_norm = (op or "").strip().lower()
    if op_norm not in SUPPORTED_OPS:
        raise ValueError(f"Unsupported `--op` `{op}` (supported: {', '.join(SUPPORTED_OPS)}).")

    sm_norm, sm_num = parse_sm_arch(sm)
    (
        max_regs_per_sm,
        max_warps_per_sm,
        max_ctas_per_sm,
        max_smem_per_sm,
        reserved_smem_bytes,
        smem_align_bytes,
        max_barriers_per_sm,
        max_smem_per_block,
    ) = _resolve_sm_hw_caps(sm_norm)

    if max_regs is not None and (max_regs < 16 or max_regs > 255):
        raise ValueError(f"`--max-regs` must be in [16, 255] (got {max_regs}).")
    if threads is not None and (threads < 32 or threads > 1024 or threads % 32 != 0):
        raise ValueError(f"`--threads` must be a multiple of 32 in [32, 1024] (got {threads}).")
    if min_ctas is not None and (min_ctas < 1 or min_ctas > max_ctas_per_sm):
        raise ValueError(f"`--min-ctas` must be in [1, {max_ctas_per_sm}] for {sm_norm} (got {min_ctas}).")

    smem_cap_bytes = max_smem_per_block
    if max_smem_kb is not None:
        if max_smem_kb <= 0:
            raise ValueError(f"`--max-smem-kb` must be > 0 (got {max_smem_kb}).")
        req_bytes = int(max_smem_kb * 1024.0)
        if req_bytes > max_smem_per_block:
            raise ValueError(
                f"`--max-smem-kb {max_smem_kb}` ({req_bytes} B) exceeds {sm_norm} per-block SMEM cap ({max_smem_per_block} B)."
            )
        smem_cap_bytes = req_bytes

    warnings: list[str] = []
    q_norm: str | None = None
    e_norm: str | None = None
    oe_norm: str | None = None

    if group_m is not None and (group_m < 1 or group_m > 32):
        raise ValueError(f"`--group-m` must be in [1, 32] (got {group_m}).")

    if op_norm == "gemv":
        q_norm = (quant or "q8_0p").strip().lower()
        if q_norm not in GEMV_QUANTS:
            raise ValueError(f"Unsupported `--quant` `{quant}` for `gemv` (supported: {', '.join(GEMV_QUANTS)}).")
        k_req = 128 if q_norm in ("int4_g128", "trellis_2b", "trellis_4b", "trellis_8b_pair") else (64 if q_norm == "int8_g64" else 32)
        if k_dim is not None and (k_dim <= 0 or k_dim % k_req != 0):
            raise ValueError(f"`gemv` ({q_norm}) requires `-K` to be a positive multiple of {k_req} (got {k_dim}).")
        if sm_num >= 120:
            warnings.append(
                f"{sm_norm} throttles `IDP.4A` (`dp4a`) by 0.5x (4.0 cyc vs 2.0 cyc on sm_89); "
                "for compute-heavy M<=4 projections consider `--op imma`."
            )
    elif op_norm == "norm_quant":
        e_norm = (epilogue or "rmsnorm_quant").strip().lower()
        if e_norm not in NORM_EPILOGUES:
            raise ValueError(
                f"Unsupported `--epilogue` `{epilogue}` for `norm_quant` (supported: {', '.join(NORM_EPILOGUES)})."
            )
        if k_dim is not None:
            align_req = 128 if e_norm in ("rmsnorm_fwht_quant", "fwht128_quant", "kronecker_fwht_quant") else 4
            if k_dim <= 0 or k_dim % align_req != 0:
                raise ValueError(
                    f"`norm_quant` ({e_norm}) requires `-K` (hidden dim D) to be a positive multiple of {align_req} (got {k_dim})."
                )
    elif op_norm == "attn_decode":
        q_norm = (quant or "q8_kv").strip().lower()
        if q_norm not in ATTN_QUANTS:
            raise ValueError(f"Unsupported `--quant` `{quant}` for `attn_decode` (supported: {', '.join(ATTN_QUANTS)}).")
        hd = head_dim if head_dim is not None else 128
        if hd not in (64, 128, 256):
            raise ValueError(f"`attn_decode` requires `--head-dim` in {{64, 128, 256}} (got {hd}).")
    elif op_norm == "moe_route":
        e_norm = (epilogue or "topk_softmax").strip().lower()
        if e_norm not in MOE_EPILOGUES:
            raise ValueError(
                f"Unsupported `--epilogue` `{epilogue}` for `moe_route` (supported: {', '.join(MOE_EPILOGUES)})."
            )
        tk = top_k if top_k is not None else 2
        if tk < 1 or tk > 8:
            raise ValueError(f"`moe_route` requires `--top-k` in [1, 8] (got {tk}).")
    elif op_norm == "lm_head_screen":
        q_norm = (quant or "q8_cert").strip().lower()
        if q_norm not in LM_HEAD_QUANTS:
            raise ValueError(
                f"Unsupported `--quant` `{quant}` for `lm_head_screen` (supported: {', '.join(LM_HEAD_QUANTS)})."
            )
        if k_dim is not None and (k_dim <= 0 or k_dim % 32 != 0):
            raise ValueError(f"`lm_head_screen` requires `-K` to be a positive multiple of 32 (got {k_dim}).")
    elif op_norm == "trellis_dp":
        e_norm = (epilogue or "prmt_fp32").strip().lower()
        if e_norm not in TRELLIS_DP_EPILOGUES:
            raise ValueError(
                f"Unsupported `--epilogue` `{epilogue}` for `trellis_dp` (supported: {', '.join(TRELLIS_DP_EPILOGUES)})."
            )
        st_n = states if states is not None else 64
        if st_n not in (16, 32, 64):
            raise ValueError(f"`trellis_dp` requires `--states` in {{16, 32, 64}} (got {st_n}).")
        steps_n = steps if steps is not None else 32
        if steps_n < 4 or steps_n > 64:
            raise ValueError(f"`trellis_dp` requires `--steps` in [4, 64] (got {steps_n}).")
    else:  # imma
        if sm_num < 75:
            raise ValueError(
                f"`--op imma` requires INT8 Tensor Cores (`sm_75+`); `{sm_norm}` has no IMMA unit. "
                "Use `--op gemv` (`dp4a`) on `sm_61`/`sm_70`."
            )
        q_norm = (quant or "int8").strip().lower()
        if q_norm not in IMMA_QUANTS:
            raise ValueError(f"Unsupported `--quant` `{quant}` for `imma` (supported: {', '.join(IMMA_QUANTS)}).")
        oe_norm = (out_epilogue or "plain").strip().lower()
        if oe_norm not in IMMA_OUT_EPILOGUES:
            raise ValueError(
                f"Unsupported `--out-epilogue` `{out_epilogue}` for `imma` (supported: {', '.join(IMMA_OUT_EPILOGUES)})."
            )
        if q_norm in IMMA_SWAPAB_ONLY_QUANTS and sm_num < 80:
            raise ValueError(
                f"`imma/{q_norm}` uses sm_80+ SwapAB `cp.async` + `m16n8k32` (not available on `{sm_norm}`). "
                "Use `sm_80+` or `--quant int8|q8_0p|q4_0|mxfp4` on `sm_75`."
            )
        if oe_norm == "fwht128_out" and (sm_num < 80 or q_norm not in _SWAPAB_SPEC):
            raise ValueError(
                f"`--out-epilogue fwht128_out` requires `sm_80+` with a SwapAB quant (`int8` or {', '.join(IMMA_SWAPAB_ONLY_QUANTS)})."
            )
        k_align = 128 if q_norm == "int4_g128" else (64 if sm_num >= 80 else 32)
        if k_dim is not None and (k_dim <= 0 or k_dim % k_align != 0):
            raise ValueError(f"`imma` ({q_norm}) on {sm_norm} requires `-K` to be a positive multiple of {k_align} (got {k_dim}).")

    raw_templates: list[dict[str, Any]] = []

    if op_norm == "gemv":
        q_mode = _QUANT_MODE_MAP["gemv"][q_norm or "q8_0p"]
        is_trellis = q_norm in ("trellis_2b", "trellis_4b", "trellis_8b_pair")
        if threads is not None:
            raw_templates = [
                {"name": "user_rows2", "threads": threads, "rows_per_warp": 2, "max_regs": 64, "min_ctas": 2, "quant_mode": q_mode},
                {"name": "user_rows1", "threads": threads, "rows_per_warp": 1, "max_regs": 64, "min_ctas": 2, "quant_mode": q_mode},
                {"name": "user_lowreg", "threads": threads, "rows_per_warp": 1, "max_regs": 48, "min_ctas": 3, "quant_mode": q_mode},
            ]
        elif is_trellis:
            raw_templates = [
                {"name": "trellis_128t_4w", "threads": 128, "rows_per_warp": 4, "max_regs": 64, "min_ctas": 4, "quant_mode": q_mode},
                {"name": "trellis_256t_8w", "threads": 256, "rows_per_warp": 2, "max_regs": 64, "min_ctas": 2, "quant_mode": q_mode},
                {"name": "trellis_128t_lean", "threads": 128, "rows_per_warp": 4, "max_regs": 48, "min_ctas": 6, "quant_mode": q_mode},
            ]
        else:
            raw_templates = [
                {"name": "streaming_r2_128t", "threads": 128, "rows_per_warp": 2, "max_regs": 64, "min_ctas": 3, "quant_mode": q_mode},
                {"name": "streaming_r1_256t", "threads": 256, "rows_per_warp": 1, "max_regs": 64, "min_ctas": 2, "quant_mode": q_mode},
                {"name": "streaming_r1_128t_lean", "threads": 128, "rows_per_warp": 1, "max_regs": 48, "min_ctas": 4, "quant_mode": q_mode},
            ]
        for t in raw_templates:
            warps = t["threads"] // 32
            if q_norm == "vq2d_dup4":
                t["static_smem_bytes"], t["barriers"] = 512 * 4, 1
            elif q_norm == "sym64_12b":
                t["static_smem_bytes"], t["barriers"] = 64 * 4, 1
            elif q_norm == "sym64_16b":
                t["static_smem_bytes"], t["barriers"] = 1024 * 4, 1
            elif q_norm in ("trellis_2b", "trellis_4b"):
                t["static_smem_bytes"], t["barriers"] = warps * 16 * 4 + 4, 1
            elif q_norm == "trellis_8b_pair":
                t["static_smem_bytes"], t["barriers"] = 2 * warps * 16 * 4, 1
            elif q_norm in ("lut16", "mxfp4_s3"):
                t["static_smem_bytes"], t["barriers"] = 4, 0
            else:
                t["static_smem_bytes"], t["barriers"] = 0, 0
            t["forbid_evict_first"] = False
            t["require_evict_first"] = sm_num >= 80

    elif op_norm == "norm_quant":
        e_mode = _EPI_MODE_MAP[e_norm or "rmsnorm_quant"]
        if threads is not None:
            raw_templates = [
                {"name": "user_norm", "threads": threads, "max_regs": 64, "min_ctas": 2, "epi_mode": e_mode},
                {"name": "user_norm_lean", "threads": threads, "max_regs": 48, "min_ctas": 3, "epi_mode": e_mode},
            ]
        else:
            narrow = (k_dim is not None and k_dim <= 1024) or e_norm in ("fwht128_quant", "kronecker_fwht_quant")
            if narrow:
                raw_templates = [
                    {"name": "norm_128t_narrow", "threads": 128, "max_regs": 64, "min_ctas": 3, "epi_mode": e_mode},
                    {"name": "norm_256t", "threads": 256, "max_regs": 64, "min_ctas": 2, "epi_mode": e_mode},
                    {"name": "norm_128t_lean", "threads": 128, "max_regs": 48, "min_ctas": 4, "epi_mode": e_mode},
                ]
            else:
                raw_templates = [
                    {"name": "norm_256t", "threads": 256, "max_regs": 64, "min_ctas": 2, "epi_mode": e_mode},
                    {"name": "norm_128t", "threads": 128, "max_regs": 64, "min_ctas": 3, "epi_mode": e_mode},
                    {"name": "norm_128t_lean", "threads": 128, "max_regs": 48, "min_ctas": 4, "epi_mode": e_mode},
                ]
        for t in raw_templates:
            warps = t["threads"] // 32
            t["static_smem_bytes"] = (warps * 4) if e_norm == "kronecker_fwht_quant" else (2 * warps * 4)
            t["barriers"] = 2 if e_norm == "fwht128_quant" else 1

    elif op_norm == "attn_decode":
        q_mode = _QUANT_MODE_MAP["attn_decode"][q_norm or "q8_kv"]
        hd = head_dim if head_dim is not None else 128
        if threads is not None:
            raw_templates = [
                {"name": "user_attn", "threads": threads, "head_dim": hd, "max_regs": 96, "min_ctas": 2, "quant_mode": q_mode},
                {"name": "user_attn_lean", "threads": threads, "head_dim": hd, "max_regs": 64, "min_ctas": 3, "quant_mode": q_mode},
            ]
        else:
            raw_templates = [
                {"name": "attn_128t_4w", "threads": 128, "head_dim": hd, "max_regs": 96, "min_ctas": 2, "quant_mode": q_mode},
                {"name": "attn_128t_lean", "threads": 128, "head_dim": hd, "max_regs": 64, "min_ctas": 3, "quant_mode": q_mode},
            ]
        for t in raw_templates:
            warps = t["threads"] // 32
            # s_m[kWarps] + s_l[kWarps] + s_o[kWarps][32] (<256 floats -> Pure-INT legal!)
            t["static_smem_bytes"] = (2 * warps + warps * 32) * 4
            t["barriers"] = 2
            t["require_evict_first"] = sm_num >= 80
            t["forbid_evict_first"] = False

    elif op_norm == "moe_route":
        m_mode = _MOE_MODE_MAP[e_norm or "topk_softmax"]
        tk = top_k if top_k is not None else 2
        if e_norm == "route_dedup_ballot":
            raw_templates = [
                {"name": "moe_dedup_32t", "threads": 32, "top_k": tk, "max_regs": 64, "min_ctas": 4, "moe_mode": m_mode},
                {"name": "moe_dedup_32t_lean", "threads": 32, "top_k": tk, "max_regs": 48, "min_ctas": 6, "moe_mode": m_mode},
            ]
        elif threads is not None:
            raw_templates = [
                {"name": "user_moe", "threads": threads, "top_k": tk, "max_regs": 64, "min_ctas": 2, "moe_mode": m_mode},
                {"name": "user_moe_lean", "threads": threads, "top_k": tk, "max_regs": 48, "min_ctas": 3, "moe_mode": m_mode},
            ]
        else:
            raw_templates = [
                {"name": "moe_128t_4w", "threads": 128, "top_k": tk, "max_regs": 64, "min_ctas": 3, "moe_mode": m_mode},
                {"name": "moe_256t_8w", "threads": 256, "top_k": tk, "max_regs": 64, "min_ctas": 2, "moe_mode": m_mode},
                {"name": "moe_128t_lean", "threads": 128, "top_k": tk, "max_regs": 48, "min_ctas": 4, "moe_mode": m_mode},
            ]
        for t in raw_templates:
            t["static_smem_bytes"] = 0
            t["barriers"] = 0

    elif op_norm == "lm_head_screen":
        q_mode = _QUANT_MODE_MAP["lm_head_screen"][q_norm or "q8_cert"]
        if threads is not None:
            raw_templates = [
                {"name": "user_lmhead", "threads": threads, "rows_per_cta": 64, "max_regs": 64, "min_ctas": 2, "quant_mode": q_mode},
                {"name": "user_lmhead_lean", "threads": threads, "rows_per_cta": 32, "max_regs": 48, "min_ctas": 3, "quant_mode": q_mode},
            ]
        else:
            raw_templates = [
                {"name": "lmhead_128t_r64", "threads": 128, "rows_per_cta": 64, "max_regs": 64, "min_ctas": 3, "quant_mode": q_mode},
                {"name": "lmhead_256t_r128", "threads": 256, "rows_per_cta": 128, "max_regs": 64, "min_ctas": 2, "quant_mode": q_mode},
                {"name": "lmhead_128t_lean", "threads": 128, "rows_per_cta": 32, "max_regs": 48, "min_ctas": 4, "quant_mode": q_mode},
            ]
        for t in raw_templates:
            warps = t["threads"] // 32
            t["static_smem_bytes"] = (2 * warps * 4) if q_norm == "q8_cert" else 0
            t["barriers"] = 1 if q_norm == "q8_cert" else 0
            t["require_evict_first"] = sm_num >= 80
            t["forbid_evict_first"] = False

    elif op_norm == "trellis_dp":
        dp_mode = _TRELLIS_DP_MODE_MAP[e_norm or "prmt_fp32"]
        st_n = states if states is not None else 64
        steps_n = steps if steps is not None else 32
        base_th = threads if threads is not None else max(64, st_n)
        raw_templates = [
            {
                "name": f"trellis_dp_s{st_n}_t{base_th}",
                "threads": base_th,
                "states": st_n,
                "branch": 4,
                "branch_bits": 2,
                "steps": steps_n,
                "max_regs": 80,
                "min_ctas": 3 if base_th <= 128 else 2,
                "dp_mode": dp_mode,
            },
            {
                "name": f"trellis_dp_s{st_n}_t{base_th}_wide",
                "threads": base_th,
                "states": st_n,
                "branch": 4,
                "branch_bits": 2,
                "steps": steps_n,
                "max_regs": 96,
                "min_ctas": 2,
                "dp_mode": dp_mode,
            },
        ]
        for t in raw_templates:
            t["static_smem_bytes"] = (2 * st_n + steps_n * st_n) * 4
            t["barriers"] = 2

    else:  # imma
        q_mode = _QUANT_MODE_MAP["imma"][q_norm or "int8"]
        use_swapab = (
            sm_num >= 80
            and (
                (q_norm in IMMA_SWAPAB_ONLY_QUANTS)
                or (
                    q_norm == "int8"
                    and (
                        oe_norm == "fwht128_out"
                        or group_m is not None
                        or (m_dim is not None and m_dim >= 512 and n_dim is not None and n_dim >= 512)
                    )
                )
            )
        )
        if use_swapab:
            bm_s, wm_s, wn_s, w_u4, aux_w = _SWAPAB_SPEC[q_norm or "int8"]
            gm_eff = group_m if group_m is not None else 8
            aux_b = (aux_w if aux_w > 0 else 1) * 4
            epi_b = (16 * 128 if oe_norm == "fwht128_out" else 1) * 4
            cands_swapab: list[dict[str, Any]] = []
            for stg in (3, 2):
                smem_b = stg * (bm_s * 4 + w_u4) * 16 + aux_b + epi_b
                if smem_b > _MAX_STATIC_SMEM_BYTES:
                    continue
                cands_swapab.append(
                    {
                        "name": f"swapab_{bm_s}x128x64_s{stg}_256t",
                        "engine": "swapab",
                        "out_epilogue": oe_norm or "plain",
                        "group_m": gm_eff,
                        "bm": bm_s, "bn": 128, "bk": 64, "stages": stg,
                        "warps_m": wm_s, "warps_n": wn_s, "threads": 256,
                        "max_regs": 128, "min_ctas": 2, "quant_mode": q_mode,
                        "static_smem_bytes": smem_b,
                    }
                )
            raw_templates = cands_swapab
            for t in raw_templates:
                sw_shift, sw_mask = closed_form_swizzle(t["bk"])
                t["swizzle_shift"] = sw_shift
                t["swizzle_mask"] = sw_mask
                t["barriers"] = 3 if oe_norm == "fwht128_out" else 2
                t["forbid_evict_first"] = True
                t["require_evict_first"] = False
        elif sm_num >= 80:
            # Enforce BK >= 64 on sm_80+ (BAN-18: BK=32 has kSbCount=1 and loses 35-58% TOPS)
            # 256t (4x2 warps) on 64x64x64 gives kWm=1, kWn=4 (16 accs -> <=80..128 regs, 0 B stack across all quants)
            cands_imma: list[dict[str, Any]] = [
                {
                    "name": "imma_64x64x64_s3_256t",
                    "engine": "classic",
                    "out_epilogue": "plain",
                    "bm": 64, "bn": 64, "bk": 64, "stages": 3,
                    "warps_m": 4, "warps_n": 2, "threads": 256,
                    "max_regs": 128, "min_ctas": 2, "quant_mode": q_mode,
                },
                {
                    "name": "imma_64x64x64_s2_256t_lean",
                    "engine": "classic",
                    "out_epilogue": "plain",
                    "bm": 64, "bn": 64, "bk": 64, "stages": 2,
                    "warps_m": 4, "warps_n": 2, "threads": 256,
                    "max_regs": 80, "min_ctas": 3, "quant_mode": q_mode,
                },
                {
                    "name": "imma_64x64x64_s3_128t",
                    "engine": "classic",
                    "out_epilogue": "plain",
                    "bm": 64, "bn": 64, "bk": 64, "stages": 3,
                    "warps_m": 2, "warps_n": 2, "threads": 128,
                    "max_regs": 128, "min_ctas": 4, "quant_mode": q_mode,
                },
                {
                    "name": "imma_128x64x64_s2_256t",
                    "engine": "classic",
                    "out_epilogue": "plain",
                    "bm": 128, "bn": 64, "bk": 64, "stages": 2,
                    "warps_m": 4, "warps_n": 2, "threads": 256,
                    "max_regs": 128, "min_ctas": 2, "quant_mode": q_mode,
                },
                {
                    "name": "imma_128x128x64_s2_256t_wide",
                    "engine": "classic",
                    "out_epilogue": "plain",
                    "bm": 128, "bn": 128, "bk": 64, "stages": 2,
                    "warps_m": 4, "warps_n": 2, "threads": 256,
                    "max_regs": 240, "min_ctas": 1, "quant_mode": q_mode,
                },
            ]
            # Promote 128x128 wide prefill candidate when large M & N and high reg budget
            if (
                (m_dim is not None and m_dim >= 512)
                and (n_dim is not None and n_dim >= 512)
                and (max_regs is None or max_regs >= 160)
                and (min_ctas is None or min_ctas <= 1)
            ):
                cands_imma = [cands_imma[4], cands_imma[3], cands_imma[0], cands_imma[1]]
            raw_templates = cands_imma
            for t in raw_templates:
                sw_shift, sw_mask = closed_form_swizzle(t["bk"])
                t["swizzle_shift"] = sw_shift
                t["swizzle_mask"] = sw_mask
                t["static_smem_bytes"] = t["stages"] * (t["bm"] + t["bn"]) * t["bk"]
                t["barriers"] = 2
                t["forbid_evict_first"] = True
                t["require_evict_first"] = False
        else:
            # sm_75 Turing IMMA.8816 (64 KiB SMEM, 32 max warps/SM)
            raw_templates = [
                {
                    "name": "imma75_64x64x32_s2_128t",
                    "engine": "classic",
                    "out_epilogue": "plain",
                    "bm": 64, "bn": 64, "bk": 32, "stages": 2,
                    "warps_m": 2, "warps_n": 2, "threads": 128,
                    "max_regs": 80, "min_ctas": 2, "quant_mode": q_mode,
                },
                {
                    "name": "imma75_64x32x32_s2_128t",
                    "engine": "classic",
                    "out_epilogue": "plain",
                    "bm": 64, "bn": 32, "bk": 32, "stages": 2,
                    "warps_m": 2, "warps_n": 2, "threads": 128,
                    "max_regs": 80, "min_ctas": 2, "quant_mode": q_mode,
                },
                {
                    "name": "imma75_32x32x32_s2_128t",
                    "engine": "classic",
                    "out_epilogue": "plain",
                    "bm": 32, "bn": 32, "bk": 32, "stages": 2,
                    "warps_m": 2, "warps_n": 2, "threads": 128,
                    "max_regs": 64, "min_ctas": 2, "quant_mode": q_mode,
                },
            ]
            for t in raw_templates:
                sw_shift, sw_mask = closed_form_swizzle(t["bk"])
                t["swizzle_shift"] = sw_shift
                t["swizzle_mask"] = sw_mask
                t["static_smem_bytes"] = t["stages"] * (t["bm"] + t["bn"]) * t["bk"]
                t["barriers"] = 2
                t["forbid_evict_first"] = True
                t["require_evict_first"] = False

    # Filter & score candidates against exact SM hardware caps and user constraints
    valid: list[dict[str, Any]] = []
    rejected_reasons: list[str] = []

    for cand in raw_templates:
        c = dict(cand)
        if threads is not None and c["threads"] != threads:
            rejected_reasons.append(f"{c['name']}: threads={c['threads']} != requested {threads}")
            continue

        eff_reg = min(c["max_regs"], max_regs) if max_regs is not None else c["max_regs"]
        eff_reg, dz_warn = _avoid_sm86_89_dead_zone(sm_num, c["threads"], eff_reg, max_regs)
        if dz_warn and dz_warn not in warnings:
            warnings.append(dz_warn)
        c["max_regs"] = eff_reg

        # Exact SMEM accounting including per-CTA reserved SMEM (+1024 B on sm_80..sm_121a)
        smem_with_rsv = _align_up(c["static_smem_bytes"] + reserved_smem_bytes, smem_align_bytes)
        if c["static_smem_bytes"] > 0 and smem_with_rsv > smem_cap_bytes:
            rejected_reasons.append(
                f"{c['name']}: SMEM {c['static_smem_bytes']}B + {reserved_smem_bytes}B reserved = {smem_with_rsv}B > cap {smem_cap_bytes}B"
            )
            continue

        ctas, warps, occ_pct = _estimate_occupancy(
            sm_norm, c["max_regs"], c["static_smem_bytes"], c["threads"], c.get("barriers")
        )
        req_ctas = min_ctas if min_ctas is not None else c["min_ctas"]
        if ctas < req_ctas:
            if min_ctas is not None:
                rejected_reasons.append(
                    f"{c['name']}: achievable ctas/SM={ctas} (regs={c['max_regs']}, smem={smem_with_rsv}B) < requested min_ctas={min_ctas}"
                )
                continue
            req_ctas = max(1, ctas)

        # Ensure __launch_bounds__(threads, min_ctas) does not silently loosen max_regs above the policy cap
        # (ptxas ignores -maxrregcount when 2-arg __launch_bounds__ implies a higher per-thread register ceiling).
        lb_reg_ctas = max(1, min(ctas, max_regs_per_sm // max(1, c["threads"] * c["max_regs"])))
        c["min_ctas"] = max(req_ctas, lb_reg_ctas)
        c["use_1arg_launch_bounds"] = (max_regs_per_sm // max(1, c["threads"] * c["min_ctas"])) > c["max_regs"]
        c["effective_smem_bytes"] = smem_with_rsv if c["static_smem_bytes"] > 0 else 0
        c["reserved_smem_bytes"] = reserved_smem_bytes
        c["est_ctas_per_sm"] = ctas
        c["est_warps_per_sm"] = warps
        c["est_occupancy_pct"] = occ_pct
        valid.append(c)

    if not valid:
        detail = "; ".join(rejected_reasons[:4]) or "no hardware-legal candidate matched constraints"
        raise ValueError(
            f"No valid `{op_norm}` policy exists for `{sm_norm}` under given constraints ({detail}). "
            "Relax `--max-smem-kb`, `--min-ctas`, `--threads`, or `--max-regs`."
        )

    return {
        "op": op_norm,
        "sm": sm_norm,
        "sm_num": sm_num,
        "rung": rung_label(sm_num),
        "quant": q_norm,
        "epilogue": e_norm,
        "out_epilogue": oe_norm,
        "kernel_name": default_kernel_name(op_norm, sm_num, q_norm, e_norm, oe_norm),
        "hw_caps": {
            "max_regs_per_sm": max_regs_per_sm,
            "max_warps_per_sm": max_warps_per_sm,
            "max_ctas_per_sm": max_ctas_per_sm,
            "max_smem_per_sm": max_smem_per_sm,
            "reserved_smem_bytes": reserved_smem_bytes,
            "smem_align_bytes": smem_align_bytes,
            "max_barriers_per_sm": max_barriers_per_sm,
            "max_smem_per_block": max_smem_per_block,
        },
        "warnings": warnings,
        "candidates": valid[: max(1, max_candidates)],
    }

"""SM parsing, naming, swizzle, alignment, and dead-zone helpers for `codegen_policy`."""
from __future__ import annotations

import re

from ..config_loader import load_domains_and_naming_cfg, load_rungs_cfg
from ..cuda_caps import resolve_sm_hw_caps_authoritative
from ..ptxas_tool import _SM_HW_CAPS

_SM_NUM_RE = re.compile(r"^(?:sm_)?(\d+)([af])?$", re.IGNORECASE)
_DN_CFG = load_domains_and_naming_cfg()
_RUNGS_CFG = load_rungs_cfg()
_OP_DOMAINS: dict[str, str] = dict(_DN_CFG["op_domains"])
_RUNG_SM_RANGES: tuple[tuple[int, int, str], ...] = tuple(
    (int(_RUNGS_CFG["rungs"][r]["sm_min"]), int(_RUNGS_CFG["rungs"][r]["sm_max"]), str(_RUNGS_CFG["rungs"][r]["short_label"]))
    for r in _RUNGS_CFG["rung_order"]
)


def parse_sm_arch(sm: str) -> tuple[str, int]:
    """Normalize and validate an SM architecture string against NVIDIA headers / live driver / fallback."""
    raw = (sm or "").strip().lower()
    m = _SM_NUM_RE.match(raw)
    if not m:
        raise ValueError(f"Invalid `--sm` architecture `{sm}` (expected e.g. `sm_89`, `sm_80`, `sm_120a`).")
    sm_num = int(m.group(1))
    suffix = m.group(2) or ""
    norm = f"sm_{sm_num}a" if sm_num in (90, 100, 103, 107, 110, 120, 121) and not suffix else f"sm_{sm_num}{suffix}"
    resolve_sm_hw_caps_authoritative(norm, fallback_table=_SM_HW_CAPS)
    return norm, sm_num


def rung_label(sm_num: int) -> str:
    for lo, hi, lbl in _RUNG_SM_RANGES:
        if lo <= sm_num <= hi:
            return lbl
    return "r5"


_CANONICAL_KERNEL_NAME_RE = re.compile(str(_DN_CFG["naming"]["kernel_name_regex"]))
_FORBIDDEN_KERNEL_TOKEN_RE = re.compile(
    r"(?:^|_)(?:" + "|".join(_DN_CFG["naming"]["forbidden_kernel_tokens"]) + r")(?:_|$)"
)


def _dedup_domain_stage(domain: str, stage: str | None) -> str:
    """Join `<op_domain>` and `<stage>` without repeating any >=3-char token already present in `<op_domain>`."""
    dom_toks = [t for t in domain.split("_") if t]
    if not stage:
        return "_".join(dom_toks)
    dom_seen = {t for t in dom_toks if len(t) >= 3}
    stage_toks = [t for t in str(stage).split("_") if t]
    kept = [t for t in stage_toks if t not in dom_seen]
    # Keep original stage only if stripping would leave nothing at all.
    tail = kept or stage_toks
    return "_".join([*dom_toks, *tail])


def validate_canonical_kernel_name(name: str) -> list[str]:
    """Validate kernel symbol against canonical `k_<rung>_<op_domain>_<stage>[_<variant>]` rules."""
    from ..hygiene_scanners_parts.contracts_and_naming import _CANONICAL_OP_TOKEN_RE

    errs: list[str] = []
    if not _CANONICAL_KERNEL_NAME_RE.match(name):
        errs.append(f"non-canonical format `{name}` (expected lowercase `k_<rung>_<op_domain>_<stage>[_<variant>]`).")
        return errs
    body = "_".join(name.split("_")[2:])
    toks = body.split("_")
    dups = sorted({t for i, t in enumerate(toks) if len(t) >= 3 and t in toks[i + 1 :]})
    if dups:
        errs.append(f"tautological repeated token(s) {dups} in `{name}`.")
    fm = _FORBIDDEN_KERNEL_TOKEN_RE.search(body)
    if fm:
        errs.append(f"forbidden plan/level/workflow token `{fm.group(0).strip('_')}` in `{name}`.")
    if not _CANONICAL_OP_TOKEN_RE.search(name):
        errs.append(f"missing recognized op-matcher token in `{name}` (KB/NCU/NSYS matchers cannot auto-bind).")
    return errs


def default_kernel_name(
    op: str,
    sm_num: int,
    quant: str | None,
    epilogue: str | None,
    out_epilogue: str | None = None,
    io_dtype: str | None = None,
    kv_pack: str | None = None,
    split_active: bool = False,
    *,
    head_dim: int | None = None,
    scale_fmt: str | None = None,
    fast_exp: str | None = None,
    part_dtype: str | None = None,
    split_k_mode: str | None = None,
    d_m_ptr: bool = False,
) -> str:
    """Canonical `k_<rung>_<op_domain>_<stage>[_<qualifiers>]` symbol builder backed by `config/domains_and_naming.toml`."""
    rung = rung_label(sm_num)
    dom = _OP_DOMAINS.get(op, _OP_DOMAINS["imma"])
    io_sfx = f"_{io_dtype}" if (io_dtype and io_dtype != "fp32") else ""
    hd_sfx = f"_d{head_dim}" if (head_dim is not None and head_dim != 128) else ""
    sc_sfx = f"_sc{scale_fmt}" if (scale_fmt and scale_fmt != "ue8m7") else ""
    exp_sfx = "_cw" if fast_exp == "cody_waite" else ""
    pd_sfx = f"_p{part_dtype}" if (part_dtype and part_dtype != "fp32") else ""
    dm_sfx = "_dm" if d_m_ptr else ""
    if op == "gemv":
        return f"k_{rung}_{_dedup_domain_stage(dom, quant)}{io_sfx}"
    if op == "norm_quant":
        return f"k_{rung}_{_dedup_domain_stage(dom, epilogue)}{io_sfx}"
    if op == "attn_decode":
        pk_sfx = "_p4k" if kv_pack == "paged_4k" else ""
        sp_sfx = "_splitkv" if split_active else ""
        return f"k_{rung}_{_dedup_domain_stage(dom, quant)}{hd_sfx}{pk_sfx}{sc_sfx}{exp_sfx}{io_sfx}{sp_sfx}"
    if op in ("moe_route", "trellis_dp"):
        return f"k_{rung}_{_dedup_domain_stage(dom, epilogue)}"
    if op == "attn_prefill":
        stem = _dedup_domain_stage(dom, quant)
        if quant == "dp4a_flash_prefill":
            return f"k_{rung}_{stem}{hd_sfx}{sc_sfx}"
        return f"k_{rung}_{stem}{hd_sfx}{io_sfx}"
    if op == "attn_verify":
        pk_sfx = "_p4k" if kv_pack == "paged_4k" else ""
        sp_sfx = "_splitkv" if split_active else ""
        return f"k_{rung}_{_dedup_domain_stage(dom, quant)}{hd_sfx}{pk_sfx}{sc_sfx}{pd_sfx}{io_sfx}{sp_sfx}"
    if op == "train_bwd":
        sp_k = "_splitk" if split_active else ""
        return f"k_{rung}_{_dedup_domain_stage(dom, quant)}{sp_k}{dm_sfx}"
    if op == "embed":
        return f"k_{rung}_{_dedup_domain_stage(dom, quant)}{io_sfx}"
    if op == "sublayer_l2":
        return f"k_{rung}_{_dedup_domain_stage(dom, quant)}{io_sfx}"
    if op == "rung_isa":
        return f"k_{rung}_{_dedup_domain_stage(dom, quant)}{io_sfx}"
    if op in ("lm_head_screen", "repack", "gdn_ssm", "moe_gemm", "train_opt", "sample", "spec_ctrl", "vision", "collective"):
        return f"k_{rung}_{_dedup_domain_stage(dom, quant)}"
    sp_k_sfx = ("_streamk" if split_k_mode == "streamk" else "_splitk") if split_active else ""
    stem = _dedup_domain_stage(dom, quant)
    if out_epilogue and out_epilogue != "plain":
        return f"k_{rung}_{stem}_{out_epilogue}{io_sfx}{pd_sfx}{sp_k_sfx}{dm_sfx}"
    return f"k_{rung}_{stem}{io_sfx}{pd_sfx}{sp_k_sfx}{dm_sfx}"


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
    """Compatibility wrapper around universal 4-SMSP dead-zone snapper (`snap_reg_cap_universal`)."""
    from .reg_budget import snap_reg_cap_universal

    arch = f"sm_{sm_num}a" if sm_num in (90, 100, 103, 107, 110, 120, 121) else f"sm_{sm_num}"
    snapped, _lb_ctas, warns = snap_reg_cap_universal(
        arch, threads, reg_cap, smem_bytes=0, barriers=None, user_max_regs=user_max_regs, fallback_table=_SM_HW_CAPS
    )
    return snapped, (warns[0] if warns else None)

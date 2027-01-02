"""Shared template paths, regexes, and type/name mappers for `codegen_tool`."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from ..codegen_core import resolve_template_dir
from ..codegen_policy import EXL3_BITS, EXL3_QUANTS, FITQ2_SPECS, VDICT_QUANTS
from ..config_loader import load_kernel_wiring_cfg

TEMPLATES_DIR = resolve_template_dir("kernels", "cuda")
RUNTIME_TEMPLATES_DIR = resolve_template_dir("runtime", "cuda")

_TMPL_SECTION_RE = re.compile(
    r"//\s*@tmpl:begin\s+([A-Za-z0-9_]+)[ \t]*\n(.*?)//\s*@tmpl:end\s+\1\b",
    re.DOTALL,
)
_TMPL_PLACEHOLDER_RE = re.compile(r"@@([A-Z0-9_]+)@@")
_RUNTIME_TMPL_CACHE: dict[str, dict[str, str]] = {}


def load_runtime_tmpl_sections(filename: str) -> dict[str, str]:
    """Load and cache `// @tmpl:begin NAME ... // @tmpl:end NAME` blocks from `templates/runtime/`."""
    cached = _RUNTIME_TMPL_CACHE.get(filename)
    if cached is not None:
        return cached
    text = (RUNTIME_TEMPLATES_DIR / filename).read_text(encoding="utf-8")
    sections = {m.group(1): m.group(2).rstrip("\n") + "\n" for m in _TMPL_SECTION_RE.finditer(text)}
    _RUNTIME_TMPL_CACHE[filename] = sections
    return sections


def subst_tmpl(tmpl: str, mapping: dict[str, Any]) -> str:
    """Single-pass `@@KEY@@` substitution (safe against values containing placeholder tokens)."""
    return _TMPL_PLACEHOLDER_RE.sub(lambda m: str(mapping[m.group(1)]) if m.group(1) in mapping else m.group(0), tmpl)

_PRIM_BLOCK_RE = re.compile(
    r"//\s*@prim:begin\s+([A-Za-z0-9_]+)\s*\n(.*?)//\s*@prim:end\s+\1\b",
    re.DOTALL,
)
_SECTION_BLOCK_RE = re.compile(
    r"//\s*@section:begin\s+([A-Za-z0-9_]+)\s*\n(.*?)//\s*@section:end\s+\1\b",
    re.DOTALL,
)


def _load_tagged_blocks(path: Path, pattern: re.Pattern[str]) -> dict[str, str]:
    text = path.read_text(encoding="utf-8")
    return {m.group(1): m.group(2).strip("\n") for m in pattern.finditer(text)}


_FITQ2_FAM_NAMES: dict[int, str] = {
    int(k): str(v) for k, v in load_kernel_wiring_cfg()["fitq2_fam_names"].items()
}


def pascal_suffix(name: str) -> str:
    return "".join(part[:1].upper() + part[1:] for part in name.split("_") if part)


def _vdict_type_expr(quant: str) -> str:
    if quant == "plain8_g32":
        return "VDictPlain8G<5>"
    if quant == "plain8_g512":
        return "VDictPlain8G<9>"
    return f"VDict{pascal_suffix(quant)}"


def _vdict_section_name(quant: str) -> str:
    return "vdict_plain8_g" if quant in ("plain8_g32", "plain8_g512") else f"vdict_{quant}"


def _swapab_w_type(quant: str, bn: int = 128) -> str:
    if quant in EXL3_QUANTS:
        return f"SwapWExl3<{EXL3_BITS[quant]}, {bn}>" if bn != 128 else f"SwapWExl3<{EXL3_BITS[quant]}>"
    if quant in FITQ2_SPECS:
        fam, vv, ll, ksc, wc, wf, fb, sc, dl, c256, uh, _bpw = FITQ2_SPECS[quant]
        return f"SwapWFitq2<gpu_triage_cg::Fitq2Fam{pascal_suffix(_FITQ2_FAM_NAMES[fam])}, {vv}, {ll}, {ksc}, {wc}, {wf}, {fb}, {sc}, {dl}, {c256}, 0x{uh:08X}u>"
    if quant == "plain8_g32":
        return "SwapWVdictPlain8<5>"
    if quant == "plain8_g512":
        return "SwapWVdictPlain8<9>"
    if quant == "mxfp4_prmt":
        return "SwapWVdictMxfp4Prmt"
    if quant in VDICT_QUANTS:
        return f"SwapWVdictUnscaled<gpu_triage_cg::VDict{pascal_suffix(quant)}>"
    return f"SwapW{pascal_suffix(quant)}"


def _extract_namespace_body(path: Path) -> str:
    text = path.read_text(encoding="utf-8")
    m = re.search(r"namespace\s+gpu_triage_cg\s*\{(.*)\}\s*//\s*namespace\s+gpu_triage_cg", text, re.DOTALL)
    if not m:
        raise RuntimeError(f"Template `{path.name}` is missing `namespace gpu_triage_cg {{ ... }}`.")
    return m.group(1).strip("\n")


_CG_PRIM_BLOCK_RE = re.compile(
    r"//\s*@cg:prim:begin\s+([A-Za-z0-9_]+)\s*\n(.*?)//\s*@cg:prim:end\s+\1\b",
    re.DOTALL,
)
_CG_SEC_BLOCK_RE = re.compile(
    r"//\s*@cg:sec:begin\s+([A-Za-z0-9_.:-]+)\s*\n(.*?)//\s*@cg:sec:end\s+\1\b",
    re.DOTALL,
)


_SHARED_POLICY_TEMPLATES: dict[str, str] = {}


def _get_shared_policy_templates() -> dict[str, str]:
    if not _SHARED_POLICY_TEMPLATES:
        from .policy_render import load_policy_templates

        _SHARED_POLICY_TEMPLATES.update(load_policy_templates())
    return _SHARED_POLICY_TEMPLATES


def _render_compact_policy_alias(op: str, cand: dict[str, Any], struct_name: str) -> tuple[str | None, str]:
    """Return `(policy_template_key, 1-line using alias)` for zero-clone `--shared-header` multi-kernel projects."""
    from .policy_render import render_policy_alias

    _get_shared_policy_templates()
    return render_policy_alias(op, cand, struct_name)

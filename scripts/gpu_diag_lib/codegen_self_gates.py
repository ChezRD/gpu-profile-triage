"""Fail-closed self-integrity linter for codegen Python modules, CUDA templates, and runtime ABI surfaces."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from .codegen_self_gates_parts.closure_and_ssot_gates import _scan_closure_and_ssot_gates
from .codegen_self_gates_parts.common import (
    _PLAN_ID_CONTENT_RE,
    _PLAN_ID_FILENAME_RE,
)
from .codegen_self_gates_parts.runtime_and_cli_gates import _scan_runtime_and_cli_gates
from .codegen_self_gates_parts.template_and_naming_gates import _scan_template_and_naming_gates


def _scan_codegen_contract_gates(skill_dir: Path) -> list[str]:
    """Run mechanical AST/contract anti-stub checks on skill codegen scripts and templates."""
    lib_dir = skill_dir / "scripts" / "gpu_diag_lib"
    diag_py = skill_dir / "scripts" / "gpu_diag.py"
    is_live_skill = skill_dir.resolve() == Path(__file__).resolve().parents[2]
    errs: list[str] = []
    errs.extend(_scan_runtime_and_cli_gates(skill_dir, lib_dir, diag_py, is_live_skill))
    errs.extend(_scan_template_and_naming_gates(skill_dir, lib_dir, is_live_skill))
    errs.extend(_scan_closure_and_ssot_gates(skill_dir, lib_dir, is_live_skill))
    return errs


def lint_codegen_skill(skill_dir: Path) -> dict[str, Any]:
    """Fail-closed self-integrity linter for codegen Python modules, CUDA templates, and runtime ABI."""
    errors: list[str] = []
    plan_id_leaks = 0
    anti_stub_violations = 0

    # Ephemeral plan/task ID gate on production templates & scripts/gpu_diag_lib
    for prod_dir, prod_exts in (
        (skill_dir / "templates", {".cu", ".cuh", ".h", ".hpp", ".c", ".tmpl", ".py"}),
        (skill_dir / "scripts" / "gpu_diag_lib", {".py"}),
    ):
        if not prod_dir.is_dir():
            continue
        for fp in sorted(prod_dir.rglob("*")):
            if not fp.is_file() or "__pycache__" in fp.parts or fp.suffix not in prod_exts:
                continue
            rel_s = fp.relative_to(skill_dir).as_posix()
            fm = _PLAN_ID_FILENAME_RE.search(fp.stem)
            if fm:
                plan_id_leaks += 1
                errors.append(
                    f"PLAN_ID_LEAK: `{rel_s}` filename contains ephemeral plan/task ID `{fm.group(0).strip('_')}` "
                    "— name files by algorithm/domain."
                )
            ftxt = fp.read_text(encoding="utf-8", errors="replace")
            cm = _PLAN_ID_CONTENT_RE.search(ftxt)
            if cm:
                line_no = ftxt.count("\n", 0, cm.start()) + 1
                plan_id_leaks += 1
                errors.append(
                    f"PLAN_ID_LEAK: `{rel_s}:{line_no}` contains ephemeral plan/task ID `{cm.group(0).strip()}` "
                    "— use domain/algorithm names instead of plan item IDs."
                )

    # PROVEN-REJECT defaults & dangling ring ABI surface gates
    cb_path = skill_dir / "scripts" / "gpu_diag_lib" / "codegen_bundle.py"
    if cb_path.is_file():
        cb_txt = cb_path.read_text(encoding="utf-8", errors="replace")
        m_anchor = re.search(r"_RUNG_ANCHOR_ISA\s*:\s*[^=]+=\s*\{(.*?)\}", cb_txt, re.DOTALL)
        if m_anchor:
            anchor_body = m_anchor.group(1)
            if "_RUNGS_CFG" in anchor_body:
                from .config_loader import load_rungs_cfg as _load_rungs_check

                r_labels = {
                    str(v.get("short_label") or "")
                    for v in (_load_rungs_check(skill_dir / "config").get("rungs") or {}).values()
                }
                has_r2dc = "r2dc" in r_labels
            else:
                has_r2dc = ('"r2dc"' in anchor_body) or ("'r2dc'" in anchor_body)
            if not has_r2dc:
                anti_stub_violations += 1
                errors.append(
                    "PROVEN_REJECT_DEFAULT: `scripts/gpu_diag_lib/codegen_bundle.py` `_RUNG_ANCHOR_ISA` is missing `r2dc` "
                    "(causes `sm_80` A100 to silently fall back to `dp4a_4row`)."
                )
        for m_dec in re.finditer(r'"op"\s*:\s*"attn_decode"[^\}]{0,400}', cb_txt, re.DOTALL):
            if re.search(r'"fast_exp"\s*:\s*"cody_waite"', m_dec.group(0)):
                lno = cb_txt.count("\n", 0, m_dec.start()) + 1
                anti_stub_violations += 1
                errors.append(
                    f"PROVEN_REJECT_DEFAULT: `scripts/gpu_diag_lib/codegen_bundle.py:{lno}` defaults `attn_decode` "
                    "to `fast_exp=cody_waite` (PROVEN REJECT +16..24% slower in GQA decode; use `hw_ex2`)."
                )

    at_path = skill_dir / "scripts" / "gpu_diag_lib" / "codegen_autotune.py"
    if at_path.is_file():
        at_txt = at_path.read_text(encoding="utf-8", errors="replace")
        m_sm34 = re.search(r"\belse\s+34\b", at_txt)
        if m_sm34:
            lno = at_txt.count("\n", 0, m_sm34.start()) + 1
            anti_stub_violations += 1
            errors.append(
                f"PROVEN_REJECT_DEFAULT: `scripts/gpu_diag_lib/codegen_autotune.py:{lno}` hardcodes `else 34` SMs "
                "(probe live GPU or derive from target rung instead of consumer SKU hardcode)."
            )

    reg_path = skill_dir / "scripts" / "gpu_diag_lib" / "codegen_codec_registry.py"
    tpl_cuda_dir = skill_dir / "templates" / "backends" / "cuda"
    if not tpl_cuda_dir.is_dir():
        tpl_cuda_dir = skill_dir / "templates" / "cuda"
    if reg_path.is_file() and tpl_cuda_dir.is_dir():
        reg_txt = reg_path.read_text(encoding="utf-8", errors="replace")
        abi_m = re.search(r"def render_cg_ring_abi_h.*?return\s+.*?\"\"\"(.*?)\"\"\"", reg_txt, re.DOTALL)
        if abi_m:
            abi_src = abi_m.group(1)
            all_cuh = "\n".join(p.read_text(encoding="utf-8", errors="replace") for p in sorted(tpl_cuda_dir.glob("*.cuh")))
            skip_structs = {"CgWorkspaceReq", "CgMoeVramRingSlot"}
            for _s_body, s_name in re.findall(r"typedef struct\s+\w+\s*\{(.*?)\}\s*(\w+)\s*;", abi_src, re.DOTALL):
                if s_name in skip_structs:
                    continue
                if not re.search(rf"\b{re.escape(s_name)}\b", all_cuh):
                    anti_stub_violations += 1
                    errors.append(
                        f"DANGLING_ABI_STRUCT: `cg_ring_abi.h` struct `{s_name}` is never referenced by any `.cuh` kernel template."
                    )
            cmd_enums = list(dict.fromkeys(re.findall(r"\b(CG_CMD_[A-Z0-9_]+)\b", abi_src)))
            unused_cmds = [e for e in cmd_enums if not re.search(rf"\b{re.escape(e)}\b", all_cuh)]
            if unused_cmds:
                anti_stub_violations += 1
                errors.append(
                    f"DANGLING_ABI_ENUM: {len(unused_cmds)}/{len(cmd_enums)} `CG_CMD_*` enum(s) in `cg_ring_abi.h` "
                    f"are never dispatched by any `.cuh` kernel: {', '.join(unused_cmds[:8])}."
                )

    cg_contract_errs = _scan_codegen_contract_gates(skill_dir)
    anti_stub_violations += len(cg_contract_errs)
    errors.extend(cg_contract_errs)

    return {
        "kind": "codegen_lint",
        "skill_dir": str(skill_dir),
        "passed": len(errors) == 0,
        "error_count": len(errors),
        "errors": errors,
        "stats": {
            "plan_id_leaks": plan_id_leaks,
            "anti_stub_violations": anti_stub_violations,
        },
    }

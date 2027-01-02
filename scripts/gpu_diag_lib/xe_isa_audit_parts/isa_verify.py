"""Intel Xe ISA inspection (`xe-isa-inspect`) and declarative rule verification (`xe-isa-verify`)."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from ..common import atomic_write_json
from .asm_parser import _XE_ISA_RULES, collect_xe_isa


def xe_isa_inspect(
    *,
    dump_dir: Path | None = None,
    cmd_argv: list[str] | None = None,
    kernel_re: str | None = None,
    grep_re: str | None = None,
    context: int = 2,
    resources_only: bool = False,
    backend: str = "auto",
    json_out: Path | None = None,
) -> dict[str, Any]:
    work_dir, kernels = collect_xe_isa(dump_dir=dump_dir, cmd_argv=cmd_argv, backend=backend)
    kre = re.compile(kernel_re, re.IGNORECASE) if kernel_re else None
    gre = re.compile(grep_re, re.IGNORECASE) if grep_re else None
    matched = []
    for k in kernels:
        if kre and not kre.search(k["kernel"]):
            continue
        item = {key: val for key, val in k.items() if key != "raw_lines"}
        if not resources_only:
            lines = k["raw_lines"]
            if gre:
                snips = []
                for idx, ln in enumerate(lines):
                    if gre.search(ln):
                        lo = max(0, idx - context)
                        hi = min(len(lines), idx + context + 1)
                        snips.append({"line": idx + 1, "context": lines[lo:hi]})
                item["matches"] = snips[:40]
            else:
                item["preview"] = lines[:60]
        matched.append(item)
    res = {"kind": "xe_isa_inspect", "dump_dir": str(work_dir), "total_kernels": len(kernels), "matched_kernels": len(matched), "kernels": matched[:30]}
    if json_out:
        atomic_write_json(json_out, res)
    return res


def xe_isa_verify(
    *,
    dump_dir: Path | None = None,
    cmd_argv: list[str] | None = None,
    expect: list[str],
    kernel_re: str | None = None,
    backend: str = "auto",
    json_out: Path | None = None,
) -> dict[str, Any]:
    unknown = [r for r in expect if r not in _XE_ISA_RULES]
    if unknown:
        raise RuntimeError(f"Unknown Xe ISA rule(s): {unknown}. Available: {sorted(_XE_ISA_RULES)}")
    work_dir, kernels = collect_xe_isa(dump_dir=dump_dir, cmd_argv=cmd_argv, backend=backend)
    kre = re.compile(kernel_re, re.IGNORECASE) if kernel_re else None
    selected = [k for k in kernels if (not kre or kre.search(k["kernel"]) or kre.search(k.get("display_name") or ""))]
    failures: list[dict[str, Any]] = []
    if not selected:
        failures.append({"kernel": "*", "rule": "NON_EMPTY_KERNELS", "msg": "0 Xe kernels matched (fail-closed)."})
    for k in selected:
        for rname in expect:
            spec = _XE_ISA_RULES[rname]
            val = k.get(spec["field"])
            kind = spec["kind"]
            if (kind == "forbid_field_gt0" and (val or 0) > 0) or (kind == "require_field_gt0" and not (val and val > 0)):
                failures.append({"kernel": k["kernel"], "rule": rname, "value": val, "msg": spec["desc"]})
            elif kind == "require_min" and (val is None or val < spec["min"]):
                msg = spec["desc"]
                if rname == "simd16" and k.get("has_dpas") and val == 8:
                    msg += " [HINT: kernel uses DG2 XMX dpas/dpasw which is natively SIMD8 on acm-g10/g11; pass `simd8_xmx` instead]"
                failures.append({"kernel": k["kernel"], "rule": rname, "value": val, "msg": msg})
            elif kind == "require_max" and (val is not None and val > spec["max"]):
                failures.append({"kernel": k["kernel"], "rule": rname, "value": val, "msg": spec["desc"]})
            elif kind == "simd8_xmx":
                req = 8 if k.get("has_dpas") else 16
                if val is None or val < req:
                    failures.append({"kernel": k["kernel"], "rule": rname, "value": val, "msg": f"SIMD{val} < required SIMD{req} ({'XMX' if k.get('has_dpas') else 'XVE'})."})
            elif kind == "forbid_dp4a_only" and (k.get("dp4a") or 0) > 0 and not k.get("has_dpas"):
                failures.append({"kernel": k["kernel"], "rule": rname, "value": val, "msg": spec["desc"]})
    res = {
        "kind": "xe_isa_verify",
        "passed": len(failures) == 0,
        "dump_dir": str(work_dir),
        "checked_kernels": len(selected),
        "rules": expect,
        "failures": failures[:50],
    }
    if json_out:
        atomic_write_json(json_out, res)
    return res

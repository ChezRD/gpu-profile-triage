"""OpenCL / SYCL / Intel Xe source hygiene scanner & jscpd clone gate (`config/xe/hygiene_rules.toml`)."""
from __future__ import annotations

import json
import re
import shutil
import tempfile
from pathlib import Path
from typing import Any

from .common import get_work_tmp_root, run_cmd
from .config_loader import load_xe_hygiene_rules_cfg
from .file_routing import supported_extensions
from .xe_isa_audit_parts.source_scanner import _scan_opencl_xmx_kernels


def _collect_xe_source_files(src_paths: list[Path]) -> list[Path]:
    allowed = set(supported_extensions(language="opencl")) | set(supported_extensions(language="sycl"))
    files: list[Path] = []
    seen: set[Path] = set()
    for sp in src_paths:
        p = Path(sp)
        if not p.exists():
            raise RuntimeError(f"`xe-hygiene` path not found: `{p}`")
        if p.is_file():
            if p.suffix.lower() in allowed:
                rp = p.resolve()
                if rp not in seen:
                    seen.add(rp)
                    files.append(p)
        else:
            for child in sorted(p.rglob("*")):
                if child.is_file() and child.suffix.lower() in allowed:
                    rp = child.resolve()
                    if rp not in seen:
                        seen.add(rp)
                        files.append(child)
    return files


def _run_xe_jscpd(files: list[Path], *, min_lines: int, min_tokens: int) -> dict[str, Any]:
    from .hygiene_tool import _find_jscpd_bin

    jscpd = _find_jscpd_bin()
    if not jscpd or not files:
        return {"tool_missing": jscpd is None, "clones": 0, "duplicated_lines": 0, "duplicates": []}
    tmp_root = get_work_tmp_root()
    out_dir = Path(tempfile.mkdtemp(prefix="gd_xe_jscpd_", dir=str(tmp_root)))
    try:
        cmd = [
            jscpd,
            "--silent",
            "--reporters", "json",
            "--output", str(out_dir),
            "--min-lines", str(min_lines),
            "--min-tokens", str(min_tokens),
            *[str(f.resolve()) for f in files],
        ]
        run_cmd(cmd, timeout=60)
        rep_p = out_dir / "jscpd-report.json"
        if not rep_p.is_file():
            return {"tool_missing": False, "clones": 0, "duplicated_lines": 0, "duplicates": []}
        rep = json.loads(rep_p.read_text(encoding="utf-8", errors="replace"))
        dups = rep.get("duplicates") or []
        tot = (rep.get("statistics") or {}).get("total") or {}
        return {
            "tool_missing": False,
            "clones": int(tot.get("clones") or len(dups)),
            "duplicated_lines": int(tot.get("duplicatedLines") or 0),
            "duplicates": dups[:40],
        }
    finally:
        shutil.rmtree(out_dir, ignore_errors=True)


def run_xe_hygiene(
    src_paths: list[Path],
    *,
    strict: bool = True,
    check_dupes: bool = True,
    config_dir: Path | None = None,
) -> dict[str, Any]:
    """Scan OpenCL/SYCL source files against `config/xe/hygiene_rules.toml`, XMX traps, and `jscpd` clones."""
    cfg = load_xe_hygiene_rules_cfg(config_dir)
    defs = cfg.get("defaults") or {}
    max_cl_loc = int(defs.get("max_cl_loc") or 3000)
    max_sycl_loc = int(defs.get("max_sycl_loc") or 2000)
    min_dup_lines = int(defs.get("min_dup_lines") or 6)
    min_dup_tokens = int(defs.get("min_dup_tokens") or 50)
    max_dup_clones = int(defs.get("max_dup_clones") or 0)

    compiled_rules = [
        (
            str(r["code"]),
            str(r.get("severity") or "ERROR").upper(),
            re.compile(str(r["pattern"])),
            str(r.get("bypass_tag") or "").strip(),
            str(r.get("advice") or ""),
        )
        for r in (cfg.get("rules") or ())
        if isinstance(r, dict)
    ]

    files = _collect_xe_source_files(src_paths)
    findings: list[dict[str, Any]] = []

    for fp in files:
        raw_bytes = fp.read_bytes()
        txt = raw_bytes.decode("utf-8", errors="replace")
        lines = txt.splitlines()
        loc_lim = max_cl_loc if fp.suffix.lower() in (".cl", ".clh") else max_sycl_loc
        if len(lines) > loc_lim:
            findings.append({
                "code": "HYG-XE-01",
                "severity": "ERROR",
                "file": str(fp),
                "line": len(lines),
                "advice": f"File LOC ({len(lines)}) exceeds limit ({loc_lim}).",
            })
        for idx, ln in enumerate(lines, 1):
            if any(ord(ch) > 127 for ch in ln):
                findings.append({
                    "code": "HYG-XE-01",
                    "severity": "WARN",
                    "file": str(fp),
                    "line": idx,
                    "advice": "Non-ASCII character in kernel source.",
                })
                break
        for idx, ln in enumerate(lines, 1):
            for code, sev, cre, bypass, advice in compiled_rules:
                if cre.search(ln):
                    if bypass and bypass in ln:
                        continue
                    findings.append({
                        "code": code,
                        "severity": sev,
                        "file": str(fp),
                        "line": idx,
                        "snippet": ln.strip()[:120],
                        "advice": advice,
                    })

        if fp.suffix.lower() in (".cl", ".clh"):
            xmx_traps: list[dict[str, Any]] = []
            _scan_opencl_xmx_kernels(str(fp), txt, xmx_traps)
            for tr in xmx_traps:
                findings.append({
                    "code": str(tr.get("code") or "SYNC-XE-02"),
                    "severity": "ERROR",
                    "file": str(tr.get("file") or fp),
                    "line": int(tr.get("line") or 0),
                    "snippet": str(tr.get("snippet") or ""),
                    "advice": str(tr.get("advice") or ""),
                })

    dup_rep = _run_xe_jscpd(files, min_lines=min_dup_lines, min_tokens=min_dup_tokens) if check_dupes else {
        "tool_missing": False, "clones": 0, "duplicated_lines": 0, "duplicates": [],
    }
    if check_dupes and int(dup_rep.get("clones") or 0) > max_dup_clones:
        findings.append({
            "code": "DUP-XE-01",
            "severity": "ERROR",
            "file": str(files[0]) if files else "<dir>",
            "line": 1,
            "advice": f"Detected {dup_rep['clones']} duplicate clone(s) ({dup_rep['duplicated_lines']} lines) via jscpd.",
        })

    err_cnt = sum(1 for f in findings if f["severity"] == "ERROR")
    warn_cnt = sum(1 for f in findings if f["severity"] != "ERROR")
    passed = (len(files) > 0) and (err_cnt == 0) and (not strict or warn_cnt == 0)
    return {
        "kind": "xe_hygiene",
        "files_scanned": len(files),
        "passed": passed,
        "findings": findings,
        "violations": findings,
        "counts": {
            "errors": err_cnt,
            "warnings": warn_cnt,
            "duplicate_clones": int(dup_rep.get("clones") or 0),
            "duplicate_lines": int(dup_rep.get("duplicated_lines") or 0),
        },
        "duplicates": dup_rep,
    }


__all__ = ["run_xe_hygiene"]

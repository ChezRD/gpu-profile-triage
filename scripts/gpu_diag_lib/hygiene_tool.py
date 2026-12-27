"""Single-pass CUDA/C++ source hygiene, jscpd clone gate, & static ban checker (`gpu_diag.py hygiene`)."""
from __future__ import annotations

import json
import re
import shutil
import tempfile
from pathlib import Path
from typing import Any, Callable

from .common import get_work_tmp_root, run_cmd
from .hygiene_lexer import _mask_cpp_comments_only
from .hygiene_scanners import (
    _scan_dead_helpers,
    _scan_naming_recommendations,
    _scan_smem_bank_conflicts,
    _scan_sync_hazards,
    _scan_tu_zoo_and_contracts,
    _scan_unroll_hazards,
)

_STATIC_BANS: list[tuple[str, re.Pattern[str], str]] = [
    ("BAN-14_MMA_H", re.compile(r"#\s*include\s*[<\"](?:mma\.h)[>\"]"), "Forbidden `<mma.h>` header (use direct PTX `mma.sync`)"),
    ("BAN-14_WMMA", re.compile(r"\bnvcuda::wmma\b"), "Forbidden `nvcuda::wmma` API"),
    ("BAN-14_EXT_DSL", re.compile(r"#\s*include\s*[<\"](?:tl_templates|cutlass)/"), "Forbidden external CUTLASS/TileLang header"),
    ("BAN-17_CONST_LUT", re.compile(r"\b__constant__\b[^;\n]*\[\s*(?:3[2-9]|[4-9]\d|\d{3,})\s*\]"), "Large `__constant__` LUT (>=32 entries serializes divergent LDC up to 32x)"),
    ("BAN-18_FP16OUT", re.compile(r"\bfp16out\b|\bEP_HALF\b"), "Forbidden FP16 output epilogue (`fp16out`/`EP_HALF`)"),
]
_ARCH_IFDEF_RE = re.compile(r"^\s*#\s*(?:if|ifdef|elif)\b[^\n]*__CUDA_ARCH__")


def _find_jscpd_bin() -> str | None:
    found = shutil.which("jscpd")
    if found:
        return found
    for cand in (
        Path.home() / ".bun" / "bin" / "jscpd",
        Path.home() / ".local" / "bin" / "jscpd",
        Path.home() / ".npm-global" / "bin" / "jscpd",
        Path("/usr/local/bin/jscpd"),
    ):
        if cand.is_file():
            return str(cand)
    return None


def _run_jscpd_clones(
    files: list[Path],
    *,
    min_lines: int = 6,
    min_tokens: int = 50,
    timeout_secs: int = 60,
) -> dict[str, Any]:
    """Run jscpd across CUDA/C++ files and return structured clone counts + top duplicates."""
    jscpd_bin = _find_jscpd_bin()
    if not jscpd_bin:
        return {"tool_missing": True, "clones": 0, "duplicated_lines": 0, "duplicated_pct": 0.0, "duplicates": []}
    if not files:
        return {"tool_missing": False, "clones": 0, "duplicated_lines": 0, "duplicated_pct": 0.0, "duplicates": []}

    tmp_dir = Path(tempfile.mkdtemp(prefix="gd_jscpd_", dir=str(get_work_tmp_root())))
    try:
        cmd = [
            jscpd_bin,
            "--formats-exts", "cpp:cu,cuh,hpp,h,cpp",
            "--min-lines", str(max(1, min_lines)),
            "--min-tokens", str(max(1, min_tokens)),
            "--reporters", "json",
            "--output", str(tmp_dir),
            "--silent",
            "--no-tips",
            *[str(f.resolve()) for f in files],
        ]
        res = run_cmd(cmd, timeout=timeout_secs)
        rep_path = tmp_dir / "jscpd-report.json"
        if not rep_path.is_file():
            return {
                "tool_missing": False,
                "error": f"jscpd failed (rc={res.returncode}): {(res.stderr or res.stdout or '').strip()[:200]}",
                "clones": 0,
                "duplicated_lines": 0,
                "duplicated_pct": 0.0,
                "duplicates": [],
            }
        rep = json.loads(rep_path.read_text(encoding="utf-8", errors="replace"))
        tot = (rep.get("statistics") or {}).get("total") or {}
        dups: list[dict[str, Any]] = []
        for d in rep.get("duplicates") or []:
            f1 = d.get("firstFile") or {}
            f2 = d.get("secondFile") or {}
            dups.append({
                "kind": str(d.get("kind") or "exact"),
                "lines": int(d.get("lines") or 0),
                "tokens": int(d.get("tokens") or 0),
                "first_file": str(f1.get("name") or ""),
                "first_start": int(f1.get("start") or 0),
                "first_end": int(f1.get("end") or 0),
                "second_file": str(f2.get("name") or ""),
                "second_start": int(f2.get("start") or 0),
                "second_end": int(f2.get("end") or 0),
            })
        dups.sort(key=lambda x: (-x["lines"], -x["tokens"], x["first_file"], x["first_start"]))
        return {
            "tool_missing": False,
            "clones": int(tot.get("clones") or len(dups)),
            "duplicated_lines": int(tot.get("duplicatedLines") or 0),
            "duplicated_pct": float(tot.get("percentage") or 0.0),
            "duplicates": dups,
        }
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def run_hygiene(
    src_paths: list[Path],
    *,
    audit_fn: Callable[..., dict[str, Any]] | None = None,
    max_cu_loc: int = 3000,
    max_cpp_loc: int = 2000,
    max_k0_loc: int = 1200,
    check_arch_ifdef: bool = True,
    ban_regex: str | None = None,
    check_duplicates: bool = True,
    min_dup_lines: int = 6,
    min_dup_tokens: int = 50,
    max_dup_clones: int = 0,
    check_dead_helpers: bool | None = None,
) -> dict[str, Any]:
    """Audit LOC limits, non-ASCII bytes, `#if __CUDA_ARCH__`, static bans, Pure-INT FP, dead helpers, and jscpd clones."""
    files: list[Path] = []
    seen: set[Path] = set()
    for sp in src_paths:
        if not sp.exists():
            raise RuntimeError(f"`hygiene` path not found: `{sp}`")
        if sp.is_file():
            rp = sp.resolve()
            if rp not in seen:
                seen.add(rp)
                files.append(sp)
        else:
            for p in sorted(sp.rglob("*")):
                if p.is_file() and p.suffix in (".cu", ".cuh", ".hpp", ".cpp", ".h"):
                    rp = p.resolve()
                    if rp not in seen:
                        seen.add(rp)
                        files.append(p)

    violations: list[dict[str, Any]] = []
    counts = {
        "loc_violations": 0,
        "non_ascii": 0,
        "arch_ifdef_hits": 0,
        "static_bans": 0,
        "fp_mat_errors": 0,
        "ozaki_fp32_boundaries": 0,
        "duplicate_includes": 0,
        "duplicate_kernel_families": 0,
        "hardcoded_launch_magic": 0,
        "smem_bank_conflict_risks": 0,
        "sync_hazards": 0,
        "unroll_hazards": 0,
        "dead_helper_count": 0,
        "duplicate_clones": 0,
        "duplicate_lines": 0,
        "naming_recommendations": 0,
    }
    file_stats: list[dict[str, Any]] = []

    for f in files:
        raw = f.read_bytes()
        txt = raw.decode("utf-8", errors="replace")
        lines = txt.splitlines()
        loc = len(lines)
        p_str = str(f).replace("\\", "/")
        is_cu = f.suffix in (".cu", ".cuh")
        is_k0 = is_cu and ("/common/" in p_str or "/skeletons/" in p_str)
        limit = max_k0_loc if is_k0 else (max_cu_loc if is_cu else max_cpp_loc)
        non_ascii_lines: list[int] = []
        arch_lines: list[int] = []
        ban_cnt = 0

        if loc > limit:
            counts["loc_violations"] += 1
            violations.append({
                "rule": "LOC_CEILING",
                "severity": "HIGH",
                "file": str(f),
                "line": loc,
                "snippet": f"LOC={loc} exceeds ceiling {limit}",
            })

        code_lines = _mask_cpp_comments_only(txt).splitlines()
        for idx, ln in enumerate(lines, 1):
            if any(ord(ch) >= 128 for ch in ln):
                non_ascii_lines.append(idx)
            code_ln = code_lines[idx - 1] if idx - 1 < len(code_lines) else ""
            stripped = ln.strip()
            if not code_ln.strip():
                continue
            if check_arch_ifdef and is_cu and _ARCH_IFDEF_RE.search(code_ln):
                arch_lines.append(idx)
                counts["arch_ifdef_hits"] += 1
                violations.append({
                    "rule": "CUDA_ARCH_IFDEF",
                    "severity": "MEDIUM",
                    "file": str(f),
                    "line": idx,
                    "snippet": stripped[:120],
                })
            for rule_id, pat, desc in _STATIC_BANS:
                if pat.search(code_ln):
                    ban_cnt += 1
                    counts["static_bans"] += 1
                    violations.append({
                        "rule": rule_id,
                        "severity": "HIGH",
                        "file": str(f),
                        "line": idx,
                        "snippet": f"{desc} | {stripped[:100]}",
                    })

        if non_ascii_lines:
            counts["non_ascii"] += len(non_ascii_lines)
            violations.append({
                "rule": "NON_ASCII",
                "severity": "MEDIUM",
                "file": str(f),
                "line": non_ascii_lines[0],
                "snippet": f"{len(non_ascii_lines)} non-ASCII line(s): {non_ascii_lines[:6]}",
            })

        file_stats.append({
            "file": f.name,
            "path": str(f),
            "loc": loc,
            "limit": limit,
            "non_ascii_lines": len(non_ascii_lines),
            "arch_ifdef_lines": len(arch_lines),
            "ban_hits": ban_cnt,
        })

    _scan_tu_zoo_and_contracts(files, violations, counts)
    _scan_smem_bank_conflicts(files, violations, counts)
    _scan_sync_hazards(files, violations, counts)
    _scan_unroll_hazards(files, violations, counts)
    naming_recs = _scan_naming_recommendations(files)
    counts["naming_recommendations"] = len(naming_recs)

    auto_dead_eligible = any(sp.is_dir() for sp in src_paths) or any(f.suffix in (".cu", ".cpp") for f in files)
    dead_enabled = auto_dead_eligible if check_dead_helpers is None else bool(check_dead_helpers)
    dead_report: dict[str, Any] = {
        "enabled": dead_enabled,
        "mode": "auto" if check_dead_helpers is None else ("forced" if check_dead_helpers else "disabled"),
        "total_helpers_scanned": 0,
        "dead_count": 0,
        "dead_helpers": [],
    }
    if dead_enabled and files:
        dead_report.update(_scan_dead_helpers(files, violations, counts))

    if audit_fn is not None and src_paths:
        aud = audit_fn(None, src_paths, ban_regex)
        counts["ozaki_fp32_boundaries"] = len(aud.get("verified_ozaki_fp32_boundaries") or [])
        for b in aud.get("source_ban_hits", []):
            counts["static_bans"] += 1
            violations.append({
                "rule": "BAN_REGEX",
                "severity": "HIGH",
                "file": b["file"],
                "line": b["line"],
                "snippet": f"Matched `--ban-regex` `{ban_regex}` | {b['snippet'][:100]}",
            })
        for e in aud.get("fp_materialization_errors", []):
            counts["fp_mat_errors"] += 1
            violations.append({
                "rule": e["error_code"],
                "severity": "HIGH",
                "file": e["file"],
                "line": e["line"],
                "snippet": f"{e['dtype']} {e['buffer']} -> {e['math_int_fix'][:100]}",
            })

    dup_report: dict[str, Any] = {
        "enabled": check_duplicates,
        "min_lines": min_dup_lines,
        "min_tokens": min_dup_tokens,
        "max_clones": max_dup_clones,
        "clones": 0,
        "duplicated_lines": 0,
        "duplicated_pct": 0.0,
        "duplicates": [],
    }
    if check_duplicates and files:
        jr = _run_jscpd_clones(files, min_lines=min_dup_lines, min_tokens=min_dup_tokens)
        dup_report.update(jr)
        counts["duplicate_clones"] = int(jr.get("clones") or 0)
        counts["duplicate_lines"] = int(jr.get("duplicated_lines") or 0)
        if jr.get("tool_missing"):
            violations.append({
                "rule": "DUPLICATE_CHECK_TOOL_MISSING",
                "severity": "HIGH",
                "file": str(files[0]),
                "line": 1,
                "snippet": "`jscpd` binary not found on PATH; install via `npm i -g jscpd` or `bun add -g jscpd`, or pass --no-dup-check.",
            })
        elif jr.get("error"):
            violations.append({
                "rule": "DUPLICATE_CHECK_ERROR",
                "severity": "HIGH",
                "file": str(files[0]),
                "line": 1,
                "snippet": str(jr["error"]),
            })
        elif counts["duplicate_clones"] > max_dup_clones:
            for d in (jr.get("duplicates") or [])[:50]:
                violations.append({
                    "rule": "CODE_DUPLICATION",
                    "severity": "HIGH",
                    "file": d["first_file"],
                    "line": d["first_start"],
                    "snippet": (
                        f"{d['kind']} clone ({d['lines']}L/{d['tokens']}tok) with "
                        f"{d['second_file']}:{d['second_start']}-{d['second_end']} -> extract shared helper/template"
                    ),
                })

    high_viols = [v for v in violations if v["severity"] == "HIGH"]
    return {
        "kind": "hygiene",
        "passed": len(high_viols) == 0 and counts["non_ascii"] == 0,
        "files_checked": len(files),
        "file_stats": file_stats,
        "duplicates": dup_report,
        "dead_helpers_report": dead_report,
        "dead_helpers": dead_report["dead_helpers"],
        "violations": violations,
        "naming_recommendations": {
            "advisory_only": True,
            "ask_user_before_renaming": True,
            "recommended_scheme": {
                "dirs": "arch/ (arch_common.cuh, arch_ops.cuh, r<N>[a-z]?_<arch>_ops.cuh), rungs/ (r<N>[a-z]?_<arch>.cu), <op_domain>/ (attn/, gemm/, ssm/, epilogue/, gather/, core/)",
                "kernels": "k_[<rung>_]<op_domain>_<mechanism_or_stage>[_<variant>]",
                "agent_policy": "RECOMMENDATION ONLY (never blocks --strict): ask the user whether to rename existing files/kernels to match this scheme.",
            },
            "count": len(naming_recs),
            "items": naming_recs,
        },
        "summary": counts,
    }

"""Single-pass CUDA/C++ source hygiene, jscpd clone gate, & static ban checker (`gpu_diag.py hygiene`)."""
from __future__ import annotations

import json
import re
import shutil
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .common import get_work_tmp_root, run_cmd
from .cuda_ast import mask_cpp, prefetch_cuda_asts
from .hygiene_scanners import (
    _scan_compiler_pragma_opportunities,
    _scan_cross_ctx_hazards,
    _scan_dead_helpers,
    _scan_naming_recommendations,
    _scan_stub_and_deadlock_defects,
    _scan_sync_hazards,
    _scan_tu_zoo_and_contracts,
)
from .if_constexpr_ast import scan_if_constexpr_defects
from .kb_routing import surface_kb_pairs_for_signals
from .smem_align_ast import scan_smem_cvta_align_defects
from .splitk_ast import scan_splitk_defects

_STATIC_BANS: list[tuple[str, re.Pattern[str], str]] = [
    ("BAN-14_MMA_H", re.compile(r"#\s*include\s*[<\"](?:[^>\"]*/)?mma\.h[>\"]"), "Forbidden `<mma.h>` header (use direct PTX `mma.sync`)"),
    ("BAN-14_WMMA", re.compile(r"\b(?:nvcuda::)?wmma::|\busing\s+namespace\s+nvcuda(?:::wmma)?\b|\bnvcuda::wmma\b"), "Forbidden `nvcuda::wmma` API"),
    ("BAN-14_EXT_DSL", re.compile(r"#\s*include\s*[<\"](?:tl_templates|cutlass)/"), "Forbidden external CUTLASS/TileLang header"),
    ("BAN-17_CONST_LUT", re.compile(r"\b__constant__\b[^;\n]*\[\s*(?:3[2-9]|[4-9]\d|\d{3,})\s*\]"), "Large `__constant__` LUT (>=32 entries serializes divergent LDC up to 32x)"),
    ("BAN-18_FP16OUT", re.compile(r"\bfp16out\b|\bEP_HALF\b"), "Forbidden FP16 output epilogue (`fp16out`/`EP_HALF`)"),
]
_ARCH_IFDEF_RE = re.compile(r"^\s*#\s*(?:if|ifdef|elif)\b[^\n]*__CUDA_ARCH__")
_ARCH_PRAGMA_IF_RE = re.compile(r"^\s*#\s*(?:if|ifdef)\b[^\n]*__CUDA_ARCH__")
_MMA_TP_PRAGMA_LINE_RE = re.compile(r"^\s*#\s*pragma\s+nv_mma_throughput\b")
_ENDIF_LINE_RE = re.compile(r"^\s*#\s*endif\b")


def cuda_arch_ifdef_exempt_lines(code_str_lines: list[str]) -> set[int]:
    """Return 1-based `#if`/`#ifdef __CUDA_ARCH__` lines guarding only `#pragma nv_mma_throughput`."""
    exempt: set[int] = set()
    n = len(code_str_lines)
    for i, ln in enumerate(code_str_lines):
        if not _ARCH_PRAGMA_IF_RE.search(ln) or re.search(r"!\s*defined\s*\(\s*__CUDA_ARCH__\s*\)", ln):
            continue
        pragma_hits = 0
        for j in range(i + 1, n):
            s = code_str_lines[j].strip()
            if not s:
                continue
            if _ENDIF_LINE_RE.match(s):
                if pragma_hits >= 1:
                    exempt.add(i + 1)
                break
            if _MMA_TP_PRAGMA_LINE_RE.match(s):
                pragma_hits += 1
                continue
            break
    return exempt


def _find_jscpd_bin() -> str | None:
    from .file_routing import host_paths_cfg

    found = shutil.which("jscpd")
    if found:
        return found
    for raw in host_paths_cfg().get("jscpd_extra_paths") or ():
        cand = Path(str(raw)).expanduser()
        if cand.is_file():
            return str(cand)
    return None


_SIG_CLOSE_QUAL_RE = re.compile(r"^\s*(?:(?:const|noexcept|override|final)\s*)*\{")


_CTRL_KW_BEFORE_PAREN_RE = re.compile(r"\b(?:if|for|while|switch|catch)(?:\s+constexpr)?\s*$")


def _prev_open_paren_is_ctrl(code_lines: list[str], start: int) -> bool:
    """Walk backwards from `start - 1` (up to 64 lines, stopping at top-level `;`/`{`/`}`) to see if an unmatched `(` belongs to `if`/`for`/`while`/`switch`/`catch`."""
    prev_ctx = "\n".join(code_lines[max(0, start - 65) : start - 1])
    depth = 0
    for idx in range(len(prev_ctx) - 1, -1, -1):
        ch = prev_ctx[idx]
        if ch == ")":
            depth += 1
        elif ch == "(":
            if depth == 0:
                return bool(_CTRL_KW_BEFORE_PAREN_RE.search(prev_ctx[:idx]))
            depth -= 1
        elif depth == 0 and ch in (";", "{", "}"):
            return False
    return False


def _span_is_sig_tail_short_prologue(code_lines: list[str], start: int, end: int, min_lines: int) -> bool:
    """Return True if `[start..end]` (1-based) is purely a function parameter-list fragment or straddles `) {` with `< min_lines` body lines."""
    if start < 1 or end < start or start > len(code_lines):
        return False
    # Reject control-flow conditions (`if ((a == 1) &&\n b == 2) {`) whose `(` opened on a preceding line
    if _prev_open_paren_is_ctrl(code_lines, start):
        return False
    frag_lines = code_lines[start - 1 : min(end, len(code_lines))]
    frag = "\n".join(frag_lines)
    depth = 0
    brace_pos: int | None = None
    in_str: str | None = None
    has_stmt_punct = False
    i = 0
    while i < len(frag):
        ch = frag[i]
        if in_str is not None:
            if ch == "\\" and i + 1 < len(frag):
                i += 2
                continue
            if ch == in_str:
                in_str = None
            i += 1
            continue
        if ch in ('"', "'"):
            in_str = ch
            i += 1
            continue
        if ch in (";", "{", "}"):
            has_stmt_punct = True
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth < 0:
                m_open = _SIG_CLOSE_QUAL_RE.match(frag[i + 1 :])
                if m_open:
                    brace_pos = i + 1 + m_open.end()
                    break
                # Span ends cleanly at `)` of a multi-line parameter list with zero body statements
                return bool(not has_stmt_punct and not frag[i + 1:].strip())
            if depth == 0 and not has_stmt_punct:
                m_open = _SIG_CLOSE_QUAL_RE.match(frag[i + 1 :])
                if m_open and not _CTRL_KW_BEFORE_PAREN_RE.search(frag[:i]):
                    brace_pos = i + 1 + m_open.end()
                    break
        i += 1
    if brace_pos is None:
        # Pure interior slice of a multi-line function parameter list (no `;`, `{`, `}`, and inside an unmatched non-control `(`)
        if not has_stmt_punct and depth == 0:
            prev_ctx = "\n".join(code_lines[max(0, start - 65) : start - 1])
            pdepth = 0
            for idx in range(len(prev_ctx) - 1, -1, -1):
                c = prev_ctx[idx]
                if c == ")":
                    pdepth += 1
                elif c == "(":
                    if pdepth == 0:
                        return not bool(_CTRL_KW_BEFORE_PAREN_RE.search(prev_ctx[:idx]))
                    pdepth -= 1
                elif pdepth == 0 and c in (";", "{", "}"):
                    return False
        return False
    tail = frag[brace_pos:]
    body_lines = [ln.strip() for ln in tail.splitlines() if ln.strip() and ln.strip() != "}"]
    return len(body_lines) < min_lines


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
            "--formats-exts", "cpp:cu,cuh,hpp,h,cpp,c,tmpl",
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
        resolved_files = [f.resolve() for f in files]
        by_name: dict[str, list[Path]] = {}
        for rf in resolved_files:
            by_name.setdefault(rf.name, []).append(rf)
        code_cache: dict[str, list[str]] = {}

        def _resolve_jscpd_path(path_str: str) -> Path | None:
            cand = Path(path_str)
            if cand.is_file():
                return cand
            norm = path_str.replace("\\", "/").lstrip("./")
            for rf in resolved_files:
                rstr = str(rf).replace("\\", "/")
                if rstr == norm or rstr.endswith("/" + norm):
                    return rf
            hits = by_name.get(cand.name) or []
            return hits[0] if len(hits) == 1 else None

        def _get_code_lines(path_str: str) -> list[str]:
            if path_str not in code_cache:
                p = _resolve_jscpd_path(path_str)
                if p is not None and p.is_file():
                    code_cache[path_str] = mask_cpp(
                        p.read_text(encoding="utf-8", errors="replace"),
                        mask_strings=False,
                    ).splitlines()
                else:
                    code_cache[path_str] = []
            return code_cache[path_str]

        dups: list[dict[str, Any]] = []
        filtered_sig_clones = 0
        for d in rep.get("duplicates") or []:
            f1 = d.get("firstFile") or {}
            f2 = d.get("secondFile") or {}
            p1, s1, e1 = str(f1.get("name") or ""), int(f1.get("start") or 0), int(f1.get("end") or 0)
            p2, s2, e2 = str(f2.get("name") or ""), int(f2.get("start") or 0), int(f2.get("end") or 0)
            if (
                _span_is_sig_tail_short_prologue(_get_code_lines(p1), s1, e1, min_lines)
                and _span_is_sig_tail_short_prologue(_get_code_lines(p2), s2, e2, min_lines)
            ):
                filtered_sig_clones += 1
                continue
            dups.append({
                "kind": str(d.get("kind") or "exact"),
                "lines": int(d.get("lines") or 0),
                "tokens": int(d.get("tokens") or 0),
                "first_file": p1,
                "first_start": s1,
                "first_end": e1,
                "second_file": p2,
                "second_start": s2,
                "second_end": e2,
            })
        dups.sort(key=lambda x: (-x["lines"], -x["tokens"], x["first_file"], x["first_start"]))
        total_lines = int(tot.get("lines") or 0)
        dup_lines = sum(x["lines"] for x in dups) if filtered_sig_clones else int(tot.get("duplicatedLines") or 0)
        dup_pct = (
            round(100.0 * dup_lines / total_lines, 2)
            if (filtered_sig_clones and total_lines > 0)
            else (0.0 if filtered_sig_clones else float(tot.get("percentage") or 0.0))
        )
        return {
            "tool_missing": False,
            "clones": len(dups) if filtered_sig_clones else int(tot.get("clones") or len(dups)),
            "duplicated_lines": dup_lines,
            "duplicated_pct": dup_pct,
            "filtered_signature_clones": filtered_sig_clones,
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
    check_naming: bool = True,
) -> dict[str, Any]:
    """Audit LOC limits, non-ASCII bytes, `#if __CUDA_ARCH__`, static bans, Pure-INT FP, dead helpers, and jscpd clones."""
    from .file_routing import supported_extensions
    from .xe_hygiene import run_xe_hygiene

    xe_exts = set(supported_extensions(language="opencl")) | set(supported_extensions(language="sycl"))
    xe_files: list[Path] = []
    files: list[Path] = []
    seen: set[Path] = set()
    for sp in src_paths:
        if not sp.exists():
            raise RuntimeError(f"`hygiene` path not found: `{sp}`")
        if sp.is_file():
            rp = sp.resolve()
            if rp not in seen:
                seen.add(rp)
                if sp.suffix.lower() in xe_exts:
                    xe_files.append(sp)
                else:
                    files.append(sp)
        else:
            for p in sorted(sp.rglob("*")):
                if not p.is_file():
                    continue
                if p.suffix.lower() in xe_exts:
                    rp = p.resolve()
                    if rp not in seen:
                        seen.add(rp)
                        xe_files.append(p)
                elif p.suffix in (".cu", ".cuh", ".hpp", ".cpp", ".h"):
                    rp = p.resolve()
                    if rp not in seen:
                        seen.add(rp)
                        files.append(p)

    if xe_files and not files:
        return run_xe_hygiene(xe_files, strict=True, check_dupes=check_duplicates)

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
        "cross_ctx_hazards": 0,
        "splitk_hazards": 0,
        "unroll_hazards": 0,
        "dead_helper_count": 0,
        "duplicate_clones": 0,
        "duplicate_lines": 0,
        "naming_recommendations": 0,
        "compiler_name_hacks": 0,
        "mma_throughput_opportunities": 0,
    }
    file_stats: list[dict[str, Any]] = []
    file_texts: dict[Path, str] = {f: f.read_bytes().decode("utf-8", errors="replace") for f in files}
    prefetch_cuda_asts(list(file_texts.values()))

    for f in files:
        txt = file_texts[f]
        lines = txt.splitlines()
        loc = len(lines)
        p_str = str(f.resolve()).replace("\\", "/")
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

        code_lines = mask_cpp(txt, mask_strings=True).splitlines()
        code_with_str_lines = mask_cpp(txt, mask_strings=False).splitlines()
        arch_exempt = cuda_arch_ifdef_exempt_lines(code_with_str_lines) if (check_arch_ifdef and is_cu) else set()
        for idx, ln in enumerate(lines, 1):
            if any(ord(ch) >= 128 for ch in ln):
                non_ascii_lines.append(idx)
            code_ln = code_lines[idx - 1] if idx - 1 < len(code_lines) else ""
            code_str_ln = code_with_str_lines[idx - 1] if idx - 1 < len(code_with_str_lines) else ""
            stripped = ln.strip()
            if not code_str_ln.strip():
                continue
            if check_arch_ifdef and is_cu and _ARCH_IFDEF_RE.search(code_str_ln) and idx not in arch_exempt:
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
                # `#include <...>` / `#include "..."` needs string/header path intact; other bans exclude strings
                target_ln = code_str_ln if (rule_id in ("BAN-14_MMA_H", "BAN-14_EXT_DSL") and code_str_ln.lstrip().startswith("#")) else code_ln
                if pat.search(target_ln):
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
                "severity": "HIGH",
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
    _scan_sync_hazards(files, violations, counts)
    c_extra_files: list[Path] = []
    for sp in src_paths:
        if sp.is_dir():
            for cp in sorted(sp.rglob("*.c")):
                rp = cp.resolve()
                if rp not in seen:
                    seen.add(rp)
                    c_extra_files.append(cp)
    _scan_cross_ctx_hazards([*files, *c_extra_files], violations, counts)
    _scan_stub_and_deadlock_defects(files, violations, counts)
    scan_smem_cvta_align_defects(files, violations, counts)
    scan_splitk_defects(files, violations, counts)
    scan_if_constexpr_defects(files, violations, counts)
    _scan_compiler_pragma_opportunities(files, violations, counts)
    naming_recs = _scan_naming_recommendations(files) if check_naming else []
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
                is_cuda_clone = str(d["first_file"]).endswith((".cu", ".cuh")) or str(d["second_file"]).endswith((".cu", ".cuh"))
                fix_hint = (
                    "extract shared CUDA helper/template into a header-only `__device__ __forceinline__` `.cuh` "
                    "(NEVER out-of-line `.cu`, which creates `CALL.REL.NOINC` perf cliffs; for codegen kernels use `--shared-header <common.cuh>`)"
                    if is_cuda_clone
                    else "extract shared helper/template"
                )
                violations.append({
                    "rule": "CODE_DUPLICATION",
                    "severity": "HIGH",
                    "file": d["first_file"],
                    "line": d["first_start"],
                    "snippet": (
                        f"{d['kind']} clone ({d['lines']}L/{d['tokens']}tok) with "
                        f"{d['second_file']}:{d['second_start']}-{d['second_end']} -> {fix_hint}"
                    ),
                })

    high_viols = [v for v in violations if v["severity"] == "HIGH"]
    kb_guidance = surface_kb_pairs_for_signals([str(v.get("rule") or "") for v in violations], max_pairs=5)
    return {
        "kind": "hygiene",
        "passed": len(high_viols) == 0 and counts["non_ascii"] == 0,
        "files_checked": len(files),
        "file_stats": file_stats,
        "duplicates": dup_report,
        "dead_helpers_report": dead_report,
        "dead_helpers": dead_report["dead_helpers"],
        "violations": violations,
        "kb_guidance": kb_guidance,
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

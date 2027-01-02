#!/usr/bin/env python3
"""Portable Antigravity lifecycle hook enforcing gpu-profile-triage anti-inaction gates.

Handles PreToolUse, PostToolUse, PreInvocation, and Stop events via Antigravity's
strict camelCase protojson stdin/stdout contract. Zero external dependencies.

Configuration (environment variables, all optional):
  GPU_TRIAGE_MAX_BLIND_EDITS    Consecutive edits to one .cu/.cuh without SASS/profiler check (default: 2; 0 disables)
  GPU_TRIAGE_MAX_STOP_BLOCKS    Max Stop continuations per turn before allowing stop (default: 3)
  GPU_TRIAGE_PURE_INT_GUARD     Set to "1" to block unannotated half/fp16out intermediate buffers on PreToolUse (default: 0)
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import sys
from pathlib import Path
from typing import Any

SKILL_ROOT = Path(__file__).resolve().parent.parent
SKILL_MD = SKILL_ROOT / "SKILL.md"
GPU_DIAG_PY = Path(__file__).resolve().parent / "gpu_diag.py"

CUDA_EXTS = (".cu", ".cuh", ".cu.in")
MAX_BLIND_EDITS = int(os.environ.get("GPU_TRIAGE_MAX_BLIND_EDITS", "2"))
MAX_STOP_BLOCKS = int(os.environ.get("GPU_TRIAGE_MAX_STOP_BLOCKS", "3"))
PURE_INT_GUARD = os.environ.get("GPU_TRIAGE_PURE_INT_GUARD", "0") == "1"

_CMD_PREFIX_RE = (
    r"(?:^|[;&|]\s*|(?:[A-Za-z_]\w*=\S+\s+)+|"
    r"\b(?:sudo\s+(?:-n\s+)?|python3?\s+(?:-[A-Za-z]\s+)*|env\s+\S+\s+|timeout\s+\S+\s+))[\"']?"
)
_GPU_DIAG_INSPECT_SUBCMDS = frozenset({
    "audit", "ptxas-matrix", "faial", "sync-check", "hygiene",
    "ncu", "ncu-capture", "nsys", "nsys-capture",
    "sass-inspect", "sass-verify", "sass-stalls", "sass-conflicts",
    "sanitize", "diff", "ablate", "triage", "proof-packet",
})
_NATIVE_VERIFY_CMD_RE = re.compile(
    _CMD_PREFIX_RE + r"(?:\S*/)?(?:cuobjdump|nvdisasm|ncu|nsys|compute-sanitizer|faial-drf|faial-cost|nvcc|pytest|unittest|ctest)\b"
)
_NATIVE_INSPECT_CMD_RE = re.compile(
    _CMD_PREFIX_RE + r"(?:\S*/)?(?:cuobjdump|nvdisasm|ncu|nsys|compute-sanitizer|faial-drf|faial-cost)\b"
)
_PY_INLINE_CODE_RE = re.compile(r"\bpython3?\s+(?:-[A-Za-z]+\s+)*-c\b")
VERIFY_CMD_RE = re.compile(
    _CMD_PREFIX_RE + r"(?:\S*/)?(?:gpu_diag\.py|cuobjdump|nvdisasm|ncu|nsys|compute-sanitizer|faial-drf|faial-cost|nvcc|pytest|unittest|ctest)\b"
)
INSPECT_CMD_RE = re.compile(
    _CMD_PREFIX_RE + r"(?:\S*/)?(?:gpu_diag\.py|cuobjdump|nvdisasm|ncu|nsys|compute-sanitizer|faial-drf|faial-cost)\b"
)
SHARED_MEM_RE = re.compile(r"\b__shared__\b")
SYNC_BAR_RE = re.compile(
    r"\b(?:__syncthreads(?:_count|_and|_or)?|__syncwarp|bar(?:\.cta)?\.(?:sync|arrive|red)"
    r"|barrier(?:\.(?:cta|cluster))?\.(?:sync|arrive)|bar\.warp\.sync|mbarrier\.|cp\.async"
    r"|cluster\.sync|cuda::barrier|__threadfence(?:_block|_system)?|this_grid\s*\(\s*\)\.sync|grid\.sync)\b"
)
ASYNC_OR_GRID_SYNC_RE = re.compile(
    r"\b(?:mbarrier\.|cp\.async|cluster\.sync|cuda::barrier|__threadfence(?:_block|_system)?"
    r"|this_grid\s*\(\s*\)\.sync|grid\.sync)\b"
)
FAIAL_FAIL_RE = re.compile(r"\bFAIAL_[A-Z_]+|\bDRF:\s*RACE\b|\bFAIL\s*\(\d+\s+failure")
FAIAL_REAL_RACE_RE = re.compile(r"\bFAIAL_DRF_RACE\b|\bDRF:\s*RACE\b")
FAIAL_SANITIZER_EXEMPT_RE = re.compile(
    r"Unsupported loop range|Not_implemented\(|FAIAL_DRF_PARSE_ERROR|FAIAL_DRF_REJECTED"
    r"|FAIAL_DRF_TIMEOUT|FAIAL_DRF_DROPPED_KERNEL|FAIAL_COST_[A-Z]+_(?:DROPPED_KERNEL|EMPTY_KERNELS)|PARSE_ERROR",
    re.IGNORECASE,
)
FAIAL_WARN_RE = re.compile(
    r"(?:^|\n)\s*(?:\[FAIL\]\s*FAIAL_[A-Z_]+[^\n]*|\[WARN\]\s*FAIAL_COST_[A-Z_]+[^\n]*|EXIT\s+2\s+\[FAIAL_COST_WARNINGS\][^\n]*)"
)
_SHELL_BYPASS_RE = re.compile(
    r"\|\|\s*(?:true|:)(?:$|\s|[;&|])|;\s*(?:true|:|echo\b)|\|\s*(?:true|:|cat|head|tail|grep|tee)\b"
    r"|(?:^|[^0-9])(?:1|&)?\s*>\s*/dev/null\b|(?:^|[;&|]\s*)!\s+"
)
_REAL_INSPECT_REPORT_RE = re.compile(
    r"(?:^|\n)\s*(?:AUDIT:|EXIT\s+2\s+\[AUDIT_WARNINGS\]|Faial\s*\(|PTXAS\b|CUDA\s+Hygiene\b|Compute-Sanitizer\b|"
    r"NCU\s+Summary:|NCU\s*\(|NSYS\s*\(|GPU:|SASS\s+(?:Stall|Bank|Inspect|Verify)|Sync-Check\b)|"
    r"\"kind\"\s*:\s*\"(?:audit|faial|ptxas_matrix|hygiene|sanitize|ncu|nsys|sass_inspect|sass_verify|sync_check)\""
)
AUDIT_WARN_RE = re.compile(r"EXIT\s+2\s+\[AUDIT_WARNINGS\][^\n]*")
PURE_INT_BAN_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bcudaMalloc\s*\([^;\n]*sizeof\s*\(\s*(?:__)?half\b"), "cudaMalloc(..., sizeof(half)) intermediate"),
    (re.compile(r"\b__shared__\s+(?:__)?(?:half|nv_bfloat16|bfloat16)\b"), "__shared__ FP16/BF16 tile"),
)


def _emit(obj: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(obj, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def _file_sha16(path: Path) -> str:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()[:16]
    except OSError:
        return ""


def _ledger_path(art_dir: Path) -> Path:
    d = art_dir / "scratch"
    d.mkdir(parents=True, exist_ok=True)
    return d / ".gpu_triage_guard_state.json"


def _load_ledger(art_dir: Path) -> dict[str, Any]:
    p = _ledger_path(art_dir)
    base: dict[str, Any] = {
        "triage_active": False,
        "skill_read_epoch": -2,
        "skill_read_sha": "",
        "skill_read_partial": False,
        "pending_manifest": "",
        "dirty_after_edit": False,
        "dirty_files": [],
        "last_edit_path": "",
        "edited_cuda_files": [],
        "cuda_edit_streak": {},
        "unverified_faial_cuda": [],
        "scratch_stop_reminded": [],
        "faial_parse_failed": False,
        "faial_warnings": [],
        "faial_warnings_by_key": {},
        "sanitize_ok": False,
        "audit_warnings": [],
        "stop_blocks_this_turn": 0,
        "last_notified_cp": -1,
    }
    if not p.is_file():
        return base
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            base.update(data)
    except (OSError, json.JSONDecodeError):
        pass
    return base


def _save_ledger(art_dir: Path, ledger: dict[str, Any]) -> None:
    p = _ledger_path(art_dir)
    tmp = p.with_suffix(".tmp")
    try:
        tmp.write_text(json.dumps(ledger, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, p)
    except OSError:
        pass


def _latest_compaction_step(transcript_path: str) -> int:
    if not transcript_path:
        return -1
    p = Path(transcript_path)
    if not p.is_file():
        return -1
    cp = -1
    try:
        with p.open("r", encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                if '"CHECKPOINT"' not in line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if obj.get("type") == "CHECKPOINT":
                    si = obj.get("step_index")
                    if isinstance(si, int):
                        cp = max(cp, si)
    except OSError:
        pass
    return cp


def _extract_tool_call(payload: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    tc = payload.get("toolCall")
    if isinstance(tc, dict):
        name = str(tc.get("name") or "")
        args = tc.get("args")
        return name, args if isinstance(args, dict) else {}
    return "", {}


def _is_cuda_path(path_str: str) -> bool:
    return path_str.endswith(CUDA_EXTS)


def _file_has_shared_and_sync(path_str: str) -> bool:
    try:
        txt = Path(path_str).read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return False
    return bool((SHARED_MEM_RE.search(txt) and SYNC_BAR_RE.search(txt)) or ASYNC_OR_GRID_SYNC_RE.search(txt))


def _is_valid_manifest(path_str: str) -> bool:
    p = Path(path_str)
    if not p.is_file():
        return False
    try:
        doc = json.loads(p.read_text(encoding="utf-8"))
        return isinstance(doc, dict) and doc.get("kind") == "manifest"
    except (OSError, json.JSONDecodeError):
        return False


def _nearest_git_root(path: Path) -> Path | None:
    cur = path if path.is_dir() else path.parent
    for cand in (cur, *cur.parents):
        try:
            if (cand / ".git").exists():
                return cand
        except OSError:
            continue
    return None


def _is_in_scope_faial_file(
    path_str: str,
    edited_cuda_files: list[str] | set[str] | None,
    workspace_paths: list[str] | None,
) -> bool:
    """Return True unless `path_str` is an untouched existing file in a foreign git repo outside `workspacePaths`."""
    if not workspace_paths:
        return True
    s = str(path_str or "").strip()
    if not s:
        return True
    p = Path(s)
    if not p.is_absolute():
        return True
    try:
        if not p.is_file():
            return True
        rp = p.resolve()
    except OSError:
        return True
    for ed in edited_cuda_files or ():
        try:
            if Path(str(ed)).resolve() == rp:
                return True
        except OSError:
            if str(ed) == s:
                return True
    ws_git_roots: set[Path] = set()
    for ws in workspace_paths:
        try:
            rws = Path(str(ws)).resolve()
            if rp == rws or rws in rp.parents:
                return True
            gr = _nearest_git_root(rws)
            if gr is not None:
                ws_git_roots.add(gr)
        except OSError:
            continue
    file_git = _nearest_git_root(rp)
    return not (file_git is not None and file_git not in ws_git_roots)


def _active_faial_warnings(
    ledger: dict[str, Any],
    workspace_paths: list[str] | None = None,
) -> list[str]:
    """Return active in-scope Faial warnings, ignoring read-only checks on untouched external files."""
    by_key = ledger.get("faial_warnings_by_key")
    if isinstance(by_key, dict) and by_key:
        edited = ledger.get("edited_cuda_files") or []
        races: list[str] = []
        others: list[str] = []
        for rec in by_key.values():
            rf = str(rec.get("file") or "") if isinstance(rec, dict) else ""
            if rf and not _is_in_scope_faial_file(rf, edited, workspace_paths):
                continue
            ws = rec.get("warnings") if isinstance(rec, dict) else (rec if isinstance(rec, list) else [])
            for w in ws:
                s = str(w or "").strip()
                if not s:
                    continue
                if FAIAL_REAL_RACE_RE.search(s):
                    if s not in races:
                        races.append(s)
                elif s not in others:
                    others.append(s)
        return (races + others)[:10]
    raw = ledger.get("faial_warnings")
    return list(raw[:10]) if isinstance(raw, list) else []


def _sync_faial_warnings_flat(ledger: dict[str, Any]) -> None:
    """Recompute flat `faial_warnings` list from `faial_warnings_by_key`, prioritizing real DRF races first."""
    by_key = ledger.get("faial_warnings_by_key")
    if not isinstance(by_key, dict):
        by_key = {}
        ledger["faial_warnings_by_key"] = by_key
    races: list[str] = []
    others: list[str] = []
    for rec in by_key.values():
        ws = rec.get("warnings") if isinstance(rec, dict) else (rec if isinstance(rec, list) else [])
        for w in ws:
            s = str(w or "").strip()
            if not s:
                continue
            if FAIAL_REAL_RACE_RE.search(s):
                if s not in races:
                    races.append(s)
            elif s not in others:
                others.append(s)
    ledger["faial_warnings"] = (races + others)[:10]


def _extract_faial_target_from_tokens(sub_toks: list[str], inv_dir: Path | None = None) -> str:
    skip_next = False
    value_flags = {
        "--mode", "-b", "--block-dim", "-g", "--grid-dim", "--arch", "--kernel",
        "-I", "--include-dir", "-D", "--define", "-p", "--param", "--instantiate",
        "--rules", "--shims", "--timeout", "--z3-timeout-ms", "--logic", "--array",
        "--ua-overfetch-ratio", "--image", "--docker-reuse", "--out", "--json-out",
    }
    for tok in sub_toks:
        if skip_next:
            skip_next = False
            continue
        if tok in value_flags:
            skip_next = True
            continue
        if tok.startswith("-"):
            continue
        p = Path(tok).expanduser()
        if not p.is_absolute() and inv_dir is not None:
            p = inv_dir / p
        try:
            return str(p.resolve())
        except OSError:
            return str(p)
    return ""


def _has_shell_bypass(cmd: str, trailing_op: str = "", sub_toks: list[str] | None = None) -> bool:
    if _SHELL_BYPASS_RE.search(cmd):
        return True
    if trailing_op in ("||", "|", ";", "&"):
        return True
    if sub_toks:
        for idx, tok in enumerate(sub_toks):
            if tok in (">", "&>", "1>") and idx + 1 < len(sub_toks) and sub_toks[idx + 1] == "/dev/null":
                prev = sub_toks[idx - 1] if idx > 0 else ""
                if tok != ">" or prev != "2":
                    return True
    return False


def _resolve_base_dir(inv_dir: Path | None, payload: dict[str, Any]) -> Path:
    if inv_dir is not None:
        return inv_dir
    raw_cwd = str(payload.get("cwd") or "").strip()
    if raw_cwd:
        return Path(raw_cwd).expanduser()
    return Path.cwd()


def _manifest_covers_audit(mf_path_str: str) -> bool:
    """Return True if the checked manifest includes audit evidence (prevents NSYS-only coverage from clearing audit_warnings)."""
    if not mf_path_str:
        return False
    p = Path(mf_path_str)
    if not p.is_file():
        return False
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    if not isinstance(data, dict):
        return False
    if any(
        isinstance(f, dict) and str(f.get("category") or "").upper().startswith("AUDIT_")
        for f in (data.get("findings") or [])
    ):
        return True
    srcs = data.get("sources")
    if isinstance(srcs, dict):
        return bool(srcs.get("audit") or srcs.get("audit_binary") or srcs.get("audit_src_dir") or srcs.get("audit_src_paths"))
    return False


def _apply_sanitize_exemptions(ledger: dict[str, Any]) -> None:
    """Clear analyzer-limitation faial failures once 4-tool sanitize passed since last CUDA edit.

    NEVER clears real `FAIAL_DRF_RACE` or standalone solver warnings.
    """
    if not ledger.get("sanitize_ok"):
        return
    by_key = ledger.get("faial_warnings_by_key")
    if isinstance(by_key, dict) and by_key:
        changed = False
        for k in list(by_key.keys()):
            rec = by_key.get(k)
            ws = [str(w) for w in (rec.get("warnings") if isinstance(rec, dict) else [])]
            if any(FAIAL_REAL_RACE_RE.search(w) for w in ws):
                continue
            if ws and all(FAIAL_SANITIZER_EXEMPT_RE.search(w) for w in ws):
                del by_key[k]
                changed = True
        if changed:
            _sync_faial_warnings_flat(ledger)
    warns = [str(w) for w in (ledger.get("faial_warnings") or [])]
    # Per-file unverified_faial_cuda clearing: keep only files whose OWN bucket still has a real FAIAL_DRF_RACE.
    if ledger.get("unverified_faial_cuda"):
        unv = list(ledger.get("unverified_faial_cuda") or [])
        by_key_d = by_key if isinstance(by_key, dict) else {}
        remaining: list[str] = []
        for p in unv:
            p_norm = str(Path(p).resolve()) if Path(p).is_absolute() else str(p)
            rec_p = by_key_d.get(p_norm) or by_key_d.get(str(p))
            ws_p = [str(w) for w in (rec_p.get("warnings") if isinstance(rec_p, dict) else [])]
            if any(FAIAL_REAL_RACE_RE.search(w) for w in ws_p) or (not by_key_d and any(FAIAL_REAL_RACE_RE.search(w) for w in warns)):
                remaining.append(p)
        ledger["unverified_faial_cuda"] = remaining
        if not remaining and not warns:
            ledger["faial_parse_failed"] = False
    if any(FAIAL_REAL_RACE_RE.search(w) for w in warns):
        return
    if warns and not all(FAIAL_SANITIZER_EXEMPT_RE.search(w) for w in warns):
        return
    if ledger.get("faial_parse_failed") or warns:
        ledger["unverified_faial_cuda"] = []
        ledger["faial_parse_failed"] = False
        ledger["faial_warnings"] = []
        ledger["faial_warnings_by_key"] = {}


def _prune_deleted(ledger: dict[str, Any]) -> None:
    unv = ledger.get("unverified_faial_cuda")
    if isinstance(unv, list):
        ledger["unverified_faial_cuda"] = [p for p in unv if Path(p).is_file()]
    by_key = ledger.get("faial_warnings_by_key")
    if isinstance(by_key, dict) and by_key:
        pruned = False
        for k in list(by_key.keys()):
            rec = by_key.get(k)
            rf = str(rec.get("file") or "") if isinstance(rec, dict) else ""
            if rf and Path(rf).is_absolute() and not Path(rf).is_file():
                del by_key[k]
                pruned = True
        if pruned:
            _sync_faial_warnings_flat(ledger)
            if not ledger.get("faial_warnings") and not ledger.get("unverified_faial_cuda"):
                ledger["faial_parse_failed"] = False
    dirty_files = ledger.get("dirty_files")
    if isinstance(dirty_files, list) and dirty_files:
        kept_dirty = [p for p in dirty_files if Path(p).is_file()]
        ledger["dirty_files"] = kept_dirty
        if not kept_dirty:
            ledger["dirty_after_edit"] = False
            ledger["last_edit_path"] = ""
        elif not Path(str(ledger.get("last_edit_path") or "")).is_file():
            ledger["last_edit_path"] = kept_dirty[-1]
    else:
        last_edit = str(ledger.get("last_edit_path") or "")
        if last_edit and not Path(last_edit).is_file():
            ledger["dirty_after_edit"] = False
            ledger["last_edit_path"] = ""
    mf = str(ledger.get("pending_manifest") or "")
    if mf and not _is_valid_manifest(mf):
        ledger["pending_manifest"] = ""


def _parse_gpu_diag_invocations(cmd: str) -> list[tuple[str, str | None, str | None, list[str], Path | None, str]]:
    """Extract (subcmd, out_file, out_dir, sub_tokens, inv_dir, trailing_op) for `gpu_diag.py` calls."""
    results: list[tuple[str, str | None, str | None, list[str], Path | None, str]] = []
    try:
        lex = shlex.shlex(cmd, posix=True, punctuation_chars=";&|>")
        lex.whitespace_split = True
        tokens = list(lex)
    except ValueError:
        tokens = cmd.split()
    cur_dir: Path | None = None
    _ctrl_ops = ("&&", "||", ";", "|", "&")
    for i, tok in enumerate(tokens):
        if tok == "cd" and i + 1 < len(tokens) and tokens[i + 1] not in _ctrl_ops:
            try:
                cur_dir = Path(tokens[i + 1]).expanduser()
            except OSError:
                cur_dir = None
            continue
        if Path(tok).name != "gpu_diag.py":
            continue
        if i + 1 >= len(tokens):
            continue
        subcmd = tokens[i + 1]
        out_file: str | None = None
        out_dir: str | None = None
        sub_toks: list[str] = []
        trailing_op = ""
        for j in range(i + 2, len(tokens)):
            t = tokens[j]
            if t in _ctrl_ops:
                trailing_op = t
                break
            sub_toks.append(t)
            if t in ("--out", "--json-out") and j + 1 < len(tokens):
                out_file = tokens[j + 1]
            elif t.startswith(("--out=", "--json-out=")):
                out_file = t.split("=", 1)[1]
            elif t == "--out-dir" and j + 1 < len(tokens):
                out_dir = tokens[j + 1]
            elif t.startswith("--out-dir="):
                out_dir = t.split("=", 1)[1]
        if out_file and cur_dir is not None and not Path(out_file).is_absolute():
            out_file = str(cur_dir / out_file)
        if out_dir and cur_dir is not None and not Path(out_dir).is_absolute():
            out_dir = str(cur_dir / out_dir)
        results.append((subcmd, out_file, out_dir, sub_toks, cur_dir, trailing_op))
    return results


def _read_recent_cmd_output(transcript_path: str, step_idx: int) -> str:
    if not transcript_path:
        return ""
    p = Path(transcript_path)
    if not p.is_file():
        return ""
    exact: list[str] = []
    tail: list[str] = []
    try:
        lines = p.read_text(encoding="utf-8", errors="ignore").splitlines()
        for raw in lines[-12:]:
            try:
                obj = json.loads(raw)
            except json.JSONDecodeError:
                continue
            c = obj.get("content")
            if not isinstance(c, str) or not c:
                continue
            si = obj.get("step_index")
            if step_idx >= 0 and isinstance(si, int):
                if si == step_idx:
                    exact.append(c)
                elif si > step_idx:
                    tail.append(c)
            else:
                tail.append(c)
    except OSError:
        return ""
    if exact:
        return "\n".join(exact)
    return "\n".join(tail[-2:]) if step_idx < 0 else "\n".join(tail)


def _handle_pre_tool_use(payload: dict[str, Any], ledger: dict[str, Any]) -> dict[str, Any]:
    tname, args = _extract_tool_call(payload)
    if tname not in ("edit_file", "write_file"):
        return {"decision": "allow"}

    path_str = str(args.get("Path") or "")
    if not _is_cuda_path(path_str):
        return {"decision": "allow"}

    # 1. SKILL.md full-read gate (post-compaction OR after a sliced partial read)
    cp_step = _latest_compaction_step(str(payload.get("transcriptPath") or ""))
    if ledger.get("triage_active") and SKILL_MD.is_file() and (cp_step >= 0 or ledger.get("skill_read_partial")):
        cur_sha = _file_sha16(SKILL_MD)
        if int(ledger.get("skill_read_epoch", -2)) != cp_step or ledger.get("skill_read_sha") != cur_sha or ledger.get("skill_read_partial"):
            return {
                "decision": "deny",
                "reason": (
                    "GPU Profile Triage Gate (post-compaction / full SKILL.md read): "
                    f"Call `read_file` on `{SKILL_MD}` IN FULL (no StartLine/EndLine slice) before editing `{path_str}`."
                ),
            }

    # 2. 100% check-coverage gate before editing CUDA code after triage/manifest
    pending_mf = str(ledger.get("pending_manifest") or "").strip()
    if pending_mf and _is_valid_manifest(pending_mf):
        return {
            "decision": "deny",
            "reason": (
                f"GPU Profile Triage Gate (100% coverage): manifest `{pending_mf}` has not passed "
                "`gpu_diag.py check-coverage` yet. Fill every finding disposition and pass "
                f"`gpu_diag.py check-coverage` before editing `{path_str}`."
            ),
        }

    # 3. 2-Edit Blind-Loop Stop-Loss Gate
    if MAX_BLIND_EDITS > 0:
        streaks = ledger.get("cuda_edit_streak") or {}
        key = str(Path(path_str).resolve())
        cnt = int(streaks.get(key, 0))
        if cnt >= MAX_BLIND_EDITS:
            return {
                "decision": "deny",
                "reason": (
                    f"2-Edit Stop-Loss Gate: `{path_str}` was edited {cnt} times in a row without "
                    "profiler/SASS/DRF inspection. Run `gpu_diag.py` (`audit`, `ptxas-matrix`, `faial`, "
                    "`ncu-capture`, `sanitize`) or `cuobjdump`/`nvdisasm` before editing again."
                ),
            }

    # 4. Optional Pure-INT Materialization Gate
    if PURE_INT_GUARD:
        chunks: list[str] = []
        if tname == "write_file":
            chunks.append(str(args.get("Content") or ""))
        else:
            if args.get("Replacement") is not None:
                chunks.append(str(args["Replacement"]))
            for ed in args.get("Edits") or []:
                if isinstance(ed, dict) and ed.get("Replacement") is not None:
                    chunks.append(str(ed["Replacement"]))
        text = "\n".join(chunks)
        for pat, label in PURE_INT_BAN_PATTERNS:
            m = pat.search(text)
            if m:
                return {
                    "decision": "deny",
                    "reason": f"Pure-INT Materialization Gate: forbidden {label} in `{path_str}` near `{m.group(0)}`.",
                }

    return {"decision": "allow"}


def _handle_post_tool_use(payload: dict[str, Any], art_dir: Path, ledger: dict[str, Any]) -> dict[str, Any]:
    tname, args = _extract_tool_call(payload)
    err_str = str(payload.get("error") or "")
    cp_step = _latest_compaction_step(str(payload.get("transcriptPath") or ""))

    if tname == "read_file":
        if err_str:
            return {}
        p_raw = str(args.get("Path") or "")
        is_sliced = (
            (args.get("StartLine") is not None)
            or (args.get("EndLine") is not None)
            or (args.get("ByteOffset") not in (None, 0))
        )
        if p_raw:
            p_cand = Path(p_raw).expanduser()
            if not p_cand.is_absolute():
                p_cand = _resolve_base_dir(None, payload) / p_cand
            if p_cand.resolve() == SKILL_MD.resolve():
                ledger["triage_active"] = True
                cur_sha = _file_sha16(SKILL_MD)
                already_full = (
                    int(ledger.get("skill_read_epoch", -2)) == cp_step
                    and str(ledger.get("skill_read_sha") or "") == cur_sha
                    and not ledger.get("skill_read_partial")
                )
                if is_sliced:
                    if not already_full:
                        ledger["skill_read_partial"] = True
                else:
                    ledger["skill_read_epoch"] = cp_step
                    ledger["skill_read_sha"] = cur_sha
                    ledger["skill_read_partial"] = False
                _save_ledger(art_dir, ledger)
        return {}

    if tname in ("edit_file", "write_file") and not err_str:
        path_str = str(args.get("Path") or "")
        if _is_cuda_path(path_str):
            p_ed = Path(path_str).expanduser()
            if not p_ed.is_absolute():
                p_ed = _resolve_base_dir(None, payload) / p_ed
            norm = str(p_ed.resolve())
            ledger["dirty_after_edit"] = True
            ledger["last_edit_path"] = norm
            d_files = list(ledger.get("dirty_files") or [])
            if norm not in d_files:
                d_files.append(norm)
            ledger["dirty_files"] = d_files
            ed_cu = list(ledger.get("edited_cuda_files") or [])
            if norm not in ed_cu:
                ed_cu.append(norm)
            ledger["edited_cuda_files"] = ed_cu
            ledger["sanitize_ok"] = False
            streaks = dict(ledger.get("cuda_edit_streak") or {})
            streaks[norm] = int(streaks.get(norm, 0)) + 1
            ledger["cuda_edit_streak"] = streaks
            if _file_has_shared_and_sync(norm):
                unv = list(ledger.get("unverified_faial_cuda") or [])
                if norm not in unv:
                    unv.append(norm)
                ledger["unverified_faial_cuda"] = unv
            _save_ledger(art_dir, ledger)
        return {}

    if tname == "run_command":
        cmd = str(args.get("CommandLine") or "")
        step_idx = int(payload.get("stepIdx", -1)) if isinstance(payload.get("stepIdx"), int) else -1
        out_text = _read_recent_cmd_output(str(payload.get("transcriptPath") or ""), step_idx)
        failed = bool(err_str)

        invocations = _parse_gpu_diag_invocations(cmd)
        if invocations:
            ledger["triage_active"] = True

        has_real_diag_inspect = any(sc in _GPU_DIAG_INSPECT_SUBCMDS for sc, *_ in invocations)
        is_py_inline = bool(_PY_INLINE_CODE_RE.search(cmd))
        inspect_ran_real = (not failed) or bool(_REAL_INSPECT_REPORT_RE.search(out_text))
        if inspect_ran_real and (has_real_diag_inspect or (not is_py_inline and _NATIVE_INSPECT_CMD_RE.search(cmd))):
            ledger["cuda_edit_streak"] = {}
        if not failed and (has_real_diag_inspect or (not is_py_inline and _NATIVE_VERIFY_CMD_RE.search(cmd))):
            ledger["dirty_after_edit"] = False
            ledger["dirty_files"] = []

        for subcmd, out_file, out_dir, sub_toks, inv_dir, trailing_op in invocations:
            base_d = _resolve_base_dir(inv_dir, payload)
            if subcmd == "triage" and (out_dir or out_file) and not failed:
                triage_dir = Path(str(out_dir or out_file)).expanduser()
                if not triage_dir.is_absolute():
                    triage_dir = base_d / triage_dir
                mf = triage_dir / "diag_manifest.json"
                if _is_valid_manifest(str(mf)):
                    ledger["pending_manifest"] = str(mf.resolve())
            elif subcmd == "manifest" and out_file and not failed:
                mf_p = Path(out_file).expanduser()
                if not mf_p.is_absolute():
                    mf_p = base_d / mf_p
                if _is_valid_manifest(str(mf_p)):
                    ledger["pending_manifest"] = str(mf_p.resolve())
            elif subcmd == "check-coverage" and not failed:
                # Reject shell-chaining / pipe / /dev/null bypasses, explicit `"passed": false`, and mismatched manifest paths.
                cov_failed_out = bool(re.search(r'"passed"\s*:\s*false', out_text, re.IGNORECASE))
                cov_has_pass = (not out_text.strip()) or bool(re.search(r'"passed"\s*:\s*true|\bPASS\b', out_text, re.IGNORECASE))
                if not _has_shell_bypass(cmd, trailing_op, sub_toks) and not cov_failed_out and cov_has_pass:
                    pend = str(ledger.get("pending_manifest") or "")
                    mf_ok = True
                    checked_mf_resolved = ""
                    pos_args: list[str] = []
                    skip_next = False
                    for st in sub_toks:
                        if skip_next:
                            skip_next = False
                            continue
                        if st in ("--headroom", "--prev-manifest", "--out", "--json-out"):
                            skip_next = True
                            continue
                        if st.startswith("-") or st in (">", "&>", "1>", "2>"):
                            continue
                        pos_args.append(st)
                    if pos_args:
                        try:
                            mf_arg = Path(pos_args[0]).expanduser()
                            if not mf_arg.is_absolute():
                                mf_arg = base_d / mf_arg
                            checked_mf_resolved = str(mf_arg.resolve())
                        except OSError:
                            checked_mf_resolved = ""
                    if pend:
                        if checked_mf_resolved:
                            try:
                                pend_p = Path(pend).expanduser()
                                if not pend_p.is_absolute():
                                    pend_p = base_d / pend_p
                                mf_ok = (Path(checked_mf_resolved) == pend_p.resolve())
                            except OSError:
                                mf_ok = False
                        else:
                            mf_ok = False
                    if mf_ok:
                        ledger["pending_manifest"] = ""
                        if checked_mf_resolved and _manifest_covers_audit(checked_mf_resolved):
                            ledger["audit_warnings"] = []
            elif subcmd == "audit":
                if AUDIT_WARN_RE.search(out_text) or "exit status 2" in err_str.lower():
                    m_aw = AUDIT_WARN_RE.search(out_text)
                    ledger["audit_warnings"] = [m_aw.group(0).strip() if m_aw else "EXIT 2 [AUDIT_WARNINGS]"]
                elif not failed and not _has_shell_bypass(cmd, trailing_op, sub_toks) and "--allow-warnings" not in sub_toks:
                    ledger["audit_warnings"] = []
            elif subcmd == "faial":
                warns = [m.group(0).strip() for m in FAIAL_WARN_RE.finditer(out_text)]
                has_specific_cost = any(
                    re.search(r"FAIAL_COST_(?:BC_NONZERO|UA_UNCOALESCED|(?:BC|UA)_WARNING)", w)
                    for w in warns
                )
                if has_specific_cost:
                    warns = [w for w in warns if not re.match(r"EXIT\s+2\s+\[FAIAL_COST_WARNINGS\]", w)]
                if "--allow-cost-warnings" in sub_toks and not failed:
                    warns = [w for w in warns if not re.search(r"FAIAL_COST_(?:BC_NONZERO|UA_UNCOALESCED)|FAIAL_COST_WARNINGS", w)]
                faial_bad = failed or _has_shell_bypass(cmd, trailing_op, sub_toks) or bool(FAIAL_FAIL_RE.search(out_text)) or bool(warns)
                tgt_file = _extract_faial_target_from_tokens(sub_toks, base_d)
                by_key = dict(ledger.get("faial_warnings_by_key") or {})
                wkey = tgt_file or "default"
                if faial_bad:
                    ledger["faial_parse_failed"] = True
                    by_key[wkey] = {"file": tgt_file, "warnings": warns[:5] if warns else ["FAIAL_COMMAND_FAILED"]}
                    ledger["faial_warnings_by_key"] = by_key
                    _sync_faial_warnings_flat(ledger)
                    _apply_sanitize_exemptions(ledger)
                else:
                    unv = list(ledger.get("unverified_faial_cuda") or [])
                    if tgt_file:
                        tgt_p = Path(tgt_file)
                        remaining: list[str] = []
                        for p in unv:
                            try:
                                if Path(p).resolve() == tgt_p.resolve():
                                    continue
                            except OSError:
                                if p == tgt_file:
                                    continue
                            remaining.append(p)
                    else:
                        remaining = [p for p in unv if p not in sub_toks]
                    ledger["unverified_faial_cuda"] = remaining
                    if wkey in by_key:
                        del by_key[wkey]
                    elif tgt_file:
                        tgt_res = str(Path(tgt_file).resolve()) if Path(tgt_file).is_absolute() else tgt_file
                        for k in list(by_key.keys()):
                            kf = str((by_key[k] or {}).get("file") or k)
                            if kf == tgt_res:
                                del by_key[k]
                    else:
                        # Never wipe unrelated files' real FAIAL_DRF_RACE when target file wasn't parsed
                        for k in list(by_key.keys()):
                            ws_k = (by_key[k] or {}).get("warnings") or []
                            if not any(FAIAL_REAL_RACE_RE.search(str(w)) for w in ws_k):
                                del by_key[k]
                    ledger["faial_warnings_by_key"] = by_key
                    _sync_faial_warnings_flat(ledger)
                    if not remaining and not ledger.get("faial_warnings"):
                        ledger["faial_parse_failed"] = False
            elif subcmd == "sanitize" and not failed:
                # Require all-4 tools (no `--tools memcheck` subset) before granting runtime DRF exemption.
                is_partial_tools = False
                for ti, t in enumerate(sub_toks):
                    tval = ""
                    if t == "--tools" and ti + 1 < len(sub_toks):
                        tval = sub_toks[ti + 1]
                    elif t.startswith("--tools="):
                        tval = t.split("=", 1)[1]
                    if tval:
                        tset = {x.strip().lower() for x in tval.split(",") if x.strip()}
                        if not {"memcheck", "initcheck", "racecheck", "synccheck"}.issubset(tset):
                            is_partial_tools = True
                san_failed_out = bool(re.search(r'"passed"\s*:\s*false|\bFAIL\b', out_text))
                san_has_pass = (not out_text.strip()) or bool(re.search(r'"passed"\s*:\s*true|\bPASS\b', out_text))
                if not is_partial_tools and not _has_shell_bypass(cmd, trailing_op, sub_toks) and not san_failed_out and san_has_pass:
                    ledger["sanitize_ok"] = True
                    _apply_sanitize_exemptions(ledger)

        _save_ledger(art_dir, ledger)
    return {}


def _handle_pre_invocation(payload: dict[str, Any], art_dir: Path, ledger: dict[str, Any]) -> dict[str, Any]:
    cp_step = _latest_compaction_step(str(payload.get("transcriptPath") or ""))
    if ledger.get("triage_active") and cp_step >= 0 and cp_step != int(ledger.get("last_notified_cp", -1)):
        ledger["last_notified_cp"] = cp_step
        _save_ledger(art_dir, ledger)
        return {
            "injectSteps": [
                {
                    "systemMessage": {
                        "systemMessage": (
                            f"[GPU-PROFILE-TRIAGE COMPACTION RECOVERY] Re-read `{SKILL_MD}` before editing CUDA code. "
                            "Do not skip check-coverage, faial DRF, ptxas-matrix, or EXIT 2 [AUDIT_WARNINGS]."
                        )
                    }
                }
            ]
        }
    return {}


def _handle_stop(payload: dict[str, Any], art_dir: Path, ledger: dict[str, Any]) -> dict[str, Any]:
    if str(payload.get("terminationReason", "NO_TOOL_CALL")) != "NO_TOOL_CALL":
        return {}
    if payload.get("fullyIdle") is False:
        return {}

    cont_active = bool(payload.get("continuationActive", False))
    if not cont_active:
        if ledger.get("stop_blocks_this_turn", 0) != 0:
            ledger["stop_blocks_this_turn"] = 0
            _save_ledger(art_dir, ledger)
    elif int(ledger.get("stop_blocks_this_turn", 0)) >= MAX_STOP_BLOCKS:
        return {}

    _prune_deleted(ledger)
    reasons: list[str] = []
    scratch_reasons: list[str] = []
    scratch_open: list[str] = []
    reminded_scratch = {str(p) for p in (ledger.get("scratch_stop_reminded") or []) if p}

    def _is_scratch_path(p_str: str) -> bool:
        s = str(p_str or "").strip()
        return bool(s and re.search(r"/brain/[^/]+/scratch/", s))

    if ledger.get("dirty_after_edit"):
        dfiles = [str(p) for p in (ledger.get("dirty_files") or []) if p]
        last_p = str(ledger.get("last_edit_path") or "")
        chk = dfiles or ([last_p] if last_p else [])
        ns_d = [p for p in chk if not _is_scratch_path(p)]
        sc_d = [p for p in chk if _is_scratch_path(p)]
        d_msg = (
            f"Unverified CUDA edit: `{last_p}` was modified after the last passing "
            f"verification command. Run `python3 {GPU_DIAG_PY}` (`hygiene`/`audit`/`ptxas-matrix`/`sanitize`) or tests before stopping."
        )
        if ns_d or not sc_d:
            reasons.append(d_msg)
        else:
            for sp in sc_d:
                if sp not in scratch_open:
                    scratch_open.append(sp)
            if any(sp not in reminded_scratch for sp in sc_d):
                scratch_reasons.append(d_msg)

    unv_faial = ledger.get("unverified_faial_cuda") or []
    if unv_faial:
        ns_unv = [str(p) for p in unv_faial if not _is_scratch_path(str(p))]
        sc_unv = [str(p) for p in unv_faial if _is_scratch_path(str(p))]
        if ns_unv:
            reasons.append(
                f"Unverified __shared__ + __syncthreads() CUDA file(s): {', '.join(ns_unv[:3])}. "
                f"Run `python3 {GPU_DIAG_PY} faial {ns_unv[0]} --mode all -b 128` (or 4/4 `sanitize` if faial cannot parse)."
            )
        if sc_unv:
            for sp in sc_unv:
                if sp not in scratch_open:
                    scratch_open.append(sp)
            unrem_sc = [sp for sp in sc_unv if sp not in reminded_scratch]
            if unrem_sc:
                scratch_reasons.append(
                    f"Unverified __shared__ + __syncthreads() CUDA file(s): {', '.join(unrem_sc[:3])}. "
                    f"Run `python3 {GPU_DIAG_PY} faial {unrem_sc[0]} --mode all -b 128` (or 4/4 `sanitize` if faial cannot parse)."
                )

    def _fmt_faial_stop_warn(fws: list[str]) -> str:
        undef_all = list(dict.fromkeys(
            m.group(1)
            for w in fws
            for m in re.finditer(r"undefined variable:\s*([A-Za-z_][A-Za-z0-9_.]*)", str(w))
        ))
        scalar_u = [v for v in undef_all if "." not in v]
        struct_u = [v for v in undef_all if "." in v]
        has_bc = any(re.search(r"FAIAL_COST_BC_WARNING|WARNING:\s*BC:", str(w), re.IGNORECASE) for w in fws)
        has_ua = any(re.search(r"FAIAL_COST_UA_WARNING|WARNING:\s*UA:", str(w), re.IGNORECASE) for w in fws)
        cmode = "cost" if (has_bc and has_ua) else ("bc" if has_bc else "ua")
        param_hint = ""
        if scalar_u:
            p_flags = " ".join(
                f"-p {v}={'4096' if v.lower() in ('n', 'k', 'l', 'seq_len', 'ctx_len', 'kv_len') else '128'}"
                for v in scalar_u[:6]
            )
            param_hint += f" (for undefined parameter(s) {', '.join(scalar_u[:6])}, re-run `python3 {GPU_DIAG_PY} faial <file.cu> --mode {cmode} -b 128 [--kernel <name>] {p_flags}`)"
        if struct_u:
            param_hint += f" (struct field(s) {', '.join(struct_u[:6])} cannot be passed via `-p`; verify via `ncu` or flatten param)"
        return (
            "Unresolved `faial` WARNING(s) — fix root cause"
            + param_hint
            + " (or verify with 4/4 `sanitize` + `sass-conflicts`): "
            + " | ".join(fws[:3])
        )

    ws_stop = payload.get("workspacePaths") if isinstance(payload.get("workspacePaths"), list) else []
    faial_warns = _active_faial_warnings(ledger, ws_stop)
    if faial_warns:
        by_key_s = ledger.get("faial_warnings_by_key")
        if isinstance(by_key_s, dict) and by_key_s:
            edited_s = ledger.get("edited_cuda_files") or []
            ns_fw: list[str] = []
            sc_fw: list[str] = []
            for rec in by_key_s.values():
                if not isinstance(rec, dict):
                    continue
                rf = str(rec.get("file") or "")
                if rf and not _is_in_scope_faial_file(rf, edited_s, ws_stop):
                    continue
                rws = [str(w) for w in (rec.get("warnings") or []) if w]
                if not rws:
                    continue
                if rf and _is_scratch_path(rf):
                    if rf not in scratch_open:
                        scratch_open.append(rf)
                    if rf not in reminded_scratch:
                        sc_fw.extend(rws)
                else:
                    ns_fw.extend(rws)
            if ns_fw:
                reasons.append(_fmt_faial_stop_warn(list(dict.fromkeys(ns_fw))))
            if sc_fw:
                scratch_reasons.append(_fmt_faial_stop_warn(list(dict.fromkeys(sc_fw))))
        else:
            reasons.append(_fmt_faial_stop_warn(faial_warns))
    elif ledger.get("faial_parse_failed") and not ledger.get("sanitize_ok") and not (ledger.get("faial_warnings_by_key") or {}):
        reasons.append(
            "Unresolved `faial` failure — last `faial` command failed without passing; fix and re-run `faial` "
            "(or verify with all-4 `sanitize` if Faial hit a parser limitation)."
        )

    audit_warns = ledger.get("audit_warnings") or []
    if audit_warns:
        ed_all = [str(p) for p in (ledger.get("edited_cuda_files") or []) if p]
        a_msg = (
            "Unresolved `EXIT 2 [AUDIT_WARNINGS]` — inspect with `audit --full` and fix SASS, OR wire into "
            "`triage` + pass `check-coverage` with NCU/ablation proof: " + " | ".join(audit_warns[:2])
        )
        if ed_all and all(_is_scratch_path(p) for p in ed_all):
            for sp in ed_all:
                if sp not in scratch_open:
                    scratch_open.append(sp)
            if any(sp not in reminded_scratch for sp in ed_all):
                scratch_reasons.append(a_msg)
        else:
            reasons.append(a_msg)

    unrem_all = [p for p in scratch_open if p not in reminded_scratch]
    if scratch_reasons:
        reasons.extend(scratch_reasons)
        reasons.append(
            "[Scratch CUDA Reminder (1/1): ephemeral `scratch/` CUDA probe reminded once; "
            "subsequent Stop will not block for this scratch file.]"
        )
    if unrem_all:
        sr_list = list(ledger.get("scratch_stop_reminded") or [])
        for sp in unrem_all:
            if sp not in sr_list:
                sr_list.append(sp)
        ledger["scratch_stop_reminded"] = sr_list

    if not reasons:
        if unrem_all:
            _save_ledger(art_dir, ledger)
        return {}

    ledger["stop_blocks_this_turn"] = int(ledger.get("stop_blocks_this_turn", 0)) + 1
    _save_ledger(art_dir, ledger)
    return {"decision": "continue", "reason": "\n".join(reasons)}


def main() -> int:
    event = ""
    try:
        payload = json.load(sys.stdin)
        if not isinstance(payload, dict):
            _emit({})
            return 0
        event = str(payload.get("hookEventName") or "")
        art_dir = Path(str(payload.get("artifactDirectoryPath") or "/tmp/agy_gpu_triage_guard"))
        ledger = _load_ledger(art_dir)
        if event == "PreToolUse":
            _emit(_handle_pre_tool_use(payload, ledger))
        elif event == "PostToolUse":
            _emit(_handle_post_tool_use(payload, art_dir, ledger))
        elif event == "PreInvocation":
            _emit(_handle_pre_invocation(payload, art_dir, ledger))
        elif event == "Stop":
            _emit(_handle_stop(payload, art_dir, ledger))
        else:
            _emit({})
        return 0
    except Exception:
        _emit({"decision": "allow"} if event == "PreToolUse" else {})
        return 0


if __name__ == "__main__":
    raise SystemExit(main())

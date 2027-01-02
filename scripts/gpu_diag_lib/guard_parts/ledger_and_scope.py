"""Triage guard constants, ledger I/O, scope filters, and gpu_diag invocation parsers."""
from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import sys
from pathlib import Path
from typing import Any

SKILL_ROOT = Path(__file__).resolve().parents[3]
SKILL_MD = SKILL_ROOT / "SKILL.md"
GPU_DIAG_PY = Path(__file__).resolve().parents[2] / "gpu_diag.py"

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



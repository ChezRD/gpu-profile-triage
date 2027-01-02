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


def _load_opencl_exts() -> tuple[str, ...]:
    try:
        from ..file_routing import supported_extensions

        exts = supported_extensions(language="opencl")
        if exts:
            return exts
    except Exception:
        pass
    return (".cl", ".clh")


OPENCL_EXTS = _load_opencl_exts()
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
    "xe-faial", "xe-sync-check", "xe-audit", "xe-ocloc-matrix",
    "xe-sanitize", "xe-isa-inspect", "xe-isa-verify",
    "xe-trace", "xe-hotspots", "xe-gtpin",
    "xe-cpu-matrix", "xe-cpu-audit", "xe-cpu-isa-verify",
})
_FAIAL_BLOCKED_ALL_SUBCMDS = frozenset({
    "nsys-capture", "ncu-capture", "xe-trace", "xe-hotspots",
    "triage", "diff", "ablate", "proof-packet",
})
_FAIAL_BLOCKED_SOFT_SUBCMDS = frozenset({
    "nsys-capture", "xe-trace", "diff", "ablate", "proof-packet",
})
_NATIVE_VERIFY_CMD_RE = re.compile(
    _CMD_PREFIX_RE
    + r"(?:\S*/)?(?:cuobjdump|nvdisasm|ncu|nsys|compute-sanitizer|faial-drf|faial-cost|nvcc|"
    + r"ocloc|iga64|oclgrind|spirv-val|unitrace|gtpin|opencl-aot|pytest|unittest|ctest)\b"
)
_NATIVE_INSPECT_CMD_RE = re.compile(
    _CMD_PREFIX_RE
    + r"(?:\S*/)?(?:cuobjdump|nvdisasm|ncu|nsys|compute-sanitizer|faial-drf|faial-cost|"
    + r"ocloc|iga64|oclgrind|spirv-val|unitrace|gtpin|opencl-aot)\b"
)
_NATIVE_FAIAL_CMD_RE = re.compile(_CMD_PREFIX_RE + r"(?:\S*/)?faial-(?:drf|bc|cost)\b")
_GIT_COMMIT_RE = re.compile(_CMD_PREFIX_RE + r"(?:\S*/)?git\b(?:\s+-[^\s]+(?:\s+[^\s;&|]+)?)*\s+commit\b")
_PY_INLINE_CODE_RE = re.compile(r"\bpython3?\s+(?:-[A-Za-z]+\s+)*-c\b")
VERIFY_CMD_RE = re.compile(
    _CMD_PREFIX_RE
    + r"(?:\S*/)?(?:gpu_diag\.py|cuobjdump|nvdisasm|ncu|nsys|compute-sanitizer|faial-drf|faial-cost|nvcc|"
    + r"ocloc|iga64|oclgrind|spirv-val|unitrace|gtpin|opencl-aot|pytest|unittest|ctest)\b"
)
INSPECT_CMD_RE = re.compile(
    _CMD_PREFIX_RE
    + r"(?:\S*/)?(?:gpu_diag\.py|cuobjdump|nvdisasm|ncu|nsys|compute-sanitizer|faial-drf|faial-cost|"
    + r"ocloc|iga64|oclgrind|spirv-val|unitrace|gtpin|opencl-aot)\b"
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
OPENCL_LOCAL_RE = re.compile(r"\b(?:__local|local)\b")
OPENCL_SYNC_RE = re.compile(r"\b(?:barrier|work_group_barrier|sub_group_barrier|mem_fence|atomic_work_item_fence)\s*\(")
FAIAL_FAIL_RE = re.compile(
    r"\bFAIAL_[A-Z0-9_]+|\bDRF:\s*RACE\b|\bFAIL\s*\(\d+\s+failure"
    r"|Intel\s+Xe\s+Faial\b[^\n]*\|\s*FAIL\b"
    r"|ToolError|Parse error|fatal error:|ERROR:\s*No kernels found|\bDATA RACE\b",
    re.IGNORECASE,
)
FAIAL_REAL_RACE_RE = re.compile(
    r"\bFAIAL_DRF_RACE\b|\bDRF:\s*RACE\b|\bFAIAL_SYNC_DIVERGENT\b|\bFAIAL_SYNC_BARRIER_DIV\b"
)
FAIAL_SANITIZER_EXEMPT_RE = re.compile(
    r"Unsupported loop range|Not_implemented\(|FAIAL_DRF_PARSE_ERROR|FAIAL_DRF_REJECTED"
    r"|FAIAL_DRF_TIMEOUT|FAIAL_DRF_DROPPED_KERNEL|FAIAL_COST_[A-Z]+_(?:DROPPED_KERNEL|EMPTY_KERNELS)|PARSE_ERROR",
    re.IGNORECASE,
)
FAIAL_WARN_RE = re.compile(
    r"(?:^|\n)\s*(?:\[FAIL\]\s*FAIAL_[A-Z0-9_]+[^\n]*|\[(?:WARN|COST_WARN)\]\s*FAIAL_COST_[A-Z0-9_]+[^\n]*|EXIT\s+2\s+\[FAIAL_COST_WARNINGS\][^\n]*)"
)
_FAIAL_BLOCK_HDR_RE = re.compile(
    r"(?:^|\n)\s*(?:Faial\s*\(([^)]+)\):\s*(.+?)\s*\|\s*(PASS|WARN\b[^\n]*|FAIL\b[^\n]*)|"
    r"Intel\s+Xe\s+Faial\s*\(([^)]+)\):\s*(PASS|FAIL)\b[^\n]*)"
)
_UNITTEST_OUT_RE = re.compile(r"\bRan\s+\d+\s+tests?\s+in\s+\d")
_SHELL_BYPASS_RE = re.compile(
    r"\|\|\s*(?:true|:)(?:$|\s|[;&|])|;\s*(?:true|:|echo\b)|\|\s*(?:true|:|cat|head|tail|grep|tee)\b"
    r"|(?:^|[^0-9])(?:1|&)?\s*>\s*/dev/null\b|(?:^|[;&|]\s*)!\s+"
)
_FAIAL_SILENCE_RE = re.compile(
    r"(?:2|&|1)?\s*>\s*/dev/null\b|\|\|\s*(?:true|:)(?:$|\s|[;&|])|\|\s*(?:tail|head|grep|awk|sed)\b"
)
_REAL_INSPECT_REPORT_RE = re.compile(
    r"(?:^|\n)\s*(?:AUDIT:|EXIT\s+2\s+\[AUDIT_WARNINGS\]|Faial\s*\(|PTXAS\b|CUDA\s+Hygiene\b|Compute-Sanitizer\b|"
    r"NCU\s+Summary:|NCU\s*\(|NSYS\s*\(|GPU:|SASS\s+(?:Stall|Bank|Inspect|Verify)|Sync-Check\b|"
    r"Intel\s+Xe\s+(?:Faial|Audit|OCLOC\s+Matrix|Sync\s+Check|Sanitize|ISA|Trace|Hotspots|GTPin)\b|"
    r"CPU\s+SIMD/OpenCL\s+ISA\s+Audit\b|OpenCL\s+CPU\s+Matrix\b|Intel/AMD\s+CPU\s+ISA\s+Verify\b)|"
    r"\"kind\"\s*:\s*\"(?:audit|faial|ptxas_matrix|hygiene|sanitize|ncu|nsys|sass_inspect|sass_verify|sync_check|"
    r"xe_faial|xe_audit|xe_ocloc_matrix|xe_sync_check|xe_sanitize|xe_trace|xe_hotspots|xe_gtpin|xe_cpu_matrix|xe_cpu_audit)\""
)
AUDIT_WARN_RE = re.compile(r"EXIT\s+2\s+\[AUDIT_WARNINGS\][^\n]*|Intel\s+Xe\s+Audit:\s*PASS\s*\(WARNINGS\)[^\n]*|CPU\s+SIMD/OpenCL\s+ISA\s+Audit[^\n]*PASS\s*\(WARNINGS\)[^\n]*")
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
        "faial_followup_notified_sig": "",
        "last_bg_faial_step": -1,
        "sanitize_ok": False,
        "xe_sanitize_ok": False,
        "xe_sync_check_ok": False,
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


def _is_opencl_path(path_str: str) -> bool:
    return path_str.lower().endswith(OPENCL_EXTS)


def _is_gpu_kernel_path(path_str: str) -> bool:
    return _is_cuda_path(path_str) or _is_opencl_path(path_str)


def _file_has_shared_and_sync(path_str: str) -> bool:
    try:
        txt = Path(path_str).read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return False
    if _is_opencl_path(path_str):
        return bool(OPENCL_LOCAL_RE.search(txt) and OPENCL_SYNC_RE.search(txt))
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
        "--mode", "-b", "--block-dim", "-l", "--local-size", "-g", "--grid-dim", "--arch", "--kernel",
        "-I", "--include-dir", "-D", "--define", "-p", "--param", "--instantiate",
        "--rules", "--shims", "--timeout", "--z3-timeout-ms", "--logic", "--array",
        "--ua-overfetch-ratio", "--image", "--docker-reuse", "--out", "--json-out",
        "-j", "--jobs", "--cl-std",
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


def _extract_faial_warnings(out_text: str) -> list[str]:
    """Extract normalized FAIAL warning/failure lines from text or `--json` output."""
    warns = [m.group(0).strip() for m in FAIAL_WARN_RE.finditer(out_text)]
    if not warns and ("\"failures\"" in out_text or "\"cost_warnings\"" in out_text):
        for m in re.finditer(r"\{[\s\S]*\}", out_text):
            try:
                obj = json.loads(m.group(0))
            except json.JSONDecodeError:
                continue
            if not isinstance(obj, dict):
                continue
            for item in (obj.get("failures") or ()):
                s = str(item or "").strip()
                if s:
                    warns.append(f"[FAIL] {s}" if not s.startswith("[") else s)
            for item in (obj.get("cost_warnings") or ()):
                s = str(item or "").strip()
                if s:
                    warns.append(f"[COST_WARN] {s}" if not s.startswith("[") else s)
            break
    dedup = list(dict.fromkeys(w for w in warns if w))
    has_specific_cost = any(
        re.search(r"FAIAL_COST_(?:BC_NONZERO|UA_UNCOALESCED|(?:BC|UA)_WARNING)", w)
        for w in dedup
    )
    if has_specific_cost:
        dedup = [w for w in dedup if not re.match(r"EXIT\s+2\s+\[FAIAL_COST_WARNINGS\]", w)]
    return dedup


def _check_faial_silencing(cmd: str) -> str | None:
    """Deny silencing `faial` / `xe-faial` / `faial-*` stderr/exit-codes or passing `--assume-in-bounds`."""
    invs = _parse_gpu_diag_invocations(cmd)
    has_diag_faial = any(sc in ("faial", "xe-faial") for sc, *_ in invs)
    has_native_faial = (not _PY_INLINE_CODE_RE.search(cmd)) and bool(_NATIVE_FAIAL_CMD_RE.search(cmd))
    if not has_diag_faial and not has_native_faial:
        return None
    if "--help" in cmd or "-h" in cmd.split():
        return None
    if "--assume-in-bounds" in cmd:
        return (
            "Faial Static Analysis Gate: `--assume-in-bounds` is FORBIDDEN (masks real OOB/race bugs). "
            f"Run `python3 {GPU_DIAG_PY} faial` / `xe-faial` with concrete `-b` / `-p` parameters instead."
        )
    if _FAIAL_SILENCE_RE.search(cmd):
        return (
            "Faial Static Analysis Gate: do NOT silence or truncate `faial` / `xe-faial` with "
            "`2>/dev/null`, `|| true`, or `| tail`/`head`/`grep`. Every `FAIAL_*` failure or warning must be inspected."
        )
    return None


def _active_faial_records(
    ledger: dict[str, Any],
    workspace_paths: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Return active in-scope Faial failure/warning records `[{file, platform, warnings}]`."""
    by_key = ledger.get("faial_warnings_by_key")
    edited = ledger.get("edited_cuda_files") or []
    out: list[dict[str, Any]] = []
    if isinstance(by_key, dict) and by_key:
        for k, rec in by_key.items():
            rf = str(rec.get("file") or "") if isinstance(rec, dict) else ""
            if rf and not _is_in_scope_faial_file(rf, edited, workspace_paths):
                continue
            ws = rec.get("warnings") if isinstance(rec, dict) else (rec if isinstance(rec, list) else [])
            clean_ws = [str(w).strip() for w in ws if str(w or "").strip()]
            if not clean_ws:
                continue
            plat = str(rec.get("platform") or "") if isinstance(rec, dict) else ""
            if not plat:
                plat = "opencl" if _is_opencl_path(rf or str(k)) else "cuda"
            out.append({"file": rf, "platform": plat, "warnings": clean_ws})
    return out


def _has_hard_faial_failure(records: list[dict[str, Any]]) -> bool:
    """Return True if any active record has a real race, barrier divergence, or non-cost/non-exempt failure."""
    for rec in records:
        for w in rec.get("warnings") or ():
            s = str(w)
            if FAIAL_REAL_RACE_RE.search(s):
                return True
            is_cost = bool(re.search(r"FAIAL_COST_|WARNING:\s*(?:BC|UA):", s, re.IGNORECASE))
            if not is_cost and not FAIAL_SANITIZER_EXEMPT_RE.search(s):
                return True
    return False


def _faial_followup_sig(
    ledger: dict[str, Any],
    workspace_paths: list[str] | None = None,
) -> str:
    """Compute a deterministic debounce signature for active in-scope Faial failures (empty if none)."""
    recs = _active_faial_records(ledger, workspace_paths)
    if recs:
        canonical = sorted(
            (str(r.get("file") or ""), str(r.get("platform") or ""), tuple(r.get("warnings") or ()))
            for r in recs
        )
        return hashlib.sha256(json.dumps(canonical, ensure_ascii=False).encode("utf-8")).hexdigest()[:16]
    if ledger.get("faial_parse_failed") and not ledger.get("sanitize_ok") and not (ledger.get("faial_warnings_by_key") or {}):
        return "fallback_parse_failed"
    return ""


def _format_faial_followup_message(
    records: list[dict[str, Any]],
    *,
    fallback: bool = False,
    heading: str = "[GPU-PROFILE-TRIAGE FAIAL FAILURE TRIGGER]",
) -> str:
    """Build concrete verification directives after a `faial` or `xe-faial` failure."""
    if not records and fallback:
        return (
            f"{heading} Last `faial` / `xe-faial` run failed without passing. "
            f"Inspect and re-run `python3 {GPU_DIAG_PY} faial <file.cu> --mode all --full` "
            f"(or `xe-faial <file.cl> --mode all --full`), or prove runtime DRF+sync via "
            "all-4 `sanitize` (CUDA) / `xe-sync-check` + `xe-sanitize` (OpenCL/Xe) before proceeding."
        )
    all_warns: list[str] = []
    files: list[str] = []
    has_opencl = False
    has_cuda = False
    for r in records:
        rf = str(r.get("file") or "").strip()
        if rf and rf not in files:
            files.append(rf)
        if r.get("platform") == "opencl" or _is_opencl_path(rf):
            has_opencl = True
        else:
            has_cuda = True
        for w in r.get("warnings") or ():
            if w not in all_warns:
                all_warns.append(w)

    has_race = any(FAIAL_REAL_RACE_RE.search(w) for w in all_warns)
    has_exempt = any(FAIAL_SANITIZER_EXEMPT_RE.search(w) for w in all_warns)
    has_cost = any(re.search(r"FAIAL_COST_|WARNING:\s*(?:BC|UA):", w, re.IGNORECASE) for w in all_warns)
    undef_all = list(dict.fromkeys(
        m.group(1)
        for w in all_warns
        for m in re.finditer(r"undefined variable:\s*([A-Za-z_][A-Za-z0-9_.]*)", str(w))
    ))
    scalar_u = [v for v in undef_all if "." not in v]
    first_tgt = files[0] if files else ("<file.cl>" if has_opencl and not has_cuda else "<file.cu>")
    subcmd_lbl = "xe-faial" if (has_opencl and not has_cuda) else "faial"

    actions: list[str] = []
    if has_race:
        actions.append(
            f"REAL RACE / BARRIER DIVERGENCE detected — fix root cause (or isolate with `--kernel`/`-b`/`-p`/`--array`) "
            f"and re-run `python3 {GPU_DIAG_PY} {subcmd_lbl} {first_tgt} --mode all` to PASS "
            "(runtime sanitizer alone NEVER waives `FAIAL_DRF_RACE` / `FAIAL_SYNC_DIVERGENT`)."
        )
    if has_exempt or (not has_race and not has_cost):
        if has_opencl:
            actions.append(
                f"OpenCL/Xe parser or analyzer failure — inspect `python3 {GPU_DIAG_PY} xe-faial {first_tgt} --mode all --full` "
                f"(check OpenCL shims/`-D`/`-p`/`--kernel`) AND verify via `python3 {GPU_DIAG_PY} xe-sync-check {first_tgt}` "
                f"+ `python3 {GPU_DIAG_PY} xe-sanitize --backend oclgrind -- <test_cmd>`."
            )
        if has_cuda or not has_opencl:
            actions.append(
                f"CUDA parser or analyzer failure — inspect `python3 {GPU_DIAG_PY} faial {first_tgt} --mode all --full` "
                f"(check `-I`/`-D`/`-p`/`--logic=QF_BV`) OR verify via all-4 `python3 {GPU_DIAG_PY} sanitize -- <test_cmd>` "
                f"+ `python3 {GPU_DIAG_PY} sync-check {first_tgt}`."
            )
    if has_cost:
        if scalar_u:
            p_flags = " ".join(
                f"-p {v}={'4096' if v.lower() in ('n', 'k', 'l', 'seq_len', 'ctx_len', 'kv_len') else '128'}"
                for v in scalar_u[:6]
            )
            actions.append(f"Resolve undefined cost parameter(s) by re-running `python3 {GPU_DIAG_PY} {subcmd_lbl} {first_tgt} --mode cost {p_flags}`.")
        elif has_opencl:
            actions.append("Fix SLM bank conflicts / global coalescing OR verify on silicon via `xe-hotspots` / `xe-audit` / `xe-gtpin`.")
        else:
            actions.append("Fix SMEM XOR swizzle/padding or global coalescing OR verify on silicon via `ncu` / `sass-conflicts`.")

    tgt_s = f" target={', '.join(files[:3])}" if files else ""
    return (
        f"{heading}{tgt_s}\n"
        f"Failures: {' | '.join(all_warns[:4])}\n"
        "Required verification before profiling, committing, or stopping:\n- "
        + "\n- ".join(actions)
    )


def _scan_bg_faial_results(
    transcript_path: str,
    ledger: dict[str, Any],
    workspace_paths: list[str] | None = None,
) -> bool:
    """Scan new background-task SYSTEM_MESSAGE entries in transcript.jsonl for `faial`/`xe-faial` results."""
    if not transcript_path:
        return False
    p = Path(transcript_path)
    if not p.is_file():
        return False
    last_step = int(ledger.get("last_bg_faial_step", -1))
    max_step = last_step
    changed = False
    try:
        lines = p.read_text(encoding="utf-8", errors="ignore").splitlines()
    except OSError:
        return False

    by_key = dict(ledger.get("faial_warnings_by_key") or {})
    for raw in lines[-80:]:
        if "Faial" not in raw:
            continue
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if str(obj.get("type") or "") != "SYSTEM_MESSAGE":
            continue
        si = obj.get("step_index")
        if isinstance(si, int):
            if si <= last_step:
                continue
            max_step = max(max_step, si)
        content = str(obj.get("content") or "")
        if not content or _UNITTEST_OUT_RE.search(content):
            continue
        hdrs = list(_FAIAL_BLOCK_HDR_RE.finditer(content))
        if not hdrs:
            continue
        for idx, m in enumerate(hdrs):
            end = hdrs[idx + 1].start() if idx + 1 < len(hdrs) else len(content)
            block = content[m.start():end]
            is_xe = m.group(4) is not None
            if is_xe:
                status_s = str(m.group(5) or "").upper()
                tgt_file = ""
                plat = "opencl"
            else:
                tgt_raw = str(m.group(2) or "").strip()
                tgt_p = Path(tgt_raw).expanduser()
                try:
                    tgt_file = str(tgt_p.resolve()) if tgt_p.is_absolute() else tgt_raw
                except OSError:
                    tgt_file = tgt_raw
                status_s = str(m.group(3) or "").upper()
                plat = "opencl" if _is_opencl_path(tgt_file) else "cuda"
            b_warns = _extract_faial_warnings(block)
            b_bad = status_s.startswith("FAIL") or bool(b_warns) or bool(FAIAL_FAIL_RE.search(block))
            wkey = tgt_file or ("xe_bg" if is_xe else "bg_default")
            if b_bad:
                ledger["faial_parse_failed"] = True
                by_key[wkey] = {
                    "file": tgt_file,
                    "platform": plat,
                    "warnings": b_warns[:5] if b_warns else ["FAIAL_COMMAND_FAILED"],
                }
                changed = True
            elif wkey in by_key:
                del by_key[wkey]
                changed = True

    if max_step != last_step:
        ledger["last_bg_faial_step"] = max_step
        changed = True
    if changed:
        ledger["faial_warnings_by_key"] = by_key
        _sync_faial_warnings_flat(ledger)
        _apply_sanitize_exemptions(ledger)
        # Re-check active in-scope state
        if not _active_faial_records(ledger, workspace_paths) and not ledger.get("unverified_faial_cuda"):
            ledger["faial_parse_failed"] = False
    return changed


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
    """Clear analyzer-limitation faial failures once runtime+sync fallback passed since last edit.

    CUDA: requires 4-tool `sanitize_ok`.
    OpenCL/Xe: requires BOTH `xe_sync_check_ok` and `xe_sanitize_ok`.
    NEVER clears real `FAIAL_DRF_RACE` / `FAIAL_SYNC_DIVERGENT` or standalone solver warnings.
    """
    cuda_san_ok = bool(ledger.get("sanitize_ok"))
    xe_san_ok = bool(ledger.get("xe_sanitize_ok") and ledger.get("xe_sync_check_ok"))
    if not cuda_san_ok and not xe_san_ok:
        return
    by_key = ledger.get("faial_warnings_by_key")
    if isinstance(by_key, dict) and by_key:
        changed = False
        for k in list(by_key.keys()):
            rec = by_key.get(k)
            rf = str(rec.get("file") or "") if isinstance(rec, dict) else ""
            plat = str(rec.get("platform") or "") if isinstance(rec, dict) else ""
            is_ocl = (plat == "opencl") or _is_opencl_path(rf or str(k))
            if (is_ocl and not xe_san_ok) or ((not is_ocl) and not cuda_san_ok):
                continue
            ws = [str(w) for w in (rec.get("warnings") if isinstance(rec, dict) else [])]
            if any(FAIAL_REAL_RACE_RE.search(w) for w in ws):
                continue
            if ws and all(FAIAL_SANITIZER_EXEMPT_RE.search(w) for w in ws):
                del by_key[k]
                changed = True
        if changed:
            _sync_faial_warnings_flat(ledger)
    warns = [str(w) for w in (ledger.get("faial_warnings") or [])]
    # Per-file unverified_faial_cuda clearing: keep files whose platform fallback hasn't passed or that have a real race.
    if ledger.get("unverified_faial_cuda"):
        unv = list(ledger.get("unverified_faial_cuda") or [])
        by_key_d = by_key if isinstance(by_key, dict) else {}
        remaining: list[str] = []
        for p in unv:
            is_ocl_p = _is_opencl_path(str(p))
            if (is_ocl_p and not xe_san_ok) or ((not is_ocl_p) and not cuda_san_ok):
                remaining.append(p)
                continue
            p_norm = str(Path(p).resolve()) if Path(p).is_absolute() else str(p)
            rec_p = by_key_d.get(p_norm) or by_key_d.get(str(p))
            ws_p = [str(w) for w in (rec_p.get("warnings") if isinstance(rec_p, dict) else [])]
            if any(FAIAL_REAL_RACE_RE.search(w) for w in ws_p) or (not by_key_d and any(FAIAL_REAL_RACE_RE.search(w) for w in warns)):
                remaining.append(p)
        ledger["unverified_faial_cuda"] = remaining
        if not remaining and not warns:
            ledger["faial_parse_failed"] = False
            ledger["faial_followup_notified_sig"] = ""
    if any(FAIAL_REAL_RACE_RE.search(w) for w in warns):
        return
    if warns and not all(FAIAL_SANITIZER_EXEMPT_RE.search(w) for w in warns):
        return
    if not warns and not (ledger.get("unverified_faial_cuda") or []) and ledger.get("faial_parse_failed"):
        ledger["faial_parse_failed"] = False
        ledger["faial_followup_notified_sig"] = ""
    elif cuda_san_ok and not (by_key if isinstance(by_key, dict) else {}) and (ledger.get("faial_parse_failed") or warns):
        ledger["unverified_faial_cuda"] = [p for p in (ledger.get("unverified_faial_cuda") or []) if _is_opencl_path(str(p))]
        if not ledger["unverified_faial_cuda"]:
            ledger["faial_parse_failed"] = False
            ledger["faial_followup_notified_sig"] = ""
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



#!/usr/bin/env python3
"""Universal deterministic GPU profiler triage CLI (nsys + ncu + binary/src audit + 100% coverage gate + A/B diff).

Zero external dependencies (Python 3 stdlib only). Works across any NVIDIA GPU by reading
hardware attributes (smCount, memoryBandwidth) directly from the trace/profiler output.
"""
from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import io
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

# Ensure sibling `gpu_diag_lib` package is importable regardless of CWD or importlib loading
_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from gpu_diag_lib.ablate import run_ablation  # noqa: E402
from gpu_diag_lib.capture import capture_ncu_batch, capture_nsys  # noqa: E402
from gpu_diag_lib.common import (  # noqa: E402
    c_locale_env,
    find_nvidia_bin,
    find_nvidia_bin_optional,
    format_timeout_tail,
    run_cmd,
)
from gpu_diag_lib.docker_tool import (  # noqa: E402
    build_docker_image,
    docker_status,
    ensure_docker_image,
    prune_docker_resources,
    stop_docker_containers,
    warm_docker_containers,
)
from gpu_diag_lib.faial_tool import run_faial  # noqa: E402
from gpu_diag_lib.hygiene_tool import _find_jscpd_bin, run_hygiene  # noqa: E402
from gpu_diag_lib.kb_search import lint_kb, search_recipes_bm25  # noqa: E402
from gpu_diag_lib.ledger import (  # noqa: E402
    annotate_advice_with_ledger,
    ledger_add,
    ledger_check,
    ledger_list,
)
from gpu_diag_lib.proof_packet import build_proof_packet, validate_proof_packet  # noqa: E402
from gpu_diag_lib.ptxas_tool import DEFAULT_RUNGS, _demangle_symbols, run_ptxas_matrix  # noqa: E402
from gpu_diag_lib.route_sim import simulate_router_cache  # noqa: E402
from gpu_diag_lib.sanitize_tool import run_sanitize  # noqa: E402
from gpu_diag_lib.sass_verify import list_sass_methods, verify_sass_binary  # noqa: E402
from gpu_diag_lib.sync_tool import run_sync_check  # noqa: E402
from gpu_diag_lib.triage_pipeline import run_triage  # noqa: E402


# ---------------------------------------------------------------------------
# Numeric & CSV parsing helpers (locale-safe for ru_RU / de_DE / en_US)
# ---------------------------------------------------------------------------

def parse_locale_float(raw: Any) -> float | None:
    if raw is None:
        return None
    if isinstance(raw, (int, float)):
        return float(raw)
    s = str(raw).strip()
    if not s or s.lower() in ("n/a", "nan", "none", "-"):
        return None
    # Strip thousands separators (regular space, NBSP, narrow NBSP \u202f)
    s = s.replace("\u202f", "").replace("\xa0", "").replace(" ", "")
    # Handle comma vs dot decimal separators:
    # - "1,234.56" -> comma is thousands sep
    # - "50,73" -> comma is decimal sep
    # - "1,234,567" -> commas are thousands sep
    if "," in s and "." in s:
        if s.rfind(",") > s.rfind("."):
            s = s.replace(".", "").replace(",", ".")
        else:
            s = s.replace(",", "")
    elif "," in s:
        parts = s.split(",")
        if len(parts) == 2 and len(parts[1]) != 3:
            s = s.replace(",", ".")
        elif len(parts) == 2 and len(parts[1]) == 3 and len(parts[0]) <= 3:
            # Ambiguous e.g. "0,000" (ru_RU decimal) vs "1,000" (en_US thousands)
            # In Nsight Russian locale, thousands use space, decimal uses comma.
            s = s.replace(",", ".")
        else:
            s = s.replace(",", "")
    try:
        return float(s)
    except ValueError:
        return None


def parse_dim_tuple(raw: str) -> int:
    nums = [int(x) for x in re.findall(r"\d+", str(raw or ""))]
    if not nums:
        return 0
    prod = 1
    for n in nums:
        prod *= n
    return prod


def _parse_dim_xyz(raw: str) -> tuple[int, int, int]:
    nums = [int(x) for x in re.findall(r"\d+", str(raw or ""))]
    if not nums:
        return (0, 0, 0)
    gx = nums[0]
    gy = nums[1] if len(nums) >= 2 else 1
    gz = nums[2] if len(nums) >= 3 else 1
    return (gx, gy, gz)


def _bytes_to_raw(val: float, unit: str) -> float:
    u = unit.strip().lower()
    if u in ("kbyte", "kb", "kbytes"):
        return val * 1e3
    if u in ("kib", "kibyte"):
        return val * 1024.0
    if u in ("mbyte", "mb", "mbytes"):
        return val * 1e6
    if u in ("mib", "mibyte"):
        return val * (1024.0 ** 2)
    if u in ("gbyte", "gb", "gbytes"):
        return val * 1e9
    if u in ("gib", "gibyte"):
        return val * (1024.0 ** 3)
    return val


def short_kernel_name(demangled: str) -> str:
    s = demangled.strip()
    # NCU's demangler occasionally collapses `<<unnamed>::` into `<unnamed>::`,
    # unbalancing `<` vs `>` and truncating `short_name` to the last template arg (`2>`).
    if "<unnamed>::" in s and s.count("<") < s.count(">"):
        s = re.sub(r"(?<!<)<unnamed>::", "<<unnamed>::", s)
    # Find the parameter-list '(' at template angle-bracket depth 0 (avoids cutting `(EpMode)1` inside `<...>`)
    depth = 0
    param_paren = -1
    for idx, ch in enumerate(s):
        if ch == "<":
            depth += 1
        elif ch == ">":
            depth = max(0, depth - 1)
        elif ch == "(" and depth == 0:
            param_paren = idx
            break
    head = s[:param_paren].strip() if param_paren != -1 else s
    head = re.sub(r"^(?:void|int|float|__global__|static)\s+", "", head).strip()
    # Extract last space-delimited token outside <>
    depth = 0
    last_space = -1
    for idx, ch in enumerate(head):
        if ch == "<":
            depth += 1
        elif ch == ">":
            depth = max(0, depth - 1)
        elif ch == " " and depth == 0:
            last_space = idx
    return head[last_space + 1 :] if last_space != -1 else head


def sha256_canonical(obj: Any) -> str:
    blob = json.dumps(obj, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def _load_json_report(path: Path, expected_kinds: tuple[str, ...] | None = None) -> dict[str, Any]:
    """Load a gpu_diag JSON file with clear errors if a binary trace or wrong file is passed."""
    if not path.exists():
        raise RuntimeError(f"JSON report not found: `{path}`")
    if path.suffix in (".nsys-rep", ".sqlite"):
        raise RuntimeError(f"`{path}` is a raw Nsight Systems trace, not a JSON report. Run `gpu_diag.py nsys {path} --out /tmp/diag_nsys.json` first.")
    if path.suffix in (".ncu-rep", ".ncu-repz"):
        raise RuntimeError(f"`{path}` is a raw Nsight Compute report, not a JSON report. Run `gpu_diag.py ncu {path} --out /tmp/diag_ncu.json` first.")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Failed to parse JSON report `{path}`: {exc}") from exc
    if not isinstance(data, dict):
        raise RuntimeError(f"Expected JSON object in `{path}`, got {type(data).__name__}")
    if expected_kinds:
        kind = data.get("kind")
        if not kind and "findings" in data and "manifest_sha256" in data:
            kind = "manifest"
        if kind not in expected_kinds:
            raise RuntimeError(f"`{path}` has kind={kind!r}; expected one of {expected_kinds}.")
    return data


def _extract_json_array_from_cli_stdout(stdout: str) -> list[Any] | None:
    """Extract the top-level JSON array emitted by `nsys analyze --format json` (ignoring `[path]` log prefixes)."""
    dec = json.JSONDecoder()
    for m in re.finditer(r"(?m)^\[", stdout):
        try:
            obj, _ = dec.raw_decode(stdout, m.start())
            if isinstance(obj, list):
                return obj
        except json.JSONDecodeError:
            continue
    return None


# ---------------------------------------------------------------------------
# Subcommand 1: NSYS (.nsys-rep or .sqlite) exhaustive trace analyzer
# ---------------------------------------------------------------------------

def _ensure_sqlite(input_path: Path) -> tuple[Path, Path | None]:
    s = str(input_path)
    if any(ch in s for ch in "*?["):
        hits = sorted(glob.glob(s))
        if not hits:
            raise RuntimeError(f"NSYS input pattern matched 0 files: `{s}`")
        if len(hits) > 1:
            raise RuntimeError(f"NSYS input pattern matched {len(hits)} files ({hits[:3]}...); pass a single trace.")
        input_path = Path(hits[0])
    if not input_path.is_file():
        raise RuntimeError(f"NSYS trace file not found: `{input_path}`")
    if input_path.suffix == ".sqlite":
        return input_path, None
    sibling = input_path.with_suffix(".sqlite")
    if sibling.is_file() and sibling.stat().st_mtime >= input_path.stat().st_mtime:
        return sibling, None
    nsys_bin = find_nvidia_bin_optional("nsys")
    if not nsys_bin:
        raise RuntimeError("`nsys` not found on CUDA_HOME/PATH and no sibling .sqlite exists.")
    tmp_dir = Path(tempfile.mkdtemp(prefix="gpu_diag_nsys_"))
    out_sql = tmp_dir / (input_path.stem + ".sqlite")
    cmd = [nsys_bin, "export", "--type", "sqlite", "--force-overwrite=true", "-o", str(out_sql), str(input_path)]
    res = subprocess.run(cmd, capture_output=True, text=True, env=c_locale_env(), cwd=tempfile.gettempdir(), timeout=180)
    if res.returncode != 0 or not out_sql.is_file():
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise RuntimeError(f"nsys export failed: {(res.stderr or res.stdout).strip()}")
    return out_sql, tmp_dir


def _table_exists(conn: sqlite3.Connection, table: str) -> bool:
    row = conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone()
    return row is not None


def _table_cols(conn: sqlite3.Connection, table: str) -> set[str]:
    return {r[1] for r in conn.execute(f"PRAGMA table_info({table})").fetchall()}


def _merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    if not intervals:
        return []
    intervals.sort(key=lambda x: x[0])
    merged = [intervals[0]]
    for s, e in intervals[1:]:
        ps, pe = merged[-1]
        if s <= pe:
            if e > pe:
                merged[-1] = (ps, e)
        else:
            merged.append((s, e))
    return merged


def analyze_nsys(
    input_path: Path,
    min_pct: float = 0.5,
    cum_pct: float = 99.0,
    gap_us: float = 10.0,
    window_start_ms: float | None = None,
    window_end_ms: float | None = None,
    after_kernel: str | None = None,
    auto_decode: bool = False,
    rounds: int | None = None,
    ban_regex: str | None = None,
    run_nsys_rules: bool = False,
) -> dict[str, Any]:
    sql_path, tmp_dir = _ensure_sqlite(input_path)
    try:
        conn = sqlite3.connect(f"file:{sql_path}?mode=ro", uri=True)
        conn.row_factory = sqlite3.Row

        # 1. Hardware metadata (zero hardcoded SKU constants)
        gpu_info: dict[str, Any] = {
            "name": "unknown",
            "sm_count": 0,
            "max_warps_per_sm": 0,
            "vram_gb": 0.0,
            "bw_gb_s": 0.0,
        }
        if _table_exists(conn, "TARGET_INFO_GPU"):
            row = conn.execute("SELECT * FROM TARGET_INFO_GPU LIMIT 1").fetchone()
            if row:
                d = dict(row)
                gpu_info["name"] = d.get("name", "unknown")
                gpu_info["sm_count"] = int(d.get("smCount") or 0)
                gpu_info["max_warps_per_sm"] = int(d.get("maxWarpsPerSm") or 0)
                gpu_info["vram_gb"] = round(float(d.get("totalMemory") or 0) / 1e9, 2)
                bw = float(d.get("memoryBandwidth") or 0)
                gpu_info["bw_gb_s"] = round(bw / 1e9, 2) if bw > 0 else 0.0

        str_map: dict[int, str] = {}
        if _table_exists(conn, "StringIds"):
            for sid, val in conn.execute("SELECT id, value FROM StringIds"):
                str_map[sid] = val

        # 2. Load all GPU kernels
        if not _table_exists(conn, "CUPTI_ACTIVITY_KIND_KERNEL"):
            raise RuntimeError(f"No CUPTI_ACTIVITY_KIND_KERNEL table in {sql_path}")

        kcols = _table_cols(conn, "CUPTI_ACTIVITY_KIND_KERNEL")
        has_graph = "graphId" in kcols or "graphNodeId" in kcols
        graph_expr = (
            "COALESCE(graphId, 0) AS graphId, COALESCE(graphNodeId, 0) AS graphNodeId"
            if ("graphId" in kcols and "graphNodeId" in kcols)
            else "0 AS graphId, 0 AS graphNodeId"
        )
        local_expr = "COALESCE(localMemoryPerThread, 0) AS localMem" if "localMemoryPerThread" in kcols else "0 AS localMem"

        raw_kernels = conn.execute(
            f"""
            SELECT start, end, shortName, demangledName, correlationId,
                   gridX, gridY, gridZ, blockX, blockY, blockZ,
                   registersPerThread, staticSharedMemory, dynamicSharedMemory,
                   {local_expr}, {graph_expr}
            FROM CUPTI_ACTIVITY_KIND_KERNEL
            ORDER BY start ASC
            """
        ).fetchall()

        if not raw_kernels:
            raise RuntimeError(f"0 kernel launches recorded in {sql_path}")

        t0_global = raw_kernels[0]["start"]
        t1_global = max(r["end"] for r in raw_kernels)

        # Optional window selection (explicit --after-kernel or --auto-decode init/repack exclusion)
        win_start = t0_global
        win_end = t1_global
        sliced_after_kernel: str | None = None
        detected_init_kernel: str | None = None
        init_re = re.compile(r"(?:^|_)(?:repack|unpack_weights|init_weights|load_weights|quantize_weights)", re.I)
        for r in raw_kernels:
            nm = str_map.get(r["demangledName"], "") or str_map.get(r["shortName"], "")
            if init_re.search(short_kernel_name(nm)):
                detected_init_kernel = short_kernel_name(nm)

        effective_after = after_kernel
        if not effective_after and auto_decode and detected_init_kernel:
            effective_after = re.escape(detected_init_kernel)

        if effective_after:
            pat = re.compile(effective_after)
            matched_end = None
            matched_name = None
            for r in raw_kernels:
                nm = str_map.get(r["demangledName"], "") or str_map.get(r["shortName"], "")
                if pat.search(nm):
                    matched_end = r["end"]
                    matched_name = short_kernel_name(nm)
            if matched_end is not None:
                win_start = matched_end
                sliced_after_kernel = matched_name
        if window_start_ms is not None:
            win_start = max(win_start, t0_global + int(window_start_ms * 1e6))
        if window_end_ms is not None:
            win_end = min(win_end, t0_global + int(window_end_ms * 1e6))

        kernels = [r for r in raw_kernels if r["end"] > win_start and r["start"] < win_end]
        if not kernels:
            raise RuntimeError("Selected time window contains 0 kernel launches.")

        # Re-anchor window strictly to first/last GPU op inside window
        win_start = kernels[0]["start"]
        win_end = max(r["end"] for r in kernels)

        # 3. Load Memcpy & Memset in window
        memcpy_ops: list[dict[str, Any]] = []
        memcpy_kind_labels: dict[int, str] = {
            1: "H2D", 2: "D2H", 8: "D2D", 9: "H2H", 10: "P2P", 11: "UVM_H2D", 12: "UVM_D2H", 13: "UVM_D2D"
        }
        mem_kind_labels: dict[int, str] = {0: "Unknown", 1: "Pageable", 2: "Pinned", 3: "Device", 4: "Array", 5: "Managed"}
        if _table_exists(conn, "ENUM_CUDA_MEM_KIND"):
            for eid, name, label in conn.execute("SELECT id, name, label FROM ENUM_CUDA_MEM_KIND"):
                mem_kind_labels[eid] = label or name

        if _table_exists(conn, "CUPTI_ACTIVITY_KIND_MEMCPY"):
            mcols = _table_cols(conn, "CUPTI_ACTIVITY_KIND_MEMCPY")
            src_col = "srcKind" if "srcKind" in mcols else "0 AS srcKind"
            dst_col = "dstKind" if "dstKind" in mcols else "0 AS dstKind"
            for r in conn.execute(
                f"SELECT start, end, copyKind, bytes, correlationId, {src_col}, {dst_col} "
                "FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE end > ? AND start < ? ORDER BY start ASC",
                (win_start, win_end),
            ):
                memcpy_ops.append({
                    "start": r["start"],
                    "end": r["end"],
                    "kind": memcpy_kind_labels.get(r["copyKind"], f"KIND_{r['copyKind']}"),
                    "bytes": int(r["bytes"] or 0),
                    "src_kind": mem_kind_labels.get(r["srcKind"], str(r["srcKind"])),
                    "dst_kind": mem_kind_labels.get(r["dstKind"], str(r["dstKind"])),
                    "corr_id": r["correlationId"],
                })

        memset_intervals: list[tuple[int, int]] = []
        if _table_exists(conn, "CUPTI_ACTIVITY_KIND_MEMSET"):
            for r in conn.execute(
                "SELECT start, end FROM CUPTI_ACTIVITY_KIND_MEMSET WHERE end > ? AND start < ?",
                (win_start, win_end),
            ):
                memset_intervals.append((r["start"], r["end"]))

        # 4. Load Runtime API calls in window (for gap correlation & sync/alloc/graph audit)
        runtime_calls: list[tuple[int, int, str, int]] = []
        sync_summary: dict[str, dict[str, Any]] = defaultdict(lambda: {"calls": 0, "total_ms": 0.0})
        graph_launch_api_calls = 0
        alloc_free_api_calls = 0
        alloc_free_apis: dict[str, dict[str, Any]] = {}
        if _table_exists(conn, "CUPTI_ACTIVITY_KIND_RUNTIME"):
            for r in conn.execute(
                "SELECT start, end, nameId, correlationId FROM CUPTI_ACTIVITY_KIND_RUNTIME "
                "WHERE end > ? AND start < ? ORDER BY start ASC",
                (win_start - 5_000_000, win_end + 5_000_000),
            ):
                api = str_map.get(r["nameId"], f"api_{r['nameId']}")
                runtime_calls.append((r["start"], r["end"], api, r["correlationId"]))
                in_strict_win = (r["end"] > win_start and r["start"] < win_end)
                if in_strict_win and "GraphLaunch" in api:
                    graph_launch_api_calls += 1
                if in_strict_win and any(tok in api for tok in ("cudaMalloc", "cudaFree", "cudaHostAlloc")):
                    alloc_free_api_calls += 1
                    ae = alloc_free_apis.setdefault(api, {"calls": 0, "total_ms": 0.0})
                    ae["calls"] += 1
                    ae["total_ms"] = round(ae["total_ms"] + (r["end"] - r["start"]) / 1e6, 3)
                if any(tok in api for tok in ("Synchronize", "Memcpy", "GraphLaunch", "WaitEvent", "cudaMalloc", "cudaFree", "cudaHostAlloc")):
                    sync_summary[api]["calls"] += 1
                    sync_summary[api]["total_ms"] += (r["end"] - r["start"]) / 1e6

        # 5. Aggregate kernels (100% coverage, sorted by total_ms desc)
        ban_re = re.compile(ban_regex) if ban_regex else None
        # Only flag MUTABLE (non-const) half*/float* output pointers or explicit fp16out/EP_HALF tokens
        fp_half_out_re = re.compile(r"(?<!const\s)(?:\b__half\s*\*|\bhalf\s*\*)|fp16out|EP_HALF")
        fp_float_out_re = re.compile(r"(?<!const\s)\bfloat\s*\*(?!\s*(?:const\b))")
        int_target_k_re = re.compile(r"gemm|gemv|ffn|mlp|qkv|proj|attn|sdpa|norm|rms|fwht|had|gdn|conv|ssm|head|logit|verify|draft|silu|swiglu", re.I)
        sm_count = gpu_info["sm_count"]

        k_agg: dict[str, dict[str, Any]] = {}
        gpu_events: list[tuple[int, int, str]] = []
        for r in kernels:
            dem = str_map.get(r["demangledName"], "") or str_map.get(r["shortName"], "unknown")
            sname = short_kernel_name(dem)
            dur_ns = max(0, r["end"] - r["start"])
            grid = int(r["gridX"] * r["gridY"] * r["gridZ"])
            block = int(r["blockX"] * r["blockY"] * r["blockZ"])
            is_graph = (r["graphId"] != 0) or (r["graphNodeId"] != 0)
            gpu_events.append((r["start"], r["end"], sname))

            ent = k_agg.get(dem)
            if ent is None:
                ent = {
                    "short_name": sname,
                    "demangled_name": dem,
                    "calls": 0,
                    "total_ns": 0,
                    "min_ns": dur_ns,
                    "max_ns": dur_ns,
                    "grid_min": grid,
                    "grid_max": grid,
                    "block_threads": block,
                    "regs": int(r["registersPerThread"] or 0),
                    "static_smem": int(r["staticSharedMemory"] or 0),
                    "dyn_smem_max": int(r["dynamicSharedMemory"] or 0),
                    "local_mem_max": int(r["localMem"] or 0),
                    "graph_calls": 0,
                    "host_calls": 0,
                }
                k_agg[dem] = ent
            ent["calls"] += 1
            ent["total_ns"] += dur_ns
            if dur_ns < ent["min_ns"]:
                ent["min_ns"] = dur_ns
            if dur_ns > ent["max_ns"]:
                ent["max_ns"] = dur_ns
            if grid < ent["grid_min"]:
                ent["grid_min"] = grid
            if grid > ent["grid_max"]:
                ent["grid_max"] = grid
            if r["dynamicSharedMemory"] > ent["dyn_smem_max"]:
                ent["dyn_smem_max"] = int(r["dynamicSharedMemory"])
            if r["localMem"] > ent["local_mem_max"]:
                ent["local_mem_max"] = int(r["localMem"])
            if is_graph:
                ent["graph_calls"] += 1
            else:
                ent["host_calls"] += 1

        # 6. Merge all GPU active intervals to compute exact GPU busy & idle gaps
        all_intervals = [(r["start"], r["end"]) for r in kernels]
        all_intervals.extend((m["start"], m["end"]) for m in memcpy_ops)
        all_intervals.extend(memset_intervals)
        merged = _merge_intervals(all_intervals)
        window_ns = max(1, win_end - win_start)
        busy_ns = sum(e - s for s, e in merged)
        idle_ns = max(0, window_ns - busy_ns)

        # Build event lookup for gap endpoints
        gpu_events.sort(key=lambda x: x[0])
        ev_starts = [e[0] for e in gpu_events]

        import bisect
        rt_starts = [c[0] for c in runtime_calls]

        gap_thresh_ns = int(gap_us * 1e3)
        gap_chains: dict[tuple[str, str], dict[str, Any]] = {}
        total_flagged_gap_ns = 0
        flagged_gap_count = 0

        for idx in range(len(merged) - 1):
            gs = merged[idx][1]
            ge = merged[idx + 1][0]
            gdur = ge - gs
            if gdur < gap_thresh_ns:
                continue
            flagged_gap_count += 1
            total_flagged_gap_ns += gdur

            # Next kernel starting at/near ge
            pos_next = bisect.bisect_left(ev_starts, ge - 1000)
            next_k = gpu_events[pos_next][2] if pos_next < len(gpu_events) else "end_of_trace"
            prev_k = gpu_events[pos_next - 1][2] if pos_next > 0 else "start_of_trace"

            # Find overlapping runtime APIs inside [gs - 20us, ge + 5us]
            rt_i = bisect.bisect_left(rt_starts, gs - 20_000)
            apis_seen: list[str] = []
            while rt_i < len(runtime_calls) and runtime_calls[rt_i][0] <= ge + 5_000:
                rs, re_t, api_nm, _ = runtime_calls[rt_i]
                if re_t >= gs - 5_000:
                    if api_nm not in apis_seen:
                        apis_seen.append(api_nm)
                rt_i += 1
            cause = "+".join(apis_seen[:2]) if apis_seen else "CPU_OR_LAUNCH_GAP"
            key = (cause, next_k)
            ent = gap_chains.get(key)
            if ent is None:
                ent = {
                    "cause_api": cause,
                    "next_kernel": next_k,
                    "sample_prev_kernel": prev_k,
                    "count": 0,
                    "total_ms": 0.0,
                    "max_us": 0.0,
                }
                gap_chains[key] = ent
            ent["count"] += 1
            ent["total_ms"] += gdur / 1e6
            ent["max_us"] = max(ent["max_us"], gdur / 1e3)

        # Format sorted kernel list with flags
        total_kern_ns = max(1, sum(e["total_ns"] for e in k_agg.values()))
        sorted_k = sorted(k_agg.values(), key=lambda x: -x["total_ns"])
        kernels_out: list[dict[str, Any]] = []
        cum = 0.0
        for e in sorted_k:
            pct = 100.0 * e["total_ns"] / total_kern_ns
            flags: list[str] = []
            if sm_count > 0 and e["grid_max"] > 0 and e["grid_max"] < sm_count:
                flags.append(f"SM_STARVED(grid={e['grid_max']}<{sm_count})")
            elif sm_count > 0 and sm_count < e["grid_max"] < int(1.8 * sm_count):
                flags.append(f"PARTIAL_WAVE(grid={e['grid_max']}/{sm_count})")
            if e["local_mem_max"] > 0:
                flags.append(f"LOCAL_MEM_SPILL({e['local_mem_max']}B)")
            if fp_half_out_re.search(e["demangled_name"]):
                flags.append("MUTABLE_HALF_OUT_PTR")
            elif int_target_k_re.search(e["short_name"]) and fp_float_out_re.search(e["demangled_name"]):
                flags.append("MUTABLE_FLOAT_OUT_PTR")
            if ban_re and ban_re.search(e["demangled_name"]):
                flags.append("BANNED_PATTERN")
            avg_us_val = (e["total_ns"] / max(1, e["calls"])) / 1e3
            if has_graph and e["host_calls"] > 0 and e["graph_calls"] == 0 and e["calls"] >= 5:
                flags.append("UNGRAPHED_HOST_LAUNCH")
            if e["grid_max"] >= 2048 and e["calls"] >= 20 and avg_us_val < 25.0:
                flags.append(f"LARGE_GRID_LAUNCH_BOUNDARY(grid={e['grid_max']},avg={avg_us_val:.1f}us)")

            if pct >= min_pct or cum < cum_pct or flags:
                tot_ms = round(e["total_ns"] / 1e6, 3)
                k_row: dict[str, Any] = {
                    "name": e["short_name"],
                    "short_name": e["short_name"],
                    "demangled_name": e["demangled_name"],
                    "calls": e["calls"],
                    "total_ms": tot_ms,
                    "pct_kernel_time": round(pct, 2),
                    "avg_us": round((e["total_ns"] / max(1, e["calls"])) / 1e3, 2),
                    "min_us": round(e["min_ns"] / 1e3, 2),
                    "max_us": round(e["max_ns"] / 1e3, 2),
                    "grid_min": e["grid_min"],
                    "grid_max": e["grid_max"],
                    "block_threads": e["block_threads"],
                    "regs": e["regs"],
                    "static_smem": e["static_smem"],
                    "dyn_smem_max": e["dyn_smem_max"],
                    "local_mem_max": e["local_mem_max"],
                    "graph_calls": e["graph_calls"],
                    "host_calls": e["host_calls"],
                    "flags": flags,
                }
                if rounds and rounds > 0:
                    k_row["ms_per_round"] = round((e["total_ns"] / 1e6) / rounds, 3)
                    k_row["calls_per_round"] = round(e["calls"] / rounds, 2)
                kernels_out.append(k_row)
            cum += pct

        # Summarize Memcpy by kind + pageable
        mc_agg: dict[str, dict[str, Any]] = {}
        for m in memcpy_ops:
            k = f"{m['kind']}:{m['src_kind']}->{m['dst_kind']}"
            ent = mc_agg.setdefault(k, {"kind": m["kind"], "src": m["src_kind"], "dst": m["dst_kind"], "calls": 0, "total_bytes": 0, "total_ms": 0.0})
            ent["calls"] += 1
            ent["total_bytes"] += m["bytes"]
            ent["total_ms"] += (m["end"] - m["start"]) / 1e6

        sorted_gaps = sorted(gap_chains.values(), key=lambda x: -x["total_ms"])
        for g in sorted_gaps:
            g["total_ms"] = round(g["total_ms"], 3)
            g["avg_us"] = round((g["total_ms"] * 1000.0) / max(1, g["count"]), 1)
            g["max_us"] = round(g["max_us"], 1)
            g["post_drain_exposed"] = any(tok in g["cause_api"] for tok in ("Synchronize", "Memcpy"))

        nsys_rules_out: dict[str, Any] = {}
        nsys_bin_r = find_nvidia_bin_optional("nsys")
        if run_nsys_rules and nsys_bin_r:
            for rule in ("gpu_gaps", "cuda_api_sync", "cuda_memcpy_sync", "cuda_memcpy_async"):
                r = subprocess.run(
                    [nsys_bin_r, "analyze", "-q", "-r", rule, "--format", "json", str(sql_path)],
                    capture_output=True, text=True, env=c_locale_env(), cwd=tempfile.gettempdir(), timeout=60,
                )
                if r.returncode == 0:
                    arr = _extract_json_array_from_cli_stdout(r.stdout)
                    if arr is not None:
                        nsys_rules_out[rule] = {"count": len(arr), "sample": arr[:5]}

        total_graph_kernel_calls = sum(e["graph_calls"] for e in k_agg.values())
        trace_warnings: list[str] = []
        if graph_launch_api_calls > 0 and total_graph_kernel_calls == 0:
            trace_warnings.append(
                f"GRAPH_KERNELS_HIDDEN_IN_NSYS: {graph_launch_api_calls} cudaGraphLaunch API calls detected but 0 graph kernel nodes recorded. "
                "Re-profile with `--cuda-graph-trace=node` (or graph disabled) so inner kernels are visible."
            )
        if alloc_free_api_calls > 0:
            init_hint = (
                f" Hint: detected init/repack kernel `{detected_init_kernel}` — re-run with `--auto-decode` or `--after-kernel {detected_init_kernel}` to isolate steady-state decode."
                if (detected_init_kernel and not sliced_after_kernel)
                else ""
            )
            trace_warnings.append(
                f"ALLOC_IN_HOT_WINDOW: {alloc_free_api_calls} cudaMalloc/cudaFree calls inside profiled window (causes implicit sync & fragmentation).{init_hint}"
            )
        pageable_cnt = sum(1 for m in memcpy_ops if m["src_kind"] == "Pageable" or m["dst_kind"] == "Pageable")
        if pageable_cnt > 0:
            trace_warnings.append(
                f"STAGING_PAGEABLE_MEMCPY: {pageable_cnt} memcpy ops use Pageable host memory (forces CPU staging copy instead of pinned DMA)."
            )
        fp_mat_kernels = [k["short_name"] for k in kernels_out if any(f in ("MUTABLE_HALF_OUT_PTR", "MUTABLE_FLOAT_OUT_PTR") for f in k["flags"])]
        if fp_mat_kernels:
            trace_warnings.append(
                f"FP_MATERIALIZATION_IN_TRACE: {len(fp_mat_kernels)} hot kernel(s) write mutable FP16/FP32 global outputs ({', '.join(fp_mat_kernels[:6])}). "
                "Eliminate FP materialization: fuse int32 TC accumulator -> SMEM int8/int4+scale (prmt.b32/tanh.approx), use INT32 block-exponent residual ((127+s)<<23u), or in-register argmax (int32 token_id)."
            )
        tiny_entries = [
            e for e in k_agg.values()
            if e["grid_max"] <= 128 and ((e["total_ns"] / max(1, e["calls"])) / 1e3) < 15.0
        ]
        tiny_launches = sum(e["calls"] for e in tiny_entries)
        tiny_ms = sum(e["total_ns"] for e in tiny_entries) / 1e6
        tiny_pct = 100.0 * tiny_ms / max(1e-6, window_ns / 1e6)
        tiny_grid_glue_storm: dict[str, Any] | None = None
        if tiny_launches >= 200 and tiny_pct >= 2.0:
            tiny_entries.sort(key=lambda x: -x["total_ns"])
            top_tiny = [
                {
                    "short_name": e["short_name"],
                    "calls": e["calls"],
                    "avg_us": round((e["total_ns"] / max(1, e["calls"])) / 1e3, 2),
                    "grid_max": e["grid_max"],
                    "total_ms": round(e["total_ns"] / 1e6, 3),
                }
                for e in tiny_entries[:12]
            ]
            tiny_grid_glue_storm = {
                "launch_count": tiny_launches,
                "total_ms": round(tiny_ms, 3),
                "pct_window": round(tiny_pct, 2),
                "top_kernels": top_tiny,
            }
            top3_s = ", ".join(f"{t['short_name']}({t['calls']}x,{t['total_ms']}ms)" for t in top_tiny[:3])
            trace_warnings.append(
                f"TINY_GRID_GLUE_STORM: {tiny_launches} tiny-grid launches (<=128 CTAs, <15us each, total {tiny_ms:.2f} ms; top: {top3_s}). "
                "Fuse row-local glue onto the producer's grid or capture inside a CUDA Graph."
            )

        autonomy_violations: list[str] = []
        if s_h2d := sum(1 for m in memcpy_ops if m["kind"] == "H2D"):
            autonomy_violations.append(f"H2D_IN_WINDOW({s_h2d})")
        if (s_d2h := sum(1 for m in memcpy_ops if m["kind"] == "D2H")) > 1:
            autonomy_violations.append(f"MULTI_D2H_IN_WINDOW({s_d2h})")
        if alloc_free_api_calls > 0:
            autonomy_violations.append(f"ALLOC_FREE_IN_WINDOW({alloc_free_api_calls})")
        if (100.0 * idle_ns / window_ns) > 2.0:
            autonomy_violations.append(f"GPU_IDLE_GT_2PCT({100.0 * idle_ns / window_ns:.2f}%)")
        if graph_launch_api_calls > 10:
            autonomy_violations.append(f"HOST_PER_STEP_GRAPH_LAUNCH({graph_launch_api_calls}x)")
        sync_calls_cnt = sum(v["calls"] for k, v in sync_summary.items() if "Synchronize" in k)
        if sync_calls_cnt > 1:
            autonomy_violations.append(f"HOST_SYNC_CALLS({sync_calls_cnt}x)")

        summary_obj: dict[str, Any] = {
            "window_ms": round(window_ns / 1e6, 3),
            "window_wall_ms": round(window_ns / 1e6, 3),
            "gpu_busy_ms": round(busy_ns / 1e6, 3),
            "gpu_idle_ms": round(idle_ns / 1e6, 3),
            "gpu_idle_pct": round(100.0 * idle_ns / window_ns, 2),
            "total_kernel_launches": len(kernels),
            "distinct_kernels": len(k_agg),
            "graph_launch_api_calls": graph_launch_api_calls,
            "graph_kernel_calls": total_graph_kernel_calls,
            "alloc_free_api_calls": alloc_free_api_calls,
            "flagged_gaps_count": flagged_gap_count,
            "flagged_gaps_ms": round(total_flagged_gap_ns / 1e6, 3),
            "h2d_calls": sum(1 for m in memcpy_ops if m["kind"] == "H2D"),
            "d2h_calls": sum(1 for m in memcpy_ops if m["kind"] == "D2H"),
            "d2d_calls": sum(1 for m in memcpy_ops if m["kind"] == "D2D"),
            "pageable_memcpy_calls": pageable_cnt,
            "window_sliced_after": sliced_after_kernel,
        }
        if rounds and rounds > 0:
            summary_obj["rounds"] = rounds
            summary_obj["ms_per_round"] = round((window_ns / 1e6) / rounds, 3)
            summary_obj["busy_ms_per_round"] = round((busy_ns / 1e6) / rounds, 3)
            summary_obj["idle_ms_per_round"] = round((idle_ns / 1e6) / rounds, 3)

        result = {
            "kind": "nsys",
            "source": str(input_path),
            "gpu": gpu_info,
            "warnings": trace_warnings,
            "gpu_autonomy": {
                "autonomous_pass": len(autonomy_violations) == 0,
                "violations": autonomy_violations,
            },
            "summary": summary_obj,
            "kernels": kernels_out,
            "idle_gap_chains": sorted_gaps[:40],
            "memcpy_summary": sorted(
                [{**v, "total_ms": round(v["total_ms"], 3), "total_mb": round(v["total_bytes"] / 1e6, 3)} for v in mc_agg.values()],
                key=lambda x: -x["calls"],
            ),
            "runtime_sync_apis": sorted(
                [{"api": k, "calls": v["calls"], "total_ms": round(v["total_ms"], 3)} for k, v in sync_summary.items()],
                key=lambda x: -x["total_ms"],
            )[:20],
            "nsys_builtin_rules": nsys_rules_out,
        }
        if tiny_grid_glue_storm is not None:
            result["tiny_grid_glue_storm"] = tiny_grid_glue_storm
        if alloc_free_apis:
            result["alloc_free_apis"] = alloc_free_apis
        return result
    finally:
        if tmp_dir:
            shutil.rmtree(tmp_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# Subcommand 2: NCU (.ncu-rep / .ncu-repz / .csv) exhaustive kernel triage
# ---------------------------------------------------------------------------

def _read_ncu_csv_text(text: str) -> list[dict[str, str]]:
    text = text.lstrip("\ufeff")
    lines = text.splitlines()
    header_idx = None
    header_slice = 0
    for idx, ln in enumerate(lines):
        if ln.startswith('"ID",') or ln.startswith("ID,"):
            header_idx = idx
            break
        pos = ln.find('"ID","Process ID"')
        if pos != -1:
            header_idx = idx
            header_slice = pos
            break
        if "Kernel Name" in ln and "Metric Name" in ln:
            header_idx = idx
            break
    if header_idx is None:
        return []
    body_lines = lines[header_idx:]
    if header_slice > 0:
        body_lines = [body_lines[0][header_slice:]] + body_lines[1:]
    reader = csv.DictReader(io.StringIO("\n".join(body_lines)))
    return list(reader)


def _describe_empty_ncu_csv(path: Path, raw_text: str) -> str:
    stripped = raw_text.strip()
    if not stripped:
        return f"No valid NCU CSV rows parsed from {path}: file is empty (0 bytes — ncu may still be running or produced no output)."
    err_lines = [ln.strip() for ln in stripped.splitlines() if "==ERROR==" in ln or "No kernels were profiled" in ln]
    if err_lines:
        return f"No valid NCU CSV rows parsed from {path}: {' | '.join(err_lines[:3])}"
    preview = " / ".join(ln.strip()[:100] for ln in stripped.splitlines()[:3])
    return f"No valid NCU CSV rows parsed from {path} ({len(stripped.splitlines())} lines, missing '\"ID\",...' CSV header). First lines: {preview}"


def _run_ncu_import_csv(ncu_bin: str, rep_path: Path, page: str) -> str:
    env = os.environ.copy()
    env["LC_ALL"] = "C"
    # Note: --apply-rules is a capture-only option; Nsight Compute >= 2026 rejects it with --import.
    # Rules collected during capture are exported automatically on --page details --csv.
    cmd = [ncu_bin, "--import", str(rep_path), "--page", page, "--csv"]
    res = subprocess.run(cmd, capture_output=True, text=True, env=env)
    if res.returncode != 0:
        raise RuntimeError(f"ncu --import --page {page} failed: {(res.stderr or res.stdout).strip()}")
    return res.stdout


def _import_ncu_rep_to_csv(rep_path: Path) -> str:
    ncu_bin = find_nvidia_bin_optional("ncu")
    if not ncu_bin:
        raise RuntimeError("`ncu` not found on CUDA_HOME/PATH; pass a `.csv` export or install Nsight Compute.")
    return _run_ncu_import_csv(ncu_bin, rep_path, "details")


def _import_ncu_rep_csvs(rep_path: Path) -> tuple[str, str]:
    ncu_bin = find_nvidia_bin_optional("ncu")
    if not ncu_bin:
        raise RuntimeError("`ncu` not found on CUDA_HOME/PATH; pass a `.csv` export or install Nsight Compute.")
    raw_csv = _run_ncu_import_csv(ncu_bin, rep_path, "raw")
    details_csv = _run_ncu_import_csv(ncu_bin, rep_path, "details")
    return raw_csv, details_csv


def _pick_metric(metrics: dict[str, float], *candidates: str) -> float | None:
    for c in candidates:
        if c in metrics:
            return metrics[c]
    # Also allow substring match for friendly "--page details" metric labels
    for c in candidates:
        cl = c.lower()
        for k, v in metrics.items():
            if k.lower() == cl:
                return v
    return None


_NCU_STALL_RATIO_RE = re.compile(
    r"^(?:[^:]+:)?smsp__average_warps_issue_stalled_([a-z0-9_]+)_per_issue_active\.ratio$"
)
_NCU_PCSAMP_STALL_RE = re.compile(
    r"^(?:(warpsampling):)?smsp__pcsamp_warps_issue_stalled_([a-z0-9_]+)$"
)


def _derive_ncu_warp_stalls(
    m: dict[str, float],
) -> tuple[dict[str, float], float | None, list[dict[str, Any]]]:
    """Derive active-warp stall percentages on NCU 2025/2026 reports.

    NCU `--set full` emits all 18 mutually exclusive
    `smsp__average_warps_issue_stalled_<reason>_per_issue_active.ratio` metrics
    (including `selected` ~= 1.0) without legacy `*_per_warp_active.pct`.
    Guarded against partial `--metrics` subsets so a single collected ratio
    never falsely normalizes to 100%.
    """
    ratios: dict[str, float] = {}
    for k_name, val in m.items():
        if val is None or val < 0:
            continue
        rm = _NCU_STALL_RATIO_RE.match(k_name)
        if not rm:
            continue
        reason = rm.group(1)
        if reason.endswith("_not_issued"):
            continue
        # Prefer unprefixed canonical metric over section-prefixed duplicates.
        if reason not in ratios or ":" not in k_name:
            ratios[reason] = float(val)

    derived_pct: dict[str, float] = {}
    stall_top: list[dict[str, Any]] = []
    complete_ratios = ("selected" in ratios and len(ratios) >= 5) or len(ratios) >= 10
    total_ratio = sum(ratios.values())
    if complete_ratios and total_ratio > 0.0:
        for reason, val in ratios.items():
            derived_pct[reason] = round(100.0 * val / total_ratio, 2)
        ranked = sorted(
            ((r, p, ratios[r]) for r, p in derived_pct.items() if r != "selected" and p > 0.0),
            key=lambda x: (-x[1], x[0]),
        )
        stall_top = [
            {"reason": r, "pct": p, "ratio": round(v, 3)}
            for r, p, v in ranked[:6]
        ]

    # Cross-check PC-sampling stall share (prefer SourceCounters unprefixed, fallback warpsampling:)
    pcs_plain: dict[str, float] = {}
    pcs_ws: dict[str, float] = {}
    for k_name, val in m.items():
        if val is None or val < 0:
            continue
        pm = _NCU_PCSAMP_STALL_RE.match(k_name)
        if not pm:
            continue
        prefix, reason = pm.group(1), pm.group(2)
        if reason.endswith("_not_issued"):
            continue
        if prefix:
            pcs_ws[reason] = float(val)
        else:
            pcs_plain[reason] = float(val)

    mio_pcsamp_pct: float | None = None
    for pcs in (pcs_plain, pcs_ws):
        complete_pcs = ("selected" in pcs and len(pcs) >= 5) or len(pcs) >= 10
        tot_pcs = sum(pcs.values())
        if complete_pcs and tot_pcs > 0.0 and "mio_throttle" in pcs:
            mio_pcsamp_pct = round(100.0 * pcs["mio_throttle"] / tot_pcs, 2)
            break

    return derived_pct, mio_pcsamp_pct, stall_top


def _classify_ncu_kernel(k: dict[str, Any], *, theoretical_kv_bytes: float | None = None) -> list[dict[str, Any]]:
    m = k["metrics"]
    diags: list[dict[str, Any]] = []

    sm_pct = _pick_metric(m, "sm__throughput.avg.pct_of_peak_sustained_elapsed", "Compute (SM) Throughput")
    dram_pct = _pick_metric(m, "gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed", "dram__throughput.avg.pct_of_peak_sustained_elapsed", "DRAM Throughput")
    mem_pct = _pick_metric(m, "gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed", "Memory [%]")
    tc_pct = _pick_metric(
        m,
        "sm__pipe_tensor_cycles_active_v2.avg.pct_of_peak_sustained_active",
        "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active",
        "sm__pipe_tensor_cycles_active_v2.avg.pct_of_peak_sustained_elapsed",
        "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed",
    )
    fma_pct = _pick_metric(m, "sm__inst_executed_pipe_fma.avg.pct_of_peak_sustained_active")
    fp64_pct = _pick_metric(m, "sm__pipe_fp64_cycles_active.avg.pct_of_peak_sustained_active", "sm__inst_executed_pipe_fp64.avg.pct_of_peak_sustained_active")
    l2_hit = _pick_metric(m, "lts__t_sector_hit_rate.pct", "L2 Hit Rate")
    l1_hit = _pick_metric(m, "l1tex__t_sector_hit_rate.pct", "L1/TEX Hit Rate")
    waves = _pick_metric(m, "launch__waves_per_multiprocessor", "Waves Per SM")
    sm_cnt = _pick_metric(m, "device__attribute_multiprocessor_count")
    theo_occ = _pick_metric(m, "sm__maximum_warps_per_active_cycle_pct", "Theoretical Occupancy")
    ach_occ = _pick_metric(m, "sm__warps_active.avg.pct_of_peak_sustained_active", "Achieved Occupancy")

    local_ld = _pick_metric(m, "smsp__sass_inst_executed_op_local_ld.sum") or 0.0
    local_st = _pick_metric(m, "smsp__sass_inst_executed_op_local_st.sum") or 0.0
    bc_ld = _pick_metric(m, "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum") or 0.0
    bc_st = _pick_metric(m, "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum") or 0.0
    ld_sec = _pick_metric(m, "l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum")
    ld_req = _pick_metric(m, "l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum")
    st_bps = _pick_metric(m, "smsp__sass_average_data_bytes_per_sector_mem_global_op_st.ratio")

    derived_stall_pct, mio_pcsamp_pct, stall_top = _derive_ncu_warp_stalls(m)
    mio_pct = _pick_metric(m, "smsp__warp_issue_stalled_mio_throttle_per_warp_active.pct")
    if mio_pct is None:
        mio_pct = derived_stall_pct.get("mio_throttle")
    mio_rat = _pick_metric(m, "smsp__average_warps_issue_stalled_mio_throttle_per_issue_active.ratio")
    lsb_pct = _pick_metric(m, "smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct")
    if lsb_pct is None:
        lsb_pct = derived_stall_pct.get("long_scoreboard")
    lsb_rat = _pick_metric(m, "smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio")
    ssb_pct = _pick_metric(m, "smsp__warp_issue_stalled_short_scoreboard_per_warp_active.pct")
    if ssb_pct is None:
        ssb_pct = derived_stall_pct.get("short_scoreboard")
    ssb_rat = _pick_metric(m, "smsp__average_warps_issue_stalled_short_scoreboard_per_issue_active.ratio")
    bar_pct = _pick_metric(m, "smsp__warp_issue_stalled_barrier_per_warp_active.pct")
    if bar_pct is None:
        bar_pct = derived_stall_pct.get("barrier")
    bar_rat = _pick_metric(m, "smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio")
    xu_pct = _pick_metric(
        m,
        "smsp__inst_executed_pipe_xu.avg.pct_of_peak_sustained_active",
        "sm__pipe_xu_cycles_active.avg.pct_of_peak_sustained_active",
        "pmsampling:sm__inst_executed_pipe_xu_realtime.avg.pct_of_peak_sustained_elapsed",
    )
    regs_per_thr = _pick_metric(m, "launch__registers_per_thread", "Registers Per Thread")

    if local_ld > 0 or local_st > 0:
        diags.append({"pattern": "SPILL_BOUND", "severity": "HIGH", "evidence": f"local_ld={int(local_ld)}, local_st={int(local_st)}", "fix": "Eliminate runtime-indexed local arrays, use __launch_bounds__ / proper RegCapPolicy (only cap regs when active limiter), check nvdisasm --print-life-ranges."})
    if (waves is not None and waves < 0.85) or (sm_cnt and k["grid_blocks"] and k["grid_blocks"] < sm_cnt):
        diags.append({"pattern": "SM_STARVED", "severity": "HIGH", "evidence": f"grid={k['grid_blocks']}, waves/SM={waves}", "fix": "Batch independent rows, widen N by concatenating sibling weights (bit-exact K-order), or add Split-K / Split-KV strictly when grid < sm_count."})
    if (
        dram_pct is not None and dram_pct < 15.0
        and (sm_pct is None or sm_pct < 35.0)
        and ach_occ is not None and ach_occ <= 25.0
        and ((regs_per_thr is not None and regs_per_thr >= 128) or (waves is not None and waves < 1.0))
    ):
        diags.append({"pattern": "TILE_QUANTIZATION_SUSPECT", "severity": "HIGH", "evidence": f"dram={dram_pct}%, sm={sm_pct}%, occ={ach_occ}%, regs={regs_per_thr}, waves={waves}", "fix": "Likely tile quantization + reg-limited occupancy (NOT recoverable DRAM BW). Sweep seq/M (8->64): flat time proves oversized tile; pick BM32/BM64 by expected M (never blindly downshape small-M CTAs)."})
    if bc_ld + bc_st > 10_000:
        diags.append({"pattern": "SMEM_BANK_CONFLICTS", "severity": "HIGH", "evidence": f"shared_ld_bc={int(bc_ld)}, shared_st_bc={int(bc_st)}", "fix": "Apply XOR swizzle or +4B row padding; prove 0-BC with z3-layout + faial-bc / faial-cost --metric bc."})
    if (mio_pct is not None and mio_pct > 8.0) or (mio_pct is None and mio_rat is not None and mio_rat > 1.5):
        diags.append({"pattern": "MIO_THROTTLED", "severity": "HIGH", "evidence": f"mio_pct={mio_pct}, mio_ratio={mio_rat}", "fix": "Split cp.async bursts across sub-tiles, hoist preload, prefer LDSM.x4 over .x2, move LUTs out of __constant__ into regs/SMEM."})
    if (lsb_pct is not None and lsb_pct > 30.0) or (lsb_pct is None and lsb_rat is not None and lsb_rat > 3.0):
        if dram_pct is not None and dram_pct < 30.0:
            diags.append({"pattern": "MEMORY_LATENCY_BOUND", "severity": "HIGH", "evidence": f"long_scoreboard_pct={lsb_pct}, long_sb_ratio={lsb_rat}, dram_pct={dram_pct}%", "fix": "Use 8-warp row stride + next-block prefetch, multi-stage cp.async, cooperative uint4 SMEM unpack, and verify coalescing via faial-cost --metric ua (note: judge small <32MiB launches against single-launch memcpy floor, not datasheet peak)."})
        else:
            diags.append({"pattern": "MEMORY_BW_BOUND", "severity": "MEDIUM", "evidence": f"dram_pct={dram_pct}%, long_scoreboard_pct={lsb_pct}", "fix": "Near DRAM ceiling: reduce bytes moved via quantization, SMEM epilogue fusion, shared-CTA multi-row KV/tile-major MoE reuse, or certified Q8 screen for lm_head."})
    if dram_pct is not None and dram_pct >= 75.0 and not any(d["pattern"] == "MEMORY_BW_BOUND" for d in diags):
        diags.append({"pattern": "MEMORY_BW_BOUND", "severity": "INFO", "evidence": f"dram_pct={dram_pct}%, l2_hit={l2_hit}%", "fix": "Near DRAM ceiling; pivot to work reduction (quantization, fusion, speculation, coarse BMMA KV pre-filter, certified Q8 argmax screen)."})
    if (dram_pct is not None and dram_pct > 100.0) or (mem_pct is not None and mem_pct >= 90.0 and l2_hit is not None and l2_hit >= 65.0):
        diags.append({"pattern": "L2_REUSE_DOMINANT", "severity": "INFO", "evidence": f"dram_pct={dram_pct}%, mem_pct={mem_pct}%, l2_hit={l2_hit}%", "fix": "L2/cache reuse dominant (do not cap >100% BW as hardware error); preserve L2 residency (forbid LDG.E.EF on reused tiles)."})
    if ld_sec and ld_req and (ld_sec / ld_req) > 18.0:
        diags.append({"pattern": "UNCOALESCED_GLOBAL_LD", "severity": "HIGH", "evidence": f"sectors/req={ld_sec/ld_req:.1f} (ideal 4/8/16)", "fix": "Flip thread-to-data mapping for contiguous lane access (SoA / SMEM transpose / explicit aligned LDG.128 or LDG.256 union loads); verify statically with faial-cost --metric ua."})
    if st_bps is not None and st_bps < 16.0:
        diags.append({"pattern": "SPARSE_GLOBAL_ST", "severity": "MEDIUM", "evidence": f"bytes/sector={st_bps:.1f}/32", "fix": "Stage stores in SMEM or warp-shuffle pack so contiguous lanes issue coalesced writes; verify with faial-cost --metric ua --only-writes."})
    if (bar_pct is not None and bar_pct > 15.0) or (bar_pct is None and bar_rat is not None and bar_rat > 2.0):
        diags.append({"pattern": "BARRIER_BOUND", "severity": "MEDIUM", "evidence": f"barrier_stall_pct={bar_pct}, barrier_ratio={bar_rat}", "fix": "Replace CTA barriers with multi-key XOR butterfly warp shuffles (17 vs 40 shuffles for 8 keys), double-buffer SMEM to halve barriers, fix warp imbalance."})
    if (xu_pct is not None and xu_pct > 25.0) or (
        ((ssb_pct is not None and ssb_pct > 25.0) or (ssb_pct is None and ssb_rat is not None and ssb_rat > 2.5))
        and (dram_pct is None or dram_pct < 40.0)
        and (tc_pct is None or tc_pct < 20.0)
    ):
        diags.append({"pattern": "SFU_OR_EPILOGUE_BOUND", "severity": "MEDIUM", "evidence": f"xu_pipe={xu_pct}%, short_sb={ssb_pct}, short_sb_ratio={ssb_rat}, dram={dram_pct}%", "fix": "Check transcendental epilogues: replace IEEE SiLU x/(1+exp(-x)) (~60 SASS ops) with tanh.approx identity (~3 ops) and use __fdividef; keep recurrent state in registers."})
    elif (ssb_pct is not None and ssb_pct > 25.0) or (ssb_pct is None and ssb_rat is not None and ssb_rat > 2.5):
        diags.append({"pattern": "SHORT_SCOREBOARD_DEP", "severity": "MEDIUM", "evidence": f"short_scoreboard_pct={ssb_pct}, short_sb_ratio={ssb_rat}", "fix": "Interleave independent accumulators/chains, keep recurrent state in registers, reduce SMEM round-trips."})
    if fp64_pct is not None and fp64_pct > 0.1:
        diags.append({"pattern": "FP_PIPELINE_VIOLATION", "severity": "HIGH", "evidence": f"fp64_pipe={fp64_pct}% (accidental double)", "fix": "ERROR [PURE-INT GATE]: Remove double literals/math; use integer arithmetic, bit-shifts, or explicit `f` register-only constants."})
    if tc_pct is not None and tc_pct < 10.0 and fma_pct is not None and fma_pct > 25.0:
        diags.append({"pattern": "FP_PIPELINE_VIOLATION", "severity": "HIGH", "evidence": f"fp32_fma_pct={fma_pct}%, tc_pct={tc_pct}%", "fix": "ERROR [PURE-INT GATE]: Non-INT FP32 FMA hot loop detected. Use IMMA.S8/S4, dp4a, or BMMA for matrix/dot loops; when full FP32 precision is required, use FP32 Ozaki-2 (3x IMMA.S8), Ozaki-3 (6x IMMA.S8), or CRT moduli on IMMA.16832.S8 (exponent (__float_as_uint(x)>>23)&0xFF + int8 mantissa slices). Keep FWHT as integer a+/-b, exp2 via Schraudolph (int32_t)(x*12102203.0f)+1064866805, SiLU via 3-op tanh.approx or 256-entry __shared__ int16 LUT, unpack via lop3.b32/prmt.b32/Magic-Float 0x4B000000. For 1D in-register scalar scaling, verify SASS cycle budget (`gpu_diag.py audit --binary`): NEVER replace FFMA (1.0 cyc/warp) with IMAD.WIDE/IMAD.HI (int64 Q31 / __mulhi = 4.0 cyc/warp) unless Δcycles < 0."})
    if theo_occ is not None and ach_occ is not None and theo_occ >= 50.0 and ach_occ < 0.5 * theo_occ:
        diags.append({"pattern": "OCCUPANCY_GAP_STALL_OR_TAIL", "severity": "MEDIUM", "evidence": f"theoretical_occ={theo_occ}%, achieved_occ={ach_occ}%", "fix": "Inspect tail effect / variable-length imbalance or dominant warp stall."})

    # Architectural attention/split-KV detectors (KV_GQA_MULTI_READ & STAGE2_SPLITKV_MERGE_UNDERFILLED)
    kname_l = str(k.get("short_name") or k.get("demangled_name") or "").lower()
    gx, gy, gz = tuple(k.get("grid_xyz") or _parse_dim_xyz(str(k.get("grid_str") or "")))
    dram_bytes_read = k.get("dram_bytes_read")
    if dram_bytes_read is None:
        dram_bytes_read = _pick_metric(m, "dram__bytes_read.sum")
    eff_kv_bytes = theoretical_kv_bytes if (theoretical_kv_bytes is not None and theoretical_kv_bytes > 0) else k.get("theoretical_kv_bytes")
    is_attn_stage1 = bool(
        re.search(r"attn|split_?kv|k5v5|sdpa|flash_attn|flashattn", kname_l)
        and not re.search(r"reduce|merge|store|pack|prep|quant|score|select|topk|unpack", kname_l)
    )
    if is_attn_stage1 and gx > 1 and dram_bytes_read is not None:
        if eff_kv_bytes and float(eff_kv_bytes) > 0 and float(dram_bytes_read) > 1.5 * float(eff_kv_bytes):
            ratio = float(dram_bytes_read) / float(eff_kv_bytes)
            diags.append({
                "pattern": "KV_GQA_MULTI_READ",
                "severity": "HIGH",
                "evidence": f"grid_x={gx} (>1 GQA head split), dram_bytes_read={dram_bytes_read/1e6:.2f}MB = {ratio:.2f}x theoretical_kv_bytes ({float(eff_kv_bytes)/1e6:.2f}MB > 1.5x)",
                "fix": "Share 1 KV DRAM read across all GQA Q-heads in one CTA (never split GQA groups along blockIdx.x when L_ctx > L2). See KB recipe `multiquery-imma-single-kv-read`.",
            })
        elif not eff_kv_bytes and float(dram_bytes_read) >= 8_000_000.0 and (l2_hit is not None and l2_hit < 40.0) and (dram_pct is not None and dram_pct >= 45.0):
            diags.append({
                "pattern": "KV_GQA_MULTI_READ",
                "severity": "HIGH",
                "evidence": f"grid_x={gx} (>1 GQA head split), dram_bytes_read={dram_bytes_read/1e6:.2f}MB, dram_pct={dram_pct}%, l2_hit={l2_hit}% (cold-DRAM multi-CTA KV re-read; pass --kv-bytes for exact ratio)",
                "fix": "Share 1 KV DRAM read across all GQA Q-heads in one CTA (never split GQA groups along blockIdx.x when L_ctx > L2). See KB recipe `multiquery-imma-single-kv-read`.",
            })

    if re.search(r"reduce|merge", kname_l) and (
        (sm_cnt and k.get("grid_blocks") and k["grid_blocks"] < sm_cnt)
        or (waves is not None and waves < 1.0)
    ):
        diags.append({
            "pattern": "STAGE2_SPLITKV_MERGE_UNDERFILLED",
            "severity": "MEDIUM",
            "evidence": f"grid={k.get('grid_blocks')}, sm_count={int(sm_cnt) if sm_cnt else 'n/a'}, waves/SM={waves}",
            "fix": "Use warp-parallel Stage-2 merge (grid >= sm_count, SoA part_ml[split][head], 1 warp per (head, d_slice)) and size n_splits via makespan heuristic from runtime *d_pos_ptr. See KB recipe `split-kv-makespan-heuristic-and-warp-parallel-merge`.",
        })

    # Attach headline SOL summary
    k["headline"] = {
        "duration_us": round(k["duration_us"], 2) if k["duration_us"] is not None else None,
        "sm_pct": sm_pct,
        "dram_pct": dram_pct,
        "dram_bytes_read": round(float(dram_bytes_read), 1) if dram_bytes_read is not None else None,
        "grid_xyz": [gx, gy, gz] if gx > 0 else None,
        "mem_pct": mem_pct,
        "tensor_pct": tc_pct,
        "l1_hit_pct": l1_hit,
        "l2_hit_pct": l2_hit,
        "mio_stall_pct": mio_pct,
        "mio_stall_ratio": mio_rat,
        "mio_pcsamp_pct": mio_pcsamp_pct,
        "long_sb_pct": lsb_pct,
        "long_sb_ratio": lsb_rat,
        "short_sb_pct": ssb_pct,
        "short_sb_ratio": ssb_rat,
        "barrier_pct": bar_pct,
        "barrier_ratio": bar_rat,
        "stall_top": stall_top,
        "shared_bc_ld": int(bc_ld) if bc_ld else 0,
        "local_spill_insts": int(local_ld + local_st),
        "waves_per_sm": waves,
        "achieved_occ_pct": ach_occ,
        "theoretical_occ_pct": theo_occ,
        "regs_per_thread": int(regs_per_thr) if regs_per_thr is not None else None,
    }
    return diags


_NCU_WIDE_META_COLS = frozenset({
    "ID", "Process ID", "Process Name", "Host Name", "Kernel Name",
    "Context", "Stream", "Block Size", "Grid Size", "Device", "CC",
    "Section Name", "Body Item Label", "Metric Name", "Metric Unit",
    "Metric Value", "Rule Name", "Rule Type", "Rule Description",
    "Estimated Speedup Type", "Estimated Speedup",
})


def _duration_to_us(val: float, unit: str) -> float:
    u = unit.strip().lower()
    if u == "ns" or u == "nsecond":
        return val / 1e3
    if u == "ms" or u == "msecond":
        return val * 1e3
    if u == "s" or u == "second":
        return val * 1e6
    return val


def _ingest_ncu_rows(
    rows: list[dict[str, str]],
    src_tag: str,
    multi_path: bool,
    kpat: re.Pattern[str] | None,
    grouped: dict[tuple[str, str, str], dict[str, Any]],
) -> None:
    if not rows:
        return
    sample_cols = set(rows[0].keys())
    is_long_format = "Metric Name" in sample_cols

    def _get_or_create_ent(r: dict[str, str], kid: str, kname: str) -> dict[str, Any]:
        key = (src_tag, kid, kname)
        ent = grouped.get(key)
        if ent is None:
            ent = {
                "source_file": src_tag,
                "launch_id": f"{src_tag}:{kid}" if multi_path else kid,
                "short_name": short_kernel_name(kname),
                "demangled_name": kname,
                "grid_str": r.get("Grid Size", ""),
                "block_str": r.get("Block Size", ""),
                "grid_blocks": parse_dim_tuple(r.get("Grid Size", "")),
                "grid_xyz": _parse_dim_xyz(r.get("Grid Size", "")),
                "block_threads": parse_dim_tuple(r.get("Block Size", "")),
                "dram_bytes_read": None,
                "cc": r.get("CC", ""),
                "duration_us": None,
                "metrics": {},
                "ncu_rules": [],
            }
            grouped[key] = ent
        return ent

    if not is_long_format:
        # Wide format (--page raw --csv): first row with empty ID carries metric units
        units_row: dict[str, str] = {}
        data_rows = rows
        if rows and not str(rows[0].get("ID", "") or "").strip() and not str(rows[0].get("Kernel Name", "") or "").strip():
            units_row = rows[0]
            data_rows = rows[1:]
        for r in data_rows:
            kid = str(r.get("ID", "0") or "0").strip()
            kname = str(r.get("Kernel Name", "") or "").strip()
            if not kname:
                continue
            if kpat and not kpat.search(kname):
                continue
            ent = _get_or_create_ent(r, kid, kname)
            for col, raw_val in r.items():
                if not col or col in _NCU_WIDE_META_COLS:
                    continue
                val = parse_locale_float(raw_val)
                if val is None:
                    continue
                ent["metrics"][col] = val
                if col == "gpu__time_duration.sum":
                    ent["duration_us"] = _duration_to_us(val, str(units_row.get(col, "") or ""))
                elif col == "dram__bytes_read.sum":
                    ent["dram_bytes_read"] = _bytes_to_raw(val, str(units_row.get(col, "") or ""))
        return

    # Long format (--page details --csv): metric rows + built-in NCU expert rules
    for r in rows:
        kid = str(r.get("ID", "0") or "0").strip()
        kname = str(r.get("Kernel Name", "") or "").strip()
        if not kname:
            continue
        if kpat and not kpat.search(kname):
            continue
        ent = _get_or_create_ent(r, kid, kname)

        mname = str(r.get("Metric Name", "") or "").strip()
        munit = str(r.get("Metric Unit", "") or "").strip()
        val = parse_locale_float(r.get("Metric Value", ""))
        if mname and val is not None:
            # Do not overwrite already-ingested raw counters, and avoid unit ambiguity on "Memory Throughput" (Gbyte/s vs %)
            if mname not in ent["metrics"] and not (mname == "Memory Throughput" and munit != "%"):
                ent["metrics"][mname] = val
            if mname in ("gpu__time_duration.sum", "Duration") and ent["duration_us"] is None:
                ent["duration_us"] = _duration_to_us(val, munit)
            if mname == "dram__bytes_read.sum" and ent["dram_bytes_read"] is None:
                ent["dram_bytes_read"] = _bytes_to_raw(val, munit)

        rname = str(r.get("Rule Name", "") or "").strip()
        rdesc = str(r.get("Rule Description", "") or "").strip()
        if rname or rdesc:
            sp = parse_locale_float(r.get("Estimated Speedup", None))
            rule_obj = {
                "rule": rname,
                "type": str(r.get("Rule Type", "") or "").strip(),
                "est_speedup_pct": sp,
                "description": rdesc[:280],
            }
            if rule_obj not in ent["ncu_rules"]:
                ent["ncu_rules"].append(rule_obj)


def _expand_ncu_inputs(raw_paths: list[Path]) -> list[Path]:
    expanded: list[Path] = []
    for raw_input_path in raw_paths:
        s = str(raw_input_path)
        if any(ch in s for ch in "*?["):
            hits = sorted(glob.glob(s))
            if not hits and s.endswith(".ncu-rep"):
                hits = sorted(glob.glob(s + "z"))
            if not hits:
                # Single-kernel `ncu-capture -o /tmp/foo` writes `/tmp/foo.ncu-repz` rather than `/tmp/foo/*.ncu-repz`.
                parent = raw_input_path.parent
                if not parent.exists() and raw_input_path.name.startswith("*"):
                    for ext in (".ncu-repz", ".ncu-rep"):
                        cand = Path(str(parent) + ext)
                        if cand.is_file():
                            print(f"[gpu_diag] Resolved single-file NCU capture `{s}` -> `{cand}`", file=sys.stderr)
                            hits = [str(cand)]
                            break
            if not hits:
                raise RuntimeError(
                    f"NCU input pattern matched 0 files: `{s}` "
                    "(checked both `.ncu-rep` and `.ncu-repz`; Nsight Compute >= 2026 writes `.ncu-repz` by default. "
                    "If `ncu` ran with `>/dev/null` and exited 0, it likely logged `No kernels were profiled` because "
                    "`ncu --kernel-name-base demangled` formats template args as `(int)N` and `(bool)1` instead of `N`/`true`; "
                    "use `gpu_diag.py ncu-capture` to auto-translate template filters and fail fast on 0 profiled kernels)."
                )
            expanded.extend(Path(h) for h in hits)
            continue
        p = raw_input_path
        if p.is_dir():
            dir_hits = sorted(p.glob("*.ncu-rep*")) or sorted(p.glob("*.csv"))
            if not dir_hits:
                raise RuntimeError(f"NCU directory `{p}` contains no `.ncu-rep`, `.ncu-repz`, or `.csv` files.")
            expanded.extend(dir_hits)
            continue
        if not p.exists() and p.suffix == ".ncu-rep":
            repz = p.with_suffix(".ncu-repz")
            if repz.exists():
                p = repz
        elif not p.exists() and not p.suffix:
            for ext in (".ncu-repz", ".ncu-rep"):
                cand = Path(str(p) + ext)
                if cand.is_file():
                    p = cand
                    break
        if not p.exists():
            raise RuntimeError(f"NCU input file not found: `{raw_input_path}` (also checked `.ncu-repz`).")
        expanded.append(p)
    return expanded


def _build_ncu_kernel_regex(spec: str, raw_regex: bool = False) -> str:
    """Recursively translate C++/NSYS/NCU-CSV template filter (including nested templates & short namespaces)
    into an NCU `--kernel-name-base demangled` regex.

    Examples:
      `k_df_q6k_imma<64, 2, 4, true>` -> matches `k_df_q6k_imma<(int)64, (int)2, (int)4, (bool)1>`
      `k_wy<MmaTile<32>, GdpWyDefaultPolicy>` -> matches `app::skeleton::k_wy<arch_rung::r2b_ada::MmaTile<(int)32>, app::skeleton::GdpWyDefaultPolicy>`
      `k_wy<r2b_ada::MmaTile<32>, GdpWyDefaultPolicy>` -> matches ONLY `r2b_ada`, NOT `r1_turing`
    """
    s = spec.strip()
    if s.startswith("regex:"):
        s = s[6:]
    if raw_regex:
        return s
    # Leave hand-written regexes untouched
    if any(tok in s for tok in (".*", "\\", "[", "|", "(?:", "^", "$", "+", "?")):
        return s

    cast_pat = r"(?:\([A-Za-z0-9_ :*]+\)\s*)?"
    ns_pat = r"(?:[A-Za-z_][A-Za-z0-9_]*::)*"

    def _split_top_args(inner: str) -> list[str]:
        parts: list[str] = []
        depth = 0
        cur: list[str] = []
        for ch in inner:
            if ch in "<(":
                depth += 1
            elif ch in ">)":
                depth = max(0, depth - 1)
            if ch == "," and depth == 0:
                parts.append("".join(cur).strip())
                cur = []
            else:
                cur.append(ch)
        if cur:
            parts.append("".join(cur).strip())
        return parts

    def _translate_expr(expr: str, allow_ns_prefix: bool) -> str:
        e = re.sub(r"^\([A-Za-z0-9_ :*]+\)\s*", "", expr).strip()
        if e == "true":
            return r"(?:\(bool\)\s*)?(?:1|true)"
        if e == "false":
            return r"(?:\(bool\)\s*)?(?:0|false)"
        if e == "1":
            return cast_pat + r"(?:1|true)"
        if e == "0":
            return cast_pat + r"(?:0|false)"
        if re.fullmatch(r"-?\d+[uUlL]*", e):
            return cast_pat + re.escape(e.rstrip("uUlL")) + r"[uUlL]?"
        lt = e.find("<")
        gt = e.rfind(">")
        if lt != -1 and gt > lt:
            pfx = e[:lt].strip()
            inner = e[lt + 1 : gt]
            sfx = e[gt + 1 :].strip()
            args_re = r",\s*".join(_translate_expr(a, allow_ns_prefix=True) for a in _split_top_args(inner))
            head = (ns_pat if allow_ns_prefix else "") + re.escape(pfx)
            return f"{head}<{args_re}>{re.escape(sfx)}"
        return (ns_pat if allow_ns_prefix else "") + re.escape(e)

    if "<" not in s or ">" not in s:
        return s
    return _translate_expr(s, allow_ns_prefix=False)


def capture_ncu(
    out_path: Path,
    kernel_spec: str,
    cmd: list[str],
    *,
    raw_regex: bool = False,
    launch_count: int = 1,
    launch_skip: int | None = None,
    ncu_set: str = "full",
    metrics: str | None = None,
    clock_control: str = "none",
    no_sudo: bool = False,
    timeout_secs: int = 300,
) -> dict[str, Any]:
    """Run Nsight Compute with automatic template-regex translation and fail-closed verification."""
    if not cmd:
        raise RuntimeError("`ncu-capture` requires a target command after `--`.")
    ncu_bin = find_nvidia_bin("ncu")

    out_str = str(out_path)
    for ext in (".ncu-repz", ".ncu-rep"):
        if out_str.endswith(ext):
            out_str = out_str[: -len(ext)]
            break
    out_base = Path(out_str)
    out_base.parent.mkdir(parents=True, exist_ok=True)

    cand_files = [Path(out_str + ".ncu-repz"), Path(out_str + ".ncu-rep")]
    pre_stats: dict[Path, tuple[int, int] | None] = {}
    for cf in cand_files:
        if cf.exists():
            try:
                cf.unlink()
                pre_stats[cf] = None
            except OSError:
                st = cf.stat()
                pre_stats[cf] = (st.st_mtime_ns, st.st_size)
        else:
            pre_stats[cf] = None

    pat = _build_ncu_kernel_regex(kernel_spec, raw_regex=raw_regex)
    argv: list[str] = []
    if not no_sudo and hasattr(os, "geteuid") and os.geteuid() != 0 and shutil.which("sudo"):
        argv.extend(["sudo", "-n"])
    argv.extend([ncu_bin, "--clock-control", clock_control])
    if metrics:
        argv.extend(["--metrics", metrics])
    else:
        argv.extend(["--set", ncu_set, "--import-source", "yes", "--apply-rules", "yes"])
    argv.extend([
        "--graph-profiling", "node",
        "--kernel-name-base", "demangled",
        "-k", f"regex:{pat}",
    ])
    if launch_skip is not None:
        argv.extend(["-s", str(launch_skip)])
    argv.extend(["-c", str(launch_count), "--force-overwrite", "-o", out_str])
    argv.extend(cmd)

    try:
        res = run_cmd(argv, timeout=timeout_secs)
    except subprocess.TimeoutExpired as exc:
        tail = format_timeout_tail(exc)
        raise RuntimeError(
            f"ncu-capture timed out after {timeout_secs}s for `-k regex:{pat}` "
            f"(process group terminated, GPU clocks unlocked). "
            f"Hint: check if target hung, pass `--timeout <secs>`, or use `--metrics` instead of `--set full`.\n"
            f"Last target output:\n{tail}"
        ) from None
    combined = (res.stdout or "") + "\n" + (res.stderr or "")

    if res.returncode != 0:
        tail = "\n".join(combined.strip().splitlines()[-25:])
        raise RuntimeError(f"ncu-capture failed (exit {res.returncode}) for `-k regex:{pat}`:\n{tail}")

    if "No kernels were profiled" in combined:
        seen = re.findall(r"^\s*\d+\.\s+(.+)$", combined, re.M)
        base = kernel_spec.split("<", 1)[0].replace("regex:", "").strip()
        close = [k for k in seen if base and base in k][:10]
        hint_list = close if close else seen[:10]
        hint_txt = ("\nClosest launched demangled kernels:\n  - " + "\n  - ".join(hint_list)) if hint_list else ""
        raise RuntimeError(
            f"ncu-capture matched 0 kernels (`No kernels were profiled`) for spec `{kernel_spec}` "
            f"(translated regex: `{pat}`).{hint_txt}"
        )

    rep_m = re.search(r"==PROF==\s+Report:\s*(.+)", combined)
    report_path: Path | None = None
    if rep_m:
        rp = Path(rep_m.group(1).strip())
        if rp.exists():
            report_path = rp
    if report_path is None:
        for cf in cand_files:
            if cf.exists():
                st = cf.stat()
                if pre_stats.get(cf) != (st.st_mtime_ns, st.st_size):
                    report_path = cf
                    break
    if report_path is None:
        tail = "\n".join(combined.strip().splitlines()[-20:])
        raise RuntimeError(
            f"ncu-capture exited 0 but did not write `{out_str}.ncu-repz` or `.ncu-rep` "
            f"for regex `{pat}`.\n{tail}"
        )

    return {
        "kind": "ncu_capture",
        "report_path": str(report_path),
        "kernel_spec": kernel_spec,
        "kernel_regex": pat,
        "size_bytes": report_path.stat().st_size,
    }


def analyze_sass_stalls(
    input_paths: Path | list[Path],
    kernel_regex: str | None = None,
    top: int = 20,
    sort_by: str = "stalls",
    min_nway: int = 0,
) -> dict[str, Any]:
    """Extract per-line SASS stall, SMEM bank-conflict, global coalescing, and divergence hotspots from `.ncu-rep*`."""
    ncu_bin = find_nvidia_bin("ncu")
    raw_paths = [input_paths] if isinstance(input_paths, Path) else list(input_paths)
    paths = _expand_ncu_inputs(raw_paths)
    kpat = re.compile(kernel_regex) if kernel_regex else None
    env = c_locale_env()

    kernels_out: list[dict[str, Any]] = []
    for rep in paths:
        if rep.suffix not in (".ncu-rep", ".ncu-repz"):
            raise RuntimeError(f"`sass-stalls` requires `.ncu-rep` or `.ncu-repz`, got `{rep}`.")
        res = subprocess.run(
            [ncu_bin, "--import", str(rep), "--page", "source", "--print-source", "sass", "--csv"],
            capture_output=True, text=True, env=env, timeout=120,
        )
        if res.returncode != 0:
            raise RuntimeError(f"ncu --page source --print-source sass failed: {(res.stderr or res.stdout).strip()}")

        cur_kname: str | None = None
        cur_lines: list[str] = []

        def _flush_block(kname: str | None, blines: list[str], rep_name: str) -> None:
            if not kname or not blines:
                return
            if kpat and not kpat.search(kname):
                return
            rows = list(csv.DictReader(io.StringIO("\n".join(blines))))
            if not rows:
                return
            stall_cols = [c for c in rows[0].keys() if c and c.startswith("stall_") and "(Not Issued)" not in c]
            hot: list[dict[str, Any]] = []
            tot_samples = 0.0
            tot_sh_exc = 0
            tot_gl_exc = 0
            for r in rows:
                all_s = parse_locale_float(r.get("Warp Stall Sampling (All Samples)", "")) or 0.0
                not_iss = parse_locale_float(r.get("Warp Stall Sampling (Not-issued Samples)", "")) or 0.0
                sh_exc = int(parse_locale_float(r.get("L1 Wavefronts Shared Excessive", "")) or 0.0)
                sh_wf = int(parse_locale_float(r.get("L1 Wavefronts Shared", "")) or 0.0)
                sh_ideal = int(parse_locale_float(r.get("L1 Wavefronts Shared Ideal", "")) or 0.0)
                sh_nway_num = parse_locale_float(r.get("L1 Conflicts Shared N-Way", "")) or 0.0
                gl_exc = int(parse_locale_float(r.get("L2 Theoretical Sectors Global Excessive", "")) or 0.0)
                gl_sec = int(parse_locale_float(r.get("L2 Theoretical Sectors Global", "")) or 0.0)
                gl_ideal = int(parse_locale_float(r.get("L2 Theoretical Sectors Global Ideal", "")) or 0.0)
                th_exec = parse_locale_float(r.get("Thread Instructions Executed", "")) or 0.0
                th_pred = parse_locale_float(r.get("Predicated-On Thread Instructions Executed", "")) or 0.0
                active_ratio = round(th_pred / th_exec, 3) if th_exec > 0 else 1.0

                tot_samples += all_s
                tot_sh_exc += sh_exc
                tot_gl_exc += gl_exc

                if sort_by == "conflicts":
                    if sh_exc <= 0 and sh_nway_num < max(2, min_nway) and gl_exc <= 0:
                        continue
                    if min_nway > 0 and sh_nway_num < min_nway and gl_exc <= 0:
                        continue
                elif sort_by == "global":
                    if gl_exc <= 0:
                        continue
                elif sort_by == "divergence":
                    if th_exec <= 0 or active_ratio >= 0.95:
                        continue
                else:
                    if all_s <= 0 and sh_exc <= 0 and gl_exc <= 0 and sh_nway_num < 2:
                        continue

                top_reason = ""
                top_reason_val = 0.0
                for sc in stall_cols:
                    sv = parse_locale_float(r.get(sc, "")) or 0.0
                    if sv > top_reason_val:
                        top_reason_val = sv
                        top_reason = sc
                hot.append({
                    "address": (r.get("Address") or "").strip(),
                    "sass": " ".join((r.get("Source") or "").split()),
                    "addr_space": (r.get("Address Space") or "").strip(),
                    "access_op": (r.get("Access Operation") or "").strip(),
                    "access_bytes": int(parse_locale_float(r.get("Access Size", "")) or 0.0),
                    "samples": int(all_s),
                    "not_issued": int(not_iss),
                    "top_stall": top_reason,
                    "top_stall_samples": int(top_reason_val),
                    "shared_wf": sh_wf,
                    "shared_wf_ideal": sh_ideal,
                    "shared_wf_excessive": sh_exc,
                    "shared_nway": round(sh_nway_num, 2) if sh_nway_num > 0 else 0,
                    "global_sec": gl_sec,
                    "global_sec_ideal": gl_ideal,
                    "global_sec_excessive": gl_exc,
                    "active_thread_ratio": active_ratio,
                })

            if sort_by == "conflicts":
                hot.sort(key=lambda x: (-x["shared_wf_excessive"], -x["shared_nway"], -x["global_sec_excessive"], -x["samples"]))
            elif sort_by == "global":
                hot.sort(key=lambda x: (-x["global_sec_excessive"], -x["samples"]))
            elif sort_by == "divergence":
                hot.sort(key=lambda x: (x["active_thread_ratio"], -x["samples"]))
            elif sort_by == "all":
                hot.sort(key=lambda x: (-(x["shared_wf_excessive"] + x["global_sec_excessive"]), -x["samples"]))
            else:
                # Never bury severe conflict/excess lines behind 0-conflict 1-sample noise when tot_samples is tiny
                hot.sort(key=lambda x: (-(x["samples"] if tot_samples >= 20 else 0), -(x["shared_wf_excessive"] + x["global_sec_excessive"]), -x["samples"]))

            for h in hot[:top]:
                h["sample_pct"] = round(100.0 * h["samples"] / max(1.0, tot_samples), 1)
            kernels_out.append({
                "source_file": rep_name,
                "short_name": short_kernel_name(kname),
                "demangled_name": kname,
                "total_samples": int(tot_samples),
                "total_shared_wf_excessive": tot_sh_exc,
                "total_global_sec_excessive": tot_gl_exc,
                "hot_instructions": hot[:top],
            })

        for ln in res.stdout.splitlines():
            if ln.startswith('"Kernel Name",'):
                _flush_block(cur_kname, cur_lines, rep.name)
                parsed = next(csv.reader([ln]))
                cur_kname = parsed[1].strip() if len(parsed) > 1 else ""
                cur_lines = []
            elif cur_kname is not None and ln.strip():
                cur_lines.append(ln)
        _flush_block(cur_kname, cur_lines, rep.name)

    if not kernels_out:
        raise RuntimeError(f"No SASS source rows found in {[str(p) for p in paths]} (ensure kernels were compiled with `-lineinfo`).")
    kind = "sass_conflicts" if sort_by == "conflicts" else "sass_stalls"
    return {"kind": kind, "sort": sort_by, "source": ", ".join(p.name for p in paths), "kernel_count": len(kernels_out), "kernels": kernels_out}


def analyze_ncu(
    input_paths: Path | list[Path],
    kernel_regex: str | None = None,
    per_launch: bool = False,
    kv_bytes: float | None = None,
) -> dict[str, Any]:
    raw_paths = [input_paths] if isinstance(input_paths, Path) else list(input_paths)
    if not raw_paths:
        raise RuntimeError("No NCU input files provided.")
    paths = _expand_ncu_inputs(raw_paths)

    kpat = re.compile(kernel_regex) if kernel_regex else None
    grouped: dict[tuple[str, str, str], dict[str, Any]] = {}

    for input_path in paths:
        src_tag = input_path.name
        if input_path.suffix in (".ncu-rep", ".ncu-repz"):
            raw_csv, details_csv = _import_ncu_rep_csvs(input_path)
            raw_rows = _read_ncu_csv_text(raw_csv)
            det_rows = _read_ncu_csv_text(details_csv)
            if not raw_rows and not det_rows:
                raise RuntimeError(f"No valid NCU CSV rows parsed from {input_path}")
            _ingest_ncu_rows(raw_rows, src_tag, len(paths) > 1, kpat, grouped)
            _ingest_ncu_rows(det_rows, src_tag, len(paths) > 1, kpat, grouped)
        else:
            csv_text = input_path.read_text(encoding="utf-8", errors="replace")
            rows = _read_ncu_csv_text(csv_text)
            if not rows:
                raise RuntimeError(_describe_empty_ncu_csv(input_path, csv_text))
            _ingest_ncu_rows(rows, src_tag, len(paths) > 1, kpat, grouped)

    # Optionally aggregate repeated launches of the same demangled kernel (median per metric)
    if not per_launch:
        by_name: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for ent in grouped.values():
            by_name[ent["demangled_name"]].append(ent)
        merged_ents: list[dict[str, Any]] = []
        for _dem, ents in by_name.items():
            if len(ents) == 1:
                ents[0]["launches"] = 1
                merged_ents.append(ents[0])
                continue
            base = dict(ents[0])
            base["launch_id"] = f"{ents[0]['launch_id']}..({len(ents)}x)"
            base["launches"] = len(ents)
            base["source_file"] = ",".join(sorted({e["source_file"] for e in ents}))
            durs = sorted(e["duration_us"] for e in ents if e["duration_us"] is not None)
            base["duration_us"] = durs[len(durs) // 2] if durs else None
            all_mkeys = {mk for e in ents for mk in e["metrics"]}
            med_metrics: dict[str, float] = {}
            for mk in all_mkeys:
                vals = sorted(e["metrics"][mk] for e in ents if mk in e["metrics"])
                if vals:
                    med_metrics[mk] = vals[len(vals) // 2]
            base["metrics"] = med_metrics
            rules_by_name: dict[str, dict[str, Any]] = {}
            unnamed_rules: list[dict[str, Any]] = []
            for e in ents:
                for ro in e["ncu_rules"]:
                    rkey = ro.get("rule") or ""
                    if not rkey:
                        if ro not in unnamed_rules:
                            unnamed_rules.append(ro)
                    else:
                        prev = rules_by_name.get(rkey)
                        if prev is None or (ro.get("est_speedup_pct") or 0.0) > (prev.get("est_speedup_pct") or 0.0):
                            rules_by_name[rkey] = ro
            base["ncu_rules"] = list(rules_by_name.values()) + unnamed_rules
            merged_ents.append(base)
        final_ents = merged_ents
    else:
        final_ents = [{**e, "launches": 1} for e in grouped.values()]

    kernels_out: list[dict[str, Any]] = []
    for ent in final_ents:
        ent["ncu_rules"].sort(key=lambda x: -(x["est_speedup_pct"] or 0.0))
        ent["diagnoses"] = _classify_ncu_kernel(ent, theoretical_kv_bytes=kv_bytes)
        kernels_out.append({
            "launch_id": ent["launch_id"],
            "launches": ent["launches"],
            "source_file": ent["source_file"],
            "name": ent["short_name"],
            "short_name": ent["short_name"],
            "demangled_name": ent["demangled_name"],
            "duration_us": ent["headline"]["duration_us"],
            "grid_blocks": ent["grid_blocks"],
            "grid_xyz": list(ent.get("grid_xyz") or (0, 0, 0)),
            "block_threads": ent["block_threads"],
            "cc": ent["cc"],
            "headline": ent["headline"],
            "diagnoses": ent["diagnoses"],
            "ncu_rules": ent["ncu_rules"][:8],
        })

    kernels_out.sort(key=lambda x: -(x["headline"]["duration_us"] or 0.0))
    return {
        "kind": "ncu",
        "source": str(paths[0]) if len(paths) == 1 else ", ".join(p.name for p in paths),
        "sources": [str(p) for p in paths],
        "kernel_count": len(kernels_out),
        "kernels": kernels_out,
    }


# ---------------------------------------------------------------------------
# Subcommand 3: Binary (cuobjdump STACK/LOCAL/REG) + Source Buffer/Dead-Code Audit
# ---------------------------------------------------------------------------

_FP_MAT_REMEDIATION: dict[str, tuple[str, str]] = {
    "FP_MAT_RESIDUAL": (
        "Residual stream materialized as FP16/FP32 global tensor",
        "Replace with Pure-INT32 Block-Exponent residual (`int32_t d_h[M,H]` + `int8_t d_h_shift[M]` per-token power-of-2 exponent `s`; exact IEEE-754 scale via bit-cast `((127 + s) << 23u)`, 100% associative `IADD`, 22-26b dynamic range, 0 FP residual DRAM).",
    ),
    "FP_MAT_LOGITS_HEAD": (
        "Vocab logits/probabilities materialized as FP16/FP32 global tensor",
        "Compute `argmax` / top-k / LSE directly in registers from `int32` dot accumulators + warp XOR butterfly (`xor 1,2,4,8,16`) and write ONLY `int32_t token_id` (0 `[M,Vocab]` float* buffer; optional certified Q8 screen + exact survivor recheck).",
    ),
    "FP_MAT_KV_OR_STATE": (
        "KV cache or recurrent GDN/SSM state materialized as FP16/FP32",
        "Use 1-copy `INT32` fixed-point or FP32 `Ozaki-2`/`Ozaki-3`/`CRT` (`int8` mantissa slices + shared exponent `(__float_as_uint(x)>>23)&0xFF` -> `3x`/`6x IMMA.S8`) for GDN/SSM state, and packed `uint32_t` `K5V5` (`hi4`+`lo1` bitplane) / `Q8_0` / `K4V4` + `BMMA.168256.XOR.POPC` 1-bit sign pre-filter for KV.",
    ),
    "FP_MAT_GEMM_EPILOGUE": (
        "GEMM/FFN/QKV intermediate output materialized as FP16/FP32",
        "Fuse epilogue directly from `int32` Tensor-Core accumulators in XOR-swizzled SMEM (or FP32 Ozaki-2/3/CRT `int8` slices on `IMMA.16832.S8` when full FP32 precision is required): `SiLU(g)*u` via 3-op `tanh.approx` (`0.5f*x*(1+tanh(0.5f*x))`) or 256-entry `__shared__ int16_t` LUT -> scale & clamp `[-127,127]` -> pack 4x `int8` into `uint32_t` (`__byte_perm`/`prmt.b32`) + power-of-2/E8M0 scale.",
    ),
    "FP_MAT_NORM_ACTIVATION": (
        "Norm/FWHT/RoPE activation materialized as FP16/FP32 global buffer",
        "Fuse `RMSNorm + FWHT + INT8/INT4 quant` in 1 SMEM/register pass: FWHT = pure integer butterfly `a'=a+b, b'=a-b` (fold `1/sqrt(N)` into shift/scale constant); compute `inv_rms` in registers (`0x5f3759df - (bits>>1)` + 1 NR step or `__frsqrt_rn`), immediately quantize `int32 -> int8` before store.",
    ),
    "FP_MAT_INTERMEDIATE_GENERIC": (
        "Mutable FP16/FP32 intermediate device buffer in pure-INT pipeline",
        "Keep tensors packed INT (`int8`/`int4`/`int32` + shift/E8M0 scale) in DRAM, unpack in registers via `lop3.b32`/`prmt.b32`/`__byte_perm`/Magic-Float (`0x4B000000` bias add-sub), compute on `IMMA`/`dp4a`/`BMMA`, and fuse consumer in SMEM. Use Schraudolph bit-cast `(int32_t)(x*12102203.0f)+1064866805` for fast `exp2` or `((127+k)<<23u)` for exact `2^k`.",
    ),
    "FP_MAT_SMEM_HALF_OR_FP64": (
        "FP16/BF16/FP64 shared-memory buffer materialized in pure-INT kernel",
        "Never allocate `__shared__ half`/`__nv_bfloat16`/`double` tiles: store packed `int8_t`/`int16_t`/`uint32_t` + `ue8m7_t`/shift block-exponent in XOR-swizzled SMEM (2x-4x less SMEM -> higher CTA/SM occupancy, zero F2F/HFMA2 conversion).",
    ),
    "FP_MAT_SMEM_FLOAT_TILE": (
        "Large or 2D FP32 shared-memory tile materialized in pure-INT kernel",
        "Eliminate 2D/large `__shared__ float` tiles (burns 2x-4x SMEM & caps CTA/SM occupancy): buffer inputs as packed `__shared__ uint32_t`/`int8_t`/`int16_t` + `ue8m7_t`/shift scale (access via `LDS.32`/`LDS.128`, NEVER scalar `LDS.S8`!), or pack IMMA/Ozaki-2 slices directly as `int8_t` with XOR swizzle (`0` bank conflicts). Only retain a static FP32 SMEM tile if mathematically unavoidable AND annotate the declaration (inline or preceding line) with `// OZAKI_FP32_BOUNDARY(reason=tri_solve|ozaki_accum|wy_recurrence, proof=<numeric math/SMEM proof >=20 chars>)`.",
    ),
    "FP_BITCAST_STORAGE_SMUGGLING": (
        "IEEE-754 float bits smuggled into `int32_t*`/`uint32_t*` global buffer or `__shared__ int32_t[]` array",
        "NEVER smuggle float bits into `int32_t*` / `__shared__ int32_t[]` via `__float_as_int` (`0`-diff identical SASS, `4 B/elem`, `0 B` saved, and `64.5x` slower if `atomicCAS` replaces `atomicAdd(float*)`). Either truly compress to `1 B` `int8_t`/`int4` (`4.4-6.5x` DRAM, `5.3x` SMEM occupancy) OR declare honest `float*` / `__shared__ float` with `// FP32_BOUNDARY(reason=residual_fp32|split_partial|atomic_accum|training_state|host_boundary, proof=<numeric >=20 chars>)` / `// OZAKI_FP32_BOUNDARY(...)` (small 1D partials `d_part_ml`/`d_lse`/`d_loss`/`d_atomic_*` and `__shared__ float[<=256]` are already allowed directly).",
    ),
}

_SMEM_FP_DECL_RE = re.compile(
    r"(?P<prefix>(?:\b(?:extern|static|volatile)\s+|alignas\s*\([^)]*\)\s*)*)"
    r"\b__shared__\b\s*"
    r"(?:(?:alignas\s*\([^)]*\)|volatile)\s+)*"
    r"\b(?P<dtype>__half2?|half2?|__nv_bfloat162?|double2?|float[24]?)\b\s+"
    r"(?P<decls>[^;]+);"
)
_SMEM_HALF_CAST_RE = re.compile(
    r"reinterpret_cast\s*<\s*(?!const\b)(__half2?|half2?|__nv_bfloat162?|double2?)\s*\*\s*>\s*\(\s*&?\s*(sm[A-Za-z0-9_]*|sx\b|sh[A-Za-z0-9_]*)"
)


def _split_top_level_commas(text: str) -> list[str]:
    parts: list[str] = []
    cur: list[str] = []
    depth = 0
    for ch in text:
        if ch in "([<":
            depth += 1
        elif ch in ")]>" and depth > 0:
            depth -= 1
        if ch == "," and depth == 0:
            parts.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    if cur:
        parts.append("".join(cur).strip())
    return [p for p in parts if p]


def _extract_bracket_dims(decl: str) -> tuple[str, list[str]]:
    m = re.match(r"^\*?\s*([A-Za-z_][A-Za-z0-9_]*)", decl.strip())
    if not m:
        return "", []
    name = m.group(1)
    rest = decl.strip()[m.end():]
    dims: list[str] = []
    i = 0
    while i < len(rest):
        if rest[i] == "[":
            depth = 1
            j = i + 1
            while j < len(rest) and depth > 0:
                if rest[j] == "[":
                    depth += 1
                elif rest[j] == "]":
                    depth -= 1
                j += 1
            dims.append(rest[i + 1 : j - 1].strip())
            i = j
        else:
            i += 1
    return name, dims


def _estimate_dim_max_int(expr: str) -> int | None:
    s = expr.strip()
    if not s:
        return None
    if re.fullmatch(r"\d+", s):
        return int(s)
    # Handle ternary `cond ? A : B` or simple `A + B` with integer literals
    m_tern = re.fullmatch(r"[^?]+\?\s*(\d+)\s*:\s*(\d+)", s)
    if m_tern:
        return max(int(m_tern.group(1)), int(m_tern.group(2)))
    m_add = re.fullmatch(r"(\d+)\s*\+\s*(\d+)", s)
    if m_add:
        return int(m_add.group(1)) + int(m_add.group(2))
    return None


_SMEM_WARP_REDUCE_NAME_RE = re.compile(
    r"^(?:sm|s)_(?:red|reduce|warp|bv|best|amax|max|min|sum|ss|am)(?:$|_|\d)",
    re.I,
)
_OZAKI_ALLOWED_REASONS = frozenset({"tri_solve", "ozaki_accum", "wy_recurrence"})
_OZAKI_BOUNDARY_TAG_RE = re.compile(r"//[^\n]*\bOZAKI_FP32_BOUNDARY\b")
_FP32_BOUNDARY_ALLOWED_REASONS = frozenset({"residual_fp32", "split_partial", "atomic_accum", "training_state", "host_boundary"})
_FP32_BOUNDARY_TAG_RE = re.compile(r"//[^\n]*\b(?<!OZAKI_)FP32_BOUNDARY\b")
_OZAKI_PLACEHOLDER_PROOF_RE = re.compile(
    r"\b(?:todo|tbd|fixme|placeholder|wip)\b",
    re.I,
)
_BITCAST_PARAM_NAME_RE = re.compile(
    r"\b(?:const\s+)?(?:int32_t|uint32_t|int|unsigned)\s*\*\s*(?:__restrict__\s*)?"
    r"([A-Za-z_][A-Za-z0-9_]*(?:f32_?bits|fp32_?bits|float_?bits|out_bits|in_bits)[A-Za-z0-9_]*)",
    re.I,
)
_BITCAST_STORE_LHS_RE = re.compile(
    r"(?P<lhs>(?:\*\s*reinterpret_cast\s*<[^>]+>\s*\([^)]+\)|[A-Za-z_][A-Za-z0-9_]*(?:\s*\[[^\]]+\])+))\s*=\s*(?P<rhs>[^;]+)"
)
_FLOAT_AS_INT_CALL_RE = re.compile(r"\b__float_as_(?:int|uint)\s*\(")


_BITCAST_TOP_RHS_RE = re.compile(
    r"^(?:(?:static_cast\s*<[^>]+>\s*\()?(?:make_(?:int|uint)[24]\s*\([^;]*?)?|"
    r"[^?;(]*\?\s*(?:static_cast\s*<[^>]+>\s*\()?)__float_as_(?:int|uint)\s*\("
)


def _scan_bitcast_smuggling_line(ln: str) -> list[dict[str, str]]:
    """Detect smuggling IEEE-754 float bits into `int32_t*` / `__shared__ int32_t[]` while allowing register bit-tricks & function args."""
    code = ln.split("//", 1)[0]
    hits: list[dict[str, str]] = []
    for mp in _BITCAST_PARAM_NAME_RE.finditer(code):
        hits.append({"buffer": mp.group(1), "dtype": "int32_t(f32bits)"})
    for ms in _BITCAST_STORE_LHS_RE.finditer(code):
        rhs = ms.group("rhs").strip()
        if not _BITCAST_TOP_RHS_RE.search(rhs):
            continue
        is_raw_smuggle = False
        for mc in _FLOAT_AS_INT_CALL_RE.finditer(rhs):
            # Ignore calls nested inside a normal function (e.g. `foo(__float_as_int(x), y)`)
            pre = rhs[: mc.start()].rstrip()
            if pre and re.search(r"[A-Za-z0-9_]\s*\([^()]*$", pre) and not re.search(r"\b(?:make_(?:int|uint)[24]|static_cast\s*<[^>]+>)\s*\([^()]*$", pre):
                continue
            depth = 0
            end_p = -1
            for j in range(mc.end() - 1, len(rhs)):
                if rhs[j] == "(":
                    depth += 1
                elif rhs[j] == ")":
                    depth -= 1
                    if depth == 0:
                        end_p = j + 1
                        break
            tail = rhs[end_p:].lstrip() if end_p != -1 else ""
            if re.match(r"^(?:>>|<<|&|\^|\|\s*0x|-\s*0x4[bB])", tail):
                continue
            if pre.endswith("(") and re.match(r"^\)\s*(?:>>|<<|&)", tail):
                continue
            is_raw_smuggle = True
            break
        if is_raw_smuggle:
            lhs = ms.group("lhs").strip()
            bname = re.sub(r"\s+", "", lhs)[:48]
            hits.append({"buffer": bname, "dtype": "int32_t(f32bits)"})
    return hits


def _parse_fp32_boundary_annotation(cur_line: str, prev_line: str) -> tuple[bool, dict[str, str] | None, str | None]:
    """Parse and strictly validate `// FP32_BOUNDARY(reason=..., proof=...)` on global `float*` declarations."""
    src_line = cur_line
    m = _FP32_BOUNDARY_TAG_RE.search(cur_line)
    if m is None and prev_line.strip().startswith("//"):
        src_line = prev_line
        m = _FP32_BOUNDARY_TAG_RE.search(prev_line)
    if m is None:
        return False, None, None
    args_str = _extract_balanced_parens(src_line, m.end()) or ""
    if not args_str:
        return True, None, (
            "Bare `FP32_BOUNDARY` rejected: require "
            "`FP32_BOUNDARY(reason=residual_fp32|split_partial|atomic_accum|training_state|host_boundary, proof=<numeric >=20 chars>)`."
        )
    mr = re.search(r"\breason\s*=\s*([A-Za-z0-9_]+)", args_str)
    mp = re.search(r"\bproof\s*=\s*(.+)$", args_str)
    reason = mr.group(1).strip() if mr else ""
    proof = mp.group(1).strip().strip("\"'") if mp else ""
    if reason not in _FP32_BOUNDARY_ALLOWED_REASONS:
        return True, None, (
            f"Invalid `FP32_BOUNDARY` reason `{reason or '<missing>'}` "
            f"(allowed: {', '.join(sorted(_FP32_BOUNDARY_ALLOWED_REASONS))})."
        )
    if len(proof) < 20 or _OZAKI_PLACEHOLDER_PROOF_RE.search(proof) or not re.search(r"\d", proof):
        return True, None, (
            "Invalid `FP32_BOUNDARY` proof: must be >=20 chars, non-placeholder, and cite concrete numeric "
            "BW/precision evidence (e.g. `4B equals int32 Q16 with 0% BW loss and 8.4x faster FFMA`)."
        )
    return True, {"reason": reason, "proof": proof}, None


def _extract_balanced_parens(text: str, start_idx: int) -> str | None:
    """Extract content inside balanced `(...)` starting at `start_idx` (allowing nested math parens like `(I+L)^-1`)."""
    i = start_idx
    while i < len(text) and text[i].isspace():
        i += 1
    if i >= len(text) or text[i] != "(":
        return None
    depth = 0
    for j in range(i, len(text)):
        if text[j] == "(":
            depth += 1
        elif text[j] == ")":
            depth -= 1
            if depth == 0:
                return text[i + 1 : j].strip()
    return None


def _parse_ozaki_fp32_boundary_annotation(cur_line: str, prev_line: str) -> tuple[bool, dict[str, str] | None, str | None]:
    """Parse and strictly validate `// OZAKI_FP32_BOUNDARY(reason=..., proof=...)` on declaration or preceding comment line."""
    src_line = cur_line
    m = _OZAKI_BOUNDARY_TAG_RE.search(cur_line)
    if m is None and prev_line.strip().startswith("//"):
        src_line = prev_line
        m = _OZAKI_BOUNDARY_TAG_RE.search(prev_line)
    if m is None:
        return False, None, None
    args_str = _extract_balanced_parens(src_line, m.end()) or ""
    if not args_str:
        return True, None, (
            "Bare `OZAKI_FP32_BOUNDARY` rejected: require "
            "`OZAKI_FP32_BOUNDARY(reason=tri_solve|ozaki_accum|wy_recurrence, proof=<numeric math/SMEM evidence >=20 chars>)`."
        )
    mr = re.search(r"\breason\s*=\s*([A-Za-z0-9_]+)", args_str)
    mp = re.search(r"\bproof\s*=\s*(.+)$", args_str)
    reason = mr.group(1).strip() if mr else ""
    proof = mp.group(1).strip().strip("\"'") if mp else ""
    if reason not in _OZAKI_ALLOWED_REASONS:
        return True, None, (
            f"Invalid `OZAKI_FP32_BOUNDARY` reason `{reason or '<missing>'}` "
            f"(allowed: {', '.join(sorted(_OZAKI_ALLOWED_REASONS))})."
        )
    if len(proof) < 20 or _OZAKI_PLACEHOLDER_PROOF_RE.search(proof) or not re.search(r"\d", proof):
        return True, None, (
            "Invalid `OZAKI_FP32_BOUNDARY` proof: must be >=20 chars, non-placeholder, and cite concrete numeric "
            "math/SMEM evidence (e.g. `cond=73.9 rel_L2=2.6e-7 <=48KB 2CTA/SM`)."
        )
    return True, {"reason": reason, "proof": proof}, None


def _scan_smem_fp_line(ln: str) -> list[dict[str, Any]]:
    """Detect `__shared__` FP buffers on a source line and classify tile violations vs small scalar/scale scratch."""
    hits: list[dict[str, Any]] = []
    for m in _SMEM_FP_DECL_RE.finditer(ln):
        is_extern = bool(re.search(r"\bextern\b", m.group("prefix") or ""))
        dtype = m.group("dtype")
        is_float_family = dtype in ("float", "float2", "float4")
        elem_w = 4 if dtype == "float4" else (2 if dtype == "float2" else 1)
        for decl in _split_top_level_commas(m.group("decls")):
            name, dims = _extract_bracket_dims(decl)
            if not name:
                continue
            dim_str = "".join(f"[{d}]" for d in dims)
            full_buf = f"{name}{dim_str}"
            if not is_float_family:
                hits.append({
                    "kind": "error",
                    "error_code": "FP_MAT_SMEM_HALF_OR_FP64",
                    "dtype": dtype,
                    "buffer": full_buf,
                })
                continue
            # Float/float2/float4 shared memory: flag dynamic extern, 2D+ tiles (>64 f32 elems), or 1D >= 256 f32 elems / flattened products
            is_warp_reduce = bool(_SMEM_WARP_REDUCE_NAME_RE.search(name))
            all_dim_nums = [int(x) for d in dims for x in re.findall(r"\b\d+\b", d)]
            is_tile_violation = False
            if is_extern or (len(dims) == 1 and dims[0] == ""):
                is_tile_violation = True
            elif len(dims) >= 2:
                vals = [_estimate_dim_max_int(d) for d in dims]
                if all(v is not None for v in vals):
                    prod = elem_w
                    for v in vals:
                        prod *= int(v)  # type: ignore[arg-type]
                    is_tile_violation = prod > 64
                elif is_warp_reduce and (not all_dim_nums or max(all_dim_nums) <= 32):
                    is_tile_violation = False
                else:
                    is_tile_violation = True
            elif len(dims) == 1:
                est = _estimate_dim_max_int(dims[0])
                if est is not None:
                    is_tile_violation = (est * elem_w) >= 256
                elif is_warp_reduce and (not all_dim_nums or max(all_dim_nums) <= 32):
                    is_tile_violation = False
                else:
                    if "*" in dims[0] or any((n * elem_w) >= 256 for n in all_dim_nums):
                        is_tile_violation = True
            hits.append({
                "kind": "error" if is_tile_violation else "scratch",
                "error_code": "FP_MAT_SMEM_FLOAT_TILE" if is_tile_violation else None,
                "dtype": dtype,
                "buffer": full_buf,
                "is_extern": is_extern,
            })
    for m in _SMEM_HALF_CAST_RE.finditer(ln):
        hits.append({
            "kind": "error",
            "error_code": "FP_MAT_SMEM_HALF_OR_FP64",
            "dtype": m.group(1),
            "buffer": f"cast({m.group(2)})",
        })
    return hits

_READONLY_SCALE_NAME_RE = re.compile(
    r"(?:^d_|_)(?:scale|scales|inv_scale|sign|signs|norm_w|rms_w|weight_s|alpha|beta|a_log|dt_bias|"
    r"rope_cos|rope_sin|freqs|sin_tab|cos_tab|s_inv|"
    r"part_ml|partial|partials|split_?k|split_?kv|lse|loss|grad_norm|lr|atomic|acc_f32|router_w|router_prob|gate_w)(?:$|_|\d)",
    re.I,
)


def _classify_fp_materialization(buf_name: str, snippet: str) -> tuple[str, str, str]:
    rules = (
        (r"d_h\b|d_res|resid|hidden", "FP_MAT_RESIDUAL"),
        (r"logit|prob|vocab|lm_head|d_head|softmax|topk_val|lse", "FP_MAT_LOGITS_HEAD"),
        (r"kv|d_k\b|d_v\b|k_cache|v_cache|state|gdn|ssm|conv_s|recur", "FP_MAT_KV_OR_STATE"),
        (r"gate|d_up|ffn|mlp|qkv|d_o\b|d_out|fp16out|ep_half|gemm|proj|d_y\b|d_c\b", "FP_MAT_GEMM_EPILOGUE"),
        (r"norm|rms|fwht|had|rope|rot|act|d_x\b|d_q\b|silu|swiglu", "FP_MAT_NORM_ACTIVATION"),
    )
    bn = buf_name.lower()
    code = None
    # Match buffer name first so multi-parameter kernel signatures classify each buffer accurately
    for pat, c in rules:
        if re.search(pat, bn):
            code = c
            break
    if code is None:
        sn = snippet.lower()
        for pat, c in rules:
            if re.search(pat, sn):
                code = c
                break
    if code is None:
        code = "FP_MAT_INTERMEDIATE_GENERIC"
    desc, fix = _FP_MAT_REMEDIATION[code]
    return code, desc, fix


_SASS_INST_RE = re.compile(r"/\*([0-9a-fA-F]+)\*/\s+(@!?U?P\d+\s+)?([A-Z][A-Z0-9_.]*)\s*(.*?);")
_SASS_REG_RE = re.compile(r"\b(U?R\d+)\b")
_SASS_MEM_ADDR64_RE = re.compile(r"\[(U?R\d+)\.64\b")
_SASS_HEX_TGT_RE = re.compile(r"\b0x([0-9a-fA-F]+)\b")
_SASS_MEM64_OPS = frozenset({"LDG", "STG", "LDGSTS", "ATOMG", "ATOM", "RED", "PRFETCH", "CCTL", "LD", "ST"})
_SASS_ADDR_PROP_OPS = frozenset({
    "IMAD", "IADD3", "IADD", "LEA", "SHF", "MOV", "SEL",
    "ULDC", "UIMAD", "UIADD3", "ULEA", "USHF", "UMOV",
})
_SASS_NO_DST_MEM_OPS = frozenset({"STG", "ST", "RED", "PRFETCH", "CCTL", "LDGSTS", "STS", "STL"})
_SASS_FFMA_BASES = {"FFMA", "FMUL", "FADD"}
_SASS_FP_ALU_BASES = {"FMNMX", "FSETP", "FSEL"}
_SASS_INT32_BASES = {"IADD3", "IMAD", "LOP3", "PRMT", "SHF", "SHL", "SHR", "BFE", "BFI", "ISETP", "ISEL", "POPC", "LEA", "FLO", "IMNMX"}
_SASS_CONV_BASES = {"I2FP", "F2IP", "I2F", "F2I", "F2F"}
_SASS_TC_INT_BASES = {"IMMA", "BMMA", "IDP", "IDP4A"}
_SASS_FP16_64_BASES = {"HFMA2", "HMUL2", "HADD2", "HMMA", "DFMA", "DMUL", "DADD"}


def _sass_reg_span(r0: str, count: int) -> set[str]:
    if r0.startswith("UR"):
        n = int(r0[2:])
        return {f"UR{n + k}" for k in range(count)}
    if r0.startswith("R"):
        n = int(r0[1:])
        return {f"R{n + k}" for k in range(count)}
    return {r0}


def _sass_dst_width(op_full: str, base: str) -> int:
    if ".128" in op_full or ".M88.4" in op_full or ".MT88.4" in op_full:
        return 4
    if ".WIDE" in op_full or ".64" in op_full or ".M88.2" in op_full or ".MT88.2" in op_full:
        return 2
    if base in ("IMMA", "HMMA", "BMMA", "QMMA"):
        return 4
    return 1


def _sass_parse_def_uses(op_full: str, base: str, ops_str: str) -> tuple[set[str], set[str], set[str]]:
    """Extract (dst_regs, addr64_regs, src_regs) from one SASS instruction."""
    addr_regs: set[str] = set()
    for m in _SASS_MEM_ADDR64_RE.finditer(ops_str):
        addr_regs |= _sass_reg_span(m.group(1), 2)
    parts = [p.strip() for p in ops_str.split(",") if p.strip()]
    dst_regs: set[str] = set()
    src_regs: set[str] = set()
    if base in _SASS_NO_DST_MEM_OPS:
        for p in parts:
            if "[" not in p:
                src_regs.update(_SASS_REG_RE.findall(p))
    elif parts:
        d = _SASS_REG_RE.findall(parts[0])
        if d and "[" not in parts[0]:
            dst_regs |= _sass_reg_span(d[0], _sass_dst_width(op_full, base))
            start_i = 1
        else:
            start_i = 0
        for p in parts[start_i:]:
            if "[" not in p:
                src_regs.update(_SASS_REG_RE.findall(p))
    return dst_regs, addr_regs, src_regs


def _sass_compute_addr64_live_out(
    parsed_insts: list[tuple[int, str, str, str, list[str], str, set[str], set[str], set[str]]],
) -> list[set[str]]:
    """CFG backward liveness for registers that feed 64-bit global memory `[R*.64]` addresses.

    Follows loop back-edges via `BRA 0x<pc>` targets and stops at unconditional `EXIT`/`RET`,
    distinguishing 64-bit pointer offset chains (`IMAD.WIDE` + `LEA`/`LEA.HI.X`/`IADD3`/`IMAD.X`
    -> `[R*.64]` in `LDG`/`STG`/`LDGSTS`/`ATOMG`/`RED`) from scalar 64-bit arithmetic (`int64_t`
    Q31 scaling, `int64_t` accumulators, `/3` magic multiplies).
    """
    n = len(parsed_insts)
    if n == 0:
        return []
    pc_to_idx = {inst[0]: i for i, inst in enumerate(parsed_insts)}
    succs: list[list[int]] = [[] for _ in range(n)]
    for i, (_pc, pred, _op_full, base, _parts_op, ops_str, _dsts, _addrs, _srcs) in enumerate(parsed_insts):
        if base in ("EXIT", "RET") and not pred:
            continue
        if base == "BRA":
            tm = _SASS_HEX_TGT_RE.search(ops_str)
            if tm:
                tpc = int(tm.group(1), 16)
                if tpc in pc_to_idx:
                    succs[i].append(pc_to_idx[tpc])
            if pred and i + 1 < n:
                succs[i].append(i + 1)
        elif i + 1 < n:
            succs[i].append(i + 1)

    live_in: list[set[str]] = [set() for _ in range(n)]
    live_out: list[set[str]] = [set() for _ in range(n)]
    for _ in range(24):
        changed = False
        for i in range(n - 1, -1, -1):
            out_s: set[str] = set()
            for s in succs[i]:
                out_s |= live_in[s]
            _pc, pred, _op_full, base, _parts_op, _ops_str, dsts, addrs, srcs = parsed_insts[i]
            in_s = set(out_s)
            hit = bool(dsts & out_s)
            if not pred:
                in_s -= dsts
            if hit and base in _SASS_ADDR_PROP_OPS:
                in_s |= srcs
            if base in _SASS_MEM64_OPS:
                in_s |= addrs
            if in_s != live_in[i] or out_s != live_out[i]:
                live_in[i] = in_s
                live_out[i] = out_s
                changed = True
        if not changed:
            break
    return live_out


def _audit_sass_pipe_cycles(binary_path: Path, cuobj: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Count per-kernel SASS pipe ops, MUFU sub-opcodes, scalar F2I/I2F (8.0c VQ_MUFU), byte-wide SMEM LDS.S8/U8/STS.U8, & calibrated cycle budget (FFMA/FADD=1.0, FMNMX/INT32/IMAD/I2FP=2.0, IMAD.WIDE/HI=4.0, F2I/I2F/MUFU=8.0)."""
    res = subprocess.run([cuobj, "-sass", str(binary_path)], capture_output=True, text=True)
    if res.returncode != 0:
        return [], [], [], []
    rows: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []
    mufu_warnings: list[dict[str, Any]] = []
    smem_bw_warnings: list[dict[str, Any]] = []
    for block in re.split(r"Function\s*:\s*", res.stdout)[1:]:
        lines = block.splitlines()
        if not lines:
            continue
        sym = lines[0].strip()
        tot = ffma = fp_alu = int32 = imad_arith_wh = imad_ptr = conv_packed = scalar_f2i_i2f = mufu = tc_int = fp16_64 = bars = 0
        lds_byte = sts_byte = 0
        mufu_sub: dict[str, int] = {"RCP": 0, "RSQ": 0, "EX2": 0, "LG2": 0, "TANH": 0, "TRIG": 0}
        parsed_insts: list[tuple[int, str, str, str, list[str], str, set[str], set[str], set[str]]] = []
        has_imad_wide_or_x = False
        for ln in lines[1:]:
            m = _SASS_INST_RE.search(ln)
            if not m:
                continue
            pc = int(m.group(1), 16)
            pred = (m.group(2) or "").strip()
            op_full = m.group(3)
            operands = m.group(4)
            parts_op = op_full.split(".")
            base = parts_op[0]
            if base == "IMAD" and (".WIDE" in op_full or ".X" in op_full):
                has_imad_wide_or_x = True
            dsts, addrs, srcs = _sass_parse_def_uses(op_full, base, operands)
            parsed_insts.append((pc, pred, op_full, base, parts_op, operands, dsts, addrs, srcs))
        if not parsed_insts:
            continue
        addr_live_out = _sass_compute_addr64_live_out(parsed_insts) if has_imad_wide_or_x else []
        for idx, (_pc, _pred, op_full, base, parts_op, operands, dsts, _addrs, _srcs) in enumerate(parsed_insts):
            tot += 1
            if base == "LDS" and any(tok in ("U8", "S8", "8") for tok in parts_op[1:]):
                lds_byte += 1
            elif base == "STS" and any(tok in ("U8", "S8", "8") for tok in parts_op[1:]):
                sts_byte += 1
            if base == "IMAD" and ".HI" in op_full:
                imad_arith_wh += 1
            elif base == "IMAD" and ".WIDE" in op_full:
                parts = [p.strip() for p in operands.split(",")]
                feeds_ptr64 = bool(dsts & addr_live_out[idx]) if addr_live_out else False
                if (len(parts) >= 4 and parts[-1].startswith("c[")) or feeds_ptr64:
                    imad_ptr += 1
                else:
                    imad_arith_wh += 1
            elif base == "IMAD" and ".X" in op_full:
                parts = [p.strip() for p in operands.split(",")]
                feeds_ptr64 = bool(dsts & addr_live_out[idx]) if addr_live_out else False
                is_trivial_carry = len(parts) >= 3 and (parts[1] == "RZ" or parts[2] in ("RZ", "0x1", "1"))
                if feeds_ptr64:
                    imad_ptr += 1
                elif is_trivial_carry:
                    int32 += 1
                else:
                    imad_arith_wh += 1
            elif base in _SASS_FFMA_BASES:
                ffma += 1
            elif base in _SASS_FP_ALU_BASES:
                fp_alu += 1
            elif base in _SASS_INT32_BASES:
                int32 += 1
            elif base in _SASS_CONV_BASES:
                if base in ("F2I", "I2F"):
                    scalar_f2i_i2f += 1
                else:
                    conv_packed += 1
            elif base == "MUFU":
                mufu += 1
                sub = parts_op[1] if len(parts_op) > 1 else ""
                if sub in ("RCP", "RSQ", "EX2", "LG2", "TANH"):
                    mufu_sub[sub] += 1
                elif sub in ("SIN", "COS"):
                    mufu_sub["TRIG"] += 1
            elif base in _SASS_TC_INT_BASES:
                tc_int += 1
            elif base in _SASS_FP16_64_BASES:
                fp16_64 += 1
            elif base == "BAR" and ".SYNC" in op_full:
                bars += 1
        if tot == 0:
            continue
        conv = conv_packed + scalar_f2i_i2f
        ffma_cyc = 1.0 * ffma
        int32_cyc = 2.0 * (int32 + fp_alu)
        imad_wh_cyc = 4.0 * imad_arith_wh
        imad_ptr_cyc = 4.0 * imad_ptr
        conv_cyc = 2.0 * conv_packed + 8.0 * scalar_f2i_i2f
        mufu_cyc = 8.0 * mufu
        est_arith_cyc = ffma_cyc + int32_cyc + imad_wh_cyc + conv_cyc + mufu_cyc
        est_cyc = est_arith_cyc + imad_ptr_cyc
        wh_share = round(100.0 * imad_wh_cyc / est_arith_cyc, 1) if est_arith_cyc > 0 else 0.0
        mufu_share = round(100.0 * mufu_cyc / est_arith_cyc, 1) if est_arith_cyc > 0 else 0.0
        rec = {
            "symbol": sym,
            "total_insts": tot,
            "ffma_ops": ffma,
            "fp_alu_ops": fp_alu,
            "int32_ops": int32,
            "imad_wide_hi_ops": imad_arith_wh,
            "imad_ptr_ops": imad_ptr,
            "conv_ops": conv,
            "scalar_f2i_i2f_ops": scalar_f2i_i2f,
            "lds_byte_ops": lds_byte,
            "sts_byte_ops": sts_byte,
            "mufu_ops": mufu,
            "mufu_breakdown": {k: v for k, v in mufu_sub.items() if v > 0},
            "mufu_share_pct": mufu_share,
            "tc_int_ops": tc_int,
            "fp16_64_ops": fp16_64,
            "bar_sync_ops": bars,
            "imad_wide_hi_cycles": round(imad_wh_cyc, 1),
            "est_arith_cycles": round(est_arith_cyc, 1),
            "est_pipe_cycles": round(est_cyc, 1),
            "imad_wide_hi_share_pct": wh_share,
        }
        rows.append(rec)
        if lds_byte > 0 or sts_byte > 0:
            smem_bw_warnings.append({
                "symbol": sym,
                "lds_byte_ops": lds_byte,
                "sts_byte_ops": sts_byte,
                "advice": (
                    "Byte-wide SMEM `LDS.S8`/`LDS.U8`/`STS.U8` cuts SMEM BW 4x and triggers bank conflicts on sub-word strides (BAN-11). "
                    "Pack 4x int8 into `uint32_t` (`LDS.32` + `PRMT`/`__dp4a`) or 16x int8 into `uint4`/`LDSM.x4` (`LDS.128`) with XOR swizzle (`swizzle_64b_xor`/`swizzle_128b_xor`) or `+4B`/`+16B` pad."
                ),
            })
        if (imad_arith_wh >= 3 and wh_share >= 10.0) or (imad_arith_wh >= 25 and wh_share >= 5.0):
            warnings.append({
                "symbol": sym,
                "imad_wide_hi_ops": imad_arith_wh,
                "imad_wide_hi_cycles": round(imad_wh_cyc, 1),
                "ffma_ops": ffma,
                "imad_wide_hi_share_pct": wh_share,
                "advice": (
                    "Arithmetic IMAD.WIDE/IMAD.HI costs 4.0 cyc/warp (half-rate INT pipe + reg-pair pressure) vs 1.0 cyc/warp for native FFMA on sm_86/sm_89/sm_120. "
                    "Keep global/SMEM buffers & IMMA/dp4a loops Pure-INT, replace constant `/3` with `(x*171)>>9` (32-bit IMAD+SHF), "
                    "and keep 1D in-register scalar scaling in native FFMA unless Δcycles = 1.0*ΔFFMA + 2.0*ΔINT32 + 4.0*ΔIMAD.WIDE/HI + 2.0*ΔI2F/F2I < 0."
                ),
            })
        is_ex2_rcp_pair = mufu_sub["EX2"] > 0 and mufu_sub["RCP"] > 0
        non_tanh_mufu = mufu_sub["EX2"] + mufu_sub["RCP"] + mufu_sub["RSQ"]
        if is_ex2_rcp_pair or (mufu >= 4 and mufu_share >= 15.0) or (mufu >= 2 and scalar_f2i_i2f > 0):
            is_high_mufu = (
                is_ex2_rcp_pair
                or non_tanh_mufu >= 8
                or (mufu >= 8 and mufu_share >= 15.0)
                or (mufu >= 4 and scalar_f2i_i2f >= 32)
            )
            hints: list[str] = []
            if is_ex2_rcp_pair:
                hints.append("SiLU/sigmoid EX2+RCP -> single tanh.approx.f32 (+86.8% on sm_89)")
            if mufu_sub["RCP"] > 0:
                hints.append("MUFU.RCP -> 0x7EF311C2u - __float_as_uint(x) + 2/3 NR FFMA (50/50 split: +46.7% on sm_89)")
            if mufu_sub["RSQ"] > 0:
                hints.append("MUFU.RSQ (ILP>=4) -> 0x5F375A86u - (u>>1) + 2 NR FFMA (75/25 split: +23.1% on sm_89)")
            if mufu_sub["EX2"] > 0:
                hints.append("MUFU.EX2 -> Cody-Waite 0x4B400000 Horner-3 FFMA (50/50 split: +46.3%, 0 F2I)")
            if scalar_f2i_i2f > 0:
                hints.append(f"{scalar_f2i_i2f}x scalar F2I/I2F collides with MUFU on VQ_MUFU -> use F2IP/I2FP or magic-bias FADD 12582912.0f")
            if not hints:
                hints.append("Check SFU/MUFU density (8 cyc/warp on mio_pipe); offload saturated RCP/RSQ/EX2 to FFMA (1 cyc/warp).")
            mufu_warnings.append({
                "symbol": sym,
                "severity": "HIGH" if is_high_mufu else "MEDIUM",
                "mufu_ops": mufu,
                "mufu_cycles": round(mufu_cyc, 1),
                "mufu_share_pct": mufu_share,
                "mufu_breakdown": {k: v for k, v in mufu_sub.items() if v > 0},
                "scalar_f2i_i2f_ops": scalar_f2i_i2f,
                "advice": "; ".join(hints),
            })
    rows.sort(key=lambda r: (-r["imad_wide_hi_cycles"], -r["est_pipe_cycles"]))
    warnings.sort(key=lambda w: -w["imad_wide_hi_cycles"])
    mufu_warnings.sort(key=lambda w: (0 if w.get("severity") == "HIGH" else 1, -w["mufu_cycles"], -w["scalar_f2i_i2f_ops"]))
    smem_bw_warnings.sort(key=lambda w: -(w["lds_byte_ops"] + w["sts_byte_ops"]))
    return rows, warnings, mufu_warnings, smem_bw_warnings


def _is_test_cuda_file(path: Path) -> bool:
    name = path.name.lower()
    return (
        name.startswith(("test_", "bench_"))
        or name.endswith(("_test.cu", "_tests.cu", "_bench.cu", "_test.cuh"))
        or "tests" in [part.lower() for part in path.parts]
    )


def audit_binary_and_sources(
    binary_path: Path | None = None,
    src_dir: Path | list[Path] | None = None,
    ban_regex: str | None = None,
) -> dict[str, Any]:
    src_paths: list[Path] = []
    if isinstance(src_dir, list):
        src_paths = [Path(p) for p in src_dir]
    elif src_dir is not None:
        src_paths = [Path(src_dir)]
    out: dict[str, Any] = {
        "kind": "audit",
        "generated_at": time.time(),
        "binary": str(binary_path) if binary_path else None,
        "src_dir": (", ".join(str(p) for p in src_paths) if len(src_paths) > 1 else (str(src_paths[0]) if src_paths else None)),
        "src_paths": [],
        "skipped_test_harness_files": [],
        "binary_kernels": [],
        "binary_spills": [],
        "sass_pipe_audit": [],
        "imad_wide_hi_warnings": [],
        "mufu_offload_warnings": [],
        "smem_byte_wide_warnings": [],
        "source_fp_buffers": [],
        "source_smem_fp_scratch": [],
        "verified_ozaki_fp32_boundaries": [],
        "verified_fp32_boundaries": [],
        "fp_materialization_errors": [],
        "source_ban_hits": [],
        "dead_global_kernels": [],
        "host_polling_loops": [],
    }

    if binary_path:
        cuobj = find_nvidia_bin("cuobjdump")
        res = subprocess.run([cuobj, "--dump-resource-usage", str(binary_path)], capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"cuobjdump failed: {(res.stderr or res.stdout).strip()}")
        cur_func = None
        for ln in res.stdout.splitlines():
            m_fn = re.search(r"Function\s+(\S+):", ln)
            if m_fn:
                cur_func = m_fn.group(1)
                continue
            if cur_func and "REG:" in ln:
                kv = dict(re.findall(r"([A-Z0-9\[\]]+):(\d+)", ln))
                rec = {
                    "symbol": cur_func,
                    "reg": int(kv.get("REG", 0)),
                    "stack": int(kv.get("STACK", 0)),
                    "local": int(kv.get("LOCAL", 0)),
                    "shared": int(kv.get("SHARED", 0)),
                }
                out["binary_kernels"].append(rec)
                if rec["stack"] > 0 or rec["local"] > 0:
                    out["binary_spills"].append(rec)
                cur_func = None
        sass_rows, imad_warns, mufu_warns, smem_bw_warns = _audit_sass_pipe_cycles(binary_path, cuobj)
        from gpu_diag_lib.ptxas_tool import _demangle_symbols
        all_syms = [r["symbol"] for r in sass_rows] + [s["symbol"] for s in out["binary_spills"]]
        dmap = _demangle_symbols(all_syms)
        for lst in (sass_rows, imad_warns, mufu_warns, smem_bw_warns, out["binary_spills"]):
            for item in lst:
                item["display_name"] = dmap.get(item["symbol"], item["symbol"])
        out["sass_pipe_audit"] = sass_rows
        out["imad_wide_hi_warnings"] = imad_warns
        out["mufu_offload_warnings"] = mufu_warns
        out["smem_byte_wide_warnings"] = smem_bw_warns

    if src_paths:
        files_seen: set[Path] = set()
        files: list[Path] = []
        base_dirs: dict[Path, Path] = {}
        extra_caller_dirs: set[Path] = set()
        for sp in src_paths:
            if not sp.exists():
                raise RuntimeError(f"`--src-dir` path not found: `{sp}`")
            if sp.is_file():
                rp = sp.resolve()
                if rp not in files_seen:
                    files_seen.add(rp)
                    files.append(sp)
                    base_dirs[sp] = sp.parent
                if sp.suffix in (".cuh", ".hpp", ".h"):
                    extra_caller_dirs.add(sp.parent)
                for anc in (sp.parent, *sp.parents):
                    if anc.name in ("src", "csrc"):
                        extra_caller_dirs.add(anc)
                        extra_caller_dirs.add(anc.parent)
                        break
            else:
                if sp.name in ("src", "csrc"):
                    extra_caller_dirs.add(sp.parent)
                for p in sorted(sp.rglob("*")):
                    if p.is_file() and p.suffix in (".cu", ".cuh", ".hpp", ".h"):
                        rp = p.resolve()
                        if rp not in files_seen:
                            files_seen.add(rp)
                            files.append(p)
                            base_dirs[p] = sp
        all_texts: dict[Path, str] = {}
        for f in files:
            all_texts[f] = f.read_text(encoding="utf-8", errors="replace")
        has_prod_files = any(not _is_test_cuda_file(f) for f in files)
        prod_files: list[Path] = []
        for f in files:
            if has_prod_files and _is_test_cuda_file(f):
                out["skipped_test_harness_files"].append(str(f.relative_to(base_dirs[f])))
            else:
                prod_files.append(f)
                out["src_paths"].append(str(f.resolve()))
        corpus_chunks = list(all_texts.values())
        extra_cu_loaded = 0
        for cdir in sorted(extra_caller_dirs):
            if not cdir.is_dir():
                continue
            for p in sorted(cdir.glob("*.cu")):
                rp = p.resolve()
                if rp not in files_seen:
                    files_seen.add(rp)
                    extra_cu_loaded += 1
                    corpus_chunks.append(p.read_text(encoding="utf-8", errors="replace"))
        corpus = "\n".join(corpus_chunks)

        fp_buf_re = re.compile(r"(?<!const\s)\b(__half|half|float)\s*\*\s*(?:__restrict__\s*)?(d_[A-Za-z0-9_]+)")
        fp_malloc_re = re.compile(r"cudaMalloc\s*\(\s*&?\s*([A-Za-z0-9_.\->]+)\s*,[^;\n]*sizeof\s*\(\s*(__half|half|float)\s*\)")
        global_def_re = re.compile(r"__global__[^{;]*?\bvoid\s+([A-Za-z_][A-Za-z0-9_]*)\s*(?:<|\()")
        host_poll_re = re.compile(r"\b(?:usleep|nanosleep|sleep_for|sched_yield|this_thread::yield)\s*\(")
        ban_re = re.compile(ban_regex) if ban_regex else None

        seen_fp: set[tuple[str, str]] = set()
        verified_fp32_names: set[tuple[str, str]] = set()
        defined_globals: list[tuple[str, str, int]] = []
        check_dead_globals = (
            any(sp.is_dir() for sp in src_paths)
            or any(f.suffix in (".cu", ".cpp") for f in files)
            or extra_cu_loaded > 0
        )

        for f in prod_files:
            txt = all_texts[f]
            rel = str(f.relative_to(base_dirs[f]))
            prev_ln = ""
            for idx, ln in enumerate(txt.splitlines(), 1):
                stripped = ln.strip()
                if stripped.startswith("//"):
                    prev_ln = ln
                    continue
                for m in fp_buf_re.finditer(ln):
                    dtype, bname = m.group(1), m.group(2)
                    key = (rel, bname)
                    if key not in seen_fp:
                        seen_fp.add(key)
                        out["source_fp_buffers"].append({"file": rel, "line": idx, "buffer": bname, "dtype": dtype, "snippet": stripped[:140]})
                        if not _READONLY_SCALE_NAME_RE.search(bname):
                            has_f32_tag, parsed_f32, f32_err = _parse_fp32_boundary_annotation(ln, prev_ln)
                            if dtype == "float" and (parsed_f32 is not None or (rel, bname) in verified_fp32_names):
                                if parsed_f32 is not None:
                                    verified_fp32_names.add((rel, bname))
                                    out["verified_fp32_boundaries"].append({
                                        "file": rel,
                                        "line": idx,
                                        "buffer": bname,
                                        "dtype": dtype,
                                        "reason": parsed_f32["reason"],
                                        "proof": parsed_f32["proof"],
                                        "snippet": stripped[:140],
                                    })
                                continue
                            code, desc, fix = _classify_fp_materialization(bname, stripped)
                            if has_f32_tag:
                                if dtype != "float":
                                    desc = f"{desc} (`FP32_BOUNDARY` is forbidden on half/bf16/double; use int8/int4 or honest float*)"
                                elif f32_err:
                                    desc = f"{desc} ({f32_err})"
                            out["fp_materialization_errors"].append({
                                "error_code": code,
                                "file": rel,
                                "line": idx,
                                "buffer": bname,
                                "dtype": dtype,
                                "description": desc,
                                "math_int_fix": fix,
                                "snippet": stripped[:140],
                            })
                for smg in _scan_bitcast_smuggling_line(ln):
                    key = (rel, f"bitcast:{idx}:{smg['buffer']}")
                    if key not in seen_fp:
                        seen_fp.add(key)
                        desc, fix = _FP_MAT_REMEDIATION["FP_BITCAST_STORAGE_SMUGGLING"]
                        out["fp_materialization_errors"].append({
                            "error_code": "FP_BITCAST_STORAGE_SMUGGLING",
                            "file": rel,
                            "line": idx,
                            "buffer": smg["buffer"],
                            "dtype": smg["dtype"],
                            "description": desc,
                            "math_int_fix": fix,
                            "snippet": stripped[:140],
                        })
                for m in fp_malloc_re.finditer(ln):
                    bname, dtype = m.group(1), m.group(2)
                    leaf_name = re.split(r"[.\->]+", bname)[-1]
                    key = (rel, f"malloc:{bname}")
                    if key not in seen_fp and not _READONLY_SCALE_NAME_RE.search(bname):
                        seen_fp.add(key)
                        has_f32_tag, parsed_f32, f32_err = _parse_fp32_boundary_annotation(ln, prev_ln)
                        if dtype == "float" and (parsed_f32 is not None or (rel, leaf_name) in verified_fp32_names):
                            if parsed_f32 is not None:
                                verified_fp32_names.add((rel, leaf_name))
                                out["verified_fp32_boundaries"].append({
                                    "file": rel,
                                    "line": idx,
                                    "buffer": f"malloc:{bname}",
                                    "dtype": dtype,
                                    "reason": parsed_f32["reason"],
                                    "proof": parsed_f32["proof"],
                                    "snippet": stripped[:140],
                                })
                                # Clear matching pointer-decl error for the same verified float buffer in this file
                                out["fp_materialization_errors"] = [
                                    e for e in out["fp_materialization_errors"]
                                    if not (
                                        e.get("file") == rel
                                        and e.get("buffer") == leaf_name
                                        and e.get("dtype") == "float"
                                        and e.get("storage") != "shared"
                                    )
                                ]
                            continue
                        code, desc, fix = _classify_fp_materialization(bname, stripped)
                        if has_f32_tag:
                            if dtype != "float":
                                desc = f"{desc} (`FP32_BOUNDARY` is forbidden on half/bf16/double; use int8/int4 or honest float*)"
                            elif f32_err:
                                desc = f"{desc} ({f32_err})"
                        out["fp_materialization_errors"].append({
                            "error_code": code,
                            "file": rel,
                            "line": idx,
                            "buffer": bname,
                            "dtype": dtype,
                            "description": f"{desc} (cudaMalloc sizeof({dtype}))",
                            "math_int_fix": fix,
                            "snippet": stripped[:140],
                        })
                for sm_hit in _scan_smem_fp_line(ln):
                    key = (rel, f"smem:{sm_hit['buffer']}")
                    if key in seen_fp:
                        continue
                    seen_fp.add(key)
                    if sm_hit["kind"] == "error":
                        code = str(sm_hit["error_code"])
                        desc, fix = _FP_MAT_REMEDIATION[code]
                        has_tag, parsed_oz, oz_err = _parse_ozaki_fp32_boundary_annotation(ln, prev_ln)
                        if code == "FP_MAT_SMEM_FLOAT_TILE" and not sm_hit.get("is_extern") and parsed_oz is not None:
                            out["verified_ozaki_fp32_boundaries"].append({
                                "file": rel,
                                "line": idx,
                                "buffer": sm_hit["buffer"],
                                "dtype": sm_hit["dtype"],
                                "reason": parsed_oz["reason"],
                                "proof": parsed_oz["proof"],
                                "snippet": stripped[:140],
                            })
                            continue
                        if has_tag:
                            if code != "FP_MAT_SMEM_FLOAT_TILE" or sm_hit.get("is_extern"):
                                desc = f"{desc} (`OZAKI_FP32_BOUNDARY` is forbidden on half/bf16/fp64 or unbounded extern __shared__ float)"
                            elif oz_err:
                                desc = f"{desc} ({oz_err})"
                        out["fp_materialization_errors"].append({
                            "error_code": code,
                            "storage": "shared",
                            "file": rel,
                            "line": idx,
                            "buffer": sm_hit["buffer"],
                            "dtype": sm_hit["dtype"],
                            "description": desc,
                            "math_int_fix": fix,
                            "snippet": stripped[:140],
                        })
                    else:
                        out["source_smem_fp_scratch"].append({
                            "file": rel,
                            "line": idx,
                            "buffer": sm_hit["buffer"],
                            "dtype": sm_hit["dtype"],
                            "snippet": stripped[:140],
                        })
                if ban_re and ban_re.search(ln):
                    out["source_ban_hits"].append({"file": rel, "line": idx, "snippet": stripped[:140]})
                if host_poll_re.search(ln):
                    out["host_polling_loops"].append({"file": rel, "line": idx, "snippet": stripped[:140]})
                prev_ln = ln
            if check_dead_globals:
                for m in global_def_re.finditer(txt):
                    kname = m.group(1)
                    line_no = txt.count("\n", 0, m.start()) + 1
                    defined_globals.append((kname, rel, line_no))

        for kname, rel, line_no in defined_globals:
            # Count distinct word occurrences across entire src_dir; <= 1 means defined but never launched/referenced
            hits = len(re.findall(rf"\b{re.escape(kname)}\b", corpus))
            if hits <= 1:
                out["dead_global_kernels"].append({"kernel": kname, "file": rel, "line": line_no})

    pure_int_ok = (
        len(out["fp_materialization_errors"]) == 0
        and len(out["binary_spills"]) == 0
        and len(out["source_ban_hits"]) == 0
    )
    out["pure_int_gate_passed"] = pure_int_ok
    out["summary"] = {
        "pure_int_gate_passed": pure_int_ok,
        "binary_kernel_count": len(out["binary_kernels"]),
        "binary_spill_count": len(out["binary_spills"]),
        "max_reg": max((k["reg"] for k in out["binary_kernels"]), default=0),
        "fp_materialization_error_count": len(out["fp_materialization_errors"]),
        "smem_fp_tile_error_count": sum(1 for e in out["fp_materialization_errors"] if e.get("storage") == "shared"),
        "smem_fp_scratch_count": len(out["source_smem_fp_scratch"]),
        "ozaki_fp32_boundary_count": len(out["verified_ozaki_fp32_boundaries"]),
        "fp32_boundary_count": len(out["verified_fp32_boundaries"]),
        "fp_buffer_count": len(out["source_fp_buffers"]),
        "ban_hit_count": len(out["source_ban_hits"]),
        "dead_global_kernel_count": len(out["dead_global_kernels"]),
        "host_polling_count": len(out["host_polling_loops"]),
        "imad_wide_hi_warning_count": len(out["imad_wide_hi_warnings"]),
        "mufu_offload_warning_count": len(out["mufu_offload_warnings"]),
        "mufu_offload_high_count": sum(1 for w in out["mufu_offload_warnings"] if w.get("severity") == "HIGH"),
        "smem_byte_wide_warning_count": len(out["smem_byte_wide_warnings"]),
        "warning_count": len(out["imad_wide_hi_warnings"]) + len(out["mufu_offload_warnings"]) + len(out["smem_byte_wide_warnings"]),
    }
    return out


# ---------------------------------------------------------------------------
# Subcommand 4 & 5: Exhaustive Finding Manifest (F001..F0NN) + 100% Coverage Gate
# ---------------------------------------------------------------------------

def build_manifest(
    nsys_data: dict[str, Any] | None = None,
    ncu_data: dict[str, Any] | None = None,
    audit_data: dict[str, Any] | None = None,
    min_kernel_pct: float = 1.5,
    min_gap_ms: float = 1.0,
    group_similar: bool = True,
    source_report_paths: dict[str, Path | None] | None = None,
) -> dict[str, Any]:
    findings: list[dict[str, Any]] = []

    def add(category: str, severity: str, impact_ms: float, title: str, evidence: dict[str, Any]) -> None:
        findings.append({
            "id": "",
            "category": category,
            "severity": severity,
            "impact_ms": round(impact_ms, 3),
            "title": title,
            "evidence": evidence,
        })

    if nsys_data:
        s = nsys_data["summary"]
        aut = nsys_data.get("gpu_autonomy") or {}
        if aut and not aut.get("autonomous_pass", True):
            add(
                "NSYS_GPU_AUTONOMY",
                "HIGH",
                s["gpu_idle_ms"],
                f"GPU autonomy violated ({len(aut['violations'])}): {', '.join(aut['violations'])}",
                aut,
            )
        for w in nsys_data.get("warnings", []):
            code = w.split(":", 1)[0]
            w_imp = 0.0
            w_ev: dict[str, Any] = {"warning": w}
            if code == "TINY_GRID_GLUE_STORM":
                tg = nsys_data.get("tiny_grid_glue_storm") or {}
                if tg.get("total_ms") is not None:
                    w_imp = float(tg["total_ms"])
                else:
                    m_ms = re.search(r"total\s+([0-9]+(?:\.[0-9]+)?)\s*ms", w)
                    if m_ms:
                        w_imp = float(m_ms.group(1))
                if tg.get("top_kernels"):
                    w_ev["top_kernels"] = tg["top_kernels"][:10]
                if tg.get("launch_count") is not None:
                    w_ev["launch_count"] = tg["launch_count"]
            elif code == "ALLOC_IN_HOT_WINDOW" and nsys_data.get("alloc_free_apis"):
                w_ev["alloc_free_apis"] = nsys_data["alloc_free_apis"]
                w_imp = round(sum(float(v.get("total_ms") or 0.0) for v in nsys_data["alloc_free_apis"].values()), 3)
            add(f"NSYS_{code}", "HIGH", w_imp, w, w_ev)
        if s.get("h2d_calls", 0) > 0 or s.get("d2h_calls", 0) > 0 or s.get("pageable_memcpy_calls", 0) > 0:
            add(
                "NSYS_PCIE_MEMCPY",
                "HIGH",
                sum(m["total_ms"] for m in nsys_data.get("memcpy_summary", []) if m["kind"] in ("H2D", "D2H")),
                f"PCIe traffic in window: H2D={s.get('h2d_calls', 0)}, D2H={s.get('d2h_calls', 0)}, pageable={s.get('pageable_memcpy_calls', 0)}",
                {"memcpy_summary": nsys_data.get("memcpy_summary", [])[:8]},
            )
        raw_gaps = [g for g in nsys_data.get("idle_gap_chains", []) if g["total_ms"] >= min_gap_ms]
        if group_similar and raw_gaps:
            by_cause: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for g in raw_gaps:
                by_cause[g["cause_api"]].append(g)
            for cause, chains in by_cause.items():
                chains.sort(key=lambda x: -x["total_ms"])
                tot_ms = round(sum(c["total_ms"] for c in chains), 3)
                tot_cnt = sum(c["count"] for c in chains)
                avg_us = round((tot_ms * 1000.0) / max(1, tot_cnt), 1)
                top_next = ", ".join(f"{c['next_kernel']}({c['total_ms']}ms)" for c in chains[:3])
                more = f" +{len(chains)-3} more" if len(chains) > 3 else ""
                add(
                    "NSYS_GPU_IDLE",
                    "HIGH" if tot_ms >= 5.0 else "MEDIUM",
                    tot_ms,
                    f"GPU idle {tot_ms} ms ({tot_cnt}x, avg {avg_us} us) via {cause} before {top_next}{more}",
                    {"cause_api": cause, "total_ms": tot_ms, "count": tot_cnt, "chains": chains[:15]},
                )
        else:
            for g in raw_gaps:
                add(
                    "NSYS_GPU_IDLE",
                    "HIGH" if g["total_ms"] >= 5.0 else "MEDIUM",
                    g["total_ms"],
                    f"GPU idle {g['total_ms']} ms ({g['count']}x, avg {g['avg_us']} us) before {g['next_kernel']} via {g['cause_api']}",
                    g,
                )

        long_tail: list[dict[str, Any]] = []
        for k in nsys_data.get("kernels", []):
            if k["pct_kernel_time"] >= min_kernel_pct or k["flags"]:
                has_high_flag = any(f.startswith(("LOCAL_MEM", "BANNED", "MUTABLE_HALF", "MUTABLE_FLOAT")) for f in k["flags"])
                sev = "HIGH" if (k["pct_kernel_time"] >= 8.0 or has_high_flag) else "MEDIUM"
                if group_similar and sev == "MEDIUM" and k["pct_kernel_time"] < 3.0:
                    long_tail.append(k)
                    continue
                add(
                    "NSYS_KERNEL",
                    sev,
                    k["total_ms"],
                    f"{k['short_name']}: {k['total_ms']} ms ({k['pct_kernel_time']}%, {k['calls']}x, avg {k['avg_us']} us)"
                    + (f" [{', '.join(k['flags'])}]" if k["flags"] else ""),
                    {
                        "short_name": k["short_name"],
                        "calls": k["calls"],
                        "total_ms": k["total_ms"],
                        "avg_us": k["avg_us"],
                        "grid_max": k["grid_max"],
                        "block_threads": k["block_threads"],
                        "regs": k["regs"],
                        "flags": k["flags"],
                    },
                )
        if long_tail:
            if len(long_tail) >= 4:
                tot_ms = round(sum(k["total_ms"] for k in long_tail), 3)
                tot_pct = round(sum(k["pct_kernel_time"] for k in long_tail), 2)
                sample = ", ".join(f"{k['short_name']}({k['total_ms']}ms)" for k in long_tail[:5])
                more = f" +{len(long_tail)-5} more" if len(long_tail) > 5 else ""
                add(
                    "NSYS_LONG_TAIL_KERNELS",
                    "MEDIUM",
                    tot_ms,
                    f"Long-tail kernels ({len(long_tail)}x <3% each): {tot_ms} ms ({tot_pct}%) — {sample}{more}",
                    {
                        "kernel_count": len(long_tail),
                        "total_ms": tot_ms,
                        "total_pct": tot_pct,
                        "kernels": [
                            {"short_name": k["short_name"], "total_ms": k["total_ms"], "pct": k["pct_kernel_time"], "calls": k["calls"], "flags": k["flags"]}
                            for k in long_tail
                        ],
                    },
                )
            else:
                for k in long_tail:
                    add(
                        "NSYS_KERNEL",
                        "MEDIUM",
                        k["total_ms"],
                        f"{k['short_name']}: {k['total_ms']} ms ({k['pct_kernel_time']}%, {k['calls']}x, avg {k['avg_us']} us)"
                        + (f" [{', '.join(k['flags'])}]" if k["flags"] else ""),
                        {
                            "short_name": k["short_name"],
                            "calls": k["calls"],
                            "total_ms": k["total_ms"],
                            "avg_us": k["avg_us"],
                            "grid_max": k["grid_max"],
                            "block_threads": k["block_threads"],
                            "regs": k["regs"],
                            "flags": k["flags"],
                        },
                    )

    if ncu_data:
        for k in ncu_data.get("kernels", []):
            dur_ms = (k["headline"]["duration_us"] or 0.0) / 1000.0
            diags = [d for d in k.get("diagnoses", []) if d["severity"] in ("HIGH", "MEDIUM")]
            rules = [r for r in k.get("ncu_rules", []) if (r.get("est_speedup_pct") or 0.0) >= 15.0]
            if group_similar:
                if not diags and not rules:
                    continue
                sev = "HIGH" if (any(d["severity"] == "HIGH" for d in diags) or bool(rules)) else "MEDIUM"
                pats = [d["pattern"] for d in diags]
                top_rule = f"; top rule {rules[0]['rule']} (Est.{rules[0]['est_speedup_pct']}%)" if rules else ""
                h = k["headline"]
                add(
                    "NCU_KERNEL_TRIAGE",
                    sev,
                    dur_ms,
                    f"[NCU] {_compact_kname(k['short_name'], 72)} ({h['duration_us']} us, SM={h['sm_pct']}% DRAM={h['dram_pct']}%): {', '.join(pats) or 'RULE_HIT'}{top_rule}",
                    {
                        "kernel": k["short_name"],
                        "headline": {hk: hv for hk, hv in h.items() if hv is not None},
                        "diagnoses": [
                            {"pattern": d["pattern"], "severity": d["severity"], "evidence": str(d.get("evidence") or "")[:120]}
                            for d in diags
                        ],
                        "ncu_rules": [
                            {"rule": r["rule"], "est_speedup_pct": r.get("est_speedup_pct")}
                            for r in rules[:3]
                        ],
                    },
                )
            else:
                for d in diags:
                    add(
                        f"NCU_{d['pattern']}",
                        d["severity"],
                        dur_ms,
                        f"[NCU] {k['short_name']}: {d['pattern']} ({d['evidence']})",
                        {"kernel": k["short_name"], "headline": k["headline"], "fix_hint": d["fix"]},
                    )
                for r in rules:
                    add(
                        "NCU_RULE",
                        "HIGH",
                        dur_ms * (r["est_speedup_pct"] / 100.0),
                        f"[NCU Rule] {k['short_name']}: {r['rule']} (Est. Speedup {r['est_speedup_pct']}%)",
                        r,
                    )

    if audit_data:
        # Batch-demangle all audit kernel symbols lacking `display_name` (spills, MUFU, IMAD, SMEM byte-wide)
        spills = audit_data.get("binary_spills", [])
        mufu_warns_raw = audit_data.get("mufu_offload_warnings") or []
        imad_warns_raw = audit_data.get("imad_wide_hi_warnings") or []
        smem_bw_warns_raw = audit_data.get("smem_byte_wide_warnings") or []
        raw_mangled = [
            str(x.get("symbol") or "")
            for x in (*spills, *mufu_warns_raw, *imad_warns_raw, *smem_bw_warns_raw)
            if not x.get("display_name") and str(x.get("symbol") or "").startswith("_Z")
        ]
        fallback_dmap = _demangle_symbols(raw_mangled) if raw_mangled else {}

        def _audit_display_name(item: dict[str, Any]) -> str:
            dn = str(item.get("display_name") or "").strip()
            if dn and not dn.startswith("_Z"):
                return dn
            sym = str(item.get("symbol") or dn).strip()
            return fallback_dmap.get(sym, sym)

        if group_similar and len(spills) > 5:
            sample = ", ".join(f"{_audit_display_name(sp)}(S={sp['stack']}B)" for sp in spills[:5])
            add("AUDIT_SPILL", "HIGH", 0.0, f"Binary register spills ({len(spills)} kernels): {sample} +{len(spills)-5} more", {"spills": spills})
        else:
            for sp in spills:
                add("AUDIT_SPILL", "HIGH", 0.0, f"Binary register spill: {_audit_display_name(sp)} (STACK={sp['stack']}B, LOCAL={sp['local']}B, REG={sp['reg']})", sp)
        if audit_data.get("source_ban_hits"):
            add("AUDIT_BANNED", "HIGH", 0.0, f"ERROR [PURE-INT GATE]: Banned source pattern hits: {len(audit_data['source_ban_hits'])}", {"hits": audit_data["source_ban_hits"][:15]})
        fp_errs = audit_data.get("fp_materialization_errors") or []
        if fp_errs:
            by_code: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for e in fp_errs:
                by_code[e["error_code"]].append(e)
            for code, rows in sorted(by_code.items()):
                bufs = sorted({r["buffer"] for r in rows})
                locs = [f"{r['file']}:{r['line']}({r['buffer']})" for r in rows[:8]]
                add(
                    f"AUDIT_{code}",
                    "HIGH",
                    0.0,
                    f"ERROR [PURE-INT GATE / {code}]: {len(rows)} mutable FP16/FP32 materialization(s) ({', '.join(bufs[:6])}) -> {rows[0]['math_int_fix'][:170]}",
                    {
                        "error_code": code,
                        "count": len(rows),
                        "locations": locs,
                        "math_int_fix": rows[0]["math_int_fix"],
                        "entries": rows[:20],
                    },
                )
        elif audit_data.get("source_fp_buffers"):
            bufs = sorted({b["buffer"] for b in audit_data["source_fp_buffers"]})
            n_decls = len(audit_data["source_fp_buffers"])
            add(
                "AUDIT_FP_BUFFERS",
                "MEDIUM",
                0.0,
                f"Read-only/scale FP device buffers declared ({n_decls} decls / {len(bufs)} unique): {', '.join(bufs[:12])}",
                {"buffers": audit_data["source_fp_buffers"][:25]},
            )
        if audit_data.get("dead_global_kernels"):
            add("AUDIT_DEAD_CODE", "MEDIUM", 0.0, f"Unused __global__ kernels ({len(audit_data['dead_global_kernels'])})", {"dead": audit_data["dead_global_kernels"]})
        if audit_data.get("host_polling_loops"):
            locs = [f"{p['file']}:{p['line']}" for p in audit_data["host_polling_loops"][:8]]
            add(
                "AUDIT_HOST_POLLING_LOOP",
                "MEDIUM",
                0.0,
                f"CPU host-polling/sleep calls in CUDA runtime ({len(audit_data['host_polling_loops'])}: {', '.join(locs)}) — replace mapped-memory polling/usleep with CUDA event/stream callback or GPU-side graph completion",
                {"polling": audit_data["host_polling_loops"][:20]},
            )
        # Cross-reference SASS SFU/MUFU offload & IMAD.WIDE/HI hotspots with nsys hot kernels
        # so they enter the sealed manifest + check-coverage + advise (never silently ignored in stdout).
        nsys_hot_exact: dict[str, tuple[str, float, float]] = {}
        nsys_hot_norm: dict[str, tuple[str, float, float]] = {}
        nsys_hot_base: dict[str, tuple[str, float, float]] = {}

        def _norm_tpl_name(name: str) -> str:
            s = name.split("::")[-1].strip()
            s = re.sub(r"\((?:int|unsigned int|bool|long|unsigned long)\)\s*", "", s)
            s = re.sub(r"\btrue\b", "1", s)
            s = re.sub(r"\bfalse\b", "0", s)
            return re.sub(r"\s+", "", s)

        if nsys_data:
            for nk in nsys_data.get("kernels") or []:
                sn = str(nk.get("short_name") or "").strip()
                tms = float(nk.get("total_ms") or 0.0)
                pct = float(nk.get("pct_kernel_time") or 0.0)
                if not sn or tms <= 0.0:
                    continue
                if sn not in nsys_hot_exact or tms > nsys_hot_exact[sn][1]:
                    nsys_hot_exact[sn] = (sn, tms, pct)
                nn = _norm_tpl_name(sn)
                if nn and (nn not in nsys_hot_norm or tms > nsys_hot_norm[nn][1]):
                    nsys_hot_norm[nn] = (sn, tms, pct)
                base_n = sn.split("<", 1)[0].split("::")[-1].strip()
                if base_n and (base_n not in nsys_hot_base or tms > nsys_hot_base[base_n][1]):
                    nsys_hot_base[base_n] = (sn, tms, pct)

        def _match_nsys_hot(item: dict[str, Any]) -> tuple[str, float, float]:
            dn = _audit_display_name(item)
            if dn in nsys_hot_exact:
                return nsys_hot_exact[dn]
            short_dn = dn.split("::")[-1]
            if short_dn in nsys_hot_exact:
                return nsys_hot_exact[short_dn]
            nn = _norm_tpl_name(dn)
            if nn in nsys_hot_norm:
                return nsys_hot_norm[nn]
            base_dn = short_dn.split("<", 1)[0].strip()
            return nsys_hot_base.get(base_dn, ("", 0.0, 0.0))

        def _dedup_hot_ms(items: list[tuple[str, float, float, dict[str, Any]]]) -> float:
            seen: dict[str, float] = {}
            for mkey, tms, _pct, _obj in items:
                if tms > 0.0 and mkey:
                    seen[mkey] = max(seen.get(mkey, 0.0), tms)
            return round(sum(seen.values()), 3)

        mufu_warns = mufu_warns_raw
        if mufu_warns:
            ranked_mufu: list[tuple[str, float, float, dict[str, Any]]] = []
            for mw in mufu_warns:
                mkey, tms, pct = _match_nsys_hot(mw)
                ranked_mufu.append((mkey, tms, pct, mw))
            ranked_mufu.sort(key=lambda x: (-x[1], -float(x[3].get("mufu_cycles") or 0.0), -int(x[3].get("scalar_f2i_i2f_ops") or 0)))
            hot_mufu = [x for x in ranked_mufu if x[1] > 0.0]
            top_mufu = (hot_mufu or ranked_mufu)[:6]
            imp_ms = _dedup_hot_ms(hot_mufu)
            top0 = top_mufu[0][3]
            is_high = bool(
                any((x[2] >= 2.0 or x[1] >= 0.5) and (int(x[3].get("mufu_ops", 0)) >= 8 or int(x[3].get("scalar_f2i_i2f_ops", 0)) >= 16) for x in hot_mufu)
                or int(top0.get("mufu_ops", 0)) >= 32
                or int(top0.get("scalar_f2i_i2f_ops", 0)) >= 64
            )
            ops_seen: set[str] = set()
            has_f2i = False
            sample_parts: list[str] = []
            for _mkey, tms, _pct, mw in top_mufu[:4]:
                dn = _compact_kname(_audit_display_name(mw), 44)
                bd = mw.get("mufu_breakdown") or {}
                for opk, cnt in bd.items():
                    if cnt > 0:
                        ops_seen.add(f"MUFU.{opk}")
                f2i = int(mw.get("scalar_f2i_i2f_ops") or 0)
                if f2i > 0:
                    has_f2i = True
                ms_s = f",{tms:.2f}ms" if tms > 0 else ""
                sample_parts.append(f"{dn}(MUFU={mw['mufu_ops']},F2I={f2i}{ms_s})")
            ops_tag = ",".join(sorted(ops_seen)) + (",VQ_MUFU_F2I" if has_f2i else "")
            add(
                "AUDIT_SFU_MUFU_OFFLOAD",
                "HIGH" if is_high else "MEDIUM",
                imp_ms,
                f"SASS SFU/MUFU offload candidates ({len(mufu_warns)} kernels; {ops_tag}): {'; '.join(sample_parts)}",
                {
                    "kernel_count": len(mufu_warns),
                    "hot_match_count": len(hot_mufu),
                    "ops": sorted(ops_seen),
                    "candidates": [
                        {
                            "kernel": _audit_display_name(mw),
                            "nsys_ms": round(tms, 3),
                            "mufu_ops": mw.get("mufu_ops"),
                            "mufu_breakdown": mw.get("mufu_breakdown"),
                            "mufu_share_pct": mw.get("mufu_share_pct"),
                            "scalar_f2i_i2f_ops": mw.get("scalar_f2i_i2f_ops"),
                            "advice": mw.get("advice"),
                        }
                        for _mkey, tms, _pct, mw in top_mufu
                    ],
                },
            )
        smem_bw_warns = audit_data.get("smem_byte_wide_warnings") or []
        if smem_bw_warns:
            sample_bw = ", ".join(
                f"{_compact_kname(_audit_display_name(w), 44)}(LDS8={w['lds_byte_ops']},STS8={w['sts_byte_ops']})"
                for w in smem_bw_warns[:5]
            )
            add(
                "AUDIT_SMEM_BYTE_WIDE_ACCESS",
                "HIGH",
                0.0,
                f"Byte-wide SMEM LDS.S8/U8/STS.U8 accesses ({len(smem_bw_warns)} kernel(s); 4x lower SMEM BW + sub-word bank conflicts): {sample_bw}",
                {"kernels": smem_bw_warns[:15]},
            )

        imad_warns = imad_warns_raw
        if imad_warns:
            ranked_imad: list[tuple[str, float, float, dict[str, Any]]] = []
            for iw in imad_warns:
                mkey, tms, pct = _match_nsys_hot(iw)
                ranked_imad.append((mkey, tms, pct, iw))
            ranked_imad.sort(key=lambda x: (-x[1], -float(x[3].get("imad_wide_hi_cycles") or 0.0)))
            hot_imad = [x for x in ranked_imad if x[1] > 0.0]
            top_imad = (hot_imad or ranked_imad)[:6]
            imp_ms = _dedup_hot_ms(hot_imad)
            is_high = any((x[2] >= 2.0 or x[1] >= 0.5) and int(x[3].get("imad_wide_hi_ops", 0)) >= 32 for x in hot_imad)
            sample_parts = [
                f"{_compact_kname(_audit_display_name(iw), 44)}(IMAD.W/H={iw['imad_wide_hi_ops']},{iw['imad_wide_hi_share_pct']}%)"
                for _mkey, _tms, _pct, iw in top_imad[:4]
            ]
            add(
                "AUDIT_IMAD_WIDE_HI",
                "HIGH" if is_high else "MEDIUM",
                imp_ms,
                f"SASS IMAD.WIDE/IMAD.HI cycle tradeoff ({len(imad_warns)} kernels; 4.0c vs 1.0c FFMA): {'; '.join(sample_parts)}",
                {
                    "kernel_count": len(imad_warns),
                    "hot_match_count": len(hot_imad),
                    "candidates": [
                        {
                            "kernel": _audit_display_name(iw),
                            "nsys_ms": round(tms, 3),
                            "imad_wide_hi_ops": iw.get("imad_wide_hi_ops"),
                            "imad_wide_hi_cycles": iw.get("imad_wide_hi_cycles"),
                            "imad_wide_hi_share_pct": iw.get("imad_wide_hi_share_pct"),
                            "ffma_ops": iw.get("ffma_ops"),
                        }
                        for _mkey, tms, _pct, iw in top_imad
                    ],
                },
            )

    sev_rank = {"HIGH": 0, "MEDIUM": 1, "INFO": 2}
    findings.sort(key=lambda f: (sev_rank.get(f["severity"], 9), -f["impact_ms"], f["category"], f["title"]))
    recipe_db = load_recipe_index()
    for idx, f in enumerate(findings, 1):
        f["id"] = f"F{idx:03d}"
        if f["category"].startswith(("NSYS_KERNEL", "NCU_")):
            ev_f = f.get("evidence") if isinstance(f.get("evidence"), dict) else {}
            op_c = classify_kernel_op(str(ev_f.get("short_name") or ev_f.get("kernel") or f.get("title") or ""))
            if op_c:
                f["op_class"] = op_c
        if recipe_db:
            rec = recommend_for_finding(f, recipe_db, backend="cuda", max_try=3, max_anti=2)
            if rec["try_recipes"] or rec["anti_warnings"]:
                f["recommended_recipes"] = {
                    "try": [r["id"] for r in rec["try_recipes"]],
                    "avoid": [r["id"] for r in rec["anti_warnings"]],
                }
    hot_op_checklists = build_hot_op_checklists(findings, recipe_db, backend="cuda", framework="native", top_k=8) if recipe_db else []

    report_mtimes: dict[str, float] = {}
    if source_report_paths:
        for rk, rp in source_report_paths.items():
            if rp is not None and rp.exists():
                try:
                    report_mtimes[rk] = rp.stat().st_mtime
                except OSError:
                    pass
    now_ts = time.time()
    min_rep_mtime = min(report_mtimes.values()) if report_mtimes else now_ts

    payload = {
        "kind": "manifest",
        "schema_version": 2,
        "generated_at": now_ts,
        "min_report_mtime": min_rep_mtime,
        "grouped": group_similar,
        "finding_count": len(findings),
        "sources": {
            "nsys": nsys_data.get("source") if nsys_data else None,
            "ncu": ncu_data.get("source") if ncu_data else None,
            "audit_binary": audit_data.get("binary") if audit_data else None,
            "audit_src_dir": audit_data.get("src_dir") if audit_data else None,
            "audit_src_paths": (audit_data.get("src_paths") or []) if audit_data else [],
            "report_mtimes": report_mtimes,
        },
        "hot_op_checklists": hot_op_checklists,
        "findings": findings,
    }
    payload["manifest_sha256"] = sha256_canonical(payload["findings"])
    return payload


def scaffold_response(manifest_path: Path) -> dict[str, Any]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    dispositions: list[dict[str, Any]] = []
    for f in manifest.get("findings", []):
        rec = f.get("recommended_recipes") or {}
        ev_txt = f"[{f['category']}] {f['title']}"
        if len(ev_txt) > 120:
            ev_txt = ev_txt[:117] + "..."
        row: dict[str, Any] = {
            "id": f["id"],
            "actual_ms": f.get("impact_ms", 0.0),
            "loss_ms": f.get("impact_ms", 0.0),
            "verdict": "TODO_FILL",
            "root_cause": "TODO_FILL",
            "evidence": ev_txt,
        }
        if rec.get("try"):
            row["suggested_try"] = rec["try"][:2]
        if rec.get("avoid"):
            row["avoid_anti"] = rec["avoid"][:1]
        dispositions.append(row)
    return {
        "kind": "triage_response",
        "manifest_sha256": manifest.get("manifest_sha256", ""),
        "_schema": {
            "valid_verdicts": ["FIX_NOW", "PROVEN_FLOOR", "MERGED_WITH", "ACCEPT_TRADEOFF"],
            "required_fields": ["id", "actual_ms", "loss_ms", "verdict", "root_cause", "evidence"],
            "conditional_fields": {
                "FIX_NOW": ["plan_item"],
                "PROVEN_FLOOR": ["floor_formula"],
                "MERGED_WITH": ["merged_into"],
            },
        },
        "dispositions": dispositions,
    }


VALID_VERDICTS = {"FIX_NOW", "PROVEN_FLOOR", "MERGED_WITH", "ACCEPT_TRADEOFF"}
_PLACEHOLDER_RE = re.compile(r"\bTODO(?:_FILL)?\b", re.I)
_NON_FLOOR_CATEGORIES = {
    "AUDIT_SPILL", "AUDIT_BANNED", "AUDIT_DEAD_CODE", "AUDIT_HOST_POLLING_LOOP",
    "AUDIT_SFU_MUFU_OFFLOAD", "AUDIT_IMAD_WIDE_HI",
    "NSYS_FP_MATERIALIZATION_IN_TRACE", "NCU_FP_PIPELINE_VIOLATION",
    "NSYS_GPU_AUTONOMY", "NSYS_GPU_IDLE", "NSYS_PCIE_MEMCPY",
    "NSYS_TINY_GRID_GLUE_STORM", "NSYS_ALLOC_IN_HOT_WINDOW",
    "NSYS_HIGH_RUN_VARIANCE", "NSYS_BIMODAL_CAPTURE",
}
_NEVER_ACCEPT_TRADEOFF_CATEGORIES = {
    "AUDIT_SPILL",
    "AUDIT_BANNED",
    "AUDIT_HOST_POLLING_LOOP",
    "AUDIT_FP_MAT_SMEM_HALF_OR_FP64",
    "NSYS_HIGH_RUN_VARIANCE",
    "NSYS_BIMODAL_CAPTURE",
    "NSYS_ALLOC_IN_HOT_WINDOW",
    "NSYS_GRAPH_KERNELS_HIDDEN_IN_NSYS",
    "NSYS_STAGING_PAGEABLE_MEMCPY",
    "NSYS_GPU_AUTONOMY",
}
_BOGUS_IMAD_PTR_EXCUSE_RE = re.compile(
    r"pointer\s+offset|64-?bit\s+pointer|pointer\s+arithmetic|address\s+arithmetic",
    re.I,
)
_QUANT_TRADEOFF_PROOF_RE = re.compile(
    r"dram|xu_pipe|sfu|sass|ncu|nsys|ablat|regress|measured|stall|occup|spill|smem|cta|lut|cold|not in|e2e|cycles|delta|Δ|gb/s|us|ms|%|ozaki_fp32_boundary|final_host_io_boundary|read_only_weight_scale",
    re.I,
)
_SFU_PROOF_RE = re.compile(
    r"xu_pipe|stall|ablat|regress|measured|delta|Δ|0\s*ex2|0\s*rcp|only\s*tanh|cold|not in trace",
    re.I,
)
_NON_FLOOR_DEFECT_PATTERNS = {
    "UNCOALESCED_GLOBAL_LD", "SPARSE_GLOBAL_ST", "SMEM_BANK_CONFLICTS",
    "SM_STARVED", "BARRIER_BOUND", "MIO_THROTTLED", "LOCAL_MEM_SPILL",
    "MEMORY_LATENCY_BOUND", "TILE_QUANTIZATION_SUSPECT", "SFU_OR_EPILOGUE_BOUND",
    "FP_PIPELINE_VIOLATION", "KV_GQA_MULTI_READ", "STAGE2_SPLITKV_MERGE_UNDERFILLED",
}


def check_coverage(
    manifest_path: Path,
    response_path: Path,
    headroom_path: Path | None = None,
) -> tuple[bool, list[str], dict[str, Any]]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    response = json.loads(response_path.read_text(encoding="utf-8"))
    headroom_data: dict[str, Any] | None = None
    if headroom_path is not None:
        headroom_data = _load_json_report(headroom_path, ("headroom",))
    errors: list[str] = []

    # Freshness gate: fail if any audited source file was modified after the input profile reports
    srcs = manifest.get("sources") if isinstance(manifest.get("sources"), dict) else {}
    ref_mtime = manifest.get("min_report_mtime") or manifest.get("generated_at")
    if isinstance(ref_mtime, (int, float)) and ref_mtime > 0:
        stale_files: list[str] = []
        for sp_str in (srcs.get("audit_src_paths") or []):
            sp = Path(str(sp_str))
            if sp.is_file():
                try:
                    if sp.stat().st_mtime > float(ref_mtime) + 1.0:
                        stale_files.append(sp.name)
                except OSError:
                    pass
        if stale_files:
            errors.append(
                f"STALE PROFILE: audited source file(s) modified AFTER profile reports were captured "
                f"({', '.join(stale_files[:6])}) — re-run nsys/ncu/audit/manifest after the final edit, never certify stale profiles."
            )

    expected_sha = manifest.get("manifest_sha256")
    actual_sha = sha256_canonical(manifest.get("findings", []))
    if expected_sha != actual_sha:
        errors.append(f"Manifest tampered: stored sha {expected_sha} != computed {actual_sha}")
    if response.get("manifest_sha256") != expected_sha:
        errors.append(f"Response manifest_sha256 mismatch: {response.get('manifest_sha256')} != {expected_sha}")

    m_ids = [f["id"] for f in manifest.get("findings", [])]
    resp_list = response.get("dispositions", [])
    if not isinstance(resp_list, list):
        errors.append("Response must contain a `dispositions` list.")
        return False, errors, {}

    by_id: dict[str, dict[str, Any]] = {}
    for entry in resp_list:
        fid = entry.get("id")
        if fid in by_id:
            errors.append(f"Duplicate disposition for {fid}")
        by_id[str(fid)] = entry

    missing = [fid for fid in m_ids if fid not in by_id]
    extra = [fid for fid in by_id if fid not in set(m_ids)]
    if missing:
        errors.append(f"Incomplete coverage — missing {len(missing)} finding(s): {', '.join(missing)}")
    if extra:
        errors.append(f"Unknown finding IDs in response: {', '.join(extra)}")

    verdict_counts: dict[str, int] = defaultdict(int)
    total_fix_loss_ms = 0.0
    high_actionable_ids: list[str] = []
    high_accept_ids: list[str] = []
    high_accept_ms = 0.0
    high_total_ms = 0.0
    for f in manifest.get("findings", []):
        fid = f["id"]
        d = by_id.get(fid)
        if not d:
            continue
        v = d.get("verdict")
        if v not in VALID_VERDICTS:
            errors.append(f"{fid}: invalid verdict {v!r}; expected one of {sorted(VALID_VERDICTS)}")
            continue
        verdict_counts[v] += 1
        cat_u = str(f.get("category") or "").upper()
        title_u = str(f.get("title") or "").upper()
        f_sev = str(f.get("severity") or "").upper()
        f_imp_ms = float(f.get("impact_ms") or 0.0)
        if f_sev == "HIGH":
            high_total_ms += f_imp_ms
            if v == "ACCEPT_TRADEOFF":
                high_accept_ids.append(fid)
                high_accept_ms += f_imp_ms
            has_act_pat = any(p in title_u for p in _NON_FLOOR_DEFECT_PATTERNS)
            det_ev = f.get("evidence") if isinstance(f.get("evidence"), dict) else {}
            if not has_act_pat and isinstance(det_ev.get("diagnoses"), list):
                has_act_pat = any(
                    str((dg.get("pattern") if isinstance(dg, dict) else dg) or "").upper() in _NON_FLOOR_DEFECT_PATTERNS
                    for dg in det_ev["diagnoses"]
                )
            if (
                cat_u in _NON_FLOOR_CATEGORIES
                or cat_u.startswith("AUDIT_FP_MAT_")
                or (cat_u.startswith("NCU_") and (cat_u[4:] in _NON_FLOOR_DEFECT_PATTERNS or has_act_pat))
            ):
                high_actionable_ids.append(fid)
        rc = str(d.get("root_cause", "")).strip()
        ev = str(d.get("evidence", "")).strip()
        if not rc or _PLACEHOLDER_RE.search(rc):
            errors.append(f"{fid}: empty or placeholder `root_cause`")
        if not ev or _PLACEHOLDER_RE.search(ev):
            errors.append(f"{fid}: empty or placeholder `evidence` (start from `scaffold-response` or cite measured trace/ncu/audit numbers in `evidence`)")
        if cat_u == "AUDIT_SFU_MUFU_OFFLOAD" and v == "ACCEPT_TRADEOFF":
            ev_m = f.get("evidence") if isinstance(f.get("evidence"), dict) else {}
            hot_cnt = int(ev_m.get("hot_match_count") or 0)
            imp_m = float(f.get("impact_ms") or 0.0)
            has_quant_proof = bool(
                re.search(r"\d", rc)
                and re.search(r"dram|xu_pipe|sfu|ablat|regress|delta|Δ|cycles|measured|ncu|nsys|stall", rc, re.I)
            )
            if hot_cnt > 0 and imp_m >= 1.0 and not has_quant_proof:
                errors.append(
                    f"{fid}: `AUDIT_SFU_MUFU_OFFLOAD` ({hot_cnt} hot kernel(s), {imp_m:.2f} ms) rejects bare `ACCEPT_TRADEOFF`! "
                    "Offload EX2/RCP/RSQ/F2I (`verdict=FIX_NOW`) or cite numeric hardware proof in `root_cause` "
                    "(e.g. `NCU DRAM=91% / xu_pipe=3%` or measured `Δus`/`ablation` regression)."
                )
        if v == "FIX_NOW":
            pi = str(d.get("plan_item", "")).strip()
            if not pi or _PLACEHOLDER_RE.search(pi):
                errors.append(f"{fid}: verdict=FIX_NOW requires non-empty `plan_item`")
        if v == "MERGED_WITH":
            mi = d.get("merged_into")
            if mi not in set(m_ids) or mi == fid:
                errors.append(f"{fid}: verdict=MERGED_WITH requires valid non-self `merged_into` finding ID")
        if v == "PROVEN_FLOOR":
            ff = str(d.get("floor_formula", "")).strip()
            if not ff or _PLACEHOLDER_RE.search(ff) or not re.search(r"\d", ff):
                errors.append(f"{fid}: verdict=PROVEN_FLOOR requires numeric `floor_formula` (bytes/BW or FLOPs/peak)")
            # Anti-gaming: forbid disguising active microarch/autonomy/spill/FP defects as PROVEN_FLOOR
            active_defects: list[str] = []
            if cat_u in _NON_FLOOR_CATEGORIES or cat_u.startswith("AUDIT_FP_MAT_"):
                active_defects.append(cat_u)
            if cat_u.startswith("NCU_") and cat_u[4:] in _NON_FLOOR_DEFECT_PATTERNS:
                active_defects.append(cat_u[4:])
            det = f.get("evidence") if isinstance(f.get("evidence"), dict) else (f.get("details") if isinstance(f.get("details"), dict) else {})
            for dg in (det.get("diagnoses") or []):
                pat = str((dg.get("pattern") if isinstance(dg, dict) else dg) or "").upper()
                if pat in _NON_FLOOR_DEFECT_PATTERNS and pat not in active_defects:
                    active_defects.append(pat)
            for pat in _NON_FLOOR_DEFECT_PATTERNS:
                if pat in title_u and pat not in active_defects:
                    active_defects.append(pat)
            if active_defects:
                errors.append(
                    f"{fid}: `PROVEN_FLOOR` rejected on active defect(s) [{', '.join(active_defects)}] — "
                    "fix the defect (`FIX_NOW`) or honestly justify accepting it (`ACCEPT_TRADEOFF`), never stamp an open defect as a physical floor."
                )
        is_fp_gate = cat_u.startswith("AUDIT_FP_MAT_") or cat_u in ("NSYS_FP_MATERIALIZATION_IN_TRACE", "NCU_FP_PIPELINE_VIOLATION")
        if is_fp_gate and v == "ACCEPT_TRADEOFF":
            if cat_u == "AUDIT_FP_MAT_SMEM_HALF_OR_FP64":
                errors.append(
                    f"{fid}: PURE-INT GATE unconditionally rejects `ACCEPT_TRADEOFF` on `{cat_u}`! "
                    "Eliminate `__shared__ half`/`__nv_bfloat16`/`double` buffers (`verdict=FIX_NOW`)."
                )
            elif not any(tok in rc.upper() for tok in ("FINAL_HOST_IO_BOUNDARY", "READ_ONLY_WEIGHT_SCALE", "OZAKI_FP32_BOUNDARY")):
                errors.append(
                    f"{fid}: PURE-INT GATE rejects `ACCEPT_TRADEOFF` on `{cat_u}`! Eliminate FP materialization using the provided "
                    "INT/Ozaki-IMMA/bitwise/constant fix (`verdict=FIX_NOW`) or prove an unavoidable ABI boundary (`FINAL_HOST_IO_BOUNDARY` / `READ_ONLY_WEIGHT_SCALE` / `OZAKI_FP32_BOUNDARY` in `root_cause`)."
                )
        if v == "ACCEPT_TRADEOFF":
            proof_txt = f"{d.get('tradeoff_proof') or ''} {rc}".strip()
            if cat_u in _NEVER_ACCEPT_TRADEOFF_CATEGORIES and cat_u != "AUDIT_FP_MAT_SMEM_HALF_OR_FP64":
                errors.append(
                    f"{fid}: `ACCEPT_TRADEOFF` is FORBIDDEN on `{cat_u}` — hard defect / measurement violation requires `FIX_NOW` (or `MERGED_WITH` an active `FIX_NOW`)."
                )
            elif cat_u == "NSYS_TINY_GRID_GLUE_STORM" and f_imp_ms >= 2.0:
                errors.append(
                    f"{fid}: `ACCEPT_TRADEOFF` is FORBIDDEN on `{cat_u}` ({f_imp_ms:.2f} ms >= 2.0 ms) — fuse tiny-grid glue onto producer grid (`FIX_NOW` or `MERGED_WITH` active `FIX_NOW`)."
                )
            elif cat_u == "NSYS_GPU_IDLE" and f_imp_ms >= 5.0:
                errors.append(
                    f"{fid}: `ACCEPT_TRADEOFF` is FORBIDDEN on `{cat_u}` ({f_imp_ms:.2f} ms >= 5.0 ms) — eliminate GPU idle gap (`FIX_NOW` or `MERGED_WITH` active `FIX_NOW`)."
                )
            elif cat_u == "AUDIT_SFU_MUFU_OFFLOAD":
                ev_m = f.get("evidence") if isinstance(f.get("evidence"), dict) else {}
                hot_cnt = int(ev_m.get("hot_match_count") or 0)
                has_sfu_proof = bool(re.search(r"\d", proof_txt) and _SFU_PROOF_RE.search(proof_txt))
                if hot_cnt > 0 and f_imp_ms >= 1.0 and not has_sfu_proof:
                    errors.append(
                        f"{fid}: `AUDIT_SFU_MUFU_OFFLOAD` ({hot_cnt} hot kernel(s), {f_imp_ms:.2f} ms) rejects bare/DRAM-only `ACCEPT_TRADEOFF`! "
                        "Offload EX2/RCP/RSQ/F2I (`verdict=FIX_NOW`) or cite numeric SFU/ablation proof (`xu_pipe=<X>%`, `stall=<X>%`, or measured `Δus`/`ablation` regression)."
                    )
            elif cat_u == "AUDIT_IMAD_WIDE_HI":
                if _BOGUS_IMAD_PTR_EXCUSE_RE.search(proof_txt):
                    errors.append(
                        f"{fid}: `AUDIT_IMAD_WIDE_HI` rejects false pointer-arithmetic excuse — `audit` ALREADY separates and excludes 64-bit pointer offset arithmetic (`imad_ptr`); "
                        "reported warnings are arithmetic `IMAD.WIDE/IMAD.HI` (e.g. `/3`, `/26`, `int64` mul/div). Inspect SASS (`FIX_NOW`) or cite measured SASS `Δcycles`/`ablation`."
                    )
                elif not (re.search(r"\d", proof_txt) and re.search(r"sass|Δ|delta|cycles|ablat|regress|measured|cold|hot_match_count=0|not in trace", proof_txt, re.I)):
                    errors.append(
                        f"{fid}: `AUDIT_IMAD_WIDE_HI` `ACCEPT_TRADEOFF` requires numeric SASS/measurement proof (`Δcycles`, `ablation`, `measured`, or `cold` kernel)."
                    )
            elif (not is_fp_gate) and (f_imp_ms >= 0.5 or cat_u.startswith(("AUDIT_", "NSYS_"))):
                if len(proof_txt) < 25 or not (re.search(r"\d", proof_txt) and _QUANT_TRADEOFF_PROOF_RE.search(proof_txt)):
                    errors.append(
                        f"{fid}: `ACCEPT_TRADEOFF` on `{cat_u}` ({f_imp_ms:.2f} ms) requires concrete numeric hardware/measurement proof in `root_cause`/`tradeoff_proof` "
                        "(e.g. NCU `stall`/`DRAM%`/`xu_pipe%`, SASS `Δcycles`, or measured `ablation` regression) — no generic excuses."
                    )
        if v == "FIX_NOW":
            total_fix_loss_ms += float(d.get("loss_ms") or f.get("impact_ms") or 0.0)

    # Anti-rubber-stamp gate: forbid closing all HIGH defects as 100% ACCEPT_TRADEOFF while headroom says CONTINUE or floor is unproven,
    # AND forbid excessive ACCEPT_TRADEOFF abuse (>=3 HIGH accepts exceeding FIX_NOW, or >50% of HIGH impact_ms when >=2ms) even under PIVOT.
    hr_verdict = str((headroom_data or {}).get("verdict") or "").upper()
    hr_false_sat = bool((headroom_data or {}).get("false_saturation_alert"))
    if headroom_data is not None and (hr_verdict == "CONTINUE" or hr_false_sat) and verdict_counts["FIX_NOW"] == 0 and high_actionable_ids:
        errors.append(
            f"RUBBER-STAMP REJECTED: headroom verdict={hr_verdict} (attainable={headroom_data.get('attainable_pct')}%, "
            f"false_saturation={hr_false_sat}) with {len(high_actionable_ids)} open HIGH defect(s) [{', '.join(high_actionable_ids[:8])}], "
            "yet 0 findings are marked `FIX_NOW`. Attack top-loss HIGH findings instead of rubber-stamping `ACCEPT_TRADEOFF`."
        )
    elif (
        hr_verdict not in ("PIVOT", "STOP")
        and len(m_ids) >= 3
        and len(high_actionable_ids) >= 2
        and verdict_counts["FIX_NOW"] == 0
        and verdict_counts["PROVEN_FLOOR"] == 0
    ):
        errors.append(
            f"RUBBER-STAMP REJECTED: 100% `ACCEPT_TRADEOFF` (0 `FIX_NOW`, 0 `PROVEN_FLOOR`) across {len(m_ids)} findings "
            f"including {len(high_actionable_ids)} HIGH defect(s) [{', '.join(high_actionable_ids[:8])}]. "
            "Mark top-loss HIGH defects `FIX_NOW` or pass `--headroom` proving hardware floor (`verdict=PIVOT/STOP`)."
        )
    if hr_verdict != "STOP":
        if len(high_accept_ids) >= 3 and len(high_accept_ids) > verdict_counts["FIX_NOW"]:
            errors.append(
                f"EXCESSIVE_ACCEPT_TRADEOFF: {len(high_accept_ids)} HIGH finding(s) [{', '.join(high_accept_ids[:8])}] marked `ACCEPT_TRADEOFF` "
                f"(exceeding `FIX_NOW`={verdict_counts['FIX_NOW']}). Do not dump open HIGH defects into `ACCEPT_TRADEOFF` — inspect SASS/NCU and fix real bottlenecks (`FIX_NOW`)."
            )
        elif len(high_accept_ids) >= 2 and high_accept_ms >= 2.0 and high_total_ms > 0.0 and high_accept_ms > 0.5 * high_total_ms:
            errors.append(
                f"EXCESSIVE_ACCEPT_TRADEOFF: `ACCEPT_TRADEOFF` discards {high_accept_ms:.2f} ms / {high_total_ms:.2f} ms "
                f"({100.0 * high_accept_ms / high_total_ms:.1f}% > 50%) of HIGH impact across [{', '.join(high_accept_ids[:8])}]. "
                "Convert top-impact findings to `FIX_NOW` or prove hardware floor (`PROVEN_FLOOR`)."
            )

    summary = {
        "total_findings": len(m_ids),
        "covered": len(m_ids) - len(missing),
        "verdict_counts": dict(verdict_counts),
        "total_fix_loss_ms": round(total_fix_loss_ms, 3),
    }
    return len(errors) == 0, errors, summary


# ---------------------------------------------------------------------------
# Subcommand 6: A/B Regression Diff Gate (single & multi-context matrix)
# ---------------------------------------------------------------------------

def diff_reports(
    before_path: Path,
    after_path: Path,
    max_regress_pct: float = 3.0,
    before_rounds: int | None = None,
    after_rounds: int | None = None,
) -> tuple[bool, dict[str, Any]]:
    b = _load_json_report(before_path, ("nsys", "ncu"))
    a = _load_json_report(after_path, ("nsys", "ncu"))
    if b.get("kind") != a.get("kind"):
        raise RuntimeError(f"Mismatched report kinds: {b.get('kind')} vs {a.get('kind')}")

    regressions: list[str] = []
    warnings: list[str] = []
    if b["kind"] == "nsys":
        bs, as_ = b["summary"], a["summary"]
        b_rnd = before_rounds or bs.get("rounds")
        a_rnd = after_rounds or as_.get("rounds")
        b_launches = int(bs.get("total_kernel_launches") or 0)
        a_launches = int(as_.get("total_kernel_launches") or 0)
        launch_diff_pct = 100.0 * abs(a_launches - b_launches) / max(1, b_launches)
        workload_mismatch = (launch_diff_pct > 10.0) and not (b_rnd and a_rnd)

        win_delta_pct = 100.0 * (as_["window_ms"] - bs["window_ms"]) / max(1e-6, bs["window_ms"])
        busy_delta_pct = 100.0 * (as_["gpu_busy_ms"] - bs["gpu_busy_ms"]) / max(1e-6, bs["gpu_busy_ms"])
        b_ms_per_launch = bs["window_ms"] / max(1, b_launches)
        a_ms_per_launch = as_["window_ms"] / max(1, a_launches)
        per_launch_delta_pct = 100.0 * (a_ms_per_launch - b_ms_per_launch) / max(1e-9, b_ms_per_launch)

        per_round_obj: dict[str, Any] | None = None
        if b_rnd and a_rnd and b_rnd > 0 and a_rnd > 0:
            b_mpr = bs["window_ms"] / b_rnd
            a_mpr = as_["window_ms"] / a_rnd
            mpr_delta_pct = 100.0 * (a_mpr - b_mpr) / max(1e-6, b_mpr)
            per_round_obj = {
                "before_rounds": b_rnd,
                "after_rounds": a_rnd,
                "before_ms_per_round": round(b_mpr, 3),
                "after_ms_per_round": round(a_mpr, 3),
                "delta_pct": round(mpr_delta_pct, 2),
            }
            if mpr_delta_pct > max_regress_pct:
                regressions.append(f"ms_per_round regressed +{mpr_delta_pct:.2f}% ({b_mpr:.3f} -> {a_mpr:.3f} ms/rnd)")
        elif workload_mismatch:
            warnings.append(
                f"WORKLOAD_MISMATCH: total_kernel_launches changed {b_launches} -> {a_launches} ({launch_diff_pct:.1f}%). "
                "Traces have different step/round counts; using launch-normalized & per-call kernel avg_us checks (pass `--before-rounds N --after-rounds M` for exact per-round comparison)."
            )
            if per_launch_delta_pct > max_regress_pct:
                regressions.append(
                    f"per-launch normalized time regressed +{per_launch_delta_pct:.2f}% "
                    f"({b_ms_per_launch*1000:.2f} -> {a_ms_per_launch*1000:.2f} us/launch across {b_launches} -> {a_launches} launches)"
                )
        else:
            if win_delta_pct > max_regress_pct:
                regressions.append(f"window_ms regressed +{win_delta_pct:.2f}% ({bs['window_ms']} -> {as_['window_ms']} ms)")

        if as_["h2d_calls"] > bs["h2d_calls"] and not workload_mismatch:
            regressions.append(f"h2d_calls increased ({bs['h2d_calls']} -> {as_['h2d_calls']})")
        if as_["d2h_calls"] > bs["d2h_calls"] and not workload_mismatch:
            regressions.append(f"d2h_calls increased ({bs['d2h_calls']} -> {as_['d2h_calls']})")

        bk = {k["short_name"]: k for k in b.get("kernels", [])}
        ak = {k["short_name"]: k for k in a.get("kernels", [])}
        fp_flags = {"MUTABLE_HALF_OUT_PTR", "MUTABLE_FLOAT_OUT_PTR", "FP_MATERIALIZATION_IN_TRACE"}
        b_fp_k = {nm for nm, k in bk.items() if fp_flags.intersection(k.get("flags", []))}
        a_fp_k = {nm for nm, k in ak.items() if fp_flags.intersection(k.get("flags", []))}
        new_fp_k = sorted(a_fp_k - b_fp_k)
        if new_fp_k:
            regressions.append(
                f"PURE-INT GATE REGRESSION: new kernel(s) with mutable FP16/FP32 global output introduced: {', '.join(new_fp_k[:6])}"
            )
        k_diffs = []
        for nm in sorted(set(bk) | set(ak)):
            bt = bk[nm]["total_ms"] if nm in bk else 0.0
            at = ak[nm]["total_ms"] if nm in ak else 0.0
            b_avg = bk[nm]["avg_us"] if nm in bk else 0.0
            a_avg = ak[nm]["avg_us"] if nm in ak else 0.0
            b_share = float(bk[nm].get("pct_kernel_time") or 0.0) if nm in bk else 0.0
            avg_pct = round(100.0 * (a_avg - b_avg) / max(1e-6, b_avg), 2) if (b_avg > 0 and a_avg > 0) else None
            if workload_mismatch and b_share >= 5.0 and avg_pct is not None and avg_pct > max_regress_pct:
                regressions.append(
                    f"HOT KERNEL avg_us REGRESSION (under workload_mismatch): {nm} +{avg_pct:.2f}% ({b_avg} -> {a_avg} us, share {b_share:.1f}%)"
                )
            delta = at - bt
            if abs(delta) >= 0.2 or (avg_pct is not None and abs(avg_pct) >= max_regress_pct):
                k_diffs.append({
                    "kernel": nm,
                    "before_ms": bt,
                    "after_ms": at,
                    "delta_ms": round(delta, 3),
                    "before_avg_us": b_avg,
                    "after_avg_us": a_avg,
                    "avg_us_delta_pct": avg_pct,
                })
        k_diffs.sort(key=lambda x: -abs(x["delta_ms"]))
        return len(regressions) == 0, {
            "kind": "nsys_diff",
            "passed": len(regressions) == 0,
            "workload_mismatch": workload_mismatch,
            "warnings": warnings,
            "launches": {"before": b_launches, "after": a_launches, "diff_pct": round(launch_diff_pct, 1)},
            "per_launch_delta_pct": round(per_launch_delta_pct, 2),
            "ms_per_round": per_round_obj,
            "window_ms": {"before": bs["window_ms"], "after": as_["window_ms"], "delta_pct": round(win_delta_pct, 2)},
            "gpu_busy_ms": {"before": bs["gpu_busy_ms"], "after": as_["gpu_busy_ms"], "delta_pct": round(busy_delta_pct, 2)},
            "gpu_idle_ms": {"before": bs["gpu_idle_ms"], "after": as_["gpu_idle_ms"]},
            "h2d_calls": {"before": bs["h2d_calls"], "after": as_["h2d_calls"]},
            "d2h_calls": {"before": bs["d2h_calls"], "after": as_["d2h_calls"]},
            "top_kernel_deltas": k_diffs[:20],
            "regressions": regressions,
        }

    if b["kind"] == "ncu":
        bk = {k["short_name"]: k for k in b.get("kernels", [])}
        ak = {k["short_name"]: k for k in a.get("kernels", [])}
        b_fp_k = {
            nm for nm, k in bk.items()
            if any(d.get("pattern") == "FP_PIPELINE_VIOLATION" for d in k.get("diagnoses", []))
        }
        a_fp_k = {
            nm for nm, k in ak.items()
            if any(d.get("pattern") == "FP_PIPELINE_VIOLATION" for d in k.get("diagnoses", []))
        }
        new_fp_k = sorted(a_fp_k - b_fp_k)
        if new_fp_k:
            regressions.append(
                f"PURE-INT GATE REGRESSION: new kernel(s) with FP_PIPELINE_VIOLATION introduced: {', '.join(new_fp_k[:6])}"
            )
        for nm, k in ak.items():
            a_sp = int((k.get("headline") or {}).get("local_spill_insts") or 0)
            b_sp = int((bk.get(nm, {}).get("headline") or {}).get("local_spill_insts") or 0)
            if a_sp > b_sp:
                regressions.append(f"SPILL REGRESSION: {nm} local_spill_insts increased ({b_sp} -> {a_sp})")
        k_diffs = []
        matched_pairs: list[tuple[str, str, str]] = []  # (label, b_key, a_key)
        for nm in sorted(set(bk) & set(ak)):
            matched_pairs.append((nm, nm, nm))

        # Unique base-name fallback when template params changed (e.g. Policy<...,1> -> Policy<...,1,2>)
        unmatched_b = set(bk) - set(ak)
        unmatched_a = set(ak) - set(bk)
        if unmatched_b and unmatched_a:
            def _base_kname(s: str) -> str:
                return re.sub(r"(?:[A-Za-z_]\w*::)+", "", s.split("<", 1)[0]).strip()
            b_by_base: dict[str, list[str]] = defaultdict(list)
            a_by_base: dict[str, list[str]] = defaultdict(list)
            for nm in unmatched_b:
                b_by_base[_base_kname(nm)].append(nm)
            for nm in unmatched_a:
                a_by_base[_base_kname(nm)].append(nm)
            for base_nm in sorted(set(b_by_base) & set(a_by_base)):
                if len(b_by_base[base_nm]) == 1 and len(a_by_base[base_nm]) == 1:
                    bn, an = b_by_base[base_nm][0], a_by_base[base_nm][0]
                    warnings.append(f"TEMPLATE_SIGNATURE_CHANGED: matched `{bn}` -> `{an}` by unique base name `{base_nm}`")
                    matched_pairs.append((f"{bn} -> {an}", bn, an))

        if bk and ak and not matched_pairs:
            regressions.append(
                f"DIFF_ZERO_KERNEL_OVERLAP: 0 kernels matched between before ({len(bk)} kernels) and after ({len(ak)} kernels) — refusing silent false PASS."
            )

        for label, bn, an in matched_pairs:
            bd = bk[bn]["headline"]["duration_us"] or 0.0
            ad = ak[an]["headline"]["duration_us"] or 0.0
            pct = 100.0 * (ad - bd) / max(1e-6, bd)
            if pct > max_regress_pct:
                regressions.append(f"{label} duration regressed +{pct:.2f}% ({bd} -> {ad} us)")
            k_diffs.append({
                "kernel": label,
                "before_us": bd,
                "after_us": ad,
                "delta_pct": round(pct, 2),
                "before_bc": bk[bn]["headline"]["shared_bc_ld"],
                "after_bc": ak[an]["headline"]["shared_bc_ld"],
                "before_mio": bk[bn]["headline"]["mio_stall_pct"],
                "after_mio": ak[an]["headline"]["mio_stall_pct"],
            })
        return len(regressions) == 0, {
            "kind": "ncu_diff",
            "passed": len(regressions) == 0,
            "warnings": warnings,
            "kernels": k_diffs,
            "regressions": regressions,
        }

    raise RuntimeError(f"Unsupported diff kind: {b.get('kind')}")


def diff_matrix(
    specs: list[str],
    max_regress_pct: float = 3.0,
) -> tuple[bool, dict[str, Any]]:
    """Run diff across multiple context points (`LABEL=before.json:after.json`). Fail if ANY point regresses."""
    results: dict[str, Any] = {}
    failed_labels: list[str] = []
    for item in specs:
        if "=" not in item or ":" not in item.split("=", 1)[1]:
            raise RuntimeError(f"Invalid --matrix entry `{item}`; expected `LABEL=before.json:after.json`")
        label, pair = item.split("=", 1)
        b_str, a_str = pair.split(":", 1)
        ok, rep = diff_reports(Path(b_str), Path(a_str), max_regress_pct=max_regress_pct)
        results[label] = rep
        if not ok:
            failed_labels.append(label)
    return len(failed_labels) == 0, {
        "kind": "matrix_diff",
        "passed": len(failed_labels) == 0,
        "failed_contexts": failed_labels,
        "contexts": results,
    }


# ---------------------------------------------------------------------------
# Subcommand 7: Pre-Flight Quiet-Box & Bare-Metal Environment Check
# ---------------------------------------------------------------------------

def env_check() -> dict[str, Any]:
    warnings: list[str] = []
    gpus: list[dict[str, Any]] = []
    procs: list[dict[str, Any]] = []

    nv_smi = shutil.which("nvidia-smi")
    if nv_smi:
        q = subprocess.run(
            [
                nv_smi,
                "--query-gpu=index,name,pstate,clocks.sm,clocks.mem,clocks.max.sm,power.draw,power.limit,temperature.gpu,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True, text=True,
        )
        if q.returncode == 0:
            for ln in q.stdout.strip().splitlines():
                parts = [p.strip() for p in ln.split(",")]
                if len(parts) >= 11:
                    g = {
                        "index": parts[0],
                        "name": parts[1],
                        "pstate": parts[2],
                        "sm_mhz": parse_locale_float(parts[3]),
                        "mem_mhz": parse_locale_float(parts[4]),
                        "max_sm_mhz": parse_locale_float(parts[5]),
                        "power_w": parse_locale_float(parts[6]),
                        "power_limit_w": parse_locale_float(parts[7]),
                        "temp_c": parse_locale_float(parts[8]),
                        "vram_used_mib": parse_locale_float(parts[9]),
                        "vram_total_mib": parse_locale_float(parts[10]),
                    }
                    gpus.append(g)
                    if g["vram_used_mib"] and g["vram_used_mib"] > 1024:
                        warnings.append(f"GPU{g['index']} has {g['vram_used_mib']:.0f} MiB VRAM already used (desktop/other jobs can alter placement & latency by ~10%).")
                    if g["temp_c"] and g["temp_c"] >= 75:
                        warnings.append(f"GPU{g['index']} temp={g['temp_c']:.0f}C (>=75C risk of thermal throttling; verify clocks before A/B).")

        qp = subprocess.run(
            [nv_smi, "--query-compute-apps=pid,process_name,used_gpu_memory", "--format=csv,noheader,nounits"],
            capture_output=True, text=True,
        )
        if qp.returncode == 0:
            for ln in qp.stdout.strip().splitlines():
                parts = [p.strip() for p in ln.split(",")]
                if len(parts) >= 3 and parts[0]:
                    exe = Path(parts[1].split()[0]).name
                    procs.append({"pid": parts[0], "name": exe, "vram_mib": parse_locale_float(parts[2])})
        if procs:
            warnings.append(f"Active GPU compute process(es) detected: {', '.join(p['name'] + '(' + p['pid'] + ')' for p in procs)}. Run 1 GPU job at a time!")

    # Check for driver-polling monitors (e.g. abandoned nvtop) that stall generation
    ps = subprocess.run(["pgrep", "-a", "-f", "nvtop|gpustat|nvidia-smi -l"], capture_output=True, text=True)
    pollers = [ln.strip() for ln in ps.stdout.splitlines() if ln.strip() and "pgrep" not in ln]
    if pollers:
        warnings.append(f"GPU driver polling monitor(s) running ({len(pollers)}): {pollers[0][:80]} (can collapse decode speed!).")

    thp_path = Path("/sys/kernel/mm/transparent_hugepage/enabled")
    thp_state = thp_path.read_text(encoding="utf-8", errors="ignore").strip() if thp_path.is_file() else "unknown"
    paranoid_path = Path("/proc/sys/kernel/perf_event_paranoid")
    paranoid = paranoid_path.read_text(encoding="utf-8", errors="ignore").strip() if paranoid_path.is_file() else "unknown"
    if paranoid.lstrip("-").isdigit() and int(paranoid) >= 2:
        warnings.append(f"perf_event_paranoid={paranoid} (>=2 blocks nsys osrt/CPU sampling without sudo).")

    toolchain = {
        "nvcc": find_nvidia_bin_optional("nvcc"),
        "cuobjdump": find_nvidia_bin_optional("cuobjdump"),
        "nvdisasm": find_nvidia_bin_optional("nvdisasm"),
        "nsys": find_nvidia_bin_optional("nsys"),
        "ncu": find_nvidia_bin_optional("ncu"),
        "compute_sanitizer": find_nvidia_bin_optional("compute-sanitizer"),
        "jscpd": _find_jscpd_bin(),
        "docker": shutil.which("docker"),
    }
    try:
        dk = docker_status()
    except Exception as exc:
        dk = {"daemon_ready": False, "daemon_error": str(exc), "images": [], "warm_containers": []}

    return {
        "kind": "env_check",
        "quiet_box_ok": len(procs) == 0 and len(pollers) == 0,
        "gpus": gpus,
        "active_compute_procs": procs,
        "driver_pollers": pollers,
        "thp_enabled": thp_state,
        "perf_event_paranoid": paranoid,
        "toolchain": toolchain,
        "docker": {
            "daemon_ready": dk.get("daemon_ready", False),
            "daemon_error": dk.get("daemon_error"),
            "reuse_default": dk.get("reuse_default"),
            "images": [
                {"target": im["target"], "image": im["image"], "state": im["state"], "size_mb": im["size_mb"]}
                for im in (dk.get("images") or [])
            ],
            "warm_containers": [
                {"name": c.get("name"), "id": c.get("id"), "target": c.get("target"), "role": c.get("role"), "running": c.get("running")}
                for c in (dk.get("warm_containers") or [])
            ],
        },
        "warnings": warnings,
    }


# ---------------------------------------------------------------------------
# Subcommand 8: Linear Cost-Model Fitter (t = a + b1*x1 + ... -> ceiling & lever split)
# ---------------------------------------------------------------------------

def _solve_linear_system(a: list[list[float]], b: list[float]) -> list[float]:
    n = len(b)
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(m[r][col]))
        if abs(m[piv][col]) < 1e-12:
            raise RuntimeError("Regressors are collinear or constant; vary x across runs.")
        m[col], m[piv] = m[piv], m[col]
        for r in range(col + 1, n):
            fac = m[r][col] / m[col][col]
            for c in range(col, n + 1):
                m[r][c] -= fac * m[col][c]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        x[i] = (m[i][n] - sum(m[i][c] * x[c] for c in range(i + 1, n))) / m[i][i]
    return x


def _fit_cost_rows(source: str, y_f: list[float], x_cols: list[str], x_rows: list[list[float]]) -> dict[str, Any]:
    k = len(x_cols) + 1
    if len(y_f) < k + 1:
        raise RuntimeError(f"Need at least {k + 1} rows for {k} coefficients, got {len(y_f)}.")
    feats = [[1.0] + xv for xv in x_rows]
    xtx = [[sum(f[i] * f[j] for f in feats) for j in range(k)] for i in range(k)]
    xty = [sum(f[i] * yi for f, yi in zip(feats, y_f, strict=True)) for i in range(k)]
    coef = _solve_linear_system(xtx, xty)
    pred = [sum(c * v for c, v in zip(coef, f, strict=True)) for f in feats]
    mean_y = sum(y_f) / len(y_f)
    ss_tot = sum((yi - mean_y) ** 2 for yi in y_f)
    ss_res = sum((yi - pi) ** 2 for yi, pi in zip(y_f, pred, strict=True))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")

    const_a = coef[0]
    ceiling_per_sec = round(1000.0 / const_a, 2) if const_a > 0 else None
    terms = {name: round(val, 6) for name, val in zip(x_cols, coef[1:], strict=True)}
    max_x_share_pct = None
    recommendation = ""
    if len(x_cols) == 1 and const_a > 0:
        shares = [100.0 * (coef[1] * f[1]) / max(1e-9, p) for f, p in zip(feats, pred, strict=True)]
        max_x_share_pct = round(max(shares), 1)
        if max_x_share_pct < 20.0:
            recommendation = f"`{x_cols[0]}` term is only <= {max_x_share_pct}% of time -> optimize the CONSTANT part (`a={const_a:.2f} ms`: kernels, graphs, fusion)."
        else:
            recommendation = f"`{x_cols[0]}` term is up to {max_x_share_pct}% of time -> optimize `{x_cols[0]}` (bytes/misses/rows) before micro-tuning constant part."

    return {
        "kind": "cost_fit",
        "source": source,
        "n_rows": len(y_f),
        "constant_ms": round(const_a, 4),
        "terms": terms,
        "r2": round(r2, 5),
        "zero_x_ceiling_per_sec": ceiling_per_sec,
        "max_x_term_share_pct": max_x_share_pct,
        "recommendation": recommendation,
    }


def fit_cost_model(csv_path: Path, y_col: str, x_cols: list[str]) -> dict[str, Any]:
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    k = len(x_cols) + 1
    if len(rows) < k + 1:
        raise RuntimeError(f"Need at least {k + 1} rows for {k} coefficients, got {len(rows)}.")
    y_f: list[float] = []
    x_rows: list[list[float]] = []
    for idx, r in enumerate(rows, 1):
        if y_col not in r:
            raise RuntimeError(f"Column `{y_col}` not found in {csv_path}; available: {list(r.keys())}")
        yv = parse_locale_float(r[y_col])
        if yv is None:
            raise RuntimeError(f"Non-numeric or empty value in y column `{y_col}` at row {idx}: {r[y_col]!r}")
        y_f.append(float(yv))
        xv: list[float] = []
        for c in x_cols:
            if c not in r:
                raise RuntimeError(f"Column `{c}` not found in {csv_path}; available: {list(r.keys())}")
            v = parse_locale_float(r[c])
            if v is None:
                raise RuntimeError(f"Non-numeric or empty value in x column `{c}` at row {idx}: {r[c]!r}")
            xv.append(float(v))
        x_rows.append(xv)
    return _fit_cost_rows(str(csv_path), y_f, x_cols, x_rows)


def fit_cost_model_from_nsys(
    specs: list[str],
    x_name: str = "x",
    metric: str = "auto",
    short_prompt_long_decode: Path | None = None,
    decode_pos: float | None = None,
) -> dict[str, Any]:
    """Fit linear cost model directly from `X=diag_nsys.json` pairs without manual CSV scraping."""
    parsed: list[tuple[float, Path, dict[str, Any], dict[str, Any]]] = []
    for item in specs:
        if "=" not in item:
            raise RuntimeError(f"Invalid --nsys entry `{item}`; expected `NUMBER=path/to/diag_nsys.json`")
        x_str, p_str = item.split("=", 1)
        xv = parse_locale_float(x_str.strip().rstrip("kK"))
        if xv is None:
            raise RuntimeError(f"Non-numeric x value in --nsys entry `{item}`")
        p = Path(p_str.strip())
        data = json.loads(p.read_text(encoding="utf-8"))
        if data.get("kind") != "nsys" or "summary" not in data:
            raise RuntimeError(f"{p} is not a gpu_diag nsys JSON report")
        parsed.append((float(xv), p, data["summary"], data))

    if metric == "auto":
        if all("ms_per_round" in s for _, _, s, _ in parsed):
            metric_key = "ms_per_round"
        else:
            metric_key = "window_ms"
    else:
        metric_key = metric

    y_f: list[float] = []
    x_rows: list[list[float]] = []
    points: list[dict[str, Any]] = []
    sigs: list[tuple[Any, ...]] = []
    for xv, p, s, data in parsed:
        yv = s.get(metric_key)
        if yv is None and metric_key == "window_wall_ms":
            yv = s.get("window_ms")
        if yv is None:
            raise RuntimeError(f"Metric `{metric_key}` not found in {p} summary (available: {sorted(s.keys())})")
        y_f.append(float(yv))
        x_rows.append([xv])
        pt: dict[str, Any] = {x_name: xv, metric_key: float(yv), "file": str(p)}
        if s.get("total_kernel_launches") is not None:
            pt["launches"] = s.get("total_kernel_launches")
        points.append(pt)
        if s.get("total_kernel_launches") is not None and data.get("kernels"):
            top_sig = tuple(
                (str(k.get("short_name") or ""), int(k.get("calls") or 0), int(k.get("grid_max") or 0))
                for k in (data.get("kernels") or [])[:6]
            )
            sigs.append((int(s["total_kernel_launches"]), top_sig))

    rep = _fit_cost_rows(f"nsys:{metric_key}", y_f, [x_name], x_rows)
    rep["metric"] = metric_key
    rep["points"] = points

    # Fail-closed sweep integrity check: detect ignored CLI sweep flags (e.g. `--T` ignored -> identical GPU workload)
    warnings: list[str] = []
    sweep_valid = True
    xs_vals = [x[0] for x in x_rows]
    x_min, x_max = min(xs_vals), max(xs_vals)
    x_ratio = (x_max / x_min) if x_min > 0 else (float("inf") if x_max > 0 else 1.0)
    y_min, y_max = min(y_f), max(y_f)
    y_span_pct = round(100.0 * (y_max - y_min) / max(1e-9, abs(y_min)), 2)
    dup_files = len({p.resolve() for _, p, _, _ in parsed}) < len(parsed)
    identical_gpu_workload = (len(sigs) == len(parsed) and len(sigs) >= 2 and len(set(sigs)) == 1)
    if dup_files:
        sweep_valid = False
        warnings.append(
            f"SWEEP_DUPLICATE_INPUT: same nsys JSON file passed for multiple `{x_name}` points — capture distinct runs per `{x_name}`."
        )
    elif identical_gpu_workload and x_ratio >= 2.0 and y_span_pct < 15.0 and float(rep.get("max_x_term_share_pct") or 0.0) < 15.0:
        sweep_valid = False
        warnings.append(
            f"SWEEP_NO_OP_SUSPECT: `{x_name}` varied {x_ratio:.1f}x ({x_min:g}..{x_max:g}), yet all {len(parsed)} nsys traces have "
            f"IDENTICAL kernel launches ({sigs[0][0]}) and IDENTICAL (calls, grid_max) across top kernels with only {y_span_pct}% time span "
            f"(R^2={rep['r2']}). Verify that the benchmark CLI did NOT ignore `--{x_name}` (pass `--allow-flat-sweep` only for genuinely O(1) constant-grid benchmarks)."
        )
    rep["sweep_valid"] = sweep_valid
    rep["identical_gpu_workload"] = identical_gpu_workload
    rep["y_span_pct"] = y_span_pct

    # Prompt-length != Decode-context gate (catches N_TOK hardcodes in BMMA-KV, n_splits, and graph buckets)
    is_ctx_sweep = bool(re.search(r"ctx|pos|seq|len|context", x_name, re.I))
    if short_prompt_long_decode is not None:
        sp_data = json.loads(short_prompt_long_decode.read_text(encoding="utf-8"))
        if sp_data.get("kind") != "nsys" or "summary" not in sp_data:
            raise RuntimeError(f"{short_prompt_long_decode} is not a gpu_diag nsys JSON report")
        # Choose matching reference long-prompt trace at `decode_pos` (or closest x >= 16, else max x)
        if decode_pos is not None:
            ref_tuple = min(parsed, key=lambda t: abs(t[0] - float(decode_pos)))
        else:
            ge16 = [t for t in parsed if t[0] >= 16.0]
            ref_tuple = min(ge16, key=lambda t: t[0]) if ge16 else max(parsed, key=lambda t: t[0])
        ref_x, ref_p, ref_s, ref_data = ref_tuple
        sp_s = sp_data["summary"]
        ref_ks = ref_data.get("kernels") or []
        sp_ks = sp_data.get("kernels") or []

        bmma_re = re.compile(r"bmma_kv|coarse_kv|kv_score|kv_select|score_pages|select_pages", re.I)
        split_attn_re = re.compile(r"split_?kv|attn_decode|attn_verify|k5v5", re.I)

        ref_bmma = [k for k in ref_ks if bmma_re.search(str(k.get("short_name") or "")) and int(k.get("calls") or 0) > 0]
        sp_bmma = [k for k in sp_ks if bmma_re.search(str(k.get("short_name") or "")) and int(k.get("calls") or 0) > 0]
        pvd_failures: list[str] = []
        if ref_bmma and not sp_bmma:
            pvd_failures.append(
                f"PROMPT_LEN_HARDCODE_BMMA_SKIP: coarse BMMA-KV kernel `{ref_bmma[0]['short_name']}` ran in long-prompt "
                f"`{x_name}={ref_x:g}` ({ref_p.name}), but had 0 calls in short-prompt long-decode `{short_prompt_long_decode.name}` "
                "(likely `if (N_TOK > topk + 576)` instead of runtime `eff_pos > topk + 576`)."
            )

        sp_by_name = {str(k.get("short_name") or ""): k for k in sp_ks}
        for rk in ref_ks:
            rname = str(rk.get("short_name") or "")
            if not split_attn_re.search(rname) or re.search(r"reduce|merge", rname, re.I):
                continue
            rg = int(rk.get("grid_max") or 0)
            sk = sp_by_name.get(rname)
            if sk is not None and rg >= 8:
                sg = int(sk.get("grid_max") or 0)
                if sg > 0 and rg >= 2 * sg:
                    pvd_failures.append(
                        f"PROMPT_LEN_HARDCODE_SPLITS_COLLAPSE: `{rname}` grid_max collapsed {rg} -> {sg} ({rg/sg:.1f}x drop) "
                        f"on short-prompt long-decode `{short_prompt_long_decode.name}` vs `{x_name}={ref_x:g}` "
                        "(likely `n_splits` sized from `N_TOK` instead of runtime `*d_pos_ptr`)."
                    )
        ref_y = float(ref_s.get(metric_key) or ref_s.get("window_ms") or 0.0)
        sp_y = float(sp_s.get(metric_key) or sp_s.get("window_ms") or 0.0)
        if ref_y > 0 and sp_y > ref_y * 1.25 and not pvd_failures:
            pvd_failures.append(
                f"PROMPT_LEN_HARDCODE_SPLITS_COLLAPSE: short-prompt long-decode `{short_prompt_long_decode.name}` "
                f"{metric_key}={sp_y:.3f} ms regressed +{100.0*(sp_y-ref_y)/ref_y:.1f}% vs long-prompt `{x_name}={ref_x:g}` ({ref_y:.3f} ms)."
            )

        rep["prompt_vs_decode_ref_x"] = ref_x
        rep["prompt_vs_decode_file"] = str(short_prompt_long_decode)
        if pvd_failures:
            rep["prompt_vs_decode_gate"] = "FAIL"
            sweep_valid = False
            rep["sweep_valid"] = False
            warnings.extend(pvd_failures)
        else:
            rep["prompt_vs_decode_gate"] = "PASS"
    elif is_ctx_sweep:
        rep["prompt_vs_decode_gate"] = "NOT_VERIFIED"
        rep["prompt_vs_decode_hint"] = (
            "Prompt-length != Decode-context invariant: pair long-prompt sweeps with "
            "`--short-prompt-long-decode <diag_short_16k.json>` (N_TOK <= 256, pos >= 16K) "
            "to catch hardcoded N_TOK guards in BMMA-KV, n_splits, and graph buckets."
        )

    if warnings:
        rep["warnings"] = warnings
        rep["recommendation"] = (
            f"INVALID SWEEP (`{warnings[0].split(':', 1)[0]}`): do NOT trust cost-fit until benchmark CLI genuinely varies `{x_name}` on GPU."
        )
    return rep


# ---------------------------------------------------------------------------
# Subcommand 9 & 10: Recipe Index Query & Deterministic Advisory Engine
# ---------------------------------------------------------------------------

DEFAULT_RECIPES_INDEX = Path(__file__).resolve().parent.parent / "references" / "recipes-index.md"
DEFAULT_RECIPES_DIR = Path(__file__).resolve().parent.parent / "references" / "recipes"
_RECIPE_ROW_RE = re.compile(
    r"^\|\s*(?:\[([A-Za-z0-9][A-Za-z0-9._-]*)\]\(([^)]+)\)|([A-Za-z0-9][A-Za-z0-9._-]*))\s*\|\s*([^|]+)\|\s*([^|]+)\|\s*([^|]+)\|\s*([^|]+)\|\s*([^|]+)\|\s*(.*)\|\s*$"
)


def load_recipe_index(index_path: Path | None = None) -> list[dict[str, str]]:
    p = index_path or DEFAULT_RECIPES_INDEX
    if not p.is_file():
        return []
    recipes: list[dict[str, str]] = []
    for raw in p.read_text(encoding="utf-8", errors="replace").splitlines():
        if not raw.startswith("|") or raw.startswith("| id ") or raw.startswith("|---"):
            continue
        m = _RECIPE_ROW_RE.match(raw)
        if not m:
            continue
        rid = (m.group(1) or m.group(3)).strip()
        rel_link = (m.group(2) or f"recipes/{rid}.md").strip()
        op, bn, be, vd, src, hook = (m.group(i).strip() for i in range(4, 10))
        full_path = (p.parent / rel_link).resolve()
        recipes.append({
            "id": rid,
            "op": op,
            "bottleneck": bn,
            "backend": be,
            "verdict": vd,
            "source": src,
            "path": str(full_path) if full_path.is_file() else "",
            "hook": hook,
        })
    return recipes


def read_full_recipes(recipe_ids: list[str], recipes_dir: Path | None = None) -> list[dict[str, str]]:
    import difflib
    rdir = recipes_dir or DEFAULT_RECIPES_DIR
    all_ids: list[str] | None = None
    out: list[dict[str, str]] = []
    for raw_id in recipe_ids:
        rid = Path(raw_id.strip()).stem
        cand = rdir / f"{rid}.md"
        if not cand.is_file():
            if all_ids is None and rdir.is_dir():
                all_ids = sorted(p.stem for p in rdir.glob("*.md"))
            pref = [x for x in (all_ids or []) if x.startswith(rid)] if rid else []
            if len(pref) == 1:
                resolved = pref[0]
                print(f"[gpu_diag] Resolved unique recipe prefix `{rid}` -> `{resolved}`", file=sys.stderr)
                rid = resolved
                cand = rdir / f"{rid}.md"
            else:
                close = difflib.get_close_matches(rid, all_ids or [], n=3, cutoff=0.45)
                hint = f" Did you mean: {', '.join(close)}?" if close else ""
                raise RuntimeError(f"Recipe `{rid}` not found at {cand}.{hint}")
        out.append({"id": rid, "path": str(cand), "content": cand.read_text(encoding="utf-8", errors="replace")})
    return out


def _backend_matches(recipe_backend: str, target: str) -> bool:
    t = target.strip().lower()
    if t in ("", "all", "*"):
        return True
    parts = {p.strip().lower() for p in recipe_backend.split(",") if p.strip()}
    if "any" in parts:
        return True
    return t in parts


def query_recipes(
    recipes: list[dict[str, str]],
    *,
    op: str | None = None,
    bottleneck: str | None = None,
    backend: str = "cuda",
    verdict: str | None = None,
    source: str | None = None,
    query: str | None = None,
    top: int = 30,
) -> list[dict[str, str]]:
    q_re = re.compile(query, re.I) if query else None
    v_set = {v.strip().upper() for v in verdict.split(",") if v.strip()} if verdict else None
    out: list[dict[str, str]] = []
    for r in recipes:
        if not _backend_matches(r["backend"], backend):
            continue
        if op and op.lower() not in r["op"].lower():
            continue
        if bottleneck and bottleneck.lower() not in r["bottleneck"].lower():
            continue
        if v_set and r["verdict"].upper() not in v_set:
            continue
        if source and source.lower() != r["source"].lower():
            continue
        if q_re and not q_re.search(f"{r['id']} {r['op']} {r['bottleneck']} {r['hook']}"):
            continue
        out.append(r)
    v_rank = {"WIN": 0, "ANTI": 1, "CONDITIONAL": 2}
    s_rank = {"core": 0, "kb": 1}
    out.sort(key=lambda r: (v_rank.get(r["verdict"], 9), s_rank.get(r["source"], 5), r["op"], r["id"]))
    return out[:top] if top > 0 else out


from gpu_diag_lib.kb_routing import (
    build_hot_op_checklists,
    classify_kernel_op,
    recommend_for_finding,
)


def _detect_framework(manifest: dict[str, Any]) -> str:
    blob = json.dumps(manifest.get("findings", []), ensure_ascii=False).lower()
    if any(tok in blob for tok in ("aten::", "triton_", "torch", "inductor", "cutlass_gemm_triton")):
        return "pytorch"
    return "native"


def compute_headroom(
    nsys_path: Path,
    *,
    ncu_path: Path | None = None,
    reference_ms: float | None = None,
    bytes_per_round_gb: float | None = None,
    bw_gb_s: float | None = None,
    t0_us: float = 1.5,
    rounds: int | None = None,
    constraint_tax_pct: float = 0.0,
) -> dict[str, Any]:
    """Build conserved 4-bucket headroom ledger: physical_floor + kernel_excess + idle_overhead + unattributed == reference."""
    ns = json.loads(nsys_path.read_text(encoding="utf-8"))
    if ns.get("kind") != "nsys":
        raise RuntimeError(f"Expected kind=nsys in {nsys_path}, got {ns.get('kind')!r}")
    s = ns["summary"]
    g = ns.get("gpu") or {}
    eff_rounds = rounds or s.get("rounds") or 1
    unit = "round" if (rounds or s.get("rounds")) else "window"

    win_ms = float(s["window_ms"]) / eff_rounds
    busy_ms = float(s["gpu_busy_ms"]) / eff_rounds
    idle_ms = float(s["gpu_idle_ms"]) / eff_rounds
    launches = float(s["total_kernel_launches"]) / eff_rounds
    ref_ms = float(reference_ms) if reference_ms is not None else win_ms

    eff_bw = float(bw_gb_s) if bw_gb_s else float(g.get("bw_gb_s") or 0.0)
    bw_source = "user_measured" if bw_gb_s else "trace_hardware_attr"
    warnings: list[str] = []
    if not bw_gb_s:
        warnings.append("Using trace hardware attribute BW; pass `--bw-gb-s` from a cold-L2 keep-warm probe for exact attainable roofline.")

    ncu_data = _load_json_report(ncu_path, ("ncu",)) if ncu_path else None
    weighted_dram_pct: float | None = None
    weighted_tc_pct: float | None = None
    ncu_coverage_pct: float | None = None
    ncu_coverage_sufficient = True
    missing_top_kernels: list[str] = []
    if ncu_data and ncu_data.get("kernels"):
        def _norm_kname(name: str) -> str:
            s = re.sub(r"^\s*(?:void|__global__)\s+", "", name).strip()
            # Strip trailing function parameter list `(...)` if raw signature slipped in
            if s.endswith(")"):
                depth = 0
                cut = -1
                for i in range(len(s) - 1, -1, -1):
                    if s[i] == ")":
                        depth += 1
                    elif s[i] == "(":
                        depth -= 1
                        if depth == 0:
                            cut = i
                            break
                if cut > 0:
                    s = s[:cut].strip()
            s = s.replace("(bool)1", "true").replace("(bool)0", "false")
            s = re.sub(r"\((?:unsigned\s+)?(?:char|short|int|long(?:\s+long)?)\)", "", s)
            s = re.sub(r"(?:[A-Za-z_][A-Za-z0-9_]*::)+", "", s)
            return s.replace(" ", "").strip()

        nsys_kernels = ns.get("kernels") or []
        nsys_tot_ms = sum(float(k.get("total_ms") or 0.0) for k in nsys_kernels)
        ncu_by_exact: dict[str, dict[str, Any]] = {}
        # NCU CSV can print a bool argument as bare 0/1. Derive candidate
        # spellings only from typed NSYS signatures, never from a base name.
        numeric_aliases: dict[str, set[str]] = {}
        for sk in nsys_kernels:
            signature = _norm_kname(str(sk.get("short_name") or ""))
            numeric = re.sub(
                r"(?<=[<,])(true|false)(?=[,>])",
                lambda m: "1" if m[1] == "true" else "0",
                signature,
            )
            numeric_aliases.setdefault(numeric, set()).add(signature)
        for nk in ncu_data["kernels"]:
            raw = str(nk.get("short_name") or "")
            key = _norm_kname(raw)
            if not key or (nk.get("headline") or {}).get("dram_pct") is None:
                continue
            candidates = numeric_aliases.get(key, set())
            if candidates and re.search(r"(?<=[<,])[01](?=[,>])", raw.replace(" ", "")):
                if len(candidates) != 1:
                    warnings.append(f"AMBIGUOUS_NCU_SPECIALIZATION: skipping {raw}")
                    continue
                key = next(iter(candidates))
            ncu_by_exact[key] = nk

        tot_w = 0.0
        sum_dr = 0.0
        sum_tc = 0.0
        has_tc = False
        matched_nsys_ms = 0.0
        if nsys_kernels and nsys_tot_ms > 0:
            for sk in nsys_kernels:
                sn = str(sk.get("short_name") or "")
                kms = float(sk.get("total_ms") or 0.0)
                nk = ncu_by_exact.get(_norm_kname(sn))
                if nk is not None:
                    matched_nsys_ms += kms
                    h = nk.get("headline") or {}
                    dr = h.get("dram_pct")
                    tc = h.get("tensor_pct")
                    if dr is not None and kms > 0:
                        tot_w += kms
                        sum_dr += kms * float(dr)
                    if tc is not None and kms > 0:
                        has_tc = True
                        sum_tc += kms * float(tc)
                elif float(sk.get("pct_kernel_time") or 0.0) >= 5.0:
                    missing_top_kernels.append(f"{sn} ({sk.get('pct_kernel_time')}%)")
            ncu_coverage_pct = round(100.0 * matched_nsys_ms / nsys_tot_ms, 4)
            ncu_coverage_sufficient = matched_nsys_ms >= 0.6 * nsys_tot_ms
            if not ncu_coverage_sufficient:
                miss_s = ", ".join(missing_top_kernels[:5]) or "major trace kernels"
                warnings.append(
                    f"PARTIAL_NCU_COVERAGE: NCU covers only {ncu_coverage_pct:g}% of nsys kernel time "
                    f"(missing top kernels: {miss_s}); refusing to extrapolate partial NCU to whole-model floor!"
                )
        else:
            # Fallback if nsys had no kernel list: weight by NCU duration_us
            for nk in ncu_data["kernels"]:
                h = nk.get("headline") or {}
                dur = float(h.get("duration_us") or 0.0)
                if dur <= 0:
                    continue
                dr = h.get("dram_pct")
                tc = h.get("tensor_pct")
                if dr is not None:
                    tot_w += dur
                    sum_dr += dur * float(dr)
                if tc is not None:
                    has_tc = True
                    sum_tc += dur * float(tc)

        if tot_w > 0:
            weighted_dram_pct = round(sum_dr / tot_w, 1)
            if has_tc:
                weighted_tc_pct = round(sum_tc / tot_w, 1)

    floor_source = "none"
    rounds_unit_mismatch = False
    if bytes_per_round_gb is not None and eff_bw > 0:
        byte_floor_ms = (bytes_per_round_gb / eff_bw) * 1000.0
        if unit == "window" and reference_ms is None and int(s.get("total_kernel_launches") or 0) >= 200 and win_ms > 5.0 * max(1e-6, byte_floor_ms):
            rounds_unit_mismatch = True
            warnings.append(
                f"ROUNDS_UNIT_MISMATCH: `--bytes-per-round {bytes_per_round_gb}` is per-round ({byte_floor_ms:.2f} ms floor), "
                f"but nsys trace has no `rounds` (unit=window, window_ms={win_ms:.2f}, launches={int(launches)}). "
                "Pass `--rounds <N>` (or re-run `nsys --rounds <N>`) so floor and reference use the same unit."
            )
        launch_floor_ms = (launches * t0_us) / 1000.0
        physical_floor_ms = min(busy_ms, byte_floor_ms + launch_floor_ms)
        floor_source = f"bytes({bytes_per_round_gb}GB)/bw({eff_bw}GB/s)+launches({launches:.0f})*{t0_us}us"
    elif weighted_dram_pct is not None and ncu_coverage_sufficient:
        physical_floor_ms = busy_ms * min(1.0, weighted_dram_pct / 100.0)
        floor_source = f"ncu_weighted_dram_pct({weighted_dram_pct}%, cov={ncu_coverage_pct}%)"
    elif not ncu_coverage_sufficient:
        physical_floor_ms = 0.0
        floor_source = f"insufficient_ncu_coverage({ncu_coverage_pct}%<60%)"
    else:
        physical_floor_ms = 0.0
        warnings.append("No `--bytes-per-round` or `--ncu` provided -> physical_floor_ms=0 (pass one to split physical_floor vs kernel_excess).")

    kernel_excess_ms = max(0.0, busy_ms - physical_floor_ms)
    unattributed_ms = ref_ms - (physical_floor_ms + kernel_excess_ms + idle_ms)
    unattr_pct = round(100.0 * abs(unattributed_ms) / max(1e-6, ref_ms), 2)
    attainable_pct = round(100.0 * physical_floor_ms / max(1e-6, ref_ms), 2) if physical_floor_ms > 0 else None
    gpu_busy_pct = round(100.0 * busy_ms / max(1e-6, win_ms), 2)

    false_sat = bool(
        ncu_coverage_sufficient
        and gpu_busy_pct >= 97.0
        and weighted_dram_pct is not None
        and weighted_dram_pct < 40.0
        and (weighted_tc_pct is None or weighted_tc_pct < 40.0)
    )
    if false_sat:
        warnings.append(
            f"FALSE_SATURATION_GPU_BUSY_99: GPU-busy={gpu_busy_pct}% looks saturated, but NCU weighted DRAM={weighted_dram_pct}% / TC={weighted_tc_pct}% -> large kernel_excess_ms!"
        )
    if unattr_pct > 25.0:
        warnings.append(
            f"UNATTRIBUTED_GT_25PCT: |unattributed|={unattr_pct}% ({unattributed_ms:+.3f} ms vs ref {ref_ms:.3f} ms) -> fix profiling/observer overhead before tuning."
        )

    if (
        unattr_pct > 25.0
        or rounds_unit_mismatch
        or (ncu_data is not None and not ncu_coverage_sufficient and (bytes_per_round_gb is None or (ncu_coverage_pct or 0.0) == 0.0))
        or any("GRAPH_KERNELS_HIDDEN" in w for w in ns.get("warnings", []))
    ):
        verdict = "DIAGNOSE"
    elif idle_ms / max(1e-6, ref_ms) > 0.05 or false_sat or (attainable_pct is not None and attainable_pct < 75.0) or (ncu_data is not None and not ncu_coverage_sufficient):
        verdict = "CONTINUE"
    elif attainable_pct is not None and attainable_pct >= 80.0:
        verdict = "PIVOT"
    else:
        verdict = "CONTINUE"

    return {
        "kind": "headroom",
        "unit": unit,
        "rounds": eff_rounds,
        "verdict": verdict,
        "reference_ms": round(ref_ms, 3),
        "physical_floor_ms": round(physical_floor_ms, 3),
        "kernel_excess_ms": round(kernel_excess_ms, 3),
        "idle_overhead_ms": round(idle_ms, 3),
        "unattributed_ms": round(unattributed_ms, 3),
        "unattributed_pct": unattr_pct,
        "gpu_busy_pct": gpu_busy_pct,
        "attainable_pct": attainable_pct,
        "constraint_tax_pct": constraint_tax_pct,
        "weighted_ncu_dram_pct": weighted_dram_pct,
        "weighted_ncu_tc_pct": weighted_tc_pct,
        "ncu_coverage_pct": ncu_coverage_pct,
        "ncu_coverage_sufficient": ncu_coverage_sufficient,
        "missing_top_kernels": missing_top_kernels[:8],
        "false_saturation_alert": false_sat,
        "floor_source": floor_source,
        "bw_source": bw_source,
        "warnings": warnings,
    }


def _priority_tier(cat: str) -> int:
    if cat.startswith(("NSYS_GPU_AUTONOMY", "NSYS_GPU_IDLE", "NSYS_PCIE", "NSYS_ALLOC", "NSYS_STAGING", "NSYS_GRAPH", "NSYS_TINY_GRID", "AUDIT_HOST_POLLING")):
        return 1
    if cat in ("AUDIT_FP_BUFFERS", "AUDIT_BANNED", "NSYS_FP_MATERIALIZATION_IN_TRACE", "NCU_FP_PIPELINE_VIOLATION") or cat.startswith("AUDIT_FP_MAT_"):
        return 2
    if cat in ("NSYS_KERNEL", "NSYS_LONG_TAIL_KERNELS", "AUDIT_DEAD_CODE"):
        return 3
    return 4


def advise_report(
    input_path: Path,
    *,
    backend: str = "cuda",
    framework: str = "auto",
    top: int = 12,
    headroom_path: Path | None = None,
    index_path: Path | None = None,
    ledger_path: Path | None = None,
) -> dict[str, Any]:
    raw = json.loads(input_path.read_text(encoding="utf-8"))
    kind = raw.get("kind")
    if not kind and "findings" in raw and "manifest_sha256" in raw:
        kind = "manifest"
    if kind == "nsys":
        manifest = build_manifest(nsys_data=raw)
    elif kind == "ncu":
        manifest = build_manifest(ncu_data=raw)
    elif kind == "audit":
        manifest = build_manifest(audit_data=raw)
    elif kind == "manifest":
        manifest = raw
    else:
        raise RuntimeError(f"Unsupported input kind for advise: {kind!r} (expected manifest/nsys/ncu/audit)")

    eff_fw = _detect_framework(manifest) if framework == "auto" else framework
    headroom = json.loads(headroom_path.read_text(encoding="utf-8")) if headroom_path else None
    recipes = load_recipe_index(index_path)
    findings = list(manifest.get("findings", []))

    # Determine strategic decision (CONTINUE / DIAGNOSE / PIVOT / STOP)
    cats = [f["category"] for f in findings]
    high_findings = [f for f in findings if f.get("severity") == "HIGH"]
    has_blind_spot = any(c in ("NSYS_GRAPH_KERNELS_HIDDEN_IN_NSYS",) for c in cats)
    has_autonomy_fail = any(c in ("NSYS_GPU_AUTONOMY", "NSYS_GPU_IDLE", "NSYS_PCIE_MEMCPY", "AUDIT_HOST_POLLING_LOOP") for c in cats)
    has_spills_or_bans = any(
        c in ("AUDIT_SPILL", "AUDIT_BANNED", "NCU_FP_PIPELINE_VIOLATION", "NSYS_FP_MATERIALIZATION_IN_TRACE")
        or c.startswith("AUDIT_FP_MAT_")
        for c in cats
    )
    hr_unattr = float((headroom or {}).get("unattributed_pct") or 0.0)
    hr_att = (headroom or {}).get("attainable_pct")
    hr_false_sat = bool((headroom or {}).get("false_saturation_alert"))
    bw_only = bool(findings) and not has_autonomy_fail and not has_spills_or_bans and not hr_false_sat and all(
        "MEMORY_BW_BOUND" in json.dumps(f) or f["category"] == "NSYS_KERNEL"
        for f in high_findings
    ) and bool(high_findings) and (kind == "ncu" or manifest.get("sources", {}).get("ncu") is not None)

    if has_blind_spot or hr_unattr > 25.0:
        decision = "DIAGNOSE"
        reason = (
            f"Unattributed headroom residual is {hr_unattr}% (>25%). Fix trace attribution / observer overhead before tuning."
            if hr_unattr > 25.0
            else "Profiler blind spot detected (e.g. CUDA Graph kernels hidden in nsys). Re-capture with `--cuda-graph-trace=node` / `--graph-profiling node` before editing."
        )
    elif not findings:
        decision = "STOP"
        reason = "0 open findings in manifest; verify 2-turn parity & multi-context matrix diff or re-profile from Step 0."
    elif hr_false_sat:
        decision = "CONTINUE"
        reason = "FALSE SATURATION: GPU-busy >= 97% but NCU DRAM/TC utilization is < 40% -> large kernel_excess_ms remains."
    elif has_autonomy_fail or has_spills_or_bans:
        decision = "CONTINUE"
        reason = "High-leverage system autonomy, idle-gap, PCIe, spill, or materialization defects remain; attack Tier-1/Tier-2 items in descending loss_ms."
    elif bw_only or (hr_att is not None and float(hr_att) >= 80.0):
        decision = "PIVOT"
        reason = "Active kernels are near attainable bandwidth floor (>=80%) with clean autonomy/spills; pivot from micro-tuning to work reduction (speculation, quantization, coarse BMMA KV pre-filter, certified Q8 head screen, epilogue fusion)."
    else:
        decision = "CONTINUE"
        reason = f"{len(high_findings)} HIGH and {len(findings) - len(high_findings)} MEDIUM findings with concrete optimization levers."

    ordered = sorted(
        findings,
        key=lambda f: (_priority_tier(f["category"]), 0 if f["severity"] == "HIGH" else 1, -float(f.get("impact_ms") or 0.0), f["id"]),
    )
    recs_out: list[dict[str, Any]] = []
    plan_agg: dict[str, dict[str, Any]] = {}
    anti_agg: dict[str, dict[str, Any]] = {}
    for f in ordered[:top]:
        m = recommend_for_finding(f, recipes, backend=backend, framework=eff_fw, max_try=3, max_anti=2)
        recs_out.append({
            "id": f["id"],
            "tier": _priority_tier(f["category"]),
            "severity": f["severity"],
            "impact_ms": f.get("impact_ms", 0.0),
            "category": f["category"],
            "title": str(f["title"])[:140],
            "try_recipes": [{"id": r["id"], "verdict": r["verdict"]} for r in m["try_recipes"]],
            "anti_warnings": [{"id": a["id"]} for a in m["anti_warnings"]],
        })
        imp = float(f.get("impact_ms") or 0.0)
        for r in m["try_recipes"]:
            ent = plan_agg.setdefault(r["id"], {"id": r["id"], "verdict": r["verdict"], "hook": r["hook"], "best_tier": 9, "combined_impact_ms": 0.0, "findings": []})
            ent["best_tier"] = min(ent["best_tier"], _priority_tier(f["category"]))
            ent["combined_impact_ms"] = round(ent["combined_impact_ms"] + imp, 3)
            if f["id"] not in ent["findings"]:
                ent["findings"].append(f["id"])
        for a in m["anti_warnings"]:
            ent = anti_agg.setdefault(a["id"], {"id": a["id"], "hook": a["hook"], "findings": []})
            if f["id"] not in ent["findings"]:
                ent["findings"].append(f["id"])

    hot_op_checklists = build_hot_op_checklists(findings, recipes, backend=backend, framework=eff_fw, top_k=8)
    for chk in hot_op_checklists:
        imp_op = float(chk.get("total_impact_ms") or 0.0)
        fids = chk.get("findings") or []
        for wr in (chk.get("win_recipes") or [])[:2]:
            ent = plan_agg.setdefault(
                wr["id"],
                {"id": wr["id"], "verdict": wr["verdict"], "hook": wr["hook"], "best_tier": 3, "combined_impact_ms": 0.0, "findings": []},
            )
            ent["best_tier"] = min(ent["best_tier"], 3)
            ent["combined_impact_ms"] = max(ent["combined_impact_ms"], round(imp_op, 3))
            for fid in fids:
                if fid not in ent["findings"]:
                    ent["findings"].append(fid)
        for ar in (chk.get("anti_recipes") or [])[:1]:
            ent = anti_agg.setdefault(ar["id"], {"id": ar["id"], "hook": ar["hook"], "findings": []})
            for fid in fids:
                if fid not in ent["findings"]:
                    ent["findings"].append(fid)

    top_action_plan = sorted(plan_agg.values(), key=lambda x: (x["best_tier"], -x["combined_impact_ms"], x["id"]))[:10]
    top_anti_traps = sorted(anti_agg.values(), key=lambda x: (-len(x["findings"]), x["id"]))[:8]

    guardrail_ids = [
        "single-launch-bytes-set-the-bandwidth-roofline",
        "ceiling-estimates-expire-when-the-tip-moves",
        "two-turn-replay-parity-and-multi-context-gate",
        "feedback-rollout-gate-length-must-match-production",
    ]
    by_id = {r["id"]: r for r in recipes}
    guardrails = [
        {"id": gid, "verdict": by_id[gid]["verdict"], "hook": by_id[gid]["hook"][:220]}
        for gid in guardrail_ids
        if gid in by_id
    ]

    rep = {
        "kind": "advice",
        "source": str(input_path),
        "backend": backend,
        "framework": eff_fw,
        "recipe_corpus_size": len(recipes),
        "decision": decision,
        "decision_reason": reason,
        "headroom": headroom,
        "finding_count": len(findings),
        "top_action_plan": top_action_plan,
        "top_anti_traps": top_anti_traps,
        "hot_op_checklists": hot_op_checklists,
        "recommendations": recs_out,
        "method_guardrails": guardrails,
    }
    return annotate_advice_with_ledger(rep, ledger_path)


# ---------------------------------------------------------------------------
# Compact CLI formatting & entrypoint (compact by default; --full expands all)
# ---------------------------------------------------------------------------

def _compact_kname(name: str, max_len: int = 64) -> str:
    """Shorten verbose C++ templated kernel names for compact terminal tables (JSON keeps full name)."""
    s = re.sub(r"^\s*(?:void|__global__)\s+", "", str(name or "")).strip()
    s = re.sub(r"(?:[A-Za-z_][A-Za-z0-9_]*::)+", "", s)
    s = s.replace("(bool)1", "1").replace("(bool)0", "0")
    s = re.sub(r"\((?:unsigned\s+)?(?:char|short|int|long(?:\s+long)?)\)", "", s)
    s = re.sub(r",\s+", ",", s)
    if len(s) > max_len:
        return s[: max_len - 3] + "..."
    return s


def _print_nsys_summary(data: dict[str, Any], top: int = 12, full: bool = False) -> None:
    g, s = data["gpu"], data["summary"]
    eff_top = 10_000 if full else top
    print(f"GPU: {g['name']} | SMs={g['sm_count']} | BW={g['bw_gb_s']} GB/s | VRAM={g['vram_gb']} GB")
    cap = data.get("capture") or {}
    if cap:
        clk = f"{cap['clocks_mhz']}MHz" if cap.get("clocks_mhz") else "unlocked"
        scores = cap.get("run_scores_ms") or []
        sc_s = f" scores={[round(float(x), 2) for x in scores]}" if scores else ""
        bim = " [BIMODAL]" if cap.get("bimodal_detected") else ""
        print(
            f"Capture: clocks={clk} | best_of={cap.get('best_of', 1)} | selected=r{cap.get('selected_run', 1)} | "
            f"median={cap.get('median_ms')}ms | cv={cap.get('robust_cv_pct')}%{sc_s}{bim}"
        )
    rnd_info = f" | Rounds={s['rounds']} ({s['ms_per_round']} ms/rnd, busy={s['busy_ms_per_round']} ms/rnd)" if s.get("rounds") else ""
    slice_info = f" | SlicedAfter={s['window_sliced_after']}" if s.get("window_sliced_after") else ""
    print(f"Window: {s['window_ms']} ms | Busy: {s['gpu_busy_ms']} ms | Idle: {s['gpu_idle_ms']} ms ({s['gpu_idle_pct']}%){rnd_info}{slice_info}")
    print(f"Launches: {s['total_kernel_launches']} ({s['distinct_kernels']} distinct) | H2D={s['h2d_calls']} D2H={s['d2h_calls']} D2D={s['d2d_calls']} Pageable={s['pageable_memcpy_calls']}")
    aut = data.get("gpu_autonomy") or {}
    if aut:
        status = "PASS" if aut.get("autonomous_pass") else f"FAIL ({', '.join(aut.get('violations', []))})"
        print(f"GPU Autonomy: {status}")
    for w in data.get("warnings", []):
        print(f"  [WARN] {w}")
    af_apis = data.get("alloc_free_apis") or {}
    if af_apis:
        parts = [f"{api}({v.get('calls')}x,{v.get('total_ms')}ms)" for api, v in sorted(af_apis.items(), key=lambda kv: -float(kv[1].get("total_ms") or 0.0))]
        print(f"  Alloc/Free APIs in Window: {', '.join(parts)}")
    tg = data.get("tiny_grid_glue_storm") or {}
    if tg.get("top_kernels"):
        lim_tg = 100 if full else 6
        print(f"  Tiny-Grid Glue Storm Top Kernels ({tg.get('launch_count')} launches, {tg.get('total_ms')} ms):")
        for tk in tg["top_kernels"][:lim_tg]:
            kn = tk["short_name"] if full else _compact_kname(tk["short_name"], 54)
            print(f"    {tk['total_ms']:6.3f}ms | {tk['calls']:4d}x avg={tk['avg_us']:5.2f}us g={tk['grid_max']:<4d} {kn}")
    k_list = data["kernels"][:eff_top]
    more_k = f" (showing {len(k_list)}/{len(data['kernels'])}; pass --full for all)" if (not full and len(data["kernels"]) > len(k_list)) else ""
    print(f"\nTop Kernels{more_k}:")
    for k in k_list:
        fl = f" [{','.join(k['flags'])}]" if k["flags"] else ""
        mpr = f" ({k['ms_per_round']}ms/r)" if "ms_per_round" in k else ""
        kn = k["short_name"] if full else _compact_kname(k["short_name"], 60)
        print(f"  {k['total_ms']:8.2f}ms{mpr} ({k['pct_kernel_time']:5.1f}%) {k['calls']:5d}x avg={k['avg_us']:6.1f}us g={k['grid_max']:<4d} r={k['regs']:<3d} {kn}{fl}")
    if data["idle_gap_chains"]:
        gap_lim = eff_top if full else min(top, 8)
        print("\nTop GPU Idle Gap Chains:")
        for gc in data["idle_gap_chains"][:gap_lim]:
            nk = gc["next_kernel"] if full else _compact_kname(gc["next_kernel"], 48)
            print(f"  {gc['total_ms']:8.2f}ms ({gc['count']:4d}x, avg={gc['avg_us']:5.1f}us, max={gc['max_us']:6.1f}us) -> {nk} <- {gc['cause_api']}")
    rules_map = data.get("nsys_builtin_rules") or {}
    if rules_map:
        parts = [f"{rn}={rv.get('count', 0)}" for rn, rv in sorted(rules_map.items())]
        print(f"\nNSYS Built-in Rules: {', '.join(parts)}")


def _print_sass_stalls(data: dict[str, Any], top: int = 5, full: bool = False, kernel_regex: str | None = None) -> None:
    eff_top = max(top, 20) if full else top
    kpat = re.compile(kernel_regex) if kernel_regex else None
    print(f"SASS Stall Attribution: {data['source']} ({data['kernel_count']} kernels, top={eff_top})")
    for k in data["kernels"]:
        if kpat and not kpat.search(k["short_name"]):
            continue
        kn = k["short_name"] if full else _compact_kname(k["short_name"], 64)
        print(f"  {kn} ({k['source_file']}, smp={k['total_samples']}):")
        for ins in k["hot_instructions"][:eff_top]:
            extras = []
            if ins["shared_wf_excessive"]:
                extras.append(f"sh_exc={ins['shared_wf_excessive']}({ins['shared_nway']}w)")
            elif ins.get("shared_nway") and float(ins["shared_nway"]) >= 2:
                extras.append(f"nway={ins['shared_nway']}w")
            if ins["global_sec_excessive"]:
                extras.append(f"gl_exc={ins['global_sec_excessive']}")
            ex_s = f" | {' '.join(extras)}" if extras else ""
            sass_s = ins["sass"] if full else ins["sass"][:64]
            print(f"    {ins['sample_pct']:5.1f}% ({ins['samples']:4d}s,{ins['top_stall']}={ins['top_stall_samples']}){ex_s} | {ins['address']} {sass_s}")


def _fmt_pct(v: Any) -> str:
    return f"{float(v):.1f}%" if v is not None else "n/a"


def _print_ncu_summary(data: dict[str, Any], top: int = 25, show_all: bool = False, kernel_regex: str | None = None) -> None:
    kpat = re.compile(kernel_regex) if kernel_regex else None
    kernels = [k for k in data["kernels"] if (not kpat or kpat.search(k["short_name"]))]
    mode_tag = "full" if show_all else "compact; pass --full for rule text/fixes"
    print(f"NCU Report: {data['source']} ({len(kernels)} kernels, {mode_tag})")
    rule_limit = 999 if show_all else 2
    for k in kernels[:(None if show_all else top)]:
        h = k["headline"]
        m = k.get("metrics") or {}
        ach_occ = h.get("achieved_occ_pct")
        if ach_occ is None:
            ach_occ = _pick_metric(m, "sm__warps_active.avg.pct_of_peak_sustained_active", "Achieved Occupancy")
        theo_occ = h.get("theoretical_occ_pct")
        if theo_occ is None:
            theo_occ = _pick_metric(m, "sm__maximum_warps_per_active_cycle_pct", "Theoretical Occupancy")
        regs = h.get("regs_per_thread")
        if regs is None:
            rv = _pick_metric(m, "launch__registers_per_thread", "Registers Per Thread")
            regs = int(rv) if rv is not None else None
        occ_s = f"{float(ach_occ):.1f}/{float(theo_occ):.1f}%" if (ach_occ is not None and theo_occ is not None) else "n/a"
        regs_s = str(regs) if regs is not None else "n/a"
        waves_s = f"{float(h['waves_per_sm']):.2f}" if h.get("waves_per_sm") is not None else "n/a"
        if h.get("mio_stall_pct") is not None and h.get("mio_stall_ratio") is not None:
            mio_s = f"{float(h['mio_stall_pct']):.1f}%({float(h['mio_stall_ratio']):.2f}x)"
        elif h.get("mio_stall_pct") is not None:
            mio_s = _fmt_pct(h.get("mio_stall_pct"))
        elif h.get("mio_stall_ratio") is not None:
            mio_s = f"{float(h['mio_stall_ratio']):.2f}x"
        else:
            mio_s = "n/a"
        kn = k["short_name"] if show_all else _compact_kname(k["short_name"], 64)
        print(
            f"  [{k['launch_id']}] {kn} | {h['duration_us']}us"
            f" SM={_fmt_pct(h.get('sm_pct'))} DRAM={_fmt_pct(h.get('dram_pct'))}"
            f" TC={_fmt_pct(h.get('tensor_pct'))} L2={_fmt_pct(h.get('l2_hit_pct'))}"
            f" occ={occ_s} regs={regs_s} waves={waves_s} MIO={mio_s} BC={h['shared_bc_ld']}"
        )
        if show_all and h.get("stall_top"):
            st_items = " ".join(f"{s['reason']}={float(s['pct']):.1f}%" for s in h["stall_top"])
            pcs_s = f" | mio_pcsamp={float(h['mio_pcsamp_pct']):.2f}%" if h.get("mio_pcsamp_pct") is not None else ""
            print(f"      Stalls: {st_items}{pcs_s}")
        rules_sorted = sorted(k.get("ncu_rules") or [], key=lambda r: -(r.get("est_speedup_pct") or 0.0))
        if show_all:
            for d in k["diagnoses"]:
                print(f"      - [{d['severity']}] {d['pattern']}: {d['evidence']} -> {d['fix']}")
            shown_rules = 0
            for r in rules_sorted:
                if shown_rules >= rule_limit:
                    break
                if r.get("est_speedup_pct") is not None:
                    print(f"      - [NCU RULE Est.{r['est_speedup_pct']:.1f}%] {r['rule']}: {r['description']}")
                    shown_rules += 1
                elif r.get("description"):
                    print(f"      - [NCU RULE {r.get('type') or 'INF'}] {r['rule']}: {r['description']}")
                    shown_rules += 1
        else:
            d_tags = [f"[{d['severity'][:4]}]{d['pattern']}({str(d.get('evidence') or '')[:42]})" for d in k["diagnoses"]]
            r_tags: list[str] = []
            for r in rules_sorted:
                if len(r_tags) >= rule_limit:
                    break
                if r.get("est_speedup_pct") is not None:
                    r_tags.append(f"{r['rule']}({r['est_speedup_pct']:.1f}%)")
                elif r.get("type") in ("OPT", "WRN") and r.get("rule"):
                    r_tags.append(r["rule"])
            parts: list[str] = []
            if d_tags:
                parts.append("diag: " + ", ".join(d_tags))
            if r_tags:
                parts.append("rules: " + ", ".join(r_tags))
            if parts:
                print("      " + " | ".join(parts))


def _print_audit_summary(data: dict[str, Any], top: int = 15, full: bool = False, kernel_regex: str | None = None) -> None:
    eff_top = 10_000 if full else top
    kpat = re.compile(kernel_regex) if kernel_regex else None
    raw_syms = [
        str(w.get("symbol") or "")
        for w in (
            *(data.get("binary_spills") or []),
            *(data.get("sass_pipe_audit") or []),
            *(data.get("imad_wide_hi_warnings") or []),
            *(data.get("mufu_offload_warnings") or []),
            *(data.get("smem_byte_wide_warnings") or []),
        )
        if not w.get("display_name") and str(w.get("symbol") or "").startswith("_Z")
    ]
    dmap = _demangle_symbols(raw_syms) if raw_syms else {}

    def _w_name(w: dict[str, Any]) -> str:
        dn = str(w.get("display_name") or "").strip()
        if dn and not dn.startswith("_Z"):
            return dn
        sym = str(w.get("symbol") or dn)
        return dmap.get(sym, sym)

    if full:
        print(json.dumps(data.get("summary", {}), indent=2))
    else:
        print("AUDIT:", json.dumps(data.get("summary", {}), separators=(",", ":")))
    if data.get("binary_spills"):
        spills_f = [sp for sp in data["binary_spills"] if (not kpat or kpat.search(_w_name(sp)) or kpat.search(str(sp.get("symbol", ""))))]
        if spills_f:
            print(f"ERROR [SPILL_GATE_FAIL] ({len(spills_f)}):")
            for sp in spills_f[:eff_top]:
                raw_nm = _w_name(sp)
                sym = raw_nm if full else _compact_kname(raw_nm, 64)
                print(f"  {sym} | REG={sp['reg']} STACK={sp['stack']}B LOCAL={sp['local']}B")
    if data.get("source_ban_hits"):
        print(f"ERROR [BANNED_PATTERN_GATE_FAIL] ({len(data['source_ban_hits'])}):")
        for bh in data["source_ban_hits"][:min(eff_top, 15)]:
            print(f"  {bh['file']}:{bh['line']} | {bh['snippet'][:90]}")
    if data.get("fp_materialization_errors"):
        print(f"ERROR [FP_MATERIALIZATION_GATE_FAIL] ({len(data['fp_materialization_errors'])} mutable FP16/FP32 intermediate(s)):")
        seen_fixes: dict[str, str] = {}
        for e in data["fp_materialization_errors"][:eff_top]:
            decl_s = f"__shared__ {e['dtype']} {e['buffer']}" if e.get("storage") == "shared" else f"{e['dtype']}* {e['buffer']}"
            print(f"  [{e['error_code']}] {e['file']}:{e['line']} {decl_s}")
            if full:
                print(f"      MATH/BIT FIX -> {e['math_int_fix']}")
            else:
                seen_fixes.setdefault(e["error_code"], e["math_int_fix"])
        if not full:
            for code, fix in seen_fixes.items():
                print(f"  MATH/BIT FIX [{code}] -> {fix}")
    if data.get("verified_ozaki_fp32_boundaries"):
        ozs = data["verified_ozaki_fp32_boundaries"]
        if full:
            print(f"Verified OZAKI_FP32_BOUNDARY SMEM tiles ({len(ozs)}):")
            for b in ozs[:eff_top]:
                print(f"  {b['file']}:{b['line']} __shared__ {b['dtype']} {b['buffer']} [reason={b['reason']}] proof={b['proof'][:90]}")
        else:
            print(f"Verified OZAKI_FP32_BOUNDARY SMEM tiles: {len(ozs)} (inspect via --full)")
    if data.get("verified_fp32_boundaries"):
        fbnds = data["verified_fp32_boundaries"]
        if full:
            print(f"Verified FP32_BOUNDARY global buffers ({len(fbnds)}):")
            for b in fbnds[:eff_top]:
                print(f"  {b['file']}:{b['line']} {b['dtype']}* {b['buffer']} [reason={b['reason']}] proof={b['proof'][:90]}")
        else:
            print(f"Verified FP32_BOUNDARY global buffers: {len(fbnds)} (inspect via --full)")
    if full and data.get("source_smem_fp_scratch"):
        print(f"Small 1D __shared__ float scalar/scale scratch ({len(data['source_smem_fp_scratch'])}):")
        for b in data["source_smem_fp_scratch"][:eff_top]:
            print(f"  {b['file']}:{b['line']} __shared__ {b['dtype']} {b['buffer']}")
    elif full and data.get("source_fp_buffers"):
        print(f"Read-only/Scale FP Buffers ({len(data['source_fp_buffers'])}):")
        for b in data["source_fp_buffers"][:eff_top]:
            print(f"  {b['file']}:{b['line']} {b['buffer']} -> {b['snippet'][:80]}")
    if data.get("dead_global_kernels"):
        dks = data["dead_global_kernels"]
        if full:
            print(f"Dead __global__ Kernels ({len(dks)}):")
            for dk in dks[:eff_top]:
                print(f"  {dk['file']}:{dk['line']} {dk['kernel']}")
        else:
            sample = ", ".join(f"{dk['kernel']}({dk['file']}:{dk['line']})" for dk in dks[:8])
            more = f" +{len(dks)-8}" if len(dks) > 8 else ""
            print(f"Dead __global__ Kernels ({len(dks)}): {sample}{more}")
    if data.get("host_polling_loops"):
        hps = data["host_polling_loops"]
        sample = ", ".join(f"{hp['file']}:{hp['line']}" for hp in hps[:8])
        print(f"Host Polling / Sleep Loops ({len(hps)}): {sample}")
    if data.get("imad_wide_hi_warnings"):
        warns = [w for w in data["imad_wide_hi_warnings"] if (not kpat or kpat.search(_w_name(w)) or kpat.search(str(w.get("symbol", ""))))]
        if warns:
            lim = eff_top if full else 5
            print(f"WARN [IMAD_WIDE_HI_CYCLE_TRADEOFF] ({len(warns)} kernel(s); 4.0c vs 1.0c FFMA; wired into manifest):")
            for w in warns[:lim]:
                raw_nm = _w_name(w)
                sym = raw_nm if full else _compact_kname(raw_nm, 56)
                print(f"  {sym} | IMAD.W/H={w['imad_wide_hi_ops']} ({w['imad_wide_hi_cycles']:.0f}c, {w['imad_wide_hi_share_pct']}%) vs FFMA={w['ffma_ops']}")
            if not full and len(warns) > lim:
                print(f"  ... (+{len(warns) - lim} more; pass --full)")
            print("  TRADEOFF -> 4.0c IMAD.W/H vs 1.0c FFMA: keep 1D scalar scaling in FFMA unless Δcyc < 0; replace `/3` with `(x*171)>>9`.")
    mwarns = [w for w in (data.get("mufu_offload_warnings") or []) if (not kpat or kpat.search(_w_name(w)) or kpat.search(str(w.get("symbol", ""))))]
    if mwarns:
        lim = eff_top if full else 5
        n_high_m = sum(1 for w in mwarns if w.get("severity") == "HIGH")
        sev_hdr = f"HIGH={n_high_m}/{len(mwarns)}" if any("severity" in w for w in mwarns) else f"{len(mwarns)} kernel(s)"
        print(f"WARN [SASS_SFU_MUFU_OFFLOAD] SASS SFU/MUFU Offload Candidates ({sev_hdr}; pass --full for per-kernel advice; wired into manifest):")
        seen_tags: set[str] = set()
        for w in mwarns[:lim]:
            raw_nm = _w_name(w)
            sym = raw_nm if full else _compact_kname(raw_nm, 56)
            w_sev = "HIGH" if w.get("severity") == "HIGH" else ("MED " if w.get("severity") == "MEDIUM" else "")
            sev_pref = f"[{w_sev}] " if w_sev else ""
            bd_d = w.get("mufu_breakdown") or {}
            bd = ",".join(f"{k}={v}" for k, v in bd_d.items())
            f2i = int(w.get("scalar_f2i_i2f_ops") or 0)
            tags: list[str] = []
            if bd_d.get("EX2", 0) > 0 and bd_d.get("RCP", 0) > 0:
                tags.append("EX2+RCP->tanh")
            if bd_d.get("EX2", 0) > 0:
                tags.append("EX2")
            if bd_d.get("RCP", 0) > 0:
                tags.append("RCP")
            if bd_d.get("RSQ", 0) > 0:
                tags.append("RSQ")
            if f2i > 0:
                tags.append("VQ_MUFU")
            seen_tags.update(tags)
            tag_s = f" [{','.join(tags)}]" if tags else ""
            print(f"  {sev_pref}{sym} | MUFU={w['mufu_ops']}({bd}) {w['mufu_share_pct']}% | F2I/I2F={f2i}{tag_s}")
            if full:
                print(f"    -> {w['advice']}")
        if not full:
            if len(mwarns) > lim:
                print(f"  ... (+{len(mwarns) - lim} more; pass --full)")
            short_fixes: list[str] = []
            if "EX2+RCP->tanh" in seen_tags:
                short_fixes.append("EX2+RCP: tanh.approx (+86.8%)")
            if "EX2" in seen_tags:
                short_fixes.append("EX2: Cody-Waite 0x4B400000 (+46.3%, 0 F2I)")
            if "RCP" in seen_tags:
                short_fixes.append("RCP: 0x7EF311C2u+2NR (+46.7%)")
            if "RSQ" in seen_tags:
                short_fixes.append("RSQ: 0x5F375A86u+2NR (+23.1%)")
            if "VQ_MUFU" in seen_tags:
                short_fixes.append("VQ_MUFU: F2IP/I2FP or +12582912.0f")
            if short_fixes:
                print("  OFFLOAD -> " + " | ".join(short_fixes))
    bwarns = [w for w in (data.get("smem_byte_wide_warnings") or []) if (not kpat or kpat.search(_w_name(w)) or kpat.search(str(w.get("symbol", ""))))]
    if bwarns:
        lim = eff_top if full else 5
        print(f"WARN [SMEM_BYTE_WIDE_ACCESS] Byte-wide SMEM LDS.S8/U8/STS.U8 ({len(bwarns)} kernel(s); 4x lower BW + bank conflicts; BAN-11):")
        for w in bwarns[:lim]:
            raw_nm = _w_name(w)
            sym = raw_nm if full else _compact_kname(raw_nm, 56)
            print(f"  {sym} | LDS.8={w['lds_byte_ops']} STS.8={w['sts_byte_ops']}")
        print("  FIX -> Pack 4x int8 into uint32_t (LDS.32 + PRMT/dp4a) or 16x int8 into uint4/LDSM.x4 (LDS.128) with XOR swizzle or +4B/+16B pad.")
    if full and data.get("sass_pipe_audit"):
        pipe_rows = [r for r in data["sass_pipe_audit"] if (not kpat or kpat.search(_w_name(r)) or kpat.search(str(r.get("symbol", ""))))]
        if pipe_rows:
            print(f"\nSASS Pipe-Cycle Breakdown (top {eff_top}):")
            for r in pipe_rows[:eff_top]:
                sym = _w_name(r)
                print(
                    f"  {sym} | est_cyc={r['est_pipe_cycles']:.0f} "
                    f"FFMA={r['ffma_ops']} INT32={r['int32_ops']} IMAD.W/H={r['imad_wide_hi_ops']}({r['imad_wide_hi_share_pct']}%) "
                    f"I2F/F2I={r['conv_ops']} MUFU={r['mufu_ops']} TC_INT={r['tc_int_ops']} BAR={r['bar_sync_ops']}"
                )


def _print_manifest(m: dict[str, Any], top: int | None = None, severities: set[str] | None = None, category_substr: str | None = None, full: bool = False) -> None:
    print(f"Manifest SHA-256: {m['manifest_sha256']} | Findings: {m['finding_count']} (grouped={m.get('grouped', False)})")
    rows = m["findings"]
    if severities:
        rows = [f for f in rows if f["severity"] in severities]
    if category_substr:
        cl = category_substr.lower()
        rows = [f for f in rows if cl in f["category"].lower() or cl in f["title"].lower()]
    if top is not None and not full:
        rows = rows[:top]
    for f in rows:
        imp = f"{f['impact_ms']:7.2f}ms" if f["impact_ms"] > 0 else "  static "
        rec = f.get("recommended_recipes") or {}
        rec_tag = ""
        if full:
            if rec.get("try"):
                rec_tag += f" | TRY: {', '.join(rec['try'][:2])}"
            if rec.get("avoid"):
                rec_tag += f" | AVOID: {rec['avoid'][0]}"
            title = f["title"]
        else:
            if rec.get("try"):
                rec_tag += f" | TRY:{rec['try'][0]}"
            title = str(f["title"])
            if len(title) > 95:
                title = title[:92] + "..."
        print(f"  {f['id']} [{f['severity']:4s}] {imp} | {f['category']:20s} | {title}{rec_tag}")


def _print_recipes(rows: list[dict[str, Any]], total: int) -> None:
    print(f"Matched {len(rows)} recipe(s) (corpus={total}):")
    for r in rows:
        sc = f" score={r['bm25_score']}" if "bm25_score" in r else ""
        print(f"  [{r['verdict']:11s}] [{r['backend']:10s}] {r['op']:26s} | {r['bottleneck']:24s} | {r['id']}{sc}")
        desc = r.get("snippet") or r["hook"]
        print(f"      -> {desc[:165]}")


def _print_headroom(h: dict[str, Any]) -> None:
    print(f"4-Bucket Headroom Ledger ({h.get('unit', 'ms')}, rounds={h.get('rounds')}) | Verdict: {h.get('verdict', 'n/a')}")
    unattr_ms = float(h.get("unattributed_ms") or 0.0)
    print(
        f"  Ref={h.get('reference_ms')} ms = PhysicalFloor({h.get('physical_floor_ms')} ms) + "
        f"KernelExcess({h.get('kernel_excess_ms')} ms) + Idle({h.get('idle_overhead_ms')} ms) + "
        f"Unattributed({unattr_ms:+.3f} ms / {h.get('unattributed_pct')}%)"
    )
    print(
        f"  GPU-Busy={h.get('gpu_busy_pct')}% | Attainable={h.get('attainable_pct')}% | "
        f"NCU-DRAM={h.get('weighted_ncu_dram_pct')}% | NCU-TC={h.get('weighted_ncu_tc_pct')}% | "
        f"NCU-Cov={h.get('ncu_coverage_pct')}% | FalseSaturation={h.get('false_saturation_alert')} | FloorSource={h.get('floor_source')}"
    )
    for w in h.get("warnings", []):
        print(f"  [WARN] {w}")


def _print_advice(rep: dict[str, Any], full: bool = False) -> None:
    mode_tag = "full" if full else "compact; pass --full for per-finding breakdown"
    print(
        f"Advisory Decision: {rep['decision']} | Backend: {rep['backend']} | "
        f"Framework: {rep.get('framework', 'auto')} | Findings: {rep['finding_count']} ({mode_tag})"
    )
    print(f"Reason: {rep['decision_reason']}")
    if rep.get("headroom"):
        _print_headroom(rep["headroom"])
    plan_lim = 8 if full else 5
    anti_lim = 6 if full else 3
    if rep.get("top_action_plan"):
        print("\nTop Action Plan:")
        for idx, act in enumerate(rep["top_action_plan"][:plan_lim], 1):
            imp = f"{act['combined_impact_ms']:6.2f}ms" if act["combined_impact_ms"] > 0 else " static "
            hook_s = act["hook"][:165] if full else act["hook"][:95]
            lw = f" [{act['ledger_warning']}]" if act.get("ledger_warning") else ""
            print(f"  {idx}. [T{act['best_tier']} {act['verdict']:4s}] {imp} ({','.join(act['findings'][:4])}) {act['id']} — {hook_s}{lw}")
    if rep.get("ledger_warnings"):
        print("\nPrior Hypothesis Ledger Warnings (do NOT repeat without meeting revisit_when):")
        for lw in rep["ledger_warnings"][: (20 if full else 5)]:
            print(f"  [!] {lw['code']} {lw['hypothesis_id']}: {lw['summary']} | revisit_when: {lw['revisit_when']}")
    if rep.get("top_anti_traps"):
        print("\nTop ANTI Traps:")
        for a in rep["top_anti_traps"][:anti_lim]:
            hook_s = a["hook"][:155] if full else a["hook"][:90]
            print(f"  ! ({','.join(a['findings'][:4])}) {a['id']} — {hook_s}")
    if rep.get("hot_op_checklists"):
        print("\nHot-Op Architectural KB Checklists (mandatory WIN + ANTI per hot op):")
        for chk in rep["hot_op_checklists"]:
            w_ids = ", ".join(r["id"] for r in chk.get("win_recipes", []))
            a_ids = ", ".join(r["id"] for r in chk.get("anti_recipes", []))
            print(f"  [{chk['op']:16s}] {chk['total_impact_ms']:7.2f}ms ({','.join(chk.get('findings', [])[:3])}) | WIN: {w_ids} | ANTI: {a_ids}")
    if full:
        print(f"\nPer-Finding Breakdown ({len(rep['recommendations'])}/{rep['finding_count']}):")
        for item in rep["recommendations"]:
            imp = f"{item['impact_ms']:7.2f} ms" if item["impact_ms"] > 0 else "  static  "
            t_ids = ", ".join(r["id"] for r in item["try_recipes"]) or "-"
            a_ids = ", ".join(a["id"] for a in item["anti_warnings"]) or "-"
            print(f"  [T{item['tier']} {item['severity']:6s}] {item['id']} {imp} | {item['category']} | {item['title']}")
            print(f"      TRY: {t_ids} | AVOID: {a_ids}")
        if rep.get("method_guardrails"):
            print("\nMandatory Method Guardrails:")
            for g in rep["method_guardrails"]:
                print(f"  * [{g['verdict']:4s}] {g['id']}: {g['hook'][:150]}")
    if rep.get("top_action_plan"):
        top_ids = " ".join(a["id"] for a in rep["top_action_plan"][:3])
        print(f"\nRead full recipes: python3 {Path(__file__).name} recipes --read {top_ids}")


def _print_ptxas_matrix(data: dict[str, Any], full: bool = False, kernel_regex: str | None = None) -> None:
    from gpu_diag_lib.ptxas_tool import _demangle_inline_text
    kpat = re.compile(kernel_regex) if kernel_regex else None
    all_rows = data.get("rows") or []
    rows = [r for r in all_rows if (not kpat or kpat.search(str(r.get("kernel", ""))) or kpat.search(str(r.get("kernel_mangled", ""))))]
    failures = [_demangle_inline_text(str(f)) for f in (data.get("failures") or [])]
    if kpat:
        failures = [f for f in failures if kpat.search(f)]
    status = "PASS" if data.get("passed") else f"FAIL ({len(failures)} failure(s))"

    def _fmt_row(r: dict[str, Any]) -> str:
        raw_k = _demangle_inline_text(str(r["kernel"]))
        kn = raw_k if full else _compact_kname(raw_k, 48)
        viol = f" [FAIL: {','.join(r['violations'])}]" if r.get("violations") else ""
        swarn = f" [WARN: {','.join(r['sync_warnings'])}]" if (r.get("sync_warnings") and not r.get("violations")) else ""
        bar_s = f" bar={r['barriers']}" if r.get("barriers") is not None else ""
        ni_n = int(r.get("noinline_allowed_calls") or 0)
        ni_s = f" noinline={ni_n}" if ni_n > 0 else ""
        return (
            f"  {r['arch']:7s} | reg={r['regs']:3d} stk={r['stack_bytes']:3d}B spl={r['spill_stores']}/{r['spill_loads']} "
            f"stl/ldl={r['stl']}/{r['ldl']} smem={r['static_smem_bytes']:6d}B{bar_s}{ni_s} "
            f"cta={r.get('ctas_per_sm', 0):2d} ({r.get('occupancy_pct', 0):4.1f}%) | {kn}{viol}{swarn}"
        )

    if full or len(rows) <= 8:
        print(f"PTXAS Cross-Rung Matrix: {data.get('source')} | {status} | {data.get('row_count', len(rows))} row(s)")
        for r in rows:
            print(_fmt_row(r))
        for fl in failures[: (200 if full else 10)]:
            print(f"  [FAIL] {fl}")
        return

    # Compact per-arch rollup (prevents 200..1200-row token floods on multi-kernel TUs)
    by_arch: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_arch.setdefault(str(r.get("arch", "?")), []).append(r)
    print(
        f"PTXAS Cross-Rung Matrix: {data.get('source')} | {status} | "
        f"{data.get('row_count', len(rows))} row(s) across {len(by_arch)} arch(s) (compact; pass --full for all rows)"
    )
    for arch, arows in by_arch.items():
        max_reg = max((int(r.get("regs", 0)) for r in arows), default=0)
        max_stk = max((int(r.get("stack_bytes", 0)) for r in arows), default=0)
        tot_spl_st = sum(int(r.get("spill_stores", 0)) for r in arows)
        tot_spl_ld = sum(int(r.get("spill_loads", 0)) for r in arows)
        max_smem = max((int(r.get("static_smem_bytes", 0)) for r in arows), default=0)
        min_occ = min((float(r.get("occupancy_pct", 0.0)) for r in arows), default=0.0)
        n_fail = sum(1 for r in arows if r.get("violations"))
        print(
            f"  {arch:7s} | kernels={len(arows):3d} | max_reg={max_reg:3d} | max_stk={max_stk:3d}B | "
            f"spl={tot_spl_st}/{tot_spl_ld} | max_smem={max_smem:6d}B | min_occ={min_occ:4.1f}% | fails={n_fail}"
        )
    failing_rows = [r for r in rows if r.get("violations")]
    if failing_rows:
        def _viol_prio(r: dict[str, Any]) -> int:
            vs = ",".join(str(v) for v in (r.get("violations") or []))
            if "COMPILE_FAILED" in vs:
                return 0
            if any(k in vs for k in ("STACK(", "SPILL(", "SASS_SPILL", "SHFL_TRAMPOLINE_SPILL")):
                return 1
            return 2

        ordered = sorted(failing_rows, key=lambda r: (_viol_prio(r), str(r.get("arch", ""))))
        picked: list[dict[str, Any]] = []
        picked_ids: set[int] = set()
        # Pass 1: always include high-priority failures (COMPILE_FAILED / STACK / SPILL) first
        for r in ordered:
            if _viol_prio(r) <= 1 and len(picked) < 12:
                picked.append(r)
                picked_ids.add(id(r))
        # Pass 2: guarantee >=1 failing row per distinct failing arch
        seen_archs = {str(r.get("arch", "")) for r in picked}
        for r in ordered:
            if id(r) in picked_ids:
                continue
            ar = str(r.get("arch", ""))
            if ar not in seen_archs and len(picked) < 12:
                picked.append(r)
                picked_ids.add(id(r))
                seen_archs.add(ar)
        # Pass 3: fill remaining slots up to 12 in original priority order
        for r in ordered:
            if id(r) not in picked_ids and len(picked) < 12:
                picked.append(r)
                picked_ids.add(id(r))
        for r in picked:
            print(_fmt_row(r))
        if len(failing_rows) > len(picked):
            print(f"  ... (+{len(failing_rows) - len(picked)} more failing row(s); pass --full or inspect JSON)")
        compile_fails = [fl for fl in failures if "COMPILE_FAILED" in str(fl)]
        for fl in compile_fails[:6]:
            print(f"  [FAIL] {fl}")
    elif failures:
        for fl in failures[:10]:
            print(f"  [FAIL] {fl}")


def _print_faial(data: dict[str, Any], full: bool = False) -> None:
    cw_list = data.get("cost_warnings") or []
    if not data.get("passed"):
        status = f"FAIL ({len(data.get('failures') or [])} failure(s))"
    elif cw_list:
        status = f"WARN ({len(cw_list)} cost warning(s))"
    else:
        status = "PASS"
    meta = data.get("ast_meta") or {}
    dk = data.get("docker") or {}
    fold_s = f" | folded={meta.get('folded_constants', 0)}" if data.get("fold_constexpr") else ""
    dk_s = f" | docker={dk.get('reuse_mode')}{'(reused)' if dk.get('container_reused') else ''}" if dk else ""
    print(f"Faial ({data.get('mode')}): {data.get('source')} | {status} | kernels={len(data.get('kernels_analyzed') or [])}{fold_s}{dk_s}")
    drf = data.get("drf")
    if drf:
        print(f"  DRF: {drf['verdict']} ({drf['elapsed_ms']}ms, rc={drf['exit_code']}, kernels={len(drf.get('kernels') or [])})")
    for m, cr in (data.get("cost") or {}).items():
        sym_n = int(cr.get("symbolic_nonzero_count") or 0)
        max_v = cr.get("max_numeric_cost")
        cost_disp = f"max={max_v}+symbolic({sym_n})" if (sym_n > 0 and max_v is not None) else (f"symbolic({sym_n})" if sym_n > 0 else f"max={max_v}")
        print(f"  COST[{m}]: {cr['verdict']} ({cost_disp}, {cr['elapsed_ms']}ms, kernels={len(cr.get('kernels') or [])})")
        if full:
            for kc in cr.get("kernels") or []:
                extra = ""
                if kc.get("hardware_warp_size"):
                    extra += f" [hw_ws={kc['hardware_warp_size']}, raw_ws32={kc.get('raw_ws32_cost')}]"
                if kc.get("overfetch_ratio") is not None:
                    extra += f" [{kc['sectors_per_access']}/{kc['ideal_sectors_per_access']}={kc['overfetch_ratio']}x]"
                print(f"    {kc.get('kernel')}: {kc.get('total_cost') or kc.get('error')}{extra}")
    if full or not data.get("passed") or cw_list:
        for n in (data.get("notes") or [])[:5]:
            print(f"  [NOTE] {n}")
    for cw in cw_list[:10]:
        print(f"  [WARN] {cw}")
    for fl in (data.get("failures") or [])[:10]:
        print(f"  [FAIL] {fl}")


def _print_docker_report(data: dict[str, Any], full: bool = False) -> None:
    kind = data.get("kind")
    if kind == "docker_status":
        print(
            f"Docker Status: daemon_ready={data.get('daemon_ready')} | reuse={data.get('reuse_default')} "
            f"(ttl={data.get('ttl_default_secs')}s, auto_build={data.get('auto_build_default')})"
        )
        if data.get("daemon_error"):
            print(f"  [ERR] {data['daemon_error']}")
        for im in data.get("images") or []:
            print(
                f"  image {im['target']:12s}: {im['state']:7s} | {im['image']} "
                f"({im['size_mb']:.1f} MB, sha={im.get('context_sha256') or 'none'}/{im.get('expected_sha256')})"
            )
        wcs = data.get("warm_containers") or []
        print(f"  warm containers: {len(wcs)}")
        for c in wcs:
            print(f"    - {c.get('name') or c.get('id')} [{c.get('status')}] target={c.get('target')} role={c.get('role')} img={c.get('image')}")
            if full and c.get("mounts"):
                print(f"      mounts: {', '.join(c['mounts'][:6])}")
        if data.get("reaped_dead"):
            print(f"  reaped dead: {', '.join(data['reaped_dead'])}")
    else:
        print(json.dumps(data, indent=2, ensure_ascii=False))


def _print_sanitize(data: dict[str, Any], full: bool = False) -> None:
    status = "PASS" if data.get("passed") else f"FAIL (total_errors={data.get('total_errors')})"
    print(f"Compute-Sanitizer (4-tool): {status} | cmd={' '.join(data.get('command') or [])[:80]}")
    for tname, tr in (data.get("tools") or {}).items():
        st = "PASS" if tr.get("passed") else f"FAIL(err={tr.get('errors')},rc={tr.get('exit_code')})"
        print(f"  {tname:10s}: {st} ({tr.get('elapsed_ms')}ms)")
        if full or not tr.get("passed"):
            for s in tr.get("sample_errors") or []:
                print(f"    {s[:140]}")


def _print_hygiene(data: dict[str, Any], full: bool = False) -> None:
    status = "PASS" if data.get("passed") else f"FAIL ({len(data.get('violations') or [])} violation(s))"
    print(f"CUDA Hygiene ({data.get('files_checked')} files): {status} | {json.dumps(data.get('summary') or {}, separators=(',', ':'))}")
    if full:
        for fs in data.get("file_stats") or []:
            print(f"  {fs['file']:32s} LOC={fs['loc']:4d}/{fs['limit']:4d} non_ascii={fs['non_ascii_lines']} arch_if={fs['arch_ifdef_lines']} bans={fs['ban_hits']}")
    for v in (data.get("violations") or [])[: (100 if full else 12)]:
        print(f"  [{v['severity']:6s}] {v['rule']} {v['file']}:{v['line']} | {v['snippet'][:110]}")


def _print_sync_check(data: dict[str, Any], full: bool = False) -> None:
    status = "PASS" if data.get("passed") else f"FAIL ({data.get('cta_barrier_divergence_count', 0)} CTA div, {data.get('warp_collective_warning_count', 0)} warp warn)"
    print(
        f"Sync Check (LLVM UniformityAnalysis, {data.get('arch', '?')}): {data.get('source')} | {status} | "
        f"funcs={data.get('functions_analyzed', 0)} ({data.get('elapsed_ms', 0)}ms)"
    )
    if data.get("error"):
        print(f"  [ERR] {data['error']}")
    if data.get("compile_error"):
        print(f"  [ERR] COMPILE_FAILED: {data['compile_error']}")
    for f in (data.get("findings") or [])[: (100 if full else 12)]:
        loc = f" ({Path(f['file']).name}:{f['line']})" if f.get("file") and f.get("line") else ""
        print(f"  [{f['severity']:6s}] {f['rule']} {f['function']}{loc} | {f['message']}")
        if full and f.get("ir"):
            print(f"           IR: {f['ir']}")
    if full:
        for fn in data.get("functions") or []:
            print(
                f"  fn {fn['function']}: cta_div={fn['cta_barrier_divergences']} "
                f"warp_warn={fn['warp_collective_warnings']} named_bar_div={fn['named_barriers_in_divergent_cfg']} "
                f"div_branches={fn.get('divergent_branch_count', 0)}"
            )


def _print_sass_verify(data: dict[str, Any], full: bool = False) -> None:
    status = "PASS" if data.get("passed") else f"FAIL ({data.get('failure_count', 0)} failure(s))"
    print(
        f"SASS Verify: {data.get('binary')} | {status} | funcs={data.get('matched_function_count', 0)} "
        f"insns={data.get('total_insns_scanned', 0)}"
    )
    for c in data.get("checks") or []:
        st = "PASS" if c.get("passed") else "FAIL"
        req_hits = {k: v for k, v in {**(c.get("require_any_hits") or {}), **(c.get("require_all_hits") or {})}.items() if v > 0}
        forb_hits = {k: v for k, v in (c.get("forbid_any_hits") or {}).items() if v > 0}
        extra = f" req={req_hits}" if req_hits else ""
        if forb_hits:
            extra += f" FORBID={forb_hits}"
        print(f"  [{st:4s}] {c['method']}{extra}")
        if not c.get("passed") or full:
            for r in c.get("reasons") or []:
                print(f"         reason: {r}")
            if full and c.get("note"):
                print(f"         note:   {c['note']}")


def _print_kb_lint(data: dict[str, Any], full: bool = False) -> None:
    status = "PASS" if data.get("passed") else f"FAIL ({data.get('error_count', 0)} error(s))"
    st = data.get("stats") or {}
    print(
        f"KB Lint: {status} | indexed={st.get('indexed_recipes', 0)} files={st.get('recipe_files', 0)} "
        f"leaks={st.get('banned_leak_hits', 0)} broken_links={st.get('broken_cross_links', 0)} "
        f"doc_mismatch={st.get('doc_count_mismatches', 0)} portability={st.get('portability_violations', 0)}"
    )
    for e in (data.get("errors") or [])[: (200 if full else 15)]:
        print(f"  [ERR] {e}")
    for w in (data.get("warnings") or [])[: (50 if full else 5)]:
        print(f"  [WARN] {w}")


def _print_route_sim(data: dict[str, Any], full: bool = False) -> None:
    policies = ("random", "static", "oracle", "lru", "heat", "belady")
    print(
        f"MoE Route Simulator: {data.get('source')} | layers={data.get('layer_count')} | "
        f"avg_eff={data.get('avg_effective_experts')} (skew={data.get('avg_skew_ratio')}) | Verdict: {data.get('verdict')}"
    )
    print(f"{'layer':>5} {'N':>5} {'S':>5} {'eff':>7} " + " ".join(f"{k:>7}" for k in policies))
    rows = list((data.get("layers") or {}).values())
    if full or len(rows) <= 12:
        for r in rows:
            print(
                f"{r['layer']:>5} {r['experts']:>5} {r['slots']:>5} {r['effective_experts']:>7.1f} "
                + " ".join(f"{r[k] * 100:>6.1f}%" for k in policies)
            )
    agg = data.get("all") or {}
    print(f"{'ALL':>5} {'':>5} {'':>5} {'':>7} " + " ".join(f"{agg.get(k, 0.0) * 100:>6.1f}%" for k in policies))
    print(
        f"  moves/tok (all layers): lru={agg.get('lru_moves_per_token')}, "
        f"heat={agg.get('heat_moves_per_token')}, belady={agg.get('belady_moves_per_token')}"
    )
    print(
        f"  static - random = {data.get('static_minus_random_pts'):+.2f} pts | "
        f"live headroom (belady - heat) = {data.get('live_cache_headroom_pts'):+.2f} pts"
    )
    print(f"  Hint: {data.get('hint')}")


def _print_ablate(data: dict[str, Any], full: bool = False) -> None:
    ch = data.get("champion") or {}
    st = ch.get("stats") or {}
    status = "ALL_HELPED" if data.get("all_helped") else f"REVIEW_NEEDED (harmful/noop={len(data.get('harmful_or_noop') or [])}, failed={len(data.get('failed_variants') or [])})"
    print(
        f"Single-Method Ablation: {status} | champion={ch.get('median_ms')} ms "
        f"(cv={st.get('robust_cv_pct')}%, iters={data.get('iters')}, noise={data.get('noise_threshold_pct')}%)"
    )
    for a in data.get("attributions") or []:
        if a.get("status") == "FAILED":
            print(f"  [FAILED    ] {a['method']:28s} | {a.get('error', '')[:100]}")
            continue
        fl = f" [{a['flag']}]" if a.get("flag") else ""
        print(
            f"  [{a['status']:10s}] {a['method']:28s} | ablated={a['ablated_ms']:8.3f} ms | "
            f"attr={a['attribution_ms']:+8.3f} ms ({a['attribution_pct']:+6.2f}%){fl}"
        )
        if full and a.get("stats"):
            ast = a["stats"]
            print(f"               cv={ast.get('robust_cv_pct')}% spread={ast.get('spread_pct')}% bimodal={ast.get('bimodal')}")


def _print_proof_packet(data: dict[str, Any], full: bool = False) -> None:
    git = data.get("git") or {}
    print(
        f"Proof Packet ({data.get('schema_version')}): status={str(data.get('status')).upper()} | "
        f"workload={data.get('workload')} | git={str(git.get('commit_sha', '?'))[:12]} dirty={git.get('dirty')}"
    )
    print(f"  Claim: {data.get('claim')}")
    for g in data.get("gates") or []:
        st = "PASS" if g.get("passed") else "FAIL"
        req = "*" if g.get("required_for_verdict") else " "
        print(f"  [{st:4s}]{req} {g['name']:28s} | {g.get('detail', '')}")
    if data.get("not_proven"):
        print(f"  Not Proven ({len(data['not_proven'])}):")
        for np_item in data["not_proven"][: (50 if full else 10)]:
            print(f"    - {np_item}")


def _print_triage(data: dict[str, Any], full: bool = False) -> None:
    print(
        f"Triage Pipeline ({data.get('out_dir')}): Decision={data.get('decision')} | "
        f"Findings={data.get('finding_count')} | Headroom={data.get('headroom_verdict')} "
        f"(Att={data.get('attainable_pct')}%, NCU-Cov={data.get('ncu_coverage_pct')}%)"
    )
    print(f"  Reason: {data.get('decision_reason')}")
    if data.get("ledger_warnings"):
        print(f"  Ledger warnings:  {len(data['ledger_warnings'])} prior LOSE/NOISE match(es) — check diag_advice.json!")
    if data.get("top_try_recipes"):
        print(f"  Top TRY recipes:  {', '.join(data['top_try_recipes'])}")
    if data.get("top_anti_recipes"):
        print(f"  Top ANTI traps:   {', '.join(data['top_anti_recipes'])}")
    print(f"  Next gate:        {data.get('next_cmd')}")
    cards = data.get("recipe_cards") or []
    if full and cards:
        for rc in cards:
            print(f"\n=== RECIPE: {rc['id']} ===\n{rc['content'][:2000]}")
    elif data.get("top_try_recipes"):
        top_ids = " ".join(data["top_try_recipes"][:3])
        print(f"  Read recipes:     python3 {Path(__file__).name} recipes --read {top_ids}")


def _show_json_report(
    path: Path,
    top: int = 25,
    severity: str | None = None,
    category: str | None = None,
    section: str | None = None,
    show_all: bool = False,
    kernel_regex: str | None = None,
) -> None:
    data = _load_json_report(path)
    kind = data.get("kind")
    if not kind and "findings" in data and "manifest_sha256" in data:
        kind = "manifest"
    expand_all = show_all or (section is not None and section.strip().lower() == "all")
    eff_top = 10_000 if expand_all else top
    if kind == "nsys":
        _print_nsys_summary(data, top=eff_top, full=expand_all)
        if expand_all:
            if data.get("memcpy_summary"):
                print("\nMemcpy Summary:")
                for mc in data["memcpy_summary"]:
                    print(f"  {mc}")
            if data.get("runtime_sync_apis"):
                print("\nRuntime Sync/API Summary:")
                for api in data["runtime_sync_apis"]:
                    print(f"  {api}")
    elif kind == "ncu":
        _print_ncu_summary(data, top=eff_top, show_all=expand_all, kernel_regex=kernel_regex)
    elif kind in ("sass_stalls", "sass_conflicts"):
        _print_sass_stalls(data, top=(20 if expand_all else min(top, 10)), full=expand_all, kernel_regex=kernel_regex)
    elif kind == "manifest":
        sevs = {s.strip().upper() for s in severity.split(",") if s.strip()} if severity else None
        _print_manifest(data, top=(None if expand_all else top), severities=sevs, category_substr=category, full=expand_all)
    elif kind == "advice":
        _print_advice(data, full=expand_all)
    elif kind == "headroom":
        _print_headroom(data)
    elif kind == "audit":
        _print_audit_summary(data, top=eff_top, full=expand_all, kernel_regex=kernel_regex)
    elif kind == "ptxas_matrix":
        _print_ptxas_matrix(data, full=expand_all, kernel_regex=kernel_regex)
    elif kind == "faial":
        _print_faial(data, full=expand_all)
    elif kind == "sanitize":
        _print_sanitize(data, full=expand_all)
    elif kind == "hygiene":
        _print_hygiene(data, full=expand_all)
    elif kind == "sync_check":
        _print_sync_check(data, full=expand_all)
    elif kind == "triage":
        _print_triage(data, full=expand_all)
    elif kind == "sass_verify":
        _print_sass_verify(data, full=expand_all)
    elif kind == "kb_lint":
        _print_kb_lint(data, full=expand_all)
    elif kind == "route_sim":
        _print_route_sim(data, full=expand_all)
    elif kind == "ablate":
        _print_ablate(data, full=expand_all)
    elif kind == "proof_packet":
        _print_proof_packet(data, full=expand_all)
    elif kind in ("docker_status", "docker_build", "docker_ensure", "docker_warm", "docker_down", "docker_prune"):
        _print_docker_report(data, full=expand_all)
    else:
        print(json.dumps(data, indent=2, ensure_ascii=False))


def _write_json_with_hint(out_path: Path, data: dict[str, Any]) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    kind = data.get("kind", "json")
    print(f"[gpu_diag] Wrote {out_path} (kind={kind}). Inspect via: python3 {Path(__file__).name} show {out_path}", file=sys.stderr)


def main() -> int:
    ap = argparse.ArgumentParser(description="Universal GPU profiler triage & 100%% coverage gate CLI.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_ns = sub.add_parser("nsys", help="Exhaustively analyze .nsys-rep or .sqlite trace.")
    p_ns.add_argument("input", type=Path)
    p_ns.add_argument("--out", "--json-out", dest="out", type=Path, default=None)
    p_ns.add_argument("--min-pct", type=float, default=0.5)
    p_ns.add_argument("--gap-us", type=float, default=10.0)
    p_ns.add_argument("--window-start-ms", type=float, default=None)
    p_ns.add_argument("--window-end-ms", type=float, default=None)
    p_ns.add_argument("--after-kernel", type=str, default=None)
    p_ns.add_argument("--auto-decode", action="store_true", help="Auto-slice window after init/repack kernels to isolate decode.")
    p_ns.add_argument("--rounds", type=int, default=None, help="Decode rounds in window (computes ms/round and calls/round).")
    p_ns.add_argument("--ban-regex", type=str, default=None)
    p_ns.add_argument("--nsys-rules", action="store_true")
    p_ns.add_argument("--full", action="store_true", help="Print full untruncated kernel/gap tables instead of compact digest.")

    p_nc = sub.add_parser("ncu", help="Analyze one or more .ncu-rep/.ncu-repz/.csv files with automatic bottleneck triage.")
    p_nc.add_argument("inputs", type=Path, nargs="+")
    p_nc.add_argument("--out", "--json-out", dest="out", type=Path, default=None)
    p_nc.add_argument("--kernel", type=str, default=None)
    p_nc.add_argument("--per-launch", action="store_true")
    p_nc.add_argument("--kv-bytes", type=float, default=None, help="Theoretical single-pass KV bytes for exact KV_GQA_MULTI_READ (>1.5x) detection.")
    p_nc.add_argument("--full", action="store_true", help="Print full fix hints and NCU rule descriptions instead of compact 2-line digest.")

    p_nscap = sub.add_parser("nsys-capture", help="Clock-locked nsys capture (--cuda-graph-trace=node, --best-of N) with automatic JSON analysis.")
    p_nscap.add_argument("-o", "--out", type=Path, required=True, help="Output base path for .nsys-rep.")
    p_nscap.add_argument("--json-out", type=Path, default=None, help="Output path for parsed diag_nsys.json.")
    p_nscap.add_argument("--clocks", type=int, default=None, help="Optional SM clock lock MHz (try/finally unlocked).")
    p_nscap.add_argument("--best-of", type=int, default=1, help="Capture N fresh-process runs and select median run (default: 1).")
    p_nscap.add_argument("--max-cv", type=float, default=None, help="Fail closed (exit 1) if best-of-N robust_cv (%%) exceeds threshold or bimodal regime is detected.")
    p_nscap.add_argument("--cooldown", type=float, default=0.0, help="Cooldown seconds between fresh-process runs (default: 0).")
    p_nscap.add_argument("--no-gpu-lock", action="store_true", help="Disable cross-process fcntl GPU lock.")
    p_nscap.add_argument("--gpu", type=int, default=0, help="GPU index for cross-process lock (default: 0).")
    p_nscap.add_argument("--trace", type=str, default="cuda,nvtx,osrt")
    p_nscap.add_argument("--cuda-graph-trace", choices=["node", "graph"], default="node", help="CUDA graph trace granularity (`node` for per-kernel detail, `graph` for lower overhead on huge graphs).")
    p_nscap.add_argument("--timeout", type=int, default=300, help="Per-run timeout in seconds (default: 300; kills process group on timeout).")
    p_nscap.add_argument("--auto-decode", action="store_true")
    p_nscap.add_argument("--after-kernel", type=str, default=None)
    p_nscap.add_argument("--rounds", type=int, default=None)
    p_nscap.add_argument("--ban-regex", type=str, default=None)
    p_nscap.add_argument("--no-nsys-rules", action="store_true")
    p_nscap.add_argument("--full", action="store_true")
    p_nscap.add_argument("target_cmd", nargs=argparse.REMAINDER, help="Target command after `--`.")

    p_cap = sub.add_parser("ncu-capture", help="Capture 1..N NCU reports (repeatable -k or --from-nsys) with C++ template translation & optional auto-merge.")
    p_cap.add_argument("-o", "--out", type=Path, required=True, help="Output base path (single kernel) or directory (multi-kernel).")
    p_cap.add_argument("-k", "--kernel", action="append", default=[], help="Repeatable kernel base name, C++ template (`k<64, true>`), or regex.")
    p_cap.add_argument("--from-nsys", type=Path, default=None, help="Auto-select hot kernels from diag_nsys.json until --min-cov-pct is reached.")
    p_cap.add_argument("--top", type=int, default=8, help="Max kernels to capture with --from-nsys (default: 8).")
    p_cap.add_argument("--min-cov-pct", type=float, default=75.0, help="Target NSYS kernel coverage %% for --from-nsys (default: 75.0).")
    p_cap.add_argument("--raw-regex", action="store_true", help="Pass `-k` straight through to `ncu -k regex:<k>` without template auto-translation.")
    p_cap.add_argument("-c", "--launch-count", type=int, default=1)
    p_cap.add_argument("-s", "--launch-skip", type=int, default=None)
    p_cap.add_argument("--set", dest="ncu_set", type=str, default="full")
    p_cap.add_argument("--metrics", type=str, default=None, help="Optional metric list instead of `--set` (faster targeted probe).")
    p_cap.add_argument("--clock-control", type=str, default="none")
    p_cap.add_argument("--clocks", type=int, default=None, help="Optional SM clock lock MHz (try/finally unlocked).")
    p_cap.add_argument("--no-sudo", action="store_true")
    p_cap.add_argument("--json-out", type=Path, default=None, help="Auto-merge all captured .ncu-repz into this diag_ncu.json.")
    p_cap.add_argument("--allow-missing", action="store_true", help="Do not fail batch capture if a selected kernel matched 0 launches.")
    p_cap.add_argument("--timeout", type=int, default=300, help="Per-kernel capture timeout in seconds (default: 300).")
    p_cap.add_argument("--no-gpu-lock", action="store_true", help="Disable cross-process fcntl GPU lock.")
    p_cap.add_argument("--gpu", type=int, default=0, help="GPU index for cross-process lock (default: 0).")
    p_cap.add_argument("target_cmd", nargs=argparse.REMAINDER, help="Target command after `--`.")

    p_au = sub.add_parser("audit", help="Audit binary (cuobjdump STACK=0) and CUDA source (Pure-INT FP materialization gate, bans, dead kernels).")
    p_au.add_argument("--binary", type=Path, default=None)
    p_au.add_argument("--src-dir", type=Path, nargs="+", default=None, help="One or more source directories or CUDA files to audit.")
    p_au.add_argument("--ban-regex", type=str, default=None)
    p_au.add_argument("--strict-int", action="store_true", help="Fail closed (exit 1) if any mutable FP16/FP32 materialization, spill, or ban hit is found.")
    p_au.add_argument("--allow-warnings", action="store_true", help="Exit 0 instead of exit 2 when only SASS IMAD/MUFU warnings are present (hard --strict-int failures still exit 1).")
    p_au.add_argument("--out", "--json-out", dest="out", type=Path, default=None)
    p_au.add_argument("--full", action="store_true", help="Print full audit tables including SASS pipe breakdown.")

    p_mf = sub.add_parser("manifest", help="Merge nsys + ncu + audit JSONs into grouped numbered F001..F0NN manifest.")
    p_mf.add_argument("--nsys", type=Path, default=None)
    p_mf.add_argument("--ncu", type=Path, default=None)
    p_mf.add_argument("--audit", type=Path, default=None)
    p_mf.add_argument("--min-kernel-pct", type=float, default=1.5)
    p_mf.add_argument("--min-gap-ms", type=float, default=1.0)
    p_mf.add_argument("--raw", action="store_true", help="Disable finding grouping/deduplication (emit every raw item).")
    p_mf.add_argument("--out", "--json-out", dest="out", type=Path, required=True)
    p_mf.add_argument("--full", action="store_true", help="Print full finding titles and all recipe tags.")

    p_sc = sub.add_parser("scaffold-response", help="Generate schema-valid diag_response.json template for a manifest.")
    p_sc.add_argument("manifest", type=Path)
    p_sc.add_argument("--out", "--json-out", dest="out", type=Path, required=True)

    p_sh = sub.add_parser("show", help="Render compact (default) or --full table for any gpu_diag JSON.")
    p_sh.add_argument("input", type=Path)
    p_sh.add_argument("--top", type=int, default=25)
    p_sh.add_argument("--severity", type=str, default=None, help="Filter manifest by severity, e.g. HIGH or HIGH,MEDIUM")
    p_sh.add_argument("--category", type=str, default=None, help="Substring filter on manifest category/title")
    p_sh.add_argument("--kernel", type=str, default=None, help="Regex filter on kernel name (for ncu / sass-stalls)")
    p_sh.add_argument("--section", type=str, default=None, help="Optional section selector (e.g. `all` to expand all rules/tables)")
    p_sh.add_argument("--all", "--full", action="store_true", dest="show_all", help="Expand full untruncated entries, rule descriptions, fixes, and sub-tables")

    p_cv = sub.add_parser("check-coverage", help="Fail-closed 100%% coverage gate verifying every F001..F0NN has a disposition.")
    p_cv.add_argument("manifest", type=Path)
    p_cv.add_argument("response", type=Path)
    p_cv.add_argument("--headroom", type=Path, default=None, help="Optional diag_headroom.json to enforce anti-rubber-stamp against CONTINUE/FALSE_SATURATION.")
    p_cv.add_argument("--out", "--json-out", dest="out", type=Path, default=None, help="Optional JSON output path (kind=coverage, directly consumable by proof-packet --coverage).")

    p_df = sub.add_parser("diff", help="Compare two nsys/ncu JSON dumps (or a multi-context --matrix) and fail on regressions.")
    p_df.add_argument("before", type=Path, nargs="?", default=None)
    p_df.add_argument("after", type=Path, nargs="?", default=None)
    p_df.add_argument("--base", type=Path, default=None, help="Alias for positional `before` report.")
    p_df.add_argument("--cand", type=Path, default=None, help="Alias for positional `after` report.")
    p_df.add_argument("--before-rounds", type=int, default=None)
    p_df.add_argument("--after-rounds", type=int, default=None)
    p_df.add_argument("--matrix", nargs="+", default=None, help="Multi-context pairs: 4K=b4.json:a4.json 16K=b16.json:a16.json")
    p_df.add_argument("--max-regress-pct", type=float, default=3.0)
    p_df.add_argument("--out", "--json-out", dest="out", type=Path, default=None)

    sub.add_parser("env-check", help="Verify quiet GPU box (clocks, P-state, active processes, nvtop pollers, THP, perf_event_paranoid).")

    p_cf = sub.add_parser("cost-fit", help="Fit linear cost model `y = a + b*x` from CSV or directly from `--nsys X=diag.json ...` to split constant vs variable ceiling.")
    p_cf.add_argument("csv", type=Path, nargs="?", default=None)
    p_cf.add_argument("--y", default="ms", help="Dependent time column for CSV mode (default: ms)")
    p_cf.add_argument("--x", default=None, help="Comma-separated regressor column(s) for CSV mode, e.g. `rows` or `rows,rows_x_miss`")
    p_cf.add_argument("--nsys", nargs="+", default=None, help="Fit directly from nsys JSONs: `4=d4k.json 16=d16k.json 64=d64k.json`")
    p_cf.add_argument("--x-name", default="x", help="Regressor label for --nsys mode (e.g. ctx_k, nodes)")
    p_cf.add_argument("--metric", default="auto", help="Summary metric for --nsys mode: auto (ms_per_round else window_ms), window_ms, gpu_busy_ms, gpu_idle_ms, ms_per_round")
    p_cf.add_argument("--short-prompt-long-decode", type=Path, default=None, help="Short-prompt (N_TOK<=256) + long-decode (pos>=16K) nsys JSON to verify Prompt-length != Decode-context invariant.")
    p_cf.add_argument("--decode-pos", type=float, default=None, help="Context position (in same units as --nsys x values) for matching --short-prompt-long-decode.")
    p_cf.add_argument("--allow-flat-sweep", action="store_true", help="Do not exit 1 when --nsys traces have identical launches/grids and flat timing (for genuinely O(1) benchmarks).")

    p_rc = sub.add_parser("recipes", help="Search (BM25 full-text or regex), filter, or read full markdown cards from the 366-recipe index.")
    p_rc.add_argument("--read", nargs="+", default=None, help="Print full markdown text of one or more recipe IDs")
    p_rc.add_argument("--search", type=str, default=None, help="BM25 full-text search across metadata + full markdown bodies of all recipes")
    p_rc.add_argument("--op", type=str, default=None, help="Filter by op substring (e.g. attention, gemm, rmsnorm, gdn, moe, e2e)")
    p_rc.add_argument("--bottleneck", type=str, default=None, help="Filter by bottleneck substring (e.g. memory-bandwidth, host-sync, launch-overhead)")
    p_rc.add_argument("--backend", type=str, default="cuda", help="Target backend: cuda | metal | any | all (default: cuda)")
    p_rc.add_argument("--verdict", type=str, default=None, help="Filter by verdict: WIN | CONDITIONAL | ANTI (comma-separated)")
    p_rc.add_argument("--source", type=str, default=None, help="Filter by source: core | kb")
    p_rc.add_argument("--query", type=str, default=None, help="Regex search across id/op/bottleneck/hook")
    p_rc.add_argument("--top", type=int, default=25)
    p_rc.add_argument("--json", action="store_true", dest="as_json")

    p_hr = sub.add_parser("headroom", help="Build conserved 4-bucket headroom ledger (physical_floor + kernel_excess + idle + unattributed == ref) & detect GPU-busy 99%% false saturation.")
    p_hr.add_argument("--nsys", type=Path, required=True)
    p_hr.add_argument("--ncu", type=Path, default=None)
    p_hr.add_argument("--reference-ms", type=float, default=None, help="Untraced reference time (ms/round or ms/window) to measure observer overhead.")
    p_hr.add_argument("--bytes-per-round", type=float, default=None, help="Total GB moved per round/step (weights + KV + state + head).")
    p_hr.add_argument("--bw-gb-s", type=float, default=None, help="Measured attainable BW (GB/s) from cold-L2 keep-warm probe.")
    p_hr.add_argument("--t0-us", type=float, default=1.5, help="Per-launch fixed dispatch overhead in us (default: 1.5).")
    p_hr.add_argument("--rounds", type=int, default=None)
    p_hr.add_argument("--constraint-tax-pct", type=float, default=0.0)
    p_hr.add_argument("--out", "--json-out", dest="out", type=Path, default=None)

    p_ad = sub.add_parser("advise", help="Generate deduplicated action plan, ANTI trap warnings, and CONTINUE/DIAGNOSE/PIVOT/STOP verdict.")
    p_ad.add_argument("input", type=Path, help="Path to diag_manifest.json, diag_nsys.json, diag_ncu.json, or diag_audit.json")
    p_ad.add_argument("--backend", type=str, default="cuda", help="Target backend: cuda | metal | any | all (default: cuda)")
    p_ad.add_argument("--framework", type=str, default="auto", choices=["auto", "native", "pytorch", "all"], help="Filter PyTorch-only recipes on native CUDA C++ traces (default: auto)")
    p_ad.add_argument("--headroom", type=Path, default=None, help="Optional diag_headroom.json from `gpu_diag.py headroom`")
    p_ad.add_argument("--ledger", type=Path, default=None, help="Optional experiment hypothesis ledger JSONL to flag ALREADY_TESTED_LOSE items.")
    p_ad.add_argument("--top", type=int, default=12)
    p_ad.add_argument("--out", "--json-out", dest="out", type=Path, default=None)
    p_ad.add_argument("--full", action="store_true", help="Print full per-finding breakdown and method guardrails.")

    p_ss = sub.add_parser("sass-stalls", help="Extract top per-line SASS stall / bank-conflict / uncoalesced hotspots from .ncu-rep/.ncu-repz.")
    p_ss.add_argument("inputs", type=Path, nargs="+")
    p_ss.add_argument("--kernel", type=str, default=None)
    p_ss.add_argument("--top", type=int, default=5)
    p_ss.add_argument("--sort", choices=["stalls", "conflicts", "global", "divergence", "all"], default="stalls")
    p_ss.add_argument("--min-nway", type=int, default=0)
    p_ss.add_argument("--out", "--json-out", dest="out", type=Path, default=None)
    p_ss.add_argument("--full", action="store_true", help="Print top 20 untruncated SASS instructions per kernel.")

    p_sc2 = sub.add_parser("sass-conflicts", help="Extract per-line SMEM bank-conflict (L1 Conflicts Shared N-Way) & global excessive hotspots from .ncu-rep*.")
    p_sc2.add_argument("inputs", type=Path, nargs="+")
    p_sc2.add_argument("--kernel", type=str, default=None)
    p_sc2.add_argument("--top", type=int, default=10)
    p_sc2.add_argument("--min-nway", type=int, default=2)
    p_sc2.add_argument("--out", "--json-out", dest="out", type=Path, default=None)
    p_sc2.add_argument("--full", action="store_true")

    p_fa = sub.add_parser("faial", help="Unified Docker Faial runner (drf/bc/ua/cost/all) with constexpr AST folding, warp shims, and fail-closed warnings.")
    p_fa.add_argument("target", type=Path, help="CUDA .cu or .cuh file to analyze.")
    p_fa.add_argument("--mode", choices=["drf", "bc", "ua", "ua-sat", "active", "count", "cost", "all"], default="drf")
    p_fa.add_argument("-b", "--block-dim", type=str, default="128")
    p_fa.add_argument("-g", "--grid-dim", type=str, default=None)
    p_fa.add_argument("--arch", type=str, default="sm_89")
    p_fa.add_argument("--kernel", type=str, default=None)
    p_fa.add_argument("-I", "--include-dir", action="append", type=Path, default=[])
    p_fa.add_argument("-D", "--define", action="append", default=[])
    p_fa.add_argument("-p", "--param", action="append", default=[])
    p_fa.add_argument("--instantiate", action="append", default=[], help="Explicit template instantiation for .cuh headers (repeatable).")
    p_fa.add_argument("--no-fold-constexpr", action="store_true", help="Disable automatic constexpr JSON AST folding.")
    p_fa.add_argument("--rules", type=Path, default=None)
    p_fa.add_argument("--shims", type=Path, default=None)
    p_fa.add_argument("--timeout", type=int, default=45, help="Per-mode OS timeout in seconds (default: 45).")
    p_fa.add_argument("--z3-timeout-ms", type=int, default=15000)
    p_fa.add_argument("--logic", type=str, default=None)
    p_fa.add_argument("--array", type=str, default=None)
    p_fa.add_argument("--strict-cost", action="store_true", help="Fail closed (exit 1) when proven exact bc > 0 or ua over-fetch >= --ua-overfetch-ratio.")
    p_fa.add_argument("--allow-cost-warnings", action="store_true", help="Return exit 0 (instead of exit 2) on FAIAL_BC_NONZERO / FAIAL_UA_UNCOALESCED warnings after NCU proof.")
    p_fa.add_argument("--ua-overfetch-ratio", type=float, default=2.0, help="Global sectors/access over-fetch multiplier vs coalesced element-width ideal that triggers FAIAL_UA_UNCOALESCED (default: 2.0).")
    p_fa.add_argument("--image", type=str, default=None, help="Optional Docker image override (default: gpu-triage-faial:2024.08).")
    p_fa.add_argument("--no-auto-build", action="store_true", help="Fail closed instead of auto-building a missing managed Docker image.")
    p_fa.add_argument("--docker-reuse", choices=["pool", "session", "none"], default=None, help="Container reuse mode (default: pool).")
    p_fa.add_argument("--out", "--json-out", dest="out", type=Path, default=None)
    p_fa.add_argument("--full", action="store_true")

    p_pm = sub.add_parser("ptxas-matrix", help="Cross-rung CUDA cubin + ptxas -v + SASS spill/trampoline matrix (sm_61..sm_121a).")
    p_pm.add_argument("source", type=Path)
    p_pm.add_argument("--archs", type=str, default=",".join(DEFAULT_RUNGS), help="Comma-separated SM list (default: sm_61..sm_120a).")
    p_pm.add_argument("-I", "--include-dir", action="append", type=Path, default=[])
    p_pm.add_argument("-D", "--define", action="append", default=[])
    p_pm.add_argument("--max-regs", type=int, default=None)
    p_pm.add_argument("--block-threads", type=int, default=128)
    p_pm.add_argument("--no-fast-math", action="store_true")
    p_pm.add_argument("--allow-noinline", action="store_true", help="Allow ELF-verified user __device__ __noinline__ phase helpers strictly when STACK==0B and STL/LDL==0 (compiler slowpaths, SHFL_TRAMPOLINE_SPILL, and CALL.ABS still fail closed).")
    p_pm.add_argument("--allow-noinline-regex", type=str, default=None, help="Allow only ELF-verified user __noinline__ helper names matching this regex (implies --allow-noinline).")
    p_pm.add_argument("--strict-sync", action="store_true", help="Fail closed on advisory SASS L1_WIPE_IN_SPIN_LOOP warnings in addition to hard CP_ASYNC_MISSING_WAIT errors.")
    p_pm.add_argument("--docker-modern", action="store_true")
    p_pm.add_argument("--legacy-image", type=str, default=None, help="Optional legacy CUDA 12.4 Docker image override.")
    p_pm.add_argument("--modern-image", type=str, default=None, help="Optional modern CUDA Docker image override.")
    p_pm.add_argument("--no-auto-build", action="store_true", help="Fail closed instead of auto-building missing managed Docker images.")
    p_pm.add_argument("--docker-reuse", choices=["pool", "session", "none"], default=None, help="Container reuse mode (default: pool).")
    p_pm.add_argument("--out", "--json-out", dest="out", type=Path, default=None)
    p_pm.add_argument("--full", action="store_true")

    p_dk = sub.add_parser("docker", help="Manage self-contained Docker images and reusable warm containers (status|build|ensure|warm|down|prune).")
    dk_sub = p_dk.add_subparsers(dest="docker_cmd", required=True)
    p_dks = dk_sub.add_parser("status", help="Inspect daemon, managed images (ready/stale/missing), and active warm containers.")
    p_dks.add_argument("targets", nargs="*", default=[])
    p_dks.add_argument("--json", action="store_true", dest="as_json")
    p_dks.add_argument("--out", type=Path, default=None)
    p_dks.add_argument("--full", action="store_true")

    p_dkb = dk_sub.add_parser("build", help="Build one or more bundled Docker images (faial|cuda-legacy|cuda-modern|all).")
    p_dkb.add_argument("targets", nargs="+")
    p_dkb.add_argument("--no-cache", action="store_true")
    p_dkb.add_argument("--build-arg", action="append", default=[])
    p_dkb.add_argument("--out", type=Path, default=None)

    p_dke = dk_sub.add_parser("ensure", help="Idempotently ensure managed Docker images exist (auto-building missing images).")
    p_dke.add_argument("targets", nargs="+")
    p_dke.add_argument("--rebuild-stale", action="store_true")
    p_dke.add_argument("--out", type=Path, default=None)

    p_dkw = dk_sub.add_parser("warm", help="Start or reuse warm pool containers covering workspace + tmp paths.")
    p_dkw.add_argument("targets", nargs="*", default=["faial"])
    p_dkw.add_argument("--mount", action="append", type=Path, default=[])
    p_dkw.add_argument("--ttl", type=int, default=None)
    p_dkw.add_argument("--no-auto-build", action="store_true")
    p_dkw.add_argument("--out", type=Path, default=None)

    p_dkd = dk_sub.add_parser("down", help="Stop and remove active managed warm containers.")
    p_dkd.add_argument("targets", nargs="*", default=[])
    p_dkd.add_argument("--out", type=Path, default=None)

    p_dkp = dk_sub.add_parser("prune", help="Stop all managed containers and optionally remove managed images.")
    p_dkp.add_argument("--images", action="store_true", help="Also remove managed gpu-triage-* Docker images.")
    p_dkp.add_argument("--out", type=Path, default=None)

    p_san = sub.add_parser("sanitize", help="Run all 4 compute-sanitizer tools (memcheck, initcheck[all], racecheck[hazard], synccheck) fail-closed.")
    p_san.add_argument("--tools", type=str, default="memcheck,initcheck,racecheck,synccheck")
    p_san.add_argument("--kernel-name", type=str, default=None)
    p_san.add_argument("--print-limit", type=int, default=20)
    p_san.add_argument("--timeout", type=int, default=180)
    p_san.add_argument("--no-gpu-lock", action="store_true", help="Disable cross-process fcntl GPU lock.")
    p_san.add_argument("--gpu", type=int, default=0, help="GPU index for cross-process lock (default: 0).")
    p_san.add_argument("--out", "--json-out", dest="out", type=Path, default=None)
    p_san.add_argument("--full", action="store_true")
    p_san.add_argument("target_cmd", nargs=argparse.REMAINDER, help="Target command after `--`.")

    p_hy = sub.add_parser("hygiene", help="Single-pass CUDA/C++ LOC, ASCII, __CUDA_ARCH__, static ban, Pure-INT FP, dead helper, and jscpd clone gate.")
    p_hy.add_argument("paths", type=Path, nargs="+")
    p_hy.add_argument("--max-cu-loc", type=int, default=3000)
    p_hy.add_argument("--max-cpp-loc", type=int, default=2000)
    p_hy.add_argument("--max-k0-loc", type=int, default=1200)
    p_hy.add_argument("--ban-regex", type=str, default=None)
    p_hy.add_argument("--min-dup-lines", type=int, default=6, help="jscpd minimum lines per clone (default: 6).")
    p_hy.add_argument("--min-dup-tokens", type=int, default=50, help="jscpd minimum tokens per clone (default: 50).")
    p_hy.add_argument("--max-dup-clones", type=int, default=0, help="Max allowed jscpd clones before failing (default: 0).")
    p_hy.add_argument("--no-dup-check", action="store_true", help="Disable jscpd duplicate-code check.")
    p_hy.add_argument("--check-dead-helpers", action="store_true", help="Force dead __device__/inline helper scan even on isolated header files.")
    p_hy.add_argument("--no-dead-helpers", action="store_true", help="Disable dead __device__/inline helper scan.")
    p_hy.add_argument("--strict", action="store_true", help="Exit 1 on any HIGH violation (incl. clones & dead helpers) or non-ASCII line.")
    p_hy.add_argument("--out", "--json-out", dest="out", type=Path, default=None)
    p_hy.add_argument("--full", action="store_true")

    p_sync = sub.add_parser("sync-check", help="Static CUDA barrier-divergence & ITS uniformity checker via Clang + LLVM UniformityAnalysis.")
    p_sync.add_argument("source", type=Path, help="CUDA .cu or .cuh file to analyze.")
    p_sync.add_argument("--arch", type=str, default="sm_89")
    p_sync.add_argument("-I", "--include-dir", action="append", type=Path, default=[])
    p_sync.add_argument("-D", "--define", action="append", default=[])
    p_sync.add_argument("--instantiate", action="append", default=[], help="Explicit template instantiation for .cuh headers (repeatable).")
    p_sync.add_argument("--kernel", type=str, default=None, help="Optional regex filter on kernel/function name.")
    p_sync.add_argument("--strict-warp", action="store_true", help="Also fail closed (exit 1) on non-warp-uniform full-mask warp collectives.")
    p_sync.add_argument("--timeout", type=int, default=60)
    p_sync.add_argument("--out", "--json-out", dest="out", type=Path, default=None)
    p_sync.add_argument("--full", action="store_true")

    p_tr = sub.add_parser("triage", help="One-shot pipeline: manifest + headroom + advise + scaffold-response (+ optional recipe cards).")
    p_tr.add_argument("--nsys", type=Path, default=None)
    p_tr.add_argument("--ncu", type=Path, default=None)
    p_tr.add_argument("--audit", type=Path, default=None)
    p_tr.add_argument("--out-dir", type=Path, required=True)
    p_tr.add_argument("--backend", type=str, default="cuda")
    p_tr.add_argument("--framework", type=str, default="auto", choices=["auto", "native", "pytorch", "all"])
    p_tr.add_argument("--bytes-per-round", type=float, default=None)
    p_tr.add_argument("--bw-gb-s", type=float, default=None)
    p_tr.add_argument("--rounds", type=int, default=None)
    p_tr.add_argument("--reference-ms", type=float, default=None)
    p_tr.add_argument("--read-recipes", type=int, default=2, help="Print full markdown of top N recommended recipes (default: 2; 0 disables).")
    p_tr.add_argument("--ledger", type=Path, default=None, help="Optional experiment hypothesis ledger JSONL to surface ALREADY_TESTED_LOSE warnings.")
    p_tr.add_argument("--out", "--json-out", dest="out", type=Path, default=None)
    p_tr.add_argument("--full", action="store_true")

    p_sv = sub.add_parser("sass-verify", help="Verify compiled binary SASS contains required instructions AND lacks forbidden degradations.")
    p_sv.add_argument("binary", type=Path, nargs="?", default=None, help="Compiled CUDA executable, .so, or .cubin.")
    p_sv.add_argument("--expect", nargs="+", default=[], help="Expected SASS method ID(s), e.g. cody_waite_exp2 aligned_vec_copy imma_s8.")
    p_sv.add_argument("--kernel", type=str, default=None, help="Regex filter on mangled/demangled kernel function name.")
    p_sv.add_argument("--signatures", type=Path, default=None, help="Optional custom JSON signature registry.")
    p_sv.add_argument("--list-methods", action="store_true", help="List all built-in SASS verification method IDs and exit.")
    p_sv.add_argument("--out", "--json-out", dest="out", type=Path, default=None)
    p_sv.add_argument("--full", action="store_true")

    p_kbl = sub.add_parser("kb-lint", help="Fail-closed integrity linter across recipes-index.md, recipe cards, cross-links, leaks, and doc counts.")
    p_kbl.add_argument("--skill-dir", type=Path, default=Path(__file__).resolve().parent.parent)
    p_kbl.add_argument("--no-doc-counts", action="store_true", help="Skip checking documented count sync in SKILL.md / references/*.md.")
    p_kbl.add_argument("--no-portability", action="store_true", help="Skip checking bundled Docker files and portability token rules.")
    p_kbl.add_argument("--out", "--json-out", dest="out", type=Path, default=None)
    p_kbl.add_argument("--full", action="store_true")

    p_rs = sub.add_parser("route-sim", help="Simulate MoE expert cache policies (random/static/oracle/lru/heat/belady) on a router JSONL trace.")
    p_rs.add_argument("trace", type=Path, nargs="?", default=None, help="Router trace JSONL (`{t, layer, experts, [phase]}`).")
    p_rs.add_argument("--demo", choices=["skewed", "uniform"], default=None, help="Run on a synthetic demo trace.")
    p_rs.add_argument("--phase", type=str, default=None, help="Optional phase filter (`prefill` or `decode`).")
    p_rs.add_argument("--slots", type=int, default=None, help="Resident experts in VRAM per layer.")
    p_rs.add_argument("--fraction", type=float, default=0.5, help="Share of experts in VRAM per layer (default: 0.5).")
    p_rs.add_argument("--experts", type=int, default=None, help="Total experts per layer (default: max id + 1).")
    p_rs.add_argument("--split", type=float, default=0.5, help="Train/test split share (default: 0.5).")
    p_rs.add_argument("--decay", type=float, default=0.9)
    p_rs.add_argument("--decay-every", type=int, default=256)
    p_rs.add_argument("--hyst", type=float, default=1.25)
    p_rs.add_argument("--swaps", type=int, default=1)
    p_rs.add_argument("--out", "--json-out", dest="out", type=Path, default=None)
    p_rs.add_argument("--json", action="store_true", dest="as_json")
    p_rs.add_argument("--full", action="store_true")

    p_lg = sub.add_parser("ledger", help="Manage structured experiment hypothesis ledger with mandatory `revisit_when` discipline.")
    lg_sub = p_lg.add_subparsers(dest="ledger_cmd", required=True)
    p_lga = lg_sub.add_parser("add", help="Record a tested hypothesis verdict (`WIN|LOSE|NOISE|CONDITIONAL`).")
    p_lga.add_argument("--file", type=Path, required=True, help="Ledger JSONL path.")
    p_lga.add_argument("--id", dest="hypothesis_id", type=str, required=True)
    p_lga.add_argument("--category", type=str, required=True)
    p_lga.add_argument("--verdict", type=str, required=True, choices=["WIN", "LOSE", "NOISE", "CONDITIONAL"])
    p_lga.add_argument("--summary", type=str, required=True)
    p_lga.add_argument("--revisit-when", type=str, default="", help="Required non-empty condition when verdict is LOSE or NOISE.")
    p_lga.add_argument("--recipe-id", type=str, default=None)
    p_lga.add_argument("--metrics", type=str, default=None, help="JSON object string or short metric note.")
    p_lga.add_argument("--conditions", type=str, default="", help="Comma-separated condition tags, e.g. sm_89,ctx_64k,M=24.")
    p_lga.add_argument("--commit-sha", type=str, default=None)

    p_lgl = lg_sub.add_parser("list", help="List recorded hypotheses.")
    p_lgl.add_argument("--file", type=Path, required=True)
    p_lgl.add_argument("--category", type=str, default=None)
    p_lgl.add_argument("--verdict", type=str, default=None)
    p_lgl.add_argument("--condition", type=str, default=None)
    p_lgl.add_argument("--history", action="store_true")

    p_lgc = lg_sub.add_parser("check", help="Check whether a proposed idea/recipe already failed (`ALREADY_TESTED_LOSE`).")
    p_lgc.add_argument("--file", type=Path, required=True)
    p_lgc.add_argument("--query", type=str, default=None)
    p_lgc.add_argument("--recipe-id", action="append", default=[])
    p_lgc.add_argument("--category", type=str, default=None)

    p_ab = sub.add_parser("ablate", help="Run single-method attribution (`attribution_ms = ms_ablated - ms_champion`) under gpu_lock.")
    p_ab.add_argument("--champion", type=str, required=True, help="Champion command string.")
    p_ab.add_argument("--variant", action="append", default=[], required=True, help="Repeatable `method_name=<ablated cmd>`.")
    p_ab.add_argument("--warmup", type=int, default=1)
    p_ab.add_argument("--iters", type=int, default=5)
    p_ab.add_argument("--noise-pct", type=float, default=2.0)
    p_ab.add_argument("--clocks", type=int, default=None)
    p_ab.add_argument("--metric-regex", type=str, default=None, help="Optional regex with capture group 1 extracting ms from stdout/stderr.")
    p_ab.add_argument("--timeout", type=int, default=180)
    p_ab.add_argument("--strict", action="store_true", help="Exit 1 if any variant failed or was flagged HARMFUL_OR_NOOP_REMOVE.")
    p_ab.add_argument("--no-gpu-lock", action="store_true")
    p_ab.add_argument("--gpu", type=int, default=0)
    p_ab.add_argument("--out", "--json-out", dest="out", type=Path, default=None)
    p_ab.add_argument("--full", action="store_true")

    p_pp = sub.add_parser("proof-packet", help="Build or validate a self-verifying workload proof packet with auto-computed `not_proven` gate.")
    p_pp.add_argument("--validate", type=Path, default=None, help="Validate an existing proof packet JSON instead of building one.")
    p_pp.add_argument("--workload", type=str, default="unspecified")
    p_pp.add_argument("--claim", type=str, default="unspecified")
    p_pp.add_argument("--nsys", type=Path, default=None)
    p_pp.add_argument("--ncu", type=Path, default=None)
    p_pp.add_argument("--headroom", type=Path, default=None)
    p_pp.add_argument("--audit", type=Path, default=None)
    p_pp.add_argument("--faial", type=Path, default=None)
    p_pp.add_argument("--sanitize", type=Path, default=None)
    p_pp.add_argument("--ptxas", type=Path, default=None)
    p_pp.add_argument("--sass-verify", type=Path, default=None)
    p_pp.add_argument("--diff", type=Path, default=None)
    p_pp.add_argument("--coverage", type=Path, default=None)
    p_pp.add_argument("--parity-passed", action="store_true", help="Attest that 2-turn / FP64 numerical parity passed.")
    p_pp.add_argument("--parity-note", "--parity-detail", dest="parity_note", type=str, default="")
    p_pp.add_argument("--no-path-check", action="store_true", help="For --validate: skip checking that evidence paths exist on disk.")
    p_pp.add_argument("--strict", action="store_true", help="Fail closed (exit 1) unless status==verdict and not_proven is empty.")
    p_pp.add_argument("--out", "--json-out", dest="out", type=Path, default=None)
    p_pp.add_argument("--full", action="store_true")

    args = ap.parse_args()

    if args.cmd == "nsys":
        data = analyze_nsys(
            args.input,
            min_pct=args.min_pct,
            gap_us=args.gap_us,
            window_start_ms=args.window_start_ms,
            window_end_ms=args.window_end_ms,
            after_kernel=args.after_kernel,
            auto_decode=args.auto_decode,
            rounds=args.rounds,
            ban_regex=args.ban_regex,
            run_nsys_rules=args.nsys_rules,
        )
        if args.out:
            _write_json_with_hint(args.out, data)
        _print_nsys_summary(data, full=args.full)
        return 0

    if args.cmd == "ncu":
        data = analyze_ncu(args.inputs, kernel_regex=args.kernel, per_launch=args.per_launch, kv_bytes=args.kv_bytes)
        if args.out:
            _write_json_with_hint(args.out, data)
        _print_ncu_summary(data, show_all=args.full)
        return 0

    if args.cmd == "nsys-capture":
        cmd_argv = list(args.target_cmd)
        if cmd_argv and cmd_argv[0] == "--":
            cmd_argv = cmd_argv[1:]
        data = capture_nsys(
            args.out,
            cmd_argv,
            analyze_nsys_fn=analyze_nsys,
            clocks_mhz=args.clocks,
            best_of=args.best_of,
            trace=args.trace,
            cuda_graph_trace=args.cuda_graph_trace,
            auto_decode=args.auto_decode,
            after_kernel=args.after_kernel,
            rounds=args.rounds,
            ban_regex=args.ban_regex,
            nsys_rules=not args.no_nsys_rules,
            json_out=args.json_out,
            timeout_secs=args.timeout,
            max_cv_pct=args.max_cv,
            cooldown_secs=args.cooldown,
            use_gpu_lock=not args.no_gpu_lock,
            gpu_idx=args.gpu,
        )
        _print_nsys_summary(data, full=args.full)
        if (data.get("capture") or {}).get("cv_gate_passed") is False:
            return 1
        return 0

    if args.cmd == "ncu-capture":
        cmd_argv = list(args.target_cmd)
        if cmd_argv and cmd_argv[0] == "--":
            cmd_argv = cmd_argv[1:]
        from_nsys_data = _load_json_report(args.from_nsys, ("nsys",)) if args.from_nsys else None
        rep = capture_ncu_batch(
            args.out,
            list(args.kernel or []),
            cmd_argv,
            capture_single_fn=capture_ncu,
            analyze_ncu_fn=analyze_ncu,
            from_nsys_data=from_nsys_data,
            top_n=args.top,
            min_cov_pct=args.min_cov_pct,
            raw_regex=args.raw_regex,
            launch_count=args.launch_count,
            launch_skip=args.launch_skip,
            ncu_set=args.ncu_set,
            metrics=args.metrics,
            clock_control=args.clock_control,
            clocks_mhz=args.clocks,
            no_sudo=args.no_sudo,
            json_out=args.json_out,
            allow_missing=args.allow_missing,
            timeout_secs=args.timeout,
            use_gpu_lock=not args.no_gpu_lock,
            gpu_idx=args.gpu,
        )
        print(json.dumps(rep, indent=2, ensure_ascii=False))
        return 0

    if args.cmd == "audit":
        if not args.binary and not args.src_dir:
            ap.error("Provide at least --binary or --src-dir")
        data = audit_binary_and_sources(args.binary, args.src_dir, args.ban_regex)
        if args.out:
            _write_json_with_hint(args.out, data)
        _print_audit_summary(data, full=args.full)
        if args.strict_int and not data["pure_int_gate_passed"]:
            return 1
        n_imad = int(data["summary"].get("imad_wide_hi_warning_count") or 0)
        n_mufu = int(data["summary"].get("mufu_offload_warning_count") or 0)
        n_mufu_hi = int(data["summary"].get("mufu_offload_high_count") or 0)
        n_smem_bw = int(data["summary"].get("smem_byte_wide_warning_count") or 0)
        if (n_imad > 0 or n_mufu > 0 or n_smem_bw > 0) and not args.allow_warnings:
            print(
                f"EXIT 2 [AUDIT_WARNINGS]: imad_wide_hi={n_imad}, mufu_offload={n_mufu} (HIGH={n_mufu_hi}), smem_byte_wide={n_smem_bw} — "
                "do NOT ignore! Inspect with `--full`, fix SASS (pack LDS.S8->LDS.32/128, F2IP/I2FP, +12582912.0f, tanh.approx, Cody-Waite, 0x7EF311C2u, 32-bit shift-mul) "
                "or wire `--out` into `triage`/`check-coverage` (pass `--allow-warnings` ONLY after proving BW-bound/0-stall via NCU)."
            )
            return 2
        return 0

    if args.cmd in ("sass-stalls", "sass-conflicts"):
        eff_top = max(args.top, 20) if args.full else args.top
        sort_by = "conflicts" if args.cmd == "sass-conflicts" else args.sort
        data = analyze_sass_stalls(args.inputs, kernel_regex=args.kernel, top=eff_top, sort_by=sort_by, min_nway=args.min_nway)
        if args.out:
            _write_json_with_hint(args.out, data)
        _print_sass_stalls(data, top=eff_top, full=args.full)
        return 0

    if args.cmd == "faial":
        fa_kwargs: dict[str, Any] = dict(
            mode=args.mode,
            block_dim=args.block_dim,
            grid_dim=args.grid_dim,
            arch=args.arch,
            kernel=args.kernel,
            include_dirs=args.include_dir,
            defines=args.define,
            params=args.param,
            instantiations=args.instantiate,
            fold_constexpr=not args.no_fold_constexpr,
            rules_path=args.rules,
            shims_path=args.shims,
            timeout_secs=args.timeout,
            z3_timeout_ms=args.z3_timeout_ms,
            logic=args.logic,
            array_name=args.array,
            strict_cost=args.strict_cost,
            ua_overfetch_ratio=args.ua_overfetch_ratio,
            auto_build=(False if args.no_auto_build else None),
            reuse_mode=args.docker_reuse,
        )
        if args.image:
            fa_kwargs["image"] = args.image
        data = run_faial(args.target, **fa_kwargs)
        if args.out:
            _write_json_with_hint(args.out, data)
        _print_faial(data, full=args.full)
        if not data["passed"]:
            return 1
        n_cw = int(data.get("cost_warning_count") or 0)
        if n_cw > 0 and not args.allow_cost_warnings:
            print(
                f"EXIT 2 [FAIAL_COST_WARNINGS]: {n_cw} proven cost warning(s) (exact SMEM bank conflicts or >= {args.ua_overfetch_ratio:.1f}x global over-fetch) — "
                "do NOT ignore! Fix SMEM XOR swizzle/padding or global coalescing (pass `--allow-cost-warnings` ONLY after proving 0 excessive wavefronts / BW-bound via NCU `sass-conflicts`)."
            )
            return 2
        return 0

    if args.cmd == "ptxas-matrix":
        archs = [a.strip() for a in args.archs.split(",") if a.strip()]
        pm_kwargs: dict[str, Any] = dict(
            archs=archs,
            include_dirs=args.include_dir,
            defines=args.define,
            max_regs=args.max_regs,
            block_threads=args.block_threads,
            use_fast_math=not args.no_fast_math,
            allow_noinline=bool(args.allow_noinline or args.allow_noinline_regex),
            allow_noinline_regex=args.allow_noinline_regex,
            strict_sync=args.strict_sync,
            prefer_docker_modern=args.docker_modern,
            auto_build=(False if args.no_auto_build else None),
            reuse_mode=args.docker_reuse,
        )
        if args.legacy_image:
            pm_kwargs["legacy_image"] = args.legacy_image
        if args.modern_image:
            pm_kwargs["modern_image"] = args.modern_image
        data = run_ptxas_matrix(args.source, **pm_kwargs)
        if args.out:
            _write_json_with_hint(args.out, data)
        _print_ptxas_matrix(data, full=args.full)
        return 0 if data["passed"] else 1

    if args.cmd == "sync-check":
        data = run_sync_check(
            args.source,
            arch=args.arch,
            include_dirs=args.include_dir,
            defines=args.define,
            instantiations=args.instantiate,
            kernel_regex=args.kernel,
            strict_warp=args.strict_warp,
            timeout_secs=args.timeout,
        )
        if args.out:
            _write_json_with_hint(args.out, data)
        _print_sync_check(data, full=args.full)
        return 0 if data["passed"] else 1

    if args.cmd == "docker":
        if args.docker_cmd == "status":
            rep = docker_status(args.targets or None)
            if args.out:
                _write_json_with_hint(args.out, rep)
            if args.as_json:
                print(json.dumps(rep, indent=2, ensure_ascii=False))
            else:
                _print_docker_report(rep, full=args.full)
            return 0 if rep.get("daemon_ready") else 1
        if args.docker_cmd == "build":
            from gpu_diag_lib.docker_tool import _resolve_targets
            res_list = [
                build_docker_image(t, no_cache=args.no_cache, build_args=args.build_arg)
                for t in _resolve_targets(args.targets)
            ]
            rep = {"kind": "docker_build", "results": res_list}
            if args.out:
                _write_json_with_hint(args.out, rep)
            print(json.dumps(rep, indent=2, ensure_ascii=False))
            return 0
        if args.docker_cmd == "ensure":
            from gpu_diag_lib.docker_tool import _resolve_targets
            res_list = [
                ensure_docker_image(t, auto_build=True, rebuild_stale=args.rebuild_stale)
                for t in _resolve_targets(args.targets)
            ]
            rep = {"kind": "docker_ensure", "results": res_list}
            if args.out:
                _write_json_with_hint(args.out, rep)
            print(json.dumps(rep, indent=2, ensure_ascii=False))
            return 0
        if args.docker_cmd == "warm":
            rep = warm_docker_containers(
                args.targets or ["faial"],
                mounts=args.mount or None,
                ttl_secs=args.ttl,
                auto_build=not args.no_auto_build,
            )
            if args.out:
                _write_json_with_hint(args.out, rep)
            print(json.dumps(rep, indent=2, ensure_ascii=False))
            return 0
        if args.docker_cmd == "down":
            rep = stop_docker_containers(args.targets or None)
            if args.out:
                _write_json_with_hint(args.out, rep)
            print(json.dumps(rep, indent=2, ensure_ascii=False))
            return 0
        if args.docker_cmd == "prune":
            rep = prune_docker_resources(remove_images=args.images)
            if args.out:
                _write_json_with_hint(args.out, rep)
            print(json.dumps(rep, indent=2, ensure_ascii=False))
            return 0

    if args.cmd == "sanitize":
        cmd_argv = list(args.target_cmd)
        if cmd_argv and cmd_argv[0] == "--":
            cmd_argv = cmd_argv[1:]
        tools = [t.strip() for t in args.tools.split(",") if t.strip()]
        data = run_sanitize(
            cmd_argv,
            tools=tools,
            kernel_name=args.kernel_name,
            print_limit=args.print_limit,
            timeout_secs=args.timeout,
            use_gpu_lock=not args.no_gpu_lock,
            gpu_idx=args.gpu,
        )
        if args.out:
            _write_json_with_hint(args.out, data)
        _print_sanitize(data, full=args.full)
        return 0 if data["passed"] else 1

    if args.cmd == "hygiene":
        dead_opt: bool | None = None
        if args.no_dead_helpers:
            dead_opt = False
        elif args.check_dead_helpers:
            dead_opt = True
        data = run_hygiene(
            args.paths,
            audit_fn=audit_binary_and_sources,
            max_cu_loc=args.max_cu_loc,
            max_cpp_loc=args.max_cpp_loc,
            max_k0_loc=args.max_k0_loc,
            ban_regex=args.ban_regex,
            check_duplicates=not args.no_dup_check,
            min_dup_lines=args.min_dup_lines,
            min_dup_tokens=args.min_dup_tokens,
            max_dup_clones=args.max_dup_clones,
            check_dead_helpers=dead_opt,
        )
        if args.out:
            _write_json_with_hint(args.out, data)
        _print_hygiene(data, full=args.full)
        if args.strict and not data["passed"]:
            return 1
        return 0

    if args.cmd == "triage":
        data = run_triage(
            args.out_dir,
            nsys_path=args.nsys,
            ncu_path=args.ncu,
            audit_path=args.audit,
            load_json_fn=_load_json_report,
            build_manifest_fn=build_manifest,
            compute_headroom_fn=compute_headroom,
            advise_report_fn=advise_report,
            scaffold_response_fn=scaffold_response,
            read_recipes_fn=read_full_recipes,
            backend=args.backend,
            framework=args.framework,
            bytes_per_round_gb=args.bytes_per_round,
            bw_gb_s=args.bw_gb_s,
            rounds=args.rounds,
            reference_ms=args.reference_ms,
            read_top_recipes=args.read_recipes,
            ledger_path=args.ledger,
        )
        if args.out:
            _write_json_with_hint(args.out, data)
        _print_triage(data, full=args.full or args.read_recipes > 0)
        return 0

    if args.cmd == "manifest":
        if not (args.nsys or args.ncu or args.audit):
            ap.error("Provide at least one of --nsys, --ncu, or --audit")
        ns = _load_json_report(args.nsys, ("nsys",)) if args.nsys else None
        nc = _load_json_report(args.ncu, ("ncu",)) if args.ncu else None
        au = _load_json_report(args.audit, ("audit",)) if args.audit else None
        m = build_manifest(
            ns, nc, au,
            min_kernel_pct=args.min_kernel_pct,
            min_gap_ms=args.min_gap_ms,
            group_similar=not args.raw,
            source_report_paths={"nsys": args.nsys, "ncu": args.ncu, "audit": args.audit},
        )
        _write_json_with_hint(args.out, m)
        _print_manifest(m, full=args.full)
        return 0

    if args.cmd == "scaffold-response":
        sc = scaffold_response(args.manifest)
        _write_json_with_hint(args.out, sc)
        print(f"Scaffolded {len(sc['dispositions'])} finding dispositions -> {args.out} (replace all TODO_FILL fields before check-coverage)")
        return 0

    if args.cmd == "show":
        _show_json_report(
            args.input,
            top=args.top,
            severity=args.severity,
            category=args.category,
            section=args.section,
            show_all=args.show_all,
            kernel_regex=args.kernel,
        )
        return 0

    if args.cmd == "check-coverage":
        ok, errs, summary = check_coverage(args.manifest, args.response, headroom_path=args.headroom)
        payload = {"kind": "coverage", "passed": ok, "summary": summary, "errors": errs}
        if args.out:
            _write_json_with_hint(args.out, payload)
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0 if ok else 1

    if args.cmd == "diff":
        if args.matrix:
            ok, rep = diff_matrix(args.matrix, max_regress_pct=args.max_regress_pct)
        else:
            before_p = args.before or args.base
            after_p = args.after or args.cand
            if not before_p or not after_p:
                ap.error("Provide `<before> <after>` (or `--base <before> --cand <after>`) or `--matrix LABEL=before.json:after.json ...`")
            ok, rep = diff_reports(
                before_p,
                after_p,
                max_regress_pct=args.max_regress_pct,
                before_rounds=args.before_rounds,
                after_rounds=args.after_rounds,
            )
        if args.out:
            _write_json_with_hint(args.out, rep)
        print(json.dumps(rep, indent=2, ensure_ascii=False))
        return 0 if ok else 1

    if args.cmd == "env-check":
        rep = env_check()
        print(json.dumps(rep, indent=2, ensure_ascii=False))
        return 0

    if args.cmd == "cost-fit":
        if args.nsys:
            rep = fit_cost_model_from_nsys(
                args.nsys,
                x_name=args.x_name,
                metric=args.metric,
                short_prompt_long_decode=args.short_prompt_long_decode,
                decode_pos=args.decode_pos,
            )
        else:
            if not args.csv or not args.x:
                ap.error("Provide `<runs.csv> --x <cols>` or `--nsys 4=d4k.json 16=d16k.json 64=d64k.json`")
            xs = [c.strip() for c in args.x.split(",") if c.strip()]
            rep = fit_cost_model(args.csv, args.y, xs)
        print(json.dumps(rep, indent=2, ensure_ascii=False))
        if rep.get("sweep_valid") is False and not args.allow_flat_sweep:
            return 1
        return 0

    if args.cmd == "recipes":
        if args.read:
            docs = read_full_recipes(args.read)
            if args.as_json:
                print(json.dumps({"kind": "recipe_docs", "count": len(docs), "recipes": docs}, indent=2, ensure_ascii=False))
            else:
                for doc in docs:
                    print(f"=== {doc['id']} ({doc['path']}) ===")
                    print(doc["content"])
                    print("")
            return 0
        all_r = load_recipe_index()
        if args.search:
            matched = search_recipes_bm25(
                all_r,
                args.search,
                op=args.op,
                bottleneck=args.bottleneck,
                backend=args.backend,
                verdict=args.verdict,
                source=args.source,
                top=args.top,
            )
        else:
            matched = query_recipes(
                all_r,
                op=args.op,
                bottleneck=args.bottleneck,
                backend=args.backend,
                verdict=args.verdict,
                source=args.source,
                query=args.query,
                top=args.top,
            )
        if args.as_json:
            print(json.dumps({"kind": "recipes", "total_corpus": len(all_r), "matched": len(matched), "recipes": matched}, indent=2, ensure_ascii=False))
        else:
            _print_recipes(matched, len(all_r))
        return 0

    if args.cmd == "headroom":
        rep = compute_headroom(
            args.nsys,
            ncu_path=args.ncu,
            reference_ms=args.reference_ms,
            bytes_per_round_gb=args.bytes_per_round,
            bw_gb_s=args.bw_gb_s,
            t0_us=args.t0_us,
            rounds=args.rounds,
            constraint_tax_pct=args.constraint_tax_pct,
        )
        if args.out:
            _write_json_with_hint(args.out, rep)
        _print_headroom(rep)
        return 0

    if args.cmd == "advise":
        rep = advise_report(
            args.input,
            backend=args.backend,
            framework=args.framework,
            top=args.top,
            headroom_path=args.headroom,
            ledger_path=args.ledger,
        )
        if args.out:
            _write_json_with_hint(args.out, rep)
        _print_advice(rep, full=args.full)
        return 0

    if args.cmd == "sass-verify":
        if args.list_methods:
            methods = list_sass_methods(args.signatures)
            print(json.dumps({"kind": "sass_methods", "count": len(methods), "methods": methods}, indent=2, ensure_ascii=False))
            return 0
        if args.binary is None or not args.expect:
            ap.error("Provide `<binary> --expect <method...>` (or `--list-methods`).")
        data = verify_sass_binary(
            args.binary,
            list(args.expect),
            kernel_regex=args.kernel,
            signatures_path=args.signatures,
        )
        if args.out:
            _write_json_with_hint(args.out, data)
        _print_sass_verify(data, full=args.full)
        return 0 if data["passed"] else 1

    if args.cmd == "kb-lint":
        data = lint_kb(
            args.skill_dir,
            load_recipe_index_fn=load_recipe_index,
            check_doc_counts=not args.no_doc_counts,
            check_portability=not args.no_portability,
        )
        if args.out:
            _write_json_with_hint(args.out, data)
        _print_kb_lint(data, full=args.full)
        return 0 if data["passed"] else 1

    if args.cmd == "route-sim":
        data = simulate_router_cache(
            trace_path=args.trace,
            demo=args.demo,
            phase=args.phase,
            slots=args.slots,
            fraction=args.fraction,
            experts=args.experts,
            split=args.split,
            decay=args.decay,
            decay_every=args.decay_every,
            hyst=args.hyst,
            swaps=args.swaps,
        )
        if args.out:
            _write_json_with_hint(args.out, data)
        if args.as_json:
            print(json.dumps(data, indent=2, ensure_ascii=False))
        else:
            _print_route_sim(data, full=args.full)
        return 0

    if args.cmd == "ledger":
        if args.ledger_cmd == "add":
            conds = [c.strip() for c in args.conditions.split(",") if c.strip()]
            data = ledger_add(
                args.file,
                hypothesis_id=args.hypothesis_id,
                category=args.category,
                verdict=args.verdict,
                summary=args.summary,
                revisit_when=args.revisit_when,
                recipe_id=args.recipe_id,
                metrics=args.metrics,
                conditions=conds,
                commit_sha=args.commit_sha,
            )
            print(json.dumps(data, indent=2, ensure_ascii=False))
            return 0
        if args.ledger_cmd == "list":
            data = ledger_list(
                args.file,
                category=args.category,
                verdict=args.verdict,
                condition=args.condition,
                include_history=args.history,
            )
            print(json.dumps(data, indent=2, ensure_ascii=False))
            return 0
        if args.ledger_cmd == "check":
            data = ledger_check(
                args.file,
                query=args.query,
                recipe_ids=list(args.recipe_id or []),
                category=args.category,
            )
            print(json.dumps(data, indent=2, ensure_ascii=False))
            return 0

    if args.cmd == "ablate":
        parsed_variants: list[tuple[str, str]] = []
        for raw_v in args.variant:
            if "=" not in raw_v:
                ap.error(f"Invalid `--variant` `{raw_v}`; expected `method_name=<command>`")
            vname, vcmd = raw_v.split("=", 1)
            parsed_variants.append((vname.strip(), vcmd.strip()))
        data = run_ablation(
            args.champion,
            parsed_variants,
            warmup=args.warmup,
            iters=args.iters,
            noise_pct=args.noise_pct,
            clocks_mhz=args.clocks,
            metric_regex=args.metric_regex,
            timeout_secs=args.timeout,
            use_gpu_lock=not args.no_gpu_lock,
            gpu_idx=args.gpu,
        )
        if args.out:
            _write_json_with_hint(args.out, data)
        _print_ablate(data, full=args.full)
        if args.strict and not data["all_helped"]:
            return 1
        return 0

    if args.cmd == "proof-packet":
        if args.validate is not None:
            rep = validate_proof_packet(args.validate, strict=args.strict, check_paths=not args.no_path_check)
            print(json.dumps(rep, indent=2, ensure_ascii=False))
            return 0 if rep["passed"] else 1
        data = build_proof_packet(
            workload=args.workload,
            claim=args.claim,
            nsys_path=args.nsys,
            ncu_path=args.ncu,
            headroom_path=args.headroom,
            audit_path=args.audit,
            faial_path=args.faial,
            sanitize_path=args.sanitize,
            ptxas_path=args.ptxas,
            sass_verify_path=args.sass_verify,
            diff_path=args.diff,
            coverage_path=args.coverage,
            parity_passed=args.parity_passed,
            parity_note=args.parity_note,
        )
        if args.out:
            _write_json_with_hint(args.out, data)
        _print_proof_packet(data, full=args.full)
        if args.strict and not data["passed"]:
            return 1
        return 0

    return 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except RuntimeError as exc:
        print(f"[gpu_diag] ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1) from None

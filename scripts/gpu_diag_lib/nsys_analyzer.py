"""Exhaustive NSYS (.nsys-rep / .sqlite) trace analyzer."""
from __future__ import annotations

import bisect
import glob
import re
import shutil
import sqlite3
import statistics
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any

from .common import find_nvidia_bin_optional, run_cmd
from .parsing import _extract_json_array_from_cli_stdout, short_kernel_name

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
    res = run_cmd(cmd, cwd=tempfile.gettempdir(), timeout=180)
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


def _interval_overlap_ns(a: list[tuple[int, int]], b: list[tuple[int, int]]) -> int:
    """Exact total overlap duration (ns) between two sorted, non-overlapping interval lists."""
    i = j = 0
    total = 0
    while i < len(a) and j < len(b):
        s = max(a[i][0], b[j][0])
        e = min(a[i][1], b[j][1])
        if e > s:
            total += e - s
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return total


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
            primary_dev_id: int | None = None
            if _table_exists(conn, "CUPTI_ACTIVITY_KIND_KERNEL"):
                kcols_dev = _table_cols(conn, "CUPTI_ACTIVITY_KIND_KERNEL")
                if "deviceId" in kcols_dev:
                    drow = conn.execute(
                        "SELECT deviceId, COUNT(*) AS cnt FROM CUPTI_ACTIVITY_KIND_KERNEL GROUP BY deviceId ORDER BY cnt DESC LIMIT 1"
                    ).fetchone()
                    if drow is not None and drow["deviceId"] is not None:
                        primary_dev_id = int(drow["deviceId"])
            gcols_ti = _table_cols(conn, "TARGET_INFO_GPU")
            row = None
            if primary_dev_id is not None and "id" in gcols_ti:
                row = conn.execute("SELECT * FROM TARGET_INFO_GPU WHERE id = ? LIMIT 1", (primary_dev_id,)).fetchone()
            if row is None:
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

        # 2. Load all GPU kernels + optional coarse CUPTI_ACTIVITY_KIND_GRAPH_TRACE intervals
        has_kernel_tbl = _table_exists(conn, "CUPTI_ACTIVITY_KIND_KERNEL")
        has_graph_trace_tbl = _table_exists(conn, "CUPTI_ACTIVITY_KIND_GRAPH_TRACE")
        if not has_kernel_tbl and not has_graph_trace_tbl:
            raise RuntimeError(f"No CUPTI_ACTIVITY_KIND_KERNEL or CUPTI_ACTIVITY_KIND_GRAPH_TRACE table in {sql_path}")

        raw_kernels: list[dict[str, Any]] = []
        has_graph = False
        if has_kernel_tbl:
            kcols = _table_cols(conn, "CUPTI_ACTIVITY_KIND_KERNEL")
            has_graph = "graphId" in kcols or "graphNodeId" in kcols
            graph_expr = (
                "COALESCE(graphId, 0) AS graphId, COALESCE(graphNodeId, 0) AS graphNodeId"
                if ("graphId" in kcols and "graphNodeId" in kcols)
                else "0 AS graphId, 0 AS graphNodeId"
            )
            local_expr = "COALESCE(localMemoryPerThread, 0) AS localMem" if "localMemoryPerThread" in kcols else "0 AS localMem"
            for r in conn.execute(
                f"""
                SELECT start, end, shortName, demangledName, correlationId,
                       gridX, gridY, gridZ, blockX, blockY, blockZ,
                       registersPerThread, staticSharedMemory, dynamicSharedMemory,
                       {local_expr}, {graph_expr}
                FROM CUPTI_ACTIVITY_KIND_KERNEL
                ORDER BY start ASC
                """
            ).fetchall():
                d_row = dict(r)
                d_row["_coarse_graph"] = False
                d_row["_synth_name"] = ""
                raw_kernels.append(d_row)

        if has_graph_trace_tbl:
            gcols = _table_cols(conn, "CUPTI_ACTIVITY_KIND_GRAPH_TRACE")
            gid_expr = "COALESCE(graphId, 0) AS graphId" if "graphId" in gcols else "0 AS graphId"
            gexec_expr = "COALESCE(graphExecId, 0) AS graphExecId" if "graphExecId" in gcols else "0 AS graphExecId"
            corr_expr = "COALESCE(correlationId, 0) AS correlationId" if "correlationId" in gcols else "0 AS correlationId"
            covered_gids = {int(r["graphId"] or 0) for r in raw_kernels if int(r["graphId"] or 0) != 0}
            added_coarse = False
            for gr in conn.execute(
                f"SELECT start, end, {corr_expr}, {gid_expr}, {gexec_expr} "
                "FROM CUPTI_ACTIVITY_KIND_GRAPH_TRACE ORDER BY start ASC"
            ).fetchall():
                gid = int(gr["graphId"] or 0)
                if gid != 0 and gid in covered_gids:
                    continue
                gexec = int(gr["graphExecId"] or 0)
                gname = f"cudaGraphExec[graphId={gid}]" if gid else f"cudaGraphExec[execId={gexec}]"
                raw_kernels.append({
                    "start": int(gr["start"]),
                    "end": int(gr["end"]),
                    "shortName": -1,
                    "demangledName": -1,
                    "correlationId": int(gr["correlationId"] or 0),
                    "gridX": 0, "gridY": 0, "gridZ": 0,
                    "blockX": 0, "blockY": 0, "blockZ": 0,
                    "registersPerThread": 0,
                    "staticSharedMemory": 0,
                    "dynamicSharedMemory": 0,
                    "localMem": 0,
                    "graphId": gid,
                    "graphNodeId": 0,
                    "_coarse_graph": True,
                    "_synth_name": gname,
                })
                added_coarse = True
            if added_coarse:
                has_graph = True
                raw_kernels.sort(key=lambda r: r["start"])

        if not raw_kernels:
            raise RuntimeError(f"0 kernel or graph trace launches recorded in {sql_path}")

        def _row_dem_name(r: dict[str, Any]) -> str:
            if r["_coarse_graph"]:
                return str(r["_synth_name"])
            return str_map.get(r["demangledName"], "") or str_map.get(r["shortName"], "unknown")

        t0_global = raw_kernels[0]["start"]
        t1_global = max(r["end"] for r in raw_kernels)

        # Optional window selection (explicit --after-kernel or --auto-decode init/repack exclusion)
        win_start = t0_global
        win_end = t1_global
        sliced_after_kernel: str | None = None
        detected_init_kernel: str | None = None
        init_re = re.compile(r"(?:^|_)(?:repack|unpack_weights|init_weights|load_weights|quantize_weights)", re.IGNORECASE)
        for r in raw_kernels:
            nm = _row_dem_name(r)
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
                nm = _row_dem_name(r)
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
        # Verified against live NSYS 2026.5 `ENUM_CUDA_MEM_KIND`: 0=Pageable, 1=Pinned, 2=Device, 3=Array, 4=Managed...
        mem_kind_labels: dict[int, str] = {
            0: "Pageable", 1: "Pinned", 2: "Device", 3: "Array",
            4: "Managed", 5: "Device Static", 6: "Managed Static", 7: "Unknown",
        }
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

        # 4. Load Runtime, Driver & Synchronization API calls in window (for gap correlation & sync/alloc/graph audit)
        runtime_calls: list[tuple[int, int, str, int]] = []
        sync_summary: dict[str, dict[str, Any]] = defaultdict(lambda: {"calls": 0, "total_ms": 0.0})
        graph_launch_api_calls = 0
        alloc_free_api_calls = 0
        alloc_free_apis: dict[str, dict[str, Any]] = {}
        for api_tbl in ("CUPTI_ACTIVITY_KIND_RUNTIME", "CUPTI_ACTIVITY_KIND_DRIVER"):
            if not _table_exists(conn, api_tbl):
                continue
            for r in conn.execute(
                f"SELECT start, end, nameId, correlationId FROM {api_tbl} "
                "WHERE end > ? AND start < ? ORDER BY start ASC",
                (win_start - 5_000_000, win_end + 5_000_000),
            ):
                api = str_map.get(r["nameId"], f"api_{r['nameId']}")
                runtime_calls.append((r["start"], r["end"], api, r["correlationId"]))
                in_strict_win = (r["end"] > win_start and r["start"] < win_end)
                if not in_strict_win:
                    continue
                if "GraphLaunch" in api:
                    graph_launch_api_calls += 1
                is_sync_alloc = (
                    any(tok in api for tok in ("cudaMalloc", "cudaFree", "cudaHostAlloc", "cuMemAlloc", "cuMemFree"))
                    and "Async" not in api
                )
                if is_sync_alloc:
                    alloc_free_api_calls += 1
                    ae = alloc_free_apis.setdefault(api, {"calls": 0, "total_ms": 0.0})
                    ae["calls"] += 1
                    ae["total_ms"] = round(ae["total_ms"] + (r["end"] - r["start"]) / 1e6, 3)
                if is_sync_alloc or any(tok in api for tok in ("Synchronize", "Memcpy", "GraphLaunch", "WaitEvent")):
                    sync_summary[api]["calls"] += 1
                    sync_summary[api]["total_ms"] += (r["end"] - r["start"]) / 1e6
        if _table_exists(conn, "CUPTI_ACTIVITY_KIND_SYNCHRONIZATION"):
            scols = _table_cols(conn, "CUPTI_ACTIVITY_KIND_SYNCHRONIZATION")
            sync_type_map: dict[int, str] = {}
            if _table_exists(conn, "ENUM_CUPTI_SYNC_TYPE"):
                for eid, name, label in conn.execute("SELECT id, name, label FROM ENUM_CUPTI_SYNC_TYPE"):
                    sync_type_map[int(eid)] = label or name
            st_col = "syncType" if "syncType" in scols else "0 AS syncType"
            corr_col = "correlationId" if "correlationId" in scols else "0 AS correlationId"
            # Avoid double-counting CUPTI_ACTIVITY_KIND_SYNCHRONIZATION rows already tallied via RUNTIME/DRIVER
            seen_sync_corrs = {c[3] for c in runtime_calls if c[3] and "Synchronize" in c[2]}
            for r in conn.execute(
                f"SELECT start, end, {st_col}, {corr_col} FROM CUPTI_ACTIVITY_KIND_SYNCHRONIZATION "
                "WHERE end > ? AND start < ? ORDER BY start ASC",
                (win_start, win_end),
            ):
                cid = int(r["correlationId"] or 0)
                if cid and cid in seen_sync_corrs:
                    continue
                label = sync_type_map.get(int(r["syncType"] or 0), f"cuptiSync_{r['syncType']}")
                api_lbl = f"Synchronize:{label}" if "Synchronize" not in label else label
                runtime_calls.append((r["start"], r["end"], api_lbl, cid))
                sync_summary[api_lbl]["calls"] += 1
                sync_summary[api_lbl]["total_ms"] += (r["end"] - r["start"]) / 1e6
        runtime_calls.sort(key=lambda c: c[0])

        # 5. Aggregate kernels (100% coverage, sorted by total_ms desc)
        ban_re = re.compile(ban_regex) if ban_regex else None
        # Only flag MUTABLE (non-const pointee) half*/float* output pointers or explicit fp16out/EP_HALF tokens.
        # Handles multiple spaces (`const  float *`) and `float * const` (const pointer to MUTABLE float).
        _half_ptr_re = re.compile(r"\b(?:__)?half\s*\*")
        _float_ptr_re = re.compile(r"\bfloat\s*\*")
        _const_before_re = re.compile(r"\bconst\s+$")
        fp_half_tok_re = re.compile(r"fp16out|EP_HALF")
        int_target_k_re = re.compile(r"gemm|gemv|ffn|mlp|qkv|proj|attn|sdpa|norm|rms|fwht|had|gdn|conv|ssm|head|logit|verify|draft|silu|swiglu", re.IGNORECASE)

        def _has_mutable_fp_ptr(dem: str, ptr_re: re.Pattern[str]) -> bool:
            for m in ptr_re.finditer(dem):
                if _const_before_re.search(dem[: m.start()]):
                    continue
                return True
            return False
        sm_count = gpu_info["sm_count"]

        k_agg: dict[str, dict[str, Any]] = {}
        # (start, end, sname, graphId, graphNodeId, correlationId, is_coarse_graph)
        gpu_events: list[tuple[int, int, str, int, int, int, bool]] = []
        node_first_idx: dict[tuple[int, int, int], int] = {}
        for k_idx, r in enumerate(kernels):
            dem = _row_dem_name(r)
            sname = dem if r["_coarse_graph"] else short_kernel_name(dem)
            dur_ns = max(0, r["end"] - r["start"])
            grid = int(r["gridX"] * r["gridY"] * r["gridZ"])
            block = int(r["blockX"] * r["blockY"] * r["blockZ"])
            is_coarse = bool(r["_coarse_graph"])
            gid = int(r["graphId"] or 0)
            nid = int(r["graphNodeId"] or 0)
            corr = int(r["correlationId"] or 0)
            is_graph_node = (not is_coarse) and ((gid != 0) or (nid != 0))
            if is_graph_node and gid > 0 and nid > 0:
                node_first_idx.setdefault((gid, corr, nid), k_idx)
            gpu_events.append((r["start"], r["end"], sname, gid, nid, corr, is_coarse))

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
                    "coarse_graph_calls": 0,
                    "host_calls": 0,
                }
                k_agg[dem] = ent
            ent["calls"] += 1
            ent["total_ns"] += dur_ns
            ent["min_ns"] = min(ent["min_ns"], dur_ns)
            ent["max_ns"] = max(ent["max_ns"], dur_ns)
            ent["grid_min"] = min(ent["grid_min"], grid)
            ent["grid_max"] = max(ent["grid_max"], grid)
            if r["dynamicSharedMemory"] > ent["dyn_smem_max"]:
                ent["dyn_smem_max"] = int(r["dynamicSharedMemory"])
            if r["localMem"] > ent["local_mem_max"]:
                ent["local_mem_max"] = int(r["localMem"])
            if is_coarse:
                ent["coarse_graph_calls"] += 1
            elif is_graph_node:
                ent["graph_calls"] += 1
            else:
                ent["host_calls"] += 1

        # 6. Merge all GPU active intervals to compute exact GPU busy, overlap, and idle gaps
        raw_kernel_intervals = [(r["start"], r["end"]) for r in kernels]
        kernel_merged = _merge_intervals(list(raw_kernel_intervals))
        kernel_union_ns = sum(e - s for s, e in kernel_merged)
        sum_kernel_ns = sum(max(0, e - s) for s, e in raw_kernel_intervals)
        kernel_concurrency_ratio = round(sum_kernel_ns / max(1, kernel_union_ns), 3) if kernel_union_ns > 0 else 1.0

        pcie_memcpy = [m for m in memcpy_ops if m["kind"] in ("H2D", "D2H")]
        pcie_merged = _merge_intervals([(m["start"], m["end"]) for m in pcie_memcpy])
        pcie_union_ns = sum(e - s for s, e in pcie_merged)
        pcie_overlapped_ns = _interval_overlap_ns(pcie_merged, kernel_merged) if pcie_merged else 0
        exposed_dma_ns = max(0, pcie_union_ns - pcie_overlapped_ns)
        dma_overlap_pct = round(100.0 * pcie_overlapped_ns / pcie_union_ns, 1) if pcie_union_ns > 0 else None

        all_intervals = list(raw_kernel_intervals)
        all_intervals.extend((m["start"], m["end"]) for m in memcpy_ops)
        all_intervals.extend(memset_intervals)
        merged = _merge_intervals(all_intervals)
        window_ns = max(1, win_end - win_start)
        busy_ns = sum(e - s for s, e in merged)
        idle_ns = max(0, window_ns - busy_ns)

        # Distinguish a single early startup warmup gap from steady-state idle.
        startup_gap_ns = 0
        for idx in range(len(merged) - 1):
            gs = merged[idx][1]
            ge = merged[idx + 1][0]
            gdur = ge - gs
            if (
                gdur >= 500_000
                and (gs - win_start) <= int(0.15 * window_ns)
                and idle_ns > 0
                and gdur >= int(0.5 * idle_ns)
            ):
                startup_gap_ns = max(startup_gap_ns, gdur)
        steady_idle_ns = max(0, idle_ns - startup_gap_ns)

        # Build event lookup for gap endpoints
        gpu_events.sort(key=lambda x: x[0])
        ev_starts = [e[0] for e in gpu_events]
        rt_starts = [c[0] for c in runtime_calls]

        gap_thresh_ns = int(gap_us * 1e3)
        total_flagged_gap_ns = 0
        flagged_gap_count = 0

        # Two-pass gap classification so repeated single-launch conditional-WHILE back-edges
        # (`same graphId > 0`, `same correlationId`, cycle `first_idx[next] <= first_idx[prev]`,
        # zero overlapping host runtime APIs, `>= 3` repeats, median <= 400 us) are accurately
        # attributed to CUPTI `--cuda-graph-trace=node` instrumentation rather than CPU bubbles.
        raw_gap_records: list[dict[str, Any]] = []
        backedge_candidates: dict[tuple[int, int, int, int], list[int]] = defaultdict(list)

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
            next_ev = gpu_events[pos_next] if pos_next < len(gpu_events) else None
            next_k = next_ev[2] if next_ev is not None else "end_of_trace"
            # Find the kernel ending closest to gs (handle overlapping concurrent streams)
            prev_ev = None
            scan = min(pos_next - 1, len(gpu_events) - 1)
            best_end_diff = 10_000_000
            checked = 0
            while scan >= 0 and checked < 16:
                cand = gpu_events[scan]
                diff_end = abs(cand[1] - gs)
                if diff_end < best_end_diff:
                    best_end_diff = diff_end
                    prev_ev = cand
                    if diff_end <= 1000:
                        break
                scan -= 1
                checked += 1
            if prev_ev is None and pos_next > 0:
                prev_ev = gpu_events[pos_next - 1]
            prev_k = prev_ev[2] if prev_ev is not None else "start_of_trace"

            # Find overlapping runtime APIs inside [gs - 20us, ge + 5us]
            rt_i = bisect.bisect_left(rt_starts, gs - 20_000)
            apis_seen: list[str] = []
            while rt_i < len(runtime_calls) and runtime_calls[rt_i][0] <= ge + 5_000:
                _rs, re_t, api_nm, _ = runtime_calls[rt_i]
                if re_t >= gs - 5_000 and api_nm not in apis_seen:
                    apis_seen.append(api_nm)
                rt_i += 1

            ekey: tuple[int, int, int, int] | None = None
            if (
                not apis_seen
                and prev_ev is not None
                and next_ev is not None
                and not prev_ev[6]
                and not next_ev[6]
                and abs(prev_ev[1] - gs) <= 1000
                and abs(next_ev[0] - ge) <= 1000
                and prev_ev[3] > 0
                and prev_ev[3] == next_ev[3]
                and prev_ev[5] == next_ev[5]
                and prev_ev[4] > 0
                and next_ev[4] > 0
            ):
                p_first = node_first_idx.get((prev_ev[3], prev_ev[5], prev_ev[4]))
                n_first = node_first_idx.get((next_ev[3], next_ev[5], next_ev[4]))
                if p_first is not None and n_first is not None and n_first <= p_first:
                    ekey = (prev_ev[3], prev_ev[5], prev_ev[4], next_ev[4])
                    backedge_candidates[ekey].append(gdur)

            raw_gap_records.append({
                "gdur": gdur,
                "apis_seen": apis_seen,
                "next_k": next_k,
                "prev_k": prev_k,
                "ekey": ekey,
            })

        verified_while_backedges: set[tuple[int, int, int, int]] = set()
        for ekey, durs_ns in backedge_candidates.items():
            if len(durs_ns) >= 3 and (statistics.median(durs_ns) / 1e3) <= 400.0:
                verified_while_backedges.add(ekey)

        cupti_while_overhead_ns = 0
        cupti_while_backedge_count = 0
        gap_chains: dict[tuple[str, str], dict[str, Any]] = {}
        for rec in raw_gap_records:
            gdur = rec["gdur"]
            is_while_cupti = rec["ekey"] is not None and rec["ekey"] in verified_while_backedges
            if is_while_cupti:
                cupti_while_overhead_ns += gdur
                cupti_while_backedge_count += 1
                cause = "CUPTI_GRAPH_WHILE_REENTRY"
            else:
                cause = "+".join(rec["apis_seen"][:2]) if rec["apis_seen"] else "CPU_OR_LAUNCH_GAP"
            key = (cause, rec["next_k"])
            ent = gap_chains.get(key)
            if ent is None:
                ent = {
                    "cause_api": cause,
                    "next_kernel": rec["next_k"],
                    "sample_prev_kernel": rec["prev_k"],
                    "count": 0,
                    "total_ms": 0.0,
                    "max_us": 0.0,
                    "cupti_overhead": is_while_cupti,
                }
                gap_chains[key] = ent
            ent["count"] += 1
            ent["total_ms"] += gdur / 1e6
            ent["max_us"] = max(ent["max_us"], gdur / 1e3)

        effective_idle_ns = max(0, idle_ns - cupti_while_overhead_ns)
        effective_window_ns = max(1, window_ns - cupti_while_overhead_ns)
        effective_idle_pct = round(100.0 * effective_idle_ns / effective_window_ns, 2)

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
            if fp_half_tok_re.search(e["demangled_name"]) or _has_mutable_fp_ptr(e["demangled_name"], _half_ptr_re):
                flags.append("MUTABLE_HALF_OUT_PTR")
            elif int_target_k_re.search(e["short_name"]) and _has_mutable_fp_ptr(e["demangled_name"], _float_ptr_re):
                flags.append("MUTABLE_FLOAT_OUT_PTR")
            if ban_re and ban_re.search(e["demangled_name"]):
                flags.append("BANNED_PATTERN")
            avg_us_val = (e["total_ns"] / max(1, e["calls"])) / 1e3
            if e["coarse_graph_calls"] > 0:
                flags.append("COARSE_GRAPH_TRACE")
            if has_graph and e["host_calls"] > 0 and e["graph_calls"] == 0 and e["coarse_graph_calls"] == 0 and e["calls"] >= 5:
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

        # Summarize Memcpy by kind + pageable (including effective GB/s & avg transfer size)
        mc_agg: dict[str, dict[str, Any]] = {}
        for m in memcpy_ops:
            k = f"{m['kind']}:{m['src_kind']}->{m['dst_kind']}"
            ent = mc_agg.setdefault(k, {"kind": m["kind"], "src": m["src_kind"], "dst": m["dst_kind"], "calls": 0, "total_bytes": 0, "total_ms": 0.0})
            ent["calls"] += 1
            ent["total_bytes"] += m["bytes"]
            ent["total_ms"] += (m["end"] - m["start"]) / 1e6
        memcpy_summary_rows = sorted(
            [
                {
                    **v,
                    "total_ms": round(v["total_ms"], 3),
                    "total_mb": round(v["total_bytes"] / 1e6, 3),
                    "gb_s": round(v["total_bytes"] / (v["total_ms"] * 1e6), 2) if v["total_ms"] > 0.0 else 0.0,
                    "avg_bytes_per_call": int(v["total_bytes"] // max(1, v["calls"])),
                }
                for v in mc_agg.values()
            ],
            key=lambda x: -x["calls"],
        )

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
                r = run_cmd(
                    [nsys_bin_r, "analyze", "-q", "-r", rule, "--format", "json", str(sql_path)],
                    cwd=tempfile.gettempdir(),
                    timeout=60,
                )
                if r.returncode == 0:
                    arr = _extract_json_array_from_cli_stdout(r.stdout)
                    if arr is not None:
                        nsys_rules_out[rule] = {"count": len(arr), "sample": arr[:5]}

        total_graph_kernel_calls = sum(e["graph_calls"] for e in k_agg.values())
        total_coarse_graph_calls = sum(e["coarse_graph_calls"] for e in k_agg.values())
        graph_trace_mode = (
            "mixed"
            if total_coarse_graph_calls > 0 and total_graph_kernel_calls > 0
            else (
                "graph"
                if total_coarse_graph_calls > 0
                else ("node" if total_graph_kernel_calls > 0 else "none")
            )
        )
        trace_warnings: list[str] = []
        if (graph_launch_api_calls > 0 or total_coarse_graph_calls > 0) and total_graph_kernel_calls == 0:
            if total_coarse_graph_calls > 0:
                trace_warnings.append(
                    f"GRAPH_KERNELS_HIDDEN_IN_NSYS: coarse graph trace recorded "
                    f"({total_coarse_graph_calls} CUPTI_ACTIVITY_KIND_GRAPH_TRACE interval(s), {graph_launch_api_calls} in-window cudaGraphLaunch API call(s), 0 inner kernel nodes). "
                    "Outer graph wall-time is exact (inner node gaps are opaque); re-profile with `--cuda-graph-trace=node` for per-kernel breakdown."
                )
            else:
                trace_warnings.append(
                    f"GRAPH_KERNELS_HIDDEN_IN_NSYS: {graph_launch_api_calls} cudaGraphLaunch API calls detected but 0 graph kernel nodes recorded. "
                    "Re-profile with `--cuda-graph-trace=node` (or graph disabled) so inner kernels are visible."
                )
        if graph_trace_mode == "node" and total_graph_kernel_calls >= 100:
            trace_warnings.append(
                f"NSYS_GRAPH_NODE_TRACE_INFLATION: `--cuda-graph-trace=node` recorded {total_graph_kernel_calls} graph kernel nodes; "
                "per-node CUPTI instrumentation inflates host `cudaGraphLaunch` (~9.7x) and GPU time (+27.5% on 200-node graphs). "
                "Use `node` strictly for kernel attribution and `--cuda-graph-trace=graph` (or unprofiled CUDA events) for true wall-time A/B comparisons."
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
        frag_rows = [
            mr for mr in memcpy_summary_rows
            if mr["kind"] in ("H2D", "D2H")
            and mr["calls"] >= 32
            and 0 < mr["avg_bytes_per_call"] <= 16_384
            and mr["gb_s"] < 5.0
        ]
        if frag_rows:
            sample_fr = ", ".join(f"{r['kind']}({r['calls']}x,avg={r['avg_bytes_per_call']}B,{r['gb_s']}GB/s)" for r in frag_rows[:3])
            trace_warnings.append(
                f"PCIE_SMALL_SLICE_FRAGMENTATION: small PCIe transfers collapse link bandwidth ({sample_fr}). "
                "Coalesce layer/plane slices on GPU into contiguous page-first staging buffers before DMA. "
                "See KB recipe `hierarchical-kv-offload-layer-first-vs-page-first-pcie-dma-coalescing` and `kv-page-4kib-alignment-and-tiered-dramless-nvme-l3-prefetch`."
            )
        fp_mat_kernels = [k["short_name"] for k in kernels_out if any(f in ("MUTABLE_HALF_OUT_PTR", "MUTABLE_FLOAT_OUT_PTR") for f in k["flags"])]
        if fp_mat_kernels:
            trace_warnings.append(
                f"FP_MATERIALIZATION_IN_TRACE: {len(fp_mat_kernels)} hot kernel(s) write mutable FP16/FP32 global outputs ({', '.join(fp_mat_kernels[:6])}). "
                "Eliminate FP materialization: fuse int32 TC accumulator -> SMEM int8/int4+scale (prmt.b32/tanh.approx), use INT32 block-exponent residual ((127+s)<<23u), or in-register argmax (int32 token_id)."
            )
        tiny_entries = [
            e for e in k_agg.values()
            if e["coarse_graph_calls"] == 0
            and e["host_calls"] > 0
            and e["grid_max"] <= 128
            and ((e["total_ns"] / max(1, e["calls"])) / 1e3) < 15.0
        ]
        tiny_launches = sum(e["host_calls"] for e in tiny_entries)
        tiny_ms = sum(e["total_ns"] * (e["host_calls"] / max(1, e["calls"])) for e in tiny_entries) / 1e6
        tiny_pct = 100.0 * tiny_ms / max(1e-6, window_ns / 1e6)
        tiny_grid_glue_storm: dict[str, Any] | None = None
        if tiny_launches >= 200 and tiny_pct >= 2.0:
            tiny_entries.sort(key=lambda x: -x["total_ns"])
            top_tiny = [
                {
                    "short_name": e["short_name"],
                    "calls": e["host_calls"],
                    "avg_us": round((e["total_ns"] / max(1, e["calls"])) / 1e3, 2),
                    "grid_max": e["grid_max"],
                    "total_ms": round((e["total_ns"] * (e["host_calls"] / max(1, e["calls"]))) / 1e6, 3),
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

        # Parametric KB opportunity detectors (zero hardcoded SKU constants; derived from sm_count & window_ns)
        if sm_count > 0:
            rep_underfilled = [
                e for e in k_agg.values()
                if e["coarse_graph_calls"] == 0
                and 0 < e["grid_max"] * 2 <= sm_count
                and e["calls"] >= 8
                and ((e["total_ns"] / max(1, e["calls"])) / 1e3) < 25.0
                and (e["total_ns"] / max(1, window_ns)) >= 0.01
            ]
            if rep_underfilled:
                rep_underfilled.sort(key=lambda x: -x["total_ns"])
                top_u = rep_underfilled[0]
                u_ms = top_u["total_ns"] / 1e6
                trace_warnings.append(
                    f"REPEATED_UNDERFILLED_LAUNCH: {top_u['short_name']} launched {top_u['calls']}x at grid={top_u['grid_max']}/{sm_count} SMs "
                    f"(avg={(top_u['total_ns']/top_u['calls'])/1e3:.1f}us, total={u_ms:.2f}ms). "
                    "Batch independent rows into one wider grid (`gridDim.x >= sm_count`). See KB recipe `batch-independent-rows-to-fill-the-grid`."
                )

        # Adjacent timeline pair checks: GEMM -> SwiGLU/GeGLU & RMSNorm -> FWHT/Quant chains
        _gemm_re = re.compile(r"gemm|imma|hmma|gate_?up|w13|ffn_?up|mlp_?up|proj", re.IGNORECASE)
        _act_re = re.compile(r"swiglu|geglu|silu_?mul|silu_?and_?mul|gelu_?mul", re.IGNORECASE)
        _norm_re = re.compile(r"(?:rms|layer|qk)_?norm|(?:^|_)rms(?:_|$)", re.IGNORECASE)
        _fwht_q_re = re.compile(r"fwht|hadamard|quant_?q8|quantize_?act|act_?quant", re.IGNORECASE)
        gemm_act_pairs: dict[tuple[str, str], dict[str, Any]] = {}
        norm_chain_pairs: dict[tuple[str, str], dict[str, Any]] = {}
        non_coarse = [r for r in kernels if not r["_coarse_graph"]]
        for i, r_a in enumerate(non_coarse):
            na = short_kernel_name(_row_dem_name(r_a))
            if _gemm_re.search(na):
                for j in range(i + 1, min(len(non_coarse), i + 3)):
                    r_b = non_coarse[j]
                    nb = short_kernel_name(_row_dem_name(r_b))
                    if _act_re.search(nb):
                        pe = gemm_act_pairs.setdefault((na, nb), {"calls": 0, "b_ns": 0})
                        pe["calls"] += 1
                        pe["b_ns"] += max(0, r_b["end"] - r_b["start"])
                        break
            if _norm_re.search(na) and ((r_a["end"] - r_a["start"]) / 1e3) < 25.0:
                for j in range(i + 1, min(len(non_coarse), i + 4)):
                    r_b = non_coarse[j]
                    nb = short_kernel_name(_row_dem_name(r_b))
                    if _fwht_q_re.search(nb) and ((r_b["end"] - r_b["start"]) / 1e3) < 25.0:
                        ne = norm_chain_pairs.setdefault((na, nb), {"calls": 0, "pair_ns": 0})
                        ne["calls"] += 1
                        ne["pair_ns"] += max(0, (r_a["end"] - r_a["start"]) + (r_b["end"] - r_b["start"]))
                        break
        hot_ga = [
            (k, v) for k, v in gemm_act_pairs.items()
            if v["calls"] >= 4 and (v["b_ns"] / max(1, window_ns)) >= 0.005
        ]
        if hot_ga:
            hot_ga.sort(key=lambda kv: -kv[1]["b_ns"])
            (ga_a, ga_b), ga_v = hot_ga[0]
            trace_warnings.append(
                f"UNFUSED_GEMM_ACTIVATION_PAIR: {ga_a} -> {ga_b} ({ga_v['calls']}x, activation={ga_v['b_ns']/1e6:.2f}ms). "
                "Fuse SwiGLU/GeGLU into the GEMM epilogue with 3-op `tanh.approx`. See KB recipe `gemm-swiglu-epilogue-fusion` and `epilogue-transcendental-lowering`."
            )
        hot_nc = [
            (k, v) for k, v in norm_chain_pairs.items()
            if v["calls"] >= 4 and (v["pair_ns"] / max(1, window_ns)) >= 0.005
        ]
        if hot_nc:
            hot_nc.sort(key=lambda kv: -kv[1]["pair_ns"])
            (nc_a, nc_b), nc_v = hot_nc[0]
            trace_warnings.append(
                f"UNFUSED_NORM_QUANT_CHAIN: {nc_a} -> {nc_b} ({nc_v['calls']}x, total={nc_v['pair_ns']/1e6:.2f}ms). "
                "Fuse RMSNorm + FWHT + INT8/INT4 quant into one SMEM/register pass. See KB recipe `rmsnorm-fwht-quant-one-pass-smem`."
            )

        autonomy_violations: list[str] = []
        if s_h2d := sum(1 for m in memcpy_ops if m["kind"] == "H2D"):
            if dma_overlap_pct is not None and dma_overlap_pct >= 80.0 and pageable_cnt == 0:
                autonomy_violations.append(f"OVERLAPPED_ASYNC_H2D_IN_WINDOW({s_h2d},hidden={dma_overlap_pct}%)")
            else:
                autonomy_violations.append(f"H2D_IN_WINDOW({s_h2d})")
        if (s_d2h := sum(1 for m in memcpy_ops if m["kind"] == "D2H")) > 1:
            autonomy_violations.append(f"MULTI_D2H_IN_WINDOW({s_d2h})")
        if alloc_free_api_calls > 0:
            autonomy_violations.append(f"ALLOC_FREE_IN_WINDOW({alloc_free_api_calls})")
        raw_idle_pct = 100.0 * idle_ns / window_ns
        checked_idle_pct = effective_idle_pct if cupti_while_overhead_ns > 0 else raw_idle_pct
        if checked_idle_pct > 2.0:
            if cupti_while_overhead_ns > 0:
                autonomy_violations.append(
                    f"GPU_IDLE_GT_2PCT(eff={effective_idle_pct:.2f}%,raw={raw_idle_pct:.2f}%)"
                )
            else:
                autonomy_violations.append(f"GPU_IDLE_GT_2PCT({raw_idle_pct:.2f}%)")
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
            "gpu_idle_pct": round(raw_idle_pct, 2),
            "effective_gpu_idle_ms": round(effective_idle_ns / 1e6, 3),
            "effective_gpu_idle_pct": effective_idle_pct,
            "cupti_graph_while_overhead_ms": round(cupti_while_overhead_ns / 1e6, 3),
            "cupti_graph_while_backedges": cupti_while_backedge_count,
            "graph_trace_mode": graph_trace_mode,
            "startup_gap_ms": round(startup_gap_ns / 1e6, 3),
            "steady_state_idle_pct": round(100.0 * steady_idle_ns / window_ns, 2),
            "sum_kernel_ms": round(sum_kernel_ns / 1e6, 3),
            "kernel_concurrency_ratio": kernel_concurrency_ratio,
            "pcie_dma_ms": round(pcie_union_ns / 1e6, 3),
            "exposed_dma_ms": round(exposed_dma_ns / 1e6, 3),
            "dma_overlap_pct": dma_overlap_pct,
            "total_kernel_launches": len(kernels),
            "distinct_kernels": len(k_agg),
            "graph_launch_api_calls": graph_launch_api_calls,
            "graph_kernel_calls": total_graph_kernel_calls,
            "coarse_graph_trace_calls": total_coarse_graph_calls,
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

        autonomy_obj: dict[str, Any] = {
            "autonomous_pass": len(autonomy_violations) == 0,
            "violations": autonomy_violations,
        }
        if cupti_while_overhead_ns > 0:
            autonomy_obj["cupti_while_overhead_adjusted"] = True
            autonomy_obj["cupti_while_overhead_ms"] = round(cupti_while_overhead_ns / 1e6, 3)
            autonomy_obj["effective_gpu_idle_pct"] = effective_idle_pct

        result = {
            "kind": "nsys",
            "source": str(input_path),
            "gpu": gpu_info,
            "warnings": trace_warnings,
            "gpu_autonomy": autonomy_obj,
            "summary": summary_obj,
            "kernels": kernels_out,
            "idle_gap_chains": sorted_gaps[:40],
            "memcpy_summary": memcpy_summary_rows,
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



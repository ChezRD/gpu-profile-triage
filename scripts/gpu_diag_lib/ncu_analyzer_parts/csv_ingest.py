"""NCU CSV/rep ingestion, metric scaling, and input file expansion."""
from __future__ import annotations

import csv
import glob
import io
import re
import sys
from pathlib import Path
from typing import Any

from ..common import find_nvidia_bin, find_nvidia_bin_optional, run_cmd
from ..parsing import _bytes_to_raw, _parse_dim_xyz, parse_dim_tuple, parse_locale_float, short_kernel_name


def _facade_run_cmd(*args: Any, **kwargs: Any) -> Any:
    mod = sys.modules.get("gpu_diag_lib.ncu_analyzer")
    fn = getattr(mod, "run_cmd", run_cmd) if mod is not None else run_cmd
    return fn(*args, **kwargs)


def _facade_find_nvidia_bin(name: str) -> str:
    mod = sys.modules.get("gpu_diag_lib.ncu_analyzer")
    fn = getattr(mod, "find_nvidia_bin", find_nvidia_bin) if mod is not None else find_nvidia_bin
    return str(fn(name))


def _read_ncu_csv_text(text: str) -> list[dict[str, str]]:
    text = text.lstrip("\ufeff")
    lines = text.splitlines()
    header_idx = None
    header_slice = 0
    for idx, ln in enumerate(lines):
        if ln.startswith(('"ID",', "ID,")):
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
        body_lines = [body_lines[0][header_slice:], *body_lines[1:]]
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
    # Note: --apply-rules is a capture-only option; Nsight Compute >= 2026 rejects it with --import.
    # Rules collected during capture are exported automatically on --page details --csv.
    cmd = [ncu_bin, "--import", str(rep_path), "--page", page, "--csv"]
    res = _facade_run_cmd(cmd, timeout=180)
    if res.returncode != 0:
        raise RuntimeError(f"ncu --import --page {page} failed: {(res.stderr or res.stdout).strip()}")
    return res.stdout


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




_NCU_WIDE_META_COLS = frozenset({
    "ID", "Process ID", "Process Name", "Host Name", "Kernel Name",
    "Context", "Stream", "Block Size", "Grid Size", "Device", "CC",
    "Section Name", "Body Item Label", "Metric Name", "Metric Unit",
    "Metric Value", "Rule Name", "Rule Type", "Rule Description",
    "Estimated Speedup Type", "Estimated Speedup",
})


def _scale_ncu_sector_metric(val: float, unit: str) -> float:
    """Undo NCU SI unit prefixes (`Ksector`/`Msector`/`Gsector` or `Mbyte` on derived sector counters)."""
    u = unit.strip().lower()
    if u.startswith(("msector", "mbyte", "megasec")):
        return val * 1e6
    if u.startswith(("ksector", "kbyte", "kilosec")):
        return val * 1e3
    if u.startswith(("gsector", "gbyte", "gigasec")):
        return val * 1e9
    return val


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
                unit_s = str(units_row.get(col, "") or "")
                if col in (
                    "memory_l2_theoretical_sectors_global",
                    "memory_l2_theoretical_sectors_global_ideal",
                    "derived__memory_l2_theoretical_sectors_global_excessive",
                ):
                    val = _scale_ncu_sector_metric(val, unit_s)
                ent["metrics"][col] = val
                if col == "gpu__time_duration.sum":
                    ent["duration_us"] = _duration_to_us(val, unit_s)
                elif col == "dram__bytes_read.sum":
                    ent["dram_bytes_read"] = _bytes_to_raw(val, unit_s)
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
            norm_val = (
                _scale_ncu_sector_metric(val, munit)
                if mname in (
                    "memory_l2_theoretical_sectors_global",
                    "memory_l2_theoretical_sectors_global_ideal",
                    "derived__memory_l2_theoretical_sectors_global_excessive",
                )
                else val
            )
            # Do not overwrite already-ingested raw counters, and avoid unit ambiguity on "Memory Throughput" (Gbyte/s vs %)
            if mname not in ent["metrics"] and not (mname == "Memory Throughput" and munit != "%"):
                ent["metrics"][mname] = norm_val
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


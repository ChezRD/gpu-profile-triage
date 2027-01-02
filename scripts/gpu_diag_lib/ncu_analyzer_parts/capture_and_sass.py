"""NCU capture runner, SASS bank-conflict/stall attribution, and top-level `analyze_ncu`."""
from __future__ import annotations

import csv
import io
import os
import re
import shutil
import subprocess
from collections import defaultdict
from pathlib import Path
from typing import Any

from ..common import find_nvidia_bin_optional, format_timeout_tail
from ..parsing import parse_locale_float, short_kernel_name
from .classifier import _classify_ncu_kernel
from .csv_ingest import (
    _describe_empty_ncu_csv,
    _expand_ncu_inputs,
    _facade_find_nvidia_bin,
    _facade_run_cmd,
    _import_ncu_rep_csvs,
    _ingest_ncu_rows,
    _pick_metric,
    _read_ncu_csv_text,
)


def _build_ncu_kernel_regex(spec: str, raw_regex: bool = False) -> str:
    """Recursively translate C++/NSYS/NCU-CSV template filter (including nested templates & short namespaces)
    into an NCU `--kernel-name-base demangled` regex.

    Examples:
      `k_df_q6k_imma<64, 2, 4, true>` -> matches `k_df_q6k_imma<(int)64, (int)2, (int)4, (bool)1>`
      `k_wy<MmaTile<32>, GdpWyDefaultPolicy>` -> matches `app::skeleton::k_wy<arch_rung::r2b_ada::MmaTile<(int)32>, app::skeleton::GdpWyDefaultPolicy>`
      `k_wy<r2b_ada::MmaTile<32>, GdpWyDefaultPolicy>` -> matches ONLY `r2b_ada`, NOT `r1_turing`
    """
    s = spec.strip()
    s = s.removeprefix("regex:")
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
            return cast_pat + re.escape(e.rstrip("uUlL")) + r"[uUlL]*"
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
    launch_skip_before_match: int | None = None,
    target_processes: str | None = None,
    extra_ncu_args: list[str] | None = None,
    ncu_set: str = "full",
    metrics: str | None = None,
    clock_control: str = "none",
    no_sudo: bool = False,
    timeout_secs: int = 300,
    kill_target: bool = True,
) -> dict[str, Any]:
    """Run Nsight Compute with automatic template-regex translation and fail-closed verification."""
    if not cmd:
        raise RuntimeError("`ncu-capture` requires a target command after `--`.")
    ncu_bin = _facade_find_nvidia_bin("ncu")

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
    if launch_skip_before_match is not None:
        argv.extend(["--launch-skip-before-match", str(launch_skip_before_match)])
    if target_processes:
        argv.extend(["--target-processes", str(target_processes)])
    for raw_arg in (extra_ncu_args or []):
        s_arg = str(raw_arg).strip()
        if s_arg:
            argv.append(s_arg)
    argv.extend(["-c", str(launch_count)])
    if kill_target:
        # Stop the target cleanly right after capturing `launch_count` launches so long benchmarks don't hang under NCU.
        argv.extend(["--kill", "yes"])
    argv.extend(["--force-overwrite", "-o", out_str])
    argv.extend(cmd)

    try:
        res = _facade_run_cmd(argv, timeout=timeout_secs)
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
        seen = re.findall(r"^\s*\d+\.\s+(.+)$", combined, re.MULTILINE)
        base = kernel_spec.split("<", 1)[0].replace("regex:", "").strip()
        close = [k for k in seen if base and base in k][:10]
        hint_list = close or seen[:10]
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


_LDGSTS_OP_RE = re.compile(r"\bLDGSTS\b")


def _parse_sass_sh_exc_split_csv(csv_text: str) -> dict[str, dict[str, Any]]:
    """Attribute `L1 Wavefronts Shared Excessive` and real `N-Way > base_wf` conflicts by `LDGSTS` vs non-`LDGSTS`."""
    out: dict[str, dict[str, Any]] = {}
    cur_kname: str | None = None
    cur_lines: list[str] = []

    def _flush(kname: str | None, blines: list[str]) -> None:
        if not kname or not blines:
            return
        rows = list(csv.DictReader(io.StringIO("\n".join(blines))))
        if not rows:
            return
        ldgsts_exc = 0
        non_ldgsts_exc = 0
        non_ldgsts_lines = 0
        ldgsts_samples = 0.0
        tot_samples = 0.0
        for r in rows:
            all_s = parse_locale_float(r.get("Warp Stall Sampling (All Samples)", "")) or 0.0
            tot_samples += all_s
            sh_exc = int(parse_locale_float(r.get("L1 Wavefronts Shared Excessive", "")) or 0.0)
            sh_nway_num = parse_locale_float(r.get("L1 Conflicts Shared N-Way", "")) or 0.0
            access_bits = int(parse_locale_float(r.get("Access Size", "")) or 0.0)
            base_sh_wf = max(1, access_bits // 32) if access_bits >= 32 else 1
            sh_cf = (sh_nway_num / float(base_sh_wf)) if sh_nway_num > 0 else 0.0
            sh_real = (sh_exc > 0) or (sh_cf > 1.05)
            if not sh_real:
                continue
            sass_txt = " ".join((r.get("Source") or "").split())
            if _LDGSTS_OP_RE.search(sass_txt):
                ldgsts_exc += sh_exc
                ldgsts_samples += all_s
            else:
                non_ldgsts_exc += sh_exc
                non_ldgsts_lines += 1
        tot_exc = ldgsts_exc + non_ldgsts_exc
        if tot_exc > 0 or non_ldgsts_lines > 0:
            out[kname] = {
                "ldgsts": ldgsts_exc,
                "non_ldgsts": non_ldgsts_exc,
                "non_ldgsts_conflict_lines": non_ldgsts_lines,
                "ldgsts_pct": round(100.0 * ldgsts_exc / max(1, tot_exc), 1) if tot_exc > 0 else 0.0,
                "ldgsts_stall_pct": round(100.0 * ldgsts_samples / max(1.0, tot_samples), 2),
            }

    for ln in csv_text.splitlines():
        if ln.startswith('"Kernel Name",'):
            _flush(cur_kname, cur_lines)
            parsed = next(csv.reader([ln]))
            cur_kname = parsed[1].strip() if len(parsed) > 1 else ""
            cur_lines = []
        elif cur_kname is not None and ln.strip():
            cur_lines.append(ln)
    _flush(cur_kname, cur_lines)
    return out


def analyze_sass_stalls(
    input_paths: Path | list[Path],
    kernel_regex: str | None = None,
    top: int = 20,
    sort_by: str = "stalls",
    min_nway: int = 0,
) -> dict[str, Any]:
    """Extract per-line SASS stall, SMEM bank-conflict, global coalescing, and divergence hotspots from `.ncu-rep*`."""
    ncu_bin = _facade_find_nvidia_bin("ncu")
    raw_paths = [input_paths] if isinstance(input_paths, Path) else list(input_paths)
    paths = _expand_ncu_inputs(raw_paths)
    kpat = re.compile(kernel_regex) if kernel_regex else None

    kernels_out: list[dict[str, Any]] = []
    for rep in paths:
        if rep.suffix not in (".ncu-rep", ".ncu-repz"):
            raise RuntimeError(f"`sass-stalls` requires `.ncu-rep` or `.ncu-repz`, got `{rep}`.")
        res = _facade_run_cmd(
            [ncu_bin, "--import", str(rep), "--page", "source", "--print-source", "sass", "--csv"],
            timeout=120,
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
            stall_cols = [
                c for c in rows[0]
                if c and c.startswith("stall_") and "(Not Issued)" not in c and c not in ("stall_selected", "stall_not_selected")
            ]
            has_div_branch_col = "Divergent Branches" in rows[0]
            hot: list[dict[str, Any]] = []
            tot_samples = 0.0
            tot_sh_exc = 0
            tot_gl_exc = 0
            ldgsts_sh_exc = 0
            non_ldgsts_sh_exc = 0
            non_ldgsts_conflict_lines = 0
            for r in rows:
                all_s = parse_locale_float(r.get("Warp Stall Sampling (All Samples)", "")) or 0.0
                not_iss = parse_locale_float(r.get("Warp Stall Sampling (Not-issued Samples)", "")) or 0.0
                sh_exc = int(parse_locale_float(r.get("L1 Wavefronts Shared Excessive", "")) or 0.0)
                sh_wf = int(parse_locale_float(r.get("L1 Wavefronts Shared", "")) or 0.0)
                sh_ideal = int(parse_locale_float(r.get("L1 Wavefronts Shared Ideal", "")) or 0.0)
                sh_nway_num = parse_locale_float(r.get("L1 Conflicts Shared N-Way", "")) or 0.0
                # NCU `--page source` `Access Size` is reported in bits (32/64/128).
                # Conflict-free 64-bit (LDS.64/STS.64) and 128-bit (LDS.128/STS.128) SMEM ops
                # naturally require 2 and 4 sub-wavefronts per warp (`Excessive == 0`, `N-Way == 2/4`).
                access_bits = int(parse_locale_float(r.get("Access Size", "")) or 0.0)
                access_bytes = access_bits // 8 if access_bits >= 8 else access_bits
                base_sh_wf = max(1, access_bits // 32) if access_bits >= 32 else 1
                sh_conflict_factor = round(sh_nway_num / float(base_sh_wf), 2) if sh_nway_num > 0 else 0.0
                sh_has_real_conflict = (sh_exc > 0) or (sh_conflict_factor > 1.05)
                if sh_has_real_conflict:
                    sass_check = " ".join((r.get("Source") or "").split())
                    if _LDGSTS_OP_RE.search(sass_check):
                        ldgsts_sh_exc += sh_exc
                    else:
                        non_ldgsts_sh_exc += sh_exc
                        non_ldgsts_conflict_lines += 1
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
                    if not sh_has_real_conflict and gl_exc <= 0:
                        continue
                    if min_nway > 0 and (not sh_has_real_conflict or sh_conflict_factor < float(min_nway)) and gl_exc <= 0:
                        continue
                elif sort_by == "global":
                    if gl_exc <= 0:
                        continue
                elif sort_by == "divergence":
                    div_br = parse_locale_float(r.get("Divergent Branches", "")) if has_div_branch_col else None
                    sass_txt = " ".join((r.get("Source") or "").split())
                    # Predicated epilogue EXIT/RET/BRA with 0 divergent branches is normal tail guard, not divergence.
                    if has_div_branch_col and (div_br is None or div_br <= 0.0) and re.search(r"\b(?:EXIT|RET|BRA)\b", sass_txt):
                        continue
                    if th_exec <= 0 or active_ratio >= 0.95:
                        continue
                else:
                    if all_s <= 0 and not sh_has_real_conflict and gl_exc <= 0:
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
                    "access_bits": access_bits,
                    "access_bytes": access_bytes,
                    "samples": int(all_s),
                    "not_issued": int(not_iss),
                    "top_stall": top_reason,
                    "top_stall_samples": int(top_reason_val),
                    "shared_wf": sh_wf,
                    "shared_wf_ideal": sh_ideal,
                    "shared_wf_excessive": sh_exc,
                    "shared_base_wf": base_sh_wf,
                    "shared_nway": round(sh_nway_num, 2) if sh_nway_num > 0 else 0,
                    "shared_conflict_factor": sh_conflict_factor,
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
                "sh_exc_by_op": {
                    "ldgsts": ldgsts_sh_exc,
                    "non_ldgsts": non_ldgsts_sh_exc,
                    "non_ldgsts_conflict_lines": non_ldgsts_conflict_lines,
                    "ldgsts_pct": round(100.0 * ldgsts_sh_exc / max(1, ldgsts_sh_exc + non_ldgsts_sh_exc), 1)
                    if (ldgsts_sh_exc + non_ldgsts_sh_exc) > 0
                    else 0.0,
                },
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
    raw_metrics: list[str] | None = None,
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
        for ents in by_name.values():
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

    # For `.ncu-rep*` inputs where any kernel triggers `UncoalescedSharedAccess` or `bc_total > 10_000`,
    # run a single lightweight `--page source --print-source sass --csv` attribution so LDGSTS.128 row-split
    # wavefronts with 0 LDS/LDSM/STS conflicts are distinguished from true SMEM bank conflicts.
    rep_paths_by_name = {p.name: p for p in paths if p.suffix in (".ncu-rep", ".ncu-repz")}
    if rep_paths_by_name:
        reps_needing_sass: set[Path] = set()
        for ent in final_ents:
            m_ent = ent.get("metrics") or {}
            bc_cand = max(
                (_pick_metric(m_ent, "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum") or 0.0)
                + (_pick_metric(m_ent, "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum") or 0.0)
                + (_pick_metric(m_ent, "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_atom.sum") or 0.0)
                + (_pick_metric(m_ent, "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ldgsts.sum") or 0.0),
                _pick_metric(m_ent, "l1tex__data_bank_conflicts_pipe_lsu_mem_shared.sum") or 0.0,
            )
            has_uncoal_sh = any(str(r.get("rule") or "") == "UncoalescedSharedAccess" for r in (ent.get("ncu_rules") or []))
            if bc_cand > 10_000 or has_uncoal_sh:
                for sname in str(ent.get("source_file") or "").split(","):
                    rp = rep_paths_by_name.get(sname.strip())
                    if rp is not None:
                        reps_needing_sass.add(rp)
        if reps_needing_sass:
            ncu_bin_opt = find_nvidia_bin_optional("ncu")
            if ncu_bin_opt:
                split_by_kernel: dict[str, dict[str, Any]] = {}
                for rp in sorted(reps_needing_sass):
                    try:
                        sres = _facade_run_cmd(
                            [ncu_bin_opt, "--import", str(rp), "--page", "source", "--print-source", "sass", "--csv"],
                            timeout=60,
                        )
                        if sres.returncode == 0 and sres.stdout:
                            split_by_kernel.update(_parse_sass_sh_exc_split_csv(sres.stdout))
                    except Exception:
                        continue
                for ent in final_ents:
                    sp = split_by_kernel.get(ent["demangled_name"])
                    if sp is not None:
                        ent["sass_sh_exc_split"] = sp

    rm_pats = [re.compile(p, re.IGNORECASE) for p in (raw_metrics or []) if str(p).strip()]
    kernels_out: list[dict[str, Any]] = []
    for ent in final_ents:
        ent["ncu_rules"].sort(key=lambda x: -(x["est_speedup_pct"] or 0.0))
        ent["diagnoses"] = _classify_ncu_kernel(ent, theoretical_kv_bytes=kv_bytes)
        k_obj: dict[str, Any] = {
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
        }
        if rm_pats:
            k_obj["raw_metrics"] = {
                mk: mv
                for mk, mv in sorted(ent["metrics"].items())
                if any(rp.search(mk) for rp in rm_pats)
            }
        kernels_out.append(k_obj)

    kernels_out.sort(key=lambda x: -(x["headline"]["duration_us"] or 0.0))
    return {
        "kind": "ncu",
        "source": str(paths[0]) if len(paths) == 1 else ", ".join(p.name for p in paths),
        "sources": [str(p) for p in paths],
        "kernel_count": len(kernels_out),
        "kernels": kernels_out,
    }



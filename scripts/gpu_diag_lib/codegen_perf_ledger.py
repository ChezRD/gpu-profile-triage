"""Mirrored AB/BA performance regression ledger (`bench_baseline_<sm>.json`) for `codegen-perf-gate`."""
from __future__ import annotations

import json
import statistics
from pathlib import Path
from typing import Any

from .codegen_hw_calibrate import parse_bench_json_lines
from .common import run_cmd
from .config_loader import load_hw_pipe_model_cfg
from .ledger import ledger_add

_PG_THR = load_hw_pipe_model_cfg()["perf_gate_thresholds"]


def _offline_key(row: dict[str, Any]) -> str:
    return f"{row.get('rung')}::{row.get('role')}"


def _live_key(row: dict[str, Any]) -> str:
    return f"{row.get('profile')}::{row.get('role')}"


def save_perf_baseline(path: Path, report: dict[str, Any]) -> dict[str, Any]:
    """Persist offline 9-rung + live calibrated metrics as `bench_baseline_<sm>.json`."""
    ceil = dict(report.get("ceilings") or {})
    sm_num = int(ceil.get("sm_num") or 0)
    payload: dict[str, Any] = {
        "schema": "cg_perf_baseline_v1",
        "sm": f"sm_{sm_num}" if sm_num > 0 else "offline",
        "clock_mhz": int(ceil.get("clock_mhz") or 0),
        "ceilings": ceil,
        "offline": {
            _offline_key(r): {
                "rung": r.get("rung"),
                "sm": r.get("sm"),
                "role": r.get("role"),
                "op": r.get("op"),
                "quant": r.get("quant"),
                "regs": int(r.get("regs") or 0),
                "stack_bytes": int(r.get("stack_bytes") or 0),
                "tc_ops_share": float(r.get("tc_ops_share") or 0.0),
                "tc_equiv_share": float(r.get("tc_equiv_share") or 0.0),
                "tc_blk_equiv_share": float(r.get("tc_blk_equiv_share") or 0.0),
                "mem_vec_share": float(r.get("mem_vec_share") or 0.0),
                "icache_insts": int(r.get("icache_insts") or 0),
                "est_sol_pct": float(r.get("est_sol_pct") or 0.0),
                "confidence": str(r.get("confidence") or ""),
            }
            for r in (report.get("offline") or [])
        },
        "live": {
            _live_key(r): {
                "profile": r.get("profile"),
                "role": r.get("role"),
                "op": r.get("op"),
                "quant": r.get("quant"),
                "bound": r.get("bound"),
                "smoke_shape_only": bool(r.get("smoke_shape_only")),
                "median_ms": r.get("median_ms"),
                "achieved_gbs": r.get("achieved_gbs"),
                "achieved_tops": r.get("achieved_tops"),
                "sol_pct": float(r.get("sol_pct") or 0.0),
                "shared_bc_total": int((r.get("ncu") or {}).get("shared_bc_total") or 0),
                "shared_bc_pct_of_wf": (r.get("ncu") or {}).get("shared_bc_pct_of_wf"),
                "global_ld_bytes_per_sector": (r.get("ncu") or {}).get("global_ld_bytes_per_sector"),
                "excessive_global_sectors_pct": (r.get("ncu") or {}).get("excessive_global_sectors_pct"),
            }
            for r in (report.get("live") or [])
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)
    return payload


def run_mirrored_ab_pair(
    base_cmd: list[str],
    cand_cmd: list[str],
    *,
    rounds: int = 2,
    timeout_secs: int = 120,
) -> dict[str, Any]:
    """Run mirrored `AB / BA` rounds extracting `BENCH_JSON` `median_ms` to cancel thermal/clock drift."""
    base_samples: list[float] = []
    cand_samples: list[float] = []
    for rnd in range(max(1, int(rounds))):
        order = (("base", base_cmd), ("cand", cand_cmd)) if (rnd % 2 == 0) else (("cand", cand_cmd), ("base", base_cmd))
        for tag, cmd in order:
            res = run_cmd(cmd, timeout=timeout_secs)
            if res.returncode != 0:
                raise RuntimeError(f"mirrored AB/BA `{tag}` command failed rc={res.returncode}: {(res.stderr or res.stdout)[:240]}")
            recs = parse_bench_json_lines(res.stdout or "")
            if not recs or recs[-1].get("median_ms") is None:
                raise RuntimeError(f"mirrored AB/BA `{tag}` emitted no BENCH_JSON `median_ms`.")
            val = float(recs[-1]["median_ms"])
            (base_samples if tag == "base" else cand_samples).append(val)
    med_b = float(statistics.median(base_samples))
    med_c = float(statistics.median(cand_samples))
    delta_pct = ((med_c - med_b) / med_b * 100.0) if med_b > 0.0 else 0.0
    return {
        "base_median_ms": round(med_b, 6),
        "cand_median_ms": round(med_c, 6),
        "delta_pct": round(delta_pct, 2),
        "rounds": max(1, int(rounds)),
    }


def compare_perf_baseline(
    baseline_path: Path,
    current_report: dict[str, Any],
    *,
    max_regress_pct: float | None = None,
) -> dict[str, Any]:
    """Fail-closed `PERF_REGRESSION` comparison against `bench_baseline_<sm>.json`."""
    eff_max_reg = float(_PG_THR["baseline_max_regress_pct"]) if max_regress_pct is None else float(max_regress_pct)
    max_ic = int(_PG_THR["max_icache_insts"])
    iw_wf_max = float(_PG_THR["ncu_interwarp_bc_wf_pct_max"])
    sub2_delta_max = float(_PG_THR["baseline_sub2_bc_delta_max_pct"])
    if not baseline_path.is_file():
        return {"passed": False, "regressions": [f"PERF_REGRESSION: baseline file not found: {baseline_path}"], "checked_offline": 0, "checked_live": 0}
    base = json.loads(baseline_path.read_text(encoding="utf-8"))
    base_off = base.get("offline") or {}
    base_live = base.get("live") or {}
    regressions: list[str] = []
    checked_off = 0
    checked_live = 0

    for row in current_report.get("offline") or []:
        k = _offline_key(row)
        ic = int(row.get("icache_insts") or 0)
        if ic > max_ic:
            regressions.append(f"PERF_REGRESSION[{k}]: icache_insts={ic} > {max_ic}.")
        b = base_off.get(k)
        if not isinstance(b, dict):
            continue
        checked_off += 1
        b_tc = float(b.get("tc_ops_share") or 0.0)
        c_tc = float(row.get("tc_ops_share") or 0.0)
        if c_tc + 1e-4 < b_tc:
            regressions.append(f"PERF_REGRESSION[{k}]: tc_ops_share dropped {b_tc:.4f} -> {c_tc:.4f}.")
        b_stk = int(b.get("stack_bytes") or 0)
        c_stk = int(row.get("stack_bytes") or 0)
        if c_stk > b_stk:
            regressions.append(f"PERF_REGRESSION[{k}]: stack_bytes grew {b_stk} -> {c_stk}.")
        b_est = float(b.get("est_sol_pct") or 0.0)
        c_est = float(row.get("est_sol_pct") or 0.0)
        if b_est > 0.0:
            est_drop = (b_est - c_est) / b_est * 100.0
            if est_drop > eff_max_reg:
                regressions.append(
                    f"PERF_REGRESSION[{k}]: est_sol_pct dropped -{est_drop:.2f}% ({b_est:.2f}% -> {c_est:.2f}%, max=-{eff_max_reg:.1f}%)."
                )

    for row in current_report.get("live") or []:
        k = _live_key(row)
        b = base_live.get(k)
        if not isinstance(b, dict):
            continue
        is_smoke = bool(row.get("smoke_shape_only") or b.get("smoke_shape_only"))
        if not is_smoke:
            checked_live += 1
            b_ms = b.get("median_ms")
            c_ms = row.get("median_ms")
            if b_ms is not None and c_ms is not None and float(b_ms) > 0.0:
                delta_pct = (float(c_ms) - float(b_ms)) / float(b_ms) * 100.0
                if delta_pct > eff_max_reg:
                    regressions.append(
                        f"PERF_REGRESSION[{k}]: median_ms regressed +{delta_pct:.2f}% ({float(b_ms):.6f} -> {float(c_ms):.6f} ms, max=+{eff_max_reg:.1f}%)."
                    )
            b_sol = float(b.get("sol_pct") or 0.0)
            c_sol = float(row.get("sol_pct") or 0.0)
            if b_sol > 0.0:
                sol_drop_pct = (b_sol - c_sol) / b_sol * 100.0
                if sol_drop_pct > eff_max_reg:
                    regressions.append(
                        f"PERF_REGRESSION[{k}]: sol_pct dropped -{sol_drop_pct:.2f}% ({b_sol:.2f}% -> {c_sol:.2f}%, max=-{eff_max_reg:.1f}%)."
                    )
        b_bc = int(b.get("shared_bc_total") or 0)
        c_ncu = row.get("ncu") or {}
        c_bc = int(c_ncu.get("shared_bc_total") or 0)
        b_bc_pct = b.get("shared_bc_pct_of_wf")
        c_bc_pct = c_ncu.get("shared_bc_pct_of_wf")
        if c_bc > b_bc and c_bc > 0:
            sub2_jitter = (
                b_bc > 0
                and b_bc_pct is not None
                and c_bc_pct is not None
                and float(c_bc_pct) < iw_wf_max
                and (float(c_bc_pct) - float(b_bc_pct)) <= sub2_delta_max
            )
            if not sub2_jitter:
                regressions.append(f"PERF_REGRESSION[{k}]: shared_bc_total grew {b_bc} -> {c_bc} (wf_pct={b_bc_pct} -> {c_bc_pct}).")

    if checked_off == 0 and checked_live == 0:
        regressions.append("PERF_REGRESSION: 0 matching offline/live entries compared against baseline.")

    return {
        "passed": len(regressions) == 0,
        "baseline_path": str(baseline_path),
        "max_regress_pct": eff_max_reg,
        "checked_offline": checked_off,
        "checked_live": checked_live,
        "regressions": regressions,
    }


def record_perf_ledger_event(
    ledger_path: Path,
    *,
    run_id: str,
    report: dict[str, Any],
    comparison: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Append a structured summary row into the hypothesis JSONL ledger via `ledger.ledger_add`."""
    ok = bool(report.get("passed")) and (comparison is None or bool(comparison.get("passed")))
    verdict = "WIN" if ok else "LOSE"
    n_off = len(report.get("offline") or [])
    n_live = len(report.get("live") or [])
    sm_num = int((report.get("ceilings") or {}).get("sm_num") or 0)
    return ledger_add(
        ledger_path,
        hypothesis_id=run_id,
        category="codegen_perf_gate",
        verdict=verdict,
        summary=f"mode={report.get('mode')} offline={n_off} live={n_live} errors={report.get('error_count', 0)}",
        revisit_when=("after fixing reported PERF_REGRESSION / NCU / OFFLINE_ROOFLINE_FLOOR defects" if not ok else ""),
        conditions=[f"sm_{sm_num}"] if sm_num > 0 else ["offline"],
    )

"""A/B regression diff gate (single trace and multi-context matrix)."""
from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from .parsing import _load_json_report

# ---------------------------------------------------------------------------
# Subcommand 6: A/B Regression Diff Gate (single & multi-context matrix)
# ---------------------------------------------------------------------------

def diff_reports(
    before_path: Path,
    after_path: Path,
    max_regress_pct: float = 3.0,
    before_rounds: int | None = None,
    after_rounds: int | None = None,
    full: bool = False,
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

        b_idle_pct = float(bs.get("effective_gpu_idle_pct") if bs.get("effective_gpu_idle_pct") is not None else (bs.get("gpu_idle_pct") or 0.0))
        a_idle_pct = float(as_.get("effective_gpu_idle_pct") if as_.get("effective_gpu_idle_pct") is not None else (as_.get("gpu_idle_pct") or 0.0))
        if a_idle_pct - b_idle_pct > max(2.0, max_regress_pct):
            regressions.append(
                f"gpu_idle_pct regressed +{a_idle_pct - b_idle_pct:.2f}pp ({b_idle_pct:.2f}% -> {a_idle_pct:.2f}%)"
            )
        b_h2d = float(bs["h2d_calls"]) / float(b_rnd) if (b_rnd and a_rnd) else float(bs["h2d_calls"])
        a_h2d = float(as_["h2d_calls"]) / float(a_rnd) if (b_rnd and a_rnd) else float(as_["h2d_calls"])
        b_d2h = float(bs["d2h_calls"]) / float(b_rnd) if (b_rnd and a_rnd) else float(bs["d2h_calls"])
        a_d2h = float(as_["d2h_calls"]) / float(a_rnd) if (b_rnd and a_rnd) else float(as_["d2h_calls"])
        if (a_h2d > b_h2d and not workload_mismatch) or (
            workload_mismatch and ((bs["h2d_calls"] == 0 and as_["h2d_calls"] > 0) or (b_launches > 0 and a_launches > 0 and (as_["h2d_calls"] / a_launches) > (bs["h2d_calls"] / b_launches) * 1.25))
        ):
            regressions.append(f"h2d_calls increased ({bs['h2d_calls']} -> {as_['h2d_calls']})")
        if (a_d2h > b_d2h and not workload_mismatch) or (
            workload_mismatch and ((bs["d2h_calls"] == 0 and as_["d2h_calls"] > 0) or (b_launches > 0 and a_launches > 0 and (as_["d2h_calls"] / a_launches) > (bs["d2h_calls"] / b_launches) * 1.25))
        ):
            regressions.append(f"d2h_calls increased ({bs['d2h_calls']} -> {as_['d2h_calls']})")

        b_ks = b.get("kernels", [])
        a_ks = a.get("kernels", [])
        b_sn_dup = {sn for sn, c in Counter(k["short_name"] for k in b_ks).items() if c > 1}
        a_sn_dup = {sn for sn, c in Counter(k["short_name"] for k in a_ks).items() if c > 1}
        dup_nsys_sn = b_sn_dup | a_sn_dup

        def _index_nsys_consistent(ks: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
            out_m: dict[str, dict[str, Any]] = {}
            for k in ks:
                sn = k["short_name"]
                key = str(k.get("demangled_name") or sn) if sn in dup_nsys_sn else sn
                out_m[key] = k
            return out_m

        bk = _index_nsys_consistent(b_ks)
        ak = _index_nsys_consistent(a_ks)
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
            "top_kernel_deltas": k_diffs if full else k_diffs[:20],
            "regressions": regressions,
        }

    if b["kind"] == "ncu":
        b_ncu_ks = b.get("kernels", [])
        a_ncu_ks = a.get("kernels", [])
        dup_ncu_sn = (
            {sn for sn, c in Counter(k["short_name"] for k in b_ncu_ks).items() if c > 1}
            | {sn for sn, c in Counter(k["short_name"] for k in a_ncu_ks).items() if c > 1}
        )
        dup_ncu_dm = (
            {dm for dm, c in Counter(str(k.get("demangled_name") or k["short_name"]) for k in b_ncu_ks).items() if c > 1}
            | {dm for dm, c in Counter(str(k.get("demangled_name") or k["short_name"]) for k in a_ncu_ks).items() if c > 1}
        )

        def _index_ncu_kernels(ks: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
            seen_dm: dict[str, int] = defaultdict(int)
            out_m: dict[str, dict[str, Any]] = {}
            for k in ks:
                sn = k["short_name"]
                dm = str(k.get("demangled_name") or sn)
                if dm in dup_ncu_dm:
                    idx = seen_dm[dm]
                    seen_dm[dm] += 1
                    key = f"{dm}#{idx}"
                elif sn in dup_ncu_sn:
                    key = dm
                else:
                    key = sn
                out_m[key] = k
            return out_m

        bk = _index_ncu_kernels(b_ncu_ks)
        ak = _index_ncu_kernels(a_ncu_ks)
        b_fp_k = {
            nm.split("#", 1)[0] for nm, k in bk.items()
            if any(d.get("pattern") == "FP_PIPELINE_VIOLATION" for d in k.get("diagnoses", []))
        }
        a_fp_k = {
            nm.split("#", 1)[0] for nm, k in ak.items()
            if any(d.get("pattern") == "FP_PIPELINE_VIOLATION" for d in k.get("diagnoses", []))
        }
        new_fp_k = sorted(a_fp_k - b_fp_k)
        if new_fp_k:
            regressions.append(
                f"PURE-INT GATE REGRESSION: new kernel(s) with FP_PIPELINE_VIOLATION introduced: {', '.join(new_fp_k[:6])}"
            )
        k_diffs = []
        matched_pairs: list[tuple[str, str, str]] = []  # (label, b_key, a_key)
        for nm in sorted(set(bk) & set(ak)):
            matched_pairs.append((nm, nm, nm))

        # Unique base-name fallback when template params changed (e.g. Policy<...,1> -> Policy<...,1,2>)
        unmatched_b = set(bk) - set(ak)
        unmatched_a = set(ak) - set(bk)
        if unmatched_b and unmatched_a:
            def _base_kname(s: str) -> str:
                s_clean = s.split("#", 1)[0].replace("(anonymous namespace)", "__anon_ns__")
                s_no_args = s_clean.split("(", 1)[0]
                s_no_tpl = s_no_args.split("<", 1)[0].strip()
                # Drop return type prefix (`void ns::k_foo` -> `k_foo`)
                s_tok = s_no_tpl.rsplit(" ", 1)[-1]
                return s_tok.split("::")[-1].strip()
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

        matched_after_keys = {an for _, _, an in matched_pairs}
        for nm, k in ak.items():
            if nm in matched_after_keys:
                continue
            a_sp = int((k.get("headline") or {}).get("local_spill_insts") or 0)
            if a_sp > 0:
                regressions.append(f"SPILL REGRESSION: {nm} local_spill_insts increased (0 -> {a_sp})")

        if bk and ak and not matched_pairs:
            regressions.append(
                f"DIFF_ZERO_KERNEL_OVERLAP: 0 kernels matched between before ({len(bk)} kernels) and after ({len(ak)} kernels) — refusing silent false PASS."
            )

        for label, bn, an in matched_pairs:
            bh = bk[bn].get("headline") or {}
            ah = ak[an].get("headline") or {}
            b_sp = int(bh.get("local_spill_insts") or 0)
            a_sp = int(ah.get("local_spill_insts") or 0)
            if a_sp > b_sp:
                regressions.append(f"SPILL REGRESSION: {label} local_spill_insts increased ({b_sp} -> {a_sp})")
            bd = bh.get("duration_us") or 0.0
            ad = ah.get("duration_us") or 0.0
            pct = 100.0 * (ad - bd) / max(1e-6, bd)
            if pct > max_regress_pct:
                regressions.append(f"{label} duration regressed +{pct:.2f}% ({bd} -> {ad} us)")
            b_bc = int(bh.get("shared_bc_total") if bh.get("shared_bc_total") is not None else (int(bh.get("shared_bc_ld") or 0) + int(bh.get("shared_bc_st") or 0)))
            a_bc = int(ah.get("shared_bc_total") if ah.get("shared_bc_total") is not None else (int(ah.get("shared_bc_ld") or 0) + int(ah.get("shared_bc_st") or 0)))
            if a_bc > max(10_000, int(b_bc * 1.25)):
                regressions.append(f"SMEM_BC REGRESSION: {label} shared bank conflicts increased ({b_bc} -> {a_bc})")
            b_mio = bh.get("mio_stall_pct")
            a_mio = ah.get("mio_stall_pct")
            if a_mio is not None and float(a_mio) > 8.0 and (b_mio is None or float(a_mio) - float(b_mio) >= 5.0):
                regressions.append(f"MIO_STALL REGRESSION: {label} mio_stall_pct increased ({b_mio} -> {a_mio}%)")
            b_tocc = bh.get("theoretical_occ_pct")
            a_tocc = ah.get("theoretical_occ_pct")
            b_aocc = bh.get("achieved_occ_pct")
            a_aocc = ah.get("achieved_occ_pct")
            b_reg = bh.get("regs_per_thread")
            a_reg = ah.get("regs_per_thread")
            if b_tocc is not None and a_tocc is not None and float(b_tocc) > 0.0:
                t_drop = float(b_tocc) - float(a_tocc)
                t_rel = t_drop / float(b_tocc)
                if t_drop >= 5.0 and t_rel >= 0.20:
                    reg_note = f"; regs {b_reg} -> {a_reg}" if (b_reg is not None and a_reg is not None) else ""
                    regressions.append(
                        f"OCCUPANCY_CLIFF REGRESSION: {label} theoretical_occ_pct dropped "
                        f"({float(b_tocc):.1f}% -> {float(a_tocc):.1f}%, -{t_rel*100:.1f}% relative{reg_note})"
                    )
            if b_aocc is not None and a_aocc is not None and float(b_aocc) > 0.0:
                a_drop = float(b_aocc) - float(a_aocc)
                a_rel = a_drop / float(b_aocc)
                if a_drop >= 10.0 and a_rel >= 0.20:
                    reg_note = f"; regs {b_reg} -> {a_reg}" if (b_reg is not None and a_reg is not None) else ""
                    regressions.append(
                        f"ACHIEVED_OCCUPANCY REGRESSION: {label} achieved_occ_pct dropped "
                        f"({float(b_aocc):.1f}% -> {float(a_aocc):.1f}%, -{a_rel*100:.1f}% relative{reg_note})"
                    )
            k_diffs.append({
                "kernel": label,
                "before_us": bd,
                "after_us": ad,
                "delta_pct": round(pct, 2),
                "before_bc": b_bc,
                "after_bc": a_bc,
                "before_mio": b_mio,
                "after_mio": a_mio,
                "before_theo_occ": b_tocc,
                "after_theo_occ": a_tocc,
                "before_ach_occ": b_aocc,
                "after_ach_occ": a_aocc,
                "before_regs": b_reg,
                "after_regs": a_reg,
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
    full: bool = False,
) -> tuple[bool, dict[str, Any]]:
    """Run diff across multiple context points (`LABEL=before.json:after.json`). Fail if ANY point regresses."""
    results: dict[str, Any] = {}
    failed_labels: list[str] = []
    for item in specs:
        if "=" not in item or ":" not in item.split("=", 1)[1]:
            raise RuntimeError(f"Invalid --matrix entry `{item}`; expected `LABEL=before.json:after.json`")
        label, pair = item.split("=", 1)
        b_str, a_str = pair.split(":", 1)
        ok, rep = diff_reports(Path(b_str), Path(a_str), max_regress_pct=max_regress_pct, full=full)
        results[label] = rep
        if not ok:
            failed_labels.append(label)
    return len(failed_labels) == 0, {
        "kind": "diff_matrix",
        "passed": len(failed_labels) == 0,
        "failed_contexts": failed_labels,
        "contexts": results,
    }



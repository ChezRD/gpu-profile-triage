"""Deterministic clock-locked capture wrappers for `nsys-capture` and multi-kernel `ncu-capture`."""
from __future__ import annotations

import re
import subprocess
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .common import (
    atomic_write_json,
    detect_no_new_privs,
    find_nvidia_bin,
    format_timeout_tail,
    gpu_lock,
    locked_gpu_clocks,
    robust_cv_and_bimodality,
    run_cmd,
)

_SCRUB_KERNEL_RE = re.compile(
    r"(?:^|_)(?:cb_)?(?:l2_?scrub|scrub_?l2|l2_?flush|flush_?l2|cache_?flush|cache_?scrub)(?:$|_)",
    re.IGNORECASE,
)


def _score_nsys_kernels(
    data: dict[str, Any],
    *,
    score_kernel_re: re.Pattern[str] | None = None,
    rounds: int | None = None,
) -> dict[str, Any]:
    """Separate target compute kernel time from L2 scrub/flush helper time in an analyzed nsys trace."""
    kernels = data.get("kernels") or []
    div = float(rounds) if (rounds is not None and rounds > 0) else 1.0
    matched_ms = 0.0
    compute_ms = 0.0
    scrub_ms = 0.0
    matched_names: list[str] = []
    scrub_names: list[str] = []
    for k in kernels:
        name = str(k.get("short_name") or k.get("name") or "").strip()
        ms = float(k.get("total_ms") or 0.0)
        if score_kernel_re is not None:
            if name and score_kernel_re.search(name):
                matched_ms += ms
                if name not in matched_names:
                    matched_names.append(name)
            continue
        if name and _SCRUB_KERNEL_RE.search(name):
            scrub_ms += ms
            if name not in scrub_names:
                scrub_names.append(name)
        else:
            compute_ms += ms
    return {
        "matched_ms": matched_ms / div,
        "compute_ms": compute_ms / div,
        "scrub_ms": scrub_ms / div,
        "matched_names": matched_names,
        "scrub_names": scrub_names,
    }


def capture_nsys(
    out_base: Path,
    cmd_argv: list[str],
    *,
    analyze_nsys_fn: Callable[..., dict[str, Any]],
    clocks_mhz: int | None = None,
    best_of: int = 1,
    trace: str = "cuda,nvtx,osrt",
    cuda_graph_trace: str = "node",
    auto_decode: bool = False,
    after_kernel: str | None = None,
    rounds: int | None = None,
    ban_regex: str | None = None,
    nsys_rules: bool = True,
    json_out: Path | None = None,
    timeout_secs: int = 300,
    max_cv_pct: float | None = None,
    score_kernel: str | None = None,
    cooldown_secs: float = 0.0,
    use_gpu_lock: bool = True,
    gpu_idx: int = 0,
) -> dict[str, Any]:
    """Capture 1..N locked-clock fresh-process nsys traces with `--cuda-graph-trace=node|graph`, bimodality & robust_cv gate.

    Note: `--cuda-graph-trace=node` exposes inner graph kernels for attribution but inflates host `cudaGraphLaunch`
    (~9.7x) and GPU time (+27.5% on 200-node graphs); pass `--cuda-graph-trace graph` for true wall-time comparisons.
    """
    if not cmd_argv:
        raise RuntimeError("Provide target command after `--` for `nsys-capture`.")
    score_re: re.Pattern[str] | None = None
    if score_kernel:
        try:
            score_re = re.compile(score_kernel)
        except re.error as exc:
            raise RuntimeError(f"Invalid `--score-kernel` regex `{score_kernel}`: {exc}") from None
    nsys_bin = find_nvidia_bin("nsys")
    n_runs = max(1, int(best_of))
    out_base.parent.mkdir(parents=True, exist_ok=True)
    stem = out_base.with_suffix("") if out_base.suffix == ".nsys-rep" else out_base

    runs: list[dict[str, Any]] = []
    with gpu_lock(gpu=gpu_idx, enabled=use_gpu_lock), locked_gpu_clocks(clocks_mhz, gpu_idx=gpu_idx):
        for idx in range(1, n_runs + 1):
            if idx > 1 and cooldown_secs > 0:
                time.sleep(cooldown_secs)
            run_base = stem if n_runs == 1 else stem.with_name(f"{stem.name}_r{idx}")
            argv = [
                nsys_bin, "profile",
                f"--trace={trace}",
                f"--cuda-graph-trace={cuda_graph_trace}",
                "--force-overwrite=true",
                "-o", str(run_base),
                *cmd_argv,
            ]
            try:
                res = run_cmd(argv, timeout=timeout_secs)
            except subprocess.TimeoutExpired as exc:
                tail = format_timeout_tail(exc)
                raise RuntimeError(
                    f"nsys-capture run {idx}/{n_runs} timed out after {timeout_secs}s "
                    f"(process group terminated, GPU clocks unlocked). "
                    f"Hint: check if target hung, pass `--timeout <secs>` for long runs, "
                    f"or `--cuda-graph-trace graph` for very large CUDA-graph workloads.\n"
                    f"Last target output:\n{tail}"
                ) from None
            rep_path = Path(f"{run_base}.nsys-rep")
            if res.returncode != 0 or not rep_path.is_file():
                raise RuntimeError(
                    f"nsys-capture run {idx}/{n_runs} failed (rc={res.returncode}): "
                    f"{(res.stderr or res.stdout).strip()[-400:]}"
                )
            data = analyze_nsys_fn(
                rep_path,
                after_kernel=after_kernel,
                auto_decode=auto_decode,
                rounds=rounds,
                ban_regex=ban_regex,
                run_nsys_rules=nsys_rules,
            )
            s = data["summary"]
            win_score = float(s.get("ms_per_round") if s.get("ms_per_round") is not None else s["window_ms"])
            ks = _score_nsys_kernels(data, score_kernel_re=score_re, rounds=rounds)
            if score_re is not None and not ks["matched_names"]:
                raise RuntimeError(
                    f"`--score-kernel {score_kernel}` matched 0 kernels in run {idx}/{n_runs}."
                )
            runs.append({
                "run": idx,
                "report": str(rep_path),
                "score_ms": ks["matched_ms"] if score_re is not None else win_score,
                "window_score_ms": win_score,
                "compute_score_ms": ks["compute_ms"],
                "scrub_score_ms": ks["scrub_ms"],
                "scrub_names": ks["scrub_names"],
                "matched_names": ks["matched_names"],
                "data": data,
            })

    win_scores = [r["window_score_ms"] for r in runs]
    comp_scores = [r["compute_score_ms"] for r in runs]
    scrub_scores = [r["scrub_score_ms"] for r in runs]
    scrub_names = sorted({n for r in runs for n in r["scrub_names"]})
    has_scrub_sep = (
        score_re is None
        and bool(scrub_names)
        and all(c > 0.0 for c in comp_scores)
        and any(sc > 0.0 for sc in scrub_scores)
    )
    win_stats = robust_cv_and_bimodality(win_scores)
    comp_stats = robust_cv_and_bimodality(comp_scores) if has_scrub_sep else None

    cv_basis = "score_kernel" if score_re is not None else "window"
    scrub_jitter_isolated = False
    if score_re is not None:
        scores = [r["score_ms"] for r in runs]
        stats = robust_cv_and_bimodality(scores)
        rank_key = "score_ms"
    elif has_scrub_sep and comp_stats is not None:
        win_unstable = (
            win_stats["bimodal"]
            or win_stats["spread_pct"] > 5.0
            or (max_cv_pct is not None and win_stats["robust_cv_pct"] > max_cv_pct)
        )
        comp_stable = (
            (not comp_stats["bimodal"])
            and comp_stats["spread_pct"] <= 5.0
            and (max_cv_pct is None or comp_stats["robust_cv_pct"] <= max_cv_pct)
        )
        if win_unstable and comp_stable:
            cv_basis = "compute_excl_scrub"
            scrub_jitter_isolated = True
            scores = comp_scores
            stats = comp_stats
            rank_key = "compute_score_ms"
        else:
            scores = win_scores
            stats = win_stats
            rank_key = "window_score_ms"
    else:
        scores = win_scores
        stats = win_stats
        rank_key = "window_score_ms"

    # Pick median run (robust against first-run warmup spikes and clock jitter)
    ordered = sorted(runs, key=lambda r: r[rank_key])
    chosen = ordered[len(ordered) // 2]
    chosen_data = dict(chosen["data"])
    chosen_data["warnings"] = list(chosen_data.get("warnings") or [])
    spread_pct = stats["spread_pct"]
    robust_cv_pct = stats["robust_cv_pct"]
    bimodal = stats["bimodal"]
    cv_gate_passed = True
    if max_cv_pct is not None and len(scores) > 1 and (robust_cv_pct > max_cv_pct or bimodal):
        cv_gate_passed = False

    chosen_data["capture"] = {
        "best_of": n_runs,
        "fresh_process": True,
        "clocks_mhz": clocks_mhz,
        "gpu_lock": use_gpu_lock,
        "selected_run": chosen["run"],
        "selected_report": chosen["report"],
        "cv_score_basis": cv_basis,
        "score_kernel": score_kernel,
        "run_scores_ms": [round(x, 4) for x in scores],
        "window_scores_ms": [round(x, 4) for x in win_scores],
        "compute_scores_ms": [round(x, 4) for x in comp_scores] if has_scrub_sep else None,
        "compute_robust_cv_pct": comp_stats["robust_cv_pct"] if comp_stats is not None else None,
        "compute_spread_pct": comp_stats["spread_pct"] if comp_stats is not None else None,
        "scrub_scores_ms": [round(x, 4) for x in scrub_scores] if has_scrub_sep else None,
        "scrub_kernels": scrub_names,
        "scrub_jitter_isolated": scrub_jitter_isolated,
        "median_ms": stats["median"],
        "mad_ms": stats["mad"],
        "robust_cv_pct": robust_cv_pct,
        "spread_pct": spread_pct,
        "max_gap_pct": stats["max_gap_pct"],
        "bimodal": bimodal,
        "bimodal_clusters": stats["clusters"],
        "max_cv_pct": max_cv_pct,
        "cv_gate_passed": cv_gate_passed,
    }
    if scrub_jitter_isolated:
        chosen_data["warnings"].append(
            f"SCRUB_JITTER_ISOLATED: window spread={win_stats['spread_pct']}% (robust_cv={win_stats['robust_cv_pct']}%) "
            f"was driven by L2 scrub/flush helper(s) {scrub_names} ({min(scrub_scores):.3f}..{max(scrub_scores):.3f} ms), "
            f"while target compute kernels held robust_cv={robust_cv_pct}% (spread={spread_pct}%, "
            f"{min(comp_scores):.3f}..{max(comp_scores):.3f} ms); CV gate evaluated on non-scrub compute kernels."
        )
    if bimodal and stats["clusters"]:
        cl = stats["clusters"]
        chosen_data["warnings"].append(
            f"BIMODAL_REGIME_DETECTED: best-of-{n_runs} spread={spread_pct}%, max_gap={cl['gap_pct_of_mean']}% "
            f"-> mode_low={cl['low_median']} ms (n={cl['low_count']}), mode_high={cl['high_median']} ms (n={cl['high_count']}). "
            "Report BOTH operating modes, NOT their valley mean; inspect clocks/P-state/thermal throttling."
        )
    elif spread_pct > 5.0:
        chosen_data["warnings"].append(
            f"HIGH_RUN_VARIANCE: best-of-{n_runs} spread={spread_pct}% robust_cv={robust_cv_pct}% ({min(scores):.3f}..{max(scores):.3f} ms); verify pinned clocks & quiet box."
        )
    if not cv_gate_passed:
        chosen_data["warnings"].append(
            f"CV_GATE_FAILED: robust_cv={robust_cv_pct}% > --max-cv {max_cv_pct}% (bimodal={bimodal}, basis={cv_basis}); capture rejected fail-closed."
        )
    if json_out is not None:
        atomic_write_json(json_out, chosen_data)
    return chosen_data


def _select_kernels_from_nsys(
    nsys_data: dict[str, Any],
    *,
    top_n: int = 8,
    min_cov_pct: float = 75.0,
) -> list[str]:
    """Select smallest prefix of hot non-scrub NSYS kernels reaching `min_cov_pct` (up to `top_n`)."""
    all_kernels = sorted(
        nsys_data.get("kernels") or [],
        key=lambda k: (-float(k.get("pct_kernel_time") or 0.0), -float(k.get("total_ms") or 0.0)),
    )
    if not all_kernels:
        raise RuntimeError("`--from-nsys` report contains 0 kernels.")
    non_scrub = [k for k in all_kernels if not _SCRUB_KERNEL_RE.search(str(k.get("short_name") or ""))]
    kernels = non_scrub or all_kernels
    tot_ms = sum(float(k.get("total_ms") or 0.0) for k in kernels)
    chosen: list[str] = []
    cum_pct = 0.0
    for k in kernels:
        sn = str(k.get("short_name") or "").strip()
        if not sn:
            continue
        if sn not in chosen:
            chosen.append(sn)
            if tot_ms > 0.0 and non_scrub:
                cum_pct += 100.0 * float(k.get("total_ms") or 0.0) / tot_ms
            else:
                cum_pct += float(k.get("pct_kernel_time") or 0.0)
        if len(chosen) >= top_n or (cum_pct >= min_cov_pct and len(chosen) >= 1):
            break
    return chosen


def capture_ncu_batch(
    out_base: Path,
    kernel_specs: list[str],
    cmd_argv: list[str],
    *,
    capture_single_fn: Callable[..., dict[str, Any]],
    analyze_ncu_fn: Callable[..., dict[str, Any]],
    from_nsys_data: dict[str, Any] | None = None,
    top_n: int = 8,
    min_cov_pct: float = 75.0,
    raw_regex: bool = False,
    launch_count: int = 1,
    launch_skip: int | None = None,
    launch_skip_before_match: int | None = None,
    target_processes: str | None = None,
    extra_ncu_args: list[str] | None = None,
    ncu_set: str = "full",
    metrics: str | None = None,
    clock_control: str = "none",
    clocks_mhz: int | None = None,
    no_sudo: bool = False,
    json_out: Path | None = None,
    allow_missing: bool = False,
    timeout_secs: int = 300,
    use_gpu_lock: bool = True,
    gpu_idx: int = 0,
) -> dict[str, Any]:
    """Capture 1..N kernels (explicit `-k` list or `--from-nsys`), optionally lock clocks, and auto-merge NCU JSON."""
    specs = list(kernel_specs)
    if from_nsys_data is not None:
        for sn in _select_kernels_from_nsys(from_nsys_data, top_n=top_n, min_cov_pct=min_cov_pct):
            if sn not in specs:
                specs.append(sn)
    if not specs:
        raise RuntimeError("Provide at least one `-k <kernel>` or `--from-nsys <diag_nsys.json>`.")

    if not no_sudo and detect_no_new_privs():
        raise RuntimeError(
            "Cannot run `sudo -n ncu` because `NoNewPrivs=1` in this process. "
            "Pass `--no-sudo` if running inside a SYS_ADMIN container, or run on host shell."
        )

    captures: list[dict[str, Any]] = []
    rep_paths: list[Path] = []
    missing_specs: list[str] = []

    with gpu_lock(gpu=gpu_idx, enabled=use_gpu_lock), locked_gpu_clocks(clocks_mhz, gpu_idx=gpu_idx):
        if len(specs) == 1:
            try:
                rep = capture_single_fn(
                    out_base,
                    specs[0],
                    cmd_argv,
                    raw_regex=raw_regex,
                    launch_count=launch_count,
                    launch_skip=launch_skip,
                    launch_skip_before_match=launch_skip_before_match,
                    target_processes=target_processes,
                    extra_ncu_args=extra_ncu_args,
                    ncu_set=ncu_set,
                    metrics=metrics,
                    clock_control=clock_control,
                    no_sudo=no_sudo,
                    timeout_secs=timeout_secs,
                )
                captures.append(rep)
                rep_paths.append(Path(rep["report_path"]))
            except RuntimeError as exc:
                if allow_missing:
                    missing_specs.append(f"{specs[0]}: {str(exc)[:140]}")
                else:
                    raise
        else:
            out_dir = out_base.parent / out_base.stem if (not out_base.is_dir() and out_base.suffix in (".ncu-rep", ".ncu-repz")) else out_base
            out_dir.mkdir(parents=True, exist_ok=True)
            for idx, sp in enumerate(specs):
                slug = re.sub(r"[^A-Za-z0-9_]+", "_", sp.split("<", 1)[0])[:32].strip("_") or f"k{idx}"
                k_out = out_dir / f"k{idx:02d}_{slug}"
                try:
                    rep = capture_single_fn(
                        k_out,
                        sp,
                        cmd_argv,
                        raw_regex=raw_regex,
                        launch_count=launch_count,
                        launch_skip=launch_skip,
                        launch_skip_before_match=launch_skip_before_match,
                        target_processes=target_processes,
                        extra_ncu_args=extra_ncu_args,
                        ncu_set=ncu_set,
                        metrics=metrics,
                        clock_control=clock_control,
                        no_sudo=no_sudo,
                        timeout_secs=timeout_secs,
                    )
                    captures.append(rep)
                    rep_paths.append(Path(rep["report_path"]))
                except RuntimeError as exc:
                    if allow_missing:
                        missing_specs.append(f"{sp}: {str(exc)[:140]}")
                    else:
                        raise

    merged_ncu: dict[str, Any] | None = None
    if json_out is not None and rep_paths:
        merged_ncu = analyze_ncu_fn(rep_paths)
        atomic_write_json(json_out, merged_ncu)

    if len(specs) == 1 and json_out is None and captures:
        # Preserve exact backwards-compatible single-kernel capture output dict
        return captures[0]

    return {
        "kind": "ncu_capture",
        "clocks_mhz": clocks_mhz,
        "requested_kernels": specs,
        "captured_count": len(captures),
        "missing_kernels": missing_specs,
        "report_paths": [str(p) for p in rep_paths],
        "json_out": str(json_out) if json_out else None,
        "merged_kernel_count": merged_ncu["kernel_count"] if merged_ncu else None,
        "captures": captures,
    }

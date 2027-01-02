"""Single-method attribution / ablation runner (`attribution_ms = ms_ablated - ms_champion`)."""
from __future__ import annotations

import math
import re
import shlex
import time
from typing import Any

from .common import gpu_lock, locked_gpu_clocks, robust_cv_and_bimodality, run_cmd
from .parsing import parse_locale_float


def _time_command(
    cmd_str: str,
    *,
    warmup: int,
    iters: int,
    metric_regex: re.Pattern[str] | None,
    timeout_secs: int,
) -> dict[str, Any]:
    argv = shlex.split(cmd_str)
    if not argv:
        raise RuntimeError("Empty command string in `ablate`.")
    for _ in range(max(0, warmup)):
        wres = run_cmd(argv, timeout=timeout_secs)
        if wres.returncode != 0:
            return {
                "ok": False,
                "error": f"warmup failed (rc={wres.returncode}): {(wres.stderr or wres.stdout).strip()[-240:]}",
                "samples_ms": [],
                "stats": None,
            }

    samples: list[float] = []
    for i in range(max(1, iters)):
        t0 = time.perf_counter()
        res = run_cmd(argv, timeout=timeout_secs)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        if res.returncode != 0:
            return {
                "ok": False,
                "error": f"iter {i + 1}/{iters} failed (rc={res.returncode}): {(res.stderr or res.stdout).strip()[-240:]}",
                "samples_ms": samples,
                "stats": None,
            }
        if metric_regex is not None:
            combined = (res.stdout or "") + "\n" + (res.stderr or "")
            m = metric_regex.search(combined)
            if not m:
                return {
                    "ok": False,
                    "error": f"iter {i + 1}/{iters}: `--metric-regex` `{metric_regex.pattern}` matched nothing in output",
                    "samples_ms": samples,
                    "stats": None,
                }
            val_str = m.group(1) if m.lastindex and m.lastindex >= 1 else m.group(0)
            val = parse_locale_float(val_str)
            if val is None or not math.isfinite(val):
                return {
                    "ok": False,
                    "error": f"iter {i + 1}/{iters}: non-numeric metric match `{val_str}`",
                    "samples_ms": samples,
                    "stats": None,
                }
            samples.append(val)
        else:
            samples.append(round(wall_ms, 4))

    stats = robust_cv_and_bimodality(samples)
    return {
        "ok": True,
        "error": None,
        "samples_ms": [round(s, 4) for s in samples],
        "stats": stats,
    }


def run_ablation(
    champion_cmd: str,
    variants: list[tuple[str, str]],
    *,
    warmup: int = 1,
    iters: int = 5,
    noise_pct: float = 2.0,
    clocks_mhz: int | None = None,
    metric_regex: str | None = None,
    timeout_secs: int = 180,
    use_gpu_lock: bool = True,
    gpu_idx: int = 0,
) -> dict[str, Any]:
    """Benchmark champion vs single-method ablated variants and compute causal attribution."""
    if not champion_cmd.strip():
        raise RuntimeError("Provide `--champion <cmd>` for `ablate`.")
    if not variants:
        raise RuntimeError("Provide at least one `--variant name=<cmd>` for `ablate`.")
    m_re = re.compile(metric_regex, re.MULTILINE) if metric_regex else None

    with gpu_lock(gpu=gpu_idx, enabled=use_gpu_lock), locked_gpu_clocks(clocks_mhz, gpu_idx=gpu_idx):
        champ = _time_command(
            champion_cmd,
            warmup=warmup,
            iters=iters,
            metric_regex=m_re,
            timeout_secs=timeout_secs,
        )
        if not champ["ok"] or not champ["stats"]:
            raise RuntimeError(f"Champion benchmark failed: {champ['error']}")
        champ_med = float(champ["stats"]["median"])

        attributions: list[dict[str, Any]] = []
        harmful_or_noop: list[str] = []
        failed_variants: list[str] = []

        for name, vcmd in variants:
            vres = _time_command(
                vcmd,
                warmup=warmup,
                iters=iters,
                metric_regex=m_re,
                timeout_secs=timeout_secs,
            )
            if not vres["ok"] or not vres["stats"]:
                failed_variants.append(name)
                attributions.append({
                    "method": name,
                    "command": vcmd,
                    "status": "FAILED",
                    "flag": "VARIANT_FAILED",
                    "error": vres["error"],
                    "champion_ms": round(champ_med, 4),
                    "ablated_ms": None,
                    "attribution_ms": None,
                    "attribution_pct": None,
                    "contributed": None,
                    "stats": None,
                })
                continue

            abl_med = float(vres["stats"]["median"])
            attr_ms = round(abl_med - champ_med, 4)
            attr_pct = round(100.0 * attr_ms / max(1e-9, champ_med), 2)
            if attr_pct > noise_pct:
                status = "HELPED"
                flag = None
                contributed = True
            elif attr_pct < -noise_pct:
                status = "HARMFUL"
                flag = "HARMFUL_OR_NOOP_REMOVE"
                contributed = False
                harmful_or_noop.append(name)
            else:
                status = "NOOP_NOISE"
                flag = "HARMFUL_OR_NOOP_REMOVE"
                contributed = False
                harmful_or_noop.append(name)

            attributions.append({
                "method": name,
                "command": vcmd,
                "status": status,
                "flag": flag,
                "champion_ms": round(champ_med, 4),
                "ablated_ms": round(abl_med, 4),
                "attribution_ms": attr_ms,
                "attribution_pct": attr_pct,
                "contributed": contributed,
                "samples_ms": vres["samples_ms"],
                "stats": vres["stats"],
            })

    attributions.sort(
        key=lambda a: (
            0 if a["attribution_ms"] is not None else 1,
            -(a["attribution_ms"] if a["attribution_ms"] is not None else -1e18),
        )
    )
    return {
        "kind": "ablate",
        "clocks_mhz": clocks_mhz,
        "gpu_lock": use_gpu_lock,
        "warmup": warmup,
        "iters": iters,
        "noise_threshold_pct": noise_pct,
        "metric_source": f"regex:{metric_regex}" if metric_regex else "wall_ms",
        "champion": {
            "command": champion_cmd,
            "median_ms": round(champ_med, 4),
            "samples_ms": champ["samples_ms"],
            "stats": champ["stats"],
        },
        "attributions": attributions,
        "harmful_or_noop": harmful_or_noop,
        "failed_variants": failed_variants,
        "all_helped": len(harmful_or_noop) == 0 and len(failed_variants) == 0,
    }

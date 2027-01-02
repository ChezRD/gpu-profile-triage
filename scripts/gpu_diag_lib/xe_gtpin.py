"""Intel GTPin per-instruction SIMD/SLM-BC profiler (`xe-gtpin`) and `cliloader` OpenCL GPU/CPU trace runner."""
from __future__ import annotations

import os
import re
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

from .common import atomic_write_json, get_work_tmp_root
from .config_loader import load_xe_gtpin_rules_cfg
from .docker_tool import acquire_docker_session, run_in_docker_session
from .file_routing import resolve_tool_backend
from .xe_profiler_parts.sysfs_env import locked_xe_clocks


def parse_gtpin_simdprof(
    text: str,
    *,
    kernel_regex: str | None = None,
    config_dir: Path | None = None,
) -> dict[str, Any]:
    """Parse GTPin `simdprof` output into per-kernel SIMD efficiency and low-efficiency warnings."""
    cfg = load_xe_gtpin_rules_cfg(config_dir)
    th = cfg.get("thresholds") or {}
    pats = cfg.get("patterns") or {}
    min_eff = float(th.get("min_simd_efficiency_pct") or 75.0)
    k_re = re.compile(str(pats["simdprof_kernel"]))
    bbl_re = re.compile(str(pats["simdprof_bbl"]))
    k_flt = re.compile(kernel_regex) if kernel_regex else None

    kernels: list[dict[str, Any]] = []
    cur: dict[str, Any] | None = None

    def _finalize(k: dict[str, Any]) -> None:
        tot = int(k["total_lanes"])
        act = int(k["active_lanes"])
        eff = round((100.0 * act / tot), 2) if tot > 0 else 100.0
        k["simd_efficiency_pct"] = eff
        k["top_divergent_bbls"] = sorted(k["bbls"], key=lambda b: b["simd_eff_pct"])[:5]
        kernels.append(k)

    for raw in text.splitlines():
        s = raw.strip()
        mk = k_re.match(s)
        if mk:
            if cur is not None:
                _finalize(cur)
            kname = mk.group(1)
            cur = {
                "kernel": kname,
                "simd": int(mk.group(2)) if mk.group(2) else None,
                "active_lanes": 0,
                "total_lanes": 0,
                "simd_efficiency_pct": 100.0,
                "bbls": [],
            }
            continue
        if cur is None:
            continue
        mb = bbl_re.search(s)
        if mb:
            bbl_id = int(mb.group(1))
            execs = int(mb.group(2))
            act = int(mb.group(3))
            tot = int(mb.group(4))
            eff = float(mb.group(5)) if mb.group(5) else (round(100.0 * act / tot, 2) if tot > 0 else 100.0)
            cur["active_lanes"] += act
            cur["total_lanes"] += tot
            cur["bbls"].append({
                "bbl": bbl_id,
                "execs": execs,
                "active_lanes": act,
                "total_lanes": tot,
                "simd_eff_pct": eff,
            })

    if cur is not None:
        _finalize(cur)

    if k_flt:
        kernels = [k for k in kernels if k_flt.search(str(k["kernel"]))]

    warnings: list[dict[str, Any]] = []
    for k in kernels:
        if float(k["simd_efficiency_pct"]) < min_eff:
            warnings.append({
                "code": "XE_GTPIN_LOW_SIMD_EFFICIENCY",
                "kernel": k["kernel"],
                "simd_efficiency_pct": k["simd_efficiency_pct"],
                "threshold_pct": min_eff,
                "advice": "Eliminate intra-subgroup lane divergence or switch to uniform subgroup ballot/shuffle layout.",
            })

    return {
        "kind": "xe_gtpin",
        "tool": "simdprof",
        "passed": len(warnings) == 0,
        "kernels": kernels,
        "warnings": warnings,
        "min_simd_efficiency_pct": min_eff,
    }


def parse_cliloader_timing(
    text: str,
    *,
    wall_ms: float = 0.0,
    returncode: int = 0,
    config_dir: Path | None = None,
) -> dict[str, Any]:
    """Parse `cliloader` DevicePerformanceTiming table into native `kind='xe_trace'` JSON."""
    cfg = load_xe_gtpin_rules_cfg(config_dir)
    row_re = re.compile(str((cfg.get("patterns") or {})["cliloader_row"]))

    kernels: list[dict[str, Any]] = []
    total_busy_ns = 0
    for raw in text.splitlines():
        m = row_re.match(raw)
        if not m:
            continue
        name = m.group(1).strip()
        if name.lower() in ("function name", "kernel"):
            continue
        calls = int(m.group(2))
        tot_ns = int(m.group(3))
        avg_ns = int(m.group(4))
        pct = float(m.group(5))
        total_busy_ns += tot_ns
        kernels.append({
            "name": name,
            "short_name": name,
            "calls": calls,
            "total_ms": round(tot_ns * 1e-6, 4),
            "avg_us": round(avg_ns * 1e-3, 3),
            "pct_kernel_time": pct,
        })

    kernels.sort(key=lambda r: float(r["total_ms"]), reverse=True)
    busy_ms = round(total_busy_ns * 1e-6, 3)
    eff_wall = round(wall_ms if wall_ms > 0 else busy_ms, 3)
    idle_pct = round(max(0.0, (eff_wall - busy_ms) / eff_wall * 100.0), 2) if eff_wall > 0 else 0.0
    return {
        "kind": "xe_trace",
        "profiler": "cliloader",
        "returncode": returncode,
        "summary": {
            "window_wall_ms": eff_wall,
            "gpu_busy_ms": busy_ms,
            "gpu_idle_pct": idle_pct,
        },
        "kernels": kernels,
        "xe_telemetry": {},
        "memory": {},
        "warnings": [],
    }


def run_cliloader_trace(
    cmd_argv: list[str],
    *,
    timeout_secs: int = 180,
    prefer_docker: bool = False,
    json_out: Path | None = None,
) -> dict[str, Any]:
    """Run an OpenCL GPU or Intel OpenCL CPU command under `cliloader` and emit native `kind='xe_trace'` JSON."""
    if not cmd_argv:
        raise RuntimeError("Provide target command after `--` for `cliloader` trace.")
    cfg = load_xe_gtpin_rules_cfg()
    cli_env = {str(k): str(v) for k, v in ((cfg.get("cliloader") or {}).get("env") or {}).items() if str(v)}
    res = resolve_tool_backend("cliloader", prefer_docker=prefer_docker)
    env = {**os.environ, **cli_env}
    t0 = time.monotonic()
    if res.mode == "host" and res.host_bin is not None:
        p = subprocess.run([str(res.host_bin), *cmd_argv], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=timeout_secs, check=False)
        rc, out, tc = p.returncode, p.stdout or "", f"host:{res.host_bin}"
    elif res.mode == "docker" and res.docker_target:
        cwd = Path.cwd().resolve()
        with acquire_docker_session(res.docker_target, required_paths=[cwd], rw_paths=[cwd], auto_build=True) as sess:
            p = run_in_docker_session(sess, "cliloader", cmd_argv, timeout=timeout_secs, env=cli_env)
            rc, out, tc = p.returncode, (p.stdout or "") + "\n" + (p.stderr or ""), f"docker:{res.docker_target}"
    else:
        raise RuntimeError("`cliloader` unavailable on host and no Docker fallback configured.")
    wall_ms = round((time.monotonic() - t0) * 1000.0, 1)
    rep = parse_cliloader_timing(out, wall_ms=wall_ms, returncode=rc)
    rep["toolchain"] = tc
    if json_out is not None:
        atomic_write_json(json_out, rep)
    return rep


def run_xe_gtpin(
    cmd_argv: list[str],
    *,
    tool: str = "simdprof",
    kernel_regex: str | None = None,
    clocks_mhz: int | None = None,
    timeout_secs: int | None = None,
    prefer_docker: bool = False,
    json_out: Path | None = None,
) -> dict[str, Any]:
    """Run Intel GTPin (`simdprof`/`latency`/`slm_bc`) with host->docker fallback and optional clock locking."""
    if not cmd_argv:
        raise RuntimeError("Provide target command after `--` for `xe-gtpin`.")
    cfg = load_xe_gtpin_rules_cfg()
    tools = cfg.get("gtpin_tools") or {}
    if tool not in tools:
        raise ValueError(f"Unknown GTPin tool `{tool}` in `config/xe/gtpin_rules.toml` (available: {', '.join(sorted(tools.keys()))}).")
    tspec = tools[tool]
    eff_timeout = int(timeout_secs if timeout_secs is not None else (cfg.get("thresholds") or {}).get("default_timeout_secs", 240))
    res = resolve_tool_backend("gtpin", prefer_docker=prefer_docker)

    tmp_root = get_work_tmp_root()
    with tempfile.TemporaryDirectory(prefix="gd_gtpin_", dir=str(tmp_root)) as td:
        out_dir = Path(td)
        gtpin_args = [*[str(a) for a in (tspec.get("args") or ())], "--output_dir", str(out_dir), "--", *cmd_argv]
        t0 = time.monotonic()
        with locked_xe_clocks(clocks_mhz):
            if res.mode == "host" and res.host_bin is not None:
                p = subprocess.run([str(res.host_bin), *gtpin_args], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=eff_timeout, check=False)
                rc, out, tc = p.returncode, p.stdout or "", f"host:{res.host_bin}"
            elif res.mode == "docker" and res.docker_target:
                cwd = Path.cwd().resolve()
                with acquire_docker_session(res.docker_target, required_paths=[cwd, out_dir], rw_paths=[out_dir], auto_build=True) as sess:
                    p = run_in_docker_session(sess, "gtpin", gtpin_args, timeout=eff_timeout)
                    rc, out, tc = p.returncode, (p.stdout or "") + "\n" + (p.stderr or ""), f"docker:{res.docker_target}"
            else:
                raise RuntimeError("`gtpin` unavailable on host and no Docker fallback configured.")
        wall_ms = round((time.monotonic() - t0) * 1000.0, 1)

        report_glob = str(tspec.get("report_glob") or "**/*.out")
        found = sorted(out_dir.glob(report_glob))
        raw_report = found[0].read_text(encoding="utf-8", errors="replace") if found else out

    parsed = parse_gtpin_simdprof(raw_report, kernel_regex=kernel_regex) if tool == "simdprof" else {
        "kind": "xe_gtpin",
        "tool": tool,
        "passed": rc == 0,
        "kernels": [],
        "warnings": [],
    }
    parsed["toolchain"] = tc
    parsed["returncode"] = rc
    parsed["wall_ms"] = wall_ms
    if rc != 0:
        parsed["passed"] = False
    if json_out is not None:
        atomic_write_json(json_out, parsed)
    return parsed


__all__ = [
    "parse_cliloader_timing",
    "parse_gtpin_simdprof",
    "run_cliloader_trace",
    "run_xe_gtpin",
]

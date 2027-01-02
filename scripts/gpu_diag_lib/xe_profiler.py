"""Intel Arc / Xe GPU profiling, tracing, hotspots, clock locking, and canonical nsys/ncu schema adapters."""
from __future__ import annotations

import contextlib
import csv
import json
import os
import re
import shutil
import statistics
import subprocess
import tempfile
import threading
import time
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from .common import atomic_write_json, robust_cv_and_bimodality, run_cmd
from .config_loader import load_xe_isa_gates_cfg, load_xe_rungs_cfg

# Known Intel Arc hardware ceilings (loaded from `config/xe/rungs.toml` `[pci_devices.*]`)
_XE_DEV_SPECS: dict[str, dict[str, Any]] = {
    str(dev_id).strip().lower(): dict(spec)
    for dev_id, spec in (load_xe_rungs_cfg().get("pci_devices") or {}).items()
}
_XE_TOOL_SEARCH_DIRS: tuple[str, ...] = tuple(
    str(p) for p in ((load_xe_isa_gates_cfg().get("tools") or {}).get("bin_search_dirs") or ())
)


def _find_intel_bin(name: str, extra_dirs: tuple[str, ...] = ()) -> str | None:
    p = shutil.which(name)
    if p:
        return p
    search = [*_XE_TOOL_SEARCH_DIRS, str(Path.home() / ".local/bin"), *extra_dirs]
    for d in search:
        cand = Path(d) / name
        if cand.is_file() and os.access(cand, os.X_OK):
            return str(cand)
    return None


def _detect_intel_card() -> Path | None:
    drm = Path("/sys/class/drm")
    if not drm.is_dir():
        return None
    for card in sorted(drm.glob("card[0-9]*")):
        if "-" in card.name:
            continue
        vendor = card / "device/vendor"
        if vendor.is_file() and vendor.read_text(errors="ignore").strip().lower() == "0x8086":
            return card
    return None


def _read_int(path: Path) -> int | None:
    try:
        return int(path.read_text(encoding="utf-8", errors="ignore").strip())
    except (OSError, ValueError, TypeError):
        return None


def _read_str(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8", errors="ignore").strip()
    except (OSError, TypeError):
        return None


def _gt0_dir(card: Path) -> Path | None:
    for cand in (card / "gt/gt0", card / "device/tile0/gt0/freq0"):
        if cand.is_dir():
            return cand
    return None


def _get_engine_watchdog(card: Path) -> dict[str, dict[str, int | None]]:
    """Read i915 or xe KMD per-engine timeout/preempt/timeslice settings (critical for GPU-resident kernels)."""
    out: dict[str, dict[str, int | None]] = {}
    eng_dir = card / "engine"
    if eng_dir.is_dir():
        for name in ("ccs0", "rcs0", "bcs0"):
            ed = eng_dir / name
            if ed.is_dir():
                out[name] = {
                    "heartbeat_ms": _read_int(ed / "heartbeat_interval_ms"),
                    "preempt_ms": _read_int(ed / "preempt_timeout_ms"),
                    "timeslice_ms": _read_int(ed / "timeslice_duration_ms"),
                }
        return out
    xe_eng_dir = card / "device/tile0/gt0/engines"
    if xe_eng_dir.is_dir():
        for name in ("ccs", "rcs", "bcs"):
            ed = xe_eng_dir / name
            if ed.is_dir():
                preempt_us = _read_int(ed / "preempt_timeout_us")
                ts_us = _read_int(ed / "timeslice_duration_us")
                out[name] = {
                    "job_timeout_ms": _read_int(ed / "job_timeout_ms"),
                    "preempt_us": preempt_us,
                    "preempt_ms": (preempt_us // 1000) if preempt_us is not None else None,
                    "timeslice_us": ts_us,
                }
    return out


def _get_throttle_reasons(card: Path) -> dict[str, int]:
    out: dict[str, int] = {}
    xe_th = card / "device/tile0/gt0/freq0/throttle"
    if xe_th.is_dir():
        st = _read_int(xe_th / "status")
        if st is not None:
            out["status"] = st
        for key in ("pl1", "pl2", "pl4", "prochot", "thermal", "ratl", "vr_tdc", "vr_thermalert"):
            val = _read_int(xe_th / f"reason_{key}")
            if val is not None:
                out[key] = val
        return out
    gt0 = _gt0_dir(card)
    if gt0 is None:
        return {}
    for key in ("status", "pl1", "pl2", "pl4", "prochot", "thermal", "ratl", "vr_tdc", "vr_thermalert"):
        val = _read_int(gt0 / f"throttle_reason_{key}")
        if val is not None:
            out[key] = val
    return out


def _get_card_clocks(card: Path) -> dict[str, int | None]:
    names = ("act", "cur", "min", "max", "boost", "RP0", "RP1", "RPn")
    res: dict[str, int | None] = {}
    xe_freq = card / "device/tile0/gt0/freq0"
    gt0 = card / "gt/gt0"
    if xe_freq.is_dir():
        xe_map = {
            "act": "act_freq",
            "cur": "cur_freq",
            "min": "min_freq",
            "max": "max_freq",
            "boost": "max_freq",
            "RP0": "rp0_freq",
            "RP1": "rpe_freq",
            "RPn": "rpn_freq",
        }
        for k, fname in xe_map.items():
            res[k] = _read_int(xe_freq / fname)
    else:
        for k in names:
            v = _read_int(card / f"gt_{k}_freq_mhz")
            if v is None and gt0.is_dir():
                v = _read_int(gt0 / f"rps_{k}_freq_mhz")
            res[k] = v
    if gt0.is_dir():
        slpc = _read_int(gt0 / "slpc_ignore_eff_freq")
        if slpc is not None:
            res["slpc_ignore_eff_freq"] = slpc
    return res


def _resolve_pcie_links(card: Path) -> dict[str, Any]:
    """Resolve both GPU endpoint PCIe link and real upstream bridge link (avoids DG2 on-card switch x1 Gen1 illusion)."""
    dev_dir = (card / "device").resolve()
    def _read_link(d: Path) -> dict[str, Any]:
        return {
            "pci_slot": d.name,
            "vendor": (_read_str(d / "vendor") or "").lower(),
            "device": (_read_str(d / "device") or "").lower(),
            "current_speed": _read_str(d / "current_link_speed"),
            "current_width": _read_int(d / "current_link_width"),
            "max_speed": _read_str(d / "max_link_speed"),
            "max_width": _read_int(d / "max_link_width"),
        }
    ep = _read_link(dev_dir)
    upstream = ep
    via_bridge = False
    cur = dev_dir.parent
    for _ in range(4):
        if not (cur / "vendor").is_file():
            break
        lk = _read_link(cur)
        if lk["vendor"] == "0x8086" and (
            lk["device"] in ("0x4fa0", "0x4fa1", "0x4f90", "0xe2ff")
            or ((lk["max_width"] or 0) > (upstream["max_width"] or 0))
        ):
            upstream = lk
            via_bridge = True
        cur = cur.parent
    return {
        "endpoint": ep,
        "upstream": upstream,
        "behind_oncard_switch": via_bridge,
    }


def _intel_gpu_meta(card: Path | None = None) -> dict[str, Any]:
    card = card or _detect_intel_card()
    if card is None:
        return {"name": "Intel Xe (unknown)", "sm_count": 28, "xe_cores": 28, "bw_gb_s": 512.0, "memory_bandwidth_gb_s": 512.0}
    dev_id = (_read_str(card / "device/device") or "").lower()
    spec = _XE_DEV_SPECS.get(dev_id, {"name": f"Intel Xe ({dev_id})", "xe_cores": 28, "bw_gb_s": 512.0, "vram_gb": 8.0})
    clks = _get_card_clocks(card)
    return {
        "name": spec["name"],
        "device_id": dev_id,
        "card": card.name,
        "pci_slot": (card / "device").resolve().name,
        "sm_count": spec["xe_cores"],
        "xe_cores": spec["xe_cores"],
        "bw_gb_s": spec["bw_gb_s"],
        "memory_bandwidth_gb_s": spec["bw_gb_s"],
        "vram_gb": spec["vram_gb"],
        "rp0_mhz": clks.get("RP0"),
    }


@contextlib.contextmanager
def locked_xe_clocks(clocks_mhz: int | None, card: Path | None = None) -> Iterator[dict[str, Any]]:
    """Lock Intel Arc GT min/max/boost clocks via sysfs and restore on exit."""
    info: dict[str, Any] = {"requested_mhz": clocks_mhz, "locked": False, "restored": False}
    if clocks_mhz is None or clocks_mhz <= 0:
        yield info
        return
    card = card or _detect_intel_card()
    if card is None:
        info["error"] = "No Intel DRM card found under /sys/class/drm."
        yield info
        return
    before = _get_card_clocks(card)
    info["before"] = before
    rp0 = before.get("RP0") or 2400
    rpn = before.get("RPn") or 300
    target = max(rpn, min(rp0, int(clocks_mhz)))
    info["target_mhz"] = target
    xe_freq = card / "device/tile0/gt0/freq0"
    slpc_path = card / "gt/gt0/slpc_ignore_eff_freq"
    slpc_before = before.get("slpc_ignore_eff_freq")
    info["slpc_ignore_eff_freq_before"] = slpc_before
    if xe_freq.is_dir():
        cmd = f"echo {target} > {xe_freq}/min_freq && echo {target} > {xe_freq}/max_freq"
    else:
        parts = []
        if slpc_path.is_file():
            parts.append(f"echo 1 > {slpc_path}")
        parts.extend([
            f"echo {target} > {card}/gt_min_freq_mhz",
            f"echo {target} > {card}/gt_max_freq_mhz",
            f"echo {target} > {card}/gt_boost_freq_mhz",
        ])
        cmd = " && ".join(parts)
    res = run_cmd(["sudo", "-n", "sh", "-c", cmd], timeout=10)
    if res.returncode == 0:
        info["locked"] = True
        if slpc_path.is_file():
            info["slpc_ignore_eff_freq_locked"] = 1
    else:
        info["error"] = (res.stderr or res.stdout).strip()
    try:
        yield info
    finally:
        if info["locked"] and before.get("min") and before.get("max"):
            bmin = before["min"]
            bmax = before["max"]
            bboost = before.get("boost") or bmax
            if xe_freq.is_dir():
                rcmd = f"echo {bmin} > {xe_freq}/min_freq && echo {bmax} > {xe_freq}/max_freq"
            else:
                rparts = []
                if slpc_path.is_file():
                    rparts.append(f"echo {0 if slpc_before is None else slpc_before} > {slpc_path}")
                rparts.extend([
                    f"echo {bmin} > {card}/gt_min_freq_mhz",
                    f"echo {bmax} > {card}/gt_max_freq_mhz",
                    f"echo {bboost} > {card}/gt_boost_freq_mhz",
                ])
                rcmd = " && ".join(rparts)
            r = run_cmd(["sudo", "-n", "sh", "-c", rcmd], timeout=10)
            info["restored"] = r.returncode == 0


def xe_env_check() -> dict[str, Any]:
    warnings: list[str] = []
    card = _detect_intel_card()
    gpu_info: dict[str, Any] = {}
    if card is None:
        warnings.append("No Intel GPU (vendor 0x8086) found in /sys/class/drm/card*.")
    else:
        clocks = _get_card_clocks(card)
        bar2_gib: float | None = None
        res_file = card / "device/resource"
        if res_file.is_file():
            lines = res_file.read_text(errors="ignore").splitlines()
            if len(lines) >= 3:
                parts = lines[2].split()
                if len(parts) >= 2:
                    try:
                        s, e = int(parts[0], 16), int(parts[1], 16)
                        if e > s:
                            bar2_gib = round((e - s + 1) / (1024 ** 3), 2)
                    except ValueError:
                        pass
        meta = _intel_gpu_meta(card)
        pcie = _resolve_pcie_links(card)
        throttles = _get_throttle_reasons(card)
        watchdog = _get_engine_watchdog(card)
        drv_name = (card / "device/driver").resolve().name if (card / "device/driver").exists() else None
        gpu_info = {
            **meta,
            "driver": drv_name,
            "bar2_gib": bar2_gib,
            "clocks_mhz": clocks,
            "pcie": pcie,
            "throttle_reasons": throttles,
            "engine_watchdog": watchdog,
            "copy_engines_l0_est": 1 if (meta.get("device_id") or "").startswith("0x56a") else None,
        }
        if bar2_gib is not None and bar2_gib < 1.0:
            warnings.append(f"BAR2 size is only {bar2_gib} GiB (ReBAR disabled? Expect 8+ GiB on Arc A750/A770).")
        up_w = (pcie.get("upstream") or {}).get("current_width")
        up_spd = (pcie.get("upstream") or {}).get("current_speed") or ""
        if up_w is not None and up_w < 8:
            warnings.append(
                f"Upstream PCIe link width is x{up_w} ({up_spd}) on {(pcie.get('upstream') or {}).get('pci_slot')} (expected x16; note GPU endpoint behind DG2 switch reports x1)."
            )
        if clocks.get("slpc_ignore_eff_freq") == 0:
            warnings.append(
                "GuC SLPC slpc_ignore_eff_freq=0: short compute bursts (<10 ms) can stall at 600 MHz RP1 unless `xe-trace --clocks` sets slpc_ignore_eff_freq=1."
            )
        if drv_name == "i915" and (meta.get("device_id") or "").startswith("0x56a"):
            gpu_info["driver_notes"] = [
                "i915 on DG2: ZE_MEMORY_COMPRESSION_HINTS_EXT_FLAG_COMPRESSED is a silent no-op; zexDriverImportExternalPointer pins plain malloc/mmap to full PCIe DMA rate; single BCS0 serializes H2D+D2H."
            ]
        elif drv_name == "xe" and (meta.get("device_id") or "").startswith("0x56a"):
            gpu_info["driver_notes"] = [
                "xe KMD on DG2 (L0 26.44): NEVER use zeMemAllocHost flags=2u (BIAS_UNCACHED stickily poisons CCS0 11-32x); use ev_both (0u + zeEventHostSignal); BCS0 chokes active CCS0 compute 2.05-7.03x (use by_cpu<=48KiB or intra-kernel fused_eu_h2d); dmesg resets log as Engine reset|Timedout job|CAT error."
            ]

    i915_paranoid = _read_int(Path("/proc/sys/dev/i915/perf_stream_paranoid"))
    xe_obs_paranoid = _read_int(Path("/proc/sys/dev/xe/observation_paranoid"))
    perf_paranoid = _read_int(Path("/proc/sys/kernel/perf_event_paranoid"))
    active_drv = gpu_info.get("driver")
    if active_drv == "xe":
        if xe_obs_paranoid is not None and xe_obs_paranoid != 0:
            warnings.append(
                f"dev.xe.observation_paranoid={xe_obs_paranoid} (set `sudo sysctl -w dev.xe.observation_paranoid=0` for unprivileged OA/EU metrics on xe KMD)."
            )
    elif i915_paranoid is not None and i915_paranoid != 0:
        warnings.append(
            f"dev.i915.perf_stream_paranoid={i915_paranoid} (set `sudo sysctl -w dev.i915.perf_stream_paranoid=0` for unprivileged OA/EU metrics)."
        )
    if perf_paranoid is not None and perf_paranoid >= 2:
        warnings.append(f"kernel.perf_event_paranoid={perf_paranoid} (>=2 blocks non-root perf PMU counters).")

    pmu_devs = [p.name for p in sorted(Path("/sys/bus/event_source/devices").glob("i915*"))]
    if not pmu_devs:
        pmu_devs = [p.name for p in sorted(Path("/sys/bus/event_source/devices").glob("xe*"))]

    xpu_smi = _find_intel_bin("xpu-smi")
    xpu_stats: dict[str, Any] | None = None
    if xpu_smi:
        r = run_cmd([xpu_smi, "stats", "-d", "0", "-j"], timeout=10)
        if r.returncode == 0:
            try:
                xpu_stats = json.loads(r.stdout)
            except json.JSONDecodeError:
                pass

    toolchain = {
        "vtune": _find_intel_bin("vtune"),
        "advisor": _find_intel_bin("advisor"),
        "unitrace": _find_intel_bin("unitrace"),
        "xpu_smi": xpu_smi,
        "intel_gpu_top": _find_intel_bin("intel_gpu_top"),
        "ocloc": _find_intel_bin("ocloc"),
        "iga64": _find_intel_bin("iga64"),
        "icpx": _find_intel_bin("icpx"),
        "sycl_ls": _find_intel_bin("sycl-ls"),
        "vulkaninfo": _find_intel_bin("vulkaninfo"),
        "perf": _find_intel_bin("perf"),
        "gdb_oneapi": _find_intel_bin("gdb-oneapi"),
    }

    pollers: list[str] = []
    if shutil.which("pgrep"):
        ps = run_cmd(["pgrep", "-a", "-f", r"(^|/)(intel_gpu_top|nvtop)(\s|$)"], timeout=5)
        pollers = [ln.strip() for ln in ps.stdout.splitlines() if ln.strip() and "pgrep" not in ln]
    if pollers:
        warnings.append(f"Active GPU poller detected: {pollers[0][:80]}")

    return {
        "kind": "xe_env_check",
        "backend": "intel_xe",
        "quiet_box_ok": bool(card is not None and not pollers),
        "gpu": gpu_info,
        "gpus": [gpu_info] if gpu_info else [],
        "pmu_devices": pmu_devs,
        "i915_perf_stream_paranoid": i915_paranoid,
        "xe_observation_paranoid": xe_obs_paranoid,
        "perf_event_paranoid": perf_paranoid,
        "xpu_stats": xpu_stats,
        "toolchain": toolchain,
        "driver_pollers": pollers,
        "warnings": warnings,
    }


def _parse_intel_gpu_top_stream(raw: str) -> list[dict[str, Any]]:
    objs: list[dict[str, Any]] = []
    dec = json.JSONDecoder()
    idx = 0
    n = len(raw)
    while idx < n:
        while idx < n and raw[idx] in " \t\r\n,[]":
            idx += 1
        if idx >= n:
            break
        try:
            obj, end = dec.raw_decode(raw, idx)
            if isinstance(obj, dict):
                objs.append(obj)
            idx = end
        except json.JSONDecodeError:
            idx += 1
    return objs


def _summarize_igt_samples(samples: list[dict[str, Any]]) -> dict[str, Any]:
    if not samples:
        return {"samples": 0}
    eng_busy: dict[str, list[float]] = defaultdict(list)
    freqs_act: list[float] = []
    freqs_req: list[float] = []
    rc6_vals: list[float] = []
    power_gpu: list[float] = []
    power_pkg: list[float] = []
    for s in samples:
        fr = s.get("frequency") or {}
        if isinstance(fr.get("actual"), (int, float)):
            freqs_act.append(float(fr["actual"]))
        if isinstance(fr.get("requested"), (int, float)):
            freqs_req.append(float(fr["requested"]))
        rc6 = s.get("rc6") or {}
        if isinstance(rc6.get("value"), (int, float)):
            rc6_vals.append(float(rc6["value"]))
        pw = s.get("power") or {}
        if isinstance(pw.get("GPU"), (int, float)):
            power_gpu.append(float(pw["GPU"]))
        if isinstance(pw.get("Package"), (int, float)):
            power_pkg.append(float(pw["Package"]))
        for ename, evals in (s.get("engines") or {}).items():
            if isinstance(evals, dict) and isinstance(evals.get("busy"), (int, float)):
                eng_busy[ename].append(float(evals["busy"]))

    def _agg(vals: list[float]) -> dict[str, float] | None:
        if not vals:
            return None
        sv = sorted(vals)
        p95_idx = min(len(sv) - 1, int(0.95 * len(sv)))
        return {
            "mean": round(statistics.mean(vals), 2),
            "p50": round(statistics.median(vals), 2),
            "p95": round(sv[p95_idx], 2),
            "max": round(max(vals), 2),
        }

    engines_out = {k: _agg(v) for k, v in sorted(eng_busy.items())}
    active_samples = [
        s for s in samples
        if any(
            isinstance(ev, dict) and float(ev.get("busy") or 0.0) >= 5.0
            for en, ev in (s.get("engines") or {}).items()
            if "Render" in en or "Compute" in en
        )
    ]
    active_rcs = [
        max(
            (float(ev.get("busy") or 0.0) for en, ev in (s.get("engines") or {}).items() if "Render" in en or "Compute" in en),
            default=0.0,
        )
        for s in active_samples
    ]
    active_bcs = [
        max(
            (float(ev.get("busy") or 0.0) for en, ev in (s.get("engines") or {}).items() if "Blitter" in en),
            default=0.0,
        )
        for s in active_samples
    ]
    active_freqs_act = [
        float((s.get("frequency") or {}).get("actual"))
        for s in active_samples
        if isinstance((s.get("frequency") or {}).get("actual"), (int, float))
        and float((s.get("frequency") or {}).get("actual")) > 0.0
    ]
    return {
        "samples": len(samples),
        "active_samples": len(active_samples),
        "active_window_pct": round(100.0 * len(active_samples) / max(1, len(samples)), 2),
        "engines": engines_out,
        "active_compute_busy_pct": _agg(active_rcs),
        "active_blitter_busy_pct": _agg(active_bcs),
        "active_freq_actual_mhz": _agg(active_freqs_act),
        "freq_actual_mhz": _agg(freqs_act),
        "freq_requested_mhz": _agg(freqs_req),
        "rc6_idle_pct": _agg(rc6_vals),
        "power_gpu_w": _agg(power_gpu),
        "power_pkg_w": _agg(power_pkg),
    }



def _sample_xpu_smi(xpu_bin: str | None, stop_ev: threading.Event, out: dict[str, Any]) -> None:
    if not xpu_bin:
        return
    vram_used: list[float] = []
    mem_rd_gbs: list[float] = []
    mem_wr_gbs: list[float] = []
    gpu_pct: list[float] = []
    copy_pct: list[float] = []
    pwr_w: list[float] = []
    while not stop_ev.is_set():
        r = run_cmd([xpu_bin, "stats", "-d", "0", "-j"], timeout=4)
        if r.returncode == 0:
            try:
                d = json.loads(r.stdout)
                mem = d.get("memory") or {}
                ut = d.get("utilization") or {}
                pw = d.get("power") or {}
                u = ((mem.get("used_mib") or {}).get("tile_0") or {}).get("current")
                rd = ((mem.get("read_kbps") or {}).get("tile_0") or {}).get("current")
                wr = ((mem.get("write_kbps") or {}).get("tile_0") or {}).get("current")
                gp = (ut.get("gpu_percent") or {}).get("tile_0")
                cp = (ut.get("copy_percent") or {}).get("tile_0")
                gw = ((pw.get("gpu_power_w") or {}).get("tile_0") or {}).get("current")
                if isinstance(u, (int, float)):
                    vram_used.append(float(u))
                if isinstance(rd, (int, float)):
                    mem_rd_gbs.append(float(rd) / 1e6)
                if isinstance(wr, (int, float)):
                    mem_wr_gbs.append(float(wr) / 1e6)
                if isinstance(gp, (int, float)):
                    gpu_pct.append(float(gp))
                if isinstance(cp, (int, float)):
                    copy_pct.append(float(cp))
                if isinstance(gw, (int, float)):
                    pwr_w.append(float(gw))
            except (json.JSONDecodeError, TypeError):
                pass
        stop_ev.wait(0.35)
    def _s(xs: list[float]) -> dict[str, float] | None:
        if not xs:
            return None
        return {"mean": round(statistics.mean(xs), 2), "max": round(max(xs), 2), "p50": round(statistics.median(xs), 2)}
    out["samples"] = len(vram_used)
    out["vram_used_mib"] = _s(vram_used)
    out["vram_read_gb_s"] = _s(mem_rd_gbs)
    out["vram_write_gb_s"] = _s(mem_wr_gbs)
    out["gpu_util_pct"] = _s(gpu_pct)
    out["copy_engine_pct"] = _s(copy_pct)
    out["gpu_power_w"] = _s(pwr_w)

def _sample_xe_throttle(card: Path | None, stop_ev: threading.Event, out: dict[str, Any]) -> None:
    if card is None:
        return
    act_freqs: list[int] = []
    hits: dict[str, int] = defaultdict(int)
    samples = 0
    while not stop_ev.is_set():
        clks = _get_card_clocks(card)
        if clks.get("act") is not None:
            act_freqs.append(int(clks["act"]))
        tr = _get_throttle_reasons(card)
        for k, v in tr.items():
            if v and v > 0:
                hits[k] += 1
        samples += 1
        stop_ev.wait(0.05)
    out["samples"] = samples
    out["throttle_hits"] = dict(hits)
    active_freqs = [f for f in act_freqs if f > 0]
    if active_freqs:
        out["sysfs_act_freq_mhz"] = {
            "min": min(active_freqs),
            "mean": round(statistics.mean(active_freqs), 1),
            "p50": round(statistics.median(active_freqs), 1),
            "max": max(active_freqs),
        }


def _sample_proc_and_mem(pid: int, stop_ev: threading.Event, out: dict[str, Any]) -> None:
    max_rss_kb = 0
    max_swap_kb = 0
    sys_swap_start = None
    sys_swap_max = 0
    while not stop_ev.is_set():
        st = Path(f"/proc/{pid}/status")
        if st.is_file():
            try:
                txt = st.read_text(errors="ignore")
            except OSError:
                txt = ""
            for ln in txt.splitlines():
                if ln.startswith("VmRSS:"):
                    try:
                        max_rss_kb = max(max_rss_kb, int(ln.split()[1]))
                    except ValueError:
                        pass
                elif ln.startswith("VmSwap:"):
                    try:
                        max_swap_kb = max(max_swap_kb, int(ln.split()[1]))
                    except ValueError:
                        pass
        mi = Path("/proc/meminfo")
        if mi.is_file():
            sw_tot = sw_free = 0
            for ln in mi.read_text(errors="ignore").splitlines():
                if ln.startswith("SwapTotal:"):
                    sw_tot = int(ln.split()[1])
                elif ln.startswith("SwapFree:"):
                    sw_free = int(ln.split()[1])
            sw_used = max(0, sw_tot - sw_free)
            if sys_swap_start is None:
                sys_swap_start = sw_used
            sys_swap_max = max(sys_swap_max, sw_used)
        stop_ev.wait(0.1)
    out["proc_max_rss_mib"] = round(max_rss_kb / 1024.0, 1)
    out["proc_max_swap_mib"] = round(max_swap_kb / 1024.0, 1)
    out["sys_swap_delta_mib"] = round(max(0, sys_swap_max - (sys_swap_start or 0)) / 1024.0, 1)


def _to_float(val: Any) -> float | None:
    if val is None:
        return None
    s = re.sub(r"[^0-9eE.+\-]", "", str(val))
    if not s:
        return None
    try:
        return float(s)
    except ValueError:
        return None


def _parse_vtune_csv(csv_text: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    reader = csv.DictReader(csv_text.splitlines(), delimiter="\t")
    if not reader.fieldnames or len(reader.fieldnames) <= 1:
        reader = csv.DictReader(csv_text.splitlines(), delimiter=",")
    for r in reader:
        clean = {str(k).strip(): str(v).strip() for k, v in r.items() if k is not None}
        if any(clean.values()):
            rows.append(clean)
    return rows


def _vtune_rows_to_kernels(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    tot_ms = 0.0
    for r in rows:
        name = r.get("Computing Task") or r.get("Computing Task (GPU)") or r.get("Function") or next(iter(r.values()), "")
        if not name or name.startswith("["):
            continue
        t_sec = None
        calls = 1
        for k, v in r.items():
            kl = k.lower()
            if "total time" in kl or "gpu time" in kl:
                fv = _to_float(v)
                if fv is not None:
                    t_sec = fv
            elif "instance count" in kl or "calls" in kl:
                fv = _to_float(v)
                if fv is not None and fv >= 1:
                    calls = int(fv)
        ms = (t_sec * 1000.0) if t_sec is not None else 0.0
        if ms <= 0.0:
            continue
        tot_ms += ms
        out.append({
            "name": name,
            "short_name": name[:90],
            "calls": calls,
            "total_ms": round(ms, 4),
            "avg_ms": round(ms / max(1, calls), 4),
            "avg_us": round((ms * 1000.0) / max(1, calls), 2),
            "min_ms": round(ms / max(1, calls), 4),
            "max_ms": round(ms / max(1, calls), 4),
            "grid_max": None,
            "block_threads": None,
            "regs": None,
            "pct_kernel_time": 0.0,
            "flags": [],
            "raw_vtune": r,
        })
    out.sort(key=lambda x: -x["total_ms"])
    for k in out:
        k["pct_kernel_time"] = round(100.0 * k["total_ms"] / tot_ms, 2) if tot_ms > 0 else 0.0
    return out


def _parse_unitrace_chrome_json(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8", errors="ignore"))
    events = data.get("traceEvents") if isinstance(data, dict) else (data if isinstance(data, list) else [])
    k_durs: dict[str, list[float]] = defaultdict(list)
    m_durs: dict[str, list[float]] = defaultdict(list)
    k_intervals: list[tuple[int, int]] = []
    m_intervals: list[tuple[int, int]] = []
    event_reset_calls = 0
    event_reset_ms = 0.0
    event_pool_create_calls = 0
    event_pool_create_ms = 0.0
    hot_alloc_calls = 0
    hot_alloc_ms = 0.0
    host_sync_calls = 0
    host_sync_ms = 0.0
    for ev in events:
        if not isinstance(ev, dict) or ev.get("ph") != "X":
            continue
        dur_us = float(ev.get("dur") or 0.0)
        ts_us = float(ev.get("ts") or 0.0)
        cat = str(ev.get("cat") or "").lower()
        name = str(ev.get("name") or "")
        nl = name.lower()
        if "eventreset" in nl:
            event_reset_calls += 1
            event_reset_ms += dur_us / 1000.0
        elif "eventpoolcreate" in nl:
            event_pool_create_calls += 1
            event_pool_create_ms += dur_us / 1000.0
        elif any(tok in nl for tok in ("zememallocdevice", "zememallochost", "zememallocshared", "clcreatebuffer")):
            hot_alloc_calls += 1
            hot_alloc_ms += dur_us / 1000.0
        elif any(tok in nl for tok in ("hostsynchronize", "queuesynchronize", "clfinish", "clwaitforevents")):
            host_sync_calls += 1
            host_sync_ms += dur_us / 1000.0
        if "gpu" in cat or "kernel" in cat or "zecommandlistappendlaunchkernel" in nl:
            if any(tok in nl for tok in ("memcpy", "memorycopy", "readbuffer", "writebuffer", "copybuffer")):
                mkind = name
                if "readbuffer" in nl or "d2h" in nl or "m2h" in nl:
                    mkind = f"D2H:{name}" if not name.startswith("D2H:") else name
                elif "writebuffer" in nl or "h2d" in nl or "h2m" in nl:
                    mkind = f"H2D:{name}" if not name.startswith("H2D:") else name
                elif "copybuffer" in nl or "d2d" in nl:
                    mkind = f"D2D:{name}" if not name.startswith("D2D:") else name
                m_durs[mkind].append(dur_us / 1000.0)
                if dur_us > 0.0:
                    m_intervals.append((int(ts_us * 1000), int((ts_us + dur_us) * 1000)))
            else:
                k_durs[name].append(dur_us / 1000.0)
                if dur_us > 0.0:
                    k_intervals.append((int(ts_us * 1000), int((ts_us + dur_us) * 1000)))
    kernels = []
    total_k_ms = 0.0
    for name, durs in sorted(k_durs.items(), key=lambda kv: -sum(kv[1])):
        tot = sum(durs)
        total_k_ms += tot
        avg_ms = tot / len(durs)
        grid_max = None
        block_threads = None
        simd_v = None
        m_geo = re.search(r"\[SIMD(\d+)\s*\{(\d+);\s*(\d+);\s*(\d+)\}\s*\{(\d+);\s*(\d+);\s*(\d+)\}\]", name)
        if m_geo:
            simd_v = int(m_geo.group(1))
            grid_max = int(m_geo.group(2)) * int(m_geo.group(3)) * int(m_geo.group(4))
            block_threads = int(m_geo.group(5)) * int(m_geo.group(6)) * int(m_geo.group(7))
        kernels.append({
            "name": name,
            "short_name": name[:90],
            "calls": len(durs),
            "total_ms": round(tot, 4),
            "avg_ms": round(avg_ms, 4),
            "avg_us": round(avg_ms * 1000.0, 2),
            "min_ms": round(min(durs), 4),
            "min_us": round(min(durs) * 1000.0, 2),
            "max_ms": round(max(durs), 4),
            "max_us": round(max(durs) * 1000.0, 2),
            "grid_max": grid_max,
            "block_threads": block_threads,
            "regs": None,
            "simd": simd_v,
            "flags": [],
        })
    for k in kernels:
        k["pct_kernel_time"] = round(100.0 * k["total_ms"] / total_k_ms, 2) if total_k_ms > 0 else 0.0
    def _merge_ivs(ivs: list[tuple[int, int]]) -> list[tuple[int, int]]:
        if not ivs:
            return []
        ivs.sort()
        out = [ivs[0]]
        for s, e in ivs[1:]:
            if s <= out[-1][1]:
                out[-1] = (out[-1][0], max(out[-1][1], e))
            else:
                out.append((s, e))
        return out

    k_merged = _merge_ivs(k_intervals)
    m_merged = _merge_ivs(m_intervals)
    span_ms = busy_ms = 0.0
    if k_merged:
        span_ms = (k_merged[-1][1] - k_merged[0][0]) / 1e6
        busy_ms = sum(e - s for s, e in k_merged) / 1e6
    dma_union_ns = sum(e - s for s, e in m_merged)
    overlap_ns = 0
    ki = 0
    for ms_s, ms_e in m_merged:
        while ki < len(k_merged) and k_merged[ki][1] <= ms_s:
            ki += 1
        kj = ki
        while kj < len(k_merged) and k_merged[kj][0] < ms_e:
            ov_s = max(ms_s, k_merged[kj][0])
            ov_e = min(ms_e, k_merged[kj][1])
            if ov_e > ov_s:
                overlap_ns += ov_e - ov_s
            kj += 1
    dma_union_ms = dma_union_ns / 1e6
    dma_overlap_ms = overlap_ns / 1e6
    exposed_dma_ms = max(0.0, (dma_union_ns - overlap_ns) / 1e6)
    dma_overlap_pct = round(100.0 * overlap_ns / dma_union_ns, 2) if dma_union_ns > 0 else 0.0
    return {
        "kernels": kernels,
        "total_kernel_ms": round(total_k_ms, 3),
        "gpu_span_ms": round(span_ms, 3),
        "gpu_busy_ms": round(busy_ms, 3),
        "gpu_idle_ms": round(max(0.0, span_ms - busy_ms), 3),
        "gpu_idle_pct": round(100.0 * (1.0 - busy_ms / span_ms), 2) if span_ms > 0 else 100.0,
        "dma_union_ms": round(dma_union_ms, 3),
        "dma_overlap_ms": round(dma_overlap_ms, 3),
        "exposed_dma_ms": round(exposed_dma_ms, 3),
        "dma_overlap_pct": dma_overlap_pct,
        "event_reset_calls": event_reset_calls,
        "event_reset_ms": round(event_reset_ms, 3),
        "event_pool_create_calls": event_pool_create_calls,
        "event_pool_create_ms": round(event_pool_create_ms, 3),
        "hot_alloc_calls": hot_alloc_calls,
        "hot_alloc_ms": round(hot_alloc_ms, 3),
        "host_sync_calls": host_sync_calls,
        "host_sync_ms": round(host_sync_ms, 3),
        "memcpy_summary": [{"kind": k, "calls": len(v), "total_ms": round(sum(v), 3)} for k, v in m_durs.items()],
    }



def _parse_unitrace_kernel_props(stdout_txt: str) -> dict[str, dict[str, Any]]:
    props: dict[str, dict[str, Any]] = {}
    in_props = False
    for ln in (stdout_txt or "").splitlines():
        if "=== Kernel Properties ===" in ln:
            in_props = True
            continue
        if in_props:
            if not ln.strip():
                if props:
                    break
                continue
            if ln.startswith(("[INFO]", "===")):
                if props:
                    break
                continue
            if "SIMD" in ln and "Spill Memory" in ln:
                continue
            # Quoted kernel name followed by CSV ints
            m = re.match(r'^\s*"([^"]+)"\s*,\s*(.+)$', ln)
            if not m:
                continue
            kname = m.group(1).strip()
            parts = [x.strip() for x in m.group(2).split(",")]
            if len(parts) >= 7 and parts[0].upper() in ("AOT", "JIT"):
                props[kname] = {
                    "compiled": parts[0],
                    "simd": _to_float(parts[1]),
                    "num_args": _to_float(parts[2]),
                    "slm_bytes": _to_float(parts[3]),
                    "private_mem_bytes": _to_float(parts[4]),
                    "spill_mem_bytes": _to_float(parts[5]),
                    "grf": _to_float(parts[6]),
                }
    return props


def _parse_unitrace_metric_query(out_root: Path, stdout_txt: str) -> list[dict[str, Any]]:
    """Parse unitrace --metric-query -g ComputeBasic output files or stdout into canonical xe_hotspots kernel dicts."""
    props = _parse_unitrace_kernel_props(stdout_txt)
    meta = _intel_gpu_meta()
    # unitrace writes metric query CSV/txt to stdout or files in out_root
    agg: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    texts = [stdout_txt or ""]
    for fp in sorted(out_root.glob("*")):
        if fp.is_file() and fp.suffix.lower() in (".csv", ".txt", ".log") and fp.name != "stdout.log":
            texts.append(fp.read_text(encoding="utf-8", errors="ignore"))

    for txt in texts:
        lines = txt.splitlines()
        hdr: list[str] | None = None
        for ln in lines:
            if "XveActive" in ln or ("GpuTime" in ln and "," in ln):
                hdr = [h.strip() for h in ln.split(",")]
                continue
            if hdr is not None:
                if not ln.strip() or ln.startswith(("===", "[INFO]")):
                    hdr = None
                    continue
                # Parse CSV line respecting quoted kernel name
                try:
                    row_vals = next(csv.reader([ln]))
                except Exception:
                    continue
                if len(row_vals) < 3:
                    continue
                row = {hdr[i]: row_vals[i].strip() for i in range(min(len(hdr), len(row_vals)))}
                kname = (row.get("Kernel") or row.get("KernelName") or row_vals[0]).strip().strip('"')
                if not kname:
                    continue
                for col, val in row.items():
                    fv = _to_float(val)
                    if fv is not None:
                        agg[kname][col].append(fv)

    # Also build from Device Timing if metric-query rows had no kernel breakdown
    kernels: list[dict[str, Any]] = []
    for kname, cols in agg.items():
        def _mean_col(*substrs: str, _cols: dict[str, list[float]] = cols) -> float | None:
            for c, vals in _cols.items():
                cl = c.lower()
                if any(s in cl for s in substrs) and vals:
                    return round(statistics.mean(vals), 2)
            return None
        def _sum_col(*substrs: str, _cols: dict[str, list[float]] = cols) -> float | None:
            for c, vals in _cols.items():
                cl = c.lower()
                if any(s in cl for s in substrs) and vals:
                    return round(sum(vals), 2)
            return None

        dur_ns = _sum_col("gputime")
        calls = max((len(v) for v in cols.values()), default=1)
        dur_us = round((dur_ns / 1000.0) / max(1, calls), 2) if dur_ns else 0.0
        eu_act = _mean_col("xveactive", "euactive")
        eu_stall = _mean_col("xvestall", "eustall")
        xmx = _mean_col("xmxactive")
        send = _mean_col("sendactive")
        occ = _mean_col("xvethreadoccupancy", "occupancy")
        gpu_busy = _mean_col("gpubusy")
        eu_idle = round(max(0.0, 100.0 - (eu_act or 0.0) - (eu_stall or 0.0)), 2) if (eu_act is not None and eu_stall is not None) else None
        kp = props.get(kname) or {}
        spill_b = int(kp.get("spill_mem_bytes") or 0)
        priv_b = int(kp.get("private_mem_bytes") or 0)
        diags: list[dict[str, Any]] = []
        if spill_b > 0:
            diags.append({"pattern": "LOCAL_MEM_SPILL", "severity": "HIGH", "evidence": f"Spill Memory Per Thread={spill_b} B (GRF={kp.get('grf')}, SIMD={kp.get('simd')})", "fix": "Reduce register pressure or switch GRF mode / tile size to achieve 0 B spill."})
        if priv_b > 0:
            diags.append({"pattern": "XE_PRIVATE_MEM_HOTSPOT", "severity": "HIGH", "evidence": f"Private Memory Per Thread={priv_b} B (GRF={kp.get('grf')}, SIMD={kp.get('simd')})", "fix": "Eliminate indexed per-thread private arrays; move to SLM or subgroup registers."})
        if xmx is not None and xmx == 0.0 and re.search(r"gemm|matmul|mmq|proj|linear|dp4a|moe_gate|moe_up|moe_down", kname, re.IGNORECASE):
            diags.append({"pattern": "XE_XMX_ZERO_IN_GEMM", "severity": "HIGH", "evidence": f"XmxActive=0.0% in GEMM/projection kernel (XveActive={eu_act}%, SIMD={kp.get('simd')})", "fix": "Route M>=24 GEMMs from XVE dp4a/FMA to XMX dpas/dpasw (OpenCL intel_sub_group_*_split_matrix_mad_k32 or ESIMD dpasw; verify dpas>0 in ocloc disasm)."})
        elif xmx is not None and 0.0 < xmx < 35.0:
            diags.append({"pattern": "XE_XMX_UNDERUTILIZED", "severity": "HIGH", "evidence": f"XmxActive={xmx}% (<35%; XveStall={eu_stall}%, SendActive={send}%, Occ={occ}%)", "fix": "Use dpasw.8x8 + double-buffered SLM (1 barrier/step) + intel_sub_group_block_read4/8 + uint4 global loads to keep XMX fed."})
        if xmx is not None and xmx > 0.0 and kp.get("grf") == 256:
            diags.append({"pattern": "XE_XMX_GRF256_OCC_DROP", "severity": "MEDIUM", "evidence": f"XMX kernel uses 256-GRF mode (halving thread slots 8->4/XVE; XmxActive={xmx}%, Occ={occ}%)", "fix": "Use split_matrix_mad (dpasw) to halve A-matrix GRFs and recover 128-GRF occupancy with 0 B spill."})
        if send is not None and send >= 50.0 and (xmx is None or xmx < 40.0):
            diags.append({"pattern": "XE_SEND_BOUND", "severity": "HIGH", "evidence": f"SendActive={send}% (XmxActive={xmx}%, XveStall={eu_stall}%)", "fix": "Coalesce global loads to uint4/vload4 and replace scalar SLM reads with intel_sub_group_block_read4/8 (load.slm.d32x32t)."})
        if eu_stall is not None and eu_stall >= 45.0:
            diags.append({"pattern": "XE_EU_STALLED_BOUND", "severity": "HIGH", "evidence": f"XveStall={eu_stall}% (XveActive={eu_act}%, SendActive={send}%, Occ={occ}%)", "fix": "Hide memory/SLM latency: prefetch, coalesce global loads, or widen SIMD/wavefronts."})
        if eu_idle is not None and eu_idle >= 35.0:
            diags.append({"pattern": "SM_STARVED", "severity": "HIGH", "evidence": f"EU Idle={eu_idle}% (XveActive={eu_act}%, Occ={occ}%)", "fix": "Increase work-group grid parallelism across all 28 Xe-cores."})
        kernels.append({
            "launch_id": len(kernels),
            "demangled_name": kname,
            "short_name": kname[:90],
            "calls": calls,
            "duration_us": dur_us,
            "total_ms": round((dur_ns or 0.0) / 1e6, 3),
            "headline": {
                "duration_us": dur_us,
                "sm_pct": eu_act,
                "dram_pct": gpu_busy,
                "tensor_pct": xmx,
                "achieved_occ_pct": occ,
                "eu_stalled_pct": eu_stall,
                "eu_idle_pct": eu_idle,
                "send_active_pct": send,
                "simd": kp.get("simd"),
                "grf": kp.get("grf"),
                "static_smem_bytes": int(kp.get("slm_bytes") or 0),
                "local_spill_insts": spill_b,
                "sm_count": meta.get("xe_cores") or meta.get("sm_count") or 28,
            },
            "diagnoses": diags,
            "ncu_rules": [],
        })
    # Fallback when OA metric rows are empty (e.g. xe KMD 7.0 metric query 0x78000004): build kernel entries from Device Timing Summary + Kernel Properties
    if not kernels:
        in_dev_tbl = False
        for ln in (stdout_txt or "").splitlines():
            if "Device Timing Summary" in ln or ("Kernel," in ln and "Calls," in ln and "Time (ns)" in ln):
                in_dev_tbl = True
                continue
            if in_dev_tbl:
                s = ln.strip()
                if s.startswith("===") and "Device Timing" not in s:
                    in_dev_tbl = False
                    continue
                if not s or s.startswith("==") or ("Kernel," in s and "Calls," in s):
                    continue
                m_row = re.match(r'^"([^"]+)"\s*,\s*(.+)$', s)
                if not m_row:
                    continue
                kname = m_row.group(1).strip()
                if any(tok in kname.lower() for tok in ("memorycopy", "memcpy", "readbuffer", "writebuffer")):
                    continue
                parts = [p.strip() for p in m_row.group(2).split(",")]
                if len(parts) < 4:
                    continue
                calls_f = _to_float(parts[0])
                time_ns_f = _to_float(parts[1])
                avg_ns_f = _to_float(parts[3])
                if not calls_f or not time_ns_f:
                    continue
                dur_us = round((avg_ns_f / 1000.0) if avg_ns_f else ((time_ns_f / 1000.0) / max(1.0, calls_f)), 2)
                kp = props.get(kname) or {}
                spill_b = int(kp.get("spill_mem_bytes") or 0)
                priv_b = int(kp.get("private_mem_bytes") or 0)
                diags_fb: list[dict[str, Any]] = []
                if spill_b > 0:
                    diags_fb.append({"pattern": "LOCAL_MEM_SPILL", "severity": "HIGH", "evidence": f"Spill Memory Per Thread={spill_b} B (GRF={kp.get('grf')}, SIMD={kp.get('simd')})", "fix": "Reduce register pressure or switch GRF mode / tile size to achieve 0 B spill."})
                if priv_b > 0:
                    diags_fb.append({"pattern": "XE_PRIVATE_MEM_HOTSPOT", "severity": "HIGH", "evidence": f"Private Memory Per Thread={priv_b} B (GRF={kp.get('grf')}, SIMD={kp.get('simd')})", "fix": "Eliminate indexed per-thread private arrays; move to SLM or subgroup registers."})
                kernels.append({
                    "launch_id": len(kernels),
                    "demangled_name": kname,
                    "short_name": kname[:90],
                    "calls": int(calls_f),
                    "duration_us": dur_us,
                    "total_ms": round(time_ns_f / 1e6, 3),
                    "headline": {
                        "duration_us": dur_us,
                        "sm_pct": None,
                        "dram_pct": None,
                        "tensor_pct": None,
                        "achieved_occ_pct": None,
                        "eu_stalled_pct": None,
                        "eu_idle_pct": None,
                        "send_active_pct": None,
                        "simd": kp.get("simd"),
                        "grf": kp.get("grf"),
                        "static_smem_bytes": int(kp.get("slm_bytes") or 0),
                        "local_spill_insts": spill_b,
                        "sm_count": meta.get("xe_cores") or meta.get("sm_count") or 28,
                    },
                    "diagnoses": diags_fb,
                    "ncu_rules": [],
                })
    kernels.sort(key=lambda x: -(x.get("total_ms") or x.get("duration_us") or 0.0))
    return kernels

def _single_xe_trace_run(
    cmd_argv: list[str],
    out_root: Path,
    *,
    chosen: str,
    interval_ms: int,
    timeout_secs: int,
    rounds: int | None,
    clocks_mhz: int | None,
    vtune_bin: str | None,
    unitrace_bin: str | None,
    igt_bin: str | None,
) -> dict[str, Any]:
    out_root.mkdir(parents=True, exist_ok=True)
    card = _detect_intel_card()
    drv_name = (card / "device/driver").resolve().name if (card is not None and (card / "device/driver").exists()) else None
    igt_proc: subprocess.Popen[str] | None = None
    igt_log = out_root / "intel_gpu_top.json"
    if igt_bin and drv_name != "xe":
        igt_f = igt_log.open("w", encoding="utf-8")
        igt_proc = subprocess.Popen(
            ["sudo", "-n", igt_bin, "-J", "-s", str(max(20, int(interval_ms)))],
            stdout=igt_f,
            stderr=subprocess.DEVNULL,
            text=True,
        )

    run_argv = list(cmd_argv)
    ut_json: Path | None = None
    vt_dir: Path | None = None
    if chosen == "unitrace" and unitrace_bin:
        ut_json = out_root / "unitrace.json"
        run_argv = [
            unitrace_bin,
            "--opencl",
            "--chrome-device-logging",
            "--chrome-call-logging",
            "--device-timing",
            "--host-timing",
            "--output-format", "json",
            "--output-dir-path", str(out_root),
            *cmd_argv,
        ]
    elif chosen == "vtune" and vtune_bin:
        vt_dir = out_root / "vtune_offload"
        if vt_dir.exists():
            shutil.rmtree(vt_dir, ignore_errors=True)
        run_argv = [vtune_bin, "-collect", "gpu-offload", "-result-dir", str(vt_dir), "--", *cmd_argv]

    mem_stats: dict[str, Any] = {}
    xpu_live: dict[str, Any] = {}
    xe_throttle: dict[str, Any] = {}
    run_env = os.environ.copy()
    # Ensure Intel oneAPI runtime libraries (e.g. libsvml.so) resolve under non-interactive ssh + unitrace/vtune.
    oneapi_lib = Path("/opt/intel/oneapi/compiler/latest/lib")
    if oneapi_lib.is_dir():
        cur_ld = run_env.get("LD_LIBRARY_PATH") or ""
        if str(oneapi_lib) not in cur_ld.split(":"):
            run_env["LD_LIBRARY_PATH"] = f"{cur_ld}:{oneapi_lib}" if cur_ld else str(oneapi_lib)
    t0 = time.monotonic()
    proc = subprocess.Popen(run_argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=run_env)
    stop_ev = threading.Event()
    mon = threading.Thread(target=_sample_proc_and_mem, args=(proc.pid, stop_ev, mem_stats), daemon=True)
    mon.start()
    xmon = threading.Thread(target=_sample_xpu_smi, args=(_find_intel_bin('xpu-smi'), stop_ev, xpu_live), daemon=True)
    xmon.start()
    tmon = threading.Thread(target=_sample_xe_throttle, args=(card, stop_ev, xe_throttle), daemon=True)
    tmon.start()
    timed_out = False
    try:
        stdout_txt, _ = proc.communicate(timeout=timeout_secs)
        rc = proc.returncode
    except subprocess.TimeoutExpired:
        proc.kill()
        stdout_txt, _ = proc.communicate()
        rc = 124
        timed_out = True
    finally:
        wall_ms = (time.monotonic() - t0) * 1000.0
        stop_ev.set()
        mon.join(timeout=2.0)
        tmon.join(timeout=2.0)
        xmon.join(timeout=2.0)
        if igt_proc is not None:
            run_cmd(["sudo", "-n", "kill", "-INT", str(igt_proc.pid)], timeout=5)
            try:
                igt_proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                igt_proc.kill()

    (out_root / "stdout.log").write_text(stdout_txt or "", encoding="utf-8")
    igt_summary: dict[str, Any] = {}
    if igt_log.is_file():
        samples = _parse_intel_gpu_top_stream(igt_log.read_text(encoding="utf-8", errors="ignore"))
        igt_summary = _summarize_igt_samples(samples)
    # On xe KMD, intel_gpu_top does not support xe devices; populate telemetry fallback from live xpu-smi + sysfs.
    if not igt_summary.get("samples") and (xpu_live.get("samples") or xe_throttle.get("samples")):
        igt_summary = {
            "samples": int(xpu_live.get("samples") or xe_throttle.get("samples") or 0),
            "source": "xpu_smi+sysfs" if xpu_live.get("samples") else "sysfs",
            "active_window_pct": 100.0 if ((xpu_live.get("gpu_util_pct") or {}).get("max") or 0.0) > 0.0 else 0.0,
            "active_compute_busy_pct": xpu_live.get("gpu_util_pct"),
            "active_blitter_busy_pct": xpu_live.get("copy_engine_pct"),
            "freq_actual_mhz": xe_throttle.get("sysfs_act_freq_mhz"),
            "active_freq_actual_mhz": xe_throttle.get("sysfs_act_freq_mhz"),
            "power_gpu_w": xpu_live.get("gpu_power_w"),
        }

    kernels: list[dict[str, Any]] = []
    memcpy_rows: list[dict[str, Any]] = []
    vtune_summary_text = ""
    gpu_busy_ms = 0.0
    gpu_idle_ms = 0.0
    gpu_idle_pct = 100.0
    exposed_dma_ms = 0.0
    dma_overlap_ms = 0.0
    dma_overlap_pct = 0.0
    event_reset_calls = 0
    event_reset_ms = 0.0
    event_pool_create_calls = 0
    event_pool_create_ms = 0.0
    hot_alloc_calls = 0
    hot_alloc_ms = 0.0
    host_sync_calls = 0
    host_sync_ms = 0.0
    window_ms = wall_ms

    if chosen == "unitrace" and ut_json:
        cands = [f for f in sorted(out_root.glob("*.json")) if f.name != "intel_gpu_top.json"]
        if cands:
            ut = _parse_unitrace_chrome_json(cands[0])
            kernels = ut["kernels"]
            memcpy_rows = ut["memcpy_summary"]
            exposed_dma_ms = float(ut.get("exposed_dma_ms") or 0.0)
            dma_overlap_ms = float(ut.get("dma_overlap_ms") or 0.0)
            dma_overlap_pct = float(ut.get("dma_overlap_pct") or 0.0)
            event_reset_calls = int(ut.get("event_reset_calls") or 0)
            event_reset_ms = float(ut.get("event_reset_ms") or 0.0)
            event_pool_create_calls = int(ut.get("event_pool_create_calls") or 0)
            event_pool_create_ms = float(ut.get("event_pool_create_ms") or 0.0)
            hot_alloc_calls = int(ut.get("hot_alloc_calls") or 0)
            hot_alloc_ms = float(ut.get("hot_alloc_ms") or 0.0)
            host_sync_calls = int(ut.get("host_sync_calls") or 0)
            host_sync_ms = float(ut.get("host_sync_ms") or 0.0)
            if ut["gpu_span_ms"] > 0:
                window_ms = ut["gpu_span_ms"]
                gpu_busy_ms = ut["gpu_busy_ms"]
                gpu_idle_ms = ut["gpu_idle_ms"]
                gpu_idle_pct = ut["gpu_idle_pct"]
        if not kernels:
            # Parse unitrace --device-timing table from stdout/stderr
            in_dev_tbl = False
            for ln in (stdout_txt or "").splitlines():
                if "Device Timing Results" in ln or ("Kernel," in ln and "Calls," in ln):
                    in_dev_tbl = True
                    continue
                if in_dev_tbl and "," in ln:
                    parts = [x.strip() for x in ln.split(",")]
                    if len(parts) >= 4:
                        calls_f = _to_float(parts[1])
                        time_ns_f = _to_float(parts[2])
                        if calls_f and time_ns_f and calls_f >= 1:
                            ms = time_ns_f / 1e6
                            kernels.append({
                                "name": parts[0],
                                "short_name": parts[0][:90],
                                "calls": int(calls_f),
                                "total_ms": round(ms, 4),
                                "avg_ms": round(ms / int(calls_f), 4),
                                "avg_us": round((ms * 1000.0) / int(calls_f), 2),
                                "min_ms": 0.0,
                                "max_ms": 0.0,
                                "grid_max": None,
                                "block_threads": None,
                                "regs": None,
                                "pct_kernel_time": 0.0,
                                "flags": [],
                            })
            if kernels:
                tot_k = sum(k["total_ms"] for k in kernels)
                for k in kernels:
                    k["pct_kernel_time"] = round(100.0 * k["total_ms"] / tot_k, 2) if tot_k > 0 else 0.0
                kernels.sort(key=lambda x: -x["total_ms"])
                gpu_busy_ms = round(tot_k, 3)
                gpu_idle_ms = round(max(0.0, wall_ms - gpu_busy_ms), 3)
                gpu_idle_pct = round(100.0 * gpu_idle_ms / max(1e-6, wall_ms), 2)
    elif chosen == "vtune" and vt_dir and vt_dir.is_dir() and vtune_bin:
        r_sum = run_cmd([vtune_bin, "-report", "summary", "-r", str(vt_dir)], timeout=60)
        r_hot = run_cmd([vtune_bin, "-report", "hotspots", "-r", str(vt_dir), "-group-by=computing-task", "-format=csv"], timeout=60)
        vtune_summary_text = (r_sum.stdout or "")[:8000]
        if r_hot.returncode == 0:
            kernels = _vtune_rows_to_kernels(_parse_vtune_csv(r_hot.stdout or ""))
            gpu_busy_ms = sum(k["total_ms"] for k in kernels)
            gpu_idle_ms = max(0.0, wall_ms - gpu_busy_ms)
            gpu_idle_pct = round(100.0 * gpu_idle_ms / max(1e-6, wall_ms), 2)

    # Fallback busy/idle from intel_gpu_top PMU when no kernel trace events were captured (e.g. Vulkan PMU mode)
    act_rcs = (igt_summary.get("active_compute_busy_pct") or {}).get("mean")
    act_bcs = (igt_summary.get("active_blitter_busy_pct") or {}).get("mean")
    act_win_pct = float(igt_summary.get("active_window_pct") or 0.0)
    if not kernels and act_rcs is not None:
        eff_busy_frac = (act_win_pct / 100.0) * (act_rcs / 100.0)
        gpu_busy_ms = round(wall_ms * eff_busy_frac, 3)
        gpu_idle_ms = round(max(0.0, wall_ms - gpu_busy_ms), 3)
        gpu_idle_pct = round(100.0 - act_rcs, 2)
        kernels = [{
            "name": f"xe_gpu_active_compute ({chosen})",
            "short_name": f"xe_gpu_active_compute ({chosen})",
            "calls": int(igt_summary.get("active_samples") or 1),
            "total_ms": gpu_busy_ms,
            "avg_ms": round(gpu_busy_ms / max(1, int(igt_summary.get("active_samples") or 1)), 4),
            "avg_us": round((gpu_busy_ms * 1000.0) / max(1, int(igt_summary.get("active_samples") or 1)), 2),
            "min_ms": 0.0,
            "max_ms": 0.0,
            "grid_max": None,
            "block_threads": None,
            "regs": None,
            "pct_kernel_time": 100.0,
            "flags": [],
        }]

    warnings: list[str] = []
    autonomy_violations: list[str] = []
    if timed_out:
        warnings.append(f"XE_TIMEOUT: command timed out after {timeout_secs}s")
    # Do not raise false XE_GPU_STARVED from coarse 350 ms xpu-smi polling when unitrace/vtune measured >=50% active GPU busy.
    trace_busy_pct = (100.0 - gpu_idle_pct) if (kernels and gpu_busy_ms > 0.0) else None
    coarse_xpu_only = (igt_summary.get("source") in ("xpu_smi+sysfs", "sysfs")) and int(igt_summary.get("samples") or 0) <= 3
    if act_rcs is not None and act_rcs < 50.0 and not (coarse_xpu_only and trace_busy_pct is not None and trace_busy_pct >= 50.0):
        warnings.append(f"XE_GPU_STARVED: active GPU Render/Compute busy={act_rcs:.1f}% (<50%; host CPU/offload/sync bound)")
        autonomy_violations.append(f"XE_GPU_STARVED({act_rcs:.1f}%)")
    if gpu_idle_pct > 2.0:
        autonomy_violations.append(f"GPU_IDLE_GT_2PCT({gpu_idle_pct:.2f}%)")
    if act_bcs is not None and act_bcs >= 25.0:
        warnings.append(
            f"XE_SINGLE_BCS0_CONTENTION: Blitter/BCS0 DMA busy={act_bcs:.1f}% during compute (DG2 has only 1x BCS0; on xe KMD 26.44 BCS0 H2D/D2H chokes active CCS0 compute 2.05-7.03x — prefer by_cpu<=48KiB or intra-kernel fused_eu_h2d/d2h)"
        )
    if dma_overlap_ms >= 2.0:
        warnings.append(
            f"XE_BCS0_CCS0_OVERLAP_CHOKE: {dma_overlap_ms:.2f} ms of DMA overlaps active CCS0 compute ({dma_overlap_pct:.1f}% overlap; on xe KMD 7.0 + L0 26.44 BCS0 H2D/D2H chokes compute 2.05-7.03x — use 2-3T x 32-48KiB by_cpu=1 H2D and/or intra-kernel fused_eu_h2d/d2h)"
        )
    if event_reset_calls >= 1000:
        warnings.append(
            f"XE_EVENT_RESET_STORM: {event_reset_calls} zeCommandListAppendEventReset calls ({event_reset_ms:.2f} ms; inflates regular CL 3.36x — keep UR_L0_USE_IMMEDIATE_COMMANDLISTS=1 or sparse batch events / ZEX_counter_based_event)"
        )
    if event_pool_create_calls >= 10:
        warnings.append(
            f"XE_EVENT_POOL_CHURN: {event_pool_create_calls} zeEventPoolCreate calls ({event_pool_create_ms:.2f} ms; ~228 us/launch vs 2.12 us counter-based / 2.07 us nullptr — pre-allocate pools or use zeEventCounterBasedCreate)"
        )
    if hot_alloc_calls >= 10:
        warnings.append(
            f"XE_HOT_ALLOC_CHURN: {hot_alloc_calls} hot-window device/host alloc calls ({hot_alloc_ms:.2f} ms; >2 MiB hits 10.9-13.1x xe KMD GEM_CREATE cliff ~330 us/call — pre-allocate reusable arenas)"
        )
    igt_act_freq = (igt_summary.get("active_freq_actual_mhz") or {}).get("mean")
    sys_act_freq = (xe_throttle.get("sysfs_act_freq_mhz") or {}).get("mean")
    act_freq = igt_act_freq if (igt_act_freq is not None and igt_act_freq > 0.0) else sys_act_freq
    th_hits = xe_throttle.get("throttle_hits") or {}
    gpu_was_active = (act_rcs is not None and act_rcs >= 15.0) or (gpu_busy_ms > 1.0)
    if gpu_was_active and act_freq is not None and act_freq <= 650.0:
        warnings.append(
            f"XE_SLPC_600MHZ_STUCK: mean active clock {act_freq:.0f} MHz (GuC SLPC RP1 trap; enable slpc_ignore_eff_freq=1 via --clocks 2400)"
        )
    elif (th_hits.get("pl1") or th_hits.get("pl2") or th_hits.get("pl4")) or (
        gpu_was_active and clocks_mhz and act_freq is not None and act_freq < clocks_mhz * 0.90
    ):
        reasons = ",".join(f"{k}={v}" for k, v in sorted(th_hits.items()) if k != "status" and v > 0) or "freq_drop"
        clk_txt = f"{act_freq:.0f}" if act_freq is not None else "N/A"
        warnings.append(
            f"XE_PL1_XMX_THROTTLE: active clock={clk_txt} MHz (requested={clocks_mhz or 'auto'} MHz, throttle_hits={reasons}); compute roofline must scale to actual PL1 frequency (e.g. 2000 MHz XMX vs 2400 MHz RP0)"
        )
    if (mem_stats.get("proc_max_swap_mib") or 0.0) > 64.0 or (mem_stats.get("sys_swap_delta_mib") or 0.0) > 128.0:
        warnings.append(f"XE_HOST_SWAP_THRASH: proc_swap={mem_stats.get('proc_max_swap_mib')} MiB, sys_delta={mem_stats.get('sys_swap_delta_mib')} MiB")

    sum_k_ms = round(sum(k["total_ms"] for k in kernels), 3)
    summary_obj: dict[str, Any] = {
        "window_ms": round(window_ms, 3),
        "window_wall_ms": round(wall_ms, 3),
        "gpu_busy_ms": round(gpu_busy_ms, 3),
        "gpu_idle_ms": round(gpu_idle_ms, 3),
        "gpu_idle_pct": round(gpu_idle_pct, 2),
        "effective_gpu_idle_ms": round(gpu_idle_ms, 3),
        "effective_gpu_idle_pct": round(gpu_idle_pct, 2),
        "steady_state_idle_pct": round(gpu_idle_pct, 2),
        "sum_kernel_ms": sum_k_ms,
        "kernel_concurrency_ratio": round(sum_k_ms / max(1e-6, gpu_busy_ms), 2) if gpu_busy_ms > 0 else 0.0,
        "pcie_dma_ms": round(sum(m.get("total_ms", 0.0) for m in memcpy_rows), 3),
        "exposed_dma_ms": round(exposed_dma_ms, 3),
        "bcs_ccs_overlap_ms": round(dma_overlap_ms, 3),
        "dma_overlap_pct": round(dma_overlap_pct, 2),
        "event_reset_calls": event_reset_calls,
        "event_reset_ms": round(event_reset_ms, 3),
        "host_sync_calls": host_sync_calls,
        "host_sync_ms": round(host_sync_ms, 3),
        "total_kernel_launches": sum(int(k.get("calls") or 0) for k in kernels),
        "distinct_kernels": len(kernels),
        "alloc_free_api_calls": hot_alloc_calls,
        "flagged_gaps_count": 0,
        "flagged_gaps_ms": 0.0,
        "h2d_calls": sum(
            int(m.get("calls") or 0)
            for m in memcpy_rows
            if not any(t in str(m.get("kind") or "").upper() for t in ("D2H", "M2H", "D2D"))
        ),
        "d2h_calls": sum(
            int(m.get("calls") or 0)
            for m in memcpy_rows
            if any(t in str(m.get("kind") or "").upper() for t in ("D2H", "M2H"))
        ),
        "d2d_calls": sum(
            int(m.get("calls") or 0)
            for m in memcpy_rows
            if "D2D" in str(m.get("kind") or "").upper()
        ),
        "pageable_memcpy_calls": 0,
    }
    if rounds and rounds > 0:
        summary_obj["rounds"] = rounds
        summary_obj["ms_per_round"] = round(window_ms / rounds, 3)
        summary_obj["busy_ms_per_round"] = round(gpu_busy_ms / rounds, 3)
        summary_obj["idle_ms_per_round"] = round(gpu_idle_ms / rounds, 3)

    # Attach unitrace Kernel Properties (GRF, SIMD, SLM, Spill) to matched kernels
    if chosen == "unitrace" and kernels:
        ut_props = _parse_unitrace_kernel_props(stdout_txt or "")
        for k in kernels:
            base_n = re.sub(r"\[SIMD\d+[^\]]*\]$", "", k["name"]).strip()
            kp = ut_props.get(base_n) or ut_props.get(k["name"])
            if kp:
                if kp.get("grf") is not None:
                    k["regs"] = int(kp["grf"])
                if kp.get("simd") is not None:
                    k["simd"] = int(kp["simd"])
                if kp.get("slm_bytes") is not None:
                    k["slm_bytes"] = int(kp["slm_bytes"])
                sp_b = int(kp.get("spill_mem_bytes") or 0)
                k["spill_mem_bytes"] = sp_b
                if sp_b > 0 and "LOCAL_MEM_SPILL" not in k["flags"]:
                    k["flags"].append("LOCAL_MEM_SPILL")

    perf_lines = [
        ln.strip() for ln in (stdout_txt or "").splitlines()
        if re.search(r"tok/s|prefill|decode|ms/tok|cache|expert|accept|hit rate|eval", ln, re.IGNORECASE)
        and not re.match(r'^"[^"]+",\s*(?:AOT|JIT),', ln.strip())
    ][-30:]

    return {
        "kind": "xe_trace",
        "backend": "intel_xe",
        "profiler": chosen,
        "returncode": rc,
        "source": str(out_root),
        "gpu": _intel_gpu_meta(),
        "warnings": warnings,
        "gpu_autonomy": {"autonomous_pass": len(autonomy_violations) == 0, "violations": autonomy_violations},
        "summary": summary_obj,
        "kernels": kernels,
        "idle_gap_chains": [],
        "memcpy_summary": memcpy_rows,
        "runtime_sync_apis": [],
        "nsys_builtin_rules": [],
        "xe_telemetry": igt_summary,
        "xe_throttle": xe_throttle,
        "xpu_live": xpu_live,
        "memory": mem_stats,
        "vtune_summary_text": vtune_summary_text,
        "perf_lines": perf_lines,
        "stdout_log": str(out_root / "stdout.log"),
        "error_tail": (stdout_txt or "").strip()[-2000:] if rc != 0 else "",
        "command": cmd_argv,
    }


def xe_trace(
    cmd_argv: list[str],
    *,
    profiler: str = "auto",
    clocks_mhz: int | None = None,
    best_of: int = 1,
    max_cv_pct: float | None = None,
    rounds: int | None = None,
    interval_ms: int = 50,
    out_dir: Path | None = None,
    json_out: Path | None = None,
    timeout_secs: int = 300,
) -> dict[str, Any]:
    """Capture 1..N clock-locked Intel Xe traces emitting canonical `kind=nsys` JSON for full `triage`/`diff`/`cost-fit` parity."""
    if not cmd_argv:
        raise RuntimeError("Provide target command after `--` for `xe-trace`.")
    out_root = out_dir or Path(tempfile.mkdtemp(prefix="xe_trace_"))
    out_root.mkdir(parents=True, exist_ok=True)
    vtune_bin = _find_intel_bin("vtune")
    unitrace_bin = _find_intel_bin("unitrace")
    igt_bin = _find_intel_bin("intel_gpu_top")

    chosen = profiler
    if chosen == "auto":
        chosen = "unitrace" if unitrace_bin else ("vtune" if vtune_bin else "pmu")

    n_runs = max(1, int(best_of))
    runs: list[dict[str, Any]] = []
    with locked_xe_clocks(clocks_mhz) as clk_info:
        for i in range(1, n_runs + 1):
            rdir = out_root if n_runs == 1 else (out_root / f"run_{i}")
            runs.append(
                _single_xe_trace_run(
                    cmd_argv,
                    rdir,
                    chosen=chosen,
                    interval_ms=interval_ms,
                    timeout_secs=timeout_secs,
                    rounds=rounds,
                    clocks_mhz=clocks_mhz,
                    vtune_bin=vtune_bin,
                    unitrace_bin=unitrace_bin,
                    igt_bin=igt_bin,
                )
            )

    best = min(runs, key=lambda r: float(r["summary"]["window_wall_ms"]))
    best["clocks"] = clk_info
    if n_runs > 1:
        vals = [float(r["summary"]["window_wall_ms"]) for r in runs]
        stats = robust_cv_and_bimodality(vals)
        best["capture_runs"] = [{"run": i + 1, "wall_ms": v, "rc": runs[i]["returncode"]} for i, v in enumerate(vals)]
        best["robust_cv_pct"] = stats.get("robust_cv_pct")
        best["bimodal"] = stats.get("bimodal")
        if max_cv_pct is not None and stats.get("robust_cv_pct") is not None and stats["robust_cv_pct"] > max_cv_pct:
            best["warnings"].append(f"CV_GATE_FAILED: robust_cv={stats['robust_cv_pct']:.2f}% > max_cv={max_cv_pct:.2f}%")
        if stats.get("bimodal"):
            best["warnings"].append("BIMODAL_REGIME_DETECTED: bimodal wall-time distribution across runs")

    if json_out:
        atomic_write_json(json_out, best)
    return best


def xe_hotspots(
    cmd_argv: list[str],
    *,
    mode: str = "overview",
    profiler: str = "auto",
    metric_group: str = "ComputeBasic",
    clocks_mhz: int | None = None,
    out_dir: Path | None = None,
    json_out: Path | None = None,
    timeout_secs: int = 360,
) -> dict[str, Any]:
    """Capture Intel Xe hardware EU/XMX/SLM/Send/Occupancy metrics per kernel via `unitrace --metric-query` (works on AMD & Intel CPUs) or VTune."""
    if not cmd_argv:
        raise RuntimeError("Provide target command after `--` for `xe-hotspots`.")
    unitrace_bin = _find_intel_bin("unitrace")
    vtune_bin = _find_intel_bin("vtune")
    chosen = profiler
    if chosen == "auto":
        chosen = "unitrace" if unitrace_bin else "vtune"

    out_root = out_dir or Path(tempfile.mkdtemp(prefix="xe_hotspots_"))
    out_root.mkdir(parents=True, exist_ok=True)
    if Path("/proc/sys/dev/xe/observation_paranoid").is_file():
        run_cmd(["sudo", "-n", "sysctl", "-w", "dev.xe.observation_paranoid=0"], timeout=5)
    if Path("/proc/sys/dev/i915/perf_stream_paranoid").is_file():
        run_cmd(["sudo", "-n", "sysctl", "-w", "dev.i915.perf_stream_paranoid=0"], timeout=5)
    meta = _intel_gpu_meta()

    if chosen == "unitrace":
        if not unitrace_bin:
            raise RuntimeError("`unitrace` not found.")
        run_env = os.environ.copy()
        run_env["ZET_ENABLE_METRICS"] = "1"
        oneapi_lib = Path("/opt/intel/oneapi/compiler/latest/lib")
        if oneapi_lib.is_dir():
            cur_ld = run_env.get("LD_LIBRARY_PATH") or ""
            if str(oneapi_lib) not in cur_ld.split(":"):
                run_env["LD_LIBRARY_PATH"] = f"{cur_ld}:{oneapi_lib}" if cur_ld else str(oneapi_lib)
        with locked_xe_clocks(clocks_mhz) as clk_info:
            t0 = time.monotonic()
            res = subprocess.run(
                [
                    unitrace_bin,
                    "--opencl",
                    "--metric-query",
                    "-g", metric_group,
                    "--device-timing",
                    "--output-dir-path", str(out_root),
                    *cmd_argv,
                ],
                env=run_env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=timeout_secs,
                check=False,
            )
            combined = res.stdout or ""
            # On xe KMD 7.0, metric-query pool creation can return 0x78000004; automatically retry with --metric-sampling
            if res.returncode != 0 and ("Failed to create metric query pool" in combined or "0x78000004" in combined):
                res = subprocess.run(
                    [
                        unitrace_bin,
                        "--opencl",
                        "--metric-sampling",
                        "-g", metric_group,
                        "--device-timing",
                        "--output-dir-path", str(out_root),
                        *cmd_argv,
                    ],
                    env=run_env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    timeout=timeout_secs,
                    check=False,
                )
                combined = res.stdout or ""
            wall_ms = (time.monotonic() - t0) * 1000.0
        (out_root / "stdout.log").write_text(combined, encoding="utf-8")
        kernels = _parse_unitrace_metric_query(out_root, combined)
        report: dict[str, Any] = {
            "kind": "xe_hotspots",
            "backend": "intel_xe",
            "profiler": "unitrace",
            "mode": metric_group,
            "source": str(out_root),
            "returncode": res.returncode,
            "wall_ms": round(wall_ms, 1),
            "clocks": clk_info,
            "gpu": meta,
            "result_dir": str(out_root),
            "kernels": kernels[:60],
            "summary_text": combined[-4000:],
        }
        if json_out:
            atomic_write_json(json_out, report)
        return report

    if not vtune_bin:
        raise RuntimeError("`vtune` not found.")
    vt_dir = out_root / "vtune_hotspots"
    if vt_dir.exists():
        shutil.rmtree(vt_dir, ignore_errors=True)
    with locked_xe_clocks(clocks_mhz) as clk_info:
        t0 = time.monotonic()
        res = run_cmd([vtune_bin, "-collect", "gpu-hotspots", "-result-dir", str(vt_dir), "--", *cmd_argv], timeout=timeout_secs)
        wall_ms = (time.monotonic() - t0) * 1000.0
    r_sum = run_cmd([vtune_bin, "-report", "summary", "-r", str(vt_dir)], timeout=60)
    r_hot = run_cmd([vtune_bin, "-report", "hotspots", "-r", str(vt_dir), "-group-by=computing-task", "-format=csv"], timeout=60)
    rows = _parse_vtune_csv(r_hot.stdout or "") if r_hot.returncode == 0 else []
    report = {
        "kind": "xe_hotspots",
        "backend": "intel_xe",
        "profiler": "vtune",
        "mode": mode,
        "source": str(vt_dir),
        "returncode": res.returncode,
        "wall_ms": round(wall_ms, 1),
        "clocks": clk_info,
        "gpu": meta,
        "result_dir": str(vt_dir),
        "kernels": rows[:50],
        "summary_text": (r_sum.stdout or res.stderr or "")[:12000],
    }
    if json_out:
        atomic_write_json(json_out, report)
    return report

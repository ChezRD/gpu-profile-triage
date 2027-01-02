"""Intel Xe DRM/sysfs inspection, PCIe link resolution, clock locking, and `xe-env-check`."""
from __future__ import annotations

import contextlib
import json
import os
import shutil
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from ..common import run_cmd
from ..config_loader import load_xe_isa_gates_cfg, load_xe_profiler_rules_cfg, load_xe_rungs_cfg

_XE_DEV_SPECS: dict[str, dict[str, Any]] = {
    str(dev_id).strip().lower(): dict(spec)
    for dev_id, spec in (load_xe_rungs_cfg().get("pci_devices") or {}).items()
}
_XE_TOOL_SEARCH_DIRS: tuple[str, ...] = tuple(
    str(p) for p in ((load_xe_isa_gates_cfg().get("tools") or {}).get("bin_search_dirs") or ())
)
_SYSFS_CFG = load_xe_profiler_rules_cfg().get("sysfs") or {}
_I915_ENGINES: tuple[str, ...] = tuple(str(x) for x in (_SYSFS_CFG.get("i915_engines") or ("ccs0", "rcs0", "bcs0")))
_XE_ENGINES: tuple[str, ...] = tuple(str(x) for x in (_SYSFS_CFG.get("xe_engines") or ("ccs", "rcs", "bcs")))
_THROTTLE_KEYS: tuple[str, ...] = tuple(
    str(x) for x in (_SYSFS_CFG.get("throttle_keys") or ("pl1", "pl2", "pl4", "prochot", "thermal", "ratl", "vr_tdc", "vr_thermalert"))
)
_XE_FREQ_MAP: dict[str, str] = {
    str(k): str(v) for k, v in (_SYSFS_CFG.get("xe_freq_map") or {}).items()
}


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
    from ..file_routing import host_paths_cfg

    drm = Path(str(host_paths_cfg()["drm_sysfs_dir"]))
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
        for name in _I915_ENGINES:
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
        for name in _XE_ENGINES:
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
        for key in _THROTTLE_KEYS:
            val = _read_int(xe_th / f"reason_{key}")
            if val is not None:
                out[key] = val
        return out
    gt0 = _gt0_dir(card)
    if gt0 is None:
        return {}
    for key in ("status", *_THROTTLE_KEYS):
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
        for k, fname in _XE_FREQ_MAP.items():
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

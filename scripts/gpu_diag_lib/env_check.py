"""Pre-flight quiet-box, clock, driver, and toolchain availability checker."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Any

from .common import find_nvidia_bin_optional, run_cmd
from .docker_tool import docker_status
from .hygiene_tool import _find_jscpd_bin
from .parsing import parse_locale_float

# ---------------------------------------------------------------------------
# Subcommand 7: Pre-Flight Quiet-Box & Bare-Metal Environment Check
# ---------------------------------------------------------------------------

def env_check() -> dict[str, Any]:
    if not shutil.which("nvidia-smi"):
        from .xe_profiler import _detect_intel_card, xe_env_check
        if _detect_intel_card() is not None:
            return xe_env_check()
    warnings: list[str] = []
    gpus: list[dict[str, Any]] = []
    procs: list[dict[str, Any]] = []

    nv_smi = shutil.which("nvidia-smi")
    nvidia_smi_ok = False
    if not nv_smi:
        warnings.append("nvidia-smi not found on PATH (GPU quiet-box state unverified).")
    if nv_smi:
        nvidia_smi_ok = False
        try:
            q = run_cmd(
                [
                    nv_smi,
                    "--query-gpu=index,name,pstate,clocks.sm,clocks.mem,clocks.max.sm,power.draw,power.limit,temperature.gpu,memory.used,memory.total",
                    "--format=csv,noheader,nounits",
                ],
                timeout=15,
            )
        except (subprocess.TimeoutExpired, OSError) as exc:
            q = None
            warnings.append(f"nvidia-smi GPU query failed/timed out: {exc}")
        if q is not None and q.returncode == 0:
            nvidia_smi_ok = True
            for ln in q.stdout.strip().splitlines():
                parts = [p.strip() for p in ln.split(",")]
                if len(parts) >= 11:
                    g = {
                        "index": parts[0],
                        "name": parts[1],
                        "pstate": parts[2],
                        "sm_mhz": parse_locale_float(parts[3]),
                        "mem_mhz": parse_locale_float(parts[4]),
                        "max_sm_mhz": parse_locale_float(parts[5]),
                        "power_w": parse_locale_float(parts[6]),
                        "power_limit_w": parse_locale_float(parts[7]),
                        "temp_c": parse_locale_float(parts[8]),
                        "vram_used_mib": parse_locale_float(parts[9]),
                        "vram_total_mib": parse_locale_float(parts[10]),
                    }
                    gpus.append(g)
                    if g["vram_used_mib"] and g["vram_used_mib"] > 1024:
                        warnings.append(f"GPU{g['index']} has {g['vram_used_mib']:.0f} MiB VRAM already used (desktop/other jobs can alter placement & latency by ~10%).")
                    if g["temp_c"] and g["temp_c"] >= 75:
                        warnings.append(f"GPU{g['index']} temp={g['temp_c']:.0f}C (>=75C risk of thermal throttling; verify clocks before A/B).")
            if not gpus:
                warnings.append("nvidia-smi GPU query exited 0 but returned 0 GPUs.")
        elif q is not None:
            warnings.append(f"nvidia-smi GPU query exited rc={q.returncode}")

        try:
            qp = run_cmd(
                [nv_smi, "--query-compute-apps=pid,process_name,used_gpu_memory", "--format=csv,noheader,nounits"],
                timeout=15,
            )
        except (subprocess.TimeoutExpired, OSError) as exc:
            qp = None
            nvidia_smi_ok = False
            warnings.append(f"nvidia-smi compute-apps query failed/timed out: {exc}")
        if qp is not None and qp.returncode == 0:
            for ln in qp.stdout.strip().splitlines():
                parts = [p.strip() for p in ln.split(",")]
                if len(parts) >= 3 and parts[0]:
                    exe = Path(parts[1]).name
                    procs.append({"pid": parts[0], "name": exe, "vram_mib": parse_locale_float(parts[2])})
        elif qp is not None:
            nvidia_smi_ok = False
            warnings.append(f"nvidia-smi compute-apps query exited rc={qp.returncode}")
        if procs:
            warnings.append(f"Active GPU compute process(es) detected: {', '.join(p['name'] + '(' + p['pid'] + ')' for p in procs)}. Run 1 GPU job at a time!")

    # Check for driver-polling monitors (e.g. abandoned nvtop) that stall generation
    pollers: list[str] = []
    if shutil.which("pgrep"):
        try:
            ps = run_cmd(["pgrep", "-a", "-f", r"(^|/)(nvtop|gpustat)(\s|$)|nvidia-smi\s+(-l|--loop)"], timeout=10)
            pollers = [ln.strip() for ln in ps.stdout.splitlines() if ln.strip() and "pgrep" not in ln]
        except (subprocess.TimeoutExpired, OSError):
            pollers = []
    if pollers:
        warnings.append(f"GPU driver polling monitor(s) running ({len(pollers)}): {pollers[0][:80]} (can collapse decode speed!).")

    thp_path = Path("/sys/kernel/mm/transparent_hugepage/enabled")
    thp_state = thp_path.read_text(encoding="utf-8", errors="ignore").strip() if thp_path.is_file() else "unknown"
    paranoid_path = Path("/proc/sys/kernel/perf_event_paranoid")
    paranoid = paranoid_path.read_text(encoding="utf-8", errors="ignore").strip() if paranoid_path.is_file() else "unknown"
    if paranoid.lstrip("-").isdigit() and int(paranoid) >= 2:
        warnings.append(f"perf_event_paranoid={paranoid} (>=2 blocks nsys osrt/CPU sampling without sudo).")

    toolchain = {
        "nvcc": find_nvidia_bin_optional("nvcc"),
        "cuobjdump": find_nvidia_bin_optional("cuobjdump"),
        "nvdisasm": find_nvidia_bin_optional("nvdisasm"),
        "nsys": find_nvidia_bin_optional("nsys"),
        "ncu": find_nvidia_bin_optional("ncu"),
        "compute_sanitizer": find_nvidia_bin_optional("compute-sanitizer"),
        "clang": shutil.which("clang"),
        "faial_drf": shutil.which("faial-drf"),
        "tree_sitter": shutil.which("tree-sitter"),
        "jscpd": _find_jscpd_bin(),
        "docker": shutil.which("docker"),
    }
    try:
        dk = docker_status()
    except Exception as exc:
        dk = {"daemon_ready": False, "daemon_error": str(exc), "images": [], "warm_containers": []}

    gpu_thermal_or_vram_bad = any(
        (g.get("vram_used_mib") is not None and float(g["vram_used_mib"]) > 1024.0)
        or (g.get("temp_c") is not None and float(g["temp_c"]) >= 75.0)
        for g in gpus
    )
    return {
        "kind": "env_check",
        "quiet_box_ok": bool(nvidia_smi_ok and len(gpus) > 0 and len(procs) == 0 and len(pollers) == 0 and not gpu_thermal_or_vram_bad),
        "gpus": gpus,
        "active_compute_procs": procs,
        "driver_pollers": pollers,
        "thp_enabled": thp_state,
        "perf_event_paranoid": paranoid,
        "toolchain": toolchain,
        "docker": {
            "daemon_ready": dk.get("daemon_ready", False),
            "daemon_error": dk.get("daemon_error"),
            "reuse_default": dk.get("reuse_default"),
            "images": [
                {"target": im["target"], "image": im["image"], "state": im["state"], "size_mb": im["size_mb"]}
                for im in (dk.get("images") or [])
            ],
            "warm_containers": [
                {"name": c.get("name"), "id": c.get("id"), "target": c.get("target"), "role": c.get("role"), "running": c.get("running")}
                for c in (dk.get("warm_containers") or [])
            ],
        },
        "warnings": warnings,
    }



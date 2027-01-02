"""Dynamic hardware ceiling calibrator (`hw_ceilings.json`) and unified `BENCH_JSON` / `SOL%` helpers."""
from __future__ import annotations

import json
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from .codegen_core import resolve_template_dir
from .env_check import find_nvidia_bin_optional
from .ptxas_tool import nvcc_arch_flags

_CAL_CU = resolve_template_dir("bench", "cuda") / "hw_calibrate.cu"
_CACHE_PATH = Path.home() / ".cache" / "gpu-profile-triage" / "hw_ceilings.json"
_BENCH_JSON_RE = re.compile(r"^\s*BENCH_JSON:\s*(\{.*\})\s*$")
_CAL_JSON_RE = re.compile(r"^\s*HW_CALIBRATE_JSON:\s*(\{.*\})\s*$")


def _query_device_key(device_id: int = 0) -> tuple[str, int, int, int]:
    out = subprocess.run(
        [
            "nvidia-smi", "-i", str(device_id),
            "--query-gpu=name,compute_cap,clocks.sm",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True, text=True, check=False,
    )
    if out.returncode != 0 or not out.stdout.strip():
        raise RuntimeError(f"nvidia-smi failed for device {device_id}: {out.stderr.strip()}")
    parts = [p.strip() for p in out.stdout.strip().splitlines()[0].split(",")]
    name = parts[0]
    maj, mn = (int(x) for x in parts[1].split(".")[:2])
    sm_num = maj * 10 + mn
    clk = int(parts[2]) if len(parts) >= 3 and parts[2].isdigit() else 0
    import ctypes
    libcu = ctypes.CDLL("libcuda.so.1")
    libcu.cuInit(0)
    sm_cnt = ctypes.c_int(0)
    libcu.cuDeviceGetAttribute(ctypes.byref(sm_cnt), 16, device_id)
    return name, sm_num, int(sm_cnt.value), clk


def _cache_key(name: str, sm_num: int, sm_count: int, clock_mhz: int) -> str:
    return f"{name}::sm_{sm_num}::sms{sm_count}::clk{clock_mhz}"


_CAL_SCHEMA = "cg_hw_ceilings_v2"


def _load_cache(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {"schema": _CAL_SCHEMA, "entries": {}}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and data.get("schema") == _CAL_SCHEMA and isinstance(data.get("entries"), dict):
            return data
    except (OSError, json.JSONDecodeError):
        pass
    return {"schema": _CAL_SCHEMA, "entries": {}}


def measure_or_load_hw_ceilings(
    *,
    device_id: int = 0,
    clock_mhz: int | None = None,
    force: bool = False,
    cache_path: Path | None = None,
) -> dict[str, Any]:
    """Measure live GPU practical DRAM/TC/FP32 ceilings (or load from `~/.cache/gpu-profile-triage/hw_ceilings.json`)."""
    name, sm_num, sm_count, live_clk = _query_device_key(device_id)
    eff_clk = int(clock_mhz) if (clock_mhz is not None and clock_mhz > 0) else live_clk
    ck = _cache_key(name, sm_num, sm_count, eff_clk)
    cp = cache_path or _CACHE_PATH
    cache = _load_cache(cp)
    if not force and ck in cache["entries"] and "peak_dram_read_gbs" in cache["entries"][ck]:
        return dict(cache["entries"][ck])

    nvcc = find_nvidia_bin_optional("nvcc")
    if not nvcc:
        raise RuntimeError("nvcc not found; cannot run hardware ceiling calibration.")
    defs = [
        f"-DCG_CAL_HAS_IMMA_S8={1 if sm_num >= 80 else 0}",
        f"-DCG_CAL_HAS_IMMA_S4={1 if (80 <= sm_num <= 89) else 0}",
        f"-DCG_CAL_HAS_QMMA_FP8={1 if sm_num >= 89 else 0}",
    ]
    with tempfile.TemporaryDirectory(prefix="gd_hwcal_") as td:
        exe = Path(td) / "hw_cal"
        cc = subprocess.run(
            [nvcc, "-O3", "-std=c++20", *nvcc_arch_flags(f"sm_{sm_num}"), *defs, str(_CAL_CU), "-o", str(exe)],
            capture_output=True, text=True, check=False, timeout=120,
        )
        if cc.returncode != 0:
            raise RuntimeError(f"hw_calibrate compile failed: {(cc.stderr or cc.stdout).strip()[:400]}")
        ex = subprocess.run([str(exe), str(device_id)], capture_output=True, text=True, check=False, timeout=60)
        if ex.returncode != 0:
            raise RuntimeError(f"hw_calibrate exec failed: {(ex.stderr or ex.stdout).strip()[:400]}")
        rec: dict[str, Any] | None = None
        for ln in (ex.stdout or "").splitlines():
            m = _CAL_JSON_RE.match(ln)
            if m:
                rec = json.loads(m.group(1))
                break
        if rec is None:
            raise RuntimeError(f"hw_calibrate produced no HW_CALIBRATE_JSON line: {ex.stdout[:300]}")
    rec["clock_mhz"] = eff_clk
    rec["cache_key"] = ck
    cache["entries"][ck] = rec
    cp.parent.mkdir(parents=True, exist_ok=True)
    tmp = cp.with_suffix(".tmp")
    tmp.write_text(json.dumps(cache, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(cp)
    return rec


def parse_bench_json_lines(stdout: str) -> list[dict[str, Any]]:
    """Extract all `BENCH_JSON: {...}` records emitted by bench harnesses."""
    out: list[dict[str, Any]] = []
    for ln in (stdout or "").splitlines():
        m = _BENCH_JSON_RE.match(ln)
        if m:
            out.append(json.loads(m.group(1)))
    return out


def compute_sol_pct(record: dict[str, Any], ceilings: dict[str, Any]) -> float:
    """Compute calibrated Speed-of-Light percentage (`sol_pct`) from a `BENCH_JSON` record and `hw_ceilings`."""
    bound = str(record.get("bound") or "memory").lower()
    if bound == "memory":
        peak = float(ceilings.get("peak_dram_gbs") or 0.0)
        got = float(record.get("achieved_gbs") or 0.0)
        return round((got / peak * 100.0) if peak > 0.0 else 0.0, 2)
    op = str(record.get("op") or "").lower()
    quant = str(record.get("quant") or "").lower()
    if "s4" in op or "w4a4" in quant:
        peak = float(ceilings.get("peak_imma_s4_tops") or ceilings.get("peak_imma_s8_tops") or 0.0)
    elif "fp8" in quant or "nvfp4_qmma" in quant:
        peak = float(ceilings.get("peak_fp8_tops") or ceilings.get("peak_imma_s8_tops") or 0.0)
    elif "fp32" in quant or op == "vision" or "patch_embed" in quant:
        peak = float(ceilings.get("peak_fp32_tflops") or 0.0)
    else:
        peak = float(ceilings.get("peak_imma_s8_tops") or ceilings.get("peak_fp32_tflops") or 0.0)
    got = float(record.get("achieved_tops") or 0.0)
    return round((got / peak * 100.0) if peak > 0.0 else 0.0, 2)

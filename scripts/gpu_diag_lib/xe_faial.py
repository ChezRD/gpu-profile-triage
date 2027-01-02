"""OpenCL -> Faial formal DRF, SLM bank-conflict, global UA, and barrier-divergence runner (`xe-faial`)."""
from __future__ import annotations

import dataclasses
import re
import shutil
import tempfile
from pathlib import Path
from typing import Any

from .common import atomic_write_json, get_work_tmp_root
from .config_loader import SKILL_ROOT, load_xe_faial_opencl_cfg
from .faial_tool import run_faial


@dataclasses.dataclass(frozen=True)
class XeFaialProfile:
    profile_id: str
    arch: str
    warp_size: int
    bank_count: int
    slm_bank_width_bytes: int
    global_sector_bytes: int
    default_modes: tuple[str, ...]


def resolve_xe_faial_profile(
    arch: str,
    *,
    reqd_sub_group_size: int | None = None,
    config_dir: Path | None = None,
) -> XeFaialProfile:
    """Resolve an Intel Xe or Intel CPU arch string against `config/xe/faial_opencl.toml`."""
    cfg = load_xe_faial_opencl_cfg(config_dir)
    defaults = cfg.get("defaults") or {}
    profiles = cfg.get("arch_profiles") or {}

    norm = (arch or "").strip().lower()
    if norm in ("", "auto"):
        if reqd_sub_group_size == 8:
            norm = "xe1"
        elif reqd_sub_group_size == 16:
            norm = "xe2"
        else:
            norm = str(defaults.get("default_arch") or "acm-g10").lower()

    for pid, spec in profiles.items():
        if not isinstance(spec, dict):
            continue
        aliases = [str(a).lower() for a in (spec.get("archs") or ())]
        if norm == str(pid).lower() or norm in aliases:
            ws = int(reqd_sub_group_size) if (reqd_sub_group_size in (8, 16, 32) and int(spec.get("bank_count") or 0) > 0) else int(spec["warp_size"])
            return XeFaialProfile(
                profile_id=str(pid),
                arch=norm,
                warp_size=ws,
                bank_count=int(spec["bank_count"]),
                slm_bank_width_bytes=int(spec.get("slm_bank_width_bytes") or 0),
                global_sector_bytes=int(spec.get("global_sector_bytes") or 64),
                default_modes=tuple(str(m) for m in (spec.get("default_modes") or ())),
            )

    known = sorted(a for sp in profiles.values() if isinstance(sp, dict) for a in (sp.get("archs") or ()))
    raise ValueError(f"Unknown Intel Xe/CPU arch `{arch}` in `config/xe/faial_opencl.toml` (known: {', '.join(known)}).")


def preprocess_opencl_for_faial(
    src_text: str,
    *,
    config_dir: Path | None = None,
) -> tuple[str, dict[str, Any]]:
    """Apply declarative TOML OpenCL-to-Faial source rewrites while preserving line structure."""
    cfg = load_xe_faial_opencl_cfg(config_dir)
    defaults = cfg.get("defaults") or {}
    sg_re = re.compile(str(defaults.get("reqd_sg_regex") or r"intel_reqd_sub_group_size\s*\(\s*(8|16|32)\s*\)"))
    m_sg = sg_re.search(src_text)
    reqd_sg = int(m_sg.group(1)) if m_sg else None

    out = src_text
    applied: list[str] = []
    for rule in cfg.get("preprocess_rules") or ():
        if not isinstance(rule, dict):
            continue
        flags = re.MULTILINE if bool(rule.get("multiline")) else 0
        pat = re.compile(str(rule["pattern"]), flags)
        repl = str(rule.get("replacement") or "")
        new_out, n_sub = pat.subn(repl, out)
        if n_sub > 0:
            applied.append(str(rule.get("id") or "rule"))
            out = new_out

    return out, {"reqd_sub_group_size": reqd_sg, "rules_applied": applied}


def run_xe_faial(
    target: Path,
    *,
    arch: str = "auto",
    mode: str = "all",
    local_size: str | int | None = None,
    grid_dim: str | None = None,
    kernel: str | None = None,
    include_dirs: list[Path] | None = None,
    defines: list[str] | None = None,
    params: list[str] | None = None,
    strict_cost: bool = False,
    ua_overfetch_ratio: float | None = None,
    timeout_secs: int = 45,
    z3_timeout_ms: int = 15000,
    auto_build: bool | None = None,
    reuse_mode: str | None = None,
    jobs: int | None = None,
    fail_fast: bool | None = None,
    json_out: Path | None = None,
) -> dict[str, Any]:
    """Run formal DRF, barrier-divergence (`sync`), SLM bank-conflict (`bc`), and global `ua` proofs on an OpenCL `.cl` file."""
    target = Path(target)
    if not target.is_file():
        raise RuntimeError(f"xe-faial target not found: `{target}`")

    cfg = load_xe_faial_opencl_cfg()
    defaults = cfg.get("defaults") or {}
    eff_local = str(local_size if local_size is not None else defaults.get("default_local_size", 128))
    eff_ua_ratio = float(ua_overfetch_ratio if ua_overfetch_ratio is not None else defaults.get("ua_overfetch_ratio", 2.0))
    shim_src = SKILL_ROOT / str(defaults.get("shim_relpath") or "docker/opencl_shims/gpu_triage_opencl_shims.h")
    if not shim_src.is_file():
        raise RuntimeError(f"Missing OpenCL Faial shim header: `{shim_src}`")

    raw_text = target.read_text(encoding="utf-8", errors="replace")
    translated, pre_meta = preprocess_opencl_for_faial(raw_text)
    prof = resolve_xe_faial_profile(arch, reqd_sub_group_size=pre_meta.get("reqd_sub_group_size"))

    modes_override: list[str] | None = None
    eff_mode = mode
    if mode == "all":
        modes_override = list(prof.default_modes)
    elif mode == "cost":
        modes_override = [m for m in ("bc", "ua") if m in prof.default_modes]
    elif mode == "bc" and prof.bank_count <= 0:
        raise RuntimeError(f"xe-faial `--mode bc` (SLM bank conflicts) is not applicable to profile `{prof.profile_id}` (bank_count=0).")

    tmp_root = get_work_tmp_root()
    work_dir = Path(tempfile.mkdtemp(prefix="gd_xe_faial_", dir=str(tmp_root)))
    try:
        wrapped_cu = work_dir / f"{target.stem}.cu"
        wrapped_cu.write_text(translated, encoding="utf-8")
        local_shim = work_dir / shim_src.name
        shutil.copy2(shim_src, local_shim)

        inc_list = [Path(d).resolve() for d in (include_dirs or [])]
        if target.parent.resolve() not in inc_list:
            inc_list.append(target.parent.resolve())
        eff_defines = [f"FAIAL_XE_SG={prof.warp_size}", *(defines or ())]

        res = run_faial(
            wrapped_cu,
            mode=eff_mode,
            modes_override=modes_override,
            block_dim=eff_local,
            grid_dim=grid_dim,
            arch="sm_89",
            kernel=kernel,
            include_dirs=inc_list,
            defines=eff_defines,
            params=params,
            shims_path=local_shim,
            strict_cost=strict_cost,
            ua_overfetch_ratio=eff_ua_ratio,
            timeout_secs=timeout_secs,
            z3_timeout_ms=z3_timeout_ms,
            warp_size=prof.warp_size,
            bank_count=(prof.bank_count if prof.bank_count > 0 else None),
            auto_build=auto_build,
            reuse_mode=reuse_mode,
            jobs=jobs,
            fail_fast=fail_fast,
        )
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)

    res["kind"] = "xe_faial"
    res["source"] = str(target.resolve())
    res["arch"] = prof.arch
    res["profile"] = prof.profile_id
    res["warp_size"] = prof.warp_size
    res["bank_count"] = prof.bank_count
    res["reqd_sub_group_size"] = pre_meta.get("reqd_sub_group_size")
    if json_out is not None:
        atomic_write_json(json_out, res)
    return res


__all__ = [
    "XeFaialProfile",
    "preprocess_opencl_for_faial",
    "resolve_xe_faial_profile",
    "run_xe_faial",
]

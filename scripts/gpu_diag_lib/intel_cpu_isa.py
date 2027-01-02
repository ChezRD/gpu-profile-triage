"""Declarative Intel OpenCL CPU x86_64 ISA audit (`xe-cpu-audit`) and verify (`xe-cpu-isa-verify`)."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from .common import atomic_write_json
from .config_loader import load_intel_cpu_isa_gates_cfg, load_intel_cpu_rungs_cfg
from .intel_cpu_matrix import analyze_x86_disasm_metrics, run_intel_cpu_matrix


def _eval_rule(val: float, op: str, threshold: float) -> bool:
    if op == "eq":
        return val == threshold
    if op == "ne":
        return val != threshold
    if op == "le":
        return val <= threshold
    if op == "lt":
        return val < threshold
    if op == "ge":
        return val >= threshold
    if op == "gt":
        return val > threshold
    raise ValueError(f"Unsupported ISA gate operator `{op}`")


def _load_cpu_kernels(
    target: Path,
    *,
    arch: str = "avx2",
    kernel_regex: str | None = None,
    build_opts: str = "",
    compiler: str = "auto",
    prefer_docker: bool = False,
) -> list[dict[str, Any]]:
    target = Path(target).resolve()
    if not target.is_file():
        raise RuntimeError(f"Intel CPU ISA target not found: `{target}`")
    ext = target.suffix.lower()
    if ext in (".s", ".asm", ".txt"):
        kernels = analyze_x86_disasm_metrics(target.read_text(encoding="utf-8", errors="replace"))
        for k in kernels:
            k.pop("mca_lines", None)
    else:
        mat = run_intel_cpu_matrix(
            target, archs=arch, build_opts=build_opts, compiler=compiler, run_mca=False, prefer_docker=prefer_docker,
        )
        rungs = mat.get("rungs") or []
        if not rungs or not rungs[0].get("aot_ok"):
            fails = "; ".join(rungs[0].get("failures") or ()) if rungs else "empty matrix"
            raise RuntimeError(f"CPU compile failed for `{target}` ({arch}): {fails}")
        kernels = list(rungs[0].get("kernels") or [])
    if kernel_regex:
        pat = re.compile(kernel_regex)
        kernels = [k for k in kernels if pat.search(str(k.get("kernel") or ""))]
    return kernels


def xe_cpu_isa_verify(
    target: Path,
    *,
    expect: list[str],
    arch: str = "avx2",
    kernel_regex: str | None = None,
    build_opts: str = "",
    compiler: str = "auto",
    prefer_docker: bool = False,
    json_out: Path | None = None,
    config_dir: Path | None = None,
) -> dict[str, Any]:
    """Fail-closed declarative x86 OpenCL/C++ CPU ISA gate verifier backed by `config/intel_cpu/isa_gates.toml`."""
    cfg = load_intel_cpu_isa_gates_cfg(config_dir)
    rules = cfg.get("rules") or {}
    for rname in expect:
        if rname not in rules:
            raise ValueError(
                f"Unknown Intel CPU ISA rule `{rname}` in `config/intel_cpu/isa_gates.toml` "
                f"(available: {', '.join(sorted(rules.keys()))})."
            )

    kernels = _load_cpu_kernels(
        target, arch=arch, kernel_regex=kernel_regex, build_opts=build_opts, compiler=compiler, prefer_docker=prefer_docker,
    )
    failures: list[dict[str, Any]] = []
    if not kernels:
        failures.append({"kernel": "<none>", "rule": "<match>", "detail": "No x86 kernels matched target."})
    else:
        for k in kernels:
            for rname in expect:
                rspec = rules[rname]
                fld = str(rspec["field"])
                op = str(rspec["op"])
                thr = float(rspec["threshold"])
                val = float(k.get(fld, 0))
                if not _eval_rule(val, op, thr):
                    failures.append({
                        "kernel": k["kernel"],
                        "rule": rname,
                        "field": fld,
                        "actual": val,
                        "expected": f"{op} {thr}",
                        "advice": str(rspec.get("advice") or ""),
                    })

    res: dict[str, Any] = {
        "kind": "intel_cpu_isa_verify",
        "source": str(Path(target).resolve()),
        "arch": arch,
        "expect": list(expect),
        "kernels_checked": len(kernels),
        "failures": failures,
        "passed": len(failures) == 0,
    }
    if json_out is not None:
        atomic_write_json(json_out, res)
    return res


def xe_cpu_audit(
    target: Path,
    *,
    arch: str = "avx2",
    kernel_regex: str | None = None,
    build_opts: str = "",
    compiler: str = "auto",
    prefer_docker: bool = False,
    json_out: Path | None = None,
    config_dir: Path | None = None,
) -> dict[str, Any]:
    """Audit Intel/AMD x86_64 OpenCL/C++ CPU ISA against `config/intel_cpu/isa_gates.toml`, emitting `kind='intel_cpu_audit'` JSON."""
    cfg = load_intel_cpu_isa_gates_cfg(config_dir)
    rules = cfg.get("rules") or {}
    rungs_cfg = (load_intel_cpu_rungs_cfg(config_dir).get("rungs") or {})
    rung_spec = rungs_cfg.get(str(arch).strip().lower()) or {}
    is_double_pumped_512 = bool(rung_spec.get("double_pumped_avx512"))
    has_fast_bmi2 = bool(rung_spec.get("has_fast_bmi2_pdep", True))
    has_vnni = bool(rung_spec.get("has_vnni", False))
    kernels = _load_cpu_kernels(
        target, arch=arch, kernel_regex=kernel_regex, build_opts=build_opts, compiler=compiler, prefer_docker=prefer_docker,
    )

    spills: list[dict[str, Any]] = []
    scalar_warns: list[dict[str, Any]] = []
    gather_warns: list[dict[str, Any]] = []
    div_warns: list[dict[str, Any]] = []
    dp512_warns: list[dict[str, Any]] = []
    bmi2_warns: list[dict[str, Any]] = []
    libm_warns: list[dict[str, Any]] = []
    vnni_miss_warns: list[dict[str, Any]] = []

    def _rule_fails(k: dict[str, Any], rname: str) -> bool:
        rs = rules.get(rname)
        if not isinstance(rs, dict):
            return False
        return not _eval_rule(float(k.get(str(rs["field"]), 0)), str(rs["op"]), float(rs["threshold"]))

    for k in kernels:
        if _rule_fails(k, "no_stack_spill"):
            spills.append({
                "kernel": k["kernel"],
                "stack_spill_ops": k["stack_spill_ops"],
                "stack_frame_bytes": k["stack_frame_bytes"],
                "advice": str((rules.get("no_stack_spill") or {}).get("advice") or ""),
            })
        if _rule_fails(k, "no_scalar_fallback"):
            scalar_warns.append({
                "kernel": k["kernel"],
                "scalar_fp_ratio_pct": k["scalar_fp_ratio_pct"],
                "max_vec_bits": k["max_vec_bits"],
                "advice": str((rules.get("no_scalar_fallback") or {}).get("advice") or ""),
            })
        if _rule_fails(k, "no_vpgather"):
            gather_warns.append({
                "kernel": k["kernel"],
                "gather_scatter_ops": k["gather_scatter_ops"],
                "advice": str((rules.get("no_vpgather") or {}).get("advice") or ""),
            })
        if _rule_fails(k, "no_div_storm"):
            div_warns.append({
                "kernel": k["kernel"],
                "div_sqrt_ops": k["div_sqrt_ops"],
                "advice": str((rules.get("no_div_storm") or {}).get("advice") or ""),
            })
        if (
            is_double_pumped_512
            and int(k.get("zmm_ops") or 0) > 0
            and int(k.get("zmm_cross_lane_ops") or 0) > 0
            and not bool(k.get("uses_zmm_hi16"))
            and int(k.get("vnni_ops") or 0) == 0
        ):
            dp512_warns.append({
                "kernel": k["kernel"],
                "arch": arch,
                "native_exec_pipe_bits": int(rung_spec.get("native_exec_pipe_bits") or 256),
                "zmm_ops": int(k.get("zmm_ops") or 0),
                "zmm_cross_lane_ops": int(k.get("zmm_cross_lane_ops") or 0),
                "uses_zmm_hi16": False,
                "vnni_ops": int(k.get("vnni_ops") or 0),
                "advice": str((rules.get("no_zmm_cross_lane_storm") or {}).get("advice") or ""),
            })
        if not has_fast_bmi2 and int(k.get("bmi2_pdep_pext_ops") or 0) > 0:
            bmi2_warns.append({
                "kernel": k["kernel"],
                "arch": arch,
                "bmi2_pdep_pext_ops": int(k.get("bmi2_pdep_pext_ops") or 0),
                "advice": str((rules.get("no_bmi2_pdep_pext") or {}).get("advice") or ""),
            })
        if int(k.get("scalar_libm_calls") or 0) > 0:
            libm_warns.append({
                "kernel": k["kernel"],
                "scalar_libm_calls": int(k.get("scalar_libm_calls") or 0),
                "advice": str((rules.get("no_scalar_libm_call") or {}).get("advice") or ""),
            })
        if has_vnni and int(k.get("s8_widen_dot_ops") or 0) >= 2 and int(k.get("vnni_ops") or 0) == 0:
            vnni_miss_warns.append({
                "kernel": k["kernel"],
                "arch": arch,
                "s8_widen_dot_ops": int(k.get("s8_widen_dot_ops") or 0),
                "vnni_ops": 0,
                "advice": str((rules.get("vnni_dot") or {}).get("advice") or ""),
            })

    passed = len(kernels) > 0 and len(spills) == 0
    has_warnings = bool(
        scalar_warns or gather_warns or div_warns or dp512_warns or bmi2_warns or libm_warns or vnni_miss_warns
    )
    res: dict[str, Any] = {
        "kind": "intel_cpu_audit",
        "source": str(Path(target).resolve()),
        "arch": arch,
        "vendor": str(rung_spec.get("vendor") or "intel"),
        "native_exec_pipe_bits": int(rung_spec.get("native_exec_pipe_bits") or 256),
        "double_pumped_avx512": is_double_pumped_512,
        "has_fast_bmi2_pdep": has_fast_bmi2,
        "passed": passed,
        "has_warnings": has_warnings,
        "kernels": kernels,
        "spills": spills,
        "scalar_fallback_warnings": scalar_warns,
        "gather_warnings": gather_warns,
        "div_storm_warnings": div_warns,
        "double_pumped_avx512_warnings": dp512_warns,
        "bmi2_microcode_warnings": bmi2_warns,
        "scalar_libm_warnings": libm_warns,
        "vnni_missed_warnings": vnni_miss_warns,
        "summary": {
            "kernel_count": len(kernels),
            "spill_kernels": len(spills),
            "scalar_fallback_kernels": len(scalar_warns),
            "gather_kernels": len(gather_warns),
            "div_storm_kernels": len(div_warns),
            "double_pumped_avx512_kernels": len(dp512_warns),
            "bmi2_microcode_kernels": len(bmi2_warns),
            "scalar_libm_kernels": len(libm_warns),
            "vnni_missed_kernels": len(vnni_miss_warns),
        },
    }
    if json_out is not None:
        atomic_write_json(json_out, res)
    return res


__all__ = ["xe_cpu_audit", "xe_cpu_isa_verify"]

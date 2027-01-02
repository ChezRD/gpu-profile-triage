"""Cross-architecture Intel OpenCL CPU AOT + `objdump` + `llvm-mca` matrix (`xe-cpu-matrix`)."""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from .common import atomic_write_json, get_work_tmp_root, run_cmd
from .config_loader import load_intel_cpu_rungs_cfg
from .docker_tool import acquire_docker_session, resolve_jobs, run_in_docker_session
from .file_routing import resolve_tool_backend, supported_extensions


def resolve_intel_cpu_rungs(archs: str | list[str] | tuple[str, ...] | None = None, *, config_dir: Path | None = None) -> list[str]:
    """Resolve profile name or comma-separated Intel CPU OpenCL rungs from `config/intel_cpu/rungs.toml`."""
    cfg = load_intel_cpu_rungs_cfg(config_dir)
    defaults = cfg.get("defaults") or {}
    profiles = cfg.get("profiles") or {}
    rungs = cfg.get("rungs") or {}

    if archs is None:
        prof = str(defaults.get("default_profile") or "default")
        return [str(x) for x in (profiles.get(prof) or ())]

    raw_list = [archs] if isinstance(archs, str) else list(archs)
    out: list[str] = []
    for item in raw_list:
        for tok in str(item).split(","):
            t = tok.strip().lower()
            if not t:
                continue
            if t in profiles:
                for p_arch in profiles[t]:
                    if str(p_arch) not in out:
                        out.append(str(p_arch))
            elif t in rungs:
                if t not in out:
                    out.append(t)
            else:
                raise ValueError(
                    f"Unknown Intel CPU rung/profile `{tok}` in `config/intel_cpu/rungs.toml` "
                    f"(profiles={sorted(profiles.keys())}, rungs={sorted(rungs.keys())})."
                )
    return out


def analyze_x86_disasm_metrics(asm_text: str, *, config_dir: Path | None = None) -> list[dict[str, Any]]:
    """Parse Intel-syntax `objdump -d -M intel` text into per-symbol SIMD/spill/gather metrics."""
    cfg = load_intel_cpu_rungs_cfg(config_dir)
    dp = cfg.get("disasm_patterns") or {}
    mca_max = int((cfg.get("defaults") or {}).get("mca_max_insns") or 256)

    func_re = re.compile(str(dp["func_header"]))
    insn_re = re.compile(str(dp["insn_line"]))
    sub_rsp_re = re.compile(str(dp["stack_sub_rsp"]), re.IGNORECASE)
    spill_re = re.compile(str(dp["stack_spill_op"]), re.IGNORECASE)
    gather_re = re.compile(str(dp["gather_scatter_op"]), re.IGNORECASE)
    div_re = re.compile(str(dp["div_sqrt_op"]), re.IGNORECASE)
    vnni_re = re.compile(str(dp["vnni_op"]), re.IGNORECASE)
    bf16_re = re.compile(str(dp["bf16_dp_op"]), re.IGNORECASE)
    s8_widen_re = re.compile(str(dp["s8_widen_dot_op"]), re.IGNORECASE)
    bmi2_pdep_re = re.compile(str(dp["bmi2_pdep_pext_op"]), re.IGNORECASE)
    libm_call_re = re.compile(str(dp["scalar_libm_call_op"]), re.IGNORECASE)
    nt_store_re = re.compile(str(dp["nt_store_op"]), re.IGNORECASE)
    scalar_re = re.compile(str(dp["scalar_fp_op"]), re.IGNORECASE)
    vec_re = re.compile(str(dp["vec_fp_int_op"]), re.IGNORECASE)
    zmm_xlane_re = re.compile(str(dp["zmm_cross_lane_op"]), re.IGNORECASE)
    zmm_hi16_re = re.compile(str(dp["zmm_hi16_reg"]), re.IGNORECASE)

    kernels: list[dict[str, Any]] = []
    cur: dict[str, Any] | None = None

    def _finalize(k: dict[str, Any]) -> None:
        v_ops = int(k["vec_ops"])
        s_ops = int(k["scalar_fp_ops"])
        tot_fp = v_ops + s_ops
        k["vec_ratio_pct"] = round((100.0 * v_ops / tot_fp), 1) if tot_fp > 0 else 100.0
        k["scalar_fp_ratio_pct"] = round((100.0 * s_ops / tot_fp), 1) if tot_fp > 0 else 0.0
        kernels.append(k)

    for raw in asm_text.splitlines():
        mf = func_re.match(raw)
        if mf:
            if cur is not None:
                _finalize(cur)
            cur = {
                "kernel": mf.group(1),
                "insn_count": 0,
                "max_vec_bits": 0,
                "vec_ops": 0,
                "scalar_fp_ops": 0,
                "vec_ratio_pct": 100.0,
                "scalar_fp_ratio_pct": 0.0,
                "stack_frame_bytes": 0,
                "stack_spill_ops": 0,
                "gather_scatter_ops": 0,
                "div_sqrt_ops": 0,
                "vnni_ops": 0,
                "bf16_dp_ops": 0,
                "s8_widen_dot_ops": 0,
                "bmi2_pdep_pext_ops": 0,
                "scalar_libm_calls": 0,
                "nt_store_ops": 0,
                "zmm_ops": 0,
                "zmm_cross_lane_ops": 0,
                "uses_zmm_hi16": False,
                "mca_lines": [],
            }
            continue
        if cur is None:
            continue
        mi = insn_re.match(raw)
        if not mi:
            if libm_call_re.search(raw):
                cur["scalar_libm_calls"] += 1
            continue
        mnem = mi.group(1).lower()
        ops = mi.group(2).strip()
        full_insn = f"{mnem} {ops}".strip()
        cur["insn_count"] += 1
        if len(cur["mca_lines"]) < mca_max and not mnem.startswith(("j", "call", "ret", "endbr", "nop", "ud2")):
            cur["mca_lines"].append(full_insn)

        has_zmm = bool(re.search(r"\bzmm\d+\b", ops, re.IGNORECASE))
        if has_zmm:
            cur["max_vec_bits"] = max(cur["max_vec_bits"], 512)
            cur["zmm_ops"] += 1
            if zmm_hi16_re.search(ops):
                cur["uses_zmm_hi16"] = True
            if zmm_xlane_re.match(mnem):
                cur["zmm_cross_lane_ops"] += 1
        elif re.search(r"\bymm\d+\b", ops, re.IGNORECASE):
            cur["max_vec_bits"] = max(cur["max_vec_bits"], 256)
        elif re.search(r"\bxmm\d+\b", ops, re.IGNORECASE):
            cur["max_vec_bits"] = max(cur["max_vec_bits"], 128)

        ms = sub_rsp_re.match(full_insn)
        if ms:
            cur["stack_frame_bytes"] = max(cur["stack_frame_bytes"], int(ms.group(1), 0))
        if spill_re.match(full_insn):
            cur["stack_spill_ops"] += 1
        if gather_re.match(mnem):
            cur["gather_scatter_ops"] += 1
        if div_re.match(mnem):
            cur["div_sqrt_ops"] += 1
        if vnni_re.match(mnem):
            cur["vnni_ops"] += 1
        if bf16_re.match(mnem):
            cur["bf16_dp_ops"] += 1
        if s8_widen_re.match(mnem):
            cur["s8_widen_dot_ops"] += 1
        if bmi2_pdep_re.match(mnem):
            cur["bmi2_pdep_pext_ops"] += 1
        if libm_call_re.match(full_insn):
            cur["scalar_libm_calls"] += 1
        if nt_store_re.match(mnem):
            cur["nt_store_ops"] += 1
        if scalar_re.match(mnem):
            cur["scalar_fp_ops"] += 1
        elif vec_re.match(mnem) and re.search(r"\b[xyz]mm\d+\b", ops, re.IGNORECASE):
            cur["vec_ops"] += 1

    if cur is not None:
        _finalize(cur)
    return kernels


def parse_llvm_mca_summary(mca_text: str) -> dict[str, Any]:
    """Parse `llvm-mca` summary view into `{ipc, rthroughput, total_cycles, uops_per_cycle}`."""
    ipc: float | None = None
    rt: float | None = None
    cycles: int | None = None
    uops_pc: float | None = None
    for ln in mca_text.splitlines():
        s = ln.strip()
        if s.startswith("IPC:"):
            try:
                ipc = float(s.split(":", 1)[1].strip())
            except ValueError:
                pass
        elif s.startswith("Block RThroughput:"):
            try:
                rt = float(s.split(":", 1)[1].strip())
            except ValueError:
                pass
        elif s.startswith("Total Cycles:"):
            try:
                cycles = int(s.split(":", 1)[1].strip())
            except ValueError:
                pass
        elif s.startswith("uOps Per Cycle:"):
            try:
                uops_pc = float(s.split(":", 1)[1].strip())
            except ValueError:
                pass
    return {"ipc": ipc, "rthroughput": rt, "total_cycles": cycles, "uops_per_cycle": uops_pc}


def _compile_opencl_aot_cpu(
    target_file: Path,
    march: str,
    out_bin: Path,
    *,
    build_opts: str = "",
    timeout_secs: int = 180,
    prefer_docker: bool = False,
) -> tuple[int, str, str, str]:
    res = resolve_tool_backend("opencl_aot", prefer_docker=prefer_docker)
    args = ["--device=cpu", f"--march={march}", "-o", str(out_bin)]
    if build_opts.strip():
        args.extend([f"--bo={build_opts.strip()}"])
    args.append(str(target_file))
    if res.mode == "host" and res.host_bin is not None:
        # Source oneAPI runtime libs cleanly when opencl-aot lives under /opt/intel/oneapi
        env = dict(os.environ)
        oneapi_lib = res.host_bin.parent.parent / "lib"
        if oneapi_lib.is_dir():
            prev = env.get("LD_LIBRARY_PATH", "")
            env["LD_LIBRARY_PATH"] = f"{oneapi_lib}:{prev}" if prev else str(oneapi_lib)
        cp = subprocess.run([str(res.host_bin), *args], capture_output=True, text=True, timeout=timeout_secs, env=env, check=False)
        return cp.returncode, cp.stdout or "", cp.stderr or "", f"host:{res.host_bin}"
    if res.mode == "docker" and res.docker_target:
        with acquire_docker_session(
            res.docker_target,
            required_paths=[target_file, out_bin.parent],
            rw_paths=[out_bin.parent],
            ro_paths=[target_file],
            auto_build=True,
        ) as sess:
            cp = run_in_docker_session(sess, "opencl-aot", args, timeout=timeout_secs)
            return cp.returncode, cp.stdout or "", cp.stderr or "", f"docker:{res.docker_target}"
    raise RuntimeError("`opencl-aot` unavailable on host and no Docker fallback configured.")


def _disasm_cpu_bin(bin_path: Path, *, timeout_secs: int = 60, prefer_docker: bool = False) -> tuple[int, str, str]:
    res = resolve_tool_backend("objdump", prefer_docker=prefer_docker)
    args = ["-d", "-r", "-M", "intel", str(bin_path)]
    if res.mode == "host" and res.host_bin is not None:
        cp = run_cmd([str(res.host_bin), *args], timeout=timeout_secs)
        return cp.returncode, cp.stdout or "", cp.stderr or ""
    if res.mode == "docker" and res.docker_target:
        with acquire_docker_session(res.docker_target, required_paths=[bin_path], ro_paths=[bin_path], auto_build=True) as sess:
            cp = run_in_docker_session(sess, "objdump", args, timeout=timeout_secs)
            return cp.returncode, cp.stdout or "", cp.stderr or ""
    return 1, "", "objdump unavailable"


def _run_llvm_mca(asm_lines: list[str], mcpu: str, *, timeout_secs: int = 30, prefer_docker: bool = False) -> tuple[int, str, str]:
    if not asm_lines:
        return 1, "", "no instructions"
    src = ".intel_syntax noprefix\n" + "\n".join(asm_lines) + "\n"
    res = resolve_tool_backend("llvm_mca", prefer_docker=prefer_docker)
    if res.mode == "host" and res.host_bin is not None:
        cp = subprocess.run(
            [str(res.host_bin), f"-mcpu={mcpu}", "--summary-view"],
            input=src, capture_output=True, text=True, timeout=timeout_secs, check=False,
        )
        return cp.returncode, cp.stdout or "", cp.stderr or ""
    if res.mode == "docker" and res.docker_target:
        tmp_root = get_work_tmp_root()
        with tempfile.TemporaryDirectory(prefix="gd_mca_", dir=str(tmp_root)) as td:
            sp = Path(td) / "blk.s"
            sp.write_text(src, encoding="utf-8")
            with acquire_docker_session(res.docker_target, required_paths=[sp], ro_paths=[sp], auto_build=True) as sess:
                cp = run_in_docker_session(sess, "llvm-mca", [f"-mcpu={mcpu}", "--summary-view", str(sp)], timeout=timeout_secs)
                return cp.returncode, cp.stdout or "", cp.stderr or ""
    return 1, "", "llvm-mca unavailable"


def _compile_cpp_cpu(
    target_file: Path,
    cpp_march: str,
    out_obj: Path,
    *,
    extra_flags: list[str] | tuple[str, ...] = (),
    build_opts: str = "",
    compiler: str = "auto",
    timeout_secs: int = 180,
    prefer_docker: bool = False,
) -> tuple[int, str, str, str]:
    import shlex

    args = ["-O3", "-c", f"-march={cpp_march}", *[str(x) for x in extra_flags]]
    if build_opts.strip():
        args.extend(shlex.split(build_opts.strip()))
    args.extend([str(target_file), "-o", str(out_obj)])

    if compiler in ("clang++", "g++") and not prefer_docker:
        hb = shutil.which(compiler)
        if hb:
            cp = subprocess.run([hb, *args], capture_output=True, text=True, timeout=timeout_secs, check=False)
            return cp.returncode, cp.stdout or "", cp.stderr or "", f"host:{hb}"
    res = resolve_tool_backend("cpp_compiler", prefer_docker=prefer_docker)
    if res.mode == "host" and res.host_bin is not None:
        cp = subprocess.run([str(res.host_bin), *args], capture_output=True, text=True, timeout=timeout_secs, check=False)
        return cp.returncode, cp.stdout or "", cp.stderr or "", f"host:{res.host_bin}"
    if res.mode == "docker" and res.docker_target:
        cc_bin = compiler if compiler in ("clang++", "g++") else "clang++"
        with acquire_docker_session(
            res.docker_target,
            required_paths=[target_file, out_obj.parent],
            rw_paths=[out_obj.parent],
            ro_paths=[target_file],
            auto_build=True,
        ) as sess:
            cp = run_in_docker_session(sess, cc_bin, args, timeout=timeout_secs)
            return cp.returncode, cp.stdout or "", cp.stderr or "", f"docker:{res.docker_target}:{cc_bin}"
    raise RuntimeError("C/C++ compiler (`clang++`/`g++`) unavailable on host and no Docker fallback configured.")


def run_intel_cpu_matrix(
    target_file: Path,
    *,
    archs: str | list[str] | tuple[str, ...] | None = None,
    build_opts: str = "",
    compiler: str = "auto",
    run_mca: bool = True,
    max_stack_bytes: int | None = None,
    forbid_scalar_fallback: bool = False,
    timeout_secs: int | None = None,
    prefer_docker: bool = False,
    jobs: int | None = None,
    json_out: Path | None = None,
) -> dict[str, Any]:
    """Compile `.cl`/`.spv` (`opencl-aot`) or `.c`/`.cpp` (`clang++`/`g++`) across Intel/AMD x86_64 rungs, disassemble, and run `llvm-mca`."""
    target_file = Path(target_file).resolve()
    if not target_file.is_file():
        raise RuntimeError(f"xe-cpu-matrix target not found: `{target_file}`")

    cfg = load_intel_cpu_rungs_cfg()
    defaults = cfg.get("defaults") or {}
    rungs_cfg = cfg.get("rungs") or {}
    min_vec_pct = float(defaults.get("min_vec_ratio_pct") or 50.0)
    eff_timeout = int(timeout_secs if timeout_secs is not None else defaults.get("default_timeout_secs", 180))
    selected = resolve_intel_cpu_rungs(archs)
    is_cpp = target_file.suffix.lower() in supported_extensions(language="cpp_simd")

    tmp_root = get_work_tmp_root()
    work_dir = Path(tempfile.mkdtemp(prefix="gd_cpu_mat_", dir=str(tmp_root)))

    def _run_one(arch_name: str) -> dict[str, Any]:
        spec = rungs_cfg[arch_name]
        march = str(spec.get("cpp_march") or spec["llvm_mca_mcpu"]) if is_cpp else str(spec["opencl_aot_march"])
        mcpu = str(spec["llvm_mca_mcpu"])
        out_bin = work_dir / f"{target_file.stem}_{arch_name}.{'o' if is_cpp else 'bin'}"
        t0 = time.monotonic()
        if is_cpp:
            rc, out_s, err_s, tc = _compile_cpp_cpu(
                target_file,
                march,
                out_bin,
                extra_flags=spec.get("cpp_extra_flags") or (),
                build_opts=build_opts,
                compiler=compiler,
                timeout_secs=eff_timeout,
                prefer_docker=prefer_docker,
            )
        else:
            rc, out_s, err_s, tc = _compile_opencl_aot_cpu(
                target_file, march, out_bin, build_opts=build_opts, timeout_secs=eff_timeout, prefer_docker=prefer_docker,
            )
        compile_ms = round((time.monotonic() - t0) * 1000.0, 1)
        failures: list[str] = []
        kernels: list[dict[str, Any]] = []
        if rc != 0 or not out_bin.is_file():
            tag = "CPP_COMPILE_FAILED" if is_cpp else "OPENCL_AOT_FAILED"
            failures.append(f"{tag}(rc={rc}): {(err_s or out_s).strip()[:300]}")
        else:
            d_rc, d_out, d_err = _disasm_cpu_bin(out_bin, timeout_secs=min(60, eff_timeout), prefer_docker=prefer_docker)
            if d_rc != 0:
                failures.append(f"OBJDUMP_FAILED(rc={d_rc}): {d_err.strip()[:200]}")
            else:
                kernels = analyze_x86_disasm_metrics(d_out)
                for k in kernels:
                    mca_lines = k.pop("mca_lines", [])
                    if run_mca and mca_lines:
                        m_rc, m_out, _ = _run_llvm_mca(mca_lines, mcpu, prefer_docker=prefer_docker)
                        k["mca"] = parse_llvm_mca_summary(m_out) if m_rc == 0 else None
                    else:
                        k["mca"] = None
                    if max_stack_bytes is not None and int(k["stack_frame_bytes"]) > max_stack_bytes:
                        failures.append(
                            f"{k['kernel']}: stack_frame={k['stack_frame_bytes']}B exceeds max_stack_bytes={max_stack_bytes}B"
                        )
                    if forbid_scalar_fallback and float(k["vec_ratio_pct"]) < min_vec_pct:
                        failures.append(
                            f"{k['kernel']}: scalar_fallback vec_ratio_pct={k['vec_ratio_pct']}% < {min_vec_pct}%"
                        )
        return {
            "arch": arch_name,
            "vendor": str(spec.get("vendor") or "intel"),
            "march": march,
            "llvm_mca_mcpu": mcpu,
            "max_vec_bits_cap": int(spec["max_vec_bits"]),
            "native_exec_pipe_bits": int(spec.get("native_exec_pipe_bits") or spec["max_vec_bits"]),
            "double_pumped_avx2": bool(spec.get("double_pumped_avx2")),
            "double_pumped_avx512": bool(spec.get("double_pumped_avx512")),
            "toolchain": tc,
            "aot_ok": rc == 0 and out_bin.is_file(),
            "compile_ms": compile_ms,
            "kernels": kernels,
            "failures": failures,
            "passed": (rc == 0 and not failures),
        }

    try:
        n_jobs = min(resolve_jobs(jobs), max(1, len(selected)))
        if n_jobs <= 1:
            rows = [_run_one(a) for a in selected]
        else:
            with ThreadPoolExecutor(max_workers=n_jobs) as pool:
                rows = list(pool.map(_run_one, selected))
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)

    result: dict[str, Any] = {
        "kind": "intel_cpu_matrix",
        "source": str(target_file),
        "rungs": rows,
        "passed": all(r["passed"] for r in rows),
    }
    if json_out is not None:
        atomic_write_json(json_out, result)
    return result


__all__ = [
    "analyze_x86_disasm_metrics",
    "parse_llvm_mca_summary",
    "resolve_intel_cpu_rungs",
    "run_intel_cpu_matrix",
]

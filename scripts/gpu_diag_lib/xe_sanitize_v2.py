"""Multi-backend Intel Xe & OpenCL CPU sanitizer runner (`config/xe/sanitize_backends.toml`)."""
from __future__ import annotations

import os
import re
import subprocess
import time
from pathlib import Path
from typing import Any

from .common import atomic_write_json
from .config_loader import load_xe_sanitize_backends_cfg
from .docker_tool import acquire_docker_session, run_in_docker_session
from .file_routing import resolve_tool_backend


def classify_sanitizer_output(
    output_text: str,
    *,
    backend: str = "auto",
    config_dir: Path | None = None,
) -> dict[str, list[str]]:
    """Classify raw sanitizer output into normalized classes from `config/xe/sanitize_backends.toml`."""
    _ = backend
    cfg = load_xe_sanitize_backends_cfg(config_dir)
    pats = cfg.get("finding_patterns") or {}
    compiled = {str(k): re.compile(str(v), re.IGNORECASE) for k, v in pats.items()}
    buckets: dict[str, list[str]] = {k: [] for k in compiled}
    for raw in output_text.splitlines():
        line = raw.strip()
        if not line:
            continue
        for cls_name, cre in compiled.items():
            if cre.search(line):
                buckets[cls_name].append(line[:240])
                break
    return buckets


def _exec_backend_cmd(
    wrapper_tool: str,
    bin_name: str,
    prefix_args: list[str],
    cmd_argv: list[str],
    env: dict[str, str],
    *,
    timeout_secs: int,
    prefer_docker: bool = False,
) -> tuple[int, str, str]:
    if not wrapper_tool:
        p = subprocess.run(
            [*prefix_args, *cmd_argv],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=timeout_secs,
            check=False,
        )
        return p.returncode, p.stdout or "", "host:native"

    res = resolve_tool_backend(wrapper_tool, prefer_docker=prefer_docker)
    if res.mode == "host" and res.host_bin is not None:
        p = subprocess.run(
            [str(res.host_bin), *prefix_args, *cmd_argv],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=timeout_secs,
            check=False,
        )
        return p.returncode, p.stdout or "", f"host:{res.host_bin}"

    if res.mode == "docker" and res.docker_target:
        cwd = Path.cwd().resolve()
        with acquire_docker_session(
            res.docker_target,
            required_paths=[cwd],
            rw_paths=[cwd],
            auto_build=True,
        ) as sess:
            p = run_in_docker_session(
                sess,
                bin_name or wrapper_tool,
                [*prefix_args, *cmd_argv],
                timeout=timeout_secs,
                env={k: v for k, v in env.items() if k.startswith(("CLI_", "ZE_", "UR_", "ONEAPI_", "VK_", "OCLGRIND_"))},
            )
            return p.returncode, (p.stdout or "") + "\n" + (p.stderr or ""), f"docker:{res.docker_target}"

    raise RuntimeError(f"Sanitizer wrapper `{wrapper_tool}` unavailable on host and no Docker fallback configured.")


def run_xe_sanitize(
    cmd_argv: list[str],
    *,
    backend: str = "auto",
    timeout_secs: int = 180,
    prefer_docker: bool = False,
    json_out: Path | None = None,
    config_dir: Path | None = None,
) -> dict[str, Any]:
    """Run target with Intel Xe/OpenCL CPU sanitizer backend (`auto|l0|sycl|vulkan|oclgrind|icpx-asan|icpx-msan|icpx-tsan|cliloader`)."""
    if not cmd_argv:
        raise RuntimeError("Provide target command after `--` for `xe-sanitize`.")

    cfg = load_xe_sanitize_backends_cfg(config_dir)
    backends = cfg.get("backends") or {}

    env = dict(os.environ)
    enabled_layers: list[str] = []
    wrapper_tool = ""
    bin_name = ""
    prefix_args: list[str] = []

    if backend == "auto":
        l0_sp = backends.get("l0") or {}
        env.update({str(k): str(v) for k, v in (l0_sp.get("env") or {}).items()})
        enabled_layers.extend(str(x) for x in (l0_sp.get("layer_names") or ()))
        vk_sp = backends.get("vulkan") or {}
        vk_json = Path(str(vk_sp.get("vk_layer_json") or ""))
        if vk_json.is_file():
            env.update({str(k): str(v) for k, v in (vk_sp.get("env") or {}).items()})
            enabled_layers.extend(str(x) for x in (vk_sp.get("layer_names") or ()))
    else:
        if backend not in backends:
            raise ValueError(f"Unknown xe-sanitize backend `{backend}` (available: auto, {', '.join(sorted(backends.keys()))}).")
        sp = backends[backend]
        if backend == "vulkan":
            vk_json = Path(str(sp.get("vk_layer_json") or ""))
            if vk_json.is_file():
                env.update({str(k): str(v) for k, v in (sp.get("env") or {}).items()})
                enabled_layers.extend(str(x) for x in (sp.get("layer_names") or ()))
        else:
            env.update({str(k): str(v) for k, v in (sp.get("env") or {}).items()})
            enabled_layers.extend(str(x) for x in (sp.get("layer_names") or ()))
        wrapper_tool = str(sp.get("wrapper_tool") or "").strip()
        bin_name = str(sp.get("bin_name") or wrapper_tool).strip()
        prefix_args = [str(a) for a in (sp.get("args") or ())]

    t0 = time.monotonic()
    rc, out, toolchain = _exec_backend_cmd(
        wrapper_tool,
        bin_name,
        prefix_args,
        cmd_argv,
        env,
        timeout_secs=timeout_secs,
        prefer_docker=prefer_docker,
    )
    wall_ms = round((time.monotonic() - t0) * 1000.0, 1)

    findings = classify_sanitizer_output(out, backend=backend, config_dir=config_dir)
    flat_errors = [ln for lines in findings.values() for ln in lines]
    report: dict[str, Any] = {
        "kind": "xe_sanitize",
        "backend": backend,
        "toolchain": toolchain,
        "passed": (rc == 0) and (len(flat_errors) == 0),
        "returncode": rc,
        "wall_ms": wall_ms,
        "enabled_layers": enabled_layers,
        "findings_by_class": findings,
        "error_count": len(flat_errors),
        "errors": flat_errors[:40],
        "output_tail": out.strip()[-1500:],
    }
    if json_out is not None:
        atomic_write_json(json_out, report)
    return report


__all__ = ["classify_sanitizer_output", "run_xe_sanitize"]

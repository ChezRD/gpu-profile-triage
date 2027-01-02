#!/usr/bin/env python3
"""Universal deterministic GPU profiler triage CLI (nsys + ncu + binary/src audit + 100% coverage gate + A/B diff).

Zero external dependencies (Python 3 stdlib only). Works across NVIDIA CUDA and Intel Xe GPUs via lazy per-command
handler loading so Intel Xe / KB / triage commands never import unrelated CUDA codegen templates at startup.
"""
from __future__ import annotations

import importlib
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from gpu_diag_lib.advisory import advise_report
    from gpu_diag_lib.coverage_gate import check_coverage
    from gpu_diag_lib.ncu_analyzer import (
        _build_ncu_kernel_regex,
        _classify_ncu_kernel,
        _expand_ncu_inputs,
    )
    from gpu_diag_lib.parsing import sha256_canonical, short_kernel_name
    from gpu_diag_lib.recipes_io import load_recipe_index

# Ensure sibling `gpu_diag_lib` package is importable regardless of CWD or importlib loading
_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from gpu_diag_lib.cli_parser import build_arg_parser  # noqa: E402

__all__ = [
    "_build_ncu_kernel_regex",
    "_classify_ncu_kernel",
    "_expand_ncu_inputs",
    "advise_report",
    "check_coverage",
    "load_recipe_index",
    "main",
    "sha256_canonical",
    "short_kernel_name",
]

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "_build_ncu_kernel_regex": ("gpu_diag_lib.ncu_analyzer", "_build_ncu_kernel_regex"),
    "_classify_ncu_kernel": ("gpu_diag_lib.ncu_analyzer", "_classify_ncu_kernel"),
    "_expand_ncu_inputs": ("gpu_diag_lib.ncu_analyzer", "_expand_ncu_inputs"),
    "advise_report": ("gpu_diag_lib.advisory", "advise_report"),
    "check_coverage": ("gpu_diag_lib.coverage_gate", "check_coverage"),
    "load_recipe_index": ("gpu_diag_lib.recipes_io", "load_recipe_index"),
    "sha256_canonical": ("gpu_diag_lib.parsing", "sha256_canonical"),
    "short_kernel_name": ("gpu_diag_lib.parsing", "short_kernel_name"),
}


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is not None:
        mod = importlib.import_module(target[0])
        val = getattr(mod, target[1])
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


_HANDLER_SPECS: dict[str, tuple[str, str]] = {
    "nsys": ("gpu_diag_lib.cli_handlers.profiling_and_audit", "_cmd_nsys"),
    "ncu": ("gpu_diag_lib.cli_handlers.profiling_and_audit", "_cmd_ncu"),
    "nsys-capture": ("gpu_diag_lib.cli_handlers.profiling_and_audit", "_cmd_nsys_capture"),
    "ncu-capture": ("gpu_diag_lib.cli_handlers.profiling_and_audit", "_cmd_ncu_capture"),
    "audit": ("gpu_diag_lib.cli_handlers.profiling_and_audit", "_cmd_audit"),
    "sass-stalls": ("gpu_diag_lib.cli_handlers.profiling_and_audit", "_cmd_sass_stalls"),
    "sass-conflicts": ("gpu_diag_lib.cli_handlers.profiling_and_audit", "_cmd_sass_stalls"),
    "faial": ("gpu_diag_lib.cli_handlers.profiling_and_audit", "_cmd_faial"),
    "ptxas-matrix": ("gpu_diag_lib.cli_handlers.profiling_and_audit", "_cmd_ptxas_matrix"),
    "sync-check": ("gpu_diag_lib.cli_handlers.profiling_and_audit", "_cmd_sync_check"),
    "docker": ("gpu_diag_lib.cli_handlers.profiling_and_audit", "_cmd_docker"),
    "sanitize": ("gpu_diag_lib.cli_handlers.profiling_and_audit", "_cmd_sanitize"),
    "hygiene": ("gpu_diag_lib.cli_handlers.profiling_and_audit", "_cmd_hygiene"),
    "env-check": ("gpu_diag_lib.cli_handlers.profiling_and_audit", "_cmd_env_check"),
    "sass-verify": ("gpu_diag_lib.cli_handlers.profiling_and_audit", "_cmd_sass_verify"),
    "sass-inspect": ("gpu_diag_lib.cli_handlers.profiling_and_audit", "_cmd_sass_inspect"),
    "triage": ("gpu_diag_lib.cli_handlers.triage_and_kb", "_cmd_triage"),
    "manifest": ("gpu_diag_lib.cli_handlers.triage_and_kb", "_cmd_manifest"),
    "scaffold-response": ("gpu_diag_lib.cli_handlers.triage_and_kb", "_cmd_scaffold_response"),
    "show": ("gpu_diag_lib.cli_handlers.triage_and_kb", "_cmd_show"),
    "check-coverage": ("gpu_diag_lib.cli_handlers.triage_and_kb", "_cmd_check_coverage"),
    "diff": ("gpu_diag_lib.cli_handlers.triage_and_kb", "_cmd_diff"),
    "cost-fit": ("gpu_diag_lib.cli_handlers.triage_and_kb", "_cmd_cost_fit"),
    "recipes": ("gpu_diag_lib.cli_handlers.triage_and_kb", "_cmd_recipes"),
    "headroom": ("gpu_diag_lib.cli_handlers.triage_and_kb", "_cmd_headroom"),
    "advise": ("gpu_diag_lib.cli_handlers.triage_and_kb", "_cmd_advise"),
    "kb-lint": ("gpu_diag_lib.cli_handlers.triage_and_kb", "_cmd_kb_lint"),
    "kb-reindex": ("gpu_diag_lib.cli_handlers.triage_and_kb", "_cmd_kb_reindex"),
    "route-sim": ("gpu_diag_lib.cli_handlers.triage_and_kb", "_cmd_route_sim"),
    "ledger": ("gpu_diag_lib.cli_handlers.triage_and_kb", "_cmd_ledger"),
    "ablate": ("gpu_diag_lib.cli_handlers.triage_and_kb", "_cmd_ablate"),
    "proof-packet": ("gpu_diag_lib.cli_handlers.triage_and_kb", "_cmd_proof_packet"),
    "codegen": ("gpu_diag_lib.cli_handlers.codegen_cmds", "_cmd_codegen"),
    "bundle-verify": ("gpu_diag_lib.cli_handlers.codegen_cmds", "_cmd_bundle_verify"),
    "bundle-autotune": ("gpu_diag_lib.cli_handlers.codegen_cmds", "_cmd_bundle_autotune"),
    "bundle-build": ("gpu_diag_lib.cli_handlers.codegen_cmds", "_cmd_bundle_build"),
    "requant-plan": ("gpu_diag_lib.cli_handlers.codegen_cmds", "_cmd_requant_plan"),
    "bundle-requant": ("gpu_diag_lib.cli_handlers.codegen_cmds", "_cmd_bundle_requant"),
    "codegen-lint": ("gpu_diag_lib.cli_handlers.codegen_cmds", "_cmd_codegen_lint"),
    "codegen-perf-gate": ("gpu_diag_lib.cli_handlers.codegen_cmds", "_cmd_codegen_perf_gate"),
    "xe-env-check": ("gpu_diag_lib.cli_handlers.xe_cmds", "_cmd_xe_env_check"),
    "xe-trace": ("gpu_diag_lib.cli_handlers.xe_cmds", "_cmd_xe_trace"),
    "xe-hotspots": ("gpu_diag_lib.cli_handlers.xe_cmds", "_cmd_xe_hotspots"),
    "xe-audit": ("gpu_diag_lib.cli_handlers.xe_cmds", "_cmd_xe_audit"),
    "xe-isa-inspect": ("gpu_diag_lib.cli_handlers.xe_cmds", "_cmd_xe_isa_inspect"),
    "xe-isa-verify": ("gpu_diag_lib.cli_handlers.xe_cmds", "_cmd_xe_isa_verify"),
    "xe-ocloc-matrix": ("gpu_diag_lib.cli_handlers.xe_cmds", "_cmd_xe_ocloc_matrix"),
    "xe-predict": ("gpu_diag_lib.cli_handlers.xe_cmds", "_cmd_xe_predict"),
    "xe-sanitize": ("gpu_diag_lib.cli_handlers.xe_cmds", "_cmd_xe_sanitize"),
    "xe-faial": ("gpu_diag_lib.cli_handlers.xe_cmds", "_cmd_xe_faial"),
    "xe-sync-check": ("gpu_diag_lib.cli_handlers.xe_cmds", "_cmd_xe_sync_check"),
    "xe-cpu-matrix": ("gpu_diag_lib.cli_handlers.xe_cmds", "_cmd_xe_cpu_matrix"),
    "xe-cpu-audit": ("gpu_diag_lib.cli_handlers.xe_cmds", "_cmd_xe_cpu_audit"),
    "xe-cpu-isa-verify": ("gpu_diag_lib.cli_handlers.xe_cmds", "_cmd_xe_cpu_isa_verify"),
    "xe-gtpin": ("gpu_diag_lib.cli_handlers.xe_cmds", "_cmd_xe_gtpin"),
}


def main() -> int:
    ap = build_arg_parser()
    args = ap.parse_args()
    spec = _HANDLER_SPECS.get(args.cmd)
    if spec is None:
        return 1
    mod = importlib.import_module(spec[0])
    handler = getattr(mod, spec[1])
    return int(handler(args, ap))


if __name__ == "__main__":
    from gpu_diag_lib.common import SignalInterrupted, terminate_active_children

    try:
        raise SystemExit(main())
    except SignalInterrupted as exc:
        terminate_active_children(grace_secs=0.5)
        print(f"[gpu_diag] Interrupted by signal {exc.signum}; child processes terminated.", file=sys.stderr)
        raise SystemExit(128 + exc.signum) from None
    except KeyboardInterrupt:
        terminate_active_children(grace_secs=0.5)
        print("[gpu_diag] Interrupted; child processes terminated.", file=sys.stderr)
        raise SystemExit(130) from None
    except RuntimeError as exc:
        print(f"[gpu_diag] ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1) from None

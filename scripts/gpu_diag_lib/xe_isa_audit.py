"""Intel Xe ISA inspection, declarative verification, source/binary audit, ocloc cross-rung matrix, and sanitize (facade)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from .common import run_cmd
from .xe_isa_audit_parts.asm_parser import (
    _OCLOC_DISASM_ARCHS,
    _XE_BIN_SEARCH_DIRS,
    _XE_DPAS_INT_BITS,
    _XE_GATES_CFG,
    _XE_ISA_RULES,
    _XE_RUNGS_DEFAULT,
    _XE_ZE_INFO_FIELDS,
    _XE_ZE_INFO_KV_RE,
    _collect_asm_dir,
    _demangle_batch,
    _find_bin,
    _normalize_kernel_name,
    _parse_xe_asm_block,
    _parse_ze_info,
)
from .xe_isa_audit_parts.asm_parser import _disasm_with_ocloc as _disasm_with_ocloc_impl
from .xe_isa_audit_parts.asm_parser import _extract_aot_zebins_from_elf as _extract_aot_zebins_from_elf_impl
from .xe_isa_audit_parts.asm_parser import collect_xe_isa as _collect_xe_isa_impl
from .xe_isa_audit_parts.audit_engine import xe_audit
from .xe_isa_audit_parts.isa_verify import xe_isa_inspect, xe_isa_verify
from .xe_isa_audit_parts.ocloc_and_sanitize import (
    _compile_and_audit_xe_rung,
    xe_sanitize,
)
from .xe_isa_audit_parts.ocloc_and_sanitize import xe_ocloc_matrix as _xe_ocloc_matrix_impl


def _disasm_with_ocloc(ocloc: str, bin_path: Path, dump_dir: Path, preferred_arch: str | None = None) -> bool:
    return _disasm_with_ocloc_impl(ocloc, bin_path, dump_dir, preferred_arch=preferred_arch, run_cmd_fn=run_cmd)


def _extract_aot_zebins_from_elf(host_elf: Path, ocloc: str, preferred_arch: str | None = None) -> list[dict[str, Any]]:
    return _extract_aot_zebins_from_elf_impl(
        host_elf, ocloc, preferred_arch=preferred_arch, run_cmd_fn=run_cmd, find_bin_fn=_find_bin,
    )


def collect_xe_isa(
    *,
    dump_dir: Path | None = None,
    cmd_argv: list[str] | None = None,
    backend: str = "auto",
    timeout_secs: int = 180,
) -> tuple[Path, list[dict[str, Any]]]:
    return _collect_xe_isa_impl(
        dump_dir=dump_dir,
        cmd_argv=cmd_argv,
        backend=backend,
        timeout_secs=timeout_secs,
        run_cmd_fn=run_cmd,
        find_bin_fn=_find_bin,
    )


def xe_ocloc_matrix(
    target_file: Path,
    *,
    archs: str | list[str] | tuple[str, ...] | None = None,
    extra_opts: list[str] | None = None,
    json_out: Path | None = None,
    timeout_secs: int = 180,
    max_grf: int | None = None,
    wg_threads: int = 256,
    allow_private_mem: bool = False,
    allow_indirect_grf: bool = False,
    jobs: int | None = None,
) -> dict[str, Any]:
    return _xe_ocloc_matrix_impl(
        target_file,
        archs=archs,
        extra_opts=extra_opts,
        json_out=json_out,
        timeout_secs=timeout_secs,
        max_grf=max_grf,
        wg_threads=wg_threads,
        allow_private_mem=allow_private_mem,
        allow_indirect_grf=allow_indirect_grf,
        jobs=jobs,
        run_cmd_fn=run_cmd,
        find_bin_fn=_find_bin,
    )


__all__ = [
    "_OCLOC_DISASM_ARCHS",
    "_XE_BIN_SEARCH_DIRS",
    "_XE_DPAS_INT_BITS",
    "_XE_GATES_CFG",
    "_XE_ISA_RULES",
    "_XE_RUNGS_DEFAULT",
    "_XE_ZE_INFO_FIELDS",
    "_XE_ZE_INFO_KV_RE",
    "_collect_asm_dir",
    "_compile_and_audit_xe_rung",
    "_demangle_batch",
    "_disasm_with_ocloc",
    "_extract_aot_zebins_from_elf",
    "_find_bin",
    "_normalize_kernel_name",
    "_parse_xe_asm_block",
    "_parse_ze_info",
    "collect_xe_isa",
    "run_cmd",
    "xe_audit",
    "xe_isa_inspect",
    "xe_isa_verify",
    "xe_ocloc_matrix",
    "xe_sanitize",
]

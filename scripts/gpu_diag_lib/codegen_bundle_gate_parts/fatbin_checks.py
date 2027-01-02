"""Compiled `.fatbin` / `.cubin` ELF symbol export checks for `codegen_bundle_gate`."""
from __future__ import annotations

import os
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from ..docker_tool import run_cuobjdump


def _extract_elf_exported_symbols(bin_path: Path) -> tuple[set[str], str | None]:
    """Return all global/function kernel symbol names present in a `.fatbin` or `.cubin` via `cuobjdump`."""
    res = run_cuobjdump(bin_path, ["-symbols"])
    if res.returncode != 0:
        res2 = run_cuobjdump(bin_path, ["-sass"])
        if res2.returncode != 0:
            err = (res.stderr or res.stdout or res2.stderr or res2.stdout or "").strip()[:240]
            return set(), f"cuobjdump failed on `{bin_path}`: {err}"
        syms = set(re.findall(r"(?m)^\s*Function\s*:\s*([A-Za-z_][A-Za-z0-9_$]*)", res2.stdout or ""))
        return syms, None
    syms: set[str] = set()
    for ln in (res.stdout or "").splitlines():
        m = re.search(r"\bSTT_FUNC\b.*?\s([A-Za-z_][A-Za-z0-9_$]*)\s*$", ln)
        if m:
            syms.add(m.group(1))
        m2 = re.match(r"^\s*Function\s*:\s*([A-Za-z_][A-Za-z0-9_$]*)", ln)
        if m2:
            syms.add(m2.group(1))
    if not syms:
        res2 = run_cuobjdump(bin_path, ["-sass"])
        if res2.returncode == 0:
            syms.update(re.findall(r"(?m)^\s*Function\s*:\s*([A-Za-z_][A-Za-z0-9_$]*)", res2.stdout or ""))
    return syms, None


def _check_rung_fatbins(
    bdir: Path,
    rung: str,
    role_tables: dict[str, Any],
    fail_fn: Any,
) -> int:
    """Verify every expected symbol in `role_tables` is exported by compiled `.fatbin`/`.cubin` files."""
    rdir = bdir / "rungs" / rung
    bins = sorted(rdir.glob("*.fatbin")) + sorted(rdir.glob("*.cubin"))
    if not bins:
        fail_fn("BUNDLE_MISSING_FATBIN", f"`--check-fatbins`: no `.fatbin`/`.cubin` found under `rungs/{rung}/`.")
        return 0
    exported: set[str] = set()
    n_bw = min(len(bins), max(1, min(os.cpu_count() or 4, 8)))
    if n_bw > 1:
        with ThreadPoolExecutor(max_workers=n_bw) as fb_pool:
            bin_results = list(fb_pool.map(_extract_elf_exported_symbols, bins))
    else:
        bin_results = [_extract_elf_exported_symbols(bp) for bp in bins]
    for esyms, eerr in bin_results:
        if eerr:
            fail_fn("BUNDLE_FATBIN_INSPECT_ERR", eerr)
        exported |= esyms
    expected_syms: set[str] = set()
    for rtab in role_tables.values():
        for v in (rtab.get("variants") or []):
            if v.get("symbol"):
                expected_syms.add(str(v["symbol"]))
            if v.get("two_stage_reduce_symbol"):
                expected_syms.add(str(v["two_stage_reduce_symbol"]))
    missing_elf = sorted(expected_syms - exported)
    if missing_elf:
        fail_fn(
            "BUNDLE_FATBIN_MISSING_SYMBOL",
            f"Rung `{rung}` fatbin/cubin missing exported symbol(s): {', '.join(missing_elf)}.",
        )
    return len(bins)

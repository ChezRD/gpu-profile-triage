"""Warp-collective mask/delta/match, spin-wait, and cooperative grid.sync hygiene scanner."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from .sync_patterns import (
    _ACTIVEMASK_COLLECTIVE_RE,
    _COOP_LAUNCH_OK_RE,
    _FLOAT_CAST_OR_LIT_RE,
    _FLOAT_VAR_DECL_RE,
    _GRID_GROUP_VAR_RE,
    _LEGACY_WARP_OP_RE,
    _MATCH_BITWISE_OK_RE,
    _MATCH_SYNC_CALL_RE,
    _SHARED_ARR_NAME_RE,
    _SHFL_DOWN_MAX_RE,
    _SHFL_INLINE_LANE_MASK_RE,
    _SHFL_UP_DOWN_LIT_RE,
    _SHFL_XOR_LIT_MASK_RE,
    _SUBGROUP_MASK_OK_RE,
    _SUBGROUP_MASK_SHIFT_DECL_RE,
    _SUBWARP_MAX_OK_RE,
    _SYNC_MASK_OK_RE,
    _VOLATILE_VAR_DECL_RE,
)


def _scan_warp_and_grid_file(
    f: Path,
    orig_lines: list[str],
    parsed: Any,
    masked: str,
    masked_lines: list[str],
    tu_has_coop_launch: bool,
    violations: list[dict[str, Any]],
    counts: dict[str, int],
) -> None:
    # SYNC-02: legacy unsynced Volta-deprecated warp ops
    for ml in _LEGACY_WARP_OP_RE.finditer(masked):
        line_no = masked.count("\n", 0, ml.start()) + 1
        op_tok = ml.group(0).rstrip("( \t\n")
        counts["sync_hazards"] += 1
        violations.append({
            "rule": "SYNC-02_LEGACY_UNSYNCED_WARP_OP",
            "severity": "HIGH",
            "file": str(f),
            "line": line_no,
            "snippet": f"Deprecated unsynced warp primitive `{op_tok}()` (UB under sm_70+ ITS -> use `{op_tok}_sync(mask, ...)`)",
        })

    # SYNC-03: `__activemask()` passed directly into warp collective / `__syncwarp`
    for ma in _ACTIVEMASK_COLLECTIVE_RE.finditer(masked):
        line_no = masked.count("\n", 0, ma.start()) + 1
        ctx_a = "\n".join(orig_lines[max(0, line_no - 3) : min(len(orig_lines), line_no + 1)])
        if _SYNC_MASK_OK_RE.search(ctx_a):
            continue
        counts["sync_hazards"] += 1
        violations.append({
            "rule": "SYNC-03_ACTIVEMASK_IN_COLLECTIVE",
            "severity": "HIGH",
            "file": str(f),
            "line": line_no,
            "snippet": (
                f"`__activemask()` used directly as collective mask (`{ma.group(0)[:60]}`) -> "
                "ITS mask divergence hazard; pass explicit mask (`0xFFFFFFFFu` or full-warp `__ballot_sync`)"
            ),
        })

    # SYNC-06: volatile spin-wait loop without atomic/acquire-release fence (advisory MEDIUM)
    vol_vars: list[tuple[str, int]] = []
    for mv in _VOLATILE_VAR_DECL_RE.finditer(masked):
        vol_vars.append((mv.group(1), masked.count("\n", 0, mv.start()) + 1))
    for idx_ln, ln in enumerate(masked_lines, 1):
        if not re.search(r"\bwhile\s*\(", ln):
            continue
        has_inline_vol = bool(re.search(r"\bwhile\s*\([^)]*\bvolatile\b", ln))
        matched_vvar = next(
            (vn for vn, vl in vol_vars if vl <= idx_ln <= vl + 40 and re.search(rf"\b{re.escape(vn)}\b", ln)),
            None,
        )
        if has_inline_vol or matched_vvar:
            win = "\n".join(masked_lines[max(0, idx_ln - 5) : min(len(masked_lines), idx_ln + 7)])
            if not re.search(r"atomic_ref|atomicAdd|atomicCAS|ld\.acquire|ld\.relaxed|__threadfence|cuda::atomic", win):
                counts["sync_hazards"] += 1
                violations.append({
                    "rule": "SYNC-06_VOLATILE_FLAG_SPIN",
                    "severity": "MEDIUM",
                    "file": str(f),
                    "line": idx_ln,
                    "snippet": (
                        "`volatile` spin-wait lacks hardware/compiler ordering -> "
                        "use `cuda::atomic_ref` (`memory_order_relaxed` poll + post-loop `memory_order_acquire` fence)"
                    ),
                })

    # SYNC-11: lane-varying subgroup mask (`0xFu << (lane & ~3)`) in `__shfl_*_sync` without converged `__activemask() == 0xffffffffu` fast-path
    sg_mask_vars: list[tuple[str, int]] = [
        (m.group(1), masked.count("\n", 0, m.start()) + 1)
        for m in _SUBGROUP_MASK_SHIFT_DECL_RE.finditer(masked)
    ]
    shfl_sg_hits: list[int] = [masked.count("\n", 0, m.start()) + 1 for m in _SHFL_INLINE_LANE_MASK_RE.finditer(masked)]
    for vname, vline in sg_mask_vars:
        v_re = re.compile(rf"\b__shfl(?:_xor|_down|_up)?_sync\s*\(\s*{re.escape(vname)}\b")
        for m in v_re.finditer(masked):
            ln_no = masked.count("\n", 0, m.start()) + 1
            if vline <= ln_no <= vline + 30:
                shfl_sg_hits.append(ln_no)
    for ln_no in sorted(set(shfl_sg_hits)):
        win_s = "\n".join(orig_lines[max(0, ln_no - 8) : min(len(orig_lines), ln_no + 3)])
        if _SUBGROUP_MASK_OK_RE.search(win_s):
            continue
        if re.search(r"__activemask\s*\(\s*\)\s*==\s*0x[fF]{8}[uU]?", win_s):
            continue
        counts["sync_hazards"] += 1
        violations.append({
            "rule": "SYNC-11_NONUNIFORM_SUBGROUP_SHFL_MASK",
            "severity": "MEDIUM",
            "file": str(f),
            "line": ln_no,
            "snippet": (
                "Lane-varying subgroup mask in `__shfl_*_sync` defeats uniform-mask fast path and forces `WARPSYNC` "
                "serialization -> guard full warps with `if (__activemask() == 0xffffffffu)` -> `0xffffffffu` (or `// SUBGROUP_MASK_OK(reason=...)`)"
            ),
        })

    # SYNC-12: sub-warp full-mask max reduction reading shared memory without -INFINITY identity guard
    for g in parsed.globals:
        g_start = max(0, int(g["line"]) - 1)
        g_end = min(len(masked_lines), int(g["end_line"]))
        g_body = "\n".join(masked_lines[g_start:g_end])
        sm_names = {ms.group(1) for ms in _SHARED_ARR_NAME_RE.finditer(g_body)}
        if not sm_names:
            continue
        for mm in _SHFL_DOWN_MAX_RE.finditer(g_body):
            vname = mm.group(1)
            init_re = re.compile(rf"\b{re.escape(vname)}\s*=\s*([^;\n]+);")
            m_init = init_re.search(g_body[: mm.start()])
            if not m_init:
                continue
            rhs = m_init.group(1)
            if not any(re.search(rf"\b{re.escape(sn)}\s*\[", rhs) for sn in sm_names):
                continue
            if "?" in rhs or re.search(r"INFINITY|FLT_MAX|1e3|3\.4e|HUGE_VAL", rhs, re.IGNORECASE):
                continue
            ln_no = g_start + g_body[: mm.start()].count("\n") + 1
            ctx_sw = "\n".join(orig_lines[max(0, ln_no - 6) : min(len(orig_lines), ln_no + 2)])
            if _SUBWARP_MAX_OK_RE.search(ctx_sw):
                continue
            counts["sync_hazards"] += 1
            violations.append({
                "rule": "SYNC-12_SUBWARP_MAX_ZERO_INIT",
                "severity": "MEDIUM",
                "file": str(f),
                "line": ln_no,
                "snippet": (
                    f"Sub-warp `fmaxf({vname}, __shfl_down_sync(0xffffffffu, ...))` loads `{rhs.strip()[:48]}` "
                    "without `-INFINITY` identity guard (returns 0.0 on all-negative logits; use `(lane < n_warps) ? sm[lane] : -INFINITY`)"
                ),
            })

    # SYNC-14: __shfl_{up,down}_sync with literal delta >= width (hardware masks delta by 31, NOT width - 1)
    for m_sd in _SHFL_UP_DOWN_LIT_RE.finditer(masked):
        op_s = m_sd.group(1)
        delta_v = int(m_sd.group(2), 0)
        width_v = int(m_sd.group(3), 0)
        if width_v in (2, 4, 8, 16, 32) and (delta_v & 31) >= width_v:
            line_no = masked.count("\n", 0, m_sd.start()) + 1
            ctx_sd = "\n".join(orig_lines[max(0, line_no - 3) : min(len(orig_lines), line_no + 1)])
            if not _SYNC_MASK_OK_RE.search(ctx_sd):
                counts["sync_hazards"] += 1
                violations.append({
                    "rule": "SYNC-14_SHFL_DELTA_GE_WIDTH",
                    "severity": "HIGH",
                    "file": str(f),
                    "line": line_no,
                    "snippet": (
                        f"`{op_s}(..., delta={delta_v}, width={width_v})` has `delta & 31 >= width`: hardware masks `delta` by `31`, "
                        "NOT `width - 1` (silently clamps every lane to self with `p=0`)"
                    ),
                })

    # SYNC-15: __shfl_xor_sync with partial literal mask != 0xFFFFFFFF (SHFL.BFLY returns 0 with p=1 for inactive src <= maxLane)
    for m_sx in _SHFL_XOR_LIT_MASK_RE.finditer(masked):
        mask_v = int(m_sx.group(1), 0)
        if (mask_v & 0xFFFFFFFF) != 0xFFFFFFFF:
            line_no = masked.count("\n", 0, m_sx.start()) + 1
            ctx_sx = "\n".join(orig_lines[max(0, line_no - 4) : min(len(orig_lines), line_no + 1)])
            if not _SYNC_MASK_OK_RE.search(ctx_sx) and not _SUBGROUP_MASK_OK_RE.search(ctx_sx):
                counts["sync_hazards"] += 1
                violations.append({
                    "rule": "SYNC-15_SHFL_XOR_PARTIAL_MASK_ZERO_TRAP",
                    "severity": "MEDIUM",
                    "file": str(f),
                    "line": line_no,
                    "snippet": (
                        f"`__shfl_xor_sync({m_sx.group(1)}, ...)` uses partial mask: on sm_89 `SHFL.BFLY`, when `src <= maxLane` "
                        "is inactive in `mask`, hardware sets `p=1` and returns `0` (not self) -> use `0xFFFFFFFFu` or `// SYNC_MASK_OK(reason=...)`"
                    ),
                })

    # SYNC-17: __match_{any,all}_sync on float/double (compares raw bits: +0 != -0, distinct NaN payloads diverge)
    float_vars: list[tuple[str, int]] = [
        (mf.group(1), masked.count("\n", 0, mf.start()) + 1)
        for mf in _FLOAT_VAR_DECL_RE.finditer(masked)
        if mf.group(1)
    ]
    for m_mt in _MATCH_SYNC_CALL_RE.finditer(masked):
        op_mt = m_mt.group(1)
        val_expr = m_mt.group(2).strip()
        line_no = masked.count("\n", 0, m_mt.start()) + 1
        is_fp_expr = bool(_FLOAT_CAST_OR_LIT_RE.search(val_expr))
        if not is_fp_expr:
            ident_m = re.fullmatch(r"([A-Za-z_][A-Za-z0-9_]*)", val_expr)
            if ident_m:
                vnm = ident_m.group(1)
                is_fp_expr = any(fn == vnm and fl <= line_no <= fl + 60 for fn, fl in float_vars)
        if is_fp_expr:
            ctx_mt = "\n".join(orig_lines[max(0, line_no - 3) : min(len(orig_lines), line_no + 1)])
            if not _MATCH_BITWISE_OK_RE.search(ctx_mt):
                counts["sync_hazards"] += 1
                violations.append({
                    "rule": "SYNC-17_MATCH_SYNC_FLOAT_BITWISE",
                    "severity": "MEDIUM",
                    "file": str(f),
                    "line": line_no,
                    "snippet": (
                        f"`{op_mt}(..., {val_expr[:40]})` compares floating-point values bitwise (`+0.0 != -0.0`, distinct NaN payloads diverge) -> "
                        "canonicalize or compare integer keys (or `// MATCH_BITWISE_OK(reason=...)`)"
                    ),
                })

    # SYNC-07: per-TU grid.sync() check (never silenced by unrelated cooperative launch in another file)
    if not tu_has_coop_launch:
        grid_vars = {"grid"}
        for mgv in _GRID_GROUP_VAR_RE.finditer(masked):
            vnm = mgv.group(1) or mgv.group(2)
            if vnm:
                grid_vars.add(vnm)
        grid_sync_re = re.compile(
            r"\b(?:this_grid\s*\(\s*\)\s*\.sync|cooperative_groups::sync|(?:"
            + "|".join(re.escape(v) for v in sorted(grid_vars))
            + r")\s*\.\s*sync)\s*\("
        )
        for mg in grid_sync_re.finditer(masked):
            line_no = masked.count("\n", 0, mg.start()) + 1
            ctx_g = "\n".join(orig_lines[max(0, line_no - 3) : min(len(orig_lines), line_no + 1)])
            if not _COOP_LAUNCH_OK_RE.search(ctx_g):
                counts["sync_hazards"] += 1
                violations.append({
                    "rule": "SYNC-07_GRID_SYNC_WITHOUT_COOP_CHECK",
                    "severity": "MEDIUM",
                    "file": str(f),
                    "line": line_no,
                    "snippet": (
                        f"`{mg.group(0).strip()}` found without `cudaLaunchCooperativeKernel` in `{f.name}` "
                        "(deadlocks on oversubscribed grid; verify co-residency or annotate `// COOP_LAUNCH_OK(reason=...)`)"
                    ),
                })


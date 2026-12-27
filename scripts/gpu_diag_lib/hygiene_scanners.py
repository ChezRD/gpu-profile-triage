"""Static CUDA hygiene scanners: SYNC-01..07, SMEM BC, UNROLL-01..02, dead helpers, TU zoo."""
from __future__ import annotations

import bisect
from collections import deque
import re
from pathlib import Path
from typing import Any

from .cuda_ast import parse_cuda_source, prefetch_cuda_asts

_IDENT_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\b")
_PTX_COMMENT_RE = re.compile(r"//[^\n]*|/\*.*?\*/", re.S)

_INCLUDE_RE = re.compile(r'^\s*#\s*include\s*([<"])([^>"]+)[>"]')
_PP_IF_RE = re.compile(r"^\s*#\s*(?:if|ifdef|ifndef)\b")
_PP_ELIF_ELSE_RE = re.compile(r"^\s*#\s*(?:elif|else)\b")
_PP_ENDIF_RE = re.compile(r"^\s*#\s*endif\b")
_DISTINCT_ROLE_RE = re.compile(r"DISTINCT_KERNEL_ROLE\s*\(\s*reason\s*=\s*([^)]{15,})\)")
_HARDCODED_SPLIT_DEF_RE = re.compile(
    r"(?:^\s*#\s*define\s+([A-Za-z0-9_]*SPLIT[A-Za-z0-9_]*)\s+(\d+)\b"
    r"|\b(?:static\s+)?(?:constexpr|const)\s+(?:int|uint32_t|unsigned)\s+([A-Za-z0-9_]*(?:split|exact_ctas|max_tiles)[A-Za-z0-9_]*)\s*=\s*(?:[^;\n]*\?\s*)?(\d+)\b)",
    re.I,
)
_CAP_NAME_SUFFIX_RE = re.compile(r"(?:_MAX|Max|_CAP|Cap|_LIMIT|Limit|_BUDGET|Budget)$")
_CEIL_DIV_RE = re.compile(r"^\(\s*\d+\s*\+\s*\d+\s*\)\s*/\s*\d+$")
_LAUNCH_MAGIC_OK_RE = re.compile(r"LAUNCH_MAGIC_OK\s*\(\s*reason\s*=\s*[^)]{10,}\)")
_DYNAMIC_LAUNCH_TOK_RE = re.compile(
    r"\b(?:sm_?count|sms|gpu_?profile|policy|makespan|n_?splits|splits|pos_?ptr|m_?ptr|"
    r"blockDim|gridDim|sizeof|kBlock|kThreads|kTile|kWarps|kGQA|kNH|kNKV|ATTN_HD|HIDDEN|VOCAB|"
    r"n_?[a-z0-9_]+|num_[a-z0-9_]+|batch|seq|rows|cols|heads|layers|tiles|chunks|blocks|grid|"
    r"M|N|K|T|B|E|H|D|L|S|n|m|k)\b"
)
_PURE_NUMERIC_EXPR_RE = re.compile(r"^[\s0-9()+\-*/%uUlLxXa-fA-F]+$")
_RUNG_DIR_RE = re.compile(r"/(r\d+[a-z]?_[a-z0-9_]+)/")
_DEAD_HELPER_OK_RE = re.compile(r"(?:DEAD_HELPER_OK|FORWARD_API)\s*\(\s*reason\s*=\s*[^)]{15,}\)")

_SYNC_ASM_OK_RE = re.compile(r"SYNC_ASM_OK\s*\(\s*reason\s*=\s*[^)]{10,}\)")
_SYNC_PDL_OK_RE = re.compile(r"SYNC_PDL_OK\s*\(\s*reason\s*=\s*[^)]{10,}\)")
_SYNC_MASK_OK_RE = re.compile(r"SYNC_MASK_OK\s*\(\s*reason\s*=\s*[^)]{10,}\)")
_SYNC_MBAR_OK_RE = re.compile(r"SYNC_MBAR_LOOP_OK\s*\(\s*reason\s*=\s*[^)]{10,}\)")
_COOP_LAUNCH_OK_RE = re.compile(r"COOP_LAUNCH_OK\s*\(\s*reason\s*=\s*[^)]{10,}\)")
_BAR_SYNC_ALIGNED_OK_RE = re.compile(r"BAR_SYNC_ALIGNED_OK\s*\(\s*reason\s*=\s*[^)]{10,}\)")
_SUBGROUP_MASK_OK_RE = re.compile(r"SUBGROUP_MASK_OK\s*\(\s*reason\s*=\s*[^)]{10,}\)")
_OUTPARAM_ACC_OK_RE = re.compile(r"OUTPARAM_ACC_OK\s*\(\s*reason\s*=\s*[^)]{10,}\)")
_SMEM_SHIFT_OK_RE = re.compile(r"SMEM_SHIFT_OK\s*\(\s*reason\s*=\s*[^)]{10,}\)")
_PTX_BAR_SYNC_NAMED_RE = re.compile(r"\bbar(?:\.cta)?\.sync\s+([^,;]+?)\s*,\s*([^;]+?)\s*;")
_SUBGROUP_MASK_SHIFT_DECL_RE = re.compile(
    r"\b(?:uint32_t|unsigned(?:\s+int)?|int|auto)\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*[^;\n]*<<\s*\([^;\n]*\b(?:lane|lane_?id|threadIdx\.x)\b"
)
_SHFL_INLINE_LANE_MASK_RE = re.compile(
    r"\b__shfl(?:_xor|_down|_up)?_sync\s*\(\s*[^,\n]*<<\s*\([^,\n]*\b(?:lane|lane_?id|threadIdx\.x)\b"
)
_NOINLINE_OUTPARAM_2D_RE = re.compile(
    r"\b__noinline__\b[^{;]*\([^)]*(?<!const\s)\b(?:float|int|int32_t|uint32_t|__half|nv_bfloat16)\s+[A-Za-z_][A-Za-z0-9_]*\s*\[\s*[^\]]+\]\s*\[\s*[^\]]+\]",
    re.S,
)
_STATIC_SMEM_DECL_RE = re.compile(r"(?<!extern\s)\b__shared__\s+(?:volatile\s+)?(?!extern\b)[A-Za-z_]")
_EXTERN_SMEM_DECL_RE = re.compile(r"\bextern\s+__shared__\s+([^;\n]+);")
_ALIGN_32PLUS_RE = re.compile(r"\b(?:__align__|alignas)\s*\(\s*(32|64|128|256)\s*\)")
_PDL_WAIT_RE = re.compile(r"\b(?:griddepcontrol\.wait|cudaGridDependencySynchronize)\b")
_PTX_ST_REL_RE = re.compile(r"\bst\.release\.(?:gpu|sys)\b")
_PTX_LD_RELX_RE = re.compile(r"\bld\.relaxed\.(?:gpu|sys)\b")
_ASM_OUT_CONSTRAINT_RE = re.compile(r'"([^"]*)"')
_PTX_DST_OPERAND_RE = re.compile(r"^\s*(?:@!?%\w+\s+)?[a-z][a-z0-9_.]*\s+(?:\{([^}]*)\}|(%\d+))\s*,", re.I)
_PTX_OPERAND_IDX_RE = re.compile(r"%(\d+)\b")
_PTX_SYNC_INSN_RE = re.compile(
    r"\b(?:bar(?:\.cta)?\.(?:sync|arrive|red)|barrier(?:\.(?:cta|cluster))?\.(?:sync|arrive)"
    r"|bar\.warp\.sync|cp\.async\.(?:wait_group|wait_all|bulk\.\w+)|mbarrier\.\w+"
    r"|wgmma\.(?:fence|wait_group)|tcgen05\.\w+|elect\.sync"
    r"|fence\.(?:proxy|mbarrier_init|sc|acq_rel)|membar\.\w+)\b"
)
_PTX_NAMED_BAR_LIT_RE = re.compile(
    r"\b(?:bar|barrier(?:\.cta)?)\.(sync|arrive)(?:\.aligned)?\s+(\d+)\s*,\s*(\d+)\s*;"
)
_LEGACY_WARP_OP_RE = re.compile(
    r"(?<![A-Za-z0-9_.>:])__(?:shfl|shfl_up|shfl_down|shfl_xor|ballot|any|all)\s*\("
)
_ACTIVEMASK_COLLECTIVE_RE = re.compile(
    r"\b(?:__shfl(?:_up|_down|_xor)?_sync|__ballot_sync|__any_sync|__all_sync"
    r"|__match_(?:any|all)_sync|__reduce_(?:add|min|max|and|or|xor)_sync|__syncwarp)"
    r"\s*\(\s*__activemask\s*\(\s*\)"
)
_MBAR_TRY_WAIT_RE = re.compile(r"\bmbarrier\.try_wait\b|\bptx::mbarrier_try_wait(?:_parity)?\b")
_VOLATILE_VAR_DECL_RE = re.compile(
    r"\bvolatile\s+(?:const\s+)?[A-Za-z_][A-Za-z0-9_:<>\s]*\*+\s*(?:(?:__restrict__|__restrict|restrict|const|volatile)\s+)*([A-Za-z_][A-Za-z0-9_]*)\b"
)
_GRID_SYNC_CALL_RE = re.compile(
    r"\b(?:this_grid\s*\(\s*\)\s*\.sync|grid\.sync|cooperative_groups::sync)\s*\("
)
_GRID_GROUP_VAR_RE = re.compile(
    r"\b(?:(?:[A-Za-z_][A-Za-z0-9_]*::)*grid_group\s+([A-Za-z_][A-Za-z0-9_]*)\b"
    r"|(?:const\s+)?auto\s*&?\s*([A-Za-z_][A-Za-z0-9_]*)\s*"
    r"(?:=\s*(?:[A-Za-z_][A-Za-z0-9_]*::)*this_grid\s*\(\s*\)"
    r"|\{\s*(?:[A-Za-z_][A-Za-z0-9_]*::)*this_grid\s*\(\s*\)\s*\}"
    r"|\(\s*(?:[A-Za-z_][A-Za-z0-9_]*::)*this_grid\s*\(\s*\)\s*\)))"
)


def _scan_sync_hazards(
    files: list[Path],
    violations: list[dict[str, Any]],
    counts: dict[str, int],
) -> None:
    """Tier 1 static CUDA synchronization guards (SYNC-01..03, 05..07; named-bar ID/mult/NBD delegated to ptxas/faial-nbd/synccheck)."""
    texts = [f.read_bytes().decode("utf-8", errors="replace") for f in files]
    prefetch_cuda_asts(texts)
    for f, txt in zip(files, texts, strict=True):
        orig_lines = txt.splitlines()
        parsed = parse_cuda_source(txt)
        masked = parsed.masked_no_str
        masked_lines = masked.splitlines()
        tu_has_coop_launch = ("cudaLaunchCooperativeKernel" in masked or "cuLaunchCooperativeKernel" in masked)

        # SYNC-01, SYNC-04 (>1024 CTA overflow only — ptxas rejects ID>15 and cnt%32!=0), SYNC-05, SYNC-08, SYNC-09, & SYNC-06 relaxed poll
        tu_has_st_release = any(
            not bool(a.get("is_cpp_api")) and bool(_PTX_ST_REL_RE.search(str(a.get("template") or "")))
            for a in parsed.asms
        )
        for asm_node in parsed.asms:
            raw_tpl = str(asm_node.get("template") or "")
            tpl_str = _PTX_COMMENT_RE.sub(" ", raw_tpl) if raw_tpl else ""
            if not tpl_str.strip():
                continue
            line_no = int(asm_node["line"])
            ctx_lines = "\n".join(orig_lines[max(0, line_no - 3) : min(len(orig_lines), line_no + 2)])
            is_cpp_api = bool(asm_node.get("is_cpp_api"))

            # SYNC-01: inline PTX sync/barrier/fence/mbarrier MUST have both `volatile` AND `"memory"` clobber
            if not is_cpp_api:
                m_sync = _PTX_SYNC_INSN_RE.search(tpl_str)
                if m_sync and not _SYNC_ASM_OK_RE.search(ctx_lines):
                    has_volatile = bool(asm_node.get("is_volatile"))
                    has_mem_clobber = bool(re.search(r'"memory"', str(asm_node.get("clobbers") or "")))
                    if not has_volatile or not has_mem_clobber:
                        missing = []
                        if not has_volatile:
                            missing.append("`volatile`")
                        if not has_mem_clobber:
                            missing.append('`"memory"` clobber (`::: "memory"`)')
                        counts["sync_hazards"] += 1
                        violations.append({
                            "rule": "SYNC-01_INLINE_PTX_NO_VOLATILE_OR_MEM_CLOBBER",
                            "severity": "HIGH",
                            "file": str(f),
                            "line": line_no,
                            "snippet": (
                                f"Inline PTX `{m_sync.group(0)}` missing {' and '.join(missing)} "
                                "(compiler may reorder STS/LDS/LDG/STG across barrier)"
                            ),
                        })

                # SYNC-04 (>1024 participant overflow — ptxas does not reject 2048!)
                for mb in _PTX_NAMED_BAR_LIT_RE.finditer(tpl_str):
                    bkind = mb.group(1).lower()
                    bid = int(mb.group(2))
                    bcnt = int(mb.group(3))
                    if bcnt > 1024:
                        counts["sync_hazards"] += 1
                        violations.append({
                            "rule": "SYNC-04_NAMED_BAR_COUNT_EXCEEDS_CTA",
                            "severity": "HIGH",
                            "file": str(f),
                            "line": line_no,
                            "snippet": f"Named barrier `bar.{bkind} {bid}, {bcnt}` exceeds max 1024 threads/CTA (deadlocks silently; ptxas accepts >1024)",
                        })

                # SYNC-08: multi-instruction inline PTX writing an output operand before later instructions read inputs without '&' early-clobber
                out_raw = str(asm_node.get("outputs") or "")
                in_raw = str(asm_node.get("inputs") or "")
                if out_raw and in_raw and not _SYNC_ASM_OK_RE.search(ctx_lines):
                    out_constraints = _ASM_OUT_CONSTRAINT_RE.findall(out_raw)
                    in_constraints = _ASM_OUT_CONSTRAINT_RE.findall(in_raw)
                    n_outs = len(out_constraints)
                    n_ins = len(in_constraints)
                    # Split PTX statements cleanly (strip labels/directives)
                    stmts = [
                        st.strip() for st in tpl_str.split(";")
                        if st.strip() and not st.strip().startswith(".") and not st.strip().endswith(":")
                    ]
                    if len(stmts) >= 2 and n_outs > 0 and n_ins > 0:
                        in_indices = set(range(n_outs, n_outs + n_ins))
                        for o_idx, o_con in enumerate(out_constraints):
                            if "&" in o_con or ("=" not in o_con and "+" not in o_con):
                                continue
                            first_write: int | None = None
                            last_in_read: int | None = None
                            for s_i, st in enumerate(stmts):
                                m_dst = _PTX_DST_OPERAND_RE.match(st)
                                if m_dst:
                                    dst_txt = m_dst.group(1) or m_dst.group(2) or ""
                                    dst_ids = {int(x) for x in _PTX_OPERAND_IDX_RE.findall(dst_txt)}
                                    if o_idx in dst_ids and first_write is None:
                                        first_write = s_i
                                    rhs_txt = st[m_dst.end():]
                                    rhs_ids = {int(x) for x in _PTX_OPERAND_IDX_RE.findall(rhs_txt)}
                                    if rhs_ids & in_indices:
                                        last_in_read = s_i
                                else:
                                    all_ids = {int(x) for x in _PTX_OPERAND_IDX_RE.findall(st)}
                                    if all_ids & in_indices:
                                        last_in_read = s_i
                            if first_write is not None and last_in_read is not None and first_write < last_in_read:
                                counts["sync_hazards"] += 1
                                violations.append({
                                    "rule": "SYNC-08_INLINE_PTX_MISSING_EARLY_CLOBBER",
                                    "severity": "HIGH",
                                    "file": str(f),
                                    "line": line_no,
                                    "snippet": (
                                        f"Multi-instruction inline PTX writes `%{o_idx}` (`\"{o_con}\"`) before later read of input operands "
                                        "(silent register-aliasing corruption when inputs alias output -> use fresh `\"=&r\"` early-clobber)"
                                    ),
                                })
                                break

                # SYNC-06 extension: st.release.{gpu,sys} paired with ld.relaxed.{gpu,sys} inside spin loop without acquire fence
                if tu_has_st_release and bool(asm_node.get("in_loop")) and _PTX_LD_RELX_RE.search(tpl_str):
                    win_r = "\n".join(masked_lines[max(0, line_no - 6) : min(len(masked_lines), line_no + 8)])
                    if not re.search(r"ld\.acquire|fence\.acq_rel|__threadfence|cuda::atomic", win_r):
                        counts["sync_hazards"] += 1
                        violations.append({
                            "rule": "SYNC-06_RELAXED_SPIN_POLL",
                            "severity": "MEDIUM",
                            "file": str(f),
                            "line": line_no,
                            "snippet": (
                                "`ld.relaxed.{gpu,sys}` spin-poll paired with `st.release` lacks acquire ordering -> "
                                "use `ld.acquire.gpu` / `ld.acquire.sys` (or post-loop `fence.acq_rel`)"
                            ),
                        })

            # SYNC-09: sm_90+ PDL griddepcontrol.wait inside __global__ with const __restrict__ parameters (ptxas deletes ACQBULK!)
            if _PDL_WAIT_RE.search(tpl_str) and not _SYNC_PDL_OK_RE.search(ctx_lines):
                enclosing_g = next(
                    (g for g in parsed.globals if int(g["line"]) <= line_no <= int(g["end_line"])),
                    None,
                )
                cr_params = list((enclosing_g or {}).get("const_restrict_params") or [])
                if enclosing_g is not None and cr_params:
                    counts["sync_hazards"] += 1
                    violations.append({
                        "rule": "SYNC-09_PDL_CONST_RESTRICT_ACQBULK_ELISION",
                        "severity": "HIGH",
                        "file": str(f),
                        "line": line_no,
                        "snippet": (
                            f"`{enclosing_g['name']}` uses `griddepcontrol.wait` with `const __restrict__` param(s) "
                            f"`{', '.join(cr_params[:4])}` -> ptxas 13+ emits `LDG.E.CONSTANT` and may hoist/delete `ACQBULK`; "
                            "keep dependent inputs non-const (`T*`) across `griddepcontrol.wait`"
                        ),
                    })

            # SYNC-10: inline PTX `bar.sync id, count` (= barrier.sync.aligned -> deadlocks on divergent entry under sm_70+ ITS!)
            if not is_cpp_api and _PTX_BAR_SYNC_NAMED_RE.search(tpl_str) and not _BAR_SYNC_ALIGNED_OK_RE.search(ctx_lines):
                counts["sync_hazards"] += 1
                violations.append({
                    "rule": "SYNC-10_BAR_SYNC_ALIGNED_HAZARD",
                    "severity": "MEDIUM",
                    "file": str(f),
                    "line": line_no,
                    "snippet": (
                        "Named `bar.sync id, count` aliases `barrier.sync.aligned` and deadlocks if warp lanes arrive "
                        "from divergent branches -> use unaligned `barrier.sync id, count;` (or `__syncwarp()` before `bar.sync` / `// BAR_SYNC_ALIGNED_OK(reason=...)`)"
                    ),
                })

            # SYNC-05: mbarrier.try_wait / ptx::mbarrier_try_wait[_parity] without retry loop (PTX backward bra OR AST loop)
            if _MBAR_TRY_WAIT_RE.search(tpl_str) and not _SYNC_MBAR_OK_RE.search(ctx_lines):
                has_ptx_loop = False
                if not is_cpp_api:
                    for mlbl in re.finditer(r"([A-Za-z_$%][A-Za-z0-9_$]*)\s*:", tpl_str):
                        lbl = mlbl.group(1)
                        if re.search(rf"\bbra\b[^;]*\b{re.escape(lbl)}\b", tpl_str[mlbl.end():]):
                            has_ptx_loop = True
                            break
                if not has_ptx_loop and not bool(asm_node.get("in_loop")):
                    counts["sync_hazards"] += 1
                    violations.append({
                        "rule": "SYNC-05_MBARRIER_TRY_WAIT_NO_LOOP",
                        "severity": "HIGH",
                        "file": str(f),
                        "line": line_no,
                        "snippet": "`mbarrier.try_wait` without retry loop (PTX allows spurious timeout wakeups; wrap in `while` or `@!%p bra` loop)",
                    })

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

        # SPILL-01: `__device__ __noinline__` helper taking mutable 2D accumulator array out-param (forces local stack STL/LDL spills)
        for h in parsed.helpers:
            if h.get("kind") == "fwd_decl":
                continue
            h_hdr = masked[int(h["def_start"]) : int(h["body_start"])]
            if _NOINLINE_OUTPARAM_2D_RE.search(h_hdr):
                ln_no = int(h["line"])
                ctx_h = "\n".join(orig_lines[max(0, ln_no - 3) : min(len(orig_lines), ln_no + 2)])
                if not _OUTPARAM_ACC_OK_RE.search(ctx_h):
                    counts["sync_hazards"] += 1
                    violations.append({
                        "rule": "SPILL-01_NOINLINE_OUTPARAM_ACC_ARRAY",
                        "severity": "MEDIUM",
                        "file": str(f),
                        "line": ln_no,
                        "snippet": (
                            f"`__noinline__` helper `{h['name']}` mutates a 2D array out-param (forces `STL`/`LDL` local stack spills) -> "
                            "return a value `struct` (or mark `__forceinline__` / `// OUTPARAM_ACC_OK(reason=...)`)"
                        ),
                    })

        # SMEM-01: `__global__` mixing static `__shared__` and `extern __shared__` without >=32B align or `__cvta_generic_to_shared` shift
        for g in parsed.globals:
            g_start = max(0, int(g["line"]) - 1)
            g_end = min(len(masked_lines), int(g["end_line"]))
            g_body = "\n".join(masked_lines[g_start:g_end])
            m_ext = _EXTERN_SMEM_DECL_RE.search(g_body)
            if m_ext and _STATIC_SMEM_DECL_RE.search(g_body):
                ext_decl = m_ext.group(1)
                if not _ALIGN_32PLUS_RE.search(ext_decl) and "__cvta_generic_to_shared" not in g_body:
                    g_orig = "\n".join(orig_lines[g_start:g_end])
                    if not _SMEM_SHIFT_OK_RE.search(g_orig):
                        ln_no = g_start + g_body[: m_ext.start()].count("\n") + 1
                        counts["sync_hazards"] += 1
                        violations.append({
                            "rule": "SMEM-01_STATIC_AND_EXTERN_SMEM_MISALIGN",
                            "severity": "MEDIUM",
                            "file": str(f),
                            "line": ln_no,
                            "snippet": (
                                f"`{g['name']}` mixes static `__shared__` with `extern __shared__` without `>=32B` alignment or "
                                "`smem_shift` (`__cvta_generic_to_shared`) -> can silently shift dynamic SMEM `+16B` off 32B lines "
                                "(use `__align__(128)`, fold static scalars into dynamic struct, or apply `smem_shift`)"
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


def _scan_dead_helpers(
    files: list[Path],
    violations: list[dict[str, Any]],
    counts: dict[str, int],
) -> dict[str, Any]:
    """C++/CUDA deadwood analogue: find unused `__device__`/`__forceinline__`/`inline`/`static` helpers via fixed-point reachability."""
    masked_files: list[str] = []
    helpers: list[dict[str, Any]] = []
    # Per-file sorted list of (span_start, span_end, kind, helper_name) for own-header/body/fwd-decl classification
    file_spans: list[list[tuple[int, int, str, str]]] = []

    texts = [f.read_bytes().decode("utf-8", errors="replace") for f in files]
    prefetch_cuda_asts(texts)
    for fi, (f, txt) in enumerate(zip(files, texts, strict=True)):
        orig_lines = txt.splitlines()
        parsed = parse_cuda_source(txt)
        masked_files.append(parsed.masked_no_str)
        spans: list[tuple[int, int, str, str]] = []
        file_spans.append(spans)
        for h in parsed.helpers:
            sname = h["name"]
            if h["kind"] == "fwd_decl":
                spans.append((int(h["name_start"]), int(h["name_end"]), "fwd_decl", sname))
                continue
            line_no = int(h["line"])
            ctx = "\n".join(orig_lines[max(0, line_no - 4) : min(len(orig_lines), line_no + 1)])
            if not _DEAD_HELPER_OK_RE.search(ctx):
                helpers.append({
                    "file_idx": fi,
                    "file": str(f),
                    "name": sname,
                    "line": line_no,
                    "def_start": int(h["def_start"]),
                    "body_start": int(h["body_start"]),
                    "body_end": int(h["body_end"]),
                })
                spans.append((int(h["def_start"]), int(h["body_start"]), "header", sname))
                spans.append((int(h["body_start"]), int(h["body_end"]), "body", sname))

    helper_names = {h["name"] for h in helpers}
    if not helper_names:
        return {"total_helpers_scanned": 0, "dead_count": 0, "dead_helpers": []}

    # Build call/reference graph across all scanned files (using full `masked` incl. macro bodies!)
    live_roots: set[str] = set()
    edges: dict[str, set[str]] = {}

    for fi, masked in enumerate(masked_files):
        spans = sorted(file_spans[fi], key=lambda x: x[0])
        starts = [s[0] for s in spans]
        for m in _IDENT_RE.finditer(masked):
            tok = m.group(0)
            if tok not in helper_names:
                continue
            pos = m.start()
            # Locate enclosing span via binary search
            idx = bisect.bisect_right(starts, pos) - 1
            owner_kind: str | None = None
            owner_name: str | None = None
            if idx >= 0:
                sp_s, sp_e, sp_k, sp_n = spans[idx]
                if sp_s <= pos < sp_e:
                    owner_kind = sp_k
                    owner_name = sp_n
            if owner_kind == "fwd_decl" and owner_name == tok:
                continue
            if owner_kind in ("header", "body") and owner_name is not None:
                if owner_name == tok:
                    # Own name in signature or self-recursion does NOT keep it alive
                    continue
                edges.setdefault(owner_name, set()).add(tok)
            else:
                live_roots.add(tok)

    # Fixed-point BFS reachability from live roots (true deadwood transitive pruning)
    live: set[str] = set(live_roots)
    q: deque[str] = deque(live_roots)
    while q:
        u = q.popleft()
        for v in edges.get(u, ()):
            if v not in live:
                live.add(v)
                q.append(v)

    dead_list: list[dict[str, Any]] = []
    for h in helpers:
        if h["name"] not in live:
            dead_list.append({
                "name": h["name"],
                "file": h["file"],
                "line": h["line"],
            })
            counts["dead_helper_count"] += 1
            violations.append({
                "rule": "DEAD_DEVICE_HELPER",
                "severity": "HIGH",
                "file": h["file"],
                "line": h["line"],
                "snippet": (
                    f"Unused __device__/inline/static helper `{h['name']}` (0 live callers across scanned TUs) -> "
                    "delete dead helper or wire it into an active kernel/callsite"
                ),
            })

    return {
        "total_helpers_scanned": len(helpers),
        "dead_count": len(dead_list),
        "dead_helpers": dead_list,
    }


def _kernel_op_subfamily(name: str) -> str | None:
    """Group overlapping __global__ kernel names into canonical op sub-families for zoo detection."""
    s = name.lower()
    if re.search(r"split_?kv.*reduce|reduce.*split_?kv", s):
        return "attn_splitkv_reduce"
    if re.search(r"attn.*decode|decode.*attn", s) and not re.search(r"split_?kv|reduce|merge", s):
        return "attn_decode"
    if re.search(r"attn.*verify|verify.*attn", s) and not re.search(r"split_?kv|reduce|merge", s):
        return "attn_verify"
    if re.search(r"attn.*split_?kv|split_?kv.*attn", s) and not re.search(r"reduce|merge", s):
        return "attn_splitkv_stage1"
    if re.search(r"attn.*merge|merge.*attn", s):
        return "attn_splitkv_merge"
    if re.search(r"kv.*score|score.*kv_pages", s):
        return "kv_score"
    if re.search(r"kv.*select|select.*kv_pages", s):
        return "kv_select"
    if re.search(r"flash_attn.*imma|imma.*flash_attn", s):
        return "attn_flash_imma"
    if re.search(r"lm_head.*argmax|unembed.*argmax", s):
        return "lm_head_argmax"
    return None


def _scan_tu_zoo_and_contracts(
    files: list[Path],
    violations: list[dict[str, Any]],
    counts: dict[str, int],
) -> None:
    """Check (1) duplicate #includes per TU, (2) parallel duplicate kernel families, (3) hardcoded split/launch magic."""
    kernel_families: dict[tuple[str, str], list[dict[str, Any]]] = {}

    texts = [f.read_bytes().decode("utf-8", errors="replace") for f in files]
    prefetch_cuda_asts(texts)
    for f, txt in zip(files, texts, strict=True):
        parsed = parse_cuda_source(txt)
        clean_txt = parsed.masked_comments_only
        lines = clean_txt.splitlines()
        orig_lines = txt.splitlines()
        p_norm = str(f).replace("\\", "/")
        rung_m = _RUNG_DIR_RE.search(p_norm)
        rung_tag = rung_m.group(1) if rung_m else ""

        # 1) Duplicate #includes within the same TU & preprocessor branch path
        branch_stack: list[int] = []
        branch_id_counter = 0
        seen_includes: dict[tuple[str, tuple[int, ...]], int] = {}
        for idx, ln in enumerate(lines, 1):
            stripped = ln.strip()
            if stripped.startswith("//"):
                continue
            if _PP_IF_RE.match(ln):
                branch_id_counter += 1
                branch_stack.append(branch_id_counter)
                continue
            if _PP_ELIF_ELSE_RE.match(ln):
                if branch_stack:
                    branch_id_counter += 1
                    branch_stack[-1] = branch_id_counter
                continue
            if _PP_ENDIF_RE.match(ln):
                if branch_stack:
                    branch_stack.pop()
                continue
            m_inc = _INCLUDE_RE.match(ln)
            if m_inc:
                inc_path = m_inc.group(2).strip()
                if inc_path.endswith((".def", ".inc", ".x", ".inl")):
                    continue
                hdr = inc_path
                # Check if already included at current branch path OR any ancestor prefix (always-active outer scope)
                dup_line: int | None = None
                for k_len in range(len(branch_stack), -1, -1):
                    prev = seen_includes.get((hdr, tuple(branch_stack[:k_len])))
                    if prev is not None:
                        dup_line = prev
                        break
                if dup_line is not None:
                    counts["duplicate_includes"] += 1
                    violations.append({
                        "rule": "DUPLICATE_INCLUDE",
                        "severity": "HIGH",
                        "file": str(f),
                        "line": idx,
                        "snippet": f"Duplicate #include `{m_inc.group(2)}` (first included at line {dup_line})",
                    })
                else:
                    seen_includes[(hdr, tuple(branch_stack))] = idx

        # 2) Hardcoded split/tile constants & hardcoded non-pow2/division magic grid literals in `<<<grid, block>>>`
        for idx, ln in enumerate(lines, 1):
            orig_ln = orig_lines[idx - 1] if idx - 1 < len(orig_lines) else ""
            if _LAUNCH_MAGIC_OK_RE.search(orig_ln):
                continue
            m_sp = _HARDCODED_SPLIT_DEF_RE.search(ln)
            if m_sp:
                sp_name = m_sp.group(1) or m_sp.group(3) or ""
                sp_val = int(m_sp.group(2) or m_sp.group(4) or "0")
                ctx_win = "\n".join(orig_lines[max(0, idx - 3) : min(len(orig_lines), idx + 2)]).lower()
                is_cap_name = bool(_CAP_NAME_SUFFIX_RE.search(sp_name))
                is_non_pow2_or_split = ("split" in sp_name.lower()) or (sp_val >= 64 and (sp_val & (sp_val - 1)) != 0)
                if (
                    sp_val >= 2
                    and not is_cap_name
                    and is_non_pow2_or_split
                    and not re.search(r"makespan|gpu_?profile|policy|sm_?count|workspace", ctx_win)
                ):
                    counts["hardcoded_launch_magic"] += 1
                    violations.append({
                        "rule": "HARDCODED_LAUNCH_MAGIC",
                        "severity": "HIGH",
                        "file": str(f),
                        "line": idx,
                        "snippet": f"Hardcoded split/tile constant `{sp_name}={sp_val}` without runtime GPU profile/makespan policy -> compute dynamically from runtime sequence length & sm_count",
                    })
        for launch in parsed.launches:
            lno = int(launch["line"])
            orig_ln = orig_lines[lno - 1] if 0 <= lno - 1 < len(orig_lines) else ""
            if _LAUNCH_MAGIC_OK_RE.search(orig_ln):
                continue
            grid_expr = str(launch["grid"])
            for dim_e in launch.get("grid_dims") or []:
                de = str(dim_e).strip()
                if not de or _DYNAMIC_LAUNCH_TOK_RE.search(de) or _CEIL_DIV_RE.fullmatch(de):
                    continue
                if _PURE_NUMERIC_EXPR_RE.fullmatch(de):
                    nums = [int(x.rstrip("uUlL"), 0) for x in re.findall(r"\b(?:0[xX][0-9a-fA-F]+|\d+)[uUlL]*\b", de)]
                    has_magic_div = ("/" in de and any(n >= 64 for n in nums))
                    has_non_pow2_magic = any(n >= 24 and (n & (n - 1)) != 0 for n in nums)
                    if has_magic_div or has_non_pow2_magic:
                        counts["hardcoded_launch_magic"] += 1
                        violations.append({
                            "rule": "HARDCODED_LAUNCH_MAGIC",
                            "severity": "HIGH",
                            "file": str(f),
                            "line": lno,
                            "snippet": f"Hardcoded magic grid `{grid_expr}` in `<<<...>>>` with no link to runtime GPU profile/shape",
                        })
                        break

        # 3) Collect `__global__` kernels for parallel/duplicate kernel family zoo check
        for g in parsed.globals:
            kname = g["name"]
            subfam = _kernel_op_subfamily(kname)
            if not subfam:
                continue
            line_no = int(g["line"])
            header_ctx = "\n".join(orig_lines[max(0, line_no - 4) : min(len(orig_lines), line_no + 1)])
            if _DISTINCT_ROLE_RE.search(header_ctx):
                continue
            kernel_families.setdefault((subfam, rung_tag), []).append({
                "name": kname,
                "file": str(f),
                "line": line_no,
            })

    for (subfam, _rung), ents in sorted(kernel_families.items()):
        uniq_names = list(dict.fromkeys(e["name"] for e in ents))
        if len(uniq_names) >= 2:
            primary = ents[0]
            for dup in ents[1:]:
                if dup["name"] == primary["name"]:
                    continue
                counts["duplicate_kernel_families"] += 1
                violations.append({
                    "rule": "DUPLICATE_KERNEL_FAMILY",
                    "severity": "HIGH",
                    "file": dup["file"],
                    "line": dup["line"],
                    "snippet": (
                        f"Parallel kernel zoo in family `{subfam}`: `{dup['name']}` duplicates `{primary['name']}` "
                        f"({Path(primary['file']).name}:{primary['line']}) -> unify into one shared template "
                        "(or annotate `// DISTINCT_KERNEL_ROLE(reason=...)` if strictly non-overlapping)"
                    ),
                })


_NAMING_OK_RE = re.compile(r"NAMING_SCHEME_OK\s*\(\s*reason\s*=\s*[^)]{5,}\)")
_SNAKE_CASE_STEM_RE = re.compile(r"^[a-z][a-z0-9_]*$")
_RUNG_FILE_STEM_RE = re.compile(r"^(?:r\d+[a-z]?_[a-z0-9_]+|arch_[a-z0-9_]+)$")
_GENERIC_FILE_STEM_RE = re.compile(r"^(?:kernels?|misc|utils?\d*|helpers?\d*|common_kernels?|tmp[a-z0-9_]*|foo[a-z0-9_]*|bar[a-z0-9_]*)$")
_HARNESS_FILE_STEM_RE = re.compile(r"^(?:test|bench|probe|check|main)(?:_|$)")
_HARNESS_DIR_NAMES = frozenset({"test", "tests", "bench", "benches", "benchmarks", "examples"})
_HARNESS_KERNEL_PREFIX_RE = re.compile(r"^k_(?:test|bench|stress|probe|check|dummy|mock|verify|parity)_")
_RUNG_STEM_PREFIX_RE = re.compile(r"^(r\d+[a-z]?)_")
_WORKFLOW_JARGON_IDENT_RE = re.compile(
    r"(?:^|_)(?:"
    r"plan\d+|p[5-9]|p1[0-9]|phase(?:[4-9]|\d{2,})|stage(?:[5-9]|\d{2,})|task\d+[a-z]?|sprint\d+|ticket\d+|"
    r"wip|kb_?opt(?:imized)?"
    r")(?:_|$)",
    re.I,
)
_WORKFLOW_JARGON_COMMENT_RE = re.compile(
    r"(?<![A-Za-z0-9_-])(?:"
    r"plan\s*[-#]?\s*\d+|"
    r"task\s*[-#]?\s*\d+[a-z]?|"
    r"sprint\s*[-#]?\s*\d+|"
    r"ticket\s*[-#]?\s*\d+|"
    r"stage\s*[-#]?\s*(?:[5-9]|\d{2,})(?!\s*(?:[bB]\b|bytes?\b|bits?\b|elems?\b|int|uint|float|half|warps?\b|ctas?\b|rows?\b|cols?\b|tiles?\b|vecs?\b|words?\b|lanes?\b|kib\b|mib\b|kb\b|mb\b))|"
    r"phase\s*[-#]?\s*(?:[4-9]|\d{2,})\b|"
    r"kb[-_\s]+opt(?:imized|imization)?\b"
    r")",
    re.I,
)
_CANONICAL_OP_TOKEN_RE = re.compile(
    r"(?:^|_)(?:"
    r"attn|attention|kv|sdpa|flash|split_?kv|"
    r"gemm|gemv|syrk|trsm|trmm|blas|imma|hmma|qmma|bmma|dp4a|wgmma|tcgen05|omma|ozaki\d*|matmul|proj|linear|ffn|mlp|"
    r"moe|expert|router|route|"
    r"gdn|ssm|mamba|conv1d|wy|recur|delta|"
    r"epi|epilogue|rmsnorm|layernorm|norm|rope|swiglu|geglu|silu|gelu|softmax|argmax|topk|lm_head|unembed|embed|vocab|logits?|"
    r"chol|cholesky|qr|svd|triu|tril|sym|transpose|permute|"
    r"ldlq|gptq|hessian|fisher|adamw?|sgd|optim|heal|calib|scale|rescale|smooth|clip|clamp|round|cast|cvt|"
    r"graph|while|cond|dispatch|act|fwht|hadamard|splitk|reduce|merge|gather|scatter|sort|scan|prefix|hist|histogram|"
    r"quant|dequant|repack|unpack|pack|bitpack|bitunpack|copy|fill|zero|init|shadow|crc|hash|rng|rand"
    r")(?:_|$)"
)


def _is_harness_path(f: Path) -> bool:
    if _HARNESS_FILE_STEM_RE.match(f.stem.lower()):
        return True
    return any(part.lower() in _HARNESS_DIR_NAMES for part in f.parts[:-1])


def _extract_comment_spans(txt: str) -> list[tuple[int, str]]:
    """Return `(line_no, comment_text)` tuples for all `//` and `/* ... */` comments."""
    spans: list[tuple[int, str]] = []
    i = 0
    n = len(txt)
    line_no = 1
    while i < n:
        ch = txt[i]
        if ch == "\n":
            line_no += 1
            i += 1
        elif ch in ('"', "'"):
            q = ch
            i += 1
            while i < n:
                if txt[i] == "\\" and i + 1 < n:
                    if txt[i + 1] == "\n":
                        line_no += 1
                    i += 2
                    continue
                if txt[i] == "\n":
                    line_no += 1
                if txt[i] == q:
                    i += 1
                    break
                i += 1
        elif ch == "/" and i + 1 < n and txt[i + 1] == "/":
            start_ln = line_no
            j = txt.find("\n", i + 2)
            if j == -1:
                j = n
            spans.append((start_ln, txt[i + 2 : j]))
            i = j
        elif ch == "/" and i + 1 < n and txt[i + 1] == "*":
            start_ln = line_no
            j = txt.find("*/", i + 2)
            if j == -1:
                j = n
            seg = txt[i + 2 : j]
            spans.append((start_ln, seg))
            line_no += seg.count("\n")
            i = j + 2 if j < n else n
        else:
            i += 1
    return spans


def _scan_naming_recommendations(files: list[Path]) -> list[dict[str, Any]]:
    """Advisory-only rung, op-domain & workflow-jargon naming scanner (NEVER blocks hygiene/strict).

    Recommended portable scheme (keeps `gpu_diag.py` op/KB matchers deterministic):
      - Dirs: `arch/` (`arch_common.cuh`, `arch_ops.cuh`, `r<N>[a-z]?_<arch>_ops.cuh`),
              `rungs/` (`r<N>[a-z]?_<arch>.cu`), and op dirs (`attn/`, `gemm/`, `ssm/`, `epilogue/`, `gather/`, `core/`).
      - Kernels: `k_[<rung>_]<op_domain>_<mechanism_or_stage>[_<variant>]` (lowercase snake_case).
      - Zero plan/phase/stage/task/agent workflow jargon (`plan8`, `p8_`, `Task 0a`, `KB-optimized`) in paths, symbols, or comments.
    Agents MUST ask the user before renaming existing files or kernels.
    """
    recs: list[dict[str, Any]] = []
    seen_jargon_dirs: set[Path] = set()
    for f in files:
        if f.suffix not in (".cu", ".cuh"):
            continue
        txt = f.read_bytes().decode("utf-8", errors="replace")
        orig_lines = txt.splitlines()
        stem = f.stem
        parent_name = f.parent.name.lower()
        is_harness = _is_harness_path(f)
        first_code_idx = next(
            (i for i, ln in enumerate(orig_lines) if ln.strip() and not ln.strip().startswith(("//", "/*", "*", "#pragma", "#include"))),
            len(orig_lines),
        )
        file_opt_out = bool(_NAMING_OK_RE.search("\n".join(orig_lines[:first_code_idx])))

        # NAMING-04 (dir / filename): catch plan/phase/stage/task/wip jargon even in test/bench files
        if not file_opt_out:
            if f.parent not in seen_jargon_dirs:
                dm = _WORKFLOW_JARGON_IDENT_RE.search(parent_name)
                if dm:
                    seen_jargon_dirs.add(f.parent)
                    tok = dm.group(0).strip("_")
                    recs.append({
                        "rule": "NAMING-04_WORKFLOW_JARGON",
                        "severity": "ADVISORY",
                        "file": str(f.parent),
                        "line": 1,
                        "symbol": f.parent.name,
                        "snippet": (
                            f"Directory `{f.parent.name}/` contains plan/workflow token `{tok}` — "
                            "name directories by domain/architecture (ask user before renaming)."
                        ),
                    })
            fm = _WORKFLOW_JARGON_IDENT_RE.search(stem.lower())
            if fm:
                tok = fm.group(0).strip("_")
                recs.append({
                    "rule": "NAMING-04_WORKFLOW_JARGON",
                    "severity": "ADVISORY",
                    "file": str(f),
                    "line": 1,
                    "symbol": f.name,
                    "snippet": (
                        f"File `{f.name}` contains plan/workflow token `{tok}` — "
                        "name files by algorithm/domain, not plan/phase/task (ask user before renaming)."
                    ),
                })

            # NAMING-04 (comments): summarize workflow/plan/task/KB-optimized jargon once per file
            c_hits: list[tuple[int, str]] = []
            for cln, ctxt in _extract_comment_spans(txt):
                for cm in _WORKFLOW_JARGON_COMMENT_RE.finditer(ctxt):
                    c_hits.append((cln, cm.group(0).strip()))
            if c_hits:
                uniq_toks = list(dict.fromkeys(tok for _, tok in c_hits))[:4]
                uniq_lns = list(dict.fromkeys(ln for ln, _ in c_hits))[:4]
                tok_s = ", ".join(f"`{t}`" for t in uniq_toks)
                ln_s = ", ".join(f"L{ln}" for ln in uniq_lns)
                more = f" (+{len(c_hits) - len(uniq_lns)} more)" if len(c_hits) > len(uniq_lns) else ""
                recs.append({
                    "rule": "NAMING-04_WORKFLOW_JARGON_COMMENT",
                    "severity": "ADVISORY",
                    "file": str(f),
                    "line": c_hits[0][0],
                    "symbol": uniq_toks[0],
                    "snippet": (
                        f"Comments contain plan/task jargon ({tok_s} at {ln_s}{more}) — "
                        "document algorithm/contract instead of plan/task IDs."
                    ),
                })

        # NAMING-01: File stem / rung-directory conventions (skip test/bench harness files or header opt-out)
        if not is_harness and not file_opt_out:
            if not _SNAKE_CASE_STEM_RE.match(stem):
                recs.append({
                    "rule": "NAMING-01_FILE_SCHEME",
                    "severity": "ADVISORY",
                    "file": str(f),
                    "line": 1,
                    "symbol": f.name,
                    "snippet": (
                        f"File `{f.name}` is not lowercase snake_case; use `rungs/r<N>_<arch>.cu` or `<op_domain>/<name>.cuh` "
                        "(ask user before renaming)."
                    ),
                })
            elif _GENERIC_FILE_STEM_RE.match(stem):
                recs.append({
                    "rule": "NAMING-01_FILE_SCHEME",
                    "severity": "ADVISORY",
                    "file": str(f),
                    "line": 1,
                    "symbol": f.name,
                    "snippet": (
                        f"Generic filename `{f.name}`; use domain/rung name (`attn/kv_*.cuh`, `gemm/gemm_*.cuh`, `rungs/r<N>_<arch>.cu`) "
                        "(ask user before renaming)."
                    ),
                })
            elif parent_name in ("rungs", "arch") and not _RUNG_FILE_STEM_RE.match(stem):
                recs.append({
                    "rule": "NAMING-01_RUNG_FILE_SCHEME",
                    "severity": "ADVISORY",
                    "file": str(f),
                    "line": 1,
                    "symbol": f.name,
                    "snippet": (
                        f"File `{parent_name}/{f.name}` deviates from rung naming (`r<N>[a-z]?_<arch>.cu` / `arch_<role>.cuh`) "
                        "(ask user before renaming)."
                    ),
                })

        # NAMING-02, NAMING-03 & NAMING-04: __global__ kernel naming, op-matcher token & workflow jargon
        parsed = parse_cuda_source(txt)
        rung_from_file = None
        if parent_name == "rungs":
            mr = _RUNG_STEM_PREFIX_RE.match(stem)
            if mr:
                rung_from_file = mr.group(1)

        seen_k: set[tuple[str, int]] = set()
        for g in parsed.globals:
            kname = g["name"]
            line_no = int(g["line"])
            if (kname, line_no) in seen_k:
                continue
            seen_k.add((kname, line_no))
            if file_opt_out:
                continue
            ctx = "\n".join(orig_lines[max(0, line_no - 3) : min(len(orig_lines), line_no)])
            if _NAMING_OK_RE.search(ctx):
                continue
            k_low = kname.lower()
            has_k_prefix = kname.startswith("k_") and _SNAKE_CASE_STEM_RE.match(kname)
            if not has_k_prefix:
                suggested_prefix = f"k_{rung_from_file}_" if rung_from_file else "k_"
                recs.append({
                    "rule": "NAMING-02_KERNEL_PREFIX",
                    "severity": "ADVISORY",
                    "file": str(f),
                    "line": line_no,
                    "symbol": kname,
                    "snippet": (
                        f"Kernel `{kname}` deviates from lowercase `{suggested_prefix}<op_domain>_<stage>[_<variant>]` "
                        "(ask user before renaming)."
                    ),
                })
            elif rung_from_file and not kname.startswith(f"k_{rung_from_file}_"):
                recs.append({
                    "rule": "NAMING-02_RUNG_KERNEL_PREFIX",
                    "severity": "ADVISORY",
                    "file": str(f),
                    "line": line_no,
                    "symbol": kname,
                    "snippet": (
                        f"Rung file `rungs/{f.name}` defines `{kname}` without rung prefix `k_{rung_from_file}_` "
                        "(ask user before renaming)."
                    ),
                })
            km_jargon = _WORKFLOW_JARGON_IDENT_RE.search(k_low)
            if km_jargon:
                tok = km_jargon.group(0).strip("_")
                recs.append({
                    "rule": "NAMING-04_WORKFLOW_JARGON",
                    "severity": "ADVISORY",
                    "file": str(f),
                    "line": line_no,
                    "symbol": kname,
                    "snippet": (
                        f"Kernel `{kname}` embeds plan/workflow token `{tok}` — "
                        "name kernels by op/algorithm, not plan/phase/task (ask user before renaming)."
                    ),
                })
            if not is_harness and not _HARNESS_KERNEL_PREFIX_RE.match(k_low) and not _CANONICAL_OP_TOKEN_RE.search(k_low):
                recs.append({
                    "rule": "NAMING-03_OP_MATCHER_TOKEN",
                    "severity": "ADVISORY",
                    "file": str(f),
                    "line": line_no,
                    "symbol": kname,
                    "snippet": (
                        f"Kernel `{kname}` has no recognized op token -> `gpu_diag` KB matchers cannot auto-bind it "
                        "(ask user before renaming)."
                    ),
                })
    return recs



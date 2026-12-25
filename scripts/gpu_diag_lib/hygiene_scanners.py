"""Static CUDA hygiene scanners: SYNC-01..07, SMEM BC, UNROLL-01..02, dead helpers, TU zoo."""
from __future__ import annotations

import bisect
from collections import deque
import re
from pathlib import Path
from typing import Any

from .hygiene_lexer import (
    _IDENT_RE,
    _extract_balanced_paren,
    _has_top_level_assign,
    _mask_cpp_comments_and_strings,
    _mask_cpp_comments_only,
    _parse_candidate_helper_sig,
    _split_asm_sections,
    _split_launch_top_level,
    _strip_block_comments_preserve_lines,
    _strip_leading_template,
    _strip_pp_lines_same_len,
)

_INCLUDE_RE = re.compile(r'^\s*#\s*include\s*([<"])([^>"]+)[>"]')
_PP_IF_RE = re.compile(r"^\s*#\s*(?:if|ifdef|ifndef)\b")
_PP_ELIF_ELSE_RE = re.compile(r"^\s*#\s*(?:elif|else)\b")
_PP_ENDIF_RE = re.compile(r"^\s*#\s*endif\b")
_GLOBAL_KERNEL_DEF_RE = re.compile(
    r"\b__global__\b(?:[^;{}()]*?)\bvoid\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(([^)]*)\)\s*\{",
    re.S,
)
_DISTINCT_ROLE_RE = re.compile(r"DISTINCT_KERNEL_ROLE\s*\(\s*reason\s*=\s*([^)]{15,})\)")
_HARDCODED_SPLIT_DEF_RE = re.compile(
    r"(?:^\s*#\s*define\s+([A-Za-z0-9_]*SPLIT[A-Za-z0-9_]*)\s+(\d+)\b"
    r"|\b(?:static\s+)?(?:constexpr|const)\s+(?:int|uint32_t|unsigned)\s+([A-Za-z0-9_]*(?:split|exact_ctas|max_tiles)[A-Za-z0-9_]*)\s*=\s*(?:[^;\n]*\?\s*)?(\d+)\b)",
    re.I,
)
_CAP_NAME_SUFFIX_RE = re.compile(r"(?:_MAX|Max|_CAP|Cap|_LIMIT|Limit|_BUDGET|Budget)$")
_CEIL_DIV_RE = re.compile(r"^\(\s*\d+\s*\+\s*\d+\s*\)\s*/\s*\d+$")
_LAUNCH_MAGIC_OK_RE = re.compile(r"LAUNCH_MAGIC_OK\s*\(\s*reason\s*=\s*[^)]{10,}\)")
_LAUNCH_CFG_RE = re.compile(r"<<<\s*([^>]+?)\s*>>>")
_DYNAMIC_LAUNCH_TOK_RE = re.compile(
    r"\b(?:sm_?count|sms|live_?gpu|profile|top6|makespan|n_?splits|splits|d_?pos|d_?m_?ptr|"
    r"blockDim|gridDim|sizeof|kBlock|kThreads|kTile|kWarps|kGQA|kNH|kNKV|ATTN_HD|HIDDEN|VOCAB|"
    r"n_?[a-z0-9_]+|num_[a-z0-9_]+|batch|seq|rows|cols|heads|layers|tiles|chunks|blocks|grid|"
    r"M|N|K|T|B|E|H|D|L|S|n|m|k)\b"
)
_PURE_NUMERIC_EXPR_RE = re.compile(r"^[\s0-9()+\-*/%uUlLxXa-fA-F]+$")
_RUNG_DIR_RE = re.compile(r"/(r\d+[a-z]?_[a-z0-9_]+)/")
_DEAD_HELPER_OK_RE = re.compile(r"(?:DEAD_HELPER_OK|FORWARD_API)\s*\(\s*reason\s*=\s*[^)]{15,}\)")

_SMEM_2D_DECL_RE = re.compile(
    r"\b__shared__\b\s*(?:(?:alignas\s*\([^)]*\)|volatile)\s+)*"
    r"(?P<dtype>float4|int4|uint4|double|float2|int2|uint2|int64_t|uint64_t|float|int32_t|uint32_t|int|unsigned|__half|half|__nv_bfloat16|int16_t|uint16_t|short|ue8m7_t|int8_t|uint8_t)\s+"
    r"(?P<name>[A-Za-z_][A-Za-z0-9_]*)\s*\[\s*(?P<d0>\d+)\s*\]\s*\[\s*(?P<d1>\d+)\s*\]\s*;"
)
_SMEM_DTYPE_BYTES: dict[str, int] = {
    "float4": 16, "int4": 16, "uint4": 16,
    "double": 8, "float2": 8, "int2": 8, "uint2": 8, "int64_t": 8, "uint64_t": 8,
    "float": 4, "int32_t": 4, "uint32_t": 4, "int": 4, "unsigned": 4,
    "__half": 2, "half": 2, "__nv_bfloat16": 2, "int16_t": 2, "uint16_t": 2, "short": 2, "ue8m7_t": 2,
    "int8_t": 1, "uint8_t": 1,
}
_SMEM_0BC_OK_RE = re.compile(r"SMEM_0BC_PROVEN\s*\(\s*proof\s*=\s*[^)]{15,}\)")
_LANE_IDX_RE = re.compile(r"\b(?:tid|lane|threadIdx\.x|tx|lx|lt)\b")
_SWIZZLE_HINT_RE = re.compile(r"\^|\bswz\b|swizzle|_xor\b", re.I)

_SYNC_ASM_OK_RE = re.compile(r"SYNC_ASM_OK\s*\(\s*reason\s*=\s*[^)]{10,}\)")
_SYNC_MASK_OK_RE = re.compile(r"SYNC_MASK_OK\s*\(\s*reason\s*=\s*[^)]{10,}\)")
_SYNC_BAR_OK_RE = re.compile(r"SYNC_BAR_OK\s*\(\s*reason\s*=\s*[^)]{10,}\)")
_SYNC_MBAR_OK_RE = re.compile(r"SYNC_MBAR_LOOP_OK\s*\(\s*reason\s*=\s*[^)]{10,}\)")
_COOP_LAUNCH_OK_RE = re.compile(r"COOP_LAUNCH_OK\s*\(\s*reason\s*=\s*[^)]{10,}\)")
_ASM_KW_RE = re.compile(r"\b(?:__)?asm(?:__)?\b")
_PTX_SYNC_INSN_RE = re.compile(
    r"\b(?:bar(?:\.cta)?\.(?:sync|arrive|red)|barrier(?:\.(?:cta|cluster))?\.(?:sync|arrive)"
    r"|bar\.warp\.sync|cp\.async\.(?:wait_group|wait_all)|mbarrier\.\w+"
    r"|fence\.(?:proxy|mbarrier_init|sc|acq_rel)|membar\.\w+)\b"
)
_PTX_NAMED_BAR_LIT_RE = re.compile(
    r"\b(?:bar|barrier(?:\.cta)?)\.(sync|arrive)(?:\.aligned)?\s+(\d+)(?:\s*,\s*(\d+))?\s*;"
)
_LEGACY_WARP_OP_RE = re.compile(
    r"(?<![A-Za-z0-9_.>])__(?:shfl|shfl_up|shfl_down|shfl_xor|ballot|any|all)\s*\("
)
_ACTIVEMASK_COLLECTIVE_RE = re.compile(
    r"\b(?:__shfl(?:_up|_down|_xor)?_sync|__ballot_sync|__any_sync|__all_sync"
    r"|__match_(?:any|all)_sync|__reduce_(?:add|min|max|and|or|xor)_sync|__syncwarp)"
    r"\s*\(\s*__activemask\s*\(\s*\)"
)
_MBAR_TRY_WAIT_RE = re.compile(r"\bmbarrier\.try_wait\b|\bptx::mbarrier_try_wait\b")
_VOLATILE_VAR_DECL_RE = re.compile(
    r"\bvolatile\s+(?:const\s+)?[A-Za-z_][A-Za-z0-9_:<>\s]*\*+\s*([A-Za-z_][A-Za-z0-9_]*)\b"
)
_GRID_SYNC_CALL_RE = re.compile(
    r"\b(?:this_grid\s*\(\s*\)\s*\.sync|grid\.sync|cooperative_groups::sync)\s*\("
)


def _scan_sync_hazards(
    files: list[Path],
    violations: list[dict[str, Any]],
    counts: dict[str, int],
) -> None:
    """Tier 1 static CUDA synchronization guards (SYNC-01..07)."""
    any_coop_launch = False
    grid_sync_hits: list[tuple[Path, int, str]] = []

    for f in files:
        txt = f.read_bytes().decode("utf-8", errors="replace")
        orig_lines = txt.splitlines()
        no_comments = _mask_cpp_comments_only(txt)
        masked = _mask_cpp_comments_and_strings(txt)

        if "cudaLaunchCooperativeKernel" in masked:
            any_coop_launch = True

        # SYNC-01 & SYNC-04 & SYNC-05 (inside inline PTX asm blocks)
        named_bar_ops_in_file: list[tuple[int, str, int, int]] = []  # (offset, kind, bar_id, line_no)
        for m_asm in _ASM_KW_RE.finditer(no_comments):
            # Look ahead past optional qualifiers (`volatile`, `__volatile__`, `inline`, `goto`) to `(`
            j = m_asm.end()
            n_nc = len(no_comments)
            while j < n_nc and no_comments[j] in " \t\r\n":
                j += 1
            qual_start = j
            while j < n_nc and (no_comments[j].isalnum() or no_comments[j] in "_ \t\r\n"):
                j += 1
            if j >= n_nc or no_comments[j] != "(":
                continue
            quals = no_comments[qual_start:j]
            close_idx = _extract_balanced_paren(no_comments, j)
            if close_idx < 0:
                continue
            inner = no_comments[j + 1 : close_idx]
            sections = _split_asm_sections(inner)
            tpl_str = " ".join(re.findall(r'"((?:\\.|[^"\\])*)"', sections[0])) if sections else ""
            if not tpl_str:
                continue
            line_no = txt.count("\n", 0, m_asm.start()) + 1
            ctx_lines = "\n".join(orig_lines[max(0, line_no - 3) : min(len(orig_lines), line_no + 2)])

            # SYNC-01: inline PTX sync/barrier/fence/mbarrier MUST have both `volatile` AND `"memory"` clobber
            m_sync = _PTX_SYNC_INSN_RE.search(tpl_str)
            if m_sync and not _SYNC_ASM_OK_RE.search(ctx_lines):
                has_volatile = bool(re.search(r"\b(?:__)?volatile(?:__)?\b", quals))
                has_mem_clobber = len(sections) >= 4 and bool(re.search(r'"memory"', sections[3]))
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

            # SYNC-04: named barrier ID (0..15) and participant count (% 32 == 0)
            for mb in _PTX_NAMED_BAR_LIT_RE.finditer(tpl_str):
                bkind = mb.group(1).lower()
                bid = int(mb.group(2))
                bcnt_s = mb.group(3)
                named_bar_ops_in_file.append((m_asm.start(), bkind, bid, line_no))
                if bid < 0 or bid > 15:
                    counts["sync_hazards"] += 1
                    violations.append({
                        "rule": "SYNC-04_NAMED_BAR_ID_OUT_OF_RANGE",
                        "severity": "HIGH",
                        "file": str(f),
                        "line": line_no,
                        "snippet": f"Named barrier `bar.{bkind} {bid}` outside hardware range 0..15",
                    })
                if bcnt_s is not None:
                    bcnt = int(bcnt_s)
                    if bcnt == 0 or (bcnt % 32) != 0:
                        counts["sync_hazards"] += 1
                        violations.append({
                            "rule": "SYNC-04_NAMED_BAR_COUNT_NOT_WARP_MULT",
                            "severity": "HIGH",
                            "file": str(f),
                            "line": line_no,
                            "snippet": f"Named barrier `bar.{bkind} {bid}, {bcnt}` participant count must be a non-zero multiple of 32",
                        })

            # SYNC-05: mbarrier.try_wait inside inline PTX without retry loop
            if _MBAR_TRY_WAIT_RE.search(tpl_str) and not _SYNC_MBAR_OK_RE.search(ctx_lines):
                has_ptx_loop = bool(re.search(r"\bbra\b", tpl_str) and re.search(r"[A-Za-z_$%][A-Za-z0-9_$]*\s*:", tpl_str))
                # Only inspect enclosing/preceding lines (not an unrelated `while` statement on a later line!)
                preceding = "\n".join(orig_lines[max(0, line_no - 6) : line_no])
                has_c_loop = bool(re.search(r"\b(?:while|do|for|goto)\b", preceding))
                if not has_ptx_loop and not has_c_loop:
                    counts["sync_hazards"] += 1
                    violations.append({
                        "rule": "SYNC-05_MBARRIER_TRY_WAIT_NO_LOOP",
                        "severity": "HIGH",
                        "file": str(f),
                        "line": line_no,
                        "snippet": "`mbarrier.try_wait` without retry loop (PTX allows spurious timeout wakeups; wrap in `while` or `@!%p bra` loop)",
                    })

        # SYNC-04 advisory: same barrier ID used for both arrive and sync within ~30 lines without another arrive ID
        if named_bar_ops_in_file:
            by_id: dict[int, list[tuple[str, int]]] = {}
            for _off, bk, bid, lno in named_bar_ops_in_file:
                by_id.setdefault(bid, []).append((bk, lno))
            arrive_ids = {bid for bid, ops_l in by_id.items() if any(k == "arrive" for k, _ in ops_l)}
            for bid, ops_list in by_id.items():
                arrive_lines = [l for k, l in ops_list if k == "arrive"]
                sync_lines = [l for k, l in ops_list if k == "sync"]
                if arrive_lines and sync_lines and len(arrive_ids) < 2:
                    if any(abs(al - sl) <= 30 for al in arrive_lines for sl in sync_lines):
                        first_lno = min(arrive_lines + sync_lines)
                        ctx_b = "\n".join(orig_lines[max(0, first_lno - 3) : min(len(orig_lines), first_lno + 3)])
                        if not _SYNC_BAR_OK_RE.search(ctx_b):
                            counts["sync_hazards"] += 1
                            violations.append({
                                "rule": "SYNC-04_DOUBLE_ARRIVE_RISK",
                                "severity": "MEDIUM",
                                "file": str(f),
                                "line": first_lno,
                                "snippet": (
                                    f"Both `bar.arrive` and `bar.sync` target single barrier ID `{bid}` without ping-pong ID "
                                    "(double-arrive on same ID deadlocks; alternate IDs or annotate `// SYNC_BAR_OK(reason=...)`)"
                                ),
                            })

        # SYNC-05 C++ API: `ptx::mbarrier_try_wait` outside inline asm
        for mm in re.finditer(r"\bptx::mbarrier_try_wait\b", masked):
            line_no = txt.count("\n", 0, mm.start()) + 1
            surrounding = "\n".join(orig_lines[max(0, line_no - 6) : min(len(orig_lines), line_no + 6)])
            if not _SYNC_MBAR_OK_RE.search(surrounding) and not re.search(r"\b(?:while|do|for|goto)\b", surrounding):
                counts["sync_hazards"] += 1
                violations.append({
                    "rule": "SYNC-05_MBARRIER_TRY_WAIT_NO_LOOP",
                    "severity": "HIGH",
                    "file": str(f),
                    "line": line_no,
                    "snippet": "`ptx::mbarrier_try_wait` without retry loop (PTX allows spurious timeout wakeups)",
                })

        # SYNC-02: legacy unsynced Volta-deprecated warp ops
        for ml in _LEGACY_WARP_OP_RE.finditer(masked):
            line_no = txt.count("\n", 0, ml.start()) + 1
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
            line_no = txt.count("\n", 0, ma.start()) + 1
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
            vol_vars.append((mv.group(1), txt.count("\n", 0, mv.start()) + 1))
        for idx_ln, ln in enumerate(masked.splitlines(), 1):
            if not re.search(r"\bwhile\s*\(", ln):
                continue
            has_inline_vol = bool(re.search(r"\bwhile\s*\([^)]*\bvolatile\b", ln))
            matched_vvar = next(
                (vn for vn, vl in vol_vars if vl <= idx_ln <= vl + 25 and re.search(rf"\b{re.escape(vn)}\b", ln)),
                None,
            )
            if has_inline_vol or matched_vvar:
                win = "\n".join(orig_lines[max(0, idx_ln - 5) : min(len(orig_lines), idx_ln + 7)])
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

        # SYNC-07: collect grid.sync() call sites
        for mg in _GRID_SYNC_CALL_RE.finditer(masked):
            line_no = txt.count("\n", 0, mg.start()) + 1
            ctx_g = "\n".join(orig_lines[max(0, line_no - 3) : min(len(orig_lines), line_no + 1)])
            if not _COOP_LAUNCH_OK_RE.search(ctx_g):
                grid_sync_hits.append((f, line_no, mg.group(0).strip()))

    if grid_sync_hits and not any_coop_launch:
        for gf, glno, gtok in grid_sync_hits:
            counts["sync_hazards"] += 1
            violations.append({
                "rule": "SYNC-07_GRID_SYNC_WITHOUT_COOP_CHECK",
                "severity": "MEDIUM",
                "file": str(gf),
                "line": glno,
                "snippet": (
                    f"`{gtok}` found without `cudaLaunchCooperativeKernel` in scanned TUs "
                    "(deadlocks on oversubscribed grid; verify co-residency or annotate `// COOP_LAUNCH_OK(reason=...)`)"
                ),
            })


def _scan_smem_bank_conflicts(
    files: list[Path],
    violations: list[dict[str, Any]],
    counts: dict[str, int],
) -> None:
    """Flag unswizzled 2D `__shared__` pow2-128B tiles column-indexed by lane/tid (32-way / 8-way bank conflicts)."""
    for f in files:
        txt = f.read_bytes().decode("utf-8", errors="replace")
        orig_lines = txt.splitlines()
        masked = _mask_cpp_comments_and_strings(txt)
        for m in _SMEM_2D_DECL_RE.finditer(masked):
            dtype = m.group("dtype")
            name = m.group("name")
            d0 = int(m.group("d0"))
            d1 = int(m.group("d1"))
            elem_b = _SMEM_DTYPE_BYTES.get(dtype, 4)
            row_bytes = d1 * elem_b
            # 32 banks x 4B = 128B period; rows < 16 are typically warp-uniform (sm[warp][lane])
            if d0 < 16 or row_bytes < 128 or (row_bytes % 128) != 0:
                continue
            line_no = txt.count("\n", 0, m.start()) + 1
            ctx = "\n".join(orig_lines[max(0, line_no - 3) : min(len(orig_lines), line_no + 1)])
            if _SMEM_0BC_OK_RE.search(ctx):
                continue
            # Extract enclosing function body from declaration until matching closing `}`
            depth = 1
            j = m.end()
            n = len(masked)
            while j < n and depth > 0:
                if masked[j] == "{":
                    depth += 1
                elif masked[j] == "}":
                    depth -= 1
                j += 1
            body = masked[m.end() : j]
            acc_pat = re.compile(rf"\b{re.escape(name)}\s*\[([^\]]+)\]\s*\[([^\]]+)\]")
            has_swizzle = False
            has_lane_row_conflict = False
            for am in acc_pat.finditer(body):
                row_e = am.group(1)
                col_e = am.group(2)
                if _SWIZZLE_HINT_RE.search(row_e) or _SWIZZLE_HINT_RE.search(col_e):
                    has_swizzle = True
                    break
                if _LANE_IDX_RE.search(row_e) and not re.search(r"\b(?:warp|wy|ty)\b", row_e):
                    # Constant or loop-invariant column with lane-varying row hits same bank modulo 128B!
                    if not _LANE_IDX_RE.search(col_e):
                        has_lane_row_conflict = True
            if has_lane_row_conflict and not has_swizzle:
                pad_fix = (
                    f"+16B pad (`[{d0}][{d1 + 1}]` for 16B alignment) or XOR swizzle `col ^ (row & 7)`"
                    if elem_b == 16
                    else f"+4B pad (`[{d0}][{d1 + (4 // elem_b)}]`) or XOR swizzle `col ^ row` (and verify via `faial --mode bc`)"
                )
                counts["smem_bank_conflict_risks"] += 1
                violations.append({
                    "rule": "SMEM_BANK_CONFLICT_UNSWIZZLED",
                    "severity": "HIGH",
                    "file": str(f),
                    "line": line_no,
                    "snippet": (
                        f"Unswizzled 2D `__shared__ {dtype} {name}[{d0}][{d1}]` (row={row_bytes}B = {row_bytes // 4} banks, "
                        f"exact multiple of 32 banks) column-indexed by lane/tid -> use {pad_fix}. "
                        "See KB recipe `cute-swizzle-bms-xor-and-ldmatrix-stmatrix-cookbook`."
                    ),
                })


_UNROLL_PRAGMA_RE = re.compile(
    r"^\s*(?:#\s*pragma\s+unroll(?:\s+(\d+))?\b|(?:CUTE|CUTLASS_PRAGMA)_NO_UNROLL\b|(?:CUTE|CUTLASS_PRAGMA)_UNROLL\b)"
)
_LOCAL_ARR_DECL_RE = re.compile(
    r"^\s*(?:const\s+)?(?:float|double|int|unsigned(?:\s+int)?|int(?:8|16|32|64)_t|uint(?:8|16|32|64)_t|__half|half|__nv_bfloat16)\s+([A-Za-z_]\w*)\s*\[\s*(\d+)\s*\]"
)
_FOR_LOOP_VAR_RE = re.compile(r"\bfor\s*\(\s*(?:(?:const|unsigned|signed|int|int32_t|uint32_t|size_t)\s+)+([A-Za-z_]\w*)\s*=")
_SHFL_SYNC_RE = re.compile(r"\b__shfl(?:_up|_down|_xor)?_sync\s*\(|\bshfl\.sync\.")


def _scan_unroll_hazards(
    files: list[Path],
    violations: list[dict[str, Any]],
    counts: dict[str, int],
) -> None:
    """Advisory CUDA `#pragma unroll` hazard checks (UNROLL-01 local-array SRA spill, UNROLL-02 unrolled divergent shfl)."""
    for f in files:
        if f.suffix not in (".cu", ".cuh"):
            continue
        lines = f.read_text(encoding="utf-8", errors="ignore").splitlines()
        local_arrays: dict[str, int] = {}
        in_device_or_global = False
        brace_depth = 0
        for idx, raw_ln in enumerate(lines, 1):
            code = re.sub(r"//.*", "", raw_ln)
            if re.search(r"\b__(?:global|device)__\b", code):
                in_device_or_global = True
                if brace_depth == 0:
                    local_arrays.clear()
            if in_device_or_global and "__shared__" not in code and "static" not in code and "constexpr" not in code:
                ma = _LOCAL_ARR_DECL_RE.match(code)
                if ma:
                    arr_nm = ma.group(1)
                    arr_sz = int(ma.group(2))
                    if 2 <= arr_sz <= 64:
                        local_arrays[arr_nm] = arr_sz

            mp = _UNROLL_PRAGMA_RE.match(code)
            if mp and in_device_or_global:
                is_no_unroll = ("NO_UNROLL" in code) or (mp.group(1) == "1")
                uf_val = int(mp.group(1)) if mp.group(1) else (1 if is_no_unroll else 0)  # 0 = bare full unroll
                # Find the immediately following `for (...)` within next 3 non-empty lines
                for_idx: int | None = None
                for j in range(idx, min(len(lines), idx + 4)):
                    nxt = re.sub(r"//.*", "", lines[j]).strip()
                    if not nxt:
                        continue
                    if nxt.startswith("for") and "(" in nxt:
                        for_idx = j
                    break
                if for_idx is not None:
                    # Extract loop header + bounded body window (up to matching brace or 25 lines)
                    win_lines: list[str] = []
                    ldepth = 0
                    started_brace = False
                    for j in range(for_idx, min(len(lines), for_idx + 28)):
                        cl = re.sub(r"//.*", "", lines[j])
                        win_lines.append(cl)
                        ldepth += cl.count("{") - cl.count("}")
                        if "{" in cl:
                            started_brace = True
                        if started_brace and ldepth <= 0:
                            break
                        if not started_brace and ";" in cl and j > for_idx:
                            break
                    loop_txt = "\n".join(win_lines)
                    # UNROLL-01: `#pragma unroll 1` (or partial `#pragma unroll K` where K < arr_sz) on a loop
                    # indexing a declared thread-local array by the loop variable -> guaranteed local stack spill!
                    mf = _FOR_LOOP_VAR_RE.search(win_lines[0] if win_lines else "")
                    if mf and (is_no_unroll or uf_val >= 2) and local_arrays:
                        lvar = mf.group(1)
                        for arr_nm, arr_sz in local_arrays.items():
                            if (is_no_unroll or uf_val < arr_sz) and re.search(
                                rf"\b{re.escape(arr_nm)}\s*\[\s*{re.escape(lvar)}\s*\]", loop_txt
                            ):
                                counts["unroll_hazards"] += 1
                                violations.append({
                                    "rule": "UNROLL-01_LOCAL_ARRAY_NO_FULL_UNROLL",
                                    "severity": "MEDIUM",
                                    "file": str(f),
                                    "line": idx,
                                    "snippet": (
                                        f"`{code.strip()}` before loop indexing local array `{arr_nm}[{arr_sz}]` by `{lvar}` "
                                        "blocks SRA and spills to local memory -> use full `#pragma unroll` or scalar vars. "
                                        "See KB recipe `pragma-unroll-sra-mlp-icache-rf-and-smem-rules`."
                                    ),
                                })
                                break
                    # UNROLL-02: bare `#pragma unroll` (or `>= 8`) wrapping a divergent `if (...)` with `__shfl_*_sync`
                    if (uf_val == 0 or uf_val >= 8) and _SHFL_SYNC_RE.search(loop_txt):
                        if re.search(r"\bif\s*\([^)]*\b(?:threadIdx|lane|tid|warp)\b[^)]*\)[^{;]*\{[^}]*(?:__shfl|shfl\.sync)", loop_txt, re.S):
                            counts["unroll_hazards"] += 1
                            violations.append({
                                "rule": "UNROLL-02_UNROLLED_DIVERGENT_SHFL",
                                "severity": "MEDIUM",
                                "file": str(f),
                                "line": idx,
                                "snippet": (
                                    f"`{code.strip()}` around divergent `__shfl_*_sync` triggers `ptxas 13+` "
                                    "CALL.REL.NOINC+STL trampoline spills -> hoist shfl uniform outside `if` or cap unroll. "
                                    "See KB recipe `ptxas-warpsync-shfl-trampoline-outlining-and-stl-spill-trap`."
                                ),
                            })

            brace_depth += code.count("{") - code.count("}")
            if brace_depth <= 0:
                brace_depth = 0
                if "}" in code:
                    in_device_or_global = False
                    local_arrays.clear()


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

    for fi, f in enumerate(files):
        raw = f.read_bytes()
        txt = raw.decode("utf-8", errors="replace")
        orig_lines = txt.splitlines()
        masked = _mask_cpp_comments_and_strings(txt)
        masked_files.append(masked)
        code = _strip_pp_lines_same_len(masked)
        spans: list[tuple[int, int, str, str]] = []
        file_spans.append(spans)

        # Single-pass brace/scope walker over `code` (preprocessor & comment/string-free, 1:1 offsets with `txt`)
        n = len(code)
        scope_stack: list[str] = []  # "namespace", "extern_c", "record", "block"
        stmt_start = 0
        i = 0
        while i < n:
            ch = code[i]
            at_free_scope = all(s == "namespace" for s in scope_stack)
            if ch == ";" and at_free_scope:
                hdr = code[stmt_start:i]
                sig = _parse_candidate_helper_sig(hdr, stmt_start)
                if sig is not None:
                    sname, ns, ne = sig
                    spans.append((ns, ne, "fwd_decl", sname))
                stmt_start = i + 1
                i += 1
                continue
            if ch == "{":
                if at_free_scope:
                    hdr = code[stmt_start:i]
                    hdr_l = hdr.lstrip()
                    after_tpl = _strip_leading_template(hdr)
                    if re.match(r"^(?:inline\s+)?namespace\b", hdr_l):
                        scope_stack.append("namespace")
                        stmt_start = i + 1
                        i += 1
                        continue
                    if re.match(r"^extern\b", hdr_l) and not hdr.rstrip().endswith(")"):
                        scope_stack.append("extern_c")
                        stmt_start = i + 1
                        i += 1
                        continue
                    if re.match(r"^(?:struct|class|union|enum)\b", after_tpl) and not _has_top_level_assign(after_tpl):
                        # Distinguish `struct Foo {` from `struct Foo bar(...) {`
                        if not hdr.rstrip().endswith(")"):
                            scope_stack.append("record")
                            stmt_start = i + 1
                            i += 1
                            continue
                    sig = _parse_candidate_helper_sig(hdr, stmt_start)
                    if sig is not None:
                        sname, ns, ne = sig
                        # Find matching closing `}` of function body
                        depth = 1
                        j = i + 1
                        while j < n and depth > 0:
                            cj = code[j]
                            if cj == "{":
                                depth += 1
                            elif cj == "}":
                                depth -= 1
                            j += 1
                        body_end = (j - 1) if depth == 0 else (n - 1)
                        line_no = txt.count("\n", 0, ns) + 1
                        ctx = "\n".join(orig_lines[max(0, line_no - 4) : min(len(orig_lines), line_no + 1)])
                        if not _DEAD_HELPER_OK_RE.search(ctx):
                            helpers.append({
                                "file_idx": fi,
                                "file": str(f),
                                "name": sname,
                                "line": line_no,
                                "def_start": stmt_start,
                                "body_start": i,
                                "body_end": body_end,
                            })
                            spans.append((stmt_start, i, "header", sname))
                            spans.append((i, body_end + 1, "body", sname))
                        stmt_start = body_end + 1
                        i = body_end + 1
                        continue
                scope_stack.append("block")
                i += 1
                continue
            if ch == "}":
                if scope_stack:
                    scope_stack.pop()
                if all(s == "namespace" for s in scope_stack):
                    stmt_start = i + 1
                i += 1
                continue
            i += 1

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

    for f in files:
        raw = f.read_bytes()
        txt = raw.decode("utf-8", errors="replace")
        clean_txt = _strip_block_comments_preserve_lines(txt)
        lines = clean_txt.splitlines()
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
                hdr = f"{m_inc.group(1)}{m_inc.group(2)}"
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
            stripped = ln.strip()
            if stripped.startswith("//"):
                continue
            if _LAUNCH_MAGIC_OK_RE.search(ln):
                continue
            code_part = ln.split("//", 1)[0]
            m_sp = _HARDCODED_SPLIT_DEF_RE.search(code_part)
            if m_sp:
                sp_name = m_sp.group(1) or m_sp.group(3) or ""
                sp_val = int(m_sp.group(2) or m_sp.group(4) or "0")
                ctx_win = "\n".join(lines[max(0, idx - 3) : min(len(lines), idx + 2)]).lower()
                is_cap_name = bool(_CAP_NAME_SUFFIX_RE.search(sp_name))
                is_non_pow2_or_split = ("split" in sp_name.lower()) or (sp_val >= 64 and (sp_val & (sp_val - 1)) != 0)
                if (
                    sp_val >= 2
                    and not is_cap_name
                    and is_non_pow2_or_split
                    and not re.search(r"makespan|live_?gpu|top6|sm_?count|workspace", ctx_win)
                ):
                    counts["hardcoded_launch_magic"] += 1
                    violations.append({
                        "rule": "HARDCODED_LAUNCH_MAGIC",
                        "severity": "HIGH",
                        "file": str(f),
                        "line": idx,
                        "snippet": f"Hardcoded split/tile constant `{sp_name}={sp_val}` without LiveGpuProfile/Top6Table/makespan -> compute dynamically from runtime *d_pos_ptr & sm_count",
                    })
            for m_l in _LAUNCH_CFG_RE.finditer(code_part):
                cfg_args = _split_launch_top_level(m_l.group(1))
                if not cfg_args:
                    continue
                grid_expr = cfg_args[0].strip()
                inner_g = re.sub(r"^dim3\s*\((.*)\)$", r"\1", grid_expr).strip()
                g_dims = _split_launch_top_level(inner_g) if grid_expr.startswith("dim3") else [grid_expr]
                for dim_e in g_dims:
                    de = dim_e.strip()
                    if not de or _DYNAMIC_LAUNCH_TOK_RE.search(de) or _CEIL_DIV_RE.fullmatch(de):
                        continue
                    if _PURE_NUMERIC_EXPR_RE.fullmatch(de):
                        nums = [int(x, 0) for x in re.findall(r"\b(?:0x[0-9a-fA-F]+|\d+)\b", de)]
                        has_magic_div = ("/" in de and any(n >= 64 for n in nums))
                        has_non_pow2_magic = any(n >= 24 and (n & (n - 1)) != 0 for n in nums)
                        if has_magic_div or has_non_pow2_magic:
                            counts["hardcoded_launch_magic"] += 1
                            violations.append({
                                "rule": "HARDCODED_LAUNCH_MAGIC",
                                "severity": "HIGH",
                                "file": str(f),
                                "line": idx,
                                "snippet": f"Hardcoded magic grid `{grid_expr}` in `<<<...>>>` with no link to LiveGpuProfile/Top6Table/runtime shape",
                            })
                            break

        # 3) Collect `__global__` kernels for parallel/duplicate kernel family zoo check
        for km in _GLOBAL_KERNEL_DEF_RE.finditer(clean_txt):
            kname = km.group(1)
            subfam = _kernel_op_subfamily(kname)
            if not subfam:
                continue
            line_no = clean_txt.count("\n", 0, km.start()) + 1
            header_ctx = "\n".join(txt.splitlines()[max(0, line_no - 4) : min(len(lines), line_no + 1)])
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


_GLOBAL_KERNEL_NAME_RE = re.compile(
    r"\b__global__\b"
    r"(?:\s+(?:__launch_bounds__|__maxnreg__|__cluster_dims__)\s*\([^)]*\)|\s+static|\s+inline)*"
    r"\s+void"
    r"(?:\s+(?:__launch_bounds__|__maxnreg__|__cluster_dims__)\s*\([^)]*\))*"
    r"\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(",
    re.S,
)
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
    r"plan\d+|phase\d+|stage\d+|task\d+[a-z]?|step\d+|sprint\d+|ticket\d+|wave\d+|"
    r"wip|scratch|kb_?opt(?:imized)?|"
    r"p(?:[3-9]|\d{2,})"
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
    r"quant|dequant|repack|unpack|pack|bitpack|bitunpack|copy|fill|zero|init|shadow|crc|hash|rng|rand|"
    r"r\d+[a-z]?"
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
        clean_txt = _strip_block_comments_preserve_lines(txt)
        rung_from_file = None
        if parent_name == "rungs":
            mr = _RUNG_STEM_PREFIX_RE.match(stem)
            if mr:
                rung_from_file = mr.group(1)

        seen_k: set[tuple[str, int]] = set()
        for km in _GLOBAL_KERNEL_NAME_RE.finditer(clean_txt):
            kname = km.group(1)
            line_no = clean_txt.count("\n", 0, km.start()) + 1
            if (kname, line_no) in seen_k:
                continue
            seen_k.add((kname, line_no))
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



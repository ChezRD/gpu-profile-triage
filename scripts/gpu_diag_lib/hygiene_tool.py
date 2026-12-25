"""Single-pass CUDA/C++ source hygiene, jscpd clone gate, & static ban checker (`gpu_diag.py hygiene`)."""
from __future__ import annotations

import bisect
from collections import deque
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Callable

from .common import get_work_tmp_root

_STATIC_BANS: list[tuple[str, re.Pattern[str], str]] = [
    ("BAN-14_MMA_H", re.compile(r"#\s*include\s*[<\"](?:mma\.h)[>\"]"), "Forbidden `<mma.h>` header (use direct PTX `mma.sync`)"),
    ("BAN-14_WMMA", re.compile(r"\bnvcuda::wmma\b"), "Forbidden `nvcuda::wmma` API"),
    ("BAN-14_EXT_DSL", re.compile(r"#\s*include\s*[<\"](?:tl_templates|cutlass)/"), "Forbidden external CUTLASS/TileLang header"),
    ("BAN-17_CONST_LUT", re.compile(r"\b__constant__\b[^;\n]*\[\s*(?:3[2-9]|[4-9]\d|\d{3,})\s*\]"), "Large `__constant__` LUT (>=32 entries serializes divergent LDC up to 32x)"),
    ("BAN-18_FP16OUT", re.compile(r"\bfp16out\b|\bEP_HALF\b"), "Forbidden FP16 output epilogue (`fp16out`/`EP_HALF`)"),
]
_ARCH_IFDEF_RE = re.compile(r"^\s*#\s*(?:if|ifdef|elif)\b[^\n]*__CUDA_ARCH__")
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
_HELPER_QUAL_RE = re.compile(r"\b(?:__device__|__forceinline__|inline|static)\b")
_IDENT_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\b")
_CPP_NON_FUNC_NAMES = frozenset({
    "if", "else", "for", "while", "do", "switch", "case", "catch", "try",
    "return", "sizeof", "alignof", "decltype", "static_assert", "noexcept",
    "requires", "defined", "main", "__launch_bounds__", "alignas", "__align__",
    "__attribute__", "asm", "__asm__", "volatile", "const", "constexpr",
    "struct", "class", "union", "enum", "namespace", "typedef", "using",
})


def _mask_cpp_comments_and_strings(src: str) -> str:
    """Replace C++/CUDA comments and string/char literals with spaces while preserving length & newlines."""
    n = len(src)
    out = list(src)
    i = 0
    while i < n:
        ch = src[i]
        # Line comment //
        if ch == "/" and i + 1 < n and src[i + 1] == "/":
            out[i] = " "
            out[i + 1] = " "
            i += 2
            while i < n and src[i] != "\n":
                out[i] = " "
                i += 1
            continue
        # Block comment /* ... */
        if ch == "/" and i + 1 < n and src[i + 1] == "*":
            out[i] = " "
            out[i + 1] = " "
            i += 2
            while i < n:
                if src[i] == "*" and i + 1 < n and src[i + 1] == "/":
                    out[i] = " "
                    out[i + 1] = " "
                    i += 2
                    break
                if src[i] != "\n":
                    out[i] = " "
                i += 1
            continue
        # Raw string literal R"delim(...)delim"
        if ch == "R" and i + 1 < n and src[i + 1] == '"' and (i == 0 or not (src[i - 1].isalnum() or src[i - 1] == "_")):
            j = i + 2
            while j < n and src[j] != "(" and src[j] not in " \t\r\n)\\":
                j += 1
            if j < n and src[j] == "(":
                delim = src[i + 2 : j]
                end_seq = ")" + delim + '"'
                end_pos = src.find(end_seq, j + 1)
                stop = (end_pos + len(end_seq)) if end_pos != -1 else n
                for k in range(i, stop):
                    if out[k] != "\n":
                        out[k] = " "
                i = stop
                continue
        # Normal string or char literal
        if ch in ('"', "'"):
            quote = ch
            out[i] = " "
            i += 1
            while i < n:
                c2 = src[i]
                if c2 == "\\" and i + 1 < n:
                    if out[i] != "\n":
                        out[i] = " "
                    if out[i + 1] != "\n":
                        out[i + 1] = " "
                    i += 2
                    continue
                if c2 == quote:
                    out[i] = " "
                    i += 1
                    break
                if c2 != "\n":
                    out[i] = " "
                i += 1
            continue
        i += 1
    return "".join(out)


def _strip_pp_lines_same_len(masked: str) -> str:
    """Mask preprocessor directive logical lines (`#...` incl. `\\` continuations) with spaces preserving offsets."""
    n = len(masked)
    out = list(masked)
    i = 0
    while i < n:
        line_start = i
        while i < n and masked[i] in " \t":
            i += 1
        if i < n and masked[i] == "#":
            # Mask until end of logical line (following trailing backslash continuations)
            while i < n:
                nl = masked.find("\n", i)
                end_ln = n if nl == -1 else nl
                # Check if line ends with backslash before optional spaces/CR
                k = end_ln - 1
                while k >= i and masked[k] in " \t\r":
                    k -= 1
                cont = (k >= i and masked[k] == "\\")
                for p in range(line_start, end_ln):
                    if out[p] != "\n":
                        out[p] = " "
                if nl == -1:
                    i = n
                    break
                i = nl + 1
                line_start = i
                if not cont:
                    break
            continue
        nl = masked.find("\n", i)
        if nl == -1:
            break
        i = nl + 1
    return "".join(out)


def _has_top_level_assign(s: str) -> bool:
    """Return True if `s` contains `=` outside balanced `(...)` and `<...>` (and not `==`, `!=`, `<=`, `>=`)."""
    p_depth = 0
    a_depth = 0
    n = len(s)
    i = 0
    while i < n:
        ch = s[i]
        if ch == "(":
            p_depth += 1
        elif ch == ")":
            p_depth = max(0, p_depth - 1)
        elif ch == "<":
            a_depth += 1
        elif ch == ">":
            a_depth = max(0, a_depth - 1)
        elif ch == "=" and p_depth == 0 and a_depth == 0:
            prev_c = s[i - 1] if i > 0 else ""
            next_c = s[i + 1] if i + 1 < n else ""
            if prev_c not in ("=", "!", "<", ">") and next_c != "=":
                return True
        i += 1
    return False


def _strip_leading_template(s: str) -> str:
    """Strip leading `template <...>` clauses from `s`."""
    cur = s.lstrip()
    while cur.startswith("template"):
        rest = cur[len("template") :].lstrip()
        if not rest.startswith("<"):
            break
        depth = 0
        end_idx = -1
        for idx, ch in enumerate(rest):
            if ch == "<":
                depth += 1
            elif ch == ">":
                depth -= 1
                if depth == 0:
                    end_idx = idx
                    break
        if end_idx == -1:
            break
        cur = rest[end_idx + 1 :].lstrip()
    return cur


def _parse_candidate_helper_sig(header: str, base_offset: int) -> tuple[str, int, int] | None:
    """Parse a top-level/namespace header before `{` or `;`. Returns `(name, abs_name_start, abs_name_end)` or None."""
    h = header.rstrip()
    if not h or "##" in h:
        return None
    # Strip optional trailing qualifiers (`const`, `volatile`, `noexcept`, `noexcept(...)`, `-> RetType`)
    # First strip trailing `-> RetType` only if outside parens
    # Walk backwards to strip trailing `const`/`volatile`/`override`/`final`/`noexcept(...)`
    while True:
        prev_h = h
        h = re.sub(r"\s+\b(?:const|volatile|override|final|noexcept)\b\s*$", "", h)
        # Strip trailing `noexcept(...)`
        m_ne = re.search(r"\bnoexcept\s*\([^()]*\)\s*$", h)
        if m_ne:
            h = h[: m_ne.start()].rstrip()
        if h == prev_h:
            break
    if not h.endswith(")"):
        return None
    # Match closing `)` back to opening `(`
    depth = 0
    param_open = -1
    for idx in range(len(h) - 1, -1, -1):
        ch = h[idx]
        if ch == ")":
            depth += 1
        elif ch == "(":
            depth -= 1
            if depth == 0:
                param_open = idx
                break
    if param_open <= 0:
        return None
    before_params = h[:param_open].rstrip()
    # Handle explicit template specialization `foo<4>(...)`
    if before_params.endswith(">"):
        adepth = 0
        a_open = -1
        for idx in range(len(before_params) - 1, -1, -1):
            ch = before_params[idx]
            if ch == ">":
                adepth += 1
            elif ch == "<":
                adepth -= 1
                if adepth == 0:
                    a_open = idx
                    break
        if a_open > 0:
            before_params = before_params[:a_open].rstrip()
    m_name = re.search(r"([A-Za-z_][A-Za-z0-9_]*)$", before_params)
    if not m_name:
        return None
    name = m_name.group(1)
    if name in _CPP_NON_FUNC_NAMES:
        return None
    prefix = before_params[: m_name.start()]
    prefix_r = prefix.rstrip()
    # Skip out-of-line member methods (`Class::foo`), destructors (`~foo`), operator overloads
    if prefix_r.endswith("::") or prefix_r.endswith("~"):
        return None
    if re.search(r"\boperator\s*$", prefix_r):
        return None
    # Skip global kernels, extern FFI symbols, lambdas/var initializers
    if re.search(r"\b(?:__global__|extern)\b", prefix):
        return None
    if _has_top_level_assign(prefix):
        return None
    # Must be a helper specifier (`__device__`, `__forceinline__`, `inline`, `static`)
    if not _HELPER_QUAL_RE.search(prefix):
        return None
    # Reject record/enum definitions masquerading somehow
    after_tpl = _strip_leading_template(prefix)
    if re.match(r"^(?:namespace|struct|class|union|enum)\b", after_tpl):
        # Could be `static __device__ struct Foo fn(...)` (already starts with static), NOT `struct Foo {`
        return None
    return (name, base_offset + m_name.start(), base_offset + m_name.end())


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


def _mask_cpp_comments_only(src: str) -> str:
    """Replace // and /* ... */ comments with spaces while preserving string literals, offsets, and newlines."""
    n = len(src)
    out = list(src)
    i = 0
    while i < n:
        ch = src[i]
        if ch == "/" and i + 1 < n and src[i + 1] == "/":
            out[i] = " "
            out[i + 1] = " "
            i += 2
            while i < n and src[i] != "\n":
                out[i] = " "
                i += 1
            continue
        if ch == "/" and i + 1 < n and src[i + 1] == "*":
            out[i] = " "
            out[i + 1] = " "
            i += 2
            while i < n:
                if src[i] == "*" and i + 1 < n and src[i + 1] == "/":
                    out[i] = " "
                    out[i + 1] = " "
                    i += 2
                    break
                if src[i] != "\n":
                    out[i] = " "
                i += 1
            continue
        if ch in ('"', "'"):
            quote = ch
            i += 1
            while i < n:
                if src[i] == "\\" and i + 1 < n:
                    i += 2
                    continue
                if src[i] == quote:
                    i += 1
                    break
                i += 1
            continue
        i += 1
    return "".join(out)


def _extract_balanced_paren(src: str, open_idx: int) -> int:
    """Return index of matching `)` for `(` at `open_idx`, skipping strings; -1 if unbalanced."""
    n = len(src)
    depth = 0
    i = open_idx
    while i < n:
        ch = src[i]
        if ch in ('"', "'"):
            q = ch
            i += 1
            while i < n:
                if src[i] == "\\" and i + 1 < n:
                    i += 2
                    continue
                if src[i] == q:
                    i += 1
                    break
                i += 1
            continue
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def _split_asm_sections(inner: str) -> list[str]:
    """Split extended asm(...) body on top-level `:` separators (ignoring colons inside strings/parens)."""
    sections: list[str] = []
    cur: list[str] = []
    depth = 0
    i = 0
    n = len(inner)
    while i < n:
        ch = inner[i]
        if ch in ('"', "'"):
            q = ch
            cur.append(ch)
            i += 1
            while i < n:
                cur.append(inner[i])
                if inner[i] == "\\" and i + 1 < n:
                    i += 1
                    cur.append(inner[i])
                    i += 1
                    continue
                if inner[i] == q:
                    i += 1
                    break
                i += 1
            continue
        if ch in "([{":
            depth += 1
            cur.append(ch)
        elif ch in ")]}":
            depth = max(0, depth - 1)
            cur.append(ch)
        elif ch == ":" and depth == 0:
            sections.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
        i += 1
    sections.append("".join(cur))
    return sections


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
                        f"exact multiple of 32 banks) column-indexed by lane/tid -> use {pad_fix}"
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


def _strip_block_comments_preserve_lines(src: str) -> str:
    def _repl(m: re.Match[str]) -> str:
        return "\n" * m.group(0).count("\n")
    return re.sub(r"/\*.*?\*/", _repl, src, flags=re.S)


def _kernel_op_subfamily(name: str) -> str | None:
    """Group overlapping __global__ kernel names into canonical op sub-families for zoo detection."""
    s = name.lower()
    if re.search(r"split_?kv.*reduce|reduce.*split_?kv", s):
        return "attn_splitkv_reduce"
    if re.search(r"attn.*decode.*k5v5|k5v5.*attn.*decode|decode.*k5v5", s):
        return "attn_decode_k5v5"
    if re.search(r"attn.*verify.*k5v5|k5v5.*verify", s):
        return "attn_verify_k5v5"
    if re.search(r"attn.*split_?kv|split_?kv.*attn", s) and not re.search(r"reduce|merge", s):
        return "attn_splitkv_stage1"
    if re.search(r"attn.*merge|merge.*attn", s):
        return "attn_splitkv_merge"
    if re.search(r"bmma_kv.*score|kv.*score_pages", s):
        return "bmma_kv_score"
    if re.search(r"bmma_kv.*select|kv.*select_pages", s):
        return "bmma_kv_select"
    if re.search(r"flash_attn.*imma|imma.*flash_attn", s):
        return "attn_flash_imma"
    if re.search(r"lm_head.*argmax|unembed.*argmax", s):
        return "lm_head_argmax"
    return None


def _split_launch_top_level(cfg: str) -> list[str]:
    parts: list[str] = []
    depth = 0
    cur: list[str] = []
    for ch in cfg:
        if ch in "([{<":
            depth += 1
        elif ch in ")]}>":
            depth = max(0, depth - 1)
        elif ch == "," and depth == 0:
            parts.append("".join(cur).strip())
            cur = []
            continue
        cur.append(ch)
    tail = "".join(cur).strip()
    if tail:
        parts.append(tail)
    return parts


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


def _find_jscpd_bin() -> str | None:
    found = shutil.which("jscpd")
    if found:
        return found
    for cand in (
        Path.home() / ".bun" / "bin" / "jscpd",
        Path.home() / ".local" / "bin" / "jscpd",
        Path.home() / ".npm-global" / "bin" / "jscpd",
        Path("/usr/local/bin/jscpd"),
    ):
        if cand.is_file():
            return str(cand)
    return None


def _run_jscpd_clones(
    files: list[Path],
    *,
    min_lines: int = 6,
    min_tokens: int = 50,
    timeout_secs: int = 60,
) -> dict[str, Any]:
    """Run jscpd across CUDA/C++ files and return structured clone counts + top duplicates."""
    jscpd_bin = _find_jscpd_bin()
    if not jscpd_bin:
        return {"tool_missing": True, "clones": 0, "duplicated_lines": 0, "duplicated_pct": 0.0, "duplicates": []}
    if not files:
        return {"tool_missing": False, "clones": 0, "duplicated_lines": 0, "duplicated_pct": 0.0, "duplicates": []}

    tmp_dir = Path(tempfile.mkdtemp(prefix="gd_jscpd_", dir=str(get_work_tmp_root())))
    try:
        cmd = [
            jscpd_bin,
            "--formats-exts", "cpp:cu,cuh,hpp,h,cpp",
            "--min-lines", str(max(1, min_lines)),
            "--min-tokens", str(max(1, min_tokens)),
            "--reporters", "json",
            "--output", str(tmp_dir),
            "--silent",
            "--no-tips",
            *[str(f.resolve()) for f in files],
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_secs)
        rep_path = tmp_dir / "jscpd-report.json"
        if not rep_path.is_file():
            return {
                "tool_missing": False,
                "error": f"jscpd failed (rc={res.returncode}): {(res.stderr or res.stdout or '').strip()[:200]}",
                "clones": 0,
                "duplicated_lines": 0,
                "duplicated_pct": 0.0,
                "duplicates": [],
            }
        rep = json.loads(rep_path.read_text(encoding="utf-8", errors="replace"))
        tot = (rep.get("statistics") or {}).get("total") or {}
        dups: list[dict[str, Any]] = []
        for d in rep.get("duplicates") or []:
            f1 = d.get("firstFile") or {}
            f2 = d.get("secondFile") or {}
            dups.append({
                "kind": str(d.get("kind") or "exact"),
                "lines": int(d.get("lines") or 0),
                "tokens": int(d.get("tokens") or 0),
                "first_file": str(f1.get("name") or ""),
                "first_start": int(f1.get("start") or 0),
                "first_end": int(f1.get("end") or 0),
                "second_file": str(f2.get("name") or ""),
                "second_start": int(f2.get("start") or 0),
                "second_end": int(f2.get("end") or 0),
            })
        dups.sort(key=lambda x: (-x["lines"], -x["tokens"], x["first_file"], x["first_start"]))
        return {
            "tool_missing": False,
            "clones": int(tot.get("clones") or len(dups)),
            "duplicated_lines": int(tot.get("duplicatedLines") or 0),
            "duplicated_pct": float(tot.get("percentage") or 0.0),
            "duplicates": dups,
        }
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def run_hygiene(
    src_paths: list[Path],
    *,
    audit_fn: Callable[..., dict[str, Any]] | None = None,
    max_cu_loc: int = 3000,
    max_cpp_loc: int = 2000,
    max_k0_loc: int = 1200,
    check_arch_ifdef: bool = True,
    ban_regex: str | None = None,
    check_duplicates: bool = True,
    min_dup_lines: int = 6,
    min_dup_tokens: int = 50,
    max_dup_clones: int = 0,
    check_dead_helpers: bool | None = None,
) -> dict[str, Any]:
    """Audit LOC limits, non-ASCII bytes, `#if __CUDA_ARCH__`, static bans, Pure-INT FP, dead helpers, and jscpd clones."""
    files: list[Path] = []
    seen: set[Path] = set()
    for sp in src_paths:
        if not sp.exists():
            raise RuntimeError(f"`hygiene` path not found: `{sp}`")
        if sp.is_file():
            rp = sp.resolve()
            if rp not in seen:
                seen.add(rp)
                files.append(sp)
        else:
            for p in sorted(sp.rglob("*")):
                if p.is_file() and p.suffix in (".cu", ".cuh", ".hpp", ".cpp", ".h"):
                    rp = p.resolve()
                    if rp not in seen:
                        seen.add(rp)
                        files.append(p)

    violations: list[dict[str, Any]] = []
    counts = {
        "loc_violations": 0,
        "non_ascii": 0,
        "arch_ifdef_hits": 0,
        "static_bans": 0,
        "fp_mat_errors": 0,
        "ozaki_fp32_boundaries": 0,
        "duplicate_includes": 0,
        "duplicate_kernel_families": 0,
        "hardcoded_launch_magic": 0,
        "smem_bank_conflict_risks": 0,
        "sync_hazards": 0,
        "dead_helper_count": 0,
        "duplicate_clones": 0,
        "duplicate_lines": 0,
    }
    file_stats: list[dict[str, Any]] = []

    for f in files:
        raw = f.read_bytes()
        txt = raw.decode("utf-8", errors="replace")
        lines = txt.splitlines()
        loc = len(lines)
        p_str = str(f).replace("\\", "/")
        is_cu = f.suffix in (".cu", ".cuh")
        is_k0 = is_cu and ("/common/" in p_str or "/skeletons/" in p_str)
        limit = max_k0_loc if is_k0 else (max_cu_loc if is_cu else max_cpp_loc)
        non_ascii_lines: list[int] = []
        arch_lines: list[int] = []
        ban_cnt = 0

        if loc > limit:
            counts["loc_violations"] += 1
            violations.append({
                "rule": "LOC_CEILING",
                "severity": "HIGH",
                "file": str(f),
                "line": loc,
                "snippet": f"LOC={loc} exceeds ceiling {limit}",
            })

        for idx, ln in enumerate(lines, 1):
            if any(ord(ch) >= 128 for ch in ln):
                non_ascii_lines.append(idx)
            stripped = ln.strip()
            if stripped.startswith("//"):
                continue
            if check_arch_ifdef and is_cu and _ARCH_IFDEF_RE.search(ln):
                arch_lines.append(idx)
                counts["arch_ifdef_hits"] += 1
                violations.append({
                    "rule": "CUDA_ARCH_IFDEF",
                    "severity": "MEDIUM",
                    "file": str(f),
                    "line": idx,
                    "snippet": stripped[:120],
                })
            for rule_id, pat, desc in _STATIC_BANS:
                if pat.search(ln):
                    ban_cnt += 1
                    counts["static_bans"] += 1
                    violations.append({
                        "rule": rule_id,
                        "severity": "HIGH",
                        "file": str(f),
                        "line": idx,
                        "snippet": f"{desc} | {stripped[:100]}",
                    })

        if non_ascii_lines:
            counts["non_ascii"] += len(non_ascii_lines)
            violations.append({
                "rule": "NON_ASCII",
                "severity": "MEDIUM",
                "file": str(f),
                "line": non_ascii_lines[0],
                "snippet": f"{len(non_ascii_lines)} non-ASCII line(s): {non_ascii_lines[:6]}",
            })

        file_stats.append({
            "file": f.name,
            "path": str(f),
            "loc": loc,
            "limit": limit,
            "non_ascii_lines": len(non_ascii_lines),
            "arch_ifdef_lines": len(arch_lines),
            "ban_hits": ban_cnt,
        })

    _scan_tu_zoo_and_contracts(files, violations, counts)
    _scan_smem_bank_conflicts(files, violations, counts)
    _scan_sync_hazards(files, violations, counts)

    auto_dead_eligible = any(sp.is_dir() for sp in src_paths) or any(f.suffix in (".cu", ".cpp") for f in files)
    dead_enabled = auto_dead_eligible if check_dead_helpers is None else bool(check_dead_helpers)
    dead_report: dict[str, Any] = {
        "enabled": dead_enabled,
        "mode": "auto" if check_dead_helpers is None else ("forced" if check_dead_helpers else "disabled"),
        "total_helpers_scanned": 0,
        "dead_count": 0,
        "dead_helpers": [],
    }
    if dead_enabled and files:
        dead_report.update(_scan_dead_helpers(files, violations, counts))

    if audit_fn is not None and src_paths:
        aud = audit_fn(None, src_paths, ban_regex)
        counts["ozaki_fp32_boundaries"] = len(aud.get("verified_ozaki_fp32_boundaries") or [])
        for e in aud.get("fp_materialization_errors", []):
            counts["fp_mat_errors"] += 1
            violations.append({
                "rule": e["error_code"],
                "severity": "HIGH",
                "file": e["file"],
                "line": e["line"],
                "snippet": f"{e['dtype']} {e['buffer']} -> {e['math_int_fix'][:100]}",
            })

    dup_report: dict[str, Any] = {
        "enabled": check_duplicates,
        "min_lines": min_dup_lines,
        "min_tokens": min_dup_tokens,
        "max_clones": max_dup_clones,
        "clones": 0,
        "duplicated_lines": 0,
        "duplicated_pct": 0.0,
        "duplicates": [],
    }
    if check_duplicates and files:
        jr = _run_jscpd_clones(files, min_lines=min_dup_lines, min_tokens=min_dup_tokens)
        dup_report.update(jr)
        counts["duplicate_clones"] = int(jr.get("clones") or 0)
        counts["duplicate_lines"] = int(jr.get("duplicated_lines") or 0)
        if jr.get("tool_missing"):
            violations.append({
                "rule": "DUPLICATE_CHECK_TOOL_MISSING",
                "severity": "HIGH",
                "file": str(files[0]),
                "line": 1,
                "snippet": "`jscpd` binary not found on PATH; install via `npm i -g jscpd` or `bun add -g jscpd`, or pass --no-dup-check.",
            })
        elif jr.get("error"):
            violations.append({
                "rule": "DUPLICATE_CHECK_ERROR",
                "severity": "HIGH",
                "file": str(files[0]),
                "line": 1,
                "snippet": str(jr["error"]),
            })
        elif counts["duplicate_clones"] > max_dup_clones:
            for d in (jr.get("duplicates") or [])[:50]:
                violations.append({
                    "rule": "CODE_DUPLICATION",
                    "severity": "HIGH",
                    "file": d["first_file"],
                    "line": d["first_start"],
                    "snippet": (
                        f"{d['kind']} clone ({d['lines']}L/{d['tokens']}tok) with "
                        f"{d['second_file']}:{d['second_start']}-{d['second_end']} -> extract shared helper/template"
                    ),
                })

    high_viols = [v for v in violations if v["severity"] == "HIGH"]
    return {
        "kind": "hygiene",
        "passed": len(high_viols) == 0 and counts["non_ascii"] == 0,
        "files_checked": len(files),
        "file_stats": file_stats,
        "duplicates": dup_report,
        "dead_helpers_report": dead_report,
        "dead_helpers": dead_report["dead_helpers"],
        "violations": violations,
        "summary": counts,
    }

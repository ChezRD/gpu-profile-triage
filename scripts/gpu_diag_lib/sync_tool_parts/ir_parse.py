"""LLVM NVVM IR regex tables, collective classifiers, debug-loc parsers, and demanglers."""
from __future__ import annotations

import re
import shutil
from typing import Any

from ..common import run_cmd

_DEFINE_HDR_RE = re.compile(r"^define\b[^@]*@(\"[^\"]+\"|[A-Za-z0-9_.$-]+)\s*\(")
_BLOCK_LABEL_RE = re.compile(r'^([A-Za-z0-9_.-]+|"[^"]+"):\s*(?:;.*)?$')
_SSA_DEF_RE = re.compile(r"^\s*(%[A-Za-z0-9_.-]+)\s*=\s*(.+)$")
_SSA_REF_RE = re.compile(r"(?<![A-Za-z0-9_.-])(%[A-Za-z0-9_.-]+)(?![A-Za-z0-9_.-])")
_LABEL_TARGET_RE = re.compile(r'\blabel\s+%("[^"]+"|[A-Za-z0-9_.-]+)')

# True CTA-divergence sources in NVVM LLVM IR (explicitly excludes ctaid/nctaid/ntid/warpsize/uniform loads/alloca)
_CTA_DIV_SOURCE_RE = re.compile(
    r"@llvm\.nvvm\.read\.ptx\.sreg\.(?:tid\.[xyz]|laneid|warpid|nwarpid|lanemask_\w+|clock64?)\b"
    r"|\b(?:atomicrmw|cmpxchg|load\s+atomic|load\s+volatile)\b"
    r'|asm\b[^"\n]*"[^"\n]*%(?:tid\.[xyz]|laneid|warpid|lanemask_\w+|clock64?)\b'
)
# Instructions whose output is CTA-uniform regardless of input divergence
_CTA_UNIFORM_REDUCE_RE = re.compile(
    r"@llvm\.nvvm\.barrier0\.(?:popc|and|or)\b"
    r"|@llvm\.nvvm\.barrier\.cta\.red\.\w+\b"
)
_CTA_BARRIER_IR_RE = re.compile(
    r"@llvm\.nvvm\.barrier0(?:\.(?:popc|and|or))?\b"
    r"|@llvm\.nvvm\.barrier\.cta\.sync(?:\.aligned)?\.(?:all|count)\b"
    r"|@llvm\.nvvm\.barrier\.cta\.red\.\w+\b"
    r"|@llvm\.nvvm\.bar(?:rier)?\.sync\s*\(\s*i32\s+(?:noundef\s+)?0\s*(?:,|\))"
    r'|asm\b[^"\n]*"[^"\n]*\b(?:bar|barrier)(?:\.cta)?\.sync(?:\.aligned)?\s+0(?:\s*,\s*[^;]+)?\s*;'
)
_NAMED_BARRIER_IR_RE = re.compile(
    r"@llvm\.nvvm\.bar(?:rier)?(?:\.cta)?\.(?:sync|arrive)(?:\.aligned)?\b"
    r'|asm\b[^"\n]*"[^"\n]*\b(?:bar|barrier)(?:\.cta)?\.(?:sync|arrive)(?:\.aligned)?\s+(?:[1-9]|1[0-5])\b'
)
_WARP_COLL_FULLMASK_IR_RE = re.compile(
    r"@llvm\.nvvm\.(?:shfl\.sync\.[A-Za-z0-9_.]+|vote\.[A-Za-z0-9_.]+|bar\.warp\.sync|redux\.sync\.[A-Za-z0-9_.]+)"
    r"\s*\([^)]*i32\s+(?:noundef\s+)?-1\b"
)
_WARP_COLL_ANY_IR_RE = re.compile(
    r"@llvm\.nvvm\.(shfl\.sync\.[A-Za-z0-9_.]+|vote\.[A-Za-z0-9_.]+|bar\.warp\.sync|redux\.sync\.[A-Za-z0-9_.]+)"
    r"\s*\(([^)]*)\)"
)
_NAMED_BAR_PTX_RE = re.compile(
    r'asm\b[^"\n]*"[^"\n]*\b(?:bar|barrier)(?:\.cta)?\.(sync|arrive)(?:\.aligned)?\s+([1-9]|1[0-5])\b(?:\s*,\s*(\d+))?'
)
_NAMED_BAR_NVVM_RE = re.compile(
    r"@llvm\.nvvm\.bar(?:rier)?(?:\.cta)?\.(sync|arrive)(?:\.aligned)?\s*\(\s*i32\s+(?:noundef\s+)?([1-9]|1[0-5])\b(?:\s*,\s*i32\s+(?:noundef\s+)?(\d+))?"
)
_FULL_WARP_MASK = 0xFFFFFFFF
_NAMED_BAR_SOURCE_RE = re.compile(r"\b(?:bar|barrier)(?:\.cta)?\.(?:sync|arrive)(?:\.aligned)?\s+(?:[1-9]|1[0-5])\b")


def _parse_ir_call_args(raw_args: str) -> list[str]:
    """Split top-level comma-separated LLVM IR call arguments, stopping at balanced `)`."""
    depth = 0
    arg_buf: list[str] = []
    cur_arg: list[str] = []
    for ch in raw_args:
        if ch == "(":
            depth += 1
            cur_arg.append(ch)
        elif ch == ")":
            if depth == 0:
                break
            depth -= 1
            cur_arg.append(ch)
        elif ch == "," and depth == 0:
            arg_buf.append("".join(cur_arg))
            cur_arg = []
        else:
            cur_arg.append(ch)
    if cur_arg:
        arg_buf.append("".join(cur_arg))
    return arg_buf


def _parse_i32_lit(arg_str: str) -> int | None:
    """Parse an LLVM `i32 [noundef] <lit>` operand into unsigned 32-bit int, else None."""
    m = re.search(r"\bi32\s+(?:noundef\s+)?(-?\d+)\b", arg_str)
    if not m:
        return None
    return int(m.group(1)) & _FULL_WARP_MASK


def _classify_warp_collective(inst: str) -> dict[str, Any] | None:
    """Extract `(intrinsic, mask_lit, mask_arg, src_lit, src_arg, is_redux, is_vote, is_shfl_idx)` from a warp collective call."""
    m = _WARP_COLL_ANY_IR_RE.search(inst)
    if not m:
        return None
    intr = m.group(1)
    args = _parse_ir_call_args(m.group(2))
    if not args:
        return None
    is_redux = intr.startswith("redux.sync.")
    is_vote = intr.startswith("vote.")
    is_shfl = intr.startswith("shfl.sync.")
    is_shfl_idx = intr.startswith("shfl.sync.idx.")
    # Verified on Clang 23.1.7 NVVM IR: redux.sync takes `(val, mask)`; vote/shfl/bar.warp take `mask` as arg 0.
    mask_arg = args[-1] if is_redux else args[0]
    mask_lit = _parse_i32_lit(mask_arg)
    src_arg = args[2] if (is_shfl and len(args) >= 3) else ""
    src_lit = _parse_i32_lit(src_arg) if src_arg else None
    return {
        "intrinsic": intr,
        "mask_arg": mask_arg.strip(),
        "mask_lit": mask_lit,
        "src_arg": src_arg.strip(),
        "src_lit": src_lit,
        "is_redux": is_redux,
        "is_vote": is_vote,
        "is_shfl": is_shfl,
        "is_shfl_idx": is_shfl_idx,
    }


def _extract_lane_guard_mask(
    term_str: str,
    branch_succ_is_true: bool,
    all_defs: dict[str, str],
    tid_regs: set[str],
) -> int | None:
    """Return 32-bit active-lane mask proven by a simple `(tid & 31)` / `and tid, 16` branch guard, else None."""
    m_br = re.match(r"^br\s+i1\s+(%[A-Za-z0-9_.-]+)\b", term_str)
    if not m_br:
        return None
    cond_rhs = all_defs.get(m_br.group(1), "")
    # Clang -O1 lowers `(tid & 31) < 16` to `and i32 %tid, 16; icmp eq %a, 0` (or `ne`).
    m_icmp = re.search(r"\bicmp\s+(eq|ne|ult|ule|ugt|uge|slt|sle|sgt|sge)\s+i\d+\s+(%[A-Za-z0-9_.-]+),\s*(-?\d+)\b", cond_rhs)
    if not m_icmp:
        return None
    pred, op_reg, imm = m_icmp.group(1), m_icmp.group(2), int(m_icmp.group(3))
    op_rhs = all_defs.get(op_reg, "")
    m_and = re.search(r"\band\s+i\d+\s+(%[A-Za-z0-9_.-]+),\s*(-?\d+)\b", op_rhs)
    if not m_and or m_and.group(1) not in tid_regs:
        return None
    raw_and = int(m_and.group(2))
    # Fail closed if the mask touches warp-id bits (>= 5, e.g. `tid & 63`): active lanes then vary by warp.
    if (raw_and & ~31) != 0:
        return None
    and_m = raw_and & 31
    if and_m == 0:
        return None
    u_imm = imm & _FULL_WARP_MASK
    mask_t = 0
    for lane in range(32):
        v = lane & and_m
        if pred == "eq":
            ok = (v == imm)
        elif pred == "ne":
            ok = (v != imm)
        elif pred == "ult":
            ok = (v < u_imm)
        elif pred == "slt":
            ok = (v < imm)
        elif pred == "ule":
            ok = (v <= u_imm)
        elif pred == "sle":
            ok = (v <= imm)
        elif pred == "ugt":
            ok = (v > u_imm)
        elif pred == "sgt":
            ok = (v > imm)
        elif pred == "uge":
            ok = (v >= u_imm)
        else:
            ok = (v >= imm)
        if ok:
            mask_t |= (1 << lane)
    return mask_t if branch_succ_is_true else ((~mask_t) & _FULL_WARP_MASK)


def _extract_named_barrier_info(inst: str) -> tuple[str, int, int | None] | None:
    """Parse `(op, bar_id, cnt_or_none)` from literal named `bar.sync`/`bar.arrive` IR/inline-PTX."""
    for pat in (_NAMED_BAR_PTX_RE, _NAMED_BAR_NVVM_RE):
        m = pat.search(inst)
        if m:
            cnt = int(m.group(3)) if m.group(3) is not None else None
            return m.group(1), int(m.group(2)), cnt
    return None
_DBG_REF_RE = re.compile(r"!dbg\s+!(\d+)")
_DI_LOC_RE = re.compile(r"^!(\d+)\s*=\s*(?:distinct\s+)?!DILocation\((.+)\)\s*$")
_DI_SUBPROG_RE = re.compile(r"^!(\d+)\s*=\s*(?:distinct\s+)?!DISubprogram\((.+)\)\s*$")
_DI_LEXBLOCK_RE = re.compile(r"^!(\d+)\s*=\s*(?:distinct\s+)?!DILexicalBlock(?:File)?\((.+)\)\s*$")
_DI_FILE_RE = re.compile(r'^!(\d+)\s*=\s*!DIFile\(filename:\s*"([^"]*)"(?:,\s*directory:\s*"([^"]*)")?')


def _demangle_list(names: list[str]) -> dict[str, str]:
    uniq = sorted({n for n in names if n})
    if not uniq:
        return {}
    cppfilt = shutil.which("c++filt")
    if not cppfilt:
        return {n: n for n in uniq}
    try:
        res = run_cmd([cppfilt], input_text="\n".join(uniq) + "\n", timeout=10)
        if res.returncode == 0:
            lines = res.stdout.splitlines()
            if len(lines) == len(uniq):
                return dict(zip(uniq, lines, strict=True))
    except Exception:
        pass
    return {n: n for n in uniq}


def _parse_ir_debug_locs(ll_text: str) -> dict[str, tuple[str, int]]:
    """Map LLVM metadata IDs (`!42`) to outermost user `(filename, line)` following `inlinedAt:` chains."""
    files: dict[str, str] = {}
    scope_file: dict[str, str] = {}
    scope_parent: dict[str, str] = {}
    raw_locs: dict[str, tuple[int, str, str]] = {}

    for ln in ll_text.splitlines():
        if not ln.startswith("!"):
            continue
        mf = _DI_FILE_RE.match(ln)
        if mf:
            files[mf.group(1)] = mf.group(2)
            continue
        ms = _DI_SUBPROG_RE.match(ln) or _DI_LEXBLOCK_RE.match(ln)
        if ms:
            body = ms.group(2)
            m_f = re.search(r"file:\s*!(\d+)", body)
            m_sc = re.search(r"scope:\s*!(\d+)", body)
            if m_f:
                scope_file[ms.group(1)] = m_f.group(1)
            if m_sc:
                scope_parent[ms.group(1)] = m_sc.group(1)
            continue
        ml = _DI_LOC_RE.match(ln)
        if ml:
            body = ml.group(2)
            m_l = re.search(r"line:\s*(\d+)", body)
            m_sc = re.search(r"scope:\s*!(\d+)", body)
            m_in = re.search(r"inlinedAt:\s*!(\d+)", body)
            if m_l:
                raw_locs[ml.group(1)] = (
                    int(m_l.group(1)),
                    m_sc.group(1) if m_sc else "",
                    m_in.group(1) if m_in else "",
                )

    def _resolve_file(sc: str) -> str:
        seen: set[str] = set()
        cur = sc
        while cur and cur not in seen:
            seen.add(cur)
            if cur in scope_file:
                return files.get(scope_file[cur], "")
            cur = scope_parent.get(cur, "")
        return ""

    from ..file_routing import host_paths_cfg
    sys_prefixes = tuple(str(x) for x in (host_paths_cfg().get("system_header_prefixes") or ()))
    locs: dict[str, tuple[str, int]] = {}
    for lid in raw_locs:
        cur = lid
        seen: set[str] = set()
        best = ("", 0)
        while cur and cur not in seen and cur in raw_locs:
            seen.add(cur)
            line_no, sc, inl = raw_locs[cur]
            fname = _resolve_file(sc)
            best = (fname, line_no)
            if fname and "__clang_cuda" not in fname and not fname.startswith(sys_prefixes):
                break
            if not inl:
                break
            cur = inl
        locs[lid] = best
    return locs


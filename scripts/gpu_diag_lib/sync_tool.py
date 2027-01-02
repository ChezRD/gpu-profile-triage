"""Static CUDA CTA barrier-divergence & ITS warp-uniformity analyzer via Clang LLVM SSA IR (`gpu_diag.py sync-check`).

Compiles device code to post-inlining SSA LLVM IR (`clang -x cuda --cuda-device-only -O1 -S -emit-llvm`)
and runs exact Sampaio-style GPU CTA-uniformity + Cooper-Harvey-Kennedy post-dominator control-dependence
analysis directly on the IR CFG. Avoids LLVM `NVPTXTTI`'s false-positive divergence taint on `ctaid.*`,
`ntid.*`, `byval` kernel arguments, and uniform-pointer loads while remaining CFG-complete across inlined
helpers, early returns, and thread-dependent loops.
"""
from __future__ import annotations

import os
import re
import shutil
import tempfile
import time
from collections import deque
from pathlib import Path
from typing import Any

from .common import find_nvidia_bin_optional, get_work_tmp_root, run_cmd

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
            if fname and "__clang_cuda" not in fname and not fname.startswith(("/usr/", "/opt/cuda/")):
                break
            if not inl:
                break
            cur = inl
        locs[lid] = best
    return locs


def _compute_postdom_and_ipdom(
    block_order: list[str],
    block_succs: dict[str, list[str]],
    block_term: dict[str, str],
) -> tuple[dict[str, set[str]], dict[str, str | None], dict[str, list[str]]]:
    """Compute exact post-dominators and immediate post-dominators via Cooper-Harvey-Kennedy iteration.

    Excludes `unreachable` dead-end blocks from `__EXIT__` so impossible `switch` default arms
    never collapse the post-dominator tree of enclosing loops.
    """
    exit_node = "__EXIT__"
    all_nodes = set(block_order) | {exit_node}
    succs: dict[str, list[str]] = {}
    preds: dict[str, list[str]] = {n: [] for n in all_nodes}
    for b in block_order:
        term = block_term.get(b, "")
        s_list = [s for s in block_succs.get(b, []) if s in all_nodes]
        if s_list:
            succs[b] = s_list
        elif term.startswith("unreachable"):
            succs[b] = []
        else:
            succs[b] = [exit_node]
        for s in succs[b]:
            preds[s].append(b)
    succs[exit_node] = []

    # Reverse BFS from __EXIT__ to ignore unreachable dead-end branches in post-dominator intersections
    can_reach_exit: set[str] = {exit_node}
    rq: deque[str] = deque([exit_node])
    while rq:
        u = rq.popleft()
        for p in preds.get(u, []):
            if p not in can_reach_exit:
                can_reach_exit.add(p)
                rq.append(p)

    pdom: dict[str, set[str]] = {b: set(can_reach_exit) for b in block_order if b in can_reach_exit}
    pdom[exit_node] = {exit_node}
    rev_order = [b for b in reversed(block_order) if b in can_reach_exit]
    changed = True
    while changed:
        changed = False
        for b in rev_order:
            s_sets = [pdom[s] for s in succs[b] if s in can_reach_exit]
            new_p = ({b} | set.intersection(*s_sets)) if s_sets else {b}
            if new_p != pdom[b]:
                pdom[b] = new_p
                changed = True

    ipdom: dict[str, str | None] = {}
    for b in block_order:
        if b not in pdom:
            ipdom[b] = None
            continue
        strict_p = pdom[b] - {b}
        imm: str | None = None
        for cand in strict_p:
            if pdom[cand] == strict_p:
                imm = cand
                break
        ipdom[b] = imm
    return pdom, ipdom, succs


def _compute_divergent_regions(
    block_succs: dict[str, list[str]],
    ipdom: dict[str, str | None],
    divergent_branches: set[str],
) -> tuple[dict[str, set[str]], set[str]]:
    """Return `(ctrl_by_block, join_blocks)` for all blocks controlled by `divergent_branches`."""
    exit_node = "__EXIT__"
    ctrl_by_block: dict[str, set[str]] = {}
    join_blocks: set[str] = set()
    for db in divergent_branches:
        stop = ipdom.get(db)
        if stop and stop != exit_node:
            join_blocks.add(stop)
        q: deque[str] = deque()
        visited: set[str] = set()
        for s in block_succs.get(db, []):
            if s != stop and s != exit_node and s not in visited:
                visited.add(s)
                q.append(s)
        while q:
            u = q.popleft()
            ctrl_by_block.setdefault(u, set()).add(db)
            for nxt in block_succs.get(u, []):
                if nxt != stop and nxt != exit_node and nxt not in visited:
                    visited.add(nxt)
                    q.append(nxt)
    return ctrl_by_block, join_blocks


def _propagate_divergence(
    block_order: list[str],
    block_insts: dict[str, list[str]],
    block_term: dict[str, str],
    norm_succs: dict[str, list[str]],
    ipdom: dict[str, str | None],
    all_defs: dict[str, str],
    seed_div_vals: set[str],
    *,
    ignore_warp_uniform: bool = False,
    tid_regs: set[str] | None = None,
    warp_regs: set[str] | None = None,
    cta_div_vals_hint: set[str] | None = None,
) -> tuple[set[str], set[str], dict[str, set[str]], set[str]]:
    """Run SSA data + post-dominator control-dependence divergence fixed point.

    When `ignore_warp_uniform=True`, branches provably uniform within each 32-lane warp
    (`wid == 0`, `q_h < n_q_heads`, `redux.sync > 0`) do NOT enter `div_branches` and do NOT
    taint inner loop-induction PHIs as lane-divergent (strictly modeling the 3-level lattice
    `CTA_UNIFORM < WARP_UNIFORM < LANE_DIVERGENT`).
    """
    div_vals = set(seed_div_vals)
    div_branches: set[str] = set()
    ctrl_map: dict[str, set[str]] = {}
    join_blocks: set[str] = set()
    t_r = tid_regs or set()
    w_r = warp_regs or set()
    hint_vals = cta_div_vals_hint if cta_div_vals_hint is not None else div_vals

    for _ in range(len(block_order) + 8):
        prev_v = len(div_vals)
        prev_b = len(div_branches)

        dp_changed = True
        while dp_changed:
            dp_changed = False
            for reg, rhs in all_defs.items():
                if reg in div_vals:
                    continue
                if _CTA_UNIFORM_REDUCE_RE.search(rhs):
                    continue
                if ignore_warp_uniform and reg in w_r:
                    continue
                if any(ref in div_vals for ref in _SSA_REF_RE.findall(rhs)):
                    div_vals.add(reg)
                    dp_changed = True

        for blk, term in block_term.items():
            if blk in div_branches:
                continue
            if term.startswith(("br i1 ", "switch ")):
                m_c = re.match(r"^(?:br\s+i1|switch\s+i\d+)\s+(%[A-Za-z0-9_.-]+)\b", term)
                if m_c and m_c.group(1) in div_vals:
                    if ignore_warp_uniform and _is_branch_warp_uniform(term, all_defs, hint_vals | div_vals, t_r, w_r):
                        continue
                    div_branches.add(blk)

        ctrl_map, join_blocks = _compute_divergent_regions(norm_succs, ipdom, div_branches)
        for jb in join_blocks:
            for inst in block_insts.get(jb, []):
                if " = phi " not in inst:
                    continue
                m_p = _SSA_DEF_RE.match(inst)
                if m_p and m_p.group(1) not in div_vals and not (ignore_warp_uniform and m_p.group(1) in w_r):
                    div_vals.add(m_p.group(1))
        for cb in ctrl_map:
            for inst in block_insts.get(cb, []):
                if " = phi " not in inst:
                    continue
                m_p = _SSA_DEF_RE.match(inst)
                if m_p and m_p.group(1) not in div_vals and not (ignore_warp_uniform and m_p.group(1) in w_r):
                    div_vals.add(m_p.group(1))

        if len(div_vals) == prev_v and len(div_branches) == prev_b:
            break
    return div_vals, div_branches, ctrl_map, join_blocks


def _build_warp_uniform_sets(all_defs: dict[str, str], div_vals: set[str] | None = None) -> tuple[set[str], set[str]]:
    """Identify SSA registers holding `tid.x` vs warp-uniform values.

    Warp-uniform sources (strictly distinct from `cta_uniform` — NEVER removed from `div_vals`):
      - `warpid`, `tid.x >> k` (`k >= 5`), `tid.x & M` (`(M & 31) == 0`), `tid.x / K` (`K > 0 && K % 32 == 0`);
      - LLVM-folded shifts+masks on `tid.x` (e.g. `(tid >> 5) * 4` -> `lshr 3` + `and 124`,
        `(tid >> 5) * 64` -> `shl 1` + `and -64`, including `zext`/`sext` 64-bit widening);
      - full-mask `redux.sync.*`, `vote.*`, and broadcast `shfl.sync.idx.*` with warp-uniform/literal `src_lane`.
    """
    tid_regs: set[str] = set()
    warp_regs: set[str] = set()
    div_set = div_vals if div_vals is not None else set()
    # Map SSA reg -> signed shift `d` of `tid.x` (`d == 0` raw/widened tid.x, `d < 0` monotonic right-shift,
    # `d > 0` monotonic left-shift). Lane bits [0..4] occupy `lane_mask = (31 << d) if d >= 0 else (31 >> -d)`.
    tid_shift: dict[str, int] = {}
    for reg, rhs in all_defs.items():
        if "@llvm.nvvm.read.ptx.sreg.tid.x" in rhs:
            tid_regs.add(reg)
            tid_shift[reg] = 0
        elif "@llvm.nvvm.read.ptx.sreg.warpid" in rhs:
            warp_regs.add(reg)
    _warp_prop_op_re = re.compile(
        r"^(?:add|sub|mul|shl|lshr|ashr|udiv|sdiv|urem|srem|zext|sext|trunc|"
        r"and|or|xor|icmp|fcmp|select|sitofp|uitofp|fptosi|fptoui|fpext|fptrunc|"
        r"fadd|fsub|fmul|fdiv|fneg|bitcast|getelementptr)\b"
    )
    _bfly_shfl_re = re.compile(
        r"@llvm\.nvvm\.shfl\.sync\.bfly\.(?:i32|f32)\(\s*i32\s+(-?\d+)\s*,\s*(?:i32|float)\s+(%[A-Za-z0-9_.-]+)\s*,\s*i32\s+(\d+)\s*,\s*i32\s+(\d+)\s*\)"
    )
    _bfly_bin_re = re.compile(
        r"^(fadd|add|and|or|xor)\s+(?:[a-z]+\s+)*(?:i32|float)\s+(%[A-Za-z0-9_.-]+)\s*,\s*(%[A-Za-z0-9_.-]+)\b"
    )
    _bfly_call_re = re.compile(
        r"@llvm\.(maxnum|minnum|smax|smin|umax|umin)\.(?:i32|f32)\(\s*(?:i32|float)\s+(%[A-Za-z0-9_.-]+)\s*,\s*(?:i32|float)\s+(%[A-Za-z0-9_.-]+)\s*\)"
    )
    # Map shfl_reg -> (src_reg, step) for full-mask clamp=31 butterfly shuffles
    bfly_shfl_src: dict[str, tuple[str, int]] = {}
    for reg, rhs in all_defs.items():
        mb = _bfly_shfl_re.search(rhs)
        if mb and ((int(mb.group(1)) & 0xFFFFFFFF) == _FULL_WARP_MASK) and int(mb.group(4)) == 31:
            step = int(mb.group(3))
            if step in (1, 2, 4, 8, 16):
                bfly_shfl_src[reg] = (mb.group(2), step)
    # Map reg -> (op_kind, bitmask of completed butterfly steps in {1,2,4,8,16})
    bfly_state: dict[str, tuple[str, int]] = {}
    # Pre-index fcmp/icmp comparing (a, b) for select-based min/max butterfly reductions
    cmp_pair: dict[str, tuple[str, str, str]] = {}
    _cmp_re = re.compile(
        r"^(fcmp|icmp)\s+(?:[a-z]+\s+)*([a-z]+)\s+(?:i32|float)\s+(%[A-Za-z0-9_.-]+)\s*,\s*(%[A-Za-z0-9_.-]+)\b"
    )
    _sel_re = re.compile(
        r"^select\s+(?:[a-z]+\s+)*i1\s+(%[A-Za-z0-9_.-]+)\s*,\s*(?:i32|float)\s+(%[A-Za-z0-9_.-]+)\s*,\s*(?:i32|float)\s+(%[A-Za-z0-9_.-]+)\b"
    )
    for reg, rhs in all_defs.items():
        mc = _cmp_re.match(rhs)
        if mc:
            cmp_pair[reg] = (f"{mc.group(1)}.{mc.group(2)}", mc.group(3), mc.group(4))
    changed = True
    while changed:
        changed = False
        for reg, rhs in all_defs.items():
            if reg in warp_regs:
                continue
            # Full 5-stage butterfly reduction (steps 16, 8, 4, 2, 1 with mask=-1, clamp=31):
            # all 32 lanes compute the same associative-commutative reduction value -> warp-uniform.
            bfly_hit: tuple[str, str, str] | None = None
            m_bb = _bfly_bin_re.match(rhs)
            if m_bb:
                bfly_hit = (m_bb.group(1), m_bb.group(2), m_bb.group(3))
            else:
                m_bc = _bfly_call_re.search(rhs)
                if m_bc:
                    bfly_hit = (m_bc.group(1), m_bc.group(2), m_bc.group(3))
                else:
                    m_sel = _sel_re.match(rhs)
                    if m_sel and m_sel.group(1) in cmp_pair:
                        ck, ca, cb = cmp_pair[m_sel.group(1)]
                        sa, sb = m_sel.group(2), m_sel.group(3)
                        if {sa, sb} == {ca, cb}:
                            bfly_hit = (f"sel.{ck}", sa, sb)
            if bfly_hit is not None:
                op_k, a_r, b_r = bfly_hit
                pair = None
                if b_r in bfly_shfl_src and bfly_shfl_src[b_r][0] == a_r:
                    pair = (a_r, bfly_shfl_src[b_r][1])
                elif a_r in bfly_shfl_src and bfly_shfl_src[a_r][0] == b_r:
                    pair = (b_r, bfly_shfl_src[a_r][1])
                if pair is not None:
                    src_r, step = pair
                    prev_op, prev_mask = bfly_state.get(src_r, (op_k, 0))
                    new_mask = (prev_mask | step) if prev_op == op_k else step
                    if bfly_state.get(reg) != (op_k, new_mask):
                        bfly_state[reg] = (op_k, new_mask)
                        changed = True
                    if new_mask == 31:
                        warp_regs.add(reg)
                        changed = True
                        continue
            # Widening `zext`/`sext` of `tid.x` or right-shifted `tid.x` preserves lane bit positions
            # (`tid.x < 1024`, so sign bit of `i16+` is 0).
            m_ext = re.match(
                r"^(zext|sext)\s+(?:nneg\s+)?i(\d+)\s+(%[A-Za-z0-9_.-]+)\s+to\s+i(\d+)\b",
                rhs,
            )
            if m_ext and m_ext.group(3) in tid_shift:
                ext_op, src_w, src_r = m_ext.group(1), int(m_ext.group(2)), m_ext.group(3)
                src_d = tid_shift[src_r]
                if ext_op == "zext" or (src_d <= 0 and src_w >= 16):
                    if src_d == 0 and reg not in tid_regs:
                        tid_regs.add(reg)
                        changed = True
                    if reg not in tid_shift:
                        tid_shift[reg] = src_d
                        changed = True
            # Monotonic right-shift of `tid.x` (never reverse a prior `shl`, which could sign-extend lane bits)
            m_rsh = re.search(
                r"\b(lshr|ashr)\s+(?:exact\s+)?i(\d+)\s+(%[A-Za-z0-9_.-]+),\s*(\d+)\b",
                rhs,
            )
            if m_rsh and m_rsh.group(3) in tid_shift:
                rsh_op, rsh_w, src_r, sh = m_rsh.group(1), int(m_rsh.group(2)), m_rsh.group(3), int(m_rsh.group(4))
                src_d = tid_shift[src_r]
                if src_d <= 0 and (rsh_op == "lshr" or rsh_w >= 16):
                    new_d = src_d - sh
                    if new_d <= -5:
                        warp_regs.add(reg)
                        changed = True
                        continue
                    if reg not in tid_shift or new_d < tid_shift[reg]:
                        tid_shift[reg] = new_d
                        changed = True
            # Monotonic left-shift of `tid.x` (`(tid >> 5) * 64` -> `shl %tid, 1` + `and -64`)
            m_lsh = re.search(
                r"\bshl\s+(?:(?:nuw|nsw)\s+)*i(\d+)\s+(%[A-Za-z0-9_.-]+),\s*(\d+)\b",
                rhs,
            )
            if m_lsh and m_lsh.group(2) in tid_shift:
                lsh_w, src_r, sh = int(m_lsh.group(1)), m_lsh.group(2), int(m_lsh.group(3))
                src_d = tid_shift[src_r]
                if src_d >= 0:
                    new_d = src_d + sh
                    if new_d >= lsh_w:
                        warp_regs.add(reg)
                        changed = True
                        continue
                    if reg not in tid_shift:
                        tid_shift[reg] = new_d
                        changed = True
            m_and = re.search(r"\band\s+i(\d+)\s+(%[A-Za-z0-9_.-]+),\s*(-?\d+)\b", rhs)
            if m_and and m_and.group(2) in tid_shift:
                and_w, src_r, mask_v = int(m_and.group(1)), m_and.group(2), int(m_and.group(3))
                src_d = tid_shift[src_r]
                lane_mask = ((31 << src_d) if src_d >= 0 else (31 >> (-src_d))) & ((1 << and_w) - 1)
                if (mask_v & lane_mask) == 0:
                    warp_regs.add(reg)
                    changed = True
                    continue
            m_div = re.search(r"\b(?:sdiv|udiv)\s+(?:exact\s+)?i\d+\s+(%[A-Za-z0-9_.-]+),\s*(\d+)\b", rhs)
            if m_div and m_div.group(1) in tid_regs:
                dv = int(m_div.group(2))
                if dv > 0 and (dv % 32) == 0:
                    warp_regs.add(reg)
                    changed = True
                    continue
            wc = _classify_warp_collective(rhs)
            if wc is not None and wc["mask_lit"] == _FULL_WARP_MASK:
                if wc["is_redux"] or wc["is_vote"]:
                    warp_regs.add(reg)
                    changed = True
                    continue
                if wc["is_shfl_idx"]:
                    src_refs = _SSA_REF_RE.findall(wc["src_arg"])
                    if wc["src_lit"] is not None or all((sr in warp_regs) or (sr not in div_set) for sr in src_refs):
                        warp_regs.add(reg)
                        changed = True
                        continue
            # Preserve warp-uniformity ONLY if every divergent operand is itself warp-uniform (never `warp + lane`!).
            # Non-volatile, non-atomic loads from a warp-uniform address also yield a warp-uniform value.
            refs = _SSA_REF_RE.findall(rhs)
            is_uniform_load = rhs.startswith("load ") and ("volatile" not in rhs) and ("atomic" not in rhs)
            if (
                any(r in warp_regs for r in refs)
                and (_warp_prop_op_re.match(rhs) or is_uniform_load)
                and all((r in warp_regs) or (r not in tid_regs and r not in div_set) for r in refs)
            ):
                warp_regs.add(reg)
                changed = True
    return tid_regs, warp_regs


def _is_branch_warp_uniform(
    term_str: str,
    all_defs: dict[str, str],
    div_vals: set[str],
    tid_regs: set[str],
    warp_regs: set[str],
) -> bool:
    """Return True if a divergent branch condition depends ONLY on warp-uniform expressions (`tid >> 5`, `tid < 32*k`)."""
    m_br = re.search(r"\b(?:br\s+i1|switch\s+i\d+)\s+(%[A-Za-z0-9_.-]+)\b", term_str)
    if not m_br:
        return False
    root_cond = m_br.group(1)

    # Walk backward through SSA defs of divergent operands used by `root_cond`
    q: deque[str] = deque([root_cond])
    seen: set[str] = {root_cond}
    saw_warp_proof = False
    while q:
        r = q.popleft()
        if r in warp_regs:
            saw_warp_proof = True
            continue
        rhs = all_defs.get(r)
        if rhs is None:
            if r in div_vals:
                return False
            continue
        # Folded LLVM compare: strict boundary (`ult/uge/slt/sge %tid, 32*k`) vs inclusive (`ule/ugt/sle/sgt %tid, 32*k - 1`)
        m_cmp = re.search(
            r"\bicmp\s+(?:samesign\s+)?(ult|uge|ule|ugt|slt|sge|sle|sgt)\s+i\d+\s+(%[A-Za-z0-9_.-]+),\s*(\d+)\b",
            rhs,
        )
        if m_cmp and m_cmp.group(2) in tid_regs:
            pred = m_cmp.group(1)
            imm = int(m_cmp.group(3))
            is_warp_aligned = (
                (imm > 0 and (imm % 32) == 0)
                if pred in ("ult", "uge", "slt", "sge")
                else (((imm + 1) % 32) == 0)
            )
            if is_warp_aligned:
                saw_warp_proof = True
                continue
            return False
        if r in tid_regs or _CTA_DIV_SOURCE_RE.search(rhs):
            return False
        if re.search(r"\bphi\b", rhs) and r in div_vals:
            return False
        # Inspect divergent operands
        for ref in _SSA_REF_RE.findall(rhs):
            if ref in div_vals and ref not in seen:
                seen.add(ref)
                q.append(ref)
    return saw_warp_proof


def analyze_llvm_ir_sync(
    ll_text: str,
    *,
    kernel_regex: str | None = None,
    strict_warp: bool = False,
    block_threads: int | None = None,
) -> dict[str, Any]:
    """Parse post-inlining LLVM IR `.ll` and detect CTA barrier divergence and non-warp-uniform collectives."""
    k_pat = re.compile(kernel_regex) if kernel_regex else None
    dbg_locs = _parse_ir_debug_locs(ll_text)

    # Extract function bodies from `.ll`
    fn_bodies: list[tuple[str, bool, str, list[str]]] = []
    cur_fn: str | None = None
    cur_is_kernel = False
    cur_hdr = ""
    cur_lines: list[str] = []
    in_fn = False

    for raw in ll_text.splitlines():
        if not in_fn:
            m_def = _DEFINE_HDR_RE.match(raw)
            if m_def and raw.rstrip().endswith("{"):
                cur_fn = m_def.group(1).strip('"')
                cur_is_kernel = ("ptx_kernel" in raw)
                cur_hdr = raw
                cur_lines = []
                in_fn = True
            continue
        if raw.startswith("}"):
            if cur_fn is not None:
                fn_bodies.append((cur_fn, cur_is_kernel, cur_hdr, cur_lines))
            cur_fn = None
            cur_hdr = ""
            cur_lines = []
            in_fn = False
            continue
        cur_lines.append(raw)

    dmap = _demangle_list([fn for fn, _, _, _ in fn_bodies])
    _ir_call_re = re.compile(r"\b(?:(?:tail|musttail|notail)\s+)?(?:call|invoke)\b[^@]*@(?:\"([^\"]+)\"|([A-Za-z0-9_.$]+))\s*\((.*)\)")
    fn_names_set = {fn for fn, _, _, _ in fn_bodies}
    direct_callees: dict[str, set[str]] = {fn: set() for fn in fn_names_set}
    trans_cta_bar: set[str] = set()
    trans_warp_coll: set[str] = set()
    fn_param_regs: dict[str, list[str]] = {}

    for fn, _, hdr, lines in fn_bodies:
        # Parse parameter SSA names from `define ... @fn(i32 %a, ptr %b)` (or positional `%0`, `%1` for unnamed params)
        p_m = re.search(r"@(?:\"[^\"]+\"|[A-Za-z0-9_.$]+)\s*\(([^)]*)\)", hdr)
        params_list: list[str] = []
        if p_m and p_m.group(1).strip():
            unnamed_idx = 0
            for part in p_m.group(1).split(","):
                m_reg = re.search(r"(%[A-Za-z0-9_.-]+)\s*$", part.strip())
                if m_reg:
                    params_list.append(m_reg.group(1))
                else:
                    params_list.append(f"%{unnamed_idx}")
                    unnamed_idx += 1
        fn_param_regs[fn] = params_list
        for raw in lines:
            s = raw.strip()
            if _CTA_BARRIER_IR_RE.search(s):
                trans_cta_bar.add(fn)
            if _WARP_COLL_FULLMASK_IR_RE.search(s):
                trans_warp_coll.add(fn)
            mc = _ir_call_re.search(s)
            if mc:
                callee = mc.group(1) or mc.group(2) or ""
                if callee in fn_names_set:
                    direct_callees[fn].add(callee)

    # Fixed-point transitive barrier/warp-collective call-graph propagation
    cg_changed = True
    while cg_changed:
        cg_changed = False
        for fn, callees in direct_callees.items():
            if fn not in trans_cta_bar and any(c in trans_cta_bar for c in callees):
                trans_cta_bar.add(fn)
                cg_changed = True
            if fn not in trans_warp_coll and any(c in trans_warp_coll for c in callees):
                trans_warp_coll.add(fn)
                cg_changed = True

    # Determine root functions + reachable barrier-bearing `__noinline__` helpers
    selected_roots: set[str] = set()
    for fn, is_kernel, _, _ in fn_bodies:
        disp = dmap.get(fn, fn)
        if k_pat:
            if k_pat.search(fn) or k_pat.search(disp):
                selected_roots.add(fn)
        elif is_kernel:
            selected_roots.add(fn)

    reachable_fns: set[str] = set(selected_roots)
    r_queue = list(selected_roots)
    while r_queue:
        cur_f = r_queue.pop()
        for callee in direct_callees.get(cur_f, ()):
            if callee not in reachable_fns:
                reachable_fns.add(callee)
                r_queue.append(callee)

    analyzed_targets = selected_roots | (reachable_fns & (trans_cta_bar | trans_warp_coll))
    # Map callee -> set of parameter indices receiving divergent arguments from callers
    div_param_indices: dict[str, set[int]] = {}
    target_bodies = [item for item in fn_bodies if item[0] in analyzed_targets]

    # Run up to 2 passes so divergent caller arguments propagate into reachable `__noinline__` helpers
    for _pass_idx in range(2):
        prev_div_params = sum(len(v) for v in div_param_indices.values())
        functions: list[dict[str, Any]] = []
        findings: list[dict[str, Any]] = []
        cta_div_cnt = 0
        warp_warn_cnt = 0

        for mangled, _is_kernel, _hdr, lines in target_bodies:
            disp = dmap.get(mangled, mangled)

            # Parse basic blocks & instructions (entry block may have no explicit label)
            block_order: list[str] = []
            block_insts: dict[str, list[str]] = {}
            block_succs: dict[str, list[str]] = {}
            block_term: dict[str, str] = {}
            all_defs: dict[str, str] = {}
            cur_blk = "__ENTRY__"
            block_order.append(cur_blk)
            block_insts[cur_blk] = []
            block_succs[cur_blk] = []

            for raw in lines:
                s = raw.strip()
                if not s or s.startswith(";"):
                    continue
                mb = _BLOCK_LABEL_RE.match(s)
                if mb:
                    lbl = mb.group(1).strip('"')
                    if not block_insts[cur_blk] and cur_blk == "__ENTRY__":
                        block_order[0] = lbl
                        block_insts[lbl] = block_insts.pop("__ENTRY__")
                        block_succs[lbl] = block_succs.pop("__ENTRY__")
                    elif lbl not in block_insts:
                        block_order.append(lbl)
                        block_insts[lbl] = []
                        block_succs[lbl] = []
                    cur_blk = lbl
                    continue
                block_insts[cur_blk].append(s)
                m_def = _SSA_DEF_RE.match(s)
                if m_def:
                    all_defs[m_def.group(1)] = m_def.group(2)
                if s.startswith(("br ", "switch ", "ret ", "unreachable")):
                    block_term[cur_blk] = s
                    if s.startswith(("br ", "switch ")):
                        block_succs[cur_blk].extend(t.strip('"') for t in _LABEL_TARGET_RE.findall(s))
                elif s.startswith("i") and ", label %" in s:
                    # Multiline `switch` arm: `i32 0, label %bb`
                    block_succs[cur_blk].extend(t.strip('"') for t in _LABEL_TARGET_RE.findall(s))

            # Exact post-dominator tree
            _, ipdom, norm_succs = _compute_postdom_and_ipdom(block_order, block_succs, block_term)

            # Iterative CTA divergence fixed point (data + control-dependence phi + caller divergent args)
            seed_div: set[str] = set()
            p_regs = fn_param_regs.get(mangled, [])
            for p_idx in div_param_indices.get(mangled, ()):
                if 0 <= p_idx < len(p_regs):
                    seed_div.add(p_regs[p_idx])
            for reg, rhs in all_defs.items():
                if _CTA_DIV_SOURCE_RE.search(rhs):
                    seed_div.add(reg)

            div_vals, div_branches, ctrl_map, _join_blocks = _propagate_divergence(
                block_order, block_insts, block_term, norm_succs, ipdom, all_defs, seed_div,
            )

            # Propagate divergent call-site arguments into reachable `__noinline__` helpers
            for blk in block_order:
                for inst in block_insts.get(blk, []):
                    mc = _ir_call_re.search(inst)
                    if not mc:
                        continue
                    callee = mc.group(1) or mc.group(2) or ""
                    if callee not in analyzed_targets:
                        continue
                    arg_buf = _parse_ir_call_args(mc.group(3))
                    for ai, a_txt in enumerate(arg_buf):
                        if any(ref in div_vals for ref in _SSA_REF_RE.findall(a_txt)):
                            div_param_indices.setdefault(callee, set()).add(ai)

            tid_regs, warp_regs = _build_warp_uniform_sets(all_defs, div_vals)
            # Separate 3-level lattice pass for lane divergence (warp-uniform branches like `q_h < n_q_heads`
            # remain CTA-divergent for `__syncthreads()` above, but MUST NOT taint inner loop PHIs for warp ops).
            _lane_div_vals, lane_div_branches, lane_ctrl_map, _lane_joins = _propagate_divergence(
                block_order,
                block_insts,
                block_term,
                norm_succs,
                ipdom,
                all_defs,
                seed_div - warp_regs,
                ignore_warp_uniform=True,
                tid_regs=tid_regs,
                warp_regs=warp_regs,
                cta_div_vals_hint=div_vals,
            )
            cta_bar_hits: list[dict[str, Any]] = []
            warp_coll_hits: list[dict[str, Any]] = []
            warp_mask_hits: list[dict[str, Any]] = []
            named_bar_records: list[dict[str, Any]] = []
            named_bar_div = 0
            saw_any_warp_coll = False

            # Map `(cb, blk)` -> proven active-lane mask when a direct single-branch `and %tid, K` guard dominates `blk`
            guard_lane_mask_by_blk: dict[str, int] = {}
            for cb in lane_div_branches:
                c_succs = norm_succs.get(cb, [])
                if len(c_succs) != 2:
                    continue
                stop_b = ipdom.get(cb)
                for s_idx, s_blk in enumerate(c_succs):
                    if s_blk == stop_b or s_blk == "__EXIT__":
                        continue
                    lm = _extract_lane_guard_mask(block_term.get(cb, ""), s_idx == 0, all_defs, tid_regs)
                    if lm is not None:
                        guard_lane_mask_by_blk[s_blk] = guard_lane_mask_by_blk.get(s_blk, _FULL_WARP_MASK) & lm

            for blk in block_order:
                ctrls = ctrl_map.get(blk)
                lane_ctrls = lane_ctrl_map.get(blk)
                all_ctrls_warp_uniform = not bool(lane_ctrls)
                for inst in block_insts.get(blk, []):
                    m_dbg = _DBG_REF_RE.search(inst)
                    f_loc, l_loc = dbg_locs.get(m_dbg.group(1), ("", 0)) if m_dbg else ("", 0)
                    nb_info = _extract_named_barrier_info(inst)
                    if nb_info is not None:
                        nb_op, nb_id, nb_cnt = nb_info
                        named_bar_records.append({
                            "op": nb_op, "id": nb_id, "cnt": nb_cnt,
                            "divergent": bool(ctrls),
                            "warp_uniform": all_ctrls_warp_uniform,
                            "file": f_loc, "line": l_loc, "ir": inst[:180],
                        })
                    wc = _classify_warp_collective(inst)
                    if wc is not None:
                        saw_any_warp_coll = True
                        m_lit = wc["mask_lit"]
                        if m_lit is not None and m_lit != _FULL_WARP_MASK:
                            if wc["is_shfl_idx"] and wc["src_lit"] is not None:
                                sl = wc["src_lit"] & 31
                                if ((m_lit >> sl) & 1) == 0:
                                    warp_mask_hits.append({
                                        "rule": "WARP_SHFL_SRC_OUT_OF_MASK",
                                        "severity": "HIGH",
                                        "file": f_loc, "line": l_loc, "ir": inst[:180],
                                        "message": (
                                            f"`{wc['intrinsic']}` in `{disp}` reads src_lane={sl} outside literal mask "
                                            f"0x{m_lit:08X} (UB / stale lane read under Volta+ ITS)"
                                        ),
                                    })
                            if lane_ctrls and not all_ctrls_warp_uniform:
                                active_m = guard_lane_mask_by_blk.get(blk)
                                if active_m is not None and (active_m & ~m_lit) != 0:
                                    warp_mask_hits.append({
                                        "rule": "WARP_PARTIAL_MASK_DIVERGENT",
                                        "severity": "HIGH" if strict_warp else "MEDIUM",
                                        "file": f_loc, "line": l_loc, "ir": inst[:180],
                                        "message": (
                                            f"Partial mask 0x{m_lit:08X} does not cover active lanes 0x{active_m:08X} "
                                            f"for `{wc['intrinsic']}` in `{disp}`"
                                        ),
                                    })
                                elif active_m is None:
                                    warp_mask_hits.append({
                                        "rule": "WARP_PARTIAL_MASK_DIVERGENT",
                                        "severity": "HIGH" if strict_warp else "MEDIUM",
                                        "file": f_loc, "line": l_loc, "ir": inst[:180],
                                        "message": (
                                            f"Partial mask 0x{m_lit:08X} inside unverified divergent CFG for "
                                            f"`{wc['intrinsic']}` in `{disp}` (prove `active_lanes <= mask`)"
                                        ),
                                    })
                        elif m_lit is None and lane_ctrls and not all_ctrls_warp_uniform:
                            warp_mask_hits.append({
                                "rule": "WARP_DYNAMIC_MASK_HAZARD",
                                "severity": "HIGH" if strict_warp else "MEDIUM",
                                "file": f_loc, "line": l_loc, "ir": inst[:180],
                                "message": (
                                    f"Dynamic mask `{wc['mask_arg']}` on `{wc['intrinsic']}` inside non-warp-uniform "
                                    f"divergent CFG in `{disp}` (ensure `active_lanes == mask` or hoist collective)"
                                ),
                            })
                    if not ctrls:
                        continue
                    if _CTA_BARRIER_IR_RE.search(inst):
                        cta_bar_hits.append({"ir": inst[:180], "file": f_loc, "line": l_loc})
                    elif _NAMED_BARRIER_IR_RE.search(inst):
                        named_bar_div += 1
                    elif wc is not None and wc["mask_lit"] == _FULL_WARP_MASK and not all_ctrls_warp_uniform:
                        warp_coll_hits.append({"ir": inst[:180], "file": f_loc, "line": l_loc})
                    else:
                        mc_div = _ir_call_re.search(inst)
                        if mc_div:
                            callee_d = mc_div.group(1) or mc_div.group(2) or ""
                            if callee_d in trans_cta_bar:
                                cta_bar_hits.append({"ir": inst[:180], "file": f_loc, "line": l_loc})
                            elif callee_d in trans_warp_coll and not all_ctrls_warp_uniform:
                                warp_coll_hits.append({"ir": inst[:180], "file": f_loc, "line": l_loc})

            # Promote named barrier defects (`cnt` mismatch per `id`, `cnt > blockDim`, `cnt == 0`, divergent no-count) to HIGH
            named_bar_findings: list[dict[str, Any]] = []
            bars_by_id: dict[int, list[dict[str, Any]]] = {}
            for rec in named_bar_records:
                bars_by_id.setdefault(rec["id"], []).append(rec)
            for nb_id, recs in sorted(bars_by_id.items()):
                cnts = sorted({r["cnt"] for r in recs if r["cnt"] is not None})
                if len(cnts) > 1:
                    r0 = recs[0]
                    named_bar_findings.append({
                        "rule": "NAMED_BARRIER_DIVERGENCE",
                        "severity": "HIGH",
                        "function": disp,
                        "function_mangled": mangled,
                        "file": r0["file"],
                        "line": r0["line"],
                        "ir": r0["ir"],
                        "message": (
                            f"Named barrier `id={nb_id}` has mismatched participant counts {cnts} in `{disp}` "
                            "(guaranteed hang/UB; confirm via `faial --mode sync`)"
                        ),
                    })
                for r in recs:
                    rcnt = r["cnt"]
                    if rcnt is not None and (rcnt <= 0 or (block_threads is not None and block_threads > 0 and rcnt > block_threads)):
                        named_bar_findings.append({
                            "rule": "NAMED_BARRIER_DIVERGENCE",
                            "severity": "HIGH",
                            "function": disp,
                            "function_mangled": mangled,
                            "file": r["file"],
                            "line": r["line"],
                            "ir": r["ir"],
                            "message": (
                                f"Named barrier `id={nb_id}` count={rcnt} invalid for blockDim={block_threads} in `{disp}`"
                            ),
                        })
                    elif rcnt is None and r["divergent"] and not r["warp_uniform"]:
                        named_bar_findings.append({
                            "rule": "NAMED_BARRIER_DIVERGENCE",
                            "severity": "HIGH",
                            "function": disp,
                            "function_mangled": mangled,
                            "file": r["file"],
                            "line": r["line"],
                            "ir": r["ir"],
                            "message": (
                                f"Named barrier `id={nb_id}` without explicit participant count inside divergent CFG in `{disp}`"
                            ),
                        })

            if block_threads is not None and block_threads > 0 and (block_threads % 32) != 0 and (warp_regs or saw_any_warp_coll):
                findings.append({
                    "rule": "WARP_UNALIGNED_BLOCKDIM",
                    "severity": "HIGH",
                    "function": disp,
                    "function_mangled": mangled,
                    "file": "",
                    "line": 0,
                    "ir": "",
                    "message": (
                        f"blockDim={block_threads} is not a multiple of 32 while `{disp}` uses warp-uniform proofs or warp collectives"
                    ),
                })

            seen_cta: set[tuple[str, int]] = set()
            fn_cta_cnt = 0
            for hit in cta_bar_hits:
                loc_key = (hit["file"], hit["line"])
                if hit["line"] > 0:
                    if loc_key in seen_cta:
                        continue
                    seen_cta.add(loc_key)
                fn_cta_cnt += 1
                cta_div_cnt += 1
                findings.append({
                    "rule": "BARRIER_DIVERGENCE_CTA",
                    "severity": "HIGH",
                    "function": disp,
                    "function_mangled": mangled,
                    "file": hit["file"],
                    "line": hit["line"],
                    "ir": hit["ir"],
                    "message": (
                        f"CTA-wide barrier inside divergent control flow in `{disp}` "
                        "(deadlock/UB under ITS — hoist `__syncthreads()` outside thread-dependent branches & early returns)"
                    ),
                })

            seen_warp: set[tuple[str, int]] = set()
            fn_warp_cnt = 0
            for hit in warp_coll_hits:
                loc_key = (hit["file"], hit["line"])
                if hit["line"] > 0:
                    if loc_key in seen_warp:
                        continue
                    seen_warp.add(loc_key)
                fn_warp_cnt += 1
                warp_warn_cnt += 1
                findings.append({
                    "rule": "WARP_COLLECTIVE_DIVERGENT_CFG",
                    "severity": "HIGH" if strict_warp else "MEDIUM",
                    "function": disp,
                    "function_mangled": mangled,
                    "file": hit["file"],
                    "line": hit["line"],
                    "ir": hit["ir"],
                    "message": (
                        f"Full-mask (`0xFFFFFFFF`) warp collective inside non-warp-uniform divergent CFG in `{disp}` "
                        "(ITS mask hazard + `ptxas 13+` SHFL trampoline spill risk; hoist collective & predicate result with `SEL`)"
                    ),
                })

            seen_wm: set[tuple[str, str, int]] = set()
            for mh in warp_mask_hits:
                wk = (mh["rule"], mh["file"], mh["line"])
                if mh["line"] > 0:
                    if wk in seen_wm:
                        continue
                    seen_wm.add(wk)
                fn_warp_cnt += 1
                warp_warn_cnt += 1
                findings.append({
                    "rule": mh["rule"],
                    "severity": mh["severity"],
                    "function": disp,
                    "function_mangled": mangled,
                    "file": mh["file"],
                    "line": mh["line"],
                    "ir": mh["ir"],
                    "message": mh["message"],
                })

            findings.extend(named_bar_findings)

            functions.append({
                "function": disp,
                "function_mangled": mangled,
                "cta_barrier_divergences": fn_cta_cnt,
                "warp_collective_warnings": fn_warp_cnt,
                "named_barriers_in_divergent_cfg": named_bar_div,
                "divergent_branch_count": len(div_branches),
            })

        if sum(len(v) for v in div_param_indices.values()) == prev_div_params:
            break

    if not functions:
        findings.append({
            "rule": "SYNC_EMPTY_KERNELS",
            "severity": "HIGH",
            "function": "<none>",
            "function_mangled": "",
            "file": "",
            "line": 0,
            "ir": "",
            "message": "0 kernels analyzed in LLVM IR (pass `--instantiate` for template `.cuh` headers or verify `--kernel` regex).",
        })
    findings.sort(key=lambda f: (0 if f["severity"] == "HIGH" else 1, f["function"], f["file"], f["line"]))
    high_cnt = sum(1 for f in findings if f["severity"] == "HIGH")
    return {
        "passed": high_cnt == 0 and len(functions) > 0,
        "functions_analyzed": len(functions),
        "cta_barrier_divergence_count": cta_div_cnt,
        "warp_collective_warning_count": warp_warn_cnt,
        "findings": findings,
        "functions": functions,
    }


def _detect_cuda_path() -> str | None:
    nvcc = find_nvidia_bin_optional("nvcc")
    if nvcc:
        root = Path(nvcc).resolve().parent.parent
        if (root / "include" / "cuda_runtime.h").is_file():
            return str(root)
    for env_k in ("CUDA_HOME", "CUDA_PATH"):
        ev = os.environ.get(env_k, "").strip()
        if ev and (Path(ev) / "include" / "cuda_runtime.h").is_file():
            return ev
    for cand in ("/usr/local/cuda", "/opt/cuda"):
        if (Path(cand) / "include" / "cuda_runtime.h").is_file():
            return cand
    return None


def run_sync_check(
    source: Path,
    *,
    arch: str = "sm_89",
    include_dirs: list[Path] | None = None,
    defines: list[str] | None = None,
    instantiations: list[str] | None = None,
    kernel_regex: str | None = None,
    strict_warp: bool = False,
    block_threads: int | None = None,
    timeout_secs: int = 60,
) -> dict[str, Any]:
    """Compile device LLVM IR via `clang` and run SSA CTA-uniformity + post-dominator barrier-divergence analysis."""
    if not source.is_file():
        raise RuntimeError(f"CUDA source not found: `{source}`")
    clang_bin = shutil.which("clang")
    if not clang_bin:
        return {
            "kind": "sync_check",
            "source": str(source),
            "arch": arch,
            "passed": False,
            "tool_missing": True,
            "error": "Missing `clang` binary. Install clang to run LLVM SSA barrier-divergence analysis.",
            "functions_analyzed": 0,
            "cta_barrier_divergence_count": 0,
            "warp_collective_warning_count": 0,
            "findings": [],
            "functions": [],
        }

    t0 = time.monotonic()
    inc_dirs = [Path(d).resolve() for d in (include_dirs or [])]
    if source.parent.resolve() not in inc_dirs:
        inc_dirs.append(source.parent.resolve())
    for anc in source.resolve().parents:
        if anc.name in ("src", "csrc"):
            if anc not in inc_dirs:
                inc_dirs.append(anc)
            if (anc / "common").is_dir() and (anc / "common") not in inc_dirs:
                inc_dirs.append(anc / "common")
            break

    work_dir = Path(tempfile.mkdtemp(prefix="gd_sync_", dir=str(get_work_tmp_root())))
    try:
        # Compatibility shim for Clang + CUDA 13.x where removed `cudaConfigureCall` is referenced during host-side
        # launch Sema even under `--cuda-device-only` when CUDA version exceeds Clang's built-in table.
        shim_path = work_dir / "clang_cuda13_shim.h"
        shim_path.write_text(
            "#if defined(__clang__) && defined(__CUDA__)\n"
            "#include <cuda_runtime.h>\n"
            "extern \"C\" cudaError_t cudaConfigureCall(dim3, dim3, size_t = 0, cudaStream_t = 0);\n"
            "#endif\n",
            encoding="utf-8",
        )

        compile_target = source.resolve()
        if instantiations or source.suffix == ".cuh":
            wrap = work_dir / "sync_wrapper.cu"
            body = [f'#include "{source.resolve()}"\n']
            for inst in (instantiations or []):
                sig = inst.strip().rstrip(";")
                if not sig.startswith("template"):
                    sig = f"template __global__ void {sig}" if "__global__" not in sig else f"template {sig}"
                body.append(f"{sig};\n")
            wrap.write_text("".join(body), encoding="utf-8")
            compile_target = wrap

        ll_path = work_dir / "device.ll"
        clang_cmd = [
            clang_bin,
            "-x", "cuda",
            "--cuda-device-only",
            f"--cuda-gpu-arch={arch}",
            "--no-cuda-version-check",
            "-nocudalib",
            "-O1",
            "-gline-tables-only",
            "-std=c++20",
            "-S",
            "-emit-llvm",
            "-include", str(shim_path),
        ]
        cuda_path = _detect_cuda_path()
        if cuda_path:
            clang_cmd.append(f"--cuda-path={cuda_path}")
            cccl_dir = Path(cuda_path) / "include" / "cccl"
            if cccl_dir.is_dir():
                clang_cmd.extend(["-isystem", str(cccl_dir)])
        for d in inc_dirs:
            clang_cmd.extend(["-I", str(d)])
        for df in (defines or []):
            clang_cmd.append(f"-D{df}")
        clang_cmd.extend([str(compile_target), "-o", str(ll_path)])

        c_res = run_cmd(clang_cmd, timeout=timeout_secs)
        if c_res.returncode != 0 or not ll_path.is_file():
            err_lines = [ln.strip() for ln in ((c_res.stderr or "") + "\n" + (c_res.stdout or "")).splitlines() if ln.strip()]
            err_only = [ln for ln in err_lines if "error:" in ln.lower() or "fatal" in ln.lower()]
            snip = " ; ".join((err_only or err_lines)[:5])
            return {
                "kind": "sync_check",
                "source": str(source),
                "arch": arch,
                "passed": False,
                "tool_missing": False,
                "compile_error": snip[:500],
                "elapsed_ms": int((time.monotonic() - t0) * 1000),
                "functions_analyzed": 0,
                "cta_barrier_divergence_count": 0,
                "warp_collective_warning_count": 0,
                "findings": [],
                "functions": [],
            }

        ll_text = ll_path.read_text(encoding="utf-8", errors="replace")
        parsed = analyze_llvm_ir_sync(
            ll_text,
            kernel_regex=kernel_regex,
            strict_warp=strict_warp,
            block_threads=block_threads,
        )
        return {
            "kind": "sync_check",
            "source": str(source),
            "arch": arch,
            "tool_missing": False,
            "elapsed_ms": int((time.monotonic() - t0) * 1000),
            **parsed,
        }
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)

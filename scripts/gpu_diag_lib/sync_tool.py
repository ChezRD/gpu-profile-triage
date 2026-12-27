"""Static CUDA CTA barrier-divergence & ITS warp-uniformity analyzer via Clang LLVM SSA IR (`gpu_diag.py sync-check`).

Compiles device code to post-inlining SSA LLVM IR (`clang -x cuda --cuda-device-only -O1 -S -emit-llvm`)
and runs exact Sampaio-style GPU CTA-uniformity + Cooper-Harvey-Kennedy post-dominator control-dependence
analysis directly on the IR CFG. Avoids LLVM `NVPTXTTI`'s false-positive divergence taint on `ctaid.*`,
`ntid.*`, `byval` kernel arguments, and uniform-pointer loads while remaining CFG-complete across inlined
helpers, early returns, and thread-dependent loops.
"""
from __future__ import annotations

from collections import deque
import os
import re
import shutil
import tempfile
import time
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


def _build_warp_uniform_sets(all_defs: dict[str, str], div_vals: set[str] | None = None) -> tuple[set[str], set[str]]:
    """Identify SSA registers holding `tid.x` vs warp-uniform `warp_id` (`tid.x >> k`, `k >= 5`)."""
    tid_regs: set[str] = set()
    warp_regs: set[str] = set()
    div_set = div_vals if div_vals is not None else set()
    for reg, rhs in all_defs.items():
        if "@llvm.nvvm.read.ptx.sreg.tid.x" in rhs:
            tid_regs.add(reg)
        elif "@llvm.nvvm.read.ptx.sreg.warpid" in rhs:
            warp_regs.add(reg)
    changed = True
    while changed:
        changed = False
        for reg, rhs in all_defs.items():
            if reg in warp_regs:
                continue
            m_lshr = re.search(r"\b(?:lshr|ashr)\b[^,]*(?<![A-Za-z0-9_.-])(%[A-Za-z0-9_.-]+),\s*(\d+)", rhs)
            if m_lshr and m_lshr.group(1) in tid_regs and int(m_lshr.group(2)) >= 5:
                warp_regs.add(reg)
                changed = True
                continue
            # Preserve warp-uniformity ONLY if every divergent operand is itself warp-uniform (never `warp + lane`!)
            refs = _SSA_REF_RE.findall(rhs)
            if any(r in warp_regs for r in refs) and re.match(r"^(?:add|sub|mul|shl|zext|sext|trunc|and|or|xor)\b", rhs):
                if all((r in warp_regs) or (r not in tid_regs and r not in div_set) for r in refs):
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
            div_vals: set[str] = set()
            p_regs = fn_param_regs.get(mangled, [])
            for p_idx in div_param_indices.get(mangled, ()):
                if 0 <= p_idx < len(p_regs):
                    div_vals.add(p_regs[p_idx])
            for reg, rhs in all_defs.items():
                if _CTA_DIV_SOURCE_RE.search(rhs):
                    div_vals.add(reg)

            div_branches: set[str] = set()
            ctrl_map: dict[str, set[str]] = {}
            join_blocks: set[str] = set()

            for _ in range(len(block_order) + 8):
                prev_v = len(div_vals)
                prev_b = len(div_branches)

                # Data propagation (fixed point over SSA defs)
                dp_changed = True
                while dp_changed:
                    dp_changed = False
                    for reg, rhs in all_defs.items():
                        if reg in div_vals:
                            continue
                        if _CTA_UNIFORM_REDUCE_RE.search(rhs):
                            continue
                        if any(ref in div_vals for ref in _SSA_REF_RE.findall(rhs)):
                            div_vals.add(reg)
                            dp_changed = True

                # Branch divergence
                for blk, term in block_term.items():
                    if blk in div_branches:
                        continue
                    if term.startswith(("br i1 ", "switch ")):
                        m_c = re.match(r"^(?:br\s+i1|switch\s+i\d+)\s+(%[A-Za-z0-9_.-]+)\b", term)
                        if m_c and m_c.group(1) in div_vals:
                            div_branches.add(blk)

                # Control-dependence & sync-divergence at join PHIs
                ctrl_map, join_blocks = _compute_divergent_regions(norm_succs, ipdom, div_branches)
                for jb in join_blocks:
                    for inst in block_insts.get(jb, []):
                        if " = phi " not in inst:
                            continue
                        m_p = _SSA_DEF_RE.match(inst)
                        if m_p and m_p.group(1) not in div_vals:
                            div_vals.add(m_p.group(1))
                for cb in ctrl_map:
                    for inst in block_insts.get(cb, []):
                        if " = phi " not in inst:
                            continue
                        m_p = _SSA_DEF_RE.match(inst)
                        if m_p and m_p.group(1) not in div_vals:
                            div_vals.add(m_p.group(1))

                if len(div_vals) == prev_v and len(div_branches) == prev_b:
                    break

            # Propagate divergent call-site arguments into reachable `__noinline__` helpers
            for blk in block_order:
                for inst in block_insts.get(blk, []):
                    mc = _ir_call_re.search(inst)
                    if not mc:
                        continue
                    callee = mc.group(1) or mc.group(2) or ""
                    if callee not in analyzed_targets:
                        continue
                    raw_args = mc.group(3)
                    # Split top-level comma-separated args (strip trailing attrs after matching `)`)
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
                    for ai, a_txt in enumerate(arg_buf):
                        if any(ref in div_vals for ref in _SSA_REF_RE.findall(a_txt)):
                            div_param_indices.setdefault(callee, set()).add(ai)

            tid_regs, warp_regs = _build_warp_uniform_sets(all_defs, div_vals)
            cta_bar_hits: list[dict[str, Any]] = []
            warp_coll_hits: list[dict[str, Any]] = []
            named_bar_div = 0

            for blk in block_order:
                ctrls = ctrl_map.get(blk)
                if not ctrls:
                    continue
                all_ctrls_warp_uniform = all(
                    _is_branch_warp_uniform(block_term.get(cb, ""), all_defs, div_vals, tid_regs, warp_regs)
                    for cb in ctrls
                )
                for inst in block_insts.get(blk, []):
                    m_dbg = _DBG_REF_RE.search(inst)
                    f_loc, l_loc = dbg_locs.get(m_dbg.group(1), ("", 0)) if m_dbg else ("", 0)
                    if _CTA_BARRIER_IR_RE.search(inst):
                        cta_bar_hits.append({"ir": inst[:180], "file": f_loc, "line": l_loc})
                    elif _NAMED_BARRIER_IR_RE.search(inst):
                        named_bar_div += 1
                    elif _WARP_COLL_FULLMASK_IR_RE.search(inst) and not all_ctrls_warp_uniform:
                        warp_coll_hits.append({"ir": inst[:180], "file": f_loc, "line": l_loc})
                    else:
                        mc_div = _ir_call_re.search(inst)
                        if mc_div:
                            callee_d = mc_div.group(1) or mc_div.group(2) or ""
                            if callee_d in trans_cta_bar:
                                cta_bar_hits.append({"ir": inst[:180], "file": f_loc, "line": l_loc})
                            elif callee_d in trans_warp_coll and not all_ctrls_warp_uniform:
                                warp_coll_hits.append({"ir": inst[:180], "file": f_loc, "line": l_loc})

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

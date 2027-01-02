"""Post-dominator/IPDOM CFG analysis, CTA divergence propagation, and warp-uniformity sets."""
from __future__ import annotations

import re
from collections import deque

from .ir_parse import (
    _CTA_DIV_SOURCE_RE,
    _CTA_UNIFORM_REDUCE_RE,
    _FULL_WARP_MASK,
    _SSA_DEF_RE,
    _SSA_REF_RE,
    _classify_warp_collective,
)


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


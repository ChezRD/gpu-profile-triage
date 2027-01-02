"""Top-level LLVM IR sync analyzer and Clang CUDA compilation runner (`sync-check`)."""
from __future__ import annotations

import os
import re
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any

from ..common import find_nvidia_bin_optional, get_work_tmp_root, run_cmd
from .cfg_uniformity import (
    _build_warp_uniform_sets,
    _compute_postdom_and_ipdom,
    _propagate_divergence,
)
from .ir_parse import (
    _BLOCK_LABEL_RE,
    _CTA_BARRIER_IR_RE,
    _CTA_DIV_SOURCE_RE,
    _DBG_REF_RE,
    _DEFINE_HDR_RE,
    _FULL_WARP_MASK,
    _LABEL_TARGET_RE,
    _NAMED_BARRIER_IR_RE,
    _SSA_DEF_RE,
    _SSA_REF_RE,
    _WARP_COLL_FULLMASK_IR_RE,
    _classify_warp_collective,
    _demangle_list,
    _extract_lane_guard_mask,
    _extract_named_barrier_info,
    _parse_ir_call_args,
    _parse_ir_debug_locs,
)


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
    from ..file_routing import host_paths_cfg
    for cand in host_paths_cfg().get("cuda_roots") or ():
        if (Path(str(cand)) / "include" / "cuda_runtime.h").is_file():
            return str(cand)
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

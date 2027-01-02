"""Static OpenCL/SPIR-V barrier & subgroup divergence analyzer (`xe-sync-check`) reusing `cfg_uniformity`."""
from __future__ import annotations

import re
import shutil
import tempfile
from pathlib import Path
from typing import Any

from ..common import atomic_write_json, get_work_tmp_root, run_cmd
from ..config_loader import SKILL_ROOT, load_xe_sync_rules_cfg
from ..docker_tool import acquire_docker_session, run_in_docker_session
from ..file_routing import resolve_tool_backend
from .cfg_uniformity import _compute_postdom_and_ipdom, _propagate_divergence
from .ir_parse import (
    _BLOCK_LABEL_RE,
    _DBG_REF_RE,
    _DEFINE_HDR_RE,
    _LABEL_TARGET_RE,
    _SSA_DEF_RE,
    _parse_ir_debug_locs,
)


def _compile_call_re(names: list[str]) -> re.Pattern[str]:
    escaped = [re.escape(n) for n in names if n]
    if not escaped:
        return re.compile(r"(?!x)x")
    return re.compile(r"@(?:\"[^\"]*?(?:" + "|".join(escaped) + r")[^\"]*\"|(?:[A-Za-z0-9_.$]*?(?:" + "|".join(escaped) + r")[A-Za-z0-9_.$]*))")


def analyze_opencl_llvm_ir_sync(
    ll_text: str,
    *,
    kernel_regex: str | None = None,
    strict_subgroup: bool = False,
    config_dir: Path | None = None,
) -> dict[str, Any]:
    """Parse OpenCL SPIR-V LLVM IR and check WG barrier divergence, split-barrier pairing, and subgroup divergence."""
    cfg = load_xe_sync_rules_cfg(config_dir)
    ir_pat = cfg.get("ir_patterns") or {}
    k_ccs = tuple(str(x) for x in (ir_pat.get("kernel_calling_convs") or ("spir_kernel",)))
    div_src_re = _compile_call_re([str(x) for x in (ir_pat.get("thread_id_divergent_calls") or ())])
    wg_bar_re = _compile_call_re([str(x) for x in (ir_pat.get("wg_barrier_calls") or ())])
    split_arr_re = _compile_call_re([str(x) for x in (ir_pat.get("split_barrier_arrive_calls") or ())])
    split_wait_re = _compile_call_re([str(x) for x in (ir_pat.get("split_barrier_wait_calls") or ())])
    sg_coll_re = _compile_call_re([str(x) for x in (ir_pat.get("subgroup_collective_calls") or ())])

    k_pat = re.compile(kernel_regex) if kernel_regex else None
    dbg_locs = _parse_ir_debug_locs(ll_text)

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
                cur_is_kernel = any(cc in raw for cc in k_ccs)
                cur_hdr = raw
                cur_lines = []
                in_fn = True
            continue
        if raw.startswith("}"):
            if cur_fn is not None:
                fn_bodies.append((cur_fn, cur_is_kernel, cur_hdr, cur_lines))
            cur_fn = None
            in_fn = False
            continue
        cur_lines.append(raw)

    kernels_analyzed: list[str] = []
    cta_div: list[dict[str, Any]] = []
    split_mismatches: list[dict[str, Any]] = []
    sg_div: list[dict[str, Any]] = []

    for fn, is_kernel, _hdr, lines in fn_bodies:
        if k_pat:
            if not k_pat.search(fn):
                continue
        elif not is_kernel:
            continue
        kernels_analyzed.append(fn)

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
                block_succs[cur_blk].extend(t.strip('"') for t in _LABEL_TARGET_RE.findall(s))

        _, ipdom, norm_succs = _compute_postdom_and_ipdom(block_order, block_succs, block_term)
        seed_div = {reg for reg, rhs in all_defs.items() if div_src_re.search(rhs)}
        _div_vals, _div_branches, ctrl_map, _joins = _propagate_divergence(
            block_order, block_insts, block_term, norm_succs, ipdom, all_defs, seed_div,
        )

        arrive_count = 0
        wait_count = 0
        for blk in block_order:
            div_ctrls = sorted(ctrl_map.get(blk, set()))
            for inst in block_insts.get(blk, []):
                if "call " not in inst:
                    continue
                md = _DBG_REF_RE.search(inst)
                loc = dbg_locs.get(md.group(1)) if md else None
                is_arr = bool(split_arr_re.search(inst))
                is_wait = bool(split_wait_re.search(inst))
                is_wg = bool(wg_bar_re.search(inst))
                is_sg = bool(sg_coll_re.search(inst))

                if is_arr:
                    arrive_count += 1
                    if div_ctrls:
                        split_mismatches.append({
                            "code": "XE_SPLIT_BARRIER_MISMATCH",
                            "kernel": fn,
                            "block": blk,
                            "location": loc,
                            "divergent_branches": div_ctrls,
                            "detail": "intel_work_group_barrier_arrive executed under divergent control flow.",
                        })
                elif is_wait:
                    wait_count += 1
                    if div_ctrls:
                        split_mismatches.append({
                            "code": "XE_SPLIT_BARRIER_MISMATCH",
                            "kernel": fn,
                            "block": blk,
                            "location": loc,
                            "divergent_branches": div_ctrls,
                            "detail": "intel_work_group_barrier_wait executed under divergent control flow.",
                        })
                elif is_wg and div_ctrls:
                    cta_div.append({
                        "code": "XE_WG_BARRIER_DIVERGENCE",
                        "kernel": fn,
                        "block": blk,
                        "location": loc,
                        "divergent_branches": div_ctrls,
                        "detail": "OpenCL work-group barrier executed under divergent branch or after divergent early return.",
                    })
                elif is_sg and div_ctrls:
                    sg_div.append({
                        "code": "XE_SUBGROUP_DIVERGENCE",
                        "kernel": fn,
                        "block": blk,
                        "location": loc,
                        "divergent_branches": div_ctrls,
                        "detail": "Sub-group collective/block_read executed under lane-divergent control flow.",
                    })

        if arrive_count != wait_count:
            split_mismatches.append({
                "code": "XE_SPLIT_BARRIER_MISMATCH",
                "kernel": fn,
                "block": "<function>",
                "location": None,
                "divergent_branches": [],
                "detail": f"Unpaired split work-group barrier: arrive_count={arrive_count} != wait_count={wait_count}.",
            })

    passed = (
        len(kernels_analyzed) > 0
        and len(cta_div) == 0
        and len(split_mismatches) == 0
        and (not strict_subgroup or len(sg_div) == 0)
    )
    return {
        "kind": "xe_sync_check",
        "passed": passed,
        "kernels_analyzed": kernels_analyzed,
        "cta_barrier_divergence": cta_div,
        "split_barrier_mismatches": split_mismatches,
        "subgroup_divergence": sg_div,
        "strict_subgroup": strict_subgroup,
        "spirv_val_ok": None,
        "errors": [] if kernels_analyzed else ["XE_SYNC_NO_KERNELS: no spir_kernel definitions found in LLVM IR."],
    }


def _run_tool_host_or_docker(
    tool_id: str,
    bin_name: str,
    args: list[str],
    *,
    required_paths: list[Path],
    rw_paths: list[Path],
    timeout_secs: int,
    prefer_docker: bool = False,
) -> tuple[int, str, str, str]:
    res = resolve_tool_backend(tool_id, prefer_docker=prefer_docker)
    if res.mode == "host" and res.host_bin is not None:
        cp = run_cmd([str(res.host_bin), *args], timeout=timeout_secs)
        return cp.returncode, cp.stdout or "", cp.stderr or "", f"host:{res.host_bin}"
    if res.mode == "docker" and res.docker_target:
        with acquire_docker_session(
            res.docker_target,
            required_paths=required_paths,
            rw_paths=rw_paths,
            ro_paths=[p for p in required_paths if p not in rw_paths],
            auto_build=True,
        ) as sess:
            cp = run_in_docker_session(sess, bin_name, args, timeout=timeout_secs)
            return cp.returncode, cp.stdout or "", cp.stderr or "", f"docker:{res.docker_target}"
    raise RuntimeError(f"Tool `{tool_id}` unavailable on host and has no Docker fallback.")


def run_xe_sync_check(
    target: Path,
    *,
    include_dirs: list[Path] | None = None,
    defines: list[str] | None = None,
    cl_std: str | None = None,
    kernel_regex: str | None = None,
    strict_subgroup: bool = False,
    timeout_secs: int = 60,
    prefer_docker: bool = False,
    json_out: Path | None = None,
) -> dict[str, Any]:
    """Run static OpenCL barrier/subgroup divergence analysis (`.cl`/`.clh`) or SPIR-V validation (`.spv`)."""
    target = Path(target).resolve()
    if not target.is_file():
        raise RuntimeError(f"xe-sync-check target not found: `{target}`")

    cfg = load_xe_sync_rules_cfg()
    comp = cfg.get("compiler") or {}
    ext = target.suffix.lower()

    if ext == ".spv":
        rc, out_s, err_s, tc = _run_tool_host_or_docker(
            "spirv_val",
            "spirv-val",
            [str(target)],
            required_paths=[target],
            rw_paths=[],
            timeout_secs=timeout_secs,
            prefer_docker=prefer_docker,
        )
        ok = rc == 0
        res: dict[str, Any] = {
            "kind": "xe_sync_check",
            "source": str(target),
            "toolchain": tc,
            "passed": ok,
            "spirv_val_ok": ok,
            "kernels_analyzed": [],
            "cta_barrier_divergence": [],
            "split_barrier_mismatches": [],
            "subgroup_divergence": [],
            "strict_subgroup": strict_subgroup,
            "errors": [] if ok else [f"SPIRV_VAL_FAILED (rc={rc}): {(err_s or out_s).strip()[:400]}"],
        }
        if json_out is not None:
            atomic_write_json(json_out, res)
        return res

    stub_hdr = SKILL_ROOT / str(comp.get("stub_header_relpath") or "docker/opencl_shims/opencl_ir_stubs.h")
    if not stub_hdr.is_file():
        raise RuntimeError(f"Missing OpenCL IR stub header: `{stub_hdr}`")

    tmp_root = get_work_tmp_root()
    work_dir = Path(tempfile.mkdtemp(prefix="gd_xe_sync_", dir=str(tmp_root)))
    try:
        local_stub = work_dir / stub_hdr.name
        shutil.copy2(stub_hdr, local_stub)
        ll_out = work_dir / f"{target.stem}.ll"
        inc_list = [Path(d).resolve() for d in (include_dirs or [])]
        if target.parent not in inc_list:
            inc_list.append(target.parent)

        clang_args = [
            "-x", "cl",
            f"-cl-std={cl_std or comp.get('default_cl_std', 'CL3.0')}",
            "-target", str(comp.get("target_triple") or "spir64-unknown-unknown"),
            *[str(f) for f in (comp.get("extra_flags") or ("-O1", "-g", "-emit-llvm", "-S"))],
            "-include", str(local_stub),
        ]
        for inc in inc_list:
            clang_args.extend(["-I", str(inc)])
        for df in (defines or ()):
            clang_args.extend(["-D", str(df)])
        clang_args.extend([str(target), "-o", str(ll_out)])

        rc, out_s, err_s, tc = _run_tool_host_or_docker(
            "clang_opencl",
            "clang",
            clang_args,
            required_paths=[target, *inc_list, work_dir],
            rw_paths=[work_dir],
            timeout_secs=timeout_secs,
            prefer_docker=prefer_docker,
        )
        if rc != 0 or not ll_out.is_file():
            res = {
                "kind": "xe_sync_check",
                "source": str(target),
                "toolchain": tc,
                "passed": False,
                "spirv_val_ok": None,
                "kernels_analyzed": [],
                "cta_barrier_divergence": [],
                "split_barrier_mismatches": [],
                "subgroup_divergence": [],
                "strict_subgroup": strict_subgroup,
                "errors": [f"CLANG_OPENCL_IR_FAILED (rc={rc}): {(err_s or out_s).strip()[:500]}"],
            }
        else:
            ll_text = ll_out.read_text(encoding="utf-8", errors="replace")
            res = analyze_opencl_llvm_ir_sync(ll_text, kernel_regex=kernel_regex, strict_subgroup=strict_subgroup)
            res["source"] = str(target)
            res["toolchain"] = tc
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)

    if json_out is not None:
        atomic_write_json(json_out, res)
    return res


__all__ = ["analyze_opencl_llvm_ir_sync", "run_xe_sync_check"]

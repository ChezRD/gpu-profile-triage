"""Policy-driven CUDA kernel codegen & closed-loop auto-verification (`gpu_diag.py codegen`)."""
from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Any

from .codegen_bench import render_bench_harness
from .codegen_policy import _SCALE_WORD_K, synthesize_policies
from .codegen_tool_parts.constants import (
    _CG_PRIM_BLOCK_RE,
    _CG_SEC_BLOCK_RE,
    _FITQ2_FAM_NAMES,
    _PRIM_BLOCK_RE,
    _SECTION_BLOCK_RE,
    _SHARED_POLICY_TEMPLATES,
    TEMPLATES_DIR,
    _extract_namespace_body,
    _load_tagged_blocks,
    _render_compact_policy_alias,
    _swapab_w_type,
    _vdict_section_name,
    _vdict_type_expr,
)
from .codegen_tool_parts.policy_render import _render_policy_struct
from .codegen_tool_parts.primitives import _select_primitive_tags
from .codegen_tool_parts.render import render_kernel_source, render_shared_header_and_kernel
from .codegen_tool_parts.sections import _select_section_specs
from .codegen_tool_parts.verify import (
    _MMA_THROUGHPUT_GUARD,
    _build_faial_jobs,
    _compile_cubin_for_audit,
    _extract_primary_sass_metrics,
    _inject_mma_throughput_pragma,
    _isolate_faial_tu,
    _probe_mma_throughput,
    _verify_candidate,
)
from .codegen_tool_parts.wrappers import _render_kernel_wrapper
from .codegen_wave import render_wave_host_helpers_cpp
from .common import SKILL_DIR

__all__ = [
    "SKILL_DIR",
    "TEMPLATES_DIR",
    "_CG_PRIM_BLOCK_RE",
    "_CG_SEC_BLOCK_RE",
    "_FITQ2_FAM_NAMES",
    "_MMA_THROUGHPUT_GUARD",
    "_PRIM_BLOCK_RE",
    "_SECTION_BLOCK_RE",
    "_SHARED_POLICY_TEMPLATES",
    "_build_faial_jobs",
    "_compile_cubin_for_audit",
    "_extract_namespace_body",
    "_extract_primary_sass_metrics",
    "_inject_mma_throughput_pragma",
    "_isolate_faial_tu",
    "_load_tagged_blocks",
    "_probe_mma_throughput",
    "_render_compact_policy_alias",
    "_render_kernel_wrapper",
    "_render_policy_struct",
    "_select_primitive_tags",
    "_select_section_specs",
    "_swapab_w_type",
    "_vdict_section_name",
    "_vdict_type_expr",
    "_verify_candidate",
    "render_kernel_source",
    "render_shared_header_and_kernel",
    "run_codegen",
]


def run_codegen(
    *,
    op: str,
    sm: str | None = None,
    rung: str | None = None,
    sm_count: int | None = None,
    l2_mb: float | None = None,
    vram_gb: float | None = None,
    batch_size: int = 1,
    n_q_heads: int = 32,
    n_kv_heads: int = 8,
    split_kv: str | int | None = None,
    split_size: int | None = None,
    split_k: str | int | None = None,
    batch_invariant: bool = False,
    d_m_ptr: bool = False,
    quant: str | None = None,
    epilogue: str | None = None,
    out_epilogue: str | None = None,
    io_dtype: str | None = None,
    part_dtype: str | None = None,
    kv_pack: str | None = None,
    page_tokens: int | None = None,
    scale_fmt: str | None = None,
    fast_exp: str | None = None,
    anti_licm: bool = False,
    mma_throughput: str | None = None,
    group_m: int | None = None,
    states: int | None = None,
    steps: int | None = None,
    m_dim: int | None = None,
    n_dim: int | None = None,
    k_dim: int | None = None,
    head_dim: int | None = None,
    top_k: int | None = None,
    max_regs: int | None = None,
    threads: int | None = None,
    max_smem_kb: float | None = None,
    min_ctas: int | None = None,
    experimental_capmerc_e0m3: bool = False,
    kernel_name: str | None = None,
    out_path: Path | None = None,
    shared_header_path: Path | None = None,
    emit_bench_path: Path | None = None,
    standalone: bool = True,
    verify: bool = True,
    max_candidates: int = 3,
) -> dict[str, Any]:
    """Synthesize, assemble, and optionally auto-verify a target-SM CUDA kernel."""
    t0 = time.monotonic()
    plan = synthesize_policies(
        op=op,
        sm=sm,
        rung=rung,
        sm_count=sm_count,
        l2_mb=l2_mb,
        vram_gb=vram_gb,
        batch_size=batch_size,
        n_q_heads=n_q_heads,
        n_kv_heads=n_kv_heads,
        split_kv=split_kv,
        split_size=split_size,
        split_k=split_k,
        batch_invariant=batch_invariant,
        d_m_ptr=d_m_ptr,
        quant=quant,
        epilogue=epilogue,
        out_epilogue=out_epilogue,
        io_dtype=io_dtype,
        part_dtype=part_dtype,
        kv_pack=kv_pack,
        page_tokens=page_tokens,
        scale_fmt=scale_fmt,
        fast_exp=fast_exp,
        anti_licm=anti_licm,
        mma_throughput=mma_throughput,
        group_m=group_m,
        states=states,
        steps=steps,
        m_dim=m_dim,
        n_dim=n_dim,
        k_dim=k_dim,
        head_dim=head_dim,
        top_k=top_k,
        max_regs=max_regs,
        threads=threads,
        max_smem_kb=max_smem_kb,
        min_ctas=min_ctas,
        experimental_capmerc_e0m3=experimental_capmerc_e0m3,
        max_candidates=max_candidates,
    )
    plan["experimental_capmerc_e0m3"] = bool(experimental_capmerc_e0m3)
    eff_kname = (kernel_name or plan["kernel_name"]).strip()
    if not re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", eff_kname):
        raise ValueError(f"Invalid `--name` `{eff_kname}` (must be a valid C++ identifier).")
    plan["kernel_name"] = eff_kname
    plan["m_dim"] = m_dim
    plan["n_dim"] = n_dim
    plan["k_dim"] = k_dim

    attempts: list[dict[str, Any]] = []
    selected_cand: dict[str, Any] | None = None
    selected_src: str | None = None
    selected_vres: dict[str, Any] | None = None
    eff_mma_tp = str(plan.get("mma_throughput") or "off")
    mma_tp_applied = False
    mma_tp_probe: dict[str, Any] | None = None

    if not verify:
        selected_cand = plan["candidates"][0]
        selected_src = render_kernel_source(
            plan=plan, cand=selected_cand, kernel_name=eff_kname, standalone=standalone
        )
        if eff_mma_tp == "on":
            selected_src = _inject_mma_throughput_pragma(selected_src, eff_kname)
            mma_tp_applied = True
            mma_tp_probe = {"mode": "on", "status": "FORCED_ON", "reason": "`--mma-throughput on` requested (no-verify mode; verify with ptxas-matrix + ablate)"}
        elif eff_mma_tp == "auto":
            mma_tp_probe = {"mode": "auto", "status": "SKIPPED_NO_VERIFY", "reason": "skipped A/B probe under `--no-verify`; omit `--no-verify` or pass `--mma-throughput on`"}
    else:
        cliff_fallback: tuple[dict[str, Any], str, dict[str, Any]] | None = None
        best_clean: tuple[dict[str, Any], str, dict[str, Any]] | None = None
        best_clean_rank: tuple[int, int, float, int, float] | None = None
        rescued_mt: set[int] = set()
        tile_priority: dict[tuple[int, int], int] = {}
        for _ci in plan["candidates"]:
            _tk = (int(_ci.get("bm") or 0), int(_ci.get("bn") or 0))
            if _tk not in tile_priority:
                tile_priority[_tk] = -len(tile_priority)

        def _clean_rank(c_item: dict[str, Any], vr: dict[str, Any]) -> tuple[int, int, float, int, float]:
            # Preserve candidate-order `(bm, bn)` preference (so large-M keeps 64x128 over 64x64 even when
            # approximate BC scales with tile area); break ties within the same `(bm, bn)` by higher occ.
            tile_key = (int(c_item.get("bm") or 0), int(c_item.get("bn") or 0))
            occ = float((vr.get("ptxas") or {}).get("occupancy_pct") or 0.0)
            fai_d = vr.get("faial") or {}
            bc_ap = int(fai_d.get("bc_approx_only") or 0)
            ua_r = float(fai_d.get("ua_max_overfetch_ratio") or 0.0)
            is_exact = 1 if (bc_ap == 0 and ua_r <= 1.25) else 0
            return (is_exact, tile_priority.get(tile_key, -len(tile_priority)), occ, -bc_ap, -ua_r)

        for cand in plan["candidates"]:
            src = render_kernel_source(
                plan=plan, cand=cand, kernel_name=eff_kname, standalone=standalone
            )
            if eff_mma_tp == "on":
                src = _inject_mma_throughput_pragma(src, eff_kname)
            vres = _verify_candidate(
                source_text=src, plan=plan, cand=cand, standalone=standalone
            )
            attempts.append(vres)
            if (
                not vres["passed"]
                and eff_mma_tp == "auto"
                and any("STACK(" in f or "SPILL(" in f for f in (vres.get("failures") or []))
                and not any(f.startswith("HYGIENE:") for f in (vres.get("failures") or []))
            ):
                src_mt = _inject_mma_throughput_pragma(src, eff_kname, target_sm_num=int(plan["sm_num"]))
                if src_mt != src:
                    vres_mt = _verify_candidate(
                        source_text=src_mt, plan=plan, cand=cand, standalone=standalone
                    )
                    if vres_mt["passed"]:
                        src, vres = src_mt, vres_mt
                        rescued_mt.add(id(cand))
                        attempts.append(vres_mt)
            if vres["passed"]:
                ptx_occ = float((vres.get("ptxas") or {}).get("occupancy_pct") or 0.0)
                if (vres.get("ptxas") or {}).get("occ_cliff") is not None:
                    fb_occ = float((cliff_fallback[2].get("ptxas") or {}).get("occupancy_pct") or 0.0) if cliff_fallback else -1.0
                    if cliff_fallback is None or ptx_occ > fb_occ:
                        cliff_fallback = (cand, src, vres)
                    continue
                if cliff_fallback is not None:
                    fb_occ = float((cliff_fallback[2].get("ptxas") or {}).get("occupancy_pct") or 0.0)
                    if ptx_occ < fb_occ:
                        continue
                cand_rank = _clean_rank(cand, vres)
                if best_clean is None or best_clean_rank is None or cand_rank > best_clean_rank:
                    best_clean = (cand, src, vres)
                    best_clean_rank = cand_rank
                fai_d = vres.get("faial") or {}
                if int(fai_d.get("bc_approx_only") or 0) == 0 and float(fai_d.get("ua_max_overfetch_ratio") or 0.0) <= 1.25:
                    selected_cand, selected_src, selected_vres = best_clean
                    break
        if selected_cand is None and best_clean is not None:
            selected_cand, selected_src, selected_vres = best_clean
        if selected_cand is None and cliff_fallback is not None:
            selected_cand, selected_src, fb_vres = cliff_fallback
            selected_vres = fb_vres
            fb_vres.setdefault("notes", []).extend(
                list((fb_vres.get("ptxas") or {}).get("occ_warnings") or [])
            )
        if selected_cand is not None and selected_src is not None:
            if eff_mma_tp == "on":
                mma_tp_applied = True
                mma_tp_probe = {"mode": "on", "status": "FORCED_ON", "reason": "`--mma-throughput on` passed full verification"}
            elif eff_mma_tp == "auto" and selected_vres is not None:
                if id(selected_cand) in rescued_mt:
                    mma_tp_applied = True
                    mma_tp_probe = {
                        "mode": "auto",
                        "status": "ADOPTED",
                        "reason": "rescued register spill under -maxrregcount with #pragma nv_mma_throughput (0 B stack, 0 spills)",
                    }
                else:
                    mma_tp_applied, selected_src, mma_tp_probe = _probe_mma_throughput(
                        base_src=selected_src,
                        base_vres=selected_vres,
                        plan=plan,
                        cand=selected_cand,
                        kernel_name=eff_kname,
                        standalone=standalone,
                    )

    passed = (selected_cand is not None) if verify else True
    written_path: str | None = None
    shared_hdr_written_path: str | None = None
    bench_written_path: str | None = None
    final_kernel_src = selected_src

    if passed and selected_cand is not None and selected_src is not None and shared_header_path is not None:
        shared_header_path.parent.mkdir(parents=True, exist_ok=True)
        existing_hdr = shared_header_path.read_text(encoding="utf-8") if shared_header_path.is_file() else None
        if out_path is not None:
            try:
                hdr_inc = str(shared_header_path.resolve().relative_to(out_path.resolve().parent))
            except ValueError:
                hdr_inc = str(shared_header_path.resolve())
        else:
            hdr_inc = shared_header_path.name
        hdr_src, thin_kernel_src = render_shared_header_and_kernel(
            plan=plan,
            cand=selected_cand,
            kernel_name=eff_kname,
            shared_header_inc=hdr_inc,
            existing_header_text=existing_hdr,
        )
        shared_header_path.write_text(hdr_src, encoding="utf-8")
        shared_hdr_written_path = str(shared_header_path)
        tp_sm = int(plan["sm_num"]) if eff_mma_tp == "auto" else None
        final_kernel_src = _inject_mma_throughput_pragma(thin_kernel_src, eff_kname, target_sm_num=tp_sm) if mma_tp_applied else thin_kernel_src

    if passed and final_kernel_src is not None and out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(final_kernel_src, encoding="utf-8")
        written_path = str(out_path)
    if passed and selected_cand is not None and final_kernel_src is not None and emit_bench_path is not None:
        emit_bench_path.parent.mkdir(parents=True, exist_ok=True)
        inc_name: str | None = None
        if out_path is not None:
            try:
                inc_name = str(out_path.resolve().relative_to(emit_bench_path.resolve().parent))
            except ValueError:
                inc_name = str(out_path.resolve())
        bench_src = render_bench_harness(
            plan=plan,
            cand=selected_cand,
            kernel_name=eff_kname,
            kernel_include_name=inc_name,
            bench_filename=emit_bench_path.name,
            inline_kernel_src=(None if inc_name else final_kernel_src),
        )
        emit_bench_path.write_text(bench_src, encoding="utf-8")
        bench_written_path = str(emit_bench_path)

    return {
        "kind": "codegen",
        "passed": passed,
        "verified": verify,
        "standalone": standalone and (shared_header_path is None),
        "op": plan["op"],
        "sm": plan["sm"],
        "rung": plan["rung"],
        "rung_id": plan.get("rung_id"),
        "quant": plan["quant"],
        "epilogue": plan["epilogue"],
        "out_epilogue": plan.get("out_epilogue"),
        "io_dtype": plan.get("io_dtype"),
        "part_dtype": plan.get("part_dtype"),
        "kv_pack": plan.get("kv_pack"),
        "scale_fmt": plan.get("scale_fmt"),
        "fast_exp": plan.get("fast_exp"),
        "anti_licm": plan.get("anti_licm"),
        "mma_throughput": eff_mma_tp,
        "mma_throughput_applied": mma_tp_applied,
        "mma_throughput_probe": mma_tp_probe,
        "split_kv_mode": plan.get("split_kv_mode"),
        "split_k_mode": plan.get("split_k_mode"),
        "split_active": plan.get("split_active"),
        "batch_invariant": plan.get("batch_invariant"),
        "d_m_ptr": plan.get("d_m_ptr"),
        "caps_source": plan.get("caps_source"),
        "hw_features": plan.get("hw_features"),
        "device_geom": plan.get("device_geom"),
        "wave_plan": plan.get("wave_plan"),
        "host_launch_plan_cpp": (
            render_wave_host_helpers_cpp(
                op=op,
                sm_num=int(plan["sm_num"]),
                bm=int(selected_cand.get("bm") or 0),
                bn=int(selected_cand.get("bn") or 0),
                bk=int(selected_cand.get("bk") or 0),
                scale_word_k=int(_SCALE_WORD_K.get(quant or "", 0)),
                page_tokens=int(selected_cand.get("page_tokens") or 32),
            )
            if (selected_cand is not None and op in ("attn_decode", "imma", "imma_s4"))
            else None
        ),
        "kernel_name": eff_kname,
        "out_path": written_path,
        "shared_header_path": shared_hdr_written_path,
        "bench_path": bench_written_path,
        "elapsed_ms": int((time.monotonic() - t0) * 1000),
        "warnings": list(plan["warnings"]),
        "selected_policy": selected_cand,
        "attempts": attempts,
        "source_lines": len(final_kernel_src.splitlines()) if final_kernel_src else 0,
        "source_preview": final_kernel_src if (out_path is None and final_kernel_src is not None) else None,
    }

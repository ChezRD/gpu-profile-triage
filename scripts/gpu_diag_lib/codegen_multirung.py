"""Multi-rung portable bundle emitter (`--rungs all | r0_dp4a,...`).

Emits a self-contained 3-layer CUDA bundle without `#if __CUDA_ARCH__` or skill-path
dependencies, mirroring a `common/ + rungs/<rung>/` build layout.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from . import codegen_abi_gen, codegen_py_demo
from .codegen_bundle import build_pipeline_graph
from .codegen_bundle_api import (
    CG_BUNDLE_API_VERSION,
    render_cg_bundle_api_h,
    render_cg_launcher_cu,
)
from .codegen_bundle_gate import extract_global_c_abi
from .codegen_codec_registry import CG_RING_ABI_VERSION, render_cg_ring_abi_h
from .codegen_multirung_parts.common_render import (
    _DIRECT_OUT_EPILOGUES,
    _EXTENDED_RUNG_ANCHORS,
    _SPEC_CG_KEYS,
    _compiler_track_for_sm,
    _extract_kernel_decls,
    _extract_top_level_symbols,
    _render_dispatch_hpp,
    _render_prim_header,
    _render_section_header,
    _sec_filename,
    _sm_cmake_arch,
    _strip_comments,
    _strip_launch_bounds,
    parse_rungs_spec,
)
from .codegen_multirung_parts.deep_verify import (
    _check_bundle_portability,
    _run_deep_verify,
)
from .codegen_multirung_parts.emit_helpers import (
    _build_variant_record,
    _partition_primitives,
    _register_or_check_role_abi,
    _render_cmake_lists,
    _render_role_tu,
    _render_role_variants_tu,
    _render_rung_cmake,
)
from .codegen_multirung_parts.emit_phases import (
    _emit_rung_headers_and_jobs,
    _materialize_role_tus,
    _plan_rungs_and_records,
    _verify_ptxas_for_jobs,
)
from .codegen_pipeline_api import (
    render_cg_pipeline_api_h,
    render_cg_pipeline_exec_c,
)
from .codegen_regime_basis import (
    BUNDLE_ABI_VERSION,
    BUNDLE_SCHEMA_VERSION,
    RUNG_CAPABILITY_DAG,
)
from .codegen_runtime_api import (
    render_cg_runtime_loader_c,
    render_cg_runtime_loader_h,
)
from .codegen_tool import (
    _PRIM_BLOCK_RE,
    _SECTION_BLOCK_RE,
    TEMPLATES_DIR,
    _load_tagged_blocks,
)

__all__ = [
    "_DIRECT_OUT_EPILOGUES",
    "_EXTENDED_RUNG_ANCHORS",
    "_SPEC_CG_KEYS",
    "_build_variant_record",
    "_compiler_track_for_sm",
    "_extract_kernel_decls",
    "_extract_top_level_symbols",
    "_partition_primitives",
    "_register_or_check_role_abi",
    "_render_cmake_lists",
    "_render_dispatch_hpp",
    "_render_prim_header",
    "_render_role_tu",
    "_render_role_variants_tu",
    "_render_rung_cmake",
    "_render_section_header",
    "_sec_filename",
    "_sm_cmake_arch",
    "_strip_comments",
    "_strip_launch_bounds",
    "emit_multirung_bundle",
    "extract_global_c_abi",
    "parse_rungs_spec",
]


def emit_multirung_bundle(
    *,
    out_dir: Path,
    rungs: str | list[str] | tuple[str, ...],
    fusion_level: str = "L1",
    model_traits: str | dict[str, str] | None = None,
    weight_quants: str | list[str] | tuple[str, ...] | None = None,
    sm_count: int | None = None,
    l2_mb: float | None = None,
    batch_size: int = 1,
    include_training: bool = False,
    include_vision: bool = False,
    include_collective: bool = False,
    include_requant: bool = False,
    profile: str | None = None,
    verify: bool = True,
    deep_verify: bool | None = None,
    variants: str = "1",
    op: str | None = None,
    quant: str | None = None,
    epilogue: str | None = None,
    out_epilogue: str | None = None,
    io_dtype: str | None = None,
    part_dtype: str | None = None,
    kv_pack: str | None = None,
    page_tokens: int | None = None,
    scale_fmt: str | None = None,
    fast_exp: str | None = None,
    split_kv: str | None = None,
    split_size: int | None = None,
    split_k: str | None = None,
    batch_invariant: bool = False,
    d_m_ptr: bool = False,
    n_q_heads: int | None = None,
    n_kv_heads: int | None = None,
    vram_gb: float | None = None,
    anti_licm: bool = False,
    mma_throughput: str | None = None,
    group_m: int | None = None,
    top_k: int | None = None,
    max_regs: int | None = None,
    threads: int | None = None,
    max_smem_kb: float | None = None,
    min_ctas: int | None = None,
    m_dim: int | None = None,
    n_dim: int | None = None,
    k_dim: int | None = None,
    head_dim: int | None = None,
    emit_py_demo: bool = False,
) -> dict[str, Any]:
    """Generate a self-contained `cg_bundle_v2` multi-rung `common/ + rungs/<rung>/` CUDA bundle + `CMakeLists.txt`."""
    eff_deep_verify = bool(verify if deep_verify is None else deep_verify)
    variants_norm = str(variants or "1").strip().lower()
    if variants_norm not in ("1", "regime"):
        raise ValueError(f"Unsupported `--variants` mode `{variants}` (expected `1` or `regime`).")
    if profile is not None and op is not None:
        raise ValueError("Do not combine `--profile` with `--op`.")
    if op is None:
        _single_only = [
            nm
            for nm, active in (
                ("--part-dtype", part_dtype not in (None, "fp32")),
                ("--batch-invariant", bool(batch_invariant)),
                ("--d-m-ptr", bool(d_m_ptr)),
                ("--page-tokens", page_tokens is not None),
                ("--split-size", split_size is not None),
                ("--group-m", group_m is not None),
                ("--top-k", top_k is not None),
                ("--max-regs", max_regs is not None),
                ("--threads", threads is not None),
                ("--max-smem-kb", max_smem_kb is not None),
                ("--min-ctas", min_ctas is not None),
                ("--anti-licm", bool(anti_licm)),
            )
            if active
        ]
        if _single_only:
            raise ValueError(
                f"Single-op override flag(s) {', '.join(_single_only)} require `--op` under `--rungs --emit-bundle`."
            )

    req_rungs = parse_rungs_spec(rungs)
    prim_blocks = _load_tagged_blocks(TEMPLATES_DIR / "arch_primitives.cuh", _PRIM_BLOCK_RE)
    prim_order = list(prim_blocks.keys())
    prim_syms = {t: _extract_top_level_symbols(body) for t, body in prim_blocks.items()}
    sec_cache: dict[str, dict[str, str]] = {}

    def _get_sec(skel_f: str, sec_t: str) -> str:
        if skel_f not in sec_cache:
            sec_cache[skel_f] = _load_tagged_blocks(TEMPLATES_DIR / skel_f, _SECTION_BLOCK_RE)
        return sec_cache[skel_f][sec_t]

    skipped_rungs, rung_plans, rung_records, rung_prim_sets, sec_rungs, all_roles = _plan_rungs_and_records(
        req_rungs=req_rungs, op=op, quant=quant, epilogue=epilogue, out_epilogue=out_epilogue,
        io_dtype=io_dtype, part_dtype=part_dtype, kv_pack=kv_pack, page_tokens=page_tokens,
        scale_fmt=scale_fmt, fast_exp=fast_exp, split_kv=split_kv, split_size=split_size,
        split_k=split_k, batch_invariant=batch_invariant, d_m_ptr=d_m_ptr, anti_licm=anti_licm,
        mma_throughput=mma_throughput, group_m=group_m, top_k=top_k, max_regs=max_regs,
        threads=threads, max_smem_kb=max_smem_kb, min_ctas=min_ctas, n_q_heads=n_q_heads,
        n_kv_heads=n_kv_heads, vram_gb=vram_gb, m_dim=m_dim, n_dim=n_dim, k_dim=k_dim,
        head_dim=head_dim, batch_size=batch_size, fusion_level=fusion_level, model_traits=model_traits,
        weight_quants=weight_quants,
        sm_count=sm_count, l2_mb=l2_mb, include_training=include_training, include_vision=include_vision,
        include_collective=include_collective, include_requant=include_requant, profile=profile, variants_norm=variants_norm,
    )

    emitted_rungs = [r for r in req_rungs if r in rung_plans]
    if not emitted_rungs:
        reasons = "; ".join(f"{s['rung']}: {s['reason']}" for s in skipped_rungs)
        raise ValueError(f"No rungs could be planned for the requested traits ({reasons}).")

    common_prims, rung_prims = _partition_primitives(
        emitted_rungs=emitted_rungs, rung_prim_sets=rung_prim_sets,
        prim_blocks=prim_blocks, prim_order=prim_order, prim_syms=prim_syms,
    )
    shared_secs = sorted(sc for sc, rs in sec_rungs.items() if len(rs) >= 2)
    shared_sec_set = set(shared_secs)
    sec_syms = {sc: _extract_top_level_symbols(_get_sec(sc[0], sc[1])) for sc in sec_rungs}

    common_dir = out_dir / "common"
    common_sec_dir = common_dir / "sections"
    common_sec_dir.mkdir(parents=True, exist_ok=True)
    written_files: list[Path] = []

    p_common = common_dir / "primitives.cuh"
    from .codegen_tool_parts.policy_render import load_policy_templates, policy_template_keys_for_ops

    _pol_tpls = load_policy_templates()
    _bundle_ops = {str(rec["plan"]["op"]) for rs in rung_records.values() for rec in rs}
    _pol_keys = policy_template_keys_for_ops(_bundle_ops)
    _pol_block = "\n\n".join(_pol_tpls[k] for k in _pol_keys if k in _pol_tpls)
    _common_src = _render_prim_header(
        f"Shared primitives identical across all {len(emitted_rungs)} generated rungs (0 collisions, 0 #if __CUDA_ARCH__).",
        common_prims, prim_blocks,
    )
    if _pol_block:
        if "}  // namespace gpu_triage_cg" in _common_src:
            _common_src = _common_src.replace(
                "}  // namespace gpu_triage_cg",
                f"{_pol_block}\n\n}}  // namespace gpu_triage_cg",
            )
        else:
            _common_src += f"\nnamespace gpu_triage_cg {{\n{_pol_block}\n}}  // namespace gpu_triage_cg\n"
    p_common.write_text(_common_src, encoding="utf-8")
    written_files.append(p_common)

    p_ring = common_dir / "cg_ring_abi.h"
    ring_abi_src = render_cg_ring_abi_h()
    p_ring.write_text(ring_abi_src, encoding="utf-8")
    ring_abi_sha = hashlib.sha256(ring_abi_src.encode("utf-8")).hexdigest()
    written_files.append(p_ring)

    p_api = common_dir / "cg_bundle_api.h"
    bundle_api_src = render_cg_bundle_api_h()
    p_api.write_text(bundle_api_src, encoding="utf-8")
    bundle_api_sha = hashlib.sha256(bundle_api_src.encode("utf-8")).hexdigest()
    written_files.append(p_api)

    p_rt_h = common_dir / "cg_runtime_loader.h"
    rt_h_src = render_cg_runtime_loader_h()
    p_rt_h.write_text(rt_h_src, encoding="utf-8")
    rt_h_sha = hashlib.sha256(rt_h_src.encode("utf-8")).hexdigest()
    written_files.append(p_rt_h)

    p_codec_h = common_dir / "cg_codec_abi.h"
    codec_abi_src = codegen_abi_gen.render_cg_codec_abi_h()
    p_codec_h.write_text(codec_abi_src, encoding="utf-8")
    codec_abi_sha = hashlib.sha256(codec_abi_src.encode("utf-8")).hexdigest()
    written_files.append(p_codec_h)

    p_req_h = common_dir / "cg_requant_abi.h"
    requant_abi_src = codegen_abi_gen.render_cg_requant_abi_h()
    p_req_h.write_text(requant_abi_src, encoding="utf-8")
    requant_abi_sha = hashlib.sha256(requant_abi_src.encode("utf-8")).hexdigest()
    written_files.append(p_req_h)

    p_codec_c = common_dir / "cg_codec_table.c"
    p_codec_c.write_text(codegen_abi_gen.render_cg_codec_table_c(), encoding="utf-8")
    written_files.append(p_codec_c)

    p_req_c = common_dir / "cg_requant_table.c"
    p_req_c.write_text(codegen_abi_gen.render_cg_requant_table_c(), encoding="utf-8")
    written_files.append(p_req_c)

    requant_plan_rel: str | None = None
    _render_plan_fn = getattr(codegen_abi_gen, "render_cg_requant_plan_c", None)
    if callable(_render_plan_fn):
        p_plan_c = common_dir / "cg_requant_plan.c"
        p_plan_c.write_text(str(_render_plan_fn()), encoding="utf-8")
        requant_plan_rel = "common/cg_requant_plan.c"
        written_files.append(p_plan_c)

    moe_mixed_exec_rel: str | None = None
    _render_moe_fn = getattr(codegen_abi_gen, "render_cg_moe_mixed_exec_c", None)
    if callable(_render_moe_fn):
        p_moe_c = common_dir / "cg_moe_mixed_exec.c"
        p_moe_c.write_text(str(_render_moe_fn()), encoding="utf-8")
        moe_mixed_exec_rel = "common/cg_moe_mixed_exec.c"
        written_files.append(p_moe_c)

    requant_exec_rel: str | None = None
    _render_req_exec_fn = getattr(codegen_abi_gen, "render_cg_requant_exec_c", None)
    if callable(_render_req_exec_fn):
        p_req_exec_c = common_dir / "cg_requant_exec.c"
        p_req_exec_c.write_text(str(_render_req_exec_fn()), encoding="utf-8")
        requant_exec_rel = "common/cg_requant_exec.c"
        written_files.append(p_req_exec_c)

    cpu_exec_rels: list[str] = []
    _render_cpu_fn = getattr(codegen_abi_gen, "render_cg_cpu_exec_sources", None)
    if callable(_render_cpu_fn):
        for fname, src in dict(_render_cpu_fn()).items():
            p_cpu = common_dir / fname
            p_cpu.write_text(str(src), encoding="utf-8")
            cpu_exec_rels.append(f"common/{fname}")
            written_files.append(p_cpu)

    rust_ffi_rel: str | None = None
    _render_rs_fn = getattr(codegen_abi_gen, "render_cg_ffi_rs", None)
    if callable(_render_rs_fn):
        p_rs = out_dir / "bindings" / "rust" / "cg_ffi.rs"
        p_rs.parent.mkdir(parents=True, exist_ok=True)
        p_rs.write_text(str(_render_rs_fn()), encoding="utf-8")
        rust_ffi_rel = "bindings/rust/cg_ffi.rs"

    p_pipe_h = common_dir / "cg_pipeline_api.h"
    pipe_graph = None

    for sc in shared_secs:
        sf = common_sec_dir / _sec_filename(sc[0], sc[1])
        sc_extra = ['#include "../cg_ring_abi.h"'] if sc[0] == "skel_autonomous_ring.cuh" else None
        sf.write_text(
            _render_section_header(
                f"Shared section {sc[0]}:{sc[1]} reused across {len(sec_rungs[sc])} rungs (emitted once, 0 clones).",
                [(sc, _get_sec(sc[0], sc[1]))], extra_includes=sc_extra,
            ),
            encoding="utf-8",
        )
        written_files.append(sf)

    from .docker_tool import resolve_dynamic_cpu_budget

    def _multirung_workers(n_tasks: int, *, heavy: bool = False) -> int:
        if n_tasks <= 1:
            return 1
        cap = resolve_dynamic_cpu_budget(default_cap=(10 if heavy else 12))
        return max(1, min(n_tasks, cap))

    rung_header_info, role_jobs = _emit_rung_headers_and_jobs(
        emitted_rungs=emitted_rungs, rung_plans=rung_plans, rung_records=rung_records,
        rung_prims=rung_prims, prim_blocks=prim_blocks, sec_rungs=sec_rungs,
        sec_syms=sec_syms, shared_sec_set=shared_sec_set, get_sec=_get_sec,
        out_dir=out_dir, written_files=written_files,
    )
    ptx_regime_results: dict[tuple[str, str], list[tuple[str, dict[str, Any], dict[str, Any]]]] = {}
    ptx_single_results: dict[tuple[str, str], tuple[dict[str, Any], str, list[tuple[str, str]], dict[str, Any]]] = {}
    if verify:
        ptx_regime_results, ptx_single_results = _verify_ptxas_for_jobs(
            role_jobs=role_jobs, common_dir=common_dir, variants_norm=variants_norm,
            multirung_workers=_multirung_workers,
        )
    rung_meta, roles_spec, dv_ctx, all_passed, total_kernels = _materialize_role_tus(
        emitted_rungs=emitted_rungs, rung_header_info=rung_header_info, role_jobs=role_jobs,
        rung_prims=rung_prims, variants_norm=variants_norm, verify=verify,
        ptx_regime_results=ptx_regime_results, ptx_single_results=ptx_single_results,
        written_files=written_files, extract_abi_fn=extract_global_c_abi,
    )

    default_rung = "r2b_ada" if "r2b_ada" in emitted_rungs else emitted_rungs[0]
    p_disp = common_dir / "dispatch.hpp"
    p_disp.write_text(_render_dispatch_hpp(emitted_rungs=emitted_rungs, rung_meta=rung_meta, all_roles=all_roles), encoding="utf-8")
    written_files.append(p_disp)

    p_launch = common_dir / "cg_launcher.cu"
    p_launch.write_text(render_cg_launcher_cu(emitted_rungs=emitted_rungs, rung_meta=rung_meta, all_roles=all_roles), encoding="utf-8")
    written_files.append(p_launch)

    p_rt_c = common_dir / "cg_runtime_loader.c"
    p_rt_c.write_text(render_cg_runtime_loader_c(emitted_rungs=emitted_rungs, rung_meta=rung_meta), encoding="utf-8")
    written_files.append(p_rt_c)

    first_plan = rung_plans[emitted_rungs[0]]
    pipe_graph = build_pipeline_graph(
        roles_spec=roles_spec,
        model_traits=first_plan.get("model_traits"),
        profile=first_plan.get("profile"),
    )
    pipe_h_src = render_cg_pipeline_api_h(roles_spec=roles_spec, pipeline_graph=pipe_graph)
    p_pipe_h.write_text(pipe_h_src, encoding="utf-8")
    pipe_h_sha = hashlib.sha256(pipe_h_src.encode("utf-8")).hexdigest()
    written_files.append(p_pipe_h)

    p_pipe_c = common_dir / "cg_pipeline_exec.c"
    p_pipe_c.write_text(render_cg_pipeline_exec_c(roles_spec=roles_spec), encoding="utf-8")
    written_files.append(p_pipe_c)

    p_cmake = out_dir / "CMakeLists.txt"
    p_cmake.write_text(_render_cmake_lists(emitted_rungs, default_rung), encoding="utf-8")
    written_files.append(p_cmake)

    _check_bundle_portability(written_files)
    deep_verify_summary: dict[str, Any] | None = None
    if eff_deep_verify:
        deep_ok, deep_verify_summary = _run_deep_verify(
            written_files=written_files, out_dir=out_dir, common_dir=common_dir,
            rung_meta=rung_meta, dv_ctx=dv_ctx, multirung_workers=_multirung_workers,
        )
        all_passed = all_passed and deep_ok

    manifest_rungs = {
        r: {
            "anchor_sm": m["anchor_sm"],
            "sm_num": m["sm_num"],
            "compiler_track": m["compiler_track"],
            "define": m["define"],
            "prim_count": m["prim_count"],
            "override_section_count": m["override_section_count"],
            "kernel_count": len(m["kernels"]),
            "passed": all(k["passed"] for k in m["kernels"]),
            "warnings": m["warnings"],
            "notes": m["notes"],
            "kernels": [
                {k: v for k, v in ke.items() if k != "decls"}
                for ke in m["kernels"]
            ],
            "role_tables": m["role_tables"],
        }
        for r, m in rung_meta.items()
    }
    codec_dispatch_table: dict[str, dict[str, Any]] = {}
    for r in emitted_rungs:
        for cw, cmeta in (rung_plans[r].get("codec_availability") or {}).items():
            entry = codec_dispatch_table.setdefault(cw, {
                "codec_id": int(cmeta["codec_id"]),
                "prefill_role": None,
                "decode_role": None,
                "required_basis": str(cmeta["required_basis"]),
                "norm_role": str(cmeta["norm_role"]),
                "rungs": {},
            })
            if cmeta.get("prefill_role"):
                entry["prefill_role"] = str(cmeta["prefill_role"])
            if cmeta.get("decode_role"):
                entry["decode_role"] = str(cmeta["decode_role"])
            entry["rungs"][r] = {
                "available": bool(cmeta["available"]),
                "reason": cmeta.get("reason"),
                "prefill_role": str(cmeta["prefill_role"]) if cmeta.get("prefill_role") else None,
                "decode_role": str(cmeta["decode_role"]) if cmeta.get("decode_role") else None,
            }

    manifest = {
        "kind": "codegen_multirung_bundle",
        "schema_version": BUNDLE_SCHEMA_VERSION,
        "abi_version": BUNDLE_ABI_VERSION,
        "passed": all_passed,
        "verified": verify,
        "fast_verify_only": bool(verify and not eff_deep_verify),
        "variants_mode": variants_norm,
        "fusion_level": first_plan["fusion_level"],
        "profile": first_plan.get("profile"),
        "model_traits": first_plan["model_traits"],
        **({"weight_quants": first_plan["weight_quants"]} if first_plan.get("weight_quants") else {}),
        "kv_layer_policy": first_plan.get("kv_layer_policy"),
        "default_rung": default_rung,
        "requested_rungs": req_rungs,
        "emitted_rungs": emitted_rungs,
        "skipped_rungs": skipped_rungs,
        "rungs_dag": {
            r: {
                "anchor_sm": RUNG_CAPABILITY_DAG[r]["anchor_sm"],
                "sm_num": RUNG_CAPABILITY_DAG[r]["sm_num"],
                "parent_rung": RUNG_CAPABILITY_DAG[r]["parent_rung"],
                "max_smem_per_sm": RUNG_CAPABILITY_DAG[r]["max_smem_per_sm"],
                "max_warps_per_sm": RUNG_CAPABILITY_DAG[r]["max_warps_per_sm"],
                "supported_isa_features": list(RUNG_CAPABILITY_DAG[r]["supported_isa_features"]),
            }
            for r in emitted_rungs
            if r in RUNG_CAPABILITY_DAG
        },
        "roles_spec": roles_spec,
        **({"codec_dispatch_table": codec_dispatch_table} if codec_dispatch_table else {}),
        "pipeline_graph": pipe_graph,
        "common": {
            "primitives_file": "common/primitives.cuh",
            "primitive_count": len(common_prims),
            "shared_section_count": len(shared_secs),
            "shared_sections": [f"common/sections/{_sec_filename(a, b)}" for a, b in shared_secs],
            "dispatch_header": "common/dispatch.hpp",
            "bundle_api_header": "common/cg_bundle_api.h",
            "launcher_source": "common/cg_launcher.cu",
            "runtime_loader_header": "common/cg_runtime_loader.h",
            "runtime_loader_source": "common/cg_runtime_loader.c",
            "runtime_loader_header_sha256": rt_h_sha,
            "pipeline_api_header": "common/cg_pipeline_api.h",
            "pipeline_exec_source": "common/cg_pipeline_exec.c",
            "pipeline_api_header_sha256": pipe_h_sha,
            "codec_abi_header": "common/cg_codec_abi.h",
            "codec_abi_sha256": codec_abi_sha,
            "codec_table_source": "common/cg_codec_table.c",
            "requant_abi_header": "common/cg_requant_abi.h",
            "requant_abi_sha256": requant_abi_sha,
            "requant_table_source": "common/cg_requant_table.c",
            **({"requant_plan_source": requant_plan_rel} if requant_plan_rel else {}),
            **({"moe_mixed_exec_source": moe_mixed_exec_rel} if moe_mixed_exec_rel else {}),
            **({"requant_exec_source": requant_exec_rel} if requant_exec_rel else {}),
            **({"cpu_exec_sources": cpu_exec_rels} if cpu_exec_rels else {}),
            **({"rust_ffi_bindings": rust_ffi_rel} if rust_ffi_rel else {}),
            "bundle_api_version": CG_BUNDLE_API_VERSION,
            "bundle_api_sha256": bundle_api_sha,
            "ring_abi_header": "common/cg_ring_abi.h",
            "ring_abi_version": CG_RING_ABI_VERSION,
            "ring_abi_sha256": ring_abi_sha,
        },
        "build_file": "CMakeLists.txt",
        "out_dir": str(out_dir),
        "roles": all_roles,
        "kernel_count": total_kernels,
        "deep_verify": deep_verify_summary,
        "rungs": manifest_rungs,
    }
    (out_dir / "bundle_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    if emit_py_demo:
        codegen_py_demo.emit_py_demo(out_dir)
    return manifest

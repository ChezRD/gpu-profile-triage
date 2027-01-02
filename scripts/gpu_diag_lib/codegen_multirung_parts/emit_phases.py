"""Phase helpers for multi-rung planning, header emission, ptxas ranking, and role materialization."""
from __future__ import annotations

import tempfile
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from ..codegen_bundle import _check_codec_sm_support, parse_weight_quants, plan_fusion_bundle
from ..codegen_policy import parse_sm_arch, synthesize_policies
from ..codegen_regime_basis import (
    can_rung_inherit_variant,
    compute_table_sha256,
    score_offline_candidate,
    select_regime_candidates,
)
from ..codegen_tool import _select_primitive_tags, _select_section_specs
from ..codegen_wave import RUNG_SPECS
from ..ptxas_tool import run_ptxas_matrix
from .common_render import (
    _DIRECT_OUT_EPILOGUES,
    _EXTENDED_RUNG_ANCHORS,
    _SPEC_CG_KEYS,
    _compiler_track_for_sm,
    _render_prim_header,
    _render_section_header,
    _sec_filename,
    _sm_cmake_arch,
)
from .emit_helpers import (
    _build_variant_record,
    _register_or_check_role_abi,
    _render_role_tu,
    _render_role_variants_tu,
    _render_rung_cmake,
)


def _plan_rungs_and_records(
    *,
    req_rungs: list[str],
    op: str | None,
    quant: str | None,
    epilogue: str | None,
    out_epilogue: str | None,
    io_dtype: str | None,
    part_dtype: str | None,
    kv_pack: str | None,
    page_tokens: int | None,
    scale_fmt: str | None,
    fast_exp: str | None,
    split_kv: str | None,
    split_size: int | None,
    split_k: str | None,
    batch_invariant: bool,
    d_m_ptr: bool,
    anti_licm: bool,
    mma_throughput: str | None,
    group_m: int | None,
    top_k: int | None,
    max_regs: int | None,
    threads: int | None,
    max_smem_kb: float | None,
    min_ctas: int | None,
    n_q_heads: int | None,
    n_kv_heads: int | None,
    vram_gb: float | None,
    m_dim: int | None,
    n_dim: int | None,
    k_dim: int | None,
    head_dim: int | None,
    batch_size: int,
    fusion_level: str,
    model_traits: str | dict[str, str] | None,
    weight_quants: str | list[str] | tuple[str, ...] | None = None,
    sm_count: int | None,
    l2_mb: float | None,
    include_training: bool,
    include_vision: bool,
    include_collective: bool,
    profile: str | None,
    variants_norm: str,
    include_requant: bool = False,
) -> tuple[
    list[dict[str, str]],
    dict[str, dict[str, Any]],
    dict[str, list[dict[str, Any]]],
    dict[str, set[str]],
    dict[tuple[str, str], set[str]],
    list[str],
]:
    skipped_rungs: list[dict[str, str]] = []
    rung_plans: dict[str, dict[str, Any]] = {}
    rung_records: dict[str, list[dict[str, Any]]] = {}
    rung_prim_sets: dict[str, set[str]] = {}
    sec_rungs: dict[tuple[str, str], set[str]] = {}
    all_roles: list[str] = []
    seen_roles: set[str] = set()
    seen_knames: dict[str, tuple[str, str]] = {}

    wq_list = parse_weight_quants(weight_quants)
    primary_wq: str | None = None
    if wq_list is not None:
        # Prefer first codec supported on ALL requested rungs so `proj`/`proj_decode` ABI never drifts cross-rung.
        rung_sms: list[tuple[int, str]] = []
        for rr in req_rungs:
            sm_r = _EXTENDED_RUNG_ANCHORS.get(rr) or str(RUNG_SPECS[rr]["anchor_sm"])
            sm_norm_r, sm_num_r = parse_sm_arch(sm_r)
            rung_sms.append((sm_num_r, sm_norm_r))
        # Prefer first non-BMF codec with maximum rung coverage (all requested rungs first)
        # so `proj`/`proj_decode` ABI never drifts across rungs.
        non_bmf_cands = [
            c for c in wq_list if not c.startswith("bmf_nanoquant_")
        ] or list(wq_list)
        best_cov = 0
        for cand_w in non_bmf_cands:
            cov = sum(1 for sn, sstr in rung_sms if _check_codec_sm_support(cand_w, sn, sstr)[0])
            if cov > best_cov:
                best_cov = cov
                primary_wq = cand_w
                if cov == len(rung_sms):
                    break

    for r in req_rungs:
        ext_sm = _EXTENDED_RUNG_ANCHORS.get(r)
        try:
            if op is not None:
                anchor_sm_r = ext_sm or str(RUNG_SPECS[r]["anchor_sm"])
                spec_single: dict[str, Any] = {"role": str(op), "op": str(op), "sm": anchor_sm_r}
                for opt_k, opt_v in (
                    ("quant", quant),
                    ("epilogue", epilogue),
                    ("out_epilogue", out_epilogue),
                    ("io_dtype", io_dtype),
                    ("part_dtype", part_dtype),
                    ("kv_pack", kv_pack),
                    ("page_tokens", page_tokens),
                    ("scale_fmt", scale_fmt),
                    ("fast_exp", fast_exp),
                    ("split_kv", split_kv),
                    ("split_size", split_size),
                    ("split_k", split_k),
                    ("batch_invariant", (True if batch_invariant else None)),
                    ("d_m_ptr", (True if d_m_ptr else None)),
                    ("anti_licm", (True if anti_licm else None)),
                    ("mma_throughput", mma_throughput),
                    ("group_m", group_m),
                    ("top_k", top_k),
                    ("max_regs", max_regs),
                    ("threads", threads),
                    ("max_smem_kb", max_smem_kb),
                    ("min_ctas", min_ctas),
                    ("n_q_heads", n_q_heads),
                    ("n_kv_heads", n_kv_heads),
                    ("vram_gb", vram_gb),
                    ("m_dim", m_dim),
                    ("n_dim", n_dim),
                    ("k_dim", k_dim),
                    ("head_dim", head_dim),
                    ("batch_size", batch_size),
                ):
                    if opt_v is not None:
                        spec_single[opt_k] = opt_v
                # Probe policy synthesis upfront so unsupported rungs are skipped cleanly
                probe_kw = {k: spec_single[k] for k in _SPEC_CG_KEYS if k in spec_single}
                if m_dim is not None:
                    probe_kw["m_dim"] = m_dim
                if n_dim is not None:
                    probe_kw["n_dim"] = n_dim
                if probe_kw.get("out_epilogue") in _DIRECT_OUT_EPILOGUES:
                    probe_kw.pop("io_dtype", None)
                synthesize_policies(
                    **probe_kw,
                    rung=(None if ext_sm else r),
                    sm_count=sm_count,
                    l2_mb=l2_mb,
                    include_regime_basis=(variants_norm == "regime"),
                    max_candidates=(12 if variants_norm == "regime" else 4),
                )
                bplan = {
                    "sm": anchor_sm_r,
                    "fusion_level": fusion_level,
                    "model_traits": {},
                    "warnings": [],
                    "notes": [],
                    "kernels": [spec_single],
                }
            else:
                bplan = plan_fusion_bundle(
                    sm=ext_sm,
                    rung=(None if ext_sm else r),
                    fusion_level=fusion_level,
                    model_traits=model_traits,
                    weight_quants=wq_list,
                    primary_weight_quant=primary_wq,
                    sm_count=sm_count,
                    l2_mb=l2_mb,
                    batch_size=batch_size,
                    include_training=include_training,
                    include_vision=include_vision,
                    include_collective=include_collective,
                    include_requant=include_requant,
                    profile=profile,
                )
        except ValueError as exc:
            if len(req_rungs) == 1:
                raise
            skipped_rungs.append({"rung": r, "reason": str(exc)})
            continue

        rung_plans[r] = bplan
        rung_prim_sets[r] = set()
        recs: list[dict[str, Any]] = []
        for spec in bplan["kernels"]:
            cg_kw = {k: spec[k] for k in _SPEC_CG_KEYS if k in spec}
            for extra_k in ("m_dim", "n_dim"):
                if extra_k in spec:
                    cg_kw[extra_k] = spec[extra_k]
            if cg_kw.get("out_epilogue") in _DIRECT_OUT_EPILOGUES:
                cg_kw.pop("io_dtype", None)
            if vram_gb is not None and "vram_gb" not in cg_kw:
                cg_kw["vram_gb"] = vram_gb
            if n_q_heads is not None and "n_q_heads" not in cg_kw:
                cg_kw["n_q_heads"] = n_q_heads
            if n_kv_heads is not None and "n_kv_heads" not in cg_kw:
                cg_kw["n_kv_heads"] = n_kv_heads
            if mma_throughput is not None and "mma_throughput" not in cg_kw:
                cg_kw["mma_throughput"] = mma_throughput
            plan = synthesize_policies(
                **cg_kw,
                rung=(None if ext_sm else r),
                sm_count=sm_count,
                l2_mb=l2_mb,
                include_regime_basis=(variants_norm == "regime"),
                max_candidates=(12 if variants_norm == "regime" else 4),
            )
            cand = plan["candidates"][0]
            kname = str(plan["kernel_name"])
            if kname in seen_knames:
                role = str(spec["role"])
                kname = f"{kname}_{role}"
                if kname in seen_knames:
                    raise ValueError(f"Duplicate kernel name `{kname}` across bundle.")
            seen_knames[kname] = (r, str(spec["role"]))
            plan["kernel_name"] = kname

            tags = _select_primitive_tags(
                plan["op"],
                plan.get("quant"),
                plan.get("epilogue"),
                int(plan["sm_num"]),
                engine=cand.get("engine"),
                out_epilogue=cand.get("out_epilogue") or plan.get("out_epilogue"),
                io_dtype=str(cand.get("io_dtype") or plan.get("io_dtype") or "fp32"),
                scale_fmt=cand.get("scale_fmt") or plan.get("scale_fmt"),
                fast_exp=cand.get("fast_exp") or plan.get("fast_exp"),
                anti_licm=bool(cand.get("anti_licm") or plan.get("anti_licm")),
                bmma_hw=bool(cand.get("bmma_hw")),
                split_active=bool(plan.get("split_active")),
            )
            secs = _select_section_specs(plan, cand)
            rung_prim_sets[r].update(tags)
            for sc in secs:
                sec_rungs.setdefault(sc, set()).add(r)

            role = str(spec["role"])
            if role not in seen_roles:
                seen_roles.add(role)
                all_roles.append(role)
            recs.append({
                "role": role,
                "spec": spec,
                "plan": plan,
                "cand": cand,
                "kernel_name": kname,
                "tags": tags,
                "secs": secs,
            })
        rung_records[r] = recs

    return skipped_rungs, rung_plans, rung_records, rung_prim_sets, sec_rungs, all_roles


def _emit_rung_headers_and_jobs(
    *,
    emitted_rungs: list[str],
    rung_plans: dict[str, dict[str, Any]],
    rung_records: dict[str, list[dict[str, Any]]],
    rung_prims: dict[str, list[str]],
    prim_blocks: dict[str, str],
    sec_rungs: dict[tuple[str, str], set[str]],
    sec_syms: dict[tuple[str, str], set[str]],
    shared_sec_set: set[tuple[str, str]],
    get_sec: Callable[[str, str], str],
    out_dir: Path,
    written_files: list[Path],
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    rung_header_info: dict[str, dict[str, Any]] = {}
    role_jobs: list[dict[str, Any]] = []
    for r in emitted_rungs:
        bplan = rung_plans[r]
        anchor_sm = str(bplan["sm"])
        sm_arch, sm_num = _sm_cmake_arch(anchor_sm)
        track = _compiler_track_for_sm(anchor_sm)
        define_name = f"CG_TARGET_RUNG_{r.upper()}"
        rdir = out_dir / "rungs" / r
        rdir.mkdir(parents=True, exist_ok=True)

        p_rung = rdir / "primitives.cuh"
        p_rung.write_text(
            _render_prim_header(
                f"Rung-specific primitives for {r} ({anchor_sm}, {track}).",
                rung_prims[r],
                prim_blocks,
            ),
            encoding="utf-8",
        )
        written_files.append(p_rung)

        # Preserve exact skeleton dependency order (never alphabetical) for single-rung overrides.cuh.
        local_secs: list[tuple[str, str]] = []
        seen_local: set[tuple[str, str]] = set()
        for rec in rung_records[r]:
            for sc in rec["secs"]:
                if sec_rungs[sc] == {r} and sc not in seen_local:
                    seen_local.add(sc)
                    local_secs.append(sc)
        local_sym_map: dict[str, list[tuple[str, str]]] = {}
        for sc in local_secs:
            for s in sec_syms[sc]:
                local_sym_map.setdefault(s, []).append(sc)
        local_col_syms = {s for s, scs in local_sym_map.items() if len(scs) > 1}
        # Cap overrides.cuh below hygiene LOC ceiling (3000) by spilling whole skeletons to rungs/<rung>/sections/.
        max_ov_lines = 2200
        col_skels = {sc[0] for sc in local_secs if sec_syms[sc] & local_col_syms}
        override_secs: list[tuple[str, str]] = []
        split_local_secs: list[tuple[str, str]] = []
        ov_lines = 12
        seen_skel_ov: set[str] = set()
        ov_skels: set[str] = set()
        for sc in local_secs:
            skel_f = sc[0]
            if skel_f in col_skels:
                split_local_secs.append(sc)
                continue
            if skel_f not in seen_skel_ov:
                seen_skel_ov.add(skel_f)
                skel_cost = sum(len(get_sec(x[0], x[1]).splitlines()) + 4 for x in local_secs if x[0] == skel_f)
                if ov_lines + skel_cost <= max_ov_lines:
                    ov_skels.add(skel_f)
                    ov_lines += skel_cost
            if skel_f in ov_skels:
                override_secs.append(sc)
            else:
                split_local_secs.append(sc)
        override_set = set(override_secs)
        split_local_set = set(split_local_secs)
        # Keep dependency order intact: if a role record has an earlier section spilled to sections/,
        # spill any later override_secs from that same record into split_local_secs so overrides.cuh
        # never forward-references a symbol defined in rungs/<rung>/sections/.
        spilled_changed = True
        while spilled_changed:
            spilled_changed = False
            for rec in rung_records[r]:
                seen_spilled = False
                for sc in rec["secs"]:
                    if sc in split_local_set:
                        seen_spilled = True
                    elif seen_spilled and sc in override_set:
                        spill_skel = sc[0]
                        moved = [x for x in override_secs if x[0] == spill_skel]
                        override_secs = [x for x in override_secs if x[0] != spill_skel]
                        override_set -= set(moved)
                        split_local_secs.extend(moved)
                        split_local_set |= set(moved)
                        spilled_changed = True
                        break
                if spilled_changed:
                    break

        # Make overrides.cuh self-contained by including any shared common/sections deps used by override_secs.
        ov_dep_incs: list[str] = []
        ov_dep_seen: set[str] = set()
        if any(sc[0] == "skel_autonomous_ring.cuh" for sc in override_secs):
            ov_ring_inc = '#include "../../common/cg_ring_abi.h"'
            ov_dep_seen.add(ov_ring_inc)
            ov_dep_incs.append(ov_ring_inc)
        for rec in rung_records[r]:
            rec_has_ov = any(sc in override_set for sc in rec["secs"])
            if not rec_has_ov:
                continue
            for sc in rec["secs"]:
                if sc in shared_sec_set:
                    inc_s = f'#include "../../common/sections/{_sec_filename(sc[0], sc[1])}"'
                    if inc_s not in ov_dep_seen:
                        ov_dep_seen.add(inc_s)
                        ov_dep_incs.append(inc_s)
        p_ov = rdir / "overrides.cuh"
        p_ov.write_text(
            _render_section_header(
                f"Rung-exclusive overrides for {r} ({anchor_sm}).",
                [(sc, get_sec(sc[0], sc[1])) for sc in override_secs],
                extra_includes=ov_dep_incs,
            ),
            encoding="utf-8",
        )
        written_files.append(p_ov)

        split_local_set = set(split_local_secs)
        if split_local_secs:
            rsec_dir = rdir / "sections"
            rsec_dir.mkdir(parents=True, exist_ok=True)
            for sc in split_local_secs:
                lsf = rsec_dir / _sec_filename(sc[0], sc[1])
                ls_extra = ['#include "../../../common/cg_ring_abi.h"'] if sc[0] == "skel_autonomous_ring.cuh" else None
                lsf.write_text(
                    _render_section_header(
                        f"Rung-exclusive section {sc[0]}:{sc[1]} for {r} ({anchor_sm}).",
                        [(sc, get_sec(sc[0], sc[1]))],
                        extra_includes=ls_extra,
                    ),
                    encoding="utf-8",
                )
                written_files.append(lsf)

        rung_header_info[r] = {
            "bplan": bplan,
            "anchor_sm": anchor_sm,
            "sm_arch": sm_arch,
            "sm_num": sm_num,
            "track": track,
            "define_name": define_name,
            "rdir": rdir,
            "override_section_count": len(override_secs) + len(split_local_secs),
        }

        for rec in rung_records[r]:
            plan = rec["plan"]
            cand = rec["cand"]
            kname = rec["kernel_name"]
            role = rec["role"]
            op_cur = plan["op"]
            quant_cur = plan.get("quant")
            epilogue_cur = plan.get("epilogue")
            pol_name = f"Policy_{kname}"

            uses_ring_abi = (
                (op_cur == "sublayer_l2" and quant_cur in ("ring_poll_ctrl", "ring_commit_ctrl"))
                or (op_cur == "moe_gemm" and quant_cur == "moe_vram_ring_stream")
            )
            inc_lines = [
                "#include <cstdint>",
                *(["#include <cuda_fp16.h>"] if (op_cur == "rung_isa" and quant_cur == "hmma_884") else []),
                *(['#include "../../common/cg_ring_abi.h"'] if uses_ring_abi else []),
                '#include "../../common/primitives.cuh"',
                '#include "primitives.cuh"',
            ]
            common_incs: list[str] = []
            local_incs: list[str] = []
            seen_inc: set[str] = set()
            uses_ov = False
            for sc in rec["secs"]:
                if sc in shared_sec_set:
                    inc = f'#include "../../common/sections/{_sec_filename(sc[0], sc[1])}"'
                    if inc not in seen_inc:
                        seen_inc.add(inc)
                        common_incs.append(inc)
                elif sc in split_local_set:
                    inc = f'#include "sections/{_sec_filename(sc[0], sc[1])}"'
                    if inc not in seen_inc:
                        seen_inc.add(inc)
                        local_incs.append(inc)
                elif sc in override_set:
                    uses_ov = True
                else:
                    raise RuntimeError(f"Unassigned section {sc} on rung `{r}` role `{role}`.")
            inc_lines.extend(common_incs)
            if uses_ov:
                inc_lines.append('#include "overrides.cuh"')
            inc_lines.extend(local_incs)

            base_tags_secs = (tuple(rec["tags"]), tuple(rec["secs"]))
            compat_cands = []
            for try_cand in plan["candidates"]:
                t_tags = _select_primitive_tags(
                    op_cur, quant_cur, epilogue_cur, int(plan["sm_num"]),
                    engine=try_cand.get("engine"),
                    out_epilogue=try_cand.get("out_epilogue") or plan.get("out_epilogue"),
                    io_dtype=str(try_cand.get("io_dtype") or plan.get("io_dtype") or "fp32"),
                    scale_fmt=try_cand.get("scale_fmt") or plan.get("scale_fmt"),
                    fast_exp=try_cand.get("fast_exp") or plan.get("fast_exp"),
                    anti_licm=bool(try_cand.get("anti_licm") or plan.get("anti_licm")),
                    bmma_hw=bool(try_cand.get("bmma_hw")),
                    split_active=bool(plan.get("split_active")),
                )
                if (tuple(t_tags), tuple(_select_section_specs(plan, try_cand))) == base_tags_secs:
                    compat_cands.append(try_cand)
            if not compat_cands:
                compat_cands = [cand]

            role_jobs.append({
                "r": r,
                "rdir": rdir,
                "anchor_sm": anchor_sm,
                "sm_num": sm_num,
                "rec": rec,
                "plan": plan,
                "cand": cand,
                "kname": kname,
                "role": role,
                "op_cur": op_cur,
                "quant_cur": quant_cur,
                "epilogue_cur": epilogue_cur,
                "pol_name": pol_name,
                "inc_lines": inc_lines,
                "rel_cu": f"rungs/{r}/{role}.cu",
                "cu_path": out_dir / f"rungs/{r}/{role}.cu",
                "compat_cands": compat_cands,
            })

    return rung_header_info, role_jobs


def _verify_ptxas_for_jobs(
    *,
    role_jobs: list[dict[str, Any]],
    common_dir: Path,
    variants_norm: str,
    multirung_workers: Callable[..., int],
) -> tuple[
    dict[tuple[str, str], list[tuple[str, dict[str, Any], dict[str, Any]]]],
    dict[tuple[str, str], tuple[dict[str, Any], str, list[tuple[str, str]], dict[str, Any]]],
]:
    ptx_regime_results: dict[tuple[str, str], list[tuple[str, dict[str, Any], dict[str, Any]]]] = {}
    ptx_single_results: dict[tuple[str, str], tuple[dict[str, Any], str, list[tuple[str, str]], dict[str, Any]]] = {}

    if role_jobs:
        with tempfile.TemporaryDirectory(prefix="cg_mr_ptx_") as _ptx_tmp:
            _ptx_root = Path(_ptx_tmp)

            def _rewrite_for_tmp(txt: str, rdir_p: Path) -> str:
                out_t = txt.replace('#include "../../common/', f'#include "{common_dir.resolve().as_posix()}/')
                for local_inc in ('"primitives.cuh"', '"overrides.cuh"'):
                    out_t = out_t.replace(
                        f"#include {local_inc}",
                        f'#include "{rdir_p.resolve().as_posix()}/{local_inc.strip(chr(34))}"',
                    )
                return out_t.replace('#include "sections/', f'#include "{rdir_p.resolve().as_posix()}/sections/')

            if variants_norm == "regime":
                flat_vjobs: list[tuple[dict[str, Any], int, str, dict[str, Any]]] = []
                picked_by_key: dict[tuple[str, str], list[tuple[str, dict[str, Any]]]] = {}
                for job in role_jobs:
                    picked = select_regime_candidates(
                        job["compat_cands"],
                        variants_mode="regime",
                        max_variants=6,
                        split_k=int((job["plan"].get("wave_plan") or {}).get("n_splits") or 1),
                    )
                    picked_by_key[(job["r"], job["role"])] = picked
                    for v_idx, (reg_nm, v_cand) in enumerate(picked):
                        flat_vjobs.append((job, v_idx, reg_nm, v_cand))

                def _run_regime_ptx(item: tuple[int, tuple[dict[str, Any], int, str, dict[str, Any]]]) -> tuple[str, str, int, str, dict[str, Any], dict[str, Any]]:
                    seq_i, (job, v_idx, reg_nm, v_cand) = item
                    v_txt, _ = _render_role_tu(
                        rung=job["r"], anchor_sm=job["anchor_sm"], sm_num=job["sm_num"], role=job["role"],
                        kname=job["kname"], pol_name=job["pol_name"], inc_lines=job["inc_lines"],
                        plan=job["plan"], cand=v_cand,
                    )
                    tmp_cu = _ptx_root / f"reg_{seq_i}_{job['r']}_{job['role']}_v{v_idx}.cu"
                    tmp_cu.write_text(_rewrite_for_tmp(v_txt, job["rdir"]), encoding="utf-8")
                    ptx = run_ptxas_matrix(
                        tmp_cu,
                        archs=[job["anchor_sm"]],
                        include_dirs=[common_dir, job["rdir"]],
                        max_regs=int(v_cand["max_regs"]),
                        block_threads=int(v_cand["threads"]),
                        use_fast_math=False,
                    )
                    row = (ptx.get("rows") or [{}])[0]
                    v_ptx = {
                        "verified": True,
                        "passed": bool(ptx.get("passed")),
                        "candidate": v_cand["name"],
                        "regs": row.get("regs"),
                        "stack_bytes": row.get("stack_bytes"),
                        "spill_stores": row.get("spill_stores"),
                        "spill_loads": row.get("spill_loads"),
                        "static_smem_bytes": row.get("static_smem_bytes"),
                        "ctas_per_sm": row.get("ctas_per_sm"),
                        "occupancy_pct": row.get("occupancy_pct"),
                        "occ_cliff": row.get("occ_cliff"),
                        "failures": list(ptx.get("failures") or []),
                    }
                    return job["r"], job["role"], v_idx, reg_nm, v_cand, v_ptx

                n_pw = multirung_workers(len(flat_vjobs))
                if n_pw > 1:
                    with ThreadPoolExecutor(max_workers=n_pw) as pool:
                        raw_v = list(pool.map(_run_regime_ptx, enumerate(flat_vjobs)))
                else:
                    raw_v = [_run_regime_ptx(it) for it in enumerate(flat_vjobs)]

                grouped: dict[tuple[str, str], list[tuple[int, str, dict[str, Any], dict[str, Any]]]] = {}
                for rr, rrole, v_idx, reg_nm, v_cand, v_ptx in raw_v:
                    grouped.setdefault((rr, rrole), []).append((v_idx, reg_nm, v_cand, v_ptx))
                for key, picked in picked_by_key.items():
                    items = sorted(grouped.get(key) or [], key=lambda x: x[0])
                    surviving = [(reg_nm, v_cand, v_ptx) for _, reg_nm, v_cand, v_ptx in items if v_ptx["passed"]]
                    if not surviving:
                        reg_nm0, v_cand0 = picked[0]
                        surviving = [(reg_nm0, v_cand0, {"verified": True, "passed": False, "failures": ["No regime variant passed ptxas-matrix."]})]
                    ptx_regime_results[key] = surviving
            else:
                def _run_single_ptx(item: tuple[int, dict[str, Any]]) -> tuple[str, str, dict[str, Any], str, list[tuple[str, str]], dict[str, Any]]:
                    seq_i, job = item
                    plan = job["plan"]
                    cand_cur = job["cand"]
                    ver_rec_cur: dict[str, Any] = {"verified": True, "passed": False}
                    decls_cur: list[tuple[str, str]] = []
                    cu_text_cur = ""
                    best_ok: tuple[tuple[int, int, int, int, float, int], dict[str, Any], str, list[tuple[str, str]], dict[str, Any]] | None = None
                    tile_priority: dict[tuple[int, int], int] = {}
                    for _ci in plan["candidates"]:
                        _tk = (int(_ci.get("bm") or 0), int(_ci.get("bn") or 0))
                        if _tk not in tile_priority:
                            tile_priority[_tk] = -len(tile_priority)
                    tmp_cu = _ptx_root / f"sgl_{seq_i}_{job['r']}_{job['role']}.cu"
                    for try_cand in job["compat_cands"]:
                        cu_txt, try_decls = _render_role_tu(
                            rung=job["r"], anchor_sm=job["anchor_sm"], sm_num=job["sm_num"], role=job["role"],
                            kname=job["kname"], pol_name=job["pol_name"], inc_lines=job["inc_lines"],
                            plan=plan, cand=try_cand,
                        )
                        tmp_cu.write_text(_rewrite_for_tmp(cu_txt, job["rdir"]), encoding="utf-8")
                        ptx = run_ptxas_matrix(
                            tmp_cu,
                            archs=[job["anchor_sm"]],
                            include_dirs=[common_dir, job["rdir"]],
                            max_regs=int(try_cand["max_regs"]),
                            block_threads=int(try_cand["threads"]),
                            use_fast_math=False,
                        )
                        row = (ptx.get("rows") or [{}])[0]
                        ver_ok = bool(ptx.get("passed"))
                        try_rec = {
                            "verified": True,
                            "passed": ver_ok,
                            "candidate": try_cand["name"],
                            "regs": row.get("regs"),
                            "stack_bytes": row.get("stack_bytes"),
                            "spill_stores": row.get("spill_stores"),
                            "spill_loads": row.get("spill_loads"),
                            "static_smem_bytes": row.get("static_smem_bytes"),
                            "ctas_per_sm": row.get("ctas_per_sm"),
                            "occupancy_pct": row.get("occupancy_pct"),
                            "occ_cliff": row.get("occ_cliff"),
                            "failures": list(ptx.get("failures") or []),
                        }
                        if ver_ok:
                            tile_key = (int(try_cand.get("bm") or 0), int(try_cand.get("bn") or 0))
                            rank = score_offline_candidate(
                                cand=try_cand,
                                ptx_row=row,
                                sass_metrics=row.get("sass_metrics") if isinstance(row.get("sass_metrics"), dict) else None,
                                faial_ok=True,
                                tile_priority=tile_priority.get(tile_key, -len(tile_priority)),
                            )
                            if best_ok is None or rank > best_ok[0]:
                                best_ok = (rank, try_cand, cu_txt, try_decls, try_rec)
                            if rank[1] == 1 and not bool(try_cand.get("reg_smem_imbalanced")):
                                break
                        elif best_ok is None:
                            cand_cur = try_cand
                            cu_text_cur = cu_txt
                            decls_cur = try_decls
                            ver_rec_cur = try_rec
                    if best_ok is not None:
                        _, cand_cur, cu_text_cur, decls_cur, ver_rec_cur = best_ok
                    return job["r"], job["role"], cand_cur, cu_text_cur, decls_cur, ver_rec_cur

                n_pw = multirung_workers(len(role_jobs))
                if n_pw > 1:
                    with ThreadPoolExecutor(max_workers=n_pw) as pool:
                        raw_s = list(pool.map(_run_single_ptx, enumerate(role_jobs)))
                else:
                    raw_s = [_run_single_ptx(it) for it in enumerate(role_jobs)]
                for rr, rrole, c_win, t_win, d_win, v_win in raw_s:
                    ptx_single_results[(rr, rrole)] = (c_win, t_win, d_win, v_win)

    return ptx_regime_results, ptx_single_results


def _materialize_role_tus(
    *,
    emitted_rungs: list[str],
    rung_header_info: dict[str, dict[str, Any]],
    role_jobs: list[dict[str, Any]],
    rung_prims: dict[str, list[str]],
    variants_norm: str,
    verify: bool,
    ptx_regime_results: dict[tuple[str, str], list[tuple[str, dict[str, Any], dict[str, Any]]]],
    ptx_single_results: dict[tuple[str, str], tuple[dict[str, Any], str, list[tuple[str, str]], dict[str, Any]]],
    written_files: list[Path],
    extract_abi_fn: Callable[[str, str], Any] | None = None,
) -> tuple[
    dict[str, dict[str, Any]],
    dict[str, dict[str, Any]],
    dict[tuple[str, str], tuple[dict[str, Any], dict[str, dict[str, Any]]]],
    bool,
    int,
]:
    rung_meta: dict[str, dict[str, Any]] = {}
    roles_spec: dict[str, dict[str, Any]] = {}
    dv_ctx: dict[tuple[str, str], tuple[dict[str, Any], dict[str, dict[str, Any]]]] = {}
    all_passed = True
    total_kernels = 0
    jobs_by_rung: dict[str, list[dict[str, Any]]] = {r: [] for r in emitted_rungs}
    for job in role_jobs:
        jobs_by_rung[job["r"]].append(job)

    for r in emitted_rungs:
        rinfo = rung_header_info[r]
        bplan = rinfo["bplan"]
        anchor_sm = rinfo["anchor_sm"]
        sm_arch = rinfo["sm_arch"]
        sm_num = rinfo["sm_num"]
        track = rinfo["track"]
        define_name = rinfo["define_name"]
        rdir = rinfo["rdir"]

        rel_sources: list[str] = []
        k_entries: list[dict[str, Any]] = []
        role_tables: dict[str, dict[str, Any]] = {}
        for job in jobs_by_rung[r]:
            rec = job["rec"]
            plan = job["plan"]
            cand = job["cand"]
            kname = job["kname"]
            role = job["role"]
            op_cur = job["op_cur"]
            quant_cur = job["quant_cur"]
            epilogue_cur = job["epilogue_cur"]
            pol_name = job["pol_name"]
            inc_lines = job["inc_lines"]
            rel_cu = job["rel_cu"]
            cu_path = job["cu_path"]
            compat_cands = job["compat_cands"]

            variant_records: list[dict[str, Any]] = []
            if variants_norm == "regime":
                if verify:
                    surviving = ptx_regime_results[(r, role)]
                else:
                    picked = select_regime_candidates(
                        compat_cands,
                        variants_mode="regime",
                        max_variants=6,
                        split_k=int((plan.get("wave_plan") or {}).get("n_splits") or 1),
                    )
                    surviving = [(reg_nm, v_cand, {"verified": False, "passed": True}) for reg_nm, v_cand in picked]

                cu_text, decls, sym_meta = _render_role_variants_tu(
                    rung=r, anchor_sm=anchor_sm, sm_num=sm_num, role=role,
                    base_kname=kname, inc_lines=inc_lines, plan=plan,
                    picked=[(reg_nm, v_cand) for reg_nm, v_cand, _ in surviving],
                )
                cu_path.write_text(cu_text, encoding="utf-8")
                cand = surviving[0][1]
                ver_rec = surviving[0][2]
                all_passed = all_passed and all(bool(p_rec["passed"]) for _, _, p_rec in surviving)
                decl_names = {dn for dn, _ in decls}
                for v_idx, ((v_sym, reg_nm, v_cand), (_, _, v_ptx)) in enumerate(zip(sym_meta, surviving, strict=True)):
                    red_sym = f"{v_sym}_reduce" if f"{v_sym}_reduce" in decl_names else None
                    v_abi_sha = _register_or_check_role_abi(
                        roles_spec,
                        role=role,
                        rung=r,
                        sym=v_sym,
                        cu_text=cu_text,
                        op_cur=op_cur,
                        mode_cur=(epilogue_cur or quant_cur) if op_cur == "norm_quant" else (quant_cur or epilogue_cur),
                        spec=rec["spec"],
                        plan=plan,
                        extract_abi_fn=extract_abi_fn,
                    )
                    vrec = _build_variant_record(
                        variant_idx=v_idx,
                        regime=reg_nm,
                        symbol=v_sym,
                        two_stage_reduce_symbol=red_sym,
                        abi_sha256=v_abi_sha,
                        rung=r,
                        anchor_sm=anchor_sm,
                        sm_num=sm_num,
                        path_rel=rel_cu,
                        plan=plan,
                        cand=v_cand,
                        ptx_rec=v_ptx,
                    )
                    cap_ok, cap_rsn = can_rung_inherit_variant(r, vrec)
                    if not cap_ok:
                        all_passed = False
                        vrec["verification"]["ptxas_ok"] = False
                        vrec["verification"]["capability_error"] = cap_rsn
                    variant_records.append(vrec)
                kname = sym_meta[0][0]
            else:
                if not verify:
                    cu_text, decls = _render_role_tu(
                        rung=r, anchor_sm=anchor_sm, sm_num=sm_num, role=role,
                        kname=kname, pol_name=pol_name, inc_lines=inc_lines, plan=plan, cand=cand,
                    )
                    cu_path.write_text(cu_text, encoding="utf-8")
                    ver_rec = {"verified": False, "passed": True}
                else:
                    cand, cu_text, decls, ver_rec = ptx_single_results[(r, role)]
                    cu_path.write_text(cu_text, encoding="utf-8")
                    all_passed = all_passed and bool(ver_rec["passed"])

                decl_names = {dn for dn, _ in decls}
                red_sym = f"{kname}_reduce" if f"{kname}_reduce" in decl_names else None
                v_abi_sha = _register_or_check_role_abi(
                    roles_spec,
                    role=role,
                    rung=r,
                    sym=kname,
                    cu_text=cu_text,
                    op_cur=op_cur,
                    mode_cur=(epilogue_cur or quant_cur) if op_cur == "norm_quant" else (quant_cur or epilogue_cur),
                    spec=rec["spec"],
                    plan=plan,
                    extract_abi_fn=extract_abi_fn,
                )
                reg_nm = select_regime_candidates([cand], variants_mode="1")[0][0]
                vrec0 = _build_variant_record(
                    variant_idx=0,
                    regime=reg_nm,
                    symbol=kname,
                    two_stage_reduce_symbol=red_sym,
                    abi_sha256=v_abi_sha,
                    rung=r,
                    anchor_sm=anchor_sm,
                    sm_num=sm_num,
                    path_rel=rel_cu,
                    plan=plan,
                    cand=cand,
                    ptx_rec=ver_rec,
                )
                cap_ok, cap_rsn = can_rung_inherit_variant(r, vrec0)
                if not cap_ok:
                    all_passed = False
                    vrec0["verification"]["ptxas_ok"] = False
                    vrec0["verification"]["capability_error"] = cap_rsn
                variant_records.append(vrec0)

            role_tables[role] = {
                "table_sha256": compute_table_sha256(variant_records),
                "variants": variant_records,
            }

            written_files.append(cu_path)
            rel_sources.append(rel_cu)
            total_kernels += len(variant_records)

            if variants_norm == "regime":
                v_cands_by_sym = {v_sym: v_cand for v_sym, _, v_cand in sym_meta}
            else:
                v_cands_by_sym = {kname: cand}
            dv_ctx[(r, role)] = ({**plan, "kernel_name": kname}, v_cands_by_sym)
            k_entries.append({
                "role": role,
                "op": op_cur,
                "mode": (epilogue_cur or quant_cur) if op_cur == "norm_quant" else (quant_cur or epilogue_cur),
                "kernel_name": kname,
                "path": rel_cu,
                "threads": int(cand["threads"]),
                "min_ctas": int(cand["min_ctas"]),
                "max_regs": int(cand["max_regs"]),
                "launch_bounds_implied_regs": int(cand.get("launch_bounds_implied_regs") or 0),
                "static_smem_bytes": int(cand.get("static_smem_bytes") or 0),
                "reg_floor": int(cand.get("reg_floor") or 0),
                "est_ctas_per_sm": int(cand.get("est_ctas_per_sm") or 1),
                "est_occupancy_pct": float(cand.get("est_occupancy_pct") or 0.0),
                "variant_count": len(variant_records),
                "decls": decls,
                "ptxas": ver_rec,
                "passed": bool(ver_rec["passed"]),
            })

        p_rcm = rdir / "rung.cmake"
        p_rcm.write_text(
            _render_rung_cmake(
                rung=r,
                anchor_sm=anchor_sm,
                sm_arch=sm_arch,
                sm_num=sm_num,
                compiler_track=track,
                define_name=define_name,
                rel_sources=rel_sources,
            ),
            encoding="utf-8",
        )
        written_files.append(p_rcm)
        rung_meta[r] = {
            "anchor_sm": anchor_sm,
            "sm_num": sm_num,
            "compiler_track": track,
            "define": define_name,
            "prim_count": len(rung_prims[r]),
            "override_section_count": rinfo["override_section_count"],
            "warnings": list(bplan["warnings"]),
            "notes": list(bplan["notes"]),
            "kernels": k_entries,
            "role_tables": role_tables,
        }

    return rung_meta, roles_spec, dv_ctx, all_passed, total_kernels

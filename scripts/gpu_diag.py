#!/usr/bin/env python3
"""Universal deterministic GPU profiler triage CLI (nsys + ncu + binary/src audit + 100% coverage gate + A/B diff).

Zero external dependencies (Python 3 stdlib only). Works across any NVIDIA GPU by reading
hardware attributes (smCount, memoryBandwidth) directly from the trace/profiler output.
"""
from __future__ import annotations

import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

# Ensure sibling `gpu_diag_lib` package is importable regardless of CWD or importlib loading
_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from gpu_diag_lib.ablate import run_ablation  # noqa: E402
from gpu_diag_lib.advisory import advise_report, compute_headroom  # noqa: E402
from gpu_diag_lib.audit_tool import audit_binary_and_sources  # noqa: E402
from gpu_diag_lib.capture import capture_ncu_batch, capture_nsys  # noqa: E402
from gpu_diag_lib.cli_format import (  # noqa: E402
    _print_ablate,
    _print_advice,
    _print_audit_summary,
    _print_codegen,
    _print_codegen_catalog,
    _print_codegen_lint,
    _print_codegen_perf_gate,
    _print_docker_report,
    _print_faial,
    _print_headroom,
    _print_hygiene,
    _print_kb_lint,
    _print_kb_reindex,
    _print_manifest,
    _print_ncu_summary,
    _print_nsys_summary,
    _print_proof_packet,
    _print_ptxas_matrix,
    _print_recipes,
    _print_route_sim,
    _print_sanitize,
    _print_sass_inspect,
    _print_sass_stalls,
    _print_sass_verify,
    _print_sync_check,
    _print_triage,
    _show_json_report,
    _write_json_with_hint,
)
from gpu_diag_lib.cli_parser import build_arg_parser  # noqa: E402
from gpu_diag_lib.codegen_policy import build_codegen_catalog  # noqa: E402
from gpu_diag_lib.codegen_self_gates import lint_codegen_skill  # noqa: E402
from gpu_diag_lib.codegen_tool import run_codegen  # noqa: E402
from gpu_diag_lib.cost_model import fit_cost_model, fit_cost_model_from_nsys  # noqa: E402
from gpu_diag_lib.coverage_gate import check_coverage  # noqa: E402
from gpu_diag_lib.diff_tool import diff_matrix, diff_reports  # noqa: E402
from gpu_diag_lib.docker_tool import (  # noqa: E402
    _resolve_targets,
    build_docker_image,
    docker_status,
    ensure_docker_image,
    prune_docker_resources,
    stop_docker_containers,
    warm_docker_containers,
)
from gpu_diag_lib.env_check import env_check  # noqa: E402
from gpu_diag_lib.faial_tool import run_faial  # noqa: E402
from gpu_diag_lib.hygiene_tool import run_hygiene  # noqa: E402
from gpu_diag_lib.kb_index import reindex_kb  # noqa: E402
from gpu_diag_lib.kb_search import lint_kb, search_recipes_bm25  # noqa: E402
from gpu_diag_lib.ledger import ledger_add, ledger_check, ledger_list  # noqa: E402
from gpu_diag_lib.ncu_analyzer import (  # noqa: E402
    _build_ncu_kernel_regex,
    _classify_ncu_kernel,
    _expand_ncu_inputs,
    analyze_ncu,
    analyze_sass_stalls,
    capture_ncu,
)
from gpu_diag_lib.nsys_analyzer import analyze_nsys  # noqa: E402
from gpu_diag_lib.parsing import _load_json_report, sha256_canonical, short_kernel_name  # noqa: E402
from gpu_diag_lib.proof_packet import build_proof_packet, validate_proof_packet  # noqa: E402
from gpu_diag_lib.ptxas_tool import run_ptxas_matrix  # noqa: E402
from gpu_diag_lib.recipes_io import list_recipe_domains, load_recipe_index, query_recipes, read_full_recipes  # noqa: E402
from gpu_diag_lib.route_sim import simulate_router_cache  # noqa: E402
from gpu_diag_lib.sanitize_tool import run_sanitize  # noqa: E402
from gpu_diag_lib.sass_verify import inspect_sass_binary, list_sass_methods, verify_sass_binary  # noqa: E402
from gpu_diag_lib.sync_tool import run_sync_check  # noqa: E402
from gpu_diag_lib.triage_manifest import build_manifest, scaffold_response  # noqa: E402
from gpu_diag_lib.triage_pipeline import compute_prior_high_ncu_count, run_triage  # noqa: E402
from gpu_diag_lib.xe_caps import get_xe_arch_caps, predict_xe_matrix, resolve_xe_rungs  # noqa: E402
from gpu_diag_lib.xe_isa_audit import xe_audit, xe_isa_inspect, xe_isa_verify, xe_ocloc_matrix, xe_sanitize  # noqa: E402
from gpu_diag_lib.xe_profiler import xe_env_check, xe_hotspots, xe_trace  # noqa: E402

__all__ = [
    "_build_ncu_kernel_regex",
    "_classify_ncu_kernel",
    "_expand_ncu_inputs",
    "advise_report",
    "check_coverage",
    "load_recipe_index",
    "main",
    "sha256_canonical",
    "short_kernel_name",
]


def _strip_cmd_sep(argv: list[str]) -> list[str]:
    out = list(argv)
    return out[1:] if out and out[0] == "--" else out


def _csv(text: str | None) -> list[str]:
    return [x.strip() for x in text.split(",") if x.strip()] if text else []


def _print_json(data: Any) -> None:
    print(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False))


def _emit(
    data: dict[str, Any],
    out: Path | None = None,
    printer: Callable[..., None] | None = None,
    *,
    as_json: bool = False,
    rc: int = 0,
    **pkw: Any,
) -> int:
    if out:
        _write_json_with_hint(out, data)
    if as_json or printer is None:
        _print_json(data)
    else:
        printer(data, **pkw)
    return rc


def _cmd_nsys(args: Any, _ap: Any) -> int:
    data = analyze_nsys(
        args.input, min_pct=args.min_pct, gap_us=args.gap_us,
        window_start_ms=args.window_start_ms, window_end_ms=args.window_end_ms,
        after_kernel=args.after_kernel, auto_decode=args.auto_decode,
        rounds=args.rounds, ban_regex=args.ban_regex, run_nsys_rules=args.nsys_rules,
    )
    return _emit(data, args.out, _print_nsys_summary, full=args.full)


def _cmd_ncu(args: Any, _ap: Any) -> int:
    data = analyze_ncu(
        args.inputs, kernel_regex=args.kernel, per_launch=args.per_launch,
        kv_bytes=args.kv_bytes, raw_metrics=_csv(args.raw_metrics) or None,
    )
    return _emit(data, args.out, _print_ncu_summary, show_all=args.full)


def _cmd_nsys_capture(args: Any, _ap: Any) -> int:
    data = capture_nsys(
        args.out, _strip_cmd_sep(args.target_cmd), analyze_nsys_fn=analyze_nsys,
        clocks_mhz=args.clocks, best_of=args.best_of, trace=args.trace,
        cuda_graph_trace=args.cuda_graph_trace, auto_decode=args.auto_decode,
        after_kernel=args.after_kernel, rounds=args.rounds, ban_regex=args.ban_regex,
        nsys_rules=not args.no_nsys_rules, json_out=args.json_out, timeout_secs=args.timeout,
        max_cv_pct=args.max_cv, score_kernel=args.score_kernel, cooldown_secs=args.cooldown,
        use_gpu_lock=not args.no_gpu_lock, gpu_idx=args.gpu,
    )
    _print_nsys_summary(data, full=args.full)
    return 1 if (data.get("capture") or {}).get("cv_gate_passed") is False else 0


def _cmd_ncu_capture(args: Any, _ap: Any) -> int:
    from_nsys_data = _load_json_report(args.from_nsys, ("nsys",)) if args.from_nsys else None
    rep = capture_ncu_batch(
        args.out, list(args.kernel or []), _strip_cmd_sep(args.target_cmd),
        capture_single_fn=capture_ncu, analyze_ncu_fn=analyze_ncu,
        from_nsys_data=from_nsys_data, top_n=args.top, min_cov_pct=args.min_cov_pct,
        raw_regex=args.raw_regex, launch_count=args.launch_count, launch_skip=args.launch_skip,
        launch_skip_before_match=args.launch_skip_before_match,
        target_processes=args.target_processes, extra_ncu_args=list(args.extra_ncu_args or []),
        ncu_set=args.ncu_set, metrics=args.metrics, clock_control=args.clock_control,
        clocks_mhz=args.clocks, no_sudo=args.no_sudo, json_out=args.json_out,
        allow_missing=args.allow_missing, timeout_secs=args.timeout,
        use_gpu_lock=not args.no_gpu_lock, gpu_idx=args.gpu,
    )
    _print_json(rep)
    return 0


def _cmd_audit(args: Any, ap: Any) -> int:
    if not args.binary and not args.src_dir:
        ap.error("Provide at least --binary or --src-dir")
    data = audit_binary_and_sources(
        args.binary,
        args.src_dir,
        args.ban_regex,
        run_sync=bool(args.sync_check),
        run_faial_cost=bool(args.faial_cost),
        sync_arch=args.sync_arch,
        strict_warp=bool(args.strict_warp),
        block_threads=args.block_dim,
    )
    _emit(data, args.out, _print_audit_summary, full=args.full)
    if args.strict_int and not data["pure_int_gate_passed"]:
        return 1
    sm = data["summary"]
    n_imad = int(sm.get("imad_wide_hi_warning_count") or 0)
    n_mufu = int(sm.get("mufu_offload_warning_count") or 0)
    n_mufu_hi = int(sm.get("mufu_offload_high_count") or 0)
    n_smem_bw = int(sm.get("smem_byte_wide_warning_count") or 0)
    n_div_ldc = int(sm.get("divergent_ldc_warning_count") or 0)
    n_hz_imma = int(sm.get("half_zero_imma_k32_warning_count") or 0)
    n_atom_disc = int(sm.get("atom_discard_warning_count") or 0)
    n_fp64 = int(sm.get("accidental_fp64_warning_count") or 0)
    n_scalar_ls = int(sm.get("scalar_ldg_stg_warning_count") or 0)
    n_scalar_f2i = int(sm.get("scalar_f2i_i2f_warning_count") or 0)
    if (
        n_imad > 0 or n_mufu > 0 or n_smem_bw > 0 or n_div_ldc > 0 or n_hz_imma > 0
        or n_atom_disc > 0 or n_fp64 > 0 or n_scalar_ls > 0 or n_scalar_f2i > 0
    ) and not args.allow_warnings:
        print(
            f"EXIT 2 [AUDIT_WARNINGS]: imad_wide_hi={n_imad}, mufu_offload={n_mufu} (HIGH={n_mufu_hi}), "
            f"smem_byte_wide={n_smem_bw}, divergent_ldc={n_div_ldc}, half_zero_imma_k32={n_hz_imma}, "
            f"atom_discard={n_atom_disc}, accidental_fp64={n_fp64}, scalar_ldg_stg={n_scalar_ls}, scalar_f2i_i2f={n_scalar_f2i} — "
            "do NOT ignore! Inspect with `--full`, fix SASS (table16 PRMT LUT, native m16n8k16, RED.E.*, vector LDG/STG, F2IP/I2FP, +12582912.0f, tanh.approx, Cody-Waite) "
            "or wire `--out` into `triage`/`check-coverage` (pass `--allow-warnings` ONLY after proving BW-bound/0-stall via NCU)."
        )
        return 2
    return 0


def _cmd_sass_stalls(args: Any, _ap: Any) -> int:
    eff_top = max(args.top, 20) if args.full else args.top
    sort_by = "conflicts" if args.cmd == "sass-conflicts" else args.sort
    data = analyze_sass_stalls(args.inputs, kernel_regex=args.kernel, top=eff_top, sort_by=sort_by, min_nway=args.min_nway)
    return _emit(data, args.out, _print_sass_stalls, top=eff_top, full=args.full)


def _cmd_faial(args: Any, _ap: Any) -> int:
    fa_kwargs: dict[str, Any] = {
        "mode": args.mode, "block_dim": args.block_dim, "grid_dim": args.grid_dim, "arch": args.arch,
        "kernel": args.kernel, "include_dirs": args.include_dir, "defines": args.define,
        "params": args.param, "instantiations": args.instantiate, "fold_constexpr": not args.no_fold_constexpr,
        "rules_path": args.rules, "shims_path": args.shims, "timeout_secs": args.timeout,
        "z3_timeout_ms": args.z3_timeout_ms, "logic": args.logic, "array_name": args.array,
        "strict_cost": args.strict_cost, "ua_overfetch_ratio": args.ua_overfetch_ratio,
        "include_header_kernels": bool(getattr(args, "include_header_kernels", False)),
        "auto_build": (False if args.no_auto_build else None), "reuse_mode": args.docker_reuse,
        "jobs": args.jobs, "fail_fast": (True if args.fail_fast else None),
    }
    if args.image:
        fa_kwargs["image"] = args.image
    data = run_faial(args.target, **fa_kwargs)
    _emit(data, args.out, _print_faial, full=args.full)
    if not data["passed"]:
        return 1
    n_cw = int(data.get("cost_warning_count") or 0)
    if n_cw > 0 and not args.allow_cost_warnings:
        print(
            f"EXIT 2 [FAIAL_COST_WARNINGS]: {n_cw} proven cost warning(s) (exact SMEM bank conflicts or >= {args.ua_overfetch_ratio:.1f}x global over-fetch) — "
            "do NOT ignore! Fix SMEM XOR swizzle/padding or global coalescing (pass `--allow-cost-warnings` ONLY after proving 0 excessive wavefronts / BW-bound via NCU `sass-conflicts`)."
        )
        return 2
    return 0


def _cmd_ptxas_matrix(args: Any, _ap: Any) -> int:
    pm_kwargs: dict[str, Any] = {
        "archs": _csv(args.archs), "include_dirs": args.include_dir, "defines": args.define,
        "max_regs": args.max_regs, "block_threads": args.block_threads, "use_fast_math": bool(getattr(args, "use_fast_math", False) and not args.no_fast_math),
        "allow_noinline": bool(args.allow_noinline or args.allow_noinline_regex),
        "allow_noinline_regex": args.allow_noinline_regex, "strict_sync": args.strict_sync, "strict_occ": args.strict_occ,
        "prefer_docker_modern": args.docker_modern, "auto_build": (False if args.no_auto_build else None),
        "reuse_mode": args.docker_reuse, "jobs": args.jobs, "fail_fast": (True if args.fail_fast else None),
    }
    if args.legacy_image:
        pm_kwargs["legacy_image"] = args.legacy_image
    if args.modern_image:
        pm_kwargs["modern_image"] = args.modern_image
    data = run_ptxas_matrix(args.source, **pm_kwargs)
    return _emit(data, args.out, _print_ptxas_matrix, full=args.full, rc=(0 if data["passed"] else 1))


def _cmd_sync_check(args: Any, _ap: Any) -> int:
    data = run_sync_check(
        args.source, arch=args.arch, include_dirs=args.include_dir, defines=args.define,
        instantiations=args.instantiate, kernel_regex=args.kernel,
        strict_warp=args.strict_warp, block_threads=args.block_dim, timeout_secs=args.timeout,
    )
    return _emit(data, args.out, _print_sync_check, full=args.full, rc=(0 if data["passed"] else 1))


def _cmd_docker(args: Any, _ap: Any) -> int:
    dc = args.docker_cmd
    if dc == "status":
        rep = docker_status(args.targets or None)
        return _emit(rep, args.out, _print_docker_report, as_json=args.as_json, full=args.full, rc=(0 if rep.get("daemon_ready") else 1))
    builders: dict[str, Callable[[], dict[str, Any]]] = {
        "build": lambda: {"kind": "docker_build", "results": [build_docker_image(t, no_cache=args.no_cache, build_args=args.build_arg) for t in _resolve_targets(args.targets)]},
        "ensure": lambda: {"kind": "docker_ensure", "results": [ensure_docker_image(t, auto_build=True, rebuild_stale=args.rebuild_stale) for t in _resolve_targets(args.targets)]},
        "warm": lambda: warm_docker_containers(args.targets or ["faial"], mounts=args.mount or None, ttl_secs=args.ttl, auto_build=not args.no_auto_build),
        "down": lambda: stop_docker_containers(args.targets or None),
        "prune": lambda: prune_docker_resources(remove_images=args.images),
    }
    return _emit(builders[dc](), args.out)


def _cmd_sanitize(args: Any, _ap: Any) -> int:
    data = run_sanitize(
        _strip_cmd_sep(args.target_cmd), tools=_csv(args.tools), kernel_name=args.kernel_name,
        print_limit=args.print_limit, launch_timeout=args.launch_timeout, timeout_secs=args.timeout,
        use_gpu_lock=not args.no_gpu_lock, gpu_idx=args.gpu,
    )
    return _emit(data, args.out, _print_sanitize, full=args.full, rc=(0 if data["passed"] else 1))


def _cmd_hygiene(args: Any, _ap: Any) -> int:
    dead_opt: bool | None = False if args.no_dead_helpers else (True if args.check_dead_helpers else None)
    data = run_hygiene(
        args.paths, audit_fn=audit_binary_and_sources, max_cu_loc=args.max_cu_loc,
        max_cpp_loc=args.max_cpp_loc, max_k0_loc=args.max_k0_loc, ban_regex=args.ban_regex,
        check_duplicates=not args.no_dup_check, min_dup_lines=args.min_dup_lines,
        min_dup_tokens=args.min_dup_tokens, max_dup_clones=args.max_dup_clones,
        check_dead_helpers=dead_opt, check_naming=not args.no_naming,
    )
    rc = 1 if (args.strict and not data["passed"]) else 0
    return _emit(data, args.out, _print_hygiene, full=args.full, rc=rc)


def _cmd_triage(args: Any, _ap: Any) -> int:
    data = run_triage(
        args.out_dir, nsys_path=args.nsys, ncu_path=args.ncu, audit_path=args.audit,
        load_json_fn=_load_json_report, build_manifest_fn=build_manifest,
        compute_headroom_fn=compute_headroom, advise_report_fn=advise_report,
        scaffold_response_fn=scaffold_response, read_recipes_fn=read_full_recipes,
        backend=args.backend, framework=args.framework, bytes_per_round_gb=args.bytes_per_round,
        bw_gb_s=args.bw_gb_s, rounds=args.rounds, reference_ms=args.reference_ms,
        read_top_recipes=args.read_recipes, ledger_path=args.ledger,
    )
    return _emit(data, args.out, _print_triage, full=(args.full or args.read_recipes > 0))


def _cmd_manifest(args: Any, ap: Any) -> int:
    if not (args.nsys or args.ncu or args.audit):
        ap.error("Provide at least one of --nsys, --ncu, or --audit")
    au_data = _load_json_report(args.audit, ("audit",)) if args.audit else None
    prior_high = compute_prior_high_ncu_count(args.out, au_data.get("binary") if au_data else None) if (args.ncu is None and args.out is not None) else 0
    m = build_manifest(
        _load_json_report(args.nsys, ("nsys",)) if args.nsys else None,
        _load_json_report(args.ncu, ("ncu",)) if args.ncu else None,
        au_data,
        min_kernel_pct=args.min_kernel_pct, min_gap_ms=args.min_gap_ms,
        group_similar=not args.raw,
        source_report_paths={"nsys": args.nsys, "ncu": args.ncu, "audit": args.audit},
        prior_open_high_ncu_count=prior_high,
    )
    return _emit(m, args.out, _print_manifest, full=args.full)


def _cmd_scaffold_response(args: Any, _ap: Any) -> int:
    sc = scaffold_response(args.manifest)
    _write_json_with_hint(args.out, sc)
    print(f"Scaffolded {len(sc['dispositions'])} finding dispositions -> {args.out} (replace all TODO_FILL fields before check-coverage)")
    return 0


def _cmd_show(args: Any, _ap: Any) -> int:
    _show_json_report(
        args.input, top=args.top, severity=args.severity, category=args.category,
        section=args.section, show_all=args.show_all, kernel_regex=args.kernel,
        as_json=args.as_json, fields=args.fields,
    )
    return 0


def _cmd_check_coverage(args: Any, _ap: Any) -> int:
    ok, errs, summary = check_coverage(
        args.manifest, args.response, headroom_path=args.headroom, prev_manifest_path=args.prev_manifest,
    )
    payload = {"kind": "coverage", "passed": ok, "summary": summary, "errors": errs}
    return _emit(payload, args.out, rc=(0 if ok else 1))


def _cmd_diff(args: Any, ap: Any) -> int:
    if args.matrix:
        ok, rep = diff_matrix(args.matrix, max_regress_pct=args.max_regress_pct, full=args.full)
    else:
        before_p, after_p = (args.before or args.base), (args.after or args.cand)
        if not before_p or not after_p:
            ap.error("Provide `<before> <after>` (or `--base <before> --cand <after>`) or `--matrix LABEL=before.json:after.json ...`")
        ok, rep = diff_reports(
            before_p, after_p, max_regress_pct=args.max_regress_pct,
            before_rounds=args.before_rounds, after_rounds=args.after_rounds,
            full=args.full,
        )
    return _emit(rep, args.out, rc=(0 if ok else 1))


def _cmd_env_check(_args: Any, _ap: Any) -> int:
    _print_json(env_check())
    return 0


def _cmd_cost_fit(args: Any, ap: Any) -> int:
    if args.nsys:
        rep = fit_cost_model_from_nsys(
            args.nsys, x_name=args.x_name, metric=args.metric,
            short_prompt_long_decode=args.short_prompt_long_decode, decode_pos=args.decode_pos,
        )
    else:
        if not args.csv or not args.x:
            ap.error("Provide `<runs.csv> --x <cols>` or `--nsys 4=d4k.json 16=d16k.json 64=d64k.json`")
        rep = fit_cost_model(args.csv, args.y, _csv(args.x))
    _print_json(rep)
    return 1 if (rep.get("sweep_valid") is False and not args.allow_flat_sweep) else 0


def _cmd_recipes(args: Any, _ap: Any) -> int:
    if args.read:
        docs = read_full_recipes(args.read)
        if args.as_json:
            _print_json({"kind": "recipe_docs", "count": len(docs), "recipes": docs})
        else:
            for doc in docs:
                print(f"=== {doc['id']} ({doc['path']}) ===\n{doc['content']}\n")
        return 0
    all_r = load_recipe_index()
    if getattr(args, "list_domains", False):
        doms = list_recipe_domains(all_r)
        if args.as_json:
            _print_json({"kind": "recipe_domains", "total_corpus": len(all_r), "domain_count": len(doms), "domains": doms})
        else:
            print(f"KB Domains ({len(doms)} domains, {len(all_r)} recipes):")
            for d in doms:
                be_s = ",".join(d["backends"]) if d["backends"] else "-"
                print(f"  {d['domain']:20s} ({d['count']:3d}) [{be_s:14s}] references/{d['dir']}/  ->  {d['title']}")
        return 0
    eff_backend = args.backend
    if getattr(args, "domain", None) and eff_backend == "cuda":
        # When querying a non-CUDA domain (e.g. --domain intel-xe or --domain metal) without explicit --backend, don't filter it out!
        dom_toks = {x.strip().lower() for x in args.domain.split(",") if x.strip()}
        if dom_toks & {"intel-xe", "metal"}:
            eff_backend = "all"
    common_kw = {
        "domain": getattr(args, "domain", None),
        "op": args.op,
        "bottleneck": args.bottleneck,
        "backend": eff_backend,
        "verdict": args.verdict,
        "source": args.source,
        "top": args.top,
    }
    matched = search_recipes_bm25(all_r, args.search, **common_kw) if args.search else query_recipes(all_r, query=args.query, **common_kw)
    if args.as_json:
        _print_json({"kind": "recipes", "total_corpus": len(all_r), "matched": len(matched), "recipes": matched})
    else:
        _print_recipes(matched, len(all_r), full=args.full)
    return 0


def _cmd_headroom(args: Any, _ap: Any) -> int:
    rep = compute_headroom(
        args.nsys, ncu_path=args.ncu, reference_ms=args.reference_ms,
        bytes_per_round_gb=args.bytes_per_round, bw_gb_s=args.bw_gb_s,
        t0_us=args.t0_us, rounds=args.rounds, constraint_tax_pct=args.constraint_tax_pct,
    )
    return _emit(rep, args.out, _print_headroom, full=args.full)


def _cmd_advise(args: Any, _ap: Any) -> int:
    rep = advise_report(
        args.input, backend=args.backend, framework=args.framework,
        top=args.top, headroom_path=args.headroom, ledger_path=args.ledger,
    )
    return _emit(rep, args.out, _print_advice, full=args.full)


def _cmd_sass_verify(args: Any, ap: Any) -> int:
    if args.list_methods:
        methods = list_sass_methods(args.signatures)
        _print_json({"kind": "sass_methods", "count": len(methods), "methods": methods})
        return 0
    if args.binary is None or not args.expect:
        ap.error("Provide `<binary> --expect <method...>` (or `--list-methods`).")
    data = verify_sass_binary(args.binary, list(args.expect), kernel_regex=args.kernel, signatures_path=args.signatures)
    return _emit(data, args.out, _print_sass_verify, full=args.full, rc=(0 if data["passed"] else 1))


def _cmd_sass_inspect(args: Any, _ap: Any) -> int:
    data = inspect_sass_binary(
        args.binary, kernel_regex=args.kernel, grep_regex=args.grep,
        context_lines=args.context, resources_only=args.resources_only,
    )
    return _emit(data, args.out, _print_sass_inspect, top=args.top, full=args.full)


def _cmd_kb_lint(args: Any, _ap: Any) -> int:
    data = lint_kb(
        args.skill_dir, load_recipe_index_fn=load_recipe_index,
        check_doc_counts=not args.no_doc_counts, check_portability=not args.no_portability,
        check_dupes=not args.no_dupe_check, candidate_card=args.check_card,
        hard_dupe_cosine=args.hard_dupe_cosine, warn_dupe_cosine=args.warn_dupe_cosine,
    )
    return _emit(data, args.out, _print_kb_lint, full=args.full, rc=(0 if data["passed"] else 1))


def _cmd_kb_reindex(args: Any, _ap: Any) -> int:
    data = reindex_kb(args.skill_dir, move_files=bool(args.move_files), check_only=bool(args.check))
    return _emit(data, args.out, _print_kb_reindex, as_json=args.as_json, full=args.full, rc=(0 if data["passed"] else 1))


def _cmd_codegen_lint(args: Any, _ap: Any) -> int:
    data = lint_codegen_skill(args.skill_dir)
    return _emit(data, args.out, _print_codegen_lint, full=args.full, rc=(0 if data["passed"] else 1))


def _cmd_codegen_perf_gate(args: Any, _ap: Any) -> int:
    from gpu_diag_lib.codegen_core import load_backend

    try:
        backend = load_backend(getattr(args, "backend", None))
    except (ValueError, KeyError, ImportError) as exc:
        print(f"[gpu_diag] BACKEND ERROR: {exc}", file=sys.stderr)
        return 1
    from gpu_diag_lib.codegen_perf_gate import run_codegen_perf_gate

    runner = getattr(backend, "run_perf_gate", run_codegen_perf_gate)
    data = runner(
        mode=args.mode,
        rungs=_csv(args.rungs) if args.rungs else None,
        profiles=_csv(args.profiles) if args.profiles else None,
        lock_clock=args.lock_clock,
        use_ncu=args.ncu,
        use_sanitize=not args.no_sanitize,
        proven_floor_path=args.proven_floor,
        validate_predictor=args.validate_predictor,
        baseline_path=args.baseline,
        update_baseline=args.update_baseline,
        max_regress_pct=args.max_regress_pct,
        ledger_path=args.ledger,
        device_id=args.gpu,
    )
    return _emit(data, args.out, _print_codegen_perf_gate, as_json=args.as_json, full=args.full, rc=(0 if data["passed"] else 1))


def _cmd_route_sim(args: Any, _ap: Any) -> int:
    data = simulate_router_cache(
        trace_path=args.trace, demo=args.demo, phase=args.phase, slots=args.slots,
        fraction=args.fraction, experts=args.experts, split=args.split,
        decay=args.decay, decay_every=args.decay_every, hyst=args.hyst, swaps=args.swaps,
    )
    return _emit(data, args.out, _print_route_sim, as_json=args.as_json, full=args.full)


def _cmd_ledger(args: Any, _ap: Any) -> int:
    lc = args.ledger_cmd
    if lc == "add":
        data = ledger_add(
            args.file, hypothesis_id=args.hypothesis_id, category=args.category,
            verdict=args.verdict, summary=args.summary, revisit_when=args.revisit_when,
            recipe_id=args.recipe_id, metrics=args.metrics, conditions=_csv(args.conditions),
            commit_sha=args.commit_sha,
        )
    elif lc == "list":
        data = ledger_list(
            args.file, category=args.category, verdict=args.verdict,
            condition=args.condition, include_history=args.history,
        )
    else:
        data = ledger_check(
            args.file, query=args.query, recipe_ids=list(args.recipe_id or []), category=args.category,
        )
    _print_json(data)
    return 0


def _cmd_ablate(args: Any, ap: Any) -> int:
    parsed_variants: list[tuple[str, str]] = []
    for raw_v in args.variant:
        if "=" not in raw_v:
            ap.error(f"Invalid `--variant` `{raw_v}`; expected `method_name=<command>`")
        vname, vcmd = raw_v.split("=", 1)
        parsed_variants.append((vname.strip(), vcmd.strip()))
    data = run_ablation(
        args.champion, parsed_variants, warmup=args.warmup, iters=args.iters,
        noise_pct=args.noise_pct, clocks_mhz=args.clocks, metric_regex=args.metric_regex,
        timeout_secs=args.timeout, use_gpu_lock=not args.no_gpu_lock, gpu_idx=args.gpu,
    )
    return _emit(data, args.out, _print_ablate, full=args.full, rc=(1 if (args.strict and not data["all_helped"]) else 0))


def _cmd_proof_packet(args: Any, _ap: Any) -> int:
    if args.validate is not None:
        rep = validate_proof_packet(args.validate, strict=args.strict, check_paths=not args.no_path_check)
        return _emit(rep, args.out, rc=(0 if rep["passed"] else 1))
    data = build_proof_packet(
        workload=args.workload, claim=args.claim, nsys_path=args.nsys, ncu_path=args.ncu,
        headroom_path=args.headroom, audit_path=args.audit, faial_path=args.faial,
        sanitize_path=args.sanitize, ptxas_path=args.ptxas, sass_verify_path=args.sass_verify,
        diff_path=args.diff, coverage_path=args.coverage,
        parity_passed=args.parity_passed, parity_note=args.parity_note,
    )
    return _emit(data, args.out, _print_proof_packet, full=args.full, rc=(1 if (args.strict and not data["passed"]) else 0))


def _cmd_codegen(args: Any, ap: Any) -> int:
    from gpu_diag_lib.codegen_core import load_backend

    try:
        load_backend(getattr(args, "backend", None))
    except (ValueError, KeyError, ImportError) as exc:
        print(f"[gpu_diag] BACKEND ERROR: {exc}", file=sys.stderr)
        return 1
    if args.catalog:
        try:
            cat = build_codegen_catalog(op_filter=args.op)
        except ValueError as exc:
            print(f"[gpu_diag] CODEGEN ERROR: {exc}", file=sys.stderr)
            return 1
        return _emit(cat, args.json_out, _print_codegen_catalog, as_json=args.as_json, full=args.full, rc=0)
    if args.rungs is not None and args.emit_bundle is None:
        ap.error("`--rungs` requires `--emit-bundle <dir>`.")
    if args.emit_bundle is not None:
        if args.rungs is not None and (args.sm or args.rung):
            ap.error("Do not combine `--rungs` with `--sm` or `--rung`.")
        if args.deep_verify and args.fast_verify:
            ap.error("Do not combine `--deep-verify` with `--fast-verify`.")
        if args.rungs is None and not args.sm and not args.rung:
            ap.error("Provide `--rungs`, `--rung`, or `--sm` together with `--emit-bundle`.")
        from gpu_diag_lib.codegen_multirung import emit_multirung_bundle
        from gpu_diag_lib.codegen_wave import resolve_rung_and_sm

        rungs_spec = args.rungs
        if rungs_spec is None:
            try:
                rung_res, _sm_res = resolve_rung_and_sm(args.rung, args.sm)
            except ValueError as exc:
                print(f"[gpu_diag] CODEGEN BUNDLE ERROR: {exc}", file=sys.stderr)
                return 1
            rungs_spec = rung_res
        do_verify = not args.no_verify
        do_deep = do_verify and (not args.fast_verify)
        try:
            bundle = emit_multirung_bundle(
                out_dir=args.emit_bundle,
                rungs=rungs_spec,
                fusion_level=(args.fusion_level or "L1"),
                model_traits=args.model_traits,
                weight_quants=args.weight_quants,
                sm_count=args.sm_count,
                l2_mb=args.l2_mb,
                batch_size=args.batch_size,
                include_training=args.include_training,
                include_vision=args.include_vision,
                include_requant=bool(getattr(args, "include_requant", False)),
                profile=args.profile,
                verify=do_verify,
                deep_verify=do_deep,
                emit_py_demo=bool(args.emit_py_demo),
                op=args.op,
                quant=args.quant,
                epilogue=args.epilogue,
                out_epilogue=args.out_epilogue,
                io_dtype=args.io_dtype,
                part_dtype=args.part_dtype,
                kv_pack=args.kv_pack,
                page_tokens=args.page_tokens,
                scale_fmt=args.scale_fmt,
                fast_exp=args.fast_exp,
                split_kv=args.split_kv,
                split_size=args.split_size,
                split_k=args.split_k,
                batch_invariant=args.batch_invariant,
                d_m_ptr=args.d_m_ptr,
                n_q_heads=args.n_q_heads,
                n_kv_heads=args.n_kv_heads,
                vram_gb=args.vram_gb,
                anti_licm=args.anti_licm,
                mma_throughput=args.mma_throughput,
                group_m=args.group_m,
                top_k=args.top_k,
                max_regs=args.max_regs,
                threads=args.threads,
                max_smem_kb=args.max_smem_kb,
                min_ctas=args.min_ctas,
                m_dim=args.m_dim,
                n_dim=args.n_dim,
                k_dim=args.k_dim,
                head_dim=args.head_dim,
                variants=args.variants,
            )
        except ValueError as exc:
            print(f"[gpu_diag] CODEGEN MULTIRUNG BUNDLE ERROR: {exc}", file=sys.stderr)
            return 1
        return _emit(
            bundle,
            args.json_out,
            lambda d, full=False: print(
                f"Codegen Multi-Rung Bundle ({d.get('schema_version', 'cg_bundle_v2')}, {d['fusion_level']}, "
                f"variants={d.get('variants_mode', '1')}, rungs={','.join(d['emitted_rungs'])}, "
                f"skipped={len(d['skipped_rungs'])}, verified={do_verify}, deep={do_deep}): "
                f"{'PASS' if d['passed'] else 'FAIL'} | kernels={d['kernel_count']} "
                f"common_prims={d['common']['primitive_count']} common_secs={d['common']['shared_section_count']} -> {d['out_dir']}"
            ),
            as_json=args.as_json,
            full=args.full,
            rc=(0 if bundle["passed"] else 1),
        )
    if not args.op or (not args.sm and not args.rung):
        ap.error("Provide `--op` and `--sm` or `--rung` (or pass `--catalog` to browse all modes & trade-offs).")
    if args.quants:
        from gpu_diag_lib.codegen_batch import print_codegen_batch, run_codegen_batch

        try:
            batch_data = run_codegen_batch(
                Path(__file__).resolve(),
                quants=_csv(args.quants),
                base_args=args,
                out_dir=args.out_dir,
                jobs=args.jobs,
                fail_fast=(True if args.fail_fast else None),
            )
        except ValueError as exc:
            print(f"[gpu_diag] CODEGEN BATCH ERROR: {exc}", file=sys.stderr)
            return 1
        return _emit(
            batch_data,
            args.json_out,
            print_codegen_batch,
            as_json=args.as_json,
            full=args.full,
            rc=(0 if batch_data["passed"] else 1),
        )
    try:
        data = run_codegen(
            op=args.op,
            sm=args.sm,
            rung=args.rung,
            sm_count=args.sm_count,
            l2_mb=args.l2_mb,
            vram_gb=args.vram_gb,
            batch_size=args.batch_size,
            n_q_heads=args.n_q_heads,
            n_kv_heads=args.n_kv_heads,
            split_kv=args.split_kv,
            split_size=args.split_size,
            split_k=args.split_k,
            batch_invariant=bool(args.batch_invariant),
            d_m_ptr=bool(args.d_m_ptr),
            quant=args.quant,
            epilogue=args.epilogue,
            out_epilogue=args.out_epilogue,
            io_dtype=args.io_dtype,
            part_dtype=args.part_dtype,
            kv_pack=args.kv_pack,
            page_tokens=args.page_tokens,
            scale_fmt=args.scale_fmt,
            fast_exp=args.fast_exp,
            anti_licm=bool(args.anti_licm),
            mma_throughput=args.mma_throughput,
            group_m=args.group_m,
            states=args.states,
            steps=args.steps,
            m_dim=args.m_dim,
            n_dim=args.n_dim,
            k_dim=args.k_dim,
            head_dim=args.head_dim,
            top_k=args.top_k,
            max_regs=args.max_regs,
            threads=args.threads,
            max_smem_kb=args.max_smem_kb,
            min_ctas=args.min_ctas,
            experimental_capmerc_e0m3=bool(args.experimental_capmerc_e0m3),
            kernel_name=args.name,
            out_path=args.out,
            shared_header_path=args.shared_header,
            emit_bench_path=args.emit_bench,
            standalone=not args.include_mode,
            verify=not args.no_verify,
            max_candidates=args.max_candidates,
        )
    except ValueError as exc:
        print(f"[gpu_diag] CODEGEN ERROR: {exc}", file=sys.stderr)
        return 1
    return _emit(data, args.json_out, _print_codegen, as_json=args.as_json, full=args.full, rc=(0 if data["passed"] else 1))


def _cmd_bundle_verify(args: Any, _ap: Any) -> int:
    from gpu_diag_lib.codegen_core import load_backend

    try:
        backend = load_backend(getattr(args, "backend", None))
    except (ValueError, KeyError, ImportError) as exc:
        print(f"[gpu_diag] BACKEND ERROR: {exc}", file=sys.stderr)
        return 1
    rep = backend.verify_bundle(
        bundle_dir=args.bundle_dir,
        strict=not args.no_strict,
        check_fatbins=bool(args.check_fatbins),
        target_rung=args.rung,
        profile=args.profile,
    )

    def _printer(d: dict[str, Any], full: bool = False) -> None:
        status = "PASS" if d["passed"] else "FAIL"
        print(
            f"Bundle Verify ({d.get('schema_version')}, strict={d['strict']}, "
            f"fatbins={d['check_fatbins']}): {status} | rungs={len(d.get('emitted_rungs') or [])} "
            f"variants={d.get('checked_variants', 0)} abi={d.get('checked_abi', 0)} "
            f"fatbins={d.get('checked_fatbins', 0)} failures={len(d['failures'])} -> {d['bundle_dir']}"
        )
        for f in d["failures"][: (None if full else 10)]:
            print(f"  [FAIL] {f}")

    return _emit(rep, args.json_out, _printer, as_json=args.as_json, full=args.full, rc=(0 if rep["passed"] else 1))


def _cmd_bundle_autotune(args: Any, _ap: Any) -> int:
    from gpu_diag_lib.codegen_autotune import autotune_bundle

    try:
        rep = autotune_bundle(
            args.bundle_dir,
            rung=args.rung,
            rounds=args.rounds,
            m_dim=args.m_dim,
            n_dim=args.n_dim,
            k_dim=args.k_dim,
            sm_count=args.sm_count,
            cache_path=args.cache,
            dry_run=bool(args.dry_run),
            regime_sweep=bool(args.regime_sweep),
        )
    except ValueError as exc:
        print(f"[gpu_diag] BUNDLE-AUTOTUNE ERROR: {exc}", file=sys.stderr)
        return 1

    def _printer(d: dict[str, Any], full: bool = False) -> None:
        print(
            f"Bundle Autotune: PASS | rung={d['rung']} shape={d['shape_key']} "
            f"roles={d['role_count']} hits={d['cache_hits']} misses={d['cache_misses']} -> {d['cache_path']}"
        )
        items = list((d.get("roles") or {}).items())
        for rname, rrec in items[: (None if full else 12)]:
            print(f"  {rname}: winner={rrec['winner_symbol']} source={rrec['source']} variants={rrec['variant_count']}")

    return _emit(rep, args.json_out, _printer, as_json=args.as_json, full=args.full, rc=0)


def _cmd_bundle_build(args: Any, _ap: Any) -> int:
    from gpu_diag_lib.codegen_core import load_backend

    try:
        backend = load_backend(getattr(args, "backend", None))
    except (ValueError, KeyError, ImportError) as exc:
        print(f"[gpu_diag] BACKEND ERROR: {exc}", file=sys.stderr)
        return 1
    try:
        rep = backend.build_bundle(
            bundle_dir=args.bundle_dir,
            rungs=args.rungs,
            cubin_only=bool(args.cubin_only),
            build_runtime=not bool(args.no_runtime),
            runtime_build_dir=args.runtime_build_dir,
            jobs=args.jobs,
            prefer_docker_modern=bool(args.docker_modern),
            auto_build=(False if args.no_auto_build else None),
            reuse_mode=args.docker_reuse,
        )
    except ValueError as exc:
        print(f"[gpu_diag] BUNDLE-BUILD ERROR: {exc}", file=sys.stderr)
        return 1

    def _printer(d: dict[str, Any], full: bool = False) -> None:
        st = "PASS" if d["passed"] else "FAIL"
        print(
            f"Bundle Build ({d['artifact_format']}): {st} | rungs={len(d['rungs'])} "
            f"artifacts={d['fatbin_count']} runtime={d['runtime_built']} "
            f"failures={len(d['failures'])} ({d['elapsed_ms']}ms) -> {d['bundle_dir']}"
        )
        if full:
            for r, rr in d["rungs"].items():
                print(f"  {r} ({rr['anchor_sm']}, {rr['backend']}): {len(rr['outputs'])} built, failed={rr['failed']}")
        for f in d["failures"][: (None if full else 10)]:
            print(f"  [FAIL] {f}")

    return _emit(rep, args.json_out, _printer, as_json=args.as_json, full=args.full, rc=(0 if rep["passed"] else 1))


def _cmd_requant_plan(args: Any, _ap: Any) -> int:
    try:
        from gpu_diag_lib import codegen_requant_plan
    except ImportError as exc:
        print(f"[gpu_diag] REQUANT-PLAN UNAVAILABLE: {exc}", file=sys.stderr)
        return 1

    import dataclasses
    import json as _json
    from types import SimpleNamespace

    from gpu_diag_lib.config_loader import load_abi_schema_cfg, load_codecs_cfg

    payload: dict[str, Any] = {}
    if args.input is not None:
        payload = _json.loads(args.input.read_text(encoding="utf-8"))
    plan_fn = getattr(codegen_requant_plan, "plan_mixed_bpw", None)
    if plan_fn is None:
        print("[gpu_diag] REQUANT-PLAN ERROR: `codegen_requant_plan.plan_mixed_bpw` missing.", file=sys.stderr)
        return 1
    try:
        schema = load_abi_schema_cfg()
        abi_ver = int(schema["abi_version"])
        pf_bits = schema["constants"]["plan_flag"]
        wc = load_codecs_cfg()["weight_codecs"]

        def _cid(v: Any) -> int:
            if isinstance(v, str):
                if v not in wc:
                    raise ValueError(f"Unknown codec `{v}` (not in config/codecs.toml).")
                return int(wc[v]["codec_id"])
            return int(v)

        tensors = [
            SimpleNamespace(
                struct_size=48,
                abi_version=abi_ver,
                tensor_id=int(t["tensor_id"]),
                role_class=int(t.get("role_class", 0)),
                n_rows=int(t["n_rows"]),
                k_cols=int(t["k_cols"]),
                min_codec_id=_cid(t.get("min_codec_id", 0)),
                max_codec_id=_cid(t.get("max_codec_id", 0)),
                cost_offset=int(t.get("cost_offset", 0)),
                cost_count=int(t.get("cost_count", 0)),
                sensitivity_kl_per_bit=float(t.get("sensitivity_kl_per_bit", 0.0)),
            )
            for t in (payload.get("tensors") or [])
        ]
        costs = [
            SimpleNamespace(
                struct_size=40,
                abi_version=abi_ver,
                tensor_id=int(c["tensor_id"]),
                codec_id=_cid(c["codec_id"]),
                svd_rank=int(c.get("svd_rank", 0)),
                _pad0=0,
                delta_ear=float(c.get("delta_ear", 0.0)),
                delta_kl=float(c.get("delta_kl", 0.0)),
                delta_cvar10_tv=float(c.get("delta_cvar10_tv", 0.0)),
                interaction_adj=float(c.get("interaction_adj", 0.0)),
            )
            for c in (payload.get("costs") or [])
        ]
        flags = int(payload.get("flags", 0))
        if payload.get("optimize_ear"):
            flags |= int(pf_bits["OPTIMIZE_EAR"])
        if payload.get("use_shapley_interaction"):
            flags |= int(pf_bits["USE_SHAPLEY_INTERACTION"])
        if args.prefer_asymmetric or payload.get("prefer_asymmetric"):
            flags |= int(pf_bits["PREFER_ASYMMETRIC"])
        if args.enforce_tops_floor or payload.get("enforce_tops_floor"):
            flags |= int(pf_bits["ENFORCE_TOPS_FLOOR"])
        budget = SimpleNamespace(
            struct_size=32,
            abi_version=abi_ver,
            target_bytes=(args.target_bytes or int(payload.get("target_bytes") or 0)),
            target_ear_floor=(args.target_ear_floor or float(payload.get("target_ear_floor") or 0.0)),
            max_cvar10_tv=(args.max_cvar10_tv if args.max_cvar10_tv != 1.0 else float(payload.get("max_cvar10_tv", 1.0))),
            flags=flags,
            _pad0=0,
        )
        allowed_codecs = [_cid(c) for c in (payload.get("allowed_codecs") or [])]
        rc, choices = plan_fn(tensors, costs, budget, allowed_codecs)
        res = {
            "ok": int(rc) == 0,
            "rc": int(rc),
            "choices": [dataclasses.asdict(c) if dataclasses.is_dataclass(c) else dict(vars(c)) for c in choices],
        }
    except (ValueError, KeyError, TypeError) as exc:
        print(f"[gpu_diag] REQUANT-PLAN ERROR: {exc}", file=sys.stderr)
        return 1

    return _emit(
        res,
        args.json_out,
        lambda d, full=False: print(f"Requant Plan: {'PASS' if d['ok'] else 'FAIL'} (rc={d['rc']}) | choices={len(d['choices'])}"),
        as_json=args.as_json,
        full=args.full,
        rc=(0 if res["ok"] else 1),
    )


def _cmd_bundle_requant(args: Any, _ap: Any) -> int:
    try:
        from gpu_diag_lib.codegen_requant_cli import evaluate_bundle_requant
    except ImportError as exc:
        print(f"[gpu_diag] BUNDLE-REQUANT UNAVAILABLE: {exc}", file=sys.stderr)
        return 1
    try:
        res = evaluate_bundle_requant(
            args.src_codec,
            args.dst_codec,
            src_basis=args.src_basis,
            dst_basis=args.dst_basis,
            src_layout=args.src_layout,
            dst_layout=args.dst_layout,
            svd_rank=args.svd_rank,
            allow_lossy=args.allow_lossy,
            allow_upquant=args.allow_upquant,
            hessian=args.hessian,
            data_free=args.data_free,
            preserve_scale_zp=args.preserve_scale_zp,
            bit_exact_int8=args.bit_exact_int8,
        )
    except (ValueError, KeyError, TypeError) as exc:
        print(f"[gpu_diag] BUNDLE-REQUANT ERROR: {exc}", file=sys.stderr)
        return 1

    def _printer(d: dict[str, Any], full: bool = False) -> None:
        e = d["edge"]
        status = "PASS" if d["ok"] else "BLOCKED"
        print(f"Bundle Requant: {status} | {e['src_codec']} -> {e['dst_codec']} | class={e['edge_class']} | fast={e['fast_path_kernel'] or 'none'}")
        for v in d["violations"]:
            print(f"  [FAIL] {v}")

    return _emit(res, args.json_out, _printer, as_json=args.as_json, full=args.full, rc=int(res["rc"]))



def _print_xe_env(d: dict[str, Any], full: bool = False) -> None:
    g = d.get("gpu") or {}
    clk = g.get("clocks_mhz") or {}
    print(f"Intel Xe Env Check: quiet_box_ok={d.get('quiet_box_ok')} | {g.get('name')} ({g.get('card')} {g.get('pci_slot')}, dev={g.get('device_id')}, drv={g.get('driver')}, BAR2={g.get('bar2_gib')} GiB, BW={g.get('memory_bandwidth_gb_s')} GB/s)")
    pcie = g.get("pcie") or {}
    up = pcie.get("upstream") or {}
    ep = pcie.get("endpoint") or {}
    pcie_str = f"{up.get('current_speed')} x{up.get('current_width')} (via {up.get('pci_slot')}, ep={ep.get('current_speed')} x{ep.get('current_width')})" if pcie.get("behind_oncard_switch") else f"{up.get('current_speed')} x{up.get('current_width')}"
    print(f"  Clocks (MHz): cur={clk.get('cur')} min={clk.get('min')} max={clk.get('max')} RP0={clk.get('RP0')} slpc_ignore_eff={clk.get('slpc_ignore_eff_freq')} | PCIe={pcie_str}")
    wd = (g.get("engine_watchdog") or {}).get("ccs0") or {}
    wd_str = f"ccs0_wd(hb={wd.get('heartbeat_ms')}ms,preempt={wd.get('preempt_ms')}ms)" if wd else "N/A"
    print(f"  PMU={d.get('pmu_devices')} | i915_paranoid={d.get('i915_perf_stream_paranoid')} | {wd_str} | throttle={g.get('throttle_reasons')}")
    tc = d.get("toolchain") or {}
    present = [k for k, v in tc.items() if v]
    missing = [k for k, v in tc.items() if not v]
    print(f"  Tools present ({len(present)}): {', '.join(present)}")
    print(f"  Tools missing ({len(missing)}): {', '.join(missing)}")
    for w in (d.get("warnings") or []):
        print(f"  [WARN] {w}")
    if d.get("returncode", 0) != 0 and d.get("error_tail"):
        print(f"  [ERROR rc={d.get('returncode')}] (log={d.get('stdout_log')}):")
        for ln in str(d["error_tail"]).splitlines()[-12:]:
            print(f"    {ln}")


def _print_xe_trace(d: dict[str, Any], full: bool = False) -> None:
    s = d.get("summary") or {}
    t = d.get("xe_telemetry") or {}
    m = d.get("memory") or {}
    rcs = (t.get("active_compute_busy_pct") or {}).get("mean")
    bcs = (t.get("active_blitter_busy_pct") or {}).get("mean")
    frq = (t.get("freq_actual_mhz") or {}).get("mean")
    pwr = (t.get("power_gpu_w") or {}).get("mean")
    print(f"Intel Xe Trace ({d.get('profiler')}, kind={d.get('kind')}): rc={d.get('returncode')} | wall={s.get('window_wall_ms')} ms | busy={s.get('gpu_busy_ms')} ms | idle={s.get('gpu_idle_pct')}%")
    print(f"  PMU active_win={t.get('active_window_pct')}% | RCS/Compute={rcs}% | Blitter/DMA={bcs}% | freq={frq} MHz | power={pwr} W")
    print(f"  Host RAM peak={m.get('proc_max_rss_mib')} MiB | proc_swap={m.get('proc_max_swap_mib')} MiB | sys_swap_delta={m.get('sys_swap_delta_mib')} MiB")
    xl = d.get("xpu_live") or {}
    if xl.get("samples"):
        vu = (xl.get("vram_used_mib") or {}).get("max")
        rd = (xl.get("vram_read_gb_s") or {}).get("max")
        wr = (xl.get("vram_write_gb_s") or {}).get("max")
        cp = (xl.get("copy_engine_pct") or {}).get("mean")
        print(f"  XPU-SMI live ({xl['samples']} samples): VRAM_peak={vu} MiB | GDDR6_rd_max={rd} GB/s | GDDR6_wr_max={wr} GB/s | copy_eng_mean={cp}%")
    if d.get("robust_cv_pct") is not None:
        print(f"  Multi-run: runs={len(d.get('capture_runs') or [])} | robust_cv={d.get('robust_cv_pct'):.2f}% | bimodal={d.get('bimodal')}")
    for w in (d.get("warnings") or []):
        print(f"  [WARN] {w}")
    if d.get("returncode", 0) != 0 and d.get("error_tail"):
        print(f"  [ERROR rc={d.get('returncode')}] (log={d.get('stdout_log')}):")
        for ln in str(d["error_tail"]).splitlines()[-12:]:
            print(f"    {ln}")
    ks = d.get("kernels") or []
    if ks:
        print(f"  Top GPU kernels ({len(ks)} distinct):")
        for k in ks[: (20 if full else 8)]:
            print(f"    {k.get('pct_kernel_time', 0):5.1f}%  {k.get('total_ms', 0):8.2f} ms  ({k.get('calls', 0)}x)  {k.get('short_name', '')}")
    if d.get("perf_lines"):
        print("  Engine output highlights:")
        for ln in d["perf_lines"][-(15 if full else 8):]:
            print(f"    {ln}")


def _print_xe_hotspots(d: dict[str, Any], full: bool = False) -> None:
    ks = d.get("kernels") or []
    print(f"Intel Xe Hotspots ({d.get('mode')}, kind={d.get('kind')}): rc={d.get('returncode')} | wall={d.get('wall_ms')} ms | kernels={len(ks)}")
    for k in ks[: (25 if full else 10)]:
        h = k.get("headline") or {}
        print(f"  {k['short_name'][:55]:55s} | {h.get('duration_us', 0):8.1f} us | EU_act={h.get('sm_pct')}% stall={h.get('eu_stalled_pct')}% idle={h.get('eu_idle_pct')}% | XMX={h.get('tensor_pct')}% | BW={h.get('dram_pct')}%")
    if full and d.get("summary_text"):
        print(d["summary_text"][:4000])


def _print_xe_audit(d: dict[str, Any], full: bool = False) -> None:
    s = d.get("xe_isa_summary") or {}
    st = ("PASS (WARNINGS)" if d.get("has_warnings") else "PASS") if d.get("passed") else "FAIL"
    print(
        f"Intel Xe Audit: {st} | kernels={s.get('kernel_count', 0)} | spills={s.get('spill_kernels', 0)} | "
        f"priv={s.get('private_mem_kernels', 0)} | d16={s.get('slm_d16_kernels', 0)} | "
        f"d32x8t={s.get('xmx_slm_d32x8t_kernels', 0)} | wt_uc={s.get('store_ugm_wt_uc_kernels', 0)} | "
        f"ieee_div={s.get('ieee_div_slowpath_kernels', 0)} | ind_grf={s.get('indirect_grf_array_kernels', 0)} | "
        f"low_rc_dpas={s.get('low_rcount_dpas_kernels', 0)} | xmx_scl_slm={s.get('xmx_scalar_slm_kernels', 0)} | "
        f"icas={s.get('atomic_cas_kernels', 0)} | "
        f"ugm_d8_16={s.get('scalar_ugm_byte_d16_kernels', 0)} | slm_cliff={s.get('slm_pow2_cliff_kernels', 0)} | "
        f"dpas(XMX)={s.get('dpas_kernels', 0)} (dpasw={s.get('dpasw_kernels', 0)}, s8={s.get('dpas_int8_kernels', 0)}, s4={s.get('dpas_int4_kernels', 0)}) | "
        f"dp4a={s.get('dp4a_kernels', 0)} | int32_emul={s.get('int32_mul_emul_kernels', 0)} | "
        f"swsb_stall={s.get('swsb_stall_kernels', 0)} | fp64={len(d.get('accidental_fp64_warnings') or [])} | "
        f"traps={len(d.get('xe_source_traps') or [])}"
    )
    for sp in (d.get("spills") or [])[: (20 if full else 8)]:
        print(f"  [SPILL] {sp['display_name']}: spills={sp['spill_stores']} SIMD{sp.get('simd')} GRF={sp.get('grf')}")
    for pm in (d.get("xe_private_mem_warnings") or [])[: (20 if full else 6)]:
        print(f"  [PRIV] {pm['display_name']}: priv={pm['private_mem_bytes']}B SIMD{pm.get('simd')} GRF={pm.get('grf')}")
    for w in (d.get("xe_ieee_div_slowpath_warnings") or [])[: (20 if full else 6)]:
        print(f"  [IEEE_DIV] {w['display_name']}: ops={w['ieee_div_slowpath_ops']} (2.48x slower vs native_divide)")
    for w in (d.get("xe_indirect_grf_warnings") or [])[: (20 if full else 6)]:
        print(f"  [IND_GRF] {w['display_name']}: r[a0.*]={w['indirect_grf_ops']} (5.9-7.2x slower even with 0 B spill; full #pragma unroll)")
    for w in (d.get("xe_low_rcount_dpas_warnings") or [])[: (20 if full else 6)]:
        print(f"  [LOW_RC_DPAS] {w['display_name']}: dpas.8x1/2={w['dpas_low_rcount_ops']} (use dpas.8x8/dpasw.8x8)")
    for w in (d.get("xe_xmx_scalar_slm_warnings") or [])[: (20 if full else 6)]:
        print(f"  [XMX_SCL_SLM] {w['display_name']}: load.slm.d32={w['xmx_scalar_slm_d32_ops']} (use intel_sub_group_block_read4/8)")
    for w in (d.get("xe_atomic_cas_warnings") or [])[: (20 if full else 6)]:
        print(f"  [ATOMIC_ICAS] {w['display_name']}: ugm={w.get('atomic_icas_ugm_ops', 0)} slm={w.get('atomic_icas_slm_ops', 0)}")
    for w in (d.get("xe_scalar_ugm_warnings") or [])[: (20 if full else 6)]:
        print(f"  [UGM_D8_D16] {w['display_name']}: ops={w['scalar_ugm_byte_d16_ops']} (3.1-11.3x slower vs uint4)")
    for w in (d.get("xe_slm_pow2_cliff_warnings") or [])[: (20 if full else 6)]:
        print(f"  [SLM_POW2_CLIFF] {w['display_name']}: slm={w['slm_bytes']}B -> hw_tier={w['slm_pow2_rounded']}B")
    for w in (d.get("accidental_fp64_warnings") or [])[:8]:
        print(f"  [FP64] {w['display_name']}: fp64_ops={w['fp64_ops']}")
    for h in (d.get("source_ban_hits") or [])[:8]:
        print(f"  [BAN] {h['file']}:{h['line']} {h['snippet']}")
    for t in (d.get("xe_source_traps") or [])[: (20 if full else 6)]:
        print(f"  [TRAP:{t.get('code')}] {t.get('file')}:{t.get('line')} {t.get('snippet')}")


def _print_xe_isa_inspect(d: dict[str, Any], full: bool = False) -> None:
    print(f"Intel Xe ISA Inspect: matched {d.get('matched_kernels')}/{d.get('total_kernels')} kernels (dir={d.get('dump_dir')})")
    for k in (d.get("kernels") or [])[: (25 if full else 10)]:
        print(f"  {k['kernel']}: SIMD{k.get('simd')} GRF={k.get('grf')} insts={k.get('instructions')} spills={k.get('spills')} dpas={k.get('dpas')}(w={k.get('dpasw')},dt={','.join(k.get('dpas_dtypes') or []) or '-'}) dp4a={k.get('dp4a')} mach={k.get('int32_mul_emul_ops')} sync={k.get('swsb_sync_nops')} sends={k.get('sends')}")
        for m in (k.get("matches") or [])[:5]:
            print(f"    L{m['line']}: " + " | ".join(x.strip() for x in m["context"]))


def _print_xe_isa_verify(d: dict[str, Any], full: bool = False) -> None:
    st = "PASS" if d.get("passed") else "FAIL"
    print(f"Intel Xe ISA Verify: {st} | checked={d.get('checked_kernels')} | rules={d.get('rules')} | failures={len(d.get('failures') or [])}")
    for f in (d.get("failures") or [])[: (25 if full else 10)]:
        print(f"  [FAIL] {f['kernel']} ({f['rule']}): val={f.get('value')} — {f['msg']}")


def _print_xe_ocloc_matrix(d: dict[str, Any], full: bool = False) -> None:
    st = "PASS" if d.get("passed") else "FAIL"
    sm = d.get("summary") or {}
    print(
        f"Intel Xe OCLOC Matrix: {st} | target={d.get('target')} | "
        f"rungs={sm.get('passed_rungs', 0)}/{sm.get('rungs', len(d.get('archs') or []))} | "
        f"max_grf={sm.get('max_grf_seen', 0)} | worst_occ={sm.get('worst_occ_pct', 0.0):.1f}%"
    )
    for a in (d.get("archs") or []):
        reasons = f" [{','.join(a['fail_reasons'])}]" if a.get("fail_reasons") else ""
        sp_list = f" spill={a['spilled_kernels']}" if a.get("spilled_kernels") else ""
        print(
            f"  {a['arch']:8s} ({a.get('grf_bytes', 32)}B,xmx={a.get('xmx_lanes', 0):2d}) | "
            f"{'OK' if a['ok'] else 'FAIL':4s} | rc={a['returncode']} | {a['elapsed_ms']:6.1f} ms | "
            f"k={a.get('kernel_count', 0)} grf<={a.get('max_grf', 0):3d} occ>={a.get('min_occ_pct', 0.0):5.1f}% | "
            f"sp={a.get('ze_spill_bytes', 0)}B/{a.get('asm_spill_ops', 0)}op priv={a.get('ze_private_bytes', 0)}B "
            f"ind={a.get('indirect_grf_ops', 0)} b2d={a.get('dg2_block2d_ops', 0)} "
            f"dpas={a.get('dpas_ops', 0)} dp4a={a.get('dp4a_ops', 0)}{reasons}{sp_list}"
        )
        if full:
            for k in (a.get("kernels") or []):
                print(
                    f"    - {k['display_name']}: SIMD{k['simd']} GRF={k['grf']} ({k['eu_thread_count']}/{k['max_threads_per_xve']}t/XVE, "
                    f"occ={k['occ_pct']:.1f}% [{k['limiting_factor']}]) SLM={k['slm_bytes']}B "
                    f"spill={k['spill_mem_bytes']}B/{k['asm_spill_ops']}op priv={k['private_mem_bytes']}B "
                    f"ind={k['indirect_grf_ops']} dpas={k['dpas']} dp4a={k['dp4a']}"
                )
            if not a["ok"] and a.get("tail"):
                print("    ", a["tail"])
    for dv in (sm.get("divergence") or []):
        print(f"  [DIVERGENCE] {dv}")


def _print_xe_predict(d: dict[str, Any], full: bool = False) -> None:
    if d.get("kind") == "xe_hw_caps":
        print(f"Intel Xe Hardware Capabilities ({len(d.get('archs') or [])} rungs):")
        for c in (d.get("archs") or []):
            print(
                f"  {c['arch']:8s} | {c['family']:12s} ({c['form_factor']:4s}) | "
                f"XVE/XC={c['xves_per_xc']:2d} GRF={c['grf_bytes']}B tiers={list(c['grf_tiers'])} "
                f"max_t={c['max_threads_per_xve']:2d} | SIMD={c['native_simd']:2d} XMX={c['xmx_lanes']:2d} | "
                f"SLM={c['slm_max_bytes']//1024}K(L1={c['l1_slm_bytes']//1024}K,pow2={int(c['slm_pow2_rounding'])}) "
                f"fp64={int(c['has_fp64'])} b2d={int(c['has_block2d'])} vrt={int(c['has_vrt'])}"
            )
        return
    st = "PASS" if d.get("passed") else "WARN/FAIL"
    inp = d.get("inputs") or {}
    print(
        f"Intel Xe Codegen Predictor: {st} | live={inp.get('live_bytes_per_lane')}B/lane SIMD{inp.get('simd_size')} "
        f"SLM={inp.get('slm_bytes')}B WG={inp.get('wg_threads')} large_grf={inp.get('allow_large_grf')}"
    )
    for a in (d.get("archs") or []):
        blk = f" [{','.join(a['blockers'])}]" if a.get("blockers") else ""
        print(
            f"  {a['arch']:8s} ({a['family']:12s} {a['grf_bytes']}B xmx={a['xmx_lanes']:2d} vrt={int(a['has_vrt'])}) | "
            f"{a['verdict']:15s} | need={a['needed_grfs']:3d}g -> tier={a['selected_grf_tier']:3d}g "
            f"({a['threads_per_xve']:2d}/{a['max_threads_per_xve']:2d}t/XVE, occ={a['occ_pct']:5.1f}% [{a['limiting_factor']}]) | "
            f"pred_spill={a['predicted_spill_bytes']}B{blk}"
        )
    if full or d.get("hints"):
        for h in (d.get("hints") or []):
            print(f"  [HINT] {h}")


def _print_xe_sanitize(d: dict[str, Any], full: bool = False) -> None:
    st = "PASS" if d.get("passed") else "FAIL"
    print(f"Intel Xe Sanitize: {st} | rc={d.get('returncode')} | wall={d.get('wall_ms')} ms | layers={d.get('enabled_layers')} | errors={d.get('error_count')}")
    for e in (d.get("errors") or [])[: (25 if full else 10)]:
        print(f"  [ERR] {e}")


def _cmd_xe_env_check(args: Any, _ap: Any) -> int:
    res = xe_env_check()
    return _emit(res, args.json_out, _print_xe_env, as_json=args.as_json, full=args.full)


def _cmd_xe_trace(args: Any, _ap: Any) -> int:
    res = xe_trace(
        _strip_cmd_sep(args.cmd_argv),
        profiler=args.profiler,
        clocks_mhz=args.clocks,
        best_of=args.best_of,
        max_cv_pct=args.max_cv,
        rounds=args.rounds,
        interval_ms=args.interval_ms,
        out_dir=args.out_dir,
        json_out=args.json_out,
        timeout_secs=args.timeout,
    )
    return _emit(res, None, _print_xe_trace, as_json=args.as_json, full=args.full, rc=(0 if res["returncode"] == 0 else 1))


def _cmd_xe_hotspots(args: Any, _ap: Any) -> int:
    res = xe_hotspots(
        _strip_cmd_sep(args.cmd_argv),
        mode=args.mode,
        profiler=args.profiler,
        metric_group=args.metric_group,
        clocks_mhz=args.clocks,
        out_dir=args.out_dir,
        json_out=args.json_out,
        timeout_secs=args.timeout,
    )
    return _emit(res, None, _print_xe_hotspots, as_json=args.as_json, full=args.full, rc=(0 if res["returncode"] == 0 else 1))


def _cmd_xe_audit(args: Any, _ap: Any) -> int:
    cmd = _strip_cmd_sep(args.cmd_argv) if args.cmd_argv else None
    res = xe_audit(
        dump_dir=args.dump_dir,
        src_dirs=args.src_dir,
        cmd_argv=cmd,
        ban_regex=args.ban_regex,
        target_alchemist=not args.no_alchemist,
        backend=args.backend,
        json_out=args.json_out,
    )
    rc = 1 if not res["passed"] else (2 if res["has_warnings"] else 0)
    return _emit(res, None, _print_xe_audit, as_json=args.as_json, full=args.full, rc=rc)


def _cmd_xe_isa_inspect(args: Any, _ap: Any) -> int:
    cmd = _strip_cmd_sep(args.cmd_argv) if args.cmd_argv else None
    res = xe_isa_inspect(
        dump_dir=args.dump_dir,
        cmd_argv=cmd,
        kernel_re=args.kernel,
        grep_re=args.grep,
        context=args.context,
        resources_only=args.resources_only,
        backend=args.backend,
        json_out=args.json_out,
    )
    return _emit(res, None, _print_xe_isa_inspect, as_json=args.as_json, full=args.full)


def _cmd_xe_isa_verify(args: Any, _ap: Any) -> int:
    cmd = _strip_cmd_sep(args.cmd_argv) if args.cmd_argv else None
    res = xe_isa_verify(
        dump_dir=args.dump_dir,
        cmd_argv=cmd,
        expect=args.expect,
        kernel_re=args.kernel,
        backend=args.backend,
        json_out=args.json_out,
    )
    return _emit(res, None, _print_xe_isa_verify, as_json=args.as_json, full=args.full, rc=(0 if res["passed"] else 1))


def _cmd_xe_ocloc_matrix(args: Any, _ap: Any) -> int:
    res = xe_ocloc_matrix(
        args.target,
        archs=args.archs,
        extra_opts=args.opt,
        json_out=args.json_out,
        timeout_secs=args.timeout,
        max_grf=args.max_grf,
        wg_threads=args.wg_threads,
        allow_private_mem=args.allow_private_mem,
        allow_indirect_grf=args.allow_indirect_grf,
        jobs=args.jobs,
    )
    return _emit(res, None, _print_xe_ocloc_matrix, as_json=args.as_json, full=args.full, rc=(0 if res["passed"] else 1))


def _cmd_xe_predict(args: Any, _ap: Any) -> int:
    if args.caps_only:
        rungs = resolve_xe_rungs(args.archs)
        res: dict[str, Any] = {"kind": "xe_hw_caps", "archs": [get_xe_arch_caps(a) for a in rungs]}
        return _emit(res, args.json_out, _print_xe_predict, as_json=args.as_json, full=args.full, rc=0)
    res = predict_xe_matrix(
        args.live_bytes_per_lane,
        simd_size=args.simd,
        slm_bytes=args.slm,
        wg_threads=args.wg_threads,
        archs=args.archs,
        allow_large_grf=args.allow_large_grf,
        headroom_grfs=args.headroom_grfs,
        needs_xmx=args.needs_xmx,
        needs_block2d=args.needs_block2d,
        needs_fp64=args.needs_fp64,
    )
    return _emit(res, args.json_out, _print_xe_predict, as_json=args.as_json, full=args.full, rc=(0 if res["passed"] else 1))


def _cmd_xe_sanitize(args: Any, _ap: Any) -> int:
    res = xe_sanitize(_strip_cmd_sep(args.cmd_argv), backend=args.backend, timeout_secs=args.timeout, json_out=args.json_out)
    return _emit(res, None, _print_xe_sanitize, as_json=args.as_json, full=args.full, rc=(0 if res["passed"] else 1))

_HANDLERS: dict[str, Callable[[Any, Any], int]] = {
    "nsys": _cmd_nsys,
    "ncu": _cmd_ncu,
    "nsys-capture": _cmd_nsys_capture,
    "ncu-capture": _cmd_ncu_capture,
    "audit": _cmd_audit,
    "codegen": _cmd_codegen,
    "bundle-verify": _cmd_bundle_verify,
    "bundle-autotune": _cmd_bundle_autotune,
    "bundle-build": _cmd_bundle_build,
    "requant-plan": _cmd_requant_plan,
    "bundle-requant": _cmd_bundle_requant,
    "sass-stalls": _cmd_sass_stalls,
    "sass-conflicts": _cmd_sass_stalls,
    "faial": _cmd_faial,
    "ptxas-matrix": _cmd_ptxas_matrix,
    "sync-check": _cmd_sync_check,
    "docker": _cmd_docker,
    "sanitize": _cmd_sanitize,
    "hygiene": _cmd_hygiene,
    "triage": _cmd_triage,
    "manifest": _cmd_manifest,
    "scaffold-response": _cmd_scaffold_response,
    "show": _cmd_show,
    "check-coverage": _cmd_check_coverage,
    "diff": _cmd_diff,
    "env-check": _cmd_env_check,
    "cost-fit": _cmd_cost_fit,
    "recipes": _cmd_recipes,
    "headroom": _cmd_headroom,
    "advise": _cmd_advise,
    "sass-verify": _cmd_sass_verify,
    "sass-inspect": _cmd_sass_inspect,
    "kb-lint": _cmd_kb_lint,
    "kb-reindex": _cmd_kb_reindex,
    "codegen-lint": _cmd_codegen_lint,
    "codegen-perf-gate": _cmd_codegen_perf_gate,
    "route-sim": _cmd_route_sim,
    "ledger": _cmd_ledger,
    "ablate": _cmd_ablate,
    "proof-packet": _cmd_proof_packet,
    "xe-env-check": _cmd_xe_env_check,
    "xe-trace": _cmd_xe_trace,
    "xe-hotspots": _cmd_xe_hotspots,
    "xe-audit": _cmd_xe_audit,
    "xe-isa-inspect": _cmd_xe_isa_inspect,
    "xe-isa-verify": _cmd_xe_isa_verify,
    "xe-ocloc-matrix": _cmd_xe_ocloc_matrix,
    "xe-predict": _cmd_xe_predict,
    "xe-sanitize": _cmd_xe_sanitize,
}


def main() -> int:
    ap = build_arg_parser()
    args = ap.parse_args()
    handler = _HANDLERS.get(args.cmd)
    return handler(args, ap) if handler is not None else 1


if __name__ == "__main__":
    from gpu_diag_lib.common import SignalInterrupted, terminate_active_children

    try:
        raise SystemExit(main())
    except SignalInterrupted as exc:
        terminate_active_children(grace_secs=0.5)
        print(f"[gpu_diag] Interrupted by signal {exc.signum}; child processes terminated.", file=sys.stderr)
        raise SystemExit(128 + exc.signum) from None
    except KeyboardInterrupt:
        terminate_active_children(grace_secs=0.5)
        print("[gpu_diag] Interrupted; child processes terminated.", file=sys.stderr)
        raise SystemExit(130) from None
    except RuntimeError as exc:
        print(f"[gpu_diag] ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1) from None

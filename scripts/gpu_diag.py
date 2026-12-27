#!/usr/bin/env python3
"""Universal deterministic GPU profiler triage CLI (nsys + ncu + binary/src audit + 100% coverage gate + A/B diff).

Zero external dependencies (Python 3 stdlib only). Works across any NVIDIA GPU by reading
hardware attributes (smCount, memoryBandwidth) directly from the trace/profiler output.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Callable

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
    _print_docker_report,
    _print_faial,
    _print_headroom,
    _print_hygiene,
    _print_kb_lint,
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
from gpu_diag_lib.recipes_io import load_recipe_index, query_recipes, read_full_recipes  # noqa: E402
from gpu_diag_lib.route_sim import simulate_router_cache  # noqa: E402
from gpu_diag_lib.sanitize_tool import run_sanitize  # noqa: E402
from gpu_diag_lib.sass_verify import inspect_sass_binary, list_sass_methods, verify_sass_binary  # noqa: E402
from gpu_diag_lib.sync_tool import run_sync_check  # noqa: E402
from gpu_diag_lib.triage_manifest import build_manifest, scaffold_response  # noqa: E402
from gpu_diag_lib.triage_pipeline import compute_prior_high_ncu_count, run_triage  # noqa: E402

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
        max_cv_pct=args.max_cv, cooldown_secs=args.cooldown,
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
    data = audit_binary_and_sources(args.binary, args.src_dir, args.ban_regex)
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
    if (n_imad > 0 or n_mufu > 0 or n_smem_bw > 0 or n_div_ldc > 0 or n_hz_imma > 0) and not args.allow_warnings:
        print(
            f"EXIT 2 [AUDIT_WARNINGS]: imad_wide_hi={n_imad}, mufu_offload={n_mufu} (HIGH={n_mufu_hi}), "
            f"smem_byte_wide={n_smem_bw}, divergent_ldc={n_div_ldc}, half_zero_imma_k32={n_hz_imma} — "
            "do NOT ignore! Inspect with `--full`, fix SASS (table16 PRMT LUT, native m16n8k16, pack LDS.S8->LDS.32/128, F2IP/I2FP, +12582912.0f, tanh.approx, Cody-Waite) "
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
    fa_kwargs: dict[str, Any] = dict(
        mode=args.mode, block_dim=args.block_dim, grid_dim=args.grid_dim, arch=args.arch,
        kernel=args.kernel, include_dirs=args.include_dir, defines=args.define,
        params=args.param, instantiations=args.instantiate, fold_constexpr=not args.no_fold_constexpr,
        rules_path=args.rules, shims_path=args.shims, timeout_secs=args.timeout,
        z3_timeout_ms=args.z3_timeout_ms, logic=args.logic, array_name=args.array,
        strict_cost=args.strict_cost, ua_overfetch_ratio=args.ua_overfetch_ratio,
        auto_build=(False if args.no_auto_build else None), reuse_mode=args.docker_reuse,
    )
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
    pm_kwargs: dict[str, Any] = dict(
        archs=_csv(args.archs), include_dirs=args.include_dir, defines=args.define,
        max_regs=args.max_regs, block_threads=args.block_threads, use_fast_math=not args.no_fast_math,
        allow_noinline=bool(args.allow_noinline or args.allow_noinline_regex),
        allow_noinline_regex=args.allow_noinline_regex, strict_sync=args.strict_sync,
        prefer_docker_modern=args.docker_modern, auto_build=(False if args.no_auto_build else None),
        reuse_mode=args.docker_reuse,
    )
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
        strict_warp=args.strict_warp, timeout_secs=args.timeout,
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
    common_kw = dict(op=args.op, bottleneck=args.bottleneck, backend=args.backend, verdict=args.verdict, source=args.source, top=args.top)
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


def _cmd_codegen(args: Any, _ap: Any) -> int:
    try:
        data = run_codegen(
            op=args.op,
            sm=args.sm,
            quant=args.quant,
            epilogue=args.epilogue,
            out_epilogue=args.out_epilogue,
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


_HANDLERS: dict[str, Callable[[Any, Any], int]] = {
    "nsys": _cmd_nsys,
    "ncu": _cmd_ncu,
    "nsys-capture": _cmd_nsys_capture,
    "ncu-capture": _cmd_ncu_capture,
    "audit": _cmd_audit,
    "codegen": _cmd_codegen,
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
    "route-sim": _cmd_route_sim,
    "ledger": _cmd_ledger,
    "ablate": _cmd_ablate,
    "proof-packet": _cmd_proof_packet,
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

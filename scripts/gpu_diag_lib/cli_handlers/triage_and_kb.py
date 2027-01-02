"""Triage, manifest, coverage, diff, cost-fit, KB search/lint, ledger, ablate, and proof-packet CLI handlers."""
from __future__ import annotations

from typing import Any

from ..ablate import run_ablation
from ..advisory import advise_report, compute_headroom
from ..cli_format import (
    _print_ablate,
    _print_advice,
    _print_headroom,
    _print_kb_lint,
    _print_kb_reindex,
    _print_manifest,
    _print_proof_packet,
    _print_recipes,
    _print_route_sim,
    _print_triage,
    _show_json_report,
    _write_json_with_hint,
)
from ..cost_model import fit_cost_model, fit_cost_model_from_nsys
from ..coverage_gate import check_coverage
from ..diff_tool import diff_matrix, diff_reports
from ..kb_index import reindex_kb
from ..kb_search import lint_kb, search_recipes_bm25
from ..ledger import ledger_add, ledger_check, ledger_list
from ..parsing import _load_json_report
from ..proof_packet import build_proof_packet, validate_proof_packet
from ..recipes_io import list_recipe_domains, load_recipe_index, query_recipes, read_full_recipes
from ..route_sim import simulate_router_cache
from ..triage_manifest import build_manifest, scaffold_response
from ..triage_pipeline import compute_prior_high_ncu_count, run_triage
from .common import _csv, _emit, _print_json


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

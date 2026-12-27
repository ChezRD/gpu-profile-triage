#!/usr/bin/env python3
"""Universal deterministic GPU profiler triage CLI (nsys + ncu + binary/src audit + 100% coverage gate + A/B diff).

Zero external dependencies (Python 3 stdlib only). Works across any NVIDIA GPU by reading
hardware attributes (smCount, memoryBandwidth) directly from the trace/profiler output.
"""
from __future__ import annotations

import json
import sys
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
from gpu_diag_lib.cost_model import fit_cost_model, fit_cost_model_from_nsys  # noqa: E402
from gpu_diag_lib.coverage_gate import check_coverage  # noqa: E402
from gpu_diag_lib.diff_tool import diff_matrix, diff_reports  # noqa: E402
from gpu_diag_lib.docker_tool import (  # noqa: E402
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
from gpu_diag_lib.ledger import (  # noqa: E402
    ledger_add,
    ledger_check,
    ledger_list,
)
from gpu_diag_lib.ncu_analyzer import (  # noqa: E402
    _build_ncu_kernel_regex,
    _classify_ncu_kernel,
    _expand_ncu_inputs,
    analyze_ncu,
    analyze_sass_stalls,
    capture_ncu,
)
from gpu_diag_lib.nsys_analyzer import analyze_nsys  # noqa: E402
from gpu_diag_lib.parsing import (  # noqa: E402
    _load_json_report,
    sha256_canonical,
    short_kernel_name,
)
from gpu_diag_lib.proof_packet import build_proof_packet, validate_proof_packet  # noqa: E402
from gpu_diag_lib.ptxas_tool import run_ptxas_matrix  # noqa: E402
from gpu_diag_lib.recipes_io import load_recipe_index, query_recipes, read_full_recipes  # noqa: E402
from gpu_diag_lib.route_sim import simulate_router_cache  # noqa: E402
from gpu_diag_lib.sanitize_tool import run_sanitize  # noqa: E402
from gpu_diag_lib.sass_verify import inspect_sass_binary, list_sass_methods, verify_sass_binary  # noqa: E402
from gpu_diag_lib.sync_tool import run_sync_check  # noqa: E402
from gpu_diag_lib.triage_manifest import build_manifest, scaffold_response  # noqa: E402
from gpu_diag_lib.triage_pipeline import run_triage  # noqa: E402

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


def main() -> int:
    ap = build_arg_parser()
    args = ap.parse_args()

    if args.cmd == "nsys":
        data = analyze_nsys(
            args.input,
            min_pct=args.min_pct,
            gap_us=args.gap_us,
            window_start_ms=args.window_start_ms,
            window_end_ms=args.window_end_ms,
            after_kernel=args.after_kernel,
            auto_decode=args.auto_decode,
            rounds=args.rounds,
            ban_regex=args.ban_regex,
            run_nsys_rules=args.nsys_rules,
        )
        if args.out:
            _write_json_with_hint(args.out, data)
        _print_nsys_summary(data, full=args.full)
        return 0

    if args.cmd == "ncu":
        raw_m = [x.strip() for x in args.raw_metrics.split(",") if x.strip()] if args.raw_metrics else None
        data = analyze_ncu(
            args.inputs,
            kernel_regex=args.kernel,
            per_launch=args.per_launch,
            kv_bytes=args.kv_bytes,
            raw_metrics=raw_m,
        )
        if args.out:
            _write_json_with_hint(args.out, data)
        _print_ncu_summary(data, show_all=args.full)
        return 0

    if args.cmd == "nsys-capture":
        cmd_argv = list(args.target_cmd)
        if cmd_argv and cmd_argv[0] == "--":
            cmd_argv = cmd_argv[1:]
        data = capture_nsys(
            args.out,
            cmd_argv,
            analyze_nsys_fn=analyze_nsys,
            clocks_mhz=args.clocks,
            best_of=args.best_of,
            trace=args.trace,
            cuda_graph_trace=args.cuda_graph_trace,
            auto_decode=args.auto_decode,
            after_kernel=args.after_kernel,
            rounds=args.rounds,
            ban_regex=args.ban_regex,
            nsys_rules=not args.no_nsys_rules,
            json_out=args.json_out,
            timeout_secs=args.timeout,
            max_cv_pct=args.max_cv,
            cooldown_secs=args.cooldown,
            use_gpu_lock=not args.no_gpu_lock,
            gpu_idx=args.gpu,
        )
        _print_nsys_summary(data, full=args.full)
        if (data.get("capture") or {}).get("cv_gate_passed") is False:
            return 1
        return 0

    if args.cmd == "ncu-capture":
        cmd_argv = list(args.target_cmd)
        if cmd_argv and cmd_argv[0] == "--":
            cmd_argv = cmd_argv[1:]
        from_nsys_data = _load_json_report(args.from_nsys, ("nsys",)) if args.from_nsys else None
        rep = capture_ncu_batch(
            args.out,
            list(args.kernel or []),
            cmd_argv,
            capture_single_fn=capture_ncu,
            analyze_ncu_fn=analyze_ncu,
            from_nsys_data=from_nsys_data,
            top_n=args.top,
            min_cov_pct=args.min_cov_pct,
            raw_regex=args.raw_regex,
            launch_count=args.launch_count,
            launch_skip=args.launch_skip,
            launch_skip_before_match=args.launch_skip_before_match,
            target_processes=args.target_processes,
            extra_ncu_args=list(args.extra_ncu_args or []),
            ncu_set=args.ncu_set,
            metrics=args.metrics,
            clock_control=args.clock_control,
            clocks_mhz=args.clocks,
            no_sudo=args.no_sudo,
            json_out=args.json_out,
            allow_missing=args.allow_missing,
            timeout_secs=args.timeout,
            use_gpu_lock=not args.no_gpu_lock,
            gpu_idx=args.gpu,
        )
        print(json.dumps(rep, indent=2, ensure_ascii=False))
        return 0

    if args.cmd == "audit":
        if not args.binary and not args.src_dir:
            ap.error("Provide at least --binary or --src-dir")
        data = audit_binary_and_sources(args.binary, args.src_dir, args.ban_regex)
        if args.out:
            _write_json_with_hint(args.out, data)
        _print_audit_summary(data, full=args.full)
        if args.strict_int and not data["pure_int_gate_passed"]:
            return 1
        n_imad = int(data["summary"].get("imad_wide_hi_warning_count") or 0)
        n_mufu = int(data["summary"].get("mufu_offload_warning_count") or 0)
        n_mufu_hi = int(data["summary"].get("mufu_offload_high_count") or 0)
        n_smem_bw = int(data["summary"].get("smem_byte_wide_warning_count") or 0)
        if (n_imad > 0 or n_mufu > 0 or n_smem_bw > 0) and not args.allow_warnings:
            print(
                f"EXIT 2 [AUDIT_WARNINGS]: imad_wide_hi={n_imad}, mufu_offload={n_mufu} (HIGH={n_mufu_hi}), smem_byte_wide={n_smem_bw} — "
                "do NOT ignore! Inspect with `--full`, fix SASS (pack LDS.S8->LDS.32/128, F2IP/I2FP, +12582912.0f, tanh.approx, Cody-Waite, 0x7EF311C2u, 32-bit shift-mul) "
                "or wire `--out` into `triage`/`check-coverage` (pass `--allow-warnings` ONLY after proving BW-bound/0-stall via NCU)."
            )
            return 2
        return 0

    if args.cmd in ("sass-stalls", "sass-conflicts"):
        eff_top = max(args.top, 20) if args.full else args.top
        sort_by = "conflicts" if args.cmd == "sass-conflicts" else args.sort
        data = analyze_sass_stalls(args.inputs, kernel_regex=args.kernel, top=eff_top, sort_by=sort_by, min_nway=args.min_nway)
        if args.out:
            _write_json_with_hint(args.out, data)
        _print_sass_stalls(data, top=eff_top, full=args.full)
        return 0

    if args.cmd == "faial":
        fa_kwargs: dict[str, Any] = dict(
            mode=args.mode,
            block_dim=args.block_dim,
            grid_dim=args.grid_dim,
            arch=args.arch,
            kernel=args.kernel,
            include_dirs=args.include_dir,
            defines=args.define,
            params=args.param,
            instantiations=args.instantiate,
            fold_constexpr=not args.no_fold_constexpr,
            rules_path=args.rules,
            shims_path=args.shims,
            timeout_secs=args.timeout,
            z3_timeout_ms=args.z3_timeout_ms,
            logic=args.logic,
            array_name=args.array,
            strict_cost=args.strict_cost,
            ua_overfetch_ratio=args.ua_overfetch_ratio,
            auto_build=(False if args.no_auto_build else None),
            reuse_mode=args.docker_reuse,
        )
        if args.image:
            fa_kwargs["image"] = args.image
        data = run_faial(args.target, **fa_kwargs)
        if args.out:
            _write_json_with_hint(args.out, data)
        _print_faial(data, full=args.full)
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

    if args.cmd == "ptxas-matrix":
        archs = [a.strip() for a in args.archs.split(",") if a.strip()]
        pm_kwargs: dict[str, Any] = dict(
            archs=archs,
            include_dirs=args.include_dir,
            defines=args.define,
            max_regs=args.max_regs,
            block_threads=args.block_threads,
            use_fast_math=not args.no_fast_math,
            allow_noinline=bool(args.allow_noinline or args.allow_noinline_regex),
            allow_noinline_regex=args.allow_noinline_regex,
            strict_sync=args.strict_sync,
            prefer_docker_modern=args.docker_modern,
            auto_build=(False if args.no_auto_build else None),
            reuse_mode=args.docker_reuse,
        )
        if args.legacy_image:
            pm_kwargs["legacy_image"] = args.legacy_image
        if args.modern_image:
            pm_kwargs["modern_image"] = args.modern_image
        data = run_ptxas_matrix(args.source, **pm_kwargs)
        if args.out:
            _write_json_with_hint(args.out, data)
        _print_ptxas_matrix(data, full=args.full)
        return 0 if data["passed"] else 1

    if args.cmd == "sync-check":
        data = run_sync_check(
            args.source,
            arch=args.arch,
            include_dirs=args.include_dir,
            defines=args.define,
            instantiations=args.instantiate,
            kernel_regex=args.kernel,
            strict_warp=args.strict_warp,
            timeout_secs=args.timeout,
        )
        if args.out:
            _write_json_with_hint(args.out, data)
        _print_sync_check(data, full=args.full)
        return 0 if data["passed"] else 1

    if args.cmd == "docker":
        if args.docker_cmd == "status":
            rep = docker_status(args.targets or None)
            if args.out:
                _write_json_with_hint(args.out, rep)
            if args.as_json:
                print(json.dumps(rep, indent=2, ensure_ascii=False))
            else:
                _print_docker_report(rep, full=args.full)
            return 0 if rep.get("daemon_ready") else 1
        if args.docker_cmd == "build":
            from gpu_diag_lib.docker_tool import _resolve_targets
            res_list = [
                build_docker_image(t, no_cache=args.no_cache, build_args=args.build_arg)
                for t in _resolve_targets(args.targets)
            ]
            rep = {"kind": "docker_build", "results": res_list}
            if args.out:
                _write_json_with_hint(args.out, rep)
            print(json.dumps(rep, indent=2, ensure_ascii=False))
            return 0
        if args.docker_cmd == "ensure":
            from gpu_diag_lib.docker_tool import _resolve_targets
            res_list = [
                ensure_docker_image(t, auto_build=True, rebuild_stale=args.rebuild_stale)
                for t in _resolve_targets(args.targets)
            ]
            rep = {"kind": "docker_ensure", "results": res_list}
            if args.out:
                _write_json_with_hint(args.out, rep)
            print(json.dumps(rep, indent=2, ensure_ascii=False))
            return 0
        if args.docker_cmd == "warm":
            rep = warm_docker_containers(
                args.targets or ["faial"],
                mounts=args.mount or None,
                ttl_secs=args.ttl,
                auto_build=not args.no_auto_build,
            )
            if args.out:
                _write_json_with_hint(args.out, rep)
            print(json.dumps(rep, indent=2, ensure_ascii=False))
            return 0
        if args.docker_cmd == "down":
            rep = stop_docker_containers(args.targets or None)
            if args.out:
                _write_json_with_hint(args.out, rep)
            print(json.dumps(rep, indent=2, ensure_ascii=False))
            return 0
        if args.docker_cmd == "prune":
            rep = prune_docker_resources(remove_images=args.images)
            if args.out:
                _write_json_with_hint(args.out, rep)
            print(json.dumps(rep, indent=2, ensure_ascii=False))
            return 0

    if args.cmd == "sanitize":
        cmd_argv = list(args.target_cmd)
        if cmd_argv and cmd_argv[0] == "--":
            cmd_argv = cmd_argv[1:]
        tools = [t.strip() for t in args.tools.split(",") if t.strip()]
        data = run_sanitize(
            cmd_argv,
            tools=tools,
            kernel_name=args.kernel_name,
            print_limit=args.print_limit,
            launch_timeout=args.launch_timeout,
            timeout_secs=args.timeout,
            use_gpu_lock=not args.no_gpu_lock,
            gpu_idx=args.gpu,
        )
        if args.out:
            _write_json_with_hint(args.out, data)
        _print_sanitize(data, full=args.full)
        return 0 if data["passed"] else 1

    if args.cmd == "hygiene":
        dead_opt: bool | None = None
        if args.no_dead_helpers:
            dead_opt = False
        elif args.check_dead_helpers:
            dead_opt = True
        data = run_hygiene(
            args.paths,
            audit_fn=audit_binary_and_sources,
            max_cu_loc=args.max_cu_loc,
            max_cpp_loc=args.max_cpp_loc,
            max_k0_loc=args.max_k0_loc,
            ban_regex=args.ban_regex,
            check_duplicates=not args.no_dup_check,
            min_dup_lines=args.min_dup_lines,
            min_dup_tokens=args.min_dup_tokens,
            max_dup_clones=args.max_dup_clones,
            check_dead_helpers=dead_opt,
        )
        if args.out:
            _write_json_with_hint(args.out, data)
        _print_hygiene(data, full=args.full)
        if args.strict and not data["passed"]:
            return 1
        return 0

    if args.cmd == "triage":
        data = run_triage(
            args.out_dir,
            nsys_path=args.nsys,
            ncu_path=args.ncu,
            audit_path=args.audit,
            load_json_fn=_load_json_report,
            build_manifest_fn=build_manifest,
            compute_headroom_fn=compute_headroom,
            advise_report_fn=advise_report,
            scaffold_response_fn=scaffold_response,
            read_recipes_fn=read_full_recipes,
            backend=args.backend,
            framework=args.framework,
            bytes_per_round_gb=args.bytes_per_round,
            bw_gb_s=args.bw_gb_s,
            rounds=args.rounds,
            reference_ms=args.reference_ms,
            read_top_recipes=args.read_recipes,
            ledger_path=args.ledger,
        )
        if args.out:
            _write_json_with_hint(args.out, data)
        _print_triage(data, full=args.full or args.read_recipes > 0)
        return 0

    if args.cmd == "manifest":
        if not (args.nsys or args.ncu or args.audit):
            ap.error("Provide at least one of --nsys, --ncu, or --audit")
        ns = _load_json_report(args.nsys, ("nsys",)) if args.nsys else None
        nc = _load_json_report(args.ncu, ("ncu",)) if args.ncu else None
        au = _load_json_report(args.audit, ("audit",)) if args.audit else None
        m = build_manifest(
            ns, nc, au,
            min_kernel_pct=args.min_kernel_pct,
            min_gap_ms=args.min_gap_ms,
            group_similar=not args.raw,
            source_report_paths={"nsys": args.nsys, "ncu": args.ncu, "audit": args.audit},
        )
        _write_json_with_hint(args.out, m)
        _print_manifest(m, full=args.full)
        return 0

    if args.cmd == "scaffold-response":
        sc = scaffold_response(args.manifest)
        _write_json_with_hint(args.out, sc)
        print(f"Scaffolded {len(sc['dispositions'])} finding dispositions -> {args.out} (replace all TODO_FILL fields before check-coverage)")
        return 0

    if args.cmd == "show":
        _show_json_report(
            args.input,
            top=args.top,
            severity=args.severity,
            category=args.category,
            section=args.section,
            show_all=args.show_all,
            kernel_regex=args.kernel,
            as_json=args.as_json,
            fields=args.fields,
        )
        return 0

    if args.cmd == "check-coverage":
        ok, errs, summary = check_coverage(
            args.manifest,
            args.response,
            headroom_path=args.headroom,
            prev_manifest_path=args.prev_manifest,
        )
        payload = {"kind": "coverage", "passed": ok, "summary": summary, "errors": errs}
        if args.out:
            _write_json_with_hint(args.out, payload)
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0 if ok else 1

    if args.cmd == "diff":
        if args.matrix:
            ok, rep = diff_matrix(args.matrix, max_regress_pct=args.max_regress_pct)
        else:
            before_p = args.before or args.base
            after_p = args.after or args.cand
            if not before_p or not after_p:
                ap.error("Provide `<before> <after>` (or `--base <before> --cand <after>`) or `--matrix LABEL=before.json:after.json ...`")
            ok, rep = diff_reports(
                before_p,
                after_p,
                max_regress_pct=args.max_regress_pct,
                before_rounds=args.before_rounds,
                after_rounds=args.after_rounds,
            )
        if args.out:
            _write_json_with_hint(args.out, rep)
        print(json.dumps(rep, indent=2, ensure_ascii=False))
        return 0 if ok else 1

    if args.cmd == "env-check":
        rep = env_check()
        print(json.dumps(rep, indent=2, ensure_ascii=False))
        return 0

    if args.cmd == "cost-fit":
        if args.nsys:
            rep = fit_cost_model_from_nsys(
                args.nsys,
                x_name=args.x_name,
                metric=args.metric,
                short_prompt_long_decode=args.short_prompt_long_decode,
                decode_pos=args.decode_pos,
            )
        else:
            if not args.csv or not args.x:
                ap.error("Provide `<runs.csv> --x <cols>` or `--nsys 4=d4k.json 16=d16k.json 64=d64k.json`")
            xs = [c.strip() for c in args.x.split(",") if c.strip()]
            rep = fit_cost_model(args.csv, args.y, xs)
        print(json.dumps(rep, indent=2, ensure_ascii=False))
        if rep.get("sweep_valid") is False and not args.allow_flat_sweep:
            return 1
        return 0

    if args.cmd == "recipes":
        if args.read:
            docs = read_full_recipes(args.read)
            if args.as_json:
                print(json.dumps({"kind": "recipe_docs", "count": len(docs), "recipes": docs}, indent=2, ensure_ascii=False))
            else:
                for doc in docs:
                    print(f"=== {doc['id']} ({doc['path']}) ===")
                    print(doc["content"])
                    print("")
            return 0
        all_r = load_recipe_index()
        if args.search:
            matched = search_recipes_bm25(
                all_r,
                args.search,
                op=args.op,
                bottleneck=args.bottleneck,
                backend=args.backend,
                verdict=args.verdict,
                source=args.source,
                top=args.top,
            )
        else:
            matched = query_recipes(
                all_r,
                op=args.op,
                bottleneck=args.bottleneck,
                backend=args.backend,
                verdict=args.verdict,
                source=args.source,
                query=args.query,
                top=args.top,
            )
        if args.as_json:
            print(json.dumps({"kind": "recipes", "total_corpus": len(all_r), "matched": len(matched), "recipes": matched}, indent=2, ensure_ascii=False))
        else:
            _print_recipes(matched, len(all_r))
        return 0

    if args.cmd == "headroom":
        rep = compute_headroom(
            args.nsys,
            ncu_path=args.ncu,
            reference_ms=args.reference_ms,
            bytes_per_round_gb=args.bytes_per_round,
            bw_gb_s=args.bw_gb_s,
            t0_us=args.t0_us,
            rounds=args.rounds,
            constraint_tax_pct=args.constraint_tax_pct,
        )
        if args.out:
            _write_json_with_hint(args.out, rep)
        _print_headroom(rep)
        return 0

    if args.cmd == "advise":
        rep = advise_report(
            args.input,
            backend=args.backend,
            framework=args.framework,
            top=args.top,
            headroom_path=args.headroom,
            ledger_path=args.ledger,
        )
        if args.out:
            _write_json_with_hint(args.out, rep)
        _print_advice(rep, full=args.full)
        return 0

    if args.cmd == "sass-verify":
        if args.list_methods:
            methods = list_sass_methods(args.signatures)
            print(json.dumps({"kind": "sass_methods", "count": len(methods), "methods": methods}, indent=2, ensure_ascii=False))
            return 0
        if args.binary is None or not args.expect:
            ap.error("Provide `<binary> --expect <method...>` (or `--list-methods`).")
        data = verify_sass_binary(
            args.binary,
            list(args.expect),
            kernel_regex=args.kernel,
            signatures_path=args.signatures,
        )
        if args.out:
            _write_json_with_hint(args.out, data)
        _print_sass_verify(data, full=args.full)
        return 0 if data["passed"] else 1

    if args.cmd == "sass-inspect":
        data = inspect_sass_binary(
            args.binary,
            kernel_regex=args.kernel,
            grep_regex=args.grep,
            context_lines=args.context,
            resources_only=args.resources_only,
        )
        if args.out:
            _write_json_with_hint(args.out, data)
        _print_sass_inspect(data, top=args.top, full=args.full)
        return 0

    if args.cmd == "kb-lint":
        data = lint_kb(
            args.skill_dir,
            load_recipe_index_fn=load_recipe_index,
            check_doc_counts=not args.no_doc_counts,
            check_portability=not args.no_portability,
        )
        if args.out:
            _write_json_with_hint(args.out, data)
        _print_kb_lint(data, full=args.full)
        return 0 if data["passed"] else 1

    if args.cmd == "route-sim":
        data = simulate_router_cache(
            trace_path=args.trace,
            demo=args.demo,
            phase=args.phase,
            slots=args.slots,
            fraction=args.fraction,
            experts=args.experts,
            split=args.split,
            decay=args.decay,
            decay_every=args.decay_every,
            hyst=args.hyst,
            swaps=args.swaps,
        )
        if args.out:
            _write_json_with_hint(args.out, data)
        if args.as_json:
            print(json.dumps(data, indent=2, ensure_ascii=False))
        else:
            _print_route_sim(data, full=args.full)
        return 0

    if args.cmd == "ledger":
        if args.ledger_cmd == "add":
            conds = [c.strip() for c in args.conditions.split(",") if c.strip()]
            data = ledger_add(
                args.file,
                hypothesis_id=args.hypothesis_id,
                category=args.category,
                verdict=args.verdict,
                summary=args.summary,
                revisit_when=args.revisit_when,
                recipe_id=args.recipe_id,
                metrics=args.metrics,
                conditions=conds,
                commit_sha=args.commit_sha,
            )
            print(json.dumps(data, indent=2, ensure_ascii=False))
            return 0
        if args.ledger_cmd == "list":
            data = ledger_list(
                args.file,
                category=args.category,
                verdict=args.verdict,
                condition=args.condition,
                include_history=args.history,
            )
            print(json.dumps(data, indent=2, ensure_ascii=False))
            return 0
        if args.ledger_cmd == "check":
            data = ledger_check(
                args.file,
                query=args.query,
                recipe_ids=list(args.recipe_id or []),
                category=args.category,
            )
            print(json.dumps(data, indent=2, ensure_ascii=False))
            return 0

    if args.cmd == "ablate":
        parsed_variants: list[tuple[str, str]] = []
        for raw_v in args.variant:
            if "=" not in raw_v:
                ap.error(f"Invalid `--variant` `{raw_v}`; expected `method_name=<command>`")
            vname, vcmd = raw_v.split("=", 1)
            parsed_variants.append((vname.strip(), vcmd.strip()))
        data = run_ablation(
            args.champion,
            parsed_variants,
            warmup=args.warmup,
            iters=args.iters,
            noise_pct=args.noise_pct,
            clocks_mhz=args.clocks,
            metric_regex=args.metric_regex,
            timeout_secs=args.timeout,
            use_gpu_lock=not args.no_gpu_lock,
            gpu_idx=args.gpu,
        )
        if args.out:
            _write_json_with_hint(args.out, data)
        _print_ablate(data, full=args.full)
        if args.strict and not data["all_helped"]:
            return 1
        return 0

    if args.cmd == "proof-packet":
        if args.validate is not None:
            rep = validate_proof_packet(args.validate, strict=args.strict, check_paths=not args.no_path_check)
            print(json.dumps(rep, indent=2, ensure_ascii=False))
            return 0 if rep["passed"] else 1
        data = build_proof_packet(
            workload=args.workload,
            claim=args.claim,
            nsys_path=args.nsys,
            ncu_path=args.ncu,
            headroom_path=args.headroom,
            audit_path=args.audit,
            faial_path=args.faial,
            sanitize_path=args.sanitize,
            ptxas_path=args.ptxas,
            sass_verify_path=args.sass_verify,
            diff_path=args.diff,
            coverage_path=args.coverage,
            parity_passed=args.parity_passed,
            parity_note=args.parity_note,
        )
        if args.out:
            _write_json_with_hint(args.out, data)
        _print_proof_packet(data, full=args.full)
        if args.strict and not data["passed"]:
            return 1
        return 0

    return 1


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

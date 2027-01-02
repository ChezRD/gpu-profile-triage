"""CUDA profiling, binary/SASS audit, Faial, ptxas, sync, sanitize, hygiene, and Docker CLI handlers."""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

from ..audit_tool import audit_binary_and_sources
from ..capture import capture_ncu_batch, capture_nsys
from ..cli_format import (
    _print_audit_summary,
    _print_docker_report,
    _print_faial,
    _print_hygiene,
    _print_ncu_summary,
    _print_nsys_summary,
    _print_ptxas_matrix,
    _print_sanitize,
    _print_sass_inspect,
    _print_sass_stalls,
    _print_sass_verify,
    _print_sync_check,
)
from ..docker_tool import (
    _resolve_targets,
    build_docker_image,
    docker_status,
    ensure_docker_image,
    prune_docker_resources,
    stop_docker_containers,
    warm_docker_containers,
)
from ..env_check import env_check
from ..faial_tool import run_faial
from ..hygiene_tool import run_hygiene
from ..ncu_analyzer import analyze_ncu, analyze_sass_stalls, capture_ncu
from ..nsys_analyzer import analyze_nsys
from ..parsing import _load_json_report
from ..ptxas_tool import run_ptxas_matrix
from ..sanitize_tool import run_sanitize
from ..sass_verify import inspect_sass_binary, list_sass_methods, verify_sass_binary
from ..sync_tool import run_sync_check
from .common import _csv, _emit, _print_json, _strip_cmd_sep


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
    from ..file_routing import UnsupportedFileExtensionError, classify_source
    try:
        route = classify_source(args.target)
    except UnsupportedFileExtensionError:
        route = None
    if route is not None and route.language == "opencl":
        from ..xe_faial import run_xe_faial
        data = run_xe_faial(
            args.target,
            arch=("auto" if str(args.arch).startswith("sm_") else args.arch),
            mode=args.mode,
            local_size=args.block_dim,
            grid_dim=args.grid_dim,
            kernel=args.kernel,
            include_dirs=args.include_dir,
            defines=args.define,
            params=args.param,
            strict_cost=args.strict_cost,
            ua_overfetch_ratio=args.ua_overfetch_ratio,
            timeout_secs=args.timeout,
            z3_timeout_ms=args.z3_timeout_ms,
            auto_build=(False if args.no_auto_build else None),
            reuse_mode=args.docker_reuse,
            jobs=args.jobs,
            fail_fast=(True if args.fail_fast else None),
            json_out=args.out,
        )
        _emit(data, None, _print_faial, full=args.full)
        if not data["passed"]:
            return 1
        if int(data.get("cost_warning_count") or 0) > 0 and not args.allow_cost_warnings:
            return 2
        return 0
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
    from ..file_routing import UnsupportedFileExtensionError, classify_source
    try:
        route = classify_source(args.source)
    except UnsupportedFileExtensionError:
        route = None
    if route is not None and route.language in ("opencl", "spirv"):
        from ..sync_tool_parts.opencl_frontend import run_xe_sync_check
        from .xe_cmds import _print_xe_sync_check
        data = run_xe_sync_check(
            args.source,
            include_dirs=args.include_dir,
            defines=args.define,
            kernel_regex=args.kernel,
            strict_subgroup=args.strict_warp,
            timeout_secs=args.timeout,
            json_out=args.out,
        )
        return _emit(data, None, _print_xe_sync_check, full=args.full, rc=(0 if data["passed"] else 1))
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


def _cmd_env_check(_args: Any, _ap: Any) -> int:
    _print_json(env_check())
    return 0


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

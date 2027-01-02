"""Codegen, bundle build/verify/autotune/requant, and codegen self-gate CLI handlers."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

from ..cli_format import (
    _print_codegen,
    _print_codegen_catalog,
    _print_codegen_lint,
    _print_codegen_perf_gate,
)
from ..codegen_policy import build_codegen_catalog
from ..codegen_self_gates import lint_codegen_skill
from ..codegen_tool import run_codegen
from .common import _csv, _emit

_GPU_DIAG_SCRIPT = Path(__file__).resolve().parents[2] / "gpu_diag.py"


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
                _GPU_DIAG_SCRIPT,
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

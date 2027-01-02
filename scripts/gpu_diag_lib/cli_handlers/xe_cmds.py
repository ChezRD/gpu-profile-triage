"""Intel Xe profiling, ISA audit/verify, ocloc matrix, predictor, and sanitize CLI handlers."""
from __future__ import annotations

from typing import Any

from ..intel_cpu_isa import xe_cpu_audit, xe_cpu_isa_verify
from ..intel_cpu_matrix import run_intel_cpu_matrix
from ..sync_tool_parts.opencl_frontend import run_xe_sync_check
from ..xe_caps import get_xe_arch_caps, predict_xe_matrix, resolve_xe_rungs
from ..xe_faial import run_xe_faial
from ..xe_gtpin import run_cliloader_trace, run_xe_gtpin
from ..xe_isa_audit import xe_audit, xe_isa_inspect, xe_isa_verify, xe_ocloc_matrix, xe_sanitize
from ..xe_profiler import xe_env_check, xe_hotspots, xe_trace
from .common import _emit, _strip_cmd_sep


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
    if args.profiler == "cliloader":
        res = run_cliloader_trace(
            _strip_cmd_sep(args.cmd_argv),
            timeout_secs=args.timeout,
            json_out=args.json_out,
        )
        return _emit(res, None, _print_xe_trace, as_json=args.as_json, full=args.full, rc=(0 if res["returncode"] == 0 else 1))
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
    res = xe_sanitize(
        _strip_cmd_sep(args.cmd_argv),
        backend=args.backend,
        timeout_secs=args.timeout,
        prefer_docker=bool(getattr(args, "prefer_docker", False)),
        json_out=args.json_out,
    )
    return _emit(res, None, _print_xe_sanitize, as_json=args.as_json, full=args.full, rc=(0 if res["passed"] else 1))


def _print_xe_faial(d: dict[str, Any], full: bool = False) -> None:
    st = "PASS" if d.get("passed") else "FAIL"
    print(
        f"Intel Xe Faial ({d.get('profile')}/{d.get('arch')}, warp={d.get('warp_size')}, banks={d.get('bank_count')}): "
        f"{st} | cost_warnings={d.get('cost_warning_count', 0)} | kernels={len(d.get('kernels_analyzed') or [])}"
    )
    for f in (d.get("failures") or [])[: (20 if full else 8)]:
        print(f"  [FAIL] {f}")
    for w in (d.get("cost_warnings") or [])[: (20 if full else 8)]:
        print(f"  [COST_WARN] {w}")


def _cmd_xe_faial(args: Any, _ap: Any) -> int:
    res = run_xe_faial(
        args.target,
        arch=args.arch,
        mode=args.mode,
        local_size=args.local_size,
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
        json_out=args.json_out,
    )
    rc = 0 if res.get("passed") else 1
    if rc == 0 and int(res.get("cost_warning_count") or 0) > 0 and not args.allow_cost_warnings:
        rc = 2
    return _emit(res, None, _print_xe_faial, as_json=args.as_json, full=args.full, rc=rc)


def _print_xe_sync_check(d: dict[str, Any], full: bool = False) -> None:
    st = "PASS" if d.get("passed") else "FAIL"
    print(
        f"Intel Xe Sync Check ({d.get('toolchain')}): {st} | kernels={len(d.get('kernels_analyzed') or [])} | "
        f"wg_div={len(d.get('cta_barrier_divergence') or [])} | split_mismatch={len(d.get('split_barrier_mismatches') or [])} | "
        f"sg_div={len(d.get('subgroup_divergence') or [])} | spirv_val={d.get('spirv_val_ok')}"
    )
    for key in ("cta_barrier_divergence", "split_barrier_mismatches", "subgroup_divergence"):
        for item in (d.get(key) or [])[: (20 if full else 6)]:
            print(f"  [{item.get('code')}] {item.get('kernel')}@{item.get('block')}: {item.get('detail')}")
    for e in (d.get("errors") or [])[:6]:
        print(f"  [ERROR] {e}")


def _cmd_xe_sync_check(args: Any, _ap: Any) -> int:
    res = run_xe_sync_check(
        args.target,
        include_dirs=args.include_dir,
        defines=args.define,
        cl_std=args.cl_std,
        kernel_regex=args.kernel,
        strict_subgroup=args.strict_subgroup,
        timeout_secs=args.timeout,
        prefer_docker=args.prefer_docker,
        json_out=args.json_out,
    )
    return _emit(res, None, _print_xe_sync_check, as_json=args.as_json, full=args.full, rc=(0 if res.get("passed") else 1))


def _print_xe_cpu_matrix(d: dict[str, Any], full: bool = False) -> None:
    st = "PASS" if d.get("passed") else "FAIL"
    rungs = d.get("rungs") or []
    print(f"OpenCL CPU Matrix (Intel/AMD x86_64): {st} | rungs={len(rungs)} | source={d.get('source')}")
    for r in rungs:
        rst = "PASS" if r.get("passed") else "FAIL"
        ks = r.get("kernels") or []
        top_k = ks[0] if ks else {}
        mca = (top_k.get("mca") or {}) if isinstance(top_k, dict) else {}
        pipe_bits = r.get("native_exec_pipe_bits") or 0
        dp_tag = ""
        if r.get("double_pumped_avx512"):
            dp_tag = " [2x256b-DP]"
        elif r.get("double_pumped_avx2"):
            dp_tag = " [2x128b-DP]"
        print(
            f"  {r.get('arch', ''):13s} ({r.get('vendor', 'x86'):5s}/{r.get('llvm_mca_mcpu', ''):14s} pipe={pipe_bits}b{dp_tag}) {rst:4s} | "
            f"{r.get('compile_ms', 0):6.1f} ms | kernels={len(ks)} | "
            f"vec={top_k.get('max_vec_bits', 0)}b ({top_k.get('vec_ratio_pct', 0)}%) | "
            f"stack={top_k.get('stack_frame_bytes', 0)}B spills={top_k.get('stack_spill_ops', 0)} | "
            f"IPC={mca.get('ipc')}"
        )
        for f in (r.get("failures") or [])[: (10 if full else 4)]:
            print(f"    [FAIL] {f}")


def _cmd_xe_cpu_matrix(args: Any, _ap: Any) -> int:
    res = run_intel_cpu_matrix(
        args.target,
        archs=args.archs,
        build_opts=args.opt,
        compiler=getattr(args, "compiler", "auto"),
        run_mca=not args.no_mca,
        max_stack_bytes=args.max_stack_bytes,
        forbid_scalar_fallback=args.forbid_scalar_fallback,
        timeout_secs=args.timeout,
        prefer_docker=args.prefer_docker,
        jobs=args.jobs,
        json_out=args.json_out,
    )
    return _emit(res, None, _print_xe_cpu_matrix, as_json=args.as_json, full=args.full, rc=(0 if res.get("passed") else 1))


def _print_xe_cpu_audit(d: dict[str, Any], full: bool = False) -> None:
    s = d.get("summary") or {}
    st = ("PASS (WARNINGS)" if d.get("has_warnings") else "PASS") if d.get("passed") else "FAIL"
    print(
        f"CPU SIMD/OpenCL ISA Audit ({d.get('arch')}): {st} | kernels={s.get('kernel_count', 0)} | "
        f"spills={s.get('spill_kernels', 0)} | scalar_fb={s.get('scalar_fallback_kernels', 0)} | "
        f"gathers={s.get('gather_kernels', 0)} | div_storm={s.get('div_storm_kernels', 0)} | "
        f"dp_avx512={s.get('double_pumped_avx512_kernels', 0)} | bmi2_mcode={s.get('bmi2_microcode_kernels', 0)} | "
        f"libm={s.get('scalar_libm_kernels', 0)} | vnni_miss={s.get('vnni_missed_kernels', 0)}"
    )
    for sp in (d.get("spills") or [])[: (20 if full else 8)]:
        print(f"  [SPILL] {sp['kernel']}: spill_ops={sp['stack_spill_ops']} frame={sp['stack_frame_bytes']}B")
    for sw in (d.get("scalar_fallback_warnings") or [])[: (20 if full else 6)]:
        print(f"  [SCALAR_FB] {sw['kernel']}: scalar_fp={sw['scalar_fp_ratio_pct']}% max_vec={sw['max_vec_bits']}b")
    for dp in (d.get("double_pumped_avx512_warnings") or [])[: (20 if full else 6)]:
        print(
            f"  [DP_AVX512] {dp['kernel']}: zmm_ops={dp.get('zmm_ops', 0)} cross_lane={dp.get('zmm_cross_lane_ops', 0)} "
            f"hi16={dp.get('uses_zmm_hi16', False)} vnni={dp.get('vnni_ops', 0)} — {dp.get('advice', '')}"
        )
    for bm in (d.get("bmi2_microcode_warnings") or [])[: (20 if full else 6)]:
        print(f"  [BMI2_MCODE] {bm['kernel']}: pdep/pext={bm.get('bmi2_pdep_pext_ops', 0)} on {bm.get('arch')} — {bm.get('advice', '')}")
    for lm in (d.get("scalar_libm_warnings") or [])[: (20 if full else 6)]:
        print(f"  [SCALAR_LIBM] {lm['kernel']}: libm_calls={lm.get('scalar_libm_calls', 0)} — {lm.get('advice', '')}")
    for vm in (d.get("vnni_missed_warnings") or [])[: (20 if full else 6)]:
        print(f"  [VNNI_MISS] {vm['kernel']}: widen_ops={vm.get('s8_widen_dot_ops', 0)} vnni=0 — {vm.get('advice', '')}")


def _cmd_xe_cpu_audit(args: Any, _ap: Any) -> int:
    res = xe_cpu_audit(
        args.target,
        arch=args.arch,
        kernel_regex=args.kernel,
        build_opts=args.opt,
        compiler=getattr(args, "compiler", "auto"),
        prefer_docker=args.prefer_docker,
        json_out=args.json_out,
    )
    rc = 0 if res.get("passed") else 1
    if rc == 0 and res.get("has_warnings"):
        rc = 2
    return _emit(res, None, _print_xe_cpu_audit, as_json=args.as_json, full=args.full, rc=rc)


def _print_xe_cpu_isa_verify(d: dict[str, Any], full: bool = False) -> None:
    st = "PASS" if d.get("passed") else "FAIL"
    print(f"Intel/AMD CPU ISA Verify ({d.get('arch')}): {st} | checked={d.get('kernels_checked', 0)} | expect={','.join(d.get('expect') or ())}")
    for f in (d.get("failures") or [])[: (20 if full else 8)]:
        print(f"  [FAIL] {f.get('kernel')} ({f.get('rule')}): actual={f.get('actual')} expected={f.get('expected')} — {f.get('advice', f.get('detail', ''))}")


def _cmd_xe_cpu_isa_verify(args: Any, _ap: Any) -> int:
    res = xe_cpu_isa_verify(
        args.target,
        expect=args.expect,
        arch=args.arch,
        kernel_regex=args.kernel,
        build_opts=args.opt,
        compiler=getattr(args, "compiler", "auto"),
        prefer_docker=args.prefer_docker,
        json_out=args.json_out,
    )
    return _emit(res, None, _print_xe_cpu_isa_verify, as_json=args.as_json, full=args.full, rc=(0 if res.get("passed") else 1))


def _print_xe_gtpin(d: dict[str, Any], full: bool = False) -> None:
    st = "PASS" if d.get("passed") else "FAIL"
    print(f"Intel Xe GTPin ({d.get('tool')}, {d.get('toolchain')}): {st} | kernels={len(d.get('kernels') or [])} | warnings={len(d.get('warnings') or [])}")
    for k in (d.get("kernels") or [])[: (20 if full else 8)]:
        print(f"  {k.get('kernel', ''):40s} SIMD={k.get('simd')} eff={k.get('simd_efficiency_pct')}%")
    for w in (d.get("warnings") or [])[: (20 if full else 8)]:
        print(f"  [{w.get('code')}] {w.get('kernel')}: eff={w.get('simd_efficiency_pct')}% < {w.get('threshold_pct')}% — {w.get('advice')}")


def _cmd_xe_gtpin(args: Any, _ap: Any) -> int:
    res = run_xe_gtpin(
        _strip_cmd_sep(args.cmd_argv),
        tool=args.tool,
        kernel_regex=args.kernel,
        clocks_mhz=args.clocks,
        timeout_secs=args.timeout,
        prefer_docker=args.prefer_docker,
        json_out=args.json_out,
    )
    return _emit(res, None, _print_xe_gtpin, as_json=args.as_json, full=args.full, rc=(0 if res.get("passed") else 1))

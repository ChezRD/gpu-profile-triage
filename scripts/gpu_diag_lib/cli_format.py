"""Compact default CLI formatters and `show` JSON renderer (facade over `cli_format_parts/`)."""
from __future__ import annotations

import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .cli_format_parts.audit_format import _print_audit_summary
from .cli_format_parts.common import _MUFU_OFFLOAD_FIXES, _fmt_pct, _kname, _print_kb_guidance, _print_more
from .cli_format_parts.triage_format import (
    _print_ablate,
    _print_advice,
    _print_headroom,
    _print_manifest,
    _print_ncu_summary,
    _print_nsys_summary,
    _print_proof_packet,
    _print_recipes,
    _print_route_sim,
    _print_sass_stalls,
    _print_triage,
)
from .cli_format_parts.verify_and_codegen_format import (
    _print_codegen,
    _print_codegen_catalog,
    _print_codegen_lint,
    _print_codegen_perf_gate,
    _print_docker_report,
    _print_faial,
    _print_hygiene,
    _print_kb_lint,
    _print_kb_reindex,
    _print_ptxas_matrix,
    _print_sanitize,
    _print_sass_inspect,
    _print_sass_verify,
    _print_sync_check,
)
from .parsing import _load_json_report


def _project_dot_fields(data: dict[str, Any], fields_csv: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for raw_f in fields_csv.split(","):
        f = raw_f.strip()
        if not f:
            continue
        cur: Any = data
        ok = True
        for part in f.split("."):
            if isinstance(cur, dict) and part in cur:
                cur = cur[part]
            elif isinstance(cur, list) and part.isdigit() and int(part) < len(cur):
                cur = cur[int(part)]
            else:
                ok = False
                break
        out[f] = cur if ok else None
    return out


_SIMPLE_SHOW_PRINTERS: dict[str, Callable[[dict[str, Any], bool], None]] = {
    "advice": _print_advice,
    "codegen": _print_codegen,
    "codegen_catalog": _print_codegen_catalog,
    "headroom": _print_headroom,
    "faial": _print_faial,
    "sanitize": _print_sanitize,
    "hygiene": _print_hygiene,
    "sync_check": _print_sync_check,
    "triage": _print_triage,
    "sass_verify": _print_sass_verify,
    "kb_lint": _print_kb_lint,
    "codegen_lint": _print_codegen_lint,
    "codegen_perf_gate": _print_codegen_perf_gate,
    "route_sim": _print_route_sim,
    "ablate": _print_ablate,
    "proof_packet": _print_proof_packet,
    **{f"docker_{k}": _print_docker_report for k in ("status", "build", "ensure", "warm", "down", "prune")},
}


def _print_xe_env_check(data: dict[str, Any], expand_all: bool) -> None:
    g = data.get("gpu") or {}
    clk = g.get("clocks_mhz") or {}
    up = (g.get("pcie") or {}).get("upstream") or {}
    print(
        f"Intel Xe Env: {g.get('name', '?')} ({g.get('device_id', '?')}) | drv={g.get('driver', '?')} | "
        f"XC={g.get('xe_cores', '?')} | BAR2={g.get('bar2_gib', '?')} GiB | "
        f"PCIe={up.get('current_speed', '?')} x{up.get('current_width', '?')} | "
        f"clocks={clk.get('cur', '?')}/{clk.get('max', '?')} MHz (RP0={clk.get('RP0', '?')})"
    )
    if g.get("throttle_reasons"):
        print(f"  Throttle: {g['throttle_reasons']}")
    if g.get("engine_watchdog"):
        print(f"  Watchdog: {g['engine_watchdog']}")
    for w in (data.get("warnings") or []):
        print(f"  [WARN] {w}")
    if expand_all:
        print(f"  Toolchain: {data.get('toolchain')}")


def _print_xe_ocloc_matrix(data: dict[str, Any], expand_all: bool) -> None:
    st = "PASS" if data.get("passed") else "FAIL"
    sm = data.get("summary") or {}
    print(
        f"Intel Xe OCLOC Matrix: {st} | target={data.get('target')} | "
        f"rungs={sm.get('passed_rungs', 0)}/{sm.get('rungs', len(data.get('archs') or []))} | "
        f"max_grf={sm.get('max_grf_seen', 0)} | worst_occ={sm.get('worst_occ_pct', 0.0):.1f}%"
    )
    for a in (data.get("archs") or []):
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
        if expand_all:
            for k in (a.get("kernels") or []):
                print(
                    f"    - {k['display_name']}: SIMD{k['simd']} GRF={k['grf']} ({k['eu_thread_count']}/{k['max_threads_per_xve']}t/XVE, "
                    f"occ={k['occ_pct']:.1f}% [{k['limiting_factor']}]) SLM={k['slm_bytes']}B "
                    f"spill={k['spill_mem_bytes']}B/{k['asm_spill_ops']}op priv={k['private_mem_bytes']}B "
                    f"ind={k['indirect_grf_ops']} dpas={k['dpas']} dp4a={k['dp4a']}"
                )
    for dv in (sm.get("divergence") or []):
        print(f"  [DIVERGENCE] {dv}")


def _print_xe_predict(data: dict[str, Any]) -> None:
    st = "PASS" if data.get("passed") else "WARN/FAIL"
    inp = data.get("inputs") or {}
    print(
        f"Intel Xe Codegen Predictor: {st} | live={inp.get('live_bytes_per_lane')}B/lane SIMD{inp.get('simd_size')} "
        f"SLM={inp.get('slm_bytes')}B WG={inp.get('wg_threads')} large_grf={inp.get('allow_large_grf')}"
    )
    for a in (data.get("archs") or []):
        blk = f" [{','.join(a['blockers'])}]" if a.get("blockers") else ""
        print(
            f"  {a['arch']:8s} ({a['family']:12s} {a['grf_bytes']}B xmx={a['xmx_lanes']:2d} vrt={int(a['has_vrt'])}) | "
            f"{a['verdict']:15s} | need={a['needed_grfs']:3d}g -> tier={a['selected_grf_tier']:3d}g "
            f"({a['threads_per_xve']:2d}/{a['max_threads_per_xve']:2d}t/XVE, occ={a['occ_pct']:5.1f}% [{a['limiting_factor']}]) | "
            f"pred_spill={a['predicted_spill_bytes']}B{blk}"
        )
    for h in (data.get("hints") or []):
        print(f"  [HINT] {h}")


def _show_json_report(
    path: Path,
    top: int = 25,
    severity: str | None = None,
    category: str | None = None,
    section: str | None = None,
    show_all: bool = False,
    kernel_regex: str | None = None,
    as_json: bool = False,
    fields: str | None = None,
) -> None:
    data = _load_json_report(path)
    if as_json or fields:
        print(json.dumps(_project_dot_fields(data, fields) if fields else data, indent=2, ensure_ascii=False, allow_nan=False))
        return
    kind = data.get("kind") or ("manifest" if ("findings" in data and "manifest_sha256" in data) else None)
    expand_all = show_all or (section is not None and section.strip().lower() == "all")
    eff_top = 10_000 if expand_all else top
    if kind in ("nsys", "xe_trace"):
        _print_nsys_summary(data, top=eff_top, full=expand_all)
        if expand_all:
            for key, hdr in (("memcpy_summary", "Memcpy Summary"), ("runtime_sync_apis", "Runtime Sync/API Summary")):
                if data.get(key):
                    print(f"\n{hdr}:")
                    for row in data[key]:
                        print(f"  {row}")
    elif kind in ("ncu", "xe_hotspots"):
        _print_ncu_summary(data, top=eff_top, show_all=expand_all, kernel_regex=kernel_regex)
    elif kind in ("sass_stalls", "sass_conflicts"):
        _print_sass_stalls(data, top=(20 if expand_all else min(top, 10)), full=expand_all, kernel_regex=kernel_regex)
    elif kind == "manifest":
        sevs = {s.strip().upper() for s in severity.split(",") if s.strip()} if severity else None
        _print_manifest(data, top=(None if expand_all else top), severities=sevs, category_substr=category, full=expand_all)
    elif kind in ("audit", "xe_audit"):
        _print_audit_summary(data, top=eff_top, full=expand_all, kernel_regex=kernel_regex)
    elif kind == "ptxas_matrix":
        _print_ptxas_matrix(data, full=expand_all, kernel_regex=kernel_regex)
    elif kind == "sass_inspect":
        _print_sass_inspect(data, top=eff_top, full=expand_all)
    elif kind == "xe_env_check":
        _print_xe_env_check(data, expand_all)
    elif kind == "xe_ocloc_matrix":
        _print_xe_ocloc_matrix(data, expand_all)
    elif kind == "xe_predict":
        _print_xe_predict(data)
    elif kind in _SIMPLE_SHOW_PRINTERS:
        _SIMPLE_SHOW_PRINTERS[kind](data, expand_all)
    else:
        print(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False))


def _write_json_with_hint(out_path: Path, data: dict[str, Any]) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    kind = data.get("kind", "json")
    print(f"[gpu_diag] Wrote {out_path} (kind={kind}). Inspect via: python3 gpu_diag.py show {out_path}", file=sys.stderr)


__all__ = [
    "_MUFU_OFFLOAD_FIXES",
    "_SIMPLE_SHOW_PRINTERS",
    "_fmt_pct",
    "_kname",
    "_print_ablate",
    "_print_advice",
    "_print_audit_summary",
    "_print_codegen",
    "_print_codegen_catalog",
    "_print_codegen_lint",
    "_print_codegen_perf_gate",
    "_print_docker_report",
    "_print_faial",
    "_print_headroom",
    "_print_hygiene",
    "_print_kb_guidance",
    "_print_kb_lint",
    "_print_kb_reindex",
    "_print_manifest",
    "_print_more",
    "_print_ncu_summary",
    "_print_nsys_summary",
    "_print_proof_packet",
    "_print_ptxas_matrix",
    "_print_recipes",
    "_print_route_sim",
    "_print_sanitize",
    "_print_sass_inspect",
    "_print_sass_stalls",
    "_print_sass_verify",
    "_print_sync_check",
    "_print_triage",
    "_project_dot_fields",
    "_show_json_report",
    "_write_json_with_hint",
]

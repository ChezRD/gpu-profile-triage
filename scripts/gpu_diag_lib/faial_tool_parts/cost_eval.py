"""Faial Cost (`bc`/`ua`) evaluation, hardware sub-warp refinement, and global coalescing analysis."""
from __future__ import annotations

import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ..faial_ast import (
    _FAIAL_COST_UNDEF_VAR_RE,
    _FAIAL_COST_UNKNOWN_CALL_RE,
    _FAIAL_COST_UNKNOWN_READ_RE,
    _FAIAL_WARN_RE,
    _summarize_faial_error,
)
from . import build_unbound_dim_params_hint


def evaluate_cost_mode(
    *,
    m: str,
    target: Path,
    work_dir: Path,
    json_path: Path | None,
    ast_meta: dict[str, Any] | None,
    bin_name: str,
    tool_args: list[str],
    exec_env: dict[str, str],
    block_dim: str | int,
    eff_block_dim: str,
    kernel: str | None,
    strict_cost: bool,
    ua_overfetch_ratio: float,
    patched_faial: bool,
    timeout_secs: int,
    rc: int,
    timed_out: bool,
    elapsed_ms: int,
    combined: str,
    parsed_kernels: list[dict[str, Any]],
    fatals: list[str],
    raw_warns: list[str],
    cost_results: dict[str, Any],
    failures: list[str],
    cost_warnings: list[str],
    all_warnings: list[str],
    all_notes: list[str],
    kernels_analyzed: list[str],
    _exec_faial_bin: Callable[..., Any],
    _keep_only_bases: Callable[..., Any],
    _lookup_kmeta: Callable[..., Any],
    _run_cost_helper: Callable[..., Any],
) -> None:
    k_params = set((ast_meta or {}).get("kernel_params") or [])
    k_widths_tbl = (ast_meta or {}).get("kernel_mem_widths") or {}
    k_costs: list[dict[str, Any]] = []
    k_errs: list[str] = []
    for k in parsed_kernels:
        kn = str(k.get("kernel_name") or k.get("name") or "")
        if kn and kn not in kernels_analyzed:
            kernels_analyzed.append(kn)
        if k.get("error"):
            k_errs.append(f"{kn}: {k['error']}")
            k_costs.append({"kernel": kn, "error": str(k["error"])})
            continue
        tc_raw = str(k.get("total_cost") if k.get("total_cost") is not None else "").strip()
        tc_int: int | None = int(tc_raw) if re.fullmatch(r"\d+", tc_raw) else None
        k_costs.append({
            "kernel": kn,
            "total_cost": tc_raw,
            "numeric_cost": tc_int,
            "exact_index": int(k.get("exact_index") or 0),
            "approximate_index": int(k.get("approximate_index") or 0),
            "total_index": int(k.get("total_index") or 0),
            "total_loop": int(k.get("total_loop") or 0),
            "accesses": list(k.get("accesses") or []),
        })

    empty_kernels = (len(k_costs) == 0)
    base_clean = (not timed_out and rc == 0 and not fatals and not empty_kernels and not k_errs)
    cost_notes: list[str] = []

    # Hardware sub-warp bank-conflict refinement for 16B (uint4, 4 quarter-warps of 8 threads)
    # and 8B (uint2, 2 half-warps of 16 threads) SMEM arrays.
    # Our patched Docker `faial-cost` models 8B/16B SMEM natively in half/quarter-warps on the
    # primary pass (re-running `--warp-size 8/16` on top would double-divide!). Only record
    # hardware_warp_size metadata there, while preserving `--warp-size` fallback for unpatched
    # host `faial-cost` and raw-buffer `reinterpret_cast<uint4*>` (`wide_ptr_cast_bytes`).
    if m == "bc" and base_clean:
        native_subwarp = patched_faial
        need_ws: dict[int, list[dict[str, Any]]] = {}
        mixed_probe: list[tuple[int, dict[str, Any]]] = []
        for kc in k_costs:
            if kc.get("error"):
                continue
            km = _lookup_kmeta(k_widths_tbl, kc["kernel"]) or {}
            sbytes = km.get("smem_bytes") or []
            wcasts = km.get("wide_ptr_cast_bytes") or []
            narrow_cast = bool(km.get("has_narrow_ptr_cast"))
            if native_subwarp:
                if sbytes == [16] and not narrow_cast:
                    kc["hardware_warp_size"] = 8
                    continue
                if sbytes == [8] and not narrow_cast:
                    kc["hardware_warp_size"] = 16
                    continue
            has_nz = (kc.get("numeric_cost") is not None and kc["numeric_cost"] > 0) or (
                kc.get("numeric_cost") is None and bool(kc.get("total_cost"))
            )
            if not has_nz:
                continue
            if not native_subwarp and sbytes == [16] and not narrow_cast:
                need_ws.setdefault(8, []).append(kc)
            elif not native_subwarp and sbytes == [8] and not narrow_cast:
                need_ws.setdefault(16, []).append(kc)
            elif (not native_subwarp) and (16 in sbytes or 8 in sbytes) and (len(sbytes) > 1 or narrow_cast):
                ws_p = 8 if 16 in sbytes else 16
                mixed_probe.append((ws_p, kc))
            elif (not native_subwarp) and sbytes and (16 in wcasts or 8 in wcasts):
                ws_p = 8 if 16 in wcasts else 16
                mixed_probe.append((ws_p, kc))

        ws_cache: dict[int, dict[str, dict[str, Any]]] = {}
        for ws_val, kc_list in need_ws.items():
            sub_map = _run_cost_helper("bc", ["--warp-size", str(ws_val)], exec_env, eff_block_dim_in=eff_block_dim)
            ws_cache[ws_val] = sub_map
            for kc in kc_list:
                hk = sub_map.get(kc["kernel"])
                if not hk or hk.get("error"):
                    continue
                new_raw = str(hk.get("total_cost") if hk.get("total_cost") is not None else "").strip()
                new_int = int(new_raw) if re.fullmatch(r"\d+", new_raw) else None
                raw_32 = kc["total_cost"]
                kc["raw_ws32_cost"] = raw_32
                kc["hardware_warp_size"] = ws_val
                kc["total_cost"] = new_raw
                kc["numeric_cost"] = new_int
                width_lbl = "16B (uint4/float4)" if ws_val == 8 else "8B (uint2/double)"
                wf_lbl = "quarter-warp (--warp-size 8)" if ws_val == 8 else "half-warp (--warp-size 16)"
                note_v = (
                    f"COST[bc] {kc['kernel']} uses pure {width_lbl} SMEM: evaluated at hardware "
                    f"{wf_lbl} -> cost={new_raw} (vs 32-thread 4B artifact {raw_32})."
                )
                cost_notes.append(note_v)
                if note_v not in all_notes:
                    all_notes.append(note_v)

        for ws_p, kc in mixed_probe:
            if ws_p not in ws_cache:
                ws_cache[ws_p] = _run_cost_helper("bc", ["--warp-size", str(ws_p)], exec_env, eff_block_dim_in=eff_block_dim)
            hk = ws_cache[ws_p].get(kc["kernel"])
            if hk and not hk.get("error"):
                p_raw = str(hk.get("total_cost") if hk.get("total_cost") is not None else "").strip()
                kc["subwarp_probe_cost"] = p_raw
                if p_raw == "0":
                    note_m = (
                        f"COST[bc] {kc['kernel']} mixes 16B/8B and <=4B SMEM: --warp-size {ws_p} gives 0 "
                        f"(ws=32 cost={kc['total_cost']} may be a 16B/8B quarter-warp artifact or a 2-way 4B conflict) -> "
                        "verify exact bank conflicts via `ncu` (`sass-conflicts`)."
                    )
                    cost_notes.append(note_m)
                    if note_m not in all_notes:
                        all_notes.append(note_m)

    # Classify `faial-cost` warnings BEFORE evaluating exact vs approx-only nonzero cost so that
    # unmodeled data-dependent reads/intrinsics (`unknown read`, `unknown function call: __popc`,
    # `@AccessState*`, local loop vars) are cleanly accounted for (`nonparam_warn_count`) and
    # downgraded to `[NOTE]` on a clean run (never falsely billed as proven exact BC=31).
    warns: list[str] = []
    nonparam_vars: list[str] = []
    nonparam_warn_count = 0
    param_undef_vars: list[str] = []
    for w in raw_warns:
        mur = _FAIAL_COST_UNKNOWN_READ_RE.search(w)
        if mur and base_clean:
            rv = f"$read_{mur.group(1)}"
            if rv not in nonparam_vars:
                nonparam_vars.append(rv)
            nonparam_warn_count += 1
            continue
        muc = _FAIAL_COST_UNKNOWN_CALL_RE.search(w)
        if muc and base_clean:
            cv = f"{muc.group(1)}()"
            if cv not in nonparam_vars:
                nonparam_vars.append(cv)
            nonparam_warn_count += 1
            continue
        muv = _FAIAL_COST_UNDEF_VAR_RE.search(w)
        if muv and base_clean:
            uv = muv.group(1)
            is_nonparam = (
                uv.startswith("@")
                or ("." in uv)
                or bool(re.fullmatch(r"u\d+", uv))
                or (bool(k_params) and uv not in k_params)
            )
            if is_nonparam:
                if uv not in nonparam_vars:
                    nonparam_vars.append(uv)
                nonparam_warn_count += 1
                continue
            if uv not in param_undef_vars:
                param_undef_vars.append(uv)
        elif muv:
            uv = muv.group(1)
            if not uv.startswith("@") and ("." not in uv) and not re.fullmatch(r"u\d+", uv) and (not k_params or uv in k_params):
                if uv not in param_undef_vars:
                    param_undef_vars.append(uv)
            elif uv not in nonparam_vars:
                nonparam_vars.append(uv)
        warns.append(w)

    # In multi-kernel files, isolate per-kernel nonparam warning counts so an unmodeled
    # `$read_*` warning in one kernel never masks a sibling kernel's proven exact BC or UA.
    per_kernel_nonparam: dict[str, int] = {}
    if nonparam_warn_count > 0 and len(k_costs) > 1 and base_clean:
        try:
            cost_base_ast = json.loads(json_path.read_text(encoding="utf-8"))
        except Exception:
            cost_base_ast = None
        if isinstance(cost_base_ast, dict):
            for kc in k_costs:
                if kc.get("error"):
                    continue
                kn_i = str(kc.get("kernel") or "")
                tc_i = kc.get("numeric_cost")
                if not kn_i or (tc_i is not None and tc_i <= 0):
                    per_kernel_nonparam[kn_i] = 0
                    continue
                if int(kc.get("approximate_index") or 0) > 0:
                    per_kernel_nonparam[kn_i] = nonparam_warn_count
                    continue
                base_nm = kn_i.split("<", 1)[0].split("::")[-1].strip()
                sub_ast = _keep_only_bases(cost_base_ast, {base_nm})
                sub_json = work_dir / f"ast_cost_iso_{m}_{abs(hash(kn_i)) & 0xFFFFFF}.json"
                sub_json.write_text(json.dumps(sub_ast), encoding="utf-8")
                sub_env = {**exec_env, "GD_PRECOMPUTED_JSON": str(sub_json)}
                try:
                    iso_p = _exec_faial_bin(bin_name, tool_args, env=sub_env, timeout=timeout_secs)
                    iso_comb = (iso_p.stdout or "") + "\n" + (iso_p.stderr or "")
                    iso_raw_w = [wm.group(0).strip() for wm in _FAIAL_WARN_RE.finditer(iso_comb)]
                    iso_np = 0
                    for iw in iso_raw_w:
                        if _FAIAL_COST_UNKNOWN_READ_RE.search(iw) or _FAIAL_COST_UNKNOWN_CALL_RE.search(iw):
                            iso_np += 1
                        else:
                            imuv = _FAIAL_COST_UNDEF_VAR_RE.search(iw)
                            if imuv:
                                iuv = imuv.group(1)
                                if iuv.startswith("@") or ("." in iuv) or re.fullmatch(r"u\d+", iuv) or (bool(k_params) and iuv not in k_params):
                                    iso_np += 1
                    per_kernel_nonparam[kn_i] = iso_np
                except Exception:
                    per_kernel_nonparam[kn_i] = nonparam_warn_count

    # Recompute numeric/symbolic/exact BC summaries after hardware vector-SMEM refinement.
    max_numeric_cost: int | None = None
    symbolic_nonzero_kernels: list[str] = []
    exact_bc_nonzero_kernels: list[dict[str, Any]] = []
    approx_only_bc_kernels: list[str] = []
    data_dep_bc_notes: list[str] = []
    for kc in k_costs:
        if kc.get("error"):
            continue
        tc_int = kc.get("numeric_cost")
        tc_raw = str(kc.get("total_cost") or "")
        k_np = per_kernel_nonparam.get(kc["kernel"], nonparam_warn_count)
        approx_idx = max(int(kc.get("approximate_index") or 0), k_np)
        tot_loop = int(kc.get("total_loop") or 0)
        accs = [a for a in (kc.get("accesses") or []) if isinstance(a, dict)]
        exact_acc_hits = sorted(
            [a for a in accs if a.get("exact") and isinstance(a.get("cost"), int) and a["cost"] > 0],
            key=lambda a: (-int(a.get("cost") or 0), int(a.get("line") or 0)),
        )
        data_dep_hits = [a for a in accs if a.get("data_dependent") and not a.get("exact")]
        if exact_acc_hits:
            kc["exact_bc_accesses"] = exact_acc_hits
        if data_dep_hits:
            kc["data_dependent_accesses"] = data_dep_hits
            if m == "bc":
                dd_lbl = ", ".join(
                    f"{a.get('array', '?')}@{a.get('file', '?')}:{a.get('line', 0)}({a.get('mode', '?')},{a.get('access_bytes', 4)}B)"
                    for a in data_dep_hits[:4]
                )
                data_dep_bc_notes.append(f"{kc['kernel']}: {dd_lbl}")
        if tc_int is not None:
            max_numeric_cost = tc_int if max_numeric_cost is None else max(max_numeric_cost, tc_int)
            if m == "bc" and tc_int > 0:
                if exact_acc_hits:
                    # Per-access breakdown proves at least one deterministic bank conflict
                    # even when another access in the same kernel is data-dependent.
                    exact_bc_nonzero_kernels.append(kc)
                elif accs:
                    # Patch 0009 per-access attribution is present: any nonzero total_cost without
                    # exact positive entries is purely unmodeled/data-dependent.
                    if approx_idx > 0 or data_dep_hits:
                        approx_only_bc_kernels.append(f"{kc['kernel']}={tc_int}(unmodeled={max(approx_idx, len(data_dep_hits))})")
                    else:
                        exact_bc_nonzero_kernels.append(kc)
                else:
                    # Legacy unpatched faial-cost fallback (no per-access JSON)
                    is_sim_fallback = approx_idx > 0 and (
                        (tot_loop == 0 and tc_int <= 31 * approx_idx)
                        or (tot_loop > 0 and (tc_int % 31 == 0 or k_np > 0))
                    )
                    if not is_sim_fallback:
                        exact_bc_nonzero_kernels.append(kc)
                    else:
                        approx_only_bc_kernels.append(f"{kc['kernel']}={tc_int}(unmodeled={approx_idx})")
        elif tc_raw:
            symbolic_nonzero_kernels.append(f"{kc['kernel']}={tc_raw[:64]}")
            if m == "bc":
                if exact_acc_hits or approx_idx == 0:
                    exact_bc_nonzero_kernels.append(kc)
                else:
                    approx_only_bc_kernels.append(f"{kc['kernel']}={tc_raw[:48]}(unmodeled={approx_idx})")
    if data_dep_bc_notes:
        note_dd = (
            f"COST[bc] data-dependent SMEM gather(s) (potential runtime bank conflicts): {'; '.join(data_dep_bc_notes[:4])}"
        )
        cost_notes.append(note_dd)
        if note_dd not in all_notes:
            all_notes.append(note_dd)

    # Global coalescing (UA / UA-SAT) over-fetch analysis:
    # Prefer exact per-access global attribution (works with __shared__, loops, mixed widths,
    # and partial data-dependent accesses); fall back to legacy whole-kernel count only when
    # per-access JSON is absent (unpatched external faial-cost).
    uncoalesced_kernels: list[dict[str, Any]] = []
    partial_ua_notes: list[str] = []
    if m in ("ua", "ua-sat") and base_clean:
        count_map: dict[str, dict[str, Any]] | None = None
        severe_thresh = max(4.0, float(ua_overfetch_ratio))
        for kc in k_costs:
            if kc.get("error"):
                continue
            tc_int = kc.get("numeric_cost")
            k_np = per_kernel_nonparam.get(kc["kernel"], nonparam_warn_count)
            approx_idx = max(int(kc.get("approximate_index") or 0), k_np)
            tot_idx = int(kc.get("total_index") or 0)
            tot_loop = int(kc.get("total_loop") or 0)
            accs = [a for a in (kc.get("accesses") or []) if isinstance(a, dict)]
            exact_global = [
                a for a in accs
                if a.get("space") == "global"
                and a.get("exact")
                and isinstance(a.get("cost"), int)
                and a["cost"] > 0
            ]
            if exact_global:
                total_g_cost = 0
                total_g_ideal = 0
                max_acc_ratio = 0.0
                has_real_overfetch = False
                severe_hits: list[dict[str, Any]] = []
                moderate_hits: list[dict[str, Any]] = []
                for a in exact_global:
                    ab = max(1, int(a.get("access_bytes") or 4))
                    ac = int(a["cost"])
                    ar = float(ac) / float(ab)
                    total_g_cost += ac
                    total_g_ideal += ab
                    max_acc_ratio = max(max_acc_ratio, ar)
                    # Strictly > ab + 1 rules out 100%-coalesced 1B unaligned straddle (cost=2, ab=1).
                    if ac > ab + 1:
                        if ar >= ua_overfetch_ratio:
                            has_real_overfetch = True
                        if ar >= severe_thresh:
                            severe_hits.append({**a, "ideal_sectors": ab, "overfetch_ratio": round(ar, 2)})
                        elif ar >= ua_overfetch_ratio:
                            moderate_hits.append({**a, "ideal_sectors": ab, "overfetch_ratio": round(ar, 2)})
                def _dedup_hits(hits: list[dict[str, Any]]) -> list[dict[str, Any]]:
                    seen: set[tuple[Any, ...]] = set()
                    out_h: list[dict[str, Any]] = []
                    for h in sorted(hits, key=lambda x: (-float(x["overfetch_ratio"]), int(x.get("line") or 0))):
                        sig = (h.get("array"), h.get("file"), h.get("line"), h.get("mode"), h.get("access_bytes"), h.get("cost"))
                        if sig not in seen:
                            seen.add(sig)
                            out_h.append(h)
                    return out_h

                severe_hits = _dedup_hits(severe_hits)
                moderate_hits = _dedup_hits(moderate_hits)
                weighted_ratio = float(total_g_cost) / float(max(1, total_g_ideal))
                sec_per_acc = float(total_g_cost) / float(len(exact_global))
                ideal_per_acc = float(total_g_ideal) / float(len(exact_global))
                kc["sectors_per_access"] = round(sec_per_acc, 2)
                kc["ideal_sectors_per_access"] = round(ideal_per_acc, 2)
                kc["overfetch_ratio"] = round(weighted_ratio, 2)
                kc["max_access_overfetch_ratio"] = round(max_acc_ratio, 2)
                if severe_hits:
                    kc["exact_ua_accesses"] = severe_hits
                if moderate_hits:
                    kc["partial_coalesce_accesses"] = moderate_hits
                if (weighted_ratio >= ua_overfetch_ratio and has_real_overfetch) or severe_hits:
                    eff_ratio = max(weighted_ratio, float(severe_hits[0]["overfetch_ratio"]) if severe_hits else 0.0)
                    hot_hits = severe_hits or moderate_hits
                    uncoalesced_kernels.append({
                        "kernel": kc["kernel"],
                        "total_cost": tc_int if tc_int is not None else total_g_cost,
                        "access_count": len(exact_global),
                        "sectors_per_access": round(sec_per_acc, 2),
                        "ideal_sectors_per_access": round(ideal_per_acc, 2),
                        "overfetch_ratio": round(eff_ratio, 2),
                        "weighted_overfetch_ratio": round(weighted_ratio, 2),
                        "hot_accesses": hot_hits[:4],
                    })
                elif moderate_hits:
                    mod_lbl = ", ".join(
                        f"{h.get('array', '?')}@{h.get('file', '?')}:{h.get('line', 0)}"
                        f"({h.get('mode', '?')},{h.get('access_bytes', 4)}B)={h['cost']}/{h['ideal_sectors']}({h['overfetch_ratio']}x)"
                        for h in moderate_hits[:3]
                    )
                    partial_ua_notes.append(f"{kc['kernel']}: {mod_lbl}")
                continue
            if tc_int is None or tc_int <= 0 or approx_idx > 0:
                continue
            km = _lookup_kmeta(k_widths_tbl, kc["kernel"]) or {}
            denom: int | None = None
            if tot_loop == 0 and tot_idx > 0:
                denom = tot_idx
            elif tot_loop > 0 and int(km.get("smem_decl_count") or 0) == 0:
                if count_map is None:
                    count_map = _run_cost_helper("count", [], exec_env, eff_block_dim_in=eff_block_dim)
                ck = count_map.get(kc["kernel"])
                c_raw = str(ck.get("total_cost") or "").strip() if ck else ""
                if re.fullmatch(r"\d+", c_raw) and int(c_raw) > 0:
                    denom = int(c_raw)
            if denom and denom > 0:
                g_max = max(1, int(km.get("global_max_bytes") or 4))
                ideal_per_acc = float(g_max)
                sec_per_acc = float(tc_int) / float(denom)
                ratio = sec_per_acc / ideal_per_acc
                kc["sectors_per_access"] = round(sec_per_acc, 2)
                kc["ideal_sectors_per_access"] = ideal_per_acc
                kc["overfetch_ratio"] = round(ratio, 2)
                if ratio >= ua_overfetch_ratio:
                    uncoalesced_kernels.append({
                        "kernel": kc["kernel"],
                        "total_cost": tc_int,
                        "access_count": denom,
                        "sectors_per_access": round(sec_per_acc, 2),
                        "ideal_sectors_per_access": ideal_per_acc,
                        "overfetch_ratio": round(ratio, 2),
                    })
        if partial_ua_notes:
            note_pu = (
                f"COST[{m}] partial global sector coalescing (2.0x..3.99x): {'; '.join(partial_ua_notes[:4])} "
                "(kernel-wide average stays coalesced; inspect if DRAM-bound via `ncu`)."
            )
            cost_notes.append(note_pu)
            if note_pu not in all_notes:
                all_notes.append(note_pu)

    verdict = "PASS"
    mode_cost_warnings: list[str] = []
    if timed_out:
        verdict = "TIMEOUT"
        failures.append(f"FAIAL_COST_{m.upper()}_TIMEOUT({timeout_secs}s)")
    elif rc != 0 or fatals:
        verdict = "ERROR"
        failures.append(f"FAIAL_COST_{m.upper()}_ERROR(rc={rc}): {_summarize_faial_error(combined, fatals, [])}")
    elif empty_kernels:
        if k_params:
            verdict = "DROPPED_KERNEL"
            failures.append(
                f"FAIAL_COST_{m.upper()}_DROPPED_KERNEL: target __global__ kernel was present in AST "
                "but faial-cost returned `kernels: []` -> verify bank conflicts/coalescing via `ncu` (`sass-conflicts`)."
            )
        else:
            verdict = "EMPTY_KERNELS"
            failures.append(
                f"FAIAL_COST_{m.upper()}_EMPTY_KERNELS: faial-cost returned `kernels: []` (RC=0 silent skip is FAIL)."
            )
    elif k_errs:
        verdict = "UNSUPPORTED"
        failures.extend(f"FAIAL_COST_{m.upper()}_KERNEL_ERROR: {ke}" for ke in k_errs[:5])
    elif m == "bc" and exact_bc_nonzero_kernels:
        for ek in exact_bc_nonzero_kernels[:6]:
            exact_hits = ek.get("exact_bc_accesses") or []
            loc_detail = ""
            if exact_hits:
                loc_detail = " at " + ", ".join(
                    f"{a.get('array', '?')}@{a.get('file', '?')}:{a.get('line', 0)}"
                    f"({a.get('mode', '?')},{a.get('access_bytes', 4)}B)={a.get('cost')}"
                    for a in exact_hits[:4]
                )
            cw = (
                f"FAIAL_COST_BC_NONZERO: {ek['kernel']} has proven exact bank conflicts "
                f"(cost={ek['total_cost']}{loc_detail}) -> add XOR swizzle or +4B/+16B SMEM padding "
                "(or verify 0 excessive wavefronts via `ncu` `sass-conflicts`). "
                "See KB recipe `smem-xor-swizzle-faial-bc-and-cost-proof`."
            )
            mode_cost_warnings.append(cw)
            if cw not in cost_warnings:
                cost_warnings.append(cw)
        if strict_cost:
            verdict = "NONZERO_COST"
            exact_syms = [
                f"{ek['kernel']}={str(ek.get('total_cost') or '')[:64]}"
                for ek in exact_bc_nonzero_kernels
                if ek.get("numeric_cost") is None
            ]
            if exact_syms:
                failures.append(
                    f"FAIAL_COST_{m.upper()}_NONZERO(max={max_numeric_cost}, "
                    f"symbolic={len(exact_syms)}: {exact_syms[0]})"
                )
            else:
                failures.append(f"FAIAL_COST_{m.upper()}_NONZERO(max={max_numeric_cost})")
        else:
            verdict = "WARN_NONZERO"
    elif m in ("ua", "ua-sat") and uncoalesced_kernels:
        for uk in uncoalesced_kernels[:6]:
            hot_u = uk.get("hot_accesses") or []
            loc_u = ""
            if hot_u:
                loc_u = " at " + ", ".join(
                    f"{h.get('array', '?')}@{h.get('file', '?')}:{h.get('line', 0)}"
                    f"({h.get('mode', '?')},{h.get('access_bytes', 4)}B)={h['cost']}/{h['ideal_sectors']}({h['overfetch_ratio']}x)"
                    for h in hot_u[:3]
                )
            cw = (
                f"FAIAL_COST_UA_UNCOALESCED: {uk['kernel']} emits {uk['sectors_per_access']} sectors/access "
                f"vs ideal {uk['ideal_sectors_per_access']} "
                f"({uk['overfetch_ratio']}x over-fetch{loc_u}, total={uk['total_cost']}/{uk['access_count']} accesses) -> "
                "coalesce inner warp stride or stage via SMEM. "
                "See KB recipe `vectorized-16b-stride-alignment-and-subwarp-shfl-mask-trap`."
            )
            mode_cost_warnings.append(cw)
            if cw not in cost_warnings:
                cost_warnings.append(cw)
        if strict_cost:
            verdict = "UNCOALESCED"
            top_u = uncoalesced_kernels[0]
            failures.append(
                f"FAIAL_COST_{m.upper()}_UNCOALESCED({top_u['kernel']}: "
                f"{top_u['sectors_per_access']}/{top_u['ideal_sectors_per_access']}={top_u['overfetch_ratio']}x)"
            )
        else:
            verdict = "WARN_UNCOALESCED"

    for w in warns:
        if w not in all_warnings:
            all_warnings.append(w)
    if warns:
        failures.extend(f"FAIAL_COST_{m.upper()}_WARNING: {w}" for w in warns[:5])
    if approx_only_bc_kernels and m == "bc":
        note_ap = (
            f"COST[bc] approximate/unmodeled index fallback on {', '.join(approx_only_bc_kernels[:4])} "
            "(faial-cost substitutes worst-case 31 per data-dependent read/intrinsic; not a proven exact BC) -> "
            "verify bank conflicts via `ncu` (`sass-conflicts`)."
        )
        cost_notes.append(note_ap)
        if note_ap not in all_notes:
            all_notes.append(note_ap)
    remediation_cmd: str | None = None
    if param_undef_vars:
        def _suggest_shape(vname: str) -> int:
            vl = vname.lower()
            if vl in ("n", "k", "l", "seq_len", "ctx_len", "kv_len", "vocab", "hidden"):
                return 4096
            if "stride" in vl or vl in ("m", "d", "head_dim", "hd", "dim", "rows", "cols"):
                return 128
            return 128

        p_flags = " ".join(f"-p {v}={_suggest_shape(v)}" for v in param_undef_vars[:6])
        k_flag = (
            f" --kernel {kernel}"
            if kernel
            else (f" --kernel {k_costs[0]['kernel']}" if (len(k_costs) > 1 and k_costs[0].get("kernel")) else "")
        )
        remediation_cmd = f"gpu_diag.py faial {target} --mode {m} -b {block_dim}{k_flag} {p_flags}"
        multi_k_hint = (
            " (multi-kernel file: keep `--kernel <name>` because `-p` errors on kernels lacking that param)"
            if (len(k_costs) > 1 and not kernel)
            else ""
        )
        note_p = (
            f"COST[{m}] undefined kernel parameter(s) {', '.join(param_undef_vars[:6])}: "
            f"re-run `{remediation_cmd}`{multi_k_hint} so faial-cost can simulate exact addresses."
        )
        cost_notes.append(note_p)
        all_notes.append(note_p)
    elif m == "ua" and uncoalesced_kernels:
        ub_note, ub_cmd = build_unbound_dim_params_hint(
            ast_meta=ast_meta,
            tool_args=tool_args,
            target=target,
            block_dim=block_dim,
            kernel=kernel,
            stage_label="COST[ua]",
            reason="faial-cost assumes worst-case unaligned stride for unbound dims",
        )
        if ub_note:
            remediation_cmd = ub_cmd
            cost_notes.append(ub_note)
            if ub_note not in all_notes:
                all_notes.append(ub_note)
    if nonparam_vars:
        note_np = (
            f"COST[{m}] unmodeled data-dependent/non-param index var(s) {', '.join(nonparam_vars[:4])}: "
            "cannot be overridden via `-p`; verify bank conflicts/coalescing via `ncu` (`sass-conflicts`)."
        )
        cost_notes.append(note_np)
        all_notes.append(note_np)
    cost_results[m] = {
        "verdict": verdict,
        "exit_code": rc,
        "max_numeric_cost": max_numeric_cost,
        "symbolic_nonzero_count": len(symbolic_nonzero_kernels),
        "symbolic_nonzero_kernels": symbolic_nonzero_kernels,
        "exact_nonzero_count": len(exact_bc_nonzero_kernels),
        "approx_only_count": len(approx_only_bc_kernels),
        "uncoalesced_kernels": uncoalesced_kernels,
        "cost_warnings": mode_cost_warnings,
        "kernels": k_costs,
        "warnings": warns,
        "notes": cost_notes,
        "remediation_cmd": remediation_cmd,
        "elapsed_ms": elapsed_ms,
    }


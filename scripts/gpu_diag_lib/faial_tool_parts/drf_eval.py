"""Faial DRF evaluation, Z3 QF_BV retry, mixed launch-bounds re-verification, and witness extraction."""
from __future__ import annotations

import json
import re
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ..common import parse_mixed_json_objects
from ..faial_ast import (
    _FAIAL_FATAL_RE,
    _FAIAL_QF_BV_NOTE_RE,
    _FAIAL_WARN_RE,
    _parse_block_dim_threads,
    _summarize_faial_error,
)
from . import build_unbound_dim_params_hint


def evaluate_drf_mode(
    *,
    target: Path,
    work_dir: Path,
    json_path: Path | None,
    ast_meta: dict[str, Any] | None,
    bin_name: str,
    tool_args: list[str],
    exec_env: dict[str, str],
    eff_block_dim: str,
    lb_tbl: dict[str, int],
    logic: str | None,
    kernel: str | None,
    z3_timeout_ms: int,
    timeout_secs: int,
    rc: int,
    timed_out: bool,
    elapsed_ms: int,
    combined: str,
    parsed_kernels: list[dict[str, Any]],
    parsed_rejected: list[dict[str, Any]],
    fatals: list[str],
    qfbv_notes: list[str],
    raw_warns: list[str],
    failures: list[str],
    all_warnings: list[str],
    all_notes: list[str],
    kernels_analyzed: list[str],
    _exec_faial_bin: Callable[..., Any],
    _keep_only_bases: Callable[..., Any],
    _lookup_kmeta: Callable[..., Any],
) -> dict[str, Any]:
    # Automatic `--logic=QF_BV` retry when Z3 default solver times out on bitwise/modular indexing
    # (exact bitvector solver is often 5-10x faster on `&`/`^`/`<<`/`>>` SMEM/trellis kernels).
    def _has_z3_timeout(ks: list[dict[str, Any]], os_to: bool) -> list[str]:
        out_to = [
            str(k.get("kernel_name") or k.get("name") or "?")
            for k in ks
            if str(k.get("status") or "").lower() == "timeout"
        ]
        if os_to and not out_to:
            out_to.append("<process>")
        return out_to

    to_kernels = _has_z3_timeout(parsed_kernels, timed_out)
    if to_kernels and not logic:
        retry_args = list(tool_args)
        retry_args.insert(len(retry_args) - 1, "--logic=QF_BV")
        t_r0 = time.monotonic()
        try:
            r_proc = _exec_faial_bin(bin_name, retry_args, env=exec_env, timeout=timeout_secs)
            r_timed_out = False
            r_stdout = r_proc.stdout or ""
            r_stderr = r_proc.stderr or ""
            r_combined = r_stdout + "\n" + r_stderr
            r_rc = r_proc.returncode
        except Exception as r_exc:
            r_timed_out = "Timeout" in type(r_exc).__name__ or "timed out" in str(r_exc).lower()
            r_stdout = ""
            r_stderr = str(r_exc)
            r_combined = r_stderr
            r_rc = 124
        r_ms = int((time.monotonic() - t_r0) * 1000)
        r_objs = parse_mixed_json_objects(r_combined)
        r_kernels = [
            k for obj in r_objs if isinstance(obj.get("kernels"), list)
            for k in obj["kernels"] if isinstance(k, dict)
        ]
        r_rejected = [
            r for obj in r_objs if isinstance(obj.get("rejected"), list)
            for r in obj["rejected"] if isinstance(r, dict)
        ]
        if not _has_z3_timeout(r_kernels, r_timed_out) and (r_kernels or r_rejected):
            timed_out = r_timed_out
            stderr_s, combined, rc = r_stderr, r_combined, r_rc
            objs = r_objs
            diag_text = stderr_s if objs else combined
            qfbv_notes = list(dict.fromkeys(nm.group(0).strip() for nm in _FAIAL_QF_BV_NOTE_RE.finditer(diag_text)))
            raw_warns = list(dict.fromkeys(wm.group(0).strip() for wm in _FAIAL_WARN_RE.finditer(diag_text)))
            fatals = list(dict.fromkeys(re.sub(r"\s+", " ", fm.group(0)).strip() for fm in _FAIAL_FATAL_RE.finditer(diag_text)))
            parsed_kernels = r_kernels
            parsed_rejected = r_rejected
            elapsed_ms += r_ms
            note_qfbv = (
                f"Z3 default solver timed out on {', '.join(to_kernels[:3])}; "
                f"auto-retried with `--logic=QF_BV` ({r_ms}ms)."
            )
            if note_qfbv not in all_notes:
                all_notes.append(note_qfbv)

    # Mixed-launch-bounds DRF re-verification: if a multi-kernel file was run at `-b 128`
    # and a kernel declaring `__launch_bounds__(32)` reported a race/error (e.g. impossible
    # thread t1=(32,0,0)), re-verify that kernel at its real `-b 32` before reporting races.
    eff_threads = _parse_block_dim_threads(eff_block_dim)
    if eff_threads is not None and lb_tbl and parsed_kernels and not timed_out and rc in (0, 1):
        reverify_by_lb: dict[int, set[str]] = {}
        for k_ent in parsed_kernels:
            kn_i = str(k_ent.get("kernel_name") or k_ent.get("name") or "")
            st_i = str(k_ent.get("status") or "").lower()
            has_issue = bool(k_ent.get("errors") or k_ent.get("races") or (st_i and st_i not in ("drf", "ok", "pass")))
            if not has_issue or not kn_i:
                continue
            k_lb = _lookup_kmeta(lb_tbl, kn_i)
            if isinstance(k_lb, int) and 0 < k_lb < eff_threads:
                reverify_by_lb.setdefault(k_lb, set()).add(kn_i.split("<", 1)[0].split("::")[-1].strip())
        if reverify_by_lb:
            try:
                base_ast = json.loads(json_path.read_text(encoding="utf-8"))
            except Exception:
                base_ast = None
            if isinstance(base_ast, dict):
                replacements: dict[str, dict[str, Any]] = {}
                for k_lb, base_names in reverify_by_lb.items():
                    sub_ast = _keep_only_bases(base_ast, base_names)
                    sub_json = work_dir / f"ast_drf_lb_{k_lb}.json"
                    sub_json.write_text(json.dumps(sub_ast), encoding="utf-8")
                    sub_env = {**exec_env, "GD_PRECOMPUTED_JSON": str(sub_json)}
                    sub_args = list(tool_args)
                    bi = sub_args.index("-b")
                    sub_args[bi + 1] = str(k_lb)
                    try:
                        sub_p = _exec_faial_bin(bin_name, sub_args, env=sub_env, timeout=timeout_secs)
                        if sub_p.returncode in (0, 1):
                            sub_comb = (sub_p.stdout or "") + "\n" + (sub_p.stderr or "")
                            for sub_obj in parse_mixed_json_objects(sub_comb):
                                for sk in (sub_obj.get("kernels") or []):
                                    if isinstance(sk, dict):
                                        skn = str(sk.get("kernel_name") or sk.get("name") or "")
                                        if skn:
                                            replacements[skn] = sk
                    except Exception:
                        continue
                if replacements:
                    new_parsed: list[dict[str, Any]] = []
                    for k_ent in parsed_kernels:
                        kn_i = str(k_ent.get("kernel_name") or k_ent.get("name") or "")
                        if kn_i in replacements:
                            rep_k = replacements[kn_i]
                            k_lb = _lookup_kmeta(lb_tbl, kn_i)
                            rep_st = str(rep_k.get("status") or "").lower()
                            rep_ok = not (rep_k.get("errors") or rep_k.get("races")) and (not rep_st or rep_st in ("drf", "ok", "pass"))
                            if rep_ok:
                                note_rv = (
                                    f"Launch-bounds re-verify: {kn_i} declares __launch_bounds__({k_lb}) "
                                    f"< -b {eff_block_dim}; re-verified at -b {k_lb} -> DRF PASS "
                                    f"(eliminated impossible tid >= {k_lb} witness)."
                                )
                                if note_rv not in all_notes:
                                    all_notes.append(note_rv)
                            new_parsed.append(rep_k)
                        else:
                            new_parsed.append(k_ent)
                    parsed_kernels = new_parsed
                    if all(
                        not (k.get("errors") or k.get("races") or k.get("unknowns"))
                        and (not str(k.get("status") or "").strip() or str(k.get("status")).lower() in ("drf", "ok", "pass"))
                        for k in parsed_kernels
                    ) and not parsed_rejected and not fatals:
                        rc = 0

    races: list[str] = []
    z3_timeouts: list[str] = []
    race_witnesses: list[dict[str, Any]] = []
    unknowns_found: list[str] = []
    k_names: list[str] = []
    has_cidd_only_race = False

    def _extract_witnesses(kn_i: str, err_list: Any) -> tuple[list[str], list[dict[str, Any]], bool]:
        if not isinstance(err_list, list):
            return [], [], False
        summaries: list[str] = []
        structured: list[dict[str, Any]] = []
        seen_keys: set[tuple[str, str, str, str, str]] = set()
        approxs: set[str] = set()
        for err in err_list:
            if not isinstance(err, dict):
                continue
            approx = str(err.get("approx_analysis") or "EXACT").strip() or "EXACT"
            approxs.add(approx)
            ce = err.get("counter_example") or {}
            t1 = ce.get("task1") or {}
            t2 = ce.get("task2") or {}
            loc1_d = t1.get("location") or {}
            loc2_d = t2.get("location") or {}
            f1 = str(loc1_d.get("filename") or "")
            l1 = loc1_d.get("line")
            f2 = str(loc2_d.get("filename") or "")
            l2 = loc2_d.get("line")
            loc1 = f"{Path(f1).name}:{l1}" if f1 and l1 is not None else (f1 or "?")
            loc2 = f"{Path(f2).name}:{l2}" if f2 and l2 is not None else (f2 or "?")
            m1 = str(t1.get("mode") or "?")
            m2 = str(t2.get("mode") or "?")
            key = (approx, loc1, m1, loc2, m2)
            if key in seen_keys:
                continue
            seen_keys.add(key)
            lc1 = t1.get("locals") or {}
            lc2 = t2.get("locals") or {}
            tid1 = f"({lc1.get('threadIdx.x', '?')},{lc1.get('threadIdx.y', '0')},{lc1.get('threadIdx.z', '0')})"
            tid2 = f"({lc2.get('threadIdx.x', '?')},{lc2.get('threadIdx.y', '0')},{lc2.get('threadIdx.z', '0')})"
            idxs = ce.get("indices")
            idx_s = f"[{','.join(str(x) for x in idxs)}]" if isinstance(idxs, list) and idxs else "?"
            if loc1 == loc2:
                desc = f"{kn_i} [{approx}] {loc1} (t1={tid1} {m1} vs t2={tid2} {m2}, idx={idx_s})"
            else:
                desc = f"{kn_i} [{approx}] {loc1} (t1={tid1} {m1}) vs {loc2} (t2={tid2} {m2}, idx={idx_s})"
            summaries.append(desc)
            structured.append({
                "kernel": kn_i,
                "approx_analysis": approx,
                "loc1": {"filename": f1, "line": l1, "mode": m1, "tid": tid1},
                "loc2": {"filename": f2, "line": l2, "mode": m2, "tid": tid2},
                "indices": idxs if isinstance(idxs, list) else [],
                "summary": desc,
            })
        cidd_only = bool(approxs) and approxs.issubset({"CIDD", "CI", "DD"})
        return summaries, structured, cidd_only

    for k in parsed_kernels:
        kn = str(k.get("kernel_name") or k.get("name") or "")
        if kn:
            k_names.append(kn)
            if kn not in kernels_analyzed:
                kernels_analyzed.append(kn)
        st = str(k.get("status") or "").lower()
        raw_errs = k.get("errors") or k.get("races")
        w_sums, w_struct, cidd_only = _extract_witnesses(kn, raw_errs)
        if w_struct:
            race_witnesses.extend(w_struct)
        if cidd_only:
            has_cidd_only_race = True
        if w_sums:
            races.extend(w_sums)
        elif raw_errs:
            races.append(f"{kn}: {raw_errs}")
        elif st == "timeout":
            z3_timeouts.append(f"{kn}: z3 timeout ({z3_timeout_ms}ms)")
        elif st and st not in ("drf", "ok", "pass"):
            races.append(f"{kn}: {st}")
        if k.get("unknowns"):
            unknowns_found.append(f"{kn}: {k.get('unknowns')}")
    if not parsed_kernels and re.search(r"is DRF!", combined):
        for km in re.finditer(r"Kernel '([^']+)' is DRF!", combined):
            if km.group(1) not in kernels_analyzed:
                kernels_analyzed.append(km.group(1))
                k_names.append(km.group(1))
    rejected_summaries: list[str] = []
    rejected_struct: list[dict[str, Any]] = []
    for rej in parsed_rejected:
        r_kn = str(rej.get("kernel_name") or rej.get("name") or "?")
        r_reason = str(rej.get("reason") or "rejected")
        r_path = rej.get("path") if isinstance(rej.get("path"), list) else []
        r_loc = rej.get("location") if isinstance(rej.get("location"), dict) else {}
        r_fn = str(r_loc.get("filename") or "")
        r_ln = r_loc.get("line")
        loc_s = f"{Path(r_fn).name}:{r_ln}" if r_fn and r_ln is not None else r_fn
        path_s = " -> ".join(str(x) for x in r_path) if r_path else ""
        detail_parts = [r_reason]
        if path_s:
            detail_parts.append(f"via `{path_s}`")
        if loc_s:
            detail_parts.append(f"at {loc_s}")
        r_desc = (
            f"{r_kn} ({', '.join(detail_parts)}) -> "
            "define/inline the callee or verify runtime DRF via `gpu_diag.py sanitize` (4/4) + `ncu` (`sass-conflicts`)."
        )
        rejected_summaries.append(r_desc)
        rejected_struct.append({
            "kernel_name": r_kn,
            "reason": r_reason,
            "path": [str(x) for x in r_path],
            "location": {"filename": r_fn, "line": r_ln},
            "summary": r_desc,
        })
    empty_kernels = (len(k_names) == 0 and rc == 0 and not races and not rejected_summaries)
    # Downgrade benign Z3 QF_BV fallback warning to `notes` whenever Z3 ran cleanly
    # (even if a sibling kernel was rejected or had a race; only keep as warning on timeout/unknown/crash).
    z3_decided = (
        not timed_out
        and rc in (0, 1)
        and not unknowns_found
        and not fatals
        and not empty_kernels
    )
    if z3_decided and qfbv_notes:
        qfbv_set = set(qfbv_notes)
        warns = [w for w in raw_warns if w not in qfbv_set]
        for n in qfbv_notes:
            if n not in all_notes:
                all_notes.append(n)
    else:
        warns = raw_warns
    for w in warns:
        if w not in all_warnings:
            all_warnings.append(w)

    verdict = "PASS"
    if timed_out or (z3_timeouts and not races):
        verdict = "TIMEOUT"
        if timed_out:
            failures.append(f"FAIAL_DRF_TIMEOUT({timeout_secs}s)")
        for zt in z3_timeouts[:4]:
            failures.append(f"FAIAL_DRF_TIMEOUT: {zt}")
    elif rejected_summaries and not races and not unknowns_found and not fatals:
        verdict = "REJECTED"
        failures.extend(f"FAIAL_DRF_REJECTED: {rs}" for rs in rejected_summaries[:5])
    elif rc != 0 or races or unknowns_found or fatals:
        verdict = "RACE" if (races or re.search(r"DATA RACE", combined, re.IGNORECASE)) else ("UNKNOWN" if unknowns_found else "ERROR")
        if races:
            for r_desc in races[:4]:
                failures.append(f"FAIAL_DRF_{verdict}(rc={rc}): {r_desc}")
            if rejected_summaries:
                failures.extend(f"FAIAL_DRF_REJECTED: {rs}" for rs in rejected_summaries[:3])
            if has_cidd_only_race:
                mut_tbl = (ast_meta or {}).get("kernel_mutable_loop_vars") or {}
                mut_hits: list[str] = []
                for w in race_witnesses:
                    mv = _lookup_kmeta(mut_tbl, str(w.get("kernel") or ""))
                    if mv:
                        for vn in mv:
                            if vn not in mut_hits:
                                mut_hits.append(vn)
                if mut_hits:
                    failures.append(
                        f"FAIAL_DRF_CIDD_HINT: over-approx [CIDD] likely from loop-carried mutable state "
                        f"({', '.join(mut_hits[:4])}, e.g. `cur = nxt` / `cur ^= 1`) -> compute buffer slot "
                        "directly from the loop counter (`int cur = step & 1; int nxt = cur ^ 1;`), "
                        "or verify via `gpu_diag.py sanitize`."
                    )
                else:
                    failures.append(
                        "FAIAL_DRF_CIDD_HINT: over-approx [CIDD] on data-dependent index (e.g. __ballot_sync/__popc scatter) -> "
                        "verify SMEM arrays with `--array <smem_name>` and prove global scatter via `gpu_diag.py sanitize`."
                    )
            trans_files = sorted({
                Path(w["loc1"]["filename"]).name
                for w in race_witnesses
                if w.get("loc1", {}).get("filename")
                and Path(w["loc1"]["filename"]).name != target.name
            })
            if trans_files and not kernel:
                all_notes.append(
                    f"DRF race witness(es) come from transitively included header(s) {', '.join(trans_files[:4])}: "
                    "pass `--kernel <name>` to isolate or verify those header(s) directly with their own `-b <block_dim>`."
                )
            ub_note, _ub_cmd = build_unbound_dim_params_hint(
                ast_meta=ast_meta,
                tool_args=tool_args,
                target=target,
                block_dim=eff_block_dim,
                kernel=kernel,
                stage_label="DRF",
                reason="Z3 can assign 0 to unbound dims and collapse distinct warps onto idx=[0,0]",
            )
            if ub_note and ub_note not in all_notes:
                all_notes.append(ub_note)
        else:
            failures.append(f"FAIAL_DRF_{verdict}(rc={rc}): {_summarize_faial_error(combined, fatals, unknowns_found)}")
        if rejected_summaries:
            failures.extend(f"FAIAL_DRF_REJECTED: {rs}" for rs in rejected_summaries[:5])
    elif rejected_summaries:
        verdict = "REJECTED"
        failures.extend(f"FAIAL_DRF_REJECTED: {rs}" for rs in rejected_summaries[:5])
    elif empty_kernels:
        k_params_drf = (ast_meta or {}).get("kernel_params") or []
        if k_params_drf:
            verdict = "DROPPED_KERNEL"
            p_preview = ", ".join(str(x) for x in k_params_drf[:6])
            failures.append(
                f"FAIAL_DRF_DROPPED_KERNEL: target __global__ kernel was present in AST (params={p_preview}) "
                "but faial-drf returned 0 kernels -> verify runtime DRF via `gpu_diag.py sanitize` (4/4) + `ncu` (`sass-conflicts`)."
            )
        else:
            verdict = "EMPTY_KERNELS"
            failures.append(
                "FAIAL_DRF_EMPTY_KERNELS: 0 __global__ kernels analyzed (if targeting a .cuh header, pass `--instantiate 'k<...>(...)'`)."
            )
    if warns:
        failures.extend(f"FAIAL_DRF_WARNING: {w}" for w in warns[:5])
    drf_res = {
        "verdict": verdict,
        "exit_code": rc,
        "kernels": k_names,
        "rejected": rejected_struct,
        "races": races,
        "race_witnesses": race_witnesses,
        "unknowns": unknowns_found,
        "warnings": warns,
        "notes": qfbv_notes if z3_decided else [],
        "elapsed_ms": elapsed_ms,
    }

    return drf_res

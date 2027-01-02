"""Triage guard Stop gate handler."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from .ledger_and_scope import (
    GPU_DIAG_PY,
    MAX_STOP_BLOCKS,
    _active_faial_warnings,
    _is_in_scope_faial_file,
    _is_opencl_path,
    _prune_deleted,
    _save_ledger,
    _scan_bg_faial_results,
)


def _handle_stop(payload: dict[str, Any], art_dir: Path, ledger: dict[str, Any]) -> dict[str, Any]:
    if str(payload.get("terminationReason", "NO_TOOL_CALL")) != "NO_TOOL_CALL":
        return {}
    if payload.get("fullyIdle") is False:
        return {}

    cont_active = bool(payload.get("continuationActive", False))
    if not cont_active:
        if ledger.get("stop_blocks_this_turn", 0) != 0:
            ledger["stop_blocks_this_turn"] = 0
            _save_ledger(art_dir, ledger)
    elif int(ledger.get("stop_blocks_this_turn", 0)) >= MAX_STOP_BLOCKS:
        return {}

    ws_stop = payload.get("workspacePaths") if isinstance(payload.get("workspacePaths"), list) else []
    bg_ch = _scan_bg_faial_results(str(payload.get("transcriptPath") or ""), ledger, ws_stop)
    _prune_deleted(ledger)
    reasons: list[str] = []
    scratch_reasons: list[str] = []
    scratch_open: list[str] = []
    reminded_scratch = {str(p) for p in (ledger.get("scratch_stop_reminded") or []) if p}

    def _is_scratch_path(p_str: str) -> bool:
        s = str(p_str or "").strip()
        return bool(s and re.search(r"/brain/[^/]+/scratch/", s))

    if ledger.get("dirty_after_edit"):
        dfiles = [str(p) for p in (ledger.get("dirty_files") or []) if p]
        last_p = str(ledger.get("last_edit_path") or "")
        chk = dfiles or ([last_p] if last_p else [])
        ns_d = [p for p in chk if not _is_scratch_path(p)]
        sc_d = [p for p in chk if _is_scratch_path(p)]
        if last_p and _is_opencl_path(last_p):
            d_msg = (
                f"Unverified OpenCL/Xe edit: `{last_p}` was modified after the last passing "
                f"verification command. Run `python3 {GPU_DIAG_PY}` (`hygiene`/`xe-faial`/`xe-sync-check`/`xe-ocloc-matrix`/`xe-sanitize`) or tests before stopping."
            )
        else:
            d_msg = (
                f"Unverified CUDA edit: `{last_p}` was modified after the last passing "
                f"verification command. Run `python3 {GPU_DIAG_PY}` (`hygiene`/`audit`/`ptxas-matrix`/`sanitize`) or tests before stopping."
            )
        if ns_d or not sc_d:
            reasons.append(d_msg)
        else:
            for sp in sc_d:
                if sp not in scratch_open:
                    scratch_open.append(sp)
            if any(sp not in reminded_scratch for sp in sc_d):
                scratch_reasons.append(d_msg)

    unv_faial = ledger.get("unverified_faial_cuda") or []
    if unv_faial:
        def _fmt_unv_faial(paths: list[str]) -> list[str]:
            out_msgs: list[str] = []
            cu_p = [p for p in paths if not _is_opencl_path(p)]
            cl_p = [p for p in paths if _is_opencl_path(p)]
            if cu_p:
                out_msgs.append(
                    f"Unverified __shared__ + __syncthreads() CUDA file(s): {', '.join(cu_p[:3])}. "
                    f"Run `python3 {GPU_DIAG_PY} faial {cu_p[0]} --mode all -b 128` (or 4/4 `sanitize` if faial cannot parse)."
                )
            if cl_p:
                out_msgs.append(
                    f"Unverified __local + barrier() OpenCL/Xe file(s): {', '.join(cl_p[:3])}. "
                    f"Run `python3 {GPU_DIAG_PY} xe-faial {cl_p[0]} --mode all` (or `xe-sync-check` + `xe-sanitize` if xe-faial cannot parse)."
                )
            return out_msgs

        ns_unv = [str(p) for p in unv_faial if not _is_scratch_path(str(p))]
        sc_unv = [str(p) for p in unv_faial if _is_scratch_path(str(p))]
        if ns_unv:
            reasons.extend(_fmt_unv_faial(ns_unv))
        if sc_unv:
            for sp in sc_unv:
                if sp not in scratch_open:
                    scratch_open.append(sp)
            unrem_sc = [sp for sp in sc_unv if sp not in reminded_scratch]
            if unrem_sc:
                scratch_reasons.extend(_fmt_unv_faial(unrem_sc))

    def _fmt_faial_stop_warn(fws: list[str], *, is_opencl: bool = False) -> str:
        undef_all = list(dict.fromkeys(
            m.group(1)
            for w in fws
            for m in re.finditer(r"undefined variable:\s*([A-Za-z_][A-Za-z0-9_.]*)", str(w))
        ))
        scalar_u = [v for v in undef_all if "." not in v]
        struct_u = [v for v in undef_all if "." in v]
        has_bc = any(re.search(r"FAIAL_COST_BC_WARNING|WARNING:\s*BC:", str(w), re.IGNORECASE) for w in fws)
        has_ua = any(re.search(r"FAIAL_COST_UA_WARNING|WARNING:\s*UA:", str(w), re.IGNORECASE) for w in fws)
        cmode = "cost" if (has_bc and has_ua) else ("bc" if has_bc else "ua")
        sub_lbl = "xe-faial" if is_opencl else "faial"
        tgt_ph = "<file.cl>" if is_opencl else "<file.cu>"
        param_hint = ""
        if scalar_u:
            p_flags = " ".join(
                f"-p {v}={'4096' if v.lower() in ('n', 'k', 'l', 'seq_len', 'ctx_len', 'kv_len') else '128'}"
                for v in scalar_u[:6]
            )
            param_hint += f" (for undefined parameter(s) {', '.join(scalar_u[:6])}, re-run `python3 {GPU_DIAG_PY} {sub_lbl} {tgt_ph} --mode {cmode} -b 128 [--kernel <name>] {p_flags}`)"
        if struct_u:
            param_hint += f" (struct field(s) {', '.join(struct_u[:6])} cannot be passed via `-p`; verify via `{'xe-hotspots' if is_opencl else 'ncu'}` or flatten param)"
        fb_hint = (
            "or verify with `xe-sync-check` + `xe-sanitize` / `xe-hotspots`"
            if is_opencl
            else "or verify with 4/4 `sanitize` + `sass-conflicts`"
        )
        return (
            f"Unresolved `{sub_lbl}` WARNING(s) — fix root cause"
            + param_hint
            + f" ({fb_hint}): "
            + " | ".join(fws[:3])
        )

    faial_warns = _active_faial_warnings(ledger, ws_stop)
    if faial_warns:
        by_key_s = ledger.get("faial_warnings_by_key")
        if isinstance(by_key_s, dict) and by_key_s:
            edited_s = ledger.get("edited_cuda_files") or []
            ns_fw: list[str] = []
            sc_fw: list[str] = []
            ns_ocl = False
            sc_ocl = False
            for k_s, rec in by_key_s.items():
                if not isinstance(rec, dict):
                    continue
                rf = str(rec.get("file") or "")
                if rf and not _is_in_scope_faial_file(rf, edited_s, ws_stop):
                    continue
                rws = [str(w) for w in (rec.get("warnings") or []) if w]
                if not rws:
                    continue
                rec_ocl = (rec.get("platform") == "opencl") or _is_opencl_path(rf or str(k_s))
                if rf and _is_scratch_path(rf):
                    if rf not in scratch_open:
                        scratch_open.append(rf)
                    if rf not in reminded_scratch:
                        sc_fw.extend(rws)
                        sc_ocl = sc_ocl or rec_ocl
                else:
                    ns_fw.extend(rws)
                    ns_ocl = ns_ocl or rec_ocl
            if ns_fw:
                reasons.append(_fmt_faial_stop_warn(list(dict.fromkeys(ns_fw)), is_opencl=ns_ocl))
            if sc_fw:
                scratch_reasons.append(_fmt_faial_stop_warn(list(dict.fromkeys(sc_fw)), is_opencl=sc_ocl))
        else:
            reasons.append(_fmt_faial_stop_warn(faial_warns))
    elif ledger.get("faial_parse_failed") and not ledger.get("sanitize_ok") and not (ledger.get("faial_warnings_by_key") or {}):
        reasons.append(
            "Unresolved `faial` failure — last `faial` / `xe-faial` command failed without passing; fix and re-run `faial` / `xe-faial` "
            "(or verify with all-4 `sanitize` [CUDA] / `xe-sync-check` + `xe-sanitize` [OpenCL/Xe] if Faial hit a parser limitation)."
        )

    audit_warns = ledger.get("audit_warnings") or []
    if audit_warns:
        ed_all = [str(p) for p in (ledger.get("edited_cuda_files") or []) if p]
        a_msg = (
            "Unresolved `EXIT 2 [AUDIT_WARNINGS]` — inspect with `audit --full` / `xe-audit --full` and fix ISA, OR wire into "
            "`triage` + pass `check-coverage` with profiler/ablation proof: " + " | ".join(audit_warns[:2])
        )
        if ed_all and all(_is_scratch_path(p) for p in ed_all):
            for sp in ed_all:
                if sp not in scratch_open:
                    scratch_open.append(sp)
            if any(sp not in reminded_scratch for sp in ed_all):
                scratch_reasons.append(a_msg)
        else:
            reasons.append(a_msg)

    unrem_all = [p for p in scratch_open if p not in reminded_scratch]
    if scratch_reasons:
        reasons.extend(scratch_reasons)
        reasons.append(
            "[Scratch Kernel Reminder (1/1): ephemeral `scratch/` kernel probe reminded once; "
            "subsequent Stop will not block for this scratch file.]"
        )
    if unrem_all:
        sr_list = list(ledger.get("scratch_stop_reminded") or [])
        for sp in unrem_all:
            if sp not in sr_list:
                sr_list.append(sp)
        ledger["scratch_stop_reminded"] = sr_list

    if not reasons:
        if unrem_all or bg_ch:
            _save_ledger(art_dir, ledger)
        return {}

    ledger["stop_blocks_this_turn"] = int(ledger.get("stop_blocks_this_turn", 0)) + 1
    _save_ledger(art_dir, ledger)
    return {"decision": "continue", "reason": "\n".join(reasons)}



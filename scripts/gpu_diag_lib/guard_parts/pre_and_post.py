"""Triage guard PreToolUse, PostToolUse, and PreInvocation hook handlers."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from .ledger_and_scope import (
    _FAIAL_BLOCKED_ALL_SUBCMDS,
    _FAIAL_BLOCKED_SOFT_SUBCMDS,
    _GIT_COMMIT_RE,
    _GPU_DIAG_INSPECT_SUBCMDS,
    _NATIVE_FAIAL_CMD_RE,
    _NATIVE_INSPECT_CMD_RE,
    _NATIVE_VERIFY_CMD_RE,
    _PY_INLINE_CODE_RE,
    _REAL_INSPECT_REPORT_RE,
    AUDIT_WARN_RE,
    FAIAL_FAIL_RE,
    FAIAL_REAL_RACE_RE,
    MAX_BLIND_EDITS,
    PURE_INT_BAN_PATTERNS,
    PURE_INT_GUARD,
    SKILL_MD,
    _active_faial_records,
    _apply_sanitize_exemptions,
    _check_faial_silencing,
    _extract_faial_target_from_tokens,
    _extract_faial_warnings,
    _extract_tool_call,
    _faial_followup_sig,
    _file_has_shared_and_sync,
    _file_sha16,
    _format_faial_followup_message,
    _has_hard_faial_failure,
    _has_shell_bypass,
    _is_cuda_path,
    _is_gpu_kernel_path,
    _is_opencl_path,
    _is_valid_manifest,
    _latest_compaction_step,
    _manifest_covers_audit,
    _parse_gpu_diag_invocations,
    _prune_deleted,
    _read_recent_cmd_output,
    _resolve_base_dir,
    _save_ledger,
    _scan_bg_faial_results,
    _sync_faial_warnings_flat,
)


def _handle_pre_tool_use(
    payload: dict[str, Any],
    ledger: dict[str, Any],
    art_dir: Path | None = None,
) -> dict[str, Any]:
    tname, args = _extract_tool_call(payload)
    ws_pre = payload.get("workspacePaths") if isinstance(payload.get("workspacePaths"), list) else []

    if tname == "run_command":
        cmd = str(args.get("CommandLine") or "")
        sil_err = _check_faial_silencing(cmd)
        if sil_err:
            return {"decision": "deny", "reason": sil_err}

        bg_ch = _scan_bg_faial_results(str(payload.get("transcriptPath") or ""), ledger, ws_pre)
        _prune_deleted(ledger)
        if bg_ch and art_dir is not None:
            _save_ledger(art_dir, ledger)

        recs = _active_faial_records(ledger, ws_pre)
        has_fallback_fail = bool(
            not recs
            and ledger.get("faial_parse_failed")
            and not ledger.get("sanitize_ok")
            and not (ledger.get("faial_warnings_by_key") or {})
        )
        if recs or has_fallback_fail:
            if _GIT_COMMIT_RE.search(cmd):
                return {
                    "decision": "deny",
                    "reason": _format_faial_followup_message(
                        recs,
                        fallback=has_fallback_fail,
                        heading="GPU Profile Triage Gate (unresolved faial failure — `git commit` blocked):",
                    ),
                }
            invs = _parse_gpu_diag_invocations(cmd)
            blocked_set = _FAIAL_BLOCKED_ALL_SUBCMDS if (has_fallback_fail or _has_hard_faial_failure(recs)) else _FAIAL_BLOCKED_SOFT_SUBCMDS
            for sc, *_ in invs:
                if sc in blocked_set:
                    return {
                        "decision": "deny",
                        "reason": _format_faial_followup_message(
                            recs,
                            fallback=has_fallback_fail,
                            heading=f"GPU Profile Triage Gate (unresolved faial failure — `{sc}` blocked):",
                        ),
                    }
        return {"decision": "allow"}

    if tname not in ("edit_file", "write_file"):
        return {"decision": "allow"}

    path_str = str(args.get("Path") or "")
    if not _is_gpu_kernel_path(path_str):
        return {"decision": "allow"}

    # 1. SKILL.md full-read gate (post-compaction OR after a sliced partial read)
    cp_step = _latest_compaction_step(str(payload.get("transcriptPath") or ""))
    if ledger.get("triage_active") and SKILL_MD.is_file() and (cp_step >= 0 or ledger.get("skill_read_partial")):
        cur_sha = _file_sha16(SKILL_MD)
        if int(ledger.get("skill_read_epoch", -2)) != cp_step or ledger.get("skill_read_sha") != cur_sha or ledger.get("skill_read_partial"):
            return {
                "decision": "deny",
                "reason": (
                    "GPU Profile Triage Gate (post-compaction / full SKILL.md read): "
                    f"Call `read_file` on `{SKILL_MD}` IN FULL (no StartLine/EndLine slice) before editing `{path_str}`."
                ),
            }

    # 2. 100% check-coverage gate before editing GPU kernel code after triage/manifest
    pending_mf = str(ledger.get("pending_manifest") or "").strip()
    if pending_mf and _is_valid_manifest(pending_mf):
        return {
            "decision": "deny",
            "reason": (
                f"GPU Profile Triage Gate (100% coverage): manifest `{pending_mf}` has not passed "
                "`gpu_diag.py check-coverage` yet. Fill every finding disposition and pass "
                f"`gpu_diag.py check-coverage` before editing `{path_str}`."
            ),
        }

    # 3. 2-Edit Blind-Loop Stop-Loss Gate
    if MAX_BLIND_EDITS > 0:
        streaks = ledger.get("cuda_edit_streak") or {}
        key = str(Path(path_str).resolve())
        cnt = int(streaks.get(key, 0))
        if cnt >= MAX_BLIND_EDITS:
            return {
                "decision": "deny",
                "reason": (
                    f"2-Edit Stop-Loss Gate: `{path_str}` was edited {cnt} times in a row without "
                    "profiler/ISA/DRF inspection. Run `gpu_diag.py` (`audit`/`xe-audit`, `ptxas-matrix`/`xe-ocloc-matrix`, "
                    "`faial`/`xe-faial`, `ncu-capture`/`xe-hotspots`, `sanitize`/`xe-sanitize`) before editing again."
                ),
            }

    # 4. Optional Pure-INT Materialization Gate (CUDA kernels)
    if PURE_INT_GUARD and _is_cuda_path(path_str):
        chunks: list[str] = []
        if tname == "write_file":
            chunks.append(str(args.get("Content") or ""))
        else:
            if args.get("Replacement") is not None:
                chunks.append(str(args["Replacement"]))
            for ed in args.get("Edits") or []:
                if isinstance(ed, dict) and ed.get("Replacement") is not None:
                    chunks.append(str(ed["Replacement"]))
        text = "\n".join(chunks)
        for pat, label in PURE_INT_BAN_PATTERNS:
            m = pat.search(text)
            if m:
                return {
                    "decision": "deny",
                    "reason": f"Pure-INT Materialization Gate: forbidden {label} in `{path_str}` near `{m.group(0)}`.",
                }

    return {"decision": "allow"}


def _handle_post_tool_use(payload: dict[str, Any], art_dir: Path, ledger: dict[str, Any]) -> dict[str, Any]:
    tname, args = _extract_tool_call(payload)
    err_str = str(payload.get("error") or "")
    cp_step = _latest_compaction_step(str(payload.get("transcriptPath") or ""))

    if tname == "read_file":
        if err_str:
            return {}
        p_raw = str(args.get("Path") or "")
        is_sliced = (
            (args.get("StartLine") is not None)
            or (args.get("EndLine") is not None)
            or (args.get("ByteOffset") not in (None, 0))
        )
        if p_raw:
            p_cand = Path(p_raw).expanduser()
            if not p_cand.is_absolute():
                p_cand = _resolve_base_dir(None, payload) / p_cand
            if p_cand.resolve() == SKILL_MD.resolve():
                ledger["triage_active"] = True
                cur_sha = _file_sha16(SKILL_MD)
                already_full = (
                    int(ledger.get("skill_read_epoch", -2)) == cp_step
                    and str(ledger.get("skill_read_sha") or "") == cur_sha
                    and not ledger.get("skill_read_partial")
                )
                if is_sliced:
                    if not already_full:
                        ledger["skill_read_partial"] = True
                else:
                    ledger["skill_read_epoch"] = cp_step
                    ledger["skill_read_sha"] = cur_sha
                    ledger["skill_read_partial"] = False
                _save_ledger(art_dir, ledger)
        return {}

    if tname in ("edit_file", "write_file") and not err_str:
        path_str = str(args.get("Path") or "")
        if _is_gpu_kernel_path(path_str):
            p_ed = Path(path_str).expanduser()
            if not p_ed.is_absolute():
                p_ed = _resolve_base_dir(None, payload) / p_ed
            norm = str(p_ed.resolve())
            ledger["dirty_after_edit"] = True
            ledger["last_edit_path"] = norm
            d_files = list(ledger.get("dirty_files") or [])
            if norm not in d_files:
                d_files.append(norm)
            ledger["dirty_files"] = d_files
            ed_cu = list(ledger.get("edited_cuda_files") or [])
            if norm not in ed_cu:
                ed_cu.append(norm)
            ledger["edited_cuda_files"] = ed_cu
            if _is_opencl_path(norm):
                ledger["xe_sanitize_ok"] = False
                ledger["xe_sync_check_ok"] = False
            else:
                ledger["sanitize_ok"] = False
            streaks = dict(ledger.get("cuda_edit_streak") or {})
            streaks[norm] = int(streaks.get(norm, 0)) + 1
            ledger["cuda_edit_streak"] = streaks
            if _file_has_shared_and_sync(norm):
                unv = list(ledger.get("unverified_faial_cuda") or [])
                if norm not in unv:
                    unv.append(norm)
                ledger["unverified_faial_cuda"] = unv
            _save_ledger(art_dir, ledger)
        return {}

    if tname == "run_command":
        cmd = str(args.get("CommandLine") or "")
        step_idx = int(payload.get("stepIdx", -1)) if isinstance(payload.get("stepIdx"), int) else -1
        out_text = _read_recent_cmd_output(str(payload.get("transcriptPath") or ""), step_idx)
        failed = bool(err_str)

        invocations = _parse_gpu_diag_invocations(cmd)
        if invocations:
            ledger["triage_active"] = True

        has_real_diag_inspect = any(sc in _GPU_DIAG_INSPECT_SUBCMDS for sc, *_ in invocations)
        is_py_inline = bool(_PY_INLINE_CODE_RE.search(cmd))
        inspect_ran_real = (not failed) or bool(_REAL_INSPECT_REPORT_RE.search(out_text))
        if inspect_ran_real and (has_real_diag_inspect or (not is_py_inline and _NATIVE_INSPECT_CMD_RE.search(cmd))):
            ledger["cuda_edit_streak"] = {}
        if not failed and (has_real_diag_inspect or (not is_py_inline and _NATIVE_VERIFY_CMD_RE.search(cmd))):
            ledger["dirty_after_edit"] = False
            ledger["dirty_files"] = []

        handled_faial = False
        for subcmd, out_file, out_dir, sub_toks, inv_dir, trailing_op in invocations:
            base_d = _resolve_base_dir(inv_dir, payload)
            if subcmd == "triage" and (out_dir or out_file) and not failed:
                triage_dir = Path(str(out_dir or out_file)).expanduser()
                if not triage_dir.is_absolute():
                    triage_dir = base_d / triage_dir
                mf = triage_dir / "diag_manifest.json"
                if _is_valid_manifest(str(mf)):
                    ledger["pending_manifest"] = str(mf.resolve())
            elif subcmd == "manifest" and out_file and not failed:
                mf_p = Path(out_file).expanduser()
                if not mf_p.is_absolute():
                    mf_p = base_d / mf_p
                if _is_valid_manifest(str(mf_p)):
                    ledger["pending_manifest"] = str(mf_p.resolve())
            elif subcmd == "check-coverage" and not failed:
                # Reject shell-chaining / pipe / /dev/null bypasses, explicit `"passed": false`, and mismatched manifest paths.
                cov_failed_out = bool(re.search(r'"passed"\s*:\s*false', out_text, re.IGNORECASE))
                cov_has_pass = (not out_text.strip()) or bool(re.search(r'"passed"\s*:\s*true|\bPASS\b', out_text, re.IGNORECASE))
                if not _has_shell_bypass(cmd, trailing_op, sub_toks) and not cov_failed_out and cov_has_pass:
                    pend = str(ledger.get("pending_manifest") or "")
                    mf_ok = True
                    checked_mf_resolved = ""
                    pos_args: list[str] = []
                    skip_next = False
                    for st in sub_toks:
                        if skip_next:
                            skip_next = False
                            continue
                        if st in ("--headroom", "--prev-manifest", "--out", "--json-out"):
                            skip_next = True
                            continue
                        if st.startswith("-") or st in (">", "&>", "1>", "2>"):
                            continue
                        pos_args.append(st)
                    if pos_args:
                        try:
                            mf_arg = Path(pos_args[0]).expanduser()
                            if not mf_arg.is_absolute():
                                mf_arg = base_d / mf_arg
                            checked_mf_resolved = str(mf_arg.resolve())
                        except OSError:
                            checked_mf_resolved = ""
                    if pend:
                        if checked_mf_resolved:
                            try:
                                pend_p = Path(pend).expanduser()
                                if not pend_p.is_absolute():
                                    pend_p = base_d / pend_p
                                mf_ok = (Path(checked_mf_resolved) == pend_p.resolve())
                            except OSError:
                                mf_ok = False
                        else:
                            mf_ok = False
                    if mf_ok:
                        ledger["pending_manifest"] = ""
                        if checked_mf_resolved and _manifest_covers_audit(checked_mf_resolved):
                            ledger["audit_warnings"] = []
            elif subcmd in ("audit", "xe-audit", "xe-cpu-audit"):
                if AUDIT_WARN_RE.search(out_text) or "exit status 2" in err_str.lower():
                    m_aw = AUDIT_WARN_RE.search(out_text)
                    ledger["audit_warnings"] = [m_aw.group(0).strip() if m_aw else "EXIT 2 [AUDIT_WARNINGS]"]
                elif not failed and not _has_shell_bypass(cmd, trailing_op, sub_toks) and "--allow-warnings" not in sub_toks:
                    ledger["audit_warnings"] = []
            elif subcmd in ("faial", "xe-faial"):
                handled_faial = True
                warns = _extract_faial_warnings(out_text)
                if "--allow-cost-warnings" in sub_toks and not failed:
                    warns = [w for w in warns if not re.search(r"FAIAL_COST_(?:BC_NONZERO|UA_UNCOALESCED)|FAIAL_COST_WARNINGS", w)]
                faial_bad = failed or _has_shell_bypass(cmd, trailing_op, sub_toks) or bool(FAIAL_FAIL_RE.search(out_text)) or bool(warns)
                tgt_file = _extract_faial_target_from_tokens(sub_toks, base_d)
                is_ocl = (subcmd == "xe-faial") or _is_opencl_path(tgt_file)
                by_key = dict(ledger.get("faial_warnings_by_key") or {})
                wkey = tgt_file or ("xe_default" if is_ocl else "default")
                if faial_bad:
                    ledger["faial_parse_failed"] = True
                    by_key[wkey] = {
                        "file": tgt_file,
                        "platform": "opencl" if is_ocl else "cuda",
                        "warnings": warns[:5] if warns else ["FAIAL_COMMAND_FAILED"],
                    }
                    ledger["faial_warnings_by_key"] = by_key
                    _sync_faial_warnings_flat(ledger)
                    _apply_sanitize_exemptions(ledger)
                else:
                    unv = list(ledger.get("unverified_faial_cuda") or [])
                    if tgt_file:
                        tgt_p = Path(tgt_file)
                        remaining: list[str] = []
                        for p in unv:
                            try:
                                if Path(p).resolve() == tgt_p.resolve():
                                    continue
                            except OSError:
                                if p == tgt_file:
                                    continue
                            remaining.append(p)
                    else:
                        remaining = [p for p in unv if p not in sub_toks]
                    ledger["unverified_faial_cuda"] = remaining
                    if wkey in by_key:
                        del by_key[wkey]
                    elif tgt_file:
                        tgt_res = str(Path(tgt_file).resolve()) if Path(tgt_file).is_absolute() else tgt_file
                        for k in list(by_key.keys()):
                            kf = str((by_key[k] or {}).get("file") or k)
                            if kf == tgt_res:
                                del by_key[k]
                    else:
                        # Never wipe unrelated files' real FAIAL_DRF_RACE when target file wasn't parsed
                        for k in list(by_key.keys()):
                            ws_k = (by_key[k] or {}).get("warnings") or []
                            if not any(FAIAL_REAL_RACE_RE.search(str(w)) for w in ws_k):
                                del by_key[k]
                    ledger["faial_warnings_by_key"] = by_key
                    _sync_faial_warnings_flat(ledger)
                    if not remaining and not ledger.get("faial_warnings"):
                        ledger["faial_parse_failed"] = False
                        ledger["faial_followup_notified_sig"] = ""
            elif subcmd == "sanitize" and not failed:
                # Require all-4 tools (no `--tools memcheck` subset) before granting runtime DRF exemption.
                is_partial_tools = False
                for ti, t in enumerate(sub_toks):
                    tval = ""
                    if t == "--tools" and ti + 1 < len(sub_toks):
                        tval = sub_toks[ti + 1]
                    elif t.startswith("--tools="):
                        tval = t.split("=", 1)[1]
                    if tval:
                        tset = {x.strip().lower() for x in tval.split(",") if x.strip()}
                        if not {"memcheck", "initcheck", "racecheck", "synccheck"}.issubset(tset):
                            is_partial_tools = True
                san_failed_out = bool(re.search(r'"passed"\s*:\s*false|\bFAIL\b', out_text))
                san_has_pass = (not out_text.strip()) or bool(re.search(r'"passed"\s*:\s*true|\bPASS\b', out_text))
                if not is_partial_tools and not _has_shell_bypass(cmd, trailing_op, sub_toks) and not san_failed_out and san_has_pass:
                    ledger["sanitize_ok"] = True
                    _apply_sanitize_exemptions(ledger)
            elif subcmd in ("xe-sync-check", "sync-check") and not failed:
                tgt_sc = _extract_faial_target_from_tokens(sub_toks, base_d)
                if subcmd == "xe-sync-check" or _is_opencl_path(tgt_sc):
                    sc_failed = bool(re.search(r'"passed"\s*:\s*false|\bFAIL\b', out_text))
                    sc_pass = (not out_text.strip()) or bool(re.search(r'"passed"\s*:\s*true|\bPASS\b', out_text))
                    if not _has_shell_bypass(cmd, trailing_op, sub_toks) and not sc_failed and sc_pass:
                        ledger["xe_sync_check_ok"] = True
                        _apply_sanitize_exemptions(ledger)
            elif subcmd == "xe-sanitize" and not failed:
                xs_failed = bool(re.search(r'"passed"\s*:\s*false|\bFAIL\b', out_text))
                xs_pass = (not out_text.strip()) or bool(re.search(r'"passed"\s*:\s*true|\bPASS\b', out_text))
                if not _has_shell_bypass(cmd, trailing_op, sub_toks) and not xs_failed and xs_pass:
                    ledger["xe_sanitize_ok"] = True
                    _apply_sanitize_exemptions(ledger)

        if not handled_faial and not is_py_inline and _NATIVE_FAIAL_CMD_RE.search(cmd):
            n_warns = _extract_faial_warnings(out_text)
            if failed or bool(FAIAL_FAIL_RE.search(out_text)) or bool(n_warns):
                by_key = dict(ledger.get("faial_warnings_by_key") or {})
                by_key["native_faial"] = {
                    "file": "",
                    "platform": "cuda",
                    "warnings": n_warns[:5] if n_warns else ["FAIAL_COMMAND_FAILED"],
                }
                ledger["faial_parse_failed"] = True
                ledger["faial_warnings_by_key"] = by_key
                _sync_faial_warnings_flat(ledger)
                _apply_sanitize_exemptions(ledger)

        _save_ledger(art_dir, ledger)
    return {}


def _handle_pre_invocation(payload: dict[str, Any], art_dir: Path, ledger: dict[str, Any]) -> dict[str, Any]:
    tp = str(payload.get("transcriptPath") or "")
    ws_pi = payload.get("workspacePaths") if isinstance(payload.get("workspacePaths"), list) else []
    cp_step = _latest_compaction_step(tp)
    notices: list[str] = []
    dirty = False

    if _scan_bg_faial_results(tp, ledger, ws_pi):
        dirty = True
    _prune_deleted(ledger)

    if ledger.get("triage_active") and cp_step >= 0 and cp_step != int(ledger.get("last_notified_cp", -1)):
        ledger["last_notified_cp"] = cp_step
        dirty = True
        notices.append(
            f"[GPU-PROFILE-TRIAGE COMPACTION RECOVERY] Re-read `{SKILL_MD}` before editing CUDA/OpenCL code. "
            "Do not skip check-coverage, faial/xe-faial DRF, ptxas-matrix/xe-ocloc-matrix, or EXIT 2 [AUDIT_WARNINGS]."
        )

    faial_sig = _faial_followup_sig(ledger, ws_pi)
    if faial_sig:
        if faial_sig != str(ledger.get("faial_followup_notified_sig") or ""):
            ledger["faial_followup_notified_sig"] = faial_sig
            dirty = True
            recs = _active_faial_records(ledger, ws_pi)
            notices.append(
                _format_faial_followup_message(
                    recs,
                    fallback=(not recs),
                )
            )
    elif ledger.get("faial_followup_notified_sig"):
        ledger["faial_followup_notified_sig"] = ""
        dirty = True

    if dirty:
        _save_ledger(art_dir, ledger)
    if notices:
        return {
            "injectSteps": [
                {
                    "systemMessage": {
                        "systemMessage": "\n\n".join(notices)
                    }
                }
            ],
            "terminationBehavior": "",
        }
    return {}



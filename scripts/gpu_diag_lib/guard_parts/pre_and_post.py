"""Triage guard PreToolUse, PostToolUse, and PreInvocation hook handlers."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from .ledger_and_scope import (
    _GPU_DIAG_INSPECT_SUBCMDS,
    _NATIVE_INSPECT_CMD_RE,
    _NATIVE_VERIFY_CMD_RE,
    _PY_INLINE_CODE_RE,
    _REAL_INSPECT_REPORT_RE,
    AUDIT_WARN_RE,
    FAIAL_FAIL_RE,
    FAIAL_REAL_RACE_RE,
    FAIAL_WARN_RE,
    MAX_BLIND_EDITS,
    PURE_INT_BAN_PATTERNS,
    PURE_INT_GUARD,
    SKILL_MD,
    _apply_sanitize_exemptions,
    _extract_faial_target_from_tokens,
    _extract_tool_call,
    _file_has_shared_and_sync,
    _file_sha16,
    _has_shell_bypass,
    _is_cuda_path,
    _is_valid_manifest,
    _latest_compaction_step,
    _manifest_covers_audit,
    _parse_gpu_diag_invocations,
    _read_recent_cmd_output,
    _resolve_base_dir,
    _save_ledger,
    _sync_faial_warnings_flat,
)


def _handle_pre_tool_use(payload: dict[str, Any], ledger: dict[str, Any]) -> dict[str, Any]:
    tname, args = _extract_tool_call(payload)
    if tname not in ("edit_file", "write_file"):
        return {"decision": "allow"}

    path_str = str(args.get("Path") or "")
    if not _is_cuda_path(path_str):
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

    # 2. 100% check-coverage gate before editing CUDA code after triage/manifest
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
                    "profiler/SASS/DRF inspection. Run `gpu_diag.py` (`audit`, `ptxas-matrix`, `faial`, "
                    "`ncu-capture`, `sanitize`) or `cuobjdump`/`nvdisasm` before editing again."
                ),
            }

    # 4. Optional Pure-INT Materialization Gate
    if PURE_INT_GUARD:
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
        if _is_cuda_path(path_str):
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
            elif subcmd == "audit":
                if AUDIT_WARN_RE.search(out_text) or "exit status 2" in err_str.lower():
                    m_aw = AUDIT_WARN_RE.search(out_text)
                    ledger["audit_warnings"] = [m_aw.group(0).strip() if m_aw else "EXIT 2 [AUDIT_WARNINGS]"]
                elif not failed and not _has_shell_bypass(cmd, trailing_op, sub_toks) and "--allow-warnings" not in sub_toks:
                    ledger["audit_warnings"] = []
            elif subcmd == "faial":
                warns = [m.group(0).strip() for m in FAIAL_WARN_RE.finditer(out_text)]
                has_specific_cost = any(
                    re.search(r"FAIAL_COST_(?:BC_NONZERO|UA_UNCOALESCED|(?:BC|UA)_WARNING)", w)
                    for w in warns
                )
                if has_specific_cost:
                    warns = [w for w in warns if not re.match(r"EXIT\s+2\s+\[FAIAL_COST_WARNINGS\]", w)]
                if "--allow-cost-warnings" in sub_toks and not failed:
                    warns = [w for w in warns if not re.search(r"FAIAL_COST_(?:BC_NONZERO|UA_UNCOALESCED)|FAIAL_COST_WARNINGS", w)]
                faial_bad = failed or _has_shell_bypass(cmd, trailing_op, sub_toks) or bool(FAIAL_FAIL_RE.search(out_text)) or bool(warns)
                tgt_file = _extract_faial_target_from_tokens(sub_toks, base_d)
                by_key = dict(ledger.get("faial_warnings_by_key") or {})
                wkey = tgt_file or "default"
                if faial_bad:
                    ledger["faial_parse_failed"] = True
                    by_key[wkey] = {"file": tgt_file, "warnings": warns[:5] if warns else ["FAIAL_COMMAND_FAILED"]}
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

        _save_ledger(art_dir, ledger)
    return {}


def _handle_pre_invocation(payload: dict[str, Any], art_dir: Path, ledger: dict[str, Any]) -> dict[str, Any]:
    cp_step = _latest_compaction_step(str(payload.get("transcriptPath") or ""))
    if ledger.get("triage_active") and cp_step >= 0 and cp_step != int(ledger.get("last_notified_cp", -1)):
        ledger["last_notified_cp"] = cp_step
        _save_ledger(art_dir, ledger)
        return {
            "injectSteps": [
                {
                    "systemMessage": {
                        "systemMessage": (
                            f"[GPU-PROFILE-TRIAGE COMPACTION RECOVERY] Re-read `{SKILL_MD}` before editing CUDA code. "
                            "Do not skip check-coverage, faial DRF, ptxas-matrix, or EXIT 2 [AUDIT_WARNINGS]."
                        )
                    }
                }
            ]
        }
    return {}



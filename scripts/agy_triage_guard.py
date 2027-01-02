#!/usr/bin/env python3
"""Portable Antigravity lifecycle hook enforcing gpu-profile-triage anti-inaction gates."""
from __future__ import annotations

import json
import sys
from pathlib import Path

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from gpu_diag_lib.guard_parts.ledger_and_scope import (  # noqa: E402
    _CMD_PREFIX_RE,
    _FAIAL_BLOCKED_ALL_SUBCMDS,
    _FAIAL_BLOCKED_SOFT_SUBCMDS,
    _GIT_COMMIT_RE,
    _GPU_DIAG_INSPECT_SUBCMDS,
    _NATIVE_FAIAL_CMD_RE,
    _NATIVE_INSPECT_CMD_RE,
    _NATIVE_VERIFY_CMD_RE,
    _PY_INLINE_CODE_RE,
    _REAL_INSPECT_REPORT_RE,
    _SHELL_BYPASS_RE,
    ASYNC_OR_GRID_SYNC_RE,
    AUDIT_WARN_RE,
    CUDA_EXTS,
    FAIAL_FAIL_RE,
    FAIAL_REAL_RACE_RE,
    FAIAL_SANITIZER_EXEMPT_RE,
    FAIAL_WARN_RE,
    GPU_DIAG_PY,
    INSPECT_CMD_RE,
    MAX_BLIND_EDITS,
    MAX_STOP_BLOCKS,
    OPENCL_EXTS,
    OPENCL_LOCAL_RE,
    OPENCL_SYNC_RE,
    PURE_INT_BAN_PATTERNS,
    PURE_INT_GUARD,
    SHARED_MEM_RE,
    SKILL_MD,
    SKILL_ROOT,
    SYNC_BAR_RE,
    VERIFY_CMD_RE,
    _active_faial_records,
    _active_faial_warnings,
    _apply_sanitize_exemptions,
    _check_faial_silencing,
    _emit,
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
    _is_in_scope_faial_file,
    _is_opencl_path,
    _is_valid_manifest,
    _latest_compaction_step,
    _ledger_path,
    _load_ledger,
    _manifest_covers_audit,
    _nearest_git_root,
    _parse_gpu_diag_invocations,
    _prune_deleted,
    _read_recent_cmd_output,
    _resolve_base_dir,
    _save_ledger,
    _scan_bg_faial_results,
    _sync_faial_warnings_flat,
)
from gpu_diag_lib.guard_parts.pre_and_post import (  # noqa: E402
    _handle_post_tool_use,
    _handle_pre_invocation,
    _handle_pre_tool_use,
)
from gpu_diag_lib.guard_parts.stop_gate import _handle_stop  # noqa: E402


def main() -> int:
    event = ""
    try:
        payload = json.load(sys.stdin)
        if not isinstance(payload, dict):
            _emit({})
            return 0
        event = str(payload.get("hookEventName") or "")
        art_dir = Path(str(payload.get("artifactDirectoryPath") or "/tmp/agy_gpu_triage_guard"))
        ledger = _load_ledger(art_dir)
        if event == "PreToolUse":
            _emit(_handle_pre_tool_use(payload, ledger, art_dir))
        elif event == "PostToolUse":
            _emit(_handle_post_tool_use(payload, art_dir, ledger))
        elif event == "PreInvocation":
            _emit(_handle_pre_invocation(payload, art_dir, ledger))
        elif event == "Stop":
            _emit(_handle_stop(payload, art_dir, ledger))
        else:
            _emit({})
        return 0
    except Exception:
        _emit({"decision": "allow"} if event == "PreToolUse" else {})
        return 0


if __name__ == "__main__":
    raise SystemExit(main())

__all__ = [
    "ASYNC_OR_GRID_SYNC_RE",
    "AUDIT_WARN_RE",
    "CUDA_EXTS",
    "FAIAL_FAIL_RE",
    "FAIAL_REAL_RACE_RE",
    "FAIAL_SANITIZER_EXEMPT_RE",
    "FAIAL_WARN_RE",
    "GPU_DIAG_PY",
    "INSPECT_CMD_RE",
    "MAX_BLIND_EDITS",
    "MAX_STOP_BLOCKS",
    "OPENCL_EXTS",
    "OPENCL_LOCAL_RE",
    "OPENCL_SYNC_RE",
    "PURE_INT_BAN_PATTERNS",
    "PURE_INT_GUARD",
    "SHARED_MEM_RE",
    "SKILL_MD",
    "SKILL_ROOT",
    "SYNC_BAR_RE",
    "VERIFY_CMD_RE",
    "_CMD_PREFIX_RE",
    "_FAIAL_BLOCKED_ALL_SUBCMDS",
    "_FAIAL_BLOCKED_SOFT_SUBCMDS",
    "_GIT_COMMIT_RE",
    "_GPU_DIAG_INSPECT_SUBCMDS",
    "_NATIVE_FAIAL_CMD_RE",
    "_NATIVE_INSPECT_CMD_RE",
    "_NATIVE_VERIFY_CMD_RE",
    "_PY_INLINE_CODE_RE",
    "_REAL_INSPECT_REPORT_RE",
    "_SHELL_BYPASS_RE",
    "_active_faial_records",
    "_active_faial_warnings",
    "_apply_sanitize_exemptions",
    "_check_faial_silencing",
    "_emit",
    "_extract_faial_target_from_tokens",
    "_extract_faial_warnings",
    "_extract_tool_call",
    "_faial_followup_sig",
    "_file_has_shared_and_sync",
    "_file_sha16",
    "_format_faial_followup_message",
    "_handle_post_tool_use",
    "_handle_pre_invocation",
    "_handle_pre_tool_use",
    "_handle_stop",
    "_has_hard_faial_failure",
    "_has_shell_bypass",
    "_is_cuda_path",
    "_is_gpu_kernel_path",
    "_is_in_scope_faial_file",
    "_is_opencl_path",
    "_is_valid_manifest",
    "_latest_compaction_step",
    "_ledger_path",
    "_load_ledger",
    "_manifest_covers_audit",
    "_nearest_git_root",
    "_parse_gpu_diag_invocations",
    "_prune_deleted",
    "_read_recent_cmd_output",
    "_resolve_base_dir",
    "_save_ledger",
    "_scan_bg_faial_results",
    "_sync_faial_warnings_flat",
    "main",
]

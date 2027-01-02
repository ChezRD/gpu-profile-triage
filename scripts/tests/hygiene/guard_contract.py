"""agy_triage_guard public stdin/stdout hook contract tests."""
from __future__ import annotations

import json

from ..helpers import (
    DIAG,
)
from .cli_common import (
    _invoke_guard,
    _write_transcript_cmd_output,
)


class TestAgyTriageGuardPublicContractMixin:
    """Contract: `agy_triage_guard.py` stdin/stdout protojson lifecycle (PostToolUse + Stop)."""

    def test_stop_prunes_deleted_file_faial_warnings_via_public_hook_protocol(self) -> None:
        art_dir = self.td / "art_deleted"
        art_dir.mkdir()
        transcript = self.td / "transcript_deleted.jsonl"
        stale_cu = self.td / "stale_kernel.cu"
        stale_cu.write_text("__global__ void k(){}\n", encoding="utf-8")

        # 1. PostToolUse records a real Faial UA warning on `stale_cu`
        _write_transcript_cmd_output(
            transcript, 10,
            f"Faial (ua): {stale_cu} | FAIL (1 failure(s))\n"
            "  [FAIL] FAIAL_COST_UA_WARNING: undefined variable: head_dim\n",
        )
        _invoke_guard({
            "hookEventName": "PostToolUse",
            "artifactDirectoryPath": str(art_dir),
            "transcriptPath": str(transcript),
            "stepIdx": 10,
            "toolCall": {
                "name": "run_command",
                "args": {"CommandLine": f"python3 {DIAG} faial {stale_cu} --mode ua"},
            },
            "error": "exit status 1",
        })

        # While file exists, Stop MUST block with decision=continue
        stop_live = _invoke_guard({
            "hookEventName": "Stop",
            "artifactDirectoryPath": str(art_dir),
            "terminationReason": "NO_TOOL_CALL",
            "fullyIdle": True,
            "continuationActive": False,
        })
        self.assertEqual(stop_live.get("decision"), "continue")
        self.assertIn("FAIAL_COST_UA_WARNING", stop_live.get("reason", ""))

        # Once `stale_cu` is deleted from disk, Stop MUST prune stale warning and allow stopping
        stale_cu.unlink()
        stop_after_del = _invoke_guard({
            "hookEventName": "Stop",
            "artifactDirectoryPath": str(art_dir),
            "terminationReason": "NO_TOOL_CALL",
            "fullyIdle": True,
            "continuationActive": False,
        })
        self.assertEqual(stop_after_del, {})

    def test_sanitize_pass_exempts_faial_timeout_but_never_real_drf_race_via_public_hook(self) -> None:
        art_dir = self.td / "art_exempt"
        art_dir.mkdir()
        transcript = self.td / "transcript_exempt.jsonl"
        cu_to = self.td / "timeout_kernel.cu"
        cu_to.write_text("__global__ void k(){}\n", encoding="utf-8")
        cu_race = self.td / "race_kernel.cu"
        cu_race.write_text("__global__ void k(){}\n", encoding="utf-8")

        # 1. Faial timeout on cu_to blocks Stop before sanitize
        _write_transcript_cmd_output(
            transcript, 20,
            f"Faial (drf): {cu_to} | FAIL (1 failure(s))\n  [FAIL] FAIAL_DRF_TIMEOUT(45s)\n",
        )
        _invoke_guard({
            "hookEventName": "PostToolUse",
            "artifactDirectoryPath": str(art_dir),
            "transcriptPath": str(transcript),
            "stepIdx": 20,
            "toolCall": {"name": "run_command", "args": {"CommandLine": f"python3 {DIAG} faial {cu_to} --mode drf"}},
            "error": "exit status 1",
        })
        self.assertEqual(
            _invoke_guard({
                "hookEventName": "Stop",
                "artifactDirectoryPath": str(art_dir),
                "terminationReason": "NO_TOOL_CALL",
                "fullyIdle": True,
            }).get("decision"),
            "continue",
        )

        # 2. Passing 4-tool sanitize exempts FAIAL_DRF_TIMEOUT
        _write_transcript_cmd_output(transcript, 21, "Compute-Sanitizer (4-tool): PASS\n")
        _invoke_guard({
            "hookEventName": "PostToolUse",
            "artifactDirectoryPath": str(art_dir),
            "transcriptPath": str(transcript),
            "stepIdx": 21,
            "toolCall": {"name": "run_command", "args": {"CommandLine": f"python3 {DIAG} sanitize -- ./test_bin"}},
            "error": "",
        })
        self.assertEqual(
            _invoke_guard({
                "hookEventName": "Stop",
                "artifactDirectoryPath": str(art_dir),
                "terminationReason": "NO_TOOL_CALL",
                "fullyIdle": True,
            }),
            {},
        )

        # 3. Real FAIAL_DRF_RACE MUST NEVER be exempted even after sanitize_ok=True
        #    (even if the same warning line also mentions an exempt analyzer note like `Unsupported loop range`)
        _write_transcript_cmd_output(
            transcript, 22,
            f"Faial (drf): {cu_race} | FAIL (1 failure(s))\n"
            "  [FAIL] FAIAL_DRF_RACE(rc=0): k_bad (Unsupported loop range)\n",
        )
        _invoke_guard({
            "hookEventName": "PostToolUse",
            "artifactDirectoryPath": str(art_dir),
            "transcriptPath": str(transcript),
            "stepIdx": 22,
            "toolCall": {"name": "run_command", "args": {"CommandLine": f"python3 {DIAG} faial {cu_race} --mode drf"}},
            "error": "exit status 1",
        })
        stop_race = _invoke_guard({
            "hookEventName": "Stop",
            "artifactDirectoryPath": str(art_dir),
            "terminationReason": "NO_TOOL_CALL",
            "fullyIdle": True,
        })
        self.assertEqual(stop_race.get("decision"), "continue")
        self.assertIn("FAIAL_DRF_RACE", stop_race.get("reason", ""))

    def test_readonly_external_faial_outside_workspace_does_not_block_stop_while_in_workspace_or_edited_blocks(self) -> None:
        art_dir = self.td / "art_scope"
        art_dir.mkdir()
        transcript = self.td / "transcript_scope.jsonl"
        ws = self.td / "ws_active"
        ext = self.td / "other_repo"
        (ws / ".git").mkdir(parents=True)
        (ext / ".git").mkdir(parents=True)
        ws_cu = ws / "in_ws.cu"
        ws_cu.write_text("__global__ void k_ws(){}\n", encoding="utf-8")
        ext_cu = ext / "untouched_ext.cuh"
        ext_cu.write_text("__global__ void k_ext(){}\n", encoding="utf-8")
        ed_ext_cu = ext / "edited_ext.cu"
        ed_ext_cu.write_text("__global__ void k_ed_ext(){}\n", encoding="utf-8")

        # 1. Read-only faial on untouched external file outside workspacePaths MUST NOT block Stop
        _write_transcript_cmd_output(
            transcript, 30,
            f"Faial (drf): {ext_cu} | FAIL (1 failure(s))\n"
            "  [FAIL] FAIAL_DRF_RACE(rc=0): k_ext [CIDI] untouched_ext.cuh:1\n",
        )
        _invoke_guard({
            "hookEventName": "PostToolUse",
            "artifactDirectoryPath": str(art_dir),
            "transcriptPath": str(transcript),
            "workspacePaths": [str(ws)],
            "stepIdx": 30,
            "toolCall": {"name": "run_command", "args": {"CommandLine": f"python3 {DIAG} faial {ext_cu} --mode drf"}},
            "error": "exit status 1",
        })
        self.assertEqual(
            _invoke_guard({
                "hookEventName": "Stop",
                "artifactDirectoryPath": str(art_dir),
                "workspacePaths": [str(ws)],
                "terminationReason": "NO_TOOL_CALL",
                "fullyIdle": True,
            }),
            {},
        )

        # 2. Fail-closed: warning on IN-WORKSPACE file MUST block Stop
        _write_transcript_cmd_output(
            transcript, 31,
            f"Faial (drf): {ws_cu} | FAIL (1 failure(s))\n"
            "  [FAIL] FAIAL_DRF_RACE(rc=0): k_ws [CIDI] in_ws.cu:1\n",
        )
        _invoke_guard({
            "hookEventName": "PostToolUse",
            "artifactDirectoryPath": str(art_dir),
            "transcriptPath": str(transcript),
            "workspacePaths": [str(ws)],
            "stepIdx": 31,
            "toolCall": {"name": "run_command", "args": {"CommandLine": f"python3 {DIAG} faial {ws_cu} --mode drf"}},
            "error": "exit status 1",
        })
        st_ws = _invoke_guard({
            "hookEventName": "Stop",
            "artifactDirectoryPath": str(art_dir),
            "workspacePaths": [str(ws)],
            "terminationReason": "NO_TOOL_CALL",
            "fullyIdle": True,
        })
        self.assertEqual(st_ws.get("decision"), "continue")
        self.assertIn("k_ws", st_ws.get("reason", ""))
        self.assertNotIn("k_ext", st_ws.get("reason", ""))

        # 3. Clear ws_cu, then verify EDITED external file STILL blocks Stop
        _write_transcript_cmd_output(transcript, 32, f"Faial (drf): {ws_cu} | PASS\n")
        _invoke_guard({
            "hookEventName": "PostToolUse",
            "artifactDirectoryPath": str(art_dir),
            "transcriptPath": str(transcript),
            "workspacePaths": [str(ws)],
            "stepIdx": 32,
            "toolCall": {"name": "run_command", "args": {"CommandLine": f"python3 {DIAG} faial {ws_cu} --mode drf"}},
            "error": "",
        })
        _invoke_guard({
            "hookEventName": "PostToolUse",
            "artifactDirectoryPath": str(art_dir),
            "workspacePaths": [str(ws)],
            "stepIdx": 33,
            "toolCall": {"name": "edit_file", "args": {"Path": str(ed_ext_cu)}},
            "error": "",
        })
        _write_transcript_cmd_output(
            transcript, 34,
            f"Faial (drf): {ed_ext_cu} | FAIL (1 failure(s))\n"
            "  [FAIL] FAIAL_DRF_RACE(rc=0): k_ed_ext [CIDI] edited_ext.cu:1\n",
        )
        _invoke_guard({
            "hookEventName": "PostToolUse",
            "artifactDirectoryPath": str(art_dir),
            "transcriptPath": str(transcript),
            "workspacePaths": [str(ws)],
            "stepIdx": 34,
            "toolCall": {"name": "run_command", "args": {"CommandLine": f"python3 {DIAG} faial {ed_ext_cu} --mode drf"}},
            "error": "exit status 1",
        })
        st_ed = _invoke_guard({
            "hookEventName": "Stop",
            "artifactDirectoryPath": str(art_dir),
            "workspacePaths": [str(ws)],
            "terminationReason": "NO_TOOL_CALL",
            "fullyIdle": True,
        })
        self.assertEqual(st_ed.get("decision"), "continue")
        self.assertIn("k_ed_ext", st_ed.get("reason", ""))

    def test_guard_per_file_sanitize_clearing_and_multi_file_dirty_tracking(self) -> None:
        art_dir = self.td / "art_multi"
        art_dir.mkdir()
        tr = self.td / "tr_multi.jsonl"
        cu_a = self.td / "a_race.cu"
        cu_b = self.td / "b_timeout.cu"
        cu_a.write_text("__shared__ int s[32]; __syncthreads();\n", encoding="utf-8")
        cu_b.write_text("__shared__ int s[32]; __syncthreads();\n", encoding="utf-8")

        _invoke_guard({"hookEventName": "PostToolUse", "artifactDirectoryPath": str(art_dir), "stepIdx": 1, "toolCall": {"name": "edit_file", "args": {"Path": str(cu_a)}}, "error": ""})
        _invoke_guard({"hookEventName": "PostToolUse", "artifactDirectoryPath": str(art_dir), "stepIdx": 2, "toolCall": {"name": "edit_file", "args": {"Path": str(cu_b)}}, "error": ""})

        _write_transcript_cmd_output(tr, 3, f"Faial (drf): {cu_a} | FAIL (1 failure(s))\n  [FAIL] FAIAL_DRF_RACE(rc=0): k_a\n")
        _invoke_guard({"hookEventName": "PostToolUse", "artifactDirectoryPath": str(art_dir), "transcriptPath": str(tr), "stepIdx": 3, "toolCall": {"name": "run_command", "args": {"CommandLine": f"python3 {DIAG} faial {cu_a} --mode drf"}}, "error": "exit status 1"})
        _write_transcript_cmd_output(tr, 4, f"Faial (drf): {cu_b} | FAIL (1 failure(s))\n  [FAIL] FAIAL_DRF_TIMEOUT(45s)\n")
        _invoke_guard({"hookEventName": "PostToolUse", "artifactDirectoryPath": str(art_dir), "transcriptPath": str(tr), "stepIdx": 4, "toolCall": {"name": "run_command", "args": {"CommandLine": f"python3 {DIAG} faial {cu_b} --mode drf"}}, "error": "exit status 1"})

        _write_transcript_cmd_output(tr, 5, "Compute-Sanitizer (4-tool): PASS\n")
        _invoke_guard({"hookEventName": "PostToolUse", "artifactDirectoryPath": str(art_dir), "transcriptPath": str(tr), "stepIdx": 5, "toolCall": {"name": "run_command", "args": {"CommandLine": f"python3 {DIAG} sanitize -- ./bin"}}, "error": ""})
        st = _invoke_guard({"hookEventName": "Stop", "artifactDirectoryPath": str(art_dir), "terminationReason": "NO_TOOL_CALL", "fullyIdle": True})
        self.assertEqual(st.get("decision"), "continue")
        self.assertIn("a_race.cu", st.get("reason", ""))
        self.assertNotIn("b_timeout.cu", st.get("reason", ""), msg=f"b_timeout.cu stayed stuck in unverified_faial_cuda after sanitize: {st}")

        art2 = self.td / "art_dirty"
        art2.mkdir()
        cu_c = self.td / "c_keep.cu"
        cu_d = self.td / "d_del.cu"
        cu_c.write_text("__global__ void kc(){}\n", encoding="utf-8")
        cu_d.write_text("__global__ void kd(){}\n", encoding="utf-8")
        _invoke_guard({"hookEventName": "PostToolUse", "artifactDirectoryPath": str(art2), "stepIdx": 10, "toolCall": {"name": "edit_file", "args": {"Path": str(cu_c)}}, "error": ""})
        _invoke_guard({"hookEventName": "PostToolUse", "artifactDirectoryPath": str(art2), "stepIdx": 11, "toolCall": {"name": "edit_file", "args": {"Path": str(cu_d)}}, "error": ""})
        cu_d.unlink()
        st2 = _invoke_guard({"hookEventName": "Stop", "artifactDirectoryPath": str(art2), "terminationReason": "NO_TOOL_CALL", "fullyIdle": True})
        self.assertEqual(st2.get("decision"), "continue", msg=f"Deleting d_del.cu wrongly cleared dirty_after_edit for c_keep.cu: {st2}")
        self.assertIn("c_keep.cu", st2.get("reason", ""))

    def test_guard_verify_python_m_unittest_and_check_coverage_manifest_match(self) -> None:
        art = self.td / "art_cov_match"
        art.mkdir()
        tr = self.td / "tr_cov_match.jsonl"
        cu = self.td / "k_mod.cu"
        cu.write_text("__global__ void km() {}\n", encoding="utf-8")

        # 1) `echo "nvcc"` MUST NOT clear dirty_after_edit; `python3 -m unittest` MUST clear it
        _invoke_guard({"hookEventName": "PostToolUse", "artifactDirectoryPath": str(art), "stepIdx": 1, "toolCall": {"name": "edit_file", "args": {"Path": str(cu)}}, "error": ""})
        _invoke_guard({"hookEventName": "PostToolUse", "artifactDirectoryPath": str(art), "transcriptPath": str(tr), "stepIdx": 2, "toolCall": {"name": "run_command", "args": {"CommandLine": 'echo "nvcc ok"'}}, "error": ""})
        st_echo = _invoke_guard({"hookEventName": "Stop", "artifactDirectoryPath": str(art), "terminationReason": "NO_TOOL_CALL", "fullyIdle": True})
        self.assertEqual(st_echo.get("decision"), "continue")

        _invoke_guard({"hookEventName": "PostToolUse", "artifactDirectoryPath": str(art), "transcriptPath": str(tr), "stepIdx": 3, "toolCall": {"name": "run_command", "args": {"CommandLine": "python3 -m unittest discover -s tests"}}, "error": ""})
        st_ut = _invoke_guard({"hookEventName": "Stop", "artifactDirectoryPath": str(art), "terminationReason": "NO_TOOL_CALL", "fullyIdle": True})
        self.assertEqual(st_ut, {})

        # 2) `check-coverage` on a DIFFERENT manifest file MUST NOT clear pending_manifest
        mf_a = self.td / "mf_a.json"
        mf_b = self.td / "mf_b.json"
        mf_a.write_text(json.dumps({"kind": "manifest", "manifest_sha256": "aaa", "findings": [{"id": "F001"}]}), encoding="utf-8")
        mf_b.write_text(json.dumps({"kind": "manifest", "manifest_sha256": "bbb", "findings": [{"id": "F001"}]}), encoding="utf-8")
        _invoke_guard({"hookEventName": "PostToolUse", "artifactDirectoryPath": str(art), "transcriptPath": str(tr), "stepIdx": 4, "toolCall": {"name": "run_command", "args": {"CommandLine": f"python3 {DIAG} manifest --out {mf_a}"}}, "error": ""})
        _write_transcript_cmd_output(tr, 5, '{"kind": "coverage", "passed": true}\n')
        _invoke_guard({"hookEventName": "PostToolUse", "artifactDirectoryPath": str(art), "transcriptPath": str(tr), "stepIdx": 5, "toolCall": {"name": "run_command", "args": {"CommandLine": f"python3 {DIAG} check-coverage {mf_b} {self.td}/resp_b.json"}}, "error": ""})
        pre_denied = _invoke_guard({"hookEventName": "PreToolUse", "artifactDirectoryPath": str(art), "toolCall": {"name": "edit_file", "args": {"Path": str(cu), "Replacement": "__global__ void km() {}"}}})
        self.assertEqual(pre_denied.get("decision"), "deny", msg=f"Mismatched check-coverage wrongly cleared pending_manifest: {pre_denied}")

        # Passing check-coverage on the ACTUAL pending manifest mf_a MUST clear it
        _write_transcript_cmd_output(tr, 6, '{"kind": "coverage", "passed": true}\n')
        _invoke_guard({"hookEventName": "PostToolUse", "artifactDirectoryPath": str(art), "transcriptPath": str(tr), "stepIdx": 6, "toolCall": {"name": "run_command", "args": {"CommandLine": f"python3 {DIAG} check-coverage {mf_a} {self.td}/resp_a.json"}}, "error": ""})
        pre_ok = _invoke_guard({"hookEventName": "PreToolUse", "artifactDirectoryPath": str(art), "toolCall": {"name": "edit_file", "args": {"Path": str(cu), "Replacement": "__global__ void km() {}"}}})
        self.assertEqual(pre_ok.get("decision"), "allow")

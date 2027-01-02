"""Proof-packet, coverage, shard5, wave3, and cycle2 contract tests."""
from __future__ import annotations

import json
import subprocess
import sys

from ..helpers import (
    DIAG,
    run_diag,
)


class CoverageContractsMixin:
    def test_proof_packet_rejects_faial_report_with_cost_warnings(self) -> None:
        sys.path.insert(0, str(DIAG.parent))
        from gpu_diag_lib.proof_packet import build_proof_packet

        fa_p = self.td / "faial_with_cw.json"
        fa_p.write_text(
            json.dumps({
                "kind": "faial",
                "mode": "all",
                "passed": True,
                "cost_warning_count": 1,
                "cost_warnings": ["FAIAL_COST_BC_NONZERO: k_gemm has proven exact bank conflicts (cost=15)"],
                "kernels_analyzed": ["k_gemm"],
                "failures": [],
            }),
            encoding="utf-8",
        )
        pkt = build_proof_packet(
            workload="w",
            claim="c",
            faial_path=fa_p,
            git_override={"repo_root": "/tmp", "commit_sha": "abc1234", "branch": "main", "dirty": False},
        )
        fa_gate = next(g for g in pkt["gates"] if g["name"] == "faial_formal_drf")
        self.assertFalse(fa_gate["passed"], msg=f"faial_formal_drf wrongly passed with cost_warning_count=1: {fa_gate}")
        self.assertTrue(any("faial_formal_drf" in np for np in pkt["not_proven"]))

    def test_check_coverage_mufu_accept_tradeoff_respects_tradeoff_proof_with_single_error(self) -> None:
        sys.path.insert(0, str(DIAG.parent))
        from gpu_diag_lib.coverage_gate import check_coverage
        from gpu_diag_lib.parsing import sha256_canonical

        findings = [{
            "id": "F001",
            "category": "AUDIT_SFU_MUFU_OFFLOAD",
            "severity": "HIGH",
            "impact_ms": 4.2,
            "title": "SASS SFU/MUFU offload candidates (1 kernels; MUFU.EX2)",
            "evidence": {"hot_match_count": 1, "kernel_count": 1},
        }]
        sha = sha256_canonical(findings)
        mf = self.td / "mf_mufu.json"
        mf.write_text(json.dumps({"kind": "manifest", "manifest_sha256": sha, "findings": findings, "sources": {"ncu": "x.json"}}), encoding="utf-8")

        resp_ok = self.td / "resp_mufu_ok.json"
        resp_ok.write_text(json.dumps({
            "manifest_sha256": sha,
            "dispositions": [{
                "id": "F001",
                "verdict": "ACCEPT_TRADEOFF",
                "root_cause": "SFU pipeline not saturated",
                "tradeoff_proof": "NCU xu_pipe=1.8%, stall_mio=0.4%, ablation +0.3 us",
                "evidence": "ncu_report.json",
            }],
        }), encoding="utf-8")
        ok, errs, _ = check_coverage(mf, resp_ok)
        self.assertTrue(ok, msg=f"Valid tradeoff_proof on AUDIT_SFU_MUFU_OFFLOAD wrongly rejected: {errs}")

        resp_bad = self.td / "resp_mufu_bad.json"
        resp_bad.write_text(json.dumps({
            "manifest_sha256": sha,
            "dispositions": [{
                "id": "F001",
                "verdict": "ACCEPT_TRADEOFF",
                "root_cause": "kernel is memory bound",
                "tradeoff_proof": "DRAM=85%",
                "evidence": "ncu_report.json",
            }],
        }), encoding="utf-8")
        ok_b, errs_b, _ = check_coverage(mf, resp_bad)
        self.assertFalse(ok_b)
        mufu_errs = [e for e in errs_b if "AUDIT_SFU_MUFU_OFFLOAD" in e]
        self.assertEqual(len(mufu_errs), 1, msg=f"Expected 1 consistent error, got {len(mufu_errs)}: {mufu_errs}")

    def test_check_coverage_forbids_proven_floor_on_smem_byte_wide_access(self) -> None:
        sys.path.insert(0, str(DIAG.parent))
        from gpu_diag_lib.coverage_gate import check_coverage
        from gpu_diag_lib.parsing import sha256_canonical

        findings = [{
            "id": "F001",
            "category": "AUDIT_SMEM_BYTE_WIDE_ACCESS",
            "severity": "HIGH",
            "impact_ms": 2.5,
            "title": "Byte-wide SMEM LDS.S8/U8/STS.U8 accesses (1 kernel(s)): k_foo(LDS8=16,STS8=8)",
            "evidence": {"kernels": [{"symbol": "k_foo", "lds_byte_ops": 16, "sts_byte_ops": 8}]},
        }]
        sha = sha256_canonical(findings)
        mf = self.td / "mf_bw.json"
        mf.write_text(json.dumps({"kind": "manifest", "manifest_sha256": sha, "findings": findings, "sources": {"ncu": "x.json"}}), encoding="utf-8")
        resp = self.td / "resp_bw.json"
        resp.write_text(json.dumps({
            "manifest_sha256": sha,
            "dispositions": [{
                "id": "F001",
                "verdict": "PROVEN_FLOOR",
                "root_cause": "byte wide floor",
                "floor_formula": "128 MB / 256 GB/s = 0.5 ms",
                "evidence": "audit.json",
            }],
        }), encoding="utf-8")
        ok, errs, _ = check_coverage(mf, resp)
        self.assertFalse(ok, msg="PROVEN_FLOOR wrongly accepted on AUDIT_SMEM_BYTE_WIDE_ACCESS!")
        self.assertTrue(any("AUDIT_SMEM_BYTE_WIDE_ACCESS" in e for e in errs), msg=str(errs))

    def test_manifest_smem_byte_wide_access_carries_matched_nsys_impact_ms(self) -> None:
        sys.path.insert(0, str(DIAG.parent))
        from gpu_diag_lib.triage_manifest import build_manifest

        nsys_stub = {
            "summary": {"gpu_idle_ms": 0.1, "h2d_calls": 0, "d2h_calls": 0, "pageable_memcpy_calls": 0},
            "kernels": [{"short_name": "k_hot_bw", "total_ms": 14.5, "pct_kernel_time": 45.0, "calls": 100, "avg_us": 145.0, "grid_max": 32, "block_threads": 128, "regs": 64, "flags": []}],
        }
        audit_stub = {
            "smem_byte_wide_warnings": [{"symbol": "k_hot_bw", "display_name": "k_hot_bw", "lds_byte_ops": 32, "sts_byte_ops": 16, "advice": "pack"}],
        }
        mf = build_manifest(nsys_data=nsys_stub, audit_data=audit_stub)
        bw_f = next(f for f in mf["findings"] if f["category"] == "AUDIT_SMEM_BYTE_WIDE_ACCESS")
        self.assertGreater(bw_f["impact_ms"], 10.0, msg=f"AUDIT_SMEM_BYTE_WIDE_ACCESS impact_ms stayed 0.0: {bw_f}")

    def test_gates_hooks_and_proof_packet_hardening(self) -> None:
        """Verify Phase 4 (Shard 5) security & correctness fixes across coverage_gate, proof_packet, triage, advisory, ledger, agy_triage_guard."""
        sys.path.insert(0, str(DIAG.parent))
        from gpu_diag_lib import advisory as adv_mod
        from gpu_diag_lib import coverage_gate as cg_mod
        from gpu_diag_lib import ledger as led_mod
        from gpu_diag_lib import proof_packet as pp_mod
        from gpu_diag_lib import triage_manifest as tm_mod
        from gpu_diag_lib import triage_pipeline as tp_mod

        # 1) manifest v3 seals ncu_omitted / prior_open_high_ncu_count into manifest_sha256
        mf_v3 = tm_mod.build_manifest(audit_data={"binary": "/tmp/a.out"}, prior_open_high_ncu_count=2)
        self.assertEqual(mf_v3["schema_version"], 3)
        mf_p = self.td / "mf_v3.json"
        resp_p = self.td / "resp_v3.json"
        mf_tampered = dict(mf_v3)
        mf_tampered["ncu_omitted"] = False
        mf_p.write_text(json.dumps(mf_tampered), encoding="utf-8")
        resp_p.write_text(json.dumps({"manifest_sha256": mf_v3["manifest_sha256"], "dispositions": []}), encoding="utf-8")
        ok_t, errs_t, _ = cg_mod.check_coverage(mf_p, resp_p)
        self.assertFalse(ok_t)
        self.assertTrue(any("Manifest tampered" in e for e in errs_t), errs_t)

        # 2) MERGED_WITH cycle, hard-defect merge into ACCEPT_TRADEOFF, bool e2e_share_pct, NSYS_BIMODAL_REGIME_DETECTED, loss_ms=0.0
        findings = [
            {"id": "F001", "category": "AUDIT_SPILL", "severity": "HIGH", "impact_ms": 0.0, "title": "spill", "evidence": {}},
            {"id": "F002", "category": "NSYS_BIMODAL_REGIME_DETECTED", "severity": "HIGH", "impact_ms": 1.0, "title": "bimodal", "evidence": {}},
            {"id": "F003", "category": "NCU_KERNEL_TRIAGE", "severity": "MEDIUM", "impact_ms": 0.2, "title": "k_alt", "evidence": {}},
            {"id": "F004", "category": "NSYS_KERNEL", "severity": "MEDIUM", "impact_ms": 0.5, "title": "k_a", "evidence": {}},
            {"id": "F005", "category": "NSYS_KERNEL", "severity": "MEDIUM", "impact_ms": 0.5, "title": "k_b", "evidence": {}},
        ]
        mf_cyc = {"kind": "manifest", "schema_version": 2, "findings": findings, "sources": {"ncu": "x.json"}}
        mf_cyc["manifest_sha256"] = cg_mod.compute_manifest_sha256(mf_cyc)
        mf_cyc_p = self.td / "mf_cyc.json"
        mf_cyc_p.write_text(json.dumps(mf_cyc), encoding="utf-8")
        resp_cyc_p = self.td / "resp_cyc.json"
        resp_cyc_p.write_text(json.dumps({
            "manifest_sha256": mf_cyc["manifest_sha256"],
            "dispositions": [
                {"id": "F001", "verdict": "MERGED_WITH", "merged_into": "F003", "root_cause": "merged", "evidence": "ev"},
                {"id": "F002", "verdict": "ACCEPT_TRADEOFF", "root_cause": "clocks drifted 10%", "evidence": "ev"},
                {"id": "F003", "verdict": "DEFER_NON_HOT", "replaced_by": "k_main", "e2e_share_pct": True, "root_cause": "alt", "evidence": "ev"},
                {"id": "F004", "verdict": "MERGED_WITH", "merged_into": "F005", "root_cause": "cyc1", "evidence": "ev"},
                {"id": "F005", "verdict": "MERGED_WITH", "merged_into": "F004", "root_cause": "cyc2", "evidence": "ev"},
            ],
        }), encoding="utf-8")
        ok_c, errs_c, _ = cg_mod.check_coverage(mf_cyc_p, resp_cyc_p)
        self.assertFalse(ok_c)
        joined_c = "\n".join(errs_c)
        self.assertIn("cannot `MERGED_WITH`", joined_c)
        self.assertIn("NSYS_BIMODAL_REGIME_DETECTED", joined_c)
        self.assertIn("e2e_share_pct", joined_c)
        self.assertIn("circular `MERGED_WITH` cycle", joined_c)

        # 3) proof_packet: 1-tool sanitize & xu_pipe_pct is None both fail closed
        ev = self.td / "pp_s5"
        ev.mkdir()
        p_ns = ev / "ns.json"
        p_nc = ev / "nc.json"
        p_hr = ev / "hr.json"
        p_au = ev / "au.json"
        p_fa = ev / "fa.json"
        p_sa1 = ev / "sa1.json"
        p_df = ev / "df.json"
        p_cv = ev / "cv.json"
        p_ns.write_text(json.dumps({
            "kind": "nsys", "summary": {"window_ms": 10.0, "gpu_idle_pct": 0.5},
            "gpu_autonomy": {"autonomous_pass": True},
            "kernels": [{"short_name": "k_mufu<16>", "total_ms": 5.0}],
        }), encoding="utf-8")
        p_nc.write_text(json.dumps({
            "kind": "ncu", "kernel_count": 1,
            "kernels": [{"short_name": "k_mufu<16>", "headline": {"dram_pct": 90.0, "xu_pipe_pct": None}}],
        }), encoding="utf-8")
        p_hr.write_text(json.dumps({"kind": "headroom", "ncu_coverage_pct": 100.0, "ncu_coverage_sufficient": True}), encoding="utf-8")
        p_au.write_text(json.dumps({
            "kind": "audit", "pure_int_gate_passed": True, "summary": {"binary_spill_count": 0},
            "mufu_offload_warnings": [{"symbol": "k_mufu<16>", "display_name": "k_mufu<16>", "severity": "HIGH", "mufu_ops": 16, "mufu_breakdown": {"EX2": 8, "RCP": 8}}],
        }), encoding="utf-8")
        p_fa.write_text(json.dumps({"kind": "faial", "mode": "all", "passed": True, "kernels_analyzed": ["k_mufu"], "failures": []}), encoding="utf-8")
        p_sa1.write_text(json.dumps({"kind": "sanitize", "passed": True, "total_errors": 0, "tools": {"memcheck": {}}}), encoding="utf-8")
        p_df.write_text(json.dumps({"kind": "diff_matrix", "passed": True}), encoding="utf-8")
        p_cv.write_text(json.dumps({"kind": "coverage", "passed": True, "errors": []}), encoding="utf-8")
        pkt = pp_mod.build_proof_packet(
            workload="w", claim="c",
            nsys_path=p_ns, ncu_path=p_nc, headroom_path=p_hr, audit_path=p_au,
            faial_path=p_fa, sanitize_path=p_sa1, diff_path=p_df, coverage_path=p_cv,
            parity_passed=True,
            git_override={"repo_root": "/tmp", "commit_sha": "deadbeef1234", "branch": "main", "dirty": False},
        )
        self.assertEqual(pkt["status"], "draft")
        np_txt = "\n".join(pkt["not_proven"])
        self.assertIn("compute_sanitizer_4tool", np_txt)
        self.assertIn("sfu_mufu_offload_audit", np_txt)

        # 4) triage_pipeline: NCU-only all-<30us must NOT return PIVOT; advisory: AUDIT_SPILL is Tier 1
        hr_micro = tp_mod._compute_ncu_only_headroom({
            "kernels": [{"short_name": "k_tiny", "headline": {"duration_us": 12.0, "dram_pct": 10.0}}],
        })
        self.assertEqual(hr_micro["verdict"], "CONTINUE")
        self.assertEqual(adv_mod._priority_tier("AUDIT_SPILL"), 1)
        self.assertEqual(adv_mod._priority_tier("AUDIT_SMEM_BYTE_WIDE_ACCESS"), 2)

        # 5) ledger: stopword-only overlap must NOT false-warn
        lg = self.td / "lg_sw.jsonl"
        led_mod.ledger_add(
            lg, hypothesis_id="H1", category="gemm", verdict="LOSE",
            summary="high kernel gpu cuda total avg", revisit_when="if new hardware",
        )
        chk_sw = led_mod.ledger_check(lg, query="high kernel gpu cuda total avg")
        self.assertFalse(chk_sw["has_prior_failures"], chk_sw)

        # 6) agy_triage_guard: check-coverage || true bypass, partial SKILL.md slice, partial --tools memcheck sanitize
        guard = DIAG.parent / "agy_triage_guard.py"
        art = self.td / "guard_s5"
        art.mkdir()
        tr = self.td / "tr_s5.jsonl"
        tr.write_text(json.dumps({"step_index": 1, "type": "CHECKPOINT"}) + "\n", encoding="utf-8")

        def _run_g(payload: dict[str, object]) -> dict[str, object]:
            p = dict(payload, artifactDirectoryPath=str(art), transcriptPath=str(tr))
            res = subprocess.run([sys.executable, str(guard)], input=json.dumps(p), capture_output=True, text=True, check=True)
            return json.loads(res.stdout.strip())

        mf_g = self.td / "mf_g.json"
        mf_g.write_text(json.dumps({"kind": "manifest", "findings": []}), encoding="utf-8")
        _run_g({"hookEventName": "PostToolUse", "toolCall": {"name": "run_command", "args": {"CommandLine": f"python3 {DIAG} manifest --out {mf_g}"}}})
        # Sliced SKILL.md read must NOT satisfy post-compaction full read
        _run_g({"hookEventName": "PostToolUse", "toolCall": {"name": "read_file", "args": {"Path": str(DIAG.parent.parent / "SKILL.md"), "StartLine": 1, "EndLine": 10}}})
        cu_g = self.td / "g.cu"
        cu_g.write_text("__global__ void k() { __shared__ int s[32]; __syncthreads(); }\n", encoding="utf-8")
        d_slice = _run_g({"hookEventName": "PreToolUse", "toolCall": {"name": "edit_file", "args": {"Path": str(cu_g)}}})
        self.assertEqual(d_slice.get("decision"), "deny")
        self.assertIn("IN FULL", str(d_slice.get("reason")))
        # Full read unlocks compaction gate, leaving pending_manifest gate active
        _run_g({"hookEventName": "PostToolUse", "toolCall": {"name": "read_file", "args": {"Path": str(DIAG.parent.parent / "SKILL.md")}}})
        # `check-coverage || true` bypass must NOT clear pending_manifest
        _run_g({"hookEventName": "PostToolUse", "toolCall": {"name": "run_command", "args": {"CommandLine": f"python3 {DIAG} check-coverage {mf_g} r.json || true"}}})
        d_byp = _run_g({"hookEventName": "PreToolUse", "toolCall": {"name": "edit_file", "args": {"Path": str(cu_g)}}})
        self.assertEqual(d_byp.get("decision"), "deny")
        self.assertIn("check-coverage", str(d_byp.get("reason")))
        # Partial `--tools memcheck` sanitize must NOT grant sanitize_ok exemption
        _run_g({"hookEventName": "PostToolUse", "toolCall": {"name": "run_command", "args": {"CommandLine": f"python3 {DIAG} check-coverage {mf_g} r.json"}}})
        _run_g({"hookEventName": "PostToolUse", "toolCall": {"name": "edit_file", "args": {"Path": str(cu_g)}}})
        _run_g({"hookEventName": "PostToolUse", "toolCall": {"name": "run_command", "args": {"CommandLine": f"python3 {DIAG} sanitize --tools memcheck -- ./a.out"}}})
        s_part = _run_g({"hookEventName": "Stop", "terminationReason": "NO_TOOL_CALL", "fullyIdle": True})
        self.assertEqual(s_part.get("decision"), "continue")

    def test_adv_ranking_headroom_gates_proof_and_ledger(self) -> None:
        from gpu_diag_lib import advisory, coverage_gate, ledger, proof_packet, triage_manifest, triage_pipeline

        # 1) Jensen's inequality fix: 50% DRAM-bound (75% DRAM) + 50% TC-bound (75% TC) -> peak=75%, NOT false_sat!
        ns_mix = self.td / "ns_jensen.json"
        nc_mix = self.td / "nc_jensen.json"
        ns_mix.write_text(json.dumps({
            "kind": "nsys", "gpu": {"bw_gb_s": 288.0},
            "summary": {"window_ms": 10.0, "gpu_busy_ms": 9.9, "gpu_idle_ms": 0.1, "total_kernel_launches": 20},
            "kernels": [
                {"short_name": "k_dram_heavy", "total_ms": 4.95, "pct_kernel_time": 50.0, "calls": 10, "avg_us": 495.0, "grid_max": 64, "block_threads": 128, "regs": 64, "flags": []},
                {"short_name": "k_tc_heavy", "total_ms": 4.95, "pct_kernel_time": 50.0, "calls": 10, "avg_us": 495.0, "grid_max": 64, "block_threads": 128, "regs": 64, "flags": []},
            ],
        }), encoding="utf-8")
        nc_mix.write_text(json.dumps({
            "kind": "ncu", "source": "nc_jensen", "kernel_count": 2,
            "kernels": [
                {"short_name": "k_dram_heavy", "headline": {"duration_us": 495.0, "dram_pct": 75.0, "tensor_pct": 0.0, "sm_pct": 20.0}, "diagnoses": [], "ncu_rules": []},
                {"short_name": "k_tc_heavy", "headline": {"duration_us": 495.0, "dram_pct": 5.0, "tensor_pct": 75.0, "sm_pct": 45.0}, "diagnoses": [], "ncu_rules": []},
            ],
        }), encoding="utf-8")
        hr = advisory.compute_headroom(ns_mix, ncu_path=nc_mix)
        self.assertEqual(hr["weighted_ncu_peak_pct"], 75.0)
        self.assertFalse(hr["false_saturation_alert"], hr)
        self.assertGreaterEqual(hr["attainable_pct"], 74.0)

        # 2) Priority tiering: grouped HIGH NCU_KERNEL_TRIAGE -> T2 (ranked by impact_ms), AUDIT_SPILL -> T1, AUDIT_DEAD_CODE -> T4
        self.assertEqual(advisory._priority_tier({"category": "AUDIT_SPILL", "severity": "HIGH"}), 1)
        self.assertEqual(advisory._priority_tier({"category": "NCU_KERNEL_TRIAGE", "severity": "HIGH", "evidence": {"diagnoses": [{"pattern": "SPILL_BOUND"}]}}), 2)
        self.assertEqual(advisory._priority_tier({"category": "NCU_KERNEL_TRIAGE", "severity": "HIGH", "evidence": {"diagnoses": [{"pattern": "SMEM_BANK_CONFLICTS"}]}}), 2)
        self.assertEqual(advisory._priority_tier({"category": "AUDIT_DEAD_CODE", "severity": "MEDIUM"}), 4)
        self.assertEqual(advisory._priority_tier("AUDIT_SFU_MUFU_OFFLOAD"), 2)

        # 3) Namespaced template arg collision fix in proof_packet & triage_manifest
        ka = "app::k_wy_factor<r2b::MmaTile<32>, app::GdpPolicy>"
        kb = "app::k_wy_apply<r2b::MmaTile<32>, app::GdpPolicy>"
        self.assertNotEqual(proof_packet._norm_k(ka), proof_packet._norm_k(kb))
        self.assertEqual(proof_packet._base_kname(kb), "k_wy_apply")
        self.assertNotEqual(triage_manifest._norm_tpl_name(ka), triage_manifest._norm_tpl_name(kb))

        ns_tpl = self.td / "ns_tpl.json"
        nc_tpl = self.td / "nc_tpl.json"
        au_tpl = self.td / "au_tpl.json"
        ns_tpl.write_text(json.dumps({
            "kind": "nsys", "gpu": {"bw_gb_s": 288.0},
            "summary": {"window_ms": 10.0, "gpu_busy_ms": 9.9, "gpu_idle_ms": 0.1, "gpu_idle_pct": 1.0, "total_kernel_launches": 10},
            "gpu_autonomy": {"autonomous_pass": True, "violations": []},
            "kernels": [
                {"short_name": ka, "total_ms": 5.0, "pct_kernel_time": 50.0, "calls": 5, "avg_us": 1000.0, "grid_max": 32, "block_threads": 128, "regs": 64, "flags": []},
                {"short_name": kb, "total_ms": 4.9, "pct_kernel_time": 49.0, "calls": 5, "avg_us": 980.0, "grid_max": 32, "block_threads": 128, "regs": 64, "flags": []},
            ],
        }), encoding="utf-8")
        nc_tpl.write_text(json.dumps({
            "kind": "ncu", "kernel_count": 2,
            "kernels": [
                {"short_name": ka, "headline": {"duration_us": 1000.0, "dram_pct": 92.0, "xu_pipe_pct": 1.0}, "diagnoses": []},
                {"short_name": kb, "headline": {"duration_us": 980.0, "dram_pct": 20.0, "xu_pipe_pct": 48.0}, "diagnoses": []},
            ],
        }), encoding="utf-8")
        au_tpl.write_text(json.dumps({
            "kind": "audit", "pure_int_gate_passed": True,
            "summary": {"binary_spill_count": 0, "fp_materialization_error_count": 0, "ban_hit_count": 0, "smem_byte_wide_warning_count": 0},
            "mufu_offload_warnings": [{"display_name": kb, "severity": "HIGH", "mufu_ops": 32, "mufu_breakdown": {"EX2": 16, "RCP": 16}}],
        }), encoding="utf-8")
        pkt = proof_packet.build_proof_packet(
            workload="w_tpl", claim="c_tpl",
            nsys_path=ns_tpl, ncu_path=nc_tpl, audit_path=au_tpl,
            git_override={"dirty": False, "commit_sha": "abc123456789"},
        )
        gates_by_name = {g["name"]: g for g in pkt["gates"]}
        self.assertFalse(gates_by_name["sfu_mufu_offload_audit"]["passed"], "k_a must NOT excuse k_b via GdpPolicy> collision!")
        self.assertTrue(gates_by_name["ncu_microarch_coverage"]["passed"])

        # Wrong kind rejected in proof_packet
        with self.assertRaises(RuntimeError):
            proof_packet.build_proof_packet(workload="w", claim="c", ncu_path=au_tpl)

        # validate_proof_packet rejects missing sfu_mufu_offload_audit
        bad_pkt = self.td / "bad_pkt.json"
        bad_pkt.write_text(json.dumps({
            "kind": "proof_packet", "schema_version": proof_packet.SCHEMA_VERSION,
            "status": "verdict", "passed": True, "workload": "w", "claim": "c",
            "created_at_utc": "2026-01-01T00:00:00Z", "git": {"dirty": False, "commit_sha": "abc123"},
            "not_proven": [],
            "gates": [{"name": n, "passed": True, "required_for_verdict": True} for n in (
                "clean_git_tree", "nsys_gpu_autonomy", "ncu_microarch_coverage", "pure_int_zero_spill_audit",
                "faial_formal_drf", "compute_sanitizer_4tool", "diff_no_regression", "triage_coverage_100pct",
                "numerical_and_2turn_parity",
            )],
        }), encoding="utf-8")
        val_r = proof_packet.validate_proof_packet(bad_pkt, strict=True, check_paths=False)
        self.assertFalse(val_r["passed"])
        self.assertTrue(any("sfu_mufu_offload_audit" in i for i in val_r["issues"]), val_r["issues"])

        # 4) 2nd consecutive no-NCU triage preserves prior_open_high_ncu_count latch
        t_out = self.td / "triage_latch"
        nc_hi = self.td / "nc_hi_latch.json"
        nc_hi.write_text(json.dumps({
            "kind": "ncu", "source": "nc_hi", "kernel_count": 1,
            "kernels": [{
                "short_name": "k_dram_heavy",
                "headline": {"duration_us": 200.0, "dram_pct": 25.0, "sm_pct": 20.0},
                "diagnoses": [{"pattern": "SMEM_BANK_CONFLICTS", "severity": "HIGH", "evidence": "bc=50000", "fix": "swizzle"}],
                "ncu_rules": [],
            }],
        }), encoding="utf-8")
        triage_pipeline.run_triage(
            t_out, nsys_path=ns_mix, ncu_path=nc_hi,
            load_json_fn=lambda p, _k: json.loads(p.read_text(encoding="utf-8")),
            build_manifest_fn=triage_manifest.build_manifest,
            compute_headroom_fn=advisory.compute_headroom,
            advise_report_fn=advisory.advise_report,
            scaffold_response_fn=triage_manifest.scaffold_response,
            read_recipes_fn=lambda ids: [{"id": i, "path": i, "content": "ok"} for i in ids],
        )
        for _ in range(2):
            triage_pipeline.run_triage(
                t_out, nsys_path=ns_mix, ncu_path=None,
                load_json_fn=lambda p, _k: json.loads(p.read_text(encoding="utf-8")),
                build_manifest_fn=triage_manifest.build_manifest,
                compute_headroom_fn=advisory.compute_headroom,
                advise_report_fn=advisory.advise_report,
                scaffold_response_fn=triage_manifest.scaffold_response,
                read_recipes_fn=lambda ids: [{"id": i, "path": i, "content": "ok"} for i in ids],
            )
        mf_after2 = json.loads((t_out / "diag_manifest.json").read_text(encoding="utf-8"))
        self.assertGreaterEqual(mf_after2["prior_open_high_ncu_count"], 1, "2nd no-NCU triage wiped NCU latch!")

        # 5) coverage_gate: DEFER_NON_HOT rejected on hot NSYS_KERNEL (>5% pct_kernel_time) and NaN e2e_share_pct
        mf_hot = self.td / "mf_hot_defer.json"
        mf_d = triage_manifest.build_manifest(nsys_data=json.loads(ns_mix.read_text(encoding="utf-8")))
        mf_hot.write_text(json.dumps(mf_d), encoding="utf-8")
        resp_def = self.td / "resp_hot_defer.json"
        resp_def.write_text(json.dumps({
            "manifest_sha256": mf_d["manifest_sha256"],
            "dispositions": [
                {"id": f["id"], "verdict": "DEFER_NON_HOT", "root_cause": "trying to defer 50% kernel", "evidence": "50%", "replaced_by": "k_other", "e2e_share_pct": 1.0}
                for f in mf_d["findings"]
            ],
        }), encoding="utf-8")
        ok_def, errs_def, _ = coverage_gate.check_coverage(mf_hot, resp_def)
        self.assertFalse(ok_def)
        self.assertTrue(any("DEFER_NON_HOT" in e for e in errs_def), errs_def)

        # 6) ledger: case-insensitive recipe_id + LOSE demoted to suppressed_prior_lose
        lg_p = self.td / "lg_demote.jsonl"
        ledger.ledger_add(
            lg_p, hypothesis_id="H_LOSE", category="smem", verdict="LOSE",
            recipe_id="REC-ALPHA", summary="already failed", revisit_when="if sm_100",
        )
        adv_in = {
            "top_action_plan": [
                {"id": "rec-alpha", "verdict": "WIN", "hook": "a"},
                {"id": "rec-beta", "verdict": "WIN", "hook": "b"},
            ],
            "recommendations": [],
        }
        adv_out = ledger.annotate_advice_with_ledger(adv_in, lg_p)
        self.assertEqual([x["id"] for x in adv_out["top_action_plan"]], ["rec-beta"])
        self.assertEqual([x["id"] for x in adv_out.get("suppressed_prior_lose", [])], ["rec-alpha"])

    def test_coverage_namespace_proof_packet_and_advisory_contracts(self) -> None:
        from gpu_diag_lib import advisory, coverage_gate, ledger, proof_packet, triage_manifest, triage_pipeline

        # 1) C2-R2-02 + C2-R2-10: grouped NCU_KERNEL_TRIAGE with SPILL_BOUND rejects ACCEPT_TRADEOFF/DEFER_NON_HOT,
        #    hot NSYS-matched NCU_KERNEL_TRIAGE rejects DEFER_NON_HOT, and NaN loss_ms fails closed
        mf_p = self.td / "c2_mf.json"
        mf_obj = triage_manifest.build_manifest(
            nsys_data={"kind": "nsys", "summary": {"window_ms": 20.0, "gpu_busy_ms": 20.0, "gpu_idle_ms": 0.0},
                       "kernels": [{"short_name": "k_hot", "total_ms": 15.0, "pct_kernel_time": 75.0, "calls": 10, "avg_us": 1500.0, "grid_max": 64, "block_threads": 128, "regs": 64, "flags": []}]},
            ncu_data={"kind": "ncu", "kernels": [{
                "short_name": "k_hot",
                "headline": {"duration_us": 1500.0, "dram_pct": 40.0, "sm_pct": 30.0},
                "diagnoses": [{"pattern": "SPILL_BOUND", "severity": "HIGH", "evidence": "STL=32", "fix": "fix"}],
                "ncu_rules": [],
            }]},
        )
        mf_p.write_text(json.dumps(mf_obj), encoding="utf-8")
        ncu_fid = next(f["id"] for f in mf_obj["findings"] if f["category"] == "NCU_KERNEL_TRIAGE")
        resp_p = self.td / "c2_resp_bad.json"
        resp_p.write_text(json.dumps({
            "manifest_sha256": mf_obj["manifest_sha256"],
            "dispositions": [
                {"id": f["id"], "verdict": "ACCEPT_TRADEOFF", "root_cause": "40% DRAM stall measured 15ms", "evidence": "15ms"}
                if f["id"] == ncu_fid else
                {"id": f["id"], "verdict": "FIX_NOW", "root_cause": "hot", "evidence": "15ms", "plan_item": "fix", "loss_ms": "NaN"}
                for f in mf_obj["findings"]
            ],
        }), encoding="utf-8")
        ok_c, errs_c, _ = coverage_gate.check_coverage(mf_p, resp_p)
        self.assertFalse(ok_c)
        self.assertTrue(any("SPILL_BOUND" in e for e in errs_c), errs_c)
        self.assertTrue(any("loss_ms" in e for e in errs_c), errs_c)

        # 2) C2-R2-03: distinct namespaces r1_turing::k_gemm<64> vs r2b_ada::k_gemm<64> MUST NOT collide in headroom
        ns_ns = self.td / "c2_ns_collision.json"
        nc_ns = self.td / "c2_nc_collision.json"
        ns_ns.write_text(json.dumps({
            "kind": "nsys", "gpu": {"bw_gb_s": 288.0},
            "summary": {"window_ms": 100.0, "gpu_busy_ms": 100.0, "gpu_idle_ms": 0.0, "total_kernel_launches": 2},
            "kernels": [
                {"short_name": "r1_turing::k_gemm<64>", "total_ms": 50.0, "pct_kernel_time": 50.0},
                {"short_name": "r2b_ada::k_gemm<64>", "total_ms": 50.0, "pct_kernel_time": 50.0},
            ],
        }), encoding="utf-8")
        nc_ns.write_text(json.dumps({
            "kind": "ncu",
            "kernels": [{"short_name": "r1_turing::k_gemm<64>", "headline": {"dram_pct": 85.0}}],
        }), encoding="utf-8")
        hr_ns = advisory.compute_headroom(ns_ns, ncu_path=nc_ns)
        self.assertEqual(hr_ns["ncu_coverage_pct"], 50.0, hr_ns)
        self.assertFalse(hr_ns["ncu_coverage_sufficient"])

        # 3) C2-R2-16: empty --ncu -> 0.0% coverage & False
        nc_emp = self.td / "c2_nc_empty.json"
        nc_emp.write_text(json.dumps({"kind": "ncu", "kernels": []}), encoding="utf-8")
        hr_emp = advisory.compute_headroom(ns_ns, ncu_path=nc_emp)
        self.assertEqual(hr_emp["ncu_coverage_pct"], 0.0)
        self.assertFalse(hr_emp["ncu_coverage_sufficient"])

        # 4) C2-R2-04: ncu_only headroom doesn't fake 100% coverage in proof_packet; validate rejects wrong kind & null evidence_path
        hr_ncu_only = self.td / "c2_hr_ncu_only.json"
        hr_ncu_only.write_text(json.dumps(triage_pipeline._compute_ncu_only_headroom({
            "kernels": [{"short_name": "r1_turing::k_gemm<64>", "headline": {"duration_us": 100.0, "dram_pct": 70.0}}],
        })), encoding="utf-8")
        # C2-R2-15: 70% attainable in ncu_only MUST be CONTINUE, NOT PIVOT
        self.assertEqual(json.loads(hr_ncu_only.read_text(encoding="utf-8"))["verdict"], "CONTINUE")
        pkt_ncu = proof_packet.build_proof_packet(
            workload="w", claim="c", nsys_path=ns_ns, ncu_path=nc_ns, headroom_path=hr_ncu_only,
            git_override={"repo_root": "/tmp", "commit_sha": "abc1234", "branch": "main", "dirty": False},
        )
        g_cov = next(g for g in pkt_ncu["gates"] if g["name"] == "ncu_microarch_coverage")
        self.assertFalse(g_cov["passed"], g_cov)
        bad_pkt = self.td / "c2_bad_pkt.json"
        bad_pkt.write_text(json.dumps({"kind": "not_proof", "schema_version": "1.0", "status": "verdict", "passed": True, "gates": []}), encoding="utf-8")
        v_out = self.td / "c2_val_out.json"
        r_val = run_diag("proof-packet", "--validate", str(bad_pkt), "--strict", "--out", str(v_out), check=False)
        self.assertEqual(r_val.returncode, 1)
        self.assertTrue(v_out.is_file(), "proof-packet --validate --out must write JSON output file")

        # 5) C2-R2-08: advise_report does NOT false-PIVOT at 33% attainable
        mf_low = self.td / "c2_mf_low.json"
        mf_low.write_text(json.dumps({
            "kind": "manifest", "sources": {"ncu": "nc.json"},
            "findings": [
                {"id": "F001", "category": "NSYS_KERNEL", "severity": "HIGH", "impact_ms": 10.0, "title": "k_low", "evidence": {"short_name": "k_low", "flags": []}},
                {"id": "F002", "category": "NCU_KERNEL_TRIAGE", "severity": "MEDIUM", "impact_ms": 10.0, "title": "k_low BARRIER_BOUND", "evidence": {"kernel": "k_low", "diagnoses": [{"pattern": "BARRIER_BOUND"}], "headline": {"dram_pct": 33.0}}},
            ],
        }), encoding="utf-8")
        hr_low = self.td / "c2_hr_low.json"
        hr_low.write_text(json.dumps({"kind": "headroom", "verdict": "CONTINUE", "attainable_pct": 33.0, "ncu_coverage_sufficient": True}), encoding="utf-8")
        adv_low = advisory.advise_report(mf_low, headroom_path=hr_low)
        self.assertEqual(adv_low["decision"], "CONTINUE", adv_low)

        # 6) C2-R2-12: hypothesis_id-matched LOSE without recipe_id is still demoted to suppressed_prior_lose
        lg_hid = self.td / "c2_lg_hid.jsonl"
        ledger.ledger_add(lg_hid, hypothesis_id="rec-gamma", category="smem", verdict="LOSE", summary="failed", revisit_when="never")
        adv_h = ledger.annotate_advice_with_ledger(
            {"top_action_plan": [{"id": "rec-gamma", "verdict": "WIN", "hook": "g"}], "recommendations": []},
            lg_hid,
        )
        self.assertEqual(adv_h["top_action_plan"], [])
        self.assertEqual([x["id"] for x in adv_h.get("suppressed_prior_lose", [])], ["rec-gamma"])

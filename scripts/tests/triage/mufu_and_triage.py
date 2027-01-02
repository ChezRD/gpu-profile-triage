"""CLI consistency, MUFU severity, anti-rubber-stamp, KB binding, and microkernel triage tests."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import unittest

from gpu_diag_lib.ptxas_tool import nvcc_arch_flags

from ..fixtures import load_fixture
from ..helpers import (
    DIAG,
    SKILL_DIR,
    _has_cuobjdump_backend,
    run_diag,
)


class MufuAndTriageMixin:
    def test_53_cli_consistency_coverage_out_json_out_diff_base_cand_and_schema(self) -> None:
        # Regression (session 1418706c steps 40, 1722, 2409, 2443, 2466, 2888, 3451):
        # 1) scaffold-response embeds `_schema` with valid_verdicts & conditional_fields (no rg needed!).
        # 2) check-coverage supports `--out` / `--json-out` writing `kind=coverage` JSON directly for proof-packet.
        # 3) `--json-out` works as alias for `--out` on hygiene, manifest, diff, check-coverage, audit, faial, ptxas-matrix.
        # 4) `diff --base A --cand B` works identically to positional `diff A B`.
        # 5) `triage` defaults `--read-recipes` to 2 (surfaces recipes automatically), and `--read-recipes 0` reminds.
        ns1 = self.td / "n_base.json"
        ns2 = self.td / "n_cand.json"
        for p, tms in ((ns1, 10.0), (ns2, 9.5)):
            p.write_text(json.dumps({
                "kind": "nsys",
                "source": p.name,
                "gpu": {"name": "RTX 4060 Ti", "sm_count": 34, "bw_gb_s": 288.0, "vram_gb": 16.0},
                "summary": {
                    "window_ms": tms, "gpu_busy_ms": tms, "gpu_idle_ms": 0.0, "gpu_idle_pct": 0.0,
                    "total_kernel_launches": 10, "distinct_kernels": 1,
                    "h2d_calls": 0, "d2h_calls": 0, "d2d_calls": 0, "pageable_memcpy_calls": 0,
                },
                "gpu_autonomy": {"autonomous_pass": True, "violations": []},
                "warnings": [],
                "kernels": [{
                    "short_name": "k_gemv_test", "total_ms": tms, "pct_kernel_time": 100.0,
                    "calls": 10, "avg_us": tms * 100.0, "grid_max": 64, "block_threads": 128, "regs": 64, "flags": [],
                }],
                "idle_gap_chains": [],
                "memcpy_summary": [],
                "runtime_sync_apis": [],
            }), encoding="utf-8")

        # 1) diff --base / --cand + --json-out
        diff_j = self.td / "diff_53.json"
        r_df = run_diag("diff", "--base", str(ns1), "--cand", str(ns2), "--json-out", str(diff_j))
        self.assertEqual(r_df.returncode, 0, r_df.stdout + r_df.stderr)
        self.assertTrue(diff_j.is_file())

        # 2) triage default --read-recipes (should be >= 1 and print recipe cards!)
        tr_dir = self.td / "triage_53"
        r_tr = run_diag("triage", "--nsys", str(ns1), "--out-dir", str(tr_dir))
        self.assertEqual(r_tr.returncode, 0, r_tr.stdout + r_tr.stderr)
        self.assertIn("=== RECIPE:", r_tr.stdout, f"Expected triage to display top recipe card(s) by default:\n{r_tr.stdout}")

        # 3) triage --read-recipes 0 must still print a 1-line reminder to read recipes
        tr_dir0 = self.td / "triage_53_zero"
        r_tr0 = run_diag("triage", "--nsys", str(ns1), "--out-dir", str(tr_dir0), "--read-recipes", "0")
        self.assertEqual(r_tr0.returncode, 0, r_tr0.stdout + r_tr0.stderr)
        self.assertIn("recipes --read", r_tr0.stdout)

        # 4) scaffolded diag_response.json embeds `_schema` with valid_verdicts
        resp_p = tr_dir / "diag_response.json"
        resp = json.loads(resp_p.read_text(encoding="utf-8"))
        self.assertIn("_schema", resp)
        self.assertIn("FIX_NOW", resp["_schema"].get("valid_verdicts", []))
        self.assertIn("PROVEN_FLOOR", resp["_schema"].get("valid_verdicts", []))

        # Fill dispositions and run check-coverage --out <path>
        for d in resp["dispositions"]:
            d["verdict"] = "FIX_NOW"
            d["root_cause"] = "Test root cause"
            d["plan_item"] = "Vectorize loads"
        resp_p.write_text(json.dumps(resp, indent=2), encoding="utf-8")
        cov_j = self.td / "cov_53.json"
        r_cv = run_diag("check-coverage", str(tr_dir / "diag_manifest.json"), str(resp_p), "--out", str(cov_j))
        self.assertEqual(r_cv.returncode, 0, r_cv.stdout + r_cv.stderr)
        self.assertTrue(cov_j.is_file())
        cov = json.loads(cov_j.read_text(encoding="utf-8"))
        self.assertTrue(cov["passed"])
        self.assertEqual(cov["kind"], "coverage")

        # 5) `--json-out` alias on hygiene
        hy_cu = self.td / "hy_53.cu"
        hy_cu.write_text("__global__ void k_hy_53(int* x) { x[threadIdx.x] = 1; }\n", encoding="utf-8")
        hy_j = self.td / "hy_53.json"
        r_hy = run_diag("hygiene", str(hy_cu), "--strict", "--no-dup-check", "--json-out", str(hy_j))
        self.assertEqual(r_hy.returncode, 0, r_hy.stdout + r_hy.stderr)
        self.assertTrue(hy_j.is_file())

    def test_55_mufu_offload_severity_coverage_and_proof_packet_gate(self) -> None:
        # Contract: MUFU offload warnings must not be silently ignored on hot kernels:
        # 1) audit splits HIGH (EX2+RCP, heavy EX2/RCP/RSQ>=8, mufu>=8 & share>=15%, or mufu>=4 & F2I>=32) vs MEDIUM
        #    and reports `mufu_offload_high_count`.
        # 2) check-coverage rejects PROVEN_FLOOR AND bare/handwavy ACCEPT_TRADEOFF on hot AUDIT_SFU_MUFU_OFFLOAD,
        #    while accepting FIX_NOW or ACCEPT_TRADEOFF backed by quantitative hardware/benchmark proof.
        # 3) proof-packet fails closed (`sfu_mufu_offload_audit` in `not_proven`) when hot (>=1ms) HIGH MUFU
        #    candidates lack NCU DRAM>=80% & xu_pipe<10% proof, and passes when proved DRAM-bound or cold.
        nsys_j = self.td / "ns_55.json"
        nsys_j.write_text(json.dumps({
            "kind": "nsys",
            "source": "fake.sqlite",
            "gpu": {"name": "RTX 4060 Ti", "sm_count": 34, "bw_gb_s": 288.0, "vram_gb": 16.0},
            "summary": {
                "window_ms": 50.0, "gpu_busy_ms": 49.5, "gpu_idle_ms": 0.5, "gpu_idle_pct": 1.0,
                "total_kernel_launches": 100, "distinct_kernels": 1,
                "h2d_calls": 0, "d2h_calls": 1, "d2d_calls": 0, "pageable_memcpy_calls": 0,
            },
            "gpu_autonomy": {"autonomous_pass": True, "violations": []},
            "warnings": [],
            "kernels": [{
                "short_name": "k_hot_softmax_mufu<(int)16>",
                "total_ms": 12.4,
                "pct_kernel_time": 25.0,
                "calls": 32,
                "avg_us": 387.5,
                "grid_max": 64,
                "block_threads": 128,
                "regs": 64,
                "flags": [],
            }],
            "idle_gap_chains": [],
            "memcpy_summary": [],
            "runtime_sync_apis": [],
        }), encoding="utf-8")

        audit_hot_j = self.td / "au_hot_55.json"
        audit_hot_j.write_text(json.dumps({
            "kind": "audit",
            "binary": "/tmp/fake_bin",
            "pure_int_gate_passed": True,
            "binary_spills": [],
            "source_ban_hits": [],
            "fp_materialization_errors": [],
            "source_fp_buffers": [],
            "dead_global_kernels": [],
            "host_polling_loops": [],
            "imad_wide_hi_warnings": [],
            "mufu_offload_warnings": [
                {
                    "symbol": "_Z18k_hot_softmax_mufuILi16EEvPi",
                    "display_name": "k_hot_softmax_mufu<16>",
                    "severity": "HIGH",
                    "mufu_ops": 36,
                    "mufu_cycles": 288.0,
                    "mufu_share_pct": 22.0,
                    "mufu_breakdown": {"EX2": 24, "RCP": 12},
                    "scalar_f2i_i2f_ops": 48,
                    "advice": "SiLU/sigmoid EX2+RCP -> tanh.approx.f32; MUFU.EX2 -> Cody-Waite",
                },
                {
                    "symbol": "_Z14k_cold_epilogPv",
                    "display_name": "k_cold_epilog",
                    "severity": "MEDIUM",
                    "mufu_ops": 2,
                    "mufu_cycles": 16.0,
                    "mufu_share_pct": 3.0,
                    "mufu_breakdown": {"RCP": 2},
                    "scalar_f2i_i2f_ops": 2,
                    "advice": "MUFU.RCP -> NR",
                },
            ],
            "summary": {
                "pure_int_gate_passed": True,
                "binary_kernel_count": 2,
                "binary_spill_count": 0,
                "fp_materialization_error_count": 0,
                "ban_hit_count": 0,
                "mufu_offload_warning_count": 2,
                "mufu_offload_high_count": 1,
            },
        }), encoding="utf-8")

        # 1) Build manifest + scaffold response
        mf_j = self.td / "mf_55.json"
        run_diag("manifest", "--nsys", str(nsys_j), "--audit", str(audit_hot_j), "--out", str(mf_j))
        sc_j = self.td / "resp_55.json"
        run_diag("scaffold-response", str(mf_j), "--out", str(sc_j))
        mf = json.loads(mf_j.read_text(encoding="utf-8"))
        mufu_fid = next(f["id"] for f in mf["findings"] if f["category"] == "AUDIT_SFU_MUFU_OFFLOAD")

        def _check_with(mufu_verdict: str, mufu_rc: str, extra: dict | None = None) -> dict:
            resp = json.loads(sc_j.read_text(encoding="utf-8"))
            for d in resp["dispositions"]:
                if d["id"] == mufu_fid:
                    d["verdict"] = mufu_verdict
                    d["root_cause"] = mufu_rc
                    if extra:
                        d.update(extra)
                else:
                    d["verdict"] = "FIX_NOW"
                    d["root_cause"] = "Hot kernel optimization target"
                    d["plan_item"] = "Optimize main loop"
            rp = self.td / "resp_try.json"
            rp.write_text(json.dumps(resp, indent=2), encoding="utf-8")
            r = run_diag("check-coverage", str(mf_j), str(rp), check=False)
            return json.loads(r.stdout)

        # 2a) PROVEN_FLOOR on AUDIT_SFU_MUFU_OFFLOAD -> REJECTED
        res_fl = _check_with("PROVEN_FLOOR", "At floor", {"floor_formula": "12.4 ms = 3.5 GB / 288 GB/s"})
        self.assertFalse(res_fl["passed"], f"PROVEN_FLOOR should be rejected on AUDIT_SFU_MUFU_OFFLOAD: {res_fl}")
        self.assertTrue(any("AUDIT_SFU_MUFU_OFFLOAD" in e for e in res_fl["errors"]), res_fl["errors"])

        # 2b) Bare/handwavy ACCEPT_TRADEOFF on hot AUDIT_SFU_MUFU_OFFLOAD -> REJECTED
        res_handwave = _check_with("ACCEPT_TRADEOFF", "Static warning across binary, acceptable for now")
        self.assertFalse(res_handwave["passed"], f"Handwavy ACCEPT_TRADEOFF should be rejected on hot MUFU: {res_handwave}")
        self.assertTrue(any("AUDIT_SFU_MUFU_OFFLOAD" in e for e in res_handwave["errors"]), res_handwave["errors"])

        # 2c) Quantitative hardware-backed ACCEPT_TRADEOFF -> ACCEPTED
        res_proved = _check_with("ACCEPT_TRADEOFF", "NCU proves DRAM=91.4% and xu_pipe=3.2%; Cody-Waite offload measured +0.15ms regression")
        self.assertTrue(res_proved["passed"], f"Hardware-proved ACCEPT_TRADEOFF rejected: {res_proved}")

        # 2d) FIX_NOW -> ACCEPTED
        res_fix = _check_with("FIX_NOW", "Hot kernel executes 24x EX2 + 12x RCP + 48x F2I on VQ_MUFU", {"plan_item": "Replace EX2+RCP with tanh.approx.f32 and Cody-Waite 0x4B400000"})
        self.assertTrue(res_fix["passed"], f"FIX_NOW rejected: {res_fix}")

        # 3) proof-packet gate: hot HIGH MUFU without DRAM>=80% & xu_pipe<10% NCU proof -> FAIL (draft)
        sys.path.insert(0, str(DIAG.parent))
        from gpu_diag_lib.proof_packet import build_proof_packet
        ev_dir = self.td / "proof_55"
        ev_dir.mkdir()
        p_hr = ev_dir / "hr.json"
        p_fa = ev_dir / "fa.json"
        p_sa = ev_dir / "sa.json"
        p_df = ev_dir / "df.json"
        p_cv = ev_dir / "cv.json"
        p_nc_sfu = ev_dir / "nc_sfu.json"
        p_nc_dram = ev_dir / "nc_dram.json"
        p_hr.write_text(json.dumps({"kind": "headroom", "ncu_coverage_pct": 85.0, "ncu_coverage_sufficient": True}), encoding="utf-8")
        p_fa.write_text(json.dumps({"kind": "faial", "mode": "all", "passed": True, "kernels_analyzed": ["k1"], "failures": []}), encoding="utf-8")
        p_sa.write_text(json.dumps({
            "kind": "sanitize", "passed": True, "total_errors": 0,
            "tools": {"memcheck": {}, "initcheck": {}, "racecheck": {}, "synccheck": {}},
        }), encoding="utf-8")
        p_df.write_text(json.dumps({"kind": "diff_matrix", "passed": True}), encoding="utf-8")
        p_cv.write_text(json.dumps({"kind": "coverage", "passed": True, "errors": []}), encoding="utf-8")
        # NCU showing SFU-bound / NOT DRAM-bound (dram_pct=18.0%, xu_pipe_pct=34.0%)
        p_nc_sfu.write_text(json.dumps({
            "kind": "ncu", "kernel_count": 1,
            "kernels": [{"short_name": "k_hot_softmax_mufu<(int)16>", "headline": {"dram_pct": 18.0, "xu_pipe_pct": 34.0}}],
        }), encoding="utf-8")
        # NCU proving DRAM-bound & SFU idle (dram_pct=91.4%, xu_pipe_pct=3.2%)
        p_nc_dram.write_text(json.dumps({
            "kind": "ncu", "kernel_count": 1,
            "kernels": [{"short_name": "k_hot_softmax_mufu<(int)16>", "headline": {"dram_pct": 91.4, "xu_pipe_pct": 3.2}}],
        }), encoding="utf-8")

        pkt_fail = build_proof_packet(
            workload="mufu_test", claim="fast",
            nsys_path=nsys_j, ncu_path=p_nc_sfu, headroom_path=p_hr, audit_path=audit_hot_j,
            faial_path=p_fa, sanitize_path=p_sa, diff_path=p_df, coverage_path=p_cv,
            parity_passed=True, parity_note="exact",
            git_override={"repo_root": "/tmp", "commit_sha": "abc123456789", "branch": "main", "dirty": False},
        )
        self.assertEqual(pkt_fail["status"], "draft", f"Hot unproved HIGH MUFU should fail proof-packet: {pkt_fail}")
        self.assertTrue(any("sfu_mufu_offload_audit" in x for x in pkt_fail["not_proven"]), pkt_fail["not_proven"])

        pkt_ok = build_proof_packet(
            workload="mufu_test", claim="fast",
            nsys_path=nsys_j, ncu_path=p_nc_dram, headroom_path=p_hr, audit_path=audit_hot_j,
            faial_path=p_fa, sanitize_path=p_sa, diff_path=p_df, coverage_path=p_cv,
            parity_passed=True, parity_note="exact",
            git_override={"repo_root": "/tmp", "commit_sha": "abc123456789", "branch": "main", "dirty": False},
        )
        self.assertEqual(pkt_ok["status"], "verdict", f"DRAM-proved hot MUFU should pass proof-packet: {pkt_ok}")
        self.assertEqual(pkt_ok["not_proven"], [])

    @unittest.skipUnless(shutil.which("nvcc") and _has_cuobjdump_backend(), "Requires nvcc + cuobjdump (host or Docker)")
    def test_55b_mufu_offload_severity_live_binary(self) -> None:
        cu = self.td / "probe_mufu_sev.cu"
        cu.write_text(
            load_fixture("triage/mufu_and_triage/test_55b_mufu_offload_severity_live_binary.cu"),
            encoding="utf-8",
        )
        exe = self.td / "probe_mufu_sev"
        subprocess.run(["nvcc", "-O3", *nvcc_arch_flags("sm_89"), str(cu), "-o", str(exe)], capture_output=True, text=True, check=True)
        au_live = self.td / "au_live_55.json"
        r_au55 = run_diag("audit", "--binary", str(exe), "--out", str(au_live), check=False)
        self.assertEqual(r_au55.returncode, 2, f"Expected exit 2 on MUFU warnings:\n{r_au55.stdout}\n{r_au55.stderr}")
        ad = json.loads(au_live.read_text(encoding="utf-8"))
        self.assertGreaterEqual(ad["summary"].get("mufu_offload_high_count", -1), 1)
        by_nm = {w.get("display_name") or w["symbol"]: w for w in ad["mufu_offload_warnings"]}
        heavy_w = next(v for k, v in by_nm.items() if "k_heavy_ex2_rcp" in k)
        light_w = next(v for k, v in by_nm.items() if "k_light_rcp_f2i" in k)
        self.assertEqual(heavy_w.get("severity"), "HIGH")
        self.assertEqual(light_w.get("severity"), "MEDIUM")

    def test_56_rejects_excessive_and_bogus_accept_tradeoff_rubber_stamping(self) -> None:
        # Regression (session 1418706c goal_triage_v6/v7/v8):
        # 1) Never allow ACCEPT_TRADEOFF on hard defects: NSYS_HIGH_RUN_VARIANCE, NSYS_GPU_AUTONOMY,
        #    NSYS_ALLOC_IN_HOT_WINDOW, NSYS_TINY_GRID_GLUE_STORM (>=2ms), AUDIT_SPILL, AUDIT_BANNED, AUDIT_HOST_POLLING_LOOP.
        # 2) AUDIT_IMAD_WIDE_HI MUST reject bogus `pointer offset arithmetic` excuse (audit already excludes imad_ptr!).
        # 3) AUDIT_SFU_MUFU_OFFLOAD (hot >=1ms) MUST require SFU/ablation/stall evidence (xu_pipe/stall/ablat/measured),
        #    NOT just bare `DRAM=85%`!
        # 4) Any ACCEPT_TRADEOFF on >=0.5ms or AUDIT_*/NSYS_* MUST carry numeric hardware/measurement proof.
        # 5) Even when FIX_NOW > 0 (and even under headroom=PIVOT!), >=3 HIGH ACCEPT_TRADEOFF exceeding FIX_NOW
        #    MUST FAIL CLOSED with EXCESSIVE_ACCEPT_TRADEOFF.
        mf_j = self.td / "mf_56.json"
        findings = [
            {
                "id": "F001", "category": "AUDIT_SFU_MUFU_OFFLOAD", "severity": "HIGH", "impact_ms": 33.8,
                "title": "SASS SFU/MUFU offload candidates (27 HIGH): k_hot_a(MUFU=36,F2I=48,33.8ms)",
                "evidence": {"kernel_count": 27, "hot_match_count": 3},
            },
            {
                "id": "F002", "category": "AUDIT_IMAD_WIDE_HI", "severity": "HIGH", "impact_ms": 4.1,
                "title": "SASS IMAD.WIDE/IMAD.HI cycle tradeoff (48 kernels): k_gemv(IMAD.W/H=48,8.4%)",
                "evidence": {"kernel_count": 48, "hot_match_count": 2},
            },
            {
                "id": "F003", "category": "NSYS_HIGH_RUN_VARIANCE", "severity": "HIGH", "impact_ms": 0.0,
                "title": "HIGH_RUN_VARIANCE: spread 5.68% across runs",
                "evidence": {"warning": "HIGH_RUN_VARIANCE"},
            },
            {
                "id": "F004", "category": "NSYS_TINY_GRID_GLUE_STORM", "severity": "HIGH", "impact_ms": 4.9,
                "title": "TINY_GRID_GLUE_STORM: 1327 tiny-grid launches (total 4.90 ms)",
                "evidence": {"launch_count": 1327},
            },
            {
                "id": "F005", "category": "NSYS_GPU_AUTONOMY", "severity": "HIGH", "impact_ms": 2.0,
                "title": "GPU autonomy violated: GPU_IDLE_GT_2PCT(2.4%)",
                "evidence": {"violations": ["GPU_IDLE_GT_2PCT(2.4%)"]},
            },
            {
                "id": "F006", "category": "NCU_KERNEL_TRIAGE", "severity": "HIGH", "impact_ms": 1.2,
                "title": "[NCU] k_a: SMEM_BANK_CONFLICTS",
                "evidence": {"diagnoses": [{"pattern": "SMEM_BANK_CONFLICTS"}]},
            },
        ]
        # Compute canonical sha256 via gpu_diag helper
        sys.path.insert(0, str(DIAG.parent))
        import importlib.util
        spec = importlib.util.spec_from_file_location("gd56", str(DIAG))
        gd56 = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(gd56)
        sha = gd56.sha256_canonical(findings)
        mf_j.write_text(json.dumps({
            "kind": "manifest", "schema_version": 2, "manifest_sha256": sha,
            "finding_count": len(findings), "findings": findings,
        }), encoding="utf-8")
        hr_piv = self.td / "hr_piv_56.json"
        hr_piv.write_text(json.dumps({"kind": "headroom", "verdict": "PIVOT", "attainable_pct": 87.5, "false_saturation_alert": False}), encoding="utf-8")

        def _run_cov(disps: list[dict]) -> dict:
            rp = self.td / "resp_56.json"
            rp.write_text(json.dumps({"kind": "triage_response", "manifest_sha256": sha, "dispositions": disps}), encoding="utf-8")
            r = run_diag("check-coverage", str(mf_j), str(rp), "--headroom", str(hr_piv), check=False)
            return json.loads(r.stdout)

        # Case A: Replicate exact v7/v8 excuses -> MUST reject ALL of:
        #   F001 (DRAM-only without xu_pipe/ablation), F002 (bogus pointer arithmetic excuse),
        #   F003 (NSYS_HIGH_RUN_VARIANCE forbidden), F004 (TINY_GRID_GLUE_STORM forbidden),
        #   F005 (NSYS_GPU_AUTONOMY forbidden), F006 (handwavy non-numeric >=0.5ms), + EXCESSIVE_ACCEPT_TRADEOFF
        res_bad = _run_cov([
            {"id": "F001", "verdict": "ACCEPT_TRADEOFF", "root_cause": "mufu reduced 69->57; hot trit_verify runs 83.9-93.8% DRAM BW.", "evidence": "F001"},
            {"id": "F002", "verdict": "ACCEPT_TRADEOFF", "root_cause": "IMAD.WIDE/HI warnings across 48 kernels are 64-bit pointer offset arithmetic", "evidence": "F002"},
            {"id": "F003", "verdict": "ACCEPT_TRADEOFF", "root_cause": "spread 5.68% is a single OS scheduling spike", "evidence": "F003"},
            {"id": "F004", "verdict": "ACCEPT_TRADEOFF", "root_cause": "1327 in-graph nodes counted individually", "evidence": "F004"},
            {"id": "F005", "verdict": "ACCEPT_TRADEOFF", "root_cause": "only 2.4% idle remaining", "evidence": "F005"},
            {"id": "F006", "verdict": "ACCEPT_TRADEOFF", "root_cause": "accepted lut gather tradeoff for now", "evidence": "F006"},
        ])
        self.assertFalse(res_bad["passed"])
        errs_txt = "\n".join(res_bad["errors"])
        for needle in ("F001:", "F002:", "imad_ptr", "F003:", "F004:", "F005:", "F006:", "EXCESSIVE_ACCEPT_TRADEOFF"):
            self.assertIn(needle, errs_txt, f"Missing expected rejection `{needle}` in:\n{errs_txt}")

        # Case B: Even with 1 FIX_NOW, 3 HIGH ACCEPT_TRADEOFF (> FIX_NOW) MUST STILL trigger EXCESSIVE_ACCEPT_TRADEOFF!
        res_ratio = _run_cov([
            {"id": "F001", "verdict": "ACCEPT_TRADEOFF", "root_cause": "NCU DRAM=92.8% and xu_pipe=2.1%; Cody-Waite offload measured +0.2ms regression", "evidence": "F001"},
            {"id": "F002", "verdict": "ACCEPT_TRADEOFF", "root_cause": "SASS audit proved remaining 1D scalar scaling keeps FFMA 1.0c vs IMAD.W/H 4.0c (measured +0.3ms regression)", "evidence": "F002"},
            {"id": "F003", "verdict": "FIX_NOW", "root_cause": "Variance >5% requires quiet-box re-capture", "plan_item": "Lock clocks and re-capture", "evidence": "F003"},
            {"id": "F004", "verdict": "MERGED_WITH", "merged_into": "F005", "root_cause": "Fuse glue kernels inside graph", "evidence": "F004"},
            {"id": "F005", "verdict": "FIX_NOW", "root_cause": "2.4% idle > 2% target", "plan_item": "Fuse host sync out of decode window", "evidence": "F005"},
            {"id": "F006", "verdict": "ACCEPT_TRADEOFF", "root_cause": "NCU shows 0.1% warp stall on lut[256] gather while sustaining 93.8% DRAM BW", "evidence": "F006"},
        ])
        self.assertFalse(res_ratio["passed"], f"Expected EXCESSIVE_ACCEPT_TRADEOFF for 3 HIGH accepts > 2 FIX_NOW: {res_ratio}")
        self.assertTrue(any("EXCESSIVE_ACCEPT_TRADEOFF" in e for e in res_ratio["errors"]), res_ratio["errors"])

        # Case C: Honest FIX_NOW on actionable items + <=2 well-proved ACCEPT_TRADEOFF -> PASS!
        res_ok = _run_cov([
            {"id": "F001", "verdict": "FIX_NOW", "root_cause": "Hot kernels still execute EX2+RCP and 48x F2I", "plan_item": "Offload EX2+RCP to tanh.approx and F2I to magic bias", "evidence": "F001"},
            {"id": "F002", "verdict": "FIX_NOW", "root_cause": "SASS shows integer /26 IMAD.HI in s4s4 epilogue", "plan_item": "Replace /26 with 32-bit shift-mul", "evidence": "F002"},
            {"id": "F003", "verdict": "FIX_NOW", "root_cause": "Variance >5%", "plan_item": "Re-capture quiet box", "evidence": "F003"},
            {"id": "F004", "verdict": "FIX_NOW", "root_cause": "1327 tiny launches", "plan_item": "Fuse row-local glue onto producer grid", "evidence": "F004"},
            {"id": "F005", "verdict": "FIX_NOW", "root_cause": "2.4% idle > 2%", "plan_item": "Eliminate host sync gap", "evidence": "F005"},
            {"id": "F006", "verdict": "ACCEPT_TRADEOFF", "root_cause": "NCU shows 0.1% warp stall on lut[256] random gather while sustaining 93.8% DRAM BW", "evidence": "F006"},
        ])
        self.assertTrue(res_ok["passed"], f"Expected honest FIX_NOW + 1 well-proved ACCEPT_TRADEOFF to PASS: {res_ok}")

    def test_65_triage_op_level_win_anti_kb_binding_and_docs_checklist(self) -> None:
        # Contract (Requirements 3 & 5):
        # 1) `triage` MUST classify top-8 hot kernels by op (`attention.verify`, `attention.reduce`, `gemm.quant`,
        #    `ssm.gdn`, `lm_head`) and emit >=1 WIN + >=1 ANTI KB recipe per hot op directly into BOTH
        #    `diag_manifest.json` and `diag_advice.json` — even from NSYS alone without narrow NCU tags!
        # 2) `references/gpu-autonomy-and-levers.md` MUST include the 5-row Attention Verification Checklist, and
        #    `SKILL.md` MUST document the Prompt-length != Decode-context gate.
        nsys_j = self.td / "ops_nsys.json"
        nsys_payload = {
            "kind": "nsys",
            "source": str(nsys_j),
            "gpu": {"name": "RTX 4060 Ti", "sm_count": 34, "bw_gb_s": 288.0, "vram_gb": 16.0},
            "summary": {"window_ms": 100.0, "gpu_busy_ms": 99.0, "gpu_idle_ms": 1.0, "gpu_idle_pct": 1.0, "rounds": 1, "ms_per_round": 100.0, "total_kernel_launches": 500, "distinct_kernels": 5, "h2d_calls": 0, "d2h_calls": 0, "d2d_calls": 0, "pageable_memcpy_calls": 0},
            "kernels": [
                {"short_name": "k_attn_verify_k5v5_imma_z<2>", "calls": 32, "total_ms": 28.0, "avg_us": 875.0, "grid_max": 64, "block_threads": 256, "regs": 64, "pct_kernel_time": 28.0, "flags": []},
                {"short_name": "k_gemm_trit_s8_imma", "calls": 192, "total_ms": 26.0, "avg_us": 135.4, "grid_max": 128, "block_threads": 256, "regs": 96, "pct_kernel_time": 26.0, "flags": []},
                {"short_name": "k_lstate_wy_apply_ozaki2", "calls": 48, "total_ms": 20.0, "avg_us": 416.7, "grid_max": 64, "block_threads": 256, "regs": 80, "pct_kernel_time": 20.0, "flags": []},
                {"short_name": "k_lm_head_argmax_q4_ksliced", "calls": 16, "total_ms": 15.0, "avg_us": 937.5, "grid_max": 68, "block_threads": 256, "regs": 64, "pct_kernel_time": 15.0, "flags": []},
                {"short_name": "k_attn_splitkv_reduce", "calls": 32, "total_ms": 10.0, "avg_us": 312.5, "grid_max": 4, "block_threads": 128, "regs": 48, "pct_kernel_time": 10.0, "flags": []},
            ],
            "idle_gap_chains": [],
            "warnings": [],
        }
        nsys_j.write_text(json.dumps(nsys_payload), encoding="utf-8")
        tdir = self.td / "triage_ops"
        run_diag("triage", "--nsys", str(nsys_j), "--out-dir", str(tdir))
        mf = json.loads((tdir / "diag_manifest.json").read_text(encoding="utf-8"))
        adv = json.loads((tdir / "diag_advice.json").read_text(encoding="utf-8"))

        for label, doc in (("manifest", mf), ("advice", adv)):
            checks = doc.get("hot_op_checklists") or []
            by_op = {c["op"]: c for c in checks}
            for req_op in ("attention.verify", "attention.reduce", "gemm.quant", "ssm.gdn", "lm_head"):
                self.assertIn(req_op, by_op, f"{label} missing hot_op_checklist for {req_op}: {list(by_op)}")
                self.assertTrue(by_op[req_op].get("win_recipes"), f"{label}:{req_op} missing WIN recipe")
                self.assertTrue(by_op[req_op].get("anti_recipes"), f"{label}:{req_op} missing ANTI recipe")

        # Architectural attention recipes MUST surface automatically in diag_advice without manual `recipes --search`
        all_adv_ids = {a["id"] for a in adv.get("top_action_plan", [])}
        for c in adv.get("hot_op_checklists", []):
            all_adv_ids.update(r["id"] for r in c.get("win_recipes", []))
        self.assertIn("multiquery-imma-single-kv-read", all_adv_ids)
        self.assertIn("split-kv-makespan-heuristic-and-warp-parallel-merge", all_adv_ids)
        self.assertIn("bmma-1bit-coarse-kv-prefilter", all_adv_ids)

        # Verify docs updates
        skill_root = SKILL_DIR
        levers_txt = (skill_root / "references" / "gpu-autonomy-and-levers.md").read_text(encoding="utf-8")
        for tok in ("Attention Verification Checklist", "1-READ KV", "*d_pos_ptr", "part_ml[split][head]", "sel_cnt = -1", "Zero legacy non-Split-KV"):
            self.assertIn(tok, levers_txt, f"Missing `{tok}` in gpu-autonomy-and-levers.md")
        skill_txt = (skill_root / "SKILL.md").read_text(encoding="utf-8")
        self.assertIn("--short-prompt-long-decode", skill_txt)

    def test_88_triage_microkernel_defer_ncu_continuity_roofline_opfilter_and_firstlaunch(self) -> None:
        """Verify all 6 portable triage/coverage/advise mechanisms:
        1) Micro-kernels (<30us, SM_STARVED only) downgrade to MEDIUM and allow PROVEN_FLOOR.
        2) DEFER_NON_HOT requires replaced_by + e2e_share_pct in [0,5] and avoids EXCESSIVE_ACCEPT_TRADEOFF.
        3) NCU coverage continuity forbids silently dropping --ncu after open HIGH NCU defects.
        4) NCU-only triage computes per-kernel roofline headroom + rejects <50% ceiling ACCEPT_TRADEOFF without roofline proof.
        5) advise filters out schema `speculative` recipes for unrelated kernel-level microarch findings.
        6) NCU_TINY_FIRST_LAUNCH_SUSPECT catches dur>=30us, grid<=8, waves<0.25, low SOL purely from hardware telemetry (zero kernel-name regex).
        """
        import gpu_diag as gd

        # (6) Pure hardware-physics NCU_TINY_FIRST_LAUNCH_SUSPECT on arbitrary kernel name (no name regex!)
        k_sp1 = {
            "short_name": "k_matrix_tile_solver<4>",
            "duration_us": 1474.0,
            "grid_blocks": 4,
            "metrics": {
                "launch__waves_per_multiprocessor": 0.06,
                "gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed": 19.0,
                "sm__throughput.avg.pct_of_peak_sustained_elapsed": 12.0,
                "sm__pipe_tensor_cycles_active_v2.avg.pct_of_peak_sustained_active": 0.0,
            },
        }
        d_sp1 = gd._classify_ncu_kernel(k_sp1)
        self.assertTrue(any(d["pattern"] == "NCU_TINY_FIRST_LAUNCH_SUSPECT" for d in d_sp1), d_sp1)
        # Boundary 6a: Tiny utility kernel (<30 us) MUST NOT trigger NCU_TINY_FIRST_LAUNCH_SUSPECT
        k_tiny = {
            "short_name": "k_argmax_f32",
            "duration_us": 16.7,
            "grid_blocks": 1,
            "metrics": {
                "launch__waves_per_multiprocessor": 0.03,
                "gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed": 8.0,
                "sm__throughput.avg.pct_of_peak_sustained_elapsed": 4.0,
            },
        }
        self.assertFalse(any(d["pattern"] == "NCU_TINY_FIRST_LAUNCH_SUSPECT" for d in gd._classify_ncu_kernel(k_tiny)))
        # Boundary 6b: Small grid saturating DRAM (>=50%) MUST NOT trigger NCU_TINY_FIRST_LAUNCH_SUSPECT
        k_sat = {
            "short_name": "k_small_grid_saturated",
            "duration_us": 120.0,
            "grid_blocks": 4,
            "metrics": {
                "launch__waves_per_multiprocessor": 0.12,
                "gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed": 65.0,
                "sm__throughput.avg.pct_of_peak_sustained_elapsed": 20.0,
            },
        }
        self.assertFalse(any(d["pattern"] == "NCU_TINY_FIRST_LAUNCH_SUSPECT" for d in gd._classify_ncu_kernel(k_sat)))

        # Build a portable NCU JSON with:
        # - k_argmax_f32 (16.7 us micro-kernel, SM_STARVED only) -> MEDIUM + PROVEN_FLOOR allowed
        # - k_micro_spill (18.0 us micro-kernel WITH hard defect SPILL_BOUND) -> stays HIGH, rejects PROVEN_FLOOR!
        # - k_attn_decode_legacy (14600 us legacy alternative, 18% DRAM) -> HIGH, defer via DEFER_NON_HOT
        # - k_moe_grouped_gemm (420 us active, TC=4.4% / DRAM=21%) -> HIGH, LOCAL_OPTIMUM rejects ACCEPT_TRADEOFF without roofline proof
        ncu_j = self.td / "diag_ncu_88.json"
        ncu_j.write_text(json.dumps({
            "kind": "ncu",
            "source": "bench_custom.ncu-repz",
            "kernel_count": 4,
            "kernels": [
                {
                    "short_name": "k_argmax_f32",
                    "headline": {"duration_us": 16.7, "sm_pct": 4.0, "dram_pct": 8.0, "waves_per_sm": 0.03},
                    "diagnoses": [{"pattern": "SM_STARVED", "severity": "HIGH", "evidence": "grid=1, waves=0.03"}],
                    "ncu_rules": [{"rule": "LaunchConfiguration", "est_speedup_pct": 90.0}],
                },
                {
                    "short_name": "k_micro_spill",
                    "headline": {"duration_us": 18.0, "sm_pct": 12.0, "dram_pct": 15.0, "waves_per_sm": 0.06},
                    "diagnoses": [{"pattern": "SPILL_BOUND", "severity": "HIGH", "evidence": "local_st=128"}],
                    "ncu_rules": [],
                },
                {
                    "short_name": "k_attn_decode_legacy",
                    "headline": {"duration_us": 14600.0, "sm_pct": 14.0, "dram_pct": 18.0, "waves_per_sm": 0.12},
                    "diagnoses": [{"pattern": "SM_STARVED", "severity": "HIGH", "evidence": "grid=8, waves=0.12"}],
                    "ncu_rules": [],
                },
                {
                    "short_name": "k_moe_grouped_gemm",
                    "headline": {"duration_us": 420.0, "sm_pct": 18.0, "dram_pct": 21.0, "tensor_pct": 4.4, "waves_per_sm": 1.0},
                    "diagnoses": [{"pattern": "MEMORY_LATENCY_BOUND", "severity": "HIGH", "evidence": "long_sb=45.8%"}],
                    "ncu_rules": [],
                },
            ],
        }), encoding="utf-8")

        out_tr = self.td / "triage_88"
        r_tr = run_diag("triage", "--ncu", str(ncu_j), "--out-dir", str(out_tr), "--read-recipes", "0")
        self.assertEqual(r_tr.returncode, 0, r_tr.stdout + r_tr.stderr)

        # (4a) NCU-only triage MUST produce non-null diag_headroom.json with mode=ncu_only
        hr_p = out_tr / "diag_headroom.json"
        self.assertTrue(hr_p.is_file(), "NCU-only triage must write diag_headroom.json")
        hr = json.loads(hr_p.read_text(encoding="utf-8"))
        self.assertEqual(hr["mode"], "ncu_only")
        self.assertEqual(hr["verdict"], "CONTINUE")
        self.assertTrue(hr["local_optimum_kernels"], hr)

        # (1a) Micro-kernel k_argmax_f32 downgraded to MEDIUM with micro_kernel_floor;
        #      k_micro_spill (<30us WITH hard SPILL_BOUND) MUST remain HIGH with NO micro_kernel_floor!
        mf_p = out_tr / "diag_manifest.json"
        mf = json.loads(mf_p.read_text(encoding="utf-8"))
        by_k = {f["evidence"]["kernel"]: f for f in mf["findings"]}
        self.assertEqual(by_k["k_argmax_f32"]["severity"], "MEDIUM")
        self.assertIn("micro_kernel_floor", by_k["k_argmax_f32"]["evidence"])
        self.assertEqual(by_k["k_micro_spill"]["severity"], "HIGH")
        self.assertNotIn("micro_kernel_floor", by_k["k_micro_spill"]["evidence"])
        self.assertFalse(mf["ncu_omitted"])

        # (5) advise MUST NOT recommend schema `speculative` recipes for k_attn_decode_legacy or k_argmax_f32
        adv = json.loads((out_tr / "diag_advice.json").read_text(encoding="utf-8"))
        for rec_entry in adv["recommendations"]:
            for tr_r in rec_entry["try_recipes"]:
                self.assertNotIn("speculative", str(tr_r.get("op") or "").lower(), tr_r)

        def _base_ok_disps() -> list[dict[str, object]]:
            return [
                {
                    "id": by_k["k_argmax_f32"]["id"], "actual_ms": 0.017, "loss_ms": 0.0,
                    "verdict": "PROVEN_FLOOR", "floor_formula": "16.7 us <= 2.5 * 8.0 us launch floor",
                    "root_cause": "1-CTA argmax at launch floor", "evidence": "NCU 16.7 us",
                },
                {
                    "id": by_k["k_micro_spill"]["id"], "actual_ms": 0.018, "loss_ms": 0.01,
                    "verdict": "FIX_NOW", "plan_item": "Eliminate local_st=128 register spill",
                    "root_cause": "register spill in micro-kernel", "evidence": "NCU local_st=128",
                },
                {
                    "id": by_k["k_attn_decode_legacy"]["id"], "actual_ms": 14.6, "loss_ms": 0.0,
                    "verdict": "DEFER_NON_HOT", "replaced_by": "k_attn_decode_v2", "e2e_share_pct": 0.0,
                    "root_cause": "legacy reference kernel replaced by v2", "evidence": "e2e_share=0%",
                },
                {
                    "id": by_k["k_moe_grouped_gemm"]["id"], "actual_ms": 0.42, "loss_ms": 0.3,
                    "verdict": "FIX_NOW", "plan_item": "Stage epilogue stores in SMEM to lift sparse store 1.9/32B -> 32/32B",
                    "root_cause": "long_scoreboard=45.8% and TC=4.4%", "evidence": "NCU 420 us TC=4.4%",
                },
            ]

        # (4b) ACCEPT_TRADEOFF without absolute roofline proof on <50% ceiling kernel MUST be rejected via CLI!
        d_local_opt = _base_ok_disps()
        d_local_opt[3] = {
            "id": by_k["k_moe_grouped_gemm"]["id"], "actual_ms": 0.42, "loss_ms": 0.3,
            "verdict": "ACCEPT_TRADEOFF",
            "root_cause": "grouped GEMM is 5.1x faster than fallback baseline across M=8..24",
            "evidence": "NCU 420 us TC=4.4%",
        }
        resp_bad = self.td / "resp_bad_88.json"
        resp_bad.write_text(json.dumps({"manifest_sha256": mf["manifest_sha256"], "dispositions": d_local_opt}), encoding="utf-8")
        r_bad = run_diag("check-coverage", str(mf_p), str(resp_bad), "--headroom", str(hr_p), check=False)
        self.assertEqual(r_bad.returncode, 1)
        self.assertIn("LOCAL_OPTIMUM_REJECTED", r_bad.stdout)

        # (2b) Negative boundaries for DEFER_NON_HOT: missing replaced_by & e2e_share_pct > 5 MUST FAIL CLOSED!
        for mut_label, mut_fn, exp_tok in (
            ("missing_replaced_by", lambda ds: ds[2].update({"replaced_by": ""}), "replaced_by"),
            ("share_gt_5", lambda ds: ds[2].update({"e2e_share_pct": 6.0}), "e2e_share_pct"),
            ("micro_spill_floor", lambda ds: ds[1].update({"verdict": "PROVEN_FLOOR", "floor_formula": "18 us <= 20 us"}), "PROVEN_FLOOR` rejected"),
        ):
            ds_m = _base_ok_disps()
            mut_fn(ds_m)
            rp_m = self.td / f"resp_{mut_label}.json"
            rp_m.write_text(json.dumps({"manifest_sha256": mf["manifest_sha256"], "dispositions": ds_m}), encoding="utf-8")
            r_m = run_diag("check-coverage", str(mf_p), str(rp_m), "--headroom", str(hr_p), check=False)
            self.assertEqual(r_m.returncode, 1, f"{mut_label} should fail closed:\n{r_m.stdout}")
            self.assertIn(exp_tok, r_m.stdout, f"{mut_label}: {r_m.stdout}")

        # (1b + 2a) Valid response passes via CLI!
        resp_ok = self.td / "resp_ok_88.json"
        resp_ok.write_text(json.dumps({"manifest_sha256": mf["manifest_sha256"], "dispositions": _base_ok_disps()}), encoding="utf-8")
        cov_ok_p = self.td / "cov_ok_88.json"
        r_ok = run_diag("check-coverage", str(mf_p), str(resp_ok), "--headroom", str(hr_p), "--out", str(cov_ok_p), check=False)
        self.assertEqual(r_ok.returncode, 0, r_ok.stdout + r_ok.stderr)
        cov_ok = json.loads(cov_ok_p.read_text(encoding="utf-8"))
        self.assertEqual(cov_ok["summary"]["verdict_counts"].get("DEFER_NON_HOT"), 1)
        self.assertEqual(cov_ok["summary"]["verdict_counts"].get("PROVEN_FLOOR"), 1)
        self.assertFalse(cov_ok["summary"]["ncu_omitted"])

        # (7) NCU-only headroom display/reason MUST NOT print `Ref=None`, `GPU-Busy=None%`, or `GPU-busy >= 97%`,
        #     AND MoE grouped kernels must classify as `moe.grouped` (ranking MoE recipes above `flat-k16b`).
        r_show_adv = run_diag("show", str(out_tr / "diag_advice.json"), "--full")
        self.assertNotIn("Ref=None", r_show_adv.stdout)
        self.assertNotIn("GPU-Busy=None%", r_show_adv.stdout)
        self.assertNotIn("GPU-busy >= 97%", r_show_adv.stdout)
        self.assertIn("ncu-only", r_show_adv.stdout.lower())
        self.assertIn("Below-50% Ceiling", r_show_adv.stdout)

        adv_data = json.loads((out_tr / "diag_advice.json").read_text(encoding="utf-8"))
        self.assertNotIn("GPU-busy >= 97%", adv_data["decision_reason"])
        self.assertIn("NCU-ONLY", adv_data["decision_reason"])
        chk_ops = [c["op"] for c in adv_data.get("hot_op_checklists", [])]
        self.assertIn("moe.grouped", chk_ops, f"MoE grouped kernel must bind moe.grouped op class: {chk_ops}")
        plan_ids = [p["id"] for p in adv_data.get("top_action_plan", [])]
        self.assertIn("moe-masked-grouped-gemm-block-m-by-expected-m", plan_ids[:5], plan_ids[:6])
        self.assertIn("moe-warp-match-aggregated-routing-atomics", plan_ids[:5], plan_ids[:6])
        self.assertNotIn("flat-k16b-zero-swizzle-weight-layout-orthogonal-gemv-and-imma", plan_ids[:5])

        # (3a) NCU coverage continuity via same-dir overwrite + explicit `--prev-manifest` CLI flag
        mf_prev_copy = self.td / "mf_prev_with_ncu.json"
        mf_prev_copy.write_text(mf_p.read_text(encoding="utf-8"), encoding="utf-8")
        aud_j = self.td / "diag_aud_88.json"
        aud_j.write_text(json.dumps({
            "kind": "audit", "binary": "/fake/bench_bin", "pure_int_gate_passed": True,
            "binary_spills": [], "fp_materialization_errors": [], "source_ban_hits": [],
            "mufu_offload_warnings": [], "imad_wide_hi_warnings": [], "smem_byte_wide_warnings": [],
            "summary": {"binary_spill_count": 0},
        }), encoding="utf-8")
        r_drop = run_diag("triage", "--audit", str(aud_j), "--out-dir", str(out_tr), "--read-recipes", "0")
        self.assertEqual(r_drop.returncode, 0, r_drop.stdout + r_drop.stderr)
        mf_drop = json.loads(mf_p.read_text(encoding="utf-8"))
        self.assertTrue(mf_drop["ncu_omitted"])
        self.assertEqual(mf_drop.get("prior_open_high_ncu_count"), 3)
        resp_empty = self.td / "resp_empty_88.json"
        resp_empty.write_text(json.dumps({"manifest_sha256": mf_drop["manifest_sha256"], "dispositions": []}), encoding="utf-8")
        r_cov_drop = run_diag("check-coverage", str(mf_p), str(resp_empty), check=False)
        self.assertEqual(r_cov_drop.returncode, 1)
        self.assertIn("NCU_COVERAGE_DROPPED", r_cov_drop.stdout)

        # (3b) Fresh audit-only triage in a NEW dir + `--prev-manifest` CLI flag MUST ALSO fail with NCU_COVERAGE_DROPPED,
        #      AND proof-packet MUST reject a coverage report where `ncu_omitted=true`!
        out_fresh = self.td / "triage_fresh_no_ncu"
        run_diag("triage", "--audit", str(aud_j), "--out-dir", str(out_fresh), "--read-recipes", "0")
        mf_fresh_p = out_fresh / "diag_manifest.json"
        mf_fresh = json.loads(mf_fresh_p.read_text(encoding="utf-8"))
        resp_fresh = self.td / "resp_fresh.json"
        resp_fresh.write_text(json.dumps({"manifest_sha256": mf_fresh["manifest_sha256"], "dispositions": []}), encoding="utf-8")
        r_prev_cli = run_diag("check-coverage", str(mf_fresh_p), str(resp_fresh), "--prev-manifest", str(mf_prev_copy), check=False)
        self.assertEqual(r_prev_cli.returncode, 1)
        self.assertIn("NCU_COVERAGE_DROPPED", r_prev_cli.stdout)

        cov_omitted_p = self.td / "cov_omitted.json"
        run_diag("check-coverage", str(mf_fresh_p), str(resp_fresh), "--out", str(cov_omitted_p))
        pp_out = self.td / "proof_omitted.json"
        r_pp = run_diag("proof-packet", "--workload", "test", "--claim", "test", "--coverage", str(cov_omitted_p), "--out", str(pp_out), "--strict", check=False)
        self.assertEqual(r_pp.returncode, 1)
        pp_data = json.loads(pp_out.read_text(encoding="utf-8"))
        cov_gate = next(g for g in pp_data["gates"] if g["name"] == "triage_coverage_100pct")
        self.assertFalse(cov_gate["passed"])
        self.assertIn("ncu_omitted=True", cov_gate["detail"])

        # (2c) DEFER_NON_HOT MUST be rejected on hard defect category AUDIT_SPILL!
        aud_spill = self.td / "diag_aud_spill.json"
        aud_spill.write_text(json.dumps({
            "kind": "audit", "binary": "/fake/bin", "pure_int_gate_passed": False,
            "binary_spills": [{"symbol": "k_sp", "display_name": "k_sp", "reg": 64, "stack": 32, "local": 0}],
            "fp_materialization_errors": [], "source_ban_hits": [],
            "mufu_offload_warnings": [], "imad_wide_hi_warnings": [], "smem_byte_wide_warnings": [],
            "summary": {"binary_spill_count": 1},
        }), encoding="utf-8")
        mf_sp_p = self.td / "mf_sp.json"
        run_diag("manifest", "--audit", str(aud_spill), "--out", str(mf_sp_p))
        mf_sp = json.loads(mf_sp_p.read_text(encoding="utf-8"))
        resp_sp = self.td / "resp_sp_defer.json"
        resp_sp.write_text(json.dumps({
            "manifest_sha256": mf_sp["manifest_sha256"],
            "dispositions": [{
                "id": "F001", "actual_ms": 0.0, "loss_ms": 0.0,
                "verdict": "DEFER_NON_HOT", "replaced_by": "k_other", "e2e_share_pct": 0.0,
                "root_cause": "trying to defer a binary spill", "evidence": "STACK=32B",
            }],
        }), encoding="utf-8")
        r_sp = run_diag("check-coverage", str(mf_sp_p), str(resp_sp), check=False)
        self.assertEqual(r_sp.returncode, 1)
        self.assertIn("DEFER_NON_HOT` is FORBIDDEN", r_sp.stdout)

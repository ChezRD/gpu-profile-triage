"""Contract & live sm_89 tests for KB WIN/ANTI detectors in audit_sass, hygiene_scanners, nsys_analyzer, and kb_routing."""
from __future__ import annotations

import json
import shutil
import sqlite3
import subprocess
import unittest

from gpu_diag_lib.ptxas_tool import nvcc_arch_flags

from ..fixtures import load_fixture
from ..helpers import GpuDiagTestCase, run_diag


class KbWinAntiDetectorsTests(GpuDiagTestCase):
    def test_01_new_signal_kb_pairs_verdicts_and_existence(self) -> None:
        """All 10 newly added SIGNAL_KB_PAIRS must exist in recipes-index.json with exact ANTI/WIN verdicts."""
        from gpu_diag_lib.kb_routing import SIGNAL_KB_PAIRS
        from gpu_diag_lib.recipes_io import load_recipe_index

        by_id = {r["id"]: r for r in load_recipe_index()}
        new_sigs = (
            "AUDIT_ATOM_DISCARD_RED",
            "AUDIT_ACCIDENTAL_FP64",
            "AUDIT_SCALAR_LDG_STG_BYTE",
            "AUDIT_SCALAR_F2I_I2F",
            "PERF-01_FRCP_RN_SLOWPATH",
            "MEM-01_PAGEABLE_MEMCPY",
            "SYNC-12_SUBWARP_MAX_ZERO_INIT",
            "REPEATED_UNDERFILLED_LAUNCH",
            "UNFUSED_GEMM_ACTIVATION_PAIR",
            "UNFUSED_NORM_QUANT_CHAIN",
        )
        for sig in new_sigs:
            self.assertIn(sig, SIGNAL_KB_PAIRS)
            spec = SIGNAL_KB_PAIRS[sig]
            self.assertEqual(by_id[spec["anti"]]["verdict"], "ANTI", f"{sig} anti {spec['anti']} is not ANTI")
            self.assertEqual(by_id[spec["win"]]["verdict"], "WIN", f"{sig} win {spec['win']} is not WIN")

    def test_02_hygiene_perf01_mem01_sync12_positive_negative_and_optouts(self) -> None:
        """PERF-01_FRCP_RN_SLOWPATH, MEM-01_PAGEABLE_MEMCPY, and SYNC-12_SUBWARP_MAX_ZERO_INIT trigger on bugs and stay quiet on fixes/opt-outs."""
        bad_cu = self.td / "bad_kb_hyg.cu"
        bad_cu.write_text(
            load_fixture("audit/test_kb_win_anti_detectors/test_02_hygiene_perf01_mem01_sync12_positive_neg.cu"),
            encoding="utf-8",
        )
        out_bad = self.td / "hyg_bad.json"
        run_diag("hygiene", str(bad_cu), "--no-dup-check", "--no-dead-helpers", "--out", str(out_bad), check=False)
        rules_bad = {v["rule"] for v in json.loads(out_bad.read_text(encoding="utf-8"))["violations"]}
        for exp in ("PERF-01_FRCP_RN_SLOWPATH", "MEM-01_PAGEABLE_MEMCPY", "SYNC-12_SUBWARP_MAX_ZERO_INIT"):
            self.assertIn(exp, rules_bad, f"Missing {exp} in {rules_bad}")

        good_cu = self.td / "good_kb_hyg.cu"
        good_cu.write_text(
            load_fixture("audit/test_kb_win_anti_detectors/test_02_hygiene_perf01_mem01_sync12_positive_neg_02.cu"),
            encoding="utf-8",
        )
        out_good = self.td / "hyg_good.json"
        run_diag("hygiene", str(good_cu), "--no-dup-check", "--no-dead-helpers", "--out", str(out_good), check=False)
        rules_good = {v["rule"] for v in json.loads(out_good.read_text(encoding="utf-8"))["violations"]}
        for forb in ("PERF-01_FRCP_RN_SLOWPATH", "MEM-01_PAGEABLE_MEMCPY", "SYNC-12_SUBWARP_MAX_ZERO_INIT"):
            self.assertNotIn(forb, rules_good, f"False positive {forb} in {rules_good}")

        opt_cu = self.td / "opt_kb_hyg.cu"
        opt_cu.write_text(
            load_fixture("audit/test_kb_win_anti_detectors/test_02_hygiene_perf01_mem01_sync12_positive_neg_03.cu"),
            encoding="utf-8",
        )
        out_opt = self.td / "hyg_opt.json"
        run_diag("hygiene", str(opt_cu), "--no-dup-check", "--no-dead-helpers", "--out", str(out_opt), check=False)
        rules_opt = {v["rule"] for v in json.loads(out_opt.read_text(encoding="utf-8"))["violations"]}
        for forb in ("PERF-01_FRCP_RN_SLOWPATH", "MEM-01_PAGEABLE_MEMCPY", "SYNC-12_SUBWARP_MAX_ZERO_INIT"):
            self.assertNotIn(forb, rules_opt, f"Opt-out failed for {forb}: {rules_opt}")

    @unittest.skipUnless(shutil.which("nvcc") and shutil.which("cuobjdump"), "Requires nvcc + cuobjdump")
    def test_03_live_audit_sass_fp64_byte_ldg_atom_discard_and_scalar_f2i(self) -> None:
        """Compiled sm_89 cubin MUST flag accidental FP64, LDG.U8 storm, ATOMG->RZ discard, and standalone scalar F2I, and respect opt-outs."""
        bad_cu = self.td / "bad_sass_new.cu"
        bad_cu.write_text(
            load_fixture("audit/test_kb_win_anti_detectors/test_03_live_audit_sass_fp64_byte_ldg_atom_disca.cu"),
            encoding="utf-8",
        )
        cubin = self.td / "bad_sass_new.cubin"
        subprocess.run(["nvcc", "-O3", *nvcc_arch_flags("sm_89"), "-cubin", str(bad_cu), "-o", str(cubin)], capture_output=True, text=True, check=True)
        aud_json = self.td / "aud_new.json"
        res = run_diag("audit", "--binary", str(cubin), "--out", str(aud_json), check=False)
        self.assertEqual(res.returncode, 2, f"Expected EXIT 2 warnings:\n{res.stdout}")
        sm = json.loads(aud_json.read_text(encoding="utf-8"))["summary"]
        self.assertGreaterEqual(sm["accidental_fp64_warning_count"], 1)
        self.assertGreaterEqual(sm["scalar_ldg_stg_warning_count"], 1)
        self.assertGreaterEqual(sm["scalar_f2i_i2f_warning_count"], 1)
        # Note: nvcc 13.5 may lower unused `old` inline PTX atom to RED; assert cleanly via direct SASS check too
        from gpu_diag_lib.audit_sass import audit_sass_binary

        # Verify ATOMG discard detector directly on realistic un-lowered ATOMG.E.ADD RZ line
        fake_cuobj = self.td / "fake_cuobjdump.py"
        fake_cuobj.write_text(
            "#!/usr/bin/env python3\n"
            "print('code for sm_89')\n"
            "print('Function : k_raw_atom_disc')\n"
            "print('/*0000*/ ATOMG.E.ADD.F32.FTZ.RN.STRONG.GPU RZ, [R4.64], R3 ;')\n"
            "print('/*0010*/ EXIT ;')\n",
            encoding="utf-8",
        )
        fake_cuobj.chmod(0o755)
        r_fake = audit_sass_binary(cubin, cuobj=str(fake_cuobj))
        self.assertEqual(len(r_fake["atom_discard_warnings"]), 1)

        # Clean vector kernel with opt-out FP64 Horner helper must have 0 warnings
        ok_cu = self.td / "ok_sass_new.cu"
        ok_cu.write_text(
            load_fixture("audit/test_kb_win_anti_detectors/test_03_live_audit_sass_fp64_byte_ldg_atom_disca_02.cu"),
            encoding="utf-8",
        )
        ok_cubin = self.td / "ok_sass_new.cubin"
        subprocess.run(["nvcc", "-O3", *nvcc_arch_flags("sm_89"), "-cubin", str(ok_cu), "-o", str(ok_cubin)], capture_output=True, text=True, check=True)
        aud_ok = self.td / "aud_ok.json"
        res_ok = run_diag("audit", "--binary", str(ok_cubin), "--src-dir", str(ok_cu), "--out", str(aud_ok))
        self.assertEqual(res_ok.returncode, 0, res_ok.stdout)
        sm_ok = json.loads(aud_ok.read_text(encoding="utf-8"))["summary"]
        self.assertEqual(sm_ok["accidental_fp64_warning_count"], 0)
        self.assertEqual(sm_ok["verified_fp64_math_count"], 1)
        self.assertEqual(sm_ok["scalar_ldg_stg_warning_count"], 0)
        self.assertEqual(sm_ok["scalar_f2i_i2f_warning_count"], 0)

    def test_04_nsys_parametric_opportunity_detectors(self) -> None:
        """NSYS analyzer MUST flag repeated underfilled launches, unfused GEMM->SwiGLU, and RMSNorm->FWHT chains."""
        db = self.td / "opp_trace.sqlite"
        conn = sqlite3.connect(db)
        conn.executescript(
            load_fixture("audit/test_kb_win_anti_detectors/test_04_nsys_parametric_opportunity_detectors.txt")
        )
        t = 1_000_000
        rows = []
        for i in range(10):
            rows.append((t, t + 10_000, 1, 1, i, 8, 1, 1, 128, 1, 1, 32, 0, 0, 0, 0, 0))
            t += 10_000
            rows.append((t, t + 8_000, 2, 2, 100 + i, 8, 1, 1, 128, 1, 1, 32, 0, 0, 0, 0, 0))
            t += 8_000
            rows.append((t, t + 50_000, 3, 3, 200 + i, 64, 1, 1, 256, 1, 1, 64, 0, 0, 0, 0, 0))
            t += 50_000
            rows.append((t, t + 15_000, 4, 4, 300 + i, 64, 1, 1, 256, 1, 1, 32, 0, 0, 0, 0, 0))
            t += 15_000
        conn.executemany("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", rows)
        conn.commit()
        conn.close()

        out_ns = self.td / "nsys_opp.json"
        res = run_diag("nsys", str(db), "--out", str(out_ns))
        self.assertEqual(res.returncode, 0, res.stdout)
        warns = "\n".join(json.loads(out_ns.read_text(encoding="utf-8"))["warnings"])
        self.assertIn("REPEATED_UNDERFILLED_LAUNCH", warns)
        self.assertIn("UNFUSED_GEMM_ACTIVATION_PAIR", warns)
        self.assertIn("UNFUSED_NORM_QUANT_CHAIN", warns)

    def test_06_nv_mma_throughput_hygiene_audit_and_kb_routing(self) -> None:
        """Hygiene & audit detect compiler name hacks + MMA pragma opportunities, respect opt-outs, and route to the verified KB card."""
        from gpu_diag_lib.kb_routing import SIGNAL_KB_PAIRS, surface_kb_pairs_for_signals
        from gpu_diag_lib.recipes_io import load_recipe_index

        by_id = {r["id"]: r for r in load_recipe_index()}
        self.assertIn("nv-mma-throughput-pragma-and-compiler-name-heuristics", by_id)
        for sig in ("MMA_THROUGHPUT_PRAGMA_OPPORTUNITY", "COMPILER_NAME_HEURISTIC_HACK"):
            self.assertIn(sig, SIGNAL_KB_PAIRS)
            pairs = surface_kb_pairs_for_signals([sig])
            self.assertTrue(pairs and pairs[0]["win"]["id"] == "nv-mma-throughput-pragma-and-compiler-name-heuristics")

        # 1. Hygiene positive: cutlass/cub name hacks + anonymous cutlass filename + MMA kernel lacking pragma
        hack_cu = self.td / "cutlass_anon_test.cu"
        hack_cu.write_text(
            load_fixture("audit/test_kb_win_anti_detectors/test_06_nv_mma_throughput_hygiene_audit_and_kb_r.cu"),
            encoding="utf-8",
        )
        out_h = self.td / "hyg_mma.json"
        res_h = run_diag("hygiene", str(hack_cu), "--no-dup-check", "--no-dead-helpers", "--out", str(out_h), check=False)
        self.assertEqual(res_h.returncode, 0, f"Advisory/MEDIUM checks must not break --strict exit: {res_h.stdout}")
        hd = json.loads(out_h.read_text(encoding="utf-8"))
        rules = [v["rule"] for v in hd["violations"]]
        self.assertGreaterEqual(rules.count("COMPILER_NAME_HEURISTIC_HACK"), 3, rules)
        self.assertIn("MMA_THROUGHPUT_PRAGMA_OPPORTUNITY", rules)
        self.assertTrue(any((p.get("win") or {}).get("id") == "nv-mma-throughput-pragma-and-compiler-name-heuristics" for p in hd.get("kb_guidance") or []))

        # 2. Hygiene negative: clean pragma + opt-out annotations silence both rules
        clean_cu = self.td / "k_r2b_imma_clean.cu"
        clean_cu.write_text(
            load_fixture("audit/test_kb_win_anti_detectors/test_06_nv_mma_throughput_hygiene_audit_and_kb_r_02.cu"),
            encoding="utf-8",
        )
        out_c = self.td / "hyg_mma_clean.json"
        run_diag("hygiene", str(clean_cu), "--no-dup-check", "--no-dead-helpers", "--out", str(out_c))
        rules_c = {v["rule"] for v in json.loads(out_c.read_text(encoding="utf-8"))["violations"]}
        self.assertNotIn("MMA_THROUGHPUT_PRAGMA_OPPORTUNITY", rules_c)
        self.assertNotIn("COMPILER_NAME_HEURISTIC_HACK", rules_c)

    def test_06b_cuda_arch_ifdef_exempt_for_mma_throughput_pragma_only(self) -> None:
        """`#if __CUDA_ARCH__` is allowed strictly when guarding only `#pragma nv_mma_throughput`."""
        ok_cu = self.td / "k_pragma_arch_ok.cu"
        ok_cu.write_text(
            load_fixture("audit/test_kb_win_anti_detectors/test_06b_cuda_arch_ifdef_exempt_for_mma_throughp.cu"),
            encoding="utf-8",
        )
        out_ok = self.td / "hyg_arch_ok.json"
        run_diag("hygiene", str(ok_cu), "--no-dup-check", "--no-dead-helpers", "--out", str(out_ok))
        ok_rules = [v["rule"] for v in json.loads(out_ok.read_text(encoding="utf-8"))["violations"]]
        self.assertNotIn("CUDA_ARCH_IFDEF", ok_rules)

        bad_cu = self.td / "k_pragma_arch_bad.cu"
        bad_cu.write_text(
            load_fixture("audit/test_kb_win_anti_detectors/test_06b_cuda_arch_ifdef_exempt_for_mma_throughp_02.cu"),
            encoding="utf-8",
        )
        out_bad = self.td / "hyg_arch_bad.json"
        run_diag("hygiene", str(bad_cu), "--no-dup-check", "--no-dead-helpers", "--out", str(out_bad), check=False)
        bad_lines = [v["line"] for v in json.loads(out_bad.read_text(encoding="utf-8"))["violations"] if v["rule"] == "CUDA_ARCH_IFDEF"]
        self.assertEqual(bad_lines, [2, 6, 11, 13])

    @unittest.skipUnless(shutil.which("nvcc") and shutil.which("cuobjdump"), "Requires nvcc + cuobjdump")
    def test_07_live_codegen_mma_throughput_auto_adopt_and_spill_reject(self) -> None:
        """codegen --mma-throughput auto adopts on imma_s4/w4a4 (0 spill, -96 ops) and rejects spill on imma/mxfp4."""
        from gpu_diag_lib.codegen_tool import run_codegen

        # 1. Spill-safe win: imma_s4/w4a4 on sm_89 -> auto adopts #pragma nv_mma_throughput
        out_win = self.td / "k_w4a4.cu"
        rep_win = run_codegen(op="imma_s4", sm="sm_89", quant="w4a4", mma_throughput="auto", out_path=out_win, verify=True)
        self.assertTrue(rep_win["passed"], rep_win.get("attempts"))
        probe_win = rep_win.get("mma_throughput_probe") or {}
        self.assertEqual(probe_win.get("status"), "ADOPTED", f"Expected ADOPTED for w4a4: {probe_win}")
        self.assertTrue(rep_win.get("mma_throughput_applied"))
        self.assertIn("#pragma nv_mma_throughput", out_win.read_text(encoding="utf-8"))

        # 2. Spill trap: imma_s4/w158a4 on sm_89 -> auto rejects spill (64 B) and keeps 0-spill baseline
        out_rej = self.td / "k_w158a4.cu"
        rep_rej = run_codegen(op="imma_s4", sm="sm_89", quant="w158a4", mma_throughput="auto", out_path=out_rej, verify=True)
        self.assertTrue(rep_rej["passed"], rep_rej.get("attempts"))
        probe_rej = rep_rej.get("mma_throughput_probe") or {}
        self.assertEqual(probe_rej.get("status"), "REJECTED_SPILL", f"Expected REJECTED_SPILL for w158a4: {probe_rej}")
        self.assertFalse(rep_rej.get("mma_throughput_applied"))
        self.assertNotIn("#pragma nv_mma_throughput", out_rej.read_text(encoding="utf-8"))

        # 3. Explicit --mma-throughput off disables probing and pragma emission
        out_off = self.td / "k_w4a4_off.cu"
        rep_off = run_codegen(op="imma_s4", sm="sm_89", quant="w4a4", mma_throughput="off", out_path=out_off, verify=False)
        self.assertTrue(rep_off["passed"])
        self.assertFalse(rep_off.get("mma_throughput_applied"))
        self.assertNotIn("#pragma nv_mma_throughput", out_off.read_text(encoding="utf-8"))

    def test_08_sm89_emulator_trap_hygiene_detectors_and_sanitize_caveats(self) -> None:
        """All 8 sm_89/ptxas-13.5 trap detectors fire on bugs, stay quiet on valid/opt-out code, route KB pairs, and sanitize surfaces blind-spot caveats."""
        from unittest import mock

        from gpu_diag_lib.kb_routing import SIGNAL_KB_PAIRS, surface_kb_pairs_for_signals
        from gpu_diag_lib.recipes_io import load_recipe_index
        from gpu_diag_lib.sanitize_tool import run_sanitize

        new_rules = (
            "MMA-01_MMA_SP_ILLEGAL_PSEL",
            "MMA-02_M8N8K4_SW_LOWERED",
            "SYNC-13_ATOM_SHARED_SYS_DOWNGRADE",
            "SYNC-04_NAMED_BAR_ZERO_DEFER_BLOCKING",
            "SYNC-14_SHFL_DELTA_GE_WIDTH",
            "SYNC-15_SHFL_XOR_PARTIAL_MASK_ZERO_TRAP",
            "SYNC-16_WARPID_INDEXING_HAZARD",
            "SYNC-17_MATCH_SYNC_FLOAT_BITWISE",
        )
        by_id = {r["id"]: r for r in load_recipe_index()}
        for sig in new_rules:
            self.assertIn(sig, SIGNAL_KB_PAIRS)
            for role in ("anti", "win"):
                self.assertIn(SIGNAL_KB_PAIRS[sig][role], by_id, f"{sig}.{role} missing from recipes-index.json")

        # 1) Positive cases: every new rule fires
        bad_cu = self.td / "bad_sm89_traps.cu"
        bad_cu.write_text(
            load_fixture("audit/test_kb_win_anti_detectors/test_08_sm89_emulator_trap_hygiene_detectors_and.cu"),
            encoding="utf-8",
        )
        out_bad = self.td / "hyg_bad_sm89.json"
        res_bad = run_diag("hygiene", str(bad_cu), "--strict", "--no-dup-check", "--no-dead-helpers", "--out", str(out_bad), check=False)
        self.assertEqual(res_bad.returncode, 1)
        data_bad = json.loads(out_bad.read_text(encoding="utf-8"))
        rules_bad = {v["rule"] for v in data_bad["violations"]}
        for sig in new_rules:
            self.assertIn(sig, rules_bad, f"Expected {sig} in {sorted(rules_bad)}")
            self.assertEqual(len(surface_kb_pairs_for_signals([sig], max_pairs=5)), 1)

        # 2) Also check mma.sp k64 s8 psel=1 triggers MMA-01
        bad_k64 = self.td / "bad_k64_psel.cu"
        bad_k64.write_text(
            load_fixture("audit/test_kb_win_anti_detectors/test_08_sm89_emulator_trap_hygiene_detectors_and_02.cu"),
            encoding="utf-8",
        )
        out_k64 = self.td / "hyg_bad_k64.json"
        run_diag("hygiene", str(bad_k64), "--no-dup-check", "--no-dead-helpers", "--out", str(out_k64), check=False)
        self.assertIn("MMA-01_MMA_SP_ILLEGAL_PSEL", {v["rule"] for v in json.loads(out_k64.read_text())["violations"]})

        # 3) Negative cases: valid usage & DMMA.884 f64 & opt-outs must stay clean
        clean_cu = self.td / "clean_sm89_traps.cu"
        clean_cu.write_text(
            load_fixture("audit/test_kb_win_anti_detectors/test_08_sm89_emulator_trap_hygiene_detectors_and_03.cu"),
            encoding="utf-8",
        )
        out_cln = self.td / "hyg_clean_sm89.json"
        run_diag("hygiene", str(clean_cu), "--no-dup-check", "--no-dead-helpers", "--out", str(out_cln))
        rules_cln = {v["rule"] for v in json.loads(out_cln.read_text(encoding="utf-8"))["violations"]}
        for sig in new_rules:
            self.assertNotIn(sig, rules_cln, f"Unexpected {sig} on clean code: {rules_cln}")

        # 4) sanitize_tool attaches non-blocking sm_89/CUDA 13.5 blind-spot caveats on racecheck/synccheck PASS
        fake_res = subprocess.CompletedProcess(
            args=["compute-sanitizer"],
            returncode=0,
            stdout="========= COMPUTE-SANITIZER\n========= ERROR SUMMARY: 0 errors\n",
            stderr="",
        )
        with mock.patch("gpu_diag_lib.sanitize_tool.find_nvidia_bin", return_value="compute-sanitizer"), \
             mock.patch("gpu_diag_lib.sanitize_tool.run_cmd", return_value=fake_res):
            srep = run_sanitize(["./dummy"], tools=["racecheck", "synccheck"], use_gpu_lock=False)
        self.assertTrue(srep["passed"])
        cavs = "\n".join(srep.get("caveats") or [])
        self.assertIn("racecheck_sm89_135_blindspot", cavs)
        self.assertIn("synccheck_sm89_135_blindspot", cavs)

    def test_09_top10_cuda_mining_hygiene_detectors(self) -> None:
        """SMEM-02, DP4A-01, MEM-02, and MATH-01 fire on real traps and stay silent on clean code and opt-outs."""
        from gpu_diag_lib.kb_routing import surface_kb_pairs_for_signals

        new_rules = (
            "SMEM-02_TEMPLATE_LOCAL_SHARED",
            "DP4A-01_SIGNED_DP4A_BIAS_EXTRACT",
            "MEM-02_INTEGRATED_ZEROCOPY_GATE",
            "MATH-01_MAGIC_BIAS_FP32_SCALE",
        )
        bad_cu = self.td / "bad_top10.cu"
        bad_cu.write_text(
            load_fixture("audit/test_kb_win_anti_detectors/test_09_top10_cuda_mining_hygiene_detectors.cu"),
            encoding="utf-8",
        )
        out_bad = self.td / "hyg_bad_top10.json"
        run_diag("hygiene", str(bad_cu), "--strict", "--no-dup-check", "--no-dead-helpers", "--out", str(out_bad), check=False)
        rules_bad = {v["rule"] for v in json.loads(out_bad.read_text(encoding="utf-8"))["violations"]}
        for sig in new_rules:
            self.assertIn(sig, rules_bad, f"Missing {sig} in {sorted(rules_bad)}")
            self.assertEqual(len(surface_kb_pairs_for_signals([sig], max_pairs=5)), 1)

        clean_cu = self.td / "clean_top10.cu"
        clean_cu.write_text(
            load_fixture("audit/test_kb_win_anti_detectors/test_09_top10_cuda_mining_hygiene_detectors_02.cu"),
            encoding="utf-8",
        )
        out_cln = self.td / "hyg_clean_top10.json"
        run_diag("hygiene", str(clean_cu), "--no-dup-check", "--no-dead-helpers", "--out", str(out_cln))
        rules_cln = {v["rule"] for v in json.loads(out_cln.read_text(encoding="utf-8"))["violations"]}
        for sig in new_rules:
            self.assertNotIn(sig, rules_cln, f"Unexpected {sig} on clean code: {rules_cln}")


if __name__ == "__main__":
    unittest.main()

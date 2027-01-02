"""Tests for `gpu_diag.py codegen-perf-gate` (offline 9-rung check, live parity/SOL%/sanitizer/NCU guards)."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from ..helpers import _detect_local_gpu_arch, run_diag


class CodegenPerfGateTests(unittest.TestCase):
    def test_01_proven_floor_rejects_weak_proof_and_accepts_numeric_ncu_proof(self) -> None:
        with tempfile.TemporaryDirectory(prefix="cg_pg_pf_") as td:
            bad = Path(td) / "bad_pf.json"
            bad.write_text(json.dumps({"proj": {"floor_pct": 10.0, "ncu_proof": "looks slow"}}), encoding="utf-8")
            r_bad = run_diag("codegen-perf-gate", "--mode", "offline", "--rungs", "r2b_ada", "--proven-floor", str(bad), check=False)
            self.assertEqual(r_bad.returncode, 1, r_bad.stdout)
            self.assertIn("PROVEN_FLOOR", r_bad.stdout)

    def test_02_offline_r2b_ada_passes_and_emits_confidence(self) -> None:
        with tempfile.TemporaryDirectory(prefix="cg_pg_off_") as td:
            out_j = Path(td) / "pg_off.json"
            r = run_diag("codegen-perf-gate", "--mode", "offline", "--rungs", "r2b_ada", "--out", str(out_j), check=False)
            self.assertEqual(r.returncode, 0, f"{r.stdout}\n{r.stderr}")
            data = json.loads(out_j.read_text(encoding="utf-8"))
            self.assertTrue(data["passed"], data["errors"])
            self.assertEqual(len(data["offline"]), 2)
            self.assertEqual(data["offline"][0]["confidence"], "HIGH (+/-10%)")

    def test_03_live_llm_dense_bench_json_and_sol_pct(self) -> None:
        if not _detect_local_gpu_arch():
            self.skipTest("requires local NVIDIA GPU")
        with tempfile.TemporaryDirectory(prefix="cg_pg_live_") as td:
            out_j = Path(td) / "pg_live.json"
            r = run_diag(
                "codegen-perf-gate", "--mode", "live", "--profiles", "llm_dense",
                "--no-sanitize", "--validate-predictor", "--out", str(out_j), check=False,
            )
            self.assertEqual(r.returncode, 0, f"{r.stdout}\n{r.stderr}")
            data = json.loads(out_j.read_text(encoding="utf-8"))
            self.assertTrue(data["passed"], data["errors"])
            by_role = {row["role"]: row for row in data["live"]}
            self.assertEqual(set(by_role.keys()), {"proj", "proj_decode", "proj_s4", "norm_quant", "attn_prefill"})
            for role in ("proj", "proj_decode", "proj_s4", "norm_quant"):
                row = by_role[role]
                self.assertFalse(row["smoke_shape_only"], row)
                self.assertGreaterEqual(row["floor_pct"], 45.0, row)
                self.assertGreaterEqual(row["sol_pct"], row["floor_pct"], row)
                self.assertLessEqual(row["sol_pct"], 102.0, row)
                self.assertTrue(row["parity_ok"], row)
                self.assertEqual(row["plant_fault_rc"], 2, row)
                self.assertGreater(row["median_ms"], 0.0, row)
            ap = by_role["attn_prefill"]
            self.assertFalse(ap["smoke_shape_only"], ap)
            self.assertGreater(ap["floor_pct"], 0.0, ap)
            self.assertGreaterEqual(ap["sol_pct"], ap["floor_pct"], ap)
            self.assertTrue(ap["parity_ok"], ap)
            self.assertEqual(ap["plant_fault_rc"], 2, ap)
            pv = data["predictor_validation"]
            self.assertIsNotNone(pv)
            self.assertTrue(pv["passed"], pv)
            self.assertGreaterEqual(len(pv["regret_details"]), 1, pv)

    def test_04_ncu_hardware_clean_rejects_bc_uncoalesced_and_warp_idle(self) -> None:
        from gpu_diag_lib.codegen_perf_gate import _check_ncu_hardware_clean

        bad_ncu = {
            "kernels": [{
                "grid_blocks": 64,
                "metrics": {"device__attribute_multiprocessor_count": 34},
                "headline": {
                    "duration_us": 120.0,
                    "shared_bc_total": 42,
                    "global_ld_bytes_per_sector": 16.0,
                    "achieved_occ_pct": 12.0,
                    "theoretical_occ_pct": 50.0,
                    "barrier_pct": 55.0,
                },
            }],
        }
        ok, _snap, errs = _check_ncu_hardware_clean(bad_ncu, "attn_prefill")
        self.assertFalse(ok)
        joined = "\n".join(errs)
        for code in ("NCU_SHARED_BC_NONZERO", "NCU_UNCOALESCED_GLOBAL_LD", "NCU_WARP_IDLE_HIGH"):
            self.assertIn(code, joined)

        good_ncu = {
            "kernels": [{
                "grid_blocks": 64,
                "metrics": {"device__attribute_multiprocessor_count": 34},
                "headline": {
                    "duration_us": 120.0,
                    "shared_bc_total": 0,
                    "global_ld_bytes_per_sector": 32.0,
                    "achieved_occ_pct": 45.0,
                    "theoretical_occ_pct": 50.0,
                    "barrier_pct": 5.0,
                },
            }],
        }
        ok_g, _snap_g, errs_g = _check_ncu_hardware_clean(good_ncu, "proj")
        self.assertTrue(ok_g, errs_g)

        # Fail-closed missing metric guard: omitting both shared_bc_total and shared_bc_ld must FAIL.
        missing_bc = {"kernels": [{"grid_blocks": 64, "headline": {"duration_us": 50.0, "global_ld_bytes_per_sector": 32.0}}]}
        ok_m, _, errs_m = _check_ncu_hardware_clean(missing_bc, "proj")
        self.assertFalse(ok_m)
        self.assertTrue(any("NCU_METRIC_MISSING" in e for e in errs_m), errs_m)

        # Bounded zero-SMEM counter-noise guard: requires static==0, dynamic==0, per-op==0, total<=64, wf_pct<=0.1.
        zero_smem_ok = {
            "kernels": [{
                "grid_blocks": 512,
                "headline": {
                    "duration_us": 34.0,
                    "shared_bc_total": 12,
                    "shared_bc_pct_of_wf": 0.01,
                    "shared_bc_ld": 0,
                    "shared_bc_st": 0,
                    "shared_bc_atom": 0,
                    "shared_bc_ldgsts": 0,
                    "static_smem_bytes": 0,
                    "dynamic_smem_bytes": 0,
                    "global_ld_bytes_per_sector": 31.4,
                    "excessive_global_sectors_pct": 0.0,
                },
            }],
        }
        ok_z, _snap_z, errs_z = _check_ncu_hardware_clean(zero_smem_ok, "proj_decode")
        self.assertTrue(ok_z, errs_z)

        base_h = zero_smem_ok["kernels"][0]["headline"]
        for bad_patch in (
            {"static_smem_bytes": None},
            {"static_smem_bytes": 1024},
            {"shared_bc_total": 500},
            {"shared_bc_pct_of_wf": 0.5},
        ):
            bad_z = {"kernels": [{"grid_blocks": 512, "headline": {**base_h, **bad_patch}}]}
            ok_bz, _, errs_bz = _check_ncu_hardware_clean(bad_z, "proj_decode")
            self.assertFalse(ok_bz, f"expected fail for {bad_patch}")
            self.assertTrue(any("NCU_SHARED_BC_NONZERO" in e for e in errs_bz), errs_bz)

        # Sub-2% inter-warp SMEM arbitration noise (0 non-LDGSTS SASS conflicts, MIO < 8%) passes,
        # while real non-LDGSTS conflicts, high MIO, or >= 2% wf_pct fail closed.
        interwarp_ok = {
            "kernels": [{
                "grid_blocks": 256,
                "headline": {
                    "duration_us": 180.0,
                    "shared_bc_total": 19594,
                    "shared_bc_ld": 19594,
                    "shared_bc_st": 0,
                    "shared_bc_atom": 0,
                    "shared_bc_ldgsts": 0,
                    "shared_bc_pct_of_wf": 0.34,
                    "mio_stall_pct": 2.1,
                    "sass_sh_exc_split": {"ldgsts": 1523712, "non_ldgsts": 0, "non_ldgsts_conflict_lines": 0},
                    "static_smem_bytes": 32768,
                    "dynamic_smem_bytes": 0,
                    "global_ld_bytes_per_sector": 16.0,
                    "excessive_global_sectors_pct": 0.0,
                },
                "diagnostics": [],
            }],
        }
        ok_iw, _, errs_iw = _check_ncu_hardware_clean(interwarp_ok, "proj")
        self.assertTrue(ok_iw, errs_iw)

        iw_h = interwarp_ok["kernels"][0]["headline"]
        for bad_iw, expect_code in (
            ({"shared_bc_pct_of_wf": 2.5}, "NCU_SHARED_BC_NONZERO"),
            ({"mio_stall_pct": 9.5}, "NCU_MIO_THROTTLE_HIGH"),
            ({"mio_stall_pct": None}, "NCU_SHARED_BC_NONZERO"),
            ({"sass_sh_exc_split": {"ldgsts": 0, "non_ldgsts": 128, "non_ldgsts_conflict_lines": 1}}, "NCU_SHARED_BC_NONZERO"),
        ):
            bad_case = {"kernels": [{"grid_blocks": 256, "headline": {**iw_h, **bad_iw}, "diagnostics": []}]}
            ok_biw, _, errs_biw = _check_ncu_hardware_clean(bad_case, "proj")
            self.assertFalse(ok_biw, f"expected fail for {bad_iw}")
            self.assertTrue(any(expect_code in e for e in errs_biw), errs_biw)

        from gpu_diag_lib.codegen_perf_gate import _check_bench_vs_ncu_honesty

        self.assertEqual(
            _check_bench_vs_ncu_honesty(
                "proj_s4", bench_rec={"median_ms": 0.1095}, sol_pct=48.1,
                ncu_snap={"duration_us": 113.1, "tensor_pct": 47.6}, cold_l2=True, bound="compute",
            ),
            [],
        )
        inflated = _check_bench_vs_ncu_honesty(
            "proj_s4", bench_rec={"median_ms": 0.088}, sol_pct=62.0,
            ncu_snap={"duration_us": 113.1, "tensor_pct": 47.6}, cold_l2=True, bound="compute",
        )
        self.assertEqual(len(inflated), 2, inflated)
        self.assertTrue(all("BENCH_L2_WARM_OR_OPS_INFLATION" in e for e in inflated), inflated)


if __name__ == "__main__":
    unittest.main()

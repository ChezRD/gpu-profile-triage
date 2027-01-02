"""Offline SASS hot-loop roofline audit and `OFFLINE_ROOFLINE_FLOOR` gate tests."""
from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SKILL_DIR = Path(__file__).resolve().parents[3]
SCRIPTS_DIR = SKILL_DIR / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from gpu_diag_lib.codegen_offline_roofline import (  # noqa: E402
    _count_sass_ops,
    analyze_cubin_hot_loop,
    check_offline_roofline_floor,
    compute_offline_roofline_score,
    validate_predictor_against_live,
)
from gpu_diag_lib.codegen_regime_basis import score_offline_candidate  # noqa: E402
from gpu_diag_lib.ptxas_tool import nvcc_arch_flags  # noqa: E402

from scripts.tests.fixtures import write_fixture  # noqa: E402
from scripts.tests.helpers import _detect_local_gpu_arch  # noqa: E402


class OfflineRooflineGateTests(unittest.TestCase):
    """Live `nvdisasm -bbcfg` hot-loop audit and predictor calibration gate tests."""

    def test_01_live_bbcfg_clean_pass_and_degraded_fail(self) -> None:
        gpu_arch = _detect_local_gpu_arch() or "sm_89"
        if not shutil.which("nvcc") or not shutil.which("nvdisasm"):
            self.skipTest("requires host nvcc and nvdisasm")
        with tempfile.TemporaryDirectory(prefix="gd_off_rl_") as td:
            td_p = Path(td)
            clean_cu = write_fixture(td_p, "codegen/offline_roofline/clean_vec.cu", "clean.cu")
            bad_cu = write_fixture(td_p, "codegen/offline_roofline/bad_loop.cu", "bad.cu")
            clean_cb = td_p / "clean.cubin"
            bad_cb = td_p / "bad.cubin"
            for src, dst in ((clean_cu, clean_cb), (bad_cu, bad_cb)):
                r = subprocess.run(
                    ["nvcc", "-O3", "-cubin", *nvcc_arch_flags(gpu_arch), str(src), "-o", str(dst)],
                    text=True, capture_output=True, check=False,
                )
                self.assertEqual(r.returncode, 0, r.stderr)

            cm = analyze_cubin_hot_loop(clean_cb, kernel_re="k_clean_vec")
            self.assertEqual(len(cm), 1)
            ch = next(iter(cm.values()))
            self.assertTrue(ch["has_hot_loop"])
            self.assertGreater(ch["mem_vec_ops"], 0)
            ok_c, fails_c = check_offline_roofline_floor(
                rung="r2b_ada", kernel_class="gemv", hot_metrics=ch, pure_int=True,
            )
            self.assertTrue(ok_c, fails_c)
            ok_cliff, fails_cliff = check_offline_roofline_floor(
                rung="r2b_ada", kernel_class="gemv", hot_metrics=ch,
                occ_cliff="actual_ctas=1 < target_min_ctas=2 at regs=168/256t", pure_int=True,
            )
            self.assertFalse(ok_cliff)
            self.assertTrue(any("occupancy cliff" in f for f in fails_cliff), fails_cliff)
            sc_c = compute_offline_roofline_score(
                rung="r2b_ada", kernel_class="gemv", hot_metrics=ch, occ_pct=50.0,
            )
            self.assertEqual(sc_c["confidence"], "HIGH (+/-10%)")
            self.assertGreater(sc_c["est_sol_pct"], 10.0)

            bm = analyze_cubin_hot_loop(bad_cb, kernel_re="k_bad_loop")
            self.assertEqual(len(bm), 1)
            bh = next(iter(bm.values()))
            self.assertTrue(bh["has_hot_loop"])
            self.assertGreater(bh["byte_wide_ops"] + bh["scalar_i2f_f2i_ops"], 0)
            ok_b, fails_b = check_offline_roofline_floor(
                rung="r2b_ada", kernel_class="gemv", hot_metrics=bh, pure_int=True,
            )
            self.assertFalse(ok_b)
            self.assertTrue(any("OFFLINE_ROOFLINE_FLOOR" in f for f in fails_b), fails_b)

            # Verify score_offline_candidate ranks clean strictly above degraded.
            r_clean = score_offline_candidate(cand={}, ptx_row={}, sass_metrics={}, faial_ok=True, hot_loop_metrics=ch)
            r_bad = score_offline_candidate(cand={}, ptx_row={}, sass_metrics={}, faial_ok=True, hot_loop_metrics=bh)
            self.assertGreater(r_clean, r_bad)

    def test_02_predictor_calibration_and_confidence_tags(self) -> None:
        good_recs = [
            {"group": "imma_4k", "symbol": "v0", "est_sol_pct": 68.0, "actual_sol_pct": 72.0},
            {"group": "imma_4k", "symbol": "v1", "est_sol_pct": 52.0, "actual_sol_pct": 55.0},
            {"group": "gemv_4k", "symbol": "g0", "est_sol_pct": 78.0, "actual_sol_pct": 81.0},
        ]
        res_ok = validate_predictor_against_live(good_recs, require_ranking=True)
        self.assertTrue(res_ok["passed"], res_ok)
        self.assertEqual(len(res_ok["regret_details"]), 1)

        single_only = [
            {"group": "imma_4k", "symbol": "v0", "est_sol_pct": 68.0, "actual_sol_pct": 70.0},
            {"group": "gemv_4k", "symbol": "g0", "est_sol_pct": 78.0, "actual_sol_pct": 80.0},
        ]
        res_no_rank = validate_predictor_against_live(single_only, require_ranking=True)
        self.assertFalse(res_no_rank["passed"])
        self.assertTrue(any("no multi-variant group" in e for e in res_no_rank["errors"]), res_no_rank)

        bad_recs = [
            {"group": "imma_4k", "symbol": "v0", "est_sol_pct": 90.0, "actual_sol_pct": 40.0},
            {"group": "imma_4k", "symbol": "v1", "est_sol_pct": 45.0, "actual_sol_pct": 75.0},
        ]
        res_bad = validate_predictor_against_live(bad_recs)
        self.assertFalse(res_bad["passed"])
        self.assertTrue(any("PREDICTOR_MISCALIBRATED" in e for e in res_bad["errors"]), res_bad)

        sc_hop = compute_offline_roofline_score(rung="r3_hopper", kernel_class="wgmma", hot_metrics={"tc_ops_share": 0.2, "uses_async_load": True})
        sc_leg = compute_offline_roofline_score(rung="r0_dp4a", kernel_class="gemv", hot_metrics={"mem_vec_share": 0.2})
        self.assertEqual(sc_hop["confidence"], "BOUNDED_PARETO")
        self.assertEqual(sc_leg["confidence"], "MEDIUM (+/-15-20%)")
        # dp4a compute class must score via IDP.4A pipe (not memory fallback), and sm_120a throttled dp4a gemv scores below Ada.
        sc_dp = compute_offline_roofline_score(rung="r0_dp4a", kernel_class="dp4a", hot_metrics={"dp4a_ops": 16, "hot_insts": 42, "tc_blk_int_ops": 10, "tc_blk_lsu_ops": 4}, occ_pct=75.0)
        self.assertLess(sc_dp["est_sol_pct"], 80.0)
        ok_dp_bad, _ = check_offline_roofline_floor(rung="r0_dp4a", kernel_class="dp4a", hot_metrics={"dp4a_ops": 0})
        self.assertFalse(ok_dp_bad)
        sc_ada_g = compute_offline_roofline_score(rung="r2b_ada", kernel_class="gemv", hot_metrics={"mem_vec_share": 0.023, "dp4a_ops": 16, "icache_insts": 249}, occ_pct=83.3)
        sc_bw_g = compute_offline_roofline_score(rung="r5_bw_rtx", kernel_class="gemv", hot_metrics={"mem_vec_share": 0.023, "dp4a_ops": 16, "icache_insts": 249}, occ_pct=83.3)
        self.assertGreater(sc_ada_g["est_sol_pct"], sc_bw_g["est_sol_pct"])

        # Empty instruction list must not raise UnboundLocalError, and WGMMA/UTCIMMA SMEM wf must count inside the loop.
        empty_c = _count_sass_ops([])
        self.assertEqual(empty_c["total"], 0)
        self.assertEqual(empty_c["lsu_smem_wf"], 0.0)
        wg_c = _count_sass_ops(["WGMMA.64x64x32.S8 R0, desc[UR4], desc[UR6]", "NOP"])
        self.assertEqual(wg_c["tc_ops"], 1)
        self.assertGreater(wg_c["lsu_smem_wf"], 0.0)


if __name__ == "__main__":
    unittest.main()

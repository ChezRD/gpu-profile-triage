"""Dynamic GPU ceiling calibration and unified `BENCH_JSON` / `SOL%` tests."""
from __future__ import annotations

import shutil
import sys
import tempfile
import unittest
from pathlib import Path

SKILL_DIR = Path(__file__).resolve().parents[3]
SCRIPTS_DIR = SKILL_DIR / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from gpu_diag_lib.codegen_hw_calibrate import (  # noqa: E402
    compute_sol_pct,
    measure_or_load_hw_ceilings,
    parse_bench_json_lines,
)

from scripts.tests.helpers import _detect_local_gpu_arch  # noqa: E402


class HwCalibrateAndBenchJsonTests(unittest.TestCase):
    """Verify live `hw_calibrate.cu` ceiling cache and `BENCH_JSON` `SOL%` calculation."""

    def test_01_live_hw_calibrate_and_cache_reuse(self) -> None:
        if not _detect_local_gpu_arch() or not shutil.which("nvcc"):
            self.skipTest("requires live NVIDIA GPU and nvcc")
        with tempfile.TemporaryDirectory(prefix="gd_cal_t_") as td:
            cp = Path(td) / "hw_ceilings.json"
            r1 = measure_or_load_hw_ceilings(device_id=0, force=True, cache_path=cp)
            self.assertGreater(r1["peak_dram_gbs"], 50.0)
            self.assertGreater(r1["peak_dram_read_gbs"], 50.0)
            self.assertGreater(r1["peak_dram_copy_gbs"], 50.0)
            self.assertGreaterEqual(r1["peak_dram_gbs"], r1["peak_dram_read_gbs"])
            self.assertGreater(r1["peak_fp32_tflops"], 1.0)
            if r1["sm_num"] >= 80:
                self.assertGreater(r1["peak_imma_s8_tops"], 20.0)
            self.assertTrue(cp.is_file())
            r2 = measure_or_load_hw_ceilings(device_id=0, force=False, cache_path=cp)
            self.assertEqual(r1["cache_key"], r2["cache_key"])
            self.assertEqual(r1["peak_dram_gbs"], r2["peak_dram_gbs"])

    def test_02_bench_json_parse_and_sol_pct(self) -> None:
        ceilings = {
            "peak_dram_gbs": 250.0,
            "peak_imma_s8_tops": 160.0,
            "peak_imma_s4_tops": 320.0,
            "peak_fp8_tops": 170.0,
            "peak_fp32_tflops": 20.0,
        }
        raw = (
            "PARITY: PASS rel=1e-4\n"
            'BENCH_JSON: {"op":"gemv","quant":"q4_0","shape":"nk","median_ms":0.25,'
            '"bytes_moved":50000000,"ops_count":0,"achieved_gbs":200.0,"achieved_tops":0.0,'
            '"bound":"memory","parity_ok":true,"max_rel_err":0.0001}\n'
            'BENCH_JSON: {"op":"imma_s4","quant":"w4a4_keeper","shape":"mnk","median_ms":0.5,'
            '"bytes_moved":0,"ops_count":128000000000,"achieved_gbs":0.0,"achieved_tops":256.0,'
            '"bound":"compute","parity_ok":true,"max_rel_err":0.001}\n'
        )
        recs = parse_bench_json_lines(raw)
        self.assertEqual(len(recs), 2)
        self.assertAlmostEqual(compute_sol_pct(recs[0], ceilings), 80.0, places=2)
        self.assertAlmostEqual(compute_sol_pct(recs[1], ceilings), 80.0, places=2)
        fp32_vis = {"op": "vision", "quant": "patch_embed_conv", "bound": "compute", "achieved_tops": 10.0}
        self.assertAlmostEqual(compute_sol_pct(fp32_vis, ceilings), 50.0, places=2)


if __name__ == "__main__":
    unittest.main()

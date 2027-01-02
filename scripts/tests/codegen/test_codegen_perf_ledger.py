"""Tests for `codegen_perf_ledger.py` (baseline save/compare, fail-closed PERF_REGRESSION, mirrored AB/BA)."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

SKILL_DIR = Path(__file__).resolve().parents[3]
SCRIPTS_DIR = SKILL_DIR / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from gpu_diag_lib.codegen_perf_ledger import (  # noqa: E402
    compare_perf_baseline,
    record_perf_ledger_event,
    run_mirrored_ab_pair,
    save_perf_baseline,
)


def _sample_report() -> dict:
    return {
        "mode": "all",
        "passed": True,
        "error_count": 0,
        "ceilings": {"sm_num": 89, "clock_mhz": 2535, "peak_dram_gbs": 252.79},
        "offline": [{
            "rung": "r2b_ada", "sm": "sm_89", "role": "proj_compute", "op": "imma", "quant": "int8",
            "regs": 68, "stack_bytes": 0, "tc_ops_share": 0.11, "mem_vec_share": 0.164,
            "icache_insts": 489, "est_sol_pct": 34.7, "confidence": "HIGH (+/-10%)",
        }],
        "live": [{
            "profile": "llm_dense", "role": "proj_s4", "op": "imma_s4", "quant": "w4a4_keeper",
            "bound": "compute", "median_ms": 0.092, "achieved_gbs": 0.0, "achieved_tops": 186.0,
            "sol_pct": 57.0, "ncu": {"shared_bc_total": 0, "global_ld_bytes_per_sector": 16.0, "excessive_global_sectors_pct": 0.0},
        }],
    }


class CodegenPerfLedgerTests(unittest.TestCase):
    def test_01_baseline_roundtrip_and_fail_closed_regressions(self) -> None:
        with tempfile.TemporaryDirectory(prefix="cg_pl_") as td:
            bp = Path(td) / "bench_baseline_sm_89.json"
            lp = Path(td) / "hyp_ledger.jsonl"
            base_rep = _sample_report()
            save_perf_baseline(bp, base_rep)
            self.assertTrue(bp.is_file())

            ok = compare_perf_baseline(bp, base_rep, max_regress_pct=3.0)
            self.assertTrue(ok["passed"], ok)
            self.assertEqual(ok["checked_offline"], 1)
            self.assertEqual(ok["checked_live"], 1)

            bad = _sample_report()
            bad["offline"][0]["tc_ops_share"] = 0.08
            bad["offline"][0]["stack_bytes"] = 16
            bad["offline"][0]["est_sol_pct"] = 28.0
            bad["offline"][0]["icache_insts"] = 4100
            bad["live"][0]["median_ms"] = 0.100
            bad["live"][0]["sol_pct"] = 50.0
            bad["live"][0]["ncu"]["shared_bc_total"] = 12
            cmp_bad = compare_perf_baseline(bp, bad, max_regress_pct=3.0)
            self.assertFalse(cmp_bad["passed"])
            joined = "\n".join(cmp_bad["regressions"])
            self.assertIn("median_ms regressed", joined)
            self.assertIn("sol_pct dropped", joined)
            self.assertIn("shared_bc_total grew", joined)
            self.assertIn("tc_ops_share dropped", joined)
            self.assertIn("stack_bytes grew", joined)
            self.assertIn("est_sol_pct dropped", joined)
            self.assertIn("icache_insts=4100 > 4000", joined)

            empty_cmp = compare_perf_baseline(bp, {"offline": [], "live": []}, max_regress_pct=3.0)
            self.assertFalse(empty_cmp["passed"])
            self.assertTrue(any("0 matching offline/live entries" in r for r in empty_cmp["regressions"]), empty_cmp)

            ev = record_perf_ledger_event(lp, run_id="pg_reg_test", report=bad, comparison=cmp_bad)
            self.assertEqual(ev["entry"]["verdict"], "LOSE")
            self.assertTrue(lp.is_file())

            # Smoke-only rows must not cause false timing regressions while production rows still enforce them.
            smoke_rep = _sample_report()
            smoke_rep["live"].append({
                "profile": "vlm", "role": "tiny_smoke", "op": "vision", "quant": "smoke",
                "bound": "memory", "smoke_shape_only": True, "median_ms": 0.004, "achieved_gbs": 2.0,
                "achieved_tops": 0.0, "sol_pct": 0.8, "ncu": {"shared_bc_total": 0},
            })
            bp_smoke = Path(td) / "bench_baseline_smoke.json"
            save_perf_baseline(bp_smoke, smoke_rep)
            smoke_jitter = _sample_report()
            smoke_jitter["live"].append({
                "profile": "vlm", "role": "tiny_smoke", "op": "vision", "quant": "smoke",
                "bound": "memory", "smoke_shape_only": True, "median_ms": 0.006, "achieved_gbs": 1.3,
                "achieved_tops": 0.0, "sol_pct": 0.5, "ncu": {"shared_bc_total": 0},
            })
            cmp_smoke = compare_perf_baseline(bp_smoke, smoke_jitter, max_regress_pct=3.0)
            self.assertTrue(cmp_smoke["passed"], cmp_smoke)
            self.assertEqual(cmp_smoke["checked_live"], 1)

    def test_02_mirrored_ab_pair(self) -> None:
        py = sys.executable
        base_cmd = [py, "-c", 'print(\'BENCH_JSON: {"median_ms": 1.0}\')']
        cand_cmd = [py, "-c", 'print(\'BENCH_JSON: {"median_ms": 0.95}\')']
        res = run_mirrored_ab_pair(base_cmd, cand_cmd, rounds=2)
        self.assertAlmostEqual(res["base_median_ms"], 1.0, places=4)
        self.assertAlmostEqual(res["cand_median_ms"], 0.95, places=4)
        self.assertAlmostEqual(res["delta_pct"], -5.0, places=1)


if __name__ == "__main__":
    unittest.main()

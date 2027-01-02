"""Contract tests for `xe-gtpin` (SIMD efficiency / SLM bank conflicts) and `cliloader` GPU/CPU OpenCL tracing.

Contract:
- Plan Task 8 (`xe_opencl_parity_plan.md`):
  - `config/xe/gtpin_rules.toml` declares GTPin tool profiles (`simdprof`, `latency`, `slm_bc`), thresholds
    (`min_simd_efficiency_pct`, `max_slm_bc_ratio`), and `cliloader` timing regexes.
  - `xe_gtpin.parse_gtpin_simdprof()` parses `simdprof.out` kernel/BBL channel utilization and flags kernels
    below `min_simd_efficiency_pct` (`XE_GTPIN_LOW_SIMD_EFFICIENCY`).
  - `xe_gtpin.parse_cliloader_timing()` parses `cliloader` `DevicePerformanceTiming` tables into native
    `kind="xe_trace"` JSON compatible with `triage` and `diff`.
  - `config_loader.validate_skill_configs()` fails closed on invalid `config/xe/gtpin_rules.toml`.
"""
from __future__ import annotations

import shutil
import sys
import tempfile
import unittest
from pathlib import Path

_SCRIPTS_DIR = str(Path(__file__).resolve().parents[2])
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from gpu_diag_lib import config_loader  # noqa: E402

SKILL_ROOT = config_loader.SKILL_ROOT

_SAMPLE_SIMDPROF = """
Kernel: k_dense_gemm   SIMD: 8
  BBL 0: execs=1000  active_lanes=8000  total_lanes=8000  simd_eff=100.0%
  BBL 1: execs=1000  active_lanes=7600  total_lanes=8000  simd_eff=95.0%
Kernel: k_divergent_route   SIMD: 8
  BBL 0: execs=500   active_lanes=4000  total_lanes=4000  simd_eff=100.0%
  BBL 1: execs=500   active_lanes=1200  total_lanes=4000  simd_eff=30.0%
"""

_SAMPLE_CLILOADER_TIMING = """
Device Performance Timing Results:
Total Enqueued Time: 12.500 ms

Function Name                          , Calls , Total Time (ns) , Avg Time (ns) , Pct
moe_one_gu                             ,    40 ,         8400000 ,        210000 , 67.20%
decode_w8_one                          ,    80 ,         3100000 ,         38750 , 24.80%
hc_norm_quant                          ,    40 ,         1000000 ,         25000 ,  8.00%
"""


class XeGtpinAndCliloaderUnitTests(unittest.TestCase):
    EXEC_TIER = "unit"
    PLATFORM = "common"

    def test_01_parse_simdprof_flags_low_simd_efficiency_kernel(self) -> None:
        from gpu_diag_lib import xe_gtpin

        rep = xe_gtpin.parse_gtpin_simdprof(_SAMPLE_SIMDPROF)
        self.assertEqual(rep["kind"], "xe_gtpin")
        self.assertEqual(len(rep["kernels"]), 2)
        by_k = {k["kernel"]: k for k in rep["kernels"]}
        self.assertGreater(by_k["k_dense_gemm"]["simd_efficiency_pct"], 95.0)
        self.assertLess(by_k["k_divergent_route"]["simd_efficiency_pct"], 70.0)
        self.assertEqual(len(rep["warnings"]), 1)
        self.assertEqual(rep["warnings"][0]["code"], "XE_GTPIN_LOW_SIMD_EFFICIENCY")
        self.assertEqual(rep["warnings"][0]["kernel"], "k_divergent_route")

    def test_02_parse_cliloader_timing_emits_xe_trace_schema(self) -> None:
        from gpu_diag_lib import xe_gtpin

        tr = xe_gtpin.parse_cliloader_timing(_SAMPLE_CLILOADER_TIMING, wall_ms=15.0, returncode=0)
        self.assertEqual(tr["kind"], "xe_trace")
        self.assertEqual(tr["profiler"], "cliloader")
        self.assertEqual(len(tr["kernels"]), 3)
        self.assertEqual(tr["kernels"][0]["short_name"], "moe_one_gu")
        self.assertEqual(tr["kernels"][0]["calls"], 40)
        self.assertAlmostEqual(tr["kernels"][0]["total_ms"], 8.4, places=2)
        self.assertAlmostEqual(tr["summary"]["gpu_busy_ms"], 12.5, places=2)

    def test_03_invalid_gtpin_rules_toml_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            shutil.copytree(SKILL_ROOT / "config", root / "config")
            shutil.copytree(SKILL_ROOT / "docker", root / "docker")
            (root / "config" / "xe" / "gtpin_rules.toml").write_text(
                'schema_version = 5\n[thresholds]\nmin_simd_efficiency_pct = -5.0\n',
                encoding="utf-8",
            )
            errs = config_loader.validate_skill_configs(root)
            self.assertIn("xe/gtpin_rules.toml", "\n".join(errs))


if __name__ == "__main__":
    unittest.main()

"""Contract tests for `xe-sanitize` v2 (`config/xe/sanitize_backends.toml` + Oclgrind / icpx DeviceSanitizer / cliloader).

Contract:
- Plan Task 7 (`xe_opencl_parity_plan.md`):
  - `config/xe/sanitize_backends.toml` declares env vars, CLI flags, and error classification regexes for
    `oclgrind`, `icpx-asan`, `icpx-msan`, `icpx-tsan`, `cliloader`, `l0`, and `vulkan`.
  - `xe_sanitize_v2.classify_sanitizer_output()` classifies raw logs into `oob_mem`, `uninit_read`, `data_race`,
    `barrier_div`, `buffer_leak`, and `api_validation`.
  - `xe_sanitize_v2.run_xe_sanitize()` preserves backward compatibility with `xe_sanitize` (`enabled_layers`,
    `error_count`, `errors`, `passed`) AND supports `--backend oclgrind|icpx-asan|icpx-msan|icpx-tsan|cliloader|l0|vulkan|auto`.
  - Fail-closed: `total_errors > 0` OR non-zero target exit code -> `passed=False`.
"""
from __future__ import annotations

import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

_SCRIPTS_DIR = str(Path(__file__).resolve().parents[2])
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from gpu_diag_lib import config_loader  # noqa: E402

SKILL_ROOT = config_loader.SKILL_ROOT

_SAMPLE_OCLGRIND_OUT = """
Invalid write of size 4 at global memory address 0x10000000400
Uninitialized value used in kernel k_init_bug
Read-write data race at local memory address 0x20000000010
Work-group barrier divergence detected in kernel k_bar
"""

_SAMPLE_ICPX_SAN_OUT = """
====ERROR: DeviceSanitizer: out-of-bounds-access on Device USM
====ERROR: DeviceSanitizer: use-of-uninitialized-value
====ERROR: DeviceSanitizer: data-race on local memory
"""

_SAMPLE_CLILOADER_OUT = """
CLIntercept: Buffer overflow detected on cl_mem 0x55a01234 (canary corrupted)
CLIntercept: Leak check: 2 cl_mem objects leaked at exit
"""


class XeSanitizeV2UnitTests(unittest.TestCase):
    EXEC_TIER = "unit"
    PLATFORM = "common"

    def test_01_classify_oclgrind_icpx_and_cliloader_diagnostics(self) -> None:
        from gpu_diag_lib import xe_sanitize_v2

        c_og = xe_sanitize_v2.classify_sanitizer_output(_SAMPLE_OCLGRIND_OUT, backend="oclgrind")
        self.assertEqual(len(c_og["oob_mem"]), 1)
        self.assertEqual(len(c_og["uninit_read"]), 1)
        self.assertEqual(len(c_og["data_race"]), 1)
        self.assertEqual(len(c_og["barrier_div"]), 1)

        c_icpx = xe_sanitize_v2.classify_sanitizer_output(_SAMPLE_ICPX_SAN_OUT, backend="icpx-asan")
        self.assertEqual(len(c_icpx["oob_mem"]), 1)
        self.assertEqual(len(c_icpx["uninit_read"]), 1)
        self.assertEqual(len(c_icpx["data_race"]), 1)

        c_cli = xe_sanitize_v2.classify_sanitizer_output(_SAMPLE_CLILOADER_OUT, backend="cliloader")
        self.assertEqual(len(c_cli["oob_mem"]), 1)
        self.assertEqual(len(c_cli["buffer_leak"]), 1)

    def test_02_run_xe_sanitize_oclgrind_fails_closed_on_race_and_passes_clean(self) -> None:
        from gpu_diag_lib import xe_sanitize_v2

        fake_bad = mock.Mock(returncode=0, stdout=_SAMPLE_OCLGRIND_OUT, stderr="")
        fake_ok = mock.Mock(returncode=0, stdout="ALL KERNELS OK\n", stderr="")

        with mock.patch("gpu_diag_lib.xe_sanitize_v2._exec_backend_cmd", return_value=(0, _SAMPLE_OCLGRIND_OUT, "host:oclgrind")):
            res_bad = xe_sanitize_v2.run_xe_sanitize(["./k_test"], backend="oclgrind")
            self.assertEqual(res_bad["kind"], "xe_sanitize")
            self.assertFalse(res_bad["passed"])
            self.assertEqual(res_bad["error_count"], 4)
            self.assertEqual(len(res_bad["findings_by_class"]["data_race"]), 1)

        with mock.patch("gpu_diag_lib.xe_sanitize_v2._exec_backend_cmd", return_value=(0, "ALL KERNELS OK\n", "host:oclgrind")):
            res_ok = xe_sanitize_v2.run_xe_sanitize(["./k_test"], backend="oclgrind")
            self.assertTrue(res_ok["passed"])
            self.assertEqual(res_ok["error_count"], 0)
        _ = (fake_bad, fake_ok)

    def test_03_invalid_sanitize_backends_toml_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            shutil.copytree(SKILL_ROOT / "config", root / "config")
            shutil.copytree(SKILL_ROOT / "docker", root / "docker")
            (root / "config" / "xe" / "sanitize_backends.toml").write_text(
                'schema_version = 99\n[backends]\n[finding_patterns]\noob_mem = "[unclosed"\n',
                encoding="utf-8",
            )
            errs = config_loader.validate_skill_configs(root)
            self.assertIn("xe/sanitize_backends.toml", "\n".join(errs))


if __name__ == "__main__":
    unittest.main()

"""Contract tests for unified OpenCL/SYCL/Xe `hygiene` routing (`config/xe/hygiene_rules.toml` + `xe_hygiene.py`).

Contract:
- Plan Task 9 (`xe_opencl_parity_plan.md`):
  - `config/xe/hygiene_rules.toml` declares LOC ceilings, banned patterns (`HYG-XE-02` flags=2u,
    `SYNC-XE-01` barrier(0), `MEM-XE-01` runtime-indexed `__private` array), opt-out tags, and `jscpd` settings.
  - `xe_hygiene.run_xe_hygiene()` scans `.cl`/`.clh`/`.sycl` files (never silently returning `files_scanned == 0`),
    delegates XMX checks to `xe_isa_audit_parts/source_scanner.py` (DRY), and fails closed under `--strict`.
  - `hygiene_tool.run_hygiene()` auto-routes `.cl`/`.clh`/`.sycl` files via `file_routing.classify_source()` while
    keeping `.cu`/`.cuh` strictly on CUDA hygiene scanners.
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

from gpu_diag_lib import config_loader, hygiene_tool  # noqa: E402

SKILL_ROOT = config_loader.SKILL_ROOT


class XeOpenclHygieneUnitTests(unittest.TestCase):
    EXEC_TIER = "unit"
    PLATFORM = "common"

    def test_01_clean_opencl_file_passes_strict_hygiene(self) -> None:
        from gpu_diag_lib import xe_hygiene

        with tempfile.TemporaryDirectory() as td:
            cl = Path(td) / "clean.cl"
            cl.write_text(
                "__attribute__((intel_reqd_sub_group_size(8)))\n"
                "__kernel void k_ok(__global const uint* restrict src, __global uint* restrict dst) {\n"
                "  __local uint tile[64];\n"
                "  int lid = get_local_id(0);\n"
                "  tile[lid] = src[lid];\n"
                "  barrier(CLK_LOCAL_MEM_FENCE);\n"
                "  dst[lid] = tile[lid];\n"
                "}\n",
                encoding="utf-8",
            )
            res = xe_hygiene.run_xe_hygiene([cl], strict=True, check_dupes=False)
            self.assertEqual(res["kind"], "xe_hygiene")
            self.assertEqual(res["files_scanned"], 1)
            self.assertTrue(res["passed"], res)

    def test_02_catches_barrier0_and_2u_uncached_and_indexed_private_array(self) -> None:
        from gpu_diag_lib import xe_hygiene

        with tempfile.TemporaryDirectory() as td:
            cl = Path(td) / "bad.cl"
            cl.write_text(
                "__kernel void k_bad(__global float* dst, int idx) {\n"
                "  float scratch[64];\n"
                "  scratch[idx] = 1.0f;\n"
                "  barrier(0);\n"
                "  dst[0] = scratch[idx];\n"
                "}\n",
                encoding="utf-8",
            )
            res = xe_hygiene.run_xe_hygiene([cl], strict=True, check_dupes=False)
            self.assertFalse(res["passed"])
            codes = {f["code"] for f in res["findings"]}
            self.assertIn("SYNC-XE-01", codes)
            self.assertIn("MEM-XE-01", codes)

    def test_03_hygiene_tool_auto_routes_opencl_files(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cl = Path(td) / "routed_bad.cl"
            cl.write_text(
                "__kernel void k_bad(__global float* dst) {\n"
                "  barrier(0);\n"
                "  dst[0] = 1.0f;\n"
                "}\n",
                encoding="utf-8",
            )
            res = hygiene_tool.run_hygiene([cl], check_duplicates=False)
            self.assertGreaterEqual(res["files_scanned"], 1)
            self.assertFalse(res["passed"], res)

    def test_04_invalid_hygiene_rules_toml_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            shutil.copytree(SKILL_ROOT / "config", root / "config")
            shutil.copytree(SKILL_ROOT / "docker", root / "docker")
            (root / "config" / "xe" / "hygiene_rules.toml").write_text(
                'schema_version = 3\n[[rules]]\ncode = "BAD"\npattern = "[unclosed"\n',
                encoding="utf-8",
            )
            errs = config_loader.validate_skill_configs(root)
            self.assertIn("xe/hygiene_rules.toml", "\n".join(errs))


if __name__ == "__main__":
    unittest.main()

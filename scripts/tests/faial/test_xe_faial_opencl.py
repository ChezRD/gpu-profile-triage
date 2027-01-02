"""Contract tests for `xe-faial`: formal OpenCL DRF, SLM bank-conflict, global UA, and barrier-divergence proofs.

Contract:
- Plan Task 3 (`xe_opencl_parity_plan.md`):
  - `config/xe/faial_opencl.toml` holds all arch profiles (`xe1` warp=8/banks=16, `xe2`/`xe3` warp=16/banks=16,
    `intel_cpu` warp=16/banks=0 UA-only), preprocessing rules, and thresholds. Zero hardcoded arch constants in Python.
  - `xe_faial.run_xe_faial()` translates OpenCL `.cl` kernels via `docker/faial_shims/gpu_triage_opencl_shims.h`
    and invokes `faial-drf`, `faial-cost` (with `--warp-size` and `--bank-count`), and `faial-sync`.
  - Clean `.cl` -> `passed=True`, `cost_warning_count == 0`.
  - Missing local barrier -> `passed=False` (DRF race).
  - 16-bank Xe1 SLM conflict (`smem[lid * 16]`) -> `cost_warning_count > 0`; padded (`smem[lid * 17]`) -> `0`.
  - Uncoalesced stride-64 global access -> `cost_warning_count > 0` (UA overfetch).
  - Divergent barrier (`if (lid < 4) barrier(...)`) -> `passed=False` (`sync` divergence).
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


class XeFaialUnitTests(unittest.TestCase):
    EXEC_TIER = "unit"
    PLATFORM = "common"

    def test_01_resolve_arch_profiles_from_toml(self) -> None:
        from gpu_diag_lib import xe_faial

        p_xe1 = xe_faial.resolve_xe_faial_profile("acm-g10")
        self.assertEqual((p_xe1.warp_size, p_xe1.bank_count), (8, 16))
        self.assertIn("bc", p_xe1.default_modes)

        p_xe2 = xe_faial.resolve_xe_faial_profile("bmg-g21")
        self.assertEqual((p_xe2.warp_size, p_xe2.bank_count), (16, 16))

        p_cpu = xe_faial.resolve_xe_faial_profile("avx512")
        self.assertEqual(p_cpu.bank_count, 0)
        self.assertNotIn("bc", p_cpu.default_modes)
        self.assertIn("ua", p_cpu.default_modes)

        with self.assertRaises(ValueError):
            xe_faial.resolve_xe_faial_profile("unknown_gpu_999")

    def test_02_preprocess_opencl_extracts_sg_and_rewrites_local_and_pragmas(self) -> None:
        from gpu_diag_lib import xe_faial

        cl_src = (
            "#pragma OPENCL EXTENSION cl_intel_split_work_group_barrier : enable\n"
            "__attribute__((intel_reqd_sub_group_size(8)))\n"
            "__attribute__((reqd_work_group_size(128, 1, 1)))\n"
            "__kernel void k_demo(__global const uint* restrict src, __global uint* restrict dst) {\n"
            "  __local uint tile[128];\n"
            "  int lid = get_local_id(0);\n"
            "  tile[lid] = src[lid];\n"
            "  barrier(CLK_LOCAL_MEM_FENCE);\n"
            "  dst[lid] = tile[lid];\n"
            "}\n"
        )
        translated, meta = xe_faial.preprocess_opencl_for_faial(cl_src)
        self.assertEqual(meta["reqd_sub_group_size"], 8)
        self.assertNotIn("#pragma OPENCL EXTENSION", translated)
        self.assertNotIn("intel_reqd_sub_group_size", translated)
        self.assertIn("__shared__ uint tile[128];", translated)

    def test_03_invalid_faial_opencl_toml_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            shutil.copytree(SKILL_ROOT / "config", root / "config")
            shutil.copytree(SKILL_ROOT / "docker", root / "docker")
            cfg_p = root / "config" / "xe" / "faial_opencl.toml"
            cfg_p.write_text('schema_version = 99\n[arch_profiles]\n', encoding="utf-8")
            errs = config_loader.validate_skill_configs(root)
            joined = "\n".join(errs)
            self.assertIn("xe/faial_opencl.toml", joined)


class XeFaialFormalProofTests(unittest.TestCase):
    EXEC_TIER = "static"
    PLATFORM = "xe"
    REQUIRES_CAPS = ("docker_faial",)

    def _write_cl(self, td: str, name: str, body: str) -> Path:
        p = Path(td) / name
        p.write_text(body, encoding="utf-8")
        return p

    def test_01_clean_opencl_kernel_passes_drf_sync_bc_ua(self) -> None:
        from gpu_diag_lib import xe_faial

        with tempfile.TemporaryDirectory() as td:
            cl = self._write_cl(
                td,
                "clean_slm.cl",
                "__attribute__((intel_reqd_sub_group_size(8)))\n"
                "__kernel void k_clean(__global const uint* restrict src, __global uint* restrict dst) {\n"
                "  __local uint tile[128];\n"
                "  int lid = get_local_id(0);\n"
                "  int gid = get_global_id(0);\n"
                "  tile[lid] = src[gid];\n"
                "  barrier(CLK_LOCAL_MEM_FENCE);\n"
                "  dst[gid] = tile[lid];\n"
                "}\n",
            )
            res = xe_faial.run_xe_faial(cl, arch="acm-g10", mode="all", local_size=128)
            self.assertEqual(res["kind"], "xe_faial")
            self.assertEqual(res["warp_size"], 8)
            self.assertEqual(res["bank_count"], 16)
            self.assertTrue(res["passed"], f"Expected clean pass, got failures={res.get('failures')}")
            self.assertEqual(res.get("cost_warning_count", 0), 0, f"Unexpected cost warnings: {res.get('cost_warnings')}")

    def test_02_racy_opencl_kernel_caught_by_drf(self) -> None:
        from gpu_diag_lib import xe_faial

        with tempfile.TemporaryDirectory() as td:
            cl = self._write_cl(
                td,
                "racy_slm.cl",
                "__kernel void k_racy(__global const uint* restrict src, __global uint* restrict dst) {\n"
                "  __local uint tile[128];\n"
                "  int lid = get_local_id(0);\n"
                "  int gid = get_global_id(0);\n"
                "  tile[lid] = src[gid];\n"
                "  dst[gid] = tile[(lid + 1) & 127];\n"
                "}\n",
            )
            res = xe_faial.run_xe_faial(cl, arch="acm-g10", mode="drf", local_size=128)
            self.assertFalse(res["passed"], f"Expected DRF race failure, got: {res}")
            self.assertFalse(any("PARSE_ERROR" in f for f in (res.get("failures") or ())), res.get("failures"))
            self.assertEqual((res.get("drf") or {}).get("verdict"), "RACE", res.get("drf"))

    def test_03_xe1_16bank_slm_conflict_detected_and_padding_fixes_it(self) -> None:
        from gpu_diag_lib import xe_faial

        with tempfile.TemporaryDirectory() as td:
            cl_bad = self._write_cl(
                td,
                "bc_bad.cl",
                "__kernel void k_bc_bad(__global const uint* restrict src, __global uint* restrict dst) {\n"
                "  __local uint tile[2048];\n"
                "  int lid = get_local_id(0);\n"
                "  tile[lid * 16] = src[lid];\n"
                "  barrier(CLK_LOCAL_MEM_FENCE);\n"
                "  dst[lid] = tile[lid * 16];\n"
                "}\n",
            )
            cl_ok = self._write_cl(
                td,
                "bc_ok.cl",
                "__kernel void k_bc_ok(__global const uint* restrict src, __global uint* restrict dst) {\n"
                "  __local uint tile[2176];\n"
                "  int lid = get_local_id(0);\n"
                "  tile[lid * 17] = src[lid];\n"
                "  barrier(CLK_LOCAL_MEM_FENCE);\n"
                "  dst[lid] = tile[lid * 17];\n"
                "}\n",
            )
            res_bad = xe_faial.run_xe_faial(cl_bad, arch="acm-g10", mode="bc", local_size=128)
            res_ok = xe_faial.run_xe_faial(cl_ok, arch="acm-g10", mode="bc", local_size=128)
            self.assertGreater(res_bad.get("cost_warning_count", 0), 0, f"Expected 16-bank BC warning: {res_bad}")
            self.assertEqual(res_ok.get("cost_warning_count", 0), 0, f"Expected 0 BC with stride 17: {res_ok}")

    def test_04_uncoalesced_global_stride64_flagged(self) -> None:
        from gpu_diag_lib import xe_faial

        with tempfile.TemporaryDirectory() as td:
            cl = self._write_cl(
                td,
                "ua_bad.cl",
                "__kernel void k_ua_bad(__global const uint* restrict src, __global uint* restrict dst) {\n"
                "  int gid = get_global_id(0);\n"
                "  dst[gid * 64] = src[gid * 64];\n"
                "}\n",
            )
            res = xe_faial.run_xe_faial(cl, arch="acm-g10", mode="ua", local_size=128)
            self.assertGreater(res.get("cost_warning_count", 0), 0, f"Expected UA overfetch warning: {res}")

    def test_05_divergent_barrier_caught_by_sync(self) -> None:
        from gpu_diag_lib import xe_faial

        with tempfile.TemporaryDirectory() as td:
            cl = self._write_cl(
                td,
                "div_bar.cl",
                "__kernel void k_div(__global uint* restrict dst) {\n"
                "  __local uint tile[128];\n"
                "  int lid = get_local_id(0);\n"
                "  tile[lid] = (uint)lid;\n"
                "  if (lid < 4) {\n"
                "    barrier(CLK_LOCAL_MEM_FENCE);\n"
                "  }\n"
                "  dst[lid] = tile[lid];\n"
                "}\n",
            )
            res = xe_faial.run_xe_faial(cl, arch="acm-g10", mode="sync", local_size=128)
            self.assertFalse(res["passed"], f"Expected sync divergence failure, got: {res}")
            self.assertFalse(any("PARSE_ERROR" in f for f in (res.get("failures") or ())), res.get("failures"))
            self.assertEqual((res.get("sync") or {}).get("verdict"), "DIVERGENT", res.get("sync"))


if __name__ == "__main__":
    unittest.main()

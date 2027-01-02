"""Contract tests for `xe-sync-check`: static OpenCL/SPIR-V barrier & subgroup divergence gate.

Contract:
- Plan Task 4 (`xe_opencl_parity_plan.md`):
  - `config/xe/sync_rules.toml` declares all OpenCL/SPIR-V LLVM IR kernel markers, thread-ID divergence sources,
    WG barrier calls, split-barrier arrive/wait calls, subgroup collectives, and clang flags.
  - `opencl_frontend.analyze_opencl_llvm_ir_sync()` reuses `cfg_uniformity` post-dominators to catch:
    - `XE_WG_BARRIER_DIVERGENCE`: barrier under divergent branch or divergent early-return.
    - `XE_SPLIT_BARRIER_MISMATCH`: unpaired `intel_work_group_barrier_arrive` / `wait` or divergent split barrier.
    - `XE_SUBGROUP_DIVERGENCE`: subgroup collective under divergent branch when `strict_subgroup=True`.
  - `opencl_frontend.run_xe_sync_check()` compiles `.cl` via `clang -x cl -target spir64 -emit-llvm` and validates
    `.spv` binaries via `spirv-val` (fail-closed on corrupted SPIR-V).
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

_CLEAN_OPENCL_IR = """
define dso_local spir_kernel void @k_clean(ptr addrspace(1) %dst) {
entry:
  %lid = call i64 @_Z12get_local_idj(i32 0)
  call void @_Z7barrierj(i32 1)
  ret void
}
"""

_DIV_BARRIER_IR = """
define dso_local spir_kernel void @k_div_bar(ptr addrspace(1) %dst) {
entry:
  %lid = call i64 @_Z12get_local_idj(i32 0)
  %cmp = icmp ult i64 %lid, 8
  br i1 %cmp, label %if.then, label %if.end
if.then:
  call void @_Z7barrierj(i32 1)
  br label %if.end
if.end:
  ret void
}
"""

_UNPAIRED_SPLIT_IR = """
define dso_local spir_kernel void @k_split_bad(ptr addrspace(1) %dst) {
entry:
  call void @_Z31intel_work_group_barrier_arrivej(i32 1)
  ret void
}
"""

_DIV_SUBGROUP_IR = """
define dso_local spir_kernel void @k_sg_div(ptr addrspace(1) %dst) {
entry:
  %lane = call i32 @_Z22get_sub_group_local_idv()
  %cmp = icmp ult i32 %lane, 4
  br i1 %cmp, label %if.then, label %if.end
if.then:
  %v = call i32 @_Z23intel_sub_group_shuffleij(i32 %lane, i32 0)
  br label %if.end
if.end:
  ret void
}
"""


class XeSyncCheckUnitTests(unittest.TestCase):
    EXEC_TIER = "unit"
    PLATFORM = "common"

    def test_01_clean_ir_passes(self) -> None:
        from gpu_diag_lib.sync_tool_parts import opencl_frontend

        res = opencl_frontend.analyze_opencl_llvm_ir_sync(_CLEAN_OPENCL_IR)
        self.assertEqual(res["kind"], "xe_sync_check")
        self.assertTrue(res["passed"], res)
        self.assertEqual(res["kernels_analyzed"], ["k_clean"])
        self.assertEqual(res["cta_barrier_divergence"], [])
        self.assertEqual(res["split_barrier_mismatches"], [])

    def test_02_divergent_wg_barrier_fails_closed(self) -> None:
        from gpu_diag_lib.sync_tool_parts import opencl_frontend

        res = opencl_frontend.analyze_opencl_llvm_ir_sync(_DIV_BARRIER_IR)
        self.assertFalse(res["passed"])
        self.assertTrue(any(f["code"] == "XE_WG_BARRIER_DIVERGENCE" for f in res["cta_barrier_divergence"]), res)

    def test_03_unpaired_split_barrier_fails_closed(self) -> None:
        from gpu_diag_lib.sync_tool_parts import opencl_frontend

        res = opencl_frontend.analyze_opencl_llvm_ir_sync(_UNPAIRED_SPLIT_IR)
        self.assertFalse(res["passed"])
        self.assertTrue(any(f["code"] == "XE_SPLIT_BARRIER_MISMATCH" for f in res["split_barrier_mismatches"]), res)

    def test_04_divergent_subgroup_collective_flagged_under_strict_subgroup(self) -> None:
        from gpu_diag_lib.sync_tool_parts import opencl_frontend

        res_loose = opencl_frontend.analyze_opencl_llvm_ir_sync(_DIV_SUBGROUP_IR, strict_subgroup=False)
        self.assertTrue(res_loose["passed"])
        self.assertGreaterEqual(len(res_loose["subgroup_divergence"]), 1)

        res_strict = opencl_frontend.analyze_opencl_llvm_ir_sync(_DIV_SUBGROUP_IR, strict_subgroup=True)
        self.assertFalse(res_strict["passed"])
        self.assertTrue(any(f["code"] == "XE_SUBGROUP_DIVERGENCE" for f in res_strict["subgroup_divergence"]), res_strict)

    def test_05_invalid_sync_rules_toml_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            shutil.copytree(SKILL_ROOT / "config", root / "config")
            shutil.copytree(SKILL_ROOT / "docker", root / "docker")
            (root / "config" / "xe" / "sync_rules.toml").write_text(
                'schema_version = 7\n[ir_patterns]\nwg_barrier_calls = []\n',
                encoding="utf-8",
            )
            errs = config_loader.validate_skill_configs(root)
            self.assertIn("xe/sync_rules.toml", "\n".join(errs))


class XeSyncCheckStaticClangTests(unittest.TestCase):
    EXEC_TIER = "static"
    PLATFORM = "xe"
    REQUIRES_CAPS = ("clang", "spirv_val")

    def test_01_live_clang_clean_opencl_passes(self) -> None:
        from gpu_diag_lib.sync_tool_parts import opencl_frontend

        with tempfile.TemporaryDirectory() as td:
            cl = Path(td) / "clean.cl"
            cl.write_text(
                "__kernel void k_ok(__global uint* dst, int n) {\n"
                "  __local uint s[64];\n"
                "  int lid = get_local_id(0);\n"
                "  s[lid] = (uint)lid;\n"
                "  barrier(CLK_LOCAL_MEM_FENCE);\n"
                "  if (lid < n) dst[lid] = s[lid];\n"
                "}\n",
                encoding="utf-8",
            )
            res = opencl_frontend.run_xe_sync_check(cl)
            self.assertTrue(res["passed"], res)
            self.assertIn("k_ok", res["kernels_analyzed"])

    def test_02_live_clang_early_return_before_barrier_fails_closed(self) -> None:
        from gpu_diag_lib.sync_tool_parts import opencl_frontend

        with tempfile.TemporaryDirectory() as td:
            cl = Path(td) / "early_ret.cl"
            cl.write_text(
                "__kernel void k_early(__global uint* dst, int n) {\n"
                "  __local uint s[64];\n"
                "  int gid = get_global_id(0);\n"
                "  int lid = get_local_id(0);\n"
                "  if (gid >= n) return;\n"
                "  s[lid] = (uint)gid;\n"
                "  barrier(CLK_LOCAL_MEM_FENCE);\n"
                "  dst[gid] = s[lid];\n"
                "}\n",
                encoding="utf-8",
            )
            res = opencl_frontend.run_xe_sync_check(cl)
            self.assertFalse(res["passed"], res)
            self.assertTrue(any(f["code"] == "XE_WG_BARRIER_DIVERGENCE" for f in res["cta_barrier_divergence"]), res)

    def test_03_live_clang_unpaired_split_barrier_fails_closed(self) -> None:
        from gpu_diag_lib.sync_tool_parts import opencl_frontend

        with tempfile.TemporaryDirectory() as td:
            cl = Path(td) / "split_unpaired.cl"
            cl.write_text(
                "__kernel void k_unpaired(__global uint* dst) {\n"
                "  int lid = get_local_id(0);\n"
                "  intel_work_group_barrier_arrive(CLK_LOCAL_MEM_FENCE);\n"
                "  dst[lid] = (uint)lid;\n"
                "}\n",
                encoding="utf-8",
            )
            res = opencl_frontend.run_xe_sync_check(cl)
            self.assertFalse(res["passed"], res)
            self.assertTrue(any(f["code"] == "XE_SPLIT_BARRIER_MISMATCH" for f in res["split_barrier_mismatches"]), res)

    def test_04_live_spirv_val_rejects_corrupted_spv(self) -> None:
        from gpu_diag_lib.sync_tool_parts import opencl_frontend

        with tempfile.TemporaryDirectory() as td:
            spv = Path(td) / "corrupt.spv"
            spv.write_bytes(b"NOT_A_VALID_SPIRV_BINARY_0000")
            res = opencl_frontend.run_xe_sync_check(spv)
            self.assertFalse(res["passed"])
            self.assertFalse(res["spirv_val_ok"])


if __name__ == "__main__":
    unittest.main()

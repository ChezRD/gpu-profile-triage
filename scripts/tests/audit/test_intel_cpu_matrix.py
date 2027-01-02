"""Contract tests for `xe-cpu-matrix` (Intel OpenCL CPU `opencl-aot --device=cpu` + `objdump` + `llvm-mca`).

Contract:
- Plan Task 5 (`xe_opencl_parity_plan.md`):
  - `config/intel_cpu/rungs.toml` declares all Intel CPU OpenCL microarchitectures (`sse4.2`..`gnr`),
    profiles (`default`, `all`, `client`, `server`), `opencl_aot_march`, `llvm_mca_mcpu`, `max_vec_bits`,
    `has_vnni`, `has_amx`, and `mca_max_insns`. Zero hardcoded arch tables in Python.
  - `intel_cpu_matrix.analyze_x86_disasm_metrics()` parses Intel-syntax `objdump -d -M intel` into per-kernel
    `max_vec_bits` (512/256/128/0), `vec_ratio_pct`, `stack_frame_bytes`, `stack_spill_ops`, `gather_scatter_ops`,
    `div_sqrt_ops`, `vnni_ops`, and clean instruction lines for `llvm-mca`.
  - `intel_cpu_matrix.parse_llvm_mca_summary()` extracts `ipc`, `rthroughput`, and top bottleneck port.
  - `intel_cpu_matrix.run_intel_cpu_matrix()` fails closed when `opencl-aot` fails, when `stack_frame_bytes > max_stack_bytes`,
    or when `forbid_scalar_fallback=True` and `vec_ratio_pct` drops below TOML threshold.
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

_SAMPLE_AVX2_ASM = """
0000000000000000 <k_dot_avx2>:
   0:   48 83 ec 20             sub    rsp,0x20
   4:   c5 fc 10 07             vmovups ymm0,YMMWORD PTR [rdi]
   8:   c5 fc 10 0e             vmovups ymm1,YMMWORD PTR [rsi]
   c:   c4 e2 75 b8 c8          vfmadd231ps ymm1,ymm0,ymm0
  11:   c5 fc 11 0a             vmovups YMMWORD PTR [rdx],ymm1
  15:   48 83 c4 20             add    rsp,0x20
  19:   c3                      ret
"""

_SAMPLE_SCALAR_SPILL_ASM = """
0000000000000000 <k_bad_scalar>:
   0:   48 81 ec 00 04 00 00    sub    rsp,0x400
   7:   c5 fa 10 07             vmovss xmm0,DWORD PTR [rdi]
   b:   c5 fa 58 c0             vaddss xmm0,xmm0,xmm0
   f:   c5 fa 5e c0             vdivss xmm0,xmm0,xmm0
  13:   c5 fc 11 44 24 40       vmovups YMMWORD PTR [rsp+0x40],ymm0
  19:   c4 e2 7d 92 04 87       vgatherdps ymm0,DWORD PTR [rdi+ymm0*4],ymm1
  1f:   c3                      ret
"""

_SAMPLE_MCA_OUT = """
Iterations:        100
Instructions:      500
Total Cycles:      250
Total uOps:        600

Dispatch Width:    6
uOps Per Cycle:    2.40
IPC:               2.00
Block RThroughput: 1.5

Resource pressure by instruction:
[0]    [1]    [2]    [3]    [4]    [5]    [6]    [7]    Instructions:
 -      -      -      -      0.50   0.50   -      -     vmovups ymm0, ymmword ptr [rdi]
 0.50   0.50   -      -      -      -      -      -     vfmadd231ps ymm1, ymm0, ymm0
"""


class IntelCpuMatrixUnitTests(unittest.TestCase):
    EXEC_TIER = "unit"
    PLATFORM = "common"

    def test_01_resolve_rungs_from_toml(self) -> None:
        from gpu_diag_lib import intel_cpu_matrix

        r_def = intel_cpu_matrix.resolve_intel_cpu_rungs(None)
        self.assertIn("avx2", r_def)
        self.assertIn("avx512", r_def)
        r_all = intel_cpu_matrix.resolve_intel_cpu_rungs("all")
        self.assertIn("spr", r_all)
        self.assertIn("gnr", r_all)
        with self.assertRaises(ValueError):
            intel_cpu_matrix.resolve_intel_cpu_rungs("nonexistent_cpu_99")

    def test_02_parse_x86_disasm_and_llvm_mca_summary(self) -> None:
        from gpu_diag_lib import intel_cpu_matrix

        k_ok = intel_cpu_matrix.analyze_x86_disasm_metrics(_SAMPLE_AVX2_ASM)
        self.assertEqual(len(k_ok), 1)
        self.assertEqual(k_ok[0]["kernel"], "k_dot_avx2")
        self.assertEqual(k_ok[0]["max_vec_bits"], 256)
        self.assertEqual(k_ok[0]["stack_frame_bytes"], 32)
        self.assertEqual(k_ok[0]["stack_spill_ops"], 0)
        self.assertEqual(k_ok[0]["gather_scatter_ops"], 0)
        self.assertGreaterEqual(k_ok[0]["vec_ratio_pct"], 90.0)

        k_bad = intel_cpu_matrix.analyze_x86_disasm_metrics(_SAMPLE_SCALAR_SPILL_ASM)
        self.assertEqual(k_bad[0]["stack_frame_bytes"], 1024)
        self.assertEqual(k_bad[0]["stack_spill_ops"], 1)
        self.assertEqual(k_bad[0]["gather_scatter_ops"], 1)
        self.assertEqual(k_bad[0]["div_sqrt_ops"], 1)
        self.assertLess(k_bad[0]["vec_ratio_pct"], 50.0)

        mca = intel_cpu_matrix.parse_llvm_mca_summary(_SAMPLE_MCA_OUT)
        self.assertAlmostEqual(mca["ipc"], 2.00, places=2)
        self.assertAlmostEqual(mca["rthroughput"], 1.5, places=2)
        self.assertEqual(mca["total_cycles"], 250)

    def test_03_matrix_enforces_max_stack_and_forbid_scalar_fallback(self) -> None:
        from gpu_diag_lib import intel_cpu_matrix

        with tempfile.TemporaryDirectory() as td:
            cl = Path(td) / "k.cl"
            cl.write_text("__kernel void k_bad_scalar(__global float* a){ a[0]+=1.0f; }\n", encoding="utf-8")

            def _fake_aot(_cl, _march, out_bin, **_kw):
                out_bin.write_bytes(b"\x7fELF")
                return 0, "", "", "mock:opencl-aot"

            with (
                mock.patch.object(intel_cpu_matrix, "_compile_opencl_aot_cpu", side_effect=_fake_aot),
                mock.patch.object(intel_cpu_matrix, "_disasm_cpu_bin", return_value=(0, _SAMPLE_SCALAR_SPILL_ASM, "")),
                mock.patch.object(intel_cpu_matrix, "_run_llvm_mca", return_value=(0, _SAMPLE_MCA_OUT, "")),
            ):
                res = intel_cpu_matrix.run_intel_cpu_matrix(
                    cl, archs="avx2", max_stack_bytes=256, forbid_scalar_fallback=True,
                )
                self.assertEqual(res["kind"], "intel_cpu_matrix")
                self.assertFalse(res["passed"])
                row = res["rungs"][0]
                self.assertFalse(row["passed"])
                joined = " ".join(row["failures"])
                self.assertIn("stack_frame", joined)
                self.assertIn("scalar_fallback", joined)

    def test_04_invalid_intel_cpu_rungs_toml_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            shutil.copytree(SKILL_ROOT / "config", root / "config")
            shutil.copytree(SKILL_ROOT / "docker", root / "docker")
            (root / "config" / "intel_cpu" / "rungs.toml").write_text(
                'schema_version = 4\n[profiles]\ndefault = ["ghost"]\n[rungs]\n',
                encoding="utf-8",
            )
            errs = config_loader.validate_skill_configs(root)
            self.assertIn("intel_cpu/rungs.toml", "\n".join(errs))


if __name__ == "__main__":
    unittest.main()

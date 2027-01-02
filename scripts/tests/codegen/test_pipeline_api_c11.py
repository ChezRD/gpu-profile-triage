"""Pure-C11 typed pipeline API, buffer planner, and CUDA Graph capture tests."""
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

from gpu_diag_lib.codegen_multirung import emit_multirung_bundle  # noqa: E402
from gpu_diag_lib.ptxas_tool import nvcc_arch_flags  # noqa: E402

from scripts.tests.helpers import _detect_local_gpu_arch  # noqa: E402

_FIXTURE_GRAPH = SKILL_DIR / "scripts" / "tests" / "fixtures" / "codegen" / "bundle_gate" / "pipeline_graph_driver_tmpl.cu"


class PipelineApiC11Tests(unittest.TestCase):
    """Verify pure-C11 `cg_pipeline_api.h` + `cg_plan_layer_buffers` + live CUDA Graph capture."""

    def test_01_pipeline_api_c11_graph_capture_and_sanitize(self) -> None:
        gpu_arch = _detect_local_gpu_arch()
        if not gpu_arch or not shutil.which("gcc") or not shutil.which("cmake") or not shutil.which("nvcc"):
            self.skipTest("requires live NVIDIA GPU, gcc, cmake, and nvcc")
        with tempfile.TemporaryDirectory(prefix="gd_pipe_c11_") as td:
            td_p = Path(td)
            bdir = td_p / "bundle"
            man = emit_multirung_bundle(
                out_dir=bdir,
                rungs="r2b_ada",
                fusion_level="L1",
                profile="llm_dense",
                variants="regime",
                verify=False,
            )
            self.assertTrue(man["passed"])
            self.assertTrue((bdir / "common" / "cg_pipeline_api.h").is_file())
            self.assertTrue((bdir / "common" / "cg_pipeline_exec.c").is_file())

            # Pure-C11 header + impl syntax check (zero CUDA headers!)
            gcc_chk = subprocess.run(
                [
                    "gcc", "-std=c11", "-Wall", "-Wextra", "-Werror", "-fsyntax-only",
                    f"-I{bdir / 'common'}",
                    str(bdir / "common" / "cg_pipeline_exec.c"),
                ],
                text=True, capture_output=True, check=False,
            )
            self.assertEqual(gcc_chk.returncode, 0, gcc_chk.stderr)

            # Build real .fatbin files for r2b_ada
            build_cuda = td_p / "build_cuda"
            cfg_cuda = subprocess.run(
                [
                    "cmake", "-S", str(bdir), "-B", str(build_cuda),
                    "-DCG_TARGET_RUNG=r2b_ada", "-DCG_FATBIN_WITH_PTX=ON",
                ],
                text=True, capture_output=True, check=False,
            )
            self.assertEqual(cfg_cuda.returncode, 0, cfg_cuda.stderr)
            bld_fb = subprocess.run(
                ["cmake", "--build", str(build_cuda), "--target", "cg_fatbins", "-j4"],
                text=True, capture_output=True, check=False,
            )
            self.assertEqual(bld_fb.returncode, 0, bld_fb.stdout + bld_fb.stderr)

            # Build pure-C11 cg_runtime (includes cg_runtime_loader.c + cg_pipeline_exec.c)
            build_rt = td_p / "build_rt"
            cfg_rt = subprocess.run(
                ["cmake", "-S", str(bdir), "-B", str(build_rt), "-DCG_BUILD_CUDA_TARGETS=OFF"],
                text=True, capture_output=True, check=False,
            )
            self.assertEqual(cfg_rt.returncode, 0, cfg_rt.stderr)
            bld_rt = subprocess.run(
                ["cmake", "--build", str(build_rt), "--target", "cg_runtime", "cg_runtime_static", "-j4"],
                text=True, capture_output=True, check=False,
            )
            self.assertEqual(bld_rt.returncode, 0, bld_rt.stdout + bld_rt.stderr)

            # Compile CUDA Graph capture driver linking against pure-C11 libcg_runtime.so
            drv_exe = td_p / "pipe_graph_drv"
            nv_r = subprocess.run(
                [
                    "nvcc", "-O2", *nvcc_arch_flags(gpu_arch),
                    f"-I{bdir / 'common'}",
                    str(_FIXTURE_GRAPH),
                    f"-L{build_rt}", "-Xlinker", f"-rpath,{build_rt}",
                    "-lcg_runtime", "-ldl",
                    "-o", str(drv_exe),
                ],
                text=True, capture_output=True, check=False,
            )
            self.assertEqual(nv_r.returncode, 0, nv_r.stdout + nv_r.stderr)

            run_r = subprocess.run([str(drv_exe), str(bdir)], text=True, capture_output=True, check=False)
            self.assertEqual(run_r.returncode, 0, run_r.stdout + run_r.stderr)
            self.assertIn("PIPELINE_GRAPH_C11: PASS", run_r.stdout)

            san_r = subprocess.run(
                [sys.executable, str(SCRIPTS_DIR / "gpu_diag.py"), "sanitize", "--", str(drv_exe), str(bdir)],
                text=True, capture_output=True, check=False,
            )
            self.assertEqual(san_r.returncode, 0, san_r.stdout + san_r.stderr)
            self.assertIn("Compute-Sanitizer (4-tool): PASS", san_r.stdout)


if __name__ == "__main__":
    unittest.main()

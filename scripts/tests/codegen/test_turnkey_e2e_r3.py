"""Round 3 turnkey end-to-end tests: live autotune + CUDA Graph demo + all-9-rungs matrix."""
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

from gpu_diag_lib.codegen_autotune import autotune_bundle  # noqa: E402
from gpu_diag_lib.codegen_bundle_gate import verify_bundle  # noqa: E402
from gpu_diag_lib.codegen_multirung import emit_multirung_bundle  # noqa: E402

from scripts.tests.helpers import _detect_local_gpu_arch  # noqa: E402


class TurnkeyE2ER3Tests(unittest.TestCase):
    """Verify full turnkey emit -> build -> autotune -> strict verify -> CUDA Graph demo + all-9-rungs matrix."""

    def test_01_full_turnkey_emit_build_autotune_graph_demo_live(self) -> None:
        if not _detect_local_gpu_arch() or not shutil.which("gcc") or not shutil.which("cmake") or not shutil.which("nvcc"):
            self.skipTest("requires live NVIDIA GPU, gcc, cmake, and nvcc")
        with tempfile.TemporaryDirectory(prefix="gd_turnkey_r3_") as td:
            td_p = Path(td)
            bdir = td_p / "bundle"
            man = emit_multirung_bundle(
                out_dir=bdir,
                rungs="r2b_ada",
                fusion_level="L1",
                profile="llm_dense",
                variants="regime",
                verify=True,
                deep_verify=True,
                emit_py_demo=True,
            )
            self.assertTrue(man["passed"], man.get("deep_verify"))
            demo_py = bdir / "bindings" / "python" / "demo_layer_cycle.py"
            self.assertTrue(demo_py.is_file())

            # Build CUDA fatbins + pure-C11 libcg_runtime.so
            build_cuda = td_p / "build_cuda"
            cfg_cuda = subprocess.run(
                ["cmake", "-S", str(bdir), "-B", str(build_cuda), "-DCG_TARGET_RUNG=r2b_ada", "-DCG_FATBIN_WITH_PTX=ON"],
                text=True, capture_output=True, check=False,
            )
            self.assertEqual(cfg_cuda.returncode, 0, cfg_cuda.stderr)
            bld_fb = subprocess.run(
                ["cmake", "--build", str(build_cuda), "--target", "cg_fatbins", "-j4"],
                text=True, capture_output=True, check=False,
            )
            self.assertEqual(bld_fb.returncode, 0, bld_fb.stdout + bld_fb.stderr)

            build_rt = td_p / "build_rt"
            cfg_rt = subprocess.run(
                ["cmake", "-S", str(bdir), "-B", str(build_rt), "-DCG_BUILD_CUDA_TARGETS=OFF"],
                text=True, capture_output=True, check=False,
            )
            self.assertEqual(cfg_rt.returncode, 0, cfg_rt.stderr)
            bld_rt = subprocess.run(
                ["cmake", "--build", str(build_rt), "--target", "cg_runtime", "-j4"],
                text=True, capture_output=True, check=False,
            )
            self.assertEqual(bld_rt.returncode, 0, bld_rt.stdout + bld_rt.stderr)
            lib_so = build_rt / "libcg_runtime.so"
            self.assertTrue(lib_so.is_file())

            # Live hardware autotune -> autotune_cache.json
            cache_file = bdir / "autotune_cache.json"
            tune = autotune_bundle(bdir, rung="r2b_ada", rounds=2, cache_path=cache_file)
            self.assertTrue(tune["passed"], tune)
            self.assertTrue(cache_file.is_file(), "autotune_cache.json missing")

            # Strict verification including compiled fatbins
            bv = verify_bundle(bdir, strict=True, check_fatbins=True)
            self.assertTrue(bv["passed"], bv.get("failures"))

            # Explicit --autotune-cache + CUDA Graph replay + FP64 parity
            ok_r = subprocess.run(
                [
                    sys.executable, str(demo_py),
                    "--bundle-dir", str(bdir), "--lib", str(lib_so),
                    "--autotune-cache", str(cache_file),
                    "--seq-len", "17", "--verify-fp64",
                ],
                text=True, capture_output=True, check=False,
            )
            self.assertEqual(ok_r.returncode, 0, ok_r.stdout + ok_r.stderr)
            self.assertIn("DEMO_LAYER_CYCLE: PASS", ok_r.stdout)
            self.assertIn("graph_replay=1", ok_r.stdout)
            self.assertIn("cache_loaded=1", ok_r.stdout)

            # Auto-detect <bundle_dir>/autotune_cache.json when flag omitted
            auto_r = subprocess.run(
                [
                    sys.executable, str(demo_py),
                    "--bundle-dir", str(bdir), "--lib", str(lib_so),
                    "--seq-len", "17", "--verify-fp64",
                ],
                text=True, capture_output=True, check=False,
            )
            self.assertEqual(auto_r.returncode, 0, auto_r.stdout + auto_r.stderr)
            self.assertIn("graph_replay=1", auto_r.stdout)
            self.assertIn("cache_loaded=1", auto_r.stdout)

            # --no-cuda-graph path keeps parity and reports graph_replay=0
            ng_r = subprocess.run(
                [
                    sys.executable, str(demo_py),
                    "--bundle-dir", str(bdir), "--lib", str(lib_so),
                    "--autotune-cache", str(cache_file),
                    "--no-cuda-graph", "--seq-len", "17", "--verify-fp64",
                ],
                text=True, capture_output=True, check=False,
            )
            self.assertEqual(ng_r.returncode, 0, ng_r.stdout + ng_r.stderr)
            self.assertIn("graph_replay=0", ng_r.stdout)
            self.assertIn("cache_loaded=1", ng_r.stdout)

            # Planted fault MUST exit rc=2
            pf_r = subprocess.run(
                [
                    sys.executable, str(demo_py),
                    "--bundle-dir", str(bdir), "--lib", str(lib_so),
                    "--autotune-cache", str(cache_file),
                    "--seq-len", "17", "--verify-fp64", "--plant-fault",
                ],
                text=True, capture_output=True, check=False,
            )
            self.assertEqual(pf_r.returncode, 2, pf_r.stdout + pf_r.stderr)

            # 4/4 compute-sanitizer across graph capture + 2x replay
            san_r = subprocess.run(
                [
                    sys.executable, str(SCRIPTS_DIR / "gpu_diag.py"), "sanitize", "--",
                    sys.executable, str(demo_py),
                    "--bundle-dir", str(bdir), "--lib", str(lib_so),
                    "--autotune-cache", str(cache_file), "--seq-len", "17",
                ],
                text=True, capture_output=True, check=False,
            )
            self.assertEqual(san_r.returncode, 0, san_r.stdout + san_r.stderr)
            self.assertIn("Compute-Sanitizer (4-tool): PASS", san_r.stdout)

    def test_02_multirung_all_9_rungs_turnkey_matrix(self) -> None:
        if not shutil.which("gcc") or not shutil.which("cmake"):
            self.skipTest("requires gcc and cmake")
        cases: list[tuple[str, str, str | None]] = [
            ("l1_default", "L1", None),
            ("l2_default", "L2", None),
            ("l1_nvfp4", "L1", "weight_quant=nvfp4"),
            ("l1_exl3_fwht", "L1", "weight_quant=exl3_bytesum_4b"),
        ]
        with tempfile.TemporaryDirectory(prefix="gd_all9_r3_") as td:
            td_p = Path(td)
            for label, fusion_lvl, traits in cases:
                with self.subTest(case=label):
                    bdir = td_p / label
                    man = emit_multirung_bundle(
                        out_dir=bdir,
                        rungs="all",
                        fusion_level=fusion_lvl,
                        profile="llm_dense",
                        model_traits=traits,
                        variants="1",
                        verify=False,
                        deep_verify=False,
                    )
                    self.assertEqual(len(man.get("rungs", [])), 9, f"{label}: expected 9 rungs, got {man.get('rungs')}")
                    bv = verify_bundle(bdir, strict=False)
                    self.assertTrue(bv["passed"], f"{label}: {bv.get('failures')}")
                    self.assertEqual(len(bv.get("failures", [])), 0, f"{label}: {bv.get('failures')}")

            # Strict C11 (-std=c11 -Wall -Wextra -Werror) build on L1 all-9-rungs bundle
            l1_dir = td_p / "l1_default"
            build_rt = td_p / "build_rt_all9"
            cfg_rt = subprocess.run(
                [
                    "cmake", "-S", str(l1_dir), "-B", str(build_rt),
                    "-DCG_BUILD_CUDA_TARGETS=OFF",
                    "-DCMAKE_C_FLAGS=-std=c11 -Wall -Wextra -Werror",
                ],
                text=True, capture_output=True, check=False,
            )
            self.assertEqual(cfg_rt.returncode, 0, cfg_rt.stderr)
            bld_rt = subprocess.run(
                ["cmake", "--build", str(build_rt), "--target", "cg_runtime", "-j4"],
                text=True, capture_output=True, check=False,
            )
            self.assertEqual(bld_rt.returncode, 0, bld_rt.stdout + bld_rt.stderr)
            self.assertTrue((build_rt / "libcg_runtime.so").is_file())


if __name__ == "__main__":
    unittest.main()

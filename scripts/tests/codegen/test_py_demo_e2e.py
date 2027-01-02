"""End-to-end test for optional isolated stdlib `ctypes` demo (`--emit-py-demo`)."""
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

from gpu_diag_lib.codegen_bundle_gate import verify_bundle  # noqa: E402
from gpu_diag_lib.codegen_multirung import emit_multirung_bundle  # noqa: E402

from scripts.tests.helpers import _detect_local_gpu_arch  # noqa: E402


class PyDemoE2ETests(unittest.TestCase):
    """Verify `--emit-py-demo` full cycle, CUDA Graph replay, FP64 parity, `--plant-fault rc=2`, 4/4 sanitizer, and deletion isolation."""

    _tmp: tempfile.TemporaryDirectory[str] | None = None
    _bdir: Path
    _demo_py: Path
    _lib_so: Path
    _has_env: bool = False

    @classmethod
    def setUpClass(cls) -> None:
        if not _detect_local_gpu_arch() or not shutil.which("gcc") or not shutil.which("cmake") or not shutil.which("nvcc"):
            return
        cls._has_env = True
        cls._tmp = tempfile.TemporaryDirectory(prefix="gd_pydemo_")
        td_p = Path(cls._tmp.name)
        cls._bdir = td_p / "bundle"
        man = emit_multirung_bundle(
            out_dir=cls._bdir,
            rungs="r2b_ada",
            fusion_level="L1",
            profile="llm_dense",
            variants="regime",
            verify=True,
            deep_verify=True,
            emit_py_demo=True,
        )
        if not man["passed"]:
            raise AssertionError(f"emit_multirung_bundle failed: {man.get('deep_verify')}")
        cls._demo_py = cls._bdir / "bindings" / "python" / "demo_layer_cycle.py"
        ffi_py = cls._bdir / "bindings" / "python" / "cg_ffi.py"
        if not cls._demo_py.is_file() or not ffi_py.is_file():
            raise AssertionError("missing emitted Python binding files")

        # Build fatbins + pure-C11 libcg_runtime.so
        build_cuda = td_p / "build_cuda"
        cfg_cuda = subprocess.run(
            ["cmake", "-S", str(cls._bdir), "-B", str(build_cuda), "-DCG_TARGET_RUNG=r2b_ada", "-DCG_FATBIN_WITH_PTX=ON"],
            text=True, capture_output=True, check=False,
        )
        if cfg_cuda.returncode != 0:
            raise AssertionError(cfg_cuda.stderr)
        bld_fb = subprocess.run(
            ["cmake", "--build", str(build_cuda), "--target", "cg_fatbins", "-j4"],
            text=True, capture_output=True, check=False,
        )
        if bld_fb.returncode != 0:
            raise AssertionError(bld_fb.stdout + bld_fb.stderr)

        build_rt = td_p / "build_rt"
        cfg_rt = subprocess.run(
            ["cmake", "-S", str(cls._bdir), "-B", str(build_rt), "-DCG_BUILD_CUDA_TARGETS=OFF"],
            text=True, capture_output=True, check=False,
        )
        if cfg_rt.returncode != 0:
            raise AssertionError(cfg_rt.stderr)
        bld_rt = subprocess.run(
            ["cmake", "--build", str(build_rt), "--target", "cg_runtime", "-j4"],
            text=True, capture_output=True, check=False,
        )
        if bld_rt.returncode != 0:
            raise AssertionError(bld_rt.stdout + bld_rt.stderr)
        cls._lib_so = build_rt / "libcg_runtime.so"
        if not cls._lib_so.is_file():
            raise AssertionError("missing libcg_runtime.so")

    @classmethod
    def tearDownClass(cls) -> None:
        if cls._tmp is not None:
            cls._tmp.cleanup()
            cls._tmp = None

    def setUp(self) -> None:
        if not self._has_env:
            self.skipTest("requires live NVIDIA GPU, gcc, cmake, and nvcc")

    def test_01_py_demo_full_cycle_and_removal_isolation(self) -> None:
        # Pure Python stdlib guard (zero torch/numpy/cupy)
        src = self._demo_py.read_text(encoding="utf-8")
        for forbidden in ("import torch", "import numpy", "import cupy", "from torch", "from numpy", "from cupy"):
            self.assertNotIn(forbidden, src)

        # Live end-to-end cycle with CUDA Graph decode replay + CPU FP64 parity
        ok_r = subprocess.run(
            [
                sys.executable, str(self._demo_py),
                "--bundle-dir", str(self._bdir), "--lib", str(self._lib_so),
                "--seq-len", "17", "--verify-fp64",
            ],
            text=True, capture_output=True, check=False,
        )
        self.assertEqual(ok_r.returncode, 0, ok_r.stdout + ok_r.stderr)
        self.assertIn("DEMO_LAYER_CYCLE: PASS", ok_r.stdout)
        self.assertIn("graph_replay=1", ok_r.stdout)
        self.assertIn("cache_loaded=0", ok_r.stdout)

        # Deleting bindings/ on an isolated copy MUST leave bundle 100% valid under strict + check_fatbins!
        with tempfile.TemporaryDirectory(prefix="gd_pydemo_rm_") as rm_td:
            bcopy = Path(rm_td) / "bundle_copy"
            shutil.copytree(self._bdir, bcopy)
            shutil.rmtree(bcopy / "bindings")
            self.assertFalse((bcopy / "bindings").exists())
            bv = verify_bundle(bcopy, strict=True, check_fatbins=True)
            self.assertTrue(bv["passed"], bv.get("failures"))

    def test_02_py_demo_plant_fault_rc2(self) -> None:
        pf_r = subprocess.run(
            [
                sys.executable, str(self._demo_py),
                "--bundle-dir", str(self._bdir), "--lib", str(self._lib_so),
                "--seq-len", "17", "--verify-fp64", "--plant-fault",
            ],
            text=True, capture_output=True, check=False,
        )
        self.assertEqual(pf_r.returncode, 2, pf_r.stdout + pf_r.stderr)

    def test_03_py_demo_compute_sanitizer_4x(self) -> None:
        san_r = subprocess.run(
            [
                sys.executable, str(SCRIPTS_DIR / "gpu_diag.py"), "sanitize", "--",
                sys.executable, str(self._demo_py),
                "--bundle-dir", str(self._bdir), "--lib", str(self._lib_so), "--seq-len", "17",
            ],
            text=True, capture_output=True, check=False,
        )
        self.assertEqual(san_r.returncode, 0, san_r.stdout + san_r.stderr)
        self.assertIn("Compute-Sanitizer (4-tool): PASS", san_r.stdout)


if __name__ == "__main__":
    unittest.main()

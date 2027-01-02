"""Pure-C11 multi-rung / multi-device Driver API loader tests (`cg_runtime`)."""
from __future__ import annotations

import json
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

from scripts.tests.helpers import _detect_local_gpu_arch  # noqa: E402

_FIXTURE_DRV = SKILL_DIR / "scripts" / "tests" / "fixtures" / "codegen" / "bundle_gate" / "runtime_loader_driver_tmpl.c"


class RuntimeLoaderC11Tests(unittest.TestCase):
    """Build 9-rung bundle fatbins + C11 `cg_runtime` (zero nvcc) and verify live multi-shape launch."""

    def test_01_nine_rung_fatbins_cg_runtime_and_sanitize(self) -> None:
        if not _detect_local_gpu_arch() or not shutil.which("gcc") or not shutil.which("cmake"):
            self.skipTest("requires live NVIDIA GPU, gcc, and cmake")
        with tempfile.TemporaryDirectory(prefix="gd_rt_c11_") as td:
            td_p = Path(td)
            bdir = td_p / "bundle"
            man = emit_multirung_bundle(
                out_dir=bdir,
                rungs="all",
                fusion_level="L1",
                profile="llm_dense",
                variants="regime",
                verify=False,
            )
            self.assertTrue(man["passed"])
            self.assertEqual(len(man["emitted_rungs"]), 9)
            self.assertTrue((bdir / "common" / "cg_runtime_loader.h").is_file())
            self.assertTrue((bdir / "common" / "cg_runtime_loader.c").is_file())

            # Build real .fatbin files for r2b_ada using CUDA targets ON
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

            # Build pure-C11 cg_runtime SHARED + STATIC with CG_BUILD_CUDA_TARGETS=OFF (zero nvcc!)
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
            self.assertTrue((build_rt / "libcg_runtime.so").is_file())
            self.assertTrue((build_rt / "libcg_runtime.a").is_file())

            # Prepare multi-shape autotune_cache.json for `proj` (M=1 vs M=512 on live SM count)
            rt_proj = man["rungs"]["r2b_ada"]["role_tables"]["proj"]
            vars_p = rt_proj["variants"]
            self.assertGreaterEqual(len(vars_p), 2)
            v0_sym = str(vars_p[0]["symbol"])
            v1_sym = str(vars_p[1]["symbol"])
            import ctypes
            libcu = ctypes.CDLL("libcuda.so.1")
            libcu.cuInit(0)
            sm_cnt = ctypes.c_int(0)
            libcu.cuDeviceGetAttribute(ctypes.byref(sm_cnt), 16, 0)
            self.assertGreater(sm_cnt.value, 0)
            cache_p = td_p / "autotune_cache.json"
            cache_p.write_text(
                json.dumps({
                    "schema_version": "cg_autotune_cache_v1",
                    "entries": {
                        f"r2b_ada::proj::M1_N1024_K1024_SM{sm_cnt.value}": {
                            "rung": "r2b_ada",
                            "role": "proj",
                            "table_sha256": rt_proj["table_sha256"],
                            "shape_key": f"M1_N1024_K1024_SM{sm_cnt.value}",
                            "winner_symbol": v1_sym,
                        },
                        f"r2b_ada::proj::M512_N1024_K1024_SM{sm_cnt.value}": {
                            "rung": "r2b_ada",
                            "role": "proj",
                            "table_sha256": rt_proj["table_sha256"],
                            "shape_key": f"M512_N1024_K1024_SM{sm_cnt.value}",
                            "winner_symbol": v0_sym,
                        },
                    },
                }, indent=2),
                encoding="utf-8",
            )

            drv_exe = td_p / "rt_drv"
            gcc_r = subprocess.run(
                [
                    "gcc", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
                    f"-I{bdir / 'common'}",
                    str(_FIXTURE_DRV),
                    f"-L{build_rt}", f"-Wl,-rpath,{build_rt}",
                    "-lcg_runtime", "-ldl",
                    "-o", str(drv_exe),
                ],
                text=True, capture_output=True, check=False,
            )
            self.assertEqual(gcc_r.returncode, 0, gcc_r.stderr)

            run_r = subprocess.run(
                [str(drv_exe), str(bdir), str(cache_p), "proj", "attn_decode", "r2b_ada", v1_sym, v0_sym],
                text=True, capture_output=True, check=False,
            )
            self.assertEqual(run_r.returncode, 0, run_r.stdout + run_r.stderr)
            self.assertIn("RUNTIME_LOADER_C11: PASS", run_r.stdout)

            san_r = subprocess.run(
                [
                    sys.executable, str(SCRIPTS_DIR / "gpu_diag.py"), "sanitize", "--",
                    str(drv_exe), str(bdir), str(cache_p), "proj", "attn_decode", "r2b_ada", v1_sym, v0_sym,
                ],
                text=True, capture_output=True, check=False,
            )
            self.assertEqual(san_r.returncode, 0, san_r.stdout + san_r.stderr)
            self.assertIn("Compute-Sanitizer (4-tool): PASS", san_r.stdout)


if __name__ == "__main__":
    unittest.main()

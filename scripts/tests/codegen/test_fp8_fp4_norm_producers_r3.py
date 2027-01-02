"""Live verification tests for native FP8 E4M3FN & FP4 E2M1 RMSNorm quant producers (C3.2)."""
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

from gpu_diag_lib.codegen_bench import render_bench_harness  # noqa: E402
from gpu_diag_lib.codegen_bundle_gate import verify_bundle  # noqa: E402
from gpu_diag_lib.codegen_multirung import emit_multirung_bundle  # noqa: E402
from gpu_diag_lib.codegen_policy import synthesize_policies  # noqa: E402
from gpu_diag_lib.codegen_tool import run_codegen  # noqa: E402
from gpu_diag_lib.ptxas_tool import nvcc_arch_flags  # noqa: E402

from scripts.tests.helpers import _detect_local_gpu_arch  # noqa: E402


class Fp8Fp4NormProducersR3Tests(unittest.TestCase):
    """Contract tests for Task C3.2: rmsnorm_quant_fp8, rmsnorm_quant_fp4, and bundle auto-wiring."""

    def _compile_and_run_bench(
        self,
        td_p: Path,
        label: str,
        *,
        epilogue: str,
        io_dtype: str,
        k_dim: int = 256,
        run_sanitize: bool = False,
    ) -> None:
        plan = synthesize_policies(
            op="norm_quant",
            epilogue=epilogue,
            io_dtype=io_dtype,
            sm="sm_89",
            k_dim=k_dim,
            m_dim=8,
        )
        gen_dir = td_p / f"gen_{label}"
        gen_dir.mkdir(parents=True, exist_ok=True)
        cu_path = gen_dir / f"{label}.cu"
        bench_cu = td_p / f"bench_{label}.cu"
        gen_res = run_codegen(
            op="norm_quant",
            epilogue=epilogue,
            io_dtype=io_dtype,
            sm="sm_89",
            k_dim=k_dim,
            m_dim=8,
            out_path=cu_path,
            standalone=True,
            verify=False,
        )
        cand = plan["candidates"][0]
        kname = str(gen_res["kernel_name"])
        bench_src = render_bench_harness(
            plan=plan,
            cand=cand,
            kernel_name=kname,
            kernel_include_name=cu_path.name,
            bench_filename=bench_cu.name,
            inline_kernel_src=cu_path.read_text(encoding="utf-8"),
        )
        bench_exe = td_p / f"bench_{label}"
        bench_cu.write_text(bench_src, encoding="utf-8")

        comp = subprocess.run(
            ["nvcc", "-O3", "-std=c++20", *nvcc_arch_flags("sm_89"), "-I", str(gen_dir), str(bench_cu), "-o", str(bench_exe)],
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(comp.returncode, 0, f"nvcc failed for {label}:\n{comp.stderr}")

        clean = subprocess.run([str(bench_exe)], text=True, capture_output=True, check=False)
        self.assertEqual(clean.returncode, 0, f"clean bench failed for {label}:\n{clean.stdout}\n{clean.stderr}")
        self.assertIn("PARITY: PASS", clean.stdout)

        fault = subprocess.run([str(bench_exe), "--plant-fault"], text=True, capture_output=True, check=False)
        self.assertEqual(fault.returncode, 2, f"--plant-fault must return rc=2 for {label}, got {fault.returncode}:\n{fault.stdout}\n{fault.stderr}")

        if run_sanitize:
            san = subprocess.run(
                [sys.executable, str(SCRIPTS_DIR / "gpu_diag.py"), "sanitize", "--", str(bench_exe)],
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(san.returncode, 0, f"sanitize failed for {label}:\n{san.stdout}\n{san.stderr}")
            self.assertIn("Compute-Sanitizer (4-tool): PASS", san.stdout)

    def test_01_rmsnorm_quant_fp8_verify_bench_and_fp64_parity(self) -> None:
        if not _detect_local_gpu_arch() or not shutil.which("nvcc"):
            self.skipTest("requires live NVIDIA GPU and nvcc")
        with tempfile.TemporaryDirectory(prefix="gd_c32_fp8_") as td:
            td_p = Path(td)
            ver_cu = td_p / "ver_fp8.cu"
            ver = run_codegen(
                op="norm_quant",
                epilogue="rmsnorm_quant_fp8",
                io_dtype="fp32",
                sm="sm_89",
                k_dim=256,
                out_path=ver_cu,
                standalone=True,
                verify=True,
            )
            self.assertTrue(ver["passed"], f"codegen verify failed for fp8:\n{ver.get('failures')}")
            self.assertIn("cvt.rn.satfinite.e4m3x2.f32", ver_cu.read_text(encoding="utf-8"))

            # Live rendered bench harnesses (clean + --plant-fault rc=2) + 4x compute-sanitizer
            self._compile_and_run_bench(td_p, "fp8_fp32", epilogue="rmsnorm_quant_fp8", io_dtype="fp32", run_sanitize=True)
            self._compile_and_run_bench(td_p, "fp8_i16", epilogue="rmsnorm_quant_fp8", io_dtype="i16_ue8m7", run_sanitize=False)
            self._compile_and_run_bench(td_p, "fp8_i8", epilogue="rmsnorm_quant_fp8", io_dtype="i8_ue8m7", run_sanitize=False)

            # Cross-rung ptxas-matrix (sm_80 legacy software encoder, sm_89 native F2FP, sm_120a)
            for arch in ("sm_80", "sm_89", "sm_120a"):
                xr_cu = td_p / f"fp8_{arch}.cu"
                run_codegen(
                    op="norm_quant", epilogue="rmsnorm_quant_fp8", io_dtype="fp32",
                    sm=arch, k_dim=256, out_path=xr_cu, standalone=True, verify=False,
                )
                ptx = subprocess.run(
                    [sys.executable, str(SCRIPTS_DIR / "gpu_diag.py"), "ptxas-matrix", str(xr_cu), "--archs", arch],
                    text=True,
                    capture_output=True,
                    check=False,
                )
                self.assertEqual(ptx.returncode, 0, f"ptxas-matrix failed for fp8/{arch}:\n{ptx.stdout}\n{ptx.stderr}")

    def test_02_rmsnorm_quant_fp4_verify_bench_fail_closed_and_fp64_parity(self) -> None:
        # Fail-closed: non-multiple-of-64 d_dim MUST raise ValueError
        with self.assertRaises(ValueError):
            synthesize_policies(op="norm_quant", epilogue="rmsnorm_quant_fp4", io_dtype="fp32", sm="sm_89", k_dim=96)

        if not _detect_local_gpu_arch() or not shutil.which("nvcc"):
            self.skipTest("requires live NVIDIA GPU and nvcc")
        with tempfile.TemporaryDirectory(prefix="gd_c32_fp4_") as td:
            td_p = Path(td)
            ver_cu = td_p / "ver_fp4.cu"
            ver = run_codegen(
                op="norm_quant",
                epilogue="rmsnorm_quant_fp4",
                io_dtype="fp32",
                sm="sm_89",
                k_dim=256,
                out_path=ver_cu,
                standalone=True,
                verify=True,
            )
            self.assertTrue(ver["passed"], f"codegen verify failed for fp4:\n{ver.get('failures')}")

            # Live rendered bench harnesses (clean + --plant-fault rc=2) + 4x compute-sanitizer
            self._compile_and_run_bench(td_p, "fp4_fp32", epilogue="rmsnorm_quant_fp4", io_dtype="fp32", run_sanitize=True)
            self._compile_and_run_bench(td_p, "fp4_i16", epilogue="rmsnorm_quant_fp4", io_dtype="i16_ue8m7", run_sanitize=False)
            self._compile_and_run_bench(td_p, "fp4_i8", epilogue="rmsnorm_quant_fp4", io_dtype="i8_ue8m7", run_sanitize=False)

            # Blackwell sm_100a & sm_120a native cvt.rn.satfinite.e2m1x2.f32 PTX compile check (0 B STACK, 0 spills)
            for arch in ("sm_100a", "sm_120a"):
                bw_cu = td_p / f"fp4_{arch}.cu"
                run_codegen(
                    op="norm_quant", epilogue="rmsnorm_quant_fp4", io_dtype="fp32",
                    sm=arch, k_dim=256, out_path=bw_cu, standalone=True, verify=False,
                )
                bw_src = bw_cu.read_text(encoding="utf-8")
                self.assertIn("cvt.rn.satfinite.e2m1x2.f32", bw_src)
                ptx = subprocess.run(
                    [sys.executable, str(SCRIPTS_DIR / "gpu_diag.py"), "ptxas-matrix", str(bw_cu), "--archs", arch],
                    text=True,
                    capture_output=True,
                    check=False,
                )
                self.assertEqual(ptx.returncode, 0, f"ptxas-matrix failed for fp4/{arch}:\n{ptx.stdout}\n{ptx.stderr}")

    def test_03_bundle_autowires_fp8_and_blackwell_fp4_producers(self) -> None:
        with tempfile.TemporaryDirectory(prefix="gd_c32_bundle_") as td:
            td_p = Path(td)
            b_fp8 = td_p / "fp8_ada"
            m_fp8 = emit_multirung_bundle(
                out_dir=b_fp8,
                rungs="r2b_ada",
                fusion_level="L1",
                profile="llm_dense",
                model_traits="weight_quant=fp8_e4m3_b128",
                variants="1",
                verify=False,
            )
            self.assertTrue(m_fp8["passed"])
            nq_fp8 = m_fp8["roles_spec"]["norm_quant"]
            self.assertEqual(nq_fp8["mode"], "rmsnorm_quant_fp8")
            nq_pnames = {p["name"] for p in nq_fp8["c_abi_params"]}
            self.assertIn("y_e4m3_u32", nq_pnames)
            fp8_edges = {
                (e["from_role"], e["from_param"], e["to_role"], e["to_param"])
                for e in m_fp8["pipeline_graph"]["edges"]
            }
            self.assertIn(("norm_quant", "y_e4m3_u32", "proj", "x_e4m3_u32"), fp8_edges)
            self.assertIn(("norm_quant", "y_scale", "proj", "scale_a"), fp8_edges)
            v_fp8 = verify_bundle(b_fp8, strict=False, profile="llm_dense")
            self.assertTrue(v_fp8["passed"], v_fp8["failures"])

            b_bw = td_p / "bw_rtx"
            m_bw = emit_multirung_bundle(
                out_dir=b_bw,
                rungs="r5_bw_rtx",
                fusion_level="L1",
                profile="llm_dense",
                variants="1",
                verify=False,
            )
            self.assertTrue(m_bw["passed"])
            self.assertIn("norm_quant_fp4", m_bw["roles_spec"])
            nq_fp4 = m_bw["roles_spec"]["norm_quant_fp4"]
            self.assertEqual(nq_fp4["mode"], "rmsnorm_quant_fp4")
            fp4_pnames = {p["name"] for p in nq_fp4["c_abi_params"]}
            self.assertIn("y_fp4_u32", fp4_pnames)
            self.assertIn("y_scales_ue4m3", fp4_pnames)
            bw_edges = {
                (e["from_role"], e["from_param"], e["to_role"], e["to_param"])
                for e in m_bw["pipeline_graph"]["edges"]
            }
            self.assertIn(("norm_quant_fp4", "y_fp4_u32", "proj_fp4_omma", "a_fp4"), bw_edges)
            self.assertIn(("norm_quant_fp4", "y_scales_ue4m3", "proj_fp4_omma", "sfa_words"), bw_edges)
            v_bw = verify_bundle(b_bw, strict=False, profile="llm_dense")
            self.assertTrue(v_bw["passed"], v_bw["failures"])

    def test_04_rmsnorm_quant_fp4_rejects_non_multiple_of_64(self) -> None:
        for bad_k in (32, 96, 100, 192 - 4):
            with self.assertRaises(ValueError):
                synthesize_policies(
                    op="norm_quant", epilogue="rmsnorm_quant_fp4", io_dtype="fp32", sm="sm_89", k_dim=bad_k
                )


if __name__ == "__main__":
    unittest.main()

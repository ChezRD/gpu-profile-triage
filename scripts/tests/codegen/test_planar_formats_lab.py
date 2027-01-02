"""Contract, gate, odd-tail memcheck, and live sm_89 parity tests for planar IMMA, extended GEMV, and repack modes."""
from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

_TESTS_DIR = Path(__file__).resolve().parent.parent
_SCRIPTS_DIR = _TESTS_DIR.parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from gpu_diag_lib.codegen_policy import (  # noqa: E402
    EXT_GEMV_QUANTS,
    EXT_GEMV_SPECS,
    EXT_REPACK_MODES,
    PLANAR_IMMA_QUANTS,
    synthesize_policies,
)
from gpu_diag_lib.codegen_tool import run_codegen  # noqa: E402
from gpu_diag_lib.env_check import find_nvidia_bin_optional  # noqa: E402
from gpu_diag_lib.ptxas_tool import (  # noqa: E402
    nvcc_arch_flags,
    run_ptxas_matrix,
)
from gpu_diag_lib.sanitize_tool import run_sanitize  # noqa: E402


def _has_live_gpu() -> bool:
    return find_nvidia_bin_optional("nvcc") is not None and find_nvidia_bin_optional("nvidia-smi") is not None


class PlanarExtPolicyTests(unittest.TestCase):
    """Fail-closed policy validation for planar IMMA, extended GEMV, and extended repack modes."""

    def test_01_mode_counts_and_fail_closed_validation(self) -> None:
        self.assertEqual(len(PLANAR_IMMA_QUANTS), 6)
        self.assertEqual(len(EXT_GEMV_QUANTS), 26)
        self.assertEqual(len(EXT_REPACK_MODES), 8)
        for q in PLANAR_IMMA_QUANTS:
            with self.assertRaises(ValueError, msg=f"{q} must reject sm_75"):
                synthesize_policies(op="imma", sm="sm_75", quant=q)
            with self.assertRaises(ValueError, msg=f"{q} must reject non-pow2 group_m"):
                synthesize_policies(op="imma", sm="sm_89", quant=q, group_m=3)
            with self.assertRaises(ValueError, msg=f"{q} must reject k_dim not multiple of 64"):
                synthesize_policies(op="imma", sm="sm_89", quant=q, k_dim=96)
            with self.assertRaises(ValueError, msg=f"{q} must reject streamk"):
                synthesize_policies(op="imma", sm="sm_89", quant=q, split_k="streamk")
            if q != "sp_2to4_s8":
                with self.assertRaises(ValueError, msg=f"{q} must reject split_k"):
                    synthesize_policies(op="imma", sm="sm_89", quant=q, split_k=2)
        for q in EXT_GEMV_QUANTS:
            k_req = EXT_GEMV_SPECS[q][0]
            with self.assertRaises(ValueError, msg=f"gemv/{q} must reject i8_ue8m7"):
                synthesize_policies(op="gemv", sm="sm_89", quant=q, io_dtype="i8_ue8m7")
            if k_req > 1:
                with self.assertRaises(ValueError, msg=f"gemv/{q} must reject K={k_req - 1}"):
                    synthesize_policies(op="gemv", sm="sm_89", quant=q, k_dim=k_req - 1)
        with self.assertRaises(ValueError):
            synthesize_policies(op="repack", sm="sm_89", quant="q4_0_r8", n_dim=12, k_dim=64)
        with self.assertRaises(ValueError):
            synthesize_policies(op="repack", sm="sm_89", quant="q2_x8_block", n_dim=16, k_dim=32)


@unittest.skipUnless(_has_live_gpu(), "Requires live NVIDIA GPU + nvcc")
class PlanarExtLiveVerificationTests(unittest.TestCase):
    """Verify codegen gates, cross-rung ptxas-matrix, odd-n_dim memcheck, parity, plant-fault, and 4/4 sanitize."""

    def test_01_planar_imma_gates_and_odd_tail_parity(self) -> None:
        nvcc = find_nvidia_bin_optional("nvcc")
        self.assertIsNotNone(nvcc)
        with tempfile.TemporaryDirectory(prefix="gd_planar_") as td:
            tdp = Path(td)
            cases = [
                {"quant": "sp_2to4_s8", "m_dim": 129, "n_dim": 193, "k_dim": 320, "split_k": None},
                {"quant": "sp_2to4_s8", "m_dim": 129, "n_dim": 193, "k_dim": 320, "split_k": 4},
                {"quant": "mxfp6_e2m3_planar", "m_dim": 35, "n_dim": 193, "k_dim": 128, "split_k": None},
                {"quant": "mxint8_planar", "m_dim": 35, "n_dim": 193, "k_dim": 128, "split_k": None},
                {"quant": "q4_1_planar", "m_dim": 35, "n_dim": 193, "k_dim": 128, "split_k": None},
                {"quant": "q2_0_planar", "m_dim": 35, "n_dim": 193, "k_dim": 128, "split_k": None},
                {"quant": "nf4_planar", "m_dim": 35, "n_dim": 193, "k_dim": 128, "split_k": None},
            ]
            def _prep_planar(item: tuple[int, dict]):
                idx, sp = item
                k_path = tdp / f"pk_{idx}.cu"
                b_path = tdp / f"pb_{idx}.cu"
                exe = tdp / f"pb_{idx}"
                res = run_codegen(
                    op="imma", sm="sm_89", quant=sp["quant"],
                    m_dim=sp["m_dim"], n_dim=sp["n_dim"], k_dim=sp["k_dim"],
                    split_k=sp["split_k"], out_path=k_path, emit_bench_path=b_path, verify=True,
                )
                pm = comp = None
                if res["passed"]:
                    if sp["quant"] == "sp_2to4_s8" and sp["split_k"] is None:
                        pm = run_ptxas_matrix(k_path, archs=["sm_80", "sm_86", "sm_89", "sm_90a", "sm_100a", "sm_120a"])
                    comp = subprocess.run(
                        [nvcc, "-O3", "-std=c++20", *nvcc_arch_flags("sm_89"), "--default-stream", "per-thread", str(b_path), "-o", str(exe)],
                        capture_output=True, text=True, check=False,
                    )
                return sp, exe, res, pm, comp

            with ThreadPoolExecutor(max_workers=min(len(cases), 6)) as pool:
                built_planar = list(pool.map(_prep_planar, enumerate(cases)))

            for sp, exe, res, pm, comp in built_planar:
                self.assertTrue(res["passed"], f"codegen --verify failed on {sp}: {res}")
                if pm is not None:
                    self.assertTrue(pm["passed"], f"sp_2to4_s8 cross-rung ptxas failed: {pm['failures']}")
                assert comp is not None
                self.assertEqual(comp.returncode, 0, f"nvcc failed on {sp}:\n{comp.stderr}")
                extra = ["--check-det"] if sp["split_k"] else []
                ok = subprocess.run([str(exe), "--iters", "2", "--warmup", "1", *extra], capture_output=True, text=True, check=False)
                self.assertEqual(ok.returncode, 0, f"parity failed on {sp}:\n{ok.stdout}\n{ok.stderr}")
                self.assertIn("PARITY: PASS", ok.stdout)
                if sp["split_k"]:
                    self.assertIn("DETERMINISM: PASS 10/10", ok.stdout)
                pf = subprocess.run([str(exe), "--iters", "1", "--warmup", "0", "--plant-fault"], capture_output=True, text=True, check=False)
                self.assertEqual(pf.returncode, 2, f"plant-fault failed on {sp}: rc={pf.returncode}")
                san = run_sanitize([str(exe), "--iters", "1", "--warmup", "0"])
                self.assertTrue(san["passed"], f"4/4 sanitize failed on {sp}: {san}")

    def test_02_all_ext_gemv_and_repack_parity_and_sanitize(self) -> None:
        nvcc = find_nvidia_bin_optional("nvcc")
        self.assertIsNotNone(nvcc)
        with tempfile.TemporaryDirectory(prefix="gd_ext_") as td:
            tdp = Path(td)
            gemv_verify_set = {"q4_1", "mxfp6_e2m3", "nf4", "fp8_e4m3fnuz_row", "exl3_half_mcg", "prog23_q3", "sushi_e2m2"}
            gemv_san_set = {"q4_1", "q5_0", "mxfp6_e2m3", "nf4", "exl3_half_mcg", "prog23_q3", "sushi_e2m2"}
            repack_verify_set = {"q4_0_r8", "q2_x8_block", "planar_u4_p2", "planar_scales_u8"}
            ext_jobs = [
                ("gemv", idx, q, q in gemv_verify_set, q in gemv_san_set, f"g_{idx}")
                for idx, q in enumerate(EXT_GEMV_QUANTS)
            ] + [
                ("repack", idx, m, m in repack_verify_set, True, f"r_{idx}")
                for idx, m in enumerate(EXT_REPACK_MODES)
            ]

            def _prep_ext(job: tuple[str, int, str, bool, bool, str]):
                op, _idx, q, do_ver, do_san, stem = job
                k_path = tdp / f"{stem}_k.cu"
                b_path = tdp / f"{stem}_b.cu"
                exe = tdp / f"{stem}_b"
                res = run_codegen(
                    op=op, sm="sm_89", quant=q, n_dim=64, k_dim=256,
                    out_path=k_path, emit_bench_path=b_path, verify=do_ver,
                )
                comp = None
                if res["passed"]:
                    comp = subprocess.run(
                        [nvcc, "-O3", "-std=c++20", *nvcc_arch_flags("sm_89"), "--default-stream", "per-thread", str(b_path), "-o", str(exe)],
                        capture_output=True, text=True, check=False,
                    )
                return op, q, do_san, exe, res, comp

            with ThreadPoolExecutor(max_workers=6) as pool:
                built_ext = list(pool.map(_prep_ext, ext_jobs))

            for op, q, do_san, exe, res, comp in built_ext:
                self.assertTrue(res["passed"], f"{op}/{q} codegen failed: {res}")
                assert comp is not None
                self.assertEqual(comp.returncode, 0, f"nvcc failed on {op}/{q}:\n{comp.stderr}")
                ok = subprocess.run([str(exe), "--iters", "1"], capture_output=True, text=True, check=False)
                self.assertEqual(ok.returncode, 0, f"parity failed on {op}/{q}:\n{ok.stdout}\n{ok.stderr}")
                self.assertIn("PARITY: PASS", ok.stdout)
                pf = subprocess.run([str(exe), "--iters", "1", "--plant-fault"], capture_output=True, text=True, check=False)
                self.assertEqual(pf.returncode, 2, f"plant-fault failed on {op}/{q}")
                if do_san:
                    san = run_sanitize([str(exe), "--iters", "1"])
                    self.assertTrue(san["passed"], f"4/4 sanitize failed on {op}/{q}: {san}")


if __name__ == "__main__":
    unittest.main()

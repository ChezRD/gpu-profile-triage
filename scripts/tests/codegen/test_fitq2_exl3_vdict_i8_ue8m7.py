"""Tests for zero-FP32 i8_ue8m7 epilogues on fitq2/exl3_bytesum/vdict GEMV, SwapWFitq2 IMMA fix, and multi-row warp fq2 GEMV."""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SKILL_DIR = Path(__file__).resolve().parents[3]
SCRIPTS_DIR = SKILL_DIR / "scripts"
GPU_DIAG = SCRIPTS_DIR / "gpu_diag.py"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from gpu_diag_lib.codegen_bundle_gate import extract_global_c_abi  # noqa: E402
from gpu_diag_lib.codegen_multirung import emit_multirung_bundle  # noqa: E402
from gpu_diag_lib.codegen_policy import synthesize_policies  # noqa: E402
from gpu_diag_lib.codegen_tool import run_codegen  # noqa: E402
from gpu_diag_lib.cuda_caps import probe_live_cuda_device  # noqa: E402
from gpu_diag_lib.ptxas_tool import nvcc_arch_flags  # noqa: E402


def _check_hygiene(cu_p: Path, out_p: Path, tc: unittest.TestCase, label: str) -> None:
    hyg = subprocess.run(
        [sys.executable, str(GPU_DIAG), "hygiene", str(cu_p), "--strict", "--out", str(out_p)],
        capture_output=True, text=True, check=False, timeout=60,
    )
    tc.assertEqual(hyg.returncode, 0, f"hygiene failed for {label}:\n{hyg.stdout}\n{hyg.stderr}")
    data = json.loads(out_p.read_text(encoding="utf-8"))
    tc.assertEqual(data["summary"]["dead_helper_count"], 0, f"dead helpers ({label}): {data['dead_helpers']}")
    tc.assertEqual(data["summary"]["duplicate_clones"], 0, f"dup clones ({label}): {data['duplicates']}")
    tc.assertEqual(data["summary"]["fp_mat_errors"], 0, f"fp_mat_errors ({label}): {data['violations']}")


def _check_audit_strict_int(cu_p: Path, tc: unittest.TestCase, label: str) -> None:
    aud = subprocess.run(
        [sys.executable, str(GPU_DIAG), "audit", "--src", str(cu_p), "--strict-int"],
        capture_output=True, text=True, check=False, timeout=90,
    )
    tc.assertEqual(aud.returncode, 0, f"audit --strict-int failed ({label}):\n{aud.stdout}\n{aud.stderr}")


def _check_faial_strict(cu_p: Path, tc: unittest.TestCase, label: str) -> None:
    fai = subprocess.run(
        [sys.executable, str(GPU_DIAG), "faial", str(cu_p), "--mode", "all", "--strict-cost"],
        capture_output=True, text=True, check=False, timeout=120,
    )
    tc.assertEqual(fai.returncode, 0, f"faial --strict-cost failed ({label}):\n{fai.stdout}\n{fai.stderr}")


def _check_ptxas_sm89(cu_p: Path, tc: unittest.TestCase, label: str, *, max_regs: int | None = None) -> None:
    cmd = [sys.executable, str(GPU_DIAG), "ptxas-matrix", str(cu_p), "--archs", "sm_89"]
    if max_regs is not None:
        cmd.extend(["--max-regs", str(max_regs)])
    ptx = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=90)
    tc.assertEqual(ptx.returncode, 0, f"ptxas-matrix failed ({label}):\n{ptx.stdout}\n{ptx.stderr}")
    tc.assertNotIn("FAIL", ptx.stdout, f"ptxas-matrix reported failure ({label}):\n{ptx.stdout}")


def _compile_and_verify(
    nvcc: str, root: Path, bench_p: Path, exe_p: Path, tc: unittest.TestCase, label: str,
    *, check_cos: bool = False, check_bench_json: bool = False, extra_args: list[str] | None = None,
    run_sanitize: bool = True,
) -> dict[str, object] | None:
    cc = subprocess.run(
        [nvcc, "-O3", "-std=c++20", *nvcc_arch_flags("sm_89"), "-I", str(root), str(bench_p), "-o", str(exe_p)],
        capture_output=True, text=True, check=False, timeout=120,
    )
    tc.assertEqual(cc.returncode, 0, f"nvcc failed ({label}):\n{cc.stderr}")
    cmd = [str(exe_p), *(extra_args or [])]
    run_ok = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=90)
    tc.assertEqual(run_ok.returncode, 0, f"parity failed ({label}):\n{run_ok.stdout}\n{run_ok.stderr}")
    tc.assertIn("PARITY: PASS", run_ok.stdout, run_ok.stdout)
    if check_cos:
        m_cos = re.search(r"cos=([0-9.]+)", run_ok.stdout)
        tc.assertIsNotNone(m_cos, f"missing cos= in output ({label}):\n{run_ok.stdout}")
        tc.assertGreaterEqual(float(m_cos.group(1)), 0.999, run_ok.stdout)
    bench_data: dict[str, object] | None = None
    if check_bench_json:
        m_bj = re.search(r"BENCH_JSON:\s*(\{.*\})", run_ok.stdout)
        tc.assertIsNotNone(m_bj, f"missing BENCH_JSON in output ({label}):\n{run_ok.stdout}")
        bench_data = json.loads(m_bj.group(1))
        tc.assertTrue(bool(bench_data.get("parity_ok")), str(bench_data))
        tc.assertGreater(float(bench_data.get("median_ms") or 0.0), 0.0, str(bench_data))
    run_pf = subprocess.run([str(exe_p), "--plant-fault"], capture_output=True, text=True, check=False, timeout=60)
    tc.assertEqual(run_pf.returncode, 2, f"--plant-fault ({label}): rc={run_pf.returncode}\n{run_pf.stdout}")
    if run_sanitize:
        san = subprocess.run(
            [sys.executable, str(GPU_DIAG), "sanitize", "--", str(exe_p)],
            capture_output=True, text=True, check=False, timeout=180,
        )
        tc.assertEqual(san.returncode, 0, f"4x sanitize failed ({label}):\n{san.stdout}\n{san.stderr}")
    return bench_data


class Fitq2Exl3VdictI8Ue8m7Tests(unittest.TestCase):
    def test_01_fitq2_imma_all_families_compile_and_parity(self) -> None:
        # SwapWFitq2::decode_a must compile and pass parity + 4x sanitize on fam 0/1/2/3/4 (incl. fq0p5 and fq1).
        dev = probe_live_cuda_device()
        nvcc = shutil.which("nvcc")
        if dev is None or int(dev.get("sm_num") or 0) < 89 or not nvcc:
            self.skipTest("Requires live sm_89+ GPU and nvcc")

        with tempfile.TemporaryDirectory(prefix="w12_fq_imma_") as td:
            root = Path(td)
            for q in ("fq0p5", "fq1", "fq2", "fq3", "fq4"):
                cu_p = root / f"imma_{q}.cu"
                bench_p = root / f"imma_{q}_bench.cu"
                exe_p = root / f"imma_{q}_bench"
                man = run_codegen(
                    op="imma", quant=q, sm="sm_89", m_dim=64, n_dim=128, k_dim=256,
                    out_path=cu_p, emit_bench_path=bench_p, verify=True,
                )
                self.assertTrue(man.get("passed"), f"verify failed for imma/{q}:\n{json.dumps(man, indent=2)}")
                label = f"imma/{q}"
                _check_hygiene(cu_p, root / f"hyg_{q}.json", self, label)
                _check_audit_strict_int(cu_p, self, label)
                _check_faial_strict(cu_p, self, label)
                _check_ptxas_sm89(cu_p, self, label)
                _compile_and_verify(nvcc, root, bench_p, exe_p, self, label, check_bench_json=True)

    def _verify_gemv_i8_family(self, quants: tuple[str, ...], trait_wq: str) -> None:
        dev = probe_live_cuda_device()
        nvcc = shutil.which("nvcc")
        if dev is None or int(dev.get("sm_num") or 0) < 89 or not nvcc:
            self.skipTest("Requires live sm_89+ GPU and nvcc")

        with tempfile.TemporaryDirectory(prefix=f"w12_gemv_{trait_wq}_") as td:
            root = Path(td)
            for q in quants:
                cu_p = root / f"gemv_{q}_i8.cu"
                bench_p = root / f"gemv_{q}_i8_bench.cu"
                exe_p = root / f"gemv_{q}_i8_bench"
                man = run_codegen(
                    op="gemv", quant=q, sm="sm_89", io_dtype="i8_ue8m7",
                    n_dim=256, k_dim=256, out_path=cu_p, emit_bench_path=bench_p, verify=True,
                )
                self.assertTrue(man.get("passed"), f"verify failed for gemv/{q}:i8_ue8m7:\n{json.dumps(man, indent=2)}")
                cu_txt = cu_p.read_text(encoding="utf-8")
                kname = str(man["kernel_name"])
                abi = extract_global_c_abi(cu_txt, kname)
                self.assertIsNotNone(abi, f"Missing ABI for {kname}")
                pnames = [p["name"] for p in (abi or [])]
                for req in ("res_q_in", "res_scales_in", "d_out_q", "d_out_scales", "mix_scale"):
                    self.assertIn(req, pnames, f"gemv/{q}: {pnames}")
                self.assertNotIn("y_out", pnames, f"gemv/{q}: {pnames}")
                self.assertNotIn("d_out", pnames, f"gemv/{q}: {pnames}")
                self.assertNotIn("FP32_BOUNDARY", cu_txt, f"gemv/{q}: unexpected FP32_BOUNDARY")
                self.assertIn("_i8_ue8m7", kname, f"gemv/{q}: {kname}")

                label = f"gemv/{q}:i8_ue8m7"
                _check_hygiene(cu_p, root / f"hyg_{q}.json", self, label)
                _check_audit_strict_int(cu_p, self, label)
                _check_faial_strict(cu_p, self, label)
                _check_ptxas_sm89(cu_p, self, label, max_regs=64)
                _compile_and_verify(
                    nvcc, root, bench_p, exe_p, self, label, check_cos=True, check_bench_json=True,
                )

            m_dense = emit_multirung_bundle(
                out_dir=root / f"dense_{trait_wq}", rungs="r2b_ada", profile="llm_dense",
                fusion_level="L1", model_traits=f"weight_quant={trait_wq}",
                verify=False, deep_verify=False, variants="1",
            )
            pd_params = {p["name"] for p in m_dense["roles_spec"]["proj_decode"]["c_abi_params"]}
            self.assertIn("d_out_q", pd_params, f"{trait_wq}: {pd_params}")
            self.assertIn("d_out_scales", pd_params, f"{trait_wq}: {pd_params}")
            self.assertNotIn("y_out", pd_params, f"{trait_wq}: {pd_params}")

    def test_02a_gemv_i8_ue8m7_fitq2_live_and_bundle(self) -> None:
        # Zero-FP32 i8_ue8m7 epilogue on fitq2 emits d_out_q/d_out_scales (no y_out).
        self._verify_gemv_i8_family(("fq0p5", "fq1", "fq2", "fq4"), "fq4")

    def test_02b_gemv_i8_ue8m7_exl3_bytesum_live_and_bundle(self) -> None:
        # Zero-FP32 i8_ue8m7 epilogue on exl3_bytesum emits d_out_q/d_out_scales (no y_out).
        self._verify_gemv_i8_family(("exl3_bytesum_4b",), "exl3_bytesum_4b")

    def test_02c_gemv_i8_ue8m7_vdict_live_and_bundle(self) -> None:
        # Zero-FP32 i8_ue8m7 epilogue on vdict emits d_out_q/d_out_scales (no y_out).
        self._verify_gemv_i8_family(("dict4d_sym64_12b", "plain8_g32"), "dict2d")

    def test_03_shared_ue8m7_epilogue_reuse_and_zero_clones(self) -> None:
        # All three families must reuse skel_gemv_quant.cuh's gemv_cta128_run_ue8m7 with 0 jscpd clones.
        with tempfile.TemporaryDirectory(prefix="w12_dry_") as td:
            root = Path(td)
            common_h = root / "common_w12.cuh"
            for q in ("fq2", "fq4", "exl3_bytesum_4b", "dict4d_sym64_12b", "plain8_g32"):
                cu_p = root / f"sh_{q}.cu"
                man = run_codegen(
                    op="gemv", quant=q, sm="sm_89", io_dtype="i8_ue8m7",
                    n_dim=256, k_dim=256, shared_header_path=common_h, out_path=cu_p, verify=True,
                )
                self.assertTrue(man.get("passed"), f"shared verify failed for gemv/{q}:i8_ue8m7:\n{json.dumps(man, indent=2)}")
                _check_hygiene(cu_p, root / f"hyg_sh_{q}.json", self, f"shared gemv/{q}:i8_ue8m7")

            hdr_txt = common_h.read_text(encoding="utf-8")
            self.assertEqual(hdr_txt.count("void gemv_cta128_stage_y("), 1)
            self.assertEqual(hdr_txt.count("void gemv_cta128_quantize_ue8m7("), 1)
            self.assertEqual(hdr_txt.count("void gemv_cta128_run_ue8m7("), 1)

            skel_p = SKILL_DIR / "templates/backends/cuda/skel_exl3_fitq2.cuh"
            hyg = subprocess.run(
                [sys.executable, str(GPU_DIAG), "hygiene", str(skel_p), "--strict", "--out", str(root / "hyg_skel.json")],
                capture_output=True, text=True, check=False, timeout=60,
            )
            self.assertEqual(hyg.returncode, 0, f"hygiene on skel_exl3_fitq2.cuh failed:\n{hyg.stdout}\n{hyg.stderr}")
            data = json.loads((root / "hyg_skel.json").read_text(encoding="utf-8"))
            self.assertEqual(data["summary"]["duplicate_clones"], 0, data["duplicates"])

    def test_04_gemv_fq2_4096_latency_gate(self) -> None:
        # Multi-row-per-warp 16x16 tile GEMV must run 4096x4096 fq2 in <= 25 us (>= 170 GB/s) on RTX 4060 Ti.
        dev = probe_live_cuda_device()
        nvcc = shutil.which("nvcc")
        if dev is None or int(dev.get("sm_num") or 0) < 89 or not nvcc:
            self.skipTest("Requires live sm_89+ GPU and nvcc")

        with tempfile.TemporaryDirectory(prefix="w12_fq2_perf_") as td:
            root = Path(td)
            for io_d in ("fp32", "i8_ue8m7"):
                cu_p = root / f"gemv_fq2_{io_d}.cu"
                bench_p = root / f"gemv_fq2_{io_d}_bench.cu"
                exe_p = root / f"gemv_fq2_{io_d}_bench"
                man = run_codegen(
                    op="gemv", quant="fq2", sm="sm_89", io_dtype=io_d,
                    n_dim=4096, k_dim=4096, out_path=cu_p, emit_bench_path=bench_p, verify=True,
                )
                self.assertTrue(man.get("passed"), f"verify failed for gemv/fq2:{io_d}:\n{json.dumps(man, indent=2)}")
                _check_ptxas_sm89(cu_p, self, f"gemv/fq2:{io_d}", max_regs=64)
                bdata = _compile_and_verify(
                    nvcc, root, bench_p, exe_p, self, f"gemv/fq2:{io_d}:4096",
                    check_cos=(io_d == "i8_ue8m7"), check_bench_json=True,
                    extra_args=["--layers", "32", "--warmup", "5", "--iters", "20"],
                    run_sanitize=False,
                )
                assert bdata is not None
                us_per_layer = float(bdata["median_ms"]) * 1000.0
                gbs = float(bdata["achieved_gbs"])
                self.assertLessEqual(us_per_layer, 25.0, f"gemv/fq2:{io_d} too slow: {us_per_layer:.2f} us ({gbs:.1f} GB/s)")
                self.assertGreaterEqual(gbs, 170.0, f"gemv/fq2:{io_d} BW too low: {gbs:.1f} GB/s ({us_per_layer:.2f} us)")

    def test_05_non_multiple_n_valueerror_and_fp32_preservation(self) -> None:
        # N%128!=0 must raise ValueError for i8_ue8m7; --io-dtype fp32 and resid=fp32 must preserve y_out.
        with tempfile.TemporaryDirectory(prefix="w12_fp32_") as td:
            root = Path(td)
            for q in ("fq2", "exl3_bytesum_4b", "dict4d_sym64_12b", "plain8_g32"):
                with self.assertRaises(ValueError, msg=f"Expected ValueError for gemv/{q} i8_ue8m7 N=130"):
                    synthesize_policies(op="gemv", quant=q, sm="sm_89", io_dtype="i8_ue8m7", n_dim=130, k_dim=256)
                cu_p = root / f"gemv_{q}_fp32.cu"
                man = run_codegen(
                    op="gemv", quant=q, sm="sm_89", io_dtype="fp32",
                    n_dim=256, k_dim=256, out_path=cu_p, verify=False,
                )
                pnames = [p["name"] for p in (extract_global_c_abi(cu_p.read_text(encoding="utf-8"), str(man["kernel_name"])) or [])]
                self.assertIn("y_out", pnames, f"{q}: {pnames}")
                self.assertNotIn("d_out_q", pnames, f"{q}: {pnames}")

            for trait_wq in ("fq4", "exl3_bytesum_4b", "dict2d"):
                m_df = emit_multirung_bundle(
                    out_dir=root / f"dense_f32_{trait_wq}", rungs="r2b_ada", profile="llm_dense",
                    fusion_level="L1", model_traits=f"weight_quant={trait_wq},resid=fp32",
                    verify=False, deep_verify=False, variants="1",
                )
                pd_p = {p["name"] for p in m_df["roles_spec"]["proj_decode"]["c_abi_params"]}
                self.assertIn("y_out", pd_p, f"{trait_wq}: {pd_p}")
                self.assertNotIn("d_out_q", pd_p, f"{trait_wq}: {pd_p}")


if __name__ == "__main__":
    unittest.main()

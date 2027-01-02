"""Round 6 F3.1 tests: zero-FP32 i8_ue8m7 on attn_verify/k5v5_imma_verify and gemv/{q4_0,q8_0p,int8_row}."""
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


def _check_faial_strict(cu_p: Path, tc: unittest.TestCase, label: str, *, params: list[str] | None = None) -> None:
    cmd = [sys.executable, str(GPU_DIAG), "faial", str(cu_p), "--mode", "all", "--strict-cost"]
    if params:
        cmd.extend(params)
    fai = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=120)
    tc.assertEqual(fai.returncode, 0, f"faial --strict-cost failed ({label}):\n{fai.stdout}\n{fai.stderr}")


def _check_ptxas_sm89(cu_p: Path, tc: unittest.TestCase, label: str) -> None:
    ptx = subprocess.run(
        [sys.executable, str(GPU_DIAG), "ptxas-matrix", str(cu_p), "--archs", "sm_89"],
        capture_output=True, text=True, check=False, timeout=90,
    )
    tc.assertEqual(ptx.returncode, 0, f"ptxas-matrix failed ({label}):\n{ptx.stdout}\n{ptx.stderr}")
    tc.assertNotIn("FAIL", ptx.stdout, f"ptxas-matrix reported failure ({label}):\n{ptx.stdout}")


def _compile_and_parity(
    nvcc: str, root: Path, bench_p: Path, exe_p: Path, tc: unittest.TestCase, label: str,
) -> None:
    cc = subprocess.run(
        [nvcc, "-O3", "-std=c++20", *nvcc_arch_flags("sm_89"), "-I", str(root), str(bench_p), "-o", str(exe_p)],
        capture_output=True, text=True, check=False, timeout=120,
    )
    tc.assertEqual(cc.returncode, 0, f"nvcc failed ({label}):\n{cc.stderr}")
    run_ok = subprocess.run([str(exe_p)], capture_output=True, text=True, check=False, timeout=60)
    tc.assertEqual(run_ok.returncode, 0, f"parity failed ({label}):\n{run_ok.stdout}\n{run_ok.stderr}")
    tc.assertIn("PARITY: PASS", run_ok.stdout, run_ok.stdout)
    m_cos = re.search(r"cos=([0-9.]+)", run_ok.stdout)
    tc.assertIsNotNone(m_cos, run_ok.stdout)
    tc.assertGreaterEqual(float(m_cos.group(1)), 0.999, run_ok.stdout)
    run_pf = subprocess.run([str(exe_p), "--plant-fault"], capture_output=True, text=True, check=False, timeout=60)
    tc.assertEqual(run_pf.returncode, 2, f"--plant-fault ({label}): rc={run_pf.returncode}\n{run_pf.stdout}")
    san = subprocess.run(
        [sys.executable, str(GPU_DIAG), "sanitize", "--", str(exe_p)],
        capture_output=True, text=True, check=False, timeout=180,
    )
    tc.assertEqual(san.returncode, 0, f"4x sanitize failed ({label}):\n{san.stdout}\n{san.stderr}")


class R6ImmaVerifyAndGemvI8F3Tests(unittest.TestCase):
    def test_01_attn_verify_imma_i8_ue8m7_live_sm89_and_bundle(self) -> None:
        # M1: k5v5_imma_verify --io-dtype i8_ue8m7 emits d_out_q/d_out_scales (0 out_f32),
        # passes static gates + live sm_89 4x sanitize + FP64 cos>=0.999 + --plant-fault rc=2,
        # and llm_speculative bundle wires attn_verify_imma to i8_ue8m7.
        dev = probe_live_cuda_device()
        nvcc = shutil.which("nvcc")
        if dev is None or int(dev.get("sm_num") or 0) < 89 or not nvcc:
            self.skipTest("Requires live sm_89+ GPU and nvcc")

        with tempfile.TemporaryDirectory(prefix="f31_av_imma_") as td:
            root = Path(td)
            cu_p = root / "av_imma_i8.cu"
            bench_p = root / "av_imma_i8_bench.cu"
            exe_p = root / "av_imma_i8_bench"
            man = run_codegen(
                op="attn_verify",
                quant="k5v5_imma_verify",
                sm="sm_89",
                head_dim=128,
                kv_pack="paged_4k",
                page_tokens=32,
                scale_fmt="ue8m7",
                io_dtype="i8_ue8m7",
                split_kv="off",
                out_path=cu_p,
                emit_bench_path=bench_p,
                verify=True,
            )
            self.assertTrue(man.get("passed"), f"verify failed:\n{json.dumps(man, indent=2)}")
            cu_txt = cu_p.read_text(encoding="utf-8")
            kname = str(man["kernel_name"])
            abi = extract_global_c_abi(cu_txt, kname)
            self.assertIsNotNone(abi, f"Missing ABI for {kname}")
            pnames = [p["name"] for p in (abi or [])]
            self.assertIn("d_out_q", pnames, pnames)
            self.assertIn("d_out_scales", pnames, pnames)
            self.assertNotIn("out_f32", pnames, pnames)
            self.assertIn("VerifyOutI8", cu_txt)
            self.assertNotIn("VerifyOutFp32", cu_txt)
            wrapper_txt = cu_txt[cu_txt.index(f"void {kname}("):]
            self.assertNotIn("FP32_BOUNDARY", wrapper_txt)
            self.assertIn("_i8_ue8m7", kname)

            _check_hygiene(cu_p, root / "hyg_av_imma.json", self, "attn_verify/k5v5_imma_verify:i8_ue8m7")
            _check_audit_strict_int(cu_p, self, "attn_verify/k5v5_imma_verify:i8_ue8m7")
            _check_faial_strict(
                cu_p, self, "attn_verify/k5v5_imma_verify:i8_ue8m7",
                params=["-b", "128", "-p", "head_dim=128", "-p", "max_pages=4", "-p", "n_kv_heads=2",
                        "-p", "n_q_heads=8", "-p", "n_tok=4", "-p", "prefix_len=16", "-p", "seq_len=32"],
            )
            _check_ptxas_sm89(cu_p, self, "attn_verify/k5v5_imma_verify:i8_ue8m7")
            _compile_and_parity(nvcc, root, bench_p, exe_p, self, "attn_verify/k5v5_imma_verify:i8_ue8m7")

            m_spec = emit_multirung_bundle(
                out_dir=root / "llm_spec", rungs="r2b_ada", profile="llm_speculative",
                fusion_level="L1", verify=False, deep_verify=False, variants="1",
            )
            avi_params = {p["name"] for p in m_spec["roles_spec"]["attn_verify_imma"]["c_abi_params"]}
            self.assertIn("d_out_q", avi_params, avi_params)
            self.assertIn("d_out_scales", avi_params, avi_params)
            self.assertNotIn("out_f32", avi_params, avi_params)

    def test_02_gemv_q4_q8p_int8row_i8_ue8m7_live_sm89_and_bundle(self) -> None:
        # M2: q4_0, q8_0p, int8_row --io-dtype i8_ue8m7 pass static gates, live sm_89 4x sanitize,
        # FP64 cos>=0.999 + --plant-fault rc=2, and llm_dense bundle wires proj_decode to i8_ue8m7.
        dev = probe_live_cuda_device()
        nvcc = shutil.which("nvcc")
        if dev is None or int(dev.get("sm_num") or 0) < 89 or not nvcc:
            self.skipTest("Requires live sm_89+ GPU and nvcc")

        with tempfile.TemporaryDirectory(prefix="f31_gemv_i8_") as td:
            root = Path(td)
            for q in ("q4_0", "q8_0p", "int8_row"):
                cu_p = root / f"gemv_{q}_i8.cu"
                bench_p = root / f"gemv_{q}_i8_bench.cu"
                exe_p = root / f"gemv_{q}_i8_bench"
                man = run_codegen(
                    op="gemv",
                    quant=q,
                    sm="sm_89",
                    io_dtype="i8_ue8m7",
                    n_dim=256,
                    k_dim=512,
                    out_path=cu_p,
                    emit_bench_path=bench_p,
                    verify=True,
                )
                self.assertTrue(man.get("passed"), f"verify failed for gemv/{q}:i8_ue8m7:\n{json.dumps(man, indent=2)}")
                cu_txt = cu_p.read_text(encoding="utf-8")
                kname = str(man["kernel_name"])
                abi = extract_global_c_abi(cu_txt, kname)
                self.assertIsNotNone(abi, f"Missing ABI for {kname}")
                pnames = [p["name"] for p in (abi or [])]
                for req in ("res_q_in", "res_scales_in", "d_out_q", "d_out_scales", "mix_scale"):
                    self.assertIn(req, pnames, f"gemv/{q}: {pnames}")
                self.assertNotIn("d_out", pnames, f"gemv/{q}: {pnames}")
                self.assertNotIn("FP32_BOUNDARY", cu_txt, f"gemv/{q}: unexpected FP32_BOUNDARY")
                self.assertIn("_i8_ue8m7", kname, f"gemv/{q}: {kname}")

                _check_hygiene(cu_p, root / f"hyg_{q}.json", self, f"gemv/{q}:i8_ue8m7")
                _check_audit_strict_int(cu_p, self, f"gemv/{q}:i8_ue8m7")
                _check_faial_strict(
                    cu_p, self, f"gemv/{q}:i8_ue8m7",
                    params=["-b", "128", "-p", "n_out=256", "-p", "k_dim=512"],
                )
                _check_ptxas_sm89(cu_p, self, f"gemv/{q}:i8_ue8m7")
                _compile_and_parity(nvcc, root, bench_p, exe_p, self, f"gemv/{q}:i8_ue8m7")

            for trait_wq in ("q4_0", "q8_0p", "int8"):
                m_dense = emit_multirung_bundle(
                    out_dir=root / f"dense_{trait_wq}", rungs="r2b_ada", profile="llm_dense",
                    fusion_level="L1", model_traits=f"weight_quant={trait_wq}",
                    verify=False, deep_verify=False, variants="1",
                )
                pd_params = {p["name"] for p in m_dense["roles_spec"]["proj_decode"]["c_abi_params"]}
                self.assertIn("d_out_q", pd_params, f"{trait_wq}: {pd_params}")
                self.assertIn("d_out_scales", pd_params, f"{trait_wq}: {pd_params}")
                self.assertNotIn("d_out", pd_params, f"{trait_wq}: {pd_params}")

    def test_03_shared_gemv_ue8m7_helper_and_zero_clones_and_int4_regression(self) -> None:
        # M3: all four gemv i8_ue8m7 kernels share one DRY CTA-128 UE8M7 epilogue helper
        # with 0 duplicate clones and 0 dead helpers, and shared-header emission includes all tags.
        bundle_loc = len((SKILL_DIR / "scripts/gpu_diag_lib/codegen_bundle.py").read_text(encoding="utf-8").splitlines())
        self.assertLessEqual(bundle_loc, 1500, f"codegen_bundle.py LOC={bundle_loc} > 1500")

        with tempfile.TemporaryDirectory(prefix="f31_dry_") as td:
            root = Path(td)
            common_h = root / "common_f31.cuh"
            emitted_cus: list[Path] = []
            for q in ("int4_g128", "q4_0", "q8_0p", "int8_row"):
                cu_p = root / f"sh_gemv_{q}.cu"
                man = run_codegen(
                    op="gemv",
                    quant=q,
                    sm="sm_89",
                    io_dtype="i8_ue8m7",
                    n_dim=256,
                    k_dim=512,
                    shared_header_path=common_h,
                    out_path=cu_p,
                    verify=True,
                )
                self.assertTrue(man.get("passed"), f"shared verify failed for gemv/{q}:i8_ue8m7:\n{json.dumps(man, indent=2)}")
                emitted_cus.append(cu_p)
                _check_hygiene(cu_p, root / f"hyg_sh_{q}.json", self, f"shared gemv/{q}:i8_ue8m7")

            cu_av = root / "sh_av_imma.cu"
            man_av = run_codegen(
                op="attn_verify",
                quant="k5v5_imma_verify",
                sm="sm_89",
                head_dim=128,
                kv_pack="paged_4k",
                page_tokens=32,
                scale_fmt="ue8m7",
                io_dtype="i8_ue8m7",
                shared_header_path=common_h,
                out_path=cu_av,
                verify=True,
            )
            self.assertTrue(man_av.get("passed"), f"shared verify failed for av_imma:i8_ue8m7:\n{json.dumps(man_av, indent=2)}")

            hdr_txt = common_h.read_text(encoding="utf-8")
            self.assertEqual(hdr_txt.count("void gemv_cta128_stage_y("), 1, "Expected 1 shared gemv_cta128_stage_y")
            self.assertEqual(hdr_txt.count("void gemv_cta128_quantize_ue8m7("), 1, "Expected 1 shared gemv_cta128_quantize_ue8m7")
            self.assertIn("gemv_cta128_quantize_ue8m7", hdr_txt)
            self.assertEqual(hdr_txt.count("struct VerifyOutI8"), 1, "Expected 1 shared VerifyOutI8")

            skel_p = SKILL_DIR / "templates/backends/cuda/skel_gemv_quant.cuh"
            hyg = subprocess.run(
                [sys.executable, str(GPU_DIAG), "hygiene", str(skel_p), "--strict", "--out", str(root / "hyg_skel.json")],
                capture_output=True, text=True, check=False, timeout=60,
            )
            self.assertEqual(hyg.returncode, 0, f"hygiene on skel_gemv_quant.cuh failed:\n{hyg.stdout}\n{hyg.stderr}")
            data = json.loads((root / "hyg_skel.json").read_text(encoding="utf-8"))
            self.assertEqual(data["summary"]["duplicate_clones"], 0, data["duplicates"])

    def test_04_explicit_fp32_io_and_resid_fp32_preserve_fp32_outputs(self) -> None:
        # M4: explicit --io-dtype fp32 and resid=fp32 bundles preserve FP32 outputs,
        # and non-128-multiple N fails closed for gemv i8_ue8m7.
        with tempfile.TemporaryDirectory(prefix="f31_fp32_") as td:
            root = Path(td)
            cu_av = root / "av_imma_fp32.cu"
            man_av = run_codegen(
                op="attn_verify",
                quant="k5v5_imma_verify",
                sm="sm_89",
                head_dim=128,
                kv_pack="paged_4k",
                page_tokens=32,
                scale_fmt="ue8m7",
                io_dtype="fp32",
                out_path=cu_av,
                verify=False,
            )
            cu_av_txt = cu_av.read_text(encoding="utf-8")
            pnames_av = [p["name"] for p in (extract_global_c_abi(cu_av_txt, str(man_av["kernel_name"])) or [])]
            self.assertIn("out_f32", pnames_av, pnames_av)
            self.assertNotIn("d_out_q", pnames_av, pnames_av)
            self.assertIn("VerifyOutFp32", cu_av_txt)
            self.assertNotIn("VerifyOutI8", cu_av_txt)

            for q in ("q4_0", "q8_0p", "int8_row"):
                cu_g = root / f"gemv_{q}_fp32.cu"
                man_g = run_codegen(
                    op="gemv", quant=q, sm="sm_89", io_dtype="fp32", n_dim=256, k_dim=512, out_path=cu_g, verify=False,
                )
                pnames_g = [p["name"] for p in (extract_global_c_abi(cu_g.read_text(encoding="utf-8"), str(man_g["kernel_name"])) or [])]
                self.assertIn("d_out", pnames_g, f"{q}: {pnames_g}")
                self.assertNotIn("d_out_q", pnames_g, f"{q}: {pnames_g}")
                with self.assertRaises(ValueError, msg=f"Expected ValueError for gemv/{q} i8_ue8m7 N=130"):
                    synthesize_policies(op="gemv", quant=q, sm="sm_89", io_dtype="i8_ue8m7", n_dim=130, k_dim=512)

            m_spec_f32 = emit_multirung_bundle(
                out_dir=root / "spec_f32", rungs="r2b_ada", profile="llm_speculative",
                fusion_level="L1", model_traits="resid=fp32", verify=False, deep_verify=False, variants="1",
            )
            avi_p = {p["name"] for p in m_spec_f32["roles_spec"]["attn_verify_imma"]["c_abi_params"]}
            self.assertIn("out_f32", avi_p, avi_p)
            self.assertNotIn("d_out_q", avi_p, avi_p)

            for trait_wq in ("q4_0", "q8_0p", "int8"):
                m_df = emit_multirung_bundle(
                    out_dir=root / f"dense_f32_{trait_wq}", rungs="r2b_ada", profile="llm_dense",
                    fusion_level="L1", model_traits=f"weight_quant={trait_wq},resid=fp32",
                    verify=False, deep_verify=False, variants="1",
                )
                pd_p = {p["name"] for p in m_df["roles_spec"]["proj_decode"]["c_abi_params"]}
                self.assertIn("d_out", pd_p, f"{trait_wq}: {pd_p}")
                self.assertNotIn("d_out_q", pd_p, f"{trait_wq}: {pd_p}")


if __name__ == "__main__":
    unittest.main()

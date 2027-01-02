"""Round 3 D3.1 tests: zero-FP32 i8_ue8m7 output epilogues on attn_prefill/flash_i8 and imma/nvfp4_k16."""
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

from gpu_diag_lib.codegen_bundle_gate import extract_global_c_abi, verify_bundle  # noqa: E402
from gpu_diag_lib.codegen_multirung import emit_multirung_bundle  # noqa: E402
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


class R4ZeroFp32D3Tests(unittest.TestCase):
    def test_01_attn_prefill_flash_i8_ue8m7_verify_hygiene_sanitize_and_fp64(self) -> None:
        dev = probe_live_cuda_device()
        nvcc = shutil.which("nvcc")
        if dev is None or int(dev.get("sm_num") or 0) < 89 or not nvcc:
            self.skipTest("Requires live sm_89+ GPU and nvcc")

        with tempfile.TemporaryDirectory(prefix="d31_ap_") as td:
            root = Path(td)
            for io_d in ("fp32", "i8_ue8m7"):
                cu_p = root / f"ap_{io_d}.cu"
                bench_p = root / f"ap_{io_d}_bench.cu"
                exe_p = root / f"ap_{io_d}_bench"
                man = run_codegen(
                    op="attn_prefill",
                    quant="flash_i8",
                    sm="sm_89",
                    head_dim=128,
                    io_dtype=io_d,
                    out_path=cu_p,
                    emit_bench_path=bench_p,
                    verify=True,
                )
                self.assertTrue(man.get("passed"), f"verify failed for {io_d}:\n{json.dumps(man, indent=2)}")
                cu_txt = cu_p.read_text(encoding="utf-8")
                kname = str(man["kernel_name"])
                abi = extract_global_c_abi(cu_txt, kname)
                self.assertIsNotNone(abi)
                pnames = [p["name"] for p in (abi or [])]
                if io_d == "i8_ue8m7":
                    self.assertEqual(
                        pnames,
                        [
                            "q_i8", "k_i8", "v_i8",
                            "q_scales", "k_scales", "v_scales",
                            "d_out_q", "d_out_scales",
                            "n_q_heads", "n_kv_heads", "seq_q", "seq_kv",
                            "head_dim", "window_size", "rope_dim", "inv_sqrt_d",
                        ],
                    )
                    for ln in cu_txt.splitlines():
                        if "FP32_BOUNDARY" in ln:
                            self.assertNotIn("d_out_q", ln)
                            self.assertNotIn("d_out_scales", ln)
                    wrapper_txt = cu_txt[cu_txt.index(f"void {kname}("):]
                    self.assertNotIn("FP32_BOUNDARY", wrapper_txt)
                    self.assertNotIn("PrefillOutFp32", cu_txt)
                    self.assertIn("PrefillOutI8", cu_txt)
                else:
                    self.assertIn("out_f32", pnames)
                    self.assertNotIn("PrefillOutI8", cu_txt)

                _check_hygiene(cu_p, root / f"hyg_ap_{io_d}.json", self, f"attn_prefill/{io_d}")

                cc = subprocess.run(
                    [nvcc, "-O3", "-std=c++20", *nvcc_arch_flags("sm_89"), "-I", str(root), str(bench_p), "-o", str(exe_p)],
                    capture_output=True, text=True, check=False, timeout=120,
                )
                self.assertEqual(cc.returncode, 0, f"nvcc failed ({io_d}):\n{cc.stderr}")
                run_ok = subprocess.run([str(exe_p)], capture_output=True, text=True, check=False, timeout=60)
                self.assertEqual(run_ok.returncode, 0, f"parity failed ({io_d}):\n{run_ok.stdout}\n{run_ok.stderr}")
                self.assertIn("PARITY: PASS", run_ok.stdout, run_ok.stdout)
                if io_d == "i8_ue8m7":
                    m_cos = re.search(r"cos=([0-9.]+)", run_ok.stdout)
                    self.assertIsNotNone(m_cos, run_ok.stdout)
                    self.assertGreaterEqual(float(m_cos.group(1)), 0.999, run_ok.stdout)

                run_pf = subprocess.run([str(exe_p), "--plant-fault"], capture_output=True, text=True, check=False, timeout=60)
                self.assertEqual(run_pf.returncode, 2, f"--plant-fault ({io_d}): {run_pf.returncode}\n{run_pf.stdout}")

                if io_d == "i8_ue8m7":
                    san = subprocess.run(
                        [sys.executable, str(GPU_DIAG), "sanitize", "--", str(exe_p)],
                        capture_output=True, text=True, check=False, timeout=180,
                    )
                    self.assertEqual(san.returncode, 0, f"4x sanitize failed ({io_d}):\n{san.stdout}\n{san.stderr}")

    def test_02_imma_nvfp4_k16_i8_ue8m7_verify_hygiene_sanitize_and_fp64(self) -> None:
        dev = probe_live_cuda_device()
        nvcc = shutil.which("nvcc")
        if dev is None or int(dev.get("sm_num") or 0) < 89 or not nvcc:
            self.skipTest("Requires live sm_89+ GPU and nvcc")

        with tempfile.TemporaryDirectory(prefix="d31_nv_") as td:
            root = Path(td)
            for io_d in ("fp32", "i8_ue8m7"):
                cu_p = root / f"nv_{io_d}.cu"
                bench_p = root / f"nv_{io_d}_bench.cu"
                exe_p = root / f"nv_{io_d}_bench"
                man = run_codegen(
                    op="imma",
                    quant="nvfp4_k16",
                    sm="sm_89",
                    io_dtype=io_d,
                    m_dim=32,
                    n_dim=256,
                    k_dim=256,
                    out_path=cu_p,
                    emit_bench_path=bench_p,
                    verify=True,
                )
                self.assertTrue(man.get("passed"), f"verify failed for {io_d}:\n{json.dumps(man, indent=2)}")
                cu_txt = cu_p.read_text(encoding="utf-8")
                kname = str(man["kernel_name"])
                abi = extract_global_c_abi(cu_txt, kname)
                self.assertIsNotNone(abi)
                pnames = [p["name"] for p in (abi or [])]
                if io_d == "i8_ue8m7":
                    self.assertEqual(
                        pnames,
                        [
                            "x_i8", "w_blocks", "scale_a",
                            "res_q_in", "res_scales_in",
                            "d_out_q", "d_out_scales",
                            "mix_scale", "tensor_scale",
                            "m_dim", "n_dim", "k_dim",
                        ],
                    )
                    self.assertNotIn("FP32_BOUNDARY", cu_txt)
                    self.assertNotIn("d_c", pnames)
                else:
                    self.assertIn("d_c", pnames)
                    self.assertNotIn("d_out_q", pnames)

                _check_hygiene(cu_p, root / f"hyg_nv_{io_d}.json", self, f"nvfp4_k16/{io_d}")

                cc = subprocess.run(
                    [nvcc, "-O3", "-std=c++20", *nvcc_arch_flags("sm_89"), "-I", str(root), str(bench_p), "-o", str(exe_p)],
                    capture_output=True, text=True, check=False, timeout=120,
                )
                self.assertEqual(cc.returncode, 0, f"nvcc failed ({io_d}):\n{cc.stderr}")
                run_ok = subprocess.run([str(exe_p)], capture_output=True, text=True, check=False, timeout=60)
                self.assertEqual(run_ok.returncode, 0, f"parity failed ({io_d}):\n{run_ok.stdout}\n{run_ok.stderr}")
                self.assertIn("PARITY: PASS", run_ok.stdout, run_ok.stdout)
                if io_d == "i8_ue8m7":
                    m_cos = re.search(r"cos=([0-9.]+)", run_ok.stdout)
                    self.assertIsNotNone(m_cos, run_ok.stdout)
                    self.assertGreaterEqual(float(m_cos.group(1)), 0.999, run_ok.stdout)

                run_pf = subprocess.run([str(exe_p), "--plant-fault"], capture_output=True, text=True, check=False, timeout=60)
                self.assertEqual(run_pf.returncode, 2, f"--plant-fault ({io_d}): {run_pf.returncode}\n{run_pf.stdout}")

                if io_d == "i8_ue8m7":
                    san = subprocess.run(
                        [sys.executable, str(GPU_DIAG), "sanitize", "--", str(exe_p)],
                        capture_output=True, text=True, check=False, timeout=180,
                    )
                    self.assertEqual(san.returncode, 0, f"4x sanitize failed ({io_d}):\n{san.stdout}\n{san.stderr}")

    def test_03_bundle_llm_dense_and_nvfp4_zero_fp32_prefill_edges(self) -> None:
        with tempfile.TemporaryDirectory(prefix="d31_bnd_") as td:
            for lbl, extra_traits, check_proj_i8 in (
                ("llm_dense_default", None, False),
                ("llm_dense_nvfp4", "weight_quant=nvfp4", True),
            ):
                od = Path(td) / lbl
                m = emit_multirung_bundle(
                    out_dir=od,
                    rungs="r2b_ada",
                    profile="llm_dense",
                    fusion_level="L1",
                    model_traits=extra_traits,
                    verify=False,
                    deep_verify=False,
                    variants="1",
                )
                vb = verify_bundle(od, strict=False)
                self.assertTrue(vb["passed"], f"{lbl} verify_bundle failed: {vb.get('failures')}")
                rs = m["roles_spec"]
                ap_params = {p["name"] for p in rs["attn_prefill"]["c_abi_params"]}
                self.assertIn("d_out_q", ap_params, f"{lbl}: attn_prefill missing d_out_q")
                self.assertIn("d_out_scales", ap_params, f"{lbl}: attn_prefill missing d_out_scales")
                self.assertNotIn("out_f32", ap_params, f"{lbl}: attn_prefill still exposes out_f32")

                pr_params = {p["name"] for p in rs["proj"]["c_abi_params"]}
                if check_proj_i8:
                    self.assertIn("d_out_q", pr_params, f"{lbl}: proj(nvfp4_k16) missing d_out_q")
                    self.assertIn("d_out_scales", pr_params, f"{lbl}: proj(nvfp4_k16) missing d_out_scales")
                    self.assertIn("res_q_in", pr_params, f"{lbl}: proj(nvfp4_k16) missing res_q_in")
                    self.assertIn("res_scales_in", pr_params, f"{lbl}: proj(nvfp4_k16) missing res_scales_in")
                    self.assertNotIn("d_c", pr_params, f"{lbl}: proj(nvfp4_k16) still exposes d_c")

                edges = {
                    (e["mode"], e["from_role"], e["from_param"], e["to_role"], e["to_param"])
                    for e in m["pipeline_graph"]["edges"]
                }
                self.assertIn(("prefill", "attn_prefill", "d_out_q", "proj", "res_q_in"), edges, lbl)
                self.assertIn(("prefill", "attn_prefill", "d_out_scales", "proj", "res_scales_in"), edges, lbl)

    def test_04_templates_hygiene_and_bundle_loc(self) -> None:
        guard_re = re.compile(r"^\s*#\s*(?:if|ifdef|ifndef|elif)\b.*__CUDA_ARCH__", re.MULTILINE)
        for rel in ("templates/backends/cuda/skel_attn_prefill.cuh", "templates/backends/cuda/skel_nvfp4_fp8.cuh"):
            txt = (SKILL_DIR / rel).read_text(encoding="utf-8")
            self.assertIsNone(guard_re.search(txt), rel)
            self.assertNotIn("TODO", txt, rel)
            self.assertNotIn("FIXME", txt, rel)
        bundle_loc = len((SKILL_DIR / "scripts/gpu_diag_lib/codegen_bundle.py").read_text(encoding="utf-8").splitlines())
        self.assertLessEqual(bundle_loc, 1500, f"codegen_bundle.py LOC={bundle_loc} > 1500")


if __name__ == "__main__":
    unittest.main()

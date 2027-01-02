"""Round 5 E3.1 tests: zero-FP32 i8_ue8m7 on imma/fp8_e4m3_b128, omma_sf_nvfp4, tcgen05_utcomma_fp4 + bundle wiring."""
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
    tc.assertEqual(hyg.returncode, 0, f"hygiene failed ({label}):\n{hyg.stdout}\n{hyg.stderr}")
    data = json.loads(out_p.read_text(encoding="utf-8"))
    tc.assertEqual(data["summary"]["dead_helper_count"], 0, f"dead helpers ({label}): {data['dead_helpers']}")
    tc.assertEqual(data["summary"]["duplicate_clones"], 0, f"dup clones ({label}): {data['duplicates']}")
    tc.assertEqual(data["summary"]["fp_mat_errors"], 0, f"fp_mat_errors ({label}): {data['violations']}")


def _check_faial_all(
    cu_p: Path, tc: unittest.TestCase, label: str, *, block: int, params: list[str] | None = None,
) -> None:
    cmd = [sys.executable, str(GPU_DIAG), "faial", str(cu_p), "--mode", "all", "-b", str(block)]
    if params:
        cmd.extend(params)
    fai = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=120)
    tc.assertEqual(fai.returncode, 0, f"faial failed ({label}):\n{fai.stdout}\n{fai.stderr}")


def _check_ptxas_and_sass(
    cu_p: Path, arch: str, max_regs: int, req_ops: list[str], out_dir: Path, tc: unittest.TestCase, label: str,
) -> None:
    ptx = subprocess.run(
        [sys.executable, str(GPU_DIAG), "ptxas-matrix", str(cu_p), "--archs", arch, "--max-regs", str(max_regs)],
        capture_output=True, text=True, check=False, timeout=120,
    )
    tc.assertEqual(ptx.returncode, 0, f"ptxas-matrix failed ({label}):\n{ptx.stdout}\n{ptx.stderr}")
    tc.assertIn("stk=0b", ptx.stdout.replace(" ", "").lower(), ptx.stdout)
    cubin_p = out_dir / f"{cu_p.stem}_{arch}.cubin"
    nvcc = shutil.which("nvcc")
    tc.assertIsNotNone(nvcc, "nvcc not found")
    cc = subprocess.run(
        [str(nvcc), "-cubin", "-O3", "-std=c++20", *nvcc_arch_flags(arch), str(cu_p), "-o", str(cubin_p)],
        capture_output=True, text=True, check=False, timeout=120,
    )
    tc.assertEqual(cc.returncode, 0, f"nvcc -cubin failed ({label}):\n{cc.stderr}")
    sv_out = out_dir / f"sass_{arch}.json"
    sv = subprocess.run(
        [sys.executable, str(GPU_DIAG), "sass-verify", str(cubin_p), "--expect", *req_ops, "--out", str(sv_out)],
        capture_output=True, text=True, check=False, timeout=120,
    )
    tc.assertEqual(sv.returncode, 0, f"sass-verify failed ({label}):\n{sv.stdout}\n{sv.stderr}")


class R5ZeroFp32Fp8Fp4E3Tests(unittest.TestCase):
    def test_01_imma_fp8_e4m3_b128_i8_ue8m7_live_sm89(self) -> None:
        # M1: live RTX 4060 Ti FP64 parity (cos>=0.999), --plant-fault rc=2, 4x sanitize, faial, hygiene.
        dev = probe_live_cuda_device()
        nvcc = shutil.which("nvcc")
        if dev is None or int(dev.get("sm_num") or 0) < 89 or not nvcc:
            self.skipTest("Requires live sm_89+ GPU and nvcc")

        with tempfile.TemporaryDirectory(prefix="e31_fp8_") as td:
            root = Path(td)
            for io_d in ("fp32", "i8_ue8m7"):
                cu_p = root / f"fp8_{io_d}.cu"
                bench_p = root / f"fp8_{io_d}_bench.cu"
                exe_p = root / f"fp8_{io_d}_bench"
                man = run_codegen(
                    op="imma",
                    quant="fp8_e4m3_b128",
                    sm="sm_89",
                    io_dtype=io_d,
                    m_dim=32,
                    n_dim=256,
                    k_dim=512,
                    out_path=cu_p,
                    emit_bench_path=bench_p,
                    verify=True,
                )
                self.assertTrue(man.get("passed"), f"verify failed ({io_d}):\n{json.dumps(man, indent=2)}")
                cu_txt = cu_p.read_text(encoding="utf-8")
                kname = str(man["kernel_name"])
                abi = extract_global_c_abi(cu_txt, kname)
                self.assertIsNotNone(abi, f"Missing ABI for {kname}")
                pnames = [p["name"] for p in (abi or [])]
                if io_d == "i8_ue8m7":
                    self.assertEqual(
                        pnames,
                        [
                            "x_e4m3_u32", "w_fp8_u32", "scale_a", "w_scales",
                            "res_q_in", "res_scales_in",
                            "d_out_q", "d_out_scales",
                            "mix_scale", "m_dim", "n_dim", "k_dim",
                        ],
                    )
                    self.assertNotIn("FP32_BOUNDARY", cu_txt)
                    self.assertNotIn("d_c", pnames)
                    self.assertIn("_i8_ue8m7", kname)
                else:
                    self.assertIn("d_c", pnames)
                    self.assertNotIn("d_out_q", pnames)
                _check_hygiene(cu_p, root / f"hyg_fp8_{io_d}.json", self, f"fp8/{io_d}")
                if io_d == "i8_ue8m7":
                    _check_faial_all(
                        cu_p, self, f"fp8/{io_d}", block=256,
                        params=["-p", "k_dim=512", "-p", "m_dim=32", "-p", "n_dim=256"],
                    )
                cc = subprocess.run(
                    [nvcc, "-O3", "-std=c++20", *nvcc_arch_flags("sm_89"), "-I", str(root), str(bench_p), "-o", str(exe_p)],
                    capture_output=True, text=True, check=False, timeout=120,
                )
                self.assertEqual(cc.returncode, 0, f"nvcc failed ({io_d}):\n{cc.stderr}")
                run_ok = subprocess.run([str(exe_p)], capture_output=True, text=True, check=False, timeout=60)
                self.assertEqual(run_ok.returncode, 0, f"parity failed ({io_d}):\n{run_ok.stdout}\n{run_ok.stderr}")
                self.assertIn("PARITY: PASS", run_ok.stdout)
                if io_d == "i8_ue8m7":
                    m_cos = re.search(r"cos=([0-9.]+)", run_ok.stdout)
                    self.assertIsNotNone(m_cos, run_ok.stdout)
                    self.assertGreaterEqual(float(m_cos.group(1)), 0.999, run_ok.stdout)
                    san = subprocess.run(
                        [sys.executable, str(GPU_DIAG), "sanitize", "--", str(exe_p)],
                        capture_output=True, text=True, check=False, timeout=180,
                    )
                    self.assertEqual(san.returncode, 0, f"4x sanitize failed:\n{san.stdout}\n{san.stderr}")
                run_pf = subprocess.run([str(exe_p), "--plant-fault"], capture_output=True, text=True, check=False, timeout=60)
                self.assertEqual(run_pf.returncode, 2, f"--plant-fault rc={run_pf.returncode}\n{run_pf.stdout}")

    def test_02_rung_isa_omma_sf_nvfp4_i8_ue8m7_sm120a(self) -> None:
        # M2: zero FP32_BOUNDARY & zero d_c, sm_120a ptxas-matrix (0 B stack), sass-verify, faial, hygiene.
        with tempfile.TemporaryDirectory(prefix="e31_omma_") as td:
            root = Path(td)
            for io_d in ("fp32", "i8_ue8m7"):
                cu_p = root / f"omma_{io_d}.cu"
                man = run_codegen(
                    op="rung_isa",
                    quant="omma_sf_nvfp4",
                    sm="sm_120a",
                    io_dtype=io_d,
                    m_dim=16,
                    n_dim=128,
                    k_dim=64,
                    out_path=cu_p,
                    verify=True,
                )
                self.assertTrue(man.get("passed"), f"verify failed ({io_d}):\n{json.dumps(man, indent=2)}")
                cu_txt = cu_p.read_text(encoding="utf-8")
                kname = str(man["kernel_name"])
                abi = extract_global_c_abi(cu_txt, kname)
                self.assertIsNotNone(abi)
                pnames = [p["name"] for p in (abi or [])]
                if io_d == "i8_ue8m7":
                    self.assertEqual(
                        pnames,
                        [
                            "a_fp4", "b_fp4", "sfa_words", "sfb_words",
                            "res_q_in", "res_scales_in",
                            "d_out_q", "d_out_scales",
                            "mix_scale", "m_dim", "n_dim", "k_dim",
                        ],
                    )
                    self.assertNotIn("FP32_BOUNDARY", cu_txt)
                    self.assertNotIn("d_c", pnames)
                    self.assertIn("_i8_ue8m7", kname)
                    _check_hygiene(cu_p, root / f"hyg_omma_{io_d}.json", self, f"omma/{io_d}")
                    _check_ptxas_and_sass(
                        cu_p, "sm_120a", 168, ["omma_sf", "ldsm_mt1616", "zero_spills"], root, self, f"omma/{io_d}",
                    )
                    _check_faial_all(
                        cu_p, self, f"omma/{io_d}", block=32,
                        params=["-p", "k_dim=64", "-p", "m_dim=16", "-p", "n_dim=128"],
                    )
                else:
                    self.assertIn("d_c", pnames)
                    self.assertNotIn("d_out_q", pnames)

    def test_03_rung_isa_tcgen05_utcomma_fp4_i8_ue8m7_sm100a(self) -> None:
        # M3: zero FP32 d_c matrix, CREDUX.MAX.F32 + d_out_q/d_out_scales, sm_100a ptxas-matrix + sass-verify + hygiene.
        with tempfile.TemporaryDirectory(prefix="e31_tcgen_") as td:
            root = Path(td)
            for io_d in ("fp32", "i8_ue8m7"):
                cu_p = root / f"tcgen_{io_d}.cu"
                man = run_codegen(
                    op="rung_isa",
                    quant="tcgen05_utcomma_fp4",
                    sm="sm_100a",
                    io_dtype=io_d,
                    m_dim=32,
                    n_dim=128,
                    k_dim=256,
                    out_path=cu_p,
                    verify=True,
                )
                self.assertTrue(man.get("passed"), f"verify failed ({io_d}):\n{json.dumps(man, indent=2)}")
                cu_txt = cu_p.read_text(encoding="utf-8")
                kname = str(man["kernel_name"])
                abi = extract_global_c_abi(cu_txt, kname)
                self.assertIsNotNone(abi)
                pnames = [p["name"] for p in (abi or [])]
                if io_d == "i8_ue8m7":
                    self.assertEqual(
                        pnames,
                        [
                            "desc_a", "desc_b", "idesc", "tmem_sfa", "tmem_sfb",
                            "scale_a", "row_scales",
                            "d_out_q", "d_out_scales", "d_row_max",
                            "m_dim", "n_dim", "k_tiles",
                        ],
                    )
                    self.assertNotIn("d_c", pnames)
                    self.assertIn("redux.sync.max.NaN.f32", cu_txt)
                    self.assertIn("d_row_max != nullptr", cu_txt)
                    self.assertIn("_i8_ue8m7", kname)
                    _check_hygiene(cu_p, root / f"hyg_tcgen_{io_d}.json", self, f"tcgen/{io_d}")
                    _check_ptxas_and_sass(
                        cu_p, "sm_100a", 128, ["tcgen05_utcmma", "credux_f32", "pdl_gdc", "zero_spills"],
                        root, self, f"tcgen/{io_d}",
                    )
                else:
                    self.assertIn("d_c", pnames)
                    self.assertNotIn("d_out_q", pnames)

    def test_04_bundle_wiring_and_fp8_regime_all_rungs(self) -> None:
        # M4: codegen_bundle.py <= 1500 LOC, i8_ue8m7 wiring on proj(fp8_e4m3_b128), proj_fp4_omma,
        # proj_fp4_tcgen05, plus strict verify_bundle on weight_quant=fp8_e4m3_b128 --rungs all --variants regime.
        bundle_loc = len((SKILL_DIR / "scripts/gpu_diag_lib/codegen_bundle.py").read_text(encoding="utf-8").splitlines())
        self.assertLessEqual(bundle_loc, 1500, f"codegen_bundle.py LOC={bundle_loc} > 1500")

        with tempfile.TemporaryDirectory(prefix="e31_bun_") as td:
            root = Path(td)
            b_bw = root / "llm_bw"
            man_bw = emit_multirung_bundle(
                out_dir=b_bw, rungs="r2b_ada,r4_bw_dc,r5_bw_rtx", profile="llm_dense",
                fusion_level="L1", verify=False, deep_verify=False, variants="1",
            )
            vr_bw = verify_bundle(b_bw, strict=False)
            self.assertTrue(vr_bw["passed"], f"verify_bundle failed (bw):\n{json.dumps(vr_bw, indent=2)}")
            r4_tc = man_bw["roles_spec"]["proj_fp4_tcgen05"]["c_abi_params"]
            r4_names = {p["name"] for p in r4_tc}
            self.assertIn("d_out_q", r4_names)
            self.assertIn("d_out_scales", r4_names)
            self.assertNotIn("d_c", r4_names)
            r5_om = man_bw["roles_spec"]["proj_fp4_omma"]["c_abi_params"]
            r5_names = {p["name"] for p in r5_om}
            self.assertIn("d_out_q", r5_names)
            self.assertIn("d_out_scales", r5_names)
            self.assertNotIn("d_c", r5_names)
            all_edges = {
                (e["from_role"], e["from_param"], e["to_param"])
                for e in (man_bw.get("pipeline_graph") or {}).get("edges") or []
            }
            self.assertTrue(any(fr == "proj_fp4_tcgen05" and fp == "d_out_q" for fr, fp, _ in all_edges), all_edges)
            self.assertTrue(any(fr == "proj_fp4_omma" and fp == "d_out_q" for fr, fp, _ in all_edges), all_edges)

            b_fp8 = root / "llm_fp8"
            man_fp8 = emit_multirung_bundle(
                out_dir=b_fp8, rungs="all", profile="llm_dense",
                fusion_level="L1", model_traits="weight_quant=fp8_e4m3_b128",
                verify=False, deep_verify=False, variants="regime",
            )
            vr_fp8 = verify_bundle(b_fp8, strict=False)
            self.assertTrue(vr_fp8["passed"], f"verify_bundle failed (fp8):\n{json.dumps(vr_fp8, indent=2)}")
            r2b_names = {p["name"] for p in man_fp8["roles_spec"]["proj"]["c_abi_params"]}
            self.assertIn("d_out_q", r2b_names)
            self.assertIn("d_out_scales", r2b_names)
            self.assertNotIn("d_c", r2b_names)
            r2b_projs = [k for k in man_fp8["rungs"]["r2b_ada"]["kernels"] if k.get("role") == "proj"]
            self.assertGreaterEqual(int(r2b_projs[0].get("variant_count") or 0), 2, r2b_projs)
            bms = {
                int((v.get("tile") or {})["bm"])
                for v in (man_fp8["rungs"]["r2b_ada"]["role_tables"].get("proj") or {}).get("variants") or []
                if (v.get("tile") or {}).get("bm") is not None
            }
            self.assertGreaterEqual(len(bms), 2, f"Expected >=2 orthogonal bm tiles for fp8_e4m3_b128: {bms}")


if __name__ == "__main__":
    unittest.main()

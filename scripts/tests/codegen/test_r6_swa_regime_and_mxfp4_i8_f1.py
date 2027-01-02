"""Round 6 F1.1 tests: swa_i8 regime diversity + Blackwell RTX omma_sf_mxfp4 i8_ue8m7."""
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
GPU_DIAG = SCRIPTS_DIR / "gpu_diag.py"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from gpu_diag_lib.codegen_bundle_gate import extract_global_c_abi, verify_bundle  # noqa: E402
from gpu_diag_lib.codegen_multirung import emit_multirung_bundle  # noqa: E402
from gpu_diag_lib.codegen_policy import synthesize_policies  # noqa: E402
from gpu_diag_lib.codegen_tool import render_kernel_source, run_codegen  # noqa: E402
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


def _check_audit_strict_int(cu_p: Path, tc: unittest.TestCase, label: str) -> None:
    aud = subprocess.run(
        [sys.executable, str(GPU_DIAG), "audit", "--src", str(cu_p), "--strict-int"],
        capture_output=True, text=True, check=False, timeout=60,
    )
    tc.assertEqual(aud.returncode, 0, f"audit --strict-int failed ({label}):\n{aud.stdout}\n{aud.stderr}")


def _check_faial_all(
    cu_p: Path, tc: unittest.TestCase, label: str, *, block: int, params: list[str],
) -> None:
    cmd = [sys.executable, str(GPU_DIAG), "faial", str(cu_p), "--mode", "all", "-b", str(block), *params]
    fai = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=120)
    tc.assertEqual(fai.returncode, 0, f"faial failed ({label}):\n{fai.stdout}\n{fai.stderr}")


class R6SwaRegimeAndMxfp4I8F1Tests(unittest.TestCase):
    def test_01_swa_i8_regime_diversity_all_sm80_rungs(self) -> None:
        # M1: config/cuda/candidates.toml flash_alt_quants must include swa_i8.
        with tempfile.TemporaryDirectory(prefix="f11_swa_") as td:
            b_swa = Path(td) / "llm_swa"
            man = emit_multirung_bundle(
                out_dir=b_swa,
                rungs="all",
                profile="llm_dense",
                model_traits="attn=swa",
                variants="regime",
                verify=False,
                deep_verify=False,
            )
            vr = verify_bundle(b_swa, strict=False, profile="llm_dense")
            self.assertTrue(vr["passed"], f"verify_bundle failed (swa):\n{json.dumps(vr, indent=2)}")
            self.assertNotIn("BUNDLE_REGIME_SINGLETON", json.dumps(vr))

            sm80_rungs = [
                rid for rid, rinfo in man["rungs"].items()
                if int(rinfo.get("sm_num") or 0) >= 80
            ]
            self.assertEqual(len(sm80_rungs), 6, f"Expected 6 sm_80+ rungs, got {sm80_rungs}")
            for rid in sm80_rungs:
                rt = (man["rungs"][rid].get("role_tables") or {}).get("attn_prefill") or {}
                variants = rt.get("variants") or []
                self.assertGreaterEqual(
                    len(variants), 2,
                    f"Expected >=2 attn_prefill variants on {rid}, got {variants}",
                )
                cfgs = {
                    (
                        (v.get("launch") or {}).get("threads_per_cta"),
                        (v.get("launch") or {}).get("max_regs"),
                        (v.get("launch") or {}).get("min_blocks_per_sm"),
                    )
                    for v in variants
                }
                self.assertGreaterEqual(
                    len(cfgs), 2,
                    f"Expected >=2 orthogonal attn_prefill configs on {rid}, got {variants}",
                )

    def test_02_r5_bw_rtx_mxfp4_bundle_emits_i8_ue8m7(self) -> None:
        # M2: codegen_bundle.py must wire io_dtype=i8_ue8m7 for omma_sf_mxfp4 on r5_bw_rtx.
        bundle_loc = len((SKILL_DIR / "scripts/gpu_diag_lib/codegen_bundle.py").read_text(encoding="utf-8").splitlines())
        self.assertLessEqual(bundle_loc, 1500, f"codegen_bundle.py LOC={bundle_loc} > 1500")

        with tempfile.TemporaryDirectory(prefix="f11_mxfp4_") as td:
            b_mx = Path(td) / "llm_mxfp4"
            man = emit_multirung_bundle(
                out_dir=b_mx,
                rungs="r5_bw_rtx",
                profile="llm_dense",
                model_traits="weight_quant=mxfp4",
                variants="regime",
                verify=False,
                deep_verify=False,
            )
            vr = verify_bundle(b_mx, strict=False, profile="llm_dense")
            self.assertTrue(vr["passed"], f"verify_bundle failed (mxfp4):\n{json.dumps(vr, indent=2)}")

            om_spec = man["roles_spec"]["proj_fp4_omma"]
            self.assertEqual(om_spec.get("mode"), "omma_sf_mxfp4")
            pnames = {p["name"] for p in om_spec["c_abi_params"]}
            self.assertIn("d_out_q", pnames)
            self.assertIn("d_out_scales", pnames)
            self.assertIn("res_q_in", pnames)
            self.assertIn("res_scales_in", pnames)
            self.assertIn("mix_scale", pnames)
            self.assertNotIn("d_c", pnames)

            all_edges = {
                (e["from_role"], e["from_param"], e["to_param"])
                for e in (man.get("pipeline_graph") or {}).get("edges") or []
            }
            self.assertTrue(
                any(fr == "proj_fp4_omma" and fp == "d_out_q" for fr, fp, _ in all_edges),
                f"Missing proj_fp4_omma.d_out_q edge: {sorted(all_edges)}",
            )

    def test_03_rung_isa_omma_sf_mxfp4_i8_ue8m7_sm120a_ptxas_sass_faial(self) -> None:
        # M3: codegen --op rung_isa --quant omma_sf_mxfp4 --sm sm_120a --io-dtype i8_ue8m7
        # must emit IsNvfp4=false i8_ue8m7 ABI and pass hygiene, ptxas-matrix, sass-verify, faial.
        with self.assertRaises(ValueError):
            run_codegen(
                op="rung_isa",
                quant="omma_sf_mxfp4",
                sm="sm_120a",
                io_dtype="i8_ue8m7",
                m_dim=16,
                n_dim=96,
                k_dim=64,
                verify=False,
            )

        with tempfile.TemporaryDirectory(prefix="f11_omma_mx_") as td:
            root = Path(td)
            for io_d in ("fp32", "i8_ue8m7"):
                cu_p = root / f"omma_mxfp4_{io_d}.cu"
                man = run_codegen(
                    op="rung_isa",
                    quant="omma_sf_mxfp4",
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
                self.assertIsNotNone(abi, f"Missing ABI for {kname}")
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
                    self.assertIn("rung_sm120a_omma_sf_i8_impl<gpu_triage_cg::Policy_", cu_txt)
                    self.assertIn(", false>(", cu_txt)
                    self.assertIn("kind::mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0", cu_txt)
                    _check_hygiene(cu_p, root / f"hyg_omma_mx_{io_d}.json", self, f"omma_mxfp4/{io_d}")
                    _check_audit_strict_int(cu_p, self, f"omma_mxfp4/{io_d}")
                    _check_ptxas_and_sass(
                        cu_p, "sm_120a", 168, ["omma_sf", "ldsm_mt1616", "zero_spills"], root, self, f"omma_mxfp4/{io_d}",
                    )
                    _check_faial_all(
                        cu_p, self, f"omma_mxfp4/{io_d}", block=32,
                        params=["-p", "k_dim=64", "-p", "m_dim=16", "-p", "n_dim=128"],
                    )
                else:
                    self.assertIn("d_c", pnames)
                    self.assertNotIn("d_out_q", pnames)

            # Verify non-standalone include mode (render.py:199) and policy candidate io_dtype (candidates_ops.py:266).
            plan_i8 = synthesize_policies(
                op="rung_isa", quant="omma_sf_mxfp4", sm="sm_120a",
                io_dtype="i8_ue8m7", m_dim=16, n_dim=128, k_dim=64,
            )
            self.assertTrue(plan_i8["candidates"], "expected non-empty omma_sf_mxfp4 candidates")
            for cand in plan_i8["candidates"]:
                self.assertEqual(cand.get("io_dtype"), "i8_ue8m7", f"candidate missing io_dtype: {cand}")
            inc_src = render_kernel_source(
                plan=plan_i8, cand=plan_i8["candidates"][0],
                kernel_name="k_mxfp4_inc_i8", standalone=False,
            )
            self.assertIn("ue8m7_to_f32", inc_src)
            self.assertIn("f32_to_ue8m7", inc_src)
            self.assertIn("quant_f32x4_to_s8x4", inc_src)

            # Verify emitted i8_ue8m7 bench scale hex: 0x7F7F7F7Fu (ue8m0 1.0) for mxfp4, 0x38383838u (ue4m3 1.0) for nvfp4.
            for bench_q, want_hex, forbid_hex in (
                ("omma_sf_mxfp4", "0x7F7F7F7Fu", "0x38383838u"),
                ("omma_sf_nvfp4", "0x38383838u", "0x7F7F7F7Fu"),
            ):
                bench_p = root / f"bench_{bench_q}_i8.cu"
                run_codegen(
                    op="rung_isa",
                    quant=bench_q,
                    sm="sm_120a",
                    io_dtype="i8_ue8m7",
                    m_dim=16,
                    n_dim=128,
                    k_dim=64,
                    emit_bench_path=bench_p,
                    verify=False,
                )
                b_txt = bench_p.read_text(encoding="utf-8")
                self.assertIn(f"hSa(kt, {want_hex}), hSb(kt * 8 * 2, {want_hex})", b_txt)
                self.assertNotIn(forbid_hex, b_txt)

    def test_04_r5_bw_rtx_mxfp4_resid_fp32_retains_d_c(self) -> None:
        # M4: explicit resid=fp32 with weight_quant=mxfp4 on r5_bw_rtx must still emit d_c.
        with tempfile.TemporaryDirectory(prefix="f11_mxfp4_f32_") as td:
            b_f32 = Path(td) / "llm_mxfp4_fp32"
            man = emit_multirung_bundle(
                out_dir=b_f32,
                rungs="r5_bw_rtx",
                profile="llm_dense",
                model_traits="weight_quant=mxfp4,resid=fp32",
                variants="regime",
                verify=False,
                deep_verify=False,
            )
            vr = verify_bundle(b_f32, strict=False, profile="llm_dense")
            self.assertTrue(vr["passed"], f"verify_bundle failed (mxfp4+fp32):\n{json.dumps(vr, indent=2)}")

            om_spec = man["roles_spec"]["proj_fp4_omma"]
            self.assertEqual(om_spec.get("mode"), "omma_sf_mxfp4")
            pnames = {p["name"] for p in om_spec["c_abi_params"]}
            self.assertIn("d_c", pnames)
            self.assertNotIn("d_out_q", pnames)
            self.assertNotIn("d_out_scales", pnames)


if __name__ == "__main__":
    unittest.main()

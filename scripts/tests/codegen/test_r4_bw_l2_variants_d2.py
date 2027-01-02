"""Round 4 D2.1 tests: Blackwell omma_sf/qknorm_plain/L2 regime diversity and zero-FP32 L2 i8_ue8m7."""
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
from gpu_diag_lib.codegen_policy import SUPPORTED_RUNGS, synthesize_policies  # noqa: E402
from gpu_diag_lib.codegen_regime_basis import select_regime_candidates  # noqa: E402
from gpu_diag_lib.codegen_tool import run_codegen  # noqa: E402
from gpu_diag_lib.cuda_caps import probe_live_cuda_device  # noqa: E402
from gpu_diag_lib.ptxas_tool import nvcc_arch_flags  # noqa: E402


def _regime_variants(plan: dict) -> list[dict]:
    return [c for _lbl, c in select_regime_candidates(plan["candidates"], variants_mode="regime", max_variants=6)]


class R4BwL2VariantsD2Tests(unittest.TestCase):
    def test_01_blackwell_omma_sf_qknorm_plain_and_l2_multi_variant_diversity(self) -> None:
        # M1: omma_sf_nvfp4/mxfp4 (r5_bw_rtx), qknorm_plain (all 9 rungs), and L2 compute (sm_80+)
        # must each produce >= 2 genuinely distinct surviving launch geometries under regime selection.
        for q in ("omma_sf_nvfp4", "omma_sf_mxfp4"):
            for sm in ("sm_120a", "sm_121a"):
                pl = synthesize_policies(op="rung_isa", quant=q, sm=sm)
                rv = _regime_variants(pl)
                self.assertGreaterEqual(len(rv), 2, f"{q}@{sm} collapsed: {rv}")
                sigs = {(int(c["threads"]), int(c["max_regs"]), int(c["min_ctas"])) for c in rv}
                self.assertGreaterEqual(len(sigs), 2, f"{q}@{sm} duplicate sigs: {sigs}")

        for rung in SUPPORTED_RUNGS:
            pl_kv = synthesize_policies(op="norm_quant", epilogue="qknorm_rope_kvstore", rung=rung, k_dim=128)
            rv_kv = _regime_variants(pl_kv)
            self.assertGreaterEqual(len(rv_kv), 2, f"qknorm_plain@{rung} collapsed: {rv_kv}")
            self.assertTrue(all(int(c["threads"]) == 32 for c in rv_kv), rv_kv)

            pl_qq = synthesize_policies(op="norm_quant", epilogue="qknorm_rope_q_quant", rung=rung, k_dim=128)
            rv_qq = _regime_variants(pl_qq)
            self.assertGreaterEqual(len(rv_qq), 2, f"qknorm_rope_q_quant@{rung} collapsed: {rv_qq}")
            self.assertTrue(all(int(c["threads"]) == 32 for c in rv_qq), rv_qq)

        for rung in ("r2_ampere_dc", "r2_ampere", "r2b_ada", "r3_hopper", "r4_bw_dc", "r5_bw_rtx"):
            for q, io_d in (
                ("gate_up_act_i8out", "fp32"),
                ("down_resadd_norm", "fp32"),
                ("down_resadd_norm", "i8_ue8m7"),
            ):
                pl = synthesize_policies(op="sublayer_l2", quant=q, io_dtype=io_d, rung=rung)
                rv = _regime_variants(pl)
                self.assertGreaterEqual(len(rv), 2, f"{q}/{io_d}@{rung} collapsed: {rv}")
                self.assertTrue(all(int(c["threads"]) == 128 for c in rv), rv)
                sigs = {(int(c["threads"]), int(c["max_regs"]), int(c["min_ctas"])) for c in rv}
                self.assertGreaterEqual(len(sigs), 2, f"{q}/{io_d}@{rung} duplicate sigs: {sigs}")

        with tempfile.TemporaryDirectory(prefix="cg_r4_d2_reg_") as td:
            od = Path(td) / "l2_all_regime"
            m = emit_multirung_bundle(
                out_dir=od,
                rungs="all",
                profile="llm_dense",
                fusion_level="L2",
                verify=False,
                deep_verify=False,
                variants="regime",
            )
            r5_rt = m["rungs"]["r5_bw_rtx"]["role_tables"]
            self.assertGreaterEqual(len(r5_rt["proj_fp4_omma"]["variants"]), 2, r5_rt["proj_fp4_omma"])
            for rung in ("r2_ampere_dc", "r2_ampere", "r2b_ada", "r3_hopper", "r4_bw_dc", "r5_bw_rtx"):
                rt = m["rungs"][rung]["role_tables"]
                self.assertGreaterEqual(len(rt["l2_gate_up_act"]["variants"]), 2, f"{rung}/l2_gate_up_act")
                self.assertGreaterEqual(len(rt["l2_down_resadd_norm"]["variants"]), 2, f"{rung}/l2_down_resadd_norm")
            vr = verify_bundle(od, strict=False)
            self.assertTrue(vr["passed"], vr["failures"])

    def test_02_l2_down_resadd_norm_i8_ue8m7_bundle_and_pipeline_graph(self) -> None:
        # M2: llm_dense L2 with resid=i8_ue8m7 wires zero-FP32 l2_down_resadd_norm and out_scales->x_scales edge.
        with tempfile.TemporaryDirectory(prefix="cg_r4_d2_pg_") as td:
            od_i8 = Path(td) / "l2_i8"
            m_i8 = emit_multirung_bundle(
                out_dir=od_i8,
                rungs="all",
                profile="llm_dense",
                fusion_level="L2",
                verify=False,
                deep_verify=False,
                variants="1",
            )
            dn_spec = m_i8["roles_spec"]["l2_down_resadd_norm"]
            dn_params = {p["name"]: p["c_type"] for p in dn_spec["c_abi_params"]}
            self.assertEqual(dn_params.get("x_scales"), "const uint16_t*")
            self.assertEqual(dn_params.get("res_q_io"), "uint32_t*")
            self.assertEqual(dn_params.get("res_scales_io"), "uint16_t*")
            self.assertNotIn("res_io", dn_params)
            self.assertNotIn("x_scale", dn_params)
            r2b_sym = m_i8["rungs"]["r2b_ada"]["role_tables"]["l2_down_resadd_norm"]["variants"][0]["symbol"]
            self.assertTrue(r2b_sym.endswith("_i8_ue8m7"), r2b_sym)

            pg = m_i8.get("pipeline_graph") or {}
            edges = pg.get("edges") or []
            edge_set = {(e["mode"], e["from_role"], e["from_param"], e["to_role"], e["to_param"]) for e in edges}
            self.assertIn(("l2", "l2_gate_up_act", "out_q", "l2_down_resadd_norm", "x_q"), edge_set)
            self.assertIn(("l2", "l2_gate_up_act", "out_scales", "l2_down_resadd_norm", "x_scales"), edge_set)

            vr_i8 = verify_bundle(od_i8, strict=False)
            self.assertTrue(vr_i8["passed"], vr_i8["failures"])

            # resid=fp32 preserves original FP32 down_resadd_norm ABI cleanly
            od_f32 = Path(td) / "l2_f32"
            m_f32 = emit_multirung_bundle(
                out_dir=od_f32,
                rungs="r2b_ada",
                profile="llm_dense",
                fusion_level="L2",
                model_traits="resid=fp32",
                verify=False,
                deep_verify=False,
                variants="1",
            )
            f32_params = {p["name"]: p["c_type"] for p in m_f32["roles_spec"]["l2_down_resadd_norm"]["c_abi_params"]}
            self.assertIn("res_io", f32_params)
            self.assertIn("x_scale", f32_params)
            f32_sym = m_f32["rungs"]["r2b_ada"]["role_tables"]["l2_down_resadd_norm"]["variants"][0]["symbol"]
            self.assertNotIn("i8_ue8m7", f32_sym)
            vr_f32 = verify_bundle(od_f32, strict=False)
            self.assertTrue(vr_f32["passed"], vr_f32["failures"])

    def test_03_l2_down_resadd_norm_i8_verify_faial_audit_4x_sanitize_and_fp64_parity(self) -> None:
        # M3/M4: live RTX 4060 Ti codegen --verify (0 spills, 0 B stack, Faial, pure_int audit),
        # FP64 cosine >= 0.999, --plant-fault rc=2, and 4x compute-sanitizer on both i8_ue8m7 and fp32.
        dev = probe_live_cuda_device()
        nvcc = shutil.which("nvcc")
        if dev is None or int(dev.get("sm_num") or 0) < 89 or not nvcc:
            self.skipTest("Requires live sm_89+ GPU and nvcc")

        with tempfile.TemporaryDirectory(prefix="cg_r4_d2_gpu_") as td:
            root = Path(td)
            for io_d in ("i8_ue8m7", "fp32"):
                cu_p = root / f"dn_{io_d}.cu"
                bench_p = root / f"dn_{io_d}_bench.cu"
                exe_p = root / f"dn_{io_d}_bench"
                man = run_codegen(
                    op="sublayer_l2",
                    quant="down_resadd_norm",
                    io_dtype=io_d,
                    rung="r2b_ada",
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
                            "x_q", "x_scales", "w_down_q", "w_down_scale",
                            "res_q_io", "res_scales_io", "gamma", "out_q", "out_scale",
                            "m_dim", "n_dim", "k_dim", "eps",
                        ],
                    )
                    # Zero FP32_BOUNDARY annotations on res_q_io / res_scales_io
                    for ln in cu_txt.splitlines():
                        if "FP32_BOUNDARY" in ln:
                            self.assertNotIn("res_q_io", ln)
                            self.assertNotIn("res_scales_io", ln)
                    self.assertNotIn("l2_down_resadd_norm_impl(", cu_txt)
                    self.assertIn("l2_down_resadd_norm_i8_impl<", cu_txt)
                else:
                    self.assertIn("res_io", pnames)
                    self.assertNotIn("l2_down_resadd_norm_i8_impl(", cu_txt)

                # Hygiene dead=0 and clones=0 check on emitted standalone kernel
                hyg_p = root / f"hyg_{io_d}.json"
                hyg = subprocess.run(
                    [sys.executable, str(GPU_DIAG), "hygiene", str(cu_p), "--strict", "--out", str(hyg_p)],
                    capture_output=True, text=True, check=False, timeout=60,
                )
                self.assertEqual(hyg.returncode, 0, f"hygiene failed for {io_d}:\n{hyg.stdout}\n{hyg.stderr}")
                hyg_data = json.loads(hyg_p.read_text(encoding="utf-8"))
                self.assertEqual(hyg_data["summary"]["dead_helper_count"], 0, f"dead helpers ({io_d}): {hyg_data['dead_helpers']}")
                self.assertEqual(hyg_data["summary"]["duplicate_clones"], 0, f"dup clones ({io_d}): {hyg_data['duplicates']}")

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

    def test_04_skel_graph_sublayer_hygiene_and_isolated_section(self) -> None:
        txt = (SKILL_DIR / "templates" / "backends" / "cuda" / "skel_graph_sublayer.cuh").read_text(encoding="utf-8")
        guard_re = re.compile(r"^\s*#\s*(?:if|ifdef|ifndef|elif)\b.*__CUDA_ARCH__", re.MULTILINE)
        self.assertIsNone(guard_re.search(txt))
        self.assertNotIn("TODO", txt)
        self.assertNotIn("FIXME", txt)
        self.assertIn("// @section:begin l2_down_resadd_norm_i8", txt)
        self.assertIn("// @section:end l2_down_resadd_norm_i8", txt)
        self.assertNotIn("reinterpret_cast<const int8_t*>(res_q_row)", txt)


if __name__ == "__main__":
    unittest.main()

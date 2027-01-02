"""Round 1 connectivity, multi-rung gating, epilogue split, Hadamard auto-wiring, and pipeline_graph tests."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

SKILL_DIR = Path(__file__).resolve().parents[3]
SCRIPTS_DIR = SKILL_DIR / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from gpu_diag_lib.codegen_bundle import _base_compatible, plan_fusion_bundle  # noqa: E402
from gpu_diag_lib.codegen_bundle_gate import verify_bundle  # noqa: E402
from gpu_diag_lib.codegen_codec_registry import resolve_quant_alias  # noqa: E402
from gpu_diag_lib.codegen_multirung import emit_multirung_bundle  # noqa: E402


def _all_step_roles(manifest: dict) -> set[str]:
    steps = (manifest.get("pipeline_graph") or {}).get("steps") or {}
    return {
        str(s.get("role"))
        for mode_steps in steps.values()
        for s in (mode_steps or [])
        if isinstance(s, dict) and s.get("role")
    }


class ConnectivityGraphR1Tests(unittest.TestCase):
    def test_01_l2_all_rungs_does_not_crash_and_gates_sm61(self) -> None:
        # Contract: L2 across all 9 rungs gates l2_graph_while to sm_num>=70 and
        # l2_gate_up_act/l2_down_resadd_norm to sm_num>=80, emitting all 9 rungs cleanly.
        with tempfile.TemporaryDirectory(prefix="cg_r1_l2_") as td:
            od = Path(td) / "l2_all"
            m = emit_multirung_bundle(
                out_dir=od,
                rungs="all",
                profile="llm_dense",
                fusion_level="L2",
                verify=False,
                deep_verify=False,
                variants="1",
            )
            self.assertEqual(len(m["emitted_rungs"]), 9, f"Expected 9 rungs, got {m['emitted_rungs']} skipped={m['skipped_rungs']}")
            self.assertEqual(m["skipped_rungs"], [])
            vr = verify_bundle(od, strict=False)
            self.assertTrue(vr["passed"], vr["failures"])

            self.assertNotIn("l2_graph_while", m["rungs"]["r0_dp4a"]["role_tables"])
            for r in ("r0b_volta", "r1_turing", "r2_ampere_dc", "r2_ampere", "r2b_ada", "r3_hopper", "r4_bw_dc", "r5_bw_rtx"):
                self.assertIn("l2_graph_while", m["rungs"][r]["role_tables"], r)

            for r in ("r0_dp4a", "r0b_volta", "r1_turing"):
                self.assertNotIn("l2_gate_up_act", m["rungs"][r]["role_tables"], r)
                self.assertNotIn("l2_down_resadd_norm", m["rungs"][r]["role_tables"], r)
            for r in ("r2_ampere_dc", "r2_ampere", "r2b_ada", "r3_hopper", "r4_bw_dc", "r5_bw_rtx"):
                self.assertIn("l2_gate_up_act", m["rungs"][r]["role_tables"], r)
                self.assertIn("l2_down_resadd_norm", m["rungs"][r]["role_tables"], r)

            step_roles = _all_step_roles(m)
            for role in ("l2_graph_while", "l2_gate_up_act", "l2_down_resadd_norm"):
                self.assertIn(role, step_roles, f"{role} missing from pipeline_graph.steps")

            self.assertTrue(
                any("l2_graph_while" in n for n in m["rungs"]["r0_dp4a"]["notes"]),
                f"Expected skip note for l2_graph_while on r0_dp4a: {m['rungs']['r0_dp4a']['notes']}",
            )

    def test_02_nvfp4_all_rungs_no_abi_clash(self) -> None:
        # Contract: standalone resolve_quant_alias preserves nvfp4->nvfp4_qmma on sm_89+,
        # while plan_fusion_bundle keeps `proj` uniform on nvfp4_k16 across sm_80+ and
        # emits distinct `proj_nvfp4_qmma` on sm_89+.
        self.assertEqual(resolve_quant_alias("imma", "nvfp4", sm_num=89)[0], "nvfp4_qmma")
        self.assertEqual(resolve_quant_alias("imma", "nvfp4", sm_num=80)[0], "nvfp4_k16")

        with tempfile.TemporaryDirectory(prefix="cg_r1_nvfp4_") as td:
            od = Path(td) / "nvfp4_all"
            m = emit_multirung_bundle(
                out_dir=od,
                rungs="all",
                profile="llm_dense",
                model_traits="weight_quant=nvfp4",
                verify=False,
                deep_verify=False,
                variants="1",
            )
            self.assertEqual(len(m["emitted_rungs"]), 9)
            self.assertEqual(m["roles_spec"]["proj"]["mode"], "nvfp4_k16")
            self.assertIn("proj_nvfp4_qmma", m["roles_spec"])
            self.assertEqual(m["roles_spec"]["proj_nvfp4_qmma"]["mode"], "nvfp4_qmma")

            sm80_rungs = ("r2_ampere_dc", "r2_ampere", "r2b_ada", "r3_hopper", "r4_bw_dc", "r5_bw_rtx")
            proj_shas = {
                m["rungs"][r]["role_tables"]["proj"]["variants"][0]["abi_sha256"]
                for r in sm80_rungs
            }
            self.assertEqual(len(proj_shas), 1, f"proj ABI drifted across sm_80+: {proj_shas}")

            for r in ("r0_dp4a", "r0b_volta", "r1_turing", "r2_ampere_dc", "r2_ampere"):
                self.assertNotIn("proj_nvfp4_qmma", m["rungs"][r]["role_tables"], r)
            for r in ("r2b_ada", "r3_hopper", "r4_bw_dc", "r5_bw_rtx"):
                self.assertIn("proj_nvfp4_qmma", m["rungs"][r]["role_tables"], r)

            vr = verify_bundle(od, strict=False)
            self.assertTrue(vr["passed"], vr["failures"])

    def test_03_sqrelu_geglu_and_hopper_blackwell_swiglu(self) -> None:
        # Contract: proj always keeps linear output; sqrelu_i8out/gelu_i8out live on
        # distinct proj_ffn_act; act_swiglu/act_silu emit under L1 when proj_s4 is absent.
        with tempfile.TemporaryDirectory(prefix="cg_r1_epi_") as td:
            for act, expected_epi in (("sqrelu", "sqrelu_i8out"), ("geglu", "gelu_i8out")):
                od = Path(td) / f"act_{act}"
                m = emit_multirung_bundle(
                    out_dir=od,
                    rungs="r2b_ada",
                    profile="llm_dense",
                    fusion_level="L1",
                    model_traits=f"act={act}",
                    verify=False,
                    deep_verify=False,
                    variants="1",
                )
                proj_params = {p["name"] for p in m["roles_spec"]["proj"]["c_abi_params"]}
                self.assertIn("d_out_q", proj_params, f"{act}: proj lost linear d_out_q: {proj_params}")
                self.assertIn("d_out_scales", proj_params, f"{act}: proj lost d_out_scales: {proj_params}")
                self.assertNotIn("d_out_i8", proj_params, f"{act}: proj contaminated with d_out_i8")

                self.assertIn("proj_ffn_act", m["roles_spec"], f"{act}: missing distinct proj_ffn_act role")
                ffn_params = {p["name"] for p in m["roles_spec"]["proj_ffn_act"]["c_abi_params"]}
                self.assertIn("d_out_i8", ffn_params, f"{act}: proj_ffn_act missing d_out_i8")
                self.assertIn("proj_ffn_act", _all_step_roles(m))

                # Check plan spec directly for out_epilogue separation
                bp = plan_fusion_bundle(rung="r2b_ada", profile="llm_dense", fusion_level="L1", model_traits=f"act={act}")
                by_role = {k["role"]: k for k in bp["kernels"]}
                self.assertEqual(by_role["proj"]["out_epilogue"], "plain")
                self.assertEqual(by_role["proj_ffn_act"]["out_epilogue"], expected_epi)

                edges = (m.get("pipeline_graph") or {}).get("edges") or []
                self.assertTrue(
                    any(e["from_role"] == "proj" and e["to_role"] == "norm_qk_rope_kv" for e in edges),
                    f"{act}: missing proj -> norm_qk_rope_kv edges: {edges}",
                )
                vr = verify_bundle(od, strict=False)
                self.assertTrue(vr["passed"], vr["failures"])

            # Hopper/Blackwell + pre-Ampere L1 SwiGLU & SiLU emission when proj_s4 is absent
            od_sw = Path(td) / "swiglu_l1"
            m_sw = emit_multirung_bundle(
                out_dir=od_sw,
                rungs="r0_dp4a,r0b_volta,r1_turing,r2b_ada,r3_hopper,r4_bw_dc,r5_bw_rtx",
                profile="llm_dense",
                fusion_level="L1",
                model_traits="act=swiglu",
                verify=False,
                deep_verify=False,
                variants="1",
            )
            for r in ("r0_dp4a", "r0b_volta", "r1_turing", "r3_hopper", "r4_bw_dc", "r5_bw_rtx"):
                self.assertIn("act_swiglu", m_sw["rungs"][r]["role_tables"], f"{r} missing act_swiglu under L1")
            self.assertIn("act_swiglu", _all_step_roles(m_sw))
            self.assertNotIn("act_swiglu", m_sw["rungs"]["r2b_ada"]["role_tables"])
            vr_sw = verify_bundle(od_sw, strict=False)
            self.assertTrue(vr_sw["passed"], vr_sw["failures"])

            od_si = Path(td) / "silu_l1"
            m_si = emit_multirung_bundle(
                out_dir=od_si,
                rungs="r2b_ada,r3_hopper",
                profile="llm_dense",
                fusion_level="L1",
                model_traits="act=silu",
                verify=False,
                deep_verify=False,
                variants="1",
            )
            self.assertIn("act_silu", m_si["rungs"]["r3_hopper"]["role_tables"])
            self.assertNotIn("act_silu", m_si["rungs"]["r2b_ada"]["role_tables"])
            self.assertIn("act_silu", _all_step_roles(m_si))

    def test_04_fwht128_and_required_hadamard_auto_producer(self) -> None:
        # Contract: rot=fwht128 wires norm_rot_quant -> proj edges; required Hadamard
        # weight_quant (exl3_bytesum_4b) and kv_codec (k4v2_kv, k3v3_kv) auto-emit a
        # Hadamard producer and pass verify_bundle with 0 BUNDLE_HADAMARD_PRODUCER_MISSING.
        with tempfile.TemporaryDirectory(prefix="cg_r1_had_") as td:
            od_fw = Path(td) / "fwht128"
            m_fw = emit_multirung_bundle(
                out_dir=od_fw,
                rungs="r2b_ada",
                profile="llm_dense",
                fusion_level="L1",
                model_traits="rot=fwht128",
                verify=False,
                deep_verify=False,
                variants="1",
            )
            edges_fw = (m_fw.get("pipeline_graph") or {}).get("edges") or []
            self.assertTrue(
                any(e["from_role"] == "norm_rot_quant" and e["to_role"] == "proj" for e in edges_fw),
                f"Missing norm_rot_quant -> proj edges: {edges_fw}",
            )
            self.assertIn("norm_rot_quant", _all_step_roles(m_fw))
            vr_fw = verify_bundle(od_fw, strict=False)
            self.assertTrue(vr_fw["passed"], vr_fw["failures"])

            for tag, trait in (
                ("exl3", "weight_quant=exl3_bytesum_4b"),
                ("k4v2", "kv_codec=k4v2_kv"),
                ("k3v3", "kv_codec=k3v3_kv"),
            ):
                od = Path(td) / tag
                m = emit_multirung_bundle(
                    out_dir=od,
                    rungs="r2b_ada",
                    profile="llm_dense",
                    fusion_level="L1",
                    model_traits=trait,
                    verify=False,
                    deep_verify=False,
                    variants="1",
                )
                has_prod = any(bool(rs.get("hadamard_producer")) for rs in m["roles_spec"].values())
                self.assertTrue(has_prod, f"{trait}: no role has hadamard_producer=True in {sorted(m['roles_spec'])}")
                vr = verify_bundle(od, strict=False)
                had_errs = [f for f in vr["failures"] if "BUNDLE_HADAMARD_PRODUCER_MISSING" in f]
                self.assertEqual(had_errs, [], f"{trait}: {had_errs}")
                self.assertTrue(vr["passed"], vr["failures"])

    def test_05_resid_fp32_float_float4_edges_and_attn_prefill_graph_safe(self) -> None:
        # Contract: _base_compatible accepts float/float2/float4 vector pointer views,
        # resid=fp32 preserves proj.d_c -> norm_quant.x_in and proj.d_c -> norm_qk_rope_kv.{k_in,v_in},
        # attn_prefill/attn_prefill_dp4a have graph_capture_safe=True, and all core roles
        # appear in pipeline_graph.steps.
        self.assertTrue(_base_compatible("float", "float4"))
        self.assertTrue(_base_compatible("float4", "float"))
        self.assertTrue(_base_compatible("float", "float2"))
        self.assertFalse(_base_compatible("float", "uint32_t"))

        with tempfile.TemporaryDirectory(prefix="cg_r1_fp32_") as td:
            od_f32 = Path(td) / "resid_fp32"
            m_f32 = emit_multirung_bundle(
                out_dir=od_f32,
                rungs="r2b_ada",
                profile="llm_dense",
                fusion_level="L1",
                model_traits="resid=fp32",
                verify=False,
                deep_verify=False,
                variants="1",
            )
            edges = (m_f32.get("pipeline_graph") or {}).get("edges") or []
            edge_triples = {(e["from_role"], e["from_param"], e["to_role"], e["to_param"]) for e in edges}
            self.assertIn(("proj", "d_c", "norm_quant", "x_in"), edge_triples)
            self.assertIn(("proj", "d_c", "norm_qk_rope_kv", "k_in"), edge_triples)
            self.assertIn(("proj", "d_c", "norm_qk_rope_kv", "v_in"), edge_triples)
            self.assertTrue(m_f32["roles_spec"]["attn_prefill"]["graph_capture_safe"])
            vr = verify_bundle(od_f32, strict=False)
            self.assertTrue(vr["passed"], vr["failures"])

            steps_f32 = _all_step_roles(m_f32)
            for role in ("embed_lookup", "lm_head_screen", "gpu_sample", "proj_decode", "proj_splitk", "proj_s4"):
                self.assertIn(role, steps_f32, f"{role} missing from pipeline_graph.steps")

            od_all = Path(td) / "all_rungs_steps"
            m_all = emit_multirung_bundle(
                out_dir=od_all,
                rungs="r0_dp4a,r4_bw_dc,r5_bw_rtx",
                profile="llm_dense",
                fusion_level="L1",
                verify=False,
                deep_verify=False,
                variants="1",
            )
            self.assertTrue(m_all["roles_spec"]["attn_prefill_dp4a"]["graph_capture_safe"])
            self.assertTrue(m_all["roles_spec"]["attn_prefill"]["graph_capture_safe"])
            steps_all = _all_step_roles(m_all)
            for role in ("proj_dp4a", "attn_prefill_dp4a", "proj_fp4_tcgen05", "proj_fp4_omma", "embed_lookup", "gpu_sample", "proj_decode"):
                self.assertIn(role, steps_all, f"{role} missing from pipeline_graph.steps")


if __name__ == "__main__":
    unittest.main()

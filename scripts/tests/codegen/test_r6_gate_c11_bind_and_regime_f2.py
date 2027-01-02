"""Round-6 F2.3 tests: BUNDLE_C11_UNBOUND_PARAM, BUNDLE_UNEXPANDED_TEMPLATE, BUNDLE_REGIME_SINGLETON, and kv_pages vs block_tables."""
from __future__ import annotations

import copy
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path

SKILL_DIR = Path(__file__).resolve().parents[3]
SCRIPTS_DIR = SKILL_DIR / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from gpu_diag_lib.codegen_bundle_gate import verify_bundle  # noqa: E402
from gpu_diag_lib.codegen_multirung import emit_multirung_bundle  # noqa: E402
from gpu_diag_lib.codegen_regime_basis import compute_table_sha256  # noqa: E402


def _clone_bundle_with_override(
    src_dir: Path,
    dst_dir: Path,
    *,
    manifest: dict | None = None,
    file_overrides: dict[str, str] | None = None,
) -> Path:
    overrides = file_overrides or {}
    dst_dir.mkdir(parents=True, exist_ok=True)
    for child in src_dir.iterdir():
        target = dst_dir / child.name
        if child.name == "bundle_manifest.json" and manifest is not None:
            target.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            continue
        if child.name == "common" and any(k.startswith("common/") for k in overrides):
            target.mkdir(parents=True, exist_ok=True)
            for sub in child.iterdir():
                rel = f"common/{sub.name}"
                sub_dst = target / sub.name
                if rel in overrides:
                    sub_dst.write_text(overrides[rel], encoding="utf-8")
                else:
                    sub_dst.symlink_to(sub)
            continue
        target.symlink_to(child)
    return dst_dir


class GateC11BindAndRegimeF2Tests(unittest.TestCase):
    def test_01_all_11_profiles_and_traits_pass_verify_bundle(self) -> None:
        """All 11 turnkey profiles plus key model traits pass verify_bundle with zero false positives."""
        configs = (
            ("autonomous_ring", "r2b_ada", None),
            ("llm_dense", "r2b_ada", None),
            ("llm_diffusion", "r2b_ada", None),
            ("llm_frontier", "r2b_ada", None),
            ("llm_hybrid_gdn", "r2b_ada", None),
            ("llm_mla", "r2b_ada", None),
            ("llm_moe", "r2b_ada", None),
            ("llm_speculative", "r2b_ada", None),
            ("repack", "r2b_ada", None),
            ("train_full", "r2b_ada", None),
            ("vlm", "r2b_ada", None),
            ("llm_dense", "r2b_ada", "attn=swa"),
            ("llm_dense", "r2b_ada", "rot=fwht128"),
            ("llm_dense", "r2b_ada", "rot=kronecker_fwht"),
            ("llm_dense", "r2b_ada", "weight_quant=ptq1_0"),
            ("llm_dense", "r5_bw_rtx", "weight_quant=mxfp4"),
        )
        with tempfile.TemporaryDirectory(prefix="cg_r6_f23_pos_") as td:
            root = Path(td)
            for idx, (prof, rung, traits) in enumerate(configs):
                with self.subTest(profile=prof, rung=rung, traits=traits):
                    bdir = root / f"c{idx}_{prof}"
                    emit_multirung_bundle(
                        out_dir=bdir,
                        rungs=rung,
                        profile=prof,
                        model_traits=traits,
                        variants="regime",
                        verify=False,
                    )
                    res = verify_bundle(bdir, strict=False, profile=prof)
                    self.assertTrue(res["passed"], f"{prof} ({rung}, {traits}) failed: {res['failures']}")

    def test_02_unbound_c11_param_and_template_leak_fail_closed(self) -> None:
        """Deleting va.d_out / fa.d_out_q / na.q_mat triggers BUNDLE_C11_UNBOUND_PARAM; @@...@@ triggers BUNDLE_UNEXPANDED_TEMPLATE."""
        cases = (
            ("llm_mla", None, "va.d_out = sc->d_out_f32;", "attn_verify", "d_out"),
            ("llm_dense", "rot=fwht128", "fa.d_out_q = out_q;", "proj_s4", "d_out_q"),
            ("llm_dense", "rot=kronecker_fwht", "na.q_mat = gamma_ptr;", "norm_rot_quant", "q_mat"),
        )
        with tempfile.TemporaryDirectory(prefix="cg_r6_f23_unbind_") as td:
            root = Path(td)
            for idx, (prof, traits, stmt, role, param) in enumerate(cases):
                with self.subTest(role=role, param=param):
                    bdir = root / f"base_{idx}"
                    emit_multirung_bundle(
                        out_dir=bdir,
                        rungs="r2b_ada",
                        profile=prof,
                        model_traits=traits,
                        variants="regime",
                        verify=False,
                    )
                    exec_txt = (bdir / "common" / "cg_pipeline_exec.c").read_text(encoding="utf-8")
                    self.assertIn(stmt, exec_txt)
                    tampered = exec_txt.replace(stmt, f"/* deleted {stmt} */", 1)
                    mut_dir = _clone_bundle_with_override(
                        bdir,
                        root / f"mut_{idx}",
                        file_overrides={"common/cg_pipeline_exec.c": tampered},
                    )
                    res = verify_bundle(mut_dir, strict=False, profile=prof)
                    self.assertFalse(res["passed"], f"Tampered {role}.{param} must fail verify_bundle")
                    self.assertTrue(
                        any(
                            "BUNDLE_C11_UNBOUND_PARAM" in f and role in f and param in f
                            for f in res["failures"]
                        ),
                        f"Expected BUNDLE_C11_UNBOUND_PARAM for {role}.{param}, got: {res['failures']}",
                    )

            # Template placeholder leak check (preserves existing BUNDLE_PIPELINE_EXEC_TEMPLATE_LEAK too).
            b_base = root / "base_0"
            exec_base = (b_base / "common" / "cg_pipeline_exec.c").read_text(encoding="utf-8")
            leak_dir = _clone_bundle_with_override(
                b_base,
                root / "mut_leak",
                file_overrides={"common/cg_pipeline_exec.c": exec_base + "\n/* @@FAKE_PLACEHOLDER@@ */\n"},
            )
            res_leak = verify_bundle(leak_dir, strict=False, profile="llm_mla")
            self.assertFalse(res_leak["passed"])
            self.assertTrue(
                any("BUNDLE_UNEXPANDED_TEMPLATE" in f for f in res_leak["failures"]),
                f"Expected BUNDLE_UNEXPANDED_TEMPLATE, got: {res_leak['failures']}",
            )
            self.assertTrue(
                any("BUNDLE_PIPELINE_EXEC_TEMPLATE_LEAK" in f for f in res_leak["failures"]),
                f"Expected BUNDLE_PIPELINE_EXEC_TEMPLATE_LEAK preserved, got: {res_leak['failures']}",
            )

    def test_03_inactive_preprocessor_branch_ignored_active_checked(self) -> None:
        """Inactive #if 0 / #if CG_PIPE_HAS_*==0 branches do not trigger false positives; active #if 1 branches do."""
        with tempfile.TemporaryDirectory(prefix="cg_r6_f23_pp_") as td:
            root = Path(td)
            bdir = root / "dense"
            emit_multirung_bundle(
                out_dir=bdir,
                rungs="r2b_ada",
                profile="llm_dense",
                variants="regime",
                verify=False,
            )
            exec_txt = (bdir / "common" / "cg_pipeline_exec.c").read_text(encoding="utf-8")
            inactive_stub = (
                "\n#if 0\n"
                "static void _cg_dead_stub(void) {\n"
                "    CgArgs_proj dead_pa;\n"
                "    memset(&dead_pa, 0, sizeof(dead_pa));\n"
                "    cg_launch_proj(0, 0, 0, 0, &dead_pa);\n"
                "}\n"
                "#endif\n"
                "\n#if CG_PIPE_HAS_NONEXISTENT_FLAG\n"
                "static void _cg_dead_stub2(void) {\n"
                "    CgArgs_proj dead_pa2;\n"
                "    memset(&dead_pa2, 0, sizeof(dead_pa2));\n"
                "    cg_launch_proj(0, 0, 0, 0, &dead_pa2);\n"
                "}\n"
                "#endif\n"
            )
            d_inactive = _clone_bundle_with_override(
                bdir,
                root / "inactive",
                file_overrides={"common/cg_pipeline_exec.c": exec_txt + inactive_stub},
            )
            res_inact = verify_bundle(d_inactive, strict=False, profile="llm_dense")
            self.assertTrue(res_inact["passed"], f"Inactive #if 0 caused false positive: {res_inact['failures']}")

            active_stub = (
                "\n#if 1\n"
                "static void _cg_active_bad(void) {\n"
                "    CgArgs_proj bad_pa;\n"
                "    memset(&bad_pa, 0, sizeof(bad_pa));\n"
                "    cg_launch_proj(0, 0, 0, 0, &bad_pa);\n"
                "}\n"
                "#endif\n"
            )
            d_active = _clone_bundle_with_override(
                bdir,
                root / "active",
                file_overrides={"common/cg_pipeline_exec.c": exec_txt + active_stub},
            )
            res_act = verify_bundle(d_active, strict=False, profile="llm_dense")
            self.assertFalse(res_act["passed"])
            self.assertTrue(
                any("BUNDLE_C11_UNBOUND_PARAM" in f and "bad_pa" in f for f in res_act["failures"]),
                f"Expected BUNDLE_C11_UNBOUND_PARAM on active #if 1 stub, got: {res_act['failures']}",
            )

    def test_04_regime_singleton_enforced_for_all_attn_prefill_and_proj_fp4_omma(self) -> None:
        """Collapsing attn_prefill (swa_i8/mla_i8/flash_i8) or proj_fp4_omma (mxfp4/nvfp4) triggers BUNDLE_REGIME_SINGLETON."""
        cases = (
            ("llm_dense", "r2b_ada", "attn=swa", "attn_prefill"),
            ("llm_mla", "r2b_ada", None, "attn_prefill"),
            ("llm_dense", "r2b_ada", None, "attn_prefill"),
            ("llm_dense", "r5_bw_rtx", "weight_quant=mxfp4", "proj_fp4_omma"),
            ("llm_dense", "r5_bw_rtx", "weight_quant=nvfp4", "proj_fp4_omma"),
        )
        with tempfile.TemporaryDirectory(prefix="cg_r6_f23_reg_") as td:
            root = Path(td)
            for idx, (prof, rung, traits, role) in enumerate(cases):
                with self.subTest(profile=prof, rung=rung, traits=traits, role=role):
                    bdir = root / f"reg_{idx}"
                    emit_multirung_bundle(
                        out_dir=bdir,
                        rungs=rung,
                        profile=prof,
                        model_traits=traits,
                        variants="regime",
                        verify=False,
                    )
                    man = json.loads((bdir / "bundle_manifest.json").read_text(encoding="utf-8"))
                    mut_man = copy.deepcopy(man)
                    rtab = mut_man["rungs"][rung]["role_tables"][role]
                    self.assertGreaterEqual(len(rtab["variants"]), 2, f"{role} baseline should have >=2 variants")
                    rtab["variants"] = [rtab["variants"][0]]
                    rtab["table_sha256"] = compute_table_sha256(rtab["variants"])
                    mut_dir = _clone_bundle_with_override(bdir, root / f"reg_mut_{idx}", manifest=mut_man)
                    res = verify_bundle(mut_dir, strict=False, profile=prof)
                    self.assertFalse(res["passed"])
                    self.assertTrue(
                        any("BUNDLE_REGIME_SINGLETON" in f and f"{rung}/{role}" in f for f in res["failures"]),
                        f"Expected BUNDLE_REGIME_SINGLETON for {rung}/{role}, got: {res['failures']}",
                    )

    def test_05_const_block_tables_edge_optional(self) -> None:
        """Clean llm_dense omits const norm_qk_rope_kv.block_tables edge; injecting it fails BUNDLE_EDGE_CONST_PRODUCER."""
        with tempfile.TemporaryDirectory(prefix="cg_r6_f23_bt_") as td:
            root = Path(td)
            bdir = root / "dense_bt"
            emit_multirung_bundle(
                out_dir=bdir,
                rungs="r2b_ada",
                profile="llm_dense",
                variants="regime",
                verify=False,
            )
            man = json.loads((bdir / "bundle_manifest.json").read_text(encoding="utf-8"))
            bt_edge = [
                e for e in man["pipeline_graph"]["edges"]
                if e.get("from_role") == "norm_qk_rope_kv"
                and e.get("from_param") == "block_tables"
                and e.get("to_role") == "attn_decode"
                and e.get("to_param") == "block_tables"
            ]
            self.assertEqual(bt_edge, [], f"Clean llm_dense must not emit const block_tables edge: {bt_edge}")

            man_bt = copy.deepcopy(man)
            man_bt["pipeline_graph"]["edges"].append({
                "mode": "decode",
                "from_role": "norm_qk_rope_kv",
                "from_param": "block_tables",
                "to_role": "attn_decode",
                "to_param": "block_tables",
                "tensor": "block_tables",
            })
            d_bt = _clone_bundle_with_override(bdir, root / "with_bt", manifest=man_bt)
            res_bt = verify_bundle(d_bt, strict=False, profile="llm_dense")
            self.assertFalse(res_bt["passed"], "Injected const block_tables producer edge must fail")
            self.assertTrue(
                any("BUNDLE_EDGE_CONST_PRODUCER" in f and "block_tables" in f for f in res_bt["failures"]),
                f"Expected BUNDLE_EDGE_CONST_PRODUCER, got: {res_bt['failures']}",
            )

    def test_06_kv_pages_producer_required(self) -> None:
        """Removing norm_qk_rope_kv.kv_pages -> attn_decode.kv_pages fails closed with BUNDLE_EDGE_MISSING_PRODUCER."""
        with tempfile.TemporaryDirectory(prefix="cg_r6_f23_kv_") as td:
            root = Path(td)
            bdir = root / "dense_kv"
            emit_multirung_bundle(
                out_dir=bdir,
                rungs="r2b_ada",
                profile="llm_dense",
                variants="regime",
                verify=False,
            )
            man = json.loads((bdir / "bundle_manifest.json").read_text(encoding="utf-8"))
            kv_edge = [
                e for e in man["pipeline_graph"]["edges"]
                if e.get("from_role") == "norm_qk_rope_kv"
                and e.get("to_role") == "attn_decode"
                and e.get("to_param") == "kv_pages"
            ]
            self.assertTrue(kv_edge, "Baseline llm_dense must have kv_pages edge to remove")

            man_no_kv = copy.deepcopy(man)
            man_no_kv["pipeline_graph"]["edges"] = [
                e for e in man_no_kv["pipeline_graph"]["edges"]
                if not (
                    e.get("from_role") == "norm_qk_rope_kv"
                    and e.get("to_role") == "attn_decode"
                    and e.get("to_param") == "kv_pages"
                )
            ]
            d_no_kv = _clone_bundle_with_override(bdir, root / "no_kv", manifest=man_no_kv)
            res_no_kv = verify_bundle(d_no_kv, strict=False, profile="llm_dense")
            self.assertFalse(res_no_kv["passed"])
            self.assertTrue(
                any(
                    "BUNDLE_EDGE_MISSING_PRODUCER" in f and re.search(r"attn_decode\.kv_pages", f)
                    for f in res_no_kv["failures"]
                ),
                f"Expected BUNDLE_EDGE_MISSING_PRODUCER for attn_decode.kv_pages, got: {res_no_kv['failures']}",
            )


if __name__ == "__main__":
    unittest.main()

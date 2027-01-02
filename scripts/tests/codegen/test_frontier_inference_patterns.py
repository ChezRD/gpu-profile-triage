"""End-to-end tests for frontier LLM & diffusion inference kernels, 9-rung bundles, C11 executors, and live parity."""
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
DIAG_PY = SCRIPTS_DIR / "gpu_diag.py"

if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from gpu_diag_lib.codegen_bundle import plan_fusion_bundle  # noqa: E402
from gpu_diag_lib.cuda_caps import probe_live_cuda_device  # noqa: E402
from gpu_diag_lib.ptxas_tool import nvcc_arch_flags  # noqa: E402

FRONTIER_MODES: tuple[tuple[str, list[str], list[str]], ...] = (
    ("gated_attn_f32", ["--op", "norm_quant", "--epilogue", "gated_attn_sigmoid", "--io-dtype", "fp32", "--sm", "sm_89"], ["--m", "16", "--d", "256", "--iters", "2"]),
    ("gated_attn_i8", ["--op", "norm_quant", "--epilogue", "gated_attn_sigmoid", "--io-dtype", "i8_ue8m7", "--sm", "sm_89"], ["--m", "16", "--d", "256", "--head-shift", "7", "--iters", "2"]),
    ("mhc_sinkhorn", ["--op", "norm_quant", "--epilogue", "mhc_sinkhorn_mix", "--sm", "sm_89"], ["--t", "8", "--n-streams", "4", "--d", "128", "--iters", "2"]),
    ("attn_res_depth", ["--op", "norm_quant", "--epilogue", "attn_res_depth", "--sm", "sm_89"], ["--blocks", "4", "--t", "8", "--d", "128", "--iters", "2"]),
    ("mtp_fuse_f32", ["--op", "norm_quant", "--epilogue", "mtp_fuse_hidden_embed", "--io-dtype", "fp32", "--sm", "sm_89"], ["--t", "8", "--d", "128", "--iters", "2"]),
    ("mtp_fuse_i8", ["--op", "norm_quant", "--epilogue", "mtp_fuse_hidden_embed", "--io-dtype", "i8_ue8m7", "--sm", "sm_89"], ["--t", "8", "--d", "128", "--iters", "2"]),
    ("engram_gate", ["--op", "embed", "--quant", "engram_lookup_gate", "--sm", "sm_89"], ["--t", "8", "--d", "128", "--heads", "4", "--slots", "32", "--iters", "2"]),
    ("dsa_indexer", ["--op", "attn_verify", "--quant", "dsa_indexer", "--sm", "sm_89"], ["--t", "4", "--hi", "4", "--seq", "64", "--d", "32", "--topk", "8", "--iters", "2"]),
    ("dsa_sparse_attn", ["--op", "attn_decode", "--quant", "dsa_sparse_attn", "--sm", "sm_89"], ["--t", "2", "--hq", "8", "--hkv", "2", "--seq", "64", "--topk", "8", "--d", "128", "--iters", "2"]),
    ("kda_decode", ["--op", "gdn_ssm", "--quant", "kda_decode", "--sm", "sm_89"], ["--h", "4", "--d", "32", "--iters", "2"]),
    ("moe_zero_expert", ["--op", "moe_route", "--epilogue", "topk_bias_zero_expert", "--sm", "sm_89"], ["--t", "16", "--e-total", "12", "--e-comp", "8", "--iters", "2"]),
    ("diffusion_unmask", ["--op", "sample", "--quant", "diffusion_unmask_step", "--sm", "sm_89"], ["--b", "2", "--lblk", "8", "--v", "128", "--iters", "2"]),
)


def _run_diag(*args: str, timeout: int = 180) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(DIAG_PY), *args],
        cwd=str(SKILL_DIR),
        check=False,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


class FrontierInferencePatternsTests(unittest.TestCase):
    def test_01_frontier_traits_and_profiles_plan_cleanly(self) -> None:
        bp_f = plan_fusion_bundle(rung="r2b_ada", profile="llm_frontier")
        roles_f = {k["role"] for k in bp_f["kernels"]}
        for req in (
            "gated_attn_sigmoid",
            "recur_kda_decode",
            "dsa_indexer",
            "dsa_sparse_attn",
            "moe_zero_expert_route",
            "mhc_sinkhorn_mix",
            "attn_res_depth",
            "engram_lookup_gate",
            "mtp_fuse_hidden_embed",
        ):
            self.assertIn(req, roles_f, f"Missing `{req}` in llm_frontier bundle roles: {sorted(roles_f)}")

        bp_d = plan_fusion_bundle(rung="r2b_ada", profile="llm_diffusion")
        roles_d = {k["role"] for k in bp_d["kernels"]}
        self.assertIn("diffusion_unmask_step", roles_d)
        self.assertIn("attn_prefill_bidir", roles_d)

        # Trait composition without profile preset
        bp_t = plan_fusion_bundle(
            sm="sm_89",
            model_traits="attn=gated_gqa,recur=kda,moe=zero_expert,resid_arch=attn_res,memory=engram,decode_mode=mtp",
        )
        roles_t = {k["role"] for k in bp_t["kernels"]}
        for req in ("gated_attn_sigmoid", "recur_kda_decode", "moe_zero_expert_route", "attn_res_depth", "engram_lookup_gate", "mtp_fuse_hidden_embed"):
            self.assertIn(req, roles_t)

    def test_02_frontier_and_diffusion_9rung_bundles_verify_and_build_c11(self) -> None:
        with tempfile.TemporaryDirectory(prefix="cg_frontier_9r_") as td:
            tdir = Path(td)
            for prof in ("llm_frontier", "llm_diffusion"):
                bdir = tdir / prof
                r_emit = _run_diag(
                    "codegen", "--rungs", "all", "--profile", prof,
                    "--variants", "regime", "--no-verify", "--emit-bundle", str(bdir),
                )
                self.assertEqual(r_emit.returncode, 0, r_emit.stdout + r_emit.stderr)
                r_ver = _run_diag("bundle-verify", str(bdir), "--no-strict", "--profile", prof)
                self.assertEqual(r_ver.returncode, 0, r_ver.stdout + r_ver.stderr)
                mf = json.loads((bdir / "bundle_manifest.json").read_text(encoding="utf-8"))
                self.assertEqual(len(mf["emitted_rungs"]), 9)
                pg = mf.get("pipeline_graph") or {}
                if prof == "llm_frontier":
                    self.assertIn("frontier", pg.get("steps") or {})
                    self.assertTrue(
                        any(e["from_role"] == "dsa_indexer" and e["to_role"] == "dsa_sparse_attn" for e in pg.get("edges") or []),
                        pg.get("edges"),
                    )
                else:
                    self.assertIn("diffusion", pg.get("steps") or {})
                api_h = (bdir / "common" / "cg_pipeline_api.h").read_text(encoding="utf-8")
                self.assertIn("cg_exec_frontier_layer", api_h)
                self.assertIn("cg_exec_diffusion_block_step", api_h)

            if shutil.which("nvcc") and shutil.which("cmake"):
                r_bld = _run_diag("bundle-build", str(tdir / "llm_frontier"), "--rungs", "r2b_ada")
                self.assertEqual(r_bld.returncode, 0, r_bld.stdout + r_bld.stderr)
                r_fb = _run_diag("bundle-verify", str(tdir / "llm_frontier"), "--no-strict", "--check-fatbins", "--rung", "r2b_ada", "--profile", "llm_frontier")
                self.assertEqual(r_fb.returncode, 0, r_fb.stdout + r_fb.stderr)

    def test_03_all_10_frontier_modes_live_fp64_parity_plant_fault_and_autotune(self) -> None:
        dev = probe_live_cuda_device()
        if dev is None or int(dev.get("sm_num") or 0) < 89 or not shutil.which("nvcc"):
            self.skipTest("Requires live sm_89+ GPU and nvcc")

        with tempfile.TemporaryDirectory(prefix="cg_frontier_live_") as td:
            tdir = Path(td)
            for name, cg_args, run_args in FRONTIER_MODES:
                kp = tdir / f"{name}.cu"
                bp = tdir / f"bench_{name}.cu"
                exe = tdir / f"bench_{name}"
                r_cg = _run_diag("codegen", *cg_args, "--no-verify", "-o", str(kp), "--emit-bench", str(bp))
                self.assertEqual(r_cg.returncode, 0, f"{name}: {r_cg.stdout}\n{r_cg.stderr}")
                r_nv = subprocess.run(
                    ["nvcc", "-O3", "-std=c++20", *nvcc_arch_flags("sm_89"), str(bp), "-o", str(exe)],
                    check=False, capture_output=True, text=True, timeout=60,
                )
                self.assertEqual(r_nv.returncode, 0, f"{name} nvcc:\n{r_nv.stderr}")
                r_run = subprocess.run([str(exe), *run_args], check=False, capture_output=True, text=True, timeout=60)
                self.assertEqual(r_run.returncode, 0, f"{name} parity:\n{r_run.stdout}\n{r_run.stderr}")
                self.assertIn("PARITY: PASS", r_run.stdout, name)
                self.assertIn("BENCH_JSON:", r_run.stdout, name)
                r_pf = subprocess.run([str(exe), *run_args, "--plant-fault"], check=False, capture_output=True, text=True, timeout=60)
                self.assertNotEqual(r_pf.returncode, 0, f"{name} --plant-fault must fail closed!")

            # Live mirrored_ab bundle-autotune on llm_diffusion (exercises diffusion_unmask_step + bidir variants)
            bdir = tdir / "diff_auto"
            r_em = _run_diag(
                "codegen", "--rungs", "r2b_ada", "--profile", "llm_diffusion",
                "--variants", "regime", "--no-verify", "--emit-bundle", str(bdir),
            )
            self.assertEqual(r_em.returncode, 0, r_em.stdout + r_em.stderr)
            r_at = _run_diag(
                "bundle-autotune", str(bdir), "--rung", "r2b_ada", "--rounds", "2",
                "-M", "32", "-N", "1024", "-K", "1024", "--json",
            )
            self.assertEqual(r_at.returncode, 0, r_at.stdout + r_at.stderr)
            at_data = json.loads(r_at.stdout)
            self.assertTrue(at_data.get("passed"))
            roles_at = at_data.get("roles") or {}
            self.assertEqual(roles_at["diffusion_unmask_step"]["source"], "mirrored_ab")
            self.assertGreaterEqual(int(roles_at["diffusion_unmask_step"]["variant_count"]), 3)

    def test_06_blackwell_fp4_priority_and_2x_pipe_model(self) -> None:
        from gpu_diag_lib.codegen_bundle import plan_fusion_bundle
        from gpu_diag_lib.config_loader import load_hw_pipe_model_cfg

        pipes = load_hw_pipe_model_cfg()["pipes"]
        self.assertEqual(float(pipes["r4_bw_dc"]["tc_macs_per_sm_clk_fp4"]), 2.0 * float(pipes["r4_bw_dc"]["tc_macs_per_sm_clk_s8"]))
        self.assertEqual(float(pipes["r5_bw_rtx"]["tc_macs_per_sm_clk_fp4"]), 2.0 * float(pipes["r5_bw_rtx"]["tc_macs_per_sm_clk_s8"]))
        self.assertEqual(float(pipes["r2b_ada"]["tc_macs_per_sm_clk_fp4"]), 0.0)

        p100 = plan_fusion_bundle(sm="sm_100a", profile="llm_frontier")
        fp4_100 = [k for k in p100["kernels"] if k["role"] == "proj_fp4_tcgen05"]
        self.assertEqual(len(fp4_100), 1)
        self.assertEqual(fp4_100[0]["quant"], "tcgen05_utcomma_fp4")
        self.assertNotIn("proj_s4", {k["role"] for k in p100["kernels"]})

        p120 = plan_fusion_bundle(sm="sm_120a", profile="llm_frontier")
        fp4_120 = [k for k in p120["kernels"] if k["role"] == "proj_fp4_omma"]
        self.assertEqual(len(fp4_120), 1)
        self.assertEqual(fp4_120[0]["quant"], "omma_sf_nvfp4")

        p120_mx = plan_fusion_bundle(sm="sm_120a", profile="llm_frontier", model_traits="weight_quant=mxfp4")
        fp4_120_mx = [k for k in p120_mx["kernels"] if k["role"] == "proj_fp4_omma"]
        self.assertEqual(len(fp4_120_mx), 1)
        self.assertEqual(fp4_120_mx[0]["quant"], "omma_sf_mxfp4")

        p89 = plan_fusion_bundle(sm="sm_89", profile="llm_frontier")
        r89 = {k["role"] for k in p89["kernels"]}
        self.assertNotIn("proj_fp4_tcgen05", r89)
        self.assertNotIn("proj_fp4_omma", r89)


if __name__ == "__main__":
    unittest.main()

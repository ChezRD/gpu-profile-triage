"""Phase 7 end-to-end cross-rung CI matrix and fusion-bundle orchestrator tests."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

_TESTS_DIR = Path(__file__).resolve().parent.parent
_SCRIPTS_DIR = _TESTS_DIR.parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from gpu_diag_lib.codegen_bench import render_bench_harness  # noqa: E402
from gpu_diag_lib.codegen_bundle import (  # noqa: E402
    DEFAULT_MODEL_TRAITS,
    emit_fusion_bundle,
    parse_model_traits,
    plan_fusion_bundle,
)
from gpu_diag_lib.codegen_policy import (  # noqa: E402
    _QUANT_MODE_MAP,
    NORM_EPILOGUES,
    SUPPORTED_OPS,
    default_kernel_name,
    synthesize_policies,
    validate_canonical_kernel_name,
)
from gpu_diag_lib.codegen_tool import run_codegen  # noqa: E402
from gpu_diag_lib.env_check import find_nvidia_bin_optional  # noqa: E402
from gpu_diag_lib.ptxas_tool import (  # noqa: E402
    nvcc_arch_flags,
    run_ptxas_matrix,
)
from gpu_diag_lib.sanitize_tool import run_sanitize  # noqa: E402
from gpu_diag_lib.sass_verify import verify_sass_binary  # noqa: E402


def _has_live_gpu() -> bool:
    return find_nvidia_bin_optional("nvcc") is not None and find_nvidia_bin_optional("nvidia-smi") is not None


class CodegenBundleContractTests(unittest.TestCase):
    """Verify `--fusion-level L0|L1|L2`, `--model-traits`, fail-closed rejections, and canonical kernel naming."""

    def test_01_default_kernel_name_canonical_prefixes(self) -> None:
        self.assertEqual(default_kernel_name("rung_isa", 89, "bmma_168256_and", None), "k_r2b_isa_bmma_168256_and")
        self.assertEqual(default_kernel_name("attn_prefill", 89, "flash_i8", None), "k_r2b_attn_prefill_flash_i8")
        self.assertEqual(default_kernel_name("attn_prefill", 61, "dp4a_flash_prefill", None), "k_r0_attn_prefill_dp4a_flash")
        self.assertEqual(default_kernel_name("attn_verify", 89, "k5v5_verify", None), "k_r2b_attn_verify_k5v5")
        self.assertEqual(default_kernel_name("attn_verify", 89, "k5v5_paged_verify", None, kv_pack="paged_4k"), "k_r2b_attn_verify_k5v5_paged_p4k")
        self.assertEqual(default_kernel_name("gdn_ssm", 89, "wy_chunk", None), "k_r2b_gdn_wy_chunk")
        self.assertEqual(default_kernel_name("moe_gemm", 89, "cold_stream", None), "k_r2b_moe_gemm_cold_stream")
        self.assertEqual(default_kernel_name("moe_gemm", 89, "moe_vram_ring_stream", None), "k_r2b_moe_gemm_vram_ring_stream")
        self.assertEqual(default_kernel_name("embed", 89, "embed_quant_lookup", None), "k_r2b_embed_quant_lookup")
        self.assertEqual(default_kernel_name("train_bwd", 89, "ozaki2_crt_gemm", None), "k_r2b_bwd_ozaki2_crt_gemm")
        self.assertEqual(default_kernel_name("train_bwd", 89, "flash_attn_bwd", None), "k_r2b_bwd_flash_attn")
        self.assertEqual(default_kernel_name("train_opt", 89, "adamw_8bit_ue8m7", None), "k_r2b_opt_adamw_8bit_ue8m7")
        self.assertEqual(default_kernel_name("sublayer_l2", 89, "ring_poll_ctrl", None), "k_r2b_graph_ring_poll_ctrl")
        # Every one of the 303 (op, mode) kernel names must satisfy canonical naming with 0 tautologies & valid op token.
        for op_k, modes_d in sorted(_QUANT_MODE_MAP.items()):
            for m_k in sorted(modes_d.keys()):
                kn = default_kernel_name(op_k, 89, m_k, None)
                self.assertEqual(validate_canonical_kernel_name(kn), [], f"{op_k}/{m_k} -> {kn}")
        for ep_k in sorted(NORM_EPILOGUES):
            kn = default_kernel_name("norm_quant", 89, None, ep_k)
            self.assertEqual(validate_canonical_kernel_name(kn), [], f"norm_quant/{ep_k} -> {kn}")
        # Negative fail-closed validator assertions
        self.assertTrue(validate_canonical_kernel_name("k_r2b_embed_embed_lookup"))
        self.assertTrue(validate_canonical_kernel_name("k_r2b_l2_ring_poll_ctrl"))
        self.assertTrue(validate_canonical_kernel_name("BadCamelKernel"))

    def test_02_model_traits_parse_and_fail_closed(self) -> None:
        self.assertEqual(parse_model_traits(None), DEFAULT_MODEL_TRAITS)
        t = parse_model_traits("act=sqrelu,attn=mla,recur=gdn,moe=cold_offload,rot=fwht128,resid=i16_ue8m7")
        self.assertEqual(t["act"], "sqrelu")
        self.assertEqual(t["attn"], "mla")
        self.assertEqual(t["recur"], "gdn")
        self.assertEqual(t["moe"], "cold_offload")
        self.assertEqual(t["rot"], "fwht128")
        self.assertEqual(t["resid"], "i16_ue8m7")
        for bad in ("badentry", "unknown_key=1", "act=relu99", "resid=fp64", "attn=nope"):
            with self.assertRaises(ValueError, msg=f"Should reject `{bad}`"):
                parse_model_traits(bad)

    def test_03_fusion_bundle_levels_and_fail_closed_arch(self) -> None:
        # L2 on sm_89 must disable PDL and advise CUDA Graph WHILE; on sm_90a PDL is legal.
        p89 = plan_fusion_bundle(
            sm="sm_89", fusion_level="L2",
            model_traits="act=swiglu,attn=gqa,recur=gdn,moe=shared_plus_topk,rot=fwht128,resid=i8_ue8m7",
            include_training=True,
        )
        self.assertFalse(p89["autonomy"]["pdl_gdc_enabled"])
        self.assertTrue(p89["autonomy"]["cuda_graph_while_recommended"])
        roles89 = {k["role"] for k in p89["kernels"]}
        self.assertTrue({"proj", "proj_decode", "proj_s4", "attn_decode", "attn_prefill", "attn_verify", "recur_rollback", "moe_router_last_cta", "train_crt_gemm", "train_fp8_bwd", "train_opt_8bit"}.issubset(roles89))

        p90 = plan_fusion_bundle(
            sm="sm_90a", fusion_level="L2",
            model_traits="act=sqrelu,attn=mla,recur=none,moe=cold_offload,rot=kronecker_fwht,resid=i8_ue8m7",
        )
        self.assertTrue(p90["autonomy"]["pdl_gdc_enabled"])
        self.assertTrue(any(k["role"] == "attn_prefill" and k["quant"] == "mla_i8" for k in p90["kernels"]))
        self.assertTrue(any(k["role"] == "moe_gemm_cold" for k in p90["kernels"]))
        # Must NOT emit SwiGLU epilogue when act=sqrelu!
        for k in p90["kernels"]:
            self.assertNotEqual(k.get("out_epilogue"), "silu_i8out")

        # Fail-closed arch/trait rejections
        with self.assertRaises(ValueError):
            plan_fusion_bundle(sm="sm_75", fusion_level="L1", model_traits="attn=mla")
        with self.assertRaises(ValueError):
            plan_fusion_bundle(sm="sm_75", fusion_level="L2", model_traits="moe=shared_plus_topk")
        with self.assertRaises(ValueError):
            plan_fusion_bundle(sm="sm_89", fusion_level="L9")

    def test_04_emit_bundle_writes_ascii_no_ifdef_sources_and_manifest(self) -> None:
        with tempfile.TemporaryDirectory(prefix="gd_bundle_") as td:
            out_dir = Path(td) / "b_sm89"
            man = emit_fusion_bundle(
                out_dir=out_dir,
                sm="sm_89",
                fusion_level="L1",
                model_traits="act=swiglu,attn=swa,recur=gdn,moe=dense_topk,rot=fwht128,resid=i8_ue8m7",
                include_training=True,
                verify=False,
            )
            self.assertTrue(man["passed"])
            self.assertGreaterEqual(man["kernel_count"], 10)
            mf = out_dir / "bundle_manifest.json"
            self.assertTrue(mf.is_file())
            parsed = json.loads(mf.read_text(encoding="utf-8"))
            self.assertEqual(parsed["kind"], "codegen_bundle")
            for k in parsed["kernels"]:
                src = Path(k["path"]).read_text(encoding="utf-8")
                self.assertTrue(src.isascii(), k["path"])
                self.assertNotIn("__CUDA_ARCH__", src, k["path"])
                self.assertNotIn("ftql", src.lower(), k["path"])

    def test_05_all_seven_rungs_plan_without_error(self) -> None:
        for rung in ("r0_dp4a", "r1_turing", "r2_ampere", "r2b_ada", "r3_hopper", "r4_bw_dc", "r5_bw_rtx"):
            bp = plan_fusion_bundle(rung=rung, fusion_level="L1", model_traits="act=swiglu,attn=gqa,resid=i8_ue8m7")
            self.assertGreaterEqual(len(bp["kernels"]), 3, rung)
            pl = synthesize_policies(op=bp["kernels"][0]["op"], sm=bp["sm"], quant=bp["kernels"][0]["quant"])
            self.assertGreaterEqual(len(pl["candidates"]), 1)

    def test_06_zero_bench_generic_stub_across_all_ops(self) -> None:
        total = 0
        for op in SUPPORTED_OPS:
            if op == "norm_quant":
                modes = [(None, ep) for ep in NORM_EPILOGUES]
            elif op == "moe_route":
                modes = [(None, ep) for ep in ("topk_softmax", "topk_sigmoid", "route_dedup_ballot")]
            elif op == "trellis_dp":
                modes = [("vabsdiff4_int", None)]
            else:
                modes = [(q, None) for q in _QUANT_MODE_MAP.get(op, {})]
            for q, ep in modes:
                plan = None
                for tsm in ("sm_89", "sm_61", "sm_70", "sm_75", "sm_90a", "sm_100a", "sm_120a"):
                    try:
                        plan = synthesize_policies(op=op, sm=tsm, quant=q, epilogue=ep)
                        break
                    except ValueError:
                        continue
                self.assertIsNotNone(plan, f"No legal arch for {op} q={q} ep={ep}")
                for cand in plan["candidates"]:
                    kname = default_kernel_name(op, plan["sm_num"], q or ep, None)
                    src = render_bench_harness(
                        plan=plan, cand=cand, kernel_name=kname,
                        kernel_include_name="k.cu", bench_filename="b.cu",
                    )
                    self.assertNotIn("compile+link smoke", src, f"Stub left for {op}/{q or ep}/{cand['name']}")
                    self.assertIn("PARITY:", src, f"Missing PARITY oracle for {op}/{q or ep}/{cand['name']}")
                    total += 1
        self.assertGreaterEqual(total, 472)  # -1 net after pruning spilling q3_k 80r / nvfp4_qmma 96r candidates & adding mxfp4 SwapAB pair
        # Fail-closed unknown op / quant rejection
        with self.assertRaises(ValueError):
            render_bench_harness(
                plan={"op": "unknown_op", "sm": "sm_89", "quant": "x"},
                cand={"threads": 128}, kernel_name="k_bad",
                kernel_include_name="k.cu", bench_filename="b.cu",
            )
        with self.assertRaises(ValueError):
            render_bench_harness(
                plan={"op": "gemv", "sm": "sm_89", "quant": "nope_q"},
                cand={"threads": 128, "rows_per_warp": 1}, kernel_name="k_bad",
                kernel_include_name="k.cu", bench_filename="b.cu",
            )
        for bad_op in ("moe_gemm", "sublayer_l2"):
            with self.assertRaises(ValueError):
                render_bench_harness(
                    plan={"op": bad_op, "sm": "sm_89", "quant": "nope_mode"},
                    cand={"threads": 128}, kernel_name="k_bad",
                    kernel_include_name="k.cu", bench_filename="b.cu",
                )


@unittest.skipUnless(_has_live_gpu(), "Requires live NVIDIA GPU + nvcc")
class CodegenCrossRungMatrixTests(unittest.TestCase):
    """Cross-rung `ptxas-matrix --strict-occ` + `faial` + live `sm_89` verification matrix."""

    def test_01_representative_cross_rung_ptxas_and_faial(self) -> None:
        with tempfile.TemporaryDirectory(prefix="gd_xrm_") as td:
            tdp = Path(td)
            cases = [
                {"op": "rung_isa", "sm": "sm_61", "quant": "dp4a_4row", "archs": ["sm_61", "sm_70", "sm_75"]},
                {"op": "attn_verify", "sm": "sm_89", "quant": "k5v5_verify", "archs": ["sm_61", "sm_70", "sm_75", "sm_80", "sm_86", "sm_89", "sm_90a", "sm_100a", "sm_120a"]},
                {"op": "gdn_ssm", "sm": "sm_89", "quant": "wy_chunk", "archs": ["sm_61", "sm_70", "sm_75", "sm_80", "sm_86", "sm_89", "sm_90a", "sm_100a", "sm_120a"]},
                {"op": "train_bwd", "sm": "sm_89", "quant": "ozaki2_crt_gemm", "archs": ["sm_80", "sm_86", "sm_89", "sm_90a", "sm_100a", "sm_120a"]},
                {"op": "train_opt", "sm": "sm_89", "quant": "adamw_8bit_ue8m7", "archs": ["sm_80", "sm_86", "sm_89", "sm_90a", "sm_100a", "sm_120a"]},
            ]
            for c in cases:
                out_f = tdp / f"{c['op']}_{c['quant']}.cu"
                res = run_codegen(op=c["op"], sm=c["sm"], quant=c["quant"], out_path=out_f, verify=True)
                self.assertTrue(res["passed"], f"codegen failed on {c}: {res}")
                pm = run_ptxas_matrix(out_f, archs=c["archs"], strict_occ=True)
                self.assertTrue(pm["passed"], f"ptxas-matrix --strict-occ failed on {c}: {pm['failures']}")

    def test_02_faial_sync_catches_divergent_named_barrier(self) -> None:
        from gpu_diag_lib.faial_tool import run_faial

        with tempfile.TemporaryDirectory(prefix="gd_fsync_") as td:
            bad = Path(td) / "bad_named_bar.cu"
            bad.write_text(
                '__global__ void bad_named_bar_cnt(int* o) {\n'
                '    if (threadIdx.x < 63) { asm volatile("bar.sync 1, 64;"); }\n'
                '    o[threadIdx.x] = threadIdx.x;\n'
                '}\n',
                encoding="utf-8",
            )
            r_bad = run_faial(bad, mode="sync", block_dim=128)
            self.assertFalse(r_bad["passed"], r_bad)
            self.assertEqual((r_bad.get("sync") or {}).get("verdict"), "DIVERGENT")
            fls = " ".join(r_bad.get("failures") or [])
            self.assertIn("barrier-div", fls)
            self.assertIn("missing-participants", fls)

            good = Path(td) / "good_bar.cu"
            good.write_text(
                '__global__ void good_bar(int* o) {\n'
                '    __syncthreads();\n'
                '    o[threadIdx.x] = threadIdx.x;\n'
                '}\n',
                encoding="utf-8",
            )
            r_good = run_faial(good, mode="sync", block_dim=128)
            self.assertTrue(r_good["passed"], r_good)
            self.assertEqual((r_good.get("sync") or {}).get("verdict"), "PASS")

    def test_03_live_sm89_parity_plant_fault_and_sanitize(self) -> None:
        nvcc = find_nvidia_bin_optional("nvcc")
        self.assertIsNotNone(nvcc)
        specs = [
            {"op": "gemv", "quant": "mxfp4"},
            {"op": "imma", "quant": "mxfp4"},
            {"op": "imma", "quant": "nvfp4_k16", "m_dim": 35, "n_dim": 128, "k_dim": 256},
            {"op": "imma", "quant": "iq4_nl", "m_dim": 69, "n_dim": 128, "k_dim": 256},
            {"op": "norm_quant", "epilogue": "kronecker_fwht_quant"},
            {"op": "moe_route", "epilogue": "route_dedup_ballot"},
            {"op": "lm_head_screen", "quant": "q8_cert"},
            {"op": "attn_prefill", "quant": "mla_i8"},
            {"op": "sublayer_l2", "quant": "gate_up_act_i8out", "m_dim": 5},
            {"op": "rung_isa", "quant": "imma_8816_s8"},
            {"op": "rung_isa", "quant": "transposed_imma_s8", "m_dim": 35, "n_dim": 68, "k_dim": 256},
            {"op": "train_bwd", "quant": "fp8_bwd_2lvl"},
            {"op": "train_bwd", "quant": "rmsnorm_bwd"},
            {"op": "train_bwd", "quant": "cross_entropy_bwd"},
        ]
        with tempfile.TemporaryDirectory(prefix="gd_g8_live_") as td:
            tdp = Path(td)
            for idx, sp in enumerate(specs):
                k_path = tdp / f"k_{idx}.cu"
                b_path = tdp / f"b_{idx}.cu"
                exe_path = tdp / f"b_{idx}"
                res = run_codegen(sm="sm_89", out_path=k_path, emit_bench_path=b_path, verify=False, **sp)
                self.assertTrue(res["passed"], f"codegen failed on {sp}: {res}")
                comp = subprocess.run(
                    [nvcc, "-O3", "-std=c++20", *nvcc_arch_flags("sm_89"), "--default-stream", "per-thread", str(b_path), "-o", str(exe_path)],
                    capture_output=True, text=True, check=False,
                )
                self.assertEqual(comp.returncode, 0, f"nvcc failed on {sp}:\n{comp.stderr}")
                run_ok = subprocess.run([str(exe_path)], capture_output=True, text=True, check=False)
                self.assertEqual(run_ok.returncode, 0, f"parity failed on {sp}:\n{run_ok.stdout}\n{run_ok.stderr}")
                self.assertIn("PARITY: PASS", run_ok.stdout)
                run_pf = subprocess.run([str(exe_path), "--plant-fault"], capture_output=True, text=True, check=False)
                self.assertEqual(run_pf.returncode, 2, f"plant-fault did not return 2 on {sp}: rc={run_pf.returncode}")
                san = run_sanitize([str(exe_path)])
                self.assertTrue(san["passed"], f"sanitize failed on {sp}: {san}")

    def test_04_cross_rung_sass_verify(self) -> None:
        nvcc = find_nvidia_bin_optional("nvcc")
        self.assertIsNotNone(nvcc)
        cases = [
            ({"op": "rung_isa", "sm": "sm_61", "quant": "dp4a_4row"}, ["dp4a_s8"]),
            ({"op": "rung_isa", "sm": "sm_75", "quant": "imma_8832_s4"}, ["imma_8832_s4"]),
            ({"op": "gemv", "sm": "sm_89", "quant": "int8_row"}, ["imma_s8"]),
            ({"op": "imma", "sm": "sm_89", "quant": "int8"}, ["imma_s8"]),
            ({"op": "imma_s4", "sm": "sm_89", "quant": "w4a4"}, ["imma_s4"]),
            ({"op": "attn_prefill", "sm": "sm_89", "quant": "flash_i8"}, ["imma_s8"]),
            ({"op": "rung_isa", "sm": "sm_89", "quant": "bmma_168256_and"}, ["bmma_168256_and"]),
            ({"op": "rung_isa", "sm": "sm_90a", "quant": "wgmma_fp8_ws"}, ["wgmma_mma", "pdl_gdc"]),
            ({"op": "rung_isa", "sm": "sm_100a", "quant": "tcgen05_utcomma_fp4"}, ["tcgen05_utcmma", "credux_f32", "pdl_gdc"]),
            ({"op": "rung_isa", "sm": "sm_120a", "quant": "omma_sf_nvfp4"}, ["omma_sf", "ldsm_mt1616"]),
        ]
        with tempfile.TemporaryDirectory(prefix="gd_g8_sv_") as td:
            tdp = Path(td)
            for idx, (sp, methods) in enumerate(cases):
                k_path = tdp / f"k_{idx}.cu"
                res = run_codegen(out_path=k_path, verify=False, **sp)
                self.assertTrue(res["passed"], f"codegen failed on {sp}: {res}")
                if sp["sm"] == "sm_89":
                    cubin = tdp / f"k_{idx}.cubin"
                    comp = subprocess.run(
                        [nvcc, "-O3", "-std=c++20", "-cubin", *nvcc_arch_flags(sp['sm']), str(k_path), "-o", str(cubin)],
                        capture_output=True, text=True, check=False,
                    )
                    self.assertEqual(comp.returncode, 0, f"cubin build failed on {sp}:\n{comp.stderr}")
                    sv = verify_sass_binary(cubin, [*methods, "zero_spills"])
                    self.assertTrue(sv["passed"], f"sass-verify failed on {sp}/{methods}: {sv}")
                else:
                    pm = run_ptxas_matrix(k_path, archs=[sp["sm"]], strict_occ=False)
                    self.assertTrue(pm["passed"], f"ptxas-matrix failed on {sp}: {pm['failures']}")
                    sv_res = run_codegen(out_path=k_path, verify=True, **sp)
                    self.assertTrue(sv_res["passed"], f"verify+sass-verify failed on {sp}/{methods}: {sv_res}")

    def test_05_live_sm89_ncu_wave_utilization(self) -> None:
        if find_nvidia_bin_optional("ncu") is None and shutil.which("ncu") is None:
            self.skipTest("ncu not installed")
        nvcc = find_nvidia_bin_optional("nvcc")
        self.assertIsNotNone(nvcc)
        diag_py = _SCRIPTS_DIR / "gpu_diag.py"
        with tempfile.TemporaryDirectory(prefix="gd_g8_ncu_") as td:
            tdp = Path(td)
            k_path = tdp / "gemv_i8.cu"
            b_path = tdp / "b_gemv_i8.cu"
            exe_path = tdp / "b_gemv_i8"
            out_base = tdp / "ncu_gemv"
            json_out = tdp / "diag_ncu.json"
            res = run_codegen(op="gemv", sm="sm_89", quant="int8_row", n_dim=4096, k_dim=4096, out_path=k_path, emit_bench_path=b_path, verify=False)
            self.assertTrue(res["passed"], res)
            comp = subprocess.run(
                [nvcc, "-O3", "-std=c++20", *nvcc_arch_flags("sm_89"), "--default-stream", "per-thread", str(b_path), "-o", str(exe_path)],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(comp.returncode, 0, comp.stderr)
            cap = subprocess.run(
                [
                    sys.executable, str(diag_py), "ncu-capture",
                    "-o", str(out_base),
                    "-k", "k_r2b_gemv_int8_row",
                    "-c", "1",
                    "--json-out", str(json_out),
                    "--", str(exe_path), "--layers", "1", "--iters", "2", "--warmup", "1",
                ],
                capture_output=True, text=True, check=False,
            )
            if cap.returncode != 0:
                if "ERR_NVGPUCTRPERM" in (cap.stdout + cap.stderr) or "permission" in (cap.stdout + cap.stderr).lower():
                    self.skipTest(f"ncu performance counters require privileges: {cap.stderr[:200]}")
                self.fail(f"ncu-capture failed rc={cap.returncode}:\n{cap.stdout}\n{cap.stderr}")
            data = json.loads(json_out.read_text(encoding="utf-8"))
            kernels = data.get("kernels") or []
            self.assertGreaterEqual(len(kernels), 1, data)
            k0 = kernels[0]
            hl = k0.get("headline") or k0
            self.assertGreaterEqual(float(hl.get("achieved_occ_pct") or 0.0), 50.0, hl)
            self.assertGreaterEqual(float(hl.get("dram_pct") or 0.0), 70.0, hl)
            self.assertLessEqual(int(hl.get("regs_per_thread") or 999), 64, hl)
            self.assertGreaterEqual(float(hl.get("waves_per_sm") or 0.0), 1.0, hl)


if __name__ == "__main__":
    unittest.main()

"""Wave, cross-rung, Split-K, Stream-K, epilogue, and part-dtype policy contract tests."""
from __future__ import annotations

import tempfile
from pathlib import Path

from gpu_diag_lib.codegen_policy import (
    synthesize_policies,
)
from gpu_diag_lib.codegen_tool import render_kernel_source


class CodegenPolicyGatesMixin:
    def test_33_vram_cap_streamk_merge_and_bn64_swapab(self) -> None:
        """VRAM cap, `plan_streamk_merge`, `cg_plan_streamk_merge`, and BN=64 SwapAB (imma & imma_s4)."""
        from gpu_diag_lib.codegen_wave import plan_streamk_merge, render_wave_host_helpers_cpp

        # Stream-K merge metadata & C++ helper
        sk_off = plan_streamk_merge(64, 68, 2)
        self.assertFalse(sk_off["enabled"])
        sk_on = plan_streamk_merge(80, 68, 2)
        self.assertTrue(sk_on["enabled"])
        self.assertEqual(sk_on["tail_tiles"], 12)
        self.assertEqual(sk_on["merge_cta_count"], 68)
        self.assertEqual(sk_on["steady_tiles"], 0)
        cpp = render_wave_host_helpers_cpp(op="imma", sm_num=89, bm=64, bn=64, bk=64, scale_word_k=128)
        self.assertIn("cg_plan_streamk_merge", cpp)
        self.assertIn("CgStreamkPlan", cpp)

        # VRAM budget caps Split-K and Split-KV with explicit warning
        with self.assertRaises(ValueError):
            synthesize_policies(op="imma", sm="sm_89", quant="int8", vram_gb=0.0)
        pl_sk = synthesize_policies(
            op="imma", sm="sm_89", quant="int8", m_dim=32, n_dim=4096, k_dim=4096,
            sm_count=34, split_k="auto", vram_gb=0.01,
        )
        self.assertEqual(pl_sk["device_geom"]["vram_gb"], 0.01)
        self.assertLessEqual(pl_sk["wave_plan"]["n_splits"], 2)
        self.assertTrue(any("VRAM budget" in w for w in pl_sk["warnings"]), pl_sk["warnings"])
        self.assertEqual(pl_sk["candidates"][0]["bn"], 64)
        self.assertIn("streamk_plan", pl_sk["wave_plan"])

        pl_kv = synthesize_policies(
            op="attn_decode", sm="sm_89", quant="k5v4_kv",
            batch_size=1, n_kv_heads=4, n_q_heads=32, k_dim=32768,
            sm_count=34, split_kv="auto", vram_gb=0.0005,
        )
        self.assertTrue(any("VRAM budget" in w for w in pl_kv["warnings"]), pl_kv["warnings"])

        # BN=64 SwapAB synthesized for imma and imma_s4 on M<=64 plain fp32, NOT on silu_i8out/fwht128_out
        for q in ("int4_g128", "int8"):
            pl_i = synthesize_policies(op="imma", sm="sm_89", quant=q, m_dim=32, n_dim=4096, k_dim=4096)
            self.assertEqual(pl_i["candidates"][0]["bn"], 64)
            pl_fw = synthesize_policies(op="imma", sm="sm_89", quant=q, out_epilogue="fwht128_out", m_dim=32, n_dim=4096, k_dim=4096)
            self.assertEqual(pl_fw["candidates"][0]["bn"], 128)
        for q in ("w4a4", "w2a4", "w158a4", "w158a8_dual", "w4a4_keeper"):
            pl_s4 = synthesize_policies(op="imma_s4", sm="sm_89", quant=q, m_dim=32, n_dim=4096, k_dim=4096)
            self.assertEqual(pl_s4["candidates"][0]["bn"], 64)
            src = render_kernel_source(plan=pl_s4, cand=pl_s4["candidates"][0], kernel_name=pl_s4["kernel_name"], standalone=True)
            self.assertIn("kBn = 64", src)
            self.assertNotIn("__CUDA_ARCH__", src)

    def test_34_sm75_imma_s4_sm120_vabsdiff4_and_sm61_gemv_4row(self) -> None:
        """sm_75 IMMA.8832.S4 in imma_s4, sm_120a vabsdiff4 guard in trellis_dp, sm_61 4-row GEMV."""
        from gpu_diag_lib.codegen_tool import run_codegen

        p75 = synthesize_policies(op="imma_s4", sm="sm_75", quant="w4a4", k_dim=64)
        self.assertEqual(p75["candidates"][0]["engine"], "imma_s4_sm75")
        self.assertTrue(any("has_tensor_cores_live" in w for w in p75["warnings"]))
        p120 = synthesize_policies(op="trellis_dp", sm="sm_120a", epilogue="vabsdiff4_int", states=16, steps=8)
        self.assertEqual(p120["candidates"][0]["sm_num"], 120)
        self.assertTrue(any("vabsdiff4" in w and "byte_sum_u8x4" in w for w in p120["warnings"]))
        p61 = synthesize_policies(op="gemv", sm="sm_61", quant="q8_0p")
        self.assertEqual(p61["candidates"][0]["rows_per_warp"], 4)
        self.assertLessEqual(p61["candidates"][0]["max_regs"], 64)
        p61_p2 = synthesize_policies(op="gemv", sm="sm_61", quant="nvfp4")
        self.assertTrue(any("4-row" in w for w in p61_p2["warnings"]))
        with tempfile.TemporaryDirectory(prefix="gd_g3_") as td:
            td_p = Path(td)
            r75 = run_codegen(op="imma_s4", sm="sm_75", quant="w4a4", m_dim=16, n_dim=64, k_dim=64, out_path=td_p / "k75.cu", emit_bench_path=td_p / "b75.cu", verify=True)
            self.assertTrue(r75["passed"], f"sm_75 imma_s4 verify failed: {r75['attempts']}")
            self.assertIn("cg_bench_max_rel_u32_gemm", (td_p / "b75.cu").read_text(encoding="utf-8"))
            r120 = run_codegen(op="trellis_dp", sm="sm_120a", epilogue="vabsdiff4_int", states=16, steps=8, out_path=td_p / "k120.cu", verify=True)
            self.assertTrue(r120["passed"], f"sm_120a trellis_dp verify failed: {r120['attempts']}")
            r61 = run_codegen(op="gemv", sm="sm_61", quant="q8_0p", out_path=td_p / "k61.cu", verify=True)
            self.assertTrue(r61["passed"], f"sm_61 gemv verify failed: {r61['attempts']}")
            # Without artificial -maxrregcount=64 on 2-arg __launch_bounds__(128,8), ptxas 12.4 gives r4=40r (75% occ cliff) vs r2=32r (100% occ).
            self.assertEqual(r61["selected_policy"]["rows_per_warp"], 2)
            self.assertEqual(r61["attempts"][1]["ptxas"]["occupancy_pct"], 100.0)

    def test_35_nvfp4_2limb_f16_and_macro128(self) -> None:
        """nvfp4_2limb_f16 (sm_80..89, M<=4) & nvfp4_macro128 (Pure-INT IMMA.16832) fail-closed & hygiene."""
        with self.assertRaises(ValueError):
            synthesize_policies(op="imma", sm="sm_90a", quant="nvfp4_2limb_f16", m_dim=1, k_dim=128)
        with self.assertRaises(ValueError):
            synthesize_policies(op="imma", sm="sm_89", quant="nvfp4_2limb_f16", m_dim=8, k_dim=128)
        with self.assertRaises(ValueError):
            synthesize_policies(op="imma", sm="sm_75", quant="nvfp4_macro128", m_dim=8, k_dim=128)
        p2l = synthesize_policies(op="imma", sm="sm_89", quant="nvfp4_2limb_f16", m_dim=4, k_dim=256)
        self.assertEqual(p2l["candidates"][0]["engine"], "modern_nvfp4_2limb_f16")
        pm = synthesize_policies(op="imma", sm="sm_89", quant="nvfp4_macro128", m_dim=16, k_dim=256)
        self.assertEqual(pm["candidates"][0]["engine"], "modern_nvfp4_macro128")
        for pl in (p2l, pm):
            src = render_kernel_source(plan=pl, cand=pl["candidates"][0], kernel_name=pl["kernel_name"], standalone=True)
            self.assertTrue(src.isascii())
            self.assertNotIn("__CUDA_ARCH__", src)

    def test_36_flash_s4_verify_splitkv_gdn_ozaki2_moe_ring(self) -> None:
        """attn_prefill/flash_s4, attn_verify Split-KV, gdn_ssm/wy_chunk_ozaki2+split_dv, moe_gemm MoeSplitPlaneRing."""
        for bad in (
            {"op": "attn_prefill", "sm": "sm_75", "quant": "flash_s4", "head_dim": 64},
            {"op": "attn_prefill", "sm": "sm_90a", "quant": "flash_s4", "head_dim": 64},
            {"op": "attn_prefill", "sm": "sm_120a", "quant": "flash_s4", "head_dim": 64},
            {"op": "attn_prefill", "sm": "sm_89", "quant": "flash_s4", "head_dim": 32},
            {"op": "gdn_ssm", "sm": "sm_89", "quant": "wy_chunk_ozaki2", "k_dim": 30},
        ):
            with self.assertRaises(ValueError):
                synthesize_policies(**bad)
        p_s4 = synthesize_policies(op="attn_prefill", sm="sm_89", quant="flash_s4", head_dim=64)
        self.assertIn("mma_s4_m16n8k64", render_kernel_source(plan=p_s4, cand=p_s4["candidates"][0], kernel_name=p_s4["kernel_name"], standalone=True))
        p_ver = synthesize_policies(op="attn_verify", sm="sm_89", quant="k5v5_verify", split_kv="auto", batch_invariant=True, split_size=512, k_dim=2048, head_dim=64)
        self.assertTrue(p_ver["split_active"])
        self.assertEqual(p_ver["wave_plan"]["n_splits"], 4)
        s_ver = render_kernel_source(plan=p_ver, cand=p_ver["candidates"][0], kernel_name=p_ver["kernel_name"], standalone=True)
        self.assertIn("attn_verify_split_stage1_impl", s_ver)
        self.assertIn("attn_verify_split_reduce_impl", s_ver)
        p_gdn = synthesize_policies(op="gdn_ssm", sm="sm_89", quant="delta_decode", sm_count=34, n_q_heads=8, n_kv_heads=8, head_dim=128)
        self.assertEqual(p_gdn["candidates"][0]["threads"], 32)
        self.assertEqual(p_gdn["wave_plan"]["split_dv"], 4)
        p_wy = synthesize_policies(op="gdn_ssm", sm="sm_89", quant="wy_chunk_ozaki2")
        s_wy = render_kernel_source(plan=p_wy, cand=p_wy["candidates"][0], kernel_name=p_wy["kernel_name"], standalone=True)
        self.assertIn("int32_t s_mat", s_wy)
        self.assertNotIn("// OZAKI_FP32_BOUNDARY", s_wy)
        p_moe = synthesize_policies(op="moe_gemm", sm="sm_89", quant="cold_stream")
        s_moe = render_kernel_source(plan=p_moe, cand=p_moe["candidates"][0], kernel_name=p_moe["kernel_name"], standalone=True)
        self.assertIn("struct MoeSplitPlaneRing", s_moe)
        for pl in (p_s4, p_ver, p_gdn, p_wy, p_moe):
            src = render_kernel_source(plan=pl, cand=pl["candidates"][0], kernel_name=pl["kernel_name"], standalone=True)
            self.assertTrue(src.isascii())
            self.assertNotIn("__CUDA_ARCH__", src)

    def test_37_ozaki3_and_fp8_bwd_splitk(self) -> None:
        """train_bwd/ozaki3_gemm (s8/u8 + ESC) and deterministic 2-step Split-K on fp8_bwd_2lvl."""
        with self.assertRaises(ValueError):
            synthesize_policies(op="train_bwd", sm="sm_75", quant="ozaki3_gemm")
        with self.assertRaises(ValueError):
            synthesize_policies(op="train_bwd", sm="sm_89", quant="ozaki2_crt_gemm", split_k="2")
        p_oz3 = synthesize_policies(op="train_bwd", sm="sm_89", quant="ozaki3_gemm")
        s_oz3 = render_kernel_source(plan=p_oz3, cand=p_oz3["candidates"][0], kernel_name=p_oz3["kernel_name"], standalone=True)
        self.assertIn("mma_s8u8_m16n8k32", s_oz3)
        self.assertIn("mma_u8u8_m16n8k32", s_oz3)
        self.assertFalse(any(".satfinite" in ln for ln in s_oz3.splitlines() if "mma.sync" in ln))
        p_sk = synthesize_policies(op="train_bwd", sm="sm_89", quant="fp8_bwd_2lvl", split_k="2", m_dim=32, n_dim=32, k_dim=256)
        self.assertTrue(p_sk["split_active"])
        s_sk = render_kernel_source(plan=p_sk, cand=p_sk["candidates"][0], kernel_name=p_sk["kernel_name"], standalone=True)
        self.assertIn("train_fp8_bwd_splitk_reduce_impl", s_sk)
        for src in (s_oz3, s_sk):
            self.assertTrue(src.isascii())
            self.assertNotIn("__CUDA_ARCH__", src)

    def test_38_qknorm_conv1d_l1_epis_and_sublayer_l2(self) -> None:
        """qknorm_rope_kvstore, conv1d_silu_quant, 5 L1 epilogues on imma/imma_s4, and sublayer_l2 bundle."""
        from gpu_diag_lib.codegen_bundle import plan_fusion_bundle

        for bad in (
            {"op": "norm_quant", "sm": "sm_89", "epilogue": "qknorm_rope_kvstore", "k_dim": 96},
            {"op": "sublayer_l2", "sm": "sm_61", "quant": "cuda_graph_while"},
            {"op": "imma", "sm": "sm_89", "quant": "int8", "out_epilogue": "sqrelu_i8out", "n_dim": 64},
            {"op": "imma_s4", "sm": "sm_89", "quant": "w4a4", "out_epilogue": "argmax_partial", "split_k": "2"},
        ):
            with self.assertRaises(ValueError):
                synthesize_policies(**bad)
        for kw in (
            {"op": "norm_quant", "sm": "sm_89", "epilogue": "qknorm_rope_kvstore", "k_dim": 128},
            {"op": "norm_quant", "sm": "sm_89", "epilogue": "conv1d_silu_quant", "k_dim": 128},
            {"op": "sublayer_l2", "sm": "sm_89", "quant": "cuda_graph_while"},
            {"op": "sublayer_l2", "sm": "sm_89", "quant": "gate_up_act_i8out", "n_dim": 256, "k_dim": 128},
            {"op": "sublayer_l2", "sm": "sm_89", "quant": "down_resadd_norm", "n_dim": 256, "k_dim": 128},
            {"op": "imma", "sm": "sm_89", "quant": "int8", "out_epilogue": "resadd", "io_dtype": "i8_ue8m7", "m_dim": 128, "n_dim": 256, "k_dim": 256},
            {"op": "imma", "sm": "sm_89", "quant": "int8", "out_epilogue": "sqrelu_i8out", "m_dim": 128, "n_dim": 256, "k_dim": 256},
            {"op": "imma", "sm": "sm_89", "quant": "int8", "out_epilogue": "gelu_i8out", "m_dim": 128, "n_dim": 256, "k_dim": 256},
            {"op": "imma", "sm": "sm_89", "quant": "int8", "out_epilogue": "i8_o8", "m_dim": 128, "n_dim": 256, "k_dim": 256},
            {"op": "imma", "sm": "sm_89", "quant": "int8", "out_epilogue": "argmax_partial", "m_dim": 128, "n_dim": 256, "k_dim": 256},
            {"op": "imma_s4", "sm": "sm_89", "quant": "w4a4", "out_epilogue": "sqrelu_i8out", "m_dim": 128, "n_dim": 256, "k_dim": 256},
        ):
            pl = synthesize_policies(**kw)
            src = render_kernel_source(plan=pl, cand=pl["candidates"][0], kernel_name=pl["kernel_name"], standalone=True)
            self.assertTrue(src.isascii())
            self.assertNotIn("__CUDA_ARCH__", src)
            if kw.get("out_epilogue") in ("sqrelu_i8out", "gelu_i8out", "i8_o8", "argmax_partial"):
                self.assertIn(pl["candidates"][0]["engine"], ("swapab", "imma_s4"))
        b_l2 = plan_fusion_bundle(sm="sm_89", fusion_level="L2", model_traits="act=sqrelu,norm=qk_norm")
        roles = {k["role"] for k in b_l2["kernels"]}
        self.assertTrue({"l2_graph_while", "l2_gate_up_act", "l2_down_resadd_norm", "norm_qk_rope_kv"}.issubset(roles), roles)
        proj_spec = next(k for k in b_l2["kernels"] if k["role"] == "proj")
        self.assertEqual(proj_spec["out_epilogue"], "plain")
        ffn_act_spec = next(k for k in b_l2["kernels"] if k["role"] == "proj_ffn_act")
        self.assertEqual(ffn_act_spec["out_epilogue"], "sqrelu_i8out")
        s4_spec = next(k for k in b_l2["kernels"] if k["role"] == "proj_s4")
        self.assertEqual(s4_spec["out_epilogue"], "sqrelu_i8out")

    def test_39_streamk_policy_and_fail_closed(self) -> None:
        from gpu_diag_lib.codegen_wave import parse_split_mode, plan_split_k

        self.assertEqual(parse_split_mode("streamk", "--split-k", 10, allow_streamk=True), "streamk")
        with self.assertRaises(ValueError):
            parse_split_mode("streamk", "--split-k", 10, allow_streamk=False)
        for bad_kw in (
            {"op": "imma_s4", "sm": "sm_89", "quant": "w4a4", "m_dim": 256, "n_dim": 4096, "k_dim": 1024, "split_k": "streamk"},
            {"op": "imma", "sm": "sm_89", "quant": "int8", "m_dim": 256, "n_dim": 4096, "k_dim": 1024, "split_k": "streamk", "d_m_ptr": True},
            {"op": "imma", "sm": "sm_89", "quant": "int8", "m_dim": 256, "n_dim": 4096, "k_dim": 1024, "split_k": "streamk", "batch_invariant": True},
            {"op": "imma", "sm": "sm_89", "quant": "int8", "m_dim": 256, "n_dim": 4096, "k_dim": 1024, "split_k": "streamk", "out_epilogue": "fwht128_out"},
            {"op": "imma", "sm": "sm_89", "quant": "int8", "m_dim": 256, "n_dim": 4096, "k_dim": 1024, "split_k": "streamk", "io_dtype": "i8_ue8m7"},
            {"op": "imma", "sm": "sm_75", "quant": "int8", "m_dim": 256, "n_dim": 4096, "k_dim": 1024, "split_k": "streamk"},
            {"op": "imma", "sm": "sm_89", "quant": "q4_k", "m_dim": 256, "n_dim": 4096, "k_dim": 1024, "split_k": "streamk"},
        ):
            with self.assertRaises(ValueError, msg=str(bad_kw)):
                synthesize_policies(**bad_kw)
        # Tight exact max_parts bound, 2-stage divisor=10 (SK-2w vs SK-1w), eta_SM=1.0 zero-materialization gate.
        from gpu_diag_lib.codegen_wave import streamk_merge_divisor
        self.assertEqual(streamk_merge_divisor(89, two_stage=False), 2)
        self.assertEqual(streamk_merge_divisor(89, two_stage=True), 10)
        sk_tail = plan_split_k(m_dim=256, n_dim=5120, k_dim=4096, bm=128, bn=128, bk=64, sm_num=89, scale_word_k=0, sm_count=34, ctas_per_sm=2, mode="streamk")
        self.assertEqual((sk_tail["streamk_plan"]["steady_tiles"], sk_tail["streamk_plan"]["rem_tiles"], sk_tail["streamk_plan"]["launch_ctas"], sk_tail["streamk_plan"]["max_parts"]), (68, 12, 68, 7))
        self.assertEqual(sk_tail["streamk_plan"]["mode"], "sk_1w")
        self.assertGreater(sk_tail["mat_penalty"]["dram_roundtrip_bytes"], 0)
        sk_mid = plan_split_k(m_dim=640, n_dim=4096, k_dim=8192, bm=128, bn=128, bk=64, sm_num=89, scale_word_k=0, sm_count=34, ctas_per_sm=2, mode="streamk")
        # g0=160 fills 160/170=94.1% >= 0.90 of the N_SM=34 wave quantum -> pure DP (0 d_part materialization).
        self.assertEqual((sk_mid["streamk_plan"]["steady_tiles"], sk_mid["streamk_plan"]["rem_tiles"], sk_mid["streamk_plan"]["max_parts"]), (160, 0, 1))
        self.assertEqual((sk_mid["streamk_plan"]["mode"], sk_mid["mat_penalty"]["d_part_bytes"]), ("dp_eta_sm_saturated", 0))
        sk_1w_w2 = plan_split_k(m_dim=640, n_dim=3840, k_dim=8192, bm=128, bn=128, bk=64, sm_num=89, scale_word_k=0, sm_count=34, ctas_per_sm=2, mode="streamk")
        self.assertEqual((sk_1w_w2["streamk_plan"]["steady_tiles"], sk_1w_w2["streamk_plan"]["rem_tiles"], sk_1w_w2["streamk_plan"]["mode"]), (136, 14, "sk_1w"))
        sk_2w = plan_split_k(m_dim=256, n_dim=4480, k_dim=4096, bm=128, bn=128, bk=64, sm_num=89, scale_word_k=0, sm_count=34, ctas_per_sm=2, mode="streamk")
        self.assertEqual((sk_2w["streamk_plan"]["steady_tiles"], sk_2w["streamk_plan"]["rem_tiles"], sk_2w["streamk_plan"]["mode"]), (0, 70, "sk_2w"))
        sk_102 = plan_split_k(m_dim=256, n_dim=6528, k_dim=4096, bm=128, bn=128, bk=64, sm_num=89, scale_word_k=0, sm_count=34, ctas_per_sm=2, mode="streamk")
        self.assertEqual((sk_102["streamk_plan"]["steady_tiles"], sk_102["streamk_plan"]["rem_tiles"], sk_102["mat_penalty"]["d_part_bytes"]), (102, 0, 0))
        self.assertEqual(sk_102["streamk_plan"]["mode"], "dp_eta_sm_saturated")
        sk_exact = plan_split_k(m_dim=256, n_dim=4352, k_dim=1024, bm=128, bn=128, bk=64, sm_num=89, scale_word_k=0, sm_count=34, ctas_per_sm=2, mode="streamk")
        self.assertEqual((sk_exact["streamk_plan"]["steady_tiles"], sk_exact["streamk_plan"]["rem_tiles"]), (68, 0))
        sk_1c = plan_split_k(m_dim=128, n_dim=256, k_dim=64, bm=128, bn=128, bk=64, sm_num=89, scale_word_k=0, sm_count=34, ctas_per_sm=2, mode="streamk")
        self.assertEqual(sk_1c["streamk_plan"]["max_parts"], 1)
        sk_6c = plan_split_k(m_dim=128, n_dim=384, k_dim=384, bm=128, bn=128, bk=64, sm_num=89, scale_word_k=0, sm_count=34, ctas_per_sm=2, mode="streamk")
        self.assertEqual(sk_6c["streamk_plan"]["max_parts"], 6)
        pl = synthesize_policies(op="imma", sm="sm_89", quant="int8", m_dim=640, n_dim=4096, k_dim=1024, split_k="streamk", sm_count=34)
        src = render_kernel_source(plan=pl, cand=pl["candidates"][0], kernel_name=pl["kernel_name"], standalone=True)
        self.assertTrue(src.isascii())
        self.assertNotIn("__CUDA_ARCH__", src)
        self.assertIn("SwapModeStreamK", src)
        self.assertIn("swapab_streamk_reduce_impl", src)
        # cta_swizzle_group_m may appear in the unified impl solely under `if constexpr (!Mode::kStreamK)`.
        pos = src.find("cta_swizzle_group_m")
        while pos != -1:
            self.assertIn("if constexpr (!Mode::kStreamK)", src[max(0, pos - 120) : pos])
            pos = src.find("cta_swizzle_group_m", pos + 1)
        self.assertNotIn("atomicAdd", src)
        self.assertNotRegex(src, r"\bred\.(?:global|shared|add|max|min)\b")

    def test_40_part_dtype_and_include_mode_tags(self) -> None:
        from gpu_diag_lib.codegen_wave import PART_BYTES_PER_EL, PART_DTYPES, plan_split_k

        self.assertEqual(PART_DTYPES, ("fp32", "i16_ue8m7", "i8_ue8m7", "q15_16"))
        self.assertEqual(PART_BYTES_PER_EL["fp32"], 4.0)
        self.assertEqual(PART_BYTES_PER_EL["q15_16"], 4.0)
        self.assertAlmostEqual(PART_BYTES_PER_EL["i16_ue8m7"], 2.0 + 2.0 / 128.0)
        self.assertAlmostEqual(PART_BYTES_PER_EL["i8_ue8m7"], 1.0 + 2.0 / 128.0)
        kw_sk = {"m_dim": 64, "n_dim": 1024, "k_dim": 4096, "bm": 64, "bn": 128, "bk": 64, "sm_num": 89, "scale_word_k": 0, "sm_count": 34, "ctas_per_sm": 2, "mode": "4"}
        p_fp32 = plan_split_k(**kw_sk, part_dtype="fp32")
        p_i16 = plan_split_k(**kw_sk, part_dtype="i16_ue8m7")
        p_i8 = plan_split_k(**kw_sk, part_dtype="i8_ue8m7")
        self.assertGreater(p_fp32["mat_penalty"]["d_part_bytes"], p_i16["mat_penalty"]["d_part_bytes"])
        self.assertGreater(p_i16["mat_penalty"]["d_part_bytes"], p_i8["mat_penalty"]["d_part_bytes"])

        # 6 fail-closed rejections for non-fp32 Split-K partial buffers.
        for bad_kw in (
            {"op": "imma", "sm": "sm_89", "quant": "int8", "m_dim": 256, "n_dim": 4096, "k_dim": 1024, "split_k": "streamk", "part_dtype": "i8_ue8m7"},
            {"op": "imma", "sm": "sm_89", "quant": "int8", "m_dim": 128, "n_dim": 512, "k_dim": 4096, "split_k": "off", "part_dtype": "i8_ue8m7"},
            {"op": "imma", "sm": "sm_89", "quant": "int8", "m_dim": 128, "n_dim": 512, "k_dim": 4096, "split_k": "1", "part_dtype": "i8_ue8m7"},
            {"op": "imma_s4", "sm": "sm_89", "quant": "w4a4", "m_dim": 64, "n_dim": 512, "k_dim": 4096, "split_k": "2", "part_dtype": "i8_ue8m7"},
            {"op": "imma", "sm": "sm_89", "quant": "int8", "m_dim": 64, "n_dim": 192, "k_dim": 4096, "split_k": "2", "part_dtype": "i8_ue8m7"},
            {"op": "imma", "sm": "sm_89", "quant": "int8", "m_dim": 64, "n_dim": 512, "k_dim": 4096, "split_k": "2", "batch_invariant": True, "part_dtype": "i8_ue8m7"},
        ):
            with self.assertRaises(ValueError, msg=str(bad_kw)):
                synthesize_policies(**bad_kw)

        # Active UE8M7 Split-K emits thin adapter reusing SwapEpi_staged + dequant_vec4; BN=64 suppressed.
        for pd, eb in (("i16_ue8m7", "true, false, 2>"), ("i8_ue8m7", "true, false, 1>")):
            pl = synthesize_policies(op="imma", sm="sm_89", quant="int8", m_dim=64, n_dim=512, k_dim=4096, split_k="4", part_dtype=pd)
            self.assertEqual(pl["part_dtype"], pd)
            self.assertTrue(all(int(c["bn"]) == 128 for c in pl["candidates"]), pl["candidates"])
            src = render_kernel_source(plan=pl, cand=pl["candidates"][0], kernel_name=pl["kernel_name"], standalone=True)
            self.assertTrue(src.isascii())
            self.assertNotIn("__CUDA_ARCH__", src)
            self.assertIn("SwapEpiSplitkPartUe8m7", src)
            self.assertIn("swapab_splitk_reduce_group128_ue8m7_impl", src)
            self.assertIn("PartCodec::dequant_vec4", src)
            self.assertIn(eb, src)

        # auto saturation (g0 >= wave_slots) keeps dynamic runtime Split-K wrapper with rec n_splits=1 and 0 d_part penalty.
        pl_sat = synthesize_policies(op="imma", sm="sm_89", quant="int8", m_dim=1024, n_dim=4096, k_dim=4096, split_k="auto", part_dtype="i8_ue8m7")
        self.assertEqual(pl_sat["wave_plan"]["n_splits"], 1)
        self.assertEqual(pl_sat["wave_plan"]["mat_penalty"]["d_part_bytes"], 0)
        self.assertEqual(pl_sat["wave_plan"]["mat_penalty"]["materializations"], 0)
        src_sat = render_kernel_source(plan=pl_sat, cand=pl_sat["candidates"][0], kernel_name=pl_sat["kernel_name"], standalone=True)
        self.assertIn("rec=1", src_sat)
        self.assertIn("SwapEpiSplitkPartUe8m7", src_sat)

        # --include-mode regression checks for train_opt and swapab primitive tags.
        pl_opt = synthesize_policies(op="train_opt", sm="sm_89", quant="adamw_fused", k_dim=1024)
        src_opt_inc = render_kernel_source(plan=pl_opt, cand=pl_opt["candidates"][0], kernel_name=pl_opt["kernel_name"], standalone=False)
        self.assertIn("fast_sqrt_f32", src_opt_inc)
        pl_sw = synthesize_policies(op="imma", sm="sm_89", quant="int8", m_dim=512, n_dim=512, k_dim=512)
        src_sw_inc = render_kernel_source(plan=pl_sw, cand=pl_sw["candidates"][0], kernel_name=pl_sw["kernel_name"], standalone=False)
        for fn in ("fast_rcp_f32", "warp_max_f32", "fast_sqrelu_f32", "fast_gelu_f32"):
            self.assertIn(fn, src_sw_inc)

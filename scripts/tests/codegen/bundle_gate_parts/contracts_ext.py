"""Embed/sample/spec, legacy dp4a, autonomous ring, C11 launcher API, training, vision, and strict gates (15..22)."""
from __future__ import annotations

import copy
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from .common import (
    ENGINE_KERNEL_CONTRACT,
    GPU_DIAG,
    RUNG_CAPABILITY_DAG,
    SCRIPTS_DIR,
    _make_variant,
    _rehash_variant,
    compute_table_sha256,
    emit_multirung_bundle,
    isa_features_to_mask,
    select_cold_variant,
    synthesize_policies,
    verify_bundle,
)


class ContractsExtMixin:
    def test_15_embed_sample_spec_and_norm_contracts(self) -> None:
        """Quantized embed, 0-D2H sampler + LogitRectifier, spec_accept_reject invariants, LayerNorm, and residual_bias_cast."""
        from gpu_diag_lib.codegen_codec_registry import ENGINE_KERNEL_CONTRACT, build_role_codec_contracts
        from gpu_diag_lib.codegen_tool_parts.render import render_kernel_source

        cap = next(c for c in ENGINE_KERNEL_CONTRACT if c["capability"] == "gpu_autonomy_embed_sample_spec_glue")
        self.assertEqual(cap["status"], "implemented")

        # 1. Portability, zero __CUDA_ARCH__, graph_capture_safe, and required ABI symbols across sm_61/sm_89/sm_120a
        cases = [
            ("embed", "embed_quant_lookup", None, "fp32", ("token_ids", "table_bytes", "y_out", "fmt")),
            ("embed", "embed_quant_lookup", None, "i16_ue8m7", ("token_ids", "y_scales", "uint2*")),
            ("embed", "embed_quant_lookup", None, "i8_ue8m7", ("token_ids", "y_scales", "uint32_t*")),
            ("sample", "sample_topkp_minp", None, "fp32", ("rng_seed", "rectifier_script_mask", "rectifier_hesit_mask", "philox_4x32_10_u01")),
            ("spec_ctrl", "spec_accept_reject", None, "fp32", ("d_m_ptr", "d_update_coarse_kv", "d_fault_code", "d_indexer_rollback_pos", "d_eos_seen", "d_b_in", "d_tree_m")),
            ("norm_quant", None, "layernorm_quant", "fp32", ("gamma", "beta", "inv_std")),
            ("norm_quant", None, "residual_bias_cast", "fp32", ("d_h", "d_h_shift", "BlockQ81Pre", "make_block_q8_1_pre")),
        ]
        for sm in ("sm_61", "sm_89", "sm_120a"):
            for op_name, qm, epi, io_d, req_toks in cases:
                pl = synthesize_policies(op=op_name, sm=sm, quant=qm, epilogue=epi, io_dtype=io_d, k_dim=256)
                self.assertTrue(build_role_codec_contracts(pl)["graph_capture_safe"], f"{op_name}/{qm or epi}")
                src = render_kernel_source(plan=pl, cand=pl["candidates"][0], kernel_name=pl["kernel_name"], standalone=True)
                self.assertTrue(src.isascii())
                self.assertNotIn("__CUDA_ARCH__", src)
                for tok in req_toks:
                    self.assertIn(tok, src, f"Missing `{tok}` in {op_name}/{qm or epi} @ {sm}")

        # 2. Fail-closed parameter validation
        with self.assertRaises(ValueError):
            synthesize_policies(op="embed", sm="sm_89", quant="embed_quant_lookup", io_dtype="i16_ue8m7", k_dim=64)
        with self.assertRaises(ValueError):
            synthesize_policies(op="sample", sm="sm_89", quant="sample_topkp_minp", io_dtype="i8_ue8m7")
        with self.assertRaises(ValueError):
            synthesize_policies(op="sample", sm="sm_89", quant="sample_topkp_minp", threads=512)
        with self.assertRaises(ValueError):
            synthesize_policies(op="spec_ctrl", sm="sm_89", quant="spec_accept_reject", io_dtype="i16_ue8m7")
        with self.assertRaises(ValueError):
            synthesize_policies(op="norm_quant", sm="sm_89", epilogue="residual_bias_cast", k_dim=64)

        # 3. bundle-verify --profile llm_dense and llm_speculative accept real emitted roles
        with tempfile.TemporaryDirectory(prefix="cg_autonomy_prof_") as td:
            bdir = Path(td)
            b_res = emit_multirung_bundle(
                out_dir=bdir,
                rungs="r0_dp4a,r2b_ada",
                op="embed",
                quant="embed_quant_lookup",
                io_dtype="i8_ue8m7",
                k_dim=256,
                verify=False,
                deep_verify=False,
            )
            self.assertTrue(b_res["passed"], b_res)
            r_miss = verify_bundle(bdir, strict=False, profile="llm_dense")
            self.assertFalse(r_miss["passed"])
            self.assertTrue(any("gpu_sample" in f for f in r_miss["failures"]), r_miss["failures"])
            b_dense = Path(td) / "dense_real"
            p_dense = subprocess.run(
                [sys.executable, str(GPU_DIAG), "codegen", "--emit-bundle", str(b_dense), "--rungs", "r2b_ada", "--profile", "llm_dense", "--json"],
                capture_output=True,
                text=True,
                check=False,
                timeout=300,
            )
            self.assertEqual(p_dense.returncode, 0, p_dense.stderr + p_dense.stdout)
            r_dense = verify_bundle(b_dense, strict=True, profile="llm_dense")
            self.assertTrue(r_dense["passed"], r_dense["failures"])
            # Negative check: llm_dense bundle does not satisfy llm_mla
            self.assertFalse(verify_bundle(b_dense, strict=False, profile="llm_mla")["passed"])
            # Extended rung CLI flags `r0b_volta` and `r2_ampere_dc`
            for rr, exp_sm in (("r0b_volta", "sm_70"), ("r2_ampere_dc", "sm_80")):
                p_rr = subprocess.run(
                    [sys.executable, str(GPU_DIAG), "codegen", "--op", "gemv", "--quant", "int4_g128", "--rung", rr, "--no-verify", "--json"],
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=60,
                )
                self.assertEqual(p_rr.returncode, 0, p_rr.stderr + p_rr.stdout)
                self.assertEqual(json.loads(p_rr.stdout)["sm"], exp_sm)

    def test_16_legacy_dp4a_gemm_and_flash_prefill_contracts(self) -> None:
        """Legacy sm_61/sm_70 tiled dp4a GEMM and FlashPrefill contracts, ISA tags, fail-closed guards, and bundle."""
        import re

        from gpu_diag_lib.codegen_codec_registry import ENGINE_KERNEL_CONTRACT, build_role_codec_contracts
        from gpu_diag_lib.codegen_regime_basis import infer_required_isa_features
        from gpu_diag_lib.codegen_tool_parts.render import render_kernel_source
        from gpu_diag_lib.sass_verify import SASS_METHOD_SIGNATURES

        cap = next(c for c in ENGINE_KERNEL_CONTRACT if c["capability"] == "legacy_sm61_sm70_prefill_and_gemm")
        self.assertEqual(cap["status"], "implemented")

        # 1. Required ISA features stay strictly ["dp4a"] across legacy and modern SMs (never imma_s8 / cp_async)
        for sm_n in (61, 70, 89, 120):
            self.assertEqual(infer_required_isa_features(op="imma", quant="dp4a_tiled_gemm", sm_num=sm_n, engine="dp4a_tiled"), ["dp4a"])
            self.assertEqual(infer_required_isa_features(op="attn_prefill", quant="dp4a_flash_prefill", sm_num=sm_n), ["dp4a"])

        # 2. Standalone rendering stays ASCII-clean, zero __CUDA_ARCH__, zero .evict_first on sm_61/sm_70, float4 coalesced d_o
        for sm in ("sm_61", "sm_70", "sm_89"):
            pl_g = synthesize_policies(op="imma", sm=sm, quant="dp4a_tiled_gemm")
            self.assertTrue(build_role_codec_contracts(pl_g)["graph_capture_safe"])
            src_g = render_kernel_source(plan=pl_g, cand=pl_g["candidates"][0], kernel_name=pl_g["kernel_name"], standalone=True)
            self.assertTrue(src_g.isascii())
            self.assertNotIn("__CUDA_ARCH__", src_g)
            self.assertIn("dp4a_swz64", src_g)
            self.assertIn("row_scales", src_g)
            if sm in ("sm_61", "sm_70"):
                self.assertNotIn(".evict_first", src_g)

            for hd, sc in ((64, "ue8m7"), (128, "ue5m3"), (256, "f16"), (512, "e8m0")):
                pl_p = synthesize_policies(op="attn_prefill", sm=sm, quant="dp4a_flash_prefill", head_dim=hd, scale_fmt=sc)
                src_p = render_kernel_source(plan=pl_p, cand=pl_p["candidates"][0], kernel_name=pl_p["kernel_name"], standalone=True)
                self.assertTrue(src_p.isascii())
                self.assertNotIn("__CUDA_ARCH__", src_p)
                self.assertIn("reinterpret_cast<float4*>(d_o", src_p)
                if sm in ("sm_61", "sm_70"):
                    self.assertNotIn(".evict_first", src_p)

        # 3. Distinct SASS signatures: dp4a_s8 stays strict against IMAD.WIDE; dp4a_s8_sm70 allows pointer IMAD.WIDE while forbidding HMMA
        s61_sig = SASS_METHOD_SIGNATURES["dp4a_s8"]
        s70_sig = SASS_METHOD_SIGNATURES["dp4a_s8_sm70"]
        self.assertTrue(any(re.search(p, "IMAD.WIDE R8, R3, R6, R30 ;") for p in s61_sig["forbid_any"]))
        self.assertFalse(any(re.search(p, "IMAD.WIDE R8, R3, R6, R30 ;") for p in s70_sig["forbid_any"]))
        self.assertTrue(any(re.search(p, "HMMA.884.F32.F32 R4, R2, R6, R4 ;") for p in s70_sig["forbid_any"]))
        self.assertTrue(any(re.search(p, "IDP.4A.S8.S8 R4, R2, R6, R4 ;") for p in s70_sig["require_any"]))

        # 4. Fail-closed parameter and arch validation
        for sm in ("sm_60", "sm_52"):
            with self.assertRaises(ValueError):
                synthesize_policies(op="imma", sm=sm, quant="dp4a_tiled_gemm")
        with self.assertRaises(ValueError):
            synthesize_policies(op="imma", sm="sm_61", quant="int8")
        with self.assertRaises(ValueError):
            synthesize_policies(op="imma", sm="sm_61", quant="dp4a_tiled_gemm", k_dim=66)
        with self.assertRaises(ValueError):
            synthesize_policies(op="imma", sm="sm_61", quant="dp4a_tiled_gemm", split_k="2")
        with self.assertRaises(ValueError):
            synthesize_policies(op="imma", sm="sm_61", quant="dp4a_tiled_gemm", io_dtype="i8_ue8m7")
        with self.assertRaises(ValueError):
            synthesize_policies(op="attn_prefill", sm="sm_61", quant="dp4a_flash_prefill", head_dim=96)
        with self.assertRaises(ValueError):
            synthesize_policies(op="attn_prefill", sm="sm_75", quant="flash_i8", head_dim=128)

        # 5. Legacy bundle emits proj_dp4a + attn_prefill(dp4a_flash_prefill) cleanly with ["dp4a"] caps
        with tempfile.TemporaryDirectory(prefix="cg_legacy_dp4a_") as td:
            bdir = Path(td)
            b_res = emit_multirung_bundle(
                out_dir=bdir,
                rungs="r0_dp4a,r0b_volta",
                fusion_level="L0",
                verify=False,
                deep_verify=False,
            )
            self.assertTrue(b_res["passed"], b_res)
            man = json.loads((bdir / "bundle_manifest.json").read_text(encoding="utf-8"))
            for rname in ("r0_dp4a", "r0b_volta"):
                rtabs = man["rungs"][rname]["role_tables"]
                self.assertIn("proj_dp4a", rtabs)
                self.assertIn("attn_prefill_dp4a", rtabs)
                self.assertEqual(rtabs["proj_dp4a"]["variants"][0]["required_isa_features"], ["dp4a"])
                self.assertEqual(rtabs["attn_prefill_dp4a"]["variants"][0]["required_isa_features"], ["dp4a"])
            b_ver = verify_bundle(bdir, strict=False)
            self.assertTrue(b_ver["passed"], b_ver["failures"])

    def test_17_autonomous_ring_and_moe_vram_stream_contracts(self) -> None:
        """Autonomous ring controllers and VRAM MoE stream contracts, shared-header merge, fail-closed checks, and multi-rung bundle."""
        from gpu_diag_lib.codegen_codec_registry import ENGINE_KERNEL_CONTRACT, build_role_codec_contracts
        from gpu_diag_lib.codegen_tool_parts.render import render_kernel_source, render_shared_header_and_kernel

        cap = next(c for c in ENGINE_KERNEL_CONTRACT if c["capability"] == "autonomous_vram_ring_and_detached_graph")
        self.assertEqual(cap["status"], "implemented")

        # 1. Standalone and shared-header rendering across sm_61 / sm_70 / sm_89
        for op, q in (("sublayer_l2", "ring_poll_ctrl"), ("sublayer_l2", "ring_commit_ctrl"), ("moe_gemm", "moe_vram_ring_stream")):
            for sm in ("sm_61", "sm_70", "sm_89"):
                pl = synthesize_policies(op=op, quant=q, sm=sm)
                self.assertTrue(build_role_codec_contracts(pl)["graph_capture_safe"])
                src = render_kernel_source(plan=pl, cand=pl["candidates"][0], kernel_name=pl["kernel_name"], standalone=True)
                self.assertTrue(src.isascii())
                self.assertNotIn("__CUDA_ARCH__", src)
                self.assertIn("CG_RING_ABI_H", src)
                if sm == "sm_61":
                    self.assertNotIn("ld.acquire.sys.global", src)
                    self.assertIn("__threadfence_system()", src)
                else:
                    self.assertIn("ld.acquire.sys.global", src)
                    self.assertIn("%%globaltimer", src)
                if q == "moe_vram_ring_stream":
                    self.assertIn("sizeof(MoeGroupTile) == 160u && alignof(MoeGroupTile) == 32u", src)
                    self.assertIn("moe_div_magic_u32", src)

            pl_h = synthesize_policies(op=op, quant=q, sm="sm_89")
            hdr1, k1 = render_shared_header_and_kernel(
                plan=pl_h, cand=pl_h["candidates"][0], kernel_name=pl_h["kernel_name"], shared_header_inc="common_cg.cuh"
            )
            self.assertEqual(hdr1.count("#ifndef CG_RING_ABI_H"), 1)
            self.assertIn("CG_RING_ABI_H", hdr1)
            self.assertIn('#include "common_cg.cuh"', k1)
            pl_nonring = synthesize_policies(op="gemv", quant="q4_0", sm="sm_89")
            hdr2, _k2 = render_shared_header_and_kernel(
                plan=pl_nonring, cand=pl_nonring["candidates"][0], kernel_name=pl_nonring["kernel_name"],
                shared_header_inc="common_cg.cuh", existing_header_text=hdr1,
            )
            self.assertEqual(hdr2.count("#ifndef CG_RING_ABI_H"), 1)

        # 2. Fail-closed parameter validation
        with self.assertRaises(ValueError):
            synthesize_policies(op="moe_gemm", quant="moe_vram_ring_stream", sm="sm_89", k_dim=66)
        with self.assertRaises(ValueError):
            synthesize_policies(op="moe_gemm", quant="moe_vram_ring_stream", sm="sm_60")
        with self.assertRaises(ValueError):
            synthesize_policies(op="sublayer_l2", quant="ring_poll_ctrl", sm="sm_60")

        # 3. Real multi-rung emission (r0_dp4a, r0b_volta, r2b_ada) with verify=True + deep_verify=True + autonomous_ring gate
        with tempfile.TemporaryDirectory(prefix="cg_ring_bundle_") as td:
            combo = Path(td) / "ring_combo"
            res = emit_multirung_bundle(
                out_dir=combo,
                rungs="r0_dp4a,r0b_volta,r2b_ada",
                profile="autonomous_ring",
                verify=True,
                deep_verify=True,
            )
            self.assertTrue(res["passed"], res.get("deep_verify"))
            self.assertTrue(res["deep_verify"]["passed"], res["deep_verify"])
            self.assertEqual(res["deep_verify"]["audit_checked"], 9)
            self.assertEqual(res["deep_verify"]["faial_checked"], 9)
            self.assertEqual(res["deep_verify"]["audit_failures"], [])
            self.assertEqual(res["deep_verify"]["faial_failures"], [])
            r_ok = verify_bundle(combo, strict=True, profile="autonomous_ring")
            self.assertTrue(r_ok["passed"], r_ok["failures"])
            cmake = shutil.which("cmake")
            if cmake and shutil.which("nvcc"):
                gen = ["-G", "Ninja"] if shutil.which("ninja") else []
                bld = Path(td) / "bld_ring"
                subprocess.run(
                    [cmake, "-S", str(combo), "-B", str(bld), *gen, "-DCG_TARGET_RUNG=r2b_ada"],
                    capture_output=True, text=True, check=True,
                )
                subprocess.run(
                    [cmake, "--build", str(bld), "--target", "cg_fatbins"],
                    capture_output=True, text=True, check=True,
                )
                r_fb = verify_bundle(combo, strict=True, check_fatbins=True, target_rung="r2b_ada", profile="autonomous_ring")
                self.assertTrue(r_fb["passed"], r_fb["failures"])
                self.assertGreaterEqual(r_fb["checked_fatbins"], 3)

            # Negative tamper test only: flip graph_capture_safe -> False
            d_bad = Path(td) / "ring_bad"
            shutil.copytree(combo, d_bad)
            man_p = d_bad / "bundle_manifest.json"
            combo_man = json.loads(man_p.read_text(encoding="utf-8"))
            combo_man["roles_spec"]["moe_vram_ring_stream"]["graph_capture_safe"] = False
            man_p.write_text(json.dumps(combo_man, indent=2), encoding="utf-8")
            r_bad = verify_bundle(d_bad, strict=False, profile="autonomous_ring")
            self.assertFalse(r_bad["passed"])
            self.assertTrue(any("BUNDLE_NOT_GRAPH_CAPTURE_SAFE" in f for f in r_bad["failures"]), r_bad["failures"])

    def test_18_c_launcher_api_workspace_ptx_fatbin_and_autotune_bridge(self) -> None:
        """Pure C11/C++20 launcher API, LiveGpuProfile probe, PTX fatbin, and mirrored bundle-autotune bridge."""
        from gpu_diag_lib.codegen_autotune import (
            autotune_bundle,
            build_mirrored_schedule,
            dedup_orthogonal_variants,
        )
        from gpu_diag_lib.codegen_codec_registry import ENGINE_KERNEL_CONTRACT

        cap = next(c for c in ENGINE_KERNEL_CONTRACT if c["capability"] == "c_launcher_workspace_and_autotune_bridge")
        self.assertEqual(cap["status"], "implemented")

        gcc = shutil.which("gcc") or shutil.which("cc")
        gxx = shutil.which("g++") or shutil.which("c++")
        cmake = shutil.which("cmake")
        nvcc_bin = shutil.which("nvcc")
        cuobjdump = shutil.which("cuobjdump")
        if not (gcc and gxx and cmake and nvcc_bin and cuobjdump):
            self.skipTest("gcc/g++/cmake/nvcc/cuobjdump required for launcher API and PTX fatbin test")

        # 1. Pure Python mirrored schedule & orthogonal dedup contracts (zero GROUP_M clones, <= 6 cap)
        self.assertEqual(build_mirrored_schedule(["a", "b", "c"], rounds=2), [["a", "b", "c"], ["c", "b", "a"]])
        raw_vars = [
            _make_variant(symbol=f"k_gm_{gm}", bm=64, bn=64, bk=64) | {"tile": {"bm": 64, "bn": 64, "bk": 64, "stages": 2, "group_m": gm, "split_k": 1}}
            for gm in (1, 4, 8)
        ] + [
            _make_variant(symbol=f"k_o_{idx}", bm=64, bn=64 + 32 * idx, bk=64)
            for idx in range(7)
        ]
        deduped, dropped = dedup_orthogonal_variants(raw_vars, max_variants=6)
        self.assertEqual(len(deduped), 6)
        self.assertEqual(dropped, 4)

        with tempfile.TemporaryDirectory(prefix="cg_launch_api_") as td:
            root = Path(td)
            bdir = root / "bundle"
            man = emit_multirung_bundle(
                out_dir=bdir,
                rungs="r2_ampere,r2b_ada",
                op="imma",
                quant="int4_g128",
                variants="regime",
                verify=True,
                deep_verify=True,
            )
            self.assertTrue(man["passed"], man.get("deep_verify"))
            api_h = bdir / "common" / "cg_bundle_api.h"
            launcher_cu = bdir / "common" / "cg_launcher.cu"
            self.assertTrue(api_h.is_file())
            self.assertTrue(launcher_cu.is_file())
            api_txt = api_h.read_text(encoding="utf-8")
            launch_txt = launcher_cu.read_text(encoding="utf-8")
            self.assertTrue(api_txt.isascii() and launch_txt.isascii())
            self.assertNotIn("__CUDA_ARCH__", api_txt)
            self.assertNotIn("__CUDA_ARCH__", launch_txt)
            self.assertEqual(man["common"]["bundle_api_version"], 1)

            # 2. Pure C11 (-Werror) and C++20 (-Werror) compile + behavioral test of cg_bundle_api.h helpers
            fix_dir = SCRIPTS_DIR / "tests" / "fixtures" / "codegen" / "bundle_gate"
            api_test_c = root / "api_test.c"
            api_test_c.write_text((fix_dir / "c11_api_helpers_test.c").read_text(encoding="utf-8"), encoding="utf-8")
            c_exe = root / "api_test_c"
            cxx_exe = root / "api_test_cxx"
            subprocess.run(
                [gcc, "-std=c11", "-Wall", "-Wextra", "-Werror", f"-I{bdir / 'common'}", str(api_test_c), "-o", str(c_exe)],
                capture_output=True, text=True, check=True,
            )
            subprocess.run([str(c_exe)], capture_output=True, text=True, check=True)
            api_test_cpp = root / "api_test.cpp"
            api_test_cpp.write_text(api_test_c.read_text(encoding="utf-8"), encoding="utf-8")
            subprocess.run(
                [gxx, "-std=c++20", "-Wall", "-Wextra", "-Werror", f"-I{bdir / 'common'}", str(api_test_cpp), "-o", str(cxx_exe)],
                capture_output=True, text=True, check=True,
            )
            subprocess.run([str(cxx_exe)], capture_output=True, text=True, check=True)

            # 3. CMake build on r2b_ada with -DCG_FATBIN_WITH_PTX=ON (builds libcg_kernels.a w/ cg_launcher.cu + .fatbin w/ PTX)
            gen = ["-G", "Ninja"] if shutil.which("ninja") else []
            bld = root / "bld_ptx"
            subprocess.run(
                [cmake, "-S", str(bdir), "-B", str(bld), *gen, "-DCG_TARGET_RUNG=r2b_ada", "-DCG_FATBIN_WITH_PTX=ON"],
                capture_output=True, text=True, check=True,
            )
            subprocess.run(
                [cmake, "--build", str(bld), "--target", "cg_kernels", "cg_fatbins"],
                capture_output=True, text=True, check=True,
            )
            fatbin_p = bdir / "rungs" / "r2b_ada" / "imma.fatbin"
            lib_p = bld / "libcg_kernels.a"
            self.assertTrue(fatbin_p.is_file(), f"Missing {fatbin_p}")
            self.assertTrue(lib_p.is_file(), f"Missing {lib_p}")
            ptx_dump = subprocess.run([cuobjdump, "-ptx", str(fatbin_p)], capture_output=True, text=True, check=True)
            exp_sym = man["rungs"]["r2b_ada"]["role_tables"]["imma"]["variants"][0]["symbol"]
            self.assertIn(".target sm_89", ptx_dump.stdout)
            self.assertIn(exp_sym, ptx_dump.stdout)
            bv_ptx = verify_bundle(bdir, strict=True, check_fatbins=True, target_rung="r2b_ada")
            self.assertTrue(bv_ptx["passed"], bv_ptx["failures"])
            self.assertEqual(bv_ptx["checked_fatbins"], 1)

            # 4. Link pure C11 host driver against libcg_kernels.a + libcudart and probe live sm_89 GPU
            nvcc_root = Path(nvcc_bin).resolve().parent.parent
            cuda_lib = nvcc_root / "lib64"
            if not cuda_lib.is_dir():
                cuda_lib = nvcc_root / "lib"
            exp_tsha = man["rungs"]["r2b_ada"]["role_tables"]["imma"]["table_sha256"]
            drv_c = root / "c_host_drv.c"
            drv_exe = root / "c_host_drv"
            drv_c.write_text(
                (fix_dir / "c11_host_driver_tmpl.c").read_text(encoding="utf-8").replace("@@EXP_TSHA@@", exp_tsha),
                encoding="utf-8",
            )
            subprocess.run(
                [
                    gcc, "-std=c11", "-Wall", "-Wextra", "-Werror", f"-I{bdir / 'common'}",
                    str(drv_c), str(lib_p), f"-L{cuda_lib}", f"-Wl,-rpath,{cuda_lib}", "-lcudart", "-lstdc++",
                    "-o", str(drv_exe),
                ],
                capture_output=True, text=True, check=True,
            )
            subprocess.run([str(drv_exe)], capture_output=True, text=True, check=True)

            # 5. bundle-autotune bridge: dry-run, mirrored AB..F/F..BA selection, cache hit, stale eviction, CLI, tamper fail-closed
            cache_p = root / "at_cache.json"
            r_dry = autotune_bundle(bdir, rung="r2b_ada", m_dim=128, n_dim=4096, k_dim=4096, cache_path=cache_p, dry_run=True)
            self.assertTrue(r_dry["passed"])
            self.assertFalse(cache_p.exists())
            self.assertEqual(r_dry["roles"]["imma"]["source"], "cold_fallback")
            ada_vars = man["rungs"]["r2b_ada"]["role_tables"]["imma"]["variants"]
            cold_idx = select_cold_variant(
                ada_vars, m_dim=128, n_dim=4096, k_dim=4096, sm_count=34,
                max_smem_per_sm=RUNG_CAPABILITY_DAG["r2b_ada"]["max_smem_per_sm"],
                max_warps_per_sm=RUNG_CAPABILITY_DAG["r2b_ada"]["max_warps_per_sm"],
                isa_mask=isa_features_to_mask(list(RUNG_CAPABILITY_DAG["r2b_ada"]["supported_isa_features"])),
            )
            self.assertGreaterEqual(cold_idx, 0)
            self.assertEqual(r_dry["roles"]["imma"]["winner_symbol"], ada_vars[cold_idx]["symbol"])

            syms = [v["symbol"] for v in ada_vars]
            self.assertGreaterEqual(len(syms), 2, "regime bundle must expose >= 2 orthogonal variants")
            fastest = syms[-1]
            fake_t = {s: [5.0 + idx * 0.5, 5.1 + idx * 0.5] for idx, s in enumerate(syms)}
            fake_t[fastest] = [1.2, 1.3]
            r_ab = autotune_bundle(
                bdir, rung="r2b_ada", rounds=2, m_dim=128, n_dim=4096, k_dim=4096,
                sm_count=34, cache_path=cache_p, timings_ms=fake_t,
            )
            self.assertEqual(r_ab["roles"]["imma"]["source"], "mirrored_ab")
            self.assertEqual(r_ab["roles"]["imma"]["winner_symbol"], fastest)
            self.assertEqual(r_ab["roles"]["imma"]["schedule"][0], list(reversed(r_ab["roles"]["imma"]["schedule"][1])))
            self.assertTrue(cache_p.is_file())

            # Inject stale table_sha256 entry and verify cache hit keeps valid key and evicts stale key after cold run
            c_obj = json.loads(cache_p.read_text(encoding="utf-8"))
            stale_k = f"r2b_ada::imma::{'0' * 64}::M128_N4096_K4096_SM34"
            c_obj["entries"][stale_k] = {"table_sha256": "0" * 64, "winner_symbol": "stale_sym"}
            cache_p.write_text(json.dumps(c_obj), encoding="utf-8")
            r_hit = autotune_bundle(bdir, rung="r2b_ada", m_dim=128, n_dim=4096, k_dim=4096, sm_count=34, cache_path=cache_p)
            self.assertEqual(r_hit["cache_hits"], 1)
            self.assertEqual(r_hit["roles"]["imma"]["source"], "cache_hit")
            self.assertEqual(r_hit["roles"]["imma"]["winner_symbol"], fastest)

            # Force stale eviction by rewriting timings on valid key
            r_ev = autotune_bundle(
                bdir, rung="r2b_ada", rounds=2, m_dim=128, n_dim=4096, k_dim=4096,
                sm_count=34, cache_path=cache_p, timings_ms=fake_t,
            )
            self.assertTrue(r_ev["passed"])
            c_after = json.loads(cache_p.read_text(encoding="utf-8"))
            self.assertNotIn(stale_k, c_after["entries"])

            cli_at = subprocess.run(
                [sys.executable, str(GPU_DIAG), "bundle-autotune", str(bdir), "--rung", "r2b_ada", "--cache", str(cache_p), "--json"],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(cli_at.returncode, 0, cli_at.stdout + cli_at.stderr)
            self.assertEqual(json.loads(cli_at.stdout)["cache_hits"], 1)

            # Live mirrored AB..F/F..BA GPU benchmark run on a fresh cache (no injected timings_ms!)
            live_cache_p = root / "live_at_cache.json"
            cli_live = subprocess.run(
                [
                    sys.executable, str(GPU_DIAG), "bundle-autotune", str(bdir),
                    "--rung", "r2b_ada", "--rounds", "2", "--m-dim", "128", "--n-dim", "4096", "--k-dim", "4096",
                    "--cache", str(live_cache_p), "--json",
                ],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(cli_live.returncode, 0, cli_live.stdout + cli_live.stderr)
            live_rep = json.loads(cli_live.stdout)
            imma_live = live_rep["roles"]["imma"]
            self.assertEqual(imma_live["source"], "mirrored_ab", imma_live)
            self.assertGreaterEqual(len(imma_live["median_ms"]), 2, imma_live)
            self.assertTrue(all(v > 0.0 for v in imma_live["median_ms"].values()), imma_live)

            # Tamper common/cg_bundle_api.h -> fail closed in both verify_bundle and autotune_bundle
            api_h.write_text(api_txt + "/* tampered */\n", encoding="utf-8")
            r_tamp = verify_bundle(bdir, strict=False)
            self.assertFalse(r_tamp["passed"])
            self.assertTrue(any("BUNDLE_API_HASH_MISMATCH" in f for f in r_tamp["failures"]), r_tamp["failures"])
            with self.assertRaisesRegex(ValueError, "BUNDLE_API_HASH_MISMATCH"):
                autotune_bundle(bdir, rung="r2b_ada", cache_path=cache_p)

    def test_19_extended_training_backward_and_q7_24_contracts(self) -> None:
        """Extended Pure-INT training backward + Q7.24 optimizer contracts must enforce fail-closed validation and `train_full`."""
        from gpu_diag_lib.codegen_bundle import plan_fusion_bundle

        # 1. Registry status marked implemented
        ent = next(e for e in ENGINE_KERNEL_CONTRACT if e["capability"] == "train_flash_attn_bwd_and_lora")
        self.assertEqual(ent["status"], "implemented")

        # 2. Fail-closed parameter validation across new modes
        for bad_kw, rx in (
            ({"op": "train_bwd", "quant": "flash_attn_bwd", "sm": "sm_75"}, "sm_80\\+"),
            ({"op": "train_bwd", "quant": "flash_attn_bwd", "sm": "sm_89", "head_dim": 256}, "head-dim"),
            ({"op": "train_bwd", "quant": "gdn_bwd", "sm": "sm_75"}, "sm_80\\+"),
            ({"op": "train_bwd", "quant": "gdn_bwd", "sm": "sm_89", "k_dim": 48}, "multiple of 32"),
            ({"op": "train_bwd", "quant": "lora_fused_gemm", "sm": "sm_89", "k_dim": 48}, "multiple of 32"),
            ({"op": "train_bwd", "quant": "trit5_bwd_dx", "sm": "sm_89", "k_dim": 12}, "multiple of 5"),
        ):
            with self.assertRaisesRegex(ValueError, rx, msg=str(bad_kw)):
                synthesize_policies(**bad_kw)

        # 3. Fusion bundle planning gates IMMA.16832 training roles strictly to sm_80+
        p89 = plan_fusion_bundle(sm="sm_89", fusion_level="L1", model_traits="act=swiglu,recur=gdn", include_training=True)
        r89 = {k["role"] for k in p89["kernels"]}
        self.assertTrue(
            {
                "train_flash_attn_bwd", "train_gdn_bwd", "train_trit5_bwd_dx", "train_lora_fused",
                "train_conv1d_bwd", "train_embed_bwd", "train_rmsnorm_bwd", "train_ce_bwd", "train_opt_q7_24",
            }.issubset(r89),
            sorted(r89),
        )
        p75 = plan_fusion_bundle(sm="sm_75", fusion_level="L1", model_traits="act=swiglu,recur=gdn", include_training=True)
        r75 = {k["role"] for k in p75["kernels"]}
        self.assertTrue({"train_trit5_bwd_dx", "train_conv1d_bwd", "train_embed_bwd", "train_opt_q7_24"}.issubset(r75))
        self.assertFalse(r75 & {"train_flash_attn_bwd", "train_gdn_bwd", "train_lora_fused"})

        # 4. End-to-end CLI bundle satisfies `bundle-verify --strict --profile train_full`
        with tempfile.TemporaryDirectory(prefix="cg_train_full_") as td:
            bdir = Path(td) / "bundle_train"
            p_tr = subprocess.run(
                [sys.executable, str(GPU_DIAG), "codegen", "--emit-bundle", str(bdir), "--rungs", "r2b_ada", "--fusion-level", "L1", "--model-traits", "act=swiglu,recur=gdn", "--profile", "train_full", "--json"],
                capture_output=True,
                text=True,
                check=False,
                timeout=360,
            )
            self.assertEqual(p_tr.returncode, 0, p_tr.stderr + p_tr.stdout)
            rep_ok = verify_bundle(bdir, strict=True, profile="train_full")
            self.assertTrue(rep_ok["passed"], rep_ok["failures"])
            # Negative tamper test: removing `train_flash_attn_bwd` from manifest must fail closed
            d_bad = Path(td) / "bundle_train_bad"
            shutil.copytree(bdir, d_bad)
            man_p = d_bad / "bundle_manifest.json"
            man = json.loads(man_p.read_text(encoding="utf-8"))
            man["roles_spec"].pop("train_flash_attn_bwd", None)
            man_p.write_text(json.dumps(man, indent=2), encoding="utf-8")
            rep_bad = verify_bundle(d_bad, strict=False, profile="train_full")
            self.assertFalse(rep_bad["passed"])
            self.assertTrue(any("train_flash_attn_bwd" in f for f in rep_bad["failures"]), rep_bad["failures"])

    def test_20_vlm_vision_multimodal_contracts(self) -> None:
        """Vision/multimodal kernels must enforce fail-closed validation and clear `bundle-verify --strict --profile vlm`."""
        from gpu_diag_lib.codegen_bundle import plan_fusion_bundle

        ent = next(e for e in ENGINE_KERNEL_CONTRACT if e["capability"] == "vlm_vision_multimodal")
        self.assertEqual(ent["status"], "implemented")

        for bad_kw, rx in (
            ({"op": "vision", "quant": "patch_embed_conv", "sm": "sm_89", "io_dtype": "i8_ue8m7"}, "fp32"),
            ({"op": "vision", "quant": "bogus_vis", "sm": "sm_89"}, "Unsupported"),
            ({"op": "vision", "quant": "mrope_2d", "sm": "sm_89", "head_dim": 63}, "even positive"),
        ):
            with self.assertRaisesRegex(ValueError, rx, msg=str(bad_kw)):
                synthesize_policies(**bad_kw)

        p89 = plan_fusion_bundle(sm="sm_89", fusion_level="L1", include_vision=True)
        r89 = {k["role"] for k in p89["kernels"]}
        self.assertTrue(
            {"vision_patch_embed", "vision_mrope_2d", "vision_spatial_merge", "vision_flash_bidir", "vision_layernorm"}.issubset(r89),
            sorted(r89),
        )

        with tempfile.TemporaryDirectory(prefix="cg_vlm_prof_") as td:
            bdir = Path(td) / "bundle_vlm"
            p_vlm = subprocess.run(
                [sys.executable, str(GPU_DIAG), "codegen", "--emit-bundle", str(bdir), "--rungs", "r2b_ada", "--fusion-level", "L1", "--include-vision", "--json"],
                capture_output=True,
                text=True,
                check=False,
                timeout=360,
            )
            self.assertEqual(p_vlm.returncode, 0, p_vlm.stderr + p_vlm.stdout)
            rep_ok = verify_bundle(bdir, strict=True, profile="vlm")
            self.assertTrue(rep_ok["passed"], rep_ok["failures"])
            # Negative tamper test: removing `vision_patch_embed` must fail closed
            d_bad = Path(td) / "bundle_vlm_bad"
            shutil.copytree(bdir, d_bad)
            man_p = d_bad / "bundle_manifest.json"
            man = json.loads(man_p.read_text(encoding="utf-8"))
            man["roles_spec"].pop("vision_patch_embed", None)
            man_p.write_text(json.dumps(man, indent=2), encoding="utf-8")
            rep_bad = verify_bundle(d_bad, strict=False, profile="vlm")
            self.assertFalse(rep_bad["passed"])
            self.assertTrue(any("patch_embed" in f for f in rep_bad["failures"]), rep_bad["failures"])

    def test_21_collectives_and_mamba2_ssd_contracts(self) -> None:
        """Multi-GPU collective and Mamba-2 SSD chunk scan contracts must fail closed and pass `bundle-verify --strict`."""
        ent = next(e for e in ENGINE_KERNEL_CONTRACT if e["capability"] == "multigpu_collectives_and_mamba2_ssd")
        self.assertEqual(ent["status"], "implemented")

        for bad_kw, rx in (
            ({"op": "collective", "quant": "allreduce_1shot_2shot", "sm": "sm_89", "io_dtype": "i8_ue8m7"}, "fp32"),
            ({"op": "collective", "quant": "bogus_coll", "sm": "sm_89"}, "Unsupported"),
        ):
            with self.assertRaisesRegex(ValueError, rx, msg=str(bad_kw)):
                synthesize_policies(**bad_kw)

        with tempfile.TemporaryDirectory(prefix="cg_coll_ssd_") as td:
            for idx, (op, q) in enumerate((
                ("collective", "allreduce_1shot_2shot"),
                ("collective", "moe_alltoall"),
                ("gdn_ssm", "mamba2_ssd_chunk_scan"),
            )):
                bdir = Path(td) / f"b_{idx}"
                emit_multirung_bundle(
                    out_dir=bdir,
                    rungs="r2b_ada",
                    op=op,
                    quant=q,
                    verify=True,
                    deep_verify=True,
                )
                rep = verify_bundle(bdir, strict=True)
                self.assertTrue(rep["passed"], f"{op}/{q}: {rep['failures']}")

    def test_22_strict_bundle_gate_blocks_kv_sha_sass_and_regime_bypasses(self) -> None:
        """Fail-closed gates must reject consumer KV drift, stripped SHAs, missing sass-verify, SKIP_ATOM_FENCE, and degenerate regimes."""
        with tempfile.TemporaryDirectory(prefix="cg_gate_hard_") as td:
            bdir = Path(td) / "base_bundle"
            emit_multirung_bundle(
                out_dir=bdir,
                rungs="r2b_ada",
                op="imma",
                quant="int4_g128",
                variants="regime",
                verify=True,
                deep_verify=True,
            )
            rep_base = verify_bundle(bdir, strict=True)
            self.assertTrue(rep_base["passed"], rep_base["failures"])

            man_path = bdir / "bundle_manifest.json"
            base_man = json.loads(man_path.read_text(encoding="utf-8"))
            role_key = next(iter(base_man["rungs"]["r2b_ada"]["role_tables"]))

            # 1. Stripped ring_abi_sha256 / bundle_api_sha256 must fail closed under --strict
            m_sha = copy.deepcopy(base_man)
            m_sha["common"]["ring_abi_sha256"] = ""
            m_sha["common"]["bundle_api_sha256"] = ""
            man_path.write_text(json.dumps(m_sha, indent=2), encoding="utf-8")
            r_sha = verify_bundle(bdir, strict=True)
            self.assertFalse(r_sha["passed"])
            self.assertTrue(any("BUNDLE_MISSING_RING_ABI_SHA" in f for f in r_sha["failures"]), r_sha["failures"])
            self.assertTrue(any("BUNDLE_MISSING_BUNDLE_API_SHA" in f for f in r_sha["failures"]), r_sha["failures"])

            # 2. Obsolete SKIP_ATOM_FENCE must fail closed under --strict
            m_skip = copy.deepcopy(base_man)
            v0 = m_skip["rungs"]["r2b_ada"]["role_tables"][role_key]["variants"][0]
            v0["verification"]["faial_ok"] = False
            v0["verification"]["faial_skip_reason"] = "SKIP_ATOM_FENCE"
            man_path.write_text(json.dumps(m_skip, indent=2), encoding="utf-8")
            r_skip = verify_bundle(bdir, strict=True)
            self.assertFalse(r_skip["passed"])
            self.assertTrue(any("BUNDLE_FAIAL_NOT_OK" in f for f in r_skip["failures"]), r_skip["failures"])

            # 3. Missing sass_verify_ok (None) on an ISA-checked op must fail closed under --strict
            m_sass = copy.deepcopy(base_man)
            m_sass["roles_spec"][role_key]["op"] = "rung_isa"
            m_sass["roles_spec"][role_key]["mode"] = "bmma_168256_and"
            m_sass["rungs"]["r2b_ada"]["role_tables"][role_key]["variants"][0]["verification"]["sass_verify_ok"] = None
            man_path.write_text(json.dumps(m_sass, indent=2), encoding="utf-8")
            r_sass = verify_bundle(bdir, strict=True)
            self.assertFalse(r_sass["passed"])
            self.assertTrue(any("BUNDLE_SASS_VERIFY_MISSING" in f for f in r_sass["failures"]), r_sass["failures"])

            # 4. Consumer<->Consumer KV pack mismatch (paged_4k vs planar without producer) must fail closed
            m_kv = copy.deepcopy(base_man)
            m_kv["roles_spec"]["attn_decode"] = {
                "op": "attn_decode",
                "mode": "k5v5_kv",
                "kv_contract": {"role_kind": "consumer", "codec_id": "k5v5", "kv_pack": "paged_4k", "head_dim": 128},
            }
            m_kv["roles_spec"]["attn_verify"] = {
                "op": "attn_verify",
                "mode": "k5v5_verify",
                "kv_contract": {"role_kind": "consumer", "codec_id": "k5v5", "kv_pack": "planar", "head_dim": 128},
            }
            man_path.write_text(json.dumps(m_kv, indent=2), encoding="utf-8")
            r_kv = verify_bundle(bdir, strict=False)
            self.assertFalse(r_kv["passed"])
            self.assertTrue(any("BUNDLE_KV_CONTRACT_MISMATCH" in f for f in r_kv["failures"]), r_kv["failures"])

            # 5. GROUP_M-only clone & zero-diversity regime variants must fail closed
            m_reg = copy.deepcopy(base_man)
            rtab = m_reg["rungs"]["r2b_ada"]["role_tables"][role_key]
            v_a = copy.deepcopy(rtab["variants"][0])
            v_b = copy.deepcopy(rtab["variants"][0])
            v_b["symbol"] = f"{v_a['symbol']}_gm_clone"
            v_b["tile"]["group_m"] = int(v_a["tile"].get("group_m") or 1) + 4
            _rehash_variant(v_b)
            rtab["variants"] = [v_a, v_b]
            rtab["table_sha256"] = compute_table_sha256(rtab["variants"])
            man_path.write_text(json.dumps(m_reg, indent=2), encoding="utf-8")
            r_reg = verify_bundle(bdir, strict=False)
            self.assertFalse(r_reg["passed"])
            self.assertTrue(any("BUNDLE_GROUP_M_CLONE_VARIANT" in f for f in r_reg["failures"]), r_reg["failures"])
            self.assertTrue(any("BUNDLE_REGIME_NO_DIVERSITY" in f for f in r_reg["failures"]), r_reg["failures"])

            # 6. Singleton compute role under `--variants regime` must fail closed (`BUNDLE_REGIME_SINGLETON`)
            m_one = copy.deepcopy(base_man)
            rtab_one = m_one["rungs"]["r2b_ada"]["role_tables"][role_key]
            rtab_one["variants"] = [copy.deepcopy(rtab_one["variants"][0])]
            rtab_one["table_sha256"] = compute_table_sha256(rtab_one["variants"])
            man_path.write_text(json.dumps(m_one, indent=2), encoding="utf-8")
            r_one = verify_bundle(bdir, strict=False)
            self.assertFalse(r_one["passed"])
            self.assertTrue(any("BUNDLE_REGIME_SINGLETON" in f for f in r_one["failures"]), r_one["failures"])

            # 7. Primary `proj` trapped with 100% `split_k > 1` and no `split_k == 1` sibling must fail closed
            m_sk = copy.deepcopy(base_man)
            m_sk["roles_spec"]["proj"] = copy.deepcopy(m_sk["roles_spec"].pop(role_key))
            rt_sk = m_sk["rungs"]["r2b_ada"]["role_tables"].pop(role_key)
            for sv in rt_sk["variants"]:
                sv["tile"]["split_k"] = 2
                sv["regime"] = "sm_starved_splitk"
                _rehash_variant(sv)
            rt_sk["table_sha256"] = compute_table_sha256(rt_sk["variants"])
            m_sk["rungs"]["r2b_ada"]["role_tables"]["proj"] = rt_sk
            man_path.write_text(json.dumps(m_sk, indent=2), encoding="utf-8")
            r_sk = verify_bundle(bdir, strict=False)
            self.assertFalse(r_sk["passed"])
            self.assertTrue(any("BUNDLE_REGIME_SPLITK_ONLY" in f for f in r_sk["failures"]), r_sk["failures"])

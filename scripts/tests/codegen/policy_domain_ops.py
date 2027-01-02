"""Wave planner, Faial AST, D=512, and Phase 2-6 contract tests."""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

from gpu_diag_lib.audit_tool import audit_binary_and_sources
from gpu_diag_lib.codegen_policy import (
    ATTN_MLA_SWA_MODES,
    ATTN_PREFILL_MODES,
    ATTN_QUANTS,
    ATTN_VERIFY_MODES,
    EXL3_FITQ2_VDICT_QUANTS,
    FITQ2_SPECS,
    GDN_SSM_MODES,
    GGUF_BLOCK_ELEMS,
    GGUF_QUANTS,
    MODERN_GEMV_QUANTS,
    MODERN_IMMA_QUANTS,
    MOE_GEMM_MODES,
    REPACK_MODES,
    RUNG_ISA_MODES,
    TRAIN_BWD_MODES,
    TRAIN_OPT_MODES,
    build_codegen_catalog,
    compute_paged_4k_geometry,
    row_scale_heal_alpha,
    shannon_gaussian_sqnr_db,
    synthesize_policies,
    validate_coprime_lattice,
)
from gpu_diag_lib.codegen_tool import render_kernel_source
from gpu_diag_lib.codegen_wave import (
    compute_l2_group_m,
    plan_split_k,
    plan_split_kv,
    resolve_rung_and_sm,
    streamk_merge_divisor,
)
from gpu_diag_lib.cuda_ast import prefetch_cuda_asts
from gpu_diag_lib.faial_ast import fold_cu_to_json_ast
from gpu_diag_lib.hygiene_tool import run_hygiene


class CodegenPolicyDomainOpsMixin:
    def test_21_wave_planner_split_kv_split_k_group_m_and_rungs(self) -> None:
        """Analytical wave quantizer enforces makespan 6/5 gate, batch invariance, Split-K alignment, L2 GROUP_M, and rung checks."""
        # Conflicting --rung vs --sm MUST fail closed; --rung alone resolves anchor SM
        self.assertEqual(resolve_rung_and_sm("r2b_ada", None), ("r2b_ada", "sm_89"))
        with self.assertRaises(ValueError):
            resolve_rung_and_sm("r2b_ada", "sm_120a")
        with self.assertRaises(ValueError):
            resolve_rung_and_sm("r_nonexistent", None)

        # Split-KV: B=4, H=8 @ 34 SMs -> waves in [0.5, 1.0) -> auto S=1; B=1, H=8 @ 32K -> S>1
        kv_sat = plan_split_kv(
            batch_size=4, n_kv_heads=8, n_q_heads=8, seq_len=32768,
            page_tokens=32, sm_count=34, ctas_per_sm=1, mode="auto",
        )
        self.assertEqual(kv_sat["n_splits"], 1)
        kv_starved = plan_split_kv(
            batch_size=1, n_kv_heads=8, n_q_heads=8, seq_len=32768,
            page_tokens=32, sm_count=34, ctas_per_sm=5, mode="auto",
        )
        self.assertGreater(kv_starved["n_splits"], 1)
        self.assertLess(kv_starved["makespan_cost_best"] * 6, kv_starved["makespan_cost_1"] * 5)

        # Batch-invariant Split-KV keeps constant split_size regardless of batch size
        bi_1 = plan_split_kv(
            batch_size=1, n_kv_heads=8, n_q_heads=8, seq_len=2048,
            page_tokens=32, sm_count=34, ctas_per_sm=5, mode="auto",
            batch_invariant=True, split_size=512,
        )
        bi_8 = plan_split_kv(
            batch_size=8, n_kv_heads=8, n_q_heads=8, seq_len=2048,
            page_tokens=32, sm_count=34, ctas_per_sm=5, mode="auto",
            batch_invariant=True, split_size=512,
        )
        self.assertEqual(bi_1["n_splits"], 4)
        self.assertEqual(bi_8["n_splits"], 4)
        self.assertEqual(bi_1["split_size_tok"], bi_8["split_size_tok"])

        # Split-K: SM-starved activates deterministic splits <= 10 aligned to scale_word_k; saturated forces S=1
        self.assertEqual(streamk_merge_divisor(89), 2)
        self.assertEqual(streamk_merge_divisor(100), 1)
        self.assertEqual(streamk_merge_divisor(86), 10)
        self.assertEqual(streamk_merge_divisor(90), 10)
        sk_starved = plan_split_k(
            m_dim=32, n_dim=512, k_dim=4096, bm=64, bn=128, bk=64,
            sm_num=89, scale_word_k=128, sm_count=34, ctas_per_sm=2, mode="auto",
        )
        self.assertGreater(sk_starved["n_splits"], 1)
        self.assertLessEqual(sk_starved["n_splits"], 10)
        self.assertEqual(sk_starved["k_align"], 128)
        sk_sat = plan_split_k(
            m_dim=2048, n_dim=4096, k_dim=4096, bm=64, bn=128, bk=64,
            sm_num=89, scale_word_k=128, sm_count=34, ctas_per_sm=2, mode="auto",
        )
        self.assertEqual(sk_sat["n_splits"], 1)
        with self.assertRaises(ValueError):
            plan_split_k(
                m_dim=32, n_dim=512, k_dim=192, bm=64, bn=128, bk=64,
                sm_num=89, scale_word_k=128, sm_count=34, ctas_per_sm=2, mode=2,
            )

        # Closed-form L2 GROUP_M: small weights -> 1; huge weights -> >1 bounded by L2
        gm_small, _ = compute_l2_group_m(
            m_dim=2048, n_dim=512, k_dim=512, bm=64, bn=128, sm_count=34, l2_mb=32.0, bytes_a=1.0, bytes_b=1.0,
        )
        self.assertEqual(gm_small, 1)
        gm_large, _ = compute_l2_group_m(
            m_dim=4096, n_dim=14336, k_dim=4096, bm=64, bn=128, sm_count=34, l2_mb=32.0, bytes_a=1.0, bytes_b=1.0,
        )
        self.assertGreater(gm_large, 1)

    def test_22_faial_ast_cxxmethod_pruning_and_cvta_wrapper_inlining(self) -> None:
        """`fold_cu_to_json_ast` keeps `FunctionTemplateDecl<CXXMethodDecl>` under `--kernel` and inlines transitive `__cvta_generic_to_shared` wrappers."""
        cvta_decl = {
            "id": "0x1",
            "kind": "DeclRefExpr",
            "referencedDecl": {"id": "0x1", "kind": "FunctionDecl", "name": "__cvta_generic_to_shared"},
        }
        ast = {
            "kind": "TranslationUnitDecl",
            "inner": [
                {
                    "id": "0x10",
                    "kind": "FunctionTemplateDecl",
                    "name": "store_head",
                    "inner": [
                        {"id": "0x11", "kind": "CXXMethodDecl", "name": "store_head", "inner": []},
                    ],
                },
                {
                    "id": "0x20",
                    "kind": "FunctionDecl",
                    "name": "inner_smem_addr",
                    "inner": [
                        {"id": "0x21", "kind": "ParmVarDecl", "name": "p", "type": {"qualType": "const void *"}},
                        {
                            "kind": "CompoundStmt",
                            "inner": [
                                {
                                    "kind": "ReturnStmt",
                                    "inner": [
                                        {
                                            "kind": "CXXStaticCastExpr",
                                            "type": {"qualType": "uint32_t"},
                                            "inner": [
                                                {
                                                    "kind": "CallExpr",
                                                    "type": {"qualType": "unsigned long long"},
                                                    "inner": [
                                                        cvta_decl,
                                                        {
                                                            "kind": "ImplicitCastExpr",
                                                            "inner": [
                                                                {
                                                                    "kind": "DeclRefExpr",
                                                                    "referencedDecl": {"id": "0x21", "kind": "ParmVarDecl", "name": "p"},
                                                                }
                                                            ],
                                                        },
                                                    ],
                                                }
                                            ],
                                        }
                                    ],
                                }
                            ],
                        },
                    ],
                },
                {
                    "id": "0x30",
                    "kind": "FunctionDecl",
                    "name": "outer_smem_addr",
                    "inner": [
                        {"id": "0x31", "kind": "ParmVarDecl", "name": "q", "type": {"qualType": "const void *"}},
                        {
                            "kind": "CompoundStmt",
                            "inner": [
                                {
                                    "kind": "ReturnStmt",
                                    "inner": [
                                        {
                                            "kind": "CallExpr",
                                            "type": {"qualType": "uint32_t"},
                                            "inner": [
                                                {
                                                    "kind": "DeclRefExpr",
                                                    "referencedDecl": {"id": "0x20", "kind": "FunctionDecl", "name": "inner_smem_addr"},
                                                },
                                                {
                                                    "kind": "DeclRefExpr",
                                                    "referencedDecl": {"id": "0x31", "kind": "ParmVarDecl", "name": "q"},
                                                },
                                            ],
                                        }
                                    ],
                                }
                            ],
                        },
                    ],
                },
                {
                    "id": "0x40",
                    "kind": "FunctionDecl",
                    "name": "k_target",
                    "inner": [
                        {"kind": "CUDAGlobalAttr"},
                        {
                            "kind": "CompoundStmt",
                            "inner": [
                                {
                                    "kind": "CallExpr",
                                    "type": {"qualType": "uint32_t"},
                                    "inner": [
                                        {
                                            "kind": "DeclRefExpr",
                                            "referencedDecl": {"id": "0x30", "kind": "FunctionDecl", "name": "outer_smem_addr"},
                                        },
                                        {
                                            "kind": "ImplicitCastExpr",
                                            "type": {"qualType": "const void *"},
                                            "inner": [
                                                {
                                                    "kind": "DeclRefExpr",
                                                    "type": {"qualType": "uint4 *"},
                                                    "referencedDecl": {"id": "0x41", "kind": "VarDecl", "name": "s_buf"},
                                                }
                                            ],
                                        },
                                    ],
                                }
                            ],
                        },
                    ],
                },
                {
                    "id": "0x50",
                    "kind": "FunctionDecl",
                    "name": "k_other",
                    "inner": [{"kind": "CUDAGlobalAttr"}, {"kind": "CompoundStmt", "inner": []}],
                },
            ],
        }
        folded, meta = fold_cu_to_json_ast(ast, kernel_filter="k_target")
        self.assertEqual(meta["pruned_globals"], ["k_other"])
        top_names = [ch.get("name") for ch in folded["inner"]]
        self.assertIn("store_head", top_names, "CXXMethodDecl template was erroneously pruned under --kernel")
        self.assertIn("k_target", top_names)
        self.assertNotIn("k_other", top_names)
        k_node = next(ch for ch in folded["inner"] if ch.get("name") == "k_target")
        rewritten = k_node["inner"][1]["inner"][0]
        self.assertEqual(rewritten["kind"], "CStyleCastExpr")
        call_nd = rewritten["inner"][0]
        self.assertEqual(call_nd["kind"], "CallExpr")
        self.assertEqual(call_nd["inner"][0]["referencedDecl"]["name"], "__cvta_generic_to_shared")
        self.assertEqual(call_nd["inner"][1]["referencedDecl"]["name"], "s_buf")

    def test_23_d512_all_kv_codecs_paged_bmma_and_splitk_hygiene(self) -> None:
        """`D=512` across all 9 KV codecs (`planar` + `paged_4k`), 2-slice `BMMA`/SWAR, and `N=512`/`K=512` Split-K pass hygiene."""
        for pt in (4, 8, 16, 32, 64, 128):
            g = compute_paged_4k_geometry("k5v4_kv", 512, "ue8m7", pt)
            self.assertEqual(g["page_bytes"] % 4096, 0)
            self.assertGreater(g["page_bytes"], 0)

        for sm, expect_hw in (("sm_89", True), ("sm_90a", False), ("sm_120a", False)):
            pl = synthesize_policies(op="attn_decode", sm=sm, quant="bmma_1b_screen", head_dim=512, split_kv="4")
            self.assertEqual(pl["candidates"][0]["bmma_hw"], expect_hw)
            if not expect_hw:
                self.assertTrue(any("BAN-08" in w for w in pl["warnings"]), pl["warnings"])

        # Fail-closed Split-K N alignment check
        with self.assertRaises(ValueError):
            synthesize_policies(op="imma", sm="sm_89", quant="int4_g128", m_dim=32, n_dim=192, k_dim=4096, split_k="2")

        cases: list[dict[str, object]] = []
        for q in ATTN_QUANTS:
            cases.append({"op": "attn_decode", "sm": "sm_89", "quant": q, "head_dim": 512, "split_kv": "4"})
            if q != "bmma_1b_screen" and q not in ATTN_MLA_SWA_MODES:
                cases.append({"op": "attn_decode", "sm": "sm_89", "quant": q, "head_dim": 512, "kv_pack": "paged_4k", "page_tokens": 8, "split_kv": "auto"})
        cases.extend([
            {"op": "attn_decode", "sm": "sm_90a", "quant": "bmma_1b_screen", "head_dim": 512, "split_kv": "4"},
            {"op": "imma", "sm": "sm_89", "quant": "int4_g128", "m_dim": 32, "n_dim": 512, "k_dim": 4096, "split_k": "auto", "d_m_ptr": True},
            {"op": "imma_s4", "sm": "sm_89", "quant": "w158a4", "out_epilogue": "silu_i8out", "m_dim": 32, "n_dim": 512, "k_dim": 4096, "split_k": "2", "d_m_ptr": True},
            {"op": "imma_s4", "sm": "sm_89", "quant": "w4a4_keeper", "io_dtype": "i16_ue8m7", "m_dim": 32, "n_dim": 512, "k_dim": 4096, "split_k": "2"},
            {"op": "norm_quant", "sm": "sm_89", "epilogue": "fwht128_quant", "k_dim": 512, "io_dtype": "i16_ue8m7"},
            {"op": "lm_head_screen", "sm": "sm_89", "quant": "bitplane_screen", "k_dim": 512},
        ])
        with tempfile.TemporaryDirectory(prefix="gd_cg_d512_hyg_") as td:
            rendered: list[tuple[dict[str, object], Path, str]] = []
            for idx, kw in enumerate(cases):
                pl = synthesize_policies(**kw)
                src = render_kernel_source(plan=pl, cand=pl["candidates"][0], kernel_name=pl["kernel_name"], standalone=True)
                self.assertTrue(src.isascii())
                self.assertNotIn("__CUDA_ARCH__", src)
                out_f = Path(td) / f"d512_{idx}_{pl['kernel_name']}.cu"
                out_f.write_text(src, encoding="utf-8")
                rendered.append((kw, out_f, src))
            prefetch_cuda_asts([src for _kw, _f, src in rendered])
            for kw, out_f, _src in rendered:
                hyg = run_hygiene(
                    [out_f],
                    audit_fn=audit_binary_and_sources,
                    check_duplicates=True,
                    check_dead_helpers=True,
                    check_naming=True,
                )
                self.assertTrue(hyg["passed"], f"D=512 hygiene failed on {kw}: {hyg['violations']}")
                self.assertEqual(hyg["dead_helpers_report"]["dead_count"], 0, f"Dead helpers in {kw}: {hyg['dead_helpers']}")
                self.assertEqual(hyg["duplicates"]["clones"], 0, f"Clones in {kw}: {hyg['duplicates']}")

    def test_25_repack_nvfp4_gguf_policy_guards_and_source_hygiene(self) -> None:
        """Phase 2 catalog coverage, fail-closed SM/alignment guards, and ASCII/no-ifdef check across all 52 modes."""
        cat = build_codegen_catalog()
        self.assertIn("repack", cat["ops"])
        for m in REPACK_MODES:
            self.assertIn(m, cat["ops"]["repack"]["quants"])
        for q in (*MODERN_GEMV_QUANTS, *GGUF_QUANTS):
            self.assertIn(q, cat["ops"]["gemv"]["quants"])
        for q in (*MODERN_IMMA_QUANTS, *GGUF_QUANTS):
            self.assertIn(q, cat["ops"]["imma"]["quants"])

        # Fail-closed SM guards for QMMA FP8 / NVFP4 and GGUF IMMA
        for q in ("nvfp4_qmma", "mxfp8", "fp8_e4m3_b128", "fp8_e5m2_b128"):
            for bad_sm in ("sm_61", "sm_75", "sm_80", "sm_86"):
                with self.assertRaises(ValueError, msg=f"{q} should fail on {bad_sm}"):
                    synthesize_policies(op="imma", sm=bad_sm, quant=q)
        for bad_sm in ("sm_61", "sm_75"):
            with self.assertRaises(ValueError):
                synthesize_policies(op="imma", sm=bad_sm, quant="nvfp4_k16")
            with self.assertRaises(ValueError):
                synthesize_policies(op="imma", sm=bad_sm, quant="q4_k")

        # Fail-closed alignment guards
        with self.assertRaises(ValueError):
            synthesize_policies(op="repack", sm="sm_89", quant="q8_inplace_xpose", n_dim=48, k_dim=64)
        with self.assertRaises(ValueError):
            synthesize_policies(op="repack", sm="sm_89", quant="w8a8_g128", k_dim=96)
        with self.assertRaises(ValueError):
            synthesize_policies(op="gemv", sm="sm_89", quant="nvfp4", k_dim=96)
        with self.assertRaises(ValueError):
            synthesize_policies(op="gemv", sm="sm_89", quant="q4_k", k_dim=128)
        with self.assertRaises(ValueError):
            synthesize_policies(op="gemv", sm="sm_89", quant="trit5", k_dim=64)

        all_cases = [
            *[("repack", m) for m in REPACK_MODES],
            *[("gemv", q) for q in MODERN_GEMV_QUANTS],
            *[("imma", q) for q in MODERN_IMMA_QUANTS],
            *[("gemv", q) for q in GGUF_QUANTS],
            *[("imma", q) for q in GGUF_QUANTS],
        ]
        for op, q in all_cases:
            sm_t = "sm_89" if (op == "imma" and q in ("nvfp4_qmma", "mxfp8", "fp8_e4m3_b128", "fp8_e5m2_b128")) else ("sm_80" if op == "imma" else "sm_61")
            pl = synthesize_policies(op=op, sm=sm_t, quant=q, k_dim=(max(256, GGUF_BLOCK_ELEMS.get(q, 128) * 2) if op != "repack" else 256))
            src = render_kernel_source(plan=pl, cand=pl["candidates"][0], kernel_name=pl["kernel_name"], standalone=True)
            self.assertTrue(src.isascii(), f"Non-ASCII in {op}/{q}")
            self.assertNotIn("__CUDA_ARCH__", src, f"__CUDA_ARCH__ leaked in {op}/{q}")

    def test_27_exl3_fitq2_policy_coprime_sqnr_and_source_hygiene(self) -> None:
        """Phase 3 EXL3/FITQ2/vdict/tile_page4k contracts, coprime lattice guard, SQNR/heal math, and zero leaks."""
        cat = build_codegen_catalog()
        self.assertIn("tile_page4k", REPACK_MODES)
        self.assertIn("tile_page4k", cat["ops"]["repack"]["quants"])
        for q in EXL3_FITQ2_VDICT_QUANTS:
            self.assertIn(q, cat["ops"]["gemv"]["quants"])
            self.assertIn(q, cat["ops"]["imma"]["quants"])

        # Coprime lattice validator MUST pass all split FITQ2 codes and reject gcd > 1 / non-positive scales
        for name, spec in FITQ2_SPECS.items():
            fam, v, _l, ksc, wc, _wf, fb, sc, dl, _c256, _uh, _bpw = spec
            self.assertEqual((256 // v) * ksc, 32 * wc, f"Ring bit count mismatch for {name}")
            self.assertIn(fam, range(7))
            if fb > 0:
                validate_coprime_lattice(sc, dl)
        for bad_sc, bad_dl in ((4, 2), (8, 4), (6, 9), (0, 1), (1, -3)):
            with self.assertRaises(ValueError, msg=f"Should reject non-coprime ({bad_sc}, {bad_dl})"):
                validate_coprime_lattice(bad_sc, bad_dl)

        # Shannon Gaussian SQNR and closed-form row-scale heal
        self.assertAlmostEqual(shannon_gaussian_sqnr_db(4.0), 24.08239965, places=5)
        with self.assertRaises(ValueError):
            shannon_gaussian_sqnr_db(0.0)
        self.assertAlmostEqual(row_scale_heal_alpha([2.0, 4.0], [1.0, 2.0]), 1.15, places=6)
        self.assertAlmostEqual(row_scale_heal_alpha([1.08, 2.16], [1.0, 2.0]), 1.08, places=6)
        self.assertEqual(row_scale_heal_alpha([1.0, 2.0], [0.0, 0.0]), 1.0)
        with self.assertRaises(ValueError):
            row_scale_heal_alpha([1.0], [1.0, 2.0])

        # Fail-closed SM guards for Phase 3 IMMA
        for bad_sm in ("sm_61", "sm_75"):
            for q in ("exl3_bytesum_4b", "fq5", "fitq_t2", "dict4d_sym64_16b", "mxfp4_prmt"):
                with self.assertRaises(ValueError, msg=f"imma/{q} must fail on {bad_sm}"):
                    synthesize_policies(op="imma", sm=bad_sm, quant=q)

        # Standalone emitted sources must be ASCII-clean, zero __CUDA_ARCH__, zero dead brand refs,
        # and auto-selected sm_80 launch bounds must clamp min_ctas <= 16 for cross-rung portability.
        for op, q in [("repack", "tile_page4k"), *[("gemv", x) for x in EXL3_FITQ2_VDICT_QUANTS], *[("imma", x) for x in EXL3_FITQ2_VDICT_QUANTS]]:
            sm_t = "sm_80" if op == "imma" else "sm_61"
            k_dim = 512 if q == "plain8_g512" else 256
            pl = synthesize_policies(op=op, sm=sm_t, quant=q, k_dim=k_dim)
            self.assertLessEqual(pl["candidates"][0]["min_ctas"], 16, f"min_ctas > 16 breaks sm_86/89/120a on {op}/{q}")
            src = render_kernel_source(plan=pl, cand=pl["candidates"][0], kernel_name=pl["kernel_name"], standalone=True)
            self.assertTrue(src.isascii(), f"Non-ASCII in {op}/{q}")
            self.assertNotIn("__CUDA_ARCH__", src, f"__CUDA_ARCH__ leaked in {op}/{q}")
            self.assertNotIn("ftql", src.lower(), f"Non-portable name leaked in {op}/{q}")

    def test_29_cross_rung_isa_fail_closed_and_hygiene(self) -> None:
        """Phase 4 rung_isa catalog, fail-closed SM/capmerc guards, and ASCII/no-ifdef check across all 13 modes."""
        cat = build_codegen_catalog()
        self.assertIn("rung_isa", cat["ops"])
        for m in RUNG_ISA_MODES:
            self.assertIn(m, cat["ops"]["rung_isa"]["quants"])

        # Legal SM pairings emit clean ASCII source with zero __CUDA_ARCH__
        legal = [
            ("dp4a_4row", "sm_61"),
            ("hmma_884", "sm_70"),
            ("imma_8816_s8", "sm_75"),
            ("imma_8832_s4", "sm_75"),
            ("bmma_88128_xor", "sm_75"),
            ("bmma_168256_and", "sm_89"),
            ("bmma_168256_and", "sm_90a"),
            ("wgmma_fp8_ws", "sm_90a"),
            ("wgmma_s8_tma", "sm_90a"),
            ("tcgen05_utcimma", "sm_100a"),
            ("tcgen05_utcomma_fp4", "sm_100a"),
            ("tcgen05_s8_tma", "sm_100a"),
            ("omma_sf_nvfp4", "sm_120a"),
            ("omma_sf_mxfp4", "sm_120a"),
            ("transposed_imma_s8", "sm_120a"),
        ]
        for q, sm in legal:
            pl = synthesize_policies(op="rung_isa", sm=sm, quant=q, k_dim=256)
            src = render_kernel_source(plan=pl, cand=pl["candidates"][0], kernel_name=pl["kernel_name"], standalone=True)
            self.assertTrue(src.isascii(), f"Non-ASCII in rung_isa/{q}@{sm}")
            self.assertNotIn("__CUDA_ARCH__", src, f"__CUDA_ARCH__ leaked in rung_isa/{q}@{sm}")
            self.assertNotIn("ftql", src.lower(), f"Non-portable name leaked in rung_isa/{q}@{sm}")

        # Fail-closed cross-rung illegal pairings
        illegal = [
            ("hmma_884", "sm_89"),
            ("imma_8832_s4", "sm_90a"),
            ("bmma_88128_xor", "sm_90a"),
            ("bmma_168256_and", "sm_75"),
            ("bmma_168256_and", "sm_100a"),
            ("bmma_168256_and", "sm_120a"),
            ("wgmma_fp8_ws", "sm_89"),
            ("wgmma_fp8_ws", "sm_100a"),
            ("tcgen05_utcimma", "sm_120a"),
            ("tcgen05_s8_tma", "sm_120a"),
            ("tcgen05_utcomma_fp4", "sm_107a"),
            ("omma_sf_nvfp4", "sm_100a"),
            ("omma_sf_nvfp4", "sm_89"),
            ("omma_sf_mxfp4", "sm_89"),
            ("transposed_imma_s8", "sm_75"),
        ]
        for q, bad_sm in illegal:
            with self.assertRaises(ValueError, msg=f"rung_isa/{q} must fail on {bad_sm}"):
                synthesize_policies(op="rung_isa", sm=bad_sm, quant=q)

        # Plain sm_90 / sm_120 canonicalize to sm_90a / sm_120a cleanly
        self.assertEqual(synthesize_policies(op="rung_isa", sm="sm_90", quant="wgmma_fp8_ws")["sm"], "sm_90a")
        self.assertEqual(synthesize_policies(op="rung_isa", sm="sm_120", quant="omma_sf_mxfp4")["sm"], "sm_120a")

        # --experimental-capmerc-e0m3 allowed strictly on omma_sf_nvfp4 (4X) @ sm_120a/sm_121a
        pl_ok = synthesize_policies(op="rung_isa", sm="sm_120a", quant="omma_sf_nvfp4", experimental_capmerc_e0m3=True)
        self.assertTrue(any("EXPERIMENTAL_CAPMERC_E0M3" in w for w in pl_ok["warnings"]))
        for bad_q, bad_sm in (("omma_sf_mxfp4", "sm_120a"), ("omma_sf_nvfp4", "sm_107a"), ("omma_sf_nvfp4", "sm_89")):
            with self.assertRaises(ValueError):
                synthesize_policies(op="rung_isa", sm=bad_sm, quant=bad_q, experimental_capmerc_e0m3=True)

    def test_30_prefill_verify_gdn_moe_contracts(self) -> None:
        """Phase 5 catalog coverage, fail-closed SM/head_dim guards, and portable ASCII/no-ifdef source emission."""
        cat = build_codegen_catalog()
        for op_name, modes in (
            ("attn_prefill", ATTN_PREFILL_MODES),
            ("attn_verify", ATTN_VERIFY_MODES),
            ("gdn_ssm", GDN_SSM_MODES),
            ("moe_gemm", MOE_GEMM_MODES),
        ):
            self.assertIn(op_name, cat["ops"])
            for m in modes:
                self.assertIn(m, cat["ops"][op_name]["quants"])
                pl = synthesize_policies(op=op_name, sm="sm_89", quant=m)
                src = render_kernel_source(plan=pl, cand=pl["candidates"][0], kernel_name=pl["kernel_name"], standalone=True)
                self.assertTrue(src.isascii(), f"Non-ASCII in {op_name}/{m}")
                self.assertNotIn("__CUDA_ARCH__", src, f"__CUDA_ARCH__ leaked in {op_name}/{m}")
                self.assertNotIn("ftql", src.lower(), f"Non-portable name leaked in {op_name}/{m}")

        # Fail-closed SM guards: attn_prefill & router_plan_last_cta require sm_80+
        for bad_sm in ("sm_61", "sm_70", "sm_75"):
            with self.assertRaises(ValueError):
                synthesize_policies(op="attn_prefill", sm=bad_sm, quant="flash_i8")
            with self.assertRaises(ValueError):
                synthesize_policies(op="moe_gemm", sm=bad_sm, quant="router_plan_last_cta")
        # attn_verify 128t must stay 2-arg __launch_bounds__(128, 8) to avoid sm_90a 32-reg spill
        pl_v = synthesize_policies(op="attn_verify", sm="sm_89", quant="q8_verify")
        self.assertFalse(pl_v["candidates"][0]["use_1arg_launch_bounds"])
        self.assertEqual(pl_v["candidates"][0]["min_ctas"], 8)

    def test_31_occupancy_cliff_gates(self) -> None:
        """Hard occupancy-cliff detection in ptxas_tool and ncu_diff regression gate."""
        from gpu_diag_lib.diff_tool import diff_reports
        from gpu_diag_lib.ptxas_tool import _analyze_occ_cliff

        # sm_89 256t: 128 regs = 2 CTA/SM (33.3%), 135 regs = 1 CTA/SM (16.7%, -50% drop!)
        cliff = _analyze_occ_cliff("sm_89", 135, 0, 256, 0)
        self.assertIsNotNone(cliff)
        assert cliff is not None
        self.assertEqual(cliff["cliff_reg"], 128)
        self.assertEqual(cliff["reg_over"], 7)
        self.assertEqual(cliff["prev_ctas"], 2)
        self.assertEqual(cliff["cur_ctas"], 1)
        self.assertGreaterEqual(cliff["occ_drop_rel"], 0.5)
        # Clean 128-reg tier and intentional wide 216-reg kernel must NOT false-positive
        self.assertIsNone(_analyze_occ_cliff("sm_89", 128, 0, 256, 0))
        self.assertIsNone(_analyze_occ_cliff("sm_89", 216, 0, 256, 0))

        with tempfile.TemporaryDirectory(prefix="gd_occ_diff_") as td:
            b_p = Path(td) / "before.json"
            a_p = Path(td) / "after.json"
            base = {
                "kind": "ncu",
                "kernels": [{
                    "short_name": "k_gemm",
                    "headline": {
                        "duration_us": 100.0,
                        "local_spill_insts": 0,
                        "shared_bc_total": 0,
                        "mio_stall_pct": 2.0,
                        "theoretical_occ_pct": 33.3,
                        "achieved_occ_pct": 31.0,
                        "regs_per_thread": 128,
                    },
                }],
            }
            aft = {
                "kind": "ncu",
                "kernels": [{
                    "short_name": "k_gemm",
                    "headline": {
                        "duration_us": 101.0,
                        "local_spill_insts": 0,
                        "shared_bc_total": 0,
                        "mio_stall_pct": 2.0,
                        "theoretical_occ_pct": 16.7,
                        "achieved_occ_pct": 15.5,
                        "regs_per_thread": 135,
                    },
                }],
            }
            b_p.write_text(json.dumps(base), encoding="utf-8")
            a_p.write_text(json.dumps(aft), encoding="utf-8")
            ok, rep = diff_reports(b_p, a_p, max_regress_pct=5.0)
            self.assertFalse(ok)
            self.assertTrue(any("OCCUPANCY_CLIFF REGRESSION" in r and "128 -> 135" in r for r in rep["regressions"]), rep["regressions"])
            self.assertTrue(any("ACHIEVED_OCCUPANCY REGRESSION" in r for r in rep["regressions"]), rep["regressions"])

    def test_32_train_bwd_and_opt_contracts(self) -> None:
        """Phase 6 train_bwd/train_opt catalog, fail-closed SM guards, and portable ASCII/no-ifdef emission."""
        cat = build_codegen_catalog()
        for op_name, modes in (("train_bwd", TRAIN_BWD_MODES), ("train_opt", TRAIN_OPT_MODES)):
            self.assertIn(op_name, cat["ops"])
            for m in modes:
                self.assertIn(m, cat["ops"][op_name]["quants"])
                pl = synthesize_policies(op=op_name, sm="sm_89", quant=m)
                src = render_kernel_source(plan=pl, cand=pl["candidates"][0], kernel_name=pl["kernel_name"], standalone=True)
                self.assertTrue(src.isascii(), f"Non-ASCII in {op_name}/{m}")
                self.assertNotIn("__CUDA_ARCH__", src, f"__CUDA_ARCH__ leaked in {op_name}/{m}")
                self.assertNotIn("ftql", src.lower(), f"Non-portable name leaked in {op_name}/{m}")
        for bad_sm in ("sm_61", "sm_70", "sm_75"):
            with self.assertRaises(ValueError):
                synthesize_policies(op="train_bwd", sm=bad_sm, quant="ozaki2_crt_gemm")
        for bad_sm in ("sm_61", "sm_75", "sm_80", "sm_86"):
            with self.assertRaises(ValueError):
                synthesize_policies(op="train_bwd", sm=bad_sm, quant="fp8_bwd_2lvl")

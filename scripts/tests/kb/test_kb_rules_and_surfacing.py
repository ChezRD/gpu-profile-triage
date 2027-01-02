"""Contract & live-silicon tests for SYNC-08, SYNC-09, SYNC-06 relaxed poll, AUDIT_DIVERGENT_LDC, AUDIT_HALF_ZERO_IMMA_K32, and pervasive ANTI+WIN KB surfacing."""
from __future__ import annotations

import json
import shutil
import subprocess
import unittest

from gpu_diag_lib.ptxas_tool import nvcc_arch_flags

from ..fixtures import load_fixture
from ..helpers import GpuDiagTestCase, run_diag


class KbRulesAndSurfacingTests(GpuDiagTestCase):
    def test_01_sync08_inline_ptx_missing_early_clobber(self) -> None:
        """Multi-inst inline PTX writing %0 before later reads of %1/%2 without '&' MUST fail hygiene; single-inst and '=&r' MUST pass."""
        bad_cu = self.td / "bad_clobber.cu"
        bad_cu.write_text(
            load_fixture("kb/test_kb_rules_and_surfacing/test_01_sync08_inline_ptx_missing_early_clobber.cu"),
            encoding="utf-8",
        )
        out_bad = self.td / "hyg_bad_clobber.json"
        res_bad = run_diag("hygiene", str(bad_cu), "--strict", "--no-dup-check", "--out", str(out_bad), check=False)
        self.assertEqual(res_bad.returncode, 1, f"Expected FAIL on missing early-clobber:\n{res_bad.stdout}")
        data_bad = json.loads(out_bad.read_text(encoding="utf-8"))
        rules_bad = {v["rule"] for v in data_bad["violations"]}
        self.assertIn("SYNC-08_INLINE_PTX_MISSING_EARLY_CLOBBER", rules_bad)
        # KB ANTI+WIN surfacing in both JSON and compact CLI output
        kb_ids = {p["anti"]["id"] for p in data_bad.get("kb_guidance") or [] if p.get("anti")} | {
            p["win"]["id"] for p in data_bad.get("kb_guidance") or [] if p.get("win")
        }
        self.assertIn("inline-ptx-early-clobber-and-pdl-const-restrict-acqbulk-elimination", kb_ids)
        self.assertIn("KB ", res_bad.stdout)

        good_cu = self.td / "good_clobber.cu"
        good_cu.write_text(
            load_fixture("kb/test_kb_rules_and_surfacing/test_01_sync08_inline_ptx_missing_early_clobber_02.cu"),
            encoding="utf-8",
        )
        out_good = self.td / "hyg_good_clobber.json"
        res_good = run_diag("hygiene", str(good_cu), "--strict", "--no-dup-check", "--out", str(out_good))
        self.assertEqual(res_good.returncode, 0, res_good.stdout)
        data_good = json.loads(out_good.read_text(encoding="utf-8"))
        self.assertNotIn("SYNC-08_INLINE_PTX_MISSING_EARLY_CLOBBER", {v["rule"] for v in data_good["violations"]})

    def test_02_sync09_pdl_const_restrict_and_live_sm90_sass_verify(self) -> None:
        """PDL griddepcontrol.wait inside __global__ with const __restrict__ params MUST fail SYNC-09; non-const MUST pass."""
        bad_pdl = self.td / "bad_pdl.cu"
        bad_pdl.write_text(
            load_fixture("kb/test_kb_rules_and_surfacing/test_02_sync09_pdl_const_restrict_and_live_sm90_.cu"),
            encoding="utf-8",
        )
        out_bad = self.td / "hyg_bad_pdl.json"
        res_bad = run_diag("hygiene", str(bad_pdl), "--strict", "--no-dup-check", "--out", str(out_bad), check=False)
        self.assertEqual(res_bad.returncode, 1, res_bad.stdout)
        data_bad = json.loads(out_bad.read_text(encoding="utf-8"))
        self.assertIn("SYNC-09_PDL_CONST_RESTRICT_ACQBULK_ELISION", {v["rule"] for v in data_bad["violations"]})

        good_pdl = self.td / "good_pdl.cu"
        good_pdl.write_text(
            load_fixture("kb/test_kb_rules_and_surfacing/test_02_sync09_pdl_const_restrict_and_live_sm90__02.cu"),
            encoding="utf-8",
        )
        out_good = self.td / "hyg_good_pdl.json"
        res_good = run_diag("hygiene", str(good_pdl), "--strict", "--no-dup-check", "--out", str(out_good))
        self.assertEqual(res_good.returncode, 0, res_good.stdout)

        if shutil.which("nvcc") and shutil.which("cuobjdump"):
            cubin_bad = self.td / "bad_pdl.cubin"
            cubin_good = self.td / "good_pdl.cubin"
            subprocess.run(["nvcc", "-O3", *nvcc_arch_flags("sm_90"), "-cubin", str(bad_pdl), "-o", str(cubin_bad)], capture_output=True, text=True, check=True)
            subprocess.run(["nvcc", "-O3", *nvcc_arch_flags("sm_90"), "-cubin", str(good_pdl), "-o", str(cubin_good)], capture_output=True, text=True, check=True)
            sv_bad = run_diag("sass-verify", str(cubin_bad), "--expect", "pdl_wait", check=False)
            self.assertNotEqual(sv_bad.returncode, 0, "Expected sass-verify pdl_wait to catch deleted ACQBULK on const __restrict__")
            sv_good = run_diag("sass-verify", str(cubin_good), "--expect", "pdl_wait")
            self.assertEqual(sv_good.returncode, 0, sv_good.stdout)

    def test_03_sync06_release_without_acquire_relaxed_spin_poll(self) -> None:
        """st.release.gpu paired with ld.relaxed.gpu inside a loop MUST trigger SYNC-06_RELAXED_SPIN_POLL; ld.acquire.gpu MUST pass."""
        bad_cu = self.td / "bad_relaxed_poll.cu"
        bad_cu.write_text(
            load_fixture("kb/test_kb_rules_and_surfacing/test_03_sync06_release_without_acquire_relaxed_s.cu"),
            encoding="utf-8",
        )
        out_bad = self.td / "hyg_relaxed.json"
        res_bad = run_diag("hygiene", str(bad_cu), "--no-dup-check", "--out", str(out_bad))
        self.assertEqual(res_bad.returncode, 0, res_bad.stdout)
        data_bad = json.loads(out_bad.read_text(encoding="utf-8"))
        self.assertIn("SYNC-06_RELAXED_SPIN_POLL", {v["rule"] for v in data_bad["violations"]})
        kb_ids = {p["anti"]["id"] for p in data_bad.get("kb_guidance") or [] if p.get("anti")} | {
            p["win"]["id"] for p in data_bad.get("kb_guidance") or [] if p.get("win")
        }
        self.assertIn("cuda-graph-node-priority-and-busy-spin-utilization-illusion", kb_ids)

        good_cu = self.td / "good_acq_poll.cu"
        good_cu.write_text(
            load_fixture("kb/test_kb_rules_and_surfacing/test_03_sync06_release_without_acquire_relaxed_s_02.cu"),
            encoding="utf-8",
        )
        out_good = self.td / "hyg_acq.json"
        run_diag("hygiene", str(good_cu), "--no-dup-check", "--out", str(out_good))
        data_good = json.loads(out_good.read_text(encoding="utf-8"))
        self.assertNotIn("SYNC-06_RELAXED_SPIN_POLL", {v["rule"] for v in data_good["violations"]})

    @unittest.skipUnless(shutil.which("nvcc") and shutil.which("cuobjdump"), "Requires nvcc + cuobjdump")
    def test_04_live_audit_divergent_ldc_and_half_zero_imma_k32_with_kb_pairs(self) -> None:
        """Live sm_89 audit MUST flag divergent LDC c[bank][R*] and half-zeroed m16n8k32, and surface ANTI+WIN KB pairs."""
        bad_cu = self.td / "bad_sass_rules.cu"
        bad_cu.write_text(
            load_fixture("kb/test_kb_rules_and_surfacing/test_04_live_audit_divergent_ldc_and_half_zero_i.cu"),
            encoding="utf-8",
        )
        bad_cubin = self.td / "bad_sass_rules.cubin"
        subprocess.run(["nvcc", "-O3", *nvcc_arch_flags("sm_89"), "-cubin", str(bad_cu), "-o", str(bad_cubin)], capture_output=True, text=True, check=True)
        aud_json = self.td / "aud_bad_sass.json"
        res = run_diag("audit", "--binary", str(bad_cubin), "--out", str(aud_json), check=False)
        self.assertEqual(res.returncode, 2, f"Expected EXIT 2 warnings:\n{res.stdout}")
        ad = json.loads(aud_json.read_text(encoding="utf-8"))
        self.assertGreaterEqual(ad["summary"]["divergent_ldc_warning_count"], 1)
        self.assertGreaterEqual(ad["summary"]["half_zero_imma_k32_warning_count"], 1)
        kb_g = ad.get("kb_guidance") or []
        kb_all_ids = {p[k]["id"] for p in kb_g for k in ("anti", "win") if p.get(k)}
        self.assertIn("byte-perm-16entry-register-lut-and-packed-3bit-sign-fold", kb_all_ids)
        self.assertIn("split-k32-zero-half-mma-anti-and-adjacent-lane-half-load-prefetch", kb_all_ids)
        self.assertIn("KB ", res.stdout)

        # sass-verify no_divergent_ldc catches k_div_ldc
        sv_fail = run_diag("sass-verify", str(bad_cubin), "--kernel", "k_div_ldc", "--expect", "no_divergent_ldc", check=False)
        self.assertNotEqual(sv_fail.returncode, 0)

        # Clean table16 + native m16n8k16 MUST have 0 divergent LDC and 0 half-zero IMMA warnings
        clean_cu = self.td / "clean_sass_rules.cu"
        clean_cu.write_text(
            load_fixture("kb/test_kb_rules_and_surfacing/test_04_live_audit_divergent_ldc_and_half_zero_i_02.cu"),
            encoding="utf-8",
        )
        clean_cubin = self.td / "clean_sass_rules.cubin"
        subprocess.run(["nvcc", "-O3", *nvcc_arch_flags("sm_89"), "-cubin", str(clean_cu), "-o", str(clean_cubin)], capture_output=True, text=True, check=True)
        aud_clean = self.td / "aud_clean_sass.json"
        res_c = run_diag("audit", "--binary", str(clean_cubin), "--out", str(aud_clean))
        self.assertEqual(res_c.returncode, 0, res_c.stdout)
        ac = json.loads(aud_clean.read_text(encoding="utf-8"))
        self.assertEqual(ac["summary"]["divergent_ldc_warning_count"], 0)
        self.assertEqual(ac["summary"]["half_zero_imma_k32_warning_count"], 0)
        sv_ok = run_diag("sass-verify", str(clean_cubin), "--expect", "no_divergent_ldc")
        self.assertEqual(sv_ok.returncode, 0, sv_ok.stdout)

    @unittest.skipUnless(shutil.which("nvcc") and shutil.which("cuobjdump"), "Requires nvcc + cuobjdump")
    def test_05_ptxas_matrix_surfaces_kb_pairs_on_spill(self) -> None:
        """ptxas-matrix failing with STACK > 0 MUST surface ANTI+WIN KB guidance (including anti-licm-volatile-lds)."""
        spill_cu = self.td / "spill_kb.cu"
        spill_cu.write_text(
            load_fixture("kb/test_kb_rules_and_surfacing/test_05_ptxas_matrix_surfaces_kb_pairs_on_spill.cu"),
            encoding="utf-8",
        )
        out_p = self.td / "ptxas_spill.json"
        res = run_diag("ptxas-matrix", str(spill_cu), "--archs", "sm_89", "--out", str(out_p), check=False)
        self.assertEqual(res.returncode, 1, res.stdout)
        pd = json.loads(out_p.read_text(encoding="utf-8"))
        kb_g = pd.get("kb_guidance") or []
        self.assertTrue(len(kb_g) >= 1, f"Expected kb_guidance on ptxas spill: {pd}")
        kb_ids = {p[k]["id"] for p in kb_g for k in ("anti", "win") if p.get(k)}
        self.assertTrue(
            "anti-licm-volatile-lds-and-hash-spill-barrier" in kb_ids
            or "register-cached-radix-topk-1024t-rf-spill-and-8bank-hist" in kb_ids,
            f"Expected spill KB recipes in {kb_ids}",
        )
        self.assertIn("KB ", res.stdout)

    def test_06_kb_signal_catalog_ids_all_exist_and_compact_manifest_shows_avoid(self) -> None:
        """Every recipe ID referenced by surface_kb_pairs_for_signals MUST exist in recipes-index.json and pair ANTI+WIN."""
        from gpu_diag_lib.kb_routing import SIGNAL_KB_PAIRS, surface_kb_pairs_for_signals
        from gpu_diag_lib.recipes_io import load_recipe_index

        recipes = load_recipe_index()
        by_id = {r["id"]: r for r in recipes}
        self.assertGreaterEqual(len(SIGNAL_KB_PAIRS), 12)
        for sig, spec in SIGNAL_KB_PAIRS.items():
            for role in ("anti", "win"):
                rid = spec.get(role)
                if rid:
                    self.assertIn(rid, by_id, f"Signal {sig} references unknown {role} recipe {rid!r}")
        pairs = surface_kb_pairs_for_signals(["AUDIT_DIVERGENT_LDC", "SYNC-08_INLINE_PTX_MISSING_EARLY_CLOBBER", "FAIAL_COST_BC_NONZERO"])
        self.assertEqual(len(pairs), 3)
        for p in pairs:
            self.assertTrue(p.get("anti") or p.get("win"))
            self.assertTrue(p.get("win"), f"Expected WIN fix alongside signal {p['signal']}")

        # Compact `show` on a manifest MUST display BOTH TRY: and AVOID: tags
        fake_man = self.td / "compact_man.json"
        fake_man.write_text(json.dumps({
            "kind": "manifest",
            "manifest_sha256": "deadbeef",
            "finding_count": 1,
            "grouped": True,
            "findings": [{
                "id": "F001",
                "severity": "HIGH",
                "impact_ms": 1.25,
                "category": "AUDIT_DIVERGENT_LDC",
                "title": "Divergent LDC c[3][R0]",
                "recommended_recipes": {
                    "try": ["byte-perm-16entry-register-lut-and-packed-3bit-sign-fold"],
                    "avoid": ["unaligned-q8-byte-load-storm-and-byte-perm-bit3-anti"],
                },
            }],
        }), encoding="utf-8")
        res_m = run_diag("show", str(fake_man))
        self.assertIn("TRY:byte-perm-16entry-register-lut-and-packed-3bit-sign-fold", res_m.stdout)
        self.assertIn("AVOID:unaligned-q8-byte-load-storm-and-byte-perm-bit3-anti", res_m.stdout)

    def test_07_hygiene_spill01_sync10_sync11_smem01_positive_negative_and_kb_guidance(self) -> None:
        """SPILL-01, SYNC-10, SYNC-11, and SMEM-01 MUST trigger on bad patterns, stay clean on fixes/opt-outs, and surface KB guidance."""
        bad_cu = self.td / "bad_4rules.cu"
        bad_cu.write_text(
            load_fixture("kb/test_kb_rules_and_surfacing/test_07_hygiene_spill01_sync10_sync11_smem01_pos.cu"),
            encoding="utf-8",
        )
        out_bad = self.td / "hyg_bad4.json"
        run_diag("hygiene", str(bad_cu), "--no-dup-check", "--no-dead-helpers", "--out", str(out_bad), check=False)
        hb = json.loads(out_bad.read_text(encoding="utf-8"))
        rules_b = {v["rule"] for v in hb["violations"]}
        for expected_rule in (
            "SPILL-01_NOINLINE_OUTPARAM_ACC_ARRAY",
            "SYNC-10_BAR_SYNC_ALIGNED_HAZARD",
            "SYNC-11_NONUNIFORM_SUBGROUP_SHFL_MASK",
            "SMEM-01_STATIC_AND_EXTERN_SMEM_MISALIGN",
        ):
            self.assertIn(expected_rule, rules_b, f"Missing {expected_rule} in {rules_b}")
        kb_ids = {p[k]["id"] for p in (hb.get("kb_guidance") or []) for k in ("anti", "win") if p.get(k)}
        self.assertIn("anti-licm-volatile-lds-and-hash-spill-barrier", kb_ids)
        self.assertIn("cuda-syncthreads-syncwarp-its-and-named-barriers", kb_ids)

        clean_cu = self.td / "clean_4rules.cu"
        clean_cu.write_text(
            load_fixture("kb/test_kb_rules_and_surfacing/test_07_hygiene_spill01_sync10_sync11_smem01_pos_02.cu"),
            encoding="utf-8",
        )
        out_clean = self.td / "hyg_clean4.json"
        run_diag("hygiene", str(clean_cu), "--no-dup-check", "--no-dead-helpers", "--out", str(out_clean), check=False)
        hc = json.loads(out_clean.read_text(encoding="utf-8"))
        rules_c = {v["rule"] for v in hc["violations"]}
        for forbidden_rule in (
            "SPILL-01_NOINLINE_OUTPARAM_ACC_ARRAY",
            "SYNC-10_BAR_SYNC_ALIGNED_HAZARD",
            "SYNC-11_NONUNIFORM_SUBGROUP_SHFL_MASK",
            "SMEM-01_STATIC_AND_EXTERN_SMEM_MISALIGN",
        ):
            self.assertNotIn(forbidden_rule, rules_c, f"False positive {forbidden_rule} on clean code: {hc['violations']}")

        optout_cu = self.td / "optout_4rules.cu"
        optout_cu.write_text(
            load_fixture("kb/test_kb_rules_and_surfacing/test_07_hygiene_spill01_sync10_sync11_smem01_pos_03.cu"),
            encoding="utf-8",
        )
        out_opt = self.td / "hyg_opt4.json"
        run_diag("hygiene", str(optout_cu), "--no-dup-check", "--no-dead-helpers", "--out", str(out_opt), check=False)
        ho = json.loads(out_opt.read_text(encoding="utf-8"))
        rules_o = {v["rule"] for v in ho["violations"]}
        for forbidden_rule in (
            "SPILL-01_NOINLINE_OUTPARAM_ACC_ARRAY",
            "SYNC-10_BAR_SYNC_ALIGNED_HAZARD",
            "SYNC-11_NONUNIFORM_SUBGROUP_SHFL_MASK",
            "SMEM-01_STATIC_AND_EXTERN_SMEM_MISALIGN",
        ):
            self.assertNotIn(forbidden_rule, rules_o, f"Opt-out failed to suppress {forbidden_rule}: {ho['violations']}")

    def test_08_kb_lint_hybrid_duplicate_detector_and_check_card(self) -> None:
        """Pure-stdlib 3-signal KB duplicate detector MUST fail closed on literal/numeric duplicates and pass on genuinely novel cards."""
        # 1. Paraphrased duplicate of an existing card sharing key terms + hex/decimal fingerprints -> FAIL (exit 1)
        dup_draft = self.td / "draft-duplicate-bytesum.md"
        dup_draft.write_text(
            load_fixture("kb/test_kb_rules_and_surfacing/test_08_kb_lint_hybrid_duplicate_detector_and_ch.md"),
            encoding="utf-8",
        )
        out_dup = self.td / "kbl_dup.json"
        r_dup = run_diag("kb-lint", "--check-card", str(dup_draft), "--out", str(out_dup), check=False)
        self.assertEqual(r_dup.returncode, 1, f"Expected DUPLICATE_KB_RECIPE failure:\n{r_dup.stdout}")
        dd = json.loads(out_dup.read_text(encoding="utf-8"))
        self.assertGreaterEqual(dd["stats"]["hard_duplicates"], 1)
        self.assertTrue(any("DUPLICATE_KB_RECIPE" in e for e in dd["errors"]))

        # 2. Genuinely novel card with distinct mechanism/constants -> PASS (exit 0) and report top-5 nearest neighbors
        novel_draft = self.td / "draft-novel-photonic-interconnect-calibration.md"
        novel_draft.write_text(
            load_fixture("kb/test_kb_rules_and_surfacing/test_08_kb_lint_hybrid_duplicate_detector_and_ch_02.md"),
            encoding="utf-8",
        )
        out_nov = self.td / "kbl_nov.json"
        r_nov = run_diag("kb-lint", "--check-card", str(novel_draft), "--out", str(out_nov), check=False)
        self.assertEqual(r_nov.returncode, 0, f"Unexpected failure on novel draft:\n{r_nov.stdout}")
        dn = json.loads(out_nov.read_text(encoding="utf-8"))
        self.assertEqual(dn["stats"]["hard_duplicates"], 0)
        self.assertEqual(len(dn["duplicate_audit"]["candidate_matches"]), 5)

    def test_09_critical_signal_kb_pairs_verdicts_coverage_and_contextual_triage(self) -> None:
        """Critical KB signals MUST pair valid verdicts, map every hard defect, keep op checklists balanced, and surface contextually."""
        from gpu_diag_lib.kb_routing import (
            SIGNAL_KB_PAIRS,
            _collect_op_checklists,
            recommend_for_finding,
            surface_kb_pairs_for_signals,
        )
        from gpu_diag_lib.recipes_io import load_recipe_index

        recipes = load_recipe_index()
        by_id = {r["id"]: r for r in recipes}

        # 1. No `win` slot in SIGNAL_KB_PAIRS may ever point to an ANTI card (and no `anti` slot may point to a WIN card).
        for sig, spec in SIGNAL_KB_PAIRS.items():
            w_id = spec.get("win")
            a_id = spec.get("anti")
            if w_id:
                self.assertNotEqual(by_id[w_id]["verdict"], "ANTI", f"{sig} win={w_id} is ANTI")
            if a_id:
                self.assertNotEqual(by_id[a_id]["verdict"], "WIN", f"{sig} anti={a_id} is WIN")

        # 2. All critical defect signals MUST resolve to non-empty, domain-appropriate KB pairs.
        expected_signal_ids = {
            "NSYS_GRAPH_NODE_TRACE_INFLATION": "nvcc-xptxas-split-compile-gencode-90a-and-nsys-graph-node",
            "AUDIT_HOST_POLLING_LOOP": "cuda-graph-conditional-while-autonomy",
            "FAIAL_COST_UA_UNCOALESCED": "planar-transposed-q8-act-and-sm61-cg-bypass",
            "FAIAL_COST_BC_NONZERO": "sts128-fp32-tile-padding-trap-and-xor-swizzle",
            "FAIAL_DRF_RACE": "cuda-syncthreads-syncwarp-its-and-named-barriers",
            "FAIAL_SYNC_BARRIER_DIV": "cuda-syncthreads-syncwarp-its-and-named-barriers",
            "FAIAL_SYNC_NAMED_BARRIER": "cuda-syncthreads-syncwarp-its-and-named-barriers",
            "FP_BITCAST_STORAGE_SMUGGLING": "zero-fp16-int32-smem-epilogue-fusion",
            "SPLITK_EMPTY_SPLIT_UNINIT_RETURN": "adaptive-split-k-kv-only-when-sm-starved",
            "SPLITK_ATOMIC_REDUCTION": "m1-decode-mma-streamk-spinlock-vs-dp4a-warp-gemv-anti",
            "SPLITK_UNBOUNDED_SLICES_NO_SCALE_ALIGN": "sub-4bit-sm-starved-tile-and-splitk-balance",
            "SPLITK_UNCONDITIONAL_BIAS_OR_RESIDUAL": "adaptive-split-k-kv-only-when-sm-starved",
            "SYNC-02_LEGACY_UNSYNCED_WARP_OP": "cuda-syncthreads-syncwarp-its-and-named-barriers",
            "SYNC-04_NAMED_BAR_COUNT_EXCEEDS_CTA": "cuda-syncthreads-syncwarp-its-and-named-barriers",
            "SYNC-07_GRID_SYNC_WITHOUT_COOP_CHECK": "ptx-memory-model-scopes-atomic-ref-mbarrier-and-cluster-sync",
            "MEM-05_MAX_DYN_SMEM_LOWERED_OR_UNCHECKED": "cp-async-stage-depth-vs-48kb-optin-and-smem-occupancy-cliff",
            "PTXAS_HAZARD_CODE": "sm90-wgmma-scaled0-st-async-fence-proxy-and-c7515-hazards",
            "ptxas warning : C7515: wgmma hazard": "sm90-wgmma-scaled0-st-async-fence-proxy-and-c7515-hazards",
        }
        for sig, want_slug in expected_signal_ids.items():
            pairs = surface_kb_pairs_for_signals([sig], max_pairs=2, recipes=recipes)
            self.assertEqual(len(pairs), 1, f"Signal {sig!r} surfaced no KB pair")
            got = {pairs[0][k]["id"] for k in ("anti", "win") if pairs[0].get(k)}
            self.assertIn(want_slug, got, f"Signal {sig!r} surfaced {got}, expected {want_slug!r}")

        # 3. Every op checklist MUST have both >=1 WIN/COND and >=1 ANTI so build_hot_op_checklists never drops an op.
        op_map = _collect_op_checklists(recipes, backend="cuda", framework="native")
        self.assertIn("gemm.projection", op_map)
        for op, roles in op_map.items():
            self.assertTrue(roles["win"], f"op_checklist[{op}] has empty win list")
            self.assertTrue(roles["anti"], f"op_checklist[{op}] has empty anti list")

        # 4. Critical triage scenarios MUST pull the right contextual recipes via recommend_for_finding.
        triage_cases = [
            (
                {"category": "NSYS_GRAPH_NODE_TRACE_INFLATION", "title": "nsys --cuda-graph-trace=node inflates cudaGraphLaunch 9.7x"},
                "try_recipes",
                "nvcc-xptxas-split-compile-gencode-90a-and-nsys-graph-node",
            ),
            (
                {"category": "NSYS_ALLOC_IN_HOT_WINDOW", "title": "cudaMallocAsync / cudaFree in hot decode window leaks pool memory"},
                "anti_warnings",
                "cuda-graph-untaken-cond-if-eager-fork-async-pool-leak-and-oob-atomic",
            ),
            (
                {"category": "NCU_RULE", "title": "MEMORY_BW_BOUND L2 miss rate 78% on k_attn_prefill_flash_i8", "evidence": {"short_name": "k_attn_prefill_flash_i8"}},
                "try_recipes",
                "head-grouped-l2-swizzle-and-cublas-align1-fp8-pad",
            ),
            (
                {"category": "NSYS_KERNEL", "title": "nvjet_tst_128x128_fp8_align1 slow cuBLAS GEMM N=129", "evidence": {"short_name": "nvjet_tst_128x128_fp8_align1"}},
                "try_recipes",
                "head-grouped-l2-swizzle-and-cublas-align1-fp8-pad",
            ),
            (
                {"category": "NCU_RULE", "title": "MEMORY_BW_BOUND on k_rmsnorm_fwht_quant", "evidence": {"short_name": "k_rmsnorm_fwht_quant"}},
                "try_recipes",
                "pure-reg-rhad256-rowstats-regcache-and-paired16-shfl",
            ),
            (
                {"category": "PTXAS_HAZARD", "title": "ptxas C7515 wgmma register hazard on sm_90a k_wgmma_gemm", "evidence": {"short_name": "k_wgmma_gemm"}},
                "try_recipes",
                "sm90-wgmma-scaled0-st-async-fence-proxy-and-c7515-hazards",
            ),
            (
                {"category": "NCU_RULE", "title": "COMPUTE_NO_TENSOR_CORES MXFP8 tcgen05 sm_120a k_mxfp8_gemm", "evidence": {"short_name": "k_mxfp8_gemm"}},
                "try_recipes",
                "sm100-sm120-mxfp8-unity-scale-tmem-p-and-2cta-tma",
            ),
        ]
        for finding, bucket, want_id in triage_cases:
            rec = recommend_for_finding(finding, recipes, backend="cuda", framework="native", max_try=3, max_anti=2)
            got_ids = [r["id"] for r in rec[bucket]]
            self.assertIn(want_id, got_ids, f"Finding {finding['title']!r} got {bucket}={got_ids}, expected {want_id!r}")


if __name__ == "__main__":
    unittest.main()

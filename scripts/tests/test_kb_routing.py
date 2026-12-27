"""Domain test module: KbRoutingTests."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import unittest
from pathlib import Path

from tests.helpers import (
    DIAG,
    GpuDiagTestCase,
    RECIPES_DIR,
    SKILL_DIR,
    _docker_daemon_ok,
    _has_cuobjdump_backend,
    run_diag,
)


class KbRoutingTests(GpuDiagTestCase):
    # 2. recipes index integrity, filtering, --read, fail-closed missing ID
    def test_02_recipes_index_integrity_and_cli(self) -> None:
        cuda_files = sorted(p.stem for p in RECIPES_DIR.glob("*.md"))
        metal_dir = RECIPES_DIR.parent / "recipes-metal"
        metal_files = sorted(p.stem for p in metal_dir.glob("*.md")) if metal_dir.is_dir() else []
        files = sorted(cuda_files + metal_files)
        self.assertTrue(cuda_files)
        self.assertTrue(metal_files, "Metal-only recipes should be separated in references/recipes-metal/")

        # Query all recipes as JSON
        res_all = run_diag("recipes", "--backend", "all", "--top", "500", "--json")
        payload = json.loads(res_all.stdout)
        self.assertEqual(payload["total_corpus"], len(files))
        self.assertEqual(payload["matched"], len(files))
        # Default --backend cuda excludes Metal-only pack
        res_cuda = run_diag("recipes", "--backend", "cuda", "--top", "500", "--json")
        cuda_ids = sorted(r["id"] for r in json.loads(res_cuda.stdout)["recipes"])
        self.assertEqual(cuda_ids, cuda_files)
        for new_spec_id in (
            "dmtp-cooperative-mtp-anchor-feeding-and-stream-overlap",
            "dspine-adjacent-causal-injection-block-drafting",
            "batched-mtp-step2-tree-and-soft-mtp-kl-distillation",
            "three-way-hybrid-speculative-tree-mtp-diffusion-suffix",
            "cpu-moe-offload-ccx-numa-thread-sweep-and-dimm-thermal-trap",
            "moe-speculative-expert-budgeting-cache-aware-pruning-and-skew-entropy",
            "pcie-multi-gpu-tp-decode-pp-prefill-and-posted-write-p2p",
            "nvme-moe-streaming-buffered-vs-odirect-btrfs-zstd-and-tmpfs-traps",
            "resident-moe-identity-slot-order-and-cross-gpu-boundary-fusion-parity",
            "nvfp4-ampere-tc-two-limb-fp16-input-and-warp-splitk",
            "lent-vram-block-streaming-vision-and-side-encoders",
            "decode-attention-reg-kv-tensor-cores-and-v-skip-sparsity-anti",
            "turboquant-fwht-rotated-kv-and-qjl-1bit-residual-softmax-trap",
            "batch-invariant-fixed-split-kv-and-deterministic-reduction-order",
            "flashattention4-conditional-softmax-rescaling-and-fma-exp2-offload",
            "piecewise-cuda-graph-pool-vram-bloat-and-exec-update",
            "hierarchical-kv-offload-layer-first-vs-page-first-pcie-dma-coalescing",
            "nvfp4-mla-native-fp4-attention-and-selective-rope-residual",
            "dual-batch-overlap-dbo-and-shared-expert-ep-hiding",
        ):
            self.assertIn(new_spec_id, files)
        idx_ids = sorted(r["id"] for r in payload["recipes"])
        self.assertEqual(idx_ids, files)
        for r in payload["recipes"]:
            self.assertTrue(Path(r["path"]).is_file(), f"Missing recipe file for {r['id']}")

        # Filter combinations
        res_cuda_win = run_diag("recipes", "--backend", "cuda", "--verdict", "WIN", "--source", "core", "--json")
        cw = json.loads(res_cuda_win.stdout)
        self.assertGreater(cw["matched"], 10)
        self.assertTrue(all(r["verdict"] == "WIN" and r["source"] == "core" for r in cw["recipes"]))

        res_anti = run_diag("recipes", "--backend", "all", "--verdict", "ANTI", "--query", "roofline|memcpy|spill", "--top", "10")
        self.assertIn("single-launch-bytes-set-the-bandwidth-roofline", res_anti.stdout)

        # --read (text & JSON)
        res_read = run_diag(
            "recipes", "--read",
            "single-launch-bytes-set-the-bandwidth-roofline",
            "zero-fp16-int32-smem-epilogue-fusion",
        )
        self.assertIn("## Hardware & Mathematical Mechanism", res_read.stdout)
        self.assertIn("## Actionable Rule", res_read.stdout)
        self.assertIn("single-launch-bytes-set-the-bandwidth-roofline", res_read.stdout)
        self.assertIn("zero-fp16-int32-smem-epilogue-fusion", res_read.stdout)

        res_read_json = run_diag("recipes", "--read", "zero-fp16-int32-smem-epilogue-fusion", "--json")
        rj = json.loads(res_read_json.stdout)
        self.assertEqual(rj["count"], 1)
        self.assertEqual(rj["recipes"][0]["id"], "zero-fp16-int32-smem-epilogue-fusion")

        # Fail-closed on nonexistent ID
        res_miss = run_diag("recipes", "--read", "nonexistent-recipe-xyz", check=False)
        self.assertNotEqual(res_miss.returncode, 0)

        # Ensure zero banned engine/flag leaks in index output
        banned = re.compile(
            r"\b(?:OPT_[A-Z0-9_]+|SGL_|VLLM_|MLX_|TORCH_|TRITON_|sglang|vllm|pytorch|flashinfer|deepgemm|tensorrt-llm|trt-llm|inference-engine|runs/|task/|RESULT\.md)\b",
            re.I,
        )
        for r in payload["recipes"]:
            for col in ("op", "bottleneck", "backend", "verdict", "hook"):
                self.assertIsNone(banned.search(r[col]), f"Banned token in {r['id']}.{col}: {r[col]}")

    # 26. KB integrity (272 recipes, 0 broken links, 0 repo-name leaks) + past-session diagnosis-to-recipe routing
    def test_26_kb_integrity_and_session_diagnosis_routing(self) -> None:
        import sys as _sys
        _sys.path.insert(0, str(DIAG.parent))
        import gpu_diag as gd
        from gpu_diag_lib.kb_routing import recommend_for_finding

        recipes = gd.load_recipe_index()
        self.assertTrue(recipes)
        seen_ids: set[str] = set()
        for r in recipes:
            self.assertNotIn(r["id"], seen_ids, f"Duplicate recipe id: {r['id']}")
            seen_ids.add(r["id"])
            self.assertTrue(r["path"] and Path(r["path"]).is_file(), f"Missing recipe file for {r['id']}")
            self.assertIn(r["verdict"], ("WIN", "CONDITIONAL", "ANTI"))

        # Verify every recurring past-session diagnosis routes to its exact surgical KB card(s)
        cases = [
            (
                "host_usleep_polling",
                {"id": "F001", "category": "AUDIT_HOST_POLLING_LOOP", "severity": "HIGH", "impact_ms": 5.0,
                 "title": "main.cu:1635 usleep(50) mapped-memory polling loop", "evidence": {"pattern": "usleep(50)"}},
                "cuda-graph-conditional-while-autonomy",
                "host-usleep-polling-trap-and-cuda-event-or-mapped-wake",
            ),
            (
                "trit_verify_uncoalesced_shared_and_starved",
                {"id": "F002", "category": "NCU_KERNEL_TRIAGE", "severity": "HIGH", "impact_ms": 8.0,
                 "title": "trit_verify<32, 2, 1, 2>: UncoalescedSharedAccess + STS.128 + LDSM.16.M88.4 + SM_STARVED(grid=160, waves=0.67)",
                 "evidence": {"diagnoses": ["SM_STARVED", "SMEM_BANK_CONFLICTS"], "ncu_rules": ["UncoalescedSharedAccess"]}},
                "ldsm-x4-sts128-swizzle-phase-and-cp-async-zerofill",
                "sts128-fp32-tile-padding-trap-and-xor-swizzle",
            ),
            (
                "wy_factor_smem_fp32_tile",
                {"id": "F003", "category": "AUDIT_FP_MAT_SMEM_FLOAT_TILE", "severity": "HIGH", "impact_ms": 2.0,
                 "title": "wy_factor_i16: __shared__ float sm_L[96][104] and sm_ds[16][128+pad]",
                 "evidence": {"buffer": "sm_L[96][104]"}},
                "gdn-wy-fp32-smem-boundary-and-tri-alias",
                "sts128-fp32-tile-padding-trap-and-xor-swizzle",
            ),
            (
                "gdn_wy24_occupancy_cliff",
                {"id": "F004", "category": "NCU_KERNEL_TRIAGE", "severity": "HIGH", "impact_ms": 4.0,
                 "title": "k_gdn_tree_wy_ozaki2: SM_STARVED waves=0.71 occupancy_gap 19.3% split_dv",
                 "evidence": {"diagnoses": ["SM_STARVED", "OCCUPANCY_GAP_STALL_OR_TAIL"]}},
                "gdn-wy-m16-smem-cliff-and-split-dv-waves",
                None,
            ),
            (
                "attn_splitkv_part_ml_sparse_st",
                {"id": "F005", "category": "NCU_KERNEL_TRIAGE", "severity": "HIGH", "impact_ms": 3.0,
                 "title": "k_attn_verify_k5v5_imma_z: SPARSE_GLOBAL_ST on part_ml and SM_STARVED",
                 "evidence": {"diagnoses": ["SPARSE_GLOBAL_ST", "SM_STARVED"]}},
                "split-kv-makespan-heuristic-and-warp-parallel-merge",
                None,
            ),
            (
                "prefill_64k_flash_attn",
                {"id": "F006", "category": "NSYS_KERNEL", "severity": "HIGH", "impact_ms": 16810.0,
                 "title": "k_flash_attn_imma_l2i8_t prefill 64k SFU_OR_EPILOGUE_BOUND softmax",
                 "evidence": {"pattern": "SFU_OR_EPILOGUE_BOUND"}},
                "attn-prefill-64k-compute-and-sfu-roofline",
                "int8-softmax-fixed-p127-underflow-collapse",
            ),
            (
                "moe_coalesce_atoms",
                {"id": "F007", "category": "NCU_KERNEL_TRIAGE", "severity": "HIGH", "impact_ms": 1.5,
                 "title": "k_moe_group_coalesce lru_plan: ATOMS atomicMin atomicAdd contention",
                 "evidence": {"diagnoses": ["BARRIER_BOUND"], "faial_cost": "ATOMS"}},
                "moe-warp-match-aggregated-routing-atomics",
                None,
            ),
            (
                "moe_pcie_offload",
                {"id": "F008", "category": "NSYS_PCIE_MEMCPY", "severity": "HIGH", "impact_ms": 12.0,
                 "title": "MoE cold expert offload H2D PCIe transfers during MTP decode",
                 "evidence": {"h2d_calls": 42}},
                "moe-pcie-vs-cpu-reuse-threshold-and-kv-pin-clash",
                None,
            ),
            (
                "audit_register_spill",
                {"id": "F009", "category": "AUDIT_SPILL", "severity": "HIGH", "impact_ms": 2.5,
                 "title": "k_gemm_trellis: SPILL_BOUND 128 B local stack spill",
                 "evidence": {"stack_bytes": 128}},
                "zero-stack-local-spill-ban",
                None,
            ),
            (
                "mhc_birkhoff_and_hc_norm",
                {"id": "F010", "category": "NSYS_KERNEL", "severity": "MEDIUM", "impact_ms": 1.2,
                 "title": "k_mhc_birkhoff_sinkhorn and hc_r3_gather_norm_i8",
                 "evidence": {}},
                "mhc-birkhoff-3d-dual-newton-warp-registers",
                None,
            ),
            (
                "spec_tree_m24_cliff",
                {"id": "F011", "category": "NSYS_KERNEL", "severity": "HIGH", "impact_ms": 6.0,
                 "title": "dflash speculative tree verify M=24 tile cliff",
                 "evidence": {}},
                "speculative-tree-tile-cliff-and-marginal-survival-stop",
                None,
            ),
            (
                "engram_nvme_lookup",
                {"id": "F012", "category": "NSYS_PCIE_MEMCPY", "severity": "HIGH", "impact_ms": 4.0,
                 "title": "engram conditional_memory lookup_table nvme prefetch stall",
                 "evidence": {}},
                "lookup-table-placement-by-prefetch-deadline",
                None,
            ),
            (
                "kv_hadamard_mean_trap",
                {"id": "F013", "category": "AUDIT_FP_MAT_KV_OR_STATE", "severity": "HIGH", "impact_ms": 2.0,
                 "title": "kv_cache hadamard fwht rotation quant",
                 "evidence": {}},
                None,
                "kv-hadamard-rotation-requires-k-mean-removal-first",
            ),
            (
                "outer_gemv_i2fp_anti",
                {"id": "F014", "category": "NCU_KERNEL_TRIAGE", "severity": "HIGH", "impact_ms": 3.0,
                 "title": "k_outer_gemv4_logical: LDG.E.U16 and I2FP.F32 in K-loop",
                 "evidence": {"diagnoses": ["COMPUTE_NO_TENSOR_CORES"]}},
                None,
                "looped-kv-scalar-u16-load-and-kloop-i2fp-anti",
            ),
        ]
        for label, finding, exp_try, exp_anti in cases:
            res = recommend_for_finding(finding, recipes, backend="cuda", framework="native", max_try=3, max_anti=2)
            try_ids = [x["id"] for x in res["try_recipes"]]
            anti_ids = [x["id"] for x in res["anti_warnings"]]
            if exp_try:
                self.assertIn(exp_try, try_ids, f"[{label}] expected {exp_try} in try_recipes={try_ids}")
            if exp_anti:
                self.assertIn(exp_anti, anti_ids, f"[{label}] expected {exp_anti} in anti_warnings={anti_ids}")

    # 27. Extended 309-recipe playbook routing + sanitize_tool racecheck warning fail-closed check
    def test_27_playbook_kb_309_and_racecheck_warning_gate(self) -> None:
        import sys as _sys
        _sys.path.insert(0, str(DIAG.parent))
        import gpu_diag as gd
        from gpu_diag_lib.kb_routing import recommend_for_finding
        from gpu_diag_lib import sanitize_tool

        recipes = gd.load_recipe_index()
        self.assertTrue(recipes)

        cases = [
            (
                "sfu_exp2_cody_waite",
                {"id": "P01", "category": "NSYS_KERNEL", "severity": "HIGH", "impact_ms": 15.0,
                 "title": "k_attn_prefill: SFU_OR_EPILOGUE_BOUND MUFU.EX2 softmax exp2", "evidence": {}},
                "cody-waite-fma-exp2-offload-zero-f2i", None,
            ),
            (
                "stream0_implicit_sync",
                {"id": "P02", "category": "NSYS_GPU_IDLE", "severity": "HIGH", "impact_ms": 11.0,
                 "title": "default stream 0 implicit sync serializes side streams StreamCaptureImplicit", "evidence": {}},
                None, "default-stream-implicit-sync-serializes-side-streams",
            ),
            (
                "ncu_memory_sol_trap",
                {"id": "P03", "category": "NCU_KERNEL_TRIAGE", "severity": "HIGH", "impact_ms": 4.0,
                 "title": "Memory SOL% = 80.58% with L1TEX=83% DRAM=2% and --cache-control all L2 hit 50%", "evidence": {}},
                None, "ncu-sol-and-stall-ratio-misattribution",
            ),
            (
                "compute_sanitizer_cp_async",
                {"id": "P04", "category": "CUDA_SANITIZER", "severity": "HIGH", "impact_ms": 1.0,
                 "title": "racecheck invalid memcpy_async synchronization on cp.async and initcheck shared", "evidence": {}},
                "compute-sanitizer-cp-async-and-divergent-sync-hazards", None,
            ),
            (
                "cold_l2_memset_flush_illusion",
                {"id": "P05", "category": "NSYS_MEASUREMENT", "severity": "MEDIUM", "impact_ms": 1.0,
                 "title": "cold-L2 memset flush dirty writeback depresses bandwidth vs warm-L2", "evidence": {}},
                None, "cold-l2-read-flush-vs-warm-cache-and-memset-writeback-illusion",
            ),
            (
                "l2_persisting_window_thrash",
                {"id": "P06", "category": "NSYS_KERNEL", "severity": "HIGH", "impact_ms": 2.3,
                 "title": "cudaAccessPolicyWindow persistingL2CacheMaxSize hitRatio=1.0 L2 thrash", "evidence": {}},
                "l2-persisting-access-window-hitratio-and-ctx-reset", None,
            ),
            (
                "layernorm_welford_vs_2pass",
                {"id": "P07", "category": "AUDIT_FP_BUFFERS", "severity": "HIGH", "impact_ms": 1.0,
                 "title": "k_layernorm E[x^2]-E[x]^2 shifted variance cancellation vs welford 2pass", "evidence": {}},
                "welford-vs-two-pass-centered-and-naive-variance-norm", None,
            ),
            (
                "cp_async_4stage_smem_cliff",
                {"id": "P08", "category": "NCU_KERNEL_TRIAGE", "severity": "HIGH", "impact_ms": 2.0,
                 "title": "cp.async stages 4 64KB launch__occupancy_limit_shared_mem 1 CTA/SM", "evidence": {}},
                "cp-async-stage-depth-vs-48kb-optin-and-smem-occupancy-cliff", None,
            ),
            (
                "bimodal_telemetry_aliasing",
                {"id": "P09", "category": "NSYS_MEASUREMENT", "severity": "MEDIUM", "impact_ms": 0.0,
                 "title": "in_process bimodal spread 22% and 2s telemetry aliasing throttle_status", "evidence": {}},
                None, "bimodal-process-latching-and-telemetry-aliasing",
            ),
            (
                "silent_gtt_vram_spill",
                {"id": "P10", "category": "NSYS_PCIE_MEMCPY", "severity": "HIGH", "impact_ms": 20.0,
                 "title": "Silent VRAM to GTT shared_memory spill via ubatch and iGPU device_index skew", "evidence": {}},
                None, "pci-topology-device-index-skew-and-silent-ram-spill",
            ),
            (
                "q8_dp4a_2k_kl_trap",
                {"id": "P11", "category": "AUDIT_FP_MAT_GEMM_EPILOGUE", "severity": "HIGH", "impact_ms": 1.0,
                 "title": "broad Q8 dp4a decode passes short24 KL yet explodes at 2048 recurrent GDN", "evidence": {}},
                None, "broad-q8-dp4a-decode-short-prompt-kl-trap",
            ),
            (
                "spec_tau_temp0_sampling_bias",
                {"id": "P12", "category": "SCHEDULING", "severity": "MEDIUM", "impact_ms": 5.0,
                 "title": "speculative decoding regresses at tau=1.81 and temp=0 sampling bias", "evidence": {}},
                None, "speculative-small-model-tau-ceiling-and-sampling-bias",
            ),
        ]
        for label, finding, exp_try, exp_anti in cases:
            res = recommend_for_finding(finding, recipes, backend="cuda", framework="native", max_try=3, max_anti=2)
            try_ids = [x["id"] for x in res["try_recipes"]]
            anti_ids = [x["id"] for x in res["anti_warnings"]]
            if exp_try:
                self.assertIn(exp_try, try_ids, f"[{label}] expected {exp_try} in try_recipes={try_ids}")
            if exp_anti:
                self.assertIn(exp_anti, anti_ids, f"[{label}] expected {exp_anti} in anti_warnings={anti_ids}")

        # Verify sanitize_tool fails closed on racecheck warnings (0 errors, 128 warnings)
        m_rc = sanitize_tool._RACE_SUMMARY_RE.search("========= RACECHECK SUMMARY: 100 hazards displayed (0 errors, 128 warnings)")
        self.assertIsNotNone(m_rc)
        self.assertEqual((int(m_rc.group(1)), int(m_rc.group(2))), (0, 128))

    # 30. BM25 full-text KB search & automated kb-lint gate
    def test_30_bm25_recipe_search_and_kb_lint_gate(self) -> None:
        # 1) Real recipe KB MUST pass kb-lint cleanly
        lint_out = self.td / "kb_lint_ok.json"
        r_ok = run_diag("kb-lint", "--out", str(lint_out))
        self.assertIn("KB Lint: PASS", r_ok.stdout)
        ld = json.loads(lint_out.read_text(encoding="utf-8"))
        self.assertTrue(ld["passed"])
        self.assertGreater(ld["stats"]["indexed_recipes"], 0)
        self.assertEqual(ld["stats"]["indexed_recipes"], ld["stats"]["recipe_files"])
        self.assertEqual(ld["stats"]["banned_leak_hits"], 0)
        self.assertEqual(ld["stats"]["broken_cross_links"], 0)
        self.assertEqual(ld["stats"]["doc_count_mismatches"], 0)
        self.assertIn("KB Lint: PASS", run_diag("show", str(lint_out)).stdout)

        # 2) BM25 full-text search across card bodies & domain synonyms
        s1 = json.loads(run_diag("recipes", "--search", "magic bias exp2 F2I VQ_MUFU", "--top", "5", "--json").stdout)
        self.assertEqual(s1["recipes"][0]["id"], "cody-waite-fma-exp2-offload-zero-f2i")
        self.assertGreater(s1["recipes"][0]["bm25_score"], 10.0)

        s2 = json.loads(run_diag("recipes", "--search", "persistingL2CacheMaxSize hitRatio thrashing", "--top", "5", "--json").stdout)
        self.assertEqual(s2["recipes"][0]["id"], "l2-persisting-access-window-hitratio-and-ctx-reset")

        s3 = json.loads(run_diag("recipes", "--search", "tcgen05 sm_120a umma", "--top", "5", "--json").stdout)
        top3_ids = [x["id"] for x in s3["recipes"][:3]]
        self.assertTrue(any("sm120" in i or "blackwell" in i or "tcgen05" in i for i in top3_ids), f"top3={top3_ids}")

        # 3) Intentional broken mini-KB MUST fail closed on orphan, broken link, body leak, doc count mismatch
        fake_skill = self.td / "fake_skill"
        (fake_skill / "references" / "recipes").mkdir(parents=True)
        (fake_skill / "SKILL.md").write_text("# Fake\nTotal recipes: **200**\n", encoding="utf-8")
        (fake_skill / "references" / "recipes-index.md").write_text(
            "| id | op | bottleneck | backend | verdict | source | hook |\n"
            "|---|---|---|---|---|---|---|\n"
            "| [good-card](recipes/good-card.md) | gemm | memory-bandwidth | cuda | WIN | kb | Clean hook |\n",
            encoding="utf-8",
        )
        (fake_skill / "references" / "recipes" / "good-card.md").write_text(
            "# `good-card`\n\n## Mechanism & Math\nSee [missing](missing-card.md) and vllm flag.\n\n## Actionable Rule\nDo X.\n",
            encoding="utf-8",
        )
        (fake_skill / "references" / "recipes" / "orphan-card.md").write_text(
            "# `orphan-card`\n\n## Mechanism & Math\nOrphan.\n",
            encoding="utf-8",
        )
        bad_out = self.td / "kb_lint_bad.json"
        r_bad = run_diag("kb-lint", "--skill-dir", str(fake_skill), "--no-portability", "--out", str(bad_out), check=False)
        self.assertEqual(r_bad.returncode, 1)
        bd = json.loads(bad_out.read_text(encoding="utf-8"))
        err_blob = "\n".join(bd["errors"])
        for code in ("ORPHAN_RECIPE_FILES", "BROKEN_CROSS_LINK", "BANNED_LEAK_BODY", "DOC_COUNT_MISMATCH"):
            self.assertIn(code, err_blob)

    # 33. Low-bit LDSM/int16-IMAD/MXFP4/E0M3/SWAR/MoE-EF recipes, routing, BM25, and live sm_89 sass-verify
    @unittest.skipUnless(shutil.which("nvcc") and _has_cuobjdump_backend(), "Requires nvcc + cuobjdump (host or Docker)")
    def test_33_lowbit_ldsm_int16_mxfp4_e0m3_swar_routing_and_sass_verify(self) -> None:
        sys.path.insert(0, str(DIAG.parent))
        import importlib.util
        spec = importlib.util.spec_from_file_location("gpu_diag_mod33", str(DIAG))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        from gpu_diag_lib.kb_routing import recommend_for_finding

        recipes = mod.load_recipe_index()
        self.assertTrue(recipes)

        cases = [
            (
                "ldsm_s4_s8",
                {"id": "H01", "category": "NCU_KERNEL_TRIAGE", "severity": "HIGH", "impact_ms": 4.0,
                 "title": "W4A8 LDSM S4->S8 0x83b unpack and nvdisasm drops instruction", "evidence": {}},
                "hw-ldsm-s4-to-s8-and-s2-to-s4-unpack-and-disasm-trap", None,
            ),
            (
                "int16_kscalek32",
                {"id": "H02", "category": "NCU_KERNEL_TRIAGE", "severity": "HIGH", "impact_ms": 3.5,
                 "title": "kScaleK=32 Q4_0 W4A8 I2FP FFMA ceiling vs int16 scale IMAD absmax/1024", "evidence": {}},
                "per-channel-int16-imad-group-scale-fold-and-overflow-bounds", None,
            ),
            (
                "mxfp4_e8m0_prmt",
                {"id": "H03", "category": "NCU_KERNEL_TRIAGE", "severity": "HIGH", "impact_ms": 3.0,
                 "title": "MXFP4 E8M0 octave spread<=3 PRMT int8 kScaleK=0 vs Macro-128", "evidence": {}},
                "load-gated-mxfp4-to-int8-prmt-zero-kscale-fold", None,
            ),
            (
                "blackwell_e0m3",
                {"id": "H04", "category": "NCU_KERNEL_TRIAGE", "severity": "HIGH", "impact_ms": 2.5,
                 "title": "sm_120a IMMA.S4 removed OMMA 0x47f E0M3 scale_vec::4X and QMMA E3M4", "evidence": {}},
                "blackwell-sm120-omma-e0m3-and-qmma-e3m4-uniform-int4-replacement", None,
            ),
            (
                "swar_f2ip_redux",
                {"id": "H05", "category": "NCU_KERNEL_TRIAGE", "severity": "MEDIUM", "impact_ms": 1.2,
                 "title": "SWAR uint_to_int cvt.pack.sat F2IP.S8 and __reduce_max_sync REDUX.MAX", "evidence": {}},
                "swar-subbyte-uint-to-int-and-sm80-cvt-pack-redux-quant", None,
            ),
            (
                "moe_dynamic_ef",
                {"id": "H06", "category": "NCU_KERNEL_TRIAGE", "severity": "MEDIUM", "impact_ms": 2.0,
                 "title": "MoE evict_weights_first tokens_per_expert and Split-K cutoff K<=5120", "evidence": {}},
                "moe-dynamic-evict-first-and-short-k-splitk-cutoff", None,
            ),
            (
                "m1_streamk_anti",
                {"id": "H07", "category": "NSYS_KERNEL", "severity": "HIGH", "impact_ms": 5.0,
                 "title": "M=1 decode block_m=16 Stream-K spin-lock atomicAdd low DRAM BW", "evidence": {}},
                None, "m1-decode-mma-streamk-spinlock-vs-dp4a-warp-gemv-anti",
            ),
            (
                "flat_k16b_zero_swizzle",
                {"id": "H08", "category": "NCU_KERNEL_TRIAGE", "severity": "HIGH", "impact_ms": 4.5,
                 "title": "FlatK16B flat_weight W_SWIZZLE bank conflicts and 64 B/row swizzle", "evidence": {}},
                "flat-k16b-zero-swizzle-weight-layout-orthogonal-gemv-and-imma", None,
            ),
            (
                "ptxas_sm90_cache_hint_trap",
                {"id": "H09", "category": "NCU_KERNEL_TRIAGE", "severity": "HIGH", "impact_ms": 1.0,
                 "title": "sm_90 cp.async L2::cache_hint misencode and TMA mispredication mbarrier.try_wait", "evidence": {}},
                None, "ptxas-sm90-cp-async-cache-hint-and-tma-mispredication-traps",
            ),
            (
                "l2_raster_streamk_divisor",
                {"id": "H10", "category": "SCHEDULING", "severity": "MEDIUM", "impact_ms": 2.0,
                 "title": "raster_group_m L2 bound stream_k_merge_divisor and ballot_sync expert scan", "evidence": {}},
                "l2-bounded-raster-group-m-and-streamk-wave-merge-divisor", None,
            ),
            (
                "exp_offset_nonpow2_fwht",
                {"id": "H11", "category": "NCU_KERNEL_TRIAGE", "severity": "MEDIUM", "impact_ms": 1.5,
                 "title": "kExpOffset hoist construct_quanted_value M3BFloat16 and named bar.sync FWHT", "evidence": {}},
                "subbyte-exp-offset-hoisting-nonpow2-unpack-and-named-bar-fwht", None,
            ),
            (
                "nvrtc_pch_worker",
                {"id": "H12", "category": "LAUNCH_OVERHEAD", "severity": "MEDIUM", "impact_ms": 0.0,
                 "title": "nvrtc --create-pch nvrtcSetPCHHeapSize libnvrtc-builtins tune-batch compile", "evidence": {}},
                "nvrtc-pch-persistent-worker-for-fast-kernel-tuning", None,
            ),
        ]
        for label, finding, exp_try, exp_anti in cases:
            res = recommend_for_finding(finding, recipes, backend="cuda", framework="native", max_try=3, max_anti=2)
            try_ids = [x["id"] for x in res["try_recipes"]]
            anti_ids = [x["id"] for x in res["anti_warnings"]]
            if exp_try:
                self.assertIn(exp_try, try_ids, f"[{label}] expected {exp_try} in try_recipes={try_ids}")
            if exp_anti:
                self.assertIn(exp_anti, anti_ids, f"[{label}] expected {exp_anti} in anti_warnings={anti_ids}")

        # BM25 full-text lookup for newly added hardware mechanisms
        b1 = json.loads(run_diag("recipes", "--search", "LDSM 0x83b S4 S8 W2A4 nvdisasm", "--top", "3", "--json").stdout)
        self.assertEqual(b1["recipes"][0]["id"], "hw-ldsm-s4-to-s8-and-s2-to-s4-unpack-and-disasm-trap")
        b2 = json.loads(run_diag("recipes", "--search", "E0M3 scale_vec::4X sm_120a E3M4", "--top", "3", "--json").stdout)
        self.assertEqual(b2["recipes"][0]["id"], "blackwell-sm120-omma-e0m3-and-qmma-e3m4-uniform-int4-replacement")
        b3 = json.loads(run_diag("recipes", "--search", "FlatK16B zero weight swizzle 150.49 TOPS WarpGemv", "--top", "3", "--json").stdout)
        self.assertEqual(b3["recipes"][0]["id"], "flat-k16b-zero-swizzle-weight-layout-orthogonal-gemv-and-imma")
        b4 = json.loads(run_diag("recipes", "--search", "cp.async L2::cache_hint CUDA 13.4 TMA mispredication", "--top", "3", "--json").stdout)
        self.assertEqual(b4["recipes"][0]["id"], "ptxas-sm90-cp-async-cache-hint-and-tma-mispredication-traps")

        # Live sm_89 sass-verify for redux_warp_max, f2ip_pack_s8, and atom_red_zero
        cu = self.td / "probe_new_sigs.cu"
        cu.write_text(
            "#include <cuda_runtime.h>\n"
            "#include <stdint.h>\n"
            "__global__ void k_redux_pack(const float* __restrict__ x, uint32_t* __restrict__ out, float* __restrict__ mx) {\n"
            "    int i = threadIdx.x * 4;\n"
            "    float v0 = x[i], v1 = x[i+1], v2 = x[i+2], v3 = x[i+3];\n"
            "    float am = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));\n"
            "    uint32_t wm = __reduce_max_sync(0xFFFFFFFFu, __float_as_uint(am));\n"
            "    uint32_t packed;\n"
            "    asm(\"{ .reg .s32 p0, p1, p2, p3; .reg .b32 q; \"\n"
            "        \"cvt.rni.s32.f32 p0, %1; cvt.rni.s32.f32 p1, %2; \"\n"
            "        \"cvt.rni.s32.f32 p2, %3; cvt.rni.s32.f32 p3, %4; \"\n"
            "        \"cvt.pack.sat.s8.s32.b32 q, p3, p2, 0; \"\n"
            "        \"cvt.pack.sat.s8.s32.b32 %0, p1, p0, q; }\"\n"
            "        : \"=r\"(packed) : \"f\"(v0), \"f\"(v1), \"f\"(v2), \"f\"(v3));\n"
            "    out[threadIdx.x] = packed;\n"
            "    if (threadIdx.x == 0) mx[0] = __uint_as_float(wm);\n"
            "}\n"
            "__global__ void k_has_atomic(int* dst) { atomicAdd(dst, 1); }\n"
            "int main() { return 0; }\n",
            encoding="utf-8",
        )
        exe = self.td / "probe_new_sigs"
        subprocess.check_call(["nvcc", "-O3", "-arch=sm_89", str(cu), "-o", str(exe)])
        run_diag("sass-verify", str(exe), "--kernel", "k_redux_pack", "--expect", "redux_warp_max", "f2ip_pack_s8", "atom_red_zero", "zero_spills")
        r_atom_fail = run_diag("sass-verify", str(exe), "--kernel", "k_has_atomic", "--expect", "atom_red_zero", check=False)
        self.assertEqual(r_atom_fail.returncode, 1)

    def test_42_kb_lint_portability_gate(self) -> None:
        # Contract: `kb-lint` catches hardcoded /home/ paths, forbidden project tokens, and missing Docker bundles.
        # Construct forbidden tokens dynamically so this test file itself stays clean.
        bad_home = "/" + "home" + "/alice/workspace/tool.py"
        bad_proj = "ci" + "nq-rs/forge"
        bad_xtask = "cargo " + "xtask forge"

        fake_skill = self.td / "portable_lint_skill"
        (fake_skill / "references" / "recipes").mkdir(parents=True)
        (fake_skill / "docker" / "faial_shims").mkdir(parents=True)
        (fake_skill / "templates" / "cuda").mkdir(parents=True)
        (fake_skill / "scripts").mkdir(parents=True)
        (fake_skill / "SKILL.md").write_text("# Skill\nTotal recipes: **1**\n", encoding="utf-8")
        (fake_skill / "references" / "recipes-index.md").write_text(
            "Total recipes: **1**\n\n| id | op | bottleneck | backend | verdict | source | hook |\n"
            "|---|---|---|---|---|---|---|\n"
            "| [sample-card](recipes/sample-card.md) | gemm | memory-bandwidth | cuda | WIN | core | Sample hook |\n",
            encoding="utf-8",
        )
        (fake_skill / "references" / "recipes" / "sample-card.md").write_text(
            "# sample-card\n\n## Mechanism\nClean mechanism.\n",
            encoding="utf-8",
        )
        for req in (
            "docker/Dockerfile.faial",
            "docker/Dockerfile.cuda-legacy",
            "docker/Dockerfile.cuda-modern",
            "docker/faial_shims/gpu_triage_cuda_shims.h",
            "templates/cuda/arch_primitives.cuh",
            "templates/cuda/skel_gemv_quant.cuh",
            "templates/cuda/skel_norm_quant_epi.cuh",
            "templates/cuda/skel_imma_gemm.cuh",
            "templates/cuda/skel_attn_decode.cuh",
            "templates/cuda/skel_moe_route.cuh",
            "templates/cuda/skel_lm_head_screen.cuh",
        ):
            (fake_skill / req).write_text("// clean\n", encoding="utf-8")

        # 1. Clean bundle passes kb-lint with portability enabled
        ok = run_diag("kb-lint", "--skill-dir", str(fake_skill))
        self.assertEqual(ok.returncode, 0, ok.stdout)

        # 2. Missing required Docker bundle file -> FAIL (MISSING_BUNDLE_FILE)
        (fake_skill / "docker" / "Dockerfile.cuda-legacy").unlink()
        r_miss = run_diag("kb-lint", "--skill-dir", str(fake_skill), check=False)
        self.assertEqual(r_miss.returncode, 1)
        self.assertIn("MISSING_BUNDLE_FILE", r_miss.stdout)
        (fake_skill / "docker" / "Dockerfile.cuda-legacy").write_text("# clean\n", encoding="utf-8")

        # 3. Hardcoded /home/... path or forbidden repo/xtask token -> FAIL (PORTABILITY_VIOLATION)
        for bad_tok in (bad_home, bad_proj, bad_xtask):
            (fake_skill / "SKILL.md").write_text(f"# Skill\nTotal recipes: **1**\nRef: {bad_tok}\n", encoding="utf-8")
            rb = run_diag("kb-lint", "--skill-dir", str(fake_skill), check=False)
            self.assertEqual(rb.returncode, 1, f"kb-lint missed `{bad_tok}`: {rb.stdout}")
            self.assertIn("PORTABILITY_VIOLATION", rb.stdout)

    def test_43_isolated_portable_copy_end_to_end(self) -> None:
        # Contract: copying the entire skill folder to an isolated /tmp directory with clean env
        # works end-to-end with zero references to its original location.
        iso_dir = self.td / "isolated_copy" / "gpu-profile-triage"
        shutil.copytree(SKILL_DIR, iso_dir, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".git"))
        iso_diag = iso_dir / "scripts" / "gpu_diag.py"

        clean_env = {k: v for k, v in os.environ.items() if not k.upper().startswith("CI" + "NQ_")}
        clean_env["LC_ALL"] = "C"

        def run_iso(*args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
            res = subprocess.run(
                [sys.executable, str(iso_diag), *args],
                cwd=str(self.td),
                capture_output=True,
                text=True,
                env=clean_env,
            )
            if check and res.returncode != 0:
                raise AssertionError(f"iso gpu_diag {' '.join(args)} failed (rc={res.returncode}):\n{res.stdout}\n{res.stderr}")
            return res

        # 1. kb-lint (including portability gate), env-check, recipes (--source core), hygiene
        run_iso("kb-lint")
        ec = json.loads(run_iso("env-check").stdout)
        self.assertEqual(ec["kind"], "env_check")
        rec = json.loads(run_iso("recipes", "--source", "core", "--search", "ozaki", "--json").stdout)
        self.assertGreaterEqual(rec["matched"], 2)

        sample_cu = self.td / "iso_sample.cu"
        sample_cu.write_text(
            "__global__ void k_iso(const int* a, int* b) { int i = threadIdx.x; b[i] = a[i] * 2; }\n",
            encoding="utf-8",
        )
        run_iso("hygiene", str(sample_cu), "--strict")

    @unittest.skipUnless(_docker_daemon_ok(), "Requires Docker daemon")
    def test_43b_isolated_portable_copy_docker_live(self) -> None:
        iso_dir = self.td / "isolated_copy_dk" / "gpu-profile-triage"
        shutil.copytree(SKILL_DIR, iso_dir, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".git"))
        iso_diag = iso_dir / "scripts" / "gpu_diag.py"
        clean_env = {k: v for k, v in os.environ.items() if not k.upper().startswith("CI" + "NQ_")}
        clean_env["LC_ALL"] = "C"

        def run_iso(*args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
            res = subprocess.run([sys.executable, str(iso_diag), *args], cwd=str(self.td), capture_output=True, text=True, env=clean_env)
            if check and res.returncode != 0:
                raise AssertionError(f"iso gpu_diag {' '.join(args)} failed (rc={res.returncode}):\n{res.stdout}\n{res.stderr}")
            return res

        sample_cu = self.td / "iso_sample_dk.cu"
        sample_cu.write_text("__global__ void k_iso(const int* a, int* b) { int i = threadIdx.x; b[i] = a[i] * 2; }\n", encoding="utf-8")
        run_iso("docker", "down")
        f1 = self.td / "iso_fa1.json"
        f2 = self.td / "iso_fa2.json"
        run_iso("faial", str(sample_cu), "--mode", "all", "-b", "128", "--out", str(f1))
        run_iso("faial", str(sample_cu), "--mode", "all", "-b", "128", "--out", str(f2))
        self.assertTrue(json.loads(f2.read_text(encoding="utf-8"))["docker"]["container_reused"])
        iso_archs = "sm_61,sm_89" if shutil.which("nvcc") else "sm_61"
        run_iso("ptxas-matrix", str(sample_cu), "--archs", iso_archs)
        dn = json.loads(run_iso("docker", "down").stdout)
        self.assertEqual(dn["remaining_count"], 0)

    # 70. Consolidated domain BM25 search & `advise` routing across SMEM/IMMA/SASS/alt-pipe KB clusters (replaces 6 copy-paste echo tests)
    def test_70_kb_domain_bm25_and_advise_routing(self) -> None:
        # (1) BM25 --search surfaces canonical cards in top 3 for domain queries across key clusters
        bm25_cases = [
            ("LDGSTS 128B excessive wavefronts 64B row split bank conflict", "ldgsts-128b-excessive-wavefronts-and-row-width-split"),
            ("Swizzle<3, 4, 3> ldmatrix stmatrix XOR bijection", "cute-swizzle-bms-xor-and-ldmatrix-stmatrix-cookbook"),
            ("satfinite INT32 wraparound Ozaki-2 unsigned slice", "ozaki-unsigned-subleading-slices-and-esc-adaptive-precision"),
            ("sm_120a 256 uniform registers UFFMA indexed GPR", "sm120-256-uniform-regs-indexed-gpr-and-uniform-fp"),
            ("ftz subnormal div.rn.f32 __fdividef underflow trap", "ftz-subnormal-div-sqrt-speedup-vs-underflow-trap"),
            ("IMMA BMMA co-issue SHFL LSU cliff pipe budget", "consumer-gpu-mma-coissue-pipe-budgets-imma-bmma-hmma"),
            ("2:4 sparse IMMA.SP QMMA.SP FP8 F2FP HMNMX2", "sparse-2to4-tc-fp8-kv-convert-and-bf16x2-simd-sm89-sm120"),
            ("CCTL.E.RML2 discard.global.L2 RED.E.ADD prefetch", "l2-discard-cctl-rml2-fire-and-forget-red-prefetch-and-evict-hints"),
            ("2 CTAs/SM 128t barrier staggering occupancy staircase warps/SMSP", "smsp-occupancy-staircase-1cta-vs-2cta-barrier-staggering"),
            ("named-barrier ping-pong bar.sync 1 2 setmaxnreg warp specialization", "warp-specialization-pingpong-ada-named-bar-vs-hopper-setmaxnreg"),
            ("wave quantization N_SM quantum LPT reverse causal tail Stream-K", "wave-quantization-sm-quantum-lpt-and-hybrid-streamk"),
            ("stall_not_selected stall_math_pipe_throttle stall_short_scoreboard multi-pipe balance", "ncu-multipipe-stall-to-lever-balance-matrix"),
            ("4 KiB NVMe page padding K5V4 L-3 prefetch DRAM-less fsync p99", "kv-page-4kib-alignment-and-tiered-dramless-nvme-l3-prefetch"),
            ("adaptive cache price bonus update_price directory payload split LRU SMEM dedup", "sparse-kv-adaptive-cache-price-bonus-and-directory-payload-split"),
            ("direct quantized Q zero SMEM stage GQA R_CAP read amplification cvt.pack.sat.s8", "direct-quantized-q-zero-smem-stage-and-gqa-rcap-read-amplification"),
        ]
        for q, want_id in bm25_cases:
            r_q = run_diag("recipes", "--search", q, "--top", "3", "--json")
            hits = [item["id"] for item in json.loads(r_q.stdout)["recipes"]]
            self.assertIn(want_id, hits, f"Query `{q}` missed `{want_id}` in top 3: {hits}")

        # (2) CLI `advise` routes realistic finding shapes to their target cards (with zero cross-domain leaks)
        manifest = {
            "kind": "manifest",
            "findings": [
                {"id": "F001", "severity": "HIGH", "category": "NCU_KERNEL_TRIAGE", "impact_ms": 2.5,
                 "title": "[NCU] k_gemm (159 us): SMEM_BANK_CONFLICTS UncoalescedSharedAccess LDGSTS.E.BYPASS.128 64 B/row"},
                {"id": "F002", "severity": "HIGH", "category": "NCU_KERNEL_TRIAGE", "impact_ms": 2.0,
                 "title": "[NCU] k_gemm_pv: IMMA u8.s8 satfinite INT32 wraparound"},
                {"id": "F003", "severity": "HIGH", "category": "NCU_KERNEL_TRIAGE", "impact_ms": 1.8,
                 "title": "[NCU] k_norm: div.rn.f32 noftz subnormal FTZ slowpath"},
                {"id": "F004", "severity": "HIGH", "category": "NCU_KERNEL_TRIAGE", "impact_ms": 2.2,
                 "title": "[NCU] k_red: REDUX.SUM BAR.RED.POPC BAR.ARV MATCH.ALL"},
                {"id": "F005", "severity": "HIGH", "category": "NCU_KERNEL_TRIAGE", "impact_ms": 1.7,
                 "title": "[NCU] k_kv: CCTL.E.RML2 discard.global.L2 RED.E.ADD"},
                {"id": "F006", "severity": "HIGH", "category": "NCU_KERNEL_TRIAGE", "impact_ms": 2.4,
                 "title": "[NCU] k_gemm: 1 CTA/SM 256t TheoreticalOccupancy barrier staggering warps/SMSP"},
                {"id": "F007", "severity": "HIGH", "category": "NCU_KERNEL_TRIAGE", "impact_ms": 2.1,
                 "title": "[NCU] k_gemm: warp specialization setmaxnreg named-barrier ping-pong"},
                {"id": "F008", "severity": "HIGH", "category": "NCU_KERNEL_TRIAGE", "impact_ms": 1.9,
                 "title": "[NCU] k_gemm: wave quantization tail wave eta_SM LPT reverse causal schedule"},
                {"id": "F009", "severity": "HIGH", "category": "NCU_KERNEL_TRIAGE", "impact_ms": 1.6,
                 "title": "[NCU] k_gemm: stall_not_selected stall_math_pipe_throttle multi-pipe balance IssueSlotUtilization"},
                {"id": "F010", "severity": "HIGH", "category": "NSYS_PCIE_SMALL_SLICE_FRAGMENTATION", "impact_ms": 2.9,
                 "title": "PCIE_SMALL_SLICE_FRAGMENTATION: small PCIe transfers collapse link bandwidth (4 KiB page_pad_waste DRAM-less NVMe L-3 prefetch)"},
                {"id": "F011", "severity": "HIGH", "category": "KV_CACHE_OFFLOAD", "impact_ms": 2.2,
                 "title": "sparse KV adaptive cache price bonus update_price directory payload split score_resident"},
                {"id": "F012", "severity": "MEDIUM", "category": "NCU_KERNEL_TRIAGE", "impact_ms": 0.8,
                 "title": "[NCU] k_kv_sparse_i8_d256: PARTIAL_SECTOR_GLOBAL_LD bytes/sector=24.9/32 R_CAP rep"},
            ],
        }
        mf = self.td / "domain_advise_manifest.json"
        mf.write_text(json.dumps(manifest), encoding="utf-8")
        out_adv = self.td / "domain_advise_out.json"
        run_diag("advise", str(mf), "--backend", "cuda", "--out", str(out_adv))
        adv = json.loads(out_adv.read_text(encoding="utf-8"))
        by_fid = {row["id"]: [r["id"] for r in row.get("try_recipes", [])] for row in adv["recommendations"]}
        expected = {
            "F001": "ldgsts-128b-excessive-wavefronts-and-row-width-split",
            "F002": "ozaki-unsigned-subleading-slices-and-esc-adaptive-precision",
            "F003": "ftz-subnormal-div-sqrt-speedup-vs-underflow-trap",
            "F004": "redux-sum-bar-red-split-bar-arv-and-vote-match-collectives",
            "F005": "l2-discard-cctl-rml2-fire-and-forget-red-prefetch-and-evict-hints",
            "F006": "smsp-occupancy-staircase-1cta-vs-2cta-barrier-staggering",
            "F007": "warp-specialization-pingpong-ada-named-bar-vs-hopper-setmaxnreg",
            "F008": "wave-quantization-sm-quantum-lpt-and-hybrid-streamk",
            "F009": "ncu-multipipe-stall-to-lever-balance-matrix",
            "F010": "kv-page-4kib-alignment-and-tiered-dramless-nvme-l3-prefetch",
            "F011": "sparse-kv-adaptive-cache-price-bonus-and-directory-payload-split",
            "F012": "direct-quantized-q-zero-smem-stage-and-gqa-rcap-read-amplification",
        }
        for fid, want_id in expected.items():
            self.assertIn(want_id, by_fid[fid], f"{fid} missed {want_id}: {by_fid[fid]}")
            self.assertFalse(any("moe-offload" in rid for rid in by_fid[fid]), f"{fid} leaked moe-offload: {by_fid[fid]}")

    def test_89_kb_references_and_warning_routing_integrity(self) -> None:
        """Every KB recipe ID cited in code/rules must exist, and every HIGH/MEDIUM warning/pattern must route accurately."""
        from gpu_diag_lib.kb_routing import recommend_for_finding
        from gpu_diag_lib.recipes_io import load_recipe_index

        recipes = load_recipe_index()
        valid_ids = {r["id"] for r in recipes}

        # 1) Declarative triggers & checklists compile cleanly with 0 broken regexes, plus 0 broken inline `See KB recipe` strings
        trig_count = 0
        chk_count = 0
        for r in recipes:
            for trig in (r.get("triggers") or ()):
                re.compile(trig["pattern"])
                trig_count += 1
            for chk in (r.get("checklists") or ()):
                self.assertIn(chk["role"], ("win", "anti"))
                chk_count += 1
        self.assertGreaterEqual(trig_count, 100)
        self.assertGreaterEqual(chk_count, 10)

        scripts_dir = DIAG.parent
        ref_re = re.compile(r"See KB recipe [`'\"]?([a-z0-9][a-z0-9-]{4,})[`'\"]?", re.I)
        inline_count = 0
        for p in [scripts_dir / "gpu_diag.py", scripts_dir / "agy_triage_guard.py", *sorted((scripts_dir / "gpu_diag_lib").glob("*.py"))]:
            for ln_no, ln in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
                for m in ref_re.finditer(ln):
                    rid = m.group(1)
                    inline_count += 1
                    self.assertIn(rid, valid_ids, f"Broken inline KB ref in {p.name}:{ln_no}: {rid}")
        self.assertGreaterEqual(inline_count, 20)

        # 2) Every NCU diagnosis pattern routes to non-empty domain-accurate KB recipes
        ncu_txt = (scripts_dir / "gpu_diag_lib" / "ncu_analyzer.py").read_text(encoding="utf-8")
        ncu_pats = sorted(set(re.findall(r'"pattern":\s*"([A-Z0-9_]+)"', ncu_txt)))
        self.assertGreaterEqual(len(ncu_pats), 19)
        expected_ncu_exact = {
            "L2_REUSE_DOMINANT": "ldg-ef-streaming-only-forbid-batched-imma",
            "SPILL_BOUND": "zero-stack-local-spill-ban",
            "SMEM_BANK_CONFLICTS": "cute-swizzle-bms-xor-and-ldmatrix-stmatrix-cookbook",
            "BARRIER_BOUND": "redux-sum-bar-red-split-bar-arv-and-vote-match-collectives",
            "MIO_THROTTLED": "mio-throttle-split-cp-async-and-ldsm-x4",
            "ICACHE_FETCH_STALL": "pragma-unroll-sra-mlp-icache-rf-and-smem-rules",
            "SFU_OR_EPILOGUE_BOUND": "magic-rcp-and-rsqrt-fma-nr-sfu-offload",
            "TILE_QUANTIZATION_SUSPECT": "attention-tile-quantization-not-bandwidth",
            "NCU_TINY_FIRST_LAUNCH_SUSPECT": "measure-component-ceiling-before-optimizing",
        }
        for pat in ncu_pats:
            f = {
                "id": "F001", "category": "NCU_KERNEL_TRIAGE", "severity": "HIGH", "impact_ms": 2.0,
                "title": f"[NCU] k_generic_kernel (2000 us, SM=20% DRAM=25%): {pat}",
                "evidence": {"kernel": "k_generic_kernel", "diagnoses": [{"pattern": pat, "severity": "HIGH", "evidence": pat}]},
            }
            res = recommend_for_finding(f, recipes, backend="cuda", framework="native", max_try=3, max_anti=2)
            all_ids = [r["id"] for r in res["try_recipes"]] + [r["id"] for r in res["anti_warnings"]]
            self.assertTrue(all_ids, f"NCU pattern {pat} returned 0 KB recipes!")
            if pat in expected_ncu_exact:
                self.assertIn(expected_ncu_exact[pat], all_ids, f"{pat} missed {expected_ncu_exact[pat]}: {all_ids}")
            if pat == "UNCOALESCED_GLOBAL_LD":
                self.assertFalse(any("moe-offload" in i or "moe-speculative" in i for i in all_ids), all_ids)
                self.assertIn("planar-transposed-q8-act-and-sm61-cg-bypass", all_ids, all_ids)

        # 3) Audit, Sync, and Faial warnings route accurately with 0 cross-domain leaks
        extra_cases = [
            ("AUDIT_IMAD_WIDE_HI", "AUDIT_IMAD_WIDE_HI: generic warning", "imad-wide-hi-vs-ffma-int-pipe-tradeoff", None),
            ("AUDIT_SFU_MUFU_OFFLOAD", "AUDIT_SFU_MUFU_OFFLOAD: generic warning", "magic-rcp-and-rsqrt-fma-nr-sfu-offload", "moe-offload"),
            ("AUDIT_FP_BITCAST_STORAGE_SMUGGLING", "AUDIT_FP_BITCAST_STORAGE_SMUGGLING: bitcast", "zero-fp16-int32-smem-epilogue-fusion", None),
            ("AUDIT_SMEM_BYTE_WIDE_ACCESS", "AUDIT_SMEM_BYTE_WIDE_ACCESS: LDS.S8", "smem-bank-conflict-cookbook-scan-transpose-64b-and-byte-pack", None),
            ("HYGIENE_SYNC", "SYNC-02_LEGACY_UNSYNCED_WARP_OP __shfl", "cuda-syncthreads-syncwarp-its-and-named-barriers", None),
            ("HYGIENE_SYNC", "SYNC-05_MBARRIER_TRY_WAIT_NO_LOOP", "ptx-memory-model-scopes-atomic-ref-mbarrier-and-cluster-sync", None),
            ("HYGIENE_SYNC", "SYNC-07_GRID_SYNC_WITHOUT_COOP_CHECK", "inter-cta-forward-progress-coop-grid-sync-and-verifier-matrix", None),
            ("FAIAL_COST", "FAIAL_COST_UA_UNCOALESCED 4x overfetch", "planar-transposed-q8-act-and-sm61-cg-bypass", None),
        ]
        for cat, title, want_id, forbid_sub in extra_cases:
            f = {"id": "F001", "category": cat, "severity": "HIGH", "impact_ms": 2.0, "title": title, "evidence": {"category": cat}}
            res = recommend_for_finding(f, recipes, backend="cuda", framework="native", max_try=3, max_anti=2)
            all_ids = [r["id"] for r in res["try_recipes"]] + [r["id"] for r in res["anti_warnings"]]
            self.assertIn(want_id, all_ids, f"{cat}/{title} missed {want_id}: {all_ids}")
            if forbid_sub:
                self.assertFalse(any(forbid_sub in i for i in all_ids), f"{cat} leaked {forbid_sub}: {all_ids}")

        # 4) Positive counterparts for schema cross-domain filters (proves filters do NOT over-block genuine MoE offload / speculative findings)
        res_moe_off = recommend_for_finding(
            {"id": "F010", "category": "NCU_KERNEL_TRIAGE", "severity": "HIGH", "impact_ms": 5.0,
             "title": "k_moe_expert_offload_pcie: MEMORY_BW_BOUND H2D", "evidence": {"kernel": "k_moe_expert_offload_pcie"}},
            recipes, backend="cuda", framework="native", max_try=3, max_anti=2,
        )
        moe_ops = {r["op"] for r in res_moe_off["try_recipes"] + res_moe_off["anti_warnings"]}
        self.assertIn("moe.offload", moe_ops, res_moe_off)

        res_spec = recommend_for_finding(
            {"id": "F011", "category": "NCU_KERNEL_TRIAGE", "severity": "HIGH", "impact_ms": 5.0,
             "title": "k_speculative_draft_tree_verify: tile cliff", "evidence": {"kernel": "k_speculative_draft_tree_verify"}},
            recipes, backend="cuda", framework="native", max_try=3, max_anti=2,
        )
        spec_ops = {r["op"] for r in res_spec["try_recipes"] + res_spec["anti_warnings"]}
        self.assertTrue(any("speculative" in op for op in spec_ops), res_spec)

        # 5) Negative zero-bleed contracts (Shard 6):
        #    - `trampoline_spill` must NOT match `ram.*spill` -> no `pci-topology-device-index-skew-and-silent-ram-spill`
        res_tramp = recommend_for_finding(
            {"id": "F012", "category": "AUDIT_SPILL", "severity": "HIGH", "impact_ms": 1.0,
             "title": "k_warp: shfl_trampoline_spill STL=2", "evidence": {}},
            recipes, backend="cuda", framework="native", max_try=2, max_anti=1,
        )
        self.assertLessEqual(len(res_tramp["try_recipes"]), 2, "max_try=2 must not be silently clamped up to 3")
        self.assertLessEqual(len(res_tramp["anti_warnings"]), 1, "max_anti=1 must not be silently clamped up to 2")
        self.assertNotIn("memory-capacity", res_tramp["inferred_bottlenecks"], res_tramp["inferred_bottlenecks"])
        self.assertNotIn(
            "pci-topology-device-index-skew-and-silent-ram-spill",
            [r["id"] for r in res_tramp["try_recipes"] + res_tramp["anti_warnings"]],
        )
        #    - `lm_head` checklist must NOT inject speculative decoding anti-recipe
        res_lmh = recommend_for_finding(
            {"id": "F013", "category": "NCU_KERNEL_TRIAGE", "severity": "HIGH", "impact_ms": 3.0,
             "title": "[NCU] k_lm_head_argmax: MEMORY_BW_BOUND", "evidence": {"kernel": "k_lm_head_argmax"}},
            recipes, backend="cuda", framework="native", max_try=3, max_anti=2,
        )
        self.assertNotIn(
            "speculative-small-model-tau-ceiling-and-sampling-bias",
            [r["id"] for r in res_lmh["try_recipes"] + res_lmh["anti_warnings"]],
        )

    def test_wave3_kb_lint_bm25f_and_routing_contracts(self) -> None:
        from gpu_diag_lib import kb_routing, kb_search, recipes_io  # noqa: PLC0415

        # 1) Tightened word boundaries: `k_countdown_timer` != gemm, `k_verify_checksum` != speculative
        ops_cd, _, _ = kb_routing.infer_finding_targets({"category": "NSYS_KERNEL", "title": "k_countdown_timer", "evidence": {}})
        self.assertNotIn("gemm.projection", ops_cd)
        ops_vf, _, _ = kb_routing.infer_finding_targets({"category": "NSYS_KERNEL", "title": "k_verify_checksum", "evidence": {}})
        self.assertFalse(any("speculative" in o for o in ops_vf), ops_vf)

        # 2) build_hot_op_checklists deduplicates same kernel across NSYS_KERNEL + NCU_KERNEL_TRIAGE
        recipes = recipes_io.load_recipe_index()
        chks = kb_routing.build_hot_op_checklists(
            [
                {"id": "F001", "category": "NSYS_KERNEL", "impact_ms": 10.0, "evidence": {"short_name": "k_attn_split_kv"}},
                {"id": "F002", "category": "NCU_KERNEL_TRIAGE", "impact_ms": 10.0, "evidence": {"kernel": "k_attn_split_kv"}},
            ],
            recipes,
        )
        self.assertTrue(chks)
        self.assertAlmostEqual(chks[0]["total_impact_ms"], 10.0, places=3)

        # 3) recipes_io: BOTTLENECK_ALIASES in query_recipes & trailing-.md strip
        q_alias = recipes_io.query_recipes(recipes, bottleneck="launch-bound", backend="cuda")
        self.assertTrue(any(r["bottleneck"] == "launch-overhead" for r in q_alias), "BOTTLENECK_ALIASES not applied in query_recipes")

        # 4) kb_search.lint_kb catches broken relative link, invalid bottleneck, metal dir mismatch, invalid trigger regex
        sk = self.td / "mini_kb"
        (sk / "references" / "recipes").mkdir(parents=True)
        (sk / "references" / "recipes-metal").mkdir(parents=True)
        (sk / "references" / "recipes" / "r_bad.md").write_text(
            "# `r_bad`\n## Mechanism\nSee [x](missing_rel.md)\n", encoding="utf-8",
        )
        (sk / "references" / "recipes-index.json").write_text(json.dumps({
            "recipes": [{
                "id": "r_bad", "op": "cuda.kernel", "bottleneck": "dram-bw",
                "backend": "metal", "verdict": "WIN", "source": "kb",
                "rel_path": "recipes/r_bad.md", "hook": "test hook",
                "triggers": [{"pattern": "[unclosed_regex", "weight": 5}],
            }],
        }), encoding="utf-8")
        lint_r = kb_search.lint_kb(sk, load_recipe_index_fn=recipes_io.load_recipe_index, check_doc_counts=False, check_portability=False)
        self.assertFalse(lint_r["passed"])
        joined = "\n".join(lint_r["errors"])
        for code in ("INVALID_BOTTLENECK", "METAL_DIR_MISMATCH", "INVALID_TRIGGER_REGEX", "BROKEN_CROSS_LINK"):
            self.assertIn(code, joined, joined)

    def test_cycle2_kb_overhead_anchor_and_duplicate_stem_contracts(self) -> None:
        from gpu_diag_lib import kb_routing, kb_search, recipes_io  # noqa: PLC0415

        # 1) C2-R2-18: `overhead_*` must NOT match `head_` -> no gemm.projection leak
        ops_oh, _, _ = kb_routing.infer_finding_targets({
            "category": "NSYS_GPU_IDLE",
            "title": "cupti_while_overhead_ms idle_overhead_ms",
            "evidence": {},
        })
        self.assertNotIn("gemm.projection", ops_oh, ops_oh)

        # 2) C2-R2-23: duplicate recipe stem across recipes/ and recipes-metal/ MUST fail lint_kb
        sk2 = self.td / "dup_stem_kb"
        (sk2 / "references" / "recipes").mkdir(parents=True)
        (sk2 / "references" / "recipes-metal").mkdir(parents=True)
        (sk2 / "references" / "recipes" / "dup-card.md").write_text("# dup-card\n## Mechanism\nA\n", encoding="utf-8")
        (sk2 / "references" / "recipes-metal" / "dup-card.md").write_text("# dup-card\n## Mechanism\nB\n", encoding="utf-8")
        (sk2 / "references" / "recipes-index.json").write_text(json.dumps({
            "recipes": [{
                "id": "dup-card", "op": "cuda.kernel", "bottleneck": "memory-bandwidth",
                "backend": "cuda", "verdict": "WIN", "source": "core",
                "rel_path": "recipes/dup-card.md", "hook": "h",
            }],
        }), encoding="utf-8")
        lr = kb_search.lint_kb(sk2, load_recipe_index_fn=recipes_io.load_recipe_index, check_doc_counts=False, check_portability=False)
        self.assertFalse(lr["passed"])
        self.assertTrue(any("DUPLICATE_RECIPE_FILE" in e for e in lr["errors"]), lr["errors"])





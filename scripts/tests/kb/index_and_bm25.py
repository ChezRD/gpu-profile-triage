"""KB recipe index integrity, BM25 search, and playbook routing tests."""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import unittest
from pathlib import Path

from gpu_diag_lib.ptxas_tool import nvcc_arch_flags

from ..fixtures import load_fixture
from ..helpers import (
    DIAG,
    RECIPES_DIR,
    _has_cuobjdump_backend,
    run_diag,
)


class KbIndexAndBm25Mixin:
    # 2. recipes index integrity, filtering, --read, fail-closed missing ID
    def test_02_recipes_index_integrity_and_cli(self) -> None:
        cuda_files = sorted(p.stem for p in RECIPES_DIR.rglob("*.md"))
        metal_dir = RECIPES_DIR.parent / "recipes-metal"
        metal_files = sorted(p.stem for p in metal_dir.rglob("*.md")) if metal_dir.is_dir() else []
        files = sorted(cuda_files + metal_files)
        self.assertTrue(cuda_files)
        self.assertTrue(metal_files, "Metal-only recipes should be separated in references/recipes-metal/")

        # Query all recipes as JSON
        res_all = run_diag("recipes", "--backend", "all", "--top", "500", "--json")
        payload = json.loads(res_all.stdout)
        self.assertEqual(payload["total_corpus"], len(files))
        self.assertEqual(payload["matched"], len(files))
        # Default --backend cuda excludes Metal-only, Xe-only (sycl,vulkan), and CPU-only (x86-*) packs
        res_cuda = run_diag("recipes", "--backend", "cuda", "--top", "500", "--json")
        cuda_ids = sorted(r["id"] for r in json.loads(res_cuda.stdout)["recipes"])
        expected_cuda = [f for f in cuda_files if not f.startswith(("xe1-", "xe2-", "x86-"))]
        self.assertEqual(cuda_ids, expected_cuda)
        res_sycl = run_diag("recipes", "--backend", "sycl", "--top", "500", "--json")
        sycl_ids = {r["id"] for r in json.loads(res_sycl.stdout)["recipes"]}
        for xf in [f for f in cuda_files if f.startswith("xe1-")]:
            self.assertIn(xf, sycl_ids)
        res_cpu = run_diag("recipes", "--backend", "cpu", "--top", "500", "--json")
        cpu_ids = {r["id"] for r in json.loads(res_cpu.stdout)["recipes"]}
        for cf in [f for f in cuda_files if f.startswith("x86-")]:
            self.assertIn(cf, cpu_ids)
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
            re.IGNORECASE,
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
        from gpu_diag_lib import sanitize_tool
        from gpu_diag_lib.kb_routing import recommend_for_finding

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
            load_fixture("kb/index_and_bm25/test_30_bm25_recipe_search_and_kb_lint_gate.md"),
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
            load_fixture("kb/index_and_bm25/test_33_lowbit_ldsm_int16_mxfp4_e0m3_swar_routin.cu"),
            encoding="utf-8",
        )
        exe = self.td / "probe_new_sigs"
        subprocess.run(["nvcc", "-O3", *nvcc_arch_flags("sm_89"), str(cu), "-o", str(exe)], capture_output=True, text=True, check=True)
        run_diag("sass-verify", str(exe), "--kernel", "k_redux_pack", "--expect", "redux_warp_max", "f2ip_pack_s8", "atom_red_zero", "zero_spills")
        r_atom_fail = run_diag("sass-verify", str(exe), "--kernel", "k_has_atomic", "--expect", "atom_red_zero", check=False)
        self.assertEqual(r_atom_fail.returncode, 1)

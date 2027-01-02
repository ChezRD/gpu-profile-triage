"""KB portability, isolated copy, domain BM25, and wave3/cycle2 routing tests."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import unittest

from ..helpers import (
    DIAG,
    SKILL_DIR,
    _docker_daemon_ok,
    run_diag,
)


class KbPortabilityAndRoutingMixin:
    def test_42_kb_lint_portability_gate(self) -> None:
        # Contract: `kb-lint` catches hardcoded /home/ paths, forbidden project tokens, and missing Docker bundles.
        # Construct forbidden tokens dynamically so this test file itself stays clean.
        bad_home = "/" + "home" + "/alice/workspace/tool.py"
        bad_proj = "ci" + "nq-rs/forge"
        bad_xtask = "cargo " + "xtask forge"

        fake_skill = self.td / "portable_lint_skill"
        (fake_skill / "references" / "recipes").mkdir(parents=True)
        (fake_skill / "docker" / "faial_shims").mkdir(parents=True)
        (fake_skill / "templates" / "backends" / "cuda").mkdir(parents=True)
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
            "templates/backends/cuda/arch_primitives.cuh",
            "templates/backends/cuda/skel_gemv_quant.cuh",
            "templates/backends/cuda/skel_norm_quant_epi.cuh",
            "templates/backends/cuda/skel_imma_gemm.cuh",
            "templates/backends/cuda/skel_attn_decode.cuh",
            "templates/backends/cuda/skel_moe_route.cuh",
            "templates/backends/cuda/skel_lm_head_screen.cuh",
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
        (fake_skill / "SKILL.md").write_text("# Skill\nTotal recipes: **1**\n", encoding="utf-8")

        ok_final = run_diag("kb-lint", "--skill-dir", str(fake_skill))
        self.assertEqual(ok_final.returncode, 0, ok_final.stdout)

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
                check=False,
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
            res = subprocess.run([sys.executable, str(iso_diag), *args], cwd=str(self.td), capture_output=True, text=True, env=clean_env, check=False)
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
        ref_re = re.compile(r"See KB recipe [`'\"]?([a-z0-9][a-z0-9-]{4,})[`'\"]?", re.IGNORECASE)
        inline_count = 0
        for p in [
            scripts_dir / "gpu_diag.py",
            scripts_dir / "agy_triage_guard.py",
            *sorted(p for p in (scripts_dir / "gpu_diag_lib").rglob("*.py") if "__pycache__" not in p.parts),
        ]:
            for ln_no, ln in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
                for m in ref_re.finditer(ln):
                    rid = m.group(1)
                    inline_count += 1
                    self.assertIn(rid, valid_ids, f"Broken inline KB ref in {p.name}:{ln_no}: {rid}")
        self.assertGreaterEqual(inline_count, 20)

        # 2) Every NCU diagnosis pattern routes to non-empty domain-accurate KB recipes
        ncu_paths = [
            scripts_dir / "gpu_diag_lib" / "ncu_analyzer.py",
            *sorted((scripts_dir / "gpu_diag_lib" / "ncu_analyzer_parts").glob("*.py")),
        ]
        ncu_txt = "\n".join(p.read_text(encoding="utf-8") for p in ncu_paths if p.is_file())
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

    def test_kb_lint_bm25f_and_routing_contracts(self) -> None:
        from gpu_diag_lib import kb_routing, kb_search, recipes_io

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

    def test_kb_overhead_anchor_and_duplicate_stem_contracts(self) -> None:
        from gpu_diag_lib import kb_routing, kb_search, recipes_io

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

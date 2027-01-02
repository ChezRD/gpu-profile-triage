"""Unroll icache, host->docker fallback, naming scheme, and wave/cycle2 contracts."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import unittest
from typing import Self

from ..fixtures import load_fixture
from ..helpers import (
    DIAG,
    _docker_daemon_ok,
    _has_ptxas_backend,
    _jscpd_available,
    _nvcc_supports_arch,
    run_diag,
)


class FallbackAndContractsMixin:
    def test_87_unroll_kb_icache_bloat_hygiene_and_triage_routing(self) -> None:
        """Verify UNROLL-01/02 boundaries via CLI, ptxas ICACHE_BLOAT_RISK >64KB threshold & show rendering, NCU ICACHE_FETCH_STALL thresholds, and CLI advise routing."""
        import gpu_diag as gd
        from gpu_diag_lib import ptxas_tool

        # 1) Unroll SRA spill check is enforced by real `ptxas-matrix` (exact STACK/STL/LDL — retired brittle regex UNROLL-01/02)
        if _has_ptxas_backend("sm_89"):
            cu_spill = self.td / "k_unroll_spill.cu"
            cu_spill.write_text(
                load_fixture("hygiene/fallback_and_contracts/test_87_unroll_kb_icache_bloat_hygiene_and_triag.cu"),
                encoding="utf-8",
            )
            r_sp = run_diag("ptxas-matrix", str(cu_spill), "--archs", "sm_89", check=False)
            self.assertEqual(r_sp.returncode, 1, r_sp.stdout + r_sp.stderr)
            self.assertTrue("STACK(" in r_sp.stdout or "SASS_SPILL(" in r_sp.stdout, r_sp.stdout)

            cu_ok = self.td / "k_unroll_clean.cu"
            cu_ok.write_text(
                load_fixture("hygiene/fallback_and_contracts/test_87_unroll_kb_icache_bloat_hygiene_and_triag_02.cu"),
                encoding="utf-8",
            )
            r_ok = run_diag("ptxas-matrix", str(cu_ok), "--archs", "sm_89", check=False)
            self.assertEqual(r_ok.returncode, 0, r_ok.stdout + r_ok.stderr)
        hy_ok_p = self.td / "hy_ok.json"
        cu_ok_h = self.td / "k_unroll_hyg.cu"
        cu_ok_h.write_text('__global__ void k_str(int* o) { const char* s = "#include <mma.h> nvcuda::wmma fp16out"; o[0] = (s[0] != 0); }\n', encoding="utf-8")
        run_diag("hygiene", str(cu_ok_h), "--strict", "--no-dup-check", "--out", str(hy_ok_p))
        hy_ok = json.loads(hy_ok_p.read_text(encoding="utf-8"))
        self.assertEqual(hy_ok["summary"]["unroll_hazards"], 0, hy_ok["violations"])

        # 2) ptxas_tool: exact 64.0 KB boundary (4096 insts == 64.0 KB -> <=64KB; 4097 insts -> >64KB) + CLI `show` rendering
        at_64kb = "\tFunction : k_at_64kb\n" + "".join(
            f"\t/*{i * 16:04x}*/ FFMA R2, R2, R3, R4 ;\n" for i in range(4095)
        ) + "\t/*fff0*/ EXIT ;\n"
        over_64kb = "\tFunction : k_over_64kb\n" + "".join(
            f"\t/*{i * 16:04x}*/ FFMA R2, R2, R3, R4 ;\n" for i in range(4200)
        ) + "\t/*10680*/ EXIT ;\n"
        sm_eq = ptxas_tool.inspect_cubin_sass_metrics(at_64kb)
        sm_hi = ptxas_tool.inspect_cubin_sass_metrics(over_64kb)
        self.assertEqual(sm_eq["k_at_64kb"]["sass_inst_count"], 4096)
        self.assertEqual(sm_eq["k_at_64kb"]["text_kb"], 64.0)
        self.assertEqual(sm_hi["k_over_64kb"]["sass_inst_count"], 4201)
        self.assertGreater(sm_hi["k_over_64kb"]["text_kb"], 64.0)

        pm_ic = self.td / "pm_icache_show.json"
        pm_ic.write_text(json.dumps({
            "kind": "ptxas_matrix", "source": "k_big.cu", "passed": True, "row_count": 1, "failures": [],
            "rows": [{
                "arch": "sm_89", "kernel": "k_over_64kb", "regs": 64, "stack_bytes": 0, "spill_stores": 0,
                "spill_loads": 0, "stl": 0, "ldl": 0, "static_smem_bytes": 0, "barriers": 1,
                "ctas_per_sm": 8, "occupancy_pct": 66.7, "sass_inst_count": 4201, "text_kb": 65.64,
                "icache_warnings": ["ICACHE_BLOAT_RISK(4201i/65.6KB>64KB:cap #pragma unroll)"], "violations": [],
            }],
        }), encoding="utf-8")
        r_show = run_diag("show", str(pm_ic))
        self.assertIn("ICACHE_BLOAT_RISK", r_show.stdout)

        # 3) NCU ICACHE_FETCH_STALL exact thresholds: 4.9% (no hit), 8.0% (MEDIUM), 16.5% (HIGH) + CLI advise routing
        for pct_val, exp_sev in ((4.9, None), (8.0, "MEDIUM"), (16.5, "HIGH")):
            k_obj = {
                "short_name": "k_big_unroll",
                "duration_us": 120.0,
                "grid_blocks": 136,
                "metrics": {
                    "smsp__warp_issue_stalled_no_instruction_per_warp_active.pct": pct_val,
                    "gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed": 25.0,
                },
            }
            ic_diags = [d for d in gd._classify_ncu_kernel(k_obj) if d["pattern"] == "ICACHE_FETCH_STALL"]
            if exp_sev is None:
                self.assertEqual(ic_diags, [], f"4.9% should not trigger ICACHE_FETCH_STALL: {ic_diags}")
            else:
                self.assertEqual(len(ic_diags), 1, ic_diags)
                self.assertEqual(ic_diags[0]["severity"], exp_sev)
                self.assertIn("pragma-unroll-sra-mlp-icache-rf-and-smem-rules", ic_diags[0]["fix"])

        mf_p = self.td / "mf_icache.json"
        mf_p.write_text(json.dumps({
            "kind": "manifest",
            "findings": [{
                "id": "F001",
                "severity": "HIGH",
                "category": "NCU_MICROARCH",
                "title": "k_big_unroll: ICACHE_FETCH_STALL no_instruction_pct=16.5",
                "evidence": "no_instruction_pct=16.5, text_kb=129.1",
                "loss_ms": 2.4,
            }],
        }), encoding="utf-8")
        adv_out = self.td / "adv_icache.json"
        run_diag("advise", str(mf_p), "--backend", "cuda", "--top", "3", "--out", str(adv_out))
        adv = json.loads(adv_out.read_text(encoding="utf-8"))
        recs = [r["id"] for r in adv["recommendations"][0]["try_recipes"]]
        self.assertIn("pragma-unroll-sra-mlp-icache-rf-and-smem-rules", recs, recs)

    @unittest.skipUnless(_has_ptxas_backend("sm_89"), "Requires host nvcc+cuobjdump or Docker")
    def test_87b_ptxas_matrix_icache_text_kb_live(self) -> None:
        cu_ok = self.td / "k_unroll_live.cu"
        cu_ok.write_text(
            load_fixture("hygiene/fallback_and_contracts/test_87b_ptxas_matrix_icache_text_kb_live.cu"),
            encoding="utf-8",
        )
        out_pm = self.td / "pm_unroll.json"
        r_pm = run_diag("ptxas-matrix", str(cu_ok), "--archs", "sm_89", "--out", str(out_pm), check=False)
        self.assertEqual(r_pm.returncode, 0, r_pm.stdout + r_pm.stderr)
        d_pm = json.loads(out_pm.read_text(encoding="utf-8"))
        self.assertGreater(d_pm["rows"][0].get("sass_inst_count", 0), 0)
        self.assertGreater(d_pm["rows"][0].get("text_kb", 0.0), 0.0)
        self.assertEqual(d_pm["rows"][0].get("icache_warnings", []), [])

    # 91. Strict `host -> docker` fallback chain across ptxas-matrix, cuobjdump, and faial
    def test_91_host_to_docker_fallback_chain(self) -> None:
        from unittest import mock

        from gpu_diag_lib import docker_tool, faial_tool, ptxas_tool

        # (1) ptxas-matrix per-arch host -> docker routing across 4 host environments
        all_rungs = ["sm_61", "sm_70", "sm_75", "sm_89", "sm_90a", "sm_100a", "sm_120a"]

        # 1a. CUDA 13.5 host (sm_75..sm_121): sm_75..sm_120a on host, legacy sm_61/sm_70 -> cuda-legacy
        b_c13 = ptxas_tool.resolve_ptxas_arch_backends(
            all_rungs,
            host_nvcc="/opt/cuda/bin/nvcc",
            host_cuobjdump="/opt/cuda/bin/cuobjdump",
            host_supported_archs=frozenset({"sm_75", "sm_80", "sm_86", "sm_89", "sm_90", "sm_100", "sm_120"}),
        )
        self.assertEqual(b_c13["sm_61"], "cuda-legacy")
        self.assertEqual(b_c13["sm_70"], "cuda-legacy")
        for a in ("sm_75", "sm_89", "sm_90a", "sm_100a", "sm_120a"):
            self.assertEqual(b_c13[a], "host", f"Expected host for {a} on CUDA 13.5: {b_c13}")

        # 1b. CUDA 12.4 host (sm_61..sm_90): sm_61..sm_90a on host (0 unnecessary Docker), sm_100a/sm_120a -> cuda-modern!
        b_c12 = ptxas_tool.resolve_ptxas_arch_backends(
            all_rungs,
            host_nvcc="/usr/local/cuda-12.4/bin/nvcc",
            host_cuobjdump="/usr/local/cuda-12.4/bin/cuobjdump",
            host_supported_archs=frozenset({"sm_61", "sm_70", "sm_75", "sm_80", "sm_86", "sm_89", "sm_90"}),
        )
        for a in ("sm_61", "sm_70", "sm_75", "sm_89", "sm_90a"):
            self.assertEqual(b_c12[a], "host", f"Expected host for {a} on CUDA 12.4: {b_c12}")
        for a in ("sm_100a", "sm_120a"):
            self.assertEqual(b_c12[a], "cuda-modern", f"Expected cuda-modern fallback for {a} on CUDA 12.4: {b_c12}")

        # 1c. Host without nvcc or without cuobjdump: legacy -> cuda-legacy, modern -> cuda-modern
        for h_nvcc, h_cuobj in ((None, None), ("/opt/cuda/bin/nvcc", None), (None, "/opt/cuda/bin/cuobjdump")):
            b_nohost = ptxas_tool.resolve_ptxas_arch_backends(
                all_rungs,
                host_nvcc=h_nvcc,
                host_cuobjdump=h_cuobj,
                host_supported_archs=frozenset({"sm_89"}),
            )
            self.assertEqual(b_nohost["sm_61"], "cuda-legacy")
            self.assertEqual(b_nohost["sm_70"], "cuda-legacy")
            for a in ("sm_75", "sm_89", "sm_90a", "sm_100a", "sm_120a"):
                self.assertEqual(b_nohost[a], "cuda-modern")

        # 1d. Explicit --docker-modern forces modern rungs to cuda-modern
        b_dm = ptxas_tool.resolve_ptxas_arch_backends(
            ["sm_61", "sm_89", "sm_100a"],
            host_nvcc="/opt/cuda/bin/nvcc",
            host_cuobjdump="/opt/cuda/bin/cuobjdump",
            host_supported_archs=frozenset({"sm_89", "sm_100"}),
            prefer_docker_modern=True,
        )
        self.assertEqual(b_dm, {"sm_61": "cuda-legacy", "sm_89": "cuda-modern", "sm_100a": "cuda-modern"})

        # (2) run_cuobjdump: host-first (0 Docker calls) -> Docker fallback -> fail-closed when both unavailable
        dummy_bin = self.td / "dummy.cubin"
        dummy_bin.write_bytes(b"\x7fELF")

        fake_ok = subprocess.CompletedProcess(["cuobjdump"], 0, "Function : k_ok\n", "")
        with (
            mock.patch.object(docker_tool, "find_nvidia_bin_optional", return_value="/opt/cuda/bin/cuobjdump"),
            mock.patch.object(docker_tool, "run_cmd", return_value=fake_ok) as m_run,
            mock.patch.object(docker_tool, "acquire_docker_session") as m_dk,
        ):
            r_host = docker_tool.run_cuobjdump(dummy_bin, ["-sass"])
            self.assertEqual(r_host.returncode, 0)
            self.assertEqual(m_run.call_args[0][0][0], "/opt/cuda/bin/cuobjdump")
            m_dk.assert_not_called()

        class _FakeSess:
            def __enter__(self) -> Self:
                return self

            def __exit__(self, *_a: object) -> None:
                return None

            def exec_argv(self, prog: str, args: list[str], **_kw: object) -> list[str]:
                return ["docker", "exec", "fake_cid", prog, *args]

        with (
            mock.patch.object(docker_tool, "find_nvidia_bin_optional", return_value=None),
            mock.patch.object(docker_tool, "docker_daemon_ready", return_value=(True, None)),
            mock.patch.object(docker_tool, "inspect_docker_image", return_value={"present": True}),
            mock.patch.object(docker_tool, "acquire_docker_session", return_value=_FakeSess()) as m_dk2,
            mock.patch.object(docker_tool, "run_cmd", return_value=fake_ok) as m_run2,
        ):
            r_dk = docker_tool.run_cuobjdump(dummy_bin, ["--dump-sass"])
            self.assertEqual(r_dk.returncode, 0)
            self.assertEqual(m_dk2.call_args[0][0], "cuda-modern")
            self.assertEqual(m_run2.call_args[0][0][:4], ["docker", "exec", "fake_cid", "/usr/local/cuda/bin/cuobjdump"])

        with (
            mock.patch.object(docker_tool, "find_nvidia_bin_optional", return_value=None),
            mock.patch.object(docker_tool, "docker_daemon_ready", return_value=(False, "daemon stopped")),
        ):
            with self.assertRaises(RuntimeError) as cm:
                docker_tool.run_cuobjdump(dummy_bin, ["-sass"])
            self.assertIn("cuobjdump", str(cm.exception))
            self.assertIn("Docker fallback is unavailable", str(cm.exception))

        # (3) resolve_faial_backend: host-first when all 3 binaries exist -> Docker fallback otherwise
        with mock.patch.object(faial_tool.shutil, "which", side_effect=lambda b: f"/usr/local/bin/{b}"):
            be, bins = faial_tool.resolve_faial_backend()
            self.assertEqual(be, "host")
            self.assertEqual(set(bins.keys()), {"faial-drf", "faial-cost", "cu-to-json"})
            be_pref, _ = faial_tool.resolve_faial_backend(prefer_docker=True)
            self.assertEqual(be_pref, "docker")

        with mock.patch.object(
            faial_tool.shutil,
            "which",
            side_effect=lambda b: "/usr/bin/faial-drf" if b == "faial-drf" else None,
        ):
            be_miss, bins_miss = faial_tool.resolve_faial_backend()
            self.assertEqual(be_miss, "docker")
            self.assertEqual(bins_miss, {})

        # (4) cuda_ast.resolve_tree_sitter_backend: host tree-sitter + CUDA grammar first -> Docker fallback -> fail-closed
        from gpu_diag_lib import cuda_ast

        prev_probe = cuda_ast._HOST_TS_PROBE
        try:
            cuda_ast._HOST_TS_PROBE = False
            ok_xml = subprocess.CompletedProcess(["tree-sitter"], 0, '<?xml version="1.0"?><translation_unit/>', "")
            with (
                mock.patch.object(cuda_ast.shutil, "which", return_value="/usr/local/bin/tree-sitter"),
                mock.patch.object(cuda_ast, "run_cmd", return_value=ok_xml),
            ):
                be_h, bin_h, _ = cuda_ast.resolve_tree_sitter_backend()
                self.assertEqual(be_h, "host")
                self.assertEqual(bin_h, "/usr/local/bin/tree-sitter")

            cuda_ast._HOST_TS_PROBE = False
            with mock.patch.object(cuda_ast.shutil, "which", return_value=None):
                be_d, bin_d, _ = cuda_ast.resolve_tree_sitter_backend()
                self.assertEqual(be_d, "docker")
                self.assertEqual(bin_d, cuda_ast._DOCKER_TS_BIN)
                with mock.patch.object(cuda_ast, "docker_daemon_ready", return_value=(False, "daemon stopped")):
                    with self.assertRaises(RuntimeError) as cm_ts:
                        cuda_ast._run_tree_sitter_xml_batch(["__global__ void k() {}"])
                    self.assertIn("tree-sitter", str(cm_ts.exception))
                    self.assertIn("daemon stopped", str(cm_ts.exception))
        finally:
            cuda_ast._HOST_TS_PROBE = prev_probe

        # Live CUDA 12/13 attributes (__align__, __maxnreg__, __cluster_dims__) + AST-loop SYNC-05 + UTF-8 comments
        if _docker_daemon_ok():
            parsed = cuda_ast.parse_cuda_source(
                load_fixture("hygiene/fallback_and_contracts/test_91_host_to_docker_fallback_chain.cu")
            )
            self.assertEqual([g["name"] for g in parsed.globals], ["k_attr"])
            self.assertEqual(len(parsed.asms), 1)
            self.assertTrue(parsed.asms[0]["in_loop"], parsed.asms)
            self.assertTrue(parsed.asms[0]["is_volatile"], parsed.asms)
            self.assertIn('"memory"', parsed.asms[0]["clobbers"])
            self.assertNotIn("проверка", parsed.masked_no_str)
            self.assertEqual(len(parsed.masked_no_str.splitlines()), 9)

    @unittest.skipUnless(
        _docker_daemon_ok() and shutil.which("nvcc") and shutil.which("cuobjdump"),
        "Requires Docker daemon + host nvcc/cuobjdump",
    )
    def test_91b_ptxas_host_to_docker_live(self) -> None:
        cu = self.td / "k_h2d_chain.cu"
        cu.write_text(
            "__global__ void k_chain(const int* a, int* b) { int i = threadIdx.x; b[i] = a[i] + 3; }\n",
            encoding="utf-8",
        )
        out_p = self.td / "pm_h2d.json"
        r = run_diag("ptxas-matrix", str(cu), "--archs", "sm_61,sm_89", "--out", str(out_p), check=False)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        d = json.loads(out_p.read_text(encoding="utf-8"))
        by_arch = {row["arch"]: row["toolchain"] for row in d["rows"]}
        if _nvcc_supports_arch("sm_89"):
            self.assertEqual(by_arch["sm_89"], "host_nvcc")
        if _nvcc_supports_arch("sm_61"):
            self.assertEqual(by_arch["sm_61"], "host_nvcc")
        else:
            self.assertTrue(by_arch["sm_61"].startswith("docker:"), by_arch)
            self.assertIn("cuda-legacy", d.get("docker_sessions", {}))

    def test_93_hygiene_advisory_rung_op_naming_scheme(self) -> None:
        """Advisory rung/op naming recommendations MUST NEVER fail `--strict` (`exit 0`, `passed=True`),
        must mark `ask_user_before_renaming=True`, catch non-conforming files/kernels (`NAMING-01/02/03`),
        accept clean rung/op names (including `void __launch_bounds__(...) k_...`), and honor `NAMING_SCHEME_OK`."""
        # 1) Clean rung + op-domain tree -> 0 advisory items
        clean_root = self.td / "clean_csrc"
        (clean_root / "arch").mkdir(parents=True)
        (clean_root / "rungs").mkdir(parents=True)
        (clean_root / "attn").mkdir(parents=True)
        (clean_root / "gemm").mkdir(parents=True)
        (clean_root / "arch" / "r2b_ada_ops.cuh").write_text("#pragma once\n// rung ops\n", encoding="utf-8")
        (clean_root / "rungs" / "r3_hopper.cu").write_text(
            "__global__ void __launch_bounds__(128, 2) k_r3_wgmma_plain8(const int* a, int* b) { int i = threadIdx.x; b[i] = a[i]; }\n",
            encoding="utf-8",
        )
        (clean_root / "attn" / "kv_planar.cuh").write_text(
            "__global__ __launch_bounds__(128, 2) void k_kv_planar_gqa_decode_d128(const int* a, int* b) { int i = threadIdx.x; b[i] = a[i]; }\n",
            encoding="utf-8",
        )
        (clean_root / "gemm" / "gemm_ozaki2.cuh").write_text(
            "__global__ void k_ozaki2_split_f32_to_s8u8(const int* a, int* b) { int i = threadIdx.x; b[i] = a[i]; }\n",
            encoding="utf-8",
        )
        out_c = self.td / "hyg_clean_93.json"
        r_c = run_diag("hygiene", str(clean_root), "--strict", "--no-dup-check", "--no-dead-helpers", "--out", str(out_c))
        self.assertEqual(r_c.returncode, 0, r_c.stdout + r_c.stderr)
        dc = json.loads(out_c.read_text(encoding="utf-8"))
        self.assertTrue(dc["passed"])
        self.assertEqual(dc["naming_recommendations"]["count"], 0, dc["naming_recommendations"])
        self.assertTrue(dc["naming_recommendations"]["advisory_only"])
        self.assertTrue(dc["naming_recommendations"]["ask_user_before_renaming"])

        # 2) Non-conforming tree -> emits advisory items, YET `--strict` STILL exits 0 (`passed=True`)!
        bad_root = self.td / "bad_csrc"
        (bad_root / "rungs").mkdir(parents=True)
        (bad_root / "MyKernels.cu").write_text(
            "__global__ void runStuff(const int* a, int* b) { int i = threadIdx.x; b[i] = a[i]; }\n"
            "// NAMING_SCHEME_OK(reason=external C ABI symbol)\n"
            "__global__ void legacyAbiKernel(const int* a, int* b) { int i = threadIdx.x; b[i] = a[i]; }\n",
            encoding="utf-8",
        )
        (bad_root / "rungs" / "r1_turing.cu").write_text(
            "__global__ void k_gemm_plain(const int* a, int* b) { int i = threadIdx.x; b[i] = a[i]; }\n",
            encoding="utf-8",
        )
        out_b = self.td / "hyg_bad_93.json"
        r_b = run_diag("hygiene", str(bad_root), "--strict", "--no-dup-check", "--no-dead-helpers", "--out", str(out_b))
        self.assertEqual(r_b.returncode, 0, "Advisory naming recommendations must NEVER fail --strict!")
        db = json.loads(out_b.read_text(encoding="utf-8"))
        self.assertTrue(db["passed"])
        self.assertEqual(db["violations"], [])
        rules_hit = {(it["rule"], it["symbol"]) for it in db["naming_recommendations"]["items"]}
        self.assertIn(("NAMING-01_FILE_SCHEME", "MyKernels.cu"), rules_hit)
        self.assertIn(("NAMING-02_KERNEL_PREFIX", "runStuff"), rules_hit)
        self.assertIn(("NAMING-03_OP_MATCHER_TOKEN", "runStuff"), rules_hit)
        self.assertIn(("NAMING-02_RUNG_KERNEL_PREFIX", "k_gemm_plain"), rules_hit)
        self.assertFalse(any(it["symbol"] == "legacyAbiKernel" for it in db["naming_recommendations"]["items"]))
        self.assertIn("ADVISORY ONLY", r_b.stdout)
        self.assertIn("ask user before renaming", r_b.stdout)

        # 3) Verify canonical rung/op kernel names classify cleanly in kb_routing.classify_kernel_op
        sys.path.insert(0, str(DIAG.parent))
        from gpu_diag_lib.kb_routing import classify_kernel_op
        self.assertEqual(classify_kernel_op("k_kv_planar_gqa_decode_d128"), "attention.verify")
        self.assertEqual(classify_kernel_op("k_kv_planar_gqa_decode_merge"), "attention.reduce")
        self.assertEqual(classify_kernel_op("k_r3_wgmma_plain8"), "gemm.quant")
        self.assertEqual(classify_kernel_op("k_r4_tcgen05_plain8"), "gemm.quant")
        self.assertEqual(classify_kernel_op("k_moe_grouped_imma_b128"), "moe.grouped")
        self.assertEqual(classify_kernel_op("k_syrk_add_sym_f32"), "gemm.quant")
        self.assertEqual(classify_kernel_op("k_syrk_tf32"), "gemm.quant")

        # 4) Converter/BLAS/optimizer production kernels & tests/ harnesses must NOT spam NAMING-03,
        #    while plan/phase/stage/task/KB-optimized jargon in dirs/files/kernels/comments MUST trigger NAMING-04
        #    (and legitimate `Stage 1` / `phase 0` / `fp8` / `p1_2b` MUST NOT false-positive!).
        conv_ok = self.td / "conv_clean"
        (conv_ok / "tests").mkdir(parents=True)
        (conv_ok / "hout_triu.cuh").write_text(
            "// Stage-2 merge & next-stage 16 B prefetch (mbarrier phase 0 -> phase 1, fp8 input)\n"
            "__global__ void k_syrk_add_sym_f32(const float* a, float* b) { int i = threadIdx.x; b[i] = a[i]; }\n"
            "__global__ void k_plain_ldlq_block_reg_f32(const float* a, float* b) { int i = threadIdx.x; b[i] = a[i]; }\n"
            "__global__ void k_fisher_eb_shrink_f32(const float* a, float* b) { int i = threadIdx.x; b[i] = a[i]; }\n"
            "__global__ void k_srow_adamw_step_f32(const float* a, float* b) { int i = threadIdx.x; b[i] = a[i]; }\n"
            "__global__ void k_while_step_i32(const int* a, int* b) { int i = threadIdx.x; b[i] = a[i]; }\n",
            encoding="utf-8",
        )
        (conv_ok / "tests" / "bench_all_custom.cu").write_text(
            "__global__ void k_stress_dram_thrash(const int* a, int* b) { int i = threadIdx.x; b[i] = a[i]; }\n"
            "__global__ void k_test_exact_fdiv_rn(const float* a, float* b) { int i = threadIdx.x; b[i] = a[i]; }\n"
            "__global__ void k_decode_parity_57(const int* a, int* b) { int i = threadIdx.x; b[i] = a[i]; }\n",
            encoding="utf-8",
        )
        out_co = self.td / "hyg_conv_ok_93.json"
        r_co = run_diag("hygiene", str(conv_ok), "--strict", "--no-dup-check", "--no-dead-helpers", "--out", str(out_co))
        self.assertEqual(r_co.returncode, 0, r_co.stdout + r_co.stderr)
        dco = json.loads(out_co.read_text(encoding="utf-8"))
        self.assertEqual(dco["naming_recommendations"]["count"], 0, dco["naming_recommendations"])

        jargon_root = self.td / "jargon_src" / "p8_gpu"
        jargon_root.mkdir(parents=True)
        (jargon_root / "conv_p8_fisher.cuh").write_text(
            "// Plan 8 Phase 1: KB-optimized Fisher probe for Task 0a\n"
            "__global__ void k_p8_fisher_row_acc(const float* a, float* b) { int i = threadIdx.x; b[i] = a[i]; }\n",
            encoding="utf-8",
        )
        (jargon_root / "bench_plan8_gpu.cu").write_text(
            "// Stage-7 benchmark harness\n"
            "__global__ void k_test_smoke(const int* a, int* b) { int i = threadIdx.x; b[i] = a[i]; }\n",
            encoding="utf-8",
        )
        t_tok = "t18" + "_2"
        T_tok = "T18" + ".2"
        bug_tok = "BUG-P0" + "-5"
        mat_tok = "MAT-" + "2"
        step_tok = "STEP" + "18"
        (jargon_root / f"skel_attn_{t_tok}.cuh").write_text(
            f"// {T_tok} parity ({bug_tok}, {mat_tok}, {step_tok})\n"
            f"// @section:begin attn_{t_tok}_vskip\n"
            f"__global__ void k_attn_{t_tok}_verify(const int* a, int* b) {{ int i = threadIdx.x; b[i] = a[i]; }}\n",
            encoding="utf-8",
        )
        out_jg = self.td / "hyg_jargon_93.json"
        r_jg = run_diag("hygiene", str(jargon_root), "--strict", "--no-dup-check", "--no-dead-helpers", "--out", str(out_jg))
        self.assertEqual(r_jg.returncode, 0, "NAMING-04 advisory must stay non-blocking!")
        djg = json.loads(out_jg.read_text(encoding="utf-8"))
        jg_rules = {(it["rule"], it["symbol"]) for it in djg["naming_recommendations"]["items"]}
        self.assertIn(("NAMING-04_WORKFLOW_JARGON", "p8_gpu"), jg_rules)
        self.assertIn(("NAMING-04_WORKFLOW_JARGON", "conv_p8_fisher.cuh"), jg_rules)
        self.assertIn(("NAMING-04_WORKFLOW_JARGON", "k_p8_fisher_row_acc"), jg_rules)
        self.assertIn(("NAMING-04_WORKFLOW_JARGON", "bench_plan8_gpu.cu"), jg_rules)
        self.assertIn(("NAMING-04_WORKFLOW_JARGON", f"skel_attn_{t_tok}.cuh"), jg_rules)
        self.assertIn(("NAMING-04_WORKFLOW_JARGON", f"k_attn_{t_tok}_verify"), jg_rules)
        self.assertTrue(any(r == "NAMING-04_WORKFLOW_JARGON_COMMENT" for r, _ in jg_rules), jg_rules)
        t18_c = [
            it["snippet"]
            for it in djg["naming_recommendations"]["items"]
            if it["rule"] == "NAMING-04_WORKFLOW_JARGON_COMMENT" and it["file"].endswith(f"skel_attn_{t_tok}.cuh")
        ]
        self.assertEqual(len(t18_c), 1, djg["naming_recommendations"]["items"])
        self.assertIn(T_tok, t18_c[0])
        self.assertIn(bug_tok, t18_c[0])
        self.assertIn(mat_tok, t18_c[0])
        self.assertIn(step_tok, t18_c[0])
        self.assertIn("L2", t18_c[0])  # L2 is exclusively `// @section:begin attn_t18_2_vskip`
        # Ensure CLI output does NOT truncate the concise advice
        self.assertIn("ask user before renaming", r_jg.stdout)
        self.assertNotIn("NAMING-03_OP_MATCHER_TOKEN", r_jg.stdout)

    def test_anti_stub_deadlock_and_dim_truncation_guards(self) -> None:
        """BAN-19/20/21 must fail hygiene --strict on single-CTA release deadlocks, silent dim caps, and zero-ptr stubs with 0 FP."""
        clean_cu = self.td / "anti_stub_clean.cu"
        clean_cu.write_text(
            "struct Tile { unsigned long long scale_ptr; };\n"
            "__device__ void ok_fn(Tile* t, unsigned long long p, int seq_len, int q0, int ok) {\n"
            "    int q_valid = min(16, seq_len - q0);\n"
            "    t->scale_ptr = ok ? p : 0ULL;\n"
            "    (void)q_valid;\n"
            "}\n",
            encoding="utf-8",
        )
        r_ok = run_diag("hygiene", str(clean_cu), "--strict", "--no-dup-check", "--no-dead-helpers")
        self.assertEqual(r_ok.returncode, 0, r_ok.stdout)

        bad_cu = self.td / "anti_stub_bad.cu"
        bad_cu.write_text(
            load_fixture("hygiene/fallback_and_contracts/anti_stub_bad.cu"),
            encoding="utf-8",
        )
        out_bad = self.td / "anti_stub_bad.json"
        r_bad = run_diag("hygiene", str(bad_cu), "--strict", "--no-dup-check", "--no-dead-helpers", "--out", str(out_bad), check=False)
        self.assertEqual(r_bad.returncode, 1, r_bad.stdout)
        rules = {v["rule"] for v in json.loads(out_bad.read_text(encoding="utf-8"))["violations"]}
        self.assertIn("BAN-19_SINGLE_CTA_RELEASE_DEADLOCK", rules)
        self.assertIn("BAN-20_SILENT_DIM_TRUNCATION", rules)
        self.assertIn("BAN-21_ZERO_STUB_PTR_FIELD", rules)

    def test_hygiene_ban_regex_reports_and_fails_on_matching_source(self) -> None:
        sys.path.insert(0, str(DIAG.parent))
        from gpu_diag_lib.audit_tool import audit_binary_and_sources
        from gpu_diag_lib.hygiene_tool import run_hygiene

        cu = self.td / "ban_target.cu"
        cu.write_text("__global__ void k(int* a) { int FORBIDDEN_LEGACY_API = 1; a[0] = FORBIDDEN_LEGACY_API; }\n", encoding="utf-8")
        rep = run_hygiene([cu], audit_fn=audit_binary_and_sources, ban_regex=r"FORBIDDEN_LEGACY_API", check_duplicates=False)
        self.assertFalse(rep["passed"], msg=f"hygiene --ban-regex silently passed on banned token: {rep}")
        self.assertGreaterEqual(rep["summary"]["static_bans"], 1)
        self.assertTrue(any(v["rule"] == "BAN_REGEX" for v in rep["violations"]))

    def test_audit_and_hygiene_ignore_cpp_block_comments(self) -> None:
        sys.path.insert(0, str(DIAG.parent))
        from gpu_diag_lib.audit_tool import audit_binary_and_sources
        from gpu_diag_lib.hygiene_tool import run_hygiene

        cu = self.td / "block_comment_ok.cu"
        cu.write_text(
            load_fixture("hygiene/fallback_and_contracts/test_audit_and_hygiene_ignore_cpp_block_comments.cu"),
            encoding="utf-8",
        )
        aud = audit_binary_and_sources(None, [cu])
        self.assertEqual(aud["fp_materialization_errors"], [], msg=f"Block comment triggered FP error: {aud['fp_materialization_errors']}")
        self.assertEqual(aud["host_polling_loops"], [], msg=f"Block comment triggered host polling: {aud['host_polling_loops']}")
        hyg = run_hygiene([cu], audit_fn=audit_binary_and_sources, check_duplicates=False)
        self.assertTrue(hyg["passed"], msg=f"Block comment failed hygiene: {hyg['violations']}")

    def test_hygiene_jscpd_filters_signature_tail_short_prologue_keeps_real_body_clones(self) -> None:
        if not _jscpd_available():
            self.skipTest("jscpd not installed")
        # Contract: jscpd clones that merely glue unmatched trailing kernel parameter declarations
        # onto a short (< min_lines) thread-coordinate prologue are NOT real body clones; however,
        # clones with >= min_lines of duplicated body logic (including after trailing params or
        # containing control-flow `if (...) {`) MUST still fail closed with CODE_DUPLICATION.
        sig_only = self.td / "sig_tail_prologue.cuh"
        sig_only.write_text(
            load_fixture("hygiene/fallback_and_contracts/test_hygiene_jscpd_filters_signature_tail_short_.cu"),
            encoding="utf-8",
        )
        out_ok = self.td / "hyg_sig_ok.json"
        r_ok = run_diag("hygiene", str(sig_only), "--strict", "--no-dead-helpers", "--out", str(out_ok), check=False)
        self.assertEqual(r_ok.returncode, 0, msg=f"Signature tail + 4L prologue must not fail CODE_DUPLICATION:\n{r_ok.stdout}")
        d_ok = json.loads(out_ok.read_text(encoding="utf-8"))
        self.assertEqual(d_ok["summary"]["duplicate_clones"], 0, d_ok["duplicates"])

        # Negative 1: trailing params + 6+ body lines duplicated MUST still fail CODE_DUPLICATION
        real_body = self.td / "sig_plus_real_body_clone.cuh"
        real_body.write_text(
            load_fixture("hygiene/fallback_and_contracts/test_hygiene_jscpd_filters_signature_tail_short__02.cu"),
            encoding="utf-8",
        )
        r_bad1 = run_diag("hygiene", str(real_body), "--strict", "--no-dead-helpers", check=False)
        self.assertEqual(r_bad1.returncode, 1, msg=f"6+ duplicated body lines after sig tail must fail:\n{r_bad1.stdout}")
        self.assertIn("CODE_DUPLICATION", r_bad1.stdout)

        # Negative 2: duplicated body starting with matched `if (...) {` (5 non-`}` lines after `{`,
        # 7 lines total) MUST still fail CODE_DUPLICATION (control-flow parens are balanced, depth == 0).
        if_body = self.td / "if_body_clone.cuh"
        if_body.write_text(
            load_fixture("hygiene/fallback_and_contracts/test_hygiene_jscpd_filters_signature_tail_short__03.cu"),
            encoding="utf-8",
        )
        r_bad2 = run_diag("hygiene", str(if_body), "--strict", "--no-dead-helpers", check=False)
        self.assertEqual(r_bad2.returncode, 1, msg=f"Duplicated body with if(...) {{ must still fail:\n{r_bad2.stdout}")
        self.assertIn("CODE_DUPLICATION", r_bad2.stdout)

    def test_hygiene_naming_and_guard_contracts(self) -> None:
        # 1) Hygiene: /* note */ #include "mma.h" caught by BAN-14; SYNC-05 catches mbarrier_try_wait outside loop;
        #    SYNC-07 scoped per-TU; NAMING-04 zero FP on stage1/phase2/step3/wave2/scratch/p127; --no-naming works
        hdir = self.td / "w1_hyg"
        hdir.mkdir()
        (hdir / "a_coop_caller.cu").write_text(
            "void launch() { cudaLaunchCooperativeKernel(nullptr, 1, 1, nullptr, 0, 0); }\n",
            encoding="utf-8",
        )
        (hdir / "b_kernel.cu").write_text(
            '/* note */ #include "mma.h"\n'
            "__global__ void k_stage1_phase2_step3_wave2_p127_scratch(int* a, uint64_t* bar) {\n"
            "  for (int i = 0; i < 4; ++i) { a[i] += 1; }\n"
            "  ptx::mbarrier_try_wait_parity(bar, 0);\n"
            "  cooperative_groups::this_grid().sync();\n"
            "}\n",
            encoding="utf-8",
        )
        out_h = self.td / "w1_hyg.json"
        r_h = run_diag("hygiene", str(hdir), "--strict", "--no-dup-check", "--no-dead-helpers", "--out", str(out_h), check=False)
        self.assertEqual(r_h.returncode, 1, r_h.stdout)
        dh = json.loads(out_h.read_text(encoding="utf-8"))
        rules = {v["rule"] for v in dh["violations"]}
        self.assertIn("BAN-14_MMA_H", rules)
        self.assertIn("SYNC-05_MBARRIER_TRY_WAIT_NO_LOOP", rules)
        self.assertIn("SYNC-07_GRID_SYNC_WITHOUT_COOP_CHECK", rules)
        self.assertFalse(
            any(it["rule"] == "NAMING-04_WORKFLOW_JARGON" for it in dh["naming_recommendations"]["items"]),
            dh["naming_recommendations"]["items"],
        )
        out_nn = self.td / "w1_hyg_nn.json"
        run_diag("hygiene", str(hdir), "--no-dup-check", "--no-dead-helpers", "--no-naming", "--out", str(out_nn), check=False)
        self.assertEqual(json.loads(out_nn.read_text(encoding="utf-8"))["naming_recommendations"]["count"], 0)

        # 2) agy_triage_guard: `|| :` bypass, mismatched check-coverage keeps audit_warnings,
        #    triage --out-dir vs --out, env-check does NOT reset edit streak, pre-compaction sliced SKILL.md blocks
        guard = DIAG.parent / "agy_triage_guard.py"
        art = self.td / "w3_guard_art"
        art.mkdir()
        tr = self.td / "w3_guard_tr.jsonl"
        tr.write_text("", encoding="utf-8")

        def _g(p: dict[str, object]) -> dict[str, object]:
            full_p = dict(p, artifactDirectoryPath=str(art), transcriptPath=str(tr))
            res = subprocess.run([sys.executable, str(guard)], input=json.dumps(full_p), capture_output=True, text=True, check=True)
            return json.loads(res.stdout.strip())

        tdir = self.td / "triage_sep"
        tdir.mkdir()
        mf_real = tdir / "diag_manifest.json"
        mf_real.write_text(json.dumps({"kind": "manifest", "sources": {"audit_binary": "a.out"}, "findings": []}), encoding="utf-8")
        mf_other = self.td / "other_manifest.json"
        mf_other.write_text(json.dumps({"kind": "manifest", "findings": []}), encoding="utf-8")
        cu_t = self.td / "guard_test.cu"
        cu_t.write_text("__global__ void k() {}\n", encoding="utf-8")

        # triage with BOTH --out-dir and --out must track out-dir/diag_manifest.json
        _g({"hookEventName": "PostToolUse", "toolCall": {"name": "run_command", "args": {"CommandLine": f"python3 {DIAG} triage --nsys a.json --out-dir {tdir} --out {self.td/'sum.json'}"}}})
        # audit EXIT 2 sets audit_warnings
        with tr.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"step_index": 5, "type": "GENERIC", "content": "EXIT 2 [AUDIT_WARNINGS]: mufu_offload=1"}) + "\n")
        _g({"hookEventName": "PostToolUse", "stepIdx": 5, "error": "exit status 2", "toolCall": {"name": "run_command", "args": {"CommandLine": f"python3 {DIAG} audit --binary a.out"}}})
        # `check-coverage || :` bypass MUST NOT clear pending_manifest
        _g({"hookEventName": "PostToolUse", "toolCall": {"name": "run_command", "args": {"CommandLine": f"python3 {DIAG} check-coverage {mf_real} r.json || :"}}})
        d1 = _g({"hookEventName": "PreToolUse", "toolCall": {"name": "edit_file", "args": {"Path": str(cu_t)}}})
        self.assertEqual(d1.get("decision"), "deny", d1)
        # Mismatched check-coverage MUST NOT clear audit_warnings
        _g({"hookEventName": "PostToolUse", "toolCall": {"name": "run_command", "args": {"CommandLine": f"python3 {DIAG} check-coverage {mf_other} r.json"}}})
        s1 = _g({"hookEventName": "Stop", "terminationReason": "NO_TOOL_CALL", "fullyIdle": True})
        self.assertIn("AUDIT_WARNINGS", str(s1.get("reason")), s1)
        # Matching check-coverage clears both
        _g({"hookEventName": "PostToolUse", "toolCall": {"name": "run_command", "args": {"CommandLine": f"python3 {DIAG} check-coverage {mf_real} r.json"}}})
        # env-check MUST NOT clear 2-edit streak
        for _ in range(2):
            _g({"hookEventName": "PostToolUse", "toolCall": {"name": "edit_file", "args": {"Path": str(cu_t)}}})
        _g({"hookEventName": "PostToolUse", "toolCall": {"name": "run_command", "args": {"CommandLine": f"python3 {DIAG} env-check"}}})
        d_env = _g({"hookEventName": "PreToolUse", "toolCall": {"name": "edit_file", "args": {"Path": str(cu_t)}}})
        self.assertEqual(d_env.get("decision"), "deny", "env-check must not reset 2-edit streak!")
        # Sliced SKILL.md read before compaction blocks edits until full read
        _g({"hookEventName": "PostToolUse", "toolCall": {"name": "run_command", "args": {"CommandLine": f"python3 {DIAG} hygiene {cu_t}"}}})
        _g({"hookEventName": "PostToolUse", "toolCall": {"name": "read_file", "args": {"Path": str(DIAG.parent.parent / "SKILL.md"), "StartLine": 1, "EndLine": 10}}})
        d_sl = _g({"hookEventName": "PreToolUse", "toolCall": {"name": "edit_file", "args": {"Path": str(cu_t)}}})
        self.assertEqual(d_sl.get("decision"), "deny")
        self.assertIn("IN FULL", str(d_sl.get("reason")))

    def test_hygiene_docker_pool_and_guard_bypass_contracts(self) -> None:
        from gpu_diag_lib import hygiene_tool

        # 1) C2-R1-09, C2-R1-10, C2-R1-14: braced launch magic, aliased this_grid().sync(), <cuda/mma.h> & using namespace nvcuda
        cu_h = self.td / "c2_hygiene_cases.cu"
        cu_h.write_text(
            load_fixture("hygiene/fallback_and_contracts/test_hygiene_docker_pool_and_guard_bypass.cu"),
            encoding="utf-8",
        )
        out_h = self.td / "c2_hyg.json"
        r_h = run_diag("hygiene", str(cu_h), "--strict", "--no-naming", "--out", str(out_h), check=False)
        self.assertEqual(r_h.returncode, 1, r_h.stdout + r_h.stderr)
        dh = json.loads(out_h.read_text(encoding="utf-8"))
        rules = [v["rule"] for v in dh["violations"]]
        self.assertIn("BAN-14_MMA_H", rules)
        self.assertIn("BAN-14_WMMA", rules)
        self.assertIn("SYNC-07_GRID_SYNC_WITHOUT_COOP_CHECK", rules)
        self.assertGreaterEqual(rules.count("HARDCODED_LAUNCH_MAGIC"), 2, rules)

        # 2) C2-R1-21: >=8-line `if (...) {` condition must NOT be misclassified as a function signature
        long_if = ["if ("] + [f"  a{i} == {i} &&" for i in range(10)] + ["  a10 == 10) {"]
        self.assertTrue(hygiene_tool._prev_open_paren_is_ctrl(long_if, len(long_if)))

        # 3) C2-R2-01, C2-R2-11, C2-R2-20: guard hook shell-chaining / unspaced pipe / NSYS-only audit_warnings / broken CLI streak / ByteOffset / post-full slice
        guard = DIAG.parent / "agy_triage_guard.py"
        art = self.td / "c2_guard_art"
        art.mkdir()
        tr = self.td / "c2_guard_tr.jsonl"
        tr.write_text("", encoding="utf-8")

        def _g(p: dict[str, object]) -> dict[str, object]:
            full_p = dict(p, artifactDirectoryPath=str(art), transcriptPath=str(tr), cwd=str(self.td))
            res = subprocess.run([sys.executable, str(guard)], input=json.dumps(full_p), capture_output=True, text=True, check=True)
            return json.loads(res.stdout.strip())

        mf_nsys_only = self.td / "mf_nsys_only.json"
        mf_nsys_only.write_text(json.dumps({"kind": "manifest", "sources": {"nsys": "a.json", "audit": None}, "findings": []}), encoding="utf-8")
        cu_g = self.td / "c2_guard_k.cu"
        cu_g.write_text("__global__ void k() {}\n", encoding="utf-8")

        # Full SKILL.md read, then a targeted slice must NOT re-arm skill_read_partial
        _g({"hookEventName": "PostToolUse", "toolCall": {"name": "read_file", "args": {"Path": str(DIAG.parent.parent / "SKILL.md")}}})
        _g({"hookEventName": "PostToolUse", "toolCall": {"name": "read_file", "args": {"Path": str(DIAG.parent.parent / "SKILL.md"), "StartLine": 1, "EndLine": 10}}})
        self.assertEqual(_g({"hookEventName": "PreToolUse", "toolCall": {"name": "edit_file", "args": {"Path": str(cu_g)}}}).get("decision"), "allow")

        # Pending manifest + `; echo PASS` and `|tee` bypasses MUST NOT clear pending_manifest
        _g({"hookEventName": "PostToolUse", "toolCall": {"name": "run_command", "args": {"CommandLine": f"python3 {DIAG} manifest --nsys a.json --out mf_nsys_only.json"}}})
        with tr.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"step_index": 10, "type": "GENERIC", "content": "PASS"}) + "\n")
        _g({"hookEventName": "PostToolUse", "stepIdx": 10, "toolCall": {"name": "run_command", "args": {"CommandLine": f"python3 {DIAG} check-coverage mf_nsys_only.json r.json >/dev/null ; echo PASS"}}})
        self.assertEqual(_g({"hookEventName": "PreToolUse", "toolCall": {"name": "edit_file", "args": {"Path": str(cu_g)}}}).get("decision"), "deny")
        _g({"hookEventName": "PostToolUse", "stepIdx": 10, "toolCall": {"name": "run_command", "args": {"CommandLine": f"python3 {DIAG} check-coverage mf_nsys_only.json r.json|tee /tmp/x"}}})
        self.assertEqual(_g({"hookEventName": "PreToolUse", "toolCall": {"name": "edit_file", "args": {"Path": str(cu_g)}}}).get("decision"), "deny")

        # Audit EXIT 2 + NSYS-only check-coverage MUST NOT clear audit_warnings
        with tr.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"step_index": 11, "type": "GENERIC", "content": "EXIT 2 [AUDIT_WARNINGS]: mufu=1"}) + "\n")
        _g({"hookEventName": "PostToolUse", "stepIdx": 11, "error": "exit status 2", "toolCall": {"name": "run_command", "args": {"CommandLine": f"python3 {DIAG} audit --binary a.out"}}})
        _g({"hookEventName": "PostToolUse", "stepIdx": 10, "toolCall": {"name": "run_command", "args": {"CommandLine": f"python3 {DIAG} check-coverage mf_nsys_only.json r.json"}}})
        st_aw = _g({"hookEventName": "Stop", "terminationReason": "NO_TOOL_CALL", "fullyIdle": True})
        self.assertIn("AUDIT_WARNINGS", str(st_aw.get("reason")), st_aw)

        # Broken audit CLI (no real report in output) MUST NOT reset 2-edit streak
        for _ in range(2):
            _g({"hookEventName": "PostToolUse", "toolCall": {"name": "edit_file", "args": {"Path": str(cu_g)}}})
        with tr.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"step_index": 12, "type": "GENERIC", "content": "usage: gpu_diag.py audit: error: unrecognized arguments: --bogus"}) + "\n")
        _g({"hookEventName": "PostToolUse", "stepIdx": 12, "error": "exit status 2", "toolCall": {"name": "run_command", "args": {"CommandLine": f"python3 {DIAG} audit --bogus"}}})
        self.assertEqual(_g({"hookEventName": "PreToolUse", "toolCall": {"name": "edit_file", "args": {"Path": str(cu_g)}}}).get("decision"), "deny")

    def test_ptxas_filters_clean_cuda_sm70_warp_collectives_but_catches_real_slowpath_noinline_and_spill(self) -> None:
        from gpu_diag_lib import ptxas_tool

        # 1) Live sm_80/sm_89 cubin: warp-uniform loop emitting ELF-labeled $__internal_*$__cuda_sm70_* + $__cuda_reduxsync_* (0 spills) MUST PASS
        cu_ok = self.td / "warp_collectives_ok.cu"
        cu_ok.write_text(
            load_fixture("hygiene/fallback_and_contracts/test_ptxas_filters_clean_cuda_sm70_warp_collecti.cu"),
            encoding="utf-8",
        )
        rep_ok = ptxas_tool.run_ptxas_matrix(cu_ok, archs=["sm_80", "sm_89"], use_fast_math=True)
        self.assertTrue(rep_ok["passed"], rep_ok)
        self.assertEqual(len(rep_ok["rows"]), 2, rep_ok)
        for row in rep_ok["rows"]:
            self.assertEqual(row["violations"], [], row)
            self.assertEqual(row["calls"], 0, row)
            self.assertEqual(row["slowpath_calls"], 0, row)
            self.assertGreater(row["exit_trampolines"], 0, row)

        # 2) Real IEEE fdiv slowpath (use_fast_math=False) MUST STILL FAIL OUTLINED_CALL
        cu_div = self.td / "ieee_fdiv_slowpath.cu"
        cu_div.write_text(
            "__global__ void k_fdiv(const float* a, const float* b, float* out) {\n"
            "    int i = threadIdx.x; out[i] = a[i] / b[i];\n"
            "}\n",
            encoding="utf-8",
        )
        rep_div = ptxas_tool.run_ptxas_matrix(cu_div, archs=["sm_89"], use_fast_math=False)
        self.assertFalse(rep_div["passed"], rep_div)
        k_div = rep_div["rows"][0]
        self.assertGreaterEqual(k_div["calls"], 1, k_div)
        self.assertGreaterEqual(k_div["slowpath_calls"], 1, k_div)
        self.assertTrue(any("slowpath" in d for d in k_div["call_details"]), k_div)

        # 3) Real user __noinline__ helper wrapping __syncwarp() MUST STILL FAIL OUTLINED_CALL
        cu_ni = self.td / "user_noinline_syncwarp.cu"
        cu_ni.write_text(
            "__device__ __noinline__ int user_wrap(int v) { __syncwarp(0xFFFFFFFFu); return __shfl_xor_sync(0xFFFFFFFFu, v, 1); }\n"
            "__global__ void k_ni(const int* x, int* out) { out[threadIdx.x] = user_wrap(x[threadIdx.x]); }\n",
            encoding="utf-8",
        )
        rep_ni = ptxas_tool.run_ptxas_matrix(cu_ni, archs=["sm_89"], use_fast_math=True)
        self.assertFalse(rep_ni["passed"], rep_ni)
        k_ni = rep_ni["rows"][0]
        self.assertGreaterEqual(k_ni["noinline_calls"], 1, k_ni)

        # 4) Spilling ELF-labeled __cuda_sm70_shflsync_bfly_p MUST STILL FAIL with SHFL_TRAMPOLINE_SPILL
        spill_sass = (
            load_fixture("hygiene/fallback_and_contracts/test_ptxas_filters_clean_cuda_sm70_warp_collecti_02.sass")
        )
        lf_spill = {"k_spill": [(0x100, 0x150, "$__internal_0_$__cuda_sm70_shflsync_bfly_p")]}
        sm_spill = ptxas_tool.inspect_cubin_sass_metrics(spill_sass, local_funcs_by_entry=lf_spill)["k_spill"]
        self.assertEqual(sm_spill["calls"], 1, sm_spill)
        self.assertEqual(sm_spill["shfl_trampoline_spills"], 1, sm_spill)
        self.assertTrue(any("SHFL_TRAMPOLINE_SPILL" in d for d in sm_spill["call_details"]), sm_spill)

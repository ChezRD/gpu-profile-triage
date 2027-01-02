"""Glue storm, exit codes, bitcast smuggling, SMEM byte-wide, and IMAD CFG tests."""
from __future__ import annotations

import json
import shutil
import subprocess
import unittest

from gpu_diag_lib.ptxas_tool import nvcc_arch_flags

from ..fixtures import load_fixture
from ..helpers import run_diag


class AuditWarningsAndSmemMixin:
    def test_52_tiny_grid_glue_storm_impact_show_and_mangled_audit_demangle(self) -> None:
        # Regression (session 1418706c steps 3418-3475):
        # 1) NSYS_TINY_GRID_GLUE_STORM must carry real impact_ms (4.91 ms, not 0.0) and top_kernels evidence in manifest.
        # 2) Audit MUFU/IMAD entries lacking `display_name` (mangled _Z...) must be demangled in build_manifest() so they
        #    cross-reference nsys hot kernels (hot_match_count >= 1, impact_ms > 0) and never emit raw `_Z...` in titles.
        # 3) `show` must render nsys `capture` metadata, `tiny_grid_glue_storm` top kernels, `alloc_free_apis`, and
        #    support `--kernel <re>` on `audit` and `ptxas_matrix` JSONs.
        nsys_j = self.td / "goal_nsys.json"
        nsys_j.write_text(json.dumps({
            "kind": "nsys",
            "source": "goal.sqlite",
            "gpu": {"name": "RTX 4060 Ti", "sm_count": 34, "bw_gb_s": 288.0, "vram_gb": 16.0},
            "capture": {
                "clocks_mhz": 2535,
                "best_of": 3,
                "selected_run": 2,
                "run_scores_ms": [100.2, 99.8, 100.1],
                "median_ms": 100.1,
                "robust_cv_pct": 0.16,
                "bimodal_detected": False,
            },
            "summary": {
                "window_ms": 100.1,
                "gpu_busy_ms": 86.0,
                "gpu_idle_ms": 14.1,
                "gpu_idle_pct": 14.1,
                "total_kernel_launches": 2000,
                "distinct_kernels": 12,
                "h2d_calls": 0,
                "d2h_calls": 1,
                "d2d_calls": 0,
                "pageable_memcpy_calls": 0,
                "alloc_free_api_calls": 1,
            },
            "gpu_autonomy": {"autonomous_pass": False, "violations": ["ALLOC_FREE_IN_WINDOW(1)"]},
            "warnings": [
                "ALLOC_IN_HOT_WINDOW: 1 cudaMalloc/cudaFree calls inside profiled window (causes implicit sync & fragmentation).",
                "TINY_GRID_GLUE_STORM: 1463 tiny-grid launches (<=128 CTAs, <15us each, total 4.91 ms). Fuse row-local glue onto the producer's grid or capture inside a CUDA Graph.",
            ],
            "tiny_grid_glue_storm": {
                "launch_count": 1463,
                "total_ms": 4.91,
                "pct_window": 4.9,
                "top_kernels": [
                    {"short_name": "k_rmsnorm_hadamard_q8<0,0,1>", "calls": 243, "avg_us": 4.14, "grid_max": 32, "total_ms": 1.006},
                    {"short_name": "k_lstate_conv1d_silu_par_i8", "calls": 144, "avg_us": 3.08, "grid_max": 64, "total_ms": 0.443},
                ],
            },
            "alloc_free_apis": {"cudaFreeHost_v3020": {"calls": 1, "total_ms": 2.85}},
            "kernels": [
                {
                    "short_name": "k_flash_attn_imma_l2i8_t<(int)24>",
                    "total_ms": 18.4,
                    "pct_kernel_time": 21.4,
                    "calls": 16,
                    "avg_us": 1150.0,
                    "grid_max": 64,
                    "block_threads": 128,
                    "regs": 80,
                    "flags": [],
                },
                {
                    "short_name": "k_rmsnorm_hadamard_q8<0,0,1>",
                    "total_ms": 1.006,
                    "pct_kernel_time": 1.17,
                    "calls": 243,
                    "avg_us": 4.14,
                    "grid_max": 32,
                    "block_threads": 128,
                    "regs": 32,
                    "flags": [],
                },
            ],
            "idle_gap_chains": [],
            "memcpy_summary": [],
            "runtime_sync_apis": [],
        }), encoding="utf-8")

        # Audit JSON WITHOUT display_name (raw mangled _Z... symbols only!)
        audit_j = self.td / "mangled_audit.json"
        audit_j.write_text(json.dumps({
            "kind": "audit",
            "binary": "/tmp/fake_bin",
            "pure_int_gate_passed": True,
            "binary_spills": [],
            "source_ban_hits": [],
            "fp_materialization_errors": [],
            "source_fp_buffers": [],
            "dead_global_kernels": [],
            "host_polling_loops": [],
            "imad_wide_hi_warnings": [
                {
                    "symbol": "_Z24k_flash_attn_imma_l2i8_tILi24EEvPi",
                    "imad_wide_hi_ops": 55,
                    "imad_wide_hi_cycles": 220.0,
                    "ffma_ops": 120,
                    "imad_wide_hi_share_pct": 11.2,
                }
            ],
            "mufu_offload_warnings": [
                {
                    "symbol": "_Z24k_flash_attn_imma_l2i8_tILi24EEvPi",
                    "mufu_ops": 146,
                    "mufu_cycles": 1168.0,
                    "mufu_share_pct": 24.5,
                    "mufu_breakdown": {"EX2": 18, "TANH": 128},
                    "scalar_f2i_i2f_ops": 152,
                    "advice": "MUFU.EX2 -> Cody-Waite",
                },
                {
                    "symbol": "_Z12k_other_coldPv",
                    "mufu_ops": 12,
                    "mufu_cycles": 96.0,
                    "mufu_share_pct": 6.0,
                    "mufu_breakdown": {"RCP": 12},
                    "scalar_f2i_i2f_ops": 0,
                    "advice": "MUFU.RCP -> NR",
                },
            ],
            "summary": {"pure_int_gate_passed": True, "binary_kernel_count": 2, "binary_spill_count": 0},
        }), encoding="utf-8")

        mf_j = self.td / "mf_52.json"
        r_mf = run_diag("manifest", "--nsys", str(nsys_j), "--audit", str(audit_j), "--out", str(mf_j))
        self.assertEqual(r_mf.returncode, 0, r_mf.stdout + r_mf.stderr)
        mf = json.loads(mf_j.read_text(encoding="utf-8"))
        by_cat = {f["category"]: f for f in mf["findings"]}

        # 1) TINY_GRID_GLUE_STORM has real 4.91 ms impact and top_kernels evidence
        self.assertIn("NSYS_TINY_GRID_GLUE_STORM", by_cat)
        tg = by_cat["NSYS_TINY_GRID_GLUE_STORM"]
        self.assertAlmostEqual(tg["impact_ms"], 4.91, places=2)
        self.assertTrue(tg["evidence"].get("top_kernels"), f"Missing top_kernels in evidence: {tg['evidence']}")

        # 2) Mangled audit symbols demangled + matched against nsys hot kernel!
        mufu = by_cat["AUDIT_SFU_MUFU_OFFLOAD"]
        self.assertNotIn("_Z24", mufu["title"], f"Mangled symbol leaked into title: {mufu['title']}")
        self.assertIn("k_flash_attn_imma_l2i8_t", mufu["title"])
        self.assertGreaterEqual(mufu["evidence"]["hot_match_count"], 1, f"Hot match failed: {mufu['evidence']}")
        self.assertAlmostEqual(mufu["impact_ms"], 18.4, places=1)

        imad = by_cat["AUDIT_IMAD_WIDE_HI"]
        self.assertNotIn("_Z24", imad["title"])
        self.assertGreaterEqual(imad["evidence"]["hot_match_count"], 1)

        # 3) `show <nsys.json>` renders Capture, Tiny-Grid Glue Storm top kernels, and Alloc/Free APIs
        r_sh_ns = run_diag("show", str(nsys_j))
        self.assertIn("2535", r_sh_ns.stdout)
        self.assertIn("best_of=3", r_sh_ns.stdout)
        self.assertIn("k_rmsnorm_hadamard_q8", r_sh_ns.stdout)
        self.assertIn("cudaFreeHost_v3020", r_sh_ns.stdout)

        # 4) `show <audit.json> --kernel flash_attn` filters out cold kernel
        r_sh_au = run_diag("show", str(audit_j), "--kernel", "flash_attn")
        self.assertIn("k_flash_attn_imma_l2i8_t", r_sh_au.stdout)
        self.assertNotIn("k_other_cold", r_sh_au.stdout)

        # 5) `show <ptxas.json> --kernel bmma` filters ptxas_matrix rows
        ptx_j = self.td / "ptx_52.json"
        ptx_j.write_text(json.dumps({
            "kind": "ptxas_matrix",
            "source": "fake.cu",
            "passed": True,
            "row_count": 2,
            "failures": [],
            "rows": [
                {"arch": "sm_89", "kernel": "k_bmma_score", "regs": 64, "stack_bytes": 0, "spill_stores": 0, "spill_loads": 0, "stl": 0, "ldl": 0, "static_smem_bytes": 0, "barriers": 1, "ctas_per_sm": 4, "occupancy_pct": 50.0, "violations": []},
                {"arch": "sm_89", "kernel": "k_other_gemv", "regs": 48, "stack_bytes": 0, "spill_stores": 0, "spill_loads": 0, "stl": 0, "ldl": 0, "static_smem_bytes": 0, "barriers": 1, "ctas_per_sm": 6, "occupancy_pct": 75.0, "violations": []},
            ],
        }), encoding="utf-8")
        r_sh_px = run_diag("show", str(ptx_j), "--kernel", "bmma")
        self.assertIn("k_bmma_score", r_sh_px.stdout)
        self.assertNotIn("k_other_gemv", r_sh_px.stdout)

    def test_60_audit_exits_2_on_warnings_and_0_with_allow_warnings(self) -> None:
        # Contract (user requirement + SKILL.md Step 1d):
        # `gpu_diag.py audit` MUST use distinct exit codes so agents cannot silently ignore SASS warnings:
        # - exit 0: clean (0 hard errors and 0 IMAD/MUFU warnings) OR `--allow-warnings` with 0 hard errors.
        # - exit 1: hard Pure-INT / spill / ban failure under `--strict-int` (takes precedence over exit 2!).
        # - exit 2: 0 hard failures, but IMAD.WIDE/HI or SFU/MUFU warnings > 0 (JSON still written via --out).
        if not shutil.which("nvcc") or not shutil.which("cuobjdump"):
            self.skipTest("nvcc/cuobjdump unavailable")

        # 1) Clean binary -> exit 0
        cu_clean = self.td / "aud_clean.cu"
        cu_clean.write_text(
            "__global__ void k_add(const int* __restrict__ a, int* __restrict__ b) {\n"
            "    int i = threadIdx.x;\n"
            "    b[i] = a[i] + 1;\n"
            "}\n"
            "int main() { return 0; }\n",
            encoding="utf-8",
        )
        exe_clean = self.td / "aud_clean"
        subprocess.run(["nvcc", "-O3", *nvcc_arch_flags("sm_89"), str(cu_clean), "-o", str(exe_clean)], capture_output=True, text=True, check=True)
        r_clean = run_diag("audit", "--binary", str(exe_clean), "--strict-int", check=False)
        self.assertEqual(r_clean.returncode, 0, r_clean.stdout + r_clean.stderr)

        # 2) Binary with MUFU/VQ_MUFU warning only (0 hard errors) -> exit 2 (both with and without --strict-int)
        cu_warn = self.td / "aud_mufu_warn.cu"
        cu_warn.write_text(
            load_fixture("audit/warnings_and_smem/test_60_audit_exits_2_on_warnings_and_0_with_all.cu"),
            encoding="utf-8",
        )
        exe_warn = self.td / "aud_mufu_warn"
        subprocess.run(["nvcc", "-O3", *nvcc_arch_flags("sm_89"), str(cu_warn), "-o", str(exe_warn)], capture_output=True, text=True, check=True)

        out_w = self.td / "aud_warn.json"
        r_w = run_diag("audit", "--binary", str(exe_warn), "--strict-int", "--out", str(out_w), check=False)
        self.assertEqual(r_w.returncode, 2, f"Expected exit 2 on SASS MUFU warning, got {r_w.returncode}\n{r_w.stdout}\n{r_w.stderr}")
        self.assertIn("EXIT 2 [AUDIT_WARNINGS]", r_w.stdout)
        dw = json.loads(out_w.read_text(encoding="utf-8"))
        self.assertTrue(dw["pure_int_gate_passed"])
        self.assertGreaterEqual(dw["summary"]["mufu_offload_warning_count"], 1)
        self.assertGreaterEqual(dw["summary"]["warning_count"], 1)

        # 3) Explicit `--allow-warnings` -> exit 0 (still prints WARN)
        r_alw = run_diag("audit", "--binary", str(exe_warn), "--strict-int", "--allow-warnings", check=False)
        self.assertEqual(r_alw.returncode, 0, f"Expected exit 0 with --allow-warnings, got {r_alw.returncode}\n{r_alw.stdout}\n{r_alw.stderr}")
        self.assertIn("WARN [SASS_SFU_MUFU_OFFLOAD]", r_alw.stdout)

        # 4) Hard Pure-INT error + SASS warning under `--strict-int` -> exit 1 MUST take precedence over exit 2!
        bad_src = self.td / "bad_fp.cu"
        bad_src.write_text(
            "#include <cuda_fp16.h>\n"
            "void launch(half* out, int n) { cudaMalloc(&out, n * sizeof(half)); }\n",
            encoding="utf-8",
        )
        r_hard = run_diag("audit", "--binary", str(exe_warn), "--src-dir", str(bad_src), "--strict-int", check=False)
        self.assertEqual(r_hard.returncode, 1, f"Hard error must return exit 1 (not 2), got {r_hard.returncode}\n{r_hard.stdout}")

    def test_68_fp_bitcast_smuggling_honest_fp32_boundary_and_smem_bank_conflict_gates(self) -> None:
        # Contract (silicon-verified on sm_89):
        # 1) `FP_BITCAST_STORAGE_SMUGGLING`: smuggling raw float bits into `int32_t*` / `__shared__ int32_t[]`
        #    (`out_bits[i] = __float_as_int(...)`, `sm_red[k] = __float_as_int(...)`, `int32_t* x_f32bits`)
        #    MUST fail closed (exit 1) in `audit --strict-int` and `hygiene --strict`, while legitimate
        #    in-register bit-tricks (`>> 23`, `0x7EF311C2u - __float_as_uint`, magic-bias `- 0x4B400000u`) PASS.
        # 2) Honest small 1D FP32 partials/atomics (`d_part_ml`, `d_lse`, `d_loss`, `d_atomic_acc`) and
        #    verified `// FP32_BOUNDARY(reason=..., proof=<numeric >=20 chars>)` on global `float*` PASS
        #    (while `FP32_BOUNDARY` on `half*` or with bogus/non-numeric proof MUST fail closed).
        # 3) Static SMEM bank-conflict detector (`SMEM_BANK_CONFLICT_UNSWIZZLED`): unswizzled 2D pow2-128B
        #    `__shared__` tiles column-indexed by `tid`/`lane` fail closed, while `+4B`/`+16B` padded,
        #    XOR-swizzled (`^`), and warp-uniform (`sm[warp][lane]`) tiles PASS.
        # 4) Binary SASS `LDS.S8`/`LDS.U8`/`STS.U8` detector (`smem_byte_wide_warning_count`, exit 2).

        # --- (1) Bitcast smuggling vs legitimate register bit-tricks ---
        smug_cu = self.td / "bitcast_smuggle.cu"
        smug_cu.write_text(
            load_fixture("audit/warnings_and_smem/test_68_fp_bitcast_smuggling_honest_fp32_boundar.cu"),
            encoding="utf-8",
        )
        out_smug = self.td / "aud_smug.json"
        r_smug = run_diag("audit", "--src-dir", str(smug_cu), "--strict-int", "--out", str(out_smug), check=False)
        self.assertEqual(r_smug.returncode, 1, f"Expected FP_BITCAST_STORAGE_SMUGGLING fail:\n{r_smug.stdout}")
        d_smug = json.loads(out_smug.read_text(encoding="utf-8"))
        codes_smug = {e["error_code"] for e in d_smug["fp_materialization_errors"]}
        self.assertIn("FP_BITCAST_STORAGE_SMUGGLING", codes_smug, d_smug["fp_materialization_errors"])
        r_hyg_smug = run_diag("hygiene", str(smug_cu), "--strict", "--no-dup-check", check=False)
        self.assertEqual(r_hyg_smug.returncode, 1, f"hygiene --strict must also catch smuggling:\n{r_hyg_smug.stdout}")
        self.assertIn("FP_BITCAST_STORAGE_SMUGGLING", r_hyg_smug.stdout)

        # Legitimate in-register bit-tricks + honest 1D partials + verified FP32_BOUNDARY MUST PASS
        honest_cu = self.td / "honest_fp32.cu"
        honest_cu.write_text(
            load_fixture("audit/warnings_and_smem/test_68_fp_bitcast_smuggling_honest_fp32_boundar_02.cu"),
            encoding="utf-8",
        )
        out_hon = self.td / "aud_honest.json"
        r_hon = run_diag("audit", "--src-dir", str(honest_cu), "--strict-int", "--out", str(out_hon), check=False)
        self.assertEqual(r_hon.returncode, 0, f"Honest FP32 partials + FP32_BOUNDARY + reg bit-tricks must PASS:\n{r_hon.stdout}")
        d_hon = json.loads(out_hon.read_text(encoding="utf-8"))
        self.assertEqual(d_hon["summary"]["fp_materialization_error_count"], 0)
        self.assertEqual(d_hon["summary"]["fp32_boundary_count"], 1)

        # Anti-gaming: FP32_BOUNDARY on half* or with bogus proof MUST fail closed
        bad_bnd = self.td / "bad_fp32_bnd.cu"
        bad_bnd.write_text(
            "// FP32_BOUNDARY(reason=residual_fp32, proof=FP32 4B equals int32 Q16 4B with 0% BW loss)\n"
            "__global__ void k_bad_half(half* d_residual) { d_residual[0] = __float2half(1.0f); }\n"
            "void l_bad(half* r) { k_bad_half<<<1, 32>>>(r); }\n",
            encoding="utf-8",
        )
        r_bb = run_diag("audit", "--src-dir", str(bad_bnd), "--strict-int", check=False)
        self.assertEqual(r_bb.returncode, 1, f"FP32_BOUNDARY on half* must FAIL:\n{r_bb.stdout}")

        # --- (3) SMEM bank-conflict check delegated to patched Faial (zero-regex; regex scanner retired after sm_89 NCU falsification) ---
        bc_bad = self.td / "smem_bc_bad.cu"
        bc_bad.write_text(
            load_fixture("audit/warnings_and_smem/test_68_fp_bitcast_smuggling_honest_fp32_boundar_03.cu"),
            encoding="utf-8",
        )
        bc_ok = self.td / "smem_bc_ok.cu"
        bc_ok.write_text(
            load_fixture("audit/warnings_and_smem/test_68_fp_bitcast_smuggling_honest_fp32_boundar_04.cu"),
            encoding="utf-8",
        )
        # Also verify AST edge-case fixes: constexpr float* (mutable pointee), sizeof(char[64]),
        # struct-returning fn params, u8R raw string, local tmp bitcast + *p = + & 0xFFFFFFFFu bypasses.
        edge_cu = self.td / "ast_edges.cu"
        edge_cu.write_text(
            load_fixture("audit/warnings_and_smem/test_68_fp_bitcast_smuggling_honest_fp32_boundar_05.cu"),
            encoding="utf-8",
        )
        edge_j = self.td / "au_edges.json"
        r_edge = run_diag("audit", "--src-dir", str(edge_cu), "--strict-int", "--out", str(edge_j), check=False)
        self.assertEqual(r_edge.returncode, 1, r_edge.stdout)
        d_edge = json.loads(edge_j.read_text(encoding="utf-8"))
        ebufs = {(e["error_code"], e["buffer"]) for e in d_edge["fp_materialization_errors"]}
        self.assertIn(("FP_MAT_GEMM_EPILOGUE", "d_out_val"), ebufs, ebufs)
        self.assertIn(("FP_MAT_INTERMEDIATE_GENERIC", "d_cexpr"), ebufs, ebufs)
        self.assertIn(("FP_BITCAST_STORAGE_SMUGGLING", "p[threadIdx.x]"), ebufs, ebufs)
        self.assertIn(("FP_BITCAST_STORAGE_SMUGGLING", "*p"), ebufs, ebufs)
        self.assertIn(("FP_BITCAST_STORAGE_SMUGGLING", "p[1]"), ebufs, ebufs)
        # No false positive on `out_bits` (1-bit sign mask name), `s_sz[sizeof(char[64])]` (64 < 256), or `u8R` string!
        self.assertFalse(any(b in ("out_bits", "d_fake", "s_sz[sizeof(char[64])]") for _, b in ebufs), ebufs)
        self.assertEqual(d_edge["summary"]["smem_fp_scratch_count"], 1)

    @unittest.skipUnless(shutil.which("nvcc") and shutil.which("cuobjdump"), "Requires nvcc + cuobjdump")
    def test_68b_audit_smem_byte_wide_lds8_live(self) -> None:
        """Live binary SASS LDS.S8/LDS.U8/STS.U8 byte-wide SMEM detector."""
        b8_cu = self.td / "smem_lds8_probe.cu"
        b8_cu.write_text(
            load_fixture("audit/warnings_and_smem/test_68b_audit_smem_byte_wide_lds8_live.cu"),
            encoding="utf-8",
        )
        b8_exe = self.td / "smem_lds8_probe"
        subprocess.run(["nvcc", "-O3", *nvcc_arch_flags("sm_89"), str(b8_cu), "-o", str(b8_exe)], capture_output=True, text=True, check=True)
        out_b8 = self.td / "aud_b8.json"
        r_b8 = run_diag("audit", "--binary", str(b8_exe), "--out", str(out_b8), check=False)
        self.assertEqual(r_b8.returncode, 2, f"Expected exit 2 warning on LDS.S8/STS.U8 binary:\n{r_b8.stdout}")
        d_b8 = json.loads(out_b8.read_text(encoding="utf-8"))
        self.assertGreaterEqual(d_b8["summary"]["smem_byte_wide_warning_count"], 1, d_b8["summary"])

    def test_69_audit_fp32_boundary_on_cudamalloc_and_isolated_cuh_dead_globals(self) -> None:
        # Contract:
        # 1) `// FP32_BOUNDARY(reason=..., proof=<numeric >=20 chars>)` MUST be honored on `cudaMalloc(..., sizeof(float))`
        #    (both preceding-line and inline), while still rejecting `sizeof(half)` / `sizeof(__half)` and bare/bogus tags.
        # 2) Auditing isolated `.cuh` header(s) without a `.cu` TU or directory MUST NOT falsely report `__global__`
        #    kernels defined in the header as `dead_global_kernel_count > 0`, whereas auditing a `.cu` or directory
        #    MUST still catch genuinely unlaunched `__global__` kernels.

        # (1) cudaMalloc sizeof(float) with valid FP32_BOUNDARY (preceding-line + inline) -> PASS
        bench_cu = self.td / "bench_quant_sm89.cu"
        bench_cu.write_text(
            load_fixture("audit/warnings_and_smem/test_69_audit_fp32_boundary_on_cudamalloc_and_is.cu"),
            encoding="utf-8",
        )
        out_m = self.td / "aud_malloc_ok.json"
        r_m = run_diag("audit", "--src-dir", str(bench_cu), "--strict-int", "--out", str(out_m), check=False)
        self.assertEqual(r_m.returncode, 0, f"Valid FP32_BOUNDARY on cudaMalloc sizeof(float) must PASS:\n{r_m.stdout}")
        dm = json.loads(out_m.read_text(encoding="utf-8"))
        self.assertEqual(dm["summary"]["fp_materialization_error_count"], 0)
        self.assertEqual(dm["summary"]["fp32_boundary_count"], 2)

        # Anti-gaming: FP32_BOUNDARY on cudaMalloc sizeof(half) and bare tag on sizeof(float) MUST FAIL CLOSED
        bad_m_half = self.td / "bench_bad_half.cu"
        bad_m_half.write_text(
            "void f(int n) {\n"
            "    half* d_tmp = nullptr;\n"
            "    // FP32_BOUNDARY(reason=host_boundary, proof=Reference half buffer 2B/elem 16384 elems)\n"
            "    cudaMalloc(&d_tmp, n * sizeof(half));\n"
            "}\n",
            encoding="utf-8",
        )
        self.assertEqual(run_diag("audit", "--src-dir", str(bad_m_half), "--strict-int", check=False).returncode, 1)

        bad_m_bare = self.td / "bench_bad_bare.cu"
        bad_m_bare.write_text(
            "void f(int n) {\n"
            "    float* d_tmp = nullptr;\n"
            "    // FP32_BOUNDARY\n"
            "    cudaMalloc(&d_tmp, n * sizeof(float));\n"
            "}\n",
            encoding="utf-8",
        )
        self.assertEqual(run_diag("audit", "--src-dir", str(bad_m_bare), "--strict-int", check=False).returncode, 1)

        # (2) Single isolated `.cuh` header with 5 `__global__` kernels (no sibling .cu) -> dead_global_kernel_count == 0
        iso_dir = self.td / "iso_hdr_only"
        iso_dir.mkdir()
        iso_cuh = iso_dir / "quant_gemm_u8.cuh"
        iso_cuh.write_text(
            "\n".join(
                f"__global__ void k_quant_v{i}(const uint8_t* w, int32_t* out) {{ out[threadIdx.x] = w[threadIdx.x] + {i}; }}"
                for i in range(5)
            ) + "\n",
            encoding="utf-8",
        )
        out_cuh = self.td / "aud_iso_cuh.json"
        r_cuh = run_diag("audit", "--src-dir", str(iso_cuh), "--strict-int", "--out", str(out_cuh), check=False)
        self.assertEqual(r_cuh.returncode, 0, f"Isolated .cuh header audit must PASS:\n{r_cuh.stdout}")
        dcuh = json.loads(out_cuh.read_text(encoding="utf-8"))
        self.assertEqual(dcuh["summary"]["dead_global_kernel_count"], 0, dcuh["dead_global_kernels"])

        # Sibling `.cu` in same dir launching 4 of 5 kernels is auto-discovered -> catches ONLY the 1 genuinely dead kernel!
        caller_cu = iso_dir / "bench_quant_caller.cu"
        caller_cu.write_text(
            load_fixture("audit/warnings_and_smem/test_69_audit_fp32_boundary_on_cudamalloc_and_is_02.cu"),
            encoding="utf-8",
        )
        out_pair = self.td / "aud_pair.json"
        run_diag("audit", "--src-dir", str(iso_cuh), "--strict-int", "--out", str(out_pair))
        dpair = json.loads(out_pair.read_text(encoding="utf-8"))
        self.assertEqual(dpair["summary"]["dead_global_kernel_count"], 1)
        self.assertEqual(dpair["dead_global_kernels"][0]["kernel"], "k_quant_v4")

    # 71. sass-verify `imma_s8` and `imma_u8` on live sm_89 S8.S8 / U8.S8 / S8.U8 / U8.U8 / U8.U8.SAT / HMMA kernels
    def test_71_sass_verify_imma_u8_mixed_and_satfinite(self) -> None:
        if not shutil.which("nvcc"):
            self.skipTest("nvcc not available")
        cu = self.td / "imma_sign_probes.cu"
        cu.write_text(
            load_fixture("audit/warnings_and_smem/test_71_sass_verify_imma_u8_mixed_and_satfinite.cu"),
            encoding="utf-8",
        )
        cubin = self.td / "imma_sign_probes.cubin"
        subprocess.run(["nvcc", "-O3", *nvcc_arch_flags("sm_89"), "-cubin", str(cu), "-o", str(cubin)], capture_output=True, text=True, check=True)

        # imma_s8 accepts all 5 INT8 variants (S8.S8, U8.S8, S8.U8, U8.U8, U8.U8.SAT)
        for kn in ("k_imma_s8s8", "k_imma_u8s8", "k_imma_s8u8", "k_imma_u8u8", "k_imma_u8u8_sat"):
            r = run_diag("sass-verify", str(cubin), "--kernel", kn, "--expect", "imma_s8", check=False)
            self.assertEqual(r.returncode, 0, f"imma_s8 failed on {kn}:\n{r.stdout}")

        # imma_u8 accepts U8.S8, S8.U8, U8.U8, U8.U8.SAT
        for kn in ("k_imma_u8s8", "k_imma_s8u8", "k_imma_u8u8", "k_imma_u8u8_sat"):
            r = run_diag("sass-verify", str(cubin), "--kernel", kn, "--expect", "imma_u8", check=False)
            self.assertEqual(r.returncode, 0, f"imma_u8 failed on {kn}:\n{r.stdout}")

        # Negative checks: imma_u8 rejects pure S8.S8; both reject HMMA
        r_s8_only = run_diag("sass-verify", str(cubin), "--kernel", "k_imma_s8s8", "--expect", "imma_u8", check=False)
        self.assertEqual(r_s8_only.returncode, 1, f"imma_u8 must fail on pure S8.S8:\n{r_s8_only.stdout}")
        for sig in ("imma_s8", "imma_u8"):
            r_bad = run_diag("sass-verify", str(cubin), "--kernel", "k_hmma_bad", "--expect", sig, check=False)
            self.assertEqual(r_bad.returncode, 1, f"{sig} must fail on HMMA:\n{r_bad.stdout}")

    # 75. Audit show + manifest demangle binary_spills, sass_pipe_audit, and smem_byte_wide_warnings; ptxas error snippet surfaces real error
    def test_75_audit_demangles_spills_pipe_breakdown_and_ptxas_compile_err(self) -> None:
        from gpu_diag_lib.ptxas_tool import _extract_compile_error_snippet

        mangled_a = "_ZN10trellis_dp17trellis_dp_fwd_2bILi512EEEvPKfPKiS4_iiiiiiNS_11TrellisArgsEPjPtPiPfPy"
        mangled_b = "_Z8pm_closePKfPKiPKjPKtS0_i9CloseArgs5VArgsPjPtPiPlSB_"
        audit_j = self.td / "audit_mangled_75.json"
        audit_j.write_text(json.dumps({
            "kind": "audit",
            "binary": "/tmp/fake.so",
            "pure_int_gate_passed": False,
            "binary_spills": [
                {"symbol": mangled_a, "reg": 64, "stack": 16, "local": 0},
                {"symbol": mangled_b, "reg": 64, "stack": 200, "local": 0},
            ],
            "sass_pipe_audit": [
                {"symbol": mangled_a, "est_pipe_cycles": 44227.0, "ffma_ops": 983, "int32_ops": 20600, "imad_wide_hi_ops": 243, "imad_wide_hi_share_pct": 2.2, "conv_ops": 92, "mufu_ops": 8, "tc_int_ops": 0, "bar_sync_ops": 90},
                {"symbol": mangled_b, "est_pipe_cycles": 6331.0, "ffma_ops": 105, "int32_ops": 2909, "imad_wide_hi_ops": 61, "imad_wide_hi_share_pct": 3.9, "conv_ops": 19, "mufu_ops": 3, "tc_int_ops": 0, "bar_sync_ops": 29},
            ],
            "smem_byte_wide_warnings": [
                {"symbol": mangled_b, "lds_byte_ops": 4, "sts_byte_ops": 0},
            ],
            "imad_wide_hi_warnings": [],
            "mufu_offload_warnings": [],
            "source_ban_hits": [],
            "fp_materialization_errors": [],
            "source_fp_buffers": [],
            "dead_global_kernels": [],
            "host_polling_loops": [],
            "summary": {"pure_int_gate_passed": False, "binary_kernel_count": 2, "binary_spill_count": 2},
        }), encoding="utf-8")

        r_sh = run_diag("show", str(audit_j), "--full")
        self.assertEqual(r_sh.returncode, 0, r_sh.stdout + r_sh.stderr)
        self.assertNotIn("_ZN10trellis_dp", r_sh.stdout, r_sh.stdout)
        self.assertNotIn("_Z8pm_close", r_sh.stdout, r_sh.stdout)
        self.assertIn("trellis_dp::trellis_dp_fwd_2b<512> | REG=64 STACK=16B", r_sh.stdout)
        self.assertIn("pm_close | REG=64 STACK=200B", r_sh.stdout)
        self.assertIn("trellis_dp::trellis_dp_fwd_2b<512> | est_cyc=44227", r_sh.stdout)
        self.assertIn("pm_close | est_cyc=6331", r_sh.stdout)
        self.assertIn("pm_close | LDS.8=4 STS.8=0", r_sh.stdout)

        # Kernel filter also matches demangled name in spills & pipe breakdown
        r_flt = run_diag("show", str(audit_j), "--full", "--kernel", "pm_close")
        self.assertIn("pm_close | REG=64", r_flt.stdout)
        self.assertNotIn("trellis_dp_fwd_2b", r_flt.stdout)

        # Manifest AUDIT_SPILL title also uses demangled names
        mf_j = self.td / "mf_75.json"
        r_mf = run_diag("manifest", "--audit", str(audit_j), "--out", str(mf_j))
        self.assertEqual(r_mf.returncode, 0, r_mf.stdout + r_mf.stderr)
        mf = json.loads(mf_j.read_text(encoding="utf-8"))
        spill_titles = [f["title"] for f in mf["findings"] if f["category"] == "AUDIT_SPILL"]
        self.assertTrue(any("trellis_dp::trellis_dp_fwd_2b<512>" in t for t in spill_titles), spill_titles)
        self.assertTrue(any("pm_close" in t for t in spill_titles), spill_titles)
        self.assertFalse(any("_ZN10" in t or "_Z8" in t for t in spill_titles), spill_titles)

        # ptxas compile error snippet must surface the real fatal error, not trailing nvcc Remark boilerplate
        nvcc_stderr = (
            load_fixture("audit/warnings_and_smem/test_75_audit_demangles_spills_pipe_breakdown_an.cu")
        )
        snip = _extract_compile_error_snippet(nvcc_stderr, "")
        self.assertIn("torch/extension.h: No such file or directory", snip)
        self.assertNotIn("Remark: The warnings can be suppressed", snip)

        # Embedded Itanium _Z... symbols inside ptxas error snippets MUST be demangled cleanly
        ptxas_spill_err = (
            "ptxas error   : Local memory used for function '_ZN8moe_demo25k_moe_grouped_dp4a_blk128EPKaPKfPfiii', size of stack frame: 24 bytes\n"
            "ptxas error   : Registers are spilled to local memory in function '_ZN8moe_demo25k_moe_grouped_dp4a_blk128EPKaPKfPfiii', 20 bytes spill stores, 36 bytes spill loads\n"
        )
        snip_dm = _extract_compile_error_snippet(ptxas_spill_err, "")
        self.assertNotIn("_ZN8moe_demo", snip_dm, snip_dm)
        self.assertIn("moe_demo::k_moe_grouped_dp4a_blk128", snip_dm, snip_dm)
        self.assertIn("24 bytes", snip_dm)
        self.assertIn("20 bytes spill stores", snip_dm)

        # `show` on ptxas_matrix JSON with legacy mangled failure strings also demangles inline
        ptx_m_j = self.td / "ptxas_mangled_fail_75.json"
        ptx_m_j.write_text(json.dumps({
            "kind": "ptxas_matrix", "source": "demo.cu", "passed": False, "row_count": 1,
            "rows": [{
                "arch": "sm_80", "kernel": "_ZN8moe_demo25k_moe_grouped_dp4a_blk128EPKaPKfPfiii",
                "regs": 64, "stack_bytes": 24, "spill_stores": 20, "spill_loads": 36,
                "stl": 0, "ldl": 0, "static_smem_bytes": 0, "ctas_per_sm": 8, "occupancy_pct": 50.0,
                "violations": ["STACK(24B)", "COMPILE_FAILED(rc=255)"],
            }],
            "failures": ["sm_80 (host_nvcc): STACK(24B) | " + ptxas_spill_err.splitlines()[0]],
        }), encoding="utf-8")
        r_ptx_sh = run_diag("show", str(ptx_m_j))
        self.assertNotIn("_ZN8moe_demo", r_ptx_sh.stdout, r_ptx_sh.stdout)
        self.assertIn("moe_demo::k_moe_grouped_dp4a_blk128", r_ptx_sh.stdout, r_ptx_sh.stdout)

    # 80. audit --binary CFG-based SASS pointer-vs-arithmetic IMAD.WIDE/IMAD.X classification (0 false positives on 2D ptrs, 100% recall on int64/div3)
    @unittest.skipUnless(shutil.which("nvcc") and shutil.which("cuobjdump"), "Requires nvcc + cuobjdump")
    def test_80_audit_imad_wide_cfg_pointer_vs_arithmetic_classification(self) -> None:
        # 1) Pure 2D strided float2 pointer kernel (IMAD.WIDE + LEA/LEA.HI.X + loop pointer step) MUST pass with 0 IMAD_WIDE_HI warnings (exit 0)!
        cu_ptr = self.td / "imad_ptr_only_80.cu"
        cu_ptr.write_text(
            load_fixture("audit/warnings_and_smem/test_80_audit_imad_wide_cfg_pointer_vs_arithmeti.cu"),
            encoding="utf-8",
        )
        exe_ptr = self.td / "imad_ptr_only_80"
        subprocess.run(["nvcc", "-O3", *nvcc_arch_flags("sm_89"), str(cu_ptr), "-o", str(exe_ptr)], capture_output=True, text=True, check=True)
        out_ptr = self.td / "audit_ptr_only_80.json"
        r_ptr = run_diag("audit", "--binary", str(exe_ptr), "--out", str(out_ptr), check=False)
        self.assertEqual(r_ptr.returncode, 0, f"2D pointer IMAD.WIDE MUST NOT false-fire exit 2:\n{r_ptr.stdout}\n{r_ptr.stderr}")
        d_ptr = json.loads(out_ptr.read_text(encoding="utf-8"))
        self.assertEqual(d_ptr["summary"]["imad_wide_hi_warning_count"], 0, d_ptr["imad_wide_hi_warnings"])
        row_ptr = next(r for r in d_ptr["sass_pipe_audit"] if "k_ptr_only_2d_strided" in r["symbol"])
        self.assertEqual(row_ptr["imad_wide_hi_ops"], 0, row_ptr)
        self.assertGreaterEqual(row_ptr["imad_ptr_ops"], 3, row_ptr)

        # 2) Real scalar arithmetic IMAD.WIDE/HI (/3, /7, int64 acc) MUST STILL FAIL with EXIT 2!
        cu_ar = self.td / "imad_arith_80.cu"
        cu_ar.write_text(
            load_fixture("audit/warnings_and_smem/test_80_audit_imad_wide_cfg_pointer_vs_arithmeti_02.cu"),
            encoding="utf-8",
        )
        exe_ar = self.td / "imad_arith_80"
        subprocess.run(["nvcc", "-O3", *nvcc_arch_flags("sm_89"), str(cu_ar), "-o", str(exe_ar)], capture_output=True, text=True, check=True)
        out_ar = self.td / "audit_arith_80.json"
        r_ar = run_diag("audit", "--binary", str(exe_ar), "--out", str(out_ar), check=False)
        self.assertEqual(r_ar.returncode, 2, f"Real arithmetic IMAD.WIDE/HI MUST still return exit 2:\n{r_ar.stdout}\n{r_ar.stderr}")
        d_ar = json.loads(out_ar.read_text(encoding="utf-8"))
        self.assertGreaterEqual(d_ar["summary"]["imad_wide_hi_warning_count"], 1)
        row_ar = next(r for r in d_ar["sass_pipe_audit"] if "k_arith_div_and_i64" in r["symbol"])
        self.assertGreaterEqual(row_ar["imad_wide_hi_ops"], 12, row_ar)

    def test_84_tier3_sass_sync_spin_loop_and_cp_async_wait(self) -> None:
        """Tier 3 SASS checks in ptxas_tool catch L1_WIPE_IN_SPIN_LOOP and CP_ASYNC_MISSING_WAIT with 0 FP on valid pipelines."""
        from gpu_diag_lib import ptxas_tool

        sass = (
            load_fixture("audit/warnings_and_smem/test_84_tier3_sass_sync_spin_loop_and_cp_async_w.sass")
        )
        sm = ptxas_tool.inspect_cubin_sass_metrics(sass)
        self.assertEqual(sm["k_spin_l1_wipe"]["l1_wipe_spin_loop_count"], 1)
        self.assertEqual(sm["k_spin_relaxed_ok"]["l1_wipe_spin_loop_count"], 0)
        self.assertEqual(sm["k_cp_async_no_wait"]["ldgsts_unawaited_bar_count"], 1)
        self.assertEqual(sm["k_cp_async_missing_depbar_le"]["ldgsts_unawaited_bar_count"], 1)
        valid = sm["k_cp_async_valid_and_named_bars"]
        self.assertEqual(valid["ldgsts_unawaited_bar_count"], 0)
        self.assertEqual(valid["bar_sync_count"], 2)
        self.assertEqual(valid["bar_arv_count"], 1)
        self.assertEqual(valid["distinct_bar_ids"], [0, 1, 2])

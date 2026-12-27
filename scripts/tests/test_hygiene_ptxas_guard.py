"""Domain test module: HygienePtxasGuardTests."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import unittest
from pathlib import Path

from tests.helpers import (
    DIAG,
    GpuDiagTestCase,
    _docker_daemon_ok,
    _has_ptxas_backend,
    _jscpd_available,
    _nvcc_supports_arch,
    run_diag,
)


class HygienePtxasGuardTests(GpuDiagTestCase):
    def test_36_ptxas_bsync_convergence_jump_vs_real_outlined_call(self) -> None:
        # Contract: ptxas 13+ on sm_80/86/89 emits `@P CALL.REL.NOINC <addr>` jumping to `BSYNC` (convergence
        # jump without RET) or `EXIT` — NOT an outlined function call. Real outlined helpers (e.g. SHFL+RET)
        # MUST still be counted as `calls > 0` and fail `OUTLINED_CALL`.
        sys.path.insert(0, str(DIAG.parent))
        from gpu_diag_lib import ptxas_tool

        synthetic_sass = (
            "\tFunction : k_bsync_only\n"
            "\t/*2f70*/ @P0 CALL.REL.NOINC 0x2f90 ;\n"
            "\t/*2f80*/ BRA 0x2330 ;\n"
            "\t/*2f90*/ BSYNC B2 ;\n"
            "\t/*2fa0*/ ISETP.NE.AND P5, PT, R58, RZ, PT ;\n"
            "\t/*2fb0*/ EXIT ;\n"
            "\tFunction : k_loop_exit_jump_over_bra\n"
            "\t/*2820*/ @P0 CALL.REL.NOINC 0x2840 ;\n"
            "\t/*2830*/ BRA 0x2100 ;\n"
            "\t/*2840*/ S2R R2, SR_CTAID.X ;\n"
            "\t/*2850*/ LOP3.LUT R4, R0, 0x1f, RZ, 0xc0, !PT ;\n"
            "\t/*2860*/ EXIT ;\n"
            "\tFunction : k_real_outlined\n"
            "\t/*30b0*/ @P5 CALL.REL.NOINC 0x30d0 ;\n"
            "\t/*30c0*/ BRA 0x2cc0 ;\n"
            "\t/*30d0*/ BSYNC B2 ;\n"
            "\t/*30e0*/ ISETP.NE.AND P5, PT, R58, RZ, PT ;\n"
            "\t/*3100*/ CALL.REL.NOINC 0x36a0 ;\n"
            "\t/*3160*/ CALL.REL.NOINC 0x36a0 ;\n"
            "\t/*36a0*/ IMAD.SHL.U32 R25, R24, 0x2, RZ ;\n"
            "\t/*36b0*/ BSSY B0, 0x37f0 ;\n"
            "\t/*36c0*/ FFMA R100, R24, 1.84467440737095516160e+19, RZ ;\n"
            "\t/*36d0*/ RET.REL.NODEC R4 0x0 ;\n"
        )
        parsed = ptxas_tool.inspect_cubin_sass_metrics(synthetic_sass)

        self.assertEqual(parsed["k_bsync_only"]["calls"], 0, "BSYNC convergence jump must not be flagged as OUTLINED_CALL")
        self.assertEqual(parsed["k_bsync_only"]["exit_trampolines"], 1)
        self.assertEqual(parsed["k_loop_exit_jump_over_bra"]["calls"], 0, "Loop-exit jump-over-BRA (pc+32) must not be flagged as OUTLINED_CALL")
        self.assertEqual(parsed["k_loop_exit_jump_over_bra"]["exit_trampolines"], 1)
        self.assertEqual(parsed["k_real_outlined"]["calls"], 2, "Real outlined CALL->RET helper must still be counted")
        self.assertEqual(parsed["k_real_outlined"]["exit_trampolines"], 1)

    @unittest.skipUnless(_has_ptxas_backend("sm_89"), "Requires host nvcc+cuobjdump or Docker")
    def test_38_ptxas_tool_exhaustive_contracts_and_live_matrix(self) -> None:
        # Contract: ptxas_tool.py must have ZERO false positives on ptxas 13.4 structured jumps and
        # WARPSYNC+{SHFL,VOTE} micro-thunks, while ALWAYS catching real outlined calls (fdiv slowpath,
        # __noinline__ device calls, CALL.ABS), register spills (STL/LDL/STACK), and accurate SM caps.
        sys.path.insert(0, str(DIAG.parent))
        from gpu_diag_lib import ptxas_tool

        # 1. parse_ptxas_stderr contract (CUDA 12.4 + 13.4 fields)
        stderr_sample = (
            "ptxas info    : Compiling entry function '_Z5k_fooPf' for 'sm_89'\n"
            "ptxas info    : Function properties for _Z5k_fooPf\n"
            "    16 bytes stack frame, 8 bytes spill stores, 12 bytes spill loads\n"
            "ptxas info    : Used 64 registers, used 2 barriers, 4096 bytes smem, 384 bytes cmem[0], 16 bytes cumulative stack size\n"
            "ptxas warning : Stack size for entry function '_Z5k_fooPf' cannot be statically determined\n"
        )
        ents, warns = ptxas_tool.parse_ptxas_stderr(stderr_sample)
        self.assertEqual(len(ents), 1)
        self.assertEqual(ents[0]["regs"], 64)
        self.assertEqual(ents[0]["stack_bytes"], 16)
        self.assertEqual(ents[0]["cum_stack_bytes"], 16)
        self.assertEqual(ents[0]["spill_stores"], 8)
        self.assertEqual(ents[0]["spill_loads"], 12)
        self.assertEqual(ents[0]["barriers"], 2)
        self.assertEqual(ents[0]["static_smem_bytes"], 4096)
        self.assertEqual(ents[0]["cmem"]["cmem[0]"], 384)
        self.assertEqual(len(warns), 1)

        # 2. _estimate_occupancy contract (verified against cuda_occupancy.h:1032-1056 & live sm_89 silicon):
        #    sm_120a has 100 KiB (102400 B) max configurable SMEM (same as sm_86/sm_89); sm_90a/sm_100a have 228 KiB.
        ctas_120_110, _, _ = ptxas_tool._estimate_occupancy("sm_120a", 64, 110 * 1024, 128)
        self.assertEqual(ctas_120_110, 0, "sm_120a has 100 KiB SMEM; 110 KiB must not fit")
        ctas_120_96, _, _ = ptxas_tool._estimate_occupancy("sm_120a", 64, 96 * 1024, 128)
        self.assertEqual(ctas_120_96, 1, "sm_120a has 100 KiB SMEM; 96 KiB must fit 1 CTA/SM")
        ctas_90_110, _, _ = ptxas_tool._estimate_occupancy("sm_90a", 64, 110 * 1024, 128)
        self.assertEqual(ctas_90_110, 2, "sm_90a has 228 KiB SMEM; 110 KiB must fit 2 CTAs/SM")
        ctas_89, _, _ = ptxas_tool._estimate_occupancy("sm_89", 64, 110 * 1024, 128)
        self.assertEqual(ctas_89, 0, "sm_89 has 100 KiB SMEM; 110 KiB must not fit")
        #    4-subpartition register allocation + 128B SMEM alignment verified on live RTX 4060 Ti (sm_89)
        self.assertEqual(ptxas_tool._estimate_occupancy("sm_89", 48, 0, 64)[:2], (20, 40))
        self.assertEqual(ptxas_tool._estimate_occupancy("sm_89", 48, 0, 96)[:2], (13, 39))
        self.assertEqual(ptxas_tool._estimate_occupancy("sm_89", 72, 0, 160)[:2], (5, 25))
        self.assertEqual(ptxas_tool._estimate_occupancy("sm_89", 32, 33108, 128)[0], 2)
        self.assertEqual(ptxas_tool._estimate_occupancy("sm_89", 32, 0, 0)[0], 0)
        self.assertEqual(ptxas_tool._estimate_occupancy("sm_89", 32, 0, 2048)[0], 0)

        # 3. inspect_cubin_sass_metrics: ptxas 13.4 WARPSYNC+{SHFL,VOTE} micro-thunks vs real calls/spills
        sass_cases = (
            "\tFunction : k_warpsync_thunks\n"
            "\t/*1000*/ CALL.REL.NOINC 0x2000 ;\n"
            "\t/*1010*/ CALL.REL.NOINC 0x2100 ;\n"
            "\t/*1020*/ CALL.REL.NOINC 0x2200 ;\n"
            "\t/*1030*/ CALL.REL.NOINC 0x2300 ;\n"
            "\t/*2000*/ IMAD.MOV.U32 R9, RZ, RZ, 0x0 ;\n"
            "\t/*2010*/ WARPSYNC R15 ;\n"
            "\t/*2020*/ SHFL.BFLY PT, R11, R10, R11, R12 ;\n"
            "\t/*2030*/ RET.REL.NODEC R8 0x0 ;\n"
            "\t/*2100*/ ISETP.NE.U32.AND P0, PT, R4, RZ, PT ;\n"
            "\t/*2110*/ IMAD.MOV.U32 R5, RZ, RZ, 0x0 ;\n"
            "\t/*2120*/ WARPSYNC R7 ;\n"
            "\t/*2130*/ VOTE.ANY R6, PT, P0 ;\n"
            "\t/*2140*/ RET.REL.NODEC R4 0x0 ;\n"
            "\t/*2200*/ HFMA2.MMA R17, -RZ, RZ, 0, 0 ;\n"
            "\t/*2210*/ WARPSYNC R66 ;\n"
            "\t/*2220*/ SHFL.IDX PT, R61, R65, R0, R61 ;\n"
            "\t/*2230*/ RET.REL.NODEC R16 0x0 ;\n"
            "\t/*2300*/ IMAD.MOV.U32 R44, RZ, RZ, -0x1 ;\n"
            "\t/*2310*/ IMAD.MOV.U32 R7, RZ, RZ, 0x1f ;\n"
            "\t/*2320*/ WARPSYNC R44 ;\n"
            "\t/*2330*/ SHFL.BFLY PT, R24, R41, R24, R7 ;\n"
            "\t/*2340*/ S2R R44, SR_TID.X ;\n"
            "\t/*2350*/ IMAD.MOV.U32 R7, RZ, RZ, 0x0 ;\n"
            "\t/*2360*/ LOP3.LUT R44, R44, 0x8, RZ, 0xc0, !PT ;\n"
            "\t/*2370*/ RET.REL.NODEC R6 0x0 ;\n"
            "\tFunction : k_non_returning_epilogue_jump\n"
            "\t/*1000*/ @P0 CALL.REL.NOINC 0x1080 ;\n"
            "\t/*1010*/ BRA 0x0800 ;\n"
            "\t/*1080*/ BAR.SYNC 0x0 ;\n"
            "\t/*1090*/ STG.E [R2.64], R3 ;\n"
            "\t/*10a0*/ EXIT ;\n"
            "\tFunction : k_fdiv_and_abs_call_and_spills\n"
            "\t/*0100*/ STL [R1], R2 ;\n"
            "\t/*0110*/ LDL R3, [R1] ;\n"
            "\t/*0120*/ LDG.E.U8 R4, [R2.64] ;\n"
            "\t/*0130*/ LDS.U8 R5, [R6] ;\n"
            "\t/*0140*/ CALL.ABS.NOINC __nv_sinf ;\n"
            "\t/*0150*/ CALL.REL.NOINC 0x0500 ;\n"
            "\t/*0160*/ CALL.REL.NOINC 0x0600 ;\n"
            "\t/*0170*/ CALL.REL.NOINC 0x0700 ;\n"
            "\t/*0500*/ IMAD.SHL.U32 R25, R24, 0x2, RZ ;\n"
            "\t/*0510*/ BSSY B0, 0x0600 ;\n"
            "\t/*0520*/ FFMA R10, R24, 1.84467440737095516160e+19, RZ ;\n"
            "\t/*0530*/ RET.REL.NODEC R4 0x0 ;\n"
            "\t/*0600*/ HFMA2.MMA R17, R1, R2, 0, 0 ;\n"
            "\t/*0610*/ WARPSYNC R66 ;\n"
            "\t/*0620*/ SHFL.IDX PT, R61, R65, R0, R61 ;\n"
            "\t/*0630*/ RET.REL.NODEC R16 0x0 ;\n"
            "\t/*0700*/ WARPSYNC R44 ;\n"
            "\t/*0710*/ SHFL.BFLY PT, R24, R41, R24, R7 ;\n"
            "\t/*0720*/ S2R R44, SR_CLOCKLO ;\n"
            "\t/*0730*/ RET.REL.NODEC R6 0x0 ;\n"
        )
        sm = ptxas_tool.inspect_cubin_sass_metrics(sass_cases)
        self.assertEqual(sm["k_warpsync_thunks"]["calls"], 0, "WARPSYNC+{SHFL,VOTE} micro-thunks must not fail OUTLINED_CALL")
        self.assertEqual(sm["k_warpsync_thunks"]["exit_trampolines"], 4)
        self.assertEqual(sm["k_non_returning_epilogue_jump"]["calls"], 0, "Intra-function CALL.REL.NOINC with 0 RET is a non-returning jump")
        self.assertEqual(sm["k_non_returning_epilogue_jump"]["exit_trampolines"], 1)
        bad = sm["k_fdiv_and_abs_call_and_spills"]
        self.assertEqual(bad["calls"], 4, "CALL.ABS, fdiv slowpath, non-zero HFMA2.MMA, and non-TID S2R thunk must ALL be caught")
        self.assertEqual(bad["stl"], 1)
        self.assertEqual(bad["ldl"], 1)
        self.assertEqual(bad["ldg_u8"], 1)
        self.assertEqual(bad["lds_u8"], 1)

        # 4. Live CLI `ptxas-matrix` across sm_80,sm_89,sm_90a,sm_120a:
        # 4a. Clean kernel with warp shuffle + ballot + loop MUST PASS (0 false positives)
        cu_ok = self.td / "ptxas_clean.cu"
        cu_ok.write_text(
            "#include <cuda_runtime.h>\n"
            "__global__ void k_clean_warp(const float* __restrict__ in, float* __restrict__ out, int n) {\n"
            "    int i = blockIdx.x * blockDim.x + threadIdx.x;\n"
            "    float v = 0.0f;\n"
            "    for (int k = i; k < n; k += gridDim.x * blockDim.x) v += in[k];\n"
            "    for (int off = 16; off >= 1; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);\n"
            "    unsigned m = __ballot_sync(0xFFFFFFFFu, v > 0.0f);\n"
            "    if ((threadIdx.x & 31) == 0) out[blockIdx.x * 4 + (threadIdx.x >> 5)] = v + (float)__popc(m);\n"
            "}\n",
            encoding="utf-8",
        )
        ok_json = self.td / "ptxas_ok.json"
        matrix_archs = [a for a in ("sm_80", "sm_89", "sm_90a", "sm_120a") if _nvcc_supports_arch(a)]
        self.assertGreaterEqual(len(matrix_archs), 2, f"Expected >=2 supported archs, got {matrix_archs}")
        r_ok = run_diag("ptxas-matrix", str(cu_ok), "--archs", ",".join(matrix_archs), "--out", str(ok_json))
        self.assertEqual(r_ok.returncode, 0, r_ok.stdout + r_ok.stderr)
        ok_d = json.loads(ok_json.read_text(encoding="utf-8"))
        self.assertTrue(ok_d["passed"], f"Clean warp kernel failed ptxas-matrix: {ok_d['failures']}")
        self.assertEqual(ok_d["row_count"], len(matrix_archs))

        # 4b. Kernel with intentional local-memory spill MUST FAIL CLOSED (exit 1, STACK/SASS_SPILL)
        cu_spill = self.td / "ptxas_spill.cu"
        cu_spill.write_text(
            "#include <cuda_runtime.h>\n"
            "__global__ void k_spills(const float* __restrict__ in, float* __restrict__ out, int idx) {\n"
            "    volatile float buf[16];\n"
            "    for (int i = 0; i < 16; ++i) buf[i] = in[threadIdx.x + i];\n"
            "    out[threadIdx.x] = buf[idx & 15];\n"
            "}\n",
            encoding="utf-8",
        )
        r_sp = run_diag("ptxas-matrix", str(cu_spill), "--archs", "sm_89", check=False)
        self.assertEqual(r_sp.returncode, 1)
        self.assertTrue("STACK(" in r_sp.stdout or "SASS_SPILL(" in r_sp.stdout, r_sp.stdout)

        # 4c. Kernel with intentional __noinline__ device call MUST FAIL CLOSED (exit 1, OUTLINED_CALL)
        cu_call = self.td / "ptxas_call.cu"
        cu_call.write_text(
            "#include <cuda_runtime.h>\n"
            "__device__ __noinline__ float helper_heavy(float x) {\n"
            "    float y = x;\n"
            "    for (int i = 0; i < 8; ++i) y = __fmaf_rn(y, 1.01f, 0.1f);\n"
            "    return y;\n"
            "}\n"
            "__global__ void k_outlined(const float* __restrict__ in, float* __restrict__ out) {\n"
            "    out[threadIdx.x] = helper_heavy(in[threadIdx.x]);\n"
            "}\n",
            encoding="utf-8",
        )
        r_cl = run_diag("ptxas-matrix", str(cu_call), "--archs", "sm_89", check=False)
        self.assertEqual(r_cl.returncode, 1)
        self.assertIn("OUTLINED_CALL(", r_cl.stdout)

    def test_39_hygiene_jscpd_duplicate_gate(self) -> None:
        if not _jscpd_available():
            self.skipTest("jscpd not installed")
        # Contract: `gpu_diag.py hygiene --strict` MUST run jscpd across .cu/.cuh/.hpp/.cpp/.h
        # and fail closed (exit 1, CODE_DUPLICATION) when clones > --max-dup-clones (default 0).
        dup_fn = (
            "__device__ __forceinline__ float dup_helper(float x, float y) {\n"
            "    float a = __fmaf_rn(x, 1.5f, y);\n"
            "    float b = __fmaf_rn(a, 0.5f, 1.0f);\n"
            "    float c = __fmaf_rn(b, a, -y);\n"
            "    float d = __fmaf_rn(c, 2.0f, x);\n"
            "    float e = __fmaf_rn(d, b, c);\n"
            "    float f = __fmaf_rn(e, 0.25f, d);\n"
            "    return __fmaf_rn(f, a, e);\n"
            "}\n"
        )
        uniq_fn = (
            "__device__ __forceinline__ int uniq_helper(int p, int q) {\n"
            "    int r = (p ^ q) + 17;\n"
            "    return (r << 3) - (p & 7);\n"
            "}\n"
        )
        f1 = self.td / "mod_a.cuh"
        f2 = self.td / "mod_b.cuh"
        f3 = self.td / "mod_c.cuh"
        f1.write_text(dup_fn, encoding="utf-8")
        f2.write_text(dup_fn, encoding="utf-8")
        f3.write_text(uniq_fn, encoding="utf-8")

        # 1. Clean (0 clones) -> PASS
        out_ok = self.td / "hyg_ok.json"
        r_ok = run_diag("hygiene", str(f1), str(f3), "--strict", "--out", str(out_ok))
        self.assertEqual(r_ok.returncode, 0)
        d_ok = json.loads(out_ok.read_text(encoding="utf-8"))
        self.assertEqual(d_ok["summary"]["duplicate_clones"], 0)

        # 2. Exact clone across f1 and f2 -> FAIL CLOSED (exit 1, CODE_DUPLICATION)
        out_bad = self.td / "hyg_bad.json"
        r_bad = run_diag("hygiene", str(f1), str(f2), "--strict", "--out", str(out_bad), check=False)
        self.assertEqual(r_bad.returncode, 1, f"Expected hygiene --strict to fail on duplicate clone: {r_bad.stdout}")
        self.assertIn("CODE_DUPLICATION", r_bad.stdout)
        d_bad = json.loads(out_bad.read_text(encoding="utf-8"))
        self.assertFalse(d_bad["passed"])
        self.assertGreaterEqual(d_bad["summary"]["duplicate_clones"], 1)
        self.assertGreaterEqual(d_bad["summary"]["duplicate_lines"], 8)

        # 3. Boundary: --max-dup-clones 1 allows 1 clone; --no-dup-check skips clone gate
        r_allow = run_diag("hygiene", str(f1), str(f2), "--strict", "--max-dup-clones", "1")
        self.assertEqual(r_allow.returncode, 0)
        r_skip = run_diag("hygiene", str(f1), str(f2), "--strict", "--no-dup-check")
        self.assertEqual(r_skip.returncode, 0)

    def test_40_docker_tool_pool_session_reaper_and_env_check(self) -> None:
        # Contract: docker_tool deduplicates mount roots, rejects `:`/`,`, verifies path coverage,
        # parses GPU_TRIAGE_DOCKER_WARM_CONTAINERS maps, fails closed on missing custom image,
        # reports `toolchain` + `docker` in `env-check`, and `docker status`/`down` manage warm containers cleanly.
        sys.path.insert(0, str(DIAG.parent))
        from gpu_diag_lib.docker_tool import (
            compute_context_sha,
            dedup_mount_roots,
            format_bind_mount,
            paths_covered_by_roots,
            resolve_env_exec_container,
        )

        # 1. Pure mount dedup, forbidden char rejection, path coverage, and warm container env map
        sub_a = self.td / "ws" / "src"
        sub_b = self.td / "ws" / "include"
        outside = self.td / "other"
        sub_a.mkdir(parents=True)
        sub_b.mkdir(parents=True)
        outside.mkdir(parents=True)
        roots = dedup_mount_roots([sub_a, self.td / "ws", sub_b])
        self.assertEqual(roots, [(self.td / "ws").resolve()])
        self.assertTrue(paths_covered_by_roots([sub_a, sub_b], roots))
        self.assertFalse(paths_covered_by_roots([sub_a, outside], roots))
        with self.assertRaises(RuntimeError):
            format_bind_mount(Path("/tmp/bad:path"))
        with self.assertRaises(RuntimeError):
            format_bind_mount(Path("/tmp/bad,path"))

        self.assertEqual(resolve_env_exec_container("img:1", exec_env="cid-direct"), "cid-direct")
        self.assertEqual(
            resolve_env_exec_container("img:2", exec_env="", warm_env="img:1=cid1, img:2=cid2"),
            "cid2",
        )
        self.assertIsNone(resolve_env_exec_container("img:3", exec_env="", warm_env="img:1=cid1,img:2=cid2"))
        self.assertEqual(len(compute_context_sha("faial")), 16)
        self.assertEqual(len(compute_context_sha("cuda-legacy")), 16)
        self.assertEqual(len(compute_context_sha("cuda-modern")), 16)

        # 2. env-check includes toolchain + docker image status
        ec_res = run_diag("env-check")
        ec = json.loads(ec_res.stdout)
        self.assertIn("toolchain", ec)
        self.assertIn("docker", ec)
        self.assertIn("nvcc", ec["toolchain"])
        self.assertIn("docker", ec["toolchain"])

    @unittest.skipUnless(_docker_daemon_ok(), "Requires Docker daemon")
    def test_40b_docker_status_and_missing_tag_live(self) -> None:
        st_res = run_diag("docker", "status", "--json")
        st = json.loads(st_res.stdout)
        self.assertEqual(st["kind"], "docker_status")
        self.assertTrue(st["daemon_ready"])
        targets = {im["target"]: im for im in st["images"]}
        self.assertEqual(set(targets.keys()), {"faial", "cuda-legacy", "cuda-modern"})

        # Missing custom image fails closed (never overwrites user tag)
        cu = self.td / "k_min.cu"
        cu.write_text("__global__ void k_min(int* o){ o[threadIdx.x] = threadIdx.x; }\n", encoding="utf-8")
        bad = run_diag("faial", str(cu), "--image", "nonexistent-user-tag:0.0.0", "--no-auto-build", check=False)
        self.assertNotEqual(bad.returncode, 0)

    # 48. ptxas-matrix compact output must roll up per-arch (no 200+ row token flood) while --full prints every row
    def test_48_ptxas_matrix_compact_vs_full_output(self) -> None:
        archs = ["sm_80", "sm_86", "sm_89", "sm_90a", "sm_100a", "sm_120a"]
        rows = []
        for a in archs:
            for i in range(34):
                viol = ["SPILL(st=4B,ld=4B)"] if (a == "sm_120a" and i == 0) else []
                rows.append({
                    "arch": a,
                    "kernel": f"k_gemv_variant_{i}",
                    "regs": 40 + i,
                    "stack_bytes": 8 if viol else 0,
                    "spill_stores": 4 if viol else 0,
                    "spill_loads": 4 if viol else 0,
                    "stl": 0,
                    "ldl": 0,
                    "static_smem_bytes": 512 * (i % 5),
                    "barriers": 1,
                    "ctas_per_sm": 8,
                    "occupancy_pct": 50.0,
                    "violations": viol,
                })
        pm_json = self.td / "ptxas_204.json"
        pm_json.write_text(json.dumps({
            "kind": "ptxas_matrix",
            "source": "test_k0_gemv.cu",
            "passed": False,
            "row_count": len(rows),
            "rows": rows,
            "failures": ["sm_120a k_gemv_variant_0: SPILL(st=4B,ld=4B)"],
        }), encoding="utf-8")

        r_compact = run_diag("show", str(pm_json))
        compact_lines = [ln for ln in r_compact.stdout.splitlines() if ln.strip()]
        self.assertLessEqual(len(compact_lines), 15, f"Compact ptxas-matrix flooded stdout ({len(compact_lines)} lines):\n{r_compact.stdout[:600]}")
        self.assertIn("sm_80", r_compact.stdout)
        self.assertIn("sm_120a", r_compact.stdout)
        self.assertIn("k_gemv_variant_0", r_compact.stdout)
        self.assertIn("SPILL(st=4B,ld=4B)", r_compact.stdout)
        self.assertNotIn("k_gemv_variant_17", r_compact.stdout)

        r_full = run_diag("show", str(pm_json), "--all")
        full_lines = [ln for ln in r_full.stdout.splitlines() if ln.strip()]
        self.assertGreaterEqual(len(full_lines), 205)
        self.assertIn("k_gemv_variant_17", r_full.stdout)

    # 49. ptxas-matrix demangles template names via c++filt and filters ONLY ELF-proven cudaGraphSetConditional CALL.ABS
    def test_49_ptxas_demangle_and_cuda_graph_set_conditional_elf_filter(self) -> None:
        import sys as _sys
        _sys.path.insert(0, str(DIAG.parent))
        from gpu_diag_lib.ptxas_tool import inspect_cubin_sass_metrics

        fake_sass = """\
Function : _Z21k_graph_cond_approvedy
    /*0010*/                   MOV R9, 0x8 ;
    /*0020*/                   LDC.64 R10, c[0x4][R9] ;
    /*0030*/                   CALL.ABS.NOINC R10 ;
    /*0040*/                   EXIT ;
Function : _Z22k_other_c4_fn_rejectedv
    /*0010*/                   MOV R9, 0x10 ;
    /*0020*/                   LDC.64 R10, c[0x4][R9] ;
    /*0030*/                   CALL.ABS.NOINC R10 ;
    /*0040*/                   EXIT ;
Function : _Z21k_raw_indirect_call_fv
    /*0010*/                   CALL.ABS.NOINC R2 ;
    /*0020*/                   EXIT ;
"""
        m_with = inspect_cubin_sass_metrics(fake_sass, graph_cond_c4_offsets={0x8})
        self.assertEqual(m_with["_Z21k_graph_cond_approvedy"]["calls"], 0, m_with["_Z21k_graph_cond_approvedy"])
        self.assertEqual(m_with["_Z21k_graph_cond_approvedy"]["graph_cond_calls"], 1)
        self.assertEqual(m_with["_Z22k_other_c4_fn_rejectedv"]["calls"], 1, "Other c[0x4] offset must still fail closed!")
        self.assertEqual(m_with["_Z21k_raw_indirect_call_fv"]["calls"], 1, "Unproven CALL.ABS must still fail closed!")

        m_empty = inspect_cubin_sass_metrics(fake_sass, graph_cond_c4_offsets=set())
        self.assertEqual(m_empty["_Z21k_graph_cond_approvedy"]["calls"], 1, "Without ELF proof, CALL.ABS must fail closed!")

        if not _has_ptxas_backend("sm_89"):
            self.skipTest("Neither host nvcc+cuobjdump nor Docker available — live cubin cudaGraphSetConditional half not executed")

        # Live cubin test: cudaGraphSetConditional + templated kernel -> PASS with demangled names
        cu_gc = self.td / "graph_cond_and_tmpl.cu"
        cu_gc.write_text(
            """\
#include <cuda_runtime.h>
template <int N, bool Flag>
__global__ void k_tmpl_demo(int* out) {
    int t = threadIdx.x;
    if (t < N) out[t] = Flag ? (t + 1) : t;
}
__global__ void k_cond_update(cudaGraphConditionalHandle h, int* flag) {
    if (threadIdx.x == 0) {
        cudaGraphSetConditional(h, (*flag > 0) ? 1u : 0u);
    }
}
template __global__ void k_tmpl_demo<32, true>(int*);
""",
            encoding="utf-8",
        )
        gc_json = self.td / "ptxas_gc.json"
        r_gc = run_diag("ptxas-matrix", str(cu_gc), "--archs", "sm_89", "--out", str(gc_json), check=False)
        self.assertEqual(r_gc.returncode, 0, f"cudaGraphSetConditional kernel failed ptxas-matrix:\n{r_gc.stdout}\n{r_gc.stderr}")
        d_gc = json.loads(gc_json.read_text(encoding="utf-8"))
        self.assertTrue(d_gc["passed"], d_gc["failures"])
        cond_rows = [r for r in d_gc["rows"] if "k_cond_update" in r["kernel"]]
        tmpl_rows = [r for r in d_gc["rows"] if "k_tmpl_demo" in r["kernel"]]
        self.assertEqual(len(cond_rows), 1)
        self.assertEqual(cond_rows[0]["calls"], 0)
        self.assertGreaterEqual(cond_rows[0].get("graph_cond_calls", 0), 1)
        self.assertEqual(len(tmpl_rows), 1)
        if not shutil.which("c++filt"):
            self.skipTest("c++filt unavailable")
        self.assertIn("k_tmpl_demo<32, true>", tmpl_rows[0]["kernel"])
        self.assertTrue(str(tmpl_rows[0].get("kernel_mangled", "")).startswith("_Z"))

    def test_51_ptxas_hoisted_warpsync_shfl_thunk_and_call_details(self) -> None:
        # Regression (session 1418706c steps 3484-3535):
        # 1) ptxas 13.4 hoists WARPSYNC before CALL.REL.NOINC and outlines a 3-inst `IMAD.MOV + SHFL.BFLY + RET.REL.NODEC`
        #    warp-collective micro-thunk (observed in k_b2b_bmma_kv_score_pages). Must count as exit_trampoline, NOT OUTLINED_CALL.
        # 2) Real outlined math/memory calls and CALL.ABS must still fail with calls > 0 AND expose compact `call_details`
        #    so agents never have to run raw `cuobjdump -sass` to identify the callee.
        from gpu_diag_lib.ptxas_tool import inspect_cubin_sass_metrics

        sass = """
        Function : k_hoisted_shfl_thunk
        /*05e0*/ WARPSYNC 0xffffffff ;
        /*06b0*/ CALL.REL.NOINC 0xab0 ;
        /*0820*/ EXIT ;
        /*0ab0*/ IMAD.MOV.U32 R5, RZ, RZ, 0x0 ;
        /*0ac0*/ SHFL.BFLY PT, R6, R7, 0x10, 0x1f ;
        /*0ad0*/ RET.REL.NODEC R4 0x0 ;

        Function : k_real_outlined_and_abs
        /*0100*/ CALL.REL.NOINC 0x300 ;
        /*0110*/ CALL.ABS.NOINC R4 ;
        /*0120*/ EXIT ;
        /*0300*/ FADD R4, R4, R5 ;
        /*0310*/ MUFU.RCP R4, R4 ;
        /*0320*/ RET.REL.NODEC R6 0x0 ;

        Function : k_bra_conv_stub
        /*05e0*/ BRA.CONV ~URZ, 0x610 ;
        /*05f0*/ MOV R4, 0x610 ;
        /*0600*/ CALL.REL.NOINC 0x6f0 ;
        /*06e0*/ EXIT ;
        /*06f0*/ IMAD.MOV.U32 R5, RZ, RZ, 0x0 ;
        /*0700*/ RET.REL.NODEC R4 0x0 ;

        Function : k_bare_mov_ret_not_collective
        /*0100*/ CALL.REL.NOINC 0x200 ;
        /*0110*/ EXIT ;
        /*0200*/ IMAD.MOV.U32 R4, RZ, RZ, 0x1 ;
        /*0210*/ RET.REL.NODEC R6 0x0 ;
        """
        m = inspect_cubin_sass_metrics(sass)
        self.assertEqual(m["k_hoisted_shfl_thunk"]["calls"], 0, f"Hoisted SHFL thunk misclassified: {m['k_hoisted_shfl_thunk']}")
        self.assertEqual(m["k_hoisted_shfl_thunk"]["exit_trampolines"], 1)
        self.assertEqual(m["k_bra_conv_stub"]["calls"], 0, f"BRA.CONV stub misclassified: {m['k_bra_conv_stub']}")
        self.assertEqual(m["k_bra_conv_stub"]["exit_trampolines"], 1)

        self.assertEqual(m["k_real_outlined_and_abs"]["calls"], 2)
        details = m["k_real_outlined_and_abs"].get("call_details") or []
        self.assertEqual(len(details), 2, f"Expected 2 call_details entries, got: {details}")
        joined = " ".join(details)
        self.assertIn("0x300", joined)
        self.assertIn("FADD", joined)
        self.assertIn("CALL.ABS", joined)

        # Bare IMAD.MOV + RET (no WARPSYNC, no collective) must NOT be whitelisted
        self.assertEqual(m["k_bare_mov_ret_not_collective"]["calls"], 1)

    def test_57_ruff_static_analysis_gate_zero_errors(self) -> None:
        # Contract (agent-testing-practices): ALL skill Python files MUST pass `ruff check --select F,E9,B,W6`
        # with 0 errors (catches F821 NameError, B023 closure bugs, F401/F841, B905 zip without strict).
        ruff_bin = shutil.which("ruff")
        if not ruff_bin:
            self.skipTest("ruff binary unavailable")
        py_targets = [
            str(DIAG),
            str(DIAG.parent / "agy_triage_guard.py"),
            str(DIAG.parent / "test_gpu_diag.py"),
            str(DIAG.parent / "tests"),
            str(DIAG.parent / "gpu_diag_lib"),
        ]
        r_ruff = subprocess.run(
            [ruff_bin, "check", "--output-format", "concise", "--select", "F,E9,B,W6", *py_targets],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(r_ruff.returncode, 0, f"ruff static check failed:\n{r_ruff.stdout}\n{r_ruff.stderr}")

    def test_66_hygiene_duplicate_includes_kernel_zoo_and_hardcoded_launch_magic(self) -> None:
        # Contract (Requirement 4):
        # `hygiene --strict` MUST catch:
        #   1) `DUPLICATE_INCLUDE` within a TU (while allowing mutually exclusive `#ifdef/#else` includes)
        #   2) `DUPLICATE_KERNEL_FAMILY` for parallel/overlapping `__global__` kernels of the same op
        #      (e.g. `k_mtp_attn_decode_k5v5` + `k_attn_decode_k5v5_dp4a_m1` or duplicate `splitkv_reduce`)
        #   3) `HARDCODED_LAUNCH_MAGIC` for hardcoded split/batch/tile constants (`DF_ATTN_SPLIT 8`, `768 / 96` in `<<<...>>>`)
        #      while allowing dynamic makespan/profile launches and normal `(n + 255) / 256, 256`.
        bad_dir = self.td / "hyg_bad"
        bad_dir.mkdir()
        (bad_dir / "main_bad.cu").write_text(
            '#include "common_defs.cuh"\n'
            '#include "attn_decode.cuh"\n'
            '#include "common_defs.cuh"\n'
            "#define DF_ATTN_SPLIT 8\n"
            "__global__ void k_attn_decode_k5v5_dp4a_m1(const int* q, const uint8_t* k, float* out, int pos) { out[threadIdx.x] = (float)q[0] + k[0] + pos; }\n"
            "__global__ void k_mtp_attn_decode_k5v5(const int* q, const uint8_t* k, float* out, int pos) { out[threadIdx.x] = (float)q[1] + k[1] + pos; }\n"
            "__global__ void k_attn_decode_splitkv_reduce(const float* part_ml, float* out, int splits) { out[threadIdx.x] = part_ml[0] + splits; }\n"
            "__global__ void k_mtp_attn_splitkv_reduce(const float* part_ml, float* out, int splits) { out[threadIdx.x] = part_ml[1] + splits; }\n"
            "void launch_bad(const int* q, const uint8_t* k, float* out, int pos) {\n"
            "    k_attn_decode_k5v5_dp4a_m1<<<768 / 96, 128>>>(q, k, out, pos);\n"
            "}\n",
            encoding="utf-8",
        )
        out_bad = self.td / "hyg_bad.json"
        r_bad = run_diag("hygiene", str(bad_dir), "--strict", "--no-dup-check", "--out", str(out_bad), check=False)
        self.assertEqual(r_bad.returncode, 1, f"Expected hygiene --strict FAIL on bad TU:\n{r_bad.stdout}")
        db = json.loads(out_bad.read_text(encoding="utf-8"))
        rules_hit = {v["rule"] for v in db["violations"]}
        self.assertIn("DUPLICATE_INCLUDE", rules_hit, db["violations"])
        self.assertIn("DUPLICATE_KERNEL_FAMILY", rules_hit, db["violations"])
        self.assertIn("HARDCODED_LAUNCH_MAGIC", rules_hit, db["violations"])
        self.assertGreaterEqual(db["summary"]["duplicate_includes"], 1)
        self.assertGreaterEqual(db["summary"]["duplicate_kernel_families"], 2)
        self.assertGreaterEqual(db["summary"]["hardcoded_launch_magic"], 2)

        # Clean TU: mutually exclusive `#ifdef/#else` include, distinct kernel stages, makespan/dynamic launch -> PASS!
        ok_dir = self.td / "hyg_ok"
        ok_dir.mkdir()
        (ok_dir / "main_ok.cu").write_text(
            "#ifdef USE_ALT\n"
            '#include "common_defs.cuh"\n'
            "#else\n"
            '#include "common_defs.cuh"\n'
            "#endif\n"
            "__global__ void k_attn_decode_k5v5_splitkv(const int* q, const uint8_t* k, float* part_ml, int pos) { part_ml[threadIdx.x] = (float)q[0] + k[0] + pos; }\n"
            "__global__ void k_attn_decode_splitkv_reduce(const float* part_ml, float* out, int splits) { out[threadIdx.x] = part_ml[0] + splits; }\n"
            "void launch_ok(const int* q, const uint8_t* k, float* part_ml, float* out, int n, int sm_count, const int* d_pos_ptr) {\n"
            "    int n_splits = makespan_splits(sm_count, *d_pos_ptr);\n"
            "    k_attn_decode_k5v5_splitkv<<<dim3(n_splits, 4), 256>>>(q, k, part_ml, *d_pos_ptr);\n"
            "    k_attn_decode_splitkv_reduce<<<(n + 255) / 256, 256>>>(part_ml, out, n_splits);\n"
            "}\n",
            encoding="utf-8",
        )
        out_ok = self.td / "hyg_ok.json"
        r_ok = run_diag("hygiene", str(ok_dir), "--strict", "--no-dup-check", "--out", str(out_ok), check=False)
        self.assertEqual(r_ok.returncode, 0, f"Clean TU must pass hygiene --strict:\n{r_ok.stdout}")
        dok = json.loads(out_ok.read_text(encoding="utf-8"))
        self.assertEqual(dok["summary"]["duplicate_includes"], 0)
        self.assertEqual(dok["summary"]["duplicate_kernel_families"], 0)
        self.assertEqual(dok["summary"]["hardcoded_launch_magic"], 0)

    @unittest.skipUnless(_jscpd_available(), "Requires jscpd")
    def test_67b_hygiene_min6_jscpd_clones_live(self) -> None:
        """Default hygiene jscpd min-lines=6, min-tokens=50 across .cuh & .hpp fails closed on clones."""
        dup_dir = self.td / "hyg_min6"
        dup_dir.mkdir()
        six_line_body = (
            "    float a = __fmaf_rn(x, 1.25f, y) + __fmaf_rn(y, 0.75f, x);\n"
            "    float b = __fmaf_rn(a, 0.50f, x) - __fmaf_rn(x, 0.25f, y);\n"
            "    float c = __fmaf_rn(b, a, -y) + __fmaf_rn(a, b, x);\n"
            "    float d = __fmaf_rn(c, 2.00f, b) - __fmaf_rn(c, 0.125f, a);\n"
            "    float e = __fmaf_rn(d, c, a) + __fmaf_rn(b, d, -c);\n"
            "    return __fmaf_rn(e, 0.5f, d) + __fmaf_rn(a, b, e);\n"
        )
        (dup_dir / "part_a.cuh").write_text(
            "__device__ __forceinline__ float helper_copy_a(float x, float y) {\n" + six_line_body + "}\n",
            encoding="utf-8",
        )
        (dup_dir / "part_b.hpp").write_text(
            "__device__ __forceinline__ float helper_copy_b(float x, float y) {\n" + six_line_body + "}\n",
            encoding="utf-8",
        )
        (dup_dir / "entry_dup.cu").write_text(
            '#include "part_a.cuh"\n'
            '#include "part_b.hpp"\n'
            "__global__ void k_use_both(const float* in, float* out) {\n"
            "    int i = threadIdx.x;\n"
            "    out[i] = helper_copy_a(in[i], 1.0f) + helper_copy_b(in[i], 2.0f);\n"
            "}\n",
            encoding="utf-8",
        )
        out_dup = self.td / "hyg_min6.json"
        r_dup = run_diag("hygiene", str(dup_dir), "--strict", "--out", str(out_dup), check=False)
        self.assertEqual(r_dup.returncode, 1, f"Expected default min-lines=6 jscpd FAIL:\n{r_dup.stdout}")
        d_dup = json.loads(out_dup.read_text(encoding="utf-8"))
        self.assertEqual(d_dup["duplicates"]["min_lines"], 6)
        self.assertEqual(d_dup["duplicates"]["min_tokens"], 50)
        self.assertGreaterEqual(d_dup["summary"]["duplicate_clones"], 1)
        self.assertEqual(d_dup["summary"]["dead_helper_count"], 0)
        self.assertTrue(any(v["rule"] == "CODE_DUPLICATION" for v in d_dup["violations"]), d_dup["violations"])

    def test_67_hygiene_min6_jscpd_and_dead_device_inline_helpers(self) -> None:
        # C++/CUDA deadwood (`dead_helper_count == 0`, transitive + self-recursion + fwd-decl)
        dead_dir = self.td / "hyg_dead"
        dead_dir.mkdir()
        (dead_dir / "helpers.cuh").write_text(
            "static __device__ float dead_direct(float x);\n"
            "static constexpr int kConstLut[4] = {1, 2, 3, 4};\n"
            "struct PolicyStub {\n"
            "    static __device__ __forceinline__ int trait_op(int v) { return v + kConstLut[v & 3]; }\n"
            "};\n"
            "static __device__ float dead_direct(float x) {\n"
            "    return x * 2.0f + 1.0f;\n"
            "}\n"
            "__device__ __forceinline__ int dead_chain_b(int x) {\n"
            "    return (x ^ 0x55) + 3;\n"
            "}\n"
            "__device__ __forceinline__ int dead_chain_a(int x) {\n"
            "    return dead_chain_b(x + 1);\n"
            "}\n"
            "static inline int dead_self_rec(int n) {\n"
            "    return n <= 1 ? 1 : dead_self_rec(n - 1) + n;\n"
            "}\n"
            "__device__ __forceinline__ int live_chain_leaf(int x) {\n"
            "    return x * 3 + 7;\n"
            "}\n"
            "__device__ __forceinline__ int live_helper(int x) {\n"
            "    return live_chain_leaf(x) + 1;\n"
            "}\n"
            "template <int SHIFT>\n"
            "__device__ __forceinline__ int live_tpl(int x) {\n"
            "    return x << SHIFT;\n"
            "}\n"
            "static inline int live_cb(int x) {\n"
            "    return x - 9;\n"
            "}\n",
            encoding="utf-8",
        )
        (dead_dir / "entry.cu").write_text(
            '#include "helpers.cuh"\n'
            "__global__ void k_live_entry(const int* in, int* out) {\n"
            "    int v = in[threadIdx.x];\n"
            "    out[threadIdx.x] = live_helper(v) + live_tpl<2>(v);\n"
            "}\n"
            "int host_dispatch(int x) {\n"
            "    int (*fn)(int) = &live_cb;\n"
            "    return fn(x);\n"
            "}\n",
            encoding="utf-8",
        )
        out_dead = self.td / "hyg_dead.json"
        r_dead = run_diag("hygiene", str(dead_dir), "--strict", "--no-dup-check", "--out", str(out_dead), check=False)
        self.assertEqual(r_dead.returncode, 1, f"Expected DEAD_DEVICE_HELPER FAIL:\n{r_dead.stdout}")
        d_dead = json.loads(out_dead.read_text(encoding="utf-8"))
        self.assertFalse(d_dead["passed"])
        self.assertEqual(d_dead["summary"]["dead_helper_count"], 4, d_dead.get("dead_helpers"))
        dead_names = {h["name"] for h in (d_dead.get("dead_helpers") or [])}
        self.assertEqual(dead_names, {"dead_direct", "dead_chain_a", "dead_chain_b", "dead_self_rec"})
        for live_name in ("live_helper", "live_chain_leaf", "live_tpl", "live_cb", "trait_op"):
            self.assertNotIn(live_name, dead_names)
        dead_viols = [v for v in d_dead["violations"] if v["rule"] == "DEAD_DEVICE_HELPER"]
        self.assertEqual(len(dead_viols), 4)
        self.assertTrue(all(v["severity"] == "HIGH" for v in dead_viols))

        # `--no-dead-helpers` opt-out bypasses dead helper check cleanly
        r_nodh = run_diag("hygiene", str(dead_dir), "--strict", "--no-dup-check", "--no-dead-helpers", check=False)
        self.assertEqual(r_nodh.returncode, 0, f"--no-dead-helpers should pass:\n{r_nodh.stdout}")

        # Clean TU with 0 dead helpers passes with dead_helper_count == 0
        clean_dir = self.td / "hyg_clean_dh"
        clean_dir.mkdir()
        (clean_dir / "clean.cu").write_text(
            "__device__ __forceinline__ int used_fn(int x) { return x + 42; }\n"
            "__global__ void k_clean(int* out) { out[threadIdx.x] = used_fn(threadIdx.x); }\n",
            encoding="utf-8",
        )
        out_clean = self.td / "hyg_clean_dh.json"
        r_clean = run_diag("hygiene", str(clean_dir), "--strict", "--no-dup-check", "--out", str(out_clean), check=False)
        self.assertEqual(r_clean.returncode, 0, f"Clean TU must pass:\n{r_clean.stdout}")
        d_clean = json.loads(out_clean.read_text(encoding="utf-8"))
        self.assertEqual(d_clean["summary"]["dead_helper_count"], 0)

        # Isolated `.cuh` header: auto mode skips cross-TU dead check, `--check-dead-helpers` forces it fail-closed
        iso_h = self.td / "isolated_lib.cuh"
        iso_h.write_text(
            "// DEAD_HELPER_OK(reason=short)\n"
            "__device__ __forceinline__ int unused_iso(int x) { return x * 5; }\n",
            encoding="utf-8",
        )
        r_iso_auto = run_diag("hygiene", str(iso_h), "--strict", "--no-dup-check", check=False)
        self.assertEqual(r_iso_auto.returncode, 0, f"Isolated .cuh auto mode should not false-positive:\n{r_iso_auto.stdout}")
        r_iso_force = run_diag("hygiene", str(iso_h), "--strict", "--no-dup-check", "--check-dead-helpers", check=False)
        self.assertEqual(r_iso_force.returncode, 1, f"--check-dead-helpers must catch unused helper & reject short reason:\n{r_iso_force.stdout}")
        self.assertIn("DEAD_DEVICE_HELPER", r_iso_force.stdout)

    # 74. ptxas 13+ WARPSYNC+SHFL spilling trampoline detection (fail-closed) + KB card routing
    def test_74_ptxas_warpsync_shfl_trampoline_spill_kb_and_gate(self) -> None:
        from gpu_diag_lib.ptxas_tool import inspect_cubin_sass_metrics

        # (1) Real nvcc 13.5 sm_89 SASS: spilling WARPSYNC+SHFL RET.REL.NODEC trampoline MUST NOT be filtered!
        spilling_sass = """
        Function : _Z18k_div_shfl_spilledPv
        /*0000*/                   IMAD.MOV.U32 R1, RZ, RZ, c[0x0][0x28] ;
        /*0010*/                   CALL.REL.NOINC 0x0040 ;
        /*0020*/                   CALL.REL.NOINC 0x0040 ;
        /*0030*/                   EXIT ;
        /*0040*/                   STL [R1+0x10], R2 ;
        /*0050*/                   STL [R1+0xc], R0 ;
        /*0060*/                   WARPSYNC R17 ;
        /*0070*/                   IMAD.MOV.U32 R2, RZ, RZ, 0x1f ;
        /*0080*/                   LDL.LU R0, [R1+0x8] ;
        /*0090*/                   SHFL.IDX PT, R21, R0, R21, R2 ;
        /*00a0*/                   LDL.LU R2, [R1+0x10] ;
        /*00b0*/                   LDL.LU R0, [R1+0xc] ;
        /*00c0*/                   IMAD.MOV.U32 R17, RZ, RZ, 0x0 ;
        /*00d0*/                   RET.REL.NODEC R16 0x0 ;

        Function : _Z16k_clean_shfl_thkPv
        /*0000*/                   CALL.REL.NOINC 0x0020 ;
        /*0010*/                   EXIT ;
        /*0020*/                   IMAD.MOV.U32 R7, RZ, RZ, 0x0 ;
        /*0030*/                   WARPSYNC R5 ;
        /*0040*/                   SHFL.IDX PT, R5, R11, R10, 0x1f ;
        /*0050*/                   RET.REL.NODEC R6 0x0 ;
        """
        m = inspect_cubin_sass_metrics(spilling_sass)
        sp = m["_Z18k_div_shfl_spilledPv"]
        self.assertEqual(sp["calls"], 2, sp)
        self.assertEqual(sp["exit_trampolines"], 0, sp)
        self.assertEqual(sp["shfl_trampoline_spills"], 2, sp)
        self.assertEqual(sp["stl"], 2, sp)
        self.assertEqual(sp["ldl"], 3, sp)
        self.assertTrue(any("SHFL_TRAMPOLINE_SPILL" in d for d in sp["call_details"]), sp["call_details"])

        # Control: clean 4-inst non-spilling WARPSYNC+SHFL micro-thunk remains filtered
        cl = m["_Z16k_clean_shfl_thkPv"]
        self.assertEqual(cl["calls"], 0, cl)
        self.assertEqual(cl["exit_trampolines"], 1, cl)
        self.assertEqual(cl["shfl_trampoline_spills"], 0, cl)

        # (2) KB card read, BM25 search, and advise routing
        want_id = "ptxas-warpsync-shfl-trampoline-outlining-and-stl-spill-trap"
        r_read = run_diag("recipes", "--read", want_id)
        self.assertIn("RET.REL.NODEC", r_read.stdout)
        self.assertIn("LDL.LU", r_read.stdout)

        r_q = run_diag("recipes", "--search", "CALL.REL.NOINC RET.REL.NODEC WARPSYNC SHFL STL LDL.LU trampoline spill", "--top", "3", "--json")
        hits = [item["id"] for item in json.loads(r_q.stdout)["recipes"]]
        self.assertIn(want_id, hits, f"BM25 missed {want_id}: {hits}")

        manifest = {
            "kind": "manifest",
            "verdict": "CONTINUE",
            "findings": [
                {
                    "id": "F001",
                    "tier": 4,
                    "severity": "HIGH",
                    "category": "AUDIT_SPILL",
                    "loss_ms": 2.2,
                    "title": "[PTXAS] k_unrolled: SHFL_TRAMPOLINE_SPILL CALL.REL.NOINC -> RET.REL.NODEC STL LDL.LU",
                    "detail": "WARPSYNC + SHFL.IDX outlined trampoline spilling R0 via STL [R1+0x4] / LDL.LU",
                }
            ],
        }
        mf = self.td / "shfl_tramp_manifest.json"
        mf.write_text(json.dumps(manifest), encoding="utf-8")
        out_adv = self.td / "shfl_tramp_adv.json"
        run_diag("advise", str(mf), "--backend", "cuda", "--out", str(out_adv))
        adv = json.loads(out_adv.read_text(encoding="utf-8"))
        # ANTI card must surface #1 in anti_warnings for spilling SHFL trampoline findings
        rec = adv["recommendations"][0]
        anti_ids = [r["id"] for r in rec.get("anti_warnings", [])]
        self.assertEqual(anti_ids[0], want_id, rec)

    # 78. ptxas-matrix ELF callee classification: user __noinline__ vs compiler math slowpath & --allow-noinline anti-bypass
    @unittest.skipUnless(_has_ptxas_backend("sm_89"), "Requires host nvcc+cuobjdump or Docker")
    def test_78b_ptxas_matrix_noinline_and_slowpath_live(self) -> None:
        cu_ni = self.td / "ptxas_ni_78.cu"
        cu_ni.write_text(
            "#include <cuda_runtime.h>\n"
            "__device__ __noinline__ void phase_a_helper(int* sm, int tid) {\n"
            "    sm[tid] = sm[tid] * 3 + 7;\n"
            "    __syncthreads();\n"
            "}\n"
            "__global__ void k_multiphase(int* out) {\n"
            "    __shared__ int sm[128];\n"
            "    int tid = threadIdx.x;\n"
            "    sm[tid] = tid;\n"
            "    __syncthreads();\n"
            "    phase_a_helper(sm, tid);\n"
            "    out[tid] = sm[tid];\n"
            "}\n",
            encoding="utf-8",
        )
        # (1) Default (no --allow-noinline): STILL fails closed, but names the ELF callee `phase_a_helper[noinline]` + hint
        r_def = run_diag("ptxas-matrix", str(cu_ni), "--archs", "sm_89", check=False)
        self.assertEqual(r_def.returncode, 1, r_def.stdout + r_def.stderr)
        self.assertIn("phase_a_helper[noinline]", r_def.stdout)
        self.assertIn("--allow-noinline", r_def.stdout)

        # (2) With --allow-noinline: 0B-stack user __noinline__ passes cleanly and reports callee metadata
        out_ok = self.td / "ptxas_ni_ok.json"
        r_ok = run_diag("ptxas-matrix", str(cu_ni), "--archs", "sm_89", "--allow-noinline", "--out", str(out_ok), check=False)
        self.assertEqual(r_ok.returncode, 0, r_ok.stdout + r_ok.stderr)
        self.assertIn("noinline=1", r_ok.stdout)
        dok = json.loads(out_ok.read_text(encoding="utf-8"))
        self.assertEqual(dok["rows"][0]["noinline_allowed_calls"], 1)
        self.assertIn("phase_a_helper", dok["rows"][0]["noinline_callees"])

        # (3) --allow-noinline-regex mismatch MUST still fail closed
        r_mis = run_diag("ptxas-matrix", str(cu_ni), "--archs", "sm_89", "--allow-noinline-regex", "^other_helper$", check=False)
        self.assertEqual(r_mis.returncode, 1, r_mis.stdout + r_mis.stderr)
        self.assertIn("OUTLINED_CALL(", r_mis.stdout)

        # (4) Anti-bypass: IEEE fdiv slowpath MUST STILL FAIL CLOSED even with --allow-noinline!
        cu_slow = self.td / "ptxas_slow_78.cu"
        cu_slow.write_text(
            "#include <cuda_runtime.h>\n"
            "__global__ void k_ieee_div(const float* in, float* out) {\n"
            "    out[threadIdx.x] = in[threadIdx.x] / (in[threadIdx.x + 1] + 0.1f);\n"
            "}\n",
            encoding="utf-8",
        )
        r_sl = run_diag("ptxas-matrix", str(cu_slow), "--archs", "sm_89", "--no-fast-math", "--allow-noinline", check=False)
        self.assertEqual(r_sl.returncode, 1, r_sl.stdout + r_sl.stderr)
        self.assertIn("OUTLINED_CALL(", r_sl.stdout)
        self.assertIn("[slowpath]", r_sl.stdout)

    @unittest.skipUnless(_has_ptxas_backend("sm_100a"), "Requires host nvcc sm_100a+cuobjdump or Docker")
    def test_78c_ptxas_matrix_tcgen05_sm100a_live(self) -> None:
        cu_tm = self.td / "ptxas_tcgen05_78.cu"
        cu_tm.write_text(
            "#include <cuda_runtime.h>\n"
            "#include <stdint.h>\n"
            "__global__ void k_tmem_alloc_dealloc(uint32_t* out) {\n"
            "#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000\n"
            "    __shared__ uint32_t sm_addr;\n"
            "    if (threadIdx.x < 32) {\n"
            '        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 32;" :: "r"((uint32_t)__cvta_generic_to_shared(&sm_addr)));\n'
            "        uint32_t t = sm_addr;\n"
            '        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 32;" :: "r"(t));\n'
            "        if (threadIdx.x == 0) *out = t;\n"
            "    }\n"
            "#else\n"
            "    if (threadIdx.x == 0) *out = 0;\n"
            "#endif\n"
            "}\n",
            encoding="utf-8",
        )
        r_tm = run_diag("ptxas-matrix", str(cu_tm), "--archs", "sm_100a", check=False)
        self.assertEqual(r_tm.returncode, 0, r_tm.stdout + r_tm.stderr)

    def test_78_ptxas_matrix_elf_noinline_vs_math_slowpath_classification(self) -> None:
        # (5) Clean 8-inst __cuda_sm70_votesync_any micro-thunk using SEL (0 STL/LDL) MUST be filtered cleanly
        from gpu_diag_lib.ptxas_tool import inspect_cubin_sass_metrics
        vote_sass = """
        Function : _Z9k_vote_okPi
        /*0000*/                   CALL.REL.NOINC 0x0020 ;
        /*0010*/                   EXIT ;
        /*0020*/                   ISETP.NE.U32.AND P0, PT, R4, 0x1, PT ;
        /*0030*/                   WARPSYNC R3 ;
        /*0040*/                   IMAD.MOV.U32 R5, RZ, RZ, 0x0 ;
        /*0050*/                   VOTE.ANY R4, PT, !P0 ;
        /*0060*/                   LOP3.LUT P0, RZ, R4, R3, RZ, 0xc0, !PT ;
        /*0070*/                   IMAD.MOV.U32 R4, RZ, RZ, R2 ;
        /*0080*/                   SEL R3, RZ, 0x1, !P0 ;
        /*0090*/                   RET.REL.NODEC R4 0x0 ;
        """
        vm = inspect_cubin_sass_metrics(vote_sass)["_Z9k_vote_okPi"]
        self.assertEqual(vm["calls"], 0, vm)
        self.assertEqual(vm["exit_trampolines"], 1, vm)

        # (5b) Blackwell sm_100a tcgen05.alloc/dealloc cold `BPT.TRAP 0x1 ; IMAD.MOV ; RET.REL.NODEC` stub MUST be filtered cleanly
        tmem_sass = """
        Function : _Z12k_tmem_probePj
        /*0000*/                   CALL.REL.NOINC 0x0020 ;
        /*0010*/                   EXIT ;
        /*0020*/                   BPT.TRAP 0x1 ;
        /*0030*/                   IMAD.MOV.U32 R3, RZ, RZ, 0x0 ;
        /*0040*/                   RET.REL.NODEC R2 0x0 ;
        """
        tm = inspect_cubin_sass_metrics(tmem_sass)["_Z12k_tmem_probePj"]
        self.assertEqual(tm["calls"], 0, tm)
        self.assertEqual(tm["exit_trampolines"], 1, tm)

        # (6) Compact ptxas-matrix display MUST surface COMPILE_FAILED + per-arch failures before flooding 12 identical OUTLINED_CALL rows
        ptx_cmp = self.td / "ptxas_compact_78.json"
        rows_cmp = []
        for arch in ("sm_80", "sm_86", "sm_89"):
            for k in range(4):
                rows_cmp.append({
                    "arch": arch, "kernel": f"k_{k}", "regs": 64, "stack_bytes": 0, "spill_stores": 0, "spill_loads": 0,
                    "stl": 0, "ldl": 0, "static_smem_bytes": 0, "barriers": 1, "ctas_per_sm": 8, "occupancy_pct": 66.7,
                    "violations": ["OUTLINED_CALL(1:div_slow[slowpath])"],
                })
        rows_cmp.append({
            "arch": "sm_90a", "kernel": "<compile_error>", "regs": 0, "stack_bytes": 0, "spill_stores": 0, "spill_loads": 0,
            "stl": 0, "ldl": 0, "static_smem_bytes": 0, "barriers": 0, "ctas_per_sm": 0, "occupancy_pct": 0.0,
            "violations": ["COMPILE_FAILED(rc=255)"],
        })
        rows_cmp.append({
            "arch": "sm_100a", "kernel": "k_0", "regs": 64, "stack_bytes": 0, "spill_stores": 0, "spill_loads": 0,
            "stl": 0, "ldl": 0, "static_smem_bytes": 0, "barriers": 1, "ctas_per_sm": 8, "occupancy_pct": 50.0,
            "violations": ["OUTLINED_CALL(1:div_u16[slowpath])"],
        })
        ptx_cmp.write_text(json.dumps({
            "kind": "ptxas_matrix", "source": "fake.cu", "passed": False, "row_count": len(rows_cmp),
            "rows": rows_cmp,
            "failures": ["sm_90a (host_nvcc): COMPILE_FAILED(rc=255) | ptxas error : size of stack frame: 8 bytes"],
        }), encoding="utf-8")
        r_cmp = run_diag("show", str(ptx_cmp))
        self.assertIn("sm_90a", r_cmp.stdout)
        self.assertIn("COMPILE_FAILED(rc=255)", r_cmp.stdout)
        self.assertIn("size of stack frame: 8 bytes", r_cmp.stdout)
        self.assertIn("div_u16[slowpath]", r_cmp.stdout)

    # 81. Antigravity lifecycle hook (agy_triage_guard.py): PreToolUse coverage & 2-edit stop-loss + Stop anti-inaction gates
    def test_81_agy_triage_guard_antigravity_hooks(self) -> None:
        guard = DIAG.parent / "agy_triage_guard.py"
        self.assertTrue(guard.is_file(), f"Missing guard hook script: {guard}")
        art_dir = self.td / "agy_art"
        art_dir.mkdir()
        transcript = self.td / "transcript.jsonl"
        transcript.write_text("", encoding="utf-8")

        def run_hook(payload: dict[str, object], extra_env: dict[str, str] | None = None) -> dict[str, object]:
            p = dict(payload)
            p.setdefault("artifactDirectoryPath", str(art_dir))
            p.setdefault("transcriptPath", str(transcript))
            env = os.environ.copy()
            if extra_env:
                env.update(extra_env)
            res = subprocess.run(
                [sys.executable, str(guard)],
                input=json.dumps(p),
                capture_output=True,
                text=True,
                env=env,
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            return json.loads(res.stdout.strip())

        def append_transcript(step_idx: int, content: str, typ: str = "GENERIC") -> None:
            with transcript.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"step_index": step_idx, "type": typ, "content": content}) + "\n")

        # 1) Clean state: Stop allows termination ({})
        self.assertEqual(run_hook({"hookEventName": "Stop", "terminationReason": "NO_TOOL_CALL", "fullyIdle": True}), {})

        # 2) Pending triage manifest blocks CUDA edits until check-coverage passes
        mf = self.td / "diag_manifest.json"
        mf.write_text(json.dumps({"kind": "manifest", "findings": []}), encoding="utf-8")
        run_hook({
            "hookEventName": "PostToolUse",
            "toolCall": {"name": "run_command", "args": {"CommandLine": f"python3 {DIAG} manifest --out {mf}"}},
        })
        cu = self.td / "kernel_demo.cu"
        cu.write_text(
            "__global__ void k(int* a) { __shared__ int s[32]; s[threadIdx.x] = a[threadIdx.x]; __syncthreads(); a[threadIdx.x] = s[threadIdx.x]; }\n",
            encoding="utf-8",
        )
        d_cov = run_hook({
            "hookEventName": "PreToolUse",
            "toolCall": {"name": "edit_file", "args": {"Path": str(cu), "Replacement": "// edit"}},
        })
        self.assertEqual(d_cov.get("decision"), "deny", d_cov)
        self.assertIn("check-coverage", str(d_cov.get("reason")))

        # Passing check-coverage unblocks edits
        run_hook({
            "hookEventName": "PostToolUse",
            "toolCall": {"name": "run_command", "args": {"CommandLine": f"python3 {DIAG} check-coverage {mf} resp.json"}},
        })
        d_ok = run_hook({
            "hookEventName": "PreToolUse",
            "toolCall": {"name": "edit_file", "args": {"Path": str(cu), "Replacement": "// edit 1"}},
        })
        self.assertEqual(d_ok.get("decision"), "allow", d_ok)

        # 3) 2-Edit blind-loop stop-loss blocks 3rd consecutive edit until inspection runs
        for _ in range(2):
            run_hook({
                "hookEventName": "PostToolUse",
                "toolCall": {"name": "edit_file", "args": {"Path": str(cu)}},
            })
        d_loop = run_hook({
            "hookEventName": "PreToolUse",
            "toolCall": {"name": "edit_file", "args": {"Path": str(cu), "Replacement": "// edit 3"}},
        })
        self.assertEqual(d_loop.get("decision"), "deny", d_loop)
        self.assertIn("2-Edit Stop-Loss", str(d_loop.get("reason")))

        # 4) Stop MUST block (decision="continue") while CUDA edit is dirty + __shared__/__syncthreads() lacks faial DRF
        s_blk = run_hook({"hookEventName": "Stop", "terminationReason": "NO_TOOL_CALL", "fullyIdle": True})
        self.assertEqual(s_blk.get("decision"), "continue", s_blk)
        self.assertIn("Unverified CUDA edit", str(s_blk.get("reason")))
        self.assertIn("Unverified __shared__ + __syncthreads()", str(s_blk.get("reason")))

        # Stop MUST yield ({}) when background tasks are still active (fullyIdle=False)
        self.assertEqual(run_hook({"hookEventName": "Stop", "terminationReason": "NO_TOOL_CALL", "fullyIdle": False}), {})

        # 5) Audit EXIT 2 [AUDIT_WARNINGS] blocks Stop even after passing faial
        append_transcript(10, "Faial (all): kernel_demo.cu | PASS | kernels=1")
        run_hook({
            "hookEventName": "PostToolUse",
            "stepIdx": 10,
            "toolCall": {"name": "run_command", "args": {"CommandLine": f"python3 {DIAG} faial {cu} --mode all -b 128"}},
        })
        append_transcript(11, "EXIT 2 [AUDIT_WARNINGS]: imad_wide_hi=1, mufu_offload=2 (HIGH=1)")
        run_hook({
            "hookEventName": "PostToolUse",
            "stepIdx": 11,
            "error": "exit status 2",
            "toolCall": {"name": "run_command", "args": {"CommandLine": f"python3 {DIAG} audit --binary ./a.out"}},
        })
        s_aw = run_hook({"hookEventName": "Stop", "terminationReason": "NO_TOOL_CALL", "fullyIdle": True})
        self.assertEqual(s_aw.get("decision"), "continue", s_aw)
        self.assertIn("AUDIT_WARNINGS", str(s_aw.get("reason")))

        # Clean audit (exit 0 without --allow-warnings) clears Stop gate completely
        append_transcript(12, "AUDIT: clean")
        run_hook({
            "hookEventName": "PostToolUse",
            "stepIdx": 12,
            "toolCall": {"name": "run_command", "args": {"CommandLine": f"python3 {DIAG} audit --binary ./a.out"}},
        })
        self.assertEqual(run_hook({"hookEventName": "Stop", "terminationReason": "NO_TOOL_CALL", "fullyIdle": True}), {})

        # 6) Order-invariant runtime DRF fallback: edit -> sanitize PASS -> faial FAIAL_DRF_REJECTED -> Stop allows ({})
        run_hook({"hookEventName": "PostToolUse", "toolCall": {"name": "edit_file", "args": {"Path": str(cu)}}})
        append_transcript(13, "Compute-Sanitizer (4-tool): PASS")
        run_hook({
            "hookEventName": "PostToolUse",
            "stepIdx": 13,
            "toolCall": {"name": "run_command", "args": {"CommandLine": f"python3 {DIAG} sanitize -- ./a.out"}},
        })
        append_transcript(
            14,
            "Faial (all): kernel_demo.cu | FAIL (2 failure(s)) | kernels=0\n"
            "  [FAIL] FAIAL_DRF_REJECTED: k_moe (pointer-from-memory, at kernel_demo.cu:10)\n"
            "  [FAIL] FAIAL_COST_BC_DROPPED_KERNEL: faial-cost returned kernels: []",
        )
        run_hook({
            "hookEventName": "PostToolUse",
            "stepIdx": 14,
            "error": "exit status 1",
            "toolCall": {"name": "run_command", "args": {"CommandLine": f"python3 {DIAG} faial {cu} --mode all -b 128"}},
        })
        self.assertEqual(run_hook({"hookEventName": "Stop", "terminationReason": "NO_TOOL_CALL", "fullyIdle": True}), {})

        # 7) Anti-bypass: real FAIAL_DRF_RACE must NEVER be waived by sanitize PASS
        append_transcript(
            15,
            "Faial (all): kernel_demo.cu | FAIL (1 failure(s)) | kernels=1\n"
            "  [FAIL] FAIAL_DRF_RACE(rc=0): k_moe [CIDI] kernel_demo.cu:10",
        )
        run_hook({
            "hookEventName": "PostToolUse",
            "stepIdx": 15,
            "error": "exit status 1",
            "toolCall": {"name": "run_command", "args": {"CommandLine": f"python3 {DIAG} faial {cu} --mode all -b 128"}},
        })
        s_race = run_hook({"hookEventName": "Stop", "terminationReason": "NO_TOOL_CALL", "fullyIdle": True})
        self.assertEqual(s_race.get("decision"), "continue", s_race)
        self.assertIn("FAIAL_DRF_RACE", str(s_race.get("reason")))

        # 8) Editing CUDA again resets sanitize_ok so stale sanitize cannot exempt future FAIAL_DRF_REJECTED
        run_hook({"hookEventName": "PostToolUse", "toolCall": {"name": "edit_file", "args": {"Path": str(cu)}}})
        append_transcript(
            16,
            "Faial (all): kernel_demo.cu | FAIL (1 failure(s)) | kernels=0\n"
            "  [FAIL] FAIAL_DRF_REJECTED: k_moe (pointer-from-memory, at kernel_demo.cu:10)",
        )
        run_hook({
            "hookEventName": "PostToolUse",
            "stepIdx": 16,
            "error": "exit status 1",
            "toolCall": {"name": "run_command", "args": {"CommandLine": f"python3 {DIAG} faial {cu} --mode all -b 128"}},
        })
        s_stale = run_hook({"hookEventName": "Stop", "terminationReason": "NO_TOOL_CALL", "fullyIdle": True})
        self.assertEqual(s_stale.get("decision"), "continue", s_stale)

        # 9) Actionable `-p <var>=<val>` hint surfaced on Stop for `undefined variable: N / head_dim`
        append_transcript(
            17,
            "Faial (ua): kernel_demo.cu | FAIL (2 failure(s)) | kernels=1\n"
            "  [FAIL] FAIAL_COST_UA_WARNING: WARNING: UA: could not simulate cost 8 * tid * N: undefined variable: N\n"
            "  [FAIL] FAIAL_COST_UA_WARNING: WARNING: UA: could not simulate cost 4 * tid * head_dim: undefined variable: head_dim",
        )
        run_hook({
            "hookEventName": "PostToolUse",
            "stepIdx": 17,
            "error": "exit status 1",
            "toolCall": {"name": "run_command", "args": {"CommandLine": f"python3 {DIAG} faial {cu} --mode ua -b 128"}},
        })
        s_undef = run_hook({"hookEventName": "Stop", "terminationReason": "NO_TOOL_CALL", "fullyIdle": True})
        self.assertEqual(s_undef.get("decision"), "continue", s_undef)
        self.assertIn("-p N=4096", str(s_undef.get("reason")))
        self.assertIn("-p head_dim=128", str(s_undef.get("reason")))

    def test_87_unroll_kb_icache_bloat_hygiene_and_triage_routing(self) -> None:
        """Verify UNROLL-01/02 boundaries via CLI, ptxas ICACHE_BLOAT_RISK >64KB threshold & show rendering, NCU ICACHE_FETCH_STALL thresholds, and CLI advise routing."""
        from gpu_diag_lib import ptxas_tool  # noqa: PLC0415
        import gpu_diag as gd  # noqa: PLC0415

        # 1) Unroll SRA spill check is enforced by real `ptxas-matrix` (exact STACK/STL/LDL — retired brittle regex UNROLL-01/02)
        if _has_ptxas_backend("sm_89"):
            cu_spill = self.td / "k_unroll_spill.cu"
            cu_spill.write_text(
                "#include <cuda_runtime.h>\n"
                "__global__ void k_bad_unroll(const float* in, float* out, int k) {\n"
                "    float acc[8];\n"
                "    #pragma unroll 1\n"
                "    for (int i = 0; i < 8; ++i) acc[i] = in[threadIdx.x + i];\n"
                "    out[threadIdx.x] = acc[k & 7];\n"
                "}\n",
                encoding="utf-8",
            )
            r_sp = run_diag("ptxas-matrix", str(cu_spill), "--archs", "sm_89", check=False)
            self.assertEqual(r_sp.returncode, 1, r_sp.stdout + r_sp.stderr)
            self.assertTrue("STACK(" in r_sp.stdout or "SASS_SPILL(" in r_sp.stdout, r_sp.stdout)

            cu_ok = self.td / "k_unroll_clean.cu"
            cu_ok.write_text(
                "#include <cuda_runtime.h>\n"
                "__global__ void k_clean(const float* in, float* out) {\n"
                "    float acc[8];\n"
                "    #pragma unroll 8\n"
                "    for (int i = 0; i < 8; ++i) acc[i] = in[threadIdx.x + i];\n"
                "    float s = 0.0f;\n"
                "    #pragma unroll 8\n"
                "    for (int i = 0; i < 8; ++i) s += acc[i];\n"
                "    out[threadIdx.x] = s;\n"
                "}\n",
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
            "#include <cuda_runtime.h>\n"
            "__global__ void k_clean(const float* in, float* out) {\n"
            "    float acc[8];\n"
            "    #pragma unroll 8\n"
            "    for (int i = 0; i < 8; ++i) acc[i] = in[i];\n"
            "    out[threadIdx.x] = acc[0];\n"
            "}\n",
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
            def __enter__(self) -> _FakeSess:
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
        from gpu_diag_lib import cuda_ast  # noqa: PLC0415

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
                "// проверка UTF-8 комментария\n"
                "__global__ __maxnreg__(128) __cluster_dims__(2, 1, 1) void k_attr(int* out) {\n"
                "  __shared__ __align__(128) float s_ok[12];\n"
                "  int p = 0;\n"
                "  while (!p) {\n"
                "    asm volatile(\"mbarrier.try_wait.parity.shared::cta.b64 %0, [%1], 0;\" : \"=r\"(p) : \"r\"(0) : \"memory\");\n"
                "  }\n"
                "  out[0] = (int)s_ok[0];\n"
                "}\n"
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
        out_jg = self.td / "hyg_jargon_93.json"
        r_jg = run_diag("hygiene", str(jargon_root), "--strict", "--no-dup-check", "--no-dead-helpers", "--out", str(out_jg))
        self.assertEqual(r_jg.returncode, 0, "NAMING-04 advisory must stay non-blocking!")
        djg = json.loads(out_jg.read_text(encoding="utf-8"))
        jg_rules = {(it["rule"], it["symbol"]) for it in djg["naming_recommendations"]["items"]}
        self.assertIn(("NAMING-04_WORKFLOW_JARGON", "p8_gpu"), jg_rules)
        self.assertIn(("NAMING-04_WORKFLOW_JARGON", "conv_p8_fisher.cuh"), jg_rules)
        self.assertIn(("NAMING-04_WORKFLOW_JARGON", "k_p8_fisher_row_acc"), jg_rules)
        self.assertIn(("NAMING-04_WORKFLOW_JARGON", "bench_plan8_gpu.cu"), jg_rules)
        self.assertTrue(any(r == "NAMING-04_WORKFLOW_JARGON_COMMENT" for r, _ in jg_rules), jg_rules)
        # Ensure CLI output does NOT truncate the concise advice
        self.assertIn("ask user before renaming", r_jg.stdout)
        self.assertNotIn("NAMING-03_OP_MATCHER_TOKEN", r_jg.stdout)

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
            "/*\n"
            " * Notes:\n"
            " * float* d_old_tmp;\n"
            " * cudaMalloc(&d_old_tmp, sizeof(float));\n"
            " * usleep(100);\n"
            " * #include <mma.h>\n"
            " */\n"
            "__global__ void k_clean(int* out) { out[threadIdx.x] = threadIdx.x; }\n",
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
            "__global__ void k_gemv_dense(\n"
            "    const int8_t* __restrict__ g_w,\n"
            "    const float* __restrict__ g_bias,\n"
            "    float* __restrict__ g_out_a,\n"
            "    float* __restrict__ g_out_b,\n"
            "    int C) {\n"
            "    const int wid = static_cast<int>(threadIdx.x) >> 5;\n"
            "    const int lane = static_cast<int>(threadIdx.x) & 31;\n"
            "    const int row = static_cast<int>(blockIdx.x) * 8 + wid;\n"
            "    if (row >= 320) return;\n"
            "    g_out_a[row] = g_bias[row] + static_cast<float>(g_w[row * C + lane]);\n"
            "}\n\n"
            "__global__ void k_gemv_sliced(\n"
            "    const int8_t* __restrict__ g_s0, const int8_t* __restrict__ g_s1,\n"
            "    const float* __restrict__ g_bias, float* __restrict__ g_out_a, float* __restrict__ g_out_b, int C) {\n"
            "    const int wid = static_cast<int>(threadIdx.x) >> 5;\n"
            "    const int lane = static_cast<int>(threadIdx.x) & 31;\n"
            "    const int row = static_cast<int>(blockIdx.x) * 8 + wid;\n"
            "    if (row >= 320) return;\n"
            "    g_out_b[row] = static_cast<float>(g_s0[row * C + lane] + g_s1[row * C + lane]);\n"
            "}\n",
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
            "__global__ void k_body_dup_a(\n"
            "    const int8_t* __restrict__ g_w,\n"
            "    const float* __restrict__ g_bias,\n"
            "    float* __restrict__ g_out_a,\n"
            "    int C) {\n"
            "    const int wid = static_cast<int>(threadIdx.x) >> 5;\n"
            "    const int lane = static_cast<int>(threadIdx.x) & 31;\n"
            "    const int row = static_cast<int>(blockIdx.x) * 8 + wid;\n"
            "    if (row >= 320) return;\n"
            "    float acc = g_bias[row] * 0.5f;\n"
            "    acc = __fmaf_rn(acc, 1.25f, static_cast<float>(lane));\n"
            "    g_out_a[row] = acc + static_cast<float>(g_w[row * C + lane]);\n"
            "}\n\n"
            "__global__ void k_body_dup_b(\n"
            "    const int8_t* __restrict__ g_x, const int8_t* __restrict__ g_y,\n"
            "    const float* __restrict__ g_bias, float* __restrict__ g_out_a, int C) {\n"
            "    const int wid = static_cast<int>(threadIdx.x) >> 5;\n"
            "    const int lane = static_cast<int>(threadIdx.x) & 31;\n"
            "    const int row = static_cast<int>(blockIdx.x) * 8 + wid;\n"
            "    if (row >= 320) return;\n"
            "    float acc = g_bias[row] * 0.5f;\n"
            "    acc = __fmaf_rn(acc, 1.25f, static_cast<float>(lane));\n"
            "    g_out_a[row] = acc + static_cast<float>(g_x[row * C + lane] + g_y[row]);\n"
            "}\n",
            encoding="utf-8",
        )
        r_bad1 = run_diag("hygiene", str(real_body), "--strict", "--no-dead-helpers", check=False)
        self.assertEqual(r_bad1.returncode, 1, msg=f"6+ duplicated body lines after sig tail must fail:\n{r_bad1.stdout}")
        self.assertIn("CODE_DUPLICATION", r_bad1.stdout)

        # Negative 2: duplicated body starting with matched `if (...) {` (5 non-`}` lines after `{`,
        # 7 lines total) MUST still fail CODE_DUPLICATION (control-flow parens are balanced, depth == 0).
        if_body = self.td / "if_body_clone.cuh"
        if_body.write_text(
            "__device__ float helper_a(float x, int n, float tag_a) {\n"
            "    float seed = x + tag_a;\n"
            "    if (n > 0) {\n"
            "        float r = __fmaf_rn(seed, 1.5f, 2.0f);\n"
            "        float s = __fmaf_rn(r, 0.5f, seed);\n"
            "        seed = s + static_cast<float>(n);\n"
            "    }\n"
            "    seed = __fmaf_rn(seed, 0.25f, 1.0f);\n"
            "    return seed;\n"
            "}\n\n"
            "__device__ float helper_b(float x, int n, float tag_b) {\n"
            "    float seed = x - tag_b;\n"
            "    if (n > 0) {\n"
            "        float r = __fmaf_rn(seed, 1.5f, 2.0f);\n"
            "        float s = __fmaf_rn(r, 0.5f, seed);\n"
            "        seed = s + static_cast<float>(n);\n"
            "    }\n"
            "    seed = __fmaf_rn(seed, 0.25f, 1.0f);\n"
            "    return seed;\n"
            "}\n",
            encoding="utf-8",
        )
        r_bad2 = run_diag("hygiene", str(if_body), "--strict", "--no-dead-helpers", check=False)
        self.assertEqual(r_bad2.returncode, 1, msg=f"Duplicated body with if(...) {{ must still fail:\n{r_bad2.stdout}")
        self.assertIn("CODE_DUPLICATION", r_bad2.stdout)

    def test_wave1_wave3_hygiene_naming_and_guard_contracts(self) -> None:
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

    def test_cycle2_hygiene_docker_pool_and_guard_bypass_contracts(self) -> None:
        from gpu_diag_lib import hygiene_tool  # noqa: PLC0415

        # 1) C2-R1-09, C2-R1-10, C2-R1-14: braced launch magic, aliased this_grid().sync(), <cuda/mma.h> & using namespace nvcuda
        cu_h = self.td / "c2_hygiene_cases.cu"
        cu_h.write_text(
            "#include <cuda/mma.h>\n"
            "using namespace nvcuda;\n"
            "__global__ void k_work(int* a) {\n"
            "  auto g = cooperative_groups::this_grid();\n"
            "  g.sync();\n"
            "  wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> f;\n"
            "  a[threadIdx.x] = (int)sizeof(f);\n"
            "}\n"
            "void host_launch(int* a) {\n"
            "  k_work<<<{36, 1, 1}, 128>>>(a);\n"
            "  k_work<<<dim3{768 / 96, 1, 1}, 128>>>(a);\n"
            "}\n",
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
        from gpu_diag_lib import ptxas_tool  # noqa: PLC0415

        # 1) Live sm_80/sm_89 cubin: warp-uniform loop emitting ELF-labeled $__internal_*$__cuda_sm70_* + $__cuda_reduxsync_* (0 spills) MUST PASS
        cu_ok = self.td / "warp_collectives_ok.cu"
        cu_ok.write_text(
            "#include <stdint.h>\n"
            "__global__ void k_loop_collectives(const int* x, int* out, int n, int start, int end) {\n"
            "    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, acc = 0;\n"
            "    for (int wi = start + wid; wi < end; wi += 8) {\n"
            "        int v = (wi * 32 + lane < n) ? x[wi * 32 + lane] : 0;\n"
            "        unsigned m1 = __ballot_sync(0xFFFFFFFFu, v > 0);\n"
            "        int a1 = __all_sync(0xFFFFFFFFu, v >= 0);\n"
            "        int a2 = __any_sync(0xFFFFFFFFu, v > 1);\n"
            "        int s1 = __shfl_xor_sync(0xFFFFFFFFu, v, 16);\n"
            "        int s2 = __shfl_down_sync(0xFFFFFFFFu, v, 1);\n"
            "        int s3 = __shfl_up_sync(0xFFFFFFFFu, v, 1);\n"
            "        int s4 = __shfl_sync(0xFFFFFFFFu, v, 0);\n"
            "        unsigned ma = __match_any_sync(0xFFFFFFFFu, v);\n"
            "        int pred = 0;\n"
            "        unsigned mal = __match_all_sync(0xFFFFFFFFu, v, &pred);\n"
            "        int r1 = __reduce_add_sync(0xFFFFFFFFu, v);\n"
            "        __syncwarp(0xFFFFFFFFu);\n"
            "        acc += (int)__popc(m1 ^ ma ^ mal) + a1 + a2 + s1 + s2 + s3 + s4 + r1 + pred;\n"
            "    }\n"
            "    if (lane == 0) out[wid] = acc;\n"
            "}\n",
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
            "\tFunction : k_spill\n"
            "\t/*0010*/ CALL.REL.NOINC 0x100 ;\n"
            "\t/*0020*/ EXIT ;\n"
            "\t/*0100*/ STL [R1+0x0], R4 ;\n"
            "\t/*0110*/ WARPSYNC R5 ;\n"
            "\t/*0120*/ SHFL.BFLY PT, R4, R4, 0x10, 0x1f ;\n"
            "\t/*0130*/ LDL R4, [R1+0x0] ;\n"
            "\t/*0140*/ RET.REL.NODEC R6 0x0 ;\n"
        )
        lf_spill = {"k_spill": [(0x100, 0x150, "$__internal_0_$__cuda_sm70_shflsync_bfly_p")]}
        sm_spill = ptxas_tool.inspect_cubin_sass_metrics(spill_sass, local_funcs_by_entry=lf_spill)["k_spill"]
        self.assertEqual(sm_spill["calls"], 1, sm_spill)
        self.assertEqual(sm_spill["shfl_trampoline_spills"], 1, sm_spill)
        self.assertTrue(any("SHFL_TRAMPOLINE_SPILL" in d for d in sm_spill["call_details"]), sm_spill)






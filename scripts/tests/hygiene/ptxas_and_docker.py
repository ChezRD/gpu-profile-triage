"""PTXAS matrix, ELF filters, docker pool, and ruff gate tests."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import unittest
from pathlib import Path

from ..fixtures import load_fixture
from ..helpers import (
    DIAG,
    _docker_daemon_ok,
    _has_ptxas_backend,
    _jscpd_available,
    _nvcc_supports_arch,
    run_diag,
)


class PtxasAndDockerMixin:
    def test_36_ptxas_bsync_convergence_jump_vs_real_outlined_call(self) -> None:
        # Contract: ptxas 13+ on sm_80/86/89 emits `@P CALL.REL.NOINC <addr>` jumping to `BSYNC` (convergence
        # jump without RET) or `EXIT` — NOT an outlined function call. Real outlined helpers (e.g. SHFL+RET)
        # MUST still be counted as `calls > 0` and fail `OUTLINED_CALL`.
        sys.path.insert(0, str(DIAG.parent))
        from gpu_diag_lib import ptxas_tool

        synthetic_sass = (
            load_fixture("hygiene/ptxas_and_docker/test_36_ptxas_bsync_convergence_jump_vs_real_out.sass")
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
            load_fixture("hygiene/ptxas_and_docker/test_38_ptxas_tool_exhaustive_contracts_and_live.sass")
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
            load_fixture("hygiene/ptxas_and_docker/test_38_ptxas_tool_exhaustive_contracts_and_live_02.cu"),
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
            load_fixture("hygiene/ptxas_and_docker/test_38_ptxas_tool_exhaustive_contracts_and_live_03.cu"),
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
            load_fixture("hygiene/ptxas_and_docker/test_39_hygiene_jscpd_duplicate_gate.cu")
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

    def test_40c_docker_pool_conflict_falls_back_to_session(self) -> None:
        from unittest import mock

        sys.path.insert(0, str(DIAG.parent))
        from gpu_diag_lib import docker_tool

        ws = self.td / "ws"
        ws.mkdir()

        def _fake_start_conflict(*, name, **kw):
            if name is not None:
                raise RuntimeError(
                    'Failed to start warm Docker container: docker: Error response from daemon: '
                    'Conflict. The container name "/gpu-triage-warm-faial-1000" is already in use'
                )
            return "sess-cid-1", [ws.resolve()]

        fake_ens = {"image": "gpu-triage-faial:2024.08", "context_sha256": "0123456789abcdef"}

        with mock.patch.object(docker_tool, "ensure_docker_image", return_value=fake_ens), \
                mock.patch.object(docker_tool, "reap_stale_containers"), \
                mock.patch.object(docker_tool, "inspect_single_container", return_value=None), \
                mock.patch.object(docker_tool, "remove_container_force", return_value=True), \
                mock.patch.object(docker_tool, "_start_detached_warm_container", side_effect=_fake_start_conflict):
            sess = docker_tool.acquire_docker_session(
                "faial",
                required_paths=[ws],
                reuse_mode="pool",
            )
            try:
                self.assertEqual(sess.reuse_mode, "session")
                self.assertTrue(sess._owns_container)
                self.assertEqual(sess.container_id, "sess-cid-1")
            finally:
                sess.close()

        stale_info = {"full_id": "old-id", "running": False, "status": "exited", "image": "old", "context_sha256": "0", "uid_gid": "0:0", "mounts": [], "rw_mounts": []}
        with mock.patch.object(docker_tool, "ensure_docker_image", return_value=fake_ens), \
                mock.patch.object(docker_tool, "reap_stale_containers"), \
                mock.patch.object(docker_tool, "inspect_single_container", return_value=stale_info), \
                mock.patch.object(docker_tool, "remove_container_force", return_value=False), \
                mock.patch.object(docker_tool, "_start_detached_warm_container", return_value=("sess-cid-2", [ws.resolve()])) as m_start:
            sess2 = docker_tool.acquire_docker_session(
                "faial",
                required_paths=[ws],
                reuse_mode="pool",
            )
            try:
                self.assertEqual(sess2.reuse_mode, "session")
                self.assertIsNone(m_start.call_args.kwargs["name"])
            finally:
                sess2.close()

        with (
            mock.patch.object(docker_tool, "ensure_docker_image", return_value=fake_ens),
            mock.patch.object(docker_tool, "reap_stale_containers"),
            mock.patch.object(docker_tool, "inspect_single_container", return_value=None),
            mock.patch.object(docker_tool, "_start_detached_warm_container", side_effect=RuntimeError("daemon crashed")),
            self.assertRaisesRegex(RuntimeError, "daemon crashed"),
        ):
            docker_tool.acquire_docker_session(
                "faial",
                required_paths=[ws],
                reuse_mode="pool",
            )

    def test_40d_docker_pool_dead_exec_recovers_under_lock(self) -> None:
        import subprocess
        from typing import Self
        from unittest import mock

        sys.path.insert(0, str(DIAG.parent))
        from gpu_diag_lib import docker_tool

        ws = self.td / "ws_40d"
        ws.mkdir()

        # Case 1: `"marked for removal"` adopts sibling replacement under LOCK_EX without force-removing it.
        sess = docker_tool.DockerExecSession(
            target="faial",
            image="gpu-triage-faial:2024.08",
            reuse_mode="pool",
            container_id="dead-cid-1",
            container_reused=True,
            role="pool",
            mounted_roots=[ws.resolve()],
            rw_roots=[ws.resolve()],
            ro_roots=[],
            owns_container=False,
        )
        dead_res = subprocess.CompletedProcess(["docker"], 1, "", "Error response from daemon: container dead-cid-1 is marked for removal")
        ok_res = subprocess.CompletedProcess(["docker"], 0, "ok\n", "")
        replacement_info = {
            "full_id": "fresh-cid-2",
            "running": True,
            "status": "running",
            "image": "gpu-triage-faial:2024.08",
            "mounts": [str(ws.resolve())],
            "rw_mounts": [str(ws.resolve())],
        }
        with mock.patch.object(docker_tool, "run_cmd", side_effect=[dead_res, ok_res]), \
                mock.patch.object(docker_tool, "inspect_single_container", return_value=replacement_info), \
                mock.patch.object(docker_tool, "remove_container_force") as m_rm:
            res = sess.run("faial-drf", ["--version"], timeout=10)
            self.assertEqual(res.returncode, 0)
            self.assertEqual(sess.container_id, "fresh-cid-2")
            self.assertEqual(sess.role, "pool")
            m_rm.assert_not_called()
        sess.close()

        # Case 2: if another process holds LOCK_EX (BlockingIOError), recover into a private RAII session container.
        sess2 = docker_tool.DockerExecSession(
            target="faial",
            image="gpu-triage-faial:2024.08",
            reuse_mode="pool",
            container_id="dead-cid-3",
            container_reused=True,
            role="pool",
            mounted_roots=[ws.resolve()],
            rw_roots=[ws.resolve()],
            ro_roots=[],
            owns_container=False,
        )

        class _BusyLock:
            def __init__(self, _name: str, *, shared: bool = False, nonblocking: bool = False) -> None:
                self._nb = nonblocking

            def __enter__(self) -> Self:
                if self._nb:
                    raise BlockingIOError("busy")
                return self

            def __exit__(self, *_a: object) -> None:
                return None

        with mock.patch.object(docker_tool, "run_cmd", side_effect=[dead_res, ok_res]), \
                mock.patch.object(docker_tool, "named_lock", side_effect=_BusyLock), \
                mock.patch.object(docker_tool, "_start_detached_warm_container", return_value=("priv-sess-4", [ws.resolve()])) as m_start, \
                mock.patch.object(docker_tool, "remove_container_force") as m_rm:
            res2 = sess2.run("faial-drf", ["--version"], timeout=10)
            self.assertEqual(res2.returncode, 0)
            self.assertEqual(sess2.role, "session")
            self.assertTrue(sess2._owns_container)
            self.assertEqual(sess2.container_id, "priv-sess-4")
            self.assertIsNone(m_start.call_args.kwargs["name"])
            m_rm.assert_not_called()
            sess2.close()
            m_rm.assert_called_once_with("priv-sess-4")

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

        fake_sass = load_fixture("hygiene/ptxas_and_docker/test_49_ptxas_demangle_and_cuda_graph_set_condit.sass")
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
            load_fixture("hygiene/ptxas_and_docker/test_49_ptxas_demangle_and_cuda_graph_set_condit_02.cu"),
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

        sass = load_fixture("hygiene/ptxas_and_docker/test_51_ptxas_hoisted_warpsync_shfl_thunk_and_ca.sass")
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
        # Contract (agent-testing-practices): ALL skill Python files MUST pass `ruff check`
        # under the repo's `ruff.toml` with 0 errors (catches F821, B023, F401/F841, B905, PLW1510, RUF, SIM, etc.).
        ruff_bin = shutil.which("ruff")
        if not ruff_bin:
            self.skipTest("ruff binary unavailable")
        ruff_cfg = DIAG.parent.parent / "ruff.toml"
        cfg_args = ["--config", str(ruff_cfg)] if ruff_cfg.is_file() else ["--select", "F,E9,B,W6"]
        py_targets = [
            str(DIAG),
            str(DIAG.parent / "agy_triage_guard.py"),
            str(DIAG.parent / "run_tests.py"),
            str(DIAG.parent / "test_gpu_diag.py"),
            str(DIAG.parent / "tests"),
            str(DIAG.parent / "gpu_diag_lib"),
        ]
        r_ruff = subprocess.run(
            [ruff_bin, "check", "--output-format", "concise", *cfg_args, *py_targets],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(r_ruff.returncode, 0, f"ruff static check failed:\n{r_ruff.stdout}\n{r_ruff.stderr}")

    def test_58_native_python_tree_sitter_priority_and_opt_out(self) -> None:
        # Contract: native in-process Python `tree-sitter` + `tree-sitter-cuda` has first priority
        # (zero subprocesses, zero host PATH mutation), respects `GPU_TRIAGE_TREE_SITTER_NO_PY=1`
        # and explicit `GPU_TRIAGE_TREE_SITTER_BIN` overrides, and falls back cleanly when absent.
        from unittest import mock

        from gpu_diag_lib import cuda_ast

        class _FakeNode:
            def __init__(
                self,
                ntype: str,
                start_byte: int,
                end_byte: int,
                *,
                named: bool = True,
                children: list[tuple[str | None, _FakeNode]] | None = None,
            ) -> None:
                self.type = ntype
                self.start_byte = start_byte
                self.end_byte = end_byte
                self.start_point = (0, start_byte)
                self.end_point = (0, end_byte)
                self.is_named = named
                self._pairs = children or []
                self.children = [c for _, c in self._pairs]
                self.child_count = len(self.children)

            def field_name_for_child(self, idx: int) -> str | None:
                return self._pairs[idx][0]

        class _FakeTree:
            def __init__(self, root: _FakeNode) -> None:
                self.root_node = root

        src = "__global__ void k_py_native() {}\n"
        raw = src.encode("utf-8")
        # Build minimal CST matching tree-sitter-cuda for `__global__ void k_py_native() {}`
        id_s = raw.index(b"k_py_native")
        id_e = id_s + len(b"k_py_native")
        body_s = raw.index(b"{")
        body_e = raw.index(b"}") + 1
        fake_root = _FakeNode(
            "translation_unit",
            0,
            len(raw),
            children=[
                (
                    None,
                    _FakeNode(
                        "function_definition",
                        0,
                        body_e,
                        children=[
                            (
                                None,
                                _FakeNode("storage_class_specifier", 0, len(b"__global__")),
                            ),
                            (
                                "type",
                                _FakeNode("primitive_type", 11, 15),
                            ),
                            (
                                "declarator",
                                _FakeNode(
                                    "function_declarator",
                                    id_s,
                                    id_e + 2,
                                    children=[
                                        ("declarator", _FakeNode("identifier", id_s, id_e)),
                                        ("parameters", _FakeNode("parameter_list", id_e, id_e + 2)),
                                    ],
                                ),
                            ),
                            ("body", _FakeNode("compound_statement", body_s, body_e)),
                        ],
                    ),
                )
            ],
        )

        class _FakeParser:
            def __init__(self) -> None:
                self.calls = 0

            def parse(self, _data: bytes) -> _FakeTree:
                self.calls += 1
                return _FakeTree(fake_root)

        class _FakeMod:
            @staticmethod
            def Parser(_lang: object) -> _FakeParser:
                return fake_parser

        fake_parser = _FakeParser()
        prev_lang = cuda_ast._PY_TS_LANG
        prev_mod = cuda_ast._PY_TS_MOD
        prev_local_parser = getattr(cuda_ast._PY_TS_LOCAL, "parser", None)
        try:
            # 1. Native Python parser wins without touching CLI or Docker
            cuda_ast._PY_TS_LANG = object()
            cuda_ast._PY_TS_MOD = _FakeMod()
            cuda_ast._PY_TS_LOCAL.parser = fake_parser
            cuda_ast._AST_CACHE.clear()
            with (
                mock.patch.dict(os.environ, {"GPU_TRIAGE_TREE_SITTER_NO_PY": "", "GPU_TRIAGE_TREE_SITTER_BIN": ""}),
                mock.patch.object(cuda_ast, "_run_tree_sitter_xml_batch", side_effect=AssertionError("CLI must not run")),
            ):
                self.assertEqual(cuda_ast.active_tree_sitter_backend(), "python")
                parsed = cuda_ast.parse_cuda_source(src)
                self.assertIn("k_py_native", {g["name"] for g in parsed.globals})
                self.assertEqual(fake_parser.calls, 1)

            # 2. GPU_TRIAGE_TREE_SITTER_NO_PY=1 bypasses Python parser
            with mock.patch.dict(os.environ, {"GPU_TRIAGE_TREE_SITTER_NO_PY": "1", "GPU_TRIAGE_TREE_SITTER_BIN": ""}):
                self.assertIsNone(cuda_ast._resolve_python_ts_parser())

            # 3. Explicit GPU_TRIAGE_TREE_SITTER_BIN bypasses Python parser
            with mock.patch.dict(os.environ, {"GPU_TRIAGE_TREE_SITTER_NO_PY": "", "GPU_TRIAGE_TREE_SITTER_BIN": "/custom/ts"}):
                self.assertIsNone(cuda_ast._resolve_python_ts_parser())

            # 4. Absent Python packages cleanly fall back to host -> docker
            cuda_ast._PY_TS_LANG = None
            cuda_ast._PY_TS_MOD = None
            cuda_ast._PY_TS_LOCAL.parser = None
            with (
                mock.patch.dict(os.environ, {"GPU_TRIAGE_TREE_SITTER_NO_PY": "", "GPU_TRIAGE_TREE_SITTER_BIN": ""}),
                mock.patch.object(cuda_ast, "resolve_tree_sitter_backend", return_value=("docker", "/usr/local/bin/tree-sitter", [])),
            ):
                self.assertEqual(cuda_ast.active_tree_sitter_backend(), "docker")
        finally:
            cuda_ast._PY_TS_LANG = prev_lang
            cuda_ast._PY_TS_MOD = prev_mod
            cuda_ast._PY_TS_LOCAL.parser = prev_local_parser
            cuda_ast._AST_CACHE.clear()

    def test_59_cuda_ast_disk_cache_hits_without_spawning_tree_sitter(self) -> None:
        # Contract: persistent SHA-256 disk cache serves repeated parses across fresh RAM caches
        # without invoking tree-sitter CLI, and GPU_TRIAGE_AST_CACHE=0 disables it cleanly.
        from unittest import mock

        from gpu_diag_lib import cuda_ast

        src = "__global__ void k_disk_cache_probe_59(int* out) { out[threadIdx.x] = 59; }\n"
        with mock.patch.dict(os.environ, {"GPU_TRIAGE_TREE_SITTER_NO_PY": "1"}):
            cuda_ast._AST_CACHE.clear()
            p1 = cuda_ast.parse_cuda_source(src)
            self.assertIn("k_disk_cache_probe_59", {g["name"] for g in p1.globals})

            # Clear in-memory cache: next parse MUST hit disk cache and never call _run_tree_sitter_xml_batch
            cuda_ast._AST_CACHE.clear()
            with mock.patch.object(cuda_ast, "_run_tree_sitter_xml_batch", side_effect=AssertionError("disk cache missed")):
                p2 = cuda_ast.parse_cuda_source(src)
            self.assertIn("k_disk_cache_probe_59", {g["name"] for g in p2.globals})

            # Opt-out GPU_TRIAGE_AST_CACHE=0 MUST bypass disk cache and invoke _run_tree_sitter_xml_batch
            cuda_ast._AST_CACHE.clear()
            with (
                mock.patch.dict(os.environ, {"GPU_TRIAGE_AST_CACHE": "0", "GPU_TRIAGE_TREE_SITTER_NO_PY": "1"}),
                mock.patch.object(
                    cuda_ast,
                    "_run_tree_sitter_xml_batch",
                    return_value=['<?xml version="1.0"?><translation_unit/>'],
                ) as m_batch,
            ):
                cuda_ast.parse_cuda_source(src)
                m_batch.assert_called_once()

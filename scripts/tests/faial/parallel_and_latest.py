"""Per-access UA, 0017/0018/0014/0010, parallel jobs, fail-fast, and 108..110 regressions."""
from __future__ import annotations

import json

from ..fixtures import load_fixture
from ..helpers import DIAG, run_diag


class FaialParallelAndLatestMixin:
    def test_103_per_access_ua_smem_mixed_width_1b_and_mode_all_sync_and_audit_cost(self) -> None:
        from gpu_diag_lib.audit_tool import audit_binary_and_sources
        from gpu_diag_lib.faial_tool import run_faial

        # 1) SMEM + loop kernel with 8x strided global read MUST be caught by per-access UA (previously blind when smem_decl_count > 0)
        cu_smem_ua = self.td / "k_smem_ua.cu"
        cu_smem_ua.write_text(
            load_fixture("faial/parallel_and_latest/test_103_per_access_ua_smem_mixed_width_1b_and_m.cu"),
            encoding="utf-8",
        )
        r_smem = run_faial(cu_smem_ua, mode="all", block_dim="32", strict_cost=True)
        self.assertFalse(r_smem["passed"], r_smem)
        self.assertEqual(r_smem["cost"]["ua"]["verdict"], "UNCOALESCED", r_smem["cost"]["ua"])
        self.assertEqual((r_smem.get("sync") or {}).get("verdict"), "PASS", r_smem.get("sync"))
        self.assertTrue(any("FAIAL_COST_UA_UNCOALESCED" in w and "a@k_smem_ua.cu" in w for w in r_smem["cost_warnings"]), r_smem["cost_warnings"])

        # 2) Mixed uint4 (16B) + strided float (4B) MUST be caught (previously hidden by global_max_bytes=16)
        cu_mix = self.td / "k_mixed_ua.cu"
        cu_mix.write_text(
            load_fixture("faial/parallel_and_latest/test_103_per_access_ua_smem_mixed_width_1b_and_m_02.cu"),
            encoding="utf-8",
        )
        r_mix = run_faial(cu_mix, mode="ua", block_dim="32", strict_cost=True)
        self.assertFalse(r_mix["passed"], r_mix)
        self.assertEqual(r_mix["cost"]["ua"]["verdict"], "UNCOALESCED", r_mix["cost"]["ua"])
        self.assertGreaterEqual(r_mix["cost"]["ua"]["uncoalesced_kernels"][0]["overfetch_ratio"], 7.5)

        # 3) Coalesced 1B int8_t with symbolic uniform base (cost=2, access_bytes=1) MUST NOT false-fail
        cu_1b = self.td / "k_1b_coal.cu"
        cu_1b.write_text(
            "#include <cstdint>\n"
            "#include <cuda_runtime.h>\n"
            "__global__ void k_1b(const int8_t* a, int8_t* b, int off) {\n"
            "    int t = threadIdx.x;\n"
            "    b[off + t] = a[off + t];\n"
            "}\n",
            encoding="utf-8",
        )
        r_1b = run_faial(cu_1b, mode="ua", block_dim="32", strict_cost=True)
        self.assertTrue(r_1b["passed"], r_1b)
        self.assertEqual(r_1b["cost"]["ua"]["verdict"], "PASS", r_1b["cost"]["ua"])

        # 4) --mode all runs faial-sync on barrier kernels and catches divergent barrier
        cu_div = self.td / "k_div_bar.cu"
        cu_div.write_text(
            load_fixture("faial/parallel_and_latest/test_103_per_access_ua_smem_mixed_width_1b_and_m_03.cu"),
            encoding="utf-8",
        )
        r_div = run_faial(cu_div, mode="all", block_dim="64")
        self.assertFalse(r_div["passed"], r_div)
        self.assertEqual((r_div.get("sync") or {}).get("verdict"), "DIVERGENT", r_div.get("sync"))
        self.assertTrue(any("FAIAL_SYNC_DIVERGENT" in f for f in r_div["failures"]), r_div["failures"])

        # 5) audit --faial-cost catches proven uncoalesced access and fails pure_int_gate_passed
        aud = audit_binary_and_sources(src_dir=cu_smem_ua, run_faial_cost=True, block_threads=32)
        self.assertFalse(aud["pure_int_gate_passed"], aud["summary"])
        self.assertGreaterEqual(aud["summary"]["faial_cost_warning_count"], 1, aud["faial_cost_results"])

    def test_104_faial_0017_0018_0014_0010_and_inlined_ptrs(self) -> None:
        """Verify chezrd/faial@82ff4b8 fixes: 0017 uintptr_t, 0018 guarded *d_m_ptr + nullptr inline, 0014 POD struct return, 0010 native cvta wrap."""
        from gpu_diag_lib.docker_tool import docker_daemon_ready
        from gpu_diag_lib.faial_tool import run_faial

        if not docker_daemon_ready()[0]:
            self.skipTest("Docker daemon unavailable")

        # 1) 0017 + 0018 + inlined helper ptrs (both nullptr and live d_m_ptr) + 0014 POD struct return (var & aggregate)
        cu_ok = self.td / "k_faial_hardened_ok.cu"
        cu_ok.write_text(
            load_fixture("faial/parallel_and_latest/test_104_faial_0017_0018_0014_0010_and_inlined_p.cu"),
            encoding="utf-8",
        )
        r_ok = run_faial(cu_ok, mode="all", block_dim="64")
        self.assertTrue(r_ok["passed"], r_ok)
        self.assertEqual((r_ok.get("drf") or {}).get("verdict"), "PASS", r_ok.get("drf"))
        self.assertEqual((r_ok.get("sync") or {}).get("verdict"), "PASS", r_ok.get("sync"))

        # 2) Soundness negative checks: real race via returned struct + real barrier divergence on d_m_ptr[tid] MUST still be caught
        cu_neg = self.td / "k_faial_hardened_neg.cu"
        cu_neg.write_text(
            load_fixture("faial/parallel_and_latest/test_104_faial_0017_0018_0014_0010_and_inlined_p_02.cu"),
            encoding="utf-8",
        )
        r_neg_drf = run_faial(cu_neg, mode="drf", block_dim="64", kernel="k_neg_struct_race")
        self.assertFalse(r_neg_drf["passed"], r_neg_drf)
        self.assertEqual((r_neg_drf.get("drf") or {}).get("verdict"), "RACE", r_neg_drf.get("drf"))

        r_neg_sync = run_faial(cu_neg, mode="sync", block_dim="64", kernel="k_neg_dm_div")
        self.assertFalse(r_neg_sync["passed"], r_neg_sync)
        self.assertEqual((r_neg_sync.get("sync") or {}).get("verdict"), "DIVERGENT", r_neg_sync.get("sync"))

    def test_105_parallel_jobs_deterministic_faial_and_ptxas(self) -> None:
        """Verify resolve_jobs precedence and deterministic serial vs parallel parity for faial --mode all and ptxas-matrix."""
        import os

        from gpu_diag_lib.docker_tool import docker_daemon_ready, resolve_jobs
        from gpu_diag_lib.faial_tool import run_faial
        from gpu_diag_lib.ptxas_tool import run_ptxas_matrix

        prev_env = os.environ.get("GPU_TRIAGE_JOBS")
        try:
            os.environ.pop("GPU_TRIAGE_JOBS", None)
            self.assertEqual(resolve_jobs(3), 3)
            self.assertEqual(resolve_jobs(0), 1)
            self.assertEqual(resolve_jobs(-5), 1)
            self.assertGreaterEqual(resolve_jobs(None, default_cap=4), 1)
            self.assertLessEqual(resolve_jobs(None, default_cap=4), 4)
            os.environ["GPU_TRIAGE_JOBS"] = "2"
            self.assertEqual(resolve_jobs(None, default_cap=6), 2)
            self.assertEqual(resolve_jobs(5, default_cap=6), 5)
            os.environ["GPU_TRIAGE_JOBS"] = "not_an_int"
            self.assertGreaterEqual(resolve_jobs(None, default_cap=4), 1)
        finally:
            if prev_env is None:
                os.environ.pop("GPU_TRIAGE_JOBS", None)
            else:
                os.environ["GPU_TRIAGE_JOBS"] = prev_env

        cu = self.td / "k_par_det.cu"
        cu.write_text(
            load_fixture("faial/parallel_and_latest/test_105_parallel_jobs_deterministic_faial_and_p.cu"),
            encoding="utf-8",
        )

        if docker_daemon_ready()[0]:
            r1 = run_faial(cu, mode="all", block_dim="128", jobs=1)
            r4 = run_faial(cu, mode="all", block_dim="128", jobs=4)
            self.assertTrue(r1["passed"], r1)
            self.assertEqual(r1["passed"], r4["passed"])
            self.assertEqual(r1["kernels_analyzed"], r4["kernels_analyzed"])
            self.assertEqual(r1["warnings"], r4["warnings"])
            self.assertEqual(r1["notes"], r4["notes"])
            self.assertEqual(r1["failures"], r4["failures"])
            self.assertEqual(r1["cost_warnings"], r4["cost_warnings"])
            self.assertEqual((r1.get("drf") or {}).get("verdict"), (r4.get("drf") or {}).get("verdict"))
            self.assertEqual((r1.get("sync") or {}).get("verdict"), (r4.get("sync") or {}).get("verdict"))
            self.assertEqual(
                (r1.get("cost", {}).get("bc") or {}).get("max_numeric_cost"),
                (r4.get("cost", {}).get("bc") or {}).get("max_numeric_cost"),
            )
            self.assertEqual(
                (r1.get("cost", {}).get("ua") or {}).get("verdict"),
                (r4.get("cost", {}).get("ua") or {}).get("verdict"),
            )

        pm_archs = ["sm_80", "sm_86", "sm_89"]
        p1 = run_ptxas_matrix(cu, archs=pm_archs, jobs=1)
        p4 = run_ptxas_matrix(cu, archs=pm_archs, jobs=4)
        self.assertTrue(p1["passed"], p1)
        self.assertEqual(p1["passed"], p4["passed"])
        self.assertEqual(p1["failures"], p4["failures"])
        self.assertEqual([r["arch"] for r in p1["rows"]], pm_archs)
        self.assertEqual([r["arch"] for r in p4["rows"]], pm_archs)

        def _strip_timing(rows: list[dict]) -> list[dict]:
            return [{k: v for k, v in row.items() if k != "elapsed_ms"} for row in rows]

        self.assertEqual(_strip_timing(p1["rows"]), _strip_timing(p4["rows"]))

    def test_106_fail_fast_early_exit_faial_ptxas_and_cancel_event(self) -> None:
        """Verify resolve_fail_fast, run_cmd cancel_event immediate abort, and --fail-fast early exit in faial & ptxas-matrix."""
        import os
        import sys
        import threading
        import time

        from gpu_diag_lib.common import run_cmd
        from gpu_diag_lib.docker_tool import docker_daemon_ready, resolve_fail_fast
        from gpu_diag_lib.faial_tool import run_faial
        from gpu_diag_lib.ptxas_tool import run_ptxas_matrix

        prev_ff = os.environ.get("GPU_TRIAGE_FAIL_FAST")
        try:
            os.environ.pop("GPU_TRIAGE_FAIL_FAST", None)
            self.assertFalse(resolve_fail_fast(None))
            self.assertTrue(resolve_fail_fast(True))
            os.environ["GPU_TRIAGE_FAIL_FAST"] = "1"
            self.assertTrue(resolve_fail_fast(None))
            self.assertFalse(resolve_fail_fast(False))
            os.environ["GPU_TRIAGE_FAIL_FAST"] = "0"
            self.assertFalse(resolve_fail_fast(None))
        finally:
            if prev_ff is None:
                os.environ.pop("GPU_TRIAGE_FAIL_FAST", None)
            else:
                os.environ["GPU_TRIAGE_FAIL_FAST"] = prev_ff

        # 1) Active subprocess cancellation via cancel_event aborts a 30s sleep in < 2.5s
        ev = threading.Event()
        timer = threading.Timer(0.25, ev.set)
        timer.start()
        t0 = time.monotonic()
        try:
            res_c = run_cmd([sys.executable, "-c", "import time; time.sleep(30)"], timeout=30, cancel_event=ev)
        finally:
            timer.cancel()
        dt_c = time.monotonic() - t0
        self.assertLess(dt_c, 2.5, f"cancel_event took too long: {dt_c:.2f}s")
        self.assertNotEqual(res_c.returncode, 0)

        # 2) Pre-set cancel_event returns immediately without spawning
        t1 = time.monotonic()
        res_pre = run_cmd([sys.executable, "-c", "import time; time.sleep(30)"], timeout=30, cancel_event=ev)
        self.assertLess(time.monotonic() - t1, 0.2)
        self.assertEqual(res_pre.stderr, "CANCELLED")

        # 3) faial --mode all --fail-fast (serial j=1 and parallel j=2): cancels remaining modes cleanly
        if docker_daemon_ready()[0]:
            cu_race = self.td / "k_ff_race.cu"
            cu_race.write_text(
                load_fixture("faial/parallel_and_latest/test_106_fail_fast_early_exit_faial_ptxas_and_ca.cu"),
                encoding="utf-8",
            )
            r_ff1 = run_faial(cu_race, mode="all", block_dim="128", jobs=1, fail_fast=True)
            self.assertFalse(r_ff1["passed"])
            self.assertTrue(r_ff1["early_exit"], r_ff1)
            self.assertEqual(r_ff1["cancelled_modes"], ["bc", "ua"], r_ff1)
            self.assertEqual((r_ff1.get("drf") or {}).get("verdict"), "RACE")
            self.assertEqual((r_ff1.get("cost", {}).get("bc") or {}).get("verdict"), "CANCELLED")
            self.assertEqual((r_ff1.get("cost", {}).get("ua") or {}).get("verdict"), "CANCELLED")

            r_ff2 = run_faial(cu_race, mode="all", block_dim="128", jobs=2, fail_fast=True)
            self.assertFalse(r_ff2["passed"])
            self.assertEqual((r_ff2.get("drf") or {}).get("verdict"), "RACE")
            self.assertFalse(any("TIMEOUT" in f or "ERROR" in f for f in r_ff2["failures"]), r_ff2["failures"])

        # 4) ptxas-matrix --fail-fast (j=1 and j=2) on broken kernel cancels remaining archs without CancelledError
        cu_bad = self.td / "k_ff_bad.cu"
        cu_bad.write_text("__global__ void k_bad() { syntax_error_here }\n", encoding="utf-8")
        pm_archs = ["sm_80", "sm_86", "sm_89", "sm_120a"]
        p_ff1 = run_ptxas_matrix(cu_bad, archs=pm_archs, jobs=1, fail_fast=True)
        self.assertFalse(p_ff1["passed"])
        self.assertTrue(p_ff1["early_exit"], p_ff1)
        self.assertEqual(p_ff1["cancelled_archs"], ["sm_86", "sm_89", "sm_120a"], p_ff1)
        self.assertEqual(len(p_ff1["rows"]), 1)

        p_ff2 = run_ptxas_matrix(cu_bad, archs=pm_archs, jobs=2, fail_fast=True)
        self.assertFalse(p_ff2["passed"])
        self.assertTrue(p_ff2["early_exit"], p_ff2)
        self.assertGreaterEqual(len(p_ff2["cancelled_archs"]), 1, p_ff2)
        self.assertGreaterEqual(len(p_ff2["failures"]), 1, p_ff2)

    def test_107_codegen_batch_parallel_and_fail_fast(self) -> None:
        """Verify `codegen --quants ... --out-dir ... -j 2 [--fail-fast]` preserves quant order, emits files, and handles early exit."""
        out_dir = self.td / "cg_batch_out"
        j_ok = self.td / "cg_batch_ok.json"
        r_ok = run_diag(
            "codegen", "--op", "imma", "--sm", "sm_89",
            "--quants", "int8,lut16", "--out-dir", str(out_dir),
            "--no-verify", "-j", "2", "--json-out", str(j_ok), check=False,
        )
        self.assertEqual(r_ok.returncode, 0, r_ok.stdout + r_ok.stderr)
        d_ok = json.loads(j_ok.read_text(encoding="utf-8"))
        self.assertTrue(d_ok["passed"], d_ok)
        self.assertEqual([r["quant"] for r in d_ok["rows"]], ["int8", "lut16"])
        self.assertTrue((out_dir / "imma_int8.cu").is_file())
        self.assertTrue((out_dir / "imma_lut16.cu").is_file())

        # Fail-fast on invalid first quant with -j 1 cancels remaining quants cleanly
        j_ff = self.td / "cg_batch_ff.json"
        r_ff = run_diag(
            "codegen", "--op", "imma", "--sm", "sm_89",
            "--quants", "nonexistent_quant_xyz,int8,lut16", "--out-dir", str(out_dir),
            "--no-verify", "-j", "1", "--fail-fast", "--json-out", str(j_ff), check=False,
        )
        self.assertEqual(r_ff.returncode, 1, r_ff.stdout + r_ff.stderr)
        d_ff = json.loads(j_ff.read_text(encoding="utf-8"))
        self.assertFalse(d_ff["passed"])
        self.assertTrue(d_ff["early_exit"], d_ff)
        self.assertEqual(d_ff["failed_quants"], ["nonexistent_quant_xyz"])
        self.assertEqual(d_ff["cancelled_quants"], ["int8", "lut16"])

    def test_108_streamk_stage1_full_faial_all_no_bypass(self) -> None:
        """Verify Stream-K Stage-1 passes full faial --mode all (DRF/SYNC/BC/UA) with zero bypass."""
        cg_src = (DIAG.parent / "gpu_diag_lib" / "codegen_tool.py").read_text(encoding="utf-8")
        self.assertNotIn("SKIP_FAIAL_EFF_MAX_NODES_512", cg_src)

        from gpu_diag_lib.codegen_tool import run_codegen
        from gpu_diag_lib.docker_tool import docker_daemon_ready

        if not docker_daemon_ready()[0]:
            self.skipTest("Docker daemon not available")
        out_cu = self.td / "imma_int8_streamk.cu"
        res = run_codegen(
            op="imma",
            sm="sm_89",
            quant="int8",
            m_dim=640,
            n_dim=4096,
            k_dim=1024,
            split_k="streamk",
            sm_count=34,
            out_path=out_cu,
            verify=True,
        )
        self.assertTrue(res.get("passed"), msg=json.dumps(res, indent=2)[:2000])
        chosen = next((a for a in (res.get("attempts") or []) if a.get("passed")), None)
        self.assertIsNotNone(chosen, res)
        fai = chosen.get("faial") or {}
        self.assertTrue(fai.get("passed"), fai)
        self.assertEqual(fai.get("drf"), "PASS", fai)
        self.assertEqual(fai.get("sync"), "PASS", fai)
        self.assertEqual(fai.get("bc_max"), 0, fai)
        self.assertEqual(fai.get("ua_verdict"), "PASS", fai)
        notes = res.get("notes") or []
        self.assertFalse(any("faial drf/sync/ua skipped" in n for n in notes), notes)

    def test_109_ua_symbolic_2d_stride_no_simulate_warning(self) -> None:
        """Verify UA simulates 2D symbolic-stride tiles without `-p N=...` and emits zero `could not simulate cost` warnings."""
        from gpu_diag_lib.docker_tool import docker_daemon_ready
        from gpu_diag_lib.faial_tool import run_faial

        if not docker_daemon_ready()[0]:
            self.skipTest("Docker daemon not available")
        cu = self.td / "k_ua_sym_2d.cu"
        cu.write_text(
            load_fixture("faial/parallel_and_latest/test_109_ua_symbolic_2d_stride_no_simulate_warni.cu"),
            encoding="utf-8",
        )
        # Deliberately omit `-p N=...` — symbolic 2D stride MUST simulate cleanly without warnings
        res = run_faial(cu, mode="ua", block_dim="128", strict_cost=True)
        self.assertTrue(res.get("passed"), msg=json.dumps(res, indent=2)[:2000])
        ua = (res.get("cost") or {}).get("ua") or {}
        self.assertEqual(ua.get("verdict"), "PASS", ua)
        self.assertEqual(res.get("cost_warning_count"), 0, res.get("cost_warnings"))
        self.assertFalse(
            any("could not simulate" in str(w) for w in (ua.get("warnings") or [])),
            ua,
        )

    def test_110_partial_conjunctive_divergence_bc_and_ua(self) -> None:
        """Verify Vectorized.restrict_evaluable keeps lane guards under symbolic loop guards (BC=0 on -1 sentinel)."""
        from gpu_diag_lib.docker_tool import docker_daemon_ready
        from gpu_diag_lib.faial_tool import run_faial

        if not docker_daemon_ready()[0]:
            self.skipTest("Docker daemon not available")
        cu = self.td / "k_partial_div_minus1.cu"
        cu.write_text(
            load_fixture("faial/parallel_and_latest/test_110_partial_conjunctive_divergence_bc_and_u.cu"),
            encoding="utf-8",
        )
        res = run_faial(cu, mode="all", block_dim="256", params=["n_dim=128"], strict_cost=True)
        self.assertTrue(res.get("passed"), msg=json.dumps(res, indent=2)[:2000])
        self.assertEqual((res.get("drf") or {}).get("verdict"), "PASS")
        self.assertEqual((res.get("sync") or {}).get("verdict"), "PASS")
        bc = (res.get("cost") or {}).get("bc") or {}
        self.assertEqual(bc.get("verdict"), "PASS", bc)
        self.assertEqual(bc.get("max_numeric_cost"), 0, bc)
        self.assertEqual(bc.get("approx_only_count"), 0, bc)

    def test_111_warp_uniform_tid_div_and_clamped_2d_ua_fast(self) -> None:
        """Verify faial 813a640 classifies wid=tid>>5 ternary row pointers as uniform and simulates clamped 2D tiles fast."""
        import time

        from gpu_diag_lib.docker_tool import docker_daemon_ready
        from gpu_diag_lib.faial_tool import run_faial

        if not docker_daemon_ready()[0]:
            self.skipTest("Docker daemon not available")
        cu = self.td / "k_q3k_ua_fast.cu"
        cu.write_text(
            load_fixture("faial/parallel_and_latest/test_111_warp_uniform_tid_div_and_clamped_2d_ua_.cu"),
            encoding="utf-8",
        )
        t0 = time.monotonic()
        res = run_faial(cu, mode="all", block_dim="256", strict_cost=True, timeout_secs=15)
        elapsed = time.monotonic() - t0
        self.assertTrue(res.get("passed"), msg=json.dumps(res, indent=2)[:2000])
        self.assertLess(elapsed, 10.0, f"UA regressed to slow Z3 fallback: {elapsed:.2f}s")
        self.assertEqual((res.get("drf") or {}).get("verdict"), "PASS")
        self.assertIsNone(res.get("sync"))
        self.assertEqual(((res.get("cost") or {}).get("bc") or {}).get("verdict"), "PASS")
        ua = (res.get("cost") or {}).get("ua") or {}
        self.assertEqual(ua.get("verdict"), "PASS", ua)
        self.assertEqual(res.get("cost_warning_count"), 0, res.get("cost_warnings"))

    def test_112_cvta_bitop_aligned_unaligned_and_multi_return_struct(self) -> None:
        """Verify faial e7805c2: cvta ^32u on aligned 3D/2D SMEM is DRF+BC=0, unaligned/cross-slot/alias races are caught, and multi-return POD structs work."""
        from gpu_diag_lib.docker_tool import docker_daemon_ready
        from gpu_diag_lib.faial_tool import run_faial

        if not docker_daemon_ready()[0]:
            self.skipTest("Docker daemon not available")
        cu = self.td / "k_cvta_bitop_contract.cu"
        cu.write_text(
            load_fixture("faial/parallel_and_latest/test_112_cvta_bitop_aligned_unaligned_and_multi_.cu"),
            encoding="utf-8",
        )
        for kn, params in (("ok_3d_smem_xor32", ["n_steps=2"]), ("ok_2d_flat_smem_xor32", ["n_steps=4"])):
            res = run_faial(cu, mode="all", block_dim="256", kernel=kn, params=params, timeout_secs=20)
            self.assertEqual((res.get("drf") or {}).get("verdict"), "PASS", (kn, res))
            bc = (res.get("cost") or {}).get("bc") or {}
            self.assertEqual(bc.get("verdict"), "PASS", (kn, bc))
            self.assertEqual(bc.get("max_numeric_cost"), 0, (kn, bc))
        for kn in (
            "bad_unaligned_stride48_xor32",
            "bad_unaligned_slot144_xor16",
            "bad_cond_ptr_alias_stride48_xor32",
            "bad_xor4096_cross_slot",
            "bad_multi_return_pod_struct_race",
        ):
            res = run_faial(cu, mode="drf", block_dim="32", kernel=kn, timeout_secs=15)
            self.assertEqual((res.get("drf") or {}).get("verdict"), "RACE", (kn, res))
        res_ok_pod = run_faial(
            cu,
            mode="drf",
            block_dim="256",
            kernel="ok_multi_return_pod_struct",
            params=["grid_m=16", "grid_n=16"],
            timeout_secs=15,
        )
        self.assertEqual((res_ok_pod.get("drf") or {}).get("verdict"), "PASS", res_ok_pod)

"""Live capture, KV/splitkv, stall ratios, graph trace, and SASS conflicts."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
import unittest
from pathlib import Path

from gpu_diag_lib.ptxas_tool import nvcc_arch_flags

from ..fixtures import load_fixture
from ..helpers import DIAG, _detect_local_gpu_arch, run_diag


class LiveAndStallsMixin:
    # 20. ncu-capture auto-translates C++ templates `<64, true>` -> NCU `(int)64, (bool)1` and fails closed on 0 matches
    @unittest.skipUnless(shutil.which("nvcc") and shutil.which("ncu"), "Requires nvcc + ncu")
    def test_20_ncu_capture_template_regex_and_live_silicon(self) -> None:
        gpu_arch = _detect_local_gpu_arch()
        if not gpu_arch:
            self.skipTest("No live NVIDIA GPU detected")
        cu = self.td / "tpl_k.cu"
        cu.write_text(
            load_fixture("triage/live_and_stalls/test_20_ncu_capture_template_regex_and_live_sili.cu"),
            encoding="utf-8",
        )
        exe = self.td / "tpl_k"
        subprocess.run(["nvcc", *nvcc_arch_flags(gpu_arch), "-lineinfo", str(cu), "-o", str(exe)], capture_output=True, text=True, check=True)

        # 1) Live capture of templated kernel using natural C++ syntax `k_tpl_demo<64, true>`
        out_base = self.td / "cap_tpl64"
        res = run_diag(
            "ncu-capture", "-o", str(out_base), "-k", "k_tpl_demo<64, true>",
            "--metrics", "gpu__time_duration.sum", "-c", "1", "--", str(exe),
            check=False,
        )
        if res.returncode != 0 and ("sudo" in res.stderr or "ERR_NVGPUCTRPERM" in res.stderr or "NoNewPrivs" in res.stderr):
            self.skipTest(f"sudo -n ncu unavailable: {res.stderr[:160]}")
        self.assertEqual(res.returncode, 0, msg=res.stderr + "\n" + res.stdout)
        cap = json.loads(res.stdout)
        rep_p = Path(cap["report_path"])
        self.assertTrue(rep_p.exists())
        # Verify the captured report contains the exact `<64, 1>` specialization and not `<32, 0>`
        ncu_j = self.td / "cap_tpl64.json"
        run_diag("ncu", str(rep_p), "--out", str(ncu_j))
        nd = json.loads(ncu_j.read_text(encoding="utf-8"))
        self.assertEqual(nd["kernel_count"], 1)
        self.assertIn("64", nd["kernels"][0]["short_name"])
        self.assertNotIn("32", nd["kernels"][0]["short_name"])

        # 2) Non-existent specialization MUST fail closed (exit != 0) and print closest launched demangled names
        r_miss = run_diag(
            "ncu-capture", "-o", str(self.td / "cap_miss"), "-k", "k_tpl_demo<999, true>",
            "--metrics", "gpu__time_duration.sum", "-c", "1", "--", str(exe),
            check=False,
        )
        self.assertNotEqual(r_miss.returncode, 0)
        self.assertIn("No kernels were profiled", r_miss.stderr)
        self.assertIn("k_tpl_demo<(int)64, (bool)1>", r_miss.stderr)

    # 29. Cross-process gpu_lock + bimodality & robust_cv gate
    def test_29_gpu_lock_contention_and_bimodal_robust_cv_gate(self) -> None:
        sys.path.insert(0, str(DIAG.parent))
        from gpu_diag_lib import capture as cap_mod
        from gpu_diag_lib.common import gpu_lock, robust_cv_and_bimodality

        # 1) Real cross-process fcntl.flock exclusion
        ready_file = self.td / "holder_ready"
        holder_code = (
            "import sys, time\n"
            "from pathlib import Path\n"
            f"sys.path.insert(0, {str(DIAG.parent)!r})\n"
            "from gpu_diag_lib.common import gpu_lock\n"
            f"with gpu_lock(gpu=99, lock_dir=Path({str(self.td)!r})):\n"
            f"    Path({str(ready_file)!r}).write_text('1')\n"
            "    time.sleep(0.30)\n"
        )
        proc = subprocess.Popen([sys.executable, "-c", holder_code])
        try:
            deadline = time.monotonic() + 5.0
            while not ready_file.is_file() and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertTrue(ready_file.is_file(), "Lock holder subprocess failed to acquire lock")
            t0 = time.monotonic()
            with gpu_lock(gpu=99, lock_dir=self.td):
                waited = time.monotonic() - t0
            self.assertGreaterEqual(waited, 0.22, f"Expected cross-process lock wait >=0.22s, got {waited:.3f}s")
        finally:
            proc.wait(timeout=5)

        # 2) Unimodal vs bimodal robust_cv_and_bimodality
        uni = robust_cv_and_bimodality([10.01, 10.02, 10.00, 10.03])
        self.assertFalse(uni["bimodal"])
        self.assertLess(uni["robust_cv_pct"], 0.3)

        bi = robust_cv_and_bimodality([10.0, 10.1, 10.2, 12.5, 12.6, 12.7])
        self.assertTrue(bi["bimodal"])
        self.assertIsNotNone(bi["clusters"])
        self.assertAlmostEqual(bi["clusters"]["low_median"], 10.1, places=3)
        self.assertAlmostEqual(bi["clusters"]["high_median"], 12.6, places=3)

        # 3) capture_nsys emits BIMODAL_REGIME_DETECTED and trips cv_gate_passed=False on --max-cv
        orig_find = cap_mod.find_nvidia_bin
        orig_run = cap_mod.run_cmd
        fake_scores = iter([10.0, 10.1, 12.6, 12.7])
        try:
            cap_mod.find_nvidia_bin = lambda _n: "nsys"
            def _fake_run(argv, timeout=300):
                out_idx = argv.index("-o") + 1
                Path(argv[out_idx]).with_suffix(".nsys-rep").write_bytes(b"fake")
                return subprocess.CompletedProcess(argv, 0, "", "")
            cap_mod.run_cmd = _fake_run
            def _fake_analyze(_p, **_kw):
                sc = next(fake_scores)
                return {
                    "kind": "nsys",
                    "gpu": {"name": "Fake", "sm_count": 34, "bw_gb_s": 288.0, "vram_gb": 16.0},
                    "summary": {"window_ms": sc, "gpu_busy_ms": sc, "gpu_idle_ms": 0.0, "gpu_idle_pct": 0.0,
                                "total_kernel_launches": 1, "distinct_kernels": 1, "h2d_calls": 0, "d2h_calls": 0,
                                "d2d_calls": 0, "pageable_memcpy_calls": 0},
                    "kernels": [], "idle_gap_chains": [], "warnings": [],
                }
            res_cap = cap_mod.capture_nsys(
                self.td / "bimodal_run",
                ["echo", "hi"],
                analyze_nsys_fn=_fake_analyze,
                best_of=4,
                max_cv_pct=3.0,
                use_gpu_lock=False,
            )
            self.assertTrue(res_cap["capture"]["bimodal"])
            self.assertFalse(res_cap["capture"]["cv_gate_passed"])
            self.assertTrue(any("BIMODAL_REGIME_DETECTED" in w for w in res_cap["warnings"]))
            self.assertTrue(any("CV_GATE_FAILED" in w for w in res_cap["warnings"]))
        finally:
            cap_mod.find_nvidia_bin = orig_find
            cap_mod.run_cmd = orig_run

    def test_62_capture_timeout_kills_process_group_and_reports_partial_output_cleanly(self) -> None:
        # Contract (session 1d74c3d0 task-1071 regression):
        # 1) `run_cmd(..., timeout=...)` MUST spawn in its own process group and kill the ENTIRE process group on
        #    TimeoutExpired (so hung child GPU processes under `nsys`/`ncu` are never orphaned on GPU0) while
        #    preserving partial stdout/stderr for diagnosis.
        # 2) `nsys-capture` MUST expose `--timeout` and `--cuda-graph-trace` (`ncu-capture` MUST expose `--timeout`).
        # 3) On timeout, `gpu_diag.py nsys-capture` MUST exit 1 with `[gpu_diag] ERROR:`, NO Python `Traceback`,
        #    include the target's partial output before hang, and mention `--timeout`.
        import time

        from gpu_diag_lib.common import run_cmd

        # 1) Direct process-group kill + partial stdout preservation test on `run_cmd`
        pid_file = self.td / "grandchild.pid"
        hang_sh = self.td / "hang_parent.sh"
        hang_sh.write_text(
            "#!/bin/sh\n"
            "sleep 60 &\n"
            f"echo $! > '{pid_file}'\n"
            "echo 'BEFORE_HANG_MARKER'\n"
            "wait\n",
            encoding="utf-8",
        )
        hang_sh.chmod(0o755)
        with self.assertRaises(subprocess.TimeoutExpired) as ctx:
            run_cmd([str(hang_sh)], timeout=1)
        out_raw = ctx.exception.output or b""
        out_str = out_raw.decode("utf-8", errors="replace") if isinstance(out_raw, bytes) else str(out_raw)
        self.assertIn("BEFORE_HANG_MARKER", out_str, f"Partial stdout lost on TimeoutExpired: {out_str!r}")
        self.assertTrue(pid_file.is_file(), "Grandchild PID file not written before timeout")
        gpid = int(pid_file.read_text(encoding="utf-8").strip())
        # Give kernel a tiny moment to reap killed process group
        alive = True
        for _ in range(20):
            try:
                os.kill(gpid, 0)
                time.sleep(0.05)
            except ProcessLookupError:
                alive = False
                break
        if alive:
            try:
                os.kill(gpid, 9)
            except OSError:
                pass
        self.assertFalse(alive, f"Grandchild PID {gpid} survived run_cmd timeout (orphaned process leak!)")

        # 2) CLI flags `--timeout` and `--cuda-graph-trace` exposed on `nsys-capture` and `--timeout` on `ncu-capture`
        h_nsys = run_diag("nsys-capture", "--help")
        self.assertIn("--timeout", h_nsys.stdout)
        self.assertIn("--cuda-graph-trace", h_nsys.stdout)
        h_ncu = run_diag("ncu-capture", "--help")
        self.assertIn("--timeout", h_ncu.stdout)

    @unittest.skipUnless(shutil.which("nsys"), "Requires nsys")
    def test_62b_nsys_capture_timeout_cli_live(self) -> None:
        r_to = run_diag(
            "nsys-capture",
            "-o", str(self.td / "to_cap"),
            "--timeout", "2",
            "--cuda-graph-trace", "graph",
            "--no-gpu-lock",
            "--",
            sys.executable, "-u", "-c", "import time; print('TARGET_HUNG_HERE', flush=True); time.sleep(30)",
            check=False,
        )
        self.assertEqual(r_to.returncode, 1, f"Expected exit 1 on timeout:\n{r_to.stdout}\n{r_to.stderr}")
        self.assertNotIn("Traceback", r_to.stderr, f"Raw Python traceback leaked on timeout:\n{r_to.stderr}")
        self.assertIn("timed out after 2s", r_to.stderr)
        self.assertIn("TARGET_HUNG_HERE", r_to.stderr)
        self.assertIn("--timeout", r_to.stderr)

    def test_63_ncu_kv_gqa_multi_read_and_stage2_splitkv_merge_underfilled(self) -> None:
        # Contract (Requirement 1):
        # 1) Attention kernel with `grid_x > 1` AND `dram_bytes_read > 1.5 * theoretical_kv_bytes` -> HIGH
        #    `KV_GQA_MULTI_READ` with forced KB binding `multiquery-imma-single-kv-read` (non-floor defect!).
        # 2) `reduce`/`merge` kernel with `grid < sm_count` (`waves < 1.0`) -> MEDIUM `STAGE2_SPLITKV_MERGE_UNDERFILLED`
        #    with forced KB binding `split-kv-makespan-heuristic-and-warp-parallel-merge`.
        # 3) Clean 1-READ CTA (`grid_x == 1`) and full-SM merge (`grid >= sm_count`, `waves >= 1.0`) MUST NOT trigger.
        ncu_csv = self.td / "attn_defects.csv"
        ncu_csv.write_text(
            load_fixture("triage/live_and_stalls/test_63_ncu_kv_gqa_multi_read_and_stage2_splitkv.csv"),
            encoding="utf-8",
        )
        ncu_j = self.td / "attn_defects_ncu.json"
        run_diag("ncu", str(ncu_csv), "--kv-bytes", "16000000", "--out", str(ncu_j))
        nd = json.loads(ncu_j.read_text(encoding="utf-8"))
        by_k = {k["short_name"]: k for k in nd["kernels"]}
        p0 = {d["pattern"]: d for d in by_k["k_attn_verify_k5v5_splitkv"]["diagnoses"]}
        p1 = {d["pattern"]: d for d in by_k["k_attn_splitkv_reduce_v2"]["diagnoses"]}
        p2 = {d["pattern"]: d for d in by_k["k_attn_1read_shared_cta"]["diagnoses"]}
        p3 = {d["pattern"]: d for d in by_k["k_attn_splitkv_merge_wide"]["diagnoses"]}

        self.assertIn("KV_GQA_MULTI_READ", p0, p0)
        self.assertEqual(p0["KV_GQA_MULTI_READ"]["severity"], "HIGH")
        self.assertIn("STAGE2_SPLITKV_MERGE_UNDERFILLED", p1, p1)
        self.assertEqual(p1["STAGE2_SPLITKV_MERGE_UNDERFILLED"]["severity"], "MEDIUM")
        self.assertNotIn("KV_GQA_MULTI_READ", p2, "grid_x==1 1-READ CTA must NOT trigger KV_GQA_MULTI_READ")
        self.assertNotIn("STAGE2_SPLITKV_MERGE_UNDERFILLED", p3, "grid>=sm_count merge must NOT trigger underfilled")

        # Triage must surface both patterns and force-bind the exact KB recipes
        tdir = self.td / "triage_kv"
        run_diag("triage", "--ncu", str(ncu_j), "--out-dir", str(tdir))
        mf = json.loads((tdir / "diag_manifest.json").read_text(encoding="utf-8"))
        adv = json.loads((tdir / "diag_advice.json").read_text(encoding="utf-8"))
        f_kv = [f for f in mf["findings"] if "KV_GQA_MULTI_READ" in json.dumps(f)]
        f_mg = [f for f in mf["findings"] if "STAGE2_SPLITKV_MERGE_UNDERFILLED" in json.dumps(f)]
        self.assertTrue(f_kv, mf["findings"])
        self.assertTrue(f_mg, mf["findings"])
        self.assertIn("multiquery-imma-single-kv-read", f_kv[0].get("recommended_recipes", {}).get("try", []))
        self.assertIn("split-kv-makespan-heuristic-and-warp-parallel-merge", f_mg[0].get("recommended_recipes", {}).get("try", []))
        plan_ids = [a["id"] for a in adv.get("top_action_plan", [])]
        self.assertIn("multiquery-imma-single-kv-read", plan_ids)
        self.assertIn("split-kv-makespan-heuristic-and-warp-parallel-merge", plan_ids)

    def test_64_cost_fit_prompt_length_vs_decode_context_gate(self) -> None:
        # Contract (Requirement 2):
        # `cost-fit --nsys ... --short-prompt-long-decode <diag.json>` MUST fail closed (exit 1) when a short-prompt
        # long-decode trace (N_TOK <= 256, pos >= 16K) skips BMMA-KV pre-filter (`PROMPT_LEN_HARDCODE_BMMA_SKIP`)
        # or collapses Split-KV grid (`PROMPT_LEN_HARDCODE_SPLITS_COLLAPSE`) relative to the matching long-prompt trace.
        def _mk_nsys(path: Path, ms_r: float, bmma_calls: int, attn_grid: int) -> None:
            kernels = [
                {"short_name": "k_attn_decode_k5v5_splitkv", "calls": 64, "total_ms": round(ms_r * 0.4, 3), "avg_us": round(ms_r * 6.25, 2), "grid_max": attn_grid, "block_threads": 256, "regs": 64, "pct_kernel_time": 40.0, "flags": []},
                {"short_name": "k_gemm_trit_s8_imma", "calls": 192, "total_ms": round(ms_r * 0.5, 3), "avg_us": 20.0, "grid_max": 128, "block_threads": 256, "regs": 96, "pct_kernel_time": 50.0, "flags": []},
            ]
            if bmma_calls > 0:
                kernels.append({"short_name": "k_27b_bmma_kv_score_pages", "calls": bmma_calls, "total_ms": 0.4, "avg_us": 12.0, "grid_max": 32, "block_threads": 128, "regs": 48, "pct_kernel_time": 4.0, "flags": []})
            payload = {
                "kind": "nsys",
                "source": str(path),
                "gpu": {"name": "RTX 4060 Ti", "sm_count": 34, "bw_gb_s": 288.0, "vram_gb": 16.0},
                "summary": {"window_ms": ms_r * 10, "gpu_busy_ms": ms_r * 9.8, "gpu_idle_ms": ms_r * 0.2, "gpu_idle_pct": 2.0, "rounds": 10, "ms_per_round": ms_r, "total_kernel_launches": 256 + bmma_calls, "distinct_kernels": len(kernels), "h2d_calls": 0, "d2h_calls": 0, "d2d_calls": 0, "pageable_memcpy_calls": 0},
                "kernels": kernels,
                "idle_gap_chains": [],
                "warnings": [],
            }
            path.write_text(json.dumps(payload), encoding="utf-8")

        d4 = self.td / "cf_4k.json"
        d16 = self.td / "cf_16k.json"
        d64 = self.td / "cf_64k.json"
        d_bad_short = self.td / "cf_short_16k_bug.json"
        d_good_short = self.td / "cf_short_16k_ok.json"
        _mk_nsys(d4, 12.0, bmma_calls=0, attn_grid=32)
        _mk_nsys(d16, 18.0, bmma_calls=32, attn_grid=64)
        _mk_nsys(d64, 34.0, bmma_calls=32, attn_grid=128)
        # Buggy short prompt (138 + 16K decode): N_TOK guard skipped BMMA (0 calls) and collapsed grid 64 -> 16!
        _mk_nsys(d_bad_short, 28.0, bmma_calls=0, attn_grid=16)
        # Fixed short prompt: BMMA active (32 calls) and grid_max=64 matching 16K long-prompt!
        _mk_nsys(d_good_short, 18.4, bmma_calls=32, attn_grid=64)

        r_bad = run_diag(
            "cost-fit", "--nsys", f"4={d4}", f"16={d16}", f"64={d64}",
            "--x-name", "ctx_k",
            "--short-prompt-long-decode", str(d_bad_short),
            "--decode-pos", "16",
            check=False,
        )
        self.assertEqual(r_bad.returncode, 1, f"Expected fail-closed exit 1 on short-prompt bug:\n{r_bad.stdout}")
        rep_bad = json.loads(r_bad.stdout)
        self.assertFalse(rep_bad["sweep_valid"])
        self.assertEqual(rep_bad["prompt_vs_decode_gate"], "FAIL")
        self.assertTrue(any("PROMPT_LEN_HARDCODE_BMMA_SKIP" in w for w in rep_bad.get("warnings", [])), rep_bad)
        self.assertTrue(any("PROMPT_LEN_HARDCODE_SPLITS_COLLAPSE" in w for w in rep_bad.get("warnings", [])), rep_bad)

        r_ok = run_diag(
            "cost-fit", "--nsys", f"4={d4}", f"16={d16}", f"64={d64}",
            "--x-name", "ctx_k",
            "--short-prompt-long-decode", str(d_good_short),
            "--decode-pos", "16",
            check=False,
        )
        self.assertEqual(r_ok.returncode, 0, f"Expected PASS on healthy short-prompt long-decode:\n{r_ok.stdout}")
        rep_ok = json.loads(r_ok.stdout)
        self.assertTrue(rep_ok["sweep_valid"])
        self.assertEqual(rep_ok["prompt_vs_decode_gate"], "PASS")

        # Without `--short-prompt-long-decode` on a context sweep, emits advisory NOT_VERIFIED without breaking rc=0
        r_nv = run_diag("cost-fit", "--nsys", f"4={d4}", f"16={d16}", f"64={d64}", "--x-name", "ctx_k")
        rep_nv = json.loads(r_nv.stdout)
        self.assertEqual(rep_nv.get("prompt_vs_decode_gate"), "NOT_VERIFIED")

    # 79. NCU 2025/2026 derived warp-stall pct from 18 per_issue_active ratios + pcsamp + partial-metrics guard
    def test_79_ncu_derived_stall_pct_from_issue_active_ratios_and_partial_guard(self) -> None:
        reasons = [
            "barrier", "branch_resolving", "dispatch_stall", "drain", "imc_miss",
            "lg_throttle", "long_scoreboard", "math_pipe_throttle", "membar",
            "mio_throttle", "misc", "no_instruction", "not_selected", "selected",
            "short_scoreboard", "sleeping", "tex_throttle", "wait",
        ]
        # Case 1: Real NCU 2026 --set full distribution (no legacy *_per_warp_active.pct)
        # mio_throttle=0.287369 / 21.578807 = 1.33%, pcsamp=180 / 7312 = 2.46%
        full_ratios = {
            "barrier": 1.498366, "branch_resolving": 0.221571, "dispatch_stall": 0.052045,
            "drain": 0.050825, "imc_miss": 0.098097, "lg_throttle": 0.648439,
            "long_scoreboard": 9.371778, "math_pipe_throttle": 4.604006, "membar": 0.0,
            "mio_throttle": 0.287369, "misc": 0.000361, "no_instruction": 0.049436,
            "not_selected": 0.294303, "selected": 0.999999, "short_scoreboard": 0.788138,
            "sleeping": 0.0, "tex_throttle": 0.0, "wait": 2.614074,
        }
        pcs_reasons = [r if r != "no_instruction" else "no_instructions" for r in reasons]
        full_pcs = {
            "barrier": 546, "branch_resolving": 65, "dispatch_stall": 16, "drain": 22,
            "imc_miss": 29, "lg_throttle": 234, "long_scoreboard": 3352,
            "math_pipe_throttle": 1377, "membar": 0, "mio_throttle": 180, "misc": 1,
            "no_instructions": 25, "not_selected": 94, "selected": 330,
            "short_scoreboard": 230, "sleeping": 0, "tex_throttle": 0, "wait": 811,
        }
        cols = (
            ["ID", "Kernel Name", "Grid Size", "Block Size", "CC", "gpu__time_duration.sum"]
            + [f"smsp__average_warps_issue_stalled_{r}_per_issue_active.ratio" for r in reasons]
            + [f"smsp__pcsamp_warps_issue_stalled_{r}" for r in pcs_reasons]
            + [f"smsp__pcsamp_warps_issue_stalled_{r}_not_issued" for r in pcs_reasons]
        )
        units = ["", "", "", "", "", "us"] + ["inst"] * len(reasons) + ["warp"] * (2 * len(pcs_reasons))
        # Row 0: low MIO (1.33%), Row 1: high MIO (3.0/20.0 = 15.0%), Row 2: high ratio 1.6 but low pct (1.6/32.0 = 5.0% -> must NOT false-fire MIO_THROTTLED!)
        r0 = (
            ["0", "void k_low_mio(int*)", "(64, 1, 1)", "(256, 1, 1)", "8.9", "100.0"]
            + [str(full_ratios[r]) for r in reasons]
            + [str(full_pcs[r]) for r in pcs_reasons]
            + [str(full_pcs[r]) for r in pcs_reasons]
        )
        hi_ratios = dict.fromkeys(reasons, 0.0)
        hi_ratios.update({"selected": 1.0, "mio_throttle": 3.0, "long_scoreboard": 10.0, "wait": 6.0})
        r1 = (
            ["1", "void k_high_mio(int*)", "(64, 1, 1)", "(256, 1, 1)", "8.9", "120.0"]
            + [str(hi_ratios[r]) for r in reasons]
            + ["0"] * (2 * len(pcs_reasons))
        )
        hi_warps_ratios = dict.fromkeys(reasons, 0.0)
        hi_warps_ratios.update({"selected": 1.0, "mio_throttle": 1.6, "long_scoreboard": 20.0, "wait": 9.4})
        r2 = (
            ["2", "void k_many_warps_ok_mio(int*)", "(64, 1, 1)", "(256, 1, 1)", "8.9", "130.0"]
            + [str(hi_warps_ratios[r]) for r in reasons]
            + ["0"] * (2 * len(pcs_reasons))
        )
        csv_full = self.td / "ncu_2026_full_79.csv"
        csv_full.write_text(
            "\n".join(",".join(f'"{x}"' for x in row) for row in (cols, units, r0, r1, r2)) + "\n",
            encoding="utf-8",
        )
        out_j = self.td / "ncu_2026_full_79.json"
        res = run_diag("ncu", str(csv_full), "--full", "--out", str(out_j))
        by_name = {k["short_name"]: k for k in json.loads(out_j.read_text(encoding="utf-8"))["kernels"]}

        kl = by_name["k_low_mio"]
        self.assertAlmostEqual(kl["headline"]["mio_stall_pct"], 1.33, places=2)
        self.assertAlmostEqual(kl["headline"]["mio_pcsamp_pct"], 2.46, places=2)
        self.assertAlmostEqual(kl["headline"]["long_sb_pct"], 43.43, places=2)
        self.assertAlmostEqual(kl["headline"]["short_sb_pct"], 3.65, places=2)
        self.assertAlmostEqual(kl["headline"]["barrier_pct"], 6.94, places=2)
        self.assertNotIn("MIO_THROTTLED", {d["pattern"] for d in kl["diagnoses"]})
        self.assertIn("MIO=1.3%(0.29x)", res.stdout)
        self.assertIn("Stalls: long_scoreboard=43.4%", res.stdout)
        self.assertIn("mio_pcsamp=2.46%", res.stdout)

        kh = by_name["k_high_mio"]
        self.assertAlmostEqual(kh["headline"]["mio_stall_pct"], 15.0, places=2)
        self.assertIn("MIO_THROTTLED", {d["pattern"] for d in kh["diagnoses"]})

        kw = by_name["k_many_warps_ok_mio"]
        self.assertAlmostEqual(kw["headline"]["mio_stall_pct"], 5.0, places=2)
        self.assertNotIn("MIO_THROTTLED", {d["pattern"] for d in kw["diagnoses"]})

        # Case 2 (anti-false-positive guard): partial --metrics CSV with ONLY mio_throttle ratio must NOT derive 100.0%!
        csv_part = self.td / "ncu_partial_79.csv"
        csv_part.write_text(
            '"ID","Kernel Name","Grid Size","Block Size","CC","gpu__time_duration.sum","smsp__average_warps_issue_stalled_mio_throttle_per_issue_active.ratio"\n'
            '"","","","","","us","inst"\n'
            '"0","void k_partial(int*)","(64, 1, 1)","(256, 1, 1)","8.9","50.0","0.29"\n',
            encoding="utf-8",
        )
        out_p = self.td / "ncu_partial_79.json"
        res_p = run_diag("ncu", str(csv_part), "--out", str(out_p))
        kp = json.loads(out_p.read_text(encoding="utf-8"))["kernels"][0]
        self.assertIsNone(kp["headline"]["mio_stall_pct"])
        self.assertAlmostEqual(kp["headline"]["mio_stall_ratio"], 0.29, places=2)
        self.assertNotIn("MIO_THROTTLED", {d["pattern"] for d in kp["diagnoses"]})
        self.assertIn("MIO=0.29x", res_p.stdout)

        # Case 3: NCU demangler collapsing `<<unnamed>::` into `<unnamed>::` MUST NOT truncate short_name to `2>`
        import gpu_diag as gd
        self.assertEqual(
            gd.short_kernel_name("void k_plain8_imma_u8s8_rung<unnamed>::R2bAdaTag, 1, 3, 2>(const signed char *, int)"),
            "k_plain8_imma_u8s8_rung<<unnamed>::R2bAdaTag, 1, 3, 2>",
        )
        self.assertEqual(
            gd.short_kernel_name("void <unnamed>::k_anon_ns<1, 2>(int *)"),
            "<unnamed>::k_anon_ns<1, 2>",
        )

    def test_90_sass_conflicts_live_silicon_and_fail_closed(self) -> None:
        """Contract (SKILL.md Step 1c): `gpu_diag.py sass-conflicts` MUST pinpoint per-line N-way SMEM bank conflicts
        (even when warp stall samples == 0), distinguish 32-way conflict vs 0-conflict kernels on live silicon,
        and fail closed on non-.ncu-rep* inputs."""
        # 1) Negative / fail-closed: passing .csv instead of .ncu-rep* must exit non-zero
        bad_csv = self.td / "not_a_rep.csv"
        bad_csv.write_text("col\n1\n", encoding="utf-8")
        r_bad = run_diag("sass-conflicts", str(bad_csv), check=False)
        self.assertNotEqual(r_bad.returncode, 0)
        self.assertIn(".ncu-rep", r_bad.stderr)

        # 2) Live silicon: 32-way SMEM bank-conflict kernel vs clean 0-conflict kernel
        gpu_arch = _detect_local_gpu_arch()
        if not (gpu_arch and shutil.which("nvcc") and shutil.which("ncu")):
            self.skipTest("Requires live NVIDIA GPU + nvcc + ncu")
        cu = self.td / "smem_bc_live.cu"
        cu.write_text(
            load_fixture("triage/live_and_stalls/test_90_sass_conflicts_live_silicon_and_fail_clo.cu"),
            encoding="utf-8",
        )
        exe = self.td / "smem_bc_live"
        subprocess.run(["nvcc", "-O3", *nvcc_arch_flags(gpu_arch), "-lineinfo", str(cu), "-o", str(exe)], capture_output=True, text=True, check=True)
        cap_dir = self.td / "ncu_bc_cap"
        r_cap = run_diag("ncu-capture", "-o", str(cap_dir), "-k", "k_smem_bc32", "-k", "k_smem_clean", "-c", "1", "--", str(exe), check=False)
        if r_cap.returncode != 0 and ("ERR_NVGPUCTRPERM" in (r_cap.stdout + r_cap.stderr) or "permission" in (r_cap.stdout + r_cap.stderr).lower()):
            self.skipTest("NCU hardware counters require elevated permissions")
        self.assertEqual(r_cap.returncode, 0, r_cap.stdout + r_cap.stderr)
        reps = sorted(cap_dir.glob("*.ncu-rep*"))
        self.assertEqual(len(reps), 2, f"Expected 2 captured .ncu-rep* files, got {reps}")

        out_sc = self.td / "sass_conflicts_90.json"
        r_sc = run_diag("sass-conflicts", *[str(p) for p in reps], "--out", str(out_sc))
        self.assertEqual(r_sc.returncode, 0, r_sc.stdout + r_sc.stderr)
        sc = json.loads(out_sc.read_text(encoding="utf-8"))
        self.assertEqual(sc["kind"], "sass_conflicts")
        self.assertEqual(sc["sort"], "conflicts")
        by_k = {k["short_name"]: k for k in sc["kernels"]}
        self.assertIn("k_smem_bc32", by_k, by_k)
        self.assertIn("k_smem_clean", by_k, by_k)
        self.assertGreater(by_k["k_smem_bc32"]["total_shared_wf_excessive"], 0, by_k["k_smem_bc32"])
        self.assertTrue(
            any(h["shared_wf_excessive"] > 0 and h["shared_nway"] >= 16 for h in by_k["k_smem_bc32"]["hot_instructions"]),
            by_k["k_smem_bc32"]["hot_instructions"],
        )
        self.assertEqual(by_k["k_smem_clean"]["total_shared_wf_excessive"], 0, by_k["k_smem_clean"])
        self.assertEqual(by_k["k_smem_clean"]["hot_instructions"], [], by_k["k_smem_clean"])

    def test_92_nsys_overlap_pcie_frag_and_ncu_reg_stall_sector_kv_gqa(self) -> None:
        """Verify new NSYS overlap/PCIe fragmentation metrics and NCU REG_LIMITED_ISSUE_STALL,
        PARTIAL_SECTOR_GLOBAL_LD, and L2-assisted KV_GQA_MULTI_READ detectors."""
        import sqlite3

        # 1) NSYS sqlite fixture with concurrent multi-stream kernels + overlapped pinned H2D + startup gap
        sql_ov = self.td / "overlap_trace.sqlite"
        conn = sqlite3.connect(str(sql_ov))
        conn.executescript(
            load_fixture("triage/live_and_stalls/test_92_nsys_overlap_pcie_frag_and_ncu_reg_stall.txt")
        )
        for i in range(40):
            s = 5_000_000 + i * 1_000_000
            conn.execute("INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (?, ?, 1, 409600, ?, 2, 3)", (s, s + 40_000, 100 + i))
        conn.commit()
        conn.close()

        out_ov = self.td / "diag_nsys_ov.json"
        r_ov = run_diag("nsys", str(sql_ov), "--out", str(out_ov))
        d_ov = json.loads(out_ov.read_text(encoding="utf-8"))
        s_ov = d_ov["summary"]
        self.assertGreater(s_ov["kernel_concurrency_ratio"], 1.15)
        self.assertAlmostEqual(s_ov["dma_overlap_pct"], 100.0, places=1)
        self.assertAlmostEqual(s_ov["exposed_dma_ms"], 0.0, places=2)
        self.assertAlmostEqual(s_ov["startup_gap_ms"], 3.0, places=1)
        self.assertLess(s_ov["steady_state_idle_pct"], 0.5)
        self.assertIn("OVERLAPPED_ASYNC_H2D_IN_WINDOW", " ".join(d_ov["gpu_autonomy"]["violations"]))
        self.assertGreater(d_ov["memcpy_summary"][0]["gb_s"], 9.0)
        self.assertEqual(d_ov["memcpy_summary"][0]["avg_bytes_per_call"], 409600)
        self.assertIn("Overlap: kernel_conc=", r_ov.stdout)
        self.assertFalse(any("PCIE_SMALL_SLICE_FRAGMENTATION" in w for w in d_ov["warnings"]))

        # 2) NSYS sqlite fixture with fragmented 480B H2D slices (0.31 GB/s) must trigger PCIE_SMALL_SLICE_FRAGMENTATION
        sql_frag = self.td / "frag_trace.sqlite"
        conn2 = sqlite3.connect(str(sql_frag))
        conn2.executescript(
            load_fixture("triage/live_and_stalls/test_92_nsys_overlap_pcie_frag_and_ncu_reg_stall_02.txt")
        )
        for i in range(64):
            s = 5_000_000 + i * 2_000
            conn2.execute("INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (?, ?, 1, 480, ?, 2, 3)", (s, s + 1_500, 200 + i))
        conn2.commit()
        conn2.close()
        out_frag = self.td / "diag_nsys_frag.json"
        run_diag("nsys", str(sql_frag), "--out", str(out_frag))
        d_frag = json.loads(out_frag.read_text(encoding="utf-8"))
        self.assertTrue(any("PCIE_SMALL_SLICE_FRAGMENTATION" in w for w in d_frag["warnings"]), d_frag["warnings"])

        # 3) NCU CSV fixture matching sparse KV decode (xu=4.1%, short_sb=28.4%, wait=25.4%, regs=122, gx=2, L2=55.9%, excessive=8.7%)
        ncu_csv = self.td / "ncu_sparse_92.csv"
        cols = [
            "ID", "Kernel Name", "Grid Size", "Block Size", "CC",
            "gpu__time_duration.sum",
            "sm__throughput.avg.pct_of_peak_sustained_elapsed",
            "gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed",
            "dram__bytes_read.sum",
            "lts__t_sector_hit_rate.pct",
            "launch__waves_per_multiprocessor",
            "sm__maximum_warps_per_active_cycle_pct",
            "sm__warps_active.avg.pct_of_peak_sustained_active",
            "launch__registers_per_thread",
            "smsp__inst_executed_pipe_xu.avg.pct_of_peak_sustained_active",
            "smsp__issue_active.avg.pct_of_peak_sustained_active",
            "l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum",
            "l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum",
            "smsp__sass_average_data_bytes_per_sector_mem_global_op_ld.ratio",
            "memory_l2_theoretical_sectors_global",
            "memory_l2_theoretical_sectors_global_ideal",
            "smsp__average_warps_issue_stalled_selected_per_issue_active.ratio",
            "smsp__average_warps_issue_stalled_short_scoreboard_per_issue_active.ratio",
            "smsp__average_warps_issue_stalled_wait_per_issue_active.ratio",
            "smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio",
            "smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio",
        ]
        units = [
            "", "", "", "", "", "us", "%", "%", "byte", "%", "", "%", "%", "register/thread",
            "%", "%", "sector", "", "byte/sector", "sector", "sector", "inst", "inst", "inst", "inst", "inst",
        ]
        row = [
            "0", "void k_kv_sparse_i8_d256<6, 1>(const signed char *)", "(2, 2, 48)", "(128, 1, 1)", "8.9",
            "758.05", "33.7", "27.8", "56566784", "55.9", "1.41", "33.3", "26.0", "122",
            "4.1", "36.1", "4783125", "1000000", "26.5", "4790016", "4372224",
            "1.0", "2.368", "2.122", "1.846", "0.133",
        ]
        ncu_csv.write_text(
            ",".join(f'"{c}"' for c in cols) + "\n"
            + ",".join(f'"{u}"' for u in units) + "\n"
            + ",".join(f'"{v}"' for v in row) + "\n",
            encoding="utf-8",
        )
        out_ncu = self.td / "diag_ncu_92.json"
        r_ncu = run_diag("ncu", str(ncu_csv), "--full", "--out", str(out_ncu))
        k0 = json.loads(out_ncu.read_text(encoding="utf-8"))["kernels"][0]
        pats = {d["pattern"] for d in k0["diagnoses"]}
        self.assertNotIn("SFU_OR_EPILOGUE_BOUND", pats, "xu_pipe=4.1% must NOT misclassify as SFU_OR_EPILOGUE_BOUND")
        self.assertIn("REG_LIMITED_ISSUE_STALL", pats, pats)
        self.assertIn("PARTIAL_SECTOR_GLOBAL_LD", pats, pats)
        self.assertIn("KV_GQA_MULTI_READ", pats, pats)
        h0 = k0["headline"]
        self.assertAlmostEqual(h0["xu_pipe_pct"], 4.1, places=1)
        self.assertAlmostEqual(h0["issue_active_pct"], 36.1, places=1)
        self.assertAlmostEqual(h0["global_ld_bytes_per_sector"], 26.5, places=1)
        self.assertAlmostEqual(h0["excessive_global_sectors_pct"], 8.72, places=1)
        self.assertGreater(h0["l1_global_ld_bytes"], 150_000_000.0)
        self.assertIn("gl_exc=8.7%", r_ncu.stdout)

    def test_95_nsys_graph_trace_and_cupti_while_reentry_overhead(self) -> None:
        """Verify coarse CUPTI_ACTIVITY_KIND_GRAPH_TRACE (--cuda-graph-trace=graph) support,
        sound CUPTI_GRAPH_WHILE_REENTRY overhead isolation under --cuda-graph-trace=node,
        and fail-closed rejection of real host-loop / multi-launch / sync / slow-SWITCH gaps."""
        import sqlite3

        # 1) Coarse --cuda-graph-trace=graph fixture (NO CUPTI_ACTIVITY_KIND_KERNEL table at all)
        sql_coarse = self.td / "while_graph_coarse.sqlite"
        c1 = sqlite3.connect(str(sql_coarse))
        c1.executescript(
            load_fixture("triage/live_and_stalls/test_95_nsys_graph_trace_and_cupti_while_reentry.txt")
        )
        c1.commit()
        c1.close()

        out_c1 = self.td / "diag_nsys_coarse.json"
        r_c1 = run_diag("nsys", str(sql_coarse), "--out", str(out_c1))
        d_c1 = json.loads(out_c1.read_text(encoding="utf-8"))
        self.assertEqual(d_c1["summary"]["graph_trace_mode"], "graph")
        self.assertAlmostEqual(d_c1["summary"]["window_ms"], 64.0, places=2)
        self.assertAlmostEqual(d_c1["summary"]["gpu_idle_pct"], 0.0, places=2)
        self.assertEqual(d_c1["summary"]["coarse_graph_trace_calls"], 1)
        self.assertTrue(d_c1["gpu_autonomy"]["autonomous_pass"], d_c1["gpu_autonomy"])
        self.assertIn("COARSE_GRAPH_TRACE", d_c1["kernels"][0]["flags"])
        self.assertTrue(any("GRAPH_KERNELS_HIDDEN_IN_NSYS" in w for w in d_c1["warnings"]), d_c1["warnings"])
        self.assertIn("GraphTrace=graph", r_c1.stdout)

        # 2) Node-trace conditional WHILE fixture: 10 iterations inside ONE correlationId (307),
        #    same graphId=3, back-edge (node 102 -> node 101) with 100us CUPTI reentry gap each.
        sql_while = self.td / "while_node.sqlite"
        c2 = sqlite3.connect(str(sql_while))
        c2.executescript(
            load_fixture("triage/live_and_stalls/test_95_nsys_graph_trace_and_cupti_while_reentry_02.txt")
        )
        t = 1_000_000
        for it in range(10):
            # Body kernel (node 101): 300 us, cond kernel (node 102): 20 us, 100 us CUPTI back-edge gap
            c2.execute(
                "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?, ?, 1, 1, 307, 68, 1, 1, 128, 1, 1, 32, 0, 0, 0, 3, 101)",
                (t, t + 300_000),
            )
            t += 300_000
            c2.execute(
                "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?, ?, 2, 2, 307, 1, 1, 1, 32, 1, 1, 16, 0, 0, 0, 3, 102)",
                (t, t + 20_000),
            )
            t += 20_000
            if it < 9:
                t += 100_000  # 100 us CUPTI WHILE reentry gap (9x = 0.9 ms = ~22% raw idle)
        c2.commit()
        c2.close()

        out_c2 = self.td / "diag_nsys_while.json"
        r_c2 = run_diag("nsys", str(sql_while), "--out", str(out_c2))
        d_c2 = json.loads(out_c2.read_text(encoding="utf-8"))
        self.assertEqual(d_c2["summary"]["graph_trace_mode"], "node")
        self.assertGreater(d_c2["summary"]["gpu_idle_pct"], 20.0)
        self.assertAlmostEqual(d_c2["summary"]["cupti_graph_while_overhead_ms"], 0.9, places=2)
        self.assertEqual(d_c2["summary"]["cupti_graph_while_backedges"], 9)
        self.assertAlmostEqual(d_c2["summary"]["effective_gpu_idle_pct"], 0.0, places=2)
        self.assertTrue(d_c2["gpu_autonomy"]["autonomous_pass"], d_c2["gpu_autonomy"])
        self.assertTrue(d_c2["gpu_autonomy"]["cupti_while_overhead_adjusted"])
        self.assertEqual(d_c2["idle_gap_chains"][0]["cause_api"], "CUPTI_GRAPH_WHILE_REENTRY")
        self.assertTrue(d_c2["idle_gap_chains"][0]["cupti_overhead"])
        self.assertIn("CUPTI_WHILE_overhead=0.9ms", r_c2.stdout)

        # Manifest must NOT raise a false HIGH NSYS_GPU_IDLE finding for CUPTI_GRAPH_WHILE_REENTRY
        mf_path = self.td / "diag_mf_while.json"
        run_diag("manifest", "--nsys", str(out_c2), "--out", str(mf_path))
        mf = json.loads(mf_path.read_text(encoding="utf-8"))
        self.assertFalse(any(f["category"] == "NSYS_GPU_IDLE" for f in mf["findings"]), mf["findings"])

        # 3) Negative soundness: distinct correlationIds per iteration (host-loop graph launches)
        #    MUST NOT be discounted as CUPTI_GRAPH_WHILE_REENTRY and MUST FAIL gpu_autonomy.
        sql_host = self.td / "host_loop_graph.sqlite"
        c3 = sqlite3.connect(str(sql_host))
        c3.executescript(
            load_fixture("triage/live_and_stalls/test_95_nsys_graph_trace_and_cupti_while_reentry_03.txt")
        )
        t = 1_000_000
        for it in range(10):
            corr = 500 + it  # DIFFERENT correlationId per host cudaGraphLaunch!
            c3.execute(
                "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?, ?, 1, 1, ?, 68, 1, 1, 128, 1, 1, 32, 0, 0, 0, 3, 101)",
                (t, t + 300_000, corr),
            )
            t += 300_000
            c3.execute(
                "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?, ?, 2, 2, ?, 1, 1, 1, 32, 1, 1, 16, 0, 0, 0, 3, 102)",
                (t, t + 20_000, corr),
            )
            t += 20_000
            if it < 9:
                t += 100_000
        c3.commit()
        c3.close()

        out_c3 = self.td / "diag_nsys_host.json"
        run_diag("nsys", str(sql_host), "--out", str(out_c3))
        d_c3 = json.loads(out_c3.read_text(encoding="utf-8"))
        self.assertEqual(d_c3["summary"]["cupti_graph_while_overhead_ms"], 0.0)
        self.assertFalse(d_c3["gpu_autonomy"]["autonomous_pass"], d_c3["gpu_autonomy"])
        self.assertIn("GPU_IDLE_GT_2PCT", " ".join(d_c3["gpu_autonomy"]["violations"]))

        # 4) Negative soundness: pathological 1.5ms/iter gap (e.g. 7-way SWITCH stall) inside same correlationId
        #    MUST NOT be discounted (> 400 us median cap) and MUST FAIL gpu_autonomy.
        sql_sw = self.td / "slow_switch_while.sqlite"
        c4 = sqlite3.connect(str(sql_sw))
        c4.executescript(
            load_fixture("triage/live_and_stalls/test_95_nsys_graph_trace_and_cupti_while_reentry_04.txt")
        )
        t = 1_000_000
        for it in range(6):
            c4.execute(
                "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?, ?, 1, 1, 307, 68, 1, 1, 128, 1, 1, 32, 0, 0, 0, 3, 101)",
                (t, t + 300_000),
            )
            t += 300_000
            c4.execute(
                "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?, ?, 2, 2, 307, 1, 1, 1, 32, 1, 1, 16, 0, 0, 0, 3, 102)",
                (t, t + 20_000),
            )
            t += 20_000
            if it < 5:
                t += 1_500_000  # 1.5 ms real stall -> MUST NOT be discounted
        c4.commit()
        c4.close()

        out_c4 = self.td / "diag_nsys_sw.json"
        run_diag("nsys", str(sql_sw), "--out", str(out_c4))
        d_c4 = json.loads(out_c4.read_text(encoding="utf-8"))
        self.assertEqual(d_c4["summary"]["cupti_graph_while_overhead_ms"], 0.0)
        self.assertFalse(d_c4["gpu_autonomy"]["autonomous_pass"], d_c4["gpu_autonomy"])

    def test_96_ncu_shared_bc_st_and_sass_conflicts_128b_baseline(self) -> None:
        """Verify `shared_bc_st` is exported in NCU headline/CLI (`BC=ld/st`) and `sass-conflicts`
        excludes conflict-free 64b (`N-Way=2, Excessive=0`) & 128b (`N-Way=4, Excessive=0`) SMEM ops
        while still flagging real 128b (`N-Way=8, Excessive>0`) and 32b (`N-Way=2, Excessive>0`) conflicts."""
        # 1) NCU wide CSV: verify shared_bc_ld=0, shared_bc_st=5000 -> headline + CLI `BC=0/5000`
        ncu_csv = self.td / "ncu_bc_st.csv"
        cols = [
            "ID", "Kernel Name", "Grid Size", "Block Size", "CC",
            "gpu__time_duration.sum",
            "gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed",
            "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum",
            "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum",
        ]
        units = ["", "", "", "", "", "us", "%", "", ""]
        row = ["0", "void k_st_check(int*)", "(128, 1, 1)", "(128, 1, 1)", "8.9", "40.0", "77.0", "0", "5000"]
        ncu_csv.write_text(
            ",".join(f'"{c}"' for c in cols) + "\n"
            + ",".join(f'"{u}"' for u in units) + "\n"
            + ",".join(f'"{v}"' for v in row) + "\n",
            encoding="utf-8",
        )
        out_ncu = self.td / "diag_ncu_96.json"
        r_ncu = run_diag("ncu", str(ncu_csv), "--out", str(out_ncu))
        h0 = json.loads(out_ncu.read_text(encoding="utf-8"))["kernels"][0]["headline"]
        self.assertEqual(h0["shared_bc_ld"], 0)
        self.assertEqual(h0["shared_bc_st"], 5000)
        self.assertIn("BC=0/5000", r_ncu.stdout)

        # 2) Unit-test `analyze_sass_stalls(..., sort_by="conflicts")` with NCU source CSV rows
        sys.path.insert(0, str(DIAG.parent))
        from unittest import mock

        from gpu_diag_lib.ncu_analyzer import analyze_sass_stalls

        src_csv = (
            '"Kernel Name","void k_smem_mix(int*)"\n'
            '"Address","Source","Warp Stall Sampling (All Samples)","Warp Stall Sampling (Not-issued Samples)",'
            '"Address Space","Access Operation","Access Size","L1 Conflicts Shared N-Way",'
            '"L1 Wavefronts Shared Excessive","L1 Wavefronts Shared","L1 Wavefronts Shared Ideal",'
            '"L2 Theoretical Sectors Global Excessive","L2 Theoretical Sectors Global","L2 Theoretical Sectors Global Ideal",'
            '"Thread Instructions Executed","Predicated-On Thread Instructions Executed","stall_long_sb","stall_mio"\n'
            # Clean STS.128 (4 baseline quarter-warp wavefronts, 0 excessive) -> MUST NOT be flagged!
            '"0x100","STS.128 [R2], R4","120","115","Shared","Store","128","4","0","32768","32768","0","0","0","262144","262144","115","1"\n'
            # Clean LDS.64 (2 baseline half-warp wavefronts, 0 excessive) -> MUST NOT be flagged!
            '"0x110","LDS.64 R4, [R2]","10","8","Shared","Load","64","2","0","16384","16384","0","0","0","262144","262144","0","8"\n'
            # Real conflicting STS.128 (8w = 2x baseline 4w, 32768 excessive) -> MUST be flagged!
            '"0x120","STS.128 [R6], R8","40","38","Shared","Store","128","8","32768","65536","32768","0","0","0","262144","262144","0","38"\n'
            # Real conflicting LDS.32 (2w = 2x baseline 1w, 8192 excessive) -> MUST be flagged!
            '"0x130","LDS R10, [R2]","25","20","Shared","Load","32","2","8192","16384","8192","0","0","0","262144","262144","0","20"\n'
        )
        fake_rep = self.td / "fake_96.ncu-rep"
        fake_rep.write_bytes(b"fake")
        fake_proc_src = mock.Mock(returncode=0, stdout=src_csv, stderr="")
        fake_proc_raw = mock.Mock(returncode=0, stdout='"ID","Kernel Name"\n"",""\n"0","void k_smem_mix(int*)"\n', stderr="")

        def _fake_run(cmd, **_kw):
            if "--page" in cmd and "source" in cmd:
                return fake_proc_src
            return fake_proc_raw

        with mock.patch("gpu_diag_lib.ncu_analyzer.find_nvidia_bin", return_value="/usr/bin/ncu"), \
             mock.patch("gpu_diag_lib.ncu_analyzer.run_cmd", side_effect=_fake_run):
            res = analyze_sass_stalls([fake_rep], sort_by="conflicts", top=20)
        hot = res["kernels"][0]["hot_instructions"]
        addrs = [h["address"] for h in hot]
        self.assertNotIn("0x100", addrs, f"Clean STS.128 (4w, exc=0) must NOT be flagged as conflict: {hot}")
        self.assertNotIn("0x110", addrs, f"Clean LDS.64 (2w, exc=0) must NOT be flagged as conflict: {hot}")
        self.assertIn("0x120", addrs, hot)
        self.assertIn("0x130", addrs, hot)
        by_addr = {h["address"]: h for h in hot}
        self.assertEqual(by_addr["0x120"]["access_bits"], 128)
        self.assertEqual(by_addr["0x120"]["access_bytes"], 16)
        self.assertEqual(by_addr["0x120"]["shared_base_wf"], 4)
        self.assertAlmostEqual(by_addr["0x120"]["shared_conflict_factor"], 2.0, places=2)
        self.assertEqual(by_addr["0x130"]["access_bytes"], 4)
        self.assertAlmostEqual(by_addr["0x130"]["shared_conflict_factor"], 2.0, places=2)

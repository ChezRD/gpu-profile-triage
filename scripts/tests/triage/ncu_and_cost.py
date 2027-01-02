"""NCU CSV/edge-case, diff, cost-fit, and env_check tests."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import unittest
from pathlib import Path

from gpu_diag_lib.ptxas_tool import nvcc_arch_flags

from ..fixtures import load_fixture
from ..helpers import DIAG, _detect_local_gpu_arch, run_diag


class NcuAndCostMixin:
    # 1. env-check
    def test_01_env_check_live(self) -> None:
        res = run_diag("env-check")
        data = json.loads(res.stdout)
        self.assertEqual(data["kind"], "env_check")
        self.assertIn("quiet_box_ok", data)
        self.assertIsInstance(data["gpus"], list)
        self.assertIn("thp_enabled", data)
        self.assertIn("perf_event_paranoid", data)
        if _detect_local_gpu_arch() is not None:
            self.assertGreaterEqual(len(data["gpus"]), 1)
            self.assertIn("name", data["gpus"][0])

    # 5. NCU CSV parsing (wide raw + long details + localized commas + multi-file + all classifiers)
    def test_05_ncu_csv_formats_and_all_classifiers(self) -> None:
        # Wide-format (--page raw --csv) triggering multiple classifiers
        raw_csv = self.td / "raw.csv"
        cols = [
            "ID", "Kernel Name", "Grid Size", "Block Size", "CC",
            "gpu__time_duration.sum",
            "sm__throughput.avg.pct_of_peak_sustained_elapsed",
            "gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed",
            "gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed",
            "sm__pipe_tensor_cycles_active_v2.avg.pct_of_peak_sustained_active",
            "sm__inst_executed_pipe_fma.avg.pct_of_peak_sustained_active",
            "sm__pipe_fp64_cycles_active.avg.pct_of_peak_sustained_active",
            "lts__t_sector_hit_rate.pct",
            "l1tex__t_sector_hit_rate.pct",
            "launch__waves_per_multiprocessor",
            "device__attribute_multiprocessor_count",
            "sm__maximum_warps_per_active_cycle_pct",
            "sm__warps_active.avg.pct_of_peak_sustained_active",
            "smsp__sass_inst_executed_op_local_ld.sum",
            "smsp__sass_inst_executed_op_local_st.sum",
            "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum",
            "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum",
            "l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum",
            "l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum",
            "smsp__sass_average_data_bytes_per_sector_mem_global_op_st.ratio",
            "smsp__average_warps_issue_stalled_mio_throttle_per_issue_active.ratio",
            "smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio",
            "smsp__average_warps_issue_stalled_short_scoreboard_per_issue_active.ratio",
            "smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio",
            "pmsampling:sm__inst_executed_pipe_xu_realtime.avg.pct_of_peak_sustained_elapsed",
            "launch__registers_per_thread",
        ]
        units = [
            "", "", "", "", "", "us", "%", "%", "%", "%", "%", "%", "%", "%",
            "", "", "%", "%", "inst", "inst", "", "", "sector", "", "byte/sector",
            "inst", "inst", "inst", "inst", "%", "register/thread",
        ]
        row1 = [
            "0", "void k_kitchen_sink<128>(int*)", "(16, 1, 1)", "(256, 1, 1)", "8.9",
            "123,45", "18,5", "12,0", "14,0", "2,0", "45,0", "1,5", "20,0", "15,0",
            "0,25", "34", "75,0", "20,0", "50", "10", "25000", "5000", "2400", "100", "8,0",
            "2,4", "8,5", "3,2", "2,8", "30,0", "136",
        ]
        raw_csv.write_text(
            ",".join(f'"{c}"' for c in cols) + "\n"
            + ",".join(f'"{u}"' for u in units) + "\n"
            + ",".join(f'"{v}"' for v in row1) + "\n",
            encoding="utf-8",
        )

        # Long-format (--page details --csv) with Gbyte/s Memory Throughput (must NOT trigger L2_REUSE_DOMINANT falsely!)
        det_csv = self.td / "details.csv"
        det_csv.write_text(
            load_fixture("triage/ncu_and_cost/test_05_ncu_csv_formats_and_all_classifiers.csv"),
            encoding="utf-8",
        )

        ncu_out = self.td / "diag_ncu_merged.json"
        res = run_diag("ncu", str(raw_csv), str(det_csv), "--out", str(ncu_out))
        data = json.loads(ncu_out.read_text(encoding="utf-8"))
        self.assertEqual(data["kernel_count"], 2)
        by_name = {k["short_name"]: k for k in data["kernels"]}

        # Check all classifiers fired on k_kitchen_sink
        ks = by_name["k_kitchen_sink<128>"]
        pats = {d["pattern"] for d in ks["diagnoses"]}
        for expected in (
            "SPILL_BOUND", "SM_STARVED", "TILE_QUANTIZATION_SUSPECT", "SMEM_BANK_CONFLICTS",
            "MIO_THROTTLED", "MEMORY_LATENCY_BOUND", "UNCOALESCED_GLOBAL_LD", "SPARSE_GLOBAL_ST",
            "BARRIER_BOUND", "SFU_OR_EPILOGUE_BOUND", "FP_PIPELINE_VIOLATION", "OCCUPANCY_GAP_STALL_OR_TAIL",
        ):
            self.assertIn(expected, pats, f"Missing classifier {expected} in {pats}")
        self.assertAlmostEqual(ks["headline"]["duration_us"], 123.45, places=2)
        self.assertEqual(ks["headline"]["regs_per_thread"], 136)
        self.assertAlmostEqual(ks["headline"]["achieved_occ_pct"], 20.0, places=1)
        self.assertAlmostEqual(ks["headline"]["theoretical_occ_pct"], 75.0, places=1)

        # Check k_bw_clean did NOT misread Memory Throughput (240 Gbyte/s) as 240%
        kbw = by_name["k_bw_clean"]
        self.assertIsNone(kbw["headline"]["mem_pct"])
        self.assertNotIn("L2_REUSE_DOMINANT", {d["pattern"] for d in kbw["diagnoses"]})
        self.assertIn("MEMORY_BW_BOUND", {d["pattern"] for d in kbw["diagnoses"]})
        self.assertEqual(len(kbw["ncu_rules"]), 1)
        self.assertIn("occ=62.5/75.0% regs=48", res.stdout)

        # Check --kernel filter
        res_filt = run_diag("ncu", str(raw_csv), str(det_csv), "--kernel", "k_bw_clean")
        self.assertIn("1 kernels", res_filt.stdout)
        self.assertNotIn("k_kitchen_sink", res_filt.stdout)

    # 6. Full LIVE GPU silicon test: nvcc + nsys + ncu -> manifest -> headroom -> advise -> scaffold -> check-coverage -> show
    @unittest.skipUnless(
        shutil.which("nvcc") and shutil.which("nsys") and shutil.which("ncu"),
        "Requires nvcc, nsys, and ncu on GPU host",
    )
    def test_06_live_silicon_nsys_ncu_full_pipeline(self) -> None:
        gpu_arch = _detect_local_gpu_arch()
        if not gpu_arch:
            self.skipTest("No live NVIDIA GPU detected")
        src_dir = self.td / "live_src"
        src_dir.mkdir()
        cu_path = src_dir / "bench.cu"
        cu_path.write_text(
            load_fixture("triage/ncu_and_cost/test_06_live_silicon_nsys_ncu_full_pipeline.cu"),
            encoding="utf-8",
        )
        exe = self.td / "bench"
        subprocess.run(["nvcc", *nvcc_arch_flags(gpu_arch), "-lineinfo", str(cu_path), "-o", str(exe)], capture_output=True, text=True, check=True)

        env = os.environ.copy()
        env["LC_ALL"] = "C"

        # 6a. Real NSYS capture with --cuda-graph-trace=node
        nsys_base = self.td / "trace"
        subprocess.run(
            ["nsys", "profile", "--trace=cuda,nvtx,osrt", "--cuda-graph-trace=node",
             "--force-overwrite=true", "-o", str(nsys_base), str(exe)],
            env=env,
            capture_output=True, text=True, check=True,
        )
        nsys_rep = nsys_base.with_suffix(".nsys-rep")
        self.assertTrue(nsys_rep.is_file())
        diag_nsys = self.td / "diag_nsys.json"
        res_ns = run_diag("nsys", str(nsys_rep), "--rounds", "4", "--out", str(diag_nsys))
        ns_data = json.loads(diag_nsys.read_text(encoding="utf-8"))
        self.assertEqual(ns_data["kind"], "nsys")
        self.assertGreater(ns_data["summary"]["window_ms"], 0.0)
        self.assertEqual(ns_data["summary"]["window_wall_ms"], ns_data["summary"]["window_ms"])
        self.assertEqual(ns_data["summary"]["rounds"], 4)
        self.assertIn("ms_per_round", ns_data["summary"])
        self.assertGreaterEqual(ns_data["summary"]["total_kernel_launches"], 16)
        self.assertIn("k_vec_int", res_ns.stdout)

        # 6b. Real NCU capture via passwordless sudo -n ncu
        sys.path.insert(0, str(DIAG.parent))
        from gpu_diag_lib.common import find_nvidia_bin_optional
        ncu_bin = find_nvidia_bin_optional("ncu")
        if not ncu_bin:
            self.skipTest("ncu not installed")
        ncu_base = self.td / "ncu_rep"
        ncu_proc = subprocess.run(
            ["sudo", "-n", ncu_bin, "--set", "full", "--apply-rules", "yes",
             "--graph-profiling", "node", "-c", "1", "-o", str(ncu_base), str(exe)],
            env=env, capture_output=True, text=True,
            check=False,
        )
        if ncu_proc.returncode != 0:
            self.skipTest(f"sudo -n {ncu_bin} unavailable: {ncu_proc.stderr[:200]}")

        # Pass unexpanded glob ending in .ncu-rep (testing bash-fallback glob + .ncu-rep -> .ncu-repz resolution!)
        diag_ncu = self.td / "diag_ncu.json"
        res_ncu = run_diag("ncu", str(self.td / "ncu_*.ncu-rep"), "--out", str(diag_ncu))
        ncu_data = json.loads(diag_ncu.read_text(encoding="utf-8"))
        self.assertEqual(ncu_data["kernel_count"], 1)
        k0 = ncu_data["kernels"][0]
        self.assertEqual(k0["short_name"], "k_vec_int")
        self.assertGreater(k0["headline"]["duration_us"], 0.0)
        self.assertIsNotNone(k0["headline"]["dram_pct"])
        self.assertIsNotNone(k0["headline"]["achieved_occ_pct"])
        self.assertIsNotNone(k0["headline"]["regs_per_thread"])
        self.assertGreaterEqual(len(k0["ncu_rules"]), 2)
        self.assertIn("occ=", res_ncu.stdout)

        # 6c. Real audit on binary + source
        diag_audit = self.td / "diag_audit.json"
        run_diag("audit", "--binary", str(exe), "--src-dir", str(src_dir), "--strict-int", "--out", str(diag_audit))

        # 6d. Manifest (grouped + --raw)
        diag_mf = self.td / "diag_manifest.json"
        run_diag("manifest", "--nsys", str(diag_nsys), "--ncu", str(diag_ncu), "--audit", str(diag_audit), "--out", str(diag_mf))
        mf = json.loads(diag_mf.read_text(encoding="utf-8"))
        self.assertGreaterEqual(mf["finding_count"], 1)
        self.assertTrue(mf["manifest_sha256"])

        diag_mf_raw = self.td / "diag_manifest_raw.json"
        run_diag("manifest", "--nsys", str(diag_nsys), "--ncu", str(diag_ncu), "--raw", "--out", str(diag_mf_raw))
        self.assertGreaterEqual(json.loads(diag_mf_raw.read_text())["finding_count"], mf["finding_count"])

        # 6e. Headroom 4-bucket conservation check
        diag_hr = self.td / "diag_headroom.json"
        run_diag(
            "headroom", "--nsys", str(diag_nsys), "--ncu", str(diag_ncu),
            "--bytes-per-round", "0.002", "--bw-gb-s", "250.0", "--out", str(diag_hr),
        )
        hr = json.loads(diag_hr.read_text(encoding="utf-8"))
        total_4b = hr["physical_floor_ms"] + hr["kernel_excess_ms"] + hr["idle_overhead_ms"] + hr["unattributed_ms"]
        self.assertAlmostEqual(total_4b, hr["reference_ms"], delta=0.05)

        # 6f. Advise across all 4 input kinds (manifest, nsys, ncu, audit)
        diag_adv = self.td / "diag_advice.json"
        res_adv = run_diag("advise", str(diag_mf), "--backend", "cuda", "--headroom", str(diag_hr), "--out", str(diag_adv))
        self.assertIn("recipes --read", res_adv.stdout)
        adv = json.loads(diag_adv.read_text(encoding="utf-8"))
        self.assertIn(adv["decision"], ("CONTINUE", "DIAGNOSE", "PIVOT", "STOP"))
        for extra_in in (diag_nsys, diag_ncu, diag_audit):
            r_x = run_diag("advise", str(extra_in), "--backend", "cuda")
            self.assertIn("Decision:", r_x.stdout)

        # 6g. scaffold-response -> check-coverage (fail on TODO_FILL, fail on tampered SHA, pass when filled)
        resp_path = self.td / "diag_response.json"
        run_diag("scaffold-response", str(diag_mf), "--out", str(resp_path))
        r_fail_todo = run_diag("check-coverage", str(diag_mf), str(resp_path), check=False)
        self.assertEqual(r_fail_todo.returncode, 1)
        self.assertFalse(json.loads(r_fail_todo.stdout)["passed"])

        resp = json.loads(resp_path.read_text(encoding="utf-8"))
        resp["floor_formula"] = "bytes / 250 GB/s = 0.008 ms/round"
        for d in resp["dispositions"]:
            d["verdict"] = "FIX_NOW"
            d["root_cause"] = "Verified from live silicon trace and NCU counters"
            d["plan_item"] = "Step 1: fuse loop and eliminate launch gap"
            d["evidence"] = f"Measured in {d['id']} on live GPU"
        resp_path.write_text(json.dumps(resp, indent=2), encoding="utf-8")
        r_pass = run_diag("check-coverage", str(diag_mf), str(resp_path))
        self.assertTrue(json.loads(r_pass.stdout)["passed"])

        # Tampered manifest_sha256 fails closed
        resp["manifest_sha256"] = "0" * 64
        resp_path.write_text(json.dumps(resp, indent=2), encoding="utf-8")
        r_tamper = run_diag("check-coverage", str(diag_mf), str(resp_path), check=False)
        self.assertEqual(r_tamper.returncode, 1)

        # 6h. show works on ALL 6 report kinds
        for p in (diag_nsys, diag_ncu, diag_audit, diag_mf, diag_hr, diag_adv):
            rs = run_diag("show", str(p), "--top", "10")
            self.assertGreater(len(rs.stdout.strip()), 10, f"Empty show output for {p.name}")
        rs_hi = run_diag("show", str(diag_mf), "--severity", "HIGH")
        self.assertIn("Manifest SHA-256", rs_hi.stdout)

    # 7. diff (single nsys, regression, workload mismatch, rounds norm, FP regression, ncu diff, --matrix)
    def test_07_diff_single_matrix_and_regressions(self) -> None:
        def make_nsys(path: Path, win_ms: float, busy_ms: float, idle_ms: float, launches: int, rounds: int = 10, kernels: list[dict] | None = None) -> None:
            path.write_text(json.dumps({
                "kind": "nsys",
                "source": path.name,
                "gpu": {"name": "RTX 4060 Ti", "sm_count": 34, "bw_gb_s": 288.0, "vram_gb": 16.0},
                "warnings": [],
                "gpu_autonomy": {"autonomous_pass": True, "violations": []},
                "summary": {
                    "window_ms": win_ms, "window_wall_ms": win_ms,
                    "gpu_busy_ms": busy_ms, "gpu_idle_ms": idle_ms,
                    "gpu_idle_pct": round(100.0 * idle_ms / win_ms, 2),
                    "total_kernel_launches": launches, "distinct_kernels": 1,
                    "h2d_calls": 0, "d2h_calls": 1, "d2d_calls": 0, "pageable_memcpy_calls": 0,
                    "rounds": rounds, "ms_per_round": round(win_ms / rounds, 3),
                    "busy_ms_per_round": round(busy_ms / rounds, 3), "idle_ms_per_round": round(idle_ms / rounds, 3),
                },
                "kernels": kernels or [{"short_name": "k_gemv", "total_ms": busy_ms, "calls": launches, "pct_kernel_time": 100.0, "avg_us": busy_ms * 1000 / launches, "grid_max": 68, "regs": 64, "flags": []}],
                "idle_gap_chains": [], "memcpy_summary": [], "runtime_sync_apis": [], "nsys_builtin_rules": [],
            }), encoding="utf-8")

        b4, a4 = self.td / "b4.json", self.td / "a4.json"
        b16, a16 = self.td / "b16.json", self.td / "a16.json"
        b64, a64_bad = self.td / "b64.json", self.td / "a64_bad.json"
        make_nsys(b4, 100.0, 98.0, 2.0, 100)
        make_nsys(a4, 92.0, 90.0, 2.0, 100)  # improved!
        make_nsys(b16, 120.0, 118.0, 2.0, 100)
        make_nsys(a16, 115.0, 113.0, 2.0, 100)  # improved!
        make_nsys(b64, 150.0, 148.0, 2.0, 100)
        make_nsys(a64_bad, 175.0, 173.0, 2.0, 100)  # +16.7% regression!

        # Passing single diff
        r_ok = run_diag("diff", str(b4), str(a4), "--max-regress-pct", "3.0")
        self.assertTrue(json.loads(r_ok.stdout)["passed"])

        # Failing regression diff
        r_bad = run_diag("diff", str(b64), str(a64_bad), "--max-regress-pct", "3.0", check=False)
        self.assertEqual(r_bad.returncode, 1)
        self.assertFalse(json.loads(r_bad.stdout)["passed"])

        # Multi-context --matrix passes when all pass, fails when 64K regresses
        r_mat_ok = run_diag("diff", "--matrix", f"4K={b4}:{a4}", f"16K={b16}:{a16}", "--max-regress-pct", "3.0")
        self.assertTrue(json.loads(r_mat_ok.stdout)["passed"])

        r_mat_fail = run_diag("diff", "--matrix", f"4K={b4}:{a4}", f"16K={b16}:{a16}", f"64K={b64}:{a64_bad}", "--max-regress-pct", "3.0", check=False)
        self.assertEqual(r_mat_fail.returncode, 1)
        mf_rep = json.loads(r_mat_fail.stdout)
        self.assertEqual(mf_rep["failed_contexts"], ["64K"])

        # Pure-INT regression (new fp16out kernel appears in after) MUST fail nsys diff
        a4_fp = self.td / "a4_fp.json"
        make_nsys(a4_fp, 90.0, 88.0, 2.0, 100, kernels=[
            {"short_name": "k_gemm_fp16out", "total_ms": 88.0, "calls": 100, "pct_kernel_time": 100.0, "avg_us": 880.0, "grid_max": 68, "regs": 64, "flags": ["MUTABLE_HALF_OUT_PTR"]},
        ])
        r_fp_reg = run_diag("diff", str(b4), str(a4_fp), "--max-regress-pct", "3.0", check=False)
        self.assertEqual(r_fp_reg.returncode, 1)
        self.assertIn("PURE-INT GATE REGRESSION", r_fp_reg.stdout)

        # NCU diff catches BOTH FP_PIPELINE_VIOLATION and new local spills
        nb, na = self.td / "ncu_b.json", self.td / "ncu_a.json"
        nb.write_text(json.dumps({
            "kind": "ncu", "source": "nb", "kernel_count": 1,
            "kernels": [{"short_name": "k_q4", "headline": {"duration_us": 100.0, "shared_bc_ld": 0, "mio_stall_pct": 1.0, "local_spill_insts": 0}, "diagnoses": []}],
        }), encoding="utf-8")
        na.write_text(json.dumps({
            "kind": "ncu", "source": "na", "kernel_count": 1,
            "kernels": [{"short_name": "k_q4", "headline": {"duration_us": 95.0, "shared_bc_ld": 0, "mio_stall_pct": 1.0, "local_spill_insts": 12}, "diagnoses": [{"pattern": "FP_PIPELINE_VIOLATION", "severity": "HIGH"}]}],
        }), encoding="utf-8")
        r_ncu_bad = run_diag("diff", str(nb), str(na), check=False)
        self.assertEqual(r_ncu_bad.returncode, 1)
        self.assertIn("FP_PIPELINE_VIOLATION", r_ncu_bad.stdout)
        self.assertIn("SPILL REGRESSION", r_ncu_bad.stdout)

    # 8. cost-fit (CSV + direct --nsys + fail-closed errors)
    def test_08_cost_fit_csv_and_nsys_direct(self) -> None:
        for ctx, ms in [(4, 32.0), (16, 38.0), (64, 62.0)]:
            (self.td / f"c{ctx}.json").write_text(json.dumps({
                "kind": "nsys",
                "summary": {
                    "window_ms": ms * 10, "window_wall_ms": ms * 10,
                    "gpu_busy_ms": ms * 9.5, "gpu_idle_ms": ms * 0.5,
                    "rounds": 10, "ms_per_round": ms,
                },
            }), encoding="utf-8")

        r_ns = run_diag(
            "cost-fit", "--nsys",
            f"4={self.td/'c4.json'}", f"16={self.td/'c16.json'}", f"64={self.td/'c64.json'}",
            "--x-name", "ctx_k",
        )
        d = json.loads(r_ns.stdout)
        self.assertEqual(d["metric"], "ms_per_round")
        self.assertAlmostEqual(d["constant_ms"], 30.0, places=3)
        self.assertAlmostEqual(d["terms"]["ctx_k"], 0.5, places=3)
        self.assertAlmostEqual(d["r2"], 1.0, places=4)

        # Explicit --metric window_wall_ms alias works
        r_ww = run_diag(
            "cost-fit", "--nsys",
            f"4={self.td/'c4.json'}", f"16={self.td/'c16.json'}", f"64={self.td/'c64.json'}",
            "--x-name", "ctx_k", "--metric", "window_wall_ms",
        )
        self.assertAlmostEqual(json.loads(r_ww.stdout)["constant_ms"], 300.0, places=3)

        # Multi-regressor CSV
        csv_p = self.td / "multi.csv"
        csv_p.write_text("ms,rows,misses\n15,10,0\n25,20,0\n20,10,5\n35,20,5\n", encoding="utf-8")
        r_m = run_diag("cost-fit", str(csv_p), "--y", "ms", "--x", "rows,misses")
        dm = json.loads(r_m.stdout)
        self.assertAlmostEqual(dm["constant_ms"], 1.25, places=2)
        self.assertAlmostEqual(dm["terms"]["rows"], 1.25, places=2)
        self.assertAlmostEqual(dm["terms"]["misses"], 1.50, places=2)
        self.assertGreater(dm["r2"], 0.9)

        # Fail-closed on empty y cell
        bad_csv = self.td / "empty_y.csv"
        bad_csv.write_text("ctx_k,ms\n4,\n16,\n64,\n", encoding="utf-8")
        r_bad = run_diag("cost-fit", str(bad_csv), "--y", "ms", "--x", "ctx_k", check=False)
        self.assertNotEqual(r_bad.returncode, 0)
        self.assertIn("row 1", r_bad.stderr)

        # Fail-closed on SWEEP_NO_OP_SUSPECT (ignored --T flag -> identical launches/grids + flat time across 16x x-range)
        for t, ms in [(64, 0.278), (256, 0.299), (1024, 0.307)]:
            (self.td / f"noop_t{t}.json").write_text(json.dumps({
                "kind": "nsys",
                "summary": {"window_ms": ms * 16, "ms_per_round": ms, "rounds": 16, "total_kernel_launches": 350},
                "kernels": [
                    {"short_name": "k_wy_factor", "calls": 50, "grid_max": 48},
                    {"short_name": "k_wy_apply", "calls": 50, "grid_max": 96},
                ],
            }), encoding="utf-8")
        r_noop = run_diag(
            "cost-fit", "--nsys",
            f"64={self.td/'noop_t64.json'}", f"256={self.td/'noop_t256.json'}", f"1024={self.td/'noop_t1024.json'}",
            "--x-name", "T",
            check=False,
        )
        self.assertEqual(r_noop.returncode, 1)
        dn = json.loads(r_noop.stdout)
        self.assertFalse(dn["sweep_valid"])
        self.assertTrue(dn["identical_gpu_workload"])
        self.assertIn("SWEEP_NO_OP_SUSPECT", dn["warnings"][0])
        # Explicit --allow-flat-sweep permits genuinely O(1) constant-grid benchmarks
        r_flat_ok = run_diag(
            "cost-fit", "--nsys",
            f"64={self.td/'noop_t64.json'}", f"256={self.td/'noop_t256.json'}", f"1024={self.td/'noop_t1024.json'}",
            "--x-name", "T", "--allow-flat-sweep",
            check=False,
        )
        self.assertEqual(r_flat_ok.returncode, 0)

    # 10. NCU CSV edge cases: empty file, ==ERROR== crash log, BOM + glued stdout, multi-launch rule dedup
    def test_10_ncu_csv_edge_cases_and_rule_dedup(self) -> None:
        empty_csv = self.td / "empty.csv"
        empty_csv.write_text("", encoding="utf-8")
        r_empty = run_diag("ncu", str(empty_csv), check=False)
        self.assertNotEqual(r_empty.returncode, 0)
        self.assertIn("file is empty (0 bytes", r_empty.stderr)

        crash_csv = self.td / "crash.csv"
        crash_csv.write_text(
            "==PROF== Connected to process 123\n"
            "==ERROR== The application returned an error code (3).\n",
            encoding="utf-8",
        )
        r_crash = run_diag("ncu", str(crash_csv), check=False)
        self.assertNotEqual(r_crash.returncode, 0)
        self.assertIn("The application returned an error code (3)", r_crash.stderr)

        # UTF-8 BOM + app stdout glued onto header line + 2 launches with duplicate rule names
        glued_csv = self.td / "glued.csv"
        glued_csv.write_text(
            "\ufeffapp_stdout_no_newline"
            '"ID","Process ID","Kernel Name","Grid Size","Block Size","CC","Metric Name","Metric Unit","Metric Value","Rule Name","Rule Type","Rule Description","Estimated Speedup"\n'
            '"0","1","void k_dup(int*)","(128,1,1)","(128,1,1)","8.9","Duration","us","50.0","","","",""\n'
            '"0","1","void k_dup(int*)","(128,1,1)","(128,1,1)","8.9","","","","UncoalescedSharedAccess","OPT","launch 0","39.8"\n'
            '"1","1","void k_dup(int*)","(128,1,1)","(128,1,1)","8.9","Duration","us","60.0","","","",""\n'
            '"1","1","void k_dup(int*)","(128,1,1)","(128,1,1)","8.9","","","","UncoalescedSharedAccess","OPT","launch 1","42.5"\n'
            '"1","1","void k_dup(int*)","(128,1,1)","(128,1,1)","8.9","","","","SharedMemoryConflicts","OPT","bank conflicts","33.0"\n',
            encoding="utf-8",
        )
        out_j = self.td / "glued.json"
        run_diag("ncu", str(glued_csv), "--out", str(out_j))
        gd = json.loads(out_j.read_text(encoding="utf-8"))
        self.assertEqual(gd["kernel_count"], 1)
        rules = gd["kernels"][0]["ncu_rules"]
        rule_names = [r["rule"] for r in rules]
        self.assertEqual(rule_names, ["UncoalescedSharedAccess", "SharedMemoryConflicts"])
        self.assertAlmostEqual(rules[0]["est_speedup_pct"], 42.5, places=1)
        # Verify show --section all and show --all work cleanly
        rs_sec = run_diag("show", str(out_j), "--section", "all")
        self.assertIn("UncoalescedSharedAccess", rs_sec.stdout)
        self.assertIn("SharedMemoryConflicts", rs_sec.stdout)
        rs_all = run_diag("show", str(out_j), "--all")
        self.assertIn("k_dup", rs_all.stdout)

    # 11. Real nsys --nsys-rules extraction (was silently {} due to greedy regex) + glob/missing errors
    @unittest.skipUnless(shutil.which("nvcc") and shutil.which("nsys"), "Requires nvcc + nsys")
    def test_11_nsys_rules_live_and_glob_errors(self) -> None:
        gpu_arch = _detect_local_gpu_arch()
        if not gpu_arch:
            self.skipTest("No live NVIDIA GPU detected")
        cu = self.td / "sync_app.cu"
        cu.write_text(
            load_fixture("triage/ncu_and_cost/test_11_nsys_rules_live_and_glob_errors.cu"),
            encoding="utf-8",
        )
        exe = self.td / "sync_app"
        subprocess.run(["nvcc", *nvcc_arch_flags(gpu_arch), str(cu), "-o", str(exe)], capture_output=True, text=True, check=True)
        trace_base = self.td / "sync_trace"
        subprocess.run(
            ["nsys", "profile", "--trace=cuda,osrt", "--force-overwrite=true", "-o", str(trace_base), str(exe)],
            capture_output=True, text=True, check=True,
        )
        out_j = self.td / "nsys_rules.json"
        res = run_diag("nsys", str(trace_base.with_suffix(".nsys-rep")), "--nsys-rules", "--out", str(out_j))
        d = json.loads(out_j.read_text(encoding="utf-8"))
        rules = d["nsys_builtin_rules"]
        self.assertIn("cuda_api_sync", rules, f"Expected non-empty nsys_builtin_rules, got {rules}")
        self.assertIn("gpu_gaps", rules)
        self.assertGreaterEqual(rules["cuda_api_sync"]["count"], 1)
        self.assertIn("NSYS Built-in Rules:", res.stdout)

        # show --section all on nsys prints Memcpy & Runtime Sync tables
        rs = run_diag("show", str(out_j), "--section", "all")
        self.assertIn("Memcpy Summary:", rs.stdout)
        self.assertIn("Runtime Sync/API Summary:", rs.stdout)

        # Missing & zero-match glob fail cleanly
        r_miss = run_diag("nsys", str(self.td / "missing*.nsys-rep"), check=False)
        self.assertNotEqual(r_miss.returncode, 0)
        self.assertIn("matched 0 files", r_miss.stderr)

    # 12. Real sass-stalls subcommand on live GPU .ncu-repz (via .ncu-rep glob auto-resolution)
    @unittest.skipUnless(shutil.which("nvcc") and shutil.which("ncu"), "Requires nvcc + ncu")
    def test_12_sass_stalls_live_silicon(self) -> None:
        gpu_arch = _detect_local_gpu_arch()
        if not gpu_arch:
            self.skipTest("No live NVIDIA GPU detected")
        cu = self.td / "sass_k.cu"
        cu.write_text(
            "#include <cuda_runtime.h>\n"
            "__global__ void k_sass(int* a, int n) {\n"
            "    int i = blockIdx.x * blockDim.x + threadIdx.x;\n"
            "    if (i < n) { int v = a[i]; for (int r = 0; r < 16; ++r) v = v * 3 + r; a[i] = v; }\n"
            "}\n"
            "int main() { int *d = nullptr; cudaMalloc(&d, 65536*4); k_sass<<<256, 256>>>(d, 65536); cudaDeviceSynchronize(); cudaFree(d); }\n",
            encoding="utf-8",
        )
        exe = self.td / "sass_k"
        subprocess.run(["nvcc", *nvcc_arch_flags(gpu_arch), "-lineinfo", str(cu), "-o", str(exe)], capture_output=True, text=True, check=True)
        sys.path.insert(0, str(DIAG.parent))
        from gpu_diag_lib.common import find_nvidia_bin_optional
        ncu_bin = find_nvidia_bin_optional("ncu")
        if not ncu_bin:
            self.skipTest("ncu not installed")
        rep_base = self.td / "sass_rep"
        p = subprocess.run(
            ["sudo", "-n", ncu_bin, "--set", "full", "--import-source", "yes", "-c", "1", "-o", str(rep_base), str(exe)],
            capture_output=True, text=True,
            check=False,
        )
        if p.returncode != 0:
            self.skipTest(f"sudo -n {ncu_bin} unavailable: {p.stderr[:160]}")
        out_j = self.td / "sass_stalls.json"
        res = run_diag("sass-stalls", str(self.td / "sass_*.ncu-rep"), "--top", "8", "--out", str(out_j))
        sd = json.loads(out_j.read_text(encoding="utf-8"))
        self.assertEqual(sd["kind"], "sass_stalls")
        self.assertEqual(sd["kernel_count"], 1)
        self.assertEqual(sd["kernels"][0]["short_name"], "k_sass")
        self.assertGreater(len(sd["kernels"][0]["hot_instructions"]), 0)
        self.assertIn("SASS Stall Attribution:", res.stdout)
        # show renders sass_stalls JSON cleanly
        rs = run_diag("show", str(out_j))
        self.assertIn("k_sass", rs.stdout)

    # 14. Adversarial CLI inputs: binary passed as JSON, directory passed to ncu, --per-launch, self-merge cycle, recipe path forms
    def test_14_adversarial_inputs_and_edge_cases(self) -> None:
        fake_rep = self.td / "raw.nsys-rep"
        fake_rep.write_bytes(b"\x00\xff\xfeBINARY")
        r_bin = run_diag("show", str(fake_rep), check=False)
        self.assertNotEqual(r_bin.returncode, 0)
        self.assertIn("raw Nsight Systems trace", r_bin.stderr)

        r_mf_empty = run_diag("manifest", "--out", str(self.td / "m.json"), check=False)
        self.assertNotEqual(r_mf_empty.returncode, 0)

        # Directory containing CSV passed to ncu + --per-launch preserves separate launches
        ncu_dir = self.td / "ncu_dir"
        ncu_dir.mkdir()
        (ncu_dir / "two.csv").write_text(
            '"ID","Kernel Name","Grid Size","Block Size","CC","Metric Name","Metric Unit","Metric Value"\n'
            '"0","void k_rep(int*)","(64,1,1)","(128,1,1)","8.9","Duration","us","10.0"\n'
            '"1","void k_rep(int*)","(64,1,1)","(128,1,1)","8.9","Duration","us","20.0"\n',
            encoding="utf-8",
        )
        out_pl = self.td / "per_launch.json"
        run_diag("ncu", str(ncu_dir), "--per-launch", "--out", str(out_pl))
        self.assertEqual(json.loads(out_pl.read_text())["kernel_count"], 2)

        # check-coverage rejects circular self-merge F001 -> F001
        au_src = self.td / "s"
        au_src.mkdir()
        (au_src / "x.cu").write_text("__global__ void k_dead(int* a) { a[0] = 1; }\n", encoding="utf-8")
        au_j = self.td / "au.json"
        mf_j = self.td / "mf.json"
        run_diag("audit", "--src-dir", str(au_src), "--out", str(au_j))
        run_diag("manifest", "--audit", str(au_j), "--out", str(mf_j))
        mf_d = json.loads(mf_j.read_text())
        resp_j = self.td / "resp_self.json"
        resp_j.write_text(json.dumps({
            "manifest_sha256": mf_d["manifest_sha256"],
            "dispositions": [{
                "id": "F001", "verdict": "MERGED_WITH", "merged_into": "F001",
                "root_cause": "self", "evidence": "self",
            }],
        }), encoding="utf-8")
        r_cyc = run_diag("check-coverage", str(mf_j), str(resp_j), check=False)
        self.assertEqual(r_cyc.returncode, 1)
        self.assertIn("non-self", r_cyc.stdout)

        # recipes --read accepts recipes/<id>.md path form
        r_path = run_diag("recipes", "--read", "recipes/single-launch-bytes-set-the-bandwidth-roofline.md")
        self.assertIn("## Hardware & Mathematical Mechanism", r_path.stdout)

    # 16. diff MUST catch per-launch & hot-kernel avg_us regressions even when lower round count reduces total window_ms
    def test_16_diff_catches_per_round_regression_under_workload_mismatch(self) -> None:
        b = self.td / "b16k.json"
        a = self.td / "a16k.json"
        # 40 rounds -> 35 rounds: total window drops -8.3%, but per-launch regresses +4.1% and trit_verify avg_us regresses +18%!
        b.write_text(json.dumps({
            "kind": "nsys", "source": "b16k", "gpu": {"name": "RTX 4060 Ti", "sm_count": 34, "bw_gb_s": 288.0, "vram_gb": 16.0},
            "warnings": [], "gpu_autonomy": {"autonomous_pass": True, "violations": []},
            "summary": {"window_ms": 1375.6, "window_wall_ms": 1375.6, "gpu_busy_ms": 1371.1, "gpu_idle_ms": 4.5, "gpu_idle_pct": 0.3, "total_kernel_launches": 36840, "distinct_kernels": 1, "h2d_calls": 0, "d2h_calls": 0, "d2d_calls": 0, "pageable_memcpy_calls": 0},
            "kernels": [{"short_name": "trit_verify<128>", "total_ms": 800.0, "calls": 2560, "pct_kernel_time": 58.3, "avg_us": 127.8, "grid_max": 128, "regs": 64, "flags": []}],
            "idle_gap_chains": [], "memcpy_summary": [], "runtime_sync_apis": [], "nsys_builtin_rules": [],
        }), encoding="utf-8")
        a.write_text(json.dumps({
            "kind": "nsys", "source": "a16k", "gpu": {"name": "RTX 4060 Ti", "sm_count": 34, "bw_gb_s": 288.0, "vram_gb": 16.0},
            "warnings": [], "gpu_autonomy": {"autonomous_pass": True, "violations": []},
            "summary": {"window_ms": 1260.9, "window_wall_ms": 1260.9, "gpu_busy_ms": 1258.2, "gpu_idle_ms": 2.7, "gpu_idle_pct": 0.2, "total_kernel_launches": 32445, "distinct_kernels": 1, "h2d_calls": 0, "d2h_calls": 0, "d2d_calls": 0, "pageable_memcpy_calls": 0},
            "kernels": [{"short_name": "trit_verify<128>", "total_ms": 740.0, "calls": 2240, "pct_kernel_time": 58.8, "avg_us": 150.8, "grid_max": 128, "regs": 64, "flags": []}],
            "idle_gap_chains": [], "memcpy_summary": [], "runtime_sync_apis": [], "nsys_builtin_rules": [],
        }), encoding="utf-8")
        res = run_diag("diff", str(b), str(a), "--max-regress-pct", "3.0", check=False)
        self.assertEqual(res.returncode, 1)
        d = json.loads(res.stdout)
        self.assertFalse(d["passed"])
        self.assertTrue(d["workload_mismatch"])
        self.assertTrue(any("per-launch normalized time regressed" in r for r in d["regressions"]))
        self.assertTrue(any("HOT KERNEL avg_us REGRESSION" in r for r in d["regressions"]))

    # 18. Exact specialization + DRAM counter required + unrounded 60% threshold + (bool)1 == true normalization
    def test_18_ncu_coverage_requires_profiled_specialization_and_dram(self) -> None:
        ns = self.td / "specializations.json"
        nc = self.td / "counters.json"
        ns.write_text(json.dumps({
            "kind": "nsys", "gpu": {"bw_gb_s": 288.0},
            "summary": {"window_ms": 100, "gpu_busy_ms": 100, "gpu_idle_ms": 0, "total_kernel_launches": 2},
            "kernels": [
                {"short_name": "trit_verify<(int)128, (int)2, (bool)1>", "total_ms": 59.99, "pct_kernel_time": 59.99},
                {"short_name": "trit_verify<(int)32, (int)2, (bool)0>", "total_ms": 40.01, "pct_kernel_time": 40.01},
            ],
        }), encoding="utf-8")
        for rows, coverage, sufficient in [
            ([("trit_verify<128>", 92)], 0, False),
            ([("trit_verify<128,2,0>", 92)], 0, False),
            ([("trit_verify<32,2,1>", 88)], 0, False),
            ([("trit_verify<128,2,1>", 92), ("trit_verify<32,2,0>", 88)], 100, True),
            ([("trit_verify<128,2,false>", 92)], 0, False),
            ([("trit_verify<32,2,false>", 88)], 40.01, False),
            ([("trit_verify<128,2,true>", 92), ("trit_verify<32,2,false>", None)], 59.99, False),
            ([("trit_verify<128,2,true>", 92), ("trit_verify<32,2,false>", 88)], 100, True),
        ]:
            with self.subTest(rows=rows):
                nc.write_text(json.dumps({"kind": "ncu", "kernels": [
                    {"short_name": name, "headline": {"dram_pct": value}} for name, value in rows
                ]}), encoding="utf-8")
                out = self.td / "result.json"
                run_diag("headroom", "--nsys", str(ns), "--ncu", str(nc), "--out", str(out))
                result = json.loads(out.read_text(encoding="utf-8"))
                self.assertAlmostEqual(result["ncu_coverage_pct"], coverage, places=2)
                self.assertEqual(result["ncu_coverage_sufficient"], sufficient)
                if not sufficient:
                    self.assertEqual(result["verdict"], "DIAGNOSE")
                    self.assertEqual(result["physical_floor_ms"], 0)

    def test_19_numeric_bool_must_not_cover_ambiguous_int_overloads(self) -> None:
        ns, nc, out = (self.td / n for n in ("ns.json", "nc.json", "out.json"))
        ns.write_text(json.dumps({
            "kind": "nsys", "gpu": {"bw_gb_s": 288},
            "summary": {"window_ms": 100, "gpu_busy_ms": 100, "gpu_idle_ms": 0, "total_kernel_launches": 2},
            "kernels": [
                {"short_name": "f<(bool)0>", "total_ms": 75, "pct_kernel_time": 75},
                {"short_name": "f<(int)0>", "total_ms": 25, "pct_kernel_time": 25},
            ],
        }), encoding="utf-8")
        for name, expected in [("f<0>", 0), ("f<false>", 75), ("f<(int)0>", 25)]:
            with self.subTest(name=name):
                nc.write_text(json.dumps({"kind": "ncu", "kernels": [
                    {"short_name": name, "headline": {"dram_pct": 70}}
                ]}), encoding="utf-8")
                run_diag("headroom", "--nsys", str(ns), "--ncu", str(nc), "--out", str(out))
                self.assertEqual(json.loads(out.read_text(encoding="utf-8"))["ncu_coverage_pct"], expected)

"""Domain test module: NsysNcuDiffTests."""
from __future__ import annotations

import atexit
import json
import os
import shutil
import subprocess
import sys
import time
import unittest
from pathlib import Path
from unittest import mock

from tests.helpers import (
    DIAG,
    GpuDiagTestCase,
    _detect_local_gpu_arch,
    run_diag,
)


class NsysNcuDiffTests(GpuDiagTestCase):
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
            '"ID","Kernel Name","Grid Size","Block Size","CC","Metric Name","Metric Unit","Metric Value","Rule Name","Rule Type","Rule Description","Estimated Speedup"\n'
            '"0","void k_bw_clean(int*)","(128, 1, 1)","(256, 1, 1)","8.9","Duration","us","250,0","","","",\n'
            '"0","void k_bw_clean(int*)","(128, 1, 1)","(256, 1, 1)","8.9","DRAM Throughput","%","85,5","","","",\n'
            '"0","void k_bw_clean(int*)","(128, 1, 1)","(256, 1, 1)","8.9","Memory Throughput","Gbyte/s","240,0","","","",\n'
            '"0","void k_bw_clean(int*)","(128, 1, 1)","(256, 1, 1)","8.9","L2 Hit Rate","%","70,0","","","",\n'
            '"0","void k_bw_clean(int*)","(128, 1, 1)","(256, 1, 1)","8.9","Achieved Occupancy","%","62,5","","","",\n'
            '"0","void k_bw_clean(int*)","(128, 1, 1)","(256, 1, 1)","8.9","Theoretical Occupancy","%","75,0","","","",\n'
            '"0","void k_bw_clean(int*)","(128, 1, 1)","(256, 1, 1)","8.9","Registers Per Thread","register/thread","48","","","",\n'
            '"0","void k_bw_clean(int*)","(128, 1, 1)","(256, 1, 1)","8.9","","","","SOLBottleneck","OPT","Memory bound kernel","15,2"\n',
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
            "#include <cuda_runtime.h>\n"
            "__global__ void k_vec_int(int32_t* a, int n) {\n"
            "    int i = blockIdx.x * blockDim.x + threadIdx.x;\n"
            "    if (i < n) a[i] = a[i] * 3 + 7;\n"
            "}\n"
            "int main() {\n"
            "    const int N = 1 << 16;\n"
            "    int32_t *d_a = nullptr;\n"
            "    int32_t h_out = 0;\n"
            "    cudaMalloc(&d_a, N * sizeof(int32_t));\n"
            "    cudaStream_t st; cudaStreamCreate(&st);\n"
            "    cudaGraph_t g; cudaGraphExec_t ge;\n"
            "    cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal);\n"
            "    for (int r = 0; r < 4; ++r) k_vec_int<<<256, 256, 0, st>>>(d_a, N);\n"
            "    cudaStreamEndCapture(st, &g);\n"
            "    cudaGraphInstantiate(&ge, g, 0);\n"
            "    for (int i = 0; i < 4; ++i) cudaGraphLaunch(ge, st);\n"
            "    cudaMemcpyAsync(&h_out, d_a, sizeof(int32_t), cudaMemcpyDeviceToHost, st);\n"
            "    cudaStreamSynchronize(st);\n"
            "    cudaGraphExecDestroy(ge); cudaGraphDestroy(g); cudaStreamDestroy(st); cudaFree(d_a);\n"
            "    return h_out & 0;\n"
            "}\n",
            encoding="utf-8",
        )
        exe = self.td / "bench"
        subprocess.check_call(["nvcc", f"-arch={gpu_arch}", "-lineinfo", str(cu_path), "-o", str(exe)])

        env = os.environ.copy()
        env["LC_ALL"] = "C"

        # 6a. Real NSYS capture with --cuda-graph-trace=node
        nsys_base = self.td / "trace"
        subprocess.check_call(
            ["nsys", "profile", "--trace=cuda,nvtx,osrt", "--cuda-graph-trace=node",
             "--force-overwrite=true", "-o", str(nsys_base), str(exe)],
            env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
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
            "#include <cuda_runtime.h>\n"
            "__global__ void k_add(int* a) { int i = threadIdx.x; a[i] += 1; }\n"
            "int main() {\n"
            "    int h[32] = {0}; int *d = nullptr;\n"
            "    cudaMalloc(&d, sizeof(h));\n"
            "    k_add<<<1, 32>>>(d);\n"
            "    cudaMemcpy(d, h, sizeof(h), cudaMemcpyHostToDevice);\n"
            "    cudaDeviceSynchronize();\n"
            "    cudaMemcpy(h, d, sizeof(h), cudaMemcpyDeviceToHost);\n"
            "    k_add<<<1, 32>>>(d);\n"
            "    cudaDeviceSynchronize();\n"
            "    cudaFree(d);\n"
            "}\n",
            encoding="utf-8",
        )
        exe = self.td / "sync_app"
        subprocess.check_call(["nvcc", f"-arch={gpu_arch}", str(cu), "-o", str(exe)])
        trace_base = self.td / "sync_trace"
        subprocess.check_call(
            ["nsys", "profile", "--trace=cuda,osrt", "--force-overwrite=true", "-o", str(trace_base), str(exe)],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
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
        subprocess.check_call(["nvcc", f"-arch={gpu_arch}", "-lineinfo", str(cu), "-o", str(exe)])
        sys.path.insert(0, str(DIAG.parent))
        from gpu_diag_lib.common import find_nvidia_bin_optional
        ncu_bin = find_nvidia_bin_optional("ncu")
        if not ncu_bin:
            self.skipTest("ncu not installed")
        rep_base = self.td / "sass_rep"
        p = subprocess.run(
            ["sudo", "-n", ncu_bin, "--set", "full", "--import-source", "yes", "-c", "1", "-o", str(rep_base), str(exe)],
            capture_output=True, text=True,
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

    # 20. ncu-capture auto-translates C++ templates `<64, true>` -> NCU `(int)64, (bool)1` and fails closed on 0 matches
    @unittest.skipUnless(shutil.which("nvcc") and shutil.which("ncu"), "Requires nvcc + ncu")
    def test_20_ncu_capture_template_regex_and_live_silicon(self) -> None:
        gpu_arch = _detect_local_gpu_arch()
        if not gpu_arch:
            self.skipTest("No live NVIDIA GPU detected")
        cu = self.td / "tpl_k.cu"
        cu.write_text(
            "#include <cuda_runtime.h>\n"
            "template <int N, bool FLAG>\n"
            "__global__ void k_tpl_demo(int* a) {\n"
            "    int i = blockIdx.x * blockDim.x + threadIdx.x;\n"
            "    if (i < N) a[i] = FLAG ? (i + 1) : (i - 1);\n"
            "}\n"
            "int main() {\n"
            "    int *d = nullptr; cudaMalloc(&d, 256*4);\n"
            "    k_tpl_demo<64, true><<<1, 64>>>(d);\n"
            "    k_tpl_demo<32, false><<<1, 32>>>(d);\n"
            "    cudaDeviceSynchronize(); cudaFree(d);\n"
            "}\n",
            encoding="utf-8",
        )
        exe = self.td / "tpl_k"
        subprocess.check_call(["nvcc", f"-arch={gpu_arch}", "-lineinfo", str(cu), "-o", str(exe)])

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
        from gpu_diag_lib.common import run_cmd
        import time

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
            '"ID","Kernel Name","Grid Size","Block Size","Metric Name","Metric Unit","Metric Value","Rule Name","Rule Type","Rule Description","Estimated Speedup Type","Estimated Speedup"\n'
            '"0","void k_attn_verify_k5v5_splitkv(const int*, int*)","(6, 4, 1)","(256, 1, 1)","gpu__time_duration.sum","us","820.0","","","","",""\n'
            '"0","void k_attn_verify_k5v5_splitkv(const int*, int*)","(6, 4, 1)","(256, 1, 1)","gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed","%","68.0","","","","",""\n'
            '"0","void k_attn_verify_k5v5_splitkv(const int*, int*)","(6, 4, 1)","(256, 1, 1)","dram__bytes_read.sum","Mbyte","60.0","","","","",""\n'
            '"0","void k_attn_verify_k5v5_splitkv(const int*, int*)","(6, 4, 1)","(256, 1, 1)","device__attribute_multiprocessor_count","","34","","","","",""\n'
            '"0","void k_attn_verify_k5v5_splitkv(const int*, int*)","(6, 4, 1)","(256, 1, 1)","launch__waves_per_multiprocessor","","1.4","","","","",""\n'
            '"1","void k_attn_splitkv_reduce_v2(const float*, float*)","(4, 1, 1)","(128, 1, 1)","gpu__time_duration.sum","us","140.0","","","","",""\n'
            '"1","void k_attn_splitkv_reduce_v2(const float*, float*)","(4, 1, 1)","(128, 1, 1)","gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed","%","12.0","","","","",""\n'
            '"1","void k_attn_splitkv_reduce_v2(const float*, float*)","(4, 1, 1)","(128, 1, 1)","device__attribute_multiprocessor_count","","34","","","","",""\n'
            '"1","void k_attn_splitkv_reduce_v2(const float*, float*)","(4, 1, 1)","(128, 1, 1)","launch__waves_per_multiprocessor","","0.12","","","","",""\n'
            '"2","void k_attn_1read_shared_cta(const int*, int*)","(1, 34, 1)","(256, 1, 1)","gpu__time_duration.sum","us","210.0","","","","",""\n'
            '"2","void k_attn_1read_shared_cta(const int*, int*)","(1, 34, 1)","(256, 1, 1)","gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed","%","82.0","","","","",""\n'
            '"2","void k_attn_1read_shared_cta(const int*, int*)","(1, 34, 1)","(256, 1, 1)","dram__bytes_read.sum","Mbyte","16.0","","","","",""\n'
            '"2","void k_attn_1read_shared_cta(const int*, int*)","(1, 34, 1)","(256, 1, 1)","device__attribute_multiprocessor_count","","34","","","","",""\n'
            '"2","void k_attn_1read_shared_cta(const int*, int*)","(1, 34, 1)","(256, 1, 1)","launch__waves_per_multiprocessor","","2.0","","","","",""\n'
            '"3","void k_attn_splitkv_merge_wide(const float*, float*)","(68, 1, 1)","(128, 1, 1)","gpu__time_duration.sum","us","30.0","","","","",""\n'
            '"3","void k_attn_splitkv_merge_wide(const float*, float*)","(68, 1, 1)","(128, 1, 1)","gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed","%","72.0","","","","",""\n'
            '"3","void k_attn_splitkv_merge_wide(const float*, float*)","(68, 1, 1)","(128, 1, 1)","device__attribute_multiprocessor_count","","34","","","","",""\n'
            '"3","void k_attn_splitkv_merge_wide(const float*, float*)","(68, 1, 1)","(128, 1, 1)","launch__waves_per_multiprocessor","","2.0","","","","",""\n',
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
            "#include <cuda_runtime.h>\n"
            "__global__ void k_smem_bc32(int* out) {\n"
            "    __shared__ int sm[32][32];\n"
            "    int t = threadIdx.x;\n"
            "    sm[t][0] = t;\n"
            "    __syncthreads();\n"
            "    int acc = 0;\n"
            "    for (int r = 0; r < 16; ++r) acc += sm[(t + r) & 31][0];\n"
            "    out[blockIdx.x * 32 + t] = acc;\n"
            "}\n"
            "__global__ void k_smem_clean(int* out) {\n"
            "    __shared__ int sm[32];\n"
            "    int t = threadIdx.x;\n"
            "    sm[t] = t;\n"
            "    __syncthreads();\n"
            "    int acc = 0;\n"
            "    for (int r = 0; r < 16; ++r) acc += sm[(t + r) & 31];\n"
            "    out[blockIdx.x * 32 + t] = acc;\n"
            "}\n"
            "int main() {\n"
            "    int *d = nullptr; cudaMalloc(&d, 4096 * sizeof(int));\n"
            "    k_smem_bc32<<<64, 32>>>(d);\n"
            "    k_smem_clean<<<64, 32>>>(d);\n"
            "    cudaDeviceSynchronize(); cudaFree(d);\n"
            "}\n",
            encoding="utf-8",
        )
        exe = self.td / "smem_bc_live"
        subprocess.check_call(["nvcc", "-O3", f"-arch={gpu_arch}", "-lineinfo", str(cu), "-o", str(exe)])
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
            """
            CREATE TABLE TARGET_INFO_GPU (name TEXT, smCount INT, maxWarpsPerSm INT, totalMemory INT, memoryBandwidth REAL);
            CREATE TABLE StringIds (id INT, value TEXT);
            CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (
                start INT, end INT, shortName INT, demangledName INT, correlationId INT,
                gridX INT, gridY INT, gridZ INT, blockX INT, blockY INT, blockZ INT,
                registersPerThread INT, staticSharedMemory INT, dynamicSharedMemory INT,
                localMemoryPerThread INT, graphId INT, graphNodeId INT
            );
            CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY (
                start INT, end INT, copyKind INT, bytes INT, correlationId INT, srcKind INT, dstKind INT
            );
            CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME (start INT, end INT, nameId INT, correlationId INT);
            INSERT INTO TARGET_INFO_GPU VALUES ('Test GPU', 34, 48, 16000000000, 288000000000.0);
            INSERT INTO StringIds VALUES (1, 'k_attn_sparse'), (2, 'k_scatter_pages'), (3, 'cudaMemcpyAsync');
            -- Warmup kernel [0, 1ms], startup gap [1ms, 4ms] (3ms), then steady concurrent window [4ms, 54ms]
            INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES
                (0, 1000000, 1, 1, 1, 112, 1, 1, 128, 1, 1, 122, 544, 0, 0, 0, 0),
                (4000000, 54000000, 1, 1, 2, 112, 1, 1, 128, 1, 1, 122, 544, 0, 0, 0, 0),
                (10000000, 20000000, 2, 2, 3, 64, 1, 1, 128, 1, 1, 18, 0, 0, 0, 0, 0);
            -- 40 overlapped pinned H2D copies (100% hidden inside [4ms, 54ms], 400KB each -> ~10 GB/s)
            INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (990000, 4000000, 3, 10);
            """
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
            """
            CREATE TABLE TARGET_INFO_GPU (name TEXT, smCount INT, maxWarpsPerSm INT, totalMemory INT, memoryBandwidth REAL);
            CREATE TABLE StringIds (id INT, value TEXT);
            CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (
                start INT, end INT, shortName INT, demangledName INT, correlationId INT,
                gridX INT, gridY INT, gridZ INT, blockX INT, blockY INT, blockZ INT,
                registersPerThread INT, staticSharedMemory INT, dynamicSharedMemory INT,
                localMemoryPerThread INT, graphId INT, graphNodeId INT
            );
            CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY (
                start INT, end INT, copyKind INT, bytes INT, correlationId INT, srcKind INT, dstKind INT
            );
            INSERT INTO TARGET_INFO_GPU VALUES ('Test GPU', 34, 48, 16000000000, 288000000000.0);
            INSERT INTO StringIds VALUES (1, 'k_dummy');
            INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES
                (0, 5000000, 1, 1, 1, 64, 1, 1, 128, 1, 1, 32, 0, 0, 0, 0, 0),
                (6000000, 7000000, 1, 1, 2, 64, 1, 1, 128, 1, 1, 32, 0, 0, 0, 0, 0);
            """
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
            """
            CREATE TABLE TARGET_INFO_GPU (name TEXT, smCount INT, maxWarpsPerSm INT, totalMemory INT, memoryBandwidth REAL);
            CREATE TABLE StringIds (id INT, value TEXT);
            CREATE TABLE CUPTI_ACTIVITY_KIND_GRAPH_TRACE (
                start INT, end INT, deviceId INT, contextId INT, greenContextId INT,
                streamId INT, correlationId INT, globalPid INT, graphId INT, graphExecId INT
            );
            CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME (start INT, end INT, nameId INT, correlationId INT);
            INSERT INTO TARGET_INFO_GPU VALUES ('Test GPU', 34, 48, 16000000000, 288000000000.0);
            INSERT INTO StringIds VALUES (1, 'cudaGraphLaunch_v10000'), (2, 'cudaStreamSynchronize');
            -- Single autonomous 64ms conditional WHILE graph launch (CPU launch API precedes GPU start)
            INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (900000, 950000, 1, 307), (65000000, 65050000, 2, 308);
            INSERT INTO CUPTI_ACTIVITY_KIND_GRAPH_TRACE VALUES (1000000, 65000000, 0, 1, 0, 7, 307, 1, 1, 1);
            """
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
            """
            CREATE TABLE TARGET_INFO_GPU (name TEXT, smCount INT, maxWarpsPerSm INT, totalMemory INT, memoryBandwidth REAL);
            CREATE TABLE StringIds (id INT, value TEXT);
            CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (
                start INT, end INT, shortName INT, demangledName INT, correlationId INT,
                gridX INT, gridY INT, gridZ INT, blockX INT, blockY INT, blockZ INT,
                registersPerThread INT, staticSharedMemory INT, dynamicSharedMemory INT,
                localMemoryPerThread INT, graphId INT, graphNodeId INT
            );
            CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME (start INT, end INT, nameId INT, correlationId INT);
            INSERT INTO TARGET_INFO_GPU VALUES ('Test GPU', 34, 48, 16000000000, 288000000000.0);
            INSERT INTO StringIds VALUES (1, 'k_body_step'), (2, 'k_while_cond');
            """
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
            """
            CREATE TABLE TARGET_INFO_GPU (name TEXT, smCount INT, maxWarpsPerSm INT, totalMemory INT, memoryBandwidth REAL);
            CREATE TABLE StringIds (id INT, value TEXT);
            CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (
                start INT, end INT, shortName INT, demangledName INT, correlationId INT,
                gridX INT, gridY INT, gridZ INT, blockX INT, blockY INT, blockZ INT,
                registersPerThread INT, staticSharedMemory INT, dynamicSharedMemory INT,
                localMemoryPerThread INT, graphId INT, graphNodeId INT
            );
            INSERT INTO TARGET_INFO_GPU VALUES ('Test GPU', 34, 48, 16000000000, 288000000000.0);
            INSERT INTO StringIds VALUES (1, 'k_body_step'), (2, 'k_tail');
            """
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
            """
            CREATE TABLE TARGET_INFO_GPU (name TEXT, smCount INT, maxWarpsPerSm INT, totalMemory INT, memoryBandwidth REAL);
            CREATE TABLE StringIds (id INT, value TEXT);
            CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (
                start INT, end INT, shortName INT, demangledName INT, correlationId INT,
                gridX INT, gridY INT, gridZ INT, blockX INT, blockY INT, blockZ INT,
                registersPerThread INT, staticSharedMemory INT, dynamicSharedMemory INT,
                localMemoryPerThread INT, graphId INT, graphNodeId INT
            );
            INSERT INTO TARGET_INFO_GPU VALUES ('Test GPU', 34, 48, 16000000000, 288000000000.0);
            INSERT INTO StringIds VALUES (1, 'k_body_step'), (2, 'k_while_cond');
            """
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

    def _wait_pid_dead(self, pid: int, max_secs: float = 3.0) -> bool:
        import signal
        import time

        deadline = time.monotonic() + max_secs
        while time.monotonic() < deadline:
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                return True
            except PermissionError:
                return False
            time.sleep(0.05)
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass
        return False

    def _write_atomic_detached_spawner(self) -> Path:
        """Helper script that spawns a `setsid()` grandchild and atomically writes `<child_pid> <grandchild_pid>`."""
        spawner = self.td / "spawn_detached_atomic.py"
        spawner.write_text(
            "import os, pathlib, subprocess, sys, time\n"
            "pf = pathlib.Path(sys.argv[1])\n"
            "gc = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'], start_new_session=True)\n"
            "tmp = pf.with_suffix('.tmp')\n"
            "tmp.write_text(f'{os.getpid()} {gc.pid}\\n', encoding='utf-8')\n"
            "os.replace(tmp, pf)\n"
            "print('DETACHED_READY', flush=True)\n"
            "time.sleep(60)\n",
            encoding="utf-8",
        )
        return spawner

    def test_98a_run_cmd_timeout_kills_setsid_grandchild_and_supports_input_text(self) -> None:
        # Contract: `common.py:run_cmd` supports `input_text` (including empty & unicode) and on TimeoutExpired
        # kills BOTH the direct child AND detached grandchildren that called `setsid()` (new PGID/session).
        from gpu_diag_lib.common import run_cmd

        # 1) `input_text` happy path, unicode, and empty string boundaries
        r_uni = run_cmd(
            [sys.executable, "-c", "import sys; data = sys.stdin.read(); sys.stdout.write(data.upper())"],
            input_text="alpha\nβeta\n",
            timeout=10,
        )
        self.assertEqual(r_uni.returncode, 0)
        self.assertEqual(r_uni.stdout, "ALPHA\nΒETA\n")

        r_empty = run_cmd(
            [sys.executable, "-c", "import sys; sys.stdout.write(str(len(sys.stdin.read())))"],
            input_text="",
            timeout=10,
        )
        self.assertEqual(r_empty.returncode, 0)
        self.assertEqual(r_empty.stdout, "0")

        # 2) Detached `setsid()` grandchild killed on timeout + partial stdout preserved
        spawner = self._write_atomic_detached_spawner()
        pf = self.td / "pids_timeout.txt"
        with self.assertRaises(subprocess.TimeoutExpired) as ctx:
            run_cmd([sys.executable, str(spawner), str(pf)], timeout=1)
        self.assertIn("DETACHED_READY", str(ctx.exception.output or ""))
        self.assertTrue(pf.is_file(), "Spawner did not atomically publish PID file before timeout")
        c_pid, g_pid = (int(x) for x in pf.read_text(encoding="utf-8").split())
        self.assertTrue(self._wait_pid_dead(c_pid), f"Direct child {c_pid} survived run_cmd timeout")
        self.assertTrue(self._wait_pid_dead(g_pid), f"Detached setsid() grandchild {g_pid} survived run_cmd timeout")

    def test_98b_cli_sigterm_kills_detached_tree_and_exits_143(self) -> None:
        # Contract: `gpu_diag.py` CLI on external `SIGTERM` (e.g. task cancellation) MUST kill its child
        # AND any `setsid()` grandchild (like `compute-sanitizer` -> `TreeLauncherSubreaper`), emit a clean
        # interruption notice (no raw Python Traceback), and exit with `128 + SIGTERM == 143`.
        import signal
        import time

        spawner = self._write_atomic_detached_spawner()
        pf = self.td / "pids_cli_sigterm.txt"
        fake_cuda = self.td / "fake_cuda_home"
        bin_dir = fake_cuda / "bin"
        bin_dir.mkdir(parents=True, exist_ok=True)
        fake_san = bin_dir / "compute-sanitizer"
        fake_san.write_text(
            f"#!/bin/sh\nexec {sys.executable} {spawner} {pf}\n",
            encoding="utf-8",
        )
        fake_san.chmod(0o755)

        diag_script = Path(__file__).resolve().parent.parent / "gpu_diag.py"
        env = dict(os.environ)
        env["CUDA_HOME"] = str(fake_cuda)
        proc = subprocess.Popen(
            [sys.executable, str(diag_script), "sanitize", "--tools", "memcheck", "--no-gpu-lock", "--", "./dummy"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
        )
        try:
            deadline = time.monotonic() + 5.0
            while not pf.is_file() and time.monotonic() < deadline:
                time.sleep(0.05)
            self.assertTrue(pf.is_file(), "gpu_diag.py sanitize failed to launch fake compute-sanitizer")
            c_pid, g_pid = (int(x) for x in pf.read_text(encoding="utf-8").split())
            proc.send_signal(signal.SIGTERM)
            _out, err = proc.communicate(timeout=5)
            self.assertEqual(proc.returncode, 128 + int(signal.SIGTERM), f"Expected 143 on SIGTERM, got {proc.returncode}; stderr={err}")
            self.assertIn("Interrupted by signal 15", err)
            self.assertNotIn("Traceback", err)
            self.assertTrue(self._wait_pid_dead(c_pid), f"Direct child {c_pid} survived gpu_diag.py SIGTERM")
            self.assertTrue(self._wait_pid_dead(g_pid), f"Detached setsid() grandchild {g_pid} survived gpu_diag.py SIGTERM")
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=2)

    @unittest.skipUnless(sys.platform.startswith("linux"), "PR_SET_PDEATHSIG is Linux-only")
    def test_98c_parent_sigkill_triggers_pdeathsig_on_linux(self) -> None:
        # Contract: `common.py:run_cmd` installs Linux `PR_SET_PDEATHSIG(SIGTERM)` so even hard `SIGKILL`
        # of the parent (`gpu_diag.py`) terminates the direct child without leaving an orphan.
        import time

        pf = self.td / "pid_sigkill.txt"
        direct_sleeper = self.td / "direct_sleeper.py"
        direct_sleeper.write_text(
            "import os, pathlib, sys, time\n"
            "pf = pathlib.Path(sys.argv[1])\n"
            "tmp = pf.with_suffix('.tmp')\n"
            "tmp.write_text(f'{os.getpid()}\\n', encoding='utf-8')\n"
            "os.replace(tmp, pf)\n"
            "time.sleep(60)\n",
            encoding="utf-8",
        )
        scripts_dir = Path(__file__).resolve().parent.parent
        parent_runner = self.td / "parent_sigkill_runner.py"
        parent_runner.write_text(
            f"import sys; sys.path.insert(0, {str(scripts_dir)!r})\n"
            "from gpu_diag_lib.common import run_cmd\n"
            "run_cmd([sys.executable, sys.argv[1], sys.argv[2]], timeout=60)\n",
            encoding="utf-8",
        )
        with subprocess.Popen(
            [sys.executable, str(parent_runner), str(direct_sleeper), str(pf)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        ) as p:
            try:
                deadline = time.monotonic() + 5.0
                while not pf.is_file() and time.monotonic() < deadline:
                    time.sleep(0.05)
                self.assertTrue(pf.is_file(), "Parent runner failed to spawn direct child")
                c_pid = int(pf.read_text(encoding="utf-8").strip())
                p.kill()  # Hard SIGKILL: parent cannot execute any Python handler
                p.wait(timeout=5)
                self.assertTrue(self._wait_pid_dead(c_pid), f"Direct child {c_pid} survived parent SIGKILL (PR_SET_PDEATHSIG failed)")
            finally:
                if p.poll() is None:
                    p.kill()
                    p.wait(timeout=2)

    def test_98d_run_cmd_eperm_and_locked_clocks_sigterm_unlock(self) -> None:
        # Contract (public API):
        # 1) When `run_cmd` hits `PermissionError` (`EPERM`, e.g. root-owned `sudo -n ncu`), it MUST NOT
        #    swallow it silently: `TimeoutExpired.stderr` MUST carry `[gpu_diag] WARN: EPERM`.
        # 2) When `SIGTERM` arrives inside `locked_gpu_clocks` while a `run_cmd` child is running, BOTH the
        #    active child tree MUST be terminated AND `nvidia-smi -rgc` (clock unlock) MUST be executed.
        import signal
        import time
        from unittest import mock

        from gpu_diag_lib import common as common_mod
        from gpu_diag_lib.common import SignalInterrupted, locked_gpu_clocks, run_cmd

        # (1) Public `run_cmd` timeout with simulated EPERM on signaling a short-lived child
        with mock.patch("gpu_diag_lib.common.os.killpg", side_effect=PermissionError("EPERM")), \
             mock.patch("subprocess.Popen.terminate", side_effect=PermissionError("EPERM")), \
             mock.patch("subprocess.Popen.kill", side_effect=PermissionError("EPERM")):
            with self.assertRaises(subprocess.TimeoutExpired) as ctx:
                run_cmd([sys.executable, "-c", "import time; time.sleep(0.6)"], timeout=0.1)  # type: ignore[arg-type]
        err_str = str(ctx.exception.stderr or "")
        self.assertIn("[gpu_diag] WARN: EPERM", err_str)

        # (2) `locked_gpu_clocks` + `SIGTERM` kills active `run_cmd` child AND calls `nvidia-smi -rgc`
        spawner = self._write_atomic_detached_spawner()
        pf = self.td / "pids_clocks_sigterm.txt"
        smi_calls: list[list[str]] = []
        real_run_cmd = common_mod.run_cmd

        def _intercept_run_cmd(argv: list[str], **kw: object) -> subprocess.CompletedProcess[str]:
            if argv[:2] == ["sudo", "-n"] and any("nvidia-smi" in str(a) for a in argv):
                smi_calls.append(list(argv))
                return subprocess.CompletedProcess(argv, 0, "", "")
            return real_run_cmd(argv, **kw)  # type: ignore[arg-type]

        # Schedule SIGTERM to self once the child has spawned and written its PID file
        import threading

        def _send_sigterm_when_ready() -> None:
            deadline = time.monotonic() + 5.0
            while not pf.is_file() and time.monotonic() < deadline:
                time.sleep(0.05)
            os.kill(os.getpid(), signal.SIGTERM)

        killer = threading.Thread(target=_send_sigterm_when_ready, daemon=True)
        with mock.patch.object(common_mod, "detect_no_new_privs", return_value=False), \
             mock.patch.object(common_mod.shutil, "which", return_value="/usr/bin/nvidia-smi"), \
             mock.patch.object(common_mod, "run_cmd", side_effect=_intercept_run_cmd):
            killer.start()
            with self.assertRaises(SignalInterrupted) as sctx:
                with locked_gpu_clocks(2100):
                    real_run_cmd([sys.executable, str(spawner), str(pf)], timeout=60)
            killer.join(timeout=3)

        self.assertEqual(sctx.exception.signum, int(signal.SIGTERM))
        self.assertTrue(pf.is_file(), "Child did not publish PID file before SIGTERM")
        c_pid, g_pid = (int(x) for x in pf.read_text(encoding="utf-8").split())
        self.assertTrue(self._wait_pid_dead(c_pid), f"Child {c_pid} survived SIGTERM inside locked_gpu_clocks")
        self.assertTrue(self._wait_pid_dead(g_pid), f"Detached grandchild {g_pid} survived SIGTERM inside locked_gpu_clocks")
        self.assertTrue(any("-lgc" in c for c in smi_calls), f"Missing -lgc call: {smi_calls}")
        self.assertTrue(any("-rgc" in c for c in smi_calls), f"GPU clocks NOT unlocked (-rgc) on SIGTERM: {smi_calls}")

    def test_98e_sanitize_timeout_structured_multi_tool_and_ncu_kill_flag(self) -> None:
        # Contract:
        # 1) `sanitize_tool.run_sanitize` catches `TimeoutExpired` per tool, terminates detached descendants,
        #    records structured `timed_out=True, exit_code=124, passed=False`, and continues remaining tools.
        # 2) `ncu_analyzer.capture_ncu` passes `--kill yes` by default and omits `--kill` when `kill_target=False`.
        from unittest import mock

        from gpu_diag_lib import ncu_analyzer
        from gpu_diag_lib.sanitize_tool import run_sanitize

        spawner = self._write_atomic_detached_spawner()
        pf = self.td / "pids_san_multi.txt"
        fake_san = self.td / "fake_san_multi.sh"
        # Hang on memcheck (spawning a detached setsid() grandchild), succeed cleanly on initcheck.
        fake_san.write_text(
            "#!/bin/sh\n"
            "for arg in \"$@\"; do\n"
            "  if [ \"$arg\" = \"initcheck\" ]; then\n"
            "    echo '========= ERROR SUMMARY: 0 errors'\n"
            "    exit 0\n"
            "  fi\n"
            "done\n"
            f"exec {sys.executable} {spawner} {pf}\n",
            encoding="utf-8",
        )
        fake_san.chmod(0o755)
        with mock.patch("gpu_diag_lib.sanitize_tool.find_nvidia_bin", return_value=str(fake_san)):
            srep = run_sanitize(["./dummy_app"], tools=["memcheck", "initcheck"], timeout_secs=1, use_gpu_lock=False)
        self.assertFalse(srep["passed"])
        self.assertEqual(srep["total_errors"], 1)
        m_res = srep["tools"]["memcheck"]
        i_res = srep["tools"]["initcheck"]
        self.assertFalse(m_res["passed"])
        self.assertTrue(m_res.get("timed_out"))
        self.assertEqual(m_res["exit_code"], 124)
        self.assertTrue(any("TIMEOUT after 1s" in s for s in m_res["sample_errors"]), m_res)
        self.assertTrue(i_res["passed"], f"Second tool initcheck should still run and pass: {i_res}")
        self.assertEqual(i_res["errors"], 0)
        self.assertTrue(pf.is_file())
        c_pid, g_pid = (int(x) for x in pf.read_text(encoding="utf-8").split())
        self.assertTrue(self._wait_pid_dead(c_pid), f"Sanitizer child {c_pid} survived timeout")
        self.assertTrue(self._wait_pid_dead(g_pid), f"Sanitizer detached grandchild {g_pid} survived timeout")

        # capture_ncu: `--kill yes` default vs `kill_target=False` opt-out
        seen_argvs: list[list[str]] = []
        fake_out = self.td / "ncu_k.ncu-repz"

        def _fake_ncu_run(argv: list[str], **_kw: object) -> subprocess.CompletedProcess[str]:
            seen_argvs.append(list(argv))
            fake_out.write_bytes(b"rep")
            return subprocess.CompletedProcess(argv, 0, f"==PROF== Report: {fake_out}\n", "")

        with mock.patch.object(ncu_analyzer, "find_nvidia_bin", return_value="/usr/bin/ncu"), \
             mock.patch.object(ncu_analyzer, "run_cmd", side_effect=_fake_ncu_run):
            ncu_analyzer.capture_ncu(fake_out, "k_demo", ["./app"], no_sudo=True)
            ncu_analyzer.capture_ncu(fake_out, "k_demo", ["./app"], no_sudo=True, kill_target=False)
        self.assertEqual(len(seen_argvs), 2)
        self.assertIn("--kill", seen_argvs[0])
        self.assertEqual(seen_argvs[0][seen_argvs[0].index("--kill") + 1], "yes")
        self.assertNotIn("--kill", seen_argvs[1])

    def test_98f_docker_exec_timeout_kills_in_container_and_oneshot_cleanup(self) -> None:
        # Contract:
        # 1) `DockerExecSession.run` in `none` (oneshot) mode tags `--name gpu-triage-oneshot-...` and
        #    passes an `on_terminate` callback that runs `docker rm -f <name>` on cancellation/timeout.
        # 2) In `pool` (warm) mode, a timed-out `sess.run` leaves 0 processes with that `GPU_TRIAGE_EXEC_ID`
        #    inside the container while keeping the warm container healthy.
        from unittest import mock

        from gpu_diag_lib import docker_tool
        from gpu_diag_lib.common import FAIAL_DOCKER_IMAGE_DEFAULT
        from gpu_diag_lib.docker_tool import DockerExecSession, acquire_docker_session, docker_daemon_ready, inspect_docker_image

        # (1) Oneshot mode (`container_id=None`) wires `--name` + `docker rm -f` cleanup
        oneshot = DockerExecSession(
            target="faial",
            image="fake:img",
            reuse_mode="none",
            container_id=None,
            container_reused=False,
            role="oneshot",
            mounted_roots=[self.td],
            rw_roots=[self.td],
            ro_roots=[],
        )
        rm_cmds: list[list[str]] = []

        def _fake_oneshot_run_cmd(argv: list[str], **kw: object) -> subprocess.CompletedProcess[str]:
            cb = kw.get("on_terminate")
            self.assertTrue(callable(cb), "Oneshot DockerExecSession.run must pass on_terminate callback")
            self.assertIn("--name", argv)
            cname = argv[argv.index("--name") + 1]
            self.assertTrue(cname.startswith("gpu-triage-oneshot-"), cname)
            with mock.patch("gpu_diag_lib.docker_tool.subprocess.run", side_effect=lambda c, **_k: rm_cmds.append(list(c))):
                cb()  # type: ignore[misc]
            self.assertEqual(rm_cmds, [["docker", "rm", "-f", cname]])
            return subprocess.CompletedProcess(argv, 0, "ok", "")

        with mock.patch.object(docker_tool, "run_cmd", side_effect=_fake_oneshot_run_cmd):
            r1 = oneshot.run("/bin/echo", ["hi"], timeout=10)
        self.assertEqual(r1.returncode, 0)

        # (2) Live warm-container cleanup test (skipped only when Docker/image absent)
        ok, _ = docker_daemon_ready()
        if not ok or not inspect_docker_image(FAIAL_DOCKER_IMAGE_DEFAULT).get("present"):
            self.skipTest("Requires Docker daemon and gpu-triage-faial image for live warm-container assertion")

        id_file = self.td / "docker_exec_id.txt"
        with acquire_docker_session(
            "faial",
            required_paths=[self.td],
            rw_paths=[self.td],
            reuse_mode="pool",
            auto_build=False,
        ) as sess:
            self.assertIsNotNone(sess.container_id)
            with self.assertRaises(subprocess.TimeoutExpired):
                sess.run(
                    "sh",
                    [
                        "-c",
                        f'printf "%s" "$GPU_TRIAGE_EXEC_ID" > "{id_file}.tmp" && mv "{id_file}.tmp" "{id_file}"; exec sleep 60',
                    ],
                    timeout=1,
                )
            self.assertTrue(id_file.is_file(), "In-container command did not atomically write GPU_TRIAGE_EXEC_ID")
            exec_id = id_file.read_text(encoding="utf-8").strip()
            self.assertTrue(exec_id.startswith("gt_"), exec_id)

            chk = sess.run(
                "sh",
                [
                    "-c",
                    'id="GPU_TRIAGE_EXEC_ID=$1"; cnt=0; '
                    'for f in /proc/[0-9]*/environ; do '
                    'p=${f#/proc/}; p=${p%/environ}; [ "$p" = "$$" ] && continue; '
                    'if tr "\\0" "\\n" < "$f" 2>/dev/null | grep -Fxq "$id"; then cnt=$((cnt+1)); fi; '
                    'done; echo "ALIVE=$cnt"',
                    "chk",
                    exec_id,
                ],
                timeout=10,
            )
            self.assertEqual(chk.returncode, 0, chk.stderr)
            self.assertEqual(chk.stdout.strip(), "ALIVE=0", f"Orphaned process survived inside warm container: {chk.stdout}")

    def test_docker_reap_stale_containers_reaps_stale_sha_pool_container(self) -> None:
        sys.path.insert(0, str(DIAG.parent))
        from gpu_diag_lib import docker_tool

        fake_container = {
            "id": "abc123456789",
            "full_id": "abc123456789full",
            "name": "gpu-triage-warm-faial-1000",
            "running": True,
            "status": "running",
            "image": docker_tool.MANAGED_IMAGES["faial"].default_tag,
            "target": "faial",
            "role": "pool",
            "namespace": "",
            "context_sha256": "old_stale_sha000",
            "uid_gid": "1000:1000",
            "mounts": [],
        }
        removed_ids: list[str] = []

        with (
            mock.patch.object(docker_tool, "list_managed_containers", return_value=[fake_container]),
            mock.patch.object(
                docker_tool,
                "inspect_docker_image",
                side_effect=lambda tag: {"present": True, "image": tag, "context_sha256": "new_fresh_sha999", "size_bytes": 100},
            ),
            mock.patch.object(
                docker_tool,
                "remove_container_force",
                side_effect=lambda cid: (removed_ids.append(cid) or True),
            ),
        ):
            res = docker_tool.reap_stale_containers(include_running=False, target="faial")

        self.assertEqual(removed_ids, ["abc123456789full"], msg=f"Stale-SHA pool container was not reaped: {res}")
        self.assertEqual(res["removed"], ["gpu-triage-warm-faial-1000"])
        self.assertEqual(res["remaining"], [])

    def test_docker_exec_session_close_unregisters_atexit_callback(self) -> None:
        sys.path.insert(0, str(DIAG.parent))
        from gpu_diag_lib.docker_tool import DockerExecSession

        unreg_calls: list[object] = []
        orig_unreg = atexit.unregister
        with (
            mock.patch.object(atexit, "unregister", side_effect=lambda fn: (unreg_calls.append(fn), orig_unreg(fn))),
            mock.patch("gpu_diag_lib.docker_tool.remove_container_force", return_value=True),
        ):
            sess = DockerExecSession(
                target="faial", image="img", reuse_mode="session", container_id="cid123",
                container_reused=False, role="session", mounted_roots=[], rw_roots=[], ro_roots=[], owns_container=True,
            )
            sess.close()
        self.assertTrue(unreg_calls, "DockerExecSession.close() did not unregister its atexit handler")

    def test_97_shard3_and_shard4_native_tool_and_metric_contracts(self) -> None:
        """Verify silicon-proven Shard 3 & Shard 4 fixes across parsing, SASS verify, sanitize, capture, NCU, NSYS, diff, cost_model."""
        sys.path.insert(0, str(DIAG.parent))
        from gpu_diag_lib import (
            capture as cap_mod,
            common as common_mod,
            cost_model as cm_mod,
            diff_tool as diff_mod,
            ncu_analyzer as ncu_mod,
            parsing as parse_mod,
            ptxas_tool as ptx_mod,
            sanitize_tool as san_mod,
            sass_verify as sv_mod,
        )

        # 1) parsing.py: "1,000" is 1000.0 (en_US thousands), "0,125" is 0.125 (ru_RU decimal), inf/nan rejected, "(1 024, 1, 1)" parsed
        self.assertEqual(parse_mod.parse_locale_float("1,000"), 1000.0)
        self.assertEqual(parse_mod.parse_locale_float("12,345"), 12345.0)
        self.assertAlmostEqual(parse_mod.parse_locale_float("0,125"), 0.125, places=6)
        self.assertEqual(parse_mod.parse_locale_float("0,000"), 0.0)
        self.assertIsNone(parse_mod.parse_locale_float("inf"))
        self.assertIsNone(parse_mod.parse_locale_float(float("nan")))
        self.assertEqual(parse_mod.parse_dim_tuple("(1 024, 2, 1)"), 2048)
        self.assertEqual(parse_mod._parse_dim_xyz("(1\u202f024, 4, 2)"), (1024, 4, 2))
        self.assertEqual(
            parse_mod.short_kernel_name("void (anonymous namespace)::k_demo<16>(int const*)"),
            "(anonymous namespace)::k_demo<16>",
        )

        # 2) sass_verify.py: BAR.RED.POPC must NOT fail atom_red_zero; LDSM.MT88, CREDUX, ATOMS, F2F, no_int_div removed
        self.assertNotIn("no_int_div", sv_mod.SASS_METHOD_SIGNATURES)
        fake_sass = (
            "\tcode for sm_100a\n"
            "\tFunction : k_bar_red_and_credux\n"
            "\t/*0000*/ BAR.RED.POPC.DEFER_BLOCKING RZ, 0x0, PT ;\n"
            "\t/*0010*/ LDSM.16.MT88.4 R4, [R0] ;\n"
            "\t/*0020*/ CREDUX.MAX.F32 UR6, R2 ;\n"
            "\t/*0030*/ EXIT ;\n"
        )
        sv_res = sv_mod.verify_sass_binary(
            self.td / "dummy.cubin",
            ["atom_red_zero", "ldmatrix_stmatrix", "redux_warp_max", "no_scalar_f2i_i2f"],
            sass_text_override=fake_sass,
        )
        self.assertTrue(sv_res["passed"], sv_res["failures"])
        insp = sv_mod.inspect_sass_binary(self.td / "dummy.cubin", sass_text_override=fake_sass, resource_text_override="")
        self.assertEqual(insp["functions"][0]["opcodes"]["ATOM_RED"], 0)
        self.assertEqual(insp["functions"][0]["opcodes"]["WARP_COLL"], 1)

        # 3) ptxas_tool.py: @UP0 uniform predicates parsed & Function properties for callee doesn't overwrite entry
        ptx_stderr = (
            "ptxas info    : Compiling entry function '_Z6k_mainPi' for 'sm_89'\n"
            "ptxas info    : Function properties for _Z6k_mainPi\n"
            "    32 bytes stack frame, 16 bytes spill stores, 16 bytes spill loads\n"
            "ptxas info    : Function properties for _Z8k_calleePi\n"
            "    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\n"
            "ptxas info    : Used 48 registers, 1024 bytes smem\n"
        )
        ents, _ = ptx_mod.parse_ptxas_stderr(ptx_stderr)
        self.assertEqual(ents[0]["stack_bytes"], 32)
        self.assertEqual(ents[0]["spill_stores"], 16)
        up_sass = "\tFunction : k_up\n\t/*0000*/ @UP0 STL [R1], R2 ;\n\t/*0010*/ EXIT ;\n"
        self.assertEqual(ptx_mod.inspect_cubin_sass_metrics(up_sass)["k_up"]["stl"], 1)

        # 4) sanitize_tool.py: racecheck passes `--racecheck-report all` and missing ERROR SUMMARY fails closed
        seen_cmds: list[list[str]] = []

        def _fake_san_empty(argv: list[str], timeout: int = 180) -> subprocess.CompletedProcess[str]:
            seen_cmds.append(list(argv))
            return subprocess.CompletedProcess(argv, 0, stdout="========= COMPUTE-SANITIZER\n", stderr="")

        with mock.patch.object(san_mod, "find_nvidia_bin", return_value="/usr/bin/compute-sanitizer"), \
             mock.patch.object(san_mod, "run_cmd", side_effect=_fake_san_empty):
            srep = san_mod.run_sanitize(["/bin/true"], tools=["racecheck"], use_gpu_lock=False)
        self.assertIn("all", seen_cmds[0])
        self.assertFalse(srep["passed"], "Missing ERROR SUMMARY must fail closed even on rc=0")

        # 5) capture.py: dotted stem `run.v2` resolves `run.v2.nsys-rep` (NOT `run.nsys-rep`)
        with mock.patch.object(cap_mod, "find_nvidia_bin", return_value="nsys"), \
             mock.patch.object(cap_mod, "run_cmd", side_effect=lambda argv, timeout=300: (
                 Path(f"{argv[argv.index('-o') + 1]}.nsys-rep").write_bytes(b"ok"),
                 subprocess.CompletedProcess(argv, 0, "", ""),
             )[1]):
            cap_res = cap_mod.capture_nsys(
                self.td / "run.v2",
                ["echo", "ok"],
                analyze_nsys_fn=lambda p, **kw: {
                    "kind": "nsys",
                    "summary": {"window_ms": 1.0, "gpu_busy_ms": 1.0, "gpu_idle_ms": 0.0, "gpu_idle_pct": 0.0},
                    "kernels": [],
                    "warnings": [],
                },
                use_gpu_lock=False,
            )
        self.assertTrue(cap_res["capture"]["selected_report"].endswith("run.v2.nsys-rep"))

        # 6) common.py: single outlier in 5 samples is NOT bimodal; lo == 0 doesn't explode spread_pct
        self.assertFalse(common_mod.robust_cv_and_bimodality([10.0, 10.1, 10.2, 10.1, 15.0])["bimodal"])
        self.assertLess(common_mod.robust_cv_and_bimodality([0.0, 10.0, 10.0])["spread_pct"], 1000.0)

        # 7) ncu_analyzer.py: PARTIAL_SECTOR_GLOBAL_LD does NOT FP when excessive_global_sectors_pct == 0.0%
        k_clean = {
            "short_name": "k_clean",
            "demangled_name": "k_clean()",
            "grid_blocks": 68,
            "grid_xyz": (68, 1, 1),
            "duration_us": 100.0,
            "metrics": {
                "gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed": 86.3,
                "sm__inst_executed_pipe_xu.avg.pct_of_peak_sustained_active": 17.64,
                "smsp__sass_average_data_bytes_per_sector_mem_global_op_ld.ratio": 16.0,
                "memory_l2_theoretical_sectors_global": 10000.0,
                "memory_l2_theoretical_sectors_global_ideal": 10000.0,
            },
        }
        diags_clean = ncu_mod._classify_ncu_kernel(k_clean)
        pats_clean = {d["pattern"] for d in diags_clean}
        self.assertNotIn("PARTIAL_SECTOR_GLOBAL_LD", pats_clean)
        self.assertAlmostEqual(k_clean["headline"]["xu_pipe_pct"], 17.64, places=2)

        # 8) diff_tool.py: diff_matrix emits `"kind": "diff_matrix"` and catches gpu_idle_pct regression
        b_ns = self.td / "b_ns.json"
        a_ns = self.td / "a_ns.json"
        b_ns.write_text(json.dumps({
            "kind": "nsys",
            "summary": {"window_ms": 10.0, "gpu_busy_ms": 9.9, "gpu_idle_ms": 0.1, "gpu_idle_pct": 1.0,
                        "total_kernel_launches": 10, "h2d_calls": 0, "d2h_calls": 0},
            "kernels": [],
        }), encoding="utf-8")
        a_ns.write_text(json.dumps({
            "kind": "nsys",
            "summary": {"window_ms": 10.0, "gpu_busy_ms": 9.2, "gpu_idle_ms": 0.8, "gpu_idle_pct": 8.0,
                        "total_kernel_launches": 10, "h2d_calls": 0, "d2h_calls": 0},
            "kernels": [],
        }), encoding="utf-8")
        ok_m, m_rep = diff_mod.diff_matrix([f"ctx={b_ns}:{a_ns}"])
        self.assertEqual(m_rep["kind"], "diff_matrix")
        self.assertFalse(ok_m, "gpu_idle_pct regression +7pp must fail diff gate")

        # 9) cost_model.py: k-suffix scales by 1000x and flat y returns r2=None (valid JSON, no NaN)
        for ctx, ms in [(4, 14.0), (16, 26.0), (64, 74.0)]:
            (self.td / f"k{ctx}.json").write_text(json.dumps({
                "kind": "nsys",
                "summary": {"window_ms": ms, "total_kernel_launches": ctx},
            }), encoding="utf-8")
        cm_rep = cm_mod.fit_cost_model_from_nsys([
            f"4k={self.td/'k4.json'}", f"16k={self.td/'k16.json'}", f"64k={self.td/'k64.json'}",
        ], x_name="tokens")
        self.assertAlmostEqual(cm_rep["constant_ms"], 10.0, places=3)
        self.assertAlmostEqual(cm_rep["terms"]["tokens"], 0.001, places=6)
        flat_rep = cm_mod._fit_cost_rows("flat", [5.0, 5.0, 5.0], ["x"], [[1.0], [2.0], [3.0]])
        self.assertIsNone(flat_rep["r2"])
        json.dumps(flat_rep, allow_nan=False)

        # 10) parsing.py: space-delimited dim tuples (`128 1 1`) must NOT merge, while 3-digit thousands groups DO
        self.assertEqual(parse_mod.parse_dim_tuple("128 1 1"), 128)
        self.assertEqual(parse_mod.parse_dim_tuple("(1 024, 1, 1)"), 1024)
        self.assertEqual(parse_mod.parse_dim_tuple("(1 048 576, 1, 1)"), 1048576)

    def test_wave3_parsing_ncu_diff_ablate_cost_contracts(self) -> None:
        from gpu_diag_lib import ablate, cost_model, diff_tool, ncu_analyzer, parsing  # noqa: PLC0415

        # 1) parsing.py locale floats & comma-grouped dim tuples
        self.assertAlmostEqual(parsing.parse_locale_float("1 234,567"), 1234.567, places=6)
        self.assertAlmostEqual(parsing.parse_locale_float("1.234.567"), 1234567.0, places=3)
        self.assertIsNone(parsing.parse_locale_float("1,234,56"))
        self.assertEqual(parsing.parse_dim_tuple("(1,024, 1, 1)"), 1024)

        # 2) ncu_analyzer: missing dram_pct must NOT false-trigger MEMORY_BW_BOUND; shared_bc_total sums all 4
        k_cls = {
            "duration_us": 100.0,
            "metrics": {
                "gpu__time_duration.sum": 100.0,
                "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum": 10.0,
                "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum": 20.0,
                "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_atom.sum": 5000.0,
                "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ldgsts.sum": 6000.0,
            },
            "ncu_rules": [],
        }
        diags = ncu_analyzer._classify_ncu_kernel(k_cls)
        hl = k_cls["headline"]
        self.assertEqual(hl["shared_bc_total"], 11030)
        self.assertFalse(any(d["pattern"] == "MEMORY_BW_BOUND" for d in diags), diags)

        # 3) diff_tool: full=True disables [:20] truncation & multi-launch NCU keeps #0/#1 distinct
        b_ns = self.td / "w3_b.json"
        a_ns = self.td / "w3_a.json"
        ks_b = [{"short_name": f"k_{i}", "total_ms": 1.0, "avg_us": 10.0, "calls": 100} for i in range(25)]
        ks_a = [{"short_name": f"k_{i}", "total_ms": 0.9, "avg_us": 9.0, "calls": 100} for i in range(25)]
        b_ns.write_text(json.dumps({
            "kind": "nsys",
            "summary": {"window_ms": 25.0, "gpu_busy_ms": 25.0, "gpu_idle_ms": 0.0, "gpu_idle_pct": 0.0,
                        "total_kernel_launches": 2500, "h2d_calls": 0, "d2h_calls": 0},
            "kernels": ks_b,
        }), encoding="utf-8")
        a_ns.write_text(json.dumps({
            "kind": "nsys",
            "summary": {"window_ms": 22.5, "gpu_busy_ms": 22.5, "gpu_idle_ms": 0.0, "gpu_idle_pct": 0.0,
                        "total_kernel_launches": 2500, "h2d_calls": 0, "d2h_calls": 0},
            "kernels": ks_a,
        }), encoding="utf-8")
        ok_c, rep_c = diff_tool.diff_reports(b_ns, a_ns, full=False)
        ok_f, rep_f = diff_tool.diff_reports(b_ns, a_ns, full=True)
        self.assertTrue(ok_c and ok_f)
        self.assertEqual(len(rep_c["top_kernel_deltas"]), 20)
        self.assertEqual(len(rep_f["top_kernel_deltas"]), 25)

        b_nc = self.td / "w3_b_ncu.json"
        a_nc = self.td / "w3_a_ncu.json"
        b_nc.write_text(json.dumps({"kind": "ncu", "kernels": [
            {"short_name": "k_dup", "demangled_name": "k_dup", "headline": {"duration_us": 100.0}, "diagnoses": []},
            {"short_name": "k_dup", "demangled_name": "k_dup", "headline": {"duration_us": 200.0}, "diagnoses": []},
        ]}), encoding="utf-8")
        a_nc.write_text(json.dumps({"kind": "ncu", "kernels": [
            {"short_name": "k_dup", "demangled_name": "k_dup", "headline": {"duration_us": 100.0}, "diagnoses": []},
            {"short_name": "k_dup", "demangled_name": "k_dup", "headline": {"duration_us": 300.0}, "diagnoses": []},
        ]}), encoding="utf-8")
        ok_nc, rep_nc = diff_tool.diff_reports(b_nc, a_nc)
        self.assertFalse(ok_nc, "Second launch regression (200 -> 300 us) must not be overwritten!")
        self.assertEqual(len(rep_nc["kernels"]), 2)

        # 4) ablate: non-finite NaN metric match fails cleanly
        with self.assertRaises(RuntimeError):
            ablate.run_ablation(
                f'{sys.executable} -c "print(\'MS=nan\')"',
                [("v1", f'{sys.executable} -c "print(\'MS=10.0\')"')],
                warmup=0, iters=1, metric_regex=r"MS=([A-Za-z0-9.,+-]+)", use_gpu_lock=False,
            )

        # 5) cost_model: short_prompt_long_decode unit mismatch fails closed (ms_per_round vs window_ms)
        for ctx, ms in [(4, 5.0), (16, 10.0), (64, 30.0)]:
            (self.td / f"cm_{ctx}.json").write_text(json.dumps({
                "kind": "nsys",
                "summary": {"window_ms": ms * 10, "ms_per_round": ms, "rounds": 10, "total_kernel_launches": ctx * 10},
            }), encoding="utf-8")
        sp_j = self.td / "cm_short_no_rounds.json"
        sp_j.write_text(json.dumps({
            "kind": "nsys",
            "summary": {"window_ms": 100.0, "total_kernel_launches": 160},
        }), encoding="utf-8")
        with self.assertRaises(RuntimeError):
            cost_model.fit_cost_model_from_nsys(
                [f"4={self.td/'cm_4.json'}", f"16={self.td/'cm_16.json'}", f"64={self.td/'cm_64.json'}"],
                short_prompt_long_decode=sp_j,
                decode_pos=16.0,
            )

    def test_cycle2_parsing_json_diff_cost_model_and_cli_format_contracts(self) -> None:
        from gpu_diag_lib import cli_format, common, cost_model, diff_tool, parsing  # noqa: PLC0415

        # 1) C2-R2-05: parse_locale_float strict decimal/thousands & malformed rejections
        self.assertAlmostEqual(parsing.parse_locale_float("1234,567"), 1234.567)
        self.assertAlmostEqual(parsing.parse_locale_float("1,2e5"), 120000.0)
        for bad_num in ("1 2", "1,2,3.45", "1.23,45", ",500", ".234.567", "1_234"):
            self.assertIsNone(parsing.parse_locale_float(bad_num), f"Accepted malformed float: {bad_num!r}")

        # 2) C2-R2-06: parse_dim_tuple preserves 3D tuples without merging digits
        self.assertEqual(parsing.parse_dim_tuple("1 128 1"), 128)
        self.assertEqual(parsing.parse_dim_tuple("1 256 128"), 32768)
        self.assertEqual(parsing.parse_dim_tuple("(1,128,1)"), 128)
        self.assertEqual(parsing.parse_dim_tuple("4,256,1"), 1024)
        self.assertEqual(parsing.parse_dim_tuple("(1.024, 1, 1)"), 1024)

        # 3) C2-R2-07: atomic_write_json & sha256_canonical reject NaN/Inf fail-closed
        with self.assertRaises(ValueError):
            common.atomic_write_json(self.td / "bad_nan.json", {"x": float("nan")})
        with self.assertRaises(ValueError):
            parsing.sha256_canonical({"x": float("inf")})

        # 4) C2-R2-19: diff_reports joint sn_cnt (no false PURE-INT regression) + (anonymous namespace)
        b_nc = self.td / "c2_diff_b.json"
        a_nc = self.td / "c2_diff_a.json"
        b_nc.write_text(json.dumps({"kind": "ncu", "kernels": [
            {"short_name": "(anonymous namespace)::k_fp<64>", "demangled_name": "(anonymous namespace)::k_fp<64>", "headline": {"duration_us": 100.0}, "diagnoses": [{"pattern": "FP_PIPELINE_VIOLATION"}]},
            {"short_name": "(anonymous namespace)::k_fp<64>", "demangled_name": "(anonymous namespace)::k_fp<64>", "headline": {"duration_us": 100.0}, "diagnoses": [{"pattern": "FP_PIPELINE_VIOLATION"}]},
        ]}), encoding="utf-8")
        a_nc.write_text(json.dumps({"kind": "ncu", "kernels": [
            {"short_name": "(anonymous namespace)::k_fp<64>", "demangled_name": "(anonymous namespace)::k_fp<64>", "headline": {"duration_us": 95.0}, "diagnoses": [{"pattern": "FP_PIPELINE_VIOLATION"}]},
        ]}), encoding="utf-8")
        ok_d, rep_d = diff_tool.diff_reports(b_nc, a_nc)
        self.assertTrue(ok_d, rep_d)

        # 5) C2-R2-21: cost_model rejects bool metric, nan decode_pos, and null metric_key unit mismatch
        for ctx, ms in [(4, 5.0), (16, 10.0), (64, 30.0)]:
            (self.td / f"c2_cm_{ctx}.json").write_text(json.dumps({
                "kind": "nsys", "summary": {"window_ms": ms * 10, "ms_per_round": ms, "rounds": 10, "total_kernel_launches": ctx * 10},
            }), encoding="utf-8")
        sp_null = self.td / "c2_cm_null.json"
        sp_null.write_text(json.dumps({"kind": "nsys", "summary": {"window_ms": 100.0, "ms_per_round": None}}), encoding="utf-8")
        with self.assertRaises(RuntimeError):
            cost_model.fit_cost_model_from_nsys(
                [f"4={self.td/'c2_cm_4.json'}", f"16={self.td/'c2_cm_16.json'}", f"64={self.td/'c2_cm_64.json'}"],
                short_prompt_long_decode=sp_null, decode_pos=16.0,
            )
        with self.assertRaises(RuntimeError):
            cost_model.fit_cost_model_from_nsys(
                [f"4={self.td/'c2_cm_4.json'}", f"16={self.td/'c2_cm_16.json'}", f"64={self.td/'c2_cm_64.json'}"],
                short_prompt_long_decode=self.td / "c2_cm_16.json", decode_pos=float("nan"),
            )

        # 6) C2-R2-25: _print_ncu_summary renders shared_bc_atom/shared_bc_ldgsts when non-zero
        import io as _io  # noqa: PLC0415
        import contextlib as _cl  # noqa: PLC0415
        buf = _io.StringIO()
        with _cl.redirect_stdout(buf):
            cli_format._print_ncu_summary({
                "source": "test.ncu-rep",
                "kernel_count": 1,
                "kernels": [{
                    "launch_id": 0, "short_name": "k_bc_atom",
                    "headline": {"duration_us": 50.0, "shared_bc_ld": 0, "shared_bc_st": 0, "shared_bc_atom": 4096, "shared_bc_ldgsts": 1024},
                    "diagnoses": [], "ncu_rules": [],
                }],
            })
        self.assertIn("atom=4096", buf.getvalue())
        self.assertIn("ldgsts=1024", buf.getvalue())









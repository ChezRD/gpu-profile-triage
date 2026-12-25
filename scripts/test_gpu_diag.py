#!/usr/bin/env python3
"""Comprehensive end-to-end test suite for gpu_diag.py (all 12 subcommands + live GPU silicon)."""

from __future__ import annotations

import functools
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

SKILL_DIR = Path(__file__).resolve().parent.parent
DIAG = Path(__file__).resolve().parent / "gpu_diag.py"
RECIPES_DIR = SKILL_DIR / "references" / "recipes"
RECIPES_INDEX = SKILL_DIR / "references" / "recipes-index.md"


@functools.lru_cache(maxsize=1)
def _detect_local_gpu_arch() -> str | None:
    """Return local NVIDIA GPU arch tag (e.g. 'sm_89') or None if no live GPU is attached."""
    smi = shutil.which("nvidia-smi")
    if not smi:
        return None
    try:
        res = subprocess.run(
            [smi, "--query-gpu=compute_cap", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=5,
        )
        if res.returncode != 0:
            return None
        for ln in res.stdout.splitlines():
            m = re.match(r"\s*(\d+)\.(\d+)\s*$", ln)
            if m:
                return f"sm_{m.group(1)}{m.group(2)}"
    except Exception:
        return None
    return None


@functools.lru_cache(maxsize=1)
def _docker_daemon_ok() -> bool:
    if not shutil.which("docker"):
        return False
    try:
        res = subprocess.run(["docker", "info"], capture_output=True, text=True, timeout=5)
        return res.returncode == 0
    except Exception:
        return False


@functools.lru_cache(maxsize=16)
def _nvcc_supports_arch(arch: str) -> bool:
    nvcc = shutil.which("nvcc")
    if not nvcc:
        return False
    try:
        res = subprocess.run([nvcc, "--list-gpu-arch"], capture_output=True, text=True, timeout=5)
        if res.returncode == 0:
            base = arch.rstrip("a")
            return any(tok in res.stdout for tok in (arch, base.replace("sm_", "compute_")))
    except Exception:
        pass
    return arch in ("sm_80", "sm_86", "sm_89", "sm_90a")


@functools.lru_cache(maxsize=1)
def _jscpd_available() -> bool:
    sys.path.insert(0, str(DIAG.parent))
    from gpu_diag_lib.hygiene_tool import _find_jscpd_bin
    return _find_jscpd_bin() is not None


def run_diag(*args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    cmd = [sys.executable, str(DIAG), *args]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if check and res.returncode != 0:
        raise AssertionError(
            f"Command failed (rc={res.returncode}): {' '.join(cmd)}\n"
            f"--- STDOUT ---\n{res.stdout}\n--- STDERR ---\n{res.stderr}"
        )
    return res


class GpuDiagAllScenariosTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        # Isolate test Docker pool containers from any live concurrent agent sessions on the same host.
        cls._prev_docker_ns = os.environ.get("GPU_TRIAGE_DOCKER_NAMESPACE")
        os.environ["GPU_TRIAGE_DOCKER_NAMESPACE"] = f"ut{os.getpid()}"

    @classmethod
    def tearDownClass(cls) -> None:
        try:
            if shutil.which("docker"):
                run_diag("docker", "down", check=False)
        finally:
            if cls._prev_docker_ns is None:
                os.environ.pop("GPU_TRIAGE_DOCKER_NAMESPACE", None)
            else:
                os.environ["GPU_TRIAGE_DOCKER_NAMESPACE"] = cls._prev_docker_ns

    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        self.td = Path(self._td.name)
        os.chmod(self.td, 0o777)

    def tearDown(self) -> None:
        self._td.cleanup()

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

    # 2. recipes index integrity, filtering, --read, fail-closed missing ID
    def test_02_recipes_index_integrity_and_cli(self) -> None:
        files = sorted(p.stem for p in RECIPES_DIR.glob("*.md"))
        self.assertEqual(len(files), 363)

        # Query all recipes as JSON
        res_all = run_diag("recipes", "--backend", "all", "--top", "500", "--json")
        payload = json.loads(res_all.stdout)
        self.assertEqual(payload["total_corpus"], 363)
        self.assertEqual(payload["matched"], 363)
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
            re.I,
        )
        for r in payload["recipes"]:
            for col in ("op", "bottleneck", "backend", "verdict", "hook"):
                self.assertIsNone(banned.search(r[col]), f"Banned token in {r['id']}.{col}: {r[col]}")

    # 3. audit source Pure-INT gate (clean vs all FP materialization classes + dead kernel + ban-regex)
    def test_03_audit_source_pure_int_gate_all_classes(self) -> None:
        clean_dir = self.td / "src_clean"
        clean_dir.mkdir()
        (clean_dir / "pure_int.cu").write_text(
            "__global__ void k_pure_int(const int8_t* __restrict__ a, const float* __restrict__ scale, int32_t* __restrict__ out) {\n"
            "    int tid = threadIdx.x;\n"
            "    out[tid] = (int32_t)a[tid];\n"
            "}\n"
            "void launch(const int8_t* a, const float* s, int32_t* o) { k_pure_int<<<1, 32>>>(a, s, o); }\n",
            encoding="utf-8",
        )
        clean_out = self.td / "audit_clean.json"
        res_clean = run_diag("audit", "--src-dir", str(clean_dir), "--strict-int", "--out", str(clean_out))
        self.assertEqual(res_clean.returncode, 0)
        ac = json.loads(clean_out.read_text(encoding="utf-8"))
        self.assertTrue(ac["pure_int_gate_passed"])
        self.assertEqual(ac["summary"]["fp_materialization_error_count"], 0)
        self.assertEqual(ac["summary"]["dead_global_kernel_count"], 0)

        dirty_dir = self.td / "src_dirty"
        dirty_dir.mkdir()
        (dirty_dir / "bad.cu").write_text(
            "#include <cuda_fp16.h>\n"
            "__global__ void k_dead_unused(int32_t* x) { x[0] = 1; }\n"
            "__global__ void k_gemm_fp16out(const int8_t* a, __half* d_ffn_out, float* d_residual, float* d_norm_out, float* d_logits, __half* d_kv_cache, float* d_tmp) {\n"
            "    int i = threadIdx.x;\n"
            "    d_ffn_out[i] = __float2half((float)a[i]);\n"
            "    d_residual[i] = (float)a[i];\n"
            "    d_norm_out[i] = (float)a[i];\n"
            "    d_logits[i] = (float)a[i];\n"
            "    d_kv_cache[i] = __float2half((float)a[i]);\n"
            "    d_tmp[i] = (float)a[i];\n"
            "}\n"
            "void host_bad(__half* d_out, float* d_res, float* d_norm, float* d_log, __half* d_kv, float* d_tmp) {\n"
            "    __half* d_scratch = nullptr;\n"
            "    cudaMalloc(&d_scratch, 1024 * sizeof(__half));\n"
            "    k_gemm_fp16out<<<1, 32>>>(nullptr, d_out, d_res, d_norm, d_log, d_kv, d_tmp);\n"
            "}\n",
            encoding="utf-8",
        )
        dirty_out = self.td / "audit_dirty.json"
        res_dirty = run_diag(
            "audit", "--src-dir", str(dirty_dir), "--strict-int", "--ban-regex", "fp16out", "--out", str(dirty_out),
            check=False,
        )
        self.assertEqual(res_dirty.returncode, 1)
        self.assertIn("FP_MATERIALIZATION_GATE_FAIL", res_dirty.stdout)
        self.assertIn("MATH/BIT FIX", res_dirty.stdout)
        ad = json.loads(dirty_out.read_text(encoding="utf-8"))
        self.assertFalse(ad["pure_int_gate_passed"])
        err_codes = {e["error_code"] for e in ad["fp_materialization_errors"]}
        for expected_code in (
            "FP_MAT_GEMM_EPILOGUE", "FP_MAT_RESIDUAL", "FP_MAT_NORM_ACTIVATION",
            "FP_MAT_LOGITS_HEAD", "FP_MAT_KV_OR_STATE", "FP_MAT_INTERMEDIATE_GENERIC",
        ):
            self.assertIn(expected_code, err_codes, f"Missing {expected_code} in {err_codes}")
        self.assertTrue(all(e.get("math_int_fix") for e in ad["fp_materialization_errors"]))
        self.assertEqual(ad["summary"]["dead_global_kernel_count"], 1)
        self.assertGreaterEqual(ad["summary"]["ban_hit_count"], 1)

        # show audit renders errors cleanly
        res_show = run_diag("show", str(dirty_out))
        self.assertIn("FP_MATERIALIZATION_GATE_FAIL", res_show.stdout)
        self.assertIn("k_dead_unused", res_show.stdout)

    # 4. Real CUDA binary audit (clean 0 B stack vs spilling STACK > 0)
    @unittest.skipUnless(shutil.which("nvcc") and shutil.which("cuobjdump"), "Requires nvcc + cuobjdump")
    def test_04_audit_real_cuda_binary_clean_and_spill(self) -> None:
        clean_cu = self.td / "clean_bin.cu"
        clean_cu.write_text(
            "#include <cuda_runtime.h>\n"
            "__global__ void k_clean(int* a) { int i = threadIdx.x; a[i] = a[i] + 1; }\n"
            "int main() { int* d = nullptr; cudaMalloc(&d, 128); k_clean<<<1, 32>>>(d); cudaDeviceSynchronize(); cudaFree(d); }\n",
            encoding="utf-8",
        )
        clean_exe = self.td / "clean_bin"
        subprocess.check_call(["nvcc", "-arch=sm_89", str(clean_cu), "-o", str(clean_exe)])
        out_c = self.td / "audit_bin_clean.json"
        res_c = run_diag("audit", "--binary", str(clean_exe), "--strict-int", "--out", str(out_c))
        self.assertEqual(res_c.returncode, 0)
        self.assertEqual(json.loads(out_c.read_text())["summary"]["binary_spill_count"], 0)

        spill_cu = self.td / "spill_bin.cu"
        spill_cu.write_text(
            "#include <cuda_runtime.h>\n"
            "__global__ void k_spill(int* a, int idx) {\n"
            "    volatile int local_arr[64];\n"
            "    for (int i = 0; i < 64; ++i) local_arr[i] = a[i] + i;\n"
            "    a[threadIdx.x] = local_arr[(idx + threadIdx.x) & 63];\n"
            "}\n"
            "int main() { int* d = nullptr; cudaMalloc(&d, 256); k_spill<<<1, 32>>>(d, 3); cudaDeviceSynchronize(); cudaFree(d); }\n",
            encoding="utf-8",
        )
        spill_exe = self.td / "spill_bin"
        subprocess.check_call(["nvcc", "-arch=sm_89", "-maxrregcount=24", str(spill_cu), "-o", str(spill_exe)])
        out_s = self.td / "audit_bin_spill.json"
        res_s = run_diag("audit", "--binary", str(spill_exe), "--strict-int", "--out", str(out_s), check=False)
        self.assertEqual(res_s.returncode, 1)
        self.assertIn("SPILL_GATE_FAIL", res_s.stdout)
        ds = json.loads(out_s.read_text())
        self.assertGreaterEqual(ds["summary"]["binary_spill_count"], 1)
        self.assertIn("k_spill", ds["binary_spills"][0]["symbol"])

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

    # 9. headroom false saturation, observer overhead, and advise decision routing (CONTINUE/DIAGNOSE/PIVOT/STOP)
    def test_09_headroom_and_advise_decisions(self) -> None:
        ns_sat = self.td / "ns_sat.json"
        ns_sat.write_text(json.dumps({
            "kind": "nsys", "source": "ns_sat", "gpu": {"name": "RTX 4060 Ti", "sm_count": 34, "bw_gb_s": 288.0, "vram_gb": 16.0},
            "warnings": [], "gpu_autonomy": {"autonomous_pass": True, "violations": []},
            "summary": {"window_ms": 100.0, "window_wall_ms": 100.0, "gpu_busy_ms": 99.0, "gpu_idle_ms": 1.0, "gpu_idle_pct": 1.0, "total_kernel_launches": 10, "distinct_kernels": 1, "h2d_calls": 0, "d2h_calls": 1, "d2d_calls": 0, "pageable_memcpy_calls": 0},
            "kernels": [{"short_name": "k_slow", "total_ms": 99.0, "calls": 10, "pct_kernel_time": 100.0, "avg_us": 9900.0, "grid_max": 34, "regs": 64, "flags": []}],
            "idle_gap_chains": [], "memcpy_summary": [], "runtime_sync_apis": [], "nsys_builtin_rules": [],
        }), encoding="utf-8")
        ncu_low = self.td / "ncu_low.json"
        ncu_low.write_text(json.dumps({
            "kind": "ncu", "source": "ncu_low", "kernel_count": 1,
            "kernels": [{"short_name": "k_slow", "demangled_name": "k_slow", "launch_id": "0", "launches": 1, "grid_blocks": 34, "headline": {"duration_us": 9900.0, "sm_pct": 15.0, "dram_pct": 18.0, "tensor_pct": 5.0}, "diagnoses": [{"pattern": "MEMORY_LATENCY_BOUND", "severity": "HIGH", "evidence": "long_sb", "fix": "prefetch"}], "ncu_rules": []}],
        }), encoding="utf-8")

        hr_fs = self.td / "hr_fs.json"
        run_diag("headroom", "--nsys", str(ns_sat), "--ncu", str(ncu_low), "--out", str(hr_fs))
        hrd = json.loads(hr_fs.read_text(encoding="utf-8"))
        self.assertTrue(hrd["false_saturation_alert"])
        self.assertEqual(hrd["verdict"], "CONTINUE")

        # Observer overhead > 25% -> DIAGNOSE
        hr_obs = self.td / "hr_obs.json"
        run_diag("headroom", "--nsys", str(ns_sat), "--ncu", str(ncu_low), "--reference-ms", "60.0", "--out", str(hr_obs))
        self.assertEqual(json.loads(hr_obs.read_text())["verdict"], "DIAGNOSE")

        # High attainable BW (>= 80%) WITH open AUDIT_FP_MAT_* must route to CONTINUE (not PIVOT!)
        hr_hi = self.td / "hr_hi.json"
        hr_hi.write_text(json.dumps({"kind": "headroom", "attainable_pct": 88.0, "unattributed_pct": 1.0, "false_saturation_alert": False}), encoding="utf-8")
        # Build real manifest via audit -> manifest so manifest_sha256 is authentic
        fp_src = self.td / "fp_src"
        fp_src.mkdir()
        (fp_src / "logit.cu").write_text("void alloc() { float* d_logits; cudaMalloc(&d_logits, 1024 * sizeof(float)); }\n", encoding="utf-8")
        au_fp = self.td / "au_fp.json"
        run_diag("audit", "--src-dir", str(fp_src), "--out", str(au_fp))
        mf_fp = self.td / "mf_fp.json"
        run_diag("manifest", "--audit", str(au_fp), "--out", str(mf_fp))
        mf_fp_data = json.loads(mf_fp.read_text(encoding="utf-8"))
        adv_fp = self.td / "adv_fp.json"
        run_diag("advise", str(mf_fp), "--headroom", str(hr_hi), "--out", str(adv_fp))
        self.assertEqual(json.loads(adv_fp.read_text())["decision"], "CONTINUE")

        # check-coverage MUST reject ACCEPT_TRADEOFF on AUDIT_FP_MAT_* without boundary tag, and accept WITH FINAL_HOST_IO_BOUNDARY in root_cause
        resp_fp = self.td / "resp_fp.json"
        resp_fp.write_text(json.dumps({
            "manifest_sha256": mf_fp_data["manifest_sha256"],
            "floor_formula": "1GB/288GBs",
            "dispositions": [
                {"id": f["id"], "verdict": "ACCEPT_TRADEOFF", "root_cause": "convenience", "plan_item": "none", "evidence": "skip fp"}
                for f in mf_fp_data["findings"]
            ],
        }), encoding="utf-8")
        self.assertEqual(run_diag("check-coverage", str(mf_fp), str(resp_fp), check=False).returncode, 1)

        resp_fp_ok = json.loads(resp_fp.read_text())
        for d in resp_fp_ok["dispositions"]:
            d["root_cause"] = "FINAL_HOST_IO_BOUNDARY: host logit export only"
            d["evidence"] = "Verified host boundary buffer"
        resp_fp.write_text(json.dumps(resp_fp_ok), encoding="utf-8")
        self.assertEqual(run_diag("check-coverage", str(mf_fp), str(resp_fp)).returncode, 0)

        # 0 findings -> STOP
        mf_empty = self.td / "mf_empty.json"
        mf_empty.write_text(json.dumps({"kind": "manifest", "manifest_sha256": "def", "finding_count": 0, "findings": []}), encoding="utf-8")
        adv_stop = self.td / "adv_stop.json"
        run_diag("advise", str(mf_empty), "--out", str(adv_stop))
        self.assertEqual(json.loads(adv_stop.read_text())["decision"], "STOP")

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

    # 13. audit --src-dir accepts a single .cu file (never silent false-pass!) and fails closed on missing path
    def test_13_audit_single_file_and_missing_path(self) -> None:
        single_cu = self.td / "solo_bad.cu"
        single_cu.write_text("__global__ void k(float* d_logits) { d_logits[0] = 1.0f; }\n", encoding="utf-8")
        res = run_diag("audit", "--src-dir", str(single_cu), "--strict-int", check=False)
        self.assertEqual(res.returncode, 1)
        self.assertIn("FP_MAT_LOGITS_HEAD", res.stdout)

        r_miss = run_diag("audit", "--src-dir", str(self.td / "no_such_dir"), check=False)
        self.assertNotEqual(r_miss.returncode, 0)
        self.assertIn("not found", r_miss.stderr)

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

    # 15. Partial NCU coverage (<60% of nsys GPU time) MUST NOT extrapolate to whole-model floor
    def test_15_headroom_rejects_partial_ncu_extrapolation(self) -> None:
        ns_p = self.td / "ns_multi.json"
        ns_p.write_text(json.dumps({
            "kind": "nsys", "source": "ns_multi", "gpu": {"name": "RTX 4060 Ti", "sm_count": 34, "bw_gb_s": 288.0, "vram_gb": 16.0},
            "warnings": [], "gpu_autonomy": {"autonomous_pass": True, "violations": []},
            "summary": {"window_ms": 100.0, "window_wall_ms": 100.0, "gpu_busy_ms": 99.0, "gpu_idle_ms": 1.0, "gpu_idle_pct": 1.0, "total_kernel_launches": 100, "distinct_kernels": 2, "h2d_calls": 0, "d2h_calls": 0, "d2d_calls": 0, "pageable_memcpy_calls": 0},
            "kernels": [
                {"short_name": "trit_verify<128>", "total_ms": 92.0, "calls": 64, "pct_kernel_time": 92.9, "avg_us": 1437.5, "grid_max": 128, "regs": 64, "flags": []},
                {"short_name": "k_gdn_tree_wy_ozaki2<24>", "total_ms": 7.0, "calls": 36, "pct_kernel_time": 7.1, "avg_us": 194.4, "grid_max": 32, "regs": 64, "flags": []},
            ],
            "idle_gap_chains": [], "memcpy_summary": [], "runtime_sync_apis": [], "nsys_builtin_rules": [],
        }), encoding="utf-8")
        # NCU has ONLY GDN (7.1% of trace time) — must refuse to claim whole-model floor!
        ncu_partial = self.td / "ncu_gdn_only.json"
        ncu_partial.write_text(json.dumps({
            "kind": "ncu", "source": "gdn_only", "kernel_count": 1,
            "kernels": [{"short_name": "k_gdn_tree_wy_ozaki2<24>", "headline": {"duration_us": 194.4, "dram_pct": 35.3, "tensor_pct": 3.9}, "diagnoses": [], "ncu_rules": []}],
        }), encoding="utf-8")
        hr_out = self.td / "hr_partial.json"
        run_diag("headroom", "--nsys", str(ns_p), "--ncu", str(ncu_partial), "--out", str(hr_out))
        hr = json.loads(hr_out.read_text(encoding="utf-8"))
        self.assertFalse(hr["ncu_coverage_sufficient"])
        self.assertLess(hr["ncu_coverage_pct"], 10.0)
        self.assertEqual(hr["verdict"], "DIAGNOSE")
        self.assertEqual(hr["physical_floor_ms"], 0.0)
        self.assertTrue(any("PARTIAL_NCU_COVERAGE" in w for w in hr["warnings"]))
        self.assertTrue(any("trit_verify" in m for m in hr["missing_top_kernels"]))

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

    # 17. audit + manifest catch CPU host polling/sleep loops (usleep(50)) even when nsys autonomy passes
    def test_17_audit_detects_cpu_host_polling_usleep(self) -> None:
        src = self.td / "poll_src"
        src.mkdir()
        (src / "main.cu").write_text(
            "#include <unistd.h>\n"
            "void wait_gpu(volatile int* h_done) { while (!*h_done) { usleep(50); } }\n",
            encoding="utf-8",
        )
        au_j = self.td / "au_poll.json"
        mf_j = self.td / "mf_poll.json"
        run_diag("audit", "--src-dir", str(src), "--out", str(au_j))
        au = json.loads(au_j.read_text(encoding="utf-8"))
        self.assertEqual(au["summary"]["host_polling_count"], 1)
        run_diag("manifest", "--audit", str(au_j), "--out", str(mf_j))
        mf = json.loads(mf_j.read_text(encoding="utf-8"))
        self.assertTrue(any(f["category"] == "AUDIT_HOST_POLLING_LOOP" for f in mf["findings"]))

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

    # 21. audit --binary counts SASS IMAD.WIDE/IMAD.HI vs FFMA pipe cycles and flags heavy IMAD.WIDE/HI tradeoffs
    @unittest.skipUnless(shutil.which("nvcc") and shutil.which("cuobjdump"), "Requires nvcc + cuobjdump")
    def test_21_audit_sass_imad_wide_hi_cycle_tradeoff(self) -> None:
        cu = self.td / "imad_tradeoff.cu"
        cu.write_text(
            "#include <cuda_runtime.h>\n"
            "#include <stdint.h>\n"
            "__global__ void k_heavy_imad_hi(const int32_t* a, const int32_t* b, const int32_t* c, int32_t* out, int32_t f0, int32_t f1, int32_t f2, int n) {\n"
            "    int i = blockIdx.x * blockDim.x + threadIdx.x;\n"
            "    if (i < n) {\n"
            "        int32_t s = __mulhi(a[i], f0) + __mulhi(b[i], f1) + __mulhi(c[i], f2);\n"
            "        out[i] = s;\n"
            "    }\n"
            "}\n"
            "__global__ void k_heavy_i64_q31(const int32_t* a, const int32_t* b, const int32_t* c, int32_t* out, int32_t f0, int32_t f1, int32_t f2, int n) {\n"
            "    int i = blockIdx.x * blockDim.x + threadIdx.x;\n"
            "    if (i < n) {\n"
            "        out[i] = (int32_t)(((int64_t)a[i] * f0 + (int64_t)b[i] * f1 + (int64_t)c[i] * f2) >> 31);\n"
            "    }\n"
            "}\n"
            "__global__ void k_native_ffma(const int32_t* a, const int32_t* b, const int32_t* c, int32_t* out, float f0, float f1, float f2, int n) {\n"
            "    int i = blockIdx.x * blockDim.x + threadIdx.x;\n"
            "    if (i < n) {\n"
            "        float s = fmaf((float)a[i], f0, fmaf((float)b[i], f1, (float)c[i] * f2));\n"
            "        out[i] = __float2int_rn(s);\n"
            "    }\n"
            "}\n"
            "int main() { return 0; }\n",
            encoding="utf-8",
        )
        exe = self.td / "imad_tradeoff"
        subprocess.check_call(["nvcc", "-O3", "-arch=sm_89", str(cu), "-o", str(exe)])
        out_j = self.td / "audit_imad.json"
        res = run_diag("audit", "--binary", str(exe), "--out", str(out_j), check=False)
        self.assertEqual(res.returncode, 2, f"Expected exit 2 on IMAD.WIDE/HI warnings:\n{res.stdout}\n{res.stderr}")
        d = json.loads(out_j.read_text(encoding="utf-8"))
        self.assertGreaterEqual(d["summary"]["imad_wide_hi_warning_count"], 2)
        self.assertIn("IMAD_WIDE_HI_CYCLE_TRADEOFF", res.stdout)
        warn_syms = [w["symbol"] for w in d["imad_wide_hi_warnings"]]
        self.assertTrue(any("k_heavy_imad_hi" in s for s in warn_syms))
        self.assertTrue(any("k_heavy_i64_q31" in s for s in warn_syms))
        self.assertFalse(any("k_native_ffma" in s for s in warn_syms))
        # Verify show --all / --full renders SASS pipe-cycle breakdown and warning
        rs = run_diag("show", str(out_j), "--all")
        self.assertIn("IMAD_WIDE_HI_CYCLE_TRADEOFF", rs.stdout)
        self.assertIn("SASS Pipe-Cycle Breakdown", rs.stdout)
        # Compact show is strictly shorter than --full
        rc = run_diag("show", str(out_j))
        self.assertLess(len(rc.stdout), len(rs.stdout))
        # Verify new recipe is indexed and readable
        rr = run_diag("recipes", "--read", "imad-wide-hi-vs-ffma-int-pipe-tradeoff")
        self.assertIn("IMAD.WIDE", rr.stdout)

    # 22. Anti-gaming PROVEN_FLOOR rejection, multi-path --src-dir + sibling caller scan, and headroom 0%-cov DIAGNOSE
    def test_22_anti_gaming_proven_floor_multi_srcdir_and_headroom_pivot_cap(self) -> None:
        # 1) Multi-path `--src-dir f1.cuh f2.cuh` + sibling test_*.cu caller eliminates false dead_global_kernels
        proj = self.td / "proj_multi"
        src = proj / "src"
        src.mkdir(parents=True)
        f1 = src / "skel_a.cuh"
        f2 = src / "skel_b.cuh"
        f1.write_text("template<int N> __global__ void k_live_tpl(int* a) { a[0] = N; }\n", encoding="utf-8")
        f2.write_text("__global__ void k_truly_dead(int* a) { a[0] = 1; }\n", encoding="utf-8")
        (proj / "test_skel.cu").write_text('#include "src/skel_a.cuh"\nvoid run(int* d) { k_live_tpl<32><<<1,1>>>(d); }\n', encoding="utf-8")
        au_j = self.td / "au_multi.json"
        run_diag("audit", "--src-dir", str(f1), str(f2), "--out", str(au_j))
        aud = json.loads(au_j.read_text(encoding="utf-8"))
        dead_names = [d["kernel"] for d in aud["dead_global_kernels"]]
        self.assertNotIn("k_live_tpl", dead_names)
        self.assertIn("k_truly_dead", dead_names)

        # 2) check-coverage MUST reject PROVEN_FLOOR stamped onto an active microarch defect (UNCOALESCED_GLOBAL_LD / MIO_THROTTLED)
        ncu_bad = self.td / "ncu_defects.json"
        ncu_bad.write_text(json.dumps({
            "kind": "ncu", "source": "ncu_defects", "kernel_count": 1,
            "kernels": [{
                "short_name": "k_sparse_demo",
                "headline": {"duration_us": 260.0, "dram_pct": 45.0, "sm_pct": 20.0},
                "diagnoses": [{"pattern": "UNCOALESCED_GLOBAL_LD", "severity": "HIGH", "evidence": "2.0/32 B/sector", "fix": "coalesce"}],
                "ncu_rules": [],
            }],
        }), encoding="utf-8")
        mf_j = self.td / "mf_defects.json"
        run_diag("manifest", "--ncu", str(ncu_bad), "--out", str(mf_j))
        mf = json.loads(mf_j.read_text(encoding="utf-8"))
        resp_fake = self.td / "resp_fake_floor.json"
        resp_fake.write_text(json.dumps({
            "manifest_sha256": mf["manifest_sha256"],
            "dispositions": [{
                "id": "F001", "verdict": "PROVEN_FLOOR",
                "root_cause": "Pretending uncoalesced load is at floor",
                "evidence": "260us DRAM=45%",
                "floor_formula": "50 MB / 288 GB/s = 173 us",
            }],
        }), encoding="utf-8")
        r_rej = run_diag("check-coverage", str(mf_j), str(resp_fake), check=False)
        self.assertEqual(r_rej.returncode, 1)
        self.assertIn("PROVEN_FLOOR` rejected on active defect", r_rej.stdout)

        # Honest ACCEPT_TRADEOFF passes check-coverage
        resp_ok = self.td / "resp_accept.json"
        resp_ok.write_text(json.dumps({
            "manifest_sha256": mf["manifest_sha256"],
            "dispositions": [{
                "id": "F001", "verdict": "ACCEPT_TRADEOFF",
                "root_cause": "Cold-only helper kernel; accepted because <0.5% of e2e",
                "evidence": "260us DRAM=45% UNCOALESCED_GLOBAL_LD",
            }],
        }), encoding="utf-8")
        self.assertEqual(run_diag("check-coverage", str(mf_j), str(resp_ok), check=False).returncode, 0)

        # 3) headroom with --ncu matching 0% MUST return DIAGNOSE even if --bytes-per-round gives >=80% attainable
        ns_j = self.td / "ns_nested.json"
        ns_j.write_text(json.dumps({
            "kind": "nsys", "gpu": {"bw_gb_s": 288.0},
            "summary": {"window_ms": 10.0, "gpu_busy_ms": 9.9, "gpu_idle_ms": 0.1, "total_kernel_launches": 10},
            "kernels": [
                {"short_name": "app::skeleton::k_moe<arch_rung::MmaTile<(int)32>, app::Policy<(int)6, (bool)1>>", "total_ms": 9.9, "pct_kernel_time": 100.0},
            ],
        }), encoding="utf-8")
        nc_zero = self.td / "nc_zero.json"
        nc_zero.write_text(json.dumps({
            "kind": "ncu", "kernels": [{"short_name": "unrelated_kernel", "headline": {"dram_pct": 90.0}}],
        }), encoding="utf-8")
        hr_z = self.td / "hr_zero.json"
        run_diag("headroom", "--nsys", str(ns_j), "--ncu", str(nc_zero), "--bytes-per-round", "2.7", "--bw-gb-s", "288.0", "--out", str(hr_z))
        self.assertEqual(json.loads(hr_z.read_text(encoding="utf-8"))["verdict"], "DIAGNOSE")

        # Nested template signature with raw `void ...(...)` still matches 100%
        nc_match = self.td / "nc_match.json"
        nc_match.write_text(json.dumps({
            "kind": "ncu", "kernels": [{"short_name": "void k_moe<MmaTile<32>, Policy<6, 1>>(const int*)", "headline": {"dram_pct": 88.5}}],
        }), encoding="utf-8")
        hr_m = self.td / "hr_match.json"
        run_diag("headroom", "--nsys", str(ns_j), "--ncu", str(nc_match), "--out", str(hr_m))
        hm = json.loads(hr_m.read_text(encoding="utf-8"))
        self.assertEqual(hm["ncu_coverage_pct"], 100.0)
        self.assertEqual(hm["verdict"], "PIVOT")

        # 4) _build_ncu_kernel_regex handles nested templates + optional namespaces recursively
        import importlib.util
        spec = importlib.util.spec_from_file_location("gpu_diag_mod", str(DIAG))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        real_r2b = "void app::skeleton::k_k0_gdp_wy_factor_i16<arch_rung::r2b_ada::MmaTile<(int)32>, app::skeleton::GdpWyDefaultPolicy>(const short *)"
        real_r1  = "void app::skeleton::k_k0_gdp_wy_factor_i16<arch_rung::r1_turing::MmaTile<(int)32>, app::skeleton::GdpWyDefaultPolicy>(const short *)"
        pat_any = mod._build_ncu_kernel_regex("k_k0_gdp_wy_factor_i16<MmaTile<32>, GdpWyDefaultPolicy>")
        pat_r2b = mod._build_ncu_kernel_regex("k_k0_gdp_wy_factor_i16<r2b_ada::MmaTile<32>, GdpWyDefaultPolicy>")
        import re as _re
        self.assertIsNotNone(_re.search(pat_any, real_r2b))
        self.assertIsNotNone(_re.search(pat_any, real_r1))
        self.assertIsNotNone(_re.search(pat_r2b, real_r2b))
        self.assertIsNone(_re.search(pat_r2b, real_r1))

    # 23. audit --strict-int catches __shared__ half/bf16/double and 2D/large __shared__ float tiles while allowing tiny 1D scalar/scale scratch
    def test_23_audit_smem_fp_tiles_strict_int_and_coverage_gate(self) -> None:
        # 1) Clean kernel with small 1D scale/warp-reduce __shared__ float scratch MUST pass --strict-int
        ok_dir = self.td / "smem_ok"
        ok_dir.mkdir()
        (ok_dir / "clean_smem.cu").write_text(
            "__global__ void k_clean(const int8_t* x, int32_t* out) {\n"
            "    __shared__ uint32_t sm_tile[16][32];\n"
            "    __shared__ float sm_red[8];\n"
            "    __shared__ float sm_red_grp[kGrp * 8];\n"
            "    __shared__ float sm_q_sc[32];\n"
            "    __shared__ float sm_beta[96];\n"
            "    out[threadIdx.x] = (int32_t)sm_tile[0][0] + (int32_t)sm_red[0] + (int32_t)sm_red_grp[0] + (int32_t)sm_q_sc[0] + (int32_t)sm_beta[0] + x[0];\n"
            "}\n"
            "void run_clean(const int8_t* x, int32_t* o) { k_clean<<<1, 32>>>(x, o); }\n",
            encoding="utf-8",
        )
        ok_j = self.td / "au_smem_ok.json"
        r_ok = run_diag("audit", "--src-dir", str(ok_dir), "--strict-int", "--out", str(ok_j), check=False)
        self.assertEqual(r_ok.returncode, 0, msg=r_ok.stdout + r_ok.stderr)
        ok_data = json.loads(ok_j.read_text(encoding="utf-8"))
        self.assertTrue(ok_data["pure_int_gate_passed"])
        self.assertEqual(ok_data["summary"]["smem_fp_tile_error_count"], 0)
        self.assertEqual(ok_data["summary"]["smem_fp_scratch_count"], 4)

        # 2) Kernel with __shared__ half + 2D/large __shared__ float tiles MUST FAIL --strict-int
        bad_dir = self.td / "smem_bad"
        bad_dir.mkdir()
        (bad_dir / "bad_smem.cu").write_text(
            "__global__ void k_bad_smem(const int8_t* x, int32_t* out) {\n"
            "    alignas(16) __shared__ float sm_L[96][kLStride];\n"
            "    alignas(16) __shared__ float sm_ds[16][128 + Policy::kSmemDsPad];\n"
            "    __shared__ float sm_g[32][32];\n"
            "    __shared__ float sm_q[16][128], sm_k[16][128];\n"
            "    __shared__ float sm_h[1024];\n"
            "    __shared__ alignas(16) half sm_rot[kSiluMul ? 17408 : 1];\n"
            "    out[0] = (int32_t)(sm_L[0][0] + sm_ds[0][0] + sm_g[0][0] + sm_q[0][0] + sm_k[0][0] + sm_h[0]) + (int32_t)sm_rot[0] + x[0];\n"
            "}\n"
            "void run_bad(const int8_t* x, int32_t* o) { k_bad_smem<<<1, 32>>>(x, o); }\n",
            encoding="utf-8",
        )
        bad_j = self.td / "au_smem_bad.json"
        r_bad = run_diag("audit", "--src-dir", str(bad_dir), "--strict-int", "--out", str(bad_j), check=False)
        self.assertEqual(r_bad.returncode, 1)
        self.assertIn("FP_MAT_SMEM_FLOAT_TILE", r_bad.stdout)
        self.assertIn("FP_MAT_SMEM_HALF_OR_FP64", r_bad.stdout)
        self.assertIn("__shared__ float sm_L[96][kLStride]", r_bad.stdout)
        self.assertIn("__shared__ half sm_rot[kSiluMul ? 17408 : 1]", r_bad.stdout)
        bad_data = json.loads(bad_j.read_text(encoding="utf-8"))
        self.assertFalse(bad_data["pure_int_gate_passed"])
        self.assertEqual(bad_data["summary"]["smem_fp_tile_error_count"], 7)
        bufs = {e["buffer"] for e in bad_data["fp_materialization_errors"]}
        for exp in (
            "sm_L[96][kLStride]",
            "sm_ds[16][128 + Policy::kSmemDsPad]",
            "sm_g[32][32]",
            "sm_q[16][128]",
            "sm_k[16][128]",
            "sm_h[1024]",
            "sm_rot[kSiluMul ? 17408 : 1]",
        ):
            self.assertIn(exp, bufs)

        # 3) Manifest + check-coverage: ACCEPT_TRADEOFF on SMEM_HALF is ALWAYS rejected; SMEM_FLOAT_TILE requires OZAKI_FP32_BOUNDARY
        mf_j = self.td / "mf_smem.json"
        run_diag("manifest", "--audit", str(bad_j), "--out", str(mf_j))
        mf = json.loads(mf_j.read_text(encoding="utf-8"))
        by_cat = {f["category"]: f["id"] for f in mf["findings"]}
        self.assertIn("AUDIT_FP_MAT_SMEM_FLOAT_TILE", by_cat)
        self.assertIn("AUDIT_FP_MAT_SMEM_HALF_OR_FP64", by_cat)
        resp_bad = self.td / "resp_smem_bad.json"
        resp_bad.write_text(json.dumps({
            "manifest_sha256": mf["manifest_sha256"],
            "dispositions": [
                {"id": by_cat["AUDIT_FP_MAT_SMEM_FLOAT_TILE"], "verdict": "ACCEPT_TRADEOFF", "root_cause": "lazy excuse", "evidence": "audit"},
                {"id": by_cat["AUDIT_FP_MAT_SMEM_HALF_OR_FP64"], "verdict": "ACCEPT_TRADEOFF", "root_cause": "OZAKI_FP32_BOUNDARY fake", "evidence": "audit"},
            ],
        }), encoding="utf-8")
        r_cov_bad = run_diag("check-coverage", str(mf_j), str(resp_bad), check=False)
        self.assertEqual(r_cov_bad.returncode, 1)
        self.assertIn("unconditionally rejects", r_cov_bad.stdout)
        self.assertIn("OZAKI_FP32_BOUNDARY", r_cov_bad.stdout)

        resp_ok = self.td / "resp_smem_ok.json"
        resp_ok.write_text(json.dumps({
            "manifest_sha256": mf["manifest_sha256"],
            "dispositions": [
                {"id": by_cat["AUDIT_FP_MAT_SMEM_FLOAT_TILE"], "verdict": "ACCEPT_TRADEOFF", "root_cause": "OZAKI_FP32_BOUNDARY: L^-1 triangular inverse requires FP32 dynamic range; sm_ds stays in 2 CTA/SM budget", "evidence": "audit"},
                {"id": by_cat["AUDIT_FP_MAT_SMEM_HALF_OR_FP64"], "verdict": "FIX_NOW", "root_cause": "sm_rot uses half in SMEM", "evidence": "audit", "plan_item": "Replace sm_rot with int8_t + ue8m7_t"},
            ],
        }), encoding="utf-8")
        r_cov_ok = run_diag("check-coverage", str(mf_j), str(resp_ok), check=False)
        self.assertEqual(r_cov_ok.returncode, 0, msg=r_cov_ok.stdout)

    # 24. Anti-rubber-stamp (100% ACCEPT_TRADEOFF), stale-profile mtime gate, and test_*.cu caller-only exclusion in audit
    def test_24_anti_rubber_stamp_stale_profile_and_test_harness_exclusion(self) -> None:
        # 1) audit --src-dir prod.cuh test_prod.cu excludes test_prod.cu from FP_MAT while still using it for dead_global_kernels
        proj = self.td / "proj_harness"
        proj.mkdir()
        prod = proj / "skel_int.cuh"
        prod.write_text(
            "__global__ void k_int_only(const int8_t* a, int32_t* out) { out[threadIdx.x] = (int32_t)a[threadIdx.x]; }\n",
            encoding="utf-8",
        )
        harness = proj / "test_skel_int.cu"
        harness.write_text(
            '#include "skel_int.cuh"\n'
            "void run(float* d_rlog, float* d_wlog, const int8_t* a, int32_t* out) {\n"
            "    cudaMalloc(&d_rlog, 1024 * sizeof(float));\n"
            "    k_int_only<<<1, 32>>>(a, out);\n"
            "}\n",
            encoding="utf-8",
        )
        au_j = self.td / "au_harness.json"
        r_au = run_diag("audit", "--src-dir", str(prod), str(harness), "--strict-int", "--out", str(au_j), check=False)
        self.assertEqual(r_au.returncode, 0, msg=r_au.stdout + r_au.stderr)
        aud = json.loads(au_j.read_text(encoding="utf-8"))
        self.assertTrue(aud["pure_int_gate_passed"])
        self.assertEqual(aud["summary"]["fp_materialization_error_count"], 0)
        self.assertEqual(aud["summary"]["dead_global_kernel_count"], 0)
        self.assertIn("test_skel_int.cu", aud["skipped_test_harness_files"])

        # 2) Anti-rubber-stamp: 100% ACCEPT_TRADEOFF across >=3 findings with >=2 HIGH defects MUST FAIL unless --headroom proves PIVOT/STOP
        ncu_hi = self.td / "ncu_multi_hi.json"
        ncu_hi.write_text(json.dumps({
            "kind": "ncu", "source": "ncu_multi_hi", "kernel_count": 3,
            "kernels": [
                {"short_name": "k_a", "headline": {"duration_us": 50.0, "dram_pct": 25.0, "sm_pct": 30.0},
                 "diagnoses": [{"pattern": "SMEM_BANK_CONFLICTS", "severity": "HIGH", "evidence": "BC=2000", "fix": "pad"}], "ncu_rules": []},
                {"short_name": "k_b", "headline": {"duration_us": 30.0, "dram_pct": 40.0, "sm_pct": 35.0},
                 "diagnoses": [{"pattern": "BARRIER_BOUND", "severity": "HIGH", "evidence": "bar=24", "fix": "merge"}], "ncu_rules": []},
                {"short_name": "k_c", "headline": {"duration_us": 5.0, "dram_pct": 12.0, "sm_pct": 5.0},
                 "diagnoses": [{"pattern": "SM_STARVED", "severity": "MEDIUM", "evidence": "waves=0.3", "fix": "widen"}], "ncu_rules": []},
            ],
        }), encoding="utf-8")
        mf_j = self.td / "mf_rubber.json"
        run_diag("manifest", "--ncu", str(ncu_hi), "--audit", str(au_j), "--out", str(mf_j))
        mf = json.loads(mf_j.read_text(encoding="utf-8"))
        resp_all_accept = self.td / "resp_all_accept.json"
        resp_all_accept.write_text(json.dumps({
            "manifest_sha256": mf["manifest_sha256"],
            "dispositions": [
                {"id": f["id"], "verdict": "ACCEPT_TRADEOFF", "root_cause": "Accepted everything", "evidence": f["title"]}
                for f in mf["findings"]
            ],
        }), encoding="utf-8")
        r_rub1 = run_diag("check-coverage", str(mf_j), str(resp_all_accept), check=False)
        self.assertEqual(r_rub1.returncode, 1)
        self.assertIn("RUBBER-STAMP REJECTED", r_rub1.stdout)

        # With headroom verdict=CONTINUE -> ALSO rejected
        hr_cont = self.td / "hr_cont.json"
        hr_cont.write_text(json.dumps({"kind": "headroom", "verdict": "CONTINUE", "attainable_pct": 25.9, "false_saturation_alert": True}), encoding="utf-8")
        r_rub2 = run_diag("check-coverage", str(mf_j), str(resp_all_accept), "--headroom", str(hr_cont), check=False)
        self.assertEqual(r_rub2.returncode, 1)
        self.assertIn("RUBBER-STAMP REJECTED", r_rub2.stdout)

        # With headroom verdict=PIVOT -> allowed!
        hr_piv = self.td / "hr_piv.json"
        hr_piv.write_text(json.dumps({"kind": "headroom", "verdict": "PIVOT", "attainable_pct": 85.0, "false_saturation_alert": False}), encoding="utf-8")
        r_piv = run_diag("check-coverage", str(mf_j), str(resp_all_accept), "--headroom", str(hr_piv), check=False)
        self.assertEqual(r_piv.returncode, 0, msg=r_piv.stdout)

        # Or with >=1 FIX_NOW on top defect -> allowed even without --headroom!
        resp_fix = json.loads(resp_all_accept.read_text(encoding="utf-8"))
        resp_fix["dispositions"][0]["verdict"] = "FIX_NOW"
        resp_fix["dispositions"][0]["plan_item"] = "Eliminate 2000 BC via XOR swizzle"
        resp_fix_p = self.td / "resp_fix1.json"
        resp_fix_p.write_text(json.dumps(resp_fix), encoding="utf-8")
        r_fix = run_diag("check-coverage", str(mf_j), str(resp_fix_p), check=False)
        self.assertEqual(r_fix.returncode, 0, msg=r_fix.stdout)

        # 3) Stale profile gate: modifying prod.cuh AFTER manifest/audit generation MUST FAIL check-coverage!
        future_ts = time.time() + 10.0
        os.utime(prod, (future_ts, future_ts))
        r_stale = run_diag("check-coverage", str(mf_j), str(resp_fix_p), check=False)
        self.assertEqual(r_stale.returncode, 1)
        self.assertIn("STALE PROFILE", r_stale.stdout)
        self.assertIn("skel_int.cuh", r_stale.stdout)

    # 25. Unified toolchain: faial (constexpr fold + warp shim), ptxas-matrix (sm_61 + sm_89), sanitize (4 tools), hygiene, triage, diff zero-overlap, headroom rounds guard
    def test_25_unified_toolchain_subcommands_and_bugfixes(self) -> None:
        # 1) diff zero-overlap & unique template-rename fallback (never silent false PASS on renamed Policy<..., 1> -> Policy<..., 1, 2>)
        nc_b = self.td / "diff_b.json"
        nc_a_rename = self.td / "diff_a_ren.json"
        nc_a_disjoint = self.td / "diff_a_disj.json"
        nc_b.write_text(json.dumps({
            "kind": "ncu",
            "kernels": [{"short_name": "k_gemv<Pol<1>>", "headline": {"duration_us": 100.0, "shared_bc_ld": 0, "mio_stall_pct": 1.0}, "diagnoses": []}],
        }), encoding="utf-8")
        nc_a_rename.write_text(json.dumps({
            "kind": "ncu",
            "kernels": [{"short_name": "k_gemv<Pol<1, 2>>", "headline": {"duration_us": 145.0, "shared_bc_ld": 0, "mio_stall_pct": 1.0}, "diagnoses": []}],
        }), encoding="utf-8")
        nc_a_disjoint.write_text(json.dumps({
            "kind": "ncu",
            "kernels": [{"short_name": "k_totally_other", "headline": {"duration_us": 10.0, "shared_bc_ld": 0, "mio_stall_pct": 1.0}, "diagnoses": []}],
        }), encoding="utf-8")
        r_ren = run_diag("diff", str(nc_b), str(nc_a_rename), "--max-regress-pct", "3.0", check=False)
        self.assertEqual(r_ren.returncode, 1)
        dr = json.loads(r_ren.stdout)
        self.assertFalse(dr["passed"])
        self.assertTrue(any("TEMPLATE_SIGNATURE_CHANGED" in w for w in dr.get("warnings", [])))
        self.assertTrue(any("+45.00%" in reg for reg in dr["regressions"]))

        r_disj = run_diag("diff", str(nc_b), str(nc_a_disjoint), check=False)
        self.assertEqual(r_disj.returncode, 1)
        self.assertIn("DIFF_ZERO_KERNEL_OVERLAP", r_disj.stdout)

        # 2) headroom ROUNDS_UNIT_MISMATCH guard: multi-round window without --rounds MUST return DIAGNOSE
        ns_multi = self.td / "ns_multi_rnd.json"
        ns_multi.write_text(json.dumps({
            "kind": "nsys", "gpu": {"bw_gb_s": 288.0},
            "summary": {"window_ms": 1122.0, "gpu_busy_ms": 1110.0, "gpu_idle_ms": 12.0, "total_kernel_launches": 1200},
            "kernels": [],
        }), encoding="utf-8")
        hr_mis = self.td / "hr_mis.json"
        run_diag("headroom", "--nsys", str(ns_multi), "--bytes-per-round", "6.3", "--bw-gb-s", "288.0", "--out", str(hr_mis))
        hm = json.loads(hr_mis.read_text(encoding="utf-8"))
        self.assertEqual(hm["verdict"], "DIAGNOSE")
        self.assertTrue(any("ROUNDS_UNIT_MISMATCH" in w for w in hm["warnings"]))

        # 3) hygiene (clean vs dirty)
        hy_dir = self.td / "hy_src"
        hy_dir.mkdir()
        (hy_dir / "clean.cuh").write_text("__global__ void k_ok(const int8_t* a, int32_t* o) { o[threadIdx.x] = a[threadIdx.x]; }\n", encoding="utf-8")
        r_hy_ok = run_diag("hygiene", str(hy_dir), "--strict", check=False)
        self.assertEqual(r_hy_ok.returncode, 0, msg=r_hy_ok.stdout)
        (hy_dir / "bad.cuh").write_text("#include <mma.h>\n// привет\n__global__ void k_b(int* x) { x[0] = 1; }\n", encoding="utf-8")
        r_hy_bad = run_diag("hygiene", str(hy_dir), "--strict", check=False)
        self.assertEqual(r_hy_bad.returncode, 1)
        self.assertIn("BAN-14_MMA_H", r_hy_bad.stdout)
        self.assertIn("NON_ASCII", r_hy_bad.stdout)

        # 4) triage one-shot pipeline produces all 4 artifacts atomically
        tr_dir = self.td / "triage_out"
        r_tr = run_diag("triage", "--nsys", str(ns_multi), "--ncu", str(nc_b), "--out-dir", str(tr_dir), "--read-recipes", "1")
        self.assertEqual(r_tr.returncode, 0)
        for fn in ("diag_manifest.json", "diag_headroom.json", "diag_advice.json", "diag_response.json"):
            self.assertTrue((tr_dir / fn).is_file(), f"Missing {fn}")

        # 5) Live faial (Docker): constexpr template folding + __shfl_xor_sync warp shim yields PASS DRF + non-empty BC=0!
        if shutil.which("docker"):
            cu_faial = self.td / "faial_tpl_shfl.cu"
            cu_faial.write_text(
                "#include <stdint.h>\n"
                "struct MyPol { static constexpr int kStride = 1; static constexpr int kPad = 0; };\n"
                "__global__ void k_shfl_tpl(const int32_t* __restrict__ inp, int32_t* __restrict__ out) {\n"
                "    __shared__ int32_t sm[128];\n"
                "    int tid = threadIdx.x;\n"
                "    int v = inp[tid];\n"
                "    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);\n"
                "    sm[tid * MyPol::kStride + MyPol::kPad] = v;\n"
                "    __syncthreads();\n"
                "    out[tid] = sm[tid * MyPol::kStride];\n"
                "}\n",
                encoding="utf-8",
            )
            fa_j = self.td / "diag_faial.json"
            r_fa = run_diag("faial", str(cu_faial), "--mode", "all", "-b", "128", "--strict-cost", "--out", str(fa_j), check=False)
            self.assertEqual(r_fa.returncode, 0, msg=r_fa.stdout + "\n" + r_fa.stderr)
            fad = json.loads(fa_j.read_text(encoding="utf-8"))
            self.assertTrue(fad["passed"])
            self.assertEqual(fad["drf"]["verdict"], "PASS")
            self.assertEqual(fad["cost"]["bc"]["verdict"], "PASS")
            self.assertEqual(fad["cost"]["bc"]["max_numeric_cost"], 0)
            self.assertGreaterEqual(fad["ast_meta"].get("folded_constants", 0), 2)

        # 6) Live ptxas-matrix across legacy sm_61 (Docker 12.4) + host sm_89 (13.4) + live sanitize (all 4 tools)
        if shutil.which("nvcc") and shutil.which("compute-sanitizer"):
            cu_mat = self.td / "mat_clean.cu"
            cu_mat.write_text(
                "#include <cuda_runtime.h>\n"
                "__global__ void k_mat_ok(const int* a, int* b, int n) {\n"
                "    __shared__ int sm[128];\n"
                "    int i = threadIdx.x;\n"
                "    sm[i] = (i < n) ? a[i] : 0;\n"
                "    __syncthreads();\n"
                "    if (i < n) b[i] = sm[i] + 1;\n"
                "}\n"
                "int main() {\n"
                "    int *da = nullptr, *db = nullptr; cudaMalloc(&da, 512); cudaMalloc(&db, 512);\n"
                "    cudaMemset(da, 0, 512); k_mat_ok<<<1, 128>>>(da, db, 128); cudaDeviceSynchronize();\n"
                "    cudaFree(da); cudaFree(db); return 0;\n"
                "}\n",
                encoding="utf-8",
            )
            pm_j = self.td / "diag_ptxas.json"
            archs = "sm_61,sm_89" if _docker_daemon_ok() else "sm_89"
            r_pm = run_diag("ptxas-matrix", str(cu_mat), "--archs", archs, "--max-regs", "64", "--out", str(pm_j), check=False)
            self.assertEqual(r_pm.returncode, 0, msg=r_pm.stdout + "\n" + r_pm.stderr)
            pmd = json.loads(pm_j.read_text(encoding="utf-8"))
            self.assertTrue(pmd["passed"])
            self.assertEqual(pmd["row_count"], len(archs.split(",")))

            gpu_arch = _detect_local_gpu_arch()
            if gpu_arch:
                exe_san = self.td / "mat_clean_bin"
                subprocess.check_call(["nvcc", "-O3", f"-arch={gpu_arch}", "-lineinfo", str(cu_mat), "-o", str(exe_san)])
                san_j = self.td / "diag_san.json"
                r_san = run_diag("sanitize", "--out", str(san_j), "--", str(exe_san), check=False)
                self.assertEqual(r_san.returncode, 0, msg=r_san.stdout + "\n" + r_san.stderr)
                sand = json.loads(san_j.read_text(encoding="utf-8"))
                self.assertTrue(sand["passed"])
                self.assertEqual(sand["total_errors"], 0)
                for t in ("memcheck", "initcheck", "racecheck", "synccheck"):
                    self.assertTrue(sand["tools"][t]["passed"])
                # show renders all new report kinds cleanly
                for p in (pm_j, san_j):
                    rs = run_diag("show", str(p))
                    self.assertGreater(len(rs.stdout.strip()), 10)

    # 26. KB integrity (272 recipes, 0 broken links, 0 repo-name leaks) + past-session diagnosis-to-recipe routing
    def test_26_kb_integrity_and_session_diagnosis_routing(self) -> None:
        import sys as _sys
        _sys.path.insert(0, str(DIAG.parent))
        import gpu_diag as gd
        from gpu_diag_lib.kb_routing import recommend_for_finding

        recipes = gd.load_recipe_index()
        self.assertGreaterEqual(len(recipes), 272)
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
        from gpu_diag_lib.kb_routing import recommend_for_finding
        from gpu_diag_lib import sanitize_tool

        recipes = gd.load_recipe_index()
        self.assertGreaterEqual(len(recipes), 309)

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

    # 28. sass-verify: live sm_89 nvcc + cuobjdump positive & negative probes
    @unittest.skipUnless(shutil.which("nvcc") and shutil.which("cuobjdump"), "Requires nvcc + cuobjdump")
    def test_28_sass_verify_live_sm89_positive_and_negative(self) -> None:
        cu = self.td / "sass_verify_probes.cu"
        cu.write_text(
            "#include <cuda_runtime.h>\n"
            "#include <stdint.h>\n"
            "__global__ void k_exp2_good(const float* __restrict__ x, float* __restrict__ out, int n) {\n"
            "    int i = blockIdx.x * blockDim.x + threadIdx.x;\n"
            "    if (i < n) {\n"
            "        float xc = fmaxf(x[i], -126.0f);\n"
            "        float xr = __fadd_rd(xc, 12582912.0f);\n"
            "        float k = xr - 12582912.0f;\n"
            "        float f = xc - k;\n"
            "        float p = fmaf(f, fmaf(f, 0.0558f, 0.2402f), 0.6931f) * f + 1.0f;\n"
            "        uint32_t bits = __float_as_uint(p) + (__float_as_uint(xr) << 23);\n"
            "        out[i] = __uint_as_float(bits);\n"
            "    }\n"
            "}\n"
            "__global__ void k_exp2_bad_f2i(const float* __restrict__ x, float* __restrict__ out, int n) {\n"
            "    int i = blockIdx.x * blockDim.x + threadIdx.x;\n"
            "    if (i < n) {\n"
            "        float xc = fmaxf(x[i], -126.0f);\n"
            "        int ki = __float2int_rz(floorf(xc));\n"
            "        float f = xc - (float)ki;\n"
            "        float p = fmaf(f, 0.6931f, 1.0f);\n"
            "        out[i] = __uint_as_float(__float_as_uint(p) + ((uint32_t)ki << 23));\n"
            "    }\n"
            "}\n"
            "__global__ void k_copy_vec128(const int4* __restrict__ src, int4* __restrict__ dst, int n) {\n"
            "    int i = blockIdx.x * blockDim.x + threadIdx.x;\n"
            "    if (i < n) dst[i] = src[i];\n"
            "}\n"
            "__global__ void k_copy_u16_degraded(const uint16_t* __restrict__ src, uint16_t* __restrict__ dst, int off, int n) {\n"
            "    int i = blockIdx.x * blockDim.x + threadIdx.x;\n"
            "    if (i < n) {\n"
            "        #pragma unroll\n"
            "        for (int j = 0; j < 8; ++j) dst[(i * 8) + off + j] = src[(i * 8) + off + j];\n"
            "    }\n"
            "}\n"
            "__global__ void k_match_atomic(const int* __restrict__ keys, int* __restrict__ hist, int n) {\n"
            "    int i = blockIdx.x * blockDim.x + threadIdx.x;\n"
            "    if (i < n) {\n"
            "        int k = keys[i];\n"
            "        unsigned active = __activemask();\n"
            "        unsigned peers = __match_any_sync(active, k);\n"
            "        int leader = __ffs(peers) - 1;\n"
            "        if ((threadIdx.x & 31) == leader) atomicAdd(&hist[k], __popc(peers));\n"
            "    }\n"
            "}\n"
            "__global__ void k_plain_atomic(const int* __restrict__ keys, int* __restrict__ hist, int n) {\n"
            "    int i = blockIdx.x * blockDim.x + threadIdx.x;\n"
            "    if (i < n) atomicAdd(&hist[keys[i]], 1);\n"
            "}\n"
            "__global__ void k_dp4a_pure(const int* __restrict__ a, const int* __restrict__ b, int* __restrict__ c, int n) {\n"
            "    int i = blockIdx.x * blockDim.x + threadIdx.x;\n"
            "    if (i < n) c[i] = __dp4a(a[i], b[i], 0);\n"
            "}\n"
            "int main() { return 0; }\n",
            encoding="utf-8",
        )
        exe = self.td / "sass_verify_probes"
        subprocess.check_call(["nvcc", "-O3", "-arch=sm_89", str(cu), "-o", str(exe)])

        # Positive checks MUST pass (exit 0)
        out_ok = self.td / "sv_ok.json"
        r1 = run_diag("sass-verify", str(exe), "--kernel", "k_exp2_good", "--expect", "cody_waite_exp2", "zero_spills", "--out", str(out_ok))
        self.assertIn("[PASS] cody_waite_exp2", r1.stdout)
        self.assertTrue(json.loads(out_ok.read_text(encoding="utf-8"))["passed"])
        r_show = run_diag("show", str(out_ok), "--full")
        self.assertIn("cody_waite_exp2", r_show.stdout)

        run_diag("sass-verify", str(exe), "--kernel", "k_copy_vec128", "--expect", "aligned_vec_copy", "zero_spills")
        run_diag("sass-verify", str(exe), "--kernel", "k_match_atomic", "--expect", "warp_match_atomics")
        run_diag("sass-verify", str(exe), "--kernel", "k_dp4a_pure", "--expect", "imma_s8")

        # Negative degradation checks MUST fail closed (exit 1)
        r_f2i = run_diag("sass-verify", str(exe), "--kernel", "k_exp2_bad_f2i", "--expect", "cody_waite_exp2", check=False)
        self.assertEqual(r_f2i.returncode, 1)
        self.assertIn("F2I", r_f2i.stdout)

        r_u16 = run_diag("sass-verify", str(exe), "--kernel", "k_copy_u16_degraded", "--expect", "aligned_vec_copy", check=False)
        self.assertEqual(r_u16.returncode, 1)
        self.assertIn("[FAIL] aligned_vec_copy", r_u16.stdout)

        r_plain = run_diag("sass-verify", str(exe), "--kernel", "k_plain_atomic", "--expect", "warp_match_atomics", check=False)
        self.assertEqual(r_plain.returncode, 1)

        # --list-methods and unknown method / 0-match regex fail closed
        lm = json.loads(run_diag("sass-verify", "--list-methods").stdout)
        self.assertGreaterEqual(lm["count"], 15)
        self.assertNotEqual(run_diag("sass-verify", str(exe), "--expect", "nonexistent_method", check=False).returncode, 0)
        self.assertNotEqual(run_diag("sass-verify", str(exe), "--kernel", "no_such_kernel_xyz", "--expect", "zero_spills", check=False).returncode, 0)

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

    # 30. BM25 full-text KB search & automated kb-lint gate
    def test_30_bm25_recipe_search_and_kb_lint_gate(self) -> None:
        # 1) Real 309-recipe KB MUST pass kb-lint cleanly
        lint_out = self.td / "kb_lint_ok.json"
        r_ok = run_diag("kb-lint", "--out", str(lint_out))
        self.assertIn("KB Lint: PASS", r_ok.stdout)
        ld = json.loads(lint_out.read_text(encoding="utf-8"))
        self.assertTrue(ld["passed"])
        self.assertEqual(ld["stats"]["indexed_recipes"], 363)
        self.assertEqual(ld["stats"]["recipe_files"], 363)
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
            "# `good-card`\n\n## Mechanism & Math\nSee [missing](missing-card.md) and vllm flag.\n\n## Actionable Rule\nDo X.\n",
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

    # 31. MoE router & expert cache simulator (route-sim)
    def test_31_route_sim_skewed_vs_uniform_and_jsonl(self) -> None:
        sk_out = self.td / "rs_skewed.json"
        r_sk = run_diag("route-sim", "--demo", "skewed", "--fraction", "0.3", "--out", str(sk_out), "--json")
        sk = json.loads(r_sk.stdout)
        self.assertEqual(sk["verdict"], "STRONG_SKEW_STATIC_PLUS_LIVE_CACHE")
        self.assertGreaterEqual(sk["static_minus_random_pts"], 10.0)
        self.assertGreater(sk["all"]["static"], sk["all"]["random"])
        self.assertGreaterEqual(sk["all"]["belady"], sk["all"]["heat"])
        self.assertIn("MoE Route Simulator", run_diag("show", str(sk_out)).stdout)

        un = json.loads(run_diag("route-sim", "--demo", "uniform", "--fraction", "0.3", "--json").stdout)
        self.assertEqual(un["verdict"], "WEAK_SKEW_LIVE_CACHE_PRIMARY")
        self.assertLess(un["static_minus_random_pts"], 10.0)
        self.assertGreater(un["all"]["belady"], un["all"]["static"])
        self.assertGreater(un["all"]["lru"], un["all"]["static"])

        # Custom JSONL trace with phase filtering
        tr = self.td / "trace.jsonl"
        lines = []
        for t in range(100):
            # Prefill touches uniform experts; decode strongly hits experts 0..3
            lines.append(json.dumps({"t": t, "layer": 0, "phase": "prefill", "experts": [t % 16, (t + 5) % 16]}))
            lines.append(json.dumps({"t": t, "layer": 0, "phase": "decode", "experts": [0, 1 if t % 2 == 0 else 2]}))
        tr.write_text("\n".join(lines) + "\n", encoding="utf-8")
        dec = json.loads(run_diag("route-sim", str(tr), "--phase", "decode", "--experts", "16", "--slots", "4", "--json").stdout)
        self.assertEqual(dec["phase"], "decode")
        self.assertEqual(dec["all"]["static"], 1.0)

    # 32. Experiment hypothesis ledger + single-method ablate + proof-packet completeness gate
    def test_32_ledger_ablate_and_proof_packet_gates(self) -> None:
        # 1) Hypothesis ledger with mandatory revisit_when + wiring into advise & triage
        lg_path = self.td / "hyp_ledger.jsonl"
        r_norev = run_diag(
            "ledger", "add", "--file", str(lg_path), "--id", "EXP-01", "--category", "gdn",
            "--verdict", "LOSE", "--summary", "M=24 WY tree slows decode", check=False,
        )
        self.assertNotEqual(r_norev.returncode, 0)

        run_diag(
            "ledger", "add", "--file", str(lg_path), "--id", "EXP-01", "--category", "gdn",
            "--verdict", "LOSE", "--summary", "M=24 WY tree drops SMEM occ to 1 CTA/SM",
            "--recipe-id", "gdn-wy-m16-smem-cliff-and-split-dv-waves",
            "--revisit-when", "Revisit on sm_90+ with >=228 KiB SMEM or when M=16 tile fits 2 CTA/SM",
            "--conditions", "sm_89,M=24", "--metrics", '{"delta_pct": 29.0}',
        )
        lg_list = json.loads(run_diag("ledger", "list", "--file", str(lg_path), "--verdict", "LOSE").stdout)
        self.assertEqual(lg_list["matched"], 1)
        lg_chk = json.loads(run_diag("ledger", "check", "--file", str(lg_path), "--recipe-id", "gdn-wy-m16-smem-cliff-and-split-dv-waves").stdout)
        self.assertTrue(lg_chk["has_prior_failures"])
        self.assertEqual(lg_chk["warnings"][0]["code"], "ALREADY_TESTED_LOSE")

        # Wire ledger into advise & triage
        ncu_j = self.td / "ncu_gdn.json"
        ncu_j.write_text(json.dumps({
            "kind": "ncu", "source": "ncu_gdn", "kernel_count": 1,
            "kernels": [{
                "short_name": "k_k0_gdp_wy_apply_ozaki2",
                "headline": {"duration_us": 200.0, "dram_pct": 35.0, "sm_pct": 20.0},
                "diagnoses": [{"pattern": "SM_STARVED", "severity": "HIGH", "evidence": "waves=0.71 SMEM occ=19.3%", "fix": "split_dv"}],
                "ncu_rules": [],
            }],
        }), encoding="utf-8")
        adv_out = self.td / "adv_ledger.json"
        r_adv = run_diag("advise", str(ncu_j), "--ledger", str(lg_path), "--out", str(adv_out))
        self.assertIn("ALREADY_TESTED_LOSE", r_adv.stdout)
        adv_d = json.loads(adv_out.read_text(encoding="utf-8"))
        self.assertGreaterEqual(len(adv_d.get("ledger_warnings") or []), 1)

        tri_dir = self.td / "triage_ledger"
        r_tri = run_diag("triage", "--ncu", str(ncu_j), "--ledger", str(lg_path), "--out-dir", str(tri_dir))
        self.assertIn("Ledger warnings:", r_tri.stdout)

        # 2) Single-method ablation runner
        def _echo_ms(val: float) -> str:
            return f'{sys.executable} -c "print(\'MS={val}\')"'

        ab_out = self.td / "ablate_mix.json"
        r_ab_strict = run_diag(
            "ablate",
            "--champion", _echo_ms(10.0),
            "--variant", f"good_opt={_echo_ms(12.5)}",
            "--variant", f"harmful_opt={_echo_ms(9.0)}",
            "--variant", f"noop_opt={_echo_ms(10.05)}",
            "--metric-regex", r"MS=([0-9.]+)",
            "--warmup", "0", "--iters", "3", "--noise-pct", "2.0",
            "--no-gpu-lock", "--strict", "--out", str(ab_out),
            check=False,
        )
        self.assertEqual(r_ab_strict.returncode, 1)
        ab_d = json.loads(ab_out.read_text(encoding="utf-8"))
        by_m = {a["method"]: a for a in ab_d["attributions"]}
        self.assertEqual(by_m["good_opt"]["status"], "HELPED")
        self.assertEqual(by_m["harmful_opt"]["status"], "HARMFUL")
        self.assertEqual(by_m["harmful_opt"]["flag"], "HARMFUL_OR_NOOP_REMOVE")
        self.assertEqual(by_m["noop_opt"]["status"], "NOOP_NOISE")
        self.assertIn("Single-Method Ablation", run_diag("show", str(ab_out), "--full").stdout)

        r_ab_pass = run_diag(
            "ablate",
            "--champion", _echo_ms(10.0),
            "--variant", f"good_opt={_echo_ms(13.0)}",
            "--metric-regex", r"MS=([0-9.]+)",
            "--warmup", "0", "--iters", "3", "--no-gpu-lock", "--strict",
        )
        self.assertIn("ALL_HELPED", r_ab_pass.stdout)

        # 3) Proof packet builder & completeness validator
        ev_dir = self.td / "proof_ev"
        ev_dir.mkdir()
        p_ns = ev_dir / "nsys.json"
        p_nc = ev_dir / "ncu.json"
        p_hr = ev_dir / "hr.json"
        p_au = ev_dir / "au.json"
        p_fa = ev_dir / "fa.json"
        p_sa = ev_dir / "sa.json"
        p_df = ev_dir / "df.json"
        p_cv = ev_dir / "cv.json"
        p_ns.write_text(json.dumps({"kind": "nsys", "summary": {"window_ms": 10.0, "gpu_idle_pct": 0.5}, "gpu_autonomy": {"autonomous_pass": True}}), encoding="utf-8")
        p_nc.write_text(json.dumps({"kind": "ncu", "kernel_count": 2, "kernels": [{}, {}]}), encoding="utf-8")
        p_hr.write_text(json.dumps({"kind": "headroom", "ncu_coverage_pct": 85.0, "ncu_coverage_sufficient": True}), encoding="utf-8")
        p_au.write_text(json.dumps({"kind": "audit", "pure_int_gate_passed": True, "summary": {"binary_spill_count": 0, "fp_materialization_error_count": 0, "ban_hit_count": 0}}), encoding="utf-8")
        p_fa.write_text(json.dumps({"kind": "faial", "mode": "all", "passed": True, "kernels_analyzed": ["k1"], "failures": []}), encoding="utf-8")
        p_sa.write_text(json.dumps({"kind": "sanitize", "passed": True, "total_errors": 0, "tools": {"memcheck": {}}}), encoding="utf-8")
        p_df.write_text(json.dumps({"kind": "diff_matrix", "passed": True}), encoding="utf-8")
        p_cv.write_text(json.dumps({"passed": True, "errors": []}), encoding="utf-8")

        # Partial packet -> draft, --strict fails closed
        pkt_draft = self.td / "pkt_draft.json"
        r_draft = run_diag(
            "proof-packet", "--workload", "test_4k", "--claim", "100 tok/s",
            "--nsys", str(p_ns), "--out", str(pkt_draft), "--strict",
            check=False,
        )
        self.assertEqual(r_draft.returncode, 1)
        dd = json.loads(pkt_draft.read_text(encoding="utf-8"))
        self.assertEqual(dd["status"], "draft")
        self.assertGreaterEqual(len(dd["not_proven"]), 5)

        # Complete packet with clean git -> verdict, --validate --strict passes; tampering fails
        sys.path.insert(0, str(DIAG.parent))
        from gpu_diag_lib.proof_packet import build_proof_packet
        pkt_full_data = build_proof_packet(
            workload="dense_7b_64k",
            claim="100.8 tok/s @ 2535 MHz",
            nsys_path=p_ns, ncu_path=p_nc, headroom_path=p_hr, audit_path=p_au,
            faial_path=p_fa, sanitize_path=p_sa, diff_path=p_df, coverage_path=p_cv,
            parity_passed=True, parity_note="2-turn exact match",
            git_override={"repo_root": "/tmp", "commit_sha": "deadbeef1234", "branch": "main", "dirty": False},
        )
        self.assertEqual(pkt_full_data["status"], "verdict")
        self.assertEqual(pkt_full_data["not_proven"], [])
        pkt_full = self.td / "pkt_verdict.json"
        pkt_full.write_text(json.dumps(pkt_full_data, indent=2), encoding="utf-8")

        r_val_ok = run_diag("proof-packet", "--validate", str(pkt_full), "--strict")
        self.assertTrue(json.loads(r_val_ok.stdout)["passed"])
        self.assertIn("Proof Packet", run_diag("show", str(pkt_full)).stdout)

        # Dirty git or placeholder claim MUST fail --validate --strict
        pkt_bad = dict(pkt_full_data)
        pkt_bad["claim"] = "TODO"
        pkt_bad["git"] = dict(pkt_full_data["git"], dirty=True)
        pkt_bad_p = self.td / "pkt_bad.json"
        pkt_bad_p.write_text(json.dumps(pkt_bad), encoding="utf-8")
        r_val_bad = run_diag("proof-packet", "--validate", str(pkt_bad_p), "--strict", check=False)
        self.assertEqual(r_val_bad.returncode, 1)
        self.assertIn("dirty", r_val_bad.stdout)

    # 33. Low-bit LDSM/int16-IMAD/MXFP4/E0M3/SWAR/MoE-EF recipes, routing, BM25, and live sm_89 sass-verify
    @unittest.skipUnless(shutil.which("nvcc") and shutil.which("cuobjdump"), "Requires nvcc + cuobjdump")
    def test_33_lowbit_ldsm_int16_mxfp4_e0m3_swar_routing_and_sass_verify(self) -> None:
        sys.path.insert(0, str(DIAG.parent))
        import importlib.util
        spec = importlib.util.spec_from_file_location("gpu_diag_mod33", str(DIAG))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        from gpu_diag_lib.kb_routing import recommend_for_finding

        recipes = mod.load_recipe_index()
        self.assertEqual(len(recipes), 363)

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
            "#include <cuda_runtime.h>\n"
            "#include <stdint.h>\n"
            "__global__ void k_redux_pack(const float* __restrict__ x, uint32_t* __restrict__ out, float* __restrict__ mx) {\n"
            "    int i = threadIdx.x * 4;\n"
            "    float v0 = x[i], v1 = x[i+1], v2 = x[i+2], v3 = x[i+3];\n"
            "    float am = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));\n"
            "    uint32_t wm = __reduce_max_sync(0xFFFFFFFFu, __float_as_uint(am));\n"
            "    uint32_t packed;\n"
            "    asm(\"{ .reg .s32 p0, p1, p2, p3; .reg .b32 q; \"\n"
            "        \"cvt.rni.s32.f32 p0, %1; cvt.rni.s32.f32 p1, %2; \"\n"
            "        \"cvt.rni.s32.f32 p2, %3; cvt.rni.s32.f32 p3, %4; \"\n"
            "        \"cvt.pack.sat.s8.s32.b32 q, p3, p2, 0; \"\n"
            "        \"cvt.pack.sat.s8.s32.b32 %0, p1, p0, q; }\"\n"
            "        : \"=r\"(packed) : \"f\"(v0), \"f\"(v1), \"f\"(v2), \"f\"(v3));\n"
            "    out[threadIdx.x] = packed;\n"
            "    if (threadIdx.x == 0) mx[0] = __uint_as_float(wm);\n"
            "}\n"
            "__global__ void k_has_atomic(int* dst) { atomicAdd(dst, 1); }\n"
            "int main() { return 0; }\n",
            encoding="utf-8",
        )
        exe = self.td / "probe_new_sigs"
        subprocess.check_call(["nvcc", "-O3", "-arch=sm_89", str(cu), "-o", str(exe)])
        run_diag("sass-verify", str(exe), "--kernel", "k_redux_pack", "--expect", "redux_warp_max", "f2ip_pack_s8", "atom_red_zero", "zero_spills")
        r_atom_fail = run_diag("sass-verify", str(exe), "--kernel", "k_has_atomic", "--expect", "atom_red_zero", check=False)
        self.assertEqual(r_atom_fail.returncode, 1)

    @unittest.skipUnless(shutil.which("nvcc") and shutil.which("cuobjdump"), "Requires nvcc + cuobjdump")
    def test_34_sfu_magic_math_ozaki2_audit_and_sass_verify(self) -> None:
        sys.path.insert(0, str(DIAG.parent))
        import importlib.util
        spec = importlib.util.spec_from_file_location("gpu_diag_mod34", str(DIAG))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        from gpu_diag_lib.kb_routing import recommend_for_finding

        recipes = mod.load_recipe_index()
        self.assertEqual(len(recipes), 363)

        # 1. Routing & BM25 search for all 5 new SFU/Ozaki-II/SASS cards
        routing_cases = [
            (
                "mufu_rcp_rsq",
                {"id": "M01", "category": "NCU_KERNEL_TRIAGE", "severity": "HIGH", "impact_ms": 2.0,
                 "title": "SFU_OR_EPILOGUE_BOUND MUFU.RCP 0x7EF311C2 and MUFU.RSQ xu_pipe", "evidence": {}},
                "magic-rcp-and-rsqrt-fma-nr-sfu-offload",
            ),
            (
                "tanh_silu_f16x2",
                {"id": "M02", "category": "NCU_KERNEL_TRIAGE", "severity": "MEDIUM", "impact_ms": 1.5,
                 "title": "SiLU ex2.approx.f16x2 MUFU.TANH and MUFU.LG2 offload", "evidence": {}},
                "mufu-tanh-silu-vs-f16x2-split-and-lg2-offload-anti",
            ),
            (
                "ozaki2_crt_mod",
                {"id": "M03", "category": "NCU_KERNEL_TRIAGE", "severity": "HIGH", "impact_ms": 3.0,
                 "title": "Ozaki-2 CRT coprime moduli x % 253 IMAD.HI centered mod", "evidence": {}},
                "ozaki2-crt-coprime-moduli-and-fma-magic-mod-reduction",
            ),
            (
                "ozaki_unsigned_slice",
                {"id": "M04", "category": "NCU_KERNEL_TRIAGE", "severity": "MEDIUM", "impact_ms": 1.5,
                 "title": "Ozaki unsigned sub-leading slice u8.u8 exponent span", "evidence": {}},
                "ozaki-unsigned-subleading-slices-and-esc-adaptive-precision",
            ),
            (
                "sass_shortcuts",
                {"id": "M05", "category": "NCU_KERNEL_TRIAGE", "severity": "MEDIUM", "impact_ms": 1.0,
                 "title": "scalar F2I VQ_MUFU VIMNMX3 FMNMX3 FFMA2 fma.f32x2", "evidence": {}},
                "sm90-sm100-sass-pipe-shortcuts-f2ip-vimnmx3-ffma2",
            ),
        ]
        for label, finding, exp_id in routing_cases:
            res = recommend_for_finding(finding, recipes, backend="cuda", framework="native", max_try=3, max_anti=2)
            try_ids = [x["id"] for x in res["try_recipes"]]
            self.assertIn(exp_id, try_ids, f"[{label}] expected {exp_id} in try_recipes={try_ids}")

        b1 = json.loads(run_diag("recipes", "--search", "0x7EF311C2 rcp.approx 0x5F375A86 rsqrt Newton-Raphson", "--top", "3", "--json").stdout)
        self.assertEqual(b1["recipes"][0]["id"], "magic-rcp-and-rsqrt-fma-nr-sfu-offload")
        b2 = json.loads(run_diag("recipes", "--search", "Ozaki CRT coprime moduli 12582912 centered modulo", "--top", "3", "--json").stdout)
        self.assertEqual(b2["recipes"][0]["id"], "ozaki2-crt-coprime-moduli-and-fma-magic-mod-reduction")

        # 2. Live sm_89 compile: verify audit mufu_offload_warnings AND new sass-verify signatures
        cu = self.td / "probe_sfu_ozaki.cu"
        cu.write_text(
            "#include <cuda_runtime.h>\n"
            "#include <stdint.h>\n"
            "__global__ void k_mufu_heavy(const float* __restrict__ in, float* __restrict__ out, int n) {\n"
            "    int i = threadIdx.x;\n"
            "    float x0 = in[i], x1 = in[i+32], x2 = in[i+64], x3 = in[i+96];\n"
            "    float e0, r0, r1, r2, r3;\n"
            "    asm(\"ex2.approx.ftz.f32 %0, %1;\" : \"=f\"(e0) : \"f\"(-x0));\n"
            "    asm(\"rcp.approx.ftz.f32 %0, %1;\" : \"=f\"(r0) : \"f\"(1.0f + e0));\n"
            "    asm(\"rcp.approx.ftz.f32 %0, %1;\" : \"=f\"(r1) : \"f\"(x1));\n"
            "    asm(\"rcp.approx.ftz.f32 %0, %1;\" : \"=f\"(r2) : \"f\"(x2));\n"
            "    asm(\"rcp.approx.ftz.f32 %0, %1;\" : \"=f\"(r3) : \"f\"(x3));\n"
            "    out[i] = r0 + r1 + r2 + r3;\n"
            "}\n"
            "__global__ void k_magic_rcp_rsq(const float* __restrict__ in, float* __restrict__ out) {\n"
            "    int i = threadIdx.x;\n"
            "    float x = in[i];\n"
            "    float yr = __uint_as_float(0x7EF311C2u - __float_as_uint(x));\n"
            "    yr = __fmaf_rn(yr, __fmaf_rn(-x, yr, 1.0f), yr);\n"
            "    float ys = __uint_as_float(0x5F375A86u - (__float_as_uint(x) >> 1));\n"
            "    ys = __fmaf_rn(ys, __fmaf_rn(-0.5f * x, ys * ys, 0.5f), ys);\n"
            "    out[i] = yr + ys;\n"
            "}\n"
            "__global__ void k_tanh_mod(const float* __restrict__ in, float* __restrict__ out) {\n"
            "    int i = threadIdx.x;\n"
            "    float x = in[i];\n"
            "    float th;\n"
            "    asm(\"tanh.approx.f32 %0, %1;\" : \"=f\"(th) : \"f\"(0.5f * x));\n"
            "    float q = __fmaf_rn(x, 1.0f / 253.0f, 12582912.0f) - 12582912.0f;\n"
            "    float r = __fmaf_rn(-q, 253.0f, x);\n"
            "    out[i] = th + r;\n"
            "}\n"
            "int main() { return 0; }\n",
            encoding="utf-8",
        )
        exe = self.td / "probe_sfu_ozaki"
        subprocess.check_call(["nvcc", "-O3", "-arch=sm_89", str(cu), "-o", str(exe)])

        audit_json = self.td / "audit_sfu.json"
        r_sfu = run_diag("audit", "--binary", str(exe), "--out", str(audit_json), check=False)
        self.assertEqual(r_sfu.returncode, 2, f"Expected exit 2 on MUFU warnings:\n{r_sfu.stdout}\n{r_sfu.stderr}")
        ad = json.loads(audit_json.read_text(encoding="utf-8"))
        mwarns = ad.get("mufu_offload_warnings") or []
        self.assertTrue(any("k_mufu_heavy" in w["symbol"] for w in mwarns), f"Expected k_mufu_heavy in {mwarns}")
        heavy = next(w for w in mwarns if "k_mufu_heavy" in w["symbol"])
        self.assertGreaterEqual(heavy["mufu_breakdown"].get("RCP", 0), 4)
        self.assertIn("0x7EF311C2", heavy["advice"])
        self.assertIn("tanh.approx.f32", heavy["advice"])

        run_diag("sass-verify", str(exe), "--kernel", "k_magic_rcp_rsq", "--expect", "magic_rcp_nr", "magic_rsq_nr", "no_scalar_f2i_i2f")
        run_diag("sass-verify", str(exe), "--kernel", "k_tanh_mod", "--expect", "tanh_approx_f32", "fma_magic_mod", "no_scalar_f2i_i2f")

        # 3. recipes --read unique prefix resolution & close-match suggestion on typo
        r_pref = run_diag("recipes", "--read", "magic-rcp-and-rsqrt-fma-nr-sfu")
        self.assertIn("0x7EF311C2", r_pref.stdout)
        r_typo = run_diag("recipes", "--read", "cody-waite-fma-exp2-offload-zero-fp32-sfu", check=False)
        self.assertNotEqual(r_typo.returncode, 0)
        self.assertIn("Did you mean:", r_typo.stderr)
        self.assertIn("cody-waite-fma-exp2-offload-zero-f2i", r_typo.stderr)

        # 4. _expand_ncu_inputs resolves `/tmp/foo/*.ncu-repz` -> `/tmp/foo.ncu-repz` for single-file captures
        single_rep = self.td / "s5_v8_ncu.ncu-repz"
        single_rep.write_bytes(b"stub")
        resolved = mod._expand_ncu_inputs([self.td / "s5_v8_ncu" / "*.ncu-repz"])
        self.assertEqual(resolved, [single_rep])
        resolved_stem = mod._expand_ncu_inputs([self.td / "s5_v8_ncu"])
        self.assertEqual(resolved_stem, [single_rep])

    @unittest.skipUnless(shutil.which("nvcc") and shutil.which("cuobjdump"), "Requires nvcc + cuobjdump")
    def test_35_cli_contracts_boundaries_negatives_and_regressions(self) -> None:
        # Contract: SKILL.md + gpu_diag.py CLI behavior (observable stdout/stderr/exit codes only, zero private calls).

        # --- A. `recipes --read` boundary & error contracts ---
        # A1. Ambiguous prefix MUST fail closed (never silently pick one of multiple matches) and list candidates
        r_ambig = run_diag("recipes", "--read", "ozaki", check=False)
        self.assertNotEqual(r_ambig.returncode, 0, "Ambiguous prefix `ozaki` must fail closed")
        self.assertIn("not found", r_ambig.stderr.lower())

        # A2. Unrelated nonexistent ID MUST fail closed without bogus `Did you mean:` suggestions
        r_none = run_diag("recipes", "--read", "zzz-completely-nonexistent-99999", check=False)
        self.assertNotEqual(r_none.returncode, 0)
        self.assertNotIn("Did you mean:", r_none.stderr)

        # A3. Empty ID MUST fail closed
        r_empty = run_diag("recipes", "--read", "", check=False)
        self.assertNotEqual(r_empty.returncode, 0)

        # A4. Mixed batch [valid unique prefix, typo] MUST fail closed atomically
        r_mixed = run_diag(
            "recipes", "--read", "magic-rcp-and-rsqrt-fma-nr-sfu", "cody-waite-fma-exp2-offload-zero-fp32-sfu",
            check=False,
        )
        self.assertNotEqual(r_mixed.returncode, 0)
        self.assertIn("cody-waite-fma-exp2-offload-zero-f2i", r_mixed.stderr)

        # --- B. NCU single-file glob resolution & fail-closed boundaries via public CLI (`ncu` / `sass-stalls`) ---
        # B1. Single-file capture `/tmp/.../cap.ncu-repz` resolved from `/tmp/.../cap/*.ncu-repz` through CLI
        # (Use a real minimal NCU CSV saved as `.csv` AND verify `.ncu-repz` resolves past glob-not-found to ncu-import!)
        cap_repz = self.td / "single_cap.ncu-repz"
        cap_repz.write_bytes(b"not-a-real-ncu-repz")
        r_glob_resolved = run_diag("sass-stalls", str(self.td / "single_cap" / "*.ncu-repz"), check=False)
        self.assertIn("Resolved single-file NCU capture", r_glob_resolved.stderr)
        self.assertNotIn("matched 0 files", r_glob_resolved.stderr)

        # B2. When directory `existing_dir/` actually exists and is empty, MUST fail closed (must NOT steal sibling `existing_dir.ncu-repz`)
        ex_dir = self.td / "existing_dir"
        ex_dir.mkdir()
        (self.td / "existing_dir.ncu-repz").write_bytes(b"sibling")
        r_ex_dir = run_diag("sass-stalls", str(ex_dir / "*.ncu-repz"), check=False)
        self.assertNotEqual(r_ex_dir.returncode, 0)
        self.assertIn("matched 0 files", r_ex_dir.stderr)
        self.assertNotIn("Resolved single-file NCU capture", r_ex_dir.stderr)

        # B3. Nonexistent stem without extension MUST fail closed
        r_bad_stem = run_diag("sass-stalls", str(self.td / "no_such_capture"), check=False)
        self.assertNotEqual(r_bad_stem.returncode, 0)

        # --- C. Regression: F007 NSYS_BIMODAL_REGIME_DETECTED must NOT recommend speculative draft recipes ---
        mf = self.td / "mf_bimodal.json"
        mf.write_text(json.dumps({
            "kind": "manifest",
            "manifest_sha256": "0" * 64,
            "finding_count": 1,
            "findings": [{
                "id": "F007",
                "category": "NSYS_BIMODAL_REGIME_DETECTED",
                "severity": "HIGH",
                "impact_ms": 0.0,
                "title": "BIMODAL_REGIME_DETECTED: best-of-5 spread=87.31%, max_gap=30.61% -> mode_low=73.715 ms (n=3), mode_high=128.351 ms (n=2).",
                "evidence": {},
            }],
        }), encoding="utf-8")
        adv_out = self.td / "adv_bimodal.json"
        run_diag("advise", str(mf), "--backend", "cuda", "--out", str(adv_out))
        adv = json.loads(adv_out.read_text(encoding="utf-8"))
        f007_rec = adv["recommendations"][0]
        try_ids = [r["id"] for r in f007_rec["try_recipes"]]
        anti_ids = [r["id"] for r in f007_rec["anti_warnings"]]
        self.assertIn("bimodal-process-latching-and-telemetry-aliasing", anti_ids)
        self.assertNotIn("minicpm-official-dspark-draft-network", try_ids, f"Speculation recipe leaked into bimodal finding: {try_ids}")
        self.assertNotIn("spectree-cost-fit-and-draft-vocab-ceiling", try_ids, f"SpecTree recipe leaked into bimodal finding: {try_ids}")

        # --- D. Live sm_89 `audit` VQ_MUFU contention + zero false positives + negative `sass-verify` contracts ---
        cu = self.td / "probe_contracts.cu"
        cu.write_text(
            "#include <cuda_runtime.h>\n"
            "#include <stdint.h>\n"
            "__global__ void k_clean_fma(const float* __restrict__ in, float* __restrict__ out) {\n"
            "    int i = threadIdx.x;\n"
            "    float x = in[i];\n"
            "    out[i] = __fmaf_rn(x, 1.5f, 0.25f);\n"
            "}\n"
            "__global__ void k_vq_mufu_clash(const float* __restrict__ in, int* __restrict__ out) {\n"
            "    int i = threadIdx.x;\n"
            "    float a, b;\n"
            "    asm(\"rcp.approx.ftz.f32 %0, %1;\" : \"=f\"(a) : \"f\"(in[i]));\n"
            "    asm(\"rcp.approx.ftz.f32 %0, %1;\" : \"=f\"(b) : \"f\"(in[i + 32]));\n"
            "    out[i] = (int)(a + b);\n"
            "}\n"
            "__global__ void k_native_mod(const int* __restrict__ in, int* __restrict__ out) {\n"
            "    int i = threadIdx.x;\n"
            "    out[i] = in[i] % 253;\n"
            "}\n"
            "int main() { return 0; }\n",
            encoding="utf-8",
        )
        exe = self.td / "probe_contracts"
        subprocess.check_call(["nvcc", "-O3", "-arch=sm_89", str(cu), "-o", str(exe)])

        aud_out = self.td / "aud_contracts.json"
        r_aud_c = run_diag("audit", "--binary", str(exe), "--out", str(aud_out), check=False)
        self.assertEqual(r_aud_c.returncode, 2, f"Expected exit 2 on VQ_MUFU warning:\n{r_aud_c.stdout}\n{r_aud_c.stderr}")
        ad = json.loads(aud_out.read_text(encoding="utf-8"))
        mwarns = ad.get("mufu_offload_warnings") or []
        warn_syms = [w["symbol"] for w in mwarns]

        # D1. Clean FFMA kernel MUST NOT trigger mufu_offload_warnings (zero false positive)
        self.assertFalse(any("k_clean_fma" in s for s in warn_syms), f"False positive MUFU warning on k_clean_fma: {mwarns}")
        # D2. 2x MUFU + scalar F2I MUST trigger VQ_MUFU contention warning AND appear in `show` output
        clash = next((w for w in mwarns if "k_vq_mufu_clash" in w["symbol"]), None)
        self.assertIsNotNone(clash, f"Missed VQ_MUFU clash on k_vq_mufu_clash: {mwarns}")
        self.assertGreaterEqual(clash["scalar_f2i_i2f_ops"], 1)
        self.assertIn("VQ_MUFU", clash["advice"])
        r_show = run_diag("show", str(aud_out))
        self.assertIn("SASS SFU/MUFU Offload Candidates", r_show.stdout)
        self.assertIn("k_vq_mufu_clash", r_show.stdout)

        # D3. Negative `sass-verify` proofs: every new signature MUST fail closed (exit 1) when absent or forbidden op present
        for kern, sig in [
            ("k_clean_fma", "magic_rcp_nr"),
            ("k_clean_fma", "magic_rsq_nr"),
            ("k_clean_fma", "tanh_approx_f32"),
            ("k_native_mod", "fma_magic_mod"),
            ("k_vq_mufu_clash", "no_scalar_f2i_i2f"),
        ]:
            r_neg = run_diag("sass-verify", str(exe), "--kernel", kern, "--expect", sig, check=False)
            self.assertEqual(r_neg.returncode, 1, f"Expected sass-verify `{sig}` to FAIL on `{kern}`, got rc={r_neg.returncode}")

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

    def test_37_faial_prunes_dependent_template_patterns_and_captures_ocaml_exception(self) -> None:
        # Contract: uninstantiated FunctionDecl patterns inside FunctionTemplateDecl that contain
        # DependentSizedArrayType crash faial-drf 2024.08 (rc=125) even when unused; fold_cu_to_json_ast
        # MUST prune those uninstantiated patterns while preserving concrete instantiations.
        # Also _FAIAL_FATAL_RE MUST preserve the OCaml Failure(...) line after `internal error, uncaught exception:`.
        sys.path.insert(0, str(DIAG.parent))
        from gpu_diag_lib import faial_tool

        ast = {
            "kind": "TranslationUnitDecl",
            "inner": [
                {
                    "kind": "FunctionTemplateDecl",
                    "name": "k_gemv",
                    "inner": [
                        {"kind": "TemplateTypeParmDecl", "name": "Policy"},
                        {
                            "kind": "FunctionDecl",
                            "name": "k_gemv",
                            "inner": [
                                {"kind": "CUDAGlobalAttr"},
                                {
                                    "kind": "VarDecl",
                                    "name": "sm_w",
                                    "type": {
                                        "kind": "DependentSizedArrayType",
                                        "qualType": "uint4[kWColsU4]",
                                        "isDependent": True,
                                    },
                                },
                            ],
                        },
                        {
                            "kind": "FunctionDecl",
                            "name": "k_gemv",
                            "inner": [
                                {"kind": "CUDAGlobalAttr"},
                                {
                                    "kind": "VarDecl",
                                    "name": "sm_w",
                                    "type": {
                                        "kind": "ConstantArrayType",
                                        "qualType": "uint4[8]",
                                        "size": 8,
                                    },
                                },
                            ],
                        },
                    ],
                },
                {
                    "kind": "FunctionTemplateDecl",
                    "name": "k_unused_timma",
                    "inner": [
                        {"kind": "TemplateTypeParmDecl", "name": "Policy"},
                        {
                            "kind": "FunctionDecl",
                            "name": "k_unused_timma",
                            "inner": [
                                {"kind": "CUDAGlobalAttr"},
                                {
                                    "kind": "VarDecl",
                                    "name": "sm_w",
                                    "type": {"kind": "DependentSizedArrayType", "qualType": "uint4[kWColsU4]", "isDependent": True},
                                },
                            ],
                        },
                    ],
                },
            ],
        }
        folded, meta = faial_tool.fold_cu_to_json_ast(ast, fold_constexpr=True)
        self.assertEqual(len(folded["inner"]), 1, "Uninstantiated FunctionTemplateDecl with 0 remaining FunctionDecl must be removed completely")
        ftd_kids = folded["inner"][0]["inner"]
        fn_kids = [c for c in ftd_kids if isinstance(c, dict) and c.get("kind") == "FunctionDecl"]
        self.assertEqual(len(fn_kids), 1, f"Expected only concrete instantiation kept, got {len(fn_kids)}")
        self.assertEqual(fn_kids[0]["inner"][1]["type"]["kind"], "ConstantArrayType")
        self.assertGreaterEqual(meta.get("pruned_dependent_templates", 0), 1)

        ocaml_err = (
            "faial-drf: internal error, uncaught exception:\n"
            '           Failure("Internal error: the dimensions of an incomplete type uint4[kWColsU4]")\n'
        )
        m = faial_tool._FAIAL_FATAL_RE.search(ocaml_err)
        self.assertIsNotNone(m)
        self.assertIn("incomplete type uint4[kWColsU4]", m.group(0))

        # _FAIAL_WARN_RE must NOT swallow trailing JSON fields when faial-cost --json embeds an error string
        json_warn = '{"error":"Unsupported loop range: Range has thread-locals: {n_k}"},{"total_cost":"0"}'
        wm = faial_tool._FAIAL_WARN_RE.search(json_warn)
        self.assertIsNotNone(wm)
        self.assertNotIn("total_cost", wm.group(0))

    @unittest.skipUnless(shutil.which("nvcc") and shutil.which("cuobjdump"), "Requires nvcc + cuobjdump")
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

        # 2. _estimate_occupancy contract: sm_120a has 128 KiB (131072 B) SMEM, so 110 KiB fits 1 CTA/SM
        ctas_120, _, _ = ptxas_tool._estimate_occupancy("sm_120a", 64, 110 * 1024, 128)
        self.assertEqual(ctas_120, 1, "sm_120a has 128 KiB SMEM; 110 KiB must fit 1 CTA/SM")
        ctas_89, _, _ = ptxas_tool._estimate_occupancy("sm_89", 64, 110 * 1024, 128)
        self.assertEqual(ctas_89, 0, "sm_89 has 100 KiB SMEM; 110 KiB must not fit")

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

        # 3. docker status CLI JSON output
        st_res = run_diag("docker", "status", "--json", check=False)
        if shutil.which("docker") and st_res.returncode == 0:
            st = json.loads(st_res.stdout)
            self.assertEqual(st["kind"], "docker_status")
            self.assertTrue(st["daemon_ready"])
            targets = {im["target"]: im for im in st["images"]}
            self.assertEqual(set(targets.keys()), {"faial", "cuda-legacy", "cuda-modern"})

            # 4. Missing custom image fails closed (never overwrites user tag)
            cu = self.td / "k_min.cu"
            cu.write_text("__global__ void k_min(int* o){ o[threadIdx.x] = threadIdx.x; }\n", encoding="utf-8")
            bad = run_diag("faial", str(cu), "--image", "nonexistent-user-tag:0.0.0", "--no-auto-build", check=False)
            self.assertNotEqual(bad.returncode, 0)

    def test_41_faial_and_ptxas_reuse_warm_container_and_intrinsics(self) -> None:
        # Contract:
        # 1. `faial --mode all` parses modern CUDA 12.x/13.x intrinsics baked into gpu-triage-faial
        #    (dp4a, ldcs, stcs, funnelshift, brev, reduce_max_sync, match_any_sync, pipeline_memcpy_async,
        #    cuda_fp8.h) AND handles variable XOR-swizzle (benign QF_BV fallback in notes, passed=True)
        #    with zero external bitwise rules file.
        # 2. Two consecutive invocations reuse the SAME warm container (`container_reused=True` on run 2)
        #    and keep <=1 managed container per target.
        # 3. `docker down` leaves 0 managed containers; `session` mode leaves 0 containers immediately on exit.
        if not shutil.which("docker"):
            self.skipTest("docker not available")
        st_chk = run_diag("docker", "status", "--json", check=False)
        if st_chk.returncode != 0:
            self.skipTest("docker daemon unavailable")

        # Start from clean slate
        run_diag("docker", "down")
        cu = self.td / "k_intrinsics_xor.cu"
        cu.write_text(
            """\
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_pipeline.h>
#include <stdint.h>

__global__ void k_intrinsics_xor(const uint4* g_in, int32_t* g_out, __nv_fp8_e4m3* g_fp8) {
    __shared__ uint4 sm[128];
    int tid = threadIdx.x;
    int row = tid >> 3;
    int col = (tid & 7) ^ (row & 7);
    int swz = (row << 3) + col;
    __pipeline_memcpy_async(&sm[swz], &g_in[tid], 16u);
    __pipeline_commit();
    __pipeline_wait_prior(0);
    __syncthreads();
    uint4 v = __ldcs(&sm[swz]);
    int acc = __dp4a((int)v.x, (int)v.y, 0);
    unsigned int sh = __funnelshift_r(v.z, v.w, 4u);
    int mx = __reduce_max_sync(0xFFFFFFFFu, acc + (int)__brev(sh));
    unsigned int m = __match_any_sync(0xFFFFFFFFu, mx);
    float f = __exp2f(__log2f((float)(mx + (int)m + 1)));
    g_fp8[tid].__x = __nv_cvt_float_to_fp8(f, __NV_SATFINITE, __NV_E4M3);
    __stcs(&g_out[tid], mx);
}
""",
            encoding="utf-8",
        )
        out1 = self.td / "fa1.json"
        out2 = self.td / "fa2.json"
        r1 = run_diag("faial", str(cu), "--mode", "all", "-b", "128", "--docker-reuse", "pool", "--out", str(out1))
        self.assertEqual(r1.returncode, 0, r1.stdout + r1.stderr)
        d1 = json.loads(out1.read_text(encoding="utf-8"))
        self.assertTrue(d1["passed"], f"faial run 1 failed: {d1['failures']}")
        self.assertEqual(d1["docker"]["reuse_mode"], "pool")
        self.assertFalse(d1["docker"]["container_reused"])
        cid1 = d1["docker"]["container_id"]
        self.assertTrue(cid1)

        # Second invocation MUST reuse exact same container_id!
        r2 = run_diag("faial", str(cu), "--mode", "all", "-b", "128", "--docker-reuse", "pool", "--out", str(out2))
        self.assertEqual(r2.returncode, 0, r2.stdout + r2.stderr)
        d2 = json.loads(out2.read_text(encoding="utf-8"))
        self.assertTrue(d2["passed"], f"faial run 2 failed: {d2['failures']}")
        self.assertTrue(d2["docker"]["container_reused"], f"Expected pool reuse on 2nd call: {d2['docker']}")
        self.assertEqual(d2["docker"]["container_id"], cid1)

        # ptxas-matrix across legacy sm_61 (Docker 12.4) + host sm_89
        ptx_cu = self.td / "k_ptx_reuse.cu"
        ptx_cu.write_text("__global__ void k_ptx_reuse(const int* a, int* b){ int i = threadIdx.x; b[i] = a[i] + 1; }\n", encoding="utf-8")
        p_out1 = self.td / "pm1.json"
        p_out2 = self.td / "pm2.json"
        rp1 = run_diag("ptxas-matrix", str(ptx_cu), "--archs", "sm_61,sm_89", "--docker-reuse", "pool", "--out", str(p_out1))
        self.assertEqual(rp1.returncode, 0, rp1.stdout + rp1.stderr)
        pm1 = json.loads(p_out1.read_text(encoding="utf-8"))
        self.assertTrue(pm1["passed"])
        leg_cid1 = pm1["docker_sessions"]["cuda-legacy"]["container_id"]
        self.assertTrue(leg_cid1)

        rp2 = run_diag("ptxas-matrix", str(ptx_cu), "--archs", "sm_61,sm_89", "--docker-reuse", "pool", "--out", str(p_out2))
        self.assertEqual(rp2.returncode, 0, rp2.stdout + rp2.stderr)
        pm2 = json.loads(p_out2.read_text(encoding="utf-8"))
        self.assertTrue(pm2["docker_sessions"]["cuda-legacy"]["container_reused"])
        self.assertEqual(pm2["docker_sessions"]["cuda-legacy"]["container_id"], leg_cid1)

        # Verify at most 1 managed container per target
        st_mid = json.loads(run_diag("docker", "status", "--json").stdout)
        by_tgt = {}
        for c in st_mid["warm_containers"]:
            by_tgt.setdefault(c["target"], []).append(c["id"])
        for tgt, cids in by_tgt.items():
            self.assertLessEqual(len(cids), 1, f"Multiple warm containers leaked for {tgt}: {cids}")

        # `docker down` must leave 0 managed containers
        dn = json.loads(run_diag("docker", "down").stdout)
        self.assertEqual(dn["remaining_count"], 0)

        # `session` mode creates 1 ephemeral container and removes it immediately on exit (0 remaining)
        out_sess = self.td / "fa_sess.json"
        rs = run_diag("faial", str(cu), "--mode", "drf", "-b", "128", "--docker-reuse", "session", "--out", str(out_sess))
        self.assertEqual(rs.returncode, 0, rs.stdout + rs.stderr)
        ds = json.loads(out_sess.read_text(encoding="utf-8"))
        self.assertEqual(ds["docker"]["reuse_mode"], "session")
        st_after = json.loads(run_diag("docker", "status", "--json").stdout)
        self.assertEqual(len(st_after["warm_containers"]), 0, f"Session mode leaked container: {st_after['warm_containers']}")

    def test_42_kb_lint_portability_gate(self) -> None:
        # Contract: `kb-lint` catches hardcoded /home/ paths, forbidden project tokens, and missing Docker bundles.
        # Construct forbidden tokens dynamically so this test file itself stays clean.
        bad_home = "/" + "home" + "/alice/workspace/tool.py"
        bad_proj = "ci" + "nq-rs/forge"
        bad_xtask = "cargo " + "xtask forge"

        fake_skill = self.td / "portable_lint_skill"
        (fake_skill / "references" / "recipes").mkdir(parents=True)
        (fake_skill / "docker" / "faial_shims").mkdir(parents=True)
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
        ):
            (fake_skill / req).write_text("# clean\n", encoding="utf-8")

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

        # 2. Docker status, warm faial reuse, ptxas-matrix sm_61+sm_89, and zero-leak docker down
        if shutil.which("docker") and run_iso("docker", "status", "--json", check=False).returncode == 0:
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

    def test_44_ozaki_fp32_boundary_annotation_strict_verification(self) -> None:
        # Contract:
        # 1. Valid inline or preceding-line `// OZAKI_FP32_BOUNDARY(reason=tri_solve|ozaki_accum|wy_recurrence, proof=<numeric >=20 chars>)`
        #    on a static `__shared__ float` tile passes `audit --strict-int` and `hygiene --strict` while remaining visible
        #    in `verified_ozaki_fp32_boundaries` & `summary.ozaki_fp32_boundary_count`.
        # 2. Anti-gaming: bare tag, invalid reason, placeholder/non-numeric proof, `__shared__ half`, `extern __shared__ float`,
        #    and global `float*` MUST all fail closed (exit 1).
        good_cu = self.td / "ozaki_good.cu"
        good_cu.write_text(
            """\
__global__ void k_ozaki_good(const int* in, int* out) {
    // OZAKI_FP32_BOUNDARY(reason=tri_solve, proof=WY (I+L)^-1 cond=73.9 breaks BF16 at 9.6e-3 vs FP32 2.6e-7, 32KB <= 48KB 2CTA/SM)
    __shared__ float sm_L[64][64];
    __shared__ float sm_ds[16][132]; // OZAKI_FP32_BOUNDARY(reason=ozaki_accum, proof=dynamic ue8m7 span >= 2^12 requires FP32 accum 8448B, 2CTA/SM)
    int t = threadIdx.x;
    sm_L[0][t & 63] = (float)in[t];
    sm_ds[0][t & 127] = sm_L[0][t & 63];
    __syncthreads();
    out[t] = (int)sm_ds[0][t & 127];
}
""",
            encoding="utf-8",
        )
        aud_ok = self.td / "aud_oz_ok.json"
        r_aud = run_diag("audit", "--src-dir", str(good_cu), "--strict-int", "--full", "--out", str(aud_ok))
        self.assertEqual(r_aud.returncode, 0, r_aud.stdout)
        d_ok = json.loads(aud_ok.read_text(encoding="utf-8"))
        self.assertTrue(d_ok["pure_int_gate_passed"])
        self.assertEqual(d_ok["summary"]["fp_materialization_error_count"], 0)
        self.assertEqual(d_ok["summary"]["ozaki_fp32_boundary_count"], 2)
        self.assertEqual(len(d_ok["verified_ozaki_fp32_boundaries"]), 2)
        self.assertIn("Verified OZAKI_FP32_BOUNDARY SMEM tiles (2)", r_aud.stdout)

        hyg_ok = self.td / "hyg_oz_ok.json"
        r_hyg = run_diag("hygiene", str(good_cu), "--strict", "--out", str(hyg_ok))
        self.assertEqual(r_hyg.returncode, 0, r_hyg.stdout)
        self.assertEqual(json.loads(hyg_ok.read_text(encoding="utf-8"))["summary"]["ozaki_fp32_boundaries"], 2)

        # Negative anti-gaming cases (every single one MUST fail closed with exit 1)
        bad_cases = [
            ("bare_tag", "// OZAKI_FP32_BOUNDARY\n__shared__ float sm_bad[32][33];"),
            ("bad_reason", "// OZAKI_FP32_BOUNDARY(reason=convenience, proof=cond=73.9 8448B 2CTA/SM)\n__shared__ float sm_bad[32][33];"),
            ("non_numeric_proof", "// OZAKI_FP32_BOUNDARY(reason=tri_solve, proof=triangular inverse needs full float precision here)\n__shared__ float sm_bad[32][33];"),
            ("placeholder_proof", "// OZAKI_FP32_BOUNDARY(reason=tri_solve, proof=TODO fill cond=73.9 later 48KB)\n__shared__ float sm_bad[32][33];"),
            ("half_smem", "// OZAKI_FP32_BOUNDARY(reason=tri_solve, proof=cond=73.9 rel_L2=2.6e-7 8448B 2CTA/SM)\n__shared__ half sm_h[32][33];"),
            ("extern_smem", "// OZAKI_FP32_BOUNDARY(reason=ozaki_accum, proof=cond=73.9 rel_L2=2.6e-7 8448B 2CTA/SM)\nextern __shared__ float sm_dyn[];"),
            ("global_buf", "// OZAKI_FP32_BOUNDARY(reason=ozaki_accum, proof=cond=73.9 rel_L2=2.6e-7 8448B 2CTA/SM)\n__global__ void k_g(float* d_tmp) { d_tmp[0] = 1.0f; }"),
        ]
        for label, body in bad_cases:
            bf = self.td / f"oz_bad_{label}.cu"
            if "__global__" in body:
                bf.write_text(body + "\n", encoding="utf-8")
            else:
                bf.write_text(f"__global__ void k_{label}(int* o) {{\n{body}\no[0] = 0;\n}}\n", encoding="utf-8")
            rb = run_diag("audit", "--src-dir", str(bf), "--strict-int", check=False)
            self.assertEqual(rb.returncode, 1, f"Anti-gaming case `{label}` unexpectedly passed!\n{rb.stdout}")
            rh = run_diag("hygiene", str(bf), "--strict", check=False)
            self.assertEqual(rh.returncode, 1, f"hygiene --strict missed `{label}`!\n{rh.stdout}")

    # 45. Faial uninstantiated FunctionTemplateDecl pruning + symbolic BC strict gate + ptxas WARPSYNC thunk filter
    def test_45_faial_template_prune_symbolic_bc_and_ptxas_warpsync_thunks(self) -> None:
        import sys as _sys
        _sys.path.insert(0, str(DIAG.parent))
        from gpu_diag_lib.ptxas_tool import inspect_cubin_sass_metrics

        # (A) ptxas_tool: filter 7-inst WARPSYNC+VOTE+LOP3 (__ballot_sync) and 3-inst WARPSYNC (__syncwarp),
        #     while strictly flagging IEEE __frcp_rn slowpath, CALL.ABS, and non-thunk math containing WARPSYNC.
        fake_sass = """\
Function : _Z18k_ballot_and_syncv
    /*0010*/                   CALL.REL.NOINC 0x0040 ;
    /*0020*/                   CALL.REL.NOINC 0x00c0 ;
    /*0030*/                   EXIT ;
    /*0040*/                   ISETP.NE.U32.AND P1, PT, R8, 0x1, PT ;
    /*0050*/                   WARPSYNC R9 ;
    /*0060*/                   VOTE.ANY R8, PT, !P1 ;
    /*0070*/                   LOP3.LUT R10, R8, R9, RZ, 0xc0, !PT ;
    /*0080*/                   IMAD.MOV.U32 R8, RZ, RZ, R11 ;
    /*0090*/                   IMAD.MOV.U32 R9, RZ, RZ, 0x0 ;
    /*00a0*/                   RET.REL.NODEC R8 0x0 ;
    /*00b0*/                   NOP ;
    /*00c0*/                   IMAD.MOV.U32 R15, RZ, RZ, 0x0 ;
    /*00d0*/                   WARPSYNC R21 ;
    /*00e0*/                   RET.REL.NODEC R14 0x0 ;
Function : _Z15k_real_frcp_rnv
    /*0010*/                   CALL.REL.NOINC 0x0040 ;
    /*0020*/                   CALL.ABS.NOINC R2 ;
    /*0030*/                   EXIT ;
    /*0040*/                   IADD3 R11, R12, 0x1800000, RZ ;
    /*0050*/                   BSSY B3, 0x00c0 ;
    /*0060*/                   LOP3.LUT R15, R11, 0x7f800000, RZ, 0xc0, !PT ;
    /*0070*/                   ISETP.NE.U32.AND P2, PT, R15, 0x1800000, PT ;
    /*0080*/              @!P2 MUFU.RCP R11, R12 ;
    /*0090*/              @!P2 BRA 0x00b0 ;
    /*00a0*/                   FFMA R11, R12, R11, R11 ;
    /*00b0*/                   RET.REL.NODEC R14 0x0 ;
Function : _Z17k_fake_ws_mathfnv
    /*0010*/                   CALL.REL.NOINC 0x0030 ;
    /*0020*/                   EXIT ;
    /*0030*/                   WARPSYNC R9 ;
    /*0040*/                   FFMA R10, R11, R12, R13 ;
    /*0050*/                   RET.REL.NODEC R8 0x0 ;
"""
        m = inspect_cubin_sass_metrics(fake_sass)
        self.assertEqual(m["_Z18k_ballot_and_syncv"]["calls"], 0, m["_Z18k_ballot_and_syncv"])
        self.assertEqual(m["_Z18k_ballot_and_syncv"]["exit_trampolines"], 2, m["_Z18k_ballot_and_syncv"])
        self.assertEqual(m["_Z15k_real_frcp_rnv"]["calls"], 2, m["_Z15k_real_frcp_rnv"])
        self.assertEqual(m["_Z17k_fake_ws_mathfnv"]["calls"], 1, m["_Z17k_fake_ws_mathfnv"])

        if not shutil.which("docker"):
            return

        # (B) Faial: uninstantiated template with NonTypeTemplateParmDecl (like common_defs.cuh:417 kGuInterleaved)
        #     must NOT crash faial-cost, while instantiated template + device template helper remain analyzed.
        tmpl_cu = self.td / "uninst_tmpl.cu"
        tmpl_cu.write_text(
            """\
template <bool kGuInterleaved>
__global__ void k_uninst_header_helper(int* out, int n) {
    int i = threadIdx.x;
    if (i < n) {
        int idx = kGuInterleaved ? (i * 2) : i;
        out[idx] = i;
    }
}
template <int N>
__device__ __forceinline__ int d_add_n(int x) { return x + N; }

template <int N>
__global__ void k_inst_kernel(int* out) {
    __shared__ int sm[N];
    int t = threadIdx.x;
    sm[t] = d_add_n<N>(t);
    __syncthreads();
    out[t] = sm[t];
}
template __global__ void k_inst_kernel<32>(int*);

__global__ void k_plain_zero_bc(int* out) {
    __shared__ int sm[32];
    int t = threadIdx.x;
    sm[t] = t;
    __syncthreads();
    out[t] = sm[t];
}
""",
            encoding="utf-8",
        )
        out_tmpl = self.td / "faial_tmpl.json"
        r_tmpl = run_diag(
            "faial", str(tmpl_cu), "--mode", "all", "-b", "32", "--strict-cost",
            "--out", str(out_tmpl), check=False,
        )
        self.assertEqual(r_tmpl.returncode, 0, f"faial failed on uninstantiated template:\n{r_tmpl.stdout}\n{r_tmpl.stderr}")
        d_tmpl = json.loads(out_tmpl.read_text(encoding="utf-8"))
        self.assertTrue(d_tmpl["passed"], d_tmpl)
        self.assertEqual(d_tmpl["drf"]["verdict"], "PASS")
        self.assertEqual(d_tmpl["cost"]["bc"]["verdict"], "PASS")
        self.assertIn("k_inst_kernel<32>", d_tmpl["kernels_analyzed"])
        self.assertIn("k_plain_zero_bc", d_tmpl["kernels_analyzed"])
        self.assertFalse(any("k_uninst_header_helper" in k for k in d_tmpl["kernels_analyzed"]))

        # (C) Faial symbolic non-zero BC: default mode MUST exit 2 (`EXIT 2 [FAIAL_COST_WARNINGS]`),
        #     `--allow-cost-warnings` exits 0, and `--strict-cost` fails closed (exit 1, NONZERO_COST).
        sym_bc_cu = self.td / "sym_bc.cu"
        sym_bc_cu.write_text(
            """\
__global__ void k_zero_bc(int* out) {
    __shared__ int sm[32];
    int t = threadIdx.x;
    sm[t] = t;
    __syncthreads();
    out[t] = sm[t];
}
__global__ void k_sym_bc(int* out, int n) {
    __shared__ int sm[128];
    int t = threadIdx.x;
    int acc = 0;
    for (int i = 0; i < n; ++i) {
        acc += sm[t * 2];
    }
    out[t] = acc;
}
""",
            encoding="utf-8",
        )
        out_sym_soft = self.td / "faial_sym_soft.json"
        r_soft = run_diag("faial", str(sym_bc_cu), "--mode", "bc", "-b", "32", "--out", str(out_sym_soft), check=False)
        self.assertEqual(r_soft.returncode, 2, r_soft.stdout + "\n" + r_soft.stderr)
        self.assertIn("EXIT 2 [FAIAL_COST_WARNINGS]", r_soft.stdout)
        d_soft = json.loads(out_sym_soft.read_text(encoding="utf-8"))
        self.assertGreaterEqual(d_soft["cost"]["bc"].get("symbolic_nonzero_count", 0), 1, d_soft["cost"]["bc"])
        self.assertGreaterEqual(d_soft.get("cost_warning_count", 0), 1, d_soft)
        self.assertIn("symbolic(", r_soft.stdout)

        r_allow = run_diag("faial", str(sym_bc_cu), "--mode", "bc", "-b", "32", "--allow-cost-warnings", check=False)
        self.assertEqual(r_allow.returncode, 0, r_allow.stdout + "\n" + r_allow.stderr)

        out_sym_strict = self.td / "faial_sym_strict.json"
        r_strict = run_diag(
            "faial", str(sym_bc_cu), "--mode", "bc", "-b", "32", "--strict-cost",
            "--out", str(out_sym_strict), check=False,
        )
        self.assertEqual(r_strict.returncode, 1, f"--strict-cost must exit 1 on symbolic BC!\n{r_strict.stdout}")
        d_strict = json.loads(out_sym_strict.read_text(encoding="utf-8"))
        self.assertFalse(d_strict["passed"])
        self.assertEqual(d_strict["cost"]["bc"]["verdict"], "NONZERO_COST")

    # 46. Faial DRF race witness formatting (file:line, t1 vs t2, [CIDD] hint) & no spurious QF_BV warning on decided race
    def test_46_faial_drf_race_witness_formatting_and_qfbv_note_on_decided_race(self) -> None:
        if not shutil.which("docker"):
            self.skipTest("docker not available")

        # (A) Real SMEM race: stdout must show filename:line and t1 vs t2 (not opaque `k: racy`)
        racy_cu = self.td / "real_smem_race.cu"
        racy_cu.write_text(
            """\
__global__ void k_real_race(int* out) {
    __shared__ int sm[32];
    int t = threadIdx.x;
    sm[t] = t;
    out[t] = sm[(t + 1) & 31];
}
""",
            encoding="utf-8",
        )
        out_real = self.td / "faial_real_race.json"
        r_real = run_diag("faial", str(racy_cu), "--mode", "drf", "-b", "32", "--out", str(out_real), check=False)
        self.assertNotEqual(r_real.returncode, 0)
        self.assertIn("real_smem_race.cu:", r_real.stdout)
        self.assertIn("t1=", r_real.stdout)
        self.assertIn("t2=", r_real.stdout)
        self.assertNotIn("FAIAL_DRF_WARNING: WARNING: arithmetic solver", r_real.stdout)

        # (B) CIDD data-dependent scatter with `<<` + `__ballot_sync`/`__popc`:
        #     must fail closed as RACE, surface [CIDD] + file:line + --array/sanitize hint,
        #     and downgrade decided Z3 QF_BV fallback warning into notes (not a 2nd [FAIL]!).
        cidd_cu = self.td / "cidd_scatter.cu"
        cidd_cu.write_text(
            """\
__global__ void k_cidd_scatter(const int* flags, int* dst) {
    int lane = threadIdx.x & 31;
    unsigned mask = (1u << lane) - 1u;
    int keep = flags[threadIdx.x] > 0;
    unsigned km = __ballot_sync(0xFFFFFFFFu, keep);
    int off = __popc(km & mask);
    if (keep) dst[off] = threadIdx.x;
}
""",
            encoding="utf-8",
        )
        out_cidd = self.td / "faial_cidd.json"
        r_cidd = run_diag("faial", str(cidd_cu), "--mode", "drf", "-b", "32", "--out", str(out_cidd), check=False)
        self.assertNotEqual(r_cidd.returncode, 0)
        d_cidd = json.loads(out_cidd.read_text(encoding="utf-8"))
        self.assertEqual(d_cidd["drf"]["verdict"], "RACE")
        self.assertIn("[CIDD]", r_cidd.stdout)
        self.assertIn("cidd_scatter.cu:7", r_cidd.stdout)
        self.assertIn("--array", r_cidd.stdout)
        self.assertEqual(d_cidd["drf"]["warnings"], [], f"Spurious QF_BV warning on decided race: {d_cidd['drf']['warnings']}")
        self.assertNotIn("FAIAL_DRF_WARNING", r_cidd.stdout)
        self.assertGreaterEqual(len(d_cidd["drf"].get("race_witnesses") or []), 1)

    # 47. Faial constexpr folder must NEVER fold LambdaExpr capture inits or shadow local/param vars with global constexpr
    def test_47_faial_fold_preserves_lambda_captures_and_local_params(self) -> None:
        import sys as _sys
        _sys.path.insert(0, str(DIAG.parent))
        from gpu_diag_lib import faial_tool

        # (A) Unit AST test: global constexpr `b = 16` must NOT shadow local ParmVarDecl `b` (different id)
        ast = {
            "kind": "TranslationUnitDecl",
            "inner": [
                {
                    "id": "0x100",
                    "kind": "VarDecl",
                    "name": "b",
                    "constexpr": True,
                    "type": {"qualType": "const int"},
                    "inner": [{"kind": "IntegerLiteral", "type": {"qualType": "int"}, "value": "16"}],
                },
                {
                    "id": "0x200",
                    "kind": "FunctionDecl",
                    "name": "k_shadow",
                    "inner": [
                        {"kind": "CUDAGlobalAttr"},
                        {"id": "0x201", "kind": "ParmVarDecl", "name": "b", "type": {"qualType": "int"}},
                        {
                            "kind": "CompoundStmt",
                            "inner": [
                                {
                                    "kind": "LambdaExpr",
                                    "inner": [
                                        {"kind": "CXXRecordDecl", "name": ""},
                                        # Capture init of global constexpr `b` AND local param `b`: neither may be folded!
                                        {"kind": "DeclRefExpr", "type": {"qualType": "const int"}, "referencedDecl": {"id": "0x100", "kind": "VarDecl", "name": "b"}},
                                        {"kind": "DeclRefExpr", "type": {"qualType": "int"}, "referencedDecl": {"id": "0x201", "kind": "ParmVarDecl", "name": "b"}},
                                        {
                                            "kind": "CompoundStmt",
                                            "inner": [
                                                # Inside lambda body: real constexpr 0x100 SHOULD fold, local param 0x201 MUST NOT fold!
                                                {"kind": "DeclRefExpr", "type": {"qualType": "const int"}, "referencedDecl": {"id": "0x100", "kind": "VarDecl", "name": "b"}},
                                                {"kind": "DeclRefExpr", "type": {"qualType": "int"}, "referencedDecl": {"id": "0x201", "kind": "ParmVarDecl", "name": "b"}},
                                            ],
                                        },
                                    ],
                                }
                            ],
                        },
                    ],
                },
            ],
        }
        folded, _ = faial_tool.fold_cu_to_json_ast(ast, fold_constexpr=True)
        lam = folded["inner"][1]["inner"][2]["inner"][0]
        self.assertEqual(lam["inner"][1]["kind"], "DeclRefExpr", "LambdaExpr capture init of constexpr must stay DeclRefExpr")
        self.assertEqual(lam["inner"][2]["kind"], "DeclRefExpr", "LambdaExpr capture init of ParmVarDecl must stay DeclRefExpr")
        body = lam["inner"][3]["inner"]
        self.assertEqual(body[0]["kind"], "IntegerLiteral", "Real constexpr inside lambda body should fold")
        self.assertEqual(body[0]["value"], "16")
        self.assertEqual(body[1]["kind"], "DeclRefExpr", "Local ParmVarDecl shadowed by global constexpr name MUST NOT fold!")

        if not shutil.which("docker"):
            return

        # (B) Live faial-drf on CUDA kernel with global constexpr `b = 16` + lambda capturing local `b` & constexpr `kPad`
        lam_cu = self.td / "lambda_capture.cu"
        lam_cu.write_text(
            """\
static constexpr int b = 16;
__global__ void k_lambda_clean(int* out, int n) {
    const int kPad = 4;
    const int tile = blockIdx.x;
    auto calc = [&](int idx) -> int {
        return tile * 32 + idx + kPad + b;
    };
    int t = threadIdx.x;
    if (t < n) out[tile * 32 + t] = calc(t);
}
""",
            encoding="utf-8",
        )
        out_lam = self.td / "faial_lam.json"
        r_lam = run_diag("faial", str(lam_cu), "--mode", "drf", "-b", "32", "--out", str(out_lam), check=False)
        self.assertEqual(r_lam.returncode, 0, f"faial crashed on LambdaExpr capture init:\n{r_lam.stdout}\n{r_lam.stderr}")
        d_lam = json.loads(out_lam.read_text(encoding="utf-8"))
        self.assertTrue(d_lam["passed"], d_lam)
        self.assertEqual(d_lam["drf"]["verdict"], "PASS")

        # (C) --kernel filtering on instantiated template must work with BOTH base name (`k_tlam`) and `k_tlam<32>`
        tlam_cu = self.td / "tmpl_lambda_filter.cu"
        tlam_cu.write_text(
            """\
__global__ void k_other_noise(int* a) { a[threadIdx.x] = 1; }
template <int N>
__global__ void k_tlam(int* out) {
    __shared__ int sm[N];
    auto val = [&](int i) -> int { return i + 1; };
    sm[threadIdx.x] = val(threadIdx.x);
    __syncthreads();
    out[threadIdx.x] = sm[threadIdx.x];
}
template __global__ void k_tlam<32>(int*);
""",
            encoding="utf-8",
        )
        for kspec in ("k_tlam", "k_tlam<32>"):
            out_tk = self.td / f"faial_tk_{kspec.replace('<','_').replace('>','')}.json"
            r_tk = run_diag("faial", str(tlam_cu), "--mode", "drf", "-b", "32", "--kernel", kspec, "--out", str(out_tk), check=False)
            self.assertEqual(r_tk.returncode, 0, f"--kernel {kspec} failed:\n{r_tk.stdout}\n{r_tk.stderr}")
            d_tk = json.loads(out_tk.read_text(encoding="utf-8"))
            self.assertEqual(d_tk["drf"]["verdict"], "PASS")
            self.assertEqual(d_tk["kernels_analyzed"], ["k_tlam<32>"])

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

        if not (shutil.which("nvcc") and shutil.which("cuobjdump")):
            return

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
        if shutil.which("c++filt"):
            self.assertIn("k_tmpl_demo<32, true>", tmpl_rows[0]["kernel"])
            self.assertTrue(str(tmpl_rows[0].get("kernel_mangled", "")).startswith("_Z"))

    # 50. Audit SFU/MUFU offload & IMAD.WIDE/HI must be compact (no repeated boilerplate) AND wired into manifest/advise
    def test_50_audit_sfu_mufu_offload_manifest_wiring_and_compact_output(self) -> None:
        audit_j = self.td / "audit_mufu.json"
        mufu_rows = [
            {
                "symbol": f"_Z24k_flash_attn_imma_l2i8_tILi{24 + i}EEvPi",
                "display_name": f"k_flash_attn_imma_l2i8_t<{24 + i}>",
                "mufu_ops": 146 - i * 4,
                "mufu_cycles": float((146 - i * 4) * 8),
                "mufu_share_pct": 24.5,
                "mufu_breakdown": {"EX2": 18, "TANH": 128},
                "scalar_f2i_i2f_ops": 152,
                "advice": "MUFU.EX2 -> Cody-Waite 0x4B400000 Horner-3 FFMA (50/50 split: +46.3%, 0 F2I); 152x scalar F2I/I2F collides with MUFU on VQ_MUFU -> use F2IP/I2FP or magic-bias FADD 12582912.0f",
            }
            for i in range(8)
        ]
        imad_rows = [
            {
                "symbol": "_Z25k_imma_s4s4_128x128_i8outILb1EEvPi",
                "display_name": "k_imma_s4s4_128x128_i8out<true>",
                "imad_wide_hi_ops": 110,
                "imad_wide_hi_cycles": 440.0,
                "ffma_ops": 836,
                "imad_wide_hi_share_pct": 8.3,
                "advice": "Arithmetic IMAD.WIDE/IMAD.HI costs 4.0 cyc/warp vs 1.0 cyc/warp for native FFMA.",
            }
        ]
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
            "imad_wide_hi_warnings": imad_rows,
            "mufu_offload_warnings": mufu_rows,
            "summary": {
                "pure_int_gate_passed": True,
                "binary_kernel_count": 20,
                "binary_spill_count": 0,
                "imad_wide_hi_warning_count": len(imad_rows),
                "mufu_offload_warning_count": len(mufu_rows),
            },
        }), encoding="utf-8")

        # 1) Compact show must deduplicate the offload hint (no 8x repeated boilerplate!) and use demangled name
        r_show = run_diag("show", str(audit_j))
        self.assertIn("k_flash_attn_imma_l2i8_t<24>", r_show.stdout)
        self.assertLessEqual(r_show.stdout.count("Cody-Waite"), 1, f"Repeated boilerplate in compact audit:\n{r_show.stdout}")

        # 2) Manifest MUST emit AUDIT_SFU_MUFU_OFFLOAD (with KB recipes) and AUDIT_IMAD_WIDE_HI
        nsys_j = self.td / "nsys_hot.json"
        nsys_j.write_text(json.dumps({
            "kind": "nsys",
            "source": "fake.sqlite",
            "kernels": [
                {
                    "short_name": "k_flash_attn_imma_l2i8_t<24>",
                    "total_ms": 14.5,
                    "pct_kernel_time": 42.0,
                    "calls": 16,
                    "avg_us": 906.0,
                    "grid_max": [32, 1, 1],
                    "block_threads": 128,
                    "regs": 80,
                    "flags": [],
                }
            ],
            "summary": {"gpu_busy_pct": 99.0, "total_kernel_ms": 34.5, "idle_gap_ms": 0.1},
        }), encoding="utf-8")
        mf_j = self.td / "mf_mufu.json"
        r_mf = run_diag("manifest", "--nsys", str(nsys_j), "--audit", str(audit_j), "--out", str(mf_j))
        self.assertEqual(r_mf.returncode, 0, r_mf.stdout)
        mf = json.loads(mf_j.read_text(encoding="utf-8"))
        by_cat = {f["category"]: f for f in mf["findings"]}
        self.assertIn("AUDIT_SFU_MUFU_OFFLOAD", by_cat, f"AUDIT_SFU_MUFU_OFFLOAD missing from manifest: {list(by_cat)}")
        self.assertEqual(by_cat["AUDIT_SFU_MUFU_OFFLOAD"]["severity"], "HIGH")
        self.assertGreater(by_cat["AUDIT_SFU_MUFU_OFFLOAD"]["impact_ms"], 0.0)
        recs = (by_cat["AUDIT_SFU_MUFU_OFFLOAD"].get("recommended_recipes") or {}).get("try") or []
        self.assertTrue(
            any(x in recs for x in ("cody-waite-fma-exp2-offload-zero-f2i", "magic-rcp-and-rsqrt-fma-nr-sfu-offload", "sass-lsu-shfl-vs-lds-and-rf-parity-rules")),
            f"Expected SFU offload recipe in manifest try={recs}",
        )
        self.assertIn("AUDIT_IMAD_WIDE_HI", by_cat, f"AUDIT_IMAD_WIDE_HI missing from manifest: {list(by_cat)}")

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

    def test_53_cli_consistency_coverage_out_json_out_diff_base_cand_and_schema(self) -> None:
        # Regression (session 1418706c steps 40, 1722, 2409, 2443, 2466, 2888, 3451):
        # 1) scaffold-response embeds `_schema` with valid_verdicts & conditional_fields (no rg needed!).
        # 2) check-coverage supports `--out` / `--json-out` writing `kind=coverage` JSON directly for proof-packet.
        # 3) `--json-out` works as alias for `--out` on hygiene, manifest, diff, check-coverage, audit, faial, ptxas-matrix.
        # 4) `diff --base A --cand B` works identically to positional `diff A B`.
        # 5) `triage` defaults `--read-recipes` to 2 (surfaces recipes automatically), and `--read-recipes 0` reminds.
        ns1 = self.td / "n_base.json"
        ns2 = self.td / "n_cand.json"
        for p, tms in ((ns1, 10.0), (ns2, 9.5)):
            p.write_text(json.dumps({
                "kind": "nsys",
                "source": p.name,
                "gpu": {"name": "RTX 4060 Ti", "sm_count": 34, "bw_gb_s": 288.0, "vram_gb": 16.0},
                "summary": {
                    "window_ms": tms, "gpu_busy_ms": tms, "gpu_idle_ms": 0.0, "gpu_idle_pct": 0.0,
                    "total_kernel_launches": 10, "distinct_kernels": 1,
                    "h2d_calls": 0, "d2h_calls": 0, "d2d_calls": 0, "pageable_memcpy_calls": 0,
                },
                "gpu_autonomy": {"autonomous_pass": True, "violations": []},
                "warnings": [],
                "kernels": [{
                    "short_name": "k_gemv_test", "total_ms": tms, "pct_kernel_time": 100.0,
                    "calls": 10, "avg_us": tms * 100.0, "grid_max": 64, "block_threads": 128, "regs": 64, "flags": [],
                }],
                "idle_gap_chains": [],
                "memcpy_summary": [],
                "runtime_sync_apis": [],
            }), encoding="utf-8")

        # 1) diff --base / --cand + --json-out
        diff_j = self.td / "diff_53.json"
        r_df = run_diag("diff", "--base", str(ns1), "--cand", str(ns2), "--json-out", str(diff_j))
        self.assertEqual(r_df.returncode, 0, r_df.stdout + r_df.stderr)
        self.assertTrue(diff_j.is_file())

        # 2) triage default --read-recipes (should be >= 1 and print recipe cards!)
        tr_dir = self.td / "triage_53"
        r_tr = run_diag("triage", "--nsys", str(ns1), "--out-dir", str(tr_dir))
        self.assertEqual(r_tr.returncode, 0, r_tr.stdout + r_tr.stderr)
        self.assertIn("=== RECIPE:", r_tr.stdout, f"Expected triage to display top recipe card(s) by default:\n{r_tr.stdout}")

        # 3) triage --read-recipes 0 must still print a 1-line reminder to read recipes
        tr_dir0 = self.td / "triage_53_zero"
        r_tr0 = run_diag("triage", "--nsys", str(ns1), "--out-dir", str(tr_dir0), "--read-recipes", "0")
        self.assertEqual(r_tr0.returncode, 0, r_tr0.stdout + r_tr0.stderr)
        self.assertIn("recipes --read", r_tr0.stdout)

        # 4) scaffolded diag_response.json embeds `_schema` with valid_verdicts
        resp_p = tr_dir / "diag_response.json"
        resp = json.loads(resp_p.read_text(encoding="utf-8"))
        self.assertIn("_schema", resp)
        self.assertIn("FIX_NOW", resp["_schema"].get("valid_verdicts", []))
        self.assertIn("PROVEN_FLOOR", resp["_schema"].get("valid_verdicts", []))

        # Fill dispositions and run check-coverage --out <path>
        for d in resp["dispositions"]:
            d["verdict"] = "FIX_NOW"
            d["root_cause"] = "Test root cause"
            d["plan_item"] = "Vectorize loads"
        resp_p.write_text(json.dumps(resp, indent=2), encoding="utf-8")
        cov_j = self.td / "cov_53.json"
        r_cv = run_diag("check-coverage", str(tr_dir / "diag_manifest.json"), str(resp_p), "--out", str(cov_j))
        self.assertEqual(r_cv.returncode, 0, r_cv.stdout + r_cv.stderr)
        self.assertTrue(cov_j.is_file())
        cov = json.loads(cov_j.read_text(encoding="utf-8"))
        self.assertTrue(cov["passed"])
        self.assertEqual(cov["kind"], "coverage")

        # 5) `--json-out` alias on hygiene
        hy_cu = self.td / "hy_53.cu"
        hy_cu.write_text("__global__ void k_hy_53(int* x) { x[threadIdx.x] = 1; }\n", encoding="utf-8")
        hy_j = self.td / "hy_53.json"
        r_hy = run_diag("hygiene", str(hy_cu), "--strict", "--no-dup-check", "--json-out", str(hy_j))
        self.assertEqual(r_hy.returncode, 0, r_hy.stdout + r_hy.stderr)
        self.assertTrue(hy_j.is_file())

    def test_54_faial_profiler_and_nvtx_shims_live(self) -> None:
        # Regression (session 1418706c step 1546):
        # CUDA files including <cuda_profiler_api.h>, <nvToolsExt.h>, <nvtx3/nvToolsExt.h>
        # must parse cleanly through cu-to-json and pass faial --mode drf (0 parse errors).
        from gpu_diag_lib.docker_tool import docker_daemon_ready
        if not docker_daemon_ready()[0]:
            self.skipTest("Docker daemon unavailable")
        cu = self.td / "k_profiler_nvtx_shim.cu"
        cu.write_text(
            """
#include <cuda_runtime.h>
#include <cuda_profiler_api.h>
#include <nvToolsExt.h>
#include <nvtx3/nvToolsExt.h>
#include <stdint.h>

__global__ void k_prof_shim_ok(const int32_t* a, int32_t* b, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) b[i] = a[i] + 1;
}

static inline void host_prof_wrap() {
    cudaProfilerStart();
    nvtxRangePushA("step");
    nvtxRangePop();
    cudaProfilerStop();
}
""",
            encoding="utf-8",
        )
        out_j = self.td / "fa_prof_54.json"
        r = run_diag("faial", str(cu), "--mode", "drf", "-b", "128", "--json-out", str(out_j))
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        d = json.loads(out_j.read_text(encoding="utf-8"))
        self.assertTrue(d["passed"], f"faial failed with profiler/nvtx headers: {d['failures']}")
        self.assertIn("k_prof_shim_ok", d["kernels_analyzed"])

    def test_55_mufu_offload_severity_coverage_and_proof_packet_gate(self) -> None:
        # Contract: MUFU offload warnings must not be silently ignored on hot kernels:
        # 1) audit splits HIGH (EX2+RCP, heavy EX2/RCP/RSQ>=8, mufu>=8 & share>=15%, or mufu>=4 & F2I>=32) vs MEDIUM
        #    and reports `mufu_offload_high_count`.
        # 2) check-coverage rejects PROVEN_FLOOR AND bare/handwavy ACCEPT_TRADEOFF on hot AUDIT_SFU_MUFU_OFFLOAD,
        #    while accepting FIX_NOW or ACCEPT_TRADEOFF backed by quantitative hardware/benchmark proof.
        # 3) proof-packet fails closed (`sfu_mufu_offload_audit` in `not_proven`) when hot (>=1ms) HIGH MUFU
        #    candidates lack NCU DRAM>=80% & xu_pipe<10% proof, and passes when proved DRAM-bound or cold.
        nsys_j = self.td / "ns_55.json"
        nsys_j.write_text(json.dumps({
            "kind": "nsys",
            "source": "fake.sqlite",
            "gpu": {"name": "RTX 4060 Ti", "sm_count": 34, "bw_gb_s": 288.0, "vram_gb": 16.0},
            "summary": {
                "window_ms": 50.0, "gpu_busy_ms": 49.5, "gpu_idle_ms": 0.5, "gpu_idle_pct": 1.0,
                "total_kernel_launches": 100, "distinct_kernels": 1,
                "h2d_calls": 0, "d2h_calls": 1, "d2d_calls": 0, "pageable_memcpy_calls": 0,
            },
            "gpu_autonomy": {"autonomous_pass": True, "violations": []},
            "warnings": [],
            "kernels": [{
                "short_name": "k_hot_softmax_mufu<(int)16>",
                "total_ms": 12.4,
                "pct_kernel_time": 25.0,
                "calls": 32,
                "avg_us": 387.5,
                "grid_max": 64,
                "block_threads": 128,
                "regs": 64,
                "flags": [],
            }],
            "idle_gap_chains": [],
            "memcpy_summary": [],
            "runtime_sync_apis": [],
        }), encoding="utf-8")

        audit_hot_j = self.td / "au_hot_55.json"
        audit_hot_j.write_text(json.dumps({
            "kind": "audit",
            "binary": "/tmp/fake_bin",
            "pure_int_gate_passed": True,
            "binary_spills": [],
            "source_ban_hits": [],
            "fp_materialization_errors": [],
            "source_fp_buffers": [],
            "dead_global_kernels": [],
            "host_polling_loops": [],
            "imad_wide_hi_warnings": [],
            "mufu_offload_warnings": [
                {
                    "symbol": "_Z18k_hot_softmax_mufuILi16EEvPi",
                    "display_name": "k_hot_softmax_mufu<16>",
                    "severity": "HIGH",
                    "mufu_ops": 36,
                    "mufu_cycles": 288.0,
                    "mufu_share_pct": 22.0,
                    "mufu_breakdown": {"EX2": 24, "RCP": 12},
                    "scalar_f2i_i2f_ops": 48,
                    "advice": "SiLU/sigmoid EX2+RCP -> tanh.approx.f32; MUFU.EX2 -> Cody-Waite",
                },
                {
                    "symbol": "_Z14k_cold_epilogPv",
                    "display_name": "k_cold_epilog",
                    "severity": "MEDIUM",
                    "mufu_ops": 2,
                    "mufu_cycles": 16.0,
                    "mufu_share_pct": 3.0,
                    "mufu_breakdown": {"RCP": 2},
                    "scalar_f2i_i2f_ops": 2,
                    "advice": "MUFU.RCP -> NR",
                },
            ],
            "summary": {
                "pure_int_gate_passed": True,
                "binary_kernel_count": 2,
                "binary_spill_count": 0,
                "fp_materialization_error_count": 0,
                "ban_hit_count": 0,
                "mufu_offload_warning_count": 2,
                "mufu_offload_high_count": 1,
            },
        }), encoding="utf-8")

        # 1) Build manifest + scaffold response
        mf_j = self.td / "mf_55.json"
        run_diag("manifest", "--nsys", str(nsys_j), "--audit", str(audit_hot_j), "--out", str(mf_j))
        sc_j = self.td / "resp_55.json"
        run_diag("scaffold-response", str(mf_j), "--out", str(sc_j))
        mf = json.loads(mf_j.read_text(encoding="utf-8"))
        mufu_fid = next(f["id"] for f in mf["findings"] if f["category"] == "AUDIT_SFU_MUFU_OFFLOAD")

        def _check_with(mufu_verdict: str, mufu_rc: str, extra: dict | None = None) -> dict:
            resp = json.loads(sc_j.read_text(encoding="utf-8"))
            for d in resp["dispositions"]:
                if d["id"] == mufu_fid:
                    d["verdict"] = mufu_verdict
                    d["root_cause"] = mufu_rc
                    if extra:
                        d.update(extra)
                else:
                    d["verdict"] = "FIX_NOW"
                    d["root_cause"] = "Hot kernel optimization target"
                    d["plan_item"] = "Optimize main loop"
            rp = self.td / "resp_try.json"
            rp.write_text(json.dumps(resp, indent=2), encoding="utf-8")
            r = run_diag("check-coverage", str(mf_j), str(rp), check=False)
            return json.loads(r.stdout)

        # 2a) PROVEN_FLOOR on AUDIT_SFU_MUFU_OFFLOAD -> REJECTED
        res_fl = _check_with("PROVEN_FLOOR", "At floor", {"floor_formula": "12.4 ms = 3.5 GB / 288 GB/s"})
        self.assertFalse(res_fl["passed"], f"PROVEN_FLOOR should be rejected on AUDIT_SFU_MUFU_OFFLOAD: {res_fl}")
        self.assertTrue(any("AUDIT_SFU_MUFU_OFFLOAD" in e for e in res_fl["errors"]), res_fl["errors"])

        # 2b) Bare/handwavy ACCEPT_TRADEOFF on hot AUDIT_SFU_MUFU_OFFLOAD -> REJECTED
        res_handwave = _check_with("ACCEPT_TRADEOFF", "Static warning across binary, acceptable for now")
        self.assertFalse(res_handwave["passed"], f"Handwavy ACCEPT_TRADEOFF should be rejected on hot MUFU: {res_handwave}")
        self.assertTrue(any("AUDIT_SFU_MUFU_OFFLOAD" in e for e in res_handwave["errors"]), res_handwave["errors"])

        # 2c) Quantitative hardware-backed ACCEPT_TRADEOFF -> ACCEPTED
        res_proved = _check_with("ACCEPT_TRADEOFF", "NCU proves DRAM=91.4% and xu_pipe=3.2%; Cody-Waite offload measured +0.15ms regression")
        self.assertTrue(res_proved["passed"], f"Hardware-proved ACCEPT_TRADEOFF rejected: {res_proved}")

        # 2d) FIX_NOW -> ACCEPTED
        res_fix = _check_with("FIX_NOW", "Hot kernel executes 24x EX2 + 12x RCP + 48x F2I on VQ_MUFU", {"plan_item": "Replace EX2+RCP with tanh.approx.f32 and Cody-Waite 0x4B400000"})
        self.assertTrue(res_fix["passed"], f"FIX_NOW rejected: {res_fix}")

        # 3) proof-packet gate: hot HIGH MUFU without DRAM>=80% & xu_pipe<10% NCU proof -> FAIL (draft)
        sys.path.insert(0, str(DIAG.parent))
        from gpu_diag_lib.proof_packet import build_proof_packet
        ev_dir = self.td / "proof_55"
        ev_dir.mkdir()
        p_hr = ev_dir / "hr.json"
        p_fa = ev_dir / "fa.json"
        p_sa = ev_dir / "sa.json"
        p_df = ev_dir / "df.json"
        p_cv = ev_dir / "cv.json"
        p_nc_sfu = ev_dir / "nc_sfu.json"
        p_nc_dram = ev_dir / "nc_dram.json"
        p_hr.write_text(json.dumps({"kind": "headroom", "ncu_coverage_pct": 85.0, "ncu_coverage_sufficient": True}), encoding="utf-8")
        p_fa.write_text(json.dumps({"kind": "faial", "mode": "all", "passed": True, "kernels_analyzed": ["k1"], "failures": []}), encoding="utf-8")
        p_sa.write_text(json.dumps({"kind": "sanitize", "passed": True, "total_errors": 0, "tools": {"memcheck": {}}}), encoding="utf-8")
        p_df.write_text(json.dumps({"kind": "diff_matrix", "passed": True}), encoding="utf-8")
        p_cv.write_text(json.dumps({"kind": "coverage", "passed": True, "errors": []}), encoding="utf-8")
        # NCU showing SFU-bound / NOT DRAM-bound (dram_pct=18.0%, xu_pipe_pct=34.0%)
        p_nc_sfu.write_text(json.dumps({
            "kind": "ncu", "kernel_count": 1,
            "kernels": [{"short_name": "k_hot_softmax_mufu<(int)16>", "headline": {"dram_pct": 18.0, "xu_pipe_pct": 34.0}}],
        }), encoding="utf-8")
        # NCU proving DRAM-bound & SFU idle (dram_pct=91.4%, xu_pipe_pct=3.2%)
        p_nc_dram.write_text(json.dumps({
            "kind": "ncu", "kernel_count": 1,
            "kernels": [{"short_name": "k_hot_softmax_mufu<(int)16>", "headline": {"dram_pct": 91.4, "xu_pipe_pct": 3.2}}],
        }), encoding="utf-8")

        pkt_fail = build_proof_packet(
            workload="mufu_test", claim="fast",
            nsys_path=nsys_j, ncu_path=p_nc_sfu, headroom_path=p_hr, audit_path=audit_hot_j,
            faial_path=p_fa, sanitize_path=p_sa, diff_path=p_df, coverage_path=p_cv,
            parity_passed=True, parity_note="exact",
            git_override={"repo_root": "/tmp", "commit_sha": "abc123456789", "branch": "main", "dirty": False},
        )
        self.assertEqual(pkt_fail["status"], "draft", f"Hot unproved HIGH MUFU should fail proof-packet: {pkt_fail}")
        self.assertTrue(any("sfu_mufu_offload_audit" in x for x in pkt_fail["not_proven"]), pkt_fail["not_proven"])

        pkt_ok = build_proof_packet(
            workload="mufu_test", claim="fast",
            nsys_path=nsys_j, ncu_path=p_nc_dram, headroom_path=p_hr, audit_path=audit_hot_j,
            faial_path=p_fa, sanitize_path=p_sa, diff_path=p_df, coverage_path=p_cv,
            parity_passed=True, parity_note="exact",
            git_override={"repo_root": "/tmp", "commit_sha": "abc123456789", "branch": "main", "dirty": False},
        )
        self.assertEqual(pkt_ok["status"], "verdict", f"DRAM-proved hot MUFU should pass proof-packet: {pkt_ok}")
        self.assertEqual(pkt_ok["not_proven"], [])

        # 4) Live sm_89 compile: verify heavy kernel -> severity HIGH, light epilogue -> severity MEDIUM
        if shutil.which("nvcc") and shutil.which("cuobjdump"):
            cu = self.td / "probe_mufu_sev.cu"
            cu.write_text(
                "#include <cuda_runtime.h>\n"
                "__global__ void k_heavy_ex2_rcp(const float* in, float* out) {\n"
                "    int i = threadIdx.x;\n"
                "    float x = in[i], e, r;\n"
                "    asm(\"ex2.approx.ftz.f32 %0, %1;\" : \"=f\"(e) : \"f\"(-x));\n"
                "    asm(\"rcp.approx.ftz.f32 %0, %1;\" : \"=f\"(r) : \"f\"(1.0f + e));\n"
                "    out[i] = x * r;\n"
                "}\n"
                "__global__ void k_light_rcp_f2i(const float* in, int* out) {\n"
                "    int i = threadIdx.x;\n"
                "    float a = in[i], b = in[i+32], r0, r1;\n"
                "    asm(\"rcp.approx.ftz.f32 %0, %1;\" : \"=f\"(r0) : \"f\"(a));\n"
                "    asm(\"rcp.approx.ftz.f32 %0, %1;\" : \"=f\"(r1) : \"f\"(b));\n"
                "    float acc = r0 + r1;\n"
                "    #pragma unroll\n"
                "    for (int k = 0; k < 20; ++k) acc = __fmaf_rn(acc, 1.001f, 0.001f);\n"
                "    out[i] = (int)acc;\n"
                "}\n"
                "int main() { return 0; }\n",
                encoding="utf-8",
            )
            exe = self.td / "probe_mufu_sev"
            subprocess.check_call(["nvcc", "-O3", "-arch=sm_89", str(cu), "-o", str(exe)])
            au_live = self.td / "au_live_55.json"
            r_au55 = run_diag("audit", "--binary", str(exe), "--out", str(au_live), check=False)
            self.assertEqual(r_au55.returncode, 2, f"Expected exit 2 on MUFU warnings:\n{r_au55.stdout}\n{r_au55.stderr}")
            ad = json.loads(au_live.read_text(encoding="utf-8"))
            self.assertGreaterEqual(ad["summary"].get("mufu_offload_high_count", -1), 1)
            by_nm = {w.get("display_name") or w["symbol"]: w for w in ad["mufu_offload_warnings"]}
            heavy_w = next(v for k, v in by_nm.items() if "k_heavy_ex2_rcp" in k)
            light_w = next(v for k, v in by_nm.items() if "k_light_rcp_f2i" in k)
            self.assertEqual(heavy_w.get("severity"), "HIGH")
            self.assertEqual(light_w.get("severity"), "MEDIUM")

    def test_56_rejects_excessive_and_bogus_accept_tradeoff_rubber_stamping(self) -> None:
        # Regression (session 1418706c goal_triage_v6/v7/v8):
        # 1) Never allow ACCEPT_TRADEOFF on hard defects: NSYS_HIGH_RUN_VARIANCE, NSYS_GPU_AUTONOMY,
        #    NSYS_ALLOC_IN_HOT_WINDOW, NSYS_TINY_GRID_GLUE_STORM (>=2ms), AUDIT_SPILL, AUDIT_BANNED, AUDIT_HOST_POLLING_LOOP.
        # 2) AUDIT_IMAD_WIDE_HI MUST reject bogus `pointer offset arithmetic` excuse (audit already excludes imad_ptr!).
        # 3) AUDIT_SFU_MUFU_OFFLOAD (hot >=1ms) MUST require SFU/ablation/stall evidence (xu_pipe/stall/ablat/measured),
        #    NOT just bare `DRAM=85%`!
        # 4) Any ACCEPT_TRADEOFF on >=0.5ms or AUDIT_*/NSYS_* MUST carry numeric hardware/measurement proof.
        # 5) Even when FIX_NOW > 0 (and even under headroom=PIVOT!), >=3 HIGH ACCEPT_TRADEOFF exceeding FIX_NOW
        #    MUST FAIL CLOSED with EXCESSIVE_ACCEPT_TRADEOFF.
        mf_j = self.td / "mf_56.json"
        findings = [
            {
                "id": "F001", "category": "AUDIT_SFU_MUFU_OFFLOAD", "severity": "HIGH", "impact_ms": 33.8,
                "title": "SASS SFU/MUFU offload candidates (27 HIGH): k_hot_a(MUFU=36,F2I=48,33.8ms)",
                "evidence": {"kernel_count": 27, "hot_match_count": 3},
            },
            {
                "id": "F002", "category": "AUDIT_IMAD_WIDE_HI", "severity": "HIGH", "impact_ms": 4.1,
                "title": "SASS IMAD.WIDE/IMAD.HI cycle tradeoff (48 kernels): k_gemv(IMAD.W/H=48,8.4%)",
                "evidence": {"kernel_count": 48, "hot_match_count": 2},
            },
            {
                "id": "F003", "category": "NSYS_HIGH_RUN_VARIANCE", "severity": "HIGH", "impact_ms": 0.0,
                "title": "HIGH_RUN_VARIANCE: spread 5.68% across runs",
                "evidence": {"warning": "HIGH_RUN_VARIANCE"},
            },
            {
                "id": "F004", "category": "NSYS_TINY_GRID_GLUE_STORM", "severity": "HIGH", "impact_ms": 4.9,
                "title": "TINY_GRID_GLUE_STORM: 1327 tiny-grid launches (total 4.90 ms)",
                "evidence": {"launch_count": 1327},
            },
            {
                "id": "F005", "category": "NSYS_GPU_AUTONOMY", "severity": "HIGH", "impact_ms": 2.0,
                "title": "GPU autonomy violated: GPU_IDLE_GT_2PCT(2.4%)",
                "evidence": {"violations": ["GPU_IDLE_GT_2PCT(2.4%)"]},
            },
            {
                "id": "F006", "category": "NCU_KERNEL_TRIAGE", "severity": "HIGH", "impact_ms": 1.2,
                "title": "[NCU] k_a: SMEM_BANK_CONFLICTS",
                "evidence": {"diagnoses": [{"pattern": "SMEM_BANK_CONFLICTS"}]},
            },
        ]
        # Compute canonical sha256 via gpu_diag helper
        sys.path.insert(0, str(DIAG.parent))
        import importlib.util
        spec = importlib.util.spec_from_file_location("gd56", str(DIAG))
        gd56 = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(gd56)
        sha = gd56.sha256_canonical(findings)
        mf_j.write_text(json.dumps({
            "kind": "manifest", "schema_version": 2, "manifest_sha256": sha,
            "finding_count": len(findings), "findings": findings,
        }), encoding="utf-8")
        hr_piv = self.td / "hr_piv_56.json"
        hr_piv.write_text(json.dumps({"kind": "headroom", "verdict": "PIVOT", "attainable_pct": 87.5, "false_saturation_alert": False}), encoding="utf-8")

        def _run_cov(disps: list[dict]) -> dict:
            rp = self.td / "resp_56.json"
            rp.write_text(json.dumps({"kind": "triage_response", "manifest_sha256": sha, "dispositions": disps}), encoding="utf-8")
            r = run_diag("check-coverage", str(mf_j), str(rp), "--headroom", str(hr_piv), check=False)
            return json.loads(r.stdout)

        # Case A: Replicate exact v7/v8 excuses -> MUST reject ALL of:
        #   F001 (DRAM-only without xu_pipe/ablation), F002 (bogus pointer arithmetic excuse),
        #   F003 (NSYS_HIGH_RUN_VARIANCE forbidden), F004 (TINY_GRID_GLUE_STORM forbidden),
        #   F005 (NSYS_GPU_AUTONOMY forbidden), F006 (handwavy non-numeric >=0.5ms), + EXCESSIVE_ACCEPT_TRADEOFF
        res_bad = _run_cov([
            {"id": "F001", "verdict": "ACCEPT_TRADEOFF", "root_cause": "mufu reduced 69->57; hot trit_verify runs 83.9-93.8% DRAM BW.", "evidence": "F001"},
            {"id": "F002", "verdict": "ACCEPT_TRADEOFF", "root_cause": "IMAD.WIDE/HI warnings across 48 kernels are 64-bit pointer offset arithmetic", "evidence": "F002"},
            {"id": "F003", "verdict": "ACCEPT_TRADEOFF", "root_cause": "spread 5.68% is a single OS scheduling spike", "evidence": "F003"},
            {"id": "F004", "verdict": "ACCEPT_TRADEOFF", "root_cause": "1327 in-graph nodes counted individually", "evidence": "F004"},
            {"id": "F005", "verdict": "ACCEPT_TRADEOFF", "root_cause": "only 2.4% idle remaining", "evidence": "F005"},
            {"id": "F006", "verdict": "ACCEPT_TRADEOFF", "root_cause": "accepted lut gather tradeoff for now", "evidence": "F006"},
        ])
        self.assertFalse(res_bad["passed"])
        errs_txt = "\n".join(res_bad["errors"])
        for needle in ("F001:", "F002:", "imad_ptr", "F003:", "F004:", "F005:", "F006:", "EXCESSIVE_ACCEPT_TRADEOFF"):
            self.assertIn(needle, errs_txt, f"Missing expected rejection `{needle}` in:\n{errs_txt}")

        # Case B: Even with 1 FIX_NOW, 3 HIGH ACCEPT_TRADEOFF (> FIX_NOW) MUST STILL trigger EXCESSIVE_ACCEPT_TRADEOFF!
        res_ratio = _run_cov([
            {"id": "F001", "verdict": "ACCEPT_TRADEOFF", "root_cause": "NCU DRAM=92.8% and xu_pipe=2.1%; Cody-Waite offload measured +0.2ms regression", "evidence": "F001"},
            {"id": "F002", "verdict": "ACCEPT_TRADEOFF", "root_cause": "SASS audit proved remaining 1D scalar scaling keeps FFMA 1.0c vs IMAD.W/H 4.0c (measured +0.3ms regression)", "evidence": "F002"},
            {"id": "F003", "verdict": "FIX_NOW", "root_cause": "Variance >5% requires quiet-box re-capture", "plan_item": "Lock clocks and re-capture", "evidence": "F003"},
            {"id": "F004", "verdict": "MERGED_WITH", "merged_into": "F005", "root_cause": "Fuse glue kernels inside graph", "evidence": "F004"},
            {"id": "F005", "verdict": "FIX_NOW", "root_cause": "2.4% idle > 2% target", "plan_item": "Fuse host sync out of decode window", "evidence": "F005"},
            {"id": "F006", "verdict": "ACCEPT_TRADEOFF", "root_cause": "NCU shows 0.1% warp stall on lut[256] gather while sustaining 93.8% DRAM BW", "evidence": "F006"},
        ])
        self.assertFalse(res_ratio["passed"], f"Expected EXCESSIVE_ACCEPT_TRADEOFF for 3 HIGH accepts > 2 FIX_NOW: {res_ratio}")
        self.assertTrue(any("EXCESSIVE_ACCEPT_TRADEOFF" in e for e in res_ratio["errors"]), res_ratio["errors"])

        # Case C: Honest FIX_NOW on actionable items + <=2 well-proved ACCEPT_TRADEOFF -> PASS!
        res_ok = _run_cov([
            {"id": "F001", "verdict": "FIX_NOW", "root_cause": "Hot kernels still execute EX2+RCP and 48x F2I", "plan_item": "Offload EX2+RCP to tanh.approx and F2I to magic bias", "evidence": "F001"},
            {"id": "F002", "verdict": "FIX_NOW", "root_cause": "SASS shows integer /26 IMAD.HI in s4s4 epilogue", "plan_item": "Replace /26 with 32-bit shift-mul", "evidence": "F002"},
            {"id": "F003", "verdict": "FIX_NOW", "root_cause": "Variance >5%", "plan_item": "Re-capture quiet box", "evidence": "F003"},
            {"id": "F004", "verdict": "FIX_NOW", "root_cause": "1327 tiny launches", "plan_item": "Fuse row-local glue onto producer grid", "evidence": "F004"},
            {"id": "F005", "verdict": "FIX_NOW", "root_cause": "2.4% idle > 2%", "plan_item": "Eliminate host sync gap", "evidence": "F005"},
            {"id": "F006", "verdict": "ACCEPT_TRADEOFF", "root_cause": "NCU shows 0.1% warp stall on lut[256] random gather while sustaining 93.8% DRAM BW", "evidence": "F006"},
        ])
        self.assertTrue(res_ok["passed"], f"Expected honest FIX_NOW + 1 well-proved ACCEPT_TRADEOFF to PASS: {res_ok}")

    def test_57_ruff_static_analysis_gate_zero_errors(self) -> None:
        # Contract (agent-testing-practices): ALL skill Python files MUST pass `ruff check --select F,E9,B,W6`
        # with 0 errors (catches F821 NameError, B023 closure bugs, F401/F841, B905 zip without strict).
        ruff_bin = shutil.which("ruff")
        if not ruff_bin:
            self.skipTest("ruff binary unavailable")
        py_targets = [
            str(DIAG),
            str(DIAG.parent / "agy_triage_guard.py"),
            str(Path(__file__).resolve()),
            str(DIAG.parent / "gpu_diag_lib"),
        ]
        r_ruff = subprocess.run(
            [ruff_bin, "check", "--output-format", "concise", "--select", "F,E9,B,W6", *py_targets],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(r_ruff.returncode, 0, f"ruff static check failed:\n{r_ruff.stdout}\n{r_ruff.stderr}")

    def test_58_faial_cost_undefined_var_fails_cleanly_with_p_hint(self) -> None:
        # Contract (SKILL.md Step 3.3 + faial-cost runtime param regression):
        # `faial --mode ua` on a kernel indexing global memory by a runtime parameter `M_stride` MUST fail
        # closed (rc=1, NO NameError/Traceback), emit `FAIAL_COST_UA_WARNING`, attach an actionable
        # `-p M_stride=<val>` hint in `notes` AND print `[NOTE]` in default CLI output; re-running with
        # `-p M_stride=16` MUST pass!
        from gpu_diag_lib.docker_tool import docker_daemon_ready
        if not docker_daemon_ready()[0]:
            self.skipTest("Docker daemon unavailable")

        cu = self.td / "k_runtime_stride.cu"
        cu.write_text(
            "#include <cuda_runtime.h>\n"
            "__global__ void k_strided_store(int* out, int M_stride) {\n"
            "    int tid = threadIdx.x;\n"
            "    int idx = (16 * (tid >> 7) + 4 * ((tid & 127) >> 5)) * M_stride + (tid & 31);\n"
            "    out[idx] = tid;\n"
            "}\n",
            encoding="utf-8",
        )
        out_fail = self.td / "fa_ua_undef.json"
        r_fail = run_diag("faial", str(cu), "--mode", "ua", "-b", "256", "--out", str(out_fail), check=False)
        self.assertEqual(r_fail.returncode, 1, f"Expected rc=1 on undefined M_stride, got {r_fail.returncode}\n{r_fail.stdout}\n{r_fail.stderr}")
        self.assertNotIn("Traceback", r_fail.stderr)
        self.assertNotIn("NameError", r_fail.stderr)
        self.assertIn("[NOTE]", r_fail.stdout)
        self.assertIn("-p M_stride=128", r_fail.stdout)
        d_fail = json.loads(out_fail.read_text(encoding="utf-8"))
        self.assertFalse(d_fail["passed"])
        self.assertTrue(any("FAIAL_COST_UA_WARNING" in f for f in d_fail["failures"]), d_fail["failures"])
        self.assertTrue(any("-p M_stride=128" in n for n in d_fail["notes"]), f"Missing -p hint in notes: {d_fail['notes']}")

        out_ok = self.td / "fa_ua_ok.json"
        r_ok = run_diag("faial", str(cu), "--mode", "ua", "-b", "256", "-p", "M_stride=16", "--out", str(out_ok))
        self.assertEqual(r_ok.returncode, 0, r_ok.stdout + r_ok.stderr)
        d_ok = json.loads(out_ok.read_text(encoding="utf-8"))
        self.assertTrue(d_ok["passed"], f"Expected PASS with -p M_stride=16: {d_ok['failures']}")

    def test_59_faial_abs_source_nonparam_cost_notes_and_error_summary(self) -> None:
        # Contract (session f59458b7 regression fixes):
        # 1) `_summarize_faial_error` must never emit a truncated `: 41` tail when stderr has a real error message.
        # 2) Passing a relative `.cu` path to `gpu_diag.py faial` must record the canonical absolute `source` path
        #    (prevents phantom cwd-prefixed keys in guard ledgers).
        # 3) On a kernel with `DRF: PASS` and `COST[bc]: PASS` whose only `could not simulate cost` warnings are
        #    on non-parameter variables (data-dependent DRAM load `@AccessState*` or bit-shift loop var `s`),
        #    `faial --mode all` must downgrade those to `[NOTE]` (NOT emit bogus `-p s=<val>` or hard FAIL).
        sys.path.insert(0, str(DIAG.parent))
        from gpu_diag_lib.faial_tool import _summarize_faial_error

        noisy_rc122 = (
            "Fatal error: exception Failure(\"Unsupported inline assembly in PTX block\")\n"
            "Raised at Stdlib.failwith in file \"stdlib.ml\", line 29, characters 17-33\n"
            ": 41\n"
        )
        msg = _summarize_faial_error(noisy_rc122, [], [])
        self.assertIn("Unsupported inline assembly", msg)
        self.assertNotEqual(msg.strip(), ": 41")

        from gpu_diag_lib.docker_tool import docker_daemon_ready
        if not docker_daemon_ready()[0]:
            self.skipTest("Docker daemon unavailable")

        sub = self.td / "src" / "sub"
        sub.mkdir(parents=True)
        cu = sub / "k_bitshift_lut.cu"
        cu.write_text(
            "#include <cuda_runtime.h>\n"
            "__global__ void k_bitshift_lut(const unsigned int* __restrict__ codes, int* __restrict__ out) {\n"
            "    __shared__ int sm[256];\n"
            "    int tid = threadIdx.x;\n"
            "    sm[tid] = tid;\n"
            "    __syncthreads();\n"
            "    int acc = 0;\n"
            "    for (int s = 1; s < 32; s <<= 1) {\n"
            "        acc += sm[(tid & ~(s - 1)) * 2 + (tid & (s - 1))];\n"
            "    }\n"
            "    unsigned int c = codes[tid] & 255u;\n"
            "    out[tid] = acc + sm[c];\n"
            "}\n",
            encoding="utf-8",
        )
        out_j = self.td / "fa_rel.json"
        r = subprocess.run(
            [sys.executable, str(DIAG), "faial", "src/sub/k_bitshift_lut.cu", "--mode", "all", "-b", "128", "--out", str(out_j)],
            cwd=str(self.td),
            capture_output=True,
            text=True,
        )
        self.assertEqual(r.returncode, 0, f"Expected PASS on non-param bitshift/LUT cost warnings:\n{r.stdout}\n{r.stderr}")
        d = json.loads(out_j.read_text(encoding="utf-8"))
        self.assertEqual(d["source"], str(cu.resolve()), "faial must emit canonical absolute source path")
        self.assertIn(str(cu.resolve()), r.stdout)
        self.assertTrue(d["passed"], d["failures"])
        # Must NOT emit bogus `-p s=<val>` for a local loop variable
        self.assertFalse(any("-p s" in n for n in d["notes"]), f"Bogus -p hint for local var: {d['notes']}")
        self.assertTrue(any("ncu" in n.lower() or "non-param" in n.lower() or "data-dependent" in n.lower() for n in d["notes"]), d["notes"])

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
        subprocess.check_call(["nvcc", "-O3", "-arch=sm_89", str(cu_clean), "-o", str(exe_clean)])
        r_clean = run_diag("audit", "--binary", str(exe_clean), "--strict-int", check=False)
        self.assertEqual(r_clean.returncode, 0, r_clean.stdout + r_clean.stderr)

        # 2) Binary with MUFU/VQ_MUFU warning only (0 hard errors) -> exit 2 (both with and without --strict-int)
        cu_warn = self.td / "aud_mufu_warn.cu"
        cu_warn.write_text(
            "__global__ void k_tanh_f2i(const float* __restrict__ x, int* __restrict__ out) {\n"
            "    int i = threadIdx.x;\n"
            "    float v = x[i];\n"
            "    float t0, t1, t2, t3;\n"
            "    asm(\"tanh.approx.f32 %0, %1;\" : \"=f\"(t0) : \"f\"(v));\n"
            "    asm(\"tanh.approx.f32 %0, %1;\" : \"=f\"(t1) : \"f\"(v + 1.0f));\n"
            "    asm(\"tanh.approx.f32 %0, %1;\" : \"=f\"(t2) : \"f\"(v + 2.0f));\n"
            "    asm(\"tanh.approx.f32 %0, %1;\" : \"=f\"(t3) : \"f\"(v + 3.0f));\n"
            "    out[i] = __float2int_rn(t0 * 127.0f) + __float2int_rn(t1 * 127.0f) + __float2int_rn(t2 * 127.0f) + __float2int_rn(t3 * 127.0f);\n"
            "}\n"
            "int main() { return 0; }\n",
            encoding="utf-8",
        )
        exe_warn = self.td / "aud_mufu_warn"
        subprocess.check_call(["nvcc", "-O3", "-arch=sm_89", str(cu_warn), "-o", str(exe_warn)])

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

    def test_61_faial_rejected_kernel_reported_and_distinct_from_missing_instantiate(self) -> None:
        # Contract (session 3d312ce2 regression on k_flash_attn_imma_l2i8_t):
        # 1) When `faial-drf --json` puts a kernel into `rejected` (e.g. `undefined-kernel` via an undefined callee),
        #    `gpu_diag.py faial` MUST fail-closed with `verdict == "REJECTED"`, emit `FAIAL_DRF_REJECTED` naming the
        #    kernel + callee path + sanitize hint, and MUST NOT emit the misleading `pass --instantiate` message.
        # 2) Partial rejection (1 clean kernel + 1 rejected kernel in the same file) MUST ALSO fail-closed (never silently PASS).
        # 3) A truly uninstantiated template `.cuh` (0 concrete `__global__` kernels in AST) MUST STILL report `EMPTY_KERNELS`
        #    with the `--instantiate` hint.
        from gpu_diag_lib.docker_tool import docker_daemon_ready
        if not docker_daemon_ready()[0]:
            self.skipTest("Docker daemon unavailable")

        # Case 1: Only rejected kernel (`kernels: []`, `rejected: [...]`)
        cu_rej = self.td / "k_rejected_only.cu"
        cu_rej.write_text(
            "#include <cuda_runtime.h>\n"
            "__device__ void ext_touch(float* s, int i);\n"
            "__global__ void k_ext(const float* in, float* out) {\n"
            "    __shared__ float sm[32];\n"
            "    int i = threadIdx.x;\n"
            "    sm[i] = in[i];\n"
            "    __syncthreads();\n"
            "    ext_touch(sm, i);\n"
            "    out[i] = sm[i];\n"
            "}\n",
            encoding="utf-8",
        )
        out_rej = self.td / "fa_rej.json"
        r1 = run_diag("faial", str(cu_rej), "--mode", "drf", "-b", "32", "--out", str(out_rej), check=False)
        d1 = json.loads(out_rej.read_text(encoding="utf-8"))
        self.assertEqual(r1.returncode, 1, f"Expected exit 1 on rejected kernel:\n{r1.stdout}\n{r1.stderr}")
        self.assertFalse(d1["passed"])
        self.assertEqual(d1["drf"]["verdict"], "REJECTED", d1["drf"])
        self.assertTrue(d1["drf"].get("rejected"), f"Expected structured rejected list: {d1['drf']}")
        self.assertTrue(any("FAIAL_DRF_REJECTED" in f and "k_ext" in f and "ext_touch" in f for f in d1["failures"]), d1["failures"])
        self.assertFalse(any("--instantiate" in f for f in d1["failures"]), d1["failures"])
        self.assertTrue(any("sanitize" in f for f in d1["failures"]), d1["failures"])

        # Case 2: Partial rejection (1 clean kernel + 1 rejected kernel) MUST fail-closed (never silent PASS!)
        cu_mix = self.td / "k_mixed_rejected.cu"
        cu_mix.write_text(
            "#include <cuda_runtime.h>\n"
            "__device__ void ext_touch(float* s, int i);\n"
            "__global__ void k_clean(const float* in, float* out) {\n"
            "    int i = threadIdx.x;\n"
            "    out[i] = in[i];\n"
            "}\n"
            "__global__ void k_ext2(const float* in, float* out) {\n"
            "    __shared__ float sm[32];\n"
            "    int i = threadIdx.x;\n"
            "    sm[i] = in[i];\n"
            "    __syncthreads();\n"
            "    ext_touch(sm, i);\n"
            "    out[i] = sm[i];\n"
            "}\n",
            encoding="utf-8",
        )
        out_mix = self.td / "fa_mix.json"
        r2 = run_diag("faial", str(cu_mix), "--mode", "drf", "-b", "32", "--out", str(out_mix), check=False)
        d2 = json.loads(out_mix.read_text(encoding="utf-8"))
        self.assertEqual(r2.returncode, 1, f"Partial rejected kernel MUST fail-closed:\n{r2.stdout}")
        self.assertFalse(d2["passed"])
        self.assertEqual(d2["drf"]["verdict"], "REJECTED", d2["drf"])
        self.assertIn("k_clean", d2["drf"]["kernels"])
        self.assertTrue(any("FAIAL_DRF_REJECTED" in f and "k_ext2" in f for f in d2["failures"]), d2["failures"])

        # Case 3: Truly uninstantiated `.cuh` template STILL emits EMPTY_KERNELS + `--instantiate` hint
        cuh_tpl = self.td / "k_uninst_tpl.cuh"
        cuh_tpl.write_text(
            "#include <cuda_runtime.h>\n"
            "template <int N>\n"
            "__global__ void k_tpl_only(const int* in, int* out) {\n"
            "    __shared__ int sm[N];\n"
            "    int i = threadIdx.x;\n"
            "    if (i < N) { sm[i] = in[i]; __syncthreads(); out[i] = sm[i]; }\n"
            "}\n",
            encoding="utf-8",
        )
        out_tpl = self.td / "fa_tpl.json"
        r3 = run_diag("faial", str(cuh_tpl), "--mode", "drf", "-b", "32", "--out", str(out_tpl), check=False)
        d3 = json.loads(out_tpl.read_text(encoding="utf-8"))
        self.assertEqual(r3.returncode, 1)
        self.assertEqual(d3["drf"]["verdict"], "EMPTY_KERNELS", d3["drf"])
        self.assertTrue(any("--instantiate" in f for f in d3["failures"]), d3["failures"])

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

        # 3) Live `nsys-capture --timeout 2` on a hanging target exits 1 cleanly (no Python Traceback, shows partial output)
        if shutil.which("nsys"):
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

    def test_65_triage_op_level_win_anti_kb_binding_and_docs_checklist(self) -> None:
        # Contract (Requirements 3 & 5):
        # 1) `triage` MUST classify top-8 hot kernels by op (`attention.verify`, `attention.reduce`, `gemm.quant`,
        #    `ssm.gdn`, `lm_head`) and emit >=1 WIN + >=1 ANTI KB recipe per hot op directly into BOTH
        #    `diag_manifest.json` and `diag_advice.json` — even from NSYS alone without narrow NCU tags!
        # 2) `references/gpu-autonomy-and-levers.md` MUST include the 5-row Attention Verification Checklist, and
        #    `SKILL.md` MUST document the Prompt-length != Decode-context gate.
        nsys_j = self.td / "ops_nsys.json"
        nsys_payload = {
            "kind": "nsys",
            "source": str(nsys_j),
            "gpu": {"name": "RTX 4060 Ti", "sm_count": 34, "bw_gb_s": 288.0, "vram_gb": 16.0},
            "summary": {"window_ms": 100.0, "gpu_busy_ms": 99.0, "gpu_idle_ms": 1.0, "gpu_idle_pct": 1.0, "rounds": 1, "ms_per_round": 100.0, "total_kernel_launches": 500, "distinct_kernels": 5, "h2d_calls": 0, "d2h_calls": 0, "d2d_calls": 0, "pageable_memcpy_calls": 0},
            "kernels": [
                {"short_name": "k_attn_verify_k5v5_imma_z<2>", "calls": 32, "total_ms": 28.0, "avg_us": 875.0, "grid_max": 64, "block_threads": 256, "regs": 64, "pct_kernel_time": 28.0, "flags": []},
                {"short_name": "k_gemm_trit_s8_imma", "calls": 192, "total_ms": 26.0, "avg_us": 135.4, "grid_max": 128, "block_threads": 256, "regs": 96, "pct_kernel_time": 26.0, "flags": []},
                {"short_name": "k_lstate_wy_apply_ozaki2", "calls": 48, "total_ms": 20.0, "avg_us": 416.7, "grid_max": 64, "block_threads": 256, "regs": 80, "pct_kernel_time": 20.0, "flags": []},
                {"short_name": "k_lm_head_argmax_q4_ksliced", "calls": 16, "total_ms": 15.0, "avg_us": 937.5, "grid_max": 68, "block_threads": 256, "regs": 64, "pct_kernel_time": 15.0, "flags": []},
                {"short_name": "k_attn_splitkv_reduce", "calls": 32, "total_ms": 10.0, "avg_us": 312.5, "grid_max": 4, "block_threads": 128, "regs": 48, "pct_kernel_time": 10.0, "flags": []},
            ],
            "idle_gap_chains": [],
            "warnings": [],
        }
        nsys_j.write_text(json.dumps(nsys_payload), encoding="utf-8")
        tdir = self.td / "triage_ops"
        run_diag("triage", "--nsys", str(nsys_j), "--out-dir", str(tdir))
        mf = json.loads((tdir / "diag_manifest.json").read_text(encoding="utf-8"))
        adv = json.loads((tdir / "diag_advice.json").read_text(encoding="utf-8"))

        for label, doc in (("manifest", mf), ("advice", adv)):
            checks = doc.get("hot_op_checklists") or []
            by_op = {c["op"]: c for c in checks}
            for req_op in ("attention.verify", "attention.reduce", "gemm.quant", "ssm.gdn", "lm_head"):
                self.assertIn(req_op, by_op, f"{label} missing hot_op_checklist for {req_op}: {list(by_op)}")
                self.assertTrue(by_op[req_op].get("win_recipes"), f"{label}:{req_op} missing WIN recipe")
                self.assertTrue(by_op[req_op].get("anti_recipes"), f"{label}:{req_op} missing ANTI recipe")

        # Architectural attention recipes MUST surface automatically in diag_advice without manual `recipes --search`
        all_adv_ids = {a["id"] for a in adv.get("top_action_plan", [])}
        for c in adv.get("hot_op_checklists", []):
            all_adv_ids.update(r["id"] for r in c.get("win_recipes", []))
        self.assertIn("multiquery-imma-single-kv-read", all_adv_ids)
        self.assertIn("split-kv-makespan-heuristic-and-warp-parallel-merge", all_adv_ids)
        self.assertIn("bmma-1bit-coarse-kv-prefilter", all_adv_ids)

        # Verify docs updates
        skill_root = Path(__file__).resolve().parent.parent
        levers_txt = (skill_root / "references" / "gpu-autonomy-and-levers.md").read_text(encoding="utf-8")
        for tok in ("Attention Verification Checklist", "1-READ KV", "*d_pos_ptr", "part_ml[split][head]", "sel_cnt = -1", "Zero legacy non-Split-KV"):
            self.assertIn(tok, levers_txt, f"Missing `{tok}` in gpu-autonomy-and-levers.md")
        skill_txt = (skill_root / "SKILL.md").read_text(encoding="utf-8")
        self.assertIn("--short-prompt-long-decode", skill_txt)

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

    def test_67_hygiene_min6_jscpd_and_dead_device_inline_helpers(self) -> None:
        # Contract:
        # (a) `hygiene --strict` MUST default to jscpd `--formats-exts cpp:cu,cuh,hpp,... --min-lines 6 --min-tokens 50`
        #     so a 6-line (>=50-token) clone across .cuh/.hpp/.cu fails closed (`CODE_DUPLICATION`) without extra flags,
        #     while a 5-line block stays below threshold.
        # (b) `hygiene --strict` MUST scan for unused `__device__`/`__forceinline__`/`inline`/`static` helpers
        #     (C++/CUDA analogue of Rust `deadwood`, `dead_helper_count == 0`) with fixed-point transitive pruning,
        #     ignoring forward declarations and self-recursion, with 0 false positives on live helpers, templates,
        #     function pointers, struct methods, and constexpr array initializers.

        # --- Part A: jscpd default min-lines=6, min-tokens=50 across .cuh & .hpp ---
        if _jscpd_available():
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

        # --- Part B: C++/CUDA deadwood (`dead_helper_count == 0`, transitive + self-recursion + fwd-decl) ---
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
            "__global__ void k_smuggle(const int32_t* x_f32bits, int32_t* out_bits) {\n"
            "    __shared__ int32_t sm_red[512];\n"
            "    int tid = threadIdx.x;\n"
            "    float v = __int_as_float(x_f32bits[tid]) * 2.0f;\n"
            "    sm_red[tid] = __float_as_int(v);\n"
            "    __syncthreads();\n"
            "    out_bits[tid] = __float_as_int(__int_as_float(sm_red[tid]) + 1.0f);\n"
            "}\n"
            "void launch_smug(const int32_t* x, int32_t* o) { k_smuggle<<<1, 256>>>(x, o); }\n",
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
            "__global__ void k_honest(\n"
            "    const int8_t* x,\n"
            "    // FP32_BOUNDARY(reason=residual_fp32, proof=FP32 4B equals int32 Q16 4B with 0% BW loss and 8.4x faster FFMA)\n"
            "    float* d_residual,\n"
            "    float* d_part_ml,\n"
            "    float* d_lse,\n"
            "    float* d_loss,\n"
            "    float* d_atomic_acc,\n"
            "    uint32_t* exp_out,\n"
            "    int32_t* q_out\n"
            ") {\n"
            "    int tid = threadIdx.x;\n"
            "    float v = static_cast<float>(x[tid]) * 0.5f;\n"
            "    uint32_t exp_b = (__float_as_uint(v) >> 23u) & 0xFFu;\n"
            "    float rcp = __uint_as_float(0x7EF311C2u - __float_as_uint(fabsf(v) + 1e-6f));\n"
            "    uint32_t q = __float_as_uint(fmaf(v * rcp, 127.0f, 12582912.0f)) - 0x4B400000u;\n"
            "    float reg_s0[2] = {v, rcp};\n"
            "    reg_s0[0] = k5v5_combine_helper(__float_as_int(reg_s0[0]), 1);\n"
            "    exp_out[tid] = (__float_as_uint(v) >> 23u) & 0xFFu;\n"
            "    q_out[tid] = static_cast<int32_t>(q + exp_b);\n"
            "    d_residual[tid] = v;\n"
            "    d_part_ml[tid] = v;\n"
            "    d_lse[tid] = v;\n"
            "    d_loss[0] = v;\n"
            "    atomicAdd(&d_atomic_acc[0], v);\n"
            "}\n"
            "void launch_honest(const int8_t* x, float* r, float* p, float* l, float* ls, float* a, uint32_t* e, int32_t* q) {\n"
            "    k_honest<<<1, 32>>>(x, r, p, l, ls, a, e, q);\n"
            "}\n",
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

        # --- (3) Static SMEM 2D pow2-128B unswizzled bank-conflict detector ---
        bc_bad = self.td / "smem_bc_bad.cu"
        bc_bad.write_text(
            "__global__ void k_bc_bad(const int* in, int* out) {\n"
            "    __shared__ int32_t sm_tile[32][32];\n"
            "    int tid = threadIdx.x;\n"
            "    sm_tile[tid][0] = in[tid];\n"
            "    __syncthreads();\n"
            "    int acc = 0;\n"
            "    for (int c = 0; c < 32; ++c) acc += sm_tile[tid][c];\n"
            "    out[tid] = acc;\n"
            "}\n"
            "void l_bc_bad(const int* i, int* o) { k_bc_bad<<<1, 32>>>(i, o); }\n",
            encoding="utf-8",
        )
        out_bcb = self.td / "hyg_bc_bad.json"
        r_bcb = run_diag("hygiene", str(bc_bad), "--strict", "--no-dup-check", "--out", str(out_bcb), check=False)
        self.assertEqual(r_bcb.returncode, 1, f"Unswizzled 32x32 int32 SMEM column read must FAIL:\n{r_bcb.stdout}")
        self.assertIn("SMEM_BANK_CONFLICT_UNSWIZZLED", r_bcb.stdout)
        self.assertGreaterEqual(json.loads(out_bcb.read_text(encoding="utf-8"))["summary"]["smem_bank_conflict_risks"], 1)

        # Padded (+4B, +16B), XOR-swizzled, and warp-uniform rows MUST PASS with 0 bank-conflict risks
        bc_ok = self.td / "smem_bc_ok.cu"
        bc_ok.write_text(
            "__global__ void k_bc_ok(const int* in, int* out) {\n"
            "    __shared__ int32_t sm_pad4[32][33];\n"
            "    __shared__ int4 sm_pad16[32][9];\n"
            "    __shared__ int32_t sm_xor[32][32];\n"
            "    __shared__ int32_t sm_warp[8][32];\n"
            "    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;\n"
            "    sm_pad4[lane][0] = in[tid];\n"
            "    sm_pad16[lane][0] = make_int4(in[tid], 0, 0, 0);\n"
            "    sm_xor[lane][lane ^ 0] = in[tid];\n"
            "    sm_warp[warp][lane] = in[tid];\n"
            "    __syncthreads();\n"
            "    out[tid] = sm_pad4[lane][0] + sm_pad16[lane][0].x + sm_xor[lane][0 ^ lane] + sm_warp[warp][lane];\n"
            "}\n"
            "void l_bc_ok(const int* i, int* o) { k_bc_ok<<<1, 256>>>(i, o); }\n",
            encoding="utf-8",
        )
        out_bco = self.td / "hyg_bc_ok.json"
        r_bco = run_diag("hygiene", str(bc_ok), "--strict", "--no-dup-check", "--out", str(out_bco), check=False)
        self.assertEqual(r_bco.returncode, 0, f"Padded/XOR/warp-uniform SMEM must PASS:\n{r_bco.stdout}")
        self.assertEqual(json.loads(out_bco.read_text(encoding="utf-8"))["summary"]["smem_bank_conflict_risks"], 0)

        # --- (4) Binary SASS LDS.S8/LDS.U8/STS.U8 byte-wide SMEM detector ---
        if shutil.which("nvcc") and shutil.which("cuobjdump"):
            b8_cu = self.td / "smem_lds8_probe.cu"
            b8_cu.write_text(
                "#include <cuda_runtime.h>\n"
                "#include <cstdint>\n"
                "__global__ void k_bad_lds8(const int8_t* in, int32_t* out) {\n"
                "    __shared__ int8_t sm[32][128];\n"
                "    int tid = threadIdx.x;\n"
                "    for (int c = 0; c < 4; ++c) sm[tid][c * 32 + tid] = in[tid * 4 + c];\n"
                "    __syncthreads();\n"
                "    int32_t acc = 0;\n"
                "    for (int c = 0; c < 128; ++c) acc += static_cast<int32_t>(sm[tid][c]);\n"
                "    out[tid] = acc;\n"
                "}\n"
                "int main() { return 0; }\n",
                encoding="utf-8",
            )
            b8_exe = self.td / "smem_lds8_probe"
            subprocess.check_call(["nvcc", "-O3", "-arch=sm_89", str(b8_cu), "-o", str(b8_exe)])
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
            "void setup_bench(int n) {\n"
            "    float* d_out_a = nullptr;\n"
            "    float* d_out_b = nullptr;\n"
            "    // FP32_BOUNDARY(reason=host_boundary, proof=Benchmark reference FP32 output buffer 4B/elem 16384 elems for FP64 cos parity)\n"
            "    cudaMalloc(&d_out_a, n * sizeof(float));\n"
            "    cudaMalloc(&d_out_b, n * sizeof(float)); // FP32_BOUNDARY(reason=split_partial, proof=Split-K FP32 accum workspace 34x4096x4B=557KB < 0.2% DRAM)\n"
            "}\n",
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
            '#include "quant_gemm_u8.cuh"\n'
            "void run_all(const uint8_t* w, int32_t* o) {\n"
            "    k_quant_v0<<<1, 32>>>(w, o);\n"
            "    k_quant_v1<<<1, 32>>>(w, o);\n"
            "    k_quant_v2<<<1, 32>>>(w, o);\n"
            "    k_quant_v3<<<1, 32>>>(w, o);\n"
            "}\n",
            encoding="utf-8",
        )
        out_pair = self.td / "aud_pair.json"
        run_diag("audit", "--src-dir", str(iso_cuh), "--strict-int", "--out", str(out_pair))
        dpair = json.loads(out_pair.read_text(encoding="utf-8"))
        self.assertEqual(dpair["summary"]["dead_global_kernel_count"], 1)
        self.assertEqual(dpair["dead_global_kernels"][0]["kernel"], "k_quant_v4")

    # 70. SMEM bank-conflict & LDGSTS excessive-wavefront KB cards: BM25 search, --read, and advise routing
    def test_70_smem_bank_conflict_kb_recipes_and_ldgsts_routing(self) -> None:
        expected_ids = [
            "ldgsts-128b-excessive-wavefronts-and-row-width-split",
            "cute-swizzle-bms-xor-and-ldmatrix-stmatrix-cookbook",
            "smem-bank-conflict-cookbook-scan-transpose-64b-and-byte-pack",
        ]
        # (1) --read returns all 3 full markdown cards with key silicon-verified rules
        r_read = run_diag("recipes", "--read", *expected_ids)
        self.assertIn("LDGSTS.E.BYPASS.128", r_read.stdout)
        self.assertIn("swizzle_bms", r_read.stdout)
        self.assertIn("CONFLICT_FREE_OFFSET", r_read.stdout)

        # (2) BM25 --search surfaces each card in top 3 for domain queries
        queries = [
            ("LDGSTS.E.BYPASS.128 sh_exc 8.0w UncoalescedSharedAccess 64 B/row", expected_ids[0]),
            ("Swizzle<3, 4, 3> ldmatrix stmatrix byte_off bijection", expected_ids[1]),
            ("Blelloch scan CONFLICT_FREE_OFFSET 64-bit transpose LDS.S8 bank conflict", expected_ids[2]),
        ]
        for q, want_id in queries:
            r_q = run_diag("recipes", "--search", q, "--top", "3", "--json")
            hits = [item["id"] for item in json.loads(r_q.stdout)["recipes"]]
            self.assertIn(want_id, hits, f"Query `{q}` missed `{want_id}` in top 3: {hits}")

        # (3) advise routes all 3 real finding shapes to their respective KB cards
        manifest = {
            "kind": "manifest",
            "verdict": "CONTINUE",
            "findings": [
                {
                    "id": "F001",
                    "tier": 4,
                    "severity": "HIGH",
                    "category": "NCU_KERNEL_TRIAGE",
                    "loss_ms": 2.5,
                    "title": "[NCU] imma_v2_128x128_s3 (159 us): SMEM_BANK_CONFLICTS; UncoalescedSharedAccess LDGSTS.E.BYPASS.128 sh_exc=253952(8.0w) 64 B/row",
                    "detail": "shared_st_bc=0, UncoalescedSharedAccess 524288 excessive wavefronts on LDGSTS.E.BYPASS.128",
                    "next_action": "Inspect LDGSTS 64B row split vs BK=128",
                },
                {
                    "id": "F002",
                    "tier": 4,
                    "severity": "HIGH",
                    "category": "NCU_KERNEL_TRIAGE",
                    "loss_ms": 1.8,
                    "title": "[NCU] k_gemm_ldsm (120 us): SMEM_BANK_CONFLICTS on ldmatrix Swizzle_64B sm_out",
                    "detail": "LDSM.16.M88.4 and sm_out STS bank conflicts",
                    "next_action": "Apply Swizzle<B,4,3> XOR swizzle",
                },
                {
                    "id": "F003",
                    "tier": 4,
                    "severity": "MEDIUM",
                    "category": "AUDIT_SMEM_BYTE_WIDE_ACCESS",
                    "loss_ms": 0.9,
                    "title": "[AUDIT] k_scan_lut: AUDIT_SMEM_BYTE_WIDE_ACCESS LDS.S8=16 Blelloch scan bank conflict",
                    "detail": "Byte-wide LDS.S8 and transpose bank conflicts in SMEM",
                    "next_action": "Pack LDS.32 and apply CONFLICT_FREE_OFFSET",
                },
            ],
        }
        mf = self.td / "smem_advise_manifest.json"
        mf.write_text(json.dumps(manifest), encoding="utf-8")
        out_adv = self.td / "smem_advise_out.json"
        run_diag("advise", str(mf), "--backend", "cuda", "--out", str(out_adv))
        adv = json.loads(out_adv.read_text(encoding="utf-8"))
        by_fid = {row["id"]: [r["id"] for r in row.get("try_recipes", [])] for row in adv["recommendations"]}
        self.assertIn(expected_ids[0], by_fid["F001"], by_fid)
        self.assertIn(expected_ids[1], by_fid["F002"], by_fid)
        self.assertIn(expected_ids[2], by_fid["F003"], by_fid)

    # 71. sass-verify `imma_s8` and `imma_u8` on live sm_89 S8.S8 / U8.S8 / S8.U8 / U8.U8 / U8.U8.SAT / HMMA kernels
    def test_71_sass_verify_imma_u8_mixed_and_satfinite(self) -> None:
        if not shutil.which("nvcc"):
            self.skipTest("nvcc not available")
        cu = self.td / "imma_sign_probes.cu"
        cu.write_text(
            "#include <cstdint>\n"
            "#include <cuda_fp16.h>\n"
            "#define IMMA_K(NAME, OP) \\\n"
            "__global__ void NAME(int32_t* o, const uint32_t* a, const uint32_t* b) { \\\n"
            "    int32_t c[4] = {0, 0, 0, 0}; \\\n"
            '    asm volatile(OP " {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\\n" \\\n'
            '        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]) \\\n'
            '        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1])); \\\n'
            "    o[threadIdx.x] = c[0] ^ c[1] ^ c[2] ^ c[3]; \\\n"
            "}\n"
            'IMMA_K(k_imma_s8s8, "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32")\n'
            'IMMA_K(k_imma_u8s8, "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32")\n'
            'IMMA_K(k_imma_s8u8, "mma.sync.aligned.m16n8k32.row.col.s32.s8.u8.s32")\n'
            'IMMA_K(k_imma_u8u8, "mma.sync.aligned.m16n8k32.row.col.s32.u8.u8.s32")\n'
            'IMMA_K(k_imma_u8u8_sat, "mma.sync.aligned.m16n8k32.row.col.satfinite.s32.u8.u8.s32")\n'
            "__global__ void k_hmma_bad(float* o, const uint32_t* a, const uint32_t* b) {\n"
            "    float c[4] = {0.f, 0.f, 0.f, 0.f};\n"
            '    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\\n"\n'
            '        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])\n'
            '        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));\n'
            "    o[threadIdx.x] = c[0] + c[1] + c[2] + c[3];\n"
            "}\n",
            encoding="utf-8",
        )
        cubin = self.td / "imma_sign_probes.cubin"
        subprocess.check_call(["nvcc", "-O3", "-arch=sm_89", "-cubin", str(cu), "-o", str(cubin)])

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

    # 72. IMMA U8/S8, satfinite non-associativity, 0x4B400000 K_sub ceilings, and requant/zero-point KB routing
    def test_72_imma_u8_satfinite_magic_bias_routing_and_kb_guards(self) -> None:
        # (1) BM25 --search surfaces all 3 updated guards in top 3
        for q, want_id in (
            ("satfinite clamps irreversibly WRAP Ozaki-2", "ozaki-unsigned-subleading-slices-and-esc-adaptive-precision"),
            ("never enable satfinite CRT modular equivalence", "ozaki2-crt-coprime-moduli-and-fma-magic-mod-reduction"),
            ("0x4B400000 K_sub 128 U8.S8 64 U8.U8 satfinite", "int8-imma-magic-bias-fp32-epilogue"),
        ):
            r_q = run_diag("recipes", "--search", q, "--top", "3", "--json")
            hits = [item["id"] for item in json.loads(r_q.stdout)["recipes"]]
            self.assertIn(want_id, hits, f"Query `{q}` missed `{want_id}` in top 3: {hits}")

        # (2) advise routes u8.s8/satfinite/wraparound and requant/zero-point findings to exact KB cards
        manifest = {
            "kind": "manifest",
            "verdict": "CONTINUE",
            "findings": [
                {
                    "id": "F001",
                    "tier": 4,
                    "severity": "HIGH",
                    "category": "NCU_KERNEL_TRIAGE",
                    "loss_ms": 2.0,
                    "title": "[NCU] k_gemm_pv: IMMA u8.s8 satfinite INT32 wraparound check",
                    "detail": "Check safe K ceiling and wraparound vs satfinite on imma_u8",
                    "next_action": "Verify K_sub ceiling and .satfinite policy",
                },
                {
                    "id": "F002",
                    "tier": 4,
                    "severity": "MEDIUM",
                    "category": "NCU_KERNEL_TRIAGE",
                    "loss_ms": 1.5,
                    "title": "[NCU] k_requant_asym: asymmetric u8 zero-point requantization",
                    "detail": "Requantized weights with zero-point and 0x4B400000 magic bias",
                    "next_action": "Use U8.S8 gsum compensation and check magic-bias K_sub limit",
                },
            ],
        }
        mf = self.td / "imma_u8_advise_manifest.json"
        mf.write_text(json.dumps(manifest), encoding="utf-8")
        out_adv = self.td / "imma_u8_advise_out.json"
        run_diag("advise", str(mf), "--backend", "cuda", "--out", str(out_adv))
        adv = json.loads(out_adv.read_text(encoding="utf-8"))
        by_fid = {row["id"]: [r["id"] for r in row.get("try_recipes", [])] for row in adv["recommendations"]}
        self.assertIn("ozaki-unsigned-subleading-slices-and-esc-adaptive-precision", by_fid["F001"], by_fid)
        self.assertIn("int8-imma-magic-bias-fp32-epilogue", by_fid["F002"], by_fid)
        self.assertIn("swar-subbyte-uint-to-int-and-sm80-cvt-pack-redux-quant", by_fid["F002"], by_fid)

    # 72. Undocumented SASS control codes, sm_120 UR/UFFMA, sm_100 CREDUX, FTZ, TMU/TTU, and fixed-function offloads
    def test_72_undocumented_sass_ftz_and_fixed_function_offload_kb_routing(self) -> None:
        expected_ids = [
            "sass-control-codes-batch-t-barrier-exempt-and-yield-cost",
            "sm120-256-uniform-regs-indexed-gpr-and-uniform-fp",
            "sm100-credux-f32-and-cross-arch-opcode-recycling",
            "ftz-subnormal-div-sqrt-speedup-vs-underflow-trap",
            "texture-tmu-and-rt-core-ttu-offload-boundaries",
            "fixed-function-gpu-offload-de-nvenc-ofa-tma-and-rops",
        ]
        r_read = run_diag("recipes", "--read", *expected_ids)
        for needle in ("BARRIER_EXEMPT", "UFFMA", "CREDUX.MAX.F32", "div.rn.ftz.f32", "tex2Dgather", "cuMemBatchDecompressAsync", "Gaussian_Subsample2x2_Luma_BL2BL_v2", "VK_KHR_ray_query", "VK_KHR_cooperative_matrix"):
            self.assertIn(needle, r_read.stdout)

        queries = [
            ("batch_t BARRIER_EXEMPT opex yield control code SASS", expected_ids[0]),
            ("sm_120a 256 uniform registers UFFMA indexed GPR R[URx]", expected_ids[1]),
            ("sm_100a CREDUX redux.sync.max.f32 CLMAD opcode recycling 0x2cc", expected_ids[2]),
            ("ftz subnormal div.rn.f32 __fdividef underflow trap", expected_ids[3]),
            ("tex2D TMU 9-bit interpolation TTU RT core BVH offload", expected_ids[4]),
            ("Blackwell Decompression Engine cuMemBatchDecompressAsync NVENC OFA Green Contexts", expected_ids[5]),
        ]
        for q, want_id in queries:
            r_q = run_diag("recipes", "--search", q, "--top", "3", "--json")
            hits = [item["id"] for item in json.loads(r_q.stdout)["recipes"]]
            self.assertIn(want_id, hits, f"Query `{q}` missed `{want_id}` in top 3: {hits}")

        manifest = {
            "kind": "manifest",
            "verdict": "CONTINUE",
            "findings": [
                {"id": "F001", "tier": 4, "severity": "HIGH", "category": "NCU_KERNEL_TRIAGE", "loss_ms": 2.0,
                 "title": "[NCU] k_gemm: BARRIER_EXEMPT batch_t yield=1 opex stall_barrier", "detail": "SASS control code yield=1"},
                {"id": "F002", "tier": 4, "severity": "HIGH", "category": "NCU_KERNEL_TRIAGE", "loss_ms": 1.9,
                 "title": "[NCU] k_bw: sm_120a UFFMA R[URx] 256 uniform registers spill", "detail": "uniform FP and UDP forwarding"},
                {"id": "F003", "tier": 4, "severity": "HIGH", "category": "NCU_KERNEL_TRIAGE", "loss_ms": 1.8,
                 "title": "[NCU] k_red: sm_100a CREDUX redux.f32 CLMAD 0x2cc opcode recycling", "detail": "CREDUX rejected on sm_120a"},
                {"id": "F004", "tier": 4, "severity": "HIGH", "category": "NCU_KERNEL_TRIAGE", "loss_ms": 1.7,
                 "title": "[NCU] k_norm: div.rn.f32 noftz subnormal FTZ slowpath __fdividef", "detail": "208 insns IEEE div without ftz"},
                {"id": "F005", "tier": 4, "severity": "MEDIUM", "category": "NCU_KERNEL_TRIAGE", "loss_ms": 1.6,
                 "title": "[NCU] k_lut: tex2D TMU 9-bit interpolation TLD4 TTU RT core BVH", "detail": "TMU vs RT core offload"},
                {"id": "F006", "tier": 4, "severity": "MEDIUM", "category": "NSYS_KERNEL", "loss_ms": 1.5,
                 "title": "[NSYS] e2e: Blackwell Decompression Engine cuMemBatchDecompressAsync NVENC OFA Green Context", "detail": "fixed-function offload"},
            ],
        }
        mf = self.td / "hetero_advise_manifest.json"
        mf.write_text(json.dumps(manifest), encoding="utf-8")
        out_adv = self.td / "hetero_advise_out.json"
        run_diag("advise", str(mf), "--backend", "cuda", "--out", str(out_adv))
        adv = json.loads(out_adv.read_text(encoding="utf-8"))
        by_fid = {row["id"]: [r["id"] for r in row.get("try_recipes", [])] for row in adv["recommendations"]}
        for i, want_id in enumerate(expected_ids, 1):
            self.assertIn(want_id, by_fid[f"F00{i}"], f"F00{i} missed {want_id}: {by_fid}")

    # 73. Consumer-GPU MMA co-issue pipe budgets & sub-5-bit/trellis/KV alternative-pipe unpack KB routing
    def test_73_consumer_mma_coissue_and_sub5bit_trellis_kv_alt_pipes_kb(self) -> None:
        expected_ids = [
            "consumer-gpu-mma-coissue-pipe-budgets-imma-bmma-hmma",
            "sub5bit-trellis-kv-alt-pipe-unpack-vabsdiff4-prmt-redux-lut",
        ]
        r_read = run_diag("recipes", "--read", *expected_ids)
        self.assertIn("BMMA.168256", r_read.stdout)
        self.assertIn("VABSDIFF4", r_read.stdout)
        self.assertIn("0x4B000000u", r_read.stdout)

        for q, want_id in (
            ("IMMA BMMA HMMA co-issue pipe budget SHFL 2.0 cliff MUFU consumer GPU", expected_ids[0]),
            ("sub-5-bit trellis VABSDIFF4 dp4a PRMT 0x4B000000 REDUX.MAX pair-LUT KV quant", expected_ids[1]),
        ):
            r_q = run_diag("recipes", "--search", q, "--top", "3", "--json")
            hits = [item["id"] for item in json.loads(r_q.stdout)["recipes"]]
            self.assertIn(want_id, hits, f"Query `{q}` missed `{want_id}` in top 3: {hits}")

        manifest = {
            "kind": "manifest",
            "verdict": "CONTINUE",
            "findings": [
                {"id": "F001", "tier": 4, "severity": "HIGH", "category": "NCU_KERNEL_TRIAGE", "loss_ms": 2.4,
                 "title": "[NCU] k_imma_sub5: IMMA BMMA SHFL 2.0 LSU cliff co-issue pipe budget", "detail": "8x SHFL per IMMA"},
                {"id": "F002", "tier": 4, "severity": "HIGH", "category": "NCU_KERNEL_TRIAGE", "loss_ms": 1.9,
                 "title": "[NCU] k_trellis: trellis error VABSDIFF4 PRMT 0x4B000000 pair-LUT KV quant", "detail": "I2F bottleneck"},
            ],
        }
        mf = self.td / "mma_coissue_manifest.json"
        mf.write_text(json.dumps(manifest), encoding="utf-8")
        out_adv = self.td / "mma_coissue_adv.json"
        run_diag("advise", str(mf), "--backend", "cuda", "--out", str(out_adv))
        adv = json.loads(out_adv.read_text(encoding="utf-8"))
        by_fid = {row["id"]: [r["id"] for r in row.get("try_recipes", [])] for row in adv["recommendations"]}
        self.assertIn(expected_ids[0], by_fid["F001"], by_fid)
        self.assertIn(expected_ids[1], by_fid["F002"], by_fid)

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
            "/tmp/k.cu(4): fatal error: torch/extension.h: No such file or directory\n"
            "  #include <torch/extension.h>\n"
            "                              ^\n"
            "\n"
            'Remark: The warnings can be suppressed with "-diag-suppress <warning-number>"\n'
            "\n"
            '1 error detected in the compilation of "/tmp/k.cu".\n'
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

    # 76. Unused SM/TMU/SIMD32 pipes + BMMA bit-plane crossover & Dual-CE DMA overlap KB routing
    def test_76_unused_pipes_simd32_bmma_crossover_and_dual_ce_kb(self) -> None:
        expected_ids = [
            "unused-sm-pipes-tmu-hfma2-dfma-popc-and-simd32-sass-reality",
            "bmma-bitplane-pq-crossover-and-dual-ce-dma-overlap",
        ]
        r_read = run_diag("recipes", "--read", *expected_ids)
        for needle in ("IDP.2A.LO.U16.U8", "TLD.SCR.LZ", "FLO.U32", "1,318.14 TOPS", "asyncEngineCount"):
            self.assertIn(needle, r_read.stdout)

        for q, want_id in (
            ("HFMA2 TMU tex1Dfetch char4 POPC CLZ MUFU collision IDP.2A BMSK bfe.s32 emulated", expected_ids[0]),
            ("bit-plane BMMA 168256 p*q crossover IMMA.S4 dual asyncEngineCount H2D D2H overlap", expected_ids[1]),
        ):
            r_q = run_diag("recipes", "--search", q, "--top", "3", "--json")
            hits = [item["id"] for item in json.loads(r_q.stdout)["recipes"]]
            self.assertIn(want_id, hits, f"Query `{q}` missed `{want_id}` in top 3: {hits}")

        manifest = {
            "kind": "manifest",
            "verdict": "CONTINUE",
            "findings": [
                {"id": "F001", "tier": 4, "severity": "HIGH", "category": "NCU_KERNEL_TRIAGE", "loss_ms": 2.0,
                 "title": "[NCU] k_unpack: bfe.s32 __vminu4 POPC MUFU.EX2 collision HFMA2 IMMA", "detail": "emulated SIMD32 and XU pipe stall"},
                {"id": "F002", "tier": 4, "severity": "HIGH", "category": "NSYS_KERNEL", "loss_ms": 3.5,
                 "title": "[NSYS] e2e: bit-plane BMMA crossover and dual copy engine H2D D2H overlap IMMA", "detail": "asyncEngineCount=2"},
            ],
        }
        mf = self.td / "unused_pipes_manifest.json"
        mf.write_text(json.dumps(manifest), encoding="utf-8")
        out_adv = self.td / "unused_pipes_adv.json"
        run_diag("advise", str(mf), "--backend", "cuda", "--out", str(out_adv))
        adv = json.loads(out_adv.read_text(encoding="utf-8"))
        by_fid = {row["id"]: [r["id"] for r in row.get("try_recipes", [])] for row in adv["recommendations"]}
        self.assertIn(expected_ids[0], by_fid["F001"], by_fid)
        self.assertIn(expected_ids[1], by_fid["F002"], by_fid)

    # 77. 4-shard alt-pipes silicon study KB cards: 2:4 sparse TC/FP8, REDUX/BAR.RED/BAR.ARV, UDP/SGXT/SFU64, CCTL.RML2/RED/PF/SER
    def test_77_alt_pipes_4shard_sparse_redux_udp_cache_kb(self) -> None:
        expected_ids = [
            "sparse-2to4-tc-fp8-kv-convert-and-bf16x2-simd-sm89-sm120",
            "redux-sum-bar-red-split-bar-arv-and-vote-match-collectives",
            "udp-upopc-uflo-mufu-avoidance-sgxt-lea-prmt-and-fp64-seed-sfu",
            "l2-discard-cctl-rml2-fire-and-forget-red-prefetch-and-evict-hints",
        ]
        r_read = run_diag("recipes", "--read", *expected_ids)
        for needle in ("IMMA.SP.168128.S4.S4", "BAR.RED.POPC.DEFER_BLOCKING", "LEA.HI.SX32", "CCTL.E.RML2", "MUFU.RCP64H", "ATOMS.POPC.INC.32"):
            self.assertIn(needle, r_read.stdout)

        for q, want_id in (
            ("2:4 sparse IMMA.SP QMMA.SP FP8 F2FP HMNMX2 HSETP2 sm_120a cvt.rs", expected_ids[0]),
            ("REDUX.SUM BAR.RED.POPC B2R.RESULT BAR.ARV ping-pong VOTE.ANY MATCH.ALL", expected_ids[1]),
            ("UDP UPOPC UFLO MUFU collision LEA.HI.SX32 bfe.s32 MUFU.RCP64H clock64 CS2R", expected_ids[2]),
            ("CCTL.E.RML2 discard.global.L2 RED.E.ADD ATOMG CCTL.E.PF2 LDG.E.EF SULD SER", expected_ids[3]),
        ):
            r_q = run_diag("recipes", "--search", q, "--top", "3", "--json")
            hits = [item["id"] for item in json.loads(r_q.stdout)["recipes"]]
            self.assertIn(want_id, hits, f"Query `{q}` missed `{want_id}` in top 3: {hits}")

        manifest = {
            "kind": "manifest",
            "verdict": "CONTINUE",
            "findings": [
                {"id": "F001", "tier": 4, "severity": "HIGH", "category": "NCU_KERNEL_TRIAGE", "loss_ms": 2.5,
                 "title": "[NCU] k_gemm: IMMA.SP 2:4 sparse QMMA.SP F2FP.SATFINITE.E4M3 HMNMX2", "detail": "sparse TC & FP8 KV"},
                {"id": "F002", "tier": 4, "severity": "HIGH", "category": "NCU_KERNEL_TRIAGE", "loss_ms": 2.2,
                 "title": "[NCU] k_red: REDUX.SUM BAR.RED.POPC BAR.ARV MATCH.ALL ATOMS.POPC.INC.32", "detail": "barrier & warp collective"},
                {"id": "F003", "tier": 4, "severity": "HIGH", "category": "NCU_KERNEL_TRIAGE", "loss_ms": 1.9,
                 "title": "[NCU] k_unp: UPOPC UFLO SGXT LEA.HI.SX32 MUFU.RCP64H CS2R SR_CLOCK", "detail": "UDP & sub-byte unpack"},
                {"id": "F004", "tier": 4, "severity": "HIGH", "category": "NCU_KERNEL_TRIAGE", "loss_ms": 1.7,
                 "title": "[NCU] k_kv: CCTL.E.RML2 discard.global.L2 RED.E.ADD CCTL.E.PF2 LDG.E.LU", "detail": "L2 discard & prefetch"},
            ],
        }
        mf = self.td / "alt_pipes_4shard_manifest.json"
        mf.write_text(json.dumps(manifest), encoding="utf-8")
        out_adv = self.td / "alt_pipes_4shard_adv.json"
        run_diag("advise", str(mf), "--backend", "cuda", "--out", str(out_adv))
        adv = json.loads(out_adv.read_text(encoding="utf-8"))
        by_fid = {row["id"]: [r["id"] for r in row.get("try_recipes", [])] for row in adv["recommendations"]}
        for i, want_id in enumerate(expected_ids, 1):
            self.assertIn(want_id, by_fid[f"F00{i}"], f"F00{i} missed {want_id}: {by_fid}")

    # 78. ptxas-matrix ELF callee classification: user __noinline__ vs compiler math slowpath & --allow-noinline anti-bypass
    def test_78_ptxas_matrix_elf_noinline_vs_math_slowpath_classification(self) -> None:
        if shutil.which("nvcc") and shutil.which("cuobjdump"):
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

        if shutil.which("nvcc") and shutil.which("cuobjdump") and _nvcc_supports_arch("sm_100a"):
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
        hi_ratios = {r: 0.0 for r in reasons}
        hi_ratios.update({"selected": 1.0, "mio_throttle": 3.0, "long_scoreboard": 10.0, "wait": 6.0})
        r1 = (
            ["1", "void k_high_mio(int*)", "(64, 1, 1)", "(256, 1, 1)", "8.9", "120.0"]
            + [str(hi_ratios[r]) for r in reasons]
            + ["0"] * (2 * len(pcs_reasons))
        )
        hi_warps_ratios = {r: 0.0 for r in reasons}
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

    # 80. audit --binary CFG-based SASS pointer-vs-arithmetic IMAD.WIDE/IMAD.X classification (0 false positives on 2D ptrs, 100% recall on int64/div3)
    @unittest.skipUnless(shutil.which("nvcc") and shutil.which("cuobjdump"), "Requires nvcc + cuobjdump")
    def test_80_audit_imad_wide_cfg_pointer_vs_arithmetic_classification(self) -> None:
        # 1) Pure 2D strided float2 pointer kernel (IMAD.WIDE + LEA/LEA.HI.X + loop pointer step) MUST pass with 0 IMAD_WIDE_HI warnings (exit 0)!
        cu_ptr = self.td / "imad_ptr_only_80.cu"
        cu_ptr.write_text(
            "#include <cuda_runtime.h>\n"
            "#include <stdint.h>\n"
            "__global__ void k_ptr_only_2d_strided(const float2* __restrict__ a, const float2* __restrict__ b, float2* __restrict__ out, int M, int N, int stride) {\n"
            "    int r = blockIdx.y * blockDim.y + threadIdx.y;\n"
            "    int c = blockIdx.x * blockDim.x + threadIdx.x;\n"
            "    if (r >= M || c >= N) return;\n"
            "    float2 acc = make_float2(0.f, 0.f);\n"
            "    for (int k = 0; k < 4; ++k) {\n"
            "        int64_t off = (int64_t)(r + k) * (int64_t)stride + c;\n"
            "        float2 va = a[off];\n"
            "        float2 vb = b[off];\n"
            "        acc.x += va.x + vb.x;\n"
            "        acc.y += va.y + vb.y;\n"
            "    }\n"
            "    out[(int64_t)r * (int64_t)stride + c] = acc;\n"
            "}\n"
            "int main() { return 0; }\n",
            encoding="utf-8",
        )
        exe_ptr = self.td / "imad_ptr_only_80"
        subprocess.check_call(["nvcc", "-O3", "-arch=sm_89", str(cu_ptr), "-o", str(exe_ptr)])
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
            "#include <cuda_runtime.h>\n"
            "#include <stdint.h>\n"
            "__global__ void k_arith_div_and_i64(const uint32_t* __restrict__ a, uint64_t* __restrict__ out, int n) {\n"
            "    int i = blockIdx.x * blockDim.x + threadIdx.x;\n"
            "    if (i >= n) return;\n"
            "    uint32_t v = a[i];\n"
            "    uint64_t acc = 0;\n"
            "    #pragma unroll\n"
            "    for (int k = 0; k < 6; ++k) {\n"
            "        uint32_t q = (v + k) / 3u + (v + k) / 7u;\n"
            "        acc += (uint64_t)q * (uint64_t)(v + k + 1u);\n"
            "    }\n"
            "    out[i] = acc;\n"
            "}\n"
            "int main() { return 0; }\n",
            encoding="utf-8",
        )
        exe_ar = self.td / "imad_arith_80"
        subprocess.check_call(["nvcc", "-O3", "-arch=sm_89", str(cu_ar), "-o", str(exe_ar)])
        out_ar = self.td / "audit_arith_80.json"
        r_ar = run_diag("audit", "--binary", str(exe_ar), "--out", str(out_ar), check=False)
        self.assertEqual(r_ar.returncode, 2, f"Real arithmetic IMAD.WIDE/HI MUST still return exit 2:\n{r_ar.stdout}\n{r_ar.stderr}")
        d_ar = json.loads(out_ar.read_text(encoding="utf-8"))
        self.assertGreaterEqual(d_ar["summary"]["imad_wide_hi_warning_count"], 1)
        row_ar = next(r for r in d_ar["sass_pipe_audit"] if "k_arith_div_and_i64" in r["symbol"])
        self.assertGreaterEqual(row_ar["imad_wide_hi_ops"], 12, row_ar)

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

    def test_82_tier1_sync_hygiene_and_guard_rules(self) -> None:
        """Tier 1 SYNC-01..07 guards in hygiene_tool.py and expanded async/grid sync trigger in agy_triage_guard.py."""
        from gpu_diag_lib import hygiene_tool  # noqa: PLC0415

        bad_cu = self.td / "sync_bad.cu"
        bad_cu.write_text(
            "__global__ void k_bad(volatile int* flag, uint64_t* mbar, int* out) {\n"
            "    int v = __shfl_xor(threadIdx.x, 1);\n"
            "    int w = __shfl_xor_sync(__activemask(), v, 2);\n"
            "    asm(\"bar.sync 0;\");\n"
            "    asm volatile(\"bar.sync 16, 48;\" ::: \"memory\");\n"
            "    asm volatile(\"bar.arrive 1, 32;\" ::: \"memory\");\n"
            "    asm volatile(\"bar.sync 1, 32;\" ::: \"memory\");\n"
            "    int p = 0;\n"
            "    asm volatile(\"mbarrier.try_wait.parity.shared::cta.b64 %0, [%1], 0;\" : \"=r\"(p) : \"r\"(0) : \"memory\");\n"
            "    while (*flag == 0) {}\n"
            "    this_grid().sync();\n"
            "    out[threadIdx.x] = w + p;\n"
            "}\n",
            encoding="utf-8",
        )
        rep_bad = hygiene_tool.run_hygiene([bad_cu], check_duplicates=False, check_dead_helpers=False)
        self.assertFalse(rep_bad["passed"])
        rules = {v["rule"] for v in rep_bad["violations"]}
        for expected_rule in (
            "SYNC-01_INLINE_PTX_NO_VOLATILE_OR_MEM_CLOBBER",
            "SYNC-02_LEGACY_UNSYNCED_WARP_OP",
            "SYNC-03_ACTIVEMASK_IN_COLLECTIVE",
            "SYNC-04_NAMED_BAR_ID_OUT_OF_RANGE",
            "SYNC-04_NAMED_BAR_COUNT_NOT_WARP_MULT",
            "SYNC-04_DOUBLE_ARRIVE_RISK",
            "SYNC-05_MBARRIER_TRY_WAIT_NO_LOOP",
            "SYNC-06_VOLATILE_FLAG_SPIN",
            "SYNC-07_GRID_SYNC_WITHOUT_COOP_CHECK",
        ):
            self.assertIn(expected_rule, rules, f"Missing expected sync rule {expected_rule}; got {sorted(rules)}")

        good_cu = self.td / "sync_good.cu"
        good_cu.write_text(
            "__global__ void k_good(int* flag, int* out) {\n"
            "    int v = __shfl_xor_sync(0xFFFFFFFFu, threadIdx.x, 1);\n"
            "    asm volatile(\"bar.sync 1, 64;\" ::: \"memory\");\n"
            "    asm volatile(\"bar.arrive 2, 64;\" ::: \"memory\");\n"
            "    asm volatile(\n"
            "        \"{\\n\"\n"
            "        \"  .reg .pred p;\\n\"\n"
            "        \"wait_loop:\\n\"\n"
            "        \"  mbarrier.try_wait.parity.shared::cta.b64 p, [%0], 0;\\n\"\n"
            "        \"  @!p bra wait_loop;\\n\"\n"
            "        \"}\\n\" :: \"r\"(0) : \"memory\");\n"
            "    cuda::atomic_ref<int, cuda::thread_scope_device> af(*flag);\n"
            "    while (af.load(cuda::memory_order_relaxed) == 0) {}\n"
            "    this_grid().sync();\n"
            "    out[threadIdx.x] = v;\n"
            "}\n"
            "void launch() { cudaLaunchCooperativeKernel((void*)k_good, 1, 64, nullptr, 0, 0); }\n",
            encoding="utf-8",
        )
        rep_good = hygiene_tool.run_hygiene([good_cu], check_duplicates=False, check_dead_helpers=False)
        self.assertTrue(rep_good["passed"], f"Clean sync file failed hygiene: {rep_good['violations']}")
        self.assertEqual(rep_good["summary"]["sync_hazards"], 0, rep_good["violations"])

        # Expanded agy_triage_guard.py trigger: async/fence file WITHOUT __shared__ still triggers sync guard
        import agy_triage_guard  # noqa: PLC0415

        async_only = self.td / "fence_only.cu"
        async_only.write_text("__global__ void k(int* a) { a[0] = 1; __threadfence(); }\n", encoding="utf-8")
        self.assertTrue(agy_triage_guard._file_has_shared_and_sync(str(async_only)))
        plain_only = self.td / "plain_only.cu"
        plain_only.write_text("__global__ void k(int* a) { a[threadIdx.x] = 1; }\n", encoding="utf-8")
        self.assertFalse(agy_triage_guard._file_has_shared_and_sync(str(plain_only)))

    def test_83_tier2_llvm_uniformity_sync_check(self) -> None:
        """Tier 2 `gpu_diag.py sync-check` (Clang LLVM SSA CFG) catches CTA divergence & early return with 0 FP on warp-uniform shfl and switch-unreachable loops."""
        if not shutil.which("clang"):
            self.skipTest("clang unavailable for LLVM SSA sync-check test")
        cu = self.td / "sync_unif_cases.cu"
        cu.write_text(
            "__global__ void k_ok(int* out, int n) {\n"
            "    __shared__ int sm[32];\n"
            "    int tid = threadIdx.x;\n"
            "    if (n > 0) {\n"
            "        sm[tid] = tid;\n"
            "        __syncthreads();\n"
            "        out[tid] = sm[tid ^ 1];\n"
            "    }\n"
            "}\n"
            "__global__ void k_div_branch(int* out, int n) {\n"
            "    __shared__ int sm[32];\n"
            "    int tid = threadIdx.x;\n"
            "    if (tid < n) {\n"
            "        sm[tid] = tid;\n"
            "        __syncthreads();\n"
            "        out[tid] = sm[tid ^ 1];\n"
            "    }\n"
            "}\n"
            "__global__ void k_early_ret(int* out, int n) {\n"
            "    __shared__ int sm[32];\n"
            "    int tid = threadIdx.x;\n"
            "    if (tid >= n) return;\n"
            "    sm[tid] = tid;\n"
            "    __syncthreads();\n"
            "    out[tid] = sm[tid ^ 1];\n"
            "}\n"
            "__global__ void k_warp_uniform_shfl_ok(int* out) {\n"
            "    int tid = threadIdx.x;\n"
            "    int v = tid;\n"
            "    if ((tid >> 5) == 0) {\n"
            "        v = __shfl_xor_sync(0xFFFFFFFFu, v, 1);\n"
            "    }\n"
            "    out[tid] = v;\n"
            "}\n"
            "__global__ void k_shfl_nonuniform_warn(int* out, int n) {\n"
            "    int tid = threadIdx.x;\n"
            "    int v = tid;\n"
            "    if (tid < n) {\n"
            "        v = __shfl_xor_sync(0xFFFFFFFFu, v, 1);\n"
            "    }\n"
            "    out[tid] = v;\n"
            "}\n"
            "__global__ void k_uniform_loop_with_div_if_ok(int* out, int n, int m) {\n"
            "    __shared__ int sm[32];\n"
            "    int tid = threadIdx.x;\n"
            "    for (int i = 0; i < n; ++i) {\n"
            "        if (tid < m) sm[tid] = i;\n"
            "        __syncthreads();\n"
            "        switch (tid & 1) {\n"
            "            case 0: sm[tid] += 1; break;\n"
            "            case 1: sm[tid] += 2; break;\n"
            "            default: __builtin_unreachable();\n"
            "        }\n"
            "        __syncthreads();\n"
            "        if (tid < m) out[tid] += sm[tid ^ 1];\n"
            "    }\n"
            "}\n",
            encoding="utf-8",
        )
        out_j = self.td / "diag_sync.json"
        r = run_diag("sync-check", str(cu), "--out", str(out_j), check=False)
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        d = json.loads(out_j.read_text(encoding="utf-8"))
        self.assertFalse(d["passed"])
        self.assertEqual(d["cta_barrier_divergence_count"], 2, d["findings"])
        by_fn = {f["function"].split("(")[0]: f for f in d["functions"]}
        self.assertEqual(by_fn["k_ok"]["cta_barrier_divergences"], 0)
        self.assertEqual(by_fn["k_uniform_loop_with_div_if_ok"]["cta_barrier_divergences"], 0)
        self.assertEqual(by_fn["k_div_branch"]["cta_barrier_divergences"], 1)
        self.assertEqual(by_fn["k_early_ret"]["cta_barrier_divergences"], 1)
        self.assertEqual(by_fn["k_warp_uniform_shfl_ok"]["cta_barrier_divergences"], 0)
        self.assertEqual(by_fn["k_warp_uniform_shfl_ok"]["warp_collective_warnings"], 0)
        self.assertEqual(by_fn["k_shfl_nonuniform_warn"]["warp_collective_warnings"], 1)

        # Clean kernels pass with exit 0; `--strict-warp` fails on k_shfl_nonuniform_warn
        r_ok = run_diag("sync-check", str(cu), "--kernel", "k_ok|k_warp_uniform_shfl_ok|k_uniform_loop_with_div_if_ok")
        self.assertEqual(r_ok.returncode, 0, r_ok.stdout + r_ok.stderr)
        r_sw = run_diag("sync-check", str(cu), "--kernel", "k_shfl_nonuniform_warn", "--strict-warp", check=False)
        self.assertEqual(r_sw.returncode, 1, r_sw.stdout + r_sw.stderr)
        r_show = run_diag("show", str(out_j), "--full")
        self.assertEqual(r_show.returncode, 0, r_show.stdout + r_show.stderr)
        self.assertIn("BARRIER_DIVERGENCE_CTA", r_show.stdout)

    def test_84_tier3_sass_sync_spin_loop_and_cp_async_wait(self) -> None:
        """Tier 3 SASS checks in ptxas_tool catch L1_WIPE_IN_SPIN_LOOP and CP_ASYNC_MISSING_WAIT with 0 FP on valid pipelines."""
        from gpu_diag_lib import ptxas_tool  # noqa: PLC0415

        sass = (
            "\tFunction : k_spin_l1_wipe\n"
            "\t/*0100*/ LDG.E.STRONG.GPU R2, [R4.64] ;\n"
            "\t/*0110*/ MEMBAR.ALL.GPU ;\n"
            "\t/*0120*/ CCTL.IVALL ;\n"
            "\t/*0130*/ ISETP.EQ.AND P0, PT, R2, RZ, PT ;\n"
            "\t/*0140*/ @P0 BRA 0x0100 ;\n"
            "\t/*0150*/ EXIT ;\n"
            "\tFunction : k_spin_relaxed_ok\n"
            "\t/*0100*/ LDG.E.CG R2, [R4.64] ;\n"
            "\t/*0110*/ ISETP.EQ.AND P0, PT, R2, RZ, PT ;\n"
            "\t/*0120*/ @P0 BRA 0x0100 ;\n"
            "\t/*0130*/ MEMBAR.ALL.GPU ;\n"
            "\t/*0140*/ CCTL.IVALL ;\n"
            "\t/*0150*/ EXIT ;\n"
            "\tFunction : k_cp_async_no_wait\n"
            "\t/*0100*/ LDGSTS.E.BYPASS.128 [R6], [R4.64] ;\n"
            "\t/*0110*/ BAR.SYNC 0x0 ;\n"
            "\t/*0120*/ LDS.128 R8, [R6] ;\n"
            "\t/*0130*/ EXIT ;\n"
            "\tFunction : k_cp_async_missing_depbar_le\n"
            "\t/*0100*/ LDGSTS.E.BYPASS.128 [R6], [R4.64] ;\n"
            "\t/*0110*/ LDGDEPBAR ;\n"
            "\t/*0120*/ BAR.SYNC 0x0 ;\n"
            "\t/*0130*/ LDSM.16.M88.4 R8, [R6] ;\n"
            "\t/*0140*/ EXIT ;\n"
            "\tFunction : k_cp_async_valid_and_named_bars\n"
            "\t/*0100*/ LDGSTS.E.BYPASS.128 [R6], [R4.64] ;\n"
            "\t/*0110*/ LDGDEPBAR ;\n"
            "\t/*0120*/ DEPBAR.LE SB0, 0x0 ;\n"
            "\t/*0130*/ BAR.SYNC 0x0 ;\n"
            "\t/*0140*/ LDSM.16.M88.4 R8, [R6] ;\n"
            "\t/*0150*/ BAR.ARV 0x1, 0x40 ;\n"
            "\t/*0160*/ BAR.SYNC 0x2, 0x40 ;\n"
            "\t/*0170*/ EXIT ;\n"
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

    def test_85_faial_exact_bc_ua_vector_smem_cidd_and_exit2(self) -> None:
        """Faial catches exact BC>0 and UA>=2x over-fetch via EXIT 2 (and exit 1 under --strict-cost),
        models pure 16B/8B uint4/uint2 SMEM at hardware quarter/half-warp width (0 false BC), avoids P13
        data-dependent LUT/--popc double-fail, and emits loop-carried mutable-state CIDD hint."""
        from gpu_diag_lib.docker_tool import docker_daemon_ready  # noqa: PLC0415
        if not docker_daemon_ready()[0]:
            self.skipTest("Docker daemon unavailable")

        # 1. Pure uint4 (16B) linear SMEM -> hardware quarter-warp (--warp-size 8) => BC=0, exit 0 even with --strict-cost!
        #    Real uint4 column conflict -> STILL caught at quarter-warp width (cost=14, exit 2 / --strict-cost exit 1)!
        cu_u4 = self.td / "k_u4_smem.cu"
        cu_u4.write_text(
            "#include <cuda_runtime.h>\n"
            "__global__ void k_u4_clean(const uint4* in, uint4* out) {\n"
            "    __shared__ uint4 sm[128];\n"
            "    int tid = threadIdx.x;\n"
            "    sm[tid] = in[tid];\n"
            "    __syncthreads();\n"
            "    out[tid] = sm[tid];\n"
            "}\n"
            "__global__ void k_u4_conflict(const uint4* in, uint4* out) {\n"
            "    __shared__ uint4 sm[32][8];\n"
            "    int tid = threadIdx.x;\n"
            "    sm[tid & 31][0] = in[tid];\n"
            "    __syncthreads();\n"
            "    out[tid] = sm[tid & 31][0];\n"
            "}\n",
            encoding="utf-8",
        )
        out_u4_ok = self.td / "u4_ok.json"
        r_u4_ok = run_diag(
            "faial", str(cu_u4), "--mode", "all", "-b", "128", "--kernel", "k_u4_clean", "--strict-cost",
            "--out", str(out_u4_ok), check=False,
        )
        self.assertEqual(r_u4_ok.returncode, 0, r_u4_ok.stdout + r_u4_ok.stderr)
        d_u4_ok = json.loads(out_u4_ok.read_text(encoding="utf-8"))
        self.assertEqual(d_u4_ok["cost"]["bc"]["max_numeric_cost"], 0, d_u4_ok["cost"]["bc"])
        self.assertEqual(d_u4_ok["cost"]["bc"]["kernels"][0].get("hardware_warp_size"), 8)

        r_u4_bad = run_diag(
            "faial", str(cu_u4), "--mode", "bc", "-b", "128", "--kernel", "k_u4_conflict", check=False,
        )
        self.assertEqual(r_u4_bad.returncode, 2, r_u4_bad.stdout + r_u4_bad.stderr)
        self.assertIn("FAIAL_COST_BC_NONZERO", r_u4_bad.stdout)

        # 2. 32x uncoalesced global access -> EXIT 2 [FAIAL_COST_WARNINGS] by default, EXIT 1 with --strict-cost,
        #    while coalesced uint4/int/uint16 stay EXIT 0.
        cu_ua = self.td / "k_ua_gate.cu"
        cu_ua.write_text(
            "#include <cuda_runtime.h>\n"
            "__global__ void k_coal(const int* in, int* out) { int t = threadIdx.x; out[t] = in[t]; }\n"
            "__global__ void k_strided32(const int* in, int* out) { int t = threadIdx.x; out[t * 32] = in[t * 32]; }\n",
            encoding="utf-8",
        )
        r_coal = run_diag("faial", str(cu_ua), "--mode", "ua", "-b", "32", "--kernel", "k_coal", "--strict-cost", check=False)
        self.assertEqual(r_coal.returncode, 0, r_coal.stdout + r_coal.stderr)

        out_ua = self.td / "ua_bad.json"
        r_ua2 = run_diag("faial", str(cu_ua), "--mode", "ua", "-b", "32", "--kernel", "k_strided32", "--out", str(out_ua), check=False)
        self.assertEqual(r_ua2.returncode, 2, r_ua2.stdout + r_ua2.stderr)
        self.assertIn("FAIAL_COST_UA_UNCOALESCED", r_ua2.stdout)
        self.assertIn("EXIT 2 [FAIAL_COST_WARNINGS]", r_ua2.stdout)
        d_ua = json.loads(out_ua.read_text(encoding="utf-8"))
        self.assertEqual(d_ua["cost"]["ua"]["verdict"], "WARN_UNCOALESCED")
        self.assertGreaterEqual(d_ua["cost"]["ua"]["uncoalesced_kernels"][0]["overfetch_ratio"], 7.5)

        r_ua_strict = run_diag("faial", str(cu_ua), "--mode", "ua", "-b", "32", "--kernel", "k_strided32", "--strict-cost", check=False)
        self.assertEqual(r_ua_strict.returncode, 1, r_ua_strict.stdout + r_ua_strict.stderr)

        # 3. Data-dependent LUT read (`unknown read: in`, approximate_index=1, placeholder 31) MUST NOT false-fail
        #    even under --strict-cost (downgraded to [NOTE] -> verify via ncu sass-conflicts).
        cu_lut = self.td / "k_lut_approx.cu"
        cu_lut.write_text(
            "#include <cuda_runtime.h>\n"
            "__global__ void k_lut(const int* in, int* out) {\n"
            "    __shared__ int lut[256];\n"
            "    int tid = threadIdx.x;\n"
            "    lut[tid] = in[tid];\n"
            "    lut[tid + 128] = in[tid + 128];\n"
            "    __syncthreads();\n"
            "    int w = in[tid] & 255;\n"
            "    out[tid] = lut[w ^ (tid & 15)];\n"
            "}\n",
            encoding="utf-8",
        )
        r_lut = run_diag("faial", str(cu_lut), "--mode", "all", "-b", "128", "--strict-cost", check=False)
        self.assertEqual(r_lut.returncode, 0, r_lut.stdout + r_lut.stderr)

        # 4. Loop-carried mutable ping-pong `cur = nxt` triggers loop-carried CIDD hint (not __ballot_sync hint).
        cu_mut = self.td / "k_mut_cur.cu"
        cu_mut.write_text(
            "#include <cuda_runtime.h>\n"
            "__global__ void k_mut(const int* in, int* out, int K) {\n"
            "    __shared__ int sm[2][128];\n"
            "    int tid = threadIdx.x;\n"
            "    int cur = 0;\n"
            "    sm[0][tid] = in[tid];\n"
            "    __syncthreads();\n"
            "    int acc = 0;\n"
            "    for (int kt = 0; kt < K; ++kt) {\n"
            "        int nxt = cur ^ 1;\n"
            "        if (kt + 1 < K) sm[nxt][tid] = in[(kt + 1) * 128 + tid];\n"
            "        acc += sm[cur][(tid + 1) & 127];\n"
            "        __syncthreads();\n"
            "        cur = nxt;\n"
            "    }\n"
            "    out[tid] = acc;\n"
            "}\n",
            encoding="utf-8",
        )
        r_mut = run_diag("faial", str(cu_mut), "--mode", "drf", "-b", "128", check=False)
        self.assertEqual(r_mut.returncode, 1, r_mut.stdout + r_mut.stderr)
        self.assertIn("loop-carried mutable state", r_mut.stdout)
        self.assertIn("step & 1", r_mut.stdout)

    def test_86_faial_launch_bounds_auto_clamp_and_mixed_reverify(self) -> None:
        """Faial reads __launch_bounds__(N) from source to avoid impossible tid>=N ghost races while still catching real races at -b N."""
        from gpu_diag_lib.docker_tool import docker_daemon_ready  # noqa: PLC0415
        if not docker_daemon_ready()[0]:
            self.skipTest("Docker daemon unavailable")

        # Mixed-launch-bounds file: k_warp32 has __launch_bounds__(32) and indexes by `tid & 31`
        # (ghost race t1=32 vs t2=0 if run at -b 128, but 100% DRF at -b 32); k_cta128 runs at 128.
        cu_mix = self.td / "k_mixed_lb.cu"
        cu_mix.write_text(
            "#include <cuda_runtime.h>\n"
            "namespace ns_lb {\n"
            "__global__ __launch_bounds__(32) void k_warp32_ok(const int* in, int* out) {\n"
            "    int lane = threadIdx.x & 31;\n"
            "    out[lane] = in[lane];\n"
            "}\n"
            "}\n"
            "__global__ __launch_bounds__(128) void k_cta128_ok(const int* in, int* out) {\n"
            "    __shared__ int sm[128];\n"
            "    int tid = threadIdx.x;\n"
            "    sm[tid] = in[tid];\n"
            "    __syncthreads();\n"
            "    out[tid] = sm[tid];\n"
            "}\n",
            encoding="utf-8",
        )
        # 1) Single-kernel isolation with -b 128 auto-clamps to -b 32
        out_single = self.td / "lb_single.json"
        r_single = run_diag(
            "faial", str(cu_mix), "--mode", "all", "-b", "128", "--kernel", "k_warp32_ok", "--out", str(out_single), check=False,
        )
        self.assertEqual(r_single.returncode, 0, r_single.stdout + r_single.stderr)
        d_single = json.loads(out_single.read_text(encoding="utf-8"))
        self.assertTrue(any("Launch-bounds clamp" in n and "32" in n for n in d_single["notes"]), d_single["notes"])

        # 2) Full mixed-launch-bounds file with -b 128 re-verifies k_warp32_ok at -b 32 and PASSES
        out_mix = self.td / "lb_mix.json"
        r_mix = run_diag("faial", str(cu_mix), "--mode", "drf", "-b", "128", "--out", str(out_mix), check=False)
        self.assertEqual(r_mix.returncode, 0, r_mix.stdout + r_mix.stderr)
        d_mix = json.loads(out_mix.read_text(encoding="utf-8"))
        self.assertTrue(any("Launch-bounds re-verify" in n and "k_warp32_ok" in n for n in d_mix["notes"]), d_mix["notes"])

        # 3) A REAL race inside a __launch_bounds__(32) kernel MUST STILL FAIL CLOSED at -b 128!
        cu_real = self.td / "k_lb32_real_race.cu"
        cu_real.write_text(
            "#include <cuda_runtime.h>\n"
            "__global__ __launch_bounds__(32) void k_warp32_racy(const int* in, int* out) {\n"
            "    int lane = threadIdx.x & 15;\n"
            "    out[lane] = in[threadIdx.x];\n"
            "}\n",
            encoding="utf-8",
        )
        r_real = run_diag("faial", str(cu_real), "--mode", "drf", "-b", "128", check=False)
        self.assertEqual(r_real.returncode, 1, f"Real race inside __launch_bounds__(32) MUST fail closed!\n{r_real.stdout}")
        self.assertIn("FAIAL_DRF_RACE", r_real.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)

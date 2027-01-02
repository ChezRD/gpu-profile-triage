"""Live RTX 4060 Ti parity, streaming multi-slab, quality-gate, preset, and sanitizer tests for `skel_requant_stats.cuh`."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from gpu_diag_lib.codegen_requant_stats import (  # noqa: E402
    CG_HOLDOUT_AUTO_DAMP_ON_RANK_DEF,
    CG_REQUANT_ROUTED_EXPERT,
    compute_requant_stats_fp64,
    evaluate_requant_quality_gate,
    finalize_requant_stats_host,
    render_requant_stats_cu,
    select_ldlq_preset,
)
from gpu_diag_lib.cuda_caps import probe_live_cuda_device  # noqa: E402
from gpu_diag_lib.ptxas_tool import nvcc_arch_flags  # noqa: E402

_DRIVER_SRC = r"""
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include "__SKEL_PATH__"

#define CK(x) do { cudaError_t _e = (x); if (_e != cudaSuccess) { fprintf(stderr, "CUDA %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); return 2; } } while (0)

extern "C" __global__ __launch_bounds__(128) void k_pass1(
    const float* ref_slab, float* row_amax, gpu_triage_cg::RequantPass1Stats* out_stats,
    int row_offset, int slab_rows, int k_cols
) {
    gpu_triage_cg::requant_stats_pass1_amax_impl<128>(ref_slab, row_amax, out_stats, row_offset, slab_rows, k_cols);
}

extern "C" __global__ __launch_bounds__(128) void k_eval(
    const float* ref_slab, const float* quant_slab, const float* imatrix_diag,
    const float* row_tr, gpu_triage_cg::RequantStatsAccum* accum,
    float* tail_buf, unsigned int tail_cap, float tail_thresh,
    int row_offset, int slab_rows, int k_cols
) {
    gpu_triage_cg::requant_stats_eval_slab_impl<128>(
        ref_slab, quant_slab, imatrix_diag, row_tr, accum, tail_buf, tail_cap, tail_thresh,
        row_offset, slab_rows, k_cols
    );
}

static uint64_t sm64(uint64_t& s) {
    s += 0x9E3779B97F4A7C15ULL;
    uint64_t z = s;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static float rf(uint64_t& s, float scale) {
    return (static_cast<float>(sm64(s) & 0xFFFFFFu) / static_cast<float>(0x800000u) - 1.0f) * scale;
}

static int run_case(int n_rows, int k_cols, int n_slabs, int plant_outlier, int dump_json) {
    uint64_t rng = 0x123456789ABCDEF0ULL;
    size_t total = static_cast<size_t>(n_rows) * static_cast<size_t>(k_cols);
    std::vector<float> h_ref(total), h_q(total), h_diag(k_cols), h_tr(n_rows);
    for (int c = 0; c < k_cols; ++c) h_diag[c] = 0.25f + 0.05f * static_cast<float>(c % 17);
    for (int r = 0; r < n_rows; ++r) h_tr[r] = 0.12f + 0.02f * static_cast<float>(r % 5);
    float noise_scale = (plant_outlier == 0) ? 0.18f : 0.015f;
    for (size_t i = 0; i < total; ++i) {
        float rv = rf(rng, 1.5f);
        float noise = rf(rng, noise_scale);
        h_ref[i] = rv;
        h_q[i] = rv - noise;
    }
    if (plant_outlier == 1) {
        int out_r = n_rows / 2;
        int out_c0 = (k_cols > 32) ? 16 : 0;
        int out_n = (k_cols >= out_c0 + 16) ? 16 : k_cols - out_c0;
        for (int j = 0; j < out_n; ++j) {
            size_t idx = static_cast<size_t>(out_r) * static_cast<size_t>(k_cols) + static_cast<size_t>(out_c0 + j);
            h_q[idx] = h_ref[idx] - (h_tr[out_r] * 1.95f);
        }
    }

    float *d_ref = nullptr, *d_q = nullptr, *d_diag = nullptr, *d_tr = nullptr, *d_ramax = nullptr, *d_tail = nullptr;
    gpu_triage_cg::RequantPass1Stats* d_p1 = nullptr;
    gpu_triage_cg::RequantStatsAccum* d_acc = nullptr;
    CK(cudaMalloc(&d_ref, total * sizeof(float)));
    CK(cudaMalloc(&d_q, total * sizeof(float)));
    CK(cudaMalloc(&d_diag, static_cast<size_t>(k_cols) * sizeof(float)));
    CK(cudaMalloc(&d_tr, static_cast<size_t>(n_rows) * sizeof(float)));
    CK(cudaMalloc(&d_ramax, static_cast<size_t>(n_rows) * sizeof(float)));
    size_t tail_cap = ((total + 3u) / 4u) * 4u;
    CK(cudaMalloc(&d_tail, tail_cap * sizeof(float)));
    CK(cudaMalloc(&d_p1, sizeof(gpu_triage_cg::RequantPass1Stats)));
    CK(cudaMalloc(&d_acc, sizeof(gpu_triage_cg::RequantStatsAccum)));
    CK(cudaMemcpy(d_diag, h_diag.data(), static_cast<size_t>(k_cols) * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_tr, h_tr.data(), static_cast<size_t>(n_rows) * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemset(d_p1, 0, sizeof(gpu_triage_cg::RequantPass1Stats)));
    CK(cudaMemset(d_acc, 0, sizeof(gpu_triage_cg::RequantStatsAccum)));
    CK(cudaMemset(d_tail, 0, tail_cap * sizeof(float)));

    int base_s = n_rows / n_slabs;
    int rem_s = n_rows % n_slabs;
    int roff = 0;
    for (int s = 0; s < n_slabs; ++s) {
        int sr = base_s + (s < rem_s ? 1 : 0);
        if (sr <= 0) continue;
        size_t off_e = static_cast<size_t>(roff) * static_cast<size_t>(k_cols);
        size_t cnt_e = static_cast<size_t>(sr) * static_cast<size_t>(k_cols);
        CK(cudaMemcpy(d_ref, h_ref.data() + off_e, cnt_e * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_q, h_q.data() + off_e, cnt_e * sizeof(float), cudaMemcpyHostToDevice));
        k_pass1<<<sr, 128>>>(d_ref, d_ramax, d_p1, roff, sr, k_cols);
        CK(cudaGetLastError());
        k_eval<<<sr, 128>>>(d_ref, d_q, d_diag, d_tr, d_acc, d_tail, static_cast<unsigned int>(tail_cap), 0.0f, roff, sr, k_cols);
        CK(cudaGetLastError());
        roff += sr;
    }
    CK(cudaDeviceSynchronize());

    gpu_triage_cg::RequantPass1Stats h_p1{};
    gpu_triage_cg::RequantStatsAccum h_acc{};
    std::vector<float> h_ramax(n_rows), h_tail(total);
    CK(cudaMemcpy(&h_p1, d_p1, sizeof(h_p1), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(&h_acc, d_acc, sizeof(h_acc), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_ramax.data(), d_ramax, static_cast<size_t>(n_rows) * sizeof(float), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_tail.data(), d_tail, total * sizeof(float), cudaMemcpyDeviceToHost));

    if (dump_json) {
        float gmax = 0.0f, mmax = 0.0f;
        std::memcpy(&gmax, &h_p1.global_amax_bits, sizeof(float));
        std::memcpy(&mmax, &h_acc.max_abs_err_bits, sizeof(float));
        printf("{\"n_rows\":%d,\"k_cols\":%d,\"global_amax\":%.9g,\"total_blocks\":%llu,\"four_over_six_wins\":%llu,",
               n_rows, k_cols, gmax, (unsigned long long)h_p1.total_blocks, (unsigned long long)h_p1.four_over_six_wins);
        printf("\"sum_sq_ref\":%.17g,\"sum_sq_q\":%.17g,\"sum_dot\":%.17g,\"sum_sq_err\":%.17g,\"hessian_err\":%.17g,",
               h_acc.sum_sq_ref, h_acc.sum_sq_q, h_acc.sum_dot, h_acc.sum_sq_err, h_acc.hessian_err);
        printf("\"sum_dot_half_cross\":%.17g,\"sum_sq_ref_lo\":%.17g,\"sum_sq_ref_hi\":%.17g,",
               h_acc.sum_dot_half_cross, h_acc.sum_sq_ref_lo, h_acc.sum_sq_ref_hi);
        printf("\"sum_d1\":%.17g,\"sum_d2\":%.17g,\"sum_d3\":%.17g,\"sum_d4\":%.17g,",
               h_acc.sum_d1, h_acc.sum_d2, h_acc.sum_d3, h_acc.sum_d4);
        printf("\"total_elems\":%llu,\"count_broken_gt1\":%llu,\"tail_overflow\":%llu,\"max_abs_err\":%.9g,",
               (unsigned long long)h_acc.total_elems, (unsigned long long)h_acc.count_broken_gt1,
               (unsigned long long)h_acc.tail_overflow, mmax);
        printf("\"row_amax\":[");
        for (int r = 0; r < n_rows; ++r) printf("%s%.9g", r ? "," : "", h_ramax[r]);
        printf("],\"hist_bins\":[");
        for (int b = 0; b < gpu_triage_cg::REQUANT_STATS_HIST_BINS; ++b) printf("%s%u", b ? "," : "", h_acc.hist_bins[b]);
        printf("],\"tail_ratios\":[");
        for (size_t i = 0; i < total; ++i) printf("%s%.9g", i ? "," : "", h_tail[i]);
        printf("]}\n");
    }
    CK(cudaFree(d_ref)); CK(cudaFree(d_q)); CK(cudaFree(d_diag)); CK(cudaFree(d_tr));
    CK(cudaFree(d_ramax)); CK(cudaFree(d_tail)); CK(cudaFree(d_p1)); CK(cudaFree(d_acc));
    return 0;
}

int main(int argc, char** argv) {
    if (argc < 2 || strcmp(argv[1], "sanitize") == 0) {
        int rc = 0;
        rc |= run_case(1, 128, 1, 0, 0);
        rc |= run_case(16, 256, 2, 1, 0);
        rc |= run_case(33, 259, 4, 0, 0);
        return rc;
    }
    int n_rows = atoi(argv[1]);
    int k_cols = atoi(argv[2]);
    int n_slabs = atoi(argv[3]);
    int plant = atoi(argv[4]);
    return run_case(n_rows, k_cols, n_slabs, plant, 1);
}
"""


def _gen_inputs(n_rows: int, k_cols: int, plant_outlier: bool) -> tuple[list[list[float]], list[list[float]], list[float], list[float]]:
    def sm64(s: int) -> tuple[int, int]:
        s = (s + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        z = s
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        return s, (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF

    rng = 0x123456789ABCDEF0
    diag = [0.25 + 0.05 * float(c % 17) for c in range(k_cols)]
    tr = [0.12 + 0.02 * float(r % 5) for r in range(n_rows)]
    ref_rows: list[list[float]] = []
    q_rows: list[list[float]] = []
    scale_n = 0.015 if plant_outlier else 0.18
    for _ in range(n_rows):
        rr: list[float] = []
        qr: list[float] = []
        for _ in range(k_cols):
            rng, v1 = sm64(rng)
            rng, v2 = sm64(rng)
            rv = ((v1 & 0xFFFFFF) / float(0x800000) - 1.0) * 1.5
            nv = ((v2 & 0xFFFFFF) / float(0x800000) - 1.0) * scale_n
            rr.append(rv)
            qr.append(rv - nv)
        ref_rows.append(rr)
        q_rows.append(qr)
    if plant_outlier:
        out_r = n_rows // 2
        out_c0 = 16 if k_cols > 32 else 0
        out_n = 16 if k_cols >= out_c0 + 16 else k_cols - out_c0
        for j in range(out_n):
            q_rows[out_r][out_c0 + j] = ref_rows[out_r][out_c0 + j] - tr[out_r] * 1.95
    return ref_rows, q_rows, diag, tr


def _rel_err(got: float, exp: float) -> float:
    return abs(got - exp) / max(1.0e-12, abs(exp))


class TestRequantStatsSlabParity(unittest.TestCase):
    _tmp: tempfile.TemporaryDirectory[str] | None = None
    _exe: Path | None = None

    @classmethod
    def tearDownClass(cls) -> None:
        if cls._tmp is not None:
            cls._tmp.cleanup()
            cls._tmp = None
        cls._exe = None

    @classmethod
    def _ensure_driver(cls) -> Path:
        if cls._exe is not None:
            return cls._exe
        dev = probe_live_cuda_device()
        nvcc = shutil.which("nvcc")
        if dev is None or int(dev.get("sm_num") or 0) < 89 or not nvcc:
            raise unittest.SkipTest("requires live sm_89+ GPU and nvcc")
        cls._tmp = tempfile.TemporaryDirectory(prefix="cg_r81c_drv_")
        skel = (ROOT / "templates" / "backends" / "cuda" / "skel_requant_stats.cuh").resolve().as_posix()
        src_p = Path(cls._tmp.name) / "drv.cu"
        exe_p = Path(cls._tmp.name) / "drv"
        src_p.write_text("#include <cstring>\n" + _DRIVER_SRC.replace("__SKEL_PATH__", skel), encoding="utf-8")
        r = subprocess.run(
            [nvcc, "-O3", "-std=c++20", *nvcc_arch_flags("sm_89"), str(src_p), "-o", str(exe_p)],
            text=True, capture_output=True, check=False, timeout=120,
        )
        if r.returncode != 0:
            raise AssertionError(f"nvcc driver build failed:\n{r.stderr}")
        cls._exe = exe_p
        return exe_p

    def _run_gpu_case(self, n_rows: int, k_cols: int, n_slabs: int, plant_outlier: int) -> dict[str, Any]:
        exe = self._ensure_driver()
        r = subprocess.run(
            [str(exe), str(n_rows), str(k_cols), str(n_slabs), str(plant_outlier)],
            text=True, capture_output=True, check=False, timeout=60,
        )
        self.assertEqual(r.returncode, 0, f"driver failed:\n{r.stderr}")
        return json.loads(r.stdout.strip())

    def test_gpu_vs_cpu_fp64_parity_and_multislab_streaming(self) -> None:
        raw_1 = self._run_gpu_case(32, 256, 1, 0)
        raw_4 = self._run_gpu_case(32, 256, 4, 0)
        ref_rows, q_rows, diag, tr = _gen_inputs(32, 256, plant_outlier=False)
        cpu = compute_requant_stats_fp64(ref_rows, q_rows, imatrix_diag=diag, row_tr=tr, tail_thresh=0.0)

        gpu_1 = finalize_requant_stats_host(raw_1, tail_ratios=[v for v in raw_1["tail_ratios"] if v >= 0.0])
        gpu_4 = finalize_requant_stats_host(raw_4, tail_ratios=[v for v in raw_4["tail_ratios"] if v >= 0.0])

        self.assertTrue(gpu_1["tail_exact"])
        self.assertTrue(gpu_4["tail_exact"])
        exp_gmax = max(abs(x) for row in ref_rows for x in row)
        self.assertLess(_rel_err(float(raw_1["global_amax"]), exp_gmax), 1.0e-6)
        self.assertEqual(int(raw_1["total_blocks"]), 32 * (256 // 16))
        self.assertGreater(int(raw_1["four_over_six_wins"]), 0)
        for r_idx, rr in enumerate(ref_rows):
            self.assertLess(_rel_err(float(raw_1["row_amax"][r_idx]), max(abs(x) for x in rr)), 1.0e-6)

        metrics = ("mse", "sqnr_db", "cos_sim", "cos_noise_floor", "hessian_err", "max_abs_err", "frac_broken_gt1", "saddle_j", "tail_p999_ratio")
        for m in metrics:
            self.assertLess(_rel_err(float(gpu_1[m]), float(cpu[m])), 1.0e-5, f"GPU vs CPU FP64 mismatch on {m}: {gpu_1[m]} vs {cpu[m]}")
            self.assertLess(_rel_err(float(gpu_4[m]), float(gpu_1[m])), 1.0e-6, f"1-slab vs 4-slab mismatch on {m}: {gpu_4[m]} vs {gpu_1[m]}")

    def test_planted_outlier_tail_p999_frac_broken_and_quality_gate(self) -> None:
        raw_clean = self._run_gpu_case(32, 256, 2, 2)
        raw_out = self._run_gpu_case(32, 256, 2, 1)
        clean = finalize_requant_stats_host(raw_clean, tail_ratios=[v for v in raw_clean["tail_ratios"] if v >= 0.0])
        outlier = finalize_requant_stats_host(raw_out, tail_ratios=[v for v in raw_out["tail_ratios"] if v >= 0.0])

        self.assertGreater(outlier["frac_broken_gt1"], 1.0e-3)
        self.assertGreater(outlier["tail_p999_ratio"], 1.5)
        self.assertGreater(outlier["max_abs_err"], 0.2)
        self.assertGreater(outlier["saddle_j"], clean["saddle_j"] + 1.0)

        desc_gate = {
            "max_tail_p999": 1.0,
            "max_frac_broken": 1.0e-4,
            "max_saddle_j": 1.0,
            "escalate_codec_id": 20,
        }
        gate_clean = evaluate_requant_quality_gate(clean, desc_gate)
        self.assertTrue(gate_clean["passed"], f"clean matrix unexpectedly failed gate: {gate_clean['failed_reasons']}")

        gate_out = evaluate_requant_quality_gate(outlier, desc_gate)
        self.assertFalse(gate_out["passed"])
        self.assertTrue(gate_out["should_escalate"])
        self.assertEqual(gate_out["escalate_codec_id"], 20)
        reasons_joined = " | ".join(gate_out["failed_reasons"])
        for metric_name in ("tail_p999_ratio", "frac_broken_gt1", "saddle_j"):
            self.assertIn(metric_name, reasons_joined, f"missing {metric_name} in failed_reasons: {reasons_joined}")

        # Verify floor margin check fails closed when cos_sim <= cos_noise_floor + margin.
        margin_gate = evaluate_requant_quality_gate(
            {"mse": 0.0, "sqnr_db": 40.0, "cos_sim": 0.80, "cos_noise_floor": 0.78, "tail_p999_ratio": 0.2, "frac_broken_gt1": 0.0, "saddle_j": 0.0},
            {"min_cos_margin": 0.05, "escalate_codec_id": 20},
        )
        self.assertFalse(margin_gate["passed"])

    def test_hist_fallback_matches_exact_p999_within_one_bin(self) -> None:
        raw_out = self._run_gpu_case(32, 256, 2, 1)
        exact_stats = finalize_requant_stats_host(raw_out, tail_ratios=[v for v in raw_out["tail_ratios"] if v >= 0.0])
        self.assertTrue(exact_stats["tail_exact"])

        # Case 1: tail_ratios omitted -> histogram fallback path.
        hist_none = finalize_requant_stats_host(raw_out, tail_ratios=None)
        self.assertFalse(hist_none["tail_exact"])
        self.assertLess(_rel_err(float(hist_none["tail_p999_ratio"]), float(exact_stats["tail_p999_ratio"])), 0.06)

        # Case 2: tail_overflow > 0 -> histogram fallback path even when tail_ratios buffer is supplied.
        raw_ovf = dict(raw_out)
        raw_ovf["tail_overflow"] = 1
        hist_ovf = finalize_requant_stats_host(raw_ovf, tail_ratios=[v for v in raw_out["tail_ratios"] if v >= 0.0])
        self.assertFalse(hist_ovf["tail_exact"])
        self.assertLess(_rel_err(float(hist_ovf["tail_p999_ratio"]), float(exact_stats["tail_p999_ratio"])), 0.06)

    def test_select_ldlq_preset_spec_rules(self) -> None:
        p_t3 = select_ldlq_preset("T3", cal_tokens=3072, k_cols=4096)
        self.assertEqual((p_t3["alpha"], p_t3["beta"], p_t3["damp"]), (0.25, 0.20, 0.05))

        p_t5_full = select_ldlq_preset("T5", cal_tokens=4096, k_cols=4096)
        self.assertEqual((p_t5_full["alpha"], p_t5_full["beta"], p_t5_full["damp"]), (0.0, 0.0, 0.05))

        p_t6_def = select_ldlq_preset("T6", cal_tokens=3072, k_cols=9728)
        self.assertEqual((p_t6_def["alpha"], p_t6_def["beta"], p_t6_def["damp"]), (0.25, 0.20, 0.05))

        p_routed = select_ldlq_preset("T3", cal_tokens=3072, k_cols=9728, flags=CG_REQUANT_ROUTED_EXPERT)
        self.assertEqual(p_routed["alpha"], 0.0)
        self.assertEqual(p_routed["beta"], 0.20)

        p_2b_def = select_ldlq_preset(
            "T5", cal_tokens=1024, k_cols=4096,
            holdout_flags=CG_HOLDOUT_AUTO_DAMP_ON_RANK_DEF,
            is_scalar_2bit=True,
        )
        self.assertGreater(p_2b_def["damp"], 0.05)
        self.assertEqual(p_2b_def["route_hint"], "fitq2")

    def test_static_gates_ptxas_faial_hygiene_and_four_tool_sanitize(self) -> None:
        exe = self._ensure_driver()
        with tempfile.TemporaryDirectory(prefix="cg_r81c_stat_") as td:
            for mode in ("pass1", "eval"):
                cu = Path(td) / f"stats_{mode}.cu"
                cu.write_text(render_requant_stats_cu(block_threads=128, pass_mode=mode), encoding="utf-8")
                hyg = subprocess.run([sys.executable, str(SCRIPTS / "gpu_diag.py"), "hygiene", str(cu), "--strict"], text=True, capture_output=True, check=False)
                self.assertEqual(hyg.returncode, 0, f"hygiene failed ({mode}):\n{hyg.stdout}\n{hyg.stderr}")
                ptx = subprocess.run([sys.executable, str(SCRIPTS / "gpu_diag.py"), "ptxas-matrix", str(cu), "--archs", "sm_89", "--max-regs", "64"], text=True, capture_output=True, check=False)
                self.assertEqual(ptx.returncode, 0, f"ptxas failed ({mode}):\n{ptx.stdout}\n{ptx.stderr}")
                fai = subprocess.run([sys.executable, str(SCRIPTS / "gpu_diag.py"), "faial", str(cu), "--mode", "all", "--strict-cost"], text=True, capture_output=True, check=False)
                self.assertEqual(fai.returncode, 0, f"faial failed ({mode}):\n{fai.stdout}\n{fai.stderr}")
        san = subprocess.run([sys.executable, str(SCRIPTS / "gpu_diag.py"), "sanitize", "--", str(exe), "sanitize"], text=True, capture_output=True, check=False, timeout=120)
        self.assertEqual(san.returncode, 0, f"4x compute-sanitizer failed:\n{san.stdout}\n{san.stderr}")


if __name__ == "__main__":
    unittest.main()

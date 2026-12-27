"""Domain test module: AuditSassTests."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import unittest

from tests.helpers import (
    DIAG,
    GpuDiagTestCase,
    run_diag,
)


class AuditSassTests(GpuDiagTestCase):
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

        # Negative counterpart: event-based host code without sleep/usleep polling -> 0 hits
        clean_src = self.td / "host_clean.cu"
        clean_src.write_text(
            "void wait_gpu_event(cudaEvent_t ev) { cudaEventSynchronize(ev); }\n",
            encoding="utf-8",
        )
        au_clean_j = self.td / "au_clean.json"
        run_diag("audit", "--src-dir", str(clean_src), "--out", str(au_clean_j))
        au_clean = json.loads(au_clean_j.read_text(encoding="utf-8"))
        self.assertEqual(au_clean["summary"]["host_polling_count"], 0)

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

    @unittest.skipUnless(shutil.which("nvcc") and shutil.which("cuobjdump"), "Requires nvcc + cuobjdump")
    def test_34_sfu_magic_math_ozaki2_audit_and_sass_verify(self) -> None:
        sys.path.insert(0, str(DIAG.parent))
        import importlib.util
        spec = importlib.util.spec_from_file_location("gpu_diag_mod34", str(DIAG))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        from gpu_diag_lib.kb_routing import recommend_for_finding

        recipes = mod.load_recipe_index()
        self.assertTrue(recipes)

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

        # --- (3) SMEM bank-conflict check delegated to patched Faial (zero-regex; regex scanner retired after sm_89 NCU falsification) ---
        bc_bad = self.td / "smem_bc_bad.cu"
        bc_bad.write_text(
            "#include <cuda_runtime.h>\n"
            "#include <stdint.h>\n"
            "__global__ void k_bc_bad(const int* in, int* out) {\n"
            "    __shared__ int32_t sm_tile[32][32];\n"
            "    int tid = threadIdx.x;\n"
            "    sm_tile[tid][0] = in[tid];\n"
            "    __syncthreads();\n"
            "    out[tid] = sm_tile[tid][0];\n"
            "}\n",
            encoding="utf-8",
        )
        bc_ok = self.td / "smem_bc_ok.cu"
        bc_ok.write_text(
            "#include <cuda_runtime.h>\n"
            "#include <stdint.h>\n"
            "__global__ void k_bc_ok(const int* in, int* out) {\n"
            "    __shared__ int32_t sm_pad4[32][33];\n"
            "    int tid = threadIdx.x;\n"
            "    sm_pad4[tid][0] = in[tid];\n"
            "    __syncthreads();\n"
            "    out[tid] = sm_pad4[tid][0];\n"
            "}\n",
            encoding="utf-8",
        )
        # Also verify AST edge-case fixes: constexpr float* (mutable pointee), sizeof(char[64]),
        # struct-returning fn params, u8R raw string, local tmp bitcast + *p = + & 0xFFFFFFFFu bypasses.
        edge_cu = self.td / "ast_edges.cu"
        edge_cu.write_text(
            "struct Pair { int a; };\n"
            "struct Pair make_pair(float* d_out_val) { d_out_val[0] = 1.0f; return {1}; }\n"
            "__global__ void k_edges(uint32_t* p, float x, int* out_bits) {\n"
            "    constexpr float* d_cexpr = nullptr;\n"
            "    __shared__ float s_sz[sizeof(char[64])];\n"
            "    const char* s = u8R\"(a \" float* d_fake b)\";\n"
            "    uint32_t tmp = __float_as_uint(x);\n"
            "    p[threadIdx.x] = tmp;\n"
            "    *p = __float_as_uint(x);\n"
            "    p[1] = __float_as_uint(x) & 0xFFFFFFFFu;\n"
            "    out_bits[0] = (int)s_sz[0] + (s[0] != 0) + (d_cexpr != nullptr);\n"
            "}\n"
            "void l_e(uint32_t* p, int* b) { k_edges<<<1, 32>>>(p, 1.0f, b); }\n",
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

    @unittest.skipUnless(shutil.which("nvcc") and shutil.which("cuobjdump"), "Requires nvcc + cuobjdump")
    def test_97_audit_tanh_only_and_smem_byte_wide_ok_annotation(self) -> None:
        """1) Pure `MUFU.TANH`-only (0 EX2/RCP/RSQ/LG2/TRIG, 0 scalar F2I/I2F) must NOT trigger
              false `mufu_offload_warnings`, while `MUFU.TANH + scalar F2I` (`VQ_MUFU` clash) MUST still warn.
           2) Valid `// SMEM_BYTE_WIDE_OK(reason=..., proof=<numeric >=20 chars>)` moves verified kernels
              out of `smem_byte_wide_warnings` into `verified_smem_byte_wide` (exit 0), while bare/invalid
              or non-numeric annotations MUST fail closed (exit 2 with `annotation_error`)."""
        # 1) Pure TANH-only + validly annotated STS.8 kernel -> clean exit 0!
        src_ok = self.td / "src_97_ok"
        src_ok.mkdir()
        cu_ok = src_ok / "k_clean_97.cu"
        cu_ok.write_text(
            "#include <cuda_runtime.h>\n"
            "#include <stdint.h>\n"
            "__global__ void k_tanh_only_silu(const float* __restrict__ in, float* __restrict__ out) {\n"
            "    int i = threadIdx.x;\n"
            "    float acc = 0.0f;\n"
            "    #pragma unroll\n"
            "    for (int k = 0; k < 16; ++k) {\n"
            "        float x = in[i + k * 32], th;\n"
            "        asm(\"tanh.approx.f32 %0, %1;\" : \"=f\"(th) : \"f\"(0.5f * x));\n"
            "        acc = __fmaf_rn(0.5f * x, 1.0f + th, acc);\n"
            "    }\n"
            "    out[i] = acc;\n"
            "}\n"
            "// SMEM_BYTE_WIDE_OK(reason=ablation_regression, proof=packed uint32 write regressed +711ms (35%->24% occ) on sm_89)\n"
            "__global__ void k_smem_b8_verified(const int8_t* __restrict__ in, int8_t* __restrict__ out, int k) {\n"
            "    __shared__ int8_t sb[128];\n"
            "    int i = threadIdx.x;\n"
            "    sb[i] = in[i];\n"
            "    __syncthreads();\n"
            "    out[i] = sb[(i + k) & 127];\n"
            "}\n"
            "int main() {\n"
            "    k_tanh_only_silu<<<1, 32>>>(nullptr, nullptr);\n"
            "    k_smem_b8_verified<<<1, 128>>>(nullptr, nullptr, 1);\n"
            "    return 0;\n"
            "}\n",
            encoding="utf-8",
        )
        exe_ok = self.td / "exe_97_ok"
        subprocess.check_call(["nvcc", "-O3", "-arch=sm_89", str(cu_ok), "-o", str(exe_ok)])
        aud_ok = self.td / "aud_97_ok.json"
        r_ok = run_diag("audit", "--binary", str(exe_ok), "--src-dir", str(src_ok), "--strict-int", "--out", str(aud_ok), check=False)
        self.assertEqual(r_ok.returncode, 0, f"Pure TANH-only + verified SMEM_BYTE_WIDE_OK should exit 0:\n{r_ok.stdout}\n{r_ok.stderr}")
        d_ok = json.loads(aud_ok.read_text(encoding="utf-8"))
        self.assertEqual(d_ok["summary"]["mufu_offload_warning_count"], 0, d_ok["mufu_offload_warnings"])
        self.assertEqual(d_ok["summary"]["smem_byte_wide_warning_count"], 0, d_ok["smem_byte_wide_warnings"])
        self.assertEqual(d_ok["summary"]["verified_smem_byte_wide_count"], 1, d_ok["verified_smem_byte_wide"])
        self.assertEqual(d_ok["verified_smem_byte_wide"][0]["reason"], "ablation_regression")
        self.assertIn("Verified SMEM_BYTE_WIDE_OK kernels: 1", r_ok.stdout)

        # 2) Anti-gaming & soundness: TANH + scalar F2I MUST warn, AND bad/non-numeric SMEM_BYTE_WIDE_OK MUST fail closed!
        src_bad = self.td / "src_97_bad"
        src_bad.mkdir()
        cu_bad = src_bad / "k_bad_97.cu"
        cu_bad.write_text(
            "#include <cuda_runtime.h>\n"
            "#include <stdint.h>\n"
            "__global__ void k_tanh_f2i_clash(const float* __restrict__ in, int* __restrict__ out) {\n"
            "    int i = threadIdx.x;\n"
            "    float x0 = in[i], x1 = in[i + 32], t0, t1;\n"
            "    asm(\"tanh.approx.f32 %0, %1;\" : \"=f\"(t0) : \"f\"(x0));\n"
            "    asm(\"tanh.approx.f32 %0, %1;\" : \"=f\"(t1) : \"f\"(x1));\n"
            "    out[i] = __float2int_rn(t0 * 127.0f) + __float2int_rn(t1 * 127.0f);\n"
            "}\n"
            "// SMEM_BYTE_WIDE_OK(reason=ablation_regression, proof=slower without numbers)\n"
            "__global__ void k_smem_b8_bad_proof(const int8_t* __restrict__ in, int8_t* __restrict__ out, int k) {\n"
            "    __shared__ int8_t sb[128];\n"
            "    int i = threadIdx.x;\n"
            "    sb[i] = in[i];\n"
            "    __syncthreads();\n"
            "    out[i] = sb[(i + k) & 127];\n"
            "}\n"
            "int main() {\n"
            "    k_tanh_f2i_clash<<<1, 32>>>(nullptr, nullptr);\n"
            "    k_smem_b8_bad_proof<<<1, 128>>>(nullptr, nullptr, 1);\n"
            "    return 0;\n"
            "}\n",
            encoding="utf-8",
        )
        exe_bad = self.td / "exe_97_bad"
        subprocess.check_call(["nvcc", "-O3", "-arch=sm_89", str(cu_bad), "-o", str(exe_bad)])
        aud_bad = self.td / "aud_97_bad.json"
        r_bad = run_diag("audit", "--binary", str(exe_bad), "--src-dir", str(src_bad), "--strict-int", "--out", str(aud_bad), check=False)
        self.assertEqual(r_bad.returncode, 2, f"Expected exit 2 for VQ_MUFU clash + rejected SMEM_BYTE_WIDE_OK:\n{r_bad.stdout}")
        d_bad = json.loads(aud_bad.read_text(encoding="utf-8"))
        self.assertGreaterEqual(d_bad["summary"]["mufu_offload_warning_count"], 1, d_bad["mufu_offload_warnings"])
        self.assertEqual(d_bad["summary"]["smem_byte_wide_warning_count"], 1, d_bad["smem_byte_wide_warnings"])
        self.assertEqual(d_bad["summary"]["verified_smem_byte_wide_count"], 0)
        self.assertIn("annotation_error", d_bad["smem_byte_wide_warnings"][0])
        self.assertIn("ANNOTATION REJECTED", r_bad.stdout)

    def test_smem_float_constexpr_bounds_and_scope_isolation(self) -> None:
        # Contract (audit_fp.py SMEM FP thresholds): 1D __shared__ float < 256 elems and 2D <= 64 elems
        # are scratch, including when bounds are bounded constexpr/#define/enum expressions (e.g. nested
        # ternary D_SL * 4 <= 12). Real >=256 (1D) / >64 (2D), unresolved symbols, and template params
        # shadowing an earlier small constexpr MUST still fail closed as FP_MAT_SMEM_FLOAT_TILE.
        ok_dir = self.td / "smem_constexpr_ok"
        ok_dir.mkdir()
        (ok_dir / "bounded_small.cu").write_text(
            "#define K_SL 3\n"
            "enum { N_STAGES = 4, K_PAD = 1 };\n"
            "static constexpr int kMax1d = 255;\n"
            "template <int MODE>\n"
            "__global__ void k_small_scratch(const int8_t* x, int32_t* out) {\n"
            "    static constexpr int D_SL = (MODE == 5) ? 3 : ((MODE == 4) ? 2 : 1);\n"
            "    static constexpr int K_W = 4;\n"
            "    __shared__ float sDsc[D_SL * 4];\n"
            "    __shared__ float sStg[N_STAGES * 8];\n"
            "    __shared__ float sEdge1d[kMax1d];\n"
            "    __shared__ float sSmall2d[K_SL][K_W];\n"
            "    __shared__ float sEdge2d[8][8];\n"
            "    out[threadIdx.x] = (int32_t)(sDsc[0] + sStg[0] + sEdge1d[0] + sSmall2d[0][0] + sEdge2d[0][0]) + x[0];\n"
            "}\n"
            "void run_ok(const int8_t* x, int32_t* o) { k_small_scratch<5><<<1, 32>>>(x, o); }\n",
            encoding="utf-8",
        )
        ok_j = self.td / "au_constexpr_ok.json"
        r_ok = run_diag("audit", "--src-dir", str(ok_dir), "--strict-int", "--out", str(ok_j), check=False)
        self.assertEqual(r_ok.returncode, 0, msg=r_ok.stdout + r_ok.stderr)
        d_ok = json.loads(ok_j.read_text(encoding="utf-8"))
        self.assertTrue(d_ok["pure_int_gate_passed"])
        self.assertEqual(d_ok["summary"]["smem_fp_tile_error_count"], 0, d_ok["fp_materialization_errors"])
        self.assertEqual(d_ok["summary"]["smem_fp_scratch_count"], 5)

        bad_dir = self.td / "smem_constexpr_bad"
        bad_dir.mkdir()
        (bad_dir / "bounded_large_and_scope.cu").write_text(
            "template <int MODE>\n"
            "__global__ void k_first_small(const int8_t* x, int32_t* out) {\n"
            "    static constexpr int D_SL = (MODE == 5) ? 3 : 1;\n"
            "    static constexpr int LOCAL_K = 2;\n"
            "    __shared__ float sOk[D_SL * 4];\n"
            "    out[0] = (int32_t)sOk[0] + LOCAL_K + x[0];\n"
            "}\n"
            "template <int D_SL>\n"
            "__global__ void k_second_unbounded_shadow(const int8_t* x, int32_t* out) {\n"
            "    __shared__ float sLeak[D_SL * 4];\n"
            "    __shared__ float sScopeLeak[LOCAL_K * 4];\n"
            "    out[0] = (int32_t)(sLeak[0] + sScopeLeak[0]) + x[0];\n"
            "}\n"
            "template <int MODE>\n"
            "__global__ void k_exact_overflows(const int8_t* x, int32_t* out) {\n"
            "    static constexpr int K_BIG = (MODE == 1) ? 64 : 2;\n"
            "    static constexpr int R = 5, C = 13;\n"
            "    __shared__ float sTile1d[K_BIG * 4];\n"
            "    __shared__ float sTile2d[R][C];\n"
            "    __shared__ float sUnk[UNKNOWN_N * 4];\n"
            "    out[0] = (int32_t)(sTile1d[0] + sTile2d[0][0] + sUnk[0]) + x[0];\n"
            "}\n"
            "void run_bad(const int8_t* x, int32_t* o) {\n"
            "    k_first_small<5><<<1, 32>>>(x, o);\n"
            "    k_second_unbounded_shadow<128><<<1, 32>>>(x, o);\n"
            "    k_exact_overflows<1><<<1, 32>>>(x, o);\n"
            "}\n",
            encoding="utf-8",
        )
        bad_j = self.td / "au_constexpr_bad.json"
        r_bad = run_diag("audit", "--src-dir", str(bad_dir), "--strict-int", "--out", str(bad_j), check=False)
        self.assertEqual(r_bad.returncode, 1, msg=r_bad.stdout + r_bad.stderr)
        d_bad = json.loads(bad_j.read_text(encoding="utf-8"))
        err_bufs = {e["buffer"] for e in d_bad["fp_materialization_errors"]}
        self.assertEqual(
            err_bufs,
            {"sLeak[D_SL * 4]", "sScopeLeak[LOCAL_K * 4]", "sTile1d[K_BIG * 4]", "sTile2d[R][C]", "sUnk[UNKNOWN_N * 4]"},
            msg=f"Unexpected FP SMEM tile error set: {d_bad['fp_materialization_errors']}",
        )
        self.assertEqual(d_bad["summary"]["smem_fp_scratch_count"], 1)

    def test_audit_fp_ast_multiline_aliases_struct_consts_and_east_const(self) -> None:
        # Contract: Pure-INT FP source auditor must parse real C++/CUDA AST (not single-line regex):
        # 1) Catch multiline float*/half*, cudaMalloc, __shared__, reinterpret_cast, and bitcast smuggling.
        # 2) Resolve `using`/`typedef` FP aliases transitively (zero alias-bypass).
        # 3) Resolve struct-scoped `Cfg::D_SL` constants cleanly (small -> scratch, large -> tile error).
        # 4) Distinguish east-const `float const*` (read-only OK) from `float* const` (mutable -> error)
        #    and ignore FP syntax inside string literals.
        clean_dir = self.td / "ast_clean"
        clean_dir.mkdir()
        (clean_dir / "ast_clean.cu").write_text(
            "struct Cfg { static constexpr int D_SL = 3; };\n"
            "__global__ void k_ro_and_small(\n"
            "    float const*\n"
            "    __restrict__\n"
            "    d_ro_act,\n"
            "    int32_t* out) {\n"
            "    __shared__\n"
            "    float\n"
            "    sDsc[\n"
            "        Cfg::D_SL * 4\n"
            "    ];\n"
            "    const char* doc = \"float* d_fake; __shared__ half sm_fake[16]; cudaMalloc(&d_x, sizeof(float));\";\n"
            "    out[threadIdx.x] = (int32_t)(d_ro_act[threadIdx.x] + sDsc[0]) + (doc[0] != 0);\n"
            "}\n"
            "void run_ast_clean(const float* a, int32_t* o) { k_ro_and_small<<<1, 32>>>(a, o); }\n",
            encoding="utf-8",
        )
        ok_j = self.td / "au_ast_clean.json"
        r_ok = run_diag("audit", "--src-dir", str(clean_dir), "--strict-int", "--out", str(ok_j), check=False)
        self.assertEqual(r_ok.returncode, 0, msg=r_ok.stdout + r_ok.stderr)
        d_ok = json.loads(ok_j.read_text(encoding="utf-8"))
        self.assertEqual(d_ok["fp_materialization_errors"], [])
        self.assertEqual(d_ok["summary"]["smem_fp_scratch_count"], 1)

        bad_dir = self.td / "ast_bad"
        bad_dir.mkdir()
        (bad_dir / "ast_bad.cu").write_text(
            "#include <cuda_fp16.h>\n"
            "using Fp16 = __half;\n"
            "typedef float ActF32;\n"
            "struct BigCfg { static constexpr int N = 32; };\n"
            "__global__ void k_ast_violations(\n"
            "    float\n"
            "    *\n"
            "    d_ml_act,\n"
            "    float* const d_mut_constptr,\n"
            "    Fp16* d_alias_ffn,\n"
            "    int32_t* d_smuggle) {\n"
            "    __shared__ uint8_t sm_raw[512];\n"
            "    alignas(16)\n"
            "    __shared__\n"
            "    float\n"
            "    sMlTile[\n"
            "        32\n"
            "    ][\n"
            "        32\n"
            "    ];\n"
            "    __shared__ Fp16 sm_alias_h[16];\n"
            "    __shared__ ActF32 sAliasTile[16][32];\n"
            "    __shared__ float sBigCfg[BigCfg::N * 16];\n"
            "    auto* hp = reinterpret_cast<\n"
            "        Fp16*\n"
            "    >(sm_raw);\n"
            "    d_smuggle[threadIdx.x] =\n"
            "        __float_as_int(\n"
            "            sMlTile[0][0]\n"
            "        );\n"
            "    d_ml_act[0] = sAliasTile[0][0] + sBigCfg[0];\n"
            "    d_mut_constptr[0] = 1.0f;\n"
            "    d_alias_ffn[0] = sm_alias_h[0] + hp[0];\n"
            "}\n"
            "void run_ast_bad(float* a, float* b, Fp16* c, int32_t* s) {\n"
            "    Fp16* buf_ml = nullptr;\n"
            "    cudaMalloc(\n"
            "        &buf_ml,\n"
            "        128 * sizeof(\n"
            "            Fp16\n"
            "        )\n"
            "    );\n"
            "    k_ast_violations<<<1, 32>>>(a, b, c, s);\n"
            "}\n",
            encoding="utf-8",
        )
        bad_j = self.td / "au_ast_bad.json"
        r_bad = run_diag("audit", "--src-dir", str(bad_dir), "--strict-int", "--out", str(bad_j), check=False)
        self.assertEqual(r_bad.returncode, 1, msg=r_bad.stdout + r_bad.stderr)
        d_bad = json.loads(bad_j.read_text(encoding="utf-8"))
        err_pairs = {(e["error_code"], e["buffer"]) for e in d_bad["fp_materialization_errors"]}
        for expected in (
            ("FP_MAT_NORM_ACTIVATION", "d_ml_act"),
            ("FP_MAT_INTERMEDIATE_GENERIC", "d_mut_constptr"),
            ("FP_MAT_GEMM_EPILOGUE", "d_alias_ffn"),
            ("FP_MAT_SMEM_FLOAT_TILE", "sMlTile[32][32]"),
            ("FP_MAT_SMEM_HALF_OR_FP64", "sm_alias_h[16]"),
            ("FP_MAT_SMEM_FLOAT_TILE", "sAliasTile[16][32]"),
            ("FP_MAT_SMEM_FLOAT_TILE", "sBigCfg[BigCfg::N * 16]"),
            ("FP_MAT_SMEM_HALF_OR_FP64", "cast(sm_raw)"),
            ("FP_BITCAST_STORAGE_SMUGGLING", "d_smuggle[threadIdx.x]"),
            ("FP_MAT_INTERMEDIATE_GENERIC", "buf_ml"),
        ):
            self.assertIn(expected, err_pairs, msg=f"Missing {expected} in {sorted(err_pairs)}")

    def test_audit_fp_ast_prunes_if0_dead_blocks_and_keeps_else_branch(self) -> None:
        cu_if0 = self.td / "if0_prune.cu"
        cu_if0.write_text(
            "#if 0\n"
            "__global__ void k_disabled(half* d_dead) {\n"
            "  __shared__ half sm_dead[64];\n"
            "  d_dead[0] = sm_dead[0];\n"
            "}\n"
            "#else\n"
            "__global__ void k_live_else(int* d_ok) {\n"
            "  __shared__ int sm_ok[64];\n"
            "  d_ok[threadIdx.x] = sm_ok[threadIdx.x];\n"
            "}\n"
            "#endif\n",
            encoding="utf-8",
        )
        r_ok = run_diag("audit", "--src", str(cu_if0), "--strict-int", check=False)
        self.assertEqual(r_ok.returncode, 0, msg=r_ok.stdout + r_ok.stderr)

        cu_else_bad = self.td / "if0_else_bad.cu"
        cu_else_bad.write_text(
            "#if 0\n"
            "__global__ void k_disabled() {}\n"
            "#else\n"
            "__global__ void k_live_bad() { __shared__ half sm_active[64]; (void)sm_active; }\n"
            "#endif\n",
            encoding="utf-8",
        )
        r_bad = run_diag("audit", "--src", str(cu_else_bad), "--strict-int", check=False)
        self.assertEqual(r_bad.returncode, 1, msg=r_bad.stdout + r_bad.stderr)

    def test_wave1_wave2_ast_fp_and_sass_contracts(self) -> None:
        from gpu_diag_lib import audit_sass, cuda_ast, ptxas_tool  # noqa: PLC0415

        # 1) cuda_ast: braced launch & incomplete .cuh never crash with ET.ParseError; UTF-8 masks preserve len
        braced_src = (
            "// Кириллица комментарий для проверки длины маски\n"
            'extern "C" __global__ void k_braced_entry(int* out) { out[threadIdx.x] = 1; }\n'
            "typedef int MyIntA, MyIntB;\n"
            "void launch_it(int* o) { k_braced_entry<<<{768 / 96, 1, 1}, 128>>>(o); }\n"
        )
        tu = cuda_ast.parse_cpp_tu(braced_src)
        fn_names = [d.name for d in tu.items if isinstance(d, cuda_ast.ScopeBlock) and d.kind == "function"]
        td_names = [d.name for d in tu.items if isinstance(d, cuda_ast.TypeAliasDecl)]
        self.assertIn("k_braced_entry", fn_names)
        self.assertEqual(len(cuda_ast.mask_cpp(braced_src, mask_strings=True)), len(braced_src))
        self.assertEqual(len(cuda_ast.mask_cpp(braced_src, mask_strings=False)), len(braced_src))
        self.assertIn("MyIntA", td_names)
        self.assertIn("MyIntB", td_names)

        broken_cuh = "__global__ void k_incomplete(int* a { a[0] = ;\n"
        cuda_ast.parse_cpp_tu(broken_cuh)
        self.assertEqual(len(cuda_ast.mask_cpp(broken_cuh, mask_strings=True)), len(broken_cuh))

        # 2) audit_fp: const bitcast smuggling, C-cast, unresolved 1D smem[N], per-function waiver isolation, cudaMallocAsync
        cu_smug = self.td / "wave1_smug.cu"
        cu_smug.write_text(
            "#include <cstdint>\n"
            "__global__ void k_const_smug(const float* in, uint32_t* out) {\n"
            "  const uint32_t bits = __float_as_uint(in[threadIdx.x]);\n"
            "  out[threadIdx.x] = bits;\n"
            "}\n"
            "__global__ void k_ccast_smug(const float* in, uint32_t* out) {\n"
            "  out[threadIdx.x] = (uint32_t)__float_as_uint(in[threadIdx.x]);\n"
            "}\n"
            "template <int N>\n"
            "__global__ void k_unres_smem(float* out) {\n"
            "  __shared__ float sm[N];\n"
            "  sm[threadIdx.x] = 1.0f;\n"
            "  out[threadIdx.x] = sm[threadIdx.x];\n"
            "}\n"
            "void fn_ok(int n, void* st) {\n"
            "  float* d_buf = nullptr;\n"
            "  // FP32_BOUNDARY(reason=host_boundary, proof=Verified reference output 4B/elem 16384 elems)\n"
            "  cudaMallocAsync(&d_buf, n * sizeof(float), st);\n"
            "}\n"
            "void fn_leak(int n, void* st) {\n"
            "  float* d_buf = nullptr;\n"
            "  cudaMallocAsync(&d_buf, n * sizeof(float), st);\n"
            "}\n",
            encoding="utf-8",
        )
        out_s = self.td / "wave1_smug.json"
        r_s = run_diag("audit", "--src", str(cu_smug), "--strict-int", "--out", str(out_s), check=False)
        self.assertEqual(r_s.returncode, 1, r_s.stdout + r_s.stderr)
        ds = json.loads(out_s.read_text(encoding="utf-8"))
        codes = {(e["error_code"], e["buffer"]) for e in ds["fp_materialization_errors"]}
        self.assertIn(("FP_BITCAST_STORAGE_SMUGGLING", "out[threadIdx.x]"), codes)
        self.assertIn(("FP_MAT_SMEM_FLOAT_TILE", "sm[N]"), codes)
        # Waiver on d_buf in fn_ok must NOT leak into fn_leak
        self.assertTrue(any(e["buffer"] == "d_buf" for e in ds["fp_materialization_errors"]), codes)

        # 3) ptxas_tool & audit_sass: CUDA 13.5 caps + sm_61 dual-issue bundles + [UR4.64+R6]
        self.assertEqual(ptxas_tool._SM_HW_CAPS["sm_89"][6], 24)
        self.assertEqual(ptxas_tool._SM_HW_CAPS["sm_89"][7], 101376)
        self.assertIn("sm_110a", ptxas_tool._SM_HW_CAPS)
        with self.assertRaises(ValueError):
            ptxas_tool._resolve_sm_hw_caps("sm_999")
        m_stl = ptxas_tool._SASS_LINE_RE.search("        /*0008*/   {         STL [R1+0x8], R4 ;        /* 0x00000000 */")
        self.assertIsNotNone(m_stl)
        self.assertEqual(m_stl.group(2), "STL")
        m_as1 = audit_sass._SASS_INST_RE.search("        /*0008*/   {         STL [R1+0x8], R4 ;        /* 0x00000000 */")
        m_as2 = audit_sass._SASS_INST_RE.search("        /*0010*/             IMAD.WIDE R4, R2, R3, R4 ; } /* 0x00000000 */")
        self.assertIsNotNone(m_as1)
        self.assertIsNotNone(m_as2)
        self.assertEqual(m_as1.group(3), "STL")
        self.assertEqual(m_as2.group(3), "IMAD.WIDE")
        _, addr_regs, _ = audit_sass._sass_parse_def_uses("LDG.E", "LDG", "R8, [UR4.64+R6]")
        self.assertIn("R6", addr_regs)

    def test_cycle2_audit_fp_ast_waiver_scope_bitcast_and_multi_sm_contracts(self) -> None:
        from gpu_diag_lib import cuda_ast, sass_verify  # noqa: PLC0415

        # 1) C2-R1-01 + C2-R1-04 + C2-R1-05 + C2-R1-18 + C2-R1-22:
        #    - per-function/dtype seen_fp isolation (waived float* / __shared__ float in k_ok MUST NOT suppress illegal half* / __shared__ half in k_illegal)
        #    - #define with trailing // comment + line continuation + C-style cast `(int)16` -> small scratch (0 FP)
        #    - 4 bitcast smuggling bypasses (`*(out+i)`, `((int32_t*)out)[i]`, `^(0)`, `tmp ^ 0`) MUST ALL fail closed
        #    - C++14 digit separator `1'000` before `__maxnreg__(64)` & lone surrogate in `_pos_tables` never crash
        cu = self.td / "c2_fp_contracts.cu"
        cu.write_text(
            "#include <cuda_fp16.h>\n"
            "#include <cstdint>\n"
            "#define N_SMALL 16 // trailing comment\n"
            "#define N_CONT (16 + \\\n"
            " 16)\n"
            "static constexpr int N_CCAST = (int)16;\n"
            "static constexpr int BIG_SEP = 1'000;\n"
            "__global__ void __maxnreg__(64) k_ok(\n"
            "    // FP32_BOUNDARY(reason=host_boundary, proof=Verified final host output 4B/elem 16384 elems)\n"
            "    float* d_out) {\n"
            "  // OZAKI_FP32_BOUNDARY(reason=ozaki_accum, proof=Verified 2-limb Ozaki FP32 accum 512 elems)\n"
            "  __shared__ float sm[512];\n"
            "  __shared__ float s_small1[N_SMALL];\n"
            "  __shared__ float s_small2[N_CONT];\n"
            "  __shared__ float s_small3[N_CCAST];\n"
            "  d_out[threadIdx.x] = sm[0] + s_small1[0] + s_small2[0] + s_small3[0] + BIG_SEP;\n"
            "}\n"
            "__global__ void k_illegal(half* d_out, int32_t* out, const float* x) {\n"
            "  __shared__ half sm[512];\n"
            "  int i = threadIdx.x;\n"
            "  *(out + i) = __float_as_int(x[i]);\n"
            "  ((int32_t*)out)[i] = __float_as_int(x[i]);\n"
            "  out[i] = __float_as_uint(x[i]) ^ (0);\n"
            "  int32_t tmp = __float_as_int(x[i]);\n"
            "  out[i + 1] = tmp ^ 0;\n"
            "  d_out[i] = sm[i];\n"
            "}\n",
            encoding="utf-8",
        )
        out_j = self.td / "c2_fp_contracts.json"
        r = run_diag("audit", "--src", str(cu), "--strict-int", "--out", str(out_j), check=False)
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        d = json.loads(out_j.read_text(encoding="utf-8"))
        errs = d["fp_materialization_errors"]
        err_bufs = {e["buffer"] for e in errs}
        # Small #define/continuation/C-cast buffers MUST NOT false-positive
        for ok_b in ("s_small1[N_SMALL]", "s_small2[N_CONT]", "s_small3[N_CCAST]"):
            self.assertNotIn(ok_b, err_bufs, errs)
        # Illegal half* d_out and __shared__ half sm[512] in k_illegal MUST be caught despite k_ok waivers
        self.assertTrue(any(e["buffer"] == "d_out" and e["dtype"] == "half" for e in errs), errs)
        self.assertTrue(any(e["buffer"] == "sm[512]" and e["dtype"] == "half" for e in errs), errs)
        # All 4 bitcast smuggling forms MUST be caught
        smug_cnt = sum(1 for e in errs if e["error_code"] == "FP_BITCAST_STORAGE_SMUGGLING")
        self.assertGreaterEqual(smug_cnt, 4, errs)
        # Lone surrogate in _pos_tables never crashes
        raw_b, _, _ = cuda_ast._pos_tables("int x = 1; // \ud800\n")
        self.assertTrue(len(raw_b) > 0)

        # 2) C2-R1-15: namespace-scoped SMEM_BYTE_WIDE_OK waiver must NOT leak ns_a::k_work -> ns_b::k_work
        ns_src = (
            "namespace ns_a {\n"
            "// SMEM_BYTE_WIDE_OK(reason=ablation_regression, proof=packed uint32 regressed +120ms on sm_89)\n"
            "__global__ void k_work(int8_t* out) { out[0] = 1; }\n"
            "}\n"
            "namespace ns_b {\n"
            "__global__ void k_work(int8_t* out) { out[0] = 2; }\n"
            "}\n"
        )
        p_ns = cuda_ast.parse_cuda_source(ns_src)
        qnames = {g.get("qual_name") for g in p_ns.globals}
        self.assertEqual(qnames, {"ns_a::k_work", "ns_b::k_work"})

        # 3) C2-R1-16: multi-SM fatbin _parse_resource_usage & inspect_sass_binary preserve per-arch STACK/REG
        res_txt = (
            "Resource usage:\n"
            " Common:\n"
            "  GLOBAL:0\n"
            "code for sm_80\n"
            " Function _Z6k_testPi:\n"
            "  REG:64 STACK:128 SHARED:0 LOCAL:0\n"
            "code for sm_89\n"
            " Function _Z6k_testPi:\n"
            "  REG:48 STACK:0 SHARED:0 LOCAL:0\n"
        )
        sass_txt = (
            "code for sm_80\n\tFunction : _Z6k_testPi\n\t/*0000*/ NOP ;\n"
            "code for sm_89\n\tFunction : _Z6k_testPi\n\t/*0000*/ NOP ;\n"
        )
        insp = sass_verify.inspect_sass_binary(
            self.td / "fake.cubin", sass_text_override=sass_txt, resource_text_override=res_txt,
        )
        by_arch = {f["arch"]: f["stack_bytes"] for f in insp["functions"]}
        self.assertEqual(by_arch, {"sm_80": 128, "sm_89": 0}, insp["functions"])

    def test_fp32_boundary_allows_double_atomic_accum_and_host_boundary_only(self) -> None:
        ok_cu = self.td / "fp64_boundary_ok.cu"
        ok_cu.write_text(
            "__global__ void k_val(\n"
            "    // FP32_BOUNDARY(reason=atomic_accum, proof=32B 4-horizon BCE validation accumulator outside hot train loop)\n"
            "    double* d_val_sum4,\n"
            "    // FP32_BOUNDARY(reason=host_boundary, proof=64B host FP64 validation parity output outside hot loop)\n"
            "    double* d_ref_out) {\n"
            "  d_val_sum4[0] = 1.0; d_ref_out[0] = 2.0;\n"
            "}\n"
            "void host_alloc() {\n"
            "  double* d_val_sum4 = nullptr;\n"
            "  // FP32_BOUNDARY(reason=atomic_accum, proof=32B 4-horizon BCE validation accumulator outside hot train loop)\n"
            "  cudaMalloc(&d_val_sum4, 4 * sizeof(double));\n"
            "}\n",
            encoding="utf-8",
        )
        ok_j = self.td / "fp64_ok.json"
        r_ok = run_diag("audit", "--src", str(ok_cu), "--strict-int", "--out", str(ok_j), check=False)
        self.assertEqual(r_ok.returncode, 0, r_ok.stdout + r_ok.stderr)
        res_ok = json.loads(ok_j.read_text(encoding="utf-8"))
        self.assertEqual(res_ok["fp_materialization_errors"], [], res_ok["fp_materialization_errors"])
        self.assertEqual(len(res_ok["verified_fp32_boundaries"]), 3, res_ok["verified_fp32_boundaries"])

        bad_cu = self.td / "fp64_boundary_bad.cu"
        bad_cu.write_text(
            "__global__ void k_bad(\n"
            "    // FP32_BOUNDARY(reason=residual_fp32, proof=16MB residual buffer trying to smuggle double on 1/64 FP64 GPU)\n"
            "    double* d_resid,\n"
            "    // FP32_BOUNDARY(reason=atomic_accum, proof=32B half atomic accumulator forbidden by Pure-INT)\n"
            "    half* d_acc) {\n"
            "  // OZAKI_FP32_BOUNDARY(reason=ozaki_accum, proof=32B smem double tile forbidden on sm_89)\n"
            "  __shared__ double sm_acc[4];\n"
            "  sm_acc[0] = d_resid[0]; d_acc[0] = (half)sm_acc[0];\n"
            "}\n",
            encoding="utf-8",
        )
        bad_j = self.td / "fp64_bad.json"
        r_bad = run_diag("audit", "--src", str(bad_cu), "--strict-int", "--out", str(bad_j), check=False)
        self.assertEqual(r_bad.returncode, 1, r_bad.stdout + r_bad.stderr)
        res_bad = json.loads(bad_j.read_text(encoding="utf-8"))
        errs = res_bad["fp_materialization_errors"]
        self.assertEqual(len(errs), 3, errs)
        self.assertTrue(any(e["buffer"] == "d_resid" and "atomic_accum|host_boundary" in e["description"] for e in errs), errs)
        self.assertTrue(any(e["buffer"] == "d_acc" and e["dtype"] == "half" for e in errs), errs)
        self.assertTrue(any(e["error_code"] == "FP_MAT_SMEM_HALF_OR_FP64" for e in errs), errs)

    def test_cuda_ast_trims_trailing_stats_after_error_root_tag(self) -> None:
        from gpu_diag_lib import cuda_ast  # noqa: PLC0415

        xml_err_root = (
            '<?xml version="1.0"?>\n'
            '<ERROR srow="0" scol="0" erow="1" ecol="0">\n'
            '  <comment srow="0" scol="0" erow="0" ecol="5">// ok</comment>\n'
            '</ERROR>\n'
            '/tmp/f0.cu\tParse:   23.23 ms\t  5842 bytes/ms\t(ERROR [0, 0] - [1, 0])\n'
        )
        trimmed = cuda_ast._trim_ts_xml_doc(xml_err_root)
        self.assertTrue(trimmed.endswith("</ERROR>"), trimmed)
        tu = cuda_ast._xml_to_parsed_tu("// ok\n", xml_err_root)
        self.assertEqual(tu.masked_comments_only.strip(), "")









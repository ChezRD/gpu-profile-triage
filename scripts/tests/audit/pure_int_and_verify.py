"""Pure-INT gate, real CUDA audit, sass-verify, SFU, and Ozaki boundary tests."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import unittest

from gpu_diag_lib.ptxas_tool import nvcc_arch_flags

from ..fixtures import load_fixture
from ..helpers import DIAG, run_diag


class AuditPureIntMixin:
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
            load_fixture("audit/pure_int_and_verify/test_03_audit_source_pure_int_gate_all_classes.cu"),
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
        subprocess.run(["nvcc", *nvcc_arch_flags("sm_89"), str(clean_cu), "-o", str(clean_exe)], capture_output=True, text=True, check=True)
        out_c = self.td / "audit_bin_clean.json"
        res_c = run_diag("audit", "--binary", str(clean_exe), "--strict-int", "--out", str(out_c))
        self.assertEqual(res_c.returncode, 0)
        self.assertEqual(json.loads(out_c.read_text())["summary"]["binary_spill_count"], 0)

        spill_cu = self.td / "spill_bin.cu"
        spill_cu.write_text(
            load_fixture("audit/pure_int_and_verify/test_04_audit_real_cuda_binary_clean_and_spill.cu"),
            encoding="utf-8",
        )
        spill_exe = self.td / "spill_bin"
        subprocess.run(["nvcc", *nvcc_arch_flags("sm_89"), "-maxrregcount=24", str(spill_cu), "-o", str(spill_exe)], capture_output=True, text=True, check=True)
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
            load_fixture("audit/pure_int_and_verify/test_21_audit_sass_imad_wide_hi_cycle_tradeoff.cu"),
            encoding="utf-8",
        )
        exe = self.td / "imad_tradeoff"
        subprocess.run(["nvcc", "-O3", *nvcc_arch_flags("sm_89"), str(cu), "-o", str(exe)], capture_output=True, text=True, check=True)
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
            load_fixture("audit/pure_int_and_verify/test_23_audit_smem_fp_tiles_strict_int_and_cover.cu"),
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
            load_fixture("audit/pure_int_and_verify/test_23_audit_smem_fp_tiles_strict_int_and_cover_02.cu"),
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
            load_fixture("audit/pure_int_and_verify/test_28_sass_verify_live_sm89_positive_and_negat.cu"),
            encoding="utf-8",
        )
        exe = self.td / "sass_verify_probes"
        subprocess.run(["nvcc", "-O3", *nvcc_arch_flags("sm_89"), str(cu), "-o", str(exe)], capture_output=True, text=True, check=True)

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
            load_fixture("audit/pure_int_and_verify/test_34_sfu_magic_math_ozaki2_audit_and_sass_ver.cu"),
            encoding="utf-8",
        )
        exe = self.td / "probe_sfu_ozaki"
        subprocess.run(["nvcc", "-O3", *nvcc_arch_flags("sm_89"), str(cu), "-o", str(exe)], capture_output=True, text=True, check=True)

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
            load_fixture("audit/pure_int_and_verify/test_44_ozaki_fp32_boundary_annotation_strict_ve.cu"),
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

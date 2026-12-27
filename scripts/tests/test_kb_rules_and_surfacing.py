"""Contract & live-silicon tests for SYNC-08, SYNC-09, SYNC-06 relaxed poll, AUDIT_DIVERGENT_LDC, AUDIT_HALF_ZERO_IMMA_K32, and pervasive ANTI+WIN KB surfacing."""
from __future__ import annotations

import json
import shutil
import subprocess
import unittest

from tests.helpers import GpuDiagTestCase, run_diag


class KbRulesAndSurfacingTests(GpuDiagTestCase):
    def test_01_sync08_inline_ptx_missing_early_clobber(self) -> None:
        """Multi-inst inline PTX writing %0 before later reads of %1/%2 without '&' MUST fail hygiene; single-inst and '=&r' MUST pass."""
        bad_cu = self.td / "bad_clobber.cu"
        bad_cu.write_text(
            "__device__ __forceinline__ int vmad_bad(int a, int b, int c) {\n"
            '    asm("vmad.s32.s32.s32 %0, %1.b0, %2.b0, %0;\\n\\t"\n'
            '        "vmad.s32.s32.s32 %0, %1.b1, %2.b1, %0;"\n'
            '        : "+r"(c) : "r"(a), "r"(b));\n'
            "    return c;\n"
            "}\n"
            "__global__ void k_test(const int* a, const int* b, int* out) {\n"
            "    int i = threadIdx.x;\n"
            "    out[i] = vmad_bad(a[i], b[i], a[i]);\n"
            "}\n",
            encoding="utf-8",
        )
        out_bad = self.td / "hyg_bad_clobber.json"
        res_bad = run_diag("hygiene", str(bad_cu), "--strict", "--no-dup-check", "--out", str(out_bad), check=False)
        self.assertEqual(res_bad.returncode, 1, f"Expected FAIL on missing early-clobber:\n{res_bad.stdout}")
        data_bad = json.loads(out_bad.read_text(encoding="utf-8"))
        rules_bad = {v["rule"] for v in data_bad["violations"]}
        self.assertIn("SYNC-08_INLINE_PTX_MISSING_EARLY_CLOBBER", rules_bad)
        # KB ANTI+WIN surfacing in both JSON and compact CLI output
        kb_ids = {p["anti"]["id"] for p in data_bad.get("kb_guidance") or [] if p.get("anti")} | {
            p["win"]["id"] for p in data_bad.get("kb_guidance") or [] if p.get("win")
        }
        self.assertIn("inline-ptx-early-clobber-and-pdl-const-restrict-acqbulk-elimination", kb_ids)
        self.assertIn("KB ", res_bad.stdout)

        good_cu = self.td / "good_clobber.cu"
        good_cu.write_text(
            "__device__ __forceinline__ int vmad_ok(int a, int b, int c) {\n"
            "    int r;\n"
            '    asm("vmad.s32.s32.s32 %0, %1.b0, %2.b0, %3;\\n\\t"\n'
            '        "vmad.s32.s32.s32 %0, %1.b1, %2.b1, %0;"\n'
            '        : "=&r"(r) : "r"(a), "r"(b), "r"(c));\n'
            "    return r;\n"
            "}\n"
            "__device__ __forceinline__ int dp4a_single(int a, int b, int c) {\n"
            "    int r;\n"
            '    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));\n'
            "    return r;\n"
            "}\n"
            "__global__ void k_test(const int* a, const int* b, int* out) {\n"
            "    int i = threadIdx.x;\n"
            "    out[i] = vmad_ok(a[i], b[i], a[i]) + dp4a_single(a[i], b[i], 0);\n"
            "}\n",
            encoding="utf-8",
        )
        out_good = self.td / "hyg_good_clobber.json"
        res_good = run_diag("hygiene", str(good_cu), "--strict", "--no-dup-check", "--out", str(out_good))
        self.assertEqual(res_good.returncode, 0, res_good.stdout)
        data_good = json.loads(out_good.read_text(encoding="utf-8"))
        self.assertNotIn("SYNC-08_INLINE_PTX_MISSING_EARLY_CLOBBER", {v["rule"] for v in data_good["violations"]})

    def test_02_sync09_pdl_const_restrict_and_live_sm90_sass_verify(self) -> None:
        """PDL griddepcontrol.wait inside __global__ with const __restrict__ params MUST fail SYNC-09; non-const MUST pass."""
        bad_pdl = self.td / "bad_pdl.cu"
        bad_pdl.write_text(
            "#include <stdint.h>\n"
            "__global__ void k_pdl_bad(const uint32_t* __restrict__ W, const uint32_t* __restrict__ X, uint32_t* Y) {\n"
            "    int tid = threadIdx.x;\n"
            "    uint32_t w0 = W[tid];\n"
            '    asm volatile("griddepcontrol.wait;" ::: "memory");\n'
            "    Y[tid] = w0 ^ X[tid];\n"
            "}\n",
            encoding="utf-8",
        )
        out_bad = self.td / "hyg_bad_pdl.json"
        res_bad = run_diag("hygiene", str(bad_pdl), "--strict", "--no-dup-check", "--out", str(out_bad), check=False)
        self.assertEqual(res_bad.returncode, 1, res_bad.stdout)
        data_bad = json.loads(out_bad.read_text(encoding="utf-8"))
        self.assertIn("SYNC-09_PDL_CONST_RESTRICT_ACQBULK_ELISION", {v["rule"] for v in data_bad["violations"]})

        good_pdl = self.td / "good_pdl.cu"
        good_pdl.write_text(
            "#include <stdint.h>\n"
            "__global__ void k_pdl_good(uint32_t* W, uint32_t* X, uint32_t* Y) {\n"
            "    int tid = threadIdx.x;\n"
            "    uint32_t w0 = W[tid];\n"
            '    asm volatile("griddepcontrol.wait;" ::: "memory");\n'
            "    Y[tid] = w0 ^ X[tid];\n"
            "}\n",
            encoding="utf-8",
        )
        out_good = self.td / "hyg_good_pdl.json"
        res_good = run_diag("hygiene", str(good_pdl), "--strict", "--no-dup-check", "--out", str(out_good))
        self.assertEqual(res_good.returncode, 0, res_good.stdout)

        if shutil.which("nvcc") and shutil.which("cuobjdump"):
            cubin_bad = self.td / "bad_pdl.cubin"
            cubin_good = self.td / "good_pdl.cubin"
            subprocess.check_call(["nvcc", "-O3", "-arch=sm_90", "-cubin", str(bad_pdl), "-o", str(cubin_bad)])
            subprocess.check_call(["nvcc", "-O3", "-arch=sm_90", "-cubin", str(good_pdl), "-o", str(cubin_good)])
            sv_bad = run_diag("sass-verify", str(cubin_bad), "--expect", "pdl_wait", check=False)
            self.assertNotEqual(sv_bad.returncode, 0, "Expected sass-verify pdl_wait to catch deleted ACQBULK on const __restrict__")
            sv_good = run_diag("sass-verify", str(cubin_good), "--expect", "pdl_wait")
            self.assertEqual(sv_good.returncode, 0, sv_good.stdout)

    def test_03_sync06_release_without_acquire_relaxed_spin_poll(self) -> None:
        """st.release.gpu paired with ld.relaxed.gpu inside a loop MUST trigger SYNC-06_RELAXED_SPIN_POLL; ld.acquire.gpu MUST pass."""
        bad_cu = self.td / "bad_relaxed_poll.cu"
        bad_cu.write_text(
            "#include <stdint.h>\n"
            "__global__ void k_prod(uint32_t* flag) {\n"
            '    asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(flag), "r"(1u) : "memory");\n'
            "}\n"
            "__global__ void k_cons(uint32_t* flag, uint32_t* out) {\n"
            "    uint32_t v = 0;\n"
            "    while (v == 0) {\n"
            '        asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(flag));\n'
            "    }\n"
            "    out[threadIdx.x] = v;\n"
            "}\n",
            encoding="utf-8",
        )
        out_bad = self.td / "hyg_relaxed.json"
        res_bad = run_diag("hygiene", str(bad_cu), "--no-dup-check", "--out", str(out_bad))
        self.assertEqual(res_bad.returncode, 0, res_bad.stdout)
        data_bad = json.loads(out_bad.read_text(encoding="utf-8"))
        self.assertIn("SYNC-06_RELAXED_SPIN_POLL", {v["rule"] for v in data_bad["violations"]})
        kb_ids = {p["anti"]["id"] for p in data_bad.get("kb_guidance") or [] if p.get("anti")} | {
            p["win"]["id"] for p in data_bad.get("kb_guidance") or [] if p.get("win")
        }
        self.assertIn("cuda-graph-node-priority-and-busy-spin-utilization-illusion", kb_ids)

        good_cu = self.td / "good_acq_poll.cu"
        good_cu.write_text(
            "#include <stdint.h>\n"
            "__global__ void k_prod(uint32_t* flag) {\n"
            '    asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(flag), "r"(1u) : "memory");\n'
            "}\n"
            "__global__ void k_cons(uint32_t* flag, uint32_t* out) {\n"
            "    uint32_t v = 0;\n"
            "    while (v == 0) {\n"
            '        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(flag) : "memory");\n'
            "    }\n"
            "    out[threadIdx.x] = v;\n"
            "}\n",
            encoding="utf-8",
        )
        out_good = self.td / "hyg_acq.json"
        run_diag("hygiene", str(good_cu), "--no-dup-check", "--out", str(out_good))
        data_good = json.loads(out_good.read_text(encoding="utf-8"))
        self.assertNotIn("SYNC-06_RELAXED_SPIN_POLL", {v["rule"] for v in data_good["violations"]})

    @unittest.skipUnless(shutil.which("nvcc") and shutil.which("cuobjdump"), "Requires nvcc + cuobjdump")
    def test_04_live_audit_divergent_ldc_and_half_zero_imma_k32_with_kb_pairs(self) -> None:
        """Live sm_89 audit MUST flag divergent LDC c[bank][R*] and half-zeroed m16n8k32, and surface ANTI+WIN KB pairs."""
        bad_cu = self.td / "bad_sass_rules.cu"
        bad_cu.write_text(
            "#include <stdint.h>\n"
            "__constant__ int8_t c_lut[16];\n"
            "__global__ void k_div_ldc(const uint32_t* W, int* out, int n) {\n"
            "    int i = blockIdx.x * blockDim.x + threadIdx.x;\n"
            "    if (i >= n) return;\n"
            "    uint32_t q = W[i];\n"
            "    out[i] = (int)c_lut[q & 15u] + (int)c_lut[(q >> 4) & 15u];\n"
            "}\n"
            "__global__ void k_half_zero_k32(const uint32_t* A, const uint32_t* B, int32_t* C) {\n"
            "    int t = threadIdx.x;\n"
            "    uint32_t a0 = A[t], a1 = A[t + 32], b0 = B[t], z = 0u;\n"
            "    int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;\n"
            '    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "\n'
            '                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"\n'
            '                 : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)\n'
            '                 : "r"(a0), "r"(a1), "r"(z), "r"(z), "r"(b0), "r"(z),\n'
            '                   "r"(d0), "r"(d1), "r"(d2), "r"(d3));\n'
            "    C[t] = d0 + d1 + d2 + d3;\n"
            "}\n",
            encoding="utf-8",
        )
        bad_cubin = self.td / "bad_sass_rules.cubin"
        subprocess.check_call(["nvcc", "-O3", "-arch=sm_89", "-cubin", str(bad_cu), "-o", str(bad_cubin)])
        aud_json = self.td / "aud_bad_sass.json"
        res = run_diag("audit", "--binary", str(bad_cubin), "--out", str(aud_json), check=False)
        self.assertEqual(res.returncode, 2, f"Expected EXIT 2 warnings:\n{res.stdout}")
        ad = json.loads(aud_json.read_text(encoding="utf-8"))
        self.assertGreaterEqual(ad["summary"]["divergent_ldc_warning_count"], 1)
        self.assertGreaterEqual(ad["summary"]["half_zero_imma_k32_warning_count"], 1)
        kb_g = ad.get("kb_guidance") or []
        kb_all_ids = {p[k]["id"] for p in kb_g for k in ("anti", "win") if p.get(k)}
        self.assertIn("byte-perm-16entry-register-lut-and-packed-3bit-sign-fold", kb_all_ids)
        self.assertIn("split-k32-zero-half-mma-anti-and-adjacent-lane-half-load-prefetch", kb_all_ids)
        self.assertIn("KB ", res.stdout)

        # sass-verify no_divergent_ldc catches k_div_ldc
        sv_fail = run_diag("sass-verify", str(bad_cubin), "--kernel", "k_div_ldc", "--expect", "no_divergent_ldc", check=False)
        self.assertNotEqual(sv_fail.returncode, 0)

        # Clean table16 + native m16n8k16 MUST have 0 divergent LDC and 0 half-zero IMMA warnings
        clean_cu = self.td / "clean_sass_rules.cu"
        clean_cu.write_text(
            "#include <stdint.h>\n"
            "__global__ void k_clean_lut_k16(const uint32_t* W, const uint32_t* A, const uint32_t* B, int32_t* C, uint32_t t0, uint32_t t1) {\n"
            "    int t = threadIdx.x;\n"
            "    uint32_t w = __byte_perm(t0, t1, W[t]);\n"
            "    uint32_t a0 = A[t], a1 = A[t + 32], b0 = B[t];\n"
            "    int32_t d0 = (int32_t)w, d1 = 0, d2 = 0, d3 = 0;\n"
            '    asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "\n'
            '                 "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%8,%9,%10};"\n'
            '                 : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)\n'
            '                 : "r"(a0), "r"(a1), "r"(b0), "r"(d0), "r"(d1), "r"(d2), "r"(d3));\n'
            "    C[t] = d0 + d1 + d2 + d3;\n"
            "}\n",
            encoding="utf-8",
        )
        clean_cubin = self.td / "clean_sass_rules.cubin"
        subprocess.check_call(["nvcc", "-O3", "-arch=sm_89", "-cubin", str(clean_cu), "-o", str(clean_cubin)])
        aud_clean = self.td / "aud_clean_sass.json"
        res_c = run_diag("audit", "--binary", str(clean_cubin), "--out", str(aud_clean))
        self.assertEqual(res_c.returncode, 0, res_c.stdout)
        ac = json.loads(aud_clean.read_text(encoding="utf-8"))
        self.assertEqual(ac["summary"]["divergent_ldc_warning_count"], 0)
        self.assertEqual(ac["summary"]["half_zero_imma_k32_warning_count"], 0)
        sv_ok = run_diag("sass-verify", str(clean_cubin), "--expect", "no_divergent_ldc")
        self.assertEqual(sv_ok.returncode, 0, sv_ok.stdout)

    @unittest.skipUnless(shutil.which("nvcc") and shutil.which("cuobjdump"), "Requires nvcc + cuobjdump")
    def test_05_ptxas_matrix_surfaces_kb_pairs_on_spill(self) -> None:
        """ptxas-matrix failing with STACK > 0 MUST surface ANTI+WIN KB guidance (including anti-licm-volatile-lds)."""
        spill_cu = self.td / "spill_kb.cu"
        spill_cu.write_text(
            "#include <stdint.h>\n"
            "__global__ void __launch_bounds__(1024, 1) k_spill(const float* in, float* out, int n) {\n"
            "    float arr[68];\n"
            "    int t = threadIdx.x;\n"
            "    for (int i = 0; i < 68; ++i) arr[i] = in[(t + i * 1024) & (n - 1)];\n"
            "    float s = 0.0f;\n"
            "    for (int i = 0; i < 68; ++i) s += arr[(i * 7 + t) % 68];\n"
            "    out[t] = s;\n"
            "}\n",
            encoding="utf-8",
        )
        out_p = self.td / "ptxas_spill.json"
        res = run_diag("ptxas-matrix", str(spill_cu), "--archs", "sm_89", "--out", str(out_p), check=False)
        self.assertEqual(res.returncode, 1, res.stdout)
        pd = json.loads(out_p.read_text(encoding="utf-8"))
        kb_g = pd.get("kb_guidance") or []
        self.assertTrue(len(kb_g) >= 1, f"Expected kb_guidance on ptxas spill: {pd}")
        kb_ids = {p[k]["id"] for p in kb_g for k in ("anti", "win") if p.get(k)}
        self.assertTrue(
            "anti-licm-volatile-lds-and-hash-spill-barrier" in kb_ids
            or "register-cached-radix-topk-1024t-rf-spill-and-8bank-hist" in kb_ids,
            f"Expected spill KB recipes in {kb_ids}",
        )
        self.assertIn("KB ", res.stdout)

    def test_06_kb_signal_catalog_ids_all_exist_and_compact_manifest_shows_avoid(self) -> None:
        """Every recipe ID referenced by surface_kb_pairs_for_signals MUST exist in recipes-index.json and pair ANTI+WIN."""
        from gpu_diag_lib.kb_routing import SIGNAL_KB_PAIRS, surface_kb_pairs_for_signals
        from gpu_diag_lib.recipes_io import load_recipe_index

        recipes = load_recipe_index()
        by_id = {r["id"]: r for r in recipes}
        self.assertGreaterEqual(len(SIGNAL_KB_PAIRS), 12)
        for sig, spec in SIGNAL_KB_PAIRS.items():
            for role in ("anti", "win"):
                rid = spec.get(role)
                if rid:
                    self.assertIn(rid, by_id, f"Signal {sig} references unknown {role} recipe {rid!r}")
        pairs = surface_kb_pairs_for_signals(["AUDIT_DIVERGENT_LDC", "SYNC-08_INLINE_PTX_MISSING_EARLY_CLOBBER", "FAIAL_COST_BC_NONZERO"])
        self.assertEqual(len(pairs), 3)
        for p in pairs:
            self.assertTrue(p.get("anti") or p.get("win"))
            self.assertTrue(p.get("win"), f"Expected WIN fix alongside signal {p['signal']}")

        # Compact `show` on a manifest MUST display BOTH TRY: and AVOID: tags
        fake_man = self.td / "compact_man.json"
        fake_man.write_text(json.dumps({
            "kind": "manifest",
            "manifest_sha256": "deadbeef",
            "finding_count": 1,
            "grouped": True,
            "findings": [{
                "id": "F001",
                "severity": "HIGH",
                "impact_ms": 1.25,
                "category": "AUDIT_DIVERGENT_LDC",
                "title": "Divergent LDC c[3][R0]",
                "recommended_recipes": {
                    "try": ["byte-perm-16entry-register-lut-and-packed-3bit-sign-fold"],
                    "avoid": ["unaligned-q8-byte-load-storm-and-byte-perm-bit3-anti"],
                },
            }],
        }), encoding="utf-8")
        res_m = run_diag("show", str(fake_man))
        self.assertIn("TRY:byte-perm-16entry-register-lut-and-packed-3bit-sign-fold", res_m.stdout)
        self.assertIn("AVOID:unaligned-q8-byte-load-storm-and-byte-perm-bit3-anti", res_m.stdout)

    def test_07_hygiene_spill01_sync10_sync11_smem01_positive_negative_and_kb_guidance(self) -> None:
        """SPILL-01, SYNC-10, SYNC-11, and SMEM-01 MUST trigger on bad patterns, stay clean on fixes/opt-outs, and surface KB guidance."""
        bad_cu = self.td / "bad_4rules.cu"
        bad_cu.write_text(
            "#include <stdint.h>\n"
            "__device__ __noinline__ void helper_bad(const int* w, float acc[4][4]) {\n"
            "    acc[0][0] += (float)w[threadIdx.x];\n"
            "}\n"
            "__global__ void k_bad_all(const int* w, float* out) {\n"
            "    __shared__ float static_red[4];\n"
            "    extern __shared__ __align__(16) unsigned char raw[];\n"
            "    int lane = threadIdx.x & 31;\n"
            "    uint32_t sg = 0xFu << (lane & ~3u);\n"
            "    float v = (float)w[threadIdx.x];\n"
            "    v = fmaxf(v, __shfl_xor_sync(sg, v, 1));\n"
            '    asm volatile("bar.sync 1, 64;" ::: "memory");\n'
            "    float acc[4][4] = {};\n"
            "    helper_bad(w, acc);\n"
            "    static_red[threadIdx.x & 3] = v;\n"
            "    raw[threadIdx.x] = (unsigned char)acc[0][0];\n"
            "    out[threadIdx.x] = static_red[0] + (float)raw[0];\n"
            "}\n",
            encoding="utf-8",
        )
        out_bad = self.td / "hyg_bad4.json"
        run_diag("hygiene", str(bad_cu), "--no-dup-check", "--no-dead-helpers", "--out", str(out_bad), check=False)
        hb = json.loads(out_bad.read_text(encoding="utf-8"))
        rules_b = {v["rule"] for v in hb["violations"]}
        for expected_rule in (
            "SPILL-01_NOINLINE_OUTPARAM_ACC_ARRAY",
            "SYNC-10_BAR_SYNC_ALIGNED_HAZARD",
            "SYNC-11_NONUNIFORM_SUBGROUP_SHFL_MASK",
            "SMEM-01_STATIC_AND_EXTERN_SMEM_MISALIGN",
        ):
            self.assertIn(expected_rule, rules_b, f"Missing {expected_rule} in {rules_b}")
        kb_ids = {p[k]["id"] for p in (hb.get("kb_guidance") or []) for k in ("anti", "win") if p.get(k)}
        self.assertIn("anti-licm-volatile-lds-and-hash-spill-barrier", kb_ids)
        self.assertIn("cuda-syncthreads-syncwarp-its-and-named-barriers", kb_ids)

        clean_cu = self.td / "clean_4rules.cu"
        clean_cu.write_text(
            "#include <stdint.h>\n"
            "struct Acc4 { float v[4][4]; };\n"
            "__device__ __noinline__ Acc4 helper_good(const int* w) {\n"
            "    Acc4 a = {};\n"
            "    a.v[0][0] = (float)w[threadIdx.x];\n"
            "    return a;\n"
            "}\n"
            "__global__ void k_clean_all(const int* w, float* out) {\n"
            "    __shared__ float static_red[4];\n"
            "    extern __shared__ __align__(128) unsigned char raw[];\n"
            "    int lane = threadIdx.x & 31;\n"
            "    uint32_t sg = 0xFu << (lane & ~3u);\n"
            "    float v = (float)w[threadIdx.x];\n"
            "    if (__activemask() == 0xffffffffu) {\n"
            "        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));\n"
            "    } else {\n"
            "        v = fmaxf(v, __shfl_xor_sync(sg, v, 1));\n"
            "    }\n"
            '    asm volatile("barrier.sync 1, 64;" ::: "memory");\n'
            "    Acc4 acc = helper_good(w);\n"
            "    static_red[threadIdx.x & 3] = v;\n"
            "    raw[threadIdx.x] = (unsigned char)acc.v[0][0];\n"
            "    out[threadIdx.x] = static_red[0] + (float)raw[0];\n"
            "}\n",
            encoding="utf-8",
        )
        out_clean = self.td / "hyg_clean4.json"
        run_diag("hygiene", str(clean_cu), "--no-dup-check", "--no-dead-helpers", "--out", str(out_clean), check=False)
        hc = json.loads(out_clean.read_text(encoding="utf-8"))
        rules_c = {v["rule"] for v in hc["violations"]}
        for forbidden_rule in (
            "SPILL-01_NOINLINE_OUTPARAM_ACC_ARRAY",
            "SYNC-10_BAR_SYNC_ALIGNED_HAZARD",
            "SYNC-11_NONUNIFORM_SUBGROUP_SHFL_MASK",
            "SMEM-01_STATIC_AND_EXTERN_SMEM_MISALIGN",
        ):
            self.assertNotIn(forbidden_rule, rules_c, f"False positive {forbidden_rule} on clean code: {hc['violations']}")

        optout_cu = self.td / "optout_4rules.cu"
        optout_cu.write_text(
            "#include <stdint.h>\n"
            "// OUTPARAM_ACC_OK(reason=cold_diagnostic_helper_verified_0_spills)\n"
            "__device__ __noinline__ void helper_opt(const int* w, float acc[4][4]) {\n"
            "    acc[0][0] += (float)w[threadIdx.x];\n"
            "}\n"
            "__global__ void k_opt_all(const int* w, float* out) {\n"
            "    // SMEM_SHIFT_OK(reason=static_smem_is_exact_32b_multiple)\n"
            "    __shared__ float static_red[8];\n"
            "    extern __shared__ __align__(16) unsigned char raw[];\n"
            "    int lane = threadIdx.x & 31;\n"
            "    uint32_t sg = 0xFu << (lane & ~3u);\n"
            "    float v = (float)w[threadIdx.x];\n"
            "    // SUBGROUP_MASK_OK(reason=tail_only_partial_warp_kernel)\n"
            "    v = fmaxf(v, __shfl_xor_sync(sg, v, 1));\n"
            "    // BAR_SYNC_ALIGNED_OK(reason=converged_warps_proved_by_synccheck)\n"
            '    asm volatile("bar.sync 1, 64;" ::: "memory");\n'
            "    float acc[4][4] = {};\n"
            "    helper_opt(w, acc);\n"
            "    static_red[threadIdx.x & 7] = v;\n"
            "    raw[threadIdx.x] = (unsigned char)acc[0][0];\n"
            "    out[threadIdx.x] = static_red[0] + (float)raw[0];\n"
            "}\n",
            encoding="utf-8",
        )
        out_opt = self.td / "hyg_opt4.json"
        run_diag("hygiene", str(optout_cu), "--no-dup-check", "--no-dead-helpers", "--out", str(out_opt), check=False)
        ho = json.loads(out_opt.read_text(encoding="utf-8"))
        rules_o = {v["rule"] for v in ho["violations"]}
        for forbidden_rule in (
            "SPILL-01_NOINLINE_OUTPARAM_ACC_ARRAY",
            "SYNC-10_BAR_SYNC_ALIGNED_HAZARD",
            "SYNC-11_NONUNIFORM_SUBGROUP_SHFL_MASK",
            "SMEM-01_STATIC_AND_EXTERN_SMEM_MISALIGN",
        ):
            self.assertNotIn(forbidden_rule, rules_o, f"Opt-out failed to suppress {forbidden_rule}: {ho['violations']}")

    def test_08_kb_lint_hybrid_duplicate_detector_and_check_card(self) -> None:
        """Pure-stdlib 3-signal KB duplicate detector MUST fail closed on literal/numeric duplicates and pass on genuinely novel cards."""
        # 1. Paraphrased duplicate of an existing card sharing key terms + hex/decimal fingerprints -> FAIL (exit 1)
        dup_draft = self.td / "draft-duplicate-bytesum.md"
        dup_draft.write_text(
            "# `draft-duplicate-bytesum`\n\n"
            "- **Op:** `gemv.quant`\n"
            "- **Bottleneck:** `compute-bound`\n"
            "- **Backend:** `cuda`\n"
            "- **Verdict:** `WIN`\n"
            "- **Source:** `kb`\n"
            "- **Hook:** Algebraic byte-sum codebook `p = x * 0x83DCD12Du` fused into `dp4a.u32.s32(p, splat(v), acc)` with dual-limb `q2 = q / 254` tightens rel-L2 `583.4x` (`5.339e-3 -> 9.150e-6`) and `dp4a.u32.u32(p, 0x01010101u, 0x6400u)` injects into FP16 `1024.0`.\n\n"
            "## Mechanism & Math\n"
            "Uses `0x83DCD12D`, `0x6400u`, `0x01010101u`, `147.7`, `-10.39`, `dp4a.u32.s32`, and `q2 = q / 254` dual-limb residual int8.\n\n"
            "## Actionable Rule\n"
            "Use `dp4a.u32.u32` for `0x6400u` and `dp4a.u32.s32` for `p * splat(v)`.\n",
            encoding="utf-8",
        )
        out_dup = self.td / "kbl_dup.json"
        r_dup = run_diag("kb-lint", "--check-card", str(dup_draft), "--out", str(out_dup), check=False)
        self.assertEqual(r_dup.returncode, 1, f"Expected DUPLICATE_KB_RECIPE failure:\n{r_dup.stdout}")
        dd = json.loads(out_dup.read_text(encoding="utf-8"))
        self.assertGreaterEqual(dd["stats"]["hard_duplicates"], 1)
        self.assertTrue(any("DUPLICATE_KB_RECIPE" in e for e in dd["errors"]))

        # 2. Genuinely novel card with distinct mechanism/constants -> PASS (exit 0) and report top-5 nearest neighbors
        novel_draft = self.td / "draft-novel-photonic-interconnect-calibration.md"
        novel_draft.write_text(
            "# `draft-novel-photonic-interconnect-calibration`\n\n"
            "- **Op:** `comm.allreduce`\n"
            "- **Bottleneck:** `io-bandwidth`\n"
            "- **Backend:** `cuda`\n"
            "- **Verdict:** `CONDITIONAL`\n"
            "- **Source:** `kb`\n"
            "- **Hook:** Silicon-photonic wavelength-division multiplexing thermal ring-resonator recalibration windows require sub-microsecond telemetry quiescing.\n\n"
            "## Mechanism & Math\n"
            "Optical micro-ring modulators drift with die temperature; scheduling telemetry pauses during barrier slack avoids optical bit-error spikes.\n\n"
            "## Actionable Rule\n"
            "Align photonic thermal trim pulses to collective sync boundaries.\n",
            encoding="utf-8",
        )
        out_nov = self.td / "kbl_nov.json"
        r_nov = run_diag("kb-lint", "--check-card", str(novel_draft), "--out", str(out_nov), check=False)
        self.assertEqual(r_nov.returncode, 0, f"Unexpected failure on novel draft:\n{r_nov.stdout}")
        dn = json.loads(out_nov.read_text(encoding="utf-8"))
        self.assertEqual(dn["stats"]["hard_duplicates"], 0)
        self.assertEqual(len(dn["duplicate_audit"]["candidate_matches"]), 5)


if __name__ == "__main__":
    unittest.main()

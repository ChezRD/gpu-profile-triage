"""Domain test module: TriageCoverageTests."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
import unittest

from tests.helpers import (
    DIAG,
    GpuDiagTestCase,
    SKILL_DIR,
    _detect_local_gpu_arch,
    _docker_daemon_ok,
    _has_cuobjdump_backend,
    run_diag,
)


class TriageCoverageTests(GpuDiagTestCase):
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

    @unittest.skipUnless(_docker_daemon_ok(), "Requires Docker daemon")
    def test_25b_faial_template_shfl_live(self) -> None:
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

    @unittest.skipUnless(shutil.which("nvcc") and shutil.which("compute-sanitizer"), "Requires nvcc + compute-sanitizer")
    def test_25c_ptxas_and_sanitize_clean_live(self) -> None:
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
        if not gpu_arch:
            self.skipTest("No live NVIDIA GPU detected for compute-sanitizer half")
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
        for p in (pm_j, san_j):
            rs = run_diag("show", str(p))
            self.assertGreater(len(rs.stdout.strip()), 10)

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
        p_sa.write_text(json.dumps({
            "kind": "sanitize", "passed": True, "total_errors": 0,
            "tools": {"memcheck": {}, "initcheck": {}, "racecheck": {}, "synccheck": {}},
        }), encoding="utf-8")
        p_df.write_text(json.dumps({"kind": "diff_matrix", "passed": True}), encoding="utf-8")
        p_cv.write_text(json.dumps({"kind": "coverage", "passed": True, "errors": []}), encoding="utf-8")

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

    @unittest.skipUnless(shutil.which("nvcc") and _has_cuobjdump_backend(), "Requires nvcc + cuobjdump (host or Docker)")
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
        p_sa.write_text(json.dumps({
            "kind": "sanitize", "passed": True, "total_errors": 0,
            "tools": {"memcheck": {}, "initcheck": {}, "racecheck": {}, "synccheck": {}},
        }), encoding="utf-8")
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

    @unittest.skipUnless(shutil.which("nvcc") and _has_cuobjdump_backend(), "Requires nvcc + cuobjdump (host or Docker)")
    def test_55b_mufu_offload_severity_live_binary(self) -> None:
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
        skill_root = SKILL_DIR
        levers_txt = (skill_root / "references" / "gpu-autonomy-and-levers.md").read_text(encoding="utf-8")
        for tok in ("Attention Verification Checklist", "1-READ KV", "*d_pos_ptr", "part_ml[split][head]", "sel_cnt = -1", "Zero legacy non-Split-KV"):
            self.assertIn(tok, levers_txt, f"Missing `{tok}` in gpu-autonomy-and-levers.md")
        skill_txt = (skill_root / "SKILL.md").read_text(encoding="utf-8")
        self.assertIn("--short-prompt-long-decode", skill_txt)

    def test_88_triage_microkernel_defer_ncu_continuity_roofline_opfilter_and_firstlaunch(self) -> None:
        """Verify all 6 portable triage/coverage/advise mechanisms:
        1) Micro-kernels (<30us, SM_STARVED only) downgrade to MEDIUM and allow PROVEN_FLOOR.
        2) DEFER_NON_HOT requires replaced_by + e2e_share_pct in [0,5] and avoids EXCESSIVE_ACCEPT_TRADEOFF.
        3) NCU coverage continuity forbids silently dropping --ncu after open HIGH NCU defects.
        4) NCU-only triage computes per-kernel roofline headroom + rejects <50% ceiling ACCEPT_TRADEOFF without roofline proof.
        5) advise filters out schema `speculative` recipes for unrelated kernel-level microarch findings.
        6) NCU_TINY_FIRST_LAUNCH_SUSPECT catches dur>=30us, grid<=8, waves<0.25, low SOL purely from hardware telemetry (zero kernel-name regex).
        """
        import gpu_diag as gd  # noqa: PLC0415

        # (6) Pure hardware-physics NCU_TINY_FIRST_LAUNCH_SUSPECT on arbitrary kernel name (no name regex!)
        k_sp1 = {
            "short_name": "k_matrix_tile_solver<4>",
            "duration_us": 1474.0,
            "grid_blocks": 4,
            "metrics": {
                "launch__waves_per_multiprocessor": 0.06,
                "gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed": 19.0,
                "sm__throughput.avg.pct_of_peak_sustained_elapsed": 12.0,
                "sm__pipe_tensor_cycles_active_v2.avg.pct_of_peak_sustained_active": 0.0,
            },
        }
        d_sp1 = gd._classify_ncu_kernel(k_sp1)
        self.assertTrue(any(d["pattern"] == "NCU_TINY_FIRST_LAUNCH_SUSPECT" for d in d_sp1), d_sp1)
        # Boundary 6a: Tiny utility kernel (<30 us) MUST NOT trigger NCU_TINY_FIRST_LAUNCH_SUSPECT
        k_tiny = {
            "short_name": "k_argmax_f32",
            "duration_us": 16.7,
            "grid_blocks": 1,
            "metrics": {
                "launch__waves_per_multiprocessor": 0.03,
                "gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed": 8.0,
                "sm__throughput.avg.pct_of_peak_sustained_elapsed": 4.0,
            },
        }
        self.assertFalse(any(d["pattern"] == "NCU_TINY_FIRST_LAUNCH_SUSPECT" for d in gd._classify_ncu_kernel(k_tiny)))
        # Boundary 6b: Small grid saturating DRAM (>=50%) MUST NOT trigger NCU_TINY_FIRST_LAUNCH_SUSPECT
        k_sat = {
            "short_name": "k_small_grid_saturated",
            "duration_us": 120.0,
            "grid_blocks": 4,
            "metrics": {
                "launch__waves_per_multiprocessor": 0.12,
                "gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed": 65.0,
                "sm__throughput.avg.pct_of_peak_sustained_elapsed": 20.0,
            },
        }
        self.assertFalse(any(d["pattern"] == "NCU_TINY_FIRST_LAUNCH_SUSPECT" for d in gd._classify_ncu_kernel(k_sat)))

        # Build a portable NCU JSON with:
        # - k_argmax_f32 (16.7 us micro-kernel, SM_STARVED only) -> MEDIUM + PROVEN_FLOOR allowed
        # - k_micro_spill (18.0 us micro-kernel WITH hard defect SPILL_BOUND) -> stays HIGH, rejects PROVEN_FLOOR!
        # - k_attn_decode_legacy (14600 us legacy alternative, 18% DRAM) -> HIGH, defer via DEFER_NON_HOT
        # - k_moe_grouped_gemm (420 us active, TC=4.4% / DRAM=21%) -> HIGH, LOCAL_OPTIMUM rejects ACCEPT_TRADEOFF without roofline proof
        ncu_j = self.td / "diag_ncu_88.json"
        ncu_j.write_text(json.dumps({
            "kind": "ncu",
            "source": "bench_custom.ncu-repz",
            "kernel_count": 4,
            "kernels": [
                {
                    "short_name": "k_argmax_f32",
                    "headline": {"duration_us": 16.7, "sm_pct": 4.0, "dram_pct": 8.0, "waves_per_sm": 0.03},
                    "diagnoses": [{"pattern": "SM_STARVED", "severity": "HIGH", "evidence": "grid=1, waves=0.03"}],
                    "ncu_rules": [{"rule": "LaunchConfiguration", "est_speedup_pct": 90.0}],
                },
                {
                    "short_name": "k_micro_spill",
                    "headline": {"duration_us": 18.0, "sm_pct": 12.0, "dram_pct": 15.0, "waves_per_sm": 0.06},
                    "diagnoses": [{"pattern": "SPILL_BOUND", "severity": "HIGH", "evidence": "local_st=128"}],
                    "ncu_rules": [],
                },
                {
                    "short_name": "k_attn_decode_legacy",
                    "headline": {"duration_us": 14600.0, "sm_pct": 14.0, "dram_pct": 18.0, "waves_per_sm": 0.12},
                    "diagnoses": [{"pattern": "SM_STARVED", "severity": "HIGH", "evidence": "grid=8, waves=0.12"}],
                    "ncu_rules": [],
                },
                {
                    "short_name": "k_moe_grouped_gemm",
                    "headline": {"duration_us": 420.0, "sm_pct": 18.0, "dram_pct": 21.0, "tensor_pct": 4.4, "waves_per_sm": 1.0},
                    "diagnoses": [{"pattern": "MEMORY_LATENCY_BOUND", "severity": "HIGH", "evidence": "long_sb=45.8%"}],
                    "ncu_rules": [],
                },
            ],
        }), encoding="utf-8")

        out_tr = self.td / "triage_88"
        r_tr = run_diag("triage", "--ncu", str(ncu_j), "--out-dir", str(out_tr), "--read-recipes", "0")
        self.assertEqual(r_tr.returncode, 0, r_tr.stdout + r_tr.stderr)

        # (4a) NCU-only triage MUST produce non-null diag_headroom.json with mode=ncu_only
        hr_p = out_tr / "diag_headroom.json"
        self.assertTrue(hr_p.is_file(), "NCU-only triage must write diag_headroom.json")
        hr = json.loads(hr_p.read_text(encoding="utf-8"))
        self.assertEqual(hr["mode"], "ncu_only")
        self.assertEqual(hr["verdict"], "CONTINUE")
        self.assertTrue(hr["local_optimum_kernels"], hr)

        # (1a) Micro-kernel k_argmax_f32 downgraded to MEDIUM with micro_kernel_floor;
        #      k_micro_spill (<30us WITH hard SPILL_BOUND) MUST remain HIGH with NO micro_kernel_floor!
        mf_p = out_tr / "diag_manifest.json"
        mf = json.loads(mf_p.read_text(encoding="utf-8"))
        by_k = {f["evidence"]["kernel"]: f for f in mf["findings"]}
        self.assertEqual(by_k["k_argmax_f32"]["severity"], "MEDIUM")
        self.assertIn("micro_kernel_floor", by_k["k_argmax_f32"]["evidence"])
        self.assertEqual(by_k["k_micro_spill"]["severity"], "HIGH")
        self.assertNotIn("micro_kernel_floor", by_k["k_micro_spill"]["evidence"])
        self.assertFalse(mf["ncu_omitted"])

        # (5) advise MUST NOT recommend schema `speculative` recipes for k_attn_decode_legacy or k_argmax_f32
        adv = json.loads((out_tr / "diag_advice.json").read_text(encoding="utf-8"))
        for rec_entry in adv["recommendations"]:
            for tr_r in rec_entry["try_recipes"]:
                self.assertNotIn("speculative", str(tr_r.get("op") or "").lower(), tr_r)

        def _base_ok_disps() -> list[dict[str, object]]:
            return [
                {
                    "id": by_k["k_argmax_f32"]["id"], "actual_ms": 0.017, "loss_ms": 0.0,
                    "verdict": "PROVEN_FLOOR", "floor_formula": "16.7 us <= 2.5 * 8.0 us launch floor",
                    "root_cause": "1-CTA argmax at launch floor", "evidence": "NCU 16.7 us",
                },
                {
                    "id": by_k["k_micro_spill"]["id"], "actual_ms": 0.018, "loss_ms": 0.01,
                    "verdict": "FIX_NOW", "plan_item": "Eliminate local_st=128 register spill",
                    "root_cause": "register spill in micro-kernel", "evidence": "NCU local_st=128",
                },
                {
                    "id": by_k["k_attn_decode_legacy"]["id"], "actual_ms": 14.6, "loss_ms": 0.0,
                    "verdict": "DEFER_NON_HOT", "replaced_by": "k_attn_decode_v2", "e2e_share_pct": 0.0,
                    "root_cause": "legacy reference kernel replaced by v2", "evidence": "e2e_share=0%",
                },
                {
                    "id": by_k["k_moe_grouped_gemm"]["id"], "actual_ms": 0.42, "loss_ms": 0.3,
                    "verdict": "FIX_NOW", "plan_item": "Stage epilogue stores in SMEM to lift sparse store 1.9/32B -> 32/32B",
                    "root_cause": "long_scoreboard=45.8% and TC=4.4%", "evidence": "NCU 420 us TC=4.4%",
                },
            ]

        # (4b) ACCEPT_TRADEOFF without absolute roofline proof on <50% ceiling kernel MUST be rejected via CLI!
        d_local_opt = _base_ok_disps()
        d_local_opt[3] = {
            "id": by_k["k_moe_grouped_gemm"]["id"], "actual_ms": 0.42, "loss_ms": 0.3,
            "verdict": "ACCEPT_TRADEOFF",
            "root_cause": "grouped GEMM is 5.1x faster than fallback baseline across M=8..24",
            "evidence": "NCU 420 us TC=4.4%",
        }
        resp_bad = self.td / "resp_bad_88.json"
        resp_bad.write_text(json.dumps({"manifest_sha256": mf["manifest_sha256"], "dispositions": d_local_opt}), encoding="utf-8")
        r_bad = run_diag("check-coverage", str(mf_p), str(resp_bad), "--headroom", str(hr_p), check=False)
        self.assertEqual(r_bad.returncode, 1)
        self.assertIn("LOCAL_OPTIMUM_REJECTED", r_bad.stdout)

        # (2b) Negative boundaries for DEFER_NON_HOT: missing replaced_by & e2e_share_pct > 5 MUST FAIL CLOSED!
        for mut_label, mut_fn, exp_tok in (
            ("missing_replaced_by", lambda ds: ds[2].update({"replaced_by": ""}), "replaced_by"),
            ("share_gt_5", lambda ds: ds[2].update({"e2e_share_pct": 6.0}), "e2e_share_pct"),
            ("micro_spill_floor", lambda ds: ds[1].update({"verdict": "PROVEN_FLOOR", "floor_formula": "18 us <= 20 us"}), "PROVEN_FLOOR` rejected"),
        ):
            ds_m = _base_ok_disps()
            mut_fn(ds_m)
            rp_m = self.td / f"resp_{mut_label}.json"
            rp_m.write_text(json.dumps({"manifest_sha256": mf["manifest_sha256"], "dispositions": ds_m}), encoding="utf-8")
            r_m = run_diag("check-coverage", str(mf_p), str(rp_m), "--headroom", str(hr_p), check=False)
            self.assertEqual(r_m.returncode, 1, f"{mut_label} should fail closed:\n{r_m.stdout}")
            self.assertIn(exp_tok, r_m.stdout, f"{mut_label}: {r_m.stdout}")

        # (1b + 2a) Valid response passes via CLI!
        resp_ok = self.td / "resp_ok_88.json"
        resp_ok.write_text(json.dumps({"manifest_sha256": mf["manifest_sha256"], "dispositions": _base_ok_disps()}), encoding="utf-8")
        cov_ok_p = self.td / "cov_ok_88.json"
        r_ok = run_diag("check-coverage", str(mf_p), str(resp_ok), "--headroom", str(hr_p), "--out", str(cov_ok_p), check=False)
        self.assertEqual(r_ok.returncode, 0, r_ok.stdout + r_ok.stderr)
        cov_ok = json.loads(cov_ok_p.read_text(encoding="utf-8"))
        self.assertEqual(cov_ok["summary"]["verdict_counts"].get("DEFER_NON_HOT"), 1)
        self.assertEqual(cov_ok["summary"]["verdict_counts"].get("PROVEN_FLOOR"), 1)
        self.assertFalse(cov_ok["summary"]["ncu_omitted"])

        # (7) NCU-only headroom display/reason MUST NOT print `Ref=None`, `GPU-Busy=None%`, or `GPU-busy >= 97%`,
        #     AND MoE grouped kernels must classify as `moe.grouped` (ranking MoE recipes above `flat-k16b`).
        r_show_adv = run_diag("show", str(out_tr / "diag_advice.json"), "--full")
        self.assertNotIn("Ref=None", r_show_adv.stdout)
        self.assertNotIn("GPU-Busy=None%", r_show_adv.stdout)
        self.assertNotIn("GPU-busy >= 97%", r_show_adv.stdout)
        self.assertIn("ncu-only", r_show_adv.stdout.lower())
        self.assertIn("Below-50% Ceiling", r_show_adv.stdout)

        adv_data = json.loads((out_tr / "diag_advice.json").read_text(encoding="utf-8"))
        self.assertNotIn("GPU-busy >= 97%", adv_data["decision_reason"])
        self.assertIn("NCU-ONLY", adv_data["decision_reason"])
        chk_ops = [c["op"] for c in adv_data.get("hot_op_checklists", [])]
        self.assertIn("moe.grouped", chk_ops, f"MoE grouped kernel must bind moe.grouped op class: {chk_ops}")
        plan_ids = [p["id"] for p in adv_data.get("top_action_plan", [])]
        self.assertIn("moe-masked-grouped-gemm-block-m-by-expected-m", plan_ids[:5], plan_ids[:6])
        self.assertIn("moe-warp-match-aggregated-routing-atomics", plan_ids[:5], plan_ids[:6])
        self.assertNotIn("flat-k16b-zero-swizzle-weight-layout-orthogonal-gemv-and-imma", plan_ids[:5])

        # (3a) NCU coverage continuity via same-dir overwrite + explicit `--prev-manifest` CLI flag
        mf_prev_copy = self.td / "mf_prev_with_ncu.json"
        mf_prev_copy.write_text(mf_p.read_text(encoding="utf-8"), encoding="utf-8")
        aud_j = self.td / "diag_aud_88.json"
        aud_j.write_text(json.dumps({
            "kind": "audit", "binary": "/fake/bench_bin", "pure_int_gate_passed": True,
            "binary_spills": [], "fp_materialization_errors": [], "source_ban_hits": [],
            "mufu_offload_warnings": [], "imad_wide_hi_warnings": [], "smem_byte_wide_warnings": [],
            "summary": {"binary_spill_count": 0},
        }), encoding="utf-8")
        r_drop = run_diag("triage", "--audit", str(aud_j), "--out-dir", str(out_tr), "--read-recipes", "0")
        self.assertEqual(r_drop.returncode, 0, r_drop.stdout + r_drop.stderr)
        mf_drop = json.loads(mf_p.read_text(encoding="utf-8"))
        self.assertTrue(mf_drop["ncu_omitted"])
        self.assertEqual(mf_drop.get("prior_open_high_ncu_count"), 3)
        resp_empty = self.td / "resp_empty_88.json"
        resp_empty.write_text(json.dumps({"manifest_sha256": mf_drop["manifest_sha256"], "dispositions": []}), encoding="utf-8")
        r_cov_drop = run_diag("check-coverage", str(mf_p), str(resp_empty), check=False)
        self.assertEqual(r_cov_drop.returncode, 1)
        self.assertIn("NCU_COVERAGE_DROPPED", r_cov_drop.stdout)

        # (3b) Fresh audit-only triage in a NEW dir + `--prev-manifest` CLI flag MUST ALSO fail with NCU_COVERAGE_DROPPED,
        #      AND proof-packet MUST reject a coverage report where `ncu_omitted=true`!
        out_fresh = self.td / "triage_fresh_no_ncu"
        run_diag("triage", "--audit", str(aud_j), "--out-dir", str(out_fresh), "--read-recipes", "0")
        mf_fresh_p = out_fresh / "diag_manifest.json"
        mf_fresh = json.loads(mf_fresh_p.read_text(encoding="utf-8"))
        resp_fresh = self.td / "resp_fresh.json"
        resp_fresh.write_text(json.dumps({"manifest_sha256": mf_fresh["manifest_sha256"], "dispositions": []}), encoding="utf-8")
        r_prev_cli = run_diag("check-coverage", str(mf_fresh_p), str(resp_fresh), "--prev-manifest", str(mf_prev_copy), check=False)
        self.assertEqual(r_prev_cli.returncode, 1)
        self.assertIn("NCU_COVERAGE_DROPPED", r_prev_cli.stdout)

        cov_omitted_p = self.td / "cov_omitted.json"
        run_diag("check-coverage", str(mf_fresh_p), str(resp_fresh), "--out", str(cov_omitted_p))
        pp_out = self.td / "proof_omitted.json"
        r_pp = run_diag("proof-packet", "--workload", "test", "--claim", "test", "--coverage", str(cov_omitted_p), "--out", str(pp_out), "--strict", check=False)
        self.assertEqual(r_pp.returncode, 1)
        pp_data = json.loads(pp_out.read_text(encoding="utf-8"))
        cov_gate = next(g for g in pp_data["gates"] if g["name"] == "triage_coverage_100pct")
        self.assertFalse(cov_gate["passed"])
        self.assertIn("ncu_omitted=True", cov_gate["detail"])

        # (2c) DEFER_NON_HOT MUST be rejected on hard defect category AUDIT_SPILL!
        aud_spill = self.td / "diag_aud_spill.json"
        aud_spill.write_text(json.dumps({
            "kind": "audit", "binary": "/fake/bin", "pure_int_gate_passed": False,
            "binary_spills": [{"symbol": "k_sp", "display_name": "k_sp", "reg": 64, "stack": 32, "local": 0}],
            "fp_materialization_errors": [], "source_ban_hits": [],
            "mufu_offload_warnings": [], "imad_wide_hi_warnings": [], "smem_byte_wide_warnings": [],
            "summary": {"binary_spill_count": 1},
        }), encoding="utf-8")
        mf_sp_p = self.td / "mf_sp.json"
        run_diag("manifest", "--audit", str(aud_spill), "--out", str(mf_sp_p))
        mf_sp = json.loads(mf_sp_p.read_text(encoding="utf-8"))
        resp_sp = self.td / "resp_sp_defer.json"
        resp_sp.write_text(json.dumps({
            "manifest_sha256": mf_sp["manifest_sha256"],
            "dispositions": [{
                "id": "F001", "actual_ms": 0.0, "loss_ms": 0.0,
                "verdict": "DEFER_NON_HOT", "replaced_by": "k_other", "e2e_share_pct": 0.0,
                "root_cause": "trying to defer a binary spill", "evidence": "STACK=32B",
            }],
        }), encoding="utf-8")
        r_sp = run_diag("check-coverage", str(mf_sp_p), str(resp_sp), check=False)
        self.assertEqual(r_sp.returncode, 1)
        self.assertIn("DEFER_NON_HOT` is FORBIDDEN", r_sp.stdout)

    def test_proof_packet_rejects_faial_report_with_cost_warnings(self) -> None:
        sys.path.insert(0, str(DIAG.parent))
        from gpu_diag_lib.proof_packet import build_proof_packet

        fa_p = self.td / "faial_with_cw.json"
        fa_p.write_text(
            json.dumps({
                "kind": "faial",
                "mode": "all",
                "passed": True,
                "cost_warning_count": 1,
                "cost_warnings": ["FAIAL_COST_BC_NONZERO: k_gemm has proven exact bank conflicts (cost=15)"],
                "kernels_analyzed": ["k_gemm"],
                "failures": [],
            }),
            encoding="utf-8",
        )
        pkt = build_proof_packet(
            workload="w",
            claim="c",
            faial_path=fa_p,
            git_override={"repo_root": "/tmp", "commit_sha": "abc1234", "branch": "main", "dirty": False},
        )
        fa_gate = next(g for g in pkt["gates"] if g["name"] == "faial_formal_drf")
        self.assertFalse(fa_gate["passed"], msg=f"faial_formal_drf wrongly passed with cost_warning_count=1: {fa_gate}")
        self.assertTrue(any("faial_formal_drf" in np for np in pkt["not_proven"]))

    def test_check_coverage_mufu_accept_tradeoff_respects_tradeoff_proof_with_single_error(self) -> None:
        sys.path.insert(0, str(DIAG.parent))
        from gpu_diag_lib.coverage_gate import check_coverage
        from gpu_diag_lib.parsing import sha256_canonical

        findings = [{
            "id": "F001",
            "category": "AUDIT_SFU_MUFU_OFFLOAD",
            "severity": "HIGH",
            "impact_ms": 4.2,
            "title": "SASS SFU/MUFU offload candidates (1 kernels; MUFU.EX2)",
            "evidence": {"hot_match_count": 1, "kernel_count": 1},
        }]
        sha = sha256_canonical(findings)
        mf = self.td / "mf_mufu.json"
        mf.write_text(json.dumps({"kind": "manifest", "manifest_sha256": sha, "findings": findings, "sources": {"ncu": "x.json"}}), encoding="utf-8")

        resp_ok = self.td / "resp_mufu_ok.json"
        resp_ok.write_text(json.dumps({
            "manifest_sha256": sha,
            "dispositions": [{
                "id": "F001",
                "verdict": "ACCEPT_TRADEOFF",
                "root_cause": "SFU pipeline not saturated",
                "tradeoff_proof": "NCU xu_pipe=1.8%, stall_mio=0.4%, ablation +0.3 us",
                "evidence": "ncu_report.json",
            }],
        }), encoding="utf-8")
        ok, errs, _ = check_coverage(mf, resp_ok)
        self.assertTrue(ok, msg=f"Valid tradeoff_proof on AUDIT_SFU_MUFU_OFFLOAD wrongly rejected: {errs}")

        resp_bad = self.td / "resp_mufu_bad.json"
        resp_bad.write_text(json.dumps({
            "manifest_sha256": sha,
            "dispositions": [{
                "id": "F001",
                "verdict": "ACCEPT_TRADEOFF",
                "root_cause": "kernel is memory bound",
                "tradeoff_proof": "DRAM=85%",
                "evidence": "ncu_report.json",
            }],
        }), encoding="utf-8")
        ok_b, errs_b, _ = check_coverage(mf, resp_bad)
        self.assertFalse(ok_b)
        mufu_errs = [e for e in errs_b if "AUDIT_SFU_MUFU_OFFLOAD" in e]
        self.assertEqual(len(mufu_errs), 1, msg=f"Expected 1 consistent error, got {len(mufu_errs)}: {mufu_errs}")

    def test_check_coverage_forbids_proven_floor_on_smem_byte_wide_access(self) -> None:
        sys.path.insert(0, str(DIAG.parent))
        from gpu_diag_lib.coverage_gate import check_coverage
        from gpu_diag_lib.parsing import sha256_canonical

        findings = [{
            "id": "F001",
            "category": "AUDIT_SMEM_BYTE_WIDE_ACCESS",
            "severity": "HIGH",
            "impact_ms": 2.5,
            "title": "Byte-wide SMEM LDS.S8/U8/STS.U8 accesses (1 kernel(s)): k_foo(LDS8=16,STS8=8)",
            "evidence": {"kernels": [{"symbol": "k_foo", "lds_byte_ops": 16, "sts_byte_ops": 8}]},
        }]
        sha = sha256_canonical(findings)
        mf = self.td / "mf_bw.json"
        mf.write_text(json.dumps({"kind": "manifest", "manifest_sha256": sha, "findings": findings, "sources": {"ncu": "x.json"}}), encoding="utf-8")
        resp = self.td / "resp_bw.json"
        resp.write_text(json.dumps({
            "manifest_sha256": sha,
            "dispositions": [{
                "id": "F001",
                "verdict": "PROVEN_FLOOR",
                "root_cause": "byte wide floor",
                "floor_formula": "128 MB / 256 GB/s = 0.5 ms",
                "evidence": "audit.json",
            }],
        }), encoding="utf-8")
        ok, errs, _ = check_coverage(mf, resp)
        self.assertFalse(ok, msg="PROVEN_FLOOR wrongly accepted on AUDIT_SMEM_BYTE_WIDE_ACCESS!")
        self.assertTrue(any("AUDIT_SMEM_BYTE_WIDE_ACCESS" in e for e in errs), msg=str(errs))

    def test_manifest_smem_byte_wide_access_carries_matched_nsys_impact_ms(self) -> None:
        sys.path.insert(0, str(DIAG.parent))
        from gpu_diag_lib.triage_manifest import build_manifest

        nsys_stub = {
            "summary": {"gpu_idle_ms": 0.1, "h2d_calls": 0, "d2h_calls": 0, "pageable_memcpy_calls": 0},
            "kernels": [{"short_name": "k_hot_bw", "total_ms": 14.5, "pct_kernel_time": 45.0, "calls": 100, "avg_us": 145.0, "grid_max": 32, "block_threads": 128, "regs": 64, "flags": []}],
        }
        audit_stub = {
            "smem_byte_wide_warnings": [{"symbol": "k_hot_bw", "display_name": "k_hot_bw", "lds_byte_ops": 32, "sts_byte_ops": 16, "advice": "pack"}],
        }
        mf = build_manifest(nsys_data=nsys_stub, audit_data=audit_stub)
        bw_f = next(f for f in mf["findings"] if f["category"] == "AUDIT_SMEM_BYTE_WIDE_ACCESS")
        self.assertGreater(bw_f["impact_ms"], 10.0, msg=f"AUDIT_SMEM_BYTE_WIDE_ACCESS impact_ms stayed 0.0: {bw_f}")

    def test_shard5_gates_hooks_and_proof_packet_hardening(self) -> None:
        """Verify Phase 4 (Shard 5) security & correctness fixes across coverage_gate, proof_packet, triage, advisory, ledger, agy_triage_guard."""
        sys.path.insert(0, str(DIAG.parent))
        from gpu_diag_lib import (
            advisory as adv_mod,
            coverage_gate as cg_mod,
            ledger as led_mod,
            proof_packet as pp_mod,
            triage_manifest as tm_mod,
            triage_pipeline as tp_mod,
        )

        # 1) manifest v3 seals ncu_omitted / prior_open_high_ncu_count into manifest_sha256
        mf_v3 = tm_mod.build_manifest(audit_data={"binary": "/tmp/a.out"}, prior_open_high_ncu_count=2)
        self.assertEqual(mf_v3["schema_version"], 3)
        mf_p = self.td / "mf_v3.json"
        resp_p = self.td / "resp_v3.json"
        mf_tampered = dict(mf_v3)
        mf_tampered["ncu_omitted"] = False
        mf_p.write_text(json.dumps(mf_tampered), encoding="utf-8")
        resp_p.write_text(json.dumps({"manifest_sha256": mf_v3["manifest_sha256"], "dispositions": []}), encoding="utf-8")
        ok_t, errs_t, _ = cg_mod.check_coverage(mf_p, resp_p)
        self.assertFalse(ok_t)
        self.assertTrue(any("Manifest tampered" in e for e in errs_t), errs_t)

        # 2) MERGED_WITH cycle, hard-defect merge into ACCEPT_TRADEOFF, bool e2e_share_pct, NSYS_BIMODAL_REGIME_DETECTED, loss_ms=0.0
        findings = [
            {"id": "F001", "category": "AUDIT_SPILL", "severity": "HIGH", "impact_ms": 0.0, "title": "spill", "evidence": {}},
            {"id": "F002", "category": "NSYS_BIMODAL_REGIME_DETECTED", "severity": "HIGH", "impact_ms": 1.0, "title": "bimodal", "evidence": {}},
            {"id": "F003", "category": "NCU_KERNEL_TRIAGE", "severity": "MEDIUM", "impact_ms": 0.2, "title": "k_alt", "evidence": {}},
            {"id": "F004", "category": "NSYS_KERNEL", "severity": "MEDIUM", "impact_ms": 0.5, "title": "k_a", "evidence": {}},
            {"id": "F005", "category": "NSYS_KERNEL", "severity": "MEDIUM", "impact_ms": 0.5, "title": "k_b", "evidence": {}},
        ]
        mf_cyc = {"kind": "manifest", "schema_version": 2, "findings": findings, "sources": {"ncu": "x.json"}}
        mf_cyc["manifest_sha256"] = cg_mod.compute_manifest_sha256(mf_cyc)
        mf_cyc_p = self.td / "mf_cyc.json"
        mf_cyc_p.write_text(json.dumps(mf_cyc), encoding="utf-8")
        resp_cyc_p = self.td / "resp_cyc.json"
        resp_cyc_p.write_text(json.dumps({
            "manifest_sha256": mf_cyc["manifest_sha256"],
            "dispositions": [
                {"id": "F001", "verdict": "MERGED_WITH", "merged_into": "F003", "root_cause": "merged", "evidence": "ev"},
                {"id": "F002", "verdict": "ACCEPT_TRADEOFF", "root_cause": "clocks drifted 10%", "evidence": "ev"},
                {"id": "F003", "verdict": "DEFER_NON_HOT", "replaced_by": "k_main", "e2e_share_pct": True, "root_cause": "alt", "evidence": "ev"},
                {"id": "F004", "verdict": "MERGED_WITH", "merged_into": "F005", "root_cause": "cyc1", "evidence": "ev"},
                {"id": "F005", "verdict": "MERGED_WITH", "merged_into": "F004", "root_cause": "cyc2", "evidence": "ev"},
            ],
        }), encoding="utf-8")
        ok_c, errs_c, _ = cg_mod.check_coverage(mf_cyc_p, resp_cyc_p)
        self.assertFalse(ok_c)
        joined_c = "\n".join(errs_c)
        self.assertIn("cannot `MERGED_WITH`", joined_c)
        self.assertIn("NSYS_BIMODAL_REGIME_DETECTED", joined_c)
        self.assertIn("e2e_share_pct", joined_c)
        self.assertIn("circular `MERGED_WITH` cycle", joined_c)

        # 3) proof_packet: 1-tool sanitize & xu_pipe_pct is None both fail closed
        ev = self.td / "pp_s5"
        ev.mkdir()
        p_ns = ev / "ns.json"
        p_nc = ev / "nc.json"
        p_hr = ev / "hr.json"
        p_au = ev / "au.json"
        p_fa = ev / "fa.json"
        p_sa1 = ev / "sa1.json"
        p_df = ev / "df.json"
        p_cv = ev / "cv.json"
        p_ns.write_text(json.dumps({
            "kind": "nsys", "summary": {"window_ms": 10.0, "gpu_idle_pct": 0.5},
            "gpu_autonomy": {"autonomous_pass": True},
            "kernels": [{"short_name": "k_mufu<16>", "total_ms": 5.0}],
        }), encoding="utf-8")
        p_nc.write_text(json.dumps({
            "kind": "ncu", "kernel_count": 1,
            "kernels": [{"short_name": "k_mufu<16>", "headline": {"dram_pct": 90.0, "xu_pipe_pct": None}}],
        }), encoding="utf-8")
        p_hr.write_text(json.dumps({"kind": "headroom", "ncu_coverage_pct": 100.0, "ncu_coverage_sufficient": True}), encoding="utf-8")
        p_au.write_text(json.dumps({
            "kind": "audit", "pure_int_gate_passed": True, "summary": {"binary_spill_count": 0},
            "mufu_offload_warnings": [{"symbol": "k_mufu<16>", "display_name": "k_mufu<16>", "severity": "HIGH", "mufu_ops": 16, "mufu_breakdown": {"EX2": 8, "RCP": 8}}],
        }), encoding="utf-8")
        p_fa.write_text(json.dumps({"kind": "faial", "mode": "all", "passed": True, "kernels_analyzed": ["k_mufu"], "failures": []}), encoding="utf-8")
        p_sa1.write_text(json.dumps({"kind": "sanitize", "passed": True, "total_errors": 0, "tools": {"memcheck": {}}}), encoding="utf-8")
        p_df.write_text(json.dumps({"kind": "diff_matrix", "passed": True}), encoding="utf-8")
        p_cv.write_text(json.dumps({"kind": "coverage", "passed": True, "errors": []}), encoding="utf-8")
        pkt = pp_mod.build_proof_packet(
            workload="w", claim="c",
            nsys_path=p_ns, ncu_path=p_nc, headroom_path=p_hr, audit_path=p_au,
            faial_path=p_fa, sanitize_path=p_sa1, diff_path=p_df, coverage_path=p_cv,
            parity_passed=True,
            git_override={"repo_root": "/tmp", "commit_sha": "deadbeef1234", "branch": "main", "dirty": False},
        )
        self.assertEqual(pkt["status"], "draft")
        np_txt = "\n".join(pkt["not_proven"])
        self.assertIn("compute_sanitizer_4tool", np_txt)
        self.assertIn("sfu_mufu_offload_audit", np_txt)

        # 4) triage_pipeline: NCU-only all-<30us must NOT return PIVOT; advisory: AUDIT_SPILL is Tier 1
        hr_micro = tp_mod._compute_ncu_only_headroom({
            "kernels": [{"short_name": "k_tiny", "headline": {"duration_us": 12.0, "dram_pct": 10.0}}],
        })
        self.assertEqual(hr_micro["verdict"], "CONTINUE")
        self.assertEqual(adv_mod._priority_tier("AUDIT_SPILL"), 1)
        self.assertEqual(adv_mod._priority_tier("AUDIT_SMEM_BYTE_WIDE_ACCESS"), 2)

        # 5) ledger: stopword-only overlap must NOT false-warn
        lg = self.td / "lg_sw.jsonl"
        led_mod.ledger_add(
            lg, hypothesis_id="H1", category="gemm", verdict="LOSE",
            summary="high kernel gpu cuda total avg", revisit_when="if new hardware",
        )
        chk_sw = led_mod.ledger_check(lg, query="high kernel gpu cuda total avg")
        self.assertFalse(chk_sw["has_prior_failures"], chk_sw)

        # 6) agy_triage_guard: check-coverage || true bypass, partial SKILL.md slice, partial --tools memcheck sanitize
        guard = DIAG.parent / "agy_triage_guard.py"
        art = self.td / "guard_s5"
        art.mkdir()
        tr = self.td / "tr_s5.jsonl"
        tr.write_text(json.dumps({"step_index": 1, "type": "CHECKPOINT"}) + "\n", encoding="utf-8")

        def _run_g(payload: dict[str, object]) -> dict[str, object]:
            p = dict(payload, artifactDirectoryPath=str(art), transcriptPath=str(tr))
            res = subprocess.run([sys.executable, str(guard)], input=json.dumps(p), capture_output=True, text=True, check=True)
            return json.loads(res.stdout.strip())

        mf_g = self.td / "mf_g.json"
        mf_g.write_text(json.dumps({"kind": "manifest", "findings": []}), encoding="utf-8")
        _run_g({"hookEventName": "PostToolUse", "toolCall": {"name": "run_command", "args": {"CommandLine": f"python3 {DIAG} manifest --out {mf_g}"}}})
        # Sliced SKILL.md read must NOT satisfy post-compaction full read
        _run_g({"hookEventName": "PostToolUse", "toolCall": {"name": "read_file", "args": {"Path": str(DIAG.parent.parent / "SKILL.md"), "StartLine": 1, "EndLine": 10}}})
        cu_g = self.td / "g.cu"
        cu_g.write_text("__global__ void k() { __shared__ int s[32]; __syncthreads(); }\n", encoding="utf-8")
        d_slice = _run_g({"hookEventName": "PreToolUse", "toolCall": {"name": "edit_file", "args": {"Path": str(cu_g)}}})
        self.assertEqual(d_slice.get("decision"), "deny")
        self.assertIn("IN FULL", str(d_slice.get("reason")))
        # Full read unlocks compaction gate, leaving pending_manifest gate active
        _run_g({"hookEventName": "PostToolUse", "toolCall": {"name": "read_file", "args": {"Path": str(DIAG.parent.parent / "SKILL.md")}}})
        # `check-coverage || true` bypass must NOT clear pending_manifest
        _run_g({"hookEventName": "PostToolUse", "toolCall": {"name": "run_command", "args": {"CommandLine": f"python3 {DIAG} check-coverage {mf_g} r.json || true"}}})
        d_byp = _run_g({"hookEventName": "PreToolUse", "toolCall": {"name": "edit_file", "args": {"Path": str(cu_g)}}})
        self.assertEqual(d_byp.get("decision"), "deny")
        self.assertIn("check-coverage", str(d_byp.get("reason")))
        # Partial `--tools memcheck` sanitize must NOT grant sanitize_ok exemption
        _run_g({"hookEventName": "PostToolUse", "toolCall": {"name": "run_command", "args": {"CommandLine": f"python3 {DIAG} check-coverage {mf_g} r.json"}}})
        _run_g({"hookEventName": "PostToolUse", "toolCall": {"name": "edit_file", "args": {"Path": str(cu_g)}}})
        _run_g({"hookEventName": "PostToolUse", "toolCall": {"name": "run_command", "args": {"CommandLine": f"python3 {DIAG} sanitize --tools memcheck -- ./a.out"}}})
        s_part = _run_g({"hookEventName": "Stop", "terminationReason": "NO_TOOL_CALL", "fullyIdle": True})
        self.assertEqual(s_part.get("decision"), "continue")

    def test_wave3_adv_ranking_headroom_gates_proof_and_ledger(self) -> None:
        from gpu_diag_lib import advisory, coverage_gate, ledger, proof_packet, triage_manifest, triage_pipeline  # noqa: PLC0415

        # 1) Jensen's inequality fix: 50% DRAM-bound (75% DRAM) + 50% TC-bound (75% TC) -> peak=75%, NOT false_sat!
        ns_mix = self.td / "ns_jensen.json"
        nc_mix = self.td / "nc_jensen.json"
        ns_mix.write_text(json.dumps({
            "kind": "nsys", "gpu": {"bw_gb_s": 288.0},
            "summary": {"window_ms": 10.0, "gpu_busy_ms": 9.9, "gpu_idle_ms": 0.1, "total_kernel_launches": 20},
            "kernels": [
                {"short_name": "k_dram_heavy", "total_ms": 4.95, "pct_kernel_time": 50.0, "calls": 10, "avg_us": 495.0, "grid_max": 64, "block_threads": 128, "regs": 64, "flags": []},
                {"short_name": "k_tc_heavy", "total_ms": 4.95, "pct_kernel_time": 50.0, "calls": 10, "avg_us": 495.0, "grid_max": 64, "block_threads": 128, "regs": 64, "flags": []},
            ],
        }), encoding="utf-8")
        nc_mix.write_text(json.dumps({
            "kind": "ncu", "source": "nc_jensen", "kernel_count": 2,
            "kernels": [
                {"short_name": "k_dram_heavy", "headline": {"duration_us": 495.0, "dram_pct": 75.0, "tensor_pct": 0.0, "sm_pct": 20.0}, "diagnoses": [], "ncu_rules": []},
                {"short_name": "k_tc_heavy", "headline": {"duration_us": 495.0, "dram_pct": 5.0, "tensor_pct": 75.0, "sm_pct": 45.0}, "diagnoses": [], "ncu_rules": []},
            ],
        }), encoding="utf-8")
        hr = advisory.compute_headroom(ns_mix, ncu_path=nc_mix)
        self.assertEqual(hr["weighted_ncu_peak_pct"], 75.0)
        self.assertFalse(hr["false_saturation_alert"], hr)
        self.assertGreaterEqual(hr["attainable_pct"], 74.0)

        # 2) Priority tiering: grouped HIGH NCU_KERNEL_TRIAGE -> T2 (ranked by impact_ms), AUDIT_SPILL -> T1, AUDIT_DEAD_CODE -> T4
        self.assertEqual(advisory._priority_tier({"category": "AUDIT_SPILL", "severity": "HIGH"}), 1)
        self.assertEqual(advisory._priority_tier({"category": "NCU_KERNEL_TRIAGE", "severity": "HIGH", "evidence": {"diagnoses": [{"pattern": "SPILL_BOUND"}]}}), 2)
        self.assertEqual(advisory._priority_tier({"category": "NCU_KERNEL_TRIAGE", "severity": "HIGH", "evidence": {"diagnoses": [{"pattern": "SMEM_BANK_CONFLICTS"}]}}), 2)
        self.assertEqual(advisory._priority_tier({"category": "AUDIT_DEAD_CODE", "severity": "MEDIUM"}), 4)
        self.assertEqual(advisory._priority_tier("AUDIT_SFU_MUFU_OFFLOAD"), 2)

        # 3) Namespaced template arg collision fix in proof_packet & triage_manifest
        ka = "app::k_wy_factor<r2b::MmaTile<32>, app::GdpPolicy>"
        kb = "app::k_wy_apply<r2b::MmaTile<32>, app::GdpPolicy>"
        self.assertNotEqual(proof_packet._norm_k(ka), proof_packet._norm_k(kb))
        self.assertEqual(proof_packet._base_kname(kb), "k_wy_apply")
        self.assertNotEqual(triage_manifest._norm_tpl_name(ka), triage_manifest._norm_tpl_name(kb))

        ns_tpl = self.td / "ns_tpl.json"
        nc_tpl = self.td / "nc_tpl.json"
        au_tpl = self.td / "au_tpl.json"
        ns_tpl.write_text(json.dumps({
            "kind": "nsys", "gpu": {"bw_gb_s": 288.0},
            "summary": {"window_ms": 10.0, "gpu_busy_ms": 9.9, "gpu_idle_ms": 0.1, "gpu_idle_pct": 1.0, "total_kernel_launches": 10},
            "gpu_autonomy": {"autonomous_pass": True, "violations": []},
            "kernels": [
                {"short_name": ka, "total_ms": 5.0, "pct_kernel_time": 50.0, "calls": 5, "avg_us": 1000.0, "grid_max": 32, "block_threads": 128, "regs": 64, "flags": []},
                {"short_name": kb, "total_ms": 4.9, "pct_kernel_time": 49.0, "calls": 5, "avg_us": 980.0, "grid_max": 32, "block_threads": 128, "regs": 64, "flags": []},
            ],
        }), encoding="utf-8")
        nc_tpl.write_text(json.dumps({
            "kind": "ncu", "kernel_count": 2,
            "kernels": [
                {"short_name": ka, "headline": {"duration_us": 1000.0, "dram_pct": 92.0, "xu_pipe_pct": 1.0}, "diagnoses": []},
                {"short_name": kb, "headline": {"duration_us": 980.0, "dram_pct": 20.0, "xu_pipe_pct": 48.0}, "diagnoses": []},
            ],
        }), encoding="utf-8")
        au_tpl.write_text(json.dumps({
            "kind": "audit", "pure_int_gate_passed": True,
            "summary": {"binary_spill_count": 0, "fp_materialization_error_count": 0, "ban_hit_count": 0, "smem_byte_wide_warning_count": 0},
            "mufu_offload_warnings": [{"display_name": kb, "severity": "HIGH", "mufu_ops": 32, "mufu_breakdown": {"EX2": 16, "RCP": 16}}],
        }), encoding="utf-8")
        pkt = proof_packet.build_proof_packet(
            workload="w_tpl", claim="c_tpl",
            nsys_path=ns_tpl, ncu_path=nc_tpl, audit_path=au_tpl,
            git_override={"dirty": False, "commit_sha": "abc123456789"},
        )
        gates_by_name = {g["name"]: g for g in pkt["gates"]}
        self.assertFalse(gates_by_name["sfu_mufu_offload_audit"]["passed"], "k_a must NOT excuse k_b via GdpPolicy> collision!")
        self.assertTrue(gates_by_name["ncu_microarch_coverage"]["passed"])

        # Wrong kind rejected in proof_packet
        with self.assertRaises(RuntimeError):
            proof_packet.build_proof_packet(workload="w", claim="c", ncu_path=au_tpl)

        # validate_proof_packet rejects missing sfu_mufu_offload_audit
        bad_pkt = self.td / "bad_pkt.json"
        bad_pkt.write_text(json.dumps({
            "kind": "proof_packet", "schema_version": proof_packet.SCHEMA_VERSION,
            "status": "verdict", "passed": True, "workload": "w", "claim": "c",
            "created_at_utc": "2026-01-01T00:00:00Z", "git": {"dirty": False, "commit_sha": "abc123"},
            "not_proven": [],
            "gates": [{"name": n, "passed": True, "required_for_verdict": True} for n in (
                "clean_git_tree", "nsys_gpu_autonomy", "ncu_microarch_coverage", "pure_int_zero_spill_audit",
                "faial_formal_drf", "compute_sanitizer_4tool", "diff_no_regression", "triage_coverage_100pct",
                "numerical_and_2turn_parity",
            )],
        }), encoding="utf-8")
        val_r = proof_packet.validate_proof_packet(bad_pkt, strict=True, check_paths=False)
        self.assertFalse(val_r["passed"])
        self.assertTrue(any("sfu_mufu_offload_audit" in i for i in val_r["issues"]), val_r["issues"])

        # 4) 2nd consecutive no-NCU triage preserves prior_open_high_ncu_count latch
        t_out = self.td / "triage_latch"
        nc_hi = self.td / "nc_hi_latch.json"
        nc_hi.write_text(json.dumps({
            "kind": "ncu", "source": "nc_hi", "kernel_count": 1,
            "kernels": [{
                "short_name": "k_dram_heavy",
                "headline": {"duration_us": 200.0, "dram_pct": 25.0, "sm_pct": 20.0},
                "diagnoses": [{"pattern": "SMEM_BANK_CONFLICTS", "severity": "HIGH", "evidence": "bc=50000", "fix": "swizzle"}],
                "ncu_rules": [],
            }],
        }), encoding="utf-8")
        triage_pipeline.run_triage(
            t_out, nsys_path=ns_mix, ncu_path=nc_hi,
            load_json_fn=lambda p, _k: json.loads(p.read_text(encoding="utf-8")),
            build_manifest_fn=triage_manifest.build_manifest,
            compute_headroom_fn=advisory.compute_headroom,
            advise_report_fn=advisory.advise_report,
            scaffold_response_fn=triage_manifest.scaffold_response,
            read_recipes_fn=lambda ids: [{"id": i, "path": i, "content": "ok"} for i in ids],
        )
        for _ in range(2):
            triage_pipeline.run_triage(
                t_out, nsys_path=ns_mix, ncu_path=None,
                load_json_fn=lambda p, _k: json.loads(p.read_text(encoding="utf-8")),
                build_manifest_fn=triage_manifest.build_manifest,
                compute_headroom_fn=advisory.compute_headroom,
                advise_report_fn=advisory.advise_report,
                scaffold_response_fn=triage_manifest.scaffold_response,
                read_recipes_fn=lambda ids: [{"id": i, "path": i, "content": "ok"} for i in ids],
            )
        mf_after2 = json.loads((t_out / "diag_manifest.json").read_text(encoding="utf-8"))
        self.assertGreaterEqual(mf_after2["prior_open_high_ncu_count"], 1, "2nd no-NCU triage wiped NCU latch!")

        # 5) coverage_gate: DEFER_NON_HOT rejected on hot NSYS_KERNEL (>5% pct_kernel_time) and NaN e2e_share_pct
        mf_hot = self.td / "mf_hot_defer.json"
        mf_d = triage_manifest.build_manifest(nsys_data=json.loads(ns_mix.read_text(encoding="utf-8")))
        mf_hot.write_text(json.dumps(mf_d), encoding="utf-8")
        resp_def = self.td / "resp_hot_defer.json"
        resp_def.write_text(json.dumps({
            "manifest_sha256": mf_d["manifest_sha256"],
            "dispositions": [
                {"id": f["id"], "verdict": "DEFER_NON_HOT", "root_cause": "trying to defer 50% kernel", "evidence": "50%", "replaced_by": "k_other", "e2e_share_pct": 1.0}
                for f in mf_d["findings"]
            ],
        }), encoding="utf-8")
        ok_def, errs_def, _ = coverage_gate.check_coverage(mf_hot, resp_def)
        self.assertFalse(ok_def)
        self.assertTrue(any("DEFER_NON_HOT" in e for e in errs_def), errs_def)

        # 6) ledger: case-insensitive recipe_id + LOSE demoted to suppressed_prior_lose
        lg_p = self.td / "lg_demote.jsonl"
        ledger.ledger_add(
            lg_p, hypothesis_id="H_LOSE", category="smem", verdict="LOSE",
            recipe_id="REC-ALPHA", summary="already failed", revisit_when="if sm_100",
        )
        adv_in = {
            "top_action_plan": [
                {"id": "rec-alpha", "verdict": "WIN", "hook": "a"},
                {"id": "rec-beta", "verdict": "WIN", "hook": "b"},
            ],
            "recommendations": [],
        }
        adv_out = ledger.annotate_advice_with_ledger(adv_in, lg_p)
        self.assertEqual([x["id"] for x in adv_out["top_action_plan"]], ["rec-beta"])
        self.assertEqual([x["id"] for x in adv_out.get("suppressed_prior_lose", [])], ["rec-alpha"])

    def test_cycle2_coverage_namespace_proof_packet_and_advisory_contracts(self) -> None:
        from gpu_diag_lib import advisory, coverage_gate, ledger, proof_packet, triage_manifest, triage_pipeline  # noqa: PLC0415

        # 1) C2-R2-02 + C2-R2-10: grouped NCU_KERNEL_TRIAGE with SPILL_BOUND rejects ACCEPT_TRADEOFF/DEFER_NON_HOT,
        #    hot NSYS-matched NCU_KERNEL_TRIAGE rejects DEFER_NON_HOT, and NaN loss_ms fails closed
        mf_p = self.td / "c2_mf.json"
        mf_obj = triage_manifest.build_manifest(
            nsys_data={"kind": "nsys", "summary": {"window_ms": 20.0, "gpu_busy_ms": 20.0, "gpu_idle_ms": 0.0},
                       "kernels": [{"short_name": "k_hot", "total_ms": 15.0, "pct_kernel_time": 75.0, "calls": 10, "avg_us": 1500.0, "grid_max": 64, "block_threads": 128, "regs": 64, "flags": []}]},
            ncu_data={"kind": "ncu", "kernels": [{
                "short_name": "k_hot",
                "headline": {"duration_us": 1500.0, "dram_pct": 40.0, "sm_pct": 30.0},
                "diagnoses": [{"pattern": "SPILL_BOUND", "severity": "HIGH", "evidence": "STL=32", "fix": "fix"}],
                "ncu_rules": [],
            }]},
        )
        mf_p.write_text(json.dumps(mf_obj), encoding="utf-8")
        ncu_fid = next(f["id"] for f in mf_obj["findings"] if f["category"] == "NCU_KERNEL_TRIAGE")
        resp_p = self.td / "c2_resp_bad.json"
        resp_p.write_text(json.dumps({
            "manifest_sha256": mf_obj["manifest_sha256"],
            "dispositions": [
                {"id": f["id"], "verdict": "ACCEPT_TRADEOFF", "root_cause": "40% DRAM stall measured 15ms", "evidence": "15ms"}
                if f["id"] == ncu_fid else
                {"id": f["id"], "verdict": "FIX_NOW", "root_cause": "hot", "evidence": "15ms", "plan_item": "fix", "loss_ms": "NaN"}
                for f in mf_obj["findings"]
            ],
        }), encoding="utf-8")
        ok_c, errs_c, _ = coverage_gate.check_coverage(mf_p, resp_p)
        self.assertFalse(ok_c)
        self.assertTrue(any("SPILL_BOUND" in e for e in errs_c), errs_c)
        self.assertTrue(any("loss_ms" in e for e in errs_c), errs_c)

        # 2) C2-R2-03: distinct namespaces r1_turing::k_gemm<64> vs r2b_ada::k_gemm<64> MUST NOT collide in headroom
        ns_ns = self.td / "c2_ns_collision.json"
        nc_ns = self.td / "c2_nc_collision.json"
        ns_ns.write_text(json.dumps({
            "kind": "nsys", "gpu": {"bw_gb_s": 288.0},
            "summary": {"window_ms": 100.0, "gpu_busy_ms": 100.0, "gpu_idle_ms": 0.0, "total_kernel_launches": 2},
            "kernels": [
                {"short_name": "r1_turing::k_gemm<64>", "total_ms": 50.0, "pct_kernel_time": 50.0},
                {"short_name": "r2b_ada::k_gemm<64>", "total_ms": 50.0, "pct_kernel_time": 50.0},
            ],
        }), encoding="utf-8")
        nc_ns.write_text(json.dumps({
            "kind": "ncu",
            "kernels": [{"short_name": "r1_turing::k_gemm<64>", "headline": {"dram_pct": 85.0}}],
        }), encoding="utf-8")
        hr_ns = advisory.compute_headroom(ns_ns, ncu_path=nc_ns)
        self.assertEqual(hr_ns["ncu_coverage_pct"], 50.0, hr_ns)
        self.assertFalse(hr_ns["ncu_coverage_sufficient"])

        # 3) C2-R2-16: empty --ncu -> 0.0% coverage & False
        nc_emp = self.td / "c2_nc_empty.json"
        nc_emp.write_text(json.dumps({"kind": "ncu", "kernels": []}), encoding="utf-8")
        hr_emp = advisory.compute_headroom(ns_ns, ncu_path=nc_emp)
        self.assertEqual(hr_emp["ncu_coverage_pct"], 0.0)
        self.assertFalse(hr_emp["ncu_coverage_sufficient"])

        # 4) C2-R2-04: ncu_only headroom doesn't fake 100% coverage in proof_packet; validate rejects wrong kind & null evidence_path
        hr_ncu_only = self.td / "c2_hr_ncu_only.json"
        hr_ncu_only.write_text(json.dumps(triage_pipeline._compute_ncu_only_headroom({
            "kernels": [{"short_name": "r1_turing::k_gemm<64>", "headline": {"duration_us": 100.0, "dram_pct": 70.0}}],
        })), encoding="utf-8")
        # C2-R2-15: 70% attainable in ncu_only MUST be CONTINUE, NOT PIVOT
        self.assertEqual(json.loads(hr_ncu_only.read_text(encoding="utf-8"))["verdict"], "CONTINUE")
        pkt_ncu = proof_packet.build_proof_packet(
            workload="w", claim="c", nsys_path=ns_ns, ncu_path=nc_ns, headroom_path=hr_ncu_only,
            git_override={"repo_root": "/tmp", "commit_sha": "abc1234", "branch": "main", "dirty": False},
        )
        g_cov = next(g for g in pkt_ncu["gates"] if g["name"] == "ncu_microarch_coverage")
        self.assertFalse(g_cov["passed"], g_cov)
        bad_pkt = self.td / "c2_bad_pkt.json"
        bad_pkt.write_text(json.dumps({"kind": "not_proof", "schema_version": "1.0", "status": "verdict", "passed": True, "gates": []}), encoding="utf-8")
        v_out = self.td / "c2_val_out.json"
        r_val = run_diag("proof-packet", "--validate", str(bad_pkt), "--strict", "--out", str(v_out), check=False)
        self.assertEqual(r_val.returncode, 1)
        self.assertTrue(v_out.is_file(), "proof-packet --validate --out must write JSON output file")

        # 5) C2-R2-08: advise_report does NOT false-PIVOT at 33% attainable
        mf_low = self.td / "c2_mf_low.json"
        mf_low.write_text(json.dumps({
            "kind": "manifest", "sources": {"ncu": "nc.json"},
            "findings": [
                {"id": "F001", "category": "NSYS_KERNEL", "severity": "HIGH", "impact_ms": 10.0, "title": "k_low", "evidence": {"short_name": "k_low", "flags": []}},
                {"id": "F002", "category": "NCU_KERNEL_TRIAGE", "severity": "MEDIUM", "impact_ms": 10.0, "title": "k_low BARRIER_BOUND", "evidence": {"kernel": "k_low", "diagnoses": [{"pattern": "BARRIER_BOUND"}], "headline": {"dram_pct": 33.0}}},
            ],
        }), encoding="utf-8")
        hr_low = self.td / "c2_hr_low.json"
        hr_low.write_text(json.dumps({"kind": "headroom", "verdict": "CONTINUE", "attainable_pct": 33.0, "ncu_coverage_sufficient": True}), encoding="utf-8")
        adv_low = advisory.advise_report(mf_low, headroom_path=hr_low)
        self.assertEqual(adv_low["decision"], "CONTINUE", adv_low)

        # 6) C2-R2-12: hypothesis_id-matched LOSE without recipe_id is still demoted to suppressed_prior_lose
        lg_hid = self.td / "c2_lg_hid.jsonl"
        ledger.ledger_add(lg_hid, hypothesis_id="rec-gamma", category="smem", verdict="LOSE", summary="failed", revisit_when="never")
        adv_h = ledger.annotate_advice_with_ledger(
            {"top_action_plan": [{"id": "rec-gamma", "verdict": "WIN", "hook": "g"}], "recommendations": []},
            lg_hid,
        )
        self.assertEqual(adv_h["top_action_plan"], [])
        self.assertEqual([x["id"] for x in adv_h.get("suppressed_prior_lose", [])], ["rec-gamma"])




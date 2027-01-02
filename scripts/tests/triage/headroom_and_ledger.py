"""Headroom, anti-gaming, route-sim, ledger, ablate, and CLI contract tests."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
import unittest

from gpu_diag_lib.ptxas_tool import nvcc_arch_flags

from ..fixtures import load_fixture
from ..helpers import (
    DIAG,
    _detect_local_gpu_arch,
    _docker_daemon_ok,
    _has_cuobjdump_backend,
    run_diag,
)


class HeadroomAndLedgerMixin:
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
            "kernels": [{"short_name": "k_gemv<Policy<1>>", "headline": {"duration_us": 100.0, "shared_bc_ld": 0, "mio_stall_pct": 1.0}, "diagnoses": []}],
        }), encoding="utf-8")
        nc_a_rename.write_text(json.dumps({
            "kind": "ncu",
            "kernels": [{"short_name": "k_gemv<Policy<1, 2>>", "headline": {"duration_us": 145.0, "shared_bc_ld": 0, "mio_stall_pct": 1.0}, "diagnoses": []}],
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
            load_fixture("triage/headroom_and_ledger/test_25b_faial_template_shfl_live.cu"),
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
            load_fixture("triage/headroom_and_ledger/test_25c_ptxas_and_sanitize_clean_live.cu"),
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
        subprocess.run(["nvcc", "-O3", *nvcc_arch_flags(gpu_arch), "-lineinfo", str(cu_mat), "-o", str(exe_san)], capture_output=True, text=True, check=True)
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
            load_fixture("triage/headroom_and_ledger/test_35_cli_contracts_boundaries_negatives_and_r.cu"),
            encoding="utf-8",
        )
        exe = self.td / "probe_contracts"
        subprocess.run(["nvcc", "-O3", *nvcc_arch_flags("sm_89"), str(cu), "-o", str(exe)], capture_output=True, text=True, check=True)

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

"""Intel Xe parity test mixin: profiler_and_matrix."""
from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
from pathlib import Path

_SCRIPTS_DIR = str(Path(__file__).resolve().parents[3])
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from gpu_diag_lib import advisory, cli_format, config_loader, triage_manifest, xe_isa_audit, xe_profiler  # noqa: E402


class XeProfilerAndMatrixMixin:
    def test_unitrace_chrome_dma_overlap_and_h2d_d2h_d2d_classification(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "trace.json"
            # Kernel active [1000..3000] us (2 ms)
            # H2D active [1500..2500] us (1 ms, 100% overlapped)
            # D2H active [3500..4500] us (1 ms, 0% overlapped -> exposed)
            # D2D active [2500..3500] us (1 ms, 50% overlapped -> 0.5 ms exposed)
            # Total DMA union = [1500..4500] = 3.0 ms; overlap with [1000..3000] = [1500..3000] = 1.5 ms -> 50% hidden, 1.5 ms exposed
            events = {
                "traceEvents": [
                    {"ph": "X", "cat": "gpu_op", "name": "k_gemm[SIMD8 {28;1;1} {8;1;1}]", "ts": 1000.0, "dur": 2000.0},
                    {"ph": "X", "cat": "gpu_op", "name": "zeCommandListAppendMemoryCopy(H2D)[1048576]", "ts": 1500.0, "dur": 1000.0},
                    {"ph": "X", "cat": "gpu_op", "name": "zeCommandListAppendMemoryCopy(D2D)[65536]", "ts": 2500.0, "dur": 1000.0},
                    {"ph": "X", "cat": "gpu_op", "name": "zeCommandListAppendMemoryCopy(D2H)[4096]", "ts": 3500.0, "dur": 1000.0},
                ]
            }
            p.write_text(json.dumps(events), encoding="utf-8")
            ut = xe_profiler._parse_unitrace_chrome_json(p)
            self.assertAlmostEqual(ut["dma_union_ms"], 3.0, places=3)
            self.assertAlmostEqual(ut["exposed_dma_ms"], 1.5, places=3)
            self.assertAlmostEqual(ut["dma_overlap_pct"], 50.0, places=2)

            # Verify H2D / D2H / D2D counting logic matching xe_trace
            rows = ut["memcpy_summary"]
            h2d = sum(int(m["calls"]) for m in rows if not any(t in m["kind"].upper() for t in ("D2H", "M2H", "D2D")))
            d2h = sum(int(m["calls"]) for m in rows if any(t in m["kind"].upper() for t in ("D2H", "M2H")))
            d2d = sum(int(m["calls"]) for m in rows if "D2D" in m["kind"].upper())
            self.assertEqual((h2d, d2h, d2d), (1, 1, 1))

    def test_intel_gpu_meta_bw_gb_s_and_advisory_fallback(self) -> None:
        meta = xe_profiler._intel_gpu_meta(None)
        if meta.get("memory_bandwidth_gb_s"):
            self.assertEqual(meta.get("bw_gb_s"), meta.get("memory_bandwidth_gb_s"))
        with tempfile.TemporaryDirectory() as td:
            tr_p = Path(td) / "xe_trace.json"
            # Legacy xe_trace lacking bw_gb_s (only memory_bandwidth_gb_s) must still resolve BW in compute_headroom
            tr = {
                "kind": "xe_trace",
                "gpu": {"name": "Intel Arc A750", "memory_bandwidth_gb_s": 512.0, "xe_cores": 28},
                "summary": {
                    "window_ms": 100.0,
                    "gpu_busy_ms": 80.0,
                    "gpu_idle_ms": 20.0,
                    "gpu_idle_pct": 20.0,
                    "total_kernel_launches": 100,
                    "distinct_kernels": 5,
                },
                "kernels": [],
            }
            tr_p.write_text(json.dumps(tr), encoding="utf-8")
            hr = advisory.compute_headroom(tr_p, bytes_per_round_gb=5.12)
            self.assertIn("bw(512.0GB/s)", hr["floor_source"])
            self.assertGreaterEqual(hr["physical_floor_ms"], 10.0)

    def test_triage_manifest_wires_xe_private_mem_and_slm_d16(self) -> None:
        audit = {
            "kind": "xe_audit",
            "passed": True,
            "binary_spills": [],
            "source_ban_hits": [],
            "xe_private_mem_warnings": [
                {"symbol": "_Z3foov", "display_name": "foo()", "private_mem_bytes": 6656, "spill_mem_bytes": 0, "grf": 128, "simd": 16}
            ],
            "xe_slm_d16_warnings": [
                {"symbol": "_Z3barv", "display_name": "bar()", "slm_d16_ops": 32}
            ],
        }
        m = triage_manifest.build_manifest(audit_data=audit)
        cats = {f["category"] for f in m["findings"]}
        self.assertIn("AUDIT_XE_PRIVATE_MEM", cats)
        self.assertIn("AUDIT_XE_SLM_NARROW_D16", cats)

    def test_xe_profiler_event_reset_bcs_overlap_alloc_churn_and_unordered_cl_audit(self) -> None:
        from gpu_diag_lib import kb_routing

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Synthetic unitrace Chrome trace with overlapping DMA+compute, EventReset storm, and hot allocs
            events = [
                {"ph": "X", "cat": "gpu", "name": "k_moe_compute", "ts": 1000.0, "dur": 10000.0},
                {"ph": "X", "cat": "gpu", "name": "clEnqueueReadBuffer", "ts": 2000.0, "dur": 5000.0},
                {"ph": "X", "cat": "gpu", "name": "zeCommandListAppendMemoryCopy", "ts": 3000.0, "dur": 3000.0},
            ]
            for i in range(1050):
                events.append({"ph": "X", "cat": "cpu", "name": "zeCommandListAppendEventReset", "ts": float(i), "dur": 1.0})
            for i in range(12):
                events.append({"ph": "X", "cat": "cpu", "name": "zeMemAllocDevice", "ts": float(i * 10), "dur": 300.0})
            tf = root / "trace.json"
            tf.write_text(json.dumps({"traceEvents": events}), encoding="utf-8")

            ut = xe_profiler._parse_unitrace_chrome_json(tf)
            self.assertEqual(ut["event_reset_calls"], 1050)
            self.assertEqual(ut["hot_alloc_calls"], 12)
            self.assertGreaterEqual(ut["dma_overlap_ms"], 5.0)

            (root / "uord.hpp").write_text(
                "desc.flags = ZE_COMMAND_LIST_FLAG_RELAXED_ORDERING;\n"
                "nanosleep(&ts, nullptr);\n",
                encoding="utf-8",
            )
            ares = xe_isa_audit.xe_audit(src_dirs=[root])
            self.assertTrue(any(t["code"] == "UNORDERED_CL_HAZARD" for t in ares["xe_source_traps"]))
            self.assertEqual(len(ares["host_polling_loops"]), 1)

            fake_trace = {
                "kind": "xe_trace",
                "backend": "intel_xe",
                "summary": {
                    "window_ms": 10.0, "gpu_busy_ms": 10.0, "gpu_idle_ms": 0.0, "gpu_idle_pct": 0.0,
                    "h2d_calls": 1, "d2h_calls": 1, "d2d_calls": 0, "pageable_memcpy_calls": 0,
                },
                "memcpy_summary": ut["memcpy_summary"],
                "warnings": [
                    "XE_BCS0_CCS0_OVERLAP_CHOKE: 5.00 ms overlap",
                    "XE_EVENT_RESET_STORM: 1050 calls",
                    "XE_HOT_ALLOC_CHURN: 12 calls",
                ],
                "kernels": [],
                "idle_gap_chains": [],
            }
            m = triage_manifest.build_manifest(nsys_data=fake_trace, audit_data=ares, backend="sycl")
            cats = {f["category"] for f in m["findings"]}
            self.assertTrue({
                "NSYS_XE_BCS0_CCS0_OVERLAP_CHOKE",
                "NSYS_XE_EVENT_RESET_STORM",
                "NSYS_XE_HOT_ALLOC_CHURN",
                "AUDIT_XE_UNORDERED_CL",
            }.issubset(cats))
            pcie_f = next(f for f in m["findings"] if f["category"] == "NSYS_PCIE_MEMCPY")
            self.assertGreater(pcie_f["impact_ms"], 7.0)
            pairs = kb_routing.surface_kb_pairs_for_signals(
                ["NSYS_XE_BCS0_CCS0_OVERLAP_CHOKE", "NSYS_XE_EVENT_RESET_STORM", "NSYS_XE_HOT_ALLOC_CHURN", "AUDIT_XE_UNORDERED_CL"],
                max_pairs=4,
            )
            self.assertEqual(len(pairs), 4)

    def test_xe_caps_occupancy_staircase_and_cross_rung_predictor(self) -> None:
        from gpu_diag_lib import xe_caps

        # TOML SSoT validation (`config/xe/rungs.toml` + `config/xe/isa_gates.toml`)
        self.assertEqual(config_loader.validate_skill_configs(config_loader.SKILL_ROOT), [])
        self.assertIn("0x56a1", xe_profiler._XE_DEV_SPECS)
        self.assertEqual(xe_profiler._XE_DEV_SPECS["0x56a1"]["arch"], "acm-g10")
        self.assertGreaterEqual(len(xe_isa_audit._XE_ISA_RULES), 30)

        # Profile expansion + alias resolution
        self.assertEqual(xe_caps.resolve_xe_rungs("all"), ["acm-g10", "mtl-h", "arl-h", "lnl-m", "bmg-g21", "ptl-h"])
        self.assertEqual(xe_caps.resolve_xe_rungs("igpu"), ["mtl-h", "arl-h", "lnl-m", "ptl-h"])
        self.assertEqual(xe_caps.resolve_xe_rungs("dg2,xe2,xe3"), ["acm-g10", "bmg-g21", "ptl-h"])

        # Exact IGC 26.44 GRF-to-thread staircase: Xe1/Xe2 fixed 8/4, Xe3 VRT 10/8/6/5/4
        self.assertEqual(xe_caps.xe_threads_per_xve("acm-g10", 128), 8)
        self.assertEqual(xe_caps.xe_threads_per_xve("acm-g10", 256), 4)
        self.assertEqual(xe_caps.xe_threads_per_xve("bmg-g21", 128), 8)
        self.assertEqual(xe_caps.xe_threads_per_xve("ptl-h", 64), 10)
        self.assertEqual(xe_caps.xe_threads_per_xve("ptl-h", 96), 10)
        self.assertEqual(xe_caps.xe_threads_per_xve("ptl-h", 128), 8)
        self.assertEqual(xe_caps.xe_threads_per_xve("ptl-h", 160), 6)
        self.assertEqual(xe_caps.xe_threads_per_xve("ptl-h", 192), 5)
        self.assertEqual(xe_caps.xe_threads_per_xve("ptl-h", 256), 4)

        # SLM power-of-2 cliff on Xe1 vs 4 KiB blocks on Xe2/Xe3
        self.assertEqual(xe_caps.xe_slm_allocated_bytes("acm-g10", 8196), 16384)
        self.assertEqual(xe_caps.xe_slm_allocated_bytes("bmg-g21", 8196), 12288)
        occ_xe1_cliff = xe_caps.estimate_xe_occupancy("acm-g10", 128, 16, slm_bytes=8196, wg_threads=256)
        self.assertTrue(occ_xe1_cliff["slm_cliff"])
        self.assertEqual(occ_xe1_cliff["wgs_per_xc"], 8)
        occ_xe3_vrt = xe_caps.estimate_xe_occupancy("ptl-h", 192, 16, slm_bytes=0, wg_threads=256)
        self.assertEqual(occ_xe3_vrt["threads_per_xve"], 5)
        self.assertTrue(occ_xe3_vrt["grf_cliff"])
        self.assertEqual(occ_xe3_vrt["occ_pct"], 40.0)

        # Cross-rung tile predictor: 400 B/lane @ SIMD16 -> 6400 B/thread
        # Spills on 32B-GRF Xe1 (acm-g10, mtl-h, arl-h) while fitting cleanly on 64B-GRF Xe2/Xe3 (lnl-m, bmg-g21, ptl-h)!
        pred = xe_caps.predict_xe_matrix(
            400,
            simd_size=16,
            slm_bytes=4096,
            wg_threads=256,
            archs="all",
            needs_xmx=True,
            needs_block2d=True,
            needs_fp64=True,
        )
        self.assertFalse(pred["passed"])
        by_arch = {r["arch"]: r for r in pred["archs"]}
        self.assertTrue(by_arch["acm-g10"]["will_spill"])
        self.assertGreater(by_arch["acm-g10"]["predicted_spill_bytes"], 2000)
        self.assertIn("NO_FP64", by_arch["acm-g10"]["blockers"])
        self.assertIn("NO_BLOCK2D_DG2_HANG", by_arch["acm-g10"]["blockers"])
        self.assertIn("NO_XMX_DP4A_ONLY", by_arch["mtl-h"]["blockers"])
        self.assertNotIn("NO_FP64", by_arch["mtl-h"]["blockers"])
        self.assertFalse(by_arch["bmg-g21"]["will_spill"])
        self.assertEqual(by_arch["bmg-g21"]["verdict"], "FIT_128")
        self.assertFalse(by_arch["ptl-h"]["will_spill"])
        self.assertEqual(by_arch["ptl-h"]["selected_grf_tier"], 128)
        self.assertEqual(by_arch["ptl-h"]["threads_per_xve"], 8)

    def test_xe_asm_xe1_and_xe2_spill_detection_and_cross_rung_ocloc_matrix(self) -> None:
        # 1) Direct ISA spill detection WITHOUT .ze_info: Xe1 send.dc0 hword scratch AND Xe2/Xe3 send.ugm .ss[a0.1]
        xe1_asm = (
            "send.dc0 (16|M0) null r48 r112:2 0x0 0x020F1000 {A@1,$5} // wr:1h+2, rd:0; hword scratch block write x2\n"
            "send.dc0 (16|M0) r112 r48 null:0 0x0 0x020E1000 {A@1,$6} // wr:1h+0, rd:2; hword scratch block read x2\n"
        )
        p_xe1 = xe_isa_audit._parse_xe_asm_block("k_xe1_sp", xe1_asm, "ocloc_disasm")
        self.assertEqual(p_xe1["spill_stores"], 1)
        self.assertEqual(p_xe1["spill_loads"], 1)
        self.assertEqual(p_xe1["asm_spill_ops"], 2)
        self.assertEqual(p_xe1["spills"], 2)

        xe2_asm = (
            "(W) send.ugm (1|M0) null r4 r68:4 0x80200000:a0.1 0x4200F504 {F@1,$11} // wr:1+4, rd:0; store.ugm.d32x64t.a32.ss[a0.1][A-0xFFC0]\n"
            "(W) send.ugm (1|M0) r68 r4 null:0 0x80200000:a0.1 0x4200F500 {F@1,$12} // wr:1+0, rd:4; load.ugm.d32x64t.a32.ss[a0.1][A-0xFFC0]\n"
        )
        p_xe2 = xe_isa_audit._parse_xe_asm_block("k_xe2_sp", xe2_asm, "ocloc_disasm")
        self.assertEqual(p_xe2["spill_stores"], 1)
        self.assertEqual(p_xe2["spill_loads"], 1)
        self.assertEqual(p_xe2["asm_spill_ops"], 2)
        self.assertEqual(p_xe2["spills"], 2)

        # 2) Mocked cross-rung xe_ocloc_matrix: verify fail-closed SPILL, PRIVATE_MEM, INDIRECT_GRF, MAX_GRF, divergence & SYCL .cpp extraction
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cl_file = root / "kernel_scratch_name.cl"
            cl_file.write_text("__kernel void k_demo() {}\n", encoding="utf-8")

            def _fake_run_cmd(cmd: list[str], timeout: int = 180) -> object:
                if cmd[1] == "compile":
                    arch = cmd[cmd.index("-device") + 1]
                    out_dir = Path(cmd[cmd.index("-out_dir") + 1])
                    if arch == "mtl-h":
                        return type("R", (), {"returncode": 1, "stdout": "", "stderr": "error: undeclared dpas on mtl-h"})()
                    (out_dir / f"{arch}.bin").write_bytes(b"\x7fELF" + b"\x00" * 64)
                    # Note filename contains "scratch" in stdout to prove noisy stdout regex is gone!
                    return type("R", (), {"returncode": 0, "stdout": f"Compiled {cl_file} OK", "stderr": ""})()
                if cmd[1] == "disasm":
                    arch = cmd[cmd.index("-device") + 1]
                    dd = Path(cmd[cmd.index("-dump") + 1])
                    if arch == "acm-g10":
                        (dd / ".ze_info").write_text(
                            "version: '1.74'\nkernels:\n  - name: k_demo\n    execution_env:\n"
                            "      grf_count: 128\n      eu_thread_count: 8\n      simd_size: 16\n      spill_size: 1024\n",
                            encoding="utf-8",
                        )
                        (dd / ".text.k_demo.asm").write_text(
                            "dpas.8x8 (8|M0) r10:d r10:d r20:b r30:b\n" + xe1_asm,
                            encoding="utf-8",
                        )
                    elif arch == "bmg-g21":
                        (dd / ".ze_info").write_text(
                            "version: '1.74'\nkernels:\n  - name: k_demo\n    execution_env:\n"
                            "      grf_count: 128\n      eu_thread_count: 8\n      simd_size: 16\n      private_size: 512\n",
                            encoding="utf-8",
                        )
                        (dd / ".text.k_demo.asm").write_text(
                            "dpas.8x8 (16|M0) r10:d r10:d r20:b r30:b\nmov (16|M0) r5 r[a0.0]\n",
                            encoding="utf-8",
                        )
                    else:  # ptl-h clean VRT 192 GRF (5t/XVE cliff)
                        (dd / ".ze_info").write_text(
                            "version: '1.74'\nkernels:\n  - name: k_demo\n    execution_env:\n"
                            "      grf_count: 192\n      eu_thread_count: 5\n      simd_size: 16\n",
                            encoding="utf-8",
                        )
                        (dd / ".text.k_demo.asm").write_text(
                            "dpas.8x8 (16|M0) r10:d r10:d r20:b r30:b\nadd (16|M0) r1 r2 r3\n",
                            encoding="utf-8",
                        )
                    return type("R", (), {"returncode": 0, "stdout": "", "stderr": ""})()
                return type("R", (), {"returncode": 0, "stdout": "", "stderr": ""})()

            orig_run = xe_isa_audit.run_cmd
            orig_find = xe_isa_audit._find_bin
            try:
                xe_isa_audit.run_cmd = _fake_run_cmd
                xe_isa_audit._find_bin = lambda name: f"/usr/bin/{name}"
                mat = xe_isa_audit.xe_ocloc_matrix(cl_file, archs="acm-g10,mtl-h,bmg-g21,ptl-h", jobs=1)
                self.assertFalse(mat["passed"])
                by_a = {r["arch"]: r for r in mat["archs"]}
                self.assertIn("SPILL", by_a["acm-g10"]["fail_reasons"])
                self.assertEqual(by_a["acm-g10"]["asm_spill_ops"], 2)
                self.assertIn("COMPILE_FAIL", by_a["mtl-h"]["fail_reasons"])
                self.assertIn("PRIVATE_MEM", by_a["bmg-g21"]["fail_reasons"])
                self.assertIn("INDIRECT_GRF", by_a["bmg-g21"]["fail_reasons"])
                self.assertTrue(by_a["ptl-h"]["ok"])
                self.assertEqual(by_a["ptl-h"]["kernels"][0]["eu_thread_count"], 5)
                self.assertTrue(by_a["ptl-h"]["grf_cliff_kernels"])
                divs = "\n".join(mat["summary"]["divergence"])
                self.assertIn("32B_GRF_SPILL_ON_XE1_ONLY", divs)
                self.assertIn("NO_XMX_IGPU_BUILD_FAIL", divs)
                self.assertIn("GRF_OCCUPANCY_CLIFF", divs)

                # With opt-outs + max_grf=128: bmg-g21 passes, ptl-h (192 GRF) fails MAX_GRF_EXCEEDED!
                mat2 = xe_isa_audit.xe_ocloc_matrix(
                    cl_file,
                    archs="bmg-g21,ptl-h",
                    max_grf=128,
                    allow_private_mem=True,
                    allow_indirect_grf=True,
                    jobs=1,
                )
                by_a2 = {r["arch"]: r for r in mat2["archs"]}
                self.assertTrue(by_a2["bmg-g21"]["ok"])
                self.assertFalse(by_a2["ptl-h"]["ok"])
                self.assertTrue(any("MAX_GRF_EXCEEDED" in x for x in by_a2["ptl-h"]["fail_reasons"]))

                # Printer smoke check via real `_show_json_report` (both compact & full)
                mat_json = root / "mat.json"
                mat_json.write_text(json.dumps(mat), encoding="utf-8")
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    cli_format._show_json_report(mat_json, show_all=True)
                out = buf.getvalue()
                self.assertIn("Intel Xe OCLOC Matrix: FAIL", out)
                self.assertIn("32B_GRF_SPILL_ON_XE1_ONLY", out)
            finally:
                xe_isa_audit.run_cmd = orig_run
                xe_isa_audit._find_bin = orig_find

    def test_xe_ssot_configs_audit_checks_and_profiler_rules_loaded(self) -> None:
        audit_cfg = config_loader.load_xe_audit_checks_cfg()
        prof_cfg = config_loader.load_xe_profiler_rules_cfg()
        self.assertEqual(audit_cfg.get("schema_version"), 1)
        self.assertEqual(prof_cfg.get("schema_version"), 1)
        self.assertGreaterEqual(len(audit_cfg.get("isa_checks") or ()), 20)
        self.assertGreaterEqual(len(audit_cfg.get("source_traps") or ()), 18)
        self.assertIn("trace_thresholds", prof_cfg)
        self.assertIn("hotspot_diagnoses", prof_cfg)
        self.assertEqual(config_loader.validate_skill_configs(config_loader.SKILL_ROOT), [])

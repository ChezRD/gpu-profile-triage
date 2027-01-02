"""Unit tests for Intel Xe skill audit, profiler, triage, advisory, and CLI formatting parity."""
from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

_SCRIPTS_DIR = str(Path(__file__).resolve().parents[2])
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from gpu_diag_lib import advisory, cli_format, triage_manifest, xe_isa_audit, xe_profiler  # noqa: E402


class XeSkillParityTests(unittest.TestCase):
    PLATFORM = "xe"
    EXEC_TIER = "unit"
    REQUIRES_CAPS = frozenset()

    def test_ze_info_v174_spill_private_d16_mach_swsb_and_show(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / ".ze_info").write_text(
                "version: '1.74'\n"
                "kernels:\n"
                "  - name: _Z11hot_xe_kernPi\n"
                "    execution_env:\n"
                "      grf_count: 128\n"
                "      simd_size: 16\n"
                "      slm_size: 16384\n"
                "      spill_size: 256\n"
                "      private_size: 1024\n"
                "      has_dpas: false\n",
                encoding="utf-8",
            )
            asm_lines = [
                "send.dc0 (16|M0) r10 r20 0x0 0x02080000 // hword scratch read",
                "load.slm.d16 (16|M0) r4 [r2]",
                "store.slm.d16 (16|M0) [r2] r4",
                "load.slm.d16x2 (16|M0) r5 [r2]",
                "dp4a (16|M0) r6 r6 r7 r8",
                "dp4a (16|M0) r6 r6 r7 r8",
                "dp4a (16|M0) r6 r6 r7 r8",
                "dp4a (16|M0) r6 r6 r7 r8",
                "mach.sat (16|M0) r9 r10 r11",
                "mach (16|M0) r9 r10 r11",
                "mach (16|M0) r9 r10 r11",
                "mach (16|M0) r9 r10 r11",
            ]
            asm_lines += ["math.exp (16|M0) r12 r13"] * 16
            asm_lines += ["sync.allrd (1|M0) null"] * 16
            asm_lines += ["add (16|M0) r1 r2 r3"] * 20
            (root / ".text._Z11hot_xe_kernPi.asm").write_text("\n".join(asm_lines) + "\n", encoding="utf-8")

            res = xe_isa_audit.xe_audit(dump_dir=root)
            self.assertFalse(res["passed"])
            self.assertTrue(res["has_warnings"])
            self.assertEqual(res["summary"]["spills"], 1)
            self.assertEqual(res["summary"]["private_mem_kernels"], 1)
            self.assertEqual(res["summary"]["slm_d16"], 1)
            self.assertEqual(res["summary"]["int32_mul_emul"], 1)
            self.assertEqual(res["summary"]["dp4a_without_dpas"], 1)
            self.assertEqual(res["summary"]["swsb_stall"], 1)
            self.assertEqual(res["summary"]["sfu_mufu"], 1)

            sp = res["binary_spills"][0]
            self.assertEqual(sp["stack"], 256)
            self.assertEqual(sp["private_mem_bytes"], 1024)
            # Demangled name used when c++filt is available (never raw _Z11...)
            self.assertNotIn("_Z11hot_xe_kernPi", sp["display_name"])

            # d16x2 must NOT be counted as narrow scalar d16
            self.assertEqual(res["xe_slm_d16_warnings"][0]["slm_d16_ops"], 2)
            self.assertEqual(res["xe_int32_mul_emul_warnings"][0]["mach_ops"], 4)
            self.assertGreater(res["mufu_offload_warnings"][0]["mufu_share_pct"], 0.0)
            self.assertEqual(res["xe_swsb_stall_warnings"][0]["swsb_sync_all"], 16)

            # Verify fail-closed rules in xe_isa_verify
            v_res = xe_isa_audit.xe_isa_verify(
                dump_dir=root,
                expect=["zero_spill", "no_private_mem", "no_d16_slm", "no_int32_mul_emul", "no_dp4a_without_dpas"],
                kernel_re="hot_xe_kern",
            )
            self.assertFalse(v_res["passed"])
            failed_rules = {f["rule"] for f in v_res["failures"]}
            self.assertEqual(
                failed_rules,
                {"zero_spill", "no_private_mem", "no_d16_slm", "no_int32_mul_emul", "no_dp4a_without_dpas"},
            )

            # Verify show prints non-empty summary and Xe sections without KeyError
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                cli_format._print_audit_summary(res)
            out = buf.getvalue()
            self.assertIn("SPILL_GATE_FAIL", out)
            self.assertIn("XE_PRIVATE_MEM", out)
            self.assertIn("XE_SLM_NARROW_D16", out)
            self.assertIn("XE_DP4A_TRAP", out)
            self.assertIn("XE_INT32_MUL_EMUL", out)
            self.assertIn("XE_SWSB_STALL", out)
            self.assertNotIn("AUDIT: {}", out)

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

    def test_xe_audit_and_triage_detect_2u_poison_and_split_barrier_early_return(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "bad_host.h").write_text(
                "ze_host_mem_alloc_desc_t h{ZE_STYPE_HOST_MEM_ALLOC_DESC, nullptr, 2u};\n"
                "ze_host_mem_alloc_desc_t ok{ZE_STYPE_HOST_MEM_ALLOC_DESC, nullptr, 0u};\n",
                encoding="utf-8",
            )
            (root / "bad_split.cl").write_text(
                "__kernel void k_bad(__global float* x, int n) {\n"
                "  if (get_group_id(0) < 4) return;\n"
                "  intel_work_group_barrier_arrive(CLK_LOCAL_MEM_FENCE);\n"
                "  intel_work_group_barrier_wait(CLK_LOCAL_MEM_FENCE);\n"
                "}\n"
                "__kernel void k_clean(__global float* x) {\n"
                "  intel_work_group_barrier_arrive(CLK_LOCAL_MEM_FENCE);\n"
                "  intel_work_group_barrier_wait(CLK_LOCAL_MEM_FENCE);\n"
                "}\n",
                encoding="utf-8",
            )
            res = xe_isa_audit.xe_audit(src_dirs=[root])
            self.assertTrue(res["has_warnings"])
            codes = [t["code"] for t in res["xe_source_traps"]]
            self.assertEqual(codes.count("HOST_USM_2U_BIAS_UNCACHED"), 1)
            self.assertEqual(codes.count("SPLIT_BARRIER_EARLY_RETURN"), 1)

            m = triage_manifest.build_manifest(audit_data=res, backend="sycl")
            by_cat = {f["category"]: f for f in m["findings"]}
            self.assertIn("AUDIT_XE_HOST_USM_2U_POISON", by_cat)
            self.assertIn("AUDIT_XE_SPLIT_BARRIER_RETURN", by_cat)
            u2_avoid = (by_cat["AUDIT_XE_HOST_USM_2U_POISON"].get("recommended_recipes") or {}).get("avoid") or []
            sb_avoid = (by_cat["AUDIT_XE_SPLIT_BARRIER_RETURN"].get("recommended_recipes") or {}).get("avoid") or []
            self.assertIn("xe1-host-usm-2u-sticky-ccs0-poison-and-ev-both-handoff", u2_avoid)
            self.assertIn("xe1-igc2644-split-work-group-barrier-early-return-miscompile", sb_avoid)

    def test_xe_audit_vnnitile_lsc_store_fence_imm_cl_and_show_none_regs(self) -> None:
        from gpu_diag_lib import kb_routing

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / ".text.k_bad_xmx.asm").write_text(
                "(W) dpas.8x8 (8|M0) r10.0:f r10.0:f r20.0:b r30.0:b\n"
                "(W) load.slm.d32x8t (8|M0) r30:d [r4]\n"
                "(W) load.slm.d32x8t (8|M0) r31:d [r4+32]\n"
                "(W) load.slm.d32x8t (8|M0) r32:d [r4+64]\n"
                "(W) load.slm.d32x8t (8|M0) r33:d [r4+96]\n"
                "(W) store.ugm.d32x32t.a64.wt.uc (1|M0) [r6] r10\n"
                "(W) fence.ugm.evict.gpu (1|M0)\n",
                encoding="utf-8",
            )
            (root / "runtime_env.hpp").write_text(
                'setenv("UR_L0_USE_IMMEDIATE_COMMANDLISTS", "0", 1);\n',
                encoding="utf-8",
            )
            v = xe_isa_audit.xe_isa_verify(
                dump_dir=root,
                expect=["no_xmx_d32x8t_slm", "no_store_ugm_wt_uc", "no_fence_ugm_evict"],
            )
            self.assertFalse(v["passed"])
            failed_rules = {f["rule"] for f in v["failures"]}
            self.assertEqual(failed_rules, {"no_xmx_d32x8t_slm", "no_store_ugm_wt_uc", "no_fence_ugm_evict"})

            res = xe_isa_audit.xe_audit(dump_dir=root, src_dirs=[root])
            self.assertEqual(res["summary"]["xmx_slm_d32x8t"], 1)
            self.assertEqual(res["summary"]["store_ugm_wt_uc"], 1)
            self.assertEqual(res["summary"]["fence_ugm_evict"], 1)
            self.assertTrue(any(t["code"] == "UR_L0_IMM_CL_DISABLED" for t in res["xe_source_traps"]))

            m = triage_manifest.build_manifest(audit_data=res, backend="sycl")
            cats = {f["category"] for f in m["findings"]}
            self.assertTrue({
                "AUDIT_XE_XMX_D32X8T_SLM",
                "AUDIT_XE_STORE_UGM_WT_UC",
                "AUDIT_XE_FENCE_UGM_EVICT",
                "AUDIT_XE_IMM_CL_DISABLED",
            }.issubset(cats))

            pairs = kb_routing.surface_kb_pairs_for_signals(
                ["AUDIT_XE_HOST_USM_2U_POISON", "AUDIT_XE_SPLIT_BARRIER_RETURN", "AUDIT_XE_STORE_UGM_WT_UC"],
                max_pairs=4,
            )
            self.assertEqual(len(pairs), 3)

            # Ensure `cli_format` handles `grid_max=None` / `regs=None` from Xe traces without TypeError.
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                cli_format._print_nsys_summary({
                    "kind": "xe_trace",
                    "source": "unitrace",
                    "gpu": {"name": "Intel Arc A750", "sm_count": 28, "bw_gb_s": 512.0, "vram_gb": 8.0},
                    "summary": {
                        "window_ms": 10.0,
                        "gpu_busy_ms": 9.0,
                        "gpu_idle_ms": 1.0,
                        "gpu_idle_pct": 10.0,
                        "total_kernel_launches": 1,
                        "distinct_kernels": 1,
                        "h2d_calls": 0,
                        "d2h_calls": 0,
                        "d2d_calls": 0,
                        "pageable_memcpy_calls": 0,
                    },
                    "memcpy_summary": [],
                    "warnings": [],
                    "kernels": [{"short_name": "k_xe_test", "total_ms": 9.0, "pct_kernel_time": 100.0, "calls": 1, "avg_us": 9000.0, "grid_max": None, "regs": None, "flags": []}],
                    "idle_gap_chains": [],
                })
            self.assertIn("g=-", buf.getvalue())
            self.assertIn("r=-", buf.getvalue())

    def test_igc_shader_dump_real_kernel_name_flag_spill_no_fp_and_xe_slm_msg(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "OCL_asmdeadbeef_simd16_entry_0021.asm").write_text(
                "//.kernel hc_norm_quant\n"
                "//.platform DG2\n"
                "//.thread_config numGRF=256, numAcc=4, numSWSB=16\n"
                "//.full_options \"-abortonspill -freqBasedSpillCost 8\"\n"
                "//.spill flag store 1\n"
                "//.spill flag load 1\n"
                "load.slm.d8u32.a32 (8|M0) r15:1 [r5:1] // slm byte comment\n"
                "mov (16|M0) r10.0:f r11.0:f\n",
                encoding="utf-8",
            )
            (root / "moe_ok.cl").write_text(
                "__kernel void k_moe(__global float* x, int iters) {\n"
                "  if (iters <= 0) return;\n"
                "  intel_work_group_barrier_arrive(CLK_LOCAL_MEM_FENCE);\n"
                "  intel_work_group_barrier_wait(CLK_LOCAL_MEM_FENCE);\n"
                "}\n",
                encoding="utf-8",
            )
            res = xe_isa_audit.xe_audit(dump_dir=root, src_dirs=[root])
            self.assertTrue(res["passed"])
            self.assertEqual(res["summary"]["spills"], 0)
            self.assertEqual(res["summary"]["slm_byte_wide"], 1)
            self.assertEqual(res["summary"]["source_traps"], 0)
            self.assertIn("hc_norm_quant", res["smem_byte_wide_warnings"][0]["display_name"])

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                cli_format._print_audit_summary(res)
            out = buf.getvalue()
            self.assertIn("XE_SLM_BYTE_WIDE", out)
            self.assertNotIn("BAN-11", out)
            self.assertNotIn("LDSM.x4", out)

    def test_xe_audit_real_ocloc_send_comments_div_icas_ugm_d8_and_slm_pow2_cliff(self) -> None:
        from gpu_diag_lib import kb_routing

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / ".ze_info").write_text(
                "version: '1.74'\n"
                "kernels:\n"
                "  - name: k_real_ocloc\n"
                "    execution_env:\n"
                "      grf_count: 128\n"
                "      simd_size: 16\n"
                "      slm_size: 16388\n"
                "      spill_size: 0\n"
                "      private_size: 0\n",
                encoding="utf-8",
            )
            # Authentic ocloc disasm format where LSC mnemonics appear after `// wr:...;` on send.* lines
            (root / ".text.k_real_ocloc.asm").write_text(
                "//.kernel k_real_ocloc\n"
                "//.spill flag store 1\n"
                "cmp (16|M0) (ge)f1.0 null<1>:d r3.0<1;1,0>:ud 0x64000000:ud\n"
                "math.inv (16|M0) r14.0<1>:f r14.0<1;1,0>:f\n"
                "send.ugm (16|M0) r24 r20 null:0 a0.0 0x24280900 {ExBSO} // wr:2+0, rd:2; load.ugm.d8u32.a32.ca.ca.bss[a0.0]\n"
                "send.ugm (16|M0) null r13 r17:2 a0.0 0x240E0B04 {ExBSO} // wr:2+2, rd:0; store.ugm.d16u32.a32.wb.wb.bss[a0.0]\n"
                "send.slm (16|M0) r16 r11 r18:4 0x0 0x04200512 {A@1} // wr:2+4, rd:2; atomic_icas.slm.d32.a32\n"
                "send.ugm (16|M0) null r33 r37:2 0x0 0x08000593 {A@2} // wr:4+2, rd:0; atomic_fadd.ugm.d32.a64\n",
                encoding="utf-8",
            )
            v = xe_isa_audit.xe_isa_verify(
                dump_dir=root,
                expect=["zero_spill", "no_ieee_div_slowpath", "no_atomic_icas", "no_scalar_ugm_byte_d16", "no_slm_pow2_cliff"],
            )
            self.assertFalse(v["passed"])
            failed_rules = {f["rule"] for f in v["failures"]}
            self.assertEqual(
                failed_rules,
                {"no_ieee_div_slowpath", "no_atomic_icas", "no_scalar_ugm_byte_d16", "no_slm_pow2_cliff"},
            )

            res = xe_isa_audit.xe_audit(dump_dir=root)
            self.assertEqual(res["summary"]["spills"], 0)
            self.assertEqual(res["summary"]["ieee_div_slowpath"], 1)
            self.assertEqual(res["summary"]["atomic_cas"], 1)
            self.assertEqual(res["summary"]["scalar_ugm_byte_d16"], 1)
            self.assertEqual(res["summary"]["slm_pow2_cliff"], 1)
            self.assertEqual(res["xe_slm_pow2_cliff_warnings"][0]["slm_pow2_rounded"], 32768)

            m = triage_manifest.build_manifest(audit_data=res, backend="sycl")
            cats = {f["category"] for f in m["findings"]}
            self.assertTrue({
                "AUDIT_XE_IEEE_DIV_SLOWPATH",
                "AUDIT_XE_ATOMIC_CAS_LOOP",
                "AUDIT_XE_SCALAR_UGM_BYTE_D16",
                "AUDIT_XE_SLM_POW2_CLIFF",
            }.issubset(cats))

            pairs = kb_routing.surface_kb_pairs_for_signals(
                ["AUDIT_XE_IEEE_DIV_SLOWPATH", "AUDIT_XE_ATOMIC_CAS_LOOP", "AUDIT_XE_SCALAR_UGM_BYTE_D16", "AUDIT_XE_SLM_POW2_CLIFF"],
                max_pairs=4,
            )
            self.assertEqual(len(pairs), 4)

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                cli_format._print_audit_summary(res)
            out = buf.getvalue()
            for tok in ("XE_IEEE_DIV_SLOWPATH", "XE_ATOMIC_CAS_LOOP", "XE_SCALAR_UGM_BYTE_D16", "XE_SLM_POW2_CLIFF"):
                self.assertIn(tok, out)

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

    def test_xe_audit_indirect_grf_static_usm_and_rope_native_trig_boundaries(self) -> None:
        from gpu_diag_lib import kb_routing

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / ".ze_info").write_text(
                "version: '1.74'\n"
                "kernels:\n"
                "  - name: k_sra_u4\n"
                "    execution_env:\n"
                "      grf_count: 128\n"
                "      simd_size: 32\n"
                "      spill_size: 0\n"
                "      private_size: 0\n"
                "  - name: k_sra_full\n"
                "    execution_env:\n"
                "      grf_count: 128\n"
                "      simd_size: 32\n"
                "      spill_size: 0\n"
                "      private_size: 0\n",
                encoding="utf-8",
            )
            # Positive ISA: authentic ocloc disasm of k_sra_u4 with indirect r[a0.0] GRF indexing and 0 spill/priv
            (root / ".text.k_sra_u4.asm").write_text(
                "send.ugm (16|M0) r26 r12 null:0 a0.0 0x24280500 {ExBSO} // load.ugm.d32.a32.ca.ca.bss[a0.0]\n"
                "mov (16|M0) r4.0<1>:ud r[a0.0]<1;1,0>:ud {F@1}\n"
                "mov (16|M0) r[a0.0]<1>:ud r12.0<1;1,0>:ud {F@2}\n",
                encoding="utf-8",
            )
            # Negative/boundary ISA: bare a0.0 in send.ugm and commented r[a0.0] must NOT trigger indirect GRF
            (root / ".text.k_sra_full.asm").write_text(
                "// comment mentioning r[a0.0] must be ignored\n"
                "send.ugm (16|M0) r84 r11 null:0 a0.0 0x24280500 {ExBSO} // load.ugm.d32.a32.ca.ca.bss[a0.0]\n"
                "mad (16|M0) r20.0<1>:f r20.0<1;1,0>:f r22.0<1;1,0>:f r24.0<1;1,0>:f\n",
                encoding="utf-8",
            )
            # Positive + negative/exempt source traps
            (root / "bad_runtime.hpp").write_text(
                "static cl_mem s_shared_flag = nullptr;\n"
                "static uint32_t* s_host_usm = nullptr;\n"
                "if (!s_host_usm) zeMemAllocHost(ctx, &hd, 64, 64, (void**)&s_host_usm);\n"
                "// static cl_mem commented_out_buf = nullptr;\n"
                "static const float k_lut[4] = {1.0f, 2.0f, 3.0f, 4.0f};\n"
                "static constexpr int k_cap = 64;\n"
                "thread_local cl_mem tls_buf = nullptr;\n",
                encoding="utf-8",
            )
            (root / "bad_rope.cl").write_text(
                "__kernel void k_rope_bad(__global float* out, int pos, float inv_freq) {\n"
                "  float theta = (float)pos * inv_freq;\n"
                "  out[0] = native_sin(theta) + native_cos(theta);\n"
                "}\n",
                encoding="utf-8",
            )
            (root / "good_rope_cw.cl").write_text(
                "__kernel void k_rope_cw(__global float* out, int pos, float inv_freq) {\n"
                "  float theta = (float)pos * inv_freq;\n"
                "  float k = rint(theta * 0.15915494309189533577f);\n"
                "  float r = fma(-k, 6.28125f, theta);\n"
                "  r = fma(-k, 0.0019353032112121582f, r);\n"
                "  r = fma(-k, 3.9683742e-9f, r);\n"
                "  out[0] = native_sin(r) + native_cos(r);\n"
                "}\n",
                encoding="utf-8",
            )

            # Verify no_indirect_grf fails ONLY on k_sra_u4 and passes on k_sra_full
            v_bad = xe_isa_audit.xe_isa_verify(dump_dir=root, expect=["zero_spill", "no_indirect_grf"], kernel_re="k_sra_u4")
            self.assertFalse(v_bad["passed"])
            self.assertEqual({f["rule"] for f in v_bad["failures"]}, {"no_indirect_grf"})
            v_ok = xe_isa_audit.xe_isa_verify(dump_dir=root, expect=["zero_spill", "no_indirect_grf"], kernel_re="k_sra_full")
            self.assertTrue(v_ok["passed"])

            res = xe_isa_audit.xe_audit(dump_dir=root, src_dirs=[root])
            self.assertTrue(res["passed"])
            self.assertTrue(res["has_warnings"])
            self.assertEqual(res["summary"]["indirect_grf_array"], 1)
            self.assertEqual(res["xe_indirect_grf_warnings"][0]["symbol"], "k_sra_u4")
            self.assertEqual(res["xe_indirect_grf_warnings"][0]["indirect_grf_ops"], 2)

            traps = res["xe_source_traps"]
            static_hits = [t for t in traps if t["code"] == "STATIC_SHARED_USM_HANDLE"]
            rope_hits = [t for t in traps if t["code"] == "ROPE_UNREDUCED_NATIVE_TRIG"]
            # Must flag static cl_mem & static zeMemAllocHost ptr, and exempt static const / constexpr / thread_local
            self.assertEqual(len(static_hits), 2)
            # Must flag bad_rope.cl and exempt good_rope_cw.cl (Cody-Waite reduced)
            self.assertEqual(len(rope_hits), 1)
            self.assertTrue(rope_hits[0]["file"].endswith("bad_rope.cl"))

            m = triage_manifest.build_manifest(audit_data=res, backend="sycl")
            cats = {f["category"] for f in m["findings"]}
            self.assertTrue({
                "AUDIT_XE_INDIRECT_GRF_ARRAY",
                "AUDIT_XE_STATIC_SHARED_USM",
                "AUDIT_XE_ROPE_NATIVE_TRIG",
            }.issubset(cats))

            pairs = kb_routing.surface_kb_pairs_for_signals(
                ["AUDIT_XE_INDIRECT_GRF_ARRAY", "AUDIT_XE_STATIC_SHARED_USM", "AUDIT_XE_ROPE_NATIVE_TRIG"],
                max_pairs=4,
            )
            self.assertEqual(len(pairs), 3)
            pair_by_sig = {p["signal"]: p for p in pairs}
            self.assertEqual(
                (pair_by_sig["AUDIT_XE_INDIRECT_GRF_ARRAY"]["win"] or {}).get("id"),
                "xe1-pragma-unroll-sra-indirect-grf-and-runtime-branch-bloat",
            )
            self.assertEqual(
                (pair_by_sig["AUDIT_XE_STATIC_SHARED_USM"]["anti"] or {}).get("id"),
                "xe1-cross-queue-static-usm-clobber-and-28xc-coresidency-deadlock",
            )
            self.assertEqual(
                (pair_by_sig["AUDIT_XE_ROPE_NATIVE_TRIG"]["win"] or {}).get("id"),
                "xe1-rope-native-trig-1e6-overflow-cw-2pi-fmax-nan-and-welford",
            )
            for p in pairs:
                self.assertIsNotNone(p["anti"])
                self.assertIsNotNone(p["win"])

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                cli_format._print_audit_summary(res)
            self.assertIn("XE_INDIRECT_GRF_ARRAY", buf.getvalue())

    def test_opencl_xmx_audit_traps_low_rcount_scalar_slm_and_profiler_hotspots_diagnoses(self) -> None:
        from gpu_diag_lib import kb_routing

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # 1) OpenCL XMX ISA: low-rcount dpas.8x2 + >=8 scalar load.slm.d32 vs clean dpasw.8x8 + load.slm.d32x32t
            (root / ".ze_info").write_text(
                "version: '1.74'\n"
                "kernels:\n"
                "  - name: k_xmx_bad_rcount_slm\n"
                "    execution_env:\n"
                "      grf_count: 128\n"
                "      simd_size: 8\n"
                "      has_dpas: true\n"
                "      spill_size: 0\n"
                "  - name: k_xmx_clean_dpasw\n"
                "    execution_env:\n"
                "      grf_count: 128\n"
                "      simd_size: 8\n"
                "      has_dpas: true\n"
                "      spill_size: 0\n",
                encoding="utf-8",
            )
            bad_slm = "\n".join(
                f"send.slm (8|M0) r{10+i} r2 null:0 0x0 0x02080500 // wr:1+0, rd:1; load.slm.d32.a32"
                for i in range(8)
            )
            (root / ".text.k_xmx_bad_rcount_slm.asm").write_text(
                bad_slm + "\n"
                "dpas.8x2 (8|M0) r50:d r50:d r71:b r6.0:b {Atomic}\n"
                "dpas.8x1 (8|M0) r52:d r52:d r71:b r8.0:b {Atomic}\n",
                encoding="utf-8",
            )
            (root / ".text.k_xmx_clean_dpasw.asm").write_text(
                "send.slm (1|M0) r30 r2 null:0 0x0 0x0248E500 // wr:1+0, rd:4; load.slm.d32x32t.a32\n"
                "dpasw.8x8 (8|M0) r40:d r40:d r30:b r20.0:b {Atomic}\n",
                encoding="utf-8",
            )

            # 2) OpenCL XMX source traps: missing intel_reqd_sub_group_size + wrong short8 on SIMD8 + wrong int8 on SIMD16 vs clean SIMD8 int8 & SIMD16 short8
            (root / "bad_xmx_ocl.cl").write_text(
                "__kernel void k_missing_sg(__global int* o) {\n"
                "  int8 a = (int8)(1), b = (int8)(2);\n"
                "  int8 c = intel_sub_group_i8_i8_matrix_mad_k32(a, b, (int8)(0));\n"
                "  o[0] = c.s0;\n"
                "}\n"
                "__attribute__((intel_reqd_sub_group_size(8)))\n"
                "__kernel void k_xe1_short8_trap(__global float* o) {\n"
                "  short8 a = (short8)(1);\n"
                "  int8 b = (int8)(2);\n"
                "  float8 c = intel_sub_group_f16_f16_matrix_mad_k16(a, b, (float8)(0.0f));\n"
                "  o[0] = c.s0;\n"
                "}\n"
                "__attribute__((intel_reqd_sub_group_size(16)))\n"
                "__kernel void k_xe2_int8_trap(__global int* o) {\n"
                "  int8 a = (int8)(1), b = (int8)(2);\n"
                "  int8 c = intel_sub_group_i8_i8_matrix_mad_k32(a, b, (int8)(0));\n"
                "  o[0] = c.s0;\n"
                "}\n"
                "__attribute__((intel_reqd_sub_group_size(8)))\n"
                "__kernel void k_xe1_clean(__global float* o) {\n"
                "  int8 a = (int8)(1), b = (int8)(2);\n"
                "  float8 c = intel_sub_group_f16_f16_matrix_mad_k16(a, b, (float8)(0.0f));\n"
                "  o[0] = c.s0;\n"
                "}\n"
                "__attribute__((intel_reqd_sub_group_size(16)))\n"
                "__kernel void k_xe2_clean(__global int* o) {\n"
                "  short8 a = (short8)(1);\n"
                "  int8 b = (int8)(2);\n"
                "  int8 c = intel_sub_group_i8_i8_matrix_mad_k32(a, b, (int8)(0));\n"
                "  o[0] = c.s0;\n"
                "}\n",
                encoding="utf-8",
            )

            # Verify xe_isa_verify catches ONLY k_xmx_bad_rcount_slm and passes k_xmx_clean_dpasw
            v_bad = xe_isa_audit.xe_isa_verify(
                dump_dir=root,
                expect=["dpas", "no_low_rcount_dpas", "no_opencl_xmx_scalar_slm"],
                kernel_re="k_xmx_bad_rcount_slm",
            )
            self.assertFalse(v_bad["passed"])
            self.assertEqual({f["rule"] for f in v_bad["failures"]}, {"no_low_rcount_dpas", "no_opencl_xmx_scalar_slm"})
            v_ok = xe_isa_audit.xe_isa_verify(
                dump_dir=root,
                expect=["dpas", "dpasw", "no_low_rcount_dpas", "no_opencl_xmx_scalar_slm"],
                kernel_re="k_xmx_clean_dpasw",
            )
            self.assertTrue(v_ok["passed"])

            ares = xe_isa_audit.xe_audit(dump_dir=root, src_dirs=[root])
            self.assertEqual(ares["summary"]["low_rcount_dpas"], 1)
            self.assertEqual(ares["summary"]["xmx_scalar_slm"], 1)
            traps = ares["xe_source_traps"]
            self.assertEqual(sum(1 for t in traps if t["code"] == "OPENCL_XMX_MISSING_REQD_SG"), 1)
            self.assertEqual(sum(1 for t in traps if t["code"] == "OPENCL_XMX_A_TYPE_MISMATCH"), 2)

            # 3) Profiler ComputeBasic hotspots: canonical `diagnoses` (not `diagnostics`) + XMX/DP4a/Send/GRF256 rules + fallback when OA empty
            ut_stdout = (
                "=== Kernel Properties ===\n"
                "Kernel, Compiled, SIMD, Number of Arguments, SLM Per Work Group, Private Memory Per Thread, Spill Memory Per Thread, Register File Size Per Thread\n"
                '"k_gemm_dp4a", AOT, 16, 6, 0, 0, 0, 128\n'
                '"k_xmx_slow", AOT, 8, 6, 8192, 0, 0, 256\n'
                "\n"
                "Kernel,GpuTime,GpuBusy,XveActive,XveStall,XmxActive,SendActive,XveThreadOccupancy\n"
                '"k_gemm_dp4a",4430000,98.0,62.0,30.0,0.0,55.0,85.0\n'
                '"k_xmx_slow",1200000,95.0,40.0,48.0,18.0,58.0,50.0\n'
            )
            hot_kernels = xe_profiler._parse_unitrace_metric_query(root, ut_stdout)
            by_k = {k["short_name"]: k for k in hot_kernels}
            self.assertIn("diagnoses", by_k["k_gemm_dp4a"])
            dp4a_pats = {d["pattern"] for d in by_k["k_gemm_dp4a"]["diagnoses"]}
            xmx_pats = {d["pattern"] for d in by_k["k_xmx_slow"]["diagnoses"]}
            self.assertTrue({"XE_XMX_ZERO_IN_GEMM", "XE_SEND_BOUND"}.issubset(dp4a_pats))
            self.assertTrue({"XE_XMX_UNDERUTILIZED", "XE_XMX_GRF256_OCC_DROP", "XE_EU_STALLED_BOUND", "XE_SEND_BOUND"}.issubset(xmx_pats))

            # Fallback test: xe KMD 7.0 Device Timing Summary + Kernel Properties with 0 OA metric rows MUST NOT return kernels=[]
            ut_fallback = (
                "=== Device Timing Summary ===\n"
                "== L0 Backend ==\n"
                "Kernel, Calls, Time (ns), Time (%), Average (ns), Min (ns), Max (ns)\n"
                '"k_xmx_dpasw_8x8", 17, 5452804, 15.27, 320753, 307812, 399895\n'
                "\n"
                "=== Kernel Properties ===\n"
                "Kernel, Compiled, SIMD, Number of Arguments, SLM Per Work Group, Private Memory Per Thread, Spill Memory Per Thread, Register File Size Per Thread\n"
                '"k_xmx_dpasw_8x8", AOT, 8, 6, 8192, 0, 256, 256\n'
            )
            fb_kernels = xe_profiler._parse_unitrace_metric_query(root, ut_fallback)
            self.assertEqual(len(fb_kernels), 1)
            self.assertEqual(fb_kernels[0]["short_name"], "k_xmx_dpasw_8x8")
            self.assertGreater(fb_kernels[0]["duration_us"], 300.0)
            self.assertIn("LOCAL_MEM_SPILL", {d["pattern"] for d in fb_kernels[0]["diagnoses"]})

            # 4) End-to-end manifest + KB routing + CLI formatting (`_print_ncu_summary` on xe_hotspots without KeyError!)
            fake_hot = {"kind": "xe_hotspots", "source": "unitrace", "kernels": hot_kernels}
            m = triage_manifest.build_manifest(ncu_data=fake_hot, audit_data=ares, backend="sycl")
            cats = {f["category"] for f in m["findings"]}
            self.assertTrue({
                "AUDIT_XE_LOW_RCOUNT_DPAS",
                "AUDIT_XE_XMX_SCALAR_SLM",
                "AUDIT_XE_OPENCL_XMX_REQD_SG",
                "AUDIT_XE_OPENCL_XMX_A_TYPE",
                "NCU_KERNEL_TRIAGE",
            }.issubset(cats))

            pairs = kb_routing.surface_kb_pairs_for_signals(
                [
                    "AUDIT_XE_LOW_RCOUNT_DPAS",
                    "AUDIT_XE_XMX_SCALAR_SLM",
                    "AUDIT_XE_OPENCL_XMX_REQD_SG",
                    "AUDIT_XE_OPENCL_XMX_A_TYPE",
                ],
                max_pairs=4,
            )
            self.assertEqual(len(pairs), 4)
            for p in pairs:
                self.assertIsNotNone(p["anti"])
                self.assertIsNotNone(p["win"])

            buf_ncu = io.StringIO()
            with contextlib.redirect_stdout(buf_ncu):
                cli_format._print_ncu_summary(fake_hot)
            self.assertIn("XE_XMX_ZERO_IN_GEMM", buf_ncu.getvalue())
            self.assertIn("XE_XMX_UNDERUTILIZED", buf_ncu.getvalue())

            buf_aud = io.StringIO()
            with contextlib.redirect_stdout(buf_aud):
                cli_format._print_audit_summary(ares)
            self.assertIn("XE_LOW_RCOUNT_DPAS", buf_aud.getvalue())
            self.assertIn("XE_XMX_SCALAR_SLM", buf_aud.getvalue())

    def test_campaign5_block_read_uc_misalign_event_pool_churn_and_dpasw_spill_crossover(self) -> None:
        from gpu_diag_lib import kb_routing

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # 1) ISA: 128-GRF spilled dpas (try dpasw!) vs 128-GRF clean dpasw vs 256-GRF dpas+FMA co-issue degradation
            (root / ".ze_info").write_text(
                "version: '1.74'\n"
                "kernels:\n"
                "  - name: k_dpas_4x2_spill128\n"
                "    execution_env:\n"
                "      grf_count: 128\n"
                "      simd_size: 8\n"
                "      has_dpas: true\n"
                "      spill_size: 1024\n"
                "  - name: k_dpasw_4x2_clean128\n"
                "    execution_env:\n"
                "      grf_count: 128\n"
                "      simd_size: 8\n"
                "      has_dpas: true\n"
                "      spill_size: 0\n"
                "  - name: k_dpas_coissue_grf256\n"
                "    execution_env:\n"
                "      grf_count: 256\n"
                "      simd_size: 8\n"
                "      has_dpas: true\n"
                "      spill_size: 0\n",
                encoding="utf-8",
            )
            (root / ".text.k_dpas_4x2_spill128.asm").write_text(
                "send.dc0 (16|M0) null r2 r54:8 0x0 0x020F3001 // hword scratch block write x8\n"
                + "dpas.8x8 (8|M0) r40:d r40:d r30:b r20.0:b {Atomic}\n" * 8,
                encoding="utf-8",
            )
            (root / ".text.k_dpasw_4x2_clean128.asm").write_text(
                "dpasw.8x8 (8|M0) r40:d r40:d r30:b r20.0:b {Atomic}\n" * 8,
                encoding="utf-8",
            )
            (root / ".text.k_dpas_coissue_grf256.asm").write_text(
                "dpasw.8x8 (8|M0) r40:d r40:d r30:b r20.0:b {Atomic}\n" * 8
                + "mad (8|M0) r10.0<1>:f r10.0<1;1,0>:f r12.0<1;1,0>:f r14.0<1;1,0>:f\n" * 4,
                encoding="utf-8",
            )

            # 2) OpenCL source: misaligned block_read_uc* vs aligned multiples-of-4 & ALIGN4_OK & uint* block_read4
            (root / "block_read_cases.cl").write_text(
                "__kernel void k_bad_uc(__global const uchar* in, __global const uint* uin, int off_b, int idx, int sg) {\n"
                "  uchar16 a = intel_sub_group_block_read_uc16(in + off_b);\n"
                "  uchar4 b = intel_sub_group_block_read_uc4(in + idx);\n"
                "  // Clean aligned cases MUST NOT trigger:\n"
                "  uchar16 c = intel_sub_group_block_read_uc16(in + sg * 256);\n"
                "  uchar16 d = intel_sub_group_block_read_uc16(in + (off_b << 2));\n"
                "  uchar16 e = intel_sub_group_block_read_uc16(in + (off_b & ~3));\n"
                "  uchar16 f = intel_sub_group_block_read_uc16(in);\n"
                "  uchar16 g = intel_sub_group_block_read_uc16(in + off_b); // ALIGN4_OK\n"
                "  uint4 h = intel_sub_group_block_read4(uin + off_b);\n"
                "}\n",
                encoding="utf-8",
            )

            # 3) Level Zero host source: zeEventPoolCreate inside for/while loop vs one-time init() & commented line
            (root / "l0_events.cpp").write_text(
                "void init(ze_context_handle_t ctx, ze_device_handle_t dev, ze_event_pool_desc_t* d, ze_event_pool_handle_t* p) {\n"
                "  zeEventPoolCreate(ctx, d, 1, &dev, p);\n"
                "}\n"
                "void hot_loop(ze_context_handle_t ctx, ze_device_handle_t dev, ze_event_pool_desc_t* d, ze_event_pool_handle_t* p, int n) {\n"
                "  for (int i = 0; i < n; i++) {\n"
                "    zeEventPoolCreate(ctx, d, 1, &dev, p);\n"
                "  }\n"
                "  while (n-- > 0) {\n"
                "    // zeEventPoolCreate(ctx, d, 1, &dev, p);\n"
                "    zeEventPoolCreate(ctx, d, 1, &dev, p);\n"
                "  }\n"
                "}\n",
                encoding="utf-8",
            )

            ares = xe_isa_audit.xe_audit(dump_dir=root, src_dirs=[root])
            self.assertEqual(ares["summary"]["dpas_spill_try_dpasw"], 1)
            self.assertEqual(ares["xe_dpas_spill_try_dpasw_warnings"][0]["symbol"], "k_dpas_4x2_spill128")
            co256 = [c for c in ares["xe_coissue_opportunities"] if c["symbol"] == "k_dpas_coissue_grf256"]
            self.assertEqual(len(co256), 1)
            self.assertIn("256", co256[0]["advice"])

            traps = ares["xe_source_traps"]
            uc_hits = [t for t in traps if t["code"] == "OPENCL_BLOCK_READ_UC_MISALIGN"]
            ep_hits = [t for t in traps if t["code"] == "L0_EVENT_POOL_IN_LOOP"]
            self.assertEqual(len(uc_hits), 2)
            self.assertEqual(len(ep_hits), 2)

            # 4) Unitrace Chrome JSON: event_pool_create_calls >= 10 -> XE_EVENT_POOL_CHURN; < 10 -> no warning
            bad_trace_json = root / "ut_pool_churn.json"
            bad_trace_json.write_text(
                json.dumps({
                    "traceEvents": [
                        {"ph": "X", "cat": "l0", "name": "zeEventPoolCreate", "ts": i * 300, "dur": 228.0}
                        for i in range(12)
                    ] + [
                        {"ph": "X", "cat": "gpu_op", "name": "k_e4_nop", "ts": 5000, "dur": 10.0}
                    ]
                }),
                encoding="utf-8",
            )
            ut_bad = xe_profiler._parse_unitrace_chrome_json(bad_trace_json)
            self.assertEqual(ut_bad["event_pool_create_calls"], 12)
            self.assertGreater(ut_bad["event_pool_create_ms"], 2.0)

            ok_trace_json = root / "ut_pool_init.json"
            ok_trace_json.write_text(
                json.dumps({
                    "traceEvents": [
                        {"ph": "X", "cat": "l0", "name": "zeEventPoolCreate", "ts": i * 300, "dur": 200.0}
                        for i in range(3)
                    ]
                }),
                encoding="utf-8",
            )
            ut_ok = xe_profiler._parse_unitrace_chrome_json(ok_trace_json)
            self.assertEqual(ut_ok["event_pool_create_calls"], 3)

            # 5) End-to-end manifest + KB routing + CLI formatting
            fake_trace = {
                "kind": "xe_trace",
                "source": "unitrace",
                "summary": {"gpu_idle_ms": 0.5, "gpu_idle_pct": 1.0, "h2d_calls": 0, "d2h_calls": 0, "pageable_memcpy_calls": 0},
                "autonomy": {"ok": True, "violations": []},
                "warnings": ["XE_EVENT_POOL_CHURN: 12 zeEventPoolCreate calls (2.74 ms; 228 us/launch vs 2.12 us counter-based)"],
                "kernels": [],
                "idle_gap_chains": [],
            }
            m = triage_manifest.build_manifest(nsys_data=fake_trace, audit_data=ares, backend="sycl")
            cats = {f["category"] for f in m["findings"]}
            self.assertTrue({
                "AUDIT_XE_OPENCL_BLOCK_READ_UC_MISALIGN",
                "AUDIT_XE_EVENT_POOL_IN_LOOP",
                "AUDIT_XE_DPAS_SPILL_TRY_DPASW",
                "NSYS_XE_EVENT_POOL_CHURN",
            }.issubset(cats))

            pairs = kb_routing.surface_kb_pairs_for_signals(
                [
                    "AUDIT_XE_OPENCL_BLOCK_READ_UC_MISALIGN",
                    "AUDIT_XE_EVENT_POOL_IN_LOOP",
                    "AUDIT_XE_DPAS_SPILL_TRY_DPASW",
                    "NSYS_XE_EVENT_POOL_CHURN",
                ],
                max_pairs=4,
            )
            self.assertEqual(len(pairs), 4)
            by_sig = {p["signal"]: p for p in pairs}
            self.assertEqual(
                (by_sig["AUDIT_XE_OPENCL_BLOCK_READ_UC_MISALIGN"]["win"] or {}).get("id"),
                "xe1-subgroup-ballot-igc-atomic-coalescing-and-block-read-uc-align-trap",
            )
            self.assertEqual(
                (by_sig["AUDIT_XE_DPAS_SPILL_TRY_DPASW"]["win"] or {}).get("id"),
                "xe1-opencl-dpasw-4x2-grf128-spill-cliff-and-xve-coissue-knee",
            )
            self.assertEqual(
                (by_sig["NSYS_XE_EVENT_POOL_CHURN"]["anti"] or {}).get("id"),
                "xe1-l0-event-pool-churn-kernel-timestamp-and-counter-based-events",
            )
            self.assertEqual(
                (by_sig["AUDIT_XE_EVENT_POOL_IN_LOOP"]["anti"] or {}).get("id"),
                "xe1-l0-event-pool-churn-kernel-timestamp-and-counter-based-events",
            )
            for p in pairs:
                self.assertIsNotNone(p["anti"])
                self.assertIsNotNone(p["win"])

            buf_aud = io.StringIO()
            with contextlib.redirect_stdout(buf_aud):
                cli_format._print_audit_summary(ares)
            self.assertIn("XE_DPAS_SPILL_TRY_DPASW", buf_aud.getvalue())

    def test_campaign6_xmx_dtype_matrix_phantom_dummy_dpas_asymmetric_and_exact_a_width(self) -> None:
        from gpu_diag_lib import kb_routing

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # 1) ISA: Xe1 phantom null-src0 bloat + wide-A i8_i4 vs clean transposed i4_i8 vs Xe2 SIMD16 i8_i4+tf32 vs Xe1 i2_i2
            (root / ".ze_info").write_text(
                "version: '1.74'\n"
                "kernels:\n"
                "  - name: k_xe1_i8_i4_bad\n"
                "    execution_env:\n"
                "      grf_count: 128\n"
                "      simd_size: 8\n"
                "      has_dpas: true\n"
                "      spill_size: 0\n"
                "  - name: k_xe1_i4_i8_clean\n"
                "    execution_env:\n"
                "      grf_count: 128\n"
                "      simd_size: 8\n"
                "      has_dpas: true\n"
                "      spill_size: 0\n"
                "  - name: k_xe2_i8_i4_tf32\n"
                "    execution_env:\n"
                "      grf_count: 128\n"
                "      simd_size: 16\n"
                "      has_dpas: true\n"
                "      spill_size: 0\n"
                "  - name: k_xe1_i2_i2\n"
                "    execution_env:\n"
                "      grf_count: 128\n"
                "      simd_size: 8\n"
                "      has_dpas: true\n"
                "      spill_size: 0\n",
                encoding="utf-8",
            )
            (root / ".text.k_xe1_i8_i4_bad.asm").write_text(
                "dpas.8x8 (8|M0) r49:d null:d r49:s4 r49.0:b {Atomic}\n"
                "dpas.8x8 (8|M0) r49:d r49:d r20:s4 r57.0:b {Atomic}\n"
                "dpas.8x8 (8|M0) r41:d null:d r41:s4 r41.0:b {Atomic}\n"
                "dpas.8x8 (8|M0) r41:d r41:d r20:s4 r57.0:b {$5}\n",
                encoding="utf-8",
            )
            (root / ".text.k_xe1_i4_i8_clean.asm").write_text(
                # Legitimate zero-init (different regs!) + at most 1 prologue dummy MUST PASS
                "dpas.8x8 (8|M0) r24:d null:d r16:b r8.0:s4 {Atomic}\n"
                "dpas.8x8 (8|M0) r49:d null:d r49:b r49.0:s4 {Atomic}\n"
                "dpas.8x8 (8|M0) r49:d r49:d r20:b r57.0:s4 {$5}\n",
                encoding="utf-8",
            )
            (root / ".text.k_xe2_i8_i4_tf32.asm").write_text(
                "dpas.8x8 (16|M0) r28:d null:d r24:s4 r5.0:b {$6}\n"
                "dpas.8x8 (16|M0) r27:f null:f r19:tf32 r11.0:tf32 {$2}\n",
                encoding="utf-8",
            )
            (root / ".text.k_xe1_i2_i2.asm").write_text(
                "dpas.8x8 (8|M0) r52:d r52:d r20:s2 r10.0:s2 {$3}\n",
                encoding="utf-8",
            )

            # 2) OpenCL source: exact (a_bits*K)/sg_size law + Xe1/Xe2 unsupported arch op traps
            (root / "xmx_exact_widths.cl").write_text(
                # CLEAN Xe1 SIMD8 calls (short8 for i4_i8_k32 & i2_i2_k64, char8 for i2_i8_k32 — MUST NOT false-positive!)
                "__attribute__((intel_reqd_sub_group_size(8)))\n"
                "__kernel void k_xe1_i4_i8_ok(__global int* o) {\n"
                "  short8 a = (short8)(0); int8 b = (int8)(0);\n"
                "  int8 c = intel_sub_group_i4_i8_matrix_mad_k32(a, b, (int8)(0));\n"
                "  o[0] = c.s0;\n"
                "}\n"
                "__attribute__((intel_reqd_sub_group_size(8)))\n"
                "__kernel void k_xe1_i2_i2_ok(__global int* o) {\n"
                "  short8 a = (short8)(0); int4 b = (int4)(0);\n"
                "  int8 c = intel_sub_group_i2_i2_matrix_mad_k64(a, b, (int8)(0));\n"
                "  o[0] = c.s0;\n"
                "}\n"
                "__attribute__((intel_reqd_sub_group_size(8)))\n"
                "__kernel void k_xe1_i2_i8_ok(__global int* o) {\n"
                "  char8 a = (char8)(0); int8 b = (int8)(0);\n"
                "  int8 c = intel_sub_group_i2_i8_matrix_mad_k32(a, b, (int8)(0));\n"
                "  o[0] = c.s0;\n"
                "}\n"
                # CLEAN Xe2 SIMD16 calls (char8 for i4_i8_k32, float4 for tf32_k8 — MUST NOT false-positive!)
                "__attribute__((intel_reqd_sub_group_size(16)))\n"
                "__kernel void k_xe2_i4_i8_ok(__global int* o) {\n"
                "  char8 a = (char8)(0); int8 b = (int8)(0);\n"
                "  int8 c = intel_sub_group_i4_i8_matrix_mad_k32(a, b, (int8)(0));\n"
                "  o[0] = c.s0;\n"
                "}\n"
                "__attribute__((intel_reqd_sub_group_size(16)))\n"
                "__kernel void k_xe2_tf32_ok(__global float* o) {\n"
                "  float4 a = (float4)(0.0f); float8 b = (float8)(0.0f);\n"
                "  float8 c = intel_sub_group_tf32_tf32_matrix_mad_k8(a, b, (float8)(0.0f));\n"
                "  o[0] = c.s0;\n"
                "}\n"
                # BAD #1: Xe1 SIMD8 i4_i8_k32 given int8 instead of short8 -> OPENCL_XMX_A_TYPE_MISMATCH
                "__attribute__((intel_reqd_sub_group_size(8)))\n"
                "__kernel void k_xe1_i4_i8_wrong_a(__global int* o) {\n"
                "  int8 a = (int8)(0); int8 b = (int8)(0);\n"
                "  int8 c = intel_sub_group_i4_i8_matrix_mad_k32(a, b, (int8)(0));\n"
                "  o[0] = c.s0;\n"
                "}\n"
                # BAD #2: Xe1 SIMD8 calling tf32_tf32 -> OPENCL_XMX_UNSUPPORTED_ARCH_OP
                "__attribute__((intel_reqd_sub_group_size(8)))\n"
                "__kernel void k_xe1_tf32_bad(__global float* o) {\n"
                "  float8 a = (float8)(0.0f); float8 b = (float8)(0.0f);\n"
                "  float8 c = intel_sub_group_tf32_tf32_matrix_mad_k8(a, b, (float8)(0.0f));\n"
                "  o[0] = c.s0;\n"
                "}\n"
                # BAD #3: Xe2 SIMD16 calling split_matrix_mad (dpasw removed on Xe2!) -> OPENCL_XMX_UNSUPPORTED_ARCH_OP
                "__attribute__((intel_reqd_sub_group_size(16)))\n"
                "__kernel void k_xe2_split_bad(__global int* o) {\n"
                "  short4 a = (short4)(0); int8 b = (int8)(0);\n"
                "  int8 c = intel_sub_group_i8_i8_split_matrix_mad_k32(a, b, (int8)(0));\n"
                "  o[0] = c.s0;\n"
                "}\n",
                encoding="utf-8",
            )

            # Verify declarative xe-isa-verify rules
            v_bad = xe_isa_audit.xe_isa_verify(
                dump_dir=root,
                expect=["dpas", "no_dummy_dpas_null_src", "no_asymmetric_wide_a_dpas"],
                kernel_re="k_xe1_i8_i4_bad",
            )
            self.assertFalse(v_bad["passed"])
            self.assertEqual({f["rule"] for f in v_bad["failures"]}, {"no_dummy_dpas_null_src", "no_asymmetric_wide_a_dpas"})

            v_ok1 = xe_isa_audit.xe_isa_verify(
                dump_dir=root,
                expect=["dpas", "no_dummy_dpas_null_src", "no_asymmetric_wide_a_dpas"],
                kernel_re="k_xe1_i4_i8_clean",
            )
            self.assertTrue(v_ok1["passed"])

            v_ok2 = xe_isa_audit.xe_isa_verify(
                dump_dir=root,
                expect=["dpas", "dpas_tf32", "no_dummy_dpas_null_src", "no_asymmetric_wide_a_dpas"],
                kernel_re="k_xe2_i8_i4_tf32",
            )
            self.assertTrue(v_ok2["passed"])

            v_ok3 = xe_isa_audit.xe_isa_verify(
                dump_dir=root,
                expect=["dpas", "dpas_int2"],
                kernel_re="k_xe1_i2_i2",
            )
            self.assertTrue(v_ok3["passed"])

            ares = xe_isa_audit.xe_audit(dump_dir=root, src_dirs=[root])
            self.assertEqual(ares["summary"]["dummy_dpas_bloat"], 1)
            self.assertEqual(ares["summary"]["asymmetric_wide_a_dpas"], 1)
            self.assertEqual(ares["xe_dummy_dpas_bloat_warnings"][0]["symbol"], "k_xe1_i8_i4_bad")
            self.assertEqual(ares["xe_asymmetric_wide_a_dpas_warnings"][0]["symbol"], "k_xe1_i8_i4_bad")

            traps = ares["xe_source_traps"]
            at_hits = [t for t in traps if t["code"] == "OPENCL_XMX_A_TYPE_MISMATCH"]
            arch_hits = [t for t in traps if t["code"] == "OPENCL_XMX_UNSUPPORTED_ARCH_OP"]
            self.assertEqual(len(at_hits), 1)
            self.assertEqual(len(arch_hits), 2)

            m = triage_manifest.build_manifest(audit_data=ares, backend="sycl")
            cats = {f["category"] for f in m["findings"]}
            self.assertTrue({
                "AUDIT_XE_DUMMY_DPAS_BLOAT",
                "AUDIT_XE_ASYMMETRIC_WIDE_A_DPAS",
                "AUDIT_XE_OPENCL_XMX_ARCH_OP",
                "AUDIT_XE_OPENCL_XMX_A_TYPE",
            }.issubset(cats))

            pairs = kb_routing.surface_kb_pairs_for_signals(
                [
                    "AUDIT_XE_DUMMY_DPAS_BLOAT",
                    "AUDIT_XE_ASYMMETRIC_WIDE_A_DPAS",
                    "AUDIT_XE_OPENCL_XMX_ARCH_OP",
                ],
                max_pairs=4,
            )
            self.assertEqual(len(pairs), 3)
            by_sig = {p["signal"]: p for p in pairs}
            self.assertEqual(
                (by_sig["AUDIT_XE_DUMMY_DPAS_BLOAT"]["anti"] or {}).get("id"),
                "xe1-xmx-asymmetric-dpas-phantom-null-src0-bloat-and-transpose-win",
            )
            self.assertEqual(
                (by_sig["AUDIT_XE_OPENCL_XMX_ARCH_OP"]["win"] or {}).get("id"),
                "xe1-xmx-dtype-matrix-vnni-layouts-sign-ftz-and-xe2-parity",
            )
            for p in pairs:
                self.assertIsNotNone(p["anti"])
                self.assertIsNotNone(p["win"])

            buf_aud = io.StringIO()
            with contextlib.redirect_stdout(buf_aud):
                cli_format._print_audit_summary(ares)
            self.assertIn("XE_DUMMY_DPAS_BLOAT", buf_aud.getvalue())
            self.assertIn("XE_ASYMMETRIC_WIDE_A_DPAS", buf_aud.getvalue())

    def test_campaign7_xmx_sfu_clash_abs_diff_uchar4_and_cache_config_noop(self) -> None:
        from gpu_diag_lib import kb_routing

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / ".ze_info").write_text(
                "version: '1.74'\n"
                "kernels:\n"
                "  - name: k_xmx_sfu_bad\n"
                "    execution_env:\n"
                "      grf_count: 128\n"
                "      simd_size: 8\n"
                "      has_dpas: true\n"
                "      spill_size: 0\n"
                "  - name: k_xmx_epilogue_ok\n"
                "    execution_env:\n"
                "      grf_count: 128\n"
                "      simd_size: 8\n"
                "      has_dpas: true\n"
                "      spill_size: 0\n",
                encoding="utf-8",
            )
            # Positive: >=8 dpas AND >=4 math.* SFU ops -> XMX+SFU clash (+32..45% on Xe1)
            (root / ".text.k_xmx_sfu_bad.asm").write_text(
                "dpasw.8x8 (8|M0) r40:d r40:d r30:b r20.0:b {Atomic}\n" * 8
                + "math.exp (8|M0) r10.0<1>:f r12.0<1;1,0>:f\n" * 4,
                encoding="utf-8",
            )
            # Negative boundary: >=8 dpas with only 2 epilogue math.inv -> MUST PASS
            (root / ".text.k_xmx_epilogue_ok.asm").write_text(
                "dpasw.8x8 (8|M0) r40:d r40:d r30:b r20.0:b {Atomic}\n" * 8
                + "math.inv (8|M0) r10.0<1>:f r12.0<1;1,0>:f\n" * 2,
                encoding="utf-8",
            )
            (root / "bad_absdiff.cl").write_text(
                "__kernel void k_ad(__global const uint* a, __global uint* o) {\n"
                "  uchar4 x = as_uchar4(a[0]), y = as_uchar4(a[1]);\n"
                "  uchar4 d = abs_diff(x, y);\n"
                "  // uchar4 commented = abs_diff(x, y);\n"
                "  uint scalar_ok = abs_diff(a[0], a[1]);\n"
                "  o[0] = (uint)d.x + scalar_ok;\n"
                "}\n",
                encoding="utf-8",
            )
            (root / "cache_cfg.cpp").write_text(
                "void setup(ze_kernel_handle_t k) {\n"
                "  // zeKernelSetCacheConfig(k, ZE_CACHE_CONFIG_FLAG_LARGE_DATA);\n"
                "  zeKernelSetCacheConfig(k, ZE_CACHE_CONFIG_FLAG_LARGE_DATA);\n"
                "}\n",
                encoding="utf-8",
            )

            v_bad = xe_isa_audit.xe_isa_verify(dump_dir=root, expect=["dpas", "no_xmx_sfu_clash"], kernel_re="k_xmx_sfu_bad")
            self.assertFalse(v_bad["passed"])
            self.assertEqual({f["rule"] for f in v_bad["failures"]}, {"no_xmx_sfu_clash"})
            v_ok = xe_isa_audit.xe_isa_verify(dump_dir=root, expect=["dpas", "no_xmx_sfu_clash"], kernel_re="k_xmx_epilogue_ok")
            self.assertTrue(v_ok["passed"])

            ares = xe_isa_audit.xe_audit(dump_dir=root, src_dirs=[root])
            self.assertEqual(ares["summary"]["xmx_sfu_clash"], 1)
            self.assertEqual(ares["xe_xmx_sfu_clash_warnings"][0]["symbol"], "k_xmx_sfu_bad")
            traps = ares["xe_source_traps"]
            self.assertEqual(sum(1 for t in traps if t["code"] == "OPENCL_ABS_DIFF_UCHAR4_SCALARIZED"), 1)
            self.assertEqual(sum(1 for t in traps if t["code"] == "L0_CACHE_CONFIG_NOOP_DG2"), 1)

            m = triage_manifest.build_manifest(audit_data=ares, backend="sycl")
            cats = {f["category"] for f in m["findings"]}
            self.assertTrue({
                "AUDIT_XE_XMX_SFU_COISSUE_CLASH",
                "AUDIT_XE_ABS_DIFF_UCHAR4",
                "AUDIT_XE_CACHE_CONFIG_NOOP",
            }.issubset(cats))

            pairs = kb_routing.surface_kb_pairs_for_signals(
                ["AUDIT_XE_XMX_SFU_COISSUE_CLASH", "AUDIT_XE_ABS_DIFF_UCHAR4", "AUDIT_XE_CACHE_CONFIG_NOOP"],
                max_pairs=4,
            )
            self.assertEqual(len(pairs), 3)
            by_sig = {p["signal"]: p for p in pairs}
            self.assertEqual(
                (by_sig["AUDIT_XE_XMX_SFU_COISSUE_CLASH"]["win"] or {}).get("id"),
                "xe1-hidden-xve-bitops-bfe-bfn-sfu-xmx-clash-and-tmu-snorm8-dequant",
            )
            self.assertEqual(
                (by_sig["AUDIT_XE_CACHE_CONFIG_NOOP"]["win"] or {}).get("id"),
                "xe1-hidden-cs-wait-on-memory-host-function-and-mutable-cl-autonomy",
            )
            for p in pairs:
                self.assertIsNotNone(p["anti"])
                self.assertIsNotNone(p["win"])

            buf_aud = io.StringIO()
            with contextlib.redirect_stdout(buf_aud):
                cli_format._print_audit_summary(ares)
            self.assertIn("XE_XMX_SFU_COISSUE_CLASH", buf_aud.getvalue())

    def test_campaign7b_new_xe_kb_anti_detectors_and_routing_gaps(self) -> None:
        from gpu_diag_lib import kb_routing

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "host_traps.cpp").write_text(
                "void bad_l0(ze_context_handle_t ctx, ze_command_list_handle_t cl, uint32_t *ptr) {\n"
                "  // zeGraphCreateExt(ctx, &g, nullptr);\n"
                "  zeGraphCreateExt(ctx, &g, nullptr);\n"
                "  ze_event_pool_desc_t ep = {ZE_STRUCTURE_TYPE_EVENT_POOL_DESC, nullptr, ZE_EVENT_POOL_FLAG_KERNEL_TIMESTAMP, 16};\n"
                "  ze_event_pool_desc_t ep_ok = {ZE_STRUCTURE_TYPE_EVENT_POOL_DESC, nullptr, ZE_EVENT_POOL_FLAG_KERNEL_TIMESTAMP, 2}; // PROF_TIMESTAMP_OK\n"
                "  ze_memory_compression_hints_ext_desc_t ch = {ZE_STRUCTURE_TYPE_MEMORY_COMPRESSION_HINTS_EXT_DESC, nullptr, ZE_MEMORY_COMPRESSION_HINTS_EXT_FLAG_COMPRESSED};\n"
                "  zex_wait_on_mem_desc_t wd_bad = {ZEX_WAIT_ON_MEMORY_FLAG_GREATER_THAN_EQUAL, ZEX_MEM_ACTION_SCOPE_FLAG_DEVICE};\n"
                "  zexCommandListAppendWaitOnMemory(cl, &wd_bad, ptr, 1, nullptr, 0, nullptr);\n"
                "}\n"
                "void good_l0(ze_command_list_handle_t cl, uint32_t *ptr) {\n"
                "  zex_wait_on_mem_desc_t wd_ok = {ZEX_WAIT_ON_MEMORY_FLAG_GREATER_THAN_EQUAL, ZEX_MEM_ACTION_SCOPE_FLAG_HOST};\n"
                "  zexCommandListAppendWaitOnMemory(cl, &wd_ok, ptr, 1, nullptr, 0, nullptr);\n"
                "}\n",
                encoding="utf-8",
            )
            (root / "u8_acc.cl").write_text(
                "__attribute__((intel_reqd_sub_group_size(8)))\n"
                "__kernel void k_u8_bad(__global const uint8 *A, __global const uint8 *B, __global uint8 *C) {\n"
                "  uint8 a = A[0], b = B[0], uacc = 0;\n"
                "  uacc = intel_sub_group_u8_u8_matrix_mad_k32(a, b, uacc);\n"
                "  C[0] = uacc;\n"
                "}\n"
                "__attribute__((intel_reqd_sub_group_size(8)))\n"
                "__kernel void k_u8_ok(__global const uint8 *A, __global const uint8 *B, __global int8 *C) {\n"
                "  uint8 a = A[0], b = B[0];\n"
                "  int8 acc = 0;\n"
                "  acc = intel_sub_group_u8_u8_matrix_mad_k32(a, b, acc);\n"
                "  C[0] = acc;\n"
                "}\n",
                encoding="utf-8",
            )

            ares = xe_isa_audit.xe_audit(src_dirs=[root])
            traps = ares["xe_source_traps"]
            by_code = {}
            for t in traps:
                by_code.setdefault(t["code"], []).append(t)

            self.assertEqual(len(by_code.get("L0_GRAPH_CREATE_UNSUPPORTED_DG2", [])), 1)
            self.assertEqual(len(by_code.get("L0_EVENT_POOL_KERNEL_TIMESTAMP", [])), 1)
            self.assertEqual(len(by_code.get("CCS_NOOP_I915", [])), 1)
            self.assertEqual(len(by_code.get("L0_ZEX_WAIT_MEM_MISSING_HOST_SCOPE", [])), 1)
            self.assertEqual(len(by_code.get("OPENCL_XMX_UNSIGNED_ACC_TYPE", [])), 1)

            m = triage_manifest.build_manifest(audit_data=ares, backend="sycl")
            cats = {f["category"] for f in m["findings"]}
            self.assertTrue({
                "AUDIT_XE_GRAPH_CREATE_UNSUPPORTED",
                "AUDIT_XE_EVENT_POOL_KERNEL_TIMESTAMP",
                "AUDIT_XE_CCS_NOOP_DG2",
                "AUDIT_XE_ZEX_MEM_MISSING_HOST_SCOPE",
                "AUDIT_XE_OPENCL_XMX_UNSIGNED_ACC",
            }.issubset(cats))
            self.assertNotIn("AUDIT_XE_SOURCE_TRAP", cats)

            sigs = [
                "AUDIT_XE_GRAPH_CREATE_UNSUPPORTED",
                "AUDIT_XE_EVENT_POOL_KERNEL_TIMESTAMP",
                "AUDIT_XE_CCS_NOOP_DG2",
                "AUDIT_XE_ZEX_MEM_MISSING_HOST_SCOPE",
                "AUDIT_XE_OPENCL_XMX_UNSIGNED_ACC",
                "NSYS_XE_SLPC_600MHZ_STUCK",
                "AUDIT_XE_USM_SHARED",
                "AUDIT_XE_SWSB_STALL",
                "AUDIT_XE_OPENCL_XMX_A_TYPE",
                "AUDIT_XE_DPAS_SPILL_TRY_DPASW",
            ]
            pairs = kb_routing.surface_kb_pairs_for_signals(sigs, max_pairs=len(sigs))
            self.assertEqual(len(pairs), len(sigs))
            by_sig = {p["signal"]: p for p in pairs}
            for s in sigs:
                self.assertIsNotNone(by_sig[s]["anti"], f"missing anti for {s}")
                self.assertIsNotNone(by_sig[s]["win"], f"missing win for {s}")
            self.assertEqual(
                by_sig["AUDIT_XE_ZEX_MEM_MISSING_HOST_SCOPE"]["win"]["id"],
                "xe1-hidden-cs-wait-on-memory-host-function-and-mutable-cl-autonomy",
            )
            self.assertEqual(
                by_sig["AUDIT_XE_OPENCL_XMX_UNSIGNED_ACC"]["win"]["id"],
                "xe1-xmx-dtype-matrix-vnni-layouts-sign-ftz-and-xe2-parity",
            )
            self.assertEqual(
                by_sig["NSYS_XE_SLPC_600MHZ_STUCK"]["win"]["id"],
                "xe1-slpc-600mhz-pl1-2000mhz-and-dg2-pcie-bridge-quirks",
            )
            self.assertEqual(
                by_sig["AUDIT_XE_USM_SHARED"]["win"]["id"],
                "xe1-d2h-bcs0-choke-no-bycpu-import-and-fused-eu-d2h",
            )
            self.assertEqual(
                by_sig["AUDIT_XE_OPENCL_XMX_A_TYPE"]["anti"]["id"],
                "xe1-xmx-asymmetric-dpas-phantom-null-src0-bloat-and-transpose-win",
            )

    def test_campaign8_cuda_metal_transfer_tanh_generic_slm_shfl_lut_and_dpas_mach(self) -> None:
        from gpu_diag_lib import kb_routing

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / ".ze_info").write_text(
                "version: '1.74'\n"
                "kernels:\n"
                "  - name: k_dpas_mach_bad\n"
                "    execution_env:\n"
                "      grf_count: 128\n"
                "      simd_size: 8\n"
                "      has_dpas: true\n"
                "      spill_size: 0\n"
                "  - name: k_dpas_clean\n"
                "    execution_env:\n"
                "      grf_count: 128\n"
                "      simd_size: 8\n"
                "      has_dpas: true\n"
                "      spill_size: 0\n",
                encoding="utf-8",
            )
            (root / ".text.k_dpas_mach_bad.asm").write_text(
                "dpasw.8x8 (8|M0) r40:d r40:d r30:b r20.0:b {Atomic}\n" * 8
                + "mach (8|M0) r10:d r12:d r14:d\n" * 16,
                encoding="utf-8",
            )
            (root / ".text.k_dpas_clean.asm").write_text(
                "dpasw.8x8 (8|M0) r40:d r40:d r30:b r20.0:b {Atomic}\n" * 8
                + "mach (8|M0) r10:d r12:d r14:d\n",
                encoding="utf-8",
            )
            (root / "c8_traps.cl").write_text(
                "__kernel void k_c8(__global float *G, __global const uint *W, __global float *O, int use_local) {\n"
                "  __local float smem[256];\n"
                "  float x = G[0];\n"
                "  float s_bad = 0.5f * x * (1.0f + tanh(0.5f * x));\n"
                "  float s_ok = tanh(x); // TANH_EXACT_OK\n"
                "  float *p_bad = use_local ? (float *)smem : (float *)G;\n"
                "  __local float *p_ok = smem;\n"
                "  uint w = W[0];\n"
                "  float lut_bad = sub_group_shuffle(x, (int)(w & 15u));\n"
                "  float lut_ok = sub_group_shuffle(x, 0);\n"
                "  O[0] = s_bad + s_ok + p_bad[0] + p_ok[0] + lut_bad + lut_ok;\n"
                "}\n",
                encoding="utf-8",
            )

            v_bad = xe_isa_audit.xe_isa_verify(dump_dir=root, expect=["dpas", "no_dpas_int_scale_mach"], kernel_re="k_dpas_mach_bad")
            self.assertFalse(v_bad["passed"])
            self.assertEqual({f["rule"] for f in v_bad["failures"]}, {"no_dpas_int_scale_mach"})
            v_ok = xe_isa_audit.xe_isa_verify(dump_dir=root, expect=["dpas", "no_dpas_int_scale_mach"], kernel_re="k_dpas_clean")
            self.assertTrue(v_ok["passed"])

            ares = xe_isa_audit.xe_audit(dump_dir=root, src_dirs=[root])
            self.assertEqual(ares["summary"]["dpas_int_scale_mach"], 1)
            self.assertEqual(ares["xe_dpas_int_scale_mach_warnings"][0]["symbol"], "k_dpas_mach_bad")
            traps = ares["xe_source_traps"]
            self.assertEqual(sum(1 for t in traps if t["code"] == "OPENCL_TANH_SILU_SLOWPATH"), 1)
            self.assertEqual(sum(1 for t in traps if t["code"] == "OPENCL_GENERIC_PTR_SLM_STRIP"), 1)
            self.assertEqual(sum(1 for t in traps if t["code"] == "OPENCL_SHFL_LUT_INDIRECT_GRF"), 1)

            m = triage_manifest.build_manifest(audit_data=ares, backend="sycl")
            cats = {f["category"] for f in m["findings"]}
            self.assertTrue({
                "AUDIT_XE_DPAS_INT_SCALE_MACH",
                "AUDIT_XE_TANH_SILU_SLOWPATH",
                "AUDIT_XE_GENERIC_PTR_SLM",
                "AUDIT_XE_SHFL_LUT_INDIRECT",
            }.issubset(cats))

            sigs = [
                "AUDIT_XE_DPAS_INT_SCALE_MACH",
                "AUDIT_XE_TANH_SILU_SLOWPATH",
                "AUDIT_XE_GENERIC_PTR_SLM",
                "AUDIT_XE_SHFL_LUT_INDIRECT",
                "AUDIT_XE_FENCE_UGM_EVICT",
            ]
            pairs = kb_routing.surface_kb_pairs_for_signals(sigs, max_pairs=len(sigs))
            self.assertEqual(len(pairs), len(sigs))
            by_sig = {p["signal"]: p for p in pairs}
            self.assertEqual(
                by_sig["AUDIT_XE_DPAS_INT_SCALE_MACH"]["win"]["id"],
                "xe1-dpasw-i16-scale-mach-cliff-ozaki-fma-mod-and-u64-atomic",
            )
            self.assertEqual(
                by_sig["AUDIT_XE_TANH_SILU_SLOWPATH"]["anti"]["id"],
                "xe1-tanh-silu-7x-trap-generic-slm-shfl-lut-and-xor-transpose",
            )
            self.assertEqual(
                by_sig["AUDIT_XE_FENCE_UGM_EVICT"]["win"]["id"],
                "xe1-tile-major-moe-l3-dedup-256grf-gdn-state-and-wy-bininv",
            )

            buf_aud = io.StringIO()
            with contextlib.redirect_stdout(buf_aud):
                cli_format._print_audit_summary(ares)
            self.assertIn("XE_DPAS_INT_SCALE_MACH", buf_aud.getvalue())

    def test_campaign12_13_mesa_anv_brw_parser_math_sync_and_atomic_fadd(self) -> None:
        # Real Mesa ANV 25.2.8 INTEL_DEBUG=cs Brw disassembly uses space-delimited `math exp`, `sync nop`, `sync bar`,
        # `sync allwr`, and `slm MsgDesc: ( atomic_fadd, ... )`.
        anv_asm = (
            "SIMD16 shader: 29 instructions. 0 loops. 100 cycles. 0:0 spills:fills.\n"
            "math exp(16)    g8<1>F          g6<8,8,1>F                      { align1 1H };\n"
            "math inv(16)    g9<1>F          g8<8,8,1>F                      { align1 1H };\n"
            "sync nop(1)                     null<0,1,0>UB                   { align1 WE_all 1N A@1 };\n"
            "sync allwr(1)                   null<0,1,0>UB                   { align1 WE_all 1N };\n"
            "sync bar(16)                    null<0,1,0>UB                   { align1 WE_all 1H };\n"
            "send(16)        nullUD          g7UD            g9UD            0x04040513 0x00000080\n"
            "                slm MsgDesc: ( atomic_fadd, a32, d32, V1, L1UC_L3WB ) { align1 1H $1 };\n"
        )
        m = xe_isa_audit._parse_xe_asm_block("anv_slm_fadd", anv_asm, "mesa_anv")
        self.assertEqual(m["math_sfu_ops"], 2)
        self.assertEqual(m["swsb_sync_nops"], 1)
        self.assertEqual(m["swsb_sync_all"], 1)
        self.assertEqual(m["barriers"], 1)
        self.assertEqual(m["atomic_fadd_ops"], 1)
        self.assertEqual(m["atomic_icas_ops"], 0)

    def test_campaign14_18_mem_advise_noop_and_zex_import_eu_zero_hazard(self) -> None:
        from gpu_diag_lib import kb_routing

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "host_c14.cpp").write_text(
                "void f(ze_command_list_handle_t cl, ze_device_handle_t dev, ze_driver_handle_t drv, void *p) {\n"
                "  zeCommandListAppendMemAdvise(cl, dev, p, 4096, ZE_MEMORY_ADVICE_SET_PREFERRED_LOCATION);\n"
                "  zexDriverImportExternalPointer(drv, p, 4096);\n"
                "  zexDriverImportExternalPointer(drv, p, 4096); // ZEX_IMPORT_DMA_ONLY_OK\n"
                "}\n",
                encoding="utf-8",
            )
            ares = xe_isa_audit.xe_audit(src_dirs=[root])
            traps = ares["xe_source_traps"]
            self.assertEqual(sum(1 for t in traps if t["code"] == "L0_MEM_ADVISE_NOOP_DG2"), 1)
            self.assertEqual(sum(1 for t in traps if t["code"] == "L0_ZEX_IMPORT_EU_ZERO_HAZARD"), 1)

            m = triage_manifest.build_manifest(audit_data=ares, backend="sycl")
            cats = {f["category"] for f in m["findings"]}
            self.assertTrue({"AUDIT_XE_MEM_ADVISE_NOOP", "AUDIT_XE_ZEX_IMPORT_EU_HAZARD"}.issubset(cats))
            pairs = kb_routing.surface_kb_pairs_for_signals(
                ["AUDIT_XE_MEM_ADVISE_NOOP", "AUDIT_XE_ZEX_IMPORT_EU_HAZARD"],
                max_pairs=2,
            )
            self.assertEqual(len(pairs), 2)
            for p in pairs:
                self.assertEqual(p["anti"]["id"], "xe1-spv-cache-ctrl-noop-zeximport-hugepage-eu-zero-and-ccsmode")

    def test_campaign19_20_madvise_odirect_efault_map_shared_ro_and_dflash_routing(self) -> None:
        from gpu_diag_lib import kb_routing

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "bad_odirect_usm.cpp").write_text(
                "void bad_od(ze_context_handle_t ctx, void **p) {\n"
                "  zeMemAllocHost(ctx, nullptr, 4096, 4096, p);\n"
                "  int fd = open(\"ple.bin\", O_RDONLY | O_DIRECT);\n"
                "}\n",
                encoding="utf-8",
            )
            (root / "bad_mmap_zex.cpp").write_text(
                "void bad_mm(ze_driver_handle_t drv, int fd) {\n"
                "  void *ple_map = mmap(nullptr, 4096, PROT_READ, MAP_SHARED, fd, 0);\n"
                "  zexDriverImportExternalPointer(drv, ple_map, 4096); // ZEX_IMPORT_DMA_ONLY_OK\n"
                "}\n",
                encoding="utf-8",
            )
            (root / "good_zerocopy.cpp").write_text(
                "void good_zc(ze_driver_handle_t drv, int fd) {\n"
                "  void *buf = mmap(nullptr, 4096, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);\n"
                "  madvise(buf, 4096, MADV_HUGEPAGE);\n"
                "  zexDriverImportExternalPointer(drv, buf, 4096); // ZEX_IMPORT_DMA_ONLY_OK\n"
                "  int f = open(\"ple.bin\", O_RDONLY | O_DIRECT);\n"
                "}\n",
                encoding="utf-8",
            )
            ares = xe_isa_audit.xe_audit(src_dirs=[root])
            traps = ares["xe_source_traps"]
            self.assertEqual(sum(1 for t in traps if t["code"] == "L0_ODIRECT_HOST_USM_EFAULT"), 1)
            self.assertEqual(sum(1 for t in traps if t["code"] == "L0_ZEX_IMPORT_MAP_SHARED_RO"), 1)
            self.assertEqual(sum(1 for t in traps if t["code"] == "PLE_MMAP_MADV_NORMAL_AMP"), 1)

            m = triage_manifest.build_manifest(audit_data=ares, backend="sycl")
            cats = {f["category"] for f in m["findings"]}
            self.assertTrue(
                {
                    "AUDIT_XE_ODIRECT_HOST_USM_EFAULT",
                    "AUDIT_XE_ZEX_IMPORT_MAP_SHARED_RO",
                    "AUDIT_XE_MMAP_MADV_NORMAL_AMP",
                }.issubset(cats)
            )
            for sig in (
                "AUDIT_XE_ODIRECT_HOST_USM_EFAULT",
                "AUDIT_XE_ZEX_IMPORT_MAP_SHARED_RO",
                "AUDIT_XE_MMAP_MADV_NORMAL_AMP",
            ):
                pairs = kb_routing.surface_kb_pairs_for_signals([sig], max_pairs=1)
                self.assertEqual(len(pairs), 1, f"Missing KB pair for {sig}")
                self.assertEqual(pairs[0]["anti"]["id"], "xe1-madvise-replacements-odirect-efault-zeximport-zerocopy-and-ple-amp")
            xmx_pair = kb_routing.surface_kb_pairs_for_signals(["NCU_XE_XMX_ZERO_IN_GEMM"], max_pairs=1)
            self.assertEqual(xmx_pair[0]["win"]["id"], "xe1-dflash-dspine-single-cycle-xmx-swapab-slm-verify-and-moe-union")

    def test_campaign21_26_ttm_residency_esimd_l3uc_and_lmhead_d2h_gates(self) -> None:
        from gpu_diag_lib import kb_routing

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "vram_overcommit.cpp").write_text(
                "void alloc_budget(ze_context_handle_t ctx, ze_device_handle_t dev, void **p, void *cold) {\n"
                "  // manage vram_budget\n"
                "  zeMemAllocDevice(ctx, nullptr, 1024, 64, dev, p);\n"
                "  zeContextEvictMemory(ctx, dev, cold, 1024);\n"
                "}\n",
                encoding="utf-8",
            )
            (root / "esimd_bad.cpp").write_text(
                "void gemm_l3uc() {\n"
                "  auto b = lsc_block_load<uint32_t, 64, lsc_data_size::default_size, cache_hint::streaming, cache_hint::uncached>(ptr);\n"
                "  auto b_ok = lsc_block_load<uint32_t, 64, lsc_data_size::default_size, cache_hint::streaming, cache_hint::uncached>(ptr); // ESIMD_L3UC_SMALL_M_OK\n"
                "  c = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(c, b, a);\n"
                "}\n",
                encoding="utf-8",
            )
            (root / "lmhead_d2h.cpp").write_text(
                "void read_out(ze_command_list_handle_t cl, float *h_logits, float *d_logits) {\n"
                "  zeCommandListAppendMemoryCopy(cl, h_logits, d_logits, 245760 * 4, nullptr, 0, nullptr);\n"
                "  zeCommandListAppendMemoryCopy(cl, h_logits, d_logits, 245760 * 4, nullptr, 0, nullptr); // LOGITS_D2H_REQUIRED_OK\n"
                "}\n",
                encoding="utf-8",
            )
            ares = xe_isa_audit.xe_audit(src_dirs=[root])
            traps = ares["xe_source_traps"]
            self.assertEqual(sum(1 for t in traps if t["code"] == "L0_VRAM_OVERCOMMIT_UNPINNED"), 1)
            self.assertEqual(sum(1 for t in traps if t["code"] == "ESIMD_L3UC_ON_LARGE_M_REUSE"), 1)
            self.assertEqual(sum(1 for t in traps if t["code"] == "OPENCL_LMHEAD_FULL_LOGITS_D2H"), 1)

            m = triage_manifest.build_manifest(audit_data=ares, backend="sycl")
            cats = {f["category"] for f in m["findings"]}
            self.assertTrue(
                {
                    "AUDIT_XE_VRAM_OVERCOMMIT_UNPINNED",
                    "AUDIT_XE_ESIMD_L3UC_REUSE_CLIFF",
                    "AUDIT_XE_LMHEAD_LOGITS_D2H",
                }.issubset(cats)
            )
            p1 = kb_routing.surface_kb_pairs_for_signals(["AUDIT_XE_VRAM_OVERCOMMIT_UNPINNED"], max_pairs=1)
            self.assertEqual(p1[0]["anti"]["id"], "xe1-8gib-vram-ttm-eviction-cliff-and-make-memory-resident")
            for sig in ("AUDIT_XE_ESIMD_L3UC_REUSE_CLIFF", "AUDIT_XE_LMHEAD_LOGITS_D2H"):
                p = kb_routing.surface_kb_pairs_for_signals([sig], max_pairs=1)
                self.assertEqual(p[0]["win"]["id"], "xe1-fused-lmhead-w4w8-esimd-prefetch-iq4nl-lut-and-vk-l0-interop")

    def test_campaign27_32_dg2_block2d_hang_paged_kv_perpage_and_topk_d2h_gates(self) -> None:
        from gpu_diag_lib import kb_routing

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # 1) ISA: load_block2d.ugm in DG2 audit MUST hard-fail (passed=False), yet PASS under --no-alchemist (Xe2 bmg-g21)
            (root / ".ze_info").write_text(
                "version: '1.74'\n"
                "kernels:\n"
                "  - name: k_esimd_load2d\n"
                "    execution_env:\n"
                "      grf_count: 128\n"
                "      simd_size: 16\n"
                "      has_dpas: true\n"
                "      spill_size: 0\n",
                encoding="utf-8",
            )
            (root / ".text.k_esimd_load2d.asm").write_text(
                "send.ugm (1|M0) r10 r2 null:0 0x0 0x2201403 // wr:1+0, rd:4; load_block2d.ugm.d8.a64\n"
                "dpas.8x8 (16|M0) r40:d r40:d r10:b r20.0:b {$2}\n",
                encoding="utf-8",
            )
            # 2) Source: per-page zeMemAllocDevice inside KV pool loop vs slab opt-out + D2H logits CPU nth_element vs opt-out
            (root / "paged_kv_bad.cpp").write_text(
                "void alloc_kv_pool(ze_context_handle_t ctx, ze_device_handle_t dev, void **page_table, int n) {\n"
                "  for (int i = 0; i < n; ++i) {\n"
                "    zeMemAllocDevice(ctx, nullptr, 4096, 64, dev, &page_table[i]);\n"
                "    zeMemAllocDevice(ctx, nullptr, 4096, 64, dev, &page_table[i]); // PAGED_KV_SLAB_OK\n"
                "  }\n"
                "  // Post-loop slab alloc MUST NOT trigger:\n"
                "  void *slab = nullptr;\n"
                "  zeMemAllocDevice(ctx, nullptr, 64 * 1024 * 1024, 2 * 1024 * 1024, dev, &slab);\n"
                "}\n",
                encoding="utf-8",
            )
            (root / "topk_cpu_bad.cpp").write_text(
                "void sample_cpu(ze_command_list_handle_t cl, float *h_logits, float *d_logits) {\n"
                "  zeCommandListAppendMemoryCopy(cl, h_logits, d_logits, 245760 * 4, nullptr, 0, nullptr); // LOGITS_D2H_REQUIRED_OK\n"
                "  std::nth_element(h_logits, h_logits + 64, h_logits + 245760);\n"
                "  std::nth_element(h_logits, h_logits + 64, h_logits + 245760); // CPU_TOPK_REQUIRED_OK\n"
                "}\n",
                encoding="utf-8",
            )

            v_bad = xe_isa_audit.xe_isa_verify(dump_dir=root, expect=["dpas", "no_dg2_block2d"], kernel_re="k_esimd_load2d")
            self.assertFalse(v_bad["passed"])
            self.assertEqual({f["rule"] for f in v_bad["failures"]}, {"no_dg2_block2d"})

            ares_dg2 = xe_isa_audit.xe_audit(dump_dir=root, src_dirs=[root], target_alchemist=True)
            self.assertFalse(ares_dg2["passed"])
            self.assertEqual(ares_dg2["summary"]["dg2_block2d_hang"], 1)
            self.assertEqual(ares_dg2["xe_dg2_block2d_errors"][0]["symbol"], "k_esimd_load2d")
            traps = ares_dg2["xe_source_traps"]
            self.assertEqual(sum(1 for t in traps if t["code"] == "L0_PAGED_KV_PER_PAGE_ALLOC"), 1)
            self.assertEqual(sum(1 for t in traps if t["code"] == "OPENCL_TOPK_D2H_CPU_SORT"), 1)

            ares_xe2 = xe_isa_audit.xe_audit(dump_dir=root, src_dirs=[root], target_alchemist=False)
            self.assertTrue(ares_xe2["passed"])
            self.assertEqual(ares_xe2["summary"]["dg2_block2d_hang"], 0)

            m = triage_manifest.build_manifest(audit_data=ares_dg2, backend="sycl")
            cats = {f["category"] for f in m["findings"]}
            self.assertTrue(
                {
                    "AUDIT_XE_DG2_BLOCK2D_HANG",
                    "AUDIT_XE_PAGED_KV_PER_PAGE_ALLOC",
                    "AUDIT_XE_TOPK_D2H_CPU_SORT",
                }.issubset(cats)
            )
            p_b2d = kb_routing.surface_kb_pairs_for_signals(["AUDIT_XE_DG2_BLOCK2D_HANG"], max_pairs=1)
            self.assertEqual(p_b2d[0]["anti"]["id"], "xe1-paged-kv-2mib-slab-vs-perpage-cliff-and-dg2-block2d-hang")
            p_kv = kb_routing.surface_kb_pairs_for_signals(["AUDIT_XE_PAGED_KV_PER_PAGE_ALLOC"], max_pairs=1)
            self.assertEqual(p_kv[0]["anti"]["id"], "xe1-paged-kv-2mib-slab-vs-perpage-cliff-and-dg2-block2d-hang")
            self.assertEqual(p_kv[0]["win"]["id"], "xe1-ugm-vectorization-alignment-cliff-and-2mib-alloc-slab")
            p_tk = kb_routing.surface_kb_pairs_for_signals(["AUDIT_XE_TOPK_D2H_CPU_SORT"], max_pairs=1)
            self.assertEqual(p_tk[0]["win"]["id"], "xe1-ongpu-radix1024-bitonic512-topk-and-fp8-mxfp4-slm-lut")

            buf_aud = io.StringIO()
            with contextlib.redirect_stdout(buf_aud):
                cli_format._print_audit_summary(ares_dg2)
            self.assertIn("XE_DG2_BLOCK2D_HANG", buf_aud.getvalue())

            # 3) Multi-arch ocloc disasm fallback: if -device dg2 yields 0 .asm files, must probe bmg-g21
            dis_dir = root / "dis_fallback"
            dis_dir.mkdir()
            tried_archs: list[str] = []

            def _fake_run_cmd(cmd: list[str], timeout: int = 60) -> object:
                arch = cmd[cmd.index("-device") + 1]
                tried_archs.append(arch)
                if arch == "bmg-g21":
                    (dis_dir / ".text.k_bmg.asm").write_text("dpas.8x8 (16|M0) r10:d r10:d r20:b r30.0:b\n", encoding="utf-8")
                return type("R", (), {"returncode": 0, "stdout": "", "stderr": ""})()

            orig_run_cmd = xe_isa_audit.run_cmd
            try:
                xe_isa_audit.run_cmd = _fake_run_cmd
                ok_dis = xe_isa_audit._disasm_with_ocloc("ocloc", root / "fake.bin", dis_dir)
            finally:
                xe_isa_audit.run_cmd = orig_run_cmd
            self.assertTrue(ok_dis)
            self.assertEqual(tried_archs, ["dg2", "bmg-g21"])

    def test_xe_caps_occupancy_staircase_and_cross_rung_predictor(self) -> None:
        from gpu_diag_lib import config_loader, xe_caps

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


if __name__ == "__main__":
    unittest.main()

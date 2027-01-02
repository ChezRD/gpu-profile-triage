"""Intel Xe parity test mixin: xmx_and_campaigns."""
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

from gpu_diag_lib import cli_format, triage_manifest, xe_isa_audit, xe_profiler  # noqa: E402


class XeXmxAndCampaignsMixin:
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

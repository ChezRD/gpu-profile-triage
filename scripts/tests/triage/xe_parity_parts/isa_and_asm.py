"""Intel Xe parity test mixin: isa_and_asm."""
from __future__ import annotations

import contextlib
import io
import sys
import tempfile
from pathlib import Path

_SCRIPTS_DIR = str(Path(__file__).resolve().parents[3])
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from gpu_diag_lib import cli_format, triage_manifest, xe_isa_audit  # noqa: E402


class XeIsaAndAsmMixin:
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

    def test_igc2644_xe2_xe3_macl_ss0_private_vs_ss1_spill_eot_footer_and_arch_slm(self) -> None:
        # Authentic IGC 26.44 bmg-g21/ptl-h snippets verified via ocloc AOT disassembly:
        # 1) Xe2/Xe3 32x32 INT32 mul lowers to `macl` (not `mach`).
        # 2) Scratch slot 0 `.ss[a0.0]` is per-thread private memory (`private_size`),
        #    while slot 1 `.ss[a0.1]` is true register spill (`spill_size`).
        # 3) Post-EOT IGC hash `mov null<1>:ud 0x...:ud` + `illegal` alignment footer must NOT inflate instructions.
        # 4) SLM pow2 cliff applies on Xe1 (acm-g10), NOT Xe2/Xe3 (bmg-g21/ptl-h 4 KiB blocks).
        priv_only_asm = (
            "//.platform BMG\n"
            "mul (16|M0) acc0.0<1>:d r10.0<8;8,1>:d r11.0<8;8,1>:d\n"
            "macl (16|M0) r12.0<1>:d r10.0<8;8,1>:d r11.0<8;8,1>:d\n"
            "send.ugm (32|M0) null r36 r40:2 a0.0 0x440E0504 {I@2,$2} // wr:2+2, rd:0; store.ugm.d32.a32.wb.wb.ss[a0.0]\n"
            "send.ugm (32|M0) r12 r12 null:0 a0.0 0x44280500 {I@1,$5} // wr:2+0, rd:2; load.ugm.d32.a32.ca.ca.ss[a0.0]\n"
            "(W) send.gtwy (1|M0) null r127 null:0 0x0 0x02000010 {EOT,F@1,$7} // wr:1+0, rd:0; end of thread\n"
            "L656:\n"
            "(W) mov (16|M0) null<1>:ud 0xD90589F8:ud\n"
            "(W) mov (16|M0) null<1>:ud 0x0:ud\n"
            "        illegal\n"
            "        illegal\n"
            "        illegal\n"
        )
        m_priv = xe_isa_audit._parse_xe_asm_block(
            "k_xe2_priv",
            priv_only_asm,
            "ocloc_disasm",
            ze_meta={"grf_count": 128, "simd_size": 32, "slm_size": 8224, "private_size": 2048, "spill_size": 0},
            arch="bmg-g21",
        )
        self.assertEqual(m_priv["instructions"], 5)
        self.assertEqual(m_priv["int32_mul_emul_ops"], 1)
        self.assertEqual(m_priv["spills"], 0)
        self.assertEqual(m_priv["asm_spill_ops"], 0)
        self.assertEqual(m_priv["asm_private_ops"], 2)
        self.assertEqual(m_priv["slm_pow2_cliff"], 0)
        self.assertEqual(m_priv["slm_pow2_rounded"], 12288)

        # Same SLM size on Xe1 (acm-g10) DOES trigger pow2 cliff (8224 -> 16384)
        m_xe1 = xe_isa_audit._parse_xe_asm_block(
            "k_xe1_slm",
            priv_only_asm.replace("//.platform BMG\n", ""),
            "ocloc_disasm",
            ze_meta={"grf_count": 128, "simd_size": 16, "slm_size": 8224, "spill_size": 0},
            arch="acm-g10",
        )
        self.assertEqual(m_xe1["slm_pow2_rounded"], 16384)
        self.assertEqual(m_xe1["slm_pow2_cliff"], 16384 - 8224)

        # Combined private (`ss[a0.0]`) + real register spill (`ss[a0.1]`) counts ONLY ss[a0.1] as spills
        comb_asm = (
            "send.ugm (32|M0) null r36 r40:2 a0.0 0x440E0504 {I@2,$2} // wr:2+2, rd:0; store.ugm.d32.a32.wb.wb.ss[a0.0]\n"
            "(W) send.ugm (1|M0) null r4 r62:2 0x87C00000:a0.1 0x4200E504 {F@1,$5} // wr:1+2, rd:0; store.ugm.d32x32t.a32.ss[a0.1][A-0xF080]\n"
            "(W) send.ugm (1|M0) r62 r4 null:0 0x87C00000:a0.1 0x4200E500 {F@1,$6} // wr:1+0, rd:2; load.ugm.d32x32t.a32.ss[a0.1][A-0xF080]\n"
            "(W) send.gtwy (1|M0) null r127 null:0 0x0 0x02000010 {EOT,F@1,$7} // wr:1+0, rd:0; end of thread\n"
        )
        m_comb = xe_isa_audit._parse_xe_asm_block(
            "k_xe2_comb",
            comb_asm,
            "ocloc_disasm",
            ze_meta={"grf_count": 128, "simd_size": 32, "private_size": 2048, "spill_size": 10112},
            arch="bmg-g21",
        )
        self.assertEqual(m_comb["asm_private_ops"], 1)
        self.assertEqual(m_comb["spill_stores"], 1)
        self.assertEqual(m_comb["spill_loads"], 1)
        self.assertEqual(m_comb["asm_spill_ops"], 2)
        self.assertEqual(m_comb["spills"], 2)
        self.assertEqual(m_comb["instructions"], 4)

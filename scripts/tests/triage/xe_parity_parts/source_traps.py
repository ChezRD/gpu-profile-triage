"""Intel Xe parity test mixin: source_traps."""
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


class XeSourceTrapsMixin:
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

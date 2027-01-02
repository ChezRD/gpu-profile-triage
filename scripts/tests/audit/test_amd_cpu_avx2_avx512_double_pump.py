"""Contract tests for AMD CPU (Zen 1..5) AVX2 & double-pumped AVX-512 modeling in `xe-cpu-matrix` / `xe-cpu-audit`.

Contract:
- `config/intel_cpu/rungs.toml` declares AMD Zen rungs (`znver1`, `znver2`, `znver3`, `znver4`, `znver4_avx2`,
  `znver5`, `znver5_mobile`) with explicit `vendor = "amd"`, `native_exec_pipe_bits` (`128`/`256`/`512`),
  `double_pumped_avx2`, `double_pumped_avx512` (`true` on Zen 4 / Ryzen 8000G and Zen 5 mobile; `false` on desktop/EPYC Zen 5),
  and profiles `amd`, `amd_avx2`, `amd_avx512`, `all_x86`.
- `intel_cpu_matrix.analyze_x86_disasm_metrics()` parses `zmm_ops`, `zmm_cross_lane_ops`, and `uses_zmm_hi16`
  (`zmm16..zmm31`) strictly from TOML patterns.
- `intel_cpu_isa.xe_cpu_audit(..., arch="znver4")` flags `double_pumped_avx512_warnings` when a kernel uses `zmm`
  cross-lane permutes without exploiting `zmm16..31`/VNNI on a double-pumped 2x256b rung, while passing clean on
  `znver5` (native 512b pipes) or when a Zen 4 kernel uses `zmm16..31`+VNNI with zero cross-lane permutes.
- `triage_manifest_parts/audit_findings.py` surfaces `AUDIT_AMD_DOUBLE_PUMPED_AVX512_OVERHEAD` with KB signal pair.
"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

_SCRIPTS_DIR = str(Path(__file__).resolve().parents[2])
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from gpu_diag_lib import config_loader, intel_cpu_isa, intel_cpu_matrix  # noqa: E402
from gpu_diag_lib.triage_manifest_parts.audit_findings import _collect_audit_findings  # noqa: E402

_ZEN4_BAD_CROSS_LANE_ZMM_ASM = """
0000000000000000 <k_naive_zmm_shuf>:
   0:   62 f1 7c 48 10 07       vmovups zmm0,ZMMWORD PTR [rdi]
   6:   62 f2 75 48 36 c1       vpermd zmm0,zmm1,zmm2
   c:   62 f3 75 48 23 c2 4e    vshuff32x4 zmm0,zmm1,zmm2,0x4e
  13:   62 f2 75 48 36 c3       vpermd zmm0,zmm1,zmm3
  19:   62 f2 75 48 36 c4       vpermd zmm0,zmm1,zmm4
  1f:   62 f2 75 48 36 c5       vpermd zmm0,zmm1,zmm5
  25:   62 f1 7c 48 11 06       vmovups ZMMWORD PTR [rsi],zmm0
  2b:   c3                      ret
"""

_ZEN4_GOOD_HI16_VNNI_ZMM_ASM = """
0000000000000000 <k_zen4_good_vnni>:
   0:   62 e1 7c 48 10 07       vmovups zmm16,ZMMWORD PTR [rdi]
   6:   62 e1 7c 48 10 0e       vmovups zmm17,ZMMWORD PTR [rsi]
   c:   62 a2 75 40 50 c1       vpdpbusd zmm16,zmm17,zmm18
  12:   62 e1 7c 48 11 02       vmovups ZMMWORD PTR [rdx],zmm16
  18:   c3                      ret
"""


class AmdCpuAvx2Avx512UnitTests(unittest.TestCase):
    EXEC_TIER = "unit"
    PLATFORM = "common"

    def test_01_amd_zen_rungs_and_double_pumped_metadata_in_toml(self) -> None:
        amd_all = intel_cpu_matrix.resolve_intel_cpu_rungs("amd")
        for r in ("znver1", "znver2", "znver3", "znver4", "znver4_avx2", "znver5", "znver5_mobile"):
            self.assertIn(r, amd_all)

        rungs = config_loader.load_intel_cpu_rungs_cfg()["rungs"]
        self.assertEqual(rungs["znver1"]["vendor"], "amd")
        self.assertTrue(rungs["znver1"]["double_pumped_avx2"])
        self.assertEqual(rungs["znver1"]["native_exec_pipe_bits"], 128)

        self.assertEqual(rungs["znver4"]["vendor"], "amd")
        self.assertEqual(rungs["znver4"]["max_vec_bits"], 512)
        self.assertEqual(rungs["znver4"]["native_exec_pipe_bits"], 256)
        self.assertTrue(rungs["znver4"]["double_pumped_avx512"])

        self.assertEqual(rungs["znver5"]["native_exec_pipe_bits"], 512)
        self.assertFalse(rungs["znver5"]["double_pumped_avx512"])
        self.assertTrue(rungs["znver5_mobile"]["double_pumped_avx512"])

        all_x86 = intel_cpu_matrix.resolve_intel_cpu_rungs("all_x86")
        self.assertIn("spr", all_x86)
        self.assertIn("znver4", all_x86)

    def test_02_disasm_tracks_zmm_cross_lane_ops_and_hi16_registers(self) -> None:
        k_bad = intel_cpu_matrix.analyze_x86_disasm_metrics(_ZEN4_BAD_CROSS_LANE_ZMM_ASM)[0]
        self.assertGreaterEqual(k_bad["zmm_cross_lane_ops"], 5)
        self.assertFalse(k_bad["uses_zmm_hi16"])
        self.assertGreater(k_bad["zmm_ops"], 0)

        k_good = intel_cpu_matrix.analyze_x86_disasm_metrics(_ZEN4_GOOD_HI16_VNNI_ZMM_ASM)[0]
        self.assertEqual(k_good["zmm_cross_lane_ops"], 0)
        self.assertTrue(k_good["uses_zmm_hi16"])
        self.assertGreater(k_good["vnni_ops"], 0)

    def test_03_xe_cpu_audit_flags_double_pumped_avx512_overhead_on_zen4_only(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            bad_s = Path(td) / "bad_zmm.s"
            bad_s.write_text(_ZEN4_BAD_CROSS_LANE_ZMM_ASM, encoding="utf-8")
            good_s = Path(td) / "good_zmm.s"
            good_s.write_text(_ZEN4_GOOD_HI16_VNNI_ZMM_ASM, encoding="utf-8")

            au_z4_bad = intel_cpu_isa.xe_cpu_audit(bad_s, arch="znver4")
            self.assertEqual(len(au_z4_bad["double_pumped_avx512_warnings"]), 1, au_z4_bad)
            self.assertTrue(au_z4_bad["has_warnings"])

            # Same kernel on native 512-bit Zen 5 does NOT trigger double-pumped warning
            au_z5 = intel_cpu_isa.xe_cpu_audit(bad_s, arch="znver5")
            self.assertEqual(len(au_z5["double_pumped_avx512_warnings"]), 0, au_z5)

            # Well-designed Zen 4 AVX-512 kernel (zmm16..31 + VNNI + 0 cross-lane shuffles) is clean!
            au_z4_good = intel_cpu_isa.xe_cpu_audit(good_s, arch="znver4")
            self.assertEqual(len(au_z4_good["double_pumped_avx512_warnings"]), 0, au_z4_good)

            # Declarative gate `no_zmm_cross_lane_storm` fails closed on bad_s and passes on good_s
            v_bad = intel_cpu_isa.xe_cpu_isa_verify(bad_s, expect=["no_zmm_cross_lane_storm"], arch="znver4")
            v_good = intel_cpu_isa.xe_cpu_isa_verify(good_s, expect=["no_zmm_cross_lane_storm"], arch="znver4")
            self.assertFalse(v_bad["passed"])
            self.assertTrue(v_good["passed"])

    def test_04_triage_and_kb_signal_pair_wire_amd_double_pumped_avx512(self) -> None:
        audit_data = {
            "kind": "intel_cpu_audit",
            "arch": "znver4",
            "double_pumped_avx512_warnings": [
                {"kernel": "k_naive_zmm_shuf", "arch": "znver4", "zmm_cross_lane_ops": 5, "uses_zmm_hi16": False}
            ],
            "bmi2_microcode_warnings": [
                {"kernel": "k_pdep_unpack", "arch": "znver1", "bmi2_pdep_pext_ops": 1}
            ],
            "scalar_libm_warnings": [
                {"kernel": "k_exp_loop", "scalar_libm_calls": 1}
            ],
            "vnni_missed_warnings": [
                {"kernel": "k_u8s8_clang", "arch": "znver4", "s8_widen_dot_ops": 6, "vnni_ops": 0}
            ],
        }
        collected: list[str] = []
        _collect_audit_findings(audit_data, lambda s: (s, 0.0, 0.0), lambda cat, *_: collected.append(cat), group_similar=False)
        sigs = (config_loader.load_kb_signal_pairs_cfg().get("signals") or {})
        for code in (
            "AUDIT_AMD_DOUBLE_PUMPED_AVX512_OVERHEAD",
            "AUDIT_AMD_ZEN_BMI2_MICROCODE_TRAP",
            "AUDIT_CPU_SCALAR_LIBM_CLIFF",
            "AUDIT_CPU_VNNI_AUTO_VEC_MISS",
        ):
            self.assertIn(code, collected)
            self.assertIn(code, sigs)

    def test_05_vendor_client_server_profiles_and_bmi2_bf16_flags(self) -> None:
        rungs = config_loader.load_intel_cpu_rungs_cfg()["rungs"]
        self.assertFalse(rungs["znver1"]["has_fast_bmi2_pdep"])
        self.assertFalse(rungs["znver2"]["has_fast_bmi2_pdep"])
        self.assertTrue(rungs["znver3"]["has_fast_bmi2_pdep"])
        self.assertTrue(rungs["znver4"]["has_fast_bmi2_pdep"])
        self.assertTrue(rungs["znver4"]["has_bf16"])

        client = intel_cpu_matrix.resolve_intel_cpu_rungs("client")
        self.assertIn("adl", client)
        self.assertIn("znver4", client)
        self.assertIn("znver5", client)
        intel_client = intel_cpu_matrix.resolve_intel_cpu_rungs("intel_client")
        self.assertNotIn("znver4", intel_client)
        amd_client = intel_cpu_matrix.resolve_intel_cpu_rungs("amd_client")
        self.assertIn("znver4", amd_client)
        self.assertNotIn("adl", amd_client)


class AmdCpuLlvmMcaStaticTests(unittest.TestCase):
    EXEC_TIER = "static"
    PLATFORM = "intel_cpu"
    REQUIRES_CAPS = ("llvm_mca",)

    def test_01_live_llvm_mca_models_zen4_double_pumped_zmm_vs_ymm(self) -> None:
        rc_ymm, out_ymm, _ = intel_cpu_matrix._run_llvm_mca(
            ["vfmadd231ps ymm0, ymm1, ymm2", "vfmadd231ps ymm3, ymm4, ymm5"], "znver4",
        )
        rc_zmm, out_zmm, _ = intel_cpu_matrix._run_llvm_mca(
            ["vfmadd231ps zmm0, zmm1, zmm2", "vfmadd231ps zmm3, zmm4, zmm5"], "znver4",
        )
        self.assertEqual(rc_ymm, 0)
        self.assertEqual(rc_zmm, 0)
        s_ymm = intel_cpu_matrix.parse_llvm_mca_summary(out_ymm)
        s_zmm = intel_cpu_matrix.parse_llvm_mca_summary(out_zmm)
        self.assertIsNotNone(s_ymm["rthroughput"])
        self.assertIsNotNone(s_zmm["rthroughput"])
        # Zen 4 double-pumped 2x256b pipes: 2x zmm FMA takes 2x cycles of 2x ymm FMA!
        self.assertGreater(float(s_zmm["rthroughput"]), float(s_ymm["rthroughput"]))

    def test_02_live_cpp_compile_catches_zen1_bmi2_scalar_libm_and_clang_vnni_miss(self) -> None:
        import shutil
        if not shutil.which("clang++") or not shutil.which("objdump"):
            self.skipTest("clang++ or objdump unavailable on host")

        cpp_src = r"""
#include <cmath>
#include <cstdint>
#include <immintrin.h>

extern "C" uint64_t k_pdep_unpack(const uint32_t* __restrict__ in, int n) {
    uint64_t acc = 0;
    for (int i = 0; i < n; ++i) acc += _pdep_u64(in[i], 0x0F0F0F0F0F0F0F0FULL);
    return acc;
}

extern "C" void k_exp_cliff(const float* __restrict__ in, float* __restrict__ out, int n) {
    for (int i = 0; i < n; ++i) out[i] = std::exp(in[i]);
}

extern "C" void k_vec_axpy(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ out, int n) {
    for (int i = 0; i < n; ++i) out[i] = a[i] * b[i] + 1.0f;
}

extern "C" int32_t k_u8s8_dot_plain(const uint8_t* __restrict__ a, const int8_t* __restrict__ b, int n) {
    int32_t s = 0;
    for (int i = 0; i < n; ++i) s += int32_t(a[i]) * int32_t(b[i]);
    return s;
}
"""
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "zen_quirks.cpp"
            p.write_text(cpp_src, encoding="utf-8")

            # 1. Cross-arch C++ matrix on znver1 + znver4 + znver5 with live objdump + llvm-mca
            mat = intel_cpu_matrix.run_intel_cpu_matrix(p, archs="znver1,znver4,znver5", compiler="clang++")
            self.assertTrue(mat["passed"], mat)
            by_arch = {r["arch"]: r for r in mat["rungs"]}
            self.assertTrue(by_arch["znver1"]["double_pumped_avx2"])
            self.assertTrue(by_arch["znver4"]["double_pumped_avx512"])
            self.assertFalse(by_arch["znver5"]["double_pumped_avx512"])
            axpy_z1 = next(k for k in by_arch["znver1"]["kernels"] if "k_vec_axpy" in k["kernel"])
            axpy_z4 = next(k for k in by_arch["znver4"]["kernels"] if "k_vec_axpy" in k["kernel"])
            self.assertEqual(axpy_z1["max_vec_bits"], 256)
            self.assertEqual(axpy_z4["max_vec_bits"], 512)
            self.assertIsNotNone(axpy_z4["mca"])

            # 2. Zen 1 audit catches BMI2 pdep microcode trap AND scalar expf@plt cliff
            au_z1 = intel_cpu_isa.xe_cpu_audit(p, arch="znver1", compiler="clang++")
            self.assertEqual(len(au_z1["bmi2_microcode_warnings"]), 1, au_z1)
            self.assertEqual(len(au_z1["scalar_libm_warnings"]), 1, au_z1)

            # 3. Zen 4 audit does NOT flag pdep as microcode trap (fast 3c hardware), still flags scalar expf@plt
            au_z4 = intel_cpu_isa.xe_cpu_audit(p, arch="znver4", compiler="clang++")
            self.assertEqual(len(au_z4["bmi2_microcode_warnings"]), 0, au_z4)
            self.assertEqual(len(au_z4["scalar_libm_warnings"]), 1, au_z4)
            k_dot = next(k for k in au_z4["kernels"] if "k_u8s8_dot_plain" in k["kernel"])
            self.assertTrue(
                k_dot["vnni_ops"] > 0 or len(au_z4["vnni_missed_warnings"]) >= 1,
                f"Expected either VNNI emission or vnni_missed_warnings on znver4: {k_dot}",
            )

            # 4. Declarative ISA verify gates fail closed on bad kernels and pass on clean k_vec_axpy
            v_pdep = intel_cpu_isa.xe_cpu_isa_verify(
                p, expect=["no_bmi2_pdep_pext"], arch="znver1", kernel_regex="k_pdep_unpack", compiler="clang++",
            )
            self.assertFalse(v_pdep["passed"])
            v_exp = intel_cpu_isa.xe_cpu_isa_verify(
                p, expect=["no_scalar_libm_call"], arch="znver4", kernel_regex="k_exp_cliff", compiler="clang++",
            )
            self.assertFalse(v_exp["passed"])
            v_axpy = intel_cpu_isa.xe_cpu_isa_verify(
                p, expect=["no_stack_spill", "simd_avx512", "no_bmi2_pdep_pext", "no_scalar_libm_call"],
                arch="znver4", kernel_regex="k_vec_axpy", compiler="clang++",
            )
            self.assertTrue(v_axpy["passed"], v_axpy)


if __name__ == "__main__":
    unittest.main()

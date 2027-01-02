"""Contract tests for `xe-cpu-audit` and `xe-cpu-isa-verify` (declarative `config/intel_cpu/isa_gates.toml`).

Contract:
- Plan Task 6 (`xe_opencl_parity_plan.md`):
  - `config/intel_cpu/isa_gates.toml` declares all x86 OpenCL CPU ISA rules (`no_stack_spill`, `simd_avx2_or_wider`,
    `simd_avx512`, `no_scalar_fallback`, `no_vpgather`, `no_div_storm`, `vnni_dot`). Zero hardcoded rules in Python.
  - `intel_cpu_isa.xe_cpu_isa_verify()` evaluates declarative `--expect` gates against `.s` disassembly (or `.cl` via AOT)
    and fails closed on unknown rule names or gate violations.
  - `intel_cpu_isa.xe_cpu_audit()` emits `kind="intel_cpu_audit"` JSON with `passed`, `spills`, `scalar_fallback_warnings`,
    `gather_warnings`, `div_storm_warnings`, and `summary`.
"""
from __future__ import annotations

import shutil
import sys
import tempfile
import unittest
from pathlib import Path

_SCRIPTS_DIR = str(Path(__file__).resolve().parents[2])
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from gpu_diag_lib import config_loader  # noqa: E402

SKILL_ROOT = config_loader.SKILL_ROOT

_CLEAN_AVX512_VNNI_ASM = """
0000000000000000 <k_q8_vnni>:
   0:   62 f1 7c 48 10 07       vmovups zmm0,ZMMWORD PTR [rdi]
   6:   62 f2 7d 48 50 c1       vpdpbusd zmm0,zmm0,zmm1
   c:   62 f1 7c 48 11 06       vmovups ZMMWORD PTR [rsi],zmm0
  12:   c3                      ret
"""

_BAD_SPILL_SCALAR_GATHER_ASM = """
0000000000000000 <k_bad>:
   0:   48 81 ec 00 04 00 00    sub    rsp,0x400
   7:   c5 fa 10 07             vmovss xmm0,DWORD PTR [rdi]
   b:   c5 fa 58 c0             vaddss xmm0,xmm0,xmm0
   f:   c5 fa 5e c0             vdivss xmm0,xmm0,xmm0
  13:   c5 fc 11 44 24 20       vmovups YMMWORD PTR [rsp+0x20],ymm0
  19:   c4 e2 7d 92 04 87       vgatherdps ymm0,DWORD PTR [rdi+ymm0*4],ymm1
  1f:   c3                      ret
"""


class IntelCpuIsaGatesTests(unittest.TestCase):
    EXEC_TIER = "unit"
    PLATFORM = "common"

    def test_01_clean_avx512_vnni_passes_all_expected_gates(self) -> None:
        from gpu_diag_lib import intel_cpu_isa

        with tempfile.TemporaryDirectory() as td:
            asm_p = Path(td) / "clean.s"
            asm_p.write_text(_CLEAN_AVX512_VNNI_ASM, encoding="utf-8")
            res = intel_cpu_isa.xe_cpu_isa_verify(
                asm_p,
                expect=["no_stack_spill", "simd_avx2_or_wider", "simd_avx512", "no_scalar_fallback", "no_vpgather", "vnni_dot"],
            )
            self.assertEqual(res["kind"], "intel_cpu_isa_verify")
            self.assertTrue(res["passed"], res)

    def test_02_bad_spill_scalar_gather_fails_closed(self) -> None:
        from gpu_diag_lib import intel_cpu_isa

        with tempfile.TemporaryDirectory() as td:
            asm_p = Path(td) / "bad.s"
            asm_p.write_text(_BAD_SPILL_SCALAR_GATHER_ASM, encoding="utf-8")
            res = intel_cpu_isa.xe_cpu_isa_verify(
                asm_p,
                expect=["no_stack_spill", "no_scalar_fallback", "no_vpgather"],
            )
            self.assertFalse(res["passed"])
            failed_rules = {f["rule"] for f in res["failures"]}
            self.assertEqual(failed_rules, {"no_stack_spill", "no_scalar_fallback", "no_vpgather"})

            audit = intel_cpu_isa.xe_cpu_audit(asm_p)
            self.assertEqual(audit["kind"], "intel_cpu_audit")
            self.assertFalse(audit["passed"])
            self.assertEqual(len(audit["spills"]), 1)
            self.assertEqual(len(audit["scalar_fallback_warnings"]), 1)
            self.assertEqual(len(audit["gather_warnings"]), 1)

    def test_03_unknown_gate_rule_raises_fail_closed(self) -> None:
        from gpu_diag_lib import intel_cpu_isa

        with tempfile.TemporaryDirectory() as td:
            asm_p = Path(td) / "clean.s"
            asm_p.write_text(_CLEAN_AVX512_VNNI_ASM, encoding="utf-8")
            with self.assertRaises(ValueError):
                intel_cpu_isa.xe_cpu_isa_verify(asm_p, expect=["not_a_real_rule"])

    def test_04_invalid_isa_gates_toml_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            shutil.copytree(SKILL_ROOT / "config", root / "config")
            shutil.copytree(SKILL_ROOT / "docker", root / "docker")
            (root / "config" / "intel_cpu" / "isa_gates.toml").write_text(
                'schema_version = 9\n[rules.bad]\nfield = ""\nop = "bogus"\n',
                encoding="utf-8",
            )
            errs = config_loader.validate_skill_configs(root)
            self.assertIn("intel_cpu/isa_gates.toml", "\n".join(errs))


if __name__ == "__main__":
    unittest.main()

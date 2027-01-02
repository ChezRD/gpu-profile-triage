"""Contract tests for AST-backed SMEM-03 (`SMEM-03_CVTA_BITOP_SMEM_MISALIGN`) detector.

Contract:
- Static `__shared__` arrays whose `__cvta_generic_to_shared` (or wrapper) byte address is
  transformed with bitwise `^ mask`, `| mask`, or `& ~mask` require base alignment
  `alignas(req)` where `req = next_pow2_above(mask)` (e.g. `^ 32u` -> `alignas(64)`).
- Must flag under-aligned static `__shared__` (including explicit `alignas(32)` for `^ 32u`,
  chained vars, direct calls, `|`/`& ~`, bounded swizzle expressions, and 1-hop `#include`).
- Must produce ZERO false positives on properly aligned `alignas(64)`/`__align__(128)`,
  `extern __shared__`, index-side XOR inside `smem_u32_addr(&s[r][c ^ ...])`, hash/checksum
  `acc ^= sx`, masks `< declared_align` (`^ 8u` on `uint4`), comments/strings, proven
  symbolic `alignas(kAlign)` (`static_assert(kAlign >= req)`), and `// SMEM_ALIGN_OK(reason=...)`.
- Must fail closed on unasserted symbolic `alignas(kAlign)` and flag `SMEM-04_UINTPTR_SHARED_DROP`
  on `__shared__` pointers cast through `uintptr_t` back to `T*`.
"""
from __future__ import annotations

import shutil
import sys
import tempfile
import unittest
from pathlib import Path

from ..fixtures import load_fixture, write_fixture

ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from gpu_diag_lib.hygiene_tool import run_hygiene  # noqa: E402
from gpu_diag_lib.kb_routing import SIGNAL_KB_PAIRS  # noqa: E402


class SmemAlignAstTests(unittest.TestCase):
    def setUp(self) -> None:
        self.td = Path(tempfile.mkdtemp(prefix="gd_smem_align_"))

    def tearDown(self) -> None:
        shutil.rmtree(self.td, ignore_errors=True)

    def _smem03(self, *paths: Path) -> list[dict]:
        res = run_hygiene(list(paths))
        return [
            v for v in (res.get("violations") or [])
            if v.get("rule") == "SMEM-03_CVTA_BITOP_SMEM_MISALIGN"
        ]

    def test_01_kb_routing_entry_exists(self) -> None:
        entry = SIGNAL_KB_PAIRS.get("SMEM-03_CVTA_BITOP_SMEM_MISALIGN")
        self.assertIsNotNone(entry, "SMEM-03_CVTA_BITOP_SMEM_MISALIGN missing from SIGNAL_KB_PAIRS")
        self.assertTrue(entry.get("anti"))
        self.assertTrue(entry.get("win"))

    def test_02_flags_unaligned_static_smem_xor32_and_underaligned_alignas32(self) -> None:
        cu = self.td / "bad_xor32.cu"
        cu.write_text(
            load_fixture("audit/test_smem_align_ast/test_02_flags_unaligned_static_smem_xor32_and_un.cu"),
            encoding="utf-8",
        )
        hits = self._smem03(cu)
        self.assertEqual(len(hits), 2, hits)
        snippets = " | ".join(str(h.get("snippet")) for h in hits)
        self.assertIn("s_x", snippets)
        self.assertIn("s_y", snippets)
        self.assertIn("alignas(64)", snippets)
        self.assertTrue(all(h.get("severity") == "HIGH" for h in hits), hits)

    def test_03_flags_direct_cvta_xor64_or32_and_mask_chained_and_bounded_swizzle(self) -> None:
        cu = self.td / "bad_variants.cu"
        cu.write_text(
            load_fixture("audit/test_smem_align_ast/test_03_flags_direct_cvta_xor64_or32_and_mask_ch.cu"),
            encoding="utf-8",
        )
        hits = self._smem03(cu)
        by_arr = {
            arr: [h for h in hits if f"`{arr}`" in str(h.get("snippet"))]
            for arr in ("s_a", "s_b", "s_c", "s_d")
        }
        self.assertEqual(len(by_arr["s_a"]), 1, hits)
        self.assertIn("alignas(128)", by_arr["s_a"][0]["snippet"])
        self.assertEqual(len(by_arr["s_b"]), 1, hits)
        self.assertIn("alignas(64)", by_arr["s_b"][0]["snippet"])
        self.assertEqual(len(by_arr["s_c"]), 1, hits)
        self.assertIn("alignas(32)", by_arr["s_c"][0]["snippet"])
        self.assertEqual(len(by_arr["s_d"]), 1, hits)
        self.assertIn("alignas(64)", by_arr["s_d"][0]["snippet"])

    def test_04_flags_cross_header_cvta_wrapper(self) -> None:
        write_fixture(self.td, "audit/test_smem_align_ast/prims.cuh")
        cu = write_fixture(
            self.td,
            "audit/test_smem_align_ast/test_04_flags_cross_header_cvta_wrapper.cu",
            "use_hdr.cu",
        )
        # Scanning solo .cu resolves 1-hop local `#include "prims.cuh"`
        hits = self._smem03(cu)
        self.assertEqual(len(hits), 1, hits)
        self.assertIn("s_x", hits[0]["snippet"])

    def test_05_zero_false_positives_on_valid_patterns(self) -> None:
        cu = self.td / "ok_patterns.cu"
        cu.write_text(
            load_fixture("audit/test_smem_align_ast/test_05_zero_false_positives_on_valid_patterns.cu"),
            encoding="utf-8",
        )
        hits = self._smem03(cu)
        self.assertEqual(hits, [], f"Expected 0 false positives, got: {hits}")

    def test_06_symbolic_alignas_fail_closed_and_smem04_uintptr_drop(self) -> None:
        cu = write_fixture(
            self.td,
            "audit/test_smem_align_ast/test_06_symbolic_alignas_and_uintptr_drop.cu",
            "sym_and_uintptr.cu",
        )
        res = run_hygiene([cu], check_duplicates=False, check_dead_helpers=False)
        rules = {v["rule"] for v in res["violations"]}
        self.assertIn("SMEM-03_CVTA_BITOP_SMEM_MISALIGN", rules, res["violations"])
        self.assertIn("SMEM-04_UINTPTR_SHARED_DROP", rules, res["violations"])


if __name__ == "__main__":
    unittest.main()

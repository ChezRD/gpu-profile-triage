"""Unit tests for Intel Xe skill audit, profiler, triage, advisory, and CLI formatting parity (facade)."""
from __future__ import annotations

import unittest

from .xe_parity_parts.isa_and_asm import XeIsaAndAsmMixin
from .xe_parity_parts.profiler_and_matrix import XeProfilerAndMatrixMixin
from .xe_parity_parts.source_traps import XeSourceTrapsMixin
from .xe_parity_parts.xmx_and_campaigns import XeXmxAndCampaignsMixin


class XeSkillParityTests(
    XeIsaAndAsmMixin,
    XeXmxAndCampaignsMixin,
    XeSourceTrapsMixin,
    XeProfilerAndMatrixMixin,
    unittest.TestCase,
):
    PLATFORM = "xe"
    EXEC_TIER = "unit"
    REQUIRES_CAPS = frozenset()


if __name__ == "__main__":
    unittest.main()

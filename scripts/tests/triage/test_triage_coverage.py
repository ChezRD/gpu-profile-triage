"""Domain test module: TriageCoverageTests (facade over triage_coverage_parts)."""
from __future__ import annotations

from ..helpers import GpuDiagTestCase
from .gates_and_contracts import CoverageContractsMixin
from .headroom_and_ledger import HeadroomAndLedgerMixin
from .mufu_and_triage import MufuAndTriageMixin


class TriageCoverageTests(HeadroomAndLedgerMixin, MufuAndTriageMixin, CoverageContractsMixin, GpuDiagTestCase):
    pass

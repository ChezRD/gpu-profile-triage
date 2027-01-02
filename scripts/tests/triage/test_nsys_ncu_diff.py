"""Domain test module: NsysNcuDiffTests (facade over nsys_ncu_diff_parts)."""
from __future__ import annotations

from ..helpers import GpuDiagTestCase
from .contracts import NsysNcuContractsMixin
from .live_and_stalls import LiveAndStallsMixin
from .ncu_and_cost import NcuAndCostMixin
from .timeouts_and_docker import TimeoutsAndDockerMixin


class NsysNcuDiffTests(NcuAndCostMixin, LiveAndStallsMixin, TimeoutsAndDockerMixin, NsysNcuContractsMixin, GpuDiagTestCase):
    pass

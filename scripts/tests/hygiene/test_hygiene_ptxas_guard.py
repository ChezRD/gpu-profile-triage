"""Domain test module: HygienePtxasGuardTests (facade over hygiene_ptxas_guard_parts)."""
from __future__ import annotations

from ..helpers import GpuDiagTestCase
from .fallback_and_contracts import FallbackAndContractsMixin
from .hygiene_and_guard import HygieneAndGuardMixin
from .ptxas_and_docker import PtxasAndDockerMixin


class HygienePtxasGuardTests(PtxasAndDockerMixin, HygieneAndGuardMixin, FallbackAndContractsMixin, GpuDiagTestCase):
    pass

"""Contract-driven behavioral tests for CLI aliases, sass-inspect, Faial shims, and agy_triage_guard (facade)."""
from __future__ import annotations

from ..helpers import GpuDiagTestCase
from .cli_and_sass import (
    TestCliAliasesAndContractsMixin,
    TestFaialAtomicAndMemcpyShimsContractMixin,
    TestNcuRawMetricsContractMixin,
    TestSassInspectContractMixin,
)
from .faial_engine import TestPatchedFaialEngineContractMixin
from .guard_contract import TestAgyTriageGuardPublicContractMixin


class TestCliAliasesAndContracts(TestCliAliasesAndContractsMixin, GpuDiagTestCase):
    pass


class TestSassInspectContract(TestSassInspectContractMixin, GpuDiagTestCase):
    pass


class TestNcuRawMetricsContract(TestNcuRawMetricsContractMixin, GpuDiagTestCase):
    pass


class TestFaialAtomicAndMemcpyShimsContract(TestFaialAtomicAndMemcpyShimsContractMixin, GpuDiagTestCase):
    pass


class TestPatchedFaialEngineContract(TestPatchedFaialEngineContractMixin, GpuDiagTestCase):
    pass


class TestAgyTriageGuardPublicContract(TestAgyTriageGuardPublicContractMixin, GpuDiagTestCase):
    pass

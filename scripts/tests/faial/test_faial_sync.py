"""Domain test module: FaialSyncTests (facade over faial_sync_parts)."""
from __future__ import annotations

from ..helpers import GpuDiagTestCase
from .ast_and_shims import FaialAstAndShimsMixin
from .parallel_and_latest import FaialParallelAndLatestMixin
from .ptx_and_contracts import FaialPtxAndContractsMixin
from .sync_and_bc import FaialSyncAndBcMixin


class FaialSyncTests(FaialAstAndShimsMixin, FaialSyncAndBcMixin, FaialPtxAndContractsMixin, FaialParallelAndLatestMixin, GpuDiagTestCase):
    pass

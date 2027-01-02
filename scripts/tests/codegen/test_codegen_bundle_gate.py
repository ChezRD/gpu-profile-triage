"""Contract, differential (Python <-> C++20), and adversarial bypass tests for `cg_bundle_v2` & `bundle-verify`."""
from __future__ import annotations

import unittest

from .bundle_gate_parts.common import (
    GPU_DIAG,
    SCRIPTS_DIR,
    SKILL_DIR,
    _make_variant,
    _rehash_variant,
)
from .bundle_gate_parts.contracts_core import ContractsCoreMixin
from .bundle_gate_parts.contracts_ext import ContractsExtMixin
from .bundle_gate_parts.edge_contracts import EdgeContractsMixin
from .bundle_gate_parts.regime_and_gate import RegimeAndGateMixin

__all__ = [
    "GPU_DIAG",
    "SCRIPTS_DIR",
    "SKILL_DIR",
    "CodegenRegimeAndBundleGateTests",
    "_make_variant",
    "_rehash_variant",
]


class CodegenRegimeAndBundleGateTests(
    RegimeAndGateMixin,
    ContractsCoreMixin,
    ContractsExtMixin,
    EdgeContractsMixin,
    unittest.TestCase,
):
    """Verify non-bypassable cg_bundle_v2 invariants, capability DAG, C++20 selector parity, and fatbin ELF checks."""


if __name__ == "__main__":
    unittest.main()

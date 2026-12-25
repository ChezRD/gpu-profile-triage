#!/usr/bin/env python3
"""Modular end-to-end test suite entrypoint for gpu_diag.py (re-exports all domain test classes)."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from tests.test_audit_sass import AuditSassTests  # noqa: E402, F401
from tests.test_faial_sync import FaialSyncTests  # noqa: E402, F401
from tests.test_hygiene_ptxas_guard import HygienePtxasGuardTests  # noqa: E402, F401
from tests.test_kb_routing import KbRoutingTests  # noqa: E402, F401
from tests.test_nsys_ncu_diff import NsysNcuDiffTests  # noqa: E402, F401
from tests.test_triage_coverage import TriageCoverageTests  # noqa: E402, F401

if __name__ == "__main__":
    unittest.main(verbosity=2)

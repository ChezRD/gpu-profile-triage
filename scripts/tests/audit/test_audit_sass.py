"""Domain test module: AuditSassTests (facade over audit_sass_parts)."""
from __future__ import annotations

from ..helpers import GpuDiagTestCase
from .ast_and_contracts import AuditAstContractsMixin
from .pure_int_and_verify import AuditPureIntMixin
from .warnings_and_smem import AuditWarningsAndSmemMixin


class AuditSassTests(AuditPureIntMixin, AuditWarningsAndSmemMixin, AuditAstContractsMixin, GpuDiagTestCase):
    pass

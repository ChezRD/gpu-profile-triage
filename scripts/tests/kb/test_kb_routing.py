"""Domain test module: KbRoutingTests (facade over kb_routing_parts)."""
from __future__ import annotations

from ..helpers import GpuDiagTestCase
from .index_and_bm25 import KbIndexAndBm25Mixin
from .portability_and_routing import KbPortabilityAndRoutingMixin


class KbRoutingTests(KbIndexAndBm25Mixin, KbPortabilityAndRoutingMixin, GpuDiagTestCase):
    pass

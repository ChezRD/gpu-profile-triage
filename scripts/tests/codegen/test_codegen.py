"""Contract tests for `gpu_diag.py codegen` (facade re-exporting modular codegen_parts mixins)."""
from __future__ import annotations

import unittest

from .common import _FAIAL_DOCKER_READY, _LIVE_SM
from .live_core import CodegenLiveCoreMixin
from .live_domain_ops import CodegenLiveDomainOpsMixin
from .policy_core import CodegenPolicyCoreMixin
from .policy_domain_ops import CodegenPolicyDomainOpsMixin
from .policy_gates import CodegenPolicyGatesMixin


class CodegenPolicyContractTests(
    CodegenPolicyCoreMixin,
    CodegenPolicyDomainOpsMixin,
    CodegenPolicyGatesMixin,
    unittest.TestCase,
):
    """Offline hardware-math, boundary, and fail-closed policy synthesis tests."""


@unittest.skipUnless(_LIVE_SM is not None and _FAIAL_DOCKER_READY, "Requires live NVIDIA GPU + nvcc + Faial Docker image")
class CodegenLiveSiliconTests(
    CodegenLiveCoreMixin,
    CodegenLiveDomainOpsMixin,
    unittest.TestCase,
):
    """Live closed-loop verification (hygiene + ptxas + audit + faial + SASS signatures + GPU parity + sanitize)."""

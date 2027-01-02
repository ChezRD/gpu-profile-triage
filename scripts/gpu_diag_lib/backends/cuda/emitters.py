"""CUDA kernel, benchmark, and runtime template emitters."""
from __future__ import annotations

from ... import (
    codegen_aqlm_vptq as aqlm_vptq,
)
from ... import (
    codegen_basis_xform as basis_xform,
)
from ... import (
    codegen_bmf_nanoquant as bmf_nanoquant,
)
from ... import (
    codegen_encode_lattice_bmf as encode_lattice_bmf,
)
from ... import (
    codegen_encode_scalar as encode_scalar,
)
from ... import (
    codegen_exl3_half as exl3_half,
)
from ... import (
    codegen_ik_trellis as ik_trellis,
)
from ... import (
    codegen_int67_ksplit as int67_ksplit,
)
from ... import (
    codegen_lattice_e8_leech as lattice_e8_leech,
)
from ... import (
    codegen_qtip_trellis as qtip_trellis,
)
from ... import (
    codegen_requant_stats as requant_stats,
)
from ... import (
    codegen_svd_keeper as svd_keeper,
)
from ... import (
    codegen_svd_residual as svd_residual,
)
from ... import (
    codegen_trellis_encode as trellis_encode,
)
from ...codegen_batch import run_codegen_batch
from ...codegen_bench import render_bench_harness
from ...codegen_bundle_api import render_cg_bundle_api_h, render_cg_launcher_cu
from ...codegen_multirung import emit_multirung_bundle
from ...codegen_runtime_api import render_cg_runtime_loader_c, render_cg_runtime_loader_h
from ...codegen_tool import run_codegen

__all__ = [
    "aqlm_vptq",
    "basis_xform",
    "bmf_nanoquant",
    "emit_multirung_bundle",
    "encode_lattice_bmf",
    "encode_scalar",
    "exl3_half",
    "ik_trellis",
    "int67_ksplit",
    "lattice_e8_leech",
    "qtip_trellis",
    "render_bench_harness",
    "render_cg_bundle_api_h",
    "render_cg_launcher_cu",
    "render_cg_runtime_loader_c",
    "render_cg_runtime_loader_h",
    "requant_stats",
    "run_codegen",
    "run_codegen_batch",
    "svd_keeper",
    "svd_residual",
    "trellis_encode",
]

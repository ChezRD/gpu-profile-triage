"""NVIDIA CUDA implementation of the `CodegenBackend` protocol."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from ...codegen_core import BackendSpec, get_backend_spec
from . import emitters, policy, verifiers


class CudaCodegenBackend:
    """Isolated NVIDIA CUDA backend wired declaratively via `config/backends.toml`."""

    def __init__(self, spec: BackendSpec | None = None) -> None:
        self._spec = spec if spec is not None else get_backend_spec("cuda")

    @property
    def name(self) -> str:
        return self._spec.name

    @property
    def spec(self) -> BackendSpec:
        return self._spec

    def list_rungs(self) -> list[str]:
        return list(policy.SUPPORTED_RUNGS)

    def synthesize_policy(self, **kwargs: Any) -> dict[str, Any]:
        return policy.synthesize_policies(**kwargs)

    def emit_kernel(self, **kwargs: Any) -> dict[str, Any]:
        return emitters.run_codegen(**kwargs)

    def verify_kernel(self, **kwargs: Any) -> dict[str, Any]:
        target = kwargs.pop("target", None)
        if target is None:
            raise ValueError("CudaCodegenBackend.verify_kernel requires `target: Path`.")
        return verifiers.run_ptxas_matrix(Path(target), **kwargs)

    def emit_runtime(self, **kwargs: Any) -> dict[str, Any]:
        emitted_rungs = list(kwargs["emitted_rungs"])
        rung_meta = dict(kwargs["rung_meta"])
        return {
            "backend": self.name,
            "cg_runtime_loader.h": emitters.render_cg_runtime_loader_h(),
            "cg_runtime_loader.c": emitters.render_cg_runtime_loader_c(
                emitted_rungs=emitted_rungs,
                rung_meta=rung_meta,
            ),
        }

    def build_bundle(self, **kwargs: Any) -> dict[str, Any]:
        bundle_dir = kwargs.pop("bundle_dir")
        return verifiers.build_bundle(Path(bundle_dir), **kwargs)

    def verify_bundle(self, **kwargs: Any) -> dict[str, Any]:
        bundle_dir = kwargs.pop("bundle_dir")
        return verifiers.verify_bundle(Path(bundle_dir), **kwargs)

    def run_perf_gate(self, **kwargs: Any) -> dict[str, Any]:
        return verifiers.run_codegen_perf_gate(**kwargs)


_CUDA_BACKEND_SINGLETON: CudaCodegenBackend | None = None


def get_backend() -> CudaCodegenBackend:
    """Return the singleton `CudaCodegenBackend` instance."""
    global _CUDA_BACKEND_SINGLETON
    if _CUDA_BACKEND_SINGLETON is None:
        _CUDA_BACKEND_SINGLETON = CudaCodegenBackend()
    return _CUDA_BACKEND_SINGLETON

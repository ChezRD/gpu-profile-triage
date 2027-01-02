"""Backend-agnostic codegen core: protocol, registry, and declarative TOML config resolution."""
from __future__ import annotations

from .backend_iface import (
    DEFAULT_BACKEND_REGISTRY,
    BackendRegistry,
    BackendSpec,
    CodegenBackend,
    load_backend,
)
from .config_loader import (
    get_backend_spec,
    list_configured_backends,
    load_backend_config,
    load_backends_cfg,
    resolve_backend_config_path,
    resolve_template_dir,
    validate_backends_config,
)

__all__ = [
    "DEFAULT_BACKEND_REGISTRY",
    "BackendRegistry",
    "BackendSpec",
    "CodegenBackend",
    "get_backend_spec",
    "list_configured_backends",
    "load_backend",
    "load_backend_config",
    "load_backends_cfg",
    "resolve_backend_config_path",
    "resolve_template_dir",
    "validate_backends_config",
]

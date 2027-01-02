"""Backend-agnostic protocol and fail-closed registry for multi-backend codegen."""
from __future__ import annotations

import importlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, runtime_checkable


@dataclass(frozen=True)
class BackendSpec:
    """Immutable declarative metadata loaded strictly from `config/backends.toml`."""

    name: str
    display_name: str
    enabled: bool
    status: str
    module: str
    config_root: str
    target_prefix: str
    artifact_ext: str
    compiler: str
    verifiers: tuple[str, ...]
    runtime_loader: str
    config_files: dict[str, str]
    template_dirs: dict[str, str]

    @classmethod
    def from_toml(cls, name: str, raw: dict[str, Any]) -> BackendSpec:
        if not isinstance(raw, dict):
            raise ValueError(f"Backend `{name}` spec must be a TOML table.")
        req_str = (
            "display_name",
            "status",
            "module",
            "config_root",
            "target_prefix",
            "artifact_ext",
            "compiler",
            "runtime_loader",
        )
        for key in req_str:
            val = raw.get(key)
            if not isinstance(val, str) or not val.strip():
                raise ValueError(f"Backend `{name}` missing required non-empty string `{key}`.")
        enabled = raw.get("enabled")
        if not isinstance(enabled, bool):
            raise ValueError(f"Backend `{name}` field `enabled` must be a bool.")
        verifiers_raw = raw.get("verifiers")
        if not isinstance(verifiers_raw, list) or not verifiers_raw or not all(isinstance(v, str) and v.strip() for v in verifiers_raw):
            raise ValueError(f"Backend `{name}` field `verifiers` must be a non-empty list of strings.")
        cfg_files_raw = raw.get("config_files")
        if not isinstance(cfg_files_raw, dict) or not cfg_files_raw:
            raise ValueError(f"Backend `{name}` missing non-empty `[backends.{name}.config_files]`.")
        tpl_dirs_raw = raw.get("template_dirs")
        if not isinstance(tpl_dirs_raw, dict) or not tpl_dirs_raw:
            raise ValueError(f"Backend `{name}` missing non-empty `[backends.{name}.template_dirs]`.")
        return cls(
            name=name,
            display_name=str(raw["display_name"]).strip(),
            enabled=enabled,
            status=str(raw["status"]).strip(),
            module=str(raw["module"]).strip(),
            config_root=str(raw["config_root"]).strip(),
            target_prefix=str(raw["target_prefix"]).strip(),
            artifact_ext=str(raw["artifact_ext"]).strip(),
            compiler=str(raw["compiler"]).strip(),
            verifiers=tuple(str(v).strip() for v in verifiers_raw),
            runtime_loader=str(raw["runtime_loader"]).strip(),
            config_files={str(k): str(v) for k, v in cfg_files_raw.items()},
            template_dirs={str(k): str(v) for k, v in tpl_dirs_raw.items()},
        )


@runtime_checkable
class CodegenBackend(Protocol):
    """Contract implemented by every codegen backend (`backends/cuda`, `backends/xe`, ...)."""

    @property
    def name(self) -> str: ...

    @property
    def spec(self) -> BackendSpec: ...

    def list_rungs(self) -> list[str]: ...

    def synthesize_policy(self, **kwargs: Any) -> dict[str, Any]: ...

    def emit_kernel(self, **kwargs: Any) -> dict[str, Any]: ...

    def verify_kernel(self, **kwargs: Any) -> dict[str, Any]: ...

    def emit_runtime(self, **kwargs: Any) -> dict[str, Any]: ...

    def build_bundle(self, **kwargs: Any) -> dict[str, Any]: ...

    def verify_bundle(self, **kwargs: Any) -> dict[str, Any]: ...


class BackendRegistry:
    """Fail-closed registry mapping configured backend names to `CodegenBackend` instances."""

    def __init__(self, config_dir: Path | None = None) -> None:
        self._config_dir = config_dir
        self._instances: dict[str, CodegenBackend] = {}

    def _load_specs(self) -> tuple[str, list[str], dict[str, BackendSpec]]:
        from .config_loader import load_backends_cfg

        cfg = load_backends_cfg(self._config_dir)
        default_name = str(cfg.get("default_backend") or "").strip()
        order = [str(x).strip() for x in (cfg.get("backend_order") or [])]
        raw_map = cfg.get("backends") or {}
        specs = {name: BackendSpec.from_toml(name, raw_map[name]) for name in order if name in raw_map}
        return default_name, order, specs

    def resolve_name(self, requested: str | None = None, *, require_enabled: bool = True) -> str:
        default_name, order, specs = self._load_specs()
        name = default_name if (requested is None or requested.strip().lower() in ("", "auto")) else requested.strip().lower()
        if name not in specs:
            raise ValueError(f"Unknown codegen backend `{name}` (configured: {', '.join(order)}).")
        if require_enabled and not specs[name].enabled:
            raise ValueError(f"Codegen backend `{name}` is disabled in `config/backends.toml` (status={specs[name].status}).")
        return name

    def get_spec(self, requested: str | None = None, *, require_enabled: bool = False) -> BackendSpec:
        name = self.resolve_name(requested, require_enabled=require_enabled)
        _, _, specs = self._load_specs()
        return specs[name]

    def list_specs(self, *, enabled_only: bool = False) -> list[BackendSpec]:
        _, order, specs = self._load_specs()
        out = [specs[n] for n in order if n in specs]
        return [s for s in out if s.enabled] if enabled_only else out

    def register(self, backend: CodegenBackend) -> None:
        if not isinstance(backend, CodegenBackend):
            raise TypeError(f"Object `{backend!r}` does not implement `CodegenBackend` protocol.")
        name = self.resolve_name(backend.name, require_enabled=False)
        self._instances[name] = backend

    def get(self, requested: str | None = None, *, require_enabled: bool = True) -> CodegenBackend:
        name = self.resolve_name(requested, require_enabled=require_enabled)
        if name not in self._instances:
            raise KeyError(f"Codegen backend `{name}` is configured but not registered in this registry.")
        return self._instances[name]

    def load(self, requested: str | None = None, *, require_enabled: bool = True) -> CodegenBackend:
        """Resolve, lazily import via `config/backends.toml` `module`, register, and return backend."""
        name = self.resolve_name(requested, require_enabled=require_enabled)
        if name in self._instances:
            return self._instances[name]
        spec = self.get_spec(name, require_enabled=require_enabled)
        mod = importlib.import_module(spec.module)
        factory = getattr(mod, "get_backend", None)
        if not callable(factory):
            raise ImportError(f"Backend module `{spec.module}` does not export callable `get_backend()`.")
        inst = factory()
        self.register(inst)
        return inst

    def registered_names(self) -> list[str]:
        return sorted(self._instances.keys())


DEFAULT_BACKEND_REGISTRY = BackendRegistry()


def load_backend(requested: str | None = None, *, require_enabled: bool = True) -> CodegenBackend:
    """Resolve and load an enabled `CodegenBackend` using `config/backends.toml`."""
    return DEFAULT_BACKEND_REGISTRY.load(requested, require_enabled=require_enabled)

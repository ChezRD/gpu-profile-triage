"""Config-driven backend path resolver and validator backed by `config/backends.toml`."""
from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Any

from ..config_loader import CONFIG_DIR, SKILL_ROOT, load_config
from .backend_iface import BackendSpec


def load_backends_cfg(config_dir: Path | None = None) -> dict[str, Any]:
    """Load `config/backends.toml` via the cached stdlib `tomllib` loader."""
    return load_config("backends.toml", config_dir)


def list_configured_backends(config_dir: Path | None = None, *, enabled_only: bool = False) -> list[str]:
    cfg = load_backends_cfg(config_dir)
    order = [str(x).strip() for x in (cfg.get("backend_order") or [])]
    backends = cfg.get("backends") or {}
    out: list[str] = []
    for name in order:
        raw = backends.get(name)
        if not isinstance(raw, dict):
            continue
        if enabled_only and not bool(raw.get("enabled")):
            continue
        out.append(name)
    return out


def get_backend_spec(backend: str | None = None, config_dir: Path | None = None) -> BackendSpec:
    cfg = load_backends_cfg(config_dir)
    default_name = str(cfg.get("default_backend") or "").strip()
    name = default_name if (backend is None or backend.strip().lower() in ("", "auto")) else backend.strip().lower()
    backends = cfg.get("backends") or {}
    if name not in backends:
        raise ValueError(f"Unknown backend `{name}` in `config/backends.toml` (known: {sorted(backends.keys())}).")
    return BackendSpec.from_toml(name, backends[name])


def resolve_backend_config_path(
    backend: str | None,
    key: str,
    skill_dir: Path | None = None,
) -> Path:
    """Resolve a backend-scoped config file path (e.g. `rungs`, `candidates`) via `config/backends.toml`."""
    root = skill_dir if skill_dir is not None else SKILL_ROOT
    spec = get_backend_spec(backend, root / "config")
    if key not in spec.config_files:
        raise KeyError(
            f"Backend `{spec.name}` has no config key `{key}` in `config/backends.toml` "
            f"(available: {sorted(spec.config_files.keys())})."
        )
    return root / spec.config_root / spec.config_files[key]


def load_backend_config(
    backend: str | None,
    key: str,
    skill_dir: Path | None = None,
) -> dict[str, Any]:
    """Load a backend-scoped TOML config using `config/backends.toml` path resolution."""
    path = resolve_backend_config_path(backend, key, skill_dir)
    return load_config(path.name, path.parent)


def resolve_template_dir(
    kind: str,
    backend: str | None = None,
    skill_dir: Path | None = None,
) -> Path:
    """Resolve a template directory (`kernels|runtime|bench|bindings|common_runtime|common_bindings`)."""
    root = skill_dir if skill_dir is not None else SKILL_ROOT
    cfg_dir = root / "config" if skill_dir is not None else CONFIG_DIR
    if kind in ("common_runtime", "common_bindings"):
        shared = (load_backends_cfg(cfg_dir).get("shared") or {})
        rel = str(shared.get(f"{kind}_templates") or "").strip()
        if not rel:
            raise KeyError(f"`config/backends.toml` missing `[shared].{kind}_templates`.")
        return root / rel
    spec = get_backend_spec(backend, cfg_dir)
    if kind not in spec.template_dirs:
        raise KeyError(
            f"Backend `{spec.name}` has no template dir `{kind}` in `config/backends.toml` "
            f"(available: {sorted(spec.template_dirs.keys())})."
        )
    return root / spec.template_dirs[kind]


def validate_backends_config(skill_dir: Path) -> list[str]:
    """Fail-closed validation for `config/backends.toml` and all enabled backend roots."""
    errs: list[str] = []
    bp = skill_dir / "config" / "backends.toml"
    if not bp.is_file():
        return ["CONFIG_SSOT_MISSING: missing required config `config/backends.toml`."]
    try:
        with bp.open("rb") as fh:
            cfg = tomllib.load(fh)
    except Exception as exc:
        return [f"CONFIG_SSOT_PARSE_ERROR: `config/backends.toml` failed to parse: {exc}"]

    if int(cfg.get("schema_version") or 0) != 1:
        errs.append(f"CONFIG_SSOT_INVALID: `backends.toml` `schema_version` must be 1 (got {cfg.get('schema_version')!r}).")

    order = list(cfg.get("backend_order") or [])
    raw_backends = cfg.get("backends") or {}
    if not order or not isinstance(raw_backends, dict) or set(order) != set(raw_backends.keys()):
        errs.append("CONFIG_SSOT_INVALID: `backends.toml` `backend_order` must match `[backends.*]` keys.")
        return errs

    default_name = str(cfg.get("default_backend") or "").strip()
    if default_name not in raw_backends:
        errs.append(f"CONFIG_SSOT_INVALID: `backends.toml` `default_backend` `{default_name}` not in `[backends]`.")

    shared = cfg.get("shared") or {}
    if not isinstance(shared, dict) or not shared.get("config_files"):
        errs.append("CONFIG_SSOT_INVALID: `backends.toml` missing non-empty `[shared].config_files`.")
    for rel_key in ("common_runtime_templates", "common_bindings_templates"):
        rel = str(shared.get(rel_key) or "").strip()
        if not rel:
            errs.append(f"CONFIG_SSOT_INVALID: `backends.toml` missing `[shared].{rel_key}`.")
        elif (skill_dir / "templates").is_dir() and not (skill_dir / rel).is_dir():
            errs.append(f"CONFIG_SSOT_INVALID: `backends.toml` `[shared].{rel_key}` directory `{rel}` does not exist.")

    seen_prefixes: dict[str, str] = {}
    tpl_root_exists = (skill_dir / "templates").is_dir()
    for name in order:
        try:
            spec = BackendSpec.from_toml(name, raw_backends[name])
        except ValueError as exc:
            errs.append(f"CONFIG_SSOT_INVALID: `backends.toml` {exc}")
            continue
        if name == default_name and not spec.enabled:
            errs.append(f"CONFIG_SSOT_INVALID: `backends.toml` `default_backend` `{name}` must have `enabled = true`.")
        if spec.target_prefix in seen_prefixes:
            errs.append(
                f"CONFIG_SSOT_INVALID: `backends.toml` duplicate `target_prefix` `{spec.target_prefix}` "
                f"on `{name}` and `{seen_prefixes[spec.target_prefix]}`."
            )
        seen_prefixes[spec.target_prefix] = name
        if spec.enabled:
            for k_cf, fname in spec.config_files.items():
                fp = skill_dir / spec.config_root / fname
                if not fp.is_file():
                    errs.append(
                        f"CONFIG_SSOT_INVALID: `backends.toml` enabled backend `{name}` missing config "
                        f"`{spec.config_root}/{fname}` (key `{k_cf}`)."
                    )
            if tpl_root_exists:
                for k_td, rel_td in spec.template_dirs.items():
                    td = skill_dir / rel_td
                    if not td.is_dir():
                        errs.append(
                            f"CONFIG_SSOT_INVALID: `backends.toml` enabled backend `{name}` missing template dir "
                            f"`{rel_td}` (key `{k_td}`)."
                        )
    return errs

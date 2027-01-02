"""Declarative file-extension/platform router and host->docker tool resolver (`config/file_routing.toml`)."""
from __future__ import annotations

import dataclasses
import shutil
from pathlib import Path
from typing import Literal

from .config_loader import load_file_routing_cfg


class UnsupportedFileExtensionError(ValueError):
    """Raised when a file extension is not registered in `config/file_routing.toml`."""


class UnsupportedPlatformError(ValueError):
    """Raised when a requested platform is incompatible with a file extension."""


class UnknownToolError(KeyError):
    """Raised when a tool ID is not registered in `config/file_routing.toml`."""


@dataclasses.dataclass(frozen=True)
class SourceRoute:
    ext: str
    language: str
    platform: str
    supported_platforms: tuple[str, ...]
    default_verifiers: tuple[str, ...]


@dataclasses.dataclass(frozen=True)
class ToolResolution:
    tool_id: str
    mode: Literal["host", "docker", "missing"]
    host_bin: Path | None
    docker_target: str | None
    search_hints: tuple[str, ...]


def classify_source(
    path: Path | str,
    *,
    platform_hint: str | None = None,
    config_dir: Path | None = None,
) -> SourceRoute:
    """Resolve extension -> `(language, platform, supported_platforms, default_verifiers)` from TOML SSoT."""
    cfg = load_file_routing_cfg(config_dir)
    exts = cfg.get("extensions") or {}
    p = Path(path)
    ext = p.suffix.lower()
    spec = exts.get(ext)
    if not isinstance(spec, dict):
        raise UnsupportedFileExtensionError(
            f"Unsupported extension `{ext or '<none>'}` for `{p}` "
            f"(registered: {', '.join(sorted(exts.keys()))})."
        )
    supported = tuple(str(x) for x in (spec.get("supported_platforms") or ()))
    default_plat = str(spec.get("default_platform") or "")
    chosen = default_plat if not platform_hint or platform_hint.strip().lower() in ("", "auto") else platform_hint.strip().lower()
    if chosen not in supported:
        raise UnsupportedPlatformError(
            f"Platform `{chosen}` is not supported for `{ext}` files (supported: {', '.join(supported)})."
        )
    return SourceRoute(
        ext=ext,
        language=str(spec.get("language") or ""),
        platform=chosen,
        supported_platforms=supported,
        default_verifiers=tuple(str(x) for x in (spec.get("default_verifiers") or ())),
    )


def supported_extensions(*, language: str | None = None, platform: str | None = None, config_dir: Path | None = None) -> tuple[str, ...]:
    """Return registered extensions optionally filtered by `language` and/or `platform`."""
    cfg = load_file_routing_cfg(config_dir)
    exts = cfg.get("extensions") or {}
    out: list[str] = []
    for ext, spec in exts.items():
        if not isinstance(spec, dict):
            continue
        if language and str(spec.get("language") or "") != language:
            continue
        if platform and platform not in (spec.get("supported_platforms") or ()):
            continue
        out.append(str(ext))
    return tuple(out)


def host_paths_cfg(config_dir: Path | None = None) -> dict[str, object]:
    """Return `[host_paths]` table from `config/file_routing.toml`."""
    return dict(load_file_routing_cfg(config_dir).get("host_paths") or {})


def docker_paths_cfg(config_dir: Path | None = None) -> dict[str, object]:
    """Return `[docker_paths]` table from `config/file_routing.toml`."""
    return dict(load_file_routing_cfg(config_dir).get("docker_paths") or {})


def resolve_tool_backend(
    tool_id: str,
    *,
    prefer_docker: bool = False,
    config_dir: Path | None = None,
) -> ToolResolution:
    """Resolve an external tool with strict `host -> docker` fallback driven by `config/file_routing.toml`."""
    cfg = load_file_routing_cfg(config_dir)
    tools = cfg.get("tools") or {}
    spec = tools.get(tool_id)
    if not isinstance(spec, dict):
        raise UnknownToolError(f"Unknown tool `{tool_id}` in `config/file_routing.toml` (known: {sorted(tools.keys())}).")
    host_bins = tuple(str(b) for b in (spec.get("host_bins") or ()))
    extra_dirs = tuple(str(d) for d in (spec.get("extra_search_dirs") or ()))
    docker_target = str(spec.get("docker_target") or "").strip() or None

    if not prefer_docker:
        for bname in host_bins:
            found = shutil.which(bname)
            if found:
                return ToolResolution(
                    tool_id=tool_id,
                    mode="host",
                    host_bin=Path(found),
                    docker_target=docker_target,
                    search_hints=host_bins,
                )
        for d_str in extra_dirs:
            d = Path(d_str)
            for bname in host_bins:
                cand = d / bname
                if cand.is_file():
                    return ToolResolution(
                        tool_id=tool_id,
                        mode="host",
                        host_bin=cand,
                        docker_target=docker_target,
                        search_hints=host_bins,
                    )

    if docker_target:
        return ToolResolution(
            tool_id=tool_id,
            mode="docker",
            host_bin=None,
            docker_target=docker_target,
            search_hints=host_bins,
        )
    return ToolResolution(
        tool_id=tool_id,
        mode="missing",
        host_bin=None,
        docker_target=None,
        search_hints=host_bins,
    )


__all__ = [
    "SourceRoute",
    "ToolResolution",
    "UnknownToolError",
    "UnsupportedFileExtensionError",
    "UnsupportedPlatformError",
    "classify_source",
    "resolve_tool_backend",
    "supported_extensions",
]

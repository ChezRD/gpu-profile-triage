"""Shared CUDA/SASS/CSV/text test fixtures for `gpu-profile-triage` test groups."""
from __future__ import annotations

import functools
from pathlib import Path

FIXTURES_DIR = Path(__file__).resolve().parent


def fixture_path(rel_path: str) -> Path:
    """Return the absolute path to a fixture under `scripts/tests/fixtures/`."""
    path = FIXTURES_DIR / rel_path
    if not path.is_file():
        raise FileNotFoundError(f"Missing test fixture: {rel_path} ({path})")
    return path


@functools.cache
def load_fixture(rel_path: str) -> str:
    """Load a UTF-8 test fixture verbatim (cached in-process)."""
    return fixture_path(rel_path).read_text(encoding="utf-8")


def write_fixture(dst_dir: Path, rel_path: str, filename: str | None = None) -> Path:
    """Copy a fixture into `dst_dir` (returning the written path)."""
    src = fixture_path(rel_path)
    out = dst_dir / (filename or src.name)
    out.write_text(load_fixture(rel_path), encoding="utf-8")
    return out

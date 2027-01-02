"""Shared CLI argument and JSON/printer emission helpers for `gpu_diag.py` handlers."""
from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ..cli_format import _write_json_with_hint


def _strip_cmd_sep(argv: list[str]) -> list[str]:
    out = list(argv)
    return out[1:] if out and out[0] == "--" else out


def _csv(text: str | None) -> list[str]:
    return [x.strip() for x in text.split(",") if x.strip()] if text else []


def _print_json(data: Any) -> None:
    print(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False))


def _emit(
    data: dict[str, Any],
    out: Path | None = None,
    printer: Callable[..., None] | None = None,
    *,
    as_json: bool = False,
    rc: int = 0,
    **pkw: Any,
) -> int:
    if out:
        _write_json_with_hint(out, data)
    if as_json or printer is None:
        _print_json(data)
    else:
        printer(data, **pkw)
    return rc

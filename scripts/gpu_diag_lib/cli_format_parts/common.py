"""Shared low-level formatting helpers for CLI summaries."""
from __future__ import annotations

from typing import Any

from ..parsing import _compact_kname

_MUFU_OFFLOAD_FIXES: tuple[tuple[str, str], ...] = (
    ("EX2+RCP->tanh", "EX2+RCP: tanh.approx (+86.8%)"),
    ("EX2", "EX2: Cody-Waite 0x4B400000 (+46.3%, 0 F2I)"),
    ("RCP", "RCP: 0x7EF311C2u+2NR (+46.7%)"),
    ("RSQ", "RSQ: 0x5F375A86u+2NR (+23.1%)"),
    ("VQ_MUFU", "VQ_MUFU: F2IP/I2FP or +12582912.0f"),
)


def _fmt_pct(v: Any) -> str:
    return f"{float(v):.1f}%" if v is not None else "n/a"


def _kname(name: str, full: bool, width: int) -> str:
    return name if full else _compact_kname(name, width)


def _print_more(total: int, shown: int, full: bool, label: str = "more; pass --full", indent: str = "  ") -> None:
    if not full and total > shown:
        print(f"{indent}... (+{total - shown} {label})")


def _print_kb_guidance(data: dict[str, Any], full: bool = False) -> None:
    pairs = data.get("kb_guidance") or []
    if not pairs:
        return
    lim = len(pairs) if full else 3
    print("KB Guidance (ANTI+WIN pairs for triggered signals; read via `gpu_diag.py recipes --read <id>`):")
    for p in pairs[:lim]:
        sig = p.get("signal") or "?"
        anti = p.get("anti")
        win = p.get("win")
        if anti:
            print(f"  [KB ANTI] ({sig}) {anti['id']} — {anti['hook'][: (180 if full else 105)]}")
        if win:
            print(f"  [KB WIN ] ({sig}) {win['id']} — {win['hook'][: (180 if full else 105)]}")
    _print_more(len(pairs), lim, full, "more KB guidance pair(s); pass --full")

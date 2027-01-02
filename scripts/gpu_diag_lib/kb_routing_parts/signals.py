"""Signal-to-KB pair lookup and bottleneck alias expansion backed by `config/kb_signal_pairs.toml`."""
from __future__ import annotations

import re
from typing import Any

from ..config_loader import load_kb_signal_pairs_cfg
from ..recipes_io import load_recipe_index

_KB_SIG_CFG = load_kb_signal_pairs_cfg()
SIGNAL_KB_PAIRS: dict[str, dict[str, str]] = {
    str(k): {"anti": str(v.get("anti") or ""), "win": str(v.get("win") or "")}
    for k, v in (_KB_SIG_CFG.get("signals") or {}).items()
}

_BN_CFG = _KB_SIG_CFG.get("bottleneck_aliases") or {}
_BOTTLENECK_GROUPS: tuple[tuple[str, ...], ...] = tuple(
    tuple(str(tok) for tok in grp) for grp in (_BN_CFG.get("groups") or ())
)
BOTTLENECK_ALIASES: dict[str, set[str]] = {}
for _grp in _BOTTLENECK_GROUPS:
    _s = set(_grp)
    for _tok in _grp:
        BOTTLENECK_ALIASES.setdefault(_tok, set()).update(_s)
for _extra_k, _extra_vals in (_BN_CFG.get("extra") or {}).items():
    BOTTLENECK_ALIASES.setdefault(str(_extra_k), set()).update(str(v) for v in (_extra_vals or ()))


def surface_kb_pairs_for_signals(
    signals: list[str],
    *,
    max_pairs: int = 4,
    recipes: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Map triggered hygiene/audit/ptxas/faial defect signals to deduplicated ANTI+WIN KB pairs."""
    if not signals:
        return []
    db = recipes if recipes is not None else load_recipe_index()
    if not db:
        return []
    by_id = {r["id"]: r for r in db}
    out: list[dict[str, Any]] = []
    seen_pairs: set[tuple[str, str]] = set()
    for raw_sig in signals:
        sig = str(raw_sig or "").strip()
        if not sig:
            continue
        spec = SIGNAL_KB_PAIRS.get(sig)
        if spec is None:
            if sig.startswith(("FP_BITCAST_", "AUDIT_FP_BITCAST_")):
                spec = SIGNAL_KB_PAIRS.get("FP_BITCAST_STORAGE_SMUGGLING")
            elif sig.startswith(("FP_MAT_", "AUDIT_FP_MAT_")):
                spec = SIGNAL_KB_PAIRS.get("FP_MAT_VIOLATION")
            elif sig.startswith("UNROLL-"):
                spec = SIGNAL_KB_PAIRS.get("UNROLL_HAZARD")
            elif "LAUNCH_BOUNDS_CAP_IGNORED" in sig:
                spec = SIGNAL_KB_PAIRS.get("LAUNCH_BOUNDS_CAP_IGNORED")
            elif "REG_SMEM_IMBALANCE" in sig:
                spec = SIGNAL_KB_PAIRS.get("REG_SMEM_IMBALANCE")
            elif "SPILL" in sig or "STACK(" in sig or "REG_CAP" in sig:
                spec = SIGNAL_KB_PAIRS.get("PTXAS_SPILL")
            elif "SHFL_TRAMPOLINE" in sig:
                spec = SIGNAL_KB_PAIRS.get("PTXAS_SHFL_TRAMPOLINE")
            elif "ICACHE" in sig:
                spec = SIGNAL_KB_PAIRS.get("PTXAS_ICACHE_BLOAT")
            elif "PTXAS_HAZARD" in sig or "WGMMA_HAZARD" in sig or re.search(r"\bC75(?:12|15|18|19|20)\b", sig):
                spec = SIGNAL_KB_PAIRS.get("PTXAS_HAZARD_CODE")
            elif "SMEM_BANK" in sig or "BC_NONZERO" in sig:
                spec = SIGNAL_KB_PAIRS.get("FAIAL_COST_BC_NONZERO")
            elif "UA_UNCOALESCED" in sig:
                spec = SIGNAL_KB_PAIRS.get("FAIAL_COST_UA_UNCOALESCED")
            elif "FAIAL_SYNC_BARRIER_DIV" in sig:
                spec = SIGNAL_KB_PAIRS.get("FAIAL_SYNC_BARRIER_DIV")
            elif "FAIAL_SYNC_NAMED_BARRIER" in sig:
                spec = SIGNAL_KB_PAIRS.get("FAIAL_SYNC_NAMED_BARRIER")
            elif "DRF_RACE" in sig:
                spec = SIGNAL_KB_PAIRS.get("FAIAL_DRF_RACE")
        if not spec:
            continue
        anti_id = spec.get("anti", "")
        win_id = spec.get("win", "")
        pk = (anti_id, win_id)
        if pk in seen_pairs:
            continue
        anti_r = by_id.get(anti_id) if anti_id else None
        win_r = by_id.get(win_id) if win_id else None
        if not anti_r and not win_r:
            continue
        seen_pairs.add(pk)
        out.append({
            "signal": sig,
            "anti": (
                {"id": anti_r["id"], "verdict": anti_r["verdict"], "hook": anti_r["hook"][:360]}
                if anti_r else None
            ),
            "win": (
                {"id": win_r["id"], "verdict": win_r["verdict"], "hook": win_r["hook"][:360]}
                if win_r else None
            ),
        })
        if len(out) >= max_pairs:
            break
    return out



def expand_bottlenecks(bns: set[str]) -> set[str]:
    expanded: set[str] = set()
    for b in bns:
        bl = b.strip().lower()
        if not bl:
            continue
        expanded.add(bl)
        expanded.update(BOTTLENECK_ALIASES.get(bl, ()))
    return expanded

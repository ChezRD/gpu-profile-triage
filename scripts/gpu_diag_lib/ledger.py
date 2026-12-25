"""Structured experiment hypothesis ledger with mandatory `revisit_when` discipline."""
from __future__ import annotations

import datetime as _dt
import json
import re
from pathlib import Path
from typing import Any

from .common import run_cmd

VALID_VERDICTS = frozenset({"WIN", "LOSE", "NOISE", "CONDITIONAL"})
_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9_.-]{2,}")


def _current_git_sha() -> str:
    try:
        res = run_cmd(["git", "rev-parse", "--short=12", "HEAD"], timeout=5)
        if res.returncode == 0 and res.stdout.strip():
            return res.stdout.strip()
    except Exception:
        pass
    return "unknown"


def load_ledger(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    entries: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, raw in enumerate(f, 1):
            s = raw.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
                if isinstance(obj, dict):
                    entries.append(obj)
            except json.JSONDecodeError as exc:
                raise RuntimeError(f"Malformed JSONL in ledger {path}:{line_no}: {exc}") from exc
    return entries


def _latest_by_id(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_id: dict[str, dict[str, Any]] = {}
    for e in entries:
        hid = str(e.get("hypothesis_id") or "")
        if hid:
            by_id[hid] = e
    return list(by_id.values())


def ledger_add(
    path: Path,
    *,
    hypothesis_id: str,
    category: str,
    verdict: str,
    summary: str,
    revisit_when: str = "",
    recipe_id: str | None = None,
    metrics: dict[str, Any] | str | None = None,
    conditions: list[str] | None = None,
    commit_sha: str | None = None,
) -> dict[str, Any]:
    hid = hypothesis_id.strip()
    cat = category.strip().lower()
    vd = verdict.strip().upper()
    summ = summary.strip()
    rev = revisit_when.strip()

    if not hid:
        raise RuntimeError("`hypothesis_id` must be non-empty.")
    if not cat:
        raise RuntimeError("`category` must be non-empty.")
    if vd not in VALID_VERDICTS:
        raise RuntimeError(f"Invalid verdict `{vd}`; expected one of {sorted(VALID_VERDICTS)}.")
    if not summ:
        raise RuntimeError("`summary` must be non-empty.")
    if vd in ("LOSE", "NOISE") and (not rev or rev.lower() in ("none", "n/a", "todo", "tbd")):
        raise RuntimeError(
            f"Verdict `{vd}` requires a concrete non-empty `--revisit-when` condition "
            "(explain what hardware/workload/mechanism change would justify retrying)."
        )

    parsed_metrics: Any = metrics
    if isinstance(metrics, str) and metrics.strip():
        try:
            parsed_metrics = json.loads(metrics)
        except json.JSONDecodeError:
            parsed_metrics = {"note": metrics.strip()}
    elif metrics is None:
        parsed_metrics = {}

    cond_list = [c.strip() for c in (conditions or []) if c.strip()]
    entry: dict[str, Any] = {
        "hypothesis_id": hid,
        "category": cat,
        "recipe_id": recipe_id.strip() if recipe_id and recipe_id.strip() else None,
        "verdict": vd,
        "summary": summ,
        "metrics": parsed_metrics,
        "conditions": cond_list,
        "revisit_when": rev,
        "commit_sha": (commit_sha.strip() if commit_sha and commit_sha.strip() else _current_git_sha()),
        "recorded_at_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    return {
        "kind": "ledger_add",
        "ledger_path": str(path),
        "entry": entry,
    }


def ledger_list(
    path: Path,
    *,
    category: str | None = None,
    verdict: str | None = None,
    condition: str | None = None,
    include_history: bool = False,
) -> dict[str, Any]:
    raw_entries = load_ledger(path)
    items = raw_entries if include_history else _latest_by_id(raw_entries)
    v_set = {v.strip().upper() for v in verdict.split(",") if v.strip()} if verdict else None
    cat_low = category.strip().lower() if category else None
    cond_low = condition.strip().lower() if condition else None

    filtered: list[dict[str, Any]] = []
    for e in items:
        if cat_low and cat_low not in str(e.get("category") or "").lower():
            continue
        if v_set and str(e.get("verdict") or "").upper() not in v_set:
            continue
        if cond_low and not any(cond_low in str(c).lower() for c in (e.get("conditions") or [])):
            continue
        filtered.append(e)

    return {
        "kind": "ledger_list",
        "ledger_path": str(path),
        "total_records": len(raw_entries),
        "matched": len(filtered),
        "entries": filtered,
    }


def ledger_check(
    path: Path,
    *,
    query: str | None = None,
    recipe_ids: list[str] | None = None,
    category: str | None = None,
    verdicts: tuple[str, ...] = ("LOSE", "NOISE"),
) -> dict[str, Any]:
    """Check whether a proposed hypothesis/recipe was already tried and failed/noised."""
    items = _latest_by_id(load_ledger(path))
    wanted_v = {v.upper() for v in verdicts}
    rids = {r.strip().lower() for r in (recipe_ids or []) if r.strip()}
    q_toks = set(_TOKEN_RE.findall((query or "").lower()))
    cat_low = category.strip().lower() if category else None

    warnings: list[dict[str, Any]] = []
    for e in items:
        vd = str(e.get("verdict") or "").upper()
        if vd not in wanted_v:
            continue
        if cat_low and cat_low != str(e.get("category") or "").lower():
            continue

        matched_by: list[str] = []
        erid = str(e.get("recipe_id") or "").lower()
        ehid = str(e.get("hypothesis_id") or "").lower()
        if erid and erid in rids:
            matched_by.append(f"recipe_id:{erid}")
        if ehid and ehid in rids:
            matched_by.append(f"hypothesis_id:{ehid}")

        if q_toks:
            blob = " ".join([
                ehid,
                erid,
                str(e.get("category") or ""),
                str(e.get("summary") or ""),
                " ".join(str(c) for c in (e.get("conditions") or [])),
            ]).lower()
            e_toks = set(_TOKEN_RE.findall(blob))
            overlap = sorted(q_toks & e_toks)
            if len(overlap) >= 2 or (len(q_toks) == 1 and len(overlap) == 1):
                matched_by.append(f"tokens:{','.join(overlap[:6])}")
        elif not rids:
            matched_by.append("all_matching_verdict")

        if matched_by:
            warnings.append({
                "code": f"ALREADY_TESTED_{vd}",
                "hypothesis_id": e.get("hypothesis_id"),
                "recipe_id": e.get("recipe_id"),
                "category": e.get("category"),
                "verdict": vd,
                "summary": e.get("summary"),
                "metrics": e.get("metrics"),
                "conditions": e.get("conditions"),
                "revisit_when": e.get("revisit_when"),
                "matched_by": matched_by,
            })

    return {
        "kind": "ledger_check",
        "ledger_path": str(path),
        "has_prior_failures": len(warnings) > 0,
        "warning_count": len(warnings),
        "warnings": warnings,
    }


def annotate_advice_with_ledger(advice: dict[str, Any], ledger_path: Path | None) -> dict[str, Any]:
    """Attach `ALREADY_TESTED_LOSE`/`NOISE` warnings from a ledger onto an `advise` report."""
    if ledger_path is None or not ledger_path.is_file():
        return advice
    plan_ids = [str(item.get("id") or "") for item in (advice.get("top_action_plan") or [])]
    finding_blob = " ".join(
        f"{r.get('category', '')} {r.get('title', '')}" for r in (advice.get("recommendations") or [])
    )
    chk = ledger_check(
        ledger_path,
        query=finding_blob if finding_blob.strip() else None,
        recipe_ids=plan_ids,
        verdicts=("LOSE", "NOISE"),
    )
    advice["ledger_path"] = str(ledger_path)
    advice["ledger_warnings"] = chk["warnings"]

    # Also tag matching top_action_plan items directly so compact display flags them inline
    by_rid: dict[str, dict[str, Any]] = {}
    for w in chk["warnings"]:
        rid = str(w.get("recipe_id") or "")
        if rid:
            by_rid[rid] = w
    for item in advice.get("top_action_plan") or []:
        rid = str(item.get("id") or "")
        if rid in by_rid:
            w = by_rid[rid]
            item["ledger_warning"] = f"{w['code']} ({w['hypothesis_id']}): revisit_when={w['revisit_when']}"
    return advice

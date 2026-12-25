"""KB recipe index loader, full recipe reader, and deterministic filter query."""
from __future__ import annotations

import re
import sys
from pathlib import Path

from .parsing import SKILL_DIR

# ---------------------------------------------------------------------------
# Subcommand 9 & 10: Recipe Index Query & Deterministic Advisory Engine
# ---------------------------------------------------------------------------

DEFAULT_RECIPES_INDEX = SKILL_DIR / "references" / "recipes-index.md"
DEFAULT_RECIPES_DIR = SKILL_DIR / "references" / "recipes"
_RECIPE_ROW_RE = re.compile(
    r"^\|\s*(?:\[([A-Za-z0-9][A-Za-z0-9._-]*)\]\(([^)]+)\)|([A-Za-z0-9][A-Za-z0-9._-]*))\s*\|\s*([^|]+)\|\s*([^|]+)\|\s*([^|]+)\|\s*([^|]+)\|\s*([^|]+)\|\s*(.*)\|\s*$"
)


def load_recipe_index(index_path: Path | None = None) -> list[dict[str, str]]:
    p = index_path or DEFAULT_RECIPES_INDEX
    if not p.is_file():
        return []
    recipes: list[dict[str, str]] = []
    for raw in p.read_text(encoding="utf-8", errors="replace").splitlines():
        if not raw.startswith("|") or raw.startswith("| id ") or raw.startswith("|---"):
            continue
        m = _RECIPE_ROW_RE.match(raw)
        if not m:
            continue
        rid = (m.group(1) or m.group(3)).strip()
        rel_link = (m.group(2) or f"recipes/{rid}.md").strip()
        op, bn, be, vd, src, hook = (m.group(i).strip() for i in range(4, 10))
        full_path = (p.parent / rel_link).resolve()
        recipes.append({
            "id": rid,
            "op": op,
            "bottleneck": bn,
            "backend": be,
            "verdict": vd,
            "source": src,
            "path": str(full_path) if full_path.is_file() else "",
            "hook": hook,
        })
    return recipes


def read_full_recipes(recipe_ids: list[str], recipes_dir: Path | None = None) -> list[dict[str, str]]:
    import difflib
    rdir = recipes_dir or DEFAULT_RECIPES_DIR
    all_ids: list[str] | None = None
    out: list[dict[str, str]] = []
    for raw_id in recipe_ids:
        rid = Path(raw_id.strip()).stem
        cand = rdir / f"{rid}.md"
        if not cand.is_file():
            if all_ids is None and rdir.is_dir():
                all_ids = sorted(p.stem for p in rdir.glob("*.md"))
            pref = [x for x in (all_ids or []) if x.startswith(rid)] if rid else []
            if len(pref) == 1:
                resolved = pref[0]
                print(f"[gpu_diag] Resolved unique recipe prefix `{rid}` -> `{resolved}`", file=sys.stderr)
                rid = resolved
                cand = rdir / f"{rid}.md"
            else:
                close = difflib.get_close_matches(rid, all_ids or [], n=3, cutoff=0.45)
                hint = f" Did you mean: {', '.join(close)}?" if close else ""
                raise RuntimeError(f"Recipe `{rid}` not found at {cand}.{hint}")
        out.append({"id": rid, "path": str(cand), "content": cand.read_text(encoding="utf-8", errors="replace")})
    return out


def _backend_matches(recipe_backend: str, target: str) -> bool:
    t = target.strip().lower()
    if t in ("", "all", "*"):
        return True
    parts = {p.strip().lower() for p in recipe_backend.split(",") if p.strip()}
    if "any" in parts:
        return True
    return t in parts


def query_recipes(
    recipes: list[dict[str, str]],
    *,
    op: str | None = None,
    bottleneck: str | None = None,
    backend: str = "cuda",
    verdict: str | None = None,
    source: str | None = None,
    query: str | None = None,
    top: int = 30,
) -> list[dict[str, str]]:
    q_re = re.compile(query, re.I) if query else None
    v_set = {v.strip().upper() for v in verdict.split(",") if v.strip()} if verdict else None
    out: list[dict[str, str]] = []
    for r in recipes:
        if not _backend_matches(r["backend"], backend):
            continue
        if op and op.lower() not in r["op"].lower():
            continue
        if bottleneck and bottleneck.lower() not in r["bottleneck"].lower():
            continue
        if v_set and r["verdict"].upper() not in v_set:
            continue
        if source and source.lower() != r["source"].lower():
            continue
        if q_re and not q_re.search(f"{r['id']} {r['op']} {r['bottleneck']} {r['hook']}"):
            continue
        out.append(r)
    v_rank = {"WIN": 0, "ANTI": 1, "CONDITIONAL": 2}
    s_rank = {"core": 0, "kb": 1}
    out.sort(key=lambda r: (v_rank.get(r["verdict"], 9), s_rank.get(r["source"], 5), r["op"], r["id"]))
    return out[:top] if top > 0 else out


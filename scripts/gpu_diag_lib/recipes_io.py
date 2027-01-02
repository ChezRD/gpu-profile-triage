"""KB recipe index loader (compiled declarative JSON + markdown fallback), full reader, and filter query."""
from __future__ import annotations

import difflib
import json
import re
import sys
from pathlib import Path
from typing import Any

from .parsing import SKILL_DIR

DEFAULT_RECIPES_INDEX_JSON = SKILL_DIR / "references" / "recipes-index.json"
DEFAULT_RECIPES_INDEX = SKILL_DIR / "references" / "recipes-index.md"
DEFAULT_RECIPES_DIR = SKILL_DIR / "references" / "recipes"
DEFAULT_METAL_RECIPES_DIR = SKILL_DIR / "references" / "recipes-metal"
_RECIPE_ROW_RE = re.compile(
    r"^\|\s*(?:\[([A-Za-z0-9][A-Za-z0-9._-]*)\]\(([^)]+)\)|([A-Za-z0-9][A-Za-z0-9._-]*))\s*\|\s*([^|]+)\|\s*([^|]+)\|\s*([^|]+)\|\s*([^|]+)\|\s*([^|]+)\|\s*(.*)\|\s*$"
)


def _load_json_index(p: Path) -> list[dict[str, Any]]:
    raw = json.loads(p.read_text(encoding="utf-8", errors="replace"))
    rows = raw.get("recipes") if isinstance(raw, dict) else raw
    if not isinstance(rows, list):
        return []
    out: list[dict[str, Any]] = []
    for r in rows:
        if not isinstance(r, dict) or not r.get("id"):
            continue
        rid = str(r["id"]).strip()
        rel_link = str(r.get("rel_path") or f"recipes/{rid}.md").strip()
        full_path = (p.parent / rel_link).resolve()
        item: dict[str, Any] = {
            "id": rid,
            "domain": str(r.get("domain") or "").strip(),
            "op": str(r.get("op") or "").strip(),
            "bottleneck": str(r.get("bottleneck") or "").strip(),
            "backend": str(r.get("backend") or "").strip(),
            "verdict": str(r.get("verdict") or "").strip(),
            "source": str(r.get("source") or "").strip(),
            "rel_path": rel_link,
            "path": str(full_path) if full_path.is_file() else "",
            "hook": str(r.get("hook") or "").strip(),
        }
        if r.get("triggers"):
            item["triggers"] = list(r["triggers"])
        if r.get("checklists"):
            item["checklists"] = list(r["checklists"])
        out.append(item)
    return out


def _infer_domain_from_rel_path(rel_link: str) -> str:
    parts = Path(rel_link).parts
    if len(parts) >= 2 and parts[0] == "recipes-metal":
        return "metal"
    if len(parts) >= 3 and parts[0] == "recipes":
        return parts[1]
    return ""


def _load_md_index(p: Path) -> list[dict[str, Any]]:
    recipes: list[dict[str, Any]] = []
    for raw in p.read_text(encoding="utf-8", errors="replace").splitlines():
        if not raw.startswith("|") or raw.startswith(("| id ", "|---")):
            continue
        m = _RECIPE_ROW_RE.match(raw)
        if not m:
            continue
        rid = (m.group(1) or m.group(3)).strip()
        rel_link = (m.group(2) or f"recipes/{rid}.md").strip()
        op, bn, be, vd, src, hook = (m.group(i).strip() for i in range(4, 10))
        hook = hook.replace("\\|", "|")
        full_path = (p.parent / rel_link).resolve()
        recipes.append({
            "id": rid,
            "domain": _infer_domain_from_rel_path(rel_link),
            "op": op,
            "bottleneck": bn,
            "backend": be,
            "verdict": vd,
            "source": src,
            "rel_path": rel_link,
            "path": str(full_path) if full_path.is_file() else "",
            "hook": hook,
        })
    return recipes


def load_recipe_index(index_path: Path | None = None) -> list[dict[str, Any]]:
    if index_path is None:
        if DEFAULT_RECIPES_INDEX_JSON.is_file():
            return _load_json_index(DEFAULT_RECIPES_INDEX_JSON)
        p = DEFAULT_RECIPES_INDEX
    else:
        p = index_path
    if not p.is_file():
        return []
    if p.suffix.lower() == ".json":
        return _load_json_index(p)
    return _load_md_index(p)


def read_full_recipes(recipe_ids: list[str], recipes_dir: Path | None = None) -> list[dict[str, str]]:
    search_dirs: list[Path] = [recipes_dir] if recipes_dir is not None else [DEFAULT_RECIPES_DIR, DEFAULT_METAL_RECIPES_DIR]
    all_map: dict[str, Path] | None = None
    out: list[dict[str, str]] = []
    for raw_id in recipe_ids:
        s_id = raw_id.strip()
        if "/" in s_id or "\\" in s_id:
            s_id = Path(s_id).name
        rid = s_id[:-3] if s_id.lower().endswith(".md") else s_id
        cand: Path | None = None
        for d in search_dirs:
            p = d / f"{rid}.md"
            if p.is_file():
                cand = p
                break
        if cand is None:
            if all_map is None:
                all_map = {}
                for d in search_dirs:
                    if d.is_dir():
                        for fp in sorted(d.rglob("*.md")):
                            all_map.setdefault(fp.stem, fp)
            cand = all_map.get(rid)
        if cand is None:
            all_ids = sorted(all_map or {})
            pref = [x for x in all_ids if x.startswith(rid)] if rid else []
            if len(pref) == 1:
                resolved = pref[0]
                print(f"[gpu_diag] Resolved unique recipe prefix `{rid}` -> `{resolved}`", file=sys.stderr)
                rid = resolved
                cand = (all_map or {})[rid]
            else:
                close = difflib.get_close_matches(rid, all_ids, n=3, cutoff=0.45)
                hint = f" Did you mean: {', '.join(close)}?" if close else ""
                raise RuntimeError(f"Recipe `{rid}` not found under {search_dirs[0]}.{hint}")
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


def _domain_matches(recipe_domain: str, target_domain: str | None) -> bool:
    if not target_domain:
        return True
    wanted = {d.strip().lower() for d in target_domain.split(",") if d.strip()}
    if not wanted or "all" in wanted or "*" in wanted:
        return True
    return recipe_domain.strip().lower() in wanted


def list_recipe_domains(recipes: list[dict[str, Any]], skill_dir: Path | None = None) -> list[dict[str, Any]]:
    """Summarize indexed KB recipes grouped by domain (using `config/kb_domains.toml` metadata when available)."""
    from .kb_index import load_kb_domains_cfg

    cfg: dict[str, Any] | None = None
    try:
        cfg = load_kb_domains_cfg(skill_dir)
    except (OSError, ValueError):
        cfg = None

    by_dom: dict[str, list[dict[str, Any]]] = {}
    for r in recipes:
        d = str(r.get("domain") or _infer_domain_from_rel_path(str(r.get("rel_path") or "")) or "uncategorized")
        by_dom.setdefault(d, []).append(r)

    order = list(cfg["domains_order"]) if cfg else sorted(by_dom)
    for extra in sorted(by_dom):
        if extra not in order:
            order.append(extra)

    dom_dir_name = str(cfg.get("domains_index_dir") or "kb-domains") if cfg else "kb-domains"
    out: list[dict[str, Any]] = []
    for d in order:
        rows = by_dom.get(d, [])
        spec = (cfg["domains"].get(d) or {}) if cfg else {}
        backends = sorted({b.strip() for r in rows for b in str(r.get("backend") or "").split(",") if b.strip()})
        out.append({
            "domain": d,
            "count": len(rows),
            "backends": backends,
            "dir": str(spec.get("dir") or f"recipes/{d}"),
            "index_rel_path": f"{dom_dir_name}/{d}.md",
            "title": str(spec.get("title") or d),
            "description": str(spec.get("description") or ""),
        })
    return out


def query_recipes(
    recipes: list[dict[str, Any]],
    *,
    domain: str | None = None,
    op: str | None = None,
    bottleneck: str | None = None,
    backend: str = "cuda",
    verdict: str | None = None,
    source: str | None = None,
    query: str | None = None,
    top: int = 30,
) -> list[dict[str, Any]]:
    q_re = re.compile(query, re.IGNORECASE) if query else None
    v_set = {v.strip().upper() for v in verdict.split(",") if v.strip()} if verdict else None
    bn_targets: set[str] | None = None
    if bottleneck:
        from .kb_routing import BOTTLENECK_ALIASES
        bl = bottleneck.strip().lower()
        bn_targets = BOTTLENECK_ALIASES.get(bl, {bl})
    out: list[dict[str, Any]] = []
    for r in recipes:
        if not _domain_matches(str(r.get("domain") or ""), domain):
            continue
        if not _backend_matches(r["backend"], backend):
            continue
        if op and op.lower() not in r["op"].lower():
            continue
        if bn_targets and not any(bt in r["bottleneck"].lower() for bt in bn_targets):
            continue
        if v_set and r["verdict"].upper() not in v_set:
            continue
        if source and source.lower() != r["source"].lower():
            continue
        if q_re and not q_re.search(f"{r['id']} {r.get('domain', '')} {r['op']} {r['bottleneck']} {r['hook']}"):
            continue
        out.append(r)
    v_rank = {"WIN": 0, "ANTI": 1, "CONDITIONAL": 2}
    s_rank = {"core": 0, "kb": 1}
    out.sort(key=lambda r: (v_rank.get(r["verdict"], 9), s_rank.get(r["source"], 5), r["op"], r["id"]))
    return out[:top] if top > 0 else out

"""Declarative KB domain taxonomy loader, card organizer, cross-link rewriter, and index compiler."""
from __future__ import annotations

import json
import os
import re
import tomllib
from collections import Counter
from pathlib import Path
from typing import Any

from .parsing import SKILL_DIR

_RECIPE_LINK_RE = re.compile(
    r"\]\(((?:\.\./)*?(?:recipes(?:-metal)?/(?:[a-z0-9-]+/)?)?[a-z0-9][a-z0-9._-]*\.md)\)"
)


def load_kb_domains_cfg(skill_dir: Path | None = None) -> dict[str, Any]:
    """Load canonical KB domain taxonomy from `config/kb_domains.toml`."""
    root = skill_dir if skill_dir is not None else SKILL_DIR
    cfg_path = root / "config" / "kb_domains.toml"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing KB domains config: {cfg_path}")
    raw = tomllib.loads(cfg_path.read_text(encoding="utf-8"))
    order = [str(d) for d in (raw.get("domains_order") or [])]
    domains = raw.get("domains") or {}
    if not order or not isinstance(domains, dict):
        raise ValueError(f"Invalid `config/kb_domains.toml`: missing domains_order/domains in {cfg_path}")
    for d in order:
        if d not in domains or not isinstance(domains[d], dict) or not domains[d].get("dir"):
            raise ValueError(f"Invalid KB domain definition for `{d}` in {cfg_path}")
    return raw


def valid_kb_domains(skill_dir: Path | None = None) -> tuple[str, ...]:
    cfg = load_kb_domains_cfg(skill_dir)
    return tuple(str(d) for d in cfg["domains_order"])


def domain_dir_rel(domain: str, cfg: dict[str, Any]) -> str:
    return str(cfg["domains"][domain]["dir"]).strip("/")


def expected_rel_path(recipe_id: str, domain: str, cfg: dict[str, Any]) -> str:
    return f"{domain_dir_rel(domain, cfg)}/{recipe_id}.md"


def classify_recipe_domain(recipe: dict[str, Any], cfg: dict[str, Any] | None = None) -> str:
    """Deterministically assign a canonical KB domain from `config/kb_domains.toml`."""
    c = cfg if cfg is not None else load_kb_domains_cfg()
    rid = str(recipe.get("id") or "").strip().lower()
    op = str(recipe.get("op") or "").strip().lower()
    be_set = {p.strip().lower() for p in str(recipe.get("backend") or "").split(",") if p.strip()}
    domains = c["domains"]

    for dname in c["domains_order"]:
        spec = domains[dname]
        bo = [str(x).lower() for x in (spec.get("backends_only") or [])]
        if bo and be_set == set(bo):
            return str(dname)
        id_prefs = tuple(str(x).lower() for x in (spec.get("id_prefixes") or []))
        if id_prefs and rid.startswith(id_prefs):
            return str(dname)
        be_nocuda = {str(x).lower() for x in (spec.get("backends_any_without_cuda") or [])}
        if be_nocuda and (be_set & be_nocuda) and ("cuda" not in be_set):
            return str(dname)
        op_prefs = tuple(str(x).lower() for x in (spec.get("op_prefixes") or []))
        if op_prefs and op.startswith(op_prefs):
            return str(dname)

    raise ValueError(
        f"KB_UNMAPPED_DOMAIN: recipe `{rid}` (op=`{op}`, backend=`{recipe.get('backend')}`) "
        "did not match any rule in `config/kb_domains.toml`."
    )


def _rewrite_links_text(text: str, from_dir: Path, id_to_path: dict[str, Path]) -> tuple[str, int]:
    rewrites = 0

    def _repl(m: re.Match[str]) -> str:
        nonlocal rewrites
        raw_link = m.group(1)
        stem = Path(raw_link).stem
        dst = id_to_path.get(stem)
        if dst is None:
            return m.group(0)
        rel = Path(os.path.relpath(dst, from_dir)).as_posix()
        if rel != raw_link:
            rewrites += 1
        return f"]({rel})"

    new_txt = _RECIPE_LINK_RE.sub(_repl, text)
    return new_txt, rewrites


def _escape_md_cell(text: str) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ").strip()


def _render_domain_md(
    domain: str,
    spec: dict[str, Any],
    rows: list[dict[str, Any]],
) -> str:
    verdicts = Counter(r["verdict"] for r in rows)
    v_str = ", ".join(f"{k}={verdicts[k]}" for k in ("WIN", "CONDITIONAL", "ANTI") if verdicts.get(k))
    lines = [
        f"# KB Domain: {spec['title']} (`{domain}`)",
        "",
        f"{spec['description']}",
        "",
        f"- **Directory:** `references/{spec['dir']}/`",
        f"- **Total domain recipes:** **{len(rows)}** ({v_str or 'empty'})",
        f"- **CLI filter:** `python3 scripts/gpu_diag.py recipes --domain {domain} [--search \"...\"]`",
        "",
        "| id | op | bottleneck | backend | verdict | source | hook |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        rel_from_dom = f"../{r['rel_path']}"
        lines.append(
            f"| [{r['id']}]({rel_from_dom}) | {_escape_md_cell(r['op'])} | {_escape_md_cell(r['bottleneck'])} "
            f"| {_escape_md_cell(r['backend'])} | {r['verdict']} | {r['source']} | {_escape_md_cell(r['hook'])} |"
        )
    lines.append("")
    return "\n".join(lines)


def _render_domains_readme(
    cfg: dict[str, Any],
    domain_groups: dict[str, list[dict[str, Any]]],
    total_recipes: int,
) -> str:
    lines = [
        "# GPU Profile Triage — KB Domain Directory",
        "",
        (
            f"Total recipes: **{total_recipes}** organized into **{len(cfg['domains_order'])}** canonical domains "
            "(SSoT: `config/kb_domains.toml`, regenerated via `python3 scripts/gpu_diag.py kb-reindex`)."
        ),
        "",
        "| domain | recipes | backends | directory | index | focus |",
        "|---|---:|---|---|---|---|",
    ]
    for dname in cfg["domains_order"]:
        spec = cfg["domains"][dname]
        rows = domain_groups.get(dname, [])
        be_set = sorted({b.strip() for r in rows for b in r["backend"].split(",") if b.strip()})
        be_str = ", ".join(be_set) if be_set else "-"
        lines.append(
            f"| `{dname}` | {len(rows)} | {be_str} | `references/{spec['dir']}/` "
            f"| [{dname}.md]({dname}.md) | {_escape_md_cell(spec['description'])} |"
        )
    lines.extend([
        "",
        "## Quick CLI Queries",
        "```bash",
        "python3 scripts/gpu_diag.py recipes --list-domains",
        "python3 scripts/gpu_diag.py recipes --domain intel-xe --backend all",
        "python3 scripts/gpu_diag.py recipes --domain attention-kv --search \"split-kv\"",
        "python3 scripts/gpu_diag.py kb-reindex --check",
        "```",
        "",
    ])
    return "\n".join(lines)


def _render_master_index_md(
    cfg: dict[str, Any],
    domain_groups: dict[str, list[dict[str, Any]]],
    total_recipes: int,
) -> str:
    dom_dir_name = str(cfg.get("domains_index_dir") or "kb-domains")
    lines = [
        "# GPU Optimization Recipe Index",
        "",
        (
            "Compiled declarative index (`recipes-index.json`) is the primary machine-read source; "
            f"per-domain browsable tables live in `references/{dom_dir_name}/`."
        ),
        (
            f"Total recipes: **{total_recipes}** across **{len(cfg['domains_order'])}** domains "
            "(CUDA/Xe/universal cards in `references/recipes/<domain>/`; Apple Metal cards in `references/recipes-metal/`)."
        ),
        "",
        "## Domains",
        "",
        "| domain | recipes | directory | domain index |",
        "|---|---:|---|---|",
    ]
    for dname in cfg["domains_order"]:
        spec = cfg["domains"][dname]
        rows = domain_groups.get(dname, [])
        lines.append(
            f"| `{dname}` | {len(rows)} | `references/{spec['dir']}/` | [{dom_dir_name}/{dname}.md]({dom_dir_name}/{dname}.md) |"
        )
    lines.append("")
    for dname in cfg["domains_order"]:
        spec = cfg["domains"][dname]
        rows = domain_groups.get(dname, [])
        lines.extend([
            f"## Domain: {spec['title']} (`{dname}`, {len(rows)})",
            "",
            "| id | op | bottleneck | backend | verdict | source | hook |",
            "|---|---|---|---|---|---|---|",
        ])
        for r in rows:
            lines.append(
                f"| [{r['id']}]({r['rel_path']}) | {_escape_md_cell(r['op'])} | {_escape_md_cell(r['bottleneck'])} "
                f"| {_escape_md_cell(r['backend'])} | {r['verdict']} | {r['source']} | {_escape_md_cell(r['hook'])} |"
            )
        lines.append("")
    return "\n".join(lines)


def _discover_disk_cards(ref_dir: Path) -> dict[str, Path]:
    found: dict[str, Path] = {}
    for root_name in ("recipes", "recipes-metal"):
        d = ref_dir / root_name
        if not d.is_dir():
            continue
        for fp in sorted(d.rglob("*.md")):
            if fp.stem in found:
                raise ValueError(f"DUPLICATE_RECIPE_FILE: `{fp.stem}` exists at both `{found[fp.stem]}` and `{fp}`.")
            found[fp.stem] = fp
    return found


def reindex_kb(
    skill_dir: Path | None = None,
    *,
    move_files: bool = False,
    check_only: bool = False,
) -> dict[str, Any]:
    """Classify KB cards into canonical domains, optionally migrate files/links, and compile all indexes."""
    root = skill_dir if skill_dir is not None else SKILL_DIR
    ref_dir = root / "references"
    cfg = load_kb_domains_cfg(root)
    dom_dir_name = str(cfg.get("domains_index_dir") or "kb-domains")
    dom_idx_dir = ref_dir / dom_dir_name
    index_json_path = ref_dir / "recipes-index.json"
    index_md_path = ref_dir / "recipes-index.md"

    if not index_json_path.is_file():
        raise FileNotFoundError(f"Missing `{index_json_path}`")
    raw_idx = json.loads(index_json_path.read_text(encoding="utf-8"))
    raw_rows = raw_idx.get("recipes") if isinstance(raw_idx, dict) else raw_idx
    if not isinstance(raw_rows, list):
        raise ValueError(f"Malformed `{index_json_path}`: expected `recipes` list")

    disk_cards = _discover_disk_cards(ref_dir)
    by_id_raw: dict[str, dict[str, Any]] = {}
    for r in raw_rows:
        if isinstance(r, dict) and r.get("id"):
            by_id_raw[str(r["id"]).strip()] = r

    drift: list[str] = []
    missing_on_disk = sorted(set(by_id_raw) - set(disk_cards))
    unindexed_on_disk = sorted(set(disk_cards) - set(by_id_raw))
    if missing_on_disk:
        drift.append(f"MISSING_ON_DISK: {len(missing_on_disk)} indexed recipe(s) missing: {missing_on_disk[:10]}")
    if unindexed_on_disk:
        drift.append(f"UNINDEXED_ON_DISK: {len(unindexed_on_disk)} file(s) not in recipes-index.json: {unindexed_on_disk[:10]}")

    compiled_rows: list[dict[str, Any]] = []
    id_to_target: dict[str, Path] = {}
    moves_needed: list[tuple[str, Path, Path]] = []

    for rid, r in by_id_raw.items():
        dom = classify_recipe_domain(r, cfg)
        rel_p = expected_rel_path(rid, dom, cfg)
        dst_p = ref_dir / rel_p
        id_to_target[rid] = dst_p
        cur_p = disk_cards.get(rid)
        if cur_p is not None and cur_p.resolve() != dst_p.resolve():
            moves_needed.append((rid, cur_p, dst_p))
            if check_only:
                drift.append(f"DOMAIN_PATH_DRIFT: `{rid}` is at `{cur_p.relative_to(ref_dir).as_posix()}` (expected `{rel_p}`)")
        entry: dict[str, Any] = {
            "id": rid,
            "domain": dom,
            "op": str(r.get("op") or "").strip(),
            "bottleneck": str(r.get("bottleneck") or "").strip(),
            "backend": str(r.get("backend") or "").strip(),
            "verdict": str(r.get("verdict") or "").strip(),
            "source": str(r.get("source") or "").strip(),
            "rel_path": rel_p,
            "hook": str(r.get("hook") or "").strip(),
        }
        if r.get("triggers"):
            entry["triggers"] = list(r["triggers"])
        if r.get("checklists"):
            entry["checklists"] = list(r["checklists"])
        compiled_rows.append(entry)

    # Sort deterministically within each domain (core first, then id).
    s_rank = {"core": 0, "kb": 1}
    domain_groups: dict[str, list[dict[str, Any]]] = {d: [] for d in cfg["domains_order"]}
    for r in compiled_rows:
        domain_groups[r["domain"]].append(r)
    for d in cfg["domains_order"]:
        domain_groups[d].sort(key=lambda x: (s_rank.get(x["source"], 5), x["id"]))

    ordered_rows: list[dict[str, Any]] = []
    for d in cfg["domains_order"]:
        ordered_rows.extend(domain_groups[d])

    domains_meta: dict[str, dict[str, Any]] = {}
    for d in cfg["domains_order"]:
        spec = cfg["domains"][d]
        rows_d = domain_groups[d]
        be_list = sorted({b.strip() for r in rows_d for b in r["backend"].split(",") if b.strip()})
        domains_meta[d] = {
            "dir": spec["dir"],
            "title": spec["title"],
            "description": spec["description"],
            "count": len(rows_d),
            "backends": be_list,
            "index_rel_path": f"{dom_dir_name}/{d}.md",
        }

    new_json_obj = {
        "schema_version": 2,
        "domains_order": list(cfg["domains_order"]),
        "domains": domains_meta,
        "recipes": ordered_rows,
    }
    new_json_txt = json.dumps(new_json_obj, indent=2, ensure_ascii=False) + "\n"
    new_master_md = _render_master_index_md(cfg, domain_groups, len(ordered_rows))
    new_readme_md = _render_domains_readme(cfg, domain_groups, len(ordered_rows))
    new_domain_mds = {
        d: _render_domain_md(d, cfg["domains"][d], domain_groups[d])
        for d in cfg["domains_order"]
    }

    moved_count = 0
    links_rewritten = 0
    if not check_only:
        if move_files:
            for _rid, src_p, dst_p in moves_needed:
                dst_p.parent.mkdir(parents=True, exist_ok=True)
                src_p.rename(dst_p)
                moved_count += 1
            # Rewrite cross-links across every card to match its final domain directory.
            for _rid, dst_p in sorted(id_to_target.items()):
                if not dst_p.is_file():
                    continue
                old_t = dst_p.read_text(encoding="utf-8", errors="replace")
                new_t, n_rw = _rewrite_links_text(old_t, dst_p.parent, id_to_target)
                if n_rw > 0 and new_t != old_t:
                    dst_p.write_text(new_t, encoding="utf-8")
                    links_rewritten += n_rw
        index_json_path.write_text(new_json_txt, encoding="utf-8")
        index_md_path.write_text(new_master_md, encoding="utf-8")
        dom_idx_dir.mkdir(parents=True, exist_ok=True)
        (dom_idx_dir / "README.md").write_text(new_readme_md, encoding="utf-8")
        for d, content in new_domain_mds.items():
            (dom_idx_dir / f"{d}.md").write_text(content, encoding="utf-8")
    else:
        if index_json_path.read_text(encoding="utf-8") != new_json_txt:
            drift.append("INDEX_JSON_DRIFT: `references/recipes-index.json` differs from `kb-reindex` output.")
        if not index_md_path.is_file() or index_md_path.read_text(encoding="utf-8") != new_master_md:
            drift.append("INDEX_MD_DRIFT: `references/recipes-index.md` differs from `kb-reindex` output.")
        readme_p = dom_idx_dir / "README.md"
        if not readme_p.is_file() or readme_p.read_text(encoding="utf-8") != new_readme_md:
            drift.append(f"DOMAIN_INDEX_DRIFT: `references/{dom_dir_name}/README.md` is missing or stale.")
        for d, content in new_domain_mds.items():
            dp = dom_idx_dir / f"{d}.md"
            if not dp.is_file() or dp.read_text(encoding="utf-8") != content:
                drift.append(f"DOMAIN_INDEX_DRIFT: `references/{dom_dir_name}/{d}.md` is missing or stale.")

    return {
        "kind": "kb_reindex",
        "passed": len(drift) == 0,
        "check_only": check_only,
        "move_files": move_files,
        "total_recipes": len(ordered_rows),
        "domain_count": len(cfg["domains_order"]),
        "domains": {d: len(domain_groups[d]) for d in cfg["domains_order"]},
        "files_moved": moved_count,
        "links_rewritten": links_rewritten,
        "drift_count": len(drift),
        "drift": drift,
    }

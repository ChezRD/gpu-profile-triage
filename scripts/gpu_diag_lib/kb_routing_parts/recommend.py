"""Hot-op KB checklist builder and per-finding recipe recommendation scorer."""
from __future__ import annotations

import functools
import json
import re
from typing import Any

from ..parsing import normalize_kernel_sig
from ..recipes_io import _backend_matches
from .infer_targets import classify_kernel_op, infer_finding_targets
from .signals import SIGNAL_KB_PAIRS, expand_bottlenecks

PYTORCH_ONLY_RE = re.compile(
    r"\b(?:torch\.inference_mode|inductor|autocast|torch\.equal|torch\.ops|tvm_ffi|triton|named_parameters|nn\.linear|__dict__|py-spy|asyncio_q|gil-bound)\b",
    re.IGNORECASE,
)
_KW_TOK_RE = re.compile(r"[a-z0-9][a-z0-9._-]*")


@functools.lru_cache(maxsize=512)
def _compile_trigger_re(pattern: str) -> re.Pattern[str]:
    return re.compile(pattern)



def _blob_tokens(text: str) -> set[str]:
    toks: set[str] = set()
    for raw in _KW_TOK_RE.findall(text.lower()):
        toks.add(raw)
        if "-" in raw or "_" in raw or "." in raw:
            for part in re.split(r"[-_.]", raw):
                if len(part) >= 2:
                    toks.add(part)
    return toks



def _collect_op_checklists(recipes: list[dict[str, Any]], *, backend: str, framework: str) -> dict[str, dict[str, list[dict[str, Any]]]]:
    """Build `{op: {'win': [...], 'anti': [...]}}` declaratively from recipe `checklists` metadata."""
    fw = framework.strip().lower()
    raw_ops: dict[str, dict[str, list[tuple[int, dict[str, Any]]]]] = {}
    for r in recipes:
        if not _backend_matches(r["backend"], backend):
            continue
        if fw == "native" and r["source"] != "core" and PYTORCH_ONLY_RE.search(f"{r['id']} {r['hook']}".lower()):
            continue
        for chk in (r.get("checklists") or ()):
            op = str(chk.get("op") or "").strip()
            role = str(chk.get("role") or "").strip().lower()
            order = int(chk.get("order") or 0)
            if op and role in ("win", "anti"):
                raw_ops.setdefault(op, {"win": [], "anti": []})[role].append((order, r))
    out: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for op, roles in raw_ops.items():
        out[op] = {
            "win": [r for _, r in sorted(roles["win"], key=lambda x: (x[0], x[1]["id"]))],
            "anti": [r for _, r in sorted(roles["anti"], key=lambda x: (x[0], x[1]["id"]))],
        }
    return out


def build_hot_op_checklists(
    findings: list[dict[str, Any]],
    recipes: list[dict[str, Any]],
    *,
    backend: str = "cuda",
    framework: str = "native",
    top_k: int = 8,
) -> list[dict[str, Any]]:
    """Classify top-K hot kernel findings by op and guarantee >=1 WIN + >=1 ANTI KB recipe per hot op."""
    op_map = _collect_op_checklists(recipes, backend=backend, framework=framework)
    kernel_findings = [
        f for f in findings
        if str(f.get("category") or "").startswith(("NSYS_KERNEL", "NCU_"))
    ]
    kernel_findings.sort(key=lambda f: (-float(f.get("impact_ms") or 0.0), str(f.get("id") or "")))

    op_groups: dict[str, dict[str, Any]] = {}
    for f in kernel_findings[: max(1, top_k)]:
        ev = f.get("evidence") if isinstance(f.get("evidence"), dict) else {}
        kname = str(ev.get("short_name") or ev.get("kernel") or f.get("title") or "")
        op = classify_kernel_op(kname) or str(f.get("op_class") or "")
        if not op or op not in op_map:
            continue
        grp = op_groups.setdefault(op, {"op": op, "total_impact_ms": 0.0, "kernels": [], "findings": [], "_by_kernel": {}})
        k_dedup = normalize_kernel_sig(kname) or kname.strip() or str(f.get("id") or "")
        imp_f = float(f.get("impact_ms") or 0.0)
        if imp_f > grp["_by_kernel"].get(k_dedup, 0.0):
            grp["_by_kernel"][k_dedup] = imp_f
        grp["total_impact_ms"] = round(sum(grp["_by_kernel"].values()), 3)
        k_disp = kname[:72]
        if k_disp and k_disp not in grp["kernels"]:
            grp["kernels"].append(k_disp)
        fid = str(f.get("id") or "")
        if fid and fid not in grp["findings"]:
            grp["findings"].append(fid)

    checklists: list[dict[str, Any]] = []
    for op, grp in sorted(op_groups.items(), key=lambda kv: (-kv[1]["total_impact_ms"], kv[0])):
        spec = op_map[op]
        win_recs = [{"id": r["id"], "verdict": r["verdict"], "hook": r["hook"][:200]} for r in spec["win"]]
        anti_recs = [{"id": r["id"], "verdict": r["verdict"], "hook": r["hook"][:200]} for r in spec["anti"]]
        if not win_recs or not anti_recs:
            continue
        checklists.append({
            "op": op,
            "total_impact_ms": grp["total_impact_ms"],
            "kernels": grp["kernels"][:4],
            "findings": grp["findings"][:6],
            "win_recipes": win_recs,
            "anti_recipes": anti_recs,
        })
    return checklists


def _declarative_trigger_bonus(recipe: dict[str, Any], cat_u: str, blob: str) -> int:
    best = 0
    for trig in (recipe.get("triggers") or ()):
        req_cats = trig.get("cats") or ()
        if req_cats and not any(cat_u.startswith(c) for c in req_cats):
            continue
        pat = str(trig.get("pattern") or "")
        if pat and _compile_trigger_re(pat).search(blob):
            best = max(best, int(trig.get("weight") or 0))
    return best


_SPECULATIVE_FINDING_RE = re.compile(r"(?:^|[\W_])(?:speculat|draft)", re.IGNORECASE)
_MOE_OFFLOAD_FINDING_RE = re.compile(
    r"(?:^|[\W_])(?:moe|expert|(?<!mufu_)(?<!sfu_)offload|pcie|numa|h2d|d2h|nvme)(?:$|[\W_])",
    re.IGNORECASE,
)


def recommend_for_finding(
    finding: dict[str, Any],
    recipes: list[dict[str, Any]],
    *,
    backend: str = "cuda",
    framework: str = "all",
    max_try: int = 3,
    max_anti: int = 2,
) -> dict[str, Any]:
    ops, bns, kws = infer_finding_targets(finding)
    expanded_bns = expand_bottlenecks(bns)

    cat_u = str(finding.get("category") or "").upper()
    title = str(finding.get("title") or "")
    ev_f = finding.get("evidence") if isinstance(finding.get("evidence"), dict) else {}
    ev_blob = json.dumps(finding.get("evidence") or {}, ensure_ascii=False)
    blob = f"{cat_u} {title} {ev_blob}".lower()
    kname_f = str(ev_f.get("short_name") or ev_f.get("kernel") or title)
    op_cls = (classify_kernel_op(kname_f) or "") or str(finding.get("op_class") or "")
    find_blob_l = f"{title} {kname_f}".lower()
    is_kernel_microarch = cat_u.startswith(("NCU_", "FAIAL_", "HYGIENE_", "PTXAS_")) or bool(op_cls)
    mentions_spec = bool(_SPECULATIVE_FINDING_RE.search(find_blob_l))
    mentions_moe_offload = bool(_MOE_OFFLOAD_FINDING_RE.search(find_blob_l))

    scored_try: list[tuple[int, int, dict[str, Any]]] = []
    scored_anti: list[tuple[int, int, dict[str, Any]]] = []
    fw = framework.strip().lower()
    sig_pair = (SIGNAL_KB_PAIRS.get(cat_u) or {}) if "XE_" in cat_u else {}
    pin_win = str(sig_pair.get("win") or "")
    pin_anti = str(sig_pair.get("anti") or "")

    for r in recipes:
        if not _backend_matches(r["backend"], backend):
            continue
        r_blob = f"{r['id']} {r['hook']}".lower()
        if fw == "native" and r["source"] != "core" and PYTORCH_ONLY_RE.search(r_blob):
            continue
        r_op = r["op"].lower()
        if is_kernel_microarch and not mentions_spec and ("speculative" in r_op):
            continue
        if is_kernel_microarch and not mentions_moe_offload and r_op == "moe.offload":
            continue
        score = 0
        if r["id"] == pin_win or r["id"] == pin_anti:
            score += 20
        r_bn = r["bottleneck"].lower()
        if r_bn in expanded_bns:
            score += 4
        elif any(b in r_bn or r_bn in b for b in expanded_bns):
            score += 2
        if r_op in ops:
            score += 4
        elif any(o.split(".")[0] == r_op.split(".")[0] for o in ops):
            score += 2
        aff_pts = _declarative_trigger_bonus(r, cat_u, blob)
        if score == 0 and aff_pts == 0:
            continue
        score += aff_pts
        r_toks = _blob_tokens(r_blob)
        kw_hits = sum(
            1 for kw in kws
            if (kw in r_toks) or (len(kw) >= 6 and kw in r_blob)
        )
        score += min(6, kw_hits * 2)
        if r["source"] == "core" and backend.lower() in ("cuda", "all"):
            score += 1
        if score < 4:
            continue
        pref = 0 if r["verdict"] == "WIN" else 1
        compact = {
            "id": r["id"],
            "verdict": r["verdict"],
            "op": r["op"],
            "bottleneck": r["bottleneck"],
            "source": r["source"],
            "path": r.get("path", ""),
            "score": score,
            "hook": r["hook"][:220],
        }
        if r["verdict"] == "ANTI":
            scored_anti.append((score, 0 if r["source"] == "core" else 1, compact))
        else:
            scored_try.append((score, pref, compact))

    scored_try.sort(key=lambda x: (-x[0], x[1], x[2]["id"]))
    scored_anti.sort(key=lambda x: (-x[0], x[1], x[2]["id"]))
    if max_try >= 3 and len(bns) >= 2 and len(scored_try) > max_try:
        try_out: list[dict[str, Any]] = []
        bn_counts: dict[str, int] = {}
        overflow: list[tuple[int, dict[str, Any]]] = []
        top_score = scored_try[0][0]
        for sc, _pr, item in scored_try:
            bn_k = str(item.get("bottleneck") or "").lower()
            # Keep diversity across bottlenecks without demoting strong trigger matches (>2 pts ahead)
            if bn_counts.get(bn_k, 0) < 2 or sc >= top_score - 1:
                try_out.append(item)
                bn_counts[bn_k] = bn_counts.get(bn_k, 0) + 1
                if len(try_out) >= max_try:
                    break
            else:
                overflow.append((sc, item))
        if len(try_out) < max_try:
            try_out.extend(it for _, it in overflow[: max_try - len(try_out)])
    else:
        try_out = [x[2] for x in scored_try[:max_try]]
    anti_out = [x[2] for x in scored_anti[:max_anti]]

    op_map = _collect_op_checklists(recipes, backend=backend, framework=fw)
    if op_cls in op_map:
        spec = op_map[op_cls]
        have_try = {r["id"] for r in try_out}
        for r in spec["win"][:2]:
            if len(try_out) >= max_try:
                break
            if r["id"] not in have_try:
                try_out.append({
                    "id": r["id"], "verdict": r["verdict"], "op": r["op"],
                    "bottleneck": r["bottleneck"], "source": r["source"],
                    "path": r.get("path", ""), "score": 10, "hook": r["hook"][:220],
                })
                have_try.add(r["id"])
        have_anti = {r["id"] for r in anti_out}
        for r in spec["anti"][:1]:
            if len(anti_out) >= max_anti:
                break
            if r["id"] not in have_anti:
                anti_out.append({
                    "id": r["id"], "verdict": r["verdict"], "op": r["op"],
                    "bottleneck": r["bottleneck"], "source": r["source"],
                    "path": r.get("path", ""), "score": 10, "hook": r["hook"][:220],
                })
                have_anti.add(r["id"])

    return {
        "inferred_ops": sorted(ops),
        "inferred_bottlenecks": sorted(bns),
        "try_recipes": try_out[:max(0, max_try)],
        "anti_warnings": anti_out[:max(0, max_anti)],
    }

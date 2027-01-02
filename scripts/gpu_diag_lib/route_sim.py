"""Stdlib MoE router trace & expert cache simulator (random/static/oracle/lru/heat/belady)."""
from __future__ import annotations

import json
import math
import random
from collections import Counter, OrderedDict, defaultdict
from pathlib import Path
from typing import Any


def load_router_trace(path: Path, phase: str | None = None) -> dict[int, list[tuple[int, list[int]]]]:
    if not path.is_file():
        raise RuntimeError(f"Router trace not found: {path}")
    layers: dict[int, list[tuple[int, list[int]]]] = defaultdict(list)
    with path.open("r", encoding="utf-8") as f:
        for line_no, raw in enumerate(f, 1):
            line = raw.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                if phase and rec.get("phase", phase) != phase:
                    continue
                layers[int(rec["layer"])].append((int(rec["t"]), [int(e) for e in rec["experts"]]))
            except (ValueError, KeyError, TypeError) as exc:
                raise RuntimeError(f"{path}:{line_no}: malformed router trace line ({exc})") from exc
    for evs in layers.values():
        evs.sort(key=lambda x: x[0])
    return dict(layers)


def generate_demo_trace(
    kind: str,
    *,
    n_layers: int = 4,
    n_experts: int = 128,
    top_k: int = 4,
    n_tokens: int = 4000,
    seed: int = 7,
) -> dict[int, list[tuple[int, list[int]]]]:
    """Synthetic trace: `skewed` (Zipf global skew) or `uniform` (no global skew, local working-set segments)."""
    if kind not in ("skewed", "uniform"):
        raise RuntimeError(f"Unsupported demo trace kind `{kind}` (expected skewed|uniform).")
    rng = random.Random(seed)
    layers: dict[int, list[tuple[int, list[int]]]] = defaultdict(list)
    ids = list(range(n_experts))
    for lid in range(n_layers):
        if kind == "skewed":
            weights = [1.0 / (i + 1) ** 1.1 for i in range(n_experts)]
            rng.shuffle(weights)
            for t in range(n_tokens):
                picks: set[int] = set()
                while len(picks) < top_k:
                    picks.add(rng.choices(ids, weights=weights)[0])
                layers[lid].append((t, sorted(picks)))
        else:
            work: list[int] = []
            for t in range(n_tokens):
                if t % 200 == 0:
                    work = rng.sample(ids, max(top_k, n_experts // 4))
                pool = work if rng.random() < 0.9 else ids
                layers[lid].append((t, sorted(rng.sample(pool, top_k))))
    return dict(layers)


def _effective_experts(counts: Counter[int]) -> float:
    total = sum(counts.values())
    if total <= 0:
        return 0.0
    h = -sum((c / total) * math.log(c / total) for c in counts.values() if c > 0)
    return math.exp(h)


def _top_set(counts: Counter[int], slots: int, n_experts: int) -> set[int]:
    order = sorted(range(n_experts), key=lambda e: (-counts.get(e, 0), e))
    return set(order[:slots])


def _run_static(steps: list[list[int]], resident: set[int]) -> tuple[int, int]:
    hits = total = 0
    for picks in steps:
        for e in picks:
            total += 1
            if e in resident:
                hits += 1
    return hits, total


def _run_lru(steps: list[list[int]], start: set[int], counts: Counter[int]) -> tuple[int, int, int]:
    order: OrderedDict[int, None] = OrderedDict(
        (e, None) for e in sorted(start, key=lambda e: counts.get(e, 0))
    )
    hits = total = moves = 0
    for picks in steps:
        for e in picks:
            total += 1
            if e in order:
                hits += 1
                order.move_to_end(e)
            else:
                if order:
                    order.popitem(last=False)
                order[e] = None
                moves += 1
    return hits, total, moves


def _run_heat(
    steps: list[list[int]],
    start: set[int],
    decay: float,
    decay_every: int,
    hyst: float,
    swaps: int,
) -> tuple[int, int, int]:
    resident = set(start)
    heat: dict[int, float] = defaultdict(float)
    hits = total = moves = 0
    for t, picks in enumerate(steps, 1):
        missed: list[int] = []
        for e in picks:
            total += 1
            if e in resident:
                hits += 1
            else:
                missed.append(e)
            heat[e] += 1.0
        if decay_every > 0 and t % decay_every == 0:
            for e in heat:
                heat[e] *= decay
        for _ in range(max(0, swaps)):
            cand = [e for e in missed if e not in resident]
            if not cand or not resident:
                break
            up = max(cand, key=lambda e: heat[e])
            down = min(resident, key=lambda e: heat[e])
            if heat[up] > heat[down] * hyst + 1.0:
                resident.remove(down)
                resident.add(up)
                moves += 1
            else:
                break
    return hits, total, moves


def _run_belady(steps: list[list[int]], start: set[int]) -> tuple[int, int, int]:
    flat = [e for picks in steps for e in picks]
    nxt = [math.inf] * len(flat)
    last: dict[int, float] = {}
    for i in range(len(flat) - 1, -1, -1):
        nxt[i] = last.get(flat[i], math.inf)
        last[flat[i]] = float(i)
    resident = {e: last.get(e, math.inf) for e in start}
    hits = moves = 0
    for i, e in enumerate(flat):
        if e in resident:
            hits += 1
        else:
            if not resident:
                continue
            victim = max(resident, key=lambda k: resident[k])
            if resident[victim] <= nxt[i]:
                continue
            del resident[victim]
            moves += 1
        resident[e] = nxt[i]
    return hits, len(flat), moves


def simulate_router_cache(
    *,
    trace_path: Path | None = None,
    demo: str | None = None,
    phase: str | None = None,
    slots: int | None = None,
    fraction: float = 0.5,
    experts: int | None = None,
    split: float = 0.5,
    decay: float = 0.9,
    decay_every: int = 256,
    hyst: float = 1.25,
    swaps: int = 1,
    demo_tokens: int = 4000,
    seed: int = 7,
) -> dict[str, Any]:
    """Simulate random/static/oracle/lru/heat/belady expert cache policies on a JSONL or demo router trace."""
    if demo:
        layers = generate_demo_trace(demo, n_tokens=demo_tokens, seed=seed)
        source_label = f"demo:{demo}"
    elif trace_path is not None:
        layers = load_router_trace(trace_path, phase=phase)
        source_label = str(trace_path)
    else:
        raise RuntimeError("Provide `<trace.jsonl>` or `--demo skewed|uniform` for `route-sim`.")
    if not layers:
        raise RuntimeError("Router trace contains 0 records after filtering.")
    if not (0.0 < split < 1.0):
        raise RuntimeError(f"`--split` must be in (0, 1), got {split}")

    rows: dict[str, dict[str, Any]] = {}
    for lid in sorted(layers):
        steps_all = [p for _, p in layers[lid]]
        cut = int(len(steps_all) * split)
        train, test = steps_all[:cut], steps_all[cut:]
        if not train or not test:
            continue
        max_eid = max((e for p in steps_all for e in p), default=-1)
        n_exp = experts if experts is not None else (max_eid + 1)
        if n_exp <= 0:
            continue
        s_cnt = slots if slots is not None else max(1, round(fraction * n_exp))
        s_cnt = max(1, min(s_cnt, n_exp))

        c_all = Counter(e for p in steps_all for e in p)
        c_train = Counter(e for p in train for e in p)
        c_test = Counter(e for p in test for e in p)
        start = _top_set(c_train, s_cnt, n_exp)

        st_h, total = _run_static(test, start)
        if total <= 0:
            continue
        or_h, _ = _run_static(test, _top_set(c_test, s_cnt, n_exp))
        lru_h, _, lru_m = _run_lru(test, start, c_train)
        heat_h, _, heat_m = _run_heat(test, start, decay, decay_every, hyst, swaps)
        bel_h, _, bel_m = _run_belady(test, start)
        eff = _effective_experts(c_all)
        rows[str(lid)] = {
            "layer": lid,
            "experts": n_exp,
            "slots": s_cnt,
            "tokens_test": len(test),
            "picks_test": total,
            "effective_experts": round(eff, 1),
            "skew_ratio": round(eff / max(1, n_exp), 3),
            "random": round(s_cnt / n_exp, 4),
            "static": round(st_h / total, 4),
            "oracle": round(or_h / total, 4),
            "lru": round(lru_h / total, 4),
            "heat": round(heat_h / total, 4),
            "belady": round(bel_h / total, 4),
            "lru_moves_per_token": round(lru_m / len(test), 3),
            "heat_moves_per_token": round(heat_m / len(test), 3),
            "belady_moves_per_token": round(bel_m / len(test), 3),
        }

    if not rows:
        raise RuntimeError("Router trace is too short for the chosen `--split`.")

    policies = ("random", "static", "oracle", "lru", "heat", "belady")
    total_picks = sum(r["picks_test"] for r in rows.values())
    agg: dict[str, float] = {
        k: round(sum(r[k] * r["picks_test"] for r in rows.values()) / max(1, total_picks), 4)
        for k in policies
    }
    for mk in ("lru_moves_per_token", "heat_moves_per_token", "belady_moves_per_token"):
        agg[mk] = round(sum(r[mk] for r in rows.values()), 3)
    avg_eff = round(sum(r["effective_experts"] for r in rows.values()) / len(rows), 1)
    avg_skew_ratio = round(sum(r["skew_ratio"] for r in rows.values()) / len(rows), 3)

    gap_pts = round((agg["static"] - agg["random"]) * 100.0, 2)
    belady_gap_pts = round((agg["belady"] - agg["heat"]) * 100.0, 2)
    if gap_pts < 10.0:
        verdict = "WEAK_SKEW_LIVE_CACHE_PRIMARY"
        hint = "Weak global skew (<10 pts static vs random): do NOT rely on a static hot profile; live LRU/heat cache is the primary lever."
    else:
        verdict = "STRONG_SKEW_STATIC_PLUS_LIVE_CACHE"
        hint = "Strong global skew (>=10 pts static vs random): pin static top-S hot experts in VRAM and layer a hysteresis live cache on top."

    return {
        "kind": "route_sim",
        "source": source_label,
        "phase": phase,
        "layer_count": len(rows),
        "avg_effective_experts": avg_eff,
        "avg_skew_ratio": avg_skew_ratio,
        "verdict": verdict,
        "static_minus_random_pts": gap_pts,
        "live_cache_headroom_pts": belady_gap_pts,
        "hint": hint,
        "all": agg,
        "layers": rows,
    }

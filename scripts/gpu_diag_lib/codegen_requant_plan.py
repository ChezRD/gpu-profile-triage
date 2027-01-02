"""Python 1:1 mirror of the C11 non-additive R-D/EAR/TOPS mixed-bpw planner (`cg_requant_plan.c`)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config_loader import load_abi_schema_cfg, load_codecs_cfg

_U64_MAX = (1 << 64) - 1


@dataclass
class PlannedChoice:
    struct_size: int
    abi_version: int
    tensor_id: int
    chosen_codec_id: int
    svd_rank: int
    est_delta_ear: float
    est_bytes: int


def _est_bytes(n_rows: int, k_cols: int, bpw_x1000: int, svd_rank: int) -> int:
    elems = n_rows * k_cols
    base_b = (elems * bpw_x1000 + 7999) // 8000
    extra_b = (n_rows + k_cols) * svd_rank * 2 if svd_rank > 0 else 0
    total = base_b + extra_b
    if total > _U64_MAX:
        raise OverflowError("planned byte size exceeds uint64_t")
    return total


def _adjust_cost(
    raw_cost: float,
    interaction_adj: float,
    is_asym: bool,
    tier_idx: int,
    is_l24: bool,
    n_rows: int,
    k_cols: int,
    flags: int,
    *,
    use_shapley_bit: int,
    prefer_asym_bit: int,
    enforce_tops_bit: int,
    sym_mse_penalty: float,
    asym_penalty_mask: int,
    l24_ear_bonus: float,
    l24_max_dim: int,
) -> float:
    e = raw_cost + (interaction_adj if (flags & use_shapley_bit) else 0.0)
    e = max(e, 0.0)
    if (flags & prefer_asym_bit) and (not is_asym) and (asym_penalty_mask & (1 << tier_idx)):
        e *= sym_mse_penalty
    if (flags & enforce_tops_bit) and is_l24 and min(n_rows, k_cols) <= l24_max_dim:
        e = max(0.0, e - l24_ear_bonus)
    return e


def plan_mixed_bpw(
    tensors: list[Any],
    costs: list[Any],
    budget: Any,
    allowed_codecs: list[int],
    config_dir: Path | None = None,
) -> tuple[int, list[PlannedChoice]]:
    """Deterministic 1:1 mirror of C11 `cg_requant_plan_mixed_bpw`."""
    schema = load_abi_schema_cfg(config_dir)
    abi_ver = int(schema["abi_version"])
    err = schema["constants"]["err"]
    pf_bits = schema["constants"]["plan_flag"]
    codecs_cfg = load_codecs_cfg(config_dir)
    rr = codecs_cfg["requant_rules"]
    pf = codecs_cfg["plan_tops_floors"]
    tier_order = [str(x) for x in rr["tier_order"]]
    l24_set = {str(x) for x in pf.get("l24_codecs") or ()}
    wc = codecs_cfg["weight_codecs"]

    by_id: dict[int, tuple[str, dict[str, Any], int, bool]] = {}
    for name, sp in wc.items():
        cid = int(sp["codec_id"])
        by_id[cid] = (name, sp, tier_order.index(str(sp["tier"])), name in l24_set)

    dom_pairs = [
        (int(wc[a]["codec_id"]), int(wc[b]["codec_id"]))
        for a, b in (pf.get("dominated_pairs") or ())
    ]
    asym_penalty_mask = 0
    for tn in pf["asym_penalty_tiers"]:
        asym_penalty_mask |= 1 << tier_order.index(str(tn))

    sym_mse_penalty = float(pf["sym_mse_penalty"])
    l24_ear_bonus = float(pf["l24_ear_bonus"])
    l24_max_dim = int(pf["l24_max_dim"])
    optimize_ear_bit = int(pf_bits["OPTIMIZE_EAR"])
    use_shapley_bit = int(pf_bits["USE_SHAPLEY_INTERACTION"])
    prefer_asym_bit = int(pf_bits["PREFER_ASYMMETRIC"])
    enforce_tops_bit = int(pf_bits["ENFORCE_TOPS_FLOOR"])

    if not tensors or budget is None or not allowed_codecs:
        return int(err["INVALID_ARG"]), []
    if int(budget.struct_size) != 32 or int(budget.abi_version) != abi_ver:
        return int(err["ABI_MISMATCH"]), []
    target_bytes = int(budget.target_bytes)
    target_ear_floor = float(budget.target_ear_floor)
    max_cvar10_tv = float(budget.max_cvar10_tv)
    flags = int(budget.flags)
    if target_bytes == 0 and target_ear_floor <= 0.0:
        return int(err["INVALID_ARG"]), []

    allowed_set = {int(c) for c in allowed_codecs}
    for cid in allowed_set:
        if cid not in by_id:
            return int(err["INVALID_CODEC"]), []
    for cc in costs:
        if int(cc.struct_size) != 40 or int(cc.abi_version) != abi_ver:
            return int(err["ABI_MISMATCH"]), []
        if int(cc.codec_id) not in by_id:
            return int(err["INVALID_CODEC"]), []
        if int(cc.svd_rank) < 0:
            return int(err["INVALID_ARG"]), []
    for ts in tensors:
        if int(ts.struct_size) != 48 or int(ts.abi_version) != abi_ver:
            return int(err["ABI_MISMATCH"]), []
        if int(ts.n_rows) <= 0 or int(ts.k_cols) <= 0:
            return int(err["INVALID_ARG"]), []
        if int(ts.cost_count) > 0:
            if int(ts.cost_offset) + int(ts.cost_count) > len(costs):
                return int(err["INVALID_ARG"]), []
            for j in range(int(ts.cost_count)):
                if int(costs[int(ts.cost_offset) + j].tensor_id) != int(ts.tensor_id):
                    return int(err["INVALID_ARG"]), []
        if int(ts.min_codec_id) > 0 and int(ts.min_codec_id) not in by_id:
            return int(err["INVALID_CODEC"]), []
        if int(ts.max_codec_id) > 0 and int(ts.max_codec_id) not in by_id:
            return int(err["INVALID_CODEC"]), []

    enforce_tops = bool(flags & enforce_tops_bit)
    optimize_ear = bool(flags & optimize_ear_bit)

    def _is_dominated(cid: int) -> bool:
        return any(d_a == cid and d_b in allowed_set for d_a, d_b in dom_pairs)

    all_cands: list[list[tuple[int, int, int, float, float]]] = []
    chosen_idx: list[int] = []
    for ts in tensors:
        nr, kc = int(ts.n_rows), int(ts.k_cols)
        min_bpw = int(by_id[int(ts.min_codec_id)][1]["bpw_x1000"]) if int(ts.min_codec_id) > 0 else 0
        max_bpw = int(by_id[int(ts.max_codec_id)][1]["bpw_x1000"]) if int(ts.max_codec_id) > 0 else 0
        if min_bpw > 0 and max_bpw > 0 and min_bpw > max_bpw:
            return int(err["INVALID_ARG"]), []
        c_list: list[tuple[int, int, int, float, float]] = []
        if int(ts.cost_count) > 0:
            off = int(ts.cost_offset)
            for j in range(int(ts.cost_count)):
                cc = costs[off + j]
                cid = int(cc.codec_id)
                if cid not in allowed_set:
                    continue
                _, sp, tier_i, is_l24 = by_id[cid]
                cid_bpw = int(sp["bpw_x1000"])
                if min_bpw > 0 and cid_bpw < min_bpw:
                    continue
                if max_bpw > 0 and cid_bpw > max_bpw:
                    continue
                if enforce_tops and _is_dominated(cid):
                    continue
                if max_cvar10_tv > 0.0 and float(cc.delta_cvar10_tv) > max_cvar10_tv:
                    continue
                try:
                    eb = _est_bytes(nr, kc, cid_bpw, int(cc.svd_rank))
                except OverflowError:
                    return int(err["OVERFLOW"]), []
                eff_ear = _adjust_cost(
                    float(cc.delta_ear),
                    float(cc.interaction_adj),
                    bool(sp["is_asymmetric"]),
                    tier_i,
                    is_l24,
                    nr,
                    kc,
                    flags,
                    use_shapley_bit=use_shapley_bit,
                    prefer_asym_bit=prefer_asym_bit,
                    enforce_tops_bit=enforce_tops_bit,
                    sym_mse_penalty=sym_mse_penalty,
                    asym_penalty_mask=asym_penalty_mask,
                    l24_ear_bonus=l24_ear_bonus,
                    l24_max_dim=l24_max_dim,
                )
                raw_obj = float(cc.delta_ear) if optimize_ear else (float(cc.delta_kl) if float(cc.delta_kl) > 0.0 else float(cc.delta_ear))
                eff_obj = eff_ear if optimize_ear else _adjust_cost(
                    raw_obj,
                    float(cc.interaction_adj),
                    bool(sp["is_asymmetric"]),
                    tier_i,
                    is_l24,
                    nr,
                    kc,
                    flags,
                    use_shapley_bit=use_shapley_bit,
                    prefer_asym_bit=prefer_asym_bit,
                    enforce_tops_bit=enforce_tops_bit,
                    sym_mse_penalty=sym_mse_penalty,
                    asym_penalty_mask=asym_penalty_mask,
                    l24_ear_bonus=l24_ear_bonus,
                    l24_max_dim=l24_max_dim,
                )
                c_list.append((cid, int(cc.svd_rank), eb, eff_ear, eff_obj))
        else:
            for cid in allowed_codecs:
                cid_i = int(cid)
                _, sp, tier_i, is_l24 = by_id[cid_i]
                cid_bpw = int(sp["bpw_x1000"])
                if min_bpw > 0 and cid_bpw < min_bpw:
                    continue
                if max_bpw > 0 and cid_bpw > max_bpw:
                    continue
                if enforce_tops and _is_dominated(cid_i):
                    continue
                bpw = cid_bpw / 1000.0
                dkl = float(ts.sensitivity_kl_per_bit) * max(0.0, 16.0 - bpw)
                dear = min(1.0, dkl * 0.5)
                dcvar = min(1.0, dear * 1.5)
                if max_cvar10_tv > 0.0 and dcvar > max_cvar10_tv:
                    continue
                try:
                    eb = _est_bytes(nr, kc, cid_bpw, 0)
                except OverflowError:
                    return int(err["OVERFLOW"]), []
                eff_ear = _adjust_cost(
                    dear,
                    0.0,
                    bool(sp["is_asymmetric"]),
                    tier_i,
                    is_l24,
                    nr,
                    kc,
                    flags,
                    use_shapley_bit=use_shapley_bit,
                    prefer_asym_bit=prefer_asym_bit,
                    enforce_tops_bit=enforce_tops_bit,
                    sym_mse_penalty=sym_mse_penalty,
                    asym_penalty_mask=asym_penalty_mask,
                    l24_ear_bonus=l24_ear_bonus,
                    l24_max_dim=l24_max_dim,
                )
                eff_obj = eff_ear if optimize_ear else _adjust_cost(
                    dkl if dkl > 0.0 else dear,
                    0.0,
                    bool(sp["is_asymmetric"]),
                    tier_i,
                    is_l24,
                    nr,
                    kc,
                    flags,
                    use_shapley_bit=use_shapley_bit,
                    prefer_asym_bit=prefer_asym_bit,
                    enforce_tops_bit=enforce_tops_bit,
                    sym_mse_penalty=sym_mse_penalty,
                    asym_penalty_mask=asym_penalty_mask,
                    l24_ear_bonus=l24_ear_bonus,
                    l24_max_dim=l24_max_dim,
                )
                c_list.append((cid_i, 0, eb, eff_ear, eff_obj))
        if not c_list:
            return int(err["BUDGET_INFEASIBLE"]), []
        best = min(range(len(c_list)), key=lambda idx: (c_list[idx][2], c_list[idx][4], c_list[idx][0], c_list[idx][1]))
        all_cands.append(c_list)
        chosen_idx.append(best)

    total_bytes = sum(all_cands[t][chosen_idx[t]][2] for t in range(len(tensors)))
    total_ear_drop = sum(all_cands[t][chosen_idx[t]][3] for t in range(len(tensors)))
    if target_bytes > 0 and total_bytes > target_bytes:
        return int(err["BUDGET_INFEASIBLE"]), []

    while True:
        ear_ok = (target_ear_floor <= 0.0) or ((1.0 - total_ear_drop) >= target_ear_floor)
        if target_bytes == 0 and ear_ok:
            break
        best_t = -1
        best_j = -1
        best_score = -1.0
        best_gain = -1.0
        for t, c_list in enumerate(all_cands):
            cur = c_list[chosen_idx[t]]
            for j, nxt in enumerate(c_list):
                if j == chosen_idx[t]:
                    continue
                gain = cur[4] - nxt[4]
                if gain <= 1e-12:
                    continue
                new_total = total_bytes - cur[2] + nxt[2]
                if target_bytes > 0 and new_total > target_bytes:
                    continue
                dbytes = max(0, nxt[2] - cur[2])
                score = gain / float(dbytes if dbytes > 0 else 1)
                take = False
                if best_t < 0 or score > best_score + 1e-15:
                    take = True
                elif abs(score - best_score) <= 1e-15:
                    if gain > best_gain + 1e-15:
                        take = True
                    elif abs(gain - best_gain) <= 1e-15:
                        prev = all_cands[best_t][best_j]
                        if (t, nxt[0], nxt[1]) < (best_t, prev[0], prev[1]):
                            take = True
                if take:
                    best_t, best_j, best_score, best_gain = t, j, score, gain
        if best_t < 0:
            break
        cur = all_cands[best_t][chosen_idx[best_t]]
        nxt = all_cands[best_t][best_j]
        total_bytes = total_bytes - cur[2] + nxt[2]
        total_ear_drop = total_ear_drop - cur[3] + nxt[3]
        chosen_idx[best_t] = best_j

    if target_bytes > 0 and total_bytes > target_bytes:
        return int(err["BUDGET_INFEASIBLE"]), []
    if target_ear_floor > 0.0 and (1.0 - total_ear_drop) < target_ear_floor:
        return int(err["BUDGET_INFEASIBLE"]), []

    out = [
        PlannedChoice(
            struct_size=32,
            abi_version=abi_ver,
            tensor_id=int(tensors[t].tensor_id),
            chosen_codec_id=all_cands[t][chosen_idx[t]][0],
            svd_rank=all_cands[t][chosen_idx[t]][1],
            est_delta_ear=all_cands[t][chosen_idx[t]][3],
            est_bytes=all_cands[t][chosen_idx[t]][2],
        )
        for t in range(len(tensors))
    ]
    return int(err["OK"]), out

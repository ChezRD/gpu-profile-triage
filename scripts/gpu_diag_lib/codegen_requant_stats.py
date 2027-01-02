"""Host FP64 reference, quality gate, holdout preset selector, and renderer for `skel_requant_stats.cuh`."""
from __future__ import annotations

import math
from typing import Any

from .codegen_core import resolve_template_dir

TEMPLATE_PATH = resolve_template_dir("kernels", "cuda") / "skel_requant_stats.cuh"

CG_REQUANT_ROUTED_EXPERT = 1 << 12
CG_HOLDOUT_AUTO_DAMP_ON_RANK_DEF = 1 << 1
REQUANT_STATS_HIST_BINS = 256
REQUANT_STATS_HIST_LO = 1.0e-4
REQUANT_STATS_HIST_HI = 16.0


def render_requant_stats_cu(*, block_threads: int = 128, pass_mode: str = "eval") -> str:
    """Render a self-contained standalone `.cu` wrapper over `templates/cuda/skel_requant_stats.cuh`."""
    if block_threads not in (32, 64, 128, 256):
        raise ValueError(f"Unsupported block_threads={block_threads}")
    hdr_src = "\n".join(
        ln for ln in TEMPLATE_PATH.read_text(encoding="utf-8").splitlines()
        if ln.strip() != "#pragma once"
    )
    if pass_mode == "pass1":
        return (
            f"{hdr_src}\n\n"
            f"extern \"C\" __global__ __launch_bounds__({block_threads}) void k_quant_stats_pass1_amax(\n"
            "    const float* ref_slab, float* row_amax, gpu_triage_cg::RequantPass1Stats* out_stats,\n"
            "    int row_offset, int slab_rows, int k_cols\n"
            ") {\n"
            f"    gpu_triage_cg::requant_stats_pass1_amax_impl<{block_threads}>("
            "ref_slab, row_amax, out_stats, row_offset, slab_rows, k_cols);\n"
            "}\n"
        )
    if pass_mode == "eval":
        return (
            f"{hdr_src}\n\n"
            f"extern \"C\" __global__ __launch_bounds__({block_threads}) void k_quant_stats_eval_slab(\n"
            "    const float* ref_slab, const float* quant_slab, const float* imatrix_diag,\n"
            "    const float* row_tr, gpu_triage_cg::RequantStatsAccum* accum,\n"
            "    float* tail_buf, unsigned int tail_cap, float tail_thresh,\n"
            "    int row_offset, int slab_rows, int k_cols\n"
            ") {\n"
            f"    gpu_triage_cg::requant_stats_eval_slab_impl<{block_threads}>("
            "ref_slab, quant_slab, imatrix_diag, row_tr, accum, tail_buf, tail_cap, tail_thresh, "
            "row_offset, slab_rows, k_cols);\n"
            "}\n"
        )
    raise ValueError(f"Unsupported pass_mode={pass_mode!r}")


def _p999_from_hist(hist_bins: list[int], total_elems: int) -> float:
    if total_elems <= 0:
        return 0.0
    target = math.ceil(0.999 * float(total_elems))
    cum = 0
    log_lo = math.log(REQUANT_STATS_HIST_LO)
    step = (math.log(REQUANT_STATS_HIST_HI) - log_lo) / float(REQUANT_STATS_HIST_BINS - 1)
    for idx, cnt in enumerate(hist_bins):
        cum += int(cnt)
        if cum >= target:
            return math.exp(log_lo + float(idx) * step)
    return REQUANT_STATS_HIST_HI


def _p999_from_sorted_tail(tail_ratios: list[float], total_elems: int) -> float:
    if total_elems <= 0 or not tail_ratios:
        return 0.0
    s = sorted(float(v) for v in tail_ratios)
    # Index from the upper tail so exact order statistic matches full-array p99.9.
    rank_from_top = max(0, total_elems - math.ceil(0.999 * float(total_elems)))
    pos = len(s) - 1 - rank_from_top
    if pos < 0:
        return s[0]
    if pos >= len(s):
        return s[-1]
    return s[pos]


def finalize_requant_stats_host(
    accum: dict[str, Any],
    *,
    tail_ratios: list[float] | None = None,
) -> dict[str, Any]:
    """Convert raw FP64 accumulator sums (+ optional exact top-tail buffer) into `CgRequantStats` fields."""
    n = int(accum["total_elems"])
    if n <= 0:
        return {
            "mse": 0.0,
            "hessian_err": 0.0,
            "sqnr_db": 0.0,
            "cos_sim": 0.0,
            "max_abs_err": 0.0,
            "tail_p999_ratio": 0.0,
            "frac_broken_gt1": 0.0,
            "saddle_j": 0.0,
            "cos_noise_floor": 0.0,
            "tail_exact": True,
        }
    inv_n = 1.0 / float(n)
    sum_sq_ref = float(accum["sum_sq_ref"])
    sum_sq_q = float(accum["sum_sq_q"])
    sum_dot = float(accum["sum_dot"])
    sum_sq_err = float(accum["sum_sq_err"])
    hessian_err = float(accum["hessian_err"])
    mse = sum_sq_err * inv_n

    if sum_sq_err <= 0.0:
        sqnr_db = 120.0
    elif sum_sq_ref <= 0.0:
        sqnr_db = -120.0
    else:
        sqnr_db = 10.0 * math.log10(sum_sq_ref / sum_sq_err)

    cos_denom = math.sqrt(max(0.0, sum_sq_ref * sum_sq_q))
    cos_sim = (sum_dot / cos_denom) if cos_denom > 0.0 else 0.0

    lo_sq = float(accum["sum_sq_ref_lo"])
    hi_sq = float(accum["sum_sq_ref_hi"])
    cross = float(accum["sum_dot_half_cross"])
    half_denom = math.sqrt(max(0.0, lo_sq * hi_sq))
    r_half = (cross / half_denom) if half_denom > 0.0 else 0.0
    r_half = min(1.0, max(0.0, r_half))
    cos_noise_floor = (2.0 * r_half) / (1.0 + r_half)

    m1 = float(accum["sum_d1"]) * inv_n
    m2 = float(accum["sum_d2"]) * inv_n
    m3 = float(accum["sum_d3"]) * inv_n
    m4 = float(accum["sum_d4"]) * inv_n
    var = max(0.0, m2 - m1 * m1)
    mu4 = max(0.0, m4 - 4.0 * m1 * m3 + 6.0 * m1 * m1 * m2 - 3.0 * (m1 ** 4))
    excess_kurt = (mu4 / (var * var) - 3.0) if var > 1.0e-30 else 0.0
    saddle_j = max(0.0, excess_kurt / 6.0)

    frac_broken = float(int(accum["count_broken_gt1"])) * inv_n
    overflow = int(accum.get("tail_overflow", 0))
    needed_tail = max(1, n - math.ceil(0.999 * float(n)) + 1)
    if tail_ratios is not None and overflow == 0 and len(tail_ratios) >= needed_tail:
        tail_p999 = _p999_from_sorted_tail(tail_ratios, n)
        tail_exact = True
    else:
        tail_p999 = _p999_from_hist(list(accum.get("hist_bins") or []), n)
        tail_exact = False

    return {
        "mse": mse,
        "hessian_err": hessian_err,
        "sqnr_db": sqnr_db,
        "cos_sim": cos_sim,
        "max_abs_err": float(accum["max_abs_err"]),
        "tail_p999_ratio": tail_p999,
        "frac_broken_gt1": frac_broken,
        "saddle_j": saddle_j,
        "cos_noise_floor": cos_noise_floor,
        "tail_exact": tail_exact,
    }


def compute_requant_stats_fp64(
    ref_rows: list[list[float]],
    quant_rows: list[list[float]],
    *,
    imatrix_diag: list[float] | None = None,
    row_tr: list[float] | None = None,
    tail_thresh: float = 0.0,
) -> dict[str, Any]:
    """Exact CPU FP64 reference matching `skel_requant_stats.cuh`."""
    if len(ref_rows) != len(quant_rows):
        raise ValueError("ref_rows and quant_rows row count mismatch")
    sum_sq_ref = sum_sq_q = sum_dot = sum_sq_err = hessian_err = 0.0
    sum_cross = sum_lo = sum_hi = 0.0
    sum_d1 = sum_d2 = sum_d3 = sum_d4 = 0.0
    max_abs_err = 0.0
    count_broken = 0
    total_elems = 0
    ratios: list[float] = []
    hist_bins = [0] * REQUANT_STATS_HIST_BINS
    log_lo = math.log(REQUANT_STATS_HIST_LO)
    inv_span = float(REQUANT_STATS_HIST_BINS - 1) / (math.log(REQUANT_STATS_HIST_HI) - log_lo)

    for r_idx, (rr, qr) in enumerate(zip(ref_rows, quant_rows, strict=True)):
        if len(rr) != len(qr):
            raise ValueError(f"row {r_idx} width mismatch")
        t_r = max(float(row_tr[r_idx]), 1.0e-12) if row_tr is not None else 1.0
        k_cols = len(rr)
        for c in range(k_cols):
            r = float(rr[c])
            q = float(qr[c])
            d = r - q
            d2 = d * d
            h = float(imatrix_diag[c]) if imatrix_diag is not None else 1.0
            sum_sq_ref += r * r
            sum_sq_q += q * q
            sum_dot += r * q
            sum_sq_err += d2
            hessian_err += d2 * h
            sum_d1 += d
            sum_d2 += d2
            sum_d3 += d2 * d
            sum_d4 += d2 * d2
            if (c & 1) == 0:
                sum_lo += r * r
                if c + 1 < k_cols:
                    sum_cross += r * float(rr[c + 1])
            else:
                sum_hi += r * r
            ad = abs(d)
            max_abs_err = max(max_abs_err, ad)
            ratio = ad / t_r
            if ratio > 1.0:
                count_broken += 1
            clamped = min(REQUANT_STATS_HIST_HI, max(REQUANT_STATS_HIST_LO, ratio))
            b = int((math.log(clamped) - log_lo) * inv_span)
            b = min(REQUANT_STATS_HIST_BINS - 1, max(0, b))
            hist_bins[b] += 1
            if ratio >= tail_thresh:
                ratios.append(ratio)
            total_elems += 1

    accum = {
        "sum_sq_ref": sum_sq_ref,
        "sum_sq_q": sum_sq_q,
        "sum_dot": sum_dot,
        "sum_sq_err": sum_sq_err,
        "hessian_err": hessian_err,
        "sum_dot_half_cross": sum_cross,
        "sum_sq_ref_lo": sum_lo,
        "sum_sq_ref_hi": sum_hi,
        "sum_d1": sum_d1,
        "sum_d2": sum_d2,
        "sum_d3": sum_d3,
        "sum_d4": sum_d4,
        "max_abs_err": max_abs_err,
        "count_broken_gt1": count_broken,
        "total_elems": total_elems,
        "tail_overflow": 0,
        "hist_bins": hist_bins,
    }
    return finalize_requant_stats_host(accum, tail_ratios=ratios)


def evaluate_requant_quality_gate(stats: dict[str, Any], desc: dict[str, Any]) -> dict[str, Any]:
    """Check `CgRequantStats` against `CgRequantDesc` quality thresholds and escalation policy."""
    reasons: list[str] = []
    max_mse = float(desc.get("max_mse") or 0.0)
    min_cos = float(desc.get("min_cos_sim") or 0.0)
    min_sqnr = float(desc.get("min_sqnr_db") or 0.0)
    max_tail = float(desc.get("max_tail_p999") or 0.0)
    max_broken = float(desc.get("max_frac_broken") or 0.0)
    max_saddle = float(desc.get("max_saddle_j") or 0.0)
    min_margin = float(desc.get("min_cos_margin") or 0.0)

    if max_mse > 0.0 and float(stats["mse"]) > max_mse:
        reasons.append(f"mse {stats['mse']:.6g} > max_mse {max_mse:.6g}")
    if min_cos > 0.0 and float(stats["cos_sim"]) < min_cos:
        reasons.append(f"cos_sim {stats['cos_sim']:.6g} < min_cos_sim {min_cos:.6g}")
    if min_sqnr > 0.0 and float(stats["sqnr_db"]) < min_sqnr:
        reasons.append(f"sqnr_db {stats['sqnr_db']:.4f} < min_sqnr_db {min_sqnr:.4f}")
    if max_tail > 0.0 and float(stats["tail_p999_ratio"]) > max_tail:
        reasons.append(f"tail_p999_ratio {stats['tail_p999_ratio']:.6g} > max_tail_p999 {max_tail:.6g}")
    if max_broken > 0.0 and float(stats["frac_broken_gt1"]) > max_broken:
        reasons.append(f"frac_broken_gt1 {stats['frac_broken_gt1']:.6g} > max_frac_broken {max_broken:.6g}")
    if max_saddle > 0.0 and float(stats["saddle_j"]) > max_saddle:
        reasons.append(f"saddle_j {stats['saddle_j']:.6g} > max_saddle_j {max_saddle:.6g}")
    if min_margin > 0.0 and float(stats["cos_sim"]) <= float(stats["cos_noise_floor"]) + min_margin:
        reasons.append(
            f"cos_sim {stats['cos_sim']:.6g} <= cos_noise_floor {stats['cos_noise_floor']:.6g} + {min_margin:.6g}",
        )

    passed = len(reasons) == 0
    esc_id = int(desc.get("escalate_codec_id") or 0)
    return {
        "passed": passed,
        "failed_reasons": reasons,
        "should_escalate": (not passed) and (esc_id > 0),
        "escalate_codec_id": esc_id if (not passed) else 0,
    }


def select_ldlq_preset(
    tier: str,
    cal_tokens: int,
    k_cols: int,
    flags: int = 0,
    holdout_flags: int = 0,
    *,
    is_scalar_2bit: bool = False,
) -> dict[str, Any]:
    """Select verified `(alpha, beta, damp, route_hint)` preset for BlockLDLQ/GPTAQ/FOEM holdout policy."""
    tier_u = tier.strip().upper()
    routed = bool(flags & CG_REQUANT_ROUTED_EXPERT)
    auto_damp = bool(holdout_flags & CG_HOLDOUT_AUTO_DAMP_ON_RANK_DEF)
    rank_def = int(cal_tokens) < int(k_cols)

    alpha = 0.25
    beta = 0.20
    damp = 0.05
    route_hint = "default"

    if tier_u == "T3":
        alpha, beta, damp = 0.25, 0.20, 0.05
    elif tier_u in ("T5", "T6"):
        if rank_def:
            alpha, beta, damp = 0.25, 0.20, 0.05
        else:
            alpha, beta, damp = 0.0, 0.0, 0.05

    if is_scalar_2bit and rank_def and auto_damp:
        damp = 0.25
        route_hint = "fitq2"

    if routed:
        alpha = 0.0

    return {
        "alpha": alpha,
        "beta": beta,
        "damp": damp,
        "route_hint": route_hint,
        "rank_deficient": rank_def,
    }

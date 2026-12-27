"""Linear OLS cost-model fitter and prompt-length vs decode-context gate."""
from __future__ import annotations

import csv
import math
import re
from pathlib import Path
from typing import Any

from .parsing import _load_json_report, parse_locale_float

# ---------------------------------------------------------------------------
# Subcommand 8: Linear Cost-Model Fitter (t = a + b1*x1 + ... -> ceiling & lever split)
# ---------------------------------------------------------------------------

def _solve_linear_system(a: list[list[float]], b: list[float]) -> list[float]:
    n = len(b)
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(m[r][col]))
        if abs(m[piv][col]) < 1e-12:
            raise RuntimeError("Regressors are collinear or constant; vary x across runs.")
        m[col], m[piv] = m[piv], m[col]
        for r in range(col + 1, n):
            fac = m[r][col] / m[col][col]
            for c in range(col, n + 1):
                m[r][c] -= fac * m[col][c]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        x[i] = (m[i][n] - sum(m[i][c] * x[c] for c in range(i + 1, n))) / m[i][i]
    return x


def _fit_cost_rows(source: str, y_f: list[float], x_cols: list[str], x_rows: list[list[float]]) -> dict[str, Any]:
    k = len(x_cols) + 1
    if len(y_f) < k + 1:
        raise RuntimeError(f"Need at least {k + 1} rows for {k} coefficients, got {len(y_f)}.")
    # Column-scale regressors so X^T X stays well-conditioned for large x (e.g. 1e5..1e7 tokens/bytes).
    scales = [1.0]
    for j in range(len(x_cols)):
        s_max = max((abs(xv[j]) for xv in x_rows), default=1.0)
        scales.append(s_max if s_max > 1e-12 else 1.0)
    feats_scaled = [[1.0] + [xv[j] / scales[j + 1] for j in range(len(x_cols))] for xv in x_rows]
    xtx = [[sum(f[i] * f[j] for f in feats_scaled) for j in range(k)] for i in range(k)]
    xty = [sum(f[i] * yi for f, yi in zip(feats_scaled, y_f, strict=True)) for i in range(k)]
    coef_scaled = _solve_linear_system(xtx, xty)
    coef = [coef_scaled[i] / scales[i] for i in range(k)]
    feats = [[1.0] + xv for xv in x_rows]
    pred = [sum(c * v for c, v in zip(coef, f, strict=True)) for f in feats]
    mean_y = sum(y_f) / len(y_f)
    ss_tot = sum((yi - mean_y) ** 2 for yi in y_f)
    ss_res = sum((yi - pi) ** 2 for yi, pi in zip(y_f, pred, strict=True))
    r2_val: float | None = (1.0 - ss_res / ss_tot) if ss_tot > 0 else None
    if r2_val is not None and not math.isfinite(r2_val):
        r2_val = None

    const_a = coef[0]
    if not all(math.isfinite(c) for c in coef):
        raise RuntimeError("Cost model regression produced non-finite coefficients (collinear or degenerate inputs).")
    ceiling_per_sec = round(1000.0 / const_a, 2) if const_a > 1e-9 else None
    terms = {name: round(val, 6) for name, val in zip(x_cols, coef[1:], strict=True)}
    max_x_share_pct = None
    recommendation = ""
    if len(x_cols) == 1 and const_a > 0:
        if coef[1] < 0.0:
            max_x_share_pct = 0.0
            recommendation = f"`{x_cols[0]}` has negative slope ({coef[1]:.4f} ms/unit) — verify measurement noise/clocks or non-linear regime before trusting linear extrapolation."
        else:
            shares = [
                min(100.0, max(0.0, 100.0 * (coef[1] * f[1]) / p))
                for f, p in zip(feats, pred, strict=True)
                if p > 1e-9
            ]
            max_x_share_pct = round(max(shares), 1) if shares else 0.0
            if max_x_share_pct < 20.0:
                recommendation = f"`{x_cols[0]}` term is only <= {max_x_share_pct}% of time -> optimize the CONSTANT part (`a={const_a:.2f} ms`: kernels, graphs, fusion)."
            else:
                recommendation = f"`{x_cols[0]}` term is up to {max_x_share_pct}% of time -> optimize `{x_cols[0]}` (bytes/misses/rows) before micro-tuning constant part."

    return {
        "kind": "cost_fit",
        "source": source,
        "n_rows": len(y_f),
        "constant_ms": round(const_a, 4),
        "terms": terms,
        "r2": round(r2_val, 5) if r2_val is not None else None,
        "zero_x_ceiling_per_sec": ceiling_per_sec,
        "max_x_term_share_pct": max_x_share_pct,
        "recommendation": recommendation,
    }


def fit_cost_model(csv_path: Path, y_col: str, x_cols: list[str]) -> dict[str, Any]:
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    k = len(x_cols) + 1
    if len(rows) < k + 1:
        raise RuntimeError(f"Need at least {k + 1} rows for {k} coefficients, got {len(rows)}.")
    y_f: list[float] = []
    x_rows: list[list[float]] = []
    for idx, r in enumerate(rows, 1):
        if y_col not in r:
            raise RuntimeError(f"Column `{y_col}` not found in {csv_path}; available: {list(r.keys())}")
        yv = parse_locale_float(r[y_col])
        if yv is None:
            raise RuntimeError(f"Non-numeric or empty value in y column `{y_col}` at row {idx}: {r[y_col]!r}")
        y_f.append(float(yv))
        xv: list[float] = []
        for c in x_cols:
            if c not in r:
                raise RuntimeError(f"Column `{c}` not found in {csv_path}; available: {list(r.keys())}")
            v = parse_locale_float(r[c])
            if v is None:
                raise RuntimeError(f"Non-numeric or empty value in x column `{c}` at row {idx}: {r[c]!r}")
            xv.append(float(v))
        x_rows.append(xv)
    return _fit_cost_rows(str(csv_path), y_f, x_cols, x_rows)


def fit_cost_model_from_nsys(
    specs: list[str],
    x_name: str = "x",
    metric: str = "auto",
    short_prompt_long_decode: Path | None = None,
    decode_pos: float | None = None,
) -> dict[str, Any]:
    """Fit linear cost model directly from `X=diag_nsys.json` pairs without manual CSV scraping."""
    parsed: list[tuple[float, Path, dict[str, Any], dict[str, Any]]] = []
    for item in specs:
        if "=" not in item:
            raise RuntimeError(f"Invalid --nsys entry `{item}`; expected `NUMBER=path/to/diag_nsys.json`")
        x_str, p_str = item.split("=", 1)
        x_raw = x_str.strip()
        x_mult = 1.0
        if x_raw and x_raw[-1] in ("k", "K"):
            x_mult = 1000.0
            x_raw = x_raw[:-1]
        elif x_raw and x_raw[-1] in ("m", "M"):
            x_mult = 1_000_000.0
            x_raw = x_raw[:-1]
        xv = parse_locale_float(x_raw)
        if xv is None:
            raise RuntimeError(f"Non-numeric x value in --nsys entry `{item}`")
        xv = float(xv) * x_mult
        if not math.isfinite(xv):
            raise RuntimeError(f"Non-finite x value after scaling in --nsys entry `{item}`")
        p = Path(p_str.strip())
        data = _load_json_report(p, ("nsys",))
        if "summary" not in data or not isinstance(data.get("summary"), dict):
            raise RuntimeError(f"{p} is not a gpu_diag nsys JSON report (missing summary)")
        parsed.append((float(xv), p, data["summary"], data))

    if metric == "auto":
        if all("ms_per_round" in s for _, _, s, _ in parsed):
            metric_key = "ms_per_round"
        else:
            metric_key = "window_ms"
    else:
        metric_key = metric

    y_f: list[float] = []
    x_rows: list[list[float]] = []
    points: list[dict[str, Any]] = []
    sigs: list[tuple[Any, ...]] = []
    for xv, p, s, data in parsed:
        yv = s.get(metric_key)
        if yv is None and metric_key == "window_wall_ms":
            yv = s.get("window_ms")
        if yv is None or isinstance(yv, bool):
            raise RuntimeError(f"Metric `{metric_key}` missing or invalid in {p} summary (available: {sorted(s.keys())})")
        try:
            yv_f = float(yv)
        except (TypeError, ValueError) as exc:
            raise RuntimeError(f"Metric `{metric_key}` non-numeric in {p} summary: {yv!r}") from exc
        if not math.isfinite(yv_f):
            raise RuntimeError(f"Metric `{metric_key}` missing or non-finite in {p} summary (available: {sorted(s.keys())})")
        y_f.append(yv_f)
        x_rows.append([xv])
        pt: dict[str, Any] = {x_name: xv, metric_key: yv_f, "file": str(p)}
        if s.get("total_kernel_launches") is not None:
            pt["launches"] = s.get("total_kernel_launches")
        points.append(pt)
        if s.get("total_kernel_launches") is not None and data.get("kernels"):
            top_sig = tuple(
                (str(k.get("short_name") or ""), int(k.get("calls") or 0), int(k.get("grid_max") or 0))
                for k in (data.get("kernels") or [])[:6]
            )
            sigs.append((int(s["total_kernel_launches"]), top_sig))

    rep = _fit_cost_rows(f"nsys:{metric_key}", y_f, [x_name], x_rows)
    rep["metric"] = metric_key
    rep["points"] = points

    # Fail-closed sweep integrity check: detect ignored CLI sweep flags (e.g. `--T` ignored -> identical GPU workload)
    warnings: list[str] = []
    sweep_valid = True
    xs_vals = [x[0] for x in x_rows]
    x_min, x_max = min(xs_vals), max(xs_vals)
    x_ratio = (x_max / x_min) if x_min > 0 else (float("inf") if x_max > 0 else 1.0)
    y_min, y_max = min(y_f), max(y_f)
    y_span_pct = round(100.0 * (y_max - y_min) / max(1e-9, abs(y_min)), 2)
    dup_files = len({p.resolve() for _, p, _, _ in parsed}) < len(parsed)
    identical_gpu_workload = (len(sigs) == len(parsed) and len(sigs) >= 2 and len(set(sigs)) == 1)
    if dup_files:
        sweep_valid = False
        warnings.append(
            f"SWEEP_DUPLICATE_INPUT: same nsys JSON file passed for multiple `{x_name}` points — capture distinct runs per `{x_name}`."
        )
    elif identical_gpu_workload and x_ratio >= 2.0 and y_span_pct < 15.0 and float(rep.get("max_x_term_share_pct") or 0.0) < 15.0:
        sweep_valid = False
        warnings.append(
            f"SWEEP_NO_OP_SUSPECT: `{x_name}` varied {x_ratio:.1f}x ({x_min:g}..{x_max:g}), yet all {len(parsed)} nsys traces have "
            f"IDENTICAL kernel launches ({sigs[0][0]}) and IDENTICAL (calls, grid_max) across top kernels with only {y_span_pct}% time span "
            f"(R^2={rep['r2']}). Verify that the benchmark CLI did NOT ignore `--{x_name}` (pass `--allow-flat-sweep` only for genuinely O(1) constant-grid benchmarks)."
        )
    rep["sweep_valid"] = sweep_valid
    rep["identical_gpu_workload"] = identical_gpu_workload
    rep["y_span_pct"] = y_span_pct

    # Prompt-length != Decode-context gate (catches N_TOK hardcodes in BMMA-KV, n_splits, and graph buckets)
    is_ctx_sweep = bool(re.search(r"ctx|pos|seq|len|context", x_name, re.I))
    if short_prompt_long_decode is not None:
        sp_data = _load_json_report(short_prompt_long_decode, ("nsys",))
        if "summary" not in sp_data or not isinstance(sp_data.get("summary"), dict):
            raise RuntimeError(f"{short_prompt_long_decode} is not a gpu_diag nsys JSON report (missing summary)")
        # Choose matching reference long-prompt trace at `decode_pos` (or closest x >= 16, else max x)
        if decode_pos is not None:
            if isinstance(decode_pos, bool) or not math.isfinite(float(decode_pos)):
                raise RuntimeError(f"Invalid non-finite `--decode-pos`: {decode_pos!r}")
            ref_tuple = min(parsed, key=lambda t: abs(t[0] - float(decode_pos)))
        else:
            min_pos = 16000.0 if x_max >= 1000.0 else 16.0
            ge16 = [t for t in parsed if t[0] >= min_pos]
            ref_tuple = min(ge16, key=lambda t: t[0]) if ge16 else max(parsed, key=lambda t: t[0])
        ref_x, ref_p, ref_s, ref_data = ref_tuple
        sp_s = sp_data["summary"]
        ref_ks = ref_data.get("kernels") or []
        sp_ks = sp_data.get("kernels") or []

        bmma_re = re.compile(r"coarse_kv|kv_score|kv_select|score_pages|select_pages|bitmask_kv|bmma.*kv", re.I)
        split_attn_re = re.compile(r"split_?kv|attn_decode|attn_verify|kv_decode", re.I)

        ref_bmma = [k for k in ref_ks if bmma_re.search(str(k.get("short_name") or "")) and int(k.get("calls") or 0) > 0]
        sp_bmma = [k for k in sp_ks if bmma_re.search(str(k.get("short_name") or "")) and int(k.get("calls") or 0) > 0]
        pvd_failures: list[str] = []
        if ref_bmma and not sp_bmma:
            pvd_failures.append(
                f"PROMPT_LEN_HARDCODE_BMMA_SKIP: coarse BMMA-KV kernel `{ref_bmma[0]['short_name']}` ran in long-prompt "
                f"`{x_name}={ref_x:g}` ({ref_p.name}), but had 0 calls in short-prompt long-decode `{short_prompt_long_decode.name}` "
                "(likely `if (N_TOK > topk + 576)` instead of runtime `eff_pos > topk + 576`)."
            )

        sp_by_name = {str(k.get("short_name") or ""): k for k in sp_ks}
        for rk in ref_ks:
            rname = str(rk.get("short_name") or "")
            if not split_attn_re.search(rname) or re.search(r"reduce|merge", rname, re.I):
                continue
            rg = int(rk.get("grid_max") or 0)
            sk = sp_by_name.get(rname)
            if sk is not None and rg >= 8:
                sg = int(sk.get("grid_max") or 0)
                if sg > 0 and rg >= 2 * sg:
                    pvd_failures.append(
                        f"PROMPT_LEN_HARDCODE_SPLITS_COLLAPSE: `{rname}` grid_max collapsed {rg} -> {sg} ({rg/sg:.1f}x drop) "
                        f"on short-prompt long-decode `{short_prompt_long_decode.name}` vs `{x_name}={ref_x:g}` "
                        "(likely `n_splits` sized from `N_TOK` instead of runtime `*d_pos_ptr`)."
                    )
        if ref_s.get(metric_key) is not None and sp_s.get(metric_key) is None:
            raise RuntimeError(
                f"Unit mismatch: sweep uses `{metric_key}`, but `--short-prompt-long-decode` `{short_prompt_long_decode.name}` "
                f"is missing `{metric_key}` (pass `--rounds` when capturing short-prompt trace so both use `{metric_key}`)."
            )
        ref_y = float(ref_s.get(metric_key) if ref_s.get(metric_key) is not None else (ref_s.get("window_ms") or 0.0))
        sp_y = float(sp_s.get(metric_key) if sp_s.get(metric_key) is not None else (sp_s.get("window_ms") or 0.0))
        if ref_y > 0 and sp_y > ref_y * 1.25 and not pvd_failures:
            pvd_failures.append(
                f"PROMPT_LEN_HARDCODE_SPLITS_COLLAPSE: short-prompt long-decode `{short_prompt_long_decode.name}` "
                f"{metric_key}={sp_y:.3f} ms regressed +{100.0*(sp_y-ref_y)/ref_y:.1f}% vs long-prompt `{x_name}={ref_x:g}` ({ref_y:.3f} ms)."
            )

        rep["prompt_vs_decode_ref_x"] = ref_x
        rep["prompt_vs_decode_file"] = str(short_prompt_long_decode)
        if pvd_failures:
            rep["prompt_vs_decode_gate"] = "FAIL"
            sweep_valid = False
            rep["sweep_valid"] = False
            warnings.extend(pvd_failures)
        else:
            rep["prompt_vs_decode_gate"] = "PASS"
    elif is_ctx_sweep:
        rep["prompt_vs_decode_gate"] = "NOT_VERIFIED"
        rep["prompt_vs_decode_hint"] = (
            "Prompt-length != Decode-context invariant: pair long-prompt sweeps with "
            "`--short-prompt-long-decode <diag_short_16k.json>` (N_TOK <= 256, pos >= 16K) "
            "to catch hardcoded N_TOK guards in BMMA-KV, n_splits, and graph buckets."
        )

    if warnings:
        rep["warnings"] = warnings
        rep["recommendation"] = (
            f"INVALID SWEEP (`{warnings[0].split(':', 1)[0]}`): do NOT trust cost-fit until benchmark CLI genuinely varies `{x_name}` on GPU."
        )
    return rep



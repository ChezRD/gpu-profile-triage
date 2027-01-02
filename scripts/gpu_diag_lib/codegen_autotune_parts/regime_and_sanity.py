"""Autotune mirrored schedules, regime buckets, clock checks, and buffer sanity classifiers."""
from __future__ import annotations

import re
import subprocess
import sys
from typing import Any

from ..codegen_regime_basis import RUNG_CAPABILITY_DAG
from ..cuda_caps import probe_live_cuda_device


def _facade_subprocess_run(*args: Any, **kwargs: Any) -> Any:
    mod = sys.modules.get("gpu_diag_lib.codegen_autotune")
    sp = getattr(mod, "subprocess", subprocess) if mod is not None else subprocess
    return sp.run(*args, **kwargs)


def _facade_probe_live_cuda_device(*args: Any, **kwargs: Any) -> Any:
    mod = sys.modules.get("gpu_diag_lib.codegen_autotune")
    fn = getattr(mod, "probe_live_cuda_device", probe_live_cuda_device) if mod is not None else probe_live_cuda_device
    return fn(*args, **kwargs)


REGIME_SWEEP_M_VALUES = (1, 16, 64, 128, 512)


def build_mirrored_schedule(symbols: list[str], rounds: int = 2) -> list[list[str]]:
    """Build mirrored `AB..F / F..BA` round ordering to cancel thermal/clock drift across variants."""
    uniq = list(dict.fromkeys(str(s) for s in symbols if s))
    n_rounds = max(1, int(rounds))
    schedule: list[list[str]] = []
    for r in range(n_rounds):
        schedule.append(list(uniq) if (r % 2 == 0) else list(reversed(uniq)))
    return schedule


def dedup_orthogonal_variants(variants: list[dict[str, Any]], *, max_variants: int = 6) -> tuple[list[dict[str, Any]], int]:
    """Drop `GROUP_M`-only clones and enforce the `<= 6` orthogonal variant ceiling."""
    kept: list[dict[str, Any]] = []
    seen_geom: set[tuple[Any, ...]] = set()
    dropped = 0
    for v in variants:
        tl = v.get("tile") or {}
        ln = v.get("launch") or {}
        sig = (
            int(tl.get("bm") or 0),
            int(tl.get("bn") or 0),
            int(tl.get("bk") or 0),
            int(tl.get("stages") or 0),
            int(tl.get("split_k") or 1),
            int(ln.get("threads_per_cta") or 0),
            int(ln.get("min_blocks_per_sm") or 0),
            int(ln.get("max_regs") or 0),
            int(ln.get("static_smem_bytes") or 0),
            int(ln.get("dyn_smem_bytes") or 0),
        )
        if sig in seen_geom or len(kept) >= max_variants:
            dropped += 1
            continue
        seen_geom.add(sig)
        kept.append(v)
    return kept, dropped


def m_regime_bucket(m_dim: int) -> str:
    """Map batch/token dimension `M` to its canonical autotune regime bucket."""
    m = int(m_dim)
    if m <= 1:
        return "M1"
    if m <= 16:
        return "M2_16"
    if m <= 64:
        return "M17_64"
    if m <= 256:
        return "M65_256"
    return "M257P"


def bucket_shape_key(m_dim: int, sm_count: int) -> str:
    """Build canonical bucketed autotune cache key `B_<bucket>_SM<sm>`."""
    return f"B_{m_regime_bucket(m_dim)}_SM{int(sm_count)}"


def _check_gpu_clocks_locked() -> tuple[bool | None, str | None]:
    """Probe GPU graphics clock lock status via `nvidia-smi`.

    Returns `(clocks_locked, warning)`:
    - `(True, None)` when current and application graphics clocks match.
    - `(False, warning)` when current and application graphics clocks differ.
    - `(None, warning)` when `nvidia-smi` fails or reports deprecated/unavailable application clocks.
    """
    try:
        res = _facade_subprocess_run(
            [
                "nvidia-smi",
                "--query-gpu=clocks.current.graphics,clocks.applications.graphics",
                "--format=csv,noheader,nounits",
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None, "clocks_probe_unavailable: nvidia-smi failed or timed out"
    if res.returncode != 0:
        return None, "clocks_probe_unavailable: nvidia-smi exited non-zero"
    lines = [ln.strip() for ln in (res.stdout or "").splitlines() if ln.strip()]
    if not lines:
        return None, "clocks_probe_unavailable: empty nvidia-smi output"
    parts = [p.strip() for p in lines[0].split(",", 1)]
    if len(parts) < 2:
        return None, f"clocks_probe_unparseable: {lines[0]}"
    cur_s, app_s = parts[0], parts[1]
    if not cur_s.isdigit() or not app_s.isdigit():
        return None, f"clocks_lock_unknown: current={cur_s} applications={app_s}"
    cur_mhz = int(cur_s)
    app_mhz = int(app_s)
    if cur_mhz == app_mhz:
        return True, None
    return False, f"clocks_unlocked: current={cur_mhz}MHz != applications={app_mhz}MHz"


def _variant_regime_sig(v: dict[str, Any]) -> tuple[int, int, int, int, int]:
    """Return `(bm, bn, split_k, min_m, max_m)` regime signature for wildcard safety checks."""
    tl = v.get("tile") or {}
    rb = v.get("regime_bounds") or {}
    return (
        int(tl.get("bm") or 0),
        int(tl.get("bn") or 0),
        int(tl.get("split_k") or 1),
        int(rb.get("min_m") or 0),
        int(rb.get("max_m") or 0),
    )


def _allows_wildcard_entry(variants: list[dict[str, Any]]) -> bool:
    """Allow wildcard `*` only for single-variant or regime-uniform roles."""
    if len(variants) <= 1:
        return True
    return len({_variant_regime_sig(v) for v in variants}) == 1


_SANITY_EXCLUDE_SUBSTRS = (
    "ctrl", "state", "ring", "token_id", "cta_idx",
    "idx", "index", "slot", "block_table", "page_table", "seq_len",
    "cu_seqlen", "ctr", "count", "flag", "mask", "offset", "seed",
    "pos", "fault", "cancel", "eos", "d_m_ptr",
)
_SENTINEL_CHANGE_OUT_NAMES = frozenset({
    "out_token_ids", "out_page_ids", "out_n_selected",
})
_QUANT_OUT_NAMES = frozenset({
    "d_out_q", "d_out_i8", "out_q", "q_q", "y_out", "y_q_u32",
    "out_i8", "d_out_i32",
    "y_fp4_u32", "y_scales_ue4m3",
    "kv_pages", "k_b1",
    "c_i32", "w_q24", "w_q7_24",
})


def _is_mutable_float_ptr(ctype: str) -> bool:
    """Return True for non-const `float*`/`float2*`/`float4*` device pointers."""
    ct = str(ctype or "").strip()
    if "*" not in ct:
        return False
    lhs = ct.split("*", 1)[0]
    if "const" in lhs.lower().split():
        return False
    return bool(re.search(r"\bfloat(?:2|4)?\b", lhs))


def _sanity_buf_kind(pnm: str, ctype: str) -> int | None:
    """Classify a mutable device pointer for GPU output sanity checking.

    Returns:
      - `0`: mutable `float*`/`float2*`/`float4*` (`k_check_finite_f32`)
      - `1`: mutable `uint16_t*` scale buffers (`k_check_finite_ue8m7`)
      - `2`: mutable quantized/KV/train output buffers (`k_check_nonzero_u32`)
      - `3`: mutable ID/count outputs initialized to `0xDEADBEEFu` (`k_check_changed_u32`)
      - `None`: read-only or excluded control/index/state/ring pointer
    """
    if _is_mutable_float_ptr(ctype):
        return 0
    ct = str(ctype or "").strip()
    if "*" not in ct:
        return None
    lhs_l = ct.split("*", 1)[0].lower()
    if "const" in lhs_l.split():
        return None
    nm = str(pnm or "").strip().lower()
    if re.search(r"\b(?:uint32_t|int32_t)\b", lhs_l) and nm in _SENTINEL_CHANGE_OUT_NAMES:
        return 3
    if any(tok in nm for tok in _SANITY_EXCLUDE_SUBSTRS):
        return None
    if re.search(r"\buint16_t\b", lhs_l) and "scale" in nm:
        return 1
    if re.search(r"\b(?:uint32_t|int8_t|int32_t)\b", lhs_l) and (
        nm in _QUANT_OUT_NAMES or nm.endswith(("_out_q", "_out_i8", "_q_u32"))
    ):
        return 2
    return None


def _check_buf_spec(var_name: str, pnm: str, pct: str, p_elems: int, p_seed: int) -> str | None:
    kind = _sanity_buf_kind(pnm, pct)
    if kind is None:
        return None
    cb_n = p_elems * 2 if kind == 1 else p_elems
    return f"{{{var_name}, {cb_n}ULL, 0x{p_seed:08x}ULL, {kind}}}"


def _detect_host_sm_num() -> int | None:
    try:
        res = _facade_subprocess_run(
            ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
            check=False,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if res.returncode != 0:
        return None
    first = (res.stdout or "").strip().splitlines()
    if not first or "." not in first[0]:
        return None
    maj, mn = first[0].strip().split(".", 1)
    if maj.isdigit() and mn.isdigit():
        return int(maj) * 10 + int(mn)
    return None


def _select_target_rung(manifest: dict[str, Any], rung: str | None) -> str:
    emitted = list(manifest.get("emitted_rungs") or [])
    if not emitted:
        raise ValueError("Bundle manifest contains zero `emitted_rungs`.")
    if rung:
        rn = str(rung).strip().lower()
        if rn not in emitted:
            raise ValueError(f"Requested rung `{rung}` not in emitted_rungs ({', '.join(emitted)}).")
        return rn
    host_sm = _detect_host_sm_num()
    if host_sm is not None:
        ranked = sorted(
            emitted,
            key=lambda rr: int((RUNG_CAPABILITY_DAG.get(rr) or {}).get("sm_num") or 0),
            reverse=True,
        )
        for rr in ranked:
            rsm = int((RUNG_CAPABILITY_DAG.get(rr) or {}).get("sm_num") or 0)
            if host_sm >= rsm:
                return rr
    return str(manifest.get("default_rung") or emitted[0])


def _resolve_sm_count(sm_count: int | None) -> int:
    """Resolve GPU SM count from explicit override or live `libcuda.so.1` probe (zero SKU hardcodes)."""
    if sm_count is not None and int(sm_count) > 0:
        return int(sm_count)
    dev = _facade_probe_live_cuda_device()
    if dev is not None and int(dev.get("sm_count") or 0) > 0:
        return int(dev["sm_count"])
    raise ValueError("Unable to probe live GPU SM count via libcuda.so.1; pass `--sm-count N` explicitly.")

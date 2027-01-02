"""Zero-boilerplate `bundle-autotune` bridge with mirrored AB..F/F..BA rounds and `table_sha256` caching."""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import statistics
import subprocess
import tempfile
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from .codegen_bundle_gate import extract_global_c_abi
from .codegen_core import resolve_template_dir
from .codegen_regime_basis import RUNG_CAPABILITY_DAG, compute_table_sha256, isa_features_to_mask, select_cold_variant
from .common import named_lock
from .cuda_caps import probe_live_cuda_device
from .docker_tool import resolve_dynamic_cpu_budget
from .ptxas_tool import nvcc_arch_flags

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
        res = subprocess.run(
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
        res = subprocess.run(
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
    dev = probe_live_cuda_device()
    if dev is not None and int(dev.get("sm_count") or 0) > 0:
        return int(dev["sm_count"])
    raise ValueError("Unable to probe live GPU SM count via libcuda.so.1; pass `--sm-count N` explicitly.")


def _scalar_arg_expr(param: dict[str, Any], *, m_dim: int, n_dim: int, k_dim: int, split_k: int = 1) -> tuple[str, str]:
    """Return `(c_decl_type, c_value_expr)` for one ABI scalar parameter."""
    nm = str(param.get("name") or "").strip().lower()
    ct = str(param.get("c_type") or "int").strip()
    if "double" in ct:
        val = "1.0" if any(t in nm for t in ("scale", "alpha", "inv", "beta", "eps")) else "0.0"
        return "double", val
    if "float" in ct:
        if "conf_threshold" in nm:
            return "float", "0.25f"
        if nm == "lr":
            return "float", "1e-3f"
        val = "1.0f" if any(t in nm for t in ("scale", "alpha", "inv", "beta", "eps")) else "0.0f"
        return "float", val
    is_u64 = any(t in ct for t in ("uint64", "size_t", "unsigned long long"))
    is_i64 = any(t in ct for t in ("int64", "long long")) and not is_u64
    is_u32 = any(t in ct for t in ("uint32", "unsigned")) and not is_u64
    eff_sk = max(1, int(split_k))
    eff_seq = max(256, int(m_dim))
    eff_n = max(1, int(n_dim))
    eff_k = max(1, int(k_dim))
    if nm in ("n_splits", "split_k", "split_kv", "num_splits") or ("split" in nm and "size" not in nm):
        v = eff_sk
    elif "split" in nm and "size" in nm:
        v = max(1, (min(4096, eff_seq) + eff_sk - 1) // eff_sk)
    elif "group_m" in nm:
        v = 1
    elif "seq_len" in nm or "kv_len" in nm or "max_seq" in nm or "ctx_len" in nm:
        v = min(4096, eff_seq)
    elif nm in ("n_tokens", "tokens"):
        v = max(1, min(32, int(m_dim)))
    elif nm == "n_tok":
        v = max(1, min(16, int(m_dim)))
    elif nm == "batch_size":
        v = max(1, min(4, int(m_dim)))
    elif nm == "block_len":
        v = 4
    elif nm == "mask_token_id":
        v = 0
    elif nm == "max_unmask_per_step":
        v = 4
    elif nm == "step_idx":
        v = 0
    elif nm == "n_streams":
        v = 4
    elif nm == "sinkhorn_iters":
        v = 10
    elif nm in ("n_blocks", "n_hash_heads"):
        v = 4
    elif nm == "table_slots":
        v = 32
    elif nm == "ngram_n":
        v = 3
    elif nm == "n_idx_heads":
        v = 8
    elif nm == "idx_dim":
        v = 64
    elif nm == "top_k_sel":
        v = 16
    elif nm == "n_total_experts":
        v = 8
    elif nm == "n_compute_experts":
        v = 6
    elif nm == "head_shift":
        v = 0
    elif nm == "d_dim":
        v = min(4096, max(64, eff_k))
    elif nm == "n_heads":
        v = 8
    elif "vocab" in nm:
        v = max(4096, eff_n)
    elif nm == "dim":
        v = min(128, max(64, eff_k))
    elif "hidden" in nm or "d_model" in nm:
        v = max(256, eff_k)
    elif "n_q_heads" in nm or "q_heads" in nm:
        v = 8
    elif "n_kv_heads" in nm or "kv_heads" in nm:
        v = 2
    elif "page_tokens" in nm or "page_size" in nm:
        v = 32
    elif "n_pages" in nm or "max_pages" in nm or "num_pages" in nm:
        v = max(8, (eff_seq + 31) // 32)
    elif "num_experts" in nm or "n_experts" in nm:
        v = 8
    elif "top_k" in nm or "topk" in nm:
        v = 2
    elif "n_slots" in nm or "slots" in nm:
        v = max(2, min(64, int(m_dim)))
    elif "rotary_dim" in nm:
        v = min(64, min(128, eff_k))
    elif "win_len" in nm:
        v = min(128, max(32, int(m_dim)))
    elif "head_dim" in nm:
        v = min(128, eff_k)
    elif "active_m" in nm or nm in ("m", "m_dim", "rows", "batch") or nm.startswith("m_"):
        v = int(m_dim)
    elif nm in ("n", "n_dim", "cols", "out_features", "n_out") or nm.startswith("n_out"):
        v = eff_n
    elif nm in ("k", "k_dim", "in_features", "k_in") or nm.startswith("k_"):
        v = eff_k
    elif "ldc" in nm or "stride_c" in nm or "ld_out" in nm or "stride_out" in nm:
        v = eff_n
    elif "ld" in nm or "stride" in nm:
        v = eff_k
    else:
        v = 1
    if is_u64:
        return "unsigned long long", f"{max(0, v)}ULL"
    if is_i64:
        return "long long", f"{v}LL"
    if is_u32:
        return "unsigned int", f"{max(0, v)}u"
    return "int", str(v)


def _is_index_or_ctrl_ptr(pnm: str, ctype: str) -> bool:
    """Identify device pointers holding indices, tables, counters, masks, or flags (must stay in-bounds, never 0x3Cxxxxxx)."""
    nm = pnm.lower()
    ct = ctype.lower()
    if any(
        tok in nm
        for tok in (
            "slot_expert", "slot_map", "block_table", "page_table", "cu_seqlen",
            "token_id", "top_id", "route_id", "d_m_ptr", "done_ctr", "active_page", "kv_ind",
            "active_tok", "topk_idx", "hash_coeff", "unmasked_count",
        )
    ):
        return True
    if (
        nm in ("a_i32", "b_i32", "c_i32", "w_q24", "w_q7_24")
        or any(tok in nm for tok in ("scale", "weight", "logit", "out", "dst", "part", "bias", "res", "x_", "w_", "q_", "k_", "v_"))
        or "int8" in ct
        or "int16" in ct
        or "float" in ct
        or "half" in ct
    ):
        return False
    if any(
        tok in nm
        for tok in (
            "expert", "slot", "seq_len", "pos", "ctr", "count", "fault",
            "flag", "cancel", "eos", "mask", "index", "idx", "offset", "seed",
        )
    ):
        return True
    return ("int32_t" in ct or "uint32_t" in ct or "int*" in ct.replace(" ", ""))


def _non_gemm_grid(
    *,
    role_op: str,
    p_names_l: set[str],
    m_dim: int,
    n_dim: int,
    sk: int,
    th: int,
    sm_count: int,
    is_moe_slot_role: bool,
) -> tuple[int, int, int]:
    """Derive realistic launch grid dimensions for non-GEMM autotune roles."""
    if is_moe_slot_role:
        return max(1, (n_dim + 31) // 32), max(2, min(64, int(m_dim))), 1
    w_cta = max(1, th // 32)
    if role_op == "gemv":
        if "d_out_scales" in p_names_l:
            return max(1, (int(n_dim) + 127) // 128), 1, 1
        return max(1, (int(n_dim) + w_cta - 1) // w_cta), 1, 1
    if role_op == "attn_prefill":
        q_cta = w_cta * 4
        return max(1, (max(256, int(m_dim)) + q_cta - 1) // q_cta), 2, 1
    if role_op in ("attn_decode", "attn_verify"):
        if "n_idx_heads" in p_names_l:
            return max(1, min(16, int(m_dim))), 1, 1
        if "active_tok_ids" in p_names_l:
            return 8, max(1, min(16, int(m_dim))), 1
        gx = 2 if ("n_kv_heads" in p_names_l and role_op == "attn_verify") else 8
        gy = max(1, int(sk)) if ("n_splits" in p_names_l or "split_kv" in p_names_l) else 1
        gz = max(1, min(8, int(m_dim))) if ("batch" in p_names_l) else 1
        return gx, gy, gz
    if role_op == "sample" and "batch_size" in p_names_l:
        return max(1, min(4, int(m_dim))), 1, 1
    if role_op in ("norm_quant", "embed") or bool({"n_rows", "n_tokens"} & p_names_l):
        gx_n = max(1, min(32, int(m_dim))) if bool({"n_streams", "n_blocks", "table_slots"} & p_names_l) else max(1, int(m_dim))
        return gx_n, (2 if "n_kv_heads" in p_names_l else 1), 1
    if role_op == "lm_head_screen" or "vocab_size" in p_names_l:
        return max(1, (max(4096, int(n_dim)) + 63) // 64), 1, 1
    if role_op == "gdn_ssm":
        return max(1, (max(256, int(m_dim)) + 15) // 16), 1, 1
    if role_op == "moe_route" or "n_experts" in p_names_l:
        return 8, 1, 1
    return max(1, sm_count), 1, 1


def _reduce_grid(
    *,
    role_op: str,
    rp_names_l: set[str],
    s1_names_l: set[str],
    m_dim: int,
    n_dim: int,
    th: int,
    sm_count: int,
) -> tuple[int, int, int]:
    """Derive realistic Stage-2 `_reduce` launch grid dimensions matching the wrapper templates."""
    w_cta = max(1, th // 32)
    if "out_norm" in rp_names_l or "out_clip_scale" in rp_names_l:
        return 1, 1, 1
    if "steady_tiles" in rp_names_l or "n_ctas_s1" in rp_names_l:
        return max(1, sm_count), 1, 1
    if role_op == "attn_decode" or ("part_o" in rp_names_l and "n_q_heads" in rp_names_l and "head_dim" not in rp_names_l):
        rgy = max(1, min(16, int(m_dim))) if "n_tok" in s1_names_l else max(1, min(8, int(m_dim)))
        return 8, rgy, 1
    if role_op == "attn_verify" or ("n_q_heads" in rp_names_l and "n_tok" in rp_names_l):
        return max(1, (8 + w_cta - 1) // w_cta), max(1, min(16, int(m_dim))), 1
    if "c_f32" in rp_names_l:
        return max(1, ((max(1, int(m_dim) * int(n_dim)) + 3) // 4 + th - 1) // th), 1, 1
    if "d_out_q" in rp_names_l or "d_out_i8" in rp_names_l or "d_out_scales" in rp_names_l or "mix_scale" in rp_names_l:
        n_groups = max(1, (int(n_dim) + 127) // 128)
        return max(1, (n_groups + w_cta - 1) // w_cta), max(1, int(m_dim)), 1
    if "d_part" in rp_names_l and "d_c" in rp_names_l:
        return max(1, (max(1, int(m_dim) * int(n_dim)) + th - 1) // th), 1, 1
    return max(1, sm_count), 1, 1


def _append_dev_ptr_init(
    *,
    decls: list[str],
    args_init: list[str],
    frees: list[str],
    var_name: str,
    pnm: str,
    pct: str,
    elems: int,
    m_dim: int,
    n_dim: int,
    k_dim: int,
    seed: int,
) -> None:
    """Append C++/CUDA declarations, allocation, safe initialization, and free for one device pointer."""
    alloc_bytes = elems * 4
    decls.append(f"    CUdeviceptr {var_name} = 0;")
    args_init.append(f"    CK_CU(cuMemAlloc(&{var_name}, {alloc_bytes}ULL));")
    if "d_m_ptr" in pnm:
        args_init.append(
            f"    CK_RT(cudaMemset((void*){var_name}, 0, {alloc_bytes}ULL));\n"
            f"    {{ int32_t mv = {m_dim}; CK_RT(cudaMemcpy((void*){var_name}, &mv, 4, cudaMemcpyHostToDevice)); }}"
        )
    elif "slot_expert" in pnm:
        exp_cap = max(1, min(8, alloc_bytes // max(1, n_dim * k_dim)))
        args_init.append(
            f"    k_fill_mod_i32<<<(int)({elems}ULL / 256ULL + 1ULL), 256>>>((int32_t*){var_name}, {elems}ULL, {exp_cap});\n"
            f"    CK_RT(cudaGetLastError());"
        )
    elif pnm in ("a_i32", "b_i32"):
        args_init.append(
            f"    k_fill_mod_i32<<<(int)({elems}ULL / 256ULL + 1ULL), 256>>>((int32_t*){var_name}, {elems}ULL, 7);\n"
            f"    CK_RT(cudaGetLastError());"
        )
    elif "active_pages" in pnm:
        ap_val = max(8, (max(256, int(m_dim)) + 31) // 32)
        args_init.append(
            f"    CK_RT(cudaMemset((void*){var_name}, 0, {alloc_bytes}ULL));\n"
            f"    {{ int32_t ap[64]; for (int j = 0; j < 64; ++j) ap[j] = {ap_val}; "
            f"CK_RT(cudaMemcpy((void*){var_name}, ap, sizeof(ap), cudaMemcpyHostToDevice)); }}"
        )
    elif "tree_mask" in pnm:
        args_init.append(f"    CK_RT(cudaMemset((void*){var_name}, 0xFF, {alloc_bytes}ULL));")
    elif _is_index_or_ctrl_ptr(pnm, pct):
        args_init.append(f"    CK_RT(cudaMemset((void*){var_name}, 0, {alloc_bytes}ULL));")
    else:
        args_init.append(
            f"    k_fill_finite<<<(int)({elems}ULL / 256ULL + 1ULL), 256>>>((uint32_t*){var_name}, {elems}ULL, 0x{seed:08x}ULL);\n"
            f"    CK_RT(cudaGetLastError());"
        )
    frees.append(f"    cuMemFree({var_name});")


def _measure_role_variants_gpu(
    bdir: Path,
    *,
    anchor_sm: str,
    target_sm_num: int,
    variants: list[dict[str, Any]],
    c_abi_params: list[dict[str, Any]],
    schedule: list[list[str]],
    m_dim: int,
    n_dim: int,
    k_dim: int,
    sm_count: int,
    role_op: str = "",
    iters: int = 5,
    meta_out: dict[str, Any] | None = None,
    cubin_cache: dict[str, Path] | None = None,
    cubin_dir: Path | None = None,
    compile_stats: dict[str, int] | None = None,
) -> tuple[dict[str, list[float]] | None, str | None]:
    """Compile bundle variants to cubins in parallel and time mirrored `AB..F/F..BA` rounds serially on live GPU."""
    nvcc = shutil.which("nvcc")
    if not nvcc:
        return None, "nvcc_unavailable"
    dev = probe_live_cuda_device()
    if dev is None:
        return None, "no_live_gpu"
    host_sm = int(dev.get("sm_num") or 0)
    if host_sm < target_sm_num:
        return None, f"host_sm_{host_sm}_below_{target_sm_num}"
    if not c_abi_params:
        return None, "missing_c_abi_params"

    common_dir = bdir / "common"
    with tempfile.TemporaryDirectory(prefix="cg_autotune_gpu_") as td:
        tdir = Path(td)
        out_cubin_dir = Path(cubin_dir) if cubin_dir is not None else tdir
        out_cubin_dir.mkdir(parents=True, exist_ok=True)
        shared_cache = cubin_cache if cubin_cache is not None else {}
        cubins: dict[str, Path] = {}
        cubins_by_path: dict[str, Path] = {}
        src_texts_by_path: dict[str, str] = {}
        var_by_sym: dict[str, dict[str, Any]] = {}
        reduce_abi_by_sym: dict[str, tuple[str, list[dict[str, Any]]]] = {}
        to_compile: list[tuple[str, str, Path, Path, str]] = []
        seen_compile_keys: set[str] = set()
        for v in variants:
            sym = str(v["symbol"])
            rel_p = str(v["path"])
            src = bdir / rel_p
            if not src.is_file():
                return None, f"missing_source:{rel_p}"
            if rel_p not in src_texts_by_path:
                src_texts_by_path[rel_p] = src.read_text(encoding="utf-8")
            red_sym = str(v.get("two_stage_reduce_symbol") or "").strip()
            if red_sym:
                red_params = extract_global_c_abi(src_texts_by_path[rel_p], red_sym)
                if not red_params:
                    return None, f"missing_reduce_abi:{red_sym}"
                reduce_abi_by_sym[sym] = (red_sym, red_params)
            var_by_sym[sym] = v
            cache_key = f"{anchor_sm}::{rel_p}"
            if cache_key in shared_cache and shared_cache[cache_key].is_file():
                cubins_by_path[rel_p] = shared_cache[cache_key]
                if compile_stats is not None:
                    compile_stats["reused"] = int(compile_stats.get("reused") or 0) + 1
                continue
            if rel_p in cubins_by_path or cache_key in seen_compile_keys:
                continue
            prebuilt_cubin = src.with_suffix(".cubin")
            prebuilt_fatbin = src.with_suffix(".fatbin")
            if prebuilt_cubin.is_file() and prebuilt_cubin.stat().st_mtime_ns >= src.stat().st_mtime_ns:
                cubins_by_path[rel_p] = prebuilt_cubin
                shared_cache[cache_key] = prebuilt_cubin
                if compile_stats is not None:
                    compile_stats["reused"] = int(compile_stats.get("reused") or 0) + 1
            elif prebuilt_fatbin.is_file() and prebuilt_fatbin.stat().st_mtime_ns >= src.stat().st_mtime_ns:
                cubins_by_path[rel_p] = prebuilt_fatbin
                shared_cache[cache_key] = prebuilt_fatbin
                if compile_stats is not None:
                    compile_stats["reused"] = int(compile_stats.get("reused") or 0) + 1
            else:
                tag = hashlib.sha256(cache_key.encode("utf-8")).hexdigest()[:10]
                cubin = out_cubin_dir / f"u{tag}_{src.stem}.cubin"
                to_compile.append((cache_key, rel_p, src, cubin, sym))
                seen_compile_keys.add(cache_key)

        if to_compile:
            arch_flags = nvcc_arch_flags(anchor_sm)

            def _compile_one(item: tuple[str, str, Path, Path, str]) -> tuple[str, str, Path, str, int]:
                c_key, r_p, s_p, out_p, s_sym = item
                c_res = subprocess.run(
                    [nvcc, "-O3", "-std=c++20", *arch_flags, "-I", str(common_dir), "-cubin", str(s_p), "-o", str(out_p)],
                    capture_output=True, text=True, check=False, timeout=120,
                )
                return c_key, r_p, out_p, s_sym, c_res.returncode

            max_workers = max(1, min(len(to_compile), resolve_dynamic_cpu_budget(default_cap=4)))
            with ThreadPoolExecutor(max_workers=max_workers) as ex:
                results = list(ex.map(_compile_one, to_compile))
            for c_key, r_p, out_p, s_sym, rc in results:
                if rc != 0:
                    return None, f"cubin_compile_failed:{s_sym}"
                cubins_by_path[r_p] = out_p
                shared_cache[c_key] = out_p
                if compile_stats is not None:
                    compile_stats["compiled"] = int(compile_stats.get("compiled") or 0) + 1

        for v in variants:
            sym = str(v["symbol"])
            cubins[sym] = cubins_by_path[str(v["path"])]

        role_sk_default = max(1, max(int((v.get("tile") or {}).get("split_k") or 1) for v in variants))
        buf_elems = max(65536, m_dim * k_dim, n_dim * k_dim, m_dim * n_dim)
        part_elems = max(buf_elems, role_sk_default * m_dim * n_dim)
        buf_bytes = buf_elems * 4
        vram_bytes = int(dev.get("vram_bytes") or 0)
        ptr_count = sum(1 for p in c_abi_params if str(p.get("kind") or "") == "dev_ptr")
        s1_ptr_name_to_var: dict[str, str] = {}
        extra_red_ptrs: dict[str, tuple[str, str, str, int]] = {}
        est_alloc_bytes = 0
        for idx, p in enumerate(c_abi_params):
            if str(p.get("kind") or "") == "dev_ptr":
                pnm = str(p.get("name") or f"p{idx}").lower()
                is_part = pnm in ("d_part", "part_o", "part_o_f32")
                est_alloc_bytes += (part_elems if is_part else buf_elems) * 4
                s1_ptr_name_to_var[pnm] = f"dp{idx}"
        for _red_sym, rparams in reduce_abi_by_sym.values():
            for rp in rparams:
                if str(rp.get("kind") or "") == "dev_ptr":
                    rnm = str(rp.get("name") or "").lower()
                    if rnm not in s1_ptr_name_to_var and rnm not in extra_red_ptrs:
                        is_part = rnm in ("d_part", "part_o", "part_o_f32")
                        r_el = part_elems if is_part else buf_elems
                        extra_red_ptrs[rnm] = (f"r_dp_{len(extra_red_ptrs)}", rnm, str(rp.get("c_type") or ""), r_el)
                        est_alloc_bytes += r_el * 4
        if vram_bytes > 0 and ptr_count > 0 and (est_alloc_bytes or buf_bytes * ptr_count) > vram_bytes // 2:
            return None, "insufficient_vram_for_shape"

        decls: list[str] = []
        args_init: list[str] = []
        frees: list[str] = []
        kargs: list[str] = []
        check_buf_specs: list[str] = []
        split_param_updates: list[tuple[int, str]] = []
        for idx, p in enumerate(c_abi_params):
            pkind = str(p.get("kind") or "")
            pnm = str(p.get("name") or f"p{idx}").lower()
            pct = str(p.get("c_type") or "")
            if pkind == "dev_ptr":
                is_part = pnm in ("d_part", "part_o", "part_o_f32")
                p_elems = part_elems if is_part else buf_elems
                p_seed = 0x13579BDF + idx * 97
                _append_dev_ptr_init(
                    decls=decls,
                    args_init=args_init,
                    frees=frees,
                    var_name=f"dp{idx}",
                    pnm=pnm,
                    pct=pct,
                    elems=p_elems,
                    m_dim=m_dim,
                    n_dim=n_dim,
                    k_dim=k_dim,
                    seed=p_seed,
                )
                cb_spec = _check_buf_spec(f"dp{idx}", pnm, pct, p_elems, p_seed)
                if cb_spec is not None:
                    check_buf_specs.append(cb_spec)
                kargs.append(f"&dp{idx}")
            else:
                ctype, cval = _scalar_arg_expr(p, m_dim=m_dim, n_dim=n_dim, k_dim=k_dim, split_k=role_sk_default)
                decls.append(f"    {ctype} sc{idx} = {cval};")
                kargs.append(f"&sc{idx}")
                if pnm in ("n_splits", "split_k", "split_kv", "num_splits") or ("split" in pnm and "size" not in pnm):
                    split_param_updates.append((idx, ctype))

        all_ptr_vars: dict[str, str] = dict(s1_ptr_name_to_var)
        for e_idx, (r_var, rnm, rct, r_el) in enumerate(extra_red_ptrs.values()):
            r_seed = 0x2468ACE1 + e_idx * 131
            _append_dev_ptr_init(
                decls=decls,
                args_init=args_init,
                frees=frees,
                var_name=r_var,
                pnm=rnm,
                pct=rct,
                elems=r_el,
                m_dim=m_dim,
                n_dim=n_dim,
                k_dim=k_dim,
                seed=r_seed,
            )
            cb_spec = _check_buf_spec(r_var, rnm, rct, r_el, r_seed)
            if cb_spec is not None:
                check_buf_specs.append(cb_spec)
            all_ptr_vars[rnm] = r_var

        ordered_syms = list(cubins.keys())
        sym_to_idx = {s: i for i, s in enumerate(ordered_syms)}
        uniq_cubins = list(dict.fromkeys(str(cubins[s]) for s in ordered_syms))
        cubin_to_mod_idx = {p: i for i, p in enumerate(uniq_cubins)}
        mod_paths_s = ",\n".join(f'    "{p}"' for p in uniq_cubins)
        n_mods = len(uniq_cubins)
        var_specs = []
        rkparam_lines: list[str] = []
        rkparam_ptrs: list[str] = []
        p_names_l = {str(p.get("name") or "").lower() for p in c_abi_params}
        is_moe_slot_role = "slot_experts" in p_names_l or "n_slots" in p_names_l
        for vi, s in enumerate(ordered_syms):
            v = var_by_sym[s]
            tl = v.get("tile") or {}
            ln = v.get("launch") or {}
            bm = int(tl.get("bm") or 0)
            bn = int(tl.get("bn") or 0)
            sk = max(1, int(tl.get("split_k") or 1))
            th = max(32, int(ln.get("threads_per_cta") or 128))
            dyn = max(0, int(ln.get("dyn_smem_bytes") or 0))
            if bm > 0 and bn > 0:
                gx = (n_dim + bn - 1) // bn
                gy = (m_dim + bm - 1) // bm
                gz = sk
            else:
                gx, gy, gz = _non_gemm_grid(
                    role_op=role_op.lower(),
                    p_names_l=p_names_l,
                    m_dim=m_dim,
                    n_dim=n_dim,
                    sk=sk,
                    th=th,
                    sm_count=sm_count,
                    is_moe_slot_role=is_moe_slot_role,
                )
            mod_i = cubin_to_mod_idx[str(cubins[s])]
            red_info = reduce_abi_by_sym.get(s)
            if red_info is not None:
                red_sym, rparams = red_info
                rp_names_l = {str(rp.get("name") or "").lower() for rp in rparams}
                rgx, rgy, rgz = _reduce_grid(
                    role_op=role_op.lower(),
                    rp_names_l=rp_names_l,
                    s1_names_l=p_names_l,
                    m_dim=m_dim,
                    n_dim=n_dim,
                    th=th,
                    sm_count=sm_count,
                )
                r_kargs: list[str] = []
                for rj, rp in enumerate(rparams):
                    rkind = str(rp.get("kind") or "")
                    rnm = str(rp.get("name") or f"rp{rj}").lower()
                    if rkind == "dev_ptr":
                        r_kargs.append(f"&{all_ptr_vars[rnm]}")
                    else:
                        rctype, rcval = _scalar_arg_expr(rp, m_dim=m_dim, n_dim=n_dim, k_dim=k_dim, split_k=sk)
                        rsc_name = f"rsc_{vi}_{rj}"
                        decls.append(f"    {rctype} {rsc_name} = {rcval};")
                        r_kargs.append(f"&{rsc_name}")
                rkparam_lines.append(f"    void* rkp_v{vi}[] = {{ {', '.join(r_kargs)} }};")
                rkparam_ptrs.append(f"rkp_v{vi}")
                red_sym_lit = f'"{red_sym}"'
                rth, rdyn = th, 0
            else:
                red_sym_lit = "nullptr"
                rgx, rgy, rgz, rth, rdyn = 0, 0, 0, 0, 0
                rkparam_ptrs.append("nullptr")
            var_specs.append(
                f'    {{"{s}", {mod_i}, {gx}, {gy}, {gz}, {sk}, {th}, {dyn}, {red_sym_lit}, {rgx}, {rgy}, {rgz}, {rth}, {rdyn}}}'
            )
        rkparam_lines.append(f"    void** rkparams[{len(ordered_syms)}] = {{ {', '.join(rkparam_ptrs)} }};")
        sk_set_warmup = "\n".join(
            f"        sc{idx} = ({ct})specs[i].sk;" for idx, ct in split_param_updates
        )
        sk_set_bench = "\n".join(
            f"            sc{idx} = ({ct})specs[vi].sk;" for idx, ct in split_param_updates
        )

        sched_rows = [
            "    {" + ", ".join(str(sym_to_idx[s]) for s in rnd if s in sym_to_idx) + "}"
            for rnd in schedule
        ]
        n_rounds = len(sched_rows)
        n_vars = len(ordered_syms)
        var_specs_s = ",\n".join(var_specs)
        sched_rows_s = ",\n".join(sched_rows)
        decls_s = "\n".join(decls)
        args_init_s = "\n".join(args_init)
        frees_s = "\n".join(frees)
        kargs_s = ", ".join(kargs)
        reduce_kparams_s = "\n".join(rkparam_lines)
        runner_cu = tdir / "runner.cu"
        runner_exe = tdir / "runner"
        runner_tmpl = (resolve_template_dir("runtime", "cuda") / "autotune_runner.cu.tmpl").read_text(encoding="utf-8")
        runner_src = (
            runner_tmpl.replace("@@N_MODS@@", str(n_mods))
            .replace("@@MOD_PATHS@@", mod_paths_s)
            .replace("@@N_VARS@@", str(n_vars))
            .replace("@@VAR_SPECS@@", var_specs_s)
            .replace("@@DECLS@@", decls_s)
            .replace("@@ARGS_INIT@@", args_init_s)
            .replace("@@KARGS@@", kargs_s)
            .replace("@@REDUCE_KPARAMS@@", reduce_kparams_s)
            .replace("@@CHECK_BUFS@@", ", ".join(check_buf_specs))
            .replace("@@SK_SET_WARMUP@@", sk_set_warmup)
            .replace("@@N_ROUNDS@@", str(n_rounds))
            .replace("@@SCHED_ROWS@@", sched_rows_s)
            .replace("@@SK_SET_BENCH@@", sk_set_bench)
            .replace("@@ITERS@@", str(max(1, int(iters))))
            .replace("@@FREES@@", frees_s)
        )
        runner_cu.write_text(runner_src, encoding="utf-8")
        cc = subprocess.run(
            [nvcc, "-O3", "-std=c++20", *nvcc_arch_flags(anchor_sm), str(runner_cu), "-lcuda", "-o", str(runner_exe)],
            capture_output=True, text=True, check=False, timeout=120,
        )
        if cc.returncode != 0:
            return None, f"runner_compile_failed:{(cc.stderr or '').strip()[:200]}"
        ex = subprocess.run([str(runner_exe)], capture_output=True, text=True, check=False, timeout=120)
        if ex.returncode != 0:
            return None, f"runner_exec_failed:{(ex.stderr or ex.stdout or '').strip()[:200]}"
        lines = [ln.strip() for ln in (ex.stdout or "").splitlines() if ln.strip().startswith("{")]
        if not lines:
            return None, "runner_no_output"
        parsed = json.loads(lines[-1])
        if meta_out is not None:
            meta_out["l2_flush_enabled"] = bool(parsed.get("l2_flush_enabled", False))
            meta_out["l2_flush_bytes"] = int(parsed.get("l2_flush_bytes") or 0)
            meta_out["timed_two_stage"] = bool(parsed.get("timed_two_stage", False))
            meta_out["sanity_checked"] = bool(parsed.get("sanity_checked", False))
            meta_out["checked_buf_count"] = int(parsed.get("checked_buf_count") or 0)
            meta_out["non_finite_variants"] = [str(x) for x in (parsed.get("non_finite_variants") or [])]
        return dict(parsed.get("timings_ms") or {}), None


def _load_cache(cache_path: Path) -> dict[str, Any]:
    if not cache_path.is_file():
        return {"schema": "cg_autotune_cache_v1", "entries": {}}
    try:
        data = json.loads(cache_path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("entries"), dict):
            return data
    except (OSError, json.JSONDecodeError):
        pass
    return {"schema": "cg_autotune_cache_v1", "entries": {}}


def _save_cache_atomic(cache_path: Path, data: dict[str, Any]) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_path.parent / f".{cache_path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
    payload = json.dumps(data, indent=2, sort_keys=True) + "\n"
    try:
        tmp.write_text(payload, encoding="utf-8")
        tmp.replace(cache_path)
    except BaseException:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _merge_and_save_cache_locked(
    cache_path: Path,
    new_entries: dict[str, Any],
    stale_prefixes: list[tuple[str, str]],
) -> None:
    """Serialize multi-process autotune cache updates via flock + fresh reload + atomic rename."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    lock_id = f"cg-autotune-{hashlib.sha256(str(cache_path.resolve()).encode('utf-8')).hexdigest()[:16]}"
    with named_lock(lock_id, lock_dir=cache_path.parent):
        fresh = _load_cache(cache_path)
        fresh_entries = fresh.setdefault("entries", {})
        for role_prefix, cur_prefix in stale_prefixes:
            for old_k in [k for k in fresh_entries if k.startswith(role_prefix) and not k.startswith(cur_prefix)]:
                del fresh_entries[old_k]
        fresh_entries.update(new_entries)
        _save_cache_atomic(cache_path, fresh)


def autotune_bundle(
    bundle_dir: Path,
    *,
    rung: str | None = None,
    rounds: int = 2,
    m_dim: int = 128,
    n_dim: int = 4096,
    k_dim: int = 4096,
    sm_count: int | None = None,
    cache_path: Path | None = None,
    dry_run: bool = False,
    timings_ms: dict[str, list[float]] | None = None,
    regime_sweep: bool = False,
) -> dict[str, Any]:
    """Select and cache best orthogonal variant per role keyed by `table_sha256` with mirrored `AB..F/F..BA` rounds.

    Fails closed on tampered `common/cg_bundle_api.h` or `table_sha256`. Writes wildcard `*` only for
    single-variant or regime-uniform roles. When `regime_sweep=True`, sweeps `M in (1, 16, 64, 128, 512)`
    across all 5 canonical buckets for multi-regime roles while reusing compiled cubins.
    """
    bdir = Path(bundle_dir).resolve()
    man_path = bdir / "bundle_manifest.json"
    if not man_path.is_file():
        raise ValueError(f"Missing bundle manifest: `{man_path}`.")
    manifest = json.loads(man_path.read_text(encoding="utf-8"))

    # Fail closed on bundle API header drift if sealed by manifest
    common = manifest.get("common") or {}
    exp_api_sha = str(common.get("bundle_api_sha256") or "")
    api_h = bdir / "common" / "cg_bundle_api.h"
    if exp_api_sha:
        if not api_h.is_file():
            raise ValueError("BUNDLE_MISSING_FILE: missing `common/cg_bundle_api.h`.")
        got_api_sha = hashlib.sha256(api_h.read_bytes()).hexdigest()
        if got_api_sha != exp_api_sha:
            raise ValueError(
                f"BUNDLE_API_HASH_MISMATCH: `common/cg_bundle_api.h` sha {got_api_sha[:12]} != {exp_api_sha[:12]}."
            )

    target_rung = _select_target_rung(manifest, rung)
    rmeta = (manifest.get("rungs") or {}).get(target_rung)
    if not isinstance(rmeta, dict):
        raise ValueError(f"Missing rung metadata for `{target_rung}`.")
    rcap = RUNG_CAPABILITY_DAG.get(target_rung) or {}
    eff_sm_count = _resolve_sm_count(sm_count)
    eff_max_smem = int(rcap.get("max_smem_per_sm") or 100 * 1024)
    eff_max_warps = int(rcap.get("max_warps_per_sm") or 48)
    eff_isa_mask = isa_features_to_mask(list(rcap.get("supported_isa_features") or []))

    cpath = Path(cache_path).resolve() if cache_path else (bdir / "autotune_cache.json")
    cache = _load_cache(cpath)
    entries = cache["entries"]
    pending_entries: dict[str, Any] = {}
    stale_prefixes: list[tuple[str, str]] = []
    swept_m_values = list(REGIME_SWEEP_M_VALUES) if regime_sweep else [int(m_dim)]
    shape_key = f"M{int(m_dim)}_N{int(n_dim)}_K{int(k_dim)}_SM{eff_sm_count}"
    b_key = bucket_shape_key(int(m_dim), eff_sm_count)

    role_results: dict[str, Any] = {}
    cache_hits = 0
    cache_misses = 0
    clocks_locked: bool | None = None
    warnings: list[str] = []
    probed_clocks = False
    cubin_cache: dict[str, Path] = {}
    compile_stats = {"compiled": 0, "reused": 0}
    with tempfile.TemporaryDirectory(prefix="cg_autotune_cubins_") as cubin_td:
        cubin_dir = Path(cubin_td)
        for role, rtab in sorted((rmeta.get("role_tables") or {}).items()):
            variants = list(rtab.get("variants") or [])
            if not variants:
                raise ValueError(f"Empty variant list for `{target_rung}/{role}`.")
            calc_tsha = compute_table_sha256(variants)
            got_tsha = str(rtab.get("table_sha256") or "")
            if got_tsha != calc_tsha:
                raise ValueError(f"BUNDLE_TABLE_HASH_MISMATCH: `{target_rung}/{role}` table_sha256 mismatch.")

            deduped, dropped_clones = dedup_orthogonal_variants(variants, max_variants=6)
            allow_wildcard = _allows_wildcard_entry(deduped)
            role_m_values = swept_m_values if (regime_sweep and not allow_wildcard) else [int(m_dim)]
            wildcard_key = f"{target_rung}::{role}::{calc_tsha}::*"
            valid_syms = {str(v["symbol"]) for v in deduped}
            syms = [str(v["symbol"]) for v in deduped]
            schedule = build_mirrored_schedule(syms, rounds=rounds)
            if not dry_run:
                # Drop stale exact/bucket/wildcard entries for the same (rung, role) when table_sha256 changes.
                role_prefix = f"{target_rung}::{role}::"
                cur_prefix = f"{role_prefix}{calc_tsha}::"
                stale_prefixes.append((role_prefix, cur_prefix))
                for old_k in [
                    k for k in entries
                    if k.startswith(role_prefix) and not k.startswith(cur_prefix)
                ]:
                    del entries[old_k]

            swept_bucket_winners: dict[str, str] = {}
            chosen_rec: dict[str, Any] | None = None
            for cur_m in role_m_values:
                cur_shape_key = f"M{int(cur_m)}_N{int(n_dim)}_K{int(k_dim)}_SM{eff_sm_count}"
                cur_b_key = bucket_shape_key(int(cur_m), eff_sm_count)
                cache_key = f"{target_rung}::{role}::{calc_tsha}::{cur_shape_key}"
                bucket_key = f"{target_rung}::{role}::{calc_tsha}::{cur_b_key}"
                if not dry_run and timings_ms is None and cache_key in entries:
                    cached = entries[cache_key]
                    if str(cached.get("table_sha256")) == calc_tsha and str(cached.get("winner_symbol")) in valid_syms:
                        cache_hits += 1
                        rec = {**cached, "source": "cache_hit", "dropped_clones": dropped_clones}
                        swept_bucket_winners[cur_b_key] = str(cached["winner_symbol"])
                        if chosen_rec is None or int(cur_m) == int(m_dim):
                            chosen_rec = rec
                        continue

                cache_misses += 1
                winner_sym: str | None = None
                median_by_sym: dict[str, float] = {}
                source = "cold_fallback"
                gpu_skip_reason: str | None = None
                gpu_meta: dict[str, Any] = {}
                role_timings = timings_ms
                if not dry_run and len(deduped) > 1 and role_timings is None:
                    if not probed_clocks:
                        clocks_locked, clk_warn = _check_gpu_clocks_locked()
                        probed_clocks = True
                        if clk_warn:
                            warnings.append(clk_warn)
                    role_spec = (manifest.get("roles_spec") or {}).get(role) or {}
                    anchor_sm = str(rmeta.get("anchor_sm") or rcap.get("anchor_sm") or "sm_89")
                    target_sm_num = int(rcap.get("sm_num") or int(anchor_sm.replace("sm_", "").rstrip("a")))
                    role_timings, gpu_skip_reason = _measure_role_variants_gpu(
                        bdir,
                        anchor_sm=anchor_sm,
                        target_sm_num=target_sm_num,
                        variants=deduped,
                        c_abi_params=list(role_spec.get("c_abi_params") or []),
                        schedule=schedule,
                        m_dim=int(cur_m),
                        n_dim=int(n_dim),
                        k_dim=int(k_dim),
                        sm_count=eff_sm_count,
                        role_op=str(role_spec.get("op") or ""),
                        meta_out=gpu_meta,
                        cubin_cache=cubin_cache,
                        cubin_dir=cubin_dir,
                        compile_stats=compile_stats,
                    )

                non_finite_list = [str(x) for x in (gpu_meta.get("non_finite_variants") or [])]
                non_finite_set = set(non_finite_list)
                if not dry_run and len(deduped) > 1 and role_timings:
                    for r_order in schedule:
                        for sym in r_order:
                            samples = role_timings.get(sym)
                            if samples:
                                median_by_sym[sym] = float(statistics.median(float(x) for x in samples))
                    eligible_syms = sorted(s for s in median_by_sym if s not in non_finite_set)
                    if non_finite_set and not eligible_syms:
                        raise ValueError(
                            f"AUTOTUNE_ALL_VARIANTS_NON_FINITE: all variants for `{target_rung}/{role}` produced NaN/Inf: {sorted(non_finite_set)}."
                        )
                    if eligible_syms:
                        winner_sym = min(eligible_syms, key=lambda s: median_by_sym[s])
                        source = "mirrored_ab"

                if winner_sym is None:
                    cold_idx = select_cold_variant(
                        deduped,
                        m_dim=int(cur_m),
                        n_dim=int(n_dim),
                        k_dim=int(k_dim),
                        sm_count=eff_sm_count,
                        max_smem_per_sm=eff_max_smem,
                        max_warps_per_sm=eff_max_warps,
                        isa_mask=eff_isa_mask,
                    )
                    if cold_idx < 0:
                        raise ValueError(f"No hardware-feasible variant found for `{target_rung}/{role}`.")
                    winner_sym = str(deduped[cold_idx]["symbol"])
                    source = "cold_fallback"

                l2_flush_enabled = bool(gpu_meta.get("l2_flush_enabled", False)) if source == "mirrored_ab" else False
                timed_two_stage = bool(gpu_meta.get("timed_two_stage", False)) if source == "mirrored_ab" else False
                sanity_checked = bool(gpu_meta.get("sanity_checked", False)) if source == "mirrored_ab" else False
                checked_buf_count = int(gpu_meta.get("checked_buf_count") or 0) if source == "mirrored_ab" else 0
                rec = {
                    "rung": target_rung,
                    "role": role,
                    "table_sha256": calc_tsha,
                    "shape_key": cur_shape_key,
                    "winner_symbol": winner_sym,
                    "variant_count": len(deduped),
                    "dropped_clones": dropped_clones,
                    "schedule": schedule,
                    "median_ms": median_by_sym,
                    "source": source,
                    "l2_flush_enabled": l2_flush_enabled,
                    "timed_two_stage": timed_two_stage,
                    "sanity_checked": sanity_checked,
                    "checked_buf_count": checked_buf_count,
                    "non_finite_variants": non_finite_list,
                    "gpu_skip_reason": gpu_skip_reason,
                }
                swept_bucket_winners[cur_b_key] = winner_sym
                if chosen_rec is None or int(cur_m) == int(m_dim):
                    chosen_rec = rec
                if not dry_run:
                    clean_entry = {k: v for k, v in rec.items() if k != "dropped_clones"}
                    entries[cache_key] = clean_entry
                    pending_entries[cache_key] = clean_entry
                    b_entry = {**clean_entry, "shape_key": cur_b_key}
                    entries[bucket_key] = b_entry
                    pending_entries[bucket_key] = b_entry
                    if allow_wildcard and wildcard_key not in entries:
                        w_entry = {**clean_entry, "shape_key": "*"}
                        entries[wildcard_key] = w_entry
                        pending_entries[wildcard_key] = w_entry

            assert chosen_rec is not None
            if regime_sweep and not allow_wildcard:
                chosen_rec = {**chosen_rec, "swept_buckets": swept_bucket_winners}
            role_results[role] = chosen_rec

    if not dry_run:
        _merge_and_save_cache_locked(cpath, pending_entries, stale_prefixes)

    return {
        "kind": "bundle_autotune",
        "bundle_dir": str(bdir),
        "rung": target_rung,
        "shape_key": shape_key,
        "bucket_key": b_key,
        "regime_sweep": bool(regime_sweep),
        "swept_m_values": swept_m_values,
        "swept_buckets": [bucket_shape_key(m, eff_sm_count) for m in swept_m_values],
        "cubin_compiles": int(compile_stats["compiled"]),
        "cubin_reuses": int(compile_stats["reused"]),
        "rounds": max(1, int(rounds)),
        "cache_path": str(cpath),
        "cache_hits": cache_hits,
        "cache_misses": cache_misses,
        "clocks_locked": clocks_locked,
        "warnings": warnings,
        "role_count": len(role_results),
        "roles": role_results,
        "passed": True,
    }

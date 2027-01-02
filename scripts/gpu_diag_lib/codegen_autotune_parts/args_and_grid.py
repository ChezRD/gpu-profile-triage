"""Autotune scalar/pointer ABI argument synthesis and non-GEMM/reduce grid sizing."""
from __future__ import annotations

from typing import Any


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

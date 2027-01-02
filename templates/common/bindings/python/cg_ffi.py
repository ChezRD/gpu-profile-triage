"""Thin stdlib `ctypes` bindings over `libcg_runtime.so` (zero torch/cupy/numpy dependencies)."""
from __future__ import annotations

import ctypes
from pathlib import Path
from typing import Any, Self

try:
    from cg_codec_ffi import (  # noqa: F401
        CG_CODEC_ABI_VERSION,
        CgActDesc,
        CgCodecInfo,
        CgHessianView,
        CgLinearOpts,
        CgPlanBudget,
        CgRequantDesc,
        CgRequantEdgeInfo,
        CgRequantStats,
        CgRequantWorkspaceReq,
        CgTensorCodecChoice,
        CgTensorCodecCost,
        CgTensorSensitivity,
        CgWeightDesc,
        CgWeightLayoutBytes,
    )
except ImportError:
    CG_CODEC_ABI_VERSION = 1

    class CgWeightDesc(ctypes.Structure):
        _fields_ = [
            *(
                (n, ctypes.c_uint32)
                for n in ("struct_size", "abi_version", "codec_id", "layout_id", "basis_id", "scale_fmt")
            ),
            *(
                (n, ctypes.c_int32)
                for n in (
                    "n_rows", "k_cols", "group_size", "svd_rank", "keeper_cols",
                    "k_split", "bmf_rank", "p_l_dim", "p_r_dim", "cb_entries",
                )
            ),
            ("alpha_f32", ctypes.c_float),
            ("flags", ctypes.c_uint32),
            ("cb_vec_dim", ctypes.c_int32),
            ("_pad0", ctypes.c_uint32),
            *(
                (n, ctypes.c_uint64)
                for n in (
                    "data_ptr", "scales_ptr", "aux_ptr", "lut_ptr", "basis_ptr",
                    "svd_u_ptr", "svd_v_ptr", "svd_u_scales_ptr", "svd_v_scales_ptr",
                    "keeper_w_ptr", "keeper_idx_ptr", "keeper_scales_ptr", "perm_idx_ptr", "reserved_ptr",
                )
            ),
        ]


class CgLiveGpuProfile(ctypes.Structure):
    _fields_ = [
        ("sm_major", ctypes.c_int32),
        ("sm_minor", ctypes.c_int32),
        ("sm_count", ctypes.c_int32),
        ("l2_bytes", ctypes.c_int32),
        ("max_smem_per_sm", ctypes.c_int32),
        ("max_smem_optin", ctypes.c_int32),
        ("reserved_smem_per_cta", ctypes.c_int32),
        ("max_warps_per_sm", ctypes.c_int32),
        ("max_ctas_per_sm", ctypes.c_int32),
        ("fp32_to_int8_ratio_x10", ctypes.c_int32),
        ("isa_op_mask", ctypes.c_uint32),
        ("async_engine_count", ctypes.c_int32),
        ("has_live_tensor_cores", ctypes.c_int32),
        ("live_ratio_override_x10", ctypes.c_int32),
        ("reserved", ctypes.c_int32 * 2),
    ]


class CgModelGeom(ctypes.Structure):
    _fields_ = [
        ("hidden_size", ctypes.c_int32),
        ("intermediate_size", ctypes.c_int32),
        ("vocab_size", ctypes.c_int32),
        ("n_q_heads", ctypes.c_int32),
        ("n_kv_heads", ctypes.c_int32),
        ("head_dim", ctypes.c_int32),
        ("n_layers", ctypes.c_int32),
        ("page_tokens", ctypes.c_int32),
        ("max_pages_per_layer", ctypes.c_int32),
        ("num_experts", ctypes.c_int32),
        ("top_k", ctypes.c_int32),
        ("kv_page_bytes", ctypes.c_int32),
        ("resid_elem_bytes", ctypes.c_int32),
    ]


class CgBatchGeom(ctypes.Structure):
    _fields_ = [
        ("max_prefill_tokens", ctypes.c_int32),
        ("max_decode_batch", ctypes.c_int32),
        ("max_verify_tokens", ctypes.c_int32),
        ("max_seq_len", ctypes.c_int32),
        ("max_split_k", ctypes.c_int32),
        ("max_split_kv", ctypes.c_int32),
    ]


class CgBufferPlan(ctypes.Structure):
    _fields_ = [
        ("kv_pages_bytes_per_layer", ctypes.c_uint64),
        ("kv_b1_bytes_per_layer", ctypes.c_uint64),
        ("block_tables_bytes", ctypes.c_uint64),
        ("slot_mapping_bytes", ctypes.c_uint64),
        ("scratch_ping_bytes", ctypes.c_uint64),
        ("scratch_pong_bytes", ctypes.c_uint64),
        ("act_q_bytes", ctypes.c_uint64),
        ("act_scale_bytes", ctypes.c_uint64),
        ("splitk_part_bytes", ctypes.c_uint64),
        ("splitkv_part_bytes", ctypes.c_uint64),
        ("ring_bytes", ctypes.c_uint64),
        ("total_scratch_bytes", ctypes.c_uint64),
        ("alignment_bytes", ctypes.c_uint64),
        ("valid", ctypes.c_int32),
    ]


class CgLayerWeights(ctypes.Structure):
    _fields_ = [
        *(
            (nm, ctypes.c_uint64)
            for nm in (
                "norm_attn_gamma", "norm_attn_beta", "norm_ffn_gamma", "norm_ffn_beta",
                "qk_gamma_k", "qk_gamma_v", "k_mean",
                "w_s8_proj", "w_s8_scales",
            )
        ),
        ("w_qkv", CgWeightDesc),
        ("w_o", CgWeightDesc),
        ("w_ffn", CgWeightDesc),
        ("w_down", CgWeightDesc),
    ]


class CgKvView(ctypes.Structure):
    _fields_ = [
        ("kv_pages", ctypes.c_uint64),
        ("k_b1", ctypes.c_uint64),
        ("k_p0", ctypes.c_uint64),
        ("k_p1", ctypes.c_uint64),
        ("k_scales", ctypes.c_uint64),
        ("v_p0", ctypes.c_uint64),
        ("v_p1", ctypes.c_uint64),
        ("v_scales", ctypes.c_uint64),
        ("block_tables", ctypes.c_uint64),
        ("slot_mapping", ctypes.c_uint64),
        ("active_pages", ctypes.c_uint64),
        ("pos", ctypes.c_uint64),
        ("max_pages", ctypes.c_int32),
        ("page_tokens", ctypes.c_int32),
        ("rotary_dim", ctypes.c_int32),
        ("ring_sink", ctypes.c_int32),
        ("ring_win_mask", ctypes.c_int32),
        ("c_kv_i8", ctypes.c_uint64),
        ("c_kv_sc", ctypes.c_uint64),
        ("k_rope_i8", ctypes.c_uint64),
        ("k_rope_sc", ctypes.c_uint64),
        ("sinks_ptr", ctypes.c_uint64),
    ]


class CgLayerScratch(ctypes.Structure):
    _fields_ = [
        (nm, ctypes.c_uint64)
        for nm in (
            "ping_q", "ping_scales", "pong_q", "pong_scales",
            "act_q", "act_scale_f32", "act_sum_i32",
            "x_keep_u4", "x_keep_scale_f32",
            "o_in_q", "o_in_scale_f32",
            "down_in_q", "down_in_scale_f32",
            "k_in", "v_in", "k_scales_in", "v_scales_in",
            "q_q", "q_scales_ue8m7", "q_scales_f32", "k_scales_f32", "v_scales_f32",
            "tree_mask", "part_o", "part_m", "part_l",
            "part_i16", "part_sc", "part_q16", "part_lse_q16",
            "splitk_part", "splitk_part_scales", "d_out_f32", "resid_f32",
            "q_nope_i8", "q_nope_sc", "q_rope_i8", "q_rope_sc",
        )
    ]


class CgStepDesc(ctypes.Structure):
    _fields_ = [
        ("n_tokens", ctypes.c_int32),
        ("seq_len", ctypes.c_int32),
        ("prefix_len", ctypes.c_int32),
        ("hidden_size", ctypes.c_int32),
        ("intermediate_size", ctypes.c_int32),
        ("n_q_heads", ctypes.c_int32),
        ("n_kv_heads", ctypes.c_int32),
        ("head_dim", ctypes.c_int32),
        ("batch_size", ctypes.c_int32),
        ("split_kv", ctypes.c_int32),
        ("split_k", ctypes.c_int32),
        ("eps", ctypes.c_float),
        ("inv_sqrt_d", ctypes.c_float),
        ("mix_scale", ctypes.c_float),
        ("neg_two_log2_theta_over_d", ctypes.c_double),
        ("rad_seed", ctypes.c_uint32),
        ("pos_end", ctypes.c_int32),
        ("win_len", ctypes.c_int32),
        ("softcap", ctypes.c_float),
        ("tensor_scale", ctypes.c_float),
        ("d_m_ptr", ctypes.c_uint64),
        ("d_kv_pos", ctypes.c_uint64),
        ("kron_m", ctypes.c_int32),
        ("chain_ue8m7_bridge", ctypes.c_int32),
    ]


class CgL2WhileDesc(ctypes.Structure):
    _fields_ = [
        ("state_ptr", ctypes.c_uint64),
        ("ring_out_ptr", ctypes.c_uint64),
        ("d_m_ptr", ctypes.c_uint64),
        ("ring_cap", ctypes.c_int32),
    ]


class CgL2SublayerDesc(ctypes.Structure):
    _fields_ = [
        *((nm, ctypes.c_uint64) for nm in (
            "x_q", "x_scale", "x_scales",
            "w_gate_q", "w_gate_scale",
            "w_up_q", "w_up_scale",
            "mid_q", "mid_scales", "mid_scale_f32",
            "w_down_q", "w_down_scale",
            "res_io", "res_q_io", "res_scales_io",
            "gamma", "out_q", "out_scale", "out_scales",
        )),
        ("m_dim", ctypes.c_int32),
        ("hidden_dim", ctypes.c_int32),
        ("inter_dim", ctypes.c_int32),
        ("act_mode", ctypes.c_int32),
        ("eps", ctypes.c_float),
        ("reserved", ctypes.c_int32),
    ]


class CgMoeExecDesc(ctypes.Structure):
    _fields_ = [
        *((nm, ctypes.c_uint64) for nm in (
            "router_logits", "x_i8", "scale_a", "w_experts_i8", "w_scales",
            "out_ids", "out_weights", "out_slots",
        )),
        ("n_tokens", ctypes.c_int32),
        ("n_experts", ctypes.c_int32),
        ("top_k", ctypes.c_int32),
        ("n_dim", ctypes.c_int32),
        ("k_dim", ctypes.c_int32),
        ("reserved_pad", ctypes.c_int32),
        ("router_x_f32", ctypes.c_uint64),
        ("w_router", ctypes.c_uint64),
        ("router_done_ctr", ctypes.c_uint64),
    ]


class CgGdnExecDesc(ctypes.Structure):
    _fields_ = [
        *((nm, ctypes.c_uint64) for nm in (
            "x_in", "conv_state", "w_conv", "conv_out_q", "conv_out_scale",
            "q_in", "k_in", "v_in", "decay_alpha", "beta_in", "state_s", "out_y",
        )),
        ("n_rows", ctypes.c_int32),
        ("d_dim", ctypes.c_int32),
        ("k_conv", ctypes.c_int32),
        ("n_heads", ctypes.c_int32),
        ("head_dim", ctypes.c_int32),
        ("eps", ctypes.c_float),
        ("wy_inv_out", ctypes.c_uint64),
        ("wy_u_out", ctypes.c_uint64),
        ("rb_state_tmp", ctypes.c_uint64),
        ("n_chunks", ctypes.c_int32),
        ("dim_v", ctypes.c_int32),
        ("split_dv", ctypes.c_int32),
        ("commit_k", ctypes.c_int32),
    ]


class CgVisionExecDesc(ctypes.Structure):
    _fields_ = [
        *((nm, ctypes.c_uint64) for nm in (
            "src_pixels", "patch_weight", "patch_bias", "grid_thw",
            "cu_seqlens", "patch_tokens", "mrope_tokens", "out_merged",
        )),
        ("n_imgs", ctypes.c_int32),
        ("total_tokens", ctypes.c_int32),
        ("total_merged_tokens", ctypes.c_int32),
        ("c_in", ctypes.c_int32),
        ("p_t", ctypes.c_int32),
        ("p_h", ctypes.c_int32),
        ("p_w", ctypes.c_int32),
        ("d_out", ctypes.c_int32),
        ("n_heads", ctypes.c_int32),
        ("head_dim", ctypes.c_int32),
        ("mrope_t", ctypes.c_int32),
        ("mrope_h", ctypes.c_int32),
        ("mrope_w", ctypes.c_int32),
        ("merge_h", ctypes.c_int32),
        ("merge_w", ctypes.c_int32),
        ("neg_two_log2_theta_over_d", ctypes.c_double),
        *((nm, ctypes.c_uint64) for nm in (
            "ln_gamma", "ln_beta", "ln_out_q", "ln_out_scale",
            "fb_q_i8", "fb_k_i8", "fb_v_i8",
            "fb_q_scales", "fb_k_scales", "fb_v_scales", "fb_out_f32",
        )),
        ("n_kv_heads", ctypes.c_int32),
        ("max_seq_q", ctypes.c_int32),
        ("prefix_len", ctypes.c_int32),
        ("mask_cut", ctypes.c_int32),
        ("eps", ctypes.c_float),
        ("inv_sqrt_d", ctypes.c_float),
    ]


class CgFrontierExecDesc(ctypes.Structure):
    _fields_ = [
        *((nm, ctypes.c_uint64) for nm in (
            "token_ids", "engram_table", "engram_hash_coeffs", "h_state",
            "engram_wk", "engram_wv", "engram_conv_w", "engram_out_h", "engram_out_alpha",
            "q_idx_i8", "q_idx_sc", "idx_head_w", "k_idx_i8", "k_idx_sc", "idx_scores", "topk_idx",
            "q_i8", "q_sc", "k_i8", "k_sc", "v_i8", "v_sc",
            "attn_out", "gate_logits", "gated_out", "gated_scales",
            "kda_q", "kda_k", "kda_v", "kda_alpha_vec", "kda_beta", "kda_gate", "kda_state_s", "kda_out_y",
            "mhc_x_streams", "mhc_h_pre", "mhc_h_post", "mhc_h_res", "mhc_f_out", "mhc_x_in_out", "mhc_x_next_out",
            "attn_res_v_blocks", "attn_res_w_query", "attn_res_out_h", "attn_res_out_alpha",
            "router_logits", "router_bias", "moe_out_ids", "moe_out_weights", "moe_out_zero_weight",
            "mtp_h_prev", "mtp_emb_next", "mtp_gamma_h", "mtp_gamma_e", "mtp_out", "mtp_out_scales",
        )),
        ("n_tokens", ctypes.c_int32),
        ("d_dim", ctypes.c_int32),
        ("n_hash_heads", ctypes.c_int32),
        ("table_slots", ctypes.c_int32),
        ("ngram_n", ctypes.c_int32),
        ("n_idx_heads", ctypes.c_int32),
        ("seq_len", ctypes.c_int32),
        ("idx_dim", ctypes.c_int32),
        ("top_k_sel", ctypes.c_int32),
        ("n_q_heads", ctypes.c_int32),
        ("n_kv_heads", ctypes.c_int32),
        ("head_dim", ctypes.c_int32),
        ("head_shift", ctypes.c_int32),
        ("kda_heads", ctypes.c_int32),
        ("kda_dim", ctypes.c_int32),
        ("n_streams", ctypes.c_int32),
        ("sinkhorn_iters", ctypes.c_int32),
        ("n_blocks", ctypes.c_int32),
        ("n_total_experts", ctypes.c_int32),
        ("n_compute_experts", ctypes.c_int32),
        ("eps", ctypes.c_float),
        ("inv_sqrt_d", ctypes.c_float),
    ]


class CgDiffusionExecDesc(ctypes.Structure):
    _fields_ = [
        *((nm, ctypes.c_uint64) for nm in (
            "q_i8", "q_scales", "k_i8", "k_scales", "v_i8", "v_scales",
            "cu_seqlens", "attn_out", "logits", "token_ids", "out_conf", "out_unmasked_count",
        )),
        ("batch_size", ctypes.c_int32),
        ("block_len", ctypes.c_int32),
        ("vocab_size", ctypes.c_int32),
        ("mask_token_id", ctypes.c_int32),
        ("max_unmask_per_step", ctypes.c_int32),
        ("n_q_heads", ctypes.c_int32),
        ("n_kv_heads", ctypes.c_int32),
        ("head_dim", ctypes.c_int32),
        ("prefix_len", ctypes.c_int32),
        ("mask_cut", ctypes.c_int32),
        ("inv_sqrt_d", ctypes.c_float),
        ("conf_threshold", ctypes.c_float),
        ("temperature", ctypes.c_float),
        ("rng_seed", ctypes.c_uint64),
        ("step_idx", ctypes.c_uint32),
    ]


class CgTrainExecDesc(ctypes.Structure):
    _fields_ = [
        ("logits", ctypes.c_uint64),
        ("targets", ctypes.c_uint64),
        ("dlogits", ctypes.c_uint64),
        ("losses", ctypes.c_uint64),
        ("grad_buf", ctypes.c_uint64),
        ("part_sq", ctypes.c_uint64),
        ("part_max", ctypes.c_uint64),
        ("n_rows", ctypes.c_int32),
        ("vocab_size", ctypes.c_int32),
        ("n_grad_elems", ctypes.c_int32),
        ("n_grad_parts", ctypes.c_int32),
        ("inv_active_rows", ctypes.c_float),
        ("reserved_pad", ctypes.c_int32),
        *((nm, ctypes.c_uint64) for nm in (
            "fa_q", "fa_k", "fa_v", "fa_o", "fa_do", "fa_lse", "fa_dk", "fa_dv",
        )),
        ("fa_batch", ctypes.c_int32),
        ("fa_n_q_heads", ctypes.c_int32),
        ("fa_n_kv_heads", ctypes.c_int32),
        ("fa_seq_len", ctypes.c_int32),
        ("fa_head_dim", ctypes.c_int32),
        ("fa_sm_scale", ctypes.c_float),
        *((nm, ctypes.c_uint64) for nm in (
            "rn_dy", "rn_x", "rn_gamma", "rn_rstd", "rn_dx", "rn_dg_part",
        )),
        ("rn_n_rows", ctypes.c_int32),
        ("rn_dim", ctypes.c_int32),
        *((nm, ctypes.c_uint64) for nm in (
            "act_dy", "act_gate", "act_up", "act_dgate", "act_dup",
        )),
        ("act_n_elems", ctypes.c_int32),
        ("act_reserved", ctypes.c_int32),
        *((nm, ctypes.c_uint64) for nm in (
            "opt_w", "opt_m_q", "opt_m_sc", "opt_v_q", "opt_v_sc", "opt_g",
        )),
        ("opt_n_elems", ctypes.c_int32),
        ("opt_lr", ctypes.c_float),
        ("opt_wd", ctypes.c_float),
        ("opt_b1", ctypes.c_float),
        ("opt_b2", ctypes.c_float),
        ("opt_inv_bc1", ctypes.c_float),
        ("opt_inv_bc2", ctypes.c_float),
        ("opt_eps", ctypes.c_float),
        ("opt_clip_scale", ctypes.c_float),
        ("opt_sr_seed", ctypes.c_uint32),
    ]


class CgTokenStepDesc(ctypes.Structure):
    _fields_ = [
        *((nm, ctypes.c_uint64) for nm in (
            "layer_w", "kv", "sc", "step",
            "token_ids", "table_bytes", "embed_y_out", "embed_y_scales",
            "lm_w_q_u4", "lm_w_scales_f16", "lm_w_row_bound",
            "lm_x_q_u4", "lm_x_scales", "lm_seed_best_ptr",
            "lm_out_cta_val", "lm_out_cta_idx",
            "logits", "hist_token_ids", "token_counts",
            "rectifier_script_mask", "rectifier_hesit_mask",
            "out_token_ids", "rng_seed", "step_offset",
        )),
        ("n_tokens", ctypes.c_int32),
        ("n_batch", ctypes.c_int32),
        ("vocab_size", ctypes.c_int32),
        ("d_dim", ctypes.c_int32),
        ("row_bytes", ctypes.c_int32),
        ("embed_fmt", ctypes.c_int32),
        ("lm_k_dim", ctypes.c_int32),
        ("lm_grid_x", ctypes.c_int32),
        ("lm_x_norm", ctypes.c_float),
        ("hist_len", ctypes.c_int32),
        ("inv_temp", ctypes.c_float),
        ("rep_penalty", ctypes.c_float),
        ("freq_penalty", ctypes.c_float),
        ("pres_penalty", ctypes.c_float),
        ("top_k", ctypes.c_int32),
        ("top_p", ctypes.c_float),
        ("min_p", ctypes.c_float),
        ("rectifier_pen", ctypes.c_float),
        ("repeat_triggered", ctypes.c_int32),
        ("reserved", ctypes.c_int32),
    ]


class CgSpecExecDesc(ctypes.Structure):
    _fields_ = [
        *((nm, ctypes.c_uint64) for nm in (
            "layer_w", "kv", "sc", "step",
            "q_sign", "q_i8", "k_b1", "k_hi4", "out_page_ids", "out_n_selected",
            "draft_token_ids", "target_token_ids", "draft_probs", "target_probs",
            "draft_dist", "target_dist", "out_token_ids",
            "d_m_ptr", "d_kv_pos", "d_gdn_rollback", "d_gdn_rollback_steps",
            "d_update_coarse_kv", "d_fault_code", "d_indexer_rollback_pos",
            "d_indexer_do_rollback", "d_eos_seen", "d_b_in", "d_tree_m",
            "d_n_accepted", "d_n_emitted", "rng_seed", "step_offset",
        )),
        ("n_kv_heads", ctypes.c_int32),
        ("n_pages", ctypes.c_int32),
        ("page_tokens", ctypes.c_int32),
        ("head_dim", ctypes.c_int32),
        ("top_k_pages", ctypes.c_int32),
        ("n_sink_pages", ctypes.c_int32),
        ("n_recent_pages", ctypes.c_int32),
        ("m_verify", ctypes.c_int32),
        ("vocab_size", ctypes.c_int32),
        ("eos_token_id", ctypes.c_int32),
        ("swa_win", ctypes.c_int32),
        ("swa_cap", ctypes.c_int32),
    ]


class CgAutonomousRingDesc(ctypes.Structure):
    _fields_ = [
        *((nm, ctypes.c_uint64) for nm in (
            "hdr", "cmd_ring", "resp_ring", "telem_ring",
            "d_out_cmd", "d_kv_xfer_out", "d_m_ptr", "d_cancel_seq_out",
            "d_fault_out", "d_cmd_status_out", "d_exec_flag",
            "d_out_token", "d_metric_a", "d_metric_b",
            "d_expert_ids", "d_expert_loads",
            "ring_desc", "vram_mailbox", "x_i8", "w_ring_i8",
            "slot_experts", "slot_to_ring", "task_resident",
            "cache_states", "cache_last_step",
            "scale_a", "w_scales", "route_weights", "out_slots",
            "d_group_tiles", "d_task_to_pos", "d_n_groups",
            "d_lru_victim", "d_prefetch_ok",
            "kv_dev_base_ptr", "kv_host_base_ptr", "last_step_ns",
            "seq_id", "expected_seq",
        )),
        ("max_active_m", ctypes.c_int32),
        ("watchdog_us", ctypes.c_uint32),
        ("active_m", ctypes.c_int32),
        ("layer_id", ctypes.c_int32),
        ("top_k", ctypes.c_int32),
        ("status_in", ctypes.c_int32),
        ("accept_len", ctypes.c_int32),
        ("n_slots", ctypes.c_int32),
        ("n_dim", ctypes.c_int32),
        ("k_dim", ctypes.c_int32),
        ("n_cache_slots", ctypes.c_int32),
        ("num_anchor_slots", ctypes.c_int32),
        ("poll_iters", ctypes.c_uint32),
        ("ring_depth", ctypes.c_int32),
    ]


class CgRuntime:
    """Context manager wrapping an opaque `CgRuntimeCtx*` from `libcg_runtime.so`."""

    def __init__(self, lib_path: Path | str, bundle_dir: Path | str, device_id: int = 0, cache_path: str | None = None) -> None:
        self._lib = ctypes.CDLL(str(lib_path))
        self._bind_signatures()
        self._ctx = ctypes.c_void_p()
        c_cache = cache_path.encode("utf-8") if cache_path else None
        rc = self._lib.cg_runtime_open(device_id, str(bundle_dir).encode("utf-8"), c_cache, ctypes.byref(self._ctx))
        if rc != 0 or not self._ctx:
            raise RuntimeError(f"cg_runtime_open failed rc={rc} for bundle={bundle_dir} device={device_id}")

    def _bind_signatures(self) -> None:
        lib = self._lib
        lib.cg_runtime_open.argtypes = [ctypes.c_int32, ctypes.c_char_p, ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p)]
        lib.cg_runtime_open.restype = ctypes.c_int32
        lib.cg_runtime_close.argtypes = [ctypes.c_void_p]
        lib.cg_runtime_close.restype = None
        lib.cg_runtime_active_rung.argtypes = [ctypes.c_void_p]
        lib.cg_runtime_active_rung.restype = ctypes.c_char_p
        lib.cg_runtime_get_profile.argtypes = [ctypes.c_void_p, ctypes.POINTER(CgLiveGpuProfile)]
        lib.cg_runtime_get_profile.restype = ctypes.c_int32
        lib.cg_runtime_has_role.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        lib.cg_runtime_has_role.restype = ctypes.c_int32
        lib.cg_runtime_role_owns_symbol.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p]
        lib.cg_runtime_role_owns_symbol.restype = ctypes.c_int32
        lib.cg_runtime_symbol_launch_info.argtypes = [
            ctypes.c_void_p, ctypes.c_char_p,
            ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ]
        lib.cg_runtime_symbol_launch_info.restype = ctypes.c_int32
        lib.cg_runtime_variant_tile.argtypes = [
            ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p,
            ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ]
        lib.cg_runtime_variant_tile.restype = ctypes.c_int32
        lib.cg_runtime_select_variant.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.POINTER(ctypes.c_char_p)]
        lib.cg_runtime_select_variant.restype = ctypes.c_int32
        lib.cg_runtime_launch_role.argtypes = [
            ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p),
        ]
        lib.cg_runtime_launch_role.restype = ctypes.c_int32
        lib.cg_runtime_alloc.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.POINTER(ctypes.c_uint64)]
        lib.cg_runtime_alloc.restype = ctypes.c_int32
        lib.cg_runtime_free.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
        lib.cg_runtime_free.restype = ctypes.c_int32
        lib.cg_runtime_memcpy_h2d.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_uint64]
        lib.cg_runtime_memcpy_h2d.restype = ctypes.c_int32
        lib.cg_runtime_memcpy_d2h.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64]
        lib.cg_runtime_memcpy_d2h.restype = ctypes.c_int32
        lib.cg_runtime_memset_zero.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64]
        lib.cg_runtime_memset_zero.restype = ctypes.c_int32
        lib.cg_runtime_stream_create.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
        lib.cg_runtime_stream_create.restype = ctypes.c_int32
        lib.cg_runtime_stream_destroy.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        lib.cg_runtime_stream_destroy.restype = ctypes.c_int32
        lib.cg_runtime_memcpy_h2d_async.argtypes = [
            ctypes.c_void_p, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_void_p,
        ]
        lib.cg_runtime_memcpy_h2d_async.restype = ctypes.c_int32
        lib.cg_runtime_memcpy_d2h_async.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_void_p,
        ]
        lib.cg_runtime_memcpy_d2h_async.restype = ctypes.c_int32
        lib.cg_runtime_memset_zero_async.argtypes = [
            ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_void_p,
        ]
        lib.cg_runtime_memset_zero_async.restype = ctypes.c_int32
        lib.cg_runtime_stream_sync.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        lib.cg_runtime_stream_sync.restype = ctypes.c_int32
        lib.cg_runtime_graph_begin_capture.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        lib.cg_runtime_graph_begin_capture.restype = ctypes.c_int32
        lib.cg_runtime_graph_end_capture.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p),
        ]
        lib.cg_runtime_graph_end_capture.restype = ctypes.c_int32
        lib.cg_runtime_graph_end_capture_raw.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p),
        ]
        lib.cg_runtime_graph_end_capture_raw.restype = ctypes.c_int32
        lib.cg_runtime_graph_raw_destroy.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        lib.cg_runtime_graph_raw_destroy.restype = ctypes.c_int32
        lib.cg_runtime_graph_instantiate.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p),
        ]
        lib.cg_runtime_graph_instantiate.restype = ctypes.c_int32
        lib.cg_runtime_graph_update_from_capture.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32),
        ]
        lib.cg_runtime_graph_update_from_capture.restype = ctypes.c_int32
        lib.cg_runtime_graph_launch.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        lib.cg_runtime_graph_launch.restype = ctypes.c_int32
        lib.cg_runtime_graph_destroy.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        lib.cg_runtime_graph_destroy.restype = ctypes.c_int32
        lib.cg_runtime_supports_graph_conditionals.argtypes = [ctypes.c_void_p]
        lib.cg_runtime_supports_graph_conditionals.restype = ctypes.c_int32
        lib.cg_runtime_graph_while_build.argtypes = [
            ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_char_p, ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_int32, ctypes.c_uint32, ctypes.POINTER(ctypes.c_void_p),
        ]
        lib.cg_runtime_graph_while_build.restype = ctypes.c_int32
        lib.cg_runtime_graph_while_build_subgraph.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_char_p, ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_int32, ctypes.c_uint32, ctypes.POINTER(ctypes.c_void_p),
        ]
        lib.cg_runtime_graph_while_build_subgraph.restype = ctypes.c_int32
        lib.cg_exec_l2_while_build_graph.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(CgL2WhileDesc), ctypes.POINTER(ctypes.c_void_p),
        ]
        lib.cg_exec_l2_while_build_graph.restype = ctypes.c_int32
        lib.cg_exec_l2_while_step.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(CgL2WhileDesc), ctypes.c_void_p,
        ]
        lib.cg_exec_l2_while_step.restype = ctypes.c_int32
        lib.cg_exec_l2_sublayer_ffn.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(CgL2SublayerDesc), ctypes.c_void_p,
        ]
        lib.cg_exec_l2_sublayer_ffn.restype = ctypes.c_int32
        for fn, d_cls in (
            ("cg_exec_layer_moe", CgMoeExecDesc),
            ("cg_exec_layer_gdn", CgGdnExecDesc),
            ("cg_exec_vision_block", CgVisionExecDesc),
            ("cg_exec_frontier_layer", CgFrontierExecDesc),
            ("cg_exec_diffusion_block_step", CgDiffusionExecDesc),
        ):
            c_fn = getattr(lib, fn)
            c_fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(d_cls), ctypes.c_void_p]
            c_fn.restype = ctypes.c_int32
        for fn in (
            "cg_exec_autonomous_ring_poll",
            "cg_exec_autonomous_ring_commit",
            "cg_exec_autonomous_ring_moe_stream",
            "cg_exec_autonomous_ring_step",
        ):
            c_fn = getattr(lib, fn)
            c_fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(CgAutonomousRingDesc), ctypes.c_void_p]
            c_fn.restype = ctypes.c_int32
        for fn, d_cls in (
            ("cg_exec_autonomous_ring_while_build_graph", CgAutonomousRingDesc),
            ("cg_exec_diffusion_while_build_graph", CgDiffusionExecDesc),
            ("cg_exec_spec_step_while_build_graph", CgSpecExecDesc),
        ):
            c_fn = getattr(lib, fn)
            c_fn.argtypes = [
                ctypes.c_void_p, ctypes.POINTER(d_cls),
                ctypes.POINTER(CgL2WhileDesc), ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_void_p),
            ]
            c_fn.restype = ctypes.c_int32
        lib.cg_plan_layer_buffers.argtypes = [ctypes.POINTER(CgModelGeom), ctypes.POINTER(CgBatchGeom), ctypes.POINTER(CgBufferPlan)]
        lib.cg_plan_layer_buffers.restype = ctypes.c_int32
        for fn in ("cg_exec_layer_prefill", "cg_exec_layer_decode", "cg_exec_layer_verify"):
            c_fn = getattr(lib, fn)
            c_fn.argtypes = [
                ctypes.c_void_p, ctypes.POINTER(CgLayerWeights), ctypes.POINTER(CgKvView),
                ctypes.POINTER(CgLayerScratch), ctypes.POINTER(CgStepDesc), ctypes.c_void_p,
            ]
            c_fn.restype = ctypes.c_int32
        lib.cg_exec_layer_decode_capture_graph.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(CgLayerWeights), ctypes.POINTER(CgKvView),
            ctypes.POINTER(CgLayerScratch), ctypes.POINTER(CgStepDesc), ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
        ]
        lib.cg_exec_layer_decode_capture_graph.restype = ctypes.c_int32
        for fn in (
            "cg_exec_layer_decode_update_graph",
            "cg_exec_layer_prefill_update_graph",
            "cg_exec_layer_verify_update_graph",
        ):
            c_fn = getattr(lib, fn)
            c_fn.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p,
                ctypes.POINTER(CgLayerWeights), ctypes.POINTER(CgKvView),
                ctypes.POINTER(CgLayerScratch), ctypes.POINTER(CgStepDesc),
                ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32),
            ]
            c_fn.restype = ctypes.c_int32
        lib.cg_exec_layer_decode_while_build_graph.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(CgLayerWeights), ctypes.POINTER(CgKvView),
            ctypes.POINTER(CgLayerScratch), ctypes.POINTER(CgStepDesc),
            ctypes.POINTER(CgL2WhileDesc), ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
        ]
        lib.cg_exec_layer_decode_while_build_graph.restype = ctypes.c_int32
        for fn in ("cg_exec_layer_prefill_capture_graph", "cg_exec_layer_verify_capture_graph"):
            c_fn = getattr(lib, fn)
            c_fn.argtypes = [
                ctypes.c_void_p, ctypes.POINTER(CgLayerWeights), ctypes.POINTER(CgKvView),
                ctypes.POINTER(CgLayerScratch), ctypes.POINTER(CgStepDesc),
                ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p),
            ]
            c_fn.restype = ctypes.c_int32
        for fn in (
            "cg_exec_layer_moe_capture_graph",
            "cg_exec_layer_gdn_capture_graph",
            "cg_exec_vision_block_capture_graph",
            "cg_exec_train_step_capture_graph",
            "cg_exec_frontier_layer_capture_graph",
            "cg_exec_diffusion_block_step_capture_graph",
            "cg_exec_l2_sublayer_ffn_capture_graph",
            "cg_exec_token_step_capture_graph",
            "cg_exec_spec_step_capture_graph",
            "cg_exec_autonomous_ring_poll_capture_graph",
            "cg_exec_autonomous_ring_commit_capture_graph",
            "cg_exec_autonomous_ring_moe_stream_capture_graph",
            "cg_exec_autonomous_ring_step_capture_graph",
        ):
            c_fn = getattr(lib, fn)
            c_fn.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p),
            ]
            c_fn.restype = ctypes.c_int32
        for fn in (
            "cg_exec_layer_moe_update_graph",
            "cg_exec_layer_gdn_update_graph",
            "cg_exec_vision_block_update_graph",
            "cg_exec_train_step_update_graph",
            "cg_exec_frontier_layer_update_graph",
            "cg_exec_diffusion_block_step_update_graph",
            "cg_exec_l2_sublayer_ffn_update_graph",
            "cg_exec_token_step_update_graph",
            "cg_exec_spec_step_update_graph",
            "cg_exec_autonomous_ring_poll_update_graph",
            "cg_exec_autonomous_ring_commit_update_graph",
            "cg_exec_autonomous_ring_moe_stream_update_graph",
            "cg_exec_autonomous_ring_step_update_graph",
        ):
            c_fn = getattr(lib, fn)
            c_fn.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32),
            ]
            c_fn.restype = ctypes.c_int32
        lib.cg_exec_spec_step.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(CgSpecExecDesc), ctypes.c_void_p,
        ]
        lib.cg_exec_spec_step.restype = ctypes.c_int32
        lib.cg_exec_train_step.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(CgTrainExecDesc), ctypes.c_void_p,
        ]
        lib.cg_exec_train_step.restype = ctypes.c_int32
        lib.cg_exec_token_step.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(CgTokenStepDesc), ctypes.c_void_p,
        ]
        lib.cg_exec_token_step.restype = ctypes.c_int32
        lib.cg_exec_token_step_while_build_graph.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(CgTokenStepDesc),
            ctypes.POINTER(CgL2WhileDesc), ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
        ]
        lib.cg_exec_token_step_while_build_graph.restype = ctypes.c_int32
        _vp, _cp, _u32, _u64, _i32 = (
            ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint32, ctypes.c_uint64, ctypes.c_int32,
        )
        if hasattr(lib, "cg_last_error_str"):
            lib.cg_last_error_str.argtypes, lib.cg_last_error_str.restype = [_vp], _cp
        if hasattr(lib, "cg_requant_plan_mixed_bpw"):
            lib.cg_requant_plan_mixed_bpw.argtypes = [_vp, _i32, _vp, _i32, _vp, ctypes.POINTER(_u32), _i32, _vp]
            lib.cg_requant_plan_mixed_bpw.restype = _i32
        for fn, args, res in (
            ("cg_codec_from_name", [_cp], _u32),
            ("cg_codec_to_name", [_u32], _cp),
            ("cg_codec_query", [_u32, _vp], _i32),
            ("cg_weight_layout_bytes", [_vp, _vp], _i32),
            ("cg_linear_exec", [_vp, _vp, _vp, _vp, _vp, _u64, _u64, _vp, _vp], _i32),
            ("cg_moe_linear_exec", [_vp, _vp, _vp, _i32, _u64, _u64, _i32, _vp, _u64, _u64, _vp, _vp], _i32),
            ("cg_linear_exec_host", [_vp, _vp, _vp, _vp, _vp], _i32),
            ("cg_cpu_active_isa_name", [], _cp),
            ("cg_requant_classify", [_u32, _u32, _u32, _u32, _u32, _u32, _i32, _vp], _i32),
            ("cg_requant_workspace_bytes", [_vp, _vp, _vp], _i32),
            ("cg_requant_stats_slab", [_vp, _vp, _vp, _i32, _i32, _u64, _u64, _vp], _i32),
            ("cg_requant_finalize_stats", [_vp, _vp, _u64, _u64, _vp, _vp], _i32),
            ("cg_requant_slab", [_vp, _vp, _vp, _vp, _vp, _i32, _i32, _u64, _u64, _vp, _vp], _i32),
        ):
            if hasattr(lib, fn):
                c_fn = getattr(lib, fn)
                c_fn.argtypes, c_fn.restype = args, res

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def close(self) -> None:
        if self._ctx:
            self._lib.cg_runtime_close(self._ctx)
            self._ctx = ctypes.c_void_p()

    @property
    def active_rung(self) -> str:
        raw = self._lib.cg_runtime_active_rung(self._ctx)
        return raw.decode("utf-8") if raw else ""

    def last_error_str(self) -> str:
        if not hasattr(self._lib, "cg_last_error_str"):
            return ""
        raw = self._lib.cg_last_error_str(self._ctx)
        return raw.decode("utf-8") if raw else ""

    def profile(self) -> CgLiveGpuProfile:
        prof = CgLiveGpuProfile()
        if self._lib.cg_runtime_get_profile(self._ctx, ctypes.byref(prof)) != 0:
            raise RuntimeError("cg_runtime_get_profile failed")
        return prof

    def select_variant(self, role: str, m_dim: int, n_dim: int, k_dim: int) -> str:
        sym = ctypes.c_char_p()
        rc = self._lib.cg_runtime_select_variant(self._ctx, role.encode("utf-8"), m_dim, n_dim, k_dim, ctypes.byref(sym))
        if rc < 0 or not sym.value:
            raise RuntimeError(f"cg_runtime_select_variant({role}) failed rc={rc}")
        return sym.value.decode("utf-8")

    def symbol_threads(self, symbol: str) -> int:
        th = ctypes.c_int32(0)
        rc = self._lib.cg_runtime_symbol_launch_info(self._ctx, symbol.encode("utf-8"), ctypes.byref(th), None, None, None)
        if rc != 0 or th.value <= 0:
            raise RuntimeError(f"cg_runtime_symbol_launch_info({symbol}) failed rc={rc}")
        return int(th.value)

    @staticmethod
    def _as_void_p(handle: int | ctypes.c_void_p | None) -> ctypes.c_void_p:
        if handle is None:
            return ctypes.c_void_p()
        return handle if isinstance(handle, ctypes.c_void_p) else ctypes.c_void_p(handle)

    def has_role(self, role: str) -> bool:
        return self._lib.cg_runtime_has_role(self._ctx, role.encode("utf-8")) == 1

    def supports_graph_conditionals(self) -> bool:
        return self._lib.cg_runtime_supports_graph_conditionals(self._ctx) == 1

    def launch_role(
        self, role: str, symbol: str,
        gx: int, gy: int, gz: int,
        args: list[Any], dyn_smem: int = 0,
        stream: int | ctypes.c_void_p | None = None,
    ) -> None:
        arr_t = ctypes.c_void_p * max(1, len(args))
        kparams = arr_t()
        for i, val in enumerate(args):
            kparams[i] = ctypes.cast(ctypes.pointer(val), ctypes.c_void_p)
        rc = self._lib.cg_runtime_launch_role(
            self._ctx, role.encode("utf-8"), symbol.encode("utf-8"),
            gx, gy, gz, dyn_smem, self._as_void_p(stream), kparams if args else None,
        )
        if rc != 0:
            raise RuntimeError(f"cg_runtime_launch_role({role}/{symbol}) failed rc={rc}")

    def plan_buffers(self, model: CgModelGeom, batch: CgBatchGeom) -> CgBufferPlan:
        plan = CgBufferPlan()
        if self._lib.cg_plan_layer_buffers(ctypes.byref(model), ctypes.byref(batch), ctypes.byref(plan)) != 0 or not plan.valid:
            raise RuntimeError("cg_plan_layer_buffers failed")
        return plan

    def alloc(self, nbytes: int) -> int:
        ptr = ctypes.c_uint64(0)
        rc = self._lib.cg_runtime_alloc(self._ctx, nbytes, ctypes.byref(ptr))
        if rc != 0:
            raise RuntimeError(f"cg_runtime_alloc({nbytes}) failed rc={rc}")
        return int(ptr.value)

    def free(self, ptr: int) -> None:
        if ptr:
            self._lib.cg_runtime_free(self._ctx, ptr)

    def memset_zero(self, ptr: int, nbytes: int) -> None:
        rc = self._lib.cg_runtime_memset_zero(self._ctx, ptr, nbytes)
        if rc != 0:
            raise RuntimeError(f"cg_runtime_memset_zero failed rc={rc}")

    def h2d(self, dst: int, data: bytes) -> None:
        buf = ctypes.create_string_buffer(data, len(data))
        rc = self._lib.cg_runtime_memcpy_h2d(self._ctx, dst, buf, len(data))
        if rc != 0:
            raise RuntimeError(f"cg_runtime_memcpy_h2d failed rc={rc}")

    def d2h(self, src: int, nbytes: int) -> bytes:
        buf = ctypes.create_string_buffer(nbytes)
        rc = self._lib.cg_runtime_memcpy_d2h(self._ctx, buf, src, nbytes)
        if rc != 0:
            raise RuntimeError(f"cg_runtime_memcpy_d2h failed rc={rc}")
        return buf.raw

    def stream_create(self) -> int:
        stream = ctypes.c_void_p()
        rc = self._lib.cg_runtime_stream_create(self._ctx, ctypes.byref(stream))
        if rc != 0 or not stream.value:
            raise RuntimeError(f"cg_runtime_stream_create failed rc={rc}")
        return int(stream.value)

    def stream_destroy(self, stream: int | ctypes.c_void_p | None) -> None:
        if stream:
            rc = self._lib.cg_runtime_stream_destroy(self._ctx, self._as_void_p(stream))
            if rc != 0:
                raise RuntimeError(f"cg_runtime_stream_destroy failed rc={rc}")

    def h2d_async(
        self, dst: int, src_buf: Any, nbytes: int, stream: int | ctypes.c_void_p | None,
    ) -> None:
        rc = self._lib.cg_runtime_memcpy_h2d_async(
            self._ctx, dst, src_buf, nbytes, self._as_void_p(stream),
        )
        if rc != 0:
            raise RuntimeError(f"cg_runtime_memcpy_h2d_async failed rc={rc}")

    def d2h_async(
        self, src: int, dst_buf: Any, nbytes: int, stream: int | ctypes.c_void_p | None,
    ) -> None:
        rc = self._lib.cg_runtime_memcpy_d2h_async(
            self._ctx, dst_buf, src, nbytes, self._as_void_p(stream),
        )
        if rc != 0:
            raise RuntimeError(f"cg_runtime_memcpy_d2h_async failed rc={rc}")

    def memset_zero_async(
        self, ptr: int, nbytes: int, stream: int | ctypes.c_void_p | None,
    ) -> None:
        rc = self._lib.cg_runtime_memset_zero_async(
            self._ctx, ptr, nbytes, self._as_void_p(stream),
        )
        if rc != 0:
            raise RuntimeError(f"cg_runtime_memset_zero_async failed rc={rc}")

    def sync(self, stream: int | ctypes.c_void_p | None = None) -> None:
        rc = self._lib.cg_runtime_stream_sync(self._ctx, self._as_void_p(stream))
        if rc != 0:
            raise RuntimeError(f"cg_runtime_stream_sync failed rc={rc}")

    def graph_begin_capture(self, stream: int | ctypes.c_void_p) -> None:
        rc = self._lib.cg_runtime_graph_begin_capture(self._ctx, self._as_void_p(stream))
        if rc != 0:
            raise RuntimeError(f"cg_runtime_graph_begin_capture failed rc={rc}")

    def graph_end_capture(self, stream: int | ctypes.c_void_p) -> int:
        gexec = ctypes.c_void_p()
        rc = self._lib.cg_runtime_graph_end_capture(
            self._ctx, self._as_void_p(stream), ctypes.byref(gexec),
        )
        if rc != 0 or not gexec.value:
            raise RuntimeError(f"cg_runtime_graph_end_capture failed rc={rc}")
        return int(gexec.value)

    def graph_end_capture_raw(self, stream: int | ctypes.c_void_p) -> int:
        graph = ctypes.c_void_p()
        rc = self._lib.cg_runtime_graph_end_capture_raw(
            self._ctx, self._as_void_p(stream), ctypes.byref(graph),
        )
        if rc != 0 or not graph.value:
            raise RuntimeError(f"cg_runtime_graph_end_capture_raw failed rc={rc}")
        return int(graph.value)

    def graph_raw_destroy(self, graph: int | ctypes.c_void_p | None) -> None:
        if graph:
            rc = self._lib.cg_runtime_graph_raw_destroy(self._ctx, self._as_void_p(graph))
            if rc != 0:
                raise RuntimeError(f"cg_runtime_graph_raw_destroy failed rc={rc}")

    def graph_instantiate(self, graph: int | ctypes.c_void_p) -> int:
        gexec = ctypes.c_void_p()
        rc = self._lib.cg_runtime_graph_instantiate(
            self._ctx, self._as_void_p(graph), ctypes.byref(gexec),
        )
        if rc != 0 or not gexec.value:
            raise RuntimeError(f"cg_runtime_graph_instantiate failed rc={rc}")
        return int(gexec.value)

    def graph_update_from_capture(
        self, graph_exec: int | ctypes.c_void_p, stream: int | ctypes.c_void_p,
    ) -> tuple[int, bool]:
        reinst = ctypes.c_int32(0)
        rc = int(self._lib.cg_runtime_graph_update_from_capture(
            self._ctx, self._as_void_p(graph_exec), self._as_void_p(stream), ctypes.byref(reinst),
        ))
        if rc not in (0, -2):
            raise RuntimeError(f"cg_runtime_graph_update_from_capture failed rc={rc}")
        return rc, bool(reinst.value)

    def graph_while_build_subgraph(
        self,
        body_subgraph: int | ctypes.c_void_p,
        ctrl_role: str,
        ctrl_sym: str,
        ctrl_args: list[Any],
        ctrl_handle_idx: int,
        default_launch_value: int = 1,
    ) -> int:
        arr_t = ctypes.c_void_p * max(1, len(ctrl_args))
        kparams = arr_t()
        for i, val in enumerate(ctrl_args):
            kparams[i] = ctypes.cast(ctypes.pointer(val), ctypes.c_void_p)
        gexec = ctypes.c_void_p()
        rc = self._lib.cg_runtime_graph_while_build_subgraph(
            self._ctx,
            self._as_void_p(body_subgraph),
            ctrl_role.encode("utf-8"),
            ctrl_sym.encode("utf-8"),
            kparams if ctrl_args else None,
            int(ctrl_handle_idx),
            int(default_launch_value),
            ctypes.byref(gexec),
        )
        if rc != 0 or not gexec.value:
            raise RuntimeError(f"cg_runtime_graph_while_build_subgraph failed rc={rc}")
        return int(gexec.value)

    def graph_launch(
        self, graph_exec: int | ctypes.c_void_p, stream: int | ctypes.c_void_p | None,
    ) -> None:
        rc = self._lib.cg_runtime_graph_launch(
            self._ctx, self._as_void_p(graph_exec), self._as_void_p(stream),
        )
        if rc != 0:
            raise RuntimeError(f"cg_runtime_graph_launch failed rc={rc}")

    def graph_destroy(self, graph_exec: int | ctypes.c_void_p | None) -> None:
        if graph_exec:
            rc = self._lib.cg_runtime_graph_destroy(self._ctx, self._as_void_p(graph_exec))
            if rc != 0:
                raise RuntimeError(f"cg_runtime_graph_destroy failed rc={rc}")

    def exec_decode(self, w: CgLayerWeights, kv: CgKvView, sc: CgLayerScratch, step: CgStepDesc) -> None:
        rc = self._lib.cg_exec_layer_decode(self._ctx, ctypes.byref(w), ctypes.byref(kv), ctypes.byref(sc), ctypes.byref(step), None)
        if rc != 0:
            raise RuntimeError(f"cg_exec_layer_decode failed rc={rc}")

    def exec_decode_capture_graph(
        self, w: CgLayerWeights, kv: CgKvView, sc: CgLayerScratch, step: CgStepDesc,
        stream: int | ctypes.c_void_p,
    ) -> int:
        gexec = ctypes.c_void_p()
        rc = self._lib.cg_exec_layer_decode_capture_graph(
            self._ctx, ctypes.byref(w), ctypes.byref(kv), ctypes.byref(sc),
            ctypes.byref(step), self._as_void_p(stream), ctypes.byref(gexec),
        )
        if rc != 0 or not gexec.value:
            raise RuntimeError(f"cg_exec_layer_decode_capture_graph failed rc={rc}")
        return int(gexec.value)

    def exec_prefill(self, w: CgLayerWeights, kv: CgKvView, sc: CgLayerScratch, step: CgStepDesc) -> None:
        rc = self._lib.cg_exec_layer_prefill(self._ctx, ctypes.byref(w), ctypes.byref(kv), ctypes.byref(sc), ctypes.byref(step), None)
        if rc != 0:
            raise RuntimeError(f"cg_exec_layer_prefill failed rc={rc}")

    def exec_verify(self, w: CgLayerWeights, kv: CgKvView, sc: CgLayerScratch, step: CgStepDesc) -> None:
        rc = self._lib.cg_exec_layer_verify(self._ctx, ctypes.byref(w), ctypes.byref(kv), ctypes.byref(sc), ctypes.byref(step), None)
        if rc != 0:
            raise RuntimeError(f"cg_exec_layer_verify failed rc={rc}")

    def exec_l2_while_build_graph(self, desc: CgL2WhileDesc) -> int:
        gexec = ctypes.c_void_p()
        rc = self._lib.cg_exec_l2_while_build_graph(self._ctx, ctypes.byref(desc), ctypes.byref(gexec))
        if rc != 0 or not gexec.value:
            raise RuntimeError(f"cg_exec_l2_while_build_graph failed rc={rc}")
        return int(gexec.value)

    def exec_l2_while_step(self, desc: CgL2WhileDesc, stream: int | ctypes.c_void_p | None = None) -> None:
        rc = self._lib.cg_exec_l2_while_step(self._ctx, ctypes.byref(desc), self._as_void_p(stream))
        if rc != 0:
            raise RuntimeError(f"cg_exec_l2_while_step failed rc={rc}")

    def exec_l2_sublayer_ffn(self, desc: CgL2SublayerDesc, stream: int | ctypes.c_void_p | None = None) -> None:
        rc = self._lib.cg_exec_l2_sublayer_ffn(self._ctx, ctypes.byref(desc), self._as_void_p(stream))
        if rc != 0:
            raise RuntimeError(f"cg_exec_l2_sublayer_ffn failed rc={rc}")

    def _capture_desc_graph(self, fn_name: str, desc: Any, stream: int | ctypes.c_void_p) -> int:
        gexec = ctypes.c_void_p()
        rc = getattr(self._lib, fn_name)(
            self._ctx, ctypes.byref(desc), self._as_void_p(stream), ctypes.byref(gexec),
        )
        if rc != 0 or not gexec.value:
            raise RuntimeError(f"{fn_name} failed rc={rc}")
        return int(gexec.value)

    def _capture_layer_graph(
        self, fn_name: str, w: CgLayerWeights, kv: CgKvView,
        sc: CgLayerScratch, step: CgStepDesc, stream: int | ctypes.c_void_p,
    ) -> int:
        gexec = ctypes.c_void_p()
        rc = getattr(self._lib, fn_name)(
            self._ctx, ctypes.byref(w), ctypes.byref(kv), ctypes.byref(sc),
            ctypes.byref(step), self._as_void_p(stream), ctypes.byref(gexec),
        )
        if rc != 0 or not gexec.value:
            raise RuntimeError(f"{fn_name} failed rc={rc}")
        return int(gexec.value)

    def _update_desc_graph(
        self, fn_name: str, graph_exec: int | ctypes.c_void_p, desc: Any, stream: int | ctypes.c_void_p,
    ) -> tuple[int, bool]:
        reinst = ctypes.c_int32(0)
        rc = int(getattr(self._lib, fn_name)(
            self._ctx, self._as_void_p(graph_exec), ctypes.byref(desc),
            self._as_void_p(stream), ctypes.byref(reinst),
        ))
        if rc not in (0, -2):
            raise RuntimeError(f"{fn_name} failed rc={rc}")
        return rc, bool(reinst.value)

    def _update_layer_graph(
        self, fn_name: str, graph_exec: int | ctypes.c_void_p,
        w: CgLayerWeights, kv: CgKvView, sc: CgLayerScratch, step: CgStepDesc,
        stream: int | ctypes.c_void_p,
    ) -> tuple[int, bool]:
        reinst = ctypes.c_int32(0)
        rc = int(getattr(self._lib, fn_name)(
            self._ctx, self._as_void_p(graph_exec),
            ctypes.byref(w), ctypes.byref(kv), ctypes.byref(sc),
            ctypes.byref(step), self._as_void_p(stream), ctypes.byref(reinst),
        ))
        if rc not in (0, -2):
            raise RuntimeError(f"{fn_name} failed rc={rc}")
        return rc, bool(reinst.value)

    def exec_decode_update_graph(
        self, graph_exec: int | ctypes.c_void_p,
        w: CgLayerWeights, kv: CgKvView, sc: CgLayerScratch, step: CgStepDesc,
        stream: int | ctypes.c_void_p,
    ) -> tuple[int, bool]:
        return self._update_layer_graph("cg_exec_layer_decode_update_graph", graph_exec, w, kv, sc, step, stream)

    def exec_prefill_update_graph(
        self, graph_exec: int | ctypes.c_void_p,
        w: CgLayerWeights, kv: CgKvView, sc: CgLayerScratch, step: CgStepDesc,
        stream: int | ctypes.c_void_p,
    ) -> tuple[int, bool]:
        return self._update_layer_graph("cg_exec_layer_prefill_update_graph", graph_exec, w, kv, sc, step, stream)

    def exec_verify_update_graph(
        self, graph_exec: int | ctypes.c_void_p,
        w: CgLayerWeights, kv: CgKvView, sc: CgLayerScratch, step: CgStepDesc,
        stream: int | ctypes.c_void_p,
    ) -> tuple[int, bool]:
        return self._update_layer_graph("cg_exec_layer_verify_update_graph", graph_exec, w, kv, sc, step, stream)

    def exec_decode_while_build_graph(
        self, w: CgLayerWeights, kv: CgKvView, sc: CgLayerScratch, step: CgStepDesc,
        while_desc: CgL2WhileDesc, stream: int | ctypes.c_void_p,
    ) -> int:
        gexec = ctypes.c_void_p()
        rc = self._lib.cg_exec_layer_decode_while_build_graph(
            self._ctx, ctypes.byref(w), ctypes.byref(kv), ctypes.byref(sc),
            ctypes.byref(step), ctypes.byref(while_desc),
            self._as_void_p(stream), ctypes.byref(gexec),
        )
        if rc != 0 or not gexec.value:
            raise RuntimeError(f"cg_exec_layer_decode_while_build_graph failed rc={rc}")
        return int(gexec.value)

    def exec_prefill_capture_graph(
        self, w: CgLayerWeights, kv: CgKvView, sc: CgLayerScratch, step: CgStepDesc,
        stream: int | ctypes.c_void_p,
    ) -> int:
        return self._capture_layer_graph("cg_exec_layer_prefill_capture_graph", w, kv, sc, step, stream)

    def exec_verify_capture_graph(
        self, w: CgLayerWeights, kv: CgKvView, sc: CgLayerScratch, step: CgStepDesc,
        stream: int | ctypes.c_void_p,
    ) -> int:
        return self._capture_layer_graph("cg_exec_layer_verify_capture_graph", w, kv, sc, step, stream)

    def exec_moe_capture_graph(self, desc: Any, stream: int | ctypes.c_void_p) -> int:
        return self._capture_desc_graph("cg_exec_layer_moe_capture_graph", desc, stream)

    def exec_gdn_capture_graph(self, desc: Any, stream: int | ctypes.c_void_p) -> int:
        return self._capture_desc_graph("cg_exec_layer_gdn_capture_graph", desc, stream)

    def exec_vision_capture_graph(self, desc: Any, stream: int | ctypes.c_void_p) -> int:
        return self._capture_desc_graph("cg_exec_vision_block_capture_graph", desc, stream)

    def exec_train_step(self, desc: CgTrainExecDesc, stream: int | ctypes.c_void_p | None = None) -> None:
        rc = self._lib.cg_exec_train_step(self._ctx, ctypes.byref(desc), self._as_void_p(stream))
        if rc != 0:
            raise RuntimeError(f"cg_exec_train_step failed rc={rc}")

    def exec_train_step_capture_graph(self, desc: CgTrainExecDesc, stream: int | ctypes.c_void_p) -> int:
        return self._capture_desc_graph("cg_exec_train_step_capture_graph", desc, stream)

    def exec_frontier_capture_graph(self, desc: Any, stream: int | ctypes.c_void_p) -> int:
        return self._capture_desc_graph("cg_exec_frontier_layer_capture_graph", desc, stream)

    def exec_diffusion_capture_graph(self, desc: Any, stream: int | ctypes.c_void_p) -> int:
        return self._capture_desc_graph("cg_exec_diffusion_block_step_capture_graph", desc, stream)

    def exec_l2_sublayer_ffn_capture_graph(self, desc: CgL2SublayerDesc, stream: int | ctypes.c_void_p) -> int:
        return self._capture_desc_graph("cg_exec_l2_sublayer_ffn_capture_graph", desc, stream)

    def exec_token_step(self, desc: CgTokenStepDesc, stream: int | ctypes.c_void_p | None = None) -> None:
        rc = self._lib.cg_exec_token_step(self._ctx, ctypes.byref(desc), self._as_void_p(stream))
        if rc != 0:
            raise RuntimeError(f"cg_exec_token_step failed rc={rc}")

    def exec_token_step_capture_graph(self, desc: CgTokenStepDesc, stream: int | ctypes.c_void_p) -> int:
        return self._capture_desc_graph("cg_exec_token_step_capture_graph", desc, stream)

    def exec_token_step_while_build_graph(
        self, desc: CgTokenStepDesc, while_desc: CgL2WhileDesc, stream: int | ctypes.c_void_p,
    ) -> int:
        gexec = ctypes.c_void_p()
        rc = self._lib.cg_exec_token_step_while_build_graph(
            self._ctx, ctypes.byref(desc), ctypes.byref(while_desc),
            self._as_void_p(stream), ctypes.byref(gexec),
        )
        if rc != 0 or not gexec.value:
            raise RuntimeError(f"cg_exec_token_step_while_build_graph failed rc={rc}")
        return int(gexec.value)

    def exec_moe_update_graph(self, graph_exec: int | ctypes.c_void_p, desc: Any, stream: int | ctypes.c_void_p) -> tuple[int, bool]:
        return self._update_desc_graph("cg_exec_layer_moe_update_graph", graph_exec, desc, stream)

    def exec_gdn_update_graph(self, graph_exec: int | ctypes.c_void_p, desc: Any, stream: int | ctypes.c_void_p) -> tuple[int, bool]:
        return self._update_desc_graph("cg_exec_layer_gdn_update_graph", graph_exec, desc, stream)

    def exec_vision_update_graph(self, graph_exec: int | ctypes.c_void_p, desc: Any, stream: int | ctypes.c_void_p) -> tuple[int, bool]:
        return self._update_desc_graph("cg_exec_vision_block_update_graph", graph_exec, desc, stream)

    def exec_train_step_update_graph(self, graph_exec: int | ctypes.c_void_p, desc: CgTrainExecDesc, stream: int | ctypes.c_void_p) -> tuple[int, bool]:
        return self._update_desc_graph("cg_exec_train_step_update_graph", graph_exec, desc, stream)

    def exec_frontier_update_graph(self, graph_exec: int | ctypes.c_void_p, desc: Any, stream: int | ctypes.c_void_p) -> tuple[int, bool]:
        return self._update_desc_graph("cg_exec_frontier_layer_update_graph", graph_exec, desc, stream)

    def exec_diffusion_update_graph(self, graph_exec: int | ctypes.c_void_p, desc: Any, stream: int | ctypes.c_void_p) -> tuple[int, bool]:
        return self._update_desc_graph("cg_exec_diffusion_block_step_update_graph", graph_exec, desc, stream)

    def exec_l2_sublayer_ffn_update_graph(self, graph_exec: int | ctypes.c_void_p, desc: CgL2SublayerDesc, stream: int | ctypes.c_void_p) -> tuple[int, bool]:
        return self._update_desc_graph("cg_exec_l2_sublayer_ffn_update_graph", graph_exec, desc, stream)

    def exec_token_step_update_graph(self, graph_exec: int | ctypes.c_void_p, desc: CgTokenStepDesc, stream: int | ctypes.c_void_p) -> tuple[int, bool]:
        return self._update_desc_graph("cg_exec_token_step_update_graph", graph_exec, desc, stream)

    def exec_spec_step(self, desc: CgSpecExecDesc, stream: int | ctypes.c_void_p | None = None) -> None:
        rc = self._lib.cg_exec_spec_step(self._ctx, ctypes.byref(desc), self._as_void_p(stream))
        if rc != 0:
            raise RuntimeError(f"cg_exec_spec_step failed rc={rc}")

    def exec_spec_step_capture_graph(self, desc: CgSpecExecDesc, stream: int | ctypes.c_void_p) -> int:
        return self._capture_desc_graph("cg_exec_spec_step_capture_graph", desc, stream)

    def exec_spec_step_update_graph(self, graph_exec: int | ctypes.c_void_p, desc: CgSpecExecDesc, stream: int | ctypes.c_void_p) -> tuple[int, bool]:
        return self._update_desc_graph("cg_exec_spec_step_update_graph", graph_exec, desc, stream)

    def _exec_desc(self, fn_name: str, desc: Any, stream: int | ctypes.c_void_p | None = None) -> None:
        rc = getattr(self._lib, fn_name)(self._ctx, ctypes.byref(desc), self._as_void_p(stream))
        if rc != 0:
            raise RuntimeError(f"{fn_name} failed rc={rc}")

    def _while_desc_graph(
        self, fn_name: str, desc: Any, while_desc: CgL2WhileDesc, stream: int | ctypes.c_void_p,
    ) -> int:
        gexec = ctypes.c_void_p()
        rc = getattr(self._lib, fn_name)(
            self._ctx, ctypes.byref(desc), ctypes.byref(while_desc),
            self._as_void_p(stream), ctypes.byref(gexec),
        )
        if rc != 0 or not gexec.value:
            raise RuntimeError(f"{fn_name} failed rc={rc}")
        return int(gexec.value)

    def exec_moe(self, desc: CgMoeExecDesc, stream: int | ctypes.c_void_p | None = None) -> None:
        self._exec_desc("cg_exec_layer_moe", desc, stream)

    def exec_gdn(self, desc: CgGdnExecDesc, stream: int | ctypes.c_void_p | None = None) -> None:
        self._exec_desc("cg_exec_layer_gdn", desc, stream)

    def exec_vision(self, desc: CgVisionExecDesc, stream: int | ctypes.c_void_p | None = None) -> None:
        self._exec_desc("cg_exec_vision_block", desc, stream)

    def exec_frontier(self, desc: CgFrontierExecDesc, stream: int | ctypes.c_void_p | None = None) -> None:
        self._exec_desc("cg_exec_frontier_layer", desc, stream)

    def exec_diffusion(self, desc: CgDiffusionExecDesc, stream: int | ctypes.c_void_p | None = None) -> None:
        self._exec_desc("cg_exec_diffusion_block_step", desc, stream)

    def exec_autonomous_ring_poll(self, desc: CgAutonomousRingDesc, stream: int | ctypes.c_void_p | None = None) -> None:
        self._exec_desc("cg_exec_autonomous_ring_poll", desc, stream)

    def exec_autonomous_ring_poll_capture_graph(self, desc: CgAutonomousRingDesc, stream: int | ctypes.c_void_p) -> int:
        return self._capture_desc_graph("cg_exec_autonomous_ring_poll_capture_graph", desc, stream)

    def exec_autonomous_ring_poll_update_graph(self, graph_exec: int | ctypes.c_void_p, desc: CgAutonomousRingDesc, stream: int | ctypes.c_void_p) -> tuple[int, bool]:
        return self._update_desc_graph("cg_exec_autonomous_ring_poll_update_graph", graph_exec, desc, stream)

    def exec_autonomous_ring_commit(self, desc: CgAutonomousRingDesc, stream: int | ctypes.c_void_p | None = None) -> None:
        self._exec_desc("cg_exec_autonomous_ring_commit", desc, stream)

    def exec_autonomous_ring_commit_capture_graph(self, desc: CgAutonomousRingDesc, stream: int | ctypes.c_void_p) -> int:
        return self._capture_desc_graph("cg_exec_autonomous_ring_commit_capture_graph", desc, stream)

    def exec_autonomous_ring_commit_update_graph(self, graph_exec: int | ctypes.c_void_p, desc: CgAutonomousRingDesc, stream: int | ctypes.c_void_p) -> tuple[int, bool]:
        return self._update_desc_graph("cg_exec_autonomous_ring_commit_update_graph", graph_exec, desc, stream)

    def exec_autonomous_ring_moe_stream(self, desc: CgAutonomousRingDesc, stream: int | ctypes.c_void_p | None = None) -> None:
        self._exec_desc("cg_exec_autonomous_ring_moe_stream", desc, stream)

    def exec_autonomous_ring_moe_stream_capture_graph(self, desc: CgAutonomousRingDesc, stream: int | ctypes.c_void_p) -> int:
        return self._capture_desc_graph("cg_exec_autonomous_ring_moe_stream_capture_graph", desc, stream)

    def exec_autonomous_ring_moe_stream_update_graph(self, graph_exec: int | ctypes.c_void_p, desc: CgAutonomousRingDesc, stream: int | ctypes.c_void_p) -> tuple[int, bool]:
        return self._update_desc_graph("cg_exec_autonomous_ring_moe_stream_update_graph", graph_exec, desc, stream)

    def exec_autonomous_ring_step(self, desc: CgAutonomousRingDesc, stream: int | ctypes.c_void_p | None = None) -> None:
        self._exec_desc("cg_exec_autonomous_ring_step", desc, stream)

    def exec_autonomous_ring_step_capture_graph(self, desc: CgAutonomousRingDesc, stream: int | ctypes.c_void_p) -> int:
        return self._capture_desc_graph("cg_exec_autonomous_ring_step_capture_graph", desc, stream)

    def exec_autonomous_ring_step_update_graph(self, graph_exec: int | ctypes.c_void_p, desc: CgAutonomousRingDesc, stream: int | ctypes.c_void_p) -> tuple[int, bool]:
        return self._update_desc_graph("cg_exec_autonomous_ring_step_update_graph", graph_exec, desc, stream)

    def exec_autonomous_ring_while_build_graph(
        self, desc: CgAutonomousRingDesc, while_desc: CgL2WhileDesc, stream: int | ctypes.c_void_p,
    ) -> int:
        return self._while_desc_graph("cg_exec_autonomous_ring_while_build_graph", desc, while_desc, stream)

    def exec_diffusion_while_build_graph(
        self, desc: CgDiffusionExecDesc, while_desc: CgL2WhileDesc, stream: int | ctypes.c_void_p,
    ) -> int:
        return self._while_desc_graph("cg_exec_diffusion_while_build_graph", desc, while_desc, stream)

    def exec_spec_step_while_build_graph(
        self, desc: CgSpecExecDesc, while_desc: CgL2WhileDesc, stream: int | ctypes.c_void_p,
    ) -> int:
        return self._while_desc_graph("cg_exec_spec_step_while_build_graph", desc, while_desc, stream)

    def requant_workspace_bytes(self, desc: Any) -> Any:
        req = CgRequantWorkspaceReq(
            struct_size=ctypes.sizeof(CgRequantWorkspaceReq), abi_version=CG_CODEC_ABI_VERSION,
        )
        rc = self._lib.cg_requant_workspace_bytes(self._ctx, ctypes.byref(desc), ctypes.byref(req))
        if rc != 0:
            raise RuntimeError(f"cg_requant_workspace_bytes failed rc={rc}")
        return req

    def requant_stats_slab(
        self, desc: Any, src: CgWeightDesc, row_offset: int, slab_rows: int,
        stats_accum_ptr: int, stats_accum_bytes: int, stream: int | ctypes.c_void_p | None = None,
    ) -> None:
        rc = self._lib.cg_requant_stats_slab(
            self._ctx, ctypes.byref(desc), ctypes.byref(src),
            int(row_offset), int(slab_rows), int(stats_accum_ptr), int(stats_accum_bytes),
            self._as_void_p(stream),
        )
        if rc != 0:
            raise RuntimeError(f"cg_requant_stats_slab failed rc={rc}")

    def requant_finalize_stats(
        self, desc: Any, stats_accum_ptr: int, stats_accum_bytes: int,
        dst_inout: CgWeightDesc, stream: int | ctypes.c_void_p | None = None,
    ) -> None:
        rc = self._lib.cg_requant_finalize_stats(
            self._ctx, ctypes.byref(desc), int(stats_accum_ptr), int(stats_accum_bytes),
            ctypes.byref(dst_inout), self._as_void_p(stream),
        )
        if rc != 0:
            raise RuntimeError(f"cg_requant_finalize_stats failed rc={rc}")

    def requant_slab(
        self, desc: Any, src: CgWeightDesc, dst: CgWeightDesc, h_opt: Any | None,
        row_offset: int, slab_rows: int, scratch_ptr: int, scratch_bytes: int,
        out_stats: Any | None = None, stream: int | ctypes.c_void_p | None = None,
    ) -> None:
        rc = self._lib.cg_requant_slab(
            self._ctx, ctypes.byref(desc), ctypes.byref(src), ctypes.byref(dst),
            ctypes.byref(h_opt) if h_opt is not None else None,
            int(row_offset), int(slab_rows), int(scratch_ptr), int(scratch_bytes),
            ctypes.byref(out_stats) if out_stats is not None else None,
            self._as_void_p(stream),
        )
        if rc != 0:
            raise RuntimeError(f"cg_requant_slab failed rc={rc}")

    def active_isa_name(self) -> str:
        raw = self._lib.cg_cpu_active_isa_name()
        return raw.decode("utf-8", errors="replace") if raw else "invalid"

    def linear_exec(
        self, x: Any, w: Any, y: Any, res_opt: Any | None = None,
        scratch_ptr: int = 0, scratch_bytes: int = 0,
        opts: Any | None = None, stream: int | ctypes.c_void_p | None = None,
    ) -> None:
        rc = self._lib.cg_linear_exec(
            self._ctx, ctypes.byref(x), ctypes.byref(w),
            ctypes.byref(res_opt) if res_opt is not None else None, ctypes.byref(y),
            int(scratch_ptr), int(scratch_bytes),
            ctypes.byref(opts) if opts is not None else None, self._as_void_p(stream),
        )
        if rc != 0:
            raise RuntimeError(f"cg_linear_exec failed rc={rc}: {self.last_error_str()}")

    def moe_linear_exec(
        self, x_slots: Any, experts_table: Any, num_experts: int,
        slot_experts_ptr: int, route_weights_ptr: int, n_slots: int, y_slots: Any,
        scratch_ptr: int = 0, scratch_bytes: int = 0,
        opts: Any | None = None, stream: int | ctypes.c_void_p | None = None,
    ) -> None:
        exp_p = ctypes.byref(experts_table) if isinstance(experts_table, (ctypes.Structure, ctypes.Array)) else experts_table
        rc = self._lib.cg_moe_linear_exec(
            self._ctx, ctypes.byref(x_slots), exp_p, int(num_experts),
            int(slot_experts_ptr), int(route_weights_ptr), int(n_slots), ctypes.byref(y_slots),
            int(scratch_ptr), int(scratch_bytes),
            ctypes.byref(opts) if opts is not None else None, self._as_void_p(stream),
        )
        if rc != 0:
            raise RuntimeError(f"cg_moe_linear_exec failed rc={rc}: {self.last_error_str()}")

    def linear_exec_host(
        self, x_host: Any, w_host: Any, y_host: Any,
        res_opt_host: Any | None = None, opts: Any | None = None,
    ) -> int:
        return int(self._lib.cg_linear_exec_host(
            ctypes.byref(x_host), ctypes.byref(w_host),
            ctypes.byref(res_opt_host) if res_opt_host is not None else None,
            ctypes.byref(y_host), ctypes.byref(opts) if opts is not None else None,
        ))


class CgHostRuntimeLib:
    """Thin ctypes wrapper over `libcg_runtime.so` for Pure-C11 host CPU SIMD execution (no GPU context needed)."""

    def __init__(self, lib_path: str | Path) -> None:
        self.lib_path = Path(lib_path)
        self._lib = ctypes.CDLL(str(self.lib_path))
        _vp = ctypes.c_void_p
        for fn, args, res in (
            ("cg_cpu_active_isa_name", [], ctypes.c_char_p),
            ("cg_last_error_str", [_vp], ctypes.c_char_p),
            ("cg_codec_from_name", [ctypes.c_char_p], ctypes.c_uint32),
            ("cg_linear_exec_host", [_vp, _vp, _vp, _vp, _vp], ctypes.c_int32),
        ):
            c_fn = getattr(self._lib, fn)
            c_fn.argtypes, c_fn.restype = args, res

    def active_isa_name(self) -> str:
        raw = self._lib.cg_cpu_active_isa_name()
        return raw.decode("utf-8", errors="replace") if raw else "invalid"

    def last_error(self) -> str:
        raw = self._lib.cg_last_error_str(None)
        return raw.decode("utf-8", errors="replace") if raw else ""

    def codec_from_name(self, name: str) -> int:
        return int(self._lib.cg_codec_from_name(name.encode("utf-8")))

    def linear_exec_host(self, x_host: Any, w_host: Any, y_host: Any, res_opt_host: Any | None = None, opts: Any | None = None) -> int:
        return int(self._lib.cg_linear_exec_host(
            ctypes.byref(x_host), ctypes.byref(w_host),
            ctypes.byref(res_opt_host) if res_opt_host is not None else None,
            ctypes.byref(y_host), ctypes.byref(opts) if opts is not None else None,
        ))


def cg_linear_exec_host(lib_path: str | Path, x_host: Any, w_host: Any, y_host: Any, res_opt_host: Any | None = None, opts: Any | None = None) -> int:
    """Convenience entry point calling `cg_linear_exec_host` in `libcg_runtime.so`."""
    return CgHostRuntimeLib(lib_path).linear_exec_host(x_host, w_host, y_host, res_opt_host=res_opt_host, opts=opts)

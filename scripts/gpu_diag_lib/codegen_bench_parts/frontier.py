"""Cold-DRAM PRNG + CPU FP64 parity + `--plant-fault` harnesses for all 10 frontier LLM inference modes."""
from __future__ import annotations

from typing import Any

from .common import load_bench_tmpl

FRONTIER_BENCH_MODES: dict[tuple[str, str], str] = {
    ("norm_quant", "gated_attn_sigmoid"): "frontier_gated_attn_sigmoid",
    ("norm_quant", "mhc_sinkhorn_mix"): "frontier_mhc_sinkhorn_mix",
    ("norm_quant", "attn_res_depth"): "frontier_attn_res_depth",
    ("norm_quant", "mtp_fuse_hidden_embed"): "frontier_mtp_fuse_hidden_embed",
    ("embed", "engram_lookup_gate"): "frontier_engram_lookup_gate",
    ("attn_verify", "dsa_indexer"): "frontier_dsa_indexer",
    ("attn_decode", "dsa_sparse_attn"): "frontier_dsa_sparse_attn",
    ("gdn_ssm", "kda_decode"): "frontier_kda_decode",
    ("moe_route", "topk_bias_zero_expert"): "frontier_moe_topk_bias_zero_expert",
    ("sample", "diffusion_unmask_step"): "frontier_diffusion_unmask_step",
}


def is_frontier_bench_mode(plan: dict[str, Any]) -> bool:
    op = str(plan.get("op") or "")
    mode = str(plan.get("epilogue") if op in ("norm_quant", "moe_route") else (plan.get("quant") or ""))
    return (op, mode) in FRONTIER_BENCH_MODES


def _bench_frontier(plan: dict[str, Any], cand: dict[str, Any], kname: str) -> str:
    op = str(plan.get("op") or "")
    mode = str(plan.get("epilogue") if op in ("norm_quant", "moe_route") else (plan.get("quant") or ""))
    sec = FRONTIER_BENCH_MODES[(op, mode)]
    th = int(cand["threads"])
    out_i8 = 1 if str(plan.get("io_dtype") or "fp32") == "i8_ue8m7" else 0
    top_k = int(cand.get("top_k") or plan.get("top_k") or 2)
    return load_bench_tmpl(
        "bench_frontier.cu.tmpl",
        sec,
        KERNEL=kname,
        THREADS=th,
        OUT_I8=out_i8,
        TOP_K=top_k,
    )

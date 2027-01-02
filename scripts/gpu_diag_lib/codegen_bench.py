"""Standalone cold-DRAM PRNG benchmark + CPU FP64 parity + `--plant-fault` harness generator for `codegen --emit-bench`."""
from __future__ import annotations

from typing import Any

from .codegen_bench_parts.attn_decode import _bench_attn_decode
from .codegen_bench_parts.attn_gdn_moe import _bench_attn_gdn_moe
from .codegen_bench_parts.collective import _bench_collective
from .codegen_bench_parts.common import _COMMON_HEADER
from .codegen_bench_parts.embed_sample_spec import _bench_embed_sample_spec
from .codegen_bench_parts.frontier import _bench_frontier, is_frontier_bench_mode
from .codegen_bench_parts.gemm_s4 import _bench_imma_s4
from .codegen_bench_parts.gemm_swapab import (
    _bench_imma_swapab,
    _bench_imma_tiled,
    _bench_swapab_epilogue,
)
from .codegen_bench_parts.gemv import (
    _bench_gemv,
    _bench_gemv_dp4a_group,
    _bench_lm_head_screen,
    _bench_trellis_dp,
)
from .codegen_bench_parts.gguf_exl3 import _bench_exl3_fitq2, _bench_gguf
from .codegen_bench_parts.norm_moe_graph import (
    _bench_graph_sublayer,
    _bench_moe_route,
    _bench_norm_quant,
    _bench_norm_quant_epi,
)
from .codegen_bench_parts.planar_and_formats import _bench_ext_gemv, _bench_ext_repack, _bench_planar_imma
from .codegen_bench_parts.repack_nvfp4_fp8 import _bench_nvfp4_fp8, _bench_repack
from .codegen_bench_parts.rung_isa import _bench_rung_isa
from .codegen_bench_parts.train_bwd_opt import _bench_train_bwd_opt
from .codegen_bench_parts.vision import _bench_vision

__all__ = [
    "_COMMON_HEADER",
    "_bench_attn_decode",
    "_bench_attn_gdn_moe",
    "_bench_collective",
    "_bench_embed_sample_spec",
    "_bench_exl3_fitq2",
    "_bench_ext_gemv",
    "_bench_ext_repack",
    "_bench_frontier",
    "_bench_gemv",
    "_bench_gemv_dp4a_group",
    "_bench_gguf",
    "_bench_graph_sublayer",
    "_bench_imma_s4",
    "_bench_imma_swapab",
    "_bench_imma_tiled",
    "_bench_lm_head_screen",
    "_bench_moe_route",
    "_bench_norm_quant",
    "_bench_norm_quant_epi",
    "_bench_nvfp4_fp8",
    "_bench_planar_imma",
    "_bench_repack",
    "_bench_rung_isa",
    "_bench_swapab_epilogue",
    "_bench_train_bwd_opt",
    "_bench_trellis_dp",
    "_bench_vision",
    "render_bench_harness",
]


def render_bench_harness(
    *,
    plan: dict[str, Any],
    cand: dict[str, Any],
    kernel_name: str,
    kernel_include_name: str | None,
    bench_filename: str,
    inline_kernel_src: str | None = None,
) -> str:
    """Render a self-contained PRNG cold-DRAM benchmark + CPU FP64 parity + `--plant-fault` `.cu` harness."""
    from .codegen_policy import (
        EXL3_FITQ2_VDICT_QUANTS,
        EXT_GEMV_QUANTS,
        EXT_REPACK_MODES,
        GGUF_QUANTS,
        MODERN_GEMV_QUANTS,
        MODERN_IMMA_QUANTS,
        PARETO_R9_QUANTS,
        PLANAR_IMMA_QUANTS,
    )

    inc = f'#include "{kernel_include_name}"' if kernel_include_name else (inline_kernel_src or "")
    head = _COMMON_HEADER.format(sm=plan["sm"], bench_name=bench_filename, kernel_include=inc)
    op = plan["op"]
    q = str(plan.get("quant") or "")
    if is_frontier_bench_mode(plan):
        body = _bench_frontier(plan, cand, kernel_name)
    elif op == "sublayer_l2":
        body = _bench_graph_sublayer(plan, cand, kernel_name)
    elif op in ("embed", "sample", "spec_ctrl"):
        body = _bench_embed_sample_spec(plan, cand, kernel_name)
    elif op == "vision":
        body = _bench_vision(plan, cand, kernel_name)
    elif op == "collective":
        body = _bench_collective(plan, cand, kernel_name)
    elif op == "dequant_tile":
        from .codegen_bench_parts.common import load_bench_tmpl

        body = load_bench_tmpl("bench_dequant.cu.tmpl", "dequant_tile_bench", KERNEL_NAME=kernel_name, THREADS=int(cand["threads"]))
    elif op == "block_ldlq":
        from .codegen_bench_parts.common import load_bench_tmpl

        thr = int(cand["threads"])
        if q in ("step_scalar", "step_tile16"):
            if q == "step_scalar":
                launch = f"{kernel_name}<<<(kRows + {thr // 32} - 1) / {thr // 32}, {thr}>>>(d_wr, d_ww, d_q, d_u, nullptr, d_s, 0.20f, 0, kRows, kCols);"
            else:
                launch = f"{kernel_name}<<<(kRows + {thr // 16} - 1) / {thr // 16}, {thr}>>>(d_wr, d_ww, d_q, d_u, nullptr, nullptr, d_s, 0.20f, 0, kRows, kCols);"
            body = load_bench_tmpl("bench_ldlq.cu.tmpl", "ldlq_step_bench", LAUNCH_CALL=launch)
        else:
            body = load_bench_tmpl("bench_ldlq.cu.tmpl", f"ldlq_{q}_bench", KERNEL_NAME=kernel_name, THREADS=thr)
    elif op in ("train_bwd", "train_opt"):
        body = _bench_train_bwd_opt(plan, cand, kernel_name)
    elif op in ("attn_prefill", "attn_verify", "gdn_ssm", "moe_gemm"):
        body = _bench_attn_gdn_moe(plan, cand, kernel_name)
    elif op == "rung_isa":
        body = _bench_rung_isa(plan, cand, kernel_name)
    elif op == "repack" and q in EXT_REPACK_MODES:
        body = _bench_ext_repack(plan, cand, kernel_name)
    elif op == "repack":
        body = _bench_repack(plan, cand, kernel_name)
    elif op in ("gemv", "imma") and q in PARETO_R9_QUANTS:
        from .codegen_bench_parts.common import load_bench_tmpl

        thr = int(cand["threads"])
        bm = int(cand.get("bm") or 64)
        is_gemv = op == "gemv"
        m_val = 1 if is_gemv else 16
        dyn_smem = int(cand.get("dyn_smem_bytes") or 56320)
        _r9_bpw = {
            "int6_g128_peel": 6.125, "int7_g128_peel": 7.125,
            "w8_w4_ksplit_6p125b": 6.125, "w8_w4_ksplit_7p125b": 7.125, "w8_w4_ksplit_7p625b": 7.625,
            "e8_nestquant_2b": 2.0, "e8_nestquant_3b": 3.0, "leech24_g24_2b": 2.0,
            "qtip_hyb_2b": 2.0, "qtip_hyb_3b": 3.0, "qtip_hyb_4b": 4.0,
            "qtip_3inst_2b": 2.0, "qtip_3inst_3b": 3.0, "qtip_3inst_4b": 4.0,
            "xor_trellis_2b": 2.0, "xor_trellis_3b": 3.0, "xor_trellis_4b": 4.0,
            "aqlm_2cb_1p5b": 1.5, "aqlm_2cb_2b": 2.0, "vptq_res_1p5b": 1.5, "vptq_res_2b": 2.0,
            "iq1_kt": 1.5, "iq2_kt": 2.1, "iq3_kt": 3.1, "iq4_kt": 4.1,
            "iq3_nt": 3.1, "iq4_nt": 4.1, "formau1": 1.5,
            "exl3_half_mcg_1p5b": 1.5, "exl3_half_mcg_2p5b": 2.5, "exl3_half_mcg_3p5b": 3.5, "exl3_half_mcg_4p5b": 4.5,
            "exl3_half_mul1_1p5b": 1.5, "exl3_half_mul1_2p5b": 2.5, "exl3_half_mul1_3p5b": 3.5, "exl3_half_mul1_4p5b": 4.5,
        }
        _ksplit_num = {"w8_w4_ksplit_6p125b": 17, "w8_w4_ksplit_7p125b": 25, "w8_w4_ksplit_7p625b": 29}.get(q, 16)
        init_stmt = ""
        if q in ("int6_g128_peel", "int7_g128_peel"):
            if is_gemv:
                launch = f"{kernel_name}<<<dim3(kGridX, 1), {thr}>>>((const uint32_t*)d_w, (const uint32_t*)d_aux, (const uint32_t*)d_lut, (const uint16_t*)d_wsc, d_x, (const uint16_t*)d_xsc, d_oq, d_osc, kN, kK);"
            else:
                init_stmt = f"cudaFuncSetAttribute({kernel_name}, cudaFuncAttributeMaxDynamicSharedMemorySize, {dyn_smem});"
                launch = f"{kernel_name}<<<dim3(kGridX, kGridY), {thr}, {dyn_smem}>>>((const uint32_t*)d_w, (const uint32_t*)d_aux, (const uint32_t*)d_lut, (const uint16_t*)d_wsc, d_x, (const uint16_t*)d_xsc, d_oq, d_osc, kM, kN, kK);"
        elif q.startswith("w8_w4_ksplit"):
            launch = (
                f"{kernel_name}<<<dim3(kGridX, 1), {thr}>>>((const uint32_t*)d_w, (const uint16_t*)d_wsc, (const uint32_t*)d_aux, (const uint16_t*)d_lut, d_x, (const uint16_t*)d_xsc, d_oq, d_osc, kN, kK, kSplit);"
                if is_gemv else
                f"{kernel_name}<<<dim3(kGridX, kGridY), {thr}>>>((const uint32_t*)d_w, (const uint16_t*)d_wsc, (const uint32_t*)d_aux, (const uint16_t*)d_lut, d_x, (const uint16_t*)d_xsc, d_oq, d_osc, kM, kN, kK, kSplit);"
            )
        elif q.startswith(("aqlm_", "vptq_")):
            launch = (
                f"{kernel_name}<<<dim3(kGridX, 1), {thr}>>>((const uint32_t*)d_w, (const int32_t*)d_aux, (const float*)d_wsc, d_x, (const float*)d_xsc, d_oq, d_osc, 8, kN, kK);"
                if is_gemv else
                f"{kernel_name}<<<dim3(kGridX, kGridY), {thr}>>>((const uint32_t*)d_w, (const int32_t*)d_aux, (const float*)d_wsc, d_x, (const float*)d_xsc, d_oq, d_osc, 8, kM, kN, kK);"
            )
        else:
            w_cast = "(const uint64_t*)d_w" if q == "leech24_g24_2b" else ("(const uint8_t*)d_w" if q.startswith("exl3_half_") else "(const uint32_t*)d_w")
            launch = (
                f"{kernel_name}<<<dim3(kGridX, 1), {thr}>>>({w_cast}, (const float*)d_wsc, d_x, (const float*)d_xsc, d_oq, d_osc, kN, kK);"
                if is_gemv else
                f"{kernel_name}<<<dim3(kGridX, kGridY), {thr}>>>({w_cast}, (const float*)d_wsc, d_x, (const float*)d_xsc, d_oq, d_osc, kM, kN, kK);"
            )
        body = load_bench_tmpl(
            "bench_pareto_r9.cu.tmpl",
            "pareto_r9_bench",
            M_DIM=m_val,
            IS_GEMV=1 if is_gemv else 0,
            BM=bm,
            KSPLIT_NUM=_ksplit_num,
            BPW=_r9_bpw.get(q, 2.0),
            OP_TAG=op,
            QUANT_TAG=q,
            INIT_STMT=init_stmt,
            LAUNCH_STMT=launch,
        )
    elif op == "imma" and q == "dp4a_tiled_gemm":
        from .codegen_bench_parts.dp4a_legacy import _bench_dp4a_tiled_gemm

        body = _bench_dp4a_tiled_gemm(plan, cand, kernel_name)
    elif op == "imma" and q in PLANAR_IMMA_QUANTS:
        body = _bench_planar_imma(plan, cand, kernel_name)
    elif op == "gemv" and q in EXT_GEMV_QUANTS:
        body = _bench_ext_gemv(plan, cand, kernel_name)
    elif op in ("gemv", "imma") and q in EXL3_FITQ2_VDICT_QUANTS:
        body = _bench_exl3_fitq2(plan, cand, kernel_name)
    elif (op == "imma" and q in MODERN_IMMA_QUANTS) or (op == "gemv" and q in MODERN_GEMV_QUANTS):
        body = _bench_nvfp4_fp8(plan, cand, kernel_name)
    elif op in ("gemv", "imma") and q in GGUF_QUANTS:
        body = _bench_gguf(plan, cand, kernel_name)
    elif op == "imma" and cand.get("engine") == "swapab":
        body = _bench_imma_swapab(plan, cand, kernel_name)
    elif op == "imma":
        body = _bench_imma_tiled(plan, cand, kernel_name)
    elif op == "imma_s4":
        body = _bench_imma_s4(plan, cand, kernel_name)
    elif op == "gemv":
        body = _bench_gemv(plan, cand, kernel_name)
    elif op == "attn_decode":
        body = _bench_attn_decode(plan, cand, kernel_name)
    elif op == "norm_quant":
        body = _bench_norm_quant(plan, cand, kernel_name)
    elif op == "moe_route":
        body = _bench_moe_route(plan, cand, kernel_name)
    elif op == "lm_head_screen":
        body = _bench_lm_head_screen(plan, cand, kernel_name)
    elif op == "trellis_dp":
        body = _bench_trellis_dp(plan, cand, kernel_name)
    else:
        raise ValueError(f"Unsupported op `{op}` for bench harness")
    return head + body

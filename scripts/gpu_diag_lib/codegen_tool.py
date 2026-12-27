"""Policy-driven CUDA kernel codegen & closed-loop auto-verification (`gpu_diag.py codegen`)."""
from __future__ import annotations

import re
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any

from .audit_tool import audit_binary_and_sources
from .codegen_bench import render_bench_harness
from .codegen_policy import synthesize_policies
from .common import SKILL_DIR, find_nvidia_bin_optional, get_work_tmp_root, run_cmd
from .docker_tool import acquire_docker_session, run_in_docker_session
from .faial_tool import run_faial
from .hygiene_tool import run_hygiene
from .ptxas_tool import (
    CUDA_LEGACY_IMAGE_DEFAULT,
    CUDA_MODERN_IMAGE_DEFAULT,
    LEGACY_RUNGS,
    _arch_supported_by_host,
    _host_nvcc_supported_archs,
    run_ptxas_matrix,
)

TEMPLATES_DIR = SKILL_DIR / "templates" / "cuda"

_PRIM_BLOCK_RE = re.compile(
    r"//\s*@prim:begin\s+([A-Za-z0-9_]+)\s*\n(.*?)//\s*@prim:end\s+\1\b",
    re.S,
)
_SECTION_BLOCK_RE = re.compile(
    r"//\s*@section:begin\s+([A-Za-z0-9_]+)\s*\n(.*?)//\s*@section:end\s+\1\b",
    re.S,
)


def _load_tagged_blocks(path: Path, pattern: re.Pattern[str]) -> dict[str, str]:
    text = path.read_text(encoding="utf-8")
    return {m.group(1): m.group(2).strip("\n") for m in pattern.finditer(text)}


def _extract_namespace_body(path: Path) -> str:
    text = path.read_text(encoding="utf-8")
    m = re.search(r"namespace\s+gpu_triage_cg\s*\{(.*)\}\s*//\s*namespace\s+gpu_triage_cg", text, re.S)
    if not m:
        raise RuntimeError(f"Template `{path.name}` is missing `namespace gpu_triage_cg {{ ... }}`.")
    return m.group(1).strip("\n")


def _select_primitive_tags(
    op: str,
    quant: str | None,
    epilogue: str | None,
    sm_num: int,
    *,
    engine: str | None = None,
    out_epilogue: str | None = None,
) -> list[str]:
    """Return the exact minimal ordered list of primitive tags required (guarantees 0 dead helpers)."""
    is_sm80 = sm_num >= 80
    is_sm75 = sm_num >= 75
    tags: list[str] = []

    if op == "gemv":
        if quant in ("q8_0", "q8_0p", "q4_0", "mxfp4"):
            tags.extend(["dp4a_s8", "i2f_magic", "warp_sum_f32"])
            if quant == "q8_0":
                tags.append("ldg_ef_u32_sm80" if is_sm80 else "ldg_ef_u32_legacy")
                tags.append("f16_bits_to_f32")
            elif quant == "q8_0p":
                tags.append("ldg_ef_u4_sm80" if is_sm80 else "ldg_ef_u4_legacy")
                tags.append("f16_bits_to_f32")
            elif quant == "q4_0":
                tags.append("ldg_ef_u4_sm80" if is_sm80 else "ldg_ef_u4_legacy")
                tags.append("f16_bits_to_f32")
                tags.append("q4_swar_s8")
            else:  # mxfp4
                tags.append("ldg_ef_u2_sm80" if is_sm80 else "ldg_ef_u2_legacy")
                tags.append("e8m0_to_f32")
                tags.append("mxfp4_raw4_s8")
        elif quant == "int8_row":
            tags.extend(["dp4a_s8", "ldg_ef_u4_sm80" if is_sm80 else "ldg_ef_u4_legacy", "f16_bits_to_f32", "warp_sum_i32"])
        elif quant == "int8_g64":
            tags.extend(["dp4a_s8", "ldg_ef_u4_sm80" if is_sm80 else "ldg_ef_u4_legacy", "i2f_magic", "f16_bits_to_f32", "warp_sum_f32"])
        elif quant == "int4_g128":
            tags.extend(["dp4a_s8", "ldg_ef_u4_sm80" if is_sm80 else "ldg_ef_u4_legacy", "i2f_magic", "f16_bits_to_f32", "q4_swar_s8", "warp_sum_f32"])
        elif quant == "lut16":
            tags.extend(["dp4a_s8", "ldg_ef_u4_sm80" if is_sm80 else "ldg_ef_u4_legacy", "f16_bits_to_f32", "table16_dec8", "warp_sum_i32"])
        elif quant == "vq2d_dup4":
            tags.extend(["dp4a_s8", "ldg_ef_u4_sm80" if is_sm80 else "ldg_ef_u4_legacy", "f16_bits_to_f32", "prmt_lo16", "warp_sum_i32"])
        elif quant == "sym64_16b":
            tags.extend(["dp4a_s8", "ldg_ef_u4_sm80" if is_sm80 else "ldg_ef_u4_legacy", "f16_bits_to_f32", "sym64_swar_neg", "warp_sum_i32"])
        elif quant == "mxfp4_s3":
            tags.extend(["dp4a_s8", "ldg_ef_u4_sm80" if is_sm80 else "ldg_ef_u4_legacy", "f16_bits_to_f32", "mxfp4_s3_s8", "warp_sum_i32"])
        elif quant == "sym64_12b":
            tags.extend([
                "dp4a_s8",
                "ldg_ef_u32_sm80" if is_sm80 else "ldg_ef_u32_legacy",
                "ldg_ef_u2_sm80" if is_sm80 else "ldg_ef_u2_legacy",
                "f16_bits_to_f32",
                "sym64_swar_neg",
                "warp_sum_i32",
            ])
        elif quant == "trellis_2b":
            tags.extend(["dp4a_u8s8", "ldg_ef_u4_sm80" if is_sm80 else "ldg_ef_u4_legacy", "f16_bits_to_f32", "trellis_ring_base", "trellis_q3_op"])
        elif quant == "trellis_4b":
            tags.extend(["dp4a_u8s8", "ldg_ef_u4_sm80" if is_sm80 else "ldg_ef_u4_legacy", "f16_bits_to_f32", "trellis_ring_base", "trellis_q4_op"])
        elif quant == "trellis_8b_pair":
            tags.extend(["dp4a_s8", "ldg_ef_u4_sm80" if is_sm80 else "ldg_ef_u4_legacy", "f16_bits_to_f32", "trellis_ring_base", "trellis_q4_op"])

    elif op == "norm_quant":
        tags.append("warp_max_nonneg_sm80" if is_sm80 else "warp_max_nonneg_legacy")
        if epilogue == "fwht128_quant":
            tags.extend([
                "quant_pack_sum_sm80" if is_sm80 else "quant_pack_sum_legacy",
                "warp_sum_i32",
                "fwht128_warp",
            ])
        elif epilogue == "kronecker_fwht_quant":
            tags.extend([
                "quant_pack_sm80" if is_sm80 else "quant_pack_legacy",
                "fwht128_warp",
            ])
        else:
            tags.append("quant_pack_sm80" if is_sm80 else "quant_pack_legacy")
            if epilogue in ("rmsnorm_quant", "rmsnorm_fwht_quant"):
                tags.append("warp_sum_f32")
            if epilogue == "rmsnorm_fwht_quant":
                tags.append("fwht128_warp")
            if epilogue in ("swiglu_quant", "silu_quant"):
                tags.append("fast_silu_sm75" if is_sm75 else "fast_silu_legacy")

    elif op == "attn_decode":
        tags.extend([
            "dp4a_s8",
            "ldg_ef_u32_sm80" if is_sm80 else "ldg_ef_u32_legacy",
            "i2f_magic",
            "f16_bits_to_f32",
            "warp_sum_i32",
            "extract_s8_i2f",
        ])
        if quant == "k4v4_kv":
            tags.append("q4_swar_s8")

    elif op == "moe_route":
        if epilogue == "topk_softmax":
            tags.extend(["warp_sum_f32", "warp_max_f32"])
        elif epilogue == "topk_sigmoid":
            tags.append("fast_sigmoid_sm75" if is_sm75 else "fast_sigmoid_legacy")

    elif op == "lm_head_screen":
        tags.extend([
            "dp4a_s8",
            "ldg_ef_u4_sm80" if is_sm80 else "ldg_ef_u4_legacy",
            "i2f_magic",
            "f16_bits_to_f32",
        ])
        if quant == "q8_cert":
            tags.append("warp_sum_f32")
        else:
            tags.append("q4_swar_s8")

    elif op == "trellis_dp":
        if epilogue == "vabsdiff4_int":
            tags.append("vabsdiff4_sq_u8")

    elif engine == "swapab":
        tags.extend([
            "swizzle_xor",
            "cta_swizzle",
            "cp_async_base_sm80",
            "cp_async_l2_sm80",
            "ldmatrix_x4_sm75",
            "f16_bits_to_f32",
        ])
        if quant in ("trellis_2b", "trellis_4b"):
            tags.append("mma_imma_u8s8_sm80")
        else:
            tags.append("mma_imma_sm80")
        if out_epilogue == "fwht128_out":
            tags.append("fwht128_warp")
        if quant == "int8_g64":
            tags.append("i2f_magic")
        elif quant == "int4_g128":
            tags.append("q4_swar_s8")
        elif quant == "lut16":
            tags.append("table16_dec8")
        elif quant == "vq2d_dup8":
            tags.append("prmt_lo16")
        elif quant in ("sym64_12b", "sym64_16b"):
            tags.append("sym64_swar_neg")
        elif quant == "mxfp4_s3":
            tags.append("mxfp4_s3_s8")
        elif quant == "trellis_2b":
            tags.extend(["trellis_ring_base", "trellis_q3_op"])
        elif quant in ("trellis_4b", "trellis_8b_pair"):
            tags.extend(["trellis_ring_base", "trellis_q4_op"])

    else:  # classic imma
        tags.append("swizzle_xor")
        if is_sm80:
            tags.extend(["cp_async_base_sm80", "cp_async_cg16_sm80", "ldmatrix_x4_sm75", "ldmatrix_x2_sm75", "mma_imma_sm80"])
        else:
            tags.extend(["smem_addr_only", "ldmatrix_x1_sm75", "mma_imma_sm75"])
        if quant in ("q8_0p", "q4_0", "mxfp4"):
            tags.append("i2f_magic")
        if quant in ("q8_0p", "q4_0"):
            tags.append("f16_bits_to_f32")
        if quant == "q4_0":
            tags.append("q4_swar_s8")
        if quant == "mxfp4":
            tags.append("e8m0_to_f32")
            tags.append("mxfp4_raw4_s8")

    return tags


def _render_policy_struct(op: str, cand: dict[str, Any], struct_name: str) -> str:
    lines = [f"struct {struct_name} {{"]
    if op == "gemv":
        lines.extend([
            f"    static constexpr int kThreads = {cand['threads']};",
            f"    static constexpr int kMinCtas = {cand['min_ctas']};",
            f"    static constexpr int kQuantMode = {cand['quant_mode']};",
            f"    static constexpr int kRowsPerWarp = {cand['rows_per_warp']};",
            f"    static constexpr int kMaxRegs = {cand['max_regs']};",
        ])
    elif op == "norm_quant":
        lines.extend([
            f"    static constexpr int kThreads = {cand['threads']};",
            f"    static constexpr int kMinCtas = {cand['min_ctas']};",
            f"    static constexpr int kEpiMode = {cand['epi_mode']};",
            f"    static constexpr int kMaxRegs = {cand['max_regs']};",
        ])
    elif op == "attn_decode":
        lines.extend([
            f"    static constexpr int kThreads = {cand['threads']};",
            f"    static constexpr int kMinCtas = {cand['min_ctas']};",
            f"    static constexpr int kHeadDim = {cand['head_dim']};",
            f"    static constexpr int kQuantMode = {cand['quant_mode']};",
            f"    static constexpr int kMaxRegs = {cand['max_regs']};",
        ])
    elif op == "moe_route":
        lines.extend([
            f"    static constexpr int kThreads = {cand['threads']};",
            f"    static constexpr int kMinCtas = {cand['min_ctas']};",
            f"    static constexpr int kTopK = {cand['top_k']};",
            f"    static constexpr int kMoeMode = {cand['moe_mode']};",
            f"    static constexpr int kMaxRegs = {cand['max_regs']};",
        ])
    elif op == "lm_head_screen":
        lines.extend([
            f"    static constexpr int kThreads = {cand['threads']};",
            f"    static constexpr int kMinCtas = {cand['min_ctas']};",
            f"    static constexpr int kRowsPerCta = {cand['rows_per_cta']};",
            f"    static constexpr int kQuantMode = {cand['quant_mode']};",
            f"    static constexpr int kMaxRegs = {cand['max_regs']};",
        ])
    elif op == "trellis_dp":
        lines.extend([
            f"    static constexpr int kThreads = {cand['threads']};",
            f"    static constexpr int kMinCtas = {cand['min_ctas']};",
            f"    static constexpr int kStates = {cand['states']};",
            f"    static constexpr int kBranch = {cand['branch']};",
            f"    static constexpr int kBranchBits = {cand['branch_bits']};",
            f"    static constexpr int kSteps = {cand['steps']};",
            f"    static constexpr int kDpMode = {cand['dp_mode']};",
            f"    static constexpr int kMaxRegs = {cand['max_regs']};",
        ])
    else:  # imma
        lines.extend([
            f"    static constexpr int kBm = {cand['bm']};",
            f"    static constexpr int kBn = {cand['bn']};",
            f"    static constexpr int kBk = {cand['bk']};",
            f"    static constexpr int kStages = {cand['stages']};",
            f"    static constexpr int kWarpsM = {cand['warps_m']};",
            f"    static constexpr int kWarpsN = {cand['warps_n']};",
            f"    static constexpr int kThreads = {cand['threads']};",
            f"    static constexpr int kMinCtas = {cand['min_ctas']};",
            f"    static constexpr int kQuantMode = {cand['quant_mode']};",
            f"    static constexpr int kSwizzleShift = {cand['swizzle_shift']};",
            f"    static constexpr int kSwizzleMask = {cand['swizzle_mask']};",
            f"    static constexpr int kMaxRegs = {cand['max_regs']};",
        ])
        if cand.get("engine") == "swapab":
            lines.append(f"    static constexpr int kGroupM = {cand.get('group_m', 8)};")
    lines.append("};")
    return "\n".join(lines)


def _render_kernel_wrapper(
    op: str,
    sm_num: int,
    quant: str | None,
    epilogue: str | None,
    kernel_name: str,
    policy_struct: str,
    cand: dict[str, Any],
) -> str:
    lb = (
        f"__launch_bounds__(gpu_triage_cg::{policy_struct}::kThreads)"
        if cand.get("use_1arg_launch_bounds")
        else f"__launch_bounds__(gpu_triage_cg::{policy_struct}::kThreads, gpu_triage_cg::{policy_struct}::kMinCtas)"
    )
    if op == "gemv":
        rows_per_cta = (cand["threads"] // 32) * cand["rows_per_warp"]
        if quant in ("q8_0", "q8_0p", "q4_0", "mxfp4"):
            loader_fn = f"gemv_load_half_{quant}"
            return (
                f"// Launch geometry: grid = ((n_out + {rows_per_cta} - 1) / {rows_per_cta}, 1, 1), block = ({cand['threads']}, 1, 1)\n"
                f'extern "C" __global__ {lb} void {kernel_name}(\n'
                "    const void* __restrict__ w_data,\n"
                "    const void* __restrict__ w_scales,\n"
                "    const uint4* __restrict__ x_q_u4,\n"
                "    const float* __restrict__ x_scales,\n"
                "    // FP32_BOUNDARY(reason=host_boundary, proof=1D GEMV FP32 output vector [N] consumed by host/logits; 4*N bytes)\n"
                "    float* __restrict__ d_out,\n"
                "    int n_out,\n"
                "    int k_dim\n"
                ") {\n"
                f"    gpu_triage_cg::gemv_quant_impl<gpu_triage_cg::{policy_struct}, gpu_triage_cg::{loader_fn}>(\n"
                "        w_data, w_scales, x_q_u4, x_scales, d_out, n_out, k_dim\n"
                "    );\n"
                "}\n"
            )
        if quant == "int8_row":
            return (
                f"// Launch geometry: grid = ((n_out + {rows_per_cta} - 1) / {rows_per_cta}, 1, 1), block = ({cand['threads']}, 1, 1)\n"
                f'extern "C" __global__ {lb} void {kernel_name}(\n'
                "    const uint4* __restrict__ w_u4, const uint16_t* __restrict__ w_row_scales_f16,\n"
                "    const uint4* __restrict__ x_q_u4, const float* __restrict__ x_scale_row,\n"
                "    // FP32_BOUNDARY(reason=host_boundary, proof=1D GEMV FP32 output vector [N] consumed by host/logits; 4*N bytes)\n"
                "    float* __restrict__ d_out, int n_out, int k_dim\n"
                ") {\n"
                f"    gpu_triage_cg::gemv_int8_row_impl<gpu_triage_cg::{policy_struct}>(\n"
                "        w_u4, w_row_scales_f16, x_q_u4, x_scale_row, d_out, n_out, k_dim\n"
                "    );\n"
                "}\n"
            )
        if quant == "int8_g64":
            return (
                f"// Launch geometry: grid = ((n_out + {rows_per_cta} - 1) / {rows_per_cta}, 1, 1), block = ({cand['threads']}, 1, 1)\n"
                f'extern "C" __global__ {lb} void {kernel_name}(\n'
                "    const uint4* __restrict__ w_u4, const uint8_t* __restrict__ w_gsc_u8,\n"
                "    const uint16_t* __restrict__ w_row_scales_f16, const uint4* __restrict__ x_q_u4,\n"
                "    const float* __restrict__ x_scale_row,\n"
                "    // FP32_BOUNDARY(reason=host_boundary, proof=1D GEMV FP32 output vector [N] consumed by host/logits; 4*N bytes)\n"
                "    float* __restrict__ d_out, int n_out, int k_dim\n"
                ") {\n"
                f"    gpu_triage_cg::gemv_int8_g64_impl<gpu_triage_cg::{policy_struct}>(\n"
                "        w_u4, w_gsc_u8, w_row_scales_f16, x_q_u4, x_scale_row, d_out, n_out, k_dim\n"
                "    );\n"
                "}\n"
            )
        if quant == "int4_g128":
            return (
                f"// Launch geometry: grid = ((n_out + {rows_per_cta} - 1) / {rows_per_cta}, 1, 1), block = ({cand['threads']}, 1, 1)\n"
                f'extern "C" __global__ {lb} void {kernel_name}(\n'
                "    const uint4* __restrict__ w_q4_u4, const uint16_t* __restrict__ w_scales_f16,\n"
                "    const uint4* __restrict__ x_q_u4, const float* __restrict__ x_scale_row,\n"
                "    // FP32_BOUNDARY(reason=host_boundary, proof=1D GEMV FP32 output vector [N] consumed by host/logits; 4*N bytes)\n"
                "    float* __restrict__ d_out, int n_out, int k_dim\n"
                ") {\n"
                f"    gpu_triage_cg::gemv_int4_g128_impl<gpu_triage_cg::{policy_struct}>(\n"
                "        w_q4_u4, w_scales_f16, x_q_u4, x_scale_row, d_out, n_out, k_dim\n"
                "    );\n"
                "}\n"
            )
        if quant == "sym64_12b":
            return (
                f"// Launch geometry: grid = ((n_out + {rows_per_cta} - 1) / {rows_per_cta}, 1, 1), block = ({cand['threads']}, 1, 1)\n"
                f'extern "C" __global__ {lb} void {kernel_name}(\n'
                "    const uint2* __restrict__ w_lo8_u2, const uint32_t* __restrict__ w_hi4_u32,\n"
                "    const uint32_t* __restrict__ g_lut64, const uint16_t* __restrict__ w_row_scales_f16,\n"
                "    const uint4* __restrict__ x_q_u4, const float* __restrict__ x_scale_row,\n"
                "    // FP32_BOUNDARY(reason=host_boundary, proof=1D GEMV FP32 output vector [N] consumed by host/logits; 4*N bytes)\n"
                "    float* __restrict__ d_out, int n_out, int k_dim\n"
                ") {\n"
                f"    gpu_triage_cg::gemv_sym64_12b_impl<gpu_triage_cg::{policy_struct}>(\n"
                "        w_lo8_u2, w_hi4_u32, g_lut64, w_row_scales_f16, x_q_u4, x_scale_row, d_out, n_out, k_dim\n"
                "    );\n"
                "}\n"
            )
        if quant in ("lut16", "vq2d_dup4", "sym64_16b", "mxfp4_s3"):
            dec_ty = f"GemvDec_{quant}"
            return (
                f"// Launch geometry: grid = ((n_out + {rows_per_cta} - 1) / {rows_per_cta}, 1, 1), block = ({cand['threads']}, 1, 1)\n"
                f'extern "C" __global__ {lb} void {kernel_name}(\n'
                "    const uint4* __restrict__ w_q4_u4, const uint32_t* __restrict__ g_lut,\n"
                "    const uint8_t* __restrict__ e_off_u8, const uint16_t* __restrict__ w_row_scales_f16,\n"
                "    const uint4* __restrict__ x_q_u4, const float* __restrict__ x_scale_row,\n"
                "    // FP32_BOUNDARY(reason=host_boundary, proof=1D GEMV FP32 output vector [N] consumed by host/logits; 4*N bytes)\n"
                "    float* __restrict__ d_out, int n_out, int k_dim\n"
                ") {\n"
                f"    gpu_triage_cg::gemv_4b_codebook_impl<gpu_triage_cg::{policy_struct}, gpu_triage_cg::{dec_ty}>(\n"
                "        w_q4_u4, g_lut, e_off_u8, w_row_scales_f16, x_q_u4, x_scale_row, d_out, n_out, k_dim\n"
                "    );\n"
                "}\n"
            )
        # trellis_2b / trellis_4b / trellis_8b_pair
        tr_ty = f"GemvTr_{quant}"
        return (
            f"// Launch geometry: grid = ((n_out + 15) / 16, 1, 1), block = ({cand['threads']}, 1, 1)\n"
            f'extern "C" __global__ {lb} void {kernel_name}(\n'
            "    const uint4* __restrict__ w_tiles_u4, const uint16_t* __restrict__ w_row_scales_f16,\n"
            "    const uint4* __restrict__ x_q_u4, const float* __restrict__ x_scale_row,\n"
            "    const int32_t* __restrict__ x_sum_row,\n"
            "    // FP32_BOUNDARY(reason=host_boundary, proof=1D GEMV FP32 output vector [N] consumed by host/logits; 4*N bytes)\n"
            "    float* __restrict__ d_out, int n_out, int k_dim\n"
            ") {\n"
            f"    gpu_triage_cg::gemv_trellis_impl<gpu_triage_cg::{policy_struct}, gpu_triage_cg::{tr_ty}>(\n"
            "        w_tiles_u4, w_row_scales_f16, x_q_u4, x_scale_row, x_sum_row, d_out, n_out, k_dim\n"
            "    );\n"
            "}\n"
        )
    if op == "norm_quant":
        if epilogue == "fwht128_quant":
            return (
                f"// Launch geometry: grid = (n_rows, 1, 1), block = ({cand['threads']}, 1, 1)\n"
                f'extern "C" __global__ {lb} void {kernel_name}(\n'
                "    const float4* __restrict__ x_in, uint32_t* __restrict__ y_q_u32,\n"
                "    // FP32_BOUNDARY(reason=host_boundary, proof=1D per-row quantization scale vector [M] paired with packed int8x4 output; 4*M bytes)\n"
                "    float* __restrict__ y_scale, int32_t* __restrict__ y_sum, int n_rows, int d_dim\n"
                ") {\n"
                f"    gpu_triage_cg::fwht128_quant_1pass_impl<gpu_triage_cg::{policy_struct}>(\n"
                "        x_in, y_q_u32, y_scale, y_sum, n_rows, d_dim\n"
                "    );\n"
                "}\n"
            )
        if epilogue == "kronecker_fwht_quant":
            return (
                f"// Launch geometry: grid = (n_rows, 1, 1), block = ({cand['threads']}, 1, 1) | d_dim = kron_m * 128\n"
                f'extern "C" __global__ {lb} void {kernel_name}(\n'
                "    const float4* __restrict__ x_in, const float* __restrict__ q_mat,\n"
                "    uint32_t* __restrict__ y_q_u32,\n"
                "    // FP32_BOUNDARY(reason=host_boundary, proof=1D per-row quantization scale vector [M] paired with packed int8x4 output; 4*M bytes)\n"
                "    float* __restrict__ y_scale, int n_rows, int d_dim, int kron_m\n"
                ") {\n"
                f"    gpu_triage_cg::kronecker_fwht_quant_impl<gpu_triage_cg::{policy_struct}>(\n"
                "        x_in, q_mat, y_q_u32, y_scale, n_rows, d_dim, kron_m\n"
                "    );\n"
                "}\n"
            )
        epi_ty = f"EpiOp_{epilogue}"
        return (
            f"// Launch geometry: grid = (n_rows, 1, 1), block = ({cand['threads']}, 1, 1)\n"
            f'extern "C" __global__ {lb} void {kernel_name}(\n'
            "    const float4* __restrict__ x_in,\n"
            "    const float4* __restrict__ w_or_up,\n"
            "    uint32_t* __restrict__ y_q_u32,\n"
            "    // FP32_BOUNDARY(reason=host_boundary, proof=1D per-row quantization scale vector [M] paired with packed int8x4 output; 4*M bytes)\n"
            "    float* __restrict__ y_scale,\n"
            "    int n_rows,\n"
            "    int d_dim,\n"
            "    float eps\n"
            ") {\n"
            f"    gpu_triage_cg::norm_quant_epi_impl<gpu_triage_cg::{policy_struct}, gpu_triage_cg::{epi_ty}>(\n"
            "        x_in, w_or_up, y_q_u32, y_scale, n_rows, d_dim, eps\n"
            "    );\n"
            "}\n"
        )
    if op == "attn_decode":
        kv_fn = "attn_load_kv_q8" if quant == "q8_kv" else "attn_load_kv_k4v4"
        return (
            f"// Launch geometry: grid = (n_q_heads, 1, 1), block = ({cand['threads']}, 1, 1) | head_dim = {cand['head_dim']}\n"
            f'extern "C" __global__ {lb} void {kernel_name}(\n'
            "    const int32_t* __restrict__ q_q, const float* __restrict__ q_scales,\n"
            "    const void* __restrict__ k_data, const void* __restrict__ k_scales,\n"
            "    const void* __restrict__ v_data, const void* __restrict__ v_scales,\n"
            "    // FP32_BOUNDARY(reason=host_boundary, proof=Attention decode FP32 output [n_q_heads, head_dim] consumed by o_proj quant/host; 4*H*D bytes)\n"
            "    float* __restrict__ d_out, int n_q_heads, int n_kv_heads, int seq_len, float inv_sqrt_d\n"
            ") {\n"
            f"    gpu_triage_cg::attn_decode_impl<gpu_triage_cg::{policy_struct}, gpu_triage_cg::{kv_fn}>(\n"
            "        q_q, q_scales, k_data, k_scales, v_data, v_scales, d_out, n_q_heads, n_kv_heads, seq_len, inv_sqrt_d\n"
            "    );\n"
            "}\n"
        )
    if op == "moe_route":
        if epilogue == "route_dedup_ballot":
            return (
                f"// Launch geometry: grid = (1, 1, 1), block = ({cand['threads']}, 1, 1) | n_routes <= 32\n"
                f'extern "C" __global__ {lb} void {kernel_name}(\n'
                "    const int32_t* __restrict__ route_ids, int32_t* __restrict__ unique_experts,\n"
                "    int32_t* __restrict__ expert_counts, int32_t* __restrict__ unique_count, int n_routes\n"
                ") {\n"
                f"    gpu_triage_cg::moe_route_dedup_ballot_impl<gpu_triage_cg::{policy_struct}>(\n"
                "        route_ids, unique_experts, expert_counts, unique_count, n_routes\n"
                "    );\n"
                "}\n"
            )
        warps_per_cta = cand["threads"] // 32
        impl_fn = "moe_route_topk_softmax_impl" if epilogue == "topk_softmax" else "moe_route_topk_sigmoid_impl"
        return (
            f"// Launch geometry: grid = ((n_tokens + {warps_per_cta} - 1) / {warps_per_cta}, 1, 1), block = ({cand['threads']}, 1, 1) | top_k = {cand['top_k']}\n"
            f'extern "C" __global__ {lb} void {kernel_name}(\n'
            "    const float* __restrict__ logits, int32_t* __restrict__ out_ids,\n"
            "    // FP32_BOUNDARY(reason=host_boundary, proof=1D/compact MoE top-K router weights [n_tokens, kTopK] consumed by dispatch; 4*T*K bytes)\n"
            "    float* __restrict__ out_weights, int n_tokens, int n_experts\n"
            ") {\n"
            f"    gpu_triage_cg::{impl_fn}<gpu_triage_cg::{policy_struct}>(\n"
            "        logits, out_ids, out_weights, n_tokens, n_experts\n"
            "    );\n"
            "}\n"
        )
    if op == "lm_head_screen":
        if quant == "q8_cert":
            return (
                f"// Launch geometry: grid = ((vocab_size + {cand['rows_per_cta']} - 1) / {cand['rows_per_cta']}, 1, 1), block = ({cand['threads']}, 1, 1)\n"
                f'extern "C" __global__ {lb} void {kernel_name}(\n'
                "    const uint4* __restrict__ w_q_u4, const uint16_t* __restrict__ w_scales_f16,\n"
                "    const float* __restrict__ w_row_bound, const uint4* __restrict__ x_q_u4,\n"
                "    const float* __restrict__ x_scales, const float* __restrict__ seed_best_ptr,\n"
                "    // FP32_BOUNDARY(reason=host_boundary, proof=1D per-CTA best vocab logit [gridDim.x] for deterministic stage-2 argmax; 4*G bytes)\n"
                "    float* __restrict__ out_cta_val, int32_t* __restrict__ out_cta_idx, int vocab_size, int k_dim, float x_norm\n"
                ") {\n"
                f"    gpu_triage_cg::lm_head_q8_cert_impl<gpu_triage_cg::{policy_struct}>(\n"
                "        w_q_u4, w_scales_f16, w_row_bound, x_q_u4, x_scales, seed_best_ptr, out_cta_val, out_cta_idx, vocab_size, k_dim, x_norm\n"
                "    );\n"
                "}\n"
            )
        return (
            f"// Launch geometry: grid = ((vocab_size + {cand['threads']} - 1) / {cand['threads']}, 1, 1), block = ({cand['threads']}, 1, 1) | FlatK16B [K/32, V]\n"
            f'extern "C" __global__ {lb} void {kernel_name}(\n'
            "    const uint4* __restrict__ w_msb4_u4, const uint16_t* __restrict__ w_scales_f16,\n"
            "    const float* __restrict__ w_resid_bound, const uint4* __restrict__ x_q_u4,\n"
            "    const float* __restrict__ x_scales, const float* __restrict__ seed_best_ptr,\n"
            "    uint32_t* __restrict__ out_keep_bits, int vocab_size, int k_dim, float x_norm\n"
            ") {\n"
            f"    gpu_triage_cg::lm_head_bitplane_screen_impl<gpu_triage_cg::{policy_struct}>(\n"
            "        w_msb4_u4, w_scales_f16, w_resid_bound, x_q_u4, x_scales, seed_best_ptr, out_keep_bits, vocab_size, k_dim, x_norm\n"
            "    );\n"
            "}\n"
        )
    if op == "trellis_dp":
        if epilogue == "vabsdiff4_int":
            return (
                f"// Launch geometry: grid = (n_tiles, 1, 1), block = ({cand['threads']}, 1, 1) | states={cand['states']} steps={cand['steps']}\n"
                f'extern "C" __global__ {lb} void {kernel_name}(\n'
                "    const uint32_t* __restrict__ target_u8x4, const uint32_t* __restrict__ codebook_u8x4,\n"
                "    uint32_t* __restrict__ out_codes, uint32_t* __restrict__ out_err_u32, int n_tiles\n"
                ") {\n"
                f"    gpu_triage_cg::trellis_dp_vabsdiff4_int_impl<gpu_triage_cg::{policy_struct}>(\n"
                "        target_u8x4, codebook_u8x4, out_codes, out_err_u32, n_tiles\n"
                "    );\n"
                "}\n"
            )
        return (
            f"// Launch geometry: grid = (n_tiles, 1, 1), block = ({cand['threads']}, 1, 1) | states={cand['states']} steps={cand['steps']}\n"
            f'extern "C" __global__ {lb} void {kernel_name}(\n'
            "    const float4* __restrict__ target_tiles, const float4* __restrict__ codebook_f4,\n"
            "    uint32_t* __restrict__ out_codes,\n"
            "    // FP32_BOUNDARY(reason=host_boundary, proof=1D per-tile final best Viterbi MSE [n_tiles] consumed by host/solver; 4*T bytes)\n"
            "    float* __restrict__ out_mse, int n_tiles\n"
            ") {\n"
            f"    gpu_triage_cg::trellis_dp_prmt_fp32_impl<gpu_triage_cg::{policy_struct}>(\n"
            "        target_tiles, codebook_f4, out_codes, out_mse, n_tiles\n"
            "    );\n"
            "}\n"
        )
    # imma
    if cand.get("engine") == "swapab":
        w_ty = f"SwapW_{quant}"
        oe = cand.get("out_epilogue") or "plain"
        epi_ty = "SwapEpi_fwht128_out" if oe == "fwht128_out" else "SwapEpi_plain"
        return (
            f"// Launch geometry: grid = ((n_dim + {cand['bn']} - 1) / {cand['bn']}, (m_dim + {cand['bm']} - 1) / {cand['bm']}, 1), block = ({cand['threads']}, 1, 1)\n"
            f'extern "C" __global__ {lb} void {kernel_name}(\n'
            "    const uint4* __restrict__ x_u4,\n"
            "    const void* __restrict__ w_raw,\n"
            "    const uint32_t* __restrict__ g_lut,\n"
            "    const void* __restrict__ w_aux,\n"
            "    const float* __restrict__ scale_a,\n"
            "    const int32_t* __restrict__ x_sum,\n"
            "    const uint16_t* __restrict__ scale_b_f16,\n"
            "    const float* __restrict__ res_in,\n"
            "    // FP32_BOUNDARY(reason=host_boundary, proof=GEMM FP32 output matrix [M, N] consumed by host/downstream consumer; 4*M*N bytes)\n"
            "    float* __restrict__ d_c,\n"
            "    float mix_scale,\n"
            "    int m_dim,\n"
            "    int n_dim,\n"
            "    int k_dim\n"
            ") {\n"
            f"    gpu_triage_cg::imma_swapab_sm80_impl<gpu_triage_cg::{policy_struct}, gpu_triage_cg::{w_ty}, gpu_triage_cg::{epi_ty}>(\n"
            "        x_u4, w_raw, g_lut, w_aux, scale_a, x_sum, scale_b_f16, res_in, d_c, mix_scale, m_dim, n_dim, k_dim\n"
            "    );\n"
            "}\n"
        )
    is_sm80 = sm_num >= 80
    impl_fn = "imma_gemm_sm80_impl" if is_sm80 else "imma_gemm_sm75_impl"
    if quant in ("int8", "q8_0p"):
        stager_ty = "ImmaBStager_u4_sm80" if is_sm80 else "ImmaBStager_u4_sm75"
    elif quant == "q4_0":
        stager_ty = "ImmaBStager_q4_0"
    else:
        stager_ty = "ImmaBStager_mxfp4"
    scaler_ty = (
        "ImmaScaler_int8" if quant == "int8" else ("ImmaScaler_e8m0_k32" if quant == "mxfp4" else "ImmaScaler_f16_k32")
    )
    return (
        f"// Launch geometry: grid = ((n_dim + {cand['bn']} - 1) / {cand['bn']}, (m_dim + {cand['bm']} - 1) / {cand['bm']}, 1), block = ({cand['threads']}, 1, 1)\n"
        f'extern "C" __global__ {lb} void {kernel_name}(\n'
        "    const uint4* __restrict__ a_u4,\n"
        "    const void* __restrict__ b_raw,\n"
        "    const float* __restrict__ scale_a,\n"
        "    const void* __restrict__ scale_b,\n"
        "    // FP32_BOUNDARY(reason=host_boundary, proof=GEMM FP32 output matrix [M, N] consumed by host/downstream consumer; 4*M*N bytes)\n"
        "    float* __restrict__ d_c,\n"
        "    int m_dim,\n"
        "    int n_dim,\n"
        "    int k_dim\n"
        ") {\n"
        f"    gpu_triage_cg::{impl_fn}<gpu_triage_cg::{policy_struct}, gpu_triage_cg::{stager_ty}, gpu_triage_cg::{scaler_ty}>(\n"
        "        a_u4, b_raw, scale_a, scale_b, d_c, m_dim, n_dim, k_dim\n"
        "    );\n"
        "}\n"
    )


_CG_PRIM_BLOCK_RE = re.compile(
    r"//\s*@cg:prim:begin\s+([A-Za-z0-9_]+)\s*\n(.*?)//\s*@cg:prim:end\s+\1\b",
    re.S,
)
_CG_SEC_BLOCK_RE = re.compile(
    r"//\s*@cg:sec:begin\s+([A-Za-z0-9_.:-]+)\s*\n(.*?)//\s*@cg:sec:end\s+\1\b",
    re.S,
)


def _select_section_specs(plan: dict[str, Any], cand: dict[str, Any]) -> list[tuple[str, str]]:
    """Return ordered `(skel_filename, section_tag)` pairs required for `(plan, cand)`."""
    op = plan["op"]
    sm_num = int(plan["sm_num"])
    quant = plan.get("quant")
    epilogue = plan.get("epilogue")
    engine = cand.get("engine")
    out_epi = cand.get("out_epilogue") or plan.get("out_epilogue")
    if op == "gemv":
        f = "skel_gemv_quant.cuh"
        if quant in ("q8_0", "q8_0p", "q4_0", "mxfp4"):
            return [(f, "gemv_half_struct"), (f, f"gemv_loader_{quant}"), (f, "gemv_core")]
        if quant in ("int8_row", "int8_g64", "int4_g128", "sym64_12b"):
            return [(f, f"gemv_{quant}")]
        if quant in ("lut16", "vq2d_dup4", "sym64_16b", "mxfp4_s3"):
            return [(f, "gemv_dec_base"), (f, f"gemv_dec_{quant}"), (f, "gemv_4b_codebook_core")]
        return [(f, f"gemv_tr_{quant}"), (f, "gemv_trellis_core")]
    if op == "norm_quant":
        f = "skel_norm_quant_epi.cuh"
        if epilogue in ("fwht128_quant", "kronecker_fwht_quant"):
            return [(f, f"epi_{epilogue}")]
        return [(f, f"epi_{epilogue}"), (f, "epi_core")]
    if op == "attn_decode":
        f = "skel_attn_decode.cuh"
        kv_sec = "attn_kv_q8" if quant == "q8_kv" else "attn_kv_k4v4"
        return [(f, "attn_kv_struct"), (f, kv_sec), (f, "attn_core")]
    if op == "moe_route":
        return [("skel_moe_route.cuh", f"moe_{epilogue}")]
    if op == "lm_head_screen":
        return [("skel_lm_head_screen.cuh", f"lm_head_{quant}")]
    if op == "trellis_dp":
        return [("skel_trellis_dp.cuh", f"trellis_dp_{epilogue}")]
    if engine == "swapab":
        f = "skel_imma_swapab.cuh"
        specs: list[tuple[str, str]] = [(f, "swapab_stage_x"), (f, "swapab_w_base")]
        if quant in ("int8", "int8_g64"):
            specs.append((f, "swapab_w8_base"))
        elif quant in ("int4_g128", "lut16", "vq2d_dup8", "sym64_16b", "mxfp4_s3"):
            specs.append((f, "swapab_stage_w4"))
        elif quant in ("trellis_2b", "trellis_4b", "trellis_8b_pair"):
            specs.append((f, "swapab_trellis_base"))
        specs.append((f, f"swapab_w_{quant}"))
        specs.append((f, "swapab_epi_fwht128" if out_epi == "fwht128_out" else "swapab_epi_plain"))
        specs.append((f, "swapab_core"))
        return specs
    f = "skel_imma_gemm.cuh"
    is_sm80 = sm_num >= 80
    specs = [(f, "imma_stage_u4_sm80" if is_sm80 else "imma_stage_u4_sm75")]
    if quant in ("int8", "q8_0p"):
        specs.append((f, "imma_b_u4_sm80" if is_sm80 else "imma_b_u4_sm75"))
    elif quant == "q4_0":
        specs.extend([(f, "imma_b_subbyte_loop"), (f, "imma_b_q4")])
    else:
        specs.extend([(f, "imma_b_subbyte_loop"), (f, "imma_b_mxfp4")])
    scaler_sec = (
        "imma_scaler_int8"
        if quant == "int8"
        else ("imma_scaler_e8m0_k32" if quant == "mxfp4" else "imma_scaler_f16_k32")
    )
    specs.append((f, scaler_sec))
    specs.append((f, "imma_sm80" if is_sm80 else "imma_sm75"))
    return specs


_SHARED_POLICY_TEMPLATES: dict[str, str] = {
    "imma": (
        "template <int Bm, int Bn, int Bk, int St, int Wm, int Wn, int Th, int Mc, int Qm, int Ss, int Sm, int Mr, int Gm>\n"
        "struct ImmaPolicy {\n"
        "    static constexpr int kBm = Bm, kBn = Bn, kBk = Bk, kStages = St, kWarpsM = Wm, kWarpsN = Wn;\n"
        "    static constexpr int kThreads = Th, kMinCtas = Mc, kQuantMode = Qm, kSwizzleShift = Ss, kSwizzleMask = Sm, kMaxRegs = Mr, kGroupM = Gm;\n"
        "};"
    ),
    "gemv": (
        "template <int Th, int Mc, int Qm, int Rpw, int Mr>\n"
        "struct GemvPolicy {\n"
        "    static constexpr int kThreads = Th, kMinCtas = Mc, kQuantMode = Qm, kRowsPerWarp = Rpw, kMaxRegs = Mr;\n"
        "};"
    ),
}


def _render_compact_policy_alias(op: str, cand: dict[str, Any], struct_name: str) -> tuple[str | None, str]:
    """Return `(optional_policy_template_key, 1-line using alias)` for zero-clone `--shared-header` multi-kernel projects."""
    if op == "imma":
        alias = (
            f"using {struct_name} = ImmaPolicy<{cand['bm']}, {cand['bn']}, {cand['bk']}, {cand['stages']}, "
            f"{cand['warps_m']}, {cand['warps_n']}, {cand['threads']}, {cand['min_ctas']}, {cand['quant_mode']}, "
            f"{cand['swizzle_shift']}, {cand['swizzle_mask']}, {cand['max_regs']}, {cand.get('group_m', 1)}>;"
        )
        return "imma", alias
    if op == "gemv":
        alias = (
            f"using {struct_name} = GemvPolicy<{cand['threads']}, {cand['min_ctas']}, "
            f"{cand['quant_mode']}, {cand['rows_per_warp']}, {cand['max_regs']}>;"
        )
        return "gemv", alias
    return None, _render_policy_struct(op, cand, struct_name)


def render_shared_header_and_kernel(
    *,
    plan: dict[str, Any],
    cand: dict[str, Any],
    kernel_name: str,
    shared_header_inc: str,
    existing_header_text: str | None = None,
) -> tuple[str, str]:
    """Idempotently merge ONLY used `__device__ __forceinline__` helpers into a shared `.cuh` and emit thin `.cu`."""
    op = plan["op"]
    sm = plan["sm"]
    sm_num = int(plan["sm_num"])
    quant = plan.get("quant")
    epilogue = plan.get("epilogue")
    engine = cand.get("engine")
    out_epi = cand.get("out_epilogue") or plan.get("out_epilogue")
    policy_struct = f"Policy_{kernel_name}"

    prim_blocks = _load_tagged_blocks(TEMPLATES_DIR / "arch_primitives.cuh", _PRIM_BLOCK_RE)
    req_prims = _select_primitive_tags(op, quant, epilogue, sm_num, engine=engine, out_epilogue=out_epi)
    req_secs = _select_section_specs(plan, cand)
    sec_cache: dict[str, dict[str, str]] = {}

    merged_prims: dict[str, str] = {}
    merged_secs: dict[str, str] = {}
    if existing_header_text:
        for m in _CG_PRIM_BLOCK_RE.finditer(existing_header_text):
            merged_prims[m.group(1)] = m.group(2).strip("\n")
        for m in _CG_SEC_BLOCK_RE.finditer(existing_header_text):
            merged_secs[m.group(1)] = m.group(2).strip("\n")

    for t in req_prims:
        if t not in merged_prims:
            merged_prims[t] = prim_blocks[t]
    for skel_f, sec_t in req_secs:
        key = f"{skel_f}:{sec_t}"
        if key not in merged_secs:
            if skel_f not in sec_cache:
                sec_cache[skel_f] = _load_tagged_blocks(TEMPLATES_DIR / skel_f, _SECTION_BLOCK_RE)
            merged_secs[key] = sec_cache[skel_f][sec_t]

    pol_tpl_key, pol_decl = _render_compact_policy_alias(op, cand, policy_struct)
    if pol_tpl_key is not None:
        pkey = f"policy:{pol_tpl_key}"
        if pkey not in merged_secs:
            merged_secs[pkey] = _SHARED_POLICY_TEMPLATES[pol_tpl_key]

    hdr_chunks: list[str] = [
        "#pragma once",
        f"// Auto-merged project-local header-only `__device__ __forceinline__` helpers for `gpu_diag.py codegen` (target={sm}).",
        "// Contains ONLY the exact union of primitives & skeletons used by kernels in this project (0 dead helpers, 0 clones, 0 CALL overhead).",
        "#include <cstdint>",
        "",
        "namespace gpu_triage_cg {",
        "",
    ]
    for t, body in merged_prims.items():
        hdr_chunks.append(f"// @cg:prim:begin {t}\n{body}\n// @cg:prim:end {t}\n")
    for k, body in merged_secs.items():
        hdr_chunks.append(f"// @cg:sec:begin {k}\n{body}\n// @cg:sec:end {k}\n")
    hdr_chunks.append("}  // namespace gpu_triage_cg\n")
    header_src = "\n".join(hdr_chunks)

    mode_desc = quant if op in ("gemv", "imma", "attn_decode", "lm_head_screen") else epilogue
    kernel_src = (
        f"// Generated by gpu_diag.py codegen | op={op} mode={mode_desc} target={sm} candidate={cand['name']}\n"
        f"// Policy: threads={cand['threads']} max_regs={cand['max_regs']} min_ctas={cand['min_ctas']} "
        f"smem={cand['static_smem_bytes']}B (+{cand['reserved_smem_bytes']}B reserved) "
        f"est_occ={cand['est_occupancy_pct']}% ({cand['est_ctas_per_sm']} CTA/SM)\n"
        "// Shared header-only `__device__ __forceinline__` helpers -> 0 clones across multi-kernel projects, 0 CALL.REL.NOINC.\n\n"
        "#include <cstdint>\n"
        f'#include "{shared_header_inc}"\n\n'
        "namespace gpu_triage_cg {\n"
        + pol_decl
        + "\n}  // namespace gpu_triage_cg\n\n"
        + _render_kernel_wrapper(op, sm_num, quant, epilogue, kernel_name, policy_struct, cand)
    )
    return header_src, kernel_src


def render_kernel_source(
    *,
    plan: dict[str, Any],
    cand: dict[str, Any],
    kernel_name: str,
    standalone: bool = True,
) -> str:
    """Assemble clean CUDA source for `(plan, cand)` in standalone or include mode."""
    op = plan["op"]
    sm = plan["sm"]
    sm_num = int(plan["sm_num"])
    quant = plan.get("quant")
    epilogue = plan.get("epilogue")
    policy_struct = f"Policy_{kernel_name}"

    mode_desc = quant if op in ("gemv", "imma", "attn_decode", "lm_head_screen") else epilogue
    header = (
        f"// Generated by gpu_diag.py codegen | op={op} mode={mode_desc} target={sm} candidate={cand['name']}\n"
        f"// Policy: threads={cand['threads']} max_regs={cand['max_regs']} min_ctas={cand['min_ctas']} "
        f"smem={cand['static_smem_bytes']}B (+{cand['reserved_smem_bytes']}B reserved) "
        f"est_occ={cand['est_occupancy_pct']}% ({cand['est_ctas_per_sm']} CTA/SM)\n"
        "// Target-specific ISA primitives (no arch ifdefs), zero FP16/BF16 intermediates, verified against ptxas/faial/audit/hygiene.\n\n"
        "#include <cstdint>\n\n"
    )

    prim_blocks = _load_tagged_blocks(TEMPLATES_DIR / "arch_primitives.cuh", _PRIM_BLOCK_RE)
    engine = cand.get("engine")
    out_epi = cand.get("out_epilogue") or plan.get("out_epilogue")
    if not standalone:
        skel_hdr = {
            "gemv": "skel_gemv_quant.cuh",
            "norm_quant": "skel_norm_quant_epi.cuh",
            "imma": "skel_imma_swapab.cuh" if engine == "swapab" else "skel_imma_gemm.cuh",
            "attn_decode": "skel_attn_decode.cuh",
            "moe_route": "skel_moe_route.cuh",
            "lm_head_screen": "skel_lm_head_screen.cuh",
            "trellis_dp": "skel_trellis_dp.cuh",
        }[op]
        is_sm80 = sm_num >= 80
        is_sm75 = sm_num >= 75
        if op == "gemv":
            tags = [
                "dp4a_s8", "dp4a_u8s8", "i2f_magic", "warp_sum_f32", "warp_sum_i32",
                "ldg_ef_u32_sm80" if is_sm80 else "ldg_ef_u32_legacy",
                "ldg_ef_u4_sm80" if is_sm80 else "ldg_ef_u4_legacy",
                "ldg_ef_u2_sm80" if is_sm80 else "ldg_ef_u2_legacy",
                "f16_bits_to_f32", "e8m0_to_f32", "q4_swar_s8", "mxfp4_raw4_s8",
                "mxfp4_s3_s8", "prmt_lo16", "table16_dec8", "sym64_swar_neg",
                "trellis_ring_base", "trellis_q3_op", "trellis_q4_op",
            ]
        elif op == "norm_quant":
            tags = [
                "warp_sum_f32", "warp_sum_i32",
                "warp_max_nonneg_sm80" if is_sm80 else "warp_max_nonneg_legacy",
                "quant_pack_sm80" if is_sm80 else "quant_pack_legacy",
                "quant_pack_sum_sm80" if is_sm80 else "quant_pack_sum_legacy",
                "fwht128_warp",
                "fast_silu_sm75" if is_sm75 else "fast_silu_legacy",
            ]
        elif op == "attn_decode":
            tags = [
                "dp4a_s8", "ldg_ef_u32_sm80" if is_sm80 else "ldg_ef_u32_legacy",
                "i2f_magic", "f16_bits_to_f32", "warp_sum_i32", "extract_s8_i2f", "q4_swar_s8",
            ]
        elif op == "moe_route":
            tags = [
                "warp_sum_f32", "warp_max_f32",
                "fast_sigmoid_sm75" if is_sm75 else "fast_sigmoid_legacy",
            ]
        elif op == "lm_head_screen":
            tags = [
                "dp4a_s8", "ldg_ef_u4_sm80" if is_sm80 else "ldg_ef_u4_legacy",
                "i2f_magic", "f16_bits_to_f32", "warp_sum_f32", "q4_swar_s8",
            ]
        elif op == "trellis_dp":
            tags = ["vabsdiff4_sq_u8"]
        elif engine == "swapab":
            tags = [
                "swizzle_xor", "cta_swizzle", "cp_async_base_sm80", "cp_async_l2_sm80",
                "ldmatrix_x4_sm75", "mma_imma_sm80", "mma_imma_u8s8_sm80",
                "i2f_magic", "f16_bits_to_f32", "q4_swar_s8", "mxfp4_s3_s8",
                "prmt_lo16", "table16_dec8", "sym64_swar_neg", "trellis_ring_base",
                "trellis_q3_op", "trellis_q4_op", "fwht128_warp",
            ]
        else:
            tags = [
                "swizzle_xor", "i2f_magic", "f16_bits_to_f32", "e8m0_to_f32", "q4_swar_s8", "mxfp4_raw4_s8",
                "cp_async_base_sm80", "cp_async_cg16_sm80", "ldmatrix_x4_sm75", "ldmatrix_x2_sm75",
                "ldmatrix_x1_sm75", "mma_imma_sm80", "mma_imma_sm75",
            ]
        prim_src = "\n\n".join(prim_blocks[t] for t in tags)
        return (
            header
            + "namespace gpu_triage_cg {\n\n"
            + prim_src
            + "\n\n"
            + _render_policy_struct(op, cand, policy_struct)
            + "\n\n}  // namespace gpu_triage_cg\n\n"
            + f'#include "{skel_hdr}"\n\n'
            + _render_kernel_wrapper(op, sm_num, quant, epilogue, kernel_name, policy_struct, cand)
        )

    # Standalone single-file emission: minimal primitives + ONLY the active mode's traits & skeleton -> 0 dead helpers, 0 clones
    tags = _select_primitive_tags(op, quant, epilogue, sm_num, engine=engine, out_epilogue=out_epi)
    prim_src = "\n\n".join(prim_blocks[t] for t in tags)

    sec_cache: dict[str, dict[str, str]] = {}
    skel_parts: list[str] = []
    for skel_f, sec_t in _select_section_specs(plan, cand):
        if skel_f not in sec_cache:
            sec_cache[skel_f] = _load_tagged_blocks(TEMPLATES_DIR / skel_f, _SECTION_BLOCK_RE)
        skel_parts.append(sec_cache[skel_f][sec_t])
    skel_body = "\n\n".join(skel_parts)

    body_parts = [p for p in (prim_src, skel_body, _render_policy_struct(op, cand, policy_struct)) if p]
    return (
        header
        + "namespace gpu_triage_cg {\n\n"
        + "\n\n".join(body_parts)
        + "\n\n}  // namespace gpu_triage_cg\n\n"
        + _render_kernel_wrapper(op, sm_num, quant, epilogue, kernel_name, policy_struct, cand)
    )


def _compile_cubin_for_audit(
    source_path: Path,
    *,
    arch: str,
    max_regs: int,
    include_dirs: list[Path],
    work_dir: Path,
    timeout_secs: int = 120,
) -> tuple[Path | None, str | None]:
    """Compile a single cubin for `audit --strict-int` using the same host -> docker chain as `ptxas-matrix`."""
    out_cubin = work_dir / f"audit_{arch}.cubin"
    flags = [
        "-cubin", "-O3", "-std=c++20", "--use_fast_math",
        f"-arch={arch}",
        f"-maxrregcount={max_regs}",
    ]
    for inc in include_dirs:
        flags.extend(["-I", str(inc)])
    flags.extend([str(source_path.resolve()), "-o", str(out_cubin)])

    host_nvcc = find_nvidia_bin_optional("nvcc")
    host_supported = _host_nvcc_supported_archs(host_nvcc) if host_nvcc else None
    if host_nvcc and host_supported is not None and _arch_supported_by_host(arch, host_supported):
        res = run_cmd([host_nvcc, *flags], timeout=timeout_secs)
        if res.returncode == 0 and out_cubin.is_file():
            return out_cubin, None
        return None, (res.stderr or res.stdout or "").strip()[:300]

    target_kind = "cuda-legacy" if arch in LEGACY_RUNGS else "cuda-modern"
    img = CUDA_LEGACY_IMAGE_DEFAULT if target_kind == "cuda-legacy" else CUDA_MODERN_IMAGE_DEFAULT
    exec_tmp = work_dir / "tmp"
    exec_tmp.mkdir(parents=True, exist_ok=True)
    ro_paths = [source_path.parent.resolve(), *[d.resolve() for d in include_dirs]]
    with acquire_docker_session(
        target_kind,
        image=img,
        required_paths=[*ro_paths, work_dir],
        rw_paths=[work_dir],
        ro_paths=ro_paths,
        reuse_mode=None,
        auto_build=None,
    ) as sess:
        res = run_in_docker_session(sess, "/usr/local/cuda/bin/nvcc", flags, timeout=timeout_secs, env={"TMPDIR": str(exec_tmp)})
        if res.returncode == 0 and out_cubin.is_file():
            return out_cubin, None
        return None, (res.stderr or res.stdout or "").strip()[:300]


def _verify_candidate(
    *,
    source_text: str,
    plan: dict[str, Any],
    cand: dict[str, Any],
    standalone: bool,
    strict_mufu: bool = False,
) -> dict[str, Any]:
    """Run closed-loop verification (hygiene + ptxas-matrix + audit + faial) on one candidate."""
    t0 = time.monotonic()
    work_dir = Path(tempfile.mkdtemp(prefix="gd_codegen_", dir=str(get_work_tmp_root())))
    inc_dirs = [] if standalone else [TEMPLATES_DIR]
    try:
        cand_path = work_dir / f"{plan['kernel_name']}.cu"
        cand_path.write_text(source_text, encoding="utf-8")

        failures: list[str] = []
        notes: list[str] = []

        # 1. Hygiene (--strict: LOC, ASCII, __CUDA_ARCH__, SYNC-01..07, dead helpers, jscpd clones, Pure-INT source)
        hyg = run_hygiene(
            [cand_path],
            audit_fn=audit_binary_and_sources,
            check_duplicates=True,
            check_dead_helpers=True,
            check_naming=True,
        )
        hyg_passed = bool(hyg.get("passed"))
        if not hyg_passed:
            for v in (hyg.get("violations") or [])[:5]:
                if v.get("severity") == "HIGH":
                    failures.append(f"HYGIENE:{v['rule']}@{v['line']}: {v['snippet'][:120]}")

        # 2. ptxas-matrix (target SM, max_regs, 0 B STACK, 0 spills, 0 STL/LDL, 0 CALL, 0 warnings)
        ptx = run_ptxas_matrix(
            cand_path,
            archs=[plan["sm"]],
            include_dirs=inc_dirs,
            max_regs=cand["max_regs"],
            block_threads=cand["threads"],
            use_fast_math=True,
        )
        ptx_passed = bool(ptx.get("passed"))
        ptx_row = (ptx.get("rows") or [{}])[0]
        if not ptx_passed:
            for fl in (ptx.get("failures") or [])[:4]:
                failures.append(f"PTXAS: {fl[:160]}")

        # 3. Binary + Source Audit (--strict-int)
        aud_summary: dict[str, Any] = {}
        aud_passed = False
        if ptx_passed:
            cubin_path, comp_err = _compile_cubin_for_audit(
                cand_path,
                arch=plan["sm"],
                max_regs=cand["max_regs"],
                include_dirs=inc_dirs,
                work_dir=work_dir,
            )
            if cubin_path is not None:
                aud = audit_binary_and_sources(cubin_path, [cand_path])
                aud_summary = dict(aud.get("summary") or {})
                aud_passed = bool(aud.get("pure_int_gate_passed"))
                if not aud_passed:
                    failures.append(
                        f"AUDIT_PURE_INT: spills={aud_summary.get('binary_spill_count')} "
                        f"fp_err={aud_summary.get('fp_materialization_error_count')} "
                        f"smem_fp={aud_summary.get('smem_fp_tile_error_count')}"
                    )
                if int(aud_summary.get("imad_wide_hi_warning_count") or 0) > 0:
                    aud_passed = False
                    failures.append(f"AUDIT_IMAD_WIDE_HI: count={aud_summary.get('imad_wide_hi_warning_count')}")
                if int(aud_summary.get("smem_byte_wide_warning_count") or 0) > 0:
                    aud_passed = False
                    failures.append(f"AUDIT_SMEM_BYTE_WIDE: count={aud_summary.get('smem_byte_wide_warning_count')}")
                n_mufu = int(aud_summary.get("mufu_offload_warning_count") or 0)
                if n_mufu > 0:
                    if strict_mufu:
                        aud_passed = False
                        failures.append(f"AUDIT_MUFU_OFFLOAD: count={n_mufu}")
                    else:
                        notes.append(f"audit_mufu_advisory={n_mufu} (expected for intentional MUFU.TANH/RSQ activations)")
            else:
                failures.append(f"AUDIT_CUBIN_COMPILE_FAILED: {comp_err}")
        else:
            notes.append("audit skipped because ptxas-matrix failed")

        # 4. Formal static verification via Faial (`--mode all --strict-cost`)
        faial_summary: dict[str, Any] = {}
        faial_passed = False
        if ptx_passed:
            op_name = plan["op"]
            if op_name == "gemv":
                fai_params = [f"n_out={plan.get('n_dim') or 1024}", f"k_dim={plan.get('k_dim') or 1024}"]
            elif op_name == "norm_quant":
                if plan.get("epilogue") == "kronecker_fwht_quant":
                    d_v = plan.get("k_dim") or 768
                    fai_params = [f"n_rows={plan.get('m_dim') or 64}", f"d_dim={d_v}", f"kron_m={max(1, d_v // 128)}"]
                else:
                    fai_params = [f"n_rows={plan.get('m_dim') or 64}", f"d_dim={plan.get('k_dim') or 1024}"]
            elif op_name == "trellis_dp":
                fai_params = [f"n_tiles={plan.get('m_dim') or 64}"]
            elif op_name == "attn_decode":
                fai_params = [
                    "n_q_heads=32",
                    "n_kv_heads=8",
                    f"seq_len={plan.get('k_dim') or 1024}",
                ]
            elif op_name == "moe_route":
                if plan.get("epilogue") == "route_dedup_ballot":
                    fai_params = [f"n_routes={plan.get('m_dim') or 16}"]
                else:
                    fai_params = [
                        f"n_tokens={plan.get('m_dim') or 32}",
                        f"n_experts={plan.get('n_dim') or 64}",
                    ]
            elif op_name == "lm_head_screen":
                fai_params = [
                    f"vocab_size={plan.get('n_dim') or 32768}",
                    f"k_dim={plan.get('k_dim') or 1024}",
                ]
            else:
                fai_params = [
                    f"m_dim={plan.get('m_dim') or 256}",
                    f"n_dim={plan.get('n_dim') or 1024}",
                    f"k_dim={plan.get('k_dim') or 1024}",
                ]
            fai = run_faial(
                cand_path,
                mode="all",
                block_dim=cand["threads"],
                arch=plan["sm"],
                include_dirs=inc_dirs,
                params=fai_params,
                strict_cost=True,
            )
            faial_passed = bool(fai.get("passed")) and int(fai.get("cost_warning_count") or 0) == 0
            drf_v = (fai.get("drf") or {}).get("verdict")
            bc_d = (fai.get("cost") or {}).get("bc") or {}
            ua_d = (fai.get("cost") or {}).get("ua") or {}
            faial_summary = {
                "passed": faial_passed,
                "drf": drf_v,
                "bc_verdict": bc_d.get("verdict"),
                "bc_max": bc_d.get("max_numeric_cost"),
                "ua_verdict": ua_d.get("verdict"),
                "cost_warnings": list(fai.get("cost_warnings") or []),
            }
            if not faial_passed:
                for fl in (fai.get("failures") or [])[:4]:
                    failures.append(f"FAIAL: {fl[:160]}")
                for cw in (fai.get("cost_warnings") or [])[:4]:
                    failures.append(f"FAIAL_COST: {cw[:160]}")
        else:
            notes.append("faial skipped because ptxas-matrix failed")

        passed = hyg_passed and ptx_passed and aud_passed and faial_passed and len(failures) == 0
        return {
            "candidate": cand["name"],
            "policy": cand,
            "passed": passed,
            "elapsed_ms": int((time.monotonic() - t0) * 1000),
            "hygiene": {
                "passed": hyg_passed,
                "dead_helpers": int((hyg.get("dead_helpers_report") or {}).get("dead_count") or 0),
                "clones": int((hyg.get("duplicates") or {}).get("clones") or 0),
                "naming_recommendations": int((hyg.get("naming_recommendations") or {}).get("count") or 0),
            },
            "ptxas": {
                "passed": ptx_passed,
                "regs": ptx_row.get("regs"),
                "stack_bytes": ptx_row.get("stack_bytes"),
                "spill_stores": ptx_row.get("spill_stores"),
                "spill_loads": ptx_row.get("spill_loads"),
                "static_smem_bytes": ptx_row.get("static_smem_bytes"),
                "ctas_per_sm": ptx_row.get("ctas_per_sm"),
                "occupancy_pct": ptx_row.get("occupancy_pct"),
                "sass_inst_count": ptx_row.get("sass_inst_count"),
            },
            "audit": {
                "passed": aud_passed,
                "pure_int_gate_passed": bool(aud_summary) and aud_passed,
                "imad_wide_hi": int(aud_summary.get("imad_wide_hi_warning_count") or 0),
                "mufu_offload": int(aud_summary.get("mufu_offload_warning_count") or 0),
                "smem_byte_wide": int(aud_summary.get("smem_byte_wide_warning_count") or 0),
            },
            "faial": faial_summary,
            "notes": notes,
            "failures": failures,
        }
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


def run_codegen(
    *,
    op: str,
    sm: str,
    quant: str | None = None,
    epilogue: str | None = None,
    out_epilogue: str | None = None,
    group_m: int | None = None,
    states: int | None = None,
    steps: int | None = None,
    m_dim: int | None = None,
    n_dim: int | None = None,
    k_dim: int | None = None,
    head_dim: int | None = None,
    top_k: int | None = None,
    max_regs: int | None = None,
    threads: int | None = None,
    max_smem_kb: float | None = None,
    min_ctas: int | None = None,
    kernel_name: str | None = None,
    out_path: Path | None = None,
    shared_header_path: Path | None = None,
    emit_bench_path: Path | None = None,
    standalone: bool = True,
    verify: bool = True,
    max_candidates: int = 3,
) -> dict[str, Any]:
    """Synthesize, assemble, and optionally auto-verify a target-SM CUDA kernel."""
    t0 = time.monotonic()
    plan = synthesize_policies(
        op=op,
        sm=sm,
        quant=quant,
        epilogue=epilogue,
        out_epilogue=out_epilogue,
        group_m=group_m,
        states=states,
        steps=steps,
        m_dim=m_dim,
        n_dim=n_dim,
        k_dim=k_dim,
        head_dim=head_dim,
        top_k=top_k,
        max_regs=max_regs,
        threads=threads,
        max_smem_kb=max_smem_kb,
        min_ctas=min_ctas,
        max_candidates=max_candidates,
    )
    eff_kname = (kernel_name or plan["kernel_name"]).strip()
    if not re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", eff_kname):
        raise ValueError(f"Invalid `--name` `{eff_kname}` (must be a valid C++ identifier).")
    plan["kernel_name"] = eff_kname
    plan["m_dim"] = m_dim
    plan["n_dim"] = n_dim
    plan["k_dim"] = k_dim

    attempts: list[dict[str, Any]] = []
    selected_cand: dict[str, Any] | None = None
    selected_src: str | None = None

    if not verify:
        selected_cand = plan["candidates"][0]
        selected_src = render_kernel_source(
            plan=plan, cand=selected_cand, kernel_name=eff_kname, standalone=standalone
        )
    else:
        for cand in plan["candidates"]:
            src = render_kernel_source(
                plan=plan, cand=cand, kernel_name=eff_kname, standalone=standalone
            )
            vres = _verify_candidate(
                source_text=src, plan=plan, cand=cand, standalone=standalone
            )
            attempts.append(vres)
            if vres["passed"]:
                selected_cand = cand
                selected_src = src
                break

    passed = (selected_cand is not None) if verify else True
    written_path: str | None = None
    shared_hdr_written_path: str | None = None
    bench_written_path: str | None = None
    final_kernel_src = selected_src

    if passed and selected_cand is not None and selected_src is not None and shared_header_path is not None:
        shared_header_path.parent.mkdir(parents=True, exist_ok=True)
        existing_hdr = shared_header_path.read_text(encoding="utf-8") if shared_header_path.is_file() else None
        if out_path is not None:
            try:
                hdr_inc = str(shared_header_path.resolve().relative_to(out_path.resolve().parent))
            except ValueError:
                hdr_inc = str(shared_header_path.resolve())
        else:
            hdr_inc = shared_header_path.name
        hdr_src, thin_kernel_src = render_shared_header_and_kernel(
            plan=plan,
            cand=selected_cand,
            kernel_name=eff_kname,
            shared_header_inc=hdr_inc,
            existing_header_text=existing_hdr,
        )
        shared_header_path.write_text(hdr_src, encoding="utf-8")
        shared_hdr_written_path = str(shared_header_path)
        final_kernel_src = thin_kernel_src

    if passed and final_kernel_src is not None and out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(final_kernel_src, encoding="utf-8")
        written_path = str(out_path)
    if passed and selected_cand is not None and final_kernel_src is not None and emit_bench_path is not None:
        emit_bench_path.parent.mkdir(parents=True, exist_ok=True)
        inc_name: str | None = None
        if out_path is not None:
            try:
                inc_name = str(out_path.resolve().relative_to(emit_bench_path.resolve().parent))
            except ValueError:
                inc_name = str(out_path.resolve())
        bench_src = render_bench_harness(
            plan=plan,
            cand=selected_cand,
            kernel_name=eff_kname,
            kernel_include_name=inc_name,
            bench_filename=emit_bench_path.name,
            inline_kernel_src=(None if inc_name else final_kernel_src),
        )
        emit_bench_path.write_text(bench_src, encoding="utf-8")
        bench_written_path = str(emit_bench_path)

    return {
        "kind": "codegen",
        "passed": passed,
        "verified": verify,
        "standalone": standalone and (shared_header_path is None),
        "op": plan["op"],
        "sm": plan["sm"],
        "rung": plan["rung"],
        "quant": plan["quant"],
        "epilogue": plan["epilogue"],
        "out_epilogue": plan.get("out_epilogue"),
        "kernel_name": eff_kname,
        "out_path": written_path,
        "shared_header_path": shared_hdr_written_path,
        "bench_path": bench_written_path,
        "elapsed_ms": int((time.monotonic() - t0) * 1000),
        "warnings": list(plan["warnings"]),
        "selected_policy": selected_cand,
        "attempts": attempts,
        "source_lines": len(final_kernel_src.splitlines()) if final_kernel_src else 0,
        "source_preview": final_kernel_src if (out_path is None and final_kernel_src is not None) else None,
    }

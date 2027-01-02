"""Dispatcher for `extern "C" __global__` wrapper emission across all codegen ops."""
from __future__ import annotations

from typing import Any

from .wrappers_core import render_core_wrapper
from .wrappers_gemm import render_gemm_wrapper
from .wrappers_ops import render_ops_wrapper


def _render_kernel_wrapper(
    op: str,
    sm_num: int,
    quant: str | None,
    epilogue: str | None,
    kernel_name: str,
    policy_struct: str,
    cand: dict[str, Any],
    plan: dict[str, Any] | None = None,
) -> str:
    pinfo = plan or {}
    io_dtype = str(cand.get("io_dtype") or pinfo.get("io_dtype") or "fp32")
    kv_pack = str(cand.get("kv_pack") or pinfo.get("kv_pack") or "planar")
    scale_fmt = str(cand.get("scale_fmt") or pinfo.get("scale_fmt") or ("f16" if quant in ("q8_kv", "k4v4_kv") else "ue8m7"))
    fast_exp = str(cand.get("fast_exp") or pinfo.get("fast_exp") or "hw_ex2")
    anti_licm = bool(cand.get("anti_licm") or pinfo.get("anti_licm"))
    split_active = bool(pinfo.get("split_active"))
    use_dm_ptr = bool(pinfo.get("d_m_ptr"))
    dm_param = ",\n    const int* __restrict__ d_m_ptr" if use_dm_ptr else ""
    dm_arg = "d_m_ptr" if use_dm_ptr else "nullptr"
    dm_tpl = "true" if use_dm_ptr else "false"
    lb = (
        f"__launch_bounds__(gpu_triage_cg::{policy_struct}::kThreads)"
        if cand.get("use_1arg_launch_bounds")
        else f"__launch_bounds__(gpu_triage_cg::{policy_struct}::kThreads, gpu_triage_cg::{policy_struct}::kMinCtas)"
    )
    out = render_ops_wrapper(
        op, sm_num, quant, epilogue, kernel_name, policy_struct, cand,
        pinfo=pinfo, split_active=split_active, lb=lb,
    )
    if out is not None:
        return out
    out = render_core_wrapper(
        op, sm_num, quant, epilogue, kernel_name, policy_struct, cand,
        pinfo=pinfo, io_dtype=io_dtype, kv_pack=kv_pack, scale_fmt=scale_fmt,
        fast_exp=fast_exp, split_active=split_active, lb=lb,
    )
    if out is not None:
        return out
    return render_gemm_wrapper(
        op, sm_num, quant, kernel_name, policy_struct, cand,
        pinfo=pinfo, io_dtype=io_dtype, anti_licm=anti_licm, split_active=split_active,
        dm_param=dm_param, dm_arg=dm_arg, dm_tpl=dm_tpl, lb=lb,
    )

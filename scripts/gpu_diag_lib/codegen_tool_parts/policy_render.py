"""C++ `Policy_*` struct rendering for `codegen_tool` backed by `templates/runtime/policy_struct.hpp.tmpl`."""
from __future__ import annotations

from typing import Any

from .constants import load_runtime_tmpl_sections, subst_tmpl

_TMPL = load_runtime_tmpl_sections("policy_struct.hpp.tmpl")
_GENERIC_POLICY_OPS = frozenset({
    "repack",
    "rung_isa",
    "attn_verify",
    "gdn_ssm",
    "moe_gemm",
    "train_bwd",
    "train_opt",
    "sublayer_l2",
    "embed",
    "sample",
    "spec_ctrl",
    "vision",
    "collective",
    "dequant_tile",
    "block_ldlq",
})


def _emit_int(field: str, value: Any) -> str:
    return subst_tmpl(_TMPL["field_int"], {"FIELD": field, "VALUE": value}).rstrip("\n")


def _emit_bool(field: str, value: Any) -> str:
    return subst_tmpl(_TMPL["field_bool"], {"FIELD": field, "VALUE": "true" if value else "false"}).rstrip("\n")


def load_policy_templates() -> dict[str, str]:
    """Return all compact `Cg*Policy` template definitions keyed without the `tpl_` prefix."""
    return {k[4:]: v.rstrip("\n") for k, v in _TMPL.items() if k.startswith("tpl_")}


def policy_template_keys_for_ops(ops: set[str]) -> list[str]:
    """Return ordered compact policy template keys needed by a set of ops."""
    want: list[str] = []

    def _add(k: str) -> None:
        if k not in want:
            want.append(k)

    for op in sorted(ops):
        if op == "gemv":
            _add("gemv")
            _add("gemv_bc")
        elif op == "norm_quant":
            _add("norm")
            _add("norm_kv")
        elif op == "attn_decode":
            _add("attn_decode")
        elif op == "attn_prefill":
            _add("attn_prefill")
            _add("attn_prefill_imma")
        elif op == "moe_route":
            _add("moe_route")
        elif op == "lm_head_screen":
            _add("lm_head")
        elif op == "attn_verify":
            _add("attn_verify")
        elif op == "gdn_ssm":
            _add("gdn")
        elif op == "moe_gemm":
            _add("moe_gemm")
        elif op == "trellis_dp":
            _add("trellis")
        elif op in _GENERIC_POLICY_OPS:
            _add("generic")
        elif op == "imma_s4":
            _add("generic")
            _add("imma")
            _add("imma_lut")
        else:
            _add("imma")
            _add("imma_lut")
    return want


def render_policy_alias(op: str, cand: dict[str, Any], struct_name: str) -> tuple[str, str]:
    """Return `(policy_template_key, 1-line using alias)` for zero-clone multi-variant / multi-kernel TUs."""
    if op == "gemv":
        base = f"{cand['threads']}, {cand['min_ctas']}, {cand['quant_mode']}, {cand['rows_per_warp']}, {cand['max_regs']}"
        if "broadcast_hdr" in cand:
            bc = "true" if cand["broadcast_hdr"] else "false"
            return "gemv_bc", f"using {struct_name} = GemvBcastPolicy<{base}, {bc}>;"
        return "gemv", f"using {struct_name} = GemvPolicy<{base}>;"
    if op == "norm_quant":
        base = f"{cand['threads']}, {cand['min_ctas']}, {cand['epi_mode']}, {cand['max_regs']}"
        if "head_dim" in cand:
            ext = (
                f"{int(cand['head_dim'])}, {int(cand.get('page_tokens', 32))}, "
                f"{int(cand.get('use_paged_4k', 0))}, {int(cand.get('fwht_mode', 0))}, {int(cand.get('use_lloyd_max', 0))}"
            )
            return "norm_kv", f"using {struct_name} = NormKvPolicy<{base}, {ext}>;"
        return "norm", f"using {struct_name} = NormPolicy<{base}>;"
    if op == "attn_decode":
        args = (
            f"{cand['threads']}, {cand['min_ctas']}, {cand['head_dim']}, "
            f"{cand.get('page_tokens', 32)}, {cand['quant_mode']}, {cand['max_regs']}"
        )
        return "attn_decode", f"using {struct_name} = AttnDecodePolicy<{args}>;"
    if op == "moe_route":
        args = f"{cand['threads']}, {cand['min_ctas']}, {cand['top_k']}, {cand['moe_mode']}, {cand['max_regs']}"
        return "moe_route", f"using {struct_name} = MoeRoutePolicy<{args}>;"
    if op == "lm_head_screen":
        args = f"{cand['threads']}, {cand['min_ctas']}, {cand['rows_per_cta']}, {cand['quant_mode']}, {cand['max_regs']}"
        return "lm_head", f"using {struct_name} = LmHeadPolicy<{args}>;"
    if op == "attn_prefill":
        base = f"{cand['threads']}, {cand['min_ctas']}, {int(cand.get('head_dim', 64))}, {cand['quant_mode']}, {cand['max_regs']}"
        tk = int(cand.get("tile_kv", 64))
        hw = "true" if cand.get("use_hw_ex2", True) else "false"
        if "use_imma" in cand:
            ui = "true" if cand["use_imma"] else "false"
            return "attn_prefill_imma", f"using {struct_name} = AttnPrefillImmaPolicy<{base}, {ui}, {tk}, {hw}>;"
        return "attn_prefill", f"using {struct_name} = AttnPrefillPolicy<{base}, {tk}, {hw}>;"
    if op in _GENERIC_POLICY_OPS:
        base = f"{cand['threads']}, {cand['min_ctas']}, {cand['quant_mode']}, {cand['max_regs']}"
        if op == "attn_verify":
            ext = (
                f"{int(cand.get('bmma_mode', 0))}, {int(cand.get('head_dim', 0))}, "
                f"{int(cand.get('page_tokens', 32))}, {int(cand.get('use_paged_4k', 0))}, {int(cand.get('part_mode', 0))}"
            )
            return "attn_verify", f"using {struct_name} = AttnVerifyPolicy<{base}, {ext}>;"
        if op == "gdn_ssm":
            return "gdn", f"using {struct_name} = GdnPolicy<{base}, {int(cand.get('dk_group', 1))}, {int(cand.get('slots_per_thr', 64))}>;"
        if op == "moe_gemm":
            return "moe_gemm", f"using {struct_name} = MoeGemmPolicy<{base}, {int(cand.get('use_imma', 0))}>;"
        return "generic", f"using {struct_name} = GenericPolicy<{base}>;"
    if op == "trellis_dp":
        args = (
            f"{cand['threads']}, {cand['min_ctas']}, {cand['states']}, {cand['branch']}, {cand['branch_bits']}, "
            f"{cand['steps']}, {cand['dp_mode']}, {int(cand.get('sm_num', 89))}, {cand['max_regs']}"
        )
        return "trellis", f"using {struct_name} = TrellisPolicy<{args}>;"
    if op == "imma_s4" and cand.get("engine") == "imma_s4_sm75":
        args = f"{cand['threads']}, {cand['min_ctas']}, {cand['quant_mode']}, {cand['max_regs']}"
        return "generic", f"using {struct_name} = GenericPolicy<{args}>;"
    gm = cand.get("group_m", 8) if cand.get("engine") in ("swapab", "imma_s4", "planar_imma") else cand.get("group_m", 1)
    base = (
        f"{cand['bm']}, {cand['bn']}, {cand['bk']}, {cand['stages']}, "
        f"{cand['warps_m']}, {cand['warps_n']}, {cand['threads']}, {cand['min_ctas']}, {cand['quant_mode']}, "
        f"{cand['swizzle_shift']}, {cand['swizzle_mask']}, {cand['max_regs']}, {gm}"
    )
    if "lut_mode" in cand or "unroll_sb" in cand:
        lm = int(cand.get("lut_mode", 0))
        us = "true" if cand.get("unroll_sb", False) else "false"
        return "imma_lut", f"using {struct_name} = ImmaLutPolicy<{base}, {lm}, {us}>;"
    return "imma", f"using {struct_name} = ImmaPolicy<{base}>;"


def _render_policy_struct(op: str, cand: dict[str, Any], struct_name: str) -> str:
    lines = [subst_tmpl(_TMPL["struct_open"], {"STRUCT_NAME": struct_name}).rstrip("\n")]
    if op == "gemv":
        for f, k in (
            ("kThreads", "threads"), ("kMinCtas", "min_ctas"), ("kQuantMode", "quant_mode"),
            ("kRowsPerWarp", "rows_per_warp"), ("kMaxRegs", "max_regs"),
        ):
            lines.append(_emit_int(f, cand[k]))
        if "broadcast_hdr" in cand:
            lines.append(_emit_bool("kBroadcastHdr", cand["broadcast_hdr"]))
    elif op == "norm_quant":
        for f, k in (("kThreads", "threads"), ("kMinCtas", "min_ctas"), ("kEpiMode", "epi_mode"), ("kMaxRegs", "max_regs")):
            lines.append(_emit_int(f, cand[k]))
        if "head_dim" in cand:
            lines.extend([
                _emit_int("kHeadDim", int(cand["head_dim"])),
                _emit_int("kPageTokens", int(cand.get("page_tokens", 32))),
                _emit_int("kUsePaged4k", int(cand.get("use_paged_4k", 0))),
                _emit_int("kFwhtMode", int(cand.get("fwht_mode", 0))),
                _emit_int("kUseLloydMax", int(cand.get("use_lloyd_max", 0))),
            ])
    elif op == "attn_decode":
        lines.extend([
            _emit_int("kThreads", cand["threads"]),
            _emit_int("kMinCtas", cand["min_ctas"]),
            _emit_int("kHeadDim", cand["head_dim"]),
            _emit_int("kPageTokens", cand.get("page_tokens", 32)),
            _emit_int("kQuantMode", cand["quant_mode"]),
            _emit_int("kMaxRegs", cand["max_regs"]),
        ])
    elif op == "moe_route":
        for f, k in (("kThreads", "threads"), ("kMinCtas", "min_ctas"), ("kTopK", "top_k"), ("kMoeMode", "moe_mode"), ("kMaxRegs", "max_regs")):
            lines.append(_emit_int(f, cand[k]))
    elif op == "lm_head_screen":
        for f, k in (("kThreads", "threads"), ("kMinCtas", "min_ctas"), ("kRowsPerCta", "rows_per_cta"), ("kQuantMode", "quant_mode"), ("kMaxRegs", "max_regs")):
            lines.append(_emit_int(f, cand[k]))
    elif op == "attn_prefill":
        lines.extend([
            _emit_int("kThreads", cand["threads"]),
            _emit_int("kMinCtas", cand["min_ctas"]),
            _emit_int("kHeadDim", int(cand.get("head_dim", 64))),
            _emit_int("kTileKv", int(cand.get("tile_kv", 32))),
            _emit_bool("kUseHwEx2", str(cand.get("fast_exp") or "hw_ex2") != "cody_waite"),
            _emit_int("kQuantMode", cand["quant_mode"]),
            _emit_int("kMaxRegs", cand["max_regs"]),
        ])
        if "use_imma" in cand:
            lines.append(_emit_bool("kUseImma", cand["use_imma"]))
    elif op in _GENERIC_POLICY_OPS:
        for f, k in (("kThreads", "threads"), ("kMinCtas", "min_ctas"), ("kQuantMode", "quant_mode"), ("kMaxRegs", "max_regs")):
            lines.append(_emit_int(f, cand[k]))
        if op == "attn_verify":
            lines.append(_emit_int("kBmmaMode", int(cand.get("bmma_mode", 0))))
            if "head_dim" in cand:
                lines.append(_emit_int("kHeadDim", int(cand["head_dim"])))
                lines.append(_emit_int("kPageTokens", int(cand.get("page_tokens", 32))))
            if "use_paged_4k" in cand:
                lines.append(_emit_int("kUsePaged4k", int(cand["use_paged_4k"])))
                lines.append(_emit_int("kPartMode", int(cand.get("part_mode", 0))))
        elif op == "gdn_ssm":
            lines.append(_emit_int("kDkGroup", int(cand.get("dk_group", 1))))
            lines.append(_emit_int("kSlotsPerThr", int(cand.get("slots_per_thr", 64))))
        elif op == "moe_gemm":
            lines.append(_emit_int("kUseImma", int(cand.get("use_imma", 0))))
    elif op == "trellis_dp":
        lines.extend([
            _emit_int("kThreads", cand["threads"]),
            _emit_int("kMinCtas", cand["min_ctas"]),
            _emit_int("kStates", cand["states"]),
            _emit_int("kBranch", cand["branch"]),
            _emit_int("kBranchBits", cand["branch_bits"]),
            _emit_int("kSteps", cand["steps"]),
            _emit_int("kDpMode", cand["dp_mode"]),
            _emit_int("kSmNum", int(cand.get("sm_num", 89))),
            _emit_int("kMaxRegs", cand["max_regs"]),
        ])
    elif op == "imma_s4" and cand.get("engine") == "imma_s4_sm75":
        for f, k in (("kThreads", "threads"), ("kMinCtas", "min_ctas"), ("kQuantMode", "quant_mode"), ("kMaxRegs", "max_regs")):
            lines.append(_emit_int(f, cand[k]))
    else:
        for f, k in (
            ("kBm", "bm"), ("kBn", "bn"), ("kBk", "bk"), ("kStages", "stages"),
            ("kWarpsM", "warps_m"), ("kWarpsN", "warps_n"), ("kThreads", "threads"),
            ("kMinCtas", "min_ctas"), ("kQuantMode", "quant_mode"),
            ("kSwizzleShift", "swizzle_shift"), ("kSwizzleMask", "swizzle_mask"), ("kMaxRegs", "max_regs"),
        ):
            lines.append(_emit_int(f, cand[k]))
        if cand.get("engine") in ("swapab", "imma_s4", "planar_imma", "classic", "mxfp4_swapab"):
            lines.append(_emit_int("kGroupM", cand.get("group_m", 8)))
        if "lut_mode" in cand:
            lines.append(_emit_int("kLutMode", int(cand["lut_mode"])))
        if "unroll_sb" in cand:
            lines.append(_emit_bool("kUnrollSb", cand["unroll_sb"]))
    lines.append(_TMPL["struct_close"].rstrip("\n"))
    return "\n".join(lines)

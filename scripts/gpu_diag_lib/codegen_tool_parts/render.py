"""Standalone and shared-header `.cu`/`.cuh` assembly for `codegen_tool`."""
from __future__ import annotations

import re
from functools import lru_cache
from typing import Any

from ..codegen_codec_registry import render_cg_ring_abi_h
from ..config_loader import load_kernel_wiring_cfg
from .constants import (
    _CG_PRIM_BLOCK_RE,
    _CG_SEC_BLOCK_RE,
    _PRIM_BLOCK_RE,
    _SECTION_BLOCK_RE,
    _SHARED_POLICY_TEMPLATES,
    TEMPLATES_DIR,
    _load_tagged_blocks,
    _render_compact_policy_alias,
)
from .policy_render import _render_policy_struct
from .primitives import _select_primitive_tags, expand_prim_deps
from .sections import _select_section_specs
from .wrappers import _render_kernel_wrapper

_KW = load_kernel_wiring_cfg()
_OP_DEFAULT_CUH: dict[str, str] = {str(k): str(v) for k, v in _KW["op_default_cuh"].items()}
_DIRECT_ROUTES: dict[str, dict[str, Any]] = _KW["direct_routes"]

# Prerequisite skeleton headers required when whole `.cuh` files are `#include`d in `--include-mode`.
_SKEL_INCLUDE_DEPS: dict[str, tuple[str, ...]] = {
    "skel_attn_mla_swa.cuh": ("skel_attn_decode.cuh",),
    "skel_attn_verify_prefill.cuh": ("skel_attn_decode.cuh",),
    "skel_dp4a_legacy.cuh": ("skel_attn_decode.cuh",),
    "skel_kv_producer.cuh": ("skel_attn_decode.cuh",),
    "skel_repack.cuh": ("skel_attn_decode.cuh",),
    "skel_graph_sublayer.cuh": ("skel_norm_quant_epi.cuh",),
    "skel_lm_head_screen.cuh": ("skel_gemv_quant.cuh",),
    "skel_imma_s4.cuh": ("skel_imma_swapab.cuh",),
    "skel_gguf_quants.cuh": ("skel_imma_swapab.cuh",),
    "skel_exl3_fitq2.cuh": ("skel_gemv_quant.cuh", "skel_imma_swapab.cuh"),
    "skel_dequant_tile.cuh": ("skel_gguf_quants.cuh", "skel_nvfp4_fp8.cuh", "skel_exl3_fitq2.cuh"),
    "skel_encode_lattice_scalar.cuh": ("skel_dequant_tile.cuh",),
    "skel_requant_runtime.cuh": ("skel_dequant_tile.cuh", "skel_encode_lattice_scalar.cuh"),
}

_IDENT_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\b")
_CPP_CMT_RE = re.compile(r"//[^\n]*|/\*[\s\S]*?\*/")
_PRIM_SM_SUFFIX_RE = re.compile(r"_sm(\d+)$")


@lru_cache(maxsize=1)
def _prim_symbol_index() -> dict[str, tuple[str, ...]]:
    """Map every symbol defined in `arch_primitives.cuh` to its owning `@prim` tag(s)."""
    prim_blocks = _load_tagged_blocks(TEMPLATES_DIR / "arch_primitives.cuh", _PRIM_BLOCK_RE)
    sym_map: dict[str, list[str]] = {}
    for tag, body in prim_blocks.items():
        clean = _CPP_CMT_RE.sub("", body)
        for fn in re.findall(r"(?:__device__|static)\s+[^\n;{}]*?\b([A-Za-z_][A-Za-z0-9_]*)\s*(?:<[^>]*>)?\s*\(", clean):
            sym_map.setdefault(fn, [])
            if tag not in sym_map[fn]:
                sym_map[fn].append(tag)
        for st in re.findall(r"\b(?:struct|using)\s+([A-Za-z_][A-Za-z0-9_]*)\b", clean):
            sym_map.setdefault(st, [])
            if tag not in sym_map[st]:
                sym_map[st].append(tag)
        for mac in re.findall(r"(?m)^\s*#\s*define\s+([A-Za-z_][A-Za-z0-9_]*)\b", clean):
            sym_map.setdefault(mac, [])
            if tag not in sym_map[mac]:
                sym_map[mac].append(tag)
    return {k: tuple(v) for k, v in sym_map.items()}


def _expand_skel_includes(seed_headers: list[str]) -> list[str]:
    ordered: list[str] = []
    seen: set[str] = set()

    def _visit(hdr: str) -> None:
        if hdr in seen:
            return
        seen.add(hdr)
        for dep in _SKEL_INCLUDE_DEPS.get(hdr, ()):
            _visit(dep)
        ordered.append(hdr)

    for hdr in seed_headers:
        _visit(hdr)
    return ordered


def _pick_prim_tag_for_sm(tags: tuple[str, ...], sm_num: int, tokens: set[str]) -> str:
    if len(tags) == 1:
        return tags[0]
    if "quant_pack_e4m3_legacy" in tags and "f32_to_e4m3_byte_legacy" in tokens:
        return "quant_pack_e4m3_legacy"
    if set(tags) == {"cp_async_base_sm80", "smem_addr_only"}:
        if sm_num >= 80 and ("cp_async_commit" in tokens or "cp_async_wait_group" in tokens):
            return "cp_async_base_sm80"
        return "smem_addr_only"
    sm_cands: list[tuple[int, str]] = []
    legacy: str | None = None
    for t in tags:
        m = _PRIM_SM_SUFFIX_RE.search(t)
        if m:
            sm_cands.append((int(m.group(1)), t))
        elif t.endswith("_legacy"):
            legacy = t
    eligible = [pair for pair in sm_cands if pair[0] <= sm_num]
    if eligible:
        eligible.sort(key=lambda pair: pair[0], reverse=True)
        return eligible[0][1]
    if legacy is not None:
        return legacy
    return tags[0]


def _resolve_include_mode_prims(
    inc_files: list[str],
    wrapper_src: str,
    sm_num: int,
    base_tags: list[str],
) -> list[str]:
    sym_idx = _prim_symbol_index()
    chunks = [_CPP_CMT_RE.sub("", (TEMPLATES_DIR / f).read_text(encoding="utf-8")) for f in inc_files]
    chunks.append(_CPP_CMT_RE.sub("", wrapper_src))
    tokens = set(_IDENT_RE.findall("\n".join(chunks)))
    tag_to_fam: dict[str, tuple[str, ...]] = {}
    for cands in sym_idx.values():
        if len(cands) > 1:
            for t in cands:
                tag_to_fam[t] = cands
    raw_tags: list[str] = []
    seen: set[str] = set()

    def _add(tag: str) -> None:
        fam = tag_to_fam.get(tag)
        if fam is not None:
            tag = _pick_prim_tag_for_sm(fam, sm_num, tokens)
        if tag not in seen:
            seen.add(tag)
            raw_tags.append(tag)

    for bt in base_tags:
        _add(bt)
    for tok in sorted(tokens):
        cands = sym_idx.get(tok)
        if not cands:
            continue
        _add(_pick_prim_tag_for_sm(cands, sm_num, tokens))
    expanded = expand_prim_deps(raw_tags, sm_num=sm_num)
    deduped: list[str] = []
    seen_out: set[str] = set()
    for t in expanded:
        fam = tag_to_fam.get(t)
        chosen = _pick_prim_tag_for_sm(fam, sm_num, tokens) if fam is not None else t
        if chosen not in seen_out:
            seen_out.add(chosen)
            deduped.append(chosen)
    return deduped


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
    req_prims = _select_primitive_tags(
        op, quant, epilogue, sm_num,
        engine=engine,
        out_epilogue=out_epi,
        io_dtype=str(cand.get("io_dtype") or plan.get("io_dtype") or "fp32"),
        part_dtype=(str(plan.get("part_dtype") or "fp32") if plan.get("split_active") else "fp32"),
        scale_fmt=cand.get("scale_fmt") or plan.get("scale_fmt"),
        fast_exp=cand.get("fast_exp") or plan.get("fast_exp"),
        anti_licm=bool(cand.get("anti_licm") or plan.get("anti_licm")),
        bmma_hw=bool(cand.get("bmma_hw")),
        streamk=(plan.get("split_k_mode") == "streamk"),
        split_active=bool(plan.get("split_active")),
        cand=cand,
    )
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

    has_ring_sec = any(k.startswith("skel_autonomous_ring.cuh:") for k in merged_secs)
    hdr_chunks: list[str] = [
        "#pragma once",
        f"// Auto-merged project-local header-only `__device__ __forceinline__` helpers for `gpu_diag.py codegen` (target={sm}).",
        "// Contains ONLY the exact union of primitives & skeletons used by kernels in this project (0 dead helpers, 0 clones, 0 CALL overhead).",
        "#include <cstdint>",
        "",
        *( [render_cg_ring_abi_h().rstrip("\n"), ""] if has_ring_sec else [] ),
        "namespace gpu_triage_cg {",
        "",
    ]
    for t, body in merged_prims.items():
        hdr_chunks.append(f"// @cg:prim:begin {t}\n{body}\n// @cg:prim:end {t}\n")
    for k, body in merged_secs.items():
        hdr_chunks.append(f"// @cg:sec:begin {k}\n{body}\n// @cg:sec:end {k}\n")
    hdr_chunks.append("}  // namespace gpu_triage_cg\n")
    header_src = "\n".join(hdr_chunks)

    mode_desc = quant if op in ("gemv", "imma", "imma_s4", "attn_decode", "lm_head_screen") else epilogue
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
        + _render_kernel_wrapper(op, sm_num, quant, epilogue, kernel_name, policy_struct, cand, plan)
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

    mode_desc = quant if op in ("gemv", "imma", "imma_s4", "attn_decode", "lm_head_screen") else epilogue
    header = (
        f"// Generated by gpu_diag.py codegen | op={op} mode={mode_desc} target={sm} candidate={cand['name']}\n"
        f"// Policy: threads={cand['threads']} max_regs={cand['max_regs']} min_ctas={cand['min_ctas']} "
        f"smem={cand['static_smem_bytes']}B (+{cand['reserved_smem_bytes']}B reserved) "
        f"est_occ={cand['est_occupancy_pct']}% ({cand['est_ctas_per_sm']} CTA/SM)\n"
        "// Target-specific ISA primitives (no arch ifdefs), zero FP16/BF16 intermediates, verified against ptxas/faial/audit/hygiene.\n\n"
        "#include <cstdint>\n"
        + ("#include <cuda_fp16.h>\n\n" if (op == "rung_isa" and quant == "hmma_884") else "\n")
    )

    prim_blocks = _load_tagged_blocks(TEMPLATES_DIR / "arch_primitives.cuh", _PRIM_BLOCK_RE)
    engine = cand.get("engine")
    out_epi = cand.get("out_epilogue") or plan.get("out_epilogue")
    needs_ring_abi = (
        (op == "sublayer_l2" and quant in ("ring_poll_ctrl", "ring_commit_ctrl"))
        or (op == "moe_gemm" and quant == "moe_vram_ring_stream")
    )
    ring_abi_prefix = (render_cg_ring_abi_h().rstrip("\n") + "\n\n") if needs_ring_abi else ""
    if not standalone:
        sec_specs = _select_section_specs(plan, cand)
        seed_hdrs = list(dict.fromkeys(skel_f for skel_f, _ in sec_specs))
        if not seed_hdrs:
            r_key = f"{op}.{quant if quant is not None else epilogue}"
            seed_hdrs = [str(_DIRECT_ROUTES[r_key]["cuh"]) if r_key in _DIRECT_ROUTES else _OP_DEFAULT_CUH[op]]
        inc_files = _expand_skel_includes(seed_hdrs)
        wrapper_src = _render_kernel_wrapper(op, sm_num, quant, epilogue, kernel_name, policy_struct, cand, plan)
        base_tags = _select_primitive_tags(
            op, quant, epilogue, sm_num,
            engine=engine,
            out_epilogue=out_epi,
            io_dtype=str(cand.get("io_dtype") or plan.get("io_dtype") or "fp32"),
            part_dtype=(str(plan.get("part_dtype") or "fp32") if plan.get("split_active") else "fp32"),
            scale_fmt=cand.get("scale_fmt") or plan.get("scale_fmt"),
            fast_exp=cand.get("fast_exp") or plan.get("fast_exp"),
            anti_licm=bool(cand.get("anti_licm") or plan.get("anti_licm")),
            bmma_hw=bool(cand.get("bmma_hw")),
            streamk=(plan.get("split_k_mode") == "streamk"),
            split_active=bool(plan.get("split_active")),
        )
        tags = _resolve_include_mode_prims(inc_files, wrapper_src, sm_num, base_tags)
        prim_src = "\n\n".join(prim_blocks[t] for t in tags)
        inc_lines = "".join(f'#include "{hdr}"\n' for hdr in inc_files) + "\n"
        return (
            header
            + ring_abi_prefix
            + "namespace gpu_triage_cg {\n\n"
            + prim_src
            + "\n\n"
            + _render_policy_struct(op, cand, policy_struct)
            + "\n\n}  // namespace gpu_triage_cg\n\n"
            + inc_lines
            + wrapper_src
        )

    # Standalone single-file emission: minimal primitives + ONLY the active mode's traits & skeleton -> 0 dead helpers, 0 clones
    tags = _select_primitive_tags(
        op, quant, epilogue, sm_num,
        engine=engine,
        out_epilogue=out_epi,
        io_dtype=str(cand.get("io_dtype") or plan.get("io_dtype") or "fp32"),
        part_dtype=(str(plan.get("part_dtype") or "fp32") if plan.get("split_active") else "fp32"),
        scale_fmt=cand.get("scale_fmt") or plan.get("scale_fmt"),
        fast_exp=cand.get("fast_exp") or plan.get("fast_exp"),
        anti_licm=bool(cand.get("anti_licm") or plan.get("anti_licm")),
        bmma_hw=bool(cand.get("bmma_hw")),
        streamk=(plan.get("split_k_mode") == "streamk"),
        split_active=bool(plan.get("split_active")),
        cand=cand,
    )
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
        + ring_abi_prefix
        + "namespace gpu_triage_cg {\n\n"
        + "\n\n".join(body_parts)
        + "\n\n}  // namespace gpu_triage_cg\n\n"
        + _render_kernel_wrapper(op, sm_num, quant, epilogue, kernel_name, policy_struct, cand, plan)
    )

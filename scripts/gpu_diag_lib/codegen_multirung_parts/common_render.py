"""Shared constants, symbol extractors, and C++/header renderers for multi-rung bundles."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from ..codegen_core import resolve_template_dir
from ..codegen_wave import RUNG_SPECS, SUPPORTED_RUNGS, streamk_merge_divisor
from ..ptxas_tool import LEGACY_RUNGS

_CUDA_ARCH_GUARD_RE = re.compile(r"^\s*#\s*(?:if|ifdef|ifndef|elif)\b.*__CUDA_ARCH__", re.MULTILINE)
_LINE_COMMENT_RE = re.compile(r"//.*")
_BLOCK_COMMENT_RE = re.compile(r"/\*.*?\*/", re.DOTALL)
_TEMPLATE_PREFIX_RE = re.compile(r"template\s*<[^>]*>")
_STRUCT_DECL_RE = re.compile(r"\b(?:struct|class|enum(?:\s+class)?)\s+([A-Za-z_][A-Za-z0-9_]*)\b")
_FUNC_DECL_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\([^()]*\)\s*(?:const)?\s*$")
_USING_DECL_RE = re.compile(r"\busing\s+([A-Za-z_][A-Za-z0-9_]*)\s*=")
_GLOBAL_SIG_RE = re.compile(
    r'extern\s+"C"\s+__global__\s+(.*?)\bvoid\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(([^)]*)\)\s*\{',
    re.DOTALL,
)
_SPEC_CG_KEYS = (
    "op",
    "sm",
    "quant",
    "epilogue",
    "out_epilogue",
    "io_dtype",
    "part_dtype",
    "kv_pack",
    "page_tokens",
    "scale_fmt",
    "fast_exp",
    "split_kv",
    "split_size",
    "split_k",
    "batch_invariant",
    "d_m_ptr",
    "anti_licm",
    "mma_throughput",
    "group_m",
    "top_k",
    "head_dim",
    "k_dim",
    "batch_size",
    "n_q_heads",
    "n_kv_heads",
    "vram_gb",
    "max_regs",
    "threads",
    "max_smem_kb",
    "min_ctas",
)
_DIRECT_OUT_EPILOGUES = frozenset({"silu_i8out", "sqrelu_i8out", "gelu_i8out", "i8_o8", "argmax_partial"})


_EXTENDED_RUNG_ANCHORS: dict[str, str] = {}
_ALL_VALID_RUNGS: tuple[str, ...] = SUPPORTED_RUNGS


def parse_rungs_spec(raw: str | list[str] | tuple[str, ...] | None) -> list[str]:
    """Parse and fail-closed validate `--rungs` (`all`, `all_ext` alias, or comma-separated rungs)."""
    if raw is None:
        raise ValueError("Provide `--rungs all` or a comma-separated list of supported rungs.")
    if isinstance(raw, str):
        tok = raw.strip().lower()
        if not tok:
            raise ValueError("Empty `--rungs` value (`all` / `all_ext` = all 9 tiers incl. r0b_volta sm_70 and r2_ampere_dc sm_80).")
        if tok in ("all", "all_ext"):
            return list(SUPPORTED_RUNGS)
        items = [p.strip().lower() for p in tok.split(",") if p.strip()]
    else:
        items = [str(p).strip().lower() for p in raw if str(p).strip()]
    if not items:
        raise ValueError("Empty `--rungs` value.")
    out: list[str] = []
    seen: set[str] = set()
    for r in items:
        if r in ("all", "all_ext"):
            for sr in SUPPORTED_RUNGS:
                if sr not in seen:
                    seen.add(sr)
                    out.append(sr)
            continue
        if r not in RUNG_SPECS:
            raise ValueError(f"Unsupported rung `{r}` (supported: all, all_ext, {', '.join(_ALL_VALID_RUNGS)}).")
        if r not in seen:
            seen.add(r)
            out.append(r)
    return out


def _strip_comments(src: str) -> str:
    return _BLOCK_COMMENT_RE.sub("", _LINE_COMMENT_RE.sub("", src))


def _extract_top_level_symbols(src: str) -> set[str]:
    """Collect brace-depth-0 C++ type/function/using identifiers for collision detection."""
    clean = _strip_comments(src)
    out: set[str] = set()
    depth = 0
    buf: list[str] = []
    for ch in clean:
        if ch == "{":
            if depth == 0:
                hdr = _TEMPLATE_PREFIX_RE.sub(" ", "".join(buf))
                m_st = _STRUCT_DECL_RE.search(hdr)
                m_fn = _FUNC_DECL_RE.search(hdr.strip())
                if m_st:
                    out.add(m_st.group(1))
                elif m_fn and m_fn.group(1) not in ("if", "for", "while", "switch", "decltype"):
                    out.add(m_fn.group(1))
                buf = []
            depth += 1
        elif ch == "}":
            depth = max(0, depth - 1)
            if depth == 0:
                buf = []
        elif ch == ";" and depth == 0:
            m_u = _USING_DECL_RE.search("".join(buf))
            if m_u:
                out.add(m_u.group(1))
            buf = []
        elif depth == 0:
            buf.append(ch)
    return out


def _compiler_track_for_sm(sm_norm: str) -> str:
    return "legacy_12_4" if sm_norm in LEGACY_RUNGS else "modern_13_x"


def _sm_cmake_arch(sm_norm: str) -> tuple[str, int]:
    body = sm_norm.removeprefix("sm_")
    num_m = re.match(r"^(\d+)", body)
    return body, (int(num_m.group(1)) if num_m else 0)


def _strip_launch_bounds(attrs: str) -> str:
    """Strip `__launch_bounds__(...)` including balanced nested parentheses."""
    out: list[str] = []
    idx = 0
    token = "__launch_bounds__"
    while idx < len(attrs):
        pos = attrs.find(token, idx)
        if pos < 0:
            out.append(attrs[idx:])
            break
        out.append(attrs[idx:pos])
        j = pos + len(token)
        while j < len(attrs) and attrs[j].isspace():
            j += 1
        if j < len(attrs) and attrs[j] == "(":
            depth = 1
            j += 1
            while j < len(attrs) and depth > 0:
                if attrs[j] == "(":
                    depth += 1
                elif attrs[j] == ")":
                    depth -= 1
                j += 1
        idx = j
    return "".join(out).strip()


def _extract_kernel_decls(wrapper_src: str) -> list[tuple[str, str]]:
    """Extract `(kernel_name, host/device declaration)` pairs from a generated wrapper."""
    clean = _strip_comments(wrapper_src)
    decls: list[tuple[str, str]] = []
    for m in _GLOBAL_SIG_RE.finditer(clean):
        extra = _strip_launch_bounds(m.group(1))
        name = m.group(2)
        params = re.sub(r"\s+", " ", m.group(3)).strip()
        extra_clean = re.sub(r"\s+", " ", extra).strip()
        extra_s = f"{extra_clean} " if extra_clean else ""
        decls.append((name, f'extern "C" __global__ {extra_s}void {name}({params});'))
    if not decls:
        raise RuntimeError("Failed to extract any `extern \"C\" __global__` declaration from generated wrapper.")
    return decls


def _sec_filename(skel_f: str, sec_t: str) -> str:
    return f"{Path(skel_f).stem}__{sec_t}.cuh"


def _render_prim_header(title: str, tag_order: list[str], prim_blocks: dict[str, str]) -> str:
    lines = [
        "#pragma once",
        f"// {title}",
        "#include <cstdint>",
        "",
    ]
    if not tag_order:
        lines.append("// No additional primitives required for this layer.")
        return "\n".join(lines) + "\n"
    lines.append("namespace gpu_triage_cg {")
    lines.append("")
    for tag in tag_order:
        lines.append(f"// @cg:prim:begin {tag}")
        lines.append(prim_blocks[tag])
        lines.append(f"// @cg:prim:end {tag}")
        lines.append("")
    lines.append("}  // namespace gpu_triage_cg")
    return "\n".join(lines) + "\n"


def _render_section_header(
    title: str,
    entries: list[tuple[tuple[str, str], str]],
    extra_includes: list[str] | None = None,
) -> str:
    lines = [
        "#pragma once",
        f"// {title}",
        "#include <cstdint>",
        *(extra_includes or []),
        "",
    ]
    if not entries:
        lines.append("// No rung-exclusive overrides required for this rung.")
        return "\n".join(lines) + "\n"
    lines.append("namespace gpu_triage_cg {")
    lines.append("")
    for (skel_f, sec_t), body in entries:
        lines.append(f"// @cg:sec:begin {skel_f}:{sec_t}")
        lines.append(body)
        lines.append(f"// @cg:sec:end {skel_f}:{sec_t}")
        lines.append("")
    lines.append("}  // namespace gpu_triage_cg")
    return "\n".join(lines) + "\n"


def _render_dispatch_hpp(
    *,
    emitted_rungs: list[str],
    rung_meta: dict[str, dict[str, Any]],
    all_roles: list[str],
) -> str:
    dp_tmpl = (resolve_template_dir("runtime", "cuda") / "dispatch.hpp.tmpl").read_text(encoding="utf-8")
    lines = [dp_tmpl.split("@@RUNG_DISPATCH_TAIL@@")[0].rstrip("\n"), "inline constexpr const char* cg_rung_for_sm(int sm_num) {"]
    sorted_rungs_desc = sorted(emitted_rungs, key=lambda rr: int(rung_meta[rr]["sm_num"]), reverse=True)
    for rr in sorted_rungs_desc:
        if rr == "r2_ampere":
            sm_floor = 86 if "r2_ampere_dc" in emitted_rungs else 80
        elif rr == "r0_dp4a":
            sm_floor = 61
        elif rr == "r5_bw_rtx":
            sm_floor = 110
        else:
            sm_floor = int(rung_meta[rr]["sm_num"])
        lines.append(f'    if (sm_num >= {sm_floor}) return "{rr}";')
    lines.append(f'    return "{sorted_rungs_desc[-1]}";')
    lines.append("}")
    lines.append("")
    for idx, r in enumerate(emitted_rungs):
        meta = rung_meta[r]
        kw = "#if" if idx == 0 else "#elif"
        lines.append(f"{kw} defined({meta['define']})")
        lines.append("inline constexpr CgRungInfo cg_active_rung() {")
        lines.append(
            f'    return CgRungInfo{{"{r}", "{meta["anchor_sm"]}", {meta["sm_num"]}, '
            f'"{meta["compiler_track"]}", {len(meta["kernels"])}}};'
        )
        lines.append("}")
        role_map = {k["role"]: k for k in meta["kernels"]}
        for role in all_roles:
            ru = role.upper()
            if role in role_map:
                k = role_map[role]
                lines.append(f"#define CG_HAS_ROLE_{ru} 1")
                lines.append(f"#define CG_KERNEL_{ru} {k['kernel_name']}")
                lines.append(f'#define CG_KERNEL_{ru}_NAME "{k["kernel_name"]}"')
                lines.append(f"#define CG_LAUNCH_THREADS_{ru} {int(k.get('threads') or 128)}")
                lines.append(f"#define CG_LAUNCH_MIN_CTAS_{ru} {int(k.get('min_ctas') or 1)}")
                lines.append(f"#define CG_LAUNCH_MAX_REGS_{ru} {int(k.get('max_regs') or 128)}")
                lines.append(f"#define CG_LAUNCH_SMEM_BYTES_{ru} {int(k.get('static_smem_bytes') or 0)}")
                lines.append(f"inline constexpr CgKernelLaunchSpec cg_role_spec_{role}() {{")
                lines.append(
                    f'    return CgKernelLaunchSpec{{"{role}", "{k["kernel_name"]}", '
                    f"{int(k.get('threads') or 128)}, {int(k.get('min_ctas') or 1)}, "
                    f"{int(k.get('max_regs') or 128)}, {int(k.get('static_smem_bytes') or 0)}, "
                    f"{int(k.get('est_ctas_per_sm') or 1)}}};"
                )
                lines.append("}")
                rtab = (meta.get("role_tables") or {}).get(role) or {}
                vlist = list(rtab.get("variants") or [])
                if vlist:
                    lines.append(f"#define CG_VARIANTS_{ru}_COUNT {len(vlist)}")
                    lines.append(f"inline constexpr CgVariantDesc CG_VARIANTS_{ru}[{len(vlist)}] = {{")
                    for v in vlist:
                        tl = v.get("tile") or {}
                        ln = v.get("launch") or {}
                        rb = v.get("regime_bounds") or {}
                        imask = int(v.get("required_isa_mask") or 0)
                        lines.append(
                            f'    CgVariantDesc{{"{v["symbol"]}", {int(tl.get("bm") or 64)}, {int(tl.get("bn") or 64)}, '
                            f'{int(tl.get("bk") or 64)}, {int(tl.get("split_k") or 1)}, '
                            f'{int(ln.get("threads_per_cta") or 128)}, {int(ln.get("min_blocks_per_sm") or 1)}, '
                            f'{int(ln.get("static_smem_bytes") or 0)}, {int(ln.get("dyn_smem_bytes") or 0)}, '
                            f'{int(rb.get("min_m") or 1)}, {int(rb.get("max_m") or 0)}, {imask}u}},'
                        )
                    lines.append("};")
            else:
                lines.append(f"#define CG_HAS_ROLE_{ru} 0")
                lines.append(f"#define CG_VARIANTS_{ru}_COUNT 0")
        lines.append(
            f"#define CG_RUNG_STREAMK_MERGE_DIV {streamk_merge_divisor(int(meta.get('sm_num') or 89), two_stage=True)}"
        )
        lines.append("#ifdef __CUDACC__")
        if any("L2CondLoopState" in decl for k in meta["kernels"] for _kn, decl in k["decls"]):
            lines.append("namespace gpu_triage_cg { struct L2CondLoopState; }")
        if any("TrainBatchCtl" in decl for k in meta["kernels"] for _kn, decl in k["decls"]):
            lines.append("namespace gpu_triage_cg { struct TrainBatchCtl; }")
        for k in meta["kernels"]:
            for _kn, decl in k["decls"]:
                lines.append(decl)
        lines.append("#endif  // __CUDACC__")
        lines.append("")
    lines.append("#else")
    lines.append(
        '#error "Define a generated CG_TARGET_RUNG_* macro (or configure with -DCG_TARGET_RUNG=<rung> via CMake)."'
    )
    lines.append("#endif")
    return "\n".join(lines) + "\n"


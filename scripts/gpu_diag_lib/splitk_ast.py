"""AST-backed Split-K / Stream-K static defect scanner reusing `cuda_ast` (`tree-sitter-cuda`).

Detects four concrete Split-K / Stream-K correctness & determinism hazards without a hand-rolled parser:
  1. `SPLITK_ATOMIC_REDUCTION` (HIGH): `atomicAdd`/`atomicCAS`/PTX `atom.global`/`red.global` in Split-K/Stream-K.
  2. `SPLITK_EMPTY_SPLIT_UNINIT_RETURN` (HIGH): `ceil`-divided K-splits (`(N + n_splits - 1) / n_splits`)
     with early `if (step_start >= step_end) return;` that skip zeroing `d_part[split_idx]` before Stage-2 reduce.
  3. `SPLITK_UNBOUNDED_SLICES_NO_SCALE_ALIGN` (HIGH): block-scaled Split-K splitting raw `k_dim` without
     scale-word/tile alignment (`k_step_align`/`k_align`/`kBlockElems`).
  4. `SPLITK_UNCONDITIONAL_BIAS_OR_RESIDUAL` (MEDIUM): applying `res_in`/`bias`/`x_sum` in Split-K Stage-1
     without a `split_idx == 0` / `part_idx == 0` / `!kSplitK` / `!write_part` guard.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from .cuda_ast import AssignExpr, CallExpr, ScopeBlock, VarDecl, parse_cuda_source, tokens_to_compact_str

_ATOMIC_CALLEES = frozenset({
    "atomicAdd", "atomicCAS", "atomicExch", "atomicMax", "atomicMin",
    "atomicInc", "atomicDec", "atomicAnd", "atomicOr", "atomicXor",
})
_PTX_GLOBAL_ATOM_RE = re.compile(r"\b(?:atom|red)(?:\.[a-z0-9_]+)*\.global\b")
_SPLIT_NAME_RE = re.compile(r"split_?k|stream_?k", re.IGNORECASE)
_REDUCE_NAME_RE = re.compile(r"(?:_reduce|_merge|splitk_reduce|streamk_reduce)(?:_impl)?$", re.IGNORECASE)
_CEIL_SPLIT_RE = re.compile(
    r"(?:\(\s*[A-Za-z_]\w*\s*\+\s*(?:n_splits|splits|split_k)\s*-\s*1\s*\)\s*/\s*(?:n_splits|splits|split_k)"
    r"|CEIL_DIV\s*\([^,]+,\s*(?:n_splits|splits|split_k)\s*\))"
)
_BALANCED_SPLIT_RE = re.compile(
    r"(?:min\s*\(\s*(?:split_idx|s)\s*,\s*[A-Za-z_]\w*rem|[A-Za-z_]\w*\s*%\s*(?:n_splits|splits|split_k))"
)
_EMPTY_SPLIT_RET_RE = re.compile(
    r"\bif\s*\(\s*(?:step_start|st_begin|st_start|k_start|k_begin|chunk_start)\s*>=\s*"
    r"(?:step_end|st_end|k_end|chunk_end)\s*\)\s*\{?\s*return\s*;"
)
_PART_ZERO_BEFORE_RET_RE = re.compile(
    r"\bif\s*\(\s*(?:step_start|st_begin|st_start|k_start|k_begin|chunk_start)\s*>=\s*"
    r"(?:step_end|st_end|k_end|chunk_end)\s*\)\s*\{[^}]*(?:d_part|part_o|part_l|part_m|c_f32|d_c)\s*\[[^]]*\]\s*="
)
_RAW_KDIM_SPLIT_RE = re.compile(
    r"(?:\(\s*k_dim\s*\+\s*(?:n_splits|splits|split_k)\s*-\s*1\s*\)\s*/\s*(?:n_splits|splits|split_k)"
    r"|\bk_dim\s*/\s*(?:n_splits|splits|split_k)\b)"
)
_SCALE_ALIGN_HINT_RE = re.compile(
    r"\b(?:k_step_align|k_align|align_st|kBlockElems|kStreamKBlockAlignment|kScaleK|scale_word|gguf_split_bounds)\b"
    r"|k_dim\s*(?:>>\s*[567]|/\s*(?:32|64|128|256))"
)
_BLOCK_SCALED_HINT_RE = re.compile(
    r"\b(?:scale_b|w_scales|kBlockScale|kGroupScale|kBlockElems|kScaleK|sb_u8|w_aux)\b"
)
_BIAS_OR_RES_RE = re.compile(r"\b(?:res_in|bias|x_sum)\s*\[")
_SPLIT0_GUARD_RE = re.compile(
    r"\b(?:split_idx|part_idx)\s*==\s*0\b|!\s*(?:kSplitK|write_part|SplitOut)\b"
    r"|\b(?:apply_bias|apply_x_sum|apply_res|apply_residual|kApplyBias|is_first_split|is_first_part)\b"
)


def _walk_scope_functions(scope: ScopeBlock, out: list[ScopeBlock]) -> None:
    for item in scope.items:
        if isinstance(item, ScopeBlock):
            if item.kind == "function":
                out.append(item)
            else:
                _walk_scope_functions(item, out)


def _collect_calls_decls_assigns(scope: ScopeBlock, calls: list[CallExpr], decls: list[VarDecl], assigns: list[AssignExpr]) -> None:
    for item in scope.items:
        if isinstance(item, CallExpr):
            calls.append(item)
        elif isinstance(item, VarDecl):
            decls.append(item)
        elif isinstance(item, AssignExpr):
            assigns.append(item)
        elif isinstance(item, ScopeBlock):
            _collect_calls_decls_assigns(item, calls, decls, assigns)


def _has_opt_out(raw_lines: list[str], start_line: int, end_line: int, tag: str) -> bool:
    lo = max(0, start_line - 3)
    hi = min(len(raw_lines), end_line + 1)
    return any(tag in ln for ln in raw_lines[lo:hi])


def _func_span_lines(fn: ScopeBlock, all_funcs: list[ScopeBlock], total_lines: int) -> tuple[int, int]:
    """Compute conservative `[start_line, end_line]` (1-based) for a parsed `ScopeBlock(kind='function')`."""
    start = max(1, fn.line)
    max_line = start
    calls: list[CallExpr] = []
    decls: list[VarDecl] = []
    assigns: list[AssignExpr] = []
    _collect_calls_decls_assigns(fn, calls, decls, assigns)
    for c in calls:
        max_line = max(max_line, c.line)
    for d in decls:
        max_line = max(max_line, d.end_line)
    for a in assigns:
        max_line = max(max_line, a.line)
    next_starts = [other.line for other in all_funcs if other.line > start]
    upper = (min(next_starts) - 1) if next_starts else total_lines
    end = min(upper, max(max_line + 6, start))
    return start, max(start, end)


def _is_splitk_stage1(fn: ScopeBlock, body_code: str, param_names: set[str]) -> tuple[bool, bool]:
    """Return `(is_split_or_streamk, is_stage1_producer)` from AST params, template params, and masked body."""
    fname = fn.name or ""
    if _REDUCE_NAME_RE.search(fname):
        return (bool(_SPLIT_NAME_RE.search(fname)), False)
    tparams = set(fn.template_params)
    has_split_param = bool(
        param_names & {"n_splits", "split_k", "steady_tiles", "max_parts", "k_step_align"}
        or tparams & {"kSplitK", "SplitOut", "kStreamK"}
        or ("blockIdx.z" in body_code and ("split" in body_code or "d_part" in body_code))
    )
    has_split_name = bool(_SPLIT_NAME_RE.search(fname))
    is_split_fn = has_split_param or has_split_name
    if not is_split_fn:
        return (False, False)
    # Exclude Split-KV attention stage-1 (handled via part_m/part_l metadata flags, not blind sum)
    if {"part_m", "part_l"} <= param_names:
        return (True, False)
    writes_partial = bool(
        param_names & {"d_part", "part_out", "d_c", "c_f32"}
        and (
            bool(param_names & {"n_splits", "split_k", "steady_tiles", "max_parts"})
            or bool(tparams & {"kSplitK", "SplitOut", "kStreamK"})
        )
    )
    return (True, writes_partial)


def scan_splitk_defects(
    files: list[Path],
    violations: list[dict[str, Any]],
    counts: dict[str, int],
) -> None:
    """AST-scan CUDA/C++ files for Split-K / Stream-K determinism, empty-split, alignment, and bias defects."""
    counts.setdefault("splitk_hazards", 0)
    for f in files:
        if f.suffix not in (".cu", ".cuh"):
            continue
        raw = f.read_bytes().decode("utf-8", errors="replace")
        if not any(tok in raw for tok in ("n_splits", "split_k", "kSplitK", "SplitOut", "steady_tiles", "splitk", "streamk")):
            continue
        parsed = parse_cuda_source(raw)
        raw_lines = raw.splitlines()
        code_lines = parsed.masked_no_str.splitlines()
        funcs: list[ScopeBlock] = []
        _walk_scope_functions(parsed.tu, funcs)
        total_lines = len(raw_lines)
        func_spans = [_func_span_lines(fn, funcs, total_lines) for fn in funcs]
        func_bodies = ["\n".join(code_lines[s - 1 : e]) for s, e in func_spans]
        # Intra-TU 1-hop helper discovery: functions that compute ceil K-split bounds without balanced partitioning.
        ceil_split_helpers: set[str] = set()
        for fn, body_code in zip(funcs, func_bodies, strict=True):
            if fn.name and _CEIL_SPLIT_RE.search(body_code) is not None and _BALANCED_SPLIT_RE.search(body_code) is None:
                ceil_split_helpers.add(fn.name.split("::")[-1].split("<")[0])

        for fn, (start_ln, end_ln), body_code in zip(funcs, func_spans, func_bodies, strict=True):
            param_names = {p.name for p in fn.params if p.name}
            is_split_fn, is_stage1 = _is_splitk_stage1(fn, body_code, param_names)
            if not is_split_fn:
                continue

            calls: list[CallExpr] = []
            decls: list[VarDecl] = []
            assigns: list[AssignExpr] = []
            _collect_calls_decls_assigns(fn, calls, decls, assigns)
            fname = fn.name or "<anon>"

            # 1. SPLITK_ATOMIC_REDUCTION (HIGH): atomicAdd / PTX atom.global / red.global inside Split-K / Stream-K
            if not _has_opt_out(raw_lines, start_ln, end_ln, "SPLITK_ATOMIC_OK"):
                for c in calls:
                    base_callee = c.callee.split("::")[-1]
                    if base_callee in _ATOMIC_CALLEES:
                        counts["splitk_hazards"] += 1
                        violations.append({
                            "rule": "SPLITK_ATOMIC_REDUCTION",
                            "severity": "HIGH",
                            "file": str(f),
                            "line": c.line,
                            "snippet": (
                                f"`{fname}` calls `{base_callee}` inside Split-K/Stream-K -> non-deterministic "
                                "(BAN-18: use deterministic 2-stage `d_part` + Stage-2 reduce with 0 ATOM/RED)."
                            ),
                        })
                        break
                else:
                    for asm in parsed.asms:
                        al = int(asm.get("line") or 0)
                        if start_ln <= al <= end_ln and _PTX_GLOBAL_ATOM_RE.search(str(asm.get("template") or "")):
                            counts["splitk_hazards"] += 1
                            violations.append({
                                "rule": "SPLITK_ATOMIC_REDUCTION",
                                "severity": "HIGH",
                                "file": str(f),
                                "line": al,
                                "snippet": (
                                    f"`{fname}` emits global PTX `atom`/`red` inside Split-K/Stream-K -> "
                                    "use deterministic 2-stage partial reduce (0 ATOM/RED)."
                                ),
                            })
                            break

            if not is_stage1:
                continue

            # 2. SPLITK_EMPTY_SPLIT_UNINIT_RETURN (HIGH): ceil split (inline or 1-hop TU helper) + early return without zeroing d_part
            decl_rhs = " ; ".join(tokens_to_compact_str(d.init_tokens) for d in decls if d.init_tokens)
            assign_rhs = " ; ".join(tokens_to_compact_str(a.rhs_tokens) for a in assigns if a.rhs_tokens)
            expr_blob = decl_rhs + " ; " + assign_rhs + "\n" + body_code
            calls_ceil_helper = any(
                c.callee.split("::")[-1].split("<")[0] in ceil_split_helpers
                for c in calls
            )
            m_empty = _EMPTY_SPLIT_RET_RE.search(body_code)
            if (
                m_empty is not None
                and (_CEIL_SPLIT_RE.search(expr_blob) is not None or calls_ceil_helper)
                and _BALANCED_SPLIT_RE.search(expr_blob) is None
                and _PART_ZERO_BEFORE_RET_RE.search(body_code) is None
                and not _has_opt_out(raw_lines, start_ln, end_ln, "SPLITK_EMPTY_SPLIT_OK")
            ):
                hit_ln = start_ln + body_code[: m_empty.start()].count("\n")
                counts["splitk_hazards"] += 1
                violations.append({
                    "rule": "SPLITK_EMPTY_SPLIT_UNINIT_RETURN",
                    "severity": "HIGH",
                    "file": str(f),
                    "line": hit_ln,
                    "snippet": (
                        f"`{fname}` uses ceil K-split + early `return` on empty split without zeroing `d_part` "
                        "(Stage-2 reduce reads uninitialized memory when e.g. n_chunks=5, n_splits=4); "
                        "use balanced `base + (s < rem)` partition or zero `d_part[split_idx]` before returning."
                    ),
                })

            # 3. SPLITK_UNBOUNDED_SLICES_NO_SCALE_ALIGN (HIGH): raw k_dim/n_splits on block-scaled quant
            m_rawk = _RAW_KDIM_SPLIT_RE.search(expr_blob)
            if (
                m_rawk is not None
                and _BLOCK_SCALED_HINT_RE.search(body_code) is not None
                and _SCALE_ALIGN_HINT_RE.search(expr_blob) is None
                and not _has_opt_out(raw_lines, start_ln, end_ln, "SPLITK_ALIGN_OK")
            ):
                counts["splitk_hazards"] += 1
                violations.append({
                    "rule": "SPLITK_UNBOUNDED_SLICES_NO_SCALE_ALIGN",
                    "severity": "HIGH",
                    "file": str(f),
                    "line": start_ln,
                    "snippet": (
                        f"`{fname}` slices raw `k_dim` across `n_splits` on a block-scaled kernel without "
                        "scale-word alignment (`k_step_align`/`kBlockElems`); align slices to full scale blocks."
                    ),
                })

            # 4. SPLITK_UNCONDITIONAL_BIAS_OR_RESIDUAL (MEDIUM): bias/res_in/x_sum applied without split_idx==0 guard
            m_bias = _BIAS_OR_RES_RE.search(body_code)
            if (
                m_bias is not None
                and _SPLIT0_GUARD_RE.search(body_code) is None
                and not _has_opt_out(raw_lines, start_ln, end_ln, "SPLITK_BIAS_OK")
            ):
                hit_ln = start_ln + body_code[: m_bias.start()].count("\n")
                counts["splitk_hazards"] += 1
                violations.append({
                    "rule": "SPLITK_UNCONDITIONAL_BIAS_OR_RESIDUAL",
                    "severity": "MEDIUM",
                    "file": str(f),
                    "line": hit_ln,
                    "snippet": (
                        f"`{fname}` reads `{m_bias.group(0).strip()}` in Split-K Stage-1 without a "
                        "`split_idx == 0` / `!kSplitK` guard (risks multiplying bias/residual/x_sum by `n_splits`)."
                    ),
                })

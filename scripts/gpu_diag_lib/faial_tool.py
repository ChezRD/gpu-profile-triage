"""Unified warm-Docker wrapper for Faial static analysis (faial-drf + faial-cost + faial-bc).

Solves every verified container/frontend failure mode:
1. Uses the skill-bundled `gpu-triage-faial` image (with comprehensive CUDA 12.x/13.x intrinsic shims baked in)
   over a reusable warm container (`docker exec -i` via `DockerExecSession`, 0 container churn, isolated `TMPDIR`).
2. Runs `/opt/faial/bin/cu-to-json --print-id` once per variant (DRF vs Cost+warp-shims), then folds non-`std::` C++
   `static constexpr` / `VarTemplateSpecializationDecl` constants into `IntegerLiteral`/`CXXBoolLiteralExpr` on the host
   in pure Python (eliminates Z3 hangs, false-positive races, `undefined variable` BC over-approximations, and `-p` RC=125).
3. Injects warp-primitive shims (`__shfl_*_sync`, `__ballot_sync`, `__activemask`, `__match_*_sync`, `__reduce_*_sync`)
   for `faial-cost`/`faial-bc`, eliminating silent `{"kernels": []}` kernel drops on warp-shuffle kernels.
4. Prunes uninstantiated dependent-array templates and non-target `__global__` kernels from JSON AST when `--kernel` is set.
5. Auto-generates thin wrapper `.cu` when `--instantiate` is given for `.cuh` template kernels.
6. Strictly fail-closed on DATA RACE, `{"kernels": []}`, per-kernel `"error"`, `unknowns`, timeouts, `ToolError`,
   and real warnings (`UA:`, `BC:`, `Unsupported loop range`, `Not_implemented`, `D_lang.lower_switch`), while recording
   sound Z3 `QF_BV` bit-vector fallback notices cleanly in `notes` when `status == "drf"` and `unknowns == []`.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any

from .common import (
    FAIAL_DOCKER_IMAGE_DEFAULT,
    get_work_tmp_root,
    parse_mixed_json_objects,
    run_cmd,
)
from .docker_tool import acquire_docker_session

_FAIAL_QF_BV_NOTE_RE = re.compile(
    r"WARNING:\s*(?:arithmetic solver cannot handle[^\n\"]*falling back to bit-vector arithmetic[^\n\"]*"
    r"|user set bit-vector logic[^\n\"]*)",
    re.I,
)
_FAIAL_WARN_RE = re.compile(
    r"WARNING:\s*(?:UA:|BC:|arithmetic solver|cannot|could not|ignoring|unsupported)[^\n\"]*"
    r"|Unsupported loop range[^\n\"]*"
    r"|Not_implemented\([^\n\"]*"
    r"|D_lang\.lower_switch[^\n\"]*",
    re.I,
)
_FAIAL_FATAL_RE = re.compile(
    r"ToolError[^\n]*|Parse error[^\n]*|fatal error:[^\n]*|cu-to-json[^\n]*(?:failed|error)[^\n]*"
    r"|is unsupported:[^\n]*|ERROR:\s*No kernels found[^\n]*|internal error,\s*uncaught exception(?::\s*\n\s*[^\n]+)?"
    r"|Failure\(\"Internal error:[^\n]*|Fatal error:[^\n]*|unknown option[^\n]*|kernel '[^']+' not found[^\n]*"
    r"|\bDATA RACE\b[^\n]*|\bdata-race\b[^\n]*|\btimed?\s*out\b[^\n]*",
    re.I,
)
_FAIAL_COST_UNDEF_VAR_RE = re.compile(
    r"could not simulate cost\b.*?undefined variable:\s*(@?[A-Za-z_][A-Za-z0-9_]*)",
    re.I,
)
_FAIAL_COST_UNKNOWN_READ_RE = re.compile(
    r"could not simulate cost\b.*?unknown read:\s*([A-Za-z_][A-Za-z0-9_]*)",
    re.I,
)
_FAIAL_COST_UNKNOWN_CALL_RE = re.compile(
    r"could not simulate cost\b.*?unknown function call:\s*([A-Za-z_][A-Za-z0-9_]*)",
    re.I,
)

_TYPE_ELEM_BYTES_MAP: dict[str, int] = {
    # 16-byte vector types (4 banks/thread; quarter-warp 8-thread wavefronts on SMEM LDS.128)
    "uint4": 16, "int4": 16, "float4": 16, "double2": 16, "longlong2": 16, "ulonglong2": 16,
    "__int128": 16, "unsigned __int128": 16, "__int128_t": 16, "__uint128_t": 16,
    # 8-byte vector / 64-bit scalar types (2 banks/thread; half-warp 16-thread wavefronts on SMEM LDS.64)
    "uint2": 8, "int2": 8, "float2": 8, "double": 8, "long long": 8, "unsigned long long": 8,
    "int64_t": 8, "uint64_t": 8, "size_t": 8, "ptrdiff_t": 8, "long": 8, "unsigned long": 8,
    "short4": 8, "ushort4": 8,
    # 4-byte scalar / packed types
    "int": 4, "unsigned int": 4, "signed int": 4, "int32_t": 4, "uint32_t": 4, "float": 4,
    "half2": 4, "__half2": 4, "__nv_bfloat162": 4, "__bfloat162": 4, "nv_bfloat162": 4,
    "char4": 4, "uchar4": 4, "short2": 4, "ushort2": 4,
    "__nv_fp8x4_e4m3": 4, "__nv_fp8x4_e5m2": 4, "__nv_fp8x4_storage_t": 4,
    # 2-byte scalar / packed types
    "short": 2, "unsigned short": 2, "signed short": 2, "int16_t": 2, "uint16_t": 2,
    "half": 2, "__half": 2, "__nv_bfloat16": 2, "__bfloat16": 2, "nv_bfloat16": 2,
    "char2": 2, "uchar2": 2, "__nv_fp8x2_e4m3": 2, "__nv_fp8x2_e5m2": 2, "__nv_fp8x2_storage_t": 2,
    # 1-byte scalar types
    "char": 1, "signed char": 1, "unsigned char": 1, "int8_t": 1, "uint8_t": 1, "bool": 1,
    "__nv_fp8_e4m3": 1, "__nv_fp8_e5m2": 1, "__nv_fp8_storage_t": 1,
}


def _parse_block_dim_threads(bdim: str) -> int | None:
    """Return total threads per CTA from a faial `-b` spec (`128`, `[32,4]`, `32,4,1`), or None if unparseable."""
    nums = [int(x) for x in re.findall(r"\d+", str(bdim or ""))]
    if not nums or any(n <= 0 for n in nums):
        return None
    prod = 1
    for n in nums:
        prod *= n
    return prod


_LAUNCH_BOUNDS_RE = re.compile(r"\b__launch_bounds__\s*\(\s*(\d+)\b")


def _type_elem_bytes(t_obj: Any) -> int | None:
    """Return element byte width for a Clang AST type object/qualType, stripping qualifiers, pointers, and array extents."""
    raw = str(t_obj.get("qualType") or t_obj.get("name") or "") if isinstance(t_obj, dict) else str(t_obj or "")
    if not raw:
        return None
    s = re.sub(r"\[[^\]]*\]", " ", raw)
    s = re.sub(r"\b(?:const|volatile|__restrict__|__restrict|restrict|struct|class|typename)\b", " ", s)
    s = s.replace("*", " ").replace("&", " ")
    s = re.sub(r"\s+", " ", s).strip()
    if s in _TYPE_ELEM_BYTES_MAP:
        return _TYPE_ELEM_BYTES_MAP[s]
    tail = s.split("::")[-1].strip()
    return _TYPE_ELEM_BYTES_MAP.get(tail)


def _summarize_faial_error(combined: str, fatals: list[str], unknowns: list[str]) -> str:
    """Return a concise, informative error summary instead of a truncated line-number tail like `: 41`."""
    if unknowns:
        return unknowns[0][:240]
    lines = [ln.strip() for ln in combined.splitlines() if ln.strip()]
    if fatals:
        for fl in fatals:
            # Prefer full matching line from combined (plus next line if trailing colon)
            for idx, ln in enumerate(lines):
                if fl in ln:
                    if ln.endswith(":") and idx + 1 < len(lines):
                        return f"{ln} {lines[idx + 1]}"[:240]
                    return ln[:240]
        return fatals[0][:240]
    # Filter out bare JSON delimiters and tiny fragment tails (e.g. `: 41`)
    sig_lines = [
        ln for ln in lines
        if ln not in ("{", "}", "[", "]", "},", "],")
        and not re.fullmatch(r"[:\s\d]+", ln)
    ]
    err_lines = [
        ln for ln in sig_lines
        if re.search(r"error|exception|fatal|fail|invalid|unsupported|syntax|parse|not found|undeclared", ln, re.I)
    ]
    if err_lines:
        return " | ".join(err_lines[:2])[:240]
    if sig_lines:
        return " | ".join(sig_lines[-3:])[:240]
    return combined.strip()[-200:]

_WARP_SHIMS_CUH = """\
#pragma once
/* Warp-op identity shims for faial-cost / faial-bc (which lack --ignore-warp-ops and otherwise silently drop kernels). */
#ifndef __shfl_sync
#define __shfl_sync(mask, val, srcLane, ...) (val)
#endif
#ifndef __shfl_xor_sync
#define __shfl_xor_sync(mask, val, laneMask, ...) (val)
#endif
#ifndef __shfl_up_sync
#define __shfl_up_sync(mask, val, delta, ...) (val)
#endif
#ifndef __shfl_down_sync
#define __shfl_down_sync(mask, val, delta, ...) (val)
#endif
#ifndef __ballot_sync
#define __ballot_sync(mask, pred) (0u)
#endif
#ifndef __any_sync
#define __any_sync(mask, pred) (0)
#endif
#ifndef __all_sync
#define __all_sync(mask, pred) (0)
#endif
#ifndef __activemask
#define __activemask() (0xFFFFFFFFu)
#endif
#ifndef __match_any_sync
#define __match_any_sync(mask, val) (0xFFFFFFFFu)
#endif
#ifndef __match_all_sync
#define __match_all_sync(mask, val, pred) (0xFFFFFFFFu)
#endif
#ifndef __reduce_add_sync
#define __reduce_add_sync(mask, val) (val)
#endif
#ifndef __reduce_min_sync
#define __reduce_min_sync(mask, val) (val)
#endif
#ifndef __reduce_max_sync
#define __reduce_max_sync(mask, val) (val)
#endif
#ifndef __reduce_and_sync
#define __reduce_and_sync(mask, val) (val)
#endif
#ifndef __reduce_or_sync
#define __reduce_or_sync(mask, val) (val)
#endif
#ifndef __reduce_xor_sync
#define __reduce_xor_sync(mask, val) (val)
#endif
"""

_CAT_JSON_SHIM_SH = """#!/bin/sh
exec cat "$GD_PRECOMPUTED_JSON"
"""


def _c_div(a: int, b: int) -> int | None:
    if b == 0:
        return None
    q = abs(a) // abs(b)
    return -q if (a < 0) ^ (b < 0) else q


def _c_rem(a: int, b: int) -> int | None:
    if b == 0:
        return None
    r = abs(a) % abs(b)
    return -r if a < 0 else r


def _is_int_or_bool_type(t_obj: Any) -> bool:
    if isinstance(t_obj, dict):
        qn = str(t_obj.get("qualType") or t_obj.get("name") or "")
    else:
        qn = str(t_obj or "")
    qn = qn.replace("const", "").replace("constexpr", "").strip()
    if any(bad in qn for bad in ("float", "double", "half", "*", "[", "struct", "class")):
        return False
    return any(tok in qn for tok in ("int", "bool", "long", "short", "char", "size_t", "uint", "unsigned"))


def fold_cu_to_json_ast(
    ast: dict[str, Any],
    *,
    fold_constexpr: bool = True,
    kernel_filter: str = "",
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Fold non-std:: integer/bool constexpr DeclRefExprs into literals and optionally prune non-matching __global__ kernels."""
    id_vals: dict[str, int] = {}
    fqn_vals: dict[str, int] = {}

    def _eval_node(node: Any) -> int | None:
        if not isinstance(node, dict):
            return None
        k = node.get("kind")
        if k == "IntegerLiteral":
            try:
                return int(str(node.get("value")), 0)
            except Exception:
                return None
        if k == "CXXBoolLiteralExpr":
            v = node.get("value")
            if isinstance(v, bool):
                return 1 if v else 0
            return 1 if str(v).lower() in ("true", "1") else 0
        if k == "SubstNonTypeTemplateParmExpr":
            for ch in reversed(node.get("inner") or []):
                ev = _eval_node(ch)
                if ev is not None:
                    return ev
            return None
        if k in ("ImplicitCastExpr", "ParenExpr", "CStyleCastExpr", "CXXStaticCastExpr", "ConstantExpr", "ExprWithCleanups", "MaterializeTemporaryExpr"):
            if k == "ConstantExpr" and "value" in node:
                try:
                    return int(str(node["value"]), 0)
                except Exception:
                    pass
            for ch in (node.get("inner") or []):
                ev = _eval_node(ch)
                if ev is not None:
                    return ev
            return None
        if k == "DeclRefExpr":
            rd = node.get("referencedDecl") or {}
            rid = rd.get("id")
            if rid and rid in id_vals:
                return id_vals[rid]
            nm = rd.get("name")
            quals = node.get("qualifier") or rd.get("qualifier") or []
            if nm:
                q_parts = [q.get("name", "") for q in quals if isinstance(q, dict) and q.get("name")]
                fqn = "::".join([*q_parts, nm]) if q_parts else nm
                if fqn in fqn_vals:
                    return fqn_vals[fqn]
            return None
        if k == "UnaryOperator":
            inner = node.get("inner") or []
            if not inner:
                return None
            v = _eval_node(inner[0])
            if v is None:
                return None
            op = node.get("opcode")
            if op == "+":
                return +v
            if op == "-":
                return -v
            if op == "~":
                return ~v
            if op == "!":
                return 0 if v else 1
            return None
        if k == "BinaryOperator":
            inner = node.get("inner") or []
            if len(inner) < 2:
                return None
            a = _eval_node(inner[0])
            b = _eval_node(inner[1])
            if a is None or b is None:
                return None
            op = node.get("opcode")
            ops_map = {
                "+": lambda x, y: x + y,
                "-": lambda x, y: x - y,
                "*": lambda x, y: x * y,
                "/": _c_div,
                "%": _c_rem,
                "<<": lambda x, y: (x << y) if 0 <= y <= 63 else None,
                ">>": lambda x, y: (x >> y) if 0 <= y <= 63 else None,
                "&": lambda x, y: x & y,
                "|": lambda x, y: x | y,
                "^": lambda x, y: x ^ y,
                "==": lambda x, y: 1 if x == y else 0,
                "!=": lambda x, y: 1 if x != y else 0,
                "<": lambda x, y: 1 if x < y else 0,
                "<=": lambda x, y: 1 if x <= y else 0,
                ">": lambda x, y: 1 if x > y else 0,
                ">=": lambda x, y: 1 if x >= y else 0,
                "&&": lambda x, y: 1 if (x and y) else 0,
                "||": lambda x, y: 1 if (x or y) else 0,
            }
            fn = ops_map.get(op)
            return fn(a, b) if fn else None
        if k == "ConditionalOperator":
            inner = node.get("inner") or []
            if len(inner) < 3:
                return None
            c = _eval_node(inner[0])
            if c is None:
                return None
            return _eval_node(inner[1] if c else inner[2])
        return None

    def _collect(node: Any, scope: list[str]) -> None:
        if not isinstance(node, dict):
            return
        k = node.get("kind")
        if k == "NamespaceDecl":
            nm = node.get("name") or ""
            if nm == "std" or nm.startswith("__"):
                return
            nscope = [*scope, nm] if nm else scope
            for ch in (node.get("inner") or []):
                _collect(ch, nscope)
            return
        if k in ("CXXRecordDecl", "ClassTemplateSpecializationDecl"):
            nm = node.get("name") or ""
            nscope = list(scope)
            imp_q = None
            for ch in (node.get("inner") or []):
                if isinstance(ch, dict) and ch.get("kind") == "CXXRecordDecl" and ch.get("isImplicit") and ch.get("qualifier"):
                    imp_q = [q.get("name", "") for q in ch["qualifier"] if isinstance(q, dict) and q.get("name")]
                    break
            if imp_q:
                nscope = imp_q
            elif nm:
                nscope = [*scope, nm]
            for ch in (node.get("inner") or []):
                _collect(ch, nscope)
            return
        if k in ("VarDecl", "VarTemplateSpecializationDecl"):
            nm = node.get("name") or ""
            t_raw = node.get("type")
            t_str = str(t_raw.get("qualType") or t_raw.get("name") or "") if isinstance(t_raw, dict) else str(t_raw or "")
            is_ce = bool(node.get("constexpr")) or ("const " in t_str)
            if nm and is_ce and _is_int_or_bool_type(t_raw):
                for ch in (node.get("inner") or []):
                    ev = _eval_node(ch)
                    if ev is not None:
                        nid = node.get("id")
                        if nid:
                            id_vals[nid] = ev
                        fqn = "::".join([*scope, nm]) if scope else nm
                        fqn_vals[fqn] = ev
                        break
            return
        if k == "EnumConstantDecl":
            nm = node.get("name") or ""
            for ch in (node.get("inner") or []):
                ev = _eval_node(ch)
                if ev is not None:
                    nid = node.get("id")
                    if nid:
                        id_vals[nid] = ev
                    fqn = "::".join([*scope, nm]) if scope else nm
                    fqn_vals[fqn] = ev
                    break
            return
        for ch in (node.get("inner") or []):
            _collect(ch, scope)

    folded_count = 0
    if fold_constexpr:
        for _ in range(3):
            prev = len(id_vals) + len(fqn_vals)
            _collect(ast, [])
            if (len(id_vals) + len(fqn_vals)) == prev:
                break

        def _fold(node: Any) -> Any:
            nonlocal folded_count
            if isinstance(node, list):
                return [_fold(x) for x in node]
            if not isinstance(node, dict):
                return node
            kind = node.get("kind")
            if kind == "LambdaExpr":
                # Direct children of LambdaExpr are [CXXRecordDecl, capture_init_0, ..., CompoundStmt].
                # NEVER fold capture_init DeclRefExpr nodes into literals, or faial-drf fails with
                # `LambdaExpr capture init not resolvable to a name`.
                if "inner" in node and isinstance(node["inner"], list):
                    node["inner"] = [
                        _fold(ch) if (isinstance(ch, dict) and ch.get("kind") in ("CXXRecordDecl", "CompoundStmt")) else ch
                        for ch in node["inner"]
                    ]
                return node
            if kind == "DeclRefExpr":
                rd = node.get("referencedDecl") or {}
                if rd.get("kind") == "ParmVarDecl":
                    return node
                rid = rd.get("id")
                val = id_vals.get(rid) if rid else None
                if val is None:
                    nm = rd.get("name")
                    quals = node.get("qualifier") or rd.get("qualifier") or []
                    q_parts = [q.get("name", "") for q in quals if isinstance(q, dict) and q.get("name")]
                    # Only fall back to FQN lookup when explicitly qualified (`Policy::kVal`)
                    # or when Clang IDs are unavailable; NEVER shadow an unqualified local VarDecl
                    # whose Clang ID is absent from `id_vals` with an unrelated global constexpr.
                    if nm and (q_parts or not rid):
                        fqn = "::".join([*q_parts, nm]) if q_parts else nm
                        val = fqn_vals.get(fqn)
                if val is not None:
                    t_obj = node.get("type")
                    t_name = str(t_obj.get("qualType") or t_obj.get("name") or "") if isinstance(t_obj, dict) else str(t_obj or "")
                    folded_count += 1
                    if "bool" in t_name:
                        return {"kind": "CXXBoolLiteralExpr", "type": t_obj or {"qualType": "bool"}, "value": bool(val)}
                    return {"kind": "IntegerLiteral", "type": t_obj or {"qualType": "int"}, "value": str(int(val))}
            if "inner" in node and isinstance(node["inner"], list):
                node["inner"] = [_fold(ch) for ch in node["inner"]]
            return node

        ast = _fold(ast)

    def _has_dependent_array(nd: Any) -> bool:
        if isinstance(nd, dict):
            if nd.get("kind") == "DependentSizedArrayType":
                return True
            return any(_has_dependent_array(v) for v in nd.values() if isinstance(v, (dict, list)))
        if isinstance(nd, list):
            return any(_has_dependent_array(x) for x in nd if isinstance(x, (dict, list)))
        return False

    def _has_template_arg(nd: Any) -> bool:
        return isinstance(nd, dict) and any(
            isinstance(g, dict) and g.get("kind") == "TemplateArgument" for g in (nd.get("inner") or [])
        )

    def _refs_template_parm(nd: Any) -> bool:
        if isinstance(nd, dict):
            if nd.get("kind") == "DeclRefExpr":
                rd = nd.get("referencedDecl")
                if isinstance(rd, dict) and rd.get("kind") == "NonTypeTemplateParmDecl":
                    return True
            return any(_refs_template_parm(v) for v in nd.values() if isinstance(v, (dict, list)))
        if isinstance(nd, list):
            return any(_refs_template_parm(x) for x in nd if isinstance(x, (dict, list)))
        return False

    def _is_global_fn(nd: Any) -> bool:
        if not isinstance(nd, dict) or nd.get("kind") != "FunctionDecl":
            return False
        return any(isinstance(ch, dict) and ch.get("kind") == "CUDAGlobalAttr" for ch in (nd.get("inner") or []))

    pruned_dependent_templates = 0

    def _prune_dep_templates(node: Any) -> Any:
        nonlocal pruned_dependent_templates
        if not isinstance(node, dict):
            return node
        if "inner" in node and isinstance(node["inner"], list):
            new_in = []
            for ch in node["inner"]:
                if isinstance(ch, dict) and ch.get("kind") == "FunctionTemplateDecl" and isinstance(ch.get("inner"), list):
                    fn_decls = [s for s in ch["inner"] if isinstance(s, dict) and s.get("kind") == "FunctionDecl"]
                    has_any_ta = any(_has_template_arg(f) for f in fn_decls)
                    kept = []
                    pruned_here = 0
                    for sub in ch["inner"]:
                        is_uninst_fn = (
                            isinstance(sub, dict)
                            and sub.get("kind") == "FunctionDecl"
                            and (
                                _has_dependent_array(sub)
                                or (_is_global_fn(sub) and _refs_template_parm(sub))
                                or ((not _has_template_arg(sub)) and has_any_ta)
                            )
                        )
                        if is_uninst_fn:
                            pruned_dependent_templates += 1
                            pruned_here += 1
                            continue
                        kept.append(_prune_dep_templates(sub))
                    has_fn = any(isinstance(sub, dict) and sub.get("kind") == "FunctionDecl" for sub in kept)
                    if pruned_here > 0 and not has_fn:
                        continue
                    ch["inner"] = kept
                    new_in.append(ch)
                else:
                    new_in.append(_prune_dep_templates(ch))
            node["inner"] = new_in
        return node

    ast = _prune_dep_templates(ast)

    pruned_globals: list[str] = []
    if kernel_filter:
        kf_base = kernel_filter.split("<", 1)[0].strip()

        def _prune(node: Any) -> Any:
            if not isinstance(node, dict):
                return node
            if "inner" in node and isinstance(node["inner"], list):
                new_in = []
                for ch in node["inner"]:
                    if _is_global_fn(ch):
                        nm = str(ch.get("name") or "")
                        if kf_base and kf_base not in nm:
                            pruned_globals.append(nm)
                            continue
                    pruned_ch = _prune(ch)
                    if (
                        isinstance(pruned_ch, dict)
                        and pruned_ch.get("kind") == "FunctionTemplateDecl"
                        and not any(isinstance(s, dict) and s.get("kind") == "FunctionDecl" for s in (pruned_ch.get("inner") or []))
                    ):
                        continue
                    new_in.append(pruned_ch)
                node["inner"] = new_in
            return node
        ast = _prune(ast)

    kernel_params: set[str] = set()
    kernel_mem_widths: dict[str, dict[str, Any]] = {}
    kernel_mutable_loop_vars: dict[str, list[str]] = {}
    kernel_launch_bounds: dict[str, int] = {}
    kernel_names_present: set[str] = set()
    _src_lines_cache: dict[str, list[str]] = {}

    def _extract_launch_bounds(nd: dict[str, Any]) -> int | None:
        loc = nd.get("loc") or {}
        fpath = str(loc.get("file") or "")
        line_no = loc.get("line")
        if not fpath or not isinstance(line_no, int) or line_no <= 0:
            return None
        lines = _src_lines_cache.get(fpath)
        if lines is None:
            try:
                lines = Path(fpath).read_text(encoding="utf-8", errors="ignore").splitlines()
            except OSError:
                lines = []
            _src_lines_cache[fpath] = lines
        if not lines:
            return None
        lo = max(0, line_no - 3)
        hi = min(len(lines), line_no + 1)
        snippet = "\n".join(lines[lo:hi])
        m_lb = _LAUNCH_BOUNDS_RE.search(snippet)
        return int(m_lb.group(1)) if m_lb else None

    def _collect_kernel_meta(node: Any) -> None:
        if not isinstance(node, dict):
            return
        if _is_global_fn(node):
            kn = str(node.get("name") or "").strip()
            if kn:
                kernel_names_present.add(kn)
                lb_val = _extract_launch_bounds(node)
                if lb_val is not None and lb_val > 0:
                    prev_lb = kernel_launch_bounds.get(kn)
                    kernel_launch_bounds[kn] = min(prev_lb, lb_val) if prev_lb is not None else lb_val
            smem_bytes: set[int] = set()
            smem_decl_count = 0
            has_narrow_ptr_cast = False
            global_bytes: set[int] = set()
            mut_loop_vars: set[str] = set()

            for ch in (node.get("inner") or []):
                if isinstance(ch, dict) and ch.get("kind") == "ParmVarDecl":
                    pnm = str(ch.get("name") or "").strip()
                    if pnm:
                        kernel_params.add(pnm)
                    qt = str((ch.get("type") or {}).get("qualType") or "") if isinstance(ch.get("type"), dict) else ""
                    if "*" in qt:
                        eb = _type_elem_bytes(qt)
                        if eb is not None:
                            global_bytes.add(eb)

            def _walk_body(nd: Any, loop_depth: int, outer_var_ids: set[str], local_in_loop_ids: set[str]) -> None:
                nonlocal smem_decl_count, has_narrow_ptr_cast
                if not isinstance(nd, dict):
                    return
                k = nd.get("kind")
                if k == "VarDecl":
                    vid = str(nd.get("id") or "")
                    in_ch = nd.get("inner") or []
                    is_shared = any(isinstance(c, dict) and c.get("kind") == "CUDASharedAttr" for c in in_ch)
                    if is_shared:
                        smem_decl_count += 1
                        eb = _type_elem_bytes(nd.get("type"))
                        if eb is not None:
                            smem_bytes.add(eb)
                    if vid:
                        if loop_depth == 0:
                            outer_var_ids.add(vid)
                        else:
                            local_in_loop_ids.add(vid)
                elif k in ("CStyleCastExpr", "CXXReinterpretCastExpr"):
                    qt = str((nd.get("type") or {}).get("qualType") or "") if isinstance(nd.get("type"), dict) else ""
                    if "*" in qt:
                        eb = _type_elem_bytes(qt)
                        if eb is not None:
                            global_bytes.add(eb)
                            if eb <= 4:
                                has_narrow_ptr_cast = True
                elif k in ("BinaryOperator", "CompoundAssignOperator") and loop_depth > 0:
                    op = str(nd.get("opcode") or "")
                    if op in ("=", "^=", "+=", "-=", "&=", "|="):
                        lhs = (nd.get("inner") or [None])[0]
                        if isinstance(lhs, dict) and lhs.get("kind") == "DeclRefExpr":
                            rd = lhs.get("referencedDecl") or {}
                            rid = str(rd.get("id") or "")
                            rnm = str(rd.get("name") or "")
                            if rid and rid in outer_var_ids and rid not in local_in_loop_ids and rnm:
                                mut_loop_vars.add(rnm)

                if k in ("ForStmt", "WhileStmt", "DoStmt"):
                    # Snapshot outer vars visible before entering this loop; loop-init VarDecls belong to the loop.
                    sub_local = set(local_in_loop_ids)
                    in_ch = nd.get("inner") or []
                    if k == "ForStmt" and in_ch:
                        # ForStmt children: [init, condVar, cond, inc, body]. Mark init VarDecls as loop-local
                        # so `for (int k = 0; ...; ++k)` is NOT flagged as outer mutable state.
                        def _mark_init_decls(x: Any) -> None:
                            if not isinstance(x, dict):
                                return
                            if x.get("kind") == "VarDecl" and x.get("id"):
                                sub_local.add(str(x["id"]))
                            for c2 in (x.get("inner") or []):
                                _mark_init_decls(c2)
                        _mark_init_decls(in_ch[0])
                    for c in in_ch:
                        _walk_body(c, loop_depth + 1, outer_var_ids, sub_local)
                    return

                for c in (nd.get("inner") or []):
                    _walk_body(c, loop_depth, outer_var_ids, local_in_loop_ids)

            _walk_body(node, 0, set(), set())
            if kn:
                prev = kernel_mem_widths.get(kn)
                if prev:
                    smem_bytes.update(prev["smem_bytes"])
                    smem_decl_count = max(smem_decl_count, prev["smem_decl_count"])
                    has_narrow_ptr_cast = has_narrow_ptr_cast or prev["has_narrow_ptr_cast"]
                    global_bytes.update(prev["global_bytes"])
                kernel_mem_widths[kn] = {
                    "smem_bytes": sorted(smem_bytes),
                    "smem_decl_count": smem_decl_count,
                    "has_narrow_ptr_cast": has_narrow_ptr_cast,
                    "global_bytes": sorted(global_bytes),
                    "global_max_bytes": max(global_bytes) if global_bytes else 4,
                }
                if mut_loop_vars:
                    prev_m = set(kernel_mutable_loop_vars.get(kn) or [])
                    kernel_mutable_loop_vars[kn] = sorted(prev_m | mut_loop_vars)
        for ch in (node.get("inner") or []):
            _collect_kernel_meta(ch)

    _collect_kernel_meta(ast)

    meta = {
        "folded_constants": folded_count,
        "resolved_total": len(id_vals),
        "pruned_globals": pruned_globals,
        "pruned_dependent_templates": pruned_dependent_templates,
        "kernel_params": sorted(kernel_params),
        "kernel_mem_widths": kernel_mem_widths,
        "kernel_mutable_loop_vars": kernel_mutable_loop_vars,
        "kernel_launch_bounds": kernel_launch_bounds,
        "kernel_names_present": sorted(kernel_names_present),
    }
    return ast, meta


def _extract_arch_num(arch: str) -> int:
    m = re.search(r"(\d{2,3})", arch)
    return int(m.group(1)) * 10 if m else 890


def _build_template_wrapper(
    src_path: Path,
    instantiations: list[str],
    shims_path: str | None,
    work_dir: Path,
) -> Path:
    lines = []
    if shims_path:
        lines.append(f'#include "{shims_path}"')
    lines.append(f'#include "{src_path.resolve()}"')
    for inst in instantiations:
        s = inst.strip()
        if not s:
            continue
        if s.startswith("template ") or s.startswith("namespace "):
            lines.append(s if s.endswith(";") or s.endswith("}") else f"{s};")
        else:
            lines.append(f"template __global__ void {s};")
    h = hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()[:10]
    wrap = work_dir / f"faial_wrap_{h}.cu"
    wrap.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return wrap


def run_faial(
    target: Path,
    *,
    mode: str = "drf",
    block_dim: str = "128",
    grid_dim: str | None = None,
    arch: str = "sm_89",
    kernel: str | None = None,
    include_dirs: list[Path] | None = None,
    defines: list[str] | None = None,
    params: list[str] | None = None,
    instantiations: list[str] | None = None,
    fold_constexpr: bool = True,
    rules_path: Path | None = None,
    shims_path: Path | None = None,
    timeout_secs: int = 45,
    z3_timeout_ms: int = 15000,
    logic: str | None = None,
    array_name: str | None = None,
    strict_cost: bool = False,
    ua_overfetch_ratio: float = 2.0,
    image: str = FAIAL_DOCKER_IMAGE_DEFAULT,
    auto_build: bool | None = None,
    reuse_mode: str | None = None,
) -> dict[str, Any]:
    """Run Faial (`drf`, `bc`, `ua`, `ua-sat`, `active`, `cost`, or `all`) over a reusable warm Docker session."""
    if not target.exists():
        raise RuntimeError(f"Faial target not found: `{target}`")
    if rules_path is not None and not rules_path.is_file():
        raise RuntimeError(f"Faial `--rules` file not found: `{rules_path}`")
    if shims_path is not None and not shims_path.is_file():
        raise RuntimeError(f"Faial `--shims` file not found: `{shims_path}`")

    inc_dirs = [Path(d).resolve() for d in (include_dirs or [])]
    if target.parent.resolve() not in inc_dirs:
        inc_dirs.append(target.parent.resolve())
    for anc in target.resolve().parents:
        if anc.name in ("src", "csrc") and anc not in inc_dirs:
            inc_dirs.append(anc)
            break

    if mode == "all":
        modes_to_run = ["drf", "bc", "ua"]
    elif mode == "cost":
        modes_to_run = ["bc", "ua"]
    elif mode in ("drf", "bc", "ua", "ua-sat", "active", "count"):
        modes_to_run = [mode]
    else:
        raise RuntimeError(f"Unsupported faial mode `{mode}` (expected drf|bc|ua|ua-sat|active|cost|all)")

    tmp_root = get_work_tmp_root()
    work_dir = Path(tempfile.mkdtemp(prefix="gd_faial_", dir=str(tmp_root)))
    exec_tmp = work_dir / "tmp"
    exec_tmp.mkdir(parents=True, exist_ok=True)
    try:
        cat_shim = work_dir / "cu-to-json"
        cat_shim.write_text(_CAT_JSON_SHIM_SH, encoding="utf-8")
        os.chmod(cat_shim, 0o755)

        warp_shim_file = work_dir / "faial_warp_shims.h"
        warp_shim_file.write_text(_WARP_SHIMS_CUH, encoding="utf-8")

        actual_target = target.resolve()
        wrapper_used: str | None = None
        if instantiations:
            actual_target = _build_template_wrapper(
                actual_target,
                instantiations,
                str(shims_path.resolve()) if shims_path is not None else None,
                work_dir,
            )
            wrapper_used = str(actual_target)

        required_paths: list[Path] = [target.resolve(), *inc_dirs, work_dir]
        ro_paths: list[Path] = [target.resolve(), *inc_dirs]
        if rules_path is not None:
            required_paths.append(rules_path.resolve())
            ro_paths.append(rules_path.resolve())
        if shims_path is not None:
            required_paths.append(shims_path.resolve())
            ro_paths.append(shims_path.resolve())

        arch_num = _extract_arch_num(arch)
        precomputed_cache: dict[bool, tuple[Path | None, str | None, dict[str, Any]]] = {}

        with acquire_docker_session(
            "faial",
            image=image,
            required_paths=required_paths,
            rw_paths=[work_dir],
            ro_paths=ro_paths,
            reuse_mode=reuse_mode,
            auto_build=auto_build,
        ) as session:
            docker_meta = session.meta()

            def _get_precomputed_json(for_cost: bool) -> tuple[Path | None, str | None, dict[str, Any]]:
                if for_cost in precomputed_cache:
                    return precomputed_cache[for_cost]
                clang_flags: list[str] = ["--print-id"]
                for d in inc_dirs:
                    clang_flags.extend(["-I", str(d)])
                clang_flags.extend(["-U__CUDA_ARCH__", f"-D__CUDA_ARCH__={arch_num}"])
                for df in (defines or []):
                    clang_flags.append(f"-D{df}")
                if shims_path is not None:
                    clang_flags.extend(["-include", str(shims_path.resolve())])
                if for_cost:
                    clang_flags.extend(["-include", str(warp_shim_file)])

                cmd = session.exec_argv(
                    "/opt/faial/bin/cu-to-json",
                    [str(actual_target), *clang_flags],
                    env={
                        "LD_LIBRARY_PATH": "/opt/faial/lib",
                        "TMPDIR": str(exec_tmp),
                    },
                )
                res = run_cmd(cmd, timeout=timeout_secs)
                if res.returncode != 0:
                    err_msg = (res.stderr or res.stdout or "").strip()[-400:]
                    precomputed_cache[for_cost] = (None, f"cu-to-json failed (rc={res.returncode}): {err_msg}", {})
                    return precomputed_cache[for_cost]
                try:
                    ast = json.loads(res.stdout)
                except Exception as exc:
                    precomputed_cache[for_cost] = (None, f"cu-to-json emitted invalid JSON: {exc}", {})
                    return precomputed_cache[for_cost]
                folded_ast, meta = fold_cu_to_json_ast(
                    ast,
                    fold_constexpr=fold_constexpr,
                    kernel_filter=(kernel or ""),
                )
                out_json = work_dir / ("ast_cost.json" if for_cost else "ast_drf.json")
                out_json.write_text(json.dumps(folded_ast), encoding="utf-8")
                precomputed_cache[for_cost] = (out_json, None, meta)
                return precomputed_cache[for_cost]

            drf_res: dict[str, Any] | None = None
            cost_results: dict[str, Any] = {}
            failures: list[str] = []
            cost_warnings: list[str] = []
            all_warnings: list[str] = []
            all_notes: list[str] = []
            kernels_analyzed: list[str] = []
            ast_meta: dict[str, Any] = {}

            def _lookup_kmeta(table: dict[str, Any], kname: str) -> Any:
                if kname in table:
                    return table[kname]
                base = kname.split("<", 1)[0].strip()
                if base in table:
                    return table[base]
                short = base.split("::")[-1].strip()
                return table.get(short)

            def _run_cost_helper(metric_name: str, extra_flags: list[str], exec_env_in: dict[str, str]) -> dict[str, dict[str, Any]]:
                """Run a fast auxiliary `faial-cost` pass (e.g. --warp-size 8/16 or --metric count) on the cached AST."""
                h_args = ["--metric", metric_name, "-b", str(block_dim), "--json", *extra_flags]
                if metric_name == "bc":
                    h_args.append("--bc-delin")
                if grid_dim:
                    h_args.extend(["-g", str(grid_dim)])
                for p in (params or []):
                    h_args.extend(["-p", p])
                h_args.append(str(actual_target))
                try:
                    h_proc = run_cmd(session.exec_argv("/opt/faial/bin/faial-cost", h_args, env=exec_env_in), timeout=timeout_secs)
                    if h_proc.returncode != 0:
                        return {}
                    h_comb = (h_proc.stdout or "") + "\n" + (h_proc.stderr or "")
                    h_out: dict[str, dict[str, Any]] = {}
                    for h_obj in parse_mixed_json_objects(h_comb):
                        for hk in (h_obj.get("kernels") or []):
                            if isinstance(hk, dict):
                                hkn = str(hk.get("kernel_name") or hk.get("name") or "")
                                if hkn:
                                    h_out[hkn] = hk
                    return h_out
                except Exception:
                    return {}

            for m in modes_to_run:
                t0 = time.monotonic()
                is_drf = (m == "drf")
                json_path, parse_err, meta = _get_precomputed_json(for_cost=not is_drf)
                if meta:
                    ast_meta = meta
                if parse_err or json_path is None:
                    elapsed_ms = int((time.monotonic() - t0) * 1000)
                    failures.append(f"FAIAL_{m.upper()}_PARSE_ERROR: {parse_err}")
                    if is_drf:
                        drf_res = {"verdict": "PARSE_ERROR", "exit_code": 2, "kernels": [], "races": [], "warnings": [], "notes": [], "elapsed_ms": elapsed_ms}
                    else:
                        cost_results[m] = {"verdict": "PARSE_ERROR", "exit_code": 2, "max_numeric_cost": None, "kernels": [], "warnings": [], "elapsed_ms": elapsed_ms}
                    continue

                lb_tbl = (ast_meta or {}).get("kernel_launch_bounds") or {}
                k_present = (ast_meta or {}).get("kernel_names_present") or []
                req_threads = _parse_block_dim_threads(str(block_dim))
                eff_block_dim = str(block_dim)
                if req_threads is not None and k_present:
                    present_lbs = [lb_tbl.get(kn) for kn in k_present]
                    if all(isinstance(v, int) and 0 < v < req_threads for v in present_lbs) and len(set(present_lbs)) == 1:
                        eff_lb = int(present_lbs[0])
                        eff_block_dim = str(eff_lb)
                        note_lb = (
                            f"Launch-bounds clamp: {', '.join(k_present[:3])} declares __launch_bounds__({eff_lb}) "
                            f"< requested -b {block_dim}; analyzing at -b {eff_lb}."
                        )
                        if note_lb not in all_notes:
                            all_notes.append(note_lb)

                exec_env = {
                    "LD_LIBRARY_PATH": "/opt/faial/lib",
                    "PATH": f"{work_dir}:/opt/faial/bin:/usr/local/bin:/usr/bin:/bin",
                    "GD_PRECOMPUTED_JSON": str(json_path),
                    "TMPDIR": str(exec_tmp),
                }
                if is_drf:
                    prog = "/opt/faial/bin/faial-drf"
                    tool_args = [
                        f"--cu-to-json={cat_shim}",
                        "-b", eff_block_dim,
                        "--ignore-warp-ops",
                        "--opaque-calls=skip-without-arrays",
                        "--assume-delin",
                        "-t", str(z3_timeout_ms),
                        "--json",
                    ]
                    if grid_dim:
                        tool_args.extend(["-g", str(grid_dim)])
                    if rules_path is not None:
                        tool_args.append(f"--rules={rules_path.resolve()}")
                    # Note: `--kernel` filtering is already enforced cleanly at AST level in
                    # `fold_cu_to_json_ast` (matching both base names like `k_foo` and templated
                    # specs like `k_foo<128, 2>` without `faial-drf`'s exact-name rc=123 mismatch).
                    if logic:
                        tool_args.append(f"--logic={logic}")
                    if array_name:
                        tool_args.append(f"--array={array_name}")
                    for p in (params or []):
                        tool_args.extend(["-p", p])
                    tool_args.append(str(actual_target))
                else:
                    prog = "/opt/faial/bin/faial-cost"
                    tool_args = [
                        "--metric", m,
                        "-b", eff_block_dim,
                        "--json",
                    ]
                    if m == "bc":
                        tool_args.append("--bc-delin")
                    if grid_dim:
                        tool_args.extend(["-g", str(grid_dim)])
                    for p in (params or []):
                        tool_args.extend(["-p", p])
                    tool_args.append(str(actual_target))

                cmd = session.exec_argv(prog, tool_args, env=exec_env)
                try:
                    proc = run_cmd(cmd, timeout=timeout_secs)
                    timed_out = False
                    combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
                    rc = proc.returncode
                except Exception as exc:
                    timed_out = "Timeout" in type(exc).__name__ or "timed out" in str(exc).lower()
                    combined = str(exc)
                    rc = 124

                elapsed_ms = int((time.monotonic() - t0) * 1000)
                qfbv_notes = list(dict.fromkeys(nm.group(0).strip() for nm in _FAIAL_QF_BV_NOTE_RE.finditer(combined)))
                raw_warns = list(dict.fromkeys(wm.group(0).strip() for wm in _FAIAL_WARN_RE.finditer(combined)))
                fatals = list(dict.fromkeys(re.sub(r"\s+", " ", fm.group(0)).strip() for fm in _FAIAL_FATAL_RE.finditer(combined)))

                objs = parse_mixed_json_objects(combined)
                parsed_kernels: list[dict[str, Any]] = []
                parsed_rejected: list[dict[str, Any]] = []
                for obj in objs:
                    if isinstance(obj.get("kernels"), list):
                        parsed_kernels.extend(k for k in obj["kernels"] if isinstance(k, dict))
                    if isinstance(obj.get("rejected"), list):
                        parsed_rejected.extend(r for r in obj["rejected"] if isinstance(r, dict))

                if is_drf:
                    # Mixed-launch-bounds DRF re-verification: if a multi-kernel file was run at `-b 128`
                    # and a kernel declaring `__launch_bounds__(32)` reported a race/error (e.g. impossible
                    # thread t1=(32,0,0)), re-verify that kernel at its real `-b 32` before reporting races.
                    eff_threads = _parse_block_dim_threads(eff_block_dim)
                    if eff_threads is not None and lb_tbl and parsed_kernels and not timed_out and rc == 0:
                        reverify_by_lb: dict[int, set[str]] = {}
                        for k_ent in parsed_kernels:
                            kn_i = str(k_ent.get("kernel_name") or k_ent.get("name") or "")
                            st_i = str(k_ent.get("status") or "").lower()
                            has_issue = bool(k_ent.get("errors") or k_ent.get("races") or (st_i and st_i not in ("drf", "ok", "pass")))
                            if not has_issue or not kn_i:
                                continue
                            k_lb = _lookup_kmeta(lb_tbl, kn_i)
                            if isinstance(k_lb, int) and 0 < k_lb < eff_threads:
                                reverify_by_lb.setdefault(k_lb, set()).add(kn_i.split("<", 1)[0].split("::")[-1].strip())
                        if reverify_by_lb:
                            try:
                                base_ast = json.loads(json_path.read_text(encoding="utf-8"))
                            except Exception:
                                base_ast = None
                            if isinstance(base_ast, dict):
                                def _keep_only_bases(nd: Any, keep_set: set[str]) -> Any:
                                    if not isinstance(nd, dict):
                                        return nd
                                    if "inner" in nd and isinstance(nd["inner"], list):
                                        kept_in = []
                                        for ch in nd["inner"]:
                                            if (
                                                isinstance(ch, dict)
                                                and ch.get("kind") == "FunctionDecl"
                                                and any(isinstance(a, dict) and a.get("kind") == "CUDAGlobalAttr" for a in (ch.get("inner") or []))
                                            ):
                                                nm = str(ch.get("name") or "")
                                                if nm not in keep_set:
                                                    continue
                                            pr = _keep_only_bases(ch, keep_set)
                                            if (
                                                isinstance(pr, dict)
                                                and pr.get("kind") == "FunctionTemplateDecl"
                                                and not any(isinstance(s, dict) and s.get("kind") == "FunctionDecl" for s in (pr.get("inner") or []))
                                            ):
                                                continue
                                            kept_in.append(pr)
                                        nd = {**nd, "inner": kept_in}
                                    return nd

                                replacements: dict[str, dict[str, Any]] = {}
                                for k_lb, base_names in reverify_by_lb.items():
                                    sub_ast = _keep_only_bases(base_ast, base_names)
                                    sub_json = work_dir / f"ast_drf_lb_{k_lb}.json"
                                    sub_json.write_text(json.dumps(sub_ast), encoding="utf-8")
                                    sub_env = {**exec_env, "GD_PRECOMPUTED_JSON": str(sub_json)}
                                    sub_args = list(tool_args)
                                    bi = sub_args.index("-b")
                                    sub_args[bi + 1] = str(k_lb)
                                    try:
                                        sub_p = run_cmd(session.exec_argv(prog, sub_args, env=sub_env), timeout=timeout_secs)
                                        if sub_p.returncode == 0:
                                            sub_comb = (sub_p.stdout or "") + "\n" + (sub_p.stderr or "")
                                            for sub_obj in parse_mixed_json_objects(sub_comb):
                                                for sk in (sub_obj.get("kernels") or []):
                                                    if isinstance(sk, dict):
                                                        skn = str(sk.get("kernel_name") or sk.get("name") or "")
                                                        if skn:
                                                            replacements[skn] = sk
                                    except Exception:
                                        continue
                                if replacements:
                                    new_parsed: list[dict[str, Any]] = []
                                    for k_ent in parsed_kernels:
                                        kn_i = str(k_ent.get("kernel_name") or k_ent.get("name") or "")
                                        if kn_i in replacements:
                                            rep_k = replacements[kn_i]
                                            k_lb = _lookup_kmeta(lb_tbl, kn_i)
                                            rep_st = str(rep_k.get("status") or "").lower()
                                            rep_ok = not (rep_k.get("errors") or rep_k.get("races")) and (not rep_st or rep_st in ("drf", "ok", "pass"))
                                            if rep_ok:
                                                note_rv = (
                                                    f"Launch-bounds re-verify: {kn_i} declares __launch_bounds__({k_lb}) "
                                                    f"< -b {eff_block_dim}; re-verified at -b {k_lb} -> DRF PASS "
                                                    f"(eliminated impossible tid >= {k_lb} witness)."
                                                )
                                                if note_rv not in all_notes:
                                                    all_notes.append(note_rv)
                                            new_parsed.append(rep_k)
                                        else:
                                            new_parsed.append(k_ent)
                                    parsed_kernels = new_parsed

                    races: list[str] = []
                    race_witnesses: list[dict[str, Any]] = []
                    unknowns_found: list[str] = []
                    k_names: list[str] = []
                    has_cidd_only_race = False

                    def _extract_witnesses(kn_i: str, err_list: Any) -> tuple[list[str], list[dict[str, Any]], bool]:
                        if not isinstance(err_list, list):
                            return [], [], False
                        summaries: list[str] = []
                        structured: list[dict[str, Any]] = []
                        seen_keys: set[tuple[str, str, str, str, str]] = set()
                        approxs: set[str] = set()
                        for err in err_list:
                            if not isinstance(err, dict):
                                continue
                            approx = str(err.get("approx_analysis") or "EXACT").strip() or "EXACT"
                            approxs.add(approx)
                            ce = err.get("counter_example") or {}
                            t1 = ce.get("task1") or {}
                            t2 = ce.get("task2") or {}
                            loc1_d = t1.get("location") or {}
                            loc2_d = t2.get("location") or {}
                            f1 = str(loc1_d.get("filename") or "")
                            l1 = loc1_d.get("line")
                            f2 = str(loc2_d.get("filename") or "")
                            l2 = loc2_d.get("line")
                            loc1 = f"{Path(f1).name}:{l1}" if f1 and l1 is not None else (f1 or "?")
                            loc2 = f"{Path(f2).name}:{l2}" if f2 and l2 is not None else (f2 or "?")
                            m1 = str(t1.get("mode") or "?")
                            m2 = str(t2.get("mode") or "?")
                            key = (approx, loc1, m1, loc2, m2)
                            if key in seen_keys:
                                continue
                            seen_keys.add(key)
                            lc1 = t1.get("locals") or {}
                            lc2 = t2.get("locals") or {}
                            tid1 = f"({lc1.get('threadIdx.x', '?')},{lc1.get('threadIdx.y', '0')},{lc1.get('threadIdx.z', '0')})"
                            tid2 = f"({lc2.get('threadIdx.x', '?')},{lc2.get('threadIdx.y', '0')},{lc2.get('threadIdx.z', '0')})"
                            idxs = ce.get("indices")
                            idx_s = f"[{','.join(str(x) for x in idxs)}]" if isinstance(idxs, list) and idxs else "?"
                            if loc1 == loc2:
                                desc = f"{kn_i} [{approx}] {loc1} (t1={tid1} {m1} vs t2={tid2} {m2}, idx={idx_s})"
                            else:
                                desc = f"{kn_i} [{approx}] {loc1} (t1={tid1} {m1}) vs {loc2} (t2={tid2} {m2}, idx={idx_s})"
                            summaries.append(desc)
                            structured.append({
                                "kernel": kn_i,
                                "approx_analysis": approx,
                                "loc1": {"filename": f1, "line": l1, "mode": m1, "tid": tid1},
                                "loc2": {"filename": f2, "line": l2, "mode": m2, "tid": tid2},
                                "indices": idxs if isinstance(idxs, list) else [],
                                "summary": desc,
                            })
                        cidd_only = bool(approxs) and approxs.issubset({"CIDD", "CI", "DD"})
                        return summaries, structured, cidd_only

                    for k in parsed_kernels:
                        kn = str(k.get("kernel_name") or k.get("name") or "")
                        if kn:
                            k_names.append(kn)
                            if kn not in kernels_analyzed:
                                kernels_analyzed.append(kn)
                        st = str(k.get("status") or "").lower()
                        raw_errs = k.get("errors") or k.get("races")
                        w_sums, w_struct, cidd_only = _extract_witnesses(kn, raw_errs)
                        if w_struct:
                            race_witnesses.extend(w_struct)
                        if cidd_only:
                            has_cidd_only_race = True
                        if w_sums:
                            races.extend(w_sums)
                        elif raw_errs:
                            races.append(f"{kn}: {raw_errs}")
                        elif st and st not in ("drf", "ok", "pass"):
                            races.append(f"{kn}: {st}")
                        if k.get("unknowns"):
                            unknowns_found.append(f"{kn}: {k.get('unknowns')}")
                    if not parsed_kernels and re.search(r"is DRF!", combined):
                        for km in re.finditer(r"Kernel '([^']+)' is DRF!", combined):
                            if km.group(1) not in kernels_analyzed:
                                kernels_analyzed.append(km.group(1))
                                k_names.append(km.group(1))
                    rejected_summaries: list[str] = []
                    rejected_struct: list[dict[str, Any]] = []
                    for rej in parsed_rejected:
                        r_kn = str(rej.get("kernel_name") or rej.get("name") or "?")
                        r_reason = str(rej.get("reason") or "rejected")
                        r_path = rej.get("path") if isinstance(rej.get("path"), list) else []
                        r_loc = rej.get("location") if isinstance(rej.get("location"), dict) else {}
                        r_fn = str(r_loc.get("filename") or "")
                        r_ln = r_loc.get("line")
                        loc_s = f"{Path(r_fn).name}:{r_ln}" if r_fn and r_ln is not None else r_fn
                        path_s = " -> ".join(str(x) for x in r_path) if r_path else ""
                        detail_parts = [r_reason]
                        if path_s:
                            detail_parts.append(f"via `{path_s}`")
                        if loc_s:
                            detail_parts.append(f"at {loc_s}")
                        r_desc = (
                            f"{r_kn} ({', '.join(detail_parts)}) -> "
                            "define/inline the callee or verify runtime DRF via `gpu_diag.py sanitize` (4/4) + `ncu` (`sass-conflicts`)."
                        )
                        rejected_summaries.append(r_desc)
                        rejected_struct.append({
                            "kernel_name": r_kn,
                            "reason": r_reason,
                            "path": [str(x) for x in r_path],
                            "location": {"filename": r_fn, "line": r_ln},
                            "summary": r_desc,
                        })
                    empty_kernels = (len(k_names) == 0 and rc == 0 and not races and not rejected_summaries)
                    # Downgrade benign Z3 QF_BV fallback warning to `notes` whenever Z3 decided the query cleanly
                    # (DRF or concrete RACE, without timeout, unknown, crash, rejection, or empty kernel list).
                    z3_decided = (
                        not timed_out
                        and rc == 0
                        and not unknowns_found
                        and not fatals
                        and not empty_kernels
                        and not rejected_summaries
                    )
                    if z3_decided and qfbv_notes:
                        qfbv_set = set(qfbv_notes)
                        warns = [w for w in raw_warns if w not in qfbv_set]
                        for n in qfbv_notes:
                            if n not in all_notes:
                                all_notes.append(n)
                    else:
                        warns = raw_warns
                    for w in warns:
                        if w not in all_warnings:
                            all_warnings.append(w)

                    verdict = "PASS"
                    if timed_out:
                        verdict = "TIMEOUT"
                        failures.append(f"FAIAL_DRF_TIMEOUT({timeout_secs}s)")
                    elif rc != 0 or races or unknowns_found or fatals:
                        verdict = "RACE" if (races or re.search(r"DATA RACE", combined, re.I)) else ("UNKNOWN" if unknowns_found else "ERROR")
                        if races:
                            for r_desc in races[:4]:
                                failures.append(f"FAIAL_DRF_{verdict}(rc={rc}): {r_desc}")
                            if has_cidd_only_race:
                                mut_tbl = (ast_meta or {}).get("kernel_mutable_loop_vars") or {}
                                mut_hits: list[str] = []
                                for w in race_witnesses:
                                    mv = _lookup_kmeta(mut_tbl, str(w.get("kernel") or ""))
                                    if mv:
                                        for vn in mv:
                                            if vn not in mut_hits:
                                                mut_hits.append(vn)
                                if mut_hits:
                                    failures.append(
                                        f"FAIAL_DRF_CIDD_HINT: over-approx [CIDD] likely from loop-carried mutable state "
                                        f"({', '.join(mut_hits[:4])}, e.g. `cur = nxt` / `cur ^= 1`) -> compute buffer slot "
                                        "directly from the loop counter (`int cur = step & 1; int nxt = cur ^ 1;`), "
                                        "or verify via `gpu_diag.py sanitize`."
                                    )
                                else:
                                    failures.append(
                                        "FAIAL_DRF_CIDD_HINT: over-approx [CIDD] on data-dependent index (e.g. __ballot_sync/__popc scatter) -> "
                                        "verify SMEM arrays with `--array <smem_name>` and prove global scatter via `gpu_diag.py sanitize`."
                                    )
                            trans_files = sorted({
                                Path(w["loc1"]["filename"]).name
                                for w in race_witnesses
                                if w.get("loc1", {}).get("filename")
                                and Path(w["loc1"]["filename"]).name != target.name
                            })
                            if trans_files and not kernel:
                                all_notes.append(
                                    f"DRF race witness(es) come from transitively included header(s) {', '.join(trans_files[:4])}: "
                                    "pass `--kernel <name>` to isolate or verify those header(s) directly with their own `-b <block_dim>`."
                                )
                        else:
                            failures.append(f"FAIAL_DRF_{verdict}(rc={rc}): {_summarize_faial_error(combined, fatals, unknowns_found)}")
                        if rejected_summaries:
                            failures.extend(f"FAIAL_DRF_REJECTED: {rs}" for rs in rejected_summaries[:5])
                    elif rejected_summaries:
                        verdict = "REJECTED"
                        failures.extend(f"FAIAL_DRF_REJECTED: {rs}" for rs in rejected_summaries[:5])
                    elif empty_kernels:
                        k_params_drf = (ast_meta or {}).get("kernel_params") or []
                        if k_params_drf:
                            verdict = "DROPPED_KERNEL"
                            p_preview = ", ".join(str(x) for x in k_params_drf[:6])
                            failures.append(
                                f"FAIAL_DRF_DROPPED_KERNEL: target __global__ kernel was present in AST (params={p_preview}) "
                                "but faial-drf returned 0 kernels -> verify runtime DRF via `gpu_diag.py sanitize` (4/4) + `ncu` (`sass-conflicts`)."
                            )
                        else:
                            verdict = "EMPTY_KERNELS"
                            failures.append(
                                "FAIAL_DRF_EMPTY_KERNELS: 0 __global__ kernels analyzed (if targeting a .cuh header, pass `--instantiate 'k<...>(...)'`)."
                            )
                    if warns:
                        failures.extend(f"FAIAL_DRF_WARNING: {w}" for w in warns[:5])
                    drf_res = {
                        "verdict": verdict,
                        "exit_code": rc,
                        "kernels": k_names,
                        "rejected": rejected_struct,
                        "races": races,
                        "race_witnesses": race_witnesses,
                        "unknowns": unknowns_found,
                        "warnings": warns,
                        "notes": qfbv_notes if z3_decided else [],
                        "elapsed_ms": elapsed_ms,
                    }
                else:
                    k_params = set((ast_meta or {}).get("kernel_params") or [])
                    k_widths_tbl = (ast_meta or {}).get("kernel_mem_widths") or {}
                    k_costs: list[dict[str, Any]] = []
                    k_errs: list[str] = []
                    for k in parsed_kernels:
                        kn = str(k.get("kernel_name") or k.get("name") or "")
                        if kn and kn not in kernels_analyzed:
                            kernels_analyzed.append(kn)
                        if "error" in k and k["error"]:
                            k_errs.append(f"{kn}: {k['error']}")
                            k_costs.append({"kernel": kn, "error": str(k["error"])})
                            continue
                        tc_raw = str(k.get("total_cost") if k.get("total_cost") is not None else "").strip()
                        tc_int: int | None = int(tc_raw) if re.fullmatch(r"\d+", tc_raw) else None
                        k_costs.append({
                            "kernel": kn,
                            "total_cost": tc_raw,
                            "numeric_cost": tc_int,
                            "exact_index": int(k.get("exact_index") or 0),
                            "approximate_index": int(k.get("approximate_index") or 0),
                            "total_index": int(k.get("total_index") or 0),
                            "total_loop": int(k.get("total_loop") or 0),
                        })

                    empty_kernels = (len(k_costs) == 0)
                    base_clean = (not timed_out and rc == 0 and not fatals and not empty_kernels and not k_errs)
                    cost_notes: list[str] = []

                    # Hardware sub-warp bank-conflict refinement for 16B (uint4, 4 quarter-warps of 8 threads)
                    # and 8B (uint2, 2 half-warps of 16 threads) SMEM arrays. Default faial-cost --warp-size 32
                    # models all 32 lanes as 4B words, emitting a false 4-way (3/access) or 2-way (1/access)
                    # conflict on clean linear uint4/uint2 SMEM!
                    if m == "bc" and base_clean:
                        need_ws: dict[int, list[dict[str, Any]]] = {}
                        mixed_probe: list[tuple[int, dict[str, Any]]] = []
                        for kc in k_costs:
                            if kc.get("error"):
                                continue
                            has_nz = (kc.get("numeric_cost") is not None and kc["numeric_cost"] > 0) or (
                                kc.get("numeric_cost") is None and bool(kc.get("total_cost"))
                            )
                            if not has_nz:
                                continue
                            km = _lookup_kmeta(k_widths_tbl, kc["kernel"]) or {}
                            sbytes = km.get("smem_bytes") or []
                            narrow_cast = bool(km.get("has_narrow_ptr_cast"))
                            if sbytes == [16] and not narrow_cast:
                                need_ws.setdefault(8, []).append(kc)
                            elif sbytes == [8] and not narrow_cast:
                                need_ws.setdefault(16, []).append(kc)
                            elif (16 in sbytes or 8 in sbytes) and (len(sbytes) > 1 or narrow_cast):
                                ws_p = 8 if 16 in sbytes else 16
                                mixed_probe.append((ws_p, kc))

                        ws_cache: dict[int, dict[str, dict[str, Any]]] = {}
                        for ws_val, kc_list in need_ws.items():
                            sub_map = _run_cost_helper("bc", ["--warp-size", str(ws_val)], exec_env)
                            ws_cache[ws_val] = sub_map
                            for kc in kc_list:
                                hk = sub_map.get(kc["kernel"])
                                if not hk or hk.get("error"):
                                    continue
                                new_raw = str(hk.get("total_cost") if hk.get("total_cost") is not None else "").strip()
                                new_int = int(new_raw) if re.fullmatch(r"\d+", new_raw) else None
                                raw_32 = kc["total_cost"]
                                kc["raw_ws32_cost"] = raw_32
                                kc["hardware_warp_size"] = ws_val
                                kc["total_cost"] = new_raw
                                kc["numeric_cost"] = new_int
                                width_lbl = "16B (uint4/float4)" if ws_val == 8 else "8B (uint2/double)"
                                wf_lbl = "quarter-warp (--warp-size 8)" if ws_val == 8 else "half-warp (--warp-size 16)"
                                note_v = (
                                    f"COST[bc] {kc['kernel']} uses pure {width_lbl} SMEM: evaluated at hardware "
                                    f"{wf_lbl} -> cost={new_raw} (vs 32-thread 4B artifact {raw_32})."
                                )
                                cost_notes.append(note_v)
                                if note_v not in all_notes:
                                    all_notes.append(note_v)

                        for ws_p, kc in mixed_probe:
                            if ws_p not in ws_cache:
                                ws_cache[ws_p] = _run_cost_helper("bc", ["--warp-size", str(ws_p)], exec_env)
                            hk = ws_cache[ws_p].get(kc["kernel"])
                            if hk and not hk.get("error"):
                                p_raw = str(hk.get("total_cost") if hk.get("total_cost") is not None else "").strip()
                                kc["subwarp_probe_cost"] = p_raw
                                if p_raw == "0":
                                    note_m = (
                                        f"COST[bc] {kc['kernel']} mixes 16B/8B and <=4B SMEM: --warp-size {ws_p} gives 0 "
                                        f"(ws=32 cost={kc['total_cost']} may be a 16B/8B quarter-warp artifact or a 2-way 4B conflict) -> "
                                        "verify exact bank conflicts via `ncu` (`sass-conflicts`)."
                                    )
                                    cost_notes.append(note_m)
                                    if note_m not in all_notes:
                                        all_notes.append(note_m)

                    # Classify `faial-cost` warnings BEFORE evaluating exact vs approx-only nonzero cost so that
                    # unmodeled data-dependent reads/intrinsics (`unknown read`, `unknown function call: __popc`,
                    # `@AccessState*`, local loop vars) are cleanly accounted for (`nonparam_warn_count`) and
                    # downgraded to `[NOTE]` on a clean run (never falsely billed as proven exact BC=31).
                    warns: list[str] = []
                    nonparam_vars: list[str] = []
                    nonparam_warn_count = 0
                    param_undef_vars: list[str] = []
                    for w in raw_warns:
                        mur = _FAIAL_COST_UNKNOWN_READ_RE.search(w)
                        if mur and base_clean:
                            rv = f"$read_{mur.group(1)}"
                            if rv not in nonparam_vars:
                                nonparam_vars.append(rv)
                            nonparam_warn_count += 1
                            continue
                        muc = _FAIAL_COST_UNKNOWN_CALL_RE.search(w)
                        if muc and base_clean:
                            cv = f"{muc.group(1)}()"
                            if cv not in nonparam_vars:
                                nonparam_vars.append(cv)
                            nonparam_warn_count += 1
                            continue
                        muv = _FAIAL_COST_UNDEF_VAR_RE.search(w)
                        if muv and base_clean:
                            uv = muv.group(1)
                            is_nonparam = (
                                uv.startswith("@")
                                or bool(re.fullmatch(r"u\d+", uv))
                                or (bool(k_params) and uv not in k_params)
                            )
                            if is_nonparam:
                                if uv not in nonparam_vars:
                                    nonparam_vars.append(uv)
                                nonparam_warn_count += 1
                                continue
                            if uv not in param_undef_vars:
                                param_undef_vars.append(uv)
                        elif muv:
                            uv = muv.group(1)
                            if not uv.startswith("@") and not re.fullmatch(r"u\d+", uv) and (not k_params or uv in k_params):
                                if uv not in param_undef_vars:
                                    param_undef_vars.append(uv)
                            elif uv not in nonparam_vars:
                                nonparam_vars.append(uv)
                        warns.append(w)

                    # Recompute numeric/symbolic/exact BC summaries after hardware vector-SMEM refinement.
                    max_numeric_cost: int | None = None
                    symbolic_nonzero_kernels: list[str] = []
                    exact_bc_nonzero_kernels: list[dict[str, Any]] = []
                    approx_only_bc_kernels: list[str] = []
                    for kc in k_costs:
                        if kc.get("error"):
                            continue
                        tc_int = kc.get("numeric_cost")
                        tc_raw = str(kc.get("total_cost") or "")
                        approx_idx = max(int(kc.get("approximate_index") or 0), nonparam_warn_count)
                        tot_loop = int(kc.get("total_loop") or 0)
                        if tc_int is not None:
                            max_numeric_cost = tc_int if max_numeric_cost is None else max(max_numeric_cost, tc_int)
                            if m == "bc" and tc_int > 0:
                                # When faial-cost cannot simulate a data-dependent SMEM index (e.g. LUT read, __popc,
                                # or bitshift loop var), it substitutes worst-case 31 conflicts per unmodeled access
                                # (and leaves `approximate_index == 0` in JSON). Only flag proven exact conflicts!
                                is_sim_fallback = approx_idx > 0 and (
                                    (tot_loop == 0 and tc_int <= 31 * approx_idx)
                                    or (tot_loop > 0 and (tc_int % 31 == 0 or nonparam_warn_count > 0))
                                )
                                if not is_sim_fallback:
                                    exact_bc_nonzero_kernels.append(kc)
                                else:
                                    approx_only_bc_kernels.append(f"{kc['kernel']}={tc_int}(unmodeled={approx_idx})")
                        elif tc_raw:
                            symbolic_nonzero_kernels.append(f"{kc['kernel']}={tc_raw[:64]}")
                            if m == "bc":
                                if approx_idx == 0:
                                    exact_bc_nonzero_kernels.append(kc)
                                else:
                                    approx_only_bc_kernels.append(f"{kc['kernel']}={tc_raw[:48]}(unmodeled={approx_idx})")

                    # Global coalescing (UA / UA-SAT) over-fetch analysis:
                    # For element width W in {1,2,4,8,16}B, 100% coalesced 32-thread warp = W 32B sectors/access.
                    uncoalesced_kernels: list[dict[str, Any]] = []
                    if m in ("ua", "ua-sat") and base_clean:
                        count_map: dict[str, dict[str, Any]] | None = None
                        for kc in k_costs:
                            if kc.get("error"):
                                continue
                            tc_int = kc.get("numeric_cost")
                            approx_idx = max(int(kc.get("approximate_index") or 0), nonparam_warn_count)
                            tot_idx = int(kc.get("total_index") or 0)
                            tot_loop = int(kc.get("total_loop") or 0)
                            if tc_int is None or tc_int <= 0 or approx_idx > 0:
                                continue
                            km = _lookup_kmeta(k_widths_tbl, kc["kernel"]) or {}
                            denom: int | None = None
                            if tot_loop == 0 and tot_idx > 0:
                                denom = tot_idx
                            elif tot_loop > 0 and int(km.get("smem_decl_count") or 0) == 0:
                                if count_map is None:
                                    count_map = _run_cost_helper("count", [], exec_env)
                                ck = count_map.get(kc["kernel"])
                                c_raw = str(ck.get("total_cost") or "").strip() if ck else ""
                                if re.fullmatch(r"\d+", c_raw) and int(c_raw) > 0:
                                    denom = int(c_raw)
                            if denom and denom > 0:
                                g_max = max(1, int(km.get("global_max_bytes") or 4))
                                ideal_per_acc = float(g_max)
                                sec_per_acc = float(tc_int) / float(denom)
                                ratio = sec_per_acc / ideal_per_acc
                                kc["sectors_per_access"] = round(sec_per_acc, 2)
                                kc["ideal_sectors_per_access"] = ideal_per_acc
                                kc["overfetch_ratio"] = round(ratio, 2)
                                if ratio >= ua_overfetch_ratio:
                                    uncoalesced_kernels.append({
                                        "kernel": kc["kernel"],
                                        "total_cost": tc_int,
                                        "access_count": denom,
                                        "sectors_per_access": round(sec_per_acc, 2),
                                        "ideal_sectors_per_access": ideal_per_acc,
                                        "overfetch_ratio": round(ratio, 2),
                                    })

                    verdict = "PASS"
                    mode_cost_warnings: list[str] = []
                    if timed_out:
                        verdict = "TIMEOUT"
                        failures.append(f"FAIAL_COST_{m.upper()}_TIMEOUT({timeout_secs}s)")
                    elif rc != 0 or fatals:
                        verdict = "ERROR"
                        failures.append(f"FAIAL_COST_{m.upper()}_ERROR(rc={rc}): {_summarize_faial_error(combined, fatals, [])}")
                    elif empty_kernels:
                        if k_params:
                            verdict = "DROPPED_KERNEL"
                            failures.append(
                                f"FAIAL_COST_{m.upper()}_DROPPED_KERNEL: target __global__ kernel was present in AST "
                                "but faial-cost returned `kernels: []` -> verify bank conflicts/coalescing via `ncu` (`sass-conflicts`)."
                            )
                        else:
                            verdict = "EMPTY_KERNELS"
                            failures.append(
                                f"FAIAL_COST_{m.upper()}_EMPTY_KERNELS: faial-cost returned `kernels: []` (RC=0 silent skip is FAIL)."
                            )
                    elif k_errs:
                        verdict = "UNSUPPORTED"
                        failures.extend(f"FAIAL_COST_{m.upper()}_KERNEL_ERROR: {ke}" for ke in k_errs[:5])
                    elif m == "bc" and exact_bc_nonzero_kernels and not warns:
                        for ek in exact_bc_nonzero_kernels[:6]:
                            cw = (
                                f"FAIAL_COST_BC_NONZERO: {ek['kernel']} has proven exact bank conflicts "
                                f"(cost={ek['total_cost']}) -> add XOR swizzle or +4B/+16B SMEM padding "
                                "(or verify 0 excessive wavefronts via `ncu` `sass-conflicts`)."
                            )
                            mode_cost_warnings.append(cw)
                            if cw not in cost_warnings:
                                cost_warnings.append(cw)
                        if strict_cost:
                            verdict = "NONZERO_COST"
                            exact_syms = [
                                f"{ek['kernel']}={str(ek.get('total_cost') or '')[:64]}"
                                for ek in exact_bc_nonzero_kernels
                                if ek.get("numeric_cost") is None
                            ]
                            if exact_syms:
                                failures.append(
                                    f"FAIAL_COST_{m.upper()}_NONZERO(max={max_numeric_cost}, "
                                    f"symbolic={len(exact_syms)}: {exact_syms[0]})"
                                )
                            else:
                                failures.append(f"FAIAL_COST_{m.upper()}_NONZERO(max={max_numeric_cost})")
                        else:
                            verdict = "WARN_NONZERO"
                    elif m in ("ua", "ua-sat") and uncoalesced_kernels and not warns:
                        for uk in uncoalesced_kernels[:6]:
                            cw = (
                                f"FAIAL_COST_UA_UNCOALESCED: {uk['kernel']} emits {uk['sectors_per_access']} sectors/access "
                                f"vs {int(uk['ideal_sectors_per_access'])}B coalesced ideal {uk['ideal_sectors_per_access']} "
                                f"({uk['overfetch_ratio']}x over-fetch, total={uk['total_cost']}/{uk['access_count']} accesses) -> "
                                "coalesce inner warp stride or stage via SMEM."
                            )
                            mode_cost_warnings.append(cw)
                            if cw not in cost_warnings:
                                cost_warnings.append(cw)
                        if strict_cost:
                            verdict = "UNCOALESCED"
                            top_u = uncoalesced_kernels[0]
                            failures.append(
                                f"FAIAL_COST_{m.upper()}_UNCOALESCED({top_u['kernel']}: "
                                f"{top_u['sectors_per_access']}/{top_u['ideal_sectors_per_access']}={top_u['overfetch_ratio']}x)"
                            )
                        else:
                            verdict = "WARN_UNCOALESCED"

                    for w in warns:
                        if w not in all_warnings:
                            all_warnings.append(w)
                    if warns:
                        failures.extend(f"FAIAL_COST_{m.upper()}_WARNING: {w}" for w in warns[:5])
                    if approx_only_bc_kernels and m == "bc":
                        note_ap = (
                            f"COST[bc] approximate/unmodeled index fallback on {', '.join(approx_only_bc_kernels[:4])} "
                            "(faial-cost substitutes worst-case 31 per data-dependent read/intrinsic; not a proven exact BC) -> "
                            "verify bank conflicts via `ncu` (`sass-conflicts`)."
                        )
                        cost_notes.append(note_ap)
                        if note_ap not in all_notes:
                            all_notes.append(note_ap)
                    remediation_cmd: str | None = None
                    if param_undef_vars:
                        def _suggest_shape(vname: str) -> int:
                            vl = vname.lower()
                            if vl in ("n", "k", "l", "seq_len", "ctx_len", "kv_len", "vocab", "hidden"):
                                return 4096
                            if "stride" in vl or vl in ("m", "d", "head_dim", "hd", "dim", "rows", "cols"):
                                return 128
                            return 128

                        p_flags = " ".join(f"-p {v}={_suggest_shape(v)}" for v in param_undef_vars[:6])
                        k_flag = (
                            f" --kernel {kernel}"
                            if kernel
                            else (f" --kernel {k_costs[0]['kernel']}" if (len(k_costs) > 1 and k_costs[0].get("kernel")) else "")
                        )
                        remediation_cmd = f"gpu_diag.py faial {target} --mode {m} -b {block_dim}{k_flag} {p_flags}"
                        multi_k_hint = (
                            " (multi-kernel file: keep `--kernel <name>` because `-p` errors on kernels lacking that param)"
                            if (len(k_costs) > 1 and not kernel)
                            else ""
                        )
                        note_p = (
                            f"COST[{m}] undefined kernel parameter(s) {', '.join(param_undef_vars[:6])}: "
                            f"re-run `{remediation_cmd}`{multi_k_hint} so faial-cost can simulate exact addresses."
                        )
                        cost_notes.append(note_p)
                        all_notes.append(note_p)
                    if nonparam_vars:
                        note_np = (
                            f"COST[{m}] unmodeled data-dependent/non-param index var(s) {', '.join(nonparam_vars[:4])}: "
                            "cannot be overridden via `-p`; verify bank conflicts/coalescing via `ncu` (`sass-conflicts`)."
                        )
                        cost_notes.append(note_np)
                        all_notes.append(note_np)
                    cost_results[m] = {
                        "verdict": verdict,
                        "exit_code": rc,
                        "max_numeric_cost": max_numeric_cost,
                        "symbolic_nonzero_count": len(symbolic_nonzero_kernels),
                        "symbolic_nonzero_kernels": symbolic_nonzero_kernels,
                        "exact_nonzero_count": len(exact_bc_nonzero_kernels),
                        "approx_only_count": len(approx_only_bc_kernels),
                        "uncoalesced_kernels": uncoalesced_kernels,
                        "cost_warnings": mode_cost_warnings,
                        "kernels": k_costs,
                        "warnings": warns,
                        "notes": cost_notes,
                        "remediation_cmd": remediation_cmd,
                        "elapsed_ms": elapsed_ms,
                    }

        return {
            "kind": "faial",
            "source": str(target.resolve()),
            "wrapper_used": wrapper_used,
            "mode": mode,
            "arch": arch,
            "block_dim": str(block_dim),
            "fold_constexpr": fold_constexpr,
            "ast_meta": ast_meta,
            "docker": docker_meta,
            "passed": len(failures) == 0,
            "cost_warning_count": len(cost_warnings),
            "cost_warnings": cost_warnings,
            "kernels_analyzed": kernels_analyzed,
            "drf": drf_res,
            "cost": cost_results,
            "warnings": all_warnings,
            "notes": all_notes,
            "failures": failures,
        }
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)

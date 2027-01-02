"""Faial AST constexpr folding, template wrappers, warp shims, and error/type helpers."""
from __future__ import annotations

import copy
import hashlib
import re
from pathlib import Path
from typing import Any

_FAIAL_QF_BV_NOTE_RE = re.compile(
    r"WARNING:\s*(?:arithmetic solver cannot handle[^\n\"]*falling back to bit-vector arithmetic[^\n\"]*"
    r"|user set bit-vector logic[^\n\"]*)",
    re.IGNORECASE,
)
_FAIAL_WARN_RE = re.compile(
    r"WARNING:\s*(?:UA:|BC:|asm:\s*dropping|arithmetic solver|cannot|could not|ignoring|unsupported)[^\n\"]*"
    r"|Unsupported loop range[^\n\"]*"
    r"|Not_implemented\([^\n\"]*"
    r"|D_lang\.lower_switch[^\n\"]*",
    re.IGNORECASE,
)
_FAIAL_FATAL_RE = re.compile(
    r"ToolError[^\n]*|Parse error[^\n]*|fatal error:[^\n]*|cu-to-json[^\n]*(?:failed|error)[^\n]*"
    r"|is unsupported:[^\n]*|ERROR:\s*No kernels found[^\n]*|internal error,\s*uncaught exception(?::\s*\n\s*[^\n]+)?"
    r"|Failure\(\"Internal error:[^\n]*|Fatal error:[^\n]*|unknown option[^\n]*|kernel '[^']+' not found[^\n]*"
    r"|(?:^|\n)\s*(?:ERROR|Error|FATAL|faial)[^\n]*(?:\bDATA RACE\b|\bdata-race\b|\btimed?\s*out\b)[^\n]*"
    r"|Kernel\s+'[^']+'\s+has\s+data-race[^\n]*|\bDATA RACE\b\s*[:!][^\n]*|\bZ3\s+timed?\s*out\b[^\n]*",
    re.IGNORECASE,
)
_FAIAL_COST_UNDEF_VAR_RE = re.compile(
    r"could not simulate cost\b.*?undefined variable:\s*(@?[A-Za-z_][A-Za-z0-9_.]*)",
    re.IGNORECASE,
)
_FAIAL_COST_UNKNOWN_READ_RE = re.compile(
    r"could not simulate cost\b.*?unknown read:\s*([A-Za-z_][A-Za-z0-9_]*)",
    re.IGNORECASE,
)
_FAIAL_COST_UNKNOWN_CALL_RE = re.compile(
    r"could not simulate cost\b.*?unknown function call:\s*([A-Za-z_][A-Za-z0-9_]*)",
    re.IGNORECASE,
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
        if re.search(r"error|exception|fatal|fail|invalid|unsupported|syntax|parse|not found|undeclared", ln, re.IGNORECASE)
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


_INT_OR_BOOL_TYPE_RE = re.compile(
    r"\b(?:int|bool|long|short|char|size_t|ptrdiff_t|intptr_t|uintptr_t|u?int(?:8|16|32|64)_t|unsigned|signed)\b"
)


def _is_int_or_bool_type(t_obj: Any) -> bool:
    qn = str(t_obj.get("qualType") or t_obj.get("name") or "") if isinstance(t_obj, dict) else str(t_obj or "")
    qn = re.sub(r"\b(?:const|constexpr|volatile)\b", " ", qn).strip()
    if any(bad in qn for bad in ("float", "double", "half", "*", "[", "&", "struct", "class")):
        return False
    return bool(_INT_OR_BOOL_TYPE_RE.search(qn))


def fold_cu_to_json_ast(
    ast: dict[str, Any],
    *,
    fold_constexpr: bool = True,
    kernel_filter: str = "",
    target_file: str = "",
    include_header_kernels: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Fold non-std:: integer/bool constexpr DeclRefExprs into literals and optionally prune non-matching __global__ kernels."""
    id_vals: dict[str, int] = {}
    fqn_vals: dict[str, int | None] = {}

    def _record_fqn(fqn: str, ev: int) -> None:
        if fqn not in fqn_vals:
            fqn_vals[fqn] = ev
        elif fqn_vals[fqn] != ev:
            fqn_vals[fqn] = None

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
            if rd.get("kind") == "ParmVarDecl":
                return None
            rid = rd.get("id")
            if rid and rid in id_vals:
                return id_vals[rid]
            nm = rd.get("name")
            quals = node.get("qualifier") or rd.get("qualifier") or []
            q_parts = [q.get("name", "") for q in quals if isinstance(q, dict) and q.get("name")]
            if nm and (q_parts or not rid):
                fqn = "::".join([*q_parts, nm]) if q_parts else nm
                fv = fqn_vals.get(fqn)
                if fv is not None:
                    return fv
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

    def _collect(node: Any, scope: list[str], in_function: bool = False) -> None:
        if not isinstance(node, dict):
            return
        k = node.get("kind")
        if k in ("FunctionDecl", "CXXMethodDecl", "CXXConstructorDecl", "CXXDestructorDecl", "FunctionTemplateDecl"):
            for ch in (node.get("inner") or []):
                _collect(ch, scope, True)
            return
        if k == "NamespaceDecl":
            nm = node.get("name") or ""
            if nm == "std" or nm.startswith("__"):
                return
            nscope = [*scope, nm] if nm else scope
            for ch in (node.get("inner") or []):
                _collect(ch, nscope, in_function)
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
                _collect(ch, nscope, in_function)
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
                        # Never publish function-local constants into global `fqn_vals` (prevents cross-function folding).
                        if not in_function:
                            fqn = "::".join([*scope, nm]) if scope else nm
                            _record_fqn(fqn, ev)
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
                    if not in_function:
                        fqn = "::".join([*scope, nm]) if scope else nm
                        _record_fqn(fqn, ev)
                    break
            return
        for ch in (node.get("inner") or []):
            _collect(ch, scope, in_function)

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
            if kind == "UnaryOperator" and node.get("opcode") == "&":
                # Never fold direct `&kVal` into `&4`, while still folding index expressions inside `&arr[kIdx]`.
                inn_u = node.get("inner")
                if isinstance(inn_u, list) and len(inn_u) == 1:
                    tgt_u = inn_u[0]
                    if isinstance(tgt_u, dict) and tgt_u.get("kind") == "DeclRefExpr":
                        return node
                    node["inner"] = [_fold(tgt_u)]
                return node
            if kind in ("BinaryOperator", "CompoundAssignOperator") and node.get("opcode") in ("=", "+=", "-=", "*=", "/=", "%=", "&=", "|=", "^=", "<<=", ">>="):
                inn_b = node.get("inner")
                if isinstance(inn_b, list) and len(inn_b) >= 2:
                    lhs = inn_b[0]
                    lhs_out = lhs if (isinstance(lhs, dict) and lhs.get("kind") == "DeclRefExpr") else _fold(lhs)
                    node["inner"] = [lhs_out, *[_fold(ch) for ch in inn_b[1:]]]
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

    # Synthesize deterministic names for unnamed C++ `ParmVarDecl` parameters (e.g. `uint32_t* /*unused*/`)
    # so `faial-drf` / `faial-cost` do not drop the callee and fail with `undefined-kernel`.
    named_unnamed_params = 0

    def _name_unnamed_params(nd: Any) -> None:
        nonlocal named_unnamed_params
        if isinstance(nd, dict):
            k_nd = nd.get("kind")
            if k_nd in ("FunctionDecl", "CXXMethodDecl", "CXXConstructorDecl", "CXXDestructorDecl"):
                p_idx = 0
                for ch in (nd.get("inner") or []):
                    if isinstance(ch, dict) and ch.get("kind") == "ParmVarDecl":
                        if not str(ch.get("name") or "").strip():
                            ch["name"] = f"__gd_unnamed_p{p_idx}"
                            named_unnamed_params += 1
                        p_idx += 1
            for v in nd.values():
                if isinstance(v, (dict, list)):
                    _name_unnamed_params(v)
        elif isinstance(nd, list):
            for x in nd:
                if isinstance(x, (dict, list)):
                    _name_unnamed_params(x)

    _name_unnamed_params(ast)

    # Soundly lower pure scalar math calls (fmaxf/fminf/fabsf/fmaf/exp2f/...) and
    # thread-local scalar `__builtin_memcpy(&local_a, &local_b, n)` bit-casts so
    # `faial-drf` never aborts with `undefined-kernel` when a shared-memory scalar
    # value (e.g. `sm_m[w]`) is passed to `fmaxf`, while preserving 100% of array
    # accesses in all arguments and NEVER touching shared/global pointer memcpy.
    _PURE_SCALAR_UNARY_MATH = frozenset({
        "fabsf", "fabs", "exp2f", "exp2", "expf", "exp", "log2f", "log2", "logf", "log",
        "sqrtf", "sqrt", "rsqrtf", "rsqrt", "tanhf", "tanh", "sinf", "cosf",
        "rintf", "rint", "floorf", "floor", "ceilf", "ceil", "truncf", "trunc", "roundf", "round",
    })
    _PURE_SCALAR_BINARY_MATH = frozenset({
        "fmaxf", "fmax", "fminf", "fmin", "powf", "pow", "copysignf", "copysign", "hypotf",
    })
    _PURE_SCALAR_TERNARY_MATH = frozenset({"fmaf", "fma"})

    def _type_strings(t_obj: Any) -> tuple[str, ...]:
        if isinstance(t_obj, dict):
            vals = [str(t_obj.get(k) or "") for k in ("qualType", "desugaredQualType", "name")]
            return tuple(v for v in vals if v)
        s = str(t_obj or "")
        return (s,) if s else ()

    non_local_or_ref_ids: set[str] = set()

    def _collect_non_local_ids(nd: Any, in_function: bool = False) -> None:
        if isinstance(nd, dict):
            kind_nd = nd.get("kind")
            if kind_nd in ("FunctionDecl", "CXXMethodDecl", "CXXConstructorDecl", "CXXDestructorDecl", "FunctionTemplateDecl"):
                for ch in (nd.get("inner") or []):
                    _collect_non_local_ids(ch, True)
                return
            if kind_nd in ("VarDecl", "ParmVarDecl"):
                vid = str(nd.get("id") or "")
                t_strs = _type_strings(nd.get("type"))
                has_dev_attr = any(
                    isinstance(c, dict) and c.get("kind") in ("CUDASharedAttr", "CUDADeviceAttr", "CUDAConstantAttr", "CUDAManagedAttr")
                    for c in (nd.get("inner") or [])
                )
                is_static_or_extern = nd.get("storageClass") in ("static", "extern")
                is_global_var = (kind_nd == "VarDecl" and not in_function)
                has_indir_type = any(("&" in ts or "*" in ts or "[" in ts) for ts in t_strs)
                if vid and (has_dev_attr or is_static_or_extern or is_global_var or has_indir_type):
                    non_local_or_ref_ids.add(vid)
            for v in nd.values():
                if isinstance(v, (dict, list)):
                    _collect_non_local_ids(v, in_function)
        elif isinstance(nd, list):
            for x in nd:
                if isinstance(x, (dict, list)):
                    _collect_non_local_ids(x, in_function)

    _collect_non_local_ids(ast, False)

    def _unwrap_casts(nd: Any) -> Any:
        while isinstance(nd, dict) and nd.get("kind") in (
            "ImplicitCastExpr", "ParenExpr", "CStyleCastExpr", "CXXStaticCastExpr", "ExprWithCleanups",
        ):
            inn = nd.get("inner") or []
            if not inn:
                break
            nd = inn[0]
        return nd

    def _callee_name(call_nd: dict[str, Any]) -> str:
        inn = call_nd.get("inner") or []
        if not inn:
            return ""
        fn = _unwrap_casts(inn[0])
        if isinstance(fn, dict) and fn.get("kind") == "DeclRefExpr":
            rd = fn.get("referencedDecl") or {}
            return str(rd.get("name") or "")
        return ""

    def _is_local_scalar_addr(arg_nd: Any) -> bool:
        u = _unwrap_casts(arg_nd)
        if not isinstance(u, dict) or u.get("kind") != "UnaryOperator" or u.get("opcode") != "&":
            return False
        inn = u.get("inner") or []
        if not inn:
            return False
        ref = _unwrap_casts(inn[0])
        if not isinstance(ref, dict) or ref.get("kind") != "DeclRefExpr":
            return False
        rd = ref.get("referencedDecl") or {}
        if rd.get("kind") not in ("VarDecl", "ParmVarDecl"):
            return False
        rid = str(rd.get("id") or "")
        if rid and rid in non_local_or_ref_ids:
            return False
        for t_cand in (ref.get("type"), rd.get("type")):
            if t_cand is None:
                continue
            for qt_c in _type_strings(t_cand):
                if "*" in qt_c or "[" in qt_c or "&" in qt_c:
                    return False
        return _type_strings(ref.get("type"))

    _CVTA_BUILTINS = frozenset({
        "__cvta_generic_to_shared", "__cvta_generic_to_global", "__cvta_generic_to_cta",
    })
    cvta_wrappers: dict[str, tuple[int, dict[str, Any], Any]] = {}

    def _collect_cvta_wrappers(root: Any) -> None:
        fns: list[dict[str, Any]] = []

        def _walk_fns(nd: Any) -> None:
            if isinstance(nd, dict):
                if nd.get("kind") in ("FunctionDecl", "CXXMethodDecl") and nd.get("id"):
                    fns.append(nd)
                for ch in (nd.get("inner") or []):
                    _walk_fns(ch)
            elif isinstance(nd, list):
                for x in nd:
                    _walk_fns(x)

        _walk_fns(root)
        changed = True
        while changed:
            changed = False
            for fn in fns:
                fid = str(fn.get("id") or "")
                if not fid or fid in cvta_wrappers:
                    continue
                inn = fn.get("inner") or []
                params = [c for c in inn if isinstance(c, dict) and c.get("kind") == "ParmVarDecl"]
                bodies = [c for c in inn if isinstance(c, dict) and c.get("kind") == "CompoundStmt"]
                if len(bodies) != 1 or not params:
                    continue
                stmts = bodies[0].get("inner") or []
                if len(stmts) != 1 or not isinstance(stmts[0], dict) or stmts[0].get("kind") != "ReturnStmt":
                    continue
                rinn = stmts[0].get("inner") or []
                if not rinn:
                    continue
                expr = _unwrap_casts(rinn[0])
                if not isinstance(expr, dict) or expr.get("kind") != "CallExpr":
                    continue
                einn = expr.get("inner") or []
                if len(einn) < 2:
                    continue
                callee_ref = _unwrap_casts(einn[0])
                if not isinstance(callee_ref, dict) or callee_ref.get("kind") != "DeclRefExpr":
                    continue
                rd = callee_ref.get("referencedDecl") or {}
                cname = str(rd.get("name") or "")
                cid = str(rd.get("id") or "")
                call_args = einn[1:]
                if cname in _CVTA_BUILTINS and len(call_args) == 1:
                    target_arg_idx = 0
                    cvta_ref = callee_ref
                    cvta_type = expr.get("type") or {"qualType": "unsigned long long"}
                elif cid in cvta_wrappers:
                    target_arg_idx, cvta_ref, cvta_type = cvta_wrappers[cid]
                    if target_arg_idx >= len(call_args):
                        continue
                else:
                    continue
                arg_expr = _unwrap_casts(call_args[target_arg_idx])
                if not isinstance(arg_expr, dict) or arg_expr.get("kind") != "DeclRefExpr":
                    continue
                ard = arg_expr.get("referencedDecl") or {}
                aid = str(ard.get("id") or "")
                param_idx = next((i for i, p in enumerate(params) if str(p.get("id") or "") == aid), -1)
                if param_idx >= 0:
                    cvta_wrappers[fid] = (param_idx, cvta_ref, cvta_type)
                    changed = True

    _collect_cvta_wrappers(ast)

    def _lower_pure_calls(nd: Any) -> Any:
        if isinstance(nd, list):
            return [_lower_pure_calls(x) for x in nd]
        if not isinstance(nd, dict):
            return nd
        if "inner" in nd and isinstance(nd["inner"], list):
            nd["inner"] = [_lower_pure_calls(ch) for ch in nd["inner"]]
        if nd.get("kind") == "CallExpr":
            cname = _callee_name(nd)
            inn = nd.get("inner") or []
            args = inn[1:]
            ret_t = nd.get("type") or {"qualType": "float"}
            fn_node = _unwrap_casts(inn[0]) if inn else None
            fn_id = str((fn_node.get("referencedDecl") or {}).get("id") or "") if isinstance(fn_node, dict) else ""
            if fn_id in cvta_wrappers:
                param_idx, cvta_ref, cvta_type = cvta_wrappers[fn_id]
                if param_idx < len(args):
                    ptr_arg = args[param_idx]
                    # Strip outer void* BitCast injected for `const void*` helper params so faial keeps the typed SMEM array.
                    while isinstance(ptr_arg, dict) and ptr_arg.get("kind") == "ImplicitCastExpr":
                        t_s = " ".join(_type_strings(ptr_arg.get("type")))
                        if "void" in t_s and ptr_arg.get("inner"):
                            ptr_arg = ptr_arg["inner"][0]
                        else:
                            break
                    return {
                        "kind": "CStyleCastExpr",
                        "type": ret_t,
                        "castKind": "IntegralCast",
                        "inner": [
                            {
                                "kind": "CallExpr",
                                "type": cvta_type,
                                "inner": [copy.deepcopy(cvta_ref), ptr_arg],
                            }
                        ],
                    }
            if cname in _PURE_SCALAR_UNARY_MATH and len(args) == 1:
                return {"kind": "ParenExpr", "type": ret_t, "inner": [args[0]]}
            if cname in _PURE_SCALAR_BINARY_MATH and len(args) == 2:
                return {"kind": "BinaryOperator", "type": ret_t, "opcode": "+", "inner": [args[0], args[1]]}
            if cname in _PURE_SCALAR_TERNARY_MATH and len(args) == 3:
                return {
                    "kind": "BinaryOperator",
                    "type": ret_t,
                    "opcode": "+",
                    "inner": [
                        {"kind": "BinaryOperator", "type": ret_t, "opcode": "*", "inner": [args[0], args[1]]},
                        args[2],
                    ],
                }
            if cname == "__builtin_memcpy" and len(args) == 3 and _is_local_scalar_addr(args[0]) and _is_local_scalar_addr(args[1]):
                return {"kind": "IntegerLiteral", "type": {"qualType": "int"}, "value": "0"}
        return nd

    ast = _lower_pure_calls(ast)

    def _prune_if_constexpr(nd: Any) -> Any:
        if isinstance(nd, list):
            return [_prune_if_constexpr(x) for x in nd]
        if not isinstance(nd, dict):
            return nd
        if "inner" in nd and isinstance(nd["inner"], list):
            nd["inner"] = [_prune_if_constexpr(ch) for ch in nd["inner"]]
        if (
            nd.get("kind") == "IfStmt"
            and not nd.get("hasInit")
            and not nd.get("hasVar")
        ):
            inn = nd.get("inner") or []
            if len(inn) in (2, 3) and isinstance(inn[0], dict):
                cond = inn[0]
                if cond.get("kind") == "ConstantExpr" and "value" in cond:
                    val = cond.get("value")
                    if val is True or val == "true":
                        return inn[1]
                    if val is False or val == "false":
                        return inn[2] if len(inn) == 3 else {"kind": "NullStmt"}
        return nd

    ast = _prune_if_constexpr(ast)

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
                    fn_decls = [s for s in ch["inner"] if isinstance(s, dict) and s.get("kind") in ("FunctionDecl", "CXXMethodDecl")]
                    has_any_ta = any(_has_template_arg(f) for f in fn_decls)
                    kept = []
                    pruned_here = 0
                    for sub in ch["inner"]:
                        is_uninst_fn = (
                            isinstance(sub, dict)
                            and sub.get("kind") in ("FunctionDecl", "CXXMethodDecl")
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
                    has_fn = any(isinstance(sub, dict) and sub.get("kind") in ("FunctionDecl", "CXXMethodDecl") for sub in kept)
                    if pruned_here > 0 and not has_fn:
                        continue
                    ch["inner"] = kept
                    new_in.append(ch)
                else:
                    new_in.append(_prune_dep_templates(ch))
            node["inner"] = new_in
        return node

    ast = _prune_dep_templates(ast)

    pruned_header_kernels: list[str] = []
    pruned_header_files: set[str] = set()
    if (not kernel_filter) and (not include_header_kernels) and target_file:
        try:
            tgt_res = str(Path(target_file).resolve())
        except OSError:
            tgt_res = str(target_file)

        def _node_explicit_file(nd: dict[str, Any]) -> str:
            loc = nd.get("loc")
            if isinstance(loc, dict):
                vf = loc.get("file")
                if isinstance(vf, str) and vf:
                    return vf
                for sub_k in ("spellingLoc", "expansionLoc"):
                    sub = loc.get(sub_k)
                    if isinstance(sub, dict):
                        sf = sub.get("file")
                        if isinstance(sf, str) and sf:
                            return sf
            rng = nd.get("range")
            if isinstance(rng, dict):
                beg = rng.get("begin")
                if isinstance(beg, dict):
                    bf = beg.get("file")
                    if isinstance(bf, str) and bf:
                        return bf
            return ""

        def _same_file(f_a: str, f_b: str) -> bool:
            if not f_a or not f_b:
                return False
            if f_a == f_b:
                return True
            try:
                return str(Path(f_a).resolve()) == f_b
            except OSError:
                return False

        # Clang JSON AST compresses repeated `loc.file` in pre-order; track inherited file across TU.
        global_file_map: dict[int, str] = {}
        cur_f = [""]

        def _scan_global_files(node: Any) -> None:
            if not isinstance(node, dict):
                return
            ef = _node_explicit_file(node)
            if ef:
                cur_f[0] = ef
            if _is_global_fn(node):
                global_file_map[id(node)] = cur_f[0]
            for ch in (node.get("inner") or []):
                _scan_global_files(ch)

        _scan_global_files(ast)
        has_target_global = any(_same_file(gf, tgt_res) for gf in global_file_map.values() if gf)
        has_header_global = any(bool(gf) and not _same_file(gf, tgt_res) for gf in global_file_map.values())
        if has_target_global and has_header_global:
            def _prune_header_globals(node: Any, scope: list[str]) -> Any:
                if not isinstance(node, dict):
                    return node
                next_scope = scope
                if node.get("kind") == "NamespaceDecl":
                    ns_nm = str(node.get("name") or "").strip()
                    if ns_nm:
                        next_scope = [*scope, ns_nm]
                if "inner" in node and isinstance(node["inner"], list):
                    new_in = []
                    for ch in node["inner"]:
                        if _is_global_fn(ch):
                            gf = global_file_map.get(id(ch), "")
                            if gf and not _same_file(gf, tgt_res):
                                nm = str(ch.get("name") or "")
                                fqn = "::".join([*next_scope, nm]) if next_scope else nm
                                pruned_header_kernels.append(fqn)
                                pruned_header_files.add(Path(gf).name)
                                continue
                        pruned_ch = _prune_header_globals(ch, next_scope)
                        if (
                            isinstance(pruned_ch, dict)
                            and pruned_ch.get("kind") == "FunctionTemplateDecl"
                            and not any(
                                isinstance(s, dict) and s.get("kind") in ("FunctionDecl", "CXXMethodDecl")
                                for s in (pruned_ch.get("inner") or [])
                            )
                        ):
                            continue
                        new_in.append(pruned_ch)
                    node["inner"] = new_in
                return node

            ast = _prune_header_globals(ast, [])

    pruned_globals: list[str] = []
    if kernel_filter:
        kf_base = kernel_filter.split("<", 1)[0].strip()
        kf_unqual = kf_base.rsplit("::", 1)[-1].strip()

        def _prune(node: Any, scope: list[str]) -> Any:
            if not isinstance(node, dict):
                return node
            next_scope = scope
            if node.get("kind") == "NamespaceDecl":
                ns_nm = str(node.get("name") or "").strip()
                if ns_nm:
                    next_scope = [*scope, ns_nm]
            if "inner" in node and isinstance(node["inner"], list):
                new_in = []
                for ch in node["inner"]:
                    if _is_global_fn(ch):
                        nm = str(ch.get("name") or "")
                        fqn = "::".join([*next_scope, nm]) if next_scope else nm
                        matched = (
                            (not kf_base)
                            or (kf_base in fqn)
                            or (kf_base in nm)
                            or ("::" in kf_base and kf_unqual == nm and fqn.endswith(kf_base))
                        )
                        if not matched:
                            pruned_globals.append(fqn)
                            continue
                    pruned_ch = _prune(ch, next_scope)
                    if (
                        isinstance(pruned_ch, dict)
                        and pruned_ch.get("kind") == "FunctionTemplateDecl"
                        and not any(
                            isinstance(s, dict) and s.get("kind") in ("FunctionDecl", "CXXMethodDecl")
                            for s in (pruned_ch.get("inner") or [])
                        )
                    ):
                        continue
                    new_in.append(pruned_ch)
                node["inner"] = new_in
            return node
        ast = _prune(ast, [])

    kernel_params: set[str] = set()
    kernel_mem_widths: dict[str, dict[str, Any]] = {}
    kernel_mutable_loop_vars: dict[str, list[str]] = {}
    kernel_launch_bounds: dict[str, int] = {}
    kernel_names_present: set[str] = set()
    _src_lines_cache: dict[str, list[str]] = {}

    def _extract_launch_bounds(nd: dict[str, Any]) -> int | None:
        # Prefer Clang JSON AST `CUDALaunchBoundsAttr` directly (handles macros & multi-line templates).
        for ch in (nd.get("inner") or []):
            if isinstance(ch, dict) and ch.get("kind") == "CUDALaunchBoundsAttr":
                for sub in (ch.get("inner") or []):
                    ev = _eval_node(sub)
                    if ev is not None and ev > 0:
                        return int(ev)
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

    fn_decls_by_id: dict[str, dict[str, Any]] = {}

    def _index_fn_decls(node: Any) -> None:
        if not isinstance(node, dict):
            return
        if (
            node.get("kind") in ("FunctionDecl", "CXXMethodDecl")
            and node.get("id")
            and any(isinstance(c, dict) and c.get("kind") == "CompoundStmt" for c in (node.get("inner") or []))
        ):
            fn_decls_by_id[str(node["id"])] = node
        for ch in (node.get("inner") or []):
            _index_fn_decls(ch)

    _index_fn_decls(ast)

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
            wide_ptr_cast_bytes: set[int] = set()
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

            seen_callees: set[str] = set()

            def _collect_callee_global_bytes(cnd: Any) -> None:
                if not isinstance(cnd, dict):
                    return
                ck = cnd.get("kind")
                if ck in ("CStyleCastExpr", "CXXReinterpretCastExpr"):
                    cqt = str((cnd.get("type") or {}).get("qualType") or "") if isinstance(cnd.get("type"), dict) else ""
                    if "*" in cqt:
                        ceb = _type_elem_bytes(cqt)
                        if ceb is not None:
                            global_bytes.add(ceb)
                elif ck == "CallExpr":
                    in_c = cnd.get("inner") or []
                    if in_c and isinstance(in_c[0], dict):
                        ct = in_c[0]
                        while ct.get("kind") == "ImplicitCastExpr" and (ct.get("inner") or []):
                            nxt_ct = ct["inner"][0]
                            if not isinstance(nxt_ct, dict):
                                break
                            ct = nxt_ct
                        if ct.get("kind") == "DeclRefExpr":
                            cid2 = str((ct.get("referencedDecl") or {}).get("id") or "")
                            if cid2 and cid2 in fn_decls_by_id and cid2 not in seen_callees:
                                seen_callees.add(cid2)
                                _collect_callee_global_bytes(fn_decls_by_id[cid2])
                for cc in (cnd.get("inner") or []):
                    _collect_callee_global_bytes(cc)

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
                            elif eb in (8, 16):
                                wide_ptr_cast_bytes.add(eb)
                elif k == "CallExpr":
                    in_call = nd.get("inner") or []
                    if in_call and isinstance(in_call[0], dict):
                        tgt = in_call[0]
                        while tgt.get("kind") == "ImplicitCastExpr" and (tgt.get("inner") or []):
                            nxt_t = tgt["inner"][0]
                            if not isinstance(nxt_t, dict):
                                break
                            tgt = nxt_t
                        if tgt.get("kind") == "DeclRefExpr":
                            cid = str((tgt.get("referencedDecl") or {}).get("id") or "")
                            if cid and cid in fn_decls_by_id and cid not in seen_callees:
                                seen_callees.add(cid)
                                _collect_callee_global_bytes(fn_decls_by_id[cid])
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
                    wide_ptr_cast_bytes.update(prev.get("wide_ptr_cast_bytes") or [])
                    global_bytes.update(prev["global_bytes"])
                kernel_mem_widths[kn] = {
                    "smem_bytes": sorted(smem_bytes),
                    "smem_decl_count": smem_decl_count,
                    "has_narrow_ptr_cast": has_narrow_ptr_cast,
                    "wide_ptr_cast_bytes": sorted(wide_ptr_cast_bytes),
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
        "named_unnamed_params": named_unnamed_params,
        "resolved_total": len(id_vals),
        "pruned_globals": pruned_globals,
        "pruned_header_kernels": pruned_header_kernels,
        "pruned_header_files": sorted(pruned_header_files),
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
        if s.startswith(("template ", "namespace ")):
            lines.append(s if s.endswith((";", "}")) else f"{s};")
        else:
            lines.append(f"template __global__ void {s};")
    h = hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()[:10]
    wrap = work_dir / f"faial_wrap_{h}.cu"
    wrap.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return wrap



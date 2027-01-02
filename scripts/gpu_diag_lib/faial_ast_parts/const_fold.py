"""Pass 1 of Faial AST folding: integer/bool constexpr folding, cvta wrapper inlining, and pure call lowering."""
from __future__ import annotations

import copy
from collections.abc import Callable
from typing import Any

from .types_and_shims import _c_div, _c_rem, _is_int_or_bool_type


def _fold_constexpr_and_pure_calls(
    ast: dict[str, Any],
    *,
    fold_constexpr: bool = True,
) -> tuple[dict[str, Any], Callable[[Any], int | None], dict[str, Any]]:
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
    return ast, _eval_node, {
        "folded_count": folded_count,
        "named_unnamed_params": named_unnamed_params,
        "constexpr_bindings": len(id_vals),
    }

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

    def _collect_kernel_params(node: Any) -> None:
        if not isinstance(node, dict):
            return
        if _is_global_fn(node):
            for ch in (node.get("inner") or []):
                if isinstance(ch, dict) and ch.get("kind") == "ParmVarDecl":
                    pnm = str(ch.get("name") or "").strip()
                    if pnm:
                        kernel_params.add(pnm)
        for ch in (node.get("inner") or []):
            _collect_kernel_params(ch)

    _collect_kernel_params(ast)

    meta = {
        "folded_constants": folded_count,
        "resolved_total": len(id_vals),
        "pruned_globals": pruned_globals,
        "pruned_dependent_templates": pruned_dependent_templates,
        "kernel_params": sorted(kernel_params),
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
            all_warnings: list[str] = []
            all_notes: list[str] = []
            kernels_analyzed: list[str] = []
            ast_meta: dict[str, Any] = {}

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
                        "-b", str(block_dim),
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
                        "-b", str(block_dim),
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
                    k_costs: list[dict[str, Any]] = []
                    k_errs: list[str] = []
                    symbolic_nonzero_kernels: list[str] = []
                    max_numeric_cost: int | None = None
                    for k in parsed_kernels:
                        kn = str(k.get("kernel_name") or k.get("name") or "")
                        if kn and kn not in kernels_analyzed:
                            kernels_analyzed.append(kn)
                        if "error" in k and k["error"]:
                            k_errs.append(f"{kn}: {k['error']}")
                            k_costs.append({"kernel": kn, "error": str(k["error"])})
                            continue
                        tc_raw = str(k.get("total_cost") if k.get("total_cost") is not None else "").strip()
                        tc_int: int | None = None
                        if re.fullmatch(r"\d+", tc_raw):
                            tc_int = int(tc_raw)
                            max_numeric_cost = tc_int if max_numeric_cost is None else max(max_numeric_cost, tc_int)
                        elif tc_raw:
                            symbolic_nonzero_kernels.append(f"{kn}={tc_raw[:64]}")
                        k_costs.append({"kernel": kn, "total_cost": tc_raw, "numeric_cost": tc_int})
                    empty_kernels = (len(k_costs) == 0)
                    verdict = "PASS"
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
                    elif strict_cost and m == "bc" and (
                        (max_numeric_cost is not None and max_numeric_cost > 0) or symbolic_nonzero_kernels
                    ):
                        verdict = "NONZERO_COST"
                        if symbolic_nonzero_kernels:
                            failures.append(
                                f"FAIAL_COST_{m.upper()}_NONZERO(max={max_numeric_cost}, "
                                f"symbolic={len(symbolic_nonzero_kernels)}: {symbolic_nonzero_kernels[0]})"
                            )
                        else:
                            failures.append(f"FAIAL_COST_{m.upper()}_NONZERO(max={max_numeric_cost})")

                    # Classify `faial-cost` warnings: real kernel parameters (`ParmVarDecl`) & unsupported loops remain
                    # hard FAIL, while unmodeled non-parameter variables (`@AccessState*`, `u<N>`, local bitshift/loop vars)
                    # on a clean `verdict == "PASS"` are downgraded to `[NOTE]` (cannot be supplied via `-p`).
                    warns: list[str] = []
                    nonparam_vars: list[str] = []
                    param_undef_vars: list[str] = []
                    for w in raw_warns:
                        mur = _FAIAL_COST_UNKNOWN_READ_RE.search(w)
                        if mur and verdict == "PASS":
                            rv = f"$read_{mur.group(1)}"
                            if rv not in nonparam_vars:
                                nonparam_vars.append(rv)
                            continue
                        muv = _FAIAL_COST_UNDEF_VAR_RE.search(w)
                        if muv and verdict == "PASS":
                            uv = muv.group(1)
                            is_nonparam = (
                                uv.startswith("@")
                                or bool(re.fullmatch(r"u\d+", uv))
                                or (bool(k_params) and uv not in k_params)
                            )
                            if is_nonparam:
                                if uv not in nonparam_vars:
                                    nonparam_vars.append(uv)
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

                    for w in warns:
                        if w not in all_warnings:
                            all_warnings.append(w)
                    cost_notes: list[str] = []
                    if warns:
                        failures.extend(f"FAIAL_COST_{m.upper()}_WARNING: {w}" for w in warns[:5])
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
            "kernels_analyzed": kernels_analyzed,
            "drf": drf_res,
            "cost": cost_results,
            "warnings": all_warnings,
            "notes": all_notes,
            "failures": failures,
        }
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)

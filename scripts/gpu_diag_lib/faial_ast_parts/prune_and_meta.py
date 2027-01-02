"""Pass 2 of Faial AST folding: `if constexpr` & template/kernel pruning plus kernel metadata collection."""
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from .types_and_shims import _LAUNCH_BOUNDS_RE, _type_elem_bytes


def _prune_and_collect_meta(
    ast: dict[str, Any],
    _eval_node: Callable[[Any], int | None],
    pass1_stats: dict[str, Any],
    *,
    kernel_filter: str = "",
    target_file: str = "",
    include_header_kernels: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    folded_count = int(pass1_stats.get("folded_count") or 0)
    named_unnamed_params = int(pass1_stats.get("named_unnamed_params") or 0)
    constexpr_bindings = int(pass1_stats.get("constexpr_bindings") or 0)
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
        "resolved_total": constexpr_bindings,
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

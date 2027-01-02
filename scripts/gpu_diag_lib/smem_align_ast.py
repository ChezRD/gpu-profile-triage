"""AST-backed static `__shared__` alignment & address-space checker (`SMEM-03`, `SMEM-04`).

Reuses `cuda_ast` (`tree-sitter-cuda`) — zero hand-rolled C++/CUDA parser.

Detects:
- `SMEM-03_CVTA_BITOP_SMEM_MISALIGN` (HIGH):
  Applying bitwise `^ mask`, `| mask`, or align-mask `& ~mask` directly to a byte address
  derived from `__cvta_generic_to_shared(&s_arr[...])` (or a wrapper such as `smem_u32_addr`)
  requires `s_arr` to be aligned to at least `req = next_pow2_above(mask)` (e.g. `^ 32u`
  requires `alignas(64)`). Symbolic `alignas(kAlign)` is also checked (must resolve statically
  or carry `static_assert(kAlign >= req)` / `// SMEM_ALIGN_OK(reason=...)`).
- `SMEM-04_UINTPTR_SHARED_DROP` (HIGH):
  Casting a `__shared__` pointer through `uintptr_t`/`size_t`/`uint64_t` and back to a pointer
  (`reinterpret_cast<T*>(... uintptr_t(raw) ...)`) drops the `.shared` address-space qualifier
  in NVCC/ptxas, emitting generic `LD`/`ST` instead of `LDS`/`STS`; compute alignment offset via
  `__cvta_generic_to_shared(raw)` and pointer-add `raw + off` instead.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .cuda_ast import (
    _PP_TOK_RE,
    _SIZEOF_TYPES,
    AssignExpr,
    CallExpr,
    ConstDecl,
    DefineDecl,
    IntBounds,
    ParsedCudaTU,
    ScopeBlock,
    Tok,
    VarDecl,
    eval_int_bounds_tokens,
    parse_cuda_source,
)

_CVTA_BUILTIN = "__cvta_generic_to_shared"
_INCLUDE_LOCAL_RE = re.compile(r'^\s*#\s*include\s*"([^"]+)"', re.MULTILINE)
_ALIGNAS_RE = re.compile(r"\b(?:alignas|__align__)\s*\(([^)]+)\)")
_SMEM_ALIGN_OK_RE = re.compile(r"SMEM_ALIGN_OK\s*\([^)]*reason\s*=", re.IGNORECASE)
_SMEM_UINTPTR_OK_RE = re.compile(r"SMEM_UINTPTR_OK\s*\([^)]*reason\s*=", re.IGNORECASE)
_STATIC_ASSERT_GE_RE = re.compile(
    r"\bstatic_assert\s*\(\s*([A-Za-z_][A-Za-z0-9_:]*)\s*(?:>=|==)\s*(0x[0-9a-fA-F]+|\d+)[uUlL]*\b"
)
_SIZEOF_ALIGN_RE = re.compile(r"^\s*sizeof\s*\(\s*([A-Za-z_][A-Za-z0-9_:\s]*)\s*\)\s*$")
_INTPTR_CAST_TYPES = frozenset({"uintptr_t", "intptr_t", "size_t", "uint64_t", "int64_t", "ptrdiff_t"})
_INTPTR_RAW_KEYWORDS = ("uintptr_t", "intptr_t", "size_t", "uint64_t", "int64_t", "ptrdiff_t", "unsigned long")
_MAX_SWIZZLE_MASK = 4096


@dataclass(frozen=True)
class _SharedArrayInfo:
    name: str
    declared_align: int | None  # known concrete alignment in bytes, or None if unresolved symbolic alignas(...)
    line: int
    opt_out: bool
    align_expr: str | None = None


def _pow2_above(m: int) -> int:
    p = 1
    while p <= m:
        p <<= 1
    return p


def _tokenize_expr(expr: str, line: int = 1) -> list[Tok]:
    out: list[Tok] = []
    for m in _PP_TOK_RE.finditer(expr):
        s = m.group(0)
        if s[0].isdigit():
            out.append(Tok("NUM", s, line))
        elif s[0].isalpha() or s[0] == "_":
            out.append(Tok("ID", s, line))
        else:
            out.append(Tok("OP", s, line))
    return out


def _base_ident(name: str) -> str:
    return name.split("::")[-1].split("<")[0].strip()


def _walk_functions(scope: ScopeBlock, out: list[ScopeBlock]) -> None:
    for item in scope.items:
        if isinstance(item, ScopeBlock):
            if item.kind == "function":
                out.append(item)
            else:
                _walk_functions(item, out)


def _collect_calls(scope: ScopeBlock, out: list[CallExpr]) -> None:
    for item in scope.items:
        if isinstance(item, CallExpr):
            out.append(item)
        elif isinstance(item, ScopeBlock):
            _collect_calls(item, out)


def _collect_consts(scope: ScopeBlock, env: dict[str, IntBounds | None]) -> None:
    for item in scope.items:
        if isinstance(item, (DefineDecl, ConstDecl)):
            b = eval_int_bounds_tokens(item.expr_tokens, env)
            if b is not None:
                env[item.name] = b
        elif isinstance(item, VarDecl) and item.init_tokens and "constexpr" in item.storage_quals:
            b = eval_int_bounds_tokens(item.init_tokens, env)
            if b is not None:
                env[item.name] = b
        elif isinstance(item, ScopeBlock) and item.kind in ("tu", "namespace"):
            _collect_consts(item, env)


def _parse_file_cached(path: Path, cache: dict[Path, tuple[str, ParsedCudaTU]]) -> tuple[str, ParsedCudaTU] | None:
    rp = path.resolve()
    if rp in cache:
        return cache[rp]
    if not rp.is_file():
        return None
    raw = rp.read_bytes().decode("utf-8", errors="replace")
    parsed = parse_cuda_source(raw)
    cache[rp] = (raw, parsed)
    return cache[rp]


def _discover_cvta_wrappers(
    files: list[Path],
    cache: dict[Path, tuple[str, ParsedCudaTU]],
) -> set[str]:
    """Fixed-point discovery of functions calling `__cvta_generic_to_shared` across scanned files + 1-hop local includes."""
    cand_paths: list[Path] = []
    seen_p: set[Path] = set()

    def _add_path(p: Path) -> None:
        rp = p.resolve()
        if rp not in seen_p and rp.is_file():
            seen_p.add(rp)
            cand_paths.append(rp)

    for f in files:
        if f.suffix not in (".cu", ".cuh"):
            continue
        _add_path(f)
        raw = f.read_bytes().decode("utf-8", errors="replace")
        for m in _INCLUDE_LOCAL_RE.finditer(raw):
            inc = m.group(1)
            for base_dir in (f.parent, f.parent.parent):
                cand = base_dir / inc
                if cand.is_file():
                    _add_path(cand)
                    break

    fn_callees: list[tuple[str, set[str]]] = []
    for p in cand_paths:
        raw_text = p.read_bytes().decode("utf-8", errors="replace")
        if _CVTA_BUILTIN not in raw_text and "smem" not in raw_text.lower() and "shared" not in raw_text.lower():
            continue
        res = _parse_file_cached(p, cache)
        if res is None:
            continue
        _, parsed = res
        funcs: list[ScopeBlock] = []
        _walk_functions(parsed.tu, funcs)
        for fn in funcs:
            if not fn.name:
                continue
            # Only treat true thin pointer->address wrappers as cvta wrappers (not kernels/stage helpers):
            # 1..2 params with at least one pointer param, <= 2 calls in body, and no local __shared__ decls.
            if not (1 <= len(fn.params) <= 2 and any(p.ptr_depth > 0 for p in fn.params)):
                continue
            has_shared = False
            stack = list(fn.items)
            while stack:
                it = stack.pop()
                if isinstance(it, VarDecl) and "__shared__" in it.storage_quals:
                    has_shared = True
                    break
                if isinstance(it, ScopeBlock):
                    stack.extend(it.items)
            if has_shared:
                continue
            calls: list[CallExpr] = []
            _collect_calls(fn, calls)
            if not calls or len(calls) > 2:
                continue
            callees = {_base_ident(c.callee) for c in calls}
            fn_callees.append((_base_ident(fn.name), callees))

    wrappers: set[str] = {_CVTA_BUILTIN}
    changed = True
    while changed:
        changed = False
        for fname, callees in fn_callees:
            if fname not in wrappers and (callees & wrappers):
                wrappers.add(fname)
                changed = True
    return wrappers


def _natural_align(base_type: str) -> int | None:
    bt = re.sub(r"\b(?:const|volatile|struct|class)\b", " ", base_type).strip()
    bt = re.sub(r"\s+", " ", bt)
    if bt in _SIZEOF_TYPES:
        return _SIZEOF_TYPES[bt]
    tail = bt.split("::")[-1].strip()
    return _SIZEOF_TYPES.get(tail)


def _has_opt_out(raw_lines: list[str], start_ln: int, end_ln: int, pat: re.Pattern[str] = _SMEM_ALIGN_OK_RE) -> bool:
    lo = max(0, start_ln - 2)
    hi = min(len(raw_lines), end_ln + 1)
    return any(pat.search(ln) for ln in raw_lines[lo:hi])


def _collect_static_assert_align_lbs(code_lines: list[str]) -> dict[str, int]:
    """Collect `static_assert(kAlign >= N)` / `static_assert(kAlign == N)` lower bounds."""
    lbs: dict[str, int] = {}
    joined = "\n".join(code_lines)
    for m in _STATIC_ASSERT_GE_RE.finditer(joined):
        sym = m.group(1).strip()
        try:
            val = int(m.group(2), 0)
        except ValueError:
            continue
        if val > 0:
            lbs[sym] = max(lbs.get(sym, 0), val)
            tail = sym.split("::")[-1]
            lbs[tail] = max(lbs.get(tail, 0), val)
    return lbs


def _extract_shared_arrays(
    fn: ScopeBlock,
    code_lines: list[str],
    raw_lines: list[str],
    const_env: dict[str, IntBounds | None],
    assert_lbs: dict[str, int] | None = None,
) -> dict[str, _SharedArrayInfo]:
    out: dict[str, _SharedArrayInfo] = {}
    lbs = assert_lbs or {}

    def _walk(scope: ScopeBlock) -> None:
        for item in scope.items:
            if isinstance(item, VarDecl):
                if "__shared__" in item.storage_quals and "extern" not in item.storage_quals and item.name:
                    lo = max(0, item.line - 1)
                    hi = min(len(code_lines), max(item.end_line, item.line))
                    decl_src = " ".join(code_lines[lo:hi])
                    m_al = _ALIGNAS_RE.search(decl_src)
                    declared: int | None
                    align_expr: str | None = None
                    if m_al:
                        align_expr = m_al.group(1).strip()
                        al_toks = _tokenize_expr(align_expr, item.line)
                        bounds = eval_int_bounds_tokens(al_toks, const_env)
                        if bounds is not None and bounds[0] == bounds[1] and bounds[0] > 0:
                            declared = bounds[0]
                        elif (m_sz := _SIZEOF_ALIGN_RE.match(align_expr)) and _natural_align(m_sz.group(1)):
                            declared = _natural_align(m_sz.group(1))
                        elif align_expr in lbs:
                            declared = lbs[align_expr]
                        elif align_expr.split("::")[-1] in lbs:
                            declared = lbs[align_expr.split("::")[-1]]
                        else:
                            # Unresolved symbolic `alignas(kAlign)` — track as None (never fail-open silently!)
                            declared = None
                    else:
                        declared = _natural_align(item.base_type)
                    if declared is not None or align_expr is not None:
                        out[item.name] = _SharedArrayInfo(
                            name=item.name,
                            declared_align=declared,
                            line=item.line,
                            opt_out=_has_opt_out(raw_lines, item.line, item.end_line),
                            align_expr=align_expr,
                        )
            elif isinstance(item, ScopeBlock):
                _walk(item)

    _walk(fn)
    return out


def _extract_all_shared_vars(fn: ScopeBlock, raw_lines: list[str]) -> dict[str, tuple[int, bool]]:
    """Collect ALL `__shared__` variable names in `fn` (both `extern __shared__` and static)."""
    out: dict[str, tuple[int, bool]] = {}

    def _walk(scope: ScopeBlock) -> None:
        for item in scope.items:
            if isinstance(item, VarDecl) and "__shared__" in item.storage_quals and item.name:
                out[item.name] = (item.line, _has_opt_out(raw_lines, item.line, item.end_line, _SMEM_UINTPTR_OK_RE))
            elif isinstance(item, ScopeBlock):
                _walk(item)

    _walk(fn)
    return out


def _is_intptr_type_tokens(type_toks: list[Tok]) -> bool:
    """Return True if `type_toks` names an integer pointer-width type (e.g., `uintptr_t`, `size_t`, `unsigned long`)."""
    if not type_toks or any(t.text == "*" for t in type_toks):
        return False
    ids = [t.text for t in type_toks if t.kind == "ID"]
    if not ids:
        return False
    if ids[-1] in _INTPTR_CAST_TYPES:
        return True
    joined = " ".join(ids)
    return joined in ("unsigned long", "unsigned long long", "long unsigned int", "long long unsigned int")


def _is_ptr_type_tokens(type_toks: list[Tok]) -> bool:
    """Return True if `type_toks` names a pointer type (contains `*`)."""
    return any(t.text == "*" for t in type_toks)


def _match_close_angle(toks: list[Tok], open_i: int) -> int:
    depth = 0
    for j in range(open_i, len(toks)):
        if toks[j].text == "<":
            depth += 1
        elif toks[j].text == ">":
            depth -= 1
            if depth == 0:
                return j
    return -1


def _match_close_paren(toks: list[Tok], open_i: int) -> int:
    depth = 0
    for j in range(open_i, len(toks)):
        if toks[j].text == "(":
            depth += 1
        elif toks[j].text == ")":
            depth -= 1
            if depth == 0:
                return j
    return -1


def _expr_references_smem_direct(
    toks: list[Tok],
    smem_vars: dict[str, tuple[int, bool]],
    cvta_wrappers: set[str],
) -> str | None:
    """Return shared var name if `toks` references it directly (not wrapped inside a `cvta` call)."""
    i = 0
    while i < len(toks):
        if toks[i].kind == "ID" and toks[i].text in cvta_wrappers and i + 1 < len(toks) and toks[i + 1].text == "(":
            close_p = _match_close_paren(toks, i + 1)
            i = close_p + 1 if close_p > i else i + 1
            continue
        if toks[i].kind == "ID" and toks[i].text in smem_vars:
            return toks[i].text
        i += 1
    return None


def _expr_has_smem_uintptr(
    toks: list[Tok],
    smem_vars: dict[str, tuple[int, bool]],
    uint_smem_vars: dict[str, str],
    cvta_wrappers: set[str],
) -> str | None:
    """Return shared var name if `toks` casts a `__shared__` ptr to an integer type or uses a tracked intptr var."""
    i = 0
    while i < len(toks):
        t = toks[i]
        # Skip cvta wrapper calls completely (canonical safe path)
        if t.kind == "ID" and t.text in cvta_wrappers and i + 1 < len(toks) and toks[i + 1].text == "(":
            close_p = _match_close_paren(toks, i + 1)
            i = close_p + 1 if close_p > i else i + 1
            continue
        if t.kind == "ID" and t.text in uint_smem_vars:
            return uint_smem_vars[t.text]
        # C++ cast: reinterpret_cast<uintptr_t>(raw) / static_cast<uintptr_t>(...)
        if t.kind == "ID" and t.text in ("reinterpret_cast", "static_cast") and i + 1 < len(toks) and toks[i + 1].text == "<":
            end_a = _match_close_angle(toks, i + 1)
            if end_a > i + 1 and end_a + 1 < len(toks) and toks[end_a + 1].text == "(":
                end_p = _match_close_paren(toks, end_a + 1)
                if end_p > end_a + 1 and _is_intptr_type_tokens(toks[i + 2 : end_a]):
                    arg_toks = toks[end_a + 2 : end_p]
                    sm = _expr_references_smem_direct(arg_toks, smem_vars, cvta_wrappers)
                    if sm is not None:
                        return sm
        # Functional / C-style cast: uintptr_t(raw) or (uintptr_t)raw
        if t.kind == "ID" and t.text in _INTPTR_CAST_TYPES and i + 1 < len(toks) and toks[i + 1].text == "(":
            end_p = _match_close_paren(toks, i + 1)
            if end_p > i + 1:
                sm = _expr_references_smem_direct(toks[i + 2 : end_p], smem_vars, cvta_wrappers)
                if sm is not None:
                    return sm
        if t.text == "(":
            end_p = _match_close_paren(toks, i)
            if end_p > i + 1 and _is_intptr_type_tokens(toks[i + 1 : end_p]) and end_p + 1 < len(toks):
                # Inspect the operand immediately following `(uintptr_t)`
                if toks[end_p + 1].text == "(":
                    op_end = _match_close_paren(toks, end_p + 1)
                    sub = toks[end_p + 2 : op_end] if op_end > end_p + 1 else toks[end_p + 1 : end_p + 2]
                else:
                    sub = toks[end_p + 1 : min(len(toks), end_p + 4)]
                sm = _expr_references_smem_direct(sub, smem_vars, cvta_wrappers)
                if sm is not None:
                    return sm
        i += 1
    return None


def _scan_expr_for_smem_uintptr_ptr_cast(
    toks: list[Tok],
    smem_vars: dict[str, tuple[int, bool]],
    uint_smem_vars: dict[str, str],
    cvta_wrappers: set[str],
    hits: list[tuple[str, int]],
) -> None:
    """Detect `reinterpret_cast<T*>(...)` or `(T*)(...)` whose operand passes a `__shared__` ptr through `uintptr_t`."""
    i = 0
    while i < len(toks):
        t = toks[i]
        # C++ reinterpret_cast<T*>(expr)
        if t.kind == "ID" and t.text == "reinterpret_cast" and i + 1 < len(toks) and toks[i + 1].text == "<":
            end_a = _match_close_angle(toks, i + 1)
            if end_a > i + 1 and end_a + 1 < len(toks) and toks[end_a + 1].text == "(":
                end_p = _match_close_paren(toks, end_a + 1)
                if end_p > end_a + 1 and _is_ptr_type_tokens(toks[i + 2 : end_a]):
                    sm = _expr_has_smem_uintptr(toks[end_a + 2 : end_p], smem_vars, uint_smem_vars, cvta_wrappers)
                    if sm is not None:
                        hits.append((sm, t.line))
        # C-style cast: (T*)(expr) or (T*)expr
        elif t.text == "(":
            end_p = _match_close_paren(toks, i)
            if end_p > i + 1 and _is_ptr_type_tokens(toks[i + 1 : end_p]) and end_p + 1 < len(toks):
                cast_body = toks[i + 1 : end_p]
                if all(
                    x.kind == "ID" or x.text in ("*", "const", "volatile", "unsigned", "signed", "long", "short", "::", "<", ">")
                    for x in cast_body
                ):
                    if toks[end_p + 1].text == "(":
                        op_end = _match_close_paren(toks, end_p + 1)
                        sub = toks[end_p + 2 : op_end] if op_end > end_p + 1 else toks[end_p + 1 :]
                    else:
                        sub = toks[end_p + 1 :]
                    sm = _expr_has_smem_uintptr(sub, smem_vars, uint_smem_vars, cvta_wrappers)
                    if sm is not None:
                        hits.append((sm, t.line))
        i += 1


def _walk_body_for_smem_uintptr(
    scope: ScopeBlock,
    smem_vars: dict[str, tuple[int, bool]],
    uint_smem_vars: dict[str, str],
    cvta_wrappers: set[str],
    hits: list[tuple[str, int]],
) -> None:
    for item in scope.items:
        if isinstance(item, ConstDecl):
            if item.expr_tokens:
                _scan_expr_for_smem_uintptr_ptr_cast(item.expr_tokens, smem_vars, uint_smem_vars, cvta_wrappers, hits)
                sm = _expr_has_smem_uintptr(item.expr_tokens, smem_vars, uint_smem_vars, cvta_wrappers)
                if sm is not None:
                    uint_smem_vars[item.name] = sm
        elif isinstance(item, VarDecl):
            if item.init_tokens:
                _scan_expr_for_smem_uintptr_ptr_cast(item.init_tokens, smem_vars, uint_smem_vars, cvta_wrappers, hits)
                if item.ptr_depth == 0:
                    sm = _expr_has_smem_uintptr(item.init_tokens, smem_vars, uint_smem_vars, cvta_wrappers)
                    if sm is not None:
                        uint_smem_vars[item.name] = sm
                    elif item.name in uint_smem_vars:
                        del uint_smem_vars[item.name]
        elif isinstance(item, AssignExpr):
            _scan_expr_for_smem_uintptr_ptr_cast(item.rhs_tokens, smem_vars, uint_smem_vars, cvta_wrappers, hits)
            if len(item.lhs_tokens) == 1 and item.lhs_tokens[0].kind == "ID":
                lhs_name = item.lhs_tokens[0].text
                sm = _expr_has_smem_uintptr(item.rhs_tokens, smem_vars, uint_smem_vars, cvta_wrappers)
                if sm is not None:
                    uint_smem_vars[lhs_name] = sm
                elif lhs_name in uint_smem_vars:
                    del uint_smem_vars[lhs_name]
        elif isinstance(item, CallExpr):
            for arg_toks in item.args:
                _scan_expr_for_smem_uintptr_ptr_cast(arg_toks, smem_vars, uint_smem_vars, cvta_wrappers, hits)
        elif isinstance(item, ScopeBlock):
            _walk_body_for_smem_uintptr(item, smem_vars, uint_smem_vars, cvta_wrappers, hits)


def _strip_outer_parens(toks: list[Tok]) -> list[Tok]:
    while len(toks) >= 2 and toks[0].text == "(" and toks[-1].text == ")":
        depth = 0
        wraps_all = True
        for i, t in enumerate(toks):
            if t.text == "(":
                depth += 1
            elif t.text == ")":
                depth -= 1
                if depth == 0 and i < len(toks) - 1:
                    wraps_all = False
                    break
        if wraps_all and depth == 0:
            toks = toks[1:-1]
        else:
            break
    return toks


def _strip_outer_casts(toks: list[Tok]) -> list[Tok]:
    """Strip C++ `static_cast<T>(...)` / `reinterpret_cast<T>(...)` and C `(uint32_t)(...)` casts."""
    changed = True
    while changed and toks:
        changed = False
        toks = _strip_outer_parens(toks)
        if not toks:
            break
        # static_cast<...>(inner)
        if toks[0].kind == "ID" and toks[0].text in ("static_cast", "reinterpret_cast", "const_cast") and len(toks) >= 5 and toks[1].text == "<":
            ang = 0
            j = 1
            while j < len(toks):
                if toks[j].text == "<":
                    ang += 1
                elif toks[j].text == ">":
                    ang -= 1
                    if ang == 0:
                        break
                j += 1
            if j + 1 < len(toks) and toks[j + 1].text == "(" and toks[-1].text == ")":
                inner = _strip_outer_parens(toks[j + 1 :])
                if len(inner) < len(toks[j + 1 :]):
                    toks = inner
                    changed = True
                    continue
        # C-style cast `(type)expr`
        if toks[0].text == "(":
            depth = 0
            close_i = -1
            for i, t in enumerate(toks):
                if t.text == "(":
                    depth += 1
                elif t.text == ")":
                    depth -= 1
                    if depth == 0:
                        close_i = i
                        break
            if 1 <= close_i < len(toks) - 1:
                cast_body = toks[1:close_i]
                if all(t.kind == "ID" or t.text in ("*", "const", "unsigned", "signed", "long", "short", "::") for t in cast_body):
                    toks = toks[close_i + 1 :]
                    changed = True
    return toks


def _split_top_level_op(toks: list[Tok], ops: frozenset[str]) -> list[tuple[list[Tok], str, list[Tok]]]:
    """Return `(lhs, op, rhs)` splits at top-level occurrences of any operator in `ops`."""
    toks = _strip_outer_parens(toks)
    depth_p = depth_b = depth_a = 0
    hits: list[tuple[list[Tok], str, list[Tok]]] = []
    for i, t in enumerate(toks):
        txt = t.text
        if txt == "(":
            depth_p += 1
        elif txt == ")":
            depth_p = max(0, depth_p - 1)
        elif txt == "[":
            depth_b += 1
        elif txt == "]":
            depth_b = max(0, depth_b - 1)
        elif txt == "<" and i > 0 and toks[i - 1].kind == "ID" and toks[i - 1].text in ("static_cast", "reinterpret_cast"):
            depth_a += 1
        elif txt == ">" and depth_a > 0:
            depth_a -= 1
        elif depth_p == 0 and depth_b == 0 and depth_a == 0 and t.kind == "OP" and txt in ops and 0 < i < len(toks) - 1:
            hits.append((toks[:i], txt, toks[i + 1 :]))
    return hits


def _direct_cvta_call_array(
    toks: list[Tok],
    cvta_wrappers: set[str],
    smem_arrays: dict[str, _SharedArrayInfo],
) -> str | None:
    """If `toks` is (up to casts/parens) `wrapper(&s_arr[...])` / `wrapper(s_arr + ...)`, return `s_arr`."""
    toks = _strip_outer_casts(toks)
    if len(toks) < 3 or toks[-1].text != ")":
        return None
    # Allow qualified callee `ns::smem_u32_addr(...)`
    i = 0
    callee_parts: list[str] = []
    while i < len(toks) and (toks[i].kind == "ID" or toks[i].text == "::"):
        if toks[i].kind == "ID":
            callee_parts.append(toks[i].text)
        i += 1
    if not callee_parts or i >= len(toks) or toks[i].text != "(":
        return None
    callee = callee_parts[-1]
    if callee not in cvta_wrappers:
        return None
    # Verify the `(` at `i` matches the final `)`
    depth = 0
    for j in range(i, len(toks)):
        if toks[j].text == "(":
            depth += 1
        elif toks[j].text == ")":
            depth -= 1
            if depth == 0 and j < len(toks) - 1:
                return None
    if depth != 0:
        return None
    arg_toks = toks[i + 1 : -1]
    # Find the root `__shared__` array identifier referenced in the pointer argument
    for t in arg_toks:
        if t.kind == "ID" and t.text in smem_arrays:
            return t.text
    return None


def _resolve_cvta_expr_array(
    toks: list[Tok],
    cvta_wrappers: set[str],
    smem_arrays: dict[str, _SharedArrayInfo],
    cvta_vars: dict[str, str],
) -> str | None:
    """Return the underlying `__shared__` array name if `toks` evaluates to a `cvta`-derived SMEM address."""
    stripped = _strip_outer_casts(toks)
    if not stripped:
        return None
    if len(stripped) == 1 and stripped[0].kind == "ID" and stripped[0].text in cvta_vars:
        return cvta_vars[stripped[0].text]
    arr = _direct_cvta_call_array(stripped, cvta_wrappers, smem_arrays)
    if arr is not None:
        return arr
    # Propagate through linear/bitwise address offsets (`sx + 16u`, `sx ^ 32u`, `sx | 32u`, `sx & ~15u`)
    for op_group in (frozenset({"|"}), frozenset({"^"}), frozenset({"&"}), frozenset({"+", "-"})):
        for lhs, _op, rhs in _split_top_level_op(stripped, op_group):
            l_arr = _resolve_cvta_expr_array(lhs, cvta_wrappers, smem_arrays, cvta_vars)
            if l_arr is not None:
                return l_arr
            r_arr = _resolve_cvta_expr_array(rhs, cvta_wrappers, smem_arrays, cvta_vars)
            if r_arr is not None:
                return r_arr
    return None


def _eval_mask_upper(toks: list[Tok], const_env: dict[str, IntBounds | None]) -> int | None:
    """Conservative upper bound on a non-negative bitmask expression (e.g. `32u`, `((row>>1)&3)<<4`)."""
    toks = _strip_outer_casts(toks)
    if not toks:
        return None
    b = eval_int_bounds_tokens(toks, const_env)
    if b is not None:
        lo, hi = b
        if lo >= 0 and hi > 0:
            return hi
        return None
    # Handle `(expr) << k` and `(expr) * k` where `expr` has a bounded `& mask`
    for lhs, op, rhs in _split_top_level_op(toks, frozenset({"<<", "*"})):
        rb = eval_int_bounds_tokens(_strip_outer_casts(rhs), const_env)
        if rb is not None and rb[0] == rb[1] and rb[0] >= 0:
            lu = _eval_mask_upper(lhs, const_env)
            if lu is not None:
                if op == "<<" and rb[0] <= 12:
                    return lu << rb[0]
                if op == "*" and rb[0] <= 4096:
                    return lu * rb[0]
    # Handle `expr & const_mask` (upper bound is `const_mask` whenever `const_mask > 0`)
    for lhs, _op, rhs in _split_top_level_op(toks, frozenset({"&"})):
        rb = eval_int_bounds_tokens(_strip_outer_casts(rhs), const_env)
        if rb is not None and rb[0] == rb[1] and rb[0] > 0:
            return rb[0]
        lb = eval_int_bounds_tokens(_strip_outer_casts(lhs), const_env)
        if lb is not None and lb[0] == lb[1] and lb[0] > 0:
            return lb[0]
    return None


def _eval_align_and_mask_bits(toks: list[Tok], const_env: dict[str, IntBounds | None]) -> int | None:
    """For `& ~M` or `& (-K)`, return `M` (bits cleared by align mask) if `0 < M <= _MAX_SWIZZLE_MASK`."""
    toks = _strip_outer_casts(toks)
    if not toks:
        return None
    if toks[0].kind == "OP" and toks[0].text == "~":
        b = eval_int_bounds_tokens(_strip_outer_casts(toks[1:]), const_env)
        if b is not None and b[0] == b[1] and 0 < b[0] <= _MAX_SWIZZLE_MASK:
            return b[0]
        return None
    b = eval_int_bounds_tokens(toks, const_env)
    if b is not None and b[0] == b[1] and b[0] < 0:
        m = ~b[0]
        if 0 < m <= _MAX_SWIZZLE_MASK:
            return m
    return None


def _scan_expr_for_bitops(
    toks: list[Tok],
    cvta_wrappers: set[str],
    smem_arrays: dict[str, _SharedArrayInfo],
    cvta_vars: dict[str, str],
    const_env: dict[str, IntBounds | None],
    findings: list[tuple[str, int, str, int, int]],
) -> None:
    """Recursively inspect `toks` for `cvta_addr ^/|/& mask` outside wrapper argument lists."""
    toks = _strip_outer_casts(toks)
    if not toks:
        return
    # Do NOT descend into the pointer argument of `smem_u32_addr(&s_x[r][col ^ ...])` — that XOR is on an index!
    if _direct_cvta_call_array(toks, cvta_wrappers, smem_arrays) is not None:
        return

    matched_top = False
    for op_group in (frozenset({"|"}), frozenset({"^"}), frozenset({"&"})):
        splits = _split_top_level_op(toks, op_group)
        if not splits:
            continue
        matched_top = True
        for lhs, op, rhs in splits:
            l_arr = _resolve_cvta_expr_array(lhs, cvta_wrappers, smem_arrays, cvta_vars)
            r_arr = _resolve_cvta_expr_array(rhs, cvta_wrappers, smem_arrays, cvta_vars)
            pair: tuple[str, list[Tok]] | None = None
            if l_arr is not None and r_arr is None:
                pair = (l_arr, rhs)
            elif r_arr is not None and l_arr is None:
                pair = (r_arr, lhs)
            if pair is not None:
                arr_name, mask_toks = pair
                mask_hi: int | None
                if op in ("^", "|"):
                    mask_hi = _eval_mask_upper(mask_toks, const_env)
                else:
                    mask_hi = _eval_align_and_mask_bits(mask_toks, const_env)
                if mask_hi is not None and 0 < mask_hi <= _MAX_SWIZZLE_MASK:
                    req = _pow2_above(mask_hi)
                    ln = mask_toks[0].line if mask_toks else lhs[0].line
                    findings.append((arr_name, ln, op, mask_hi, req))
            _scan_expr_for_bitops(lhs, cvta_wrappers, smem_arrays, cvta_vars, const_env, findings)
            _scan_expr_for_bitops(rhs, cvta_wrappers, smem_arrays, cvta_vars, const_env, findings)
        break

    if not matched_top:
        # Recurse into parenthesized sub-expressions and non-cvta call arguments
        i = 0
        while i < len(toks):
            if toks[i].text == "(":
                # Skip argument list if immediately preceded by a cvta wrapper call
                prev_is_cvta = i > 0 and toks[i - 1].kind == "ID" and toks[i - 1].text in cvta_wrappers
                depth = 0
                j = i
                while j < len(toks):
                    if toks[j].text == "(":
                        depth += 1
                    elif toks[j].text == ")":
                        depth -= 1
                        if depth == 0:
                            break
                    j += 1
                if not prev_is_cvta and j > i + 1:
                    _scan_expr_for_bitops(toks[i + 1 : j], cvta_wrappers, smem_arrays, cvta_vars, const_env, findings)
                i = j + 1
            else:
                i += 1


def _walk_body_for_bitops(
    scope: ScopeBlock,
    cvta_wrappers: set[str],
    smem_arrays: dict[str, _SharedArrayInfo],
    cvta_vars: dict[str, str],
    fn_consts: dict[str, IntBounds | None],
    findings: list[tuple[str, int, str, int, int]],
) -> None:
    for item in scope.items:
        if isinstance(item, ConstDecl):
            if item.expr_tokens:
                b = eval_int_bounds_tokens(item.expr_tokens, fn_consts)
                if b is not None:
                    fn_consts[item.name] = b
                _scan_expr_for_bitops(
                    item.expr_tokens, cvta_wrappers, smem_arrays, cvta_vars, fn_consts, findings
                )
                arr = _resolve_cvta_expr_array(item.expr_tokens, cvta_wrappers, smem_arrays, cvta_vars)
                if arr is not None:
                    cvta_vars[item.name] = arr
                elif item.name in cvta_vars:
                    del cvta_vars[item.name]
        elif isinstance(item, VarDecl):
            if item.init_tokens:
                if "constexpr" in item.storage_quals or "const" in item.storage_quals:
                    b = eval_int_bounds_tokens(item.init_tokens, fn_consts)
                    if b is not None:
                        fn_consts[item.name] = b
                _scan_expr_for_bitops(
                    item.init_tokens, cvta_wrappers, smem_arrays, cvta_vars, fn_consts, findings
                )
                arr = _resolve_cvta_expr_array(item.init_tokens, cvta_wrappers, smem_arrays, cvta_vars)
                if arr is not None:
                    cvta_vars[item.name] = arr
                elif item.name in cvta_vars:
                    del cvta_vars[item.name]
        elif isinstance(item, AssignExpr):
            _scan_expr_for_bitops(
                item.rhs_tokens, cvta_wrappers, smem_arrays, cvta_vars, fn_consts, findings
            )
            if len(item.lhs_tokens) == 1 and item.lhs_tokens[0].kind == "ID":
                lhs_name = item.lhs_tokens[0].text
                arr = _resolve_cvta_expr_array(item.rhs_tokens, cvta_wrappers, smem_arrays, cvta_vars)
                if arr is not None:
                    cvta_vars[lhs_name] = arr
                elif lhs_name in cvta_vars:
                    del cvta_vars[lhs_name]
        elif isinstance(item, CallExpr):
            callee = _base_ident(item.callee)
            if callee not in cvta_wrappers:
                for arg_toks in item.args:
                    _scan_expr_for_bitops(
                        arg_toks, cvta_wrappers, smem_arrays, cvta_vars, fn_consts, findings
                    )
        elif isinstance(item, ScopeBlock):
            _walk_body_for_bitops(item, cvta_wrappers, smem_arrays, cvta_vars, fn_consts, findings)


def scan_smem_cvta_align_defects(
    files: list[Path],
    violations: list[dict[str, Any]],
    counts: dict[str, int],
) -> None:
    """AST-scan CUDA files for `SMEM-03_CVTA_BITOP_SMEM_MISALIGN` and `SMEM-04_UINTPTR_SHARED_DROP`."""
    cu_files = [f for f in files if f.suffix in (".cu", ".cuh") and f.is_file()]
    if not cu_files:
        return
    cache: dict[Path, tuple[str, ParsedCudaTU]] = {}
    cvta_wrappers: set[str] | None = None

    for f in cu_files:
        raw = f.read_bytes().decode("utf-8", errors="replace")
        has_bitop = any(op in raw for op in ("^", "|", "&"))
        has_intptr = any(kw in raw for kw in _INTPTR_RAW_KEYWORDS)
        if "__shared__" not in raw or (not has_bitop and not has_intptr):
            continue
        if cvta_wrappers is None:
            cvta_wrappers = _discover_cvta_wrappers(cu_files, cache)
        res = _parse_file_cached(f, cache)
        if res is None:
            continue
        raw_text, parsed = res
        raw_lines = raw_text.splitlines()
        code_lines = parsed.masked_no_str.splitlines()
        tu_consts: dict[str, IntBounds | None] = {}
        _collect_consts(parsed.tu, tu_consts)
        assert_lbs = _collect_static_assert_align_lbs(code_lines)

        funcs: list[ScopeBlock] = []
        _walk_functions(parsed.tu, funcs)
        for fn in funcs:
            fname = fn.name or "<anon>"

            # SMEM-03: cvta bitops on static __shared__ arrays (including unresolved symbolic alignas(kAlign))
            if has_bitop:
                fn_consts = dict(tu_consts)
                _collect_consts(fn, fn_consts)
                smem_arrays = _extract_shared_arrays(fn, code_lines, raw_lines, fn_consts, assert_lbs)
                if smem_arrays:
                    cvta_vars: dict[str, str] = {}
                    findings: list[tuple[str, int, str, int, int]] = []
                    _walk_body_for_bitops(fn, cvta_wrappers, smem_arrays, cvta_vars, fn_consts, findings)

                    # Deduplicate per (function, smem_array), keeping the strictest required alignment
                    worst_by_arr: dict[str, tuple[int, str, int, int]] = {}
                    for arr_name, ln, op, mask_hi, req in findings:
                        info = smem_arrays[arr_name]
                        if info.opt_out or (info.declared_align is not None and info.declared_align >= req):
                            continue
                        if _has_opt_out(raw_lines, ln, ln):
                            continue
                        prev = worst_by_arr.get(arr_name)
                        if prev is None or req > prev[3]:
                            worst_by_arr[arr_name] = (ln, op, mask_hi, req)

                    for arr_name, (ln, op, mask_hi, req) in worst_by_arr.items():
                        info = smem_arrays[arr_name]
                        counts["sync_hazards"] = counts.get("sync_hazards", 0) + 1
                        if info.declared_align is None:
                            align_desc = (
                                f"symbolic `alignas({info.align_expr})` cannot be statically proved >= {req}B; "
                                f"add `static_assert({info.align_expr} >= {req})` or concrete `alignas({req})` "
                                f"(or `// SMEM_ALIGN_OK(reason=...)`)"
                            )
                        else:
                            align_desc = (
                                f"align={info.declared_align}B < required {req}B) -> "
                                f"`ptxas` can place `{arr_name}` off {req}B boundaries so `{op} {mask_hi}` silently aliases "
                                f"adjacent static SMEM; declare `__shared__ alignas({req})` (or `// SMEM_ALIGN_OK(reason=...)`)"
                            )
                        violations.append({
                            "rule": "SMEM-03_CVTA_BITOP_SMEM_MISALIGN",
                            "severity": "HIGH",
                            "file": str(f),
                            "line": ln,
                            "snippet": (
                                f"`{fname}` applies `{op} {mask_hi}` to `cvta` SMEM byte address of static `__shared__` "
                                f"`{arr_name}` (line {info.line}, {align_desc}"
                            ),
                        })

            # SMEM-04: casting __shared__ pointer through uintptr_t back to pointer drops `.shared` address space
            if has_intptr:
                all_smem = _extract_all_shared_vars(fn, raw_lines)
                if all_smem:
                    uint_smem_vars: dict[str, str] = {}
                    u_hits: list[tuple[str, int]] = []
                    _walk_body_for_smem_uintptr(fn, all_smem, uint_smem_vars, cvta_wrappers, u_hits)
                    seen_u: set[str] = set()
                    for sm_name, ln in u_hits:
                        if sm_name in seen_u:
                            continue
                        decl_ln, decl_ok = all_smem[sm_name]
                        if decl_ok or _has_opt_out(raw_lines, ln, ln, _SMEM_UINTPTR_OK_RE):
                            continue
                        seen_u.add(sm_name)
                        counts["sync_hazards"] = counts.get("sync_hazards", 0) + 1
                        violations.append({
                            "rule": "SMEM-04_UINTPTR_SHARED_DROP",
                            "severity": "HIGH",
                            "file": str(f),
                            "line": ln,
                            "snippet": (
                                f"`{fname}` casts `__shared__` `{sm_name}` (line {decl_ln}) through `uintptr_t` back to a pointer -> "
                                "NVCC/ptxas drops the `.shared` address space and emits generic `LD`/`ST` (+7 regs, slower) instead of `LDS`/`STS`; "
                                "compute offset via `uint32_t s = __cvta_generic_to_shared(raw); uint32_t off = ...; T* p = reinterpret_cast<T*>(raw + off);` "
                                "(or `// SMEM_UINTPTR_OK(reason=...)`)"
                            ),
                        })

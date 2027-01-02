"""C11 parameter binding checks and `tree-sitter-cuda` AST ABI extraction for `codegen_bundle_gate`."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

from ..config_loader import load_abi_schema_cfg, load_codecs_cfg
from ..cuda_ast import ScopeBlock, mask_cpp, parse_cuda_source

_C11_ARGS_DECL_RE = re.compile(r"\bCgArgs_([A-Za-z0-9_]+)\s+([A-Za-z_][A-Za-z0-9_]*)\s*;")
_C11_FIELD_ASSIGN_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\.([A-Za-z_][A-Za-z0-9_]*)\s*=(?!=)")
_PP_DEFINE_INT_RE = re.compile(r"^\s*#\s*define\s+([A-Za-z_][A-Za-z0-9_]*)\s+(0[xX][0-9A-Fa-f]+|\d+)\b")
_PP_COND_RE = re.compile(r"^\s*#\s*(if|ifdef|ifndef|elif|else|endif)\b(.*)$")
_PP_TOK_RE = re.compile(r"\s*(defined|&&|\|\||==|!=|!|\(|\)|0[xX][0-9A-Fa-f]+|\d+|[A-Za-z_][A-Za-z0-9_]*)")

_SCALAR_KIND_MAP: dict[str, str] = {
    "bool": "bool",
    "char": "i8",
    "int8_t": "i8",
    "uint8_t": "u8",
    "short": "i16",
    "int16_t": "i16",
    "uint16_t": "u16",
    "int": "i32",
    "int32_t": "i32",
    "unsigned": "u32",
    "unsigned int": "u32",
    "uint32_t": "u32",
    "long": "i64",
    "int64_t": "i64",
    "size_t": "u64",
    "uint64_t": "u64",
    "float": "f32",
    "double": "f64",
}

_PTR_ALIGN_MAP: dict[str, int] = {
    "uint4": 16,
    "int4": 16,
    "float4": 16,
    "double2": 16,
    "uint2": 8,
    "int2": 8,
    "float2": 8,
    "uint64_t": 8,
    "int64_t": 8,
    "double": 8,
    "uint32_t": 4,
    "int32_t": 4,
    "int": 4,
    "float": 4,
    "uint16_t": 2,
    "int16_t": 2,
    "half": 2,
    "__half": 2,
    "uint8_t": 1,
    "int8_t": 1,
    "char": 1,
    "void": 1,
}


def _eval_pp_expr(expr: str, macros: dict[str, int]) -> bool:
    """Safely evaluate a C11 preprocessor boolean expression without `eval()`."""
    pos = 0
    tokens: list[str] = []
    while pos < len(expr):
        m = _PP_TOK_RE.match(expr, pos)
        if not m:
            pos += 1
            continue
        tokens.append(m.group(1))
        pos = m.end()
    idx = 0

    def _peek() -> str | None:
        return tokens[idx] if idx < len(tokens) else None

    def _eat() -> str:
        nonlocal idx
        tok = tokens[idx]
        idx += 1
        return tok

    def _parse_or() -> int:
        val = _parse_and()
        while _peek() == "||":
            _eat()
            rhs = _parse_and()
            val = 1 if (val or rhs) else 0
        return val

    def _parse_and() -> int:
        val = _parse_eq()
        while _peek() == "&&":
            _eat()
            rhs = _parse_eq()
            val = 1 if (val and rhs) else 0
        return val

    def _parse_eq() -> int:
        val = _parse_unary()
        while _peek() in ("==", "!="):
            op = _eat()
            rhs = _parse_unary()
            val = 1 if ((val == rhs) if op == "==" else (val != rhs)) else 0
        return val

    def _parse_unary() -> int:
        if _peek() == "!":
            _eat()
            return 0 if _parse_unary() else 1
        return _parse_atom()

    def _parse_atom() -> int:
        tok = _peek()
        if tok is None:
            return 0
        if tok == "(":
            _eat()
            val = _parse_or()
            if _peek() == ")":
                _eat()
            return val
        if tok == "defined":
            _eat()
            if _peek() == "(":
                _eat()
                nm = _eat() if _peek() is not None else ""
                if _peek() == ")":
                    _eat()
            else:
                nm = _eat() if _peek() is not None else ""
            return 1 if nm in macros else 0
        _eat()
        if tok[0].isdigit():
            return int(tok, 0)
        return int(macros.get(tok, 0))

    return bool(_parse_or())


def _filter_active_pp_lines(txt: str, macros: dict[str, int]) -> list[str]:
    """Filter C11 lines to active `#if`/`#ifdef`/`#ifndef`/`#elif`/`#else`/`#endif` branches, collecting `#define` ints."""
    masked = mask_cpp(txt, mask_strings=False)
    stack: list[tuple[bool, bool, bool]] = [(True, True, True)]
    active: list[str] = []
    for ln in masked.splitlines():
        mc = _PP_COND_RE.match(ln)
        if mc:
            kw, expr = mc.group(1), mc.group(2).strip()
            parent = stack[-1][2]
            if kw == "if":
                cond = _eval_pp_expr(expr, macros) if parent else False
                stack.append((parent, cond, parent and cond))
            elif kw == "ifdef":
                cond = (expr.split()[0] in macros) if (parent and expr.split()) else False
                stack.append((parent, cond, parent and cond))
            elif kw == "ifndef":
                cond = (expr.split()[0] not in macros) if (parent and expr.split()) else False
                stack.append((parent, cond, parent and cond))
            elif kw == "elif" and len(stack) > 1:
                p_act, taken, _ = stack[-1]
                cond = _eval_pp_expr(expr, macros) if (p_act and not taken) else False
                stack[-1] = (p_act, taken or cond, p_act and not taken and cond)
            elif kw == "else" and len(stack) > 1:
                p_act, taken, _ = stack[-1]
                stack[-1] = (p_act, True, p_act and not taken)
            elif kw == "endif" and len(stack) > 1:
                stack.pop()
            continue
        if not stack[-1][2]:
            continue
        md = _PP_DEFINE_INT_RE.match(ln)
        if md:
            macros[md.group(1)] = int(md.group(2), 0)
        active.append(ln)
    return active


def _check_c11_param_bindings(
    bdir: Path,
    roles_spec: dict[str, dict[str, Any]],
    fail_fn: Any,
) -> None:
    """Fail closed if any `CgArgs_<role>` -> `cg_launch_<role>` block in active `cg_pipeline_exec.c` leaves an ABI param unbound."""
    exec_p = bdir / "common" / "cg_pipeline_exec.c"
    if not exec_p.is_file():
        return
    api_p = bdir / "common" / "cg_pipeline_api.h"
    macros: dict[str, int] = {}
    if api_p.is_file():
        _filter_active_pp_lines(api_p.read_text(encoding="utf-8", errors="replace"), macros)
    active_txt = "\n".join(_filter_active_pp_lines(exec_p.read_text(encoding="utf-8", errors="replace"), macros))

    for dm in _C11_ARGS_DECL_RE.finditer(active_txt):
        role, var = dm.group(1), dm.group(2)
        rs = roles_spec.get(role)
        if not isinstance(rs, dict):
            continue
        spec_names = {str(p.get("name")) for p in (rs.get("c_abi_params") or []) if isinstance(p, dict) and p.get("name")}
        if not spec_names:
            continue
        tail = active_txt[dm.end():]
        lm = re.search(rf"\bcg_launch_{re.escape(role)}\s*\([^;]*&{re.escape(var)}\s*\)", tail)
        if lm is None:
            continue
        next_decl = re.search(rf"\bCgArgs_{re.escape(role)}\s+{re.escape(var)}\s*;", tail[:lm.start()])
        if next_decl is not None:
            continue
        body = tail[:lm.start()]
        assigned = {am.group(2) for am in _C11_FIELD_ASSIGN_RE.finditer(body) if am.group(1) == var}
        missing = sorted(spec_names - assigned)
        if missing:
            fail_fn(
                "BUNDLE_C11_UNBOUND_PARAM",
                f"`common/cg_pipeline_exec.c` leaves `{role}` (`{var}`) parameter(s) unbound before "
                f"`cg_launch_{role}`: {', '.join(missing)}.",
            )


def _iter_global_functions(tu: ScopeBlock, global_names: set[str]) -> dict[str, ScopeBlock]:
    """Walk `ParsedCudaTU.tu` recursively and return `{name: ScopeBlock}` for every `__global__` function."""
    found: dict[str, ScopeBlock] = {}

    def _walk(blk: ScopeBlock) -> None:
        for it in blk.items:
            if isinstance(it, ScopeBlock):
                if it.kind == "function" and it.name and it.name in global_names:
                    found[it.name] = it
                elif it.kind in ("namespace", "record"):
                    _walk(it)

    _walk(tu)
    return found


def extract_global_c_abi(src: str, symbol: str) -> list[dict[str, Any]] | None:
    """Extract canonical flat C-ABI parameter descriptors for `__global__ void <symbol>(...)` via `tree-sitter-cuda`."""
    parsed = parse_cuda_source(src)
    gnames = {str(g["name"]) for g in parsed.globals}
    if symbol not in gnames:
        return None
    fn_map = _iter_global_functions(parsed.tu, gnames)
    fn = fn_map.get(symbol)
    if fn is None:
        return None
    params: list[dict[str, Any]] = []
    for p in fn.params:
        btype = str(p.base_type or "").strip()
        pdepth = int(p.ptr_depth or 0)
        is_const = bool(p.is_pointee_const)
        if pdepth > 0:
            kind = "dev_ptr"
            stars = "*" * pdepth
            c_type = f"{'const ' if is_const else ''}{btype}{stars}"
            align = _PTR_ALIGN_MAP.get(btype, 1) if pdepth == 1 else 8
        else:
            kind = _SCALAR_KIND_MAP.get(btype, f"struct:{btype}")
            c_type = btype
            align = _PTR_ALIGN_MAP.get(btype, 4)
        params.append({
            "name": str(p.name or ""),
            "c_type": c_type,
            "kind": kind,
            "ptr_depth": pdepth,
            "is_const": is_const,
            "align": align,
        })
    return params


def compute_abi_sha256(c_abi_params: list[dict[str, Any]]) -> str:
    """Deterministic SHA-256 over binary-relevant parameter ABI fields (ignores parameter names & typedef aliases)."""
    canon = []
    for p in c_abi_params:
        pdepth = int(p.get("ptr_depth") or 0)
        kind = str(p.get("kind") or "")
        is_const = bool(p.get("is_const"))
        c_type = str(p.get("c_type") or "")
        if pdepth > 0:
            base = c_type.removeprefix("const ").rstrip("*").strip()
            norm_base = _SCALAR_KIND_MAP.get(base, base)
            abi_type = f"{'const ' if is_const else ''}{norm_base}{'*' * pdepth}"
        else:
            abi_type = kind or c_type
        canon.append({
            "abi_type": abi_type,
            "kind": kind,
            "ptr_depth": pdepth,
            "is_const": is_const,
        })
    raw = json.dumps(canon, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


_C_SIZEOF_ASSERT_RE = re.compile(r"\bsizeof\s*\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*\)\s*==\s*(\d+)u?\b")
_PY_SIZEOF_ASSERT_RE = re.compile(r"\bctypes\.sizeof\s*\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*\)\s*==\s*(\d+)\b")
_RS_SIZEOF_ASSERT_RE = re.compile(r"\bsize_of::<\s*([A-Za-z_][A-Za-z0-9_]*)\s*>\s*\(\s*\)\s*==\s*(\d+)\b")


def _check_struct_sizes(
    label: str,
    found_sizes: dict[str, int],
    expected_sizes: dict[str, int],
    fail_fn: Any,
) -> None:
    for sname, exp_sz in sorted(expected_sizes.items()):
        got_sz = found_sizes.get(sname)
        if got_sz is None:
            fail_fn(
                "BUNDLE_ABI_LAYOUT_MISMATCH",
                f"`{label}` missing size assertion for `{sname}` (expected {exp_sz} B).",
            )
        elif got_sz != exp_sz:
            fail_fn(
                "BUNDLE_ABI_LAYOUT_MISMATCH",
                f"`{label}` reports `{sname}` size {got_sz} B != schema {exp_sz} B.",
            )


def _check_abi_layout_seal(
    bdir: Path,
    manifest: dict[str, Any],
    fail_fn: Any,
) -> None:
    """Verify `cg_{codec,requant}_abi.h` SHA-256 seals and 14-struct sizes across C11, Python, and Rust bindings."""
    schema = load_abi_schema_cfg()
    structs = schema["structs"]
    all_expected = {sn: int(structs[sn]["size_bytes"]) for sn in schema["struct_order"]}
    common_meta = manifest.get("common") or {}

    for hdr_rel, sha_key, hdr_tag in (
        ("common/cg_codec_abi.h", "codec_abi_sha256", "codec"),
        ("common/cg_requant_abi.h", "requant_abi_sha256", "requant"),
    ):
        hdr_p = bdir / hdr_rel
        exp_sha = str(common_meta.get(sha_key) or "")
        if not exp_sha and not hdr_p.is_file():
            continue
        if not hdr_p.is_file():
            fail_fn("BUNDLE_ABI_LAYOUT_MISMATCH", f"Missing sealed ABI header `{hdr_rel}`.")
            continue
        raw = hdr_p.read_bytes()
        if exp_sha:
            act_sha = hashlib.sha256(raw).hexdigest()
            if act_sha != exp_sha:
                fail_fn(
                    "BUNDLE_ABI_LAYOUT_MISMATCH",
                    f"`{hdr_rel}` SHA-256 `{act_sha[:12]}` != manifest `{sha_key}` `{exp_sha[:12]}`.",
                )
        txt = mask_cpp(raw.decode("utf-8", errors="replace"), mask_strings=False)
        found = {m.group(1): int(m.group(2)) for m in _C_SIZEOF_ASSERT_RE.finditer(txt)}
        exp_hdr = {sn: int(structs[sn]["size_bytes"]) for sn in schema["struct_order"] if structs[sn]["header"] == hdr_tag}
        _check_struct_sizes(hdr_rel, found, exp_hdr, fail_fn)

    py_p = bdir / "bindings" / "python" / "cg_codec_ffi.py"
    if py_p.is_file():
        py_txt = py_p.read_text(encoding="utf-8", errors="replace")
        py_found = {m.group(1): int(m.group(2)) for m in _PY_SIZEOF_ASSERT_RE.finditer(py_txt)}
        _check_struct_sizes("bindings/python/cg_codec_ffi.py", py_found, all_expected, fail_fn)

    rs_p = bdir / "bindings" / "rust" / "cg_ffi.rs"
    if rs_p.is_file():
        rs_txt = rs_p.read_text(encoding="utf-8", errors="replace")
        rs_found = {m.group(1): int(m.group(2)) for m in _RS_SIZEOF_ASSERT_RE.finditer(rs_txt)}
        _check_struct_sizes("bindings/rust/cg_ffi.rs", rs_found, all_expected, fail_fn)


def _check_mixed_bpw_dispatch(
    bdir: Path,
    manifest: dict[str, Any],
    roles_spec: Any,
    fail_fn: Any,
) -> None:
    """Verify `codec_dispatch_table` entries against `config/codecs.toml`, rung `role_tables`, norms, and C11 dispatch."""
    if "codec_dispatch_table" not in manifest:
        return
    cdt = manifest.get("codec_dispatch_table")
    if not isinstance(cdt, dict):
        fail_fn("BUNDLE_MIXED_BPW_DISPATCH_BROKEN", "`codec_dispatch_table` must be a JSON object.")
        return
    if not isinstance(roles_spec, dict):
        fail_fn("BUNDLE_MIXED_BPW_DISPATCH_BROKEN", "`roles_spec` must be a JSON object when `codec_dispatch_table` is present.")
        return

    wc = load_codecs_cfg()["weight_codecs"]
    rungs_data = manifest.get("rungs") or {}
    exec_p = bdir / "common" / "cg_pipeline_exec.c"
    exec_txt = mask_cpp(exec_p.read_text(encoding="utf-8", errors="replace"), mask_strings=False) if exec_p.is_file() else ""
    has_lin_exec = "cg_linear_exec(" in exec_txt or "cg_linear_exec (" in exec_txt

    for cname, entry in sorted(cdt.items()):
        if not isinstance(entry, dict):
            fail_fn("BUNDLE_MIXED_BPW_DISPATCH_BROKEN", f"`codec_dispatch_table.{cname}` must be an object.")
            continue
        if cname not in wc:
            fail_fn("BUNDLE_MIXED_BPW_DISPATCH_BROKEN", f"Unknown codec `{cname}` in `codec_dispatch_table`.")
            continue
        exp_cid = int(wc[cname]["codec_id"])
        got_cid = int(entry.get("codec_id") or 0)
        if got_cid != exp_cid:
            fail_fn(
                "BUNDLE_MIXED_BPW_DISPATCH_BROKEN",
                f"`codec_dispatch_table.{cname}` codec_id={got_cid} != config {exp_cid}.",
            )
            continue

        norm_role = str(entry.get("norm_role") or "")
        rungs_map = entry.get("rungs")
        if not isinstance(rungs_map, dict):
            fail_fn("BUNDLE_MIXED_BPW_DISPATCH_BROKEN", f"`codec_dispatch_table.{cname}.rungs` must be an object.")
            continue

        any_avail = any(isinstance(ri, dict) and bool(ri.get("available")) for ri in rungs_map.values())
        if any_avail and (not norm_role or norm_role not in roles_spec):
            fail_fn(
                "BUNDLE_MIXED_BPW_DISPATCH_BROKEN",
                f"`codec_dispatch_table.{cname}` norm_role `{norm_role}` missing from `roles_spec`.",
            )

        pref_role = str(entry.get("prefill_role") or "") or None
        dec_role = str(entry.get("decode_role") or "") or None
        for rn in (pref_role, dec_role):
            if rn and rn not in roles_spec:
                fail_fn(
                    "BUNDLE_MIXED_BPW_DISPATCH_BROKEN",
                    f"`codec_dispatch_table.{cname}` references missing role `{rn}` in `roles_spec`.",
                )

        if any_avail and exec_txt:
            if not has_lin_exec:
                fail_fn(
                    "BUNDLE_MIXED_BPW_DISPATCH_BROKEN",
                    "`common/cg_pipeline_exec.c` missing `cg_linear_exec` dispatch function.",
                )
            elif not re.search(rf"\bcase\s+{exp_cid}u?\s*:", exec_txt):
                fail_fn(
                    "BUNDLE_MIXED_BPW_DISPATCH_BROKEN",
                    f"`common/cg_pipeline_exec.c` missing `case {exp_cid}u:` dispatch for `{cname}`.",
                )
            else:
                for rn in (pref_role, dec_role):
                    if rn and f"cg_launch_{re.sub(r'[^A-Za-z0-9_]', '_', rn)}" not in exec_txt:
                        fail_fn(
                            "BUNDLE_MIXED_BPW_DISPATCH_BROKEN",
                            f"`common/cg_pipeline_exec.c` missing `cg_launch_{rn}` dispatch for `{cname}`.",
                        )

        for r_id, r_info in sorted(rungs_map.items()):
            if not isinstance(r_info, dict) or not bool(r_info.get("available")):
                continue
            rm = rungs_data.get(r_id)
            rtabs = rm.get("role_tables") if isinstance(rm, dict) else None
            if not isinstance(rtabs, dict):
                fail_fn(
                    "BUNDLE_MIXED_BPW_DISPATCH_BROKEN",
                    f"`codec_dispatch_table.{cname}` claims available on `{r_id}`, but rung has no `role_tables`.",
                )
                continue
            r_pref = (
                (str(r_info.get("prefill_role") or "") or None)
                if "prefill_role" in r_info
                else pref_role
            )
            r_dec = (
                (str(r_info.get("decode_role") or "") or None)
                if "decode_role" in r_info
                else dec_role
            )
            r_sm = int(rm.get("sm_num") or 0) if isinstance(rm, dict) else 0
            if r_sm >= 80 and pref_role is not None and r_pref is None:
                fail_fn(
                    "BUNDLE_MIXED_BPW_DISPATCH_BROKEN",
                    f"`codec_dispatch_table.{cname}` claims available on sm_{r_sm} rung `{r_id}` without prefill_role `{pref_role}`.",
                )
            emitted_any = False
            for rn in (r_pref, r_dec):
                if not rn:
                    continue
                emitted_any = True
                if rn not in roles_spec:
                    fail_fn(
                        "BUNDLE_MIXED_BPW_DISPATCH_BROKEN",
                        f"`codec_dispatch_table.{cname}` rung `{r_id}` references missing role `{rn}` in `roles_spec`.",
                    )
                    continue
                if exec_txt and f"cg_launch_{re.sub(r'[^A-Za-z0-9_]', '_', rn)}" not in exec_txt:
                    fail_fn(
                        "BUNDLE_MIXED_BPW_DISPATCH_BROKEN",
                        f"`common/cg_pipeline_exec.c` missing `cg_launch_{rn}` dispatch for `{cname}` on `{r_id}`.",
                    )
                rtab = rtabs.get(rn)
                if not isinstance(rtab, dict) or not (rtab.get("variants") or []):
                    fail_fn(
                        "BUNDLE_MIXED_BPW_DISPATCH_BROKEN",
                        f"`codec_dispatch_table.{cname}` claims available on `{r_id}`, but `{rn}` has no emitted variants.",
                    )
            if not emitted_any:
                fail_fn(
                    "BUNDLE_MIXED_BPW_DISPATCH_BROKEN",
                    f"`codec_dispatch_table.{cname}` claims available on `{r_id}` with neither prefill_role nor decode_role.",
                )
